//! Asteroid identification and tracklet linking (Granvik & Muinonen 2005, 2008).
//!
//! - **Intra-apparition `ephemeris_linking`**: Propagates sample orbits of tracklet A
//!   to tracklet B's observation epochs in parallel (`rayon`), evaluates sky-plane
//!   Mahalanobis distance, correlated astrometric residual chi-squared, overlapping
//!   sample fraction, and Bayesian marginal log-evidence, returning ranked [`LinkCandidate`]s.
//! - **Inter-apparition `orbit_linking`**: Compares two orbital posterior [`OrbitEnsemble`]s
//!   at a common epoch (propagating in parallel if epochs differ) using both Gaussian
//!   Mahalanobis/Bhattacharyya overlap AND exact analytical 6D non-Gaussian Kernel Density
//!   Estimation (KDE) overlap integrals `integral p_A(x) p_B(x) dx` evaluated stably in
//!   log-Cholesky space.

use crate::lsq::predict_sky;
use crate::OrbitEnsemble;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::{
    constants::{wrap_pi, RAD_TO_ARCSEC},
    Epoch, Frame, Mat6, Orbit, OrbitalElements, Result, StatOrbError,
};
use statorb_dynamics::Propagator;
use statorb_ephem::ObserverState;
use statorb_io::ObservationSet;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Internal astrometric & 6D Gaussian / KDE helpers
// ---------------------------------------------------------------------------

fn normalized_weights(ensemble: &OrbitEnsemble) -> Vec<f64> {
    let n = ensemble.samples.len();
    if n == 0 {
        return Vec::new();
    }
    let sum: f64 = ensemble
        .samples
        .iter()
        .map(|s| {
            if s.weight.is_finite() && s.weight > 0.0 {
                s.weight
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 {
        ensemble
            .samples
            .iter()
            .map(|s| {
                if s.weight.is_finite() && s.weight > 0.0 {
                    s.weight / sum
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec![1.0 / n as f64; n]
    }
}

fn log_sum_exp(vals: &[f64]) -> f64 {
    let max_v = vals
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = vals
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v - max_v).exp()
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 {
        max_v + sum.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Forward-substitute `L * y = b` for 6x6 lower-triangular Cholesky factor `L`.
#[inline]
fn solve_lower_6(l: &Mat6, b: [f64; 6]) -> [f64; 6] {
    let mut y = [0.0; 6];
    for i in 0..6 {
        let mut s = b[i];
        for j in 0..i {
            s -= l.0[i][j] * y[j];
        }
        y[i] = s / l.0[i][i];
    }
    y
}

/// Compute `log(det(L * L^T)) = 2 * sum_i ln(L_ii)` without overflow/underflow.
#[inline]
fn log_det_from_chol(l: &Mat6) -> f64 {
    2.0 * (0..6).map(|i| l.0[i][i].ln()).sum::<f64>()
}

/// Robust Cholesky decomposition of a 6x6 symmetric covariance matrix with progressive
/// relative diagonal regularization if nearly singular.
fn regularized_cholesky_6(cov: &Mat6, rel_jitter: f64) -> Result<Mat6> {
    let mut sym = [[0.0; 6]; 6];
    let mut diag_scale = [0.0; 6];
    for i in 0..6 {
        for j in 0..6 {
            sym[i][j] = 0.5 * (cov.0[i][j] + cov.0[j][i]);
        }
        diag_scale[i] = sym[i][i].abs().max(1e-24);
    }

    let mut cur = sym;
    for i in 0..6 {
        cur[i][i] += rel_jitter * diag_scale[i];
    }
    if let Ok(l) = Mat6(cur).cholesky() {
        return Ok(l);
    }

    for p in 1..=8 {
        let mult = 10.0_f64.powi(p);
        for i in 0..6 {
            cur[i][i] = sym[i][i] + rel_jitter * mult * diag_scale[i];
        }
        if let Ok(l) = Mat6(cur).cholesky() {
            return Ok(l);
        }
    }
    Mat6(cur).cholesky()
}

/// Compute `d^T (L L^T)^-1 d` using Cholesky factor `L`.
#[inline]
fn quad_form_from_chol(l: &Mat6, d: [f64; 6]) -> f64 {
    let y = solve_lower_6(l, d);
    y.iter().map(|v| v * v).sum()
}

// ---------------------------------------------------------------------------
// 1. Intra-apparition Ephemeris Linking (Granvik & Muinonen 2005, 2008)
// ---------------------------------------------------------------------------

/// Configuration for [`ephemeris_linking`] and [`ephemeris_link_pair`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EphemerisLinkingConfig {
    /// Per-sample reduced chi-squared threshold defining whether a sample orbit overlaps
    /// tracklet B (default `9.0`, corresponding to 3-sigma per coordinate).
    pub overlap_reduced_chi2_threshold: f64,
    /// Optional maximum sky-plane Mahalanobis distance filter (None = keep all candidates).
    pub max_mahalanobis_distance: Option<f64>,
    /// Optional maximum `min_reduced_chi2` filter (None = keep all candidates).
    pub max_min_reduced_chi2: Option<f64>,
    /// Optional minimum overlapping sample fraction filter in `[0, 1]`.
    pub min_overlap_fraction: Option<f64>,
    /// Small angular floor (radians) added to sky-plane covariance to guard degenerate single-point ensembles.
    pub sky_cov_floor_rad: f64,
}

impl Default for EphemerisLinkingConfig {
    fn default() -> Self {
        Self {
            overlap_reduced_chi2_threshold: 9.0,
            max_mahalanobis_distance: None,
            max_min_reduced_chi2: None,
            min_overlap_fraction: None,
            sky_cov_floor_rad: 1e-9,
        }
    }
}

/// Ranked candidate intra-apparition linkage between an orbit ensemble A and observation tracklet B.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinkCandidate {
    pub designation_a: String,
    pub designation_b: String,
    pub index_a: usize,
    pub index_b: usize,
    /// Composite match score in `[0, 1]` (higher = stronger linkage).
    pub match_score: f64,
    /// Marginal log-evidence `log(sum_i w_i exp(-0.5 * chi2_i))`.
    pub log_evidence: f64,
    /// RMS sky-plane Mahalanobis distance between ensemble A predictions and tracklet B.
    pub mahalanobis_distance: f64,
    /// Best (minimum) total chi-squared among all sample orbits of A evaluated on B.
    pub min_chi2: f64,
    /// Best reduced chi-squared `min_chi2 / (2 * n_obs_B)`.
    pub min_reduced_chi2: f64,
    /// Unweighted fraction of A's samples with reduced chi-squared <= `overlap_reduced_chi2_threshold`.
    pub overlap_fraction: f64,
    /// Posterior weight mass of A's samples with reduced chi-squared <= `overlap_reduced_chi2_threshold`.
    pub weighted_overlap: f64,
    /// Index of the best-matching sample inside `ensemble_a.samples`.
    pub best_sample_index: usize,
    /// Mean sky-plane angular separation (arcsec) of the best-matching sample on tracklet B.
    pub best_angular_sep_arcsec: f64,
    /// Mean sky-plane angular separation (arcsec) of A's weighted ephemeris centroid on tracklet B.
    pub centroid_angular_sep_arcsec: f64,
}

/// Tracklet bundle `(ObservationSet, Vec<ObserverState>)` for batch linking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackletData {
    pub observations: ObservationSet,
    pub observers: Vec<ObserverState>,
}

/// Evaluate intra-apparition ephemeris linkage between a single orbit ensemble A and tracklet B.
pub fn ephemeris_link_pair(
    ensemble_a: &OrbitEnsemble,
    index_a: usize,
    tracklet_b: &ObservationSet,
    observers_b: &[ObserverState],
    index_b: usize,
    propagator: &dyn Propagator,
    config: &EphemerisLinkingConfig,
) -> Result<LinkCandidate> {
    if ensemble_a.samples.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "ensemble_a contains no sample orbits".into(),
        ));
    }
    if tracklet_b.observations.len() != observers_b.len() {
        return Err(StatOrbError::InvalidArgument(
            "tracklet_b observation count does not match observer state count".into(),
        ));
    }

    let active_b: Vec<usize> = tracklet_b
        .observations
        .iter()
        .enumerate()
        .filter_map(|(i, o)| if o.active { Some(i) } else { None })
        .collect();
    if active_b.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "tracklet_b has no active observations".into(),
        ));
    }

    let weights = normalized_weights(ensemble_a);
    let n_b = active_b.len();
    let dof_b = (2 * n_b) as f64;

    // Propagate every sample orbit of A to all active epochs of B in parallel via rayon.
    // For each sample i, collect: (i, chi2_i, mean_sep_rad_i, per-obs tangent residuals [(dra_cosdec, ddec)]).
    struct SampleEval {
        idx: usize,
        weight: f64,
        chi2: f64,
        mean_sep_rad: f64,
        /// Predicted offset relative to observed B position: `(ra_pred - ra_obs)*cos(dec_obs)`, `dec_pred - dec_obs`.
        offsets: Vec<(f64, f64)>,
    }

    let evals: Vec<Option<SampleEval>> = ensemble_a
        .samples
        .par_iter()
        .enumerate()
        .map(|(i, sample)| {
            let state = sample.orbit.to_cartesian(Frame::Ecliptic).ok()?;
            let mut chi2 = 0.0;
            let mut sum_sep = 0.0;
            let mut offsets = Vec::with_capacity(n_b);

            for &obs_idx in &active_b {
                let obs = &tracklet_b.observations[obs_idx];
                let observer = &observers_b[obs_idx];
                if obs.sigma_ra_rad <= 0.0 || obs.sigma_dec_rad <= 0.0 {
                    return None;
                }
                let (ra_p, dec_p) = predict_sky(
                    &state,
                    sample.orbit.epoch,
                    observer.epoch,
                    observer,
                    propagator,
                    true,
                )
                .ok()?;

                let d_ra = wrap_pi(ra_p - obs.ra_rad) * obs.dec_rad.cos();
                let d_dec = dec_p - obs.dec_rad;
                offsets.push((d_ra, d_dec));

                let u = d_ra / obs.sigma_ra_rad;
                let v = d_dec / obs.sigma_dec_rad;
                let corr = obs.corr_ra_dec.clamp(-0.999_999, 0.999_999);
                chi2 += (u * u - 2.0 * corr * u * v + v * v) / (1.0 - corr * corr);
                sum_sep += (d_ra * d_ra + d_dec * d_dec).sqrt();
            }

            if chi2.is_finite() {
                Some(SampleEval {
                    idx: i,
                    weight: weights[i],
                    chi2,
                    mean_sep_rad: sum_sep / n_b as f64,
                    offsets,
                })
            } else {
                None
            }
        })
        .collect();

    let valid: Vec<SampleEval> = evals.into_iter().flatten().collect();
    if valid.is_empty() {
        return Err(StatOrbError::ConvergenceFailure(
            "failed to propagate any sample orbit of ensemble A to tracklet B".into(),
        ));
    }

    // Re-normalize weights over successfully propagated samples.
    let w_sum: f64 = valid.iter().map(|e| e.weight).sum();
    let norm_w = |w: f64| -> f64 {
        if w_sum > 0.0 {
            w / w_sum
        } else {
            1.0 / valid.len() as f64
        }
    };

    let mut best_sample_index = valid[0].idx;
    let mut min_chi2 = f64::INFINITY;
    let mut best_sep_rad = f64::INFINITY;
    let mut overlap_count = 0usize;
    let mut weighted_overlap = 0.0;
    let mut log_ev_terms = Vec::with_capacity(valid.len());

    for e in &valid {
        let w = norm_w(e.weight);
        let red_chi2 = e.chi2 / dof_b;
        if e.chi2 < min_chi2 {
            min_chi2 = e.chi2;
            best_sample_index = e.idx;
            best_sep_rad = e.mean_sep_rad;
        }
        if red_chi2 <= config.overlap_reduced_chi2_threshold {
            overlap_count += 1;
            weighted_overlap += w;
        }
        if w > 0.0 {
            log_ev_terms.push(w.ln() - 0.5 * e.chi2);
        }
    }

    let log_evidence = log_sum_exp(&log_ev_terms);
    let overlap_fraction = overlap_count as f64 / valid.len() as f64;
    let min_reduced_chi2 = min_chi2 / dof_b;

    // Compute sky-plane weighted centroid and 2x2 Mahalanobis distance across active B observations.
    let floor2 = config.sky_cov_floor_rad * config.sky_cov_floor_rad;
    let mut sum_maha_sq = 0.0;
    let mut sum_centroid_sep = 0.0;

    for (k, &obs_idx) in active_b.iter().enumerate() {
        let obs = &tracklet_b.observations[obs_idx];
        let mut mean_x = 0.0;
        let mut mean_y = 0.0;
        for e in &valid {
            let w = norm_w(e.weight);
            mean_x += w * e.offsets[k].0;
            mean_y += w * e.offsets[k].1;
        }
        sum_centroid_sep += (mean_x * mean_x + mean_y * mean_y).sqrt();

        let mut cxx = 0.0;
        let mut cxy = 0.0;
        let mut cyy = 0.0;
        for e in &valid {
            let w = norm_w(e.weight);
            let dx = e.offsets[k].0 - mean_x;
            let dy = e.offsets[k].1 - mean_y;
            cxx += w * dx * dx;
            cxy += w * dx * dy;
            cyy += w * dy * dy;
        }

        // Total 2x2 sky-plane covariance = Sigma_pred + Sigma_obs + floor.
        let s_ra = obs.sigma_ra_rad;
        let s_dec = obs.sigma_dec_rad;
        let corr = obs.corr_ra_dec.clamp(-0.999_999, 0.999_999);
        let txx = cxx + s_ra * s_ra + floor2;
        let tyy = cyy + s_dec * s_dec + floor2;
        let txy = cxy + corr * s_ra * s_dec;

        let det = (txx * tyy - txy * txy).max(1e-30);
        let d2 =
            (tyy * mean_x * mean_x - 2.0 * txy * mean_x * mean_y + txx * mean_y * mean_y) / det;
        sum_maha_sq += d2.max(0.0);
    }

    let mahalanobis_distance = (sum_maha_sq / n_b as f64).sqrt();
    let centroid_angular_sep_arcsec = (sum_centroid_sep / n_b as f64) * RAD_TO_ARCSEC;
    let best_angular_sep_arcsec = best_sep_rad * RAD_TO_ARCSEC;

    // Smooth composite match score in [0, 1]:
    // Combines best sample chi2 consistency, Mahalanobis sky-plane overlap, and overlapping fraction.
    let chi2_term = (-0.5 * min_reduced_chi2).exp();
    let maha_term = (-0.25 * mahalanobis_distance * mahalanobis_distance).exp();
    let overlap_term = 0.5 * (overlap_fraction + weighted_overlap);
    let match_score = (0.45 * chi2_term + 0.35 * maha_term + 0.20 * overlap_term).clamp(0.0, 1.0);

    Ok(LinkCandidate {
        designation_a: ensemble_a.designation.clone(),
        designation_b: tracklet_b.designation.clone(),
        index_a,
        index_b,
        match_score,
        log_evidence,
        mahalanobis_distance,
        min_chi2,
        min_reduced_chi2,
        overlap_fraction,
        weighted_overlap,
        best_sample_index,
        best_angular_sep_arcsec,
        centroid_angular_sep_arcsec,
    })
}

/// Intra-apparition ephemeris linking: evaluate all candidate tracklet A ensembles against
/// target tracklet B, filter by configured thresholds, and return candidates ranked descending
/// by `match_score`.
pub fn ephemeris_linking(
    ensembles_a: &[OrbitEnsemble],
    tracklet_b: &ObservationSet,
    observers_b: &[ObserverState],
    propagator: &dyn Propagator,
    config: &EphemerisLinkingConfig,
) -> Result<Vec<LinkCandidate>> {
    let mut candidates = Vec::with_capacity(ensembles_a.len());
    for (idx_a, ens_a) in ensembles_a.iter().enumerate() {
        if let Ok(cand) =
            ephemeris_link_pair(ens_a, idx_a, tracklet_b, observers_b, 0, propagator, config)
        {
            if passes_ephem_filters(&cand, config) {
                candidates.push(cand);
            }
        }
    }

    sort_ephem_candidates(&mut candidates);
    Ok(candidates)
}

/// Batch intra-apparition ephemeris linking across all `(ensemble_a, tracklet_b)` pairs.
pub fn ephemeris_linking_catalog(
    ensembles_a: &[OrbitEnsemble],
    tracklets_b: &[TrackletData],
    propagator: &dyn Propagator,
    config: &EphemerisLinkingConfig,
) -> Result<Vec<LinkCandidate>> {
    let pairs: Vec<(usize, usize)> = (0..ensembles_a.len())
        .flat_map(|ia| (0..tracklets_b.len()).map(move |ib| (ia, ib)))
        .collect();

    let mut candidates: Vec<LinkCandidate> = pairs
        .into_par_iter()
        .filter_map(|(ia, ib)| {
            ephemeris_link_pair(
                &ensembles_a[ia],
                ia,
                &tracklets_b[ib].observations,
                &tracklets_b[ib].observers,
                ib,
                propagator,
                config,
            )
            .ok()
            .filter(|c| passes_ephem_filters(c, config))
        })
        .collect();

    sort_ephem_candidates(&mut candidates);
    Ok(candidates)
}

fn passes_ephem_filters(cand: &LinkCandidate, config: &EphemerisLinkingConfig) -> bool {
    if let Some(max_m) = config.max_mahalanobis_distance {
        if cand.mahalanobis_distance > max_m {
            return false;
        }
    }
    if let Some(max_c) = config.max_min_reduced_chi2 {
        if cand.min_reduced_chi2 > max_c {
            return false;
        }
    }
    if let Some(min_ov) = config.min_overlap_fraction {
        if cand.overlap_fraction < min_ov {
            return false;
        }
    }
    true
}

fn sort_ephem_candidates(candidates: &mut [LinkCandidate]) {
    candidates.sort_by(|a, b| {
        b.match_score
            .partial_cmp(&a.match_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.min_chi2
                    .partial_cmp(&b.min_chi2)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
}

// ---------------------------------------------------------------------------
// 2. Inter-apparition Orbit Linking (Granvik & Muinonen 2005, 2008)
// ---------------------------------------------------------------------------

/// Configuration for [`orbit_linking`] and [`orbit_link_pair`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbitLinkingConfig {
    /// Common coordinate frame for 6D orbital comparison (default `Frame::Ecliptic`).
    pub frame: Frame,
    /// Optional explicit common epoch; if None, uses `ensemble_a.epoch` (propagating B if needed).
    pub common_epoch: Option<Epoch>,
    /// Multiplier on Silverman's rule-of-thumb 6D KDE bandwidth (default `1.0`).
    pub kde_bandwidth_scale: f64,
    /// Relative diagonal regularization protecting 6x6 covariance Cholesky decomposition.
    pub cov_regularization: f64,
    /// Optional maximum 6D Mahalanobis distance filter.
    pub max_mahalanobis_distance: Option<f64>,
    /// Optional minimum Bhattacharyya coefficient filter in `[0, 1]`.
    pub min_bhattacharyya_coeff: Option<f64>,
    /// Optional minimum normalized KDE overlap filter in `[0, 1]`.
    pub min_kde_overlap_normalized: Option<f64>,
}

impl Default for OrbitLinkingConfig {
    fn default() -> Self {
        Self {
            frame: Frame::Ecliptic,
            common_epoch: None,
            kde_bandwidth_scale: 1.0,
            cov_regularization: 1e-8,
            max_mahalanobis_distance: None,
            min_bhattacharyya_coeff: None,
            min_kde_overlap_normalized: None,
        }
    }
}

/// Ranked candidate inter-apparition orbit linkage between two [`OrbitEnsemble`]s at a common epoch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbitLinkCandidate {
    pub designation_a: String,
    pub designation_b: String,
    pub index_a: usize,
    pub index_b: usize,
    pub epoch: Epoch,
    /// Gaussian 6D Mahalanobis distance `sqrt((mu_A - mu_B)^T (Sigma_A + Sigma_B)^-1 (mu_A - mu_B))`.
    pub mahalanobis_distance: f64,
    /// Gaussian 6D Bhattacharyya distance `D_B >= 0`.
    pub bhattacharyya_distance: f64,
    /// Gaussian 6D Bhattacharyya coefficient `exp(-D_B) in (0, 1]`.
    pub bhattacharyya_coeff: f64,
    /// Raw 6D non-Gaussian KDE overlap integral `integral p_A(x) p_B(x) dx`.
    pub kde_overlap_integral: f64,
    /// Log of the 6D KDE overlap integral (immune to underflow/overflow).
    pub log_kde_overlap: f64,
    /// Scale-invariant Cauchy-Schwarz normalized KDE overlap `I_AB / sqrt(I_AA * I_BB) in [0, 1]`.
    pub kde_overlap_normalized: f64,
    /// Composite match score in `[0, 1]` combining normalized KDE overlap and Bhattacharyya coeff.
    pub match_score: f64,
}

/// Propagate an [`OrbitEnsemble`] to `target_epoch` in parallel via `rayon` (or clone if already there).
pub fn propagate_ensemble_to_epoch(
    ensemble: &OrbitEnsemble,
    target_epoch: Epoch,
    frame: Frame,
    propagator: &dyn Propagator,
) -> Result<OrbitEnsemble> {
    if (ensemble.epoch.sub_days(target_epoch)).abs() < 1e-12 {
        return Ok(ensemble.clone());
    }

    let propagated_samples: Result<Vec<_>> = ensemble
        .samples
        .par_iter()
        .map(|s| {
            let st = s.orbit.to_cartesian(frame)?;
            let new_st = propagator.propagate_state(&st, s.orbit.epoch, target_epoch)?;
            let mut new_s = s.clone();
            new_s.orbit = Orbit::new(
                s.orbit.id.clone(),
                target_epoch,
                OrbitalElements::Cartesian(new_st),
            );
            Ok(new_s)
        })
        .collect();

    Ok(OrbitEnsemble {
        designation: ensemble.designation.clone(),
        epoch: target_epoch,
        samples: propagated_samples?,
        best_chi2: ensemble.best_chi2,
        n_trials: ensemble.n_trials,
        acceptance_rate: ensemble.acceptance_rate,
    })
}

/// Extracted weighted 6D cloud with mean, covariance, and effective sample size.
struct Cloud6D {
    points: Vec<[f64; 6]>,
    weights: Vec<f64>,
    mean: [f64; 6],
    cov: Mat6,
    n_eff: f64,
}

fn extract_cloud_6d(
    ensemble: &OrbitEnsemble,
    target_epoch: Epoch,
    frame: Frame,
    propagator: Option<&dyn Propagator>,
) -> Result<Cloud6D> {
    if ensemble.samples.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "cannot link empty OrbitEnsemble".into(),
        ));
    }

    let needs_prop = (ensemble.epoch.sub_days(target_epoch)).abs() >= 1e-12;
    if needs_prop && propagator.is_none() {
        return Err(StatOrbError::InvalidArgument(
            "ensembles have different epochs but no Propagator was provided".into(),
        ));
    }

    let weights = normalized_weights(ensemble);
    let points_res: Result<Vec<[f64; 6]>> = ensemble
        .samples
        .par_iter()
        .map(|s| {
            let mut st = s.orbit.to_cartesian(frame)?;
            if (s.orbit.epoch.sub_days(target_epoch)).abs() >= 1e-12 {
                let prop = propagator.ok_or_else(|| {
                    StatOrbError::InvalidArgument("propagator required for epoch alignment".into())
                })?;
                st = prop.propagate_state(&st, s.orbit.epoch, target_epoch)?;
            }
            Ok(st.to_vec6().0)
        })
        .collect();
    let points = points_res?;

    let mut mean = [0.0; 6];
    let mut sum_w2 = 0.0;
    for (p, &w) in points.iter().zip(weights.iter()) {
        sum_w2 += w * w;
        for i in 0..6 {
            mean[i] += w * p[i];
        }
    }
    let n_eff = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 1.0 };

    let mut cov = [[0.0; 6]; 6];
    for (p, &w) in points.iter().zip(weights.iter()) {
        for i in 0..6 {
            let di = p[i] - mean[i];
            for j in 0..=i {
                cov[i][j] += w * di * (p[j] - mean[j]);
            }
        }
    }
    // Unbiased Kish weighting correction when n_eff > 1.
    let corr_factor = if n_eff > 1.01 {
        n_eff / (n_eff - 1.0)
    } else {
        1.0
    };
    for i in 0..6 {
        for j in 0..=i {
            let v = cov[i][j] * corr_factor;
            cov[i][j] = v;
            cov[j][i] = v;
        }
    }

    Ok(Cloud6D {
        points,
        weights,
        mean,
        cov: Mat6(cov),
        n_eff,
    })
}

/// Evaluate `log(integral p_A(x) p_B(x) dx)` analytically for two Gaussian-kernel KDEs
/// with bandwidth matrices `H_A` and `H_B` whose sum has Cholesky factor `chol_sum`.
fn log_kde_convolution(
    pts_a: &[[f64; 6]],
    w_a: &[f64],
    pts_b: &[[f64; 6]],
    w_b: &[f64],
    chol_sum: &Mat6,
) -> f64 {
    let log_norm = -0.5 * (6.0 * (2.0 * PI).ln() + log_det_from_chol(chol_sum));

    // Evaluate per-row log-sum-exp in parallel for large ensembles.
    let row_logs: Vec<f64> = pts_a
        .par_iter()
        .enumerate()
        .map(|(i, pa)| {
            let wi = w_a[i];
            if wi <= 0.0 {
                return f64::NEG_INFINITY;
            }
            let log_wi = wi.ln();
            let mut terms = Vec::with_capacity(pts_b.len());
            for (j, pb) in pts_b.iter().enumerate() {
                let wj = w_b[j];
                if wj <= 0.0 {
                    continue;
                }
                let diff = std::array::from_fn(|k| pa[k] - pb[k]);
                let q = quad_form_from_chol(chol_sum, diff);
                terms.push(log_wi + wj.ln() + log_norm - 0.5 * q);
            }
            log_sum_exp(&terms)
        })
        .collect();

    log_sum_exp(&row_logs)
}

fn mat6_add_scaled(a: &Mat6, sa: f64, b: &Mat6, sb: f64) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = sa * a.0[i][j] + sb * b.0[i][j];
        }
    }
    Mat6(out)
}

/// Compare two [`OrbitEnsemble`]s at a common epoch using both 6D Gaussian metrics
/// (Mahalanobis & Bhattacharyya) and non-Gaussian 6D KDE overlap integral.
pub fn orbit_link_pair(
    ensemble_a: &OrbitEnsemble,
    index_a: usize,
    ensemble_b: &OrbitEnsemble,
    index_b: usize,
    propagator: Option<&dyn Propagator>,
    config: &OrbitLinkingConfig,
) -> Result<OrbitLinkCandidate> {
    let target_epoch = config.common_epoch.unwrap_or(ensemble_a.epoch);
    let cloud_a = extract_cloud_6d(ensemble_a, target_epoch, config.frame, propagator)?;
    let cloud_b = extract_cloud_6d(ensemble_b, target_epoch, config.frame, propagator)?;

    let delta = std::array::from_fn(|i| cloud_a.mean[i] - cloud_b.mean[i]);

    // Gaussian Mahalanobis distance using Sigma_sum = Sigma_A + Sigma_B.
    let cov_sum = mat6_add_scaled(&cloud_a.cov, 1.0, &cloud_b.cov, 1.0);
    let chol_sum = regularized_cholesky_6(&cov_sum, config.cov_regularization)?;
    let mahalanobis_distance = quad_form_from_chol(&chol_sum, delta).max(0.0).sqrt();

    // Gaussian Bhattacharyya distance & coefficient using Sigma_avg = 0.5 * (Sigma_A + Sigma_B).
    let cov_avg = mat6_add_scaled(&cloud_a.cov, 0.5, &cloud_b.cov, 0.5);
    let chol_a = regularized_cholesky_6(&cloud_a.cov, config.cov_regularization)?;
    let chol_b = regularized_cholesky_6(&cloud_b.cov, config.cov_regularization)?;
    let chol_avg = regularized_cholesky_6(&cov_avg, config.cov_regularization)?;

    let quad_avg = quad_form_from_chol(&chol_avg, delta);
    let log_det_a = log_det_from_chol(&chol_a);
    let log_det_b = log_det_from_chol(&chol_b);
    let log_det_avg = log_det_from_chol(&chol_avg);

    let bhattacharyya_distance =
        (0.125 * quad_avg + 0.5 * (log_det_avg - 0.5 * (log_det_a + log_det_b))).max(0.0);
    let bhattacharyya_coeff = (-bhattacharyya_distance).exp().clamp(0.0, 1.0);

    // Non-Gaussian 6D Kernel Density Overlap Integral using Silverman's rule of thumb in d=6:
    // h = (4 / (d + 2))^(1 / (d + 4)) * N_eff^(-1 / (d + 4)) = 0.5^0.1 * N_eff^-0.1.
    let bw_scale = config.kde_bandwidth_scale.max(1e-3);
    let h_a = bw_scale * 0.5_f64.powf(0.1) * cloud_a.n_eff.max(1.0).powf(-0.1);
    let h_b = bw_scale * 0.5_f64.powf(0.1) * cloud_b.n_eff.max(1.0).powf(-0.1);

    let h_ab_cov = mat6_add_scaled(&cloud_a.cov, h_a * h_a, &cloud_b.cov, h_b * h_b);
    let h_aa_cov = mat6_add_scaled(&cloud_a.cov, 2.0 * h_a * h_a, &Mat6::ZERO, 0.0);
    let h_bb_cov = mat6_add_scaled(&cloud_b.cov, 2.0 * h_b * h_b, &Mat6::ZERO, 0.0);

    let chol_hab = regularized_cholesky_6(&h_ab_cov, config.cov_regularization)?;
    let chol_haa = regularized_cholesky_6(&h_aa_cov, config.cov_regularization)?;
    let chol_hbb = regularized_cholesky_6(&h_bb_cov, config.cov_regularization)?;

    let log_i_ab = log_kde_convolution(
        &cloud_a.points,
        &cloud_a.weights,
        &cloud_b.points,
        &cloud_b.weights,
        &chol_hab,
    );
    let log_i_aa = log_kde_convolution(
        &cloud_a.points,
        &cloud_a.weights,
        &cloud_a.points,
        &cloud_a.weights,
        &chol_haa,
    );
    let log_i_bb = log_kde_convolution(
        &cloud_b.points,
        &cloud_b.weights,
        &cloud_b.points,
        &cloud_b.weights,
        &chol_hbb,
    );

    let kde_overlap_integral = if log_i_ab > -700.0 && log_i_ab < 700.0 {
        log_i_ab.exp()
    } else if log_i_ab <= -700.0 {
        0.0
    } else {
        f64::INFINITY
    };

    let kde_overlap_normalized =
        if log_i_ab.is_finite() && log_i_aa.is_finite() && log_i_bb.is_finite() {
            (log_i_ab - 0.5 * (log_i_aa + log_i_bb))
                .exp()
                .clamp(0.0, 1.0)
        } else {
            0.0
        };

    let match_score = (0.60 * kde_overlap_normalized + 0.40 * bhattacharyya_coeff).clamp(0.0, 1.0);

    Ok(OrbitLinkCandidate {
        designation_a: ensemble_a.designation.clone(),
        designation_b: ensemble_b.designation.clone(),
        index_a,
        index_b,
        epoch: target_epoch,
        mahalanobis_distance,
        bhattacharyya_distance,
        bhattacharyya_coeff,
        kde_overlap_integral,
        log_kde_overlap: log_i_ab,
        kde_overlap_normalized,
        match_score,
    })
}

/// Inter-apparition orbit linking across all pairs `(ensemble_a, ensemble_b)`.
/// Propagates ensembles to a common epoch when needed and returns ranked [`OrbitLinkCandidate`]s.
pub fn orbit_linking(
    ensembles_a: &[OrbitEnsemble],
    ensembles_b: &[OrbitEnsemble],
    propagator: Option<&dyn Propagator>,
    config: &OrbitLinkingConfig,
) -> Result<Vec<OrbitLinkCandidate>> {
    let pairs: Vec<(usize, usize)> = (0..ensembles_a.len())
        .flat_map(|ia| (0..ensembles_b.len()).map(move |ib| (ia, ib)))
        .collect();

    let mut candidates: Vec<OrbitLinkCandidate> = pairs
        .into_par_iter()
        .filter_map(|(ia, ib)| {
            orbit_link_pair(
                &ensembles_a[ia],
                ia,
                &ensembles_b[ib],
                ib,
                propagator,
                config,
            )
            .ok()
            .filter(|c| {
                if let Some(max_m) = config.max_mahalanobis_distance {
                    if c.mahalanobis_distance > max_m {
                        return false;
                    }
                }
                if let Some(min_bc) = config.min_bhattacharyya_coeff {
                    if c.bhattacharyya_coeff < min_bc {
                        return false;
                    }
                }
                if let Some(min_kde) = config.min_kde_overlap_normalized {
                    if c.kde_overlap_normalized < min_kde {
                        return false;
                    }
                }
                true
            })
        })
        .collect();

    candidates.sort_by(|a, b| {
        b.match_score
            .partial_cmp(&a.match_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.mahalanobis_distance
                    .partial_cmp(&b.mahalanobis_distance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    Ok(candidates)
}

// ---------------------------------------------------------------------------
// Self-contained unit tests with 2-body universal propagator
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SampleOrbit;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use statorb_core::{
        constants::{ARCSEC_TO_RAD, GM_SUN, TWO_PI},
        CartesianElements, TimeScale, Vec3,
    };
    use statorb_dynamics::UniversalTwoBody;
    use statorb_io::Observation;

    fn earth_observer(epoch: Epoch, t0: Epoch) -> ObserverState {
        let dt = epoch.sub_days(t0);
        let n = GM_SUN.sqrt();
        let theta = 0.5 + n * dt;
        ObserverState::new(
            epoch,
            Vec3::new(theta.cos(), theta.sin(), 0.0),
            Vec3::new(-n * theta.sin(), n * theta.cos(), 0.0),
            Frame::Ecliptic,
        )
    }

    fn sample_normal<R: Rng>(rng: &mut R) -> f64 {
        let u1 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
        let u2 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (TWO_PI * u2).cos()
    }

    fn make_synthetic_ensemble(
        desig: &str,
        center: CartesianElements,
        epoch: Epoch,
        n_samples: usize,
        pos_sigma: f64,
        vel_sigma: f64,
        seed: u64,
    ) -> OrbitEnsemble {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let w = 1.0 / n_samples as f64;
        let mut samples = Vec::with_capacity(n_samples);
        for k in 0..n_samples {
            let st = if k == 0 {
                center
            } else {
                CartesianElements::new(
                    center.pos
                        + Vec3::new(
                            sample_normal(&mut rng) * pos_sigma,
                            sample_normal(&mut rng) * pos_sigma,
                            sample_normal(&mut rng) * pos_sigma,
                        ),
                    center.vel
                        + Vec3::new(
                            sample_normal(&mut rng) * vel_sigma,
                            sample_normal(&mut rng) * vel_sigma,
                            sample_normal(&mut rng) * vel_sigma,
                        ),
                    center.frame,
                )
            };
            samples.push(SampleOrbit {
                orbit: Orbit::new(desig, epoch, OrbitalElements::Cartesian(st)),
                chi2: 1.0,
                weight: w,
                rho1_au: 1.5,
                rho2_au: 1.5,
            });
        }
        OrbitEnsemble {
            designation: desig.into(),
            epoch,
            samples,
            best_chi2: 1.0,
            n_trials: n_samples,
            acceptance_rate: 1.0,
        }
    }

    fn make_tracklet_from_orbit(
        desig: &str,
        state: &CartesianElements,
        epoch: Epoch,
        obs_epochs: &[Epoch],
        t0: Epoch,
        sigma_arcsec: f64,
        prop: &dyn Propagator,
    ) -> (ObservationSet, Vec<ObserverState>) {
        let sigma_rad = sigma_arcsec * ARCSEC_TO_RAD;
        let mut obs = Vec::with_capacity(obs_epochs.len());
        let mut observers = Vec::with_capacity(obs_epochs.len());
        for &ep in obs_epochs {
            let observer = earth_observer(ep, t0);
            let (ra, dec) =
                predict_sky(state, epoch, observer.epoch, &observer, prop, true).unwrap();
            observers.push(observer);
            obs.push(Observation {
                designation: desig.into(),
                epoch: ep,
                ra_rad: ra,
                dec_rad: dec,
                sigma_ra_rad: sigma_rad,
                sigma_dec_rad: sigma_rad,
                corr_ra_dec: 0.0,
                mag: Some(19.0),
                mag_band: Some("r".into()),
                mag_sigma: Some(0.1),
                obs_code: "500".into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            });
        }
        (ObservationSet::new(desig, obs), observers)
    }

    #[test]
    fn test_ephemeris_linking_separates_true_and_false_tracklets() {
        let prop = UniversalTwoBody::new(GM_SUN);
        let t0 = Epoch::from_mjd(60500.0, TimeScale::Tt);

        // Asteroid 1 (true object)
        let r1 = Vec3::new(2.3, 0.5, 0.18);
        let v1_mag = (GM_SUN / r1.norm()).sqrt();
        let orb1 = CartesianElements::new(
            r1,
            Vec3::new(-0.22 * v1_mag, 0.94 * v1_mag, 0.10 * v1_mag),
            Frame::Ecliptic,
        );

        // Asteroid 2 (distinct nearby background asteroid, shifted in sky & velocity)
        let orb2 = CartesianElements::new(
            r1 + Vec3::new(0.03, -0.025, 0.015),
            orb1.vel + Vec3::new(3e-4, -2e-4, 1.5e-4),
            Frame::Ecliptic,
        );

        let ens1 = make_synthetic_ensemble("TRK_A_TRUE", orb1, t0, 120, 5e-6, 1e-7, 11);
        let ens2 = make_synthetic_ensemble("TRK_A_FALSE", orb2, t0, 120, 5e-6, 1e-7, 22);

        // Tracklet B observed 12 days later belonging to Asteroid 1!
        let epochs_b = [
            t0.add_days(12.0),
            t0.add_days(12.02),
            t0.add_days(12.04),
            t0.add_days(12.06),
        ];
        let (trk_b, obs_b) =
            make_tracklet_from_orbit("TRK_B", &orb1, t0, &epochs_b, t0, 0.5, &prop);

        let ranked = ephemeris_linking(
            &[ens2.clone(), ens1.clone()],
            &trk_b,
            &obs_b,
            &prop,
            &EphemerisLinkingConfig::default(),
        )
        .unwrap();

        assert_eq!(ranked.len(), 2);
        let top = &ranked[0];
        let false_cand = &ranked[1];

        assert_eq!(top.designation_a, "TRK_A_TRUE");
        assert_eq!(false_cand.designation_a, "TRK_A_FALSE");
        assert!(
            top.match_score > 0.75,
            "true pair match_score too low: {}",
            top.match_score
        );
        assert!(
            false_cand.match_score < 0.05,
            "false pair match_score too high: {}",
            false_cand.match_score
        );
        assert!(
            top.mahalanobis_distance < 1.5,
            "true pair Mahalanobis too high: {}",
            top.mahalanobis_distance
        );
        assert!(
            false_cand.mahalanobis_distance > 50.0,
            "false pair Mahalanobis too low: {}",
            false_cand.mahalanobis_distance
        );
        assert!(top.overlap_fraction > 0.25);
        assert_eq!(false_cand.overlap_fraction, 0.0);
        assert!(top.min_reduced_chi2 < 1e-6);
    }

    #[test]
    fn test_orbit_linking_separates_true_and_false_inter_apparition_pairs() {
        let prop = UniversalTwoBody::new(GM_SUN);
        let t_app1 = Epoch::from_mjd(60000.0, TimeScale::Tt);
        let t_app2 = t_app1.add_days(400.0); // Next apparition ~13 months later!

        let r1 = Vec3::new(2.4, -0.4, 0.22);
        let v1_mag = (GM_SUN / r1.norm()).sqrt();
        let orb_true_1 = CartesianElements::new(
            r1,
            Vec3::new(0.18 * v1_mag, 0.95 * v1_mag, 0.12 * v1_mag),
            Frame::Ecliptic,
        );
        let orb_true_2 = prop.propagate_state(&orb_true_1, t_app1, t_app2).unwrap();

        // Distinct second asteroid at apparition 2.
        let orb_false_2 = CartesianElements::new(
            orb_true_2.pos + Vec3::new(0.012, -0.008, 0.006),
            orb_true_2.vel + Vec3::new(-1.5e-4, 1.2e-4, -0.8e-4),
            Frame::Ecliptic,
        );

        // Apparition 1 ensemble & Apparition 2 ensembles (true slightly shifted within 0.5 sigma).
        let ens_app1 = make_synthetic_ensemble("APP1_AST", orb_true_1, t_app1, 80, 1e-4, 1e-6, 101);
        let orb_true_2_noisy = CartesianElements::new(
            orb_true_2.pos + Vec3::new(2e-5, -1.5e-5, 1e-5),
            orb_true_2.vel + Vec3::new(1e-7, -1e-7, 0.5e-7),
            Frame::Ecliptic,
        );
        let ens_app2_true = make_synthetic_ensemble(
            "APP2_TRUE",
            orb_true_2_noisy,
            t_app2,
            80,
            1.2e-4,
            1.2e-6,
            102,
        );
        let ens_app2_false =
            make_synthetic_ensemble("APP2_FALSE", orb_false_2, t_app2, 80, 1.2e-4, 1.2e-6, 103);

        let ranked = orbit_linking(
            &[ens_app1],
            &[ens_app2_false, ens_app2_true.clone()],
            Some(&prop),
            &OrbitLinkingConfig {
                common_epoch: Some(t_app2),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(ranked.len(), 2);
        let true_link = &ranked[0];
        let false_link = &ranked[1];

        assert_eq!(true_link.designation_b, "APP2_TRUE");
        assert_eq!(false_link.designation_b, "APP2_FALSE");

        // Verify BOTH Gaussian (Bhattacharyya/Mahalanobis) AND non-Gaussian KDE overlap cleanly separate!
        // Note: over 400 days of Keplerian shear, ens_app1 stretches into an elongated banana while
        // ens_app2_true is isotropic, so covariance volume mismatch lowers raw BC to ~0.08–0.15,
        // still >10^5x higher than the distinct asteroid (<1e-6).
        assert!(
            true_link.mahalanobis_distance < 2.0,
            "true mahalanobis = {}",
            true_link.mahalanobis_distance
        );
        assert!(
            false_link.mahalanobis_distance > 20.0,
            "false mahalanobis = {}",
            false_link.mahalanobis_distance
        );
        assert!(
            true_link.bhattacharyya_coeff > 0.05,
            "true BC = {}",
            true_link.bhattacharyya_coeff
        );
        assert!(
            false_link.bhattacharyya_coeff < 1e-6,
            "false BC = {}",
            false_link.bhattacharyya_coeff
        );
        assert!(
            true_link.kde_overlap_normalized > 0.05,
            "true KDE overlap norm = {}",
            true_link.kde_overlap_normalized
        );
        assert!(
            false_link.kde_overlap_normalized < 1e-6,
            "false KDE overlap norm = {}",
            false_link.kde_overlap_normalized
        );
        assert!(true_link.match_score > 1000.0 * false_link.match_score.max(1e-12));

        // Also verify self-overlap at a common epoch equals 1.0 for both BC and normalized KDE.
        let self_link = orbit_link_pair(
            &ens_app2_true,
            0,
            &ens_app2_true,
            0,
            None,
            &OrbitLinkingConfig::default(),
        )
        .unwrap();
        assert!(self_link.mahalanobis_distance < 1e-12);
        assert!((self_link.bhattacharyya_coeff - 1.0).abs() < 1e-10);
        assert!((self_link.kde_overlap_normalized - 1.0).abs() < 1e-10);
        assert!((self_link.match_score - 1.0).abs() < 1e-10);
    }
}
