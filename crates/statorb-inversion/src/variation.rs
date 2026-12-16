//! Non-linear orbital uncertainty mapping and alternative Bayesian samplers:
//!
//! - **Covariance Sampling** (`covariance_sampling`): Gaussian or uniform k-sigma ellipsoid
//!   sampling via Cholesky decomposition with exact nonlinear importance weights.
//! - **Volume of Variation** (`volume_of_variation`, Muinonen et al. 2006): Principal-axis
//!   eigendecomposition (Jacobi rotation) with adaptive nonlinear bound scaling (`auto` mode)
//!   supporting both 1D Line of Variation (LoV) and 6D Volume of Variation (VoV).
//! - **Virtual Observation MCMC** (`virtual_observation_mcmc`, Muinonen et al. 2012):
//!   Metropolis-Hastings sampling in virtual observation space `(RA1, Dec1, rho1, RA2, Dec2, rho2)`
//!   mapped to orbits via universal-variable Lambert BVP to capture curved non-Gaussian tails.
//! - **Observation Sampling** (`observation_sampling`): Both Independence Metropolis-Hastings
//!   and Random-Walk Metropolis-Hastings perturbing astrometric observations within error bars.
//! - **Nelder-Mead Simplex** (`simplex_optimize`, Nelder & Mead 1965): Derivative-free 6D
//!   orbit chi-squared minimizer with reflection, expansion, contraction, shrink, and
//!   stall-detection restart.

use crate::lsq::{predict_sky_with_range, unit_vector_from_radec};
use crate::twopoint::{solve_lambert_continued_fraction, solve_lambert_izzo};
use crate::{OrbitEnsemble, SampleOrbit};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::{
    constants::{wrap_pi, GM_SUN, INV_C_DAY_AU, RAD_TO_ARCSEC, TWO_PI},
    CartesianElements, Epoch, Frame, Mat6, Orbit, OrbitalElements, Result, StatOrbError, Vec3,
    Vec6,
};
use statorb_dynamics::Propagator;
use statorb_ephem::ObserverState;
use statorb_io::{Observation, ObservationSet};

// ---------------------------------------------------------------------------
// Astrometric evaluation & linear algebra helpers
// ---------------------------------------------------------------------------

/// Result of evaluating a Cartesian orbit state against an observation set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Chi2Evaluation {
    pub chi2: f64,
    pub reduced_chi2: f64,
    pub rms_arcsec: f64,
    pub residuals_ra_arcsec: Vec<f64>,
    pub residuals_dec_arcsec: Vec<f64>,
    pub rho1_au: f64,
    pub rho2_au: f64,
    pub n_active: usize,
}

/// Predict topocentric Equatorial J2000 `(ra_rad, dec_rad, delta_au)` with iterative light-time correction.
pub fn predict_topocentric_radec(
    state: &CartesianElements,
    epoch: Epoch,
    observer: &ObserverState,
    propagator: &dyn Propagator,
) -> Result<(f64, f64, f64)> {
    predict_sky_with_range(state, epoch, observer.epoch, observer, propagator, true)
}

/// Evaluate correlated astrometric chi-squared of a Cartesian state against an observation set.
pub fn evaluate_chi2(
    state: &CartesianElements,
    epoch: Epoch,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
) -> Result<Chi2Evaluation> {
    if obs_set.observations.len() != observers.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "observation count ({}) does not match observer state count ({})",
            obs_set.observations.len(),
            observers.len()
        )));
    }

    let mut chi2 = 0.0;
    let mut residuals_ra_arcsec = Vec::with_capacity(obs_set.observations.len());
    let mut residuals_dec_arcsec = Vec::with_capacity(obs_set.observations.len());
    let mut sum_sq_arcsec = 0.0;
    let mut n_active = 0usize;
    let mut rho1_au = 0.0;
    let mut rho2_au = 0.0;

    for (obs, observer) in obs_set.observations.iter().zip(observers.iter()) {
        if !obs.active {
            residuals_ra_arcsec.push(0.0);
            residuals_dec_arcsec.push(0.0);
            continue;
        }
        if obs.sigma_ra_rad <= 0.0 || obs.sigma_dec_rad <= 0.0 {
            return Err(StatOrbError::InvalidArgument(
                "observation astrometric uncertainties must be strictly positive".into(),
            ));
        }

        let (ra_pred, dec_pred, rho) =
            predict_topocentric_radec(state, epoch, observer, propagator)?;
        if n_active == 0 {
            rho1_au = rho;
        }
        rho2_au = rho;
        n_active += 1;

        let d_ra_cos_dec = wrap_pi(obs.ra_rad - ra_pred) * obs.dec_rad.cos();
        let d_dec = obs.dec_rad - dec_pred;

        let u = d_ra_cos_dec / obs.sigma_ra_rad;
        let v = d_dec / obs.sigma_dec_rad;
        let corr = obs.corr_ra_dec.clamp(-0.999_999, 0.999_999);
        let denom = 1.0 - corr * corr;
        chi2 += (u * u - 2.0 * corr * u * v + v * v) / denom;

        let r_ra = d_ra_cos_dec * RAD_TO_ARCSEC;
        let r_dec = d_dec * RAD_TO_ARCSEC;
        residuals_ra_arcsec.push(r_ra);
        residuals_dec_arcsec.push(r_dec);
        sum_sq_arcsec += r_ra * r_ra + r_dec * r_dec;
    }

    if n_active == 0 {
        return Err(StatOrbError::InsufficientData(
            "no active observations for chi2 evaluation".into(),
        ));
    }

    let dof = (2 * n_active).saturating_sub(6).max(1) as f64;
    let reduced_chi2 = chi2 / dof;
    let rms_arcsec = (sum_sq_arcsec / (2 * n_active) as f64).sqrt();

    Ok(Chi2Evaluation {
        chi2,
        reduced_chi2,
        rms_arcsec,
        residuals_ra_arcsec,
        residuals_dec_arcsec,
        rho1_au,
        rho2_au,
        n_active,
    })
}

/// Symmetric 6x6 eigendecomposition `A = V * diag(eigenvalues) * V^T`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Eigen6 {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: [f64; 6],
    /// Unit eigenvectors corresponding to `eigenvalues` (each is a column of `V`).
    pub eigenvectors: [Vec6; 6],
}

/// Compute symmetric eigendecomposition of a 6x6 matrix via cyclic Jacobi rotations.
pub fn symmetric_eigen_6x6(mat: &Mat6) -> Result<Eigen6> {
    let mut a = [[0.0; 6]; 6];
    let mut max_abs = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            let val = 0.5 * (mat.0[i][j] + mat.0[j][i]);
            if !val.is_finite() {
                return Err(StatOrbError::InvalidArgument(
                    "non-finite entry in covariance matrix".into(),
                ));
            }
            a[i][j] = val;
            max_abs = max_abs.max(val.abs());
        }
    }

    let mut v = Mat6::IDENTITY.0;
    let tol = (max_abs * 1e-15).max(1e-30);

    for _sweep in 0..200 {
        // Find largest off-diagonal entry.
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                let off = val.abs();
                if off > max_off {
                    max_off = off;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= tol {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];

        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let rho = s / (1.0 + c);

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for k in 0..6 {
            if k != p && k != q {
                let akp = a[k][p];
                let akq = a[k][q];
                let new_akp = akp - s * (akq + rho * akp);
                let new_akq = akq + s * (akp - rho * akq);
                a[k][p] = new_akp;
                a[p][k] = new_akp;
                a[k][q] = new_akq;
                a[q][k] = new_akq;
            }
            let vkp = v[k][p];
            let vkq = v[k][q];
            v[k][p] = vkp - s * (vkq + rho * vkp);
            v[k][q] = vkq + s * (vkp - rho * vkq);
        }
    }

    let mut pairs: [(f64, Vec6); 6] = std::array::from_fn(|j| {
        let col = [v[0][j], v[1][j], v[2][j], v[3][j], v[4][j], v[5][j]];
        (a[j][j], Vec6(col))
    });
    pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));

    let eigenvalues = std::array::from_fn(|j| pairs[j].0);
    let eigenvectors = std::array::from_fn(|j| pairs[j].1);

    Ok(Eigen6 {
        eigenvalues,
        eigenvectors,
    })
}

/// Draw a standard normal variate `N(0, 1)` via Box-Muller transform.
#[inline]
fn sample_standard_normal<R: Rng>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (TWO_PI * u2).cos()
}

/// Normalize log-weights using the log-sum-exp trick.
fn normalize_log_weights(log_weights: &[f64]) -> Vec<f64> {
    if log_weights.is_empty() {
        return Vec::new();
    }
    let max_lw = log_weights
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        let w = 1.0 / log_weights.len() as f64;
        return vec![w; log_weights.len()];
    }
    let mut weights: Vec<f64> = log_weights
        .iter()
        .map(|&lw| {
            if lw.is_finite() {
                (lw - max_lw).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for w in &mut weights {
            *w /= sum;
        }
    } else {
        let w = 1.0 / weights.len() as f64;
        weights.fill(w);
    }
    weights
}

fn make_sample_orbit(
    designation: &str,
    epoch: Epoch,
    state: CartesianElements,
    eval: &Chi2Evaluation,
    weight: f64,
) -> SampleOrbit {
    SampleOrbit {
        orbit: Orbit::new(designation, epoch, OrbitalElements::Cartesian(state)),
        chi2: eval.chi2,
        weight,
        rho1_au: eval.rho1_au,
        rho2_au: eval.rho2_au,
    }
}

fn symmetrize_mat6(m: &Mat6) -> Mat6 {
    let mut out = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            out[i][j] = 0.5 * (m.0[i][j] + m.0[j][i]);
        }
    }
    Mat6(out)
}

fn vec6_add(a: Vec6, b: Vec6) -> Vec6 {
    Vec6(std::array::from_fn(|i| a.0[i] + b.0[i]))
}

fn vec6_sub(a: Vec6, b: Vec6) -> Vec6 {
    Vec6(std::array::from_fn(|i| a.0[i] - b.0[i]))
}

fn vec6_scale(a: Vec6, s: f64) -> Vec6 {
    Vec6(std::array::from_fn(|i| a.0[i] * s))
}

// ---------------------------------------------------------------------------
// 1. Covariance Sampling
// ---------------------------------------------------------------------------

/// Distribution used to propose orbits around the nominal state covariance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CovarianceSamplingMode {
    /// Draw from multivariate Gaussian `N(x0, (scale^2) * C)`.
    Gaussian { scale: f64 },
    /// Draw uniformly inside the 6D `k_sigma` hyper-ellipsoid `(x - x0)^T C^-1 (x - x0) <= k_sigma^2`.
    UniformEllipsoid { k_sigma: f64 },
}

impl Default for CovarianceSamplingMode {
    fn default() -> Self {
        Self::Gaussian { scale: 1.0 }
    }
}

/// Configuration for [`covariance_sampling`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CovarianceSamplingConfig {
    pub n_samples: usize,
    pub mode: CovarianceSamplingMode,
    /// Optional rejection threshold on `chi2 - best_chi2` (None keeps all valid evaluations).
    pub max_delta_chi2: Option<f64>,
    pub seed: Option<u64>,
}

impl Default for CovarianceSamplingConfig {
    fn default() -> Self {
        Self {
            n_samples: 1000,
            mode: CovarianceSamplingMode::default(),
            max_delta_chi2: None,
            seed: None,
        }
    }
}

/// Draw `N` sample orbits from `N(x0, C)` or a uniform `k`-sigma ellipsoid via Cholesky
/// decomposition, evaluate exact nonlinear chi-squared in parallel via `rayon`, and compute
/// importance weights `w_i proportional to exp(-0.5*(chi2_i - chi2_min)) / q(x_i)`.
pub fn covariance_sampling(
    nominal: &CartesianElements,
    epoch: Epoch,
    covariance: &Mat6,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
    config: &CovarianceSamplingConfig,
) -> Result<OrbitEnsemble> {
    if config.n_samples == 0 {
        return Err(StatOrbError::InvalidArgument(
            "n_samples must be at least 1".into(),
        ));
    }
    match config.mode {
        CovarianceSamplingMode::Gaussian { scale } if scale <= 0.0 || !scale.is_finite() => {
            return Err(StatOrbError::InvalidArgument(
                "Gaussian scale must be finite and positive".into(),
            ));
        }
        CovarianceSamplingMode::UniformEllipsoid { k_sigma }
            if k_sigma <= 0.0 || !k_sigma.is_finite() =>
        {
            return Err(StatOrbError::InvalidArgument(
                "k_sigma must be finite and positive".into(),
            ));
        }
        _ => {}
    }

    let chol = symmetrize_mat6(covariance).cholesky()?;
    let x0 = nominal.to_vec6();
    let frame = nominal.frame;

    let mut rng = match config.seed {
        Some(s) => ChaCha8Rng::seed_from_u64(s),
        None => ChaCha8Rng::from_os_rng(),
    };

    // Pre-generate candidate proposals (state, log_q_unnormalized) deterministically.
    let mut proposals: Vec<(CartesianElements, f64)> = Vec::with_capacity(config.n_samples);
    for _ in 0..config.n_samples {
        let z = Vec6(std::array::from_fn(|_| sample_standard_normal(&mut rng)));
        match config.mode {
            CovarianceSamplingMode::Gaussian { scale } => {
                let dx = chol.mul_vec(vec6_scale(z, scale));
                let state = CartesianElements::from_vec6(vec6_add(x0, dx), frame);
                // Proposal q(x) propto exp(-0.5 * ||z||^2) since x = x0 + scale * L * z.
                let log_q = -0.5 * z.dot(z);
                proposals.push((state, log_q));
            }
            CovarianceSamplingMode::UniformEllipsoid { k_sigma } => {
                let z_norm = z.norm().max(1e-15);
                let u: f64 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0);
                // Radius for uniform density in 6D unit ball is U^(1/6).
                let radius = k_sigma * u.powf(1.0 / 6.0);
                let dx = chol.mul_vec(vec6_scale(z, radius / z_norm));
                let state = CartesianElements::from_vec6(vec6_add(x0, dx), frame);
                // Uniform density inside the ellipsoid => constant log_q = 0.
                proposals.push((state, 0.0));
            }
        }
    }

    // Evaluate exact nonlinear chi-squared in parallel.
    let evaluated: Vec<Option<(CartesianElements, Chi2Evaluation, f64)>> = proposals
        .into_par_iter()
        .map(|(state, log_q)| {
            evaluate_chi2(&state, epoch, obs_set, observers, propagator)
                .ok()
                .map(|eval| (state, eval, log_q))
        })
        .collect();

    let mut valid: Vec<(CartesianElements, Chi2Evaluation, f64)> =
        evaluated.into_iter().flatten().collect();

    if valid.is_empty() {
        return Err(StatOrbError::ConvergenceFailure(
            "all covariance sampling trials failed to evaluate".into(),
        ));
    }

    let best_chi2 = valid
        .iter()
        .map(|(_, e, _)| e.chi2)
        .fold(f64::INFINITY, f64::min);

    if let Some(max_dchi2) = config.max_delta_chi2 {
        valid.retain(|(_, e, _)| (e.chi2 - best_chi2) <= max_dchi2);
        if valid.is_empty() {
            return Err(StatOrbError::ConvergenceFailure(
                "no covariance samples satisfied max_delta_chi2".into(),
            ));
        }
    }

    let log_weights: Vec<f64> = valid
        .iter()
        .map(|(_, eval, log_q)| -0.5 * (eval.chi2 - best_chi2) - log_q)
        .collect();
    let weights = normalize_log_weights(&log_weights);

    let accepted = valid.len();
    let samples: Vec<SampleOrbit> = valid
        .into_iter()
        .zip(weights)
        .map(|((state, eval, _), w)| {
            make_sample_orbit(&obs_set.designation, epoch, state, &eval, w)
        })
        .collect();

    Ok(OrbitEnsemble {
        designation: obs_set.designation.clone(),
        epoch,
        samples,
        best_chi2,
        n_trials: config.n_samples,
        acceptance_rate: accepted as f64 / config.n_samples as f64,
    })
}

// ---------------------------------------------------------------------------
// 2. Volume of Variation (Muinonen et al. 2006)
// ---------------------------------------------------------------------------

/// Sampling geometry for Volume of Variation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum VovMode {
    /// 1D Line of Variation (LoV) along the dominant principal axis (weakest direction).
    LineOfVariation { n_points: usize },
    /// Full 6D Volume of Variation (VoV) inside the adaptively scaled principal-axis ellipsoid.
    Full6D { n_samples: usize },
}

impl Default for VovMode {
    fn default() -> Self {
        Self::Full6D { n_samples: 1000 }
    }
}

/// Configuration for [`volume_of_variation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VovConfig {
    pub mode: VovMode,
    /// Target `delta_chi2 = chi2 - chi2_nominal` defining the uncertainty boundary
    /// (e.g., 12.59 for 95% in 6 DOF, 18.47 for 99.5% in 6 DOF, or 9.0 for 3-sigma 1D).
    pub delta_chi2_max: f64,
    /// If true (`auto` mode), adaptively adjust positive & negative scaling bounds along each
    /// principal axis so `chi2(x0 +/- s * sigma_j * v_j) - chi2_0 ~= delta_chi2_max`.
    pub auto_scale: bool,
    /// Fixed fallback/initial scaling bound in units of sigma when `auto_scale` is false
    /// (or starting guess when `auto_scale` is true).
    pub initial_sigma_bound: f64,
    /// Lower/upper safety clamp on adaptive sigma bounds.
    pub min_sigma_bound: f64,
    pub max_sigma_bound: f64,
    /// Maximum bracket/bisection iterations per direction during adaptive bound finding.
    pub max_adapt_iters: usize,
    pub seed: Option<u64>,
}

impl Default for VovConfig {
    fn default() -> Self {
        Self {
            mode: VovMode::default(),
            delta_chi2_max: 12.59, // ~95% confidence in 6D
            auto_scale: true,
            initial_sigma_bound: 3.0,
            min_sigma_bound: 0.25,
            max_sigma_bound: 50.0,
            max_adapt_iters: 24,
            seed: None,
        }
    }
}

/// Output of [`volume_of_variation`], wrapping the weighted [`OrbitEnsemble`] and eigen diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VovResult {
    pub ensemble: OrbitEnsemble,
    pub eigen: Eigen6,
    pub pos_bounds_sigma: [f64; 6],
    pub neg_bounds_sigma: [f64; 6],
    pub chi2_nominal: f64,
}

/// Adaptively bracket and bisect the step scale `s` along `dir` (with `sign` in `{+1, -1}`)
/// such that `chi2(x0 + sign * s * sigma * dir) - chi2_0 ~= target_dchi2`.
#[allow(clippy::too_many_arguments)]
fn adapt_axis_bound(
    x0: Vec6,
    frame: Frame,
    dir: Vec6,
    sigma: f64,
    sign: f64,
    chi2_0: f64,
    epoch: Epoch,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
    config: &VovConfig,
) -> f64 {
    let eval_dchi2 = |s: f64| -> Option<f64> {
        let x = vec6_add(x0, vec6_scale(dir, sign * s * sigma));
        let st = CartesianElements::from_vec6(x, frame);
        evaluate_chi2(&st, epoch, obs_set, observers, propagator)
            .ok()
            .map(|e| (e.chi2 - chi2_0).max(0.0))
    };

    let target = config.delta_chi2_max;
    let s_min = config.min_sigma_bound;
    let s_max = config.max_sigma_bound;
    let mut s = config.initial_sigma_bound.clamp(s_min, s_max);

    let Some(mut dchi2) = eval_dchi2(s) else {
        return s_min;
    };

    let mut lo = 0.0_f64;
    let mut hi = s_max;

    if dchi2 < target {
        lo = s;
        // Expand until we bracket target or hit s_max.
        for _ in 0..12 {
            let next = (s * 2.0).min(s_max);
            if (next - s).abs() < 1e-12 {
                hi = s_max;
                break;
            }
            s = next;
            match eval_dchi2(s) {
                Some(dc) if dc >= target => {
                    hi = s;
                    dchi2 = dc;
                    break;
                }
                Some(dc) => {
                    lo = s;
                    dchi2 = dc;
                }
                None => {
                    hi = s;
                    break;
                }
            }
        }
        if dchi2 < target && hi >= s_max {
            return s_max;
        }
    } else {
        hi = s;
        // Contract until we bracket below target or hit s_min.
        for _ in 0..12 {
            let next = (s * 0.5).max(s_min);
            if (next - s).abs() < 1e-12 {
                lo = 0.0;
                break;
            }
            s = next;
            match eval_dchi2(s) {
                Some(dc) if dc <= target => {
                    lo = s;
                    break;
                }
                Some(_) | None => {
                    hi = s;
                }
            }
        }
    }

    // Bisect between [lo, hi].
    for _ in 0..config.max_adapt_iters {
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-3 * mid.max(1.0) {
            return mid.clamp(s_min, s_max);
        }
        match eval_dchi2(mid) {
            Some(dc) if dc < target => lo = mid,
            Some(_) | None => hi = mid,
        }
    }

    (0.5 * (lo + hi)).clamp(s_min, s_max)
}

/// Map 1D/6D nonlinear orbital uncertainty via the Volume of Variation method
/// (Muinonen et al. 2006) along the principal axes of the covariance matrix.
pub fn volume_of_variation(
    nominal: &CartesianElements,
    epoch: Epoch,
    covariance: &Mat6,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
    config: &VovConfig,
) -> Result<VovResult> {
    if config.delta_chi2_max <= 0.0 || !config.delta_chi2_max.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "delta_chi2_max must be finite and positive".into(),
        ));
    }

    let eigen = symmetric_eigen_6x6(covariance)?;
    let sigmas: [f64; 6] = std::array::from_fn(|j| eigen.eigenvalues[j].max(0.0).sqrt());
    if sigmas[0] <= 0.0 {
        return Err(StatOrbError::Singular(
            "covariance matrix has no positive eigenvalues".into(),
        ));
    }

    let nom_eval = evaluate_chi2(nominal, epoch, obs_set, observers, propagator)?;
    let x0 = nominal.to_vec6();
    let frame = nominal.frame;

    let active_axes = match config.mode {
        VovMode::LineOfVariation { .. } => 1,
        VovMode::Full6D { .. } => 6,
    };

    let mut pos_bounds_sigma = [config.initial_sigma_bound; 6];
    let mut neg_bounds_sigma = [config.initial_sigma_bound; 6];

    if config.auto_scale {
        let adapted: Vec<(f64, f64)> = (0..active_axes)
            .into_par_iter()
            .map(|j| {
                if sigmas[j] <= 0.0 {
                    return (config.min_sigma_bound, config.min_sigma_bound);
                }
                let pos = adapt_axis_bound(
                    x0,
                    frame,
                    eigen.eigenvectors[j],
                    sigmas[j],
                    1.0,
                    nom_eval.chi2,
                    epoch,
                    obs_set,
                    observers,
                    propagator,
                    config,
                );
                let neg = adapt_axis_bound(
                    x0,
                    frame,
                    eigen.eigenvectors[j],
                    sigmas[j],
                    -1.0,
                    nom_eval.chi2,
                    epoch,
                    obs_set,
                    observers,
                    propagator,
                    config,
                );
                (pos, neg)
            })
            .collect();

        for (j, (pos, neg)) in adapted.into_iter().enumerate() {
            pos_bounds_sigma[j] = pos;
            neg_bounds_sigma[j] = neg;
        }
    }

    // Build candidate states along the LoV or within the 6D VoV domain.
    let candidates: Vec<(CartesianElements, f64)> = match config.mode {
        VovMode::LineOfVariation { n_points } => {
            if n_points < 2 {
                return Err(StatOrbError::InvalidArgument(
                    "LineOfVariation requires n_points >= 2".into(),
                ));
            }
            let a = -neg_bounds_sigma[0];
            let b = pos_bounds_sigma[0];
            let step = (b - a) / (n_points - 1) as f64;
            (0..n_points)
                .map(|k| {
                    let s = a + k as f64 * step;
                    let x = vec6_add(x0, vec6_scale(eigen.eigenvectors[0], s * sigmas[0]));
                    // Uniform spacing along the line -> equal volume element.
                    (CartesianElements::from_vec6(x, frame), 0.0)
                })
                .collect()
        }
        VovMode::Full6D { n_samples } => {
            if n_samples == 0 {
                return Err(StatOrbError::InvalidArgument(
                    "Full6D VoV requires n_samples >= 1".into(),
                ));
            }
            let mut rng = match config.seed {
                Some(s) => ChaCha8Rng::seed_from_u64(s),
                None => ChaCha8Rng::from_os_rng(),
            };
            let mut pts = Vec::with_capacity(n_samples);
            for _ in 0..n_samples {
                // Draw uniformly inside the 6D unit ball, then scale each half-axis
                // by its adapted positive/negative sigma bound (asymmetric VoV ellipsoid).
                let z = Vec6(std::array::from_fn(|_| sample_standard_normal(&mut rng)));
                let z_norm = z.norm().max(1e-15);
                let u: f64 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0);
                let r = u.powf(1.0 / 6.0);

                let mut dx = Vec6::ZERO;
                let mut log_jacobian = 0.0;
                for j in 0..6 {
                    let coord = (z.0[j] / z_norm) * r;
                    let bound = if coord >= 0.0 {
                        pos_bounds_sigma[j]
                    } else {
                        neg_bounds_sigma[j]
                    };
                    let step = coord * bound * sigmas[j];
                    dx = vec6_add(dx, vec6_scale(eigen.eigenvectors[j], step));
                    log_jacobian += (bound * sigmas[j]).max(1e-30).ln();
                }
                pts.push((
                    CartesianElements::from_vec6(vec6_add(x0, dx), frame),
                    log_jacobian,
                ));
            }
            pts
        }
    };

    let n_trials = candidates.len();
    let evaluated: Vec<Option<(CartesianElements, Chi2Evaluation, f64)>> = candidates
        .into_par_iter()
        .map(|(state, log_vol)| {
            evaluate_chi2(&state, epoch, obs_set, observers, propagator)
                .ok()
                .map(|eval| (state, eval, log_vol))
        })
        .collect();

    let valid: Vec<(CartesianElements, Chi2Evaluation, f64)> =
        evaluated.into_iter().flatten().collect();
    if valid.is_empty() {
        return Err(StatOrbError::ConvergenceFailure(
            "all VoV trials failed to evaluate".into(),
        ));
    }

    let best_chi2 = valid
        .iter()
        .map(|(_, e, _)| e.chi2)
        .fold(f64::INFINITY, f64::min);

    let log_weights: Vec<f64> = valid
        .iter()
        .map(|(_, e, log_vol)| -0.5 * (e.chi2 - best_chi2) + log_vol)
        .collect();
    let weights = normalize_log_weights(&log_weights);

    let accepted = valid.len();
    let samples: Vec<SampleOrbit> = valid
        .into_iter()
        .zip(weights)
        .map(|((state, eval, _), w)| {
            make_sample_orbit(&obs_set.designation, epoch, state, &eval, w)
        })
        .collect();

    Ok(VovResult {
        ensemble: OrbitEnsemble {
            designation: obs_set.designation.clone(),
            epoch,
            samples,
            best_chi2,
            n_trials,
            acceptance_rate: accepted as f64 / n_trials as f64,
        },
        eigen,
        pos_bounds_sigma,
        neg_bounds_sigma,
        chi2_nominal: nom_eval.chi2,
    })
}

// ---------------------------------------------------------------------------
// Lambert BVP wrapper for VOMCMC & Observation Sampling
// ---------------------------------------------------------------------------

/// Solve the 2-body Lambert boundary-value problem connecting `r1` at `t1` to `r2` at `t2`
/// (`dt = t2 - t1 > 0`), using `h_ref` (e.g. from nominal orbit) to choose the transfer branch.
/// Delegates to [`solve_lambert_continued_fraction`] (for short-way transfers) and
/// [`solve_lambert_izzo`]. Returns `(v1, v2)` in AU/day.
fn solve_lambert_branch(
    r1: Vec3,
    r2: Vec3,
    dt_days: f64,
    mu: f64,
    h_ref: Vec3,
) -> Result<(Vec3, Vec3)> {
    let cross = r1.cross(r2);
    let short_way = cross.dot(h_ref) >= 0.0;
    if short_way {
        if let Ok(sol) = solve_lambert_continued_fraction(r1, r2, dt_days, mu) {
            return Ok(sol);
        }
    }
    let prograde = if short_way {
        cross.z() >= 0.0
    } else {
        cross.z() < 0.0
    };
    solve_lambert_izzo(r1, r2, dt_days, mu, prograde, 0)?
        .into_iter()
        .next()
        .ok_or_else(|| StatOrbError::ConvergenceFailure("Izzo Lambert: no solution".into()))
}

/// Virtual observation 6-vector `[ra1, dec1, rho1, ra2, dec2, rho2]`.
#[derive(Debug, Clone, Copy)]
struct VirtualObsPair {
    ra1: f64,
    dec1: f64,
    rho1: f64,
    ra2: f64,
    dec2: f64,
    rho2: f64,
}

impl VirtualObsPair {
    fn to_array(self) -> [f64; 6] {
        [
            self.ra1, self.dec1, self.rho1, self.ra2, self.dec2, self.rho2,
        ]
    }

    fn from_array(a: [f64; 6]) -> Self {
        Self {
            ra1: a[0],
            dec1: a[1],
            rho1: a[2],
            ra2: a[3],
            dec2: a[4],
            rho2: a[5],
        }
    }
}

/// Map a virtual observation pair `(ra1, dec1, rho1, ra2, dec2, rho2)` to a heliocentric
/// `CartesianElements` at `target_epoch` via Lambert BVP + propagation.
#[allow(clippy::too_many_arguments)]
fn virtual_obs_to_state(
    v: VirtualObsPair,
    obs1: &ObserverState,
    obs2: &ObserverState,
    target_epoch: Epoch,
    frame: Frame,
    h_ref: Vec3,
    propagator: &dyn Propagator,
) -> Result<CartesianElements> {
    if v.rho1 <= 1e-4 || v.rho2 <= 1e-4 {
        return Err(StatOrbError::InvalidArgument(
            "topocentric range must be positive".into(),
        ));
    }

    let obs1_eq = Frame::rotate_vec3(obs1.pos_helio, obs1.frame, Frame::Equatorial);
    let obs2_eq = Frame::rotate_vec3(obs2.pos_helio, obs2.frame, Frame::Equatorial);
    let sun1_eq = Frame::rotate_vec3(obs1.sun_bary_vel, obs1.frame, Frame::Equatorial);
    let sun2_eq = Frame::rotate_vec3(obs2.sun_bary_vel, obs2.frame, Frame::Equatorial);
    let lt1 = v.rho1 * INV_C_DAY_AU;
    let lt2 = v.rho2 * INV_C_DAY_AU;
    let r1_eq = obs1_eq + unit_vector_from_radec(v.ra1, v.dec1) * v.rho1 + sun1_eq * lt1;
    let r2_eq = obs2_eq + unit_vector_from_radec(v.ra2, v.dec2) * v.rho2 + sun2_eq * lt2;

    let r1 = Frame::rotate_vec3(r1_eq, Frame::Equatorial, frame);
    let r2 = Frame::rotate_vec3(r2_eq, Frame::Equatorial, frame);

    let t1_emit = obs1.epoch.add_days(-lt1);
    let t2_emit = obs2.epoch.add_days(-lt2);
    let dt = t2_emit.sub_days(t1_emit);

    let (v1, _) = solve_lambert_branch(r1, r2, dt, GM_SUN, h_ref)?;
    let state_t1 = CartesianElements::new(r1, v1, frame);

    if (target_epoch.sub_days(t1_emit)).abs() < 1e-14 {
        Ok(state_t1)
    } else {
        propagator.propagate_state(&state_t1, t1_emit, target_epoch)
    }
}

/// Finite-difference `log |det(d(Cartesian)/d(VirtualObs))|` for volume-preserving MCMC prior.
#[allow(clippy::too_many_arguments)]
fn log_abs_jacobian_virtual_obs(
    v: VirtualObsPair,
    obs1: &ObserverState,
    obs2: &ObserverState,
    target_epoch: Epoch,
    frame: Frame,
    h_ref: Vec3,
    propagator: &dyn Propagator,
) -> Result<f64> {
    let base =
        virtual_obs_to_state(v, obs1, obs2, target_epoch, frame, h_ref, propagator)?.to_vec6();
    let arr = v.to_array();
    let steps = [
        1e-7 / v.dec1.cos().abs().max(0.1),
        1e-7,
        (1e-6 * v.rho1).max(1e-7),
        1e-7 / v.dec2.cos().abs().max(0.1),
        1e-7,
        (1e-6 * v.rho2).max(1e-7),
    ];

    let mut jac = [[0.0; 6]; 6];
    for j in 0..6 {
        let mut pert = arr;
        pert[j] += steps[j];
        let st = virtual_obs_to_state(
            VirtualObsPair::from_array(pert),
            obs1,
            obs2,
            target_epoch,
            frame,
            h_ref,
            propagator,
        )?
        .to_vec6();
        for i in 0..6 {
            jac[i][j] = (st.0[i] - base.0[i]) / steps[j];
        }
    }

    let det = Mat6(jac).determinant().abs();
    if det <= 0.0 || !det.is_finite() {
        return Err(StatOrbError::Singular(
            "singular virtual-observation Jacobian".into(),
        ));
    }
    // Account for solid-angle cos(dec1)*cos(dec2) spherical metric factor.
    let metric = (v.dec1.cos().abs() * v.dec2.cos().abs()).max(1e-12);
    Ok((det / metric).ln())
}

fn find_reference_pair(obs_set: &ObservationSet) -> Result<(usize, usize)> {
    let active_indices: Vec<usize> = obs_set
        .observations
        .iter()
        .enumerate()
        .filter_map(|(i, o)| if o.active { Some(i) } else { None })
        .collect();
    if active_indices.len() < 2 {
        return Err(StatOrbError::InsufficientData(
            "at least 2 active observations are required".into(),
        ));
    }
    let i1 = active_indices[0];
    let i2 = active_indices[active_indices.len() - 1];
    if obs_set.observations[i2]
        .epoch
        .sub_days(obs_set.observations[i1].epoch)
        <= 1e-9
    {
        return Err(StatOrbError::InvalidArgument(
            "reference observations must have distinct epochs".into(),
        ));
    }
    Ok((i1, i2))
}

// ---------------------------------------------------------------------------
// 3. Virtual Observation MCMC (Muinonen et al. 2012)
// ---------------------------------------------------------------------------

/// Configuration for [`virtual_observation_mcmc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VomcmcConfig {
    pub n_samples: usize,
    pub burn_in: usize,
    pub thin: usize,
    /// Proposal scale factor for sky-plane angles (in multiples of observation sigma).
    pub sky_step_scale: f64,
    /// Proposal standard deviation for topocentric ranges `rho1`, `rho2` (fraction of nominal rho).
    pub range_rel_sigma: f64,
    /// Minimum allowed topocentric range in AU.
    pub min_rho_au: f64,
    /// Maximum allowed topocentric range in AU.
    pub max_rho_au: f64,
    /// Include Jacobian `|det(dx/dv)|` for uniform prior in Cartesian orbital elements.
    pub include_jacobian: bool,
    /// Adapt proposal step scale during burn-in toward ~0.234 acceptance.
    pub adapt_burn_in: bool,
    /// Optional explicit reference observation indices `(idx1, idx2)`.
    pub ref_obs_pair: Option<(usize, usize)>,
    pub seed: Option<u64>,
}

impl Default for VomcmcConfig {
    fn default() -> Self {
        Self {
            n_samples: 500,
            burn_in: 200,
            thin: 2,
            sky_step_scale: 0.5,
            range_rel_sigma: 0.02,
            min_rho_au: 1e-3,
            max_rho_au: 200.0,
            include_jacobian: true,
            adapt_burn_in: true,
            ref_obs_pair: None,
            seed: None,
        }
    }
}

/// Virtual Observation MCMC (Muinonen et al. 2012): Metropolis-Hastings sampling over
/// perturbed virtual observation pairs `(ra1, dec1, rho1, ra2, dec2, rho2)` to map
/// non-Gaussian orbital uncertainty tails.
pub fn virtual_observation_mcmc(
    nominal: &CartesianElements,
    epoch: Epoch,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
    config: &VomcmcConfig,
) -> Result<OrbitEnsemble> {
    if config.n_samples == 0 || config.thin == 0 {
        return Err(StatOrbError::InvalidArgument(
            "n_samples and thin must be >= 1".into(),
        ));
    }
    if obs_set.observations.len() != observers.len() {
        return Err(StatOrbError::InvalidArgument(
            "observation and observer counts must match".into(),
        ));
    }

    let (idx1, idx2) = match config.ref_obs_pair {
        Some((a, b)) => {
            if a >= obs_set.observations.len() || b >= obs_set.observations.len() || a == b {
                return Err(StatOrbError::InvalidArgument(
                    "invalid ref_obs_pair indices".into(),
                ));
            }
            (a, b)
        }
        None => find_reference_pair(obs_set)?,
    };

    let obs1 = &obs_set.observations[idx1];
    let obs2 = &obs_set.observations[idx2];
    let observer1 = &observers[idx1];
    let observer2 = &observers[idx2];

    let (ra1_0, dec1_0, rho1_0) = predict_topocentric_radec(nominal, epoch, observer1, propagator)?;
    let (ra2_0, dec2_0, rho2_0) = predict_topocentric_radec(nominal, epoch, observer2, propagator)?;

    let h_ref = nominal.pos.cross(nominal.vel);
    let frame = nominal.frame;

    let mut cur_v = VirtualObsPair {
        ra1: ra1_0,
        dec1: dec1_0,
        rho1: rho1_0,
        ra2: ra2_0,
        dec2: dec2_0,
        rho2: rho2_0,
    };
    let mut cur_state =
        virtual_obs_to_state(cur_v, observer1, observer2, epoch, frame, h_ref, propagator)?;
    let mut cur_eval = evaluate_chi2(&cur_state, epoch, obs_set, observers, propagator)?;
    let cur_log_jac = if config.include_jacobian {
        log_abs_jacobian_virtual_obs(cur_v, observer1, observer2, epoch, frame, h_ref, propagator)?
    } else {
        0.0
    };
    let mut cur_log_post = -0.5 * cur_eval.chi2 + cur_log_jac;

    let mut rng = match config.seed {
        Some(s) => ChaCha8Rng::seed_from_u64(s),
        None => ChaCha8Rng::from_os_rng(),
    };

    let total_steps = config.burn_in + config.n_samples * config.thin;
    let mut step_mult = 1.0_f64;
    let mut accepted_total = 0usize;
    let mut accepted_post = 0usize;
    let mut post_steps = 0usize;
    let mut best_chi2 = cur_eval.chi2;

    let mut samples = Vec::with_capacity(config.n_samples);

    for step in 0..total_steps {
        let s_ra1 = config.sky_step_scale * obs1.sigma_ra_rad * step_mult;
        let s_dec1 = config.sky_step_scale * obs1.sigma_dec_rad * step_mult;
        let s_ra2 = config.sky_step_scale * obs2.sigma_ra_rad * step_mult;
        let s_dec2 = config.sky_step_scale * obs2.sigma_dec_rad * step_mult;
        let s_rho1 = (config.range_rel_sigma * rho1_0 * step_mult).max(1e-6);
        let s_rho2 = (config.range_rel_sigma * rho2_0 * step_mult).max(1e-6);

        let d_ra1 = sample_standard_normal(&mut rng) * s_ra1 / cur_v.dec1.cos().abs().max(0.1);
        let d_dec1 = sample_standard_normal(&mut rng) * s_dec1;
        let d_ra2 = sample_standard_normal(&mut rng) * s_ra2 / cur_v.dec2.cos().abs().max(0.1);
        let d_dec2 = sample_standard_normal(&mut rng) * s_dec2;
        let d_rho1 = sample_standard_normal(&mut rng) * s_rho1;
        let d_rho2 = sample_standard_normal(&mut rng) * s_rho2;

        let prop_v = VirtualObsPair {
            ra1: (cur_v.ra1 + d_ra1).rem_euclid(TWO_PI),
            dec1: (cur_v.dec1 + d_dec1).clamp(-1.56, 1.56),
            rho1: cur_v.rho1 + d_rho1,
            ra2: (cur_v.ra2 + d_ra2).rem_euclid(TWO_PI),
            dec2: (cur_v.dec2 + d_dec2).clamp(-1.56, 1.56),
            rho2: cur_v.rho2 + d_rho2,
        };

        let mut accept_prob = 0.0_f64;
        if prop_v.rho1 >= config.min_rho_au
            && prop_v.rho1 <= config.max_rho_au
            && prop_v.rho2 >= config.min_rho_au
            && prop_v.rho2 <= config.max_rho_au
        {
            if let Ok(prop_state) = virtual_obs_to_state(
                prop_v, observer1, observer2, epoch, frame, h_ref, propagator,
            ) {
                if let Ok(prop_eval) =
                    evaluate_chi2(&prop_state, epoch, obs_set, observers, propagator)
                {
                    let prop_log_jac = if config.include_jacobian {
                        log_abs_jacobian_virtual_obs(
                            prop_v, observer1, observer2, epoch, frame, h_ref, propagator,
                        )
                        .unwrap_or(f64::NEG_INFINITY)
                    } else {
                        0.0
                    };
                    if prop_log_jac.is_finite() {
                        let prop_log_post = -0.5 * prop_eval.chi2 + prop_log_jac;
                        let log_alpha = prop_log_post - cur_log_post;
                        accept_prob = if log_alpha >= 0.0 {
                            1.0
                        } else {
                            log_alpha.exp()
                        };
                        let u: f64 = rng.random::<f64>();
                        if u < accept_prob {
                            cur_v = prop_v;
                            cur_state = prop_state;
                            cur_eval = prop_eval;
                            cur_log_post = prop_log_post;
                            accepted_total += 1;
                            if step >= config.burn_in {
                                accepted_post += 1;
                            }
                            if cur_eval.chi2 < best_chi2 {
                                best_chi2 = cur_eval.chi2;
                            }
                        }
                    }
                }
            }
        }

        if config.adapt_burn_in && step < config.burn_in {
            let eta = ((step + 1) as f64).powf(-0.6);
            step_mult = (step_mult * (eta * (accept_prob - 0.234)).exp()).clamp(0.02, 50.0);
        }

        if step >= config.burn_in {
            post_steps += 1;
            if (step - config.burn_in).is_multiple_of(config.thin)
                && samples.len() < config.n_samples
            {
                let w = 1.0 / config.n_samples as f64;
                samples.push(make_sample_orbit(
                    &obs_set.designation,
                    epoch,
                    cur_state,
                    &cur_eval,
                    w,
                ));
            }
        }
    }

    let _ = accepted_total;
    let acceptance_rate = if post_steps > 0 {
        accepted_post as f64 / post_steps as f64
    } else {
        0.0
    };

    Ok(OrbitEnsemble {
        designation: obs_set.designation.clone(),
        epoch,
        samples,
        best_chi2,
        n_trials: total_steps,
        acceptance_rate,
    })
}

// ---------------------------------------------------------------------------
// 4. Observation Sampling (Independence MH & Random-Walk MH)
// ---------------------------------------------------------------------------

/// MCMC transition kernel for [`observation_sampling`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObservationSamplingMode {
    /// Independence Metropolis-Hastings drawing fresh astrometric perturbations from the
    /// observation error bars and range proposal at every step.
    IndependenceMh,
    /// Random-Walk Metropolis-Hastings perturbing the current astrometric/range state.
    RandomWalkMh,
}

/// Configuration for [`observation_sampling`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationSamplingConfig {
    pub mode: ObservationSamplingMode,
    pub n_samples: usize,
    pub burn_in: usize,
    pub thin: usize,
    /// Step scale in units of astrometric sigma (used for RandomWalkMh; for IndependenceMh
    /// scales the independent proposal width, default 1.0).
    pub obs_step_scale: f64,
    /// Relative standard deviation of range proposals around nominal `(rho1, rho2)`.
    pub range_rel_sigma: f64,
    pub min_rho_au: f64,
    pub max_rho_au: f64,
    pub ref_obs_pair: Option<(usize, usize)>,
    pub seed: Option<u64>,
}

impl Default for ObservationSamplingConfig {
    fn default() -> Self {
        Self {
            mode: ObservationSamplingMode::IndependenceMh,
            n_samples: 500,
            burn_in: 100,
            thin: 1,
            obs_step_scale: 1.0,
            range_rel_sigma: 0.015,
            min_rho_au: 1e-3,
            max_rho_au: 200.0,
            ref_obs_pair: None,
            seed: None,
        }
    }
}

/// Draw correlated 2D Gaussian sky perturbation `(d_ra_cos_dec, d_dec)` matching an observation's
/// `(sigma_ra_rad, sigma_dec_rad, corr_ra_dec)`.
fn sample_correlated_obs_noise<R: Rng>(obs: &Observation, scale: f64, rng: &mut R) -> (f64, f64) {
    let z1 = sample_standard_normal(rng);
    let z2 = sample_standard_normal(rng);
    let corr = obs.corr_ra_dec.clamp(-0.999_999, 0.999_999);
    let d_ra_cos_dec = scale * obs.sigma_ra_rad * z1;
    let d_dec = scale * obs.sigma_dec_rad * (corr * z1 + (1.0 - corr * corr).sqrt() * z2);
    (d_ra_cos_dec, d_dec)
}

/// Evaluate unnormalized log-density of `(ra, dec)` under the correlated Gaussian proposal
/// centered at `obs` with width `scale * sigma`.
fn log_obs_proposal_density(ra: f64, dec: f64, obs: &Observation, scale: f64) -> f64 {
    let d_ra_cos_dec = wrap_pi(ra - obs.ra_rad) * obs.dec_rad.cos();
    let d_dec = dec - obs.dec_rad;
    let u = d_ra_cos_dec / (scale * obs.sigma_ra_rad);
    let v = d_dec / (scale * obs.sigma_dec_rad);
    let corr = obs.corr_ra_dec.clamp(-0.999_999, 0.999_999);
    -0.5 * (u * u - 2.0 * corr * u * v + v * v) / (1.0 - corr * corr)
}

/// Observation Sampling using either Independence Metropolis-Hastings or Random-Walk
/// Metropolis-Hastings by perturbing observations within their astrometric error bars.
pub fn observation_sampling(
    nominal: &CartesianElements,
    epoch: Epoch,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
    config: &ObservationSamplingConfig,
) -> Result<OrbitEnsemble> {
    if config.n_samples == 0 || config.thin == 0 {
        return Err(StatOrbError::InvalidArgument(
            "n_samples and thin must be >= 1".into(),
        ));
    }
    if obs_set.observations.len() != observers.len() {
        return Err(StatOrbError::InvalidArgument(
            "observation and observer counts must match".into(),
        ));
    }

    let (idx1, idx2) = match config.ref_obs_pair {
        Some((a, b)) => {
            if a >= obs_set.observations.len() || b >= obs_set.observations.len() || a == b {
                return Err(StatOrbError::InvalidArgument(
                    "invalid ref_obs_pair indices".into(),
                ));
            }
            (a, b)
        }
        None => find_reference_pair(obs_set)?,
    };

    let obs1 = &obs_set.observations[idx1];
    let obs2 = &obs_set.observations[idx2];
    let observer1 = &observers[idx1];
    let observer2 = &observers[idx2];

    let (ra1_0, dec1_0, rho1_0) = predict_topocentric_radec(nominal, epoch, observer1, propagator)?;
    let (ra2_0, dec2_0, rho2_0) = predict_topocentric_radec(nominal, epoch, observer2, propagator)?;
    let h_ref = nominal.pos.cross(nominal.vel);
    let frame = nominal.frame;

    let drho_0 = rho2_0 - rho1_0;
    let dt_arc = observer2.epoch.sub_days(observer1.epoch).abs();
    let s_rho1 = (config.range_rel_sigma * rho1_0).max(1e-6);
    let s_drho = (s_rho1 * (dt_arc / 60.0).clamp(0.01, 1.0)).max(1e-6);

    // Parameterize ranges as (rho1, drho = rho2 - rho1), which has unit Jacobian determinant
    // and naturally aligns range proposals with the short-arc line of variation.
    let log_q_indep = |v: VirtualObsPair| -> f64 {
        let l1 = log_obs_proposal_density(v.ra1, v.dec1, obs1, config.obs_step_scale);
        let l2 = log_obs_proposal_density(v.ra2, v.dec2, obs2, config.obs_step_scale);
        let lr1 = -0.5 * ((v.rho1 - rho1_0) / s_rho1).powi(2);
        let lr2 = -0.5 * (((v.rho2 - v.rho1) - drho_0) / s_drho).powi(2);
        l1 + l2 + lr1 + lr2
    };

    let mut cur_v = VirtualObsPair {
        ra1: ra1_0,
        dec1: dec1_0,
        rho1: rho1_0,
        ra2: ra2_0,
        dec2: dec2_0,
        rho2: rho2_0,
    };
    let mut cur_state =
        virtual_obs_to_state(cur_v, observer1, observer2, epoch, frame, h_ref, propagator)?;
    let mut cur_eval = evaluate_chi2(&cur_state, epoch, obs_set, observers, propagator)?;
    let mut cur_log_q = log_q_indep(cur_v);

    let mut rng = match config.seed {
        Some(s) => ChaCha8Rng::seed_from_u64(s),
        None => ChaCha8Rng::from_os_rng(),
    };

    let total_steps = config.burn_in + config.n_samples * config.thin;
    let mut accepted_post = 0usize;
    let mut post_steps = 0usize;
    let mut best_chi2 = cur_eval.chi2;
    let mut samples = Vec::with_capacity(config.n_samples);

    for step in 0..total_steps {
        let prop_v = match config.mode {
            ObservationSamplingMode::IndependenceMh => {
                let (dra1_c, ddec1) =
                    sample_correlated_obs_noise(obs1, config.obs_step_scale, &mut rng);
                let (dra2_c, ddec2) =
                    sample_correlated_obs_noise(obs2, config.obs_step_scale, &mut rng);
                let rho1 = rho1_0 + sample_standard_normal(&mut rng) * s_rho1;
                let drho = drho_0 + sample_standard_normal(&mut rng) * s_drho;
                VirtualObsPair {
                    ra1: (obs1.ra_rad + dra1_c / obs1.dec_rad.cos().abs().max(0.1))
                        .rem_euclid(TWO_PI),
                    dec1: (obs1.dec_rad + ddec1).clamp(-1.56, 1.56),
                    rho1,
                    ra2: (obs2.ra_rad + dra2_c / obs2.dec_rad.cos().abs().max(0.1))
                        .rem_euclid(TWO_PI),
                    dec2: (obs2.dec_rad + ddec2).clamp(-1.56, 1.56),
                    rho2: rho1 + drho,
                }
            }
            ObservationSamplingMode::RandomWalkMh => {
                let (dra1_c, ddec1) =
                    sample_correlated_obs_noise(obs1, config.obs_step_scale, &mut rng);
                let (dra2_c, ddec2) =
                    sample_correlated_obs_noise(obs2, config.obs_step_scale, &mut rng);
                let rho1 = cur_v.rho1 + sample_standard_normal(&mut rng) * s_rho1;
                let drho = (cur_v.rho2 - cur_v.rho1) + sample_standard_normal(&mut rng) * s_drho;
                VirtualObsPair {
                    ra1: (cur_v.ra1 + dra1_c / cur_v.dec1.cos().abs().max(0.1)).rem_euclid(TWO_PI),
                    dec1: (cur_v.dec1 + ddec1).clamp(-1.56, 1.56),
                    rho1,
                    ra2: (cur_v.ra2 + dra2_c / cur_v.dec2.cos().abs().max(0.1)).rem_euclid(TWO_PI),
                    dec2: (cur_v.dec2 + ddec2).clamp(-1.56, 1.56),
                    rho2: rho1 + drho,
                }
            }
        };

        if prop_v.rho1 >= config.min_rho_au
            && prop_v.rho1 <= config.max_rho_au
            && prop_v.rho2 >= config.min_rho_au
            && prop_v.rho2 <= config.max_rho_au
        {
            if let Ok(prop_state) = virtual_obs_to_state(
                prop_v, observer1, observer2, epoch, frame, h_ref, propagator,
            ) {
                if let Ok(prop_eval) =
                    evaluate_chi2(&prop_state, epoch, obs_set, observers, propagator)
                {
                    let log_alpha = match config.mode {
                        ObservationSamplingMode::IndependenceMh => {
                            let prop_log_q = log_q_indep(prop_v);
                            (-0.5 * prop_eval.chi2 - prop_log_q)
                                - (-0.5 * cur_eval.chi2 - cur_log_q)
                        }
                        ObservationSamplingMode::RandomWalkMh => {
                            -0.5 * (prop_eval.chi2 - cur_eval.chi2)
                        }
                    };
                    let accept_prob = if log_alpha >= 0.0 {
                        1.0
                    } else {
                        log_alpha.exp()
                    };
                    let u: f64 = rng.random::<f64>();
                    if u < accept_prob {
                        cur_v = prop_v;
                        cur_state = prop_state;
                        cur_eval = prop_eval;
                        cur_log_q = log_q_indep(cur_v);
                        if step >= config.burn_in {
                            accepted_post += 1;
                        }
                        if cur_eval.chi2 < best_chi2 {
                            best_chi2 = cur_eval.chi2;
                        }
                    }
                }
            }
        }

        if step >= config.burn_in {
            post_steps += 1;
            if (step - config.burn_in).is_multiple_of(config.thin)
                && samples.len() < config.n_samples
            {
                let w = 1.0 / config.n_samples as f64;
                samples.push(make_sample_orbit(
                    &obs_set.designation,
                    epoch,
                    cur_state,
                    &cur_eval,
                    w,
                ));
            }
        }
    }

    let acceptance_rate = if post_steps > 0 {
        accepted_post as f64 / post_steps as f64
    } else {
        0.0
    };

    Ok(OrbitEnsemble {
        designation: obs_set.designation.clone(),
        epoch,
        samples,
        best_chi2,
        n_trials: total_steps,
        acceptance_rate,
    })
}

// ---------------------------------------------------------------------------
// 5. Nelder-Mead Simplex Optimizer (Nelder & Mead 1965)
// ---------------------------------------------------------------------------

/// Configuration for [`simplex_optimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimplexConfig {
    /// Default initial simplex step for position components `[x, y, z]` (AU).
    pub initial_step_pos_au: f64,
    /// Default initial simplex step for velocity components `[vx, vy, vz]` (AU/day).
    pub initial_step_vel_au_day: f64,
    /// Optional explicit per-component initial simplex edge lengths.
    pub initial_steps: Option<[f64; 6]>,
    pub max_iterations: usize,
    pub chi2_tol: f64,
    pub param_tol: f64,
    /// Maximum number of stall-detection restarts around the best vertex.
    pub max_restarts: usize,
    /// Number of iterations without sufficient improvement before triggering a restart.
    pub stall_window: usize,
    /// Standard Nelder-Mead reflection, expansion, contraction, and shrink coefficients.
    pub alpha: f64,
    pub gamma: f64,
    pub rho: f64,
    pub sigma: f64,
}

impl Default for SimplexConfig {
    fn default() -> Self {
        Self {
            initial_step_pos_au: 1e-3,
            initial_step_vel_au_day: 1e-5,
            initial_steps: None,
            max_iterations: 8000,
            chi2_tol: 1e-10,
            param_tol: 1e-10,
            max_restarts: 4,
            stall_window: 300,
            alpha: 1.0,
            gamma: 2.0,
            rho: 0.5,
            sigma: 0.5,
        }
    }
}

/// Result of [`simplex_optimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimplexResult {
    pub state: CartesianElements,
    pub epoch: Epoch,
    pub chi2: f64,
    pub reduced_chi2: f64,
    pub rms_arcsec: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub restarts: usize,
    pub converged: bool,
}

/// Derivative-free 6D Nelder-Mead simplex optimizer minimizing astrometric chi-squared,
/// with reflection, expansion, contraction, shrink, and stall-detection restarts.
pub fn simplex_optimize(
    initial: &CartesianElements,
    epoch: Epoch,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    propagator: &dyn Propagator,
    config: &SimplexConfig,
) -> Result<SimplexResult> {
    if config.max_iterations == 0 {
        return Err(StatOrbError::InvalidArgument(
            "max_iterations must be >= 1".into(),
        ));
    }

    let frame = initial.frame;
    let base_steps = config.initial_steps.unwrap_or([
        config.initial_step_pos_au,
        config.initial_step_pos_au,
        config.initial_step_pos_au,
        config.initial_step_vel_au_day,
        config.initial_step_vel_au_day,
        config.initial_step_vel_au_day,
    ]);

    let mut evaluations = 0usize;
    let mut eval_fn = |x: Vec6| -> f64 {
        evaluations += 1;
        let st = CartesianElements::from_vec6(x, frame);
        match evaluate_chi2(&st, epoch, obs_set, observers, propagator) {
            Ok(e) if e.chi2.is_finite() => e.chi2,
            _ => 1e300,
        }
    };

    let build_simplex =
        |center: Vec6, scale: f64, eval: &mut dyn FnMut(Vec6) -> f64| -> [(Vec6, f64); 7] {
            let mut verts = [(Vec6::ZERO, 0.0); 7];
            verts[0] = (center, eval(center));
            for j in 0..6 {
                let mut v = center;
                v.0[j] += base_steps[j] * scale;
                verts[j + 1] = (v, eval(v));
            }
            verts
        };

    let mut simplex = build_simplex(initial.to_vec6(), 1.0, &mut eval_fn);
    let mut total_iters = 0usize;
    let mut restarts = 0usize;
    let mut converged = false;
    let mut last_check_iter = 0usize;
    let mut last_check_best = simplex[0].1;

    while total_iters < config.max_iterations {
        simplex.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let f_best = simplex[0].1;
        let f_second_worst = simplex[5].1;
        let f_worst = simplex[6].1;

        let max_param_spread = (1..7)
            .map(|i| vec6_sub(simplex[i].0, simplex[0].0).norm())
            .fold(0.0_f64, f64::max);
        let f_spread = f_worst - f_best;

        if f_spread <= config.chi2_tol && max_param_spread <= config.param_tol {
            // Confirm convergence via a shrunk restart unless we already restarted recently.
            if restarts < config.max_restarts && f_best > config.chi2_tol {
                let restart_scale = 0.25_f64.powi((restarts + 1) as i32).max(1e-5);
                let prev_best = f_best;
                let best_x = simplex[0].0;
                simplex = build_simplex(best_x, restart_scale, &mut eval_fn);
                restarts += 1;
                last_check_iter = total_iters;
                last_check_best = prev_best;
                continue;
            }
            converged = true;
            break;
        }

        // Stall detection: if improvement over stall_window is negligible, restart simplex.
        if config.stall_window > 0 && total_iters >= last_check_iter + config.stall_window {
            let improvement = last_check_best - f_best;
            if improvement < config.chi2_tol * 10.0 && restarts < config.max_restarts {
                let restart_scale = 0.35_f64.powi((restarts + 1) as i32).max(1e-6);
                let best_x = simplex[0].0;
                simplex = build_simplex(best_x, restart_scale, &mut eval_fn);
                restarts += 1;
                last_check_iter = total_iters;
                last_check_best = f_best;
                continue;
            }
            last_check_iter = total_iters;
            last_check_best = f_best;
        }

        // Centroid of best 6 vertices.
        let mut centroid = Vec6::ZERO;
        for v in simplex.iter().take(6) {
            centroid = vec6_add(centroid, v.0);
        }
        centroid = vec6_scale(centroid, 1.0 / 6.0);

        let x_worst = simplex[6].0;
        let x_r = vec6_add(
            centroid,
            vec6_scale(vec6_sub(centroid, x_worst), config.alpha),
        );
        let f_r = eval_fn(x_r);

        if f_r < f_second_worst && f_r >= f_best {
            simplex[6] = (x_r, f_r);
        } else if f_r < f_best {
            let x_e = vec6_add(centroid, vec6_scale(vec6_sub(x_r, centroid), config.gamma));
            let f_e = eval_fn(x_e);
            if f_e < f_r {
                simplex[6] = (x_e, f_e);
            } else {
                simplex[6] = (x_r, f_r);
            }
        } else {
            let mut shrink = false;
            if f_r < f_worst {
                // Outside contraction.
                let x_c = vec6_add(centroid, vec6_scale(vec6_sub(x_r, centroid), config.rho));
                let f_c = eval_fn(x_c);
                if f_c <= f_r {
                    simplex[6] = (x_c, f_c);
                } else {
                    shrink = true;
                }
            } else {
                // Inside contraction.
                let x_c = vec6_add(
                    centroid,
                    vec6_scale(vec6_sub(x_worst, centroid), config.rho),
                );
                let f_c = eval_fn(x_c);
                if f_c < f_worst {
                    simplex[6] = (x_c, f_c);
                } else {
                    shrink = true;
                }
            }

            if shrink {
                let x0 = simplex[0].0;
                for v in simplex.iter_mut().skip(1) {
                    let shrunk = vec6_add(x0, vec6_scale(vec6_sub(v.0, x0), config.sigma));
                    let f_s = eval_fn(shrunk);
                    *v = (shrunk, f_s);
                }
            }
        }

        total_iters += 1;
    }

    simplex.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let best_state = CartesianElements::from_vec6(simplex[0].0, frame);
    let final_eval = evaluate_chi2(&best_state, epoch, obs_set, observers, propagator)?;

    Ok(SimplexResult {
        state: best_state,
        epoch,
        chi2: final_eval.chi2,
        reduced_chi2: final_eval.reduced_chi2,
        rms_arcsec: final_eval.rms_arcsec,
        iterations: total_iters,
        evaluations,
        restarts,
        converged,
    })
}

// ---------------------------------------------------------------------------
// Self-contained tests with 2-body universal propagator
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use statorb_core::{constants::ARCSEC_TO_RAD, TimeScale};
    use statorb_dynamics::UniversalTwoBody;

    fn earth_circular_observer(epoch: Epoch, t0: Epoch) -> ObserverState {
        let dt = epoch.sub_days(t0);
        let n = GM_SUN.sqrt(); // a = 1 AU
        let theta = 0.4 + n * dt;
        let pos = Vec3::new(theta.cos(), theta.sin(), 0.0);
        let vel = Vec3::new(-n * theta.sin(), n * theta.cos(), 0.0);
        ObserverState::new(epoch, pos, vel, Frame::Ecliptic)
    }

    fn synthetic_main_belt_scenario(
        n_obs: usize,
        arc_days: f64,
        sigma_arcsec: f64,
    ) -> (
        CartesianElements,
        Epoch,
        ObservationSet,
        Vec<ObserverState>,
        UniversalTwoBody,
    ) {
        let prop = UniversalTwoBody::new(GM_SUN);
        let t0 = Epoch::from_mjd(60000.0, TimeScale::Tt);
        // Main-belt asteroid around a ~ 2.5 AU, mildly eccentric & inclined.
        let r0 = Vec3::new(2.2, 0.7, 0.25);
        let v_circ = (GM_SUN / r0.norm()).sqrt();
        let v0 = Vec3::new(-0.32 * v_circ, 0.91 * v_circ, 0.14 * v_circ);
        let true_state = CartesianElements::new(r0, v0, Frame::Ecliptic);

        let sigma_rad = sigma_arcsec * ARCSEC_TO_RAD;
        let mut observations = Vec::with_capacity(n_obs);
        let mut observers = Vec::with_capacity(n_obs);

        for k in 0..n_obs {
            let dt = if n_obs > 1 {
                arc_days * (k as f64) / ((n_obs - 1) as f64)
            } else {
                0.0
            };
            let ep = t0.add_days(dt);
            let obs_state = earth_circular_observer(ep, t0);
            let (ra, dec, _) =
                predict_topocentric_radec(&true_state, t0, &obs_state, &prop).unwrap();
            observers.push(obs_state);
            observations.push(Observation {
                designation: "2026 TEST".into(),
                epoch: ep,
                ra_rad: ra,
                dec_rad: dec,
                sigma_ra_rad: sigma_rad,
                sigma_dec_rad: sigma_rad,
                corr_ra_dec: 0.0,
                mag: Some(18.5),
                mag_band: Some("V".into()),
                mag_sigma: Some(0.1),
                obs_code: "500".into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            });
        }

        (
            true_state,
            t0,
            ObservationSet::new("2026 TEST", observations),
            observers,
            prop,
        )
    }

    fn diagonal_covariance(pos_sigma: f64, vel_sigma: f64) -> Mat6 {
        let mut m = [[0.0; 6]; 6];
        for i in 0..3 {
            m[i][i] = pos_sigma * pos_sigma;
            m[i + 3][i + 3] = vel_sigma * vel_sigma;
        }
        Mat6(m)
    }

    #[test]
    fn test_jacobi_symmetric_eigen_6x6() {
        let mut a = [[0.0; 6]; 6];
        for i in 0..6 {
            a[i][i] = (i + 1) as f64 * 2.0;
            for j in (i + 1)..6 {
                let v = 0.15 * ((i + j) as f64 - 2.0);
                a[i][j] = v;
                a[j][i] = v;
            }
        }
        let mat = Mat6(a);
        let eig = symmetric_eigen_6x6(&mat).unwrap();

        // Eigenvalues strictly descending.
        for i in 0..5 {
            assert!(eig.eigenvalues[i] >= eig.eigenvalues[i + 1]);
        }
        // Reconstruct V * Lambda * V^T == A.
        for i in 0..6 {
            for j in 0..6 {
                let mut recon = 0.0;
                for k in 0..6 {
                    recon +=
                        eig.eigenvalues[k] * eig.eigenvectors[k].0[i] * eig.eigenvectors[k].0[j];
                }
                assert!(
                    (recon - mat.0[i][j]).abs() < 1e-12,
                    "mismatch at ({i},{j}): {recon} vs {}",
                    mat.0[i][j]
                );
            }
        }
    }

    #[test]
    fn test_lambert_roundtrip() {
        let (true_state, t0, _, _, prop) = synthetic_main_belt_scenario(2, 20.0, 0.5);
        let t2 = t0.add_days(20.0);
        let s2 = prop.propagate_state(&true_state, t0, t2).unwrap();
        let h_ref = true_state.pos.cross(true_state.vel);
        let (v1, v2) = solve_lambert_branch(true_state.pos, s2.pos, 20.0, GM_SUN, h_ref).unwrap();
        assert!((v1 - true_state.vel).norm() < 1e-11);
        assert!((v2 - s2.vel).norm() < 1e-11);
    }

    #[test]
    fn test_covariance_sampling_gaussian_and_ellipsoid() {
        let (true_state, t0, obs_set, observers, prop) = synthetic_main_belt_scenario(6, 20.0, 0.5);
        let cov = diagonal_covariance(1e-5, 1e-7);

        let ens_g = covariance_sampling(
            &true_state,
            t0,
            &cov,
            &obs_set,
            &observers,
            &prop,
            &CovarianceSamplingConfig {
                n_samples: 200,
                mode: CovarianceSamplingMode::Gaussian { scale: 1.0 },
                max_delta_chi2: None,
                seed: Some(42),
            },
        )
        .unwrap();
        assert_eq!(ens_g.samples.len(), 200);
        let sum_w: f64 = ens_g.samples.iter().map(|s| s.weight).sum();
        assert!((sum_w - 1.0).abs() < 1e-12);
        assert!(ens_g.best_chi2 < 50.0);

        let ens_u = covariance_sampling(
            &true_state,
            t0,
            &cov,
            &obs_set,
            &observers,
            &prop,
            &CovarianceSamplingConfig {
                n_samples: 150,
                mode: CovarianceSamplingMode::UniformEllipsoid { k_sigma: 3.0 },
                max_delta_chi2: None,
                seed: Some(43),
            },
        )
        .unwrap();
        assert_eq!(ens_u.samples.len(), 150);
        let sum_wu: f64 = ens_u.samples.iter().map(|s| s.weight).sum();
        assert!((sum_wu - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_volume_of_variation_lov_and_full_6d() {
        let (true_state, t0, obs_set, observers, prop) = synthetic_main_belt_scenario(6, 25.0, 0.5);
        let cov = diagonal_covariance(2e-5, 2e-7);

        // 1D Line of Variation with auto scaling.
        let lov = volume_of_variation(
            &true_state,
            t0,
            &cov,
            &obs_set,
            &observers,
            &prop,
            &VovConfig {
                mode: VovMode::LineOfVariation { n_points: 41 },
                delta_chi2_max: 9.0,
                auto_scale: true,
                initial_sigma_bound: 2.0,
                seed: Some(7),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(lov.ensemble.samples.len(), 41);
        assert!(lov.chi2_nominal < 1e-8);
        assert!(lov.pos_bounds_sigma[0] > 0.0 && lov.neg_bounds_sigma[0] > 0.0);
        // Verify that the adapted positive endpoint hits ~delta_chi2_max (within bracket tolerance).
        let end_x = vec6_add(
            true_state.to_vec6(),
            vec6_scale(
                lov.eigen.eigenvectors[0],
                lov.pos_bounds_sigma[0] * lov.eigen.eigenvalues[0].sqrt(),
            ),
        );
        let end_eval = evaluate_chi2(
            &CartesianElements::from_vec6(end_x, Frame::Ecliptic),
            t0,
            &obs_set,
            &observers,
            &prop,
        )
        .unwrap();
        assert!(
            (end_eval.chi2 - 9.0).abs() < 0.5,
            "adapted VoV endpoint chi2 = {} (expected ~9.0)",
            end_eval.chi2
        );

        // Full 6D Volume of Variation.
        let vov = volume_of_variation(
            &true_state,
            t0,
            &cov,
            &obs_set,
            &observers,
            &prop,
            &VovConfig {
                mode: VovMode::Full6D { n_samples: 120 },
                delta_chi2_max: 12.59,
                auto_scale: true,
                seed: Some(8),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(vov.ensemble.samples.len(), 120);
        let sum_w: f64 = vov.ensemble.samples.iter().map(|s| s.weight).sum();
        assert!((sum_w - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_virtual_observation_mcmc() {
        let (true_state, t0, obs_set, observers, prop) = synthetic_main_belt_scenario(5, 10.0, 0.5);

        let ens = virtual_observation_mcmc(
            &true_state,
            t0,
            &obs_set,
            &observers,
            &prop,
            &VomcmcConfig {
                n_samples: 80,
                burn_in: 60,
                thin: 1,
                sky_step_scale: 0.4,
                range_rel_sigma: 0.005,
                include_jacobian: true,
                adapt_burn_in: true,
                seed: Some(123),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(ens.samples.len(), 80);
        assert!(ens.best_chi2 < 1.0, "best_chi2 = {}", ens.best_chi2);
        assert!(
            ens.acceptance_rate > 0.05 && ens.acceptance_rate < 0.95,
            "acceptance_rate = {}",
            ens.acceptance_rate
        );
        let sum_w: f64 = ens.samples.iter().map(|s| s.weight).sum();
        assert!((sum_w - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_observation_sampling_both_modes() {
        let (true_state, t0, obs_set, observers, prop) = synthetic_main_belt_scenario(5, 8.0, 0.5);

        let ens_indep = observation_sampling(
            &true_state,
            t0,
            &obs_set,
            &observers,
            &prop,
            &ObservationSamplingConfig {
                mode: ObservationSamplingMode::IndependenceMh,
                n_samples: 80,
                burn_in: 30,
                thin: 1,
                obs_step_scale: 1.0,
                range_rel_sigma: 0.003,
                seed: Some(201),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ens_indep.samples.len(), 80);
        assert!(ens_indep.acceptance_rate > 0.05);

        let ens_rw = observation_sampling(
            &true_state,
            t0,
            &obs_set,
            &observers,
            &prop,
            &ObservationSamplingConfig {
                mode: ObservationSamplingMode::RandomWalkMh,
                n_samples: 80,
                burn_in: 30,
                thin: 1,
                obs_step_scale: 0.5,
                range_rel_sigma: 0.002,
                seed: Some(202),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ens_rw.samples.len(), 80);
        assert!(ens_rw.acceptance_rate > 0.05);
    }

    #[test]
    fn test_simplex_recovers_perturbed_orbit_sub_micro_au() {
        let (true_state, t0, obs_set, observers, prop) =
            synthetic_main_belt_scenario(10, 60.0, 0.2);

        // Perturb initial state by ~2e-3 AU in position and ~5e-5 AU/day in velocity.
        let perturbed = CartesianElements::new(
            true_state.pos + Vec3::new(1.5e-3, -1.2e-3, 0.8e-3),
            true_state.vel + Vec3::new(-3.0e-5, 2.5e-5, -1.5e-5),
            Frame::Ecliptic,
        );

        let res = simplex_optimize(
            &perturbed,
            t0,
            &obs_set,
            &observers,
            &prop,
            &SimplexConfig {
                initial_step_pos_au: 2e-3,
                initial_step_vel_au_day: 5e-5,
                max_iterations: 15_000,
                chi2_tol: 1e-12,
                param_tol: 1e-12,
                max_restarts: 5,
                stall_window: 400,
                ..Default::default()
            },
        )
        .unwrap();

        let pos_err_au = (res.state.pos - true_state.pos).norm();
        let vel_err = (res.state.vel - true_state.vel).norm();
        assert!(
            pos_err_au < 1e-6,
            "simplex pos error {pos_err_au:.3e} AU (chi2 = {:.3e}, iters = {}, restarts = {})",
            res.chi2,
            res.iterations,
            res.restarts
        );
        assert!(vel_err < 1e-7, "simplex vel error {vel_err:.3e} AU/day");
        assert!(res.chi2 < 1e-5, "simplex final chi2 = {}", res.chi2);
    }
}
