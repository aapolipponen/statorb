//! Survey-scale tracklet linking via **HelioLinC3D** (Holman et al. 2018, *AJ* 156, 135)
//! and **Admissible Region** boundary analysis (Milani et al. 2004, *A&A* 421, 749–765).
//!
//! # Pipeline
//! 1. [`build_tracklet`]: weighted linear regression of astrometric `(RA, Dec)` against
//!    `t - t_mid` (handling RA `0 / 2pi` wrap-around) to produce an attributable
//!    `(\alpha, \delta, \dot{\alpha}, \dot{\delta})` and J2000 Equatorial heliocentric
//!    observer state at midpoint epoch `t_mid`.
//! 2. [`admissible_region_rho_dot_bounds`] / [`admissible_region_bounds`]: exact analytical
//!    quadratic bounds on topocentric range-rate `\dot{\rho}` for bound heliocentric
//!    orbits (`E(\rho, \dot{\rho}) <= 0`).
//! 3. [`heliolinc_link_tracklets`]:
//!    - Sweeps `(r_shell, rdot_shell)` hypotheses in parallel (`rayon`).
//!    - Solves exact geometric ray-sphere intersection `|q + \rho \hat{u}|^2 = r_shell^2`
//!      and radial-velocity constraint `r_h . v_h = r_shell * rdot_shell` to lift each
//!      4D tracklet to a 6D heliocentric state.
//!    - Propagates every state to `config.ref_epoch` using [`UniversalTwoBody`].
//!    - Clusters propagated states in **O(N)** time via a 3D spatial hash over the unit
//!      heliocentric direction `\hat{r}_ref` (querying only the 27 neighboring grid cells)
//!      coupled with a 3D velocity-matching criterion.
//!    - Deduplicates candidate tracklet clusters and verifies each with two-point Lambert
//!      ([`crate::twopoint::solve_lambert_izzo`]) + two-body differential correction
//!      ([`crate::lsq::differential_correction`]), retaining only linkages with
//!      `rms_arcsec <= config.max_rms_arcsec`.

use crate::lsq::{
    differential_correction, observation_weight, predict_sky, sky_residual, unit_vector_from_radec,
    LeastSquaresConfig,
};
use crate::twopoint::solve_lambert_izzo;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::constants::{wrap_pi, wrap_two_pi, GM_SUN, INV_C_DAY_AU, RAD_TO_ARCSEC};
use statorb_core::{CartesianElements, Epoch, Frame, Result, StatOrbError, Vec3};
use statorb_dynamics::{Propagator, UniversalTwoBody};
use statorb_ephem::ObserverState;
use statorb_io::{Observation, ObservationSet};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::FRAC_PI_2;

// ---------------------------------------------------------------------------
// Public data structures
// ---------------------------------------------------------------------------

/// Short-arc astrometric tracklet summarized as an attributable at its midpoint epoch.
///
/// `ra_rad`, `dec_rad`, `ra_dot_rad_day` (`d(RA)/dt`, plain coordinate rate),
/// `dec_dot_rad_day` (`d(Dec)/dt`), `observer_pos_au`, and `observer_vel_au_day`
/// are all expressed in the J2000 Equatorial (ICRF) heliocentric frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tracklet {
    pub id: usize,
    pub designation: String,
    pub epoch: Epoch,
    pub ra_rad: f64,
    pub dec_rad: f64,
    pub ra_dot_rad_day: f64,
    pub dec_dot_rad_day: f64,
    pub observer_pos_au: Vec3,
    pub observer_vel_au_day: Vec3,
    pub observations: Vec<Observation>,
}

/// Bounding box of the Milani et al. (2004) bound-energy Admissible Region in `(\rho, \dot{\rho})`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdmissibleRegionBounds {
    pub rho_min_au: f64,
    pub rho_max_au: f64,
    pub rhodot_min_au_day: f64,
    pub rhodot_max_au_day: f64,
}

/// Configuration for [`heliolinc_link_tracklets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelioLinCConfig {
    /// Common heliocentric reference epoch to which all hypotheses are propagated.
    pub ref_epoch: Epoch,
    /// Hypothesized heliocentric distance shells (AU).
    pub r_shells_au: Vec<f64>,
    /// Hypothesized heliocentric radial velocity shells (AU/day).
    pub rdot_shells_au_day: Vec<f64>,
    /// Angular clustering radius on the propagated heliocentric unit sphere (radians).
    pub cluster_radius_rad: f64,
    /// Maximum 3D heliocentric velocity difference at `ref_epoch` (AU/day).
    pub velocity_tol_au_day: f64,
    /// Minimum number of distinct tracklets required to form a linkage.
    pub min_tracklets: usize,
    /// Maximum astrometric RMS residual (arcsec) accepted by final two-body verification.
    pub max_rms_arcsec: f64,
}

impl Default for HelioLinCConfig {
    fn default() -> Self {
        Self::with_ref_epoch(Epoch::J2000)
    }
}

impl HelioLinCConfig {
    /// Construct a default survey configuration (NEO + main-belt shells) at `ref_epoch`.
    pub fn with_ref_epoch(ref_epoch: Epoch) -> Self {
        Self {
            ref_epoch,
            r_shells_au: vec![1.1, 1.3, 1.6, 2.0, 2.4, 2.8, 3.2, 3.8],
            rdot_shells_au_day: vec![-0.004, 0.0, 0.004],
            cluster_radius_rad: 0.008,
            velocity_tol_au_day: 0.003,
            min_tracklets: 3,
            max_rms_arcsec: 2.5,
        }
    }
}

/// Verified multi-night tracklet linkage returned by [`heliolinc_link_tracklets`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateLinkage {
    /// Sorted IDs (`Tracklet::id`) of the linked tracklets.
    pub tracklet_ids: Vec<usize>,
    /// Fitted heliocentric Cartesian orbit at `epoch` (J2000 Equatorial).
    pub orbit: CartesianElements,
    /// Epoch of `orbit` (`config.ref_epoch`).
    pub epoch: Epoch,
    /// Astrometric RMS residual across all active observations in the linkage (arcsec).
    pub rms_arcsec: f64,
    /// Weighted astrometric chi-squared across all active observations.
    pub chi2: f64,
    /// Heliocentric shell radius (AU) that seeded this linkage.
    pub shell_r_au: f64,
}

// ---------------------------------------------------------------------------
// Internal geometry helpers
// ---------------------------------------------------------------------------

/// Unit line-of-sight vector `\hat{u}` and its time derivative `\dot{\hat{u}}`
/// in J2000 Equatorial coordinates.
#[inline]
fn los_and_rate(tracklet: &Tracklet) -> (Vec3, Vec3) {
    let (sa, ca) = tracklet.ra_rad.sin_cos();
    let (sd, cd) = tracklet.dec_rad.sin_cos();
    let u = Vec3::new(cd * ca, cd * sa, sd);
    let ra_dot = tracklet.ra_dot_rad_day;
    let dec_dot = tracklet.dec_dot_rad_day;
    let u_dot = Vec3::new(
        -cd * sa * ra_dot - sd * ca * dec_dot,
        cd * ca * ra_dot - sd * sa * dec_dot,
        cd * dec_dot,
    );
    (u, u_dot)
}

#[inline]
fn quad2(w: &[[f64; 2]; 2], r: &[f64; 2]) -> f64 {
    r[0] * (w[0][0] * r[0] + w[0][1] * r[1]) + r[1] * (w[1][0] * r[0] + w[1][1] * r[1])
}

/// Weighted linear regression `y(dt) = intercept + slope * dt`.
fn weighted_linear_fit(dt: &[f64], y: &[f64], w: &[f64]) -> Result<(f64, f64)> {
    let mut s = 0.0;
    let mut st = 0.0;
    let mut stt = 0.0;
    let mut sy = 0.0;
    let mut sty = 0.0;
    for i in 0..dt.len() {
        let wi = w[i];
        let ti = dt[i];
        let yi = y[i];
        s += wi;
        st += wi * ti;
        stt += wi * ti * ti;
        sy += wi * yi;
        sty += wi * ti * yi;
    }
    let det = s * stt - st * st;
    if !det.is_finite() || det <= 1e-30 {
        return Err(StatOrbError::InsufficientData(
            "tracklet observations lack sufficient time span for rate regression".into(),
        ));
    }
    let intercept = (stt * sy - st * sty) / det;
    let slope = (s * sty - st * sy) / det;
    if !intercept.is_finite() || !slope.is_finite() {
        return Err(StatOrbError::ConvergenceFailure(
            "non-finite regression result in build_tracklet".into(),
        ));
    }
    Ok((intercept, slope))
}

/// Interpolate heliocentric observer state (in J2000 Equatorial) at `t_mid` from sorted samples.
fn interpolate_observer_equatorial(
    obs_times: &[Epoch],
    obs_states: &[&ObserverState],
    t_mid: Epoch,
) -> (Vec3, Vec3) {
    let n = obs_times.len();
    let to_eq = |st: &ObserverState| {
        (
            Frame::rotate_vec3(st.pos_helio, st.frame, Frame::Equatorial),
            Frame::rotate_vec3(st.vel_helio, st.frame, Frame::Equatorial),
        )
    };
    if n == 1 {
        return to_eq(obs_states[0]);
    }

    // Locate bracketing index k such that obs_times[k] <= t_mid <= obs_times[k+1].
    let mut k = 0usize;
    for (i, t) in obs_times.iter().enumerate().take(n - 1) {
        if t.sub_days(t_mid) <= 0.0 {
            k = i;
        }
    }
    let t0 = obs_times[k];
    let t1 = obs_times[k + 1];
    let h = t1.sub_days(t0);
    let (r0, v0) = to_eq(obs_states[k]);
    let (r1, v1) = to_eq(obs_states[k + 1]);
    if h.abs() < 1e-12 {
        return ((r0 + r1) * 0.5, (v0 + v1) * 0.5);
    }

    let s = (t_mid.sub_days(t0) / h).clamp(0.0, 1.0);
    // Use cubic Hermite when observer positions & velocities are kinematically consistent,
    // falling back to linear interpolation otherwise.
    let chord = r1 - r0;
    let avg_vel_disp = (v0 + v1) * (0.5 * h);
    let consistent = (chord - avg_vel_disp).norm() <= 0.1 * chord.norm() + 1e-6;
    if consistent {
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        let pos = r0 * h00 + v0 * (h10 * h) + r1 * h01 + v1 * (h11 * h);

        let dh00 = 6.0 * s2 - 6.0 * s;
        let dh10 = 3.0 * s2 - 4.0 * s + 1.0;
        let dh01 = -6.0 * s2 + 6.0 * s;
        let dh11 = 3.0 * s2 - 2.0 * s;
        let vel = (r0 * dh00 + r1 * dh01) / h + v0 * dh10 + v1 * dh11;
        (pos, vel)
    } else {
        (r0 * (1.0 - s) + r1 * s, v0 * (1.0 - s) + v1 * s)
    }
}

// ---------------------------------------------------------------------------
// Public API: Tracklet builder & Admissible Region
// ---------------------------------------------------------------------------

/// Build a [`Tracklet`] attributable at the midpoint epoch `t_mid` via weighted linear
/// regression of `(RA, Dec)` against `t - t_mid`.
///
/// Requires at least 2 active observations with distinct epochs and matching `observers`.
pub fn build_tracklet(
    id: usize,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
) -> Result<Tracklet> {
    if obs_set.observations.len() != observers.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "build_tracklet: {} observations but {} observer states",
            obs_set.observations.len(),
            observers.len()
        )));
    }

    let mut active_pairs: Vec<(&Observation, &ObserverState)> = obs_set
        .observations
        .iter()
        .zip(observers.iter())
        .filter(|(o, _)| o.active)
        .collect();

    if active_pairs.len() < 2 {
        return Err(StatOrbError::InsufficientData(
            "build_tracklet requires at least 2 active observations".into(),
        ));
    }

    active_pairs.sort_by(|(a, _), (b, _)| {
        a.epoch
            .mjd_tt()
            .partial_cmp(&b.epoch.mjd_tt())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let t_first = active_pairs[0].0.epoch;
    let t_last = active_pairs[active_pairs.len() - 1].0.epoch;
    let span = t_last.sub_days(t_first);
    if !span.is_finite() || span <= 1e-12 {
        return Err(StatOrbError::InsufficientData(
            "build_tracklet requires observations spanning a non-zero time interval".into(),
        ));
    }
    let t_mid = t_first.add_days(0.5 * span);

    let ra0 = active_pairs[0].0.ra_rad;
    let mut dt = Vec::with_capacity(active_pairs.len());
    let mut dra = Vec::with_capacity(active_pairs.len());
    let mut dec = Vec::with_capacity(active_pairs.len());
    let mut w_ra = Vec::with_capacity(active_pairs.len());
    let mut w_dec = Vec::with_capacity(active_pairs.len());
    let mut obs_times = Vec::with_capacity(active_pairs.len());
    let mut obs_states = Vec::with_capacity(active_pairs.len());

    for &(obs, st) in &active_pairs {
        if !obs.sigma_ra_rad.is_finite()
            || obs.sigma_ra_rad <= 0.0
            || !obs.sigma_dec_rad.is_finite()
            || obs.sigma_dec_rad <= 0.0
        {
            return Err(StatOrbError::InvalidArgument(
                "build_tracklet: observation uncertainties must be finite and positive".into(),
            ));
        }
        dt.push(obs.epoch.sub_days(t_mid));
        dra.push(wrap_pi(obs.ra_rad - ra0));
        dec.push(obs.dec_rad);
        let cos_d = obs.dec_rad.cos().abs().max(1e-6);
        let sigma_ra_coord = obs.sigma_ra_rad / cos_d;
        w_ra.push(1.0 / (sigma_ra_coord * sigma_ra_coord));
        w_dec.push(1.0 / (obs.sigma_dec_rad * obs.sigma_dec_rad));
        obs_times.push(obs.epoch);
        obs_states.push(st);
    }

    let (dra_mid, ra_dot) = weighted_linear_fit(&dt, &dra, &w_ra)?;
    let (dec_mid, dec_dot) = weighted_linear_fit(&dt, &dec, &w_dec)?;

    let (observer_pos_au, observer_vel_au_day) =
        interpolate_observer_equatorial(&obs_times, &obs_states, t_mid);

    Ok(Tracklet {
        id,
        designation: obs_set.designation.clone(),
        epoch: t_mid,
        ra_rad: wrap_two_pi(ra0 + dra_mid),
        dec_rad: dec_mid.clamp(-FRAC_PI_2, FRAC_PI_2),
        ra_dot_rad_day: ra_dot,
        dec_dot_rad_day: dec_dot,
        observer_pos_au,
        observer_vel_au_day,
        observations: obs_set.observations.clone(),
    })
}

/// Exact analytical bounds `(rhodot_min, rhodot_max)` (AU/day) on topocentric range-rate
/// for a bound heliocentric orbit (`E(\rho, \dot{\rho}) = \frac{1}{2}\|v_h\|^2 - \mu / \|r_h\| <= 0`)
/// at topocentric distance `rho_au` (Milani et al. 2004).
///
/// Returns `None` if `rho_au <= 0`, `mu <= 0`, or no bound heliocentric orbit exists at `rho_au`.
pub fn admissible_region_rho_dot_bounds(
    tracklet: &Tracklet,
    rho_au: f64,
    mu: f64,
) -> Option<(f64, f64)> {
    if !rho_au.is_finite() || rho_au <= 0.0 || !mu.is_finite() || mu <= 0.0 {
        return None;
    }
    let (u, u_dot) = los_and_rate(tracklet);
    let q = tracklet.observer_pos_au;
    let q_dot = tracklet.observer_vel_au_day;

    let r_h = q + u * rho_au;
    let r_norm = r_h.norm();
    if !r_norm.is_finite() || r_norm <= 1e-12 {
        return None;
    }

    // v_h = rhodot * u + w, where w = q_dot + rho * u_dot and u . u_dot = 0.
    // |v_h|^2 = rhodot^2 + 2*(q_dot . u)*rhodot + |w|^2 <= 2*mu / r_norm
    // => (rhodot + q_dot . u)^2 <= (q_dot . u)^2 - |w|^2 + 2*mu / r_norm.
    let b_half = q_dot.dot(u);
    let w = q_dot + u_dot * rho_au;
    let disc = b_half * b_half - w.norm_sq() + 2.0 * mu / r_norm;
    if !disc.is_finite() || disc < 0.0 {
        return None;
    }
    let root = disc.sqrt();
    Some((-b_half - root, -b_half + root))
}

/// Compute the bounding box [`AdmissibleRegionBounds`] of the bound-energy Admissible Region
/// over `rho in (0, rho_max_search_au]`.
///
/// Samples `rho` on a dense logarithmic grid and refines the outer `rho_max` root by
/// bisection so the returned bounds tightly bracket the entire bound region.
pub fn admissible_region_bounds(
    tracklet: &Tracklet,
    mu: f64,
    rho_max_search_au: f64,
) -> Option<AdmissibleRegionBounds> {
    if !mu.is_finite() || mu <= 0.0 || !rho_max_search_au.is_finite() || rho_max_search_au <= 1e-6 {
        return None;
    }
    let rho_lo_grid = 1e-5_f64.min(0.1 * rho_max_search_au);
    let n_grid = 256usize;
    let log_lo = rho_lo_grid.ln();
    let log_hi = rho_max_search_au.ln();

    let mut found = false;
    let mut rho_min = f64::INFINITY;
    let mut rho_max = 0.0_f64;
    let mut rhodot_min = f64::INFINITY;
    let mut rhodot_max = f64::NEG_INFINITY;
    let mut last_valid_rho = 0.0_f64;
    let mut first_invalid_after = None;

    for i in 0..=n_grid {
        let frac = i as f64 / n_grid as f64;
        let rho = (log_lo + frac * (log_hi - log_lo)).exp();
        if let Some((rd_lo, rd_hi)) = admissible_region_rho_dot_bounds(tracklet, rho, mu) {
            found = true;
            rho_min = rho_min.min(rho);
            rho_max = rho_max.max(rho);
            rhodot_min = rhodot_min.min(rd_lo);
            rhodot_max = rhodot_max.max(rd_hi);
            last_valid_rho = rho;
            first_invalid_after = None;
        } else if found && first_invalid_after.is_none() {
            first_invalid_after = Some(rho);
        }
    }

    if !found {
        return None;
    }

    // Refine upper rho boundary by bisection if it falls inside the search domain.
    if let Some(mut hi) = first_invalid_after {
        let mut lo = last_valid_rho;
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if let Some((rd_lo, rd_hi)) = admissible_region_rho_dot_bounds(tracklet, mid, mu) {
                lo = mid;
                rhodot_min = rhodot_min.min(rd_lo);
                rhodot_max = rhodot_max.max(rd_hi);
            } else {
                hi = mid;
            }
        }
        rho_max = lo;
    }

    Some(AdmissibleRegionBounds {
        rho_min_au: rho_min,
        rho_max_au: rho_max,
        rhodot_min_au_day: rhodot_min,
        rhodot_max_au_day: rhodot_max,
    })
}

// ---------------------------------------------------------------------------
// HelioLinC3D: hypothesis lifting, O(N) spatial hash clustering, verification
// ---------------------------------------------------------------------------

/// A single tracklet lifted to 6D heliocentric state at `ref_epoch` under a `(r_shell, rdot_shell)` hypothesis.
#[derive(Debug, Clone, Copy)]
struct PropagatedHypothesis {
    tracklet_idx: usize,
    rho_au: f64,
    r_hat: Vec3,
    pos_ref: Vec3,
    vel_ref: Vec3,
}

/// Lift one tracklet onto the heliocentric sphere `(r_shell, rdot_shell)` and propagate to `ref_epoch`.
///
/// May return 0, 1, or 2 hypotheses (2 roots are possible for interior shells `r_shell < |q|`).
fn lift_tracklet_to_shell(
    tracklet_idx: usize,
    tracklet: &Tracklet,
    r_shell: f64,
    rdot_shell: f64,
    ref_epoch: Epoch,
    prop: &UniversalTwoBody,
) -> Vec<PropagatedHypothesis> {
    let mut out = Vec::with_capacity(2);
    if !r_shell.is_finite() || r_shell <= 1e-4 || !rdot_shell.is_finite() {
        return out;
    }

    let (u, u_dot) = los_and_rate(tracklet);
    let q = tracklet.observer_pos_au;
    let q_dot = tracklet.observer_vel_au_day;

    // |q + rho * u|^2 = r_shell^2  =>  rho^2 + 2*(q . u)*rho + (|q|^2 - r_shell^2) = 0
    let b = q.dot(u);
    let c = q.norm_sq() - r_shell * r_shell;
    let disc = b * b - c;
    if !disc.is_finite() || disc < 0.0 {
        return out;
    }
    let sqrt_disc = disc.sqrt();
    let roots = [-b + sqrt_disc, -b - sqrt_disc];

    // Small positive energy slack accounts for discretization between adjacent shells.
    let max_energy = 0.02 * GM_SUN / r_shell;

    for (root_idx, &rho) in roots.iter().enumerate() {
        if root_idx == 1 && sqrt_disc < 1e-12 {
            continue;
        }
        if !rho.is_finite() || rho <= 1e-4 {
            continue;
        }
        let r_h = q + u * rho;
        let denom = r_h.dot(u);
        if denom.abs() < 1e-8 {
            continue;
        }
        let w = q_dot + u_dot * rho;
        let rho_dot = (r_shell * rdot_shell - r_h.dot(w)) / denom;
        if !rho_dot.is_finite() {
            continue;
        }
        let v_h = w + u * rho_dot;
        let r_norm = r_h.norm();
        let energy = 0.5 * v_h.norm_sq() - GM_SUN / r_norm;
        if !energy.is_finite() || energy > max_energy {
            continue;
        }

        // Light-time corrected emission epoch for the heliocentric state.
        let t_emit = tracklet.epoch.add_days(-rho * INV_C_DAY_AU);
        let state0 = CartesianElements::new(r_h, v_h, Frame::Equatorial);
        if let Ok(state_ref) = prop.propagate_state(&state0, t_emit, ref_epoch) {
            if let Ok(r_hat) = state_ref.pos.normalized() {
                if state_ref.vel.norm().is_finite() {
                    out.push(PropagatedHypothesis {
                        tracklet_idx,
                        rho_au: rho,
                        r_hat,
                        pos_ref: state_ref.pos,
                        vel_ref: state_ref.vel,
                    });
                }
            }
        }
    }
    out
}

/// Candidate cluster produced by spatial hashing on one `(r_shell, rdot_shell)` slice.
#[derive(Debug, Clone)]
struct RawCluster {
    tracklet_indices: Vec<usize>,
    /// Topocentric range hypothesis (AU) for each index in `tracklet_indices`.
    rhos_au: Vec<f64>,
    shell_r_au: f64,
    seed_pos_ref: Vec3,
    seed_vel_ref: Vec3,
    dispersion: f64,
}

#[inline]
fn cell_coords(v: Vec3, cell_size: f64) -> (i64, i64, i64) {
    (
        (v.x() / cell_size).floor() as i64,
        (v.y() / cell_size).floor() as i64,
        (v.z() / cell_size).floor() as i64,
    )
}

/// Cluster propagated hypotheses in O(N) using a 3D spatial hash over unit direction `\hat{r}_ref`.
fn spatial_hash_cluster(
    hyps: &[PropagatedHypothesis],
    shell_r_au: f64,
    cluster_radius_rad: f64,
    velocity_tol_au_day: f64,
    min_tracklets: usize,
) -> Vec<RawCluster> {
    if hyps.len() < min_tracklets {
        return Vec::new();
    }

    let chord_tol = 2.0 * (0.5 * cluster_radius_rad.min(std::f64::consts::PI)).sin();
    let chord_tol_sq = chord_tol * chord_tol;
    let vel_tol_sq = velocity_tol_au_day * velocity_tol_au_day;
    let cell_size = chord_tol.max(1e-9);

    // Build spatial hash map: O(N).
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(hyps.len());
    for (idx, h) in hyps.iter().enumerate() {
        grid.entry(cell_coords(h.r_hat, cell_size))
            .or_default()
            .push(idx);
    }

    // For each hypothesis, inspect only the 27 neighboring cells: O(N).
    let mut best_by_key: BTreeMap<Vec<usize>, RawCluster> = BTreeMap::new();
    for (seed_i, seed) in hyps.iter().enumerate() {
        let (cx, cy, cz) = cell_coords(seed.r_hat, cell_size);
        // Map tracklet_idx -> (best_metric, hyp_idx) so each tracklet contributes at most once.
        let mut members: HashMap<usize, (f64, usize)> = HashMap::new();
        members.insert(seed.tracklet_idx, (0.0, seed_i));

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &cand_i in bucket {
                        let cand = &hyps[cand_i];
                        if cand.tracklet_idx == seed.tracklet_idx {
                            continue;
                        }
                        let d_pos_sq = (cand.r_hat - seed.r_hat).norm_sq();
                        if d_pos_sq > chord_tol_sq {
                            continue;
                        }
                        let d_vel_sq = (cand.vel_ref - seed.vel_ref).norm_sq();
                        if d_vel_sq > vel_tol_sq {
                            continue;
                        }
                        let metric =
                            d_pos_sq / chord_tol_sq.max(1e-18) + d_vel_sq / vel_tol_sq.max(1e-18);
                        members
                            .entry(cand.tracklet_idx)
                            .and_modify(|e| {
                                if metric < e.0 {
                                    *e = (metric, cand_i);
                                }
                            })
                            .or_insert((metric, cand_i));
                    }
                }
            }
        }

        if members.len() < min_tracklets {
            continue;
        }

        let mut sorted_pairs: Vec<(usize, usize, f64)> = members
            .into_iter()
            .map(|(t_idx, (m, h_idx))| (t_idx, h_idx, m))
            .collect();
        sorted_pairs.sort_unstable_by_key(|&(t_idx, _, _)| t_idx);

        let key: Vec<usize> = sorted_pairs.iter().map(|&(t_idx, _, _)| t_idx).collect();
        let n_m = sorted_pairs.len() as f64;
        let mut mean_pos = Vec3::ZERO;
        let mut mean_vel = Vec3::ZERO;
        let mut disp = 0.0;
        let mut rhos = Vec::with_capacity(sorted_pairs.len());
        for &(_, h_idx, m) in &sorted_pairs {
            mean_pos += hyps[h_idx].pos_ref;
            mean_vel += hyps[h_idx].vel_ref;
            rhos.push(hyps[h_idx].rho_au);
            disp += m;
        }
        mean_pos = mean_pos / n_m;
        mean_vel = mean_vel / n_m;
        disp /= n_m;

        best_by_key
            .entry(key.clone())
            .and_modify(|existing| {
                if disp < existing.dispersion {
                    *existing = RawCluster {
                        tracklet_indices: key.clone(),
                        rhos_au: rhos.clone(),
                        shell_r_au,
                        seed_pos_ref: mean_pos,
                        seed_vel_ref: mean_vel,
                        dispersion: disp,
                    };
                }
            })
            .or_insert(RawCluster {
                tracklet_indices: key,
                rhos_au: rhos,
                shell_r_au,
                seed_pos_ref: mean_pos,
                seed_vel_ref: mean_vel,
                dispersion: disp,
            });
    }

    best_by_key.into_values().collect()
}

/// Construct a two-point Lambert initial orbit at `ref_epoch` from the first and last
/// tracklets in a candidate cluster.
fn lambert_seed_orbit(
    cluster: &RawCluster,
    tracklets: &[Tracklet],
    ref_epoch: Epoch,
    prop: &UniversalTwoBody,
) -> Option<CartesianElements> {
    if cluster.tracklet_indices.len() < 2 {
        return None;
    }

    // Pick earliest and latest tracklet in the cluster.
    let mut order: Vec<(usize, usize)> = cluster
        .tracklet_indices
        .iter()
        .copied()
        .enumerate()
        .collect();
    order.sort_by(|&(_, a), &(_, b)| {
        tracklets[a]
            .epoch
            .mjd_tt()
            .partial_cmp(&tracklets[b].epoch.mjd_tt())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let (pos_first, idx_first) = order[0];
    let (pos_last, idx_last) = order[order.len() - 1];
    let t_a = &tracklets[idx_first];
    let t_b = &tracklets[idx_last];
    let rho_a = cluster.rhos_au[pos_first];
    let rho_b = cluster.rhos_au[pos_last];

    let u_a = unit_vector_from_radec(t_a.ra_rad, t_a.dec_rad);
    let u_b = unit_vector_from_radec(t_b.ra_rad, t_b.dec_rad);
    let r1 = t_a.observer_pos_au + u_a * rho_a;
    let r2 = t_b.observer_pos_au + u_b * rho_b;

    let epoch1 = t_a.epoch.add_days(-rho_a * INV_C_DAY_AU);
    let epoch2 = t_b.epoch.add_days(-rho_b * INV_C_DAY_AU);
    let dt = epoch2.sub_days(epoch1);
    if !dt.is_finite() || dt <= 1e-4 {
        return None;
    }

    // Try both prograde and retrograde branches; keep the one closest to the cluster velocity.
    let mut best: Option<(f64, CartesianElements)> = None;
    for &prograde in &[true, false] {
        let Ok(sols) = solve_lambert_izzo(r1, r2, dt, GM_SUN, prograde, 0) else {
            continue;
        };
        for (v1, _v2) in sols {
            let st1 = CartesianElements::new(r1, v1, Frame::Equatorial);
            let Ok(st_ref) = prop.propagate_state(&st1, epoch1, ref_epoch) else {
                continue;
            };
            let err = (st_ref.vel - cluster.seed_vel_ref).norm();
            if err.is_finite() {
                match best {
                    None => best = Some((err, st_ref)),
                    Some((best_err, _)) if err < best_err => best = Some((err, st_ref)),
                    _ => {}
                }
            }
        }
    }

    best.map(|(_, st)| st)
}

/// Fit a candidate set of tracklet indices via two-body differential correction and return
/// `Some(CandidateLinkage)` if all active observations fit within `config.max_rms_arcsec`.
fn verify_candidate_subset(
    tracklet_indices: &[usize],
    seed_states: &[CartesianElements],
    shell_r_au: f64,
    tracklets: &[Tracklet],
    all_observers: &[Vec<ObserverState>],
    config: &HelioLinCConfig,
    prop: &UniversalTwoBody,
) -> Option<CandidateLinkage> {
    // Assemble chronologically sorted observations and matching observer states.
    let mut pairs: Vec<(Observation, ObserverState, usize)> = Vec::new();
    for &t_idx in tracklet_indices {
        let obs_list = &tracklets[t_idx].observations;
        let st_list = &all_observers[t_idx];
        for (o, s) in obs_list.iter().zip(st_list.iter()) {
            if o.active {
                pairs.push((o.clone(), *s, t_idx));
            }
        }
    }
    if pairs.len() < 3 {
        return None;
    }
    pairs.sort_by(|a, b| {
        a.0.epoch
            .mjd_tt()
            .partial_cmp(&b.0.epoch.mjd_tt())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let obs_vec: Vec<Observation> = pairs.iter().map(|p| p.0.clone()).collect();
    let st_vec: Vec<ObserverState> = pairs.iter().map(|p| p.1).collect();
    let obs_set = ObservationSet {
        designation: format!("CAND_{}", tracklets[tracklet_indices[0]].id),
        observations: obs_vec,
    };

    let ls_cfg = LeastSquaresConfig {
        max_iterations: 35,
        tol_chi2: 1e-10,
        tol_step: 1e-11,
        lambda_init: 1e-2,
        outlier_rejection: false,
        outlier_sigma: 4.0,
        max_outlier_fraction: 0.0,
        light_time_correction: true,
    };

    let mut best_fit: Option<(f64, f64, CartesianElements)> = None;
    for seed in seed_states {
        let Ok(res) =
            differential_correction(seed, config.ref_epoch, &obs_set, &st_vec, prop, &ls_cfg)
        else {
            continue;
        };
        if !res.rms_arcsec.is_finite() || !res.chi2.is_finite() {
            continue;
        }
        // Reject wildly hyperbolic / unphysical fits (e.g. accidental clutter alignment).
        let r_norm = res.state.pos.norm();
        if !r_norm.is_finite() || r_norm <= 0.05 || r_norm > 500.0 {
            continue;
        }
        let energy = 0.5 * res.state.vel.norm_sq() - GM_SUN / r_norm;
        if !energy.is_finite() || energy > 0.1 * GM_SUN / r_norm {
            continue;
        }
        match best_fit {
            None => best_fit = Some((res.rms_arcsec, res.chi2, res.state)),
            Some((b_rms, _, _)) if res.rms_arcsec < b_rms => {
                best_fit = Some((res.rms_arcsec, res.chi2, res.state));
            }
            _ => {}
        }
        if res.rms_arcsec <= config.max_rms_arcsec {
            break;
        }
    }

    let (rms_arcsec, chi2, orbit) = best_fit?;
    if rms_arcsec > config.max_rms_arcsec {
        return None;
    }

    // Verify no single tracklet has catastrophic residuals masked by other tracklets.
    let per_tracklet_max = (2.5 * config.max_rms_arcsec).max(config.max_rms_arcsec + 2.0);
    for &t_idx in tracklet_indices {
        let mut sum_sq = 0.0;
        let mut count = 0usize;
        for (o, s) in tracklets[t_idx]
            .observations
            .iter()
            .zip(all_observers[t_idx].iter())
        {
            if !o.active {
                continue;
            }
            let (ra, dec) = predict_sky(&orbit, config.ref_epoch, o.epoch, s, prop, true).ok()?;
            let r = sky_residual(o, ra, dec);
            sum_sq += r[0] * r[0] + r[1] * r[1];
            count += 1;
        }
        if count > 0 {
            let trk_rms = (sum_sq / (2 * count) as f64).sqrt() * RAD_TO_ARCSEC;
            if !trk_rms.is_finite() || trk_rms > per_tracklet_max {
                return None;
            }
        }
    }

    // Recompute exact weighted chi2 cleanly to verify weights are valid.
    let mut verified_chi2 = 0.0;
    for (o, s) in obs_set.observations.iter().zip(st_vec.iter()) {
        let w = observation_weight(o).ok()?;
        let (ra, dec) = predict_sky(&orbit, config.ref_epoch, o.epoch, s, prop, true).ok()?;
        verified_chi2 += quad2(&w, &sky_residual(o, ra, dec));
    }
    let _ = chi2;

    let mut tracklet_ids: Vec<usize> = tracklet_indices
        .iter()
        .map(|&idx| tracklets[idx].id)
        .collect();
    tracklet_ids.sort_unstable();

    Some(CandidateLinkage {
        tracklet_ids,
        orbit,
        epoch: config.ref_epoch,
        rms_arcsec,
        chi2: verified_chi2,
        shell_r_au,
    })
}

/// Link a survey catalog of short-arc [`Tracklet`]s into multi-night orbit linkages using
/// **HelioLinC3D** (Holman et al. 2018).
///
/// `all_observers[i]` must contain one [`ObserverState`] per observation in
/// `tracklets[i].observations`.
///
/// The `(r_shell, rdot_shell)` hypothesis grid and final Lambert + differential-correction
/// verification run in parallel across CPU cores via `rayon`. Clustering within each shell
/// slice uses an O(N) 3D spatial hash over propagated heliocentric unit vectors.
pub fn heliolinc_link_tracklets(
    tracklets: &[Tracklet],
    all_observers: &[Vec<ObserverState>],
    config: &HelioLinCConfig,
) -> Result<Vec<CandidateLinkage>> {
    if tracklets.len() != all_observers.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "heliolinc_link_tracklets: {} tracklets but {} observer vectors",
            tracklets.len(),
            all_observers.len()
        )));
    }
    for (i, (trk, obs_vec)) in tracklets.iter().zip(all_observers.iter()).enumerate() {
        if trk.observations.len() != obs_vec.len() {
            return Err(StatOrbError::InvalidArgument(format!(
                "heliolinc_link_tracklets: tracklet index {i} has {} observations but {} observer states",
                trk.observations.len(),
                obs_vec.len()
            )));
        }
    }
    if config.min_tracklets < 2 {
        return Err(StatOrbError::InvalidArgument(
            "heliolinc_link_tracklets: min_tracklets must be at least 2".into(),
        ));
    }
    if !config.cluster_radius_rad.is_finite() || config.cluster_radius_rad <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "heliolinc_link_tracklets: cluster_radius_rad must be finite and positive".into(),
        ));
    }
    if !config.velocity_tol_au_day.is_finite() || config.velocity_tol_au_day <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "heliolinc_link_tracklets: velocity_tol_au_day must be finite and positive".into(),
        ));
    }
    if !config.max_rms_arcsec.is_finite() || config.max_rms_arcsec <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "heliolinc_link_tracklets: max_rms_arcsec must be finite and positive".into(),
        ));
    }
    if tracklets.len() < config.min_tracklets
        || config.r_shells_au.is_empty()
        || config.rdot_shells_au_day.is_empty()
    {
        return Ok(Vec::new());
    }

    let prop = UniversalTwoBody::new(GM_SUN);

    // Build all (r_shell, rdot_shell) pairs and cluster in parallel.
    let mut shell_pairs =
        Vec::with_capacity(config.r_shells_au.len() * config.rdot_shells_au_day.len());
    for &r_s in &config.r_shells_au {
        for &rd_s in &config.rdot_shells_au_day {
            shell_pairs.push((r_s, rd_s));
        }
    }

    let per_shell_clusters: Vec<Vec<RawCluster>> = shell_pairs
        .into_par_iter()
        .map(|(r_shell, rdot_shell)| {
            let mut hyps = Vec::with_capacity(tracklets.len());
            for (idx, trk) in tracklets.iter().enumerate() {
                hyps.extend(lift_tracklet_to_shell(
                    idx,
                    trk,
                    r_shell,
                    rdot_shell,
                    config.ref_epoch,
                    &prop,
                ));
            }
            spatial_hash_cluster(
                &hyps,
                r_shell,
                config.cluster_radius_rad,
                config.velocity_tol_au_day,
                config.min_tracklets,
            )
        })
        .collect();

    // Deduplicate candidate tracklet index sets across all shells, keeping the tightest cluster.
    let mut unique_clusters: BTreeMap<Vec<usize>, RawCluster> = BTreeMap::new();
    for shell_vec in per_shell_clusters {
        for cluster in shell_vec {
            unique_clusters
                .entry(cluster.tracklet_indices.clone())
                .and_modify(|existing| {
                    if cluster.dispersion < existing.dispersion {
                        *existing = cluster.clone();
                    }
                })
                .or_insert(cluster);
        }
    }

    let candidates: Vec<RawCluster> = unique_clusters.into_values().collect();
    let seen_keys: HashSet<Vec<usize>> = candidates
        .iter()
        .map(|c| c.tracklet_indices.clone())
        .collect();

    // Verify candidates in parallel via two-point Lambert + two-body differential correction.
    let verified_nested: Vec<Vec<CandidateLinkage>> = candidates
        .into_par_iter()
        .map(|cluster| {
            let mut seeds = Vec::with_capacity(2);
            if let Some(lam) = lambert_seed_orbit(&cluster, tracklets, config.ref_epoch, &prop) {
                seeds.push(lam);
            }
            seeds.push(CartesianElements::new(
                cluster.seed_pos_ref,
                cluster.seed_vel_ref,
                Frame::Equatorial,
            ));

            if let Some(link) = verify_candidate_subset(
                &cluster.tracklet_indices,
                &seeds,
                cluster.shell_r_au,
                tracklets,
                all_observers,
                config,
                &prop,
            ) {
                return vec![link];
            }

            // If an accidental clutter tracklet contaminated a cluster of size > min_tracklets,
            // test leave-one-out subsets that were not already evaluated independently.
            let mut rescued = Vec::new();
            let k = cluster.tracklet_indices.len();
            if k > config.min_tracklets && k <= 8 {
                for drop_pos in 0..k {
                    let mut sub_indices = Vec::with_capacity(k - 1);
                    let mut sub_rhos = Vec::with_capacity(k - 1);
                    for j in 0..k {
                        if j != drop_pos {
                            sub_indices.push(cluster.tracklet_indices[j]);
                            sub_rhos.push(cluster.rhos_au[j]);
                        }
                    }
                    if seen_keys.contains(&sub_indices) {
                        continue;
                    }
                    let sub_cluster = RawCluster {
                        tracklet_indices: sub_indices.clone(),
                        rhos_au: sub_rhos,
                        shell_r_au: cluster.shell_r_au,
                        seed_pos_ref: cluster.seed_pos_ref,
                        seed_vel_ref: cluster.seed_vel_ref,
                        dispersion: cluster.dispersion,
                    };
                    let mut sub_seeds = Vec::with_capacity(2);
                    if let Some(lam) =
                        lambert_seed_orbit(&sub_cluster, tracklets, config.ref_epoch, &prop)
                    {
                        sub_seeds.push(lam);
                    }
                    sub_seeds.push(CartesianElements::new(
                        cluster.seed_pos_ref,
                        cluster.seed_vel_ref,
                        Frame::Equatorial,
                    ));
                    if let Some(link) = verify_candidate_subset(
                        &sub_indices,
                        &sub_seeds,
                        cluster.shell_r_au,
                        tracklets,
                        all_observers,
                        config,
                        &prop,
                    ) {
                        rescued.push(link);
                    }
                }
            }
            rescued
        })
        .collect();

    let mut verified: Vec<CandidateLinkage> = verified_nested.into_iter().flatten().collect();

    // Sort by largest linkage first, then lowest astrometric RMS.
    verified.sort_by(|a, b| {
        b.tracklet_ids
            .len()
            .cmp(&a.tracklet_ids.len())
            .then_with(|| {
                a.rms_arcsec
                    .partial_cmp(&b.rms_arcsec)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.tracklet_ids.cmp(&b.tracklet_ids))
    });

    // Suppress duplicate or strict-subset linkages of already accepted linkages.
    let mut final_linkages: Vec<CandidateLinkage> = Vec::new();
    for cand in verified {
        let is_subset = final_linkages.iter().any(|kept| {
            cand.tracklet_ids
                .iter()
                .all(|id| kept.tracklet_ids.binary_search(id).is_ok())
        });
        if !is_subset {
            final_linkages.push(cand);
        }
    }

    Ok(final_linkages)
}
