//! Extended `(6 + k)`-parameter Levenberg-Marquardt differential correction combining
//! optical astrometry, planetary radar delay/Doppler measurements, and simultaneous
//! non-gravitational parameter estimation `(A1, A2, A3)` using IAS15 augmented variational
//! equations ([`GaussRadau15::propagate_with_augmented_stm`]).

use crate::lsq::{
    observation_weight, quad2, radec_from_vector, sky_partials, sky_residual, LeastSquaresConfig,
};
use crate::radar::{solve_radar_geometry, RadarObservation};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::constants::{INV_C_DAY_AU, RAD_TO_ARCSEC};
use statorb_core::{
    CartesianElements, Epoch, Frame, Mat3, Mat6, MatN, Result, StatOrbError, Vec3, Vec6,
};
use statorb_dynamics::{
    ForceConfig, ForceModel, GaussRadau15, MassivePerturber, NBodyForceModel, NonGravModel,
    Propagator,
};
use statorb_ephem::{EopTable, ObservatoryCatalog, ObserverState, PlanetaryEphemeris};
use statorb_io::{Observation, ObservationSet};

/// Configuration for [`differential_correction_extended`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtendedLsqConfig {
    /// Core Levenberg-Marquardt convergence and outlier-rejection settings.
    pub lsq: LeastSquaresConfig,
    /// Fit radial non-gravitational acceleration parameter `A1` (AU/day^2).
    pub fit_a1: bool,
    /// Fit transverse non-gravitational acceleration parameter `A2` (AU/day^2).
    pub fit_a2: bool,
    /// Fit normal non-gravitational acceleration parameter `A3` (AU/day^2).
    pub fit_a3: bool,
    /// Initial `[A1, A2, A3]` values (AU/day^2). Unfitted components stay fixed at these values.
    pub initial_non_grav: [f64; 3],
    /// Non-gravitational radial scaling law (`CometaryMarsden` or `YarkovskyInverseR2`).
    pub non_grav_model: NonGravModel,
    /// Optional Gaussian Tikhonov prior 1-sigma uncertainties `[sigma_A1, sigma_A2, sigma_A3]`
    /// centered on `initial_non_grav`. Non-positive or non-finite entries disable the prior for
    /// that component.
    pub prior_non_grav_sigma: Option<[f64; 3]>,
    /// IAS15 adaptive step-size tolerance (default `1e-9`).
    pub ias15_epsilon: f64,
}

impl Default for ExtendedLsqConfig {
    fn default() -> Self {
        Self {
            lsq: LeastSquaresConfig::default(),
            fit_a1: false,
            fit_a2: false,
            fit_a3: false,
            initial_non_grav: [0.0; 3],
            non_grav_model: NonGravModel::CometaryMarsden,
            prior_non_grav_sigma: None,
            ias15_epsilon: 1e-9,
        }
    }
}

/// Result of [`differential_correction_extended`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtendedFitResult {
    pub state: CartesianElements,
    pub epoch: Epoch,
    pub non_grav: [f64; 3],
    pub fitted_param_names: Vec<String>,
    pub covariance: Vec<Vec<f64>>,
    pub optical_residuals_ra_arcsec: Vec<f64>,
    pub optical_residuals_dec_arcsec: Vec<f64>,
    /// Radar residuals `(observed - computed)` in each observation's native unit (us or Hz).
    pub radar_residuals: Vec<f64>,
    pub chi2_optical: f64,
    pub chi2_radar: f64,
    pub chi2_total: f64,
    pub reduced_chi2: f64,
    pub optical_rms_arcsec: f64,
    pub radar_rms_normalized: f64,
    pub iterations: usize,
    pub converged: bool,
    pub optical_active_mask: Vec<bool>,
    pub radar_active_mask: Vec<bool>,
    /// Number of outer Levenberg-Marquardt passes (initial fit plus one per outlier
    /// rejection/recovery round).
    #[serde(default)]
    pub outer_passes: usize,
}

/// Fraction of the currently active observations that one adaptive batch may reject.
const BATCH_MAX_FRACTION: f64 = 0.05;

/// A batch only takes observations within this factor of the worst normalized residual.
const BATCH_RELATIVE_THRESHOLD: f64 = 0.75;

/// How many outliers one outer pass may reject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutlierStrategy {
    /// Classic one-observation-per-pass rejection.
    #[cfg_attr(not(test), allow(dead_code))]
    SinglePoint,
    /// Adaptive batch rejection (see [`select_outlier_batch`]).
    AdaptiveBatch,
}

/// Observations chosen for rejection in one outer pass: `(optical indices, radar indices)`.
type OutlierBatch = (Vec<usize>, Vec<usize>);

/// Choose which active observations to reject after a converged LM pass.
///
/// Scores are normalized residuals `sqrt(chi2_i)` (2-D Mahalanobis norm for optical,
/// `|O - C| / sigma` for radar). Candidates are active observations whose score exceeds
/// `outlier_sigma`, taken in descending score order (optical first on ties). With
/// [`OutlierStrategy::AdaptiveBatch`] every candidate above
/// `max(outlier_sigma, 0.75 * max_score)` is taken, up to `max(1, floor(0.05 * n_active))`
/// observations; with [`OutlierStrategy::SinglePoint`] only the worst one is. Both strategies
/// always take at least the worst admissible candidate, never exceed `rejection_budget`, and
/// skip a candidate whose removal would leave fewer than `dim` active scalar measurements
/// (2 per optical, 1 per radar observation).
#[allow(clippy::too_many_arguments)]
fn select_outlier_batch(
    opt_scores: &[f64],
    opt_active: &[bool],
    rad_scores: &[f64],
    rad_active: &[bool],
    outlier_sigma: f64,
    dim: usize,
    rejection_budget: usize,
    strategy: OutlierStrategy,
) -> OutlierBatch {
    let mut candidates: Vec<(f64, bool, usize)> = Vec::new();
    for (i, (&score, &active)) in opt_scores.iter().zip(opt_active).enumerate() {
        if active && score > outlier_sigma {
            candidates.push((score, true, i));
        }
    }
    for (i, (&score, &active)) in rad_scores.iter().zip(rad_active).enumerate() {
        if active && score > outlier_sigma {
            candidates.push((score, false, i));
        }
    }
    // Stable sort keeps optical ahead of radar on exactly equal scores.
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let n_active =
        opt_active.iter().filter(|&&b| b).count() + rad_active.iter().filter(|&&b| b).count();
    let mut scalars =
        2 * opt_active.iter().filter(|&&b| b).count() + rad_active.iter().filter(|&&b| b).count();
    let (threshold, cap) = match strategy {
        OutlierStrategy::SinglePoint => (f64::INFINITY, 1),
        OutlierStrategy::AdaptiveBatch => {
            let max_score = candidates.first().map_or(0.0, |c| c.0);
            let frac_cap = (BATCH_MAX_FRACTION * n_active as f64).floor() as usize;
            (
                outlier_sigma.max(BATCH_RELATIVE_THRESHOLD * max_score),
                frac_cap.max(1),
            )
        }
    };
    let cap = cap.min(rejection_budget);

    let mut opt_rej = Vec::new();
    let mut rad_rej = Vec::new();
    for (score, is_optical, idx) in candidates {
        let taken = opt_rej.len() + rad_rej.len();
        if taken >= cap || (taken > 0 && score <= threshold) {
            break;
        }
        let cost = if is_optical { 2 } else { 1 };
        if scalars < dim + cost {
            continue;
        }
        scalars -= cost;
        if is_optical {
            opt_rej.push(idx);
        } else {
            rad_rej.push(idx);
        }
    }
    (opt_rej, rad_rej)
}

fn frame_rot(frame: Frame) -> Mat3 {
    match frame {
        Frame::Equatorial => Mat3::IDENTITY,
        Frame::Ecliptic => Frame::ecliptic_to_equatorial_mat(),
    }
}

/// Converge optical emission epoch with first-order barycentric solar-reflex correction.
fn light_time_state(
    state: &CartesianElements,
    epoch: Epoch,
    obs_epoch: Epoch,
    obs_pos_eq: Vec3,
    sun_vel_eq: Vec3,
    prop: &dyn Propagator,
    light_time: bool,
) -> Result<(CartesianElements, Epoch)> {
    let mut t_emit = obs_epoch;
    let mut st = prop.propagate_state(state, epoch, t_emit)?;
    if !light_time {
        return Ok((st, t_emit));
    }
    let mut tau_prev = 0.0;
    for _ in 0..10 {
        let rho = Frame::rotate_vec3(st.pos, st.frame, Frame::Equatorial)
            - sun_vel_eq * tau_prev
            - obs_pos_eq;
        let tau = rho.norm() * INV_C_DAY_AU;
        if (tau - tau_prev).abs() < 1e-14 {
            break;
        }
        tau_prev = tau;
        t_emit = obs_epoch.add_days(-tau);
        st = prop.propagate_state(state, epoch, t_emit)?;
    }
    Ok((st, t_emit))
}

/// Compose chained augmented STM steps:
/// `Phi(t2, t0) = Phi(t2, t1) * Phi(t1, t0)` and
/// `S(t2, t0) = Phi(t2, t1) * S(t1, t0) + S(t2, t1)`.
#[inline]
fn chain_augmented(
    phi_prev: &Mat6,
    sens_prev: &[[f64; 3]; 6],
    phi_step: &Mat6,
    sens_step: &[[f64; 3]; 6],
) -> (Mat6, [[f64; 3]; 6]) {
    let phi = phi_step.mul_mat(*phi_prev);
    let mut sens = [[0.0; 3]; 6];
    for i in 0..6 {
        for k in 0..3 {
            let mut s = sens_step[i][k];
            for m in 0..6 {
                s += phi_step.0[i][m] * sens_prev[m][k];
            }
            sens[i][k] = s;
        }
    }
    (phi, sens)
}

#[derive(Clone, Copy)]
struct PropagatedNode {
    state: CartesianElements,
    phi: Mat6,
    sens: [[f64; 3]; 6],
}

/// Propagate `(state, Phi, S)` sequentially along a sorted chain of `(index, epoch)` targets
/// starting from `epoch0`, avoiding redundant integration over overlapping intervals.
fn propagate_chain(
    state0: &CartesianElements,
    epoch0: Epoch,
    targets: &[(usize, Epoch)],
    prop: &GaussRadau15<'_>,
    with_jacobian: bool,
) -> Result<Vec<(usize, PropagatedNode)>> {
    let mut out = Vec::with_capacity(targets.len());
    let mut cur_t = epoch0;
    let mut cur_st = *state0;
    let mut cur_phi = Mat6::IDENTITY;
    let mut cur_sens = [[0.0; 3]; 6];

    for &(idx, t) in targets {
        if t.sub_days(cur_t) != 0.0 {
            if with_jacobian {
                let (st_new, phi_step, sens_step) =
                    prop.propagate_with_augmented_stm(&cur_st, cur_t, t)?;
                let (phi_new, sens_new) =
                    chain_augmented(&cur_phi, &cur_sens, &phi_step, &sens_step);
                cur_st = st_new;
                cur_phi = phi_new;
                cur_sens = sens_new;
            } else {
                cur_st = prop.propagate_state(&cur_st, cur_t, t)?;
            }
            cur_t = t;
        }
        out.push((
            idx,
            PropagatedNode {
                state: cur_st,
                phi: cur_phi,
                sens: cur_sens,
            },
        ));
    }
    Ok(out)
}

/// Propagate `(state0, epoch0)` to every epoch in `epochs` via two parallel sequential chains
/// (forward for `t >= epoch0`, backward for `t < epoch0`).
fn propagate_all_epochs(
    state0: &CartesianElements,
    epoch0: Epoch,
    epochs: &[Epoch],
    prop: &GaussRadau15<'_>,
    with_jacobian: bool,
) -> Result<Vec<PropagatedNode>> {
    let mut fwd: Vec<(usize, Epoch)> = Vec::new();
    let mut bwd: Vec<(usize, Epoch)> = Vec::new();
    for (i, &t) in epochs.iter().enumerate() {
        if t.sub_days(epoch0) >= 0.0 {
            fwd.push((i, t));
        } else {
            bwd.push((i, t));
        }
    }
    fwd.sort_by(|a, b| a.1.mjd_tt().total_cmp(&b.1.mjd_tt()));
    bwd.sort_by(|a, b| b.1.mjd_tt().total_cmp(&a.1.mjd_tt()));

    let (fwd_res, bwd_res) = rayon::join(
        || propagate_chain(state0, epoch0, &fwd, prop, with_jacobian),
        || propagate_chain(state0, epoch0, &bwd, prop, with_jacobian),
    );
    let fwd_nodes = fwd_res?;
    let bwd_nodes = bwd_res?;

    let mut nodes = vec![
        PropagatedNode {
            state: *state0,
            phi: Mat6::IDENTITY,
            sens: [[0.0; 3]; 6],
        };
        epochs.len()
    ];
    for (idx, node) in fwd_nodes.into_iter().chain(bwd_nodes) {
        nodes[idx] = node;
    }
    Ok(nodes)
}

/// Predict optical `(RA, Dec)` and optional `2 x (6 + k)` Jacobian starting from the
/// pre-propagated node at `obs_epoch` (only a tiny light-time step is integrated here).
#[allow(clippy::too_many_arguments)]
fn predict_optical_from_node(
    node: &PropagatedNode,
    obs_epoch: Epoch,
    observer: &ObserverState,
    prop: &GaussRadau15<'_>,
    fitted_ng: &[usize],
    light_time: bool,
    with_jacobian: bool,
) -> Result<(f64, f64, Vec<[f64; 2]>)> {
    let opos = Frame::rotate_vec3(observer.pos_helio, observer.frame, Frame::Equatorial);
    let sun_vel_eq = Frame::rotate_vec3(observer.sun_bary_vel, observer.frame, Frame::Equatorial);
    let (st_lt, t_emit) = light_time_state(
        &node.state,
        obs_epoch,
        obs_epoch,
        opos,
        sun_vel_eq,
        prop,
        light_time,
    )?;
    let lt = if light_time {
        obs_epoch.sub_days(t_emit)
    } else {
        0.0
    };
    let dim = 6 + fitted_ng.len();

    if !with_jacobian {
        let pos_eq = Frame::rotate_vec3(st_lt.pos, st_lt.frame, Frame::Equatorial);
        let rho = pos_eq - sun_vel_eq * lt - opos;
        let rn = rho.norm();
        if !rn.is_finite() || rn <= 1e-12 {
            return Err(StatOrbError::Singular(
                "degenerate zero topocentric distance in extended optical prediction".into(),
            ));
        }
        let (ra, dec) = radec_from_vector(rho);
        return Ok((ra, dec, Vec::new()));
    }

    let (st, phi, sens) = if light_time && t_emit.sub_days(obs_epoch) != 0.0 {
        let (st_e, phi_lt, sens_lt) =
            prop.propagate_with_augmented_stm(&node.state, obs_epoch, t_emit)?;
        let (phi_tot, sens_tot) = chain_augmented(&node.phi, &node.sens, &phi_lt, &sens_lt);
        (st_e, phi_tot, sens_tot)
    } else {
        (node.state, node.phi, node.sens)
    };

    let rot = frame_rot(st.frame);
    let pos_eq = rot.mul_vec(st.pos);
    let vel_eq = rot.mul_vec(st.vel);
    let rho = pos_eq - sun_vel_eq * lt - opos;
    let rn = rho.norm();
    if !rn.is_finite() || rn <= 1e-12 {
        return Err(StatOrbError::Singular(
            "degenerate zero topocentric distance in extended optical prediction".into(),
        ));
    }
    let (ra, dec) = radec_from_vector(rho);

    // d rho / d theta (3 x dim) in Equatorial frame before light-time feedback.
    let mut p = vec![[0.0; 3]; dim];
    for j in 0..6 {
        for i in 0..3 {
            p[j][i] = (0..3).map(|m| rot.0[i][m] * phi.0[m][j]).sum();
        }
    }
    for (c, &ak) in fitted_ng.iter().enumerate() {
        for i in 0..3 {
            p[6 + c][i] = (0..3).map(|m| rot.0[i][m] * sens[m][ak]).sum();
        }
    }

    if light_time {
        let vel_bary = vel_eq + sun_vel_eq;
        let u = rho / rn;
        let denom = 1.0 + u.dot(vel_bary) * INV_C_DAY_AU;
        for col in p.iter_mut() {
            let q = (u.x() * col[0] + u.y() * col[1] + u.z() * col[2]) / denom;
            for i in 0..3 {
                col[i] -= vel_bary.0[i] * q * INV_C_DAY_AU;
            }
        }
    }

    let a = sky_partials(rho);
    let mut h_cols = vec![[0.0; 2]; dim];
    for j in 0..dim {
        h_cols[j][0] = a[0][0] * p[j][0] + a[0][1] * p[j][1] + a[0][2] * p[j][2];
        h_cols[j][1] = a[1][0] * p[j][0] + a[1][1] * p[j][1] + a[1][2] * p[j][2];
    }
    Ok((ra, dec, h_cols))
}

struct ExtendedLinearization {
    chi2_optical: f64,
    chi2_radar: f64,
    chi2_prior: f64,
    opt_chi2_each: Vec<f64>,
    rad_chi2_each: Vec<f64>,
    opt_resid: Vec<[f64; 2]>,
    rad_resid: Vec<f64>,
    normal: Vec<Vec<f64>>,
    grad: Vec<f64>,
}

impl ExtendedLinearization {
    fn objective(&self) -> f64 {
        self.chi2_optical + self.chi2_radar + self.chi2_prior
    }
}

#[allow(clippy::too_many_arguments)]
fn linearize_extended(
    state: &CartesianElements,
    non_grav: [f64; 3],
    epoch: Epoch,
    opt_obs: &[Observation],
    opt_weights: &[[[f64; 2]; 2]],
    opt_observers: &[ObserverState],
    opt_active: &[bool],
    rad_obs: &[RadarObservation],
    rad_active: &[bool],
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
    base_force_config: &ForceConfig,
    asteroids: &[&dyn MassivePerturber],
    config: &ExtendedLsqConfig,
    fitted_ng: &[usize],
    with_jacobian: bool,
) -> Result<ExtendedLinearization> {
    let dim = 6 + fitted_ng.len();
    let mut fcfg = base_force_config.clone();
    fcfg.non_grav_a1 = non_grav[0];
    fcfg.non_grav_a2 = non_grav[1];
    fcfg.non_grav_a3 = non_grav[2];
    fcfg.non_grav_model = config.non_grav_model;

    let force = NBodyForceModel::new(ephem, fcfg, state.frame).with_asteroids(asteroids.to_vec());
    let prop = GaussRadau15::new(&force).with_epsilon(config.ias15_epsilon);
    let lt = config.lsq.light_time_correction;

    // Single chained forward/backward propagation across all optical and radar epochs.
    let n_opt = opt_obs.len();
    let mut all_epochs = Vec::with_capacity(n_opt + rad_obs.len());
    for o in opt_obs {
        all_epochs.push(o.epoch);
    }
    for ro in rad_obs {
        all_epochs.push(ro.epoch);
    }
    let nodes = propagate_all_epochs(state, epoch, &all_epochs, &prop, with_jacobian)?;
    let opt_nodes = &nodes[..n_opt];
    let rad_nodes = &nodes[n_opt..];

    // Parallel evaluation over optical observations (deterministic sequential reduction below).
    let opt_evals: Vec<([f64; 2], f64, Vec<[f64; 2]>)> = opt_obs
        .par_iter()
        .enumerate()
        .map(|(i, o)| {
            let need_j = with_jacobian && opt_active[i];
            let (ra, dec, h) = predict_optical_from_node(
                &opt_nodes[i],
                o.epoch,
                &opt_observers[i],
                &prop,
                fitted_ng,
                lt,
                need_j,
            )?;
            let r = sky_residual(o, ra, dec);
            let c2 = quad2(&opt_weights[i], &r);
            Ok((r, c2, h))
        })
        .collect::<Result<Vec<_>>>()?;

    // Parallel evaluation over radar observations.
    let rad_evals: Vec<(f64, f64, Vec<f64>)> = rad_obs
        .par_iter()
        .enumerate()
        .map(|(i, ro)| {
            let need_j = with_jacobian && rad_active[i];
            let node = &rad_nodes[i];
            let geom = solve_radar_geometry(
                &node.state,
                ro.epoch,
                ro,
                &prop,
                ephem,
                catalog,
                eop,
                need_j,
            )?;
            let res = ro.value - geom.prediction.value;
            let norm_r = res / ro.sigma;
            let c2 = norm_r * norm_r;
            let h = if need_j {
                let (st_b, phi_lt, sens_lt) = prop.propagate_with_augmented_stm(
                    &node.state,
                    ro.epoch,
                    geom.prediction.bounce_epoch,
                )?;
                let (phi, sens) = chain_augmented(&node.phi, &node.sens, &phi_lt, &sens_lt);
                let acc_frame =
                    force.acceleration(geom.prediction.bounce_epoch, st_b.pos, st_b.vel)?;
                let acc_eq = Frame::rotate_vec3(acc_frame, st_b.frame, Frame::Equatorial);
                let g_b = geom.bounce_state_partials(ro, st_b.frame, acc_eq)?;
                let mut row = vec![0.0; dim];
                for j in 0..6 {
                    row[j] = (0..6).map(|m| g_b[m] * phi.0[m][j]).sum();
                }
                for (c, &ak) in fitted_ng.iter().enumerate() {
                    row[6 + c] = (0..6).map(|m| g_b[m] * sens[m][ak]).sum();
                }
                row
            } else {
                Vec::new()
            };
            Ok((res, c2, h))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut chi2_optical = 0.0;
    let mut chi2_radar = 0.0;
    let mut opt_chi2_each = Vec::with_capacity(opt_obs.len());
    let mut opt_resid = Vec::with_capacity(opt_obs.len());
    let mut rad_chi2_each = Vec::with_capacity(rad_obs.len());
    let mut rad_resid = Vec::with_capacity(rad_obs.len());
    let mut normal = vec![vec![0.0; dim]; dim];
    let mut grad = vec![0.0; dim];

    for (i, (r, c2, h)) in opt_evals.into_iter().enumerate() {
        opt_resid.push(r);
        opt_chi2_each.push(c2);
        if !opt_active[i] {
            continue;
        }
        chi2_optical += c2;
        if with_jacobian {
            let w = &opt_weights[i];
            let mut wh0 = vec![0.0; dim];
            let mut wh1 = vec![0.0; dim];
            for j in 0..dim {
                wh0[j] = w[0][0] * h[j][0] + w[0][1] * h[j][1];
                wh1[j] = w[1][0] * h[j][0] + w[1][1] * h[j][1];
            }
            for j in 0..dim {
                for k in 0..dim {
                    normal[j][k] += h[j][0] * wh0[k] + h[j][1] * wh1[k];
                }
                grad[j] += wh0[j] * r[0] + wh1[j] * r[1];
            }
        }
    }

    for (i, (res, c2, h)) in rad_evals.into_iter().enumerate() {
        rad_resid.push(res);
        rad_chi2_each.push(c2);
        if !rad_active[i] {
            continue;
        }
        chi2_radar += c2;
        if with_jacobian {
            let w = 1.0 / (rad_obs[i].sigma * rad_obs[i].sigma);
            for j in 0..dim {
                let whj = w * h[j];
                for k in 0..dim {
                    normal[j][k] += whj * h[k];
                }
                grad[j] += whj * res;
            }
        }
    }

    // Optional Gaussian Tikhonov regularization on fitted non-gravitational parameters.
    let mut chi2_prior = 0.0;
    if let Some(sigmas) = config.prior_non_grav_sigma {
        for (c, &ak) in fitted_ng.iter().enumerate() {
            let sig = sigmas[ak];
            if sig.is_finite() && sig > 0.0 {
                let diff = config.initial_non_grav[ak] - non_grav[ak];
                let inv_var = 1.0 / (sig * sig);
                chi2_prior += diff * diff * inv_var;
                if with_jacobian {
                    normal[6 + c][6 + c] += inv_var;
                    grad[6 + c] += diff * inv_var;
                }
            }
        }
    }

    Ok(ExtendedLinearization {
        chi2_optical,
        chi2_radar,
        chi2_prior,
        opt_chi2_each,
        rad_chi2_each,
        opt_resid,
        rad_resid,
        normal,
        grad,
    })
}

/// Solve `(N + lambda diag(N)) dx = g` with Jacobi diagonal scaling; Cholesky with
/// Gaussian-elimination-with-partial-pivoting fallback. Returns `(dx, diag_scale)`.
fn solve_damped_n(normal: &[Vec<f64>], grad: &[f64], lambda: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = grad.len();
    let mut d = vec![0.0; n];
    for i in 0..n {
        if !normal[i][i].is_finite() || normal[i][i] <= 0.0 {
            return Err(StatOrbError::Singular(
                "extended normal matrix has a non-positive diagonal".into(),
            ));
        }
        d[i] = normal[i][i].sqrt();
    }
    let mut a = MatN::zeros(n);
    let mut b = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            a.set(i, j, normal[i][j] / (d[i] * d[j]));
        }
        a.set(i, i, a.get(i, i) + lambda);
        b[i] = grad[i] / d[i];
    }
    let y = match a.cholesky() {
        Ok(l) => {
            let mut z = vec![0.0; n];
            for i in 0..n {
                let s: f64 = (0..i).map(|k| l.get(i, k) * z[k]).sum();
                z[i] = (b[i] - s) / l.get(i, i);
            }
            let mut y = vec![0.0; n];
            for i in (0..n).rev() {
                let s: f64 = ((i + 1)..n).map(|k| l.get(k, i) * y[k]).sum();
                y[i] = (z[i] - s) / l.get(i, i);
            }
            y
        }
        Err(_) => a.solve(&b)?,
    };
    let dx: Vec<f64> = (0..n).map(|i| y[i] / d[i]).collect();
    Ok((dx, d))
}

/// Invert a symmetric normal matrix `N` using Jacobi scaling + Gauss-Jordan elimination
/// with partial pivoting.
fn invert_normal_n(normal: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    let n = normal.len();
    let mut d = vec![0.0; n];
    for i in 0..n {
        if !normal[i][i].is_finite() || normal[i][i] <= 0.0 {
            return Err(StatOrbError::Singular(
                "extended normal matrix has a non-positive diagonal".into(),
            ));
        }
        d[i] = normal[i][i].sqrt();
    }
    let mut a = vec![vec![0.0; n]; n];
    let mut inv = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = normal[i][j] / (d[i] * d[j]);
        }
        inv[i][i] = 1.0;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, r) in a.iter().enumerate().skip(col + 1) {
            if r[col].abs() > max_val {
                max_val = r[col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-18 || !max_val.is_finite() {
            return Err(StatOrbError::Singular(
                "singular extended normal matrix in covariance inversion".into(),
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            inv.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for k in 0..n {
            a[col][k] /= piv;
            inv[col][k] /= piv;
        }
        for row in 0..n {
            if row != col {
                let factor = a[row][col];
                for k in 0..n {
                    a[row][k] -= factor * a[col][k];
                    inv[row][k] -= factor * inv[col][k];
                }
            }
        }
    }

    let mut cov = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            cov[i][j] = 0.5 * (inv[i][j] + inv[j][i]) / (d[i] * d[j]);
        }
    }
    Ok(cov)
}

#[allow(clippy::too_many_arguments)]
fn lm_fit_extended(
    mut state: CartesianElements,
    mut non_grav: [f64; 3],
    epoch: Epoch,
    opt_obs: &[Observation],
    opt_weights: &[[[f64; 2]; 2]],
    opt_observers: &[ObserverState],
    opt_active: &[bool],
    rad_obs: &[RadarObservation],
    rad_active: &[bool],
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
    base_force_config: &ForceConfig,
    asteroids: &[&dyn MassivePerturber],
    config: &ExtendedLsqConfig,
    fitted_ng: &[usize],
    iter_budget: usize,
) -> Result<(CartesianElements, [f64; 3], usize, bool)> {
    let dim = 6 + fitted_ng.len();
    let mut lambda = config.lsq.lambda_init;
    let mut lin = linearize_extended(
        &state,
        non_grav,
        epoch,
        opt_obs,
        opt_weights,
        opt_observers,
        opt_active,
        rad_obs,
        rad_active,
        ephem,
        catalog,
        eop,
        base_force_config,
        asteroids,
        config,
        fitted_ng,
        true,
    )?;
    let mut iterations = 0usize;
    let mut converged = false;

    while iterations < iter_budget {
        iterations += 1;
        let mut accepted = false;
        let cur_obj = lin.objective();

        for _ in 0..20 {
            let (dx, d_scale) = match solve_damped_n(&lin.normal, &lin.grad, lambda) {
                Ok(sol) => sol,
                Err(_) => {
                    lambda *= 10.0;
                    continue;
                }
            };
            let v6 = state.to_vec6();
            let trial_state = CartesianElements::from_vec6(
                Vec6(std::array::from_fn(|i| v6.0[i] + dx[i])),
                state.frame,
            );
            let mut trial_ng = non_grav;
            for (c, &ak) in fitted_ng.iter().enumerate() {
                trial_ng[ak] += dx[6 + c];
            }

            let trial_obj = linearize_extended(
                &trial_state,
                trial_ng,
                epoch,
                opt_obs,
                opt_weights,
                opt_observers,
                opt_active,
                rad_obs,
                rad_active,
                ephem,
                catalog,
                eop,
                base_force_config,
                asteroids,
                config,
                fitted_ng,
                false,
            )
            .map(|l| l.objective())
            .unwrap_or(f64::INFINITY);

            if trial_obj.is_finite() && trial_obj <= cur_obj {
                let dobj = cur_obj - trial_obj;
                // Component-wise dimensionless step measure handling disparate scales (AU vs A2 ~ 1e-14).
                let mut step_rel = 0.0f64;
                for i in 0..dim {
                    let cur_val = if i < 6 {
                        v6.0[i].abs()
                    } else {
                        non_grav[fitted_ng[i - 6]].abs()
                    };
                    let denom = cur_val.max(1.0 / d_scale[i]).max(1e-300);
                    step_rel = step_rel.max(dx[i].abs() / denom);
                }

                state = trial_state;
                non_grav = trial_ng;
                lambda = (lambda / 10.0).max(1e-12);
                lin = linearize_extended(
                    &state,
                    non_grav,
                    epoch,
                    opt_obs,
                    opt_weights,
                    opt_observers,
                    opt_active,
                    rad_obs,
                    rad_active,
                    ephem,
                    catalog,
                    eop,
                    base_force_config,
                    asteroids,
                    config,
                    fitted_ng,
                    true,
                )?;
                accepted = true;
                if dobj <= config.lsq.tol_chi2 * lin.objective().max(1.0)
                    || step_rel <= config.lsq.tol_step
                {
                    converged = true;
                }
                break;
            }
            lambda *= 10.0;
            if lambda > 1e12 {
                break;
            }
        }
        if !accepted {
            converged = lin.grad.iter().all(|g| g.is_finite());
            break;
        }
        if converged {
            break;
        }
    }

    Ok((state, non_grav, iterations, converged))
}

/// Extended `(6 + k)`-parameter Levenberg-Marquardt differential correction combining
/// optical astrometry, planetary radar delay/Doppler measurements, and simultaneous
/// non-gravitational parameter estimation `(A1, A2, A3)`.
///
/// Uses [`GaussRadau15::propagate_with_augmented_stm`] with [`NBodyForceModel`] to compute
/// state and non-gravitational Jacobians in a single augmented integration pass per
/// observation.
///
/// With `config.lsq.outlier_rejection`, each converged pass first recovers rejected
/// observations whose normalized residual fell below `0.75 * outlier_sigma`; if none were
/// recovered, it rejects an adaptive batch of the worst active observations (all within 75 %
/// of the worst normalized residual and above `outlier_sigma`, at most 5 % of the active
/// observations per pass, never below `dim` active scalars or above `max_outlier_fraction`),
/// then refits until no active observation exceeds `outlier_sigma`.
#[allow(clippy::too_many_arguments)]
pub fn differential_correction_extended(
    initial_state: &CartesianElements,
    epoch: Epoch,
    optical_obs: &ObservationSet,
    optical_observers: &[ObserverState],
    radar_obs: &[RadarObservation],
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    force_config: &ForceConfig,
    config: &ExtendedLsqConfig,
) -> Result<ExtendedFitResult> {
    differential_correction_extended_with_asteroids(
        initial_state,
        epoch,
        optical_obs,
        optical_observers,
        radar_obs,
        ephem,
        catalog,
        force_config,
        &[],
        config,
    )
}

/// [`differential_correction_extended`] with additional massive point-mass perturbers
/// (e.g. the 16 DE440/DE441 main-belt asteroids of `sb441-n16.bsp` built with
/// [`statorb_dynamics::de440_asteroids_from_spk`]) added to the [`NBodyForceModel`] used for
/// every propagation and variational-equation integration of the fit.
///
/// An empty `asteroids` slice is identical to [`differential_correction_extended`]. The
/// perturbers only enter the dynamics (and hence the state transition matrix); their masses
/// are not estimated.
#[allow(clippy::too_many_arguments)]
pub fn differential_correction_extended_with_asteroids(
    initial_state: &CartesianElements,
    epoch: Epoch,
    optical_obs: &ObservationSet,
    optical_observers: &[ObserverState],
    radar_obs: &[RadarObservation],
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    force_config: &ForceConfig,
    asteroids: &[&dyn MassivePerturber],
    config: &ExtendedLsqConfig,
) -> Result<ExtendedFitResult> {
    differential_correction_extended_with_asteroids_eop(
        initial_state,
        epoch,
        optical_obs,
        optical_observers,
        radar_obs,
        ephem,
        catalog,
        None,
        force_config,
        asteroids,
        config,
    )
}

/// [`differential_correction_extended_with_asteroids`] with optional IERS Earth Orientation
/// Parameters (`DUT1` and polar motion) applied to planetary radar station states.
#[allow(clippy::too_many_arguments)]
pub fn differential_correction_extended_with_asteroids_eop(
    initial_state: &CartesianElements,
    epoch: Epoch,
    optical_obs: &ObservationSet,
    optical_observers: &[ObserverState],
    radar_obs: &[RadarObservation],
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
    force_config: &ForceConfig,
    asteroids: &[&dyn MassivePerturber],
    config: &ExtendedLsqConfig,
) -> Result<ExtendedFitResult> {
    differential_correction_extended_impl(
        initial_state,
        epoch,
        optical_obs,
        optical_observers,
        radar_obs,
        ephem,
        catalog,
        eop,
        force_config,
        asteroids,
        config,
        OutlierStrategy::AdaptiveBatch,
    )
}

#[allow(clippy::too_many_arguments)]
fn differential_correction_extended_impl(
    initial_state: &CartesianElements,
    epoch: Epoch,
    optical_obs: &ObservationSet,
    optical_observers: &[ObserverState],
    radar_obs: &[RadarObservation],
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
    force_config: &ForceConfig,
    asteroids: &[&dyn MassivePerturber],
    config: &ExtendedLsqConfig,
    strategy: OutlierStrategy,
) -> Result<ExtendedFitResult> {
    let opt = &optical_obs.observations;
    if optical_observers.len() != opt.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "differential_correction_extended: {} optical observations but {} observer states",
            opt.len(),
            optical_observers.len()
        )));
    }
    for (i, ro) in radar_obs.iter().enumerate() {
        if !ro.sigma.is_finite() || ro.sigma <= 0.0 || !ro.value.is_finite() {
            return Err(StatOrbError::InvalidArgument(format!(
                "invalid radar observation value/sigma at index {i}"
            )));
        }
    }

    let mut fitted_ng = Vec::with_capacity(3);
    let mut fitted_param_names = vec![
        "x".to_string(),
        "y".to_string(),
        "z".to_string(),
        "vx".to_string(),
        "vy".to_string(),
        "vz".to_string(),
    ];
    if config.fit_a1 {
        fitted_ng.push(0);
        fitted_param_names.push("A1".to_string());
    }
    if config.fit_a2 {
        fitted_ng.push(1);
        fitted_param_names.push("A2".to_string());
    }
    if config.fit_a3 {
        fitted_ng.push(2);
        fitted_param_names.push("A3".to_string());
    }
    let dim = 6 + fitted_ng.len();

    let opt_weights: Vec<[[f64; 2]; 2]> =
        opt.iter().map(observation_weight).collect::<Result<_>>()?;
    let mut opt_active: Vec<bool> = opt.iter().map(|o| o.active).collect();
    let mut rad_active: Vec<bool> = radar_obs.iter().map(|r| r.active).collect();

    let scalar_count = |oa: &[bool], ra: &[bool]| -> usize {
        2 * oa.iter().filter(|&&b| b).count() + ra.iter().filter(|&&b| b).count()
    };
    if scalar_count(&opt_active, &rad_active) < dim {
        return Err(StatOrbError::InsufficientData(format!(
            "extended least squares needs at least {dim} active scalar measurements"
        )));
    }

    let total_obs = opt.len() + radar_obs.len();
    let max_rejected = ((config.lsq.max_outlier_fraction * total_obs as f64).floor() as usize)
        .min(total_obs.saturating_sub(dim.div_ceil(2)));
    let recover_sigma = 0.75 * config.lsq.outlier_sigma;

    let mut state = *initial_state;
    let mut non_grav = config.initial_non_grav;
    let mut total_iter = 0usize;
    let mut converged;
    let max_passes = if config.lsq.outlier_rejection {
        total_obs + 1
    } else {
        1
    };
    let mut pass = 0usize;

    loop {
        pass += 1;
        let budget = config.lsq.max_iterations.saturating_sub(total_iter).max(1);
        let (st_new, ng_new, it, conv) = lm_fit_extended(
            state,
            non_grav,
            epoch,
            opt,
            &opt_weights,
            optical_observers,
            &opt_active,
            radar_obs,
            &rad_active,
            ephem,
            catalog,
            eop,
            force_config,
            asteroids,
            config,
            &fitted_ng,
            budget,
        )?;
        state = st_new;
        non_grav = ng_new;
        total_iter += it;
        converged = conv;

        if !config.lsq.outlier_rejection || pass >= max_passes {
            break;
        }

        let lin = linearize_extended(
            &state,
            non_grav,
            epoch,
            opt,
            &opt_weights,
            optical_observers,
            &opt_active,
            radar_obs,
            &rad_active,
            ephem,
            catalog,
            eop,
            force_config,
            asteroids,
            config,
            &fitted_ng,
            false,
        )?;

        let mut changed = false;
        // Recover previously rejected optical or radar observations that now fit well.
        for i in 0..opt.len() {
            if !opt_active[i] && lin.opt_chi2_each[i].sqrt() < recover_sigma {
                opt_active[i] = true;
                changed = true;
            }
        }
        for i in 0..radar_obs.len() {
            if !rad_active[i] && lin.rad_chi2_each[i].sqrt() < recover_sigma {
                rad_active[i] = true;
                changed = true;
            }
        }

        // Reject an adaptive batch of the worst active observations above outlier_sigma.
        let rejected =
            opt_active.iter().filter(|&&b| !b).count() + rad_active.iter().filter(|&&b| !b).count();
        if !changed && rejected < max_rejected {
            let opt_scores: Vec<f64> = lin.opt_chi2_each.iter().map(|c| c.sqrt()).collect();
            let rad_scores: Vec<f64> = lin.rad_chi2_each.iter().map(|c| c.sqrt()).collect();
            let (opt_rej, rad_rej) = select_outlier_batch(
                &opt_scores,
                &opt_active,
                &rad_scores,
                &rad_active,
                config.lsq.outlier_sigma,
                dim,
                max_rejected - rejected,
                strategy,
            );
            for i in opt_rej {
                if let Some(flag) = opt_active.get_mut(i) {
                    *flag = false;
                    changed = true;
                }
            }
            for i in rad_rej {
                if let Some(flag) = rad_active.get_mut(i) {
                    *flag = false;
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }

    let lin = linearize_extended(
        &state,
        non_grav,
        epoch,
        opt,
        &opt_weights,
        optical_observers,
        &opt_active,
        radar_obs,
        &rad_active,
        ephem,
        catalog,
        eop,
        force_config,
        asteroids,
        config,
        &fitted_ng,
        true,
    )?;
    let covariance = invert_normal_n(&lin.normal)?;

    let n_opt_act = opt_active.iter().filter(|&&b| b).count();
    let n_rad_act = rad_active.iter().filter(|&&b| b).count();
    let chi2_total = lin.chi2_optical + lin.chi2_radar;
    let dof = (2 * n_opt_act + n_rad_act).saturating_sub(dim).max(1);
    let reduced_chi2 = chi2_total / dof as f64;

    let optical_rms_arcsec = if n_opt_act > 0 {
        let mut sumsq = 0.0;
        for i in 0..opt.len() {
            if opt_active[i] {
                sumsq += lin.opt_resid[i][0].powi(2) + lin.opt_resid[i][1].powi(2);
            }
        }
        (sumsq / (2 * n_opt_act) as f64).sqrt() * RAD_TO_ARCSEC
    } else {
        0.0
    };

    let radar_rms_normalized = if n_rad_act > 0 {
        (lin.chi2_radar / n_rad_act as f64).sqrt()
    } else {
        0.0
    };

    Ok(ExtendedFitResult {
        state,
        epoch,
        non_grav,
        fitted_param_names,
        covariance,
        optical_residuals_ra_arcsec: lin.opt_resid.iter().map(|r| r[0] * RAD_TO_ARCSEC).collect(),
        optical_residuals_dec_arcsec: lin.opt_resid.iter().map(|r| r[1] * RAD_TO_ARCSEC).collect(),
        radar_residuals: lin.rad_resid,
        chi2_optical: lin.chi2_optical,
        chi2_radar: lin.chi2_radar,
        chi2_total,
        reduced_chi2,
        optical_rms_arcsec,
        radar_rms_normalized,
        iterations: total_iter,
        converged,
        optical_active_mask: opt_active,
        radar_active_mask: rad_active,
        outer_passes: pass,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsq::predict_sky;
    use crate::lsq::test_support::gauss;
    use crate::radar::{predict_radar_observation, RadarMeasurementKind};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use statorb_core::constants::{wrap_two_pi, ARCSEC_TO_RAD, AU_KM, DEG_TO_RAD};
    use statorb_core::{CometaryElements, KeplerianElements, Orbit, OrbitalElements, TimeScale};
    use statorb_ephem::{observer_heliocentric_state, AnalyticalEphemeris, Body};

    #[allow(clippy::too_many_arguments)]
    fn make_optical_obs(
        truth: &CartesianElements,
        epoch: Epoch,
        days: &[f64],
        sigma_arcsec: f64,
        seed: u64,
        ephem: &AnalyticalEphemeris,
        catalog: &ObservatoryCatalog,
        prop: &dyn Propagator,
    ) -> (ObservationSet, Vec<ObserverState>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let sig = sigma_arcsec * ARCSEC_TO_RAD;
        let site = catalog.get("F51").unwrap();
        let mut obs = Vec::with_capacity(days.len());
        let mut observers = Vec::with_capacity(days.len());
        for &d in days {
            let t = epoch.add_days(d);
            let o = observer_heliocentric_state(site, t, ephem, truth.frame).unwrap();
            let (ra, dec) = predict_sky(truth, epoch, t, &o, prop, true).unwrap();
            let dra = gauss(&mut rng) * sig / dec.cos();
            let ddec = gauss(&mut rng) * sig;
            obs.push(Observation {
                designation: "SYNTH".into(),
                epoch: t,
                ra_rad: wrap_two_pi(ra + dra),
                dec_rad: dec + ddec,
                sigma_ra_rad: sig,
                sigma_dec_rad: sig,
                corr_ra_dec: 0.0,
                mag: None,
                mag_band: None,
                mag_sigma: None,
                obs_code: "F51".into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            });
            observers.push(o);
        }
        (ObservationSet::new("SYNTH", obs), observers)
    }

    #[test]
    fn bennu_like_yarkovsky_a2_recovery_optical_plus_radar() {
        let ephem = AnalyticalEphemeris::new();
        let catalog = ObservatoryCatalog::builtin();
        let epoch = Epoch::from_mjd(58_000.0, TimeScale::Tt);

        // (101955) Bennu-like Apollo NEO elements.
        let kep = KeplerianElements {
            a: 1.126_391,
            e: 0.203_745,
            i: 6.034_9 * DEG_TO_RAD,
            omega_node: 2.060_9 * DEG_TO_RAD,
            arg_peri: 66.223_1 * DEG_TO_RAD,
            mean_anom: 101.703_9 * DEG_TO_RAD,
        };
        let truth = Orbit::new("BENNU", epoch, OrbitalElements::Keplerian(kep))
            .to_cartesian(Frame::Ecliptic)
            .unwrap();
        let true_a2 = -4.6e-14; // AU/day^2 (Bennu Yarkovsky transverse acceleration)

        let base_force = ForceConfig {
            perturbers: vec![Body::Earth, Body::Mars, Body::Jupiter, Body::Saturn],
            relativity: true,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
            non_grav_model: NonGravModel::YarkovskyInverseR2,
        };
        let mut true_force_cfg = base_force.clone();
        true_force_cfg.non_grav_a2 = true_a2;
        let true_force = NBodyForceModel::new(&ephem, true_force_cfg, Frame::Ecliptic);
        let true_prop = GaussRadau15::new(&true_force);

        // Multi-year arc (~12 years = [-2200, +2200] days, matching Bennu's 1999-2011 radar baseline).
        let opt_days: Vec<f64> = (0..45).map(|k| -2200.0 + k as f64 * 100.0).collect();
        let (opt_set, opt_observers) = make_optical_obs(
            &truth, epoch, &opt_days, 0.2, 42, &ephem, &catalog, &true_prop,
        );

        // Synthetic Goldstone DSS-14 (253) radar delay & Doppler across well-separated apparitions
        // (0.05 us / 0.05 Hz precision, matching Arecibo/Goldstone Bennu radar ranging).
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let radar_days = [
            -2190.0, -1750.0, -1300.0, -850.0, -400.0, 50.0, 500.0, 950.0, 1400.0, 1850.0, 2190.0,
        ];
        let mut radar_obs = Vec::new();
        for &d in &radar_days {
            let t = epoch.add_days(d);
            let template_delay = RadarObservation {
                designation: "BENNU".into(),
                epoch: t,
                kind: RadarMeasurementKind::DelayMicrosec,
                value: 0.0,
                sigma: 0.05, // 0.05 us (~7.5 m)
                freq_mhz: 8560.0,
                tx_code: "253".into(),
                rx_code: "253".into(),
                active: true,
            };
            let pred = predict_radar_observation(
                &truth,
                epoch,
                &template_delay,
                &true_prop,
                &ephem,
                &catalog,
            )
            .unwrap();
            let mut obs_d = template_delay;
            obs_d.value = pred.delay_us + gauss(&mut rng) * obs_d.sigma;
            radar_obs.push(obs_d);

            let obs_f = RadarObservation {
                designation: "BENNU".into(),
                epoch: t,
                kind: RadarMeasurementKind::DopplerHz,
                value: pred.doppler_hz + gauss(&mut rng) * 0.05,
                sigma: 0.05, // 0.05 Hz
                freq_mhz: 8560.0,
                tx_code: "253".into(),
                rx_code: "253".into(),
                active: true,
            };
            radar_obs.push(obs_f);
        }

        // Perturbed initial guess (10,000 km position error, zero initial A2).
        let mut g = truth.to_vec6();
        g.0[0] += 5e-5;
        g.0[1] -= 4e-5;
        g.0[2] += 3e-5;
        g.0[3] -= 2e-7;
        g.0[4] += 3e-7;
        g.0[5] -= 1e-7;
        let guess = CartesianElements::from_vec6(g, truth.frame);

        let cfg = ExtendedLsqConfig {
            lsq: LeastSquaresConfig {
                outlier_rejection: false,
                ..LeastSquaresConfig::default()
            },
            fit_a1: false,
            fit_a2: true,
            fit_a3: false,
            initial_non_grav: [0.0; 3],
            non_grav_model: NonGravModel::YarkovskyInverseR2,
            prior_non_grav_sigma: None,
            ias15_epsilon: 1e-9,
        };

        let res = differential_correction_extended(
            &guess,
            epoch,
            &opt_set,
            &opt_observers,
            &radar_obs,
            &ephem,
            &catalog,
            &base_force,
            &cfg,
        )
        .unwrap();

        assert!(res.converged, "Bennu fit did not converge");
        assert_eq!(
            res.fitted_param_names,
            vec!["x", "y", "z", "vx", "vy", "vz", "A2"]
        );
        assert_eq!(res.covariance.len(), 7);

        let a2_rel_err = (res.non_grav[1] - true_a2).abs() / true_a2.abs();
        let pos_err_km = (res.state.pos - truth.pos).norm() * AU_KM;
        assert!(
            a2_rel_err < 0.02,
            "A2 recovery error {:.4}% (fitted={:e}, truth={:e}, sigma={:e})",
            a2_rel_err * 100.0,
            res.non_grav[1],
            true_a2,
            res.covariance[6][6].sqrt()
        );
        assert!(
            pos_err_km < 1.0,
            "Bennu state error {pos_err_km:.4} km exceeds 1 km"
        );
        assert!(
            res.reduced_chi2 > 0.3 && res.reduced_chi2 < 2.5,
            "reduced_chi2 = {}",
            res.reduced_chi2
        );
        assert!(res.optical_rms_arcsec < 0.6);
        assert!(res.radar_rms_normalized < 2.0);
    }

    #[test]
    fn oumuamua_like_hyperbolic_a1_recovery_optical_only() {
        let ephem = AnalyticalEphemeris::new();
        let catalog = ObservatoryCatalog::builtin();
        let t_peri = Epoch::from_mjd(58_005.5, TimeScale::Tt);
        // 30-day optical arc spanning perihelion ([-15, +15] days) where 1/r^2 peaks strongly
        // and the ~180 deg true-anomaly sweep breaks the A1 vs. central-gravity degeneracy.
        let epoch = t_peri;

        // 1I/'Oumuamua-like hyperbolic orbit (q = 0.255 AU, e = 1.20, i = 122.7 deg).
        let com = CometaryElements {
            q: 0.255,
            e: 1.20,
            i: 122.7 * DEG_TO_RAD,
            omega_node: 24.6 * DEG_TO_RAD,
            arg_peri: 241.7 * DEG_TO_RAD,
            tp_mjd_tt: t_peri.mjd_tt(),
        };
        let truth = Orbit::new("1I", epoch, OrbitalElements::Cometary(com))
            .to_cartesian(Frame::Ecliptic)
            .unwrap();
        let true_a1 = 2.8e-10; // AU/day^2 (1I/'Oumuamua radial non-grav)

        let base_force = ForceConfig {
            perturbers: vec![Body::Earth, Body::Jupiter, Body::Saturn],
            relativity: true,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
            non_grav_model: NonGravModel::YarkovskyInverseR2,
        };
        let mut true_force_cfg = base_force.clone();
        true_force_cfg.non_grav_a1 = true_a1;
        let true_force = NBodyForceModel::new(&ephem, true_force_cfg, Frame::Ecliptic);
        let true_prop = GaussRadau15::new(&true_force);

        // 30-day optical arc spanning perihelion (61 epochs, 0.1 mas space-astrometry precision
        // to break the radial A1/r^2 vs. solar-gravity correlation to < 1%).
        let opt_days: Vec<f64> = (-30..=30).map(|k| k as f64 * 0.5).collect();
        let (opt_set, opt_observers) = make_optical_obs(
            &truth, epoch, &opt_days, 0.0001, 1337, &ephem, &catalog, &true_prop,
        );

        let mut g = truth.to_vec6();
        g.0[0] += 1e-4;
        g.0[1] -= 1e-4;
        g.0[2] += 5e-5;
        g.0[3] -= 5e-6;
        g.0[4] += 5e-6;
        g.0[5] -= 2e-6;
        let guess = CartesianElements::from_vec6(g, truth.frame);

        let cfg = ExtendedLsqConfig {
            lsq: LeastSquaresConfig {
                outlier_rejection: false,
                ..LeastSquaresConfig::default()
            },
            fit_a1: true,
            fit_a2: false,
            fit_a3: false,
            initial_non_grav: [0.0; 3],
            non_grav_model: NonGravModel::YarkovskyInverseR2,
            prior_non_grav_sigma: None,
            ias15_epsilon: 1e-9,
        };

        let res = differential_correction_extended(
            &guess,
            epoch,
            &opt_set,
            &opt_observers,
            &[],
            &ephem,
            &catalog,
            &base_force,
            &cfg,
        )
        .unwrap();

        assert!(res.converged, "1I/'Oumuamua fit did not converge");
        assert_eq!(
            res.fitted_param_names,
            vec!["x", "y", "z", "vx", "vy", "vz", "A1"]
        );
        let a1_rel_err = (res.non_grav[0] - true_a1).abs() / true_a1.abs();
        assert!(
            a1_rel_err < 0.01,
            "A1 recovery error {:.4}% (fitted={:e}, truth={:e}, sigma={:e})",
            a1_rel_err * 100.0,
            res.non_grav[0],
            true_a1,
            res.covariance[6][6].sqrt()
        );
        assert_eq!(res.chi2_radar, 0.0);
        assert!(res.reduced_chi2 > 0.3 && res.reduced_chi2 < 2.5);
    }

    #[test]
    fn extended_fit_rejects_optical_and_radar_outliers_and_supports_prior() {
        let ephem = AnalyticalEphemeris::new();
        let catalog = ObservatoryCatalog::builtin();
        let epoch = Epoch::from_mjd(59_000.0, TimeScale::Tt);

        let kep = KeplerianElements {
            a: 1.25,
            e: 0.25,
            i: 8.0 * DEG_TO_RAD,
            omega_node: 0.5,
            arg_peri: 1.0,
            mean_anom: 0.8,
        };
        let truth = Orbit::new("OUTLIER", epoch, OrbitalElements::Keplerian(kep))
            .to_cartesian(Frame::Ecliptic)
            .unwrap();
        let base_force = ForceConfig {
            perturbers: vec![Body::Earth, Body::Jupiter],
            relativity: true,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
            non_grav_model: NonGravModel::YarkovskyInverseR2,
        };
        let true_force = NBodyForceModel::new(&ephem, base_force.clone(), Frame::Ecliptic);
        let true_prop = GaussRadau15::new(&true_force);

        let opt_days: Vec<f64> = (0..12).map(|k| k as f64 * 10.0).collect();
        let (mut opt_set, opt_observers) = make_optical_obs(
            &truth, epoch, &opt_days, 0.3, 99, &ephem, &catalog, &true_prop,
        );
        // Inject a 15" optical outlier.
        opt_set.observations[5].dec_rad += 15.0 * ARCSEC_TO_RAD;

        let mut rng = ChaCha8Rng::seed_from_u64(199);
        let mut radar_obs = Vec::new();
        for &d in &[2.0, 3.0, 35.0, 36.0, 70.0, 71.0, 100.0, 101.0] {
            let t = epoch.add_days(d);
            let tmpl = RadarObservation {
                designation: "OUTLIER".into(),
                epoch: t,
                kind: RadarMeasurementKind::DelayMicrosec,
                value: 0.0,
                sigma: 1.0,
                freq_mhz: 2380.0,
                tx_code: "251".into(),
                rx_code: "251".into(),
                active: true,
            };
            let pred =
                predict_radar_observation(&truth, epoch, &tmpl, &true_prop, &ephem, &catalog)
                    .unwrap();
            let mut ro = tmpl;
            ro.value = pred.delay_us + gauss(&mut rng) * ro.sigma;
            radar_obs.push(ro);
        }
        // Inject a 50-sigma radar delay outlier (paired epoch prevents leverage absorption).
        radar_obs[4].value += 50.0;

        let mut g = truth.to_vec6();
        g.0[0] += 2e-4;
        g.0[1] -= 2e-4;
        let guess = CartesianElements::from_vec6(g, truth.frame);

        let cfg = ExtendedLsqConfig {
            lsq: LeastSquaresConfig {
                outlier_rejection: true,
                outlier_sigma: 4.0,
                ..LeastSquaresConfig::default()
            },
            fit_a1: true,
            fit_a2: true,
            fit_a3: false,
            initial_non_grav: [0.0; 3],
            non_grav_model: NonGravModel::YarkovskyInverseR2,
            // Tikhonov prior stabilizes A1, A2 over this short 110-day arc.
            prior_non_grav_sigma: Some([1e-10, 1e-12, 1e-12]),
            ias15_epsilon: 1e-9,
        };

        let res = differential_correction_extended(
            &guess,
            epoch,
            &opt_set,
            &opt_observers,
            &radar_obs,
            &ephem,
            &catalog,
            &base_force,
            &cfg,
        )
        .unwrap();

        assert!(res.converged);
        assert!(!res.optical_active_mask[5], "optical outlier not rejected");
        assert!(!res.radar_active_mask[4], "radar outlier not rejected");
        assert_eq!(res.optical_active_mask.iter().filter(|&&b| !b).count(), 1);
        assert_eq!(res.radar_active_mask.iter().filter(|&&b| !b).count(), 1);
        assert_eq!(res.covariance.len(), 8);
    }

    #[test]
    fn select_outlier_batch_rules() {
        use OutlierStrategy::{AdaptiveBatch, SinglePoint};
        let sigma = 4.0;

        // 200 active optical observations -> 5 % cap = 10 per pass.
        let mut opt = vec![1.0; 200];
        let act = vec![true; 200];
        for (k, s) in [
            (3, 40.0),
            (17, 35.0),
            (50, 31.0),
            (90, 29.0),
            (120, 12.0),
            (150, 5.0),
        ] {
            opt[k] = s;
        }
        // Batch: everything above max(4, 0.75 * 40 = 30), worst first.
        let (o, r) =
            select_outlier_batch(&opt, &act, &[], &[], sigma, 7, usize::MAX, AdaptiveBatch);
        assert_eq!(o, vec![3, 17, 50]);
        assert!(r.is_empty());
        // Single-point: only the worst.
        let (o, _) = select_outlier_batch(&opt, &act, &[], &[], sigma, 7, usize::MAX, SinglePoint);
        assert_eq!(o, vec![3]);
        // Global rejection budget caps the batch.
        let (o, _) = select_outlier_batch(&opt, &act, &[], &[], sigma, 7, 2, AdaptiveBatch);
        assert_eq!(o, vec![3, 17]);
        // Nothing above outlier_sigma -> nothing rejected.
        let (o, r) = select_outlier_batch(
            &[3.9; 20],
            &[true; 20],
            &[2.0],
            &[true],
            sigma,
            7,
            9,
            AdaptiveBatch,
        );
        assert!(o.is_empty() && r.is_empty());

        // 5 % cap: 40 similar outliers among 200 -> 10 per pass.
        let mut many = vec![1.0; 200];
        for (k, v) in many.iter_mut().enumerate().take(40) {
            *v = 20.0 + k as f64 * 0.01;
        }
        let (o, _) =
            select_outlier_batch(&many, &act, &[], &[], sigma, 7, usize::MAX, AdaptiveBatch);
        assert_eq!(o.len(), 10);
        assert_eq!(o[0], 39);

        // Small arc (cap floor(0.05 * 10) = 0) still rejects the single worst.
        let mut small = vec![1.0; 10];
        small[4] = 9.0;
        small[6] = 8.5;
        let (o, _) = select_outlier_batch(
            &small,
            &[true; 10],
            &[],
            &[],
            sigma,
            7,
            usize::MAX,
            AdaptiveBatch,
        );
        assert_eq!(o, vec![4]);

        // Mixed optical/radar ranking on normalized residuals; inactive and NaN ignored.
        let opt_s = [50.0, 6.0, f64::NAN, 45.0];
        let opt_a = [false, true, true, true];
        let rad_s = [48.0, 20.0, 40.0];
        let rad_a = [true, true, true];
        let (o, r) = select_outlier_batch(
            &opt_s,
            &opt_a,
            &rad_s,
            &rad_a,
            sigma,
            2,
            usize::MAX,
            AdaptiveBatch,
        );
        // n_active = 6 -> cap 1 -> only the worst (radar 0, score 48).
        assert!(o.is_empty());
        assert_eq!(r, vec![0]);

        // DOF guard: 4 optical + 1 radar = 9 scalars, dim 8 -> no optical may go (9 - 2 < 8),
        // but the lower-scoring radar may (9 - 1 >= 8).
        let (o, r) = select_outlier_batch(
            &[30.0; 4],
            &[true; 4],
            &[10.0],
            &[true],
            sigma,
            8,
            usize::MAX,
            AdaptiveBatch,
        );
        assert!(o.is_empty());
        assert_eq!(r, vec![0]);
        let (o, r) = select_outlier_batch(
            &[30.0; 4],
            &[true; 4],
            &[],
            &[],
            sigma,
            7,
            usize::MAX,
            SinglePoint,
        );
        assert!(o.is_empty() && r.is_empty());
    }

    #[test]
    fn adaptive_batch_rejection_matches_single_point_with_far_fewer_passes() {
        let ephem = AnalyticalEphemeris::new();
        let catalog = ObservatoryCatalog::builtin();
        let epoch = Epoch::from_mjd(59_000.0, TimeScale::Tt);
        let kep = KeplerianElements {
            a: 1.12,
            e: 0.2,
            i: 6.0 * DEG_TO_RAD,
            omega_node: 2.0,
            arg_peri: 0.3,
            mean_anom: 1.4,
        };
        let truth = Orbit::new("BATCH", epoch, OrbitalElements::Keplerian(kep))
            .to_cartesian(Frame::Ecliptic)
            .unwrap();
        let force = ForceConfig {
            perturbers: vec![Body::Earth, Body::Jupiter],
            relativity: true,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
            non_grav_model: NonGravModel::YarkovskyInverseR2,
        };
        let true_force = NBodyForceModel::new(&ephem, force.clone(), Frame::Ecliptic);
        let true_prop = GaussRadau15::new(&true_force);

        // 160 optical observations over ~1.3 yr; 12 radar delays in same-night triplets so a
        // corrupted delay is outvoted by its two neighbours instead of absorbed by the fit.
        let opt_days: Vec<f64> = (0..160).map(|k| k as f64 * 3.0).collect();
        let (mut opt_set, opt_observers) = make_optical_obs(
            &truth, epoch, &opt_days, 0.3, 7, &ephem, &catalog, &true_prop,
        );
        let opt_bad = [7usize, 23, 41, 58, 77, 96, 112, 133, 151];
        for (n, &k) in opt_bad.iter().enumerate() {
            let off = (9.0 + 0.7 * n as f64) * ARCSEC_TO_RAD;
            if n % 2 == 0 {
                opt_set.observations[k].ra_rad += off;
            } else {
                opt_set.observations[k].dec_rad -= off;
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        let mut radar_obs = Vec::new();
        for &d in &[
            10.0, 10.5, 11.0, 120.0, 120.5, 121.0, 300.0, 300.5, 301.0, 400.0, 400.5, 401.0,
        ] {
            let tmpl = RadarObservation {
                designation: "BATCH".into(),
                epoch: epoch.add_days(d),
                kind: RadarMeasurementKind::DelayMicrosec,
                value: 0.0,
                sigma: 1.0,
                freq_mhz: 2380.0,
                tx_code: "251".into(),
                rx_code: "251".into(),
                active: true,
            };
            let pred =
                predict_radar_observation(&truth, epoch, &tmpl, &true_prop, &ephem, &catalog)
                    .unwrap();
            let mut ro = tmpl;
            ro.value = pred.delay_us + gauss(&mut rng) * ro.sigma;
            radar_obs.push(ro);
        }
        let rad_bad = [4usize, 9];
        radar_obs[4].value += 40.0;
        radar_obs[9].value -= 45.0;

        let mut g = truth.to_vec6();
        g.0[0] += 1e-4;
        g.0[4] -= 1e-6;
        let guess = CartesianElements::from_vec6(g, truth.frame);
        let cfg = ExtendedLsqConfig {
            lsq: LeastSquaresConfig {
                max_iterations: 400,
                outlier_rejection: true,
                outlier_sigma: 4.0,
                ..LeastSquaresConfig::default()
            },
            ..ExtendedLsqConfig::default()
        };

        let run = |strategy| {
            differential_correction_extended_impl(
                &guess,
                epoch,
                &opt_set,
                &opt_observers,
                &radar_obs,
                &ephem,
                &catalog,
                None,
                &force,
                &[],
                &cfg,
                strategy,
            )
            .unwrap()
        };
        let single = run(OutlierStrategy::SinglePoint);
        let batch = run(OutlierStrategy::AdaptiveBatch);

        for (name, res) in [("single-point", &single), ("batch", &batch)] {
            assert!(res.converged, "{name}: not converged");
            let opt_rej: Vec<usize> = (0..opt_days.len())
                .filter(|&i| !res.optical_active_mask[i])
                .collect();
            let rad_rej: Vec<usize> = (0..radar_obs.len())
                .filter(|&i| !res.radar_active_mask[i])
                .collect();
            assert_eq!(
                opt_rej,
                opt_bad.to_vec(),
                "{name}: optical outliers misidentified"
            );
            assert_eq!(
                rad_rej,
                rad_bad.to_vec(),
                "{name}: radar outliers misidentified"
            );
        }
        assert_eq!(single.optical_active_mask, batch.optical_active_mask);
        assert_eq!(single.radar_active_mask, batch.radar_active_mask);
        let dpos = (single.state.pos - batch.state.pos).norm();
        assert!(dpos < 1e-10, "final states differ by {dpos:e} AU");

        // 11 outliers: single-point needs >= 12 passes, the batch only a handful.
        assert!(
            single.outer_passes >= 12,
            "single passes {}",
            single.outer_passes
        );
        assert!(
            batch.outer_passes * 2 <= single.outer_passes && batch.outer_passes <= 5,
            "batch passes {} vs single {}",
            batch.outer_passes,
            single.outer_passes
        );
        eprintln!(
            "outer passes: single-point {} (iters {}), adaptive batch {} (iters {})",
            single.outer_passes, single.iterations, batch.outer_passes, batch.iterations
        );
    }
    /// Fixed heliocentric point mass standing in for an `sb441-n16` asteroid perturber.
    struct FixedPerturber {
        gm: f64,
        pos: Vec3,
    }

    impl MassivePerturber for FixedPerturber {
        fn gm(&self) -> f64 {
            self.gm
        }
        fn heliocentric_position(&self, _epoch: Epoch, _frame: Frame) -> Result<Vec3> {
            Ok(self.pos)
        }
    }

    #[test]
    fn massive_asteroid_perturber_enters_extended_fit_dynamics() {
        let ephem = AnalyticalEphemeris::new();
        let catalog = ObservatoryCatalog::builtin();
        let epoch = Epoch::from_mjd(59_000.0, TimeScale::Tt);
        let kep = KeplerianElements {
            a: 2.6,
            e: 0.12,
            i: 9.0 * DEG_TO_RAD,
            omega_node: 1.2,
            arg_peri: 0.7,
            mean_anom: 0.3,
        };
        let truth = Orbit::new("MB", epoch, OrbitalElements::Keplerian(kep))
            .to_cartesian(Frame::Ecliptic)
            .unwrap();
        // Massive body 0.02 AU from the target at the reference epoch. GM = 2e-11 AU^3/d^2
        // (~140x Ceres, deliberately exaggerated) gives a flyby kick
        // dv ~ 2 GM / (b v) ~ 2e-7 AU/d, i.e. several arcsec over the +-200 d arc.
        let pert = FixedPerturber {
            gm: 2e-11,
            pos: truth.pos + Vec3::new(0.02, 0.0, 0.0),
        };
        let asteroids: Vec<&dyn MassivePerturber> = vec![&pert];

        let base_force = ForceConfig {
            perturbers: vec![Body::Jupiter, Body::Saturn],
            relativity: true,
            ..ForceConfig::default()
        };
        let true_force = NBodyForceModel::new(&ephem, base_force.clone(), Frame::Ecliptic)
            .with_asteroids(asteroids.clone());
        let true_prop = GaussRadau15::new(&true_force);
        let opt_days: Vec<f64> = (-40..=40).map(|k| k as f64 * 5.0).collect();
        let (opt_set, opt_observers) = make_optical_obs(
            &truth, epoch, &opt_days, 0.01, 4242, &ephem, &catalog, &true_prop,
        );

        let mut g = truth.to_vec6();
        g.0[0] += 2e-5;
        g.0[4] -= 2e-7;
        let guess = CartesianElements::from_vec6(g, truth.frame);
        let cfg = ExtendedLsqConfig {
            lsq: LeastSquaresConfig {
                outlier_rejection: false,
                ..LeastSquaresConfig::default()
            },
            ..ExtendedLsqConfig::default()
        };
        let fit = |ast: &[&dyn MassivePerturber]| {
            differential_correction_extended_with_asteroids(
                &guess,
                epoch,
                &opt_set,
                &opt_observers,
                &[],
                &ephem,
                &catalog,
                &base_force,
                ast,
                &cfg,
            )
            .unwrap()
        };
        let with = fit(&asteroids);
        let without = fit(&[]);
        let legacy = differential_correction_extended(
            &guess,
            epoch,
            &opt_set,
            &opt_observers,
            &[],
            &ephem,
            &catalog,
            &base_force,
            &cfg,
        )
        .unwrap();

        // The empty-slice helper is bit-identical to the backward-compatible entry point.
        assert_eq!(legacy.state.pos, without.state.pos);
        assert_eq!(legacy.state.vel, without.state.vel);
        assert_eq!(legacy.chi2_total, without.chi2_total);

        let err_with = (with.state.pos - truth.pos).norm() * AU_KM;
        let err_without = (without.state.pos - truth.pos).norm() * AU_KM;
        eprintln!(
            "asteroid perturber: rms {:.4}\" (with) vs {:.4}\" (without); \
             |dr| {err_with:.2} km vs {err_without:.2} km",
            with.optical_rms_arcsec, without.optical_rms_arcsec
        );
        assert!(with.converged);
        assert!(
            with.optical_rms_arcsec < 0.015,
            "rms {}",
            with.optical_rms_arcsec
        );
        assert!(with.reduced_chi2 > 0.5 && with.reduced_chi2 < 1.6);
        assert!(
            without.optical_rms_arcsec > 10.0 * with.optical_rms_arcsec,
            "omitting the perturber should leave unmodelled signal: {} vs {}",
            without.optical_rms_arcsec,
            with.optical_rms_arcsec
        );
        assert!(
            err_with < 0.05 * err_without,
            "{err_with} km vs {err_without} km"
        );
    }
}
