//! Weighted nonlinear least-squares orbit determination (differential correction)
//! with Levenberg-Marquardt damping, full 2x2 per-observation covariances
//! (correlated RA/Dec errors as in Gaia DR4 and ADES), iterative light-time
//! correction, and iterative outlier rejection/recovery.

use crate::LeastSquaresResult;
use serde::{Deserialize, Serialize};
use statorb_core::constants::{wrap_pi, wrap_two_pi, INV_C_DAY_AU, RAD_TO_ARCSEC};
use statorb_core::{CartesianElements, Epoch, Frame, Mat6, Result, StatOrbError, Vec3, Vec6};
use statorb_dynamics::Propagator;
use statorb_ephem::ObserverState;
use statorb_io::{Observation, ObservationSet};

/// Configuration of [`differential_correction`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeastSquaresConfig {
    pub max_iterations: usize,
    /// Relative chi^2 change below which the fit has converged.
    pub tol_chi2: f64,
    /// Relative step size below which the fit has converged.
    pub tol_step: f64,
    /// Initial Levenberg-Marquardt damping factor.
    pub lambda_init: f64,
    pub outlier_rejection: bool,
    /// Rejection threshold: an observation is rejected when sqrt(chi2_i) exceeds this.
    pub outlier_sigma: f64,
    /// Maximum fraction of observations that may be rejected.
    pub max_outlier_fraction: f64,
    pub light_time_correction: bool,
}

impl Default for LeastSquaresConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            tol_chi2: 1e-10,
            tol_step: 1e-12,
            lambda_init: 1e-3,
            outlier_rejection: true,
            outlier_sigma: 4.0,
            max_outlier_fraction: 0.2,
            light_time_correction: true,
        }
    }
}

/// Topocentric equatorial direction -> (RA in [0, 2pi), Dec).
#[inline]
pub fn radec_from_vector(rho: Vec3) -> (f64, f64) {
    let ra = wrap_two_pi(rho.y().atan2(rho.x()));
    let dec = (rho.z() / rho.norm()).clamp(-1.0, 1.0).asin();
    (ra, dec)
}

/// Unit vector of an equatorial (RA, Dec) direction.
#[inline]
pub fn unit_vector_from_radec(ra: f64, dec: f64) -> Vec3 {
    let (sa, ca) = ra.sin_cos();
    let (sd, cd) = dec.sin_cos();
    Vec3::new(cd * ca, cd * sa, sd)
}

/// Partials of (RA cos Dec, Dec) with respect to the topocentric equatorial vector.
#[inline]
pub fn sky_partials(rho: Vec3) -> [[f64; 3]; 2] {
    let (x, y, z) = (rho.x(), rho.y(), rho.z());
    let d2 = x * x + y * y;
    let d = d2.sqrt();
    let r2 = d2 + z * z;
    // d(alpha)/d rho * cos(delta), cos(delta) = d / r
    let ca = 1.0 / (d * r2.sqrt());
    [
        [-y * ca, x * ca, 0.0],
        [-x * z / (r2 * d), -y * z / (r2 * d), d / r2],
    ]
}

fn observer_equatorial(observer: &ObserverState) -> (Vec3, Vec3) {
    (
        Frame::rotate_vec3(observer.pos_helio, observer.frame, Frame::Equatorial),
        Frame::rotate_vec3(observer.vel_helio, observer.frame, Frame::Equatorial),
    )
}

fn frame_rot(frame: Frame) -> statorb_core::Mat3 {
    match frame {
        Frame::Equatorial => statorb_core::Mat3::IDENTITY,
        Frame::Ecliptic => Frame::ecliptic_to_equatorial_mat(),
    }
}

/// Converge the light-time iteration (including first-order SSB solar-reflex motion);
/// returns (state at emission, emission epoch).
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

/// Predicted astrometric `(RA, Dec, delta_au)` of `state` (given at `epoch`) seen by
/// `observer` at `obs_epoch`, optionally light-time corrected (including barycentric
/// solar-reflex motion `-lt * sun_bary_vel`).
pub fn predict_sky_with_range(
    state: &CartesianElements,
    epoch: Epoch,
    obs_epoch: Epoch,
    observer: &ObserverState,
    prop: &dyn Propagator,
    light_time: bool,
) -> Result<(f64, f64, f64)> {
    let (opos, _) = observer_equatorial(observer);
    let sun_vel_eq = Frame::rotate_vec3(observer.sun_bary_vel, observer.frame, Frame::Equatorial);
    let (st, t_emit) =
        light_time_state(state, epoch, obs_epoch, opos, sun_vel_eq, prop, light_time)?;
    let lt = if light_time {
        obs_epoch.sub_days(t_emit)
    } else {
        0.0
    };
    let rho_vec = Frame::rotate_vec3(st.pos, st.frame, Frame::Equatorial) - sun_vel_eq * lt - opos;
    let rho = rho_vec.norm();
    if !rho.is_finite() || rho <= 1e-12 {
        return Err(StatOrbError::Singular(
            "degenerate zero topocentric distance in ephemeris prediction".into(),
        ));
    }
    let (ra, dec) = radec_from_vector(rho_vec);
    Ok((ra, dec, rho))
}

/// Predicted astrometric (RA, Dec) of `state` (given at `epoch`) seen by `observer`
/// at `obs_epoch`, optionally light-time corrected.
pub fn predict_sky(
    state: &CartesianElements,
    epoch: Epoch,
    obs_epoch: Epoch,
    observer: &ObserverState,
    prop: &dyn Propagator,
    light_time: bool,
) -> Result<(f64, f64)> {
    let (ra, dec, _) = predict_sky_with_range(state, epoch, obs_epoch, observer, prop, light_time)?;
    Ok((ra, dec))
}

/// Predicted (RA, Dec) and the 2x6 Jacobian
/// H = d(RA cos Dec, Dec)/d x(t_i) * Phi(t_i, t_0) with respect to the state at `epoch`
/// (in the frame of `state`). The light-time dependence of the emission epoch on the
/// state (including barycentric solar-reflex velocity) is included exactly.
pub fn predict_sky_and_jacobian(
    state_eq: &CartesianElements,
    epoch: Epoch,
    obs_epoch: Epoch,
    observer: &ObserverState,
    prop: &dyn Propagator,
    light_time: bool,
) -> Result<(f64, f64, [[f64; 6]; 2])> {
    let (opos, _) = observer_equatorial(observer);
    let sun_vel_eq = Frame::rotate_vec3(observer.sun_bary_vel, observer.frame, Frame::Equatorial);
    let (_, t_emit) = light_time_state(
        state_eq, epoch, obs_epoch, opos, sun_vel_eq, prop, light_time,
    )?;
    let (st, phi) = prop.propagate_with_stm(state_eq, epoch, t_emit)?;
    let rot = frame_rot(st.frame);
    let pos_eq = rot.mul_vec(st.pos);
    let vel_eq = rot.mul_vec(st.vel);
    let lt = if light_time {
        obs_epoch.sub_days(t_emit)
    } else {
        0.0
    };
    let rho = pos_eq - sun_vel_eq * lt - opos;
    let (ra, dec) = radec_from_vector(rho);
    // d rho / d x0 (3x6) without light-time feedback: R * Phi_r
    let mut p = [[0.0; 6]; 3];
    for i in 0..3 {
        for j in 0..6 {
            p[i][j] = (0..3).map(|k| rot.0[i][k] * phi.0[k][j]).sum();
        }
    }
    if light_time {
        // rho = r(t - tau) - v_sun * tau - R,  tau = |rho| / c
        // d rho = P - (v + v_sun) d tau,  d tau = (u . d rho)/c
        // => u.d rho = u.P / (1 + u.(v + v_sun)/c)
        let vel_bary = vel_eq + sun_vel_eq;
        let u = rho / rho.norm();
        let denom = 1.0 + u.dot(vel_bary) * INV_C_DAY_AU;
        for j in 0..6 {
            let q = (u.x() * p[0][j] + u.y() * p[1][j] + u.z() * p[2][j]) / denom;
            for i in 0..3 {
                p[i][j] -= vel_bary.0[i] * q * INV_C_DAY_AU;
            }
        }
    }
    let a = sky_partials(rho);
    let mut h = [[0.0; 6]; 2];
    for i in 0..2 {
        for j in 0..6 {
            h[i][j] = (0..3).map(|k| a[i][k] * p[k][j]).sum();
        }
    }
    Ok((ra, dec, h))
}

/// Residual (observed - computed) in (RA cos Dec, Dec), radians.
#[inline]
pub fn sky_residual(obs: &Observation, ra: f64, dec: f64) -> [f64; 2] {
    [wrap_pi(obs.ra_rad - ra) * dec.cos(), obs.dec_rad - dec]
}

/// Inverse of the 2x2 observation covariance (weight matrix).
pub fn observation_weight(obs: &Observation) -> Result<[[f64; 2]; 2]> {
    let sa = obs.sigma_ra_rad;
    let sd = obs.sigma_dec_rad;
    let c = obs.corr_ra_dec;
    if !sa.is_finite()
        || sa <= 0.0
        || !sd.is_finite()
        || sd <= 0.0
        || !c.is_finite()
        || c.abs() >= 1.0
    {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid astrometric uncertainty for observation at MJD {}",
            obs.epoch.mjd_tt()
        )));
    }
    let det = sa * sa * sd * sd * (1.0 - c * c);
    Ok([
        [sd * sd / det, -c * sa * sd / det],
        [-c * sa * sd / det, sa * sa / det],
    ])
}

#[inline]
pub(crate) fn quad2(w: &[[f64; 2]; 2], r: &[f64; 2]) -> f64 {
    r[0] * (w[0][0] * r[0] + w[0][1] * r[1]) + r[1] * (w[1][0] * r[0] + w[1][1] * r[1])
}

/// Per-observation chi^2 contribution of `state`.
pub fn observation_chi2(
    state: &CartesianElements,
    epoch: Epoch,
    obs: &Observation,
    observer: &ObserverState,
    prop: &dyn Propagator,
    light_time: bool,
) -> Result<f64> {
    let (ra, dec) = predict_sky(state, epoch, obs.epoch, observer, prop, light_time)?;
    let w = observation_weight(obs)?;
    Ok(quad2(&w, &sky_residual(obs, ra, dec)))
}

struct Linearization {
    chi2_active: f64,
    chi2_each: Vec<f64>,
    resid: Vec<[f64; 2]>,
    normal: Mat6,
    grad: Vec6,
}

#[allow(clippy::too_many_arguments)]
fn linearize(
    x: &CartesianElements,
    epoch: Epoch,
    obs: &[Observation],
    weights: &[[[f64; 2]; 2]],
    observers: &[ObserverState],
    active: &[bool],
    prop: &dyn Propagator,
    light_time: bool,
    with_jacobian: bool,
) -> Result<Linearization> {
    let mut out = Linearization {
        chi2_active: 0.0,
        chi2_each: Vec::with_capacity(obs.len()),
        resid: Vec::with_capacity(obs.len()),
        normal: Mat6::ZERO,
        grad: Vec6::ZERO,
    };
    for (i, o) in obs.iter().enumerate() {
        let w = &weights[i];
        let (ra, dec, h) = if with_jacobian {
            predict_sky_and_jacobian(x, epoch, o.epoch, &observers[i], prop, light_time)?
        } else {
            let (ra, dec) = predict_sky(x, epoch, o.epoch, &observers[i], prop, light_time)?;
            (ra, dec, [[0.0; 6]; 2])
        };
        let r = sky_residual(o, ra, dec);
        let c2 = quad2(w, &r);
        out.chi2_each.push(c2);
        out.resid.push(r);
        if !active[i] {
            continue;
        }
        out.chi2_active += c2;
        if with_jacobian {
            // W H (2x6)
            let mut wh = [[0.0; 6]; 2];
            for a in 0..2 {
                for j in 0..6 {
                    wh[a][j] = w[a][0] * h[0][j] + w[a][1] * h[1][j];
                }
            }
            for j in 0..6 {
                for k in 0..6 {
                    out.normal.0[j][k] += h[0][j] * wh[0][k] + h[1][j] * wh[1][k];
                }
                out.grad.0[j] += wh[0][j] * r[0] + wh[1][j] * r[1];
            }
        }
    }
    Ok(out)
}

/// Solve (N + lambda diag N) dx = g with Jacobi scaling; Cholesky with LU fallback.
fn solve_damped(n: &Mat6, g: &Vec6, lambda: f64) -> Result<Vec6> {
    let mut d = [0.0; 6];
    for i in 0..6 {
        if !n.0[i][i].is_finite() || n.0[i][i] <= 0.0 {
            return Err(StatOrbError::Singular(
                "normal matrix has a non-positive diagonal".into(),
            ));
        }
        d[i] = n.0[i][i].sqrt();
    }
    let mut a = Mat6::ZERO;
    let mut b = Vec6::ZERO;
    for i in 0..6 {
        for j in 0..6 {
            a.0[i][j] = n.0[i][j] / (d[i] * d[j]);
        }
        a.0[i][i] += lambda;
        b.0[i] = g.0[i] / d[i];
    }
    let y = match a.cholesky() {
        Ok(l) => {
            let mut z = [0.0; 6];
            for i in 0..6 {
                let s: f64 = (0..i).map(|k| l.0[i][k] * z[k]).sum();
                z[i] = (b.0[i] - s) / l.0[i][i];
            }
            let mut y = [0.0; 6];
            for i in (0..6).rev() {
                let s: f64 = ((i + 1)..6).map(|k| l.0[k][i] * y[k]).sum();
                y[i] = (z[i] - s) / l.0[i][i];
            }
            Vec6(y)
        }
        Err(_) => a.solve(b)?,
    };
    let mut dx = Vec6::ZERO;
    for i in 0..6 {
        dx.0[i] = y.0[i] / d[i];
    }
    Ok(dx)
}

/// Covariance C = N^-1 computed with Jacobi scaling.
fn invert_normal(n: &Mat6) -> Result<Mat6> {
    let mut d = [0.0; 6];
    for i in 0..6 {
        if !n.0[i][i].is_finite() || n.0[i][i] <= 0.0 {
            return Err(StatOrbError::Singular(
                "normal matrix has a non-positive diagonal".into(),
            ));
        }
        d[i] = n.0[i][i].sqrt();
    }
    let mut a = Mat6::ZERO;
    for i in 0..6 {
        for j in 0..6 {
            a.0[i][j] = n.0[i][j] / (d[i] * d[j]);
        }
    }
    let inv = a.inverse()?;
    let mut c = Mat6::ZERO;
    for i in 0..6 {
        for j in 0..6 {
            c.0[i][j] = 0.5 * (inv.0[i][j] + inv.0[j][i]) / (d[i] * d[j]);
        }
    }
    Ok(c)
}

/// Levenberg-Marquardt iterations on a fixed active set. Returns (state, chi2, iterations, converged).
#[allow(clippy::too_many_arguments)]
fn lm_fit(
    mut x: CartesianElements,
    epoch: Epoch,
    obs: &[Observation],
    weights: &[[[f64; 2]; 2]],
    observers: &[ObserverState],
    active: &[bool],
    prop: &dyn Propagator,
    config: &LeastSquaresConfig,
    iter_budget: usize,
) -> Result<(CartesianElements, f64, usize, bool)> {
    let lt = config.light_time_correction;
    let mut lambda = config.lambda_init;
    let mut lin = linearize(&x, epoch, obs, weights, observers, active, prop, lt, true)?;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < iter_budget {
        iterations += 1;
        let mut accepted = false;
        for _ in 0..20 {
            let dx = match solve_damped(&lin.normal, &lin.grad, lambda) {
                Ok(dx) => dx,
                Err(_) => {
                    lambda *= 10.0;
                    continue;
                }
            };
            let trial = CartesianElements::from_vec6(
                Vec6(std::array::from_fn(|i| x.to_vec6().0[i] + dx.0[i])),
                x.frame,
            );
            let trial_chi2 = linearize(
                &trial, epoch, obs, weights, observers, active, prop, lt, false,
            )
            .map(|l| l.chi2_active)
            .unwrap_or(f64::INFINITY);
            if trial_chi2.is_finite() && trial_chi2 <= lin.chi2_active {
                let dchi2 = lin.chi2_active - trial_chi2;
                let step_rel = dx.norm() / x.to_vec6().norm().max(1e-300);
                x = trial;
                lambda = (lambda / 10.0).max(1e-12);
                lin = linearize(&x, epoch, obs, weights, observers, active, prop, lt, true)?;
                accepted = true;
                if dchi2 <= config.tol_chi2 * lin.chi2_active.max(1.0)
                    || step_rel <= config.tol_step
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
            // no downhill step possible: at a minimum to numerical precision
            converged = lin.grad.norm().is_finite();
            break;
        }
        if converged {
            break;
        }
    }
    Ok((x, lin.chi2_active, iterations, converged))
}

/// Weighted nonlinear least-squares differential correction.
///
/// `observers[i]` is the heliocentric observer state of `obs_set.observations[i]`.
/// The fitted state is returned in the frame of `initial_state` at `epoch`.
/// Observations flagged `active == false` on input start out rejected but may be
/// recovered by the outlier logic when `outlier_rejection` is enabled.
pub fn differential_correction(
    initial_state: &CartesianElements,
    epoch: Epoch,
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    prop: &dyn Propagator,
    config: &LeastSquaresConfig,
) -> Result<LeastSquaresResult> {
    let obs = &obs_set.observations;
    if observers.len() != obs.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "differential_correction: {} observations but {} observer states",
            obs.len(),
            observers.len()
        )));
    }
    let weights: Vec<[[f64; 2]; 2]> = obs.iter().map(observation_weight).collect::<Result<_>>()?;
    let mut active: Vec<bool> = obs.iter().map(|o| o.active).collect();
    let n_active = |a: &[bool]| a.iter().filter(|&&b| b).count();
    if n_active(&active) < 3 {
        return Err(StatOrbError::InsufficientData(
            "least squares needs at least 3 active observations".into(),
        ));
    }
    let max_rejected = ((config.max_outlier_fraction * obs.len() as f64).floor() as usize)
        .min(obs.len().saturating_sub(3));
    let recover_sigma = 0.75 * config.outlier_sigma;

    let mut x = *initial_state;
    let mut total_iter = 0;
    let mut converged;
    let max_passes = if config.outlier_rejection {
        obs.len() + 1
    } else {
        1
    };
    let mut pass = 0;
    loop {
        pass += 1;
        let budget = config.max_iterations.saturating_sub(total_iter).max(1);
        let (xn, _chi2, it, conv) = lm_fit(
            x, epoch, obs, &weights, observers, &active, prop, config, budget,
        )?;
        x = xn;
        total_iter += it;
        converged = conv;
        if !config.outlier_rejection || pass >= max_passes {
            break;
        }
        let lin = linearize(
            &x,
            epoch,
            obs,
            &weights,
            observers,
            &active,
            prop,
            config.light_time_correction,
            false,
        )?;
        let mut changed = false;
        // recover rejected observations that now fit well
        for i in 0..obs.len() {
            if !active[i] && lin.chi2_each[i].sqrt() < recover_sigma {
                active[i] = true;
                changed = true;
            }
        }
        // reject the single worst active observation above the threshold
        let rejected = obs.len() - n_active(&active);
        if !changed && rejected < max_rejected {
            let worst = (0..obs.len())
                .filter(|&i| active[i])
                .max_by(|&a, &b| lin.chi2_each[a].total_cmp(&lin.chi2_each[b]));
            if let Some(w) = worst {
                if lin.chi2_each[w].sqrt() > config.outlier_sigma {
                    active[w] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let lin = linearize(
        &x,
        epoch,
        obs,
        &weights,
        observers,
        &active,
        prop,
        config.light_time_correction,
        true,
    )?;
    let covariance = invert_normal(&lin.normal)?;
    let na = n_active(&active);
    let dof = (2 * na).saturating_sub(6).max(1);
    let mut sumsq = 0.0;
    for i in 0..obs.len() {
        if active[i] {
            sumsq += lin.resid[i][0].powi(2) + lin.resid[i][1].powi(2);
        }
    }
    Ok(LeastSquaresResult {
        state: x,
        epoch,
        covariance,
        chi2: lin.chi2_active,
        reduced_chi2: lin.chi2_active / dof as f64,
        rms_arcsec: (sumsq / (2 * na) as f64).sqrt() * RAD_TO_ARCSEC,
        residuals_ra_arcsec: lin.resid.iter().map(|r| r[0] * RAD_TO_ARCSEC).collect(),
        residuals_dec_arcsec: lin.resid.iter().map(|r| r[1] * RAD_TO_ARCSEC).collect(),
        active_mask: active,
        iterations: total_iter,
        converged,
    })
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::twopoint::test_support::earth_observer;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use statorb_core::constants::ARCSEC_TO_RAD;

    pub fn gauss(rng: &mut ChaCha8Rng) -> f64 {
        let u1: f64 = rng.random::<f64>().max(1e-300);
        let u2: f64 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Synthetic astrometry of `truth` (at `epoch`) at the given day offsets.
    pub fn synth_obs(
        truth: &CartesianElements,
        epoch: Epoch,
        days: &[f64],
        sigma_arcsec: f64,
        seed: u64,
        prop: &dyn Propagator,
    ) -> (ObservationSet, Vec<ObserverState>) {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let sig = sigma_arcsec * ARCSEC_TO_RAD;
        let mut obs = Vec::new();
        let mut observers = Vec::new();
        for &d in days {
            let t = epoch.add_days(d);
            let o = earth_observer(t);
            let (ra, dec) = predict_sky(truth, epoch, t, &o, prop, true).unwrap();
            let dra = gauss(&mut rng) * sig / dec.cos();
            let ddec = gauss(&mut rng) * sig;
            obs.push(Observation {
                designation: "TEST".into(),
                epoch: t,
                ra_rad: wrap_two_pi(ra + dra),
                dec_rad: dec + ddec,
                sigma_ra_rad: sig,
                sigma_dec_rad: sig,
                corr_ra_dec: 0.0,
                mag: None,
                mag_band: None,
                mag_sigma: None,
                obs_code: "500".into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            });
            observers.push(o);
        }
        (ObservationSet::new("TEST", obs), observers)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::synth_obs;
    use super::*;
    use crate::twopoint::test_support::{earth_observer, kep_to_state};
    use crate::twopoint::TwoBodyPropagator;
    use statorb_core::constants::{ARCSEC_TO_RAD, DEG_TO_RAD, GM_SUN};

    fn truth() -> (CartesianElements, Epoch) {
        let (r, v) = kep_to_state(2.6, 0.12, 9.0 * DEG_TO_RAD, 1.2, 0.8, 1.9, GM_SUN);
        (
            CartesianElements::new(r, v, Frame::Ecliptic),
            Epoch::J2000.add_days(10.0),
        )
    }

    #[test]
    fn jacobian_matches_finite_differences() {
        let prop = TwoBodyPropagator::default();
        let (x, ep) = truth();
        let t = ep.add_days(17.0);
        let o = earth_observer(t);
        for lt in [false, true] {
            let (ra0, dec0, h) = predict_sky_and_jacobian(&x, ep, t, &o, &prop, lt).unwrap();
            for j in 0..6 {
                let step = if j < 3 { 1e-6 } else { 1e-8 };
                let mut p = x.to_vec6();
                let mut m = p;
                p.0[j] += step;
                m.0[j] -= step;
                let (rap, decp) = predict_sky(
                    &CartesianElements::from_vec6(p, x.frame),
                    ep,
                    t,
                    &o,
                    &prop,
                    lt,
                )
                .unwrap();
                let (ram, decm) = predict_sky(
                    &CartesianElements::from_vec6(m, x.frame),
                    ep,
                    t,
                    &o,
                    &prop,
                    lt,
                )
                .unwrap();
                let fd_ra = wrap_pi(rap - ram) * dec0.cos() / (2.0 * step);
                let fd_dec = (decp - decm) / (2.0 * step);
                let scale = h[0][j].abs().max(h[1][j].abs()).max(1e-3);
                assert!(
                    (fd_ra - h[0][j]).abs() < 1e-5 * scale,
                    "lt={lt} j={j}: {fd_ra} vs {}",
                    h[0][j]
                );
                assert!(
                    (fd_dec - h[1][j]).abs() < 1e-5 * scale,
                    "lt={lt} j={j}: {fd_dec} vs {}",
                    h[1][j]
                );
            }
            let _ = ra0;
        }
    }

    #[test]
    fn differential_correction_with_outlier() {
        let prop = TwoBodyPropagator::default();
        let (x, ep) = truth();
        let days: Vec<f64> = (0..10).map(|i| i as f64 * 30.0 / 9.0).collect();
        let (mut set, observers) = synth_obs(&x, ep, &days, 0.5, 2, &prop);
        // inject a 20" outlier in Dec
        set.observations[6].dec_rad += 20.0 * ARCSEC_TO_RAD;
        let mut guess = x.to_vec6();
        for (i, g) in guess.0.iter_mut().enumerate() {
            *g *= if i % 2 == 0 { 1.05 } else { 0.95 };
        }
        let guess = CartesianElements::from_vec6(guess, x.frame);
        let res = differential_correction(
            &guess,
            ep,
            &set,
            &observers,
            &prop,
            &LeastSquaresConfig::default(),
        )
        .unwrap();
        assert!(
            res.converged,
            "not converged after {} iterations",
            res.iterations
        );
        assert!(
            !res.active_mask[6],
            "outlier not rejected: {:?}",
            res.active_mask
        );
        assert_eq!(
            res.active_mask.iter().filter(|&&a| !a).count(),
            1,
            "{:?}",
            res.active_mask
        );
        assert!(
            res.reduced_chi2 > 0.25 && res.reduced_chi2 < 2.5,
            "reduced chi2 {}",
            res.reduced_chi2
        );
        assert!(res.rms_arcsec < 1.0);
        let d = res.state.to_vec6();
        let t = x.to_vec6();
        for i in 0..6 {
            let sig = res.covariance.0[i][i].sqrt();
            assert!(
                (d.0[i] - t.0[i]).abs() < 3.0 * sig,
                "component {i}: |{:e}| > 3 sigma {:e}",
                d.0[i] - t.0[i],
                sig
            );
        }
        // Mahalanobis distance of the truth (6 dof, 3-sigma equivalent ~ 22.5)
        let diff = Vec6(std::array::from_fn(|i| d.0[i] - t.0[i]));
        let m2 = diff.dot(res.covariance.inverse().unwrap().mul_vec(diff));
        assert!(m2 < 22.5, "Mahalanobis^2 {m2}");
    }

    #[test]
    fn correlated_weights_are_inverse_covariance() {
        let mut o = synth_obs(
            &truth().0,
            truth().1,
            &[0.0],
            0.3,
            1,
            &TwoBodyPropagator::default(),
        )
        .0
        .observations[0]
            .clone();
        o.sigma_ra_rad = 2e-6;
        o.sigma_dec_rad = 1e-6;
        o.corr_ra_dec = 0.6;
        let w = observation_weight(&o).unwrap();
        let c = [[4e-12, 0.6 * 2e-12], [0.6 * 2e-12, 1e-12]];
        for (i, wi) in w.iter().enumerate() {
            for j in 0..2 {
                let s: f64 = wi.iter().zip(&c).map(|(wik, ck)| wik * ck[j]).sum();
                assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn solar_reflex_light_time_shifts_sky_position_and_jacobian() {
        let prop = TwoBodyPropagator::default();
        let (x, ep) = truth();
        let t = ep.add_days(12.0);

        let obs0 = earth_observer(t);
        let (ra0, dec0, rho0) = predict_sky_with_range(&x, ep, t, &obs0, &prop, true).unwrap();

        // Realistic Sun barycentric velocity (~13 m/s ~ 7.5e-6 AU/day) in the observer's frame.
        let mut obs_reflex = obs0;
        obs_reflex.sun_bary_vel = Vec3::new(-5.0e-6, 6.0e-6, 2.5e-6);
        let (ra1, dec1, rho1) =
            predict_sky_with_range(&x, ep, t, &obs_reflex, &prop, true).unwrap();

        // Exact expected shift: rho_1 = r(t - lt) - lt * sun_vel_eq - obs_pos
        // Compare against direct evaluation at the converged emission epoch.
        let lt1 = rho1 * INV_C_DAY_AU;
        let sun_vel_eq =
            Frame::rotate_vec3(obs_reflex.sun_bary_vel, obs_reflex.frame, Frame::Equatorial);
        let obs_pos_eq =
            Frame::rotate_vec3(obs_reflex.pos_helio, obs_reflex.frame, Frame::Equatorial);
        let st_emit = prop.propagate_state(&x, ep, t.add_days(-lt1)).unwrap();
        let pos_emit_eq = Frame::rotate_vec3(st_emit.pos, st_emit.frame, Frame::Equatorial);
        let expected_rho = pos_emit_eq - sun_vel_eq * lt1 - obs_pos_eq;
        let (exp_ra, exp_dec) = radec_from_vector(expected_rho);
        assert!(wrap_pi(ra1 - exp_ra).abs() < 1e-14);
        assert!((dec1 - exp_dec).abs() < 1e-14);
        assert!((rho1 - expected_rho.norm()).abs() < 1e-14);

        // First-order angular shift from (-lt * sun_vel_eq) must be non-zero (~few mas) and match sky_partials.
        let u0 = unit_vector_from_radec(ra0, dec0) * rho0;
        let a_part = sky_partials(u0);
        let shift_vec = sun_vel_eq * (-rho0 * INV_C_DAY_AU);
        let approx_dra_cos = a_part[0][0] * shift_vec.x()
            + a_part[0][1] * shift_vec.y()
            + a_part[0][2] * shift_vec.z();
        let approx_ddec = a_part[1][0] * shift_vec.x()
            + a_part[1][1] * shift_vec.y()
            + a_part[1][2] * shift_vec.z();
        let actual_dra_cos = wrap_pi(ra1 - ra0) * dec0.cos();
        let actual_ddec = dec1 - dec0;
        assert!(actual_dra_cos.hypot(actual_ddec) > 1e-10);
        assert!((actual_dra_cos - approx_dra_cos).abs() < 1e-3 * approx_dra_cos.abs().max(1e-12));
        assert!((actual_ddec - approx_ddec).abs() < 1e-3 * approx_ddec.abs().max(1e-12));

        // When light_time=false, sun_bary_vel must have zero effect.
        let (ra_nolt0, dec_nolt0, _) =
            predict_sky_with_range(&x, ep, t, &obs0, &prop, false).unwrap();
        let (ra_nolt1, dec_nolt1, _) =
            predict_sky_with_range(&x, ep, t, &obs_reflex, &prop, false).unwrap();
        assert_eq!(ra_nolt0, ra_nolt1);
        assert_eq!(dec_nolt0, dec_nolt1);

        // Verify analytical Jacobian still matches finite differences with large solar reflex velocity.
        let mut obs_big = obs0;
        obs_big.sun_bary_vel = Vec3::new(-0.005, 0.004, -0.002);
        let (_, dec_b, h) = predict_sky_and_jacobian(&x, ep, t, &obs_big, &prop, true).unwrap();
        for j in 0..6 {
            let step = if j < 3 { 1e-6 } else { 1e-8 };
            let mut p = x.to_vec6();
            let mut m = p;
            p.0[j] += step;
            m.0[j] -= step;
            let (rap, decp) = predict_sky(
                &CartesianElements::from_vec6(p, x.frame),
                ep,
                t,
                &obs_big,
                &prop,
                true,
            )
            .unwrap();
            let (ram, decm) = predict_sky(
                &CartesianElements::from_vec6(m, x.frame),
                ep,
                t,
                &obs_big,
                &prop,
                true,
            )
            .unwrap();
            let fd_ra = wrap_pi(rap - ram) * dec_b.cos() / (2.0 * step);
            let fd_dec = (decp - decm) / (2.0 * step);
            let scale = h[0][j].abs().max(h[1][j].abs()).max(1e-3);
            assert!((fd_ra - h[0][j]).abs() < 1e-5 * scale);
            assert!((fd_dec - h[1][j]).abs() < 1e-5 * scale);
        }
    }
}
