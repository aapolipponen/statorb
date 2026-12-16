//! Topocentric ephemeris generation: light-time iteration, stellar aberration, solar
//! gravitational light deflection, sky-plane rates, H-G photometry and sky-plane covariance.
//!
//! Conventions:
//!
//! * Target and observer states are *heliocentric* (AU, AU/day) in the observer's J2000
//!   frame (`ObserverState::frame`); RA/Dec are always ICRF/J2000 equatorial.
//! * `dra_dt_rad_day` is the on-sky rate `d(alpha)/dt * cos(delta)` and `ddec_dt_rad_day` is
//!   `d(delta)/dt` (rad/day), both of the astrometric (light-time-corrected geometric)
//!   direction, including the derivative of the light-time itself.
//! * Light-time is solved with heliocentric positions (the barycentric correction of the
//!   Sun's motion, ~13 m/s, changes it by < 0.1 ms for typical geometries).

use crate::{EphemerisCovariance, EphemerisPoint, ObserverState, PlanetaryEphemeris};
use rayon::prelude::*;
use statorb_core::constants::{C_AU_DAY, GM_SUN};
use statorb_core::{Epoch, Frame, Mat6, Result, StatOrbError, Vec3, Vec6};

/// Schwarzschild radius of the Sun `2 GM / c^2` in AU.
pub const SUN_SCHWARZSCHILD_AU: f64 = 2.0 * GM_SUN / (C_AU_DAY * C_AU_DAY);

/// Light-time convergence tolerance (days).
pub const LIGHT_TIME_TOL_DAYS: f64 = 1e-12;
/// Maximum number of light-time iterations.
pub const LIGHT_TIME_MAX_ITER: usize = 10;

#[inline]
fn to_eq(v: Vec3, frame: Frame) -> Vec3 {
    Frame::rotate_vec3(v, frame, Frame::Equatorial)
}

/// Right ascension in [0, 2 pi) and declination of a direction.
fn ra_dec(u: Vec3) -> (f64, f64) {
    let ra = u.y().atan2(u.x()).rem_euclid(std::f64::consts::TAU);
    let dec = u.z().atan2((u.x() * u.x() + u.y() * u.y()).sqrt());
    (ra, dec)
}

/// Angle between two vectors (robust for small angles).
fn angle_between(a: Vec3, b: Vec3) -> f64 {
    a.cross(b).norm().atan2(a.dot(b))
}

/// Bowell et al. (1989) IAU H-G apparent magnitude.
pub fn hg_magnitude(h: f64, g: f64, r_helio_au: f64, delta_au: f64, phase_rad: f64) -> f64 {
    statorb_core::analysis::apparent_magnitude_hg(h, g, r_helio_au, delta_au, phase_rad)
}

/// Shared builder: geometric quantities from (equatorial) heliocentric target state at emission
/// time and observer state; `dir_eq` overrides the reported direction (apparent place).
#[allow(clippy::too_many_arguments)]
fn build_point(
    epoch: Epoch,
    target_pos: Vec3,
    target_vel: Vec3,
    obs_pos: Vec3,
    obs_vel: Vec3,
    dir_eq: Option<Vec3>,
    h: f64,
    g: f64,
    light_time_days: f64,
) -> Result<EphemerisPoint> {
    let rel = target_pos - obs_pos;
    let delta = rel.norm();
    if delta.is_nan() || delta <= 0.0 || !delta.is_finite() {
        return Err(StatOrbError::Singular(
            "observer and target coincide".into(),
        ));
    }
    let u = rel / delta;
    // Apparent rate of the light-time-corrected vector s(t) = r(t - tau) - r_obs(t):
    // ds/dt = v_t (c + u.v_obs)/(c + u.v_t) - v_obs.
    let c = C_AU_DAY;
    let k = (c + u.dot(obs_vel)) / (c + u.dot(target_vel));
    let rel_dot = target_vel * k - obs_vel;
    let (ra_geo, dec_geo) = ra_dec(u);
    let (sa, ca) = ra_geo.sin_cos();
    let (sd, cd) = dec_geo.sin_cos();
    let dra_cos = (-sa * rel_dot.x() + ca * rel_dot.y()) / delta;
    let ddec = (-sd * ca * rel_dot.x() - sd * sa * rel_dot.y() + cd * rel_dot.z()) / delta;

    let (ra, dec) = match dir_eq {
        Some(d) => ra_dec(d),
        None => (ra_geo, dec_geo),
    };
    let r_helio = target_pos.norm();
    let phase = angle_between(-target_pos, -rel);
    let elong = angle_between(-obs_pos, rel);
    Ok(EphemerisPoint {
        epoch,
        ra_rad: ra,
        dec_rad: dec,
        dra_dt_rad_day: dra_cos,
        ddec_dt_rad_day: ddec,
        delta_au: delta,
        r_helio_au: r_helio,
        phase_angle_rad: phase,
        solar_elongation_rad: elong,
        v_mag: hg_magnitude(h, g, r_helio, delta, phase),
        light_time_days,
    })
}

/// Ephemeris from a target state already evaluated at the emission time.
///
/// `target_pos_at_t` / `target_vel_at_t` are the heliocentric target position and velocity at
/// `observer.epoch - light_time_days`, in `observer.frame`. No aberration or deflection is
/// applied (astrometric place).
pub fn compute_ephemeris(
    target_pos_at_t: Vec3,
    target_vel_at_t: Vec3,
    observer: &ObserverState,
    abs_mag_h: f64,
    slope_g: f64,
    light_time_days: f64,
) -> Result<EphemerisPoint> {
    let f = observer.frame;
    build_point(
        observer.epoch,
        to_eq(target_pos_at_t, f),
        to_eq(target_vel_at_t, f),
        to_eq(observer.pos_helio, f),
        to_eq(observer.vel_helio, f),
        None,
        abs_mag_h,
        slope_g,
        light_time_days,
    )
}

/// Solar gravitational light deflection (Klioner / IERS Conventions form):
/// `p' = p + (2GM/(c^2 E)) * p x (e x q) / (1 + q . e)`, with `p` the observer->source unit
/// vector, `q` the Sun->source unit vector, `e` the Sun->observer unit vector and `E` the
/// Sun-observer distance. Returns the renormalised direction.
pub fn apply_solar_deflection(p: Vec3, sun_to_target: Vec3, sun_to_observer: Vec3) -> Vec3 {
    let em = sun_to_observer.norm();
    let (Ok(e), Ok(q)) = (sun_to_observer.normalized(), sun_to_target.normalized()) else {
        return p;
    };
    let denom = (1.0 + q.dot(e)).max(1e-9);
    let w = SUN_SCHWARZSCHILD_AU / em / denom;
    let p1 = p + p.cross(e.cross(q)) * w;
    p1.normalized().unwrap_or(p)
}

/// Special-relativistic stellar aberration (exact Lorentz transformation, containing the
/// first- and second-order terms in `v/c`): `p' = (p / gamma + (1 + p.V / (1 + 1/gamma)) V) / (1 + p.V)`,
/// `V = v_obs / c`. Returns the renormalised direction.
pub fn apply_aberration(p: Vec3, obs_vel_au_day: Vec3) -> Vec3 {
    let v = obs_vel_au_day / C_AU_DAY;
    let beta2 = v.norm_sq();
    let inv_gamma = (1.0 - beta2).sqrt();
    let pdv = p.dot(v);
    let w1 = 1.0 + pdv / (1.0 + inv_gamma);
    let p1 = (p * inv_gamma + v * w1) / (1.0 + pdv);
    p1.normalized().unwrap_or(p)
}

/// Ephemeris with iterative light-time solution.
///
/// `state_at_epoch_fn(t)` returns the heliocentric target state (AU, AU/day) at epoch `t` in
/// `observer.frame`. The emission time `t_e = t_obs - |r(t_e) - r_obs(t_obs)| / c` is iterated
/// to `LIGHT_TIME_TOL_DAYS` (at most `LIGHT_TIME_MAX_ITER` iterations). Optionally the solar
/// light deflection and then the stellar aberration due to the observer's heliocentric
/// velocity are applied to the reported RA/Dec (apparent place); rates, distances and angles
/// stay astrometric/geometric.
pub fn compute_ephemeris_iterative<F>(
    epoch: Epoch,
    observer: &ObserverState,
    abs_mag_h: f64,
    slope_g: f64,
    state_at_epoch_fn: F,
    include_aberration: bool,
    include_gr_deflection: bool,
) -> Result<EphemerisPoint>
where
    F: Fn(Epoch) -> Result<Vec6>,
{
    let f = observer.frame;
    let obs_pos = to_eq(observer.pos_helio, f);
    let obs_vel = to_eq(observer.vel_helio, f);
    let mut lt = 0.0;
    let mut state = state_at_epoch_fn(epoch)?;
    let mut converged = false;
    for _ in 0..LIGHT_TIME_MAX_ITER {
        let rho = (to_eq(state.pos(), f) - obs_pos).norm();
        let new_lt = rho / C_AU_DAY;
        let change = (new_lt - lt).abs();
        lt = new_lt;
        state = state_at_epoch_fn(epoch.add_days(-lt))?;
        if change < LIGHT_TIME_TOL_DAYS {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(StatOrbError::ConvergenceFailure(format!(
            "light-time iteration did not converge in {LIGHT_TIME_MAX_ITER} iterations"
        )));
    }
    let target_pos = to_eq(state.pos(), f);
    let target_vel = to_eq(state.vel(), f);
    let rel = target_pos - obs_pos;
    let mut dir = rel.normalized()?;
    if include_gr_deflection {
        dir = apply_solar_deflection(dir, target_pos, obs_pos);
    }
    if include_aberration {
        dir = apply_aberration(dir, obs_vel);
    }
    let apparent = (include_aberration || include_gr_deflection).then_some(dir);
    build_point(
        epoch, target_pos, target_vel, obs_pos, obs_vel, apparent, abs_mag_h, slope_g, lt,
    )
}

/// Ephemeris with iterative light-time solution in barycentric inertial coordinates.
///
/// Accounts for the Sun's motion about the Solar System barycenter between the emission epoch
/// and the observation epoch by shifting each emission-time heliocentric target state by
/// `(sun_emit.pos() - sun_obs.pos(), sun_emit.vel() - sun_obs.vel())` before delegating to
/// [`compute_ephemeris_iterative`].
#[allow(clippy::too_many_arguments)]
pub fn compute_ephemeris_barycentric<F>(
    epoch: Epoch,
    observer: &ObserverState,
    abs_mag_h: f64,
    slope_g: f64,
    ephem: &dyn PlanetaryEphemeris,
    state_at_epoch_fn: F,
    include_aberration: bool,
    include_gr_deflection: bool,
) -> Result<EphemerisPoint>
where
    F: Fn(Epoch) -> Result<Vec6>,
{
    let frame = observer.frame;
    let sun_obs = ephem.sun_state_barycentric(epoch, frame)?;
    compute_ephemeris_iterative(
        epoch,
        observer,
        abs_mag_h,
        slope_g,
        |t_emit| {
            let state = state_at_epoch_fn(t_emit)?;
            let sun_emit = ephem.sun_state_barycentric(t_emit, frame)?;
            Ok(Vec6::from_pos_vel(
                state.pos() + (sun_emit.pos() - sun_obs.pos()),
                state.vel() + (sun_emit.vel() - sun_obs.vel()),
            ))
        },
        include_aberration,
        include_gr_deflection,
    )
}

/// Parallel batch of [`compute_ephemeris_iterative`] over many observer states (one per
/// epoch, `ObserverState::epoch` is the observation epoch).
pub fn compute_ephemeris_iterative_batch<F>(
    observers: &[ObserverState],
    abs_mag_h: f64,
    slope_g: f64,
    state_at_epoch_fn: F,
    include_aberration: bool,
    include_gr_deflection: bool,
) -> Vec<Result<EphemerisPoint>>
where
    F: Fn(Epoch) -> Result<Vec6> + Sync,
{
    observers
        .par_iter()
        .map(|obs| {
            compute_ephemeris_iterative(
                obs.epoch,
                obs,
                abs_mag_h,
                slope_g,
                &state_at_epoch_fn,
                include_aberration,
                include_gr_deflection,
            )
        })
        .collect()
}

/// Analytical 2x6 Jacobian `d(alpha cos(delta), delta) / d(x, y, z, vx, vy, vz)`.
///
/// Model: the target's Cartesian state `(r, v)` is taken at the *observation* epoch and the
/// observed (light-time-corrected) topocentric vector is `s = r - v tau - r_obs` with
/// `tau = |s| / c` (linear back-propagation over the light-time, solved exactly). Inputs:
///
/// * `rel_pos_eq`: `s`, observer->target vector at emission (equatorial, AU),
/// * `rel_vel_eq`: the target velocity `v` in the frame in which the state is varied
///   (equatorial, AU/day).
///
/// With `k = 1 / (1 + u.v / c)`, `u = s/|s|`:
/// `ds/dr = I - (k/c) v u^T`, `ds/dv = -tau ds/dr`. The angular partials are
/// `d(alpha cos delta)/ds = (-sin a, cos a, 0)/|s|` and
/// `d(delta)/ds = (-sin d cos a, -sin d sin a, cos d)/|s|`.
/// Setting `c -> infinity` gives the purely geometric partials (velocity columns zero); the
/// light-time terms are documented here rather than switched, since they are always present
/// in observed data.
pub fn sky_plane_jacobian(rel_pos_eq: Vec3, rel_vel_eq: Vec3) -> [[f64; 6]; 2] {
    let rho = rel_pos_eq.norm();
    let u = rel_pos_eq / rho;
    let (ra, dec) = ra_dec(u);
    let (sa, ca) = ra.sin_cos();
    let (sd, cd) = dec.sin_cos();
    let a = [
        [-sa / rho, ca / rho, 0.0],
        [-sd * ca / rho, -sd * sa / rho, cd / rho],
    ];
    let c = C_AU_DAY;
    let tau = rho / c;
    let k = 1.0 / (1.0 + u.dot(rel_vel_eq) / c);
    let v = rel_vel_eq.0;
    let uu = u.0;
    let mut ds_dr = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            ds_dr[i][j] = if i == j { 1.0 } else { 0.0 } - k / c * v[i] * uu[j];
        }
    }
    let mut jac = [[0.0; 6]; 2];
    for (jrow, arow) in jac.iter_mut().zip(a.iter()) {
        for j in 0..3 {
            let x: f64 = (0..3).map(|i| arow[i] * ds_dr[i][j]).sum();
            jrow[j] = x;
            jrow[3 + j] = -tau * x;
        }
    }
    jac
}

/// Project a 6x6 equatorial Cartesian covariance onto the sky plane: `C_sky = J C J^T`
/// with `J` from [`sky_plane_jacobian`]. Returns the 1-sigma uncertainties in
/// `alpha cos(delta)` and `delta`, their correlation, and the error ellipse
/// (semi-axes in radians, position angle of the major axis measured from North through East,
/// in [0, pi)). `propagated_cov` holds the input covariance.
#[allow(clippy::needless_range_loop)] // explicit matrix indices read like the formula
pub fn project_covariance_to_sky(
    point: &EphemerisPoint,
    rel_pos_eq: Vec3,
    rel_vel_eq: Vec3,
    cov_cart_eq: Mat6,
) -> Result<EphemerisCovariance> {
    if cov_cart_eq.0.iter().flatten().any(|x| !x.is_finite()) {
        return Err(StatOrbError::InvalidArgument(
            "covariance has non-finite entries".into(),
        ));
    }
    for i in 0..6 {
        if cov_cart_eq.0[i][i] < 0.0 {
            return Err(StatOrbError::InvalidArgument(
                "covariance has negative variances".into(),
            ));
        }
    }
    let jac = sky_plane_jacobian(rel_pos_eq, rel_vel_eq);
    // C_sky = J C J^T (symmetrised C).
    let mut cs = [[0.0; 2]; 2];
    for a in 0..2 {
        for b in 0..2 {
            let mut x = 0.0;
            for i in 0..6 {
                for j in 0..6 {
                    let cij = 0.5 * (cov_cart_eq.0[i][j] + cov_cart_eq.0[j][i]);
                    x += jac[a][i] * cij * jac[b][j];
                }
            }
            cs[a][b] = x;
        }
    }
    let (var_e, var_n, cov_en) = (
        cs[0][0].max(0.0),
        cs[1][1].max(0.0),
        0.5 * (cs[0][1] + cs[1][0]),
    );
    let sig_e = var_e.sqrt();
    let sig_n = var_n.sqrt();
    let corr = if sig_e > 0.0 && sig_n > 0.0 {
        (cov_en / (sig_e * sig_n)).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let mean = 0.5 * (var_e + var_n);
    let half_diff = 0.5 * (var_e - var_n);
    let disc = (half_diff * half_diff + cov_en * cov_en).sqrt();
    let l1 = mean + disc;
    let l2 = (mean - disc).max(0.0);
    // Major-axis angle from the East axis, then position angle from North towards East.
    let phi_east = 0.5 * (2.0 * cov_en).atan2(var_e - var_n);
    let pa = (std::f64::consts::FRAC_PI_2 - phi_east).rem_euclid(std::f64::consts::PI);
    Ok(EphemerisCovariance {
        point: *point,
        sigma_ra_cos_dec_rad: sig_e,
        sigma_dec_rad: sig_n,
        corr_ra_dec: corr,
        semi_major_rad: l1.sqrt(),
        semi_minor_rad: l2.sqrt(),
        pos_angle_rad: pa,
        jacobian_sky_wrt_cart: jac,
        propagated_cov: cov_cart_eq,
    })
}

#[cfg(test)]
#[allow(clippy::excessive_precision, clippy::needless_range_loop)] // reference values quoted verbatim
mod tests {
    use super::*;
    use crate::analytical::AnalyticalEphemeris;
    use crate::observatory::{observer_heliocentric_state, ObservatoryCatalog};
    use crate::{Body, PlanetaryEphemeris};
    use statorb_core::constants::{AU_KM, DAY_SEC, GM_SUN, RAD_TO_ARCSEC};
    use statorb_core::TimeScale;

    /// Two-body universal propagation is not available in statorb-core yet; use a circular orbit.
    fn circular_state(radius: f64, phase0: f64, incl: f64, t_days: f64) -> Vec6 {
        let n = (GM_SUN / radius.powi(3)).sqrt();
        let th = phase0 + n * t_days;
        let (s, c) = th.sin_cos();
        let (si, ci) = incl.sin_cos();
        let r = Vec3::new(radius * c, radius * s * ci, radius * s * si);
        let v = Vec3::new(-radius * n * s, radius * n * c * ci, radius * n * c * si);
        Vec6::from_pos_vel(r, v)
    }

    fn observer(ep: Epoch, frame: Frame) -> ObserverState {
        let eph = AnalyticalEphemeris::new();
        let cat = ObservatoryCatalog::builtin();
        observer_heliocentric_state(cat.get("X05").unwrap(), ep, &eph, frame).unwrap()
    }

    /// Angles of the light-time-corrected vector for a state (r, v) at observation time.
    fn sky_angles(r: Vec3, v: Vec3, r_obs: Vec3) -> (f64, f64) {
        let mut s = r - r_obs;
        for _ in 0..50 {
            s = r - v * (s.norm() / C_AU_DAY) - r_obs;
        }
        ra_dec(s / s.norm())
    }

    #[test]
    fn jacobian_matches_finite_differences() {
        let r = Vec3::new(1.3, -0.7, 0.4);
        let v = Vec3::new(0.004, 0.011, -0.002);
        let r_obs = Vec3::new(-0.2, 0.97, 0.0);
        let mut s = r - r_obs;
        for _ in 0..50 {
            s = r - v * (s.norm() / C_AU_DAY) - r_obs;
        }
        let jac = sky_plane_jacobian(s, v);
        let (_, dec0) = sky_angles(r, v, r_obs);
        let x0 = [r.x(), r.y(), r.z(), v.x(), v.y(), v.z()];
        for j in 0..6 {
            let h = if j < 3 { 1e-6 } else { 1e-4 };
            let eval = |sign: f64| {
                let mut x = x0;
                x[j] += sign * h;
                sky_angles(
                    Vec3::new(x[0], x[1], x[2]),
                    Vec3::new(x[3], x[4], x[5]),
                    r_obs,
                )
            };
            let (ra_p, dec_p) = eval(1.0);
            let (ra_m, dec_m) = eval(-1.0);
            let dra = statorb_core::constants::wrap_pi(ra_p - ra_m) * dec0.cos() / (2.0 * h);
            let ddec = (dec_p - dec_m) / (2.0 * h);
            let scale = jac[0][j].abs().max(jac[1][j].abs()).max(1e-3);
            assert!(
                (dra - jac[0][j]).abs() / scale < 1e-6,
                "col {j}: {dra} vs {}",
                jac[0][j]
            );
            assert!(
                (ddec - jac[1][j]).abs() / scale < 1e-6,
                "col {j}: {ddec} vs {}",
                jac[1][j]
            );
        }
        // Velocity columns are -tau times the position columns.
        let tau = s.norm() / C_AU_DAY;
        assert!((jac[1][4] + tau * jac[1][1]).abs() < 1e-18);
    }

    #[test]
    fn covariance_ellipse_eigenvalues() {
        let r = Vec3::new(2.0, 0.5, 0.3);
        let v = Vec3::new(0.001, 0.009, 0.0005);
        let obs = ObserverState::new(
            Epoch::J2000,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-0.017, 0.0, 0.0),
            Frame::Equatorial,
        );
        let point = compute_ephemeris(r, v, &obs, 15.0, 0.15, 0.0).unwrap();
        let rel = r - obs.pos_helio;
        // Covariance with correlated position errors.
        let mut cov = Mat6::ZERO;
        let l = [[1e-6, 0.0, 0.0], [4e-7, 6e-7, 0.0], [-2e-7, 1e-7, 3e-7]];
        for i in 0..3 {
            for j in 0..3 {
                cov.0[i][j] = (0..3).map(|k| l[i][k] * l[j][k]).sum();
            }
            cov.0[3 + i][3 + i] = 1e-16;
        }
        let ec = project_covariance_to_sky(&point, rel, v, cov).unwrap();
        // Rebuild C_sky and check the ellipse against its eigen-decomposition.
        let j = ec.jacobian_sky_wrt_cart;
        let mut cs = [[0.0; 2]; 2];
        for a in 0..2 {
            for b in 0..2 {
                for p in 0..6 {
                    for q in 0..6 {
                        cs[a][b] += j[a][p] * cov.0[p][q] * j[b][q];
                    }
                }
            }
        }
        let (a, b, c) = (cs[0][0], cs[0][1], cs[1][1]);
        let tr = a + c;
        let det = a * c - b * b;
        let l1 = ec.semi_major_rad.powi(2);
        let l2 = ec.semi_minor_rad.powi(2);
        assert!(((l1 + l2) - tr).abs() < 1e-12 * tr);
        assert!((l1 * l2 - det).abs() < 1e-9 * det.abs().max(1e-30));
        assert!(l1 >= l2);
        // Eigenvector along the position angle: (east, north) = (sin pa, cos pa).
        let (e, n) = (ec.pos_angle_rad.sin(), ec.pos_angle_rad.cos());
        let ax = [a * e + b * n, b * e + c * n];
        assert!((ax[0] - l1 * e).abs() < 1e-9 * l1 && (ax[1] - l1 * n).abs() < 1e-9 * l1);
        assert!((ec.sigma_ra_cos_dec_rad - a.sqrt()).abs() < 1e-15);
        assert!((ec.sigma_dec_rad - c.sqrt()).abs() < 1e-15);
        assert!((ec.corr_ra_dec - b / (a * c).sqrt()).abs() < 1e-12);
        assert_eq!(ec.propagated_cov, cov);

        // Diagonal sky covariance: axis-aligned ellipse.
        let mut diag = Mat6::ZERO;
        for i in 0..6 {
            diag.0[i][i] = 1e-10;
        }
        assert!(
            project_covariance_to_sky(&point, rel, v, diag)
                .unwrap()
                .semi_minor_rad
                > 0.0
        );
        let mut bad = diag;
        bad.0[0][0] = -1.0;
        assert!(project_covariance_to_sky(&point, rel, v, bad).is_err());
    }

    #[test]
    fn light_time_and_geometry() {
        let ep = Epoch::from_mjd(60_100.0, TimeScale::Tt);
        let obs = observer(ep, Frame::Ecliptic);
        let f = |t: Epoch| Ok(circular_state(2.5, 0.3, 0.2, t.sub_days(Epoch::J2000)));
        let p = compute_ephemeris_iterative(ep, &obs, 12.0, 0.15, f, false, false).unwrap();
        // Light-time consistency.
        let st = f(ep.add_days(-p.light_time_days)).unwrap();
        let rho = (st.pos() - obs.pos_helio).norm();
        assert!((p.light_time_days - rho / C_AU_DAY).abs() < 1e-12);
        assert!((p.delta_au - rho).abs() < 1e-12);
        assert!((p.r_helio_au - 2.5).abs() < 1e-12);
        // Non-iterative call with the same emission state gives the same point.
        let q = compute_ephemeris(st.pos(), st.vel(), &obs, 12.0, 0.15, p.light_time_days).unwrap();
        assert!((q.ra_rad - p.ra_rad).abs() < 1e-15 && (q.dec_rad - p.dec_rad).abs() < 1e-15);
        // Triangle: phase + elongation + Sun-angle-at-observer... (sum of angles = pi).
        let r_obs = obs.pos_helio.norm();
        let sun_angle = ((r_obs.powi(2) + p.r_helio_au.powi(2) - p.delta_au.powi(2))
            / (2.0 * r_obs * p.r_helio_au))
            .acos();
        assert!(
            (p.phase_angle_rad + p.solar_elongation_rad + sun_angle - std::f64::consts::PI).abs()
                < 1e-10
        );
        // Rates against finite differences of the light-time-corrected direction.
        let h = 1e-3;
        let pp = compute_ephemeris_iterative(
            ep.add_days(h),
            &observer(ep.add_days(h), Frame::Ecliptic),
            12.0,
            0.15,
            f,
            false,
            false,
        )
        .unwrap();
        let pm = compute_ephemeris_iterative(
            ep.add_days(-h),
            &observer(ep.add_days(-h), Frame::Ecliptic),
            12.0,
            0.15,
            f,
            false,
            false,
        )
        .unwrap();
        let dra =
            statorb_core::constants::wrap_pi(pp.ra_rad - pm.ra_rad) / (2.0 * h) * p.dec_rad.cos();
        let ddec = (pp.dec_rad - pm.dec_rad) / (2.0 * h);
        assert!(
            (dra - p.dra_dt_rad_day).abs() < 1e-7,
            "{dra} vs {}",
            p.dra_dt_rad_day
        );
        assert!(
            (ddec - p.ddec_dt_rad_day).abs() < 1e-7,
            "{ddec} vs {}",
            p.ddec_dt_rad_day
        );
    }

    #[test]
    fn frames_give_same_radec() {
        let ep = Epoch::from_mjd(60_200.0, TimeScale::Tt);
        let f_ecl = |t: Epoch| Ok(circular_state(1.8, 1.0, 0.3, t.sub_days(Epoch::J2000)));
        let f_eq = |t: Epoch| {
            let s = circular_state(1.8, 1.0, 0.3, t.sub_days(Epoch::J2000));
            Ok(Vec6::from_pos_vel(
                Frame::rotate_vec3(s.pos(), Frame::Ecliptic, Frame::Equatorial),
                Frame::rotate_vec3(s.vel(), Frame::Ecliptic, Frame::Equatorial),
            ))
        };
        let a = compute_ephemeris_iterative(
            ep,
            &observer(ep, Frame::Ecliptic),
            10.0,
            0.15,
            f_ecl,
            true,
            true,
        )
        .unwrap();
        let b = compute_ephemeris_iterative(
            ep,
            &observer(ep, Frame::Equatorial),
            10.0,
            0.15,
            f_eq,
            true,
            true,
        )
        .unwrap();
        assert!((a.ra_rad - b.ra_rad).abs() < 1e-12 && (a.dec_rad - b.dec_rad).abs() < 1e-12);
        assert!((a.v_mag - b.v_mag).abs() < 1e-10);
    }

    #[test]
    fn aberration_and_deflection_magnitudes() {
        // Aberration perpendicular to the velocity: ~ v/c = 20.5 arcsec for Earth's orbital speed.
        let v = Vec3::new(0.0, 29.78 * DAY_SEC / AU_KM, 0.0);
        let p = Vec3::new(1.0, 0.0, 0.0);
        let p1 = apply_aberration(p, v);
        let ang = angle_between(p, p1) * RAD_TO_ARCSEC;
        assert!((ang - 20.49).abs() < 0.05, "{ang}");
        assert!(p1.y() > 0.0); // displaced towards the apex
                               // Along the velocity: no displacement.
        let along = apply_aberration(Vec3::new(0.0, 1.0, 0.0), v);
        assert!((along - Vec3::new(0.0, 1.0, 0.0)).norm() < 1e-15);
        // Second-order consistency: Lorentz composition is reversible.
        let back = apply_aberration(p1, -v);
        assert!((back - p).norm() < 1e-15);

        // Deflection of a distant source at 90 deg elongation from 1 AU: 2GM/(c^2 E) ~ 4.07 mas.
        let e = Vec3::new(1.0, 0.0, 0.0);
        let src = Vec3::new(1.0, 1e6, 0.0);
        let p = (src - e).normalized().unwrap();
        let p1 = apply_solar_deflection(p, src, e);
        let mas = angle_between(p, p1) * RAD_TO_ARCSEC * 1000.0;
        assert!((mas - 4.07).abs() < 0.02, "{mas}");
        // Deflected away from the Sun (elongation increases).
        assert!(angle_between(-e, p1) > angle_between(-e, p));
    }

    #[test]
    fn hg_magnitude_reference() {
        // Opposition at r = 2, delta = 1: V = H + 5 log10(2).
        assert!(
            (hg_magnitude(10.0, 0.15, 2.0, 1.0, 0.0) - (10.0 + 5.0 * 2f64.log10())).abs() < 1e-12
        );
        // Fainter at larger phase.
        assert!(hg_magnitude(10.0, 0.15, 2.0, 1.0, 0.5) > hg_magnitude(10.0, 0.15, 2.0, 1.0, 0.1));
    }

    #[test]
    fn mars_ephemeris_is_plausible_and_batch_matches() {
        let eph = AnalyticalEphemeris::new();
        let eps: Vec<Epoch> = (0..8)
            .map(|k| Epoch::from_mjd(60_000.0 + 5.0 * k as f64, TimeScale::Utc))
            .collect();
        let observers: Vec<ObserverState> = eps
            .iter()
            .map(|&e| observer(e, Frame::Equatorial))
            .collect();
        let f = |t: Epoch| eph.body_state_heliocentric(Body::Mars, t, Frame::Equatorial);
        let batch = compute_ephemeris_iterative_batch(&observers, -1.52, 0.15, f, true, true);
        for (o, b) in observers.iter().zip(batch) {
            let b = b.unwrap();
            let single =
                compute_ephemeris_iterative(o.epoch, o, -1.52, 0.15, f, true, true).unwrap();
            assert_eq!(b, single);
            assert!(b.delta_au > 0.3 && b.delta_au < 2.7);
            assert!((b.light_time_days * DAY_SEC - b.delta_au * AU_KM / 299_792.458).abs() < 1e-6);
        }
        // Singular geometry is reported.
        let o = &observers[0];
        assert!(compute_ephemeris(o.pos_helio, Vec3::ZERO, o, 0.0, 0.15, 0.0).is_err());
    }

    #[test]
    fn barycentric_ephemeris_matches_barycentric_light_time() {
        let eph = AnalyticalEphemeris::new();
        let ep = Epoch::from_mjd(60_100.0, TimeScale::Tt);
        let obs = observer(ep, Frame::Equatorial);
        let f = |t: Epoch| eph.body_state_heliocentric(Body::Mars, t, Frame::Equatorial);
        let p_helio = compute_ephemeris_iterative(ep, &obs, -1.52, 0.15, f, false, false).unwrap();
        let p_bary =
            compute_ephemeris_barycentric(ep, &obs, -1.52, 0.15, &eph, f, false, false).unwrap();

        // Check exact barycentric light-time consistency:
        // c * tau = |(r_target(t - tau) + r_sun_bary(t - tau)) - (r_obs(t) + r_sun_bary(t))|.
        let t_emit = ep.add_days(-p_bary.light_time_days);
        let target_bary = f(t_emit).unwrap().pos()
            + eph
                .sun_state_barycentric(t_emit, Frame::Equatorial)
                .unwrap()
                .pos();
        let obs_bary = obs.pos_helio
            + eph
                .sun_state_barycentric(ep, Frame::Equatorial)
                .unwrap()
                .pos();
        let rho_bary = (target_bary - obs_bary).norm();
        assert!((p_bary.light_time_days - rho_bary / C_AU_DAY).abs() < 1e-12);
        assert!((p_bary.delta_au - rho_bary).abs() < 1e-12);
        // Sun's barycentric motion over Mars light-time (~10 min) shifts RA/Dec by a tiny
        // non-zero sub-arcsecond amount compared to the purely heliocentric approximation.
        let d_ang = ((p_bary.ra_rad - p_helio.ra_rad) * p_bary.dec_rad.cos())
            .hypot(p_bary.dec_rad - p_helio.dec_rad)
            * RAD_TO_ARCSEC;
        assert!(
            d_ang > 1e-6 && d_ang < 0.05,
            "unexpected barycentric shift: {d_ang} arcsec"
        );
    }
}
