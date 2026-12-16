//! Two-point boundary value problem (Lambert) solvers and a universal-variable
//! two-body propagator.
//!
//! * [`solve_lambert_izzo`][]: Izzo (2015, Celest. Mech. Dyn. Astr. 121, 1-15)
//!   Householder-iteration solver for zero- and multi-revolution transfers,
//!   elliptic, parabolic and hyperbolic, prograde and retrograde.
//! * [`solve_lambert_continued_fraction`][]: classical Gauss sector-to-triangle
//!   ratio iteration where the transcendental function `X(x)` is evaluated with
//!   Gauss' continued fraction for the hypergeometric ratio `F(3,1;5/2;x)`.
//!   Very fast for the small transfer angles of statistical ranging.
//! * [`solve_two_point_nbody`][]: differential-correction shooting that refines a
//!   two-body velocity into a boundary-value solution of an arbitrary
//!   [`Propagator`] using the position/velocity block of its STM.
//! * [`TwoBodyPropagator`][]: analytic universal-variable Keplerian propagator
//!   (with a finite-difference STM) usable as a fast default force model.

use statorb_core::{CartesianElements, Epoch, Frame, Mat6, Result, StatOrbError, Vec3};
use statorb_dynamics::Propagator;
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Izzo (2015)
// ---------------------------------------------------------------------------

/// Gauss hypergeometric series 2F1(3, 1; 5/2; z) (Battin's series, |z| < 1).
fn hyp2f1_3_1_52(z: f64, tol: f64) -> f64 {
    let mut sj = 1.0;
    let mut cj = 1.0;
    let mut j = 0.0;
    loop {
        let cj1 = cj * (3.0 + j) * (1.0 + j) / (2.5 + j) * z / (j + 1.0);
        sj += cj1;
        cj = cj1;
        j += 1.0;
        if cj1.abs() <= tol || j > 1000.0 {
            break;
        }
    }
    sj
}

struct IzzoCtx {
    lambda: f64,
}

impl IzzoCtx {
    /// Non-dimensional time of flight as a function of x (Lancaster/Battin/Lagrange).
    fn x2tof(&self, x: f64, n: u32) -> f64 {
        let l = self.lambda;
        let dist = (x - 1.0).abs();
        if dist < 0.2 && dist > 0.01 {
            return self.x2tof_lagrange(x, n);
        }
        let k = l * l;
        let e = x * x - 1.0;
        let rho = e.abs();
        let z = (1.0 + k * e).sqrt();
        if dist < 0.01 {
            // Battin series near parabolic
            let eta = z - l * x;
            let s1 = 0.5 * (1.0 - l - x * eta);
            let q = 4.0 / 3.0 * hyp2f1_3_1_52(s1, 1e-15);
            (eta.powi(3) * q + 4.0 * l * eta) / 2.0 + n as f64 * PI / rho.powf(1.5)
        } else {
            let y = rho.sqrt();
            let g = x * z - l * e;
            let d = if e < 0.0 {
                n as f64 * PI + g.clamp(-1.0, 1.0).acos()
            } else {
                let f = y * (z - l * x);
                (f + g).ln()
            };
            (x - l * z - d / y) / e
        }
    }

    fn x2tof_lagrange(&self, x: f64, n: u32) -> f64 {
        let l = self.lambda;
        let a = 1.0 / (1.0 - x * x);
        if a > 0.0 {
            let alfa = 2.0 * x.clamp(-1.0, 1.0).acos();
            let mut beta = 2.0 * (l * l / a).sqrt().min(1.0).asin();
            if l < 0.0 {
                beta = -beta;
            }
            a * a.sqrt() * ((alfa - alfa.sin()) - (beta - beta.sin()) + 2.0 * PI * n as f64) / 2.0
        } else {
            let alfa = 2.0 * x.acosh();
            let mut beta = 2.0 * (-l * l / a).sqrt().asinh();
            if l < 0.0 {
                beta = -beta;
            }
            -a * (-a).sqrt() * ((beta - beta.sinh()) - (alfa - alfa.sinh())) / 2.0
        }
    }

    /// First three derivatives of T(x).
    fn dtdx(&self, x: f64, t: f64) -> (f64, f64, f64) {
        let l = self.lambda;
        let l2 = l * l;
        let l3 = l2 * l;
        let umx2 = 1.0 - x * x;
        let y = (1.0 - l2 * umx2).sqrt();
        let y2 = y * y;
        let y3 = y2 * y;
        let dt = 1.0 / umx2 * (3.0 * t * x - 2.0 + 2.0 * l3 * x / y);
        let ddt = 1.0 / umx2 * (3.0 * t + 5.0 * x * dt + 2.0 * (1.0 - l2) * l3 / y3);
        let dddt =
            1.0 / umx2 * (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - l2) * l2 * l3 * x / y3 / y2);
        (dt, ddt, dddt)
    }

    fn householder(&self, t: f64, mut x0: f64, n: u32, eps: f64, iter_max: usize) -> Result<f64> {
        for _ in 0..iter_max {
            let tof = self.x2tof(x0, n);
            let (dt, ddt, dddt) = self.dtdx(x0, tof);
            let delta = tof - t;
            let dt2 = dt * dt;
            let xnew = x0
                - delta * (dt2 - delta * ddt / 2.0)
                    / (dt * (dt2 - delta * ddt) + dddt * delta * delta / 6.0);
            if !xnew.is_finite() {
                return Err(StatOrbError::ConvergenceFailure(
                    "Izzo Householder iteration diverged".into(),
                ));
            }
            let err = (x0 - xnew).abs();
            x0 = xnew;
            if err <= eps {
                break;
            }
        }
        Ok(x0)
    }
}

/// Izzo (2015) Lambert solver.
///
/// Returns every solution with up to `multi_rev` complete revolutions: the
/// zero-revolution solution first, followed by (left, right) branch pairs for
/// M = 1, 2, ... as far as they exist for the given time of flight.
/// `prograde` selects the branch whose orbital angular momentum has a positive
/// z component (in the frame of the input vectors).
///
/// Units: `r` in AU, `dt_days` in days, `mu` in AU^3/day^2; velocities AU/day.
pub fn solve_lambert_izzo(
    r1: Vec3,
    r2: Vec3,
    dt_days: f64,
    mu: f64,
    prograde: bool,
    multi_rev: u32,
) -> Result<Vec<(Vec3, Vec3)>> {
    if !dt_days.is_finite() || dt_days <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "Lambert: time of flight must be positive".into(),
        ));
    }
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "Lambert: mu must be positive".into(),
        ));
    }
    let c = r2 - r1;
    let cn = c.norm();
    let r1n = r1.norm();
    let r2n = r2.norm();
    if r1n == 0.0 || r2n == 0.0 || cn == 0.0 {
        return Err(StatOrbError::Singular(
            "Lambert: degenerate position vectors".into(),
        ));
    }
    let s = (r1n + r2n + cn) / 2.0;
    let ir1 = r1 / r1n;
    let ir2 = r2 / r2n;
    let ih = ir1.cross(ir2).normalized().map_err(|_| {
        StatOrbError::Singular(
            "Lambert: collinear position vectors (transfer plane undefined)".into(),
        )
    })?;
    let lambda2 = (1.0 - cn / s).max(0.0);
    let mut lambda = lambda2.sqrt();
    let (mut it1, mut it2);
    if ih.z() < 0.0 {
        lambda = -lambda;
        it1 = ir1.cross(ih);
        it2 = ir2.cross(ih);
    } else {
        it1 = ih.cross(ir1);
        it2 = ih.cross(ir2);
    }
    it1 = it1.normalized()?;
    it2 = it2.normalized()?;
    if !prograde {
        lambda = -lambda;
        it1 = -it1;
        it2 = -it2;
    }
    let ctx = IzzoCtx { lambda };
    let t = (2.0 * mu / s.powi(3)).sqrt() * dt_days;

    // --- find x for every revolution count -------------------------------
    let mut nmax = (t / PI).floor() as u32;
    let t00 = lambda.acos() + lambda * (1.0 - lambda2).sqrt();
    let t0 = t00 + nmax as f64 * PI;
    let t1 = 2.0 / 3.0 * (1.0 - lambda.powi(3));
    if nmax > 0 && t < t0 {
        // Halley iterations for the minimum time of flight of the nmax branch
        let mut x_old = 0.0;
        let mut t_min = t0;
        for _ in 0..13 {
            let (dt, ddt, dddt) = ctx.dtdx(x_old, t_min);
            if dt == 0.0 {
                break;
            }
            let x_new = x_old - dt * ddt / (ddt * ddt - dt * dddt / 2.0);
            let err = (x_old - x_new).abs();
            x_old = x_new;
            t_min = ctx.x2tof(x_new, nmax);
            if err < 1e-13 {
                break;
            }
        }
        if t_min > t {
            nmax -= 1;
        }
    }
    let nmax = nmax.min(multi_rev);

    let mut xs = Vec::with_capacity(1 + 2 * nmax as usize);
    let x0 = if t >= t00 {
        -(t - t00) / (t - t00 + 4.0)
    } else if t <= t1 {
        t1 * (t1 - t) / (2.0 / 5.0 * (1.0 - lambda.powi(5)) * t) + 1.0
    } else {
        (t / t00).powf(std::f64::consts::LN_2 / (t1 / t00).ln()) - 1.0
    };
    xs.push((ctx.householder(t, x0, 0, 1e-14, 30)?, 0u32));
    for i in 1..=nmax {
        let fi = i as f64;
        let tmp = ((fi * PI + PI) / (8.0 * t)).powf(2.0 / 3.0);
        let xl = (tmp - 1.0) / (tmp + 1.0);
        xs.push((ctx.householder(t, xl, i, 1e-14, 30)?, i));
        let tmp = ((8.0 * t) / (fi * PI)).powf(2.0 / 3.0);
        let xr = (tmp - 1.0) / (tmp + 1.0);
        xs.push((ctx.householder(t, xr, i, 1e-14, 30)?, i));
    }

    // --- reconstruct terminal velocities ----------------------------------
    let gamma = (mu * s / 2.0).sqrt();
    let rho = (r1n - r2n) / cn;
    let sigma = (1.0 - rho * rho).max(0.0).sqrt();
    let mut out = Vec::with_capacity(xs.len());
    for (x, _) in xs {
        let y = (1.0 - lambda2 + lambda2 * x * x).sqrt();
        let vr1 = gamma * ((lambda * y - x) - rho * (lambda * y + x)) / r1n;
        let vr2 = -gamma * ((lambda * y - x) + rho * (lambda * y + x)) / r2n;
        let vt = gamma * sigma * (y + lambda * x);
        let v1 = ir1 * vr1 + it1 * (vt / r1n);
        let v2 = ir2 * vr2 + it2 * (vt / r2n);
        if v1.norm().is_finite() && v2.norm().is_finite() {
            out.push((v1, v2));
        }
    }
    if out.is_empty() {
        return Err(StatOrbError::ConvergenceFailure(
            "Izzo Lambert: no finite solution".into(),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Gauss sector-to-triangle ratio with continued fraction
// ---------------------------------------------------------------------------

/// Gauss' continued fraction for F(3,1;5/2;x) = F(a,b+1;c+1;x)/F(a,b;c;x)
/// with a = 3, b = 0, c = 3/2, evaluated bottom-up.
fn gauss_cf_f3152(x: f64) -> f64 {
    let (a, b, c) = (3.0_f64, 0.0_f64, 1.5_f64);
    const DEPTH: usize = 60;
    let mut tail = 1.0;
    for k in (1..=DEPTH).rev() {
        let kk = if k % 2 == 1 {
            let n = ((k - 1) / 2) as f64;
            (a + n) * (c - b + n) / ((c + 2.0 * n) * (c + 2.0 * n + 1.0))
        } else {
            let n = (k / 2) as f64;
            (b + n) * (c - a + n) / ((c + 2.0 * n - 1.0) * (c + 2.0 * n))
        };
        tail = 1.0 - kk * x / tail;
    }
    1.0 / tail
}

/// Gauss' method: sector-to-triangle ratio solved by successive substitution,
/// with X(x) = 4/3 F(3,1;5/2;x) from Gauss' continued fraction.
///
/// Always returns the short-way (transfer angle < 180 deg) solution, which is
/// the relevant one for the short arcs of statistical ranging. Convergence is
/// fast for small transfer angles; for large angles use [`solve_lambert_izzo`].
pub fn solve_lambert_continued_fraction(
    r1: Vec3,
    r2: Vec3,
    dt_days: f64,
    mu: f64,
) -> Result<(Vec3, Vec3)> {
    if !dt_days.is_finite() || dt_days <= 0.0 || !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "Gauss Lambert: dt and mu must be positive".into(),
        ));
    }
    let r1n = r1.norm();
    let r2n = r2.norm();
    if r1n == 0.0 || r2n == 0.0 {
        return Err(StatOrbError::Singular(
            "Gauss Lambert: zero position".into(),
        ));
    }
    let cos_nu = (r1.dot(r2) / (r1n * r2n)).clamp(-1.0, 1.0);
    let sin_nu = r1.cross(r2).norm() / (r1n * r2n);
    if sin_nu < 1e-14 {
        return Err(StatOrbError::Singular(
            "Gauss Lambert: collinear position vectors".into(),
        ));
    }
    // half transfer angle f = nu/2
    let cos_f = ((1.0 + cos_nu) / 2.0).sqrt();
    if cos_f < 0.2 {
        return Err(StatOrbError::ConvergenceFailure(
            "Gauss Lambert: transfer angle too large for the sector-to-triangle iteration".into(),
        ));
    }
    let sqr = (r1n * r2n).sqrt();
    let tau = mu.sqrt() * dt_days;
    let m = tau * tau / (2.0 * sqr * cos_f).powi(3);
    let l = (r1n + r2n) / (4.0 * sqr * cos_f) - 0.5;

    let g = |y: f64| -> f64 {
        let x = m / (y * y) - l;
        1.0 + 4.0 / 3.0 * gauss_cf_f3152(x) * (l + x) - y
    };
    // Successive substitution followed by secant polishing.
    let mut y = 1.0 + 4.0 / 3.0 * (m / (l + 5.0 / 6.0));
    let mut converged = false;
    let mut y_prev = y;
    let mut g_prev = g(y);
    if !g_prev.is_finite() {
        return Err(StatOrbError::ConvergenceFailure(
            "Gauss Lambert: non-finite start".into(),
        ));
    }
    y += g_prev;
    for _ in 0..200 {
        let gy = g(y);
        if !gy.is_finite() || y <= 0.0 {
            return Err(StatOrbError::ConvergenceFailure(
                "Gauss Lambert: iteration diverged".into(),
            ));
        }
        if gy.abs() <= 1e-15 * y {
            converged = true;
            break;
        }
        let denom = gy - g_prev;
        let y_new = if denom.abs() > 0.0 && ((y - y_prev) / denom).is_finite() {
            y - gy * (y - y_prev) / denom
        } else {
            y + gy
        };
        y_prev = y;
        g_prev = gy;
        if (y_new - y).abs() <= 1e-16 * y {
            y = y_new;
            converged = true;
            break;
        }
        y = y_new;
    }
    if !converged || !y.is_finite() || y <= 0.0 {
        return Err(StatOrbError::ConvergenceFailure(
            "Gauss Lambert: no convergence".into(),
        ));
    }
    // semi-latus rectum from the sector/triangle ratio y = sqrt(mu p) dt / (r1 r2 sin nu)
    let sqrt_mu_p = y * r1n * r2n * sin_nu / dt_days;
    let p = sqrt_mu_p * sqrt_mu_p / mu;
    let f = 1.0 - r2n / p * (1.0 - cos_nu);
    let gg = dt_days / y;
    let gdot = 1.0 - r1n / p * (1.0 - cos_nu);
    let v1 = (r2 - r1 * f) / gg;
    let v2 = (r2 * gdot - r1) / gg;
    Ok((v1, v2))
}

// ---------------------------------------------------------------------------
// Universal-variable two-body propagation
// ---------------------------------------------------------------------------

/// Propagate a two-body state by `dt` days using universal variables
/// (bracketed Laguerre-Conway iteration from `statorb_dynamics::UniversalTwoBody`).
/// Returns `(r, v)`.
pub fn propagate_two_body(r0: Vec3, v0: Vec3, dt: f64, mu: f64) -> Result<(Vec3, Vec3)> {
    statorb_dynamics::UniversalTwoBody::new(mu).propagate_rv(r0, v0, dt)
}

/// Analytic heliocentric two-body propagator with exact Goodyear 6x6 STM.
#[derive(Debug, Clone, Copy)]
pub struct TwoBodyPropagator {
    pub mu: f64,
}

impl Default for TwoBodyPropagator {
    fn default() -> Self {
        Self {
            mu: statorb_core::constants::GM_SUN,
        }
    }
}

impl Propagator for TwoBodyPropagator {
    fn propagate_state(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<CartesianElements> {
        let (r, v) = propagate_two_body(state.pos, state.vel, to.sub_days(from), self.mu)?;
        Ok(CartesianElements::new(r, v, state.frame))
    }

    fn propagate_with_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<(CartesianElements, Mat6)> {
        let (r, v, phi) = statorb_dynamics::UniversalTwoBody::new(self.mu).propagate_rv_with_stm(
            state.pos,
            state.vel,
            to.sub_days(from),
        )?;
        Ok((CartesianElements::new(r, v, state.frame), phi))
    }
}

// ---------------------------------------------------------------------------
// N-body shooting
// ---------------------------------------------------------------------------

fn solve3(a: [[f64; 3]; 3], b: Vec3) -> Result<Vec3> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det == 0.0 || !det.is_finite() {
        return Err(StatOrbError::Singular(
            "singular 3x3 matrix in shooting".into(),
        ));
    }
    let mut x = [0.0; 3];
    for (k, xk) in x.iter_mut().enumerate() {
        let mut m = a;
        for i in 0..3 {
            m[i][k] = b.0[i];
        }
        let dk = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        *xk = dk / det;
    }
    Ok(Vec3(x))
}

/// Differential-correction shooting: find `v1` such that propagating
/// `(r1, v1)` from `t1` to `t2` with `prop` lands on `r2`.
/// The state is passed to the propagator in the J2000 equatorial (ICRF) frame;
/// use [`solve_two_point_nbody_in_frame`] for other frames.
pub fn solve_two_point_nbody(
    r1: Vec3,
    r2: Vec3,
    t1: Epoch,
    t2: Epoch,
    prop: &dyn Propagator,
    initial_v1: Vec3,
) -> Result<Vec3> {
    solve_two_point_nbody_in_frame(r1, r2, t1, t2, prop, initial_v1, Frame::Equatorial)
}

/// [`solve_two_point_nbody`] with an explicit frame for `r1`, `r2`, `v1`.
pub fn solve_two_point_nbody_in_frame(
    r1: Vec3,
    r2: Vec3,
    t1: Epoch,
    t2: Epoch,
    prop: &dyn Propagator,
    initial_v1: Vec3,
    frame: Frame,
) -> Result<Vec3> {
    let mut v1 = initial_v1;
    let tol = 1e-13 * r2.norm().max(1.0);
    let mut best = (f64::INFINITY, v1);
    for _ in 0..30 {
        let (st, phi) = prop.propagate_with_stm(&CartesianElements::new(r1, v1, frame), t1, t2)?;
        let dr = st.pos - r2;
        let err = dr.norm();
        if !err.is_finite() {
            break;
        }
        if err < best.0 {
            best = (err, v1);
        }
        if err <= tol {
            return Ok(v1);
        }
        let mut a = [[0.0; 3]; 3];
        for (i, row) in a.iter_mut().enumerate() {
            for (j, aij) in row.iter_mut().enumerate() {
                *aij = phi.0[i][j + 3];
            }
        }
        let dv = solve3(a, dr)?;
        v1 -= dv;
        if dv.norm() <= 1e-16 * v1.norm() {
            break;
        }
    }
    if best.0 <= 1e-10 * r2.norm().max(1.0) {
        Ok(best.1)
    } else {
        Err(StatOrbError::ConvergenceFailure(format!(
            "two-point N-body shooting did not converge (|dr| = {:.3e} AU)",
            best.0
        )))
    }
}

// ---------------------------------------------------------------------------
// Test support shared with lsq / ranging tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// Keplerian elements (a, e, i, node, peri, M) -> ecliptic heliocentric (r, v), elliptic only.
    pub fn kep_to_state(
        a: f64,
        e: f64,
        i: f64,
        node: f64,
        peri: f64,
        m: f64,
        mu: f64,
    ) -> (Vec3, Vec3) {
        let mut ea = m;
        for _ in 0..50 {
            ea -= (ea - e * ea.sin() - m) / (1.0 - e * ea.cos());
        }
        let (se, ce) = ea.sin_cos();
        let b = a * (1.0 - e * e).sqrt();
        let xp = a * (ce - e);
        let yp = b * se;
        let n = (mu / a.powi(3)).sqrt();
        let rr = a * (1.0 - e * ce);
        let vxp = -a * n * se / (1.0 - e * ce);
        let vyp = b * n * ce / (1.0 - e * ce);
        let _ = rr;
        let (so, co) = node.sin_cos();
        let (sw, cw) = peri.sin_cos();
        let (si, ci) = i.sin_cos();
        let p = Vec3::new(co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si);
        let q = Vec3::new(-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si);
        (p * xp + q * yp, p * vxp + q * vyp)
    }

    /// Simple circular Earth observer (ecliptic, heliocentric) at `t` days from epoch.
    pub fn earth_observer(epoch: Epoch) -> statorb_ephem::ObserverState {
        let t = epoch.sub_days(Epoch::J2000);
        let n = statorb_core::constants::GAUSS_K; // 1 AU circular
        let lon = 1.75 + n * t;
        let (s, c) = lon.sin_cos();
        statorb_ephem::ObserverState::new(
            epoch,
            Vec3::new(c, s, 0.0),
            Vec3::new(-s * n, c * n, 0.0),
            Frame::Ecliptic,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::kep_to_state;
    use super::*;
    use statorb_core::constants::{DEG_TO_RAD, GM_SUN};

    fn check_lambert(r1: Vec3, v1: Vec3, dt: f64, tol: f64) {
        let (r2, v2) = propagate_two_body(r1, v1, dt, GM_SUN).unwrap();
        let prograde = r1.cross(v1).z() >= 0.0;
        let sols = solve_lambert_izzo(r1, r2, dt, GM_SUN, prograde, 0).unwrap();
        let (sv1, sv2) = sols[0];
        assert!(
            (sv1 - v1).norm() < tol,
            "izzo v1 err {:e}",
            (sv1 - v1).norm()
        );
        assert!(
            (sv2 - v2).norm() < tol,
            "izzo v2 err {:e}",
            (sv2 - v2).norm()
        );
    }

    #[test]
    fn stumpff_continuity() {
        for z in [-0.1000001, -0.0999999, 0.0999999, 0.1000001] {
            let (_, _, c, s) = statorb_core::elements::stumpff(z);
            let (_, _, c2, s2) = statorb_core::elements::stumpff(z * (1.0 + 1e-9));
            assert!((c - c2).abs() < 1e-9 && (s - s2).abs() < 1e-9);
        }
    }

    #[test]
    fn two_body_round_trip() {
        let (r, v) = kep_to_state(2.5, 0.2, 0.3, 1.0, 2.0, 0.5, GM_SUN);
        let (r2, v2) = propagate_two_body(r, v, 1234.5, GM_SUN).unwrap();
        let (r3, v3) = propagate_two_body(r2, v2, -1234.5, GM_SUN).unwrap();
        assert!((r3 - r).norm() < 1e-11 && (v3 - v).norm() < 1e-13);
        // hyperbolic
        let r = Vec3::new(1.0, 0.2, 0.1);
        let v = Vec3::new(0.0, 0.03, 0.005);
        let (r2, v2) = propagate_two_body(r, v, 300.0, GM_SUN).unwrap();
        let (r3, _) = propagate_two_body(r2, v2, -300.0, GM_SUN).unwrap();
        assert!((r3 - r).norm() < 1e-10);
    }

    #[test]
    fn izzo_elliptic_inclined_hyperbolic() {
        // elliptic, low inclination
        let (r1, v1) = kep_to_state(2.5, 0.1, 5.0 * DEG_TO_RAD, 0.4, 1.1, 0.3, GM_SUN);
        check_lambert(r1, v1, 120.0, 1e-11);
        check_lambert(r1, v1, 2.0, 1e-11);
        // highly inclined, eccentric (NEO-like)
        let (r1, v1) = kep_to_state(1.6, 0.55, 62.0 * DEG_TO_RAD, 2.4, 4.0, 5.5, GM_SUN);
        check_lambert(r1, v1, 200.0, 1e-11);
        // retrograde
        let (r1, v1) = kep_to_state(3.0, 0.3, 150.0 * DEG_TO_RAD, 1.0, 0.5, 2.0, GM_SUN);
        check_lambert(r1, v1, 300.0, 1e-11);
        // hyperbolic
        let r1 = Vec3::new(1.2, -0.3, 0.2);
        let v1 = Vec3::new(0.01, 0.028, 0.006);
        check_lambert(r1, v1, 60.0, 1e-11);
    }

    #[test]
    fn izzo_multi_rev() {
        let (r1, v1) = kep_to_state(1.2, 0.2, 10.0 * DEG_TO_RAD, 0.3, 0.7, 0.2, GM_SUN);
        let period = 2.0 * PI * (1.2f64.powi(3) / GM_SUN).sqrt();
        let dt = 1.6 * period;
        let (r2, v2) = propagate_two_body(r1, v1, dt, GM_SUN).unwrap();
        let sols = solve_lambert_izzo(r1, r2, dt, GM_SUN, true, 3).unwrap();
        assert!(
            sols.len() >= 3,
            "expected M=1 solutions, got {}",
            sols.len()
        );
        // every solution must satisfy the boundary values
        for (sv1, sv2) in &sols {
            let (rr, vv) = propagate_two_body(r1, *sv1, dt, GM_SUN).unwrap();
            assert!(
                (rr - r2).norm() < 1e-9,
                "multi-rev endpoint {:e}",
                (rr - r2).norm()
            );
            assert!((vv - *sv2).norm() < 1e-10);
        }
        let best = sols
            .iter()
            .map(|(a, b)| (*a - v1).norm() + (*b - v2).norm())
            .fold(f64::INFINITY, f64::min);
        assert!(best < 1e-11, "true multi-rev solution not found: {best:e}");
    }

    #[test]
    fn continued_fraction_matches_series() {
        for x in [-0.4, -0.05, 0.0, 0.01, 0.2, 0.6] {
            let a = gauss_cf_f3152(x);
            let b = hyp2f1_3_1_52(x, 1e-17);
            assert!((a - b).abs() < 1e-13 * b.abs(), "x={x}: {a} vs {b}");
        }
    }

    #[test]
    fn gauss_continued_fraction_lambert() {
        let cases: Vec<(Vec3, Vec3, f64)> = vec![
            {
                let (r, v) = kep_to_state(2.5, 0.1, 5.0 * DEG_TO_RAD, 0.4, 1.1, 0.3, GM_SUN);
                (r, v, 2.0)
            },
            {
                let (r, v) = kep_to_state(2.5, 0.1, 5.0 * DEG_TO_RAD, 0.4, 1.1, 0.3, GM_SUN);
                (r, v, 90.0)
            },
            {
                let (r, v) = kep_to_state(1.6, 0.55, 62.0 * DEG_TO_RAD, 2.4, 4.0, 5.5, GM_SUN);
                (r, v, 15.0)
            },
            (
                Vec3::new(1.2, -0.3, 0.2),
                Vec3::new(0.01, 0.028, 0.006),
                20.0,
            ),
            {
                let (r, v) = kep_to_state(3.0, 0.3, 150.0 * DEG_TO_RAD, 1.0, 0.5, 2.0, GM_SUN);
                (r, v, 30.0)
            },
        ];
        for (r1, v1, dt) in cases {
            let (r2, v2) = propagate_two_body(r1, v1, dt, GM_SUN).unwrap();
            let (sv1, sv2) = solve_lambert_continued_fraction(r1, r2, dt, GM_SUN).unwrap();
            assert!(
                (sv1 - v1).norm() < 1e-11,
                "cf v1 err {:e} dt {dt}",
                (sv1 - v1).norm()
            );
            assert!(
                (sv2 - v2).norm() < 1e-11,
                "cf v2 err {:e}",
                (sv2 - v2).norm()
            );
        }
    }

    /// Two-body propagator with an additional constant acceleration, as a
    /// stand-in for an N-body force model (STM by finite differences).
    struct PerturbedProp {
        acc: Vec3,
    }

    impl Propagator for PerturbedProp {
        fn propagate_state(
            &self,
            s: &CartesianElements,
            from: Epoch,
            to: Epoch,
        ) -> Result<CartesianElements> {
            // RK4 with fixed step
            let dt_tot = to.sub_days(from);
            let n = (dt_tot.abs() / 0.25).ceil().max(1.0) as usize;
            let h = dt_tot / n as f64;
            let f = |r: Vec3, v: Vec3| -> (Vec3, Vec3) {
                let rn = r.norm();
                (v, r * (-GM_SUN / (rn * rn * rn)) + self.acc)
            };
            let (mut r, mut v) = (s.pos, s.vel);
            for _ in 0..n {
                let (k1r, k1v) = f(r, v);
                let (k2r, k2v) = f(r + k1r * (h / 2.0), v + k1v * (h / 2.0));
                let (k3r, k3v) = f(r + k2r * (h / 2.0), v + k2v * (h / 2.0));
                let (k4r, k4v) = f(r + k3r * h, v + k3v * h);
                r += (k1r + k2r * 2.0 + k3r * 2.0 + k4r) * (h / 6.0);
                v += (k1v + k2v * 2.0 + k3v * 2.0 + k4v) * (h / 6.0);
            }
            Ok(CartesianElements::new(r, v, s.frame))
        }
        fn propagate_with_stm(
            &self,
            s: &CartesianElements,
            from: Epoch,
            to: Epoch,
        ) -> Result<(CartesianElements, Mat6)> {
            let out = self.propagate_state(s, from, to)?;
            let mut phi = Mat6::ZERO;
            for j in 0..6 {
                let h = if j < 3 { 1e-6 } else { 1e-8 };
                let mut xp = s.to_vec6();
                let mut xm = xp;
                xp.0[j] += h;
                xm.0[j] -= h;
                let p = self
                    .propagate_state(&CartesianElements::from_vec6(xp, s.frame), from, to)?
                    .to_vec6();
                let m = self
                    .propagate_state(&CartesianElements::from_vec6(xm, s.frame), from, to)?
                    .to_vec6();
                for i in 0..6 {
                    phi.0[i][j] = (p.0[i] - m.0[i]) / (2.0 * h);
                }
            }
            Ok((out, phi))
        }
    }

    #[test]
    fn nbody_shooting_converges() {
        let prop = PerturbedProp {
            acc: Vec3::new(2e-8, -1e-8, 5e-9),
        };
        let (r1, v1) = kep_to_state(2.2, 0.15, 12.0 * DEG_TO_RAD, 0.4, 1.1, 0.3, GM_SUN);
        let t1 = Epoch::J2000;
        let t2 = t1.add_days(40.0);
        let truth = prop
            .propagate_state(&CartesianElements::new(r1, v1, Frame::Equatorial), t1, t2)
            .unwrap();
        let guess = solve_lambert_izzo(r1, truth.pos, 40.0, GM_SUN, true, 0).unwrap()[0].0;
        assert!((guess - v1).norm() > 1e-9, "perturbation must matter");
        let v = solve_two_point_nbody(r1, truth.pos, t1, t2, &prop, guess).unwrap();
        let end = prop
            .propagate_state(&CartesianElements::new(r1, v, Frame::Equatorial), t1, t2)
            .unwrap();
        assert!(
            (end.pos - truth.pos).norm() < 1e-10,
            "shooting miss {:e}",
            (end.pos - truth.pos).norm()
        );
        assert!((v - v1).norm() < 1e-10);

        // two-body propagator path as well
        let tb = TwoBodyPropagator::default();
        let (r2, _) = propagate_two_body(r1, v1, 40.0, GM_SUN).unwrap();
        let v = solve_two_point_nbody(r1, r2, t1, t2, &tb, v1 * 1.001).unwrap();
        assert!((v - v1).norm() < 1e-11);
    }
}
