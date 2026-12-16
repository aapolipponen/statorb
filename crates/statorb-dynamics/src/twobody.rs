//! Analytical two-body propagation in universal variables.
//!
//! Formulation follows the universal-variable treatment of Goodyear (1965), Battin
//! (1987, *An Introduction to the Mathematics and Methods of Astrodynamics*, ch. 4 & 9)
//! and Danby (1988, *Fundamentals of Celestial Mechanics*, ch. 6):
//!
//! * Stumpff functions `c_k(z)` with `z = alpha * chi^2`, `alpha = 2/r0 - v0^2/mu`;
//! * universal functions `U_k(chi; alpha) = chi^k c_k(alpha chi^2)`;
//! * universal Kepler equation
//!   `sqrt(mu) dt = r0 U1 + sigma0 U2 + U3`, `sigma0 = r0.v0 / sqrt(mu)`,
//!   solved with a bracketed Laguerre-Conway iteration (Conway 1986);
//! * Lagrange coefficients `f, g, fdot, gdot`;
//! * the 6x6 state transition matrix obtained by exact differentiation of the
//!   Lagrange coefficients through the scalar invariants `(r0, sigma0, alpha)` and
//!   the implicit dependence `chi(r0, sigma0, alpha)` given by the Kepler equation.
//!
//! The formulation is uniformly valid for elliptic, parabolic and hyperbolic orbits
//! and for both directions of time.

use statorb_core::{CartesianElements, Epoch, Mat6, Result, StatOrbError, Vec3};

use crate::Propagator;

/// Stumpff functions `[c0, c1, c2, c3, c4, c5]` evaluated at `z`.
///
/// `c_k(z) = sum_{n>=0} (-z)^n / (2n + k)!`. Power series are used for `|z| < 4`,
/// closed forms (trigonometric / hyperbolic) plus the recurrence
/// `c_{k+2} = (1/k! - c_k) / z` otherwise.
pub fn stumpff(z: f64) -> [f64; 6] {
    if z.abs() < 4.0 {
        stumpff_series(z)
    } else {
        stumpff_closed(z)
    }
}

fn stumpff_series(z: f64) -> [f64; 6] {
    let mut c = [0.0; 6];
    // 1/k! for k = 0..5
    let mut inv_fact = [1.0; 6];
    for k in 1..6 {
        inv_fact[k] = inv_fact[k - 1] / k as f64;
    }
    for (k, ck) in c.iter_mut().enumerate() {
        let mut term = inv_fact[k];
        let mut sum = term;
        let mut n = 1usize;
        loop {
            let d1 = (2 * n + k - 1) as f64;
            let d2 = (2 * n + k) as f64;
            term *= -z / (d1 * d2);
            sum += term;
            if term.abs() <= 1e-18 * sum.abs() || n > 60 {
                break;
            }
            n += 1;
        }
        *ck = sum;
    }
    c
}

fn stumpff_closed(z: f64) -> [f64; 6] {
    let (c0, c1) = if z > 0.0 {
        let s = z.sqrt();
        (s.cos(), s.sin() / s)
    } else {
        let s = (-z).sqrt();
        (s.cosh(), s.sinh() / s)
    };
    let c2 = (1.0 - c0) / z;
    let c3 = (1.0 - c1) / z;
    let c4 = (0.5 - c2) / z;
    let c5 = (1.0 / 6.0 - c3) / z;
    [c0, c1, c2, c3, c4, c5]
}

/// Universal functions `U_k(chi; alpha) = chi^k c_k(alpha chi^2)`, `k = 0..5`.
pub fn universal_functions(chi: f64, alpha: f64) -> [f64; 6] {
    let c = stumpff(alpha * chi * chi);
    let mut u = [0.0; 6];
    let mut p = 1.0;
    for k in 0..6 {
        u[k] = p * c[k];
        p *= chi;
    }
    u
}

/// Solution of the universal Kepler equation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniversalSolution {
    /// Universal anomaly `chi` (sqrt(AU)).
    pub chi: f64,
    /// Universal functions `U0..U5` at `chi`.
    pub u: [f64; 6],
    /// Radius at the final time, `dF/dchi = r0 U0 + sigma0 U1 + U2`.
    pub r: f64,
    /// Number of iterations used.
    pub iterations: usize,
}

/// Solve `r0 U1 + sigma0 U2 + U3 = tau` for the universal anomaly `chi`
/// (`tau = sqrt(mu) dt`) with a bracketed Laguerre-Conway iteration.
///
/// The residual is strictly increasing in `chi` (its derivative is the radius `r > 0`),
/// so every evaluated point tightens a bracket; Laguerre steps that leave the bracket are
/// replaced by bisection, which makes the solver globally convergent.
pub fn solve_universal_kepler(
    r0: f64,
    sigma0: f64,
    alpha: f64,
    tau: f64,
) -> Result<UniversalSolution> {
    if !(r0 > 0.0)
        || !r0.is_finite()
        || !sigma0.is_finite()
        || !alpha.is_finite()
        || !tau.is_finite()
    {
        return Err(StatOrbError::InvalidArgument(
            "solve_universal_kepler: non-finite or degenerate input".into(),
        ));
    }
    let eval = |chi: f64| {
        let u = universal_functions(chi, alpha);
        let f = r0 * u[1] + sigma0 * u[2] + u[3] - tau;
        let fp = r0 * u[0] + sigma0 * u[1] + u[2];
        let fpp = sigma0 * u[0] + (1.0 - alpha * r0) * u[1];
        (f, fp, fpp, u)
    };
    if tau == 0.0 {
        let (_, fp, _, u) = eval(0.0);
        return Ok(UniversalSolution {
            chi: 0.0,
            u,
            r: fp,
            iterations: 0,
        });
    }

    // Initial guess.
    let mut chi = tau / r0;
    if alpha > 0.0 {
        // Elliptic: mean-motion estimate once more than ~1 rad of eccentric anomaly.
        if (tau / r0).abs() * alpha.sqrt() > 1.0 {
            chi = tau * alpha;
        }
    } else if alpha < 0.0 {
        // Hyperbolic: logarithmic estimate (asymptotic form of the hyperbolic Kepler equation).
        let a = 1.0 / alpha;
        let sgn = tau.signum();
        let denom = sigma0 * 1.0 + sgn * (-a).sqrt() * (1.0 - r0 * alpha);
        let arg = -2.0 * alpha * tau / denom;
        if arg > 1.0 && denom.is_finite() {
            let guess = sgn * (-a).sqrt() * arg.ln();
            if guess.is_finite() && guess.abs() < (tau / r0).abs() {
                chi = guess;
            }
        }
    }

    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    let n = 5.0;
    for it in 0..300 {
        let (f, fp, fpp, u) = eval(chi);
        if !f.is_finite() || !fp.is_finite() {
            // Overflow (hyperbolic, |chi| far too large): shrink toward the origin side.
            if chi > 0.0 {
                hi = hi.min(chi);
            } else {
                lo = lo.max(chi);
            }
            chi = next_inside(chi, lo, hi, tau / r0);
            continue;
        }
        if f == 0.0 {
            return Ok(UniversalSolution {
                chi,
                u,
                r: fp,
                iterations: it,
            });
        }
        if f < 0.0 {
            lo = lo.max(chi);
        } else {
            hi = hi.min(chi);
        }
        // Laguerre-Conway step: sign of the step is that of -f because fp = r > 0.
        let disc = ((n - 1.0) * (n - 1.0) * fp * fp - n * (n - 1.0) * f * fpp)
            .abs()
            .sqrt();
        let mut delta = -n * f / (fp + disc);
        if !delta.is_finite() {
            delta = -f / fp;
        }
        let mut cand = chi + delta;
        if !(cand > lo && cand < hi) {
            cand = if lo.is_finite() && hi.is_finite() {
                0.5 * (lo + hi)
            } else if hi.is_finite() {
                chi - 2.0 * (hi - chi).abs().max(1e-3)
            } else {
                chi + 2.0 * (chi - lo).abs().max(1e-3)
            };
        }
        let step = (cand - chi).abs();
        let scale = chi.abs().max(cand.abs()).max(1e-300);
        chi = cand;
        if step <= 2.0 * f64::EPSILON * scale || (hi - lo) <= 4.0 * f64::EPSILON * scale {
            let (_, fp, _, u) = eval(chi);
            return Ok(UniversalSolution {
                chi,
                u,
                r: fp,
                iterations: it + 1,
            });
        }
    }
    Err(StatOrbError::ConvergenceFailure(
        "universal Kepler equation did not converge".into(),
    ))
}

fn next_inside(chi: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if lo.is_finite() && hi.is_finite() {
        0.5 * (lo + hi)
    } else if hi.is_finite() {
        if fallback < hi {
            fallback.min(0.5 * hi)
        } else {
            0.5 * hi
        }
    } else if lo.is_finite() {
        if fallback > lo {
            fallback.max(0.5 * lo)
        } else {
            0.5 * lo
        }
    } else {
        0.5 * chi
    }
}

/// Lagrange coefficients and their sensitivities for one two-body propagation.
#[derive(Debug, Clone, Copy)]
struct Lagrange {
    f: f64,
    g: f64,
    fd: f64,
    gd: f64,
}

/// Analytical two-body propagator in universal variables with exact 6x6 STM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniversalTwoBody {
    /// Gravitational parameter of the central body (AU^3/day^2).
    pub mu: f64,
}

impl UniversalTwoBody {
    pub fn new(mu: f64) -> Self {
        Self { mu }
    }

    fn check(&self, r0: Vec3) -> Result<()> {
        if !(self.mu > 0.0) || !self.mu.is_finite() {
            return Err(StatOrbError::InvalidArgument(
                "UniversalTwoBody: mu must be positive".into(),
            ));
        }
        if !(r0.norm() > 0.0) {
            return Err(StatOrbError::InvalidArgument(
                "UniversalTwoBody: zero position vector".into(),
            ));
        }
        Ok(())
    }

    /// Propagate `(r0, v0)` by `dt` days. Returns `(r, v)`.
    pub fn propagate_rv(&self, r0v: Vec3, v0v: Vec3, dt: f64) -> Result<(Vec3, Vec3)> {
        let (r, v, _) = self.solve(r0v, v0v, dt, false)?;
        Ok((r, v))
    }

    /// Propagate `(r0, v0)` by `dt` days, returning `(r, v, Phi)`.
    pub fn propagate_rv_with_stm(
        &self,
        r0v: Vec3,
        v0v: Vec3,
        dt: f64,
    ) -> Result<(Vec3, Vec3, Mat6)> {
        let (r, v, phi) = self.solve(r0v, v0v, dt, true)?;
        Ok((r, v, phi.unwrap_or(Mat6::IDENTITY)))
    }

    fn solve(
        &self,
        r0v: Vec3,
        v0v: Vec3,
        dt: f64,
        want_stm: bool,
    ) -> Result<(Vec3, Vec3, Option<Mat6>)> {
        self.check(r0v)?;
        let mu = self.mu;
        let smu = mu.sqrt();
        let r0 = r0v.norm();
        let sigma0 = r0v.dot(v0v) / smu;
        let alpha = 2.0 / r0 - v0v.norm_sq() / mu;
        let tau = smu * dt;
        let sol = solve_universal_kepler(r0, sigma0, alpha, tau)?;
        let u = sol.u;
        let r = sol.r;
        let lg = Lagrange {
            f: 1.0 - u[2] / r0,
            g: (r0 * u[1] + sigma0 * u[2]) / smu,
            fd: -smu * u[1] / (r * r0),
            gd: 1.0 - u[2] / r,
        };
        let rv = lg.f * r0v + lg.g * v0v;
        let vv = lg.fd * r0v + lg.gd * v0v;
        if !want_stm {
            return Ok((rv, vv, None));
        }
        let chi = sol.chi;
        // Partial derivatives of U_k with respect to chi (at fixed alpha) and alpha (at fixed chi).
        let du_dchi = [-alpha * u[1], u[0], u[1], u[2]];
        let du_dalpha = [
            -0.5 * (chi * u[1]),
            -0.5 * (chi * u[2] - u[3]),
            -0.5 * (chi * u[3] - 2.0 * u[4]),
            -0.5 * (chi * u[4] - 3.0 * u[5]),
        ];
        // Scalar parameters s = (r0, sigma0, alpha).
        // Kepler residual partials.
        let fs = [
            u[1],
            u[2],
            r0 * du_dalpha[1] + sigma0 * du_dalpha[2] + du_dalpha[3],
        ];
        let dchi: [f64; 3] = [-fs[0] / r, -fs[1] / r, -fs[2] / r];
        // r = r0 U0 + sigma0 U1 + U2
        let r_chi = r0 * du_dchi[0] + sigma0 * du_dchi[1] + du_dchi[2];
        let r_s = [
            u[0],
            u[1],
            r0 * du_dalpha[0] + sigma0 * du_dalpha[1] + du_dalpha[2],
        ];
        let mut df = [0.0; 3];
        let mut dg = [0.0; 3];
        let mut dfd = [0.0; 3];
        let mut dgd = [0.0; 3];
        for s in 0..3 {
            let alpha_part = if s == 2 { 1.0 } else { 0.0 };
            let du = |k: usize| du_dalpha[k] * alpha_part + du_dchi[k] * dchi[s];
            let dr = r_s[s] + r_chi * dchi[s];
            let r0_part = if s == 0 { 1.0 } else { 0.0 };
            df[s] = -du(2) / r0 + r0_part * u[2] / (r0 * r0);
            dg[s] = -du(3) / smu;
            dgd[s] = -du(2) / r + u[2] * dr / (r * r);
            dfd[s] = -smu
                * (du(1) / (r * r0) - u[1] * dr / (r * r * r0) - r0_part * u[1] / (r * r0 * r0));
        }
        // Gradients of the scalars with respect to r0 vector and v0 vector.
        let gr = [r0v / r0, v0v / smu, r0v * (-2.0 / (r0 * r0 * r0))];
        let gv = [Vec3::ZERO, r0v / smu, v0v * (-2.0 / mu)];
        let grad = |d: &[f64; 3], gs: &[Vec3; 3]| d[0] * gs[0] + d[1] * gs[1] + d[2] * gs[2];
        let blocks = [
            (lg.f, grad(&df, &gr), grad(&dg, &gr)),    // d r / d r0
            (lg.g, grad(&df, &gv), grad(&dg, &gv)),    // d r / d v0
            (lg.fd, grad(&dfd, &gr), grad(&dgd, &gr)), // d v / d r0
            (lg.gd, grad(&dfd, &gv), grad(&dgd, &gv)), // d v / d v0
        ];
        let mut phi = [[0.0; 6]; 6];
        for (b, (diag, ga, gb)) in blocks.iter().enumerate() {
            let (ro, co) = match b {
                0 => (0, 0),
                1 => (0, 3),
                2 => (3, 0),
                _ => (3, 3),
            };
            for i in 0..3 {
                for j in 0..3 {
                    let mut val = r0v.0[i] * ga.0[j] + v0v.0[i] * gb.0[j];
                    if i == j {
                        val += diag;
                    }
                    phi[ro + i][co + j] = val;
                }
            }
        }
        Ok((rv, vv, Some(Mat6(phi))))
    }
}

impl Propagator for UniversalTwoBody {
    fn propagate_state(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<CartesianElements> {
        let dt = to.sub_days(from);
        let (r, v) = self.propagate_rv(state.pos, state.vel, dt)?;
        Ok(CartesianElements::new(r, v, state.frame))
    }

    fn propagate_with_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<(CartesianElements, Mat6)> {
        let dt = to.sub_days(from);
        let (r, v, phi) = self.propagate_rv_with_stm(state.pos, state.vel, dt)?;
        Ok((CartesianElements::new(r, v, state.frame), phi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::*;
    use statorb_core::constants::GM_SUN;

    fn energy(mu: f64, r: Vec3, v: Vec3) -> f64 {
        0.5 * v.norm_sq() - mu / r.norm()
    }

    #[test]
    fn stumpff_series_and_closed_form_agree() {
        for &z in &[4.0, -4.0, 2.5, -2.5, 10.0, -10.0] {
            let a = stumpff_series(z);
            let b = stumpff_closed(z);
            for k in 0..6 {
                assert!(
                    (a[k] - b[k]).abs() < 2e-14 * a[k].abs().max(1e-2),
                    "k={k} z={z} {} {}",
                    a[k],
                    b[k]
                );
            }
        }
        let c = stumpff(0.0);
        assert_eq!(c, [1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0]);
    }

    #[test]
    fn conserves_energy_and_angular_momentum() {
        let mu = GM_SUN;
        for &(e, q) in &[
            (0.5, 1.0),
            (0.999, 0.5),
            (1.5, 1.2),
            (1.0, 0.8),
            (0.05, 2.5),
        ] {
            let (r0, v0) = perihelion_state(mu, q, e, 0.3, 0.7, 1.1);
            let e0 = energy(mu, r0, v0);
            let h0 = r0.cross(v0);
            // Energy scale: |E| is tiny for near-parabolic orbits, so errors are measured
            // relative to the potential at perihelion mu/q (the natural energy scale).
            let escale = mu / q;
            for &dt in &[
                -800.0, -365.25, -10.0, -0.1, 0.1, 3.7, 100.0, 365.25, 2000.0,
            ] {
                let (r, v) = UniversalTwoBody::new(mu).propagate_rv(r0, v0, dt).unwrap();
                let de = (energy(mu, r, v) - e0).abs() / escale;
                let dh = (r.cross(v) - h0).norm() / h0.norm();
                assert!(de < 1e-13, "e={e} dt={dt} dE/E={de:e}");
                assert!(dh < 1e-13, "e={e} dt={dt} dH/H={dh:e}");
            }
        }
    }

    #[test]
    fn forward_backward_and_period() {
        let mu = GM_SUN;
        let (r0, v0) = perihelion_state(mu, 0.8, 0.3, 0.2, 0.4, 0.6);
        let p = UniversalTwoBody::new(mu);
        let (r1, v1) = p.propagate_rv(r0, v0, 1234.5).unwrap();
        let (r2, v2) = p.propagate_rv(r1, v1, -1234.5).unwrap();
        assert!((r2 - r0).norm() < 1e-12);
        assert!((v2 - v0).norm() < 1e-14);
        let a = 0.8 / (1.0 - 0.3);
        let period = std::f64::consts::TAU * (a * a * a / mu).sqrt();
        let (r3, v3) = p.propagate_rv(r0, v0, period).unwrap();
        assert!((r3 - r0).norm() < 1e-12, "{:e}", (r3 - r0).norm());
        assert!((v3 - v0).norm() < 1e-14);
        // Composition: two half steps equal one full step.
        let (rh, vh) = p.propagate_rv(r0, v0, 617.25).unwrap();
        let (rf, _) = p.propagate_rv(rh, vh, 617.25).unwrap();
        assert!((rf - r1).norm() < 1e-12);
    }

    fn stm_fd(p: &UniversalTwoBody, r0: Vec3, v0: Vec3, dt: f64) -> Mat6 {
        let x0 = Vec6Arr::from_rv(r0, v0);
        let scales = [
            r0.norm(),
            r0.norm(),
            r0.norm(),
            v0.norm(),
            v0.norm(),
            v0.norm(),
        ];
        fd_jacobian6(&x0.0, &scales, 1e-4, |x| {
            let (r, v) = p
                .propagate_rv(Vec3::new(x[0], x[1], x[2]), Vec3::new(x[3], x[4], x[5]), dt)
                .unwrap();
            [r.0[0], r.0[1], r.0[2], v.0[0], v.0[1], v.0[2]]
        })
    }

    #[test]
    fn stm_matches_finite_differences_and_is_symplectic() {
        let mu = GM_SUN;
        for &(e, q, dt) in &[
            (0.5, 1.0, 365.25),
            (0.5, 1.0, -200.0),
            (0.999, 0.5, 150.0),
            (1.5, 1.2, 300.0),
            (1.5, 1.2, -50.0),
            (0.1, 2.0, 5.0),
        ] {
            let (r0, v0) = perihelion_state(mu, q, e, 0.3, 0.7, 1.1);
            // Start away from perihelion so r0.v0 != 0.
            let p = UniversalTwoBody::new(mu);
            let (r0, v0) = p.propagate_rv(r0, v0, 17.0).unwrap();
            let (_, _, phi) = p.propagate_rv_with_stm(r0, v0, dt).unwrap();
            let fd = stm_fd(&p, r0, v0, dt);
            let err = block_rel_err(&phi, &fd);
            assert!(err < 1e-8, "e={e} dt={dt} STM vs FD rel err {err:e}");
            let symp = symplectic_defect(&phi);
            assert!(symp < 1e-11, "e={e} dt={dt} symplectic defect {symp:e}");
        }
    }

    #[test]
    fn zero_dt_identity() {
        let p = UniversalTwoBody::new(GM_SUN);
        let (r0, v0) = perihelion_state(GM_SUN, 1.0, 0.2, 0.1, 0.2, 0.3);
        let (r, v, phi) = p.propagate_rv_with_stm(r0, v0, 0.0).unwrap();
        assert_eq!(r, r0);
        assert_eq!(v, v0);
        for i in 0..6 {
            for j in 0..6 {
                let id = if i == j { 1.0 } else { 0.0 };
                assert!((phi.0[i][j] - id).abs() < 1e-15);
            }
        }
    }
}
