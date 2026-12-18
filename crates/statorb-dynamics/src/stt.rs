//! Second-order State Transition Tensor (STT) propagation and Park & Scheeres (2006)
//! nonlinear Gaussian uncertainty transport.
//!
//! Integrates the coupled 168-component ODE system consisting of:
//! - 6D heliocentric Cartesian state `x = (r, v)` (AU, AU/day)
//! - 36D first-order State Transition Matrix (STM) `Phi_{ia} = dx_i / dx_{0,a}`
//! - 126D symmetric second-order State Transition Tensor (STT)
//!   `Psi_{iab} = d^2 x_i / (dx_{0,a} dx_{0,b})` for the 21 upper-triangular pairs `a <= b`
//!
//! Force model includes the central Sun and all active point-mass planetary perturbers
//! (direct + indirect heliocentric terms) using exact analytical 1st-order gravity gradients
//! `A_{ij} = da_i / dr_j` and 2nd-order gravitational tensors `T_{ijk} = d^2 a_i / (dr_j dr_k)`,
//! plus optional 1PN Schwarzschild relativistic correction with exact 1st- and 2nd-order
//! state derivatives when `force_cfg.relativity` is enabled. When `Body::Earth` is an active
//! perturber, Earth `J2` oblateness is included with its exact acceleration, gradient and
//! 2nd-order tensor (see [`earth_j2_accel_and_tensors`]), matching
//! [`crate::NBodyForceModel`] for close Earth encounters.
//!
//! Reference: Park, R. S. & Scheeres, D. J. (2006), "Nonlinear Mapping of Gaussian Statistics:
//! Theory and Applications to Spacecraft Trajectory Design", *JGCD* 29(6), 1367–1375.

#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

use serde::{Deserialize, Serialize};
use statorb_core::constants::{C_AU_DAY, GM_EARTH, GM_SUN};
use statorb_core::{CartesianElements, Epoch, Frame, Mat6, Result, StatOrbError, Vec3, Vec6};
use statorb_ephem::{Body, PlanetaryEphemeris};

use crate::forces::{J2_EARTH, R_EARTH_AU};
use crate::ForceConfig;

/// 3x3 row-major matrix alias for 1st-order acceleration partials.
pub type M3 = [[f64; 3]; 3];

/// 3x3x3 symmetric gravitational 2nd-order tensor `T[i][j][k] = d^2 a_i / (dr_j dr_k)`.
pub type T3 = [[[f64; 3]; 3]; 3];

const PAIR_COUNT: usize = 21;
const TOTAL_DIM: usize = 6 + 36 + 6 * PAIR_COUNT; // 168

/// Upper-triangular index pairs `(a, b)` with `0 <= a <= b < 6`.
const PAIRS: [(usize, usize); PAIR_COUNT] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 2),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 3),
    (3, 4),
    (3, 5),
    (4, 4),
    (4, 5),
    (5, 5),
];

/// Deuflhard step-number sequence for Gragg-Bulirsch-Stoer extrapolation.
const STEP_SEQUENCE: [usize; 8] = [2, 4, 6, 8, 10, 12, 14, 16];

/// Result of 2nd-order State Transition Tensor (STT) propagation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SttResult {
    /// Propagated nominal Cartesian state at target epoch.
    pub state: CartesianElements,
    /// First-order 6x6 State Transition Matrix `Phi_{ia} = dx_i / dx_{0,a}`.
    pub stm: Mat6,
    /// Second-order 6x6x6 State Transition Tensor `Psi_{iab} = d^2 x_i / (dx_{0,a} dx_{0,b})`,
    /// symmetric in `(a, b)`.
    pub stt: [[[f64; 6]; 6]; 6],
}

/// Analytical 2nd-order nonlinear Gaussian moments transported via STT (Park & Scheeres 2006).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NonlinearGaussianMoment {
    /// Analytical 2nd-order mean shift `delta_mu_i = 0.5 * sum_{a,b} Psi_{iab} P_{0,ab}`.
    pub mean_shift: Vec6,
    /// Propagated nonlinear mean state `x_nom + mean_shift`.
    pub mean_state: Vec6,
    /// Linearly propagated covariance `Phi P_0 Phi^T`.
    pub cov_linear: Mat6,
    /// Second-order STT-corrected covariance
    /// `P_1 = Phi P_0 Phi^T + 0.5 * sum_{a,b,c,d} Psi_{iab} Psi_{jcd} P_{0,ac} P_{0,bd}`.
    pub cov_stt: Mat6,
}

/// Compute exact point-mass gravitational acceleration `a(d) = -mu d / |d|^3`,
/// 1st-order gradient `A_{ij} = da_i / dr_j = (mu / d^5)(3 d_i d_j - d^2 delta_{ij})`,
/// and completely symmetric 2nd-order tensor
/// `T_{ijk} = d^2 a_i / (dr_j dr_k) = (3 mu / d^7)[d^2 (delta_{ij} d_k + delta_{ik} d_j + delta_{jk} d_i) - 5 d_i d_j d_k]`
/// for displacement `d = r - r_p`.
pub fn point_mass_accel_and_tensors(mu: f64, d: Vec3) -> Result<(Vec3, M3, T3)> {
    let d2 = d.norm_sq();
    if d2 <= 0.0 || !d2.is_finite() {
        return Err(StatOrbError::Singular(
            "singular zero or non-finite displacement in point-mass gravity tensor".into(),
        ));
    }
    let dn = d2.sqrt();
    let inv_d2 = 1.0 / d2;
    let inv_d3 = inv_d2 / dn;
    let inv_d5 = inv_d3 * inv_d2;
    let inv_d7 = inv_d5 * inv_d2;

    let a = d * (-mu * inv_d3);

    let c1 = mu * inv_d5;
    let mut grad = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let delta_ij = if i == j { d2 } else { 0.0 };
            grad[i][j] = c1 * (3.0 * d.0[i] * d.0[j] - delta_ij);
        }
    }

    let c2 = 3.0 * mu * inv_d7;
    let mut tens = [[[0.0; 3]; 3]; 3];
    for i in 0..3 {
        let di = d.0[i];
        for j in 0..3 {
            let dj = d.0[j];
            let dij = if i == j { d2 } else { 0.0 };
            for k in 0..3 {
                let dk = d.0[k];
                let dik = if i == k { d2 } else { 0.0 };
                let djk = if j == k { d2 } else { 0.0 };
                tens[i][j][k] = c2 * (dij * dk + dik * dj + djk * di - 5.0 * di * dj * dk);
            }
        }
    }

    Ok((a, grad, tens))
}

/// Compute heliocentric third-body gravitational acceleration (direct + indirect terms)
/// and exact 1st- and 2nd-order spatial tensors with respect to `r`.
///
/// The indirect term `-mu_k r_k / |r_k|^3` does not depend on `r`, so `A` and `T` come
/// solely from the direct displacement `d = r - r_k`.
pub fn third_body_accel_and_tensors(mu_k: f64, r: Vec3, rk: Vec3) -> Result<(Vec3, M3, T3)> {
    let rk2 = rk.norm_sq();
    if rk2 <= 0.0 || !rk2.is_finite() {
        return Err(StatOrbError::Singular(
            "singular zero or non-finite perturber position in third-body tensor".into(),
        ));
    }
    let (mut a, grad, tens) = point_mass_accel_and_tensors(mu_k, r - rk)?;
    let rkn = rk2.sqrt();
    a -= rk * (mu_k / (rk2 * rkn));
    Ok((a, grad, tens))
}

/// Exact Earth `J2` oblateness acceleration, 1st-order gradient and 2nd-order tensor with
/// respect to the small-body position, for geocentric displacement `d = r - r_earth`.
///
/// `pole` must be the Earth spin-axis unit vector expressed in the integration frame
/// (`Frame::rotate_vec3(Vec3::Z, Frame::Equatorial, frame)`); constants are shared with
/// [`crate::forces::earth_j2_acceleration_and_partials`] so both force models agree bit-for-bit
/// in the acceleration. With `c = -1.5 J2 GM_EARTH R_E^2`, `z = d . p`, `s = |d|`:
///
/// - `a_i = c [ d_i (1 - 5 z^2 / s^2) + 2 z p_i ] / s^5`
/// - `A_ij = c [ (s^-5 - 5 z^2 s^-7) delta_ij + (35 z^2 s^-9 - 5 s^-7) d_i d_j
///   - 10 z s^-7 (d_i p_j + p_i d_j) + 2 s^-5 p_i p_j ]`
/// - `T_ijk = c [ (35 z^2 s^-9 - 5 s^-7) Sym(delta d)_ijk + (35 s^-9 - 315 z^2 s^-11) d_i d_j d_k
///   - 10 z s^-7 Sym(delta p)_ijk - 10 s^-7 Sym(d p p)_ijk + 70 z s^-9 Sym(d d p)_ijk ]`
///
/// where `Sym` sums the three distinct index placements, so `T` is completely symmetric
/// (it is the third derivative of the `J2` potential). Returns zeros for `|d|^2 < 1e-16`,
/// matching the N-body force model.
pub fn earth_j2_accel_and_tensors(d: Vec3, pole: Vec3) -> (Vec3, M3, T3) {
    let s2 = d.norm_sq();
    if s2 < 1e-16 || !s2.is_finite() {
        return (Vec3::ZERO, [[0.0; 3]; 3], [[[0.0; 3]; 3]; 3]);
    }
    let s = s2.sqrt();
    let inv_s2 = 1.0 / s2;
    let inv_s5 = inv_s2 * inv_s2 / s;
    let inv_s7 = inv_s5 * inv_s2;
    let inv_s9 = inv_s7 * inv_s2;
    let inv_s11 = inv_s9 * inv_s2;
    let z = d.dot(pole);
    let z2 = z * z;
    let c = -1.5 * J2_EARTH * GM_EARTH * R_EARTH_AU * R_EARTH_AU;

    let a = (d * (1.0 - 5.0 * z2 * inv_s2) + pole * (2.0 * z)) * (c * inv_s5);

    let dv = d.0;
    let pv = pole.0;
    let delta = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };

    let g_delta = inv_s5 - 5.0 * z2 * inv_s7;
    let g_dd = 35.0 * z2 * inv_s9 - 5.0 * inv_s7;
    let g_dp = -10.0 * z * inv_s7;
    let g_pp = 2.0 * inv_s5;
    let mut grad = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            grad[i][j] = c
                * (g_delta * delta(i, j)
                    + g_dd * dv[i] * dv[j]
                    + g_dp * (dv[i] * pv[j] + pv[i] * dv[j])
                    + g_pp * pv[i] * pv[j]);
        }
    }

    // Coefficients of the five completely symmetric tensor structures.
    let t_delta_d = g_dd;
    let t_ddd = 35.0 * inv_s9 - 315.0 * z2 * inv_s11;
    let t_delta_p = -10.0 * z * inv_s7;
    let t_dpp = -10.0 * inv_s7;
    let t_ddp = 70.0 * z * inv_s9;
    let mut tens = [[[0.0; 3]; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            for k in j..3 {
                let sym_delta_d = delta(i, j) * dv[k] + delta(i, k) * dv[j] + delta(j, k) * dv[i];
                let sym_delta_p = delta(i, j) * pv[k] + delta(i, k) * pv[j] + delta(j, k) * pv[i];
                let sym_dpp = dv[i] * pv[j] * pv[k] + pv[i] * dv[j] * pv[k] + pv[i] * pv[j] * dv[k];
                let sym_ddp = dv[i] * dv[j] * pv[k] + dv[i] * pv[j] * dv[k] + pv[i] * dv[j] * dv[k];
                let val = c
                    * (t_delta_d * sym_delta_d
                        + t_ddd * dv[i] * dv[j] * dv[k]
                        + t_delta_p * sym_delta_p
                        + t_dpp * sym_dpp
                        + t_ddp * sym_ddp);
                // Fill all permutations of (i, j, k).
                tens[i][j][k] = val;
                tens[i][k][j] = val;
                tens[j][i][k] = val;
                tens[j][k][i] = val;
                tens[k][i][j] = val;
                tens[k][j][i] = val;
            }
        }
    }

    (a, grad, tens)
}

/// Compact 6-variable 2nd-order truncated Taylor jet used internally to compute exact
/// 1st- and 2nd-order `(r, v)` derivatives of the 1PN Schwarzschild relativistic term.
#[derive(Copy, Clone)]
struct GrJet {
    val: f64,
    g: [f64; 6],
    h: [[f64; 6]; 6],
}

impl GrJet {
    #[inline]
    fn variable(idx: usize, val: f64) -> Self {
        let mut g = [0.0; 6];
        if let Some(slot) = g.get_mut(idx) {
            *slot = 1.0;
        }
        Self {
            val,
            g,
            h: [[0.0; 6]; 6],
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut g = [0.0; 6];
        let mut h = [[0.0; 6]; 6];
        for i in 0..6 {
            g[i] = self.g[i] + rhs.g[i];
            for j in 0..6 {
                h[i][j] = self.h[i][j] + rhs.h[i][j];
            }
        }
        Self {
            val: self.val + rhs.val,
            g,
            h,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut g = [0.0; 6];
        let mut h = [[0.0; 6]; 6];
        for i in 0..6 {
            g[i] = self.g[i] - rhs.g[i];
            for j in 0..6 {
                h[i][j] = self.h[i][j] - rhs.h[i][j];
            }
        }
        Self {
            val: self.val - rhs.val,
            g,
            h,
        }
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        let mut g = [0.0; 6];
        let mut h = [[0.0; 6]; 6];
        for i in 0..6 {
            g[i] = self.g[i] * s;
            for j in 0..6 {
                h[i][j] = self.h[i][j] * s;
            }
        }
        Self {
            val: self.val * s,
            g,
            h,
        }
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut g = [0.0; 6];
        for i in 0..6 {
            g[i] = self.g[i] * rhs.val + self.val * rhs.g[i];
        }
        let mut h = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in i..6 {
                let hij = self.h[i][j] * rhs.val
                    + self.g[i] * rhs.g[j]
                    + self.g[j] * rhs.g[i]
                    + self.val * rhs.h[i][j];
                h[i][j] = hij;
                h[j][i] = hij;
            }
        }
        Self {
            val: self.val * rhs.val,
            g,
            h,
        }
    }

    #[inline]
    fn powf(self, p: f64) -> Self {
        let val = self.val.powf(p);
        let d1 = p * self.val.powf(p - 1.0);
        let d2 = p * (p - 1.0) * self.val.powf(p - 2.0);
        let mut g = [0.0; 6];
        for i in 0..6 {
            g[i] = d1 * self.g[i];
        }
        let mut h = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in i..6 {
                let hij = d1 * self.h[i][j] + d2 * self.g[i] * self.g[j];
                h[i][j] = hij;
                h[j][i] = hij;
            }
        }
        Self { val, g, h }
    }
}

/// Exact 1PN Schwarzschild relativistic acceleration, 1st partials `(da/dr, da/dv)`,
/// and 2nd partials `H[i][p][q] = d^2 a_i / (dx_p dx_q)` for `x = (r, v)`.
#[allow(clippy::type_complexity)]
fn gr_accel_and_tensors(mu: f64, r: Vec3, v: Vec3) -> (Vec3, M3, M3, [[[f64; 6]; 6]; 3]) {
    let rx = GrJet::variable(0, r.0[0]);
    let ry = GrJet::variable(1, r.0[1]);
    let rz = GrJet::variable(2, r.0[2]);
    let vx = GrJet::variable(3, v.0[0]);
    let vy = GrJet::variable(4, v.0[1]);
    let vz = GrJet::variable(5, v.0[2]);

    let r2 = rx.mul(rx).add(ry.mul(ry)).add(rz.mul(rz));
    let v2 = vx.mul(vx).add(vy.mul(vy)).add(vz.mul(vz));
    let rv = rx.mul(vx).add(ry.mul(vy)).add(rz.mul(vz));

    let inv_r3 = r2.powf(-1.5);
    let inv_r4 = r2.powf(-2.0);
    let s = inv_r4.scale(4.0 * mu).sub(v2.mul(inv_r3));
    let rv_coeff = rv.mul(inv_r3).scale(4.0);
    let k = mu / (C_AU_DAY * C_AU_DAY);

    let rj = [rx, ry, rz];
    let vj = [vx, vy, vz];
    let mut a = [0.0; 3];
    let mut dr = [[0.0; 3]; 3];
    let mut dv = [[0.0; 3]; 3];
    let mut hess = [[[0.0; 6]; 6]; 3];

    for i in 0..3 {
        let comp = s.mul(rj[i]).add(rv_coeff.mul(vj[i])).scale(k);
        a[i] = comp.val;
        for j in 0..3 {
            dr[i][j] = comp.g[j];
            dv[i][j] = comp.g[j + 3];
        }
        hess[i] = comp.h;
    }

    (Vec3(a), dr, dv, hess)
}

/// Add one position-only force contribution `(a, A, T)` into the running totals.
#[inline]
fn accumulate_tensors(a: &mut Vec3, grad: &mut M3, tens: &mut T3, ak: Vec3, gk: &M3, tk: &T3) {
    *a += ak;
    for i in 0..3 {
        for j in 0..3 {
            grad[i][j] += gk[i][j];
            for k in 0..3 {
                tens[i][j][k] += tk[i][j][k];
            }
        }
    }
}

/// Evaluate the 168-component STT variational RHS `dy/dt = f(t, y)`.
///
/// Returns the minimum relative perturber separation `min_k(|r - r_k| / max(|r|, 1e-3))`
/// encountered at this epoch so the adaptive integrator can bound the irreducible IEEE-754
/// floating-point cancellation floor of the `1 / d^7` gravitational tensor during ultra-close
/// planetary or lunar flybys.
fn eval_stt_rhs<E: PlanetaryEphemeris>(
    epoch: Epoch,
    frame: Frame,
    force_cfg: &ForceConfig,
    ephem: &E,
    ys: &[f64],
    dy: &mut [f64],
) -> Result<f64> {
    let r = Vec3::new(ys[0], ys[1], ys[2]);
    let v = Vec3::new(ys[3], ys[4], ys[5]);
    let r_scale = r.norm().max(1e-3);
    let mut d_min_rel = 1.0_f64;

    // dr/dt = v
    dy[0] = v.0[0];
    dy[1] = v.0[1];
    dy[2] = v.0[2];

    // Central Sun contribution
    let (mut a, mut grad_r, mut tens_r) = point_mass_accel_and_tensors(GM_SUN, r)?;

    // Active planetary perturbers
    for &body in &force_cfg.perturbers {
        if body == Body::Sun {
            continue;
        }
        let rk = ephem.body_state_heliocentric(body, epoch, frame)?.pos();
        let d_rel = (r - rk).norm() / r_scale;
        if d_rel < d_min_rel {
            d_min_rel = d_rel;
        }
        let (ak, gk, tk) = third_body_accel_and_tensors(body.gm_au3_day2(), r, rk)?;
        accumulate_tensors(&mut a, &mut grad_r, &mut tens_r, ak, &gk, &tk);
        if body == Body::Earth {
            // Earth J2 oblateness, identical constants and pole to `NBodyForceModel`.
            let pole = Frame::rotate_vec3(Vec3::Z, Frame::Equatorial, frame);
            let (aj, gj, tj) = earth_j2_accel_and_tensors(r - rk, pole);
            accumulate_tensors(&mut a, &mut grad_r, &mut tens_r, aj, &gj, &tj);
        }
    }

    if !force_cfg.relativity {
        dy[3] = a.0[0];
        dy[4] = a.0[1];
        dy[5] = a.0[2];

        // 1st-order STM:
        // dPhi^(r)_{i,c}/dt = Phi^(v)_{i,c}
        // dPhi^(v)_{i,c}/dt = sum_j A_{ij} Phi^(r)_{j,c}
        for c in 0..6 {
            let o = 6 + 6 * c;
            let pr0 = ys[o];
            let pr1 = ys[o + 1];
            let pr2 = ys[o + 2];
            for i in 0..3 {
                dy[o + i] = ys[o + 3 + i];
                dy[o + 3 + i] = grad_r[i][0] * pr0 + grad_r[i][1] * pr1 + grad_r[i][2] * pr2;
            }
        }

        // Precontract W[i][k][a] = sum_j T_{ijk} Phi^(r)_{j,a}
        let mut w = [[[0.0_f64; 6]; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                let t0 = tens_r[i][0][k];
                let t1 = tens_r[i][1][k];
                let t2 = tens_r[i][2][k];
                for a_idx in 0..6 {
                    let oa = 6 + 6 * a_idx;
                    w[i][k][a_idx] = t0 * ys[oa] + t1 * ys[oa + 1] + t2 * ys[oa + 2];
                }
            }
        }

        // 2nd-order STT for each unique pair (a <= b):
        // dPsi^(r)_{i,ab}/dt = Psi^(v)_{i,ab}
        // dPsi^(v)_{i,ab}/dt = sum_j A_{ij} Psi^(r)_{j,ab} + sum_{j,k} T_{ijk} Phi^(r)_{j,a} Phi^(r)_{k,b}
        for (p, &(a_idx, b_idx)) in PAIRS.iter().enumerate() {
            let op = 42 + 6 * p;
            let ob = 6 + 6 * b_idx;
            let psr0 = ys[op];
            let psr1 = ys[op + 1];
            let psr2 = ys[op + 2];
            let pb0 = ys[ob];
            let pb1 = ys[ob + 1];
            let pb2 = ys[ob + 2];
            for i in 0..3 {
                dy[op + i] = ys[op + 3 + i];
                let lin = grad_r[i][0] * psr0 + grad_r[i][1] * psr1 + grad_r[i][2] * psr2;
                let quad = w[i][0][a_idx] * pb0 + w[i][1][a_idx] * pb1 + w[i][2][a_idx] * pb2;
                dy[op + 3 + i] = lin + quad;
            }
        }
    } else {
        // Include exact 1PN Schwarzschild GR (velocity-dependent 1st & 2nd partials)
        let (a_gr, dr_gr, grad_v, mut hess6) = gr_accel_and_tensors(GM_SUN, r, v);
        a += a_gr;
        for i in 0..3 {
            for j in 0..3 {
                grad_r[i][j] += dr_gr[i][j];
                for k in 0..3 {
                    hess6[i][j][k] += tens_r[i][j][k];
                }
            }
        }

        dy[3] = a.0[0];
        dy[4] = a.0[1];
        dy[5] = a.0[2];

        for c in 0..6 {
            let o = 6 + 6 * c;
            for i in 0..3 {
                dy[o + i] = ys[o + 3 + i];
                dy[o + 3 + i] = grad_r[i][0] * ys[o]
                    + grad_r[i][1] * ys[o + 1]
                    + grad_r[i][2] * ys[o + 2]
                    + grad_v[i][0] * ys[o + 3]
                    + grad_v[i][1] * ys[o + 4]
                    + grad_v[i][2] * ys[o + 5];
            }
        }

        // Precontract W6[i][q][a] = sum_{p=0..6} H_{i,pq} Phi_{p,a}
        let mut w6 = [[[0.0_f64; 6]; 6]; 3];
        for i in 0..3 {
            for q in 0..6 {
                for a_idx in 0..6 {
                    let oa = 6 + 6 * a_idx;
                    let mut sum = 0.0;
                    for p in 0..6 {
                        sum += hess6[i][p][q] * ys[oa + p];
                    }
                    w6[i][q][a_idx] = sum;
                }
            }
        }

        for (p, &(a_idx, b_idx)) in PAIRS.iter().enumerate() {
            let op = 42 + 6 * p;
            let ob = 6 + 6 * b_idx;
            for i in 0..3 {
                dy[op + i] = ys[op + 3 + i];
                let lin = grad_r[i][0] * ys[op]
                    + grad_r[i][1] * ys[op + 1]
                    + grad_r[i][2] * ys[op + 2]
                    + grad_v[i][0] * ys[op + 3]
                    + grad_v[i][1] * ys[op + 4]
                    + grad_v[i][2] * ys[op + 5];
                let mut quad = 0.0;
                for q in 0..6 {
                    quad += w6[i][q][a_idx] * ys[ob + q];
                }
                dy[op + 3 + i] = lin + quad;
            }
        }
    }

    Ok(d_min_rel)
}

/// Build physically scaled component error floors for the 168-component STT state.
fn build_error_scales(state0: &CartesianElements) -> [f64; TOTAL_DIM] {
    let l0 = state0.pos.norm().max(1e-3);
    let v0 = state0.vel.norm().max(1e-4);
    let s6 = [l0, l0, l0, v0, v0, v0];

    let mut scale = [1.0; TOTAL_DIM];
    for i in 0..6 {
        scale[i] = 1e-2 * s6[i];
    }
    for a in 0..6 {
        for i in 0..6 {
            scale[6 + 6 * a + i] = 1e-2 * (s6[i] / s6[a]);
        }
    }
    for (p, &(a, b)) in PAIRS.iter().enumerate() {
        for i in 0..6 {
            scale[42 + 6 * p + i] = 1e-2 * (s6[i] / (s6[a] * s6[b]));
        }
    }
    scale
}

/// Dimensionally scaled max-norm error over all 168 components, respecting the
/// irreducible IEEE-754 cancellation floor of the `1/d^3` gradient and `1/d^7`
/// 2nd-order tensor when `d = r - r_k` is tiny compared to `|r|` during close flybys.
fn scaled_max_error(
    diff: &[f64],
    y0: &[f64],
    y1: &[f64],
    floor: &[f64],
    tol: f64,
    d_min_rel: f64,
) -> f64 {
    let eps_d = (4.0 * f64::EPSILON / d_min_rel.max(1e-12)).min(1e-4);
    let tol_state = tol.max(2.0 * eps_d);
    let tol_stm = tol.max(6.0 * eps_d);
    let tol_stt = tol.max(16.0 * eps_d);

    let mut worst = 0.0_f64;
    for i in 0..diff.len() {
        let d = diff[i].abs();
        if !d.is_finite() {
            return f64::INFINITY;
        }
        if d == 0.0 {
            continue;
        }
        let ti = if i < 6 {
            tol_state
        } else if i < 42 {
            tol_stm
        } else {
            tol_stt
        };
        let sc = ti * (floor[i] + y0[i].abs().max(y1[i].abs()));
        worst = worst.max(d / sc);
    }
    worst
}

/// Adaptive Gragg-Bulirsch-Stoer extrapolation integrator with compensated summation.
fn bs_integrate_stt<F>(
    tol: f64,
    t_end: f64,
    floor: &[f64; TOTAL_DIM],
    y: &mut [f64; TOTAL_DIM],
    mut deriv: F,
) -> Result<()>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<f64>,
{
    if t_end == 0.0 {
        return Ok(());
    }
    if !t_end.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "stt: non-finite propagation span".into(),
        ));
    }
    if tol <= 0.0 || !tol.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "stt: tolerance must be positive and finite".into(),
        ));
    }

    let dir = t_end.signum();
    let kmax = STEP_SEQUENCE.len();

    let mut yc = [0.0; TOTAL_DIM];
    let mut y0 = [0.0; TOTAL_DIM];
    let mut f0 = [0.0; TOTAL_DIM];
    let mut ytmp = [0.0; TOTAL_DIM];
    let mut ftmp = [0.0; TOTAL_DIM];
    let mut zprev = [0.0; TOTAL_DIM];
    let mut zcur = [0.0; TOTAL_DIM];
    let mut diff = [0.0; TOTAL_DIM];
    let mut table: Vec<Vec<[f64; TOTAL_DIM]>> =
        (0..kmax).map(|k| vec![[0.0; TOTAL_DIM]; k + 1]).collect();

    let mut t = 0.0_f64;
    let mut tc = 0.0_f64;
    let rn = (y[0] * y[0] + y[1] * y[1] + y[2] * y[2]).sqrt();
    let vn = (y[3] * y[3] + y[4] * y[4] + y[5] * y[5]).sqrt();
    let mut hstep = if rn > 0.0 && vn > 0.0 {
        (0.05 * rn / vn).min(t_end.abs())
    } else {
        0.01 * t_end.abs()
    } * dir;

    let mut steps = 0usize;
    let mut rejections = 0usize;
    let max_steps = 1_000_000usize;

    loop {
        let remaining = (t_end - t) - tc;
        let mut last = false;
        if hstep.abs() >= remaining.abs() * (1.0 - 1e-14) {
            hstep = remaining;
            last = true;
        }

        for i in 0..TOTAL_DIM {
            y0[i] = y[i] + yc[i];
        }
        let mut step_d_min_rel = deriv(t + tc, &y0, &mut f0)?;

        let mut accepted: Option<(usize, f64)> = None;
        let mut last_err = f64::INFINITY;

        for k in 0..kmax {
            let m = STEP_SEQUENCE[k];
            let h = hstep / (m as f64);

            // Gragg modified midpoint rule on increments relative to y0.
            for i in 0..TOTAL_DIM {
                zprev[i] = 0.0;
                zcur[i] = h * f0[i];
            }
            for s in 1..m {
                for i in 0..TOTAL_DIM {
                    ytmp[i] = y[i] + (yc[i] + zcur[i]);
                }
                let d_rel = deriv((t + (s as f64) * h) + tc, &ytmp, &mut ftmp)?;
                if d_rel < step_d_min_rel {
                    step_d_min_rel = d_rel;
                }
                for i in 0..TOTAL_DIM {
                    let znext = zprev[i] + 2.0 * h * ftmp[i];
                    zprev[i] = zcur[i];
                    zcur[i] = znext;
                }
            }
            for i in 0..TOTAL_DIM {
                ytmp[i] = y[i] + (yc[i] + zcur[i]);
            }
            let d_rel = deriv((t + hstep) + tc, &ytmp, &mut ftmp)?;
            if d_rel < step_d_min_rel {
                step_d_min_rel = d_rel;
            }
            {
                let row = &mut table[k][0];
                for i in 0..TOTAL_DIM {
                    row[i] = 0.5 * (zcur[i] + zprev[i] + h * ftmp[i]);
                }
            }

            // Aitken-Neville polynomial extrapolation in h^2.
            for j in 1..=k {
                let ratio = (STEP_SEQUENCE[k] as f64 / STEP_SEQUENCE[k - j] as f64).powi(2);
                let inv_denom = 1.0 / (ratio - 1.0);
                let (prev_rows, cur_rows) = table.split_at_mut(k);
                let prev = &prev_rows[k - 1][j - 1];
                let cur = &mut cur_rows[0];
                let (left, right) = cur.split_at_mut(j);
                let tjm1 = &left[j - 1];
                let tj = &mut right[0];
                for i in 0..TOTAL_DIM {
                    tj[i] = tjm1[i] + (tjm1[i] - prev[i]) * inv_denom;
                }
            }

            if k >= 1 {
                for i in 0..TOTAL_DIM {
                    diff[i] = table[k][k][i] - table[k][k - 1][i];
                    ytmp[i] = y0[i] + table[k][k][i];
                }
                let err = scaled_max_error(&diff, &y0, &ytmp, floor, tol, step_d_min_rel);
                if !err.is_finite() {
                    break;
                }
                last_err = err;
                if k >= 2 && err <= 1.0 {
                    accepted = Some((k, err));
                    break;
                }
            }
        }

        match accepted {
            None => {
                rejections += 1;
                if rejections > 10_000 {
                    return Err(StatOrbError::ConvergenceFailure(
                        "stt: too many step rejections".into(),
                    ));
                }
                let fac = if last_err.is_finite() {
                    (0.94 * (0.65 / last_err).powf(1.0 / ((2 * kmax - 1) as f64))).clamp(0.1, 0.5)
                } else {
                    0.25
                };
                hstep *= fac;
                if hstep.abs() < 1e-15 * t_end.abs().max(1.0) {
                    return Err(StatOrbError::ConvergenceFailure(
                        "stt: step size underflow".into(),
                    ));
                }
            }
            Some((k, err)) => {
                let inc = &table[k][k];
                for i in 0..TOTAL_DIM {
                    let yv = inc[i] + yc[i];
                    let tt = y[i] + yv;
                    yc[i] = yv - (tt - y[i]);
                    y[i] = tt;
                }
                let tv = hstep + tc;
                let tt = t + tv;
                tc = tv - (tt - t);
                t = tt;

                steps += 1;
                if last {
                    break;
                }
                if steps > max_steps {
                    return Err(StatOrbError::ConvergenceFailure(
                        "stt: exceeded maximum integration steps".into(),
                    ));
                }
                let mut fac = if err > 0.0 {
                    0.94 * (0.65 / err).powf(1.0 / ((2 * k + 1) as f64))
                } else {
                    4.0
                };
                fac = fac.clamp(0.2, 4.0);
                if k >= kmax - 1 {
                    fac = fac.min(0.7);
                } else if k <= 3 {
                    fac = fac.max(1.3);
                }
                hstep *= fac;
            }
        }
    }

    for i in 0..TOTAL_DIM {
        y[i] += yc[i];
    }
    Ok(())
}

/// Propagate a Cartesian state together with its exact 1st-order State Transition Matrix (STM)
/// and 2nd-order State Transition Tensor (STT) from `from` to `to`.
pub fn propagate_with_stt<E: PlanetaryEphemeris>(
    state0: &CartesianElements,
    from: Epoch,
    to: Epoch,
    force_cfg: &ForceConfig,
    ephem: &E,
    tol: f64,
) -> Result<SttResult> {
    let mut y = [0.0_f64; TOTAL_DIM];
    y[0] = state0.pos.0[0];
    y[1] = state0.pos.0[1];
    y[2] = state0.pos.0[2];
    y[3] = state0.vel.0[0];
    y[4] = state0.vel.0[1];
    y[5] = state0.vel.0[2];
    for c in 0..6 {
        y[6 + 6 * c + c] = 1.0;
    }

    let floor = build_error_scales(state0);
    let t_end = to.sub_days(from);
    let frame = state0.frame;

    bs_integrate_stt(tol, t_end, &floor, &mut y, |t, ys, dy| {
        eval_stt_rhs(from.add_days(t), frame, force_cfg, ephem, ys, dy)
    })?;

    let mut stm = [[0.0_f64; 6]; 6];
    for c in 0..6 {
        for i in 0..6 {
            stm[i][c] = y[6 + 6 * c + i];
        }
    }

    let mut stt = [[[0.0_f64; 6]; 6]; 6];
    for (p, &(a, b)) in PAIRS.iter().enumerate() {
        let op = 42 + 6 * p;
        for i in 0..6 {
            let val = y[op + i];
            stt[i][a][b] = val;
            stt[i][b][a] = val;
        }
    }

    Ok(SttResult {
        state: CartesianElements::new(
            Vec3::new(y[0], y[1], y[2]),
            Vec3::new(y[3], y[4], y[5]),
            frame,
        ),
        stm: Mat6(stm),
        stt,
    })
}

/// Evaluate the fast 2nd-order polynomial deviation map:
/// `dx_1 = Phi * dx_0 + 0.5 * Psi[dx_0, dx_0]`.
pub fn evaluate_stt_deviation(stt: &SttResult, dx0: Vec6) -> Vec6 {
    let mut out = [0.0_f64; 6];
    for i in 0..6 {
        let mut lin = 0.0;
        let mut quad = 0.0;
        for a in 0..6 {
            let xa = dx0.0[a];
            lin += stt.stm.0[i][a] * xa;
            let mut row_dot = 0.0;
            for b in 0..6 {
                row_dot += stt.stt[i][a][b] * dx0.0[b];
            }
            quad += xa * row_dot;
        }
        out[i] = lin + 0.5 * quad;
    }
    Vec6(out)
}

/// Analytically transport a zero-mean initial Gaussian uncertainty `cov0` through the
/// 2nd-order STT using Park & Scheeres (2006) exact moment equations:
///
/// - Mean shift: `delta_mu_i = 0.5 * sum_{a,b} Psi_{iab} P_{0,ab}`
/// - Linear covariance: `P_lin = Phi P_0 Phi^T`
/// - Second-order covariance:
///   `P_{1,ij} = P_{lin,ij} + 0.5 * sum_{a,b,c,d} Psi_{iab} Psi_{jcd} P_{0,ac} P_{0,bd}`
pub fn transport_gaussian_stt(stt: &SttResult, cov0: &Mat6) -> NonlinearGaussianMoment {
    // Symmetrize input covariance so matrix trace identities hold identically.
    let mut p0 = [[0.0_f64; 6]; 6];
    for a in 0..6 {
        for b in 0..6 {
            p0[a][b] = 0.5 * (cov0.0[a][b] + cov0.0[b][a]);
        }
    }

    // Linear covariance P_lin = Phi * P0 * Phi^T
    let lin_raw = stt.stm.mul_mat(Mat6(p0)).mul_mat(stt.stm.transpose());
    let mut cov_lin = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        for j in i..6 {
            let v = 0.5 * (lin_raw.0[i][j] + lin_raw.0[j][i]);
            cov_lin[i][j] = v;
            cov_lin[j][i] = v;
        }
    }

    // For each output coordinate i, form Q^(i) = Psi_i * P0 (6x6 matrix).
    // Then:
    //   delta_mu_i = 0.5 * tr(Q^(i))
    //   sum_{a,b,c,d} Psi_{iab} Psi_{jcd} P_{0,ac} P_{0,bd} = tr(Q^(i) * Q^(j))
    let mut q = [[[0.0_f64; 6]; 6]; 6];
    for i in 0..6 {
        for a in 0..6 {
            for c in 0..6 {
                let mut sum = 0.0;
                for b in 0..6 {
                    sum += stt.stt[i][a][b] * p0[b][c];
                }
                q[i][a][c] = sum;
            }
        }
    }

    let x_nom = stt.state.to_vec6();
    let mut mean_shift = [0.0_f64; 6];
    let mut mean_state = [0.0_f64; 6];
    for i in 0..6 {
        let mut tr = 0.0;
        for a in 0..6 {
            tr += q[i][a][a];
        }
        mean_shift[i] = 0.5 * tr;
        mean_state[i] = x_nom.0[i] + mean_shift[i];
    }

    let mut cov_stt = cov_lin;
    for i in 0..6 {
        for j in i..6 {
            let mut tr_ij = 0.0;
            for a in 0..6 {
                for c in 0..6 {
                    tr_ij += q[i][a][c] * q[j][c][a];
                }
            }
            let val = cov_lin[i][j] + 0.5 * tr_ij;
            cov_stt[i][j] = val;
            cov_stt[j][i] = val;
        }
    }

    NonlinearGaussianMoment {
        mean_shift: Vec6(mean_shift),
        mean_state: Vec6(mean_state),
        cov_linear: Mat6(cov_lin),
        cov_stt: Mat6(cov_stt),
    }
}
