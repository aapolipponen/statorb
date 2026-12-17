//! Heliocentric force models with exact analytical partial derivatives.
//!
//! Units: AU, days, AU^3/day^2.
//!
//! * Central (heliocentric Kepler) term `-mu r / r^3`.
//! * Third-body perturbations in the heliocentric (non-inertial) frame: the direct term
//!   pulling the small body toward the perturber and the indirect term arising from the
//!   Sun's own acceleration toward the perturber (e.g. Danby 1988, sect. 9.2; Murray &
//!   Dermott 1999, eq. 6.8).
//! * 1PN Schwarzschild correction for the Sun in harmonic (PPN, beta = gamma = 1)
//!   coordinates, test-particle limit (e.g. Moyer 2003, eq. 4-61 reduced to one body;
//!   Soffel 1989).
//! * Marsden, Sekanina & Yeomans (1973) symmetric non-gravitational acceleration with the
//!   water-ice sublimation law `g(r)`.

use serde::{Deserialize, Serialize};
use statorb_core::constants::{AU_KM, C_AU_DAY, GM_EARTH, GM_SUN};
use statorb_core::{Epoch, Frame, Mat3, Result, Vec3};
use statorb_ephem::{Body, PlanetaryEphemeris, SpkEphemeris};

use crate::{ForceConfig, ForceModel};

/// 3x3 row-major matrix as used by [`ForceModel`].
pub type M3 = [[f64; 3]; 3];

const Z3: M3 = [[0.0; 3]; 3];

#[inline]
fn outer(a: Vec3, b: Vec3) -> M3 {
    let mut m = Z3;
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a.0[i] * b.0[j];
        }
    }
    m
}

#[inline]
fn skew(a: Vec3) -> M3 {
    [
        [0.0, -a.0[2], a.0[1]],
        [a.0[2], 0.0, -a.0[0]],
        [-a.0[1], a.0[0], 0.0],
    ]
}

#[inline]
fn mm(a: &M3, b: &M3) -> M3 {
    let mut m = Z3;
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    m
}

#[inline]
fn axpy(acc: &mut M3, s: f64, b: &M3) {
    for i in 0..3 {
        for j in 0..3 {
            acc[i][j] += s * b[i][j];
        }
    }
}

#[inline]
fn eye_minus_outer(u: Vec3, k: f64) -> M3 {
    // I - k u u^T
    let mut m = outer(u, u);
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] *= -k;
        }
        m[i][i] += 1.0;
    }
    m
}

/// Central Kepler acceleration `-mu r / r^3` and its gradient `-mu/r^3 (I - 3 r_hat r_hat^T)`.
pub fn central_acceleration_and_partials(mu: f64, r: Vec3) -> (Vec3, M3) {
    let rn2 = r.norm_sq();
    let rn = rn2.sqrt();
    let inv3 = 1.0 / (rn2 * rn);
    let a = r * (-mu * inv3);
    let mut g = outer(r, r);
    let c = 3.0 * mu * inv3 / rn2;
    for i in 0..3 {
        for j in 0..3 {
            g[i][j] *= c;
        }
        g[i][i] -= mu * inv3;
    }
    (a, g)
}

/// Earth unnormalised zonal harmonic `J2` (dimensionless) used by every Earth-oblateness model.
pub const J2_EARTH: f64 = 1.082_626_68e-3;

/// Earth equatorial reference radius (AU) matching [`J2_EARTH`].
pub const R_EARTH_AU: f64 = 6_378.136_3 / AU_KM;

/// Earth J2 oblateness quadrupole acceleration & exact 3x3 gradient for close Earth flybys (< 0.05 AU).
/// `d = pos - r_earth`, `pole` = Earth north spin unit vector in integration frame.
pub fn earth_j2_acceleration_and_partials(pos: Vec3, r_earth: Vec3, pole: Vec3) -> (Vec3, M3) {
    let d = pos - r_earth;
    let r2 = d.norm_sq();
    if r2 < 1e-16 {
        return (Vec3::ZERO, Z3);
    }
    let r = r2.sqrt();
    let inv_r2 = 1.0 / r2;
    let inv_r5 = inv_r2 * inv_r2 / r;
    let zp = d.dot(pole);
    let zp2_r2 = zp * zp * inv_r2;
    let coeff = -1.5 * J2_EARTH * GM_EARTH * R_EARTH_AU * R_EARTH_AU;
    let s1 = 1.0 - 5.0 * zp2_r2;
    let a = (d * s1 + pole * (2.0 * zp)) * (coeff * inv_r5);

    // Exact da/dd for variational equations.
    let inv_r7 = inv_r5 * inv_r2;
    let dd = outer(d, d);
    let dp = outer(d, pole);
    let pd = outer(pole, d);
    let pp = outer(pole, pole);
    let mut g = Z3;
    for i in 0..3 {
        for j in 0..3 {
            let term_d = -5.0 * s1 * dd[i][j] * inv_r7
                + (10.0 * zp2_r2 * dd[i][j] * inv_r7 - 10.0 * zp * dp[i][j] * inv_r7);
            let term_p = -10.0 * zp * pd[i][j] * inv_r7 + 2.0 * pp[i][j] * inv_r5;
            g[i][j] = coeff * (term_d + term_p);
        }
        g[i][i] += coeff * s1 * inv_r5;
    }
    (a, g)
}

/// Heliocentric perturbation by a point mass `mu_k` at heliocentric position `rk`
/// (direct + indirect term) and its gradient with respect to the small-body position `r`.
/// The indirect term does not depend on `r`.
pub fn third_body_acceleration_and_partials(mu_k: f64, r: Vec3, rk: Vec3) -> (Vec3, M3) {
    let d = rk - r;
    let dn2 = d.norm_sq();
    let dn = dn2.sqrt();
    let inv_d3 = 1.0 / (dn2 * dn);
    let rkn = rk.norm();
    let a = mu_k * (d * inv_d3 - rk / (rkn * rkn * rkn));
    // d/dr [d/|d|^3] = -(I - 3 d d^T/|d|^2)/|d|^3
    let mut g = outer(d, d);
    let c = 3.0 * mu_k * inv_d3 / dn2;
    for i in 0..3 {
        for j in 0..3 {
            g[i][j] *= c;
        }
        g[i][i] -= mu_k * inv_d3;
    }
    (a, g)
}

/// 1PN Schwarzschild (Sun, PPN beta = gamma = 1) acceleration
/// `a = mu/(c^2 r^3) [ (4 mu / r - v^2) r + 4 (r.v) v ]`
/// with exact partials `(a, da/dr, da/dv)`.
pub fn gr_acceleration_and_partials(mu: f64, r: Vec3, v: Vec3) -> (Vec3, M3, M3) {
    let k = mu / (C_AU_DAY * C_AU_DAY);
    let rn2 = r.norm_sq();
    let rn = rn2.sqrt();
    let ir = 1.0 / rn;
    let ir3 = ir * ir * ir;
    let ir4 = ir3 * ir;
    let ir5 = ir4 * ir;
    let ir6 = ir5 * ir;
    let v2 = v.norm_sq();
    let rv = r.dot(v);
    let s = 4.0 * mu * ir4 - v2 * ir3;
    let a = k * (s * r + (4.0 * rv * ir3) * v);

    // da/dr = K [ s I + (-16 mu r^-6 + 3 v^2 r^-5) r r^T + 4 r^-3 v v^T - 12 (r.v) r^-5 v r^T ]
    let mut dr = outer(r, r);
    let c_rr = -16.0 * mu * ir6 + 3.0 * v2 * ir5;
    let vv = outer(v, v);
    let vr = outer(v, r);
    for i in 0..3 {
        for j in 0..3 {
            dr[i][j] = k * (c_rr * dr[i][j] + 4.0 * ir3 * vv[i][j] - 12.0 * rv * ir5 * vr[i][j]);
        }
        dr[i][i] += k * s;
    }
    // da/dv = K [ -2 r^-3 r v^T + 4 r^-3 ((r.v) I + v r^T) ]
    let rvt = outer(r, v);
    let mut dv = Z3;
    for i in 0..3 {
        for j in 0..3 {
            dv[i][j] = k * ir3 * (-2.0 * rvt[i][j] + 4.0 * vr[i][j]);
        }
        dv[i][i] += k * 4.0 * rv * ir3;
    }
    (a, dr, dv)
}

/// Marsden et al. (1973) water-ice sublimation law constants.
pub mod marsden {
    /// Normalisation so that `g(1 AU) = 1`.
    pub const ALPHA: f64 = 0.111_262_042_6;
    /// Scale distance (AU).
    pub const R0: f64 = 2.808;
    pub const M: f64 = 2.15;
    pub const N: f64 = 5.093;
    pub const K: f64 = 4.6142;
}

/// Radial scaling law `g(r)` for non-gravitational acceleration
/// `a = g(r) (A1 r_hat + A2 t_hat + A3 n_hat)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NonGravModel {
    /// Marsden, Sekanina & Yeomans (1973) water-ice sublimation law (comets).
    #[default]
    CometaryMarsden,
    /// Inverse-square law `g(r) = (1 AU / r)^2` (Yarkovsky / SRP for asteroids such as Bennu,
    /// Apophis, and 1I/'Oumuamua).
    YarkovskyInverseR2,
}

/// Marsden `g(r) = alpha (r/r0)^-m (1 + (r/r0)^n)^-k` and its derivative `dg/dr`.
pub fn marsden_g(r: f64) -> (f64, f64) {
    use marsden::*;
    let x = r / R0;
    let xn = x.powf(N);
    let g = ALPHA * x.powf(-M) * (1.0 + xn).powf(-K);
    let dg = g * (-M / r - K * N * xn / (r * (1.0 + xn)));
    (g, dg)
}

/// Non-gravitational radial scaling law `g(r)` and its radial derivative `dg/dr`
/// for the selected [`NonGravModel`].
pub fn nongrav_g(model: NonGravModel, r: f64) -> (f64, f64) {
    match model {
        NonGravModel::CometaryMarsden => marsden_g(r),
        NonGravModel::YarkovskyInverseR2 => {
            let inv_r = 1.0 / r;
            let inv_r2 = inv_r * inv_r;
            (inv_r2, -2.0 * inv_r2 * inv_r)
        }
    }
}

/// Exact 3x3 parameter partial matrix `da / d(A1, A2, A3)` (column `k` is `da / dA_{k+1}`)
/// for `a = g(r) (A1 r_hat + A2 t_hat + A3 n_hat)` under `model`.
pub fn nongrav_param_partials_model(model: NonGravModel, r: Vec3, v: Vec3) -> M3 {
    let rn = r.norm();
    if rn == 0.0 || !rn.is_finite() {
        return Z3;
    }
    let rh = r / rn;
    let (g, _) = nongrav_g(model, rn);
    let h = r.cross(v);
    let hn = h.norm();
    let (th, nh) = if hn > 0.0 && hn.is_finite() {
        let nh = h / hn;
        (nh.cross(rh), nh)
    } else {
        (Vec3::ZERO, Vec3::ZERO)
    };
    let mut m = Z3;
    for i in 0..3 {
        m[i][0] = g * rh.0[i];
        m[i][1] = g * th.0[i];
        m[i][2] = g * nh.0[i];
    }
    m
}

/// Non-gravitational acceleration `a = g(r) (A1 r_hat + A2 t_hat + A3 n_hat)` with
/// `n_hat = (r x v)/|r x v|`, `t_hat = n_hat x r_hat`, and exact partials `(a, da/dr, da/dv)`
/// for the selected [`NonGravModel`].
pub fn nongrav_acceleration_and_partials_model(
    model: NonGravModel,
    a1: f64,
    a2: f64,
    a3: f64,
    r: Vec3,
    v: Vec3,
) -> (Vec3, M3, M3) {
    let rn = r.norm();
    let rh = r / rn;
    let (g, dg) = nongrav_g(model, rn);
    let h = r.cross(v);
    let hn = h.norm();
    let drh_dr = {
        let mut m = eye_minus_outer(rh, 1.0);
        for row in m.iter_mut() {
            for x in row.iter_mut() {
                *x /= rn;
            }
        }
        m
    };
    if hn == 0.0 || (a2 == 0.0 && a3 == 0.0) {
        // Purely radial (or rectilinear) case.
        let a = (g * a1) * rh;
        let mut dr = outer(rh * a1, rh * dg);
        axpy(&mut dr, g * a1, &drh_dr);
        return (a, dr, Z3);
    }
    let nh = h / hn;
    let th = nh.cross(rh);
    let w = a1 * rh + a2 * th + a3 * nh;
    let a = g * w;
    // dn_hat/dh = (I - n n^T)/|h|; dh/dr = -[v]x, dh/dv = [r]x
    let mut dn_dh = eye_minus_outer(nh, 1.0);
    for row in dn_dh.iter_mut() {
        for x in row.iter_mut() {
            *x /= hn;
        }
    }
    let mut neg_skew_v = skew(v);
    for row in neg_skew_v.iter_mut() {
        for x in row.iter_mut() {
            *x = -*x;
        }
    }
    let dn_dr = mm(&dn_dh, &neg_skew_v);
    let dn_dv = mm(&dn_dh, &skew(r));
    // t_hat = n_hat x r_hat => dt = [n]x dr_hat - [r_hat]x dn
    let sk_n = skew(nh);
    let sk_rh = skew(rh);
    let mut dt_dr = mm(&sk_n, &drh_dr);
    axpy(&mut dt_dr, -1.0, &mm(&sk_rh, &dn_dr));
    let mut dt_dv = Z3;
    axpy(&mut dt_dv, -1.0, &mm(&sk_rh, &dn_dv));

    let mut dr = outer(w, rh * dg);
    axpy(&mut dr, g * a1, &drh_dr);
    axpy(&mut dr, g * a2, &dt_dr);
    axpy(&mut dr, g * a3, &dn_dr);
    let mut dv = Z3;
    axpy(&mut dv, g * a2, &dt_dv);
    axpy(&mut dv, g * a3, &dn_dv);
    (a, dr, dv)
}

/// Marsden et al. (1973) non-gravitational acceleration
/// `a = g(r) (A1 r_hat + A2 t_hat + A3 n_hat)` with `n_hat = (r x v)/|r x v|`,
/// `t_hat = n_hat x r_hat`, and exact partials `(a, da/dr, da/dv)`.
pub fn nongrav_acceleration_and_partials(
    a1: f64,
    a2: f64,
    a3: f64,
    r: Vec3,
    v: Vec3,
) -> (Vec3, M3, M3) {
    nongrav_acceleration_and_partials_model(NonGravModel::CometaryMarsden, a1, a2, a3, r, v)
}

/// Additional massive perturber not covered by [`Body`] (e.g. a large asteroid).
pub trait MassivePerturber: Send + Sync {
    /// GM in AU^3/day^2.
    fn gm(&self) -> f64;
    /// Heliocentric position (AU) at `epoch` in `frame`.
    fn heliocentric_position(&self, epoch: Epoch, frame: Frame) -> Result<Vec3>;
}

/// Specification of a massive main-belt asteroid perturber (NAIF SPK id, name, and GM in AU^3/day^2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsteroidMassSpec {
    pub naif_id: i32,
    pub name: &'static str,
    pub gm_au3_day2: f64,
}

/// The 16 massive main-belt asteroid perturbers from JPL DE440/DE441 (`sb441-n16.bsp`;
/// Farnocchia 2021, JPL IOM 392R-21-005; Park et al. 2021), with GM values in AU^3/day^2.
pub const JPL_DE440_ASTEROIDS_16: [AsteroidMassSpec; 16] = [
    AsteroidMassSpec {
        naif_id: 2_000_001,
        name: "Ceres",
        gm_au3_day2: 1.396_451_812_3e-13,
    },
    AsteroidMassSpec {
        naif_id: 2_000_002,
        name: "Pallas",
        gm_au3_day2: 3.047_114_633_0e-14,
    },
    AsteroidMassSpec {
        naif_id: 2_000_003,
        name: "Juno",
        gm_au3_day2: 4.282_343_967_8e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_004,
        name: "Vesta",
        gm_au3_day2: 3.854_800_022_5e-14,
    },
    AsteroidMassSpec {
        naif_id: 2_000_007,
        name: "Iris",
        gm_au3_day2: 2.541_601_497_4e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_010,
        name: "Hygiea",
        gm_au3_day2: 1.254_253_076_2e-14,
    },
    AsteroidMassSpec {
        naif_id: 2_000_015,
        name: "Eunomia",
        gm_au3_day2: 4.510_779_905_0e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_016,
        name: "Psyche",
        gm_au3_day2: 3.544_500_284_2e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_031,
        name: "Euphrosyne",
        gm_au3_day2: 2.406_713_172_4e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_052,
        name: "Europa",
        gm_au3_day2: 5.982_431_526_5e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_065,
        name: "Cybele",
        gm_au3_day2: 2.091_714_626_7e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_087,
        name: "Sylvia",
        gm_au3_day2: 4.834_613_658_9e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_088,
        name: "Thisbe",
        gm_au3_day2: 2.652_941_720_9e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_107,
        name: "Camilla",
        gm_au3_day2: 3.219_228_913_9e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_511,
        name: "Davida",
        gm_au3_day2: 8.683_543_752_1e-15,
    },
    AsteroidMassSpec {
        naif_id: 2_000_704,
        name: "Interamnia",
        gm_au3_day2: 6.310_919_666_1e-15,
    },
];

/// Massive asteroid perturber backed by an [`SpkEphemeris`] kernel (e.g. `sb441-n16.bsp`).
pub struct SpkAsteroidPerturber<'a> {
    pub spk: &'a SpkEphemeris,
    pub spec: AsteroidMassSpec,
}

impl MassivePerturber for SpkAsteroidPerturber<'_> {
    fn gm(&self) -> f64 {
        self.spec.gm_au3_day2
    }

    fn heliocentric_position(&self, epoch: Epoch, frame: Frame) -> Result<Vec3> {
        Ok(self
            .spk
            .naif_state_heliocentric(self.spec.naif_id, epoch, frame)?
            .pos())
    }
}

/// Build [`SpkAsteroidPerturber`] entries for every asteroid in [`JPL_DE440_ASTEROIDS_16`]
/// present in `spk`.
pub fn de440_asteroids_from_spk(spk: &SpkEphemeris) -> Vec<SpkAsteroidPerturber<'_>> {
    JPL_DE440_ASTEROIDS_16
        .iter()
        .copied()
        .filter(|spec| spk.has_body(spec.naif_id))
        .map(|spec| SpkAsteroidPerturber { spk, spec })
        .collect()
}

/// Heliocentric N-body force model: Sun + planets (direct & indirect), optional massive
/// asteroids, optional 1PN relativity and optional Marsden non-gravitational forces.
///
/// The integration frame is `frame`: positions/velocities passed to the model and the
/// perturber positions requested from the ephemeris are all expressed in it.
pub struct NBodyForceModel<'a> {
    pub ephem: &'a dyn PlanetaryEphemeris,
    pub config: ForceConfig,
    pub mu_sun: f64,
    pub frame: Frame,
    pub asteroids: Vec<&'a dyn MassivePerturber>,
}

impl<'a> NBodyForceModel<'a> {
    /// New model with `mu_sun = GM_SUN` and no asteroid perturbers.
    pub fn new(ephem: &'a dyn PlanetaryEphemeris, config: ForceConfig, frame: Frame) -> Self {
        Self {
            ephem,
            config,
            mu_sun: GM_SUN,
            frame,
            asteroids: Vec::new(),
        }
    }

    pub fn with_mu_sun(mut self, mu_sun: f64) -> Self {
        self.mu_sun = mu_sun;
        self
    }

    pub fn with_asteroids(mut self, asteroids: Vec<&'a dyn MassivePerturber>) -> Self {
        self.asteroids = asteroids;
        self
    }

    fn has_nongrav(&self) -> bool {
        self.config.non_grav_a1 != 0.0
            || self.config.non_grav_a2 != 0.0
            || self.config.non_grav_a3 != 0.0
    }

    /// Exact 3x3 parameter partial matrix `da / d(A1, A2, A3)` (column `k` is `da / dA_{k+1}`)
    /// for the configured [`NonGravModel`].
    pub fn non_grav_param_partials(&self, pos: Vec3, vel: Vec3) -> M3 {
        nongrav_param_partials_model(self.config.non_grav_model, pos, vel)
    }

    fn eval(&self, epoch: Epoch, pos: Vec3, vel: Vec3) -> Result<(Vec3, M3, M3)> {
        let (mut a, mut dr) = central_acceleration_and_partials(self.mu_sun, pos);
        let mut dv = Z3;
        for &body in &self.config.perturbers {
            if body == Body::Sun {
                continue;
            }
            let rk = self
                .ephem
                .body_state_heliocentric(body, epoch, self.frame)?
                .pos();
            let (ak, gk) = third_body_acceleration_and_partials(body.gm_au3_day2(), pos, rk);
            a += ak;
            axpy(&mut dr, 1.0, &gk);
            if body == Body::Earth {
                let pole = Frame::rotate_vec3(Vec3::Z, Frame::Equatorial, self.frame);
                let (aj2, gj2) = earth_j2_acceleration_and_partials(pos, rk, pole);
                a += aj2;
                axpy(&mut dr, 1.0, &gj2);
            }
        }
        for ast in &self.asteroids {
            let rk = ast.heliocentric_position(epoch, self.frame)?;
            let (ak, gk) = third_body_acceleration_and_partials(ast.gm(), pos, rk);
            a += ak;
            axpy(&mut dr, 1.0, &gk);
        }
        if self.config.relativity {
            let (ag, gr, gv) = gr_acceleration_and_partials(self.mu_sun, pos, vel);
            a += ag;
            axpy(&mut dr, 1.0, &gr);
            axpy(&mut dv, 1.0, &gv);
        }
        if self.has_nongrav() {
            let c = &self.config;
            let (an, nr, nv) = nongrav_acceleration_and_partials_model(
                c.non_grav_model,
                c.non_grav_a1,
                c.non_grav_a2,
                c.non_grav_a3,
                pos,
                vel,
            );
            a += an;
            axpy(&mut dr, 1.0, &nr);
            axpy(&mut dv, 1.0, &nv);
        }
        Ok((a, dr, dv))
    }
}

impl ForceModel for NBodyForceModel<'_> {
    fn acceleration(&self, epoch: Epoch, pos: Vec3, vel: Vec3) -> Result<Vec3> {
        let mut a = pos * (-self.mu_sun / (pos.norm_sq() * pos.norm()));
        for &body in &self.config.perturbers {
            if body == Body::Sun {
                continue;
            }
            let rk = self
                .ephem
                .body_state_heliocentric(body, epoch, self.frame)?
                .pos();
            let d = rk - pos;
            let dn = d.norm();
            let rkn = rk.norm();
            a += body.gm_au3_day2() * (d / (dn * dn * dn) - rk / (rkn * rkn * rkn));
            if body == Body::Earth {
                let pole = Frame::rotate_vec3(Vec3::Z, Frame::Equatorial, self.frame);
                let (aj2, _) = earth_j2_acceleration_and_partials(pos, rk, pole);
                a += aj2;
            }
        }
        for ast in &self.asteroids {
            let rk = ast.heliocentric_position(epoch, self.frame)?;
            let d = rk - pos;
            let dn = d.norm();
            let rkn = rk.norm();
            a += ast.gm() * (d / (dn * dn * dn) - rk / (rkn * rkn * rkn));
        }
        if self.config.relativity {
            a += gr_acceleration_and_partials(self.mu_sun, pos, vel).0;
        }
        if self.has_nongrav() {
            let c = &self.config;
            a += nongrav_acceleration_and_partials_model(
                c.non_grav_model,
                c.non_grav_a1,
                c.non_grav_a2,
                c.non_grav_a3,
                pos,
                vel,
            )
            .0;
        }
        Ok(a)
    }

    fn acceleration_and_partials(
        &self,
        epoch: Epoch,
        pos: Vec3,
        vel: Vec3,
    ) -> Result<(Vec3, M3, M3)> {
        self.eval(epoch, pos, vel)
    }

    fn accel_and_param_partials(
        &self,
        epoch: Epoch,
        pos: Vec3,
        vel: Vec3,
    ) -> Result<(Vec3, Mat3, Mat3, M3)> {
        let (a, dr, dv) = self.eval(epoch, pos, vel)?;
        let dp = self.non_grav_param_partials(pos, vel);
        Ok((a, Mat3(dr), Mat3(dv), dp))
    }
}

/// Pure heliocentric Kepler force `-mu r / r^3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBodyForceModel {
    pub mu: f64,
}

impl ForceModel for TwoBodyForceModel {
    fn acceleration(&self, _epoch: Epoch, pos: Vec3, _vel: Vec3) -> Result<Vec3> {
        Ok(pos * (-self.mu / (pos.norm_sq() * pos.norm())))
    }

    fn acceleration_and_partials(
        &self,
        _epoch: Epoch,
        pos: Vec3,
        _vel: Vec3,
    ) -> Result<(Vec3, M3, M3)> {
        let (a, g) = central_acceleration_and_partials(self.mu, pos);
        Ok((a, g, Z3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::CircularEphemeris;

    /// 5-point central-difference Jacobians (da/dr, da/dv) of `f`.
    fn fd_partials(f: &dyn Fn(Vec3, Vec3) -> Vec3, r: Vec3, v: Vec3) -> (M3, M3) {
        fd_partials_steps(f, r, v, 1e-4, 1e-4)
    }

    fn fd_partials_steps(
        f: &dyn Fn(Vec3, Vec3) -> Vec3,
        r: Vec3,
        v: Vec3,
        rel_r: f64,
        rel_v: f64,
    ) -> (M3, M3) {
        let hr = rel_r * r.norm();
        let hv = rel_v * v.norm();
        let mut dr = Z3;
        let mut dv = Z3;
        for j in 0..3 {
            for (which, h) in [(0usize, hr), (1, hv)] {
                let ev = |s: f64| {
                    let mut rr = r;
                    let mut vv = v;
                    if which == 0 {
                        rr.0[j] += s * h;
                    } else {
                        vv.0[j] += s * h;
                    }
                    f(rr, vv)
                };
                let (p1, m1, p2, m2) = (ev(1.0), ev(-1.0), ev(2.0), ev(-2.0));
                for i in 0..3 {
                    let d = (8.0 * (p1.0[i] - m1.0[i]) - (p2.0[i] - m2.0[i])) / (12.0 * h);
                    if which == 0 {
                        dr[i][j] = d;
                    } else {
                        dv[i][j] = d;
                    }
                }
            }
        }
        (dr, dv)
    }

    fn rel_err(a: &M3, b: &M3) -> f64 {
        let mut scale: f64 = 0.0;
        let mut err: f64 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                scale = scale.max(b[i][j].abs());
                err = err.max((a[i][j] - b[i][j]).abs());
            }
        }
        if scale == 0.0 {
            err
        } else {
            err / scale
        }
    }

    fn test_states() -> Vec<(Vec3, Vec3)> {
        vec![
            (Vec3::new(1.1, -0.4, 0.2), Vec3::new(0.004, 0.015, -0.002)),
            (
                Vec3::new(-2.7, 0.9, -0.6),
                Vec3::new(-0.003, -0.009, 0.0025),
            ),
            (Vec3::new(0.35, 0.1, 0.05), Vec3::new(-0.01, 0.03, 0.006)),
        ]
    }

    #[test]
    fn gr_partials_match_finite_differences() {
        for (r, v) in test_states() {
            let (_, dr, dv) = gr_acceleration_and_partials(GM_SUN, r, v);
            let f = |rr: Vec3, vv: Vec3| gr_acceleration_and_partials(GM_SUN, rr, vv).0;
            let (fr, fv) = fd_partials(&f, r, v);
            assert!(rel_err(&dr, &fr) < 1e-8, "GR da/dr {:e}", rel_err(&dr, &fr));
            assert!(rel_err(&dv, &fv) < 1e-8, "GR da/dv {:e}", rel_err(&dv, &fv));
        }
    }

    #[test]
    fn gr_magnitude_is_sensible() {
        // Mercury-like orbit: GR/Newton ~ 3 v^2 / c^2 ~ 1e-7.
        let r = Vec3::new(0.387, 0.0, 0.0);
        let v = Vec3::new(0.0, (GM_SUN / 0.387).sqrt(), 0.0);
        let (a, _, _) = gr_acceleration_and_partials(GM_SUN, r, v);
        let ratio = a.norm() / (GM_SUN / (0.387 * 0.387));
        assert!(ratio > 5e-8 && ratio < 2e-7, "{ratio:e}");
        // Points outward (repulsive correction for a circular orbit: 4mu/r - v^2 = 3 v^2 > 0).
        assert!(a.0[0] > 0.0);
    }

    #[test]
    fn nongrav_partials_match_finite_differences() {
        for model in [
            NonGravModel::CometaryMarsden,
            NonGravModel::YarkovskyInverseR2,
        ] {
            for (r, v) in test_states() {
                let (a1, a2, a3) = (2.3e-8, -1.1e-9, 4.0e-10);
                let (_, dr, dv) = nongrav_acceleration_and_partials_model(model, a1, a2, a3, r, v);
                let f = |rr: Vec3, vv: Vec3| {
                    nongrav_acceleration_and_partials_model(model, a1, a2, a3, rr, vv).0
                };
                let (fr, fv) = fd_partials(&f, r, v);
                assert!(
                    rel_err(&dr, &fr) < 1e-8,
                    "{model:?} NG da/dr {:e}",
                    rel_err(&dr, &fr)
                );
                assert!(
                    rel_err(&dv, &fv) < 1e-8,
                    "{model:?} NG da/dv {:e}",
                    rel_err(&dv, &fv)
                );

                // Parameter partials da/d(A1, A2, A3)
                let dp = nongrav_param_partials_model(model, r, v);
                let h = 1e-9;
                let mut fd_dp = Z3;
                for k in 0..3 {
                    let mut ap = [a1, a2, a3];
                    let mut am = [a1, a2, a3];
                    ap[k] += h;
                    am[k] -= h;
                    let vp =
                        nongrav_acceleration_and_partials_model(model, ap[0], ap[1], ap[2], r, v).0;
                    let vm =
                        nongrav_acceleration_and_partials_model(model, am[0], am[1], am[2], r, v).0;
                    let d = (vp - vm) / (2.0 * h);
                    for i in 0..3 {
                        fd_dp[i][k] = d.0[i];
                    }
                }
                assert!(
                    rel_err(&dp, &fd_dp) < 1e-8,
                    "{model:?} NG da/dA {:e}",
                    rel_err(&dp, &fd_dp)
                );
            }
        }
        let (g1, _) = marsden_g(1.0);
        assert!((g1 - 1.0).abs() < 1e-6, "g(1 AU) = {g1}");
        let (gy, dgy) = nongrav_g(NonGravModel::YarkovskyInverseR2, 2.0);
        assert!((gy - 0.25).abs() < 1e-15);
        assert!((dgy + 0.25).abs() < 1e-15);
    }

    #[test]
    fn nbody_partials_match_finite_differences() {
        let eph = CircularEphemeris {
            bodies: vec![
                (Body::Jupiter, 5.2, 0.4),
                (Body::Saturn, 9.5, 2.0),
                (Body::Earth, 1.0, 1.3),
            ],
            mu: GM_SUN,
        };
        let cfg = ForceConfig {
            perturbers: vec![Body::Jupiter, Body::Saturn, Body::Earth],
            relativity: true,
            non_grav_a1: 1e-8,
            non_grav_a2: 3e-9,
            non_grav_a3: -2e-10,
            non_grav_model: NonGravModel::CometaryMarsden,
        };
        let model = NBodyForceModel::new(&eph, cfg, Frame::Ecliptic);
        let epoch = Epoch::J2000.add_days(123.4);
        for (r, v) in test_states()
            .into_iter()
            .chain([(Vec3::new(4.9, 2.4, 0.1), Vec3::new(-0.003, 0.006, 0.0))])
        {
            let (a, dr, dv) = model.acceleration_and_partials(epoch, r, v).unwrap();
            let a2 = model.acceleration(epoch, r, v).unwrap();
            assert!((a - a2).norm() <= 1e-15 * a.norm());
            let f = |rr: Vec3, vv: Vec3| model.acceleration(epoch, rr, vv).unwrap();
            let (fr, _) = fd_partials(&f, r, v);
            assert!(
                rel_err(&dr, &fr) < 1e-8,
                "N-body da/dr {:e}",
                rel_err(&dr, &fr)
            );
            let (_, fv) = fd_partials_steps(&f, r, v, 1e-4, 1e-2);
            // da/dv (~1e-9..1e-7) is ~1e-5 of |a|, so a finite difference of the full model is
            // limited by roundoff in |a| to ~1e-6 relative; the GR and non-gravitational
            // pieces are checked individually to 1e-8 above, and the model's da/dv must be
            // exactly their sum.
            assert!(
                rel_err(&dv, &fv) < 1e-5,
                "N-body da/dv {:e}",
                rel_err(&dv, &fv)
            );
            let c = &model.config;
            let (_, _, gv) = gr_acceleration_and_partials(GM_SUN, r, v);
            let (_, _, nv) = nongrav_acceleration_and_partials(
                c.non_grav_a1,
                c.non_grav_a2,
                c.non_grav_a3,
                r,
                v,
            );
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (dv[i][j] - (gv[i][j] + nv[i][j])).abs()
                            <= 1e-15 * (gv[i][j].abs() + nv[i][j].abs())
                    );
                }
            }
        }
        // GR contribution alone, via the model, on its own scale.
        let mut cfg_nogr = model.config.clone();
        cfg_nogr.relativity = false;
        let model_nogr = NBodyForceModel::new(&eph, cfg_nogr, Frame::Ecliptic);
        let (r, v) = test_states()[2];
        let (_, dr1, dv1) = model.acceleration_and_partials(epoch, r, v).unwrap();
        let (_, dr0, dv0) = model_nogr.acceleration_and_partials(epoch, r, v).unwrap();
        let (_, gr, gv) = gr_acceleration_and_partials(GM_SUN, r, v);
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    ((dr1[i][j] - dr0[i][j]) - gr[i][j]).abs() < 1e-6 * gr[i][j].abs().max(1e-12)
                );
                assert!(
                    ((dv1[i][j] - dv0[i][j]) - gv[i][j]).abs() < 1e-6 * gv[i][j].abs().max(1e-12)
                );
            }
        }
    }

    #[test]
    fn two_body_model_matches_central() {
        let m = TwoBodyForceModel { mu: GM_SUN };
        let r = Vec3::new(1.0, 0.5, -0.2);
        let (a, dr, dv) = m
            .acceleration_and_partials(Epoch::J2000, r, Vec3::ZERO)
            .unwrap();
        let f = |rr: Vec3, vv: Vec3| m.acceleration(Epoch::J2000, rr, vv).unwrap();
        let (fr, _) = fd_partials(&f, r, Vec3::new(0.01, 0.01, 0.01));
        assert!(rel_err(&dr, &fr) < 1e-8);
        assert_eq!(dv, Z3);
        assert!((a.norm() - GM_SUN / r.norm_sq()).abs() < 1e-18);
    }

    /// Build a minimal little-endian DAF/SPK Type 2 binary kernel with constant-position bodies.
    fn build_const_type2_spk(bodies: &[(i32, [f64; 3])], half_span_days: f64) -> Vec<u8> {
        const RECORD_BYTES: usize = 1024;
        let radius = half_span_days * statorb_core::constants::DAY_SEC;
        let init = -radius;
        let intlen = 2.0 * radius;
        let rsize = 8usize; // [mid, radius, x0, x1, y0, y1, z0, z1]

        let mut data = Vec::new();
        let mut summaries = Vec::new();
        let mut addr = 3 * 128 + 1;
        for &(target, pos_au) in bodies {
            let start = addr;
            let rec = [
                0.0,
                radius,
                pos_au[0] * AU_KM,
                0.0,
                pos_au[1] * AU_KM,
                0.0,
                pos_au[2] * AU_KM,
                0.0,
            ];
            for x in rec {
                data.extend_from_slice(&x.to_le_bytes());
            }
            for x in [init, intlen, rsize as f64, 1.0] {
                data.extend_from_slice(&x.to_le_bytes());
            }
            addr += rsize + 4;
            summaries.push((
                init,
                init + intlen,
                [target, 0, 1, 2, start as i32, addr as i32 - 1],
            ));
        }

        let mut file = Vec::new();
        file.extend_from_slice(b"DAF/SPK ");
        file.extend_from_slice(&2i32.to_le_bytes());
        file.extend_from_slice(&6i32.to_le_bytes());
        file.extend_from_slice(&[b' '; 60]);
        file.extend_from_slice(&2i32.to_le_bytes()); // FWARD
        file.extend_from_slice(&2i32.to_le_bytes()); // BWARD
        file.extend_from_slice(&(addr as i32).to_le_bytes()); // FREE
        file.extend_from_slice(b"LTL-IEEE");
        file.resize(RECORD_BYTES, 0);

        file.extend_from_slice(&0.0f64.to_le_bytes());
        file.extend_from_slice(&0.0f64.to_le_bytes());
        file.extend_from_slice(&(summaries.len() as f64).to_le_bytes());
        for (a, b, ints) in &summaries {
            file.extend_from_slice(&a.to_le_bytes());
            file.extend_from_slice(&b.to_le_bytes());
            for &i in ints {
                file.extend_from_slice(&i.to_le_bytes());
            }
        }
        file.resize(2 * RECORD_BYTES, 0);
        file.resize(3 * RECORD_BYTES, b' ');
        file.extend_from_slice(&data);
        file
    }

    #[test]
    fn spk_ceres_perturber_deflects_test_particle() {
        let ceres_pos = [2.75, 0.0, 0.0];
        let bytes = build_const_type2_spk(&[(10, [0.0, 0.0, 0.0]), (2_000_001, ceres_pos)], 100.0);
        let spk = SpkEphemeris::from_bytes(bytes).unwrap();

        let pert = de440_asteroids_from_spk(&spk);
        assert_eq!(pert.len(), 1);
        assert_eq!(pert[0].spec.naif_id, 2_000_001);
        assert_eq!(pert[0].spec.name, "Ceres");

        let cfg = ForceConfig {
            perturbers: Vec::new(),
            relativity: false,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
            non_grav_model: NonGravModel::CometaryMarsden,
        };
        let ast_refs: Vec<&dyn MassivePerturber> =
            pert.iter().map(|p| p as &dyn MassivePerturber).collect();
        let model_with =
            NBodyForceModel::new(&spk, cfg.clone(), Frame::Equatorial).with_asteroids(ast_refs);
        let model_without = NBodyForceModel::new(&spk, cfg, Frame::Equatorial);

        // Place test particle 0.01 AU from Ceres along +y so direct pull is strongly along -y.
        let r_test = Vec3::new(2.75, 0.01, 0.0);
        let v_test = Vec3::new(0.0, (GM_SUN / 2.75).sqrt(), 0.0);
        let (a_with, dr_with, _) = model_with
            .acceleration_and_partials(Epoch::J2000, r_test, v_test)
            .unwrap();
        let (a_without, _, _) = model_without
            .acceleration_and_partials(Epoch::J2000, r_test, v_test)
            .unwrap();
        let da = a_with - a_without;
        let (expected_da, _) = third_body_acceleration_and_partials(
            JPL_DE440_ASTEROIDS_16[0].gm_au3_day2,
            r_test,
            Vec3::new(ceres_pos[0], ceres_pos[1], ceres_pos[2]),
        );
        assert!(
            (da - expected_da).norm() < 1e-18,
            "da={da:?} vs expected={expected_da:?}"
        );
        // Direct pull toward Ceres (0, -0.01, 0) must be negative in y.
        assert!(da.y() < -1e-9, "expected Ceres pull along -y, got {da:?}");

        // Verify analytical gravity gradient matches finite differences with asteroid included.
        let f = |rr: Vec3, vv: Vec3| model_with.acceleration(Epoch::J2000, rr, vv).unwrap();
        let (fr, _) = fd_partials(&f, r_test, v_test);
        assert!(
            rel_err(&dr_with, &fr) < 1e-7,
            "asteroid da/dr rel err {:e}",
            rel_err(&dr_with, &fr)
        );

        // Propagate 5 days with Bulirsch-Stoer and verify measurable gravitational deflection.
        let st0 = statorb_core::CartesianElements::new(r_test, v_test, Frame::Equatorial);
        let prop_with = crate::BulirschStoer::new(&model_with);
        let prop_without = crate::BulirschStoer::new(&model_without);
        let st_with = crate::Propagator::propagate_state(
            &prop_with,
            &st0,
            Epoch::J2000,
            Epoch::J2000.add_days(5.0),
        )
        .unwrap();
        let st_without = crate::Propagator::propagate_state(
            &prop_without,
            &st0,
            Epoch::J2000,
            Epoch::J2000.add_days(5.0),
        )
        .unwrap();
        let deflection_km = (st_with.pos - st_without.pos).norm() * AU_KM;
        assert!(
            deflection_km > 0.1,
            "expected >0.1 km deflection near Ceres, got {deflection_km} km"
        );
    }
}
