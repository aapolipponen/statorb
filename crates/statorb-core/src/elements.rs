//! Orbital element representations, coordinate frame rotations, Kepler/Stumpff solvers,
//! and exact 6x6 transformation Jacobians.

use crate::constants::{wrap_pi, wrap_two_pi, GM_SUN, OBLIQUITY_J2000, TWO_PI};
use crate::error::{Result, StatOrbError};
use crate::linalg::{Mat3, Mat6, Vec3, Vec6};
use crate::time::Epoch;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Coordinate reference frame (J2000.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Frame {
    /// Mean ecliptic and equinox of J2000.0.
    Ecliptic,
    /// ICRF / Mean equatorial and equinox of J2000.0.
    Equatorial,
}

impl Frame {
    /// Rotation matrix from Ecliptic J2000 to Equatorial J2000 (rotation around X by -obliquity).
    #[inline]
    pub fn ecliptic_to_equatorial_mat() -> Mat3 {
        Mat3::rot_x(-OBLIQUITY_J2000)
    }

    /// Rotation matrix from Equatorial J2000 to Ecliptic J2000 (rotation around X by +obliquity).
    #[inline]
    pub fn equatorial_to_ecliptic_mat() -> Mat3 {
        Mat3::rot_x(OBLIQUITY_J2000)
    }

    /// 6x6 block-diagonal state rotation matrix diag(R, R) between frames.
    #[inline]
    pub fn state_rotation_mat(from: Frame, to: Frame) -> Mat6 {
        let r = match (from, to) {
            (Frame::Ecliptic, Frame::Ecliptic) | (Frame::Equatorial, Frame::Equatorial) => {
                return Mat6::IDENTITY;
            }
            (Frame::Ecliptic, Frame::Equatorial) => Self::ecliptic_to_equatorial_mat(),
            (Frame::Equatorial, Frame::Ecliptic) => Self::equatorial_to_ecliptic_mat(),
        };
        let mut m = [[0.0; 6]; 6];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = r.0[i][j];
                m[i + 3][j + 3] = r.0[i][j];
            }
        }
        Mat6(m)
    }

    #[inline]
    pub fn rotate_vec3(v: Vec3, from: Frame, to: Frame) -> Vec3 {
        match (from, to) {
            (Frame::Ecliptic, Frame::Ecliptic) | (Frame::Equatorial, Frame::Equatorial) => v,
            (Frame::Ecliptic, Frame::Equatorial) => Self::ecliptic_to_equatorial_mat().mul_vec(v),
            (Frame::Equatorial, Frame::Ecliptic) => Self::equatorial_to_ecliptic_mat().mul_vec(v),
        }
    }
}

/// Orbital element parameterization type (matches pyoorb codes 1..=6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ElementType {
    Cartesian = 1,
    Cometary = 2,
    Keplerian = 3,
    Delaunay = 4,
    Poincare = 5,
    Equinoctial = 6,
}

impl ElementType {
    pub fn from_code(code: i32) -> Result<Self> {
        match code {
            1 => Ok(Self::Cartesian),
            2 => Ok(Self::Cometary),
            3 => Ok(Self::Keplerian),
            4 => Ok(Self::Delaunay),
            5 => Ok(Self::Poincare),
            6 => Ok(Self::Equinoctial),
            _ => Err(StatOrbError::InvalidArgument(format!(
                "unknown element type code: {code}"
            ))),
        }
    }

    pub fn to_code(self) -> i32 {
        self as i32
    }
}

/// Heliocentric/barycentric Cartesian state (AU, AU/day).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CartesianElements {
    pub pos: Vec3,
    pub vel: Vec3,
    pub frame: Frame,
}

impl CartesianElements {
    pub fn new(pos: Vec3, vel: Vec3, frame: Frame) -> Self {
        Self { pos, vel, frame }
    }

    pub fn to_vec6(self) -> Vec6 {
        Vec6::from_pos_vel(self.pos, self.vel)
    }

    pub fn from_vec6(v: Vec6, frame: Frame) -> Self {
        Self {
            pos: v.pos(),
            vel: v.vel(),
            frame,
        }
    }

    pub fn in_frame(self, target: Frame) -> Self {
        if self.frame == target {
            return self;
        }
        Self {
            pos: Frame::rotate_vec3(self.pos, self.frame, target),
            vel: Frame::rotate_vec3(self.vel, self.frame, target),
            frame: target,
        }
    }
}

/// Classical Keplerian elements in J2000 Ecliptic (AU, radians).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KeplerianElements {
    pub a: f64,          // semimajor axis (AU; negative for hyperbolic)
    pub e: f64,          // eccentricity
    pub i: f64,          // inclination (rad)
    pub omega_node: f64, // longitude of ascending node Omega (rad)
    pub arg_peri: f64,   // argument of perihelion omega (rad)
    pub mean_anom: f64,  // mean anomaly M (rad)
}

impl KeplerianElements {
    pub fn to_vec6(self) -> Vec6 {
        Vec6([
            self.a,
            self.e,
            self.i,
            self.omega_node,
            self.arg_peri,
            self.mean_anom,
        ])
    }

    pub fn from_vec6(v: Vec6) -> Self {
        Self {
            a: v.0[0],
            e: v.0[1],
            i: v.0[2],
            omega_node: v.0[3],
            arg_peri: v.0[4],
            mean_anom: v.0[5],
        }
    }
}

/// Cometary elements in J2000 Ecliptic (AU, radians, MJD TT).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CometaryElements {
    pub q: f64,          // perihelion distance (AU)
    pub e: f64,          // eccentricity
    pub i: f64,          // inclination (rad)
    pub omega_node: f64, // longitude of ascending node Omega (rad)
    pub arg_peri: f64,   // argument of perihelion omega (rad)
    pub tp_mjd_tt: f64,  // epoch of perihelion passage (MJD TT)
}

impl CometaryElements {
    pub fn to_vec6(self) -> Vec6 {
        Vec6([
            self.q,
            self.e,
            self.i,
            self.omega_node,
            self.arg_peri,
            self.tp_mjd_tt,
        ])
    }

    pub fn from_vec6(v: Vec6) -> Self {
        Self {
            q: v.0[0],
            e: v.0[1],
            i: v.0[2],
            omega_node: v.0[3],
            arg_peri: v.0[4],
            tp_mjd_tt: v.0[5],
        }
    }
}

/// Classical direct Equinoctial elements (Broucke & Cefola 1972) — singularity-free for e=0, i=0.
///
/// - `a`: semimajor axis (AU; negative for hyperbolic)
/// - `h = e * sin(omega + Omega)`
/// - `k = e * cos(omega + Omega)`
/// - `p = tan(i / 2) * sin(Omega)`
/// - `q = tan(i / 2) * cos(Omega)`
/// - `lambda = M + omega + Omega` (mean longitude, rad)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EquinoctialElements {
    pub a: f64,
    pub h: f64,
    pub k: f64,
    pub p: f64,
    pub q: f64,
    pub lambda: f64,
}

impl EquinoctialElements {
    pub fn to_vec6(self) -> Vec6 {
        Vec6([self.a, self.h, self.k, self.p, self.q, self.lambda])
    }

    pub fn from_vec6(v: Vec6) -> Self {
        Self {
            a: v.0[0],
            h: v.0[1],
            k: v.0[2],
            p: v.0[3],
            q: v.0[4],
            lambda: v.0[5],
        }
    }
}

/// Canonical Delaunay elements (l, g, h, L, G, H) for elliptic orbits.
///
/// - `l = M`, `g = omega`, `h = Omega`
/// - `big_l = sqrt(mu * a)`
/// - `big_g = L * sqrt(1 - e^2)`
/// - `big_h = G * cos(i)`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DelaunayElements {
    pub l: f64,
    pub g: f64,
    pub h: f64,
    pub big_l: f64,
    pub big_g: f64,
    pub big_h: f64,
}

impl DelaunayElements {
    pub fn to_vec6(self) -> Vec6 {
        Vec6([self.l, self.g, self.h, self.big_l, self.big_g, self.big_h])
    }

    pub fn from_vec6(v: Vec6) -> Self {
        Self {
            l: v.0[0],
            g: v.0[1],
            h: v.0[2],
            big_l: v.0[3],
            big_g: v.0[4],
            big_h: v.0[5],
        }
    }
}

/// Canonical Poincare (modified Delaunay) elements (lambda, gamma, zeta, Lambda, Gamma, Zeta)
/// for elliptic orbits.
///
/// - `lambda = M + omega + Omega`
/// - `gamma = -(omega + Omega)`
/// - `zeta = -Omega`
/// - `big_lambda = L = sqrt(mu * a)`
/// - `big_gamma = L - G = sqrt(mu * a) * (1 - sqrt(1 - e^2))`
/// - `big_zeta = G - H = G * (1 - cos(i))`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PoincareElements {
    pub lambda: f64,
    pub gamma: f64,
    pub zeta: f64,
    pub big_lambda: f64,
    pub big_gamma: f64,
    pub big_zeta: f64,
}

impl PoincareElements {
    pub fn to_vec6(self) -> Vec6 {
        Vec6([
            self.lambda,
            self.gamma,
            self.zeta,
            self.big_lambda,
            self.big_gamma,
            self.big_zeta,
        ])
    }

    pub fn from_vec6(v: Vec6) -> Self {
        Self {
            lambda: v.0[0],
            gamma: v.0[1],
            zeta: v.0[2],
            big_lambda: v.0[3],
            big_gamma: v.0[4],
            big_zeta: v.0[5],
        }
    }
}

/// Unified tagged orbital elements enum.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OrbitalElements {
    Cartesian(CartesianElements),
    Keplerian(KeplerianElements),
    Cometary(CometaryElements),
    Equinoctial(EquinoctialElements),
    Delaunay(DelaunayElements),
    Poincare(PoincareElements),
}

/// Complete orbit object with epoch, gravitational parameter, optional photometry & covariance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Orbit {
    pub id: String,
    pub epoch: Epoch,
    pub elements: OrbitalElements,
    pub mu: f64,
    pub abs_mag_h: f64,
    pub slope_g: f64,
    pub covariance: Option<Mat6>,
}

impl Orbit {
    pub fn new(id: impl Into<String>, epoch: Epoch, elements: OrbitalElements) -> Self {
        Self {
            id: id.into(),
            epoch,
            elements,
            mu: GM_SUN,
            abs_mag_h: 20.0,
            slope_g: 0.15,
            covariance: None,
        }
    }

    pub fn to_cartesian(&self, frame: Frame) -> Result<CartesianElements> {
        elements_to_cartesian(&self.elements, self.epoch, self.mu, frame)
    }

    pub fn to_keplerian(&self) -> Result<KeplerianElements> {
        let c = self.to_cartesian(Frame::Ecliptic)?;
        cartesian_to_keplerian(&c, self.mu)
    }

    pub fn to_cometary(&self) -> Result<CometaryElements> {
        let c = self.to_cartesian(Frame::Ecliptic)?;
        cartesian_to_cometary(&c, self.epoch, self.mu)
    }
}

/// Compute the right-handed orthonormal perifocal basis `(P, Q, W)` in J2000 Ecliptic
/// from inclination `i`, longitude of ascending node `omega_node`, and argument of perihelion `arg_peri`.
#[inline]
pub fn perifocal_basis(i: f64, omega_node: f64, arg_peri: f64) -> (Vec3, Vec3, Vec3) {
    let (si, ci) = i.sin_cos();
    let (so, co) = omega_node.sin_cos();
    let (sw, cw) = arg_peri.sin_cos();

    let p = Vec3::new(co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si);
    let q = Vec3::new(-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si);
    let w = Vec3::new(so * si, -co * si, ci);
    (p, q, w)
}

/// Convert any orbital element representation to Cartesian state in `target_frame`.
pub fn elements_to_cartesian(
    elements: &OrbitalElements,
    epoch: Epoch,
    mu: f64,
    target_frame: Frame,
) -> Result<CartesianElements> {
    match elements {
        OrbitalElements::Cartesian(c) => Ok(c.in_frame(target_frame)),
        OrbitalElements::Keplerian(k) => Ok(keplerian_to_cartesian(k, mu)?.in_frame(target_frame)),
        OrbitalElements::Cometary(c) => {
            Ok(cometary_to_cartesian(c, epoch, mu)?.in_frame(target_frame))
        }
        OrbitalElements::Equinoctial(eq) => {
            Ok(equinoctial_to_cartesian(eq, mu)?.in_frame(target_frame))
        }
        OrbitalElements::Delaunay(d) => Ok(delaunay_to_cartesian(d, mu)?.in_frame(target_frame)),
        OrbitalElements::Poincare(p) => Ok(poincare_to_cartesian(p, mu)?.in_frame(target_frame)),
    }
}

#[inline]
fn horner(x: f64, coeffs: &[f64]) -> f64 {
    coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// Stumpff functions `(c0, c1, c2, c3)` evaluated smoothly across elliptic (`z > 0`),
/// parabolic (`z = 0`), and hyperbolic (`z < 0`) regimes to machine precision.
///
/// Uses Taylor series for `|z| < 0.1` (smoothly covering `|z| < 1e-4` without cancellation)
/// and exact trigonometric / hyperbolic expressions elsewhere.
pub fn stumpff(z: f64) -> (f64, f64, f64, f64) {
    if z.abs() < 0.1 {
        const C2_COEFFS: [f64; 10] = [
            1.0 / 2.0,
            1.0 / 24.0,
            1.0 / 720.0,
            1.0 / 40_320.0,
            1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
            1.0 / 87_178_291_200.0,
            1.0 / 20_922_789_888_000.0,
            1.0 / 6_402_373_705_728_000.0,
            1.0 / 2_432_902_008_176_640_000.0,
        ];
        const C3_COEFFS: [f64; 10] = [
            1.0 / 6.0,
            1.0 / 120.0,
            1.0 / 5_040.0,
            1.0 / 362_880.0,
            1.0 / 39_916_800.0,
            1.0 / 6_227_020_800.0,
            1.0 / 1_307_674_368_000.0,
            1.0 / 355_687_428_096_000.0,
            1.0 / 121_645_100_408_832_000.0,
            1.0 / 51_090_942_171_709_440_000.0,
        ];
        let nz = -z;
        let c2 = horner(nz, &C2_COEFFS);
        let c3 = horner(nz, &C3_COEFFS);
        let c0 = 1.0 - z * c2;
        let c1 = 1.0 - z * c3;
        (c0, c1, c2, c3)
    } else if z > 0.0 {
        let s = z.sqrt();
        let (sin_s, cos_s) = s.sin_cos();
        let c0 = cos_s;
        let c1 = sin_s / s;
        let half_sin = (0.5 * s).sin();
        let c2 = 2.0 * half_sin * half_sin / z;
        let c3 = (1.0 - c1) / z;
        (c0, c1, c2, c3)
    } else {
        let s = (-z).sqrt();
        let c0 = s.cosh();
        let c1 = s.sinh() / s;
        let half_sinh = (0.5 * s).sinh();
        let c2 = 2.0 * half_sinh * half_sinh / (-z);
        let c3 = (c1 - 1.0) / (-z);
        (c0, c1, c2, c3)
    }
}

/// Derivatives `(dc0/dz, dc1/dz, dc2/dz, dc3/dz)` of the Stumpff functions.
pub fn stumpff_deriv(z: f64) -> (f64, f64, f64, f64) {
    let (_c0, c1, c2, c3) = stumpff(z);
    let dc0 = -0.5 * c1;
    let dc1 = 0.5 * (c3 - c2);
    if z.abs() < 0.1 {
        const DC2_COEFFS: [f64; 9] = [
            1.0 / 24.0,
            2.0 / 720.0,
            3.0 / 40_320.0,
            4.0 / 3_628_800.0,
            5.0 / 479_001_600.0,
            6.0 / 87_178_291_200.0,
            7.0 / 20_922_789_888_000.0,
            8.0 / 6_402_373_705_728_000.0,
            9.0 / 2_432_902_008_176_640_000.0,
        ];
        const DC3_COEFFS: [f64; 9] = [
            1.0 / 120.0,
            2.0 / 5_040.0,
            3.0 / 362_880.0,
            4.0 / 39_916_800.0,
            5.0 / 6_227_020_800.0,
            6.0 / 1_307_674_368_000.0,
            7.0 / 355_687_428_096_000.0,
            8.0 / 121_645_100_408_832_000.0,
            9.0 / 51_090_942_171_709_440_000.0,
        ];
        let nz = -z;
        let dc2 = -horner(nz, &DC2_COEFFS);
        let dc3 = -horner(nz, &DC3_COEFFS);
        (dc0, dc1, dc2, dc3)
    } else {
        let dc2 = (c1 - 2.0 * c2) / (2.0 * z);
        let dc3 = (c2 - 3.0 * c3) / (2.0 * z);
        (dc0, dc1, dc2, dc3)
    }
}

/// Solve elliptic Kepler's equation `M = E - e * sin(E)` for `0 <= e < 1` using
/// Danby 4th-order / Halley iteration with cancellation-free evaluation near `e -> 1`.
///
/// Preserves the integer revolution count of `m` so that `E - e * sin(E) == m` identically.
pub fn solve_kepler_elliptic(m: f64, e: f64) -> Result<f64> {
    if !m.is_finite() || !e.is_finite() || e < 0.0 || e >= 1.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "solve_kepler_elliptic requires finite M and 0 <= e < 1 (got M={m}, e={e})"
        )));
    }
    if e == 0.0 {
        return Ok(m);
    }

    // Reduce to [-pi, pi] while tracking integer revolutions k.
    let k = (m / TWO_PI).round();
    let m_red = m - k * TWO_PI;
    let sign = if m_red < 0.0 { -1.0 } else { 1.0 };
    let m_abs = m_red.abs();

    if m_abs == 0.0 {
        return Ok(k * TWO_PI);
    }
    if (m_abs - PI).abs() < 1e-16 {
        return Ok(k * TWO_PI + sign * PI);
    }

    // Initial guess: exact depressed cubic near perihelion for high e, else Danby starter.
    let mut ea = if e > 0.8 && m_abs < 0.25 {
        let p = 6.0 * (1.0 - e) / e;
        let q = -6.0 * m_abs / e;
        let disc = (0.25 * q * q + (p / 3.0).powi(3)).sqrt();
        let u = (-0.5 * q + disc).cbrt();
        let v = (-0.5 * q - disc).cbrt();
        (u + v).clamp(m_abs, PI)
    } else {
        (m_abs + 0.85 * e).min(PI)
    };

    let mut lo = 0.0_f64;
    let mut hi = PI;

    for _ in 0..50 {
        let (s, c) = ea.sin_cos();
        // Cancellation-free f(E) = (1-e)*E + e*(E - sin E) - M for small E.
        let f = if ea < 0.1 {
            let (_, _, _, c3) = stumpff(ea * ea);
            (1.0 - e) * ea + e * ea * ea * ea * c3 - m_abs
        } else {
            ea - e * s - m_abs
        };

        if f < 0.0 {
            lo = lo.max(ea);
        } else {
            hi = hi.min(ea);
        }

        let half_s = (0.5 * ea).sin();
        let fp = (1.0 - e) + 2.0 * e * half_s * half_s;
        let fpp = e * s;
        let fppp = e * c;

        let d1 = -f / fp;
        let d2 = -f / (fp + 0.5 * d1 * fpp);
        let d3 = -f / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp);

        let mut next = ea + d3;
        if !next.is_finite() || next < lo || next > hi {
            next = 0.5 * (lo + hi);
        }
        let step = (next - ea).abs();
        ea = next;
        if step <= 1e-15 * ea || (hi - lo) <= 1e-15 * ea {
            return Ok(k * TWO_PI + sign * ea);
        }
    }

    Err(StatOrbError::ConvergenceFailure(format!(
        "solve_kepler_elliptic failed to converge for M={m}, e={e}"
    )))
}

/// Solve hyperbolic Kepler's equation `M = e * sinh(H) - H` for `e > 1` using
/// Halley/Danby iteration with a robust initial guess valid for large `M` and `e -> 1+`.
pub fn solve_kepler_hyperbolic(m: f64, e: f64) -> Result<f64> {
    if !m.is_finite() || !e.is_finite() || e <= 1.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "solve_kepler_hyperbolic requires finite M and e > 1 (got M={m}, e={e})"
        )));
    }
    if m == 0.0 {
        return Ok(0.0);
    }

    let sign = if m < 0.0 { -1.0 } else { 1.0 };
    let m_abs = m.abs();

    // Exact small-H cubic approximation (e/6)*H^3 + (e-1)*H - M = 0.
    let h_cubic = {
        let p = 6.0 * (e - 1.0) / e;
        let q = -6.0 * m_abs / e;
        let disc = (0.25 * q * q + (p / 3.0).powi(3)).sqrt();
        let u = (-0.5 * q + disc).cbrt();
        let v = (-0.5 * q - disc).cbrt();
        (u + v).max(0.0)
    };

    let mut h = if m_abs < 1.0 {
        h_cubic
    } else if m_abs < 6.0 * e {
        let h_log = (2.0 * m_abs / e + 1.8).ln().max(0.1);
        h_cubic.min(h_log)
    } else {
        (2.0 * m_abs / e).ln()
    };

    for _ in 0..60 {
        let sh = h.sinh();
        let ch = h.cosh();
        let f = if h < 0.1 {
            let (_, _, _, c3) = stumpff(-h * h);
            (e - 1.0) * h + e * h * h * h * c3 - m_abs
        } else {
            e * sh - h - m_abs
        };

        let half_sh = (0.5 * h).sinh();
        let fp = (e - 1.0) + 2.0 * e * half_sh * half_sh;
        let fpp = e * sh;
        let fppp = e * ch;

        let d1 = -f / fp;
        let d2 = -f / (fp + 0.5 * d1 * fpp);
        let d3 = -f / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp);

        let delta = if d3.is_finite() {
            d3.clamp(-10.0, 10.0)
        } else if d2.is_finite() {
            d2.clamp(-10.0, 10.0)
        } else {
            d1.clamp(-10.0, 10.0)
        };

        let next = (h + delta).max(0.0);
        let step = (next - h).abs();
        h = next;
        if step <= 1e-15 * h {
            return Ok(sign * h);
        }
    }

    Err(StatOrbError::ConvergenceFailure(format!(
        "solve_kepler_hyperbolic failed to converge for M={m}, e={e}"
    )))
}

/// Solve Barker's equation `D + D^3 / 3 = sqrt(mu / (2 * q^3)) * dt` for exact parabolic (`e = 1`)
/// orbits, returning the parabolic anomaly `D = tan(nu / 2)`.
pub fn solve_barker_parabolic(dt: f64, q: f64, mu: f64) -> Result<f64> {
    if !dt.is_finite() || !q.is_finite() || !mu.is_finite() || q <= 0.0 || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "solve_barker_parabolic requires finite dt and q > 0, mu > 0 (got dt={dt}, q={q}, mu={mu})"
        )));
    }
    if dt == 0.0 {
        return Ok(0.0);
    }

    // D^3 + 3*D - 2*W = 0 where W = (3/2) * sqrt(mu / (2 * q^3)) * dt.
    let w = 1.5 * (mu / (2.0 * q * q * q)).sqrt() * dt;
    let sign = if w < 0.0 { -1.0 } else { 1.0 };
    let wa = w.abs();

    // Cancellation-free Cardano root: D = sign * (Y - 1/Y), Y = (wa + sqrt(wa^2 + 1))^(1/3).
    let d_abs = if wa < 1e-4 {
        let s = (wa * wa + 1.0).sqrt();
        let u = wa + (wa * wa) / (1.0 + s);
        let y_minus_1 = ((1.0 / 3.0) * u.ln_1p()).exp_m1();
        let y = 1.0 + y_minus_1;
        y_minus_1 * (y + 1.0) / y
    } else {
        let y = (wa + (wa * wa + 1.0).sqrt()).cbrt();
        y - 1.0 / y
    };

    Ok(sign * d_abs)
}

/// Solve universal Kepler equation from perihelion:
/// `q * chi + e * chi^3 * c3(alpha * chi^2) = sqrt(mu) * dt`
/// where `alpha = (1 - e) / q`.
/// Works seamlessly across elliptic, parabolic (`e = 1`), near-parabolic, and hyperbolic orbits.
fn solve_universal_from_perihelion(q: f64, e: f64, dt: f64, mu: f64) -> Result<f64> {
    let alpha = (1.0 - e) / q;
    if (e - 1.0).abs() < 1e-3 {
        let d = solve_barker_parabolic(dt, q, mu)?;
        let mut chi = (2.0 * q).sqrt() * d;
        if e == 1.0 || dt == 0.0 {
            return Ok(chi);
        }
        if (alpha * chi * chi).abs() < 0.5 {
            let target = mu.sqrt() * dt;
            for _ in 0..30 {
                let z = alpha * chi * chi;
                let (_, c1, c2, c3) = stumpff(z);
                let f = q * chi + e * chi * chi * chi * c3 - target;
                let fp = q + e * chi * chi * c2;
                let fpp = e * chi * c1;
                let d1 = -f / fp;
                let d2 = -f / (fp + 0.5 * d1 * fpp);
                chi += d2;
                if d2.abs() <= 1e-15 * chi.abs().max(1e-15) {
                    return Ok(chi);
                }
            }
            return Ok(chi);
        }
    }
    if e < 1.0 {
        let a = q / (1.0 - e);
        let n = (mu / (a * a * a)).sqrt();
        let m = n * dt;
        let ea = solve_kepler_elliptic(m, e)?;
        Ok(a.sqrt() * ea)
    } else {
        let a_abs = q / (e - 1.0);
        let n = (mu / (a_abs * a_abs * a_abs)).sqrt();
        let m = n * dt;
        let ha = solve_kepler_hyperbolic(m, e)?;
        Ok(a_abs.sqrt() * ha)
    }
}

/// Convert classical Keplerian elements (J2000 Ecliptic) to Cartesian state (J2000 Ecliptic).
/// Supports elliptic (`0 <= e < 1`, `a > 0`) and hyperbolic (`e > 1`, `a < 0`) orbits.
pub fn keplerian_to_cartesian(k: &KeplerianElements, mu: f64) -> Result<CartesianElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if !k.a.is_finite()
        || !k.e.is_finite()
        || !k.i.is_finite()
        || !k.omega_node.is_finite()
        || !k.arg_peri.is_finite()
        || !k.mean_anom.is_finite()
    {
        return Err(StatOrbError::InvalidArgument(
            "non-finite Keplerian element".into(),
        ));
    }
    if k.e < 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "eccentricity must be non-negative (got {})",
            k.e
        )));
    }

    let (p_vec, q_vec, _) = perifocal_basis(k.i, k.omega_node, k.arg_peri);

    let (x_p, y_p, vx_p, vy_p) = if k.e < 1.0 {
        if k.a <= 0.0 {
            return Err(StatOrbError::InvalidArgument(format!(
                "elliptic orbit requires a > 0 (got a={}, e={})",
                k.a, k.e
            )));
        }
        let ea = solve_kepler_elliptic(k.mean_anom, k.e)?;
        let (se, ce) = ea.sin_cos();
        let half_s = (0.5 * ea).sin();
        let beta = (1.0 - k.e * k.e).sqrt();
        let q_peri = k.a * (1.0 - k.e);
        let r = q_peri + 2.0 * k.a * k.e * half_s * half_s;
        let x_p = q_peri - 2.0 * k.a * half_s * half_s;
        let y_p = k.a * beta * se;
        let v_fac = (mu * k.a).sqrt() / r;
        let vx_p = -v_fac * se;
        let vy_p = v_fac * beta * ce;
        (x_p, y_p, vx_p, vy_p)
    } else if k.e > 1.0 {
        if k.a >= 0.0 {
            return Err(StatOrbError::InvalidArgument(format!(
                "hyperbolic orbit requires a < 0 (got a={}, e={})",
                k.a, k.e
            )));
        }
        let a_abs = -k.a;
        let ha = solve_kepler_hyperbolic(k.mean_anom, k.e)?;
        let sh = ha.sinh();
        let ch = ha.cosh();
        let half_sh = (0.5 * ha).sinh();
        let beta = (k.e * k.e - 1.0).sqrt();
        let q_peri = a_abs * (k.e - 1.0);
        let r = q_peri + 2.0 * a_abs * k.e * half_sh * half_sh;
        let x_p = q_peri - 2.0 * a_abs * half_sh * half_sh;
        let y_p = a_abs * beta * sh;
        let v_fac = (mu * a_abs).sqrt() / r;
        let vx_p = -v_fac * sh;
        let vy_p = v_fac * beta * ch;
        (x_p, y_p, vx_p, vy_p)
    } else {
        return Err(StatOrbError::Singular(
            "Keplerian elements are singular for parabolic orbits (e = 1); use CometaryElements"
                .into(),
        ));
    };

    let pos = p_vec * x_p + q_vec * y_p;
    let vel = p_vec * vx_p + q_vec * vy_p;
    Ok(CartesianElements::new(pos, vel, Frame::Ecliptic))
}

/// Extracted orbital geometry `(h_vec, h, e_vec, e, inc, omega_node, arg_peri, true_anom)`.
type OrbitalGeometry = (Vec3, f64, Vec3, f64, f64, f64, f64, f64);

/// Extract orbital geometry `(h_vec, h, e_vec, e, inc, omega_node, arg_peri, true_anom)`
/// safely across circular (`e -> 0`) and equatorial/retrograde (`i -> 0, pi`) orbits.
fn extract_orbital_angles(r_vec: Vec3, v_vec: Vec3, mu: f64) -> Result<OrbitalGeometry> {
    let r = r_vec.norm();
    if r == 0.0 || !r.is_finite() {
        return Err(StatOrbError::Singular(
            "zero or non-finite position vector".into(),
        ));
    }
    let h_vec = r_vec.cross(v_vec);
    let h = h_vec.norm();
    if h < 1e-15 || !h.is_finite() {
        return Err(StatOrbError::Singular(
            "rectilinear orbit (zero angular momentum)".into(),
        ));
    }
    let h_hat = h_vec / h;
    let e_vec = v_vec.cross(h_vec) / mu - r_vec / r;
    let e = e_vec.norm();

    let n_xy = h_vec.x().hypot(h_vec.y());
    let inc = n_xy.atan2(h_vec.z());

    const EPS_ANGLE: f64 = 1e-14;
    let equatorial = n_xy <= EPS_ANGLE * h;
    let circular = e <= EPS_ANGLE;

    let (omega_node, arg_peri, true_anom) = match (equatorial, circular) {
        (false, false) => {
            let omega_node = wrap_two_pi(h_vec.x().atan2(-h_vec.y()));
            let (so, co) = omega_node.sin_cos();
            let n_hat = Vec3::new(co, so, 0.0);
            let m_hat = h_hat.cross(n_hat);
            let arg_peri = wrap_two_pi(e_vec.dot(m_hat).atan2(e_vec.dot(n_hat)));
            let p_hat = e_vec / e;
            let q_hat = h_hat.cross(p_hat);
            let true_anom = r_vec.dot(q_hat).atan2(r_vec.dot(p_hat));
            (omega_node, arg_peri, true_anom)
        }
        (true, false) => {
            let omega_node = 0.0;
            let arg_peri = if h_vec.z() >= 0.0 {
                wrap_two_pi(e_vec.y().atan2(e_vec.x()))
            } else {
                wrap_two_pi((-e_vec.y()).atan2(e_vec.x()))
            };
            let p_hat = e_vec / e;
            let q_hat = h_hat.cross(p_hat);
            let true_anom = r_vec.dot(q_hat).atan2(r_vec.dot(p_hat));
            (omega_node, arg_peri, true_anom)
        }
        (false, true) => {
            let omega_node = wrap_two_pi(h_vec.x().atan2(-h_vec.y()));
            let (so, co) = omega_node.sin_cos();
            let n_hat = Vec3::new(co, so, 0.0);
            let m_hat = h_hat.cross(n_hat);
            let arg_peri = 0.0;
            let true_anom = wrap_two_pi(r_vec.dot(m_hat).atan2(r_vec.dot(n_hat)));
            (omega_node, arg_peri, true_anom)
        }
        (true, true) => {
            let omega_node = 0.0;
            let arg_peri = 0.0;
            let true_anom = if h_vec.z() >= 0.0 {
                wrap_two_pi(r_vec.y().atan2(r_vec.x()))
            } else {
                wrap_two_pi((-r_vec.y()).atan2(r_vec.x()))
            };
            (omega_node, arg_peri, true_anom)
        }
    };

    Ok((h_vec, h, e_vec, e, inc, omega_node, arg_peri, true_anom))
}

/// Convert Cartesian state (any frame; rotated to J2000 Ecliptic) to classical Keplerian elements.
/// Supports elliptic (`a > 0, e < 1`) and hyperbolic (`a < 0, e > 1`) orbits, safely handling
/// circular (`e -> 0`) and equatorial (`i -> 0`) cases.
pub fn cartesian_to_keplerian(c: &CartesianElements, mu: f64) -> Result<KeplerianElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    let c_ecl = c.in_frame(Frame::Ecliptic);
    let r_vec = c_ecl.pos;
    let v_vec = c_ecl.vel;
    let r = r_vec.norm();
    let v2 = v_vec.norm_sq();

    let (_, _, _, mut e, inc, omega_node, arg_peri, nu) = extract_orbital_angles(r_vec, v_vec, mu)?;

    let energy = 0.5 * v2 - mu / r;
    if (2.0 * energy / mu).abs() < 1e-13 {
        return Err(StatOrbError::Singular(
            "parabolic orbit cannot be represented in Keplerian elements; use CometaryElements"
                .into(),
        ));
    }

    let a = -mu / (2.0 * energy);

    // Ensure e and sign of a are strictly consistent near e = 1.
    let mean_anom = if a > 0.0 {
        if e >= 1.0 {
            e = 1.0 - 1e-15;
        }
        if e <= 1e-14 {
            wrap_two_pi(nu)
        } else {
            let (snu, cnu) = nu.sin_cos();
            let ea = ((1.0 - e * e).sqrt() * snu).atan2(e + cnu);
            wrap_two_pi(ea - e * ea.sin())
        }
    } else {
        if e <= 1.0 {
            e = 1.0 + 1e-15;
        }
        let a_abs = -a;
        let ha = (r_vec.dot(v_vec) / (e * (mu * a_abs).sqrt())).asinh();
        if ha.abs() < 0.1 {
            let (_, _, _, c3) = stumpff(-ha * ha);
            (e - 1.0) * ha + e * ha * ha * ha * c3
        } else {
            e * ha.sinh() - ha
        }
    };

    Ok(KeplerianElements {
        a,
        e,
        i: inc,
        omega_node,
        arg_peri,
        mean_anom,
    })
}

/// Convert cometary elements (J2000 Ecliptic) to Cartesian state (J2000 Ecliptic).
/// Smoothly supports elliptic, exact parabolic (`|e - 1| < 1e-10`), and hyperbolic orbits.
pub fn cometary_to_cartesian(
    c: &CometaryElements,
    epoch: Epoch,
    mu: f64,
) -> Result<CartesianElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if !c.q.is_finite()
        || !c.e.is_finite()
        || !c.i.is_finite()
        || !c.omega_node.is_finite()
        || !c.arg_peri.is_finite()
        || !c.tp_mjd_tt.is_finite()
    {
        return Err(StatOrbError::InvalidArgument(
            "non-finite Cometary element".into(),
        ));
    }
    if c.q <= 0.0 || c.e < 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "cometary elements require q > 0 and e >= 0 (got q={}, e={})",
            c.q, c.e
        )));
    }

    let dt = epoch.mjd_tt() - c.tp_mjd_tt;
    let (p_vec, q_vec, _) = perifocal_basis(c.i, c.omega_node, c.arg_peri);

    let (x_p, y_p, vx_p, vy_p) = if (c.e - 1.0).abs() < 1e-3 {
        let chi = solve_universal_from_perihelion(c.q, c.e, dt, mu)?;
        let alpha = (1.0 - c.e) / c.q;
        let z = alpha * chi * chi;
        let (c0, c1, c2, _) = stumpff(z);
        let chi2 = chi * chi;
        let r = c.q + c.e * chi2 * c2;
        let x_p = c.q - chi2 * c2;
        let sp = (c.q * (1.0 + c.e)).sqrt();
        let y_p = sp * chi * c1;
        let sqrt_mu = mu.sqrt();
        let vx_p = -(sqrt_mu / r) * chi * c1;
        let vy_p = (sqrt_mu * sp / r) * c0;
        (x_p, y_p, vx_p, vy_p)
    } else if c.e < 1.0 {
        let a = c.q / (1.0 - c.e);
        let n = (mu / (a * a * a)).sqrt();
        let m = n * dt;
        let ea = solve_kepler_elliptic(m, c.e)?;
        let (se, ce) = ea.sin_cos();
        let half_s = (0.5 * ea).sin();
        let beta = (1.0 - c.e * c.e).sqrt();
        let r = c.q + 2.0 * a * c.e * half_s * half_s;
        let x_p = c.q - 2.0 * a * half_s * half_s;
        let y_p = a * beta * se;
        let v_fac = (mu * a).sqrt() / r;
        let vx_p = -v_fac * se;
        let vy_p = v_fac * beta * ce;
        (x_p, y_p, vx_p, vy_p)
    } else {
        let a_abs = c.q / (c.e - 1.0);
        let n = (mu / (a_abs * a_abs * a_abs)).sqrt();
        let m = n * dt;
        let ha = solve_kepler_hyperbolic(m, c.e)?;
        let sh = ha.sinh();
        let ch = ha.cosh();
        let half_sh = (0.5 * ha).sinh();
        let beta = (c.e * c.e - 1.0).sqrt();
        let r = c.q + 2.0 * a_abs * c.e * half_sh * half_sh;
        let x_p = c.q - 2.0 * a_abs * half_sh * half_sh;
        let y_p = a_abs * beta * sh;
        let v_fac = (mu * a_abs).sqrt() / r;
        let vx_p = -v_fac * sh;
        let vy_p = v_fac * beta * ch;
        (x_p, y_p, vx_p, vy_p)
    };

    let pos = p_vec * x_p + q_vec * y_p;
    let vel = p_vec * vx_p + q_vec * vy_p;
    Ok(CartesianElements::new(pos, vel, Frame::Ecliptic))
}

/// Convert Cartesian state (any frame; rotated to J2000 Ecliptic) to Cometary elements.
/// Works seamlessly across elliptic, exact parabolic (`|e - 1| < 1e-10`), and hyperbolic orbits.
pub fn cartesian_to_cometary(
    c: &CartesianElements,
    epoch: Epoch,
    mu: f64,
) -> Result<CometaryElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    let c_ecl = c.in_frame(Frame::Ecliptic);
    let r_vec = c_ecl.pos;
    let v_vec = c_ecl.vel;

    let (_, h, _, e, inc, omega_node, arg_peri, nu) = extract_orbital_angles(r_vec, v_vec, mu)?;

    let p = (h * h) / mu;
    let q = p / (1.0 + e);

    let dt = if (e - 1.0).abs() < 1e-3 && (e == 1.0 || nu.abs() < 3.0) {
        // Universal anomaly chi from true anomaly nu, smooth across e = 1.
        let d = (0.5 * nu).tan();
        let s = (q / (1.0 + e)).sqrt() * d;
        let alpha = (1.0 - e) / q;
        let w = alpha * s * s;
        let chi = if w.abs() < 1e-4 {
            2.0 * s * (1.0 - w / 3.0 + w * w / 5.0 - w * w * w / 7.0 + w * w * w * w / 9.0)
        } else if w > 0.0 {
            2.0 * (w.sqrt()).atan() / alpha.sqrt()
        } else {
            2.0 * ((-w).sqrt()).atanh() / (-alpha).sqrt()
        };
        let (_, _, _, c3) = stumpff(alpha * chi * chi);
        (q * chi + e * chi * chi * chi * c3) / mu.sqrt()
    } else if e < 1.0 {
        let a = q / (1.0 - e);
        let n = (mu / (a * a * a)).sqrt();
        let m = if e <= 1e-14 {
            wrap_pi(nu)
        } else {
            let (snu, cnu) = nu.sin_cos();
            let ea = ((1.0 - e * e).sqrt() * snu).atan2(e + cnu);
            wrap_pi(ea - e * ea.sin())
        };
        m / n
    } else {
        let a_abs = q / (e - 1.0);
        let n = (mu / (a_abs * a_abs * a_abs)).sqrt();
        let ha = (r_vec.dot(v_vec) / (e * (mu * a_abs).sqrt())).asinh();
        let m = if ha.abs() < 0.1 {
            let (_, _, _, c3) = stumpff(-ha * ha);
            (e - 1.0) * ha + e * ha * ha * ha * c3
        } else {
            e * ha.sinh() - ha
        };
        m / n
    };

    Ok(CometaryElements {
        q,
        e,
        i: inc,
        omega_node,
        arg_peri,
        tp_mjd_tt: epoch.mjd_tt() - dt,
    })
}

/// Equinoctial basis vectors `(f, g, w)` (Broucke & Cefola 1972).
#[inline]
fn equinoctial_basis(p: f64, q: f64) -> (Vec3, Vec3, Vec3) {
    let p2 = p * p;
    let q2 = q * q;
    let inv = 1.0 / (1.0 + p2 + q2);
    let f = Vec3::new((1.0 - p2 + q2) * inv, (2.0 * p * q) * inv, (-2.0 * p) * inv);
    let g = Vec3::new((2.0 * p * q) * inv, (1.0 + p2 - q2) * inv, (2.0 * q) * inv);
    let w = Vec3::new((2.0 * p) * inv, (-2.0 * q) * inv, (1.0 - p2 - q2) * inv);
    (f, g, w)
}

/// Solve the equinoctial Kepler equation `F + h * cos(F) - k * sin(F) = lambda`
/// for eccentric longitude `F` when `h^2 + k^2 < 1` (singularity-free at `e = 0`).
fn solve_equinoctial_kepler(lambda: f64, h: f64, k: f64) -> Result<f64> {
    let e2 = h * h + k * k;
    if e2 >= 1.0 {
        return Err(StatOrbError::InvalidArgument(
            "equinoctial elliptic Kepler solver requires h^2 + k^2 < 1".into(),
        ));
    }
    if e2 == 0.0 {
        return Ok(lambda);
    }

    // Use Danby/Halley iteration directly on F + h cos F - k sin F = lambda.
    let mut f_lon = lambda;
    for _ in 0..50 {
        let (sf, cf) = f_lon.sin_cos();
        let f_val = f_lon + h * cf - k * sf - lambda;
        let fp = 1.0 - h * sf - k * cf;
        let fpp = -h * cf + k * sf;
        let fppp = h * sf + k * cf;

        let d1 = -f_val / fp;
        let d2 = -f_val / (fp + 0.5 * d1 * fpp);
        let d3 = -f_val / (fp + 0.5 * d2 * fpp + (1.0 / 6.0) * d2 * d2 * fppp);

        let step = if d3.is_finite() { d3 } else { d1 };
        f_lon += step;
        if step.abs() <= 1e-15 * (1.0 + f_lon.abs()) {
            return Ok(f_lon);
        }
    }

    Err(StatOrbError::ConvergenceFailure(format!(
        "equinoctial Kepler solver failed to converge for lambda={lambda}, h={h}, k={k}"
    )))
}

/// Convert Equinoctial elements (Broucke & Cefola 1972) to Cartesian state (J2000 Ecliptic).
/// Singularity-free for `e = 0` and `i = 0`, and also supports hyperbolic (`a < 0, h^2 + k^2 > 1`)
/// and retrograde orbits (`i < 180 deg`).
pub fn equinoctial_to_cartesian(eq: &EquinoctialElements, mu: f64) -> Result<CartesianElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if !eq.a.is_finite()
        || !eq.h.is_finite()
        || !eq.k.is_finite()
        || !eq.p.is_finite()
        || !eq.q.is_finite()
        || !eq.lambda.is_finite()
    {
        return Err(StatOrbError::InvalidArgument(
            "non-finite Equinoctial element".into(),
        ));
    }

    let (f_vec, g_vec, _) = equinoctial_basis(eq.p, eq.q);
    let e2 = eq.h * eq.h + eq.k * eq.k;

    let (x1, y1, vx1, vy1) = if e2 < 1.0 {
        if eq.a <= 0.0 {
            return Err(StatOrbError::InvalidArgument(format!(
                "elliptic equinoctial orbit requires a > 0 (got a={}, e^2={})",
                eq.a, e2
            )));
        }
        let f_lon = solve_equinoctial_kepler(eq.lambda, eq.h, eq.k)?;
        let (sf, cf) = f_lon.sin_cos();
        let b = (1.0 - e2).sqrt();
        let beta = 1.0 / (1.0 + b);

        let x1 = eq.a * ((1.0 - eq.h * eq.h * beta) * cf + eq.h * eq.k * beta * sf - eq.k);
        let y1 = eq.a * (eq.h * eq.k * beta * cf + (1.0 - eq.k * eq.k * beta) * sf - eq.h);
        let r = eq.a * (1.0 - eq.k * cf - eq.h * sf);
        let v_fac = (mu * eq.a).sqrt() / r;
        let vx1 = v_fac * (eq.h * eq.k * beta * cf - (1.0 - eq.h * eq.h * beta) * sf);
        let vy1 = v_fac * ((1.0 - eq.k * eq.k * beta) * cf - eq.h * eq.k * beta * sf);
        (x1, y1, vx1, vy1)
    } else if e2 > 1.0 {
        if eq.a >= 0.0 {
            return Err(StatOrbError::InvalidArgument(format!(
                "hyperbolic equinoctial orbit requires a < 0 (got a={}, e^2={})",
                eq.a, e2
            )));
        }
        let a_abs = -eq.a;
        let e = e2.sqrt();
        let varpi = eq.h.atan2(eq.k);
        let (sw, cw) = varpi.sin_cos();
        let m = eq.lambda - varpi;
        let ha = solve_kepler_hyperbolic(m, e)?;
        let sh = ha.sinh();
        let ch = ha.cosh();
        let half_sh = (0.5 * ha).sinh();
        let beta = (e2 - 1.0).sqrt();
        let q_peri = a_abs * (e - 1.0);
        let r = q_peri + 2.0 * a_abs * e * half_sh * half_sh;
        let xp = q_peri - 2.0 * a_abs * half_sh * half_sh;
        let yp = a_abs * beta * sh;
        let v_fac = (mu * a_abs).sqrt() / r;
        let vxp = -v_fac * sh;
        let vyp = v_fac * beta * ch;

        let x1 = xp * cw - yp * sw;
        let y1 = xp * sw + yp * cw;
        let vx1 = vxp * cw - vyp * sw;
        let vy1 = vxp * sw + vyp * cw;
        (x1, y1, vx1, vy1)
    } else {
        return Err(StatOrbError::Singular(
            "equinoctial elements are singular for parabolic orbits (e = 1)".into(),
        ));
    };

    let pos = f_vec * x1 + g_vec * y1;
    let vel = f_vec * vx1 + g_vec * vy1;
    Ok(CartesianElements::new(pos, vel, Frame::Ecliptic))
}

/// Convert Cartesian state (any frame; rotated to J2000 Ecliptic) to Equinoctial elements
/// (Broucke & Cefola 1972 — singularity-free for `e = 0` and `i = 0`).
pub fn cartesian_to_equinoctial(c: &CartesianElements, mu: f64) -> Result<EquinoctialElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    let c_ecl = c.in_frame(Frame::Ecliptic);
    let r_vec = c_ecl.pos;
    let v_vec = c_ecl.vel;
    let r = r_vec.norm();
    if r == 0.0 || !r.is_finite() {
        return Err(StatOrbError::Singular(
            "zero or non-finite position vector".into(),
        ));
    }

    let h_vec = r_vec.cross(v_vec);
    let h_norm = h_vec.norm();
    if h_norm < 1e-15 || !h_norm.is_finite() {
        return Err(StatOrbError::Singular(
            "rectilinear orbit (zero angular momentum)".into(),
        ));
    }
    let w_hat = h_vec / h_norm;
    let denom = 1.0 + w_hat.z();
    if denom < 1e-14 {
        return Err(StatOrbError::Singular(
            "direct equinoctial elements are singular at exact 180 deg retrograde inclination"
                .into(),
        ));
    }

    let p = w_hat.x() / denom;
    let q = -w_hat.y() / denom;
    let (f_vec, g_vec, _) = equinoctial_basis(p, q);

    let e_vec = v_vec.cross(h_vec) / mu - r_vec / r;
    let k = e_vec.dot(f_vec);
    let h = e_vec.dot(g_vec);
    let e2 = h * h + k * k;

    let energy = 0.5 * v_vec.norm_sq() - mu / r;
    if (2.0 * energy / mu).abs() < 1e-13 {
        return Err(StatOrbError::Singular(
            "parabolic orbit cannot be represented in equinoctial elements".into(),
        ));
    }
    let a = -mu / (2.0 * energy);

    let lambda = if a > 0.0 {
        let b = (1.0 - e2).max(0.0).sqrt();
        let beta = 1.0 / (1.0 + b);
        let x1 = r_vec.dot(f_vec);
        let y1 = r_vec.dot(g_vec);
        let cos_f = k + ((1.0 - k * k * beta) * x1 - h * k * beta * y1) / (a * b);
        let sin_f = h + (-h * k * beta * x1 + (1.0 - h * h * beta) * y1) / (a * b);
        let f_lon = sin_f.atan2(cos_f);
        wrap_two_pi(f_lon + h * cos_f - k * sin_f)
    } else {
        let a_abs = -a;
        let e = e2.sqrt();
        let varpi = h.atan2(k);
        let ha = (r_vec.dot(v_vec) / (e * (mu * a_abs).sqrt())).asinh();
        let m = if ha.abs() < 0.1 {
            let (_, _, _, c3) = stumpff(-ha * ha);
            (e - 1.0) * ha + e * ha * ha * ha * c3
        } else {
            e * ha.sinh() - ha
        };
        m + varpi
    };

    Ok(EquinoctialElements {
        a,
        h,
        k,
        p,
        q,
        lambda,
    })
}

/// Convert canonical Delaunay elements to Cartesian state (J2000 Ecliptic).
pub fn delaunay_to_cartesian(d: &DelaunayElements, mu: f64) -> Result<CartesianElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if !d.l.is_finite()
        || !d.g.is_finite()
        || !d.h.is_finite()
        || !d.big_l.is_finite()
        || !d.big_g.is_finite()
        || !d.big_h.is_finite()
    {
        return Err(StatOrbError::InvalidArgument(
            "non-finite Delaunay element".into(),
        ));
    }
    if d.big_l <= 0.0 || d.big_g <= 0.0 || d.big_g > d.big_l * (1.0 + 1e-12) {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid Delaunay momenta: L={}, G={}",
            d.big_l, d.big_g
        )));
    }
    if d.big_h.abs() > d.big_g * (1.0 + 1e-12) {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid Delaunay momentum |H| > G: H={}, G={}",
            d.big_h, d.big_g
        )));
    }

    let a = (d.big_l * d.big_l) / mu;
    let e = (((d.big_l - d.big_g) * (d.big_l + d.big_g)).max(0.0)).sqrt() / d.big_l;
    let cos_i = (d.big_h / d.big_g).clamp(-1.0, 1.0);
    let inc = cos_i.acos();

    let kep = KeplerianElements {
        a,
        e,
        i: inc,
        omega_node: d.h,
        arg_peri: d.g,
        mean_anom: d.l,
    };
    keplerian_to_cartesian(&kep, mu)
}

/// Convert Cartesian state (any frame; rotated to J2000 Ecliptic) to canonical Delaunay elements.
/// Requires an elliptic orbit (`a > 0, e < 1`).
pub fn cartesian_to_delaunay(c: &CartesianElements, mu: f64) -> Result<DelaunayElements> {
    let kep = cartesian_to_keplerian(c, mu)?;
    if kep.a <= 0.0 || kep.e >= 1.0 {
        return Err(StatOrbError::InvalidArgument(
            "Delaunay elements require an elliptic orbit (a > 0, e < 1)".into(),
        ));
    }
    let big_l = (mu * kep.a).sqrt();
    let big_g = big_l * (1.0 - kep.e * kep.e).max(0.0).sqrt();
    let big_h = big_g * kep.i.cos();
    Ok(DelaunayElements {
        l: kep.mean_anom,
        g: kep.arg_peri,
        h: kep.omega_node,
        big_l,
        big_g,
        big_h,
    })
}

/// Convert canonical Poincare (modified Delaunay) elements to Cartesian state (J2000 Ecliptic).
pub fn poincare_to_cartesian(p: &PoincareElements, mu: f64) -> Result<CartesianElements> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if !p.lambda.is_finite()
        || !p.gamma.is_finite()
        || !p.zeta.is_finite()
        || !p.big_lambda.is_finite()
        || !p.big_gamma.is_finite()
        || !p.big_zeta.is_finite()
    {
        return Err(StatOrbError::InvalidArgument(
            "non-finite Poincare element".into(),
        ));
    }
    if p.big_lambda <= 0.0 || p.big_gamma < -1e-12 * p.big_lambda || p.big_gamma >= p.big_lambda {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid Poincare momenta: Lambda={}, Gamma={}",
            p.big_lambda, p.big_gamma
        )));
    }
    let big_l = p.big_lambda;
    let gamma_pos = p.big_gamma.max(0.0);
    let big_g = big_l - gamma_pos;
    if big_g <= 0.0 || p.big_zeta < -1e-12 * big_g || p.big_zeta > 2.0 * big_g * (1.0 + 1e-12) {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid Poincare momentum Zeta={} for G={}",
            p.big_zeta, big_g
        )));
    }

    let a = (big_l * big_l) / mu;
    let ratio_e = gamma_pos / big_l;
    let e = (ratio_e * (2.0 - ratio_e)).max(0.0).sqrt();
    let sin_half_i = (p.big_zeta.max(0.0) / (2.0 * big_g)).clamp(0.0, 1.0).sqrt();
    let inc = 2.0 * sin_half_i.asin();

    let omega_node = wrap_two_pi(-p.zeta);
    let arg_peri = wrap_two_pi(p.zeta - p.gamma);
    let mean_anom = wrap_two_pi(p.lambda + p.gamma);

    let kep = KeplerianElements {
        a,
        e,
        i: inc,
        omega_node,
        arg_peri,
        mean_anom,
    };
    keplerian_to_cartesian(&kep, mu)
}

/// Convert Cartesian state (any frame; rotated to J2000 Ecliptic) to canonical Poincare
/// (modified Delaunay) elements. Requires an elliptic orbit (`a > 0, e < 1`).
pub fn cartesian_to_poincare(c: &CartesianElements, mu: f64) -> Result<PoincareElements> {
    let kep = cartesian_to_keplerian(c, mu)?;
    if kep.a <= 0.0 || kep.e >= 1.0 {
        return Err(StatOrbError::InvalidArgument(
            "Poincare elements require an elliptic orbit (a > 0, e < 1)".into(),
        ));
    }
    let big_lambda = (mu * kep.a).sqrt();
    let b = (1.0 - kep.e * kep.e).max(0.0).sqrt();
    // Cancellation-free Gamma = L*(1 - sqrt(1-e^2)) = L*e^2 / (1 + sqrt(1-e^2)).
    let big_gamma = big_lambda * (kep.e * kep.e) / (1.0 + b);
    let big_g = big_lambda * b;
    // Cancellation-free Zeta = G*(1 - cos i) = 2*G*sin^2(i/2).
    let sh_i = (0.5 * kep.i).sin();
    let big_zeta = 2.0 * big_g * sh_i * sh_i;

    let lambda = wrap_two_pi(kep.mean_anom + kep.arg_peri + kep.omega_node);
    let gamma = wrap_two_pi(-(kep.arg_peri + kep.omega_node));
    let zeta = wrap_two_pi(-kep.omega_node);

    Ok(PoincareElements {
        lambda,
        gamma,
        zeta,
        big_lambda,
        big_gamma,
        big_zeta,
    })
}

/// Assemble a 6x6 Jacobian matrix from 6 column `(dr, dv)` pairs.
#[inline]
fn mat6_from_state_columns(cols: [(Vec3, Vec3); 6]) -> Mat6 {
    let mut m = [[0.0; 6]; 6];
    for (j, (dr, dv)) in cols.iter().enumerate() {
        m[0][j] = dr.x();
        m[1][j] = dr.y();
        m[2][j] = dr.z();
        m[3][j] = dv.x();
        m[4][j] = dv.y();
        m[5][j] = dv.z();
    }
    Mat6(m)
}

/// Analytical 6x6 Jacobian `d(x, y, z, vx, vy, vz) / d(a, e, i, Omega, omega, M)` in J2000 Ecliptic.
/// Supports both elliptic (`0 <= e < 1`, `a > 0`) and hyperbolic (`e > 1`, `a < 0`) orbits.
pub fn jacobian_cartesian_wrt_keplerian(k: &KeplerianElements, mu: f64) -> Result<Mat6> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if k.e < 0.0 || (k.e - 1.0).abs() < 1e-14 {
        return Err(StatOrbError::Singular(
            "Keplerian Jacobian is undefined for e < 0 or parabolic e = 1".into(),
        ));
    }

    let (p_vec, q_vec, w_vec) = perifocal_basis(k.i, k.omega_node, k.arg_peri);
    let (sw, cw) = k.arg_peri.sin_cos();

    let (x_p, y_p, vx_p, vy_p, r, n, dxp_de, dyp_de, dvxp_de, dvyp_de) = if k.e < 1.0 {
        if k.a <= 0.0 {
            return Err(StatOrbError::InvalidArgument(
                "elliptic orbit requires a > 0".into(),
            ));
        }
        let ea = solve_kepler_elliptic(k.mean_anom, k.e)?;
        let (se, ce) = ea.sin_cos();
        let half_s = (0.5 * ea).sin();
        let beta = (1.0 - k.e * k.e).sqrt();
        let q_peri = k.a * (1.0 - k.e);
        let r = q_peri + 2.0 * k.a * k.e * half_s * half_s;
        let x_p = q_peri - 2.0 * k.a * half_s * half_s;
        let y_p = k.a * beta * se;
        let sqrt_mu_a = (mu * k.a).sqrt();
        let vx_p = -(sqrt_mu_a / r) * se;
        let vy_p = (sqrt_mu_a / r) * beta * ce;
        let n = (mu / (k.a * k.a * k.a)).sqrt();

        let d_ea_de = (k.a * se) / r;
        let dxp_de = -k.a * (1.0 + se * d_ea_de);
        let dyp_de = (k.a * x_p * se) / (beta * r);
        let dvxp_de = -(sqrt_mu_a * k.a * se / (r * r)) * (ce + x_p / r);
        let dvyp_de = (sqrt_mu_a / r)
            * (-k.e * ce / beta - k.a * beta * se * se / r + k.a * beta * x_p * ce / (r * r));

        (x_p, y_p, vx_p, vy_p, r, n, dxp_de, dyp_de, dvxp_de, dvyp_de)
    } else {
        if k.a >= 0.0 {
            return Err(StatOrbError::InvalidArgument(
                "hyperbolic orbit requires a < 0".into(),
            ));
        }
        let a_abs = -k.a;
        let ha = solve_kepler_hyperbolic(k.mean_anom, k.e)?;
        let sh = ha.sinh();
        let ch = ha.cosh();
        let half_sh = (0.5 * ha).sinh();
        let beta = (k.e * k.e - 1.0).sqrt();
        let q_peri = a_abs * (k.e - 1.0);
        let r = q_peri + 2.0 * a_abs * k.e * half_sh * half_sh;
        let x_p = q_peri - 2.0 * a_abs * half_sh * half_sh;
        let y_p = a_abs * beta * sh;
        let sqrt_mu_a = (mu * a_abs).sqrt();
        let vx_p = -(sqrt_mu_a / r) * sh;
        let vy_p = (sqrt_mu_a / r) * beta * ch;
        let n = (mu / (a_abs * a_abs * a_abs)).sqrt();

        let dxp_de = a_abs * (1.0 + a_abs * sh * sh / r);
        let dyp_de = -(a_abs * x_p * sh) / (beta * r);
        let dvxp_de = (sqrt_mu_a * a_abs * sh / (r * r)) * (ch + x_p / r);
        let dvyp_de = (sqrt_mu_a / r)
            * (k.e * ch / beta - a_abs * beta * sh * sh / r - a_abs * beta * x_p * ch / (r * r));

        (x_p, y_p, vx_p, vy_p, r, n, dxp_de, dyp_de, dvxp_de, dvyp_de)
    };

    let r_vec = p_vec * x_p + q_vec * y_p;
    let v_vec = p_vec * vx_p + q_vec * vy_p;
    let r3 = r * r * r;

    // Column 0: d/da
    let col_a = (r_vec / k.a, -v_vec / (2.0 * k.a));
    // Column 1: d/de
    let col_e = (
        p_vec * dxp_de + q_vec * dyp_de,
        p_vec * dvxp_de + q_vec * dvyp_de,
    );
    // Column 2: d/di
    let col_i = (
        w_vec * (x_p * sw + y_p * cw),
        w_vec * (vx_p * sw + vy_p * cw),
    );
    // Column 3: d/dOmega = z_hat x (r, v)
    let col_node = (
        Vec3::new(-r_vec.y(), r_vec.x(), 0.0),
        Vec3::new(-v_vec.y(), v_vec.x(), 0.0),
    );
    // Column 4: d/domega = W x (r, v)
    let col_peri = (w_vec.cross(r_vec), w_vec.cross(v_vec));
    // Column 5: d/dM = (1/n) * (v, -mu*r/r^3)
    let col_m = (v_vec / n, -r_vec * (mu / (n * r3)));

    Ok(mat6_from_state_columns([
        col_a, col_e, col_i, col_node, col_peri, col_m,
    ]))
}

/// Analytical 6x6 Jacobian `d(a, e, i, Omega, omega, M) / d(x, y, z, vx, vy, vz)`.
/// If `c.frame` is `Frame::Equatorial`, includes the exact frame rotation into J2000 Ecliptic.
pub fn jacobian_keplerian_wrt_cartesian(c: &CartesianElements, mu: f64) -> Result<Mat6> {
    let c_ecl = c.in_frame(Frame::Ecliptic);
    let kep = cartesian_to_keplerian(&c_ecl, mu)?;
    let j_ck = jacobian_cartesian_wrt_keplerian(&kep, mu)?;
    let j_kc_ecl = j_ck.inverse()?;
    if c.frame == Frame::Equatorial {
        Ok(j_kc_ecl.mul_mat(Frame::state_rotation_mat(
            Frame::Equatorial,
            Frame::Ecliptic,
        )))
    } else {
        Ok(j_kc_ecl)
    }
}

/// Analytical 6x6 Jacobian `d(x, y, z, vx, vy, vz) / d(q, e, i, Omega, omega, Tp)` in J2000 Ecliptic.
/// Uses universal Stumpff variables so it is exact and smooth across elliptic (`e < 1`),
/// exact parabolic (`e = 1`), and hyperbolic (`e > 1`) orbits.
pub fn jacobian_cartesian_wrt_cometary(
    c: &CometaryElements,
    epoch: Epoch,
    mu: f64,
) -> Result<Mat6> {
    if !mu.is_finite() || mu <= 0.0 {
        return Err(StatOrbError::InvalidArgument(format!(
            "mu must be positive (got {mu})"
        )));
    }
    if c.q <= 0.0 || c.e < 0.0 || !c.q.is_finite() || !c.e.is_finite() {
        return Err(StatOrbError::InvalidArgument(format!(
            "cometary Jacobian requires q > 0 and e >= 0 (got q={}, e={})",
            c.q, c.e
        )));
    }

    let dt = epoch.mjd_tt() - c.tp_mjd_tt;
    let chi = solve_universal_from_perihelion(c.q, c.e, dt, mu)?;
    let alpha = (1.0 - c.e) / c.q;
    let chi2 = chi * chi;
    let chi3 = chi2 * chi;
    let chi5 = chi3 * chi2;
    let z = alpha * chi2;

    let (c0, c1, c2, c3) = stumpff(z);
    let (dc0, dc1, dc2, dc3) = stumpff_deriv(z);

    let r = c.q + c.e * chi2 * c2;
    let x_p = c.q - chi2 * c2;
    let sp = (c.q * (1.0 + c.e)).sqrt();
    let y_p = sp * chi * c1;
    let sqrt_mu = mu.sqrt();
    let vx_p = -(sqrt_mu / r) * chi * c1;
    let vy_p = (sqrt_mu * sp / r) * c0;

    let (p_vec, q_vec, w_vec) = perifocal_basis(c.i, c.omega_node, c.arg_peri);
    let (sw, cw) = c.arg_peri.sin_cos();
    let r_vec = p_vec * x_p + q_vec * y_p;
    let v_vec = p_vec * vx_p + q_vec * vy_p;

    // Partial derivatives of universal anomaly chi with respect to q and e (holding dt fixed).
    let dchi_dq = -(chi - (c.e * alpha / c.q) * chi5 * dc3) / r;
    let dchi_de = -(chi3 * c3 - (c.e / c.q) * chi5 * dc3) / r;

    let dalpha_dq = -alpha / c.q;
    let dalpha_de = -1.0 / c.q;

    let dz_dq = dalpha_dq * chi2 + 2.0 * alpha * chi * dchi_dq;
    let dz_de = dalpha_de * chi2 + 2.0 * alpha * chi * dchi_de;

    let dsp_dq = (1.0 + c.e) / (2.0 * sp);
    let dsp_de = c.q / (2.0 * sp);

    // Column 0: d/dq
    let dr_dq = 1.0 + 2.0 * c.e * chi * dchi_dq * c2 + c.e * chi2 * dc2 * dz_dq;
    let dxp_dq = 1.0 - 2.0 * chi * dchi_dq * c2 - chi2 * dc2 * dz_dq;
    let dyp_dq = dsp_dq * chi * c1 + sp * dchi_dq * c1 + sp * chi * dc1 * dz_dq;
    let dvxp_dq = -(sqrt_mu / r) * (dchi_dq * c1 + chi * dc1 * dz_dq) - vx_p * (dr_dq / r);
    let dvyp_dq = (sqrt_mu / r) * (dsp_dq * c0 + sp * dc0 * dz_dq) - vy_p * (dr_dq / r);
    let col_q = (
        p_vec * dxp_dq + q_vec * dyp_dq,
        p_vec * dvxp_dq + q_vec * dvyp_dq,
    );

    // Column 1: d/de
    let dr_de = chi2 * c2 + 2.0 * c.e * chi * dchi_de * c2 + c.e * chi2 * dc2 * dz_de;
    let dxp_de = -2.0 * chi * dchi_de * c2 - chi2 * dc2 * dz_de;
    let dyp_de = dsp_de * chi * c1 + sp * dchi_de * c1 + sp * chi * dc1 * dz_de;
    let dvxp_de = -(sqrt_mu / r) * (dchi_de * c1 + chi * dc1 * dz_de) - vx_p * (dr_de / r);
    let dvyp_de = (sqrt_mu / r) * (dsp_de * c0 + sp * dc0 * dz_de) - vy_p * (dr_de / r);
    let col_e = (
        p_vec * dxp_de + q_vec * dyp_de,
        p_vec * dvxp_de + q_vec * dvyp_de,
    );

    // Column 2: d/di
    let col_i = (
        w_vec * (x_p * sw + y_p * cw),
        w_vec * (vx_p * sw + vy_p * cw),
    );
    // Column 3: d/dOmega
    let col_node = (
        Vec3::new(-r_vec.y(), r_vec.x(), 0.0),
        Vec3::new(-v_vec.y(), v_vec.x(), 0.0),
    );
    // Column 4: d/domega
    let col_peri = (w_vec.cross(r_vec), w_vec.cross(v_vec));
    // Column 5: d/dTp = -d/dt = (-v, +mu*r/r^3)
    let r3 = r * r * r;
    let col_tp = (-v_vec, r_vec * (mu / r3));

    Ok(mat6_from_state_columns([
        col_q, col_e, col_i, col_node, col_peri, col_tp,
    ]))
}

/// Analytical 6x6 Jacobian `d(q, e, i, Omega, omega, Tp) / d(x, y, z, vx, vy, vz)`.
/// If `c.frame` is `Frame::Equatorial`, includes the exact frame rotation into J2000 Ecliptic.
pub fn jacobian_cometary_wrt_cartesian(
    c: &CartesianElements,
    epoch: Epoch,
    mu: f64,
) -> Result<Mat6> {
    let c_ecl = c.in_frame(Frame::Ecliptic);
    let com = cartesian_to_cometary(&c_ecl, epoch, mu)?;
    let j_cc = jacobian_cartesian_wrt_cometary(&com, epoch, mu)?;
    let j_com_c_ecl = j_cc.inverse()?;
    if c.frame == Frame::Equatorial {
        Ok(j_com_c_ecl.mul_mat(Frame::state_rotation_mat(
            Frame::Equatorial,
            Frame::Ecliptic,
        )))
    } else {
        Ok(j_com_c_ecl)
    }
}

/// Linearly propagate a 6x6 covariance matrix through a Jacobian: `J * cov * J^T`.
#[inline]
pub fn transform_covariance(cov: &Mat6, jacobian: &Mat6) -> Mat6 {
    jacobian.mul_mat(*cov).mul_mat(jacobian.transpose())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{DEG_TO_RAD, GM_SUN};

    fn assert_cartesian_close(a: &CartesianElements, b: &CartesianElements, tol: f64, label: &str) {
        let b_same = b.in_frame(a.frame);
        let dp = (a.pos - b_same.pos).norm();
        let dv = (a.vel - b_same.vel).norm();
        assert!(
            dp < tol && dv < tol,
            "{label}: pos_err={dp:.3e}, vel_err={dv:.3e} (tol={tol:.1e})"
        );
    }

    fn assert_mat6_identity(m: Mat6, tol: f64, label: &str) {
        let mut max_err = 0.0_f64;
        for (i, row) in m.0.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                let target = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((val - target).abs());
            }
        }
        assert!(
            max_err < tol,
            "{label}: max |M - I| = {max_err:.3e} (tol={tol:.1e})"
        );
    }

    #[test]
    fn test_stumpff_continuity_and_identities() {
        // Exact values at z = 0.
        let (c0, c1, c2, c3) = stumpff(0.0);
        assert!((c0 - 1.0).abs() < 1e-16);
        assert!((c1 - 1.0).abs() < 1e-16);
        assert!((c2 - 0.5).abs() < 1e-16);
        assert!((c3 - 1.0 / 6.0).abs() < 1e-16);

        // Smoothness across z = +-0.1 boundary and identities c0 = 1 - z*c2, c1 = 1 - z*c3.
        for &z in &[
            -25.0, -1.0, -0.1000001, -0.0999999, -1e-4, -1e-8, 0.0, 1e-8, 1e-4, 0.0999999,
            0.1000001, 1.0, 25.0,
        ] {
            let (c0, c1, c2, c3) = stumpff(z);
            assert!(
                (c0 - (1.0 - z * c2)).abs() < 1e-14 * (1.0 + c0.abs()),
                "z={z}"
            );
            assert!(
                (c1 - (1.0 - z * c3)).abs() < 1e-14 * (1.0 + c1.abs()),
                "z={z}"
            );
        }

        // Check derivatives via central finite differences.
        for &z in &[-4.0, -0.05, 0.0, 0.05, 4.0] {
            let h = 1e-6;
            let p = stumpff(z + h);
            let m = stumpff(z - h);
            let d = stumpff_deriv(z);
            assert!((d.0 - (p.0 - m.0) / (2.0 * h)).abs() < 1e-9, "dc0 at z={z}");
            assert!((d.1 - (p.1 - m.1) / (2.0 * h)).abs() < 1e-9, "dc1 at z={z}");
            assert!((d.2 - (p.2 - m.2) / (2.0 * h)).abs() < 1e-9, "dc2 at z={z}");
            assert!((d.3 - (p.3 - m.3) / (2.0 * h)).abs() < 1e-9, "dc3 at z={z}");
        }
    }

    #[test]
    fn test_kepler_and_barker_solvers() {
        // Elliptic: circular through extreme eccentricity e = 0.999999.
        for &e in &[0.0, 0.1, 0.6, 0.99, 0.9999, 0.999999] {
            for &m in &[-10.0, -1.2, -1e-6, 0.0, 1e-8, 1e-4, 0.5, 2.5, PI, 5.0, 15.0] {
                let ea = solve_kepler_elliptic(m, e).unwrap();
                let res = (ea - e * ea.sin() - m).abs();
                assert!(res < 1e-14 * (1.0 + m.abs()), "e={e}, m={m}, res={res:.3e}");
            }
        }

        // Hyperbolic: near-parabolic e -> 1+ and large M.
        for &e in &[1.000001, 1.01, 1.8, 5.0] {
            for &m in &[-1e6, -50.0, -0.5, -1e-7, 0.0, 1e-7, 0.5, 50.0, 1e6] {
                let ha = solve_kepler_hyperbolic(m, e).unwrap();
                let res = (e * ha.sinh() - ha - m).abs();
                assert!(res < 1e-13 * (1.0 + m.abs()), "e={e}, m={m}, res={res:.3e}");
            }
        }

        // Parabolic Barker's equation.
        let q = 0.85;
        for &dt in &[-500.0, -10.0, -1e-6, 0.0, 1e-6, 10.0, 500.0] {
            let d = solve_barker_parabolic(dt, q, GM_SUN).unwrap();
            let rhs = (GM_SUN / (2.0 * q * q * q)).sqrt() * dt;
            let lhs = d + d * d * d / 3.0;
            assert!((lhs - rhs).abs() < 1e-14 * (1.0 + rhs.abs()), "dt={dt}");
        }
    }

    #[test]
    fn test_all_six_element_roundtrips() {
        let epoch = Epoch::J2000;
        let mu = GM_SUN;

        // 1. Circular equatorial (e = 0, i = 0)
        // 2. Eccentric inclined (e = 0.6, i = 45 deg)
        // 3. Retrograde inclined (e = 0.25, i = 160 deg)
        // 4. High-e elliptic (e = 0.95, i = 20 deg)
        let elliptic_cases = [
            (
                "circular_equatorial",
                KeplerianElements {
                    a: 1.5,
                    e: 0.0,
                    i: 0.0,
                    omega_node: 0.0,
                    arg_peri: 0.0,
                    mean_anom: 1.2345,
                },
            ),
            (
                "eccentric_inclined_45deg",
                KeplerianElements {
                    a: 2.35,
                    e: 0.6,
                    i: 45.0 * DEG_TO_RAD,
                    omega_node: 112.0 * DEG_TO_RAD,
                    arg_peri: 215.0 * DEG_TO_RAD,
                    mean_anom: 0.78,
                },
            ),
            (
                "retrograde_160deg",
                KeplerianElements {
                    a: 3.1,
                    e: 0.25,
                    i: 160.0 * DEG_TO_RAD,
                    omega_node: 35.0 * DEG_TO_RAD,
                    arg_peri: 300.0 * DEG_TO_RAD,
                    mean_anom: 4.9,
                },
            ),
            (
                "high_e_elliptic",
                KeplerianElements {
                    a: 5.2,
                    e: 0.95,
                    i: 20.0 * DEG_TO_RAD,
                    omega_node: 80.0 * DEG_TO_RAD,
                    arg_peri: 140.0 * DEG_TO_RAD,
                    mean_anom: 0.05,
                },
            ),
        ];

        for (name, kep) in elliptic_cases {
            let cart = keplerian_to_cartesian(&kep, mu).unwrap();

            // Cartesian <-> Equatorial frame round-trip
            let cart_eq = cart.in_frame(Frame::Equatorial);
            assert_cartesian_close(&cart, &cart_eq.in_frame(Frame::Ecliptic), 1e-14, name);

            // Keplerian round-trip
            let kep2 = cartesian_to_keplerian(&cart, mu).unwrap();
            let cart_from_kep = keplerian_to_cartesian(&kep2, mu).unwrap();
            assert_cartesian_close(&cart, &cart_from_kep, 1e-13, &format!("{name}/keplerian"));

            // Cometary round-trip
            let com = cartesian_to_cometary(&cart, epoch, mu).unwrap();
            let cart_from_com = cometary_to_cartesian(&com, epoch, mu).unwrap();
            assert_cartesian_close(&cart, &cart_from_com, 1e-13, &format!("{name}/cometary"));

            // Equinoctial round-trip (including exact e = 0, i = 0, and i = 160 deg!)
            let eq = cartesian_to_equinoctial(&cart, mu).unwrap();
            let cart_from_eq = equinoctial_to_cartesian(&eq, mu).unwrap();
            assert_cartesian_close(&cart, &cart_from_eq, 1e-13, &format!("{name}/equinoctial"));

            // Delaunay round-trip
            let del = cartesian_to_delaunay(&cart, mu).unwrap();
            let cart_from_del = delaunay_to_cartesian(&del, mu).unwrap();
            assert_cartesian_close(&cart, &cart_from_del, 1e-13, &format!("{name}/delaunay"));

            // Poincare round-trip
            let poi = cartesian_to_poincare(&cart, mu).unwrap();
            let cart_from_poi = poincare_to_cartesian(&poi, mu).unwrap();
            assert_cartesian_close(&cart, &cart_from_poi, 1e-13, &format!("{name}/poincare"));
        }

        // 5. Exact parabolic (e = 1.0) and near-parabolic (e = 1 +- 1e-11) via CometaryElements
        for &e_para in &[1.0 - 1e-11, 1.0, 1.0 + 1e-11] {
            let para = CometaryElements {
                q: 0.72,
                e: e_para,
                i: 63.0 * DEG_TO_RAD,
                omega_node: 145.0 * DEG_TO_RAD,
                arg_peri: 280.0 * DEG_TO_RAD,
                tp_mjd_tt: epoch.mjd_tt() - 42.5,
            };
            let cart_para = cometary_to_cartesian(&para, epoch, mu).unwrap();
            let para2 = cartesian_to_cometary(&cart_para, epoch, mu).unwrap();
            assert!((para.q - para2.q).abs() < 1e-13, "q err for e={e_para}");
            assert!((para.e - para2.e).abs() < 1e-13, "e err for e={e_para}");
            assert!(
                (para.tp_mjd_tt - para2.tp_mjd_tt).abs() < 1e-12,
                "tp err for e={e_para}"
            );
            let cart_para2 = cometary_to_cartesian(&para2, epoch, mu).unwrap();
            assert_cartesian_close(&cart_para, &cart_para2, 1e-13, "parabolic");
        }

        // 6. Hyperbolic interstellar (e = 1.8, like 1I/'Oumuamua / 2I/Borisov)
        let hyp = KeplerianElements {
            a: -1.25,
            e: 1.8,
            i: 122.7 * DEG_TO_RAD,
            omega_node: 24.6 * DEG_TO_RAD,
            arg_peri: 241.7 * DEG_TO_RAD,
            mean_anom: 0.85,
        };
        let cart_hyp = keplerian_to_cartesian(&hyp, mu).unwrap();
        let hyp2 = cartesian_to_keplerian(&cart_hyp, mu).unwrap();
        assert!((hyp.a - hyp2.a).abs() < 1e-13);
        assert!((hyp.e - hyp2.e).abs() < 1e-13);
        assert!((hyp.mean_anom - hyp2.mean_anom).abs() < 1e-13);
        let cart_hyp2 = keplerian_to_cartesian(&hyp2, mu).unwrap();
        assert_cartesian_close(&cart_hyp, &cart_hyp2, 1e-13, "hyperbolic/keplerian");

        let com_hyp = cartesian_to_cometary(&cart_hyp, epoch, mu).unwrap();
        let cart_hyp_com = cometary_to_cartesian(&com_hyp, epoch, mu).unwrap();
        assert_cartesian_close(&cart_hyp, &cart_hyp_com, 1e-13, "hyperbolic/cometary");

        let eq_hyp = cartesian_to_equinoctial(&cart_hyp, mu).unwrap();
        let cart_hyp_eq = equinoctial_to_cartesian(&eq_hyp, mu).unwrap();
        assert_cartesian_close(&cart_hyp, &cart_hyp_eq, 1e-13, "hyperbolic/equinoctial");
    }

    #[test]
    fn test_all_four_jacobians_finite_diff_and_inverse() {
        let epoch = Epoch::J2000;
        let mu = GM_SUN;

        // Test Keplerian Jacobians on BOTH elliptic and hyperbolic orbits (and Equatorial input!).
        let kep_cases = [
            (
                "elliptic",
                KeplerianElements {
                    a: 2.3,
                    e: 0.35,
                    i: 28.0 * DEG_TO_RAD,
                    omega_node: 110.0 * DEG_TO_RAD,
                    arg_peri: 205.0 * DEG_TO_RAD,
                    mean_anom: 1.15,
                },
            ),
            (
                "hyperbolic",
                KeplerianElements {
                    a: -1.4,
                    e: 1.75,
                    i: 118.0 * DEG_TO_RAD,
                    omega_node: 42.0 * DEG_TO_RAD,
                    arg_peri: 230.0 * DEG_TO_RAD,
                    mean_anom: 0.65,
                },
            ),
        ];

        for (name, kep) in kep_cases {
            let j_ck = jacobian_cartesian_wrt_keplerian(&kep, mu).unwrap();
            let base_v = kep.to_vec6();
            let h = 1e-7;
            for col in 0..6 {
                let mut vp = base_v;
                let mut vm = base_v;
                vp.0[col] += h;
                vm.0[col] -= h;
                let cp = keplerian_to_cartesian(&KeplerianElements::from_vec6(vp), mu)
                    .unwrap()
                    .to_vec6();
                let cm = keplerian_to_cartesian(&KeplerianElements::from_vec6(vm), mu)
                    .unwrap()
                    .to_vec6();
                for row in 0..6 {
                    let fd = (cp.0[row] - cm.0[row]) / (2.0 * h);
                    let err = (j_ck.0[row][col] - fd).abs();
                    assert!(
                        err < 1e-8 * (1.0 + fd.abs()),
                        "J_CK ({name}) [{row}][{col}]: anal={:.10e}, fd={:.10e}, err={:.3e}",
                        j_ck.0[row][col],
                        fd,
                        err
                    );
                }
            }

            // Check J_KC in Ecliptic and J_CK * J_KC = I.
            let cart_ecl = keplerian_to_cartesian(&kep, mu).unwrap();
            let j_kc = jacobian_keplerian_wrt_cartesian(&cart_ecl, mu).unwrap();
            assert_mat6_identity(j_ck.mul_mat(j_kc), 1e-12, &format!("J_CK*J_KC ({name})"));

            // Finite-difference check of J_KC directly in Equatorial frame!
            let cart_eq = cart_ecl.in_frame(Frame::Equatorial);
            let j_kc_eq = jacobian_keplerian_wrt_cartesian(&cart_eq, mu).unwrap();
            let c_base = cart_eq.to_vec6();
            for col in 0..6 {
                let step = if col < 3 { 1e-6 } else { 1e-7 };
                let mut vp = c_base;
                let mut vm = c_base;
                vp.0[col] += step;
                vm.0[col] -= step;
                let kp = cartesian_to_keplerian(
                    &CartesianElements::from_vec6(vp, Frame::Equatorial),
                    mu,
                )
                .unwrap()
                .to_vec6();
                let km = cartesian_to_keplerian(
                    &CartesianElements::from_vec6(vm, Frame::Equatorial),
                    mu,
                )
                .unwrap()
                .to_vec6();
                for row in 0..6 {
                    let fd = (kp.0[row] - km.0[row]) / (2.0 * step);
                    let err = (j_kc_eq.0[row][col] - fd).abs();
                    assert!(
                        err < 1e-8 * (1.0 + fd.abs()),
                        "J_KC_eq ({name}) [{row}][{col}]: anal={:.10e}, fd={:.10e}, err={:.3e}",
                        j_kc_eq.0[row][col],
                        fd,
                        err
                    );
                }
            }
        }

        // Test Cometary Jacobians across elliptic, EXACT parabolic (e = 1.0), and hyperbolic!
        let com_cases = [
            (
                "elliptic",
                CometaryElements {
                    q: 1.15,
                    e: 0.45,
                    i: 22.0 * DEG_TO_RAD,
                    omega_node: 75.0 * DEG_TO_RAD,
                    arg_peri: 155.0 * DEG_TO_RAD,
                    tp_mjd_tt: epoch.mjd_tt() - 85.0,
                },
            ),
            (
                "parabolic",
                CometaryElements {
                    q: 0.82,
                    e: 1.0,
                    i: 55.0 * DEG_TO_RAD,
                    omega_node: 130.0 * DEG_TO_RAD,
                    arg_peri: 260.0 * DEG_TO_RAD,
                    tp_mjd_tt: epoch.mjd_tt() - 35.0,
                },
            ),
            (
                "hyperbolic",
                CometaryElements {
                    q: 0.95,
                    e: 1.85,
                    i: 112.0 * DEG_TO_RAD,
                    omega_node: 19.0 * DEG_TO_RAD,
                    arg_peri: 310.0 * DEG_TO_RAD,
                    tp_mjd_tt: epoch.mjd_tt() + 28.0,
                },
            ),
        ];

        for (name, com) in com_cases {
            let j_cc = jacobian_cartesian_wrt_cometary(&com, epoch, mu).unwrap();
            let base_v = com.to_vec6();
            for col in 0..6 {
                let h = if col == 5 { 1e-5 } else { 1e-7 };
                let mut vp = base_v;
                let mut vm = base_v;
                vp.0[col] += h;
                vm.0[col] -= h;
                let cp = cometary_to_cartesian(&CometaryElements::from_vec6(vp), epoch, mu)
                    .unwrap()
                    .to_vec6();
                let cm = cometary_to_cartesian(&CometaryElements::from_vec6(vm), epoch, mu)
                    .unwrap()
                    .to_vec6();
                for row in 0..6 {
                    let fd = (cp.0[row] - cm.0[row]) / (2.0 * h);
                    let err = (j_cc.0[row][col] - fd).abs();
                    assert!(
                        err < 1e-8 * (1.0 + fd.abs()),
                        "J_CCom ({name}) [{row}][{col}]: anal={:.10e}, fd={:.10e}, err={:.3e}",
                        j_cc.0[row][col],
                        fd,
                        err
                    );
                }
            }

            let cart_ecl = cometary_to_cartesian(&com, epoch, mu).unwrap();
            let j_com_c = jacobian_cometary_wrt_cartesian(&cart_ecl, epoch, mu).unwrap();
            assert_mat6_identity(
                j_cc.mul_mat(j_com_c),
                1e-12,
                &format!("J_CCom*J_ComC ({name})"),
            );

            // Finite-difference check of J_ComC directly in Equatorial frame
            // (using a small epoch origin to avoid 51544.5 MJD ULP cancellation in finite differences).
            let epoch_fd = Epoch::from_mjd(100.0, crate::time::TimeScale::Tt);
            let com_fd = CometaryElements {
                tp_mjd_tt: epoch_fd.mjd_tt() - (epoch.mjd_tt() - com.tp_mjd_tt),
                ..com
            };
            let cart_eq = cometary_to_cartesian(&com_fd, epoch_fd, mu)
                .unwrap()
                .in_frame(Frame::Equatorial);
            let j_com_c_eq = jacobian_cometary_wrt_cartesian(&cart_eq, epoch_fd, mu).unwrap();
            let c_base = cart_eq.to_vec6();
            for col in 0..6 {
                let step = if col < 3 { 1e-6 } else { 1e-7 };
                let mut vp = c_base;
                let mut vm = c_base;
                vp.0[col] += step;
                vm.0[col] -= step;
                let comp = cartesian_to_cometary(
                    &CartesianElements::from_vec6(vp, Frame::Equatorial),
                    epoch_fd,
                    mu,
                )
                .unwrap()
                .to_vec6();
                let comm = cartesian_to_cometary(
                    &CartesianElements::from_vec6(vm, Frame::Equatorial),
                    epoch_fd,
                    mu,
                )
                .unwrap()
                .to_vec6();
                for row in 0..6 {
                    let fd = (comp.0[row] - comm.0[row]) / (2.0 * step);
                    let err = (j_com_c_eq.0[row][col] - fd).abs();
                    assert!(
                        err < 1e-8 * (1.0 + fd.abs()),
                        "J_ComC_eq ({name}) [{row}][{col}]: anal={:.10e}, fd={:.10e}, err={:.3e}",
                        j_com_c_eq.0[row][col],
                        fd,
                        err
                    );
                }
            }

            // Check covariance transformation round-trip: J_inv * (J * C * J^T) * J_inv^T = C.
            let mut cov = Mat6::ZERO;
            for (i, row) in cov.0.iter_mut().enumerate() {
                row[i] = 1e-6 * (i as f64 + 1.0);
            }
            let cov_cart = transform_covariance(&cov, &j_cc);
            let cov_back = transform_covariance(&cov_cart, &j_com_c);
            for i in 0..6 {
                for j in 0..6 {
                    assert!(
                        (cov_back.0[i][j] - cov.0[i][j]).abs() < 1e-15,
                        "covariance roundtrip ({name}) [{i}][{j}]"
                    );
                }
            }
        }
    }
}
