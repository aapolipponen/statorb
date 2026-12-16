//! Dynamical and photometric analysis: MOID, Tisserand parameter, Jacobi constant,
//! orbital classification (NEO/MBA/TNO/etc.), and H-G / H-G1-G2 phase curves.

use crate::constants::{wrap_two_pi, DEG_TO_RAD, TWO_PI};
use crate::elements::{perifocal_basis, KeplerianElements};
use crate::error::{Result, StatOrbError};
use crate::linalg::Vec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Small-body dynamical classification (standard JPL SBDB / MPC boundaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OrbitClass {
    Atira,
    Aten,
    Apollo,
    Amor,
    MarsCrosser,
    InnerMainBelt,
    MainBelt,
    OuterMainBelt,
    JupiterTrojan,
    Centaur,
    TransNeptunian,
    Hyperbolic,
    Comet,
    Other,
}

/// Compute Tisserand parameter with respect to a perturbing planet of semimajor axis `a_planet` (AU).
pub fn tisserand_parameter(k: &KeplerianElements, a_planet: f64) -> f64 {
    if k.a <= 0.0 || a_planet <= 0.0 {
        return f64::NAN;
    }
    a_planet / k.a + 2.0 * ((k.a / a_planet) * (1.0 - k.e * k.e).max(0.0)).sqrt() * k.i.cos()
}

/// Compute the normalized circular restricted three-body Jacobi constant `C_J` in units
/// where `a_planet = 1` and `G(M_sun + M_planet) = 1`, with planet mass ratio
/// `mu_ratio = M_planet / (M_sun + M_planet)`.
///
/// Reduces exactly to `tisserand_parameter(k, a_planet)` in the limit `mu_ratio -> 0`.
pub fn jacobi_constant(k: &KeplerianElements, a_planet: f64, mu_ratio: f64) -> f64 {
    if a_planet <= 0.0
        || !a_planet.is_finite()
        || !mu_ratio.is_finite()
        || !(0.0..1.0).contains(&mu_ratio)
        || !k.a.is_finite()
        || !k.e.is_finite()
        || !k.i.is_finite()
        || k.a == 0.0
    {
        return f64::NAN;
    }
    let mu1 = 1.0 - mu_ratio;
    let alpha = k.a / a_planet;
    let p_norm = (k.a * (1.0 - k.e * k.e)) / a_planet;
    if p_norm < 0.0 {
        return f64::NAN;
    }
    mu1 / alpha + 2.0 * (mu1 * p_norm).sqrt() * k.i.cos()
}

/// Classify an orbit based on standard MPC / JPL SBDB dynamical boundaries.
pub fn classify_orbit(k: &KeplerianElements) -> OrbitClass {
    if !k.a.is_finite() || !k.e.is_finite() || k.e < 0.0 {
        return OrbitClass::Other;
    }
    if k.e >= 1.0 || k.a <= 0.0 {
        return OrbitClass::Hyperbolic;
    }

    let a = k.a;
    let e = k.e;
    let q = a * (1.0 - e);
    let big_q = a * (1.0 + e);

    // Near-Earth Objects (q <= 1.3 AU)
    if q <= 1.3 {
        if a < 1.0 {
            if big_q < 0.983 {
                return OrbitClass::Atira;
            } else {
                return OrbitClass::Aten;
            }
        } else if q < 1.017 {
            return OrbitClass::Apollo;
        } else {
            return OrbitClass::Amor;
        }
    }

    // Mars-crossers: 1.3 < q < 1.666 AU and a < 3.2 AU
    if q < 1.666 && a < 3.2 {
        return OrbitClass::MarsCrosser;
    }

    // Inner, Main, and Outer Main Belt
    if a < 2.0 {
        return OrbitClass::InnerMainBelt;
    }
    if a <= 3.2 {
        return OrbitClass::MainBelt;
    }
    if a < 4.6 {
        return OrbitClass::OuterMainBelt;
    }

    // Jupiter Trojans: 4.6 <= a <= 5.5 AU and e < 0.3
    if a <= 5.5 {
        if e < 0.3 {
            return OrbitClass::JupiterTrojan;
        } else {
            return OrbitClass::Comet;
        }
    }

    // Centaurs: 5.5 < a <= 30.1 AU
    if a <= 30.1 {
        return OrbitClass::Centaur;
    }

    // Trans-Neptunian Objects: a > 30.1 AU
    OrbitClass::TransNeptunian
}

/// Internal helper for MOID: precomputed conic geometry in 3D space.
struct Conic3D {
    p: f64,
    e: f64,
    p_vec: Vec3,
    q_vec: Vec3,
    w_vec: Vec3,
    f_max: Option<f64>,
}

impl Conic3D {
    fn from_keplerian(k: &KeplerianElements) -> Result<Self> {
        if !k.a.is_finite()
            || !k.e.is_finite()
            || !k.i.is_finite()
            || !k.omega_node.is_finite()
            || !k.arg_peri.is_finite()
            || k.e < 0.0
        {
            return Err(StatOrbError::InvalidArgument(
                "invalid Keplerian elements for MOID".into(),
            ));
        }
        let p = k.a * (1.0 - k.e * k.e);
        if p <= 0.0 || !p.is_finite() {
            return Err(StatOrbError::InvalidArgument(format!(
                "invalid semi-latus rectum p={p} in MOID (a={}, e={})",
                k.a, k.e
            )));
        }
        let (p_vec, q_vec, w_vec) = perifocal_basis(k.i, k.omega_node, k.arg_peri);
        let f_max = if k.e > 1.0 {
            Some((-1.0 / k.e).acos() - 1e-6)
        } else {
            None
        };
        Ok(Self {
            p,
            e: k.e,
            p_vec,
            q_vec,
            w_vec,
            f_max,
        })
    }

    #[inline]
    fn pos(&self, f: f64) -> Vec3 {
        let (sf, cf) = f.sin_cos();
        let r = self.p / (1.0 + self.e * cf);
        self.p_vec * (r * cf) + self.q_vec * (r * sf)
    }

    /// Position, first derivative dr/df, and second derivative d2r/df2 with respect to true anomaly f.
    #[inline]
    fn pos_and_derivs(&self, f: f64) -> (Vec3, Vec3, Vec3) {
        let (sf, cf) = f.sin_cos();
        let u = self.p_vec * cf + self.q_vec * sf;
        let w_perp = self.p_vec * (-sf) + self.q_vec * cf;

        let d = 1.0 + self.e * cf;
        let inv_d = 1.0 / d;
        let r = self.p * inv_d;
        let e_sf = self.e * sf;
        let rp = r * e_sf * inv_d;
        let rpp = r * (self.e * cf * inv_d + 2.0 * e_sf * e_sf * inv_d * inv_d);

        let pos = u * r;
        let dpos = u * rp + w_perp * r;
        let ddpos = u * (rpp - r) + w_perp * (2.0 * rp);
        (pos, dpos, ddpos)
    }

    #[inline]
    fn clamp_f(&self, f: f64) -> f64 {
        match self.f_max {
            Some(lim) => f.clamp(-lim, lim),
            None => wrap_two_pi(f),
        }
    }

    #[inline]
    fn sample_grid(&self, n: usize) -> Vec<f64> {
        match self.f_max {
            Some(lim) => {
                let bound = 0.98 * lim;
                (0..n)
                    .map(|i| -bound + 2.0 * bound * (i as f64) / ((n - 1) as f64))
                    .collect()
            }
            None => (0..n).map(|i| TWO_PI * (i as f64) / (n as f64)).collect(),
        }
    }
}

/// Damped Newton / Levenberg-Marquardt minimization of `F(f1, f2) = 0.5 * |r1(f1) - r2(f2)|^2`.
fn refine_moid_start(c1: &Conic3D, c2: &Conic3D, mut f1: f64, mut f2: f64) -> f64 {
    f1 = c1.clamp_f(f1);
    f2 = c2.clamp_f(f2);

    let mut lambda = 0.0_f64;
    for _ in 0..80 {
        let (r1, dr1, ddr1) = c1.pos_and_derivs(f1);
        let (r2, dr2, ddr2) = c2.pos_and_derivs(f2);
        let diff = r1 - r2;
        let f_val = 0.5 * diff.norm_sq();

        let g1 = diff.dot(dr1);
        let g2 = -diff.dot(dr2);
        let g_norm = g1.hypot(g2);
        if g_norm <= 1e-15 * (1.0 + f_val) {
            return diff.norm_sq();
        }

        let h11 = dr1.norm_sq() + diff.dot(ddr1);
        let h22 = dr2.norm_sq() - diff.dot(ddr2);
        let h12 = -dr1.dot(dr2);

        // Compute smallest eigenvalue of 2x2 symmetric Hessian H to ensure positive-definiteness.
        let trace = h11 + h22;
        let disc = ((h11 - h22) * (h11 - h22) + 4.0 * h12 * h12).sqrt();
        let min_eig = 0.5 * (trace - disc);
        let mut reg = if min_eig <= 1e-14 {
            lambda.max(-min_eig + 1e-8 * (1.0 + trace.abs()))
        } else {
            lambda
        };

        let mut accepted = false;
        for _ in 0..25 {
            let a11 = h11 + reg;
            let a22 = h22 + reg;
            let det = a11 * a22 - h12 * h12;
            if det > 1e-30 && a11 > 0.0 && a22 > 0.0 {
                let mut df1 = -(a22 * g1 - h12 * g2) / det;
                let mut df2 = -(-h12 * g1 + a11 * g2) / det;

                let step_norm = df1.hypot(df2);
                if step_norm > 0.5 {
                    let s = 0.5 / step_norm;
                    df1 *= s;
                    df2 *= s;
                }

                let nf1 = c1.clamp_f(f1 + df1);
                let nf2 = c2.clamp_f(f2 + df2);
                let ndiff = c1.pos(nf1) - c2.pos(nf2);
                let nf_val = 0.5 * ndiff.norm_sq();

                if nf_val <= f_val + 1e-30 {
                    let actual_step = df1.hypot(df2);
                    f1 = nf1;
                    f2 = nf2;
                    lambda = if reg > 1e-14 { reg * 0.25 } else { 0.0 };
                    accepted = true;
                    if actual_step < 1e-15 {
                        return ndiff.norm_sq();
                    }
                    break;
                }
            }
            reg = if reg == 0.0 { 1e-8 } else { reg * 10.0 };
        }

        if !accepted {
            return diff.norm_sq();
        }
    }

    (c1.pos(f1) - c2.pos(f2)).norm_sq()
}

/// Compute Minimum Orbit Intersection Distance (MOID) in AU between two Keplerian orbits
/// to `< 1e-11` AU using a dense coarse grid + mutual-node seeds + multi-start damped Newton
/// minimization on squared distance `D^2(f1, f2)`.
pub fn moid(orb1: &KeplerianElements, orb2: &KeplerianElements) -> Result<f64> {
    let c1 = Conic3D::from_keplerian(orb1)?;
    let c2 = Conic3D::from_keplerian(orb2)?;

    const N: usize = 90;
    let f1_grid = c1.sample_grid(N);
    let f2_grid = c2.sample_grid(N);
    let pos1: Vec<Vec3> = f1_grid.iter().map(|&f| c1.pos(f)).collect();
    let pos2: Vec<Vec3> = f2_grid.iter().map(|&f| c2.pos(f)).collect();

    let mut d2 = vec![0.0_f64; N * N];
    for (i, &p1) in pos1.iter().enumerate() {
        let row = i * N;
        for (j, &p2) in pos2.iter().enumerate() {
            d2[row + j] = (p1 - p2).norm_sq();
        }
    }

    let wrap1 = c1.f_max.is_none();
    let wrap2 = c2.f_max.is_none();

    let mut candidates: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..N {
        for j in 0..N {
            let val = d2[i * N + j];
            let mut is_min = true;
            'nbr: for di in -1_isize..=1 {
                let ni = i as isize + di;
                let ii = if wrap1 {
                    ni.rem_euclid(N as isize) as usize
                } else if ni < 0 || ni >= N as isize {
                    continue;
                } else {
                    ni as usize
                };
                for dj in -1_isize..=1 {
                    if di == 0 && dj == 0 {
                        continue;
                    }
                    let nj = j as isize + dj;
                    let jj = if wrap2 {
                        nj.rem_euclid(N as isize) as usize
                    } else if nj < 0 || nj >= N as isize {
                        continue;
                    } else {
                        nj as usize
                    };
                    if d2[ii * N + jj] < val {
                        is_min = false;
                        break 'nbr;
                    }
                }
            }
            if is_min {
                candidates.push((val, f1_grid[i], f2_grid[j]));
            }
        }
    }

    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.truncate(24);

    // Add exact mutual line-of-nodes seeds (captures narrow close approaches even at high e).
    let line_of_nodes = c1.w_vec.cross(c2.w_vec);
    if line_of_nodes.norm() > 1e-12 {
        let l_hat = line_of_nodes / line_of_nodes.norm();
        let f1_asc = l_hat.dot(c1.q_vec).atan2(l_hat.dot(c1.p_vec));
        let f2_asc = l_hat.dot(c2.q_vec).atan2(l_hat.dot(c2.p_vec));
        let f1_desc = f1_asc + PI;
        let f2_desc = f2_asc + PI;
        candidates.push((0.0, f1_asc, f2_asc));
        candidates.push((0.0, f1_desc, f2_desc));
    }

    // Add perihelion-perihelion seed.
    candidates.push((0.0, 0.0, 0.0));

    let mut best_d2 = f64::INFINITY;
    for &(_, s1, s2) in &candidates {
        let d2_min = refine_moid_start(&c1, &c2, s1, s2);
        if d2_min < best_d2 {
            best_d2 = d2_min;
        }
    }

    Ok(best_d2.max(0.0).sqrt())
}

/// Exact Bowell et al. (1989) phase basis functions `(Phi_1(alpha), Phi_2(alpha))`
/// using the full W-blended short/long phase angle formulation (Asteroids II, eqs. A5-A7).
pub fn bowell_phi1_phi2(phase_rad: f64) -> (f64, f64) {
    let alpha = phase_rad.abs();
    if alpha == 0.0 {
        return (1.0, 1.0);
    }
    let tan_half = (0.5 * alpha).tan();
    let sin_a = alpha.sin();

    let w = (-90.56 * tan_half * tan_half).exp();
    let denom = 0.119 + 1.341 * sin_a - 0.754 * sin_a * sin_a;

    let phi1_s = 1.0 - (0.986 * sin_a) / denom;
    let phi1_l = (-3.332 * tan_half.powf(0.631)).exp();
    let phi1 = w * phi1_s + (1.0 - w) * phi1_l;

    let phi2_s = 1.0 - (0.238 * sin_a) / denom;
    let phi2_l = (-1.862 * tan_half.powf(1.218)).exp();
    let phi2 = w * phi2_s + (1.0 - w) * phi2_l;

    (phi1, phi2)
}

/// Bowell et al. (1989) H-G apparent magnitude model.
///
/// `V = H + 5*log10(r_helio * delta) - 2.5*log10((1 - G)*Phi_1(alpha) + G*Phi_2(alpha))`
pub fn apparent_magnitude_hg(h: f64, g: f64, r_helio: f64, delta: f64, phase_rad: f64) -> f64 {
    if r_helio <= 0.0 || delta <= 0.0 || phase_rad < 0.0 || phase_rad >= PI {
        return f64::NAN;
    }
    let (phi1, phi2) = bowell_phi1_phi2(phase_rad);
    let phase_func = (1.0 - g) * phi1 + g * phi2;
    if phase_func <= 0.0 || !phase_func.is_finite() {
        return f64::NAN;
    }
    h + 5.0 * (r_helio * delta).log10() - 2.5 * phase_func.log10()
}

/// Clamped cubic spline evaluator for Muinonen et al. (2010) basis functions.
struct ClampedCubicSpline {
    x: Vec<f64>,
    y: Vec<f64>,
    m: Vec<f64>, // second derivatives at knots
}

impl ClampedCubicSpline {
    fn new(x: &[f64], y: &[f64], dy_left: f64, dy_right: f64) -> Self {
        let n = x.len();
        assert!(n >= 2 && y.len() == n);
        let mut h = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = x[i + 1] - x[i];
        }

        // Tridiagonal system A * m = rhs (lower a, diag b, upper c).
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut c = vec![0.0; n];
        let mut rhs = vec![0.0; n];

        b[0] = 2.0 * h[0];
        c[0] = h[0];
        rhs[0] = 6.0 * ((y[1] - y[0]) / h[0] - dy_left);

        for i in 1..(n - 1) {
            a[i] = h[i - 1];
            b[i] = 2.0 * (h[i - 1] + h[i]);
            c[i] = h[i];
            rhs[i] = 6.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1]);
        }

        a[n - 1] = h[n - 2];
        b[n - 1] = 2.0 * h[n - 2];
        rhs[n - 1] = 6.0 * (dy_right - (y[n - 1] - y[n - 2]) / h[n - 2]);

        // Thomas algorithm.
        for i in 1..n {
            let factor = a[i] / b[i - 1];
            b[i] -= factor * c[i - 1];
            rhs[i] -= factor * rhs[i - 1];
        }
        let mut m = vec![0.0; n];
        m[n - 1] = rhs[n - 1] / b[n - 1];
        for i in (0..(n - 1)).rev() {
            m[i] = (rhs[i] - c[i] * m[i + 1]) / b[i];
        }

        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            m,
        }
    }

    fn eval(&self, x_val: f64) -> f64 {
        let n = self.x.len();
        if x_val <= self.x[0] {
            return self.y[0];
        }
        if x_val >= self.x[n - 1] {
            return self.y[n - 1];
        }
        let mut lo = 0;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.x[mid] <= x_val {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = self.x[hi] - self.x[lo];
        let t = x_val - self.x[lo];
        let u = self.x[hi] - x_val;
        (self.m[lo] * u * u * u + self.m[hi] * t * t * t) / (6.0 * h)
            + (self.y[lo] / h - self.m[lo] * h / 6.0) * u
            + (self.y[hi] / h - self.m[hi] * h / 6.0) * t
    }
}

struct MuinonenSplines {
    phi1: ClampedCubicSpline,
    phi2: ClampedCubicSpline,
    phi3: ClampedCubicSpline,
}

fn muinonen_splines() -> &'static MuinonenSplines {
    static SPLINES: OnceLock<MuinonenSplines> = OnceLock::new();
    SPLINES.get_or_init(|| {
        // Muinonen et al. (2010), Icarus 209, 542-555, Table 1 (IAU 2012 standard).
        let x12: Vec<f64> = [7.5, 30.0, 60.0, 90.0, 120.0, 150.0]
            .iter()
            .map(|&d| d * DEG_TO_RAD)
            .collect();
        let y1 = [
            0.75,
            0.33486016,
            0.13410560,
            0.051104756,
            0.021465687,
            0.0036396989,
        ];
        let y2 = [
            0.925,
            0.62884169,
            0.31755495,
            0.12716367,
            0.022373903,
            1.6505689e-4,
        ];

        let x3: Vec<f64> = [0.0, 0.3, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 30.0]
            .iter()
            .map(|&d| d * DEG_TO_RAD)
            .collect();
        let y3 = [
            1.0, 0.83381185, 0.57735424, 0.42144772, 0.23174230, 0.10348178, 0.06173347,
            0.01610701, 0.0,
        ];

        MuinonenSplines {
            phi1: ClampedCubicSpline::new(&x12, &y1, -6.0 / PI, -0.091328612),
            phi2: ClampedCubicSpline::new(&x12, &y2, -9.0 / (5.0 * PI), -8.6573138e-8),
            phi3: ClampedCubicSpline::new(&x3, &y3, -0.10630097, 0.0),
        }
    })
}

/// Evaluate Muinonen et al. (2010) IAU standard cubic-spline basis functions
/// `(Phi_1(alpha), Phi_2(alpha), Phi_3(alpha))` at phase angle `phase_rad` (radians, `0..=150 deg`).
pub fn muinonen_phi1_phi2_phi3(phase_rad: f64) -> (f64, f64, f64) {
    let alpha = phase_rad.abs();
    let splines = muinonen_splines();
    let knot_7_5 = 7.5 * DEG_TO_RAD;
    let knot_30 = 30.0 * DEG_TO_RAD;

    let phi1 = if alpha <= knot_7_5 {
        1.0 - (6.0 / PI) * alpha
    } else {
        splines.phi1.eval(alpha)
    };

    let phi2 = if alpha <= knot_7_5 {
        1.0 - (9.0 / (5.0 * PI)) * alpha
    } else {
        splines.phi2.eval(alpha)
    };

    let phi3 = if alpha >= knot_30 {
        0.0
    } else {
        splines.phi3.eval(alpha)
    };

    (phi1, phi2, phi3)
}

/// Muinonen et al. (2010) H-G1-G2 apparent magnitude model (IAU 2012 standard).
///
/// `V = H + 5*log10(r_helio * delta) - 2.5*log10(G1*Phi_1(alpha) + G2*Phi_2(alpha) + (1 - G1 - G2)*Phi_3(alpha))`
pub fn apparent_magnitude_hg1g2(
    h: f64,
    g1: f64,
    g2: f64,
    r_helio: f64,
    delta: f64,
    phase_rad: f64,
) -> f64 {
    if r_helio <= 0.0 || delta <= 0.0 || phase_rad < 0.0 || phase_rad > 150.0 * DEG_TO_RAD + 1e-12 {
        return f64::NAN;
    }
    let (phi1, phi2, phi3) = muinonen_phi1_phi2_phi3(phase_rad);
    let phase_func = g1 * phi1 + g2 * phi2 + (1.0 - g1 - g2) * phi3;
    if phase_func <= 0.0 || !phase_func.is_finite() {
        return f64::NAN;
    }
    h + 5.0 * (r_helio * delta).log10() - 2.5 * phase_func.log10()
}

/// Fit Bowell et al. (1989) `(H, G)` phase curve parameters to observed apparent magnitudes.
///
/// Returns `(H, G, rms_mag)` minimizing squared magnitude residuals.
/// If `fixed_g` is `Some(g)`, holds `G = g` fixed and solves analytically for `H`.
/// If `fixed_g` is `None`, computes the exact linear-flux Bowell initial estimate and refines
/// `(H, G)` via damped Gauss-Newton in magnitude space.
pub fn fit_hg_phase_curve(
    r_helio: &[f64],
    delta: &[f64],
    phase_rad: &[f64],
    v_mag: &[f64],
    fixed_g: Option<f64>,
) -> Result<(f64, f64, f64)> {
    let n = r_helio.len();
    if delta.len() != n || phase_rad.len() != n || v_mag.len() != n {
        return Err(StatOrbError::InvalidArgument(
            "all input slices in fit_hg_phase_curve must have equal length".into(),
        ));
    }
    let min_obs = if fixed_g.is_some() { 1 } else { 2 };
    if n < min_obs {
        return Err(StatOrbError::InsufficientData(format!(
            "fit_hg_phase_curve requires at least {min_obs} observations (got {n})"
        )));
    }

    let mut v_red = Vec::with_capacity(n);
    let mut phi1s = Vec::with_capacity(n);
    let mut phi2s = Vec::with_capacity(n);
    for i in 0..n {
        if r_helio[i] <= 0.0
            || delta[i] <= 0.0
            || phase_rad[i] < 0.0
            || phase_rad[i] >= PI
            || !v_mag[i].is_finite()
        {
            return Err(StatOrbError::InvalidArgument(format!(
                "invalid photometric observation at index {i}"
            )));
        }
        v_red.push(v_mag[i] - 5.0 * (r_helio[i] * delta[i]).log10());
        let (p1, p2) = bowell_phi1_phi2(phase_rad[i]);
        phi1s.push(p1);
        phi2s.push(p2);
    }

    if let Some(g) = fixed_g {
        let mut h_sum = 0.0;
        let mut h_vals = Vec::with_capacity(n);
        for i in 0..n {
            let pf = (1.0 - g) * phi1s[i] + g * phi2s[i];
            if pf <= 0.0 || !pf.is_finite() {
                return Err(StatOrbError::InvalidArgument(format!(
                    "non-positive phase function for fixed G={g} at index {i}"
                )));
            }
            let hi = v_red[i] + 2.5 * pf.log10();
            h_sum += hi;
            h_vals.push(hi);
        }
        let h = h_sum / (n as f64);
        let mse: f64 = h_vals.iter().map(|&hi| (hi - h) * (hi - h)).sum::<f64>() / (n as f64);
        return Ok((h, g, mse.sqrt()));
    }

    // Exact linear least squares in flux space: F_i = 10^(-0.4 * V_red_i) = a1*Phi1_i + a2*Phi2_i.
    let (mut s11, mut s12, mut s22, mut b1, mut b2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let flux = 10.0_f64.powf(-0.4 * v_red[i]);
        let p1 = phi1s[i];
        let p2 = phi2s[i];
        s11 += p1 * p1;
        s12 += p1 * p2;
        s22 += p2 * p2;
        b1 += p1 * flux;
        b2 += p2 * flux;
    }
    let det = s11 * s22 - s12 * s12;
    if det.abs() < 1e-24 {
        return Err(StatOrbError::Singular(
            "degenerate phase-angle coverage in fit_hg_phase_curve (need distinct phase angles)"
                .into(),
        ));
    }
    let a1 = (s22 * b1 - s12 * b2) / det;
    let a2 = (-s12 * b1 + s11 * b2) / det;
    let a_sum = a1 + a2;
    if a_sum <= 0.0 || !a_sum.is_finite() {
        return Err(StatOrbError::ConvergenceFailure(
            "linear flux estimate produced non-positive zero-phase flux".into(),
        ));
    }

    let mut h = -2.5 * a_sum.log10();
    let mut g = a2 / a_sum;

    // Refine (H, G) with damped Gauss-Newton minimizing sum (V_model - V_obs)^2.
    let ln10 = std::f64::consts::LN_10;
    let eval_cost = |h_try: f64, g_try: f64| -> Option<f64> {
        let mut cost = 0.0;
        for i in 0..n {
            let pf = (1.0 - g_try) * phi1s[i] + g_try * phi2s[i];
            if pf <= 0.0 || !pf.is_finite() {
                return None;
            }
            let r = (h_try - 2.5 * pf.log10()) - v_red[i];
            cost += r * r;
        }
        Some(cost)
    };

    let mut cost = eval_cost(h, g).ok_or_else(|| {
        StatOrbError::ConvergenceFailure(
            "initial (H, G) estimate has non-positive phase function".into(),
        )
    })?;
    let mut lambda = 1e-10;

    for _ in 0..50 {
        let (mut j11, mut j12, mut j22, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let pf = (1.0 - g) * phi1s[i] + g * phi2s[i];
            let resid = (h - 2.5 * pf.log10()) - v_red[i];
            let dh = 1.0;
            let dg = -(2.5 / ln10) * (phi2s[i] - phi1s[i]) / pf;
            j11 += dh * dh;
            j12 += dh * dg;
            j22 += dg * dg;
            r1 += dh * resid;
            r2 += dg * resid;
        }

        let mut improved = false;
        for _ in 0..15 {
            let a11 = j11 + lambda;
            let a22 = j22 + lambda;
            let d = a11 * a22 - j12 * j12;
            if d > 1e-30 {
                let dh = -(a22 * r1 - j12 * r2) / d;
                let dg = -(-j12 * r1 + a11 * r2) / d;
                if let Some(new_cost) = eval_cost(h + dh, g + dg) {
                    if new_cost <= cost + 1e-24 {
                        h += dh;
                        g += dg;
                        cost = new_cost;
                        lambda = (lambda * 0.25).max(1e-14);
                        improved = true;
                        if dh.hypot(dg) < 1e-14 {
                            return Ok((h, g, (cost / (n as f64)).sqrt()));
                        }
                        break;
                    }
                }
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }

    Ok((h, g, (cost / (n as f64)).sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_moid_coplanar_concentric_circles() {
        let orb1 = KeplerianElements {
            a: 1.0,
            e: 0.0,
            i: 0.0,
            omega_node: 0.0,
            arg_peri: 0.0,
            mean_anom: 0.0,
        };
        let orb2 = KeplerianElements {
            a: 1.523679,
            e: 0.0,
            i: 0.0,
            omega_node: 0.0,
            arg_peri: 0.0,
            mean_anom: 1.2,
        };
        let d = moid(&orb1, &orb2).unwrap();
        assert!(
            (d - (orb2.a - orb1.a).abs()).abs() < 1e-12,
            "expected {}, got {d}",
            (orb2.a - orb1.a).abs()
        );
    }

    #[test]
    fn test_moid_exact_intersection_and_earth_apophis() {
        // Two inclined orbits sharing an exact mutual node at r = 1.0 AU -> MOID = 0.
        let orb_a = KeplerianElements {
            a: 1.0,
            e: 0.0,
            i: 0.0,
            omega_node: 0.0,
            arg_peri: 0.0,
            mean_anom: 0.0,
        };
        let orb_b = KeplerianElements {
            a: 1.25,
            e: 0.2, // q = a*(1-e) = 1.0 AU exactly at perihelion (omega = 0 -> node)!
            i: 30.0 * DEG_TO_RAD,
            omega_node: 45.0 * DEG_TO_RAD,
            arg_peri: 0.0,
            mean_anom: 0.0,
        };
        let d_zero = moid(&orb_a, &orb_b).unwrap();
        assert!(
            d_zero < 1e-12,
            "exact intersection MOID should be ~0, got {d_zero:.3e}"
        );

        // Earth vs Apophis-like (99942 Apophis) orbit: known Earth MOID ~ 0.0002-0.0004 AU (< 0.001 AU).
        let earth = KeplerianElements {
            a: 1.000001018,
            e: 0.0167086,
            i: 0.0,
            omega_node: 0.0,
            arg_peri: 102.93735 * DEG_TO_RAD,
            mean_anom: 0.0,
        };
        let apophis = KeplerianElements {
            a: 0.9224383,
            e: 0.1911953,
            i: 3.3313695 * DEG_TO_RAD,
            omega_node: 204.4460 * DEG_TO_RAD,
            arg_peri: 126.40188 * DEG_TO_RAD,
            mean_anom: 0.0,
        };
        let d_apophis = moid(&earth, &apophis).unwrap();
        assert!(
            d_apophis > 1e-5 && d_apophis < 0.005,
            "Apophis-Earth MOID out of expected PHA range: {d_apophis}"
        );
        // Verify symmetry moid(A, B) == moid(B, A) to < 1e-12 AU.
        let d_apophis_rev = moid(&apophis, &earth).unwrap();
        assert!(
            (d_apophis - d_apophis_rev).abs() < 1e-12,
            "MOID symmetry mismatch: {d_apophis} vs {d_apophis_rev}"
        );

        // Perpendicular circles of radii r1 = 1.0, r2 = 2.0 centered at Sun -> exact MOID = 1.0 AU.
        let perp1 = KeplerianElements {
            a: 1.0,
            e: 0.0,
            i: 0.0,
            omega_node: 0.0,
            arg_peri: 0.0,
            mean_anom: 0.0,
        };
        let perp2 = KeplerianElements {
            a: 2.0,
            e: 0.0,
            i: 90.0 * DEG_TO_RAD,
            omega_node: 0.0,
            arg_peri: 0.0,
            mean_anom: 0.0,
        };
        let d_perp = moid(&perp1, &perp2).unwrap();
        assert!(
            (d_perp - 1.0).abs() < 1e-12,
            "perpendicular circles MOID expected 1.0, got {d_perp}"
        );

        // Hyperbolic-elliptic MOID (Earth vs 1I/'Oumuamua-like orbit).
        let oumuamua = KeplerianElements {
            a: -1.2798,
            e: 1.20113,
            i: 122.74 * DEG_TO_RAD,
            omega_node: 24.60 * DEG_TO_RAD,
            arg_peri: 241.81 * DEG_TO_RAD,
            mean_anom: 0.0,
        };
        let d_1i = moid(&earth, &oumuamua).unwrap();
        let d_1i_rev = moid(&oumuamua, &earth).unwrap();
        assert!(
            d_1i > 0.05 && d_1i < 0.25,
            "1I-Earth MOID unexpected: {d_1i}"
        );
        assert!((d_1i - d_1i_rev).abs() < 1e-12);
    }

    #[test]
    fn test_classify_orbit_and_jacobi() {
        let mk = |a, e, i_deg| KeplerianElements {
            a,
            e,
            i: i_deg * DEG_TO_RAD,
            omega_node: 0.0,
            arg_peri: 0.0,
            mean_anom: 0.0,
        };

        assert_eq!(classify_orbit(&mk(0.74, 0.30, 25.0)), OrbitClass::Atira); // Q = 0.962
        assert_eq!(classify_orbit(&mk(0.92, 0.19, 3.3)), OrbitClass::Aten); // Q = 1.095
        assert_eq!(classify_orbit(&mk(1.13, 0.20, 6.0)), OrbitClass::Apollo); // q = 0.904
        assert_eq!(classify_orbit(&mk(1.46, 0.22, 10.8)), OrbitClass::Amor); // q = 1.139
        assert_eq!(
            classify_orbit(&mk(2.10, 0.30, 5.0)),
            OrbitClass::MarsCrosser
        ); // q = 1.47
        assert_eq!(
            classify_orbit(&mk(1.94, 0.07, 22.0)),
            OrbitClass::InnerMainBelt
        ); // q = 1.80
        assert_eq!(classify_orbit(&mk(2.77, 0.08, 10.6)), OrbitClass::MainBelt); // Ceres
        assert_eq!(
            classify_orbit(&mk(3.97, 0.14, 7.8)),
            OrbitClass::OuterMainBelt
        ); // Hilda
        assert_eq!(
            classify_orbit(&mk(5.20, 0.15, 10.3)),
            OrbitClass::JupiterTrojan
        ); // Achilles
        assert_eq!(classify_orbit(&mk(13.7, 0.38, 6.9)), OrbitClass::Centaur); // Chiron
        assert_eq!(
            classify_orbit(&mk(39.5, 0.25, 17.1)),
            OrbitClass::TransNeptunian
        ); // Pluto
        assert_eq!(
            classify_orbit(&mk(-1.25, 1.8, 122.7)),
            OrbitClass::Hyperbolic
        ); // 1I

        // Jacobi constant reduces exactly to Tisserand parameter as mu_ratio -> 0.
        let ceres = mk(2.77, 0.076, 10.6);
        let tj = tisserand_parameter(&ceres, 5.204);
        let cj0 = jacobi_constant(&ceres, 5.204, 0.0);
        assert!((tj - cj0).abs() < 1e-14);
        let cj_jup = jacobi_constant(&ceres, 5.204, 9.537e-4);
        assert!((cj_jup - tj).abs() < 0.005);
    }

    #[test]
    fn test_photometry_hg_hg1g2_and_phase_fit() {
        // At r = 1 AU, delta = 1 AU, alpha = 0 -> V == H for both H-G and H-G1-G2.
        assert!((apparent_magnitude_hg(15.25, 0.15, 1.0, 1.0, 0.0) - 15.25).abs() < 1e-14);
        assert!((apparent_magnitude_hg1g2(15.25, 0.3, 0.4, 1.0, 1.0, 0.0) - 15.25).abs() < 1e-14);

        // Verify Muinonen spline interpolates exact Table 1 knots!
        let (p1_30, p2_30, p3_30) = muinonen_phi1_phi2_phi3(30.0 * DEG_TO_RAD);
        assert!((p1_30 - 0.33486016).abs() < 1e-12);
        assert!((p2_30 - 0.62884169).abs() < 1e-12);
        assert!(p3_30.abs() < 1e-12);
        let (_, _, p3_4) = muinonen_phi1_phi2_phi3(4.0 * DEG_TO_RAD);
        assert!((p3_4 - 0.23174230).abs() < 1e-12);
        let (_, _, p3_60) = muinonen_phi1_phi2_phi3(60.0 * DEG_TO_RAD);
        assert_eq!(p3_60, 0.0);

        // Phase curve increases monotonically in magnitude (fainter) with increasing phase angle.
        let mut prev_hg = apparent_magnitude_hg(18.0, 0.15, 2.0, 1.5, 0.0);
        let mut prev_hg1g2 = apparent_magnitude_hg1g2(18.0, 0.25, 0.35, 2.0, 1.5, 0.0);
        for deg in [1.0, 5.0, 15.0, 30.0, 60.0, 100.0, 140.0] {
            let v1 = apparent_magnitude_hg(18.0, 0.15, 2.0, 1.5, deg * DEG_TO_RAD);
            let v2 = apparent_magnitude_hg1g2(18.0, 0.25, 0.35, 2.0, 1.5, deg * DEG_TO_RAD);
            assert!(v1 > prev_hg, "H-G not monotonic at {deg} deg");
            assert!(v2 > prev_hg1g2, "H-G1-G2 not monotonic at {deg} deg");
            prev_hg = v1;
            prev_hg1g2 = v2;
        }

        // Synthetic phase curve recovery (free G and fixed G).
        let true_h = 16.42;
        let true_g = 0.23;
        let phases_deg = [0.5, 2.0, 5.0, 10.0, 18.0, 28.0, 42.0];
        let r_helio = [2.1, 2.12, 2.15, 2.2, 2.25, 2.3, 2.35];
        let delta = [1.1, 1.15, 1.25, 1.4, 1.6, 1.85, 2.1];
        let phases_rad: Vec<f64> = phases_deg.iter().map(|&d| d * DEG_TO_RAD).collect();
        let v_obs: Vec<f64> = (0..phases_deg.len())
            .map(|i| apparent_magnitude_hg(true_h, true_g, r_helio[i], delta[i], phases_rad[i]))
            .collect();

        let (fit_h, fit_g, rms) =
            fit_hg_phase_curve(&r_helio, &delta, &phases_rad, &v_obs, None).unwrap();
        assert!(
            (fit_h - true_h).abs() < 1e-12,
            "H fit err: {}",
            (fit_h - true_h).abs()
        );
        assert!(
            (fit_g - true_g).abs() < 1e-12,
            "G fit err: {}",
            (fit_g - true_g).abs()
        );
        assert!(rms < 1e-13, "RMS={rms:.3e}");

        let (fit_h_fixed, fit_g_fixed, rms_fixed) =
            fit_hg_phase_curve(&r_helio, &delta, &phases_rad, &v_obs, Some(true_g)).unwrap();
        assert!((fit_h_fixed - true_h).abs() < 1e-12);
        assert_eq!(fit_g_fixed, true_g);
        assert!(rms_fixed < 1e-13);
    }
}
