//! Öpik / Valsecchi B-plane geometry, Valsecchi resonant return circles, and
//! planetary defense impact probability assessment (linear 2D Gaussian, Line of
//! Variations, and Monte Carlo / Bayesian orbit ensembles).
//!
//! # References
//! - Öpik, E. J. (1976), *Interplanetary Encounters*, Elsevier.
//! - Binzel, R. P. (2000), *The Torino Impact Hazard Scale*, Planet. Space Sci. 48, 297–303.
//! - Chesley, S. R., Chodas, P. W., Milani, A., Valsecchi, G. B., & Yeomans, D. K. (2002),
//!   *Quantifying the Risk Posed by Potential Earth Impacts*, Icarus 159, 423–432.
//! - Valsecchi, G. B., Milani, A., Gronchi, G. F., & Chesley, S. R. (2003),
//!   *Resonant returns to close approaches: Analytical theory*, A&A 408, 1179–1196.
//! - Milani, A., Chesley, S. R., Sansaturio, M. E., Tommei, G., & Valsecchi, G. B. (2005),
//!   *Nonlinear impact monitoring: line of variation searches for impactors*, Icarus 173, 362–384.
//! - Farnocchia, D., Eggl, S., Chodas, P. W., Giorgini, J. D., & Chesley, S. R. (2019),
//!   *Planetary encounter analysis on the B-plane: a comprehensive formulation*, Icarus 324, 41–48.
//!
//! # Öpik / Valsecchi B-plane Triad Sign Convention
//! For a hyperbolic planetocentric encounter with incoming asymptotic direction
//! $\hat{\mathbf{S}} = \hat{\boldsymbol{\eta}} = \mathbf{v}_\infty / v_\infty$ and planet
//! heliocentric velocity $\mathbf{v}_p$ (both in J2000 Ecliptic):
//! - $\hat{\mathbf{T}} = \hat{\boldsymbol{\xi}} = (\mathbf{v}_p \times \hat{\mathbf{S}}) / \|\mathbf{v}_p \times \hat{\mathbf{S}}\|$
//!   (cross-track / MOID axis perpendicular to both $\mathbf{v}_p$ and $\hat{\mathbf{S}}$).
//! - $\hat{\mathbf{S}} = \hat{\boldsymbol{\eta}} = \mathbf{v}_\infty / v_\infty$
//!   (incoming asymptote; $\hat{\mathbf{S}} \cdot \mathbf{v}_{\text{ca}} > 0$).
//! - $\hat{\mathbf{R}} = \hat{\boldsymbol{\zeta}} = \hat{\mathbf{T}} \times \hat{\mathbf{S}}$
//!   (timing / anti-velocity axis in the $(\hat{\mathbf{S}}, \mathbf{v}_p)$ plane, satisfying
//!   $\hat{\mathbf{R}} \cdot (-\mathbf{v}_p) > 0$).
//!
//! Thus $(\hat{\boldsymbol{\xi}}, \hat{\boldsymbol{\eta}}, \hat{\boldsymbol{\zeta}}) = (\hat{\mathbf{T}}, \hat{\mathbf{S}}, \hat{\mathbf{R}})$
//! is strictly right-handed orthonormal ($\hat{\mathbf{T}} \times \hat{\mathbf{S}} = \hat{\mathbf{R}}$),
//! matching Valsecchi et al. (2003) and Farnocchia et al. (2019): $\xi = \mathbf{B} \cdot \hat{\mathbf{T}}$,
//! $\zeta = \mathbf{B} \cdot \hat{\mathbf{R}}$, with $\zeta > 0$ corresponding to late arrival
//! (passing behind the planet, increasing heliocentric semimajor axis) and $\zeta < 0$ to early arrival.

use crate::variation::symmetric_eigen_6x6;
use crate::OrbitEnsemble;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::constants::{AU_KM, DAY_SEC, EARTH_RADIUS_KM, GM_EARTH};
use statorb_core::{CartesianElements, Epoch, Frame, Mat6, Result, StatOrbError, Vec3, Vec6};
use statorb_dynamics::{ForceConfig, ForceModel, GaussRadau15, NBodyForceModel, Propagator};
use statorb_ephem::{Body, PlanetaryEphemeris};
use std::f64::consts::{FRAC_2_SQRT_PI, FRAC_PI_2, PI, SQRT_2};
use std::sync::OnceLock;

/// Conversion from AU/day to km/s.
const AU_DAY_TO_KM_S: f64 = AU_KM / DAY_SEC;

/// Conversion from AU^3/day^2 to km^3/s^2.
const GM_AU3_DAY2_TO_KM3_S2: f64 = (AU_KM * AU_KM * AU_KM) / (DAY_SEC * DAY_SEC);

/// Joules per megaton of TNT equivalent (IAU / JPL Sentry standard).
const JOULES_PER_MEGATON: f64 = 4.184e15;

/// Standard normal 95% two-sided quantile `z_{0.975}` for Wilson confidence intervals.
const Z_95: f64 = 1.959_963_984_540_054;

/// Days per Julian year.
const DAYS_PER_YEAR: f64 = 365.25;

// ---------------------------------------------------------------------------
// Body physical radii & gravitational parameters
// ---------------------------------------------------------------------------

/// Equatorial physical radius of a Solar System [`Body`] in km (IAU / WGS84).
pub fn body_radius_km(body: Body) -> f64 {
    match body {
        Body::Sun => 696_000.0,
        Body::Mercury => 2_439.7,
        Body::Venus => 6_051.8,
        Body::Earth | Body::EarthMoonBarycenter => EARTH_RADIUS_KM,
        Body::Moon => 1_737.4,
        Body::Mars => 3_396.19,
        Body::Jupiter => 71_492.0,
        Body::Saturn => 60_268.0,
        Body::Uranus => 25_559.0,
        Body::Neptune => 24_764.0,
        Body::Pluto => 1_188.3,
    }
}

/// Gravitational parameter `GM` of a [`Body`] in `km^3 / s^2`.
#[inline]
pub fn body_gm_km3_s2(body: Body) -> f64 {
    body.gm_au3_day2() * GM_AU3_DAY2_TO_KM3_S2
}

// ---------------------------------------------------------------------------
// Data structures
// ---------------------------------------------------------------------------

/// Complete Öpik / Valsecchi B-plane encounter record for a hyperbolic close approach.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BPlaneEncounter {
    /// Encountered planet or natural satellite.
    pub body: Body,
    /// Refined epoch of closest approach (`r_rel . v_rel = 0`).
    pub epoch_ca: Epoch,
    /// Closest-approach physical distance from the planet center (km).
    pub r_ca_km: f64,
    /// Relative speed at closest approach (km/s).
    pub v_rel_km_s: f64,
    /// Hyperbolic excess speed `v_inf` (km/s).
    pub v_inf_km_s: f64,
    /// Öpik B-plane cross-track / MOID coordinate `xi = B . T_hat` (km).
    pub xi_km: f64,
    /// Öpik B-plane anti-velocity / timing coordinate `zeta = B . R_hat` (km).
    pub zeta_km: f64,
    /// Impact parameter magnitude `b = sqrt(xi^2 + zeta^2)` (km).
    pub b_km: f64,
    /// Gravitationally focused capture radius `b_eff = R_p * sqrt(1 + 2*mu_p / (R_p * v_inf^2))` (km).
    pub capture_radius_km: f64,
    /// Physical equatorial radius of the target body (km).
    pub body_radius_km: f64,
    /// Unit incoming asymptote direction `S_hat = v_inf / |v_inf|` in J2000 Ecliptic.
    pub s_hat: Vec3,
    /// Unit cross-track B-plane axis `T_hat = xi_hat = (v_p x S_hat) / |v_p x S_hat|` in J2000 Ecliptic.
    pub t_hat: Vec3,
    /// Unit anti-velocity B-plane axis `R_hat = zeta_hat = T_hat x S_hat` in J2000 Ecliptic.
    pub r_hat: Vec3,
    /// 1-sigma uncertainty along `xi` (km); `0.0` if no covariance was provided.
    pub sigma_xi_km: f64,
    /// 1-sigma uncertainty along `zeta` (km); `0.0` if no covariance was provided.
    pub sigma_zeta_km: f64,
    /// Pearson correlation coefficient between `xi` and `zeta` in `[-1, 1]`.
    pub corr_xi_zeta: f64,
    /// 1-sigma uncertainty ellipse semi-major axis on the B-plane (km).
    pub ellipse_semi_major_km: f64,
    /// 1-sigma uncertainty ellipse semi-minor axis on the B-plane (km).
    pub ellipse_semi_minor_km: f64,
    /// Angle of the uncertainty ellipse semi-major axis from `+xi` toward `+zeta` (rad, in `[-pi/2, pi/2]`).
    pub ellipse_angle_rad: f64,
    /// Exact 2D Gaussian linear impact probability integrated over `xi^2 + zeta^2 <= b_eff^2`.
    pub linear_impact_probability: f64,
}

/// Configuration for [`find_bplane_encounters`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BPlaneConfig {
    /// Close-approach detection distance threshold in AU (default: `0.05` AU).
    pub threshold_au: f64,
    /// N-body force model configuration (default: all 10 perturbers + 1PN relativity).
    pub force_config: ForceConfig,
    /// IAS15 step-size tolerance `epsilon` (default: `1e-9`).
    pub ias15_epsilon: f64,
    /// Closest-approach epoch refinement tolerance in days (default: `1e-9`, ~0.09 ms).
    pub ca_epoch_tol_days: f64,
}

impl Default for BPlaneConfig {
    fn default() -> Self {
        Self {
            threshold_au: 0.05,
            force_config: ForceConfig::default(),
            ias15_epsilon: 1e-9,
            ca_epoch_tol_days: 1e-9,
        }
    }
}

/// Valsecchi resonant return circle in the Öpik `(xi, zeta)` B-plane
/// (Valsecchi et al. 2003, A&A 408, 1179, Eqs. 16–22).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ValsecchiCircle {
    /// Number of planet orbital revolutions between encounters (`k`).
    pub k_planet_revs: u32,
    /// Number of asteroid orbital revolutions between encounters (`h`).
    pub h_asteroid_revs: u32,
    /// Circle center `zeta`-coordinate `D` in km (center is `(0, d_km)`).
    pub d_km: f64,
    /// Circle radius `R` in km.
    pub r_km: f64,
    /// Post-encounter resonant semimajor axis ratio `a' / a_p = (k / h)^(2/3)`.
    pub post_a_ratio: f64,
    /// Post-encounter asymptotic angle cosine `cos(theta'_0)` yielding the resonance.
    pub cos_theta_post: f64,
    /// Minimum Euclidean distance from the nominal `(xi, zeta)` point to the circle perimeter (km).
    pub min_distance_km: f64,
}

/// Configuration for LOV and ensemble impact probability analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpactProbabilityConfig {
    /// Number of samples along the Line of Variations (default: `101`).
    pub n_sigma: usize,
    /// Maximum sigma extent along the LOV (`[-sigma_max, +sigma_max]`, default: `5.0`).
    pub sigma_max: f64,
    /// Close-approach detection threshold in AU (default: `0.05` AU).
    pub threshold_au: f64,
    /// N-body force model configuration (default: all 10 perturbers + 1PN relativity).
    pub force_config: ForceConfig,
    /// IAS15 step-size tolerance `epsilon` (default: `1e-9`).
    pub ias15_epsilon: f64,
    /// Assumed geometric albedo `p_V` for diameter/energy estimates (default: `0.15`).
    pub albedo: f64,
    /// Assumed asteroid bulk density in `kg/m^3` (default: `2600.0`).
    pub density_kg_m3: f64,
    /// Closest-approach epoch refinement tolerance in days (default: `1e-9`).
    pub ca_epoch_tol_days: f64,
}

impl Default for ImpactProbabilityConfig {
    fn default() -> Self {
        Self {
            n_sigma: 101,
            sigma_max: 5.0,
            threshold_au: 0.05,
            force_config: ForceConfig::default(),
            ias15_epsilon: 1e-9,
            albedo: 0.15,
            density_kg_m3: 2_600.0,
            ca_epoch_tol_days: 1e-9,
        }
    }
}

/// A Virtual Impactor (VI) corresponding to a local minimum of B-plane miss distance
/// along the Line of Variations (LOV).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VirtualImpactor {
    /// LOV coordinate `sigma` at the minimum miss distance.
    pub sigma_vi: f64,
    /// Closest-approach epoch at `sigma_vi`.
    pub epoch_ca: Epoch,
    /// Minimum B-plane distance `b` along the LOV (km).
    pub b_min_km: f64,
    /// Physical closest-approach distance `r_ca` at `sigma_vi` (km).
    pub r_ca_km: f64,
    /// Effective gravitational capture radius `b_eff` (km).
    pub capture_radius_km: f64,
    /// Hyperbolic excess speed `v_inf` (km/s).
    pub v_inf_km_s: f64,
    /// Estimated impact probability for this VI.
    pub impact_probability: f64,
    /// Palermo Technical Impact Hazard Scale value for this VI.
    pub palermo_scale: f64,
    /// Torino Impact Hazard Scale value (`0..=10`) for this VI.
    pub torino_scale: u8,
    /// Full B-plane encounter geometry at `sigma_vi`.
    pub encounter: BPlaneEncounter,
}

/// Combined planetary defense impact probability and hazard assessment result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpactProbabilityResult {
    /// Target body.
    pub body: Body,
    /// Initial state / ensemble epoch.
    pub epoch0: Epoch,
    /// End epoch of the search window.
    pub to_epoch: Epoch,
    /// Cumulative impact probability (`[0.0, 1.0]`).
    pub impact_probability: f64,
    /// Nominal linear 2D Gaussian B-plane cumulative impact probability (`Some` for LOV).
    pub linear_impact_probability: Option<f64>,
    /// Lower bound of the 95% Wilson score confidence interval (`Some` for ensemble).
    pub ci95_lower: Option<f64>,
    /// Upper bound of the 95% Wilson score confidence interval (`Some` for ensemble).
    pub ci95_upper: Option<f64>,
    /// Minimum physical encounter distance observed across all samples/clones (km; `f64::INFINITY` if none).
    pub min_distance_km: f64,
    /// Epoch of the closest observed encounter.
    pub min_distance_epoch: Option<Epoch>,
    /// Estimated asteroid diameter (m).
    pub diameter_m: f64,
    /// Estimated kinetic impact energy (megatons TNT).
    pub energy_megatons: f64,
    /// Overall Palermo Technical Impact Hazard Scale value (`f64::NEG_INFINITY` if `IP == 0`).
    pub palermo_scale: f64,
    /// Overall Torino Impact Hazard Scale value (`0..=10`).
    pub torino_scale: u8,
    /// Total number of LOV samples or ensemble clones evaluated.
    pub n_samples: usize,
    /// Number of samples/clones entering the impact cross section.
    pub n_impacts: usize,
    /// Virtual Impactors identified along the LOV (empty for ensemble runs).
    pub virtual_impactors: Vec<VirtualImpactor>,
}

// ---------------------------------------------------------------------------
// High-precision special functions (erfc, erf, normal CDF diff, Gauss-Legendre)
// ---------------------------------------------------------------------------

/// Complementary error function `erfc(x)` accurate to ~15 significant digits across `f64`.
///
/// Uses the all-positive Kummer series for `|x| <= 1.5` and Laplace's continued fraction
/// (evaluated via modified Lentz iteration) for `|x| > 1.5`, eliminating catastrophic
/// cancellation in both regimes.
pub(crate) fn erfc_exact(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            0.0
        } else {
            2.0
        };
    }
    if x < 0.0 {
        return 2.0 - erfc_exact(-x);
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > 27.3 {
        return 0.0;
    }
    if x <= 1.5 {
        return (1.0 - erf_series(x)).max(0.0);
    }
    erfc_continued_fraction(x)
}

/// Error function `erf(x)` accurate to ~15 significant digits across `f64`.
pub(crate) fn erf_exact(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() { f64::NAN } else { x.signum() };
    }
    let ax = x.abs();
    let mag = if ax <= 1.5 {
        erf_series(ax)
    } else if ax > 6.5 {
        1.0
    } else {
        1.0 - erfc_continued_fraction(ax)
    };
    mag.copysign(x)
}

/// All-positive Kummer series: `erf(x) = (2/sqrt(pi)) * exp(-x^2) * sum_{n>=0} 2^n x^(2n+1) / (2n+1)!!`.
fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let two_x2 = 2.0 * x2;
    let mut term = x;
    let mut sum = x;
    for n in 1..100 {
        term *= two_x2 / (2 * n + 1) as f64;
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    FRAC_2_SQRT_PI * (-x2).exp() * sum
}

/// Laplace continued fraction for `erfc(x)` (`x > 1.5`) via modified Lentz iteration.
///
/// `erfc(x) = (exp(-x^2) / sqrt(pi)) * 1 / (x + 0.5 / (x + 1.0 / (x + 1.5 / (x + ...))))`.
fn erfc_continued_fraction(x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let mut f = x;
    let mut c = f;
    let mut d = 0.0;
    for k in 1..200 {
        let a = 0.5 * k as f64;
        d = x + a * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = x + a / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (0.5 * FRAC_2_SQRT_PI) * (-x * x).exp() / f
}

/// Exact standard normal interval probability `Phi(b) - Phi(a)` without tail cancellation.
#[inline]
pub(crate) fn normal_cdf_diff(a: f64, b: f64) -> f64 {
    if b <= a {
        return 0.0;
    }
    let inv_s2 = 1.0 / SQRT_2;
    if a >= 0.0 {
        0.5 * (erfc_exact(a * inv_s2) - erfc_exact(b * inv_s2)).max(0.0)
    } else if b <= 0.0 {
        0.5 * (erfc_exact(-b * inv_s2) - erfc_exact(-a * inv_s2)).max(0.0)
    } else {
        // a < 0 < b
        let ra = -a * inv_s2;
        let rb = b * inv_s2;
        if ra < 1.5 && rb < 1.5 {
            0.5 * (erf_exact(rb) + erf_exact(ra))
        } else {
            (1.0 - 0.5 * erfc_exact(rb) - 0.5 * erfc_exact(ra)).clamp(0.0, 1.0)
        }
    }
}

/// Compute `n`-point Gauss-Legendre nodes and weights on `[-1, 1]` to full `f64` precision.
fn gauss_legendre_rule(n: usize) -> Vec<(f64, f64)> {
    let mut pairs = vec![(0.0, 0.0); n];
    let half = n.div_ceil(2);
    for i in 0..half {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut dp = 0.0;
        for _ in 0..16 {
            let mut p0 = 1.0;
            let mut p1 = x;
            for k in 2..=n {
                let kf = k as f64;
                let p2 = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
                p0 = p1;
                p1 = p2;
            }
            dp = (n as f64) * (x * p1 - p0) / (x * x - 1.0);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        pairs[i] = (-x, w);
        pairs[n - 1 - i] = (x, w);
    }
    pairs
}

fn gl8() -> &'static [(f64, f64)] {
    static RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    RULE.get_or_init(|| gauss_legendre_rule(8))
}

fn gl16() -> &'static [(f64, f64)] {
    static RULE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    RULE.get_or_init(|| gauss_legendre_rule(16))
}

/// Adaptive Gauss-Legendre quadrature on `[a, b]` comparing 8-point and 16-point rules.
fn adaptive_gl<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    abs_tol: f64,
    rel_tol: f64,
    depth: usize,
) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    if half <= 0.0 {
        return 0.0;
    }

    let mut s8 = 0.0;
    for &(x, w) in gl8() {
        s8 += w * f(mid + half * x);
    }
    s8 *= half;

    let mut s16 = 0.0;
    for &(x, w) in gl16() {
        s16 += w * f(mid + half * x);
    }
    s16 *= half;

    let err = (s16 - s8).abs();
    if depth == 0 || err <= abs_tol.max(rel_tol * s16.abs()) {
        s16
    } else {
        adaptive_gl(f, a, mid, 0.5 * abs_tol, rel_tol, depth - 1)
            + adaptive_gl(f, mid, b, 0.5 * abs_tol, rel_tol, depth - 1)
    }
}

/// Exact 2D Gaussian probability integrated over the disk `xi^2 + zeta^2 <= radius^2`.
///
/// The Gaussian has mean `(mu_xi, mu_zeta)`, marginal standard deviations `(sigma_xi, sigma_zeta)`,
/// and correlation `corr in [-1, 1]`.
///
/// Internally rotates into the principal axes `(u, v)` with `sigma_u >= sigma_v >= 0`, integrates
/// analytically along the major axis `u` via cancellation-free `erfc` differences, and integrates
/// over the minor axis `v = v_c + R cos(alpha)` via breakpoint-seeded adaptive 8/16-point
/// Gauss-Legendre quadrature. This achieves `< 1e-11` accuracy across centered, far-off-center,
/// tiny-variance, and extreme-aspect-ratio (`> 10^6 : 1`) ellipses without Monte Carlo noise.
pub fn gaussian_disk_probability(
    mu_xi: f64,
    mu_zeta: f64,
    sigma_xi: f64,
    sigma_zeta: f64,
    corr: f64,
    radius: f64,
) -> f64 {
    if radius <= 0.0
        || !radius.is_finite()
        || !mu_xi.is_finite()
        || !mu_zeta.is_finite()
        || !sigma_xi.is_finite()
        || !sigma_zeta.is_finite()
        || !corr.is_finite()
    {
        return 0.0;
    }

    let sx = sigma_xi.max(0.0);
    let sz = sigma_zeta.max(0.0);
    let rho = corr.clamp(-1.0, 1.0);
    let var_x = sx * sx;
    let var_z = sz * sz;
    let cov_xz = rho * sx * sz;

    // Principal axes of the 2x2 covariance matrix.
    let trace = var_x + var_z;
    let diff = var_x - var_z;
    let disc = (diff * diff + 4.0 * cov_xz * cov_xz).sqrt();
    let lam_u = (0.5 * (trace + disc)).max(0.0);
    let lam_v = (0.5 * (trace - disc)).max(0.0);
    let sigma_u = lam_u.sqrt();
    let sigma_v = lam_v.sqrt();
    let angle = 0.5 * (2.0 * cov_xz).atan2(diff);
    let (sin_a, cos_a) = angle.sin_cos();

    // Disk center relative to Gaussian mean in principal-axis coordinates (by symmetry of N(0, diag)).
    let u_c = mu_xi * cos_a + mu_zeta * sin_a;
    let v_c = -mu_xi * sin_a + mu_zeta * cos_a;

    // Degenerate point distribution.
    if sigma_u <= 0.0 {
        return if u_c * u_c + v_c * v_c <= radius * radius {
            1.0
        } else {
            0.0
        };
    }

    // Degenerate 1D line distribution (extreme rank-1 LOV limit).
    if sigma_v <= 1e-14 * sigma_u.max(radius) {
        if v_c.abs() > radius {
            return 0.0;
        }
        let chord = (radius * radius - v_c * v_c).max(0.0).sqrt();
        return normal_cdf_diff((u_c - chord) / sigma_u, (u_c + chord) / sigma_u).clamp(0.0, 1.0);
    }

    // Clip v in [v_c - R, v_c + R] to the effective Gaussian support along the minor axis.
    let v_min_disk = v_c - radius;
    let v_max_disk = v_c + radius;
    let v_peak = 0.0_f64.clamp(v_min_disk, v_max_disk);

    // Beyond ~37 sigma the normal density underflows f64 to 0.
    if (v_peak / sigma_v).abs() > 37.5 {
        return 0.0;
    }

    let support_half = 12.0 * sigma_v;
    let v_lo = v_min_disk.max(v_peak - support_half);
    let v_hi = v_max_disk.min(v_peak + support_half);
    if v_hi <= v_lo {
        return 0.0;
    }

    // Change of variables v = v_c + R * cos(alpha), alpha in [alpha_lo, alpha_hi] subset [0, pi].
    let alpha_lo = ((v_hi - v_c) / radius).clamp(-1.0, 1.0).acos();
    let alpha_hi = ((v_lo - v_c) / radius).clamp(-1.0, 1.0).acos();
    if alpha_hi <= alpha_lo {
        return 0.0;
    }

    let inv_sqrt_2pi_sv = 1.0 / ((2.0 * PI).sqrt() * sigma_v);
    let integrand = |alpha: f64| -> f64 {
        let (sa, ca) = alpha.sin_cos();
        let v = v_c + radius * ca;
        let zv = v / sigma_v;
        let pdf_v = inv_sqrt_2pi_sv * (-0.5 * zv * zv).exp();
        if pdf_v == 0.0 {
            return 0.0;
        }
        let chord = radius * sa;
        let p_u = normal_cdf_diff((u_c - chord) / sigma_u, (u_c + chord) / sigma_u);
        radius * sa * pdf_v * p_u
    };

    // Seed breakpoints at critical locations so sharp peaks are never skipped by quadrature.
    let mut splits = Vec::with_capacity(16);
    splits.push(alpha_lo);
    splits.push(alpha_hi);
    if FRAC_PI_2 > alpha_lo && FRAC_PI_2 < alpha_hi {
        splits.push(FRAC_PI_2);
    }
    for k in [-6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0] {
        let vt = k * sigma_v;
        if vt > v_lo && vt < v_hi {
            let a = ((vt - v_c) / radius).clamp(-1.0, 1.0).acos();
            if a > alpha_lo && a < alpha_hi {
                splits.push(a);
            }
        }
    }
    splits.sort_by(f64::total_cmp);
    splits.dedup_by(|a, b| (*a - *b).abs() < 1e-13);

    let mut total = 0.0;
    for w in splits.windows(2) {
        total += adaptive_gl(&integrand, w[0], w[1], 1e-16, 1e-12, 12);
    }
    total.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// Core Öpik / Valsecchi B-plane geometry
// ---------------------------------------------------------------------------

/// Internal geometric B-plane evaluation (in km, km/s) without covariance projection.
struct RawBPlane {
    r_ca_km: f64,
    v_rel_km_s: f64,
    v_inf_km_s: f64,
    xi_km: f64,
    zeta_km: f64,
    b_km: f64,
    capture_radius_km: f64,
    body_radius_km: f64,
    s_hat: Vec3,
    t_hat: Vec3,
    r_hat: Vec3,
}

fn evaluate_raw_bplane(
    rel_pos_au: Vec3,
    rel_vel_au_day: Vec3,
    planet_vel_au_day: Vec3,
    body: Body,
) -> Result<RawBPlane> {
    let r = rel_pos_au * AU_KM;
    let v = rel_vel_au_day * AU_DAY_TO_KM_S;
    let vp = planet_vel_au_day * AU_DAY_TO_KM_S;
    let mu = body_gm_km3_s2(body);

    let r_norm = r.norm();
    let v_norm = v.norm();
    if r_norm <= 0.0 || !r_norm.is_finite() || !v_norm.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "invalid relative position or velocity for B-plane computation".into(),
        ));
    }
    if mu <= 0.0 || !mu.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "target body must have strictly positive GM".into(),
        ));
    }

    // Specific planetocentric orbital energy: E = v^2 / 2 - mu / r > 0 for hyperbolic encounters.
    let v_inf_sq = v_norm * v_norm - 2.0 * mu / r_norm;
    if v_inf_sq <= 0.0 || !v_inf_sq.is_finite() {
        return Err(StatOrbError::InvalidArgument(format!(
            "relative trajectory is not hyperbolic (v_inf^2 = {v_inf_sq:.6e} km^2/s^2 <= 0)"
        )));
    }
    let v_inf = v_inf_sq.sqrt();

    // Specific angular momentum h = r x v and eccentricity vector e = (v x h) / mu - r / |r|.
    let h = r.cross(v);
    let e_vec = v.cross(h) / mu - r / r_norm;
    let e_sq = e_vec.norm_sq();

    // Singularity-free incoming asymptotic unit vector:
    //   S_hat = (1 / e^2) * (e_vec + (v_inf / mu) * (h x e_vec))
    //         = (1 / e) * P_hat + (sqrt(e^2 - 1) / e) * Q_hat
    // Smooth even as h -> 0 (head-on rectilinear impact where b = 0, e = 1).
    let s_hat = if e_sq > 1e-24 {
        let s_raw = (e_vec + h.cross(e_vec) * (v_inf / mu)) / e_sq;
        s_raw.normalized()?
    } else {
        v.normalized()?
    };

    // Impact parameter vector B = (S_hat x h) / v_inf, perpendicular to S_hat, |B| = |h| / v_inf.
    let b_vec = s_hat.cross(h) / v_inf;
    let b_km = b_vec.norm();

    // Öpik / Valsecchi (2003) right-handed orthonormal triad (xi, eta, zeta) = (T_hat, S_hat, R_hat)
    // in J2000 Ecliptic:
    //   T_hat = (v_p x S_hat) / |v_p x S_hat|
    //   R_hat = T_hat x S_hat  (points along -v_p projected onto the B-plane: R_hat . (-v_p) > 0)
    let cross_vs = vp.cross(s_hat);
    let vp_norm = vp.norm();
    let t_hat = if vp_norm > 0.0 && cross_vs.norm() > 1e-12 * vp_norm {
        cross_vs.normalized()?
    } else {
        // Fallback when S_hat is collinear with v_p (or v_p == 0): choose a deterministic orthogonal axis.
        let ref_axis = if s_hat.z().abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::X
        };
        ref_axis.cross(s_hat).normalized()?
    };
    let r_hat = t_hat.cross(s_hat).normalized()?;

    let xi_km = b_vec.dot(t_hat);
    let zeta_km = b_vec.dot(r_hat);

    let r_body = body_radius_km(body);
    let capture_radius_km = r_body * (1.0 + 2.0 * mu / (r_body * v_inf_sq)).sqrt();

    Ok(RawBPlane {
        r_ca_km: r_norm,
        v_rel_km_s: v_norm,
        v_inf_km_s: v_inf,
        xi_km,
        zeta_km,
        b_km,
        capture_radius_km,
        body_radius_km: r_body,
        s_hat,
        t_hat,
        r_hat,
    })
}

/// `2 x 6` Jacobian `d(xi_km, zeta_km) / d(rel_pos_au, rel_vel_au_day)`.
type BPlaneJacobian = [[f64; 6]; 2];

/// Compute the `2 x 6` Jacobian `d(xi_km, zeta_km) / d(rel_pos_au, rel_vel_au_day)`
/// via central finite differences.
fn bplane_jacobian_2x6(
    rel_pos_au: Vec3,
    rel_vel_au_day: Vec3,
    planet_vel_au_day: Vec3,
    body: Body,
) -> Result<BPlaneJacobian> {
    let r_scale = rel_pos_au.norm().max(1e-6);
    let v_scale = rel_vel_au_day.norm().max(1e-6);
    let h_r = (1e-6 * r_scale).max(1e-10);
    let h_v = (1e-6 * v_scale).max(1e-10);

    let mut jac = [[0.0; 6]; 2];
    for col in 0..6 {
        let step = if col < 3 { h_r } else { h_v };
        let mut rp_plus = rel_pos_au;
        let mut rv_plus = rel_vel_au_day;
        let mut rp_minus = rel_pos_au;
        let mut rv_minus = rel_vel_au_day;

        if col < 3 {
            rp_plus.0[col] += step;
            rp_minus.0[col] -= step;
        } else {
            rv_plus.0[col - 3] += step;
            rv_minus.0[col - 3] -= step;
        }

        let bp_plus = evaluate_raw_bplane(rp_plus, rv_plus, planet_vel_au_day, body)?;
        let bp_minus = evaluate_raw_bplane(rp_minus, rv_minus, planet_vel_au_day, body)?;
        let inv_2h = 0.5 / step;
        jac[0][col] = (bp_plus.xi_km - bp_minus.xi_km) * inv_2h;
        jac[1][col] = (bp_plus.zeta_km - bp_minus.zeta_km) * inv_2h;
    }
    Ok(jac)
}

/// Project a `6 x 6` state covariance `P` through a `2 x 6` Jacobian `J` to obtain `J * P * J^T`.
fn project_cov_2x6(jac: &[[f64; 6]; 2], cov: &Mat6) -> [[f64; 2]; 2] {
    let mut jp = [[0.0; 6]; 2];
    for r in 0..2 {
        for c in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += jac[r][k] * cov.0[k][c];
            }
            jp[r][c] = s;
        }
    }
    let mut out = [[0.0; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            let mut s = 0.0;
            for k in 0..6 {
                s += jp[r][k] * jac[c][k];
            }
            out[r][c] = s;
        }
    }
    // Enforce exact symmetry.
    let off = 0.5 * (out[0][1] + out[1][0]);
    out[0][1] = off;
    out[1][0] = off;
    out
}

/// Compute the complete Öpik / Valsecchi B-plane encounter parameters from a
/// planetocentric relative state `(rel_pos_au, rel_vel_au_day)` in J2000 Ecliptic.
///
/// If `cov_rel_6x6` is provided (in AU and AU/day, J2000 Ecliptic), projects it onto the
/// `(xi, zeta)` B-plane via central-difference `2 x 6` Jacobian and evaluates the exact
/// 2D Gaussian linear impact probability over the capture disk `xi^2 + zeta^2 <= b_eff^2`.
pub fn compute_bplane_from_state(
    rel_pos_au: Vec3,
    rel_vel_au_day: Vec3,
    planet_vel_au_day: Vec3,
    body: Body,
    epoch_ca: Epoch,
    cov_rel_6x6: Option<Mat6>,
) -> Result<BPlaneEncounter> {
    let raw = evaluate_raw_bplane(rel_pos_au, rel_vel_au_day, planet_vel_au_day, body)?;

    let (
        sigma_xi_km,
        sigma_zeta_km,
        corr_xi_zeta,
        ellipse_semi_major_km,
        ellipse_semi_minor_km,
        ellipse_angle_rad,
        linear_impact_probability,
    ) = if let Some(cov) = cov_rel_6x6 {
        let jac = bplane_jacobian_2x6(rel_pos_au, rel_vel_au_day, planet_vel_au_day, body)?;
        let sigma_b = project_cov_2x6(&jac, &cov);
        let var_xi = sigma_b[0][0].max(0.0);
        let var_zeta = sigma_b[1][1].max(0.0);
        let cov_xz = sigma_b[0][1];

        let s_xi = var_xi.sqrt();
        let s_zeta = var_zeta.sqrt();
        let corr = if s_xi > 0.0 && s_zeta > 0.0 {
            (cov_xz / (s_xi * s_zeta)).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        let trace = var_xi + var_zeta;
        let diff = var_xi - var_zeta;
        let disc = (diff * diff + 4.0 * cov_xz * cov_xz).sqrt();
        let lam_max = (0.5 * (trace + disc)).max(0.0);
        let lam_min = (0.5 * (trace - disc)).max(0.0);
        let angle = 0.5 * (2.0 * cov_xz).atan2(diff);

        let ip = gaussian_disk_probability(
            raw.xi_km,
            raw.zeta_km,
            s_xi,
            s_zeta,
            corr,
            raw.capture_radius_km,
        );
        (
            s_xi,
            s_zeta,
            corr,
            lam_max.sqrt(),
            lam_min.sqrt(),
            angle,
            ip,
        )
    } else {
        let ip = if raw.b_km <= raw.capture_radius_km {
            1.0
        } else {
            0.0
        };
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ip)
    };

    Ok(BPlaneEncounter {
        body,
        epoch_ca,
        r_ca_km: raw.r_ca_km,
        v_rel_km_s: raw.v_rel_km_s,
        v_inf_km_s: raw.v_inf_km_s,
        xi_km: raw.xi_km,
        zeta_km: raw.zeta_km,
        b_km: raw.b_km,
        capture_radius_km: raw.capture_radius_km,
        body_radius_km: raw.body_radius_km,
        s_hat: raw.s_hat,
        t_hat: raw.t_hat,
        r_hat: raw.r_hat,
        sigma_xi_km,
        sigma_zeta_km,
        corr_xi_zeta,
        ellipse_semi_major_km,
        ellipse_semi_minor_km,
        ellipse_angle_rad,
        linear_impact_probability,
    })
}

/// Rotate a `6 x 6` covariance matrix between coordinate frames.
fn rotate_cov_6x6(cov: &Mat6, from: Frame, to: Frame) -> Mat6 {
    if from == to {
        return *cov;
    }
    let r = Frame::state_rotation_mat(from, to);
    r.mul_mat(*cov).mul_mat(r.transpose())
}

/// N-body force model wrapper with `C^infinity` 8th-power core softening of the target body's
/// gravity (`d_eff = (d^8 + eps^8)^(1/8)` with `eps = 0.35 * R_body`).
///
/// For any non-impacting flyby (`d >= 2 R_body`), `(eps / d)^8 < 1e-6` (and `< 1e-10` at Apophis'
/// 2029 perigee), matching unsoftened point-mass + Earth J2 to sub-millimeter precision while
/// staying strictly `C^infinity` right through `d = 0` so IAS15 never stalls on a derivative kink
/// during direct-impacting LOV or Monte Carlo clones.
struct SoftenedImpactForceModel<'a> {
    full: NBodyForceModel<'a>,
    without_target: NBodyForceModel<'a>,
    ephem: &'a dyn PlanetaryEphemeris,
    target: Body,
    has_target: bool,
    eps_au: f64,
    r_body_au: f64,
}

impl<'a> SoftenedImpactForceModel<'a> {
    fn new(ephem: &'a dyn PlanetaryEphemeris, config: &ForceConfig, target: Body) -> Self {
        let has_target = target != Body::Sun && config.perturbers.contains(&target);
        let mut stripped_cfg = config.clone();
        stripped_cfg.perturbers.retain(|&b| b != target);
        let r_body_au = body_radius_km(target) / AU_KM;
        Self {
            full: NBodyForceModel::new(ephem, config.clone(), Frame::Ecliptic),
            without_target: NBodyForceModel::new(ephem, stripped_cfg, Frame::Ecliptic),
            ephem,
            target,
            has_target,
            eps_au: 0.35 * r_body_au,
            r_body_au,
        }
    }

    /// `C^infinity` softened direct acceleration `mu * d / d_eff^3` and its exact `da/dr` Jacobian
    /// (with respect to target position `pos`, where `d = rk - pos`).
    #[inline]
    fn softened_direct(&self, d: Vec3, mu: f64) -> (Vec3, [[f64; 3]; 3]) {
        let r2 = d.norm_sq();
        let e2 = self.eps_au * self.eps_au;
        let r4 = r2 * r2;
        let e4 = e2 * e2;
        let s = r4 * r4 + e4 * e4; // r^8 + eps^8, strictly > 0
        let inv_deff3 = s.powf(-0.375); // (r^8 + eps^8)^(-3/8) = 1 / d_eff^3
        let a_dir = d * (mu * inv_deff3);
        // d(inv_deff3)/d(pos) = d(inv_deff3)/d(r2) * (-2 d)
        // d(s^(-3/8))/d(r2) = (-3/8) * s^(-11/8) * 4 r^6 = -(3/2) * r^6 * s^(-11/8)
        // So d(mu * d * inv_deff3)/d(pos) = -mu * inv_deff3 * I + 3 * mu * r^6 * s^(-11/8) * (d d^T)
        let c_outer = 3.0 * mu * (r4 * r2) * s.powf(-1.375);
        let c_diag = -mu * inv_deff3;
        let mut jac = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                jac[i][j] = c_outer * d.0[i] * d.0[j] + if i == j { c_diag } else { 0.0 };
            }
        }
        (a_dir, jac)
    }

    /// Smoothly attenuated Earth J2 acceleration in J2000 Ecliptic (exact outside `2 R_E`,
    /// vanishes smoothly as `d -> 0`).
    fn earth_j2_smooth(&self, d: Vec3) -> Vec3 {
        if self.target != Body::Earth {
            return Vec3::ZERO;
        }
        // d = r_earth - r_body, so geocentric position of body is r_geo = -d.
        let r_geo_ecl = -d;
        let r_geo_eq = Frame::rotate_vec3(r_geo_ecl, Frame::Ecliptic, Frame::Equatorial);
        let r2 = r_geo_eq.norm_sq();
        let re2 = self.r_body_au * self.r_body_au;
        // C^infinity attenuation factor: r^8 / (r^8 + (0.65 R_E)^8)
        let c2 = 0.4225 * re2;
        let r4 = r2 * r2;
        let c4 = c2 * c2;
        let s = r4 * r4 + c4 * c4;
        let atten = (r4 * r4) / s;
        let inv_r = (r2 + 0.1225 * re2).sqrt().recip();
        let inv_r2 = inv_r * inv_r;
        let inv_r5 = inv_r2 * inv_r2 * inv_r;
        let z2_r2 = r_geo_eq.z() * r_geo_eq.z() * inv_r2;
        const J2_EARTH: f64 = 1.082_626_68e-3;
        let coeff = -1.5 * J2_EARTH * GM_EARTH * re2 * inv_r5 * atten;
        let a_eq = Vec3::new(
            coeff * r_geo_eq.x() * (1.0 - 5.0 * z2_r2),
            coeff * r_geo_eq.y() * (1.0 - 5.0 * z2_r2),
            coeff * r_geo_eq.z() * (3.0 - 5.0 * z2_r2),
        );
        Frame::rotate_vec3(a_eq, Frame::Equatorial, Frame::Ecliptic)
    }
}

impl ForceModel for SoftenedImpactForceModel<'_> {
    fn acceleration(&self, epoch: Epoch, pos: Vec3, vel: Vec3) -> Result<Vec3> {
        if !self.has_target {
            return self.full.acceleration(epoch, pos, vel);
        }
        let rk = self
            .ephem
            .body_state_heliocentric(self.target, epoch, Frame::Ecliptic)?
            .pos();
        let d = rk - pos;
        let mut a = self.without_target.acceleration(epoch, pos, vel)?;
        let mu = self.target.gm_au3_day2();
        let (a_dir, _) = self.softened_direct(d, mu);
        let rkn = rk.norm();
        a += a_dir - rk * (mu / (rkn * rkn * rkn)) + self.earth_j2_smooth(d);
        Ok(a)
    }

    fn acceleration_and_partials(
        &self,
        epoch: Epoch,
        pos: Vec3,
        vel: Vec3,
    ) -> Result<(Vec3, [[f64; 3]; 3], [[f64; 3]; 3])> {
        if !self.has_target {
            return self.full.acceleration_and_partials(epoch, pos, vel);
        }
        let rk = self
            .ephem
            .body_state_heliocentric(self.target, epoch, Frame::Ecliptic)?
            .pos();
        let d = rk - pos;
        let (mut a, mut dr, dv) = self
            .without_target
            .acceleration_and_partials(epoch, pos, vel)?;
        let mu = self.target.gm_au3_day2();
        let (a_dir, jac_dir) = self.softened_direct(d, mu);
        let rkn = rk.norm();
        a += a_dir - rk * (mu / (rkn * rkn * rkn)) + self.earth_j2_smooth(d);
        for i in 0..3 {
            for j in 0..3 {
                dr[i][j] += jac_dir[i][j];
            }
        }
        Ok((a, dr, dv))
    }
}

/// Propagated state checkpoint `(state, epoch, phi)` used during encounter refinement.
struct PropagationPoint {
    state: CartesianElements,
    epoch: Epoch,
    phi: Mat6,
}

/// Exact hyperbolic point-mass pericenter distance `r_p` (km) corresponding to impact parameter
/// `b_km` and asymptotic excess speed `v_inf_km_s` (cancellation-free down to `b_km = 0`).
#[inline]
fn hyperbolic_pericenter_km(b_km: f64, v_inf_km_s: f64, mu_km3_s2: f64) -> f64 {
    if b_km <= 0.0 || v_inf_km_s <= 0.0 || mu_km3_s2 <= 0.0 {
        return 0.0;
    }
    let v2 = v_inf_km_s * v_inf_km_s;
    let x = b_km * v2 / mu_km3_s2;
    (b_km * b_km * v2) / (mu_km3_s2 * ((1.0 + x * x).sqrt() + 1.0))
}

/// Refine a closest-approach epoch `t_ca` to `< tol_days` by driving
/// `g(t) = r_rel(t) . v_rel(t) = 0` with safeguarded Newton-Raphson.
///
/// Also propagates the accumulated `6 x 6` STM `pt.phi` if `track_stm` is true.
fn refine_closest_approach(
    propagator: &GaussRadau15<'_>,
    force: &dyn ForceModel,
    ephem: &dyn PlanetaryEphemeris,
    body: Body,
    mut pt: PropagationPoint,
    track_stm: bool,
    tol_days: f64,
) -> Result<(PropagationPoint, Vec6)> {
    let tol = tol_days.max(1e-12);
    let mut planet_state = ephem.body_state_heliocentric(body, pt.epoch, Frame::Ecliptic)?;

    // Safeguarded Newton iterations on g(t) = r_rel . v_rel = 0.
    for _ in 0..10 {
        let dr = pt.state.pos - planet_state.pos();
        let dv = pt.state.vel - planet_state.vel();
        let g = dr.dot(dv);

        let a_ast = force.acceleration(pt.epoch, pt.state.pos, pt.state.vel)?;
        let dt_fd = 1e-4;
        let p_plus =
            ephem.body_state_heliocentric(body, pt.epoch.add_days(dt_fd), Frame::Ecliptic)?;
        let p_minus =
            ephem.body_state_heliocentric(body, pt.epoch.add_days(-dt_fd), Frame::Ecliptic)?;
        let a_planet = (p_plus.vel() - p_minus.vel()) / (2.0 * dt_fd);
        let a_rel = a_ast - a_planet;

        let g_prime = dv.norm_sq() + dr.dot(a_rel);
        if g_prime <= 0.0 || !g_prime.is_finite() {
            break;
        }
        let dt = (-g / g_prime).clamp(-1.0, 1.0);
        if dt.abs() < tol {
            break;
        }

        let next_epoch = pt.epoch.add_days(dt);
        if track_stm {
            let (next_state, step_phi) =
                propagator.propagate_with_stm(&pt.state, pt.epoch, next_epoch)?;
            pt.state = next_state;
            pt.phi = step_phi.mul_mat(pt.phi);
        } else {
            pt.state = propagator.propagate_state(&pt.state, pt.epoch, next_epoch)?;
        }
        pt.epoch = next_epoch;
        planet_state = ephem.body_state_heliocentric(body, pt.epoch, Frame::Ecliptic)?;
    }

    Ok((pt, planet_state))
}

/// Outcome of evaluating a single close approach: updated checkpoint plus optional
/// `(BPlaneEncounter, BPlaneJacobian)`.
type CloseApproachEval = (PropagationPoint, Option<(BPlaneEncounter, BPlaneJacobian)>);

/// Evaluate a single detected close approach from `pt` (which starts before `ca.epoch`),
/// returning the updated checkpoint, the [`BPlaneEncounter`], and the `2 x 6` B-plane Jacobian
/// when `cov_ecl0` is supplied.
///
/// For impacting/grazing trajectories (`ca.distance_au * AU_KM <= 1.05 * R_body`), evaluates
/// the B-plane and STM just *before* surface entry (`r >= 1.5 * R_body`) where the trajectory
/// is 100% unsoftened, then maps `(b, v_inf)` to the exact hyperbolic pericenter distance.
#[allow(clippy::too_many_arguments)]
fn evaluate_close_approach(
    prop: &GaussRadau15<'_>,
    force: &dyn ForceModel,
    ephem: &dyn PlanetaryEphemeris,
    body: Body,
    ca: statorb_dynamics::CloseApproach,
    mut pt: PropagationPoint,
    prop_dir: f64,
    cov_ecl0: Option<Mat6>,
    tol_days: f64,
) -> Result<CloseApproachEval> {
    let track_stm = cov_ecl0.is_some();
    let r_body_km = body_radius_km(body);
    let is_impact_or_grazing = ca.distance_au * AU_KM <= 1.05 * r_body_km;

    if is_impact_or_grazing {
        // Step to a pre-entry epoch just outside the planet surface so the trajectory and STM
        // never enter the softened interior core.
        let v_est = ca.rel_vel_au_day.max(1e-4);
        let mut dt_pre = ((2.5 * r_body_km / AU_KM) / v_est).clamp(1e-5, 0.25);
        let span_avail = (ca.epoch.sub_days(pt.epoch)).abs();
        dt_pre = dt_pre.min(0.5 * span_avail);

        let eval_epoch = ca.epoch.add_days(-prop_dir * dt_pre);
        if track_stm {
            let (st, step_phi) = prop.propagate_with_stm(&pt.state, pt.epoch, eval_epoch)?;
            pt.state = st;
            pt.phi = step_phi.mul_mat(pt.phi);
        } else {
            pt.state = prop.propagate_state(&pt.state, pt.epoch, eval_epoch)?;
        }
        pt.epoch = eval_epoch;

        let planet_state = ephem.body_state_heliocentric(body, pt.epoch, Frame::Ecliptic)?;
        let rel_pos = pt.state.pos - planet_state.pos();
        let rel_vel = pt.state.vel - planet_state.vel();
        let cov_at_eval = cov_ecl0.map(|p0| pt.phi.mul_mat(p0).mul_mat(pt.phi.transpose()));

        return match compute_bplane_from_state(
            rel_pos,
            rel_vel,
            planet_state.vel(),
            body,
            ca.epoch,
            cov_at_eval,
        ) {
            Ok(mut enc) => {
                let mu = body_gm_km3_s2(body);
                enc.r_ca_km = hyperbolic_pericenter_km(enc.b_km, enc.v_inf_km_s, mu);
                let jac = if track_stm {
                    bplane_jacobian_2x6(rel_pos, rel_vel, planet_state.vel(), body)?
                } else {
                    [[0.0; 6]; 2]
                };
                Ok((pt, Some((enc, jac))))
            }
            Err(_) => Ok((pt, None)),
        };
    }

    // Non-impacting flyby: propagate directly to ca.epoch and refine r_rel . v_rel = 0.
    if track_stm {
        let (st, step_phi) = prop.propagate_with_stm(&pt.state, pt.epoch, ca.epoch)?;
        pt.state = st;
        pt.phi = step_phi.mul_mat(pt.phi);
    } else {
        pt.state = prop.propagate_state(&pt.state, pt.epoch, ca.epoch)?;
    }
    pt.epoch = ca.epoch;

    let (ref_pt, planet_state) =
        refine_closest_approach(prop, force, ephem, body, pt, track_stm, tol_days)?;
    pt = ref_pt;

    let rel_pos = pt.state.pos - planet_state.pos();
    let rel_vel = pt.state.vel - planet_state.vel();
    let cov_at_ca = cov_ecl0.map(|p0| pt.phi.mul_mat(p0).mul_mat(pt.phi.transpose()));

    match compute_bplane_from_state(
        rel_pos,
        rel_vel,
        planet_state.vel(),
        body,
        pt.epoch,
        cov_at_ca,
    ) {
        Ok(enc) => {
            let jac = if track_stm {
                bplane_jacobian_2x6(rel_pos, rel_vel, planet_state.vel(), body)?
            } else {
                [[0.0; 6]; 2]
            };
            Ok((pt, Some((enc, jac))))
        }
        Err(_) => Ok((pt, None)),
    }
}

/// Detect and analyze all hyperbolic close approaches to `body` between `epoch0` and `to_epoch`.
///
/// Uses [`GaussRadau15`] with [`NBodyForceModel`] to detect every close approach within
/// `config.threshold_au`, refines each closest-approach epoch to `config.ca_epoch_tol_days`
/// (`< 1e-8` days) by solving `r_rel . v_rel = 0`, propagates the `6 x 6` STM when `cov0` is
/// supplied, and returns all [`BPlaneEncounter`]s in chronological propagation order.
pub fn find_bplane_encounters(
    state0: &CartesianElements,
    epoch0: Epoch,
    cov0: Option<Mat6>,
    to_epoch: Epoch,
    body: Body,
    config: &BPlaneConfig,
    ephem: &dyn PlanetaryEphemeris,
) -> Result<Vec<BPlaneEncounter>> {
    if config.threshold_au <= 0.0 || !config.threshold_au.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "BPlaneConfig::threshold_au must be strictly positive".into(),
        ));
    }

    let state_ecl0 = state0.in_frame(Frame::Ecliptic);
    let cov_ecl0 = cov0.map(|c| rotate_cov_6x6(&c, state0.frame, Frame::Ecliptic));
    let prop_dir = if to_epoch.sub_days(epoch0) >= 0.0 {
        1.0
    } else {
        -1.0
    };

    let force = SoftenedImpactForceModel::new(ephem, &config.force_config, body);
    let prop = GaussRadau15::new(&force).with_epsilon(config.ias15_epsilon);

    let stop_radius_au = body_radius_km(body) / AU_KM;
    let (_, approaches) = prop.propagate_with_close_approaches_until_impact(
        &state_ecl0,
        epoch0,
        to_epoch,
        ephem,
        &[body],
        config.threshold_au,
        body,
        stop_radius_au,
    )?;

    if approaches.is_empty() {
        return Ok(Vec::new());
    }

    let mut pt = PropagationPoint {
        state: state_ecl0,
        epoch: epoch0,
        phi: Mat6::IDENTITY,
    };
    let mut encounters = Vec::with_capacity(approaches.len());

    for ca in approaches {
        let (next_pt, maybe_enc) = evaluate_close_approach(
            &prop,
            &force,
            ephem,
            body,
            ca,
            pt,
            prop_dir,
            cov_ecl0,
            config.ca_epoch_tol_days,
        )?;
        pt = next_pt;
        if let Some((enc, _)) = maybe_enc {
            encounters.push(enc);
        }
    }

    Ok(encounters)
}

// ---------------------------------------------------------------------------
// Valsecchi resonant return circles (Valsecchi et al. 2003, Eqs. 16-22)
// ---------------------------------------------------------------------------

/// Compute a single Valsecchi resonant return circle in the `(xi, zeta)` B-plane for a
/// `k : h` mean-motion resonance (`k` planet revolutions = `h` asteroid revolutions).
///
/// Returns `None` if `k == 0`, `h == 0`, the resonance is dynamically unreachable at `v_inf_km_s`
/// (`|cos(theta'_0)| > 1`), or the pre-encounter orbit already lies exactly on the resonance
/// (`cos(theta'_0) == cos(theta)`, where the circle degenerates to a straight line).
pub fn valsecchi_circle(
    v_inf_km_s: f64,
    v_planet_km_s: f64,
    cos_theta: f64,
    mu_planet_km3_s2: f64,
    k: u32,
    h: u32,
    nominal_xi_zeta_km: (f64, f64),
) -> Option<ValsecchiCircle> {
    if k == 0
        || h == 0
        || v_inf_km_s <= 0.0
        || !v_inf_km_s.is_finite()
        || v_planet_km_s <= 0.0
        || !v_planet_km_s.is_finite()
        || mu_planet_km3_s2 <= 0.0
        || !mu_planet_km3_s2.is_finite()
        || !cos_theta.is_finite()
    {
        return None;
    }

    let cos_th = cos_theta.clamp(-1.0, 1.0);
    let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();

    // Dimensionless unperturbed speed U = v_inf / v_planet and resonant semimajor axis ratio.
    let u = v_inf_km_s / v_planet_km_s;
    let post_a_ratio = (k as f64 / h as f64).powf(2.0 / 3.0);
    let inv_a_post = 1.0 / post_a_ratio;

    // Post-encounter angle cosine: 1/a' = 1 - U^2 - 2 U cos(theta'_0).
    let cos_th_post = (1.0 - u * u - inv_a_post) / (2.0 * u);
    if cos_th_post.abs() > 1.0 || !cos_th_post.is_finite() {
        return None;
    }
    let sin_th_post = (1.0 - cos_th_post * cos_th_post).max(0.0).sqrt();

    let denom = cos_th_post - cos_th;
    if denom.abs() < 1e-12 {
        // Degenerate infinite-radius line (already on exact k:h resonance before encounter).
        return None;
    }

    // Physical gravitational deflection length c = mu_p / v_inf^2 (km).
    let c_km = mu_planet_km3_s2 / (v_inf_km_s * v_inf_km_s);

    // Valsecchi et al. (2003), Eqs. (19)–(20):
    //   D = c * sin(theta) / (cos(theta'_0) - cos(theta))
    //   R = |c * sin(theta'_0) / (cos(theta'_0) - cos(theta))|
    let d_km = c_km * sin_th / denom;
    let r_km = (c_km * sin_th_post / denom).abs();

    let (xi, zeta) = nominal_xi_zeta_km;
    let dist_center = xi.hypot(zeta - d_km);
    let min_distance_km = (dist_center - r_km).abs();

    Some(ValsecchiCircle {
        k_planet_revs: k,
        h_asteroid_revs: h,
        d_km,
        r_km,
        post_a_ratio,
        cos_theta_post: cos_th_post,
        min_distance_km,
    })
}

/// Compute Valsecchi resonant return circles for a list of `(k, h)` resonances from a
/// pre-encounter [`BPlaneEncounter`] and the planet's heliocentric velocity `planet_vel_au_day`.
///
/// Unreachable or degenerate resonances are omitted from the returned list.
pub fn valsecchi_circles(
    encounter: &BPlaneEncounter,
    planet_vel_au_day: Vec3,
    resonances: &[(u32, u32)],
) -> Result<Vec<ValsecchiCircle>> {
    let vp_hat = planet_vel_au_day.normalized()?;
    let v_planet_km_s = planet_vel_au_day.norm() * AU_DAY_TO_KM_S;
    let cos_theta = encounter.s_hat.dot(vp_hat).clamp(-1.0, 1.0);
    let mu_planet_km3_s2 = body_gm_km3_s2(encounter.body);

    let mut out = Vec::with_capacity(resonances.len());
    for &(k, h) in resonances {
        if let Some(circle) = valsecchi_circle(
            encounter.v_inf_km_s,
            v_planet_km_s,
            cos_theta,
            mu_planet_km3_s2,
            k,
            h,
            (encounter.xi_km, encounter.zeta_km),
        ) {
            out.push(circle);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Impact energy, Palermo scale, and Torino scale
// ---------------------------------------------------------------------------

/// Estimate spherical asteroid diameter (m) and Earth-impact kinetic energy (megatons TNT)
/// from absolute magnitude `H`, hyperbolic excess speed `v_inf` (km/s), geometric albedo `p_V`,
/// and bulk density (`kg/m^3`).
///
/// Uses:
/// - `D_km = (1329 / sqrt(p_V)) * 10^(-0.2 * H)`
/// - `v_imp = sqrt(v_inf^2 + v_esc_Earth^2)`
/// - `E_Mt = (1/2) * (pi/6 * D_m^3 * rho) * v_imp^2 / 4.184e15`.
pub fn impact_energy_megatons(
    abs_mag_h: f64,
    v_inf_km_s: f64,
    albedo: f64,
    density_kg_m3: f64,
) -> (f64, f64) {
    impact_energy_megatons_for_body(abs_mag_h, v_inf_km_s, albedo, density_kg_m3, Body::Earth)
}

/// Body-general version of [`impact_energy_megatons`] using the target body's escape velocity.
pub fn impact_energy_megatons_for_body(
    abs_mag_h: f64,
    v_inf_km_s: f64,
    albedo: f64,
    density_kg_m3: f64,
    body: Body,
) -> (f64, f64) {
    if albedo <= 0.0
        || !albedo.is_finite()
        || density_kg_m3 <= 0.0
        || !density_kg_m3.is_finite()
        || !abs_mag_h.is_finite()
        || !v_inf_km_s.is_finite()
    {
        return (0.0, 0.0);
    }

    let diameter_km = (1_329.0 / albedo.sqrt()) * 10.0_f64.powf(-0.2 * abs_mag_h);
    let diameter_m = 1_000.0 * diameter_km;
    let mass_kg = (PI / 6.0) * diameter_m * diameter_m * diameter_m * density_kg_m3;

    let r_km = body_radius_km(body);
    let mu_km3_s2 = if body == Body::Earth {
        GM_EARTH * GM_AU3_DAY2_TO_KM3_S2
    } else {
        body_gm_km3_s2(body)
    };
    let v_esc_sq_km2_s2 = 2.0 * mu_km3_s2 / r_km;
    let v_imp_m_s = 1_000.0 * (v_inf_km_s * v_inf_km_s + v_esc_sq_km2_s2).sqrt();

    let energy_joules = 0.5 * mass_kg * v_imp_m_s * v_imp_m_s;
    let energy_mt = energy_joules / JOULES_PER_MEGATON;
    (diameter_m, energy_mt)
}

/// Palermo Technical Impact Hazard Scale (Chesley et al. 2002, Icarus 159, 423).
///
/// `f_B = 0.03 * E^(-0.8)` (yr^-1), `PS = log10(IP / (f_B * dt_years))`.
/// Returns `f64::NEG_INFINITY` if `ip <= 0`, `dt_years <= 0`, or `energy_megatons <= 0`.
pub fn palermo_scale(ip: f64, dt_years: f64, energy_megatons: f64) -> f64 {
    if ip <= 0.0
        || !ip.is_finite()
        || dt_years <= 0.0
        || !dt_years.is_finite()
        || energy_megatons <= 0.0
        || !energy_megatons.is_finite()
    {
        return f64::NEG_INFINITY;
    }
    let f_b = 0.03 * energy_megatons.powf(-0.8);
    (ip / (f_b * dt_years)).log10()
}

/// Torino Impact Hazard Scale integer rating `0..=10` (Binzel 2000; NASA CNEOS 2005 revision).
///
/// Maps `(impact_probability, energy_megatons)` to the standard color-coded hazard zones:
/// - `0` (white): `E < 1 Mt`, `IP <= 0`, or below background (`IP * E < 0.01`).
/// - `1` (green): routine discovery (`0.01 <= IP * E < 1.0`, or `E < 100 Mt` with `IP < 0.01`).
/// - `2` (yellow): close pass, unlikely impact (`E >= 100 Mt`, `IP < 0.01`, `IP * E >= 1.0`).
/// - `3` (yellow): `1 <= E < 100 Mt`, `0.01 <= IP < 0.99` (localized destruction).
/// - `4` (yellow): `100 <= E < 1e5 Mt`, `0.01 <= IP < 0.1` (regional devastation).
/// - `5` (orange): `100 <= E < 1e5 Mt`, `0.1 <= IP < 0.99` (serious regional threat).
/// - `6` (orange): `E >= 1e5 Mt`, `1e-4 <= IP < 0.01` or `IP * E >= 100` (global threat).
/// - `7` (orange): `E >= 1e5 Mt`, `0.01 <= IP < 0.99` (very threatening global event).
/// - `8`, `9`, `10` (red): certain collision (`IP >= 0.99`) in local, regional, and global bands.
pub fn torino_scale(ip: f64, energy_megatons: f64) -> u8 {
    if ip <= 0.0 || !ip.is_finite() || energy_megatons < 1.0 || !energy_megatons.is_finite() {
        return 0;
    }
    // Red zone: certain collision (IP >= 99%).
    if ip >= 0.99 {
        return if energy_megatons < 100.0 {
            8
        } else if energy_megatons < 1e5 {
            9
        } else {
            10
        };
    }

    let prod = ip * energy_megatons;

    if energy_megatons < 100.0 {
        // Local destruction band [1, 100) Mt.
        if ip >= 0.01 {
            3
        } else if prod >= 0.01 {
            1
        } else {
            0
        }
    } else if energy_megatons < 1e5 {
        // Regional devastation band [100, 1e5) Mt.
        if ip >= 0.1 {
            5
        } else if ip >= 0.01 {
            4
        } else if prod >= 1.0 {
            2
        } else if prod >= 0.01 {
            1
        } else {
            0
        }
    } else {
        // Global catastrophe band >= 1e5 Mt.
        if ip >= 0.01 {
            7
        } else if ip >= 1e-4 || prod >= 100.0 {
            6
        } else if prod >= 1.0 {
            2
        } else if prod >= 0.01 {
            1
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// Line of Variations (LOV) impact probability
// ---------------------------------------------------------------------------

/// Add a `Vec6` displacement to a `CartesianElements` state in the same frame.
fn displace_state(base: &CartesianElements, delta: Vec6) -> CartesianElements {
    CartesianElements::new(base.pos + delta.pos(), base.vel + delta.vel(), base.frame)
}

/// Shared context for Line of Variations (LOV) encounter evaluation and minimization.
struct LovContext<'a> {
    state0_ecl: CartesianElements,
    u_lov: Vec6,
    epoch0: Epoch,
    to_epoch: Epoch,
    body: Body,
    bplane_cfg: &'a BPlaneConfig,
    ephem: &'a dyn PlanetaryEphemeris,
}

/// Output of evaluating an LOV sample near a reference encounter epoch.
struct LovEncounterEval {
    enc: BPlaneEncounter,
    phi: Mat6,
    jac_b: [[f64; 6]; 2],
}

/// Evaluate the closest B-plane encounter of an LOV sample at `sigma` matching a target epoch
/// window `[epoch_ref - window_days, epoch_ref + window_days]`.
fn evaluate_lov_encounter_near(
    ctx: &LovContext<'_>,
    sigma: f64,
    epoch_ref: Epoch,
    window_days: f64,
    cov0_ecl: Option<Mat6>,
) -> Result<Option<LovEncounterEval>> {
    let displaced = displace_state(&ctx.state0_ecl, Vec6(ctx.u_lov.0.map(|c| c * sigma)));
    let span_total = ctx.to_epoch.sub_days(ctx.epoch0);
    let prop_dir = if span_total >= 0.0 { 1.0 } else { -1.0 };

    // Avoid propagating far past the target encounter window when scanning/refining a known VI.
    let margin_days = window_days.min(10.0);
    let target_end_offset = (epoch_ref.sub_days(ctx.epoch0)).abs() + margin_days;
    let scan_to_epoch = if target_end_offset < span_total.abs() {
        ctx.epoch0.add_days(prop_dir * target_end_offset)
    } else {
        ctx.to_epoch
    };

    let force = SoftenedImpactForceModel::new(ctx.ephem, &ctx.bplane_cfg.force_config, ctx.body);
    let prop = GaussRadau15::new(&force).with_epsilon(ctx.bplane_cfg.ias15_epsilon);

    let stop_radius_au = body_radius_km(ctx.body) / AU_KM;
    let (_, approaches) = prop.propagate_with_close_approaches_until_impact(
        &displaced,
        ctx.epoch0,
        scan_to_epoch,
        ctx.ephem,
        &[ctx.body],
        ctx.bplane_cfg.threshold_au,
        ctx.body,
        stop_radius_au,
    )?;

    // Pick the close approach nearest to `epoch_ref` within `window_days`.
    let best_ca = approaches
        .into_iter()
        .filter(|ca| (ca.epoch.sub_days(epoch_ref)).abs() <= window_days)
        .min_by(|a, b| {
            let da = (a.epoch.sub_days(epoch_ref)).abs();
            let db = (b.epoch.sub_days(epoch_ref)).abs();
            da.total_cmp(&db)
        });

    let Some(ca) = best_ca else {
        return Ok(None);
    };

    let pt0 = PropagationPoint {
        state: displaced,
        epoch: ctx.epoch0,
        phi: Mat6::IDENTITY,
    };
    let (pt_end, maybe_enc) = evaluate_close_approach(
        &prop,
        &force,
        ctx.ephem,
        ctx.body,
        ca,
        pt0,
        prop_dir,
        cov0_ecl,
        ctx.bplane_cfg.ca_epoch_tol_days,
    )?;

    Ok(maybe_enc.map(|(enc, jac_b)| LovEncounterEval {
        enc,
        phi: pt_end.phi,
        jac_b,
    }))
}

/// Golden-section minimization of B-plane miss distance `b(sigma)` on `[sig_lo, sig_hi]`.
fn refine_lov_minimum(
    ctx: &LovContext<'_>,
    sig_lo: f64,
    sig_hi: f64,
    epoch_ref: Epoch,
) -> Result<f64> {
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut a = sig_lo.min(sig_hi);
    let mut b = sig_lo.max(sig_hi);
    let window_days = 45.0;

    let eval_b = |s: f64| -> Result<f64> {
        match evaluate_lov_encounter_near(ctx, s, epoch_ref, window_days, None)? {
            Some(ev) => Ok(ev.enc.b_km),
            None => Ok(f64::INFINITY),
        }
    };

    let mut x1 = b - INV_PHI * (b - a);
    let mut x2 = a + INV_PHI * (b - a);
    let mut f1 = eval_b(x1)?;
    let mut f2 = eval_b(x2)?;

    for _ in 0..12 {
        if (b - a).abs() < 1e-4 {
            break;
        }
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - INV_PHI * (b - a);
            f1 = eval_b(x1)?;
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + INV_PHI * (b - a);
            f2 = eval_b(x2)?;
        }
    }
    Ok(if f1 < f2 { x1 } else { x2 })
}

/// Line of Variations (LOV) impact probability assessment (Milani et al. 2005 / JPL Sentry).
///
/// Samples `cfg.n_sigma` points uniformly in `[-cfg.sigma_max, +cfg.sigma_max]` along the
/// principal eigenvector (largest eigenvalue) of `cov0`, propagates all samples in parallel via
/// `rayon` with [`GaussRadau15`], groups encounters into close-approach families, brackets and
/// refines every local minimum of `b(sigma)` along the LOV, computes exact locally-linearized
/// 2D Gaussian + LOV Virtual Impactor probabilities, and evaluates cumulative Palermo and
/// Torino hazard scales.
#[allow(clippy::too_many_arguments)]
pub fn compute_lov_impact_probability(
    state0: &CartesianElements,
    cov0: &Mat6,
    epoch0: Epoch,
    to_epoch: Epoch,
    body: Body,
    abs_mag_h: f64,
    cfg: &ImpactProbabilityConfig,
    ephem: &dyn PlanetaryEphemeris,
) -> Result<ImpactProbabilityResult> {
    if cfg.n_sigma < 3 {
        return Err(StatOrbError::InvalidArgument(
            "ImpactProbabilityConfig::n_sigma must be at least 3".into(),
        ));
    }
    if cfg.sigma_max <= 0.0 || !cfg.sigma_max.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "ImpactProbabilityConfig::sigma_max must be strictly positive".into(),
        ));
    }
    if cfg.threshold_au <= 0.0 || !cfg.threshold_au.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "ImpactProbabilityConfig::threshold_au must be strictly positive".into(),
        ));
    }

    let state0_ecl = state0.in_frame(Frame::Ecliptic);
    let cov0_ecl = rotate_cov_6x6(cov0, state0.frame, Frame::Ecliptic);

    let eigen = symmetric_eigen_6x6(&cov0_ecl)?;
    let lam_max = eigen.eigenvalues[0];
    if lam_max <= 0.0 || !lam_max.is_finite() {
        return Err(StatOrbError::Singular(
            "covariance matrix has no strictly positive principal eigenvalue for LOV".into(),
        ));
    }
    let sqrt_lam = lam_max.sqrt();
    let u_lov = Vec6(eigen.eigenvectors[0].0.map(|c| c * sqrt_lam));

    let bplane_cfg = BPlaneConfig {
        threshold_au: cfg.threshold_au,
        force_config: cfg.force_config.clone(),
        ias15_epsilon: cfg.ias15_epsilon,
        ca_epoch_tol_days: cfg.ca_epoch_tol_days,
    };

    // Nominal linear B-plane encounters for reference linear IP.
    let nominal_encounters = find_bplane_encounters(
        &state0_ecl,
        epoch0,
        Some(cov0_ecl),
        to_epoch,
        body,
        &bplane_cfg,
        ephem,
    )?;
    let linear_cum_ip = 1.0
        - nominal_encounters
            .iter()
            .fold(1.0, |acc, e| acc * (1.0 - e.linear_impact_probability));

    // Generate LOV sigma grid in [-sigma_max, +sigma_max].
    let sigmas: Vec<f64> = (0..cfg.n_sigma)
        .map(|i| {
            let frac = i as f64 / (cfg.n_sigma - 1) as f64;
            -cfg.sigma_max + 2.0 * cfg.sigma_max * frac
        })
        .collect();

    // Propagate all LOV samples in parallel via rayon.
    let sample_results: Result<Vec<(usize, f64, Vec<BPlaneEncounter>)>> = sigmas
        .par_iter()
        .enumerate()
        .map(|(idx, &sigma)| {
            let st = displace_state(&state0_ecl, Vec6(u_lov.0.map(|c| c * sigma)));
            let encs =
                find_bplane_encounters(&st, epoch0, None, to_epoch, body, &bplane_cfg, ephem)?;
            Ok((idx, sigma, encs))
        })
        .collect();
    let sample_results = sample_results?;

    let mut min_distance_km = f64::INFINITY;
    let mut min_distance_epoch = None;
    let mut n_impacts = 0usize;
    let mut v_inf_at_min = 0.0_f64;

    // Track per-family encounters grouped by epoch (within 30 days of family mean epoch).
    struct FamilyPoint {
        sample_idx: usize,
        sigma: f64,
        enc: BPlaneEncounter,
    }
    struct EncounterFamily {
        mean_mjd: f64,
        points: Vec<FamilyPoint>,
    }

    let mut families: Vec<EncounterFamily> = Vec::new();
    for (idx, sigma, encs) in sample_results {
        let mut sample_impacted = false;
        for enc in encs {
            if enc.r_ca_km < min_distance_km {
                min_distance_km = enc.r_ca_km;
                min_distance_epoch = Some(enc.epoch_ca);
                v_inf_at_min = enc.v_inf_km_s;
            }
            if enc.b_km <= enc.capture_radius_km || enc.r_ca_km <= enc.body_radius_km {
                sample_impacted = true;
            }
            let mjd = enc.epoch_ca.mjd_tt();
            if let Some(fam) = families
                .iter_mut()
                .find(|f| (f.mean_mjd - mjd).abs() < 30.0)
            {
                let n = fam.points.len() as f64;
                fam.mean_mjd = (fam.mean_mjd * n + mjd) / (n + 1.0);
                fam.points.push(FamilyPoint {
                    sample_idx: idx,
                    sigma,
                    enc,
                });
            } else {
                families.push(EncounterFamily {
                    mean_mjd: mjd,
                    points: vec![FamilyPoint {
                        sample_idx: idx,
                        sigma,
                        enc,
                    }],
                });
            }
        }
        if sample_impacted {
            n_impacts += 1;
        }
    }

    // For each encounter family, find local minima of b(sigma), refine them, and compute VI IPs.
    let mut virtual_impactors = Vec::new();
    for fam in &mut families {
        fam.points.sort_by_key(|p| p.sample_idx);
        let pts = &fam.points;
        if pts.is_empty() {
            continue;
        }

        let mut brackets: Vec<(f64, f64, Epoch)> = Vec::new();
        if pts.len() == 1 {
            let p = &pts[0];
            let dsig = 2.0 * cfg.sigma_max / (cfg.n_sigma - 1) as f64;
            brackets.push((
                (p.sigma - dsig).max(-cfg.sigma_max),
                (p.sigma + dsig).min(cfg.sigma_max),
                p.enc.epoch_ca,
            ));
        } else if pts.len() == 2 {
            let best = if pts[0].enc.b_km <= pts[1].enc.b_km {
                &pts[0]
            } else {
                &pts[1]
            };
            brackets.push((pts[0].sigma, pts[1].sigma, best.enc.epoch_ca));
        } else {
            for k in 0..pts.len() {
                let b_k = pts[k].enc.b_km;
                let is_min = if k == 0 {
                    b_k < pts[1].enc.b_km
                } else if k + 1 == pts.len() {
                    b_k < pts[k - 1].enc.b_km
                } else {
                    b_k <= pts[k - 1].enc.b_km
                        && b_k <= pts[k + 1].enc.b_km
                        && (b_k < pts[k - 1].enc.b_km || b_k < pts[k + 1].enc.b_km)
                };
                if is_min {
                    let lo = if k == 0 {
                        pts[0].sigma
                    } else {
                        pts[k - 1].sigma
                    };
                    let hi = if k + 1 == pts.len() {
                        pts[k].sigma
                    } else {
                        pts[k + 1].sigma
                    };
                    brackets.push((lo, hi, pts[k].enc.epoch_ca));
                }
            }
            if brackets.is_empty() {
                // Flat plateau: pick the sample closest to sigma = 0.
                if let Some(best) = pts
                    .iter()
                    .min_by(|a, b| a.sigma.abs().total_cmp(&b.sigma.abs()))
                {
                    let lo = pts[0].sigma;
                    let hi = pts[pts.len() - 1].sigma;
                    brackets.push((lo, hi, best.enc.epoch_ca));
                }
            }
        }

        let lov_ctx = LovContext {
            state0_ecl,
            u_lov,
            epoch0,
            to_epoch,
            body,
            bplane_cfg: &bplane_cfg,
            ephem,
        };
        for (sig_lo, sig_hi, epoch_ref) in brackets {
            let sigma_vi = refine_lov_minimum(&lov_ctx, sig_lo, sig_hi, epoch_ref)?;

            if let Some(ev) =
                evaluate_lov_encounter_near(&lov_ctx, sigma_vi, epoch_ref, 45.0, Some(cov0_ecl))?
            {
                let enc_vi = ev.enc;
                let phi_vi = ev.phi;
                let jac_b = ev.jac_b;
                // Update overall closest approach if the refined VI is closer.
                if enc_vi.r_ca_km < min_distance_km {
                    min_distance_km = enc_vi.r_ca_km;
                    min_distance_epoch = Some(enc_vi.epoch_ca);
                    v_inf_at_min = enc_vi.v_inf_km_s;
                }

                // Local B-plane tangent derivative along the LOV: g = J_B * Phi_VI * u_lov (km / sigma).
                let dx_ca = phi_vi.mul_vec(u_lov);
                let mut g_xi = 0.0;
                let mut g_zeta = 0.0;
                for c in 0..6 {
                    g_xi += jac_b[0][c] * dx_ca.0[c];
                    g_zeta += jac_b[1][c] * dx_ca.0[c];
                }

                // Locally linearized Gaussian mean shifted back from sigma_vi to sigma = 0:
                //   B_eff = B(sigma_vi) - g * sigma_vi
                // Unifies exact 2D linear Gaussian IP and Milani (2005) nonlinear LOV IP.
                let eff_xi = enc_vi.xi_km - g_xi * sigma_vi;
                let eff_zeta = enc_vi.zeta_km - g_zeta * sigma_vi;
                let vi_ip = gaussian_disk_probability(
                    eff_xi,
                    eff_zeta,
                    enc_vi.sigma_xi_km,
                    enc_vi.sigma_zeta_km,
                    enc_vi.corr_xi_zeta,
                    enc_vi.capture_radius_km,
                );

                // Record as a Virtual Impactor if it enters the capture disk or has non-negligible IP.
                if enc_vi.b_km <= enc_vi.capture_radius_km || vi_ip > 1e-12 {
                    let dt_years = (enc_vi.epoch_ca.sub_days(epoch0)).abs() / DAYS_PER_YEAR;
                    let (_, e_mt) = impact_energy_megatons_for_body(
                        abs_mag_h,
                        enc_vi.v_inf_km_s,
                        cfg.albedo,
                        cfg.density_kg_m3,
                        body,
                    );
                    let ps = palermo_scale(vi_ip, dt_years, e_mt);
                    let ts = torino_scale(vi_ip, e_mt);

                    virtual_impactors.push(VirtualImpactor {
                        sigma_vi,
                        epoch_ca: enc_vi.epoch_ca,
                        b_min_km: enc_vi.b_km,
                        r_ca_km: enc_vi.r_ca_km,
                        capture_radius_km: enc_vi.capture_radius_km,
                        v_inf_km_s: enc_vi.v_inf_km_s,
                        impact_probability: vi_ip,
                        palermo_scale: ps,
                        torino_scale: ts,
                        encounter: enc_vi,
                    });
                }
            }
        }
    }

    // Cumulative IP across all VIs (and fall back to nominal linear IP if no VIs were bracketed).
    let vi_cum_ip = 1.0
        - virtual_impactors
            .iter()
            .fold(1.0, |acc, vi| acc * (1.0 - vi.impact_probability));
    let impact_probability = if virtual_impactors.is_empty() {
        linear_cum_ip
    } else {
        vi_cum_ip.clamp(0.0, 1.0)
    };

    // Representative diameter & energy (from highest-IP VI, closest encounter, or v_inf = 0).
    let rep_v_inf = virtual_impactors
        .iter()
        .max_by(|a, b| a.impact_probability.total_cmp(&b.impact_probability))
        .map(|vi| vi.v_inf_km_s)
        .unwrap_or(v_inf_at_min);
    let (diameter_m, energy_megatons) =
        impact_energy_megatons_for_body(abs_mag_h, rep_v_inf, cfg.albedo, cfg.density_kg_m3, body);

    let overall_palermo = if !virtual_impactors.is_empty() {
        virtual_impactors
            .iter()
            .map(|vi| vi.palermo_scale)
            .fold(f64::NEG_INFINITY, f64::max)
    } else if impact_probability > 0.0 {
        let dt_yr = min_distance_epoch
            .map(|e| (e.sub_days(epoch0)).abs() / DAYS_PER_YEAR)
            .unwrap_or_else(|| (to_epoch.sub_days(epoch0)).abs() / DAYS_PER_YEAR);
        palermo_scale(impact_probability, dt_yr, energy_megatons)
    } else {
        f64::NEG_INFINITY
    };

    let overall_torino = if !virtual_impactors.is_empty() {
        virtual_impactors
            .iter()
            .map(|vi| vi.torino_scale)
            .max()
            .unwrap_or(0)
    } else {
        torino_scale(impact_probability, energy_megatons)
    };

    Ok(ImpactProbabilityResult {
        body,
        epoch0,
        to_epoch,
        impact_probability,
        linear_impact_probability: Some(linear_cum_ip.clamp(0.0, 1.0)),
        ci95_lower: None,
        ci95_upper: None,
        min_distance_km,
        min_distance_epoch,
        diameter_m,
        energy_megatons,
        palermo_scale: overall_palermo,
        torino_scale: overall_torino,
        n_samples: cfg.n_sigma,
        n_impacts,
        virtual_impactors,
    })
}

// ---------------------------------------------------------------------------
// Monte Carlo / Bayesian OrbitEnsemble impact probability
// ---------------------------------------------------------------------------

/// Wilson score 95% confidence interval for proportion `p_hat` with effective sample size `n_eff`.
pub(crate) fn wilson_ci95(p_hat: f64, n_eff: f64) -> (f64, f64) {
    if n_eff <= 0.0 || !n_eff.is_finite() || !p_hat.is_finite() {
        return (0.0, 1.0);
    }
    let p = p_hat.clamp(0.0, 1.0);
    let z2 = Z_95 * Z_95;
    let denom = 1.0 + z2 / n_eff;
    let center = (p + 0.5 * z2 / n_eff) / denom;
    let half = (Z_95 / denom) * (p * (1.0 - p) / n_eff + z2 / (4.0 * n_eff * n_eff)).sqrt();
    (
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

/// Propagate every clone in an [`OrbitEnsemble`] in parallel via `rayon` with [`GaussRadau15`]
/// using default [`ImpactProbabilityConfig`] settings and compute weighted impact probability,
/// 95% Wilson confidence interval, minimum encounter distance, and Palermo / Torino scales.
pub fn compute_ensemble_impact_probability(
    ensemble: &OrbitEnsemble,
    to_epoch: Epoch,
    body: Body,
    abs_mag_h: f64,
    ephem: &dyn PlanetaryEphemeris,
) -> Result<ImpactProbabilityResult> {
    compute_ensemble_impact_probability_with_config(
        ensemble,
        to_epoch,
        body,
        abs_mag_h,
        &ImpactProbabilityConfig::default(),
        ephem,
    )
}

/// Configurable version of [`compute_ensemble_impact_probability`].
pub fn compute_ensemble_impact_probability_with_config(
    ensemble: &OrbitEnsemble,
    to_epoch: Epoch,
    body: Body,
    abs_mag_h: f64,
    cfg: &ImpactProbabilityConfig,
    ephem: &dyn PlanetaryEphemeris,
) -> Result<ImpactProbabilityResult> {
    if ensemble.samples.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "orbit ensemble has no samples".into(),
        ));
    }
    if cfg.threshold_au <= 0.0 || !cfg.threshold_au.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "ImpactProbabilityConfig::threshold_au must be strictly positive".into(),
        ));
    }

    let r_body_km = body_radius_km(body);
    let mu_body_km3_s2 = body_gm_km3_s2(body);

    struct CloneOutcome {
        weight: f64,
        impacted: bool,
        min_r_ca_km: f64,
        min_epoch: Option<Epoch>,
        v_inf_km_s: Option<f64>,
        impact_epoch: Option<Epoch>,
        impact_v_inf_km_s: Option<f64>,
    }

    let outcomes: Result<Vec<CloneOutcome>> = ensemble
        .samples
        .par_iter()
        .map(|sample| {
            let state_ecl = sample.orbit.to_cartesian(Frame::Ecliptic)?;
            let force = SoftenedImpactForceModel::new(ephem, &cfg.force_config, body);
            let prop = GaussRadau15::new(&force).with_epsilon(cfg.ias15_epsilon);

            let stop_radius_au = r_body_km / AU_KM;
            let (_, approaches) = prop.propagate_with_close_approaches_until_impact(
                &state_ecl,
                sample.orbit.epoch,
                to_epoch,
                ephem,
                &[body],
                cfg.threshold_au,
                body,
                stop_radius_au,
            )?;

            let mut impacted = false;
            let mut min_r = f64::INFINITY;
            let mut min_ep = None;
            let mut v_inf_min = None;
            let mut imp_ep = None;
            let mut imp_v_inf = None;

            for ca in approaches {
                let r_km = ca.distance_au * AU_KM;
                let v_rel_km_s = ca.rel_vel_au_day * AU_DAY_TO_KM_S;
                let v_inf_sq = (v_rel_km_s * v_rel_km_s - 2.0 * mu_body_km3_s2 / r_km).max(0.0);
                let v_inf = v_inf_sq.sqrt();

                if r_km < min_r {
                    min_r = r_km;
                    min_ep = Some(ca.epoch);
                    v_inf_min = Some(v_inf);
                }
                if r_km <= r_body_km {
                    impacted = true;
                    if imp_ep.is_none() {
                        imp_ep = Some(ca.epoch);
                        imp_v_inf = Some(v_inf);
                    }
                }
            }

            let w = if sample.weight.is_finite() && sample.weight > 0.0 {
                sample.weight
            } else {
                0.0
            };

            Ok(CloneOutcome {
                weight: w,
                impacted,
                min_r_ca_km: min_r,
                min_epoch: min_ep,
                v_inf_km_s: v_inf_min,
                impact_epoch: imp_ep,
                impact_v_inf_km_s: imp_v_inf,
            })
        })
        .collect();
    let outcomes = outcomes?;

    let total_w: f64 = outcomes.iter().map(|o| o.weight).sum();
    let use_uniform = total_w <= 0.0 || !total_w.is_finite();

    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    let mut imp_w = 0.0;
    let mut n_impacts = 0usize;
    let mut min_distance_km = f64::INFINITY;
    let mut min_distance_epoch = None;
    let mut v_inf_at_min = 0.0_f64;

    let mut imp_v_inf_sum = 0.0;
    let mut imp_dt_days_sum = 0.0;

    for o in &outcomes {
        let w = if use_uniform { 1.0 } else { o.weight };
        sum_w += w;
        sum_w2 += w * w;

        if o.min_r_ca_km < min_distance_km {
            min_distance_km = o.min_r_ca_km;
            min_distance_epoch = o.min_epoch;
            v_inf_at_min = o.v_inf_km_s.unwrap_or(0.0);
        }

        if o.impacted {
            n_impacts += 1;
            imp_w += w;
            imp_v_inf_sum += w * o.impact_v_inf_km_s.unwrap_or(0.0);
            if let Some(ep) = o.impact_epoch {
                imp_dt_days_sum += w * (ep.sub_days(ensemble.epoch)).abs();
            }
        }
    }

    let ip = if sum_w > 0.0 {
        (imp_w / sum_w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let n_eff = if sum_w2 > 0.0 {
        (sum_w * sum_w) / sum_w2
    } else {
        outcomes.len() as f64
    };
    let (ci95_lo, ci95_hi) = wilson_ci95(ip, n_eff);

    let rep_v_inf = if imp_w > 0.0 {
        imp_v_inf_sum / imp_w
    } else {
        v_inf_at_min
    };
    let (diameter_m, energy_megatons) =
        impact_energy_megatons_for_body(abs_mag_h, rep_v_inf, cfg.albedo, cfg.density_kg_m3, body);

    let dt_years = if imp_w > 0.0 {
        (imp_dt_days_sum / imp_w) / DAYS_PER_YEAR
    } else if let Some(ep) = min_distance_epoch {
        (ep.sub_days(ensemble.epoch)).abs() / DAYS_PER_YEAR
    } else {
        (to_epoch.sub_days(ensemble.epoch)).abs() / DAYS_PER_YEAR
    };

    let ps = palermo_scale(ip, dt_years, energy_megatons);
    let ts = torino_scale(ip, energy_megatons);

    Ok(ImpactProbabilityResult {
        body,
        epoch0: ensemble.epoch,
        to_epoch,
        impact_probability: ip,
        linear_impact_probability: None,
        ci95_lower: Some(ci95_lo),
        ci95_upper: Some(ci95_hi),
        min_distance_km,
        min_distance_epoch,
        diameter_m,
        energy_megatons,
        palermo_scale: ps,
        torino_scale: ts,
        n_samples: outcomes.len(),
        n_impacts,
        virtual_impactors: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SampleOrbit;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use statorb_core::constants::{GM_EARTH, GM_SUN};
    use statorb_core::{Orbit, OrbitalElements, TimeScale};
    use statorb_dynamics::UniversalTwoBody;
    use statorb_ephem::AnalyticalEphemeris;

    fn sample_standard_normal(rng: &mut ChaCha8Rng) -> f64 {
        let u1: f64 = rng.random::<f64>().max(1e-300);
        let u2: f64 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    #[test]
    fn test_erfc_and_normal_cdf_accuracy() {
        let refs = [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (1.5, 0.033_894_853_524_689_27),
            (2.0, 0.004_677_734_981_047_266),
            (3.0, 2.209_049_699_858_544e-5),
            (5.0, 1.537_459_794_428_035e-12),
        ];
        for (x, expected) in refs {
            let got = erfc_exact(x);
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-13,
                "erfc({x}): got {got:.16e}, expected {expected:.16e}, rel {rel:.3e}"
            );
            let sum = erf_exact(x) + erfc_exact(x);
            assert!(
                (sum - 1.0).abs() < 1e-14,
                "erf({x}) + erfc({x}) = {sum:.16}"
            );
        }

        // Deep-tail normal CDF difference without floating-point cancellation.
        let p_tail = normal_cdf_diff(6.0, 8.0);
        // Phi(8) - Phi(6) = 0.5 * (erfc(6/sqrt(2)) - erfc(8/sqrt(2))) ~ 9.865876e-10
        assert!(
            (p_tail - 9.865_876_4e-10).abs() / 9.865_876_4e-10 < 1e-6,
            "deep tail normal_cdf_diff(6, 8) = {p_tail:.12e}"
        );

        // Verify 16-point Gauss-Legendre integrates x^30 exactly.
        let integral_x30: f64 = gl16().iter().map(|&(x, w)| w * x.powi(30)).sum();
        assert!(
            (integral_x30 - 2.0 / 31.0).abs() < 1e-14,
            "GL16 x^30 = {integral_x30:.16}"
        );
    }

    #[test]
    fn test_analytical_hyperbolic_bplane_identities() {
        let ephem = AnalyticalEphemeris::new();
        let epoch_ca = Epoch::from_calendar(2029, 4, 13.9, TimeScale::Tt).expect("valid date");
        let earth_state = ephem
            .body_state_heliocentric(Body::Earth, epoch_ca, Frame::Ecliptic)
            .expect("earth state");
        let vp = earth_state.vel();

        // Construct an exact planetocentric hyperbolic encounter at pericenter:
        // r_ca = 20_000 km along an arbitrary unit vector p_hat, v_ca perpendicular along q_hat.
        let r_ca_km = 20_000.0;
        let v_inf_target_km_s = 12.0;
        let mu_earth = body_gm_km3_s2(Body::Earth);
        let v_ca_km_s = (v_inf_target_km_s * v_inf_target_km_s + 2.0 * mu_earth / r_ca_km).sqrt();
        let b_expected_km = r_ca_km
            * (1.0 + 2.0 * mu_earth / (r_ca_km * v_inf_target_km_s * v_inf_target_km_s)).sqrt();

        // Choose p_hat in the anti-velocity hemisphere so zeta > 0 (late arrival).
        let p_hat = Vec3::new(0.3, -0.8, 0.519_615_242_270_663_2)
            .normalized()
            .expect("unit p_hat");
        let aux = Vec3::new(-0.5, 0.2, 0.842_614_977_317_635_9);
        let q_hat = (aux - p_hat * aux.dot(p_hat))
            .normalized()
            .expect("unit q_hat");

        let rel_pos_au = p_hat * (r_ca_km / AU_KM);
        let rel_vel_au_day = q_hat * (v_ca_km_s / AU_DAY_TO_KM_S);

        let enc =
            compute_bplane_from_state(rel_pos_au, rel_vel_au_day, vp, Body::Earth, epoch_ca, None)
                .expect("bplane at pericenter");

        // Verify analytical identities to high precision.
        assert!((enc.r_ca_km - r_ca_km).abs() < 1e-9);
        assert!((enc.v_rel_km_s - v_ca_km_s).abs() < 1e-11);
        assert!(
            (enc.v_inf_km_s - v_inf_target_km_s).abs() < 1e-11,
            "v_inf mismatch: {} vs {}",
            enc.v_inf_km_s,
            v_inf_target_km_s
        );
        assert!(
            (enc.b_km - b_expected_km).abs() / b_expected_km < 1e-12,
            "b mismatch: {} vs {}",
            enc.b_km,
            b_expected_km
        );
        assert!((enc.xi_km.hypot(enc.zeta_km) - enc.b_km).abs() < 1e-10);

        // Verify orthonormal right-handed Valsecchi (2003) triad (xi, eta, zeta) = (T, S, R).
        assert!((enc.s_hat.norm() - 1.0).abs() < 1e-14);
        assert!((enc.t_hat.norm() - 1.0).abs() < 1e-14);
        assert!((enc.r_hat.norm() - 1.0).abs() < 1e-14);
        assert!(enc.s_hat.dot(enc.t_hat).abs() < 1e-14);
        assert!(enc.s_hat.dot(enc.r_hat).abs() < 1e-14);
        assert!(enc.t_hat.dot(enc.r_hat).abs() < 1e-14);
        assert!((enc.t_hat.cross(enc.s_hat) - enc.r_hat).norm() < 1e-14);
        assert!(
            enc.t_hat.dot(vp.cross(enc.s_hat)) > 0.0,
            "T_hat (xi_hat) must align with v_p x S_hat (Valsecchi 2003)"
        );
        assert!(
            enc.s_hat.dot(rel_vel_au_day) > 0.0,
            "S_hat must be incoming"
        );
        assert!(
            enc.r_hat.dot(-vp) > 0.0,
            "R_hat must point opposite to planet velocity"
        );

        // Verify invariance along the two-body planetocentric hyperbola (+/- 2 hours from pericenter).
        let planet_prop = UniversalTwoBody::new(GM_EARTH);
        let state_ca = CartesianElements::new(rel_pos_au, rel_vel_au_day, Frame::Ecliptic);
        for dt_hours in [-2.0_f64, 2.0_f64] {
            let ep = epoch_ca.add_days(dt_hours / 24.0);
            let shifted = planet_prop
                .propagate_state(&state_ca, epoch_ca, ep)
                .expect("hyperbolic two-body propagation");
            let enc_shifted =
                compute_bplane_from_state(shifted.pos, shifted.vel, vp, Body::Earth, ep, None)
                    .expect("bplane away from pericenter");
            assert!(
                (enc_shifted.xi_km - enc.xi_km).abs() < 1e-6,
                "xi invariance failed at {dt_hours} h: {} vs {}",
                enc_shifted.xi_km,
                enc.xi_km
            );
            assert!(
                (enc_shifted.zeta_km - enc.zeta_km).abs() < 1e-6,
                "zeta invariance failed at {dt_hours} h: {} vs {}",
                enc_shifted.zeta_km,
                enc.zeta_km
            );
            assert!(
                (enc_shifted.b_km - enc.b_km).abs() < 1e-6,
                "b invariance failed"
            );
            assert!((enc_shifted.s_hat - enc.s_hat).norm() < 1e-11);
        }

        // Verify multi-body capture radii (Mars, Jupiter, Moon).
        for body in [Body::Moon, Body::Mars, Body::Jupiter] {
            let r_p = body_radius_km(body);
            let mu_b = body_gm_km3_s2(body);
            let r_test = 3.0 * r_p;
            let v_inf_b = 10.0;
            let v_p = (v_inf_b * v_inf_b + 2.0 * mu_b / r_test).sqrt();
            let enc_b = compute_bplane_from_state(
                p_hat * (r_test / AU_KM),
                q_hat * (v_p / AU_DAY_TO_KM_S),
                vp,
                body,
                epoch_ca,
                None,
            )
            .expect("multi-body bplane");
            let expected_b = r_test * (1.0 + 2.0 * mu_b / (r_test * v_inf_b * v_inf_b)).sqrt();
            assert!((enc_b.b_km - expected_b).abs() / expected_b < 1e-11);
            assert!(enc_b.capture_radius_km > r_p);
        }

        // Verify singularity-free head-on rectilinear incoming trajectory (h = 0, b = 0).
        let s_in = Vec3::new(0.6, 0.8, 0.0);
        let r_rect_km = 50_000.0;
        let v_rect_km_s = (10.0_f64 * 10.0 + 2.0 * mu_earth / r_rect_km).sqrt();
        let mut cov_diag = Mat6::ZERO;
        for i in 0..3 {
            cov_diag.0[i][i] = (1_000.0 / AU_KM).powi(2);
            cov_diag.0[i + 3][i + 3] = (0.01 / AU_DAY_TO_KM_S).powi(2);
        }
        let enc_rect = compute_bplane_from_state(
            (-s_in) * (r_rect_km / AU_KM),
            s_in * (v_rect_km_s / AU_DAY_TO_KM_S),
            vp,
            Body::Earth,
            epoch_ca,
            Some(cov_diag),
        )
        .expect("head-on rectilinear bplane");
        assert!(enc_rect.b_km < 1e-9);
        assert!(enc_rect.linear_impact_probability > 0.99);
    }

    #[test]
    fn test_gaussian_disk_probability_all_regimes() {
        // 1. Exact analytical centered isotropic formula: P = 1 - exp(-R^2 / (2 sigma^2)).
        let sigma = 10_000.0;
        for ratio in [0.01_f64, 0.1, 0.5, 1.0, 2.0, 4.0, 6.0] {
            let r = ratio * sigma;
            let expected = 1.0 - (-0.5 * ratio * ratio).exp();
            let got = gaussian_disk_probability(0.0, 0.0, sigma, sigma, 0.0, r);
            assert!(
                (got - expected).abs() < 1e-11,
                "centered isotropic ratio={ratio}: got {got:.15}, expected {expected:.15}"
            );
        }

        // 2. Off-center correlated 2D Gaussian vs. 500,000-sample Monte Carlo.
        let mu_xi = 8_000.0;
        let mu_zeta = -5_000.0;
        let s_xi = 12_000.0;
        let s_zeta = 7_000.0;
        let corr = 0.75;
        let radius = 9_500.0;

        let exact = gaussian_disk_probability(mu_xi, mu_zeta, s_xi, s_zeta, corr, radius);
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n_mc = 400_000usize;
        let mut hits = 0usize;
        let s_cond = (1.0 - corr * corr).sqrt();
        for _ in 0..n_mc {
            let z1 = sample_standard_normal(&mut rng);
            let z2 = sample_standard_normal(&mut rng);
            let xi = mu_xi + s_xi * z1;
            let zeta = mu_zeta + s_zeta * (corr * z1 + s_cond * z2);
            if xi * xi + zeta * zeta <= radius * radius {
                hits += 1;
            }
        }
        let mc_p = hits as f64 / n_mc as f64;
        let mc_se = (mc_p * (1.0 - mc_p) / n_mc as f64).sqrt();
        assert!(
            (exact - mc_p).abs() < 4.0 * mc_se,
            "correlated off-center: quad={exact:.6}, mc={mc_p:.6} +/- {:.6}",
            3.0 * mc_se
        );

        // 3. Extreme aspect-ratio LOV ellipse (100,000 : 1), rotated 37 deg.
        let sigma_u = 1_000_000.0;
        let sigma_v = 10.0;
        let angle = 37.0_f64.to_radians();
        let (sa, ca) = angle.sin_cos();
        let var_xi = sigma_u * sigma_u * ca * ca + sigma_v * sigma_v * sa * sa;
        let var_zeta = sigma_u * sigma_u * sa * sa + sigma_v * sigma_v * ca * ca;
        let cov_xz = (sigma_u * sigma_u - sigma_v * sigma_v) * sa * ca;
        let sx = var_xi.sqrt();
        let sz = var_zeta.sqrt();
        let rho = cov_xz / (sx * sz);

        // Place disk at u_c = 1.5 * sigma_u along major axis, v_c = 3_000 km cross-track, R = 10_000 km.
        let u_c = 1.5 * sigma_u;
        let v_c = 3_000.0;
        let mu_x = u_c * ca - v_c * sa;
        let mu_z = u_c * sa + v_c * ca;
        let r_disk = 10_000.0;

        let got_lov = gaussian_disk_probability(mu_x, mu_z, sx, sz, rho, r_disk);
        let chord = (r_disk * r_disk - v_c * v_c).sqrt();
        let expected_1d = normal_cdf_diff((u_c - chord) / sigma_u, (u_c + chord) / sigma_u);
        assert!(
            (got_lov - expected_1d).abs() / expected_1d < 1e-4,
            "extreme LOV aspect ratio: got {got_lov:.10e}, expected_1d {expected_1d:.10e}"
        );

        // 4. Far-off-center 5-sigma tail probability is strictly positive and accurate.
        let p_far = gaussian_disk_probability(50_000.0, 0.0, 10_000.0, 10_000.0, 0.0, 5_000.0);
        assert!(
            p_far > 1e-7 && p_far < 1e-4,
            "5-sigma tail p_far = {p_far:.6e}"
        );
    }

    #[test]
    fn test_valsecchi_resonant_circles() {
        // Apophis-like pre-encounter geometry at Earth:
        // a ~ 0.922 AU, v_inf ~ 5.84 km/s, v_planet ~ 29.78 km/s.
        let v_planet = 29.78;
        let v_inf = 5.84;
        let u = v_inf / v_planet;
        let a_pre = 0.922;
        // 1 / a_pre = 1 - U^2 - 2 U cos(theta)
        let cos_theta: f64 = (1.0 - u * u - 1.0 / a_pre) / (2.0 * u);
        let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
        let mu_earth = body_gm_km3_s2(Body::Earth);
        let c_km = mu_earth / (v_inf * v_inf);

        let resonances = [(7, 6), (6, 5), (5, 4), (1, 1), (4, 5)];
        for &(k, h) in &resonances {
            let circle = valsecchi_circle(
                v_inf,
                v_planet,
                cos_theta,
                mu_earth,
                k,
                h,
                (10_000.0, 35_000.0),
            )
            .expect("reachable resonance");
            assert!(circle.r_km > 0.0 && circle.d_km.is_finite());

            // Verify every point on the Valsecchi circle satisfies the exact Öpik scattering law
            // yielding post-encounter semimajor axis a' / a_p = (k / h)^(2/3).
            for deg in (0..360).step_by(30) {
                let phi = (deg as f64).to_radians();
                let xi = circle.r_km * phi.cos();
                let zeta = circle.d_km + circle.r_km * phi.sin();
                let b2 = xi * xi + zeta * zeta;
                let cos_th_post = ((b2 - c_km * c_km) * cos_theta + 2.0 * c_km * zeta * sin_theta)
                    / (b2 + c_km * c_km);
                let inv_a_post = 1.0 - u * u - 2.0 * u * cos_th_post;
                let a_post = 1.0 / inv_a_post;
                let expected_a = (k as f64 / h as f64).powf(2.0 / 3.0);
                assert!(
                    (a_post - expected_a).abs() < 1e-11,
                    "{k}:{h} circle point at {deg} deg gave a'={a_post:.12}, expected {expected_a:.12}"
                );
            }

            // Nominal point directly on the circle must yield min_distance_km == 0.
            let on_circle = valsecchi_circle(
                v_inf,
                v_planet,
                cos_theta,
                mu_earth,
                k,
                h,
                (circle.r_km, circle.d_km),
            )
            .expect("on-circle check");
            assert!(on_circle.min_distance_km < 1e-10);
        }

        // Unreachable resonance (e.g., 100:1 at low v_inf) must return None.
        assert!(
            valsecchi_circle(v_inf, v_planet, cos_theta, mu_earth, 100, 1, (0.0, 0.0)).is_none()
        );
    }

    #[test]
    fn test_impact_energy_palermo_and_torino_scales() {
        // Apophis-like energy estimate (H = 19.7, v_inf = 5.84 km/s, p_V = 0.15, rho = 2600).
        let (diam_m, energy_mt) = impact_energy_megatons(19.7, 5.84, 0.15, 2_600.0);
        assert!(
            (diam_m - 394.0).abs() < 5.0,
            "Apophis diameter = {diam_m:.1} m"
        );
        assert!(
            energy_mt > 1_200.0 && energy_mt < 2_000.0,
            "Apophis energy = {energy_mt:.1} Mt"
        );

        // Palermo scale exact identity: PS = 0 when IP = f_B * dt_years.
        let e: f64 = 1_000.0;
        let dt: f64 = 10.0;
        let f_b = 0.03 * e.powf(-0.8);
        assert!(palermo_scale(f_b * dt, dt, e).abs() < 1e-13);
        assert!((palermo_scale(10.0 * f_b * dt, dt, e) - 1.0).abs() < 1e-13);
        assert_eq!(palermo_scale(0.0, dt, e), f64::NEG_INFINITY);

        // Torino scale across all 11 levels (0..=10) with historical & canonical cases.
        assert_eq!(torino_scale(1.0, 0.5), 0); // Chelyabinsk-size (< 1 Mt)
        assert_eq!(torino_scale(1e-7, 100.0), 0); // Negligible IP
        assert_eq!(torino_scale(0.002, 10.0), 1); // 2023 DW / routine discovery
        assert_eq!(torino_scale(0.003, 1_000.0), 2); // Apophis 1/300
        assert_eq!(torino_scale(0.02, 8.0), 3); // 2024 YR4 peak
        assert_eq!(torino_scale(0.027, 1_000.0), 4); // Apophis Dec 2004 peak
        assert_eq!(torino_scale(0.25, 1_000.0), 5); // Serious regional threat
        assert_eq!(torino_scale(0.001, 2e5), 6); // Global threat (0.1%)
        assert_eq!(torino_scale(0.05, 2e5), 7); // Very threatening global (5%)
        assert_eq!(torino_scale(0.995, 10.0), 8); // Certain localized (Tunguska)
        assert_eq!(torino_scale(0.995, 1_000.0), 9); // Certain regional (Apophis)
        assert_eq!(torino_scale(0.995, 1e6), 10); // Certain global catastrophe

        // Monotonicity check across a dense (IP, E) grid.
        let ips = [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 0.005, 0.02, 0.2, 0.995, 1.0];
        let energies = [0.1, 1.0, 10.0, 99.0, 100.0, 1e3, 1e5, 1e7];
        for &en in &energies {
            for w in ips.windows(2) {
                assert!(
                    torino_scale(w[0], en) <= torino_scale(w[1], en),
                    "Torino not monotonic in IP at E={en}"
                );
            }
        }
        for &p in &ips {
            for w in energies.windows(2) {
                assert!(
                    torino_scale(p, w[0]) <= torino_scale(p, w[1]),
                    "Torino not monotonic in E at IP={p}"
                );
            }
        }
    }

    #[test]
    fn test_synthetic_earth_impactor_linear_lov_and_ensemble_ip() {
        let ephem = AnalyticalEphemeris::new();
        let force_cfg = ForceConfig {
            perturbers: vec![
                Body::Earth,
                Body::Moon,
                Body::Jupiter,
                Body::Venus,
                Body::Mars,
            ],
            relativity: false,
            ..ForceConfig::default()
        };
        let force = NBodyForceModel::new(&ephem, force_cfg.clone(), Frame::Ecliptic);
        let prop = GaussRadau15::new(&force).with_epsilon(1e-8);

        // Construct a realistic imminent Earth impactor 5 days before close approach
        // (nominal r_ca = 10,000 km, v_inf = 12 km/s, Earth capture radius b_eff ~ 8,710 km).
        let epoch_ca = Epoch::from_calendar(2028, 6, 15.0, TimeScale::Tt).expect("valid date");
        let epoch0 = epoch_ca.add_days(-5.0);
        let to_epoch = epoch_ca.add_days(2.0);

        let earth_ca = ephem
            .body_state_heliocentric(Body::Earth, epoch_ca, Frame::Ecliptic)
            .expect("earth at ca");
        let mu_earth = body_gm_km3_s2(Body::Earth);
        let r_ca_km = 10_000.0;
        let v_inf_km_s = 12.0;
        let v_ca_km_s = (v_inf_km_s * v_inf_km_s + 2.0 * mu_earth / r_ca_km).sqrt();

        let vp_hat = earth_ca.vel().normalized().expect("vp unit");
        let p_hat = Vec3::Z;
        let q_hat = vp_hat.cross(p_hat).normalized().expect("q unit");

        let state_ca = CartesianElements::new(
            earth_ca.pos() + p_hat * (r_ca_km / AU_KM),
            earth_ca.vel() + q_hat * (v_ca_km_s / AU_DAY_TO_KM_S),
            Frame::Ecliptic,
        );

        let state0 = prop
            .propagate_state(&state_ca, epoch_ca, epoch0)
            .expect("backward propagation to epoch0");

        // Define a realistic pre-encounter 6x6 covariance directly at epoch0 (far outside
        // Earth's gravity well, ~0.035 AU away): dominant 15,000 km 1-sigma along Z (crossing
        // Earth's capture disk), 1,500 km transverse, and small velocity uncertainty.
        let mut cov0 = Mat6::ZERO;
        let sig_lov_au = 15_000.0 / AU_KM;
        let sig_trans_au = 1_500.0 / AU_KM;
        let sig_v_au_day = 1e-4 / AU_DAY_TO_KM_S;
        cov0.0[0][0] = sig_trans_au * sig_trans_au;
        cov0.0[1][1] = sig_trans_au * sig_trans_au;
        cov0.0[2][2] = sig_lov_au * sig_lov_au;
        cov0.0[3][3] = sig_v_au_day * sig_v_au_day;
        cov0.0[4][4] = sig_v_au_day * sig_v_au_day;
        cov0.0[5][5] = sig_v_au_day * sig_v_au_day;

        // 1. Linear B-plane encounter detection & STM covariance mapping.
        let bplane_cfg = BPlaneConfig {
            threshold_au: 0.05,
            force_config: force_cfg.clone(),
            ias15_epsilon: 1e-8,
            ca_epoch_tol_days: 1e-9,
        };
        let encounters = find_bplane_encounters(
            &state0,
            epoch0,
            Some(cov0),
            to_epoch,
            Body::Earth,
            &bplane_cfg,
            &ephem,
        )
        .expect("find_bplane_encounters");
        assert_eq!(encounters.len(), 1, "expected exactly 1 Earth encounter");
        let enc = encounters[0];
        assert!(
            (enc.epoch_ca.sub_days(epoch_ca)).abs() < 1e-6,
            "refined epoch_ca error = {:.3e} days",
            (enc.epoch_ca.sub_days(epoch_ca)).abs()
        );
        assert!(
            (enc.r_ca_km - r_ca_km).abs() < 5.0,
            "r_ca recovery: {} vs {}",
            enc.r_ca_km,
            r_ca_km
        );
        let lin_ip = enc.linear_impact_probability;
        assert!(
            lin_ip > 0.10 && lin_ip < 0.70,
            "expected substantial linear IP, got {lin_ip:.4}"
        );

        // 2. LOV impact probability assessment.
        let ip_cfg = ImpactProbabilityConfig {
            n_sigma: 31,
            sigma_max: 4.0,
            threshold_au: 0.05,
            force_config: force_cfg.clone(),
            ias15_epsilon: 1e-8,
            albedo: 0.15,
            density_kg_m3: 2_600.0,
            ca_epoch_tol_days: 1e-9,
        };
        let lov_res = compute_lov_impact_probability(
            &state0,
            &cov0,
            epoch0,
            to_epoch,
            Body::Earth,
            21.0,
            &ip_cfg,
            &ephem,
        )
        .expect("LOV impact probability");
        assert!(
            !lov_res.virtual_impactors.is_empty(),
            "LOV must identify a Virtual Impactor"
        );
        assert!(lov_res.n_impacts > 0);
        assert!(
            (lov_res.impact_probability - lin_ip).abs() < 0.05,
            "LOV IP ({:.4}) should match linear IP ({:.4}) on a near-linear encounter",
            lov_res.impact_probability,
            lin_ip
        );
        assert!(lov_res.palermo_scale.is_finite());
        assert!(lov_res.torino_scale >= 3);

        // 3. Monte Carlo OrbitEnsemble impact probability recovery (120 Cholesky clones).
        let chol = cov0.cholesky().expect("SPD cov0 Cholesky");
        let mut rng = ChaCha8Rng::seed_from_u64(2028);
        let n_clones = 120usize;
        let mut samples = Vec::with_capacity(n_clones);
        for i in 0..n_clones {
            let z = Vec6([
                sample_standard_normal(&mut rng),
                sample_standard_normal(&mut rng),
                sample_standard_normal(&mut rng),
                sample_standard_normal(&mut rng),
                sample_standard_normal(&mut rng),
                sample_standard_normal(&mut rng),
            ]);
            let dx = chol.mul_vec(z);
            let clone_state = displace_state(&state0, dx);
            let mut orbit = Orbit::new(
                format!("clone_{i}"),
                epoch0,
                OrbitalElements::Cartesian(clone_state),
            );
            orbit.abs_mag_h = 21.0;
            samples.push(SampleOrbit {
                orbit,
                chi2: 0.0,
                weight: 1.0,
                rho1_au: 0.1,
                rho2_au: 0.1,
            });
        }
        let ensemble = OrbitEnsemble {
            designation: "SYNTH-IMP".into(),
            epoch: epoch0,
            samples,
            best_chi2: 0.0,
            n_trials: n_clones,
            acceptance_rate: 1.0,
        };
        let ens_res = compute_ensemble_impact_probability_with_config(
            &ensemble,
            to_epoch,
            Body::Earth,
            21.0,
            &ip_cfg,
            &ephem,
        )
        .expect("ensemble impact probability");
        let lo = ens_res.ci95_lower.expect("ci95_lower");
        let hi = ens_res.ci95_upper.expect("ci95_upper");
        assert!(
            lin_ip >= lo - 0.02 && lin_ip <= hi + 0.02,
            "Linear IP {lin_ip:.4} outside ensemble 95% Wilson CI [{lo:.4}, {hi:.4}] (ens IP = {:.4}, {}/{} hits)",
            ens_res.impact_probability,
            ens_res.n_impacts,
            ens_res.n_samples
        );
    }

    #[test]
    fn test_apophis_2029_like_flyby_bplane_and_valsecchi() {
        let ephem = AnalyticalEphemeris::new();
        let force_cfg = ForceConfig {
            perturbers: vec![
                Body::Earth,
                Body::Moon,
                Body::Venus,
                Body::Mars,
                Body::Jupiter,
            ],
            relativity: true,
            ..ForceConfig::default()
        };
        let force = NBodyForceModel::new(&ephem, force_cfg.clone(), Frame::Ecliptic);
        let prop = GaussRadau15::new(&force).with_epsilon(1e-8);

        // Apophis 2029-04-13.91 Earth flyby: perigee ~38,000 km, v_inf ~5.84 km/s, passing behind
        // Earth (zeta > 0) so Earth gravity pumps its orbit from Aten (a < 1 AU) to Apollo (a > 1 AU).
        let epoch_ca =
            Epoch::from_calendar(2029, 4, 13.91, TimeScale::Tt).expect("2029-04-13 date");
        let epoch0 = epoch_ca.add_days(-40.0);
        let to_epoch = epoch_ca.add_days(40.0);

        let earth_ca = ephem
            .body_state_heliocentric(Body::Earth, epoch_ca, Frame::Ecliptic)
            .expect("earth at 2029-04-13");
        let vp_hat = earth_ca.vel().normalized().expect("vp_hat");
        let rad_hat = earth_ca.pos().normalized().expect("rad_hat");

        let r_ca_km = 38_000.0;
        let v_inf_km_s = 5.84;
        let mu_earth = body_gm_km3_s2(Body::Earth);
        let v_ca_km_s = (v_inf_km_s * v_inf_km_s + 2.0 * mu_earth / r_ca_km).sqrt();

        // Pre-encounter incoming velocity slightly slower than Earth (Aten-like) and slightly inclined.
        // Place perigee behind Earth (-vp_hat direction, perpendicular to v_ca) so zeta > 0!
        let v_dir = (rad_hat * 0.90 + (-vp_hat) * 0.40 + Vec3::Z * 0.17)
            .normalized()
            .expect("v_dir");
        // Project -vp_hat perpendicular to v_dir so r_ca . v_ca = 0 and r_ca points behind Earth.
        let r_dir = ((-vp_hat) - v_dir * (-vp_hat).dot(v_dir))
            .normalized()
            .expect("r_dir");

        let state_ca = CartesianElements::new(
            earth_ca.pos() + r_dir * (r_ca_km / AU_KM),
            earth_ca.vel() + v_dir * (v_ca_km_s / AU_DAY_TO_KM_S),
            Frame::Ecliptic,
        );

        let state_pre = prop
            .propagate_state(&state_ca, epoch_ca, epoch0)
            .expect("backward to pre-flyby");
        let state_post = prop
            .propagate_state(&state_ca, epoch_ca, to_epoch)
            .expect("forward to post-flyby");

        // Verify Aten -> Apollo semimajor axis jump across the 2029 flyby!
        let a_pre = 1.0 / (2.0 / state_pre.pos.norm() - state_pre.vel.norm_sq() / GM_SUN);
        let a_post = 1.0 / (2.0 / state_post.pos.norm() - state_post.vel.norm_sq() / GM_SUN);
        assert!(
            a_post > a_pre + 0.05,
            "passing behind Earth (zeta > 0) must increase semimajor axis: a_pre={a_pre:.4}, a_post={a_post:.4}"
        );

        // Forward B-plane scan from pre-flyby epoch.
        let bplane_cfg = BPlaneConfig {
            threshold_au: 0.05,
            force_config: force_cfg,
            ias15_epsilon: 1e-8,
            ca_epoch_tol_days: 1e-9,
        };
        let encounters = find_bplane_encounters(
            &state_pre,
            epoch0,
            None,
            to_epoch,
            Body::Earth,
            &bplane_cfg,
            &ephem,
        )
        .expect("Apophis-like flyby detection");
        assert_eq!(encounters.len(), 1);
        let enc = encounters[0];

        assert!((enc.r_ca_km - r_ca_km).abs() < 2.0);
        assert!((enc.v_inf_km_s - v_inf_km_s).abs() < 0.05);
        assert!(
            enc.b_km > enc.r_ca_km + 2_000.0,
            "gravitational focusing must give b ({:.1} km) > r_ca ({:.1} km)",
            enc.b_km,
            enc.r_ca_km
        );
        assert!(
            enc.capture_radius_km > 13_000.0 && enc.capture_radius_km < 15_000.0,
            "Earth capture radius at 5.84 km/s should be ~13,760 km, got {:.1} km",
            enc.capture_radius_km
        );
        assert!(
            enc.zeta_km > 0.0,
            "passing behind Earth must yield positive zeta_km, got {:.1}",
            enc.zeta_km
        );

        // Compute Valsecchi resonant return circles for key Apophis resonances (7:6, 6:5, 1:1).
        let circles = valsecchi_circles(&enc, earth_ca.vel(), &[(7, 6), (6, 5), (1, 1)])
            .expect("valsecchi circles");
        assert_eq!(
            circles.len(),
            3,
            "expected all 3 resonant circles to be reachable"
        );
        for c in &circles {
            assert!(c.r_km > 0.0 && c.d_km.is_finite() && c.min_distance_km.is_finite());
        }
    }
}
