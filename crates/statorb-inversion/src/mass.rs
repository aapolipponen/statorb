//! Adaptive MCMC asteroid mass estimation (Siltala & Granvik 2017, 2020).
//!
//! Jointly samples the parameter vector
//! `theta = [x_1, ..., x_K, M_1, ..., M_P]` consisting of `K` perturbed test-asteroid
//! 6D Cartesian states and `P` perturbing asteroid masses (in `M_sun` or `1e-11 M_sun`),
//! with support for all five adaptation flavors:
//!
//! - [`AdaptationFlavor::None`] — Fixed proposal covariance.
//! - [`AdaptationFlavor::Am`] — Haario et al. (2001) Adaptive Metropolis.
//! - [`AdaptationFlavor::Ram`] — Vihola (2012) Robust Adaptive Metropolis targeting
//!   `alpha* = 0.234` via exact `O(d^2)` rank-1 Cholesky updates/downdates.
//! - [`AdaptationFlavor::Aswam`] — Adaptive Scaling Within Adaptive Metropolis
//!   (empirical `1/t` covariance + Robbins-Monro global adaptive scaling).
//! - [`AdaptationFlavor::Gaswam`] — Global Adaptive Scaling Within Adaptive Metropolis
//!   (Andrieu & Thoms 2008 Alg. 4 / Siltala & Granvik 2020 stochastic-approximation
//!   covariance + global adaptive scaling; recommended default).
//!
//! Supports `lock_masses`, burn-in, thinning, positive mass priors, optional Gaussian
//! mass priors, multi-chain parallel execution via `rayon`, Effective Sample Size (ESS),
//! Gelman-Rubin `R_hat`, and posterior credible intervals `[2.5%, 16%, 50%, 84%, 97.5%]`.

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::{
    constants::{wrap_pi, GM_SUN, INV_C_DAY_AU, TWO_PI},
    CartesianElements, Epoch, Frame, MatN, Result, StatOrbError, Vec3,
};
use statorb_ephem::ObserverState;
use statorb_io::ObservationSet;

// ---------------------------------------------------------------------------
// Units, Priors, Flavors & Configuration
// ---------------------------------------------------------------------------

/// Mass parameterization unit for perturbing asteroids in `theta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MassUnit {
    /// Mass expressed directly in solar masses (`M_sun`).
    SolarMasses,
    /// Mass expressed in units of `10^-11 M_sun` (convenient scale ~0.1–50 for large main-belt asteroids).
    SolarMasses1e11,
}

impl MassUnit {
    /// Convert a mass value in this unit to gravitational parameter `GM` in `AU^3 / day^2`.
    #[inline]
    pub fn to_gm_au3_day2(self, mass: f64) -> f64 {
        match self {
            Self::SolarMasses => mass * GM_SUN,
            Self::SolarMasses1e11 => mass * 1e-11 * GM_SUN,
        }
    }

    /// Convert a mass value in this unit to solar masses (`M_sun`).
    #[inline]
    pub fn to_solar_masses(self, mass: f64) -> f64 {
        match self {
            Self::SolarMasses => mass,
            Self::SolarMasses1e11 => mass * 1e-11,
        }
    }
}

/// Optional Gaussian prior `N(mean, sigma^2)` on a perturbing asteroid mass.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GaussianPrior {
    pub mean: f64,
    pub sigma: f64,
}

/// Adaptive MCMC proposal covariance adaptation algorithm (Siltala & Granvik 2020).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AdaptationFlavor {
    /// Standard random-walk Metropolis-Hastings with fixed proposal covariance.
    None,
    /// Haario et al. (2001) Adaptive Metropolis using empirical covariance scaled by `2.38^2 / d`.
    Am,
    /// Vihola (2012) Robust Adaptive Metropolis with rank-1 Cholesky update targeting `alpha* = 0.234`.
    Ram,
    /// Adaptive Scaling Within Adaptive Metropolis (empirical covariance + Robbins-Monro scale).
    Aswam,
    /// Global Adaptive Scaling Within Adaptive Metropolis (Andrieu & Thoms 2008 Alg. 4 /
    /// Siltala & Granvik 2020; OpenOrb recommended default).
    #[default]
    Gaswam,
}

/// Configuration for [`run_mass_mcmc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MassMcmcConfig {
    pub flavor: AdaptationFlavor,
    /// Number of independent chains executed in parallel via `rayon`.
    pub n_chains: usize,
    /// Total MCMC iterations per chain (including `burn_in`).
    pub n_steps: usize,
    /// Initial steps discarded from each chain before collecting posterior samples.
    pub burn_in: usize,
    /// Keep every `thin`-th post-burn-in sample.
    pub thin: usize,
    /// Step index at which covariance adaptation begins (for AM / ASWAM / GASWAM).
    pub adapt_start: usize,
    /// Optional step index after which adaptation freezes (None = diminishing adaptation forever).
    pub adapt_end: Option<usize>,
    /// Target Metropolis-Hastings acceptance rate (default `0.234` for RAM / ASWAM / GASWAM).
    pub target_acceptance: f64,
    /// Diminishing adaptation exponent `gamma` in `(0.5, 1.0]` (default `2/3`).
    pub gamma: f64,
    /// Relative diagonal jitter `eps` protecting positive definiteness during covariance updates.
    pub cov_regularization: f64,
    /// If true, perturbing asteroid masses are held fixed and only test-asteroid orbits are sampled.
    pub lock_masses: bool,
    /// Optional `[min, max]` prior bounds per perturber mass (default `(0.0, +inf)` positive prior).
    pub mass_bounds: Option<Vec<(f64, f64)>>,
    /// Optional Gaussian priors per perturber mass (combined with positive bounds).
    pub mass_priors: Option<Vec<Option<GaussianPrior>>>,
    /// Scale multiplier for perturbing initial states of chains `1..n_chains` from `initial_cov`.
    pub initial_jitter_scale: f64,
    pub mass_unit: MassUnit,
    pub seed: Option<u64>,
}

impl Default for MassMcmcConfig {
    fn default() -> Self {
        Self {
            flavor: AdaptationFlavor::Gaswam,
            n_chains: 4,
            n_steps: 6_000,
            burn_in: 1_500,
            thin: 1,
            adapt_start: 100,
            adapt_end: None,
            target_acceptance: 0.234,
            gamma: 2.0 / 3.0,
            cov_regularization: 1e-10,
            lock_masses: false,
            mass_bounds: None,
            mass_priors: None,
            initial_jitter_scale: 0.25,
            mass_unit: MassUnit::SolarMasses,
            seed: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Generic Likelihood Trait & Concrete Close-Encounter N-body Likelihood
// ---------------------------------------------------------------------------

/// Log-likelihood interface for joint orbit + asteroid mass estimation.
///
/// Parameter vector layout:
/// `theta[0..6*K]` = Cartesian states `[x, y, z, vx, vy, vz]` of `K` perturbed test asteroids,
/// `theta[6*K..6*K+P]` = masses `[M_1, ..., M_P]` of `P` perturbing asteroids.
pub trait MassLikelihood: Send + Sync {
    /// Number of perturbed test asteroids `K`.
    fn n_test_asteroids(&self) -> usize;

    /// Number of perturbing asteroids `P`.
    fn n_perturbers(&self) -> usize;

    /// Total parameter dimension `6*K + P`.
    fn dim(&self) -> usize {
        6 * self.n_test_asteroids() + self.n_perturbers()
    }

    /// Evaluate `log p(data | theta)` (typically `-0.5 * chi2`).
    /// Return `f64::NEG_INFINITY` for unphysical states.
    fn log_likelihood(&self, theta: &[f64]) -> Result<f64>;
}

/// Perturbing asteroid specification for [`CloseEncounterLikelihood`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturberSpec {
    pub name: String,
    /// Initial heliocentric Cartesian state of the perturber at `epoch`.
    pub state: CartesianElements,
}

/// Test-asteroid dataset for [`CloseEncounterLikelihood`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestAsteroidDataset {
    pub observations: ObservationSet,
    pub observers: Vec<ObserverState>,
}

/// Concrete N-body close-encounter likelihood for asteroid mass estimation.
///
/// Integrates `K` massless test asteroids together with `P` massive perturbing asteroids
/// in the heliocentric Sun + perturbers potential using 4th-order Runge-Kutta, predicts
/// topocentric RA/Dec (with light-time correction) at each observation epoch, and computes
/// `log L(theta) = -0.5 * sum_k chi2_k`.
#[derive(Debug, Clone)]
pub struct CloseEncounterLikelihood {
    pub epoch: Epoch,
    pub frame: Frame,
    pub mass_unit: MassUnit,
    pub perturbers: Vec<PerturberSpec>,
    pub datasets: Vec<TestAsteroidDataset>,
    /// Maximum integration step size in days (default `1.0` day, refined near close encounters).
    pub max_step_days: f64,
    /// Softening radius in AU preventing numerical singularities during ultra-close passes.
    pub softening_au: f64,
}

impl CloseEncounterLikelihood {
    pub fn new(
        epoch: Epoch,
        frame: Frame,
        mass_unit: MassUnit,
        perturbers: Vec<PerturberSpec>,
        datasets: Vec<TestAsteroidDataset>,
    ) -> Result<Self> {
        if datasets.is_empty() {
            return Err(StatOrbError::InsufficientData(
                "CloseEncounterLikelihood requires at least one test asteroid".into(),
            ));
        }
        if perturbers.is_empty() {
            return Err(StatOrbError::InsufficientData(
                "CloseEncounterLikelihood requires at least one perturbing asteroid".into(),
            ));
        }
        for ds in &datasets {
            if ds.observations.observations.len() != ds.observers.len() {
                return Err(StatOrbError::InvalidArgument(
                    "observation and observer state counts must match".into(),
                ));
            }
        }
        Ok(Self {
            epoch,
            frame,
            mass_unit,
            perturbers,
            datasets,
            max_step_days: 1.0,
            softening_au: 1e-6,
        })
    }

    /// Compute heliocentric acceleration on a test particle due to Sun + massive perturbers
    /// (including indirect solar-reflex term `-GM_p * r_p / |r_p|^3`).
    fn test_particle_accel(&self, r_test: Vec3, pert_pos: &[Vec3], pert_gm: &[f64]) -> Vec3 {
        let r2 = r_test.norm_sq();
        let inv_r3 = 1.0 / (r2 * r2.sqrt()).max(1e-30);
        let mut acc = r_test * (-GM_SUN * inv_r3);

        let eps2 = self.softening_au * self.softening_au;
        for (rp, &gm) in pert_pos.iter().zip(pert_gm.iter()) {
            if gm == 0.0 {
                continue;
            }
            let dr = *rp - r_test;
            let d2 = dr.norm_sq() + eps2;
            let inv_d3 = 1.0 / (d2 * d2.sqrt());
            let rp2 = rp.norm_sq();
            let inv_rp3 = 1.0 / (rp2 * rp2.sqrt()).max(1e-30);
            // Direct + indirect heliocentric perturbation.
            acc += dr * (gm * inv_d3) - (*rp) * (gm * inv_rp3);
        }
        acc
    }

    /// Compute heliocentric acceleration on perturber `idx` due to Sun + other perturbers.
    fn perturber_accel(&self, idx: usize, pert_pos: &[Vec3], pert_gm: &[f64]) -> Vec3 {
        let r = pert_pos[idx];
        let r2 = r.norm_sq();
        let inv_r3 = 1.0 / (r2 * r2.sqrt()).max(1e-30);
        let mut acc = r * (-(GM_SUN + pert_gm[idx]) * inv_r3);

        let eps2 = self.softening_au * self.softening_au;
        for j in 0..pert_pos.len() {
            if j == idx || pert_gm[j] == 0.0 {
                continue;
            }
            let dr = pert_pos[j] - r;
            let d2 = dr.norm_sq() + eps2;
            let inv_d3 = 1.0 / (d2 * d2.sqrt());
            let rj2 = pert_pos[j].norm_sq();
            let inv_rj3 = 1.0 / (rj2 * rj2.sqrt()).max(1e-30);
            acc += dr * (pert_gm[j] * inv_d3) - pert_pos[j] * (pert_gm[j] * inv_rj3);
        }
        acc
    }

    /// Single RK4 step advancing test particle + all perturbers by `h` days.
    fn rk4_step(
        &self,
        r_t: Vec3,
        v_t: Vec3,
        p_r: &[Vec3],
        p_v: &[Vec3],
        pert_gm: &[f64],
        h: f64,
    ) -> (Vec3, Vec3, Vec<Vec3>, Vec<Vec3>) {
        let np = p_r.len();

        // Stage 1
        let k1_rt = v_t;
        let k1_vt = self.test_particle_accel(r_t, p_r, pert_gm);
        let k1_pr: Vec<Vec3> = p_v.to_vec();
        let k1_pv: Vec<Vec3> = (0..np)
            .map(|i| self.perturber_accel(i, p_r, pert_gm))
            .collect();

        // Stage 2
        let r_t2 = r_t + k1_rt * (0.5 * h);
        let v_t2 = v_t + k1_vt * (0.5 * h);
        let p_r2: Vec<Vec3> = (0..np).map(|i| p_r[i] + k1_pr[i] * (0.5 * h)).collect();
        let p_v2: Vec<Vec3> = (0..np).map(|i| p_v[i] + k1_pv[i] * (0.5 * h)).collect();
        let k2_rt = v_t2;
        let k2_vt = self.test_particle_accel(r_t2, &p_r2, pert_gm);
        let k2_pr = p_v2.clone();
        let k2_pv: Vec<Vec3> = (0..np)
            .map(|i| self.perturber_accel(i, &p_r2, pert_gm))
            .collect();

        // Stage 3
        let r_t3 = r_t + k2_rt * (0.5 * h);
        let v_t3 = v_t + k2_vt * (0.5 * h);
        let p_r3: Vec<Vec3> = (0..np).map(|i| p_r[i] + k2_pr[i] * (0.5 * h)).collect();
        let p_v3: Vec<Vec3> = (0..np).map(|i| p_v[i] + k2_pv[i] * (0.5 * h)).collect();
        let k3_rt = v_t3;
        let k3_vt = self.test_particle_accel(r_t3, &p_r3, pert_gm);
        let k3_pr = p_v3.clone();
        let k3_pv: Vec<Vec3> = (0..np)
            .map(|i| self.perturber_accel(i, &p_r3, pert_gm))
            .collect();

        // Stage 4
        let r_t4 = r_t + k3_rt * h;
        let v_t4 = v_t + k3_vt * h;
        let p_r4: Vec<Vec3> = (0..np).map(|i| p_r[i] + k3_pr[i] * h).collect();
        let p_v4: Vec<Vec3> = (0..np).map(|i| p_v[i] + k3_pv[i] * h).collect();
        let k4_rt = v_t4;
        let k4_vt = self.test_particle_accel(r_t4, &p_r4, pert_gm);
        let k4_pr = p_v4;
        let k4_pv: Vec<Vec3> = (0..np)
            .map(|i| self.perturber_accel(i, &p_r4, pert_gm))
            .collect();

        let sixth = h / 6.0;
        let r_next = r_t + (k1_rt + k2_rt * 2.0 + k3_rt * 2.0 + k4_rt) * sixth;
        let v_next = v_t + (k1_vt + k2_vt * 2.0 + k3_vt * 2.0 + k4_vt) * sixth;
        let pr_next: Vec<Vec3> = (0..np)
            .map(|i| p_r[i] + (k1_pr[i] + k2_pr[i] * 2.0 + k3_pr[i] * 2.0 + k4_pr[i]) * sixth)
            .collect();
        let pv_next: Vec<Vec3> = (0..np)
            .map(|i| p_v[i] + (k1_pv[i] + k2_pv[i] * 2.0 + k3_pv[i] * 2.0 + k4_pv[i]) * sixth)
            .collect();

        (r_next, v_next, pr_next, pv_next)
    }

    /// Integrate from `t_cur` to `t_target` with encounter-aware step refinement.
    #[allow(clippy::too_many_arguments)]
    fn integrate_to(
        &self,
        mut t_cur: f64,
        t_target: f64,
        mut r_t: Vec3,
        mut v_t: Vec3,
        mut p_r: Vec<Vec3>,
        mut p_v: Vec<Vec3>,
        pert_gm: &[f64],
    ) -> (Vec3, Vec3, Vec<Vec3>, Vec<Vec3>) {
        let mut remaining = t_target - t_cur;
        while remaining.abs() > 1e-12 {
            let dir = remaining.signum();
            // Refine step size near any close encounter with a perturber.
            let min_d = p_r
                .iter()
                .map(|rp| (*rp - r_t).norm())
                .fold(f64::INFINITY, f64::min);
            let encounter_step = (min_d * 2.5).clamp(0.01, self.max_step_days);
            let h = dir * remaining.abs().min(encounter_step);
            let (rn, vn, prn, pvn) = self.rk4_step(r_t, v_t, &p_r, &p_v, pert_gm, h);
            r_t = rn;
            v_t = vn;
            p_r = prn;
            p_v = pvn;
            t_cur += h;
            remaining = t_target - t_cur;
        }
        (r_t, v_t, p_r, p_v)
    }

    /// Predict topocentric `(ra_rad, dec_rad)` for a single test asteroid at all observer epochs
    /// given initial state `(r0, v0)` at `self.epoch` and perturber masses `masses`.
    pub fn predict_dataset_radec(
        &self,
        r0: Vec3,
        v0: Vec3,
        masses: &[f64],
        observers: &[ObserverState],
    ) -> Vec<(f64, f64)> {
        let pert_gm: Vec<f64> = masses
            .iter()
            .map(|&m| self.mass_unit.to_gm_au3_day2(m))
            .collect();
        let init_pr: Vec<Vec3> = self
            .perturbers
            .iter()
            .map(|p| p.state.in_frame(self.frame).pos)
            .collect();
        let init_pv: Vec<Vec3> = self
            .perturbers
            .iter()
            .map(|p| p.state.in_frame(self.frame).vel)
            .collect();

        // Sort observation indices by epoch so we integrate sequentially forward/backward from t0.
        let mut order: Vec<usize> = (0..observers.len()).collect();
        order.sort_by(|&a, &b| {
            observers[a]
                .epoch
                .mjd_tt()
                .partial_cmp(&observers[b].epoch.mjd_tt())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut preds = vec![(0.0, 0.0); observers.len()];

        // Split into backward (dt < 0) and forward (dt >= 0) relative to self.epoch.
        let (backward, forward): (Vec<usize>, Vec<usize>) = order
            .into_iter()
            .partition(|&idx| observers[idx].epoch.sub_days(self.epoch) < 0.0);

        let mut process_branch = |indices: Vec<usize>| {
            let mut t_cur = 0.0;
            let mut r_t = r0;
            let mut v_t = v0;
            let mut p_r = init_pr.clone();
            let mut p_v = init_pv.clone();

            for idx in indices {
                let obs = &observers[idx];
                let dt_obs = obs.epoch.sub_days(self.epoch);
                let (rn, vn, prn, pvn) =
                    self.integrate_to(t_cur, dt_obs, r_t, v_t, p_r, p_v, &pert_gm);
                t_cur = dt_obs;
                r_t = rn;
                v_t = vn;
                p_r = prn;
                p_v = pvn;

                let obs_eq = Frame::rotate_vec3(obs.pos_helio, obs.frame, Frame::Equatorial);
                let r_eq = Frame::rotate_vec3(r_t, self.frame, Frame::Equatorial);
                let v_eq = Frame::rotate_vec3(v_t, self.frame, Frame::Equatorial);
                let a_eq = Frame::rotate_vec3(
                    self.test_particle_accel(r_t, &p_r, &pert_gm),
                    self.frame,
                    Frame::Equatorial,
                );
                // Light-time correction via 2nd-order Taylor expansion around t_obs (exact to <1 mas).
                let mut lt = (r_eq - obs_eq).norm() * INV_C_DAY_AU;
                let mut rho_vec = r_eq - v_eq * lt + a_eq * (0.5 * lt * lt) - obs_eq;
                lt = rho_vec.norm() * INV_C_DAY_AU;
                rho_vec = r_eq - v_eq * lt + a_eq * (0.5 * lt * lt) - obs_eq;

                let rho = rho_vec.norm().max(1e-12);
                let ra = rho_vec.y().atan2(rho_vec.x()).rem_euclid(TWO_PI);
                let dec = (rho_vec.z() / rho).clamp(-1.0, 1.0).asin();
                preds[idx] = (ra, dec);
            }
        };

        // Integrate backward in reverse chronological order (closest to t0 first).
        let mut back_rev = backward;
        back_rev.reverse();
        process_branch(back_rev);
        process_branch(forward);

        preds
    }
}

impl MassLikelihood for CloseEncounterLikelihood {
    fn n_test_asteroids(&self) -> usize {
        self.datasets.len()
    }

    fn n_perturbers(&self) -> usize {
        self.perturbers.len()
    }

    fn log_likelihood(&self, theta: &[f64]) -> Result<f64> {
        let k_count = self.n_test_asteroids();
        let p_count = self.n_perturbers();
        if theta.len() != 6 * k_count + p_count {
            return Err(StatOrbError::InvalidArgument(format!(
                "theta length ({}) != expected ({})",
                theta.len(),
                6 * k_count + p_count
            )));
        }

        let masses = &theta[6 * k_count..];
        let mut total_chi2 = 0.0;

        for (k, ds) in self.datasets.iter().enumerate() {
            let base = 6 * k;
            let r0 = Vec3::new(theta[base], theta[base + 1], theta[base + 2]);
            let v0 = Vec3::new(theta[base + 3], theta[base + 4], theta[base + 5]);
            if r0.norm_sq() < 1e-10 || !r0.norm_sq().is_finite() || !v0.norm_sq().is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            let preds = self.predict_dataset_radec(r0, v0, masses, &ds.observers);
            for (obs, &(ra_p, dec_p)) in ds.observations.observations.iter().zip(preds.iter()) {
                if !obs.active {
                    continue;
                }
                let d_ra = wrap_pi(obs.ra_rad - ra_p) * obs.dec_rad.cos();
                let d_dec = obs.dec_rad - dec_p;
                let u = d_ra / obs.sigma_ra_rad;
                let v = d_dec / obs.sigma_dec_rad;
                let c = obs.corr_ra_dec.clamp(-0.999_999, 0.999_999);
                total_chi2 += (u * u - 2.0 * c * u * v + v * v) / (1.0 - c * c);
            }
        }

        if !total_chi2.is_finite() {
            Ok(f64::NEG_INFINITY)
        } else {
            Ok(-0.5 * total_chi2)
        }
    }
}

// ---------------------------------------------------------------------------
// Linear algebra helpers: rank-1 Cholesky update/downdate & MatN operations
// ---------------------------------------------------------------------------

/// Perform an exact `O(d^2)` rank-1 Cholesky update (`sign = +1.0`) or downdate (`sign = -1.0`):
/// computes lower-triangular `L'` such that `L' * L'^T = L * L^T + sign * v * v^T`.
/// Returns `false` if a downdate would break positive definiteness (leaving `l` unchanged).
pub fn cholesky_rank1_update(l: &mut MatN, v: &[f64], sign: f64) -> bool {
    let n = l.n;
    if v.len() != n {
        return false;
    }
    let mut l_new = l.clone();
    let mut x = v.to_vec();

    for k in 0..n {
        let lkk = l_new.get(k, k);
        if lkk <= 1e-30 || !lkk.is_finite() {
            return false;
        }
        let r_sq = lkk * lkk + sign * x[k] * x[k];
        if r_sq <= 1e-30 || !r_sq.is_finite() {
            return false;
        }
        let r = r_sq.sqrt();
        let c = r / lkk;
        let s = x[k] / lkk;
        l_new.set(k, k, r);
        for (i, xi) in x.iter_mut().enumerate().take(n).skip(k + 1) {
            let lik = (l_new.get(i, k) + sign * s * *xi) / c;
            *xi = c * *xi - s * lik;
            l_new.set(i, k, lik);
        }
    }
    *l = l_new;
    true
}

fn mat_mul_vec_lower(l: &MatN, u: &[f64]) -> Vec<f64> {
    let n = l.n;
    let mut out = vec![0.0; n];
    for (i, out_i) in out.iter_mut().enumerate().take(n) {
        let mut s = 0.0;
        for (j, &uj) in u.iter().enumerate().take(i + 1) {
            s += l.get(i, j) * uj;
        }
        *out_i = s;
    }
    out
}

fn symmetrize_matn(m: &MatN) -> MatN {
    let n = m.n;
    let mut out = MatN::zeros(n);
    for i in 0..n {
        for j in 0..=i {
            let val = 0.5 * (m.get(i, j) + m.get(j, i));
            out.set(i, j, val);
            out.set(j, i, val);
        }
    }
    out
}

fn submatrix_leading(m: &MatN, d: usize) -> MatN {
    let mut out = MatN::zeros(d);
    for i in 0..d {
        for j in 0..d {
            out.set(i, j, m.get(i, j));
        }
    }
    out
}

fn chol_with_regularization(cov: &MatN, reg_diag: &[f64], scale: f64) -> Result<MatN> {
    let n = cov.n;
    let mut m = MatN::zeros(n);
    for (i, &reg_i) in reg_diag.iter().enumerate().take(n) {
        for j in 0..=i {
            let mut val = 0.5 * (cov.get(i, j) + cov.get(j, i)) * scale;
            if i == j {
                val += reg_i * scale;
            }
            m.set(i, j, val);
            m.set(j, i, val);
        }
    }
    if let Ok(l) = m.cholesky() {
        return Ok(l);
    }
    // Progressive diagonal jitter fallback if nearly singular.
    for p in 1..=6 {
        let mult = 10.0_f64.powi(p);
        for (i, &reg_i) in reg_diag.iter().enumerate().take(n) {
            let cur = m.get(i, i);
            m.set(i, i, cur + reg_i * scale * mult);
        }
        if let Ok(l) = m.cholesky() {
            return Ok(l);
        }
    }
    m.cholesky()
}

#[inline]
fn sample_standard_normal<R: Rng>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (TWO_PI * u2).cos()
}

// ---------------------------------------------------------------------------
// Diagnostics: Quantiles, ESS, Gelman-Rubin R_hat
// ---------------------------------------------------------------------------

/// Marginal posterior summary & convergence diagnostics for a single parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterSummary {
    pub index: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub median: f64,
    /// 68% credible interval `(16th percentile, 84th percentile)`.
    pub ci_68: (f64, f64),
    /// 95% credible interval `(2.5th percentile, 97.5th percentile)`.
    pub ci_95: (f64, f64),
    /// Effective Sample Size (ESS) estimated from autocorrelation.
    pub ess: f64,
    /// Gelman-Rubin potential scale reduction factor `R_hat` (available when `n_chains >= 2`).
    pub r_hat: Option<f64>,
}

/// Output of a single MCMC chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainResult {
    pub chain_id: usize,
    pub samples: Vec<Vec<f64>>,
    pub log_posteriors: Vec<f64>,
    pub total_acceptance_rate: f64,
    pub post_burnin_acceptance_rate: f64,
    pub final_proposal_chol: MatN,
}

/// Complete output of [`run_mass_mcmc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MassEstimationResult {
    pub flavor: AdaptationFlavor,
    pub n_test_asteroids: usize,
    pub n_perturbers: usize,
    pub mass_unit: MassUnit,
    pub lock_masses: bool,
    /// Pooled post-burn-in thinned samples across all chains.
    pub samples: Vec<Vec<f64>>,
    /// Log-posterior values corresponding to `samples`.
    pub log_posteriors: Vec<f64>,
    pub chains: Vec<ChainResult>,
    pub best_theta: Vec<f64>,
    pub best_log_posterior: f64,
    /// Posterior summaries for all `D = 6*K + P` parameters.
    pub parameter_summaries: Vec<ParameterSummary>,
    /// Convenience copy of the last `P` entries of `parameter_summaries` (perturber masses).
    pub mass_summaries: Vec<ParameterSummary>,
    pub overall_acceptance_rate: f64,
    pub post_burnin_acceptance_rate: f64,
    pub max_r_hat: Option<f64>,
    pub min_ess: f64,
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute Effective Sample Size for a single 1D chain trace using Geyer's initial positive
/// sequence truncation of sample autocorrelations.
fn chain_ess_1d(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n < 4 {
        return n as f64;
    }
    let mean = vals.iter().sum::<f64>() / n as f64;
    let var = vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    if var <= 1e-30 || !var.is_finite() {
        return n as f64;
    }

    let max_lag = (n / 2).min(500);
    let mut acf = Vec::with_capacity(max_lag + 1);
    acf.push(1.0);
    for lag in 1..=max_lag {
        let mut s = 0.0;
        for i in 0..(n - lag) {
            s += (vals[i] - mean) * (vals[i + lag] - mean);
        }
        acf.push(s / (n as f64 * var));
    }

    // Geyer's initial positive sequence: sum consecutive pairs until pair sum <= 0.
    let mut sum_rho = 0.0;
    let mut k = 1usize;
    while k + 1 < acf.len() {
        let pair = acf[k] + acf[k + 1];
        if pair <= 0.0 {
            break;
        }
        sum_rho += pair;
        k += 2;
    }
    let tau = (1.0 + 2.0 * sum_rho).max(1.0);
    (n as f64 / tau).clamp(1.0, n as f64)
}

/// Compute Gelman-Rubin `R_hat` across multiple chains for a single parameter index.
fn gelman_rubin_r_hat(chain_traces: &[Vec<f64>]) -> Option<f64> {
    let m = chain_traces.len();
    if m < 2 {
        return None;
    }
    let n = chain_traces.iter().map(|c| c.len()).min().unwrap_or(0);
    if n < 2 {
        return None;
    }

    let mut means = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);
    for c in chain_traces {
        let slice = &c[..n];
        let mu = slice.iter().sum::<f64>() / n as f64;
        let v = slice.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / (n - 1) as f64;
        means.push(mu);
        vars.push(v);
    }

    let grand_mean = means.iter().sum::<f64>() / m as f64;
    let b = (n as f64 / (m - 1) as f64)
        * means
            .iter()
            .map(|&mu| (mu - grand_mean).powi(2))
            .sum::<f64>();
    let w = vars.iter().sum::<f64>() / m as f64;

    if w <= 1e-30 {
        // Constant parameter (e.g., locked mass) has trivial convergence R_hat = 1.0.
        return Some(1.0);
    }
    let var_hat = ((n - 1) as f64 / n as f64) * w + b / n as f64;
    Some((var_hat / w).max(1.0).sqrt())
}

// ---------------------------------------------------------------------------
// Core Adaptive MCMC Engine
// ---------------------------------------------------------------------------

fn evaluate_log_prior(
    theta: &[f64],
    mass_offset: usize,
    n_perturbers: usize,
    config: &MassMcmcConfig,
) -> f64 {
    let mut log_p = 0.0;
    for j in 0..n_perturbers {
        let m = theta[mass_offset + j];
        let (lo, hi) = config
            .mass_bounds
            .as_ref()
            .and_then(|b| b.get(j).copied())
            .unwrap_or((0.0, f64::INFINITY));
        // Strictly positive mass prior by default (m > lo when lo == 0.0).
        if !m.is_finite() || m <= lo || m > hi {
            return f64::NEG_INFINITY;
        }
        if let Some(Some(prior)) = config.mass_priors.as_ref().and_then(|p| p.get(j)) {
            if prior.sigma > 0.0 {
                let z = (m - prior.mean) / prior.sigma;
                log_p -= 0.5 * z * z;
            }
        }
    }
    log_p
}

fn run_single_chain(
    chain_id: usize,
    likelihood: &dyn MassLikelihood,
    initial_theta: &[f64],
    initial_cov: &MatN,
    config: &MassMcmcConfig,
    seed: u64,
) -> Result<ChainResult> {
    let dim = likelihood.dim();
    let mass_offset = 6 * likelihood.n_test_asteroids();
    let n_perturbers = likelihood.n_perturbers();
    let active_dim = if config.lock_masses { mass_offset } else { dim };

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let sym_init_cov = symmetrize_matn(&submatrix_leading(initial_cov, active_dim));
    let reg_diag: Vec<f64> = (0..active_dim)
        .map(|i| (sym_init_cov.get(i, i).abs() * config.cov_regularization).max(1e-30))
        .collect();
    let base_chol = chol_with_regularization(&sym_init_cov, &reg_diag, 1.0)?;

    // Initialize chain state (chains >= 1 receive small random jitter inside prior).
    let mut cur_theta = initial_theta.to_vec();
    if chain_id > 0 && config.initial_jitter_scale > 0.0 {
        for _ in 0..50 {
            let u: Vec<f64> = (0..active_dim)
                .map(|_| sample_standard_normal(&mut rng))
                .collect();
            let step = mat_mul_vec_lower(&base_chol, &u);
            let mut cand = initial_theta.to_vec();
            for i in 0..active_dim {
                cand[i] += config.initial_jitter_scale * step[i];
            }
            if evaluate_log_prior(&cand, mass_offset, n_perturbers, config).is_finite() {
                if let Ok(ll) = likelihood.log_likelihood(&cand) {
                    if ll.is_finite() {
                        cur_theta = cand;
                        break;
                    }
                }
            }
        }
    }

    let init_prior = evaluate_log_prior(&cur_theta, mass_offset, n_perturbers, config);
    if !init_prior.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "initial_theta violates mass prior bounds".into(),
        ));
    }
    let init_ll = likelihood.log_likelihood(&cur_theta)?;
    if !init_ll.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "initial_theta has non-finite log-likelihood".into(),
        ));
    }
    let mut cur_log_post = init_ll + init_prior;

    // Adaptation state variables.
    let s_d = (2.38 * 2.38) / active_dim.max(1) as f64;
    let mut prop_chol = base_chol.clone();

    // Welford running mean & scatter matrix M2 (used by AM and ASWAM).
    let mut welford_mean: Vec<f64> = cur_theta[..active_dim].to_vec();
    let mut welford_m2 = MatN::zeros(active_dim);

    // Stochastic-approximation mean & covariance (used by GASWAM).
    let mut sa_mean: Vec<f64> = cur_theta[..active_dim].to_vec();
    let mut sa_cov = sym_init_cov.clone();
    let mut log_lambda = match config.flavor {
        AdaptationFlavor::Aswam | AdaptationFlavor::Gaswam => s_d.ln(),
        _ => 0.0,
    };

    // For AM/ASWAM/GASWAM, start proposal covariance at s_d * initial_cov? Keep base_chol until adapt_start,
    // except ASWAM/GASWAM adapt log_lambda from step 1.
    if matches!(
        config.flavor,
        AdaptationFlavor::Aswam | AdaptationFlavor::Gaswam
    ) {
        prop_chol = chol_with_regularization(&sym_init_cov, &reg_diag, log_lambda.exp())?;
    }

    let post_len = config.n_steps.saturating_sub(config.burn_in);
    let expected_kept = post_len.div_ceil(config.thin);
    let mut samples = Vec::with_capacity(expected_kept);
    let mut log_posteriors = Vec::with_capacity(expected_kept);

    let mut accepted_total = 0usize;
    let mut accepted_post = 0usize;
    let mut post_steps = 0usize;

    for step in 1..=config.n_steps {
        let u: Vec<f64> = (0..active_dim)
            .map(|_| sample_standard_normal(&mut rng))
            .collect();
        let delta = mat_mul_vec_lower(&prop_chol, &u);

        let mut prop_theta = cur_theta.clone();
        for i in 0..active_dim {
            prop_theta[i] += delta[i];
        }

        let prop_prior = evaluate_log_prior(&prop_theta, mass_offset, n_perturbers, config);
        let alpha = if prop_prior.is_finite() {
            match likelihood.log_likelihood(&prop_theta) {
                Ok(ll) if ll.is_finite() => {
                    let prop_log_post = ll + prop_prior;
                    let log_a = prop_log_post - cur_log_post;
                    let a = if log_a >= 0.0 { 1.0 } else { log_a.exp() };
                    let r: f64 = rng.random::<f64>();
                    if r < a {
                        cur_theta = prop_theta;
                        cur_log_post = prop_log_post;
                        accepted_total += 1;
                        if step > config.burn_in {
                            accepted_post += 1;
                        }
                    }
                    a
                }
                _ => 0.0,
            }
        } else {
            0.0
        };

        // Update running empirical statistics (Welford) for AM / ASWAM.
        if matches!(
            config.flavor,
            AdaptationFlavor::Am | AdaptationFlavor::Aswam
        ) {
            let t = (step + 1) as f64;
            let mut diff_old = vec![0.0; active_dim];
            let mut diff_new = vec![0.0; active_dim];
            for i in 0..active_dim {
                diff_old[i] = cur_theta[i] - welford_mean[i];
                welford_mean[i] += diff_old[i] / t;
                diff_new[i] = cur_theta[i] - welford_mean[i];
            }
            for (i, &d_old) in diff_old.iter().enumerate().take(active_dim) {
                for (j, &d_new) in diff_new.iter().enumerate().take(i + 1) {
                    let val = welford_m2.get(i, j) + d_old * d_new;
                    welford_m2.set(i, j, val);
                    welford_m2.set(j, i, val);
                }
            }
        }

        // Apply covariance / scale adaptation if within adaptation window.
        let can_adapt = config.adapt_end.is_none_or(|end| step <= end);
        if can_adapt {
            match config.flavor {
                AdaptationFlavor::None => {}
                AdaptationFlavor::Am => {
                    if step >= config.adapt_start && step > 1 {
                        let denom = step as f64; // M2 / (n_samples - 1), n_samples = step + 1
                        let mut emp_cov = MatN::zeros(active_dim);
                        for i in 0..active_dim {
                            for j in 0..=i {
                                let c = welford_m2.get(i, j) / denom;
                                emp_cov.set(i, j, c);
                                emp_cov.set(j, i, c);
                            }
                        }
                        if let Ok(l) = chol_with_regularization(&emp_cov, &reg_diag, s_d) {
                            prop_chol = l;
                        }
                    }
                }
                AdaptationFlavor::Ram => {
                    // Vihola (2012) Robust Adaptive Metropolis via rank-1 Cholesky update.
                    let u_norm_sq: f64 = u.iter().map(|x| x * x).sum();
                    if u_norm_sq > 1e-24 {
                        let eta = (active_dim as f64 * (step as f64).powf(-config.gamma)).min(1.0);
                        let coeff = (eta * (alpha - config.target_acceptance)).clamp(-0.95, 10.0);
                        if coeff.abs() > 1e-15 {
                            let inv_unorm = 1.0 / u_norm_sq.sqrt();
                            let w_vec: Vec<f64> = delta
                                .iter()
                                .map(|&dx| dx * inv_unorm * coeff.abs().sqrt())
                                .collect();
                            let sign = if coeff >= 0.0 { 1.0 } else { -1.0 };
                            if !cholesky_rank1_update(&mut prop_chol, &w_vec, sign) {
                                // Safe fallback: rebuild S*S^T + coeff * w*w^T explicitly.
                                let mut sigma = MatN::zeros(active_dim);
                                for i in 0..active_dim {
                                    for j in 0..=i {
                                        let mut s = 0.0;
                                        for k in 0..=j {
                                            s += prop_chol.get(i, k) * prop_chol.get(j, k);
                                        }
                                        s += sign * w_vec[i] * w_vec[j];
                                        sigma.set(i, j, s);
                                        sigma.set(j, i, s);
                                    }
                                }
                                if let Ok(l) = chol_with_regularization(&sigma, &reg_diag, 1.0) {
                                    prop_chol = l;
                                }
                            }
                        }
                    }
                }
                AdaptationFlavor::Aswam => {
                    // Robbins-Monro global log-scale update + empirical covariance.
                    let eta = (step as f64).powf(-config.gamma).min(0.5);
                    log_lambda =
                        (log_lambda + eta * (alpha - config.target_acceptance)).clamp(-20.0, 20.0);
                    let lambda = log_lambda.exp();

                    if step >= config.adapt_start && step > 1 {
                        let denom = step as f64;
                        let mut emp_cov = MatN::zeros(active_dim);
                        for i in 0..active_dim {
                            for j in 0..=i {
                                let c = welford_m2.get(i, j) / denom;
                                emp_cov.set(i, j, c);
                                emp_cov.set(j, i, c);
                            }
                        }
                        if let Ok(l) = chol_with_regularization(&emp_cov, &reg_diag, lambda) {
                            prop_chol = l;
                        }
                    } else if let Ok(l) = chol_with_regularization(&sym_init_cov, &reg_diag, lambda)
                    {
                        prop_chol = l;
                    }
                }
                AdaptationFlavor::Gaswam => {
                    // Andrieu & Thoms (2008) Alg. 4 / Siltala & Granvik (2020) GASWAM:
                    // stochastic-approximation mean & covariance + global adaptive scale.
                    let gamma_t = ((step + 1) as f64).powf(-config.gamma).min(0.5);
                    log_lambda = (log_lambda + gamma_t * (alpha - config.target_acceptance))
                        .clamp(-20.0, 20.0);
                    let lambda = log_lambda.exp();

                    let mut diff = vec![0.0; active_dim];
                    for i in 0..active_dim {
                        diff[i] = cur_theta[i] - sa_mean[i];
                        sa_mean[i] += gamma_t * diff[i];
                    }

                    if step >= config.adapt_start {
                        for i in 0..active_dim {
                            for j in 0..=i {
                                let old = sa_cov.get(i, j);
                                let updated = old + gamma_t * (diff[i] * diff[j] - old);
                                sa_cov.set(i, j, updated);
                                sa_cov.set(j, i, updated);
                            }
                        }
                    }
                    if let Ok(l) = chol_with_regularization(&sa_cov, &reg_diag, lambda) {
                        prop_chol = l;
                    }
                }
            }
        }

        if step > config.burn_in {
            post_steps += 1;
            if (step - config.burn_in - 1).is_multiple_of(config.thin) {
                samples.push(cur_theta.clone());
                log_posteriors.push(cur_log_post);
            }
        }
    }

    Ok(ChainResult {
        chain_id,
        samples,
        log_posteriors,
        total_acceptance_rate: accepted_total as f64 / config.n_steps as f64,
        post_burnin_acceptance_rate: if post_steps > 0 {
            accepted_post as f64 / post_steps as f64
        } else {
            0.0
        },
        final_proposal_chol: prop_chol,
    })
}

/// Run multi-chain parallel adaptive MCMC for joint orbit & asteroid mass estimation.
pub fn run_mass_mcmc(
    likelihood: &dyn MassLikelihood,
    initial_theta: &[f64],
    initial_cov: &MatN,
    config: &MassMcmcConfig,
) -> Result<MassEstimationResult> {
    let dim = likelihood.dim();
    let n_test = likelihood.n_test_asteroids();
    let n_pert = likelihood.n_perturbers();

    if initial_theta.len() != dim {
        return Err(StatOrbError::InvalidArgument(format!(
            "initial_theta length ({}) != likelihood dim ({dim})",
            initial_theta.len()
        )));
    }
    if initial_cov.n != dim {
        return Err(StatOrbError::InvalidArgument(format!(
            "initial_cov dimension ({}) != likelihood dim ({dim})",
            initial_cov.n
        )));
    }
    if config.n_chains == 0 || config.n_steps == 0 || config.thin == 0 {
        return Err(StatOrbError::InvalidArgument(
            "n_chains, n_steps, and thin must be >= 1".into(),
        ));
    }
    if config.burn_in >= config.n_steps {
        return Err(StatOrbError::InvalidArgument(
            "burn_in must be strictly smaller than n_steps".into(),
        ));
    }
    if !(0.5 < config.gamma && config.gamma <= 1.0) {
        return Err(StatOrbError::InvalidArgument(
            "adaptation decay exponent gamma must lie in (0.5, 1.0]".into(),
        ));
    }
    if !(0.0 < config.target_acceptance && config.target_acceptance < 1.0) {
        return Err(StatOrbError::InvalidArgument(
            "target_acceptance must lie in (0, 1)".into(),
        ));
    }

    let base_seed = config.seed.unwrap_or_else(|| {
        let mut r = ChaCha8Rng::from_os_rng();
        r.random::<u64>()
    });

    // Run independent chains in parallel via rayon.
    let chain_results: Result<Vec<ChainResult>> = (0..config.n_chains)
        .into_par_iter()
        .map(|cid| {
            let chain_seed =
                base_seed.wrapping_add((cid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            run_single_chain(
                cid,
                likelihood,
                initial_theta,
                initial_cov,
                config,
                chain_seed,
            )
        })
        .collect();
    let chains = chain_results?;

    // Pool samples and find MAP (best log-posterior).
    let mut pooled_samples = Vec::new();
    let mut pooled_lp = Vec::new();
    let mut best_theta = initial_theta.to_vec();
    let mut best_lp = f64::NEG_INFINITY;

    for c in &chains {
        for (s, &lp) in c.samples.iter().zip(c.log_posteriors.iter()) {
            if lp > best_lp {
                best_lp = lp;
                best_theta = s.clone();
            }
            pooled_samples.push(s.clone());
            pooled_lp.push(lp);
        }
    }

    let overall_acceptance_rate =
        chains.iter().map(|c| c.total_acceptance_rate).sum::<f64>() / chains.len() as f64;
    let post_burnin_acceptance_rate = chains
        .iter()
        .map(|c| c.post_burnin_acceptance_rate)
        .sum::<f64>()
        / chains.len() as f64;

    // Compute per-parameter summaries, ESS, and Gelman-Rubin R_hat.
    let mut parameter_summaries = Vec::with_capacity(dim);
    let mut max_r_hat: Option<f64> = None;
    let mut min_ess = f64::INFINITY;

    for idx in 0..dim {
        let mut all_vals: Vec<f64> = pooled_samples.iter().map(|s| s[idx]).collect();
        let n_all = all_vals.len();
        let mean = all_vals.iter().sum::<f64>() / n_all.max(1) as f64;
        let var = if n_all > 1 {
            all_vals.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n_all - 1) as f64
        } else {
            0.0
        };
        let std_dev = var.sqrt();
        all_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let median = quantile_sorted(&all_vals, 0.50);
        let ci_68 = (
            quantile_sorted(&all_vals, 0.16),
            quantile_sorted(&all_vals, 0.84),
        );
        let ci_95 = (
            quantile_sorted(&all_vals, 0.025),
            quantile_sorted(&all_vals, 0.975),
        );

        let chain_traces: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.samples.iter().map(|s| s[idx]).collect())
            .collect();
        let ess: f64 = chain_traces.iter().map(|t| chain_ess_1d(t)).sum();
        let r_hat = gelman_rubin_r_hat(&chain_traces);

        if let Some(rh) = r_hat {
            max_r_hat = Some(max_r_hat.map_or(rh, |cur| cur.max(rh)));
        }
        min_ess = min_ess.min(ess);

        parameter_summaries.push(ParameterSummary {
            index: idx,
            mean,
            std_dev,
            median,
            ci_68,
            ci_95,
            ess,
            r_hat,
        });
    }

    let mass_summaries = parameter_summaries[6 * n_test..].to_vec();

    Ok(MassEstimationResult {
        flavor: config.flavor,
        n_test_asteroids: n_test,
        n_perturbers: n_pert,
        mass_unit: config.mass_unit,
        lock_masses: config.lock_masses,
        samples: pooled_samples,
        log_posteriors: pooled_lp,
        chains,
        best_theta,
        best_log_posterior: best_lp,
        parameter_summaries,
        mass_summaries,
        overall_acceptance_rate,
        post_burnin_acceptance_rate,
        max_r_hat,
        min_ess,
    })
}

// ---------------------------------------------------------------------------
// Comprehensive unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use statorb_core::{constants::ARCSEC_TO_RAD, TimeScale};
    use statorb_io::Observation;

    /// Synthetic 7D correlated Gaussian likelihood (6 orbit elements + 1 asteroid mass)
    /// for benchmarking all adaptive MCMC flavors against exact analytical ground truth.
    struct CorrelatedGaussian7D {
        mean: [f64; 7],
        inv_cov: MatN,
    }

    impl CorrelatedGaussian7D {
        fn new() -> (Self, [f64; 7], MatN) {
            let mean = [2.1, -0.5, 0.15, -0.004, 0.011, 0.002, 4.75];
            let sigmas = [1e-3, 1e-3, 5e-4, 2e-5, 2e-5, 1e-5, 0.35];

            // Construct a guaranteed-SPD strongly correlated 7x7 covariance via L * L^T,
            // where rows of L are unit-norm so marginal std devs equal `sigmas` exactly.
            let raw_l: [[f64; 7]; 7] = [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.65, 0.76, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.20, -0.30, 0.93, 0.0, 0.0, 0.0, 0.0],
                [-0.55, 0.25, 0.10, 0.79, 0.0, 0.0, 0.0],
                [0.15, 0.55, -0.20, 0.15, 0.78, 0.0, 0.0],
                [-0.10, 0.15, -0.45, 0.20, 0.10, 0.84, 0.0],
                [0.60, 0.20, -0.10, -0.35, 0.25, -0.10, 0.62],
            ];
            let mut l = MatN::zeros(7);
            for i in 0..7 {
                let row_norm: f64 = raw_l[i].iter().map(|x| x * x).sum::<f64>().sqrt();
                for (j, &val) in raw_l[i].iter().enumerate().take(i + 1) {
                    l.set(i, j, (val / row_norm) * sigmas[i]);
                }
            }

            let mut cov = MatN::zeros(7);
            for i in 0..7 {
                for j in 0..7 {
                    let mut s = 0.0;
                    for k in 0..=i.min(j) {
                        s += l.get(i, k) * l.get(j, k);
                    }
                    cov.set(i, j, s);
                }
            }
            // Verify strict positive definiteness via Cholesky.
            cov.cholesky().unwrap();

            // Compute exact inverse via solving cov * e_j for each column.
            let mut inv_cov = MatN::zeros(7);
            for j in 0..7 {
                let mut e = vec![0.0; 7];
                e[j] = 1.0;
                let col = cov.solve(&e).unwrap();
                for (i, &val) in col.iter().enumerate().take(7) {
                    inv_cov.set(i, j, val);
                }
            }

            (Self { mean, inv_cov }, mean, cov)
        }
    }

    impl MassLikelihood for CorrelatedGaussian7D {
        fn n_test_asteroids(&self) -> usize {
            1
        }

        fn n_perturbers(&self) -> usize {
            1
        }

        fn log_likelihood(&self, theta: &[f64]) -> Result<f64> {
            let mut d = [0.0; 7];
            for i in 0..7 {
                d[i] = theta[i] - self.mean[i];
            }
            let mut q = 0.0;
            for i in 0..7 {
                for j in 0..7 {
                    q += d[i] * self.inv_cov.get(i, j) * d[j];
                }
            }
            Ok(-0.5 * q)
        }
    }

    #[test]
    fn test_cholesky_rank1_update_and_downdate() {
        let mut a = MatN::zeros(4);
        let rows = [
            [4.0, 1.2, -0.5, 0.3],
            [1.2, 3.5, 0.8, -0.4],
            [-0.5, 0.8, 2.8, 0.6],
            [0.3, -0.4, 0.6, 2.2],
        ];
        for (i, row) in rows.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                a.set(i, j, val);
            }
        }
        let v = [0.5, -0.3, 0.4, 0.2];

        // Update: A + v*v^T
        let mut l_up = a.cholesky().unwrap();
        assert!(cholesky_rank1_update(&mut l_up, &v, 1.0));
        for i in 0..4 {
            for j in 0..4 {
                let mut prod = 0.0;
                for k in 0..=i.min(j) {
                    prod += l_up.get(i, k) * l_up.get(j, k);
                }
                let expected = a.get(i, j) + v[i] * v[j];
                assert!((prod - expected).abs() < 1e-13);
            }
        }

        // Downdate: A - v*v^T
        let mut l_dn = a.cholesky().unwrap();
        assert!(cholesky_rank1_update(&mut l_dn, &v, -1.0));
        for i in 0..4 {
            for j in 0..4 {
                let mut prod = 0.0;
                for k in 0..=i.min(j) {
                    prod += l_dn.get(i, k) * l_dn.get(j, k);
                }
                let expected = a.get(i, j) - v[i] * v[j];
                assert!((prod - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn test_all_four_adaptive_flavors_on_7d_correlated_posterior() {
        let (like, true_mean, true_cov) = CorrelatedGaussian7D::new();
        let true_stds: Vec<f64> = (0..7).map(|i| true_cov.get(i, i).sqrt()).collect();

        // Start with a deliberately misspecified diagonal initial covariance (3x too small)
        // and slightly offset starting point so adaptation MUST work!
        let mut init_cov = MatN::zeros(7);
        for (i, &std_i) in true_stds.iter().enumerate().take(7) {
            let s = std_i * 0.35;
            init_cov.set(i, i, s * s);
        }
        let mut init_theta = true_mean.to_vec();
        init_theta[0] += 0.8 * true_stds[0];
        init_theta[6] -= 0.7 * true_stds[6];

        let flavors = [
            AdaptationFlavor::Am,
            AdaptationFlavor::Ram,
            AdaptationFlavor::Aswam,
            AdaptationFlavor::Gaswam,
        ];

        for (idx, flavor) in flavors.into_iter().enumerate() {
            let cfg = MassMcmcConfig {
                flavor,
                n_chains: 4,
                n_steps: 7_000,
                burn_in: 2_500,
                thin: 1,
                adapt_start: 100,
                target_acceptance: 0.234,
                gamma: 2.0 / 3.0,
                mass_unit: MassUnit::SolarMasses1e11,
                seed: Some(1000 + idx as u64),
                ..Default::default()
            };

            let res = run_mass_mcmc(&like, &init_theta, &init_cov, &cfg).unwrap();

            // Verify recovered mean and std for all 7 parameters within Monte Carlo error.
            for p in 0..7 {
                let s = &res.parameter_summaries[p];
                let mean_err_sigma = (s.mean - true_mean[p]).abs() / true_stds[p];
                let std_rel_err = (s.std_dev - true_stds[p]).abs() / true_stds[p];
                assert!(
                    mean_err_sigma < 0.15,
                    "{flavor:?} param {p}: mean err {mean_err_sigma:.3} sigma (got {}, truth {})",
                    s.mean,
                    true_mean[p]
                );
                assert!(
                    std_rel_err < 0.18,
                    "{flavor:?} param {p}: std rel err {std_rel_err:.3} (got {}, truth {})",
                    s.std_dev,
                    true_stds[p]
                );
                assert!(s.ci_95.0 < s.ci_68.0 && s.ci_68.0 < s.median);
                assert!(s.median < s.ci_68.1 && s.ci_68.1 < s.ci_95.1);
                assert!(
                    s.ess > 50.0,
                    "{flavor:?} param {p}: ESS too low ({})",
                    s.ess
                );
            }

            // Gelman-Rubin R_hat should be close to 1.0.
            let max_rhat = res.max_r_hat.unwrap();
            assert!(
                max_rhat < 1.08,
                "{flavor:?}: max R_hat too high ({max_rhat:.4})"
            );

            // RAM, ASWAM, and GASWAM must adapt acceptance rate close to target 0.234.
            if matches!(
                flavor,
                AdaptationFlavor::Ram | AdaptationFlavor::Aswam | AdaptationFlavor::Gaswam
            ) {
                let acc = res.post_burnin_acceptance_rate;
                assert!(
                    (acc - 0.234).abs() < 0.06,
                    "{flavor:?}: post-burn-in acceptance {acc:.4} not close to 0.234"
                );
            }
        }
    }

    #[test]
    fn test_lock_masses_and_positive_prior() {
        let (like, true_mean, true_cov) = CorrelatedGaussian7D::new();
        let mut init_theta = true_mean.to_vec();
        let locked_mass = 3.21;
        init_theta[6] = locked_mass;

        let res = run_mass_mcmc(
            &like,
            &init_theta,
            &true_cov,
            &MassMcmcConfig {
                flavor: AdaptationFlavor::Gaswam,
                n_chains: 2,
                n_steps: 600,
                burn_in: 150,
                lock_masses: true,
                seed: Some(77),
                ..Default::default()
            },
        )
        .unwrap();

        for s in &res.samples {
            assert_eq!(s[6], locked_mass);
        }
        assert!(res.mass_summaries[0].std_dev < 1e-12);

        // Positive mass prior: even when mean is near 0, every sampled mass is strictly > 0.
        let mut near_zero = true_mean.to_vec();
        near_zero[6] = 0.05;
        let res_pos = run_mass_mcmc(
            &like,
            &near_zero,
            &true_cov,
            &MassMcmcConfig {
                flavor: AdaptationFlavor::Ram,
                n_chains: 2,
                n_steps: 800,
                burn_in: 200,
                lock_masses: false,
                seed: Some(88),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(res_pos.samples.iter().all(|s| s[6] > 0.0));
    }

    #[test]
    fn test_close_encounter_likelihood_recovers_perturber_mass() {
        let t0 = Epoch::from_mjd(60000.0, TimeScale::Tt);
        // Perturber on circular orbit at r = 2.5 AU.
        let r_p0 = Vec3::new(2.5, 0.0, 0.0);
        let v_p0 = Vec3::new(0.0, (GM_SUN / 2.5).sqrt(), 0.0);
        let perturber = PerturberSpec {
            name: "(1) Synthetic-Ceres".into(),
            state: CartesianElements::new(r_p0, v_p0, Frame::Ecliptic),
        };

        // Test asteroid passes very close (~0.003 AU) to perturber around t0!
        let r_t0 = Vec3::new(2.5025, -0.0012, 0.0008);
        let v_t0 = Vec3::new(-0.0007, (GM_SUN / 2.5).sqrt() * 0.985, 0.0003);

        // True mass = 50.0 in units of 1e-11 M_sun (= 5e-10 M_sun, Ceres-scale).
        let true_mass_1e11 = 50.0;

        // Build observations spanning -40 days to +110 days around the close encounter.
        let obs_days = [-40.0, -30.0, -20.0, -10.0, 15.0, 35.0, 60.0, 85.0, 110.0];
        let mut observers = Vec::new();
        let n_earth = GM_SUN.sqrt();
        for &dt in &obs_days {
            let ep = t0.add_days(dt);
            let th = 0.2 + n_earth * dt;
            observers.push(ObserverState::new(
                ep,
                Vec3::new(th.cos(), th.sin(), 0.0),
                Vec3::new(-n_earth * th.sin(), n_earth * th.cos(), 0.0),
                Frame::Ecliptic,
            ));
        }

        // Generate synthetic astrometry with the true perturber mass.
        let dummy_obs: Vec<Observation> = observers
            .iter()
            .map(|o| Observation {
                designation: "TEST-DEFLECT".into(),
                epoch: o.epoch,
                ra_rad: 0.0,
                dec_rad: 0.0,
                sigma_ra_rad: 0.05 * ARCSEC_TO_RAD,
                sigma_dec_rad: 0.05 * ARCSEC_TO_RAD,
                corr_ra_dec: 0.0,
                mag: None,
                mag_band: None,
                mag_sigma: None,
                obs_code: "500".into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            })
            .collect();

        let tmp_like = CloseEncounterLikelihood::new(
            t0,
            Frame::Ecliptic,
            MassUnit::SolarMasses1e11,
            vec![perturber.clone()],
            vec![TestAsteroidDataset {
                observations: ObservationSet::new("TEST-DEFLECT", dummy_obs.clone()),
                observers: observers.clone(),
            }],
        )
        .unwrap();

        let true_preds = tmp_like.predict_dataset_radec(r_t0, v_t0, &[true_mass_1e11], &observers);
        let zero_preds = tmp_like.predict_dataset_radec(r_t0, v_t0, &[0.0], &observers);
        // Verify close encounter actually produces measurable astrometric deflection!
        let last_sep_arcsec = {
            let (ra1, dec1) = true_preds[true_preds.len() - 1];
            let (ra0, dec0) = zero_preds[zero_preds.len() - 1];
            let dra = wrap_pi(ra1 - ra0) * dec1.cos();
            let ddec = dec1 - dec0;
            (dra * dra + ddec * ddec).sqrt() / ARCSEC_TO_RAD
        };
        assert!(
            last_sep_arcsec > 0.5,
            "expected >0.5 arcsec deflection from close encounter, got {last_sep_arcsec:.3}\""
        );

        let mut real_obs = dummy_obs;
        for (o, &(ra, dec)) in real_obs.iter_mut().zip(true_preds.iter()) {
            o.ra_rad = ra;
            o.dec_rad = dec;
        }

        let like = CloseEncounterLikelihood::new(
            t0,
            Frame::Ecliptic,
            MassUnit::SolarMasses1e11,
            vec![perturber],
            vec![TestAsteroidDataset {
                observations: ObservationSet::new("TEST-DEFLECT", real_obs),
                observers,
            }],
        )
        .unwrap();

        let true_theta = [
            r_t0.x(),
            r_t0.y(),
            r_t0.z(),
            v_t0.x(),
            v_t0.y(),
            v_t0.z(),
            true_mass_1e11,
        ];
        assert!(like.log_likelihood(&true_theta).unwrap().abs() < 1e-10);

        // Start slightly offset in mass (42.0 instead of 50.0) and run GASWAM.
        let mut init_theta = true_theta;
        init_theta[6] = 42.0;
        let mut init_cov = MatN::zeros(7);
        for i in 0..3 {
            init_cov.set(i, i, 1e-14);
            init_cov.set(i + 3, i + 3, 1e-17);
        }
        init_cov.set(6, 6, 4.0);

        let res = run_mass_mcmc(
            &like,
            &init_theta,
            &init_cov,
            &MassMcmcConfig {
                flavor: AdaptationFlavor::Gaswam,
                n_chains: 2,
                n_steps: 1200,
                burn_in: 400,
                adapt_start: 60,
                mass_unit: MassUnit::SolarMasses1e11,
                initial_jitter_scale: 0.1,
                seed: Some(2026),
                ..Default::default()
            },
        )
        .unwrap();

        let mass_est = &res.mass_summaries[0];
        assert!(
            (mass_est.mean - true_mass_1e11).abs() < 5.0 * mass_est.std_dev.max(1.5),
            "recovered mass {} +/- {} vs truth {}",
            mass_est.mean,
            mass_est.std_dev,
            true_mass_1e11
        );
        assert!(
            res.best_log_posterior > -1.0,
            "best log-posterior = {}",
            res.best_log_posterior
        );
    }
}
