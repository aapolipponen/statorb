//! Tempered Sequential Monte Carlo (SMC) and Cholesky-preconditioned Hamiltonian
//! Monte Carlo (HMC) Bayesian orbit samplers.
//!
//! # Algorithms
//! - [`smc_orbit_inversion`]: Adaptive tempered SMC (Del Moral, Doucet & Jasra 2006)
//!   annealing the astrometric likelihood inverse-temperature `0 = beta_0 < ... < beta_T = 1`
//!   via ESS-targeted bisection, accumulating the exact marginal log-evidence `log Z`,
//!   resampling systematically, and rejuvenating particles in parallel (`rayon`) with
//!   empirical-covariance-adapted Metropolis-Hastings kernels.
//! - [`hmc_orbit_sampler`]: Cholesky-preconditioned HMC (Neal 2011) operating in whitened
//!   coordinates `z = L^{-1}(x - x_0)` with exact astrometric log-posterior gradients via
//!   the propagator STM ([`crate::lsq::predict_sky_and_jacobian`]), symplectic leapfrog
//!   integration, and Nesterov dual-averaging step-size adaptation during warmup
//!   (Hoffman & Gelman 2014).

use crate::lsq::{
    observation_weight, predict_sky_and_jacobian, predict_sky_with_range, sky_residual,
};
use crate::{OrbitEnsemble, SampleOrbit};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::constants::wrap_pi;
use statorb_core::{
    CartesianElements, Epoch, Frame, Mat6, Orbit, OrbitalElements, Result, StatOrbError, Vec6,
};
use statorb_dynamics::Propagator;
use statorb_ephem::{ObserverState, PlanetaryEphemeris};
use statorb_io::{Observation, ObservationSet};
use std::f64::consts::TAU;

// ---------------------------------------------------------------------------
// Public configuration and result types
// ---------------------------------------------------------------------------

/// Configuration for tempered Sequential Monte Carlo ([`smc_orbit_inversion`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmcConfig {
    /// Number of particles in the tempered cloud.
    pub n_particles: usize,
    /// Target effective sample size ratio `ESS / N` per annealing step, in `(0, 1)`.
    pub ess_ratio: f64,
    /// Number of Metropolis-Hastings rejuvenation moves per particle at each stage.
    pub mcmc_steps_per_stage: usize,
    /// Maximum number of annealing stages before forcing `beta = 1.0`.
    pub max_stages: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for SmcConfig {
    fn default() -> Self {
        Self {
            n_particles: 400,
            ess_ratio: 0.75,
            mcmc_steps_per_stage: 5,
            max_stages: 64,
            seed: 42,
        }
    }
}

/// Output of [`smc_orbit_inversion`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmcResult {
    /// Posterior orbit ensemble at `beta = 1.0`.
    pub ensemble: OrbitEnsemble,
    /// Accumulated marginal log normalizing constant `log Z = sum_t log((1/N) sum_i exp(-d_beta * chi2_i / 2))`.
    pub log_evidence: f64,
    /// Number of annealing stages executed.
    pub n_stages: usize,
    /// Inverse-temperature schedule `[0.0, beta_1, ..., 1.0]`.
    pub betas: Vec<f64>,
    /// Effective sample size of the returned posterior ensemble.
    pub final_ess: f64,
}

/// Configuration for Cholesky-preconditioned Hamiltonian Monte Carlo ([`hmc_orbit_sampler`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HmcConfig {
    /// Number of post-warmup posterior samples to collect.
    pub n_samples: usize,
    /// Number of warmup iterations with Nesterov dual-averaging step-size adaptation.
    pub n_warmup: usize,
    /// Number of leapfrog integration steps per HMC proposal.
    pub n_leapfrog: usize,
    /// Initial leapfrog step size in whitened coordinates.
    pub step_size: f64,
    /// Target Metropolis acceptance probability during dual-averaging warmup (e.g. `0.65`).
    pub target_accept: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for HmcConfig {
    fn default() -> Self {
        Self {
            n_samples: 500,
            n_warmup: 200,
            n_leapfrog: 8,
            step_size: 0.25,
            target_accept: 0.65,
            seed: 42,
        }
    }
}

/// Output of [`hmc_orbit_sampler`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HmcResult {
    /// Post-warmup posterior orbit ensemble.
    pub ensemble: OrbitEnsemble,
    /// Empirical Metropolis acceptance rate during the post-warmup sampling phase.
    pub acceptance_rate: f64,
    /// Final dual-averaged leapfrog step size used for post-warmup sampling.
    pub adapted_step_size: f64,
    /// Minimum Effective Sample Size across all 6 Cartesian state coordinates.
    pub ess_min: f64,
}

// ---------------------------------------------------------------------------
// Internal linear algebra, statistics, and astrometric helpers
// ---------------------------------------------------------------------------

struct ActiveObs<'a> {
    obs: &'a Observation,
    observer: &'a ObserverState,
    weight: [[f64; 2]; 2],
}

#[inline]
fn quad2(w: &[[f64; 2]; 2], r: &[f64; 2]) -> f64 {
    r[0] * (w[0][0] * r[0] + w[0][1] * r[1]) + r[1] * (w[1][0] * r[0] + w[1][1] * r[1])
}

fn prepare_active_obs<'a>(
    observations: &'a ObservationSet,
    observers: &'a [ObserverState],
) -> Result<Vec<ActiveObs<'a>>> {
    if observations.observations.len() != observers.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "observation count ({}) does not match observer state count ({})",
            observations.observations.len(),
            observers.len()
        )));
    }
    let mut active = Vec::with_capacity(observations.observations.len());
    for (obs, observer) in observations.observations.iter().zip(observers.iter()) {
        if !obs.active {
            continue;
        }
        let weight = observation_weight(obs)?;
        active.push(ActiveObs {
            obs,
            observer,
            weight,
        });
    }
    if active.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "at least one active observation is required".into(),
        ));
    }
    Ok(active)
}

/// Evaluate astrometric `chi2`, `rho1_au`, and `rho2_au` for a Cartesian state.
fn evaluate_state_chi2<P: Propagator>(
    x: Vec6,
    frame: Frame,
    epoch: Epoch,
    active: &[ActiveObs<'_>],
    prop: &P,
) -> Option<(f64, f64, f64)> {
    let state = CartesianElements::from_vec6(x, frame);
    let mut chi2 = 0.0;
    let mut rho1 = 0.0;
    let mut rho2 = 0.0;
    for (idx, a) in active.iter().enumerate() {
        let (ra, dec, rho) =
            predict_sky_with_range(&state, epoch, a.obs.epoch, a.observer, prop, true).ok()?;
        if !ra.is_finite() || !dec.is_finite() || !rho.is_finite() || rho <= 0.0 {
            return None;
        }
        if idx == 0 {
            rho1 = rho;
        }
        rho2 = rho;
        let r = sky_residual(a.obs, ra, dec);
        chi2 += quad2(&a.weight, &r);
    }
    if chi2.is_finite() {
        Some((chi2, rho1, rho2))
    } else {
        None
    }
}

/// Numerically stable `log(sum_i exp(vals[i]))`.
fn log_sum_exp(vals: &[f64]) -> f64 {
    let max_v = vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = vals
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v - max_v).exp()
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 {
        max_v + sum.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Deterministic 64-bit SplitMix64 mixer for independent parallel RNG streams.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Draw a 6D standard normal vector via Box-Muller transform.
fn sample_normal_6<R: Rng>(rng: &mut R) -> Vec6 {
    let mut z = [0.0; 6];
    for pair in 0..3 {
        let u1: f64 = rng.random::<f64>().clamp(1e-300, 1.0 - f64::EPSILON);
        let u2: f64 = rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (TAU * u2).sin_cos();
        z[2 * pair] = r * c;
        z[2 * pair + 1] = r * s;
    }
    Vec6(z)
}

#[inline]
fn vec6_add(a: Vec6, b: Vec6) -> Vec6 {
    Vec6(std::array::from_fn(|i| a.0[i] + b.0[i]))
}

#[inline]
fn vec6_sub(a: Vec6, b: Vec6) -> Vec6 {
    Vec6(std::array::from_fn(|i| a.0[i] - b.0[i]))
}

#[inline]
fn vec6_scale(a: Vec6, s: f64) -> Vec6 {
    Vec6(std::array::from_fn(|i| a.0[i] * s))
}

/// Forward-substitute `L * y = b` for 6x6 lower-triangular Cholesky factor `L`.
#[inline]
fn solve_lower_6(l: &Mat6, b: Vec6) -> Vec6 {
    let mut y = [0.0; 6];
    for i in 0..6 {
        let mut s = b.0[i];
        for j in 0..i {
            s -= l.0[i][j] * y[j];
        }
        y[i] = s / l.0[i][i];
    }
    Vec6(y)
}

/// Symmetrized 6x6 Cholesky decomposition with progressive relative diagonal regularization.
fn regularized_cholesky_6(cov: &Mat6, rel_jitter: f64) -> Result<Mat6> {
    let mut sym = [[0.0; 6]; 6];
    let mut diag_scale = [0.0; 6];
    for i in 0..6 {
        for j in 0..6 {
            let v = 0.5 * (cov.0[i][j] + cov.0[j][i]);
            if !v.is_finite() {
                return Err(StatOrbError::InvalidArgument(
                    "covariance matrix contains non-finite entries".into(),
                ));
            }
            sym[i][j] = v;
        }
        diag_scale[i] = sym[i][i].abs().max(1e-24);
    }

    let jitters = [0.0, rel_jitter, 1e-9, 1e-6, 1e-4, 1e-2, 1e-1, 1.0];
    for &jit in &jitters {
        let mut reg = sym;
        if jit > 0.0 {
            for i in 0..6 {
                reg[i][i] += jit * diag_scale[i];
            }
        }
        if let Ok(l) = Mat6(reg).cholesky() {
            return Ok(l);
        }
    }

    Err(StatOrbError::Singular(
        "failed to compute regularized Cholesky factor of 6x6 covariance".into(),
    ))
}

/// Weighted mean and reliability-weighted empirical 6x6 covariance of a particle cloud.
fn weighted_mean_and_cov(states: &[Vec6], weights: &[f64]) -> (Vec6, Mat6) {
    let mut mean = [0.0; 6];
    let mut sum_w2 = 0.0;
    for (x, &w) in states.iter().zip(weights.iter()) {
        sum_w2 += w * w;
        for d in 0..6 {
            mean[d] += w * x.0[d];
        }
    }
    let denom = if (1.0 - sum_w2) > 1e-9 {
        1.0 - sum_w2
    } else {
        1.0
    };
    let mut cov = [[0.0; 6]; 6];
    for (x, &w) in states.iter().zip(weights.iter()) {
        let dx: [f64; 6] = std::array::from_fn(|d| x.0[d] - mean[d]);
        for i in 0..6 {
            for j in 0..=i {
                cov[i][j] += w * dx[i] * dx[j];
            }
        }
    }
    for i in 0..6 {
        for j in 0..=i {
            let v = cov[i][j] / denom;
            cov[i][j] = v;
            cov[j][i] = v;
        }
    }
    (Vec6(mean), Mat6(cov))
}

/// Normalize sample weights of an [`OrbitEnsemble`] (falling back to uniform if all zero).
fn normalized_ensemble_weights(ensemble: &OrbitEnsemble) -> Vec<f64> {
    let n = ensemble.samples.len();
    if n == 0 {
        return Vec::new();
    }
    let sum: f64 = ensemble
        .samples
        .iter()
        .map(|s| {
            if s.weight.is_finite() && s.weight > 0.0 {
                s.weight
            } else {
                0.0
            }
        })
        .sum();
    if sum > 0.0 {
        ensemble
            .samples
            .iter()
            .map(|s| {
                if s.weight.is_finite() && s.weight > 0.0 {
                    s.weight / sum
                } else {
                    0.0
                }
            })
            .collect()
    } else {
        vec![1.0 / n as f64; n]
    }
}

/// Systematic resampling (Kitagawa 1996): returns `n_out` parent indices drawn from `weights`.
fn systematic_resample_indices<R: Rng>(weights: &[f64], n_out: usize, rng: &mut R) -> Vec<usize> {
    let mut indices = Vec::with_capacity(n_out);
    if weights.is_empty() || n_out == 0 {
        return indices;
    }
    let u0: f64 = rng.random::<f64>() / n_out as f64;
    let mut cdf = weights[0];
    let mut j = 0usize;
    let last = weights.len() - 1;
    for k in 0..n_out {
        let u = u0 + k as f64 / n_out as f64;
        while u > cdf && j < last {
            j += 1;
            cdf += weights[j];
        }
        indices.push(j);
    }
    indices
}

/// Effective sample size for incremental inverse-temperature step `delta_beta`.
fn ess_for_delta_beta(chi2s: &[f64], delta_beta: f64) -> f64 {
    let log_w: Vec<f64> = chi2s
        .iter()
        .map(|&c| {
            if c.is_finite() {
                -0.5 * delta_beta * c
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let lse = log_sum_exp(&log_w);
    if !lse.is_finite() {
        return 0.0;
    }
    let sum_w2: f64 = log_w
        .iter()
        .map(|&lw| {
            if lw.is_finite() {
                let w = (lw - lse).exp();
                w * w
            } else {
                0.0
            }
        })
        .sum();
    if sum_w2 > 0.0 {
        1.0 / sum_w2
    } else {
        0.0
    }
}

/// Find the next inverse temperature `beta_next in (beta, 1.0]` by bisection so that
/// `ESS(beta_next - beta) == target_ess` (or `1.0` if jumping directly to `1.0` exceeds `target_ess`).
fn find_next_beta(beta: f64, chi2s: &[f64], target_ess: f64) -> f64 {
    let rem = 1.0 - beta;
    if rem <= 1e-12 {
        return 1.0;
    }
    if ess_for_delta_beta(chi2s, rem) >= target_ess {
        return 1.0;
    }
    let mut lo = 0.0_f64;
    let mut hi = rem;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if ess_for_delta_beta(chi2s, mid) >= target_ess {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let step = (0.5 * (lo + hi)).max(1e-9 * rem);
    (beta + step).min(1.0)
}

/// Log density (up to additive constant) of the Gaussian prior `N(mu0, L0 * L0^T)`.
#[inline]
fn log_gaussian_prior(x: Vec6, mu0: Vec6, l_prior: &Mat6) -> f64 {
    let z = solve_lower_6(l_prior, vec6_sub(x, mu0));
    -0.5 * z.dot(z)
}

// ---------------------------------------------------------------------------
// Public API: Tempered Sequential Monte Carlo (SMC)
// ---------------------------------------------------------------------------

/// Tempered Sequential Monte Carlo (SMC) Bayesian orbit inversion.
///
/// Starts from the prior/broad particle cloud `initial_ensemble` at `initial_ensemble.epoch`
/// and adaptively anneals the astrometric likelihood inverse-temperature
/// `0 = beta_0 < beta_1 < ... < beta_T = 1` via bisection so that each transition maintains
/// `ESS(beta_next) = cfg.ess_ratio * N`.
///
/// At every stage:
/// 1. Accumulates the exact incremental log normalizing constant
///    `log Z += log((1/N) sum_i exp(-(beta_{t+1} - beta_t) * chi2_i / 2))`.
/// 2. Computes the weighted empirical 6x6 covariance and its Cholesky factor `L`.
/// 3. Resamples systematically and runs `cfg.mcmc_steps_per_stage` Rayon-parallel
///    covariance-adapted Metropolis-Hastings rejuvenation steps (covariance scaled by
///    `2.38^2 / 6` with between-stage scale adaptation).
///
/// `observers` supplies precomputed heliocentric observer states for `observations`;
/// `ephem` is accepted for API compatibility with ephemeris-backed callers.
pub fn smc_orbit_inversion<P, E>(
    initial_ensemble: &OrbitEnsemble,
    observations: &ObservationSet,
    observers: &[ObserverState],
    prop: &P,
    ephem: Option<&E>,
    cfg: &SmcConfig,
) -> Result<SmcResult>
where
    P: Propagator,
    E: PlanetaryEphemeris,
{
    let _ = ephem;

    if cfg.n_particles < 2 {
        return Err(StatOrbError::InvalidArgument(
            "smc_orbit_inversion: n_particles must be at least 2".into(),
        ));
    }
    if !cfg.ess_ratio.is_finite() || cfg.ess_ratio <= 0.0 || cfg.ess_ratio >= 1.0 {
        return Err(StatOrbError::InvalidArgument(
            "smc_orbit_inversion: ess_ratio must be in (0, 1)".into(),
        ));
    }
    if cfg.max_stages == 0 {
        return Err(StatOrbError::InvalidArgument(
            "smc_orbit_inversion: max_stages must be at least 1".into(),
        ));
    }
    if initial_ensemble.samples.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "smc_orbit_inversion: initial_ensemble has no samples".into(),
        ));
    }

    let active = prepare_active_obs(observations, observers)?;
    let epoch = initial_ensemble.epoch;
    let frame = match initial_ensemble.samples[0].orbit.elements {
        OrbitalElements::Cartesian(c) => c.frame,
        _ => Frame::Ecliptic,
    };

    // Convert initial ensemble to 6D Cartesian states in `frame` and fit empirical prior N(mu0, Sigma0).
    let mut init_states = Vec::with_capacity(initial_ensemble.samples.len());
    for s in &initial_ensemble.samples {
        let cart = s.orbit.to_cartesian(frame)?;
        init_states.push(cart.to_vec6());
    }
    let init_weights = normalized_ensemble_weights(initial_ensemble);
    let (prior_mean, prior_cov) = weighted_mean_and_cov(&init_states, &init_weights);
    let l_prior = regularized_cholesky_6(&prior_cov, 1e-12)?;

    let n = cfg.n_particles;
    let mut master_rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    // Initialize N equal-weight particles from the initial ensemble.
    let mut particles: Vec<Vec6> = if init_states.len() == n
        && init_weights
            .iter()
            .all(|&w| (w - 1.0 / n as f64).abs() < 1e-9)
    {
        init_states
    } else {
        let idxs = systematic_resample_indices(&init_weights, n, &mut master_rng);
        idxs.into_iter().map(|i| init_states[i]).collect()
    };

    // Evaluate initial chi2 and topocentric ranges in parallel.
    let eval0: Vec<(f64, f64, f64)> = particles
        .par_iter()
        .map(|&x| {
            evaluate_state_chi2(x, frame, epoch, &active, prop).unwrap_or((f64::INFINITY, 0.0, 0.0))
        })
        .collect();
    let mut chi2s: Vec<f64> = eval0.iter().map(|e| e.0).collect();
    let mut rhos: Vec<(f64, f64)> = eval0.iter().map(|e| (e.1, e.2)).collect();

    if !chi2s.iter().any(|c| c.is_finite()) {
        return Err(StatOrbError::ConvergenceFailure(
            "smc_orbit_inversion: no initial particle produced a finite astrometric chi2".into(),
        ));
    }

    let target_ess = (cfg.ess_ratio * n as f64).clamp(2.0, (n as f64 - 1e-6).max(2.0));
    let base_scale = 2.38 / 6.0_f64.sqrt();
    let mut proposal_scale = base_scale;

    let mut beta = 0.0_f64;
    let mut betas = vec![0.0];
    let mut log_evidence = 0.0_f64;
    let mut stage = 0usize;
    let mut total_trials = n;
    let mut total_mh_trials = 0usize;
    let mut total_mh_accepted = 0usize;

    while beta < 1.0 && stage < cfg.max_stages {
        let beta_next = if stage + 1 == cfg.max_stages {
            1.0
        } else {
            find_next_beta(beta, &chi2s, target_ess)
        };
        let delta_beta = beta_next - beta;

        // Incremental log-weights and exact incremental log normalizing constant.
        let log_w: Vec<f64> = chi2s
            .iter()
            .map(|&c| {
                if c.is_finite() {
                    -0.5 * delta_beta * c
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let lse = log_sum_exp(&log_w);
        if !lse.is_finite() {
            return Err(StatOrbError::ConvergenceFailure(
                "smc_orbit_inversion: all particle weights collapsed to zero".into(),
            ));
        }
        log_evidence += lse - (n as f64).ln();

        let weights: Vec<f64> = log_w
            .iter()
            .map(|&lw| {
                if lw.is_finite() {
                    (lw - lse).exp()
                } else {
                    0.0
                }
            })
            .collect();

        // Weighted empirical covariance Cholesky for MH rejuvenation proposal.
        let (_mean_t, cov_t) = weighted_mean_and_cov(&particles, &weights);
        let l_prop = regularized_cholesky_6(&cov_t, 1e-10).unwrap_or(l_prior);

        // Systematic resampling produces N equal-weight particles.
        let resampled_idx = systematic_resample_indices(&weights, n, &mut master_rng);
        let resampled_particles: Vec<(Vec6, f64, (f64, f64))> = resampled_idx
            .into_iter()
            .map(|i| (particles[i], chi2s[i], rhos[i]))
            .collect();

        // Rayon-parallel covariance-adapted Metropolis-Hastings rejuvenation at beta_next.
        if cfg.mcmc_steps_per_stage > 0 {
            let stage_seed = splitmix64(cfg.seed ^ ((stage as u64).wrapping_add(1) << 32));
            let steps = cfg.mcmc_steps_per_stage;
            let scale = proposal_scale;

            let moved: Vec<(Vec6, f64, (f64, f64), usize)> = resampled_particles
                .into_par_iter()
                .enumerate()
                .map(|(p_idx, (mut x, mut c2, mut rho_pair))| {
                    let p_seed = splitmix64(stage_seed ^ (p_idx as u64).wrapping_mul(0x517C_C1B7));
                    let mut rng = ChaCha8Rng::seed_from_u64(p_seed);
                    let mut log_pi =
                        log_gaussian_prior(x, prior_mean, &l_prior) - 0.5 * beta_next * c2;
                    let mut accepted = 0usize;

                    for _ in 0..steps {
                        let z = sample_normal_6(&mut rng);
                        let dx = vec6_scale(l_prop.mul_vec(z), scale);
                        let x_prop = vec6_add(x, dx);
                        if let Some((c2_prop, r1, r2)) =
                            evaluate_state_chi2(x_prop, frame, epoch, &active, prop)
                        {
                            let log_pi_prop = log_gaussian_prior(x_prop, prior_mean, &l_prior)
                                - 0.5 * beta_next * c2_prop;
                            let log_alpha = log_pi_prop - log_pi;
                            let u: f64 = rng.random::<f64>().max(1e-300);
                            if log_alpha >= 0.0 || u.ln() < log_alpha {
                                x = x_prop;
                                c2 = c2_prop;
                                rho_pair = (r1, r2);
                                log_pi = log_pi_prop;
                                accepted += 1;
                            }
                        }
                    }
                    (x, c2, rho_pair, accepted)
                })
                .collect();

            let mut stage_accepted = 0usize;
            particles.clear();
            chi2s.clear();
            rhos.clear();
            for (x, c2, rho_pair, acc) in moved {
                particles.push(x);
                chi2s.push(c2);
                rhos.push(rho_pair);
                stage_accepted += acc;
            }
            let stage_trials = n * steps;
            total_trials += stage_trials;
            total_mh_trials += stage_trials;
            total_mh_accepted += stage_accepted;

            // Gentle between-stage proposal scale adaptation targeting ~23.4% 6D RWMH acceptance.
            let acc_rate = stage_accepted as f64 / stage_trials.max(1) as f64;
            let ratio = (acc_rate / 0.234).clamp(0.4, 2.0);
            proposal_scale =
                (proposal_scale * ratio.sqrt()).clamp(0.1 * base_scale, 3.0 * base_scale);
        } else {
            particles.clear();
            chi2s.clear();
            rhos.clear();
            for (x, c2, rho_pair) in resampled_particles {
                particles.push(x);
                chi2s.push(c2);
                rhos.push(rho_pair);
            }
        }

        beta = beta_next;
        betas.push(beta);
        stage += 1;
    }

    let uniform_w = 1.0 / n as f64;
    let mut best_chi2 = f64::INFINITY;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        if chi2s[i] < best_chi2 {
            best_chi2 = chi2s[i];
        }
        let cart = CartesianElements::from_vec6(particles[i], frame);
        let orbit = Orbit::new(
            format!("{}_smc_{i}", observations.designation),
            epoch,
            OrbitalElements::Cartesian(cart),
        );
        samples.push(SampleOrbit {
            orbit,
            chi2: chi2s[i],
            weight: uniform_w,
            rho1_au: rhos[i].0,
            rho2_au: rhos[i].1,
        });
    }

    let sum_w2: f64 = samples.iter().map(|s| s.weight * s.weight).sum();
    let final_ess = if sum_w2 > 0.0 { 1.0 / sum_w2 } else { 0.0 };
    let acceptance_rate = if total_mh_trials > 0 {
        total_mh_accepted as f64 / total_mh_trials as f64
    } else {
        1.0
    };

    Ok(SmcResult {
        ensemble: OrbitEnsemble {
            designation: observations.designation.clone(),
            epoch,
            samples,
            best_chi2,
            n_trials: total_trials,
            acceptance_rate,
        },
        log_evidence,
        n_stages: stage,
        betas,
        final_ess,
    })
}

// ---------------------------------------------------------------------------
// Public API: Cholesky-Preconditioned Hamiltonian Monte Carlo (HMC)
// ---------------------------------------------------------------------------

struct HmcContext<'a, P: Propagator> {
    x0: Vec6,
    l_prec: Mat6,
    l_prec_t: Mat6,
    frame: Frame,
    epoch: Epoch,
    active: &'a [ActiveObs<'a>],
    prop: &'a P,
}

/// Evaluate potential energy `U(z) = 0.5 * chi2(x0 + L*z)` and its exact whitened gradient
/// `grad_z U(z) = L^T * grad_x U(x)` using [`predict_sky_and_jacobian`].
fn hmc_potential_and_grad<P: Propagator>(z: Vec6, ctx: &HmcContext<'_, P>) -> Option<(f64, Vec6)> {
    let x = vec6_add(ctx.x0, ctx.l_prec.mul_vec(z));
    let state = CartesianElements::from_vec6(x, ctx.frame);

    let mut chi2 = 0.0;
    let mut grad_x = [0.0; 6];
    for a in ctx.active {
        let (ra, dec, h) =
            predict_sky_and_jacobian(&state, ctx.epoch, a.obs.epoch, a.observer, ctx.prop, true)
                .ok()?;
        if !ra.is_finite() || !dec.is_finite() {
            return None;
        }
        let d_ra = wrap_pi(a.obs.ra_rad - ra);
        let r = [d_ra * dec.cos(), a.obs.dec_rad - dec];
        chi2 += quad2(&a.weight, &r);

        // Exact derivative of residual r = [(ra_obs - ra)*cos(dec), dec_obs - dec]:
        //   d r_0 / d x_j = -h[0][j] - d_ra * sin(dec) * h[1][j]
        //   d r_1 / d x_j = -h[1][j]
        // Gradient of U = 0.5 * sum r^T W r:
        //   d U / d x_j = sum_k (d r_k / d x_j) * (W r)_k.
        let wr0 = a.weight[0][0] * r[0] + a.weight[0][1] * r[1];
        let wr1 = a.weight[1][0] * r[0] + a.weight[1][1] * r[1];
        let sin_dec = dec.sin();
        for j in 0..6 {
            let dr0 = -h[0][j] - d_ra * sin_dec * h[1][j];
            let dr1 = -h[1][j];
            grad_x[j] += dr0 * wr0 + dr1 * wr1;
        }
    }

    if !chi2.is_finite() || grad_x.iter().any(|g| !g.is_finite()) {
        return None;
    }

    let grad_z = ctx.l_prec_t.mul_vec(Vec6(grad_x));
    if grad_z.0.iter().any(|g| !g.is_finite()) {
        return None;
    }
    Some((0.5 * chi2, grad_z))
}

/// Geyer's initial positive sequence (IPS) effective sample size estimator for a 1D chain.
fn ess_1d_ips(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 4 {
        return n as f64;
    }
    let nf = n as f64;
    let mean = series.iter().sum::<f64>() / nf;
    let var = series
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / nf;
    if !var.is_finite() || var <= 1e-300 {
        return 1.0;
    }

    let max_lag = (n / 2).min(500);
    let acf = |lag: usize| -> f64 {
        let mut s = 0.0;
        for t in 0..(n - lag) {
            s += (series[t] - mean) * (series[t + lag] - mean);
        }
        s / (nf * var)
    };

    let mut sum_rho = 0.0;
    let mut k = 1usize;
    while k < max_lag {
        let rho_odd = acf(k);
        let rho_even = acf(k + 1);
        let pair_sum = rho_odd + rho_even;
        if pair_sum <= 0.0 {
            break;
        }
        sum_rho += pair_sum;
        k += 2;
    }
    let tau = (1.0 + 2.0 * sum_rho).max(1.0);
    (nf / tau).clamp(1.0, nf)
}

/// Minimum Effective Sample Size across all 6 Cartesian coordinates of an HMC chain.
fn min_ess_6d(chain: &[Vec6]) -> f64 {
    let mut ess_min = f64::INFINITY;
    let mut buf = Vec::with_capacity(chain.len());
    for d in 0..6 {
        buf.clear();
        buf.extend(chain.iter().map(|v| v.0[d]));
        let ess = ess_1d_ips(&buf);
        if ess < ess_min {
            ess_min = ess;
        }
    }
    if ess_min.is_finite() {
        ess_min
    } else {
        0.0
    }
}

/// Cholesky-preconditioned Hamiltonian Monte Carlo (HMC) Bayesian orbit sampler.
///
/// Preconditions the 6D Cartesian state space using the Cholesky factor `L` of `init_cov`
/// (`M^{-1} = L L^T`), transforming to whitened coordinates `z = L^{-1}(x - x_0)` where
/// the local posterior is approximately isotropic `N(0, I_6)`.
///
/// Uses exact log-posterior gradients via [`crate::lsq::predict_sky_and_jacobian`],
/// symplectic leapfrog integration (`cfg.n_leapfrog` steps per trajectory), and Nesterov
/// dual averaging (Hoffman & Gelman 2014) during `cfg.n_warmup` warmup iterations to adapt
/// the leapfrog step size to `cfg.target_accept`.
#[allow(clippy::too_many_arguments)]
pub fn hmc_orbit_sampler<P, E>(
    init_state: &CartesianElements,
    init_cov: &Mat6,
    epoch: Epoch,
    observations: &ObservationSet,
    observers: &[ObserverState],
    prop: &P,
    ephem: Option<&E>,
    cfg: &HmcConfig,
) -> Result<HmcResult>
where
    P: Propagator,
    E: PlanetaryEphemeris,
{
    let _ = ephem;

    if cfg.n_samples == 0 {
        return Err(StatOrbError::InvalidArgument(
            "hmc_orbit_sampler: n_samples must be at least 1".into(),
        ));
    }
    if cfg.n_leapfrog == 0 {
        return Err(StatOrbError::InvalidArgument(
            "hmc_orbit_sampler: n_leapfrog must be at least 1".into(),
        ));
    }
    if !cfg.step_size.is_finite() || cfg.step_size <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "hmc_orbit_sampler: step_size must be finite and positive".into(),
        ));
    }
    if !cfg.target_accept.is_finite() || cfg.target_accept <= 0.0 || cfg.target_accept >= 1.0 {
        return Err(StatOrbError::InvalidArgument(
            "hmc_orbit_sampler: target_accept must be in (0, 1)".into(),
        ));
    }

    let active = prepare_active_obs(observations, observers)?;
    let l_prec = regularized_cholesky_6(init_cov, 1e-12)?;
    let x0 = init_state.to_vec6();
    let frame = init_state.frame;
    let hmc_ctx = HmcContext {
        x0,
        l_prec,
        l_prec_t: l_prec.transpose(),
        frame,
        epoch,
        active: &active,
        prop,
    };

    let mut z = Vec6::ZERO;
    let (mut u_cur, mut grad_cur) = hmc_potential_and_grad(z, &hmc_ctx).ok_or_else(|| {
        StatOrbError::ConvergenceFailure(
            "hmc_orbit_sampler: initial state failed astrometric gradient evaluation".into(),
        )
    })?;

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    // Nesterov dual-averaging state (Hoffman & Gelman 2014, Algorithm 5).
    let mut eps = cfg.step_size;
    let mu = (10.0 * eps).ln();
    let mut log_eps_bar = 0.0_f64;
    let mut h_bar = 0.0_f64;
    const GAMMA: f64 = 0.05;
    const T0: f64 = 10.0;
    const KAPPA: f64 = 0.75;

    let mut adapted_step_size = cfg.step_size;
    let total_iters = cfg.n_warmup + cfg.n_samples;
    let mut chain_states: Vec<Vec6> = Vec::with_capacity(cfg.n_samples);
    let mut chain_chi2: Vec<f64> = Vec::with_capacity(cfg.n_samples);
    let mut n_accepted = 0usize;

    for iter in 0..total_iters {
        let is_warmup = iter < cfg.n_warmup;
        let p0 = sample_normal_6(&mut rng);
        let k0 = 0.5 * p0.dot(p0);

        // Jitter step size slightly during sampling (Neal 2011) to avoid periodic
        // harmonic-oscillator resonances while preserving exact detailed balance.
        let eps_traj = if is_warmup {
            eps
        } else {
            adapted_step_size * rng.random_range(0.85..=1.15)
        };

        // Symplectic leapfrog integration in whitened coordinates.
        let mut z_prop = z;
        let mut p_prop = vec6_sub(p0, vec6_scale(grad_cur, 0.5 * eps_traj));
        let mut u_prop = u_cur;
        let mut grad_prop = grad_cur;
        let mut diverged = false;

        for step in 0..cfg.n_leapfrog {
            z_prop = vec6_add(z_prop, vec6_scale(p_prop, eps_traj));
            let Some((u_next, g_next)) = hmc_potential_and_grad(z_prop, &hmc_ctx) else {
                diverged = true;
                break;
            };
            u_prop = u_next;
            grad_prop = g_next;
            if step + 1 < cfg.n_leapfrog {
                p_prop = vec6_sub(p_prop, vec6_scale(grad_prop, eps_traj));
            } else {
                p_prop = vec6_sub(p_prop, vec6_scale(grad_prop, 0.5 * eps_traj));
            }
        }

        let alpha = if diverged {
            0.0
        } else {
            let k_prop = 0.5 * p_prop.dot(p_prop);
            let delta_h = (u_prop + k_prop) - (u_cur + k0);
            if delta_h.is_finite() {
                (-delta_h).exp().min(1.0)
            } else {
                0.0
            }
        };

        let accepted = !diverged && rng.random::<f64>() < alpha;
        if accepted {
            z = z_prop;
            u_cur = u_prop;
            grad_cur = grad_prop;
        }

        if is_warmup {
            let m = (iter + 1) as f64;
            let w = 1.0 / (m + T0);
            h_bar = (1.0 - w) * h_bar + w * (cfg.target_accept - alpha);
            let log_eps = (mu - (m.sqrt() / GAMMA) * h_bar).clamp(1e-5_f64.ln(), 10.0_f64.ln());
            let m_neg_kappa = m.powf(-KAPPA);
            log_eps_bar = m_neg_kappa * log_eps + (1.0 - m_neg_kappa) * log_eps_bar;
            eps = log_eps.exp();
            if iter + 1 == cfg.n_warmup {
                adapted_step_size = log_eps_bar.exp().clamp(1e-5, 10.0);
            }
        } else {
            if accepted {
                n_accepted += 1;
            }
            let x_cur = vec6_add(x0, l_prec.mul_vec(z));
            chain_states.push(x_cur);
            chain_chi2.push(2.0 * u_cur);
        }
    }

    let ess_min = min_ess_6d(&chain_states);
    let acceptance_rate = n_accepted as f64 / cfg.n_samples as f64;

    // Compute topocentric endpoint ranges for SampleOrbit metadata in parallel.
    let first_obs = &active[0];
    let last_obs = &active[active.len() - 1];
    let rhos: Vec<(f64, f64)> = chain_states
        .par_iter()
        .map(|&x| {
            let st = CartesianElements::from_vec6(x, frame);
            let r1 = predict_sky_with_range(
                &st,
                epoch,
                first_obs.obs.epoch,
                first_obs.observer,
                prop,
                true,
            )
            .map(|t| t.2)
            .unwrap_or(0.0);
            let r2 = predict_sky_with_range(
                &st,
                epoch,
                last_obs.obs.epoch,
                last_obs.observer,
                prop,
                true,
            )
            .map(|t| t.2)
            .unwrap_or(0.0);
            (r1, r2)
        })
        .collect();

    let weight = 1.0 / cfg.n_samples as f64;
    let mut best_chi2 = f64::INFINITY;
    let mut samples = Vec::with_capacity(cfg.n_samples);
    for i in 0..cfg.n_samples {
        let c2 = chain_chi2[i];
        if c2 < best_chi2 {
            best_chi2 = c2;
        }
        let cart = CartesianElements::from_vec6(chain_states[i], frame);
        let orbit = Orbit::new(
            format!("{}_hmc_{i}", observations.designation),
            epoch,
            OrbitalElements::Cartesian(cart),
        );
        samples.push(SampleOrbit {
            orbit,
            chi2: c2,
            weight,
            rho1_au: rhos[i].0,
            rho2_au: rhos[i].1,
        });
    }

    Ok(HmcResult {
        ensemble: OrbitEnsemble {
            designation: observations.designation.clone(),
            epoch,
            samples,
            best_chi2,
            n_trials: total_iters,
            acceptance_rate,
        },
        acceptance_rate,
        adapted_step_size,
        ess_min,
    })
}
