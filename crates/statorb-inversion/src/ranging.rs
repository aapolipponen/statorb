//! Statistical orbital ranging (Virtanen et al. 2001; Muinonen et al. 2001;
//! Oszkiewicz et al. 2009) for short-arc orbit inversion.
//!
//! Orbits are parameterized by the topocentric ranges and sky positions of two
//! observations, P = (rho1, rho2, d_alpha1 cos d1, d_delta1, d_alpha2 cos d2, d_delta2).
//! Each P maps to a heliocentric orbit through a two-point boundary value
//! problem (Gauss continued fraction, falling back to Izzo, optionally refined by
//! N-body shooting). The orbit is scored by chi^2 against all active observations.
//!
//! * `MonteCarlo`: independent sampling with importance weights.
//! * `Automatic`: repeated Monte Carlo, tightening the range bounds around the
//!   accepted samples at each iteration.
//! * `Stepwise`: starts from the generating pair and adds observations stage by
//!   stage, tightening range bounds as the arc fills in.
//! * `Mcmc`: adaptive Metropolis-Hastings in P space targeting exp(-chi^2/2) x prior.
//! * `RandomWalk`: random-walk ranging: Metropolis-Hastings on the region
//!   Delta chi^2 <= `dchi2_max`, samples weighted by exp(-Delta chi^2 / 2).
//!
//! All parallel work is split into fixed chunks with their own `ChaCha8Rng`
//! streams, so results are identical for a given seed whatever the thread count.

use crate::lsq::{observation_weight, predict_sky, quad2, sky_residual, unit_vector_from_radec};
use crate::twopoint::{
    solve_lambert_continued_fraction, solve_lambert_izzo, solve_two_point_nbody_in_frame,
};
use crate::{OrbitEnsemble, SampleOrbit};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::constants::{GM_SUN, INV_C_DAY_AU};
use statorb_core::{
    CartesianElements, Epoch, Frame, Mat6, Orbit, OrbitalElements, Result, StatOrbError, Vec3,
};
use statorb_dynamics::Propagator;
use statorb_ephem::ObserverState;
use statorb_io::ObservationSet;

/// Sampling strategy of [`statistical_ranging`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RangingMethod {
    MonteCarlo,
    Automatic,
    Stepwise,
    Mcmc,
    RandomWalk,
}

/// Hard bounds on the orbit (osculating heliocentric two-body elements) and the
/// optional Jacobian regularization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PriorConfig {
    pub a_min: f64,
    pub a_max: f64,
    pub q_min: f64,
    pub q_max: f64,
    pub big_q_min: f64,
    pub big_q_max: f64,
    pub e_max: f64,
    pub rho_min: f64,
    pub rho_max: f64,
    /// Multiply weights by |det J|^(1/2), J = d(x)/d(P) the volume element of the
    /// (rho1, rho2, alpha1, delta1, alpha2, delta2) -> Cartesian state mapping.
    pub use_jeffreys_prior: bool,
}

impl Default for PriorConfig {
    fn default() -> Self {
        Self {
            a_min: 0.0,
            a_max: f64::INFINITY,
            q_min: 0.0,
            q_max: f64::INFINITY,
            big_q_min: 0.0,
            big_q_max: f64::INFINITY,
            e_max: f64::INFINITY,
            rho_min: 0.0,
            rho_max: f64::INFINITY,
            use_jeffreys_prior: false,
        }
    }
}

impl PriorConfig {
    /// True when the heliocentric state satisfies all element bounds.
    pub fn accepts(&self, r: Vec3, v: Vec3, mu: f64) -> bool {
        let rn = r.norm();
        let h = r.cross(v);
        let e_vec = (r * (v.norm_sq() - mu / rn) - v * r.dot(v)) / mu;
        let e = e_vec.norm();
        if !e.is_finite() || e > self.e_max {
            return false;
        }
        let q = h.norm_sq() / mu / (1.0 + e);
        if q < self.q_min || q > self.q_max {
            return false;
        }
        if e < 1.0 {
            let a = 1.0 / (2.0 / rn - v.norm_sq() / mu);
            let big_q = a * (1.0 + e);
            a >= self.a_min && a <= self.a_max && big_q >= self.big_q_min && big_q <= self.big_q_max
        } else {
            self.big_q_max.is_infinite()
        }
    }
}

/// Configuration of [`statistical_ranging`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RangingConfig {
    pub method: RangingMethod,
    pub n_samples: usize,
    pub max_trials: usize,
    /// Number of bound-tightening iterations (Automatic) or stages (Stepwise).
    pub n_iterations: usize,
    /// Bounds of the topocentric range of the first generating observation (AU).
    pub rho1_bounds: (f64, f64),
    /// Bounds of rho2 - rho1 (AU); `None` derives +-(0.05 AU/day * dt + 0.01 AU).
    pub rho2_rel_bounds: Option<(f64, f64)>,
    pub dchi2_max: f64,
    /// Angular deviates are truncated at (Gaussian) or spread over (uniform) this many sigmas.
    pub gen_sigma_mult: f64,
    pub gaussian_deviates: bool,
    pub use_nbody_shooting: bool,
    pub seed: u64,
    pub prior: PriorConfig,
    /// Indices of the generating observation pair (default: first and last active).
    pub pair_indices: Option<(usize, usize)>,
    pub light_time_correction: bool,
    /// MCMC / random-walk: burn-in steps per chain.
    pub mcmc_burn_in: usize,
    /// MCMC / random-walk: keep every `mcmc_thin`-th state.
    pub mcmc_thin: usize,
    /// MCMC / random-walk: number of independent (parallel) chains.
    pub mcmc_chains: usize,
}

impl Default for RangingConfig {
    fn default() -> Self {
        Self {
            method: RangingMethod::Automatic,
            n_samples: 2000,
            max_trials: 200_000,
            n_iterations: 3,
            rho1_bounds: (0.001, 100.0),
            rho2_rel_bounds: None,
            dchi2_max: 30.0,
            gen_sigma_mult: 4.0,
            gaussian_deviates: true,
            use_nbody_shooting: false,
            seed: 0x005E_ED0F_0A2B,
            prior: PriorConfig::default(),
            pair_indices: None,
            light_time_correction: true,
            mcmc_burn_in: 1000,
            mcmc_thin: 5,
            mcmc_chains: 4,
        }
    }
}

const CHUNK: usize = 256;
const CHUNKS_PER_ROUND: usize = 16;

#[derive(Debug, Clone, Copy)]
struct Bounds {
    rho1: (f64, f64),
    drho: (f64, f64),
}

#[derive(Debug, Clone)]
struct Cand {
    p: [f64; 6],
    chi2: f64,
    state: CartesianElements,
    epoch: Epoch,
}

struct PairObs {
    t: Epoch,
    ra: f64,
    dec: f64,
    obs_pos: Vec3,
    sun_vel: Vec3,
    chol: [[f64; 2]; 2],
    weight: [[f64; 2]; 2],
}

struct Ctx<'a> {
    obs_set: &'a ObservationSet,
    observers: &'a [ObserverState],
    weights: Vec<[[f64; 2]; 2]>,
    prop: &'a dyn Propagator,
    cfg: &'a RangingConfig,
    pair: [PairObs; 2],
}

impl<'a> Ctx<'a> {
    /// Map P to the equatorial heliocentric state at the emission epoch of observation 1.
    fn map(&self, p: &[f64; 6]) -> Result<(CartesianElements, Epoch)> {
        let mut r = [Vec3::ZERO; 2];
        let mut t = [Epoch::J2000; 2];
        for k in 0..2 {
            let po = &self.pair[k];
            let rho = p[k];
            if !rho.is_finite() || rho <= 0.0 {
                return Err(StatOrbError::InvalidArgument("non-positive range".into()));
            }
            let dec = po.dec + p[3 + 2 * k];
            let ra = po.ra + p[2 + 2 * k] / po.dec.cos();
            let lt = if self.cfg.light_time_correction {
                rho * INV_C_DAY_AU
            } else {
                0.0
            };
            // Forward model: rho_vec = r_helio(t_emit) - lt * sun_vel - obs_pos
            // Invert for r_helio(t_emit): obs_pos + u * rho + lt * sun_vel
            r[k] = po.obs_pos + unit_vector_from_radec(ra, dec) * rho + po.sun_vel * lt;
            t[k] = if self.cfg.light_time_correction {
                po.t.add_days(-lt)
            } else {
                po.t
            };
        }
        let dt = t[1].sub_days(t[0]);
        if dt.abs() < 1e-9 {
            return Err(StatOrbError::InvalidArgument(
                "generating observations are simultaneous".into(),
            ));
        }
        // ensure forward time order for the BVP
        let (ra, rb, ta, tb, fwd) = if dt > 0.0 {
            (r[0], r[1], t[0], t[1], true)
        } else {
            (r[1], r[0], t[1], t[0], false)
        };
        let dtf = dt.abs();
        let (mut va, mut vb) = match solve_lambert_continued_fraction(ra, rb, dtf, GM_SUN) {
            Ok(v) => v,
            Err(_) => {
                let prograde = ra.cross(rb).z() >= 0.0;
                solve_lambert_izzo(ra, rb, dtf, GM_SUN, prograde, 0)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| {
                        StatOrbError::ConvergenceFailure("Izzo Lambert: no solution".into())
                    })?
            }
        };
        if self.cfg.use_nbody_shooting {
            va = solve_two_point_nbody_in_frame(ra, rb, ta, tb, self.prop, va, Frame::Equatorial)?;
            vb = self
                .prop
                .propagate_state(&CartesianElements::new(ra, va, Frame::Equatorial), ta, tb)?
                .vel;
        }
        if fwd {
            Ok((CartesianElements::new(ra, va, Frame::Equatorial), ta))
        } else {
            Ok((CartesianElements::new(rb, vb, Frame::Equatorial), tb))
        }
    }

    fn prior_ok(&self, p: &[f64; 6], st: &CartesianElements) -> bool {
        let pr = &self.cfg.prior;
        p[0] >= pr.rho_min
            && p[0] <= pr.rho_max
            && p[1] >= pr.rho_min
            && p[1] <= pr.rho_max
            && pr.accepts(st.pos, st.vel, GM_SUN)
    }

    fn chi2(&self, st: &CartesianElements, ep: Epoch, idx: &[usize]) -> Result<f64> {
        let mut c = 0.0;
        for &i in idx {
            let o = &self.obs_set.observations[i];
            let (ra, dec) = predict_sky(
                st,
                ep,
                o.epoch,
                &self.observers[i],
                self.prop,
                self.cfg.light_time_correction,
            )?;
            c += quad2(&self.weights[i], &sky_residual(o, ra, dec));
        }
        Ok(c)
    }

    /// Map + prior + chi^2. `None` when the trial is invalid or outside the prior.
    fn eval(&self, p: &[f64; 6], idx: &[usize]) -> Option<Cand> {
        let (state, epoch) = self.map(p).ok()?;
        if !self.prior_ok(p, &state) {
            return None;
        }
        let chi2 = self.chi2(&state, epoch, idx).ok()?;
        chi2.is_finite().then_some(Cand {
            p: *p,
            chi2,
            state,
            epoch,
        })
    }

    /// 1/2 d^T W d of the generating deviates (minus log of their Gaussian density).
    fn deviate_neg_log_q(&self, p: &[f64; 6]) -> f64 {
        (0..2)
            .map(|k| 0.5 * quad2(&self.pair[k].weight, &[p[2 + 2 * k], p[3 + 2 * k]]))
            .sum()
    }

    /// 1/2 ln |det dx/dP| by central differences of the mapping.
    fn half_log_det_jacobian(&self, p: &[f64; 6]) -> Option<f64> {
        let mut j = Mat6::ZERO;
        for c in 0..6 {
            let h = if c < 2 { 1e-7 * p[c].max(1e-3) } else { 1e-9 };
            let mut pp = *p;
            let mut pm = *p;
            pp[c] += h;
            pm[c] -= h;
            let (sp, _) = self.map(&pp).ok()?;
            let (sm, _) = self.map(&pm).ok()?;
            let (xp, xm) = (sp.to_vec6(), sm.to_vec6());
            for r in 0..6 {
                j.0[r][c] = (xp.0[r] - xm.0[r]) / (2.0 * h);
            }
        }
        let d = j.determinant().abs();
        (d > 0.0 && d.is_finite()).then(|| 0.5 * d.ln())
    }

    fn draw(&self, rng: &mut ChaCha8Rng, b: &Bounds) -> [f64; 6] {
        let rho1 = b.rho1.0 + (b.rho1.1 - b.rho1.0) * rng.random::<f64>();
        let rho2 = rho1 + b.drho.0 + (b.drho.1 - b.drho.0) * rng.random::<f64>();
        let m = self.cfg.gen_sigma_mult;
        let mut p = [rho1, rho2, 0.0, 0.0, 0.0, 0.0];
        for k in 0..2 {
            let z: [f64; 2] = std::array::from_fn(|_| {
                if self.cfg.gaussian_deviates {
                    loop {
                        let g = gauss(rng);
                        if g.abs() <= m {
                            break g;
                        }
                    }
                } else {
                    m * (2.0 * rng.random::<f64>() - 1.0)
                }
            });
            let l = &self.pair[k].chol;
            p[2 + 2 * k] = l[0][0] * z[0];
            p[3 + 2 * k] = l[1][0] * z[0] + l[1][1] * z[1];
        }
        p
    }

    /// One Monte Carlo stage. Returns accepted candidates (chi2 <= min + dchi2_max),
    /// number of trials, and the minimum chi2.
    fn mc_stage(
        &self,
        b: &Bounds,
        idx: &[usize],
        budget: usize,
        want: usize,
        seed: u64,
    ) -> (Vec<Cand>, usize, f64) {
        let mut cands: Vec<Cand> = Vec::new();
        let mut trials = 0usize;
        let mut chi2_min = f64::INFINITY;
        let mut round = 0u64;
        while trials < budget.max(1) {
            let n_chunks =
                ((budget - trials.min(budget)).div_ceil(CHUNK)).clamp(1, CHUNKS_PER_ROUND);
            let thresh = chi2_min + self.cfg.dchi2_max;
            let results: Vec<Vec<Cand>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    rng.set_stream(round * CHUNKS_PER_ROUND as u64 + c as u64);
                    let mut out = Vec::new();
                    for _ in 0..CHUNK {
                        let p = self.draw(&mut rng, b);
                        if let Some(cand) = self.eval(&p, idx) {
                            if cand.chi2 <= thresh {
                                out.push(cand);
                            }
                        }
                    }
                    out
                })
                .collect();
            trials += n_chunks * CHUNK;
            round += 1;
            for v in results {
                for c in v {
                    chi2_min = chi2_min.min(c.chi2);
                    cands.push(c);
                }
            }
            let lim = chi2_min + self.cfg.dchi2_max;
            cands.retain(|c| c.chi2 <= lim);
            if cands.len() >= want {
                break;
            }
        }
        (cands, trials, chi2_min)
    }
}

fn gauss(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-300);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn tighten(cands: &[Cand], prev: &Bounds, outer: &Bounds) -> Bounds {
    if cands.is_empty() {
        return *prev;
    }
    let (mut r_lo, mut r_hi, mut d_lo, mut d_hi) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for c in cands {
        r_lo = r_lo.min(c.p[0]);
        r_hi = r_hi.max(c.p[0]);
        let d = c.p[1] - c.p[0];
        d_lo = d_lo.min(d);
        d_hi = d_hi.max(d);
    }
    let mr = 0.25 * (r_hi - r_lo) + 1e-4 * r_hi.max(1e-3);
    let md = 0.25 * (d_hi - d_lo) + 1e-6 + 1e-4 * r_hi.max(1e-3);
    Bounds {
        rho1: ((r_lo - mr).max(outer.rho1.0), (r_hi + mr).min(outer.rho1.1)),
        drho: ((d_lo - md).max(outer.drho.0), (d_hi + md).min(outer.drho.1)),
    }
}

fn mix_seed(seed: u64, stage: u64) -> u64 {
    let mut z = seed ^ stage.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Statistical orbital ranging. `observers[i]` is the observer state of
/// `obs_set.observations[i]`. Samples are returned as equatorial Cartesian
/// orbits at `target_epoch` with normalized weights.
pub fn statistical_ranging(
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    target_epoch: Epoch,
    prop: &dyn Propagator,
    config: &RangingConfig,
) -> Result<OrbitEnsemble> {
    let obs = &obs_set.observations;
    if observers.len() != obs.len() {
        return Err(StatOrbError::InvalidArgument(format!(
            "statistical_ranging: {} observations but {} observer states",
            obs.len(),
            observers.len()
        )));
    }
    if config.n_samples == 0 {
        return Err(StatOrbError::InvalidArgument(
            "n_samples must be positive".into(),
        ));
    }
    let active: Vec<usize> = (0..obs.len()).filter(|&i| obs[i].active).collect();
    let (first_active, last_active) = match (active.first(), active.last()) {
        (Some(&f), Some(&l)) if active.len() >= 2 => (f, l),
        _ => {
            return Err(StatOrbError::InsufficientData(
                "ranging needs at least two active observations".into(),
            ));
        }
    };
    let (i1, i2) = config.pair_indices.unwrap_or((first_active, last_active));
    if i1 >= obs.len() || i2 >= obs.len() || i1 == i2 {
        return Err(StatOrbError::InvalidArgument(
            "invalid generating pair indices".into(),
        ));
    }
    let weights: Vec<[[f64; 2]; 2]> = obs.iter().map(observation_weight).collect::<Result<_>>()?;
    let mk_pair = |i: usize| -> PairObs {
        let o = &obs[i];
        let (sa, sd, c) = (o.sigma_ra_rad, o.sigma_dec_rad, o.corr_ra_dec);
        PairObs {
            t: o.epoch,
            ra: o.ra_rad,
            dec: o.dec_rad,
            obs_pos: Frame::rotate_vec3(
                observers[i].pos_helio,
                observers[i].frame,
                Frame::Equatorial,
            ),
            sun_vel: Frame::rotate_vec3(
                observers[i].sun_bary_vel,
                observers[i].frame,
                Frame::Equatorial,
            ),
            chol: [[sa, 0.0], [c * sd, sd * (1.0 - c * c).sqrt()]],
            weight: weights[i],
        }
    };
    let ctx = Ctx {
        obs_set,
        observers,
        weights: weights.clone(),
        prop,
        cfg: config,
        pair: [mk_pair(i1), mk_pair(i2)],
    };
    let dt_pair = obs[i2].epoch.sub_days(obs[i1].epoch).abs();
    let outer = Bounds {
        rho1: (
            config.rho1_bounds.0.max(config.prior.rho_min).max(1e-6),
            config.rho1_bounds.1.min(config.prior.rho_max),
        ),
        drho: config.rho2_rel_bounds.unwrap_or({
            let w = 0.05 * dt_pair + 0.01;
            (-w, w)
        }),
    };
    if !outer.rho1.0.is_finite()
        || !outer.rho1.1.is_finite()
        || outer.rho1.1 <= outer.rho1.0
        || !outer.drho.0.is_finite()
        || !outer.drho.1.is_finite()
        || outer.drho.1 < outer.drho.0
    {
        return Err(StatOrbError::InvalidArgument("empty range bounds".into()));
    }

    match config.method {
        RangingMethod::MonteCarlo | RangingMethod::Automatic | RangingMethod::Stepwise => {
            // build stages: (observation subset, budget)
            let mut stages: Vec<Vec<usize>> = Vec::new();
            match config.method {
                RangingMethod::MonteCarlo => stages.push(active.clone()),
                RangingMethod::Automatic => {
                    for _ in 0..config.n_iterations.max(1) {
                        stages.push(active.clone());
                    }
                }
                _ => {
                    let others: Vec<usize> = active
                        .iter()
                        .copied()
                        .filter(|&i| i != i1 && i != i2)
                        .collect();
                    let n_st = config.n_iterations.max(1).min(others.len() + 1);
                    for s in 0..n_st {
                        let take = if n_st == 1 {
                            others.len()
                        } else {
                            others.len() * s / (n_st - 1)
                        };
                        let mut idx = vec![i1, i2];
                        // add observations nearest in time to the generating pair first
                        let mut ord = others.clone();
                        let t1 = obs[i1].epoch;
                        let t2 = obs[i2].epoch;
                        ord.sort_by(|&a, &b| {
                            let da = obs[a]
                                .epoch
                                .sub_days(t1)
                                .abs()
                                .min(obs[a].epoch.sub_days(t2).abs());
                            let db = obs[b]
                                .epoch
                                .sub_days(t1)
                                .abs()
                                .min(obs[b].epoch.sub_days(t2).abs());
                            da.total_cmp(&db)
                        });
                        idx.extend(ord.into_iter().take(take));
                        idx.sort_unstable();
                        stages.push(idx);
                    }
                    if stages.last().map(|s| s.len()) != Some(active.len().max(2)) {
                        stages.push(active.clone());
                    }
                }
            }
            let budget = (config.max_trials / stages.len()).max(CHUNK);
            let mut bounds = outer;
            let mut total_trials = 0;
            let mut last = (Vec::new(), f64::INFINITY);
            for (s, idx) in stages.iter().enumerate() {
                let (cands, trials, chi2_min) = ctx.mc_stage(
                    &bounds,
                    idx,
                    budget,
                    config.n_samples,
                    mix_seed(config.seed, s as u64),
                );
                total_trials += trials;
                if !cands.is_empty() {
                    bounds = tighten(&cands, &bounds, &outer);
                }
                last = (cands, chi2_min);
            }
            let (mut cands, chi2_min) = last;
            if cands.is_empty() {
                return Err(StatOrbError::ConvergenceFailure(format!(
                    "statistical ranging: no acceptable orbits in {total_trials} trials"
                )));
            }
            cands.truncate(config.n_samples);
            let n_acc = cands.len();
            let logw: Vec<f64> = cands
                .par_iter()
                .map(|c| {
                    let mut lw = -0.5 * (c.chi2 - chi2_min);
                    if config.gaussian_deviates {
                        lw += ctx.deviate_neg_log_q(&c.p);
                    }
                    if config.prior.use_jeffreys_prior {
                        lw += ctx.half_log_det_jacobian(&c.p).unwrap_or(f64::NEG_INFINITY);
                    }
                    lw
                })
                .collect();
            finish(
                &ctx,
                obs_set,
                target_epoch,
                cands,
                logw,
                total_trials,
                n_acc,
            )
        }
        RangingMethod::Mcmc | RangingMethod::RandomWalk => {
            run_mcmc(&ctx, &active, &outer, target_epoch)
        }
    }
}

fn finish(
    ctx: &Ctx,
    obs_set: &ObservationSet,
    target_epoch: Epoch,
    cands: Vec<Cand>,
    logw: Vec<f64>,
    n_trials: usize,
    n_accepted: usize,
) -> Result<OrbitEnsemble> {
    let max_lw = logw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return Err(StatOrbError::ConvergenceFailure(
            "statistical ranging: all sample weights vanish".into(),
        ));
    }
    let w: Vec<f64> = logw.iter().map(|l| (l - max_lw).exp()).collect();
    let sum: f64 = w.iter().sum();
    let states: Vec<Result<CartesianElements>> = cands
        .par_iter()
        .map(|c| ctx.prop.propagate_state(&c.state, c.epoch, target_epoch))
        .collect();
    let mut samples = Vec::with_capacity(cands.len());
    let mut best = f64::INFINITY;
    for ((c, st), wi) in cands.iter().zip(states).zip(w) {
        let st = st?;
        best = best.min(c.chi2);
        samples.push(SampleOrbit {
            orbit: Orbit::new(
                obs_set.designation.clone(),
                target_epoch,
                OrbitalElements::Cartesian(st),
            ),
            chi2: c.chi2,
            weight: wi / sum,
            rho1_au: c.p[0],
            rho2_au: c.p[1],
        });
    }
    Ok(OrbitEnsemble {
        designation: obs_set.designation.clone(),
        epoch: target_epoch,
        samples,
        best_chi2: best,
        n_trials,
        acceptance_rate: n_accepted as f64 / n_trials.max(1) as f64,
    })
}

fn weighted_cov(ps: &[[f64; 6]], w: &[f64]) -> ([f64; 6], Mat6) {
    let sw: f64 = w.iter().sum();
    let mut mean = [0.0; 6];
    for (p, wi) in ps.iter().zip(w) {
        for i in 0..6 {
            mean[i] += wi * p[i] / sw;
        }
    }
    let mut c = Mat6::ZERO;
    for (p, wi) in ps.iter().zip(w) {
        for i in 0..6 {
            for j in 0..6 {
                c.0[i][j] += wi * (p[i] - mean[i]) * (p[j] - mean[j]) / sw;
            }
        }
    }
    (mean, c)
}

/// Cholesky factor of a scaled proposal covariance with diagonal regularization.
fn proposal_factor(cov: &Mat6, floor: &[f64; 6]) -> Mat6 {
    let scale = 2.38 * 2.38 / 6.0;
    let mut a = Mat6::ZERO;
    for i in 0..6 {
        for j in 0..6 {
            a.0[i][j] = scale * cov.0[i][j];
        }
        a.0[i][i] += floor[i] * floor[i];
    }
    let mut jitter = 1e-10;
    loop {
        if let Ok(l) = a.cholesky() {
            return l;
        }
        for i in 0..6 {
            a.0[i][i] += jitter * (a.0[i][i].abs() + floor[i] * floor[i]);
        }
        jitter *= 10.0;
        if jitter > 1.0 {
            let mut d = Mat6::ZERO;
            for i in 0..6 {
                d.0[i][i] = floor[i].max(1e-12) * 10.0;
            }
            return d;
        }
    }
}

fn run_mcmc(
    ctx: &Ctx,
    active: &[usize],
    outer: &Bounds,
    target_epoch: Epoch,
) -> Result<OrbitEnsemble> {
    let cfg = ctx.cfg;
    let random_walk = cfg.method == RangingMethod::RandomWalk;
    // --- pilot: a short Automatic run locates the posterior and its scale
    let pilot_want = (cfg.n_samples / 4).clamp(50, 1000);
    let pilot_budget = (cfg.max_trials / 4).max(CHUNK);
    let mut bounds = *outer;
    let mut pilot = (Vec::new(), f64::INFINITY);
    let mut trials = 0;
    for s in 0..2u64 {
        let (c, t, m) = ctx.mc_stage(
            &bounds,
            active,
            pilot_budget / 2,
            pilot_want,
            mix_seed(cfg.seed, 1000 + s),
        );
        trials += t;
        if !c.is_empty() {
            bounds = tighten(&c, &bounds, outer);
            pilot = (c, m);
        }
    }
    let (mut pilot, chi2_ref) = pilot;
    if pilot.is_empty() {
        return Err(StatOrbError::ConvergenceFailure(
            "MCMC ranging: pilot run found no acceptable orbits".into(),
        ));
    }
    pilot.sort_by(|a, b| a.chi2.total_cmp(&b.chi2));
    let ps: Vec<[f64; 6]> = pilot.iter().map(|c| c.p).collect();
    let pw: Vec<f64> = pilot
        .iter()
        .map(|c| (-0.5 * (c.chi2 - chi2_ref)).exp())
        .collect();
    let (_, pcov) = weighted_cov(&ps, &pw);
    let s1 = ctx.pair[0].chol;
    let s2 = ctx.pair[1].chol;
    let floor = [
        1e-6 * (pilot[0].p[0]),
        1e-6 * (pilot[0].p[1]),
        0.05 * s1[0][0],
        0.05 * s1[1][1],
        0.05 * s2[0][0],
        0.05 * s2[1][1],
    ];
    let l0 = proposal_factor(&pcov, &floor);

    let log_target = |c: &Cand| -> f64 {
        let base = if random_walk {
            if c.chi2 - chi2_ref <= cfg.dchi2_max {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        } else {
            -0.5 * c.chi2
        };
        if cfg.prior.use_jeffreys_prior && base.is_finite() {
            base + ctx.half_log_det_jacobian(&c.p).unwrap_or(f64::NEG_INFINITY)
        } else {
            base
        }
    };
    let in_bounds = |p: &[f64; 6]| {
        p[0] >= outer.rho1.0 && p[0] <= outer.rho1.1 && {
            let d = p[1] - p[0];
            d >= outer.drho.0 && d <= outer.drho.1
        }
    };

    let chains = cfg.mcmc_chains.max(1);
    let per_chain = cfg.n_samples.div_ceil(chains);
    let thin = cfg.mcmc_thin.max(1);
    let burn = cfg.mcmc_burn_in;
    let results: Vec<(Vec<Cand>, usize, usize)> = (0..chains)
        .into_par_iter()
        .map(|ch| {
            let mut rng = ChaCha8Rng::seed_from_u64(mix_seed(cfg.seed, 2000));
            rng.set_stream(ch as u64);
            let mut cur = pilot[ch % pilot.len()].clone();
            let mut cur_lt = log_target(&cur);
            let mut l = l0;
            let mut hist: Vec<[f64; 6]> = Vec::new();
            let mut out = Vec::with_capacity(per_chain);
            let (mut n_prop, mut n_acc) = (0usize, 0usize);
            let mut step = 0usize;
            while out.len() < per_chain {
                step += 1;
                let z: [f64; 6] = std::array::from_fn(|_| gauss(&mut rng));
                let mut p = cur.p;
                for i in 0..6 {
                    for j in 0..=i {
                        p[i] += l.0[i][j] * z[j];
                    }
                }
                n_prop += 1;
                let u: f64 = rng.random::<f64>();
                if in_bounds(&p) {
                    if let Some(c) = ctx.eval(&p, active) {
                        let lt = log_target(&c);
                        if lt.is_finite() && (lt - cur_lt >= 0.0 || u.ln() < lt - cur_lt) {
                            cur = c;
                            cur_lt = lt;
                            n_acc += 1;
                        }
                    }
                }
                if step <= burn {
                    hist.push(cur.p);
                    if step >= 200 && step.is_multiple_of(100) {
                        let w = vec![1.0; hist.len()];
                        let (_, c) = weighted_cov(&hist, &w);
                        l = proposal_factor(&c, &floor);
                    }
                } else if (step - burn).is_multiple_of(thin) {
                    out.push(cur.clone());
                }
            }
            (out, n_prop, n_acc)
        })
        .collect();

    let mut cands = Vec::with_capacity(cfg.n_samples);
    let (mut n_prop, mut n_acc) = (0, 0);
    for (c, np, na) in results {
        cands.extend(c);
        n_prop += np;
        n_acc += na;
    }
    cands.truncate(cfg.n_samples);
    let chi2_min = cands.iter().map(|c| c.chi2).fold(chi2_ref, f64::min);
    let logw: Vec<f64> = if random_walk {
        cands.iter().map(|c| -0.5 * (c.chi2 - chi2_min)).collect()
    } else {
        vec![0.0; cands.len()]
    };
    let _ = trials;
    finish(ctx, ctx.obs_set, target_epoch, cands, logw, n_prop, n_acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lsq::test_support::synth_obs;
    use crate::twopoint::test_support::{earth_observer, kep_to_state};
    use crate::twopoint::TwoBodyPropagator;
    use statorb_core::constants::DEG_TO_RAD;

    struct Setup {
        set: ObservationSet,
        observers: Vec<ObserverState>,
        truth: CartesianElements,
        ep: Epoch,
        truth_rho1: f64,
    }

    fn setup() -> Setup {
        let prop = TwoBodyPropagator::default();
        // main-belt asteroid near opposition with the circular test Earth
        let ep = Epoch::J2000.add_days(5.0);
        let (r, v) = kep_to_state(2.7, 0.14, 7.0 * DEG_TO_RAD, 1.3, 0.6, 5.2, GM_SUN);
        let truth = CartesianElements::new(r, v, Frame::Ecliptic);
        let (set, observers) = synth_obs(&truth, ep, &[0.0, 1.0, 2.0], 0.2, 11, &prop);
        let o = earth_observer(ep);
        let st = prop
            .propagate_state(&truth, ep, ep)
            .unwrap()
            .in_frame(Frame::Ecliptic);
        let truth_rho1 = (st.pos - o.pos_helio).norm();
        Setup {
            set,
            observers,
            truth,
            ep,
            truth_rho1,
        }
    }

    fn config(method: RangingMethod) -> RangingConfig {
        RangingConfig {
            method,
            n_samples: 400,
            max_trials: 60_000,
            n_iterations: 3,
            rho1_bounds: (0.05, 6.0),
            mcmc_burn_in: 400,
            mcmc_thin: 3,
            seed: 2024,
            prior: PriorConfig {
                e_max: 0.99,
                ..PriorConfig::default()
            },
            ..RangingConfig::default()
        }
    }

    fn weighted_quantile(vals: &[(f64, f64)], q: f64) -> f64 {
        let mut v = vals.to_vec();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut acc = 0.0;
        for (x, w) in &v {
            acc += w;
            if acc >= q {
                return *x;
            }
        }
        v.last().unwrap().0
    }

    fn check_ensemble(s: &Setup, ens: &OrbitEnsemble, n: usize) {
        assert_eq!(ens.samples.len(), n, "requested sample count");
        let wsum: f64 = ens.samples.iter().map(|x| x.weight).sum();
        assert!((wsum - 1.0).abs() < 1e-12, "weights sum {wsum}");
        assert!(ens
            .samples
            .iter()
            .all(|x| x.weight >= 0.0 && x.chi2.is_finite()));
        assert!(ens.best_chi2 < 6.0, "best chi2 {}", ens.best_chi2);
        // ground truth inside the 95% credible interval of rho1 and of heliocentric distance
        let rho: Vec<(f64, f64)> = ens.samples.iter().map(|x| (x.rho1_au, x.weight)).collect();
        let (lo, hi) = (
            weighted_quantile(&rho, 0.025),
            weighted_quantile(&rho, 0.975),
        );
        assert!(
            lo <= s.truth_rho1 && s.truth_rho1 <= hi,
            "truth rho1 {} outside [{lo}, {hi}]",
            s.truth_rho1
        );
        let prop = TwoBodyPropagator::default();
        let truth_r = prop
            .propagate_state(&s.truth, s.ep, ens.epoch)
            .unwrap()
            .pos
            .norm();
        let rs: Vec<(f64, f64)> = ens
            .samples
            .iter()
            .map(|x| {
                (
                    x.orbit.to_cartesian(Frame::Equatorial).unwrap().pos.norm(),
                    x.weight,
                )
            })
            .collect();
        let (lo, hi) = (weighted_quantile(&rs, 0.025), weighted_quantile(&rs, 0.975));
        assert!(
            lo <= truth_r && truth_r <= hi,
            "truth r {truth_r} outside [{lo}, {hi}]"
        );
        // the truth's own chi2 lies inside the accepted Delta chi2 region
        let st = s.truth.in_frame(Frame::Equatorial);
        let idx: Vec<usize> = (0..s.set.observations.len()).collect();
        let mut c = 0.0;
        for &i in &idx {
            let o = &s.set.observations[i];
            let (ra, dec) = predict_sky(&st, s.ep, o.epoch, &s.observers[i], &prop, true).unwrap();
            c += quad2(&observation_weight(o).unwrap(), &sky_residual(o, ra, dec));
        }
        assert!(
            c - ens.best_chi2 < 30.0,
            "truth Delta chi2 {}",
            c - ens.best_chi2
        );
    }

    #[test]
    fn automatic_ranging_short_arc() {
        let s = setup();
        let prop = TwoBodyPropagator::default();
        let cfg = config(RangingMethod::Automatic);
        let target = s.ep.add_days(1.0);
        let ens = statistical_ranging(&s.set, &s.observers, target, &prop, &cfg).unwrap();
        check_ensemble(&s, &ens, cfg.n_samples);
        assert!(ens.acceptance_rate > 0.0 && ens.n_trials > 0);
        // deterministic for the same seed (parallel execution)
        let again = statistical_ranging(&s.set, &s.observers, target, &prop, &cfg).unwrap();
        assert_eq!(ens, again);
        // and different for another seed
        let other = statistical_ranging(
            &s.set,
            &s.observers,
            target,
            &prop,
            &RangingConfig {
                seed: 7,
                ..cfg.clone()
            },
        )
        .unwrap();
        assert_ne!(ens.samples[0].rho1_au, other.samples[0].rho1_au);
    }

    #[test]
    fn mcmc_ranging_short_arc() {
        let s = setup();
        let prop = TwoBodyPropagator::default();
        let cfg = config(RangingMethod::Mcmc);
        let ens = statistical_ranging(&s.set, &s.observers, s.ep, &prop, &cfg).unwrap();
        check_ensemble(&s, &ens, cfg.n_samples);
        assert!(
            ens.acceptance_rate > 0.01 && ens.acceptance_rate < 0.99,
            "acceptance {}",
            ens.acceptance_rate
        );
        let again = statistical_ranging(&s.set, &s.observers, s.ep, &prop, &cfg).unwrap();
        assert_eq!(ens, again);
    }

    #[test]
    fn other_methods_run() {
        let s = setup();
        let prop = TwoBodyPropagator::default();
        for m in [
            RangingMethod::MonteCarlo,
            RangingMethod::Stepwise,
            RangingMethod::RandomWalk,
        ] {
            let cfg = RangingConfig {
                n_samples: 150,
                max_trials: 30_000,
                ..config(m)
            };
            let ens = statistical_ranging(&s.set, &s.observers, s.ep, &prop, &cfg).unwrap();
            assert!(!ens.samples.is_empty(), "{m:?}");
            let wsum: f64 = ens.samples.iter().map(|x| x.weight).sum();
            assert!((wsum - 1.0).abs() < 1e-12);
            assert!(ens.best_chi2 < 10.0, "{m:?} best chi2 {}", ens.best_chi2);
        }
        // Jeffreys regularization keeps weights finite and normalized
        let cfg = RangingConfig {
            n_samples: 100,
            max_trials: 20_000,
            prior: PriorConfig {
                use_jeffreys_prior: true,
                e_max: 0.99,
                ..PriorConfig::default()
            },
            ..config(RangingMethod::Automatic)
        };
        let ens = statistical_ranging(&s.set, &s.observers, s.ep, &prop, &cfg).unwrap();
        let wsum: f64 = ens.samples.iter().map(|x| x.weight).sum();
        assert!((wsum - 1.0).abs() < 1e-12);
    }

    #[test]
    fn prior_bounds() {
        let (r, v) = kep_to_state(2.5, 0.1, 0.1, 0.0, 0.0, 0.0, GM_SUN);
        let p = PriorConfig::default();
        assert!(p.accepts(r, v, GM_SUN));
        assert!(!PriorConfig {
            a_max: 2.0,
            ..PriorConfig::default()
        }
        .accepts(r, v, GM_SUN));
        assert!(!PriorConfig {
            q_min: 2.3,
            ..PriorConfig::default()
        }
        .accepts(r, v, GM_SUN));
        assert!(!PriorConfig {
            e_max: 0.05,
            ..PriorConfig::default()
        }
        .accepts(r, v, GM_SUN));
        assert!(!PriorConfig {
            big_q_max: 2.7,
            ..PriorConfig::default()
        }
        .accepts(r, v, GM_SUN));
    }
}
