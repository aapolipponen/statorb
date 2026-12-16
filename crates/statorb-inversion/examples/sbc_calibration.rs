//! Simulation-based calibration (SBC) of statistical orbital ranging.
//!
//! Draws `N` synthetic ground-truth orbits (main-belt asteroids, near-Earth
//! objects and trans-Neptunian objects), simulates a four-observation Pan-STARRS
//! (F51) tracklet for each one with exact iterative light-time correction and
//! Gaussian astrometric noise, inverts every tracklet with
//! [`statistical_ranging`] (`RangingMethod::Automatic`) under a flat and a
//! Jeffreys prior, and measures how often the truth falls inside the posterior
//! credible regions.
//!
//! Two coverage metrics are reported for the nominal credible levels
//! 50 %, 68.27 %, 90 %, 95.45 % and 99.73 %:
//!
//! * **Marginal 1D coverage** for `rho1` (topocentric range at the first
//!   observation), `a`, `e` and `i`: is the truth inside the weighted central
//!   credible interval `[q(alpha/2), q(1 - alpha/2)]`? The semimajor axis is
//!   ranked through `1/a`, which is monotone in orbital energy and continuous
//!   across the parabolic boundary; central intervals are invariant under that
//!   monotone map, so for bound orbits this is exactly the coverage in `a`.
//! * **Joint 6D level-set coverage**: the posterior rank
//!   `u = sum_k w_k [chi2_k <= chi2_truth]` is the posterior mass of the
//!   chi-squared level set through the truth. Under perfect calibration `u` is
//!   Uniform(0, 1), and the truth lies in the level-`c` region iff `u <= c`.
//!
//! Every empirical coverage fraction carries a Wilson 95 % binomial interval, and
//! the posterior ranks are tested against Uniform(0, 1) with a one-sample
//! Kolmogorov-Smirnov statistic (asymptotic p-value, Stephens' correction).
//!
//! Note that the truths are drawn from a population mixture, not from the
//! ranging prior itself, so this measures the frequentist coverage of the Bayesian
//! credible regions on a realistic population: deviations from nominal mix
//! sampler error with prior mismatch, which is what the flat/Jeffreys comparison
//! is meant to expose.
//!
//! Run with:
//!
//! ```text
//! cargo run --release -p statorb-inversion --example sbc_calibration -- \
//!     --n-objects 200 --n-samples 500 --max-trials 60000 --out-json sbc.json
//! ```

use std::fmt::Write as _;
use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use statorb_core::elements::keplerian_to_cartesian;
use statorb_core::{
    CartesianElements, Epoch, Frame, KeplerianElements, TimeScale, Vec3, ARCSEC_TO_RAD, DEG_TO_RAD,
    GM_SUN, INV_C_DAY_AU, RAD_TO_DEG,
};
use statorb_dynamics::{Propagator, UniversalTwoBody};
use statorb_ephem::{
    observer_heliocentric_state, AnalyticalEphemeris, ObservatoryCatalog, ObserverState,
};
use statorb_inversion::lsq::{observation_weight, predict_sky, sky_residual};
use statorb_inversion::ranging::{statistical_ranging, PriorConfig, RangingConfig, RangingMethod};
use statorb_inversion::OrbitEnsemble;
use statorb_io::{Observation, ObservationSet};

/// Nominal credible levels (fractions).
const LEVELS: [f64; 5] = [0.50, 0.6827, 0.90, 0.9545, 0.9973];
/// Metric names, in the order of the rank/coverage arrays.
const METRICS: [&str; 5] = ["rho1", "a", "e", "i", "joint6d"];
const N_OBS: usize = 4;
const SITE: &str = "F51";
/// Minimum solar elongation of the simulated tracklet (deg).
const MIN_ELONGATION_DEG: f64 = 60.0;
/// z for 95 % Wilson intervals.
const Z95: f64 = 1.959_963_984_540_054;

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Args {
    n_objects: usize,
    n_samples: usize,
    max_trials: usize,
    arc_days: f64,
    noise_arcsec: f64,
    seed: u64,
    priors: Vec<bool>,
    out_json: Option<String>,
}

const USAGE: &str = "\
sbc_calibration: simulation-based calibration of statorb statistical ranging

USAGE:
    sbc_calibration [OPTIONS]

OPTIONS:
    --n-objects <N>       synthetic truth orbits                (default 200)
    --n-samples <K>       posterior samples per ranging run     (default 500)
    --max-trials <T>      max ranging trials per run            (default 60000)
    --arc-days <D>        tracklet arc length in days           (default 3.0)
    --noise-arcsec <S>    astrometric 1-sigma, RA*cosDec & Dec  (default 0.15)
    --seed <U64>          master seed                           (default 20261216)
    --priors <LIST>       comma list of flat,jeffreys           (default flat,jeffreys)
    --out-json <PATH>     write the full JSON report here
    -h, --help            print this help
";

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        n_objects: 200,
        n_samples: 500,
        max_trials: 60_000,
        arc_days: 3.0,
        noise_arcsec: 0.15,
        seed: 20_261_216,
        priors: vec![false, true],
        out_json: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "-h" || flag == "--help" {
            print!("{USAGE}");
            std::process::exit(0);
        }
        let (name, inline) = match flag.split_once('=') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (flag.clone(), None),
        };
        let mut value = || -> Result<String, String> {
            inline
                .clone()
                .or_else(|| it.next())
                .ok_or_else(|| format!("{name} needs a value"))
        };
        fn num<T: std::str::FromStr>(name: &str, v: String) -> Result<T, String> {
            v.parse().map_err(|_| format!("{name}: cannot parse '{v}'"))
        }
        match name.as_str() {
            "--n-objects" => a.n_objects = num(&name, value()?)?,
            "--n-samples" => a.n_samples = num(&name, value()?)?,
            "--max-trials" => a.max_trials = num(&name, value()?)?,
            "--arc-days" => a.arc_days = num(&name, value()?)?,
            "--noise-arcsec" => a.noise_arcsec = num(&name, value()?)?,
            "--seed" => a.seed = num(&name, value()?)?,
            "--out-json" => a.out_json = Some(value()?),
            "--priors" => {
                a.priors = value()?
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| match s.trim() {
                        "flat" => Ok(false),
                        "jeffreys" => Ok(true),
                        other => Err(format!("--priors: unknown prior '{other}'")),
                    })
                    .collect::<Result<_, _>>()?;
            }
            _ => return Err(format!("unknown option '{flag}'\n\n{USAGE}")),
        }
    }
    if a.n_objects == 0 || a.n_samples == 0 || a.max_trials == 0 {
        return Err("--n-objects, --n-samples and --max-trials must be positive".into());
    }
    if !positive(a.arc_days) || !positive(a.noise_arcsec) {
        return Err("--arc-days and --noise-arcsec must be positive".into());
    }
    if a.priors.is_empty() {
        return Err("--priors must name at least one prior".into());
    }
    Ok(a)
}

/// Finite and strictly positive (false for NaN).
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

fn prior_name(jeffreys: bool) -> &'static str {
    if jeffreys {
        "jeffreys"
    } else {
        "flat"
    }
}

// ---------------------------------------------------------------------------
// Truth population and synthetic astrometry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Population {
    Mba,
    Neo,
    Tno,
}

impl Population {
    const ALL: [Population; 3] = [Population::Mba, Population::Neo, Population::Tno];

    fn name(self) -> &'static str {
        match self {
            Population::Mba => "MBA",
            Population::Neo => "NEO",
            Population::Tno => "TNO",
        }
    }
}

/// Standard normal deviate (Box-Muller; `rand` 0.9 without `rand_distr`).
fn gauss(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = 1.0 - rng.random::<f64>(); // (0, 1]
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Ecliptic osculating elements of one population member (angles in radians).
fn draw_elements(pop: Population, rng: &mut ChaCha8Rng) -> KeplerianElements {
    let (a, e, i_deg) = match pop {
        Population::Mba => (
            rng.random_range(2.1..3.3),
            rng.random_range(0.02..0.25),
            rng.random_range(1.0..20.0),
        ),
        Population::Neo => loop {
            let q: f64 = rng.random_range(0.7..1.25);
            let a: f64 = rng.random_range(1.1..2.6);
            let e = 1.0 - q / a;
            if (0.02..0.95).contains(&e) {
                break (a, e, rng.random_range(1.0..30.0));
            }
        },
        Population::Tno => (
            rng.random_range(30.0..48.0),
            rng.random_range(0.02..0.25),
            rng.random_range(1.0..30.0),
        ),
    };
    KeplerianElements {
        a,
        e,
        i: i_deg * DEG_TO_RAD,
        omega_node: rng.random_range(0.0..360.0) * DEG_TO_RAD,
        arg_peri: rng.random_range(0.0..360.0) * DEG_TO_RAD,
        mean_anom: rng.random_range(0.0..360.0) * DEG_TO_RAD,
    }
}

/// Light-time corrected topocentric vector (equatorial, AU) of `state` (at `epoch`)
/// seen from `observer` at `t_obs`, iterated to 1e-14 day.
fn topocentric(
    state: &CartesianElements,
    epoch: Epoch,
    t_obs: Epoch,
    observer: &ObserverState,
    prop: &dyn Propagator,
) -> Option<Vec3> {
    let opos = Frame::rotate_vec3(observer.pos_helio, observer.frame, Frame::Equatorial);
    let mut tau = 0.0;
    let mut rho = Vec3::ZERO;
    for _ in 0..20 {
        let st = prop
            .propagate_state(state, epoch, t_obs.add_days(-tau))
            .ok()?;
        rho = Frame::rotate_vec3(st.pos, st.frame, Frame::Equatorial) - opos;
        let tau_new = rho.norm() * INV_C_DAY_AU;
        let done = (tau_new - tau).abs() < 1e-14;
        tau = tau_new;
        if done {
            break;
        }
    }
    Some(rho)
}

/// Osculating heliocentric (1/a, e, i) of an equatorial or ecliptic state; i in degrees
/// relative to the ecliptic. Defined for hyperbolic orbits too (1/a < 0).
fn inv_a_e_i(state: &CartesianElements) -> (f64, f64, f64) {
    let s = state.in_frame(Frame::Ecliptic);
    let (r, v) = (s.pos, s.vel);
    let rn = r.norm();
    let inv_a = 2.0 / rn - v.norm_sq() / GM_SUN;
    let h = r.cross(v);
    let e_vec = (r * (v.norm_sq() - GM_SUN / rn) - v * r.dot(v)) / GM_SUN;
    let i = (h.z() / h.norm()).clamp(-1.0, 1.0).acos() * RAD_TO_DEG;
    (inv_a, e_vec.norm(), i)
}

struct Truth {
    population: Population,
    state: CartesianElements,
    epoch: Epoch,
    /// rho1 (AU), 1/a (1/AU), e, i (deg).
    params: [f64; 4],
    elongation_deg: f64,
}

struct Tracklet {
    set: ObservationSet,
    observers: Vec<ObserverState>,
}

/// Draw a truth orbit at a random epoch whose tracklet start is at least
/// `MIN_ELONGATION_DEG` from the Sun, then simulate its noisy F51 tracklet.
fn simulate(
    idx: usize,
    pop: Population,
    args: &Args,
    rng: &mut ChaCha8Rng,
    ephem: &AnalyticalEphemeris,
    site: &statorb_ephem::Observatory,
    prop: &dyn Propagator,
) -> Result<(Truth, Tracklet), String> {
    let designation = format!("SBC{idx:05}");
    let sigma = args.noise_arcsec * ARCSEC_TO_RAD;
    for _ in 0..1000 {
        let k = draw_elements(pop, rng);
        let epoch = Epoch::from_mjd(rng.random_range(60_000.0..63_000.0), TimeScale::Tt);
        let state = keplerian_to_cartesian(&k, GM_SUN)
            .map_err(|e| e.to_string())?
            .in_frame(Frame::Equatorial);
        let times: Vec<Epoch> = (0..N_OBS)
            .map(|j| epoch.add_days(args.arc_days * j as f64 / (N_OBS - 1) as f64))
            .collect();
        let observers: Vec<ObserverState> = times
            .iter()
            .map(|&t| observer_heliocentric_state(site, t, ephem, Frame::Equatorial))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?;
        let Some(rho1) = topocentric(&state, epoch, times[0], &observers[0], prop) else {
            continue;
        };
        let sun_dir = Frame::rotate_vec3(
            observers[0].pos_helio,
            observers[0].frame,
            Frame::Equatorial,
        ) * -1.0;
        let elong = (rho1.dot(sun_dir) / (rho1.norm() * sun_dir.norm()))
            .clamp(-1.0, 1.0)
            .acos()
            * RAD_TO_DEG;
        if elong < MIN_ELONGATION_DEG {
            continue;
        }
        let mut obs = Vec::with_capacity(N_OBS);
        for (j, &t) in times.iter().enumerate() {
            let (ra, dec) = predict_sky(&state, epoch, t, &observers[j], prop, true)
                .map_err(|e| e.to_string())?;
            let ra_obs = (ra + gauss(rng) * sigma / dec.cos()).rem_euclid(std::f64::consts::TAU);
            let dec_obs = dec + gauss(rng) * sigma;
            obs.push(Observation {
                designation: designation.clone(),
                epoch: t,
                ra_rad: ra_obs,
                dec_rad: dec_obs,
                sigma_ra_rad: sigma,
                sigma_dec_rad: sigma,
                corr_ra_dec: 0.0,
                mag: None,
                mag_band: None,
                mag_sigma: None,
                obs_code: SITE.into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            });
        }
        let (inv_a, e, i) = inv_a_e_i(&state);
        let truth = Truth {
            population: pop,
            state,
            epoch,
            params: [rho1.norm(), inv_a, e, i],
            elongation_deg: elong,
        };
        return Ok((
            truth,
            Tracklet {
                set: ObservationSet::new(&designation, obs),
                observers,
            },
        ));
    }
    Err("no observable geometry found in 1000 draws".into())
}

/// chi^2 of `state` (at `epoch`) against the tracklet, with the same weights and
/// light-time model as the ranging likelihood.
fn chi2_of(
    state: &CartesianElements,
    epoch: Epoch,
    tr: &Tracklet,
    prop: &dyn Propagator,
) -> Option<f64> {
    let mut c = 0.0;
    for (o, obs_state) in tr.set.observations.iter().zip(&tr.observers) {
        let (ra, dec) = predict_sky(state, epoch, o.epoch, obs_state, prop, true).ok()?;
        c += quad2(&observation_weight(o).ok()?, &sky_residual(o, ra, dec));
    }
    Some(c)
}

/// r^T W r for a 2x2 weight matrix.
fn quad2(w: &[[f64; 2]; 2], r: &[f64; 2]) -> f64 {
    w[0][0] * r[0] * r[0] + (w[0][1] + w[1][0]) * r[0] * r[1] + w[1][1] * r[1] * r[1]
}

// ---------------------------------------------------------------------------
// Posterior summaries
// ---------------------------------------------------------------------------

/// Weighted quantile of (value, weight) pairs sorted by value, weights summing to 1.
fn weighted_quantile(sorted: &[(f64, f64)], p: f64) -> f64 {
    let mut cum = 0.0;
    for &(x, w) in sorted {
        cum += w;
        if cum >= p {
            return x;
        }
    }
    sorted.last().map_or(f64::NAN, |s| s.0)
}

/// Posterior rank of `truth`: P(x < truth) + 0.5 P(x == truth).
fn weighted_rank(sorted: &[(f64, f64)], truth: f64) -> f64 {
    let r: f64 = sorted
        .iter()
        .map(|&(x, w)| {
            if x < truth {
                w
            } else if x == truth {
                0.5 * w
            } else {
                0.0
            }
        })
        .sum();
    // An empty f64 sum is -0.0; report it as 0.
    if r > 0.0 {
        r.min(1.0)
    } else {
        0.0
    }
}

#[derive(Debug, Clone)]
struct RunResult {
    jeffreys: bool,
    error: Option<String>,
    runtime_s: f64,
    n_trials: usize,
    n_samples: usize,
    ess: f64,
    best_chi2: f64,
    /// Posterior ranks per metric (`METRICS` order; `a` is ranked through 1/a).
    ranks: [f64; 5],
    /// covered[metric][level].
    covered: [[bool; 5]; 5],
}

fn summarize(
    jeffreys: bool,
    ens: &OrbitEnsemble,
    truth: &Truth,
    chi2_truth: f64,
    runtime_s: f64,
) -> RunResult {
    let mut cols: [Vec<(f64, f64)>; 5] = Default::default();
    let mut wsum = 0.0;
    for s in &ens.samples {
        if !positive(s.weight) {
            continue;
        }
        let Ok(c) = s.orbit.to_cartesian(Frame::Equatorial) else {
            continue;
        };
        let (inv_a, e, i) = inv_a_e_i(&c);
        let vals = [s.rho1_au, inv_a, e, i, s.chi2];
        if vals.iter().any(|v| !v.is_finite()) {
            continue;
        }
        for (col, v) in cols.iter_mut().zip(vals) {
            col.push((v, s.weight));
        }
        wsum += s.weight;
    }
    let n = cols[0].len();
    let mut r = RunResult {
        jeffreys,
        error: None,
        runtime_s,
        n_trials: ens.n_trials,
        n_samples: n,
        ess: 0.0,
        best_chi2: ens.best_chi2,
        ranks: [f64::NAN; 5],
        covered: [[false; 5]; 5],
    };
    if n == 0 || !positive(wsum) {
        r.error = Some("no usable posterior samples".into());
        return r;
    }
    for col in cols.iter_mut() {
        for p in col.iter_mut() {
            p.1 /= wsum;
        }
        col.sort_by(|x, y| x.0.total_cmp(&y.0));
    }
    r.ess = 1.0 / cols[0].iter().map(|p| p.1 * p.1).sum::<f64>();
    let truth_vals = [
        truth.params[0],
        truth.params[1],
        truth.params[2],
        truth.params[3],
    ];
    for m in 0..4 {
        r.ranks[m] = weighted_rank(&cols[m], truth_vals[m]);
        for (l, &c) in LEVELS.iter().enumerate() {
            let alpha = 1.0 - c;
            let lo = weighted_quantile(&cols[m], 0.5 * alpha);
            let hi = weighted_quantile(&cols[m], 1.0 - 0.5 * alpha);
            r.covered[m][l] = lo <= truth_vals[m] && truth_vals[m] <= hi;
        }
    }
    // Joint: posterior mass of the chi^2 level set through the truth.
    let mass: f64 = cols[4]
        .iter()
        .filter(|p| p.0 <= chi2_truth)
        .map(|p| p.1)
        .sum();
    let u = if mass > 0.0 { mass.min(1.0) } else { 0.0 };
    r.ranks[4] = u;
    for (l, &c) in LEVELS.iter().enumerate() {
        r.covered[4][l] = u <= c;
    }
    r
}

// ---------------------------------------------------------------------------
// Statistics
// ---------------------------------------------------------------------------

/// Wilson score interval (95 %) for k successes in n trials.
fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let (nf, p) = (n as f64, k as f64 / n as f64);
    let z2 = Z95 * Z95;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = Z95 / denom * (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt();
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// One-sample KS statistic against Uniform(0, 1) and its asymptotic p-value.
fn ks_uniform(u: &[f64]) -> (f64, f64) {
    let n = u.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mut s: Vec<f64> = u.iter().map(|x| x.clamp(0.0, 1.0)).collect();
    s.sort_by(f64::total_cmp);
    let nf = n as f64;
    let d = s
        .iter()
        .enumerate()
        .map(|(i, &x)| ((i + 1) as f64 / nf - x).max(x - i as f64 / nf))
        .fold(0.0, f64::max);
    let sq = nf.sqrt();
    (d, kolmogorov_q((sq + 0.12 + 0.11 / sq) * d))
}

/// Kolmogorov survival function Q(lambda) = 2 sum (-1)^(j-1) exp(-2 j^2 lambda^2).
fn kolmogorov_q(lambda: f64) -> f64 {
    if lambda < 1e-3 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut sign = 1.0;
    for j in 1..=200 {
        let term = sign * 2.0 * (-2.0 * (j * j) as f64 * lambda * lambda).exp();
        sum += term;
        if term.abs() < 1e-12 * sum.abs().max(1e-300) {
            break;
        }
        sign = -sign;
    }
    sum.clamp(0.0, 1.0)
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if s.is_empty() {
        return f64::NAN;
    }
    s.sort_by(f64::total_cmp);
    let m = s.len() / 2;
    if s.len() % 2 == 1 {
        s[m]
    } else {
        0.5 * (s[m - 1] + s[m])
    }
}

struct Coverage {
    k: usize,
    n: usize,
    frac: f64,
    lo: f64,
    hi: f64,
}

fn coverage(runs: &[&RunResult], metric: usize, level: usize) -> Coverage {
    let n = runs.len();
    let k = runs.iter().filter(|r| r.covered[metric][level]).count();
    let (lo, hi) = wilson(k, n);
    Coverage {
        k,
        n,
        frac: if n > 0 { k as f64 / n as f64 } else { f64::NAN },
        lo,
        hi,
    }
}

/// Joint 6D coverage per level and KS (D, p) for one population.
struct PopulationRow {
    population: Population,
    n: usize,
    coverage: Vec<Coverage>,
    ks: (f64, f64),
}

struct VariantSummary {
    jeffreys: bool,
    n_ok: usize,
    n_failed: usize,
    median_runtime_s: f64,
    total_runtime_s: f64,
    total_trials: usize,
    median_ess: f64,
    coverage: Vec<Vec<Coverage>>, // [metric][level]
    ks: Vec<(f64, f64)>,          // [metric] (D, p)
    by_population: Vec<PopulationRow>,
}

fn summarize_variant(jeffreys: bool, objects: &[ObjectResult]) -> VariantSummary {
    let all: Vec<&RunResult> = objects
        .iter()
        .flat_map(|o| o.runs.iter())
        .filter(|r| r.jeffreys == jeffreys)
        .collect();
    let ok: Vec<&RunResult> = all.iter().copied().filter(|r| r.error.is_none()).collect();
    let runtimes: Vec<f64> = all.iter().map(|r| r.runtime_s).collect();
    let cov_table: Vec<Vec<Coverage>> = (0..METRICS.len())
        .map(|m| (0..LEVELS.len()).map(|l| coverage(&ok, m, l)).collect())
        .collect();
    let ks = (0..METRICS.len())
        .map(|m| ks_uniform(&ok.iter().map(|r| r.ranks[m]).collect::<Vec<_>>()))
        .collect();
    let by_population = Population::ALL
        .iter()
        .map(|&p| {
            let sub: Vec<&RunResult> = objects
                .iter()
                .filter(|o| o.truth.population == p)
                .flat_map(|o| o.runs.iter())
                .filter(|r| r.jeffreys == jeffreys && r.error.is_none())
                .collect();
            let cov = (0..LEVELS.len()).map(|l| coverage(&sub, 4, l)).collect();
            let ks = ks_uniform(&sub.iter().map(|r| r.ranks[4]).collect::<Vec<_>>());
            PopulationRow {
                population: p,
                n: sub.len(),
                coverage: cov,
                ks,
            }
        })
        .collect();
    VariantSummary {
        jeffreys,
        n_ok: ok.len(),
        n_failed: all.len() - ok.len(),
        median_runtime_s: median(&runtimes),
        total_runtime_s: runtimes.iter().sum(),
        total_trials: all.iter().map(|r| r.n_trials).sum(),
        median_ess: median(&ok.iter().map(|r| r.ess).collect::<Vec<_>>()),
        coverage: cov_table,
        ks,
        by_population,
    }
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

struct ObjectResult {
    index: usize,
    seed: u64,
    truth: Truth,
    chi2_truth: f64,
    runs: Vec<RunResult>,
}

fn pct(x: f64) -> String {
    if x.is_finite() {
        format!("{:.1}", 100.0 * x)
    } else {
        "n/a".into()
    }
}

fn print_markdown(args: &Args, summaries: &[VariantSummary], wall_s: f64) {
    println!("\n## Simulation-based calibration of statistical ranging (Automatic)\n");
    println!(
        "N = {} truths (MBA/NEO/TNO), {} obs at {} over {} d, sigma = {} arcsec, \
         K = {} samples, T = {} max trials, seed = {}, {} rayon threads, wall {:.1} s\n",
        args.n_objects,
        N_OBS,
        SITE,
        args.arc_days,
        args.noise_arcsec,
        args.n_samples,
        args.max_trials,
        args.seed,
        rayon::current_num_threads(),
        wall_s
    );
    for s in summaries {
        println!("### Prior: {}\n", prior_name(s.jeffreys));
        println!(
            "Runs OK {} / failed {} | median runtime/object {:.3} s | {:.0} trials/s | median ESS {:.1}\n",
            s.n_ok,
            s.n_failed,
            s.median_runtime_s,
            s.total_trials as f64 / s.total_runtime_s.max(1e-12),
            s.median_ess
        );
        let mut head = String::from("| Nominal |");
        let mut rule = String::from("|--------:|");
        for m in METRICS {
            let _ = write!(head, " {m} % [Wilson 95 %] |");
            rule.push_str("---------------------:|");
        }
        println!("{head}\n{rule}");
        for (l, &c) in LEVELS.iter().enumerate() {
            let mut row = format!("| {:>6.2} % |", 100.0 * c);
            for metric in &s.coverage {
                let cv = &metric[l];
                let _ = write!(row, " {} [{}, {}] |", pct(cv.frac), pct(cv.lo), pct(cv.hi));
            }
            println!("{row}");
        }
        let mut ks_row = String::from("| KS D (p) |");
        for &(d, p) in &s.ks {
            let _ = write!(ks_row, " {d:.3} ({p:.3}) |");
        }
        println!("{ks_row}\n");
        println!("Joint 6D coverage by population:\n");
        let mut head = String::from("| Population | n |");
        let mut rule = String::from("|:-----------|--:|");
        for &c in &LEVELS {
            let _ = write!(head, " {:.2} % |", 100.0 * c);
            rule.push_str("------:|");
        }
        head.push_str(" KS D (p) |");
        rule.push_str("------:|");
        println!("{head}\n{rule}");
        for PopulationRow {
            population,
            n,
            coverage: cov,
            ks: (d, pv),
        } in &s.by_population
        {
            let mut row = format!("| {} | {} |", population.name(), n);
            for cv in cov {
                let _ = write!(row, " {} |", pct(cv.frac));
            }
            let _ = write!(row, " {d:.3} ({pv:.3}) |");
            println!("{row}");
        }
        println!();
    }
    println!(
        "`a` coverage is computed on 1/a (monotone, continuous through e = 1). \
         `joint6d` rank u = posterior mass with chi2 <= chi2(truth); Uniform(0, 1) under calibration."
    );
}

fn jnum(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.10e}")
    } else {
        "null".into()
    }
}

fn jstr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn jcov(c: &Coverage) -> String {
    format!(
        "{{\"k\":{},\"n\":{},\"fraction\":{},\"wilson95\":[{},{}]}}",
        c.k,
        c.n,
        jnum(c.frac),
        jnum(c.lo),
        jnum(c.hi)
    )
}

fn json_report(
    args: &Args,
    summaries: &[VariantSummary],
    objects: &[ObjectResult],
    wall_s: f64,
) -> String {
    let mut j = String::new();
    j.push_str("{\n");
    let _ = writeln!(
        j,
        "  \"benchmark\": \"statorb simulation-based calibration of statistical ranging\","
    );
    let _ = writeln!(
        j,
        "  \"config\": {{\"n_objects\":{},\"n_samples\":{},\"max_trials\":{},\"arc_days\":{},\"noise_arcsec\":{},\
         \"seed\":{},\"n_obs\":{},\"site\":{},\"method\":\"Automatic\",\"min_elongation_deg\":{},\
         \"priors\":[{}],\"rayon_threads\":{}}},",
        args.n_objects,
        args.n_samples,
        args.max_trials,
        jnum(args.arc_days),
        jnum(args.noise_arcsec),
        args.seed,
        N_OBS,
        jstr(SITE),
        jnum(MIN_ELONGATION_DEG),
        args.priors.iter().map(|&p| jstr(prior_name(p))).collect::<Vec<_>>().join(","),
        rayon::current_num_threads()
    );
    let _ = writeln!(j, "  \"wall_time_s\": {},", jnum(wall_s));
    let _ = writeln!(
        j,
        "  \"levels\": [{}],",
        LEVELS
            .iter()
            .map(|&l| jnum(l))
            .collect::<Vec<_>>()
            .join(",")
    );
    let _ = writeln!(
        j,
        "  \"metrics\": [{}],",
        METRICS
            .iter()
            .map(|m| jstr(m))
            .collect::<Vec<_>>()
            .join(",")
    );
    j.push_str("  \"summary\": [\n");
    for (si, s) in summaries.iter().enumerate() {
        let _ = write!(
            j,
            "    {{\"prior\":{},\"n_ok\":{},\"n_failed\":{},\"median_runtime_s\":{},\"total_runtime_s\":{},\
             \"total_trials\":{},\"trials_per_s\":{},\"median_ess\":{},\"coverage\":{{",
            jstr(prior_name(s.jeffreys)),
            s.n_ok,
            s.n_failed,
            jnum(s.median_runtime_s),
            jnum(s.total_runtime_s),
            s.total_trials,
            jnum(s.total_trials as f64 / s.total_runtime_s.max(1e-12)),
            jnum(s.median_ess)
        );
        for (m, name) in METRICS.iter().enumerate() {
            let covs = s.coverage[m].iter().map(jcov).collect::<Vec<_>>().join(",");
            let _ = write!(
                j,
                "{}{}:[{}]",
                if m > 0 { "," } else { "" },
                jstr(name),
                covs
            );
        }
        j.push_str("},\"ks\":{");
        for (m, name) in METRICS.iter().enumerate() {
            let (d, p) = s.ks[m];
            let _ = write!(
                j,
                "{}{}:{{\"D\":{},\"p\":{}}}",
                if m > 0 { "," } else { "" },
                jstr(name),
                jnum(d),
                jnum(p)
            );
        }
        j.push_str("},\"joint6d_by_population\":{");
        for (
            pi,
            PopulationRow {
                population: p,
                n,
                coverage: cov,
                ks: (d, pv),
            },
        ) in s.by_population.iter().enumerate()
        {
            let _ = write!(
                j,
                "{}{}:{{\"n\":{},\"coverage\":[{}],\"ks\":{{\"D\":{},\"p\":{}}}}}",
                if pi > 0 { "," } else { "" },
                jstr(p.name()),
                n,
                cov.iter().map(jcov).collect::<Vec<_>>().join(","),
                jnum(*d),
                jnum(*pv)
            );
        }
        let _ = writeln!(j, "}}}}{}", if si + 1 < summaries.len() { "," } else { "" });
    }
    j.push_str("  ],\n  \"objects\": [\n");
    for (oi, o) in objects.iter().enumerate() {
        let t = &o.truth;
        let _ = write!(
            j,
            "    {{\"index\":{},\"seed\":{},\"population\":{},\"epoch_mjd_tt\":{},\"elongation_deg\":{},\
             \"truth\":{{\"rho1_au\":{},\"a_au\":{},\"inv_a\":{},\"e\":{},\"i_deg\":{}}},\"chi2_truth\":{},\"runs\":[",
            o.index,
            o.seed,
            jstr(t.population.name()),
            jnum(t.epoch.mjd_tt()),
            jnum(t.elongation_deg),
            jnum(t.params[0]),
            jnum(1.0 / t.params[1]),
            jnum(t.params[1]),
            jnum(t.params[2]),
            jnum(t.params[3]),
            jnum(o.chi2_truth)
        );
        for (ri, r) in o.runs.iter().enumerate() {
            let ranks = r
                .ranks
                .iter()
                .map(|&x| jnum(x))
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(
                j,
                "{}{{\"prior\":{},\"error\":{},\"runtime_s\":{},\"n_trials\":{},\"n_samples\":{},\"ess\":{},\
                 \"best_chi2\":{},\"ranks\":[{}]}}",
                if ri > 0 { "," } else { "" },
                jstr(prior_name(r.jeffreys)),
                r.error.as_deref().map_or("null".into(), jstr),
                jnum(r.runtime_s),
                r.n_trials,
                r.n_samples,
                jnum(r.ess),
                jnum(r.best_chi2),
                ranks
            );
        }
        let _ = writeln!(j, "]}}{}", if oi + 1 < objects.len() { "," } else { "" });
    }
    j.push_str("  ]\n}\n");
    j
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let ephem = AnalyticalEphemeris::new();
    let catalog = ObservatoryCatalog::builtin();
    let site = catalog
        .get(SITE)
        .expect("F51 in builtin observatory catalog");
    let prop = UniversalTwoBody::new(GM_SUN);
    let mut master = ChaCha8Rng::seed_from_u64(args.seed);

    eprintln!(
        "sbc_calibration: {} objects x {} prior(s), K = {}, T = {}, {} rayon threads",
        args.n_objects,
        args.priors.len(),
        args.n_samples,
        args.max_trials,
        rayon::current_num_threads()
    );
    let wall = Instant::now();
    let mut objects = Vec::with_capacity(args.n_objects);
    for idx in 0..args.n_objects {
        let obj_seed: u64 = master.random();
        let mut rng = ChaCha8Rng::seed_from_u64(obj_seed);
        let pop = Population::ALL[rng.random_range(0..Population::ALL.len())];
        let (truth, tracklet) = match simulate(idx, pop, &args, &mut rng, &ephem, site, &prop) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("  object {idx}: simulation failed: {e}");
                continue;
            }
        };
        let chi2_truth = chi2_of(&truth.state, truth.epoch, &tracklet, &prop).unwrap_or(f64::NAN);
        let mut runs = Vec::with_capacity(args.priors.len());
        for &jeffreys in &args.priors {
            let cfg = RangingConfig {
                method: RangingMethod::Automatic,
                n_samples: args.n_samples,
                max_trials: args.max_trials,
                // Common random numbers across priors: same seed for both runs.
                seed: obj_seed ^ 0x5BC0_CA11_B4A7_E000,
                prior: PriorConfig {
                    use_jeffreys_prior: jeffreys,
                    ..PriorConfig::default()
                },
                ..RangingConfig::default()
            };
            let start = Instant::now();
            let res =
                statistical_ranging(&tracklet.set, &tracklet.observers, truth.epoch, &prop, &cfg);
            let runtime_s = start.elapsed().as_secs_f64();
            let run = match res {
                Ok(ens) if chi2_truth.is_finite() => {
                    summarize(jeffreys, &ens, &truth, chi2_truth, runtime_s)
                }
                Ok(ens) => RunResult {
                    jeffreys,
                    error: Some("truth chi2 not computable".into()),
                    runtime_s,
                    n_trials: ens.n_trials,
                    n_samples: ens.samples.len(),
                    ess: f64::NAN,
                    best_chi2: ens.best_chi2,
                    ranks: [f64::NAN; 5],
                    covered: [[false; 5]; 5],
                },
                Err(e) => RunResult {
                    jeffreys,
                    error: Some(e.to_string()),
                    runtime_s,
                    n_trials: 0,
                    n_samples: 0,
                    ess: f64::NAN,
                    best_chi2: f64::NAN,
                    ranks: [f64::NAN; 5],
                    covered: [[false; 5]; 5],
                },
            };
            if let Some(e) = &run.error {
                eprintln!(
                    "  object {idx} ({}, {}): ranging failed: {e}",
                    pop.name(),
                    prior_name(jeffreys)
                );
            }
            runs.push(run);
        }
        let done = idx + 1;
        if done % 10 == 0 || done == args.n_objects {
            eprintln!(
                "  {done}/{} objects, {:.1} s",
                args.n_objects,
                wall.elapsed().as_secs_f64()
            );
        }
        objects.push(ObjectResult {
            index: idx,
            seed: obj_seed,
            truth,
            chi2_truth,
            runs,
        });
    }
    let wall_s = wall.elapsed().as_secs_f64();

    let summaries: Vec<VariantSummary> = args
        .priors
        .iter()
        .map(|&jf| summarize_variant(jf, &objects))
        .collect();
    print_markdown(&args, &summaries, wall_s);

    if let Some(path) = &args.out_json {
        let json = json_report(&args, &summaries, &objects, wall_s);
        match std::fs::write(path, json) {
            Ok(()) => eprintln!("wrote {path}"),
            Err(e) => {
                eprintln!("error: cannot write {path}: {e}");
                std::process::exit(1);
            }
        }
    }
}
