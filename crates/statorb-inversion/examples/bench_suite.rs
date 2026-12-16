//! statorb throughput and accuracy benchmark.
//!
//! Run with: `cargo run --release -p statorb-inversion --example bench_suite`

use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use statorb_core::elements::keplerian_to_cartesian;
use statorb_core::{
    CartesianElements, Epoch, Frame, KeplerianElements, TimeScale, ARCSEC_TO_RAD, DEG_TO_RAD,
    GM_SUN,
};
use statorb_dynamics::{
    propagate_batch, BulirschStoer, ForceConfig, GaussRadau15, NBodyForceModel, Propagator,
    TwoBodyForceModel, UniversalTwoBody,
};
use statorb_ephem::{
    observer_heliocentric_state, AnalyticalEphemeris, Body, ObservatoryCatalog, PlanetaryEphemeris,
};
use statorb_inversion::lsq::predict_sky;
use statorb_inversion::ranging::{statistical_ranging, RangingConfig, RangingMethod};
use statorb_io::{Observation, ObservationSet};

fn random_orbits(n: usize, seed: u64) -> Vec<CartesianElements> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let k = KeplerianElements {
                a: rng.random_range(1.8..3.5),
                e: rng.random_range(0.0..0.3),
                i: rng.random_range(0.0..30.0) * DEG_TO_RAD,
                omega_node: rng.random_range(0.0..360.0) * DEG_TO_RAD,
                arg_peri: rng.random_range(0.0..360.0) * DEG_TO_RAD,
                mean_anom: rng.random_range(0.0..360.0) * DEG_TO_RAD,
            };
            keplerian_to_cartesian(&k, GM_SUN)
                .expect("orbit")
                .in_frame(Frame::Equatorial)
        })
        .collect()
}

fn report(name: &str, n: usize, unit: &str, secs: f64, ok: usize) {
    println!(
        "{name:<44} {n:>8} {unit:<12} {secs:>9.3} s  {:>12.0} {unit}/s  ({ok}/{n} ok)",
        n as f64 / secs
    );
}

fn energy(s: &CartesianElements) -> f64 {
    0.5 * s.vel.norm_sq() - GM_SUN / s.pos.norm()
}

fn main() {
    println!(
        "statorb benchmark suite ({} rayon threads)\n",
        rayon::current_num_threads()
    );
    let ephem = AnalyticalEphemeris::new();
    let t0 = Epoch::from_mjd(61_000.0, TimeScale::Tt);
    let two_body = UniversalTwoBody::new(GM_SUN);
    let force = NBodyForceModel::new(&ephem, ForceConfig::default(), Frame::Equatorial);
    let ias15 = GaussRadau15::new(&force);

    // 1. Batch two-body propagation.
    let orbits = random_orbits(10_000, 1);
    let start = Instant::now();
    let out = propagate_batch(&two_body, &orbits, t0, t0.add_days(365.25));
    let secs = start.elapsed().as_secs_f64();
    report(
        "Batch 2-body propagation (1 yr)",
        orbits.len(),
        "orbits",
        secs,
        out.iter().filter(|r| r.is_ok()).count(),
    );

    // 2. Batch N-body IAS15 propagation.
    let nb = &orbits[..500];
    let start = Instant::now();
    let out = propagate_batch(&ias15, nb, t0, t0.add_days(30.0));
    let secs = start.elapsed().as_secs_f64();
    report(
        "Batch N-body IAS15 propagation (30 d)",
        nb.len(),
        "orbits",
        secs,
        out.iter().filter(|r| r.is_ok()).count(),
    );

    // 3. Batch topocentric ephemerides (light-time corrected, two-body).
    let cat = ObservatoryCatalog::builtin();
    let site = cat.get("F51").expect("F51");
    let t_obs = t0.add_days(10.0);
    let observer =
        observer_heliocentric_state(site, t_obs, &ephem, Frame::Equatorial).expect("observer");
    let start = Instant::now();
    let ok = orbits
        .par_iter()
        .filter(|s| predict_sky(s, t0, t_obs, &observer, &two_body, true).is_ok())
        .count();
    let secs = start.elapsed().as_secs_f64();
    report(
        "Batch topocentric ephemerides",
        orbits.len(),
        "ephemerides",
        secs,
        ok,
    );

    // 4. Parallel statistical ranging on a synthetic 4-observation tracklet.
    let truth = orbits[0];
    let sigma = 0.2 * ARCSEC_TO_RAD;
    let obs: Vec<Observation> = (0..4)
        .map(|k| {
            let t = t0.add_days(0.5 * k as f64);
            let o =
                observer_heliocentric_state(site, t, &ephem, Frame::Equatorial).expect("observer");
            let (ra, dec) = predict_sky(&truth, t0, t, &o, &two_body, true).expect("predict");
            Observation {
                designation: "BENCH".into(),
                epoch: t,
                ra_rad: ra,
                dec_rad: dec,
                sigma_ra_rad: sigma,
                sigma_dec_rad: sigma,
                corr_ra_dec: 0.0,
                mag: None,
                mag_band: None,
                mag_sigma: None,
                obs_code: "F51".into(),
                catalog_code: None,
                observer_offset_au: None,
                observer_offset_is_heliocentric: false,
                active: true,
            }
        })
        .collect();
    let set = ObservationSet::new("BENCH", obs);
    let observers: Vec<_> = set
        .observations
        .iter()
        .map(|o| {
            observer_heliocentric_state(site, o.epoch, &ephem, Frame::Equatorial).expect("observer")
        })
        .collect();
    let cfg = RangingConfig {
        method: RangingMethod::MonteCarlo,
        n_samples: 100_000,
        max_trials: 100_000,
        rho1_bounds: (0.05, 8.0),
        ..RangingConfig::default()
    };
    let start = Instant::now();
    match statistical_ranging(&set, &observers, t0, &two_body, &cfg) {
        Ok(ens) => {
            let secs = start.elapsed().as_secs_f64();
            report(
                "Parallel statistical ranging (Monte Carlo)",
                ens.n_trials,
                "trials",
                secs,
                ens.samples.len(),
            );
            println!(
                "{:<44} accepted {} samples, best chi2 {:.3}",
                "",
                ens.samples.len(),
                ens.best_chi2
            );
        }
        Err(e) => println!("Parallel statistical ranging failed: {e}"),
    }

    // 5a. IAS15 vs Bulirsch-Stoer, 1 year N-body.
    println!();
    let t1 = t0.add_days(365.25);
    let bs = BulirschStoer::new(&force).with_tolerance(1e-13);
    let mut max_diff: f64 = 0.0;
    let start = Instant::now();
    for s in &orbits[..20] {
        let a = ias15.propagate_state(s, t0, t1).expect("ias15");
        let b = bs.propagate_state(s, t0, t1).expect("bs");
        max_diff = max_diff.max((a.pos - b.pos).norm());
    }
    println!(
        "IAS15 vs Bulirsch-Stoer, 1 yr N-body (20 orbits): max |dr| = {max_diff:.3e} AU  ({:.3} s)",
        start.elapsed().as_secs_f64()
    );

    // 5b. Energy conservation, 10 years two-body with IAS15.
    let kepler = TwoBodyForceModel { mu: GM_SUN };
    let ias_2b = GaussRadau15::new(&kepler);
    let t10 = t0.add_days(3652.5);
    let mut max_de: f64 = 0.0;
    for s in &orbits[..20] {
        let e0 = energy(s);
        let s1 = ias_2b.propagate_state(s, t0, t10).expect("ias15 2-body");
        max_de = max_de.max(((energy(&s1) - e0) / e0).abs());
    }
    println!("IAS15 10 yr two-body energy conservation (20 orbits): max |dE/E| = {max_de:.3e}");

    // Sanity: the analytical ephemeris is used throughout.
    let earth = ephem
        .body_state_heliocentric(Body::Earth, t0, Frame::Equatorial)
        .expect("earth");
    println!(
        "(Earth heliocentric distance at MJD {:.1}: {:.6} AU)",
        t0.mjd_tt(),
        earth.pos().norm()
    );
}
