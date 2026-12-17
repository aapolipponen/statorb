//! Integration tests for `statorb_inversion::joint_mass`.

#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use statorb_core::constants::{ARCSEC_TO_RAD, DEG_TO_RAD, GM_SUN, TWO_PI};
use statorb_core::elements::keplerian_to_cartesian;
use statorb_core::{CartesianElements, Epoch, Frame, KeplerianElements, TimeScale, Vec3};
use statorb_dynamics::{ForceConfig, GaussRadau15, NBodyForceModel, Propagator};
use statorb_ephem::{
    apply_solar_deflection, AnalyticalEphemeris, Body, ObserverState, PlanetaryEphemeris,
};
use statorb_inversion::joint_mass::{
    estimate_joint_asteroid_masses, JointMassConfig, JointPerturberForceModel,
    PerturberEphemerisTable, PerturberSpec, TestAsteroidDataset,
};
use statorb_inversion::lsq::{predict_sky_with_range, radec_from_vector, unit_vector_from_radec};
use statorb_io::{Observation, ObservationSet};

fn sample_standard_normal<R: Rng>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (TWO_PI * u2).cos()
}

fn main_belt_force_config() -> ForceConfig {
    ForceConfig {
        perturbers: vec![
            Body::Venus,
            Body::Earth,
            Body::Mars,
            Body::Jupiter,
            Body::Saturn,
        ],
        relativity: true,
        ..ForceConfig::default()
    }
}

fn make_ceres_vesta_perturbers(epoch0: Epoch) -> (PerturberSpec, PerturberSpec) {
    // Perturber A: Ceres-like main-belt asteroid (m = 5.0e-10 M_sun)
    let kep_a = KeplerianElements {
        a: 2.767,
        e: 0.076,
        i: 10.59 * DEG_TO_RAD,
        omega_node: 80.3 * DEG_TO_RAD,
        arg_peri: 73.6 * DEG_TO_RAD,
        mean_anom: 35.0 * DEG_TO_RAD,
    };
    let state_a = keplerian_to_cartesian(&kep_a, GM_SUN).expect("valid Ceres-like orbit");

    // Perturber B: Vesta-like inner main-belt asteroid (m = 1.3e-10 M_sun)
    let kep_b = KeplerianElements {
        a: 2.362,
        e: 0.089,
        i: 7.14 * DEG_TO_RAD,
        omega_node: 103.8 * DEG_TO_RAD,
        arg_peri: 151.2 * DEG_TO_RAD,
        mean_anom: 195.0 * DEG_TO_RAD,
    };
    let state_b = keplerian_to_cartesian(&kep_b, GM_SUN).expect("valid Vesta-like orbit");

    let spec_a = PerturberSpec {
        name: "PerturberA".into(),
        initial_state: state_a,
        epoch: epoch0,
        initial_mass_solar: 5.0e-10,
        prior_mass_mean: None,
        prior_mass_sigma: None,
    };
    let spec_b = PerturberSpec {
        name: "PerturberB".into(),
        initial_state: state_b,
        epoch: epoch0,
        initial_mass_solar: 1.3e-10,
        prior_mass_mean: None,
        prior_mass_sigma: None,
    };
    (spec_a, spec_b)
}

/// Construct a test asteroid that closely encounters `perturber` at `t_ca` with
/// closest-approach offset `b_offset` (AU) and relative velocity `v_rel` (AU/day),
/// then propagate backward to `epoch0` under the true joint force model to obtain
/// its exact true initial state at `epoch0`.
#[allow(clippy::too_many_arguments)]
fn construct_encounter_asteroid_state(
    perturber: &PerturberSpec,
    t_ca: Epoch,
    epoch0: Epoch,
    b_offset: Vec3,
    v_rel: Vec3,
    true_force: &JointPerturberForceModel<'_>,
    bg_force: &NBodyForceModel<'_>,
) -> CartesianElements {
    let bg_prop = GaussRadau15::new(bg_force).with_epsilon(1e-11);
    let pert_at_ca = bg_prop
        .propagate_state(&perturber.initial_state, perturber.epoch, t_ca)
        .expect("propagate perturber to close approach");

    let state_at_ca = CartesianElements::new(
        pert_at_ca.pos + b_offset,
        pert_at_ca.vel + v_rel,
        Frame::Ecliptic,
    );

    let true_prop = GaussRadau15::new(true_force).with_epsilon(1e-11);
    true_prop
        .propagate_state(&state_at_ca, t_ca, epoch0)
        .expect("back-propagate test asteroid to epoch0")
}

/// Generate synthetic Gaia DR4-like correlated 1 mas astrometry over `arc_days`.
#[allow(clippy::too_many_arguments)]
fn generate_gaia_dataset(
    designation: &str,
    true_state: &CartesianElements,
    perturbed_init: CartesianElements,
    epoch0: Epoch,
    arc_days: f64,
    n_obs: usize,
    sigma_mas: f64,
    true_force: &JointPerturberForceModel<'_>,
    ephem: &dyn PlanetaryEphemeris,
    rng: &mut ChaCha8Rng,
) -> TestAsteroidDataset {
    let prop = GaussRadau15::new(true_force).with_epsilon(1e-11);
    let sigma_rad = sigma_mas * 1e-3 * ARCSEC_TO_RAD;
    let mut observations = Vec::with_capacity(n_obs);
    let mut observers = Vec::with_capacity(n_obs);

    for i in 0..n_obs {
        let frac = i as f64 / (n_obs - 1) as f64;
        let t_obs = epoch0.add_days(frac * arc_days);
        let earth_eq = ephem
            .body_state_heliocentric(Body::Earth, t_obs, Frame::Equatorial)
            .expect("earth heliocentric state");
        let sun_bary_eq = ephem
            .sun_state_barycentric(t_obs, Frame::Equatorial)
            .expect("sun barycentric state");
        let observer = ObserverState {
            epoch: t_obs,
            pos_helio: earth_eq.pos(),
            vel_helio: earth_eq.vel(),
            frame: Frame::Equatorial,
            sun_bary_vel: sun_bary_eq.vel(),
        };

        let (ra_geo, dec_geo, delta) =
            predict_sky_with_range(true_state, epoch0, t_obs, &observer, &prop, true)
                .expect("predict sky");
        // Real Gaia astrometry carries the Sun's GR light deflection (~mas), which the joint
        // mass model applies by default.
        let u_geo = unit_vector_from_radec(ra_geo, dec_geo);
        let u_app = apply_solar_deflection(
            u_geo,
            observer.pos_helio + u_geo * delta,
            observer.pos_helio,
        );
        let (ra_true, dec_true) = radec_from_vector(u_app);

        // Alternating Gaia-like along-scan / across-scan RA-Dec error correlation
        let corr = if i % 2 == 0 { 0.65 } else { -0.55 };
        let z1 = sample_standard_normal(rng);
        let z2 = sample_standard_normal(rng);
        let eps_ra_cos_dec = sigma_rad * z1;
        let eps_dec = sigma_rad * (corr * z1 + (1.0 - corr * corr).sqrt() * z2);

        let ra_obs = (ra_true + eps_ra_cos_dec / dec_true.cos()).rem_euclid(TWO_PI);
        let dec_obs = dec_true + eps_dec;

        observations.push(Observation {
            designation: designation.into(),
            epoch: t_obs,
            ra_rad: ra_obs,
            dec_rad: dec_obs,
            sigma_ra_rad: sigma_rad,
            sigma_dec_rad: sigma_rad,
            corr_ra_dec: corr,
            mag: Some(16.5),
            mag_band: Some("G".into()),
            mag_sigma: Some(0.02),
            obs_code: "258".into(),
            catalog_code: Some("W".into()),
            observer_offset_au: None,
            observer_offset_is_heliocentric: false,
            active: true,
        });
        observers.push(observer);
    }

    TestAsteroidDataset {
        designation: designation.into(),
        initial_state: perturbed_init,
        epoch: epoch0,
        observations: ObservationSet::new(designation, observations),
        observers,
    }
}

#[test]
fn test_perturber_ephemeris_table_sub_mm_accuracy() {
    let ephem = AnalyticalEphemeris::new();
    let force_config = main_belt_force_config();
    let epoch0 = Epoch::from_calendar(2028, 1, 1.0, TimeScale::Tt).expect("valid epoch");
    let t_end = epoch0.add_days(400.0);
    let (spec_a, spec_b) = make_ceres_vesta_perturbers(epoch0);
    let perturbers = [spec_a.clone(), spec_b.clone()];

    let table = PerturberEphemerisTable::build(
        &perturbers,
        epoch0,
        t_end,
        1.0,
        Frame::Ecliptic,
        &force_config,
        &ephem,
    )
    .expect("build perturber ephemeris table");

    assert_eq!(table.n_perturbers(), 2);
    assert_eq!(table.frame(), Frame::Ecliptic);
    let (span_start, span_end) = table.time_span();
    assert!(span_start.mjd_tt() < epoch0.mjd_tt());
    assert!(span_end.mjd_tt() > t_end.mjd_tt());

    let bg = NBodyForceModel::new(&ephem, force_config, Frame::Ecliptic);
    let prop = GaussRadau15::new(&bg).with_epsilon(1e-12);

    // Check mid-interval epochs (off grid nodes) against direct IAS15 integration.
    for &dt in &[0.5, 73.37, 199.5, 341.83, 399.5] {
        let t_check = epoch0.add_days(dt);
        for (idx, spec) in perturbers.iter().enumerate() {
            let direct = prop
                .propagate_state(&spec.initial_state, spec.epoch, t_check)
                .expect("direct propagate");
            let interp_ecl = table
                .position(idx, t_check, Frame::Ecliptic)
                .expect("table lookup ecliptic");
            let err_au = (direct.pos - interp_ecl).norm();
            // 1 mm = 6.68e-15 AU; quintic Hermite on a 1-day grid is well below 1e-12 AU (< 0.15 m)
            // and typically ~1e-15 AU (sub-mm).
            assert!(
                err_au < 1e-12,
                "perturber {idx} at dt={dt}: interpolation error {err_au:.3e} AU exceeds 1e-12 AU"
            );

            let interp_eq = table
                .position(idx, t_check, Frame::Equatorial)
                .expect("table lookup equatorial");
            let direct_eq = Frame::rotate_vec3(direct.pos, Frame::Ecliptic, Frame::Equatorial);
            assert!((direct_eq - interp_eq).norm() < 1e-12);
        }
    }
}

#[test]
fn test_gaia_dr4_joint_two_perturber_four_asteroid_recovery() {
    let ephem = AnalyticalEphemeris::new();
    let force_config = main_belt_force_config();
    let epoch0 = Epoch::from_calendar(2028, 1, 1.0, TimeScale::Tt).expect("valid epoch");
    let arc_days = 400.0;
    let t_end = epoch0.add_days(arc_days);

    let (spec_a_true, spec_b_true) = make_ceres_vesta_perturbers(epoch0);
    let true_masses = [
        spec_a_true.initial_mass_solar,
        spec_b_true.initial_mass_solar,
    ];
    let true_perturbers = [spec_a_true.clone(), spec_b_true.clone()];

    // Build ground-truth perturber table and joint force model.
    let truth_table = PerturberEphemerisTable::build(
        &true_perturbers,
        epoch0,
        t_end,
        1.0,
        Frame::Ecliptic,
        &force_config,
        &ephem,
    )
    .expect("truth ephemeris table");
    let truth_force = JointPerturberForceModel::new(
        &ephem,
        force_config.clone(),
        Frame::Ecliptic,
        &truth_table,
        &true_masses,
    )
    .expect("truth force model")
    .with_softening_au(1e-9);
    let bg_force = NBodyForceModel::new(&ephem, force_config.clone(), Frame::Ecliptic);

    // Construct 4 test asteroids: 2 closely encountering A (~0.012-0.015 AU),
    // 2 closely encountering B (~0.011-0.014 AU) near mid-arc.
    let true_states = [
        construct_encounter_asteroid_state(
            &spec_a_true,
            epoch0.add_days(170.0),
            epoch0,
            Vec3::new(0.012, 0.0, 0.002),
            Vec3::new(0.0, 0.0022, -0.0005),
            &truth_force,
            &bg_force,
        ),
        construct_encounter_asteroid_state(
            &spec_a_true,
            epoch0.add_days(210.0),
            epoch0,
            Vec3::new(0.0, 0.015, -0.003),
            Vec3::new(-0.0021, 0.0, 0.0008),
            &truth_force,
            &bg_force,
        ),
        construct_encounter_asteroid_state(
            &spec_b_true,
            epoch0.add_days(180.0),
            epoch0,
            Vec3::new(-0.010, 0.0015, 0.0),
            Vec3::new(0.0003, 0.0013, 0.0004),
            &truth_force,
            &bg_force,
        ),
        construct_encounter_asteroid_state(
            &spec_b_true,
            epoch0.add_days(220.0),
            epoch0,
            Vec3::new(0.0015, -0.0105, 0.002),
            Vec3::new(0.0013, 0.0002, -0.0004),
            &truth_force,
            &bg_force,
        ),
    ];

    let designations = ["GAIA_T_A1", "GAIA_T_A2", "GAIA_T_B1", "GAIA_T_B2"];
    let mut rng = ChaCha8Rng::seed_from_u64(2026_1216);

    let datasets: Vec<TestAsteroidDataset> = true_states
        .iter()
        .zip(designations.iter())
        .enumerate()
        .map(|(k, (st_true, &desig))| {
            // Perturb initial test-asteroid orbit states so the solver must fit both
            // 6K orbital elements and M masses simultaneously.
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let perturbed_init = CartesianElements::new(
                st_true.pos + Vec3::new(1.2e-5 * sign, -0.8e-5 * sign, 0.6e-5),
                st_true.vel + Vec3::new(-0.9e-7 * sign, 1.1e-7 * sign, -0.5e-7),
                st_true.frame,
            );
            generate_gaia_dataset(
                desig,
                st_true,
                perturbed_init,
                epoch0,
                arc_days,
                36,
                1.0, // 1 mas Gaia-like correlated astrometry
                &truth_force,
                &ephem,
                &mut rng,
            )
        })
        .collect();

    // Start from wrong initial masses (off by -40% and +45%).
    let mut spec_a_init = spec_a_true.clone();
    spec_a_init.initial_mass_solar = 0.60 * true_masses[0];
    let mut spec_b_init = spec_b_true.clone();
    spec_b_init.initial_mass_solar = 1.45 * true_masses[1];
    let init_perturbers = [spec_a_init, spec_b_init];

    let config = JointMassConfig {
        force_config,
        max_lm_iterations: 20,
        run_mcmc: true,
        n_chains: 4,
        n_samples_per_chain: 500,
        n_burnin: 200,
        seed: 777,
        solar_light_deflection: true,
    };

    let result = estimate_joint_asteroid_masses(&init_perturbers, &datasets, &ephem, &config)
        .expect("joint mass inversion should succeed");

    for j in 0..2 {
        println!(
            "{}: true={:.4e} map={:.4e} sigma={:.4e} (rel_err={:.2}%, z={:.2}) mcmc={:.4e}+/-{:.4e} r_hat={:.4}",
            result.perturber_names[j],
            true_masses[j],
            result.map_masses_solar[j],
            result.map_mass_sigmas_solar[j],
            100.0 * (result.map_masses_solar[j] - true_masses[j]).abs() / true_masses[j],
            (result.map_masses_solar[j] - true_masses[j]).abs() / result.map_mass_sigmas_solar[j],
            result.mcmc_mass_means[j],
            result.mcmc_mass_stds[j],
            result.r_hat[j],
        );
    }
    println!(
        "total_chi2={:.2} reduced_chi2={:.4} acceptance_rate={:.3}",
        result.total_chi2, result.reduced_chi2, result.acceptance_rate
    );

    assert_eq!(result.perturber_names, vec!["PerturberA", "PerturberB"]);
    assert_eq!(result.map_masses_solar.len(), 2);
    assert_eq!(result.map_mass_sigmas_solar.len(), 2);
    assert_eq!(result.mass_covariance.len(), 2);
    assert_eq!(result.test_asteroid_states.len(), 4);
    assert_eq!(result.per_asteroid_chi2.len(), 4);
    assert_eq!(result.mcmc_mass_samples.len(), 4 * 500);
    assert_eq!(result.mcmc_mass_means.len(), 2);
    assert_eq!(result.mcmc_mass_stds.len(), 2);
    assert_eq!(result.r_hat.len(), 2);

    // Check covariance symmetry and diagonal consistency.
    assert!(
        (result.mass_covariance[0][1] - result.mass_covariance[1][0]).abs()
            <= 1e-12 * result.map_mass_sigmas_solar[0] * result.map_mass_sigmas_solar[1]
    );
    for j in 0..2 {
        let diag = result.mass_covariance[j][j];
        assert!(diag > 0.0, "covariance diagonal {j} must be positive");
        assert!(
            (diag.sqrt() - result.map_mass_sigmas_solar[j]).abs() <= 1e-15 * diag.sqrt(),
            "sigma[{j}] mismatch with covariance diagonal"
        );
    }

    // Verify both perturber masses recovered to < 5% relative error and within 2.5 sigma.
    for j in 0..2 {
        let m_true = true_masses[j];
        let m_map = result.map_masses_solar[j];
        let sigma = result.map_mass_sigmas_solar[j];
        let rel_err = (m_map - m_true).abs() / m_true;
        let z_score = (m_map - m_true).abs() / sigma;

        assert!(
            rel_err < 0.05,
            "perturber {} MAP mass {:.4e} vs true {:.4e} (rel err {:.2}% >= 5%)",
            result.perturber_names[j],
            m_map,
            m_true,
            100.0 * rel_err
        );
        assert!(
            z_score < 2.5,
            "perturber {} z-score {:.2} >= 2.5 (MAP {:.4e}, true {:.4e}, sigma {:.4e})",
            result.perturber_names[j],
            z_score,
            m_map,
            m_true,
            sigma
        );

        // Verify MCMC convergence and consistency with MAP.
        assert!(
            result.r_hat[j] < 1.15,
            "perturber {} split R_hat = {:.4} >= 1.15",
            result.perturber_names[j],
            result.r_hat[j]
        );
        let mcmc_rel_err = (result.mcmc_mass_means[j] - m_true).abs() / m_true;
        assert!(
            mcmc_rel_err < 0.05,
            "perturber {} MCMC mean {:.4e} vs true {:.4e} (rel err {:.2}% >= 5%)",
            result.perturber_names[j],
            result.mcmc_mass_means[j],
            m_true,
            100.0 * mcmc_rel_err
        );
        assert!(
            result.mcmc_mass_stds[j] > 0.25 * sigma && result.mcmc_mass_stds[j] < 2.5 * sigma,
            "perturber {} MCMC std {:.4e} inconsistent with Fisher sigma {:.4e}",
            result.perturber_names[j],
            result.mcmc_mass_stds[j],
            sigma
        );
    }

    // Verify clean chi^2 convergence and healthy MCMC acceptance rate.
    let sum_per_chi2: f64 = result.per_asteroid_chi2.iter().sum();
    assert!((sum_per_chi2 - result.total_chi2).abs() < 1e-9);
    assert!(
        result.reduced_chi2 > 0.5 && result.reduced_chi2 < 1.8,
        "unexpected reduced_chi2 = {:.4} (total_chi2 = {:.2})",
        result.reduced_chi2,
        result.total_chi2
    );
    assert!(
        result.acceptance_rate > 0.05 && result.acceptance_rate < 0.65,
        "unexpected MCMC acceptance_rate = {:.4}",
        result.acceptance_rate
    );
}

#[test]
fn test_joint_mass_map_only_and_gaussian_prior() {
    let ephem = AnalyticalEphemeris::new();
    let force_config = main_belt_force_config();
    let epoch0 = Epoch::from_calendar(2028, 1, 1.0, TimeScale::Tt).expect("valid epoch");
    let arc_days = 360.0;
    let t_end = epoch0.add_days(arc_days);

    let (spec_a_true, _) = make_ceres_vesta_perturbers(epoch0);
    let m_true = spec_a_true.initial_mass_solar;

    let truth_table = PerturberEphemerisTable::build(
        std::slice::from_ref(&spec_a_true),
        epoch0,
        t_end,
        1.0,
        Frame::Ecliptic,
        &force_config,
        &ephem,
    )
    .expect("truth table");
    let true_mass_arr = [m_true];
    let truth_force = JointPerturberForceModel::new(
        &ephem,
        force_config.clone(),
        Frame::Ecliptic,
        &truth_table,
        &true_mass_arr,
    )
    .expect("truth force");
    let bg_force = NBodyForceModel::new(&ephem, force_config.clone(), Frame::Ecliptic);

    let st_true = construct_encounter_asteroid_state(
        &spec_a_true,
        epoch0.add_days(165.0),
        epoch0,
        Vec3::new(0.015, 0.0, 0.002),
        Vec3::new(0.0, 0.0025, -0.0004),
        &truth_force,
        &bg_force,
    );
    let mut rng = ChaCha8Rng::seed_from_u64(999);
    let ds = generate_gaia_dataset(
        "PRIOR_TEST_1",
        &st_true,
        st_true,
        epoch0,
        arc_days,
        24,
        2.0,
        &truth_force,
        &ephem,
        &mut rng,
    );

    let config = JointMassConfig {
        force_config,
        max_lm_iterations: 15,
        run_mcmc: false,
        ..JointMassConfig::default()
    };

    // Fit without prior.
    let mut spec_flat = spec_a_true.clone();
    spec_flat.initial_mass_solar = 0.75 * m_true;
    let res_flat = estimate_joint_asteroid_masses(
        std::slice::from_ref(&spec_flat),
        std::slice::from_ref(&ds),
        &ephem,
        &config,
    )
    .expect("MAP-only flat prior fit");

    assert!(res_flat.mcmc_mass_samples.is_empty());
    assert!(res_flat.mcmc_mass_means.is_empty());
    assert!(res_flat.mcmc_mass_stds.is_empty());
    assert!(res_flat.r_hat.is_empty());
    assert_eq!(res_flat.acceptance_rate, 0.0);

    // Fit with informative Gaussian prior centered at true mass.
    let prior_sigma = 0.5 * res_flat.map_mass_sigmas_solar[0];
    let mut spec_prior = spec_flat;
    spec_prior.prior_mass_mean = Some(m_true);
    spec_prior.prior_mass_sigma = Some(prior_sigma);

    let res_prior = estimate_joint_asteroid_masses(
        std::slice::from_ref(&spec_prior),
        std::slice::from_ref(&ds),
        &ephem,
        &config,
    )
    .expect("MAP-only Gaussian prior fit");

    // Informative prior must strictly reduce posterior uncertainty.
    assert!(
        res_prior.map_mass_sigmas_solar[0] < res_flat.map_mass_sigmas_solar[0],
        "prior sigma ({:.4e}) did not shrink posterior sigma ({:.4e} vs {:.4e})",
        prior_sigma,
        res_prior.map_mass_sigmas_solar[0],
        res_flat.map_mass_sigmas_solar[0]
    );
    assert!(res_prior.map_mass_sigmas_solar[0] < prior_sigma);
}

#[test]
fn test_joint_mass_validation_errors() {
    let ephem = AnalyticalEphemeris::new();
    let epoch0 = Epoch::from_calendar(2028, 1, 1.0, TimeScale::Tt).expect("valid epoch");
    let (mut spec_a, _) = make_ceres_vesta_perturbers(epoch0);
    let config = JointMassConfig {
        run_mcmc: false,
        ..JointMassConfig::default()
    };

    // Empty perturbers
    assert!(estimate_joint_asteroid_masses(&[], &[], &ephem, &config).is_err());

    // Empty datasets
    assert!(
        estimate_joint_asteroid_masses(std::slice::from_ref(&spec_a), &[], &ephem, &config)
            .is_err()
    );

    // Non-positive initial mass
    spec_a.initial_mass_solar = 0.0;
    let empty_ds = TestAsteroidDataset {
        designation: "EMPTY".into(),
        initial_state: spec_a.initial_state,
        epoch: epoch0,
        observations: ObservationSet::new("EMPTY", Vec::new()),
        observers: Vec::new(),
    };
    assert!(estimate_joint_asteroid_masses(
        std::slice::from_ref(&spec_a),
        std::slice::from_ref(&empty_ds),
        &ephem,
        &config
    )
    .is_err());

    // Incomplete Gaussian prior (mean without sigma)
    spec_a.initial_mass_solar = 5.0e-10;
    spec_a.prior_mass_mean = Some(5.0e-10);
    spec_a.prior_mass_sigma = None;
    assert!(estimate_joint_asteroid_masses(
        std::slice::from_ref(&spec_a),
        std::slice::from_ref(&empty_ds),
        &ephem,
        &config
    )
    .is_err());

    // Fewer than 3 active observations
    spec_a.prior_mass_mean = None;
    assert!(estimate_joint_asteroid_masses(
        std::slice::from_ref(&spec_a),
        std::slice::from_ref(&empty_ds),
        &ephem,
        &config
    )
    .is_err());
}
