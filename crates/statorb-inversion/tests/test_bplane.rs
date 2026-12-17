//! Integration smoke test for `statorb_inversion::bplane`.

#![forbid(unsafe_code)]

use statorb_inversion::bplane;
use statorb_inversion::{OrbitEnsemble, SampleOrbit};

#[test]
fn test_ensemble_default_wrapper_smoke() {
    use statorb_core::constants::{AU_KM, DAY_SEC};
    use statorb_core::{CartesianElements, Epoch, Frame, Orbit, OrbitalElements, TimeScale, Vec3};
    use statorb_ephem::{AnalyticalEphemeris, Body, PlanetaryEphemeris};

    let ephem = AnalyticalEphemeris::new();
    let epoch0 = Epoch::from_calendar(2028, 1, 1.0, TimeScale::Tt).expect("valid date");
    let to_epoch = epoch0.add_days(5.0);
    let earth = ephem
        .body_state_heliocentric(Body::Earth, epoch0, Frame::Ecliptic)
        .expect("earth");

    // Place a single safe non-impacting clone 0.5 AU away so the default wrapper runs quickly.
    let state = CartesianElements::new(
        earth.pos() + Vec3::new(0.5, 0.0, 0.0),
        earth.vel() + Vec3::new(0.0, 5.0 * DAY_SEC / AU_KM, 0.0),
        Frame::Ecliptic,
    );
    let orbit = Orbit::new("safe", epoch0, OrbitalElements::Cartesian(state));
    let ensemble = OrbitEnsemble {
        designation: "SAFE".into(),
        epoch: epoch0,
        samples: vec![SampleOrbit {
            orbit,
            chi2: 0.0,
            weight: 1.0,
            rho1_au: 0.5,
            rho2_au: 0.5,
        }],
        best_chi2: 0.0,
        n_trials: 1,
        acceptance_rate: 1.0,
    };

    let res =
        bplane::compute_ensemble_impact_probability(&ensemble, to_epoch, Body::Earth, 22.0, &ephem)
            .expect("default wrapper");
    assert_eq!(res.impact_probability, 0.0);
    assert_eq!(res.n_impacts, 0);
    assert_eq!(res.torino_scale, 0);
    assert_eq!(res.palermo_scale, f64::NEG_INFINITY);
}
