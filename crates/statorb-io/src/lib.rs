//! Astrometric & orbital catalog I/O:
//! ADES (PSV & XML), MPC 80-column, Gaia DR3/DR4, DES, MPCORB, AstOrb, OpenOrb .orb,
//! plus Vereš et al. (2017) & Eggl et al. (2020) astrometric debiasing & weighting.

#![forbid(unsafe_code)]

pub mod ades;
pub mod catalogs;
pub mod eggl2020;
pub mod gaia;
pub mod mpc;
mod util;
pub mod weighting;

use serde::{Deserialize, Serialize};
use statorb_core::{Epoch, Result, StatOrbError, Vec3};

pub use ades::{
    parse_ades_psv, parse_ades_psv_file, parse_ades_xml, parse_ades_xml_file, write_ades_psv,
    write_ades_xml,
};
pub use catalogs::{
    parse_astorb, parse_astorb_file, parse_des_orbits, parse_des_orbits_file, parse_mpcorb,
    parse_mpcorb_file, parse_oorb_conf, parse_oorb_conf_file, write_des_orbits,
};
pub use eggl2020::{ang2pix_nest, Eggl2020Bias, Eggl2020Table};
pub use gaia::{
    combine_gaia_covariances, parse_gaia_csv, parse_gaia_csv_file,
    parse_gaia_csv_with_sun_barycentric,
};
pub use mpc::{
    pack_mpc_date, pack_mpc_designation, parse_mpc80, parse_mpc80_file, unpack_mpc_date,
    unpack_mpc_designation, write_mpc80,
};
pub use weighting::{
    ang2pix_ring, apply_eggl2020_debiasing, apply_eggl2020_debiasing_with_table,
    apply_veres2017_weights, classify_star_catalog, veres2017_uncertainties, HealpixBiasEntry,
    NoopDebiaser, StarCatalogClass, StarCatalogDebiaser, TableDebiaser,
};

/// Single optical/spacecraft astrometric observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub designation: String,
    pub epoch: Epoch,
    pub ra_rad: f64,
    pub dec_rad: f64,
    pub sigma_ra_rad: f64,  // uncertainty in RA*cos(Dec) (radians)
    pub sigma_dec_rad: f64, // uncertainty in Dec (radians)
    pub corr_ra_dec: f64,   // RA-Dec error correlation in [-1, 1]
    pub mag: Option<f64>,
    pub mag_band: Option<String>,
    pub mag_sigma: Option<f64>,
    pub obs_code: String, // 3-char MPC observatory code (e.g., "500", "F51", "258")
    pub catalog_code: Option<String>,
    /// Optional explicit spacecraft/roving observer heliocentric or geocentric offset (AU, ICRF).
    pub observer_offset_au: Option<Vec3>,
    pub observer_offset_is_heliocentric: bool,
    pub active: bool, // mask flag for outlier rejection
}

/// Collection of observations for a single object (sorted chronologically).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationSet {
    pub designation: String,
    pub observations: Vec<Observation>,
}

impl ObservationSet {
    pub fn new(designation: impl Into<String>, mut observations: Vec<Observation>) -> Self {
        observations.sort_by(|a, b| {
            a.epoch
                .mjd_tt()
                .partial_cmp(&b.epoch.mjd_tt())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Self {
            designation: designation.into(),
            observations,
        }
    }

    pub fn active_count(&self) -> usize {
        self.observations.iter().filter(|o| o.active).count()
    }

    pub fn arc_days(&self) -> f64 {
        let mut iter = self.observations.iter().filter(|o| o.active);
        let Some(first) = iter.next() else {
            return 0.0;
        };
        let last = iter.next_back().unwrap_or(first);
        last.epoch.sub_days(first.epoch)
    }

    /// Serialize this `ObservationSet` to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| StatOrbError::Parse(format!("failed to serialize ObservationSet: {e}")))
    }

    /// Deserialize an `ObservationSet` from JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json)
            .map_err(|e| StatOrbError::Parse(format!("failed to parse ObservationSet JSON: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use statorb_core::{
        CartesianElements, CometaryElements, Frame, KeplerianElements, Orbit, OrbitalElements,
        TimeScale, ARCSEC_TO_RAD, AU_KM, DEG_TO_RAD,
    };

    #[test]
    fn test_mpc_designation_pack_unpack() {
        let cases = [
            ("K08K42V", "2008 KV42"),
            ("00001", "1"),
            ("99999", "99999"),
            ("A0000", "100000"),
            ("A0001", "100001"),
            ("z9999", "619999"),
            ("~0000", "620000"),
            ("~0001", "620001"),
            ("K24A00A", "2024 AA"),
            ("J95X01A", "1995 XA1"),
            ("K07AA0B", "2007 AB100"),
            ("K07Aa0B", "2007 AB360"),
            ("PLS2040", "2040 P-L"),
            ("T2S1010", "1010 T-2"),
            ("0001P", "1P"),
        ];

        for (packed, unpacked) in cases {
            assert_eq!(unpack_mpc_designation(packed), unpacked, "unpack {packed}");
            assert_eq!(
                pack_mpc_designation(unpacked).unwrap(),
                packed,
                "pack {unpacked}"
            );
        }
    }

    fn fixture_path(rel: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel)
    }

    #[test]
    fn test_parse_real_k08k42v_lsl_mpc() {
        let path = fixture_path("tests/fixtures/K08K42V_lsl.mpc");
        let sets = parse_mpc80_file(&path).expect("parse K08K42V_lsl.mpc");
        assert_eq!(sets.len(), 1);
        let set = &sets[0];
        assert_eq!(set.designation, "2008 KV42");
        assert_eq!(set.observations.len(), 15);
        assert_eq!(set.active_count(), 15);

        // First observation: 2008 05 31.35234, RA 16 54 34.36, Dec +19 22 53.0, mag 23.7 r, stn 568
        let first = &set.observations[0];
        let (y, m, d) = first.epoch.to_calendar(TimeScale::Utc);
        assert_eq!((y, m), (2008, 5));
        assert!((d - 31.35234).abs() < 1e-6);

        let expected_ra = ((16.0 + 54.0 / 60.0 + 34.36 / 3600.0) * 15.0) * DEG_TO_RAD;
        let expected_dec = (19.0 + 22.0 / 60.0 + 53.0 / 3600.0) * DEG_TO_RAD;
        assert!((first.ra_rad - expected_ra).abs() < 1e-12);
        assert!((first.dec_rad - expected_dec).abs() < 1e-12);
        assert_eq!(first.mag, Some(23.7));
        assert_eq!(first.mag_band.as_deref(), Some("r"));
        assert_eq!(first.obs_code, "568");

        // Fourth observation: no mag, stn 807
        let fourth = &set.observations[3];
        assert_eq!(fourth.mag, None);
        assert_eq!(fourth.mag_band, None);
        assert_eq!(fourth.obs_code, "807");

        // Seventh observation: stn 696
        assert_eq!(set.observations[6].obs_code, "696");

        // Last observation: 2008 07 08.15439, stn 807
        let last = set.observations.last().unwrap();
        let (ly, lm, ld) = last.epoch.to_calendar(TimeScale::Utc);
        assert_eq!((ly, lm), (2008, 7));
        assert!((ld - 8.15439).abs() < 1e-6);
        assert_eq!(last.obs_code, "807");
        assert!((set.arc_days() - 37.80205).abs() < 1e-4);
    }

    #[test]
    fn test_parse_real_k08k42v_ranging_mpc() {
        let path = fixture_path("tests/fixtures/K08K42V_ranging.mpc");
        let sets = parse_mpc80_file(&path).expect("parse K08K42V_ranging.mpc");
        assert_eq!(sets.len(), 1);
        let set = &sets[0];
        assert_eq!(set.designation, "2008 KV42");
        assert_eq!(set.observations.len(), 3);
        assert_eq!(set.active_count(), 3);
        assert!(set.observations.iter().all(|o| o.obs_code == "568"));
    }

    #[test]
    fn test_mpc80_roundtrip_and_negative_dec_and_spacecraft() {
        let obs_ground = Observation {
            designation: "2008 KV42".into(),
            epoch: Epoch::from_calendar(2008, 5, 31.35234, TimeScale::Utc).unwrap(),
            ra_rad: 253.643_166_67 * DEG_TO_RAD,
            dec_rad: -0.254_166_67 * DEG_TO_RAD, // -00 15 15.00 (tests negative 0-deg edge case)
            sigma_ra_rad: 0.2 * ARCSEC_TO_RAD,
            sigma_dec_rad: 0.2 * ARCSEC_TO_RAD,
            corr_ra_dec: 0.0,
            mag: Some(23.7),
            mag_band: Some("r".into()),
            mag_sigma: None,
            obs_code: "568".into(),
            catalog_code: Some("W".into()),
            observer_offset_au: None,
            observer_offset_is_heliocentric: false,
            active: true,
        };
        let obs_spacecraft = Observation {
            designation: "2008 KV42".into(),
            epoch: Epoch::from_calendar(2008, 6, 1.500_000, TimeScale::Utc).unwrap(),
            ra_rad: 12.345_678 * DEG_TO_RAD,
            dec_rad: 19.381_388_89 * DEG_TO_RAD,
            sigma_ra_rad: 0.2 * ARCSEC_TO_RAD,
            sigma_dec_rad: 0.2 * ARCSEC_TO_RAD,
            corr_ra_dec: 0.0,
            mag: Some(18.45),
            mag_band: Some("V".into()),
            mag_sigma: None,
            obs_code: "C51".into(),
            catalog_code: Some("V".into()),
            observer_offset_au: Some(Vec3::new(0.001_234_56, -0.002_345_67, 0.000_987_65)),
            observer_offset_is_heliocentric: false,
            active: true,
        };

        let set = ObservationSet::new(
            "2008 KV42",
            vec![obs_ground.clone(), obs_spacecraft.clone()],
        );
        let mpc_text = write_mpc80(&set);
        for line in mpc_text.lines() {
            assert_eq!(line.len(), 80, "MPC line must be 80 chars: '{line}'");
        }

        let parsed = parse_mpc80(&mpc_text).expect("re-parse MPC80");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].observations.len(), 2);

        for (orig, back) in set.observations.iter().zip(parsed[0].observations.iter()) {
            assert_eq!(orig.designation, back.designation);
            assert_eq!(orig.obs_code, back.obs_code);
            assert_eq!(orig.catalog_code, back.catalog_code);
            assert!((orig.epoch.mjd_tt() - back.epoch.mjd_tt()).abs() < 1e-5);
            assert!(
                (orig.ra_rad - back.ra_rad).abs() < 1e-7,
                "RA diff: {}",
                (orig.ra_rad - back.ra_rad).abs()
            );
            assert!(
                (orig.dec_rad - back.dec_rad).abs() < 1e-7,
                "Dec diff: {}",
                (orig.dec_rad - back.dec_rad).abs()
            );
            assert_eq!(
                orig.observer_offset_is_heliocentric,
                back.observer_offset_is_heliocentric
            );
            if let (Some(a), Some(b)) = (orig.observer_offset_au, back.observer_offset_au) {
                assert!((a - b).norm() < 1e-7);
            } else {
                assert_eq!(orig.observer_offset_au, back.observer_offset_au);
            }
        }
    }

    #[test]
    fn test_mpc80_spacecraft_km_and_roving_observer() {
        // 2-line spacecraft (unit=1 km) + 2-line roving observer (format=1 WGS84)
        let line_s1 =
            "00433         S2024 03 15.25000010 20 30.456+12 34 56.78         14.20VW     C51";
        let line_s2 =
            "00433         s2024 03 15.2500001 +12345.6780 -23456.7890 +34567.8900        C51";
        let line_v1 =
            "00433         V2024 03 16.00000010 21 00.000+12 35 00.00         14.30VW     247";
        let line_v2 =
            "00433         v2024 03 16.0000001 248.12340  +31.95830   2096                247";
        assert_eq!(line_s1.len(), 80);
        assert_eq!(line_s2.len(), 80);
        assert_eq!(line_v1.len(), 80);
        assert_eq!(line_v2.len(), 80);

        let content = format!("{line_s1}\n{line_s2}\n{line_v1}\n{line_v2}\n");
        let sets = parse_mpc80(&content).expect("parse S+s and V+v");
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].designation, "433");
        assert_eq!(sets[0].observations.len(), 2);

        let sc = &sets[0].observations[0];
        let pos_sc = sc.observer_offset_au.expect("spacecraft offset");
        assert!(!sc.observer_offset_is_heliocentric);
        assert!((pos_sc.x() - 12_345.678 / AU_KM).abs() < 1e-12);
        assert!((pos_sc.y() - (-23_456.789) / AU_KM).abs() < 1e-12);
        assert!((pos_sc.z() - 34_567.89 / AU_KM).abs() < 1e-12);

        let rv = &sets[0].observations[1];
        let pos_rv = rv.observer_offset_au.expect("roving observer offset");
        assert!(!rv.observer_offset_is_heliocentric);
        // Magnitude should equal Earth radius at lat ~32 deg + 2.096 km (~6374 km / AU_KM)
        let r_km = pos_rv.norm() * AU_KM;
        assert!(
            (r_km - 6_374.0).abs() < 10.0,
            "roving geocentric radius km={r_km}"
        );
    }

    #[test]
    fn test_ades_psv_and_xml_roundtrip() {
        let obs1 = Observation {
            designation: "2008 KV42".into(),
            epoch: Epoch::from_calendar(2024, 5, 12.123_456, TimeScale::Utc).unwrap(),
            ra_rad: 253.643_166_67 * DEG_TO_RAD,
            dec_rad: 19.381_388_89 * DEG_TO_RAD,
            sigma_ra_rad: 0.085 * ARCSEC_TO_RAD,
            sigma_dec_rad: 0.092 * ARCSEC_TO_RAD,
            corr_ra_dec: -0.235,
            mag: Some(21.45),
            mag_band: Some("w".into()),
            mag_sigma: Some(0.04),
            obs_code: "F51".into(),
            catalog_code: Some("Gaia3".into()),
            observer_offset_au: None,
            observer_offset_is_heliocentric: false,
            active: true,
        };
        let obs2 = Observation {
            designation: "2008 KV42".into(),
            epoch: Epoch::from_calendar(2024, 5, 13.789_012, TimeScale::Utc).unwrap(),
            ra_rad: 253.501_234_56 * DEG_TO_RAD,
            dec_rad: -0.123_456_78 * DEG_TO_RAD,
            sigma_ra_rad: 0.012 * ARCSEC_TO_RAD,
            sigma_dec_rad: 0.015 * ARCSEC_TO_RAD,
            corr_ra_dec: 0.42,
            mag: Some(21.52),
            mag_band: Some("G".into()),
            mag_sigma: Some(0.02),
            obs_code: "258".into(),
            catalog_code: Some("Gaia3".into()),
            observer_offset_au: Some(Vec3::new(
                0.008_123_456_7,
                -0.004_987_654_3,
                0.001_111_222_3,
            )),
            observer_offset_is_heliocentric: false,
            active: true,
        };
        let set = ObservationSet::new("2008 KV42", vec![obs1, obs2]);

        // ADES PSV round-trip
        let psv = write_ades_psv(&set);
        let parsed_psv = parse_ades_psv(&psv).expect("parse written ADES PSV");
        assert_eq!(parsed_psv.len(), 1);
        assert_eq!(parsed_psv[0].observations.len(), 2);

        // ADES XML round-trip
        let xml = write_ades_xml(&set);
        let parsed_xml = parse_ades_xml(&xml).expect("parse written ADES XML");
        assert_eq!(parsed_xml.len(), 1);
        assert_eq!(parsed_xml[0].observations.len(), 2);

        for parsed in [&parsed_psv[0], &parsed_xml[0]] {
            for (orig, back) in set.observations.iter().zip(parsed.observations.iter()) {
                assert_eq!(orig.designation, back.designation);
                assert_eq!(orig.obs_code, back.obs_code);
                assert_eq!(orig.catalog_code, back.catalog_code);
                assert_eq!(orig.mag_band, back.mag_band);
                assert!((orig.epoch.mjd_tt() - back.epoch.mjd_tt()).abs() < 1e-9);
                assert!((orig.ra_rad - back.ra_rad).abs() < 1e-7);
                assert!((orig.dec_rad - back.dec_rad).abs() < 1e-7);
                assert!((orig.sigma_ra_rad - back.sigma_ra_rad).abs() < 1e-10);
                assert!((orig.sigma_dec_rad - back.sigma_dec_rad).abs() < 1e-10);
                assert!((orig.corr_ra_dec - back.corr_ra_dec).abs() < 1e-6);
                assert!((orig.mag.unwrap() - back.mag.unwrap()).abs() < 1e-3);
                assert!((orig.mag_sigma.unwrap() - back.mag_sigma.unwrap()).abs() < 1e-3);
                if let (Some(a), Some(b)) = (orig.observer_offset_au, back.observer_offset_au) {
                    assert!((a - b).norm() < 1e-9);
                } else {
                    assert_eq!(orig.observer_offset_au, back.observer_offset_au);
                }
            }
        }
    }

    #[test]
    fn test_ades_psv_metadata_and_icrf_km() {
        let psv = "\
# version=2017
# observatory
! mpcCode C51
# submitter
! name Test Submitter
permID |provID     |stn |obsTime                 |ra         |dec        |rmsRA|rmsDec|rmsCorr|astCat|mag  |band|sys    |pos1       |pos2        |pos3
433    |           |C51 |2023-07-04T12:00:00.500Z|180.2500000|-15.5000000|0.12 |0.14  |0.25   |Gaia2 |12.34|V   |ICRF_KM|149597.8707|-299195.7414|448793.6121
";
        let sets = parse_ades_psv(psv).expect("parse ADES PSV with metadata");
        assert_eq!(sets.len(), 1);
        let obs = &sets[0].observations[0];
        assert_eq!(obs.designation, "433");
        assert_eq!(obs.obs_code, "C51");
        assert!((obs.corr_ra_dec - 0.25).abs() < 1e-12);
        let pos = obs.observer_offset_au.unwrap();
        assert!((pos.x() - 0.001).abs() < 1e-12);
        assert!((pos.y() + 0.002).abs() < 1e-12);
        assert!((pos.z() - 0.003).abs() < 1e-12);
    }

    #[test]
    fn test_gaia_dr4_csv_correlated_covariance() {
        let csv = "\
# Gaia DR4 SSO epoch astrometry sample
number_mp,denomination,epoch_utc,ra,dec,ra_error_random,dec_error_random,ra_dec_corr_random,ra_error_systematic,dec_error_systematic,ra_dec_corr_systematic,g_mag,x_gaia,y_gaia,z_gaia
1,ceres,2450.5,123.456789,-12.345678,3.0,4.0,0.5,4.0,3.0,-0.25,7.45,0.5123456,-0.7890123,-0.3412345
,2024 AB,2024-06-15T06:00:00.000Z,45.0,10.0,1.2,1.5,0.0,0.5,0.5,0.0,18.2,0.1,0.9,0.4
";
        let sets = parse_gaia_csv(csv).expect("parse Gaia CSV");
        assert_eq!(sets.len(), 2);

        let ceres = &sets[0].observations[0];
        assert_eq!(ceres.designation, "1");
        assert_eq!(ceres.obs_code, "258");
        assert_eq!(ceres.mag, Some(7.45));
        assert_eq!(ceres.mag_band.as_deref(), Some("G"));
        assert!(ceres.observer_offset_is_heliocentric);
        let pos = ceres.observer_offset_au.unwrap();
        assert!((pos.x() - 0.5123456).abs() < 1e-12);

        // Verify exact C_total = C_rand + C_sys:
        // C_00 = 3^2 + 4^2 = 25 => sigma_ra = 5 mas
        // C_11 = 4^2 + 3^2 = 25 => sigma_dec = 5 mas
        // C_01 = 0.5*3*4 + (-0.25)*4*3 = 6 - 3 = 3 => corr = 3 / (5*5) = 0.12
        let mas_to_rad = ARCSEC_TO_RAD * 1e-3;
        assert!((ceres.sigma_ra_rad - 5.0 * mas_to_rad).abs() < 1e-15);
        assert!((ceres.sigma_dec_rad - 5.0 * mas_to_rad).abs() < 1e-15);
        assert!((ceres.corr_ra_dec - 0.12).abs() < 1e-12);

        // Check second object (unnumbered denomination + ISO-8601 epoch)
        let unnum = &sets[1].observations[0];
        assert_eq!(unnum.designation, "2024 AB");
        assert_eq!(unnum.obs_code, "258");
        let expected_sig_ra = (1.2_f64.hypot(0.5)) * mas_to_rad;
        let expected_sig_dec = (1.5_f64.hypot(0.5)) * mas_to_rad;
        assert!((unnum.sigma_ra_rad - expected_sig_ra).abs() < 1e-15);
        assert!((unnum.sigma_dec_rad - expected_sig_dec).abs() < 1e-15);
        assert!(unnum.corr_ra_dec.abs() < 1e-12);
    }

    #[test]
    fn test_mpcorb_and_astorb_parsing() {
        // Construct exact fixed-width MPCORB line for (1) Ceres at packed epoch K2555 (2025-05-05 TT)
        let mpcorb = format!(
            "MPCORB Header Line\n-------------------------------------------------------------------------------------------------------\n\
             {des:<7} {h:5.2} {g:5.2} {ep:5} {m:9.5}  {w:9.5}  {node:9.5}  {inc:9.5}  {e:9.7}  {n:10.8}  {a:10.7}\n",
            des = "00001",
            h = 3.34,
            g = 0.12,
            ep = "K2555",
            m = 162.68626,
            w = 73.59769,
            node = 80.30553,
            inc = 10.59407,
            e = 0.0789123,
            n = 0.21429712,
            a = 2.7661234
        );
        let orbits = parse_mpcorb(&mpcorb).expect("parse MPCORB");
        assert_eq!(orbits.len(), 1);
        let ceres = &orbits[0];
        assert_eq!(ceres.id, "1");
        assert!((ceres.abs_mag_h - 3.34).abs() < 1e-6);
        assert!((ceres.slope_g - 0.12).abs() < 1e-6);
        let (y, mo, d) = ceres.epoch.to_calendar(TimeScale::Tt);
        assert_eq!((y, mo, d.round() as u32), (2025, 5, 5));
        match ceres.elements {
            OrbitalElements::Keplerian(k) => {
                assert!((k.a - 2.7661234).abs() < 1e-7);
                assert!((k.e - 0.0789123).abs() < 1e-7);
                assert!((k.i - 10.59407 * DEG_TO_RAD).abs() < 1e-9);
                assert!((k.omega_node - 80.30553 * DEG_TO_RAD).abs() < 1e-9);
                assert!((k.arg_peri - 73.59769 * DEG_TO_RAD).abs() < 1e-9);
                assert!((k.mean_anom - 162.68626 * DEG_TO_RAD).abs() < 1e-9);
            }
            _ => panic!("expected Keplerian elements"),
        }

        // Construct exact fixed-width Lowell AstOrb line (181+ chars)
        let mut astorb_line = vec![b' '; 185];
        let write_slice = |buf: &mut [u8], start: usize, s: &str| {
            buf[start..start + s.len()].copy_from_slice(s.as_bytes());
        };
        write_slice(&mut astorb_line, 0, "     1");
        write_slice(&mut astorb_line, 7, "Ceres             ");
        write_slice(&mut astorb_line, 42, " 3.34");
        write_slice(&mut astorb_line, 48, " 0.12");
        write_slice(&mut astorb_line, 106, "20250505");
        write_slice(&mut astorb_line, 115, "162.686260");
        write_slice(&mut astorb_line, 126, " 73.597690");
        write_slice(&mut astorb_line, 137, " 80.305530");
        write_slice(&mut astorb_line, 148, "10.594070");
        write_slice(&mut astorb_line, 158, "0.07891230");
        write_slice(&mut astorb_line, 169, "  2.76612340");
        let astorb_str = String::from_utf8(astorb_line).unwrap();

        let astorb_orbits = parse_astorb(&astorb_str).expect("parse AstOrb");
        assert_eq!(astorb_orbits.len(), 1);
        assert_eq!(astorb_orbits[0].id, "1");
        assert!((astorb_orbits[0].epoch.mjd_tt() - ceres.epoch.mjd_tt()).abs() < 1e-9);
        assert_eq!(astorb_orbits[0].elements, ceres.elements);
    }

    #[test]
    fn test_des_orbits_roundtrip() {
        let ep = Epoch::from_mjd(60_500.0, TimeScale::Tt);
        let orbits = vec![
            Orbit::new(
                "2008 KV42",
                ep,
                OrbitalElements::Keplerian(KeplerianElements {
                    a: 41.789,
                    e: 0.493,
                    i: 103.45 * DEG_TO_RAD,
                    omega_node: 260.98 * DEG_TO_RAD,
                    arg_peri: 133.21 * DEG_TO_RAD,
                    mean_anom: 350.12 * DEG_TO_RAD,
                }),
            ),
            Orbit::new(
                "1P",
                ep,
                OrbitalElements::Cometary(CometaryElements {
                    q: 0.5871,
                    e: 0.9673,
                    i: 162.24 * DEG_TO_RAD,
                    omega_node: 58.42 * DEG_TO_RAD,
                    arg_peri: 111.33 * DEG_TO_RAD,
                    tp_mjd_tt: 46_470.458_9,
                }),
            ),
            Orbit::new(
                "433",
                ep,
                OrbitalElements::Cartesian(CartesianElements::new(
                    Vec3::new(1.123456789, -0.987654321, 0.234567891),
                    Vec3::new(0.011223344, 0.012345678, -0.002345678),
                    Frame::Ecliptic,
                )),
            ),
        ];

        let serialized = write_des_orbits(&orbits);
        let parsed = parse_des_orbits(&serialized).expect("re-parse DES orbits");
        assert_eq!(parsed.len(), orbits.len());

        for (orig, back) in orbits.iter().zip(parsed.iter()) {
            assert_eq!(orig.id, back.id);
            assert!((orig.epoch.mjd_tt() - back.epoch.mjd_tt()).abs() < 1e-8);
            match (&orig.elements, &back.elements) {
                (OrbitalElements::Keplerian(a), OrbitalElements::Keplerian(b)) => {
                    assert!((a.a - b.a).abs() < 1e-10);
                    assert!((a.e - b.e).abs() < 1e-10);
                    assert!((a.i - b.i).abs() < 1e-7);
                    assert!((a.omega_node - b.omega_node).abs() < 1e-7);
                    assert!((a.arg_peri - b.arg_peri).abs() < 1e-7);
                    assert!((a.mean_anom - b.mean_anom).abs() < 1e-7);
                }
                (OrbitalElements::Cometary(a), OrbitalElements::Cometary(b)) => {
                    assert!((a.q - b.q).abs() < 1e-10);
                    assert!((a.e - b.e).abs() < 1e-10);
                    assert!((a.i - b.i).abs() < 1e-7);
                    assert!((a.omega_node - b.omega_node).abs() < 1e-7);
                    assert!((a.arg_peri - b.arg_peri).abs() < 1e-7);
                    assert!((a.tp_mjd_tt - b.tp_mjd_tt).abs() < 1e-10);
                }
                (OrbitalElements::Cartesian(a), OrbitalElements::Cartesian(b)) => {
                    assert_eq!(a.frame, b.frame);
                    assert!((a.pos - b.pos).norm() < 1e-10);
                    assert!((a.vel - b.vel).norm() < 1e-10);
                }
                _ => panic!("mismatched orbital element types after DES round-trip"),
            }
        }
    }

    #[test]
    fn test_parse_oorb_conf_str() {
        let sample = "\
# Example legacy OpenOrb configuration file
planetary_ephemeris_fname : de440.dat
stdev.ra                  : 1.0
stdev.dec                 : 1.0
element_type_out          : cartesian
outlier_fraction.max      : 0.2
sor.two_point_method      : continued fraction
pp.G                      : 0.15
# epoch.cal               : 2020 1 1.0
# epoch.mjd               : 58849.0
";
        let conf = parse_oorb_conf(sample);
        assert_eq!(
            conf.get("planetary_ephemeris_fname").map(String::as_str),
            Some("de440.dat")
        );
        assert_eq!(conf.get("stdev.ra").map(String::as_str), Some("1.0"));
        assert_eq!(conf.get("stdev.dec").map(String::as_str), Some("1.0"));
        assert_eq!(
            conf.get("element_type_out").map(String::as_str),
            Some("cartesian")
        );
        assert_eq!(
            conf.get("outlier_fraction.max").map(String::as_str),
            Some("0.2")
        );
        assert_eq!(
            conf.get("sor.two_point_method").map(String::as_str),
            Some("continued fraction")
        );
        assert_eq!(conf.get("pp.G").map(String::as_str), Some("0.15"));
        // Commented-out keys must not be present.
        assert!(!conf.contains_key("epoch.cal"));
        assert!(!conf.contains_key("epoch.mjd"));
    }

    #[test]
    fn test_veres2017_weighting_and_debiasers() {
        let make_obs = |stn: &str, cat: Option<&str>, year: i32| Observation {
            designation: "2024 AA".into(),
            epoch: Epoch::from_calendar(year, 6, 1.0, TimeScale::Utc).unwrap(),
            ra_rad: 1.0,
            dec_rad: 0.25,
            sigma_ra_rad: 1.0 * ARCSEC_TO_RAD,
            sigma_dec_rad: 1.0 * ARCSEC_TO_RAD,
            corr_ra_dec: 0.0,
            mag: Some(20.0),
            mag_band: Some("r".into()),
            mag_sigma: None,
            obs_code: stn.into(),
            catalog_code: cat.map(String::from),
            observer_offset_au: None,
            observer_offset_is_heliocentric: false,
            active: true,
        };

        // Pan-STARRS F51
        assert_eq!(
            veres2017_uncertainties(&make_obs("F51", Some("q"), 2016)),
            (0.20, 0.20)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("F51", Some("W"), 2022)),
            (0.15, 0.15)
        );

        // Catalina G96 & 703 (pre-2014 vs post-2014)
        assert_eq!(
            veres2017_uncertainties(&make_obs("G96", Some("q"), 2016)),
            (0.50, 0.50)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("703", Some("q"), 2012)),
            (1.00, 1.00)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("703", Some("q"), 2016)),
            (0.80, 0.80)
        );

        // Modern surveys & space
        assert_eq!(
            veres2017_uncertainties(&make_obs("X05", Some("Gaia3"), 2026)),
            (0.05, 0.05)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("258", Some("Gaia3"), 2020)),
            (0.005, 0.005)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("W84", Some("q"), 2019)),
            (0.20, 0.20)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("568", Some("Gaia3"), 2021)),
            (0.10, 0.10)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("T05", Some("q"), 2019)),
            (0.50, 0.50)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("I41", Some("Gaia2"), 2020)),
            (0.20, 0.20)
        );

        // Generic observatory catalog-based weights
        assert_eq!(
            veres2017_uncertainties(&make_obs("999", Some("V"), 2020)),
            (0.50, 0.50)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("999", Some("q"), 2015)),
            (0.60, 0.60)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("999", Some("L"), 2015)),
            (0.60, 0.60)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("999", Some("o"), 2015)),
            (1.00, 1.00)
        );
        assert_eq!(
            veres2017_uncertainties(&make_obs("999", None, 2005)),
            (1.00, 1.00)
        );

        // Apply weights to ObservationSet
        let mut set = ObservationSet::new(
            "2024 AA",
            vec![
                make_obs("F51", Some("W"), 2022),
                make_obs("703", Some("q"), 2016),
            ],
        );
        apply_veres2017_weights(&mut set);
        assert!((set.observations[0].sigma_ra_rad - 0.80 * ARCSEC_TO_RAD).abs() < 1e-15);
        assert!((set.observations[1].sigma_ra_rad - 0.15 * ARCSEC_TO_RAD).abs() < 1e-15);

        // NoopDebiaser & TableDebiaser
        let noop = NoopDebiaser;
        let obs_q = make_obs("999", Some("q"), 2010);
        assert_eq!(noop.bias_rad(&obs_q), (0.0, 0.0));

        let mut table = TableDebiaser::new(8);
        let pix = table.ang2pix_ring(obs_q.ra_rad, obs_q.dec_rad);
        assert!(pix < table.npix());
        let mut entries = vec![HealpixBiasEntry::default(); table.npix()];
        entries[pix] = HealpixBiasEntry {
            d_ra_arcsec: 0.10,
            d_dec_arcsec: -0.05,
            pm_ra_arcsec_yr: 0.002,
            pm_dec_arcsec_yr: 0.0,
        };
        table.insert_catalog_table("q", entries);

        let (dra, ddec) = table.bias_rad(&obs_q);
        assert!(dra > 0.10 * ARCSEC_TO_RAD); // positive dt_yr * pm_ra adds to 0.10"
        assert!((ddec - (-0.05 * ARCSEC_TO_RAD)).abs() < 1e-15);

        // Gaia catalog is always bias-free in TableDebiaser
        let obs_gaia = make_obs("F51", Some("Gaia3"), 2022);
        assert_eq!(table.bias_rad(&obs_gaia), (0.0, 0.0));

        // Debias in place and verify sign (bias is subtracted)
        let mut obs_mut = obs_q.clone();
        table.debias_observation(&mut obs_mut);
        assert!(obs_mut.ra_rad < obs_q.ra_rad);
        assert!(obs_mut.dec_rad > obs_q.dec_rad);
    }

    #[test]
    fn test_ades_xml_nested_obsblock_gaia_tcb_mpc_date_and_json() {
        // Nested ADES XML with obsBlock/obsContext/obsData and XML comment
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<ades version="2022">
  <!-- Leading comment -->
  <obsBlock>
    <obsContext>
      <observatory><mpcCode>W84</mpcCode></observatory>
    </obsContext>
    <obsData>
      <optical>
        <provID>2024 AA</provID>
        <stn>W84</stn>
        <obsTime>2024-01-15T04:30:00.250Z</obsTime>
        <ra>120.5</ra>
        <dec>-25.25</dec>
        <rmsRA>0.15</rmsRA>
        <rmsDec>0.15</rmsDec>
        <astCat>Gaia3</astCat>
        <mag>22.1</mag>
        <band>g</band>
      </optical>
    </obsData>
  </obsBlock>
</ades>"#;
        let sets = parse_ades_xml(xml).expect("parse nested ADES XML");
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].designation, "2024 AA");
        assert_eq!(sets[0].observations[0].obs_code, "W84");

        // JSON round-trip
        let json = sets[0].to_json().expect("serialize JSON");
        let back = ObservationSet::from_json(&json).expect("deserialize JSON");
        assert_eq!(back, sets[0]);

        // MPC packed date round-trip
        for (packed, y, m, d) in [
            ("K2555", 2025, 5, 5),
            ("K25AM", 2025, 10, 22),
            ("J9611", 1996, 1, 1),
            ("L00C1", 2100, 12, 1),
        ] {
            let ep = unpack_mpc_date(packed).unwrap();
            let (ey, em, ed) = ep.to_calendar(TimeScale::Tt);
            assert_eq!((ey, em, ed.round() as u32), (y, m, d));
            assert_eq!(pack_mpc_date(ep).unwrap(), packed);
        }

        // Gaia TCB epoch handling
        let gaia_tcb = "\
number_mp,epoch_tcb,ra,dec,ra_error_random,dec_error_random,ra_dec_corr_random
433,2000.0,10.0,20.0,1.0,1.0,0.0
";
        let gsets = parse_gaia_csv(gaia_tcb).expect("parse Gaia TCB CSV");
        assert_eq!(gsets.len(), 1);
        // JD 2455197.5 + 2000 = JD 2457197.5 TCB -> MJD 57197.0 TCB; TCB - TDB ~ 18.6s (~2.15e-4 day)
        let mjd_tdb = gsets[0].observations[0].epoch.mjd_tdb();
        assert!((mjd_tdb - 57_197.0).abs() < 1e-3);
        assert!(mjd_tdb < 57_197.0); // TDB lags TCB since 1977
    }
}
