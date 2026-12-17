//! ESA Gaia DR3 / DR4 Solar System Object (SSO) epoch astrometry CSV parser.
//!
//! Combines random and systematic 2x2 astrometric covariance matrices
//! (`C_total = C_rand + C_sys`), converts milliarcsecond uncertainties to radians,
//! handles Gaia mission-day / JD / MJD / ISO-8601 UTC and TCB epochs, and parses the Gaia
//! spacecraft position.
//!
//! # Column conventions (ESA `gaiadr3.sso_observation`)
//!
//! * Error correlations: the live TAP table names them `ra_dec_correlation_random` /
//!   `ra_dec_correlation_systematic`; the short aliases `ra_dec_corr_random` /
//!   `ra_dec_corr_systematic` are accepted too.
//! * Spacecraft position (AU, ICRS axes):
//!   - `x_gaia_geocentric, y_gaia_geocentric, z_gaia_geocentric` are **geocentric**. They are
//!     preferred whenever present and stored with `observer_offset_is_heliocentric = false`,
//!     so the observer is `r_Earth,helio(t) + offset` from the caller's own ephemeris.
//!   - `x_gaia, y_gaia, z_gaia` are **Solar System barycentric**, not heliocentric: they differ
//!     from heliocentric by the Sun's barycentric offset (up to ~0.01 AU, ~1.5e6 km).
//!     [`parse_gaia_csv_with_sun_barycentric`] converts them exactly
//!     (`r_helio = r_bary - r_Sun,bary(t)`). Plain [`parse_gaia_csv`] has no ephemeris, so
//!     for rows with only barycentric columns it stores `r_bary` as heliocentric
//!     (`observer_offset_is_heliocentric = true`), an approximation that is off by the full
//!     Sun-SSB offset. Select the `*_geocentric` columns in TAP queries, or use the
//!     `_with_sun_barycentric` variant.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use statorb_core::{
    wrap_two_pi, Epoch, Result, StatOrbError, TimeScale, Vec3, ARCSEC_TO_RAD, DAY_SEC, DEG_TO_RAD,
    MJD_OFFSET,
};

use crate::util::{group_observations, parse_iso8601_utc};
use crate::{Observation, ObservationSet};

/// Gaia mission epoch origin: JD 2455197.5 (2010-01-01T00:00:00, MJD 55197.0).
pub const GAIA_EPOCH_JD_ORIGIN: f64 = 2_455_197.5;

/// Milliarcseconds to radians conversion factor.
const MAS_TO_RAD: f64 = ARCSEC_TO_RAD * 1e-3;

/// IAU 2006 TCB -> TDB rate constant L_B.
const IAU_L_B: f64 = 1.550_519_768e-8;
/// IAU 2006 reference epoch 1977-01-01.0 TAI in JD.
const JD_1977_TAI: f64 = 2_443_144.500_372_5;
/// IAU 2006 TDB0 constant in seconds.
const TDB0_SEC: f64 = -6.55e-5;

/// Convert a JD in TCB to an `Epoch` (via TDB using the IAU 2006 defining relation).
fn epoch_from_jd_tcb(jd_tcb: f64) -> Epoch {
    let jd_tdb = jd_tcb - IAU_L_B * (jd_tcb - JD_1977_TAI) + TDB0_SEC / DAY_SEC;
    Epoch::from_jd(jd_tdb, TimeScale::Tdb)
}

/// Parse a Gaia epoch field (ISO-8601 string, full JD, MJD, or Gaia days since JD 2455197.5).
fn parse_gaia_epoch(value: &str, is_tcb: bool) -> Result<Epoch> {
    let s = value.trim();
    if s.contains('T') || s.contains('t') || (s.contains('-') && !s.starts_with('-')) {
        return parse_iso8601_utc(s);
    }

    let num: f64 = s
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid Gaia epoch value: '{s}'")))?;

    let jd = if num > 2_400_000.0 {
        num
    } else if num > 30_000.0 {
        num + MJD_OFFSET
    } else {
        GAIA_EPOCH_JD_ORIGIN + num
    };

    if is_tcb {
        Ok(epoch_from_jd_tcb(jd))
    } else {
        Ok(Epoch::from_jd(jd, TimeScale::Utc))
    }
}

/// Split a single RFC-4180 CSV line, handling double-quoted fields and escaped quotes (`""`).
fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();

    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes => {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            }
            '"' if current.is_empty() => {
                in_quotes = true;
            }
            ',' if !in_quotes => {
                fields.push(current.trim().to_string());
                current.clear();
            }
            _ => current.push(c),
        }
    }
    fields.push(current.trim().to_string());
    fields
}

/// Combine random and systematic 2x2 astrometric covariance matrices in milliarcseconds:
/// `C_total = C_rand + C_sys`, returning `(sigma_ra_rad, sigma_dec_rad, corr_ra_dec)`.
pub fn combine_gaia_covariances(
    ra_err_rand_mas: f64,
    dec_err_rand_mas: f64,
    corr_rand: f64,
    ra_err_sys_mas: f64,
    dec_err_sys_mas: f64,
    corr_sys: f64,
) -> (f64, f64, f64) {
    let r_c = corr_rand.clamp(-1.0, 1.0);
    let s_c = corr_sys.clamp(-1.0, 1.0);

    let c00 = ra_err_rand_mas * ra_err_rand_mas + ra_err_sys_mas * ra_err_sys_mas;
    let c11 = dec_err_rand_mas * dec_err_rand_mas + dec_err_sys_mas * dec_err_sys_mas;
    let c01 = r_c * ra_err_rand_mas * dec_err_rand_mas + s_c * ra_err_sys_mas * dec_err_sys_mas;

    let sig_ra_mas = c00.max(0.0).sqrt();
    let sig_dec_mas = c11.max(0.0).sqrt();
    let denom = sig_ra_mas * sig_dec_mas;
    let corr = if denom > 0.0 {
        (c01 / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    (sig_ra_mas * MAS_TO_RAD, sig_dec_mas * MAS_TO_RAD, corr)
}

/// Parse an ESA Gaia DR3/DR4 SSO epoch astrometry CSV string into chronologically sorted
/// `ObservationSet`s grouped by object designation (`obs_code = "258"`).
///
/// The geocentric spacecraft columns are preferred; rows that only carry the barycentric
/// `x_gaia, y_gaia, z_gaia` columns get them as an approximate heliocentric offset (see the
/// [module docs](self)). Use [`parse_gaia_csv_with_sun_barycentric`] for an exact conversion.
pub fn parse_gaia_csv(content: &str) -> Result<Vec<ObservationSet>> {
    parse_gaia_csv_impl(content, None)
}

/// Like [`parse_gaia_csv`], but converts rows that only carry the Solar System barycentric
/// spacecraft position (`x_gaia, y_gaia, z_gaia`) to an exact heliocentric offset,
/// `r_helio = r_bary - sun_barycentric_position(epoch)`.
///
/// `sun_barycentric_position` must return the Sun's barycentric position in AU on ICRS
/// (equatorial) axes at the observation epoch, e.g. from
/// `PlanetaryEphemeris::sun_state_barycentric(epoch, Frame::Equatorial)`. Rows with geocentric
/// columns do not call it.
pub fn parse_gaia_csv_with_sun_barycentric<F>(
    content: &str,
    sun_barycentric_position: F,
) -> Result<Vec<ObservationSet>>
where
    F: Fn(Epoch) -> Result<Vec3>,
{
    parse_gaia_csv_impl(content, Some(&sun_barycentric_position))
}

type SunBaryFn<'a> = &'a dyn Fn(Epoch) -> Result<Vec3>;

fn parse_gaia_csv_impl(
    content: &str,
    sun_barycentric_position: Option<SunBaryFn<'_>>,
) -> Result<Vec<ObservationSet>> {
    let mut header_map: Option<HashMap<String, usize>> = None;
    let mut observations: Vec<Observation> = Vec::new();

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        let cols = split_csv_line(trimmed);
        let Some(ref hmap) = header_map else {
            let mut map = HashMap::new();
            for (idx, name) in cols.into_iter().enumerate() {
                map.insert(name.to_ascii_lowercase(), idx);
            }
            header_map = Some(map);
            continue;
        };

        let get = |name: &str| -> Option<&str> {
            hmap.get(name)
                .and_then(|&i| cols.get(i))
                .map(|s| s.as_str())
                .filter(|s| {
                    !s.is_empty()
                        && !s.eq_ignore_ascii_case("null")
                        && !s.eq_ignore_ascii_case("nan")
                })
        };

        // Object designation: prefer valid positive number_mp, then denomination, then designation/source_id.
        let designation = get("number_mp")
            .and_then(|s| s.parse::<i64>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.to_string())
            .or_else(|| get("denomination").map(String::from))
            .or_else(|| get("designation").map(String::from))
            .or_else(|| get("source_id").map(String::from))
            .ok_or_else(|| {
                StatOrbError::Parse(format!(
                    "Gaia CSV line {line_no}: missing number_mp/denomination"
                ))
            })?;

        // Epoch: prefer epoch_utc, fallback to epoch_tcb or epoch (TCB).
        let epoch = if let Some(s) = get("epoch_utc") {
            parse_gaia_epoch(s, false)?
        } else if let Some(s) = get("epoch_tcb").or_else(|| get("epoch")) {
            parse_gaia_epoch(s, true)?
        } else {
            return Err(StatOrbError::Parse(format!(
                "Gaia CSV line {line_no}: missing epoch_utc/epoch_tcb column"
            )));
        };

        let parse_req_f64 = |name: &str| -> Result<f64> {
            let s = get(name).ok_or_else(|| {
                StatOrbError::Parse(format!("Gaia CSV line {line_no}: missing column '{name}'"))
            })?;
            s.parse::<f64>().map_err(|_| {
                StatOrbError::Parse(format!(
                    "Gaia CSV line {line_no}: invalid float in '{name}': '{s}'"
                ))
            })
        };

        let parse_opt_f64 = |name: &str, default: f64| -> Result<f64> {
            match get(name) {
                Some(s) => s.parse::<f64>().map_err(|_| {
                    StatOrbError::Parse(format!(
                        "Gaia CSV line {line_no}: invalid float in '{name}': '{s}'"
                    ))
                }),
                None => Ok(default),
            }
        };

        let ra_deg = parse_req_f64("ra")?;
        let dec_deg = parse_req_f64("dec")?;

        let ra_err_rand = parse_opt_f64("ra_error_random", 0.0)?;
        let dec_err_rand = parse_opt_f64("dec_error_random", 0.0)?;
        // Live ESA TAP uses `ra_dec_correlation_*`; accept the short `ra_dec_corr_*` too.
        let corr_rand = if get("ra_dec_correlation_random").is_some() {
            parse_opt_f64("ra_dec_correlation_random", 0.0)?
        } else {
            parse_opt_f64("ra_dec_corr_random", 0.0)?
        };

        let ra_err_sys = parse_opt_f64("ra_error_systematic", 0.0)?;
        let dec_err_sys = parse_opt_f64("dec_error_systematic", 0.0)?;
        let corr_sys = if get("ra_dec_correlation_systematic").is_some() {
            parse_opt_f64("ra_dec_correlation_systematic", 0.0)?
        } else {
            parse_opt_f64("ra_dec_corr_systematic", 0.0)?
        };

        let (mut sigma_ra_rad, mut sigma_dec_rad, corr_ra_dec) = combine_gaia_covariances(
            ra_err_rand,
            dec_err_rand,
            corr_rand,
            ra_err_sys,
            dec_err_sys,
            corr_sys,
        );

        // Fallback if both random and systematic error columns were absent/zero.
        if sigma_ra_rad == 0.0 {
            sigma_ra_rad = 5.0 * MAS_TO_RAD;
        }
        if sigma_dec_rad == 0.0 {
            sigma_dec_rad = 5.0 * MAS_TO_RAD;
        }

        let mag = match get("g_mag") {
            Some(s) => Some(s.parse::<f64>().map_err(|_| {
                StatOrbError::Parse(format!("Gaia CSV line {line_no}: invalid g_mag '{s}'"))
            })?),
            None => None,
        };
        let mag_sigma = match get("g_mag_error") {
            Some(s) => Some(s.parse::<f64>().map_err(|_| {
                StatOrbError::Parse(format!(
                    "Gaia CSV line {line_no}: invalid g_mag_error '{s}'"
                ))
            })?),
            None => None,
        };
        let mag_band = mag.map(|_| "G".to_string());

        // Parse an `(x, y, z)` column triple; `None` unless all three are present.
        let parse_vec3 = |names: [&str; 3]| -> Result<Option<Vec3>> {
            let mut v = [0.0; 3];
            for (k, name) in names.iter().enumerate() {
                let Some(s) = get(name) else {
                    return Ok(None);
                };
                v[k] = s.parse::<f64>().map_err(|_| {
                    StatOrbError::Parse(format!(
                        "Gaia CSV line {line_no}: invalid float in '{name}': '{s}'"
                    ))
                })?;
            }
            Ok(Some(Vec3(v)))
        };

        // Prefer the geocentric spacecraft position (added to the caller's Earth ephemeris);
        // fall back to the barycentric `x_gaia` triple (see module docs).
        let (observer_offset_au, observer_offset_is_heliocentric) = if let Some(geo) =
            parse_vec3([
                "x_gaia_geocentric",
                "y_gaia_geocentric",
                "z_gaia_geocentric",
            ])? {
            (Some(geo), false)
        } else if let Some(bary) = parse_vec3(["x_gaia", "y_gaia", "z_gaia"])? {
            let helio = match sun_barycentric_position {
                Some(sun) => bary - sun(epoch)?,
                None => bary,
            };
            (Some(helio), true)
        } else {
            (None, false)
        };

        observations.push(Observation {
            designation,
            epoch,
            ra_rad: wrap_two_pi(ra_deg * DEG_TO_RAD),
            dec_rad: dec_deg * DEG_TO_RAD,
            sigma_ra_rad,
            sigma_dec_rad,
            corr_ra_dec,
            mag,
            mag_band,
            mag_sigma,
            obs_code: "258".to_string(),
            catalog_code: Some("Gaia3".to_string()),
            observer_offset_au,
            observer_offset_is_heliocentric,
            active: true,
        });
    }

    Ok(group_observations(observations))
}

/// Read and parse a Gaia DR3/DR4 epoch astrometry CSV file from disk.
pub fn parse_gaia_csv_file(path: impl AsRef<Path>) -> Result<Vec<ObservationSet>> {
    let content = fs::read_to_string(path)?;
    parse_gaia_csv(&content)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Column header of the live ESA TAP table `gaiadr3.sso_observation` (DR3 data model order).
    const DR3_HEADER: &str = "solution_id,source_id,denomination,transit_id,observation_id,\
number_mp,epoch,epoch_err,epoch_utc,ra,dec,ra_error_systematic,dec_error_systematic,\
ra_dec_correlation_systematic,ra_error_random,dec_error_random,ra_dec_correlation_random,\
g_mag,g_flux,g_flux_error,x_gaia,y_gaia,z_gaia,vx_gaia,vy_gaia,vz_gaia,position_angle_scan,\
level_of_confidence,astrometric_outcome_ccd,astrometric_outcome_transit,x_gaia_geocentric,\
y_gaia_geocentric,z_gaia_geocentric,vx_gaia_geocentric,vy_gaia_geocentric,vz_gaia_geocentric";

    fn mas() -> f64 {
        ARCSEC_TO_RAD * 1e-3
    }

    #[test]
    fn dr3_sso_observation_headers_prefer_geocentric_and_long_correlations() {
        // (4) Vesta-like row: random (3, 4, rho = 0.5) + systematic (4, 3, rho = -0.25) mas.
        let csv = format!(
            "{DR3_HEADER}\n\
4194304,1636148068921376768,Vesta,123456789012,98765,4,2450.12345,1e-9,2450.12301,\
123.456789,-12.345678,4.0,3.0,-0.25,3.0,4.0,0.5,7.12,1.5e7,1.2e4,\
0.9811,-0.1902,-0.0824,0.0031,0.0152,0.0066,1.234,0.0,\"(1,1,1,1,1,1,1,1,1)\",1,\
0.00612,-0.00754,-0.00311,0.0001,0.0002,0.0001\n"
        );
        let sets = parse_gaia_csv(&csv).expect("parse DR3 sso_observation CSV");
        assert_eq!(sets.len(), 1);
        let o = &sets[0].observations[0];
        assert_eq!(o.designation, "4");
        assert_eq!(o.obs_code, "258");
        // C00 = 9 + 16 = 25, C11 = 16 + 9 = 25, C01 = 0.5*12 - 0.25*12 = 3 => rho = 0.12.
        assert!((o.sigma_ra_rad - 5.0 * mas()).abs() < 1e-15);
        assert!((o.sigma_dec_rad - 5.0 * mas()).abs() < 1e-15);
        assert!(
            (o.corr_ra_dec - 0.12).abs() < 1e-12,
            "rho {}",
            o.corr_ra_dec
        );
        // Geocentric triple wins over the barycentric one and is flagged as geocentric.
        assert!(!o.observer_offset_is_heliocentric);
        let off = o.observer_offset_au.expect("Gaia offset");
        assert_eq!(off, Vec3::new(0.00612, -0.00754, -0.00311));
        // epoch_utc (mission days, UTC) is preferred over the TCB `epoch` column.
        let mjd_utc = o.epoch.mjd(TimeScale::Utc);
        assert!(
            (mjd_utc - (55_197.0 + 2450.12301)).abs() < 1e-8,
            "{mjd_utc}"
        );
    }

    #[test]
    fn short_correlation_aliases_still_accepted() {
        let csv = "number_mp,epoch_utc,ra,dec,ra_error_random,dec_error_random,\
ra_dec_corr_random,ra_error_systematic,dec_error_systematic,ra_dec_corr_systematic\n\
433,2000.0,10.0,20.0,3.0,4.0,0.5,4.0,3.0,-0.25\n";
        let o = &parse_gaia_csv(csv).expect("parse")[0].observations[0];
        assert!((o.corr_ra_dec - 0.12).abs() < 1e-12);
        assert!(o.observer_offset_au.is_none());
    }

    #[test]
    fn barycentric_only_rows_fall_back_and_convert_with_sun_position() {
        let csv = "number_mp,epoch,ra,dec,ra_error_random,dec_error_random,\
ra_dec_correlation_random,x_gaia,y_gaia,z_gaia\n\
433,2000.0,10.0,20.0,1.0,1.0,0.0,0.9811,-0.1902,-0.0824\n";
        // Without an ephemeris the barycentric vector is stored as an approximate heliocentric
        // offset (documented behaviour).
        let o = &parse_gaia_csv(csv).expect("parse")[0].observations[0];
        assert!(o.observer_offset_is_heliocentric);
        assert_eq!(
            o.observer_offset_au,
            Some(Vec3::new(0.9811, -0.1902, -0.0824))
        );

        // With the Sun's barycentric position (~0.005 AU, ~750,000 km) the offset is exact.
        let sun = Vec3::new(-0.0040, 0.0028, 0.0012);
        let sets = parse_gaia_csv_with_sun_barycentric(csv, |_| Ok(sun)).expect("parse");
        let o = &sets[0].observations[0];
        assert!(o.observer_offset_is_heliocentric);
        let off = o.observer_offset_au.expect("offset");
        let want = Vec3::new(0.9851, -0.1930, -0.0836);
        assert!((off - want).norm() < 1e-15, "{off:?}");

        // Geocentric rows never call the Sun callback.
        let geo = "number_mp,epoch,ra,dec,x_gaia,y_gaia,z_gaia,x_gaia_geocentric,\
y_gaia_geocentric,z_gaia_geocentric\n433,2000.0,10.0,20.0,0.98,-0.19,-0.08,0.006,-0.007,-0.003\n";
        let sets = parse_gaia_csv_with_sun_barycentric(geo, |_| {
            Err(StatOrbError::InvalidArgument("must not be called".into()))
        })
        .expect("parse");
        assert!(!sets[0].observations[0].observer_offset_is_heliocentric);
    }
}
