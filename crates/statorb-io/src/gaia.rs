//! ESA Gaia DR3 / DR4 Solar System Object (SSO) epoch astrometry CSV parser.
//!
//! Combines random and systematic 2x2 astrometric covariance matrices
//! (`C_total = C_rand + C_sys`), converts milliarcsecond uncertainties to radians,
//! handles Gaia mission-day / JD / MJD / ISO-8601 UTC and TCB epochs, and parses
//! Gaia spacecraft barycentric/heliocentric coordinates (`x_gaia`, `y_gaia`, `z_gaia`).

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
pub fn parse_gaia_csv(content: &str) -> Result<Vec<ObservationSet>> {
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
        let corr_rand = parse_opt_f64("ra_dec_corr_random", 0.0)?;

        let ra_err_sys = parse_opt_f64("ra_error_systematic", 0.0)?;
        let dec_err_sys = parse_opt_f64("dec_error_systematic", 0.0)?;
        let corr_sys = parse_opt_f64("ra_dec_corr_systematic", 0.0)?;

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

        let (observer_offset_au, observer_offset_is_heliocentric) =
            if let (Some(xs), Some(ys), Some(zs)) = (get("x_gaia"), get("y_gaia"), get("z_gaia")) {
                let x: f64 = xs.parse().map_err(|_| {
                    StatOrbError::Parse(format!("Gaia CSV line {line_no}: invalid x_gaia '{xs}'"))
                })?;
                let y: f64 = ys.parse().map_err(|_| {
                    StatOrbError::Parse(format!("Gaia CSV line {line_no}: invalid y_gaia '{ys}'"))
                })?;
                let z: f64 = zs.parse().map_err(|_| {
                    StatOrbError::Parse(format!("Gaia CSV line {line_no}: invalid z_gaia '{zs}'"))
                })?;
                (Some(Vec3::new(x, y, z)), true)
            } else if let (Some(xs), Some(ys), Some(zs)) = (
                get("x_gaia_geocentric"),
                get("y_gaia_geocentric"),
                get("z_gaia_geocentric"),
            ) {
                let x: f64 = xs.parse().map_err(|_| {
                    StatOrbError::Parse(format!(
                        "Gaia CSV line {line_no}: invalid x_gaia_geocentric '{xs}'"
                    ))
                })?;
                let y: f64 = ys.parse().map_err(|_| {
                    StatOrbError::Parse(format!(
                        "Gaia CSV line {line_no}: invalid y_gaia_geocentric '{ys}'"
                    ))
                })?;
                let z: f64 = zs.parse().map_err(|_| {
                    StatOrbError::Parse(format!(
                        "Gaia CSV line {line_no}: invalid z_gaia_geocentric '{zs}'"
                    ))
                })?;
                (Some(Vec3::new(x, y, z)), false)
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
