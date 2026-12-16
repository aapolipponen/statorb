//! Orbital catalog & configuration I/O:
//! - MPC `MPCORB.DAT` fixed-width Keplerian catalog parser
//! - Lowell Observatory `astorb.dat` fixed-width Keplerian catalog parser
//! - OpenOrb / DES space-delimited orbit parser & writer (`KEP`, `COM`, `CART`)
//! - OpenOrb `oorb.conf` key-value configuration parser

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use statorb_core::{
    CartesianElements, CometaryElements, DelaunayElements, Epoch, EquinoctialElements, Frame,
    KeplerianElements, Orbit, OrbitalElements, PoincareElements, Result, StatOrbError, TimeScale,
    Vec3, DEG_TO_RAD, GM_SUN, RAD_TO_DEG,
};

use crate::mpc::{unpack_mpc_date, unpack_mpc_designation};

/// Parse a required float from a fixed-width column slice.
fn parse_col_f64(
    line: &str,
    range: std::ops::Range<usize>,
    field: &str,
    line_no: usize,
) -> Result<f64> {
    let slice = line.get(range.clone()).ok_or_else(|| {
        StatOrbError::Parse(format!(
            "line {line_no}: line too short for {field} (cols {}..{})",
            range.start, range.end
        ))
    })?;
    slice.trim().parse::<f64>().map_err(|_| {
        StatOrbError::Parse(format!(
            "line {line_no}: invalid float for {field}: '{}'",
            slice.trim()
        ))
    })
}

/// Parse an optional float from a fixed-width column slice, returning `default` if blank.
fn parse_col_opt_f64(
    line: &str,
    range: std::ops::Range<usize>,
    default: f64,
    field: &str,
    line_no: usize,
) -> Result<f64> {
    let Some(slice) = line.get(range) else {
        return Ok(default);
    };
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        return Ok(default);
    }
    trimmed.parse::<f64>().map_err(|_| {
        StatOrbError::Parse(format!(
            "line {line_no}: invalid float for {field}: '{trimmed}'"
        ))
    })
}

/// Parse an MPC `MPCORB.DAT` fixed-width orbital catalog into `Vec<Orbit>`.
///
/// Automatically skips standard `MPCORB.DAT` header blocks ending with a dashed separator line
/// (`----------...`), as well as blank lines and `#` comments. Unpacks both packed designations
/// and 5-character packed TT epochs (e.g. `K2555`).
pub fn parse_mpcorb(content: &str) -> Result<Vec<Orbit>> {
    let lines: Vec<&str> = content.lines().collect();

    // Detect optional MPCORB header separator line (`----------...`) in the leading header block.
    let start_idx = lines
        .iter()
        .take(100)
        .position(|l| {
            let t = l.trim();
            t.len() >= 10 && t.bytes().all(|b| b == b'-')
        })
        .map(|pos| pos + 1)
        .unwrap_or(0);

    let mut orbits = Vec::new();

    for (offset, raw_line) in lines[start_idx..].iter().enumerate() {
        let line_no = start_idx + offset + 1;
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if line.len() < 103 {
            return Err(StatOrbError::Parse(format!(
                "MPCORB line {line_no}: too short ({} < 103 chars)",
                line.len()
            )));
        }

        let packed_desig = line[0..7].trim();
        let id = unpack_mpc_designation(packed_desig);
        let abs_mag_h = parse_col_opt_f64(line, 8..13, 20.0, "H", line_no)?;
        let slope_g = parse_col_opt_f64(line, 14..19, 0.15, "G", line_no)?;
        let epoch = unpack_mpc_date(&line[20..25])?;

        let mean_anom = parse_col_f64(line, 26..35, "M", line_no)? * DEG_TO_RAD;
        let arg_peri = parse_col_f64(line, 37..46, "arg_peri", line_no)? * DEG_TO_RAD;
        let omega_node = parse_col_f64(line, 48..57, "omega_node", line_no)? * DEG_TO_RAD;
        let inc = parse_col_f64(line, 59..68, "i", line_no)? * DEG_TO_RAD;
        let ecc = parse_col_f64(line, 70..79, "e", line_no)?;
        let a = parse_col_f64(line, 92..103, "a", line_no)?;

        orbits.push(Orbit {
            id,
            epoch,
            elements: OrbitalElements::Keplerian(KeplerianElements {
                a,
                e: ecc,
                i: inc,
                omega_node,
                arg_peri,
                mean_anom,
            }),
            mu: GM_SUN,
            abs_mag_h,
            slope_g,
            covariance: None,
        });
    }

    Ok(orbits)
}

/// Read and parse an `MPCORB.DAT` file from disk.
pub fn parse_mpcorb_file(path: impl AsRef<Path>) -> Result<Vec<Orbit>> {
    let content = fs::read_to_string(path)?;
    parse_mpcorb(&content)
}

/// Parse a Lowell Observatory `astorb.dat` fixed-width orbital catalog into `Vec<Orbit>`.
pub fn parse_astorb(content: &str) -> Result<Vec<Orbit>> {
    let mut orbits = Vec::new();

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if line.len() < 181 {
            return Err(StatOrbError::Parse(format!(
                "AstOrb line {line_no}: too short ({} < 181 chars)",
                line.len()
            )));
        }

        let num_str = line[0..6].trim();
        let name_str = line[7..25].trim();
        let id = if !num_str.is_empty() {
            num_str.to_string()
        } else if !name_str.is_empty() {
            name_str.to_string()
        } else {
            return Err(StatOrbError::Parse(format!(
                "AstOrb line {line_no}: missing number and designation"
            )));
        };

        let abs_mag_h = parse_col_opt_f64(line, 42..47, 20.0, "H", line_no)?;
        let slope_g = parse_col_opt_f64(line, 48..53, 0.15, "G", line_no)?;

        // Epoch YYYYMMDD in TT (cols 106..114, 0-indexed).
        let epoch_str = line[106..114].trim();
        if epoch_str.len() != 8 {
            return Err(StatOrbError::Parse(format!(
                "AstOrb line {line_no}: invalid epoch '{epoch_str}'"
            )));
        }
        let year: i32 = epoch_str[0..4].parse().map_err(|_| {
            StatOrbError::Parse(format!(
                "AstOrb line {line_no}: invalid epoch year '{epoch_str}'"
            ))
        })?;
        let month: u32 = epoch_str[4..6].parse().map_err(|_| {
            StatOrbError::Parse(format!(
                "AstOrb line {line_no}: invalid epoch month '{epoch_str}'"
            ))
        })?;
        let day: u32 = epoch_str[6..8].parse().map_err(|_| {
            StatOrbError::Parse(format!(
                "AstOrb line {line_no}: invalid epoch day '{epoch_str}'"
            ))
        })?;
        let epoch = Epoch::from_calendar(year, month, day as f64, TimeScale::Tt)?;

        let mean_anom = parse_col_f64(line, 115..125, "M", line_no)? * DEG_TO_RAD;
        let arg_peri = parse_col_f64(line, 126..136, "arg_peri", line_no)? * DEG_TO_RAD;
        let omega_node = parse_col_f64(line, 137..147, "omega_node", line_no)? * DEG_TO_RAD;
        let inc = parse_col_f64(line, 148..157, "i", line_no)? * DEG_TO_RAD;
        let ecc = parse_col_f64(line, 158..168, "e", line_no)?;
        let a = parse_col_f64(line, 169..181, "a", line_no)?;

        orbits.push(Orbit {
            id,
            epoch,
            elements: OrbitalElements::Keplerian(KeplerianElements {
                a,
                e: ecc,
                i: inc,
                omega_node,
                arg_peri,
                mean_anom,
            }),
            mu: GM_SUN,
            abs_mag_h,
            slope_g,
            covariance: None,
        });
    }

    Ok(orbits)
}

/// Read and parse a Lowell `astorb.dat` file from disk.
pub fn parse_astorb_file(path: impl AsRef<Path>) -> Result<Vec<Orbit>> {
    let content = fs::read_to_string(path)?;
    parse_astorb(&content)
}

/// Check if a token is a recognized DES orbit format code.
fn is_des_format_code(tok: &str) -> bool {
    matches!(
        tok,
        "KEP" | "COM" | "CART" | "CAR" | "CART_EQ" | "EQX" | "DEL" | "POI"
    )
}

/// Parse OpenOrb / DES space-delimited orbit records (`KEP`, `COM`, `CART`/`CAR`).
///
/// Format:
/// `OID FORMAT p1 p2 p3 p4 p5 p6 H t_0 [INDEX N_PAR MOID COMPCODE]`
/// where angles for `KEP`/`COM` are in degrees and `t_0`/`t_p` are MJD (TT).
pub fn parse_des_orbits(content: &str) -> Result<Vec<Orbit>> {
    let mut orbits = Vec::new();

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("!!") {
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        // Locate the FORMAT keyword at index >= 1 so multi-token IDs like "2008 KV42" also parse cleanly.
        let fmt_idx = tokens
            .iter()
            .enumerate()
            .skip(1)
            .find(|(_, tok)| is_des_format_code(tok))
            .map(|(i, _)| i)
            .ok_or_else(|| {
                StatOrbError::Parse(format!(
                    "DES line {line_no}: unrecognized or missing orbit FORMAT code"
                ))
            })?;

        if tokens.len() < fmt_idx + 9 {
            return Err(StatOrbError::Parse(format!(
                "DES line {line_no}: expected at least 8 numeric fields after FORMAT"
            )));
        }

        let id = tokens[..fmt_idx].join(" ");
        let fmt = tokens[fmt_idx];

        let parse_f = |rel: usize, label: &str| -> Result<f64> {
            let tok = tokens[fmt_idx + rel];
            tok.parse::<f64>().map_err(|_| {
                StatOrbError::Parse(format!(
                    "DES line {line_no}: invalid float for {label}: '{tok}'"
                ))
            })
        };

        let p1 = parse_f(1, "p1")?;
        let p2 = parse_f(2, "p2")?;
        let p3 = parse_f(3, "p3")?;
        let p4 = parse_f(4, "p4")?;
        let p5 = parse_f(5, "p5")?;
        let p6 = parse_f(6, "p6")?;
        let abs_mag_h = parse_f(7, "H")?;
        let t0_mjd_tt = parse_f(8, "t_0")?;
        let epoch = Epoch::from_mjd(t0_mjd_tt, TimeScale::Tt);

        let elements = match fmt {
            "KEP" => OrbitalElements::Keplerian(KeplerianElements {
                a: p1,
                e: p2,
                i: p3 * DEG_TO_RAD,
                omega_node: p4 * DEG_TO_RAD,
                arg_peri: p5 * DEG_TO_RAD,
                mean_anom: p6 * DEG_TO_RAD,
            }),
            "COM" => OrbitalElements::Cometary(CometaryElements {
                q: p1,
                e: p2,
                i: p3 * DEG_TO_RAD,
                omega_node: p4 * DEG_TO_RAD,
                arg_peri: p5 * DEG_TO_RAD,
                tp_mjd_tt: p6,
            }),
            "CART" | "CAR" => OrbitalElements::Cartesian(CartesianElements::new(
                Vec3::new(p1, p2, p3),
                Vec3::new(p4, p5, p6),
                Frame::Ecliptic,
            )),
            "CART_EQ" => OrbitalElements::Cartesian(CartesianElements::new(
                Vec3::new(p1, p2, p3),
                Vec3::new(p4, p5, p6),
                Frame::Equatorial,
            )),
            "EQX" => OrbitalElements::Equinoctial(EquinoctialElements {
                a: p1,
                h: p2,
                k: p3,
                p: p4,
                q: p5,
                lambda: p6 * DEG_TO_RAD,
            }),
            "DEL" => OrbitalElements::Delaunay(DelaunayElements {
                l: p1 * DEG_TO_RAD,
                g: p2 * DEG_TO_RAD,
                h: p3 * DEG_TO_RAD,
                big_l: p4,
                big_g: p5,
                big_h: p6,
            }),
            "POI" => OrbitalElements::Poincare(PoincareElements {
                lambda: p1 * DEG_TO_RAD,
                gamma: p2,
                zeta: p3,
                big_lambda: p4,
                big_gamma: p5,
                big_zeta: p6,
            }),
            _ => unreachable!(),
        };

        orbits.push(Orbit {
            id,
            epoch,
            elements,
            mu: GM_SUN,
            abs_mag_h,
            slope_g: 0.15,
            covariance: None,
        });
    }

    Ok(orbits)
}

/// Read and parse a DES orbit file from disk.
pub fn parse_des_orbits_file(path: impl AsRef<Path>) -> Result<Vec<Orbit>> {
    let content = fs::read_to_string(path)?;
    parse_des_orbits(&content)
}

/// Write a slice of `Orbit`s in OpenOrb / DES space-delimited orbit format.
pub fn write_des_orbits(orbits: &[Orbit]) -> String {
    let mut out = String::new();
    out.push_str("!!OID FORMAT p1 p2 p3 p4 p5 p6 H t_0 INDEX N_PAR MOID COMPCODE\n");

    for (idx, orbit) in orbits.iter().enumerate() {
        let t0 = orbit.epoch.mjd_tt();
        let h = orbit.abs_mag_h;
        let rec_idx = idx + 1;
        let (fmt, p1, p2, p3, p4, p5, p6) = match orbit.elements {
            OrbitalElements::Keplerian(k) => (
                "KEP",
                k.a,
                k.e,
                k.i * RAD_TO_DEG,
                k.omega_node * RAD_TO_DEG,
                k.arg_peri * RAD_TO_DEG,
                k.mean_anom * RAD_TO_DEG,
            ),
            OrbitalElements::Cometary(c) => (
                "COM",
                c.q,
                c.e,
                c.i * RAD_TO_DEG,
                c.omega_node * RAD_TO_DEG,
                c.arg_peri * RAD_TO_DEG,
                c.tp_mjd_tt,
            ),
            OrbitalElements::Cartesian(c) => {
                let tag = match c.frame {
                    Frame::Ecliptic => "CART",
                    Frame::Equatorial => "CART_EQ",
                };
                (
                    tag,
                    c.pos.x(),
                    c.pos.y(),
                    c.pos.z(),
                    c.vel.x(),
                    c.vel.y(),
                    c.vel.z(),
                )
            }
            OrbitalElements::Equinoctial(eq) => {
                ("EQX", eq.a, eq.h, eq.k, eq.p, eq.q, eq.lambda * RAD_TO_DEG)
            }
            OrbitalElements::Delaunay(d) => (
                "DEL",
                d.l * RAD_TO_DEG,
                d.g * RAD_TO_DEG,
                d.h * RAD_TO_DEG,
                d.big_l,
                d.big_g,
                d.big_h,
            ),
            OrbitalElements::Poincare(p) => (
                "POI",
                p.lambda * RAD_TO_DEG,
                p.gamma,
                p.zeta,
                p.big_lambda,
                p.big_gamma,
                p.big_zeta,
            ),
        };

        out.push_str(&format!(
            "{} {fmt} {p1:.12} {p2:.12} {p3:.12} {p4:.12} {p5:.12} {p6:.12} {h:.4} {t0:.8} {rec_idx} 6 -1.0 statorb\n",
            orbit.id
        ));
    }

    out
}

/// Parse an OpenOrb `.conf` key-value configuration file into a sorted `BTreeMap<String, String>`.
///
/// Strips `#` comments (full-line and inline) and trims whitespace around keys and values.
pub fn parse_oorb_conf(content: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();

    for raw_line in content.lines() {
        let without_comment = match raw_line.find('#') {
            Some(pos) => &raw_line[..pos],
            None => raw_line,
        };
        let trimmed = without_comment.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() {
                map.insert(key.to_string(), val.to_string());
            }
        }
    }

    map
}

/// Read and parse an OpenOrb `.conf` file from disk.
pub fn parse_oorb_conf_file(path: impl AsRef<Path>) -> Result<BTreeMap<String, String>> {
    let content = fs::read_to_string(path)?;
    Ok(parse_oorb_conf(&content))
}
