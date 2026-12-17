//! Eggl et al. (2020) HEALPix NESTED star-catalog astrometric debiasing tables
//! (*Icarus* 339, 113596; JPL `debias_hires2018` / `bias.dat`).
//!
//! Provides exact pure-Rust HEALPix nested pixel indexing ([`ang2pix_nest`], Górski et al.
//! 2005, *ApJ* 622, 759) and a parser/evaluator ([`Eggl2020Table`]) for JPL `bias.dat` files
//! (`NSIDE = 64`, 49,152 sky tiles per catalog, with epoch-dependent proper-motion propagation).

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;
use std::path::Path;

use serde::{Deserialize, Serialize};
use statorb_core::{wrap_two_pi, Epoch, Result, StatOrbError, ARCSEC_TO_RAD, MJD_J2000};

use crate::weighting::StarCatalogDebiaser;
use crate::Observation;

/// Maximum `nside` supported by 32-bit pixel indices (`12 * 16384^2 = 3,221,225,472 < u32::MAX`).
const MAX_NSIDE_U32: u32 = 16_384;

/// Spread the low 16 bits of `v` into even bit positions (0, 2, 4, ..., 30).
#[inline]
fn spread_bits(v: u32) -> u32 {
    let mut x = v & 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    x
}

/// Compute the exact HEALPix **NESTED** pixel index in `[0, 12 * nside^2)` from equatorial
/// right ascension `ra_rad` and declination `dec_rad` (Górski et al. 2005, *ApJ* 622, 759).
///
/// `nside` must be a power of two (e.g. `1`, `2`, ..., `64` for Eggl et al. 2020's 49,152-tile
/// `bias.dat`, up to `16384`). Returns `0` if `nside == 0` or if either angle is non-finite.
pub fn ang2pix_nest(nside: u32, ra_rad: f64, dec_rad: f64) -> u32 {
    if nside == 0 || !ra_rad.is_finite() || !dec_rad.is_finite() {
        return 0;
    }
    let ns = if nside.is_power_of_two() {
        nside.min(MAX_NSIDE_U32)
    } else {
        nside.next_power_of_two().min(MAX_NSIDE_U32)
    };
    let order = ns.trailing_zeros();
    let ns_i = ns as i64;
    let ns_f = ns as f64;

    let dec = dec_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
    let z = dec.sin();
    let za = z.abs();
    let cos_dec = dec.cos();

    let mut tt = wrap_two_pi(ra_rad) / FRAC_PI_2; // in [0, 4)
    if tt >= 4.0 {
        tt = 0.0;
    }

    let (face_num, ix, iy) = if za <= 2.0 / 3.0 {
        // Equatorial zone: |z| <= 2/3.
        let temp1 = ns_f * (0.5 + tt);
        let temp2 = ns_f * z * 0.75;
        let jp = ((temp1 - temp2).floor() as i64).clamp(0, 5 * ns_i - 1);
        let jm = ((temp1 + temp2).floor() as i64).clamp(0, 5 * ns_i - 1);
        let ifp = (jp >> order) as u32;
        let ifm = (jm >> order) as u32;
        let face = if ifp == ifm {
            ifp | 4
        } else if ifp < ifm {
            ifp
        } else {
            ifm + 8
        };
        let mask = ns_i - 1;
        let ix = (jm & mask) as u32;
        let iy = (ns_i - (jp & mask) - 1) as u32;
        (face, ix, iy)
    } else {
        // North and south polar caps: |z| > 2/3.
        let ntt = (tt.floor() as u32).min(3);
        let tp = (tt - ntt as f64).clamp(0.0, 1.0);
        // Cancellation-free 1 - |z| = cos^2(dec) / (1 + |sin(dec)|).
        let one_minus_za = (cos_dec * cos_dec) / (1.0 + za);
        let tmp = ns_f * (3.0 * one_minus_za).max(0.0).sqrt();

        let jp = ((tp * tmp).floor() as i64).clamp(0, ns_i - 1) as u32;
        let jm = (((1.0 - tp) * tmp).floor() as i64).clamp(0, ns_i - 1) as u32;
        if z >= 0.0 {
            (ntt, ns - jm - 1, ns - jp - 1)
        } else {
            (ntt + 8, jp, jm)
        }
    };

    let ipf = spread_bits(ix) | (spread_bits(iy) << 1);
    (face_num << (2 * order)) | ipf
}

/// Single HEALPix tile entry from an Eggl et al. (2020) `bias.dat` table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Eggl2020Bias {
    /// Systematic position bias in `RA * cos(Dec)` at J2000.0 (arcseconds).
    pub dra_arcsec: f64,
    /// Systematic position bias in `Dec` at J2000.0 (arcseconds).
    pub ddec_arcsec: f64,
    /// Systematic proper-motion bias in `RA * cos(Dec)` (milliarcseconds / Julian year).
    pub dpm_ra_mas_yr: f64,
    /// Systematic proper-motion bias in `Dec` (milliarcseconds / Julian year).
    pub dpm_dec_mas_yr: f64,
}

/// Full Eggl et al. (2020) HEALPix NESTED star-catalog debiasing table (`bias.dat`).
///
/// Stores `12 * nside^2` sky tiles (49,152 for the official `NSIDE = 64` JPL table) for each
/// star catalog listed in the file header, and computes epoch-propagated astrometric biases.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Eggl2020Table {
    nside: u32,
    catalog_order: Vec<String>,
    catalogs: HashMap<String, Vec<Eggl2020Bias>>,
}

/// Map common ADES `astCat` identifiers to their official MPC 1-character catalog code
/// used as column headers in JPL Eggl et al. (2020) `bias.dat`.
fn ades_to_mpc_catalog_code(raw: &str) -> Option<&'static str> {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "usnoa1" | "usno-a1" | "usno-a1.0" => Some("a"),
        "usnosa1" | "usno-sa1" | "usno-sa1.0" => Some("b"),
        "usnoa2" | "usno-a2" | "usno-a2.0" => Some("c"),
        "usnosa2" | "usno-sa2" | "usno-sa2.0" => Some("d"),
        "ucac1" | "ucac-1" => Some("e"),
        "tycho1" | "tycho-1" => Some("f"),
        "tycho2" | "tycho-2" => Some("g"),
        "gsc1.0" => Some("i"),
        "gsc1.1" => Some("j"),
        "gsc1.2" => Some("k"),
        "gsc2.2" => Some("l"),
        "gsc2.3" => Some("m"),
        "act" => Some("n"),
        "usnob1" | "usno-b1" | "usno-b1.0" => Some("o"),
        "ppm" => Some("p"),
        "ucac4" | "ucac-4" => Some("q"),
        "ucac2" | "ucac-2" => Some("r"),
        "usnob2" | "usno-b2" => Some("s"),
        "ppmxl" => Some("t"),
        "ucac3" | "ucac-3" => Some("u"),
        "nomad" => Some("v"),
        "cmc14" | "cmc-14" => Some("w"),
        "hip2" | "hipparcos2" => Some("x"),
        "2mass" => Some("L"),
        "cmc15" | "cmc-15" => Some("N"),
        "sdss7" | "sdss-dr7" | "sdss8" | "sdss-dr8" => Some("S"),
        "urat1" | "urat-1" => Some("T"),
        "gaia1" | "gaiadr1" | "gaia-dr1" => Some("U"),
        "gaia2" | "gaiadr2" | "gaia-dr2" => Some("V"),
        "gaia3" | "gaia3e" | "gaiadr3" | "gaia-dr3" | "gaiaedr3" => Some("W"),
        "ucac5" | "ucac-5" => Some("Y"),
        _ => None,
    }
}

/// Infer power-of-2 `nside` from total HEALPix pixel count `npix = 12 * nside^2`.
fn nside_from_npix(npix: usize) -> Result<u32> {
    if npix == 0 || !npix.is_multiple_of(12) {
        return Err(StatOrbError::Parse(format!(
            "Eggl 2020 bias table row count {npix} is not 12 * nside^2"
        )));
    }
    let q = npix / 12;
    let root = (q as f64).sqrt().round() as u32;
    if root == 0
        || root > MAX_NSIDE_U32
        || !root.is_power_of_two()
        || 12usize * (root as usize) * (root as usize) != npix
    {
        return Err(StatOrbError::Parse(format!(
            "Eggl 2020 bias table row count {npix} does not correspond to a power-of-2 HEALPix nside"
        )));
    }
    Ok(root)
}

/// Check whether a token can plausibly be a star catalog code (MPC 1-char or ADES identifier).
fn is_plausible_catalog_token(tok: &str) -> bool {
    !tok.is_empty()
        && tok
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        && tok.bytes().any(|b| b.is_ascii_alphabetic())
}

/// Extract the `n_catalogs` catalog codes from `!` header comment lines of a `bias.dat` file.
fn parse_header_catalog_codes(header_lines: &[&str], n_catalogs: usize) -> Result<Vec<String>> {
    // 1. Check for an explicit `catalogs:` / `catalog_codes:` directive.
    for line in header_lines.iter().rev() {
        let trimmed = line.trim_start_matches('!').trim();
        let lower = trimmed.to_ascii_lowercase();
        for prefix in ["catalogs:", "catalog_codes:", "catalog codes:"] {
            if let Some(rest) = lower.strip_prefix(prefix) {
                let offset = trimmed.len().saturating_sub(rest.len());
                let codes: Vec<String> = trimmed[offset..]
                    .split_whitespace()
                    .map(String::from)
                    .collect();
                if codes.len() == n_catalogs && codes.iter().all(|c| is_plausible_catalog_token(c))
                {
                    return Ok(codes);
                }
            }
        }
    }

    // 2. Prefer a `!` line whose whitespace-separated tokens are `n_catalogs` single-char MPC codes
    //    (matching JPL `debias_hires2018/bias.dat` format).
    for line in header_lines.iter().rev() {
        let trimmed = line.trim_start_matches('!').trim();
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() == n_catalogs
            && tokens
                .iter()
                .all(|t| t.len() == 1 && t.as_bytes()[0].is_ascii_alphabetic())
        {
            return Ok(tokens.into_iter().map(String::from).collect());
        }
    }

    // 3. Fallback: accept the last `!` line with `n_catalogs` plausible catalog-code tokens
    //    (e.g. ADES names such as `UCAC4 USNOB1`).
    for line in header_lines.iter().rev() {
        let trimmed = line.trim_start_matches('!').trim();
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.len() == n_catalogs && tokens.iter().all(|t| is_plausible_catalog_token(t)) {
            return Ok(tokens.into_iter().map(String::from).collect());
        }
    }

    Err(StatOrbError::Parse(format!(
        "could not locate a `!` header line listing {n_catalogs} catalog codes in Eggl 2020 bias table"
    )))
}

impl Eggl2020Table {
    /// Construct an `Eggl2020Table` from in-memory per-catalog HEALPix NESTED arrays.
    ///
    /// `nside` must be a power of two (`1..=16384`) and every catalog vector must have length
    /// `12 * nside^2`.
    pub fn from_catalogs(nside: u32, catalogs: HashMap<String, Vec<Eggl2020Bias>>) -> Result<Self> {
        if nside == 0 || nside > MAX_NSIDE_U32 || !nside.is_power_of_two() {
            return Err(StatOrbError::InvalidArgument(format!(
                "HEALPix nside must be a power of two in 1..={MAX_NSIDE_U32}, got {nside}"
            )));
        }
        let npix = 12usize * (nside as usize) * (nside as usize);
        if catalogs.is_empty() {
            return Err(StatOrbError::InvalidArgument(
                "Eggl 2020 table requires at least one catalog".into(),
            ));
        }
        for (code, entries) in &catalogs {
            if entries.len() != npix {
                return Err(StatOrbError::InvalidArgument(format!(
                    "catalog '{code}' has {} pixels, expected {npix} for nside={nside}",
                    entries.len()
                )));
            }
        }
        let mut catalog_order: Vec<String> = catalogs.keys().cloned().collect();
        catalog_order.sort();
        Ok(Self {
            nside,
            catalog_order,
            catalogs,
        })
    }

    /// Parse an official Eggl et al. (2020) / JPL `bias.dat` string.
    ///
    /// Format:
    /// - Header comment lines starting with `!`, one of which lists the catalog codes in column
    ///   order (e.g. `! a b c ...` or `! catalogs: q o`).
    /// - Followed by `12 * nside^2` pixel rows (49,152 for standard `NSIDE = 64`), ordered by
    ///   HEALPix NESTED pixel index, each containing `4 * n_catalogs` floating-point values:
    ///   `(dRA_arcsec, dDec_arcsec, dpmRA_mas_yr, dpmDec_mas_yr)` per catalog.
    pub fn from_bias_dat_str(content: &str) -> Result<Self> {
        let mut header_lines: Vec<&str> = Vec::new();
        let mut data_lines: Vec<&str> = Vec::new();

        for raw_line in content.lines() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('!') {
                header_lines.push(trimmed);
            } else {
                data_lines.push(trimmed);
            }
        }

        if data_lines.is_empty() {
            return Err(StatOrbError::Parse(
                "Eggl 2020 bias.dat contains no pixel rows".into(),
            ));
        }

        let npix = data_lines.len();
        let nside = nside_from_npix(npix)?;

        // Determine number of columns/catalogs from the first data row.
        let first_count = data_lines[0].split_whitespace().count();
        if first_count == 0 || !first_count.is_multiple_of(4) {
            return Err(StatOrbError::Parse(format!(
                "Eggl 2020 bias.dat row 0 has {first_count} columns (expected a positive multiple of 4)"
            )));
        }
        let n_catalogs = first_count / 4;
        let catalog_order = parse_header_catalog_codes(&header_lines, n_catalogs)?;

        let mut per_catalog: Vec<Vec<Eggl2020Bias>> =
            (0..n_catalogs).map(|_| Vec::with_capacity(npix)).collect();

        let mut row_vals: Vec<f64> = Vec::with_capacity(first_count);
        for (pix_idx, line) in data_lines.iter().enumerate() {
            row_vals.clear();
            for tok in line.split_whitespace() {
                let v = tok.parse::<f64>().map_err(|_| {
                    StatOrbError::Parse(format!(
                        "invalid float '{tok}' in Eggl 2020 bias.dat pixel row {pix_idx}"
                    ))
                })?;
                if !v.is_finite() {
                    return Err(StatOrbError::Parse(format!(
                        "non-finite value '{tok}' in Eggl 2020 bias.dat pixel row {pix_idx}"
                    )));
                }
                row_vals.push(v);
            }
            if row_vals.len() != first_count {
                return Err(StatOrbError::Parse(format!(
                    "Eggl 2020 bias.dat pixel row {pix_idx} has {} values, expected {first_count}",
                    row_vals.len()
                )));
            }
            for (cat_idx, chunk) in row_vals.as_chunks::<4>().0.iter().enumerate() {
                per_catalog[cat_idx].push(Eggl2020Bias {
                    dra_arcsec: chunk[0],
                    ddec_arcsec: chunk[1],
                    dpm_ra_mas_yr: chunk[2],
                    dpm_dec_mas_yr: chunk[3],
                });
            }
        }

        let mut catalogs = HashMap::with_capacity(n_catalogs);
        for (code, entries) in catalog_order.iter().cloned().zip(per_catalog) {
            catalogs.insert(code, entries);
        }

        Ok(Self {
            nside,
            catalog_order,
            catalogs,
        })
    }

    /// Read and parse an Eggl et al. (2020) `bias.dat` file from disk.
    pub fn from_bias_dat_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bias_dat_str(&String::from_utf8_lossy(&bytes))
    }

    /// HEALPix `NSIDE` resolution of this table (typically `64`).
    pub fn nside(&self) -> u32 {
        self.nside
    }

    /// Total number of HEALPix pixels (`12 * nside^2`, typically `49_152`).
    pub fn npix(&self) -> usize {
        12usize * (self.nside as usize) * (self.nside as usize)
    }

    /// Catalog codes present in the table, in file column order.
    pub fn catalog_codes(&self) -> &[String] {
        &self.catalog_order
    }

    /// Resolve a catalog identifier (exact MPC 1-char code, exact table key, or ADES alias).
    fn resolve_catalog(&self, catalog_code: &str) -> Option<&[Eggl2020Bias]> {
        let key = catalog_code.trim();
        if key.is_empty() {
            return None;
        }
        if let Some(entries) = self.catalogs.get(key) {
            return Some(entries);
        }
        if let Some(mpc_code) = ades_to_mpc_catalog_code(key) {
            if let Some(entries) = self.catalogs.get(mpc_code) {
                return Some(entries);
            }
        }
        None
    }

    /// Return true if this table contains entries for `catalog_code` (or its MPC alias).
    pub fn has_catalog(&self, catalog_code: &str) -> bool {
        self.resolve_catalog(catalog_code).is_some()
    }

    /// Look up the raw HEALPix tile entry `(dRA, dDec, dpmRA, dpmDec)` for `(catalog_code, ra_rad, dec_rad)`.
    pub fn tile_bias(&self, catalog_code: &str, ra_rad: f64, dec_rad: f64) -> Option<Eggl2020Bias> {
        let entries = self.resolve_catalog(catalog_code)?;
        let pix = ang2pix_nest(self.nside, ra_rad, dec_rad) as usize;
        entries.get(pix).copied()
    }

    /// Compute the epoch-propagated astrometric bias `(bias_ra_cosdec_rad, bias_dec_rad)` in
    /// radians to be **subtracted** from observed `(RA*cos(Dec), Dec)`.
    ///
    /// Propagates the J2000.0 tile bias to `epoch` using:
    /// - `dt_yr = (epoch.mjd_tt() - MJD_J2000) / 365.25`
    /// - `bias_ra_cosdec_rad = (dra_arcsec + dpm_ra_mas_yr * 1e-3 * dt_yr) * ARCSEC_TO_RAD`
    /// - `bias_dec_rad = (ddec_arcsec + dpm_dec_mas_yr * 1e-3 * dt_yr) * ARCSEC_TO_RAD`
    pub fn lookup(
        &self,
        catalog_code: &str,
        ra_rad: f64,
        dec_rad: f64,
        epoch: Epoch,
    ) -> Option<(f64, f64)> {
        let tile = self.tile_bias(catalog_code, ra_rad, dec_rad)?;
        let dt_yr = (epoch.mjd_tt() - MJD_J2000) / 365.25;
        let bias_ra_cosdec_rad =
            (tile.dra_arcsec + tile.dpm_ra_mas_yr * 1e-3 * dt_yr) * ARCSEC_TO_RAD;
        let bias_dec_rad = (tile.ddec_arcsec + tile.dpm_dec_mas_yr * 1e-3 * dt_yr) * ARCSEC_TO_RAD;
        Some((bias_ra_cosdec_rad, bias_dec_rad))
    }
}

impl StarCatalogDebiaser for Eggl2020Table {
    fn bias_rad(&self, obs: &Observation) -> (f64, f64) {
        let Some(ref code) = obs.catalog_code else {
            return (0.0, 0.0);
        };
        self.lookup(code, obs.ra_rad, obs.dec_rad, obs.epoch)
            .unwrap_or((0.0, 0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weighting::apply_eggl2020_debiasing_with_table;
    use crate::ObservationSet;
    use statorb_core::{TimeScale, DEG_TO_RAD, TWO_PI};
    use std::f64::consts::{FRAC_PI_4, PI};

    #[test]
    fn ang2pix_nest_nside1_covers_all_12_base_faces() {
        // Exact centers of the 12 HEALPix base faces:
        // North polar cap (0..4): z = 2/3, phi = pi/4 + k*pi/2
        // Equatorial belt (4..8): z = 0, phi = k*pi/2
        // South polar cap (8..12): z = -2/3, phi = pi/4 + k*pi/2
        let dec_north = (2.0_f64 / 3.0).asin();
        let dec_south = (-2.0_f64 / 3.0).asin();

        let mut seen = [false; 12];
        for k in 0..4u32 {
            let p_n = ang2pix_nest(1, FRAC_PI_4 + k as f64 * FRAC_PI_2, dec_north);
            assert_eq!(p_n, k, "north face {k}");
            seen[p_n as usize] = true;

            let p_eq = ang2pix_nest(1, k as f64 * FRAC_PI_2, 0.0);
            assert_eq!(p_eq, 4 + k, "equatorial face {}", 4 + k);
            seen[p_eq as usize] = true;

            let p_s = ang2pix_nest(1, FRAC_PI_4 + k as f64 * FRAC_PI_2, dec_south);
            assert_eq!(p_s, 8 + k, "south face {}", 8 + k);
            seen[p_s as usize] = true;
        }
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn ang2pix_nest_nside64_bounds_and_hierarchy() {
        let npix_64 = 12 * 64 * 64;
        assert_eq!(npix_64, 49_152);

        // Poles, equator, polar-cap boundaries, RA=0/2pi wraps, and negative RA.
        let test_ras = [
            -1e-9,
            0.0,
            1e-12,
            FRAC_PI_4,
            FRAC_PI_2,
            PI,
            3.0 * FRAC_PI_2,
            TWO_PI - 1e-12,
            TWO_PI,
            TWO_PI + 1e-9,
            -TWO_PI,
        ];
        let test_decs = [
            -FRAC_PI_2,
            -FRAC_PI_2 + 1e-12,
            (-2.0_f64 / 3.0).asin() - 1e-6,
            (-2.0_f64 / 3.0).asin(),
            (-2.0_f64 / 3.0).asin() + 1e-6,
            -0.5,
            0.0,
            0.5,
            (2.0_f64 / 3.0).asin() - 1e-6,
            (2.0_f64 / 3.0).asin(),
            (2.0_f64 / 3.0).asin() + 1e-6,
            FRAC_PI_2 - 1e-12,
            FRAC_PI_2,
        ];

        for &ra in &test_ras {
            for &dec in &test_decs {
                let p = ang2pix_nest(64, ra, dec);
                assert!(p < npix_64, "out of range pixel {p} at ra={ra}, dec={dec}");
            }
        }

        // RA=0 and RA=2*pi must map to the identical pixel everywhere.
        for &dec in &test_decs {
            assert_eq!(ang2pix_nest(64, 0.0, dec), ang2pix_nest(64, TWO_PI, dec));
        }

        // Exact HEALPix NESTED quadtree hierarchy: pix(2*nside) >> 2 == pix(nside)
        // across interior points over the entire sphere (both equatorial and polar zones).
        for i_ra in 0..37 {
            let ra = (i_ra as f64 + 0.37) * TWO_PI / 37.0;
            for i_dec in 0..25 {
                let z = -0.98 + 1.96 * (i_dec as f64) / 24.0;
                let dec = z.asin();
                let mut parent = ang2pix_nest(1, ra, dec);
                for &ns in &[2u32, 4, 8, 16, 32, 64] {
                    let child = ang2pix_nest(ns, ra, dec);
                    assert_eq!(
                        child >> 2,
                        parent,
                        "quadtree mismatch at nside={ns}, ra={ra}, dec={dec}"
                    );
                    parent = child;
                }
                assert_eq!(ang2pix_nest(64, ra, dec) >> 12, ang2pix_nest(1, ra, dec));
            }
        }
    }

    #[test]
    fn parses_synthetic_bias_dat_and_applies_proper_motion_debiasing() {
        // Build a synthetic NSIDE=2 (48-pixel) bias.dat for two catalogs: 'q' (UCAC4) and 'o' (USNO-B1).
        let target_ra = 123.45 * DEG_TO_RAD;
        let target_dec = 30.0 * DEG_TO_RAD;
        let target_pix = ang2pix_nest(2, target_ra, target_dec) as usize;

        let mut text = String::from(
            "! Synthetic Eggl et al. (2020) HEALPix NESTED bias.dat\n\
             ! Columns: dRA[arcsec] dDec[arcsec] dpmRA[mas/yr] dpmDec[mas/yr]\n\
             !   q   o\n\
             ! dRA dDec dpmRA dpmDec dRA dDec dpmRA dpmDec\n",
        );
        for pix in 0..48 {
            if pix == target_pix {
                // Catalog 'q': dRA = +0.120", dDec = -0.080", dpmRA = +4.0 mas/yr, dpmDec = -2.0 mas/yr
                // Catalog 'o': dRA = -0.250", dDec = +0.150", dpmRA = +1.0 mas/yr, dpmDec = +3.0 mas/yr
                text.push_str(
                    "  0.1200  -0.0800   4.0000  -2.0000  -0.2500   0.1500   1.0000   3.0000\n",
                );
            } else {
                text.push_str(
                    "  0.0000   0.0000   0.0000   0.0000   0.0000   0.0000   0.0000   0.0000\n",
                );
            }
        }

        let table = Eggl2020Table::from_bias_dat_str(&text).unwrap();
        assert_eq!(table.nside(), 2);
        assert_eq!(table.npix(), 48);
        assert_eq!(table.catalog_codes(), &["q", "o"]);
        assert!(table.has_catalog("q"));
        assert!(table.has_catalog("UCAC4")); // ADES alias resolves to 'q'
        assert!(table.has_catalog("USNOB1")); // ADES alias resolves to 'o'
        assert!(!table.has_catalog("W"));

        // Exact epoch 10.0 Julian years after J2000.0 (TT).
        let epoch = Epoch::from_mjd(MJD_J2000 + 10.0 * 365.25, TimeScale::Tt);
        let (bias_ra_cosdec, bias_dec) = table.lookup("q", target_ra, target_dec, epoch).unwrap();
        // dRA = 0.120 + (4.0 * 1e-3) * 10 = 0.160 arcsec
        // dDec = -0.080 + (-2.0 * 1e-3) * 10 = -0.100 arcsec
        assert!((bias_ra_cosdec - 0.160 * ARCSEC_TO_RAD).abs() < 1e-15);
        assert!((bias_dec - (-0.100 * ARCSEC_TO_RAD)).abs() < 1e-15);

        // ADES name "UCAC4" must yield identical bias.
        assert_eq!(
            table.lookup("UCAC4", target_ra, target_dec, epoch),
            Some((bias_ra_cosdec, bias_dec))
        );

        // Apply debiasing to an ObservationSet via apply_eggl2020_debiasing_with_table.
        let obs_ucac4 = Observation {
            designation: "2024 TEST".into(),
            epoch,
            ra_rad: target_ra,
            dec_rad: target_dec,
            sigma_ra_rad: 0.2 * ARCSEC_TO_RAD,
            sigma_dec_rad: 0.2 * ARCSEC_TO_RAD,
            corr_ra_dec: 0.0,
            mag: None,
            mag_band: None,
            mag_sigma: None,
            obs_code: "F51".into(),
            catalog_code: Some("UCAC4".into()),
            observer_offset_au: None,
            observer_offset_is_heliocentric: false,
            active: true,
        };
        let obs_gaia = Observation {
            catalog_code: Some("Gaia3".into()),
            ..obs_ucac4.clone()
        };
        let obs_pole = Observation {
            dec_rad: FRAC_PI_2,
            catalog_code: Some("q".into()),
            ..obs_ucac4.clone()
        };

        let mut set = ObservationSet::new("2024 TEST", vec![obs_ucac4, obs_gaia, obs_pole]);
        apply_eggl2020_debiasing_with_table(&mut set, Some(&table));

        // UCAC4 observation shifted by exact analytical (-bias_ra_cosdec / cos(dec), -bias_dec).
        let expected_ra = target_ra - (0.160 * ARCSEC_TO_RAD) / target_dec.cos();
        let expected_dec = target_dec - (-0.100 * ARCSEC_TO_RAD);
        assert!((set.observations[0].ra_rad - expected_ra).abs() < 1e-15);
        assert!((set.observations[0].dec_rad - expected_dec).abs() < 1e-15);

        // Gaia3 not in table -> untouched.
        assert_eq!(set.observations[1].ra_rad, target_ra);
        assert_eq!(set.observations[1].dec_rad, target_dec);

        // Pole observation stays finite (cos(dec) guard prevents division by zero).
        assert!(set.observations[2].ra_rad.is_finite());
        assert!(set.observations[2].dec_rad.is_finite());
    }

    #[test]
    fn parses_full_nside64_table_and_file() {
        let mut text = String::with_capacity(49_152 * 16 + 64);
        text.push_str("! q\n");
        let target_ra = 2.0;
        let target_dec = -0.4;
        let target_pix = ang2pix_nest(64, target_ra, target_dec) as usize;
        for pix in 0..49_152 {
            if pix == target_pix {
                text.push_str("0.05 -0.03 1.5 -0.5\n");
            } else {
                text.push_str("0 0 0 0\n");
            }
        }
        let path = std::env::temp_dir().join("statorb_test_eggl2020_bias.dat");
        std::fs::write(&path, &text).unwrap();
        let table = Eggl2020Table::from_bias_dat_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(table.nside(), 64);
        assert_eq!(table.npix(), 49_152);
        let ep = Epoch::from_mjd(MJD_J2000, TimeScale::Tt);
        let (dra, ddec) = table.lookup("q", target_ra, target_dec, ep).unwrap();
        assert!((dra - 0.05 * ARCSEC_TO_RAD).abs() < 1e-15);
        assert!((ddec - (-0.03 * ARCSEC_TO_RAD)).abs() < 1e-15);
    }
}
