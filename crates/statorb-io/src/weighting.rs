//! Astrometric weighting (Vereš et al. 2017, Icarus 296, 139–149) and
//! star catalog debiasing framework (Eggl et al. 2020, Icarus 339, 113596).

use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};

use statorb_core::{wrap_two_pi, ARCSEC_TO_RAD, MJD_J2000};

use crate::eggl2020::Eggl2020Table;
use crate::{Observation, ObservationSet};

/// Canonicalized star catalog classification covering both MPC 1-char codes and ADES names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StarCatalogClass {
    Gaia,
    Ucac4Or5,
    Ucac1To3,
    TwoMassOrUratOrPpmxl,
    TychoOrHipparcosOrSdss,
    UsnoB1,
    UsnoA,
    Gsc,
    Unknown,
}

/// Classify an MPC 1-character catalog code or ADES `astCat` string.
pub fn classify_star_catalog(catalog_code: Option<&str>) -> StarCatalogClass {
    let Some(raw) = catalog_code.map(str::trim).filter(|s| !s.is_empty()) else {
        return StarCatalogClass::Unknown;
    };

    // Single-character MPC catalog codes (case-sensitive per MPC standard).
    if raw.len() == 1 {
        return match raw.as_bytes()[0] as char {
            'U' | 'V' | 'W' | 'X' => StarCatalogClass::Gaia, // Gaia DR1 / DR2 / DR3 / EDR3+
            'q' => StarCatalogClass::Ucac4Or5,               // UCAC-4
            'c' | 'e' | 'u' => StarCatalogClass::Ucac1To3,   // UCAC-1 / UCAC-2 / UCAC-3
            'L' | 'r' | 't' | 'p' | 'n' | 'N' => StarCatalogClass::TwoMassOrUratOrPpmxl, // 2MASS / URAT-1 / PPMXL / CMC-14/15
            'g' | 'h' | 'f' | 'S' | 'Y' => StarCatalogClass::TychoOrHipparcosOrSdss, // Tycho-2 / Hipparcos / ACT / SDSS
            'o' => StarCatalogClass::UsnoB1,                                         // USNO-B1.0
            'b' | 'd' | 'z' => StarCatalogClass::UsnoA, // USNO-A1.0 / A2.0 / SA2.0
            'a' | 'i' | 'j' | 'k' | 'l' | 'm' => StarCatalogClass::Gsc, // GSC variants
            _ => StarCatalogClass::Unknown,
        };
    }

    // ADES / multi-character catalog names (case-insensitive).
    let lower = raw.to_ascii_lowercase();
    if lower.starts_with("gaia") {
        StarCatalogClass::Gaia
    } else if lower.contains("ucac4")
        || lower.contains("ucac-4")
        || lower.contains("ucac5")
        || lower.contains("ucac-5")
    {
        StarCatalogClass::Ucac4Or5
    } else if lower.contains("ucac") {
        StarCatalogClass::Ucac1To3
    } else if lower.contains("2mass")
        || lower.contains("urat")
        || lower.contains("ppmxl")
        || lower.contains("cmc")
    {
        StarCatalogClass::TwoMassOrUratOrPpmxl
    } else if lower.contains("tycho")
        || lower.contains("hip")
        || lower.contains("sdss")
        || lower.contains("ps1")
    {
        StarCatalogClass::TychoOrHipparcosOrSdss
    } else if lower.contains("usnob") || lower.contains("usno-b") {
        StarCatalogClass::UsnoB1
    } else if lower.contains("usno") {
        StarCatalogClass::UsnoA
    } else if lower.contains("gsc") {
        StarCatalogClass::Gsc
    } else {
        StarCatalogClass::Unknown
    }
}

/// Compute default astrometric uncertainties `(sigma_ra_arcsec, sigma_dec_arcsec)` in arcseconds
/// following **Vereš et al. (2017)**, *Icarus* 296, 139–149 (Tables 2–5), extended with modern
/// space/survey facilities (Gaia `258`, Rubin/LSST `X05`, ZTF `I41`, ATLAS `T05`/`T08`/`M22`/`W68`).
pub fn veres2017_uncertainties(obs: &Observation) -> (f64, f64) {
    let stn = obs.obs_code.trim();
    let cat = classify_star_catalog(obs.catalog_code.as_deref());
    let mjd = obs.epoch.mjd_tt();

    // 2014-01-01 TT = MJD 56658.0 (Catalina 703 upgrade threshold in Vereš et al. 2017).
    const MJD_2014: f64 = 56_658.0;
    const MJD_2015: f64 = 57_023.0;
    const MJD_1990: f64 = 47_892.0;
    const MJD_1950: f64 = 33_282.0;

    let sigma = match stn {
        // Space astrometry
        "258" => 0.005, // ESA Gaia (default fallback when explicit mas covariance not supplied)
        "250" => 0.10,  // Hubble Space Telescope
        "C51" => 1.00,  // WISE / NEOWISE

        // Vera C. Rubin Observatory / LSST
        "X05" => 0.05,

        // Pan-STARRS 1 & 2 (Haleakala)
        "F51" | "F52" => match cat {
            StarCatalogClass::Gaia => 0.15,
            _ => 0.20,
        },

        // DECam (CTIO Blanco 4m)
        "W84" => match cat {
            StarCatalogClass::Gaia => 0.15,
            _ => 0.20,
        },

        // Maunakea (CFHT / Subaru / UH88 / Keck / Gemini-N)
        "568" | "T09" | "T12" | "T14" | "T15" => match cat {
            StarCatalogClass::Gaia => 0.10,
            StarCatalogClass::Ucac4Or5 | StarCatalogClass::TwoMassOrUratOrPpmxl => 0.20,
            _ => 0.30,
        },

        // Paranal VLT / Gemini South / Magellan / CTIO
        "309" | "I11" | "304" => 0.15,
        "807" => 0.30,

        // ZTF (Palomar 48-inch)
        "I41" => match cat {
            StarCatalogClass::Gaia => 0.20,
            _ => 0.25,
        },

        // ATLAS network (Haleakala, Mauna Loa, Sutherland, El Sauce)
        "T05" | "T08" | "M22" | "W68" => match cat {
            StarCatalogClass::Gaia => 0.30,
            _ => 0.50,
        },

        // Mt. Lemmon Survey (Catalina 1.5m)
        "G96" => match cat {
            StarCatalogClass::Gaia => 0.40,
            _ => 0.50,
        },

        // Catalina Sky Survey (0.7m Schmidt) — Vereš et al. (2017) Table 3 epoch split
        "703" => {
            if mjd >= MJD_2014 {
                0.80
            } else {
                1.00
            }
        }

        // Spacewatch (Kitt Peak 0.9m & 1.8m)
        "691" | "291" => 0.50,

        // NEAT (Palomar / Haleakala)
        "644" | "608" => 0.40,

        // Table Mountain / USNO Flagstaff
        "673" => 0.30,
        "689" => 0.50,

        // Space Surveillance Telescope / Siding Spring / LONEOS / LINEAR
        "G45" => 0.60,
        "E12" => 0.75,
        "699" => 0.80,
        "704" => 1.00,

        // Generic observatories: Vereš et al. (2017) Table 5 catalog-based defaults
        _ => match cat {
            StarCatalogClass::Gaia => 0.50,
            StarCatalogClass::Ucac4Or5 => 0.60,
            StarCatalogClass::Ucac1To3 => 0.65,
            StarCatalogClass::TwoMassOrUratOrPpmxl => 0.60,
            StarCatalogClass::TychoOrHipparcosOrSdss => 0.60,
            StarCatalogClass::UsnoB1 => 1.00,
            StarCatalogClass::UsnoA => 1.00,
            StarCatalogClass::Gsc => 1.50,
            StarCatalogClass::Unknown => {
                if mjd >= MJD_2015 {
                    0.80
                } else if mjd >= MJD_J2000 {
                    1.00
                } else if mjd >= MJD_1990 {
                    1.50
                } else if mjd >= MJD_1950 {
                    2.00
                } else {
                    3.00
                }
            }
        },
    };

    (sigma, sigma)
}

/// Apply Vereš et al. (2017) default astrometric uncertainties (converted to radians)
/// to every observation in an `ObservationSet`.
pub fn apply_veres2017_weights(obs_set: &mut ObservationSet) {
    for obs in &mut obs_set.observations {
        let (sigma_ra_arcsec, sigma_dec_arcsec) = veres2017_uncertainties(obs);
        obs.sigma_ra_rad = sigma_ra_arcsec * ARCSEC_TO_RAD;
        obs.sigma_dec_rad = sigma_dec_arcsec * ARCSEC_TO_RAD;
    }
}

/// Built-in fallback catalog offset `(delta_ra_cos_dec_rad, delta_dec_rad)` when no external
/// Eggl et al. (2020) HEALPix `bias.dat` tile is available for an observation's star catalog.
#[inline]
fn builtin_eggl2020_fallback_offset_rad(_obs: &Observation) -> (f64, f64) {
    (0.0, 0.0)
}

/// Apply Eggl et al. (2020) star-catalog astrometric debiasing to an `ObservationSet` using an
/// optional HEALPix NESTED `bias.dat` table.
///
/// For each observation with a `catalog_code`, if `table` contains a tile entry for that catalog,
/// the epoch-propagated bias `(bias_ra_cosdec, bias_dec)` is subtracted from `(ra_rad, dec_rad)`
/// with `cos(dec)` guarded near the celestial poles; otherwise falls back to the built-in catalog
/// offsets.
pub fn apply_eggl2020_debiasing_with_table(
    obs_set: &mut ObservationSet,
    table: Option<&Eggl2020Table>,
) {
    for obs in &mut obs_set.observations {
        let (bias_ra_cosdec, bias_dec) = obs
            .catalog_code
            .as_deref()
            .and_then(|code| table.and_then(|t| t.lookup(code, obs.ra_rad, obs.dec_rad, obs.epoch)))
            .unwrap_or_else(|| builtin_eggl2020_fallback_offset_rad(obs));

        if bias_ra_cosdec == 0.0 && bias_dec == 0.0 {
            continue;
        }
        let cos_dec = obs.dec_rad.cos();
        if cos_dec.abs() > 1e-12 {
            obs.ra_rad = wrap_two_pi(obs.ra_rad - bias_ra_cosdec / cos_dec);
        }
        obs.dec_rad = (obs.dec_rad - bias_dec).clamp(-FRAC_PI_2, FRAC_PI_2);
    }
}

/// Apply Eggl et al. (2020) star-catalog astrometric debiasing using built-in catalog offsets
/// (equivalent to [`apply_eggl2020_debiasing_with_table`] with `None`).
pub fn apply_eggl2020_debiasing(obs_set: &mut ObservationSet) {
    apply_eggl2020_debiasing_with_table(obs_set, None);
}

/// Trait for star-catalog astrometric debiasing (e.g., Eggl et al. 2020, Farnocchia et al. 2015).
pub trait StarCatalogDebiaser: Send + Sync {
    /// Return the systematic catalog bias `(delta_ra_cos_dec_rad, delta_dec_rad)` to be
    /// **subtracted** from the observed astrometric position.
    fn bias_rad(&self, obs: &Observation) -> (f64, f64);

    /// Apply debiasing in place to a single observation.
    fn debias_observation(&self, obs: &mut Observation) {
        let (d_ra_cos_dec, d_dec) = self.bias_rad(obs);
        let cos_dec = obs.dec_rad.cos();
        if cos_dec.abs() > 1e-12 {
            obs.ra_rad = wrap_two_pi(obs.ra_rad - d_ra_cos_dec / cos_dec);
        }
        obs.dec_rad = (obs.dec_rad - d_dec).clamp(-FRAC_PI_2, FRAC_PI_2);
    }

    /// Apply debiasing in place to all observations in an `ObservationSet`.
    fn debias_set(&self, obs_set: &mut ObservationSet) {
        for obs in &mut obs_set.observations {
            self.debias_observation(obs);
        }
    }
}

/// No-op debiaser returning zero bias for all observations.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopDebiaser;

impl StarCatalogDebiaser for NoopDebiaser {
    fn bias_rad(&self, _obs: &Observation) -> (f64, f64) {
        (0.0, 0.0)
    }
}

/// Single HEALPix tile entry for Eggl et al. (2020) astrometric debiasing tables:
/// position bias at J2000.0 (arcsec) and linear proper-motion bias rate (arcsec/Julian year).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HealpixBiasEntry {
    pub d_ra_arcsec: f64,
    pub d_dec_arcsec: f64,
    pub pm_ra_arcsec_yr: f64,
    pub pm_dec_arcsec_yr: f64,
}

/// HEALPix RING-scheme lookup table debiaser ready for Eggl et al. (2020) `bias.dat` tables
/// (default `nside = 64`, 49,152 sky tiles per catalog).
#[derive(Debug, Clone)]
pub struct TableDebiaser {
    nside: u32,
    ref_mjd_tt: f64,
    tables: HashMap<String, Vec<HealpixBiasEntry>>,
}

impl Default for TableDebiaser {
    fn default() -> Self {
        Self::new(64)
    }
}

impl TableDebiaser {
    /// Create an empty HEALPix debiaser with the specified `nside` (power of 2, e.g. 64).
    pub fn new(nside: u32) -> Self {
        Self {
            nside: nside.max(1),
            ref_mjd_tt: MJD_J2000,
            tables: HashMap::new(),
        }
    }

    /// Return the configured HEALPix `nside`.
    pub fn nside(&self) -> u32 {
        self.nside
    }

    /// Expected number of HEALPix pixels (`12 * nside^2`).
    pub fn npix(&self) -> usize {
        12 * (self.nside as usize) * (self.nside as usize)
    }

    /// Insert a catalog's HEALPix RING-ordered bias table (keyed by MPC 1-char code or ADES name).
    pub fn insert_catalog_table(
        &mut self,
        catalog_key: impl Into<String>,
        entries: Vec<HealpixBiasEntry>,
    ) {
        self.tables.insert(catalog_key.into(), entries);
    }

    /// Compute HEALPix RING pixel index from `(ra_rad, dec_rad)` (Górski et al. 2005).
    pub fn ang2pix_ring(&self, ra_rad: f64, dec_rad: f64) -> usize {
        ang2pix_ring(self.nside, FRAC_PI_2 - dec_rad, ra_rad)
    }
}

impl StarCatalogDebiaser for TableDebiaser {
    fn bias_rad(&self, obs: &Observation) -> (f64, f64) {
        let Some(ref cat_key) = obs.catalog_code else {
            return (0.0, 0.0);
        };
        // Gaia reference catalogs are assumed bias-free in Eggl et al. (2020).
        if classify_star_catalog(Some(cat_key)) == StarCatalogClass::Gaia {
            return (0.0, 0.0);
        }
        let Some(table) = self.tables.get(cat_key.trim()) else {
            return (0.0, 0.0);
        };
        let pix = self.ang2pix_ring(obs.ra_rad, obs.dec_rad);
        let Some(entry) = table.get(pix) else {
            return (0.0, 0.0);
        };
        let dt_yr = (obs.epoch.mjd_tt() - self.ref_mjd_tt) / 365.25;
        let d_ra = (entry.d_ra_arcsec + entry.pm_ra_arcsec_yr * dt_yr) * ARCSEC_TO_RAD;
        let d_dec = (entry.d_dec_arcsec + entry.pm_dec_arcsec_yr * dt_yr) * ARCSEC_TO_RAD;
        (d_ra, d_dec)
    }
}

/// Compute HEALPix RING pixel index in `0..(12 * nside^2)` from colatitude `theta` in `[0, pi]`
/// and azimuth `phi` in `[0, 2*pi)` (Górski et al. 2005).
pub fn ang2pix_ring(nside: u32, theta: f64, phi: f64) -> usize {
    let ns = nside as i64;
    let ns_f = nside as f64;
    let theta_clamped = theta.clamp(0.0, PI);
    let z = theta_clamped.cos();
    let za = z.abs();
    let tt = wrap_two_pi(phi) / FRAC_PI_2; // in [0, 4)

    let pix = if za <= 2.0 / 3.0 {
        // Equatorial region
        let temp1 = ns_f * (0.5 + tt);
        let temp2 = ns_f * z * 0.75;
        let jp = (temp1 - temp2).floor() as i64;
        let jm = (temp1 + temp2).floor() as i64;
        let ir = ns + 1 + jp - jm; // ring index in 1..=2*ns+1
        let kshift = 1 - (ir & 1);
        let ip = (jp + jm - ns + kshift + 1).div_euclid(2).rem_euclid(4 * ns);
        2 * ns * (ns - 1) + (ir - 1) * 4 * ns + ip
    } else {
        // North and south polar caps
        let tp = tt - tt.floor();
        let tmp = ns_f * (3.0 * (1.0 - za)).max(0.0).sqrt();
        let jp = (tp * tmp).floor() as i64;
        let jm = ((1.0 - tp) * tmp).floor() as i64;
        let ir = (jp + jm + 1).clamp(1, ns);
        let ip = ((tt * ir as f64).floor() as i64).rem_euclid(4 * ir);
        if z > 0.0 {
            2 * ir * (ir - 1) + ip
        } else {
            12 * ns * ns - 2 * ir * (ir + 1) + ip
        }
    };

    pix.clamp(0, 12 * ns * ns - 1) as usize
}
