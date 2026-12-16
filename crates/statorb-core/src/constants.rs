//! Standard IAU / JPL DE440 astrodynamics constants.
//! Internal units: AU, days, radians.

use std::f64::consts::PI;

/// Two pi.
pub const TWO_PI: f64 = 2.0 * PI;

/// Degrees to radians conversion factor.
pub const DEG_TO_RAD: f64 = PI / 180.0;

/// Radians to degrees conversion factor.
pub const RAD_TO_DEG: f64 = 180.0 / PI;

/// Arcseconds to radians conversion factor.
pub const ARCSEC_TO_RAD: f64 = PI / (180.0 * 3600.0);

/// Radians to arcseconds conversion factor.
pub const RAD_TO_ARCSEC: f64 = (180.0 * 3600.0) / PI;

/// Exact IAU 2012 Astronomical Unit in kilometers.
pub const AU_KM: f64 = 149_597_870.7;

/// Exact IAU 2012 Astronomical Unit in meters.
pub const AU_M: f64 = 149_597_870_700.0;

/// Seconds per Julian day.
pub const DAY_SEC: f64 = 86_400.0;

/// Julian days per Julian century.
pub const JULIAN_CENTURY_DAYS: f64 = 36_525.0;

/// MJD offset relative to JD (JD = MJD + MJD_OFFSET).
pub const MJD_OFFSET: f64 = 2_400_000.5;

/// J2000.0 epoch in JD (TT).
pub const JD_J2000: f64 = 2_451_545.0;

/// J2000.0 epoch in MJD (TT).
pub const MJD_J2000: f64 = 51_544.5;

/// Speed of light in km/s (exact SI).
pub const C_KM_S: f64 = 299_792.458;

/// Speed of light in AU/day.
pub const C_AU_DAY: f64 = C_KM_S * DAY_SEC / AU_KM;

/// Reciprocal speed of light (light-time per AU, in days/AU).
pub const INV_C_DAY_AU: f64 = 1.0 / C_AU_DAY;

/// Gaussian gravitational constant k (rad/day).
pub const GAUSS_K: f64 = 0.017_202_098_95;

/// Standard solar gravitational parameter GM_Sun in AU^3/day^2 (k^2, matches DE440 to 1e-10).
pub const GM_SUN: f64 = GAUSS_K * GAUSS_K;

/// JPL DE440 solar GM in AU^3/day^2.
pub const GM_SUN_DE440: f64 = 2.959_122_082_841_195_6e-4;

/// Mean obliquity of the ecliptic at J2000.0 (IAU 1976 / OpenOrb standard: 84381.448 arcsec).
pub const OBLIQUITY_J2000_IAU1976: f64 = 84_381.448 * ARCSEC_TO_RAD;

/// Mean obliquity of the ecliptic at J2000.0 (IAU 2006 / JPL DE440: 84381.406 arcsec).
pub const OBLIQUITY_J2000_IAU2006: f64 = 84_381.406 * ARCSEC_TO_RAD;

/// Default obliquity used for ICRF Equatorial <-> J2000 Ecliptic transforms.
pub const OBLIQUITY_J2000: f64 = OBLIQUITY_J2000_IAU1976;

/// Earth equatorial radius in km (WGS84 / IERS).
pub const EARTH_RADIUS_KM: f64 = 6_378.137;

/// Earth equatorial radius in AU.
pub const EARTH_RADIUS_AU: f64 = EARTH_RADIUS_KM / AU_KM;

/// Earth flattening (WGS84).
pub const EARTH_FLATTENING: f64 = 1.0 / 298.257_223_563;

/// Solar radius in AU.
pub const SUN_RADIUS_AU: f64 = 696_000.0 / AU_KM;

/// JPL DE440 planetary & lunar GM values in AU^3/day^2.
/// Indexed by PlanetId: Mercury..Pluto, Moon, Earth, Earth-Moon barycenter.
pub const GM_MERCURY: f64 = 4.912_480_450_364_76e-11;
pub const GM_VENUS: f64 = 7.243_452_332_644_12e-10;
pub const GM_EMB: f64 = 8.997_011_395_900_98e-10;
pub const GM_EARTH: f64 = 8.887_692_446_725_55e-10;
pub const GM_MOON: f64 = 1.093_189_491_754_30e-11;
pub const GM_MARS: f64 = 9.549_548_829_725_81e-11;
pub const GM_JUPITER: f64 = 2.825_345_825_225_79e-7;
pub const GM_SATURN: f64 = 8.459_705_993_376_29e-8;
pub const GM_URANUS: f64 = 1.292_026_564_968_24e-8;
pub const GM_NEPTUNE: f64 = 1.524_357_347_885_19e-8;
pub const GM_PLUTO: f64 = 2.175_096_464_893_36e-12;

/// TT - TAI offset in seconds (exact).
pub const TT_MINUS_TAI_SEC: f64 = 32.184;

/// Normalize angle to [0, 2*pi).
#[inline]
pub fn wrap_two_pi(angle: f64) -> f64 {
    let a = angle.rem_euclid(TWO_PI);
    if a >= TWO_PI {
        0.0
    } else {
        a
    }
}

/// Normalize angle to [-pi, pi).
#[inline]
pub fn wrap_pi(angle: f64) -> f64 {
    let a = (angle + PI).rem_euclid(TWO_PI) - PI;
    if a >= PI {
        -PI
    } else {
        a
    }
}
