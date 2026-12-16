//! Astronomical time scales (UTC, UT1, TAI, TT, TDB), IERS Delta-T (`TT - UT1`) tables,
//! ISO-8601 parsing/formatting (ADES compatible), and Epoch representation.

use crate::constants::{DAY_SEC, MJD_J2000, MJD_OFFSET, TT_MINUS_TAI_SEC};
use crate::error::{Result, StatOrbError};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::OnceLock;

/// Astronomical time scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimeScale {
    Utc = 1,
    Ut1 = 2,
    Tt = 3,
    Tai = 4,
    Tdb = 5,
}

impl TimeScale {
    /// Convert from pyoorb integer convention (1=UTC, 2=UT1, 3=TT, 4=TAI, 5=TDB).
    pub fn from_code(code: i32) -> Result<Self> {
        match code {
            1 => Ok(Self::Utc),
            2 => Ok(Self::Ut1),
            3 => Ok(Self::Tt),
            4 => Ok(Self::Tai),
            5 => Ok(Self::Tdb),
            _ => Err(StatOrbError::InvalidArgument(format!(
                "unknown timescale code: {code}"
            ))),
        }
    }

    pub fn to_code(self) -> i32 {
        self as i32
    }
}

/// Leap-second table entries: (MJD UTC start, TAI - UTC in seconds).
/// Covers full IERS Bulletin C history from 1972 through 2026.
const LEAP_SECONDS: &[(f64, f64)] = &[
    (41317.0, 10.0), // 1972-01-01
    (41499.0, 11.0), // 1972-07-01
    (41683.0, 12.0), // 1973-01-01
    (42048.0, 13.0), // 1974-01-01
    (42413.0, 14.0), // 1975-01-01
    (42778.0, 15.0), // 1976-01-01
    (43144.0, 16.0), // 1977-01-01
    (43509.0, 17.0), // 1978-01-01
    (43874.0, 18.0), // 1979-01-01
    (44239.0, 19.0), // 1980-01-01
    (44786.0, 20.0), // 1981-07-01
    (45151.0, 21.0), // 1982-07-01
    (45516.0, 22.0), // 1983-07-01
    (46247.0, 23.0), // 1985-07-01
    (47161.0, 24.0), // 1988-01-01
    (47892.0, 25.0), // 1990-01-01
    (48257.0, 26.0), // 1991-01-01
    (48804.0, 27.0), // 1992-07-01
    (49169.0, 28.0), // 1993-07-01
    (49534.0, 29.0), // 1994-07-01
    (50083.0, 30.0), // 1996-01-01
    (50630.0, 31.0), // 1997-07-01
    (51179.0, 32.0), // 1999-01-01
    (53736.0, 33.0), // 2006-01-01
    (54832.0, 34.0), // 2009-01-01
    (56109.0, 35.0), // 2012-07-01
    (57204.0, 36.0), // 2015-07-01
    (57754.0, 37.0), // 2017-01-01
];

/// Return TAI - UTC in seconds at a given UTC MJD.
pub fn tai_minus_utc_sec(mjd_utc: f64) -> f64 {
    if mjd_utc < LEAP_SECONDS[0].0 {
        return 10.0;
    }
    let mut offset = LEAP_SECONDS[0].1;
    for &(mjd_start, sec) in LEAP_SECONDS {
        if mjd_utc >= mjd_start {
            offset = sec;
        } else {
            break;
        }
    }
    offset
}

/// Fairhead & Bretagnon (1990) / IAU SOFA low-order TDB - TT approximation in seconds (accurate to ~20 microseconds).
pub fn tdb_minus_tt_sec(mjd_tt: f64) -> f64 {
    let t = (mjd_tt - MJD_J2000) / 36_525.0; // Julian centuries since J2000
    let g = (357.53 + 35_999.050_29 * t).to_radians();
    0.001_657 * g.sin() + 0.000_014 * (2.0 * g).sin()
}

/// Convert Gregorian calendar `(year, month, day_frac)` to MJD (timescale-neutral).
fn calendar_to_mjd(year: i32, month: u32, day_frac: f64) -> Result<f64> {
    if !(1..=12).contains(&month) {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid month: {month}"
        )));
    }
    let day_int = day_frac.floor() as i64;
    let frac = day_frac - day_frac.floor();
    let (y, m) = if month <= 2 {
        (year as i64 - 1, month as i64 + 12)
    } else {
        (year as i64, month as i64)
    };
    let a = y.div_euclid(100);
    let b = 2 - a + a.div_euclid(4);
    let jd_noon = (365.25 * (y + 4716) as f64).floor()
        + (30.6001 * (m + 1) as f64).floor()
        + day_int as f64
        + b as f64
        - 1524.5;
    Ok((jd_noon + frac) - MJD_OFFSET)
}

/// Convert MJD (timescale-neutral) to Gregorian calendar `(year, month, day_frac)`.
fn mjd_to_calendar(mjd: f64) -> (i32, u32, f64) {
    let jd = mjd + MJD_OFFSET + 0.5;
    let z = jd.floor() as i64;
    let f = jd - z as f64;
    let a = if z < 2_299_161 {
        z
    } else {
        let alpha = ((z as f64 - 1_867_216.25) / 36_524.25).floor() as i64;
        z + 1 + alpha - alpha.div_euclid(4)
    };
    let b = a + 1524;
    let c = ((b as f64 - 122.1) / 365.25).floor() as i64;
    let d = (365.25 * c as f64).floor() as i64;
    let e = ((b - d) as f64 / 30.6001).floor() as i64;
    let day = (b - d - (30.6001 * e as f64).floor() as i64) as f64 + f;
    let month = if e < 14 { e - 1 } else { e - 13 };
    let year = if month > 2 { c - 4716 } else { c - 4715 };
    (year as i32, month as u32, day)
}

/// Number of days in a Gregorian calendar month.
fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (year % 4 == 0 && year % 100 != 0) || year % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Built-in IERS historical Delta-T (`TT - UT1` in seconds) table: `(year, month, day, delta_t_sec)`.
/// Sources: IERS Bulletin A/B & USNO historical `deltat.data` (1955–2026).
const BUILTIN_DELTA_T_IERS: &[(i32, u32, f64, f64)] = &[
    (1955, 1, 1.0, 31.10),
    (1956, 1, 1.0, 31.35),
    (1957, 1, 1.0, 31.68),
    (1958, 1, 1.0, 32.18),
    (1959, 1, 1.0, 32.68),
    (1960, 1, 1.0, 33.15),
    (1961, 1, 1.0, 33.59),
    (1962, 1, 1.0, 34.00),
    (1963, 1, 1.0, 34.47),
    (1964, 1, 1.0, 35.03),
    (1965, 1, 1.0, 35.73),
    (1966, 1, 1.0, 36.54),
    (1967, 1, 1.0, 37.43),
    (1968, 1, 1.0, 38.29),
    (1969, 1, 1.0, 39.20),
    (1970, 1, 1.0, 40.18),
    (1971, 1, 1.0, 41.17),
    (1972, 1, 1.0, 42.23),
    (1973, 1, 1.0, 43.37),
    (1974, 1, 1.0, 44.49),
    (1975, 1, 1.0, 45.48),
    (1976, 1, 1.0, 46.46),
    (1977, 1, 1.0, 47.52),
    (1978, 1, 1.0, 48.53),
    (1979, 1, 1.0, 49.59),
    (1980, 1, 1.0, 50.54),
    (1981, 1, 1.0, 51.38),
    (1982, 1, 1.0, 52.17),
    (1983, 1, 1.0, 52.96),
    (1984, 1, 1.0, 53.79),
    (1985, 1, 1.0, 54.34),
    (1986, 1, 1.0, 54.87),
    (1987, 1, 1.0, 55.32),
    (1988, 1, 1.0, 55.82),
    (1989, 1, 1.0, 56.30),
    (1990, 1, 1.0, 56.86),
    (1991, 1, 1.0, 57.57),
    (1992, 1, 1.0, 58.31),
    (1993, 1, 1.0, 59.12),
    (1994, 1, 1.0, 59.98),
    (1995, 1, 1.0, 60.78),
    (1996, 1, 1.0, 61.63),
    (1997, 1, 1.0, 62.30),
    (1998, 1, 1.0, 62.97),
    (1999, 1, 1.0, 63.47),
    (2000, 1, 1.0, 63.83),
    (2001, 1, 1.0, 64.09),
    (2002, 1, 1.0, 64.30),
    (2003, 1, 1.0, 64.47),
    (2004, 1, 1.0, 64.57),
    (2005, 1, 1.0, 64.69),
    (2006, 1, 1.0, 64.85),
    (2007, 1, 1.0, 65.15),
    (2008, 1, 1.0, 65.46),
    (2009, 1, 1.0, 65.78),
    (2010, 1, 1.0, 66.07),
    (2011, 1, 1.0, 66.32),
    (2012, 1, 1.0, 66.60),
    (2013, 1, 1.0, 66.91),
    (2014, 1, 1.0, 67.28),
    (2015, 1, 1.0, 67.64),
    (2016, 1, 1.0, 68.10),
    (2017, 1, 1.0, 68.59),
    (2018, 1, 1.0, 68.97),
    (2019, 1, 1.0, 69.22),
    (2020, 1, 1.0, 69.36),
    (2021, 1, 1.0, 69.36),
    (2022, 1, 1.0, 69.29),
    (2023, 1, 1.0, 69.22),
    (2024, 1, 1.0, 69.18),
    (2025, 1, 1.0, 69.16),
    (2026, 1, 1.0, 69.15),
];

/// Table of `Delta-T = TT - UT1` (seconds) as a function of MJD (UT1) for accurate
/// `UT1 <-> TT` conversions.
///
/// Supports parsing standard `ET-UT.dat` / USNO `deltat.data` files (`YYYY MM DD delta_t`,
/// `decimal_year delta_t`, or `mjd delta_t`) as well as a built-in IERS historical table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaTTable {
    /// Sorted `(mjd_ut1, delta_t_sec)` entries.
    entries: Vec<(f64, f64)>,
}

impl Default for DeltaTTable {
    fn default() -> Self {
        Self::builtin()
    }
}

impl DeltaTTable {
    /// Return the built-in IERS historical Delta-T table (1955–2026).
    pub fn builtin() -> Self {
        let entries = BUILTIN_DELTA_T_IERS
            .iter()
            .map(|&(y, m, d, dt)| {
                let mjd = calendar_to_mjd(y, m, d).expect("valid builtin calendar date");
                (mjd, dt)
            })
            .collect();
        Self { entries }
    }

    /// Global singleton reference to the built-in table for fast `Epoch` UT1 conversions.
    pub fn global_builtin() -> &'static Self {
        static TABLE: OnceLock<DeltaTTable> = OnceLock::new();
        TABLE.get_or_init(Self::builtin)
    }

    /// Construct a table from `(mjd_ut1, delta_t_sec)` pairs (automatically sorted by MJD).
    pub fn from_entries(mut entries: Vec<(f64, f64)>) -> Result<Self> {
        if entries.is_empty() {
            return Err(StatOrbError::InsufficientData(
                "DeltaTTable requires at least one entry".into(),
            ));
        }
        for &(mjd, dt) in &entries {
            if !mjd.is_finite() || !dt.is_finite() {
                return Err(StatOrbError::InvalidArgument(
                    "non-finite value in DeltaTTable entries".into(),
                ));
            }
        }
        entries.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(Self { entries })
    }

    /// Parse `ET-UT.dat` / USNO `deltat.data` text content.
    ///
    /// Automatically recognizes:
    /// - 4-column calendar rows: `YYYY MM DD delta_t_sec`
    /// - 2-column MJD rows: `mjd delta_t_sec` (when column 0 > 10000)
    /// - 2-column decimal-year rows: `year delta_t_sec` (when column 0 <= 10000)
    ///
    /// Blank lines, `#`/`!` comments, and non-numeric header lines are skipped.
    pub fn parse_et_ut(content: &str) -> Result<Self> {
        let mut entries = Vec::new();
        for raw_line in content.lines() {
            let line = raw_line.split(['#', '!']).next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() >= 4 {
                if let (Ok(y), Ok(m), Ok(d), Ok(dt)) = (
                    toks[0].parse::<i32>(),
                    toks[1].parse::<u32>(),
                    toks[2].parse::<f64>(),
                    toks[3].parse::<f64>(),
                ) {
                    if (1..=12).contains(&m) && (1.0..32.0).contains(&d) {
                        let mjd = calendar_to_mjd(y, m, d)?;
                        entries.push((mjd, dt));
                        continue;
                    }
                }
            }
            if toks.len() >= 2 {
                if let (Ok(x), Ok(dt)) = (toks[0].parse::<f64>(), toks[1].parse::<f64>()) {
                    let mjd = if x > 10_000.0 {
                        x
                    } else {
                        // Decimal year -> MJD (Julian year convention anchored at J2000.0).
                        MJD_J2000 + (x - 2000.0) * 365.25
                    };
                    entries.push((mjd, dt));
                }
            }
        }
        if entries.is_empty() {
            return Err(StatOrbError::Parse(
                "no valid Delta-T records found in ET-UT data".into(),
            ));
        }
        Self::from_entries(entries)
    }

    /// Load an `ET-UT.dat` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::parse_et_ut(&content)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Evaluate `Delta-T = TT - UT1` in seconds at `mjd_ut1` using piecewise-linear
    /// interpolation inside the table range and smooth clamping at table boundaries.
    pub fn delta_t_sec(&self, mjd_ut1: f64) -> f64 {
        let n = self.entries.len();
        if n == 1 || mjd_ut1 <= self.entries[0].0 {
            return self.entries[0].1;
        }
        if mjd_ut1 >= self.entries[n - 1].0 {
            return self.entries[n - 1].1;
        }
        let idx = self.entries.partition_point(|&(m, _)| m <= mjd_ut1);
        let i0 = idx.saturating_sub(1);
        let i1 = idx.min(n - 1);
        let (m0, dt0) = self.entries[i0];
        let (m1, dt1) = self.entries[i1];
        if (m1 - m0).abs() < 1e-15 {
            return dt0;
        }
        let frac = (mjd_ut1 - m0) / (m1 - m0);
        dt0 + frac * (dt1 - dt0)
    }

    /// Convert MJD (UT1) to MJD (TT).
    #[inline]
    pub fn ut1_to_tt(&self, mjd_ut1: f64) -> f64 {
        mjd_ut1 + self.delta_t_sec(mjd_ut1) / DAY_SEC
    }

    /// Convert MJD (TT) to MJD (UT1) via fixed-point iteration (exact to `< 1e-15` days).
    pub fn tt_to_ut1(&self, mjd_tt: f64) -> f64 {
        let mut ut1 = mjd_tt - self.delta_t_sec(mjd_tt) / DAY_SEC;
        for _ in 0..3 {
            ut1 = mjd_tt - self.delta_t_sec(ut1) / DAY_SEC;
        }
        ut1
    }
}

/// Immutable astronomical epoch stored internally as MJD (TT) for lossless arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct Epoch {
    /// Modified Julian Date in Terrestrial Time (TT).
    mjd_tt: f64,
}

impl Epoch {
    pub const J2000: Self = Self { mjd_tt: MJD_J2000 };

    /// Create an epoch from MJD in the given timescale.
    pub fn from_mjd(mjd: f64, scale: TimeScale) -> Self {
        let mjd_tt = match scale {
            TimeScale::Tt => mjd,
            TimeScale::Tai => mjd + TT_MINUS_TAI_SEC / DAY_SEC,
            TimeScale::Utc => {
                let leap = tai_minus_utc_sec(mjd);
                mjd + (leap + TT_MINUS_TAI_SEC) / DAY_SEC
            }
            TimeScale::Ut1 => DeltaTTable::global_builtin().ut1_to_tt(mjd),
            TimeScale::Tdb => {
                // Two fixed-point iterations for TT = TDB - (TDB - TT).
                let mut tt = mjd - tdb_minus_tt_sec(mjd) / DAY_SEC;
                tt = mjd - tdb_minus_tt_sec(tt) / DAY_SEC;
                tt
            }
        };
        Self { mjd_tt }
    }

    /// Create an epoch from MJD (UT1) using an explicit `DeltaTTable`.
    pub fn from_ut1_with_table(mjd_ut1: f64, table: &DeltaTTable) -> Self {
        Self {
            mjd_tt: table.ut1_to_tt(mjd_ut1),
        }
    }

    /// Create an epoch from JD in the given timescale.
    pub fn from_jd(jd: f64, scale: TimeScale) -> Self {
        Self::from_mjd(jd - MJD_OFFSET, scale)
    }

    /// Create an epoch from Gregorian calendar date (year, month, day_with_fraction).
    pub fn from_calendar(year: i32, month: u32, day_frac: f64, scale: TimeScale) -> Result<Self> {
        let mjd = calendar_to_mjd(year, month, day_frac)?;
        Ok(Self::from_mjd(mjd, scale))
    }

    /// Parse an ISO-8601 timestamp (ADES standard, UTC by default unless an explicit
    /// `+HH:MM` / `-HH:MM` timezone offset is provided).
    ///
    /// Accepts `YYYY-MM-DDTHH:MM:SS[.fff][Z|±HH:MM]`, `YYYY-MM-DD HH:MM:SS...`,
    /// `YYYY-MM-DDTHH:MM[Z]`, and date-only `YYYY-MM-DD`.
    pub fn from_iso8601(s: &str) -> Result<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(StatOrbError::Parse("empty ISO-8601 timestamp".into()));
        }

        // Split date and optional time part at 'T', 't', or whitespace.
        let (date_str, time_and_tz) = match trimmed.find(['T', 't', ' ']) {
            Some(idx) => (&trimmed[..idx], Some(trimmed[idx + 1..].trim())),
            None => (trimmed, None),
        };

        // Parse YYYY-MM-DD (allow leading '-' for negative years).
        let (neg_year, rest_date) = if let Some(r) = date_str.strip_prefix('-') {
            (true, r)
        } else {
            (false, date_str)
        };
        let date_parts: Vec<&str> = rest_date.split('-').collect();
        if date_parts.len() != 3 {
            return Err(StatOrbError::Parse(format!("invalid ISO-8601 date: '{s}'")));
        }
        let year_mag: i32 = date_parts[0]
            .parse()
            .map_err(|_| StatOrbError::Parse(format!("invalid year in ISO-8601: '{s}'")))?;
        let year = if neg_year { -year_mag } else { year_mag };
        let month: u32 = date_parts[1]
            .parse()
            .map_err(|_| StatOrbError::Parse(format!("invalid month in ISO-8601: '{s}'")))?;
        let day: u32 = date_parts[2]
            .parse()
            .map_err(|_| StatOrbError::Parse(format!("invalid day in ISO-8601: '{s}'")))?;

        let max_day = days_in_month(year, month);
        if max_day == 0 || day < 1 || day > max_day {
            return Err(StatOrbError::Parse(format!(
                "invalid calendar date {year:04}-{month:02}-{day:02} in ISO-8601: '{s}'"
            )));
        }

        let mut sec_of_day = 0.0_f64;
        let mut tz_offset_sec = 0.0_f64;

        if let Some(t_str) = time_and_tz {
            if !t_str.is_empty() {
                // Separate timezone suffix ('Z', 'z', '+HH:MM', '-HH:MM', '+HHMM', '-HHMM').
                let time_core = if let Some(stripped) = t_str.strip_suffix(['Z', 'z']) {
                    stripped
                } else if let Some(pos) = t_str.rfind(['+', '-']) {
                    let tz_part = &t_str[pos..];
                    let sign = if tz_part.starts_with('-') { -1.0 } else { 1.0 };
                    let tz_digits = &tz_part[1..];
                    let (tz_h, tz_m) = if let Some((h_s, m_s)) = tz_digits.split_once(':') {
                        (
                            h_s.parse::<u32>().map_err(|_| {
                                StatOrbError::Parse(format!("invalid timezone offset in '{s}'"))
                            })?,
                            m_s.parse::<u32>().map_err(|_| {
                                StatOrbError::Parse(format!("invalid timezone offset in '{s}'"))
                            })?,
                        )
                    } else if tz_digits.len() == 4 {
                        (
                            tz_digits[..2].parse::<u32>().map_err(|_| {
                                StatOrbError::Parse(format!("invalid timezone offset in '{s}'"))
                            })?,
                            tz_digits[2..].parse::<u32>().map_err(|_| {
                                StatOrbError::Parse(format!("invalid timezone offset in '{s}'"))
                            })?,
                        )
                    } else if tz_digits.len() == 2 {
                        (
                            tz_digits.parse::<u32>().map_err(|_| {
                                StatOrbError::Parse(format!("invalid timezone offset in '{s}'"))
                            })?,
                            0,
                        )
                    } else {
                        return Err(StatOrbError::Parse(format!(
                            "invalid timezone offset in '{s}'"
                        )));
                    };
                    if tz_h > 23 || tz_m > 59 {
                        return Err(StatOrbError::Parse(format!(
                            "timezone offset out of range in '{s}'"
                        )));
                    }
                    tz_offset_sec = sign * (tz_h as f64 * 3600.0 + tz_m as f64 * 60.0);
                    &t_str[..pos]
                } else {
                    t_str
                };

                let time_parts: Vec<&str> = time_core.split(':').collect();
                if time_parts.len() != 2 && time_parts.len() != 3 {
                    return Err(StatOrbError::Parse(format!("invalid ISO-8601 time: '{s}'")));
                }
                let hour: u32 = time_parts[0]
                    .parse()
                    .map_err(|_| StatOrbError::Parse(format!("invalid hour in '{s}'")))?;
                let minute: u32 = time_parts[1]
                    .parse()
                    .map_err(|_| StatOrbError::Parse(format!("invalid minute in '{s}'")))?;
                let second: f64 = if time_parts.len() == 3 {
                    time_parts[2]
                        .parse()
                        .map_err(|_| StatOrbError::Parse(format!("invalid second in '{s}'")))?
                } else {
                    0.0
                };
                if hour > 23 || minute > 59 || !(0.0..61.0).contains(&second) {
                    return Err(StatOrbError::Parse(format!(
                        "time out of range in ISO-8601: '{s}'"
                    )));
                }
                sec_of_day = hour as f64 * 3600.0 + minute as f64 * 60.0 + second;
            }
        }

        // Convert local time to UTC by subtracting timezone offset.
        let mjd_midnight = calendar_to_mjd(year, month, day as f64)?;
        let mjd_utc = mjd_midnight + (sec_of_day - tz_offset_sec) / DAY_SEC;
        Ok(Self::from_mjd(mjd_utc, TimeScale::Utc))
    }

    /// Format this epoch as an ADES-compliant ISO-8601 UTC string (`YYYY-MM-DDTHH:MM:SS.ssssssZ`).
    pub fn to_iso8601(self) -> String {
        self.to_iso8601_with_precision(TimeScale::Utc, 6)
    }

    /// Format this epoch as an ISO-8601 string in the specified `TimeScale` with `decimals`
    /// fractional-second digits (`0..=9`). Handles midnight rollover without producing `60`s.
    pub fn to_iso8601_with_precision(self, scale: TimeScale, decimals: usize) -> String {
        let dec = decimals.min(9);
        let scale_factor = 10_u64.pow(dec as u32);
        let mjd_val = self.mjd(scale);
        let mut day_mjd = mjd_val.floor();
        let frac_day = mjd_val - day_mjd;

        let max_units = 86_400_u64 * scale_factor;
        let mut units = (frac_day * (max_units as f64)).round() as u64;
        if units >= max_units {
            day_mjd += 1.0;
            units = 0;
        }

        let (year, month, day_f) = mjd_to_calendar(day_mjd);
        let day = day_f.round() as u32;

        let total_sec = units / scale_factor;
        let frac_units = units % scale_factor;
        let hour = total_sec / 3600;
        let minute = (total_sec % 3600) / 60;
        let second = total_sec % 60;

        let suffix = if scale == TimeScale::Utc { "Z" } else { "" };
        if dec == 0 {
            format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{suffix}")
        } else {
            format!(
                "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{frac_units:0dec$}{suffix}"
            )
        }
    }

    #[inline]
    pub fn mjd_tt(self) -> f64 {
        self.mjd_tt
    }

    #[inline]
    pub fn jd_tt(self) -> f64 {
        self.mjd_tt + MJD_OFFSET
    }

    #[inline]
    pub fn mjd_tdb(self) -> f64 {
        self.mjd_tt + tdb_minus_tt_sec(self.mjd_tt) / DAY_SEC
    }

    #[inline]
    pub fn jd_tdb(self) -> f64 {
        self.mjd_tdb() + MJD_OFFSET
    }

    #[inline]
    pub fn mjd_tai(self) -> f64 {
        self.mjd_tt - TT_MINUS_TAI_SEC / DAY_SEC
    }

    pub fn mjd_utc(self) -> f64 {
        let tai = self.mjd_tai();
        // Iterate twice to handle leap-second boundary cleanly.
        let mut utc = tai - tai_minus_utc_sec(tai) / DAY_SEC;
        utc = tai - tai_minus_utc_sec(utc) / DAY_SEC;
        utc
    }

    /// Return MJD (UT1) using the built-in IERS Delta-T table.
    pub fn mjd_ut1(self) -> f64 {
        DeltaTTable::global_builtin().tt_to_ut1(self.mjd_tt)
    }

    /// Return MJD (UT1) using an explicit `DeltaTTable`.
    pub fn mjd_ut1_with_table(self, table: &DeltaTTable) -> f64 {
        table.tt_to_ut1(self.mjd_tt)
    }

    pub fn mjd(self, scale: TimeScale) -> f64 {
        match scale {
            TimeScale::Tt => self.mjd_tt(),
            TimeScale::Tai => self.mjd_tai(),
            TimeScale::Utc => self.mjd_utc(),
            TimeScale::Ut1 => self.mjd_ut1(),
            TimeScale::Tdb => self.mjd_tdb(),
        }
    }

    pub fn jd(self, scale: TimeScale) -> f64 {
        self.mjd(scale) + MJD_OFFSET
    }

    /// Add days in TT.
    #[inline]
    pub fn add_days(self, dt_days: f64) -> Self {
        Self {
            mjd_tt: self.mjd_tt + dt_days,
        }
    }

    /// Difference in days (self - other) in TT.
    #[inline]
    pub fn sub_days(self, other: Self) -> f64 {
        self.mjd_tt - other.mjd_tt
    }

    /// Convert to (year, month, day_with_fraction) in the requested timescale.
    pub fn to_calendar(self, scale: TimeScale) -> (i32, u32, f64) {
        mjd_to_calendar(self.mjd(scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_timescale_roundtrips() {
        let mjds = [41_317.5, 51_544.5, 57_754.25, 60_500.75];
        for &mjd in &mjds {
            for scale in [
                TimeScale::Utc,
                TimeScale::Ut1,
                TimeScale::Tai,
                TimeScale::Tt,
                TimeScale::Tdb,
            ] {
                let ep = Epoch::from_mjd(mjd, scale);
                let back = ep.mjd(scale);
                assert!(
                    (back - mjd).abs() < 1e-12,
                    "roundtrip failed for {scale:?} at MJD {mjd}: err={:.3e}",
                    (back - mjd).abs()
                );
            }
        }

        // Verify J2000.0 offsets: TT - TAI = 32.184 s, TAI - UTC = 32.0 s (1 ULP of MJD ~ 0.6 us).
        let j2000 = Epoch::J2000;
        let tt_minus_tai = (j2000.mjd_tt() - j2000.mjd_tai()) * DAY_SEC;
        let tai_minus_utc = (j2000.mjd_tai() - j2000.mjd_utc()) * DAY_SEC;
        assert!((tt_minus_tai - 32.184).abs() < 1e-5);
        assert!((tai_minus_utc - 32.0).abs() < 1e-5);

        // Verify UT1 - TT at J2000.0 is ~63.83 s (IERS).
        let delta_t_j2000 = (j2000.mjd_tt() - j2000.mjd_ut1()) * DAY_SEC;
        assert!(
            (delta_t_j2000 - 63.83).abs() < 0.05,
            "J2000 Delta-T expected ~63.83 s, got {delta_t_j2000:.4} s"
        );
    }

    #[test]
    fn test_delta_t_table_parsing_and_ut1_tt() {
        // Test 4-column USNO/ET-UT.dat format.
        let et_ut_cal = "\
# Sample ET-UT.dat calendar format
2000  1  1  63.8285
2010  1  1  66.0699
2020  1  1  69.3612
";
        let tbl = DeltaTTable::parse_et_ut(et_ut_cal).unwrap();
        assert_eq!(tbl.len(), 3);
        let mjd_2010 = calendar_to_mjd(2010, 1, 1.0).unwrap();
        assert!((tbl.delta_t_sec(mjd_2010) - 66.0699).abs() < 1e-12);

        // Midpoint interpolation between 2010 and 2020.
        let mjd_2020 = calendar_to_mjd(2020, 1, 1.0).unwrap();
        let mjd_mid = 0.5 * (mjd_2010 + mjd_2020);
        let expected_mid = 0.5 * (66.0699 + 69.3612);
        assert!((tbl.delta_t_sec(mjd_mid) - expected_mid).abs() < 1e-12);

        // UT1 <-> TT round-trip through custom table.
        let ep = Epoch::from_ut1_with_table(mjd_mid, &tbl);
        let back = ep.mjd_ut1_with_table(&tbl);
        assert!((back - mjd_mid).abs() < 1e-14);

        // Test 2-column decimal-year format.
        let et_ut_yr = "! decimal year format\n2000.0 63.83\n2025.0 69.16\n";
        let tbl_yr = DeltaTTable::parse_et_ut(et_ut_yr).unwrap();
        assert_eq!(tbl_yr.len(), 2);
        assert!((tbl_yr.delta_t_sec(MJD_J2000) - 63.83).abs() < 1e-12);
    }

    #[test]
    fn test_iso8601_roundtrip_and_variants() {
        let samples = [
            "2000-01-01T12:00:00.000000Z",
            "2024-02-29T23:59:59.999999Z",
            "2026-12-16T18:07:13.123456Z",
            "1972-07-01T00:00:00.500000Z",
        ];
        for &s in &samples {
            let ep = Epoch::from_iso8601(s).unwrap();
            let formatted = ep.to_iso8601();
            assert_eq!(formatted, s);
            let ep2 = Epoch::from_iso8601(&formatted).unwrap();
            assert!((ep.sub_days(ep2)).abs() < 1e-12);
        }

        // Timezone offset equivalence.
        let utc = Epoch::from_iso8601("2024-06-15T12:30:00Z").unwrap();
        let plus2 = Epoch::from_iso8601("2024-06-15T14:30:00+02:00").unwrap();
        let minus5 = Epoch::from_iso8601("2024-06-15T07:30:00-05:00").unwrap();
        let space = Epoch::from_iso8601("2024-06-15 12:30:00").unwrap();
        assert!(utc.sub_days(plus2).abs() < 1e-13);
        assert!(utc.sub_days(minus5).abs() < 1e-13);
        assert!(utc.sub_days(space).abs() < 1e-13);

        // Midnight rollover rounding test (23:59:59.9999999 -> next day 00:00:00.000000Z).
        let ep_roll = Epoch::from_iso8601("2024-12-31T23:59:59.9999999Z").unwrap();
        assert_eq!(ep_roll.to_iso8601(), "2025-01-01T00:00:00.000000Z");

        // Invalid timestamps return Err.
        assert!(Epoch::from_iso8601("2023-02-29T00:00:00Z").is_err());
        assert!(Epoch::from_iso8601("2024-13-01T00:00:00Z").is_err());
        assert!(Epoch::from_iso8601("not-a-timestamp").is_err());
    }
}
