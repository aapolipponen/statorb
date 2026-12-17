//! IERS Earth Orientation Parameters (`finals2000A.all` / `finals2000A.data`).
//!
//! Parses the official IERS Bulletin A fixed-column format for polar motion `(x_p, y_p)`
//! and `DUT1 = UT1 - UTC`, and provides leap-second-aware linear interpolation with
//! endpoint clamping outside the table span.

use serde::{Deserialize, Serialize};
use statorb_core::{Result, StatOrbError};
use std::path::Path;

/// Single Earth Orientation Parameter (EOP) sample at a UTC Modified Julian Date.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct EopRecord {
    /// Epoch in Modified Julian Date (UTC).
    pub mjd_utc: f64,
    /// Polar motion x-coordinate (`x_p`) in arcseconds (toward Greenwich meridian).
    pub xp_arcsec: f64,
    /// Polar motion y-coordinate (`y_p`) in arcseconds (toward 90° W meridian).
    pub yp_arcsec: f64,
    /// `UT1 - UTC` in seconds.
    pub dut1_sec: f64,
}

/// Time-ordered IERS Earth Orientation Parameter table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EopTable {
    records: Vec<EopRecord>,
}

/// Extract a trimmed ASCII/UTF-8 byte slice from a fixed-column line.
#[inline]
fn fixed_field(bytes: &[u8], start: usize, end: usize) -> &str {
    let end = end.min(bytes.len());
    if start >= end {
        return "";
    }
    std::str::from_utf8(&bytes[start..end])
        .map(str::trim)
        .unwrap_or("")
}

/// Return true if an IERS Bulletin A data-origin flag byte is acceptable (`'I'`, `'P'`, or blank).
#[inline]
fn is_valid_iers_flag(byte: u8) -> bool {
    matches!(byte, b'I' | b'P' | b' ')
}

impl EopTable {
    /// Build an `EopTable` from an unsorted list of records.
    ///
    /// Records are sorted by `mjd_utc`, and duplicate MJD entries keep the latest record.
    /// Returns an error if `records` is empty or contains non-finite values.
    pub fn from_records(mut records: Vec<EopRecord>) -> Result<Self> {
        if records.is_empty() {
            return Err(StatOrbError::Parse(
                "EOP table requires at least one record".into(),
            ));
        }
        for rec in &records {
            if !(rec.mjd_utc.is_finite()
                && rec.xp_arcsec.is_finite()
                && rec.yp_arcsec.is_finite()
                && rec.dut1_sec.is_finite())
            {
                return Err(StatOrbError::InvalidArgument(
                    "EOP record contains non-finite values".into(),
                ));
            }
        }
        records.sort_by(|a, b| a.mjd_utc.total_cmp(&b.mjd_utc));

        // Deduplicate identical MJDs, keeping the last occurrence (stable sort order).
        let mut deduped: Vec<EopRecord> = Vec::with_capacity(records.len());
        for rec in records {
            if let Some(last) = deduped.last_mut() {
                if last.mjd_utc == rec.mjd_utc {
                    *last = rec;
                    continue;
                }
            }
            deduped.push(rec);
        }

        Ok(Self { records: deduped })
    }

    /// Parse an IERS Bulletin A `finals2000A.all` or `finals2000A.data` string.
    ///
    /// Uses the official IERS fixed-column specification (1-based columns):
    /// - cols 8–15 (`7..15`): MJD (UTC)
    /// - col 17 (`16`): Polar motion flag (`'I'` or `'P'`)
    /// - cols 19–27 (`18..27`): Bulletin A `PM-x` (arcsec)
    /// - cols 38–46 (`37..46`): Bulletin A `PM-y` (arcsec)
    /// - col 58 (`57`): UT1-UTC flag (`'I'` or `'P'`)
    /// - cols 59–68 (`58..68`): Bulletin A `UT1 - UTC` (sec)
    ///
    /// Rows with blank/absent `UT1 - UTC` or polar motion predictions are skipped.
    /// Both `'I'` (IERS/Bulletin A rapid/final) and `'P'` (prediction) flags are accepted.
    pub fn from_finals2000a_str(content: &str) -> Result<Self> {
        let mut records = Vec::new();
        for raw_line in content.lines() {
            let line = raw_line.trim_end_matches(['\r', '\n']);
            let bytes = line.as_bytes();
            // Need at least up to the start of the UT1-UTC field (col 59 = index 58).
            if bytes.len() <= 58 {
                continue;
            }
            if !is_valid_iers_flag(bytes[16]) || !is_valid_iers_flag(bytes[57]) {
                continue;
            }

            let mjd_s = fixed_field(bytes, 7, 15);
            let xp_s = fixed_field(bytes, 18, 27);
            let yp_s = fixed_field(bytes, 37, 46);
            let dut1_s = fixed_field(bytes, 58, 68);

            if mjd_s.is_empty() || xp_s.is_empty() || yp_s.is_empty() || dut1_s.is_empty() {
                continue;
            }

            let (Ok(mjd_utc), Ok(xp_arcsec), Ok(yp_arcsec), Ok(dut1_sec)) = (
                mjd_s.parse::<f64>(),
                xp_s.parse::<f64>(),
                yp_s.parse::<f64>(),
                dut1_s.parse::<f64>(),
            ) else {
                continue;
            };

            if mjd_utc.is_finite()
                && xp_arcsec.is_finite()
                && yp_arcsec.is_finite()
                && dut1_sec.is_finite()
            {
                records.push(EopRecord {
                    mjd_utc,
                    xp_arcsec,
                    yp_arcsec,
                    dut1_sec,
                });
            }
        }

        if records.is_empty() {
            return Err(StatOrbError::Parse(
                "no valid IERS finals2000A EOP records found".into(),
            ));
        }

        Self::from_records(records)
    }

    /// Read and parse an IERS `finals2000A.all` / `finals2000A.data` file.
    pub fn from_finals2000a_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_finals2000a_str(&String::from_utf8_lossy(&bytes))
    }

    /// Underlying sorted EOP records.
    pub fn records(&self) -> &[EopRecord] {
        &self.records
    }

    /// Number of records in the table.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// True if the table holds no records.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Inclusive `(min_mjd_utc, max_mjd_utc)` coverage span of the table.
    pub fn mjd_range(&self) -> Option<(f64, f64)> {
        let first = self.records.first()?;
        let last = self.records.last()?;
        Some((first.mjd_utc, last.mjd_utc))
    }

    /// Evaluate EOP parameters at `mjd_utc` using binary search and linear interpolation.
    ///
    /// - Outside the table range, clamps cleanly to the nearest endpoint record.
    /// - Across a `UT1 - UTC` leap-second step discontinuity (`|dut1[i+1] - dut1[i]| > 0.5 s`),
    ///   unwraps the integer-second step so that epochs strictly before the leap second
    ///   (`mjd_utc < mjd[i+1]`) interpolate continuously along the pre-leap-second drift,
    ///   while `mjd_utc >= mjd[i+1]` takes the post-leap-second branch without smearing.
    pub fn evaluate(&self, mjd_utc: f64) -> EopRecord {
        let Some(first) = self.records.first() else {
            return EopRecord {
                mjd_utc,
                xp_arcsec: 0.0,
                yp_arcsec: 0.0,
                dut1_sec: 0.0,
            };
        };
        let Some(last) = self.records.last() else {
            return EopRecord {
                mjd_utc,
                xp_arcsec: 0.0,
                yp_arcsec: 0.0,
                dut1_sec: 0.0,
            };
        };

        if !mjd_utc.is_finite() || mjd_utc <= first.mjd_utc {
            return EopRecord {
                mjd_utc,
                xp_arcsec: first.xp_arcsec,
                yp_arcsec: first.yp_arcsec,
                dut1_sec: first.dut1_sec,
            };
        }
        if mjd_utc >= last.mjd_utc {
            return EopRecord {
                mjd_utc,
                xp_arcsec: last.xp_arcsec,
                yp_arcsec: last.yp_arcsec,
                dut1_sec: last.dut1_sec,
            };
        }

        // `idx` is the first record with `mjd_utc > query`, so `records[idx - 1].mjd_utc <= query < records[idx].mjd_utc`.
        let idx = self.records.partition_point(|r| r.mjd_utc <= mjd_utc);
        if idx == 0 {
            return EopRecord {
                mjd_utc,
                xp_arcsec: first.xp_arcsec,
                yp_arcsec: first.yp_arcsec,
                dut1_sec: first.dut1_sec,
            };
        }
        let Some(r0) = self.records.get(idx - 1) else {
            return EopRecord {
                mjd_utc,
                xp_arcsec: first.xp_arcsec,
                yp_arcsec: first.yp_arcsec,
                dut1_sec: first.dut1_sec,
            };
        };
        let Some(r1) = self.records.get(idx) else {
            return EopRecord {
                mjd_utc,
                xp_arcsec: last.xp_arcsec,
                yp_arcsec: last.yp_arcsec,
                dut1_sec: last.dut1_sec,
            };
        };

        let dt = r1.mjd_utc - r0.mjd_utc;
        if dt <= 0.0 {
            return EopRecord {
                mjd_utc,
                xp_arcsec: r0.xp_arcsec,
                yp_arcsec: r0.yp_arcsec,
                dut1_sec: r0.dut1_sec,
            };
        }

        let frac = (mjd_utc - r0.mjd_utc) / dt;
        let xp_arcsec = r0.xp_arcsec + frac * (r1.xp_arcsec - r0.xp_arcsec);
        let yp_arcsec = r0.yp_arcsec + frac * (r1.yp_arcsec - r0.yp_arcsec);

        // Unwrap any UT1-UTC leap-second discontinuity (typically +1.0 s at 00:00 UTC on leap day).
        let raw_ddut1 = r1.dut1_sec - r0.dut1_sec;
        let dut1_end = if raw_ddut1.abs() > 0.5 {
            r1.dut1_sec - raw_ddut1.round()
        } else {
            r1.dut1_sec
        };
        let dut1_sec = r0.dut1_sec + frac * (dut1_end - r0.dut1_sec);

        EopRecord {
            mjd_utc,
            xp_arcsec,
            yp_arcsec,
            dut1_sec,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Authentic IERS `finals2000A` fixed-column lines spanning the 2016-12-31 / 2017-01-01
    /// leap second (MJD 57753 -> 57754), plus a predicted ('P') row and a trailing row with
    /// blank UT1-UTC that must be skipped.
    const SAMPLE_FINALS2000A: &str = "\
161230 57752.00 I  0.057491 0.000041  0.267780 0.000043  I-0.4086123 0.0000058  0.6730 0.0110
161231 57753.00 I  0.056649 0.000044  0.268393 0.000045  I-0.4092857 0.0000060  0.6240 0.0110
17 1 1 57754.00 I  0.055825 0.000050  0.268961 0.000042  I 0.5900902 0.0000059  0.5810 0.0110
17 1 2 57755.00 P  0.054900 0.000120  0.269500 0.000120  P 0.5895100 0.0000500  0.5800 0.0200
17 1 3 57756.00 P  0.054100 0.000200  0.270100 0.000200                                      
";

    #[test]
    fn parses_finals2000a_and_skips_blank_ut1_rows() {
        let table = EopTable::from_finals2000a_str(SAMPLE_FINALS2000A).unwrap();
        assert_eq!(table.len(), 4);
        assert_eq!(table.mjd_range(), Some((57_752.0, 57_755.0)));

        let r_i = table.evaluate(57_753.0);
        assert!((r_i.xp_arcsec - 0.056_649).abs() < 1e-12);
        assert!((r_i.yp_arcsec - 0.268_393).abs() < 1e-12);
        assert!((r_i.dut1_sec - (-0.409_285_7)).abs() < 1e-12);

        // Prediction ('P') row must also be parsed.
        let r_p = table.evaluate(57_755.0);
        assert!((r_p.xp_arcsec - 0.054_900).abs() < 1e-12);
        assert!((r_p.yp_arcsec - 0.269_500).abs() < 1e-12);
        assert!((r_p.dut1_sec - 0.589_510_0).abs() < 1e-12);
    }

    #[test]
    fn leap_second_step_does_not_smear() {
        let table = EopTable::from_finals2000a_str(SAMPLE_FINALS2000A).unwrap();

        // At MJD 57753.0: UT1-UTC = -0.4092857
        // At MJD 57754.0: UT1-UTC = +0.5900902 (pre-leap continuous endpoint = -0.4099098)
        let pre_end = 0.590_090_2 - 1.0;

        // Midday on leap-second day (MJD 57753.5): must stay near -0.4096 s, NOT smeared to +0.09 s!
        let mid = table.evaluate(57_753.5);
        let expected_mid_dut1 = 0.5 * (-0.409_285_7 + pre_end);
        assert!(
            (mid.dut1_sec - expected_mid_dut1).abs() < 1e-12,
            "mid-day dut1 {} vs expected {}",
            mid.dut1_sec,
            expected_mid_dut1
        );
        // Polar motion is continuous across the leap second.
        assert!((mid.xp_arcsec - 0.5 * (0.056_649 + 0.055_825)).abs() < 1e-12);
        assert!((mid.yp_arcsec - 0.5 * (0.268_393 + 0.268_961)).abs() < 1e-12);

        // Just before midnight UTC (MJD 57753.9999): still on the pre-leap branch (~ -0.4099 s).
        let just_before = table.evaluate(57_753.999_9);
        assert!(just_before.dut1_sec < -0.409);
        assert!((just_before.dut1_sec - pre_end).abs() < 1e-6);

        // Exactly at 00:00 UTC on 2017-01-01 (MJD 57754.0): jumps cleanly by +1.0 s.
        let at_step = table.evaluate(57_754.0);
        assert!((at_step.dut1_sec - 0.590_090_2).abs() < 1e-12);

        // After leap second (MJD 57754.5): normal linear interpolation on post-leap branch.
        let after = table.evaluate(57_754.5);
        let expected_after = 0.5 * (0.590_090_2 + 0.589_510_0);
        assert!((after.dut1_sec - expected_after).abs() < 1e-12);
    }

    #[test]
    fn negative_leap_second_unwraps_cleanly() {
        let table = EopTable::from_records(vec![
            EopRecord {
                mjd_utc: 62_000.0,
                xp_arcsec: 0.10,
                yp_arcsec: 0.20,
                dut1_sec: 0.600,
            },
            EopRecord {
                mjd_utc: 62_001.0,
                xp_arcsec: 0.12,
                yp_arcsec: 0.22,
                dut1_sec: -0.399, // -1.0 s step + 0.001 s drift
            },
        ])
        .unwrap();

        let mid = table.evaluate(62_000.5);
        assert!((mid.dut1_sec - 0.600_5).abs() < 1e-12);
        let after = table.evaluate(62_001.0);
        assert!((after.dut1_sec - (-0.399)).abs() < 1e-12);
    }

    #[test]
    fn clamps_cleanly_outside_table_range() {
        let table = EopTable::from_finals2000a_str(SAMPLE_FINALS2000A).unwrap();

        let before = table.evaluate(50_000.0);
        assert_eq!(before.mjd_utc, 50_000.0);
        assert!((before.xp_arcsec - 0.057_491).abs() < 1e-12);
        assert!((before.dut1_sec - (-0.408_612_3)).abs() < 1e-12);

        let after = table.evaluate(70_000.0);
        assert_eq!(after.mjd_utc, 70_000.0);
        assert!((after.xp_arcsec - 0.054_900).abs() < 1e-12);
        assert!((after.dut1_sec - 0.589_510_0).abs() < 1e-12);
    }

    #[test]
    fn rejects_empty_or_invalid_input() {
        assert!(matches!(
            EopTable::from_finals2000a_str("not an eop file\n"),
            Err(StatOrbError::Parse(_))
        ));
        assert!(EopTable::from_records(Vec::new()).is_err());
    }

    #[test]
    fn loads_from_file() {
        let path = std::env::temp_dir().join("statorb_test_finals2000a.data");
        std::fs::write(&path, SAMPLE_FINALS2000A).unwrap();
        let table = EopTable::from_finals2000a_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(table.len(), 4);
    }
}
