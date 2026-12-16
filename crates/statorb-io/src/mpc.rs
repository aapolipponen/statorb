//! Minor Planet Center (MPC) 80-column optical, spacecraft (`S`/`s`), and roving (`V`/`v`)
//! astrometry parser, writer, and packed/unpacked designation codecs.

use std::fs;
use std::path::Path;

use statorb_core::{
    wrap_two_pi, Epoch, Result, StatOrbError, TimeScale, Vec3, ARCSEC_TO_RAD, AU_KM, DEG_TO_RAD,
    RAD_TO_DEG,
};

use crate::util::{geodetic_to_geocentric_icrf_au, group_observations};
use crate::{Observation, ObservationSet};

/// Base-62 digit value (`0..9` => 0..9, `A..Z` => 10..35, `a..z` => 36..61).
pub(crate) fn base62_value(c: char) -> Option<u32> {
    match c {
        '0'..='9' => Some((c as u32) - ('0' as u32)),
        'A'..='Z' => Some(10 + (c as u32) - ('A' as u32)),
        'a'..='z' => Some(36 + (c as u32) - ('a' as u32)),
        _ => None,
    }
}

/// Encode a value in `0..62` as a base-62 character.
pub(crate) fn base62_char(v: u32) -> Option<char> {
    match v {
        0..=9 => Some((b'0' + v as u8) as char),
        10..=35 => Some((b'A' + (v - 10) as u8) as char),
        36..=61 => Some((b'a' + (v - 36) as u8) as char),
        _ => None,
    }
}

/// Decode an MPC century character (`I`=18, `J`=19, `K`=20, `L`=21, etc.).
fn decode_century(c: char) -> Option<i32> {
    match c {
        'A'..='L' => Some(10 + ((c as i32) - ('A' as i32))),
        _ => None,
    }
}

/// Encode a century (`10..=21`, e.g. `18`->`I`, `19`->`J`, `20`->`K`, `21`->`L`).
fn encode_century(century: i32) -> Option<char> {
    if (10..=21).contains(&century) {
        Some((b'A' + (century - 10) as u8) as char)
    } else {
        None
    }
}

/// Unpack a 5-char packed permanent number or 7-char packed provisional/survey MPC designation
/// into human-readable canonical form (e.g., `"00001"` -> `"1"`, `"A0001"` -> `"100001"`,
/// `"~0000"` -> `"620000"`, `"K08K42V"` -> `"2008 KV42"`, `"K24A00A"` -> `"2024 AA"`).
///
/// If the input is already unpacked or a non-standard temporary designation, returns the trimmed string.
pub fn unpack_mpc_designation(packed: &str) -> String {
    let s = packed.trim();
    if s.is_empty() {
        return String::new();
    }

    let chars: Vec<char> = s.chars().collect();

    // 5-char permanent designations (numbered minor planet or periodic comet).
    if chars.len() == 5 {
        // Periodic comet: e.g. "0001P" -> "1P", "0002D" -> "2D"
        if matches!(chars[4], 'P' | 'D' | 'C' | 'X' | 'A' | 'I')
            && chars[..4].iter().all(|c| c.is_ascii_digit())
        {
            if let Ok(num) = s[..4].parse::<u32>() {
                return format!("{num}{}", chars[4]);
            }
        }

        // Extended base-62 permanent number >= 620,000: "~0000" .. "~zzzz"
        if chars[0] == '~' {
            if let (Some(d1), Some(d2), Some(d3), Some(d4)) = (
                base62_value(chars[1]),
                base62_value(chars[2]),
                base62_value(chars[3]),
                base62_value(chars[4]),
            ) {
                let n = 620_000u64
                    + (d1 as u64) * 62 * 62 * 62
                    + (d2 as u64) * 62 * 62
                    + (d3 as u64) * 62
                    + (d4 as u64);
                return n.to_string();
            }
        }

        // Standard 5-char permanent number: "00001".."99999", "A0000".."z9999" (1..619999)
        if let Some(lead) = base62_value(chars[0]) {
            if chars[1..].iter().all(|c| c.is_ascii_digit()) {
                if let Ok(tail) = s[1..].parse::<u32>() {
                    let n = lead * 10_000 + tail;
                    if n > 0 {
                        return n.to_string();
                    }
                }
            }
        }
    }

    // 7-char packed provisional or survey designations.
    if chars.len() == 7 {
        // Survey designations: PLS2040 -> "2040 P-L", T1S3138 -> "3138 T-1", etc.
        let prefix: String = chars[..3].iter().collect();
        if chars[3..].iter().all(|c| c.is_ascii_digit()) {
            if let Some(survey) = match prefix.as_str() {
                "PLS" => Some("P-L"),
                "T1S" => Some("T-1"),
                "T2S" => Some("T-2"),
                "T3S" => Some("T-3"),
                _ => None,
            } {
                let num_str = s[3..].trim_start_matches('0');
                let num = if num_str.is_empty() { "0" } else { num_str };
                return format!("{num} {survey}");
            }
        }

        // Extended provisional designation (cycle >= 620): "_<yr62><hm><4 base62>"
        if chars[0] == '_' {
            if let (Some(yr_off), Some(d1), Some(d2), Some(d3), Some(d4)) = (
                base62_value(chars[1]),
                base62_value(chars[3]),
                base62_value(chars[4]),
                base62_value(chars[5]),
                base62_value(chars[6]),
            ) {
                let hm = chars[2];
                if hm.is_ascii_uppercase() {
                    let year = 2000 + yr_off;
                    let code = (d1 as u64) * 62 * 62 * 62
                        + (d2 as u64) * 62 * 62
                        + (d3 as u64) * 62
                        + (d4 as u64);
                    let second_idx = (code % 25) as u8;
                    let cycle = (code / 25) + 620;
                    // 25 valid letters A..Z excluding I
                    let second_letter = if second_idx < 8 {
                        (b'A' + second_idx) as char
                    } else {
                        (b'A' + second_idx + 1) as char
                    };
                    return format!("{year} {hm}{second_letter}{cycle}");
                }
            }
        }

        // Standard minor planet provisional: <century><yy><half-month><cycle_hi><cycle_lo><second>
        if let Some(century) = decode_century(chars[0]) {
            if chars[3].is_ascii_uppercase() && chars[6].is_ascii_uppercase() {
                if let (Some(y1), Some(y2), Some(hi), Some(lo)) = (
                    chars[1].to_digit(10),
                    chars[2].to_digit(10),
                    base62_value(chars[4]),
                    chars[5].to_digit(10),
                ) {
                    let yy = (y1 * 10 + y2) as i32;
                    let year = century * 100 + yy;
                    let hm = chars[3];
                    let second = chars[6];
                    let cycle = hi * 10 + lo;
                    return if cycle == 0 {
                        format!("{year} {hm}{second}")
                    } else {
                        format!("{year} {hm}{second}{cycle}")
                    };
                }
            }
        }
    }

    s.to_string()
}

/// Pack a human-readable MPC designation into standard MPC packed form:
/// - Numbered minor planet (`"1"` -> `"00001"`, `"100001"` -> `"A0001"`, `"620000"` -> `"~0000"`)
/// - Periodic comet (`"1P"` -> `"0001P"`)
/// - Provisional designation (`"2008 KV42"` -> `"K08K42V"`, `"2024 AA"` -> `"K24A00A"`)
/// - Survey designation (`"2040 P-L"` -> `"PLS2040"`)
pub fn pack_mpc_designation(unpacked: &str) -> Result<String> {
    let s = unpacked.trim();
    if s.is_empty() {
        return Err(StatOrbError::Parse("empty MPC designation".into()));
    }

    // Purely numeric permanent minor planet number.
    if s.chars().all(|c| c.is_ascii_digit()) {
        let num: u64 = s
            .parse()
            .map_err(|_| StatOrbError::Parse(format!("invalid minor planet number: '{s}'")))?;
        if num == 0 {
            return Err(StatOrbError::Parse(
                "minor planet number must be >= 1".into(),
            ));
        }
        if num < 100_000 {
            return Ok(format!("{num:05}"));
        }
        if num < 620_000 {
            let lead = (num / 10_000) as u32;
            let tail = num % 10_000;
            let lead_ch = base62_char(lead)
                .ok_or_else(|| StatOrbError::Parse(format!("cannot pack number: {num}")))?;
            return Ok(format!("{lead_ch}{tail:04}"));
        }
        let rem = num - 620_000;
        let max_ext = 62u64 * 62 * 62 * 62;
        if rem < max_ext {
            let d4 = (rem % 62) as u32;
            let r = rem / 62;
            let d3 = (r % 62) as u32;
            let r = r / 62;
            let d2 = (r % 62) as u32;
            let d1 = (r / 62) as u32;
            let c1 = base62_char(d1)
                .ok_or_else(|| StatOrbError::Parse(format!("cannot pack number: {num}")))?;
            let c2 = base62_char(d2)
                .ok_or_else(|| StatOrbError::Parse(format!("cannot pack number: {num}")))?;
            let c3 = base62_char(d3)
                .ok_or_else(|| StatOrbError::Parse(format!("cannot pack number: {num}")))?;
            let c4 = base62_char(d4)
                .ok_or_else(|| StatOrbError::Parse(format!("cannot pack number: {num}")))?;
            return Ok(format!("~{c1}{c2}{c3}{c4}"));
        }
        return Err(StatOrbError::Parse(format!(
            "minor planet number out of MPC packed range: {num}"
        )));
    }

    // Periodic comet like "1P", "323P", "2D"
    if s.len() >= 2 && s.len() <= 5 {
        if let Some(last) = s.chars().last() {
            if matches!(last, 'P' | 'D' | 'C' | 'X' | 'A' | 'I') {
                if let Some(num_part) = s.strip_suffix(last) {
                    if !num_part.is_empty() && num_part.chars().all(|c| c.is_ascii_digit()) {
                        let num: u32 = num_part.parse().map_err(|_| {
                            StatOrbError::Parse(format!("invalid comet number: '{s}'"))
                        })?;
                        if num <= 9999 {
                            return Ok(format!("{num:04}{last}"));
                        }
                    }
                }
            }
        }
    }

    // Two-part designations separated by whitespace: provisional or survey.
    let parts: Vec<&str> = s.split_whitespace().collect();
    if parts.len() == 2 {
        // Survey: "2040 P-L", "3138 T-1", "1010 T-2", "4101 T-3"
        if let Some(prefix) = match parts[1] {
            "P-L" => Some("PLS"),
            "T-1" => Some("T1S"),
            "T-2" => Some("T2S"),
            "T-3" => Some("T3S"),
            _ => None,
        } {
            let num: u32 = parts[0]
                .parse()
                .map_err(|_| StatOrbError::Parse(format!("invalid survey number in '{s}'")))?;
            if num <= 9999 {
                return Ok(format!("{prefix}{num:04}"));
            }
        }

        // Standard provisional: "YYYY AB[cycle]" (e.g., "2008 KV42", "2024 AA")
        if parts[0].len() == 4 && parts[0].chars().all(|c| c.is_ascii_digit()) {
            let year: i32 = parts[0]
                .parse()
                .map_err(|_| StatOrbError::Parse(format!("invalid year in '{s}'")))?;
            let tail_chars: Vec<char> = parts[1].chars().collect();
            if tail_chars.len() >= 2
                && tail_chars[0].is_ascii_uppercase()
                && tail_chars[1].is_ascii_uppercase()
            {
                let hm = tail_chars[0];
                let second = tail_chars[1];
                let cycle_str: String = tail_chars[2..].iter().collect();
                let cycle: u64 = if cycle_str.is_empty() {
                    0
                } else {
                    cycle_str
                        .parse()
                        .map_err(|_| StatOrbError::Parse(format!("invalid cycle in '{s}'")))?
                };

                if cycle < 620 {
                    let century_ch = encode_century(year / 100).ok_or_else(|| {
                        StatOrbError::Parse(format!("year out of MPC packed range: {year}"))
                    })?;
                    let yy = year % 100;
                    let hi = (cycle / 10) as u32;
                    let lo = (cycle % 10) as u32;
                    let hi_ch = base62_char(hi).ok_or_else(|| {
                        StatOrbError::Parse(format!("cycle out of MPC packed range: '{s}'"))
                    })?;
                    return Ok(format!("{century_ch}{yy:02}{hm}{hi_ch}{lo}{second}"));
                } else if (2000..2062).contains(&year) && second != 'I' {
                    let yr_ch = base62_char((year - 2000) as u32).ok_or_else(|| {
                        StatOrbError::Parse(format!(
                            "year out of extended MPC packed range: {year}"
                        ))
                    })?;
                    let second_idx = if second < 'I' {
                        (second as u64) - ('A' as u64)
                    } else {
                        (second as u64) - ('A' as u64) - 1
                    };
                    let code = (cycle - 620) * 25 + second_idx;
                    let d4 = (code % 62) as u32;
                    let r = code / 62;
                    let d3 = (r % 62) as u32;
                    let r = r / 62;
                    let d2 = (r % 62) as u32;
                    let d1 = (r / 62) as u32;
                    if d1 < 62 {
                        let c1 = base62_char(d1).ok_or_else(|| {
                            StatOrbError::Parse(format!("cannot pack extended designation: '{s}'"))
                        })?;
                        let c2 = base62_char(d2).ok_or_else(|| {
                            StatOrbError::Parse(format!("cannot pack extended designation: '{s}'"))
                        })?;
                        let c3 = base62_char(d3).ok_or_else(|| {
                            StatOrbError::Parse(format!("cannot pack extended designation: '{s}'"))
                        })?;
                        let c4 = base62_char(d4).ok_or_else(|| {
                            StatOrbError::Parse(format!("cannot pack extended designation: '{s}'"))
                        })?;
                        return Ok(format!("_{yr_ch}{hm}{c1}{c2}{c3}{c4}"));
                    }
                }
            }
        }
    }

    // Already packed 5-char or 7-char designation? Check round-trip recognition.
    if (s.len() == 5 || s.len() == 7) && unpack_mpc_designation(s) != s {
        return Ok(s.to_string());
    }

    Err(StatOrbError::Parse(format!(
        "cannot pack MPC designation: '{s}'"
    )))
}

/// Unpack a 5-char MPC packed date (e.g. `"K2555"` -> 2025-05-05.0 TT) into an `Epoch`.
pub fn unpack_mpc_date(packed: &str) -> Result<Epoch> {
    let s = packed.trim();
    let chars: Vec<char> = s.chars().collect();
    if chars.len() != 5 {
        return Err(StatOrbError::Parse(format!(
            "MPC packed date must be 5 characters: '{packed}'"
        )));
    }
    let century = decode_century(chars[0])
        .ok_or_else(|| StatOrbError::Parse(format!("invalid century in MPC date: '{packed}'")))?;
    let y1 = chars[1]
        .to_digit(10)
        .ok_or_else(|| StatOrbError::Parse(format!("invalid year in MPC date: '{packed}'")))?;
    let y2 = chars[2]
        .to_digit(10)
        .ok_or_else(|| StatOrbError::Parse(format!("invalid year in MPC date: '{packed}'")))?;
    let yy = (y1 * 10 + y2) as i32;
    let year = century * 100 + yy;

    let month = base62_value(chars[3])
        .ok_or_else(|| StatOrbError::Parse(format!("invalid month in MPC date: '{packed}'")))?;
    if !(1..=12).contains(&month) {
        return Err(StatOrbError::Parse(format!(
            "month out of range in MPC date: '{packed}'"
        )));
    }
    let day = base62_value(chars[4])
        .ok_or_else(|| StatOrbError::Parse(format!("invalid day in MPC date: '{packed}'")))?;
    if !(1..=31).contains(&day) {
        return Err(StatOrbError::Parse(format!(
            "day out of range in MPC date: '{packed}'"
        )));
    }
    Epoch::from_calendar(year, month, day as f64, TimeScale::Tt)
}

/// Pack an `Epoch` (TT calendar date, nearest whole day) into a 5-char MPC packed date.
pub fn pack_mpc_date(epoch: Epoch) -> Result<String> {
    let (year, month, day_f) = epoch.to_calendar(TimeScale::Tt);
    let day = day_f.floor() as u32;
    let century_ch = encode_century(year / 100)
        .ok_or_else(|| StatOrbError::Parse(format!("year out of MPC packed date range: {year}")))?;
    let month_ch =
        base62_char(month).ok_or_else(|| StatOrbError::Parse(format!("invalid month: {month}")))?;
    let day_ch =
        base62_char(day).ok_or_else(|| StatOrbError::Parse(format!("invalid day: {day}")))?;
    Ok(format!("{century_ch}{:02}{month_ch}{day_ch}", year % 100))
}

/// Check whether a line is a known MPC submission header keyword (e.g. `COD `, `OBS `, `NET `).
fn is_mpc_header_line(line: &str) -> bool {
    if line.len() < 4 {
        return false;
    }
    if line.as_bytes()[3] != b' ' {
        return false;
    }
    matches!(
        &line[..3],
        "COD"
            | "CON"
            | "OBS"
            | "MEA"
            | "TEL"
            | "NET"
            | "ACK"
            | "AC2"
            | "COM"
            | "BND"
            | "NUM"
            | "CAT"
    )
}

/// Parse a signed floating-point coordinate that may have spaces between sign and digits
/// (e.g. `"+ 12345.678"` or `"-  0.00123"`).
fn parse_mpc_signed_f64(field: &str) -> Result<f64> {
    let compact: String = field.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact
        .parse::<f64>()
        .map_err(|_| StatOrbError::Parse(format!("invalid MPC signed coordinate: '{field}'")))
}

/// Extract canonical designation from cols 0..12 of an MPC 80-col line.
fn extract_designation(line: &str) -> String {
    let perm = line.get(0..5).unwrap_or("").trim();
    let prov = line.get(5..12).unwrap_or("").trim();
    if !perm.is_empty() {
        unpack_mpc_designation(perm)
    } else {
        unpack_mpc_designation(prov)
    }
}

/// Parse an MPC 80-column date slice (cols 15..32: `YYYY MM DD.dddddd`) in UTC.
fn parse_mpc_obs_date(field: &str) -> Result<Epoch> {
    let parts: Vec<&str> = field.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(StatOrbError::Parse(format!(
            "invalid MPC date field: '{field}'"
        )));
    }
    let year: i32 = parts[0]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid MPC year: '{}'", parts[0])))?;
    let month: u32 = parts[1]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid MPC month: '{}'", parts[1])))?;
    let day_frac: f64 = parts[2]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid MPC day: '{}'", parts[2])))?;
    Epoch::from_calendar(year, month, day_frac, TimeScale::Utc)
}

/// Parse an MPC 80-column RA slice (cols 32..44: `HH MM SS.sss`) into radians `[0, 2*pi)`.
fn parse_mpc_ra(field: &str) -> Result<f64> {
    let parts: Vec<&str> = field.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(StatOrbError::Parse(format!(
            "invalid MPC RA field: '{field}'"
        )));
    }
    let hh: f64 = parts[0]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid RA hours: '{}'", parts[0])))?;
    let mm: f64 = parts[1]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid RA minutes: '{}'", parts[1])))?;
    let ss: f64 = parts[2]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid RA seconds: '{}'", parts[2])))?;
    let deg = (hh + mm / 60.0 + ss / 3600.0) * 15.0;
    Ok(wrap_two_pi(deg * DEG_TO_RAD))
}

/// Parse an MPC 80-column Dec slice (cols 44..56: `sDD MM SS.ss`) into radians `[-pi/2, pi/2]`.
fn parse_mpc_dec(field: &str) -> Result<f64> {
    let trimmed = field.trim();
    let (sign, rest) = if let Some(r) = trimmed.strip_prefix('-') {
        (-1.0, r)
    } else if let Some(r) = trimmed.strip_prefix('+') {
        (1.0, r)
    } else {
        (1.0, trimmed)
    };
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(StatOrbError::Parse(format!(
            "invalid MPC Dec field: '{field}'"
        )));
    }
    let dd: f64 = parts[0]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid Dec degrees: '{}'", parts[0])))?;
    let mm: f64 = parts[1]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid Dec arcmin: '{}'", parts[1])))?;
    let ss: f64 = parts[2]
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid Dec arcsec: '{}'", parts[2])))?;
    let deg = sign * (dd.abs() + mm / 60.0 + ss / 3600.0);
    Ok(deg * DEG_TO_RAD)
}

/// Parse MPC 80-column optical/spacecraft/roving astrometry from a string.
///
/// Skips blank lines, `#` comments, and standard MPC email submission headers.
/// Handles 2-line spacecraft (`S` + `s`) and roving observer (`V` + `v`) records.
/// Groups parsed observations by canonical designation into chronologically sorted
/// `ObservationSet`s.
pub fn parse_mpc80(content: &str) -> Result<Vec<ObservationSet>> {
    let mut observations: Vec<Observation> = Vec::new();
    let mut pending_spacecraft: Option<usize> = None;
    let mut pending_roving: Option<usize> = None;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line_no = line_idx + 1;
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || is_mpc_header_line(line) {
            continue;
        }
        if line.len() < 80 {
            return Err(StatOrbError::Parse(format!(
                "MPC 80-col line {line_no} is too short ({} < 80 chars)",
                line.len()
            )));
        }
        if !line.is_ascii() {
            return Err(StatOrbError::Parse(format!(
                "MPC 80-col line {line_no} contains non-ASCII characters"
            )));
        }

        let note2 = line.as_bytes()[14] as char;

        // Second line of a spacecraft observation ('s')
        if note2 == 's' {
            let Some(obs_idx) = pending_spacecraft.take() else {
                return Err(StatOrbError::Parse(format!(
                    "MPC line {line_no}: unexpected spacecraft 's' record without preceding 'S' record"
                )));
            };
            let unit_flag = line.as_bytes()[32] as char;
            let x = parse_mpc_signed_f64(&line[34..45])?;
            let y = parse_mpc_signed_f64(&line[46..57])?;
            let z = parse_mpc_signed_f64(&line[58..69])?;
            let (vec_au, is_helio) = match unit_flag {
                '1' => (Vec3::new(x / AU_KM, y / AU_KM, z / AU_KM), false),
                '2' => (Vec3::new(x, y, z), false),
                '3' => (Vec3::new(x / AU_KM, y / AU_KM, z / AU_KM), true),
                '4' => (Vec3::new(x, y, z), true),
                _ => {
                    return Err(StatOrbError::Parse(format!(
                        "MPC line {line_no}: unknown spacecraft coordinate unit flag '{unit_flag}'"
                    )));
                }
            };
            observations[obs_idx].observer_offset_au = Some(vec_au);
            observations[obs_idx].observer_offset_is_heliocentric = is_helio;
            continue;
        }

        // Second line of a roving observer observation ('v')
        if note2 == 'v' {
            let Some(obs_idx) = pending_roving.take() else {
                return Err(StatOrbError::Parse(format!(
                    "MPC line {line_no}: unexpected roving 'v' record without preceding 'V' record"
                )));
            };
            let format_flag = line.as_bytes()[32] as char;
            if format_flag != '1' {
                return Err(StatOrbError::Parse(format!(
                    "MPC line {line_no}: unsupported roving observer format flag '{format_flag}'"
                )));
            }
            let lon_deg = parse_mpc_signed_f64(&line[34..44])?;
            let lat_deg = parse_mpc_signed_f64(&line[45..55])?;
            let alt_m = parse_mpc_signed_f64(&line[56..61])?;
            let epoch = observations[obs_idx].epoch;
            observations[obs_idx].observer_offset_au = Some(geodetic_to_geocentric_icrf_au(
                lon_deg, lat_deg, alt_m, epoch,
            ));
            observations[obs_idx].observer_offset_is_heliocentric = false;
            continue;
        }

        // Skip radar records ('R', 'r') which do not contain optical RA/Dec.
        if matches!(note2, 'R' | 'r') {
            continue;
        }

        // Any pending 2-line record not followed immediately by its 's'/'v' line is cleared.
        pending_spacecraft = None;
        pending_roving = None;

        // Parse standard line 1 optical astrometry.
        // Col 12 = discovery asterisk ('*'/'+'/' '), col 13 = note1, col 14 = note2.
        let _discovery_flag = line.as_bytes()[12] as char;
        let _note1 = line.as_bytes()[13] as char;

        let designation = extract_designation(line);
        if designation.is_empty() {
            return Err(StatOrbError::Parse(format!(
                "MPC line {line_no}: empty object designation"
            )));
        }

        let epoch = parse_mpc_obs_date(&line[15..32])?;
        let ra_rad = parse_mpc_ra(&line[32..44])?;
        let dec_rad = parse_mpc_dec(&line[44..56])?;

        let mag_str = line[65..70].trim();
        let mag = if mag_str.is_empty() {
            None
        } else {
            Some(mag_str.parse::<f64>().map_err(|_| {
                StatOrbError::Parse(format!("MPC line {line_no}: invalid magnitude '{mag_str}'"))
            })?)
        };

        let band_ch = line.as_bytes()[70] as char;
        let mag_band = if band_ch == ' ' {
            None
        } else {
            Some(band_ch.to_string())
        };

        // Catalog code is at 0-indexed column 71 (1-indexed column 72).
        let cat_ch = line.as_bytes()[71] as char;
        let catalog_code = if cat_ch == ' ' {
            None
        } else {
            Some(cat_ch.to_string())
        };

        // Observatory code is at 0-indexed columns 77..80 (1-indexed columns 78..80).
        let obs_code = line[77..80].trim().to_string();
        if obs_code.len() != 3 {
            return Err(StatOrbError::Parse(format!(
                "MPC line {line_no}: invalid observatory code '{obs_code}'"
            )));
        }

        let obs = Observation {
            designation,
            epoch,
            ra_rad,
            dec_rad,
            sigma_ra_rad: 1.0 * ARCSEC_TO_RAD,
            sigma_dec_rad: 1.0 * ARCSEC_TO_RAD,
            corr_ra_dec: 0.0,
            mag,
            mag_band,
            mag_sigma: None,
            obs_code,
            catalog_code,
            observer_offset_au: None,
            observer_offset_is_heliocentric: false,
            active: true,
        };

        let idx = observations.len();
        observations.push(obs);

        if note2 == 'S' {
            pending_spacecraft = Some(idx);
        } else if note2 == 'V' {
            pending_roving = Some(idx);
        }
    }

    Ok(group_observations(observations))
}

/// Read and parse an MPC 80-column observation file from disk.
pub fn parse_mpc80_file(path: impl AsRef<Path>) -> Result<Vec<ObservationSet>> {
    let content = fs::read_to_string(path)?;
    parse_mpc80(&content)
}

/// Format the 12-character designation field (cols 0..12) for an MPC 80-col line.
fn format_mpc_desig_cols(designation: &str) -> String {
    if let Ok(packed) = pack_mpc_designation(designation) {
        if packed.len() == 5 {
            return format!("{packed}       ");
        } else if packed.len() == 7 {
            return format!("     {packed}");
        }
    }
    let trimmed = designation.trim();
    let short: String = trimmed.chars().take(7).collect();
    format!("     {short:<7}")
}

/// Format an `Epoch` into the 17-character MPC UTC date field (`YYYY MM DD.dddddd`).
fn format_mpc_date_field(epoch: Epoch) -> String {
    let mjd_utc = epoch.mjd_utc();
    let mjd_floor = mjd_utc.floor();
    let frac = mjd_utc - mjd_floor;
    let day_micro = (frac * 1_000_000.0).round() as i64;

    let (day_epoch, micro) = if day_micro >= 1_000_000 {
        (Epoch::from_mjd(mjd_floor + 1.0, TimeScale::Utc), 0_i64)
    } else if day_micro < 0 {
        (
            Epoch::from_mjd(mjd_floor - 1.0, TimeScale::Utc),
            day_micro + 1_000_000,
        )
    } else {
        (Epoch::from_mjd(mjd_floor, TimeScale::Utc), day_micro)
    };

    let (year, month, day_f) = day_epoch.to_calendar(TimeScale::Utc);
    let day = day_f.round() as u32;
    format!("{year:04} {month:02} {day:02}.{micro:06}")
}

/// Format RA (radians) as 12-character `HH MM SS.sss`.
fn format_mpc_ra(ra_rad: f64) -> String {
    let ra_deg = wrap_two_pi(ra_rad) * RAD_TO_DEG;
    let ra_hours = ra_deg / 15.0;
    let total_ms = ((ra_hours * 3_600_000.0).round() as i64).rem_euclid(86_400_000);
    let hh = total_ms / 3_600_000;
    let rem = total_ms % 3_600_000;
    let mm = rem / 60_000;
    let rem = rem % 60_000;
    let ss = rem / 1_000;
    let ms = rem % 1_000;
    format!("{hh:02} {mm:02} {ss:02}.{ms:03}")
}

/// Format Dec (radians) as 12-character `sDD MM SS.ss`.
fn format_mpc_dec(dec_rad: f64) -> String {
    let dec_deg = dec_rad * RAD_TO_DEG;
    let sign = if dec_deg < 0.0 { '-' } else { '+' };
    let abs_deg = dec_deg.abs().min(90.0);
    let total_cs = ((abs_deg * 360_000.0).round() as i64).min(90 * 360_000);
    let dd = total_cs / 360_000;
    let rem = total_cs % 360_000;
    let mm = rem / 6_000;
    let rem = rem % 6_000;
    let ss = rem / 100;
    let cs = rem % 100;
    format!("{sign}{dd:02} {mm:02} {ss:02}.{cs:02}")
}

/// Format a signed coordinate in AU into an exact 11-character field (`+0.12345678`).
fn format_mpc_coord_au(val: f64) -> String {
    let sign = if val < 0.0 { '-' } else { '+' };
    let a = val.abs();
    let body = if a < 10.0 {
        format!("{a:010.8}")
    } else if a < 100.0 {
        format!("{a:010.7}")
    } else if a < 1_000.0 {
        format!("{a:010.6}")
    } else {
        format!("{a:010.5}")
    };
    let trimmed: String = body.chars().take(10).collect();
    format!("{sign}{trimmed}")
}

/// Write an `ObservationSet` in standard MPC 80-column format.
///
/// Observations with `observer_offset_au.is_some()` are written as 2-line spacecraft
/// (`S` + `s`) records using AU coordinates.
pub fn write_mpc80(obs_set: &ObservationSet) -> String {
    let mut out = String::new();

    for obs in &obs_set.observations {
        let desig_12 = format_mpc_desig_cols(&obs.designation);
        let date_17 = format_mpc_date_field(obs.epoch);
        let ra_12 = format_mpc_ra(obs.ra_rad);
        let dec_12 = format_mpc_dec(obs.dec_rad);

        let is_spacecraft = obs.observer_offset_au.is_some();
        let note2 = if is_spacecraft { 'S' } else { 'C' };

        let mag_5 = match obs.mag {
            Some(m) => format!("{:5.2}", m.clamp(-9.99, 99.99)),
            None => "     ".to_string(),
        };
        let band_1 = obs
            .mag_band
            .as_deref()
            .and_then(|b| b.chars().next())
            .unwrap_or(' ');
        let cat_1 = obs
            .catalog_code
            .as_deref()
            .and_then(|c| {
                if c.len() == 1 {
                    c.chars().next()
                } else {
                    ades_cat_to_mpc_code(c)
                }
            })
            .unwrap_or(' ');

        let obs_code_3: String = format!("{:>3}", obs.obs_code.trim())
            .chars()
            .take(3)
            .collect();

        // 12 + 3 + 17 + 12 + 12 + 9 + 5 + 1 + 1 + 5 + 3 = 80 chars
        let line1 = format!(
            "{desig_12}  {note2}{date_17}{ra_12}{dec_12}         {mag_5}{band_1}{cat_1}     {obs_code_3}"
        );
        debug_assert_eq!(line1.len(), 80);
        out.push_str(&line1);
        out.push('\n');

        if let Some(pos) = obs.observer_offset_au {
            let unit_flag = if obs.observer_offset_is_heliocentric {
                '4'
            } else {
                '2'
            };
            let xs = format_mpc_coord_au(pos.x());
            let ys = format_mpc_coord_au(pos.y());
            let zs = format_mpc_coord_au(pos.z());
            // 12 + 3 + 17 + 2 + 11 + 1 + 11 + 1 + 11 + 8 + 3 = 80 chars
            let line2 =
                format!("{desig_12}  s{date_17}{unit_flag} {xs} {ys} {zs}        {obs_code_3}");
            debug_assert_eq!(line2.len(), 80);
            out.push_str(&line2);
            out.push('\n');
        }
    }

    out
}

/// Map common ADES catalog names back to single-character MPC catalog codes when writing MPC 80-col.
fn ades_cat_to_mpc_code(cat: &str) -> Option<char> {
    match cat.trim().to_ascii_lowercase().as_str() {
        "gaia1" => Some('U'),
        "gaia2" => Some('V'),
        "gaia3" | "gaia3e" => Some('W'),
        "gaia4" => Some('X'),
        "ucac4" => Some('q'),
        "ucac5" => Some('t'),
        "urat1" => Some('r'),
        "2mass" => Some('L'),
        "usnob1" => Some('o'),
        "usnoa2" => Some('c'),
        "tycho2" => Some('g'),
        "ppmxl" => Some('t'),
        _ => None,
    }
}
