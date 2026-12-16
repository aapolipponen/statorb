//! Internal shared helpers for time formatting, geodetic conversions, and observation grouping.

use std::collections::HashMap;

use statorb_core::{
    Epoch, Result, StatOrbError, TimeScale, Vec3, AU_KM, DAY_SEC, DEG_TO_RAD, EARTH_FLATTENING,
    EARTH_RADIUS_KM, JD_J2000, TWO_PI,
};

use crate::{Observation, ObservationSet};

/// Convert WGS84 geodetic coordinates (east longitude deg, latitude deg, altitude m)
/// at `epoch` into a geocentric equatorial ICRF vector in AU.
pub(crate) fn geodetic_to_geocentric_icrf_au(
    lon_deg: f64,
    lat_deg: f64,
    alt_m: f64,
    epoch: Epoch,
) -> Vec3 {
    let lat = lat_deg * DEG_TO_RAD;
    let lon = lon_deg * DEG_TO_RAD;
    let alt_km = alt_m * 1e-3;

    let e2 = EARTH_FLATTENING * (2.0 - EARTH_FLATTENING);
    let sin_lat = lat.sin();
    let cos_lat = lat.cos();
    let n_km = EARTH_RADIUS_KM / (1.0 - e2 * sin_lat * sin_lat).sqrt();

    let rho_cos_phi_km = (n_km + alt_km) * cos_lat;
    let rho_sin_phi_km = (n_km * (1.0 - e2) + alt_km) * sin_lat;

    // IAU 2000 Earth Rotation Angle (radians) using UT1 ~= UTC.
    let du = epoch.jd(TimeScale::Ut1) - JD_J2000;
    let era = TWO_PI * (0.779_057_273_264_0 + 1.002_737_811_911_354_6 * du).rem_euclid(1.0);
    let theta = era + lon;

    Vec3::new(
        (rho_cos_phi_km * theta.cos()) / AU_KM,
        (rho_cos_phi_km * theta.sin()) / AU_KM,
        rho_sin_phi_km / AU_KM,
    )
}

/// Parse an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS[.sss]Z`) into an `Epoch`.
pub(crate) fn parse_iso8601_utc(input: &str) -> Result<Epoch> {
    let s = input.trim();
    let s = s
        .strip_suffix('Z')
        .or_else(|| s.strip_suffix('z'))
        .or_else(|| s.strip_suffix("+00:00"))
        .unwrap_or(s);

    let (date_part, time_part) = s
        .split_once('T')
        .or_else(|| s.split_once('t'))
        .or_else(|| s.split_once(' '))
        .ok_or_else(|| StatOrbError::Parse(format!("invalid ISO-8601 timestamp: '{input}'")))?;

    let mut date_iter = date_part.split('-');
    let year: i32 = date_iter
        .next()
        .ok_or_else(|| StatOrbError::Parse(format!("missing year in '{input}'")))?
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid year in '{input}'")))?;
    let month: u32 = date_iter
        .next()
        .ok_or_else(|| StatOrbError::Parse(format!("missing month in '{input}'")))?
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid month in '{input}'")))?;
    let day: u32 = date_iter
        .next()
        .ok_or_else(|| StatOrbError::Parse(format!("missing day in '{input}'")))?
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid day in '{input}'")))?;
    if date_iter.next().is_some() || !(1..=31).contains(&day) {
        return Err(StatOrbError::Parse(format!("invalid date in '{input}'")));
    }

    let mut time_iter = time_part.split(':');
    let hour: u32 = time_iter
        .next()
        .ok_or_else(|| StatOrbError::Parse(format!("missing hour in '{input}'")))?
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid hour in '{input}'")))?;
    let minute: u32 = time_iter
        .next()
        .ok_or_else(|| StatOrbError::Parse(format!("missing minute in '{input}'")))?
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid minute in '{input}'")))?;
    let sec: f64 = time_iter
        .next()
        .ok_or_else(|| StatOrbError::Parse(format!("missing second in '{input}'")))?
        .parse()
        .map_err(|_| StatOrbError::Parse(format!("invalid second in '{input}'")))?;
    if time_iter.next().is_some() || hour > 23 || minute > 59 || !(0.0..61.0).contains(&sec) {
        return Err(StatOrbError::Parse(format!("invalid time in '{input}'")));
    }

    let day_frac = day as f64 + (hour as f64 * 3600.0 + minute as f64 * 60.0 + sec) / DAY_SEC;
    Epoch::from_calendar(year, month, day_frac, TimeScale::Utc)
}

/// Format an `Epoch` as an ISO-8601 UTC string with microsecond precision (`YYYY-MM-DDTHH:MM:SS.ssssssZ`).
pub(crate) fn format_iso8601_utc(epoch: Epoch) -> String {
    let mjd_utc = epoch.mjd_utc();
    let mjd_floor = mjd_utc.floor();
    let frac = mjd_utc - mjd_floor;
    let total_us = (frac * 86_400_000_000.0).round() as i64;

    let (day_epoch, us) = if total_us >= 86_400_000_000 {
        (Epoch::from_mjd(mjd_floor + 1.0, TimeScale::Utc), 0_i64)
    } else if total_us < 0 {
        (
            Epoch::from_mjd(mjd_floor - 1.0, TimeScale::Utc),
            total_us + 86_400_000_000,
        )
    } else {
        (Epoch::from_mjd(mjd_floor, TimeScale::Utc), total_us)
    };

    let (year, month, day_f) = day_epoch.to_calendar(TimeScale::Utc);
    let day = day_f.round() as u32;
    let hh = us / 3_600_000_000;
    let rem = us % 3_600_000_000;
    let mm = rem / 60_000_000;
    let rem = rem % 60_000_000;
    let ss = rem / 1_000_000;
    let frac_us = rem % 1_000_000;

    format!("{year:04}-{month:02}-{day:02}T{hh:02}:{mm:02}:{ss:02}.{frac_us:06}Z")
}

/// Group observations by designation (preserving first-seen object order) into
/// chronologically sorted `ObservationSet`s.
pub(crate) fn group_observations(observations: Vec<Observation>) -> Vec<ObservationSet> {
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut groups: Vec<(String, Vec<Observation>)> = Vec::new();

    for obs in observations {
        if let Some(&idx) = index.get(&obs.designation) {
            groups[idx].1.push(obs);
        } else {
            let idx = groups.len();
            index.insert(obs.designation.clone(), idx);
            groups.push((obs.designation.clone(), vec![obs]));
        }
    }

    groups
        .into_iter()
        .map(|(desig, list)| ObservationSet::new(desig, list))
        .collect()
}
