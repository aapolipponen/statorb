//! First-class IAU ADES (Astrometry Data Exchange Standard) PSV and XML parsers and writers.
//! Supports ADES 2017 and 2022 schemas, full RA/Dec/correlation uncertainties, photometry,
//! and spacecraft (`ICRF_KM` / `ICRF_AU`) or roving (`WGS84`) observer positions.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use statorb_core::{
    wrap_two_pi, Result, StatOrbError, Vec3, ARCSEC_TO_RAD, AU_KM, DEG_TO_RAD, RAD_TO_ARCSEC,
    RAD_TO_DEG,
};

use crate::util::{
    format_iso8601_utc, geodetic_to_geocentric_icrf_au, group_observations, parse_iso8601_utc,
};
use crate::{Observation, ObservationSet};

/// Intermediate parsed ADES optical record shared by PSV and XML parsers.
#[derive(Default)]
struct AdesOpticalFields {
    perm_id: Option<String>,
    prov_id: Option<String>,
    trk_sub: Option<String>,
    art_sat: Option<String>,
    stn: Option<String>,
    obs_time: Option<String>,
    ra: Option<String>,
    dec: Option<String>,
    rms_ra: Option<String>,
    rms_dec: Option<String>,
    rms_corr: Option<String>,
    ast_cat: Option<String>,
    mag: Option<String>,
    rms_mag: Option<String>,
    band: Option<String>,
    sys: Option<String>,
    pos1: Option<String>,
    pos2: Option<String>,
    pos3: Option<String>,
}

impl AdesOpticalFields {
    fn set_field(&mut self, name: &str, value: &str) {
        let v = value.trim();
        if v.is_empty() {
            return;
        }
        let s = Some(v.to_string());
        match name {
            "permID" => self.perm_id = s,
            "provID" => self.prov_id = s,
            "trkSub" => self.trk_sub = s,
            "artSat" => self.art_sat = s,
            "stn" => self.stn = s,
            "obsTime" => self.obs_time = s,
            "ra" => self.ra = s,
            "dec" => self.dec = s,
            "rmsRA" => self.rms_ra = s,
            "rmsDec" => self.rms_dec = s,
            "rmsCorr" => self.rms_corr = s,
            "astCat" => self.ast_cat = s,
            "mag" => self.mag = s,
            "rmsMag" => self.rms_mag = s,
            "band" => self.band = s,
            "sys" => self.sys = s,
            "pos1" => self.pos1 = s,
            "pos2" => self.pos2 = s,
            "pos3" => self.pos3 = s,
            _ => {}
        }
    }

    fn into_observation(self, context: &str) -> Result<Observation> {
        let designation = self
            .perm_id
            .or(self.prov_id)
            .or(self.trk_sub)
            .or(self.art_sat)
            .ok_or_else(|| {
                StatOrbError::Parse(format!(
                    "{context}: missing object designation (permID/provID/trkSub)"
                ))
            })?;

        let obs_code = self.stn.ok_or_else(|| {
            StatOrbError::Parse(format!("{context}: missing stn observatory code"))
        })?;

        let obs_time_str = self
            .obs_time
            .ok_or_else(|| StatOrbError::Parse(format!("{context}: missing obsTime")))?;
        let epoch = parse_iso8601_utc(&obs_time_str)?;

        let ra_deg: f64 = self
            .ra
            .ok_or_else(|| StatOrbError::Parse(format!("{context}: missing ra")))?
            .parse()
            .map_err(|_| StatOrbError::Parse(format!("{context}: invalid ra")))?;
        let dec_deg: f64 = self
            .dec
            .ok_or_else(|| StatOrbError::Parse(format!("{context}: missing dec")))?
            .parse()
            .map_err(|_| StatOrbError::Parse(format!("{context}: invalid dec")))?;

        let sigma_ra_arcsec: f64 = match self.rms_ra {
            Some(s) => s
                .parse()
                .map_err(|_| StatOrbError::Parse(format!("{context}: invalid rmsRA '{s}'")))?,
            None => 1.0,
        };
        let sigma_dec_arcsec: f64 = match self.rms_dec {
            Some(s) => s
                .parse()
                .map_err(|_| StatOrbError::Parse(format!("{context}: invalid rmsDec '{s}'")))?,
            None => 1.0,
        };
        let corr_ra_dec: f64 = match self.rms_corr {
            Some(s) => s
                .parse::<f64>()
                .map_err(|_| StatOrbError::Parse(format!("{context}: invalid rmsCorr '{s}'")))?
                .clamp(-1.0, 1.0),
            None => 0.0,
        };

        let mag = match self.mag {
            Some(s) => Some(
                s.parse::<f64>()
                    .map_err(|_| StatOrbError::Parse(format!("{context}: invalid mag '{s}'")))?,
            ),
            None => None,
        };
        let mag_sigma = match self.rms_mag {
            Some(s) => Some(
                s.parse::<f64>()
                    .map_err(|_| StatOrbError::Parse(format!("{context}: invalid rmsMag '{s}'")))?,
            ),
            None => None,
        };

        let (observer_offset_au, observer_offset_is_heliocentric) =
            match (self.sys.as_deref(), self.pos1, self.pos2, self.pos3) {
                (Some(sys), Some(p1), Some(p2), Some(p3)) => {
                    let v1: f64 = p1.parse().map_err(|_| {
                        StatOrbError::Parse(format!("{context}: invalid pos1 '{p1}'"))
                    })?;
                    let v2: f64 = p2.parse().map_err(|_| {
                        StatOrbError::Parse(format!("{context}: invalid pos2 '{p2}'"))
                    })?;
                    let v3: f64 = p3.parse().map_err(|_| {
                        StatOrbError::Parse(format!("{context}: invalid pos3 '{p3}'"))
                    })?;
                    match sys.to_ascii_uppercase().as_str() {
                        "ICRF_KM" => (Some(Vec3::new(v1 / AU_KM, v2 / AU_KM, v3 / AU_KM)), false),
                        "ICRF_AU" => (Some(Vec3::new(v1, v2, v3)), false),
                        "ICRF_HELIO_KM" => {
                            (Some(Vec3::new(v1 / AU_KM, v2 / AU_KM, v3 / AU_KM)), true)
                        }
                        "ICRF_HELIO_AU" => (Some(Vec3::new(v1, v2, v3)), true),
                        "WGS84" => (
                            Some(geodetic_to_geocentric_icrf_au(v1, v2, v3, epoch)),
                            false,
                        ),
                        other => {
                            return Err(StatOrbError::Parse(format!(
                                "{context}: unsupported ADES observer coordinate sys '{other}'"
                            )));
                        }
                    }
                }
                _ => (None, false),
            };

        Ok(Observation {
            designation,
            epoch,
            ra_rad: wrap_two_pi(ra_deg * DEG_TO_RAD),
            dec_rad: dec_deg * DEG_TO_RAD,
            sigma_ra_rad: sigma_ra_arcsec * ARCSEC_TO_RAD,
            sigma_dec_rad: sigma_dec_arcsec * ARCSEC_TO_RAD,
            corr_ra_dec,
            mag,
            mag_band: self.band,
            mag_sigma,
            obs_code,
            catalog_code: self.ast_cat,
            observer_offset_au,
            observer_offset_is_heliocentric,
            active: true,
        })
    }
}

/// Check if a pipe-delimited line looks like an ADES PSV column header row.
fn is_ades_psv_header(columns: &[&str]) -> bool {
    let has_time = columns.contains(&"obsTime");
    let has_stn = columns.contains(&"stn");
    let has_ra = columns.contains(&"ra");
    has_time && (has_stn || has_ra)
}

/// Parse an IAU ADES PSV (pipe-separated values) document into chronologically sorted
/// `ObservationSet`s grouped by designation.
pub fn parse_ades_psv(content: &str) -> Result<Vec<ObservationSet>> {
    let mut headers: Option<Vec<String>> = None;
    let mut observations: Vec<Observation> = Vec::new();

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line_no = line_idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('!') {
            continue;
        }

        let fields: Vec<&str> = raw_line.split('|').map(|s| s.trim()).collect();
        if is_ades_psv_header(&fields) {
            headers = Some(fields.into_iter().map(String::from).collect());
            continue;
        }

        let Some(ref cols) = headers else {
            return Err(StatOrbError::Parse(format!(
                "ADES PSV line {line_no}: data row encountered before column header"
            )));
        };

        let mut rec = AdesOpticalFields::default();
        for (col_name, val) in cols.iter().zip(fields.iter()) {
            rec.set_field(col_name, val);
        }

        observations.push(rec.into_observation(&format!("ADES PSV line {line_no}"))?);
    }

    Ok(group_observations(observations))
}

/// Read and parse an IAU ADES PSV file from disk.
pub fn parse_ades_psv_file(path: impl AsRef<Path>) -> Result<Vec<ObservationSet>> {
    let content = fs::read_to_string(path)?;
    parse_ades_psv(&content)
}

/// Classify whether a designation is a permanent ID (numbered minor planet or periodic comet)
/// versus a provisional designation.
fn is_permanent_id(designation: &str) -> bool {
    let s = designation.trim();
    if s.is_empty() {
        return false;
    }
    if s.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    if let Some(last) = s.chars().last() {
        if matches!(last, 'P' | 'D') {
            if let Some(prefix) = s.strip_suffix(last) {
                if !prefix.is_empty() && prefix.chars().all(|c| c.is_ascii_digit()) {
                    return true;
                }
            }
        }
    }
    false
}

/// Write an `ObservationSet` in IAU ADES 2022 PSV (pipe-separated values) format.
pub fn write_ades_psv(obs_set: &ObservationSet) -> String {
    let mut out = String::new();
    out.push_str("# version=2022\n");

    let has_pos = obs_set
        .observations
        .iter()
        .any(|o| o.observer_offset_au.is_some());

    if has_pos {
        out.push_str(
            "permID|provID|stn|obsTime|ra|dec|rmsRA|rmsDec|rmsCorr|astCat|mag|rmsMag|band|sys|pos1|pos2|pos3\n",
        );
    } else {
        out.push_str(
            "permID|provID|stn|obsTime|ra|dec|rmsRA|rmsDec|rmsCorr|astCat|mag|rmsMag|band\n",
        );
    }

    for obs in &obs_set.observations {
        let (perm_id, prov_id) = if is_permanent_id(&obs.designation) {
            (obs.designation.as_str(), "")
        } else {
            ("", obs.designation.as_str())
        };
        let obs_time = format_iso8601_utc(obs.epoch);
        let ra_deg = wrap_two_pi(obs.ra_rad) * RAD_TO_DEG;
        let dec_deg = obs.dec_rad * RAD_TO_DEG;
        let rms_ra = obs.sigma_ra_rad * RAD_TO_ARCSEC;
        let rms_dec = obs.sigma_dec_rad * RAD_TO_ARCSEC;
        let rms_corr = obs.corr_ra_dec;
        let ast_cat = obs.catalog_code.as_deref().unwrap_or("");
        let mag = obs.mag.map(|m| format!("{m:.3}")).unwrap_or_default();
        let rms_mag = obs.mag_sigma.map(|s| format!("{s:.3}")).unwrap_or_default();
        let band = obs.mag_band.as_deref().unwrap_or("");

        if has_pos {
            let (sys, p1, p2, p3) = match obs.observer_offset_au {
                Some(v) => {
                    let s = if obs.observer_offset_is_heliocentric {
                        "ICRF_HELIO_AU"
                    } else {
                        "ICRF_AU"
                    };
                    (
                        s,
                        format!("{:.10}", v.x()),
                        format!("{:.10}", v.y()),
                        format!("{:.10}", v.z()),
                    )
                }
                None => ("", String::new(), String::new(), String::new()),
            };
            out.push_str(&format!(
                "{perm_id}|{prov_id}|{}|{obs_time}|{ra_deg:.9}|{dec_deg:+.9}|{rms_ra:.6}|{rms_dec:.6}|{rms_corr:.6}|{ast_cat}|{mag}|{rms_mag}|{band}|{sys}|{p1}|{p2}|{p3}\n",
                obs.obs_code.trim()
            ));
        } else {
            out.push_str(&format!(
                "{perm_id}|{prov_id}|{}|{obs_time}|{ra_deg:.9}|{dec_deg:+.9}|{rms_ra:.6}|{rms_dec:.6}|{rms_corr:.6}|{ast_cat}|{mag}|{rms_mag}|{band}\n",
                obs.obs_code.trim()
            ));
        }
    }

    out
}

/// Remove XML comments (`<!-- ... -->`) and processing instructions (`<? ... ?>`).
fn strip_xml_comments_and_pi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while !rest.is_empty() {
        let next_comment = rest.find("<!--");
        let next_pi = rest.find("<?");
        match (next_comment, next_pi) {
            (None, None) => {
                out.push_str(rest);
                break;
            }
            (Some(c), Some(p)) if c < p => {
                out.push_str(&rest[..c]);
                let after = &rest[c + 4..];
                if let Some(end) = after.find("-->") {
                    rest = &after[end + 3..];
                } else {
                    break;
                }
            }
            (Some(c), None) => {
                out.push_str(&rest[..c]);
                let after = &rest[c + 4..];
                if let Some(end) = after.find("-->") {
                    rest = &after[end + 3..];
                } else {
                    break;
                }
            }
            (_, Some(p)) => {
                out.push_str(&rest[..p]);
                let after = &rest[p + 2..];
                if let Some(end) = after.find("?>") {
                    rest = &after[end + 2..];
                } else {
                    break;
                }
            }
        }
    }
    out
}

/// Unescape standard XML character entities.
fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Escape text for safe emission inside XML tags.
fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

/// Extract child `<tag>text</tag>` pairs inside an `<optical>...</optical>` block.
fn extract_xml_child_tags(block: &str) -> Result<HashMap<String, String>> {
    let mut map = HashMap::new();
    let mut pos = 0usize;
    let bytes = block.as_bytes();

    while pos < bytes.len() {
        let Some(rel_open) = block[pos..].find('<') else {
            break;
        };
        let open = pos + rel_open;
        let Some(rel_gt) = block[open + 1..].find('>') else {
            return Err(StatOrbError::Parse(
                "unclosed XML tag inside <optical>".into(),
            ));
        };
        let gt = open + 1 + rel_gt;
        let tag_header = block[open + 1..gt].trim();

        // Ignore closing tags or empty tags.
        if tag_header.starts_with('/') {
            pos = gt + 1;
            continue;
        }
        // Self-closing tag `<tag/>`
        if tag_header.ends_with('/') {
            pos = gt + 1;
            continue;
        }

        let tag_name = tag_header.split_whitespace().next().unwrap_or("").trim();
        let close_pat = format!("</{tag_name}>");
        let Some(rel_close) = block[gt + 1..].find(&close_pat) else {
            return Err(StatOrbError::Parse(format!(
                "missing closing tag </{tag_name}> inside <optical>"
            )));
        };
        let close_start = gt + 1 + rel_close;
        let raw_value = block[gt + 1..close_start].trim();
        map.insert(tag_name.to_string(), unescape_xml(raw_value));
        pos = close_start + close_pat.len();
    }

    Ok(map)
}

/// Parse an IAU ADES XML document into chronologically sorted `ObservationSet`s grouped
/// by designation. Supports both `<ades><obsBlock><obsData><optical>...</optical>` and
/// flat `<ades><optical>...</optical>` forms with zero external XML dependencies.
pub fn parse_ades_xml(content: &str) -> Result<Vec<ObservationSet>> {
    let cleaned = strip_xml_comments_and_pi(content);
    let mut observations = Vec::new();
    let mut search_pos = 0usize;
    let mut block_idx = 0usize;

    while let Some(rel_start) = cleaned[search_pos..].find("<optical") {
        let tag_start = search_pos + rel_start;
        // Verify tag boundary (`<optical>` or `<optical ...>`).
        let after_kw = cleaned.as_bytes().get(tag_start + 8).copied();
        if !matches!(
            after_kw,
            Some(b'>') | Some(b' ') | Some(b'\t') | Some(b'\n') | Some(b'\r') | Some(b'/')
        ) {
            search_pos = tag_start + 8;
            continue;
        }

        let Some(rel_gt) = cleaned[tag_start..].find('>') else {
            return Err(StatOrbError::Parse("unclosed <optical> opening tag".into()));
        };
        let body_start = tag_start + rel_gt + 1;

        let Some(rel_end) = cleaned[body_start..].find("</optical>") else {
            return Err(StatOrbError::Parse("missing closing </optical> tag".into()));
        };
        let body_end = body_start + rel_end;
        let body = &cleaned[body_start..body_end];

        block_idx += 1;
        let tags = extract_xml_child_tags(body)?;
        let mut rec = AdesOpticalFields::default();
        for (k, v) in &tags {
            rec.set_field(k, v);
        }
        observations.push(rec.into_observation(&format!("ADES XML <optical> #{block_idx}"))?);

        search_pos = body_end + "</optical>".len();
    }

    Ok(group_observations(observations))
}

/// Read and parse an IAU ADES XML file from disk.
pub fn parse_ades_xml_file(path: impl AsRef<Path>) -> Result<Vec<ObservationSet>> {
    let content = fs::read_to_string(path)?;
    parse_ades_xml(&content)
}

/// Write an `ObservationSet` in IAU ADES 2022 XML format.
pub fn write_ades_xml(obs_set: &ObservationSet) -> String {
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<ades version=\"2022\">\n");

    for obs in &obs_set.observations {
        out.push_str("  <optical>\n");
        if is_permanent_id(&obs.designation) {
            out.push_str(&format!(
                "    <permID>{}</permID>\n",
                escape_xml(&obs.designation)
            ));
        } else {
            out.push_str(&format!(
                "    <provID>{}</provID>\n",
                escape_xml(&obs.designation)
            ));
        }
        out.push_str(&format!(
            "    <stn>{}</stn>\n",
            escape_xml(obs.obs_code.trim())
        ));
        out.push_str(&format!(
            "    <obsTime>{}</obsTime>\n",
            format_iso8601_utc(obs.epoch)
        ));
        let ra_deg = wrap_two_pi(obs.ra_rad) * RAD_TO_DEG;
        let dec_deg = obs.dec_rad * RAD_TO_DEG;
        let rms_ra = obs.sigma_ra_rad * RAD_TO_ARCSEC;
        let rms_dec = obs.sigma_dec_rad * RAD_TO_ARCSEC;
        out.push_str(&format!("    <ra>{ra_deg:.9}</ra>\n"));
        out.push_str(&format!("    <dec>{dec_deg:+.9}</dec>\n"));
        out.push_str(&format!("    <rmsRA>{rms_ra:.6}</rmsRA>\n"));
        out.push_str(&format!("    <rmsDec>{rms_dec:.6}</rmsDec>\n"));
        out.push_str(&format!("    <rmsCorr>{:.6}</rmsCorr>\n", obs.corr_ra_dec));
        if let Some(ref cat) = obs.catalog_code {
            if !cat.trim().is_empty() {
                out.push_str(&format!("    <astCat>{}</astCat>\n", escape_xml(cat)));
            }
        }
        if let Some(m) = obs.mag {
            out.push_str(&format!("    <mag>{m:.3}</mag>\n"));
        }
        if let Some(ms) = obs.mag_sigma {
            out.push_str(&format!("    <rmsMag>{ms:.3}</rmsMag>\n"));
        }
        if let Some(ref band) = obs.mag_band {
            if !band.trim().is_empty() {
                out.push_str(&format!("    <band>{}</band>\n", escape_xml(band)));
            }
        }
        if let Some(pos) = obs.observer_offset_au {
            let sys = if obs.observer_offset_is_heliocentric {
                "ICRF_HELIO_AU"
            } else {
                "ICRF_AU"
            };
            out.push_str(&format!("    <sys>{sys}</sys>\n"));
            out.push_str(&format!("    <pos1>{:.10}</pos1>\n", pos.x()));
            out.push_str(&format!("    <pos2>{:.10}</pos2>\n", pos.y()));
            out.push_str(&format!("    <pos3>{:.10}</pos3>\n", pos.z()));
        }
        out.push_str("  </optical>\n");
    }

    out.push_str("</ades>\n");
    out
}
