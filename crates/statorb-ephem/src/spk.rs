//! Native reader for NAIF/JPL SPICE binary SPK (DAF) ephemeris files.
//!
//! Implemented from the public NAIF "DAF Required Reading" and "SPK Required Reading"
//! format descriptions:
//!
//! * **File record** (record 1, 1024 bytes): `LOCIDW` (8 chars, `DAF/SPK `), `ND` (i32),
//!   `NI` (i32), `LOCIFN` (60 chars), `FWARD`, `BWARD`, `FREE` (i32), `LOCFMT`
//!   (`LTL-IEEE` / `BIG-IEEE`; inferred from `ND` when blank).
//! * **Summary records**: a doubly linked list starting at record `FWARD`; each holds
//!   `NEXT`, `PREV`, `NSUM` (as doubles) followed by `NSUM` summaries of
//!   `ND + (NI + 1) / 2` double words. SPK uses `ND = 2` (start/end ET) and `NI = 6`
//!   (target, center, frame, type, initial address, final address).
//! * **Type 2** segments: records `[MID, RADIUS, X(0..n), Y(0..n), Z(0..n)]` of Chebyshev
//!   coefficients for position (km); velocity is the analytical derivative.
//!   **Type 3** adds `VX, VY, VZ` coefficient blocks (km/s). Each segment ends with the
//!   directory `[INIT, INTLEN, RSIZE, N]`.
//!
//! This covers the JPL planetary ephemerides DE430/DE440/DE441 and the SB441 small-body
//! perturber files. States are chained through the segment tree (e.g. Earth =
//! SSB->EMB + EMB->Earth) and converted from km, km/s, TDB seconds past J2000 to
//! AU, AU/day and [`Epoch`].
//!
//! Large files opened with [`SpkEphemeris::from_file`] are not loaded into memory: only the
//! headers are parsed at open time and coefficient records are read on demand.

use crate::{Body, PlanetaryEphemeris};
use byteorder::{BigEndian, ByteOrder, LittleEndian};
use statorb_core::constants::{AU_KM, DAY_SEC, MJD_J2000};
use statorb_core::{Epoch, Frame, Result, StatOrbError, TimeScale, Vec3, Vec6};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

/// DAF record length in bytes.
const RECORD_BYTES: usize = 1024;
/// NAIF frame code of J2000 (ICRF-aligned equator).
pub const NAIF_FRAME_J2000: i32 = 1;
/// NAIF frame code of ECLIPJ2000 (J2000 ecliptic, IAU 1976 obliquity).
pub const NAIF_FRAME_ECLIPJ2000: i32 = 17;
/// NAIF id of the Solar System barycenter.
pub const NAIF_SSB: i32 = 0;
/// NAIF id of the Sun.
pub const NAIF_SUN: i32 = 10;

/// Byte order of the binary file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    /// `LTL-IEEE`
    Little,
    /// `BIG-IEEE`
    Big,
}

impl Endian {
    fn f64(self, b: &[u8]) -> f64 {
        match self {
            Endian::Little => LittleEndian::read_f64(b),
            Endian::Big => BigEndian::read_f64(b),
        }
    }
    fn i32(self, b: &[u8]) -> i32 {
        match self {
            Endian::Little => LittleEndian::read_i32(b),
            Endian::Big => BigEndian::read_i32(b),
        }
    }
}

/// One SPK segment descriptor plus its Type 2/3 directory.
#[derive(Debug, Clone, PartialEq)]
pub struct SpkSegment {
    pub target: i32,
    pub center: i32,
    pub frame: i32,
    pub data_type: i32,
    pub start_et: f64,
    pub end_et: f64,
    /// 1-based double-word address of the first data word.
    pub init_addr: i32,
    /// 1-based double-word address of the last data word.
    pub final_addr: i32,
    /// Start epoch (ET seconds) of the first Chebyshev record (Type 2/3 only).
    pub init_epoch: f64,
    /// Length of each record interval in seconds (Type 2/3 only).
    pub interval_len: f64,
    /// Number of doubles per record (Type 2/3 only).
    pub record_size: usize,
    /// Number of records (Type 2/3 only).
    pub n_records: usize,
    source: usize,
}

impl SpkSegment {
    /// Whether this reader can evaluate the segment.
    pub fn is_supported(&self) -> bool {
        matches!(self.data_type, 2 | 3) && self.record_size > 0
    }

    /// Whether `et` lies inside the segment's coverage.
    pub fn covers(&self, et: f64) -> bool {
        et >= self.start_et && et <= self.end_et
    }

    /// Number of Chebyshev coefficients per component.
    fn n_coef(&self) -> usize {
        let comps = if self.data_type == 2 { 3 } else { 6 };
        (self.record_size - 2) / comps
    }
}

enum Storage {
    Memory(Vec<u8>),
    File(Mutex<File>),
}

struct Source {
    endian: Endian,
    storage: Storage,
    len: u64,
}

impl Source {
    fn read_bytes(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        let end = offset.checked_add(len as u64);
        if end.is_none() || end > Some(self.len) {
            return Err(StatOrbError::Ephemeris(format!(
                "SPK read of {len} bytes at offset {offset} beyond end of file ({} bytes)",
                self.len
            )));
        }
        match &self.storage {
            Storage::Memory(v) => Ok(v[offset as usize..offset as usize + len].to_vec()),
            Storage::File(f) => {
                let mut f = f
                    .lock()
                    .map_err(|_| StatOrbError::Ephemeris("SPK file mutex poisoned".into()))?;
                f.seek(SeekFrom::Start(offset))?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf)?;
                Ok(buf)
            }
        }
    }

    /// Read `n` doubles starting at the 1-based double-word address `addr` into `out` without allocating for in-memory kernels.
    fn read_f64s_into(&self, addr: usize, out: &mut [f64]) -> Result<()> {
        if addr == 0 {
            return Err(StatOrbError::Ephemeris(
                "SPK word address 0 is invalid".into(),
            ));
        }
        let n = out.len();
        let offset = (addr as u64 - 1) * 8;
        let len = n * 8;
        let end = offset.checked_add(len as u64);
        if end.is_none() || end > Some(self.len) {
            return Err(StatOrbError::Ephemeris(format!(
                "SPK read of {len} bytes at offset {offset} beyond end of file ({} bytes)",
                self.len
            )));
        }
        match &self.storage {
            Storage::Memory(v) => {
                let slice = &v[offset as usize..offset as usize + len];
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self.endian.f64(&slice[8 * i..8 * i + 8]);
                }
                Ok(())
            }
            Storage::File(_) => {
                let bytes = self.read_bytes(offset, len)?;
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = self.endian.f64(&bytes[8 * i..8 * i + 8]);
                }
                Ok(())
            }
        }
    }

    /// Read `n` doubles starting at the 1-based double-word address `addr`.
    fn read_f64s(&self, addr: usize, n: usize) -> Result<Vec<f64>> {
        let mut out = vec![0.0; n];
        self.read_f64s_into(addr, &mut out)?;
        Ok(out)
    }
}

/// JPL/NAIF SPK ephemeris (one or more kernels; later kernels take precedence).
pub struct SpkEphemeris {
    sources: Vec<Source>,
    segments: Vec<SpkSegment>,
}

impl std::fmt::Debug for SpkEphemeris {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpkEphemeris")
            .field("kernels", &self.sources.len())
            .field("segments", &self.segments)
            .finish()
    }
}

/// ET (TDB seconds past J2000) of an epoch.
pub fn epoch_to_et(epoch: Epoch) -> f64 {
    (epoch.mjd_tdb() - MJD_J2000) * DAY_SEC
}

/// Epoch of an ET (TDB seconds past J2000).
pub fn et_to_epoch(et: f64) -> Epoch {
    Epoch::from_mjd(MJD_J2000 + et / DAY_SEC, TimeScale::Tdb)
}

/// NAIF id used for a [`Body`]: planetary system barycenters 1..9 for Mercury..Pluto
/// (identical to the planet for Mercury and Venus), 10 Sun, 399 Earth, 301 Moon.
pub fn naif_id(body: Body) -> i32 {
    match body {
        Body::Sun => 10,
        Body::Mercury => 1,
        Body::Venus => 2,
        Body::EarthMoonBarycenter => 3,
        Body::Mars => 4,
        Body::Jupiter => 5,
        Body::Saturn => 6,
        Body::Uranus => 7,
        Body::Neptune => 8,
        Body::Pluto => 9,
        Body::Earth => 399,
        Body::Moon => 301,
    }
}

/// Chebyshev series value and derivative with respect to the normalised time `s`.
fn chebyshev(c: &[f64], s: f64) -> (f64, f64) {
    let mut val = 0.0;
    let mut der = 0.0;
    // T_k, T_{k-1}, T'_k, T'_{k-1}
    let (mut t_prev, mut t_cur) = (1.0, s);
    let (mut d_prev, mut d_cur) = (0.0, 1.0);
    for (k, &ck) in c.iter().enumerate() {
        match k {
            0 => val += ck,
            1 => {
                val += ck * s;
                der += ck;
            }
            _ => {
                let t_next = 2.0 * s * t_cur - t_prev;
                let d_next = 2.0 * t_cur + 2.0 * s * d_cur - d_prev;
                t_prev = t_cur;
                t_cur = t_next;
                d_prev = d_cur;
                d_cur = d_next;
                val += ck * t_cur;
                der += ck * d_cur;
            }
        }
    }
    (val, der)
}

/// Rotate a 6-vector state from a NAIF frame code into J2000 equatorial.
fn to_j2000(frame: i32, s: [f64; 6]) -> Result<[f64; 6]> {
    match frame {
        NAIF_FRAME_J2000 => Ok(s),
        NAIF_FRAME_ECLIPJ2000 => {
            let r = Frame::rotate_vec3(
                Vec3::new(s[0], s[1], s[2]),
                Frame::Ecliptic,
                Frame::Equatorial,
            );
            let v = Frame::rotate_vec3(
                Vec3::new(s[3], s[4], s[5]),
                Frame::Ecliptic,
                Frame::Equatorial,
            );
            Ok([r.0[0], r.0[1], r.0[2], v.0[0], v.0[1], v.0[2]])
        }
        other => Err(StatOrbError::NotImplemented(format!(
            "SPK reference frame code {other}"
        ))),
    }
}

impl SpkEphemeris {
    /// Open an SPK file (headers parsed now, coefficients read on demand).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let mut eph = Self {
            sources: Vec::new(),
            segments: Vec::new(),
        };
        eph.add_file(path)?;
        Ok(eph)
    }

    /// Open multiple SPK kernel files in order (e.g. `de440s.bsp` followed by `sb441-n16.bsp`);
    /// later kernels take precedence when segments overlap.
    pub fn from_files<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        if paths.is_empty() {
            return Err(StatOrbError::InvalidArgument(
                "SpkEphemeris::from_files requires at least one SPK path".into(),
            ));
        }
        let mut eph = Self {
            sources: Vec::new(),
            segments: Vec::new(),
        };
        for path in paths {
            eph.add_file(path)?;
        }
        Ok(eph)
    }

    /// Parse an SPK file held in memory.
    pub fn from_bytes(bytes: impl Into<Vec<u8>>) -> Result<Self> {
        let mut eph = Self {
            sources: Vec::new(),
            segments: Vec::new(),
        };
        eph.add_bytes(bytes)?;
        Ok(eph)
    }

    /// Load an additional kernel file; its segments take precedence over earlier ones.
    /// Kernels <= 256 MB (including DE440s/DE440/SB441) are loaded into memory for lock-free parallel access.
    pub fn add_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len <= 256 * 1024 * 1024 {
            drop(file);
            let bytes = std::fs::read(path)?;
            return self.add_bytes(bytes);
        }
        self.add_source(Storage::File(Mutex::new(file)), len)
    }

    /// Load an additional in-memory kernel; its segments take precedence over earlier ones.
    pub fn add_bytes(&mut self, bytes: impl Into<Vec<u8>>) -> Result<()> {
        let bytes = bytes.into();
        let len = bytes.len() as u64;
        self.add_source(Storage::Memory(bytes), len)
    }

    /// All segments in load order.
    pub fn segments(&self) -> &[SpkSegment] {
        &self.segments
    }

    /// Whether any loaded supported segment covers `target == naif_id`.
    pub fn has_body(&self, naif_id: i32) -> bool {
        self.segments
            .iter()
            .any(|s| s.target == naif_id && s.is_supported())
    }

    fn add_source(&mut self, storage: Storage, len: u64) -> Result<()> {
        let mut src = Source {
            endian: Endian::Little,
            storage,
            len,
        };
        let rec = src.read_bytes(0, RECORD_BYTES)?;
        let idw = String::from_utf8_lossy(&rec[0..8]).to_string();
        if !(idw.starts_with("DAF/SPK") || idw.starts_with("NAIF/DAF")) {
            return Err(StatOrbError::Parse(format!(
                "not a DAF/SPK file (id word {idw:?})"
            )));
        }
        let fmt = String::from_utf8_lossy(&rec[88..96]).to_string();
        src.endian = match fmt.as_str() {
            "LTL-IEEE" => Endian::Little,
            "BIG-IEEE" => Endian::Big,
            _ if LittleEndian::read_i32(&rec[8..12]) == 2 => Endian::Little,
            _ if BigEndian::read_i32(&rec[8..12]) == 2 => Endian::Big,
            _ => {
                return Err(StatOrbError::Parse(format!(
                    "unsupported DAF binary format {fmt:?}"
                )))
            }
        };
        let e = src.endian;
        let nd = e.i32(&rec[8..12]);
        let ni = e.i32(&rec[12..16]);
        if nd != 2 || ni != 6 {
            return Err(StatOrbError::Parse(format!(
                "SPK requires ND=2, NI=6, got ND={nd}, NI={ni}"
            )));
        }
        let fward = e.i32(&rec[76..80]);
        let summary_words = nd as usize + (ni as usize).div_ceil(2);
        let max_records = len / RECORD_BYTES as u64 + 1;

        let source_idx = self.sources.len();
        let mut new_segments = Vec::new();
        let mut rec_no = fward as i64;
        let mut visited = 0u64;
        while rec_no > 0 {
            visited += 1;
            if visited > max_records {
                return Err(StatOrbError::Parse("cyclic DAF summary record list".into()));
            }
            let off = (rec_no as u64 - 1) * RECORD_BYTES as u64;
            let sr = src.read_bytes(off, RECORD_BYTES)?;
            let next = e.f64(&sr[0..8]);
            let nsum = e.f64(&sr[16..24]);
            if !(0.0..=((RECORD_BYTES / 8 - 3) / summary_words) as f64).contains(&nsum) {
                return Err(StatOrbError::Parse(format!(
                    "invalid DAF summary count {nsum}"
                )));
            }
            for i in 0..nsum as usize {
                let b = 24 + i * summary_words * 8;
                let start_et = e.f64(&sr[b..b + 8]);
                let end_et = e.f64(&sr[b + 8..b + 16]);
                let ib = b + 16;
                let int = |j: usize| e.i32(&sr[ib + 4 * j..ib + 4 * j + 4]);
                let mut seg = SpkSegment {
                    target: int(0),
                    center: int(1),
                    frame: int(2),
                    data_type: int(3),
                    start_et,
                    end_et,
                    init_addr: int(4),
                    final_addr: int(5),
                    init_epoch: 0.0,
                    interval_len: 0.0,
                    record_size: 0,
                    n_records: 0,
                    source: source_idx,
                };
                if matches!(seg.data_type, 2 | 3) {
                    Self::read_directory(&src, &mut seg)?;
                }
                new_segments.push(seg);
            }
            rec_no = next as i64;
        }
        self.sources.push(src);
        self.segments.extend(new_segments);
        Ok(())
    }

    fn read_directory(src: &Source, seg: &mut SpkSegment) -> Result<()> {
        if seg.final_addr < seg.init_addr + 3 || seg.init_addr < 1 {
            return Err(StatOrbError::Parse(format!(
                "bad SPK segment addresses {seg:?}"
            )));
        }
        let d = src.read_f64s(seg.final_addr as usize - 3, 4)?;
        let (init, intlen, rsize, n) = (d[0], d[1], d[2], d[3]);
        let comps = if seg.data_type == 2 { 3 } else { 6 };
        let rsize_u = rsize as usize;
        let n_u = n as usize;
        let span = (seg.final_addr - seg.init_addr + 1) as usize;
        if intlen.is_nan()
            || intlen <= 0.0
            || rsize_u < 2 + comps
            || comps * ((rsize_u - 2) / comps) != rsize_u - 2
            || n_u == 0
            || rsize_u * n_u + 4 != span
        {
            return Err(StatOrbError::Parse(format!(
                "inconsistent Type {} directory: INIT={init} INTLEN={intlen} RSIZE={rsize} N={n}, span {span}",
                seg.data_type
            )));
        }
        seg.init_epoch = init;
        seg.interval_len = intlen;
        seg.record_size = rsize_u;
        seg.n_records = n_u;
        Ok(())
    }

    /// Evaluate a segment: state of `target` w.r.t. `center` in the segment frame (km, km/s).
    pub fn evaluate_segment(&self, seg: &SpkSegment, et: f64) -> Result<[f64; 6]> {
        if !seg.is_supported() {
            return Err(StatOrbError::NotImplemented(format!(
                "SPK data type {}",
                seg.data_type
            )));
        }
        if !seg.covers(et) {
            return Err(StatOrbError::Ephemeris(format!(
                "ET {et} outside segment coverage [{}, {}]",
                seg.start_et, seg.end_et
            )));
        }
        let idx = (((et - seg.init_epoch) / seg.interval_len).floor().max(0.0) as usize)
            .min(seg.n_records - 1);
        let addr = seg.init_addr as usize + idx * seg.record_size;
        let mut stack_buf = [0.0f64; 128];
        let mut heap_buf = Vec::new();
        let rec: &[f64] = if seg.record_size <= stack_buf.len() {
            self.sources[seg.source].read_f64s_into(addr, &mut stack_buf[..seg.record_size])?;
            &stack_buf[..seg.record_size]
        } else {
            heap_buf.resize(seg.record_size, 0.0);
            self.sources[seg.source].read_f64s_into(addr, &mut heap_buf)?;
            &heap_buf
        };
        let (mid, radius) = (rec[0], rec[1]);
        if radius.is_nan() || radius <= 0.0 {
            return Err(StatOrbError::Ephemeris(format!(
                "invalid Chebyshev record radius {radius}"
            )));
        }
        let s = (et - mid) / radius;
        let nc = seg.n_coef();
        let mut out = [0.0; 6];
        for k in 0..3 {
            let (p, dp) = chebyshev(&rec[2 + k * nc..2 + (k + 1) * nc], s);
            out[k] = p;
            out[3 + k] = if seg.data_type == 2 {
                dp / radius
            } else {
                chebyshev(&rec[2 + (k + 3) * nc..2 + (k + 4) * nc], s).0
            };
        }
        Ok(out)
    }

    /// The highest-priority (last loaded) supported segment for `target` covering `et`.
    fn find_segment(&self, target: i32, et: f64) -> Option<&SpkSegment> {
        self.segments
            .iter()
            .rev()
            .find(|s| s.target == target && s.is_supported() && s.covers(et))
    }

    /// Walk from `id` towards the root, returning `(node, state of id relative to node)` in
    /// J2000 equatorial km, km/s.
    fn chain(&self, id: i32, et: f64) -> Result<Vec<(i32, [f64; 6])>> {
        let mut out = vec![(id, [0.0; 6])];
        let mut node = id;
        let mut acc = [0.0; 6];
        while let Some(seg) = self.find_segment(node, et) {
            let s = to_j2000(seg.frame, self.evaluate_segment(seg, et)?)?;
            for k in 0..6 {
                acc[k] += s[k];
            }
            node = seg.center;
            if out.iter().any(|(n, _)| *n == node) || out.len() > 64 {
                return Err(StatOrbError::Ephemeris(format!(
                    "cyclic SPK segment chain at {node}"
                )));
            }
            out.push((node, acc));
        }
        Ok(out)
    }

    /// State of NAIF `target` relative to NAIF `center` at `et` in J2000 equatorial km, km/s,
    /// chaining through the common ancestor in the segment tree.
    pub fn state_km(&self, target: i32, center: i32, et: f64) -> Result<[f64; 6]> {
        let ct = self.chain(target, et)?;
        let cc = self.chain(center, et)?;
        for (node, st) in &ct {
            if let Some((_, sc)) = cc.iter().find(|(n, _)| n == node) {
                let mut out = [0.0; 6];
                for k in 0..6 {
                    out[k] = st[k] - sc[k];
                }
                return Ok(out);
            }
        }
        Err(StatOrbError::Ephemeris(format!(
            "no SPK segment path between {target} and {center} at ET {et}"
        )))
    }

    /// State of NAIF `target` relative to NAIF `center` (AU, AU/day) in `frame`.
    pub fn state(&self, target: i32, center: i32, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        let s = self.state_km(target, center, epoch_to_et(epoch))?;
        let r = Vec3::new(s[0], s[1], s[2]) / AU_KM;
        let v = Vec3::new(s[3], s[4], s[5]) * (DAY_SEC / AU_KM);
        Ok(Vec6::from_pos_vel(
            Frame::rotate_vec3(r, Frame::Equatorial, frame),
            Frame::rotate_vec3(v, Frame::Equatorial, frame),
        ))
    }

    /// Heliocentric state (AU, AU/day) of an arbitrary NAIF body (e.g. `2000001` Ceres,
    /// `2000004` Vesta) chained to the Sun (`10`) in `frame`.
    pub fn naif_state_heliocentric(
        &self,
        naif_id: i32,
        epoch: Epoch,
        frame: Frame,
    ) -> Result<Vec6> {
        if naif_id == NAIF_SUN {
            return Ok(Vec6::ZERO);
        }
        self.state(naif_id, NAIF_SUN, epoch, frame)
    }
}

impl PlanetaryEphemeris for SpkEphemeris {
    fn body_state_heliocentric(&self, body: Body, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        if body == Body::Sun {
            return Ok(Vec6::ZERO);
        }
        self.state(naif_id(body), NAIF_SUN, epoch, frame)
    }

    fn sun_state_barycentric(&self, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        self.state(NAIF_SUN, NAIF_SSB, epoch, frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use byteorder::WriteBytesExt;

    /// One synthetic Chebyshev segment for the test writer.
    struct TestSegment {
        target: i32,
        center: i32,
        frame: i32,
        data_type: i32,
        init: f64,
        intlen: f64,
        /// records: [mid, radius, coefficients...]
        records: Vec<Vec<f64>>,
    }

    /// Write a minimal, valid DAF/SPK file holding `segs`.
    fn write_spk(segs: &[TestSegment], endian: Endian) -> Vec<u8> {
        fn put_f64(buf: &mut Vec<u8>, x: f64, e: Endian) {
            match e {
                Endian::Little => buf.write_f64::<LittleEndian>(x).unwrap(),
                Endian::Big => buf.write_f64::<BigEndian>(x).unwrap(),
            }
        }
        fn put_i32(buf: &mut Vec<u8>, x: i32, e: Endian) {
            match e {
                Endian::Little => buf.write_i32::<LittleEndian>(x).unwrap(),
                Endian::Big => buf.write_i32::<BigEndian>(x).unwrap(),
            }
        }
        // Data words start at record 4 (after file, summary and name records).
        let mut data: Vec<u8> = Vec::new();
        let mut summaries = Vec::new();
        let mut addr = 3 * 128 + 1;
        for s in segs {
            let rsize = s.records[0].len();
            let start = addr;
            for r in &s.records {
                assert_eq!(r.len(), rsize);
                for &x in r {
                    put_f64(&mut data, x, endian);
                }
            }
            for x in [s.init, s.intlen, rsize as f64, s.records.len() as f64] {
                put_f64(&mut data, x, endian);
            }
            addr += rsize * s.records.len() + 4;
            let end_et = s.init + s.intlen * s.records.len() as f64;
            summaries.push((
                s.init,
                end_et,
                [
                    s.target,
                    s.center,
                    s.frame,
                    s.data_type,
                    start as i32,
                    addr as i32 - 1,
                ],
            ));
        }
        let mut file = Vec::new();
        // File record.
        file.extend_from_slice(b"DAF/SPK ");
        put_i32(&mut file, 2, endian);
        put_i32(&mut file, 6, endian);
        file.extend_from_slice(&[b' '; 60]);
        put_i32(&mut file, 2, endian); // FWARD
        put_i32(&mut file, 2, endian); // BWARD
        put_i32(&mut file, addr as i32, endian); // FREE
        file.extend_from_slice(match endian {
            Endian::Little => b"LTL-IEEE",
            Endian::Big => b"BIG-IEEE",
        });
        file.resize(RECORD_BYTES, 0);
        // Summary record.
        put_f64(&mut file, 0.0, endian);
        put_f64(&mut file, 0.0, endian);
        put_f64(&mut file, summaries.len() as f64, endian);
        for (a, b, ints) in &summaries {
            put_f64(&mut file, *a, endian);
            put_f64(&mut file, *b, endian);
            for &i in ints {
                put_i32(&mut file, i, endian);
            }
        }
        file.resize(2 * RECORD_BYTES, 0);
        // Name record.
        file.resize(3 * RECORD_BYTES, b' ');
        file.extend_from_slice(&data);
        file
    }

    /// Independent reference: T_k(s) = cos(k acos s), T_k'(s) = k sin(k t) / sin(t).
    fn reference(c: &[f64], s: f64) -> (f64, f64) {
        let th = s.acos();
        let mut v = 0.0;
        let mut d = 0.0;
        for (k, &ck) in c.iter().enumerate() {
            let kf = k as f64;
            v += ck * (kf * th).cos();
            d += ck * kf * (kf * th).sin() / th.sin();
        }
        (v, d)
    }

    fn coeffs(seed: f64, scale: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|k| scale * (seed + 0.37 * k as f64).sin() / (1.0 + k as f64).powi(2))
            .collect()
    }

    /// Type 2 record with `n` coefficients per component.
    fn type2_record(
        mid: f64,
        radius: f64,
        seed: f64,
        scale: f64,
        n: usize,
    ) -> (Vec<f64>, [Vec<f64>; 3]) {
        let cx = coeffs(seed, scale, n);
        let cy = coeffs(seed + 1.0, scale, n);
        let cz = coeffs(seed + 2.0, scale * 0.1, n);
        let mut r = vec![mid, radius];
        r.extend(&cx);
        r.extend(&cy);
        r.extend(&cz);
        (r, [cx, cy, cz])
    }

    #[test]
    fn chebyshev_matches_trig_definition() {
        let c = coeffs(0.3, 1.0, 15);
        for &s in &[-0.97, -0.5, 0.0, 0.123, 0.8, 0.999] {
            let (v, d) = chebyshev(&c, s);
            let (rv, rd) = reference(&c, s);
            assert!((v - rv).abs() < 1e-14 && (d - rd).abs() < 1e-12, "s={s}");
        }
    }

    #[test]
    fn synthetic_type2_round_trip_both_endians() {
        let n = 13;
        let radius = 4.0 * DAY_SEC;
        let init = -10.0 * radius;
        let mut records = Vec::new();
        let mut refs = Vec::new();
        for i in 0..5 {
            let mid = init + radius * (2 * i + 1) as f64;
            let (rec, c) = type2_record(mid, radius, i as f64, 1.5e8, n);
            records.push(rec);
            refs.push((mid, c));
        }
        let seg = TestSegment {
            target: 3,
            center: 0,
            frame: 1,
            data_type: 2,
            init,
            intlen: 2.0 * radius,
            records,
        };
        for endian in [Endian::Little, Endian::Big] {
            let bytes = write_spk(std::slice::from_ref(&seg), endian);
            let spk = SpkEphemeris::from_bytes(bytes.as_slice()).unwrap();
            assert_eq!(spk.segments().len(), 1);
            let s0 = &spk.segments()[0];
            assert_eq!((s0.target, s0.center, s0.frame, s0.data_type), (3, 0, 1, 2));
            assert_eq!((s0.record_size, s0.n_records), (2 + 3 * n, 5));
            for (i, (mid, c)) in refs.iter().enumerate() {
                for &frac in &[-0.93, -0.31, 0.0, 0.57, 0.91] {
                    let et = mid + frac * radius;
                    let got = spk.state_km(3, 0, et).unwrap();
                    for k in 0..3 {
                        let (p, dp) = reference(&c[k], frac);
                        let vel = dp / radius;
                        // Compare in AU and AU/day.
                        assert!(((got[k] - p) / AU_KM).abs() < 1e-14, "rec {i} pos {k}");
                        assert!(
                            ((got[3 + k] - vel) * DAY_SEC / AU_KM).abs() < 1e-14,
                            "rec {i} vel {k}"
                        );
                    }
                    // Same through the Epoch / AU interface.
                    let ep = et_to_epoch(et);
                    let et2 = epoch_to_et(ep);
                    assert!((et2 - et).abs() < 1e-5, "ET round trip {}", et2 - et);
                }
            }
            // Outside coverage.
            assert!(spk.state_km(3, 0, init - 1.0).is_err());
        }
    }

    #[test]
    fn chained_heliocentric_and_type3() {
        let radius = 8.0 * DAY_SEC;
        let init = 0.0;
        let n = 8;
        let mk = |seed: f64, scale: f64| {
            let recs: Vec<Vec<f64>> = (0..3)
                .map(|i| {
                    type2_record(
                        init + radius * (2 * i + 1) as f64,
                        radius,
                        seed + i as f64,
                        scale,
                        n,
                    )
                    .0
                })
                .collect();
            recs
        };
        let emb = TestSegment {
            target: 3,
            center: 0,
            frame: 1,
            data_type: 2,
            init,
            intlen: 2.0 * radius,
            records: mk(0.1, 1.5e8),
        };
        let sun = TestSegment {
            target: 10,
            center: 0,
            frame: 1,
            data_type: 2,
            init,
            intlen: 2.0 * radius,
            records: mk(5.0, 1.0e6),
        };
        let earth = TestSegment {
            target: 399,
            center: 3,
            frame: 1,
            data_type: 2,
            init,
            intlen: 2.0 * radius,
            records: mk(9.0, 4.0e3),
        };
        // Type 3 Moon w.r.t. EMB with independent velocity coefficients.
        let moon_recs: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                let mut r = vec![init + radius * (2 * i + 1) as f64, radius];
                for k in 0..6 {
                    r.extend(coeffs(
                        20.0 + k as f64 + i as f64,
                        if k < 3 { 3.8e5 } else { 1.0 },
                        n,
                    ));
                }
                r
            })
            .collect();
        let moon = TestSegment {
            target: 301,
            center: 3,
            frame: 1,
            data_type: 3,
            init,
            intlen: 2.0 * radius,
            records: moon_recs.clone(),
        };
        let bytes = write_spk(&[emb, sun, earth, moon], Endian::Little);
        let spk = SpkEphemeris::from_bytes(bytes).unwrap();
        assert_eq!(spk.segments().len(), 4);
        let et = init + radius * 3.0 + 0.25 * radius; // record 1, s = 0.25
        let ep = et_to_epoch(et);
        let et_used = epoch_to_et(ep);
        let raw = |t: i32, c: i32| spk.state_km(t, c, et_used).unwrap();
        let emb_ssb = raw(3, 0);
        let sun_ssb = raw(10, 0);
        let e_emb = raw(399, 3);
        let m_emb = raw(301, 3);

        let earth_h = spk
            .body_state_heliocentric(Body::Earth, ep, Frame::Equatorial)
            .unwrap();
        for k in 0..3 {
            let expect = (emb_ssb[k] + e_emb[k] - sun_ssb[k]) / AU_KM;
            assert!((earth_h.0[k] - expect).abs() < 1e-14);
            let expect_v = (emb_ssb[3 + k] + e_emb[3 + k] - sun_ssb[3 + k]) * DAY_SEC / AU_KM;
            assert!((earth_h.0[3 + k] - expect_v).abs() < 1e-14);
        }
        // Earth->Moon through the common ancestor EMB.
        let em = spk.state_km(301, 399, et_used).unwrap();
        for k in 0..6 {
            assert!((em[k] - (m_emb[k] - e_emb[k])).abs() < 1e-9);
        }
        // Type 3 velocity is its own polynomial, not the derivative.
        let s = (et_used - moon_recs[1][0]) / radius;
        let vx_coef = &moon_recs[1][2 + 3 * n..2 + 4 * n];
        assert!((m_emb[3] - reference(vx_coef, s).0).abs() < 1e-12);
        let sun_b = spk.sun_state_barycentric(ep, Frame::Equatorial).unwrap();
        assert!((sun_b.0[0] - sun_ssb[0] / AU_KM).abs() < 1e-15);
        assert_eq!(
            spk.body_state_heliocentric(Body::Sun, ep, Frame::Ecliptic)
                .unwrap(),
            Vec6::ZERO
        );
        // Ecliptic output is the rotated equatorial output.
        let ecl = spk
            .body_state_heliocentric(Body::Earth, ep, Frame::Ecliptic)
            .unwrap();
        let back = Frame::rotate_vec3(ecl.pos(), Frame::Ecliptic, Frame::Equatorial);
        assert!((back - earth_h.pos()).norm() < 1e-15);
        // Missing body (Mars) has no path to the Sun.
        assert!(spk
            .body_state_heliocentric(Body::Mars, ep, Frame::Equatorial)
            .is_err());
    }

    #[test]
    fn later_kernel_takes_precedence_and_garbage_rejected() {
        let radius = DAY_SEC;
        let mk = |scale: f64| TestSegment {
            target: 5,
            center: 0,
            frame: 1,
            data_type: 2,
            init: -radius,
            intlen: 2.0 * radius,
            records: vec![type2_record(0.0, radius, 1.0, scale, 4).0],
        };
        let mut spk = SpkEphemeris::from_bytes(write_spk(&[mk(1.0)], Endian::Big)).unwrap();
        let a = spk.state_km(5, 0, 0.1).unwrap();
        spk.add_bytes(write_spk(&[mk(2.0)], Endian::Little))
            .unwrap();
        let b = spk.state_km(5, 0, 0.1).unwrap();
        assert!((b[0] - 2.0 * a[0]).abs() < 1e-12);
        assert!(SpkEphemeris::from_bytes(vec![0u8; 2048]).is_err());
        assert!(SpkEphemeris::from_bytes(vec![0u8; 10]).is_err());
    }

    #[test]
    fn reads_from_file() {
        let radius = DAY_SEC;
        let seg = TestSegment {
            target: 4,
            center: 0,
            frame: 17,
            data_type: 2,
            init: -radius,
            intlen: 2.0 * radius,
            records: vec![type2_record(0.0, radius, 3.0, 2.0e8, 6).0],
        };
        let bytes = write_spk(&[seg], Endian::Little);
        let path =
            std::env::temp_dir().join(format!("statorb_ephem_test_{}.bsp", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let from_file = SpkEphemeris::from_file(&path).unwrap();
        let from_mem = SpkEphemeris::from_bytes(bytes).unwrap();
        std::fs::remove_file(&path).ok();
        let a = from_file.state_km(4, 0, 1234.5).unwrap();
        let b = from_mem.state_km(4, 0, 1234.5).unwrap();
        assert_eq!(a, b);
        // Frame 17 (ECLIPJ2000) is rotated to J2000.
        let raw = from_mem
            .evaluate_segment(&from_mem.segments()[0], 1234.5)
            .unwrap();
        let rot = Frame::rotate_vec3(
            Vec3::new(raw[0], raw[1], raw[2]),
            Frame::Ecliptic,
            Frame::Equatorial,
        );
        assert!((rot.0[2] - a[2]).abs() < 1e-6);
    }

    #[test]
    fn multi_spk_from_files_and_naif_asteroid_heliocentric() {
        let radius = 16.0 * DAY_SEC;
        let init = -radius;
        // Constant-position Sun offset from SSB and constant-position Ceres (2000001) w.r.t. SSB.
        let sun_km = [1.0e5, -2.0e5, 0.5e5];
        let ceres_ssb_km = [2.766 * AU_KM, 0.3 * AU_KM, -0.2 * AU_KM];
        let mk_const = |target: i32, pos_km: [f64; 3]| TestSegment {
            target,
            center: NAIF_SSB,
            frame: NAIF_FRAME_J2000,
            data_type: 2,
            init,
            intlen: 2.0 * radius,
            records: vec![vec![
                0.0, radius, pos_km[0], 0.0, pos_km[1], 0.0, pos_km[2], 0.0,
            ]],
        };
        let sun_bytes = write_spk(&[mk_const(NAIF_SUN, sun_km)], Endian::Little);
        let ceres_bytes = write_spk(&[mk_const(2_000_001, ceres_ssb_km)], Endian::Little);

        let pid = std::process::id();
        let p_sun = std::env::temp_dir().join(format!("statorb_ephem_sun_{pid}.bsp"));
        let p_ceres = std::env::temp_dir().join(format!("statorb_ephem_ceres_{pid}.bsp"));
        std::fs::write(&p_sun, &sun_bytes).unwrap();
        std::fs::write(&p_ceres, &ceres_bytes).unwrap();

        let spk = SpkEphemeris::from_files(&[&p_sun, &p_ceres]).unwrap();
        std::fs::remove_file(&p_sun).ok();
        std::fs::remove_file(&p_ceres).ok();

        assert!(spk.has_body(NAIF_SUN));
        assert!(spk.has_body(2_000_001));
        assert!(!spk.has_body(2_000_004));
        assert!(SpkEphemeris::from_files::<&Path>(&[]).is_err());

        let ep = et_to_epoch(0.0);
        let ceres_helio = spk
            .naif_state_heliocentric(2_000_001, ep, Frame::Equatorial)
            .unwrap();
        for k in 0..3 {
            let expected = (ceres_ssb_km[k] - sun_km[k]) / AU_KM;
            assert!((ceres_helio.pos().0[k] - expected).abs() < 1e-14);
            assert!(ceres_helio.vel().0[k].abs() < 1e-14);
        }
        assert_eq!(
            spk.naif_state_heliocentric(NAIF_SUN, ep, Frame::Ecliptic)
                .unwrap(),
            Vec6::ZERO
        );
    }
}
