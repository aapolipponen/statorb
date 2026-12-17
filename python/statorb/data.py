"""Zero-dependency cached kernel/catalog manager and live MPC/JPL observation fetchers.

Uses only the Python standard library (plus ``numpy`` already required by ``statorb``)
to download and cache JPL NAIF SPK ephemerides, MPC observatory catalogs, IERS Earth
Orientation Parameters, Eggl et al. (2020) astrometric debiasing tables, and live
optical, radar, and Horizons state-vector data.
"""

from __future__ import annotations

import json
import os
import re
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from statorb._statorb import EphemerisContext, iso_to_mjd
from statorb.types import ObservationSet

# Official upstream data URLs
DE440S_URL: str = (
    "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/de440s.bsp"
)
SB441_N16_URL: str = (
    "https://ssd.jpl.nasa.gov/ftp/eph/small_bodies/asteroids_de441/sb441-n16.bsp"
)
OBSCODES_URL: str = "https://minorplanetcenter.net/iau/lists/ObsCodes.html"
IERS_EOP_URL: str = (
    "https://datacenter.iers.org/data/latestVersion/finals.all.iau2000.txt"
)
IERS_EOP_FALLBACK_URL: str = "https://maia.usno.navy.mil/ser7/finals2000A.all"
EGGL2020_BIASES_URL: str = (
    "https://ssd.jpl.nasa.gov/ftp/ssd/debias/debias_2018.tgz"
)

# Official live API endpoints
MPC_OBS_API_URL: str = "https://data.minorplanetcenter.net/api/get-obs"
JPL_RADAR_API_URL: str = "https://ssd-api.jpl.nasa.gov/sb_radar.api"
JPL_HORIZONS_API_URL: str = "https://ssd.jpl.nasa.gov/api/horizons.api"

_USER_AGENT: str = "statorb/0.2.0 (https://github.com/aapolipponen/statorb)"
_CHUNK_SIZE: int = 64 * 1024
_JD_MJD_OFFSET: float = 2_400_000.5

# Mapping from JPL SSD negative radar station codes to 3-character MPC observatory codes
_JPL_RADAR_STATION_TO_MPC: dict[str, str] = {
    "-1": "251",   # Arecibo Observatory
    "-2": "254",   # Green Bank / Haystack (MPC 254)
    "-9": "256",   # Green Bank Telescope (GBT)
    "-13": "252",  # Goldstone DSS-13
    "-14": "253",  # Goldstone DSS-14
    "-25": "257",  # Goldstone DSS-25
    "-35": "263",  # Canberra DSS-35
    "-36": "264",  # Canberra DSS-36
    "-38": "255",  # Evpatoria RT-70
    "-43": "265",  # Canberra DSS-43
}

_HORIZONS_KV_RE = re.compile(
    r"\b(X|Y|Z|VX|VY|VZ)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)"
)
_HORIZONS_JD_RE = re.compile(r"^\s*(\d{7}\.\d+)\s*=\s*A\.D\.", re.MULTILINE)


def cache_dir() -> Path:
    """Return the statorb cache directory, creating it if it does not exist.

    Resolution order:
    1. ``$STATORB_CACHE_DIR`` if set and non-empty.
    2. ``$XDG_CACHE_HOME/statorb`` if ``$XDG_CACHE_HOME`` is set and non-empty.
    3. ``~/.cache/statorb``.
    """
    override = os.environ.get("STATORB_CACHE_DIR", "").strip()
    if override:
        path = Path(override).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg:
            path = Path(xdg).expanduser() / "statorb"
        else:
            path = Path.home() / ".cache" / "statorb"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_cache(cache: Path | str | None) -> Path:
    if cache is None:
        return cache_dir()
    path = Path(cache).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(
    url: str,
    dest: Path,
    force: bool = False,
    min_bytes: int = 100,
    timeout: float = 60.0,
) -> Path:
    """Atomically download ``url`` to ``dest``, skipping network I/O on cache hit.

    Downloads into a temporary file in ``dest.parent``, verifies that at least
    ``min_bytes`` bytes were received, and atomically replaces ``dest`` via
    :func:`os.replace`.
    """
    dest = Path(dest)
    if dest.exists() and not force:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    tmp_path: Path | None = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                total_bytes = 0
                while True:
                    chunk = resp.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    tmp.write(chunk)
                    total_bytes += len(chunk)

        if total_bytes < min_bytes:
            raise RuntimeError(
                f"Downloaded payload from {url} is smaller than expected "
                f"({total_bytes} bytes < {min_bytes} bytes)"
            )

        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def fetch_de440s(
    force: bool = False,
    cache: Path | str | None = None,
    timeout: float = 120.0,
) -> Path:
    """Download and cache the JPL NAIF DE440s planetary SPK ephemeris (``de440s.bsp``)."""
    dest = _resolve_cache(cache) / "de440s.bsp"
    return _download(DE440S_URL, dest, force=force, min_bytes=100, timeout=timeout)


def fetch_sb441_n16(
    force: bool = False,
    cache: Path | str | None = None,
    timeout: float = 120.0,
) -> Path:
    """Download and cache the JPL DE441 16-massive-asteroid SPK kernel (``sb441-n16.bsp``)."""
    dest = _resolve_cache(cache) / "sb441-n16.bsp"
    return _download(SB441_N16_URL, dest, force=force, min_bytes=100, timeout=timeout)


def fetch_obscodes(
    force: bool = False,
    cache: Path | str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Download and cache the official MPC observatory catalog as ``OBSCODE.dat``."""
    dest = _resolve_cache(cache) / "OBSCODE.dat"
    return _download(OBSCODES_URL, dest, force=force, min_bytes=100, timeout=timeout)


def fetch_iers_eop(
    force: bool = False,
    cache: Path | str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Download and cache IERS Earth Orientation Parameters (``finals2000A.all``).

    Tries the IERS data center first and falls back to the USNO mirror on failure.
    """
    dest = _resolve_cache(cache) / "finals2000A.all"
    if dest.exists() and not force:
        return dest

    try:
        return _download(IERS_EOP_URL, dest, force=force, min_bytes=100, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError):
        return _download(
            IERS_EOP_FALLBACK_URL, dest, force=force, min_bytes=100, timeout=timeout
        )


def fetch_eggl2020_biases(
    force: bool = False,
    cache: Path | str | None = None,
    timeout: float = 120.0,
) -> Path:
    """Download and extract the Eggl et al. (2020) astrometric debiasing table (``bias.dat``).

    Downloads the official JPL ``debias_2018.tgz`` archive to a temporary file,
    extracts ``bias.dat`` via :mod:`tarfile`, and atomically installs it in the cache.
    """
    dest = _resolve_cache(cache) / "bias.dat"
    if dest.exists() and not force:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    archive_tmp: Path | None = None
    bias_tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=".debias_2018.",
            suffix=".tgz.tmp",
            delete=False,
        ) as tmp_arc:
            archive_tmp = Path(tmp_arc.name)

        _download(
            EGGL2020_BIASES_URL,
            archive_tmp,
            force=True,
            min_bytes=100,
            timeout=timeout,
        )

        with tarfile.open(archive_tmp, mode="r:*") as tf:
            bias_member = None
            for member in tf.getmembers():
                if member.isfile() and Path(member.name).name == "bias.dat":
                    bias_member = member
                    break
            if bias_member is None:
                raise RuntimeError(
                    f"Archive from {EGGL2020_BIASES_URL} does not contain bias.dat"
                )
            extracted = tf.extractfile(bias_member)
            if extracted is None:
                raise RuntimeError(
                    f"Failed to read bias.dat from archive {EGGL2020_BIASES_URL}"
                )
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=".bias.dat.",
                suffix=".tmp",
                delete=False,
            ) as tmp_out:
                bias_tmp = Path(tmp_out.name)
                total_bytes = 0
                while True:
                    chunk = extracted.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    tmp_out.write(chunk)
                    total_bytes += len(chunk)

        if total_bytes < 100:
            raise RuntimeError(
                f"Extracted bias.dat is smaller than expected ({total_bytes} bytes < 100 bytes)"
            )

        os.replace(bias_tmp, dest)
        bias_tmp = None
        return dest
    finally:
        for leftover in (archive_tmp, bias_tmp):
            if leftover is not None:
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass


def _mpc_json_request(url: str, payload: dict[str, Any], timeout: float = 30.0) -> Any:
    """Issue a JSON-body GET request to the MPC observations API (with POST fallback)."""
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    }
    req = urllib.request.Request(url, data=body, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> Any:
    return _mpc_json_request(url, payload, timeout=timeout)


def _get_json(url: str, timeout: float = 30.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _extract_mpc_text(response: Any, candidate_keys: tuple[str, ...]) -> str:
    records: list[dict[str, Any]]
    if isinstance(response, dict):
        records = [response]
    elif isinstance(response, list):
        records = [r for r in response if isinstance(r, dict)]
    else:
        return ""

    chunks: list[str] = []
    for rec in records:
        for key in candidate_keys:
            val = rec.get(key)
            if isinstance(val, str) and val.strip():
                chunks.append(val)
                break
            if isinstance(val, list) and val:
                joined = "\n".join(str(line) for line in val if str(line).strip())
                if joined.strip():
                    chunks.append(joined)
                    break
    return "\n".join(chunks)


def _filter_optical_ades_psv(text: str) -> str:
    """Keep header/comment lines and optical ADES PSV rows that contain both RA and Dec."""
    out_lines: list[str] = []
    ra_idx: int | None = None
    dec_idx: int | None = None

    for raw_line in text.splitlines():
        trimmed = raw_line.strip()
        if not trimmed or trimmed.startswith("#") or trimmed.startswith("!"):
            out_lines.append(raw_line)
            continue

        cols = [c.strip() for c in raw_line.split("|")]
        if "obsTime" in cols and ("ra" in cols or "stn" in cols):
            ra_idx = cols.index("ra") if "ra" in cols else None
            dec_idx = cols.index("dec") if "dec" in cols else None
            out_lines.append(raw_line)
            continue

        if ra_idx is not None and dec_idx is not None:
            if len(cols) <= max(ra_idx, dec_idx):
                continue
            if not cols[ra_idx] or not cols[dec_idx]:
                continue
        out_lines.append(raw_line)

    return "\n".join(out_lines)


def _merge_observation_sets(
    sets: list[ObservationSet],
    fallback_designation: str,
) -> ObservationSet:
    if len(sets) == 1:
        return sets[0]

    epoch_mjd_tt = np.concatenate([s.epoch_mjd_tt for s in sets])
    ra_rad = np.concatenate([s.ra_rad for s in sets])
    dec_rad = np.concatenate([s.dec_rad for s in sets])
    sigma_ra_rad = np.concatenate([s.sigma_ra_rad for s in sets])
    sigma_dec_rad = np.concatenate([s.sigma_dec_rad for s in sets])
    corr_ra_dec = np.concatenate([s.corr_ra_dec for s in sets])
    active = np.concatenate([s.active for s in sets])

    obs_code: list[str] = []
    mag: list[float | None] = []
    mag_band: list[str | None] = []
    mag_sigma: list[float | None] = []
    catalog_code: list[str | None] = []
    observer_offset_au: list[list[float] | None] = []
    observer_offset_is_heliocentric: list[bool] = []
    for s in sets:
        obs_code.extend(s.obs_code)
        mag.extend(s.mag)
        mag_band.extend(s.mag_band)
        mag_sigma.extend(s.mag_sigma)
        catalog_code.extend(s.catalog_code)
        observer_offset_au.extend(s.observer_offset_au)
        observer_offset_is_heliocentric.extend(s.observer_offset_is_heliocentric)

    order = np.argsort(epoch_mjd_tt, kind="mergesort")
    des = next((s.designation for s in sets if s.designation), fallback_designation)

    return ObservationSet(
        designation=des,
        epoch_mjd_tt=epoch_mjd_tt[order],
        ra_rad=ra_rad[order],
        dec_rad=dec_rad[order],
        sigma_ra_rad=sigma_ra_rad[order],
        sigma_dec_rad=sigma_dec_rad[order],
        corr_ra_dec=corr_ra_dec[order],
        obs_code=[obs_code[int(i)] for i in order],
        mag=[mag[int(i)] for i in order],
        mag_band=[mag_band[int(i)] for i in order],
        mag_sigma=[mag_sigma[int(i)] for i in order],
        catalog_code=[catalog_code[int(i)] for i in order],
        observer_offset_au=[observer_offset_au[int(i)] for i in order],
        observer_offset_is_heliocentric=[
            observer_offset_is_heliocentric[int(i)] for i in order
        ],
        active=active[order],
    )


def fetch_observations(
    designation: str,
    format: str = "ades_xml",
    timeout: float = 30.0,
) -> ObservationSet:
    """Fetch optical astrometry for ``designation`` from the official MPC Observations API.

    Queries ``https://data.minorplanetcenter.net/api/get-obs`` via GET with a JSON body
    (requesting ADES XML by default, falling back to ADES PSV or MPC 80-column ``OBS80``
    if needed) and returns a parsed :class:`ObservationSet`.
    """
    des = designation.strip()
    if not des:
        raise ValueError("designation must be non-empty")

    fmt = format.strip().lower()
    if fmt in ("ades_xml", "xml", "ades"):
        order = ("XML", "OBS80")
    elif fmt in ("ades_psv", "psv"):
        order = ("PSV", "XML", "OBS80")
    elif fmt in ("mpc80", "obs80", "mpc"):
        order = ("OBS80",)
    else:
        raise ValueError(
            f"Unsupported observation format '{format}' (expected 'ades_xml', 'ades_psv', or 'mpc80')"
        )

    last_err: Exception | None = None
    for api_fmt in order:
        try:
            resp = _mpc_json_request(
                MPC_OBS_API_URL,
                {"desigs": [des], "output_format": [api_fmt]},
                timeout=timeout,
            )
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 405, 501) and api_fmt != order[-1]:
                last_err = exc
                continue
            raise

        if api_fmt == "XML":
            xml_text = _extract_mpc_text(resp, ("XML", "ADES_XML", "xml", "ades_xml"))
            if xml_text.strip():
                sets = ObservationSet.from_ades_xml(xml_text)
                if sets:
                    return _merge_observation_sets(sets, des)

        if api_fmt == "PSV":
            psv_text = _extract_mpc_text(resp, ("PSV", "ADES_PSV", "psv", "ades_psv"))
            if psv_text.strip():
                filtered = _filter_optical_ades_psv(psv_text)
                sets = ObservationSet.from_ades_psv(filtered)
                if sets:
                    return _merge_observation_sets(sets, des)

        obs80_text = _extract_mpc_text(resp, ("OBS80", "MPC80", "obs80", "mpc80"))
        if obs80_text.strip():
            sets = ObservationSet.from_mpc80(obs80_text)
            if sets:
                return _merge_observation_sets(sets, des)

    if last_err is not None:
        raise last_err
    raise ValueError(
        f"No parseable optical observations returned by MPC API for designation '{des}'"
    )


def _map_radar_station(code: Any) -> str:
    raw = str(code).strip()
    if raw in _JPL_RADAR_STATION_TO_MPC:
        return _JPL_RADAR_STATION_TO_MPC[raw]
    return raw


def fetch_radar_observations(
    designation: str,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch planetary radar delay/Doppler astrometry from NASA/JPL SSD Radar Data API.

    Returns a list of clean dictionaries with keys:
    ``designation``, ``epoch_utc``, ``epoch_mjd_utc``, ``kind`` (``"delay_us"`` or
    ``"doppler_hz"``), ``value``, ``sigma``, ``freq_mhz``, ``tx_code``, ``rx_code``,
    and ``active``.
    """
    des = designation.strip()
    if not des:
        raise ValueError("designation must be non-empty")

    query = urllib.parse.urlencode({"des": des, "observer": "1", "notes": "0"})
    url = f"{JPL_RADAR_API_URL}?{query}"
    payload = _get_json(url, timeout=timeout)

    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected JPL radar API response type: {type(payload).__name__}")

    fields = payload.get("fields") or []
    rows = payload.get("data") or []
    if not rows:
        return []

    field_idx = {str(name).strip().lower(): idx for idx, name in enumerate(fields)}
    required = ("epoch", "value", "sigma", "units", "freq", "rcvr", "xmit")
    missing = [f for f in required if f not in field_idx]
    if missing:
        raise ValueError(f"JPL radar API response missing required fields: {missing}")

    observations: list[dict[str, Any]] = []
    for row in rows:
        row_des = (
            str(row[field_idx["des"]]).strip()
            if "des" in field_idx and row[field_idx["des"]] is not None
            else des
        )
        epoch_utc = str(row[field_idx["epoch"]]).strip()
        epoch_mjd_utc = float(iso_to_mjd(epoch_utc, scale="UTC"))

        raw_units = str(row[field_idx["units"]]).strip().lower()
        if raw_units in ("us", "usec", "microseconds", "delay"):
            kind = "delay_us"
        elif raw_units in ("hz", "hertz", "doppler"):
            kind = "doppler_hz"
        else:
            raise ValueError(f"Unrecognized JPL radar measurement unit '{raw_units}'")

        observations.append(
            {
                "designation": row_des,
                "epoch_utc": epoch_utc,
                "epoch_mjd_utc": epoch_mjd_utc,
                "kind": kind,
                "value": float(row[field_idx["value"]]),
                "sigma": float(row[field_idx["sigma"]]),
                "freq_mhz": float(row[field_idx["freq"]]),
                "tx_code": _map_radar_station(row[field_idx["xmit"]]),
                "rx_code": _map_radar_station(row[field_idx["rcvr"]]),
                "active": True,
            }
        )

    return observations


def _parse_horizons_vector_result(
    result_text: str,
    fallback_mjd_tdb: float,
) -> tuple[float, list[float], list[float]]:
    soe = result_text.find("$$SOE")
    eoe = result_text.find("$$EOE", soe + 5 if soe >= 0 else 0)
    if soe < 0 or eoe < 0:
        snippet = result_text.strip().splitlines()[:6]
        raise ValueError(
            "JPL Horizons response did not contain a $$SOE/$$EOE ephemeris block"
            + (f": {' | '.join(snippet)}" if snippet else "")
        )

    block = result_text[soe + 5 : eoe].strip()
    if not block:
        raise ValueError("JPL Horizons $$SOE/$$EOE ephemeris block is empty")

    # Support classic key=value Horizons vector output (X = ... Y = ... Z = ... VX= ...)
    kv_matches = dict(_HORIZONS_KV_RE.findall(block))
    if all(k in kv_matches for k in ("X", "Y", "Z", "VX", "VY", "VZ")):
        jd_match = _HORIZONS_JD_RE.search(block)
        mjd_tdb = (
            float(jd_match.group(1)) - _JD_MJD_OFFSET
            if jd_match is not None
            else float(fallback_mjd_tdb)
        )
        pos = [float(kv_matches["X"]), float(kv_matches["Y"]), float(kv_matches["Z"])]
        vel = [float(kv_matches["VX"]), float(kv_matches["VY"]), float(kv_matches["VZ"])]
        return mjd_tdb, pos, vel

    # Standard CSV_FORMAT='YES' output: JD, Calendar, X, Y, Z, VX, VY, VZ, ...
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 8:
            continue
        jd_tdb = float(parts[0])
        mjd_tdb = jd_tdb - _JD_MJD_OFFSET
        pos = [float(parts[2]), float(parts[3]), float(parts[4])]
        vel = [float(parts[5]), float(parts[6]), float(parts[7])]
        return mjd_tdb, pos, vel

    raise ValueError("Unable to parse Cartesian state vector from JPL Horizons output")


def fetch_horizons_state(
    designation: str,
    epoch_mjd_tdb: float,
    center: str = "@10",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Query NASA JPL Horizons JSON API for a heliocentric ICRF state vector at ``epoch_mjd_tdb``.

    Returns a dictionary containing:
    - ``designation``: queried designation string
    - ``epoch_mjd_tdb``: TDB epoch (MJD)
    - ``pos_au``: 3-element ``np.ndarray`` position vector in AU (ICRF equatorial)
    - ``vel_au_day``: 3-element ``np.ndarray`` velocity vector in AU/day (ICRF equatorial)
    - ``state``: 6-element ``np.ndarray`` ``[x, y, z, vx, vy, vz]`` in AU and AU/day
    """
    des = designation.strip()
    if not des:
        raise ValueError("designation must be non-empty")

    cmd = des if (des.startswith("'") and des.endswith("'")) else f"'{des}'"
    ctr = center.strip()
    ctr_quoted = ctr if (ctr.startswith("'") and ctr.endswith("'")) else f"'{ctr}'"
    jd_tdb = float(epoch_mjd_tdb) + _JD_MJD_OFFSET

    params = {
        "format": "json",
        "COMMAND": cmd,
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": ctr_quoted,
        "REF_PLANE": "'FRAME'",
        "REF_SYSTEM": "'ICRF'",
        "OUT_UNITS": "'AU-D'",
        "VEC_TABLE": "'2'",
        "VEC_CORR": "'NONE'",
        "CSV_FORMAT": "'YES'",
        "TLIST": f"'{jd_tdb:.10f}'",
    }
    url = f"{JPL_HORIZONS_API_URL}?{urllib.parse.urlencode(params)}"
    payload = _get_json(url, timeout=timeout)

    if not isinstance(payload, dict):
        raise ValueError(
            f"Unexpected JPL Horizons API response type: {type(payload).__name__}"
        )
    if payload.get("error"):
        raise ValueError(f"JPL Horizons API error: {payload['error']}")

    result_text = payload.get("result")
    if not isinstance(result_text, str) or not result_text.strip():
        raise ValueError("JPL Horizons API response contained an empty 'result' field")

    parsed_mjd_tdb, pos, vel = _parse_horizons_vector_result(
        result_text, float(epoch_mjd_tdb)
    )
    pos_arr = np.array(pos, dtype=np.float64)
    vel_arr = np.array(vel, dtype=np.float64)
    state_arr = np.concatenate([pos_arr, vel_arr])

    return {
        "designation": des,
        "epoch_mjd_tdb": float(parsed_mjd_tdb),
        "pos_au": pos_arr,
        "vel_au_day": vel_arr,
        "state": state_arr,
    }


def _local_data_dirs() -> list[Path]:
    candidates: list[Path] = []
    # Repository checkout data/ directory (python/statorb/data.py -> ../../data)
    repo_data = Path(__file__).resolve().parents[2] / "data"
    candidates.append(repo_data)
    cwd_data = Path.cwd() / "data"
    if cwd_data not in candidates:
        candidates.append(cwd_data)
    return candidates


def _find_existing(filename: str, search_dirs: list[Path]) -> Path | None:
    for directory in search_dirs:
        cand = directory / filename
        if cand.is_file():
            return cand
    return None


def default_context(
    with_asteroids: bool = False,
    auto_fetch: bool = True,
    cache: Path | str | None = None,
) -> EphemerisContext:
    """Construct a ready-to-use :class:`EphemerisContext` with automatic kernel caching.

    Looks for ``de440s.bsp`` (and ``OBSCODE.dat``, plus ``sb441-n16.bsp`` when
    ``with_asteroids=True``) in ``cache`` (or, when ``cache`` is ``None``, in both
    :func:`cache_dir` and local ``data/`` directories).

    - If missing and ``auto_fetch=True``, downloads the required kernels into the cache.
    - If missing and ``auto_fetch=False``, falls back to :meth:`EphemerisContext.analytical`.
    """
    cache_root = _resolve_cache(cache)
    if cache is not None:
        search_dirs = [cache_root]
    else:
        search_dirs = [cache_root, *_local_data_dirs()]

    de440s_path = _find_existing("de440s.bsp", search_dirs)
    obscode_path = _find_existing("OBSCODE.dat", search_dirs)
    if obscode_path is None and cache is None:
        oorb_data = os.environ.get("OORB_DATA", "").strip()
        if oorb_data:
            cand = Path(oorb_data) / "OBSCODE.dat"
            if cand.is_file():
                obscode_path = cand

    sb441_path: Path | None = (
        _find_existing("sb441-n16.bsp", search_dirs) if with_asteroids else None
    )

    if de440s_path is None:
        if not auto_fetch:
            return EphemerisContext.analytical(
                obscode_path=str(obscode_path) if obscode_path is not None else None
            )
        de440s_path = fetch_de440s(cache=cache_root)
        if obscode_path is None:
            obscode_path = fetch_obscodes(cache=cache_root)
        if with_asteroids and sb441_path is None:
            sb441_path = fetch_sb441_n16(cache=cache_root)
    else:
        if auto_fetch and obscode_path is None:
            try:
                obscode_path = fetch_obscodes(cache=cache_root)
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError):
                obscode_path = None
        if with_asteroids and sb441_path is None and auto_fetch:
            sb441_path = fetch_sb441_n16(cache=cache_root)

    obs_arg = str(obscode_path) if obscode_path is not None else None
    if with_asteroids and sb441_path is not None:
        spks = [str(de440s_path), str(sb441_path)]
        if hasattr(EphemerisContext, "from_spks"):
            return EphemerisContext.from_spks(spks, obscode_path=obs_arg)
        return EphemerisContext.from_spk(
            spks,
            obscode_path=obs_arg,
            include_asteroids=True,
        )

    return EphemerisContext.from_spk(
        str(de440s_path),
        obscode_path=obs_arg,
        include_asteroids=with_asteroids,
    )


__all__ = [
    "DE440S_URL",
    "SB441_N16_URL",
    "OBSCODES_URL",
    "IERS_EOP_URL",
    "IERS_EOP_FALLBACK_URL",
    "EGGL2020_BIASES_URL",
    "MPC_OBS_API_URL",
    "JPL_RADAR_API_URL",
    "JPL_HORIZONS_API_URL",
    "cache_dir",
    "fetch_de440s",
    "fetch_sb441_n16",
    "fetch_obscodes",
    "fetch_iers_eop",
    "fetch_eggl2020_biases",
    "fetch_observations",
    "fetch_radar_observations",
    "fetch_horizons_state",
    "default_context",
]
