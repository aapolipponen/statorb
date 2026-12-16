"""100% drop-in compatibility shim for legacy OpenOrb ``pyoorb``.

Usage:
    from statorb.compat import pyoorb
    pyoorb.pyoorb.oorb_init()
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import numpy as np

from statorb._statorb import (
    EphemerisContext,
    convert_epoch,
    ephemeris_batch,
    ephemeris_covariance_batch,
    ephemeris_full_batch,
    jacobian_elements,
    propagate_batch,
    transform_elements,
)

# Legacy OpenOrb integer codes
_TIMESCALE_MAP = {
    1: "UTC",
    2: "UT1",
    3: "TT",
    4: "TAI",
    5: "TDB",
}

_ELEM_TYPE_MAP = {
    1: "cartesian",
    2: "cometary",
    3: "keplerian",
    4: "delaunay",
    5: "poincare",
    6: "equinoctial",
}

element_types = ["cartesian", "cometary", "keplerian", "delaunay", "poincare", "equinoctial"]
timescales = ["UTC", "UT1", "TT", "TAI", "TDB"]

_RAD_TO_DEG = 180.0 / np.pi
_RAD_TO_ARCSEC = 206264.80624709636
_RAD_TO_ARCMIN = 3437.7467707849396
# IAU 1976 obliquity of J2000 ecliptic (matches statorb-core default)
_OBLIQUITY_J2000 = np.deg2rad(84381.448 / 3600.0)
_COS_EPS = float(np.cos(_OBLIQUITY_J2000))
_SIN_EPS = float(np.sin(_OBLIQUITY_J2000))

_CTX: EphemerisContext | None = None


def _find_obscode_path(ephemeris_fname: str = "") -> str | None:
    """Locate OBSCODE.dat if present in OORB_DATA or alongside ephemeris_fname."""
    candidates = []
    if ephemeris_fname:
        d = os.path.dirname(os.path.abspath(ephemeris_fname))
        candidates.append(os.path.join(d, "OBSCODE.dat"))
    oorb_data = os.getenv("OORB_DATA")
    if oorb_data:
        candidates.append(os.path.join(oorb_data, "OBSCODE.dat"))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def _ensure_ctx() -> EphemerisContext:
    global _CTX
    if _CTX is None:
        oorb_init()
    assert _CTX is not None
    return _CTX


def oorb_init(
    ephemeris_fname: str = "",
    error_verbosity: int = 0,
    info_verbosity: int = 0,
) -> int:
    """Initialize planetary ephemeris and observatory catalog context.

    Loads a NAIF/JPL ``.bsp``/``.spk`` kernel if ``ephemeris_fname`` (or ``$STATORB_BSP``)
    points to an existing SPK file; otherwise falls back seamlessly to the built-in
    analytical planetary ephemeris and MPC observatory catalog.
    """
    global _CTX
    _ = (error_verbosity, info_verbosity)
    obscode_path = _find_obscode_path(ephemeris_fname)

    spk_candidate = ""
    if ephemeris_fname and ephemeris_fname.lower().endswith((".bsp", ".spk")) and os.path.isfile(ephemeris_fname):
        spk_candidate = ephemeris_fname
    else:
        env_bsp = os.getenv("STATORB_BSP", "")
        if env_bsp and os.path.isfile(env_bsp):
            spk_candidate = env_bsp

    try:
        if spk_candidate:
            _CTX = EphemerisContext.from_spk(spk_candidate, obscode_path=obscode_path)
        else:
            _CTX = EphemerisContext.analytical(obscode_path=obscode_path)
    except Exception:
        return 3
    return 0


def oorb_memfree() -> int:
    """Release cached ephemeris context (safe no-op if already released)."""
    global _CTX
    _CTX = None
    return 0


def _normalize_orbits(in_orbits: np.ndarray) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(in_orbits, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 12:
        raise ValueError(f"in_orbits must have shape (N, 12) or (12,), got {arr.shape}")
    return arr, was_1d


def _normalize_dates(in_date_ephems: np.ndarray) -> np.ndarray:
    arr = np.asarray(in_date_ephems, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"in_date_ephems must have shape (M, 2) or (2,), got {arr.shape}")
    return arr


def _scale_name(code: float) -> str:
    icode = int(round(float(code)))
    if icode not in _TIMESCALE_MAP:
        raise ValueError(f"unsupported timescale code: {icode}")
    return _TIMESCALE_MAP[icode]


def _elem_name(code: float) -> str:
    icode = int(round(float(code)))
    if icode not in _ELEM_TYPE_MAP:
        raise ValueError(f"unsupported element type code: {icode}")
    return _ELEM_TYPE_MAP[icode]


def _orbits_to_cartesian_ecl(orbits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a 12-column legacy orbit array to `(cart_ecl_nx6, epochs_tt_n)`."""
    n = orbits.shape[0]
    cart = np.empty((n, 6), dtype=np.float64)
    epochs_tt = np.empty(n, dtype=np.float64)

    for i in range(n):
        ts_name = _scale_name(orbits[i, 9])
        ep_tt = convert_epoch(float(orbits[i, 8]), ts_name, "TT")
        epochs_tt[i] = ep_tt
        etype = int(round(float(orbits[i, 7])))
        ename = _elem_name(etype)
        elems = orbits[i, 1:7].astype(np.float64, copy=True)
        # For cometary elements, convert Tp MJD from orbit timescale to TT
        if etype == 2 and ts_name != "TT":
            elems[5] = convert_epoch(float(elems[5]), ts_name, "TT")
        if etype == 1:
            cart[i] = elems
        else:
            cart[i] = transform_elements(
                elems.reshape(1, 6), ename, "cartesian", ep_tt, frame="ecliptic"
            )[0]
    return cart, epochs_tt


def oorb_element_transformation(
    in_orbits: np.ndarray,
    in_element_type: int,
) -> Tuple[np.ndarray, int]:
    """Transform 12-column orbit array to ``in_element_type`` (1=CART, 2=COM, 3=KEP, 4=DEL, 5=POI, 6=EQU)."""
    try:
        orbits, _ = _normalize_orbits(in_orbits)
        dst_code = int(round(float(in_element_type)))
        dst_name = _elem_name(dst_code)
    except Exception:
        return np.empty((0, 12), dtype=np.float64, order="F"), 58

    n = orbits.shape[0]
    out = np.empty((n, 12), dtype=np.float64, order="F")
    try:
        for i in range(n):
            ts_name = _scale_name(orbits[i, 9])
            ep_tt = convert_epoch(float(orbits[i, 8]), ts_name, "TT")
            src_code = int(round(float(orbits[i, 7])))
            src_name = _elem_name(src_code)
            elems = orbits[i, 1:7].astype(np.float64, copy=True)
            if src_code == 2 and ts_name != "TT":
                elems[5] = convert_epoch(float(elems[5]), ts_name, "TT")

            new_elems = transform_elements(
                elems.reshape(1, 6), src_name, dst_name, ep_tt, frame="ecliptic"
            )[0]
            if dst_code == 2 and ts_name != "TT":
                new_elems[5] = convert_epoch(float(new_elems[5]), "TT", ts_name)

            out[i, 0] = orbits[i, 0]
            out[i, 1:7] = new_elems
            out[i, 7] = float(dst_code)
            out[i, 8:12] = orbits[i, 8:12]
    except Exception:
        return out, 58
    return out, 0


def oorb_propagation(
    in_orbits: np.ndarray,
    in_epoch: np.ndarray,
    in_dynmodel: str = "N",
) -> Tuple[np.ndarray, int]:
    """Propagate 12-column orbit array to ``in_epoch = [mjd, timescale_code]``."""
    ctx = _ensure_ctx()
    try:
        orbits, _ = _normalize_orbits(in_orbits)
        ep_arr = np.asarray(in_epoch, dtype=np.float64).ravel()
        if ep_arr.size != 2:
            return np.empty((0, 12), dtype=np.float64, order="F"), 57
        to_mjd = float(ep_arr[0])
        to_ts_code = int(round(float(ep_arr[1])))
        to_ts_name = _scale_name(to_ts_code)
        to_ep_tt = convert_epoch(to_mjd, to_ts_name, "TT")
    except Exception:
        return np.empty((0, 12), dtype=np.float64, order="F"), 57

    n = orbits.shape[0]
    out = np.empty((n, 12), dtype=np.float64, order="F")
    try:
        cart_in, epochs_tt = _orbits_to_cartesian_ecl(orbits)
        cart_out, _ = propagate_batch(
            cart_in,
            epochs_tt,
            to_ep_tt,
            dyn_model=in_dynmodel,
            integrator="ias15",
            relativity=True,
            with_stm=False,
            frame="ecliptic",
            ctx=ctx,
        )
        for i in range(n):
            etype = int(round(float(orbits[i, 7])))
            ename = _elem_name(etype)
            if etype == 1:
                new_elems = cart_out[i]
            else:
                new_elems = transform_elements(
                    cart_out[i : i + 1], "cartesian", ename, to_ep_tt, frame="ecliptic"
                )[0]
                if etype == 2 and to_ts_name != "TT":
                    new_elems[5] = convert_epoch(float(new_elems[5]), "TT", to_ts_name)
            out[i, 0] = orbits[i, 0]
            out[i, 1:7] = new_elems
            out[i, 7] = orbits[i, 7]
            out[i, 8] = to_mjd
            out[i, 9] = float(to_ts_code)
            out[i, 10] = orbits[i, 10]
            out[i, 11] = orbits[i, 11]
    except Exception:
        return out, 40
    return out, 0


def oorb_observer(
    in_date_ephems: np.ndarray,
    in_obscode: str,
) -> Tuple[np.ndarray, int]:
    """Return heliocentric J2000 Ecliptic observer positions ``[mjd, x, y, z]`` (AU)."""
    ctx = _ensure_ctx()
    try:
        dates = _normalize_dates(in_date_ephems)
    except Exception:
        return np.empty((0, 4), dtype=np.float64, order="F"), 35

    m = dates.shape[0]
    out = np.empty((m, 4), dtype=np.float64, order="F")
    try:
        for j in range(m):
            mjd_in = float(dates[j, 0])
            ts_name = _scale_name(dates[j, 1])
            st = ctx.observer_state(str(in_obscode).strip(), mjd_in, timescale=ts_name, frame="ecliptic")
            out[j, 0] = mjd_in
            out[j, 1:4] = st[:3]
    except Exception:
        return out, 36
    return out, 0


def _true_anomaly_deg_from_cart(cart_ecl_6: np.ndarray) -> float:
    """Compute osculating true anomaly in degrees [0, 360) for elliptic orbits, else -99.0."""
    r = cart_ecl_6[:3]
    v = cart_ecl_6[3:6]
    rmag = float(np.linalg.norm(r))
    if rmag <= 0.0:
        return -99.0
    mu = 2.959122082855911e-4  # GM_SUN (AU^3/day^2)
    h = np.cross(r, v)
    e_vec = np.cross(v, h) / mu - r / rmag
    e = float(np.linalg.norm(e_vec))
    if e >= 1.0:
        return -99.0
    if e < 1e-12:
        return 0.0
    cos_nu = float(np.clip(np.dot(e_vec, r) / (e * rmag), -1.0, 1.0))
    nu = float(np.arccos(cos_nu))
    if float(np.dot(r, v)) < 0.0:
        nu = 2.0 * np.pi - nu
    return float((nu * _RAD_TO_DEG) % 360.0)


def _eq_to_ecl(v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector from J2000 Equatorial to J2000 Ecliptic (+obliquity about X)."""
    return np.array(
        [
            v[0],
            _COS_EPS * v[1] + _SIN_EPS * v[2],
            -_SIN_EPS * v[1] + _COS_EPS * v[2],
        ],
        dtype=np.float64,
    )


def _ecl_to_eq(v: np.ndarray) -> np.ndarray:
    """Rotate 3-vector from J2000 Ecliptic to J2000 Equatorial (-obliquity about X)."""
    return np.array(
        [
            v[0],
            _COS_EPS * v[1] - _SIN_EPS * v[2],
            _SIN_EPS * v[1] + _COS_EPS * v[2],
        ],
        dtype=np.float64,
    )


def _lon_lat_deg(v: np.ndarray) -> Tuple[float, float]:
    lon = float(np.arctan2(v[1], v[0]) % (2.0 * np.pi)) * _RAD_TO_DEG
    rho = float(np.hypot(v[0], v[1]))
    lat = float(np.arctan2(v[2], rho)) * _RAD_TO_DEG
    return lon, lat


def _wrap_pm180(deg: float) -> float:
    return float(((deg + 180.0) % 360.0) - 180.0)


def _altitude_deg(geoc_obs_eq: np.ndarray, target_vec_eq: np.ndarray) -> float:
    g_norm = float(np.linalg.norm(geoc_obs_eq))
    t_norm = float(np.linalg.norm(target_vec_eq))
    if g_norm <= 0.0 or t_norm <= 0.0:
        return 0.0
    cross_norm = float(np.linalg.norm(np.cross(geoc_obs_eq, target_vec_eq)))
    dot_val = float(np.dot(geoc_obs_eq, target_vec_eq))
    return float((0.5 * np.pi - np.arctan2(cross_norm, dot_val)) * _RAD_TO_DEG)


def oorb_ephemeris_basic(
    in_orbits: np.ndarray,
    in_obscode: str,
    in_date_ephems: np.ndarray,
    in_dynmodel: str = "N",
) -> Tuple[np.ndarray, int]:
    """Compute basic topocentric ephemerides with exact 11-column legacy layout."""
    ctx = _ensure_ctx()
    try:
        orbits, _ = _normalize_orbits(in_orbits)
        dates = _normalize_dates(in_date_ephems)
    except Exception:
        return np.empty((0, 0, 11), dtype=np.float64, order="F"), 35

    n = orbits.shape[0]
    m = dates.shape[0]
    out = np.empty((n, m, 11), dtype=np.float64, order="F")
    try:
        obs_epochs_tt = np.array(
            [convert_epoch(float(dates[j, 0]), _scale_name(dates[j, 1]), "TT") for j in range(m)],
            dtype=np.float64,
        )
        cart_in, state_epochs_tt = _orbits_to_cartesian_ecl(orbits)
        eph = ephemeris_full_batch(
            cart_in,
            state_epochs_tt,
            orbits[:, 10],
            orbits[:, 11],
            obs_epochs_tt,
            str(in_obscode).strip(),
            dyn_model=in_dynmodel,
            integrator="ias15",
            frame="ecliptic",
            ctx=ctx,
        )
        obj_states = eph["target_state_ecl"]
        for i in range(n):
            for j in range(m):
                out[i, j, 0] = dates[j, 0]
                out[i, j, 1] = eph["ra_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 2] = eph["dec_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 3] = eph["dra_dt_rad_day"][i, j] * _RAD_TO_DEG
                out[i, j, 4] = eph["ddec_dt_rad_day"][i, j] * _RAD_TO_DEG
                out[i, j, 5] = eph["phase_angle_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 6] = eph["solar_elongation_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 7] = eph["r_helio_au"][i, j]
                out[i, j, 8] = eph["delta_au"][i, j]
                out[i, j, 9] = eph["v_mag"][i, j]
                out[i, j, 10] = _true_anomaly_deg_from_cart(obj_states[i, j])
    except Exception:
        return out, 40
    return out, 0


def oorb_ephemeris_full(
    in_orbits: np.ndarray,
    in_obscode: str,
    in_date_ephems: np.ndarray,
    in_dynmodel: str = "N",
) -> Tuple[np.ndarray, int]:
    """Compute full topocentric ephemerides with exact 34-column legacy layout."""
    ctx = _ensure_ctx()
    try:
        orbits, _ = _normalize_orbits(in_orbits)
        dates = _normalize_dates(in_date_ephems)
    except Exception:
        return np.empty((0, 0, 34), dtype=np.float64, order="F"), 35

    n = orbits.shape[0]
    m = dates.shape[0]
    out = np.empty((n, m, 34), dtype=np.float64, order="F")
    obscode = str(in_obscode).strip()

    try:
        obs_epochs_tt = np.array(
            [convert_epoch(float(dates[j, 0]), _scale_name(dates[j, 1]), "TT") for j in range(m)],
            dtype=np.float64,
        )
        cart_in, state_epochs_tt = _orbits_to_cartesian_ecl(orbits)
        eph = ephemeris_full_batch(
            cart_in,
            state_epochs_tt,
            orbits[:, 10],
            orbits[:, 11],
            obs_epochs_tt,
            obscode,
            dyn_model=in_dynmodel,
            integrator="ias15",
            frame="ecliptic",
            ctx=ctx,
        )

        obj_states_ecl = eph["target_state_ecl"]
        obs_pos_ecl = eph["observer_pos_ecl"]

        # Precompute per-epoch Earth/Moon/geocentric observer vectors
        geoc_obs_eq = np.empty((m, 3), dtype=np.float64)
        obs_pos_eq = np.empty((m, 3), dtype=np.float64)
        obs_sun_eq = np.empty((m, 3), dtype=np.float64)
        obs_moon_eq = np.empty((m, 3), dtype=np.float64)
        opp_lon_deg = np.empty(m, dtype=np.float64)
        opp_lat_deg = np.empty(m, dtype=np.float64)
        solar_alt_deg = np.empty(m, dtype=np.float64)
        lunar_alt_deg = np.empty(m, dtype=np.float64)
        lunar_phase_arr = np.empty(m, dtype=np.float64)

        for j in range(m):
            ep_tt = float(obs_epochs_tt[j])
            g_obs = ctx.geocentric_observer_state(obscode, ep_tt, timescale="TT", frame="equatorial")[:3]
            geoc_obs_eq[j] = g_obs
            o_eq = _ecl_to_eq(obs_pos_ecl[j])
            obs_pos_eq[j] = o_eq
            obs_sun_eq[j] = -o_eq
            moon_eq = ctx.body_state("Moon", ep_tt, timescale="TT", frame="equatorial")[:3]
            o_moon = moon_eq - o_eq
            obs_moon_eq[j] = o_moon

            opp_lon_deg[j], opp_lat_deg[j] = _lon_lat_deg(obs_pos_ecl[j])
            solar_alt_deg[j] = _altitude_deg(g_obs, obs_sun_eq[j])
            lunar_alt_deg[j] = _altitude_deg(g_obs, o_moon)

            denom = float(np.linalg.norm(o_eq) * np.linalg.norm(o_moon))
            cos_lp = float(np.clip(np.dot(o_moon, -o_eq) / denom, -1.0, 1.0)) if denom > 0.0 else 0.0
            lunar_phase_arr[j] = 0.5 * (1.0 - cos_lp)

        for i in range(n):
            for j in range(m):
                ra_deg = eph["ra_rad"][i, j] * _RAD_TO_DEG
                dec_deg = eph["dec_rad"][i, j] * _RAD_TO_DEG
                dra_deg = eph["dra_dt_rad_day"][i, j] * _RAD_TO_DEG
                ddec_deg = eph["ddec_dt_rad_day"][i, j] * _RAD_TO_DEG
                pa_deg = float((np.arctan2(dra_deg, ddec_deg) % (2.0 * np.pi)) * _RAD_TO_DEG)

                obj_ecl = obj_states_ecl[i, j]
                rel_ecl = obj_ecl[:3] - obs_pos_ecl[j]
                rel_eq = _ecl_to_eq(rel_ecl)

                tlon, tlat = _lon_lat_deg(rel_ecl)
                toclon = _wrap_pm180(tlon - opp_lon_deg[j])
                toclat = tlat - opp_lat_deg[j]

                hlon, hlat = _lon_lat_deg(obj_ecl[:3])
                hoclon = _wrap_pm180(hlon - opp_lon_deg[j])
                hoclat = hlat - opp_lat_deg[j]

                obj_alt = _altitude_deg(geoc_obs_eq[j], rel_eq)
                cross_lm = float(np.linalg.norm(np.cross(rel_eq, obs_moon_eq[j])))
                dot_lm = float(np.dot(rel_eq, obs_moon_eq[j]))
                lunar_elong = float(np.arctan2(cross_lm, dot_lm) * _RAD_TO_DEG)

                out[i, j, 0] = dates[j, 0]
                out[i, j, 1] = ra_deg
                out[i, j, 2] = dec_deg
                out[i, j, 3] = dra_deg
                out[i, j, 4] = ddec_deg
                out[i, j, 5] = eph["phase_angle_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 6] = eph["solar_elongation_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 7] = eph["r_helio_au"][i, j]
                out[i, j, 8] = eph["delta_au"][i, j]
                out[i, j, 9] = eph["v_mag"][i, j]
                out[i, j, 10] = pa_deg
                out[i, j, 11] = tlon
                out[i, j, 12] = tlat
                out[i, j, 13] = toclon
                out[i, j, 14] = toclat
                out[i, j, 15] = hlon
                out[i, j, 16] = hlat
                out[i, j, 17] = hoclon
                out[i, j, 18] = hoclat
                out[i, j, 19] = obj_alt
                out[i, j, 20] = solar_alt_deg[j]
                out[i, j, 21] = lunar_alt_deg[j]
                out[i, j, 22] = lunar_phase_arr[j]
                out[i, j, 23] = lunar_elong
                out[i, j, 24:30] = obj_ecl
                out[i, j, 30:33] = obs_pos_ecl[j]
                out[i, j, 33] = _true_anomaly_deg_from_cart(obj_ecl)
    except Exception:
        return out, 40
    return out, 0


def oorb_ephemeris_covariance(
    in_orbits: np.ndarray,
    in_covariances: np.ndarray,
    in_obscode: str,
    in_date_ephems: np.ndarray,
    in_dynmodel: str = "N",
) -> Tuple[np.ndarray, int]:
    """Compute topocentric ephemerides and 1-sigma sky-plane uncertainty ellipses (14 columns)."""
    ctx = _ensure_ctx()
    try:
        orbits, _ = _normalize_orbits(in_orbits)
        dates = _normalize_dates(in_date_ephems)
        covs_in = np.asarray(in_covariances, dtype=np.float64)
        if covs_in.ndim == 2 and covs_in.shape == (6, 6):
            covs_in = covs_in.reshape(1, 6, 6)
        if covs_in.ndim != 3 or covs_in.shape != (orbits.shape[0], 6, 6):
            return np.empty((0, 0, 14), dtype=np.float64, order="F"), 34
    except Exception:
        return np.empty((0, 0, 14), dtype=np.float64, order="F"), 35

    n = orbits.shape[0]
    m = dates.shape[0]
    out = np.empty((n, m, 14), dtype=np.float64, order="F")
    try:
        obs_epochs_tt = np.array(
            [convert_epoch(float(dates[j, 0]), _scale_name(dates[j, 1]), "TT") for j in range(m)],
            dtype=np.float64,
        )
        cart_in, state_epochs_tt = _orbits_to_cartesian_ecl(orbits)

        # Transform each input covariance from its element parameterization to Cartesian Ecliptic
        covs_cart = np.empty((n, 6, 6), dtype=np.float64)
        for i in range(n):
            etype = int(round(float(orbits[i, 7])))
            if etype == 1:
                covs_cart[i] = covs_in[i]
            else:
                ename = _elem_name(etype)
                ts_name = _scale_name(orbits[i, 9])
                elems = orbits[i, 1:7].astype(np.float64, copy=True)
                if etype == 2 and ts_name != "TT":
                    elems[5] = convert_epoch(float(elems[5]), ts_name, "TT")
                jac = jacobian_elements(elems, ename, "cartesian", float(state_epochs_tt[i]))
                covs_cart[i] = jac @ covs_in[i] @ jac.T

        res = ephemeris_covariance_batch(
            cart_in,
            covs_cart,
            state_epochs_tt,
            orbits[:, 10],
            orbits[:, 11],
            obs_epochs_tt,
            str(in_obscode).strip(),
            dyn_model=in_dynmodel,
            frame="ecliptic",
            ctx=ctx,
        )

        for i in range(n):
            for j in range(m):
                out[i, j, 0] = res["delta_au"][i, j]
                out[i, j, 1] = res["ra_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 2] = res["dec_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 3] = res["v_mag"][i, j]
                out[i, j, 4] = dates[j, 0]
                out[i, j, 5] = dates[j, 1]
                out[i, j, 6] = res["dra_dt_rad_day"][i, j] * _RAD_TO_DEG
                out[i, j, 7] = res["ddec_dt_rad_day"][i, j] * _RAD_TO_DEG
                out[i, j, 8] = res["phase_angle_rad"][i, j] * _RAD_TO_DEG
                out[i, j, 9] = res["sigma_ra_cos_dec_rad"][i, j] * _RAD_TO_ARCSEC
                out[i, j, 10] = res["sigma_dec_rad"][i, j] * _RAD_TO_ARCSEC
                out[i, j, 11] = res["semi_major_rad"][i, j] * _RAD_TO_ARCMIN
                out[i, j, 12] = res["semi_minor_rad"][i, j] * _RAD_TO_ARCMIN
                out[i, j, 13] = res["pos_angle_rad"][i, j] * _RAD_TO_DEG
    except Exception:
        return out, 38
    return out, 0


# Expose `pyoorb.pyoorb.*` matching legacy f2py nested module layout.
pyoorb = sys.modules[__name__]

__all__ = [
    "element_types",
    "timescales",
    "oorb_init",
    "oorb_memfree",
    "oorb_element_transformation",
    "oorb_propagation",
    "oorb_observer",
    "oorb_ephemeris_basic",
    "oorb_ephemeris_full",
    "oorb_ephemeris_covariance",
    "pyoorb",
]
