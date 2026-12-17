"""Zero-dependency CLI for statorb (info, cite, convert, fetch, ranging, lsl, ephemeris)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

import statorb
from statorb import data as statorb_data


def _build_ctx(spk: str | None, obscode: str | None) -> statorb.EphemerisContext:
    obscode_path = obscode
    if obscode_path is None:
        oorb_data = os.getenv("OORB_DATA")
        if oorb_data:
            cand = os.path.join(oorb_data, "OBSCODE.dat")
            if os.path.isfile(cand):
                obscode_path = cand
    if spk:
        return statorb.EphemerisContext.from_spk(spk, obscode_path=obscode_path)
    return statorb.EphemerisContext.analytical(obscode_path=obscode_path)


def _read_observations(path: str, fmt: str | None = None) -> list[dict]:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    ext = (fmt or p.suffix.lstrip(".")).lower()
    if ext in ("mpc", "obs", "mpc80"):
        return statorb.parse_mpc80(text)
    if ext in ("psv", "ades", "ades_psv"):
        return statorb.parse_ades_psv(text)
    if ext in ("xml", "ades_xml"):
        return statorb.parse_ades_xml(text)
    if ext in ("csv", "gaia"):
        return statorb.parse_gaia_csv(text)
    # Fallback: try MPC80 then ADES PSV
    try:
        return statorb.parse_mpc80(text)
    except Exception:
        return statorb.parse_ades_psv(text)


def _cmd_info(args: argparse.Namespace) -> int:
    ctx = _build_ctx(args.spk, args.obscode)
    print(f"statorb {statorb.__version__}")
    print(f"Ephemeris backend: {'JPL SPK (' + args.spk + ')' if ctx.is_spk else 'Built-in Analytical'}")
    print(f"Observatories loaded: {ctx.observatory_count}")
    return 0


def _cmd_cite(_args: argparse.Namespace) -> int:
    statorb.cite(print_bibtex=True)
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    selected_any = any(
        [
            args.de440s,
            args.obscodes,
            args.eop,
            args.asteroids,
            args.biases,
            args.all,
        ]
    )
    want_de440s = args.all or args.de440s or not selected_any
    want_obscodes = args.all or args.obscodes or not selected_any
    want_eop = args.all or args.eop
    want_asteroids = args.all or args.asteroids
    want_biases = args.all or args.biases

    cache = Path(args.cache_dir).expanduser() if args.cache_dir else None
    results: dict[str, str] = {}

    if want_de440s:
        results["de440s"] = str(statorb_data.fetch_de440s(force=args.force, cache=cache))
    if want_obscodes:
        results["obscodes"] = str(statorb_data.fetch_obscodes(force=args.force, cache=cache))
    if want_eop:
        results["eop"] = str(statorb_data.fetch_iers_eop(force=args.force, cache=cache))
    if want_asteroids:
        results["asteroids"] = str(statorb_data.fetch_sb441_n16(force=args.force, cache=cache))
    if want_biases:
        results["biases"] = str(
            statorb_data.fetch_eggl2020_biases(force=args.force, cache=cache)
        )

    for key, path_str in results.items():
        print(f"{key}: {path_str}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    sets = _read_observations(args.input, args.from_format)
    if not sets:
        print("No observations found in input file.", file=sys.stderr)
        return 1
    out_fmt = args.to_format.lower()
    chunks = []
    for s in sets:
        if args.veres2017:
            s = statorb.apply_veres2017_weights(s)
        if out_fmt in ("mpc", "mpc80"):
            chunks.append(statorb.write_mpc80(s))
        elif out_fmt in ("psv", "ades", "ades_psv"):
            chunks.append(statorb.write_ades_psv(s))
        elif out_fmt in ("xml", "ades_xml"):
            chunks.append(statorb.write_ades_xml(s))
        else:
            print(f"Unsupported output format: {args.to_format}", file=sys.stderr)
            return 2
    output_text = "\n".join(chunks)
    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
    else:
        print(output_text)
    return 0


def _cmd_ranging(args: argparse.Namespace) -> int:
    ctx = _build_ctx(args.spk, args.obscode)
    sets = _read_observations(args.obs, args.format)
    if not sets:
        print("No observations found.", file=sys.stderr)
        return 1
    obs = sets[0]
    if args.veres2017:
        obs = statorb.apply_veres2017_weights(obs)

    ens = statorb.statistical_ranging(
        obs,
        target_epoch_mjd_tt=args.epoch,
        method=args.method,
        n_samples=args.n_samples,
        max_trials=args.max_trials,
        n_iterations=args.n_iterations,
        rho1_min=args.rho_min,
        rho1_max=args.rho_max,
        dchi2_max=args.dchi2_max,
        dyn_model=args.dyn_model,
        seed=args.seed,
        ctx=ctx,
    )
    k = ens["states"].shape[0]
    best_idx = int(np.argmin(ens["chi2"])) if k > 0 else 0
    summary = {
        "designation": obs["designation"],
        "epoch_mjd_tt": float(ens["epoch_mjd_tt"]),
        "n_samples": int(k),
        "n_trials": int(ens["n_trials"]),
        "acceptance_rate": float(ens["acceptance_rate"]),
        "best_chi2": float(ens["best_chi2"]),
        "best_state_ecl": ens["states"][best_idx].tolist() if k > 0 else [],
        "best_keplerian": ens["keplerian"][best_idx].tolist() if k > 0 else [],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_lsl(args: argparse.Namespace) -> int:
    ctx = _build_ctx(args.spk, args.obscode)
    sets = _read_observations(args.obs, args.format)
    if not sets:
        print("No observations found.", file=sys.stderr)
        return 1
    obs = sets[0]
    if args.veres2017:
        obs = statorb.apply_veres2017_weights(obs)

    if args.state:
        init_state = np.array([float(x) for x in args.state.split(",")], dtype=np.float64)
        epoch = args.epoch if args.epoch is not None else float(obs["epoch_mjd_tt"][0])
        frame = args.frame
    else:
        # Bootstrap initial orbit via quick statistical ranging
        ens = statorb.statistical_ranging(
            obs,
            method="automatic",
            n_samples=200,
            max_trials=50000,
            dyn_model="2",
            seed=args.seed,
            ctx=ctx,
        )
        best_idx = int(np.argmin(ens["chi2"]))
        init_state = ens["states"][best_idx]
        epoch = float(ens["epoch_mjd_tt"])
        frame = "ecliptic"

    fit = statorb.differential_correction(
        init_state,
        epoch,
        obs,
        dyn_model=args.dyn_model,
        integrator=args.integrator,
        frame=frame,
        outlier_rejection=not args.no_outlier_rejection,
        max_iterations=args.max_iterations,
        ctx=ctx,
    )
    summary = {
        "designation": obs["designation"],
        "epoch_mjd_tt": float(fit["epoch_mjd_tt"]),
        "frame": frame,
        "state": fit["state"].tolist(),
        "chi2": float(fit["chi2"]),
        "reduced_chi2": float(fit["reduced_chi2"]),
        "rms_arcsec": float(fit["rms_arcsec"]),
        "iterations": int(fit["iterations"]),
        "converged": bool(fit["converged"]),
        "active_count": int(np.sum(fit["active_mask"])),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ephemeris(args: argparse.Namespace) -> int:
    ctx = _build_ctx(args.spk, args.obscode)
    elems = np.array([float(x) for x in args.elements.split(",")], dtype=np.float64).reshape(1, 6)
    cart = statorb.transform_elements(elems, args.element_type, "cartesian", args.orbit_epoch, frame="ecliptic")
    if args.step and args.end:
        obs_epochs = np.arange(args.start, args.end + 0.5 * args.step, args.step, dtype=np.float64)
    else:
        obs_epochs = np.array([args.start], dtype=np.float64)

    eph = statorb.ephemeris_batch(
        cart,
        args.orbit_epoch,
        args.h_mag,
        args.g_slope,
        obs_epochs,
        args.site,
        dyn_model=args.dyn_model,
        integrator=args.integrator,
        frame="ecliptic",
        ctx=ctx,
    )
    rows = []
    for j, mjd in enumerate(obs_epochs):
        rows.append(
            {
                "epoch_mjd_tt": float(mjd),
                "ra_deg": float(np.rad2deg(eph["ra_rad"][0, j])),
                "dec_deg": float(np.rad2deg(eph["dec_rad"][0, j])),
                "delta_au": float(eph["delta_au"][0, j]),
                "r_helio_au": float(eph["r_helio_au"][0, j]),
                "v_mag": float(eph["v_mag"][0, j]),
            }
        )
    print(json.dumps(rows, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="statorb",
        description="statorb: Rust-accelerated statistical & Bayesian Solar System orbit determination",
    )
    parser.add_argument("--spk", default=None, help="Path to JPL NAIF SPK/BSP ephemeris file")
    parser.add_argument("--obscode", default=None, help="Path to MPC OBSCODE.dat file")

    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version and ephemeris/observatory status")
    p_info.set_defaults(func=_cmd_info)

    p_cite = sub.add_parser("cite", help="Print BibTeX citations for statorb and methods")
    p_cite.set_defaults(func=_cmd_cite)

    p_fetch = sub.add_parser(
        "fetch",
        help="Download and cache JPL SPK ephemerides, MPC observatories, EOP, and debiasing tables",
    )
    p_fetch.add_argument("--de440s", action="store_true", help="Fetch JPL DE440s planetary SPK kernel")
    p_fetch.add_argument("--obscodes", action="store_true", help="Fetch MPC observatory catalog (OBSCODE.dat)")
    p_fetch.add_argument("--eop", action="store_true", help="Fetch IERS Earth Orientation Parameters (finals2000A.all)")
    p_fetch.add_argument("--asteroids", action="store_true", help="Fetch JPL SB441-N16 massive asteroid SPK kernel")
    p_fetch.add_argument("--biases", action="store_true", help="Fetch Eggl et al. (2020) astrometric bias table")
    p_fetch.add_argument("--all", action="store_true", help="Fetch all kernels, catalogs, EOP, and debiasing tables")
    p_fetch.add_argument("--force", action="store_true", help="Re-download files even if already cached")
    p_fetch.add_argument("--cache-dir", default=None, help="Override cache directory path")
    p_fetch.set_defaults(func=_cmd_fetch)

    p_conv = sub.add_parser("convert", help="Convert astrometry between MPC80, ADES PSV, and ADES XML")
    p_conv.add_argument("input", help="Input astrometry file path")
    p_conv.add_argument("--from", dest="from_format", default=None, help="Input format (mpc80, psv, xml, gaia)")
    p_conv.add_argument("--to", dest="to_format", required=True, help="Output format (mpc80, psv, xml)")
    p_conv.add_argument("-o", "--output", default=None, help="Output file path (defaults to stdout)")
    p_conv.add_argument("--veres2017", action="store_true", help="Apply Veres et al. (2017) astrometric weights")
    p_conv.set_defaults(func=_cmd_convert)

    p_rng = sub.add_parser("ranging", help="Run parallel Statistical Orbital Ranging")
    p_rng.add_argument("obs", help="Input astrometry file")
    p_rng.add_argument("--format", default=None, help="Input format override")
    p_rng.add_argument("--method", default="automatic", help="mc, automatic, stepwise, mcmc, random_walk")
    p_rng.add_argument("--n-samples", type=int, default=500)
    p_rng.add_argument("--max-trials", type=int, default=100000)
    p_rng.add_argument("--n-iterations", type=int, default=3)
    p_rng.add_argument("--rho-min", type=float, default=0.05)
    p_rng.add_argument("--rho-max", type=float, default=100.0)
    p_rng.add_argument("--dchi2-max", type=float, default=30.0)
    p_rng.add_argument("--epoch", type=float, default=None, help="Target epoch (MJD TT)")
    p_rng.add_argument("--dyn-model", default="2", help="2 or N")
    p_rng.add_argument("--seed", type=int, default=42)
    p_rng.add_argument("--veres2017", action="store_true")
    p_rng.set_defaults(func=_cmd_ranging)

    p_lsl = sub.add_parser("lsl", help="Run Levenberg-Marquardt differential correction (LSL)")
    p_lsl.add_argument("obs", help="Input astrometry file")
    p_lsl.add_argument("--format", default=None)
    p_lsl.add_argument("--state", default=None, help="Initial 6D Cartesian state x,y,z,vx,vy,vz")
    p_lsl.add_argument("--epoch", type=float, default=None, help="Initial state epoch (MJD TT)")
    p_lsl.add_argument("--frame", default="ecliptic", help="Initial state frame (ecliptic or equatorial)")
    p_lsl.add_argument("--dyn-model", default="N", help="2 or N")
    p_lsl.add_argument("--integrator", default="ias15", help="ias15 or bulirsch-stoer")
    p_lsl.add_argument("--max-iterations", type=int, default=50)
    p_lsl.add_argument("--no-outlier-rejection", action="store_true")
    p_lsl.add_argument("--seed", type=int, default=42)
    p_lsl.add_argument("--veres2017", action="store_true")
    p_lsl.set_defaults(func=_cmd_lsl)

    p_eph = sub.add_parser("ephemeris", help="Generate topocentric ephemerides")
    p_eph.add_argument("--elements", required=True, help="6 comma-separated elements (AU, rad/AU/day)")
    p_eph.add_argument("--element-type", default="keplerian", help="cartesian, keplerian, cometary, etc.")
    p_eph.add_argument("--orbit-epoch", type=float, required=True, help="Orbit osculating epoch (MJD TT)")
    p_eph.add_argument("--start", type=float, required=True, help="Start ephemeris epoch (MJD TT)")
    p_eph.add_argument("--end", type=float, default=None, help="End ephemeris epoch (MJD TT)")
    p_eph.add_argument("--step", type=float, default=None, help="Epoch step (days)")
    p_eph.add_argument("--site", default="500", help="MPC observatory code")
    p_eph.add_argument("--h-mag", type=float, default=20.0)
    p_eph.add_argument("--g-slope", type=float, default=0.15)
    p_eph.add_argument("--dyn-model", default="N")
    p_eph.add_argument("--integrator", default="ias15")
    p_eph.set_defaults(func=_cmd_ephemeris)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
