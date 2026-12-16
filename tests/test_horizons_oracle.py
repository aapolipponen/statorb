"""Live NASA JPL Horizons + official JPL DE440s SPK validation tests.

Verifies statorb's clean-room SPK DAF reader, IAS15/Bulirsch-Stoer N-body
propagators (with 1PN GR and Earth J2 oblateness), and barycentric light-time
ephemerides directly against JPL Horizons ground-truth state vectors and
extra-precision astrometric ICRF RA/Dec across 6 canonical Solar System regimes.

Requires `statorb/data/de440s.bsp` (32 MB, downloaded from NAIF); skips cleanly
in CI environments where the binary SPK kernel is not present.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import statorb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SPK_PATH = DATA_DIR / "de440s.bsp"
TRUTH_PATH = DATA_DIR / "horizons_truth.json"
OBSCODE_PATH = ROOT.parent / "data" / "OBSCODE.dat"

AU_KM = 149_597_870.7


@pytest.mark.skipif(
    not SPK_PATH.exists() or not TRUTH_PATH.exists(),
    reason="Requires data/de440s.bsp (NAIF) and data/horizons_truth.json",
)
def test_jpl_horizons_de440s_six_canonical_bodies() -> None:
    truth = json.loads(TRUTH_PATH.read_text())
    obscode = str(OBSCODE_PATH) if OBSCODE_PATH.exists() else None
    ctx = statorb.EphemerisContext.from_spk(str(SPK_PATH), obscode)
    assert ctx.is_spk

    # (label, integrator, max_dr_km, max_sky_mas)
    # Note: Apophis 2029 uses BS here for fast CI (<60 ms) and also matches IAS15 to 1 m.
    # 1I/'Oumuamua has famous Micheli et al. (2018) non-grav A1 (~8,664 km over 30d).
    tolerances = {
        "1_Ceres": ("ias15", 0.10, 0.10),
        "433_Eros": ("ias15", 1.00, 1.00),
        "99942_Apophis_2029": ("bs", 0.50, 15.0),
        "1P_Halley": ("ias15", 0.25, 0.05),
        "2008_KV42_Drac": ("ias15", 0.05, 0.05),
        "1I_Oumuamua": ("ias15", 10_000.0, 5_000.0),
    }

    for label, (integ, max_dr_km, max_sky_mas) in tolerances.items():
        entry = truth[label]
        v0 = entry["vectors_helio_icrf"][0]
        v1 = entry["vectors_helio_icrf"][-1]
        t0_tt = statorb.convert_epoch(v0["mjd_tdb"], "TDB", "TT")
        t1_tt = statorb.convert_epoch(v1["mjd_tdb"], "TDB", "TT")

        s0 = np.array([v0["pos_au"] + v0["vel_au_day"]], dtype=np.float64)
        s1_true = np.array(v1["pos_au"] + v1["vel_au_day"], dtype=np.float64)

        prop, _ = statorb.propagate_batch(
            s0,
            np.array([t0_tt]),
            t1_tt,
            dyn_model="N",
            integrator=integ,
            relativity=True,
            frame="equatorial",
            ctx=ctx,
        )
        dr_km = float(np.linalg.norm(prop[0, :3] - s1_true[:3])) * AU_KM
        assert dr_km < max_dr_km, f"{label}: |dr|={dr_km:.4f} km >= {max_dr_km} km"

        obs_last = entry["observer_icrf"][-1]["raw"]
        obs_tt = statorb.convert_epoch(float(obs_last[0]) - 2_400_000.5, "UTC", "TT")
        ra_true_deg = float(obs_last[3])
        dec_true_deg = float(obs_last[4])

        eph = statorb.ephemeris_batch(
            s0,
            np.array([t0_tt]),
            np.array([15.0]),
            np.array([0.15]),
            np.array([obs_tt]),
            entry["site"],
            dyn_model="N",
            integrator=integ,
            frame="equatorial",
            ctx=ctx,
        )
        ra_pred_deg = math.degrees(float(eph["ra_rad"][0, 0]))
        dec_pred_deg = math.degrees(float(eph["dec_rad"][0, 0]))
        dra = ((ra_pred_deg - ra_true_deg + 180.0) % 360.0 - 180.0) * math.cos(
            math.radians(dec_true_deg)
        )
        ddec = dec_pred_deg - dec_true_deg
        sky_mas = math.hypot(dra, ddec) * 3_600_000.0
        assert sky_mas < max_sky_mas, f"{label}: sky_err={sky_mas:.3f} mas >= {max_sky_mas} mas"
