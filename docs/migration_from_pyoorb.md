# Migration Guide: Legacy `oorb` / `pyoorb` $`\to`$ `statorb`

This guide helps users and pipeline maintainers migrate from legacy Fortran **OpenOrb (`oorb`)** and its f2py wrapper (**`pyoorb`**) to **`statorb`**.

`statorb` offers two migration paths:

1. **Path A — Drop-In Compatibility Shim (1-line change):** Replace `import pyoorb` with `from statorb.compat import pyoorb` to keep existing `pyoorb` scripts, `sbpy` workflows, and Fortran-ordered NumPy arrays running immediately with zero rewrite.
2. **Path B — Native `statorb` API (recommended for new code & full features):** Move to typed, immutable, thread-safe Python objects with zero global state, full correlated astrometry (ADES/Gaia), and direct Python access to Statistical Ranging, Levenberg–Marquardt LSL, VoV, VOMCMC, and Adaptive MCMC mass estimation—capabilities that legacy `pyoorb` never exposed.

---

## 1. Key Architectural Differences at a Glance

| Aspect | Legacy `oorb` / `pyoorb` | `statorb` |
| :--- | :--- | :--- |
| **Environment setup** | Requires `OORB_DATA`, `OORB_CONF`, `LD_LIBRARY_PATH`, `de430.dat` binary | `pip install statorb`; optional JPL `.bsp` path or built-in analytical ephemeris |
| **Global state** | Mandatory `oorb_init()` / `oorb_memfree()` mutating Fortran globals | Zero global state; pass `Ephemeris` & `Propagator` instances explicitly |
| **Array memory layout** | Must pass `dtype=np.double, order="F"` 12-column opaque arrays | Typed `Orbit`, `Epoch`, `ObservationSet` objects (plus C-contiguous NumPy arrays) |
| **Thread safety & parallelism** | Not thread-safe (Fortran globals + GIL) | Fully thread-safe; Rayon multi-core parallelism with GIL released |
| **Error handling** | Integer return code `(result, err)` (`0` = ok, non-zero = opaque code) | Standard Python exceptions (`ValueError`, `RuntimeError`) in native API; `(result, err)` preserved in `compat.pyoorb` |
| **Timescale codes** | `1=UTC, 2=UT1, 3=TT, 4=TAI` (no `TDB`) | `UTC, UT1, TT, TAI, TDB` (code `5=TDB` also accepted) |
| **Element sets in Python** | `1=CART, 2=COM, 3=KEP` only | All 6: `1=CART, 2=COM, 3=KEP, 4=DEL, 5=POI, 6=EQU` |
| **Inversion in Python** | **Unavailable** (CLI only via `oorb --task=...`) | Native Python & Rust API for Ranging, LSL, VoV, VOMCMC, Mass MCMC, Linking |

---

## 2. Path A: Drop-In `pyoorb` Compatibility Shim

If you have existing scripts relying on `pyoorb.pyoorb.*`, change only the import line:

```python
# Legacy:
# import pyoorb as oo

# statorb drop-in replacement:
from statorb.compat import pyoorb as oo
```

### Supported `pyoorb` Functions in `statorb.compat.pyoorb`

| Legacy `pyoorb.pyoorb` Function | Status in `statorb.compat.pyoorb` | Notes |
| :--- | :---: | :--- |
| `oorb_init(ephemeris_fname="", error_verbosity=1)` | Supported | Accepts a JPL `.bsp` file path (or `""` to use `$STATORB_BSP` / analytical fallback). Legacy `.dat` names emit a clear hint pointing to `.bsp`. |
| `oorb_memfree()` | Supported | Safe no-op (Rust RAII handles memory automatically). |
| `oorb_element_transformation(in_orbits, in_element_type)` | Supported | Supports codes `1`–`6` (adds Delaunay, Poincaré, Equinoctial beyond legacy `1`–`3`). |
| `oorb_propagation(in_orbits, in_epoch, in_dynmodel)` | Supported | `'N'` uses IAS15 N-body; `'2'` uses universal-variable 2-body. Accepts both `'C'` and `'F'` array orders transparently. |
| `oorb_observer(in_date_ephems, in_obscode)` | Supported | Returns heliocentric observer states in J2000 Ecliptic (AU, AU/day). |
| `oorb_ephemeris_basic(in_orbits, in_obscode, in_date_ephems, in_dynmodel)` | Supported | Exact 11-column legacy output layout (indices `0..10`). |
| `oorb_ephemeris_full(in_orbits, in_obscode, in_date_ephems, in_dynmodel)` | Supported | Exact 34-column legacy output layout (indices `0..33`). |
| `oorb_ephemeris_covariance(in_orbits, in_covariances, in_obscode, in_date_ephems, in_dynmodel)` | Supported | Uses exact IAS15/Goodyear 6×6 STM and analytical sky-plane Jacobian. |

> **Important subtle improvement:** In legacy `pyoorb.oorb_propagation`, columns 10 and 11 (`H` and `G`) were silently zeroed out in the returned orbit array (see legacy `pyoorb/README.rst`). `statorb.compat.pyoorb` preserves `H` and `G` faithfully across propagation while keeping exact 12-column compatibility.

---

## 3. Path B: Side-by-Side Migration to the Native `statorb` API

### 3.1 Initialization & Ephemerides

**Legacy `pyoorb`:**
```python
import os
import pyoorb as oo

ephfile = os.path.join(os.getenv("OORB_DATA"), "de440.dat")
oo.pyoorb.oorb_init(ephfile)
```

**Native `statorb`:**
```python
import statorb

# Option 1: Direct JPL NAIF SPK/BSP file (no conversion needed)
eph = statorb.Ephemeris.from_bsp("/path/to/de440s.bsp")

# Option 2: Zero-dependency built-in analytical ephemeris
eph = statorb.Ephemeris.analytical()
```

### 3.2 Defining Orbits & Transforming Elements

**Legacy `pyoorb` (12-column Fortran-ordered array):**
```python
import numpy as np

# Columns: [id, a, e, i, Omega, omega, M, elem_type=3, mjd, timescale=1(UTC), H, G]
orbits = np.array([[
    0, 1.46905, 0.33435,
    np.deg2rad(14.3024), np.deg2rad(224.513),
    np.deg2rad(27.5419), np.deg2rad(324.697),
    3, 51544.5, 1, 12.5, 0.15,
]], dtype=np.double, order="F")

cart_orbits, err = oo.pyoorb.oorb_element_transformation(
    in_orbits=orbits,
    in_element_type=1,  # 1 = CART
)
if err != 0:
    raise RuntimeError(f"oorb error {err}")
```

**Native `statorb`:**
```python
import numpy as np
import statorb

orbit = statorb.Orbit.from_keplerian(
    id="0",
    epoch=statorb.Epoch.from_mjd(51544.5, scale="UTC"),
    a=1.46905,
    e=0.33435,
    i=np.deg2rad(14.3024),
    omega_node=np.deg2rad(224.513),
    arg_peri=np.deg2rad(27.5419),
    mean_anom=np.deg2rad(324.697),
    abs_mag_h=12.5,
    slope_g=0.15,
)

cart = orbit.to_cartesian(frame="ecliptic")       # CartesianElements(pos, vel, frame)
eq   = orbit.to_equinoctial()                      # Singularity-free (a, h, k, p, q, lambda)
J    = statorb.jacobian_cartesian_wrt_keplerian(orbit)  # Exact analytical 6x6 Jacobian
```

### 3.3 Orbit Propagation (2-Body & N-Body)

**Legacy `pyoorb`:**
```python
target_epoch = np.array([51232.23, 3], dtype=np.double, order="F")  # 3 = TT
prop_orbs, err = oo.pyoorb.oorb_propagation(
    in_orbits=orbits,
    in_epoch=target_epoch,
    in_dynmodel="N",
)
```

**Native `statorb`:**
```python
prop = statorb.Propagator.ias15(eph, relativity=True)
target = statorb.Epoch.from_mjd(51232.23, scale="TT")

# Single orbit
orb_out = prop.propagate(orbit, target)

# Batch of orbits (automatically Rayon-parallelized across all CPU cores)
orbs_out = prop.propagate_batch(orbit_list, target)

# With exact 6x6 State Transition Matrix
state_out, stm = prop.propagate_with_stm(orbit, target)
```

### 3.4 Topocentric Ephemerides & Sky-Plane Covariance

**Legacy `pyoorb`:**
```python
mjds = np.arange(51232.0, 51233.0, 1.0 / 24.0)
epochs = np.array(list(zip(mjds, [1] * len(mjds))), dtype=np.double, order="F")

eph_arr, err = oo.pyoorb.oorb_ephemeris_full(
    in_orbits=orbits,
    in_obscode="568",
    in_date_ephems=epochs,
    in_dynmodel="N",
)
ra_deg  = eph_arr[0, :, 1]
dec_deg = eph_arr[0, :, 2]
vmag    = eph_arr[0, :, 9]
```

**Native `statorb`:**
```python
epochs = [statorb.Epoch.from_mjd(m, scale="UTC") for m in mjds]

# Named fields — no magic column indices (radians internally; helpers for degrees)
points = statorb.ephemeris(
    orbit=orbit,
    epochs=epochs,
    observer="568",   # MPC observatory code OR ObserverState for spacecraft (Gaia/JWST)
    propagator=prop,
    ephemeris=eph,
)
ra_deg  = np.rad2deg([p.ra_rad for p in points])
dec_deg = np.rad2deg([p.dec_rad for p in points])
vmag    = np.array([p.v_mag for p in points])

# With 6x6 covariance -> 2x2 sky-plane ellipse (sigma_a, sigma_b, PA, correlation, 2x6 Jacobian)
cov_points = statorb.ephemeris_with_covariance(
    orbit=orbit,
    covariance=P0,
    epochs=epochs,
    observer="568",
    propagator=prop,
    ephemeris=eph,
)
```

### 3.5 Orbit Inversion: Legacy `oorb` CLI $`\to`$ Native `statorb` Python & CLI

Previously, statistical ranging, least-squares fitting, VoV, VOMCMC, and asteroid mass estimation required writing temporary text files, editing an `oorb.conf` INI file, and shelling out to the Fortran `oorb` binary. In `statorb`, every inversion task is a first-class Python function (and also available via the `statorb` CLI).

**Legacy CLI (`oorb --task=ranging` + `oorb.conf`):**
```bash
oorb --conf=oorb.conf --task=ranging --obs-in=obs.mpc --orb-out=ranged.orb
oorb --conf=oorb.conf --task=lsl --obs-in=obs.mpc --orb-in=ranged.orb --orb-out=fit.orb
```

**Native `statorb` (pure Python, in-memory, multi-core):**
```python
import statorb

eph  = statorb.Ephemeris.from_bsp("de440s.bsp")
prop = statorb.Propagator.ias15(eph, relativity=True)

obs = statorb.io.read_mpc80("obs.mpc")          # or read_ades("obs.psv")
obs = statorb.io.apply_veres2017_weights(obs)

# 1. Parallel Statistical Ranging
ensemble = statorb.ranging(obs, ephemeris=eph, method="automatic", n_samples=2000, dyn_model="N")

# 2. Correlated Levenberg-Marquardt differential correction (LSL)
fit = statorb.least_squares(obs, initial_orbit=ensemble.best_orbit(), propagator=prop, ephemeris=eph)

# 3. Volume of Variation (VoV) / VOMCMC around the nonlinear manifold
vov_ens = statorb.vov(obs, best_fit=fit, propagator=prop, ephemeris=eph, n_samples=1000)
```

---

## 4. Reference Mapping Tables

### 4.1 Legacy `pyoorb` 12-Column Orbit Array vs. `statorb.Orbit`

| Index | Legacy `pyoorb` Column | Units | `statorb.Orbit` Attribute |
| :---: | :--- | :--- | :--- |
| `0` | Orbit ID (numeric) | — | `orbit.id` (arbitrary `str`, e.g. `"2024 YR4"`) |
| `1..6` | Elements (`CART`, `COM`, or `KEP`) | AU, AU/d, rad, MJD | `orbit.elements` (typed enum; all 6 element sets) |
| `7` | Element type (`1=CART, 2=COM, 3=KEP`) | int | Encoded in `orbit.elements` (`ElementType` `1..6`) |
| `8` | Osculating epoch (MJD) | days | `orbit.epoch` (`Epoch`, lossless MJD TT internal) |
| `9` | Timescale (`1=UTC, 2=UT1, 3=TT, 4=TAI`) | int | `TimeScale` (`Utc=1, Ut1=2, Tt=3, Tai=4, Tdb=5`) |
| `10` | Absolute magnitude $H$ | mag | `orbit.abs_mag_h` |
| `11` | Photometric slope $G$ | — | `orbit.slope_g` |

### 4.2 Legacy `oorb --task=...` CLI Task Equivalence

| Legacy `oorb --task=` | `statorb` Python Function | `statorb` CLI Subcommand |
| :--- | :--- | :--- |
| `propagation` | `Propagator.propagate` / `propagate_batch` | `statorb propagate` |
| `ephemeris` | `statorb.ephemeris` / `ephemeris_with_covariance` | `statorb ephemeris` |
| `ranging` (`mc`, `stepwise-mc`, `mcmc`, `random-walk`) | `statorb.ranging(..., method=...)` | `statorb ranging` |
| `lsl` | `statorb.least_squares(...)` | `statorb fit` |
| `vov` / `vomcmc` | `statorb.vov(...)` / `statorb.vomcmc(...)` | `statorb vov` / `statorb vomcmc` |
| `covariance_sampling` | `statorb.covariance_sampling(...)` | `statorb sample-cov` |
| `observation_sampling` | `statorb.observation_sampling(...)` | `statorb sample-obs` |
| `mass_estimation_mcmc` | `statorb.estimate_mass_mcmc(..., algo="gaswam")` | `statorb mass-mcmc` |
| `classification` | `statorb.classify_orbit(...)` | `statorb classify` |
| `moid` / `tisserand_parameters` | `statorb.moid(...)` / `statorb.tisserand_parameter(...)` | `statorb moid` |
| `phasecurve` | `statorb.apparent_magnitude_hg` / `hg1g2` | `statorb phasecurve` |
| `2oorb` / `mpcorb` / `astorb` / `obs2des` | `statorb.io.read_*` / `write_*` (plus ADES!) | `statorb convert` |

---

## 5. Common Pitfalls & Checklist When Migrating

1. **Units in native `statorb` vs. `pyoorb`:**
   - Legacy `pyoorb` mixes **radians** for input orbital elements and **degrees** for ephemeris outputs (`RA`, `Dec`, rates).
   - Native `statorb` is **100% radians** internally across all structs (`EphemerisPoint.ra_rad`, `KeplerianElements.i`, etc.)—and `statorb.compat.pyoorb` automatically converts ephemeris outputs to degrees to match legacy `pyoorb`.
2. **Obliquity convention (IAU 1976 vs. IAU 2006):**
   - Legacy OpenOrb uses the IAU 1976 J2000 obliquity ($`\varepsilon_0 = 84{,}381.448''`$), which is `statorb`'s default (`OBLIQUITY_J2000_IAU1976`) for exact compatibility with legacy `.orb` files and `pyoorb` tests. The difference from IAU 2006 ($`\varepsilon_0 = 84{,}381.406''`$, exposed as `OBLIQUITY_J2000_IAU2006`) is $0.042''$ around the equinox axis.
3. **Ephemeris files (`.dat` $`\to`$ `.bsp`):**
   - Download standard NAIF JPL SPK kernels directly from NASA NAIF (e.g., `de440s.bsp`, ~32 MB covering 1849–2150 CE) instead of compiling Fortran `asc2eph` to produce `de430.dat`.
4. **Uncorrelated vs. correlated astrometry:**
   - If you previously discarded ADES `rmsCorr` values or flattened Gaia astrometry into MPC 80-column cards for legacy `oorb`, migrate your input files to **ADES PSV/XML** so `statorb.least_squares` and `statorb.ranging` exploit the full $`2 \times 2`$ $`(\alpha\cos\delta, \delta)`$ error covariance.
