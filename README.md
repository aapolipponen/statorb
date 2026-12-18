# `statorb` — Modern Statistical & Bayesian Solar System Orbit Determination

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/aapolipponen/statorb/blob/main/LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-orange.svg)](https://www.rust-lang.org)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org)

**`statorb`** is a clean-room, MIT-licensed Rust and Python library for high-precision Solar System orbit propagation, topocentric & spacecraft ephemerides, astrometric orbit fitting, and Bayesian/statistical orbital inversion.

Designed for the **Vera C. Rubin Observatory (LSST)**, **Gaia DR4**, and **NEO Surveyor** era, `statorb` pairs a 15th-order Gauss–Radau N-body integrator (**IAS15**), exact 1st-order variational STMs, and **2nd-order State Transition Tensors (STTs with Earth J₂)** with planetary radar (1PN Shapiro + Moyer 2003 proper-time clock corrections) & non-gravitational `(A₁, A₂, A₃)` estimation, Öpik/Valsecchi B-plane impact monitoring, HelioLinC3D tracklet linking, and the full family of Bayesian orbit determination algorithms—**Statistical Ranging**, **Volume of Variation (VoV)**, **Virtual Observation MCMC (VOMCMC)**, **Tempered Sequential Monte Carlo (exact log Z)**, **preconditioned HMC**, and **joint multi-perturber Gaia asteroid mass inversion**—all thread-safe, Rayon-parallelized, and exposed directly in Python with zero Fortran global state.

---

## Why `statorb`?

Legacy Fortran `oorb` / `pyoorb` established statistical ranging as the gold standard for short-arc and discovery-tracklet orbit determination, yet suffers from Fortran compiler fragility, global mutable module state, non-thread-safe wrappers, legacy JPL ASCII-to-binary ephemeris conversion steps, and an incomplete Python API (which never exposed ranging, LSL, VoV, or I/O). Conversely, modern N-body packages like **ASSIST** and **GRSS** excel at deterministic propagation and differential correction, but do not provide full non-Gaussian Bayesian orbital inversion ensembles.

`statorb` unifies both worlds in a single `pip`-installable Rust+Python package:

| Capability | **`statorb`** | Legacy `oorb` / `pyoorb` | `ASSIST` (REBOUND) | `GRSS` |
| :--- | :---: | :---: | :---: | :---: |
| **License** | **MIT** | GPL-3.0 | GPL-3.0 | BSD-3-Clause |
| **Core Language** | **Rust (2021) + PyO3** | Fortran 90 + f2py | C + ctypes | C++ + pybind11 |
| **Zero-Global-State / Thread-Safe** | **Yes (immutable structs)** | No (Fortran globals) | Per-simulation | Per-instance |
| **Native Multi-Core Parallelism** | **Rayon (GIL released)** | Single-threaded / MPI | External | OpenMP / External |
| **Planetary Ephemerides** | **Native JPL SPK/BSP (DE440/441) + analytical fallback** | Custom `de430.dat` binary | JPL binary (`linux_p1550p2650`) | SPICE / DE440 |
| **N-Body Integrator & Variational Tensors** | **IAS15 + Bulirsch–Stoer + 6×6 STM + 2nd-order STT (w/ Earth J₂)** | Bulirsch–Stoer / Radau15 | IAS15 + STM | IAS15 + STM |
| **1PN GR, IERS EOP & Non-Gravs (A₁, A₂, A₃)** | **Yes (Marsden & Yarkovsky 1/r² augmented STM + `finals2000A` EOP)** | Marsden only | Yes | Yes |
| **Planetary Radar Delay/Doppler (1PN Shapiro + GR clock)** | **Native (joint optical + radar `(6+k)` LM)** | No | External | Yes |
| **Öpik/Valsecchi B-Plane & Impact Probability** | **Linear 2D + 1D LOV + Ensemble + 2nd-order STT + Palermo/Torino** | Ranging only | No | B-plane |
| **Correlated 2×2 RA/Dec Astrometry (Gaia DR3/DR4 & ADES)** | **Native (w/ Klioner GR deflection)** | No (uncorrelated) | External | Yes |
| **ADES (PSV/XML), MPC-80, Gaia, MPCORB, AstOrb** | **Native Rust parsers + live MPC/JPL/Horizons/SPK fetchers** | MPC-80 / DES / `.orb` | External | ADES / MPC |
| **Vereš (2017) & Eggl (2020) HEALPix Debiasing** | **Built-in (`NSIDE=64` `bias.dat`)** | External | External | Built-in |
| **Survey-Scale Tracklet Linking** | **HelioLinC3D (spatial hash)** | Pairwise | No | No |
| **Bayesian Ensembles & Exact Evidence (log Z)** | **Statistical Ranging, VoV, VOMCMC, Tempered SMC (`log Z`), HMC** | Ranging / VoV (CLI) | No | No |
| **Joint Multi-Perturber Asteroid Mass Inversion** | **Schur-complement joint LM + parallel profiled RAM MCMC** | Single-perturber (CLI) | No | No |
| **Drop-in `pyoorb` Compatibility Shim** | **Yes (`statorb.compat.pyoorb`)** | Native | No | No |
| **Installation** | **`pip install statorb`** | Conda / gfortran + f2py | `pip install assist` | CMake / `pip` |

---

## Installation

### From Source (Rust toolchain + `maturin`)

Requires Rust (`>= 1.78`) and Python `>= 3.10`:

```bash
git clone https://github.com/aapolipponen/statorb.git
cd statorb
pip install maturin numpy
maturin develop --release
```

To run the Rust unit & integration test suite directly:

```bash
cargo test --workspace --exclude statorb-py --release
```

### Planetary Ephemerides (SPK/BSP & Analytical Fallback)

`statorb` reads standard JPL **NAIF SPK/BSP** binary files (DAF Type 2 & Type 3 Chebyshev segments, e.g. `de440.bsp`, `de440s.bsp`, `de441.bsp`, plus optional multi-SPK asteroid kernels such as `sb441-n16.bsp`) directly in pure Rust—no `spiceypy` or Fortran `asc2eph` conversion required:

```python
import statorb

# High-precision JPL DE440 SPK ephemeris (sub-mas accuracy)
ctx = statorb.EphemerisContext.from_spk("/path/to/de440s.bsp")

# Multi-SPK context with 16 massive asteroid perturbers & IERS EOP
ctx_full = statorb.EphemerisContext.from_spk(
    ["/path/to/de440s.bsp", "/path/to/sb441-n16.bsp"],
    obscode_path="/path/to/OBSCODE.dat",
    eop_path="/path/to/finals2000A.all",
    include_asteroids=True,
)

# Or fetch & cache DE440s, OBSCODE.dat, IERS EOP, and Eggl 2020 biases automatically:
ctx_auto = statorb.default_context(auto_fetch=True)

# Zero-dependency built-in analytical fallback (ideal for tests & CI)
ctx_fast = statorb.EphemerisContext.analytical()
```

---

## Quickstart

### 1. Orbit Propagation & 6×6 Covariance Transport (2-Body & IAS15 N-Body)

```python
import numpy as np
import statorb

# Convert Keplerian elements [a, e, i, Omega, omega, M] (AU, rad) to J2000 Ecliptic Cartesian
epoch0 = 60000.0  # MJD TT
kep = np.array([[
    0.92243824, 0.19119530, np.deg2rad(3.3313695),
    np.deg2rad(204.4460289), np.deg2rad(126.4018795), np.deg2rad(215.5412),
]])
state0 = statorb.transform_elements(kep, "keplerian", "cartesian", epoch0)

# Configure ephemeris context (use from_spk("de440s.bsp") for ephemeris-grade precision)
ctx = statorb.EphemerisContext.analytical()

# Propagate with IAS15 (1PN GR + Earth J2) and compute exact 6x6 Cartesian STM
target_mjd_tt = 62240.0
state1, stm = statorb.propagate_batch(
    state0,
    epoch0,
    target_mjd_tt,
    dyn_model="N",
    integrator="ias15",
    relativity=True,
    with_stm=True,
    ctx=ctx,
)

# Transport 6x6 Cartesian covariance: P1 = Phi @ P0 @ Phi.T
P0 = np.diag([1e-12, 1e-12, 1e-12, 1e-16, 1e-16, 1e-16])
P1 = stm[0] @ P0 @ stm[0].T
```

### 2. Topocentric Ephemerides & Sky-Plane Uncertainty Ellipses

Includes iterative barycentric light-time correction, stellar aberration, solar 1PN gravitational light deflection, topocentric observatory parallax (built-in major survey codes or full MPC `OBSCODE.dat`), explicit spacecraft observer states (e.g. Gaia / JWST / NEO Surveyor), and exact 2×2 sky-plane covariance projection:

```python
epochs_tt = 60100.0 + np.arange(10, dtype=np.float64)

# Compute topocentric ephemeris + 1-sigma sky-plane uncertainty ellipse from Rubin Observatory (X05)
eph = statorb.ephemeris_covariance_batch(
    state0,
    P0.reshape(1, 6, 6),
    epoch0,
    19.7,              # absolute magnitude H
    0.15,              # slope parameter G
    epochs_tt,
    "X05",             # MPC observatory code
    dyn_model="N",
    integrator="ias15",
    ctx=ctx,
)

for j, mjd in enumerate(epochs_tt):
    print(
        f"MJD={mjd:.1f}  "
        f"RA={np.rad2deg(eph['ra_rad'][0, j]):.6f} deg  "
        f"Dec={np.rad2deg(eph['dec_rad'][0, j]):+.6f} deg  "
        f"V={eph['v_mag'][0, j]:.2f}  "
        f"1-sigma=({np.rad2deg(eph['semi_major_rad'][0, j])*3600:.3f}\", "
        f"{np.rad2deg(eph['semi_minor_rad'][0, j])*3600:.3f}\", "
        f"PA={np.rad2deg(eph['pos_angle_rad'][0, j]):.1f} deg)"
    )
```

### 3. ADES / MPC Astrometry I/O, Debiasing & Weighting

```python
# Parse ADES (PSV or XML), MPC 80-column, or Gaia DR3/DR4 astrometry (or fetch live!)
obs = statorb.ObservationSet.from_mpc80_file("tests/fixtures/K08K42V_lsl.mpc")[0]
# Live fetch: obs = statorb.fetch_observations("99942")
# Live radar: radar = statorb.fetch_radar_observations("101955")

# Apply Eggl et al. (2020) HEALPix debiasing and Vereš et al. (2017) survey weighting
bias_path = statorb.fetch_eggl2020_biases()
obs_dict = statorb.apply_veres2017_weights(
    statorb.apply_eggl2020_debiasing_file(obs.to_dict(), str(bias_path))
)
print(f"{obs.designation}: {len(obs)} obs over {obs.arc_days:.2f} d")
```

### 4. Parallel Bayesian Statistical Ranging (Short-Arc & Discovery Tracklets)

Compute full non-Gaussian posterior orbit ensembles across all CPU cores with Rayon (Python GIL released):

```python
# Automatic / Monte Carlo / Stepwise / MCMC Statistical Ranging
ens = statorb.OrbitEnsemble.from_dict(
    statorb.statistical_ranging(
        obs_dict,
        method="automatic",      # "mc" | "automatic" | "stepwise" | "mcmc" | "random_walk"
        n_samples=2000,
        use_jeffreys_prior=True,
        dyn_model="2",           # "2" (2-body universal variables) or "N" (IAS15)
        seed=42,                 # deterministic ChaCha RNG for reproducible science
        ctx=ctx,
    )
)

print(f"Accepted {len(ens)} orbits (best chi2={ens.best_chi2:.2f}, rate={ens.acceptance_rate:.1%})")
print("95% credible interval for inclination (deg):", np.rad2deg(ens.credible_interval("i", level=0.95)))
```

### 5. Levenberg–Marquardt Differential Correction (LSL) with Correlated Astrometry

Handles full 2×2 `(α cos δ, δ)` covariance blocks (essential for Gaia DR3/DR4 and ADES `rmsRA`/`rmsDec`/`rmsCorr`) plus iterative σ-clipping outlier rejection:

```python
fit = statorb.FitResult.from_dict(
    statorb.differential_correction(
        ens.best_orbit(),
        ens.epoch_mjd_tt,
        obs_dict,
        dyn_model="N",
        integrator="ias15",
        frame="ecliptic",
        outlier_rejection=True,
        outlier_sigma=3.0,
        max_iterations=25,
        ctx=ctx,
    )
)

print(f"Converged={fit.converged} in {fit.iterations} iters | RMS={fit.rms_arcsec:.3f}\" | red_chi2={fit.reduced_chi2:.3f}")
```

### 6. Planetary Defense, Non-Grav/Radar Fitting, HelioLinC3D & Joint Gaia Masses (v0.2)

```python
# 2nd-order State Transition Tensor (STT) + Park-Scheeres nonlinear covariance transport
stt = statorb.propagate_with_stt(state0[0], epoch0, target_mjd_tt, relativity=True, ctx=ctx)
moments = statorb.transport_gaussian_stt(stt["state"], stt["stm"], stt["stt"], P0)

# Öpik/Valsecchi B-plane encounters, resonant return circles, LOV & ensemble impact probability
encounters = statorb.find_bplane_encounters(state0[0], epoch0, target_mjd_tt, body="Earth", cov0=P0, ctx=ctx)
lov = statorb.lov_impact_probability(state0[0], P0, epoch0, target_mjd_tt, body="Earth", abs_mag_h=19.7, ctx=ctx)

# Joint optical + planetary radar + non-gravitational (A1, A2, A3) differential correction
ext_fit = statorb.differential_correction_extended(
    state0[0], epoch0, obs_dict, radar_obs=radar,
    fit_a2=True, non_grav_model="yarkovsky", ctx=ctx,
)

# Survey-scale HelioLinC3D tracklet linking, Tempered SMC (with log Z), and joint Gaia masses
clusters = statorb.heliolinc_link_tracklets(tracklets, r_grid_au=[2.0, 2.5, 3.0], ctx=ctx)
smc = statorb.smc_orbit_inversion(ens.to_dict(), obs_dict, n_particles=256, ctx=ctx)
masses = statorb.estimate_joint_asteroid_masses(perturbers, test_datasets, run_mcmc=True, ctx=ctx)
```

### 7. Drop-In `pyoorb` Compatibility Shim (Zero-Rewrite Migration)

Existing pipelines (including `sbpy`, `sorcha`, and Rubin/LSST scripts) can switch to `statorb` with a **one-line import change**:

```python
# Before:
# import pyoorb as oo

# After:
from statorb.compat import pyoorb as oo
import numpy as np

oo.pyoorb.oorb_init()  # accepts optional .bsp path or uses built-in/configured ephemeris

orbits = np.array([[
    0, 1.46905, 0.33435,
    np.deg2rad(14.3024), np.deg2rad(224.513),
    np.deg2rad(27.5419), np.deg2rad(324.697),
    3, 51544.5, 1, 12.5, 0.15,
]], dtype=np.double, order="F")

epochs = np.array([[51232.0, 1], [51233.0, 1]], dtype=np.double, order="F")
eph_out, err = oo.pyoorb.oorb_ephemeris_full(
    in_orbits=orbits,
    in_obscode="568",
    in_date_ephems=epochs,
    in_dynmodel="N",
)
```

See [docs/migration_from_pyoorb.md](https://github.com/aapolipponen/statorb/blob/main/docs/migration_from_pyoorb.md) for the complete column-by-column and CLI task mapping.

---

## Architecture

`statorb` is organized as a modular Cargo workspace of 6 cohesive Rust crates wrapped by a thin, ergonomic Python package:

| Crate / Package | Responsibility |
| :--- | :--- |
| **`statorb-core`** | IAU 2012 / JPL DE440 constants; lossless `Epoch` & time-scale conversions (`UTC`, `UT1`, `TAI`, `TT`, `TDB`); J2000 Ecliptic ↔ ICRF Equatorial rotations; all 6 orbital element parameterizations (`Cartesian`, `Cometary`, `Keplerian`, `Delaunay`, `Poincare`, `Equinoctial`) with exact 6×6 analytical Jacobians; forward-mode AD (`Dual<N>`, `Jet2<N>`); fixed-size `Vec3`/`Vec6`/`Mat3`/`Mat6` linear algebra; MOID, Tisserand, orbit classification, and `H–G` / `H–G₁–G₂` phase curves. |
| **`statorb-ephem`** | Pure-Rust NAIF SPK/BSP (DAF Type 2 & 3) binary ephemeris reader plus built-in analytical planetary ephemerides; IERS `finals2000A` EOP (`UT1-UTC` + polar motion); MPC observatory catalog & Earth rotation (GMST/ERA); spacecraft observer vectors; iterative light-time, relativistic aberration, Klioner solar GR deflection, and sky-plane 2×2 covariance projection. |
| **`statorb-dynamics`** | Stumpff universal-variable 2-body propagator with exact Goodyear STM; 15th-order Gauss–Radau (**IAS15**) & Bulirsch–Stoer adaptive N-body integrators with 42-component STM, 30-equation augmented non-grav STM, and 168-component **2nd-order STT** (including Earth J₂ & 1PN GR); Marsden & Yarkovsky `1/r²` non-gravs; and impact-stopping close-approach detection. |
| **`statorb-io`** | Zero-copy parsers and writers for ADES (PSV & XML), MPC 80-column, Gaia DR3/DR4 (`gaiadr4.sso_observation` geocentric & correlated columns), DES, MPCORB, AstOrb, and OpenOrb `.orb`; built-in Vereš et al. (2017) weighting and full Eggl et al. (2020) `NSIDE=64` HEALPix star-catalog debiasing. |
| **`statorb-inversion`** | Two-point BVP solvers (Izzo Lambert & Gauss); correlated optical + planetary radar (1PN Shapiro & Moyer 2003 GR clock corrections) + `(A₁, A₂, A₃)` Levenberg–Marquardt differential correction with batch outlier rejection; Öpik/Valsecchi B-plane, LOV/ensemble impact probability, Palermo/Torino scales; HelioLinC3D tracklet linking; Rayon-parallel Statistical Ranging, VoV, VOMCMC, Tempered SMC (exact `log Z`), preconditioned HMC, and joint multi-perturber Schur-complement + RAM MCMC asteroid mass inversion. |
| **`statorb-py` + `python/statorb`** | PyO3 native extension (`statorb._statorb`), NumPy zero-copy array bindings, zero-dependency cached kernel/MPC/radar/Horizons fetcher (`statorb.data`), Typer CLI (`statorb`), and the drop-in `statorb.compat.pyoorb` shim. |

---

## Documentation

- **[Mathematical & Algorithmic Reference (`docs/mathematics.md`)](https://github.com/aapolipponen/statorb/blob/main/docs/mathematics.md)** — Complete, self-contained LaTeX derivation of every reference frame, time scale, element Jacobian, propagator, relativistic ephemeris term, BVP solver, correlated least-squares estimator, Bayesian ranging prior, VoV/VOMCMC, and adaptive MCMC mass estimation algorithm.
- **[Migration Guide from Legacy `oorb` & `pyoorb` (`docs/migration_from_pyoorb.md`)](https://github.com/aapolipponen/statorb/blob/main/docs/migration_from_pyoorb.md)** — Side-by-side transition from `pyoorb` arrays and legacy `oorb --task=...` invocations to both the 1-line compatibility shim and the native `statorb` API.
- **[Verification & Validation Protocol (`docs/validation.md`)](https://github.com/aapolipponen/statorb/blob/main/docs/validation.md)** — Quantitative accuracy targets against JPL Horizons, ASSIST, and Fortran OpenOrb; Bayesian credible-region coverage calibration methodology; and reproducible benchmark instructions.

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](https://github.com/aapolipponen/statorb/blob/main/CITATION.cff). If you use `statorb` in published research, please cite `statorb` together with the foundational methodological papers relevant to the algorithms you employ:

```bibtex
@software{lipponen2026statorb,
  author       = {Lipponen, Aapo},
  title        = {{statorb: Modern Statistical \& Bayesian Solar System Orbit Determination}},
  year         = {2026},
  version      = {0.2.1},
  license      = {MIT}
}

@article{granvik2009openorb,
  author       = {Granvik, Mikael and Virtanen, Jenni and Oszkiewicz, Dagmara and Muinonen, Karri},
  title        = {{OpenOrb: Open-source asteroid orbit computation software including statistical ranging}},
  journal      = {Meteoritics \& Planetary Science},
  year         = {2009},
  volume       = {44},
  number       = {12},
  pages        = {1853--1861},
  doi          = {10.1111/j.1945-5100.2009.tb01994.x}
}

@article{virtanen2001ranging,
  author       = {Virtanen, Jenni and Muinonen, Karri and Bowell, Edward},
  title        = {{Statistical Ranging of Asteroid Orbits}},
  journal      = {Icarus},
  year         = {2001},
  volume       = {154},
  number       = {2},
  pages        = {412--431},
  doi          = {10.1006/icar.2001.6592}
}

@article{muinonen2001collision,
  author       = {Muinonen, Karri and Virtanen, Jenni and Bowell, Edward},
  title        = {{Collision Probability for Earth-Crossing Asteroids Using Orbital Ranging}},
  journal      = {Celestial Mechanics and Dynamical Astronomy},
  year         = {2001},
  volume       = {81},
  number       = {1--2},
  pages        = {93--101},
  doi          = {10.1023/A:1013318615568}
}

@article{muinonen2006vov,
  author       = {Muinonen, Karri and Virtanen, Jenni and Granvik, Mikael and Laakso, Teemu},
  title        = {{Asteroid orbits using phase-space volumes of variation}},
  journal      = {Monthly Notices of the Royal Astronomical Society},
  year         = {2006},
  volume       = {368},
  number       = {2},
  pages        = {809--818},
  doi          = {10.1111/j.1365-2966.2006.10168.x}
}

@article{muinonen2010hg1g2,
  author       = {Muinonen, Karri and Belskaya, Irina N. and Cellino, Alberto and Delb{\`o}, Marco and Levasseur-Regourd, Anny-Chantal and Penttil{\"a}, Antti and Tedesco, Edward F.},
  title        = {{A three-parameter magnitude phase function for asteroids}},
  journal      = {Icarus},
  year         = {2010},
  volume       = {209},
  number       = {2},
  pages        = {542--555},
  doi          = {10.1016/j.icarus.2010.04.003}
}

@article{siltala2020mass,
  author       = {Siltala, Lauri and Granvik, Mikael},
  title        = {{Asteroid mass estimation with the robust adaptive Metropolis algorithm}},
  journal      = {Astronomy \& Astrophysics},
  year         = {2020},
  volume       = {633},
  pages        = {A46},
  doi          = {10.1051/0004-6361/201935608}
}

@article{rein2015ias15,
  author       = {Rein, Hanno and Spiegel, David S.},
  title        = {{IAS15: a fast, adaptive, high-order integrator for gravitational dynamics, accurate to machine precision over a billion orbits}},
  journal      = {Monthly Notices of the Royal Astronomical Society},
  year         = {2015},
  volume       = {446},
  number       = {2},
  pages        = {1424--1437},
  doi          = {10.1093/mnras/stu2164}
}
```

When citing specific extensions implemented in `statorb`, also consider Oszkiewicz et al. (2009, *MAPS* 44, 1897, doi:`10.1111/j.1945-5100.2009.tb01999.x`) for MCMC ranging, Muinonen et al. (2012, *PSS* 73, 15) for VOMCMC, Izzo (2015, *CeMDA* 121, 1) for Lambert's problem, Vereš et al. (2017, *Icarus* 296, 139) for astrometric error weighting, and Eggl et al. (2020, *Icarus* 339, 113596) for Gaia-era star-catalog debiasing.

---

## License

`statorb` is a clean-room implementation released under the **MIT License**.
