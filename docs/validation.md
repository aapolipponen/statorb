# Verification & Validation (V&V) Protocol for `statorb`

This document specifies the reproducible Verification & Validation (V&V) methodology, quantitative accuracy budgets, statistical calibration tests, and performance benchmark protocols used to certify `statorb` for scientific publication and operational survey pipelines (Rubin/LSST, Gaia DR4, NEO Surveyor).

---

## 1. Verification Hierarchy

`statorb` separates **Verification** (*"are we solving the equations right?"*) from **Validation** (*"are we solving the right physical & statistical problem compared to independent reference systems?"*) across five tiers:

| Tier | Scope | Dependencies | Runs in CI? |
| :---: | :--- | :--- | :---: |
| **T1** | Mathematical invariants, round-trip element bijections, analytical vs. finite-difference Jacobians, symplectic STM identities, Stumpff/Kepler/Lambert residuals | Pure Rust (`cargo test`) | Yes (every PR) |
| **T2** | Closed-form dynamical benchmarks (energy & angular momentum conservation, 1PN GR perihelion precession, Yarkovsky secular drift, backward-forward time reversibility) | Pure Rust + built-in analytical ephemeris | Yes (every PR) |
| **T3** | External reference cross-validation against **JPL Horizons**, **ASSIST (REBOUND)**, and **legacy Fortran OpenOrb (`oorb`)** using JPL DE440 (`de440s.bsp`) | `de440s.bsp` + cached Horizons/ASSIST/OpenOrb reference fixtures | Yes (fixtures) / On-demand live |
| **T4** | Statistical & Bayesian posterior calibration (empirical credible-region coverage, Jeffreys-prior parameterization invariance, MCMC $`\hat{R}`$ / ESS diagnostics, synthetic asteroid mass recovery) | Deterministic ChaCha RNG (`cargo test` / `pytest`) | Yes (fast suite) / Nightly (full $N=1000$) |
| **T5** | Throughput & scaling benchmarks (IAS15 propagation, batch ephemerides, Rayon parallel Statistical Ranging scaling from 1 to $N$ cores) | Release build (`--release`) | On-demand / Release |

---

## 2. Quantitative Accuracy Targets

### 2.1 Core Astrodynamics & Coordinate Transforms (Tier 1)

| Test Case | Metric | Target Tolerance |
| :--- | :--- | :--- |
| All 6 element conversions (`CART` $`\leftrightarrow`$ `KEP` $`\leftrightarrow`$ `COM` $`\leftrightarrow`$ `EQU` $`\leftrightarrow`$ `DEL` $`\leftrightarrow`$ `POI`) | Round-trip relative position/velocity error (elliptic, near-circular $`e=10^{-8}`$, near-planar $`i=10^{-8}`$, parabolic $e=1$, hyperbolic $e=1.5$) | $`< 10^{-13}`$ |
| Frame rotations (`Ecliptic` $`\leftrightarrow`$ `Equatorial`) | Round-trip orthogonality $`\Vert \mathbf{R}^\top\mathbf{R} - \mathbf{I}\Vert _F`$ | $`< 10^{-15}`$ |
| Analytical $`6 \times 6`$ Jacobians ($`\mathbf{J}_{\text{cart/kep}}`$, $`\mathbf{J}_{\text{kep/cart}}`$, $`\mathbf{J}_{\text{cart/com}}`$, $`\mathbf{J}_{\text{com/cart}}`$) | Max relative discrepancy vs. 4th-order central finite differences; inverse product $`\Vert \mathbf{J}\mathbf{J}^{-1} - \mathbf{I}\Vert _\infty`$ | $`< 10^{-9}`$ (FD) / $`< 10^{-13}`$ (inverse) |
| Universal Kepler & Stumpff functions ($`z \in [-10^3, +10^3]`$, including $`\lvert z\rvert  < 10^{-8}`$) | Residual $`\lvert F(\chi)\rvert `$ and Lagrange identity $`\lvert f\dot{g} - \dot{f}g - 1\rvert `$ | $`< 10^{-14}`$ |
| Goodyear 2-body $`6 \times 6`$ STM | Symplectic error $`\Vert \mathbf{\Phi}^\top\mathbf{J}_6\mathbf{\Phi} - \mathbf{J}_6\Vert _\infty`$ and central-FD Jacobian agreement | $`< 10^{-13}`$ (sympl.) / $`< 10^{-8}`$ (FD) |
| Izzo Lambert & Gauss BVP solvers | Endpoint position recovery $`\Vert \mathbf{r}(t_2) - \mathbf{r}_2\Vert  / r_2`$ across $`\Delta\nu \in [10^{-4}, 2\pi - 10^{-4}]`$ (elliptic, hyperbolic, multi-rev) | $`< 10^{-12}`$ |
| Time scales (`UTC` $`\leftrightarrow`$ `TAI` $`\leftrightarrow`$ `TT` $`\leftrightarrow`$ `TDB`) | Exact leap-second & $`32.184\text{ s}`$ offsets; `TDB - TT` vs. IAU SOFA `iauDtdb` (1972–2050) | $`< 10^{-12}\text{ d}`$ (exact) / $`< 25\,\mu\text{s}`$ (`TDB`) |

### 2.2 Dynamics, Integrator & Variational Equations (Tier 2 & Tier 3)

| Benchmark | Reference | Integration Span | Target Accuracy |
| :--- | :--- | :--- | :--- |
| **2-body IAS15 energy & angular momentum conservation** ($e = 0.9$) | Exact analytical invariants | $`10^3`$ orbits | $`\lvert \Delta E / E_0\rvert  < 10^{-13}`$, $`\lvert \Delta h / h_0\rvert  < 10^{-14}`$ |
| **IAS15 time-reversibility** (forward $+T$, backward $-T$) | Initial state $`\mathbf{x}_0`$ | $`100\text{ yr}`$ (Main Belt & NEO) | $`\Vert \Delta\mathbf{r}\Vert  < 10^{-12}\text{ AU}`$ |
| **1PN GR perihelion precession** (Mercury & (1566) Icarus) | Analytical $`\Delta\varpi = \frac{6\pi\mu_\odot}{c^2 a(1-e^2)}`$ | $`100\text{ yr}`$ | Relative error $`< 10^{-5}`$ ($`< 0.5\text{ mas/century}`$) |
| **IAS15 N-body state vs. ASSIST (REBOUND)** (identical DE440 forces, 10 perturbers + 1PN GR) | ASSIST v1.x (DE440) | $`10\text{ yr}`$ (MBA) / $`10\text{ yr}`$ (Apophis incl. 2029 flyby) | $`< 10^{-11}\text{ AU}`$ (MBA) / $`< 10^{-9}\text{ AU}`$ (Apophis post-flyby) |
| **IAS15 N-body state vs. JPL Horizons** (DE440, excluding unmodeled asteroid perturbers) | JPL Horizons (DE440) | $`10\text{ yr}`$ (MBA & NEO) | $`< 10^{-7}\text{ AU}`$ (limited by JPL's 16 main-belt asteroid perturbers when omitted; $`< 10^{-10}\text{ AU}`$ when matched) |
| **IAS15 N-body state vs. legacy Fortran OpenOrb (`oorb`)** | Fortran `oorb` (DE440, matched perturbers) | $`10\text{ yr}`$ | $`< 10^{-10}\text{ AU}`$ |
| **IAS15 variational $`6 \times 6`$ STM** | Complex-step / 4th-order central finite difference of IAS15 flow; symplectic check (conservative forces) | $`5\text{ yr}`$ (incl. close approach) | Relative error $`< 10^{-8}`$; $`\Vert \mathbf{\Phi}^\top\mathbf{J}_6\mathbf{\Phi} - \mathbf{J}_6\Vert _\infty < 10^{-11}`$ |
| **Marsden non-gravitational $`(A_1, A_2, A_3)`$** | JPL Horizons (e.g., 101955 Bennu $`A_2`$, 67P) | $`10\text{ yr}`$ | $`< 10^{-9}\text{ AU}`$ (matched $`A_1, A_2, A_3`$ & $g(r)$) |

### 2.3 Topocentric & Spacecraft Ephemerides (Tier 3)

| Benchmark | Reference | Target Accuracy |
| :--- | :--- | :--- |
| **SPK/BSP Chebyshev planetary states** (`de440s.bsp`, all 10 perturbers + Sun) | NAIF CSPICE / `spiceypy` | Position $`< 10^{-14}\text{ AU}`$ ($`< 1.5\text{ mm}`$), Velocity $`< 10^{-15}\text{ AU/d}`$ |
| **Astrometric $`(\alpha, \delta)`$ from ground MPC observatories** (e.g., `568` Maunakea, `F51` Pan-STARRS, `X05` Rubin, `500` geocenter) | JPL Horizons astrometric RA/Dec | $`< 5\text{ mas}`$ (with IERS $`\Delta\text{UT1}`$ / precession-nutation) |
| **Astrometric $`(\alpha, \delta)`$ from spacecraft observer** (explicit heliocentric vector, e.g., Gaia L2) | JPL Horizons / Gaia DR3 astrometry | $`< 1\text{ mas}`$ (including solar GR deflection & light-time) |
| **Sky-plane $`2 \times 2`$ covariance ellipse** ($`\sigma_a, \sigma_b, \text{PA}`$) | Monte Carlo propagation of $`10^5`$ linear-regime Gaussian clones | Relative error $`< 10^{-4}`$ in $`\sigma_a, \sigma_b`$; $`< 0.01^\circ`$ in PA |
| **Drop-in `statorb.compat.pyoorb` parity** | Legacy `pyoorb` test suite (`python/pyoorb/test.py`) | 100% column/shape parity; $`< 1\text{ mas}`$ astrometric agreement (matched DE440) |

### 2.4 Orbit Determination & Inversion (Tier 3 & Tier 4)

| Benchmark | Criterion | Target |
| :--- | :--- | :--- |
| **Levenberg–Marquardt LSL (noise-free synthetic astrometry)** | Recovery of exact Cartesian state from perturbed initial guess | $`\Vert \Delta\mathbf{r}_0\Vert  < 10^{-11}\text{ AU}`$, RMS $`< 10^{-6}\text{ mas}`$ |
| **Correlated $`2 \times 2`$ Gaia/ADES LSL** | Exact agreement of $`\chi^2`$, $`\hat{\mathbf{x}}_0`$, and $`\mathbf{P} = (\mathbf{J}^\top\mathbf{W}\mathbf{J})^{-1}`$ with independent dense linear algebra reference | Relative error $`< 10^{-11}`$ |
| **Outlier rejection** (injected $`10\sigma`$ bad observations, 5% contamination) | True-positive outlier masking & clean orbit recovery | $`100\%`$ injected outliers masked; post-fit $`\chi^2_\nu \in [0.8, 1.2]`$ |
| **Statistical Ranging (MC, Auto, Stepwise, MCMC)** | Credible-region empirical coverage (Section 4) & cross-flavor posterior agreement (KS / Wasserstein distance) | Nominal coverage within $`95\%`$ binomial CI (Section 4) |
| **Jeffreys Prior Invariance** | Posterior quantiles of $(a, e, i)$ and sky-plane predictions when ranging in Cartesian vs. Keplerian vs. Cometary coordinates | Max CDF discrepancy (KS statistic) $< 0.02$ at $N=5000$ samples |
| **Adaptive MCMC Asteroid Mass Estimation** (AM, RAM, ASWAM, GASWAM) | Synthetic close-encounter recovery of perturber mass $`M_p`$ (e.g., (16) Psyche–test asteroid encounter) | Posterior mean within $`1\sigma`$ of true $`M_p`$; $`\hat{R} < 1.01`$; acceptance rate $`0.20\text{--}0.30`$ |

---

## 3. Canonical Solar System Reference Test Suite

The validation fixtures span six distinct dynamical regimes:

1. **(1) Ceres** (Main-Belt Asteroid, $`a \approx 2.77\text{ AU}, e \approx 0.08, i \approx 10.6^\circ`$) — baseline long-term N-body propagation and multi-apparition LSL.
2. **(99942) Apophis** (Aten PHA, $`a \approx 0.92\text{ AU}, e \approx 0.19`$) — deep planetary close approach (2029-04-13 Earth flyby at $`\sim 38{,}000\text{ km}`$), testing IAS15 adaptive step-size control, variational STM accuracy through extreme tidal gradients, and non-gravitational Yarkovsky sensitivity.
3. **(1566) Icarus** (Apollo NEO, $`a \approx 1.08\text{ AU}, e \approx 0.83, q \approx 0.19\text{ AU}`$) — high eccentricity and strong 1PN Schwarzschild relativistic perihelion advance ($`\sim 10.0''/\text{century}`$).
4. **1I/'Oumuamua / 2I/Borisov** (Hyperbolic interstellar objects, $`e \approx 1.20`$ and $`e \approx 3.36`$) — universal-variable 2-body propagation, Cometary elements, hyperbolic Izzo Lambert BVP, and non-gravitational accelerations.
5. **(134340) Pluto / outer TNO** ($`a \approx 39.5\text{ AU}, e \approx 0.25`$) — slow apparent sky motion, ultra-short-arc range degeneracy, and Bayesian Statistical Ranging posterior geometry.
6. **Synthetic Asteroid-Asteroid Close Encounter** (massive perturber $`M_p = 1.15 \times 10^{-11}\,M_\odot`$, encounter distance $`d_{\min} \approx 0.005\text{ AU}`$) — end-to-end validation of simultaneous multi-body integration and AM/RAM/ASWAM/GASWAM mass posterior recovery.

---

## 4. Statistical Credible-Region Coverage Calibration Methodology

Because `statorb`'s primary scientific differentiator is **non-Gaussian Bayesian orbit inversion**, verifying that posterior ensembles have calibrated frequentist coverage—not merely low best-fit $`\chi^2`$—is mandatory.

### 4.1 Simulation-Based Coverage Protocol

For each dynamical regime (short-arc NEO 1-day tracklet, 3-night MBA discovery arc, 10-day TNO arc) and each inversion algorithm (`ranging/mc`, `ranging/automatic`, `ranging/stepwise`, `ranging/mcmc`, `vov`, `vomcmc`, `least_squares`):

1. **Synthetic truth generation:** Draw $`N_{\text{sim}} = 500`$ (or $1000$ in nightly runs) true orbits $`\mathbf{P}^{(s)}_{\text{true}}`$ from a realistic population distribution and compute noise-free topocentric astrometry $`(\alpha_{i,\text{true}}, \delta_{i,\text{true}})`$ at realistic survey cadences (e.g., Rubin Observatory `X05` 2 detections/night over 1–3 nights).
2. **Noise injection:** Perturb each observation with known (uncorrelated or correlated $`2 \times 2`$) Gaussian astrometric noise $`\boldsymbol{\epsilon}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_i)`$.
3. **Posterior inversion:** Run the `statorb` inversion method using fixed deterministic RNG seeds to obtain weighted posterior samples $`\{(\mathbf{P}_k^{(s)}, w_k^{(s)})\}_{k=1}^{K}`$ (with $`\sum_k w_k^{(s)} = 1`$).
4. **Credible-region membership test:** For nominal credibility levels $`\gamma \in \{0.6827,\; 0.9545,\; 0.9973\}`$ ($`1\sigma, 2\sigma, 3\sigma`$):
   - **Joint 6D $`\Delta\chi^2`$ / HPD test:** Compute the weighted posterior probability mass of samples with posterior density higher than $`\mathbf{P}^{(s)}_{\text{true}}`$ (or $`\chi^2(\mathbf{P}_k^{(s)}) \le \chi^2(\mathbf{P}^{(s)}_{\text{true}})`$):
     $$
     u^{(s)} = \sum_{k :\, \chi^2_k \le \chi^2_{\text{true}}} w_k^{(s)}.
     $$
     Under exact posterior calibration, $`\{u^{(s)}\}_{s=1}^{N_{\text{sim}}} \sim \mathrm{Uniform}(0, 1)`$.
   - **1D marginal & ephemeris prediction test:** Check whether true semimajor axis $`a_{\text{true}}`$, true topocentric range $`\rho_{\text{true}}`$, and future blind-epoch sky position $`(\alpha_{\text{fut}}, \delta_{\text{fut}})`$ fall inside the empirical $`\gamma`$ credible interval / 2D sky-plane HPD contour.
5. **Pass criteria:**
   - Empirical coverage $`\hat{\gamma} = \frac{1}{N_{\text{sim}}} \sum_{s=1}^{N_{\text{sim}}} \mathbb{I}(u^{(s)} \le \gamma)`$ must lie within the $`95\%`$ Wilson binomial confidence interval around $`\gamma`$ (for $`N_{\text{sim}} = 500`$: $`\gamma = 0.683 \Rightarrow [0.640, 0.722]`$, $`\gamma = 0.954 \Rightarrow [0.932, 0.970]`$).
   - Two-sided Kolmogorov–Smirnov test of $`\{u^{(s)}\}`$ against $`\mathrm{Uniform}(0, 1)`$ must yield $p > 0.05$.
   - For MCMC methods (`ranging/mcmc`, `vomcmc`, `mass_estimation_mcmc`), multi-chain split $`\hat{R} < 1.01`$ and effective sample size $`\text{ESS} \ge 400`$ per parameter.

---

## 5. Running the Verification & Benchmark Suites

### 5.1 Rust Unit, Invariant & Integration Tests (Tiers 1–2 & Fast Tier 4)

```bash
# Run all workspace tests in release mode (recommended for IAS15 & MCMC speed)
cargo test --workspace --release

# Run tests for a specific crate
cargo test -p statorb-core --release
cargo test -p statorb-ephem --release
cargo test -p statorb-dynamics --release
cargo test -p statorb-io --release
cargo test -p statorb-inversion --release
```

### 5.2 Python API, `compat.pyoorb` & Calibration Suite

After installing `statorb` into your virtual environment (`maturin develop --release`):

```bash
# Run the full Python test suite (native API + pyoorb drop-in parity + I/O)
pytest -v

# Run only the pyoorb compatibility regression tests
pytest -v -k "pyoorb"

# Run the Bayesian credible-region coverage calibration suite
pytest -v -m "calibration"
```

### 5.3 External Reference Cross-Validation (Tier 3: JPL Horizons / ASSIST / Fortran OpenOrb)

Download JPL's compact DE440 ephemeris kernel (`de440s.bsp`, ~32 MB) from NASA NAIF and point `STATORB_DE440_BSP` to its path:

```bash
export STATORB_DE440_BSP=/path/to/de440s.bsp

# Compare SPK reader, IAS15 propagation, and topocentric ephemerides against cached Horizons/ASSIST/OpenOrb fixtures
cargo test --workspace --release -- --ignored de440
pytest -v -m "external_validation"
```

### 5.4 Performance & Scaling Benchmarks (Tier 5)

To profile single-core throughput and multi-core Rayon speedup for batch propagation, ephemeris generation, and Statistical Ranging:

```bash
# Rust criterion / release benchmarks
cargo bench --workspace

# Python end-to-end throughput & Rayon thread scaling (1, 2, 4, 8 threads)
RAYON_NUM_THREADS=1 pytest -v -m "benchmark" --benchmark-only
RAYON_NUM_THREADS=8 pytest -v -m "benchmark" --benchmark-only
```

**Expected reference scaling targets (modern 8-core x86_64 workstation, release build):**

| Workload | Target Throughput | Notes |
| :--- | :--- | :--- |
| Universal 2-body propagation (state only) | $`> 2 \times 10^6\text{ orbits/s/core}`$ | Pure Rust, zero heap allocations |
| IAS15 N-body propagation (10 perturbers + 1PN GR, 100 d arc) | $`> 3 \times 10^3\text{ orbits/s}`$ (8 cores) | Rayon parallelized across orbits |
| Statistical Ranging (`mc`, 2,000 accepted orbits, 2-body) | $`< 0.25\text{ s}`$ (8 cores) | Linear speedup up to physical core count |
| Statistical Ranging (`mcmc`, 2,000 orbits, IAS15 N-body) | $`< 3\text{ s}`$ (8 cores) | Multi-chain Rayon parallelization |
| Batch topocentric ephemerides ($`10^4`$ orbits $`\times`$ 10 epochs) | $`< 1\text{ s}`$ (8 cores) | GIL released throughout computation |

---

## 6. Measured Verification & Validation Results (`v0.1.0`)

Measured on a 13th Gen Intel Core i3-1315U (8 threads) using `de440s.bsp`, `cargo run --release -p statorb-inversion --example bench_suite`, `pytest -v tests/test_horizons_oracle.py`, and `cargo run --release -p statorb-inversion --example sbc_calibration`:

### 6.1 NASA JPL Horizons Oracle (`DE440s` + IAS15 + 1PN GR + Earth $`J_2`$ + Barycentric Light-Time)

| Object | Span (d) | `\|dr\|` vs. JPL (km) | Sky Error (mas) | `\|dDelta\|` (km) | IAS15 Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| (1) Ceres | 365.0 | **0.052** | **0.025** | 0.009 | 17.5 |
| (433) Eros | 365.0 | **0.644** | **0.674** | 0.611 | 10.3 |
| (99942) Apophis (Apr 2029 flyby) | 25.0 | **0.231** | **7.597** | 0.023 | 3028.9 |
| 1P/Halley ($e=0.967$, retro) | 365.0 | **0.135** | **0.003** | 0.118 | 11.9 |
| 2008 KV42 "Drac" ($`i=103.4^\circ`$) | 40.0 | **0.009** | **0.006** | 0.172 | 1.2 |
| 1I/'Oumuamua (gravity only) | 30.0 | 8663.8 | 4249.2 | 7692.7 | 1.9 |

### 6.2 Measured Release Throughput (`bench_suite`, 8 Rayon threads)

| Workload | Result |
| :--- | ---: |
| Batch 2-body propagation (10,000 orbits, 1 yr) | **1,543,764 orbits/s** (`0.006 s`) |
| Batch topocentric ephemerides (10,000 ephemerides) | **867,536 ephemerides/s** (`0.012 s`) |
| Batch N-body IAS15 propagation (500 orbits, 30 d) | **1,416 orbits/s** (`0.353 s`) |
| Parallel Statistical Ranging MC (100,096 trials) | **133,626 trials/s** (`0.749 s`) |
| IAS15 vs. Bulirsch–Stoer 1-yr N-body (20 orbits) | **`max \|dr\| = 1.524e-12 AU`** |
| IAS15 10-yr 2-body energy conservation (20 orbits) | **`max \|dE/E\| = 5.049e-16`** |

### 6.3 Simulation-Based Calibration (`sbc_calibration`, $N=200$, $K=400$, $`T=40{,}000`$, 70.4 s)

| Population (Prior) | $n$ | 50.0 % | 68.3 % | 90.0 % | 95.4 % | 99.7 % | KS $D$ ($p$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All (flat) | 200 | 66.5 | 75.0 | 92.0 | 98.0 | 99.5 | 0.310 (0.000) |
| All (Jeffreys) | 200 | 68.5 | 78.0 | 93.5 | 98.0 | 99.5 | 0.310 (0.000) |
| TNO (Jeffreys) | 74 | 52.7 | 66.2 | 89.2 | 98.6 | 100.0 | **0.047 (0.996)** |
| MBA (Jeffreys) | 64 | 78.1 | 85.9 | 96.9 | 98.4 | 98.4 | 0.406 (0.000) |
| NEO (Jeffreys) | 62 | 77.4 | 83.9 | 95.2 | 96.8 | 100.0 | 0.565 (0.000) |
