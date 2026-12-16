# Mathematical & Algorithmic Reference for `statorb`

This document provides the complete, self-contained mathematical specification of every reference frame, time scale, orbital parameterization, dynamical propagator, astrometric observation model, deterministic estimator, and Bayesian statistical inversion method implemented in `statorb`.

---

## Table of Contents

1. [Units, Constants, Reference Frames, and Time Scales](#1-units-constants-reference-frames-and-time-scales)
2. [Orbital Element Parameterizations & Analytical $`6 \times 6`$ Jacobians](#2-orbital-element-parameterizations--analytical-6-times-6-jacobians)
3. [Universal-Variable Two-Body Propagation & Goodyear STM](#3-universal-variable-two-body-propagation--goodyear-stm)
4. [N-Body Equations of Motion, IAS15 & Variational Equations](#4-n-body-equations-of-motion-ias15--variational-equations)
5. [Relativistic Topocentric Ephemerides & Sky-Plane Covariance Projection](#5-relativistic-topocentric-ephemerides--sky-plane-covariance-projection)
6. [Two-Point Boundary Value Problem (BVP) Solvers](#6-two-point-boundary-value-problem-bvp-solvers)
7. [Weighted Nonlinear Least Squares (Correlated Levenberg–Marquardt)](#7-weighted-nonlinear-least-squares-correlated-levenbergmarquardt)
8. [Bayesian Statistical Ranging & Jeffreys Prior](#8-bayesian-statistical-ranging--jeffreys-prior)
9. [Volume of Variation (VoV), VOMCMC, Adaptive MCMC Mass Estimation & Linking](#9-volume-of-variation-vov-vomcmc-adaptive-mcmc-mass-estimation--linking)

---

## 1. Units, Constants, Reference Frames, and Time Scales

### 1.1 Canonical Internal Units & Fundamental Constants

All internal state vectors, integrations, and Jacobians in `statorb` use canonical astrodynamics units:

- **Length:** Astronomical Unit ($`\text{AU} = 149{,}597{,}870{,}700\text{ m}`$, exact IAU 2012 definition)
- **Time:** Julian Day ($`1\text{ d} = 86{,}400\text{ s}`$, exact)
- **Angles:** Radians ($`\text{rad}`$)

Key physical constants defined in `statorb-core::constants`:

| Symbol | Constant | Value | Units |
| :--- | :--- | :--- | :--- |
| $c$ | Speed of light | $`299{,}792.458\text{ km/s} = 173.14463267424034`$ | $`\text{AU/d}`$ |
| $k$ | Gaussian gravitational constant | $0.01720209895$ | $`\text{rad/d}`$ |
| $`\mu_\odot`$ | Standard solar GM ($`k^2`$) | $`2.959122082855911 \times 10^{-4}`$ | $`\text{AU}^3/\text{d}^2`$ |
| $`\mu_{\odot,\text{DE440}}`$ | JPL DE440 solar GM | $`2.9591220828411956 \times 10^{-4}`$ | $`\text{AU}^3/\text{d}^2`$ |
| $`\varepsilon_0`$ | J2000.0 mean obliquity (IAU 1976 / OpenOrb default) | $`84{,}381.448'' = 23.439291111^\circ`$ | $`\text{rad}`$ |
| $`\varepsilon_{0,\text{IAU2006}}`$ | J2000.0 mean obliquity (IAU 2006 / DE440) | $`84{,}381.406'' = 23.439279444^\circ`$ | $`\text{rad}`$ |
| $`R_\oplus`$ | WGS84 Earth equatorial radius | $`6{,}378.137\text{ km}`$ | $`\text{km}`$ |
| $`f_\oplus`$ | WGS84 Earth flattening | $1 / 298.257223563$ | — |

Planetary and lunar gravitational parameters $`\mu_j = GM_j`$ follow JPL DE440 (Mercury through Pluto, Earth, Moon, and Earth–Moon Barycenter).

### 1.2 Coordinate Reference Frames

`statorb` operates in two inertial J2000.0 right-handed Cartesian frames:

1. **ICRF / J2000 Equatorial (`Frame::Equatorial`)**: Fundamental plane is the mean equator of J2000.0; $+x$ points toward the J2000.0 vernal equinox. Used for JPL SPK/BSP ephemerides, astrometric $`(\alpha, \delta)`$, and observer vectors.
2. **J2000 Mean Ecliptic (`Frame::Ecliptic`)**: Fundamental plane is the mean ecliptic of J2000.0; $+x$ coincides with the J2000.0 vernal equinox. Used as the standard frame for Keplerian, Cometary, Equinoctial, Delaunay, and Poincaré orbital elements.

The exact orthogonal frame transformations are rotations about the shared $+x$ axis by the J2000.0 obliquity $`\varepsilon_0`$:

$$
\mathbf{r}_{\text{eq}} = \mathbf{R}_x(-\varepsilon_0)\,\mathbf{r}_{\text{ecl}}, \qquad \mathbf{r}_{\text{ecl}} = \mathbf{R}_x(+\varepsilon_0)\,\mathbf{r}_{\text{eq}},
$$

where

$$
\mathbf{R}_x(\theta) = \begin{pmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & \sin\theta \\ 0 & -\sin\theta & \cos\theta \end{pmatrix}.
$$

Because $`\mathbf{R}_x(\pm\varepsilon_0)`$ is constant in time, velocities transform identically: $`\mathbf{v}_{\text{eq}} = \mathbf{R}_x(-\varepsilon_0)\mathbf{v}_{\text{ecl}}`$.

### 1.3 Astronomical Time Scales

`statorb` stores every `Epoch` internally as a single **Modified Julian Date in Terrestrial Time** ($`\text{MJD}_{\text{TT}} = \text{JD}_{\text{TT}} - 2{,}400{,}000.5`$, with J2000.0 at $`\text{MJD}_{\text{TT}} = 51{,}544.5`$), eliminating scale-mixing bugs across propagation and astrometric reduction. Conversions among the five supported scales (`UTC`, `UT1`, `TT`, `TAI`, `TDB`) follow IAU/IERS conventions:

$$
\text{TAI} = \text{UTC} + \Delta \text{AT}(\text{UTC}),
$$

$$
\text{TT} = \text{TAI} + 32.184\text{ s},
$$

$$
\text{UT1} = \text{UTC} + \Delta \text{UT1} \quad (|\Delta \text{UT1}| < 0.9\text{ s},\text{ refined via IERS EOP when supplied}),
$$

where $`\Delta \text{AT}(\text{UTC})`$ is the piecewise-constant IERS Bulletin C leap-second table ($`10\text{ s}`$ on 1972-01-01 through $`37\text{ s}`$ from 2017-01-01 onward).

The relativistic coordinate time difference $`\text{TDB} - \text{TT}`$ uses the Fairhead & Bretagnon (1990) / IAU SOFA series (accurate to $`\sim 20\,\mu\text{s}`$ across millennia):

$$
\text{TDB} - \text{TT} = 0.001657\,\sin g + 0.000014\,\sin(2g)\quad [\text{s}],
$$

where $`T = (\text{MJD}_{\text{TT}} - 51{,}544.5)/36{,}525`$ is Julian centuries since J2000.0 and the Earth's mean anomaly is

$$
g = \left(357.53^\circ + 35{,}999.05029^\circ\,T\right)\frac{\pi}{180}.
$$

Inversion $`\text{TDB} \to \text{TT}`$ converges to machine precision in a single fixed-point iteration $`\text{TT} = \text{TDB} - (\text{TDB}-\text{TT})(\text{TDB})`$.

---

## 2. Orbital Element Parameterizations & Analytical $`6 \times 6`$ Jacobians

Let $`\mathbf{x} = (\mathbf{r}, \mathbf{v})^\top \in \mathbb{R}^6`$ denote the heliocentric Cartesian state in J2000 Ecliptic coordinates with gravitational parameter $`\mu`$. Define specific angular momentum $`\mathbf{h} = \mathbf{r} \times \mathbf{v}`$ ($`h = \|\mathbf{h}\|`$), node vector $`\mathbf{n} = \hat{\mathbf{z}} \times \mathbf{h}`$, eccentricity vector $`\mathbf{e} = \frac{1}{\mu}\left[(v^2 - \frac{\mu}{r})\mathbf{r} - (\mathbf{r}\cdot\mathbf{v})\mathbf{v}\right]`$, and specific mechanical energy $`\mathcal{E} = \frac{v^2}{2} - \frac{\mu}{r} = -\frac{\mu}{2a}`$.

### 2.1 The Six Parameterizations

| Code | Element Set | Vector $`\mathbf{p} \in \mathbb{R}^6`$ | Validity / Singularity Behavior |
| :---: | :--- | :--- | :--- |
| 1 | **Cartesian** | $`(x, y, z, \dot{x}, \dot{y}, \dot{z})`$ | Universally nonsingular ($r > 0$) |
| 2 | **Cometary** | $`(q, e, i, \Omega, \omega, T_p)`$ | Valid for elliptic ($e<1$), parabolic ($e=1$), and hyperbolic ($e>1$); singular at $e=0$ or $i=0$ |
| 3 | **Keplerian** | $`(a, e, i, \Omega, \omega, M)`$ | Elliptic ($a>0, e<1$) and hyperbolic ($a<0, e>1$); singular at $e=0, 1$ or $i=0$ |
| 4 | **Delaunay** | $(l, g, h, L, G, H)$ | Canonical action–angle for $0 < e < 1, i > 0$ |
| 5 | **Poincaré** | $`(\lambda, \gamma, \zeta, \Lambda, \Gamma, Z)`$ | Canonical, nonsingular as $`e \to 0`$ and $`i \to 0`$ |
| 6 | **Equinoctial** | $`(a, h_{\text{eq}}, k_{\text{eq}}, p_{\text{eq}}, q_{\text{eq}}, \lambda)`$ | Nonsingular for $e = 0$ and $i = 0$ (retrograde singularity at $`i = \pi`$) |

#### Perifocal to Ecliptic Transformation (Keplerian & Cometary)

Let the perifocal basis vectors $`(\hat{\mathbf{P}}, \hat{\mathbf{Q}}, \hat{\mathbf{W}})`$ be the columns of the 3-1-3 Euler rotation matrix $`\mathbf{R}_{\text{pf}\to\text{ecl}} = \mathbf{R}_z(-\Omega)\,\mathbf{R}_x(-i)\,\mathbf{R}_z(-\omega)`$:

$$
\hat{\mathbf{P}} = \begin{pmatrix} \cos\Omega\cos\omega - \sin\Omega\sin\omega\cos i \\ \sin\Omega\cos\omega + \cos\Omega\sin\omega\cos i \\ \sin\omega\sin i \end{pmatrix}, \qquad \hat{\mathbf{Q}} = \begin{pmatrix} -\cos\Omega\sin\omega - \sin\Omega\cos\omega\cos i \\ -\sin\Omega\sin\omega + \cos\Omega\cos\omega\cos i \\ \cos\omega\sin i \end{pmatrix},
$$

with $`\hat{\mathbf{W}} = \hat{\mathbf{P}} \times \hat{\mathbf{Q}}`$.

- **Elliptic ($e < 1$, $a > 0$):** Solve $`M = E - e\sin E`$ via Halley's method (cubic convergence to $`< 10^{-15}\text{ rad}`$). Then:
  $$
  \mathbf{r} = a(\cos E - e)\hat{\mathbf{P}} + a\sqrt{1 - e^2}\sin E\,\hat{\mathbf{Q}}, \qquad \mathbf{v} = \frac{\sqrt{\mu a}}{r}\left(-\sin E\,\hat{\mathbf{P}} + \sqrt{1 - e^2}\cos E\,\hat{\mathbf{Q}}\right).
  $$
- **Hyperbolic ($e > 1$, $a = -q/(e-1) < 0$):** Solve $`M = e\sinh H - H`$. Then:
  $$
  \mathbf{r} = |a|(e - \cosh H)\hat{\mathbf{P}} + |a|\sqrt{e^2 - 1}\sinh H\,\hat{\mathbf{Q}}, \qquad \mathbf{v} = \frac{\sqrt{\mu |a|}}{r}\left(-\sinh H\,\hat{\mathbf{P}} + \sqrt{e^2 - 1}\cosh H\,\hat{\mathbf{Q}}\right).
  $$
- **Parabolic ($e = 1$, Cometary):** Solve Barker's cubic equation for $`D = \tan(\nu/2)`$:
  $$
  D + \frac{1}{3}D^3 = \sqrt{\frac{\mu}{2q^3}}(t - T_p), \qquad \mathbf{r} = q(1 - D^2)\hat{\mathbf{P}} + 2q D\,\hat{\mathbf{Q}}, \qquad \mathbf{v} = \frac{\sqrt{2\mu q}}{r}\left(-D\,\hat{\mathbf{P}} + \hat{\mathbf{Q}}\right).
  $$

For **Cometary** elements $`(q, e, i, \Omega, \omega, T_p)`$ at epoch $t$:
$$
a = \frac{q}{1 - e}\;\;(e \neq 1), \qquad M = n(t - T_p), \qquad n = \sqrt{\frac{\mu}{|a|^3}}.
$$

#### Equinoctial Elements $`(a, h_{\text{eq}}, k_{\text{eq}}, p_{\text{eq}}, q_{\text{eq}}, \lambda)`$

Using the direct-orbit equinoctial basis $`(\hat{\mathbf{f}}, \hat{\mathbf{g}}, \hat{\mathbf{w}})`$ with $`\varpi = \Omega + \omega`$:

$$
h_{\text{eq}} = e\sin\varpi, \quad k_{\text{eq}} = e\cos\varpi, \quad p_{\text{eq}} = \tan\!\left(\frac{i}{2}\right)\sin\Omega, \quad q_{\text{eq}} = \tan\!\left(\frac{i}{2}\right)\cos\Omega, \quad \lambda = M + \varpi.
$$

The eccentric longitude $`F = E + \varpi`$ satisfies the nonsingular equinoctial Kepler equation:

$$
\lambda = F + h_{\text{eq}}\cos F - k_{\text{eq}}\sin F.
$$

With $`\beta = \frac{1}{1 + \sqrt{1 - h_{\text{eq}}^2 - k_{\text{eq}}^2}}`$ and $`s^2 = 1 + p_{\text{eq}}^2 + q_{\text{eq}}^2`$, the equinoctial basis vectors are

$$
\hat{\mathbf{f}} = \frac{1}{s^2}\begin{pmatrix} 1 - p_{\text{eq}}^2 + q_{\text{eq}}^2 \\ 2 p_{\text{eq}} q_{\text{eq}} \\ -2 p_{\text{eq}} \end{pmatrix}, \qquad \hat{\mathbf{g}} = \frac{1}{s^2}\begin{pmatrix} 2 p_{\text{eq}} q_{\text{eq}} \\ 1 + p_{\text{eq}}^2 - q_{\text{eq}}^2 \\ 2 q_{\text{eq}} \end{pmatrix},
$$

and the state vector in the orbital plane is $`\mathbf{r} = X\hat{\mathbf{f}} + Y\hat{\mathbf{g}}`$, $`\mathbf{v} = \dot{X}\hat{\mathbf{f}} + \dot{Y}\hat{\mathbf{g}}`$ with

$$
X = a\left[(1 - h_{\text{eq}}^2 \beta)\cos F + h_{\text{eq}} k_{\text{eq}}\beta\sin F - k_{\text{eq}}\right], \qquad Y = a\left[(1 - k_{\text{eq}}^2 \beta)\sin F + h_{\text{eq}} k_{\text{eq}}\beta\cos F - h_{\text{eq}}\right].
$$

#### Canonical Delaunay Elements $(l, g, h, L, G, H)$

$$
l = M, \quad g = \omega, \quad h = \Omega, \quad L = \sqrt{\mu a}, \quad G = L\sqrt{1 - e^2}, \quad H = G\cos i.
$$

#### Canonical Poincaré Elements $`(\lambda, \gamma, \zeta, \Lambda, \Gamma, Z)`$

$$
\lambda = M + \omega + \Omega, \quad \gamma = -\varpi = -(\omega + \Omega), \quad \zeta = -\Omega,
$$

$$
\Lambda = L = \sqrt{\mu a}, \quad \Gamma = L - G = \sqrt{\mu a}\left(1 - \sqrt{1 - e^2}\right), \quad Z = G - H = \sqrt{\mu a(1-e^2)}(1 - \cos i).
$$

(Alternatively expressed in the symmetric canonical Cartesian pairs $`\xi = \sqrt{2\Gamma}\cos\gamma`$, $`\eta = \sqrt{2\Gamma}\sin\gamma`$ when regularizing near $e = 0$.)

### 2.2 Analytical $`6 \times 6`$ Element Jacobians

For covariance propagation and Bayesian prior volume elements, `statorb` computes exact analytical $`6 \times 6`$ Jacobians rather than finite differences.

#### $`\mathbf{J}_{\text{cart}/\text{kep}} = \dfrac{\partial (\mathbf{r}, \mathbf{v})}{\partial (a, e, i, \Omega, \omega, M)}`$

For an elliptic orbit ($`b = \sqrt{1-e^2}`$, $`n = \sqrt{\mu/a^3}`$), differentiating the perifocal coordinates $`(\xi, \eta) = (a(\cos E - e),\, a b\sin E)`$ and $`(\dot{\xi}, \dot{\eta}) = \frac{n a^2}{r}(-\sin E,\, b\cos E)`$ using $`\frac{\partial E}{\partial M} = \frac{a}{r}`$ and $`\frac{\partial E}{\partial e} = \frac{a}{r}\sin E`$ yields:

$$
\frac{\partial \mathbf{r}}{\partial a} = \frac{\mathbf{r}}{a}, \qquad \frac{\partial \mathbf{v}}{\partial a} = -\frac{\mathbf{v}}{2a},
$$

$$
\frac{\partial \mathbf{r}}{\partial M} = \frac{\mathbf{v}}{n}, \qquad \frac{\partial \mathbf{v}}{\partial M} = -\frac{\mu}{n r^3}\mathbf{r},
$$

$$
\frac{\partial \mathbf{r}}{\partial e} = \left(-a - \frac{a^2\sin^2 E}{r}\right)\hat{\mathbf{P}} + \left(\frac{a^2 b \sin E\cos E}{r} - \frac{a e\sin E}{b}\right)\hat{\mathbf{Q}},
$$

$$
\frac{\partial \mathbf{v}}{\partial e} = \frac{n a^2}{r^2}\left[\left(\frac{a e}{r}\sin E - \frac{a^2\sin E\cos E}{r}\right)\hat{\mathbf{P}} + \left(\frac{a^2 b\cos^2 E}{r} - \frac{a b}{r}\left(r\frac{e}{b^2} + a\sin^2 E\right)\right)\hat{\mathbf{Q}}\right],
$$

and for the Euler orientation angles $`(\Omega, i, \omega)`$, noting that $`\mathbf{R}_{\text{pf}\to\text{ecl}}`$ rotates rigidly:

$$
\frac{\partial \mathbf{r}}{\partial \Omega} = \hat{\mathbf{z}} \times \mathbf{r}, \qquad \frac{\partial \mathbf{r}}{\partial i} = \hat{\mathbf{n}} \times \mathbf{r}, \qquad \frac{\partial \mathbf{r}}{\partial \omega} = \hat{\mathbf{W}} \times \mathbf{r},
$$

with identical cross-product formulas for $`\frac{\partial \mathbf{v}}{\partial (\Omega, i, \omega)}`$ (where $`\hat{\mathbf{n}} = (\cos\Omega, \sin\Omega, 0)^\top`$ is the ascending-node unit vector).

#### Cometary Jacobian $`\mathbf{J}_{\text{cart}/\text{com}}`$ & Inverse Jacobians

By the chain rule via $a = q/(1-e)$ and $`M = n(t - T_p)`$ (for $`e \neq 1`$; directly from Barker's form for $e = 1$):

$$
\mathbf{J}_{\text{cart}/\text{com}} = \mathbf{J}_{\text{cart}/\text{kep}}\,\frac{\partial (a, e, i, \Omega, \omega, M)}{\partial (q, e, i, \Omega, \omega, T_p)},
$$

where the only nonzero off-diagonal coupling entries of $`\frac{\partial \text{kep}}{\partial \text{com}}`$ are $`\frac{\partial a}{\partial q} = \frac{1}{1-e}`$, $`\frac{\partial a}{\partial e} = \frac{q}{(1-e)^2}`$, $`\frac{\partial M}{\partial q} = -\frac{3}{2}\frac{M}{q}`$, $`\frac{\partial M}{\partial e} = -\frac{3}{2}\frac{M}{1-e}`$, and $`\frac{\partial M}{\partial T_p} = -n`$.

The inverse Jacobians satisfy $`\mathbf{J}_{\text{kep}/\text{cart}} = \mathbf{J}_{\text{cart}/\text{kep}}^{-1}`$ and $`\mathbf{J}_{\text{com}/\text{cart}} = \mathbf{J}_{\text{cart}/\text{com}}^{-1}`$, computed via exact analytic Poisson-bracket / Lagrange-bracket identities (or exact LU inversion of the analytic forward Jacobian). Any $`6 \times 6`$ covariance matrix transforms between parameterizations $`\mathbf{p}_1 \to \mathbf{p}_2`$ as

$$
\mathbf{P}_2 = \mathbf{J}_{\mathbf{p}_2/\mathbf{p}_1}\,\mathbf{P}_1\,\mathbf{J}_{\mathbf{p}_2/\mathbf{p}_1}^\top.
$$

---

## 3. Universal-Variable Two-Body Propagation & Goodyear STM

### 3.1 Stumpff Functions & Universal Kepler's Equation

To handle elliptic, parabolic, and hyperbolic trajectories seamlessly without branch discontinuities at $e = 1$, `statorb` uses the **universal variable** $`\chi`$ (with $`\alpha = 1/a = \frac{2}{r_0} - \frac{v_0^2}{\mu}`$ and $`z = \alpha \chi^2`$). The Stumpff functions $`c_k(z)`$ are defined by

$$
c_k(z) = \sum_{j=0}^{\infty} \frac{(-z)^j}{(2j + k)!}, \qquad k = 0, 1, 2, 3,
$$

with closed-form evaluations for $`|z| > 10^{-4}`$:

$$
c_2(z) = \begin{cases} \dfrac{1 - \cos\sqrt{z}}{z}, & z > 0, \\[6pt] \dfrac{\cosh\sqrt{-z} - 1}{-z}, & z < 0, \end{cases} \qquad c_3(z) = \begin{cases} \dfrac{\sqrt{z} - \sin\sqrt{z}}{z^{3/2}}, & z > 0, \\[6pt] \dfrac{\sinh\sqrt{-z} - \sqrt{-z}}{(-z)^{3/2}}, & z < 0, \end{cases}
$$

$$
c_0(z) = 1 - z\,c_2(z), \qquad c_1(z) = 1 - z\,c_3(z),
$$

and direct Taylor evaluation (up to $j = 7$, exact to $`< 10^{-16}`$) for $`|z| \le 10^{-4}`$.

Defining $`\sigma_0 = \frac{\mathbf{r}_0 \cdot \mathbf{v}_0}{\sqrt{\mu}}`$, the universal Kepler equation for propagation over $`\Delta t = t - t_0`$ is

$$
F(\chi) = \frac{r_0 \sigma_0}{\sqrt{\mu}}\,\chi^2 c_2(z) + (1 - \alpha r_0)\chi^3 c_3(z) + r_0\chi - \sqrt{\mu}\,\Delta t = 0,
$$

with exact derivatives $`F'(\chi) = r(\chi) = r_0 c_0(z) + \sigma_0 \chi c_1(z) + \chi^2 c_2(z)`$ and $`F''(\chi) = \sigma_0 c_0(z) + (1 - \alpha r_0)\chi c_1(z)`$. `statorb` solves $`F(\chi) = 0`$ via Laguerre–Conway iteration (globally convergent even for near-parabolic high-$e$ orbits).

Once $`\chi`$ is converged, the state $`\mathbf{x}(t) = (\mathbf{r}, \mathbf{v})`$ follows from the Lagrange coefficients:

$$
f = 1 - \frac{\chi^2}{r_0} c_2(z), \qquad g = \Delta t - \frac{\chi^3}{\sqrt{\mu}} c_3(z),
$$

$$
\dot{f} = \frac{\sqrt{\mu}}{r r_0}\chi\left(z c_3(z) - 1\right), \qquad \dot{g} = 1 - \frac{\chi^2}{r} c_2(z),
$$

$$
\mathbf{r} = f\mathbf{r}_0 + g\mathbf{v}_0, \qquad \mathbf{v} = \dot{f}\mathbf{r}_0 + \dot{g}\mathbf{v}_0, \qquad f\dot{g} - \dot{f}g = 1.
$$

### 3.2 Exact Goodyear (1965) $`6 \times 6`$ State Transition Matrix

Let the universal functions $`U_k(\chi, \alpha) = \chi^k c_k(\alpha \chi^2)`$ for $k = 0, 1, 2, 3$ and the auxiliary Goodyear scalar $C$ be

$$
C = \frac{1}{\sqrt{\mu}}\left[3 U_5 - \chi U_4 - \sqrt{\mu}\,\Delta t\, U_2\right],
$$

where $`U_4 = \frac{\chi^2/2 - U_2}{\alpha}`$ and $`U_5 = \frac{\chi^3/6 - U_3}{\alpha}`$ (evaluated smoothly via Stumpff series $`c_4, c_5`$ when $`|\alpha \chi^2| < 10^{-4}`$). The exact $`6 \times 6`$ Cartesian State Transition Matrix

$$
\mathbf{\Phi}(t, t_0) = \frac{\partial (\mathbf{r}, \mathbf{v})}{\partial (\mathbf{r}_0, \mathbf{v}_0)} = \begin{pmatrix} \mathbf{\Phi}_{rr} & \mathbf{\Phi}_{rv} \\ \mathbf{\Phi}_{vr} & \mathbf{\Phi}_{vv} \end{pmatrix}
$$

is given in closed form by Goodyear (1965) / Battin (1999):

$$
\mathbf{\Phi}_{rr} = f\mathbf{I}_3 + \frac{r_0}{\mu}(\mathbf{v} - \mathbf{v}_0)(\mathbf{v} - \mathbf{v}_0)^\top + \frac{1}{r_0^3}\left[r_0(1-f)\mathbf{r}\mathbf{r}_0^\top + C\mathbf{v}\mathbf{r}_0^\top\right],
$$

$$
\mathbf{\Phi}_{rv} = g\mathbf{I}_3 + \frac{r_0}{\mu}(1-f)\left[(\mathbf{r} - \mathbf{r}_0)\mathbf{v}_0^\top - (\mathbf{v} - \mathbf{v}_0)\mathbf{r}_0^\top\right] + \frac{C}{\mu}\mathbf{v}\mathbf{v}_0^\top,
$$

$$
\mathbf{\Phi}_{vr} = \dot{f}\mathbf{I}_3 - \frac{1}{r_0^2}(\mathbf{v} - \mathbf{v}_0)\mathbf{r}_0^\top - \frac{1}{r^2}\mathbf{r}(\mathbf{v} - \mathbf{v}_0)^\top - \dot{f}\left[\frac{1}{r^2}\mathbf{r}\mathbf{r}^\top + \frac{1}{r_0^2}\mathbf{r}_0\mathbf{r}_0^\top\right] + \frac{\mu C}{r^3 r_0^3}\mathbf{r}\mathbf{r}_0^\top,
$$

$$
\mathbf{\Phi}_{vv} = \dot{g}\mathbf{I}_3 + \frac{r_0}{\mu}(\mathbf{v} - \mathbf{v}_0)(\mathbf{v} - \mathbf{v}_0)^\top + \frac{1}{r^3}\left[r_0(1-f)\mathbf{r}\mathbf{r}_0^\top - C\mathbf{r}\mathbf{v}_0^\top\right],
$$

(written equivalently in terms of the symmetric Goodyear outer-product basis $`(\mathbf{r}, \mathbf{v}) \otimes (\mathbf{r}_0, \mathbf{v}_0)`$). Because two-body motion is Hamiltonian, $`\mathbf{\Phi}`$ strictly satisfies the **symplectic invariant**:

$$
\mathbf{\Phi}^\top \mathbf{J}_6 \mathbf{\Phi} = \mathbf{J}_6, \qquad \mathbf{J}_6 = \begin{pmatrix} \mathbf{0}_3 & \mathbf{I}_3 \\ -\mathbf{I}_3 & \mathbf{0}_3 \end{pmatrix}, \qquad \det \mathbf{\Phi} = 1.
$$

---

## 4. N-Body Equations of Motion, IAS15 & Variational Equations

### 4.1 Heliocentric Equations of Motion

In heliocentric J2000 coordinates, a small body of negligible mass at position $`\mathbf{r}`$ and velocity $`\mathbf{v}`$ obeys

$$
\ddot{\mathbf{r}} = \mathbf{a}_{\text{Sun}}(\mathbf{r}) + \mathbf{a}_{\text{N-body}}(\mathbf{r}, t) + \mathbf{a}_{\text{1PN}}(\mathbf{r}, \mathbf{v}) + \mathbf{a}_{\text{NG}}(\mathbf{r}, \mathbf{v}).
$$

#### Central & Planetary N-Body Perturbations (Direct + Indirect)

For active perturbers $`j \in \mathcal{P}`$ (default: Mercury, Venus, Earth, Moon, Mars, Jupiter, Saturn, Uranus, Neptune, Pluto) with heliocentric positions $`\mathbf{r}_j(t)`$ from the planetary ephemeris and gravitational parameters $`\mu_j = GM_j`$:

$$
\mathbf{a}_{\text{Sun}} + \mathbf{a}_{\text{N-body}} = -\frac{\mu_\odot}{r^3}\mathbf{r} + \sum_{j \in \mathcal{P}} \mu_j \left( \frac{\mathbf{r}_j - \mathbf{r}}{\|\mathbf{r}_j - \mathbf{r}\|^3} - \frac{\mathbf{r}_j}{\|\mathbf{r}_j\|^3} \right).
$$

The first term in parentheses is the **direct** attraction toward perturber $j$; the second term $`-\mu_j \mathbf{r}_j / r_j^3`$ is the **indirect** acceleration of the Sun toward perturber $j$.

#### First Post-Newtonian (1PN) General Relativity

In isotropic harmonic coordinates (PPN parameters $`\beta = \gamma = 1`$, Sun-dominated Einstein–Infeld–Hoffmann term):

$$
\mathbf{a}_{\text{1PN}}(\mathbf{r}, \mathbf{v}) = \frac{\mu_\odot}{c^2 r^3}\left[\left(\frac{4\mu_\odot}{r} - v^2\right)\mathbf{r} + 4(\mathbf{r}\cdot\mathbf{v})\mathbf{v}\right].
$$

This reproduces the exact relativistic perihelion advance $`\Delta\varpi = \frac{6\pi \mu_\odot}{c^2 a(1-e^2)}`$ per revolution (e.g., $`42.98''/\text{century}`$ for Mercury and $`\sim 10.0''/\text{century}`$ for (1566) Icarus).

#### Marsden Non-Gravitational Forces & Yarkovsky Drift

In the radial–transverse–normal (RTN) orbital frame $`\hat{\mathbf{e}}_R = \mathbf{r}/r`$, $`\hat{\mathbf{e}}_N = (\mathbf{r}\times\mathbf{v})/\|\mathbf{r}\times\mathbf{v}\|`$, $`\hat{\mathbf{e}}_T = \hat{\mathbf{e}}_N \times \hat{\mathbf{e}}_R`$:

$$
\mathbf{a}_{\text{NG}}(\mathbf{r}, \mathbf{v}) = g(r)\left(A_1 \hat{\mathbf{e}}_R + A_2 \hat{\mathbf{e}}_T + A_3 \hat{\mathbf{e}}_N\right),
$$

where $`A_1, A_2, A_3`$ have units of $`\text{AU/d}^2`$. `statorb` supports both:
- **Water-ice sublimation model** (Marsden, Sekanina & Yeomans 1973):
  $$
  g(r) = \alpha_{\text{NG}} \left(\frac{r}{r_0}\right)^{-m} \left[1 + \left(\frac{r}{r_0}\right)^n\right]^{-k},
  $$
  with canonical parameters $`\alpha_{\text{NG}} = 0.1112620426`$, $`r_0 = 2.808\text{ AU}`$, $m = 2.15$, $n = 5.093$, $k = 4.6142$ (normalized so $`g(1\text{ AU}) = 1`$).
- **Inverse-square Yarkovsky / SRP model** (asteroids): $`g(r) = (1\text{ AU}/r)^2`$, where the transverse component $`A_2`$ drives secular semimajor-axis drift $`\langle \dot{a} \rangle \approx \frac{2 A_2}{n \sqrt{1-e^2}} \left(\frac{1\text{ AU}}{a}\right)^2`$ (for near-circular orbits).

### 4.2 IAS15: 15th-Order Gauss–Radau Integrator

`statorb` implements the **IAS15** algorithm (Everhart 1985; Rein & Spiegel 2015) directly for second-order ODEs $`\ddot{\mathbf{y}} = \mathbf{F}(\mathbf{y}, \dot{\mathbf{y}}, t)`$. Over a step $`[t_0, t_0 + \Delta t]`$ with dimensionless time $`h = (t - t_0)/\Delta t \in [0, 1]`$, the acceleration is interpolated at the $8$ **Gauss–Radau** quadrature nodes

$$
h_0 = 0, \quad h_1 \approx 0.0562625605369221, \quad \dots, \quad h_7 \approx 0.9672268385663063
$$

(roots of the Radau polynomial on $[0, 1]$) as a degree-7 polynomial:

$$
\mathbf{F}(h) \approx \mathbf{F}_0 + \sum_{k=0}^{6} \mathbf{b}_k h^{k+1},
$$

with coefficients $`\mathbf{b}_k`$ mapped bijectively to Newton divided-difference coefficients $`\mathbf{g}_k`$ via constant upper-triangular matrices $`c_{jk}`$ and $`r_{jk}`$. Integrating analytically twice yields the 15th-order accurate step update:

$$
\mathbf{y}(h) = \mathbf{y}_0 + h\Delta t\,\dot{\mathbf{y}}_0 + (h\Delta t)^2\left(\frac{\mathbf{F}_0}{2} + \sum_{k=0}^{6} \frac{\mathbf{b}_k}{(k+2)(k+3)} h^{k+1}\right),
$$

$$
\dot{\mathbf{y}}(h) = \dot{\mathbf{y}}_0 + h\Delta t\left(\mathbf{F}_0 + \sum_{k=0}^{6} \frac{\mathbf{b}_k}{k+2} h^{k+1}\right).
$$

**Predictor–corrector & step-size control:**
1. At each step, initial $`\mathbf{b}_k`$ values are extrapolated from the previous step via the exact shift polynomial $`\mathbf{e}_k`$ (Everhart predictor), reducing corrector iterations to typically $`2\text{--}3`$ per step.
2. Predictor–corrector sweeps iterate until $`\max_i |\delta b_{6,i}| / \max_i |F_i| < 10^{-16}`$.
3. **Adaptive step control:** Following Rein & Spiegel (2015), the dimensionless error estimator $`\epsilon_b = \max_i |b_{6,i}| / \max_i |F_i|`$ determines the next step size:
   $$
   \Delta t_{\text{new}} = \Delta t \left(\frac{\varepsilon_{\text{tol}}}{\epsilon_b}\right)^{1/7},
   $$
   with safety clamping and automatic step rejection if $`\epsilon_b > \varepsilon_{\text{tol}}`$ (default $`\varepsilon_{\text{tol}} = 10^{-9}`$ achieves machine-precision Brouwer's-law rounding behavior).
4. **Compensated summation:** Position and velocity increments are accumulated with **Kahan–Babuška compensated summation**, keeping floating-point roundoff error scaling as $`O(N_{\text{steps}}^{1/2} \epsilon_{\text{mach}})`$ instead of linear drift.

### 4.3 Variational Equations & Exact $`6 \times 6`$ STM

To propagate both $`\mathbf{x}(t)`$ and the $`6 \times 6`$ State Transition Matrix $`\mathbf{\Phi}(t, t_0) = \frac{\partial \mathbf{x}(t)}{\partial \mathbf{x}(t_0)}`$ simultaneously inside IAS15, write $`\mathbf{\Phi}`$ in $`3 \times 6`$ position and velocity blocks $`\mathbf{\Phi} = \begin{pmatrix} \mathbf{\Phi}_r \\ \mathbf{\Phi}_v \end{pmatrix}`$ with initial condition $`\mathbf{\Phi}(t_0, t_0) = \mathbf{I}_6`$. The variational ODE is a second-order linear system of 36 scalar components integrated alongside the 6 state components (42 total):

$$
\ddot{\mathbf{\Phi}}_r = \mathbf{A}(t)\,\mathbf{\Phi}_r + \mathbf{B}(t)\,\mathbf{\Phi}_v, \qquad \dot{\mathbf{\Phi}}_r = \mathbf{\Phi}_v,
$$

where $`\mathbf{A} = \frac{\partial \mathbf{a}}{\partial \mathbf{r}} \in \mathbb{R}^{3\times 3}`$ and $`\mathbf{B} = \frac{\partial \mathbf{a}}{\partial \mathbf{v}} \in \mathbb{R}^{3\times 3}`$.

#### Gravity Gradient Tensor $`\mathbf{A}_{\text{grav}}`$

$$
\frac{\partial \mathbf{a}_{\text{grav}}}{\partial \mathbf{r}} = \frac{\mu_\odot}{r^5}\left(3\mathbf{r}\mathbf{r}^\top - r^2 \mathbf{I}_3\right) + \sum_{j \in \mathcal{P}} \frac{\mu_j}{\Delta_j^5}\left(3\boldsymbol{\Delta}_j \boldsymbol{\Delta}_j^\top - \Delta_j^2 \mathbf{I}_3\right), \qquad \boldsymbol{\Delta}_j = \mathbf{r} - \mathbf{r}_j.
$$

(The indirect planetary term $`-\mu_j \mathbf{r}_j/r_j^3`$ is independent of $`\mathbf{r}`$ and drops out of the gradient.)

#### 1PN Relativistic Partials $`\mathbf{A}_{\text{1PN}}, \mathbf{B}_{\text{1PN}}`$

Differentiating $`\mathbf{a}_{\text{1PN}}`$ analytically:

$$
\frac{\partial \mathbf{a}_{\text{1PN}}}{\partial \mathbf{r}} = \frac{\mu_\odot}{c^2 r^3}\left[\left(\frac{4\mu_\odot}{r} - v^2\right)\mathbf{I}_3 - \frac{4\mu_\odot}{r^3}\mathbf{r}\mathbf{r}^\top + 4\mathbf{v}\mathbf{v}^\top\right] - \frac{3}{r^2}\mathbf{a}_{\text{1PN}}\mathbf{r}^\top,
$$

$$
\frac{\partial \mathbf{a}_{\text{1PN}}}{\partial \mathbf{v}} = \frac{\mu_\odot}{c^2 r^3}\left[-2\mathbf{r}\mathbf{v}^\top + 4(\mathbf{r}\cdot\mathbf{v})\mathbf{I}_3 + 4\mathbf{v}\mathbf{r}^\top\right].
$$

---

## 5. Relativistic Topocentric Ephemerides & Sky-Plane Covariance Projection

### 5.1 Observer Position (Ground-Based & Spacecraft)

For a ground-based observatory with MPC parallax constants $`(\rho\cos\phi', \rho\sin\phi')`$ (in units of $`R_\oplus`$) and East longitude $`\lambda_E`$, the geocentric position in ICRF at observation epoch $`t_{\text{obs}}`$ is

$$
\mathbf{r}_{\text{topo,geo}} = R_\oplus \begin{pmatrix} (\rho\cos\phi')\cos\theta_{\text{LST}} \\ (\rho\cos\phi')\sin\theta_{\text{LST}} \\ \rho\sin\phi' \end{pmatrix}, \qquad \theta_{\text{LST}} = \theta_{\text{ERA}}(t_{\text{UT1}}) + \lambda_E,
$$

where the Earth Rotation Angle (IAU 2000) is $`\theta_{\text{ERA}}(D_U) = 2\pi\left(0.7790572732640 + 1.00273781191135448\, D_U\right)`$ with $`D_U = \text{JD}_{\text{UT1}} - 2{,}451{,}545.0`$ (with J2000 precession–nutation rotation applied for sub-arcsecond topocentric fidelity). The observer heliocentric state is $`\mathbf{r}_{\text{obs}} = \mathbf{r}_\oplus(t_{\text{obs}}) + \mathbf{r}_{\text{topo,geo}}`$, $`\mathbf{v}_{\text{obs}} = \mathbf{v}_\oplus(t_{\text{obs}}) + \boldsymbol{\omega}_\oplus \times \mathbf{r}_{\text{topo,geo}}`$.

For space-based observatories (e.g., Gaia, WISE/NEOWISE, JWST, NEO Surveyor, HST), `statorb` directly ingests the spacecraft heliocentric or geocentric ICRF state vector $`(\mathbf{r}_{\text{sc}}, \mathbf{v}_{\text{sc}})`$ from ADES / MPC-80 roving-observer records or user-provided `ObserverState`.

### 5.2 Iterative Light-Time Correction

A photon received at $`t_{\text{obs}}`$ was emitted by the target at retarded epoch $`t_{\text{emit}} = t_{\text{obs}} - \tau`$, solving the fixed-point equation

$$
\tau^{(k+1)} = \frac{\left\|\mathbf{r}(t_{\text{obs}} - \tau^{(k)}) - \mathbf{r}_{\text{obs}}(t_{\text{obs}})\right\|}{c}, \qquad \tau^{(0)} = \frac{\|\mathbf{r}(t_{\text{obs}}) - \mathbf{r}_{\text{obs}}(t_{\text{obs}})\|}{c}.
$$

Iteration terminates when $`|\tau^{(k+1)} - \tau^{(k)}| < 10^{-12}\text{ d}`$ ($`\sim 0.09\,\mu\text{s}`$, sub-millimeter target displacement; typically 3 iterations). Let $`\boldsymbol{\rho} = \mathbf{r}(t_{\text{emit}}) - \mathbf{r}_{\text{obs}}(t_{\text{obs}})`$, $`\Delta = \|\boldsymbol{\rho}\|`$, and $`\hat{\mathbf{u}} = \boldsymbol{\rho}/\Delta`$.

### 5.3 Solar 1PN Gravitational Light Deflection

A photon passing the Sun undergoes Shapiro/Einstein gravitational bending. Letting $`\mathbf{q} = \mathbf{r}(t_{\text{emit}})`$ (heliocentric target), $`\mathbf{e} = \mathbf{r}_{\text{obs}}(t_{\text{obs}})`$ (heliocentric observer), $`\hat{\mathbf{q}} = \mathbf{q}/\|\mathbf{q}\|`$, $`\hat{\mathbf{e}} = \mathbf{e}/\|\mathbf{e}\|`$, the deflected unit direction (Klioner 2003; IAU SOFA) is

$$
\hat{\mathbf{u}}_{\text{def}} = \frac{\hat{\mathbf{u}} + \Delta\hat{\mathbf{u}}_{\text{GR}}}{\|\hat{\mathbf{u}} + \Delta\hat{\mathbf{u}}_{\text{GR}}\|}, \qquad \Delta\hat{\mathbf{u}}_{\text{GR}} = \frac{2\mu_\odot}{c^2 \|\mathbf{e}\|}\,\frac{(\hat{\mathbf{u}}\cdot\hat{\mathbf{q}})\hat{\mathbf{e}} - (\hat{\mathbf{e}}\cdot\hat{\mathbf{u}})\hat{\mathbf{q}}}{1 + \hat{\mathbf{q}}\cdot\hat{\mathbf{e}}}.
$$

(Applied when the line of sight does not intersect the solar disk; reaches $1.75''$ at the solar limb and remains $`\sim 4\text{ mas}`$ even at $`90^\circ`$ solar elongation—critical for Gaia astrometry.)

### 5.4 Relativistic Stellar Aberration

Let $`\boldsymbol{\beta} = \mathbf{v}_{\text{obs,bary}} / c`$ (barycentric velocity of the observer divided by $c$) and $`\gamma_L = (1 - \|\boldsymbol{\beta}\|^2)^{-1/2}`$. Applying the exact special-relativistic Lorentz aberration transform to $`\hat{\mathbf{u}}_{\text{def}}`$ gives the apparent astrometric/apparent direction:

$$
\hat{\mathbf{u}}_{\text{app}} = \frac{\gamma_L^{-1}\hat{\mathbf{u}}_{\text{def}} + \left(1 + \frac{\gamma_L}{1 + \gamma_L}(\hat{\mathbf{u}}_{\text{def}}\cdot\boldsymbol{\beta})\right)\boldsymbol{\beta}}{1 + \hat{\mathbf{u}}_{\text{def}}\cdot\boldsymbol{\beta}}.
$$

*(Note: For catalog astrometric positions referenced to the ICRF star background, annual stellar aberration cancels between target and reference stars; `statorb` follows IAU/JPL Horizons astrometric RA/Dec convention by default and exposes apparent/aberrated modes explicitly.)*

### 5.5 Sky Coordinates, Rates & Photometry

From the unit line-of-sight vector $`\hat{\mathbf{u}} = (u_x, u_y, u_z)^\top`$ in ICRF Equatorial coordinates:

$$
\alpha = \mathrm{atan2}(u_y, u_x) \in [0, 2\pi), \qquad \delta = \arcsin(u_z) \in \left[-\frac{\pi}{2}, +\frac{\pi}{2}\right].
$$

Define the local tangent-plane orthonormal basis $`(\hat{\mathbf{e}}_\alpha, \hat{\mathbf{e}}_\delta)`$ perpendicular to $`\hat{\mathbf{u}}`$:

$$
\hat{\mathbf{e}}_\alpha = \begin{pmatrix} -\sin\alpha \\ \cos\alpha \\ 0 \end{pmatrix}, \qquad \hat{\mathbf{e}}_\delta = \begin{pmatrix} -\sin\delta\cos\alpha \\ -\sin\delta\sin\alpha \\ \cos\delta \end{pmatrix}.
$$

With relative velocity $`\dot{\boldsymbol{\rho}} = \frac{\mathbf{v}(t_{\text{emit}})}{1 + \dot{\tau}} - \mathbf{v}_{\text{obs}}(t_{\text{obs}})`$ (where $`1 + \dot{\tau} = 1 + \frac{\hat{\mathbf{u}}\cdot\mathbf{v}(t_{\text{emit}})}{c}`$ accounts for the retarded-time Doppler factor):

$$
\dot{\alpha}\cos\delta = \frac{\hat{\mathbf{e}}_\alpha \cdot \dot{\boldsymbol{\rho}}}{\Delta}, \qquad \dot{\delta} = \frac{\hat{\mathbf{e}}_\delta \cdot \dot{\boldsymbol{\rho}}}{\Delta}.
$$

The phase angle $`\phi`$ and solar elongation $`\psi`$ are

$$
\phi = \arccos\!\left(\frac{\mathbf{r}(t_{\text{emit}}) \cdot \boldsymbol{\rho}}{r\,\Delta}\right), \qquad \psi = \arccos\!\left(\frac{-\mathbf{r}_{\text{obs}} \cdot \boldsymbol{\rho}}{r_{\text{obs}}\,\Delta}\right).
$$

Apparent $V$-band magnitude follows the Bowell et al. (1989) $`H\text{--}G`$ system (and the Muinonen et al. 2010 $`H\text{--}G_1\text{--}G_2`$ cubic-spline phase model when $`G_1, G_2`$ are supplied):

$$
V = H + 5\log_{10}(r\,\Delta) - 2.5\log_{10}\!\left[(1 - G)\Phi_1(\phi) + G\Phi_2(\phi)\right],
$$

where $`\Phi_i(\phi) = \exp\!\left[-A_i \left(\tan\frac{\phi}{2}\right)^{B_i}\right]`$ with $`(A_1, B_1) = (3.33, 0.63)`$ and $`(A_2, B_2) = (1.87, 1.22)`$.

### 5.6 Sky-Plane Jacobian & Uncertainty Ellipse Projection

Let $`\mathbf{x}_0`$ be the target Cartesian state at reference epoch $`t_0`$ with $`6 \times 6`$ covariance $`\mathbf{P}_0`$, and let $`\mathbf{\Phi} = \mathbf{\Phi}(t_{\text{emit}}, t_0)`$ be the STM from $`t_0`$ to $`t_{\text{emit}}`$. Taking the total derivative of $`\boldsymbol{\rho} = \mathbf{r}(t_{\text{obs}} - \tau) - \mathbf{r}_{\text{obs}}(t_{\text{obs}})`$ with respect to $`\mathbf{x}(t_{\text{emit}})`$, including the implicit dependence $`\frac{\partial \tau}{\partial \mathbf{r}} = \frac{\hat{\mathbf{u}}^\top}{c + \hat{\mathbf{u}}\cdot\mathbf{v}}`$:

$$
\frac{\partial \boldsymbol{\rho}}{\partial \mathbf{r}(t_{\text{emit}})} = \mathbf{I}_3 - \frac{\mathbf{v}(t_{\text{emit}})\,\hat{\mathbf{u}}^\top}{c + \hat{\mathbf{u}}\cdot\mathbf{v}(t_{\text{emit}})}.
$$

Projecting onto the tangent sky plane $`(\alpha\cos\delta, \delta)`$ yields the $`2 \times 6`$ sky-plane Jacobian in equatorial coordinates:

$$
\mathbf{H}_{\text{emit}} = \frac{\partial (\alpha\cos\delta, \delta)}{\partial \mathbf{x}(t_{\text{emit}})} = \frac{1}{\Delta}\begin{pmatrix} \hat{\mathbf{e}}_\alpha^\top \\ \hat{\mathbf{e}}_\delta^\top \end{pmatrix} \begin{pmatrix} \dfrac{\partial \boldsymbol{\rho}}{\partial \mathbf{r}(t_{\text{emit}})} & \mathbf{0}_{3\times 3} \end{pmatrix},
$$

and mapped back to epoch $`t_0`$ (including frame rotation $`\mathbf{R}_6 = \mathrm{blkdiag}(\mathbf{R}_x(-\varepsilon_0), \mathbf{R}_x(-\varepsilon_0))`$ if $`\mathbf{P}_0`$ is in Ecliptic):

$$
\mathbf{H}_0 = \mathbf{H}_{\text{emit}}\,\mathbf{R}_6\,\mathbf{\Phi}(t_{\text{emit}}, t_0) \in \mathbb{R}^{2\times 6}.
$$

The $`2 \times 2`$ sky-plane covariance matrix is

$$
\mathbf{\Sigma}_{\text{sky}} = \mathbf{H}_0 \mathbf{P}_0 \mathbf{H}_0^\top = \begin{pmatrix} \sigma_{\alpha^*}^2 & \rho_{\alpha\delta}\sigma_{\alpha^*}\sigma_\delta \\ \rho_{\alpha\delta}\sigma_{\alpha^*}\sigma_\delta & \sigma_\delta^2 \end{pmatrix}, \qquad \alpha^* \equiv \alpha\cos\delta.
$$

Its symmetric eigendecomposition yields the $`1\sigma`$ uncertainty ellipse semi-major axis $`\sigma_a`$, semi-minor axis $`\sigma_b`$, and position angle $`\text{PA}`$ (measured East of North):

$$
\lambda_{1,2} = \frac{\sigma_{\alpha^*}^2 + \sigma_\delta^2}{2} \pm \sqrt{\left(\frac{\sigma_{\alpha^*}^2 - \sigma_\delta^2}{2}\right)^2 + \left(\rho_{\alpha\delta}\sigma_{\alpha^*}\sigma_\delta\right)^2},
$$

$$
\sigma_a = \sqrt{\lambda_1}, \qquad \sigma_b = \sqrt{\lambda_2}, \qquad \text{PA} = \frac{1}{2}\mathrm{atan2}\!\left(2\rho_{\alpha\delta}\sigma_{\alpha^*}\sigma_\delta,\; \sigma_\delta^2 - \sigma_{\alpha^*}^2\right) \in [0, \pi).
$$

---

## 6. Two-Point Boundary Value Problem (BVP) Solvers

Given two heliocentric positions $`\mathbf{r}_1, \mathbf{r}_2`$ separated by time-of-flight $`\Delta t = t_2 - t_1 > 0`$, solving for the connecting velocities $`(\mathbf{v}_1, \mathbf{v}_2)`$ underpins Statistical Ranging, VOMCMC, and initial orbit determination (IOD).

### 6.1 Izzo (2015) Lambert Solver

Let $`r_1 = \|\mathbf{r}_1\|`$, $`r_2 = \|\mathbf{r}_2\|`$, chord $`c_{\text{ch}} = \|\mathbf{r}_2 - \mathbf{r}_1\|`$, semiperimeter $`s = \frac{r_1 + r_2 + c_{\text{ch}}}{2}`$, and geometry parameter

$$
\lambda_L = \pm \sqrt{1 - \frac{c_{\text{ch}}}{s}},
$$

with sign chosen by the transfer angle $`\Delta\nu \in (0, 2\pi)`$ (positive for $`\Delta\nu < \pi`$, negative for $`\Delta\nu > \pi`$). Define the dimensionless time of flight

$$
T = \sqrt{\frac{2\mu}{s^3}}\,\Delta t.
$$

In the Lancaster–Blanchard / Izzo variable $`x \in (-1, \infty)`$ (where $`x \in (-1, 1)`$ is elliptic, $x = 1$ is parabolic, and $x > 1$ is hyperbolic) with $`y = \sqrt{1 - \lambda_L^2(1 - x^2)}`$, the exact time-of-flight equation is

$$
T(x) = \frac{1}{1 - x^2}\left(\frac{\psi_L + M\pi}{\sqrt{|1 - x^2|}} - x + \lambda_L y\right),
$$

where $`M \in \mathbb{Z}_{\ge 0}`$ is the number of complete revolutions and

$$
\psi_L = \begin{cases} \arccos(x y + \lambda_L(1 - x^2)), & |x| < 1, \\ \mathrm{arccosh}(x y - \lambda_L(x^2 - 1)), & x > 1. \end{cases}
$$

Near the parabolic boundary $`|x - 1| < 10^{-2}`$, $T(x)$ is evaluated via the smooth Battin hypergeometric series to avoid catastrophic cancellation. Because $`\ln T(x)`$ is nearly linear in $`\ln(1 + x)`$ for $M = 0$, Izzo's analytical initial guess paired with a **3rd-order Householder iteration** (using exact analytical $T', T'', T'''$) converges to $`< 10^{-14}`$ in **2–3 iterations**. The terminal velocities follow directly from the radial and transverse components:

$$
v_{r,1} = \gamma_L\left[(\lambda_L y - x) - \rho_L(\lambda_L y + x)\right], \qquad v_{r,2} = -\gamma_L\left[(\lambda_L y - x) + \rho_L(\lambda_L y + x)\right],
$$

$$
v_{t,1} = \frac{\gamma_L \sigma_L (y + \lambda_L x)}{r_1}, \qquad v_{t,2} = \frac{\gamma_L \sigma_L (y + \lambda_L x)}{r_2},
$$

where $`\gamma_L = \sqrt{\frac{\mu s}{2}}`$, $`\rho_L = \frac{r_1 - r_2}{c_{\text{ch}}}`$, and $`\sigma_L = \sqrt{1 - \rho_L^2}`$.

### 6.2 Gauss Continued-Fraction Solver (Short-Arc BVP)

For ultra-short arcs ($`\Delta\nu \ll 1\text{ rad}`$), `statorb` also provides the classical Gauss sector-to-triangle ratio solver for $`y = \frac{\text{sector area}}{\text{triangle area}}`$. With $`\ell = \frac{r_1 + r_2}{4\sqrt{r_1 r_2}\cos(\Delta\nu/2)} - \frac{1}{2}`$ and $`m = \frac{\mu \Delta t^2}{\left[2\sqrt{r_1 r_2}\cos(\Delta\nu/2)\right]^3}`$:

$$
y^2 = 1 + X(\ell, y)\,\frac{m}{y^2}, \qquad X = \frac{4}{3}\left(1 + \frac{6}{5}h + \frac{6\cdot 8}{5\cdot 7}h^2 + \cdots\right), \qquad h = \frac{m}{y^2} - \ell,
$$

evaluated via Gauss's rapidly converging continued fraction for $X$. Once $y$ converges, the Lagrange $f, g$ coefficients yield $`\mathbf{v}_1 = (\mathbf{r}_2 - f\mathbf{r}_1)/g`$ directly.

---

## 7. Weighted Nonlinear Least Squares (Correlated Levenberg–Marquardt)

### 7.1 Correlated $`2 \times 2`$ Astrometric Likelihood

Consider $m$ active optical/spacecraft astrometric observations $`\{(\alpha_i, \delta_i)\}_{i=1}^m`$ at epochs $`\{t_i\}_{i=1}^m`$. Modern astrometric catalogs—especially **Gaia DR3/DR4** (along-scan vs. across-scan geometry) and **ADES** (`rmsRA`, `rmsDec`, `rmsCorr`)—report correlated $`2 \times 2`$ measurement covariance blocks:

$$
\mathbf{R}_i = \begin{pmatrix} \sigma_{\alpha^*,i}^2 & \rho_i \sigma_{\alpha^*,i}\sigma_{\delta,i} \\ \rho_i \sigma_{\alpha^*,i}\sigma_{\delta,i} & \sigma_{\delta,i}^2 \end{pmatrix}, \qquad |\rho_i| < 1,
$$

with exact inverse (precision) block

$$
\mathbf{W}_i = \mathbf{R}_i^{-1} = \frac{1}{1 - \rho_i^2} \begin{pmatrix} \sigma_{\alpha^*,i}^{-2} & -\rho_i (\sigma_{\alpha^*,i}\sigma_{\delta,i})^{-1} \\ -\rho_i (\sigma_{\alpha^*,i}\sigma_{\delta,i})^{-1} & \sigma_{\delta,i}^{-2} \end{pmatrix}.
$$

Let the tangent-plane observed-minus-computed ($O-C$) residual vector for observation $i$ given epoch-$`t_0`$ orbital state $`\mathbf{x}_0 \in \mathbb{R}^6`$ be

$$
\boldsymbol{\nu}_i(\mathbf{x}_0) = \begin{pmatrix} \mathrm{wrap}_\pi(\alpha_i - \hat{\alpha}_i(\mathbf{x}_0))\cos\delta_i \\ \delta_i - \hat{\delta}_i(\mathbf{x}_0) \end{pmatrix} \in \mathbb{R}^2.
$$

The exact weighted chi-square objective function is

$$
\chi^2(\mathbf{x}_0) = \sum_{i=1}^{m} \boldsymbol{\nu}_i(\mathbf{x}_0)^\top \mathbf{W}_i\,\boldsymbol{\nu}_i(\mathbf{x}_0) = \boldsymbol{\nu}(\mathbf{x}_0)^\top \mathbf{W}\,\boldsymbol{\nu}(\mathbf{x}_0),
$$

where $`\mathbf{W} = \mathrm{blkdiag}(\mathbf{W}_1, \dots, \mathbf{W}_m) \in \mathbb{R}^{2m \times 2m}`$.

### 7.2 Levenberg–Marquardt Differential Correction

Assemble the design matrix $`\mathbf{J}(\mathbf{x}_0) \in \mathbb{R}^{2m \times 6}`$ by stacking the exact $`2 \times 6`$ sky-plane Jacobians $`\mathbf{H}_{0,i} = \frac{\partial (\hat{\alpha}_i\cos\hat{\delta}_i, \hat{\delta}_i)}{\partial \mathbf{x}_0}`$ from Section 5.6. At iteration $k$, form the Fisher information (normal) matrix $`\mathbf{N} = \mathbf{J}^\top \mathbf{W} \mathbf{J}`$ and gradient $`\mathbf{g} = \mathbf{J}^\top \mathbf{W} \boldsymbol{\nu}`$, and solve the damped normal equations (Marquardt scaling $`\mathbf{D} = \mathrm{diag}(\max(N_{jj}, 10^{-12}))`$):

$$
\left(\mathbf{N} + \lambda_k \mathbf{D}\right)\Delta\mathbf{x} = \mathbf{g}.
$$

Evaluate the Nielsen gain ratio

$$
\rho_{\text{LM}} = \frac{\chi^2(\mathbf{x}_k) - \chi^2(\mathbf{x}_k + \Delta\mathbf{x})}{\Delta\mathbf{x}^\top (\lambda_k \mathbf{D}\Delta\mathbf{x} + \mathbf{g})}.
$$

- If $`\rho_{\text{LM}} > 0`$: accept $`\mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\mathbf{x}`$ and shrink $`\lambda_{k+1} = \lambda_k \max\!\left(\frac{1}{3},\, 1 - (2\rho_{\text{LM}} - 1)^3\right)`$.
- Otherwise: reject the step and grow $`\lambda_{k+1} = \lambda_k \cdot \nu_k`$ with $`\nu_{k+1} = 2\nu_k`$.

At convergence ($`\|\Delta\mathbf{x}\|_{\text{scaled}} < 10^{-12}`$ or $`|\Delta\chi^2|/\chi^2 < 10^{-12}`$), the formal $`6 \times 6`$ covariance matrix and reduced chi-square are

$$
\mathbf{P}_{\text{cov}} = \mathbf{N}^{-1} = \left(\mathbf{J}^\top \mathbf{W} \mathbf{J}\right)^{-1}, \qquad \chi^2_\nu = \frac{\chi^2}{2m - 6}.
$$

### 7.3 Automated Outlier Rejection

Outliers are identified via the studentized / Mahalanobis residual test (Carpino et al. 2003). For observation $i$, the post-fit residual covariance is $`\mathbf{C}_{\nu,i} = \mathbf{R}_i - \mathbf{H}_{0,i}\mathbf{P}_{\text{cov}}\mathbf{H}_{0,i}^\top`$ (or $`\mathbf{R}_i`$ in the conservative pre-fit form). The normalized residual statistic

$$
\chi_i^2 = \boldsymbol{\nu}_i^\top \mathbf{W}_i \boldsymbol{\nu}_i \quad \text{or} \quad \tilde{\chi}_i^2 = \boldsymbol{\nu}_i^\top \mathbf{C}_{\nu,i}^{-1} \boldsymbol{\nu}_i
$$

is compared against a threshold $`\tau_{\text{rej}}^2`$ (default $`\tau_{\text{rej}} = 3.0\sigma`$, or $`\chi^2_{2, 1-\alpha}`$ quantile); observations exceeding the threshold are masked (`active = false`) and the fit is refined, with recovery re-checking masked observations once the fit stabilizes.

---

## 8. Bayesian Statistical Ranging & Jeffreys Prior

For short observational arcs (hours to days), the observation-to-orbit mapping is strongly nonlinear and the orbital posterior is severely non-Gaussian—rendering linearized covariance ellipses invalid. **Statistical Ranging** (Virtanen, Muinonen & Bowell 2001; Muinonen et al. 2001; Granvik et al. 2009) samples the exact nonlinear Bayesian posterior directly.

### 8.1 Bayesian Posterior & Jeffreys Prior

By Bayes' theorem, the posterior probability density over orbital elements $`\mathbf{P} \in \mathbb{R}^6`$ given astrometry $`\boldsymbol{\psi}`$ is

$$
p_{\text{post}}(\mathbf{P} \mid \boldsymbol{\psi}) \propto p_{\text{pr}}(\mathbf{P})\,\mathcal{L}(\boldsymbol{\psi} \mid \mathbf{P}) = p_{\text{pr}}(\mathbf{P})\,\exp\!\left[-\frac{1}{2}\chi^2(\mathbf{P})\right].
$$

A naive uniform prior in Keplerian elements is not invariant under reparameterization (e.g., Keplerian vs. Cartesian vs. Cometary). To achieve **exact parameterization invariance**, `statorb` supports the **Jeffreys prior** (Muinonen et al. 2001; Granvik et al. 2009):

$$
p_J(\mathbf{P}) \propto \sqrt{\det \mathbf{I}(\mathbf{P})} = \sqrt{\det\!\left(\mathbf{J}(\mathbf{P})^\top \mathbf{W}\,\mathbf{J}(\mathbf{P})\right)},
$$

where $`\mathbf{I}(\mathbf{P})`$ is the $`6 \times 6`$ Fisher information matrix evaluated at $`\mathbf{P}`$. Under any smooth bijection $`\tilde{\mathbf{P}} = \mathbf{g}(\mathbf{P})`$, the Fisher matrix transforms as $`\mathbf{I}(\tilde{\mathbf{P}}) = \left(\frac{\partial \mathbf{P}}{\partial \tilde{\mathbf{P}}}\right)^\top \mathbf{I}(\mathbf{P}) \left(\frac{\partial \mathbf{P}}{\partial \tilde{\mathbf{P}}}\right)`$, so

$$
p_J(\tilde{\mathbf{P}})\,d\tilde{\mathbf{P}} = \sqrt{\det \mathbf{I}(\tilde{\mathbf{P}})}\,d\tilde{\mathbf{P}} = \sqrt{\det \mathbf{I}(\mathbf{P})}\left|\det\frac{\partial \mathbf{P}}{\partial \tilde{\mathbf{P}}}\right|\,d\tilde{\mathbf{P}} = p_J(\mathbf{P})\,d\mathbf{P},
$$

proving strict coordinate invariance of posterior probabilities (such as Earth-impact probabilities or NEO/MBA/TNO class posteriors).

### 8.2 Topocentric Ranging Coordinate Transform & Volume Element

Select two well-separated anchor observations $(A, B)$ at epochs $`t_A < t_B`$ (typically first and last observation). Introduce the 6-dimensional topocentric coordinate vector

$$
\mathbf{q}_{\text{rng}} = (\rho_A, \rho_B, \alpha_A, \delta_A, \alpha_B, \delta_B)^\top,
$$

where $`\rho_A, \rho_B > 0`$ are the unknown topocentric distances at $`t_A, t_B`$, and $`(\alpha_A, \delta_A), (\alpha_B, \delta_B)`$ are perturbed around the measured astrometry using their exact $`2 \times 2`$ Gaussian error blocks $`\mathbf{R}_A, \mathbf{R}_B`$.

1. Form the heliocentric positions (with iterative light-time shift $`t'_k = t_k - \rho_k/c`$):
   $$
   \mathbf{r}_k = \mathbf{r}_{\text{obs}}(t_k) + \rho_k\,\hat{\mathbf{u}}(\alpha_k, \delta_k), \qquad k \in \{A, B\}.
   $$
2. Solve the two-point BVP $`(\mathbf{r}_A, t'_A; \mathbf{r}_B, t'_B) \mapsto \mathbf{x}(t'_A) \mapsto \mathbf{P}`$ (Section 6; refined with N-body shooting when `dyn_model = "N"`).
3. Propagate $`\mathbf{P}`$ to all remaining observations $`i \notin \{A, B\}`$ and evaluate the full $`\chi^2(\mathbf{P})`$.

Because proposals are drawn in $`\mathbf{q}_{\text{rng}}`$ with proposal density $`q(\mathbf{q}_{\text{rng}})`$, transforming back to orbital-element space $`\mathbf{P}`$ introduces the exact **Jacobian volume element**:

$$
J_p(\mathbf{q}_{\text{rng}}) = \left|\det \frac{\partial \mathbf{P}}{\partial \mathbf{q}_{\text{rng}}}\right| = \left|\det \frac{\partial \mathbf{P}}{\partial \mathbf{x}}\right| \cdot \left|\det \frac{\partial \mathbf{x}}{\partial \mathbf{q}_{\text{rng}}}\right|.
$$

In importance-sampled Monte Carlo ranging with uniform range sampling in $`[\rho_{\min}, \rho_{\max}]`$ (or log-uniform sampling where $`q(\rho) \propto \rho^{-1}`$), the importance weight of trial orbit $k$ is

$$
w_k \propto \frac{p_{\text{pr}}(\mathbf{P}_k)\,J_p(\mathbf{q}_{\text{rng},k})}{q(\rho_{A,k}, \rho_{B,k})}\,\exp\!\left[-\frac{1}{2}\left(\chi^2(\mathbf{P}_k) - \chi^2_{\min}\right)\right] \cdot \exp\!\left[+\frac{1}{2}\left(\chi^2_{A,k} + \chi^2_{B,k}\right)\right],
$$

where the final factor divides out the Gaussian proposal density already used to draw $`(\alpha_A, \delta_A, \alpha_B, \delta_B)`$ so anchor residuals are not double-counted.

### 8.3 Ranging Algorithm Variants

`statorb` implements all four statistical ranging families, parallelized across CPU cores with Rayon using deterministic stream-split `ChaCha` PRNGs:

1. **Monte Carlo (MC) Ranging:** Draws $`(\rho_A, \rho_B)`$ uniformly (or log-uniformly) within user-specified bounds, retains orbits with $`\Delta\chi^2 = \chi^2 - \chi^2_{\min} \le \Delta\chi^2_{\max}`$ (e.g., $`\Delta\chi^2_{\max} \approx 22.46`$ for $`99.9\%`$ of $`\chi^2_6`$), and assigns importance weights $`w_k`$.
2. **Automatic Ranging:** Performs an adaptive coarse-to-fine scan over $`(\rho_A, \dot{\rho}_A)`$ or $`(\rho_A, \rho_B)`$ to automatically bracket the acceptable $`\Delta\chi^2`$ domain without manual range-bound tuning, then runs dense importance sampling over the bracketed envelope.
3. **Stepwise Ranging:** Assimilates observations sequentially in chronological batches $`t_1, \dots, t_{m_1} \subset \dots \subset t_m`$, pruning and re-ranging around the surviving range envelope at each stage—dramatically improving efficiency for moderate-arc objects where the acceptable $`(\rho_A, \rho_B)`$ strip is razor-thin.
4. **MCMC Ranging & Random-Walk Ranging (Oszkiewicz et al. 2009):** Runs a Metropolis–Hastings Markov chain directly in $`\mathbf{q}_{\text{rng}}`$ with proposal $`\mathbf{q}' = \mathbf{q} + \boldsymbol{\eta}`$, $`\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \mathbf{\Sigma}_{\text{prop}})`$ (symmetric proposal) and acceptance probability:
   $$
   \alpha_{\text{MH}}(\mathbf{q} \to \mathbf{q}') = \min\!\left(1,\; \frac{p_{\text{pr}}(\mathbf{P}')\,J_p(\mathbf{q}')}{p_{\text{pr}}(\mathbf{P})\,J_p(\mathbf{q})}\,\exp\!\left[-\frac{1}{2}\left(\chi^2(\mathbf{P}') - \chi^2(\mathbf{P})\right)\right]\right).
   $$
   Random-walk ranging proposes $`(\rho_A, \Delta\rho)`$ steps along the strong $`(\rho_A, \rho_B)`$ correlation ridge to achieve high acceptance rates ($`\sim 23.4\%`$) across narrow curved manifolds.

---

## 9. Volume of Variation (VoV), VOMCMC, Adaptive MCMC Mass Estimation & Linking

### 9.1 Phase-Space Volume of Variation (VoV)

When an observational arc is intermediate (neither ultra-short nor fully linear), the posterior occupies a curved banana-shaped tube around the **Line of Variation (LOV)**—the weakest eigenvector of $`\mathbf{I}(\mathbf{P}_{\text{LS}})`$. Following Muinonen et al. (2006), **VoV** maps a 6-dimensional Gaussian sample $`\mathbf{u} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_6)`$ onto the nonlinear manifold:

1. Compute the best-fit orbit $`\mathbf{P}^*`$ and eigendecomposition of the covariance $`\mathbf{P}_{\text{cov}} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^\top`$ (ordered $`\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_6`$).
2. March along the 1D weak-direction LOV parameter $`\sigma \in [-\sigma_{\max}, +\sigma_{\max}]`$ by constraining the weak coordinate and solving a 5-parameter constrained differential correction at each LOV node $`\mathbf{P}_{\text{LOV}}(\sigma)`$.
3. At each LOV node, construct the local 5D orthogonal covariance $`\mathbf{P}_\perp(\sigma)`$ from the local normal matrix.
4. Sample points $`\mathbf{P}(\sigma, \mathbf{u}_\perp)`$ across the full 6D curvilinear tube and reweight each sample by the exact nonlinear likelihood ratio and local metric determinant:
   $$
   w_k \propto \frac{p_{\text{pr}}(\mathbf{P}_k)\,\sqrt{\det \mathbf{P}_\perp(\sigma_k)}}{\exp\!\left(-\tfrac{1}{2}\|\mathbf{u}_k\|^2\right)}\,\exp\!\left[-\frac{1}{2}\chi^2(\mathbf{P}_k)\right].
   $$

### 9.2 Virtual Observation MCMC (VOMCMC)

**VOMCMC** (Muinonen et al. 2012) bridges Statistical Ranging and classical MCMC by using two **virtual observations** $`(\tilde{\alpha}_1, \tilde{\delta}_1, \rho_1)`$ and $`(\tilde{\alpha}_2, \tilde{\delta}_2, \rho_2)`$ at two arbitrary reference epochs $`(t_1, t_2)`$—decoupled from any specific noisy raw data points—as the 6D sampling coordinates $`\mathbf{v}_{\text{VO}} \in \mathbb{R}^6`$:

1. A preliminary phase estimates the $`6 \times 6`$ empirical covariance $`\mathbf{C}_{\text{VO}}`$ of acceptable virtual-observation states via short burn-in ranging/MCMC.
2. A production Metropolis–Hastings chain proposes $`\mathbf{v}'_{\text{VO}} \sim \mathcal{N}(\mathbf{v}_{\text{VO}}, s_d^2 \mathbf{C}_{\text{VO}})`$ (with optimal Gelman–Roberts scaling $`s_d = 2.38/\sqrt{6}`$), converts $`\mathbf{v}'_{\text{VO}} \to \mathbf{P}'`$ via the BVP solver, evaluates the full N-body $`\chi^2(\mathbf{P}')`$ against all real observations, and accepts via the exact Jacobian-corrected Metropolis ratio $`\alpha_{\text{MH}}`$.

Because $`\mathbf{C}_{\text{VO}}`$ naturally aligns with the curved range–angle correlation ridge, VOMCMC mixes efficiently across both short-arc and multi-apparition datasets.

### 9.3 Adaptive MCMC Asteroid Mass Estimation (AM, RAM, ASWAM, GASWAM)

When a massive perturbing asteroid of unknown mass $`M_p`$ experiences one or more close gravitational encounters with $K$ massless test asteroids, its mass is inferred jointly with the orbits of all $K$ test asteroids (and optionally the perturber itself). Following **Siltala & Granvik (2020)**, define the joint parameter vector of dimension $d = 6K + 1$ (or $6K + 7$):

$$
\boldsymbol{\theta} = \left(\mathbf{x}^{(1)}_0, \dots, \mathbf{x}^{(K)}_0, M_p\right)^\top \in \mathbb{R}^d, \qquad M_p \ge 0.
$$

Given astrometry $`\{\boldsymbol{\psi}^{(j)}\}_{j=1}^K`$ across all test asteroids, the joint log-likelihood is

$$
\ln \mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{2}\sum_{j=1}^{K} \chi^2_j\!\left(\mathbf{x}^{(j)}_0, M_p\right),
$$

where each likelihood evaluation integrates the perturber and all $K$ test asteroids through the encounter epochs in the N-body IAS15 force model with perturber gravitational parameter $`\mu_p = G M_p`$.

To sample strongly correlated, high-dimensional ($`d = 7\text{ to }30+`$) posteriors without hand-tuning proposal covariances, `statorb` implements four adaptive Metropolis–Hastings schemes (proposing $`\boldsymbol{\theta}' = \boldsymbol{\theta}_n + \mathbf{S}_n \mathbf{u}_n`$, $`\mathbf{u}_n \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)`$, with acceptance probability $`\alpha_n = \min(1, \pi(\boldsymbol{\theta}')/\pi(\boldsymbol{\theta}_n))`$):

| Algorithm | Covariance / Scale Update Rule | Reference |
| :--- | :--- | :--- |
| **AM** (Adaptive Metropolis) | $`\mathbf{\Sigma}_n = s_d \mathrm{Cov}(\boldsymbol{\theta}_0, \dots, \boldsymbol{\theta}_n) + s_d \epsilon \mathbf{I}_d`$, $`s_d = 2.38^2/d`$, Cholesky $`\mathbf{S}_n \mathbf{S}_n^\top = \mathbf{\Sigma}_n`$ | Haario et al. (2001) |
| **RAM** (Robust Adaptive Metropolis) | Rank-1 Cholesky update targeting $`\alpha^* = 0.234`$: $`\mathbf{S}_{n+1}\mathbf{S}_{n+1}^\top = \mathbf{S}_n \left(\mathbf{I}_d + \eta_n (\alpha_n - \alpha^*)\frac{\mathbf{u}_n \mathbf{u}_n^\top}{\Vert \mathbf{u}_n\Vert ^2}\right)\mathbf{S}_n^\top`$, with $`\eta_n = n^{-\gamma}`$ ($`\gamma \in (0.5, 1]`$) | Vihola (2012) |
| **ASWAM** (Adaptive Scaling Within AM) | Combines AM empirical covariance $`\mathbf{\Sigma}_n`$ with Robbins–Monro log-scale adaptation $`\ln s_{n+1} = \ln s_n + \eta_n (\alpha_n - \alpha^*)`$ | Andrieu & Thoms (2008) |
| **GASWAM** (Global ASWAM) | Extends ASWAM with a global adaptation factor and multi-chain / burn-in covariance preconditioning tailored to asteroid close-encounter mass posteriors | Siltala & Granvik (2020) |

All four schemes satisfy diminishing adaptation ($`\eta_n \to 0`$) and bounded convergence, preserving the exact target posterior $`\pi(\boldsymbol{\theta})`$. Convergence is monitored via the split Gelman–Rubin $`\hat{R}`$ statistic across parallel chains.

### 9.4 Tracklet & Orbit Linking Metrics

To associate separate discovery tracklets or identify linkages across apparitions, `statorb` provides both deterministic orbital similarity criteria and rigorous Bayesian posterior overlap metrics:

1. **Southworth–Hawkins $`D_{\text{SH}}`$ Criterion:**
   $$
   D_{\text{SH}}^2 = (e_2 - e_1)^2 + (q_2 - q_1)^2 + \left(2\sin\frac{I_{21}}{2}\right)^2 + \left(\frac{e_1 + e_2}{2}\right)^2 \left(2\sin\frac{\Pi_{21}}{2}\right)^2,
   $$
   where $`I_{21}`$ is the mutual orbital inclination ($`\cos I_{21} = \cos i_1\cos i_2 + \sin i_1\sin i_2\cos(\Omega_2 - \Omega_1)`$) and $`\Pi_{21}`$ is the angle between perihelion directions measured along the orbits.
2. **Drummond $D'$ Criterion:** Scale-normalized version replacing $`(q_2 - q_1)`$ with $`(q_2 - q_1)/(q_1 + q_2)`$ and $`(e_2 - e_1)`$ with $`(e_2 - e_1)/(e_1 + e_2)`$.
3. **Covariance Mahalanobis Distance:** Given two orbits $`(\mathbf{p}_1, \mathbf{P}_1)`$ and $`(\mathbf{p}_2, \mathbf{P}_2)`$ propagated to a common epoch $`t_c`$:
   $$
   d_M^2 = (\mathbf{p}_1 - \mathbf{p}_2)^\top \left(\mathbf{P}_1 + \mathbf{P}_2\right)^{-1} (\mathbf{p}_1 - \mathbf{p}_2) \sim \chi^2_6 \quad (\text{under } H_0:\text{ same object}).
   $$
4. **Bayesian Posterior Overlap / Attribution (Granvik & Muinonen 2005):** Given two ranging ensembles $`\{(\mathbf{P}_k^{(1)}, w_k^{(1)})\}`$ and $`\{(\mathbf{P}_l^{(2)}, w_l^{(2)})\}`$ propagated to a common epoch, linkage candidacy is quantified by the joint evidence / Bayes factor $`B_{12} = \int \frac{p_1(\mathbf{P}) p_2(\mathbf{P})}{p_{\text{pr}}(\mathbf{P})}\,d\mathbf{P}`$, followed by a joint N-body differential correction verifying $`\chi^2_\nu \approx 1`$ across the combined arc.
