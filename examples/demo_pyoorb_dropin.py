#!/usr/bin/env python3
"""Migrating legacy ``pyoorb`` code to statorb is a one-line change.

Before (Fortran OpenOrb + f2py)::

    import pyoorb as oo

After (statorb, Rust, thread-safe, ``pip install statorb``)::

    from statorb.compat import pyoorb as oo

Everything below is unchanged legacy ``pyoorb`` code: the same 12-column orbit
arrays, integer element-type / time-scale codes, (result, error) return
tuples and output column layouts. ``oorb_init`` loads ``$STATORB_BSP`` (a JPL
``.bsp``) if set, otherwise the built-in analytical ephemeris.
"""

from __future__ import annotations

import numpy as np

from statorb.compat import pyoorb as oo  # was: import pyoorb as oo


def check(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"{what} failed with error code {err}")


def main() -> None:
    check(oo.pyoorb.oorb_init(), "oorb_init")

    # Legacy layout: [id, 6 elements, element type, epoch, time scale, H, G].
    # Element type 3 = KEP (a, e, i, Omega, omega, M; angles in radians), time scale 3 = TT.
    orbits = np.zeros((2, 12), dtype=np.double, order="F")
    orbits[0] = [1, 2.7660, 0.0785, np.radians(10.588), np.radians(80.27), np.radians(73.73),
                 np.radians(291.4), 3, 61000.0, 3, 3.34, 0.12]
    orbits[1] = [2, 1.4580, 0.2227, np.radians(10.828), np.radians(304.27), np.radians(178.93),
                 np.radians(110.8), 3, 61000.0, 3, 10.4, 0.46]

    # 1. Element transformations (1 = CART, 2 = COM, 3 = KEP, ..., 6 = EQU).
    cart, err = oo.pyoorb.oorb_element_transformation(in_orbits=orbits, in_element_type=1)
    check(err, "oorb_element_transformation")
    com, err = oo.pyoorb.oorb_element_transformation(in_orbits=orbits, in_element_type=2)
    check(err, "oorb_element_transformation")
    print("Cartesian (AU, AU/d):\n", np.array2string(cart[:, 1:7], precision=6))
    print("Cometary q (AU), Tp (MJD TT):", [(round(r[1], 6), round(r[6], 4)) for r in com])

    # 2. N-body propagation by 100 days.
    new_epoch = np.array([61100.0, 3], dtype=np.double, order="F")
    prop, err = oo.pyoorb.oorb_propagation(in_orbits=orbits, in_epoch=new_epoch, in_dynmodel="N")
    check(err, "oorb_propagation")
    print("\nPropagated to MJD 61100 TT (N-body):")
    for row in prop:
        print(f"  id {int(row[0])}: a = {row[1]:.6f} AU, e = {row[2]:.6f}, M = {np.degrees(row[6]):.4f} deg")

    # 3. Topocentric ephemerides from Rubin Observatory (X05), one per day (UTC = 1).
    dates = np.array([[61000.0 + d, 1] for d in range(5)], dtype=np.double, order="F")
    eph, err = oo.pyoorb.oorb_ephemeris_basic(
        in_orbits=orbits, in_obscode="X05", in_date_ephems=dates, in_dynmodel="N"
    )
    check(err, "oorb_ephemeris_basic")
    print("\nEphemeris (MJD, RA deg, Dec deg, Delta AU, V) for id 1:")
    for row in eph[0]:
        print(f"  {row[0]:.1f}  {row[1]:11.6f}  {row[2]:+10.6f}  {row[8]:.6f}  {row[9]:5.2f}")

    # 4. Covariance mapping to the sky plane (14-column legacy layout).
    sig = np.array([1e-7, 1e-7, np.radians(1e-5), np.radians(1e-5), np.radians(1e-5), np.radians(1e-5)])
    covs = np.zeros((2, 6, 6), dtype=np.double, order="F")
    covs[0] = covs[1] = np.diag(sig**2)  # Keplerian covariance, mapped by the analytical Jacobian
    ecov, err = oo.pyoorb.oorb_ephemeris_covariance(
        in_orbits=orbits, in_covariances=covs, in_obscode="X05", in_date_ephems=dates, in_dynmodel="N"
    )
    check(err, "oorb_ephemeris_covariance")
    print("\n1-sigma sky-plane ellipse for id 1 (sigma_RA*cosDec\", sigma_Dec\", smaj', smin', PA deg):")
    for row in ecov[0]:
        print(f"  MJD {row[4]:.1f}: {row[9]:.4f}  {row[10]:.4f}  {row[11]:.5f}  {row[12]:.5f}  {row[13]:7.2f}")

    oo.pyoorb.oorb_memfree()


if __name__ == "__main__":
    main()
