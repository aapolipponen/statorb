"""Drop-in compatibility tests replicating legacy OpenOrb python/pyoorb/test.py."""

from __future__ import annotations

import numpy as np
import pytest

from statorb.compat import pyoorb


def _build_legacy_test_orbits_and_covs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact orbits, covariances, and ephemeris dates from legacy pyoorb/test.py."""
    orbits = np.zeros([3, 12], dtype=np.double, order="F")
    orbits[0][0] = 1.0
    orbits[0][1] = 1.853233422926951e00
    orbits[0][2] = 3.871022198610788e-01
    orbits[0][3] = 6.474397461946572e00
    orbits[0][4] = 2.122138159851688e02
    orbits[0][5] = 1.602711715213041e02
    orbits[0][6] = 3.372535412461616e01
    for i in range(3, 7):
        orbits[0][i] = np.radians(orbits[0][i])
    orbits[0][7] = 3.0  # KEP
    orbits[0][8] = 55200.0
    orbits[0][9] = 3.0  # TT
    orbits[0][10] = 21.541
    orbits[0][11] = 0.15

    orbits[1][0] = 2.0
    orbits[2][0] = 3.0
    for i in range(1, 12):
        orbits[1][i] = orbits[0][i]
        orbits[2][i] = orbits[0][i]

    covariances = np.zeros([3, 6, 6], order="F")
    covariances[0][0][:] = [
        1.59357530e-06,
        4.54646999e-07,
        5.59222797e-06,
        -3.87304158e-06,
        -3.54135866e-07,
        -4.31574921e-05,
    ]
    covariances[0][1][:] = [
        4.54646999e-07,
        1.29710940e-07,
        1.59544037e-06,
        -1.10495903e-06,
        -1.00707885e-07,
        -1.23129696e-05,
    ]
    covariances[0][2][:] = [
        5.59222797e-06,
        1.59544037e-06,
        1.96320645e-05,
        -1.36008250e-05,
        -1.34577989e-06,
        -1.51404682e-04,
    ]
    covariances[0][3][:] = [
        -3.87304158e-06,
        -1.10495903e-06,
        -1.36008250e-05,
        9.42766927e-06,
        9.60529697e-07,
        1.04844563e-04,
    ]
    covariances[0][4][:] = [
        -3.54135866e-07,
        -1.00707885e-07,
        -1.34577989e-06,
        9.60529697e-07,
        2.72099434e-06,
        8.49016456e-06,
    ]
    covariances[0][5][:] = [
        -4.31574921e-05,
        -1.23129696e-05,
        -1.51404682e-04,
        1.04844563e-04,
        8.49016456e-06,
        1.16925907e-03,
    ]
    for i in range(6):
        for j in range(6):
            covariances[1][i][j] = covariances[0][i][j]
            covariances[2][i][j] = covariances[0][i][j]

    ephem_dates = np.zeros([2, 2], dtype=np.double, order="F")
    ephem_dates[0][:] = [55148.0, 1.0]  # UTC
    ephem_dates[1][:] = [55150.0, 1.0]
    return orbits, covariances, ephem_dates


def test_legacy_pyoorb_full_workflow() -> None:
    """Replicate every single call of legacy python/pyoorb/test.py."""
    assert pyoorb.pyoorb.oorb_init("") == 0
    # Legacy .dat filename should also gracefully succeed via analytical fallback
    assert pyoorb.pyoorb.oorb_init("/nonexistent/de440.dat") == 0

    orbits, covariances, ephem_dates = _build_legacy_test_orbits_and_covs()
    obscode = "500"

    # 1. Element transformation KEP -> CART -> COM -> KEP
    cart_orb, err = pyoorb.pyoorb.oorb_element_transformation(
        in_orbits=orbits, in_element_type=1
    )
    assert err == 0
    assert cart_orb.shape == (3, 12)
    assert np.all(cart_orb[:, 7] == 1.0)
    np.testing.assert_allclose(cart_orb[0, 1:7], cart_orb[1, 1:7])
    np.testing.assert_allclose(cart_orb[:, 10:12], orbits[:, 10:12])

    com_orb, err = pyoorb.pyoorb.oorb_element_transformation(
        in_orbits=cart_orb, in_element_type=2
    )
    assert err == 0
    assert np.all(com_orb[:, 7] == 2.0)

    kep_back, err = pyoorb.pyoorb.oorb_element_transformation(
        in_orbits=com_orb, in_element_type=3
    )
    assert err == 0
    np.testing.assert_allclose(kep_back[:, 1:7], orbits[:, 1:7], rtol=1e-10, atol=1e-10)

    # 2. Propagation N-body & 2-body
    prop_n, err = pyoorb.pyoorb.oorb_propagation(
        in_orbits=orbits, in_epoch=ephem_dates[0], in_dynmodel="N"
    )
    assert err == 0
    assert prop_n.shape == (3, 12)
    assert np.all(prop_n[:, 8] == ephem_dates[0, 0])
    assert np.all(prop_n[:, 9] == ephem_dates[0, 1])
    # H and G preserved
    np.testing.assert_allclose(prop_n[:, 10:12], orbits[:, 10:12])

    prop_2, err = pyoorb.pyoorb.oorb_propagation(
        in_orbits=orbits, in_epoch=ephem_dates[0], in_dynmodel="2"
    )
    assert err == 0
    assert prop_2.shape == (3, 12)
    # 52-day backward propagation: 2-body and N-body should be close in semi-major axis
    np.testing.assert_allclose(prop_n[:, 1], prop_2[:, 1], atol=1e-2)

    # 3. Observer state
    obs_states, err = pyoorb.pyoorb.oorb_observer(
        in_date_ephems=ephem_dates, in_obscode=obscode
    )
    assert err == 0
    assert obs_states.shape == (2, 4)
    np.testing.assert_allclose(obs_states[:, 0], ephem_dates[:, 0])
    assert 0.98 < np.linalg.norm(obs_states[0, 1:4]) < 1.02

    # 4. Ephemeris covariance (14 columns)
    eph_cov, err = pyoorb.pyoorb.oorb_ephemeris_covariance(
        orbits, covariances, obscode, ephem_dates
    )
    assert err == 0
    assert eph_cov.shape == (3, 2, 14)
    assert np.all(np.isfinite(eph_cov))
    # Distance > 0, RA in [0, 360), Dec in [-90, 90], sigma_ra > 0, smaa >= smia > 0
    assert np.all(eph_cov[:, :, 0] > 0.0)
    assert np.all((eph_cov[:, :, 1] >= 0.0) & (eph_cov[:, :, 1] < 360.0))
    assert np.all((eph_cov[:, :, 2] >= -90.0) & (eph_cov[:, :, 2] <= 90.0))
    assert np.all(eph_cov[:, :, 9] > 0.0)
    assert np.all(eph_cov[:, :, 10] > 0.0)
    assert np.all(eph_cov[:, :, 11] >= eph_cov[:, :, 12])
    assert np.all(eph_cov[:, :, 12] > 0.0)

    # 5. Ephemeris basic (11 columns)
    eph_basic, err = pyoorb.pyoorb.oorb_ephemeris_basic(
        in_orbits=orbits,
        in_obscode=obscode,
        in_date_ephems=ephem_dates,
        in_dynmodel="N",
    )
    assert err == 0
    assert eph_basic.shape == (3, 2, 11)
    assert np.all(np.isfinite(eph_basic))

    # 6. Ephemeris full (34 columns), N-body & 2-body
    eph_full_n, err = pyoorb.pyoorb.oorb_ephemeris_full(
        in_orbits=orbits,
        in_obscode=obscode,
        in_date_ephems=ephem_dates,
        in_dynmodel="N",
    )
    assert err == 0
    assert eph_full_n.shape == (3, 2, 34)
    assert np.all(np.isfinite(eph_full_n))

    # Basic columns 0..9 match full columns 0..9, and true anomaly col 10 matches col 33
    np.testing.assert_allclose(eph_basic[:, :, :10], eph_full_n[:, :, :10], atol=1e-12)
    np.testing.assert_allclose(eph_basic[:, :, 10], eph_full_n[:, :, 33], atol=1e-12)
    # Covariance RA/Dec/Delta/Vmag match full ephemeris
    np.testing.assert_allclose(eph_cov[:, :, 0], eph_full_n[:, :, 8], atol=1e-10)
    np.testing.assert_allclose(eph_cov[:, :, 1], eph_full_n[:, :, 1], atol=1e-10)
    np.testing.assert_allclose(eph_cov[:, :, 2], eph_full_n[:, :, 2], atol=1e-10)
    np.testing.assert_allclose(eph_cov[:, :, 3], eph_full_n[:, :, 9], atol=1e-10)

    eph_full_2, err = pyoorb.pyoorb.oorb_ephemeris_full(
        in_orbits=orbits,
        in_obscode=obscode,
        in_date_ephems=ephem_dates,
        in_dynmodel="2",
    )
    assert err == 0
    assert eph_full_2.shape == (3, 2, 34)
    # Over 52 days, 2-body and N-body sky positions should agree within ~0.1 deg
    assert np.max(np.abs(eph_full_n[:, :, 1] - eph_full_2[:, :, 1])) < 0.2
    assert np.max(np.abs(eph_full_n[:, :, 2] - eph_full_2[:, :, 2])) < 0.2

    # Topocentric observatory (Maunakea 568) altitude & lunar phase checks
    eph_568, err = pyoorb.pyoorb.oorb_ephemeris_full(
        in_orbits=orbits[:1],
        in_obscode="568",
        in_date_ephems=ephem_dates,
        in_dynmodel="N",
    )
    assert err == 0
    assert np.all((eph_568[:, :, 22] >= 0.0) & (eph_568[:, :, 22] <= 1.0))  # lunar phase
    assert np.all((eph_568[:, :, 19] >= -90.0) & (eph_568[:, :, 19] <= 90.0))  # object alt

    # 7. Cleanup
    assert pyoorb.pyoorb.oorb_memfree() == 0


def test_pyoorb_readme_example_c_and_f_order() -> None:
    """Verify the exact 3-orbit README.rst example works in both C and F array order."""
    assert pyoorb.pyoorb.oorb_init() == 0
    orbits_c = np.array(
        [
            [0, 1.46905, 0.33435, np.deg2rad(14.3024), np.deg2rad(224.513), np.deg2rad(27.5419), np.deg2rad(324.697), 3, 51544.5, 1, 12.5, 0.15],
            [1, 2.49241, 0.78954, np.deg2rad(7.99749), np.deg2rad(124.587), np.deg2rad(267.104), np.deg2rad(297.655), 3, 51544.5, 1, 6.3, 0.15],
            [2, 2.43064, 0.70177, np.deg2rad(0.52734), np.deg2rad(334.990), np.deg2rad(205.376), np.deg2rad(5.56391), 3, 51544.5, 1, 20.5, 0.15],
        ],
        dtype=np.double,
        order="C",
    )
    orbits_f = np.asfortranarray(orbits_c)

    res_c, err_c = pyoorb.pyoorb.oorb_element_transformation(orbits_c, 1)
    res_f, err_f = pyoorb.pyoorb.oorb_element_transformation(orbits_f, 1)
    assert err_c == 0 and err_f == 0
    np.testing.assert_allclose(res_c, res_f, atol=1e-14)
    # Match README.rst reference Cartesian values for orbit 0:
    # [-1.13248995, -0.12109078, -0.18039837, 0.00581046, -0.01619188, 0.00398214]
    np.testing.assert_allclose(
        res_c[0, 1:7],
        [-1.13248995, -0.12109078, -0.18039837, 0.00581046, -0.01619188, 0.00398214],
        atol=1e-5,
    )
