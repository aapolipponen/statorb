"""statorb: Modern Rust-accelerated statistical & Bayesian Solar System orbit determination."""

from __future__ import annotations

from statorb import compat
from statorb.types import (
    FitResult,
    MassEstimationResult,
    ObservationSet,
    OrbitEnsemble,
)
from statorb._statorb import (
    EphemerisContext,
    __version__,
    apparent_magnitude_hg,
    apparent_magnitude_hg1g2,
    apply_veres2017_weights,
    classify_orbit,
    convert_epoch,
    covariance_sampling,
    differential_correction,
    ephemeris_batch,
    ephemeris_covariance_batch,
    ephemeris_linking,
    fit_hg_phase_curve,
    iso_to_mjd,
    jacobian_elements,
    mass_estimation_mcmc,
    mjd_to_iso,
    moid,
    observation_sampling,
    orbit_linking,
    parse_ades_psv,
    parse_ades_xml,
    parse_des_orbits,
    parse_gaia_csv,
    parse_mpc80,
    parse_mpc80_file,
    parse_mpcorb,
    parse_oorb_conf,
    propagate_batch,
    simplex_optimize,
    solve_lambert,
    statistical_ranging,
    tisserand_parameter,
    transform_elements,
    virtual_observation_mcmc,
    volume_of_variation,
    write_ades_psv,
    write_ades_xml,
    write_mpc80,
)

BIBTEX_CITATIONS = r"""@software{lipponen2026_statorb,
  author       = {Lipponen, Aapo},
  title        = {{statorb: Modern Rust-Accelerated Statistical and Bayesian Solar System Orbit Determination}},
  year         = {2026},
  version      = {0.1.0},
  license      = {MIT}
}

@article{granvik2009_openorb,
  author       = {Granvik, Mikael and Virtanen, Jenni and Oszkiewicz, Dagmara and Muinonen, Karri},
  title        = {{OpenOrb: Open-source asteroid orbit computation software including statistical ranging}},
  journal      = {Meteoritics \& Planetary Science},
  year         = {2009},
  volume       = {44},
  number       = {12},
  pages        = {1853--1861},
  doi          = {10.1111/j.1945-5100.2009.tb01994.x}
}

@article{virtanen2001_ranging,
  author       = {Virtanen, Jenni and Muinonen, Karri and Bowell, Edward},
  title        = {{Statistical Ranging of Asteroid Orbits}},
  journal      = {Icarus},
  year         = {2001},
  volume       = {154},
  number       = {2},
  pages        = {412--431},
  doi          = {10.1006/icar.2001.6592}
}

@article{muinonen2006_vov,
  author       = {Muinonen, Karri and Virtanen, Jenni and Granvik, Mikael and Laakso, Teemu},
  title        = {{Asteroid orbits using phase-space volumes of variation}},
  journal      = {Monthly Notices of the Royal Astronomical Society},
  year         = {2006},
  volume       = {368},
  number       = {2},
  pages        = {809--818},
  doi          = {10.1111/j.1365-2966.2006.10168.x}
}

@article{oszkiewicz2009_mcmc,
  author       = {Oszkiewicz, Dagmara and Muinonen, Karri and Virtanen, Jenni and Granvik, Mikael},
  title        = {{Asteroid orbital ranging using Markov-Chain Monte Carlo}},
  journal      = {Meteoritics \& Planetary Science},
  year         = {2009},
  volume       = {44},
  number       = {12},
  pages        = {1897--1904},
  doi          = {10.1111/j.1945-5100.2009.tb01999.x}
}

@article{siltala2020_mass,
  author       = {Siltala, Lauri and Granvik, Mikael},
  title        = {{Asteroid mass estimation with the robust adaptive Metropolis algorithm}},
  journal      = {Astronomy \& Astrophysics},
  year         = {2020},
  volume       = {633},
  pages        = {A46},
  doi          = {10.1051/0004-6361/201935608}
}

@article{rein2015_ias15,
  author       = {Rein, Hanno and Spiegel, David S.},
  title        = {{IAS15: a fast, adaptive, high-order integrator for gravitational dynamics, accurate to machine precision over a billion orbits}},
  journal      = {Monthly Notices of the Royal Astronomical Society},
  year         = {2015},
  volume       = {446},
  number       = {2},
  pages        = {1424--1437},
  doi          = {10.1093/mnras/stu2164}
}"""


def cite(print_bibtex: bool = True) -> str:
    """Return (and optionally print) BibTeX citations for statorb and foundational methods."""
    if print_bibtex:
        print(BIBTEX_CITATIONS)
    return BIBTEX_CITATIONS


__all__ = [
    "__version__",
    "BIBTEX_CITATIONS",
    "EphemerisContext",
    "FitResult",
    "MassEstimationResult",
    "ObservationSet",
    "OrbitEnsemble",
    "apparent_magnitude_hg",
    "apparent_magnitude_hg1g2",
    "apply_veres2017_weights",
    "cite",
    "classify_orbit",
    "compat",
    "convert_epoch",
    "covariance_sampling",
    "differential_correction",
    "ephemeris_batch",
    "ephemeris_covariance_batch",
    "ephemeris_linking",
    "fit_hg_phase_curve",
    "iso_to_mjd",
    "jacobian_elements",
    "mass_estimation_mcmc",
    "mjd_to_iso",
    "moid",
    "observation_sampling",
    "orbit_linking",
    "parse_ades_psv",
    "parse_ades_xml",
    "parse_des_orbits",
    "parse_gaia_csv",
    "parse_mpc80",
    "parse_mpc80_file",
    "parse_mpcorb",
    "parse_oorb_conf",
    "propagate_batch",
    "simplex_optimize",
    "solve_lambert",
    "statistical_ranging",
    "tisserand_parameter",
    "transform_elements",
    "virtual_observation_mcmc",
    "volume_of_variation",
    "write_ades_psv",
    "write_ades_xml",
    "write_mpc80",
]
