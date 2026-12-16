"""Typed, ergonomic Python data and result classes for statorb."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from statorb._statorb import (
    apply_veres2017_weights as _apply_veres2017_weights,
    parse_ades_psv as _parse_ades_psv,
    parse_ades_xml as _parse_ades_xml,
    parse_gaia_csv as _parse_gaia_csv,
    parse_mpc80 as _parse_mpc80,
    parse_mpc80_file as _parse_mpc80_file,
    transform_elements as _transform_elements,
    write_ades_psv as _write_ades_psv,
    write_ades_xml as _write_ades_xml,
    write_mpc80 as _write_mpc80,
)

AU_KM: float = 149_597_870.7
_ARCSEC_TO_RAD: float = math.pi / (180.0 * 3600.0)


def _as_1d_f64(value: Any, length: int | None = None, default: float | None = None) -> np.ndarray:
    if value is None:
        if length is None or default is None:
            raise ValueError("Missing required 1D float array value")
        return np.full(length, default, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        if length is None:
            return arr.reshape(1)
        return np.full(length, float(arr), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D float array, got shape {arr.shape}")
    if length is not None and arr.shape[0] != length:
        raise ValueError(f"Expected array of length {length}, got {arr.shape[0]}")
    return arr.copy()


def _as_1d_bool(value: Any, length: int, default: bool) -> np.ndarray:
    if value is None:
        return np.full(length, default, dtype=bool)
    arr = np.asarray(value, dtype=bool)
    if arr.ndim == 0:
        return np.full(length, bool(arr), dtype=bool)
    if arr.ndim != 1 or arr.shape[0] != length:
        raise ValueError(f"Expected 1D bool array of length {length}, got shape {arr.shape}")
    return arr.copy()


def _as_opt_list(value: Any, length: int) -> list[Any]:
    if value is None:
        return [None] * length
    items = list(value)
    if len(items) != length:
        raise ValueError(f"Expected sequence of length {length}, got {len(items)}")
    return items


@dataclass
class ObservationSet:
    """Structured container for optical/spacecraft astrometric observations of a single body."""

    designation: str
    epoch_mjd_tt: np.ndarray
    ra_rad: np.ndarray
    dec_rad: np.ndarray
    sigma_ra_rad: np.ndarray
    sigma_dec_rad: np.ndarray
    corr_ra_dec: np.ndarray
    obs_code: list[str]
    mag: list[float | None]
    mag_band: list[str | None]
    mag_sigma: list[float | None]
    catalog_code: list[str | None]
    observer_offset_au: list[list[float] | None]
    observer_offset_is_heliocentric: list[bool]
    active: np.ndarray

    def __len__(self) -> int:
        return int(self.epoch_mjd_tt.shape[0])

    @property
    def n_active(self) -> int:
        """Number of active (non-rejected) observations."""
        return int(np.count_nonzero(self.active))

    @property
    def arc_days(self) -> float:
        """Observed time span in days across active observations."""
        active_epochs = self.epoch_mjd_tt[np.asarray(self.active, dtype=bool)]
        if active_epochs.size < 2:
            return 0.0
        return float(np.max(active_epochs) - np.min(active_epochs))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | ObservationSet) -> ObservationSet:
        """Construct an ``ObservationSet`` from an statorb observation dictionary."""
        if isinstance(d, cls):
            return cls.from_dict(d.to_dict())

        epoch_mjd_tt = _as_1d_f64(d["epoch_mjd_tt"])
        n = int(epoch_mjd_tt.shape[0])
        ra_rad = _as_1d_f64(d["ra_rad"], length=n)
        dec_rad = _as_1d_f64(d["dec_rad"], length=n)
        sigma_ra_rad = _as_1d_f64(d.get("sigma_ra_rad"), length=n, default=_ARCSEC_TO_RAD)
        sigma_dec_rad = _as_1d_f64(d.get("sigma_dec_rad"), length=n, default=_ARCSEC_TO_RAD)
        corr_ra_dec = _as_1d_f64(d.get("corr_ra_dec"), length=n, default=0.0)

        raw_codes = d.get("obs_code")
        if raw_codes is None:
            obs_code = ["500"] * n
        elif isinstance(raw_codes, str):
            obs_code = [raw_codes] * n
        else:
            obs_code = [str(c) for c in raw_codes]
            if len(obs_code) != n:
                raise ValueError(f"obs_code length {len(obs_code)} != {n}")

        mag = [None if v is None else float(v) for v in _as_opt_list(d.get("mag"), n)]
        mag_band = [None if v is None else str(v) for v in _as_opt_list(d.get("mag_band"), n)]
        mag_sigma = [None if v is None else float(v) for v in _as_opt_list(d.get("mag_sigma"), n)]
        catalog_code = [
            None if v is None else str(v) for v in _as_opt_list(d.get("catalog_code"), n)
        ]

        raw_offsets = _as_opt_list(d.get("observer_offset_au"), n)
        observer_offset_au: list[list[float] | None] = []
        for off in raw_offsets:
            if off is None:
                observer_offset_au.append(None)
            else:
                vec = [float(c) for c in off]
                if len(vec) != 3:
                    raise ValueError(f"observer_offset_au entry must have length 3, got {len(vec)}")
                observer_offset_au.append(vec)

        raw_helio = d.get("observer_offset_is_heliocentric")
        if raw_helio is None:
            observer_offset_is_heliocentric = [False] * n
        else:
            observer_offset_is_heliocentric = [bool(v) for v in raw_helio]
            if len(observer_offset_is_heliocentric) != n:
                raise ValueError(
                    f"observer_offset_is_heliocentric length "
                    f"{len(observer_offset_is_heliocentric)} != {n}"
                )

        active = _as_1d_bool(d.get("active"), length=n, default=True)
        designation = "" if d.get("designation") is None else str(d["designation"])

        return cls(
            designation=designation,
            epoch_mjd_tt=epoch_mjd_tt,
            ra_rad=ra_rad,
            dec_rad=dec_rad,
            sigma_ra_rad=sigma_ra_rad,
            sigma_dec_rad=sigma_dec_rad,
            corr_ra_dec=corr_ra_dec,
            obs_code=obs_code,
            mag=mag,
            mag_band=mag_band,
            mag_sigma=mag_sigma,
            catalog_code=catalog_code,
            observer_offset_au=observer_offset_au,
            observer_offset_is_heliocentric=observer_offset_is_heliocentric,
            active=active,
        )

    @classmethod
    def from_mpc80(cls, text: str) -> list[ObservationSet]:
        """Parse MPC 80-column astrometry text into a list of ``ObservationSet`` instances."""
        return [cls.from_dict(d) for d in _parse_mpc80(text)]

    @classmethod
    def from_mpc80_file(cls, path: str | os.PathLike[str]) -> list[ObservationSet]:
        """Parse an MPC 80-column astrometry file into a list of ``ObservationSet`` instances."""
        return [cls.from_dict(d) for d in _parse_mpc80_file(os.fspath(path))]

    @classmethod
    def from_ades_psv(cls, text: str) -> list[ObservationSet]:
        """Parse ADES Pipe-Separated Values (PSV) text into a list of ``ObservationSet`` instances."""
        return [cls.from_dict(d) for d in _parse_ades_psv(text)]

    @classmethod
    def from_ades_xml(cls, text: str) -> list[ObservationSet]:
        """Parse ADES XML text into a list of ``ObservationSet`` instances."""
        return [cls.from_dict(d) for d in _parse_ades_xml(text)]

    @classmethod
    def from_gaia_csv(cls, text: str) -> list[ObservationSet]:
        """Parse Gaia DR3/DR4 SSO astrometry CSV text into a list of ``ObservationSet`` instances."""
        return [cls.from_dict(d) for d in _parse_gaia_csv(text)]

    def to_dict(self) -> dict[str, Any]:
        """Convert to the standard dictionary representation accepted by low-level statorb functions."""
        return {
            "designation": self.designation,
            "epoch_mjd_tt": np.asarray(self.epoch_mjd_tt, dtype=np.float64),
            "ra_rad": np.asarray(self.ra_rad, dtype=np.float64),
            "dec_rad": np.asarray(self.dec_rad, dtype=np.float64),
            "sigma_ra_rad": np.asarray(self.sigma_ra_rad, dtype=np.float64),
            "sigma_dec_rad": np.asarray(self.sigma_dec_rad, dtype=np.float64),
            "corr_ra_dec": np.asarray(self.corr_ra_dec, dtype=np.float64),
            "obs_code": list(self.obs_code),
            "mag": list(self.mag),
            "mag_band": list(self.mag_band),
            "mag_sigma": list(self.mag_sigma),
            "catalog_code": list(self.catalog_code),
            "observer_offset_au": [
                None if off is None else [float(c) for c in off] for off in self.observer_offset_au
            ],
            "observer_offset_is_heliocentric": [bool(v) for v in self.observer_offset_is_heliocentric],
            "active": np.asarray(self.active, dtype=bool),
        }

    def to_mpc80(self) -> str:
        """Serialize observations to MPC 80-column format."""
        return _write_mpc80(self.to_dict())

    def to_ades_psv(self) -> str:
        """Serialize observations to ADES Pipe-Separated Values (PSV) format."""
        return _write_ades_psv(self.to_dict())

    def to_ades_xml(self) -> str:
        """Serialize observations to ADES XML format."""
        return _write_ades_xml(self.to_dict())

    def apply_veres2017_weights(self) -> ObservationSet:
        """Return a new ``ObservationSet`` weighted using the Vereš et al. (2017) scheme."""
        return type(self).from_dict(_apply_veres2017_weights(self.to_dict()))

    def to_astropy_table(self) -> Any:
        """Export observations to an ``astropy.table.Table`` (requires ``astropy``)."""
        try:
            from astropy.table import Table
        except ImportError as exc:
            raise ImportError(
                "astropy is required for ObservationSet.to_astropy_table(); "
                "install it with `pip install astropy`"
            ) from exc

        table = Table(
            {
                "epoch_mjd_tt": np.asarray(self.epoch_mjd_tt, dtype=np.float64),
                "ra_rad": np.asarray(self.ra_rad, dtype=np.float64),
                "dec_rad": np.asarray(self.dec_rad, dtype=np.float64),
                "ra_deg": np.rad2deg(self.ra_rad),
                "dec_deg": np.rad2deg(self.dec_rad),
                "sigma_ra_rad": np.asarray(self.sigma_ra_rad, dtype=np.float64),
                "sigma_dec_rad": np.asarray(self.sigma_dec_rad, dtype=np.float64),
                "corr_ra_dec": np.asarray(self.corr_ra_dec, dtype=np.float64),
                "obs_code": list(self.obs_code),
                "mag": list(self.mag),
                "mag_band": list(self.mag_band),
                "mag_sigma": list(self.mag_sigma),
                "catalog_code": list(self.catalog_code),
                "active": np.asarray(self.active, dtype=bool),
            }
        )
        table.meta["designation"] = self.designation
        return table


@dataclass
class OrbitEnsemble:
    """Weighted posterior ensemble of sample orbits (from ranging, VoV, VOMCMC, or covariance sampling)."""

    designation: str
    epoch_mjd_tt: float
    states: np.ndarray
    keplerian: np.ndarray
    chi2: np.ndarray
    weights: np.ndarray
    rho1_au: np.ndarray
    rho2_au: np.ndarray
    best_chi2: float
    n_trials: int
    acceptance_rate: float
    frame: str = "ecliptic"

    def __len__(self) -> int:
        return int(self.states.shape[0])

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | OrbitEnsemble) -> OrbitEnsemble:
        """Construct an ``OrbitEnsemble`` from a dictionary returned by an statorb sampling routine."""
        if isinstance(d, cls):
            return cls.from_dict(d.to_dict())

        states = np.asarray(d["states"], dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != 6:
            raise ValueError(f"states must have shape (K, 6), got {states.shape}")
        k = int(states.shape[0])

        epoch_mjd_tt = float(d["epoch_mjd_tt"])
        frame = str(d.get("frame") or "ecliptic")
        designation = "" if d.get("designation") is None else str(d["designation"])

        if d.get("keplerian") is not None:
            keplerian = np.asarray(d["keplerian"], dtype=np.float64).copy()
            if keplerian.shape != (k, 6):
                raise ValueError(f"keplerian must have shape ({k}, 6), got {keplerian.shape}")
        elif k > 0:
            try:
                keplerian = _transform_elements(
                    states, "cartesian", "keplerian", epoch_mjd_tt, frame=frame
                )
            except Exception:
                keplerian = np.full((k, 6), np.nan, dtype=np.float64)
        else:
            keplerian = np.empty((0, 6), dtype=np.float64)

        default_w = 1.0 / k if k > 0 else 0.0
        chi2 = _as_1d_f64(d.get("chi2"), length=k, default=0.0)
        weights = _as_1d_f64(d.get("weights"), length=k, default=default_w)
        rho1_au = _as_1d_f64(d.get("rho1_au"), length=k, default=0.0)
        rho2_au = _as_1d_f64(d.get("rho2_au"), length=k, default=0.0)

        if d.get("best_chi2") is not None:
            best_chi2 = float(d["best_chi2"])
        else:
            best_chi2 = float(np.min(chi2)) if k > 0 else float("inf")

        n_trials = int(d["n_trials"]) if d.get("n_trials") is not None else k
        acceptance_rate = (
            float(d["acceptance_rate"]) if d.get("acceptance_rate") is not None else 1.0
        )

        return cls(
            designation=designation,
            epoch_mjd_tt=epoch_mjd_tt,
            states=states.copy(),
            keplerian=keplerian,
            chi2=chi2,
            weights=weights,
            rho1_au=rho1_au,
            rho2_au=rho2_au,
            best_chi2=best_chi2,
            n_trials=n_trials,
            acceptance_rate=acceptance_rate,
            frame=frame,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to the dictionary representation accepted by linking and low-level statorb functions."""
        return {
            "designation": self.designation,
            "frame": self.frame,
            "states": np.asarray(self.states, dtype=np.float64),
            "keplerian": np.asarray(self.keplerian, dtype=np.float64),
            "chi2": np.asarray(self.chi2, dtype=np.float64),
            "weights": np.asarray(self.weights, dtype=np.float64),
            "rho1_au": np.asarray(self.rho1_au, dtype=np.float64),
            "rho2_au": np.asarray(self.rho2_au, dtype=np.float64),
            "epoch_mjd_tt": float(self.epoch_mjd_tt),
            "best_chi2": float(self.best_chi2),
            "n_trials": int(self.n_trials),
            "acceptance_rate": float(self.acceptance_rate),
        }

    def weighted_quantile(
        self,
        values: np.ndarray | Sequence[float],
        q: float | Sequence[float],
    ) -> float | np.ndarray:
        """Compute weighted quantile(s) of ``values`` using this ensemble's posterior ``weights``."""
        vals = np.asarray(values, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        if vals.ndim != 1 or vals.shape != w.shape:
            raise ValueError(
                f"values must be a 1D array of shape {w.shape}, got {vals.shape}"
            )

        scalar_q = np.ndim(q) == 0
        q_arr = np.atleast_1d(np.asarray(q, dtype=np.float64))
        if np.any(~np.isfinite(q_arr)) or np.any((q_arr < 0.0) | (q_arr > 1.0)):
            raise ValueError("Quantile probabilities q must lie in [0.0, 1.0]")

        valid = np.isfinite(vals) & np.isfinite(w) & (w >= 0.0)
        if not np.any(valid):
            raise ValueError("No finite values with non-negative weights available")

        v_valid = vals[valid]
        w_valid = w[valid]
        w_sum = float(np.sum(w_valid))
        if w_sum <= 0.0:
            w_valid = np.full(v_valid.shape, 1.0 / v_valid.size, dtype=np.float64)
        else:
            w_valid = w_valid / w_sum

        order = np.argsort(v_valid, kind="mergesort")
        v_sorted = v_valid[order]
        w_sorted = w_valid[order]
        cdf = np.cumsum(w_sorted) - 0.5 * w_sorted

        result = np.interp(q_arr, cdf, v_sorted, left=v_sorted[0], right=v_sorted[-1])
        return float(result[0]) if scalar_q else result

    def _extract_element_array(self, element: str) -> np.ndarray:
        key = element.strip()
        if key == "Q":
            return self.keplerian[:, 0] * (1.0 + self.keplerian[:, 1])
        low = key.lower()
        if low == "a":
            return self.keplerian[:, 0]
        if low == "e":
            return self.keplerian[:, 1]
        if low in ("i", "inc", "i_rad"):
            return self.keplerian[:, 2]
        if low in ("i_deg", "inc_deg"):
            return np.rad2deg(self.keplerian[:, 2])
        if low in ("node", "omega_node", "lon_node"):
            return self.keplerian[:, 3]
        if low in ("argperi", "arg_peri", "omega", "w"):
            return self.keplerian[:, 4]
        if low in ("m", "ma", "mean_anomaly", "mean_anom"):
            return self.keplerian[:, 5]
        if low in ("q", "perihelion"):
            return self.keplerian[:, 0] * (1.0 - self.keplerian[:, 1])
        if low == "aphelion":
            return self.keplerian[:, 0] * (1.0 + self.keplerian[:, 1])
        if low in ("x", "y", "z", "vx", "vy", "vz"):
            idx = ("x", "y", "z", "vx", "vy", "vz").index(low)
            return self.states[:, idx]
        if low in ("rho1", "rho1_au"):
            return self.rho1_au
        if low in ("rho2", "rho2_au"):
            return self.rho2_au
        if low == "chi2":
            return self.chi2
        raise ValueError(
            f"Unknown orbital element '{element}' (expected one of a, e, i, i_deg, node, "
            "argperi, M, q, Q, x, y, z, vx, vy, vz, rho1_au, rho2_au, chi2)"
        )

    def credible_interval(self, element: str = "a", level: float = 0.95) -> tuple[float, float]:
        """Return the weighted equal-tailed credible interval ``(low, high)`` for an orbital element."""
        if not (0.0 < level < 1.0):
            raise ValueError(f"Credible level must be in (0, 1), got {level}")
        values = self._extract_element_array(element)
        alpha = 0.5 * (1.0 - level)
        bounds = self.weighted_quantile(values, [alpha, 1.0 - alpha])
        return (float(bounds[0]), float(bounds[1]))

    def best_orbit(self) -> dict[str, Any]:
        """Return the minimum-chi2 sample orbit from the ensemble as a dictionary."""
        if len(self) == 0:
            raise ValueError("OrbitEnsemble contains no samples")
        idx = int(np.argmin(self.chi2))
        return {
            "index": idx,
            "designation": self.designation,
            "epoch_mjd_tt": float(self.epoch_mjd_tt),
            "frame": self.frame,
            "state": self.states[idx].copy(),
            "keplerian": self.keplerian[idx].copy(),
            "chi2": float(self.chi2[idx]),
            "weight": float(self.weights[idx]),
            "rho1_au": float(self.rho1_au[idx]),
            "rho2_au": float(self.rho2_au[idx]),
        }

    def summary(self) -> str:
        """Return a concise human-readable summary of the orbit ensemble."""
        label = self.designation or "<unnamed>"
        lines = [
            f"OrbitEnsemble({label}, n={len(self)}, epoch={self.epoch_mjd_tt:.5f} MJD TT, frame={self.frame})",
            f"  best_chi2={self.best_chi2:.3f}, n_trials={self.n_trials}, "
            f"acceptance_rate={self.acceptance_rate:.2%}",
        ]
        if len(self) > 0 and np.any(np.isfinite(self.keplerian[:, 0])):
            a_med = self.weighted_quantile(self.keplerian[:, 0], 0.5)
            a_lo, a_hi = self.credible_interval("a", 0.95)
            e_med = self.weighted_quantile(self.keplerian[:, 1], 0.5)
            e_lo, e_hi = self.credible_interval("e", 0.95)
            i_med = self.weighted_quantile(np.rad2deg(self.keplerian[:, 2]), 0.5)
            i_lo, i_hi = self.credible_interval("i_deg", 0.95)
            lines.append(f"  a = {a_med:.4f} AU (95% CI [{a_lo:.4f}, {a_hi:.4f}])")
            lines.append(f"  e = {e_med:.4f} (95% CI [{e_lo:.4f}, {e_hi:.4f}])")
            lines.append(f"  i = {i_med:.3f} deg (95% CI [{i_lo:.3f}, {i_hi:.3f}])")
        return "\n".join(lines)


@dataclass
class FitResult:
    """Result of Levenberg-Marquardt differential correction (least-squares orbit fit)."""

    state: np.ndarray
    epoch_mjd_tt: float
    covariance: np.ndarray
    chi2: float
    reduced_chi2: float
    rms_arcsec: float
    residuals_ra_arcsec: np.ndarray
    residuals_dec_arcsec: np.ndarray
    active_mask: np.ndarray
    iterations: int
    converged: bool

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | FitResult) -> FitResult:
        """Construct a ``FitResult`` from the dictionary returned by ``differential_correction``."""
        if isinstance(d, cls):
            return cls.from_dict(d.to_dict())

        state = _as_1d_f64(d["state"], length=6)
        cov = np.asarray(d["covariance"], dtype=np.float64).copy()
        if cov.shape != (6, 6):
            raise ValueError(f"covariance must have shape (6, 6), got {cov.shape}")
        res_ra = _as_1d_f64(d["residuals_ra_arcsec"])
        n = int(res_ra.shape[0])
        res_dec = _as_1d_f64(d["residuals_dec_arcsec"], length=n)
        active_mask = _as_1d_bool(d["active_mask"], length=n, default=True)

        return cls(
            state=state,
            epoch_mjd_tt=float(d["epoch_mjd_tt"]),
            covariance=cov,
            chi2=float(d["chi2"]),
            reduced_chi2=float(d["reduced_chi2"]),
            rms_arcsec=float(d["rms_arcsec"]),
            residuals_ra_arcsec=res_ra,
            residuals_dec_arcsec=res_dec,
            active_mask=active_mask,
            iterations=int(d["iterations"]),
            converged=bool(d["converged"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert back to the standard ``differential_correction`` dictionary format."""
        return {
            "state": np.asarray(self.state, dtype=np.float64),
            "epoch_mjd_tt": float(self.epoch_mjd_tt),
            "covariance": np.asarray(self.covariance, dtype=np.float64),
            "chi2": float(self.chi2),
            "reduced_chi2": float(self.reduced_chi2),
            "rms_arcsec": float(self.rms_arcsec),
            "residuals_ra_arcsec": np.asarray(self.residuals_ra_arcsec, dtype=np.float64),
            "residuals_dec_arcsec": np.asarray(self.residuals_dec_arcsec, dtype=np.float64),
            "active_mask": np.asarray(self.active_mask, dtype=bool),
            "iterations": int(self.iterations),
            "converged": bool(self.converged),
        }

    def sigma_pos_km(self) -> float:
        """Return the 3D RSS 1-sigma formal position uncertainty in kilometers."""
        var_sum = float(np.trace(self.covariance[:3, :3]))
        return float(math.sqrt(max(var_sum, 0.0)) * AU_KM)

    def summary(self) -> str:
        """Return a concise human-readable summary of the orbit fit."""
        n_total = int(self.active_mask.shape[0])
        n_active = int(np.count_nonzero(self.active_mask))
        status = "converged" if self.converged else "not converged"
        return (
            f"FitResult({status} in {self.iterations} iters, epoch={self.epoch_mjd_tt:.5f} MJD TT)\n"
            f"  obs={n_active}/{n_total} active, rms={self.rms_arcsec:.4f}\", "
            f"chi2={self.chi2:.3f} (reduced={self.reduced_chi2:.3f}), "
            f"sigma_pos={self.sigma_pos_km():.2f} km"
        )


@dataclass
class MassEstimationResult:
    """Posterior summary and diagnostics from adaptive MCMC asteroid mass estimation."""

    masses_median: np.ndarray
    masses_mean: np.ndarray
    masses_std: np.ndarray
    masses_ci68: np.ndarray
    masses_ci95: np.ndarray
    r_hat: np.ndarray
    ess: np.ndarray
    acceptance_rates: np.ndarray
    samples: np.ndarray
    log_posteriors: np.ndarray
    max_r_hat: float | None
    min_ess: float

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | MassEstimationResult) -> MassEstimationResult:
        """Construct a ``MassEstimationResult`` from the dictionary returned by ``mass_estimation_mcmc``."""
        if isinstance(d, cls):
            return cls.from_dict(d.to_dict())

        masses_median = _as_1d_f64(d["masses_median"])
        p = int(masses_median.shape[0])
        masses_mean = _as_1d_f64(d["masses_mean"], length=p)
        masses_std = _as_1d_f64(d["masses_std"], length=p)
        masses_ci68 = np.asarray(d["masses_ci68"], dtype=np.float64).copy()
        masses_ci95 = np.asarray(d["masses_ci95"], dtype=np.float64).copy()
        if masses_ci68.shape != (p, 2):
            raise ValueError(f"masses_ci68 must have shape ({p}, 2), got {masses_ci68.shape}")
        if masses_ci95.shape != (p, 2):
            raise ValueError(f"masses_ci95 must have shape ({p}, 2), got {masses_ci95.shape}")

        r_hat = _as_1d_f64(d["r_hat"])
        ess = _as_1d_f64(d["ess"], length=int(r_hat.shape[0]))
        acceptance_rates = _as_1d_f64(d["acceptance_rates"])
        samples = np.asarray(d["samples"], dtype=np.float64).copy()
        if samples.ndim != 2:
            raise ValueError(f"samples must be 2D, got shape {samples.shape}")
        log_posteriors = _as_1d_f64(d["log_posteriors"], length=int(samples.shape[0]))

        if "max_r_hat" in d:
            max_r_hat = None if d["max_r_hat"] is None else float(d["max_r_hat"])
        else:
            finite_rh = r_hat[np.isfinite(r_hat)]
            max_r_hat = float(np.max(finite_rh)) if finite_rh.size > 0 else None

        if "min_ess" in d:
            min_ess = float(d["min_ess"])
        else:
            min_ess = float(np.nanmin(ess)) if ess.size > 0 else float("nan")

        return cls(
            masses_median=masses_median,
            masses_mean=masses_mean,
            masses_std=masses_std,
            masses_ci68=masses_ci68,
            masses_ci95=masses_ci95,
            r_hat=r_hat,
            ess=ess,
            acceptance_rates=acceptance_rates,
            samples=samples,
            log_posteriors=log_posteriors,
            max_r_hat=max_r_hat,
            min_ess=min_ess,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert back to a plain dictionary representation."""
        return {
            "masses_median": np.asarray(self.masses_median, dtype=np.float64),
            "masses_mean": np.asarray(self.masses_mean, dtype=np.float64),
            "masses_std": np.asarray(self.masses_std, dtype=np.float64),
            "masses_ci68": np.asarray(self.masses_ci68, dtype=np.float64),
            "masses_ci95": np.asarray(self.masses_ci95, dtype=np.float64),
            "r_hat": np.asarray(self.r_hat, dtype=np.float64),
            "ess": np.asarray(self.ess, dtype=np.float64),
            "acceptance_rates": np.asarray(self.acceptance_rates, dtype=np.float64),
            "samples": np.asarray(self.samples, dtype=np.float64),
            "log_posteriors": np.asarray(self.log_posteriors, dtype=np.float64),
            "max_r_hat": self.max_r_hat,
            "min_ess": float(self.min_ess),
        }

    def summary(self) -> str:
        """Return a concise human-readable summary of the posterior mass estimates."""
        n_pert = int(self.masses_median.shape[0])
        n_samples = int(self.samples.shape[0])
        n_chains = int(self.acceptance_rates.shape[0])
        mean_acc = float(np.mean(self.acceptance_rates)) if n_chains > 0 else float("nan")
        rhat_str = f"{self.max_r_hat:.4f}" if self.max_r_hat is not None else "n/a"
        lines = [
            f"MassEstimationResult(perturbers={n_pert}, samples={n_samples}, chains={n_chains})",
            f"  max_r_hat={rhat_str}, min_ess={self.min_ess:.1f}, mean_acceptance={mean_acc:.2%}",
        ]
        for j in range(n_pert):
            lo68, hi68 = self.masses_ci68[j]
            lo95, hi95 = self.masses_ci95[j]
            lines.append(
                f"  perturber[{j}]: median={self.masses_median[j]:.4g}, "
                f"mean={self.masses_mean[j]:.4g} +/- {self.masses_std[j]:.4g}, "
                f"68% CI [{lo68:.4g}, {hi68:.4g}], 95% CI [{lo95:.4g}, {hi95:.4g}]"
            )
        return "\n".join(lines)


__all__ = [
    "AU_KM",
    "FitResult",
    "MassEstimationResult",
    "ObservationSet",
    "OrbitEnsemble",
]
