"""100% offline mocked unit tests for statorb.data and the `statorb fetch` CLI."""

from __future__ import annotations

import io
import json
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import statorb
from statorb import cli
from statorb import data as sdata
from statorb.types import ObservationSet

_REPO_DE440S = Path(__file__).resolve().parent.parent / "data" / "de440s.bsp"


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response compatible with urllib.request.urlopen."""

    def __init__(self, payload: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(payload)
        self.status = status

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._buf.close()


def _make_bias_tgz(bias_content: bytes, member_name: str = "debias_2018/bias.dat") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=member_name)
        info.size = len(bias_content)
        tf.addfile(info, io.BytesIO(bias_content))
    return buf.getvalue()


_SAMPLE_OBSCODES_HTML = (
    "<html><body><pre>\n"
    "Code  Long.   cos      sin    Name\n"
    "000   0.0000 0.62411 +0.77873 Greenwich\n"
    "251 293.246920.949577+0.312734Arecibo\n"
    "253 243.110470.815913+0.576510Goldstone DSS 14, Fort Irwin\n"
    "F51 203.744090.936241+0.351543Pan-STARRS 1, Haleakala\n"
    "500   0.000000.000000+0.000000Geocentric\n"
    "</pre></body></html>\n"
).encode("utf-8")

_SAMPLE_EOP_DATA = (
    "25 1 1 60676.00 I  0.123456 0.000100  0.345678 0.000100  I 0.0567890 0.0000100\n"
    "25 1 2 60677.00 I  0.124000 0.000100  0.346000 0.000100  I 0.0565000 0.0000100\n"
).encode("utf-8")

_SAMPLE_ADES_PSV = """# version=2017
permID |provID     |mode|stn|obsTime                 |ra         |dec        |rmsRA|rmsDec|rmsCorr|astCat |mag  |rmsMag|band|delay       |doppler
  99942|2004 MN4   |CCD |G96|2021-03-05T07:12:34.56Z |175.123456 |-02.345678 |0.12 |0.15  |0.05   |Gaia2  |15.8 |0.08  |V   |            |
  99942|2004 MN4   |CCD |F51|2021-03-06T09:45:10.00Z |174.987654 |-02.112233 |0.08 |0.09  |-0.02  |Gaia2  |15.7 |0.05  |w   |            |
  99942|2004 MN4   |RAD |253|2021-03-06T11:00:00.00Z |           |           |     |      |       |       |     |      |    |112345678.9 |
  99942|2004 MN4   |CCD |568|2021-03-07T10:15:00.25Z |174.812345 |-01.998877 |0.05 |0.06  |0.00   |Gaia2  |15.6 |0.04  |r   |            |
"""

_SAMPLE_MPC80 = (
    "99942         C2021 03 05.30040 11 40 29.63 -02 20 44.4          15.8 V      G96\n"
    "99942         C2021 03 06.40637 11 39 57.04 -02 06 44.0          15.7 w      F51\n"
)


def test_cache_dir_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom_statorb_cache"
    xdg = tmp_path / "xdg_cache"
    fake_home = tmp_path / "fake_home"

    monkeypatch.setenv("STATORB_CACHE_DIR", str(custom))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert sdata.cache_dir() == custom
    assert custom.is_dir()

    monkeypatch.delenv("STATORB_CACHE_DIR", raising=False)
    assert sdata.cache_dir() == xdg / "statorb"
    assert (xdg / "statorb").is_dir()

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert sdata.cache_dir() == fake_home / ".cache" / "statorb"
    assert (fake_home / ".cache" / "statorb").is_dir()


def test_download_atomic_min_bytes_and_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    payload = b"X" * 256

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        calls.append(req.full_url)
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "kernel.bsp"

    # Initial download writes file atomically and leaves no temp files
    out = sdata._download("https://example.org/kernel.bsp", dest, min_bytes=100)
    assert out == dest
    assert dest.read_bytes() == payload
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == [dest]

    # Cache hit skips network completely
    out2 = sdata._download("https://example.org/kernel.bsp", dest, force=False)
    assert out2 == dest
    assert len(calls) == 1

    # force=True re-downloads
    payload = b"Y" * 300
    out3 = sdata._download("https://example.org/kernel.bsp", dest, force=True)
    assert out3 == dest
    assert dest.read_bytes() == payload
    assert len(calls) == 2

    # Payload below min_bytes raises and does not leave destination or temp file behind
    payload = b"tiny"
    bad_dest = tmp_path / "too_small.bsp"
    with pytest.raises(RuntimeError, match="smaller than expected"):
        sdata._download("https://example.org/small.bsp", bad_dest, min_bytes=100)
    assert not bad_dest.exists()
    assert list(tmp_path.iterdir()) == [dest]


def test_fetch_de440s_sb441_and_obscodes_with_caching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STATORB_CACHE_DIR", str(tmp_path))
    requested_urls: list[str] = []
    fake_spk_bytes = b"DAF/SPK " + b"\x00" * 512

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        requested_urls.append(req.full_url)
        if req.full_url == sdata.OBSCODES_URL:
            return _FakeHTTPResponse(_SAMPLE_OBSCODES_HTML)
        return _FakeHTTPResponse(fake_spk_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    p_de = sdata.fetch_de440s()
    p_sb = sdata.fetch_sb441_n16()
    p_obs = sdata.fetch_obscodes()

    assert p_de == tmp_path / "de440s.bsp"
    assert p_sb == tmp_path / "sb441-n16.bsp"
    assert p_obs == tmp_path / "OBSCODE.dat"
    assert requested_urls == [
        sdata.DE440S_URL,
        sdata.SB441_N16_URL,
        sdata.OBSCODES_URL,
    ]

    # Verify downloaded OBSCODE.dat parses cleanly with statorb's Rust catalog reader
    ctx = statorb.EphemerisContext.analytical(obscode_path=str(p_obs))
    assert ctx.has_observatory("000")
    assert ctx.has_observatory("251")
    assert ctx.has_observatory("253")

    # Second calls hit cache with zero additional network requests
    assert sdata.fetch_de440s() == p_de
    assert sdata.fetch_sb441_n16() == p_sb
    assert sdata.fetch_obscodes() == p_obs
    assert len(requested_urls) == 3


def test_fetch_iers_eop_primary_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STATORB_CACHE_DIR", str(tmp_path))
    requested_urls: list[str] = []

    def fake_urlopen_fallback(
        req: urllib.request.Request, timeout: float = 60.0
    ) -> _FakeHTTPResponse:
        requested_urls.append(req.full_url)
        if req.full_url == sdata.IERS_EOP_URL:
            raise urllib.error.URLError("primary IERS mirror unavailable")
        assert req.full_url == sdata.IERS_EOP_FALLBACK_URL
        return _FakeHTTPResponse(_SAMPLE_EOP_DATA)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen_fallback)

    p_eop = sdata.fetch_iers_eop()
    assert p_eop == tmp_path / "finals2000A.all"
    assert p_eop.read_bytes() == _SAMPLE_EOP_DATA
    assert requested_urls == [sdata.IERS_EOP_URL, sdata.IERS_EOP_FALLBACK_URL]

    # Cache hit skips both URLs
    assert sdata.fetch_iers_eop() == p_eop
    assert len(requested_urls) == 2


def test_fetch_eggl2020_biases_extracts_tarball_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STATORB_CACHE_DIR", str(tmp_path))
    bias_payload = (
        "# Eggl et al. (2020) astrometric debiasing table\n"
        + "0.001 -0.002 0.0001 -0.0001\n" * 10
    ).encode("utf-8")
    tgz_bytes = _make_bias_tgz(bias_payload)
    calls: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        calls.append(req.full_url)
        assert req.full_url == sdata.EGGL2020_BIASES_URL
        return _FakeHTTPResponse(tgz_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    p_bias = sdata.fetch_eggl2020_biases()
    assert p_bias == tmp_path / "bias.dat"
    assert p_bias.read_bytes() == bias_payload
    assert list(tmp_path.iterdir()) == [p_bias]
    assert len(calls) == 1

    # Cache hit skips download
    assert sdata.fetch_eggl2020_biases() == p_bias
    assert len(calls) == 1


def test_fetch_observations_ades_psv_and_radar_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[tuple[str, str, dict[str, Any]]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8")) if req.data else {}
        captured_requests.append((req.full_url, req.get_method(), body))
        payload = json.dumps([{"PSV": _SAMPLE_ADES_PSV, "found": 1}]).encode("utf-8")
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    obs = sdata.fetch_observations("99942", format="ades_psv")
    assert isinstance(obs, ObservationSet)
    assert obs.designation == "99942"
    # 3 optical rows kept; 1 embedded radar row without RA/Dec filtered out cleanly
    assert len(obs) == 3
    assert obs.obs_code == ["G96", "F51", "568"]
    assert np.isclose(np.rad2deg(obs.ra_rad[0]), 175.123456, atol=1e-6)
    assert np.isclose(np.rad2deg(obs.dec_rad[0]), -2.345678, atol=1e-6)
    assert obs.mag[0] == pytest.approx(15.8)
    assert obs.mag_band == ["V", "w", "r"]

    assert len(captured_requests) == 1
    url, method, body = captured_requests[0]
    assert url == sdata.MPC_OBS_API_URL
    assert method == "GET"
    assert body == {"desigs": ["99942"], "output_format": ["PSV"]}


def test_fetch_observations_mpc80_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    requested_formats: list[list[str]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        requested_formats.append(body["output_format"])
        if body["output_format"] == ["XML"]:
            return _FakeHTTPResponse(json.dumps([{"XML": ""}]).encode("utf-8"))
        return _FakeHTTPResponse(json.dumps([{"OBS80": _SAMPLE_MPC80}]).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    obs = sdata.fetch_observations("99942")
    assert isinstance(obs, ObservationSet)
    assert len(obs) == 2
    assert obs.obs_code == ["G96", "F51"]
    assert requested_formats == [["XML"], ["OBS80"]]


def test_fetch_radar_observations_apophis_delay_and_doppler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_urls: list[str] = []
    radar_json = {
        "signature": {
            "source": "NASA/JPL Small-Body Radar Astrometry API",
            "version": "1.1",
        },
        "count": "4",
        "fields": [
            "des",
            "epoch",
            "value",
            "sigma",
            "units",
            "freq",
            "rcvr",
            "xmit",
            "bp",
            "observer",
        ],
        "data": [
            [
                "99942",
                "2005-01-27 23:31:00",
                "252224912.6",
                "2.0",
                "us",
                "2380",
                "-1",
                "-1",
                "C",
                "Ostro et al.",
            ],
            [
                "99942",
                "2005-01-27 23:31:00",
                "-41355.43",
                "0.20",
                "Hz",
                "2380",
                "-1",
                "-1",
                "C",
                "Ostro et al.",
            ],
            [
                "99942",
                "2021-03-06 10:00:00",
                "112456789.5",
                "0.5",
                "us",
                "8560",
                "-2",
                "-14",
                "C",
                "Brozovic et al.",
            ],
            [
                "99942",
                "2021-03-07 10:00:00",
                "12345.67",
                "0.15",
                "Hz",
                "8560",
                "256",
                "-13",
                "C",
                "Brozovic et al.",
            ],
        ],
    }

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        captured_urls.append(req.full_url)
        return _FakeHTTPResponse(json.dumps(radar_json).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    radar = sdata.fetch_radar_observations("99942")
    assert len(radar) == 4
    assert len(captured_urls) == 1
    parsed_url = urllib.parse.urlparse(captured_urls[0])
    assert parsed_url.netloc == "ssd-api.jpl.nasa.gov"
    assert parsed_url.path == "/sb_radar.api"
    qs = urllib.parse.parse_qs(parsed_url.query)
    assert qs == {"des": ["99942"], "observer": ["1"], "notes": ["0"]}

    r0, r1, r2, r3 = radar
    assert r0["designation"] == "99942"
    assert r0["epoch_utc"] == "2005-01-27 23:31:00"
    assert r0["epoch_mjd_utc"] == pytest.approx(
        statorb.iso_to_mjd("2005-01-27 23:31:00", scale="UTC"), abs=1e-12
    )
    assert r0["kind"] == "delay_us"
    assert r0["value"] == pytest.approx(252224912.6)
    assert r0["sigma"] == pytest.approx(2.0)
    assert r0["freq_mhz"] == pytest.approx(2380.0)
    assert r0["tx_code"] == "251"
    assert r0["rx_code"] == "251"
    assert r0["active"] is True

    assert r1["kind"] == "doppler_hz"
    assert r1["value"] == pytest.approx(-41355.43)
    assert r1["sigma"] == pytest.approx(0.20)

    # Bistatic DSS-14 (-14 -> 253) transmit, Green Bank (-2 -> 254) receive
    assert r2["tx_code"] == "253"
    assert r2["rx_code"] == "254"
    assert r2["freq_mhz"] == pytest.approx(8560.0)

    # DSS-13 (-13 -> 252) transmit, 3-char MPC code ("256") passthrough
    assert r3["tx_code"] == "252"
    assert r3["rx_code"] == "256"


def test_fetch_horizons_state_csv_and_kv_formats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_urls: list[str] = []
    horizons_csv_payload = {
        "signature": {"source": "NASA/JPL Horizons API", "version": "1.2"},
        "result": (
            "*******************************************************************************\n"
            "Ephemeris / API_USER Tue Dec 16 2026\n"
            "$$SOE\n"
            "2460676.500000000, A.D. 2025-Jan-01 00:00:00.0000, "
            " 2.176976419651001E+00, -1.628842698438678E+00, -1.211483975014965E+00, "
            " 6.458869996727684E-03,  6.820809567055684E-03,  1.902169047546907E-03,\n"
            "$$EOE\n"
        ),
    }

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> _FakeHTTPResponse:
        captured_urls.append(req.full_url)
        return _FakeHTTPResponse(json.dumps(horizons_csv_payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    res = sdata.fetch_horizons_state("1;", 60676.0, center="@10")
    assert res["designation"] == "1;"
    assert res["epoch_mjd_tdb"] == pytest.approx(60676.0, abs=1e-9)
    assert isinstance(res["state"], np.ndarray)
    assert res["state"].shape == (6,)
    expected_pos = np.array([2.176976419651001, -1.628842698438678, -1.211483975014965])
    expected_vel = np.array([0.006458869996727684, 0.006820809567055684, 0.001902169047546907])
    np.testing.assert_allclose(res["pos_au"], expected_pos, rtol=0, atol=1e-15)
    np.testing.assert_allclose(res["vel_au_day"], expected_vel, rtol=0, atol=1e-15)
    np.testing.assert_allclose(res["state"], np.concatenate([expected_pos, expected_vel]))

    qs = urllib.parse.parse_qs(urllib.parse.urlparse(captured_urls[0]).query)
    assert qs["format"] == ["json"]
    assert qs["EPHEM_TYPE"] == ["'VECTORS'"]
    assert qs["CENTER"] == ["'@10'"]
    assert qs["REF_PLANE"] == ["'FRAME'"]
    assert qs["REF_SYSTEM"] == ["'ICRF'"]
    assert qs["OUT_UNITS"] == ["'AU-D'"]

    # Also verify classic key=value Horizons vector block
    horizons_kv_payload = {
        "result": (
            "$$SOE\n"
            "2460676.500000000 = A.D. 2025-Jan-01 00:00:00.0000 TDB\n"
            " X = 2.176976419651001E+00 Y =-1.628842698438678E+00 Z =-1.211483975014965E+00\n"
            " VX= 6.458869996727684E-03 VY= 6.820809567055684E-03 VZ= 1.902169047546907E-03\n"
            "$$EOE\n"
        )
    }
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=30.0: _FakeHTTPResponse(
            json.dumps(horizons_kv_payload).encode("utf-8")
        ),
    )
    res_kv = sdata.fetch_horizons_state("1;", 60676.0)
    np.testing.assert_allclose(res_kv["state"], res["state"], rtol=0, atol=1e-15)


def test_default_context_analytical_fallback_and_auto_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. auto_fetch=False with empty explicit cache falls back to analytical without network
    def fail_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network must not be accessed when auto_fetch=False")

    monkeypatch.setattr(urllib.request, "urlopen", fail_network)
    ctx_ana = sdata.default_context(auto_fetch=False, cache=tmp_path)
    assert not ctx_ana.is_spk
    assert ctx_ana.has_observatory("500")

    # 2. auto_fetch=True with empty cache downloads DE440s, OBSCODE.dat, and (when requested) SB441-N16
    fetched: list[str] = []
    from_spk_calls: list[tuple[Any, Any, bool]] = []

    def fake_fetch_de440s(force: bool = False, cache: Path | str | None = None, **_kw: Any) -> Path:
        fetched.append("de440s")
        p = Path(cache or tmp_path) / "de440s.bsp"
        p.write_bytes(b"fake-spk" * 32)
        return p

    def fake_fetch_obscodes(force: bool = False, cache: Path | str | None = None, **_kw: Any) -> Path:
        fetched.append("obscodes")
        p = Path(cache or tmp_path) / "OBSCODE.dat"
        p.write_bytes(_SAMPLE_OBSCODES_HTML)
        return p

    def fake_fetch_sb441(force: bool = False, cache: Path | str | None = None, **_kw: Any) -> Path:
        fetched.append("sb441")
        p = Path(cache or tmp_path) / "sb441-n16.bsp"
        p.write_bytes(b"fake-sb441" * 32)
        return p

    class _FakeContext:
        def __init__(self, spks: Any, obscode: Any, include_asteroids: bool) -> None:
            self.is_spk = True
            self.spks = spks
            self.obscode = obscode
            self.include_asteroids = include_asteroids

    class _FakeEphemerisContext:
        @staticmethod
        def from_spk(
            spk_path: Any, obscode_path: Any = None, include_asteroids: bool = True
        ) -> _FakeContext:
            from_spk_calls.append((spk_path, obscode_path, include_asteroids))
            return _FakeContext(spk_path, obscode_path, include_asteroids)

    monkeypatch.setattr(sdata, "fetch_de440s", fake_fetch_de440s)
    monkeypatch.setattr(sdata, "fetch_obscodes", fake_fetch_obscodes)
    monkeypatch.setattr(sdata, "fetch_sb441_n16", fake_fetch_sb441)
    monkeypatch.setattr(sdata, "EphemerisContext", _FakeEphemerisContext)

    ctx_ast = sdata.default_context(with_asteroids=True, auto_fetch=True, cache=tmp_path)
    assert ctx_ast.is_spk
    assert fetched == ["de440s", "obscodes", "sb441"]
    assert len(from_spk_calls) == 1
    spk_arg, obs_arg, inc_ast = from_spk_calls[0]
    assert spk_arg == [str(tmp_path / "de440s.bsp"), str(tmp_path / "sb441-n16.bsp")]
    assert obs_arg == str(tmp_path / "OBSCODE.dat")
    assert inc_ast is True

    # Subsequent call uses cached files without re-fetching
    fetched.clear()
    ctx_cached = sdata.default_context(with_asteroids=True, auto_fetch=True, cache=tmp_path)
    assert ctx_cached.is_spk
    assert fetched == []


@pytest.mark.skipif(not _REPO_DE440S.is_file(), reason="Local data/de440s.bsp not present")
def test_default_context_uses_local_repo_de440s_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STATORB_CACHE_DIR", str(tmp_path))

    def fail_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network must not be hit when auto_fetch=False")

    monkeypatch.setattr(urllib.request, "urlopen", fail_network)
    ctx = sdata.default_context(with_asteroids=False, auto_fetch=False)
    assert ctx.is_spk


def test_cli_fetch_subcommand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bias_tgz = _make_bias_tgz(b"bias-data-row\n" * 20)
    fake_spk = b"DAF/SPK " + b"\x00" * 256
    urls_hit: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        urls_hit.append(req.full_url)
        if req.full_url == sdata.OBSCODES_URL:
            return _FakeHTTPResponse(_SAMPLE_OBSCODES_HTML)
        if req.full_url == sdata.IERS_EOP_URL:
            return _FakeHTTPResponse(_SAMPLE_EOP_DATA)
        if req.full_url == sdata.EGGL2020_BIASES_URL:
            return _FakeHTTPResponse(bias_tgz)
        return _FakeHTTPResponse(fake_spk)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    # Default `statorb fetch` fetches de440s + obscodes
    rc = cli.main(["fetch", "--cache-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "de440s:" in out
    assert "obscodes:" in out
    assert (tmp_path / "de440s.bsp").is_file()
    assert (tmp_path / "OBSCODE.dat").is_file()
    assert urls_hit == [sdata.DE440S_URL, sdata.OBSCODES_URL]

    # `statorb fetch --all` fetches remaining items while skipping already-cached ones
    rc_all = cli.main(["fetch", "--all", "--cache-dir", str(tmp_path)])
    assert rc_all == 0
    out_all = capsys.readouterr().out
    for label in ("de440s:", "obscodes:", "eop:", "asteroids:", "biases:"):
        assert label in out_all
    assert (tmp_path / "finals2000A.all").is_file()
    assert (tmp_path / "sb441-n16.bsp").is_file()
    assert (tmp_path / "bias.dat").is_file()
    assert urls_hit == [
        sdata.DE440S_URL,
        sdata.OBSCODES_URL,
        sdata.IERS_EOP_URL,
        sdata.SB441_N16_URL,
        sdata.EGGL2020_BIASES_URL,
    ]
