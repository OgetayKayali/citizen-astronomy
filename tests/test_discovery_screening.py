from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
import json
from unittest.mock import patch

import pytest
import requests

from photometry_app.core import discovery_screening as screening


FIELD = dict(observatory_code="I41", center_ra_deg=0, center_dec_deg=0, radius_deg=0.2)
TIMES = [datetime(2025, 1, 1, 0, m, tzinfo=UTC) for m in (0, 15, 30)]
TRACK = [(t, ra, 0) for t, ra in zip(TIMES, (359.999, 0, .001))]


def _response(params, rows):
    fields = {
        "num": "", "name": "", "class": "", "magV": "", "errpos": "arcsec",
        "dracosdec": "arcsec/h", "ddec": "arcsec/h", "_raj2000": "deg", "_decj2000": "deg",
    }
    columns = "".join(f'<FIELD ID="{key}" unit="{unit}"/>' for key, unit in fields.items())
    data = "".join("<TR>" + "".join(f"<TD>{v}</TD>" for v in row) + "</TR>" for row in rows)
    return f"""
      <VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
        <INFO name="QUERY_STATUS" value="OK"/>
        <INFO ID="ticket" value="1234"/>
        <INFO ID="reqEpoch" value="{params['-ep']}"/>
        <RESOURCE><INFO name="QUERY_STATUS" value="OK"/>
          <PARAM ID="fovRA" value="0"/>
          <PARAM ID="fovDEC" value="0"/>
          <PARAM ID="fovSR" value="840"/>
          <PARAM ID="observer" value="I41"/>
          <PARAM ID="refsys" value="EQJ2000"/>
          <PARAM ID="filter" value="0"/>
          <TABLE nrows="{len(rows)}">{columns}<DATA><TABLEDATA>{data}</TABLEDATA></DATA></TABLE>
        </RESOURCE>
      </VOTABLE>
    """.encode()


def _run(tracks=None, *, modify=None, rows=None):
    calls = []

    def get(url, *, params, timeout):
        i = len(calls)
        calls.append(params)
        assert url.startswith("https://ssp.imcce.fr/")
        assert params["-observer"] == "I41" and params["-filter"] == 0 and params["-objFilter"] == "111"
        assert float(params["-rd"]) == pytest.approx(.2 + 120 / 3600)
        response = requests.Response()
        response.status_code = 200
        ra = TRACK[i][1]
        body = _response(params, rows(i) if rows else [("123", "Rock", "MB", 24, .1, 14.4, 0, ra, 0)])
        response._content = modify(body) if modify and i == 1 else body
        return response

    with patch.object(requests.Session, "get", side_effect=get):
        report = screening.screen_tracks(tracks or {"a": TRACK}, **FIELD)
    assert len(calls) == 3
    return report


def test_ra_wrap_multiple_tracks_and_offline_replay():
    fake = [(t, ra, .12) for t, ra, _ in TRACK]
    tracks = {"a": TRACK, "b": fake}
    report = _run(tracks)
    assert report["tracks"]["a"]["name"] == "(123) Rock"
    assert report["tracks"]["a"]["status"] == "known"
    assert report["tracks"]["a"]["residuals_arcsec"] == [0.0] * 3
    assert report["tracks"]["b"]["status"] == "unmatched"
    assert report["queries"][0]["predictions"][0]["dra_cosdec_arcsec_per_hour"] == 14.4
    replay = json.loads(json.dumps(report, allow_nan=False))
    local = [(t.astimezone(timezone(timedelta(hours=-5))), ra, dec) for t, ra, dec in TRACK]
    assert screening.screen_from_report({"new": local}, replay)["tracks"]["new"] == report["tracks"]["a"]
    replay["queries"][0]["predictions"].clear()
    with pytest.raises(ValueError, match="damaged"):
        screening.screen_from_report(tracks, replay)


def test_comet_blank_number_and_placeholder_magnitude():
    report = _run(rows=lambda i: [("-", "C/2020 F3", "Comet", 0.0, 1, 14.4, 0, TRACK[i][1], 0)])
    assert report["tracks"]["a"]["status"] == "known"
    assert report["tracks"]["a"]["name"] == "C/2020 F3"
    assert report["queries"][0]["predictions"][0]["magnitude"] is None


def test_poorly_constrained_orbit_is_a_veto_but_not_a_recovery():
    report = _run(rows=lambda i: [("-", "Faint", "KBO", "-", 1200, 4, -1, TRACK[i][1], .03)])
    result = report["tracks"]["a"]
    assert result["status"] == "ambiguous"
    assert result["possible_matches"]["Faint"] == pytest.approx([108.0] * 3)


def test_single_epoch_association_and_inconsistent_displacement():
    tracks = {
        "crossing": [(t, ra, d) for (t, ra, _), d in zip(TRACK, (-.1, 0, .1))],
        "stationary": [(t, 0, 0) for t in TIMES],
    }
    report = _run(tracks)
    for result in report["tracks"].values():
        assert result["status"] == "ambiguous"
    assert report["tracks"]["stationary"]["displacement_error_arcsec"] == pytest.approx(7.2)


def test_two_catalog_counterparts_at_every_epoch():
    report = _run(rows=lambda i: [("-", name, "MB", 21, .1, 14, 0, TRACK[i][1], 0) for name in ("A", "B")])
    assert report["tracks"]["a"]["status"] == "ambiguous"


@pytest.mark.parametrize(("original", "bad"), [
    (b'I41', b'500'),
    (b'nrows="1"', b'nrows="2"'),
    (b'ID="filter" value="0"', b'ID="filter" value="120"'),
    (b'ID="fovRA" value="0"', b'ID="fovRA" value="12"'),
    (b'ID="reqEpoch"', b'ID="wrongEpoch"'),
    (b'ID="_raj2000" unit="deg"', b'ID="_raj2000" unit="h"'),
    (b'<RESOURCE>', b'<RESOURCE><INFO name="QUERY_STATUS" value="OVERFLOW"/>'),
    (b'<RESOURCE>', b'<RESOURCE><INFO name="QUERY_STATUS" value="ERROR"/>'),
    (b'<TD>0</TD>', b'<TD>NaN</TD>'),
    (b'</VOTABLE>', b''),
])
def test_failed_or_incomplete_query_never_clears_track(original, bad):
    report = _run(modify=lambda data: data.replace(original, bad))
    assert not report["queries"][1]["ok"]
    assert report["tracks"]["a"]["status"] == "unverified"


def test_network_error_and_missing_catalog_coverage():
    with patch.object(requests.Session, "get", side_effect=requests.Timeout), patch.object(screening.time, "sleep"):
        report = screening.screen_tracks({"a": TRACK}, **FIELD)
    assert report["tracks"]["a"]["status"] == "unverified"
    damaged = {
        "missing": TRACK[:-1],
        "repeated": TRACK[:-1] + [TRACK[0]],
        "outside": [(t, 120, 0) for t in TIMES],
        "changed_epoch": [(t + timedelta(seconds=1), 0, 0) for t in TIMES],
        "missing_wcs": [(t, None, None) for t in TIMES],
    }
    results = screening.screen_from_report(damaged, _run())["tracks"]
    assert all(r["status"] == "unverified" for r in results.values())


def test_invalid_configuration_rejected_before_queries():
    with pytest.raises(ValueError, match="observatory"):
        screening.query_field(TIMES, **dict(FIELD, observatory_code="500"))
    with pytest.raises(ValueError, match="timezone"):
        screening.query_field([datetime(2025, 1, 1)], **FIELD)


@pytest.fixture
def jpl(monkeypatch):
    screening._jpl_fetch.cache_clear()
    monkeypatch.setattr(screening, "_jpl_resume", 0)
    data = {
        "signature": {"version": "1.1", "source": "NASA/JPL Small-Body Identification API"},
        "n_second_pass": 2,
        "fields_second": ["Object name", 'Dist. from center Norm (")'],
        "data_second_pass": [["640496 (2001 QC303)", "168.2"], ["522647 (2016 GB262)", ".0459"]],
    }

    def request(url, *, params, headers, timeout):
        assert url == "https://ssd-api.jpl.nasa.gov/sb_ident.api"
        assert "CAst" in headers["User-Agent"]
        assert params["mpc-code"] == "I41"
        assert params["two-pass"] == "true" and params["mag-required"] == "false"
        assert "vmag-lim" not in params and "sb-kind" not in params
        data.setdefault("summary", params)
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(data).encode()
        return response

    with patch.object(requests, "get", side_effect=request) as get:
        yield get, data
    screening._jpl_fetch.cache_clear()


def test_jpl_veto_uses_middle_epoch_and_reuses_results(jpl):
    get, _ = jpl
    result = screening.jpl_veto(TRACK[::-1], observatory_code="I41")
    assert result["status"] == "veto"
    assert result["name"] == "522647 (2016 GB262)"
    assert result["residual_arcsec"] == .0459
    assert result["epoch_utc"] == TIMES[1].isoformat()
    assert result["params"]["fov-ra-center"] == "00-00-00.00"
    result["response"]["n_second_pass"] = 0
    assert screening.jpl_veto(TRACK, observatory_code="I41")["status"] == "veto"
    get.assert_called_once()


def test_jpl_large_declination_negative_sign_and_empty_field(jpl):
    _, data = jpl
    data.update(n_second_pass=0, data_second_pass=[])
    track = [(t, 359.99999999, -80.5) for t in TIMES]
    result = screening.jpl_veto(track, observatory_code="I41", veto_arcsec=100)
    assert result["status"] == "unmatched"
    assert result["params"]["fov-dec-center"] == "M80-30-00.00"
    assert result["params"]["fov-ra-center"] == "00-00-00.00"
    assert float(result["params"]["fov-ra-hwidth"]) > .16


@pytest.mark.parametrize("fault", [
    {"n_second_pass": 3},
    {"signature": {"version": "2.0"}},
    {"summary": {"mpc-code": "500"}},
    {"n_second_pass": 1, "data_second_pass": [["bad", "NaN"]]},
    {"error": "service unavailable"},
])
def test_jpl_incomplete_or_invalid_response(jpl, fault):
    _, data = jpl
    data.update(fault)
    assert screening.jpl_veto(TRACK, observatory_code="I41")["status"] == "unverified"


def test_jpl_error_backoff(jpl):
    get, _ = jpl
    get.side_effect = requests.Timeout
    for _ in range(2):
        result = screening.jpl_veto(TRACK, observatory_code="I41")
        assert result["status"] == "unverified"
    get.assert_called_once()
    assert "backoff" in result["error"]


def test_jpl_no_matching_records_warning_is_unmatched(jpl):
    _, data = jpl
    data.clear()
    data.update(
        signature={"version": "1.1", "source": "NASA/JPL Small-Body Identification API"},
        warning="no matching records",
    )
    result = screening.jpl_veto(TRACK, observatory_code="I41")
    assert result["status"] == "unmatched"
    assert result["name"] is None
    assert result["residual_arcsec"] is None


@pytest.mark.parametrize("fault", [
    {"warning": "truncated output", "n_second_pass": 0, "data_second_pass": []},
    {"warning": "no matching records", "n_second_pass": 1, "data_second_pass": []},
    {"warning": "no matching records", "data_second_pass": [["obj", "1.0"]]},
])
def test_jpl_other_or_inconsistent_warning_rejected(jpl, fault):
    _, data = jpl
    data.clear()
    data.update(signature={"version": "1.1", "source": "NASA/JPL Small-Body Identification API"}, **fault)
    assert screening.jpl_veto(TRACK, observatory_code="I41")["status"] == "unverified"


def test_skybot_retries_transient_http_errors_up_to_four_attempts():
    attempts = 0

    def get(url, *, params, timeout):
        nonlocal attempts
        attempts += 1
        response = requests.Response()
        if attempts < 3:
            response.status_code = 429 if attempts == 1 else 503
            response.headers["Retry-After"] = "3"
            return response
        response.status_code = 200
        response._content = _response(params, [("123", "Rock", "MB", 24, .1, 14.4, 0, 0, 0)])
        return response

    sleeps = []
    with patch.object(requests.Session, "get", side_effect=get), patch.object(screening.time, "sleep", sleeps.append):
        report = screening.query_field([TIMES[0]], **FIELD)
    assert report["queries"][0]["ok"] is True
    assert attempts == 3
    assert sleeps == [3, 5]
