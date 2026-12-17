"""Absolute timing fixtures. The expected values are independent of the functions under test."""
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time

from photometry_app.core.exporters import _aavso_julian_date, _julian_date_utc
from photometry_app.core.scanner import exposure_times, inspect_fits_file
from photometry_app.core.transit_report import _frame, midpoint_bjd_tdb
from photometry_app.core.models import PhotometryMeasurement


def measurement(path, scan):
    meta = scan.metadata
    return PhotometryMeasurement("a", "a", "manual", "field", path, meta.date_obs, "V", 1., 1.,
                                 2., 2., 1000., 10., -7.5, None, True, False,
                                 exposure_seconds=meta.exposure_seconds,
                                 recorded_midpoint_utc=meta.exposure_midpoint_utc)


@pytest.mark.parametrize("key,value,scale", [
    ("DATE-BEG","2000-01-01T11:59:30","UTC"),
    ("DATE-OBS","2000-01-01T06:59:30-05:00","UTC"),
    ("DATE-AVG","2000-01-01T12:00:00","UTC"),
    ("DATE-END","2000-01-01T12:00:30","UTC"),
    ("MJD-AVG",51544.5,"UTC"),
    ("MJD-OBS",51544.5-30/86400,"UTC"),
    ("DATE-AVG","2000-01-01T12:00:32","TAI"),
    ("DATE-AVG","2000-01-01T12:01:04.184","TT"),
])
def test_same_absolute_midpoint_through_scan_and_export(tmp_path, key, value, scale):
    path = tmp_path/"clock.fits"
    fits.writeto(path,np.ones((5,5)),fits.Header({key:value, "TIMESYS":scale,"EXPTIME":60.}))
    row = measurement(path,inspect_fits_file(path,"field"))
    assert abs((row.exposure_start_utc-datetime(2000,1,1,11,59,30,tzinfo=UTC)).total_seconds()) < 1e-6
    assert abs((row.midpoint_utc-datetime(2000,1,1,12,tzinfo=UTC)).total_seconds()) < 1e-6
    assert _julian_date_utc(row.midpoint_utc) == pytest.approx(2451545.,abs=1e-9,rel=0)
    assert float(_aavso_julian_date(row.midpoint_utc)) == 2451545.


def test_time_roles_and_leap_second():
    _, mid, key = exposure_times({"DATE-OBS":"2016-12-31T23:59:59"},6)
    assert mid.isot == "2017-01-01T00:00:01.000" and key == "DATE-OBS"
    start, mid, key = exposure_times({"DATE-OBS":"2020-01-01T12:00:00","DATE-AVG":"2020-01-01T12:00:32"},60)
    assert start.isot.endswith("12:00:00.000") and mid.isot.endswith("12:00:32.000") and key == "DATE-AVG"
    start, mid, key = exposure_times({"DATE-OBS":"2017-12-19T18:33:43","UT-OBS":"2017-12-20T01:33:43"},60)
    assert start.isot == "2017-12-20T01:33:43.000" and key == "UT-OBS"
    assert exposure_times({"DATE-OBS":"2000-01-01T12:00:00"},None)[1] is None
    assert exposure_times({"DATE-AVG":"2000-01-01T12:00:00"},None)[0] is None
    assert exposure_times({"DATE-OBS":"2000-01-01"},60)[1] is None
    assert exposure_times({"DATE-OBS":"2000-01-01","TIME-OBS":"11:59:30"},60)[1].jd == 2451545.
    for invalid in ({"TREFPOS":"BARYCENTER"},{"TIMESYS":"TDB"}):
        with pytest.raises(ValueError):
            exposure_times(dict(invalid, **{"DATE-OBS":"2000-01-01T12:00:00"}),60)


def test_observatory_header_absolute_bjd(tmp_path):
    # Original Moore Observatory WASP-12b_00040_bsdf.fits, JD_UTC and BJD_TDB cards.
    header = fits.Header({"DATE-OBS":"2013-01-27T00:20:02.588","EXPTIME":100.,
                          "SITELONG":-85.528475,"SITELAT":38.344791666666666})
    path = tmp_path/"clock.fits"
    fits.writeto(path,np.ones((5,5)),header)
    row = measurement(path,inspect_fits_file(path,"WASP-12b"))
    mid, _, site, _, key, _, _ = _frame(row,SimpleNamespace())
    assert key == "DATE-OBS" and mid.isot == "2013-01-27T00:20:52.588"
    assert _julian_date_utc(row.midpoint_utc) == pytest.approx(2456319.514497558,abs=.002/86400,rel=0)
    located = Time(mid.jd1,mid.jd2,format="jd",scale="utc",location=site)
    target = SkyCoord(6.509109444444444*15,29.67230277777778,unit="deg")
    assert midpoint_bjd_tdb(located,target) == pytest.approx(2456319.5201370143,abs=.09/86400,rel=0)


def test_missing_duration_preserves_only_known_time(tmp_path):
    for key in ["DATE-OBS","DATE-AVG"]:
        path = tmp_path/(key+".fits")
        fits.writeto(path,np.ones((5,5)),fits.Header({key:"2000-01-01T12:00:00"}))
        row = measurement(path,inspect_fits_file(path,"field"))
        assert (row.midpoint_utc is None) == (key=="DATE-OBS")
        assert (row.exposure_start_utc is None) == (key=="DATE-AVG")


def test_barycentric_import_does_not_relabel_utc(tmp_path):
    from photometry_app.core.oc_extrema import import_photometry_table, compute_oc_residuals
    path = tmp_path/"comparison.csv"
    path.write_text("bjd_tdb,mag\n2456319.5201370143,12.4\n")
    with pytest.raises(ValueError, match="observer midpoint"):
        import_photometry_table(path)
    path.write_text("bjd_tdb,kind\n2456319.5201370143,maximum\n")
    record, = import_photometry_table(path).records
    assert record.time_basis == "BJD TDB"
    assert not compute_oc_residuals([record],t0_hjd=2456319.5,period_days=1)
    residual, = compute_oc_residuals([record],t0_hjd=2456319.5,period_days=1,epoch_basis="BJD TDB")
    assert residual.oc_days == pytest.approx(.0201370143,abs=1e-9)
