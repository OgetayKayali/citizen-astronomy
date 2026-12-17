from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from photometry_app.core.matching import apply_differential_photometry
from photometry_app.core.models import PhotometryMeasurement
from photometry_app.core.reference_pairs import rank_reference_pairs


def test_catalog_exclusion_and_training_eligibility_have_different_scopes():
    from photometry_app.core.matching import select_reference_stars
    from photometry_app.core.models import CatalogStar
    def star(name, seconds, **metadata):
        return CatalogStar("gaia", name, name, seconds/3600, 0., 12., False, metadata=metadata)
    vsx = star("known variable",0)
    # Close ordinary neighbors, Gaia variability and motion metadata alone are not vetoes.
    a = star("A",31, phot_variable_flag="VARIABLE", pm_ra=800.)
    b = star("B",32)
    pool = select_reference_stars([star("inside",29),a,b],[vsx])
    assert {s.source_id for s in pool} == {"A","B"}
    data = {"A":np.zeros(10),"B":np.ones(10),"missing":np.r_[np.zeros(9),np.nan]}
    assert rank_reference_pairs(data,"pair_scatter") == [("A","B")]


def test_field_ranking_can_reject_two_stars_that_drift_together():
    t = np.arange(24)
    series = {"a": 0.2*t, "b": 0.2*t+1, "c": np.sin(t)*0.01,
              "d": np.cos(t)*0.01, "e": np.sin(2*t)*0.01, "f": np.cos(2*t)*0.01,
              "g": np.cos(3*t)*0.01}
    assert rank_reference_pairs(series, "pair_scatter")[0] == ("a","b")
    assert set(rank_reference_pairs(series, "field_scatter")[0]).isdisjoint({"a","b"})


@pytest.mark.parametrize("method", ["pair_scatter","field_scatter"])
def test_automatic_pairs_use_training_only_and_respect_frame_flags_and_manual_ids(method):
    start = datetime(2024,1,1,20,tzinfo=timezone.utc)
    rows = []
    for frame in range(24):
        for source, noise in [("a",0),("b",0),("c",0.014),("d",0.032),("check",0),("target",0)]:
            flux = 5000*(1+noise*np.sin(frame))
            rows.append(PhotometryMeasurement(
                source_id=source,source_name=source,catalog="test",object_name="field",
                file_path=Path(f"{frame}.fit"),observation_time=start+timedelta(minutes=frame),
                exposure_seconds=30,filter_name="V",ra_deg=1,dec_deg=1,x=1,y=1,
                flux=flux,flux_error=10,instrumental_magnitude=None,differential_magnitude=None,
                is_variable=source=="target",is_reference=source!="target",is_check=source=="check"))
    def choose(data):
        return [r.comparison_source_ids for r in apply_differential_photometry(data,2,method)
                if r.is_variable]
    choices = choose(rows)
    assert len(set(map(tuple,choices)))==1 and "check" not in choices[0]
    bad = choices[0][0]
    changed = []
    for row in rows:
        frame = int(row.file_path.stem)
        if row.source_id==bad and frame==19:
            row = replace(row,is_saturated=True)
        if frame>=12 and row.source_id==bad:
            row = replace(row,flux=row.flux*(1+frame))
        if frame==20 and row.is_variable:
            row = replace(row,requested_comparison_source_ids=["d","c"])
        changed.append(row)
    revised = choose(changed)
    assert bad not in revised[19] and len(revised[19])==2
    assert revised[20]==["d","c"]
    assert revised[:19]==choices[:19] and revised[21:]==choices[21:]
