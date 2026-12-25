"""Check the offline Sky Atlas payload without building the desktop app."""
import hashlib
import json
from pathlib import Path
import runpy
import tomllib

from jplephem.spk import SPK
import pytest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "photometry_app/data"


def test_packaged_kernels_match_the_manifest():
    manifest = DATA / "sky_atlas_ephemeris.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["kernels"]
    expected = {entry["file"] for entry in entries}
    assert len(expected) == len(entries) == 8
    public = (ROOT / "packaging/public_app_data.txt").read_text().splitlines()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = project["tool"]["setuptools"]["package-data"]["photometry_app"]
    for name in expected | {manifest.name}:
        assert public.count(name) == 1
        assert wheel.count(f"data/{name}") == 1

    for entry in entries:
        path = DATA / entry["file"]
        with path.open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == entry["sha256"], path.name
        with SPK.open(str(path)) as kernel:
            assert {segment.target for segment in kernel.segments} == set(entry["targets"]), path.name


def test_skyfield_hook_collects_offline_tables():
    pytest.importorskip("PyInstaller")
    hook = runpy.run_path(str(ROOT / "packaging/hooks/hook-skyfield.py"))
    tables = {Path(src).name for src, dest in hook["datas"] if Path(dest) == Path("skyfield/data")}
    assert {"iers.npz", "nutation.npz", "delta_t.npz"} <= tables
