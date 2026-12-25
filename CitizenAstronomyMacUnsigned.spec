# -*- mode: python ; coding: utf-8 -*-
"""Unsigned macOS .app bundle for Citizen Astronomy (CAst).

Build only on macOS. This path intentionally skips Velopack packaging/signing so
beta testers can download a zip and force-open the app (right-click → Open).
"""

from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

ROOT = Path(SPECPATH).resolve()
sys.path.insert(0, str(ROOT))
from photometry_app.app_metadata import APP_VERSION  # noqa: E402

APP_NAME = "CitizenAstronomy"
BUNDLE_NAME = "Citizen Astronomy.app"
HOOKS_DIR = ROOT / "packaging" / "hooks"
ICON_ICNS = ROOT / "packaging" / "macos" / "CitizenAstronomy.icns"
ICON_ICO = ROOT / "assets" / "citizen_astronomy.ico"
BUNDLE_SHORT_VERSION = APP_VERSION.split("-", 1)[0]


def data_file(relative_path: str, destination: str = "."):
    source = ROOT / relative_path
    if not source.is_file():
        raise FileNotFoundError(f"Required packaging file is missing: {source}")
    return (str(source), destination)


def data_tree(relative_path: str, destination: str):
    source_root = ROOT / relative_path
    if not source_root.is_dir():
        raise FileNotFoundError(f"Required packaging directory is missing: {source_root}")
    rows = []
    for source in source_root.rglob("*"):
        if source.is_file():
            rows.append((str(source), str(Path(destination) / source.relative_to(source_root).parent)))
    if not rows:
        raise FileNotFoundError(f"Required packaging directory is empty: {source_root}")
    return rows


if sys.platform != "darwin":
    raise SystemExit("CitizenAstronomyMacUnsigned.spec must be built on macOS.")


datas = [
    data_file("README.md"),
    data_file("LICENSE"),
    data_file("assets/citizen_astronomy.ico", "assets"),
    data_file("packaging/MACOS_UNSIGNED_NOTICE.txt", "."),
    data_file("textures/milkyway_2020_4k_preview.png", "textures"),
    data_file("textures/constellation_figures_4k.tif", "textures"),
    data_file("textures/moon_lroc_color_16bit_srgb_8k.tif", "textures"),
    data_file("textures/moon_ldem_16.tif", "textures"),
]
if ICON_ICNS.is_file():
    datas.append(data_file(str(ICON_ICNS.relative_to(ROOT)), "assets"))
if (ROOT / "photometry_app/native/libcast_stellar_lab.dylib").is_file():
    datas.append(data_file("photometry_app/native/libcast_stellar_lab.dylib", "photometry_app/native"))
datas += [data_file(f"guides/{name}", "guides")
          for name in (ROOT / "packaging/assistant_guides.txt").read_text().splitlines()]
datas += [data_file(f"photometry_app/data/{name}", "photometry_app/data")
          for name in (ROOT / "packaging/public_app_data.txt").read_text().splitlines()]
datas += data_tree("assets/moon_tiles", "assets/moon_tiles")
datas += data_tree("assets/mode_launcher", "assets/mode_launcher")
datas += data_tree(
    "textures/milky_way_tiles_32k_padded_lzw_benchmark",
    "textures/milky_way_tiles_32k_padded_lzw_benchmark",
)
datas += collect_data_files("astroquery", includes=["CITATION"])
datas += collect_data_files("astroquery.simbad", includes=["data/query_criteria_fields.json"])
datas += collect_data_files("photutils", includes=["CITATION.rst"])
datas += collect_data_files("astropy")
datas += collect_data_files("astropy.io.votable")
datas += collect_data_files("pyvo")
datas += copy_metadata("photutils")
datas += copy_metadata("astropy")
datas += copy_metadata("numpy")
datas += copy_metadata("pyvo")
datas += copy_metadata("xisf")
datas += copy_metadata("lz4")
datas += copy_metadata("zstandard")
datas += copy_metadata("rawpy")

binaries = []
hiddenimports = [
    "xisf",
    "lz4",
    "lz4.block",
    "zstandard",
    "zstandard.backend_cffi",
    "rawpy",
    "pyqtgraph",
    "pyqtgraph.opengl",
    "OpenGL",
    "OpenGL.GL",
    "OpenGL.platform.darwin",
    "OpenGL_accelerate",
    "astroquery.vizier",
    "astroquery.simbad",
    "astroquery.simbad.core",
    "astroquery.imcce",
    "astroquery.imcce.core",
    "astroquery.jplhorizons",
    "astroquery.jplhorizons.core",
    "astroquery.jplsbdb",
    "astroquery.jplsbdb.core",
    "astroquery.ipac.nexsci.nasa_exoplanet_archive",
    "astropy.tests",
    "astropy.tests.runner",
    "astropy.io.votable",
    "astropy.io.votable.tree",
    "astropy.io.votable.table",
    "scipy.special._cdflib",
    "sklearn.cluster",
    "sklearn.ensemble",
    "sklearn.metrics",
    "sklearn.model_selection",
    "reproject",
    "reproject.interpolation",
    "reproject.interpolation.high_level",
    "imageio",
    "imageio.v2",
    "imageio.plugins.ffmpeg",
    "imageio_ffmpeg",
    "matplotlib.backends.backend_qtagg",
    "keyring",
    "astropy.timeseries",
    "astropy.timeseries.periodograms.bls",
    "astropy.timeseries.periodograms.bls._impl",
    "research_server.ztf_work",
    "research_server.nea_work",
    "research_server.oc_work",
    "research_server.solar_work",
    "research_server.tess_work",
    "research_server.batch_compute",
    "research_server.panel_job",
    "photometry_app.core.tess_pipeline",
    "photometry_app.core.eb_pipeline",
    "photometry_app.core.nea_pipeline",
    "photometry_app.core.nea_tracking_v3",
    "photometry_app.core.nea_tracking_v3_ptx",
    "photometry_app.core.tracking_cuda_driver",
    "photometry_app.core.research_gpu",
    "photometry_app.core.solar_survey",
    "photometry_app.core.solar_instruments",
    "photometry_app.core.solar_catalogs",
    "photometry_app.core.solar_preview",
]

# Unsigned macOS builds intentionally omit Velopack (Windows installer/updater).
for package_name in ("lz4", "zstandard", "pyqtgraph", "imageio_ffmpeg", "rawpy", "batman"):
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(package_name)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

a = Analysis(
    [str(ROOT / "photometry_app" / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(HOOKS_DIR)],
    hooksconfig={},
    runtime_hooks=[
        str(ROOT / "packaging" / "runtime_hooks" / "pyi_rth_astropy_data_fallback.py"),
    ],
    excludes=[
        "pytest",
        "matplotlib.tests",
        "astroquery.dace",
        "cupy",
        "velopack",
    ],
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

icon_path = str(ICON_ICNS) if ICON_ICNS.is_file() else (str(ICON_ICO) if ICON_ICO.is_file() else None)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

app = BUNDLE(
    coll,
    name=BUNDLE_NAME,
    icon=icon_path,
    bundle_identifier="com.citizenastronomy.cast",
    info_plist={
        "CFBundleName": "Citizen Astronomy",
        "CFBundleDisplayName": "Citizen Astronomy",
        "CFBundleShortVersionString": BUNDLE_SHORT_VERSION,
        "CFBundleVersion": APP_VERSION,
        "CFBundleIdentifier": "com.citizenastronomy.cast",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
        "LSPrincipalClass": "NSApplication",
    },
)
