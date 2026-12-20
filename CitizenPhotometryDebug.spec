# -*- mode: python ; coding: utf-8 -*-


from pathlib import Path

a = Analysis(
    [str(Path(SPECPATH) / 'photometry_app/main.py')],
    pathex=[SPECPATH],
    binaries=[],
    datas=[('README.md', '.')] + [
        (f'guides/{name}', 'guides')
        for name in (Path(SPECPATH) / 'packaging/assistant_guides.txt').read_text().splitlines()
    ] + [
        (f'photometry_app/data/{name}', 'photometry_app/data')
        for name in (Path(SPECPATH) / 'packaging/public_app_data.txt').read_text().splitlines()
    ],
    hiddenimports=['xisf', 'rawpy', 'pyqtgraph', 'pyqtgraph.opengl', 'OpenGL', 'OpenGL.GL', 'OpenGL.platform.win32', 'OpenGL_accelerate', 'astroquery.vizier', 'astroquery.ipac.nexsci.nasa_exoplanet_archive', 'astropy.tests', 'astropy.tests.runner', 'astropy.timeseries', 'astropy.timeseries.periodograms.bls', 'astropy.timeseries.periodograms.bls._impl', 'batman', 'scipy.special._cdflib', 'imageio', 'imageio.v2', 'imageio.plugins.ffmpeg', 'imageio_ffmpeg', 'research_server.ztf_work', 'research_server.nea_work', 'research_server.tess_work', 'research_server.batch_compute', 'research_server.panel_job', 'photometry_app.core.tess_pipeline', 'photometry_app.core.nea_pipeline', 'photometry_app.core.nea_tracking_v3', 'photometry_app.core.nea_tracking_v3_ptx', 'photometry_app.core.tracking_cuda_driver', 'photometry_app.core.research_gpu'],
    hookspath=[str(Path(SPECPATH) / 'packaging/hooks')],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['pytest', 'matplotlib.tests', 'astroquery.dace'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='CitizenPhotometryDebug',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='CitizenPhotometryDebug',
)
