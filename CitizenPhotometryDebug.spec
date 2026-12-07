# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\photometry_app\\main.py'],
    pathex=['c:\\Users\\Kay\\Desktop\\Projects\\Photometry'],
    binaries=[],
    datas=[
        ('photometry_app/data/location_map.mbtiles', 'photometry_app/data'),
        ('photometry_app/data/location_map.txt', 'photometry_app/data'),
        ('photometry_app/data/earth_blue_marble.jpg', 'photometry_app/data'),
        ('photometry_app/data/earth_blue_marble.txt', 'photometry_app/data'),
        ('photometry_app/data/milky_way_diffuse.png', 'photometry_app/data'),
        ('photometry_app/data/horizon_meadow.webp', 'photometry_app/data'),
        ('photometry_app/data/exoclock_transits.json', 'photometry_app/data'),
        ('photometry_app/data/transit_limb_darkening.csv', 'photometry_app/data'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\README.md', '.'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\hr_diagram.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\differential_photometry.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\asteroid_comet_detection.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\transient_finder.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\sky_explorer.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\astrostack.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\sky_atlas.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\distance_map.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\observation_deck.md', 'guides'),
        ('c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\guides\\themes_layout_ui.md', 'guides'),
    ],
    hiddenimports=['xisf', 'rawpy', 'pyqtgraph', 'pyqtgraph.opengl', 'OpenGL', 'OpenGL.GL', 'OpenGL.platform.win32', 'OpenGL_accelerate', 'astroquery.vizier', 'astroquery.ipac.nexsci.nasa_exoplanet_archive', 'astropy.tests', 'astropy.tests.runner', 'scipy.special._cdflib', 'imageio', 'imageio.v2', 'imageio.plugins.ffmpeg', 'imageio_ffmpeg'],
    hookspath=['c:\\Users\\Kay\\Desktop\\Projects\\Photometry\\packaging\\hooks'],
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
