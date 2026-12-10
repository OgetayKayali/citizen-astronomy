"""Regression tests for Sky Atlas deep-zoom performance, alpha preservation, and stress-matrix fixes."""
from __future__ import annotations

from datetime import UTC, datetime
import os
from pathlib import Path
import threading
from time import perf_counter
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from photometry_app.core import milky_way_mask
from photometry_app.core.sky_atlas import (
    SkyAtlasObject,
    _best_available_gaia_npy_cache,
    _best_available_named_star_catalog_cache,
    _gaia_cache_dtype,
    _store_cached_scientific_star_objects,
)
from photometry_app.core.sky_atlas_gaia_tiles import installed_sections
from photometry_app.core.sky_atlas_star_field import StarField, read_cached_star_field
from photometry_app.ui.gl_runtime import GL_DEBUG_ENV_VAR, set_alpha_preserving_blend
from photometry_app.ui.sky_view_milky_way_gl import (
    OpenGLMilkyWayLayer,
    _MILKY_WAY_PREPARED_TILE_EXECUTOR,
)
from photometry_app.ui.sky_view_star_renderer import StarHitGrid


def _ensure_qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _night_canvas():
    from photometry_app.ui.main_window import _SkyAtlasViewWidget

    _ensure_qapp()
    canvas = _SkyAtlasViewWidget()
    canvas.resize(1280, 720)
    canvas.set_observer_context(40.7, -74.0, 10.0, site_name="Test", configured=True)
    canvas.set_simulation_frame_time(datetime(2026, 7, 14, 4, 30, tzinfo=UTC), time_rate=1.0, playing=False)
    return canvas


def test_star_hit_grid_large_items_exact_query() -> None:
    grid = StarHitGrid(cell_size_px=20.0)
    small = SkyAtlasObject("SmallStar", "Star", 10.0, 10.0, 5.0, "Hipparcos")
    huge = SkyAtlasObject("BigMoon", "Natural Satellite", 10.0, 10.0, -12.0, "Solar System")

    grid.insert(100.0, 100.0, 6.0, small)
    grid.insert(100.0, 100.0, 180.0, huge)

    # Querying 120 px away (6 grid cells away) must still find the large item without a linear fallback.
    far_payloads = [item[3] for item in grid.query(220.0, 100.0)]
    assert huge in far_payloads
    assert small not in far_payloads

    near_payloads = [item[3] for item in grid.query(102.0, 102.0)]
    assert small in near_payloads
    assert huge in near_payloads

    grid.clear()
    assert grid.query(100.0, 100.0) == []


def test_static_gpu_star_hit_candidates_cache_accuracy_and_speed() -> None:
    app = _ensure_qapp()
    canvas = _night_canvas()
    try:
        from PySide6.QtCore import QRectF
        from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

        rng = np.random.default_rng(42)
        # 10,000 dense stars inside one 6° spatial bin around RA=266.4°, Dec=-29.0° (Galactic Center)
        ras = rng.uniform(264.5, 269.5, size=10_000)
        decs = rng.uniform(-29.9, -24.5, size=10_000)
        mags = rng.uniform(7.0, 12.9, size=10_000)
        dense_stars = [
            SkyAtlasObject(f"Dense {i}", "Star", float(ras[i]), float(decs[i]), float(mags[i]), "Gaia DR3")
            for i in range(10_000)
        ]
        target_gc = SkyAtlasObject("GC Target", "Star", 266.4, -29.0, 4.2, "Hipparcos")
        seam_star = SkyAtlasObject("RA0 Seam", "Star", 359.995, 10.0, 4.5, "Hipparcos")
        ncp_star = SkyAtlasObject("Polaris Test", "Star", 37.95, 89.26, 2.0, "Hipparcos")
        below_horizon = SkyAtlasObject("South Pole", "Star", 0.0, -89.5, 2.0, "Hipparcos")

        canvas.set_objects((target_gc, seam_star, ncp_star, below_horizon, *dense_stars))
        canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=13.0))
        canvas.set_bortle_class(1)
        canvas.set_show_ground(True)
        canvas.show()
        canvas.repaint()
        app.processEvents()

        # Under QT_QPA_PLATFORM=offscreen, OpenGL does not activate; patch the projection gate
        # so the bin-cache, angular prefilter, RA 0° seam, NCP, and speed assertions run everywhere.
        static_active_patch = (
            patch.object(canvas, "_static_gpu_star_projection_active", return_value=True)
            if not canvas._static_gpu_star_projection_active()
            else None
        )
        if static_active_patch is not None:
            static_active_patch.start()
        try:
            rect = canvas._view_rect()
            cx, cy = rect.center().x(), rect.center().y()

            # 1. Galactic Center deep zoom at 2.0°: exact hit + fast cached hover query
            canvas._set_camera_state(266.4, -29.0, 2.0)
            canvas._sync_camera_targets_to_current()
            # First query builds the lazy per-bin NumPy coordinate cache
            first = canvas._static_gpu_star_hit_candidates(cx, cy)
            assert any(obj.name == "GC Target" for _sx, _sy, _r, obj in first)
            assert len(canvas._spatial_star_bin_coords_cache) > 0

            # Subsequent hover queries must be fast (< 15 ms per query across 10,000 stars in bin)
            t0 = perf_counter()
            for offset in range(10):
                hits = canvas._static_gpu_star_hit_candidates(cx + offset * 0.5, cy)
                assert any(obj.name == "GC Target" for _sx, _sy, _r, obj in hits)
            per_query_ms = (perf_counter() - t0) * 100.0
            assert per_query_ms < 15.0, f"Expected fast cached hit query, got {per_query_ms:.2f} ms"

            # 2. RA 0° seam crossing: query right at RA=0.0° and confirm star at RA=359.995° is hit
            canvas._set_camera_state(0.0, 10.0, 2.0)
            canvas._sync_camera_targets_to_current()
            seam_hits = canvas._static_gpu_star_hit_candidates(cx, cy)
            assert any(obj.name == "RA0 Seam" for _sx, _sy, _r, obj in seam_hits)

            # 3. Near North Celestial Pole
            canvas._set_camera_state(ncp_star.ra_deg, ncp_star.dec_deg, 2.0)
            canvas._sync_camera_targets_to_current()
            ncp_hits = canvas._static_gpu_star_hit_candidates(cx, cy)
            assert any(obj.name == "Polaris Test" for _sx, _sy, _r, obj in ncp_hits)

            # 4. Below-horizon star must be occluded when ground is enabled
            canvas._set_camera_state(below_horizon.ra_deg, below_horizon.dec_deg, 2.0)
            canvas._sync_camera_targets_to_current()
            ground_hits = canvas._static_gpu_star_hit_candidates(cx, cy)
            assert not any(obj.name == "South Pole" for _sx, _sy, _r, obj in ground_hits)

            # 5. Installing a new catalog clears the spatial coord cache
            canvas._install_star_field()
            assert canvas._spatial_star_bin_coords_cache == {}
        finally:
            if static_active_patch is not None:
                static_active_patch.stop()
    finally:
        canvas.close()
        app.processEvents()


def test_milky_way_alpha_mask_scipy_matches_box_blur_fallback() -> None:
    if milky_way_mask._scipy_uniform_filter is None:
        pytest.skip("SciPy uniform_filter is not installed")

    rng = np.random.default_rng(12345)
    y, x = np.mgrid[0:256, 0:256]
    core = np.exp(-(((x - 128.0) ** 2 + (y - 128.0) ** 2) / (2.0 * 48.0 * 48.0)))
    rgb = np.clip(
        np.stack(
            [
                core * 180.0 + rng.uniform(0.0, 25.0, size=(256, 256)),
                core * 140.0 + rng.uniform(0.0, 20.0, size=(256, 256)),
                core * 110.0 + rng.uniform(0.0, 18.0, size=(256, 256)),
            ],
            axis=-1,
        ),
        0,
        255,
    ).astype(np.uint8)

    fast_alpha = milky_way_mask.milky_way_alpha_mask_from_rgb(rgb)
    with patch.object(milky_way_mask, "_scipy_uniform_filter", None):
        ref_alpha = milky_way_mask.milky_way_alpha_mask_from_rgb(rgb)

    diff = np.abs(fast_alpha.astype(np.int16) - ref_alpha.astype(np.int16))
    assert int(diff.max()) <= 1
    assert float(diff.mean()) < 0.01


def test_gaia_declination_band_index_ra_seam_and_windows_reload(tmp_path: Path) -> None:
    root = tmp_path / "sky-atlas"
    root.mkdir(parents=True, exist_ok=True)
    npy_path = root / "gaia_dr3_vmag_le_13p0.npy"

    rows_v1 = np.array(
        [
            (101, 359.95, 10.0, 12.6, 0.5),
            (102, 0.05, 10.0, 12.7, 0.8),
            (103, 180.0, -45.0, 12.6, 0.3),
            (104, 0.02, 10.0, 13.5, 0.4),  # fainter than field limit
        ],
        dtype=_gaia_cache_dtype(),
    )
    np.save(npy_path, rows_v1)

    field = StarField(0.0, 10.0, 0.5, 13.0)
    names_v1 = {s.name for s in read_cached_star_field(tmp_path, field)}
    assert names_v1 == {"Gaia DR3 101", "Gaia DR3 102"}

    # Overwriting the .npy file in place must succeed on Windows (no leaked mmap/file handle)
    # and invalidate the declination band index cache.
    rows_v2 = np.array(
        [
            (201, 359.97, 10.0, 12.8, 0.2),
            (202, 0.03, 10.0, 12.9, 1.1),
        ],
        dtype=_gaia_cache_dtype(),
    )
    np.save(npy_path, rows_v2)

    names_v2 = {s.name for s in read_cached_star_field(tmp_path, field)}
    assert names_v2 == {"Gaia DR3 201", "Gaia DR3 202"}


def test_draw_base_and_drawn_catalog_reuse_above_loaded_star_max_mag() -> None:
    from photometry_app.ui import main_window
    from photometry_app.ui.sky_atlas_settings_dialog import SkyAtlasDisplaySettings

    canvas = _night_canvas()
    try:
        bright = SkyAtlasObject("Vega", "Star", 279.23, 38.78, 0.03, "Hipparcos")
        mid = SkyAtlasObject("MidStar", "Star", 279.5, 38.5, 6.4, "Hipparcos")
        nebula = SkyAtlasObject("M57", "Planetary Nebula", 283.4, 33.0, 8.8, "Messier")
        canvas.set_objects((bright, mid, nebula))
        canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=6.5))
        _ = canvas._current_draw_base()

        # Moving star_magnitude_limit across [6.5, 10.0, 13.0, 18.0] (all >= base max star mag 6.4)
        # must NOT rebuild prepare_base and must NOT synchronously re-run _install_star_field.
        with patch.object(main_window, "prepare_base", wraps=main_window.prepare_base) as prep_base, \
                patch.object(canvas, "_install_star_field", wraps=canvas._install_star_field) as install_sf:
            for mag_limit in (10.0, 13.0, 18.0, 6.5, 13.0):
                canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=mag_limit))
                base = canvas._current_draw_base()
                assert base.cap == pytest.approx(mag_limit)
            assert prep_base.call_count == 0
            assert install_sf.call_count == 0

        # Dropping below 6.4 MUST filter out MidStar from canvas._objects.
        canvas.apply_sky_atlas_display_settings(SkyAtlasDisplaySettings(star_magnitude_limit=5.0))
        assert mid not in canvas._objects
        assert bright in canvas._objects
        assert nebula in canvas._objects

        # Selecting a faint star below the limit still keeps it drawn.
        canvas.set_selected_object(mid)
        assert mid in canvas._objects
    finally:
        canvas.close()


def test_os_scandir_catalog_discovery_and_gaia_sections(tmp_path: Path) -> None:
    root = tmp_path / "sky-atlas"
    root.mkdir(parents=True, exist_ok=True)
    star = SkyAtlasObject("HIP 1", "Star", 1.0, 2.0, 5.0, "Hipparcos")
    _store_cached_scientific_star_objects(root / "hipparcos_vmag_le_6p5.json", (star,), 6.5, catalog_label="Hipparcos")
    _store_cached_scientific_star_objects(root / "hipparcos_vmag_le_12p0.json", (star,), 12.0, catalog_label="Hipparcos")
    np.save(root / "gaia_dr3_vmag_le_13p0.npy", np.array([(1, 1.0, 2.0, 12.6, 0.4)], dtype=_gaia_cache_dtype()))

    best_hip = _best_available_named_star_catalog_cache(root, "hipparcos", 10.0)
    assert best_hip is not None
    assert best_hip[0].name == "hipparcos_vmag_le_12p0.json"
    assert best_hip[1] == pytest.approx(12.0)

    best_gaia = _best_available_gaia_npy_cache(root, 13.0)
    assert best_gaia is not None
    assert best_gaia[0].name == "gaia_dr3_vmag_le_13p0.npy"
    assert best_gaia[1] == pytest.approx(13.0)

    # Complete vs incomplete Gaia tile sections
    complete_sec = root / "gaia_tiles_130_140"
    complete_sec.mkdir()
    (complete_sec / "complete").write_text("ok", encoding="utf-8")
    incomplete_sec = root / "gaia_tiles_140_150"
    incomplete_sec.mkdir()

    found = list(installed_sections(root, 13.0, 15.0))
    assert len(found) == 1
    assert found[0][0] == pytest.approx(13.0)
    assert found[0][1] == pytest.approx(14.0)
    assert found[0][2] == complete_sec

    # Missing directory returns cleanly without raising
    assert _best_available_named_star_catalog_cache(tmp_path / "missing", "hipparcos", 12.0) is None
    assert _best_available_gaia_npy_cache(tmp_path / "missing", 13.0) is None
    assert list(installed_sections(tmp_path / "missing", 13.0, 15.0)) == []


def test_moon_analytic_fast_path_and_sha256_cache(tmp_path: Path) -> None:
    from photometry_app.ui.moon_system import (
        MoonAsyncEphemerisSampler,
        MoonEphemeris,
        MoonTiledTextureManager,
    )

    assert MoonAsyncEphemerisSampler.FAST_PLAYBACK_ANALYTIC_RATE_THRESHOLD <= 300.0

    ephemeris = MoonEphemeris()
    sampler = MoonAsyncEphemerisSampler(ephemeris)
    t_moon = datetime(2026, 7, 29, 4, 0, tzinfo=UTC)
    try:
        with patch.object(sampler, "_request_sample") as submit_async:
            # 1. Fast playback (>= 300x) uses analytic path without async precise submit
            s1 = sampler.state_at_nonblocking(
                t_moon,
                40.7,
                -74.0,
                10.0,
                time_rate=600.0,
                moon_diameter_px=500.0,
            )
            assert s1 is not None
            assert sampler.diagnostics.cache_status == "analytic_fast_playback"
            assert submit_async.call_count == 0

            # 2. Small on-screen Moon (< 120 px) uses analytic path without async precise submit
            s2 = sampler.state_at_nonblocking(
                t_moon,
                40.7,
                -74.0,
                10.0,
                time_rate=1.0,
                moon_diameter_px=32.0,
            )
            assert s2 is not None
            assert sampler.diagnostics.cache_status == "analytic_compact"
            assert submit_async.call_count == 0

            # 3. Active zoom animation (prefer_analytic=True) uses analytic path
            s3 = sampler.state_at_nonblocking(
                t_moon,
                40.7,
                -74.0,
                10.0,
                time_rate=1.0,
                moon_diameter_px=500.0,
                prefer_analytic=True,
            )
            assert s3 is not None
            assert sampler.diagnostics.cache_status == "analytic_interactive"
            assert submit_async.call_count == 0
    finally:
        sampler.shutdown()

    # SHA-256 cache hits on unchanged file and invalidates when modified
    sample_file = tmp_path / "moon_sample.bin"
    sample_file.write_bytes(b"lunar-surface-v1")
    h1 = MoonTiledTextureManager._sha256_file(sample_file)
    h2 = MoonTiledTextureManager._sha256_file(sample_file)
    assert h1 == h2 and len(h1) == 64

    sample_file.write_bytes(b"lunar-surface-v2-modified")
    h3 = MoonTiledTextureManager._sha256_file(sample_file)
    assert h3 != h1

    # _scan_tile_root via os.scandir discovers files cleanly
    tile_root = tmp_path / "moon_tiles"
    lod0 = tile_root / "L0"
    lod0.mkdir(parents=True)
    (lod0 / "0_0.png").write_bytes(b"fake")
    manager = MoonTiledTextureManager(albedo_tile_root=tile_root, normal_tile_root=tile_root)
    try:
        scanned = manager._scan_tile_root(tile_root, "albedo")
        assert len(scanned) == 1
    finally:
        manager.shutdown()


def test_milky_way_worker_single_thread_and_paint_idle_yield() -> None:
    assert getattr(_MILKY_WAY_PREPARED_TILE_EXECUTOR, "_max_workers", 1) == 1

    layer = OpenGLMilkyWayLayer()
    paint_idle = threading.Event()
    layer.set_paint_idle_event(paint_idle)
    assert layer._paint_idle_event is paint_idle

    # Unset event waits cleanly and returns quickly once set by another thread.
    timer = threading.Timer(0.004, paint_idle.set)
    timer.start()
    try:
        t0 = perf_counter()
        OpenGLMilkyWayLayer._yield_for_paint(paint_idle)
        elapsed = perf_counter() - t0
        assert elapsed < 0.05
    finally:
        timer.cancel()


def test_set_alpha_preserving_blend_dispatch() -> None:
    # 1. Prefers functions.glBlendFuncSeparate when present
    fn_with_sep = MagicMock()
    set_alpha_preserving_blend(fn_with_sep)
    fn_with_sep.glBlendFuncSeparate.assert_called_once_with(0x0302, 0x0303, 0x0000, 0x0001)
    fn_with_sep.glBlendFunc.assert_not_called()

    # 2. Falls back to gl.glBlendFuncSeparate when functions lacks glBlendFuncSeparate
    class _FnNoSep:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def glBlendFunc(self, s: int, d: int) -> None:
            self.calls.append((s, d))

    fn_no_sep = _FnNoSep()
    fake_gl = MagicMock()
    set_alpha_preserving_blend(fn_no_sep, gl=fake_gl)
    fake_gl.glBlendFuncSeparate.assert_called_once_with(0x0302, 0x0303, 0x0000, 0x0001)
    assert fn_no_sep.calls == []

    # 3. Falls back to functions.glBlendFunc if neither supports Separate
    class _GlNoSep:
        pass

    set_alpha_preserving_blend(fn_no_sep, gl=_GlNoSep())
    assert fn_no_sep.calls == [(0x0302, 0x0303)]


def test_native_gl_frame_preserves_opaque_alpha(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().casefold() == "offscreen":
        pytest.skip("Native OpenGL framebuffer alpha check requires a non-offscreen Qt platform")

    monkeypatch.setenv(GL_DEBUG_ENV_VAR, "1")
    app = _ensure_qapp()
    canvas = _night_canvas()
    try:
        canvas.set_show_equatorial_grid(True)
        canvas.set_show_alt_az_grid(True)
        canvas.set_show_constellation_lines(True)
        canvas.set_milky_way_render_mode("full")
        canvas._set_camera_state(266.4, -29.0, 60.0)
        canvas._sync_camera_targets_to_current()
        canvas.show()
        for _ in range(3):
            canvas.repaint()
            app.processEvents()
        img = canvas.grabFramebuffer()
        assert not img.isNull()
        from PySide6.QtGui import QImage

        rgba = img.convertToFormat(QImage.Format.Format_RGBA8888)
        arr = np.frombuffer(rgba.constBits(), dtype=np.uint8).reshape(rgba.height(), rgba.width(), 4)
        assert int(arr[..., 3].min()) == 255
    finally:
        canvas.close()
        app.processEvents()


def test_astrobin_search_url_encoding_and_coordinates() -> None:
    import base64
    import json
    from urllib.parse import parse_qs, unquote, urlparse
    import zlib

    from photometry_app.core.sky_atlas import (
        _encode_astrobin_search_params,
        sky_atlas_astrobin_search_url,
    )

    # 1. Exact byte-for-byte parity with live app.astrobin.com/search?p=... serialization
    bortle_expected = (
        "eJy7uaUktaLEVtXcSdXIqCwxpzQVSKsaO4JIEHIGkrmJJckZIZUFCClHHx%2B4bH5eTmVwamJRcoZnXkhmSU5qsWNe"
        "iktqcXJRZkFJZn5eMURXWmJOcaqquYtaUn4RUFF8cXJiTirU3tzMPIgiQ5iFFRC%2BJUhDQWJ6qq0hmArOrAIyDQwA5eU29g%3D%3D"
    )
    bortle_got = _encode_astrobin_search_params(
        {
            "text": {"value": "", "matchType": "ALL", "onlySearchInTitlesAndDescriptions": False},
            "bortle_scale": {"min": 1, "max": 9},
            "page": 1,
            "pageSize": 100,
        }
    )
    assert bortle_got == bortle_expected

    # 2. Target coordinates (RA in minutes = ra_deg * 4, Dec in deg, radius = field_width / 2)
    url = sky_atlas_astrobin_search_url(83.8221, -5.3911, 2.5)
    parsed = urlparse(url)
    assert parsed.scheme == "https"
    assert parsed.netloc == "app.astrobin.com"
    assert parsed.path == "/search"
    p_param = parse_qs(parsed.query)["p"][0]
    raw = zlib.decompress(base64.b64decode(p_param))
    # Strip MessagePack str8/str16 prefix
    if raw[0] == 0xD9:
        qs_text = raw[2:].decode("utf-8")
    elif raw[0] == 0xDA:
        qs_text = raw[3:].decode("utf-8")
    else:
        qs_text = raw[1:].decode("utf-8")
    inner = parse_qs(qs_text)
    coords = json.loads(inner["coords"][0])
    assert coords["raCenter"] == pytest.approx(83.8221 * 4.0, abs=1e-3)
    assert coords["decCenter"] == pytest.approx(-5.3911, abs=1e-4)
    assert coords["radius"] == pytest.approx(1.25, abs=1e-3)

    # 3. Edge clamping (narrow FOV -> min 0.1 deg radius, RA wraparound)
    narrow_url = sky_atlas_astrobin_search_url(-15.0, -95.0, 0.05)
    p_narrow = parse_qs(urlparse(narrow_url).query)["p"][0]
    raw_narrow = zlib.decompress(base64.b64decode(p_narrow))
    qs_narrow = raw_narrow[2 if raw_narrow[0] == 0xD9 else 3:].decode("utf-8")
    coords_narrow = json.loads(parse_qs(qs_narrow)["coords"][0])
    assert coords_narrow["raCenter"] == pytest.approx(345.0 * 4.0, abs=1e-3)
    assert coords_narrow["decCenter"] == pytest.approx(-90.0)
    assert coords_narrow["radius"] == pytest.approx(0.1)


def test_sky_atlas_min_zoom_doubled_for_sky_moon_and_sun() -> None:
    canvas = _night_canvas()
    try:
        assert canvas._SKY_VIEW_MIN_FIELD_WIDTH_DEG == pytest.approx(1.0)
        assert canvas._SKY_VIEW_MOON_FOCUS_MIN_FIELD_WIDTH_DEG == pytest.approx(0.12)
        assert canvas._SKY_VIEW_SUN_FOCUS_MIN_FIELD_WIDTH_DEG == pytest.approx(0.125)

        # Normal deep sky zooms down to 1.0° (2x deeper than prior 2.0° limit)
        canvas._set_camera_state(266.4, -29.0, 1.0)
        assert canvas._field_width_deg == pytest.approx(1.0)
        canvas._set_camera_state(266.4, -29.0, 0.4)
        assert canvas._field_width_deg == pytest.approx(1.0)

        # Moon focus zooms down to 0.12° (2x deeper than prior 0.24° limit)
        moon = SkyAtlasObject("Moon", "Natural Satellite", 42.0, -8.0, -12.0, "Solar System")
        canvas.set_selected_object(moon)
        canvas._set_camera_state(42.0, -8.0, 0.12)
        assert canvas._field_width_deg == pytest.approx(0.12)
        canvas._set_camera_state(42.0, -8.0, 0.05)
        assert canvas._field_width_deg == pytest.approx(0.12)

        # Aiming directly at the rendered topocentric Moon disc without selecting it must also unlock 0.12° zoom
        canvas.set_selected_object(None)
        canvas._moon_focus_zoom_latched = False
        moon_time = datetime(2026, 7, 29, 4, 0, tzinfo=UTC)
        canvas.set_simulation_frame_time(moon_time, time_rate=1.0, playing=False)
        moon_state = canvas._moon_ephemeris.analytic_state_at(moon_time, 40.7, -74.0, 10.0)
        canvas._sky_view_moon_last_state = moon_state
        v_moon = canvas._horizon_vector_from_az_alt(moon_state.azimuth_deg, moon_state.altitude_deg)
        canvas._set_camera_orientation_state(v_moon, canvas._camera_up_for_forward(v_moon), 1.0)
        assert canvas._is_camera_centered_on_moon()
        canvas._set_camera_orientation_state(v_moon, canvas._camera_up_for_forward(v_moon), 0.12)
        assert canvas._field_width_deg == pytest.approx(0.12)

        # Sun focus zooms down to 0.125° (2x deeper than prior 0.25° limit)
        canvas.set_selected_object(None)
        canvas._moon_focus_zoom_latched = False
        sun = canvas._sun
        assert sun is not None
        canvas._set_camera_state(sun.ra, sun.dec, 0.125)
        assert canvas._field_width_deg == pytest.approx(0.125)
    finally:
        canvas.close()


def test_dso_labels_stay_locked_without_jumping_or_edge_clinging_during_panning() -> None:
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter

    canvas = _night_canvas()
    try:
        canvas._set_camera_state(270.0, -24.0, 15.0)
        rect = QRectF(0.0, 0.0, 800.0, 600.0)
        img = QImage(800, 600, QImage.Format.Format_ARGB32_Premultiplied)

        lagoon = SkyAtlasObject("Lagoon Nebula", "Nebula", 270.9, -24.38, 6.0, "Messier", aliases=("M8",))
        ngc = SkyAtlasObject("NGC 6530", "Open Cluster", 271.0, -24.35, 4.6, "NGC")
        star = SkyAtlasObject("Nearby Star", "Star", 271.1, -24.38, 4.0, "Hipparcos")

        # Initial placement at mid-screen where NGC marker blocks Lagoon's right-hand anchor
        def solve_at(lx: float, ly: float, *, grid_box: QRectF | None = None, shift_star: tuple[float, float] = (24.0, 0.0)):
            canvas._grid_annotation_bounds = (grid_box,) if grid_box is not None else ()
            avoid = {
                lagoon: QRectF(lx - 12.0, ly - 12.0, 24.0, 24.0),
                ngc: QRectF(lx + shift_star[0] - 12.0, ly + shift_star[1] - 12.0, 24.0, 24.0),
                star: QRectF(lx + 40.0 - 10.0, ly + 18.0 - 10.0, 20.0, 20.0),
            }
            with QPainter(img) as p:
                cands = [
                    *canvas._build_object_label_candidates(p, lagoon, 6.0, hit_radius=12.0, x=lx, y=ly, is_star=False),
                    *canvas._build_object_label_candidates(p, ngc, 4.6, hit_radius=12.0, x=lx + shift_star[0], y=ly + shift_star[1], is_star=False),
                ]
            return canvas._resolved_non_overlapping_object_label_candidates(cands, rect=rect, object_avoid_bounds=avoid)

        initial = solve_at(400.0, 300.0)
        lagoon_init = next(c for c in initial if c[7] is lagoon)
        init_rel = (lagoon_init[2].x() - 400.0, lagoon_init[2].y() - 300.0)

        # Pan across mid-screen with rotating nearby marker, grid border annotation, and all 4 viewport edges:
        # whenever visible, the relative offset must stay locked to 0.0 px drift (never jumping or edge-clinging).
        for lx, ly, drift in (
            (350.0, 310.0, (20.0, 6.0)),
            (200.0, 588.0, (18.0, -4.0)),   # bottom edge
            (10.0, 300.0, (24.0, 0.0)),     # left edge
            (-10.0, 300.0, (24.0, 0.0)),    # marker off left edge while label still visible
            (785.0, 300.0, (24.0, 0.0)),    # right edge
            (400.0, 8.0, (24.0, 0.0)),      # near top edge (slides off top cleanly if label is above marker)
            (400.0, 300.0, (24.0, 0.0)),    # return to center -> exact same locked offset
        ):
            res = solve_at(lx, ly, grid_box=QRectF(lx - 10.0, ly - 10.0, 80.0, 20.0), shift_star=drift)
            lagoon_cur = next((c for c in res if c[7] is lagoon), None)
            if lagoon_cur is None:
                # Only allowed when the locked label itself moved completely outside the viewport.
                assert ly <= 20.0 or ly >= 580.0 or lx <= 0.0 or lx >= 780.0
                continue
            cur_rel = (lagoon_cur[2].x() - lx, lagoon_cur[2].y() - ly)
            assert cur_rel[0] == pytest.approx(init_rel[0], abs=1e-3)
            assert cur_rel[1] == pytest.approx(init_rel[1], abs=1e-3)
        # Returning to center must show Lagoon again at the exact initial offset
        res_back = solve_at(400.0, 300.0)
        lagoon_back = next(c for c in res_back if c[7] is lagoon)
        assert lagoon_back[2].x() - 400.0 == pytest.approx(init_rel[0], abs=1e-3)
        assert lagoon_back[2].y() - 300.0 == pytest.approx(init_rel[1], abs=1e-3)

        # Same check while Lagoon is selected and panned
        canvas._selected_object = lagoon
        sel_init = next(c for c in solve_at(400.0, 300.0) if c[7] is lagoon)
        sel_rel = (sel_init[2].x() - 400.0, sel_init[2].y() - 300.0)
        sel_panned = next(c for c in solve_at(15.0, 585.0, shift_star=(19.0, 5.0)) if c[7] is lagoon)
        assert sel_panned[2].x() - 15.0 == pytest.approx(sel_rel[0], abs=1e-3)
        assert sel_panned[2].y() - 585.0 == pytest.approx(sel_rel[1], abs=1e-3)

        # Significant zoom change clears remembered offsets cleanly
        canvas._set_camera_state(270.0, -24.0, 5.0)
        solve_at(400.0, 300.0)
        assert canvas._deep_sky_label_offsets_fov_deg == pytest.approx(5.0)
    finally:
        canvas.close()


def test_main_window_search_shortcut_astrobin_button_and_track_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from urllib.parse import parse_qs, urlparse

    from PySide6.QtGui import QDesktopServices, QKeySequence
    from photometry_app.core.models import AppMode
    from photometry_app.ui.main_window import MainWindow

    app = _ensure_qapp()
    cfg = tmp_path / "settings.json"
    state = tmp_path / "state.json"
    cfg.write_text(
        json.dumps({"show_mode_launcher_on_startup": False, "default_settings": {"show_mode_launcher_on_startup": False}}),
        encoding="utf-8",
    )
    state.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_STATE_PATH", str(state))
    monkeypatch.setenv("CITIZEN_PHOTOMETRY_TRAINING_DB", str(tmp_path / "training.sqlite3"))

    win = MainWindow()
    try:
        # Track button removed from upper-left Object Card
        assert not hasattr(win, "_sky_view_track_button")
        assert hasattr(win, "_sky_view_astrobin_button")
        assert win._sky_view_astrobin_button.text() == "AstroBin"

        # Shortcut uses QKeySequence.StandardKey.Find (Ctrl+F on Windows/Linux, Cmd+F on macOS)
        assert win._sky_view_search_shortcut.key() == QKeySequence(QKeySequence.StandardKey.Find)

        # Switching to Sky Atlas mode allows shortcut to open search dialog
        win._handle_mode_launcher_selection(AppMode.SKY_VIEW)
        app.processEvents()
        win._handle_sky_view_search_shortcut()
        app.processEvents()
        dialog = getattr(win, "_sky_view_search_dialog", None)
        assert dialog is not None and dialog.isVisible()
        dialog.close()
        app.processEvents()

        # Selecting an object enables AstroBin button and clicking opens AstroBin with live coords + FOV
        target = SkyAtlasObject("Orion Nebula", "Nebula", 83.8221, -5.3911, 4.0, "Messier", aliases=("M42",))
        win._sky_view_canvas._set_camera_state(83.8221, -5.3911, 1.5)
        win._sky_view_canvas.set_selected_object(target)
        win._sync_sky_view_object_panel(target)
        assert win._sky_view_astrobin_button.isEnabled()
        assert not win._sky_view_astrobin_button.isHidden()

        opened_urls: list[str] = []
        with patch.object(QDesktopServices, "openUrl", side_effect=lambda qurl: opened_urls.append(qurl.toString()) or True):
            win._sky_view_astrobin_button.click()
        assert len(opened_urls) == 1
        parsed = urlparse(opened_urls[0])
        assert parsed.netloc == "app.astrobin.com"
        assert parsed.path == "/search"
        assert "p" in parse_qs(parsed.query)

        # Clearing selection disables/hides AstroBin button
        win._sky_view_canvas.set_selected_object(None)
        win._sync_sky_view_object_panel(None)
        assert not win._sky_view_astrobin_button.isEnabled()
        assert win._sky_view_astrobin_button.isHidden()
    finally:
        win.close()
        app.processEvents()
