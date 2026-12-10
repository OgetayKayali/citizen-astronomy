from __future__ import annotations

import json
import math
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from photometry_app.core.milky_way_assets import (
    MilkyWayAssetInfo,
    MilkyWayManifestLevel,
    MilkyWayTilePyramidAsset,
    parse_milky_way_manifest,
    select_milky_way_level_with_hysteresis,
)
from photometry_app.ui.main_window import (
    _SkyAtlasViewWidget,
    _SkyViewMilkyWayStaticTileMetadata,
    _SkyViewMilkyWayTileMetadataCache,
)
from photometry_app.ui.sky_view_milky_way_gl import (
    OpenGLMilkyWayLayer,
    SkyViewMilkyWayGlUniforms,
    SkyViewMilkyWayTileDrawRequest,
    _SkyViewMilkyWayTextureCacheEntry,
)


def _dummy_uniforms() -> SkyViewMilkyWayGlUniforms:
    return SkyViewMilkyWayGlUniforms(
        viewport_rect=QRectF(0.0, 0.0, 2560.0, 1440.0),
        viewport_width_px=3840,
        viewport_height_px=2160,
        device_pixel_ratio=1.5,
        equatorial_forward=(0.0, 1.0, 0.0),
        equatorial_up=(0.0, 0.0, 1.0),
        equatorial_right=(1.0, 0.0, 0.0),
        half_horizontal_fov_rad=math.radians(30.0),
        half_vertical_fov_rad=math.radians(17.0),
        field_width_deg=60.0,
        opacity=0.35,
        brightness=1.0,
        contrast=1.2,
        saturation=1.1,
        black_point=0.04,
        gamma=1.0,
        flip_horizontal=False,
    )


def _make_mock_gl_functions() -> MagicMock:
    functions = MagicMock()
    functions.glGetError.return_value = 0
    functions.glIsEnabled.return_value = False
    return functions


def _make_layer_with_mock_program() -> OpenGLMilkyWayLayer:
    layer = OpenGLMilkyWayLayer()
    program = MagicMock()
    program.bind.return_value = True
    layer._program = program
    layer._uniform_locations = {
        name: idx
        for idx, name in enumerate(
            [
                "u_viewport_rect",
                "u_viewport_size_px",
                "u_device_pixel_ratio",
                "u_equatorial_forward",
                "u_equatorial_up",
                "u_equatorial_right",
                "u_half_horizontal_fov_rad",
                "u_half_vertical_fov_rad",
                "u_field_width_deg",
                "u_opacity",
                "u_brightness",
                "u_contrast",
                "u_saturation",
                "u_black_point",
                "u_gamma",
                "u_flip_horizontal",
                "u_texture_mode",
                "u_alpha_mode",
                "u_alpha_mask_black",
                "u_alpha_mask_white",
                "u_debug_output_mode",
                "u_debug_sample_mode",
                "u_debug_uv_mode",
                "u_tile_uv_bounds",
                "u_tile_dec_bounds_deg",
                "u_tile_include_max_v",
                "u_tile_debug_color",
                "u_tile_debug_exact_id",
                "u_tile_texture_size",
                "u_tile_texture_core_size",
                "u_tile_texture_border_px",
                "u_debug_override_enabled",
                "u_debug_override_local_uv",
                "u_debug_override_global_uv",
                "u_debug_override_raw_rgb",
                "u_debug_override_toned_rgb",
                "u_debug_override_alpha",
                "u_debug_override_tile_id",
                "u_texture",
            ]
        )
    }
    base_texture = MagicMock()
    layer._texture = base_texture
    layer._texture_cache_key = ("manifest-base", 1)
    layer._texture_width = 2048
    layer._texture_height = 1024
    layer._texture_has_mipmaps = True
    layer._ensure_program = MagicMock(return_value=program)
    layer._ensure_texture = MagicMock(return_value=True)
    return layer


def _make_tile_request(
    x_index: int,
    y_index: int,
    *,
    clip_bounds: tuple[float, float, float, float] = (-0.25, 0.25, -0.25, 0.25),
) -> SkyViewMilkyWayTileDrawRequest:
    return SkyViewMilkyWayTileDrawRequest(
        texture_path=Path(f"L4/{x_index}_{y_index}.tiff"),
        texture_cache_key=("tile", 4, x_index, y_index),
        level=4,
        x_index=x_index,
        y_index=y_index,
        vertices=(),
        uv_bounds=(x_index / 32.0, (x_index + 1) / 32.0, y_index / 16.0, (y_index + 1) / 16.0),
        dec_bounds_deg=(90.0 - (y_index + 1) * 11.25, 90.0 - y_index * 11.25),
        clip_bounds=clip_bounds,
    )


def _make_resident_entry(texture_id: int = 100) -> _SkyViewMilkyWayTextureCacheEntry:
    tex = MagicMock()
    tex.textureId.return_value = texture_id
    return _SkyViewMilkyWayTextureCacheEntry(
        texture=tex,
        width=1028,
        height=1028,
        core_width=1024,
        core_height=1024,
        border_px=2,
        has_mipmaps=True,
        approx_bytes=1028 * 1028 * 4,
    )


class SkyAtlasPR3PerfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])

    def test_all_resident_tiles_skip_stencil_and_base_passes(self) -> None:
        layer = _make_layer_with_mock_program()
        functions = _make_mock_gl_functions()
        base_image = QImage(8, 4, QImage.Format.Format_RGBA8888)
        base_image.fill(QColor(40, 40, 60, 255))

        req_a = _make_tile_request(10, 7, clip_bounds=(-0.5, 0.0, -0.4, 0.2))
        req_b = _make_tile_request(11, 7, clip_bounds=(0.0, 0.5, -0.4, 0.2))
        layer._tile_textures = OrderedDict(
            [
                (req_a.texture_cache_key, _make_resident_entry(101)),
                (req_b.texture_cache_key, _make_resident_entry(102)),
            ]
        )

        # All tiles resident: stencil pass AND base pass should both be skipped.
        did_draw = layer.draw(
            functions,
            _dummy_uniforms(),
            base_image,
            ("manifest-base", 1),
            asset_mode="tiled_manifest",
            base_source="manifest_base",
            tile_requests=(req_a, req_b),
            tile_upload_limit=0,
        )

        self.assertTrue(did_draw)
        self.assertTrue(layer.last_all_requested_tiles_resident)
        self.assertFalse(layer.last_support_mask_used)
        self.assertEqual(layer.last_support_mask_draw_call_count, 0)
        self.assertFalse(layer.last_base_drawn)
        self.assertEqual(layer.last_base_skipped_reason, "all_tiles_resident")
        self.assertEqual(layer.last_base_draw_call_count, 0)
        self.assertEqual(layer.last_tile_draw_call_count, 2)
        self.assertEqual(layer.last_draw_call_count, 2)

        # Partial residency (one deferred tile): stencil pass + base pass must engage.
        req_c = _make_tile_request(12, 7, clip_bounds=(0.5, 0.9, -0.4, 0.2))
        layer._schedule_prepared_tile_future = MagicMock(return_value=False)
        did_draw_partial = layer.draw(
            functions,
            _dummy_uniforms(),
            base_image,
            ("manifest-base", 1),
            asset_mode="tiled_manifest",
            base_source="manifest_base",
            tile_requests=(req_a, req_b, req_c),
            tile_upload_limit=0,
        )

        self.assertTrue(did_draw_partial)
        self.assertFalse(layer.last_all_requested_tiles_resident)
        self.assertTrue(layer.last_support_mask_used)
        self.assertEqual(layer.last_support_mask_draw_call_count, 2)
        self.assertTrue(layer.last_base_drawn)
        self.assertEqual(layer.last_base_draw_call_count, 1)
        self.assertEqual(layer.last_tile_draw_call_count, 2)
        self.assertEqual(layer.last_draw_call_count, 5)

    def test_offscreen_prefetch_tiles_stay_resident_without_drawing(self) -> None:
        layer = _make_layer_with_mock_program()
        functions = _make_mock_gl_functions()
        base_image = QImage(8, 4, QImage.Format.Format_RGBA8888)
        base_image.fill(QColor(20, 20, 30, 255))

        offscreen_req = _make_tile_request(10, 7, clip_bounds=(0.0, 0.0, 0.0, 0.0))
        layer._tile_textures = OrderedDict([(offscreen_req.texture_cache_key, _make_resident_entry(201))])

        did_draw = layer.draw(
            functions,
            _dummy_uniforms(),
            base_image,
            ("manifest-base", 1),
            asset_mode="tiled_manifest",
            base_source="manifest_base",
            tile_requests=(offscreen_req,),
            tile_upload_limit=0,
        )

        self.assertTrue(did_draw)
        self.assertTrue(layer.last_all_requested_tiles_resident)
        self.assertEqual(layer.last_resident_tile_count, 1)
        self.assertEqual(layer.last_drawn_tile_count, 0)
        self.assertEqual(layer.last_draw_call_count, 0)

    def test_tight_clip_bounds_cover_every_tile_pixel_across_views(self) -> None:
        widget = _SkyAtlasViewWidget.__new__(_SkyAtlasViewWidget)

        # Build L4 (32x16 tiles) static metadata.
        tile_count_x, tile_count_y = 32, 16
        tiles: dict[tuple[int, int], _SkyViewMilkyWayStaticTileMetadata] = {}
        for y_idx in range(tile_count_y):
            dec_max = 90.0 - y_idx * 11.25
            dec_min = 90.0 - (y_idx + 1) * 11.25
            for x_idx in range(tile_count_x):
                u_min = x_idx / float(tile_count_x)
                u_max = (x_idx + 1) / float(tile_count_x)
                tiles[(x_idx, y_idx)] = _SkyViewMilkyWayStaticTileMetadata(
                    level=4,
                    x_index=x_idx,
                    y_index=y_idx,
                    texture_path=Path(f"L4/{x_idx}_{y_idx}.tiff"),
                    texture_cache_key=("L4", x_idx, y_idx),
                    is_missing=False,
                    has_signal=True,
                    alpha_coverage=1.0,
                    mean_alpha=0.5,
                    max_alpha=1.0,
                    uv_bounds=(u_min, u_max, y_idx / 16.0, (y_idx + 1) / 16.0),
                    ra_bounds_deg=((0.5 - u_min) * 360.0 % 360.0, (0.5 - u_max) * 360.0 % 360.0),
                    dec_bounds_deg=(dec_min, dec_max),
                    ra_wrap=(x_idx in {15, 16}),
                    include_max_v=(y_idx == tile_count_y - 1),
                    tile_grid_shape=(tile_count_x, tile_count_y),
                    padded_tile=True,
                    gutter_pixels=2,
                    content_region=(2, 2, 1024, 1024),
                )
        metadata_cache = _SkyViewMilkyWayTileMetadataCache(
            cache_key=("test-l4",),
            tile_count_x=tile_count_x,
            tile_count_y=tile_count_y,
            tiles=tiles,
            filesystem_checks=0,
        )

        # Test equatorial Galactic Center (60 deg), near-pole (Dec +78 deg, 60 deg),
        # deep zoom (5 deg), and wide field (110 deg).
        test_views = [
            (266.4, -29.0, 60.0, 34.0),
            (180.0, 78.0, 60.0, 34.0),
            (0.0, 0.0, 60.0, 34.0),
            (266.4, -29.0, 5.0, 2.8125),
            (305.0, 40.0, 110.0, 62.0),
        ]

        tile_list = list(tiles.values())
        for center_ra_deg, center_dec_deg, fov_w_deg, fov_h_deg in test_views:
            ra_rad = math.radians(center_ra_deg)
            dec_rad = math.radians(center_dec_deg)
            fwd = (math.cos(dec_rad) * math.cos(ra_rad), math.cos(dec_rad) * math.sin(ra_rad), math.sin(dec_rad))
            scene = SimpleNamespace(
                viewport_rect=QRectF(0.0, 0.0, 2560.0, 1440.0),
                device_pixel_ratio=1.5,
                field_width_deg=fov_w_deg,
                field_height_deg=fov_h_deg,
                camera_forward=fwd,
                camera_up=(0.0, 0.0, 1.0),
                horizon_to_equatorial_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                milky_way_flip_horizontal=False,
            )

            bounds_list = widget._milky_way_shader_tile_clip_bounds_batch(scene, metadata_cache, tile_list)
            bounds_by_xy = {
                (meta.x_index, meta.y_index): bounds for meta, bounds in zip(tile_list, bounds_list)
            }

            # Sample a 96x54 pixel grid across NDC [-1, 1]^2 using exact fragment shader math.
            cam_f, cam_u, cam_r = widget._reorthonormalized_camera_basis(fwd, (0.0, 0.0, 1.0))
            half_h = math.radians(fov_w_deg * 0.5)
            half_v = math.radians(fov_h_deg * 0.5)
            xs = np.linspace(-0.999, 0.999, 96)
            ys = np.linspace(-0.999, 0.999, 54)
            gx, gy = np.meshgrid(xs, ys)
            x_rad = gx * half_h
            y_rad = gy * half_v
            ang = np.hypot(x_rad, y_rad)
            tan_scale = np.where(ang <= 1.0e-9, 1.0, np.sin(ang) / np.where(ang > 1.0e-9, ang, 1.0))
            fwd_scale = np.cos(ang)
            rx = fwd_scale * cam_f[0] + (cam_r[0] * x_rad + cam_u[0] * y_rad) * tan_scale
            ry = fwd_scale * cam_f[1] + (cam_r[1] * x_rad + cam_u[1] * y_rad) * tan_scale
            rz = fwd_scale * cam_f[2] + (cam_r[2] * x_rad + cam_u[2] * y_rad) * tan_scale
            norm = np.sqrt(rx * rx + ry * ry + rz * rz)
            rx, ry, rz = rx / norm, ry / norm, rz / norm

            ra_frac = np.mod(np.arctan2(ry, rx) + (2.0 * math.pi), 2.0 * math.pi) / (2.0 * math.pi)
            tile_u = np.mod(0.5 - ra_frac, 1.0)
            dec_deg = np.degrees(np.arcsin(np.clip(rz, -1.0, 1.0)))

            tx = np.floor(tile_u * tile_count_x).astype(int) % tile_count_x
            ty = np.clip(np.floor((90.0 - dec_deg) / 11.25).astype(int), 0, tile_count_y - 1)

            for r in range(gy.shape[0]):
                for c in range(gx.shape[1]):
                    x_idx = int(tx[r, c])
                    y_idx = int(ty[r, c])
                    left, right, bottom, top = bounds_by_xy[(x_idx, y_idx)]
                    px = float(gx[r, c])
                    py = float(gy[r, c])
                    self.assertGreater(right, left, msg=f"Visible tile {(x_idx, y_idx)} culled at view {(center_ra_deg, center_dec_deg, fov_w_deg)}")
                    self.assertGreaterEqual(px, left - 1e-6, msg=f"Pixel clipped left for {(x_idx, y_idx)}")
                    self.assertLessEqual(px, right + 1e-6, msg=f"Pixel clipped right for {(x_idx, y_idx)}")
                    self.assertGreaterEqual(py, bottom - 1e-6, msg=f"Pixel clipped bottom for {(x_idx, y_idx)}")
                    self.assertLessEqual(py, top + 1e-6, msg=f"Pixel clipped top for {(x_idx, y_idx)}")

            # On 60 deg Galactic Center view, verify huge overdraw reduction vs full NDC quads
            # across all visible tiles (plus their 1-tile prefetch neighbors).
            if (center_ra_deg, center_dec_deg, fov_w_deg) == (266.4, -29.0, 60.0):
                screen_tiles = {(int(tx[r, c]), int(ty[r, c])) for r in range(gy.shape[0]) for c in range(gx.shape[1])}
                expanded_tiles = {
                    ((x + dx) % tile_count_x, max(0, min(tile_count_y - 1, y + dy)))
                    for x, y in screen_tiles
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                }
                visible_areas = [
                    (bounds_by_xy[xy][1] - bounds_by_xy[xy][0]) * (bounds_by_xy[xy][3] - bounds_by_xy[xy][2])
                    for xy in expanded_tiles
                    if bounds_by_xy[xy][1] > bounds_by_xy[xy][0] and bounds_by_xy[xy][3] > bounds_by_xy[xy][2]
                ]
                # Full screen NDC area is 4.0; total tight quad area across all visible tiles
                # should be under ~2.25x screen area (vs len(expanded_tiles)*4.0 with full-screen quads!).
                self.assertGreater(len(visible_areas), 10)
                self.assertLess(len(visible_areas), len(expanded_tiles))
                self.assertLess(sum(visible_areas), 9.0)

    def test_create_texture_avoids_redundant_second_mipmap_generation(self) -> None:
        layer = OpenGLMilkyWayLayer()
        fake_tex = MagicMock()
        fake_tex.mipLevels.return_value = 11
        fake_tex.isAutoMipMapGenerationEnabled.return_value = True

        img = QImage(32, 32, QImage.Format.Format_RGBA8888)
        img.fill(QColor(80, 90, 100, 200))

        with patch("photometry_app.ui.sky_view_milky_way_gl.QOpenGLTexture", return_value=fake_tex):
            _tex, w, h, has_mipmaps = layer._create_texture(img, repeat_s=False, upload_ready=True)

        self.assertEqual((w, h), (32, 32))
        self.assertTrue(has_mipmaps)
        fake_tex.generateMipMaps.assert_not_called()

    def test_tile_prepare_avoids_double_vertical_mirror_and_preserves_orientation(self) -> None:
        layer = OpenGLMilkyWayLayer()

        with tempfile.TemporaryDirectory() as temp_dir:
            tile_path = Path(temp_dir) / "tile.png"
            tile_image = QImage(8, 8, QImage.Format.Format_RGBA8888)
            tile_image.fill(QColor(10, 20, 30, 0))
            # Top row bright red, bottom row bright blue so any vertical flip is immediately caught.
            for x in range(8):
                tile_image.setPixelColor(x, 0, QColor(240, 20, 20, 200))
                tile_image.setPixelColor(x, 7, QColor(20, 20, 240, 200))
            self.assertTrue(tile_image.save(str(tile_path)))

            tile_request = SkyViewMilkyWayTileDrawRequest(
                texture_path=tile_path,
                texture_cache_key=("orient", str(tile_path), 1),
                level=0,
                x_index=0,
                y_index=0,
                vertices=(),
                padded_tile=True,
                gutter_pixels=1,
                content_region=(1, 1, 6, 6),
                tile_grid_shape=(1, 1),
            )

            entry, _hit = layer._resolve_prepared_tile(tile_request, cache_budget_bytes=1024 * 1024)
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry.upload_image.pixelColor(4, 0), QColor(240, 20, 20, 200))
            self.assertEqual(entry.upload_image.pixelColor(4, 7), QColor(20, 20, 240, 200))

            worker_res = OpenGLMilkyWayLayer._prepare_tile_for_upload_worker(tile_request)
            self.assertIsNotNone(worker_res.entry)
            assert worker_res.entry is not None
            self.assertEqual(worker_res.entry.upload_image.pixelColor(4, 0), QColor(240, 20, 20, 200))
            self.assertEqual(worker_res.entry.upload_image.pixelColor(4, 7), QColor(20, 20, 240, 200))

    def test_level_tile_metadata_cache_retains_multiple_levels_and_skips_is_file(self) -> None:
        widget = _SkyAtlasViewWidget.__new__(_SkyAtlasViewWidget)

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = root / "manifest.json"
            manifest_payload = {
                "schema_version": 1,
                "projection": "equirectangular_celestial",
                "source_name": "demo",
                "source_width": 512,
                "source_height": 256,
                "tile_size": 128,
                "color_space": "srgb",
                "tone_preprocessing": "source_like",
                "orientation": {"ra_increases": "left", "dec_axis": "top_to_bottom"},
                "levels": [
                    {"level": 0, "width": 256, "height": 128, "path": "L0/{x}_{y}.png"},
                    {"level": 1, "width": 512, "height": 256, "path": "L1/{x}_{y}.png"},
                ],
            }
            manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
            for level, cols, rows in ((0, 2, 1), (1, 4, 2)):
                level_dir = root / f"L{level}"
                level_dir.mkdir(parents=True)
                for y in range(rows):
                    for x in range(cols):
                        (level_dir / f"{x}_{y}.png").write_bytes(b"png")

            manifest = parse_milky_way_manifest(manifest_payload, manifest_path=manifest_path)
            asset = MilkyWayTilePyramidAsset(manifest=manifest, path=manifest_path)
            l0, l1 = manifest.levels[0], manifest.levels[1]

            is_file_calls: list[Path] = []
            original_is_file = Path.is_file

            def tracking_is_file(path: Path) -> bool:
                is_file_calls.append(path)
                return original_is_file(path)

            with patch.object(Path, "is_file", tracking_is_file):
                cache_l0, hit0 = widget._milky_way_level_tile_metadata_cache(asset, l0)
                cache_l1, hit1 = widget._milky_way_level_tile_metadata_cache(asset, l1)

            self.assertFalse(hit0)
            self.assertFalse(hit1)
            self.assertFalse(any(root / "L0" in p.parents or root / "L1" in p.parents for p in is_file_calls))
            self.assertFalse(cache_l0.tiles[(0, 0)].is_missing)
            self.assertFalse(cache_l1.tiles[(3, 1)].is_missing)

            # Switching back to L0 after visiting L1 must be an immediate cache hit with zero tile stats.
            stat_calls: list[Path] = []
            original_stat = Path.stat

            def tracking_stat(path: Path, *args: object, **kwargs: object) -> object:
                stat_calls.append(path)
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", tracking_stat):
                cache_l0_again, hit0_again = widget._milky_way_level_tile_metadata_cache(asset, l0)
                cache_l1_again, hit1_again = widget._milky_way_level_tile_metadata_cache(asset, l1)

            self.assertTrue(hit0_again)
            self.assertTrue(hit1_again)
            self.assertIs(cache_l0_again, cache_l0)
            self.assertIs(cache_l1_again, cache_l1)
            self.assertFalse(any(root / "L0" in p.parents or root / "L1" in p.parents for p in stat_calls))

    def test_debug_snapshot_lazy_and_skips_preview_when_manifest_base_available(self) -> None:
        widget = _SkyAtlasViewWidget.__new__(_SkyAtlasViewWidget)
        widget._milky_way_renderer_mode = "opengl"
        widget._sky_view_gl_milky_way_disabled_for_session = False
        widget._sky_view_gl_milky_way_force_cpu = False
        widget._sky_view_gl_milky_way_disabled_by_override = False
        widget._sky_view_gl_milky_way_selected_level = None
        widget._sky_view_gl_milky_way_tile_renderer = "shader"
        widget._sky_view_gl_milky_way_last_tile_debug_records = ()
        widget._sky_view_gl_milky_way_last_tile_debug_snapshot = {}
        widget._sky_view_gl_milky_way_tile_debug_snapshot_dirty = False
        widget._sky_view_gl_milky_way_last_snapshot_scene = None
        widget._sky_view_gl_milky_way_last_snapshot_tile_requests = ()
        widget._sky_view_gl_milky_way_last_source_summary = "2048x1024"
        widget._sky_view_gl_milky_way_last_mesh_build_seconds = 0.0
        widget._milky_way_flip_horizontal = False
        widget._camera_forward = (0.0, 1.0, 0.0)
        widget._camera_up = (0.0, 0.0, 1.0)
        widget._gl_milky_way_layer = SimpleNamespace(
            reset_frame_diagnostics=MagicMock(),
            last_resident_tile_ids=(),
            last_missing_tile_ids=(),
            last_deferred_tile_ids=(),
            last_tile_texture_state=None,
            last_base_drawn=False,
            last_base_source="manifest_base",
            last_all_requested_tiles_resident=True,
            last_base_skipped_reason="all_tiles_resident",
            last_tile_renderer="shader",
            last_empty_tile_skip_count=0,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "manifest.json"
            manifest = parse_milky_way_manifest(
                {
                    "schema_version": 1,
                    "projection": "equirectangular_celestial",
                    "source_name": "demo",
                    "source_width": 16384,
                    "source_height": 8192,
                    "tile_size": 1024,
                    "color_space": "srgb",
                    "tone_preprocessing": "source_like",
                    "orientation": {"ra_increases": "left", "dec_axis": "top_to_bottom"},
                    "levels": [
                        {"level": 0, "width": 2048, "height": 1024, "path": "L0/{x}_{y}.png"},
                        {"level": 3, "width": 16384, "height": 8192, "path": "L3/{x}_{y}.png"},
                    ],
                },
                manifest_path=manifest_path,
            )
            asset = MilkyWayTilePyramidAsset(manifest=manifest, path=manifest_path)
            manifest_base_image = QImage(16, 8, QImage.Format.Format_RGBA8888)
            manifest_base_image.fill(QColor(30, 40, 70, 255))

            widget._milky_way_runtime_asset_info = MagicMock(
                return_value=MilkyWayAssetInfo(
                    asset_mode="tiled_manifest",
                    active_path=manifest_path,
                    gl_suitable=True,
                    cpu_suitable=False,
                    runtime_single_texture_mode="preview_fallback",
                    runtime_single_texture_path=None,
                    active_source_level="L0",
                    asset=asset,
                )
            )
            widget._milky_way_manifest_base_image = MagicMock(return_value=(manifest_base_image, ("manifest-base", 1)))
            widget._milky_way_source_image = MagicMock(side_effect=AssertionError("preview should not load when manifest base exists"))
            widget._milky_way_source_image_cache_key = None
            sample_req = _make_tile_request(10, 7)
            widget._milky_way_visible_tile_requests = MagicMock(return_value=(sample_req,))
            widget._horizon_to_equatorial_vector = lambda v: v
            widget._equatorial_to_horizon_matrix = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            build_spy = MagicMock(wraps=widget._build_milky_way_tile_debug_snapshot)
            widget._build_milky_way_tile_debug_snapshot = build_spy

            scene = SimpleNamespace(
                milky_way_enabled=True,
                milky_way_resolution_mode="high",
                milky_way_opacity=0.8,
                milky_way_render_mode="advanced",
                viewport_rect=QRectF(0.0, 0.0, 2560.0, 1440.0),
                field_width_deg=60.0,
                field_height_deg=34.0,
                device_pixel_ratio=1.5,
                camera_forward=(0.0, 1.0, 0.0),
                camera_up=(0.0, 0.0, 1.0),
                horizon_to_equatorial_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                milky_way_flip_horizontal=False,
            )

            asset_mode, base_image, _key, tile_requests = widget._milky_way_gl_runtime_inputs(scene)
            self.assertEqual(asset_mode, "tiled_manifest")
            self.assertIs(base_image, manifest_base_image)
            self.assertEqual(len(tile_requests), 1)
            widget._milky_way_source_image.assert_not_called()
            build_spy.assert_not_called()
            self.assertTrue(widget._sky_view_gl_milky_way_tile_debug_snapshot_dirty)

            # Calling milky_way_tile_debug_snapshot() rebuilds lazily on demand.
            snap = widget.milky_way_tile_debug_snapshot()
            build_spy.assert_called_once()
            self.assertEqual(snap["requested_tile_ids"], ["L4/10/7"])
            self.assertFalse(widget._sky_view_gl_milky_way_tile_debug_snapshot_dirty)

    def test_advanced_16k_caps_at_16384_while_high_detail_32k_uncapped(self) -> None:
        levels = (
            MilkyWayManifestLevel(level=0, width=2048, height=1024, path="L0/{x}_{y}.tiff"),
            MilkyWayManifestLevel(level=1, width=4096, height=2048, path="L1/{x}_{y}.tiff"),
            MilkyWayManifestLevel(level=2, width=8192, height=4096, path="L2/{x}_{y}.tiff"),
            MilkyWayManifestLevel(level=3, width=16384, height=8192, path="L3/{x}_{y}.tiff"),
            MilkyWayManifestLevel(level=4, width=32768, height=16384, path="L4/{x}_{y}.tiff"),
        )

        # At 4K 60 deg FOV (3840 px / 60 deg = 64 ppd -> needs 23040 px width):
        # Advanced (16k) caps at L3 (16384); High Detail (32k) selects L4 (32768).
        adv_level = select_milky_way_level_with_hysteresis(
            levels,
            viewport_width_px=3840,
            viewport_height_px=2160,
            field_width_deg=60.0,
            field_height_deg=34.0,
            resolution_mode="high",
            previous_level=None,
            max_width=16384,
        )
        hd_level = select_milky_way_level_with_hysteresis(
            levels,
            viewport_width_px=3840,
            viewport_height_px=2160,
            field_width_deg=60.0,
            field_height_deg=34.0,
            resolution_mode="high",
            previous_level=None,
            max_width=None,
        )
        self.assertEqual(adv_level.level, 3)
        self.assertEqual(adv_level.width, 16384)
        self.assertEqual(hd_level.level, 4)
        self.assertEqual(hd_level.width, 32768)

        # Switching down from L4 (high detail) to Advanced (16k) immediately drops to L3.
        switched_level = select_milky_way_level_with_hysteresis(
            levels,
            viewport_width_px=3840,
            viewport_height_px=2160,
            field_width_deg=60.0,
            field_height_deg=34.0,
            resolution_mode="high",
            previous_level=4,
            max_width=16384,
        )
        self.assertEqual(switched_level.level, 3)


if __name__ == "__main__":
    unittest.main()
