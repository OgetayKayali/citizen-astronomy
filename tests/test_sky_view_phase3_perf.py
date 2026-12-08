from __future__ import annotations

import os
import unittest
from datetime import UTC, datetime

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, QRectF
import numpy as np
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication
from unittest.mock import MagicMock, patch

from photometry_app.core.sky_atlas import SkyAtlasObject
from photometry_app.ui.main_window import _SkyAtlasViewWidget, _SkyVisibleObject


_APP = QApplication.instance() or QApplication([])


class SkyViewPhase3PerfBehaviorTests(unittest.TestCase):
    def test_number_only_catalog_labels_follow_zoom_and_selection(self) -> None:
        widget = _SkyAtlasViewWidget()
        try:
            widget._object_label_magnitude_limit = 16
            bright = SkyAtlasObject("NGC 1", "Galaxy", 0, 0, 6, "NGC")
            faint = SkyAtlasObject("NGC 5637", "Galaxy", 0, 0, 14, "NGC")
            unknown = SkyAtlasObject("IC 2", "Nebula", 0, 0, None, "IC")
            named = SkyAtlasObject("Ring Nebula", "Planetary Nebula", 0, 0, 8.8, "NGC")
            widget._field_width_deg = 78
            self.assertEqual([widget._should_label_object(o) for o in (bright, faint, unknown, named)],
                             [True, False, False, True])
            widget._selected_object = unknown
            self.assertTrue(widget._should_label_object(unknown))
            widget._selected_object = None
            widget._field_width_deg = 12
            self.assertTrue(widget._should_label_object(unknown))
            self.assertTrue(widget._should_label_object(faint))
            widget._object_label_magnitude_limit = 8
            self.assertFalse(widget._should_label_object(faint))
        finally:
            widget.close()

    def test_cached_star_designations_enter_as_the_field_narrows(self) -> None:
        from photometry_app.core.sky_atlas import _cached_star_from_entry
        from photometry_app.ui.sky_atlas_object_card import object_names

        def cached(hip, mag):
            return _cached_star_from_entry(dict(name=f"HIP {hip}", ra_deg=0, dec_deg=0, magnitude=mag))

        bayer = cached(112440, 3.97)
        flamsteed = cached(105502, 4.08)
        proper = cached(113963, 2.49)
        self.assertEqual([star.map_label for star in (bayer, flamsteed, proper)],
                         [(4, "λ Peg"), (4, "1 Peg"), (0, "Markab")])
        self.assertEqual(object_names(bayer), ("λ Peg", ("HIP 112440",)))
        self.assertTrue(all(star.label_visible for star in (bayer, flamsteed, proper)))
        self.assertFalse(cached(17, 6).label_visible)

        widget = _SkyAtlasViewWidget()
        try:
            for fov, expected in [(60, (False, False, True)), (35, (True, False, True)),
                                  (15, (True, True, True))]:
                widget._field_width_deg = fov
                self.assertEqual(tuple(widget._should_label_object(star) for star in (bayer, flamsteed, proper)),
                                 expected)
        finally:
            widget.close()

    def test_interactive_paint_releases_waiting_worker_on_error(self) -> None:
        widget = _SkyAtlasViewWidget()
        try:
            with patch.object(widget, "_field_future", MagicMock()), \
                 patch.object(widget, "_sky_view_interaction_state", return_value="drag"):
                def fail():
                    self.assertFalse(widget._field_paint_idle.is_set())
                    raise RuntimeError("paint interrupted")

                with patch.object(widget, "_paint_sky_frame", side_effect=fail), self.assertRaises(RuntimeError):
                    widget.paintGL()
            self.assertTrue(widget._field_paint_idle.is_set())
        finally:
            widget.close()

    def test_centered_atmosphere_zoom_crop_matches_fresh_projection(self) -> None:
        widget = _SkyAtlasViewWidget()
        widget.set_observation_time(datetime(2026, 3, 20, 0, tzinfo=UTC))
        widget.set_bortle_class(8)
        rect = QRectF(0, 0, 640, 400)
        direction = widget._horizon_vector_from_az_alt(110., 23.)
        up = widget._camera_up_for_forward(direction)

        def draw(zooming):
            widget._ground_layer_interaction_defer_active = zooming
            image = QImage(640, 400, QImage.Format.Format_RGBA8888)
            image.fill(QColor(10, 20, 30))
            with QPainter(image) as painter:
                widget._draw_horizon_atmosphere(painter, rect)
            return np.frombuffer(image.constBits(), np.uint8).copy().astype(np.int16)

        widget._set_camera_orientation_state(direction, up, 12.)
        draw(True)
        texture = widget._atmosphere_image_cache_value
        widget._set_camera_orientation_state(direction, up, 15.)
        moving = draw(True)
        self.assertIs(widget._atmosphere_image_cache_value, texture)
        settled = draw(False)
        self.assertGreater(np.ptp(settled[1::4]), 2)
        self.assertLessEqual(int(np.max(np.abs(moving - settled))), 2)

        widget._ground_layer_interaction_defer_active = True
        direction = widget._horizon_vector_from_az_alt(110., 2.)
        widget._set_camera_orientation_state(direction, widget._camera_up_for_forward(direction), 15.)
        self.assertIsNone(widget._atmosphere_zoom_reference_width(rect))
        widget.close()

    def test_unified_partition_skips_fast_star_groups(self) -> None:
        widget = _SkyAtlasViewWidget()
        widget._star_renderer._available = True
        widget._star_renderer._use_instancing = True
        widget._sky_view_star_renderer_disabled_for_session = False

        faint = SkyAtlasObject(
            name="HIP 1",
            object_type="star",
            ra_deg=10.0,
            dec_deg=20.0,
            magnitude=7.0,
            catalog="Hipparcos",
            searchable=False,
            label_visible=False,
            selectable=False,
        )
        named = SkyAtlasObject(
            name="Vega",
            object_type="star",
            ra_deg=279.2,
            dec_deg=38.8,
            magnitude=0.03,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        widget.set_objects((faint, named))
        visible = [
            _SkyVisibleObject(faint, 10.0, 10.0, 1.0, 7.0, 40.0),
            _SkyVisibleObject(named, 20.0, 20.0, 1.0, 0.03, 50.0),
        ]
        fast_groups, rich, gpu = widget._partition_visible_objects(visible)
        self.assertEqual(fast_groups, {})
        self.assertEqual(gpu, [])
        self.assertEqual([item.sky_object.name for item in rich], ["Vega"])

    def test_label_stars_remain_overlay_candidates_while_dragging(self) -> None:
        widget = _SkyAtlasViewWidget()
        widget._star_renderer._available = True
        widget._star_renderer._use_instancing = True
        widget._drag_origin = QPoint(1, 1)
        labeled = SkyAtlasObject(
            name="Vega",
            object_type="star",
            ra_deg=279.2,
            dec_deg=38.8,
            magnitude=0.03,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        fast = SkyAtlasObject(
            name="HIP 2",
            object_type="star",
            ra_deg=11.0,
            dec_deg=21.0,
            magnitude=4.0,
            catalog="Hipparcos",
            searchable=False,
            label_visible=False,
            selectable=False,
        )
        widget.set_objects((fast, labeled))
        visible = [
            _SkyVisibleObject(fast, 10.0, 10.0, 1.0, 4.0, 40.0),
            _SkyVisibleObject(labeled, 20.0, 20.0, 1.0, 0.03, 50.0),
        ]
        fast_groups, rich, gpu = widget._partition_visible_objects(visible)
        self.assertEqual(fast_groups, {})
        self.assertEqual(gpu, [])
        self.assertEqual([item.sky_object.name for item in rich], ["Vega"])

    def test_interaction_busy_skips_hit_grid_rebuild(self) -> None:
        widget = _SkyAtlasViewWidget()
        widget._drag_origin = QPoint(1, 1)
        selected = SkyAtlasObject(
            name="Sel",
            object_type="star",
            ra_deg=1.0,
            dec_deg=2.0,
            magnitude=2.0,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        widget._selected_object = selected
        widget._last_projected_objects = [(5.0, 5.0, 8.0, selected)]
        widget._star_hit_grid.insert(5.0, 5.0, 8.0, selected)
        rich = [_SkyVisibleObject(selected, 12.0, 14.0, 1.0, 2.0, 30.0)]
        painter = MagicMock()
        widget._draw_object_overlays(
            painter,
            rich,
            QRectF(0, 0, 200, 200),
            draw_star_sprites=False,
            ground_geometry=None,
            all_visible_objects=rich,
        )
        self.assertTrue(widget._deferred_hit_grid_dirty)
        self.assertEqual(len(widget._star_hit_grid.query(5.0, 5.0)), 1)

    def test_interaction_busy_draws_labels_without_hit_grid_rebuild(self) -> None:
        widget = _SkyAtlasViewWidget()
        widget._drag_origin = QPoint(1, 1)
        labeled = SkyAtlasObject(
            name="Vega",
            object_type="star",
            ra_deg=279.2,
            dec_deg=38.8,
            magnitude=0.03,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        rich = [_SkyVisibleObject(labeled, 12.0, 14.0, 1.0, 0.03, 30.0)]
        painter = MagicMock()
        label_tuple = (
            (0, 0.0, 0.0, 0.0, 0, "Vega"),
            QFont(),
            QPointF(20.0, 20.0),
            QRectF(20.0, 20.0, 40.0, 12.0),
            "Vega",
            QColor("#ffffff"),
            QColor("#000000"),
            labeled,
        )
        widget._build_object_label_candidates = MagicMock(return_value=[label_tuple])  # type: ignore[method-assign]
        widget._draw_object_overlays(
            painter,
            rich,
            QRectF(0, 0, 200, 200),
            draw_star_sprites=False,
            ground_geometry=None,
            all_visible_objects=rich,
        )
        self.assertTrue(widget._deferred_hit_grid_dirty)
        self.assertGreaterEqual(painter.drawText.call_count, 2)

    def test_drag_and_stable_frames_apply_the_same_label_decluttering(self) -> None:
        widget = _SkyAtlasViewWidget()
        stars = tuple(
            SkyAtlasObject(
                name=name,
                object_type="star",
                ra_deg=279.2 + index,
                dec_deg=38.8,
                magnitude=0.2 + index * 0.1,
                catalog="Local",
                searchable=True,
                label_visible=True,
                selectable=True,
            )
            for index, name in enumerate(("Alpha", "Beta"))
        )
        rich = [
            _SkyVisibleObject(stars[0], 12.0, 14.0, 1.0, 0.2, 30.0),
            _SkyVisibleObject(stars[1], 28.0, 14.0, 1.0, 0.3, 30.0),
        ]

        def overlapping_candidates(_painter, sky_object, magnitude, **_kwargs):
            return (
                (
                    (0, float(magnitude), 0.0, 0.0, 0, sky_object.name),
                    QFont(),
                    QPointF(80.0, 80.0),
                    QRectF(80.0, 68.0, 52.0, 16.0),
                    sky_object.name,
                    QColor("#ffffff"),
                    QColor("#000000"),
                    sky_object,
                ),
            )

        widget._build_object_label_candidates = MagicMock(side_effect=overlapping_candidates)  # type: ignore[method-assign]
        initial_painter = MagicMock()
        widget._draw_object_overlays(
            initial_painter,
            rich,
            QRectF(0, 0, 200, 200),
            draw_star_sprites=False,
            ground_geometry=None,
            all_visible_objects=rich,
        )

        widget._drag_origin = QPoint(1, 1)
        drag_painter = MagicMock()
        widget._build_object_label_candidates.reset_mock()
        widget._draw_object_overlays(
            drag_painter,
            rich,
            QRectF(0, 0, 200, 200),
            draw_star_sprites=False,
            ground_geometry=None,
            all_visible_objects=rich,
        )
        self.assertEqual([call.args[-1] for call in drag_painter.drawText.call_args_list], ["Alpha", "Alpha"])

        widget._drag_origin = None
        stable_painter = MagicMock()
        widget._draw_object_overlays(
            stable_painter,
            rich,
            QRectF(0, 0, 200, 200),
            draw_star_sprites=False,
            ground_geometry=None,
            all_visible_objects=rich,
        )

        self.assertEqual(initial_painter.drawText.call_count, 2)
        self.assertEqual(drag_painter.drawText.call_count, 2)
        self.assertEqual(stable_painter.drawText.call_count, 2)

        # After the previously drawn source pans offscreen, Beta must be measured
        # and pass the normal collision checks in the very same moving frame.
        widget._drag_origin = QPoint(1, 1)
        replacement_painter = MagicMock()
        widget._draw_object_overlays(replacement_painter, rich[1:], QRectF(0, 0, 200, 200),
                                     draw_star_sprites=False, ground_geometry=None, all_visible_objects=rich[1:])
        self.assertEqual([call.args[-1] for call in replacement_painter.drawText.call_args_list], ["Beta", "Beta"])

    def test_cluster_label_clears_a_member_star_during_motion_and_after_release(self) -> None:
        widget = _SkyAtlasViewWidget()
        cluster = SkyAtlasObject(name="Pleiades", object_type="Open Cluster", ra_deg=56.75,
                                 dec_deg=24.1167, magnitude=1.6, catalog="Messier")
        member = SkyAtlasObject(name="Maia", object_type="Star", ra_deg=56.46, dec_deg=24.37,
                                magnitude=3.9, catalog="Local", label_visible=False)
        rich = [_SkyVisibleObject(cluster, 100, 100, 1, 1.6, 50)]
        star = _SkyVisibleObject(member, 340, 93, 1, 3.9, 50)
        image = QImage(400, 200, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        widget._paint_overlay_labels = MagicMock(return_value=1)

        def label_origin():
            widget._draw_object_overlays(painter, rich, QRectF(0, 0, 400, 200), draw_star_sprites=False,
                                         ground_geometry=None, all_visible_objects=[*rich, star])
            labels = widget._paint_overlay_labels.call_args.args[1]
            self.assertEqual([label[2] for label in labels], ["Pleiades"])
            return labels[0][1]

        try:
            initial = label_origin()
            star.x = initial.x() + 1
            widget._drag_origin = QPoint(10, 10)
            moving = label_origin()
            self.assertNotEqual(moving, initial)
            widget._drag_origin = None
            widget._ground_layer_interaction_defer_active = True
            self.assertEqual(label_origin(), moving)
            widget._ground_layer_interaction_defer_active = False
            self.assertEqual(label_origin(), moving)

            # The member no longer blocks the default slot. The cluster should
            # keep the clear alternate slot as it pans, including on release.
            widget._drag_origin = QPoint(10, 10)
            star.x = 340
            rich[0].x += 27
            rich[0].y -= 5
            expected = moving + QPointF(27, -5)
            self.assertEqual(label_origin(), expected)
            widget._drag_origin = None
            self.assertEqual(label_origin(), expected)
        finally:
            painter.end()
            widget.close()

    def test_label_text_and_collision_winner_follow_catalog_priority(self) -> None:
        widget = _SkyAtlasViewWidget()
        image = QImage(300, 200, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        cases = (
            ("IC 1", ("NGC 598", "M33", "Triangulum Galaxy"), "Triangulum Galaxy"),
            ("NGC 7089", ("IC 2", "Messier 2"), "M2"),
            ("IC 3", ("NGC 12",), "NGC 12"),
            ("UGC 4", ("IC 4",), "IC 4"),
            ("UGC 5", (), "UGC 5"),
        )
        candidates = []
        bounds = QRectF(4, 4, 140, 20)
        try:
            for i, (name, aliases, expected) in enumerate(cases):
                # Fainter magnitudes deliberately oppose the naming priority.
                obj = SkyAtlasObject(name, "Galaxy", 1, 2, 9-i, "Local", aliases=aliases)
                c, = widget._build_object_label_candidates(painter, obj, 9-i, hit_radius=10,
                                                            x=100, y=80, is_star=False)
                self.assertEqual(c[4], expected)
                candidates.append((*c[:3], bounds, *c[4:]))
            for i, (_, _, expected) in enumerate(cases):
                result = widget._resolved_non_overlapping_object_label_candidates(
                    list(reversed(candidates[i:])), rect=QRectF(0, 0, 148, 28), object_avoid_bounds={})
                self.assertEqual([v[4] for v in result], [expected])
        finally:
            painter.end()
            widget.close()

    def test_long_label_can_tuck_under_its_marker_in_a_crowded_field(self) -> None:
        widget = _SkyAtlasViewWidget()
        galaxy = SkyAtlasObject("Triangulum Galaxy", "Galaxy", 23.46, 30.66, 5.7, "Messier")
        marker = QRectF(83, 83, 34, 34)
        # The wall blocks all rightward slots. The lower gap is wide enough
        # for the text only when part of it extends back under the marker.
        widget._grid_annotation_bounds = (QRectF(202, 0, 98, 200), QRectF(0, 0, 202, 80))
        c = ((0, 2, -0.84, 5.7, 0, galaxy.name), QFont(), QPointF(120, 95),
             QRectF(120, 80, 110, 20), galaxy.name, QColor("white"), QColor("black"), galaxy)
        result = widget._resolved_non_overlapping_object_label_candidates(
            [c], rect=QRectF(0, 0, 300, 200), object_avoid_bounds={galaxy: marker})
        self.assertEqual(len(result), 1)
        placed = result[0][3]
        self.assertLess(placed.x(), c[3].x())
        self.assertGreater(placed.top(), marker.bottom())
        self.assertFalse(any(placed.intersects(b) for b in widget._grid_annotation_bounds))
        widget.close()

    def test_legacy_fast_groups_can_be_rebuilt_for_visual_fallback(self) -> None:
        widget = _SkyAtlasViewWidget()
        star = SkyAtlasObject(
            name="HIP 3",
            object_type="star",
            ra_deg=12.0,
            dec_deg=22.0,
            magnitude=6.2,
            catalog="Hipparcos",
            searchable=False,
            label_visible=False,
            selectable=False,
        )
        groups = widget._legacy_fast_star_groups_from_visible_objects(
            [_SkyVisibleObject(star, 30.0, 40.0, 1.0, 6.2, 45.0)]
        )
        self.assertEqual(sum(len(points) for points in groups.values()), 1)

    def test_compatibility_activation_is_explicit_and_emitted_once(self) -> None:
        widget = _SkyAtlasViewWidget()
        messages: list[str] = []
        widget.starRendererCompatibilityActivated.connect(messages.append)

        widget._activate_star_renderer_compatibility("VAO creation failed")
        widget._activate_star_renderer_compatibility("second failure")

        self.assertTrue(widget._sky_view_star_renderer_disabled_for_session)
        self.assertTrue(widget._sky_view_gl_stars_last_qpainter_fallback)
        self.assertIn("compatibility=active", widget._sky_view_last_star_renderer_log)
        self.assertIn("VAO creation failed", widget._sky_view_last_star_renderer_log)
        self.assertEqual(len(messages), 1)
        self.assertIn("explicit compatibility rendering is active", messages[0])

    def test_static_gpu_catalog_keeps_only_interactive_stars_in_cpu_candidates(self) -> None:
        widget = _SkyAtlasViewWidget()
        anonymous = SkyAtlasObject(
            name="HIP anonymous",
            object_type="star",
            ra_deg=83.8,
            dec_deg=-5.0,
            magnitude=5.0,
            catalog="Hipparcos",
            searchable=False,
            label_visible=False,
            selectable=False,
        )
        named = SkyAtlasObject(
            name="Named star",
            object_type="star",
            ra_deg=83.8,
            dec_deg=-5.0,
            magnitude=4.0,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        galaxy = SkyAtlasObject(
            name="Galaxy",
            object_type="Galaxy",
            ra_deg=83.8,
            dec_deg=-5.0,
            magnitude=6.0,
            catalog="NGC",
        )
        widget.set_objects((anonymous, named, galaxy))
        widget._star_renderer._available = True
        widget._star_renderer._use_instancing = True

        field_height = widget._field_height_deg(QRectF(widget.rect()))
        gpu_candidates, _ = widget._candidate_objects_for_current_view_with_detail(field_height)

        self.assertNotIn(anonymous, gpu_candidates)
        self.assertIn(named, gpu_candidates)
        self.assertIn(galaxy, gpu_candidates)

        widget._sky_view_star_renderer_disabled_for_session = True
        fallback_candidates, _ = widget._candidate_objects_for_current_view_with_detail(field_height)
        self.assertIn(anonymous, fallback_candidates)

    def test_large_catalog_uses_bounded_dynamic_gpu_path(self) -> None:
        widget = _SkyAtlasViewWidget()
        stars = tuple(
            SkyAtlasObject(
                name=f"HIP {index}",
                object_type="star",
                ra_deg=83.8 + index,
                dec_deg=-5.0,
                magnitude=5.0,
                catalog="Hipparcos",
                searchable=False,
                label_visible=False,
                selectable=False,
            )
            for index in range(2)
        )

        with patch("photometry_app.ui.main_window.MAX_STATIC_CATALOG_STARS", 1):
            widget.set_objects(stars)

        self.assertFalse(widget._star_renderer.has_static_catalog)
        widget._star_renderer._available = True
        widget._star_renderer._use_instancing = True

        field_height = widget._field_height_deg(QRectF(widget.rect()))
        candidates, _ = widget._candidate_objects_for_current_view_with_detail(field_height)
        self.assertTrue(any(star in candidates for star in stars))

        visible = [_SkyVisibleObject(stars[0], 10.0, 10.0, 1.0, 5.0, 40.0)]
        fast_groups, rich, gpu = widget._partition_visible_objects(visible)
        self.assertEqual(fast_groups, {})
        self.assertEqual(rich, [])
        self.assertEqual(gpu, [])

    def test_visual_fallback_groups_include_bright_stars(self) -> None:
        widget = _SkyAtlasViewWidget()
        star = SkyAtlasObject(
            name="Vega",
            object_type="star",
            ra_deg=279.2,
            dec_deg=38.8,
            magnitude=0.03,
            catalog="Local",
            searchable=True,
            label_visible=True,
            selectable=True,
        )
        groups = widget._legacy_fast_star_groups_from_visible_objects(
            [_SkyVisibleObject(star, 30.0, 40.0, 1.0, 0.03, 45.0)]
        )
        self.assertEqual(sum(len(points) for points in groups.values()), 1)

    def test_label_candidate_origin_is_stable_single_anchor(self) -> None:
        origins = _SkyAtlasViewWidget._object_label_candidate_origins(
            x=100.0,
            y=80.0,
            hit_radius=8.0,
            text_width=40.0,
            text_ascent=10.0,
            text_height=14.0,
            baseline_y=75.6,
            is_star=True,
        )
        self.assertEqual(len(origins), 1)
        self.assertGreater(origins[0].x(), 100.0)


if __name__ == "__main__":
    unittest.main()
