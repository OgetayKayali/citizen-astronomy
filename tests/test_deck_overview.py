"""Objects, true frames, the flat sky map, previews, decisions, and the Overview page."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from itertools import combinations
import math
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLayout, QMessageBox

from photometry_app.core.deck_objects import build_deck_objects, merged_exposures, night_count
from photometry_app.core.deck_previews import load_preview, preview_folder, preview_sources, stretch_preview
from photometry_app.core.deck_reports import DISMISS, WATCH, DeckMemory
from photometry_app.core.deck_science import DeckCandidate
from photometry_app.core.deck_summary import DeckSummary, deck_picture_path, load_deck_summary
from photometry_app.core.observation_deck import (
    load_observation_deck_library,
    remove_observation_deck_root,
    save_observation_deck_library,
    scan_observation_deck,
    set_observation_deck_exclusions,
)
from photometry_app.ui.astro_tools_panel import AstroToolsPanel
from photometry_app.core.deck_moves import apply_moved_images
from photometry_app.ui.deck_charts import breakdown
from photometry_app.ui.deck_style import filter_color
from photometry_app.ui.deck_overview import DeckOverview, _ObjectCard
from photometry_app.ui.deck_sky_map import DeckSkyMap, _mercator, quiet_meridian


def write_light(path: Path, when: str, *, ra: float | None = 10.68, dec: float = 41.27, angle: float = 0.0, mirrored: bool = False,
                name: str | None = "M 31", band: str = "L", seconds: float = 300.0, shape=(80, 120), scale: float = 60.0, solved: bool = True, data=None, kind="Light") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = fits.Header()
    header["IMAGETYP"], header["FILTER"], header["EXPTIME"], header["DATE-OBS"] = kind, band, seconds, when
    header["INSTRUME"], header["TELESCOP"] = "TestCam", "TestScope"
    if name is not None:
        header["OBJECT"] = name
    if ra is not None and solved:
        c, s, step = math.cos(math.radians(angle)), math.sin(math.radians(angle)), scale / 3600
        flip = -1.0 if mirrored else 1.0
        header["CTYPE1"], header["CTYPE2"], header["CRVAL1"], header["CRVAL2"] = "RA---TAN", "DEC--TAN", ra, dec
        header["CRPIX1"], header["CRPIX2"] = shape[1] / 2 + 0.5, shape[0] / 2 + 0.5
        header["CD1_1"], header["CD1_2"], header["CD2_1"], header["CD2_2"] = -step * c, step * s * flip, step * s, step * c * flip
    elif ra is not None:
        header["RA"], header["DEC"], header["FOCALLEN"], header["XPIXSZ"] = ra, dec, 206.265, scale
    fits.writeto(path, (np.full(shape, 100.0) if data is None else data).astype(np.float32), header)
    return path


class DeckCase(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "Astro"
        environment = patch.dict(os.environ, {"CITIZEN_PHOTOMETRY_OBSERVATION_DECK_PATH": str(self.base / "deck" / "deck.json")})
        environment.start()
        self.addCleanup(environment.stop)

    def objects(self, **options):
        return build_deck_objects(scan_observation_deck(self.root), **options)


class DeckObjectsTest(DeckCase):
    def test_frame_corners_match_the_plate_solution_at_any_angle_and_flip(self) -> None:
        for index, (angle, mirrored) in enumerate([(0, False), (37, False), (-128, False), (90, True), (200, True)]):
            with self.subTest(angle=angle, mirrored=mirrored):
                path = write_light(self.base / f"case{index}" / "M31" / "a.fits", "2025-01-01T20:00:00", angle=angle, mirrored=mirrored)
                item = build_deck_objects(scan_observation_deck(self.base / f"case{index}"))[0]
                frame = item.frames[0]
                self.assertTrue(frame.solved)
                wcs = WCS(fits.getheader(path))
                for (dx, dy), pixel in zip(frame.corner_offsets(), ((-0.5, -0.5), (119.5, -0.5), (119.5, 79.5), (-0.5, 79.5))):
                    ra, dec = wcs.pixel_to_world_values(*pixel)
                    right = -math.remainder(float(ra) - 10.68, 360) * math.cos(math.radians(float(dec)))
                    self.assertAlmostEqual(right, dx, delta=0.03)
                    self.assertAlmostEqual(float(dec) - 41.27, dy, delta=0.03)

    def test_aliases_and_folders_become_one_object(self) -> None:
        write_light(self.root / "2024" / "a.fits", "2024-09-01T20:00:00", name="M 31")
        write_light(self.root / "Andromeda" / "b.fits", "2025-09-01T20:00:00", name="NGC 224", band="Ha", seconds=600)
        write_light(self.root / "Session 3" / "c.fits", "2026-09-01T20:00:00", name=None)
        items = self.objects()
        self.assertEqual([(item.name, item.common_name) for item in items], [("M31", "Andromeda Galaxy")])
        self.assertEqual([(g.filter_name, g.text) for g in items[0].exposures], [("L", "2 × 300 s"), ("Ha", "1 × 600 s")])
        self.assertEqual(items[0].constellation, "Andromeda")
        self.assertEqual(len(items[0].nights), 3)

    def test_a_few_wrong_plate_solutions_stay_with_their_object(self) -> None:
        for index in range(20):
            write_light(self.root / "M31" / f"{index}.fits", f"2025-01-05T20:{index:02d}:00")
        write_light(self.root / "M31" / "wrong.fits", "2025-01-05T21:00:00", ra=257.4, dec=-39.0)
        write_light(self.root / "M31" / "panel.fits", "2025-01-05T21:10:00", dec=50.0)
        write_light(self.root / "Elsewhere" / "a.fits", "2025-01-05T22:00:00", ra=100.0, dec=0.0)
        items = self.objects()
        self.assertEqual(sorted(len(item.images) for item in items), [1, 1, 21])
        self.assertAlmostEqual(max(items, key=lambda item: len(item.images)).ra_deg, 10.68, places=2)

    def test_unnamed_images_are_named_by_what_they_point_at(self) -> None:
        write_light(self.root / "2025-01-05" / "a.fits", "2025-01-05T20:00:00", name=None, ra=83.82, dec=-5.39)
        self.assertEqual(self.objects()[0].name, "M42")

    def test_images_without_any_position_are_still_listed(self) -> None:
        write_light(self.root / "Comet" / "a.fits", "2025-01-05T20:00:00", name="C/2025 X1", ra=None)
        item = self.objects()[0]
        self.assertEqual((item.name, item.frames, item.constellation), ("C/2025 X1", (), ""))

    def test_a_session_across_midnight_is_one_night(self) -> None:
        for index, when in enumerate(("2025-01-05T23:30:00", "2025-01-06T00:30:00", "2025-01-06T04:00:00", "2025-01-06T22:00:00")):
            write_light(self.root / "M31" / f"{index}.fits", when)
        nights = self.objects()[0].nights
        self.assertEqual([(night.night, night.exposures[0].count) for night in nights], [(date(2025, 1, 6), 1), (date(2025, 1, 5), 3)])
        self.assertEqual(self.objects(timezone="Not/AZone")[0].nights, nights)

    def test_mosaic_panels_flips_and_dithers(self) -> None:
        write_light(self.root / "M31" / "a.fits", "2025-01-05T20:00:00")
        write_light(self.root / "M31" / "dither.fits", "2025-01-05T20:10:00", ra=10.72)
        write_light(self.root / "M31" / "flipped.fits", "2025-01-05T23:10:00", angle=180)
        write_light(self.root / "M31" / "panel.fits", "2025-01-05T20:20:00", dec=42.6)
        write_light(self.root / "M31" / "turned.fits", "2025-01-05T20:30:00", angle=45)
        self.assertEqual([frame.image_count for frame in self.objects()[0].frames], [3, 1, 1])

    def test_excluded_and_calibration_images_do_not_count(self) -> None:
        keep = write_light(self.root / "M31" / "Lights" / "a.fits", "2025-01-05T20:00:00")
        drop = write_light(self.root / "M31" / "Lights" / "b.fits", "2025-01-05T20:10:00")
        write_light(self.root / "M31" / "Darks" / "d.fits", "2025-01-05T21:00:00", kind="Dark")
        library, _count = set_observation_deck_exclusions(scan_observation_deck(self.root), [drop], excluded=True)
        items = build_deck_objects(library)
        self.assertEqual([image.path for image in items[0].images], [keep])
        self.assertEqual((sum(g.count for g in merged_exposures(items)), night_count(items)), (1, 1))

    def test_orientation_survives_saving(self) -> None:
        write_light(self.root / "M31" / "a.fits", "2025-01-05T20:00:00", angle=30, mirrored=True)
        library = scan_observation_deck(self.root)
        path = save_observation_deck_library(library, self.base / "saved.json")
        self.assertEqual(load_observation_deck_library(path), library)
        self.assertIsNotNone(library.images[0].rotation_deg)


class DeckPreviewTest(DeckCase):
    def test_previews_keep_row_order_and_are_cached_outside_the_archive(self) -> None:
        data = np.random.default_rng(1).normal(1000, 5, (80, 120))
        data[:10, :10] += 4000
        path = write_light(self.root / "M31" / "a.fits", "2025-01-05T20:00:00", data=data)
        before = sorted(self.root.rglob("*"))
        preview = load_preview(path)
        self.assertEqual(preview.shape, (80, 120, 3))
        self.assertGreater(preview[:8, :8].mean(), 200)
        self.assertLess(preview[-20:, -20:].mean(), 90)
        self.assertEqual(sorted(self.root.rglob("*")), before)
        self.assertEqual(len(list(preview_folder().glob("*.jpg"))), 1)
        with patch("photometry_app.core.deck_previews.read_image_data", side_effect=AssertionError("not cached")):
            self.assertEqual(load_preview(path).shape, (80, 120, 3))

    def test_odd_images_do_not_break_previews(self) -> None:
        self.assertEqual(stretch_preview(np.zeros((50, 60))).max(), 0)
        self.assertEqual(stretch_preview(np.full((3, 50, 60), np.nan)).shape, (50, 60, 3))
        self.assertEqual(stretch_preview(np.random.default_rng(0).random((1500, 3000, 3)), size=600).shape[2], 3)

    def test_a_finished_stack_is_the_first_choice(self) -> None:
        write_light(self.root / "M31" / "Lights" / "a.fits", "2025-01-05T20:00:00")
        stack = write_light(self.root / "M31" / "Integration" / "stack.fits", "2025-01-05T20:00:00")
        self.assertEqual(preview_sources(self.objects()[0])[0].path, stack)


class DeckMemoryTest(DeckCase):
    def candidate(self, ra: float = 150.0) -> DeckCandidate:
        return DeckCandidate("SN-001", "s", "TF-001", "M81", "L", ra, 69.0, "check", "appeared", 9.0, 1, 2, 3, 6, None, None)

    def test_decisions_belong_to_a_place_on_the_sky(self) -> None:
        DeckMemory().decide(self.candidate(), DISMISS)
        again = DeckMemory()
        self.assertEqual(again.decision(self.candidate(150.0 + 1 / 3600)), DISMISS)
        self.assertIsNone(again.decision(self.candidate(150.1)))
        again.decide(self.candidate(), WATCH)
        self.assertEqual(DeckMemory().decision(self.candidate()), WATCH)
        again.decide(self.candidate(), None)
        self.assertIsNone(DeckMemory().decision(self.candidate()))

    def test_only_images_added_after_the_first_look_are_new(self) -> None:
        self.assertEqual(DeckMemory().new_images({"m31": 10}), {})
        memory = DeckMemory()
        self.assertEqual(memory.new_images({"m31": 28, "m33": 4}), {"m31": 18, "m33": 4})
        memory.mark_seen("m31", 28)
        self.assertEqual(DeckMemory().new_images({"m31": 28, "m33": 4}), {"m33": 4})

    def test_a_damaged_file_starts_fresh(self) -> None:
        path = self.base / "deck" / "deck_memory.json"
        path.parent.mkdir(parents=True)
        path.write_text("{broken", encoding="utf-8")
        self.assertIsNone(DeckMemory().decision(self.candidate()))


class DeckUiCase(DeckCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def pump(self, until, seconds: float = 20.0) -> None:
        deadline = time.monotonic() + seconds
        while not until():
            QApplication.processEvents()
            time.sleep(0.005)
            self.assertLess(time.monotonic(), deadline, "Timed out")
        QApplication.processEvents()

    def archive(self) -> None:
        write_light(self.root / "M31" / "a.fits", "2025-09-05T20:00:00", angle=30)
        write_light(self.root / "M31" / "b.fits", "2025-10-05T20:00:00", angle=30, band="Ha", seconds=600)
        write_light(self.root / "M42" / "a.fits", "2025-01-05T20:00:00", name="M 42", ra=83.82, dec=-5.39)
        write_light(self.root / "M101" / "a.fits", "2025-04-05T20:00:00", name="M 101", ra=210.8, dec=54.35, solved=False)


class DeckSkyMapTest(DeckUiCase):
    def map(self) -> DeckSkyMap:
        self.archive()
        sky = DeckSkyMap()
        sky.resize(1100, 520)
        sky.show()
        sky.set_objects(self.objects())
        QApplication.processEvents()
        self.addCleanup(sky.deleteLater)
        return sky

    def test_dragging_never_leaves_the_map_and_north_stays_up(self) -> None:
        sky = self.map()
        for width in (360.0, 200.0, 90.0, 30.0, 4.0):
            for dx, dy in ((0, 900), (0, -900), (900, 0), (-900, 0), (700, 700), (-700, -700)):
                sky._set_view(sky._limited(0.0, 0.0, sky.width() / width))
                for _ in range(4):
                    QTest.mousePress(sky, Qt.MouseButton.LeftButton, pos=QPoint(550, 260))
                    start = sky._drag
                    self.assertIsNotNone(start)
                    delta = QPointF(dx, dy)
                    now = start[1]
                    sky._set_view(sky._limited(now.view.left + delta.x() / now.scale, now.declination(now.center_y + delta.y() / now.scale), now.scale))
                    sky._drag = None
                p = sky._projection()
                top = 90.0 + (float(_mercator(85.0)) - 90.0) * p.blend
                if p.height / p.scale < 2 * top:
                    self.assertLessEqual(abs(p.center_y) + p.height / 2 / p.scale, top + 1e-3)
                if p.width / p.scale < 360:
                    self.assertLessEqual(abs(p.view.left) + p.width / 2 / p.scale, 180 + 1e-6)
                self.assertTrue(all(math.isfinite(v) for v in (p.view.left, p.view.dec, p.view.scale)))
                north, south = p.point(10.0, 30.0), p.point(10.0, 10.0)
                self.assertAlmostEqual(north.x(), south.x(), places=6)
                self.assertLess(north.y(), south.y())
                sky.grab()

    def test_zooming_keeps_the_sky_under_the_cursor(self) -> None:
        sky = self.map()
        at = QPointF(400, 200)
        sky._set_view(sky._zoomed(at, 1.6))
        for factor in (1.3,) * 14 + (1 / 1.3,) * 8:
            p = sky._projection()
            left = p.view.left - (at.x() - p.width / 2) / p.scale
            dec = p.declination(p.center_y - (at.y() - p.height / 2) / p.scale)
            sky._set_view(sky._zoomed(at, factor))
            q = sky._projection()
            self.assertAlmostEqual(q.width / 2 - (left - q.view.left) * q.scale, at.x(), delta=0.5)
            self.assertAlmostEqual(float(q.y(dec)), at.y(), delta=0.5)

    def test_the_edge_avoids_objects(self) -> None:
        center = quiet_meridian([10.68, 23.4, 83.8, 85.2, 210.8, 271.0])
        edge = (center + 180) % 360
        self.assertTrue(85.2 < edge < 210.8, edge)
        self.assertEqual(quiet_meridian([]), 0.0)
        self.assertAlmostEqual(quiet_meridian([100.0]), 100.0)

    def test_frames_reach_true_size_and_can_be_clicked(self) -> None:
        sky = self.map()
        sky.grab()
        self.assertIn("enlarged", sky.scale_text())  # Two degrees is only six pixels on this whole-sky map.
        sky.hide()
        clicked: list[str] = []
        sky.object_clicked.connect(clicked.append)
        key = next(item.key for item in sky._objects if item.name == "M31")
        sky.set_selected(key)
        sky.show_close_up(key)
        sky.grab()
        self.assertIn("true size", sky.scale_text())
        placed = next(p for p in sky._placed if p.item.key == key)
        a, b = placed.corners[:2]
        measured = math.hypot(a.x() - b.x(), a.y() - b.y()) / sky._projection().local_scale(41.27)
        self.assertAlmostEqual(measured, 2.0, delta=0.05)
        QTest.mouseClick(sky, Qt.MouseButton.LeftButton, pos=placed.polygon.boundingRect().center().toPoint())
        self.assertEqual(clicked, [key])

    def _frame_widths(self, sky: DeckSkyMap) -> dict[str, float]:
        sky.grab()
        return {
            placed.item.name: placed.polygon.boundingRect().width() for placed in sky._placed if placed.main
        }

    def test_moving_never_resizes_a_frame(self) -> None:
        for name, dec, scale in (("low", 5.0, 60.0), ("high", 63.0, 60.0), ("tiny", 40.0, 6.0)):
            write_light(self.root / name / "a.fits", "2025-01-05T20:00:00", name=name, ra=20.0, dec=dec, scale=scale)
        sky = DeckSkyMap()
        self.addCleanup(sky.deleteLater)
        sky.resize(1600, 900)
        sky.show()
        sky.set_objects(self.objects())
        for degrees_across in (300.0, 200.0, 140.0, 100.0, 60.0):
            seen: dict[str, set[float]] = {}
            for dec in range(-20, 86, 5):
                sky._set_view(sky._limited(0.0, float(dec), sky.width() / degrees_across))
                for name, width in self._frame_widths(sky).items():
                    seen.setdefault(name, set()).add(round(width, 3))
            with self.subTest(degrees_across=degrees_across):
                self.assertEqual({name: len(widths) for name, widths in seen.items()}, dict.fromkeys(seen, 1))

    def test_frames_overlap_only_where_the_images_do(self) -> None:
        # Two degrees wide each: the first pair is 1.5 degrees apart, the second 2.5.
        for name, ra in (("a", 30.0), ("b", 30.0 + 1.5 / math.cos(math.radians(60))), ("c", 60.0), ("d", 60.0 + 2.5 / math.cos(math.radians(60)))):
            write_light(self.root / name / "x.fits", "2025-01-05T20:00:00", name=name, ra=ra, dec=60.0)
        sky = DeckSkyMap()
        self.addCleanup(sky.deleteLater)
        sky.resize(1600, 900)
        sky.show()
        sky.set_objects(self.objects())
        for degrees_across in (130.0, 60.0, 30.0):
            sky._set_view(sky._limited(sky._projection().view.left, 60.0, sky.width() / degrees_across))
            for first, second, expected in (("a", "b", True), ("c", "d", False)):
                item = next(entry for entry in sky._objects if entry.name == first)
                sky._set_view(sky._limited(float((item.ra_deg - sky._central_ra + 180) % 360 - 180), 60.0, sky.width() / degrees_across))
                sky.grab()
                placed = {entry.item.name: entry.polygon.boundingRect() for entry in sky._placed}
                with self.subTest(degrees_across=degrees_across, pair=first + second):
                    self.assertEqual(placed[first].intersects(placed[second]), expected)

    def _sky_with(self, *fields) -> DeckSkyMap:
        for index, (ra, dec, angle) in enumerate(fields):
            write_light(self.root / f"f{index}" / "a.fits", "2025-01-05T20:00:00", name=f"f{index}", ra=ra, dec=dec, angle=angle, scale=60.0, shape=(320, 480))  # 8 by 5.3 degrees
        sky = DeckSkyMap()
        self.addCleanup(sky.deleteLater)
        sky.resize(1600, 800)
        sky.show()
        sky.set_objects(self.objects())
        return sky

    def test_outlines_follow_the_plate_solution_at_every_zoom(self) -> None:
        fields = ((20.0, 0.0, 0.0), (40.0, 45.0, 30.0), (60.0, 75.0, -50.0), (80.0, -70.0, 100.0))
        sky = self._sky_with(*fields)
        checked: set[tuple[float, str]] = set()
        for degrees_across in (360.0, 200.0, 90.0):
            for ra, dec, _angle in fields:
                sky._set_view(sky._limited(float((ra - sky._central_ra + 180) % 360 - 180), dec, sky.width() / degrees_across))
                sky.grab()
                now = sky._projection()
                for placed in sky._placed:
                    wcs = WCS(fits.getheader(placed.frame.image.path))
                    for corner, pixel in zip(placed.corners, ((-0.5, -0.5), (479.5, -0.5), (479.5, 319.5), (-0.5, 319.5))):
                        checked.add((degrees_across, placed.item.name))
                        expected = now.point(*(float(value) for value in wcs.pixel_to_world_values(*pixel)))
                        with self.subTest(degrees_across=degrees_across, frame=placed.item.name, corner=pixel):
                            self.assertLess(math.hypot(corner.x() - expected.x(), corner.y() - expected.y()), 0.5)
        self.assertEqual(len(checked), 3 * len(fields))

    def test_frames_stretch_toward_the_poles_like_the_sky(self) -> None:
        sky = self._sky_with((20.0, 0.0, 0.0), (60.0, 70.0, 0.0))
        sky.grab()
        shape = {placed.item.name: placed.polygon.boundingRect() for placed in sky._placed}
        self.assertAlmostEqual(shape["f0"].width() / shape["f0"].height(), 1.5, delta=0.03)
        self.assertGreater(shape["f1"].width() / shape["f1"].height(), 1.5 / math.cos(math.radians(70)))

    def test_a_frame_over_the_pole_spans_the_map(self) -> None:
        sky = self._sky_with((20.0, 0.0, 0.0), (100.0, 89.0, 20.0))
        sky.set_picture(next(item.key for item in sky._objects if item.name == "f1"), QImage(8, 8, QImage.Format.Format_RGB32))
        for degrees_across in (360.0, 120.0):
            sky._set_view(sky._limited(0.0, 80.0, sky.width() / degrees_across))
            self.assertFalse(sky.grab().isNull())
        sky.show_whole_sky()
        sky._stop_flight()
        sky._set_view(sky._whole_view())
        sky.grab()
        polar = next(placed for placed in sky._placed if placed.item.name == "f1")
        self.assertGreater(polar.polygon.boundingRect().width(), 0.9 * 360 * sky._projection().scale)

    def test_a_tiny_frame_stays_visible_and_says_so(self) -> None:
        write_light(self.root / "tiny" / "a.fits", "2025-01-05T20:00:00", name="tiny", scale=2.0)
        sky = DeckSkyMap()
        self.addCleanup(sky.deleteLater)
        sky.resize(1100, 520)
        sky.show()
        sky.set_objects(self.objects())
        self.assertAlmostEqual(self._frame_widths(sky)["tiny"], 16.0, places=3)
        self.assertIn("enlarged", sky.scale_text())

    def test_small_and_odd_sizes_paint(self) -> None:
        sky = self.map()
        for size in ((420, 220), (430, 1200), (2400, 230)):
            sky.resize(*size)
            QApplication.processEvents()
            sky.show_whole_sky()
            self.assertFalse(sky.grab().isNull())


class DeckOverviewTest(DeckUiCase):
    def page(self) -> DeckOverview:
        self.archive()
        self.opened: list[Path] = []
        page = DeckOverview(open_folder=self.opened.append)
        page.resize(1400, 860)
        page.show()
        page.set_library(scan_observation_deck(self.root))
        self.pump(lambda: bool(page.objects))
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.shutdown)
        return page

    def test_choosing_an_object_shows_what_was_taken(self) -> None:
        page = self.page()
        self.assertEqual([item.name for item in page.objects], ["M31", "M101", "M42"])
        self.assertEqual(page._archive_stats.values(), ("25 min", "3", "4", "4"))
        self.assertEqual([row.label for row in page._top_objects.rows()], ["M31", "M101", "M42"])
        page._list.setCurrentIndex(page._model.index(0))
        self.assertEqual(page._object_card._name, "M31")
        self.assertEqual(page.map.selected, page.selected)
        self.assertEqual(page._object_card.stats.values(), ("15 min", "2", "2"))
        self.assertEqual([(row.label, row.detail, row.value) for row in page._filter_rows.rows()], [("L", "1 × 300 s", 300.0), ("Ha", "1 × 600 s", 600.0)])
        nights = page._night_table
        self.assertEqual([nights.item(r, 0).text() for r in range(nights.rowCount())], ["5 Oct 2025", "5 Sep 2025"])
        self.assertEqual(nights.item(0, 2).text(), "M31")
        page._object_card.folder.click()
        self.assertEqual(self.opened, [self.root / "M31"])
        page._all_button.click()
        self.assertIsNone(page.selected)

    def test_search_atlas_and_sky_areas(self) -> None:
        page = self.page()
        page._search.setText("androm")
        self.assertEqual([item.name for item in page._model.objects], ["M31"])
        page._search.setText("zzz")
        self.assertFalse(page._no_match.isHidden())
        asked = []
        page.show_in_atlas_requested.connect(asked.append)
        key = next(item.key for item in page.objects if item.name == "M42")
        page.select(key)
        self.assertEqual(page._search.text(), "")
        page.map.atlas_button.click()
        self.assertEqual([item.name for item in asked], ["M42"])
        self.assertEqual(sorted(area for _button, area in page._chips), ["Andromeda", "Orion", "Ursa Major", "everything"])

    def test_every_night_is_listed_and_a_missing_folder_is_not_opened(self) -> None:
        page = self.page()
        page._night_button.click()
        self.assertEqual(page._night_table.rowCount(), 4)
        self.assertTrue(page._night_table.item(0, 1).text().startswith("M31: Ha"))
        page._night_table.selectRow(3)
        self.assertFalse(page._night_folder_button.isHidden())
        self.pump(lambda: page._previews.isFinished())
        (self.root / "M42" / "a.fits").unlink()
        (self.root / "M42").rmdir()
        page._night_folder_button.click()
        self.assertEqual(self.opened, [])

    def test_the_bars_are_made_of_their_filters(self) -> None:
        page = self.page()
        self.assertEqual(page._top_objects.rows()[0].parts, (("L", 300.0), ("Ha", 600.0)))
        self.assertEqual(page._month_chart.parts((2025, 10)), (("Ha", 600.0),))
        page.apply_theme()
        chart = page._month_chart
        QApplication.processEvents()
        picture = chart.grab().toImage()
        # The plot uses logical coordinates, while QImage samples physical pixels.
        ratio = picture.devicePixelRatio()
        plot, slot = chart._plot(), chart._plot().width() / len(chart._months)
        for month, name in (((2025, 9), "L"), ((2025, 10), "Ha")):
            x = plot.left() + (chart._months.index(month) + 0.5) * slot
            pixel = picture.pixelColor(int(x * ratio), int((plot.bottom() - 4) * ratio))
            self.assertEqual(pixel.name(), filter_color(name).name())
        self.assertIn("L", page._top_objects._text(page._top_objects.rows()[0]) + breakdown("M31", page._top_objects.rows()[0].parts))

    def test_moved_images_are_found_and_lost_ones_are_named(self) -> None:
        page = self.page()
        page.images_moved.connect(lambda found: page.set_library(apply_moved_images(page._library, found)))
        self.pump(lambda: page._previews.isFinished() and page._moves is None)
        self.assertTrue(page._notice.isHidden())
        old = self.root / "M31"
        for name, stamp in (("a.fits", "20250905-200000"), ("b.fits", "20251005-200000")):
            (old / name).rename(old / f"Light_{stamp}.fits")
        library = scan_observation_deck(self.root)
        (self.root / "Archive").mkdir()
        old.rename(self.root / "Archive" / "Andromeda")
        (self.root / "M42" / "a.fits").unlink()
        page._model.thumbs.clear()
        page.set_library(library)
        self.pump(lambda: page._moved_count == 2 and page._worker is None and page._moves is None and page._previews.isFinished())
        self.pump(lambda: len(page._model.thumbs) == 2)
        m31, m42 = (next(item for item in page.objects if item.name == name) for name in ("M31", "M42"))
        self.assertEqual(m31.folder, self.root / "Archive" / "Andromeda")
        self.assertIn(m31.key, page._model.thumbs)
        self.assertEqual(page._model.no_picture[m42.key], "Files not found")
        self.assertIn("Found 2 images in a new folder. 1 image can no longer be found", page._notice.text())
        page.select(m42.key)
        self.assertFalse(page.grab().isNull())

    def test_choosing_a_filter_shows_it_everywhere(self) -> None:
        page = self.page()
        month = (2025, 10)
        everything = page._month_chart.total(month)
        row = [entry.label for entry in page._filter_rows.rows()].index("Ha")
        height = page._filter_rows._row_height()
        QTest.mouseClick(page._filter_rows, Qt.MouseButton.LeftButton, pos=QPoint(20, int((row + 0.5) * height)))
        self.assertEqual([entry.label for entry in page._top_objects.rows()], ["M31"])
        self.assertEqual((everything, page._month_chart.total(month)), (600.0, 600.0))
        self.assertEqual(page._month_chart.total((2025, 9)), 0.0)
        self.assertIn("Ha only: 10 min on 1 night", page._side_text.text())
        self.assertIn("Ha", page._month_chart.tooltip(month))
        page._night_button.click()
        self.assertEqual(page._night_table.rowCount(), 1)
        page.select(next(item.key for item in page.objects if item.name == "M42"))
        self.assertIsNone(page._filter)  # M42 has no Ha, so all of it is shown.
        page.select(None)
        page._choose_filter("L")
        page._all_filters_button.click()
        self.assertIsNone(page._filter)

    def test_top_objects_open_with_the_keyboard_and_stay_within_the_card(self) -> None:
        page = self.page()
        page._top_objects.resize(260, 52)
        self.assertEqual(page._top_objects._shown(), 2)
        QTest.keyClick(page._top_objects, Qt.Key.Key_Down)
        QTest.keyClick(page._top_objects, Qt.Key.Key_Return)
        self.assertEqual(page._object_card._name, page._top_objects.rows()[1].label)

    def test_the_whole_picture_is_shown_in_its_own_shape(self) -> None:
        card = _ObjectCard()
        self.addCleanup(card.deleteLater)
        stats = (("8.4 h", "Exposure"), ("2", "Nights"), ("104", "Images"))
        for size, shape in ((QSize(590, 470), QSize(720, 480)), (QSize(430, 330), QSize(720, 480)), (QSize(600, 260), QSize(720, 480)), (QSize(500, 420), QSize(480, 720)), (QSize(900, 420), QSize(720, 720)), (QSize(290, 400), QSize(720, 480))):
            for finding in ("", "Possible supernova"):
                with self.subTest(size=size, shape=shape, finding=finding):
                    card.resize(size)
                    card.show()
                    card.show_picture(QImage(shape, QImage.Format.Format_RGB32), "")
                    card.show_object("M44", "Beehive Cluster", stats, "8 Apr 2026 to 9 Apr 2026\nZWO ASI2600MM Pro\nFrame covers 5.4° × 3.6°", finding)
                    box = card.picture.geometry()
                    self.assertFalse(card.picture.isHidden())
                    self.assertAlmostEqual(box.width() / box.height(), shape.width() / shape.height(), delta=0.03)
                    self.assertTrue(card.rect().contains(box))
                    shown = [card.title, card.folder, card.picture, card.stats, *([card.finding] if finding else [])]
                    for first, second in combinations(shown, 2):
                        self.assertFalse(first.geometry().intersects(second.geometry()), (first, second))
                    self.assertFalse(card.about.geometry().intersects(box))

    def test_a_narrow_window_keeps_the_numbers(self) -> None:
        page = self.page()
        page.select(page.objects[0].key)
        page.layout().setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)  # Test fonts can be far wider than real ones.
        page.setMinimumSize(0, 0)
        for width, hidden in ((1700, False), (1000, True)):
            page.resize(width, 700)
            QApplication.processEvents()
            self.assertEqual(page._night_table.isColumnHidden(2), hidden)
            self.assertFalse(page.grab().isNull())
        card = page._object_card
        card.setMinimumSize(0, 0)
        card.resize(110, 240)
        self.assertTrue(card.picture.isHidden())
        self.assertFalse(card.stats.isHidden())

    def test_tags_and_an_emptied_library(self) -> None:
        page = self.page()
        key = page.objects[0].key
        page.set_new_images([page.objects[1].key])
        page.set_findings({key: "Possible supernova"})
        self.assertEqual(page._model.tags[key], "finding")
        page.select(key)
        self.assertFalse(page._object_card.finding.isHidden())
        page.set_library(None)
        self.assertEqual((page.objects, page._stack.currentIndex()), ((), 0))

    def test_an_old_library_is_read_once_and_handed_back(self) -> None:
        self.archive()
        library = scan_observation_deck(self.root)
        old = replace(library, images=tuple(replace(image, sky_indexed=False, ra_deg=None, dec_deg=None, rotation_deg=None, observed_at=None) for image in library.images))
        page = DeckOverview()
        found = []
        page.sky_index_ready.connect(found.append)
        page.show()
        page.set_library(old)
        self.pump(lambda: bool(found))
        self.assertEqual({image.path for image in found[0]}, {image.path for image in library.images})
        page.shutdown()
        page.deleteLater()



class DeckSummaryTest(DeckUiCase):
    def panel(self) -> AstroToolsPanel:
        panel = AstroToolsPanel()
        panel.resize(1400, 860)
        panel.show()
        self.addCleanup(panel.deleteLater)
        self.addCleanup(panel.observation_map_tool.science.shutdown)
        self.addCleanup(panel.observation_map_tool.overview.shutdown)
        return panel

    def test_home_gets_totals_a_picture_and_what_is_waiting(self) -> None:
        self.archive()
        self.assertIsNone(load_deck_summary())
        deck = self.panel().observation_map_tool
        deck._apply_library(scan_observation_deck(self.root))
        self.pump(lambda: deck_picture_path().is_file() and bool(load_deck_summary().picture_key))
        summary = load_deck_summary()
        self.assertEqual((summary.exposure_seconds, summary.objects, summary.waiting), (300 * 3 + 600, 3, 0))
        self.assertEqual(summary.picture_key, deck.overview.objects[0].key)

        write_light(self.root / "M31" / "c.fits", "2025-11-05T20:00:00", angle=30)
        deck._apply_library(scan_observation_deck(self.root))
        self.pump(lambda: load_deck_summary().waiting == 1)
        deck.overview.select(deck.overview.objects[0].key)
        self.assertEqual(load_deck_summary().waiting, 0)

    def test_the_menu_removes_a_folder_and_counts_excluded_images_again(self) -> None:
        self.archive()
        panel = self.panel()
        deck = panel.observation_map_tool
        self.assertEqual(list(panel._tabs), ["overview", "briefing"])
        self.assertFalse(panel._remove_menu.isEnabled())
        library = scan_observation_deck(self.root)
        deck._apply_library(library)
        self.assertFalse(panel._include_action.isVisible())
        self.assertEqual(deck.set_images_excluded([library.images[0].path], excluded=True), 1)
        self.assertEqual(panel._include_action.text(), "Count 1 Excluded Image Again")
        panel._include_action.trigger()
        self.assertEqual(deck.library.excluded_keys, frozenset())
        self.assertFalse(panel._include_action.isVisible())
        texts = []
        with patch.object(QMessageBox, "exec", lambda box: texts.append(box.text())):
            panel._counted_action.trigger()
        self.assertIn("4 raw images count toward your totals", texts[0])
        action = panel._remove_menu.actions()[0]
        self.assertEqual(action.text(), str(self.root))
        for answer, left in ((QMessageBox.StandardButton.No, 1), (QMessageBox.StandardButton.Yes, 0)):
            with patch("photometry_app.ui.astro_tools_panel.QMessageBox.question", return_value=answer):
                panel._remove_menu.actions()[0].trigger()
            self.assertEqual(len(deck.library.root_paths), left)
        self.assertTrue((self.root / "M31" / "a.fits").is_file())

    def test_leaving_the_deck_keeps_the_summary_and_removing_every_folder_clears_it(self) -> None:
        self.archive()
        deck = self.panel().observation_map_tool
        deck._apply_library(scan_observation_deck(self.root))
        self.pump(lambda: load_deck_summary() is not None)
        saved = load_deck_summary()
        deck.clear_loaded_work()
        self.assertEqual(load_deck_summary().objects, saved.objects)
        deck._apply_library(remove_observation_deck_root(scan_observation_deck(self.root), self.root))
        self.assertEqual(load_deck_summary(), DeckSummary())


if __name__ == "__main__":
    unittest.main()
