from contextlib import closing
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PySide6.QtCore import QPoint, Qt
from PySide6.QtNetwork import QNetworkAccessManager
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from photometry_app.ui.location_map_data import AreaDownload, MapArchive, area_tiles, world_point
from photometry_app.ui.location_map_renderer import decode_art
from photometry_app.ui.sky_view_location import _SkyViewLocationDialog


class SkyAtlasOfflineLocationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_map_click_zoom_and_manual_entry_work_without_network(self) -> None:
        with patch.object(QNetworkAccessManager, "get", side_effect=AssertionError("unexpected map request")):
            dialog = _SkyViewLocationDialog(None)
            try:
                dialog.show()
                self.app.processEvents()
                world = dialog._location_map_widget
                self.assertTrue(world.archive.has_streets(31.9583, -111.5986))
                where = QPoint(world.width() // 3, world.height() // 3)
                expected_lat, expected_lon = world._location(where)
                QTest.mouseClick(world, Qt.MouseButton.LeftButton, pos=where)
                self.assertAlmostEqual(dialog.selection().latitude_deg, expected_lat, places=4)
                self.assertAlmostEqual(dialog.selection().longitude_deg, expected_lon, places=4)
                world.zoom_in()
                dialog._longitude_spin.setValue(179.999)
                world.reset_view()
                lat, lon = world._location(world._point(10, -179.999))
                self.assertAlmostEqual(lat, 10)
                self.assertAlmostEqual(lon, -179.999)
                dialog._latitude_spin.setValue(-90)
                self.assertEqual(world.selected_location(), (-90, 179.999))
            finally:
                dialog.close()

    def test_bundled_street_detail_uses_real_road_and_landmark_names(self) -> None:
        with tempfile.TemporaryDirectory() as folder, closing(MapArchive(Path(folder) / "absent.mbtiles")) as archive:
            x, y = world_point(31.9583, -111.5986)
            art = decode_art(archive.tile(14, int(x * 16384), int(y * 16384)), 14)
            labels = {(kind, text) for _, kind, text, _, _ in art.labels}
            self.assertIn(("road", "Arizona 386"), labels)
            self.assertIn(("landmark", "Kitt Peak"), labels)
            self.assertIn("building", art.paths)
            self.assertFalse(archive.has_streets(51.48, 0))

    def test_offline_download_commits_only_complete_areas_and_reopens(self) -> None:
        lat, lon = 51.48, -0.001
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "areas.mbtiles"
            with closing(MapArchive(path)) as archive:
                source = archive.tile(0, 0, 0)
            template = "https://tiles.openfreemap.org/example/{z}/{x}/{y}.pbf"
            def response(blob=None):
                reply = MagicMock()
                reply.__enter__.return_value = reply
                reply.json.return_value = {"tiles": [template]}
                reply.raw = io.BytesIO(blob or b"")
                return reply

            client = MagicMock()
            client.get.side_effect = [response(), response(source), OSError("offline")]
            job = AreaDownload(lat, lon, path, "Greenwich")
            with self.assertRaises(OSError):
                job._fetch(client)
            self.assertFalse(path.exists())

            tiles = area_tiles(lat, lon)
            client.get.side_effect = [response()] + [response(source) for _ in tiles]
            job._fetch(client)
            with closing(MapArchive(path)) as reopened:
                self.assertTrue(reopened.has_streets(lat, lon))
                self.assertIn(("Greenwich", lat, lon), reopened.areas())
                self.assertEqual(reopened.tile(*tiles[-1]), source)

    def test_area_tiles_wrap_at_the_dateline_and_stop_at_polar_boundary(self) -> None:
        for lat, lon in ((10, 180), (-85, -180)):
            tiles = area_tiles(lat, lon)
            self.assertEqual(len(tiles), len(set(tiles)))
            self.assertTrue(all(0 <= x < 2**z and 0 <= y < 2**z for z, x, y in tiles))
        with self.assertRaises(ValueError):
            area_tiles(89, 0)
