from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from astropy.io import fits
import numpy as np

from photometry_app.core.observation_deck import (
    DeckImage,
    ImageKind,
    ObservationDeckLibrary,
    build_deck_stats,
    classify_image_kind,
    count_deck_images,
    counting_frames,
    header_keyword_rows,
    inspect_deck_image,
    is_observation_deck_image_path,
    light_kind,
    load_observation_deck_library,
    merge_observation_deck_libraries,
    path_is_inside,
    relative_path_parts,
    remove_observation_deck_root,
    save_observation_deck_library,
    scan_observation_deck,
    target_name_for_path,
)


def _write_fits(
    path: Path,
    *,
    exptime: float = 60.0,
    date_obs: str | None = "2024-06-01T01:00:00",
    imagetyp: str | None = "Light",
    masttype: str | None = None,
    filter_name: str | None = None,
    object_name: str | None = None,
    extra: dict[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((8, 8), dtype=np.float32)
    header = fits.Header()
    header["EXPTIME"] = exptime
    if date_obs is not None:
        header["DATE-OBS"] = date_obs
    header["CRVAL1"] = 270.0
    header["CRVAL2"] = -24.0
    header["CTYPE1"] = "RA---TAN"
    header["CTYPE2"] = "DEC--TAN"
    header["CRPIX1"] = 4.0
    header["CRPIX2"] = 4.0
    header["CD1_1"] = -0.001
    header["CD1_2"] = 0.0
    header["CD2_1"] = 0.0
    header["CD2_2"] = 0.001
    if imagetyp is not None:
        header["IMAGETYP"] = imagetyp
    if masttype is not None:
        header["MASTTYPE"] = masttype
    if filter_name is not None:
        header["FILTER"] = filter_name
    if object_name is not None:
        header["OBJECT"] = object_name
    if extra:
        for key, value in extra.items():
            header[key] = value
    fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)


class ObservationDeckClassifyTest(unittest.TestCase):
    def test_classifies_processing_stages_from_folders_and_headers(self) -> None:
        root = Path("C:/Astrophotography")
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "Lights" / "frame.fits", None, root=root),
            ImageKind.LIGHT_SUBFRAME,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "calibrated" / "frame.fits", None, root=root),
            ImageKind.CALIBRATED_LIGHT,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "registered" / "frame.fits", None, root=root),
            ImageKind.REGISTERED_LIGHT,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "normalized" / "frame.fits", None, root=root),
            ImageKind.NORMALIZED_LIGHT,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "Integration" / "M8_Ha.fits", None, root=root),
            ImageKind.INTEGRATION,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "darks" / "dark.fits", None, root=root),
            ImageKind.CALIBRATION_FRAME,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "masters" / "master_dark.fits", None, root=root),
            ImageKind.MASTER_CALIBRATION,
        )
        self.assertEqual(
            classify_image_kind(root / "Messier 8" / "processed" / "final.tif", None, root=root),
            ImageKind.OTHER,
        )

    def test_master_light_in_masters_folder_is_integration(self) -> None:
        root = Path("C:/Astrophotography")
        header = fits.Header()
        header["IMAGETYP"] = "Light"
        header["MASTTYPE"] = "LIGHT"
        self.assertEqual(
            classify_image_kind(root / "M31" / "masters" / "masterLight.fits", header, root=root),
            ImageKind.INTEGRATION,
        )


class ObservationDeckScanTest(unittest.TestCase):
    def test_scan_groups_targets_and_avoids_double_counting(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            m8 = root / "Messier 8"
            ngc = root / "NGC 555"
            _write_fits(m8 / "Lights" / "a.fits", exptime=120.0, date_obs="2024-06-01T01:00:00", filter_name="Ha")
            _write_fits(m8 / "Lights" / "b.fits", exptime=180.0, date_obs="2024-06-01T02:00:00", filter_name="Ha")
            _write_fits(m8 / "calibrated" / "a.fits", exptime=120.0, date_obs="2024-06-01T01:00:00", filter_name="Ha")
            _write_fits(m8 / "Integration" / "M8_Ha.fits", exptime=300.0, date_obs="2024-06-01T03:00:00", filter_name="Ha")
            _write_fits(m8 / "darks" / "dark.fits", imagetyp="Dark", exptime=60.0, filter_name=None)
            _write_fits(m8 / "masters" / "master_dark.fits", imagetyp="Dark", masttype="DARK", exptime=60.0)
            _write_fits(
                ngc / "LIGHT" / "c.fits",
                exptime=300.0,
                date_obs="2023-08-15T04:00:00",
                filter_name="L",
            )
            notes = root / "Messier 8" / "notes.txt"
            notes.parent.mkdir(parents=True, exist_ok=True)
            notes.write_text("not an image", encoding="utf-8")

            library = scan_observation_deck(root)
            self.assertGreaterEqual(library.scanned_files, 7)
            self.assertFalse(any(image.path.suffix == ".txt" for image in library.images))
            kinds = {(image.target_name, image.kind) for image in library.images}
            self.assertIn(("Messier 8", ImageKind.LIGHT_SUBFRAME), kinds)
            self.assertIn(("Messier 8", ImageKind.CALIBRATED_LIGHT), kinds)
            self.assertIn(("Messier 8", ImageKind.INTEGRATION), kinds)
            self.assertIn(("Messier 8", ImageKind.CALIBRATION_FRAME), kinds)
            self.assertIn(("Messier 8", ImageKind.MASTER_CALIBRATION), kinds)
            self.assertEqual(library.target_names(), ("Messier 8", "NGC 555"))

            counted = counting_frames(library.images)
            self.assertEqual(len(counted), 3)
            self.assertTrue(all(image.kind == ImageKind.LIGHT_SUBFRAME for image in counted))

            stats = build_deck_stats(library.images, scope_label="All targets")
            self.assertEqual(stats.target_count, 2)
            self.assertEqual(stats.subframe_count, 3)
            self.assertEqual(stats.integration_count, 1)
            self.assertAlmostEqual(stats.total_exposure_seconds, 600.0)
            self.assertEqual(stats.night_count, 2)
            self.assertEqual(stats.first_date, date(2023, 8, 15))
            self.assertEqual(stats.last_date, date(2024, 6, 1))
            ha = next(item for item in stats.filters if item.filter_name == "Ha")
            self.assertAlmostEqual(ha.exposure_seconds, 300.0)
            lum = next(item for item in stats.filters if item.filter_name == "L")
            self.assertAlmostEqual(lum.exposure_seconds, 300.0)

            m8_stats = build_deck_stats(library.images_for_path(m8), scope_label="Messier 8")
            self.assertEqual(m8_stats.target_count, 1)
            self.assertAlmostEqual(m8_stats.total_exposure_seconds, 300.0)
            self.assertEqual(m8_stats.subframe_count, 2)

    def test_target_name_uses_first_level_folder(self) -> None:
        root = Path("C:/Astrophotography")
        self.assertEqual(target_name_for_path(root / "Messier 8" / "Lights" / "a.fits", root), "Messier 8")
        self.assertEqual(target_name_for_path(root / "orphan.fits", root), "Astrophotography")

    def test_accepts_science_and_raster_image_suffixes(self) -> None:
        self.assertTrue(is_observation_deck_image_path(Path("frame.fits")))
        self.assertTrue(is_observation_deck_image_path(Path("frame.xisf")))
        self.assertTrue(is_observation_deck_image_path(Path("frame.tif")))
        self.assertFalse(is_observation_deck_image_path(Path("notes.txt")))
        self.assertFalse(is_observation_deck_image_path(Path("catalog.csv")))

    def test_header_keyword_rows_include_wcs_cards(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "wcs.fits"
            _write_fits(path, extra={"FILTER": "OIII", "INSTRUME": "ASI2600"})
            image = inspect_deck_image(path, root=Path(temp_dir))
            self.assertEqual(image.filter_name, "OIII")
            with fits.open(path) as hdul:
                rows = header_keyword_rows(hdul[0].header)
            keywords = [item[0] for item in rows]
            self.assertIn("CRVAL1", keywords)
            self.assertIn("CTYPE1", keywords)
            self.assertIn("FILTER", keywords)
            self.assertIn("INSTRUME", keywords)

    def test_multiple_master_folders_are_additive_and_persist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "Astrophotography"
            second = root / "OtherImaging"
            _write_fits(first / "Messier 8" / "Lights" / "a.fits", exptime=120.0, date_obs="2023-08-15T01:00:00", filter_name="Ha")
            _write_fits(second / "NGC 555" / "Lights" / "b.fits", exptime=180.0, date_obs="2024-06-01T01:00:00", filter_name="L")
            first_library = scan_observation_deck(first)
            second_library = scan_observation_deck(second)
            merged = merge_observation_deck_libraries(first_library, second_library)
            self.assertEqual(len(merged.root_paths), 2)
            self.assertEqual(merged.target_names(), ("Messier 8", "NGC 555"))
            stats = build_deck_stats(merged.images, scope_label="All targets")
            self.assertEqual(stats.target_count, 2)
            self.assertAlmostEqual(stats.total_exposure_seconds, 300.0)

            db_path = root / "observation_deck.json"
            save_observation_deck_library(merged, db_path)
            loaded = load_observation_deck_library(db_path)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(len(loaded.root_paths), 2)
            self.assertEqual(len(loaded.images), len(merged.images))
            removed = remove_observation_deck_root(loaded, first)
            self.assertEqual(len(removed.root_paths), 1)
            self.assertEqual(removed.target_names(), ("NGC 555",))

    def test_filename_date_token_counts_when_header_lacks_date_obs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _write_fits(
                root / "Target" / "Lights" / "frame_20240615.fits",
                date_obs=None,
                exptime=120.0,
                filter_name="Ha",
            )
            image = inspect_deck_image(root / "Target" / "Lights" / "frame_20240615.fits", root=root)
            self.assertEqual(image.observation_date, date(2024, 6, 15))
            stats = build_deck_stats((image,), scope_label="Target")
            self.assertEqual(stats.night_count, 1)
            self.assertEqual(stats.first_date, date(2024, 6, 15))

    def test_path_helpers_do_not_need_the_filesystem(self) -> None:
        root = Path("/offline-nas/Astrophotography")
        image = root / "Messier 8" / "Lights" / "a.fits"
        self.assertTrue(path_is_inside(image, root))
        self.assertEqual(relative_path_parts(image, root), ("Messier 8", "Lights", "a.fits"))
        self.assertEqual(target_name_for_path(image, root), "Messier 8")

    def test_loading_saved_library_does_not_resolve_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "Astrophotography"
            _write_fits(
                root / "Messier 8" / "Lights" / "a.fits",
                exptime=120.0,
                date_obs="2023-08-15T01:00:00",
                filter_name="Ha",
            )
            library = scan_observation_deck(root)
            db_path = Path(temp_dir) / "observation_deck.json"
            save_observation_deck_library(library, db_path)
            offline_root = Path("/offline-nas/Astrophotography")
            offline_file = offline_root / "Messier 8" / "Lights" / "a.fits"
            payload = json.loads(db_path.read_text(encoding="utf-8"))
            payload["roots"] = [str(offline_root)]
            for item in payload["images"]:
                item["path"] = str(offline_file)
                item["root_path"] = str(offline_root)
            db_path.write_text(json.dumps(payload), encoding="utf-8")

            def forbidden_resolve(self: Path) -> Path:
                raise AssertionError(f"resolve() must not run on saved library paths: {self}")

            def forbidden_is_dir(self: Path) -> bool:
                raise AssertionError(f"is_dir() must not run on saved library paths: {self}")

            with patch.object(Path, "resolve", forbidden_resolve), patch.object(Path, "is_dir", forbidden_is_dir):
                loaded = load_observation_deck_library(db_path)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                stats = build_deck_stats(loaded.images, scope_label="All targets")
                self.assertEqual(stats.target_count, 1)
                self.assertEqual(len(loaded.images_for_path(offline_root / "Messier 8")), 1)
                removed = remove_observation_deck_root(loaded, offline_root)
                self.assertEqual(removed.root_paths, ())


class CountedImagesTest(unittest.TestCase):
    """Only raw images count, and each exposure once."""

    NAME = "Light_M 44_300.0s_Bin1_L_20260408-231134_0001"

    def image(self, path: str, **values) -> DeckImage:
        file = Path("C:/Astro") / path
        fields = dict(
            path=file, root_path=Path("C:/Astro"), target_name=Path(path).parts[0], kind=light_kind(file), filter_name="L", exposure_seconds=300.0,
            observation_date=date(2026, 4, 9), object_name=None, frame_type="Light", instrument="Camera", telescope=None, binning=None,
            width=100, height=80, has_wcs=False,
        )  # fmt: skip
        return DeckImage(**{**fields, **values})

    def names(self, *images: DeckImage) -> list[str]:
        return [str(image.path.relative_to("C:/Astro").as_posix()) for image in counting_frames(images)]

    def test_the_original_counts_and_its_copies_do_not(self) -> None:
        when = datetime(2026, 4, 9, 3, 11, 34, 500000, tzinfo=UTC)
        copies = [
            self.image(f"M 44/selected/{self.NAME}_a.xisf", observed_at=when),
            self.image(f"M 44/selected/{self.NAME}_a_1.xisf", observed_at=when),
            self.image(f"Backup/M 44/{self.NAME}.fit", observed_at=when),
            self.image("M 44/renamed.fits", observed_at=when),
            self.image(f"M 44/{self.NAME} - Copy.fit"),
        ]
        original = self.image(f"M 44/{self.NAME}.fit", observed_at=when)
        later = self.image(f"M 44/{self.NAME.replace('231134_0001', '231640_0002')}.fit", observed_at=when + timedelta(minutes=5))
        self.assertEqual(self.names(*copies[:3], original, later, copies[4]), [f"M 44/{self.NAME}.fit", later.path.relative_to("C:/Astro").as_posix()])
        self.assertEqual(len(self.names(*copies)), 1)
        self.assertEqual(self.names(copies[0], copies[1]), [f"M 44/selected/{self.NAME}_a.xisf"])

    def test_different_exposures_are_never_taken_for_copies(self) -> None:
        when = datetime(2026, 4, 9, 3, 11, 34, tzinfo=UTC)
        first = self.image("M 44/1.fit", observed_at=when, ra_deg=130.0, dec_deg=19.7)
        others = {
            "another camera": self.image("M 44/2.fit", observed_at=when, instrument="Second camera"),
            "another filter": self.image("M 44/2.fit", observed_at=when, filter_name="Ha"),
            "a second telescope elsewhere": self.image("M 45/2.fit", observed_at=when, ra_deg=56.0, dec_deg=24.1),
            "nothing to compare": self.image("M 45/1.fit"),
        }
        for reason, other in others.items():
            with self.subTest(reason):
                self.assertEqual(len(self.names(first, other)), 2)
        video = [self.image(f"Moon/{index}.fit", observed_at=when, exposure_seconds=0.01) for index in range(5)]
        self.assertEqual(len(self.names(*video)), 5)

    def test_pictures_processed_images_and_stacks_do_not_count(self) -> None:
        kinds = {
            f"M 44/{self.NAME}_c.xisf": ImageKind.CALIBRATED_LIGHT,
            f"M 44/{self.NAME}_c_cc_d_r.xisf": ImageKind.REGISTERED_LIGHT,
            f"M 44/{self.NAME}_c_r_ca_starless.xisf": ImageKind.OTHER,
            "M 44/Ha_bxt.xisf": ImageKind.OTHER,
        }
        for path, kind in kinds.items():
            self.assertEqual(light_kind(Path(path)), kind, path)
            self.assertEqual(self.names(self.image(path)), [], path)
        for path in (f"M 44/{self.NAME}_thn.jpg", "M 44/frame.png", "M 44/frame.tif"):
            self.assertEqual(self.names(self.image(path)), [], path)
        self.assertEqual(light_kind(Path("H.xisf"), "Master Light"), ImageKind.INTEGRATION)
        self.assertEqual(light_kind(Path("M8-Blue.fits"), "LIGHT", 19500.0), ImageKind.INTEGRATION)
        # A filter, a user's own note, or a camera RAW file is still a raw image.
        for path in ("M 44/m44_001_r.fit", "M 44/m44_001_c.fit", f"M 44/{self.NAME}_hazy.fit", f"M 44/{self.NAME}_a.xisf", "M 44/IMG_1.CR2"):
            self.assertEqual(self.names(self.image(path)), [path])

    def test_every_image_is_accounted_for(self) -> None:
        images = [
            self.image(f"M 44/{self.NAME}.fit"),
            self.image(f"M 44/{self.NAME}_a.xisf"),
            self.image(f"M 44/{self.NAME}_thn.jpg"),
            self.image(f"M 44/{self.NAME}_c.xisf"),
            self.image("M 44/flat.fit", kind=ImageKind.CALIBRATION_FRAME),
            self.image("M 44/unknown.fit", exposure_seconds=None),
        ]
        count = count_deck_images(images)
        self.assertEqual(
            [len(group) for group in (count.counted, count.copies, count.pictures, count.processed, count.calibration, count.incomplete)], [1] * 6
        )

    def test_a_deck_saved_by_an_older_cast_is_corrected_when_it_loads(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "deck.json"
            light = ImageKind.LIGHT_SUBFRAME
            images = (
                self.image(f"M 44/{self.NAME}.fit"),
                self.image("M 44/H.xisf", kind=light, frame_type="Master Light"),
                self.image("$RECYCLE.BIN/S-1/$R1.fit", kind=light),
            )
            save_observation_deck_library(ObservationDeckLibrary((Path("C:/Astro"),), images, 3, 0), saved)
            loaded = load_observation_deck_library(saved)
            assert loaded is not None
            self.assertEqual([image.kind for image in loaded.images], [light, ImageKind.INTEGRATION])
            self.assertEqual(len(counting_frames(loaded.counted())), 1)

    def test_a_stack_is_recognized_by_its_header(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _write_fits(Path(folder) / "M 44" / "sum.fits", exptime=300.0, extra={"STACKCNT": 40})
            _write_fits(Path(folder) / "M 44" / "one.fits", exptime=300.0, extra={"STACKCNT": 1})
            library = scan_observation_deck(Path(folder))
            self.assertEqual([image.path.name for image in counting_frames(library.images)], ["one.fits"])


class ObservationDeckExclusionTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name) / "Astro"
        _write_fits(self.root / "M13" / "Lights" / "a.fits", exptime=300.0, date_obs="2024-06-01T01:00:00", filter_name="L")
        _write_fits(self.root / "M13" / "Lights" / "b.fits", exptime=300.0, date_obs="2024-06-01T01:05:00", filter_name="L")
        _write_fits(self.root / "M13" / "Lights" / "copy of a.fits", exptime=300.0, date_obs="2024-06-01T01:00:00", filter_name="L")
        self.library = scan_observation_deck(self.root)
        self.copy = self.root.resolve() / "M13" / "Lights" / "copy of a.fits"

    def tearDown(self) -> None:
        self._temp.cleanup()

    def test_excluded_images_leave_the_statistics_but_stay_in_the_library(self) -> None:
        from photometry_app.core.observation_deck import set_observation_deck_exclusions

        before = build_deck_stats(self.library.counted(), scope_label="All targets")
        library, changed = set_observation_deck_exclusions(self.library, [str(self.copy).upper(), "D:/not/in/deck.fits"], excluded=True)
        after = build_deck_stats(library.counted(), scope_label="All targets")

        self.assertEqual(changed, 1)
        self.assertEqual((before.subframe_count, after.subframe_count), (2, 2))  # The copy never counted.
        fewer, _changed = set_observation_deck_exclusions(self.library, [self.library.images[0].path, self.copy], excluded=True)
        self.assertEqual(build_deck_stats(fewer.counted(), scope_label="All targets").subframe_count, 1)
        self.assertEqual(after.total_exposure_seconds, 600.0)
        self.assertEqual(len(library.images), 3)
        self.assertTrue(library.is_excluded(self.copy))
        self.assertEqual(set_observation_deck_exclusions(library, [self.copy], excluded=True)[1], 0)
        restored, changed = set_observation_deck_exclusions(library, [self.copy], excluded=False)
        self.assertEqual((changed, restored.excluded_keys), (1, frozenset()))

    def test_exclusions_survive_saving_rescanning_and_merging(self) -> None:
        from photometry_app.core.observation_deck import (
            carry_observation_deck_exclusions,
            set_observation_deck_exclusions,
        )

        library, _changed = set_observation_deck_exclusions(self.library, [self.copy], excluded=True)
        db_path = Path(self._temp.name) / "observation_deck.json"
        save_observation_deck_library(library, db_path)
        loaded = load_observation_deck_library(db_path)
        assert loaded is not None
        self.assertTrue(loaded.is_excluded(self.copy))

        rescanned = carry_observation_deck_exclusions(loaded, scan_observation_deck(self.root))
        self.assertTrue(rescanned.is_excluded(self.copy))

        other = Path(self._temp.name) / "More"
        _write_fits(other / "M92" / "Lights" / "c.fits", exptime=120.0, date_obs="2024-07-01T01:00:00")
        merged = merge_observation_deck_libraries(rescanned, scan_observation_deck(other))
        self.assertTrue(merged.is_excluded(self.copy))
        self.assertEqual(len(merged.counted()), 3)

        removed = remove_observation_deck_root(merged, self.root.resolve())
        self.assertEqual(removed.excluded_keys, frozenset())

    def test_workspace_excludes_selected_images_and_saves_the_choice(self) -> None:
        from PySide6.QtWidgets import QApplication

        from photometry_app.ui.astro_tools_panel import ObservationDeckWorkspace

        QApplication.instance() or QApplication([])
        with patch("photometry_app.ui.astro_tools_panel.save_observation_deck_library") as save:
            workspace = ObservationDeckWorkspace()
            workspace._apply_library(self.library, persist=False)
            changed = workspace.set_images_excluded([self.copy], excluded=True)

            self.assertEqual(changed, 1)
            self.assertEqual(len(workspace.library.counted()), 2)
            save.assert_called_once()
            self.assertTrue(save.call_args.args[0].is_excluded(self.copy))
            self.assertFalse(workspace.is_busy())
            workspace.deleteLater()


class ObservationDeckWorkspaceLoadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def test_workspace_init_does_not_load_or_scan(self) -> None:
        from photometry_app.ui.astro_tools_panel import ObservationDeckWorkspace

        with (
            patch("photometry_app.ui.astro_tools_panel.load_observation_deck_library") as load_cached,
            patch("photometry_app.ui.astro_tools_panel.scan_observation_deck") as scan,
        ):
            workspace = ObservationDeckWorkspace()
            load_cached.assert_not_called()
            scan.assert_not_called()
            workspace.load_cached_library()
            from PySide6.QtWidgets import QApplication

            QApplication.processEvents()
            worker = workspace._load_worker
            if worker is not None:
                worker.wait(3000)
                QApplication.processEvents()
            load_cached.assert_called_once()
            scan.assert_not_called()
            workspace.deleteLater()


if __name__ == "__main__":
    unittest.main()
