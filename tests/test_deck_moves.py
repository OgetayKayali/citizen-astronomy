"""Images moved to another folder are found again, and never confused with another object's."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from photometry_app.core import deck_previews, image_io
from photometry_app.core.deck_moves import apply_moved_images, find_moved_images
from photometry_app.core.deck_objects import build_deck_objects
from photometry_app.core.observation_deck import DeckImage, ImageKind, ObservationDeckLibrary, index_deck_images, iter_observation_deck_images, path_key


class DeckMovesTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.first, self.second = Path(temp.name) / "E", Path(temp.name) / "X"
        self.first.mkdir()
        self.second.mkdir()

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"image")
        return path

    def library(self, *paths: Path, excluded=()) -> ObservationDeckLibrary:
        images = tuple(self.image(path) for path in paths)
        return ObservationDeckLibrary((self.first, self.second), images, len(images), 0, frozenset(path_key(path) for path in excluded))

    def image(self, path: Path, **fields) -> DeckImage:
        root = self.first if self.first in path.parents else self.second
        values = dict(path=path, root_path=root, target_name=path.relative_to(root).parts[0], kind=ImageKind.LIGHT_SUBFRAME, filter_name="L", exposure_seconds=300.0, observation_date=None,
                      object_name=None, frame_type=None, instrument=None, telescope=None, binning=None, width=None, height=None, has_wcs=False)  # fmt: skip
        return DeckImage(**{**values, **fields})

    def night(self, folder: Path, count: int = 4, target: str = "M 80") -> list[Path]:
        return [folder / f"Light_{target}_300.0s_L_20250811-22{minute:02d}35_{minute:04d}.fit" for minute in range(count)]

    def test_a_moved_folder_is_followed_with_its_stacks_and_exclusions(self) -> None:
        old = [*self.night(self.first / "M 80"), self.first / "M 80" / "master" / "masterLight_L.xisf"]
        new = [self.write(self.second / "Panels" / path.relative_to(self.first)) for path in old]
        self.write(self.second / "M 27" / "master" / "masterLight_L.xisf")
        library = self.library(*old, excluded=[old[0]])
        found = find_moved_images(library)
        self.assertEqual(([found.moved[path_key(path)].path for path in old], found.still_missing), (new, 0))
        moved = apply_moved_images(library, found)
        self.assertEqual({image.root_path for image in moved.images}, {self.second})
        self.assertTrue(moved.is_excluded(new[0]))
        self.assertEqual(len(moved.counted()), len(old) - 1)
        self.assertFalse(find_moved_images(moved))

    def test_a_stack_with_a_common_name_is_not_taken_from_another_object(self) -> None:
        old = self.first / "M 80" / "master" / "masterLight_L.xisf"
        self.write(self.second / "M 27" / "master" / "masterLight_L.xisf")
        found = find_moved_images(self.library(old))
        self.assertEqual((len(found.moved), found.still_missing), (0, 1))

    def test_known_copies_the_trash_and_disconnected_drives_are_left_alone(self) -> None:
        old = self.night(self.first / "copy")
        kept = [self.write(path) for path in self.night(self.second / "M 80")]
        self.assertFalse(find_moved_images(self.library(*old, *kept)))
        for path in kept:
            path.unlink()
        for path in self.night(self.second / "$RECYCLE.BIN" / "S-1"):
            self.write(path)
        self.assertEqual(find_moved_images(self.library(*old)).still_missing, len(old))
        self.assertEqual(iter_observation_deck_images(self.second), [])
        self.assertEqual(len(iter_observation_deck_images(self.second / "$RECYCLE.BIN" / "S-1")), len(old))
        self.first.rmdir()
        self.assertEqual(find_moved_images(self.library(*old)).still_missing, 0)

    def test_files_without_name_or_position_stay_with_their_folder(self) -> None:
        named = [self.image(path, object_name="15 Ophiuchi", ra_deg=257.0, dec_deg=-24.0) for path in self.night(self.second / "15 Ophiuchi")]
        copies = [self.image(path.with_suffix(".jpg")) for path in self.night(self.first / "15 Ophiuchi")]
        images = (copies[0], *named, *copies[1:])
        objects = build_deck_objects(ObservationDeckLibrary((self.first, self.second), images, len(images), 0))
        self.assertEqual([len(item.all_images) for item in objects], [8])

    def test_a_folder_named_after_an_object_goes_to_that_object(self) -> None:
        folder = self.second / "M 80"
        paths = self.night(folder, 9)
        shown = [self.image(path, object_name="M 80" if index < 3 else "M 4", ra_deg=244.0, dec_deg=-23.0) for index, path in enumerate(paths[:8])]
        trash = self.image(self.second / "$RECYCLE.BIN" / "S-1" / "x.jpg")
        images = (*shown, self.image(paths[8]), trash)
        objects = build_deck_objects(ObservationDeckLibrary((self.second,), images, len(images), 0))
        self.assertEqual({item.name: len(item.all_images) for item in objects}, {"M80": 4, "M4": 5})

    def test_a_broken_file_is_read_once_and_a_missing_one_again_later(self) -> None:
        broken, missing = self.image(self.write(self.first / "a" / "a.fits")), self.image(self.first / "a" / "b.fits")
        self.assertEqual([(image.path, image.sky_indexed) for image in index_deck_images([broken, missing])], [(broken.path, True)])


class LargePictureTest(unittest.TestCase):
    def test_a_picture_over_the_usual_limit_is_previewed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            usual = Image.MAX_IMAGE_PIXELS
            self.addCleanup(setattr, Image, "MAX_IMAGE_PIXELS", usual)
            self.addCleanup(setattr, deck_previews, "_LARGE_PIXELS", deck_previews._LARGE_PIXELS)
            deck_previews._LARGE_PIXELS = 1000
            for name, kind, shape in (("gray16.tif", np.uint16, (300, 400)), ("color.png", np.uint8, (300, 400, 3))):
                path = Path(folder) / name
                Image.fromarray(np.random.default_rng(1).integers(0, 200, shape).astype(kind)).save(path)
                Image.MAX_IMAGE_PIXELS = 1000  # 120,000 pixels are far over twice this limit.
                with self.subTest(name=name):
                    with self.assertRaises(Image.DecompressionBombError):
                        Image.open(path)
                    self.assertEqual(deck_previews.load_preview(path, folder=Path(folder) / "cache").shape[2], 3)
                    self.assertEqual(image_io.read_image_data(path).shape[-1 if len(shape) == 2 else 1], 400)
                    self.assertEqual(Image.MAX_IMAGE_PIXELS, 1000)

    def test_the_next_image_is_used_when_the_best_one_is_gone(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            good, bad = Path(folder) / "good.png", Path(folder) / "bad.fits"
            Image.fromarray(np.arange(6400, dtype=np.uint8).reshape(80, 80)).save(good)
            bad.write_bytes(b"no")
            cache = Path(folder) / "cache"
            self.assertEqual(deck_previews.load_first_preview([Path(folder) / "gone.fits", bad, good], folder=cache)[0], good)
            with self.assertRaisesRegex(ValueError, "Cannot be read"):
                deck_previews.load_first_preview([bad], folder=cache)
            with self.assertRaisesRegex(FileNotFoundError, "Files not found"):
                deck_previews.load_first_preview([Path(folder) / "gone.fits"], folder=cache)


if __name__ == "__main__":
    unittest.main()
