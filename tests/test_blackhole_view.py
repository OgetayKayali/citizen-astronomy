from __future__ import annotations

import math
import re
import sys
import time
import unittest
from pathlib import Path

import numpy as np

from photometry_app.core.blackhole_stars import MARGIN, build_star_textures, cube_cells, equatorial_vectors
from photometry_app.core.milky_way_assets import milky_way_u_from_ra_deg, milky_way_v_from_dec_deg
from photometry_app.ui.blackhole_view import (
    BlackHoleEngine,
    _Input,
    camera_horizon,
    camera_minimum,
    cast_sky_uv,
    kerr_isco,
    library_path,
    load_library,
    resolve_cast_milky_way_path,
)

ROOT = Path(__file__).resolve().parents[1]
SHADERS = ROOT / "native" / "blackhole" / "vendor" / "apps" / "blackhole" / "shaders.hpp"


def lab_panorama_galactic(direction: tuple[float, float, float], sky_rotation_deg: float) -> tuple[float, float]:
    """Galactic (l, b) the PhysicsEngine lab showed for a ray, from its panorama mapping."""

    x, y, z = direction
    angle = math.radians(sky_rotation_deg)
    c, s = math.cos(angle), math.sin(angle)
    x, z = c * x + s * z, -s * x + c * z
    y, z = 0.906307 * y + 0.422618 * z, -0.422618 * y + 0.906307 * z
    u = math.atan2(z, x) / math.tau + 0.5
    v = 0.5 - math.asin(max(-1.0, min(1.0, y))) / math.pi
    return (0.5 - u) * 360.0, (0.5 - v) * 180.0


class BlackHoleSkyMappingTest(unittest.TestCase):
    def test_sky_lands_where_the_lab_panorama_put_it(self) -> None:
        from astropy import units as u
        from astropy.coordinates import SkyCoord

        directions = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.3, -0.5, 0.81), (-0.7, 0.2, -0.68), (0.05, 0.9, -0.43)]
        for raw in directions:
            norm = math.sqrt(sum(c * c for c in raw))
            direction = tuple(c / norm for c in raw)
            for rotation in (-65.0, 0.0, 120.0):
                longitude, latitude = lab_panorama_galactic(direction, rotation)
                icrs = SkyCoord(l=longitude * u.deg, b=latitude * u.deg, frame="galactic").icrs
                expected_u = milky_way_u_from_ra_deg(icrs.ra.deg)
                expected_v = milky_way_v_from_dec_deg(icrs.dec.deg)
                got_u, got_v = cast_sky_uv(direction, rotation)
                self.assertAlmostEqual(min(abs(got_u - expected_u), 1 - abs(got_u - expected_u)), 0.0, places=4)
                self.assertAlmostEqual(got_v, expected_v, places=4)

    def test_panorama_center_is_the_galactic_center(self) -> None:
        # This ray reaches the lab panorama's center pixel at the default -65 degree rotation.
        angle = math.radians(-65.0)
        direction = (math.cos(angle), 0.0, math.sin(angle))
        self.assertEqual(tuple(round(c, 6) for c in lab_panorama_galactic(direction, -65.0)), (0.0, 0.0))
        got_u, got_v = cast_sky_uv(direction, -65.0)
        self.assertAlmostEqual(got_u, milky_way_u_from_ra_deg(266.405), places=3)
        self.assertAlmostEqual(got_v, milky_way_v_from_dec_deg(-28.936), places=3)

    def test_shader_uses_the_same_rotation_as_python(self) -> None:
        source = SHADERS.read_text(encoding="utf-8")
        for value in (
            "-.0548755604", ".4941094279", "-.8676661490",
            "-.8734370902", "-.4448296300", "-.1980763734",
            "-.4838350155", ".7469822445", ".4559837762",
        ):
            self.assertIn(value, source)
        self.assertIn("skyWidth*fov", source)
        self.assertNotRegex(source, re.compile(r"log2\(6000\.0"))

    def test_kerr_orbit_and_horizon(self) -> None:
        self.assertAlmostEqual(kerr_isco(0.0), 6.0)
        self.assertAlmostEqual(kerr_isco(0.6), 3.8290694188, places=6)
        self.assertAlmostEqual(camera_horizon(0.0), 2.0)
        self.assertAlmostEqual(camera_horizon(0.6), 1.8)
        self.assertAlmostEqual(camera_minimum(0.6), 1.82)
        self.assertLess(kerr_isco(0.9), kerr_isco(0.0))

    def test_cast_milky_way_file_is_the_one_sky_atlas_can_load(self) -> None:
        path = resolve_cast_milky_way_path()
        self.assertIsNotNone(path)
        assert path is not None
        self.assertTrue(path.is_file())
        self.assertIn("milkyway", path.name.casefold())


def shader_cube_cell(d: tuple[float, float, float], grid: int) -> tuple[int, int, int]:
    """Texel (x, y) and face the shader's cubeFace/catalogStars look up for a direction."""

    x, y, z = d
    ax, ay, az = abs(x), abs(y), abs(z)
    if ax >= ay and ax >= az:
        p, face = (y / ax, z / ax), 1 if x > 0 else 2
    elif ay >= az:
        p, face = (x / ay, z / ay), 3 if y > 0 else 4
    else:
        p, face = (x / az, y / az), 5 if z > 0 else 6
    q = [min(max(int(math.floor((math.atan(c) * 4 / math.pi * 0.5 + 0.5) * grid)), 0), grid - 1) for c in p]
    return (face - 1) * grid + q[0], q[1], face


class BlackHoleCatalogStarsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(7)

    def test_shader_margin_matches_python(self) -> None:
        source = SHADERS.read_text(encoding="utf-8")
        self.assertIn(f"const float starMargin={str(MARGIN).lstrip('0')};", source)

    def test_cube_cells_match_the_shader_lookup(self) -> None:
        grid = 24
        vectors = self.rng.normal(size=(2000, 3))
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        for vector, cell in zip(vectors, cube_cells(vectors, grid)):
            column, row, face = shader_cube_cell(tuple(vector), grid)
            face_index, rest = divmod(int(cell), grid * grid)
            j, i = divmod(rest, grid)
            self.assertEqual((face_index + 1, face_index * grid + i, j), (face, column, row))

    def test_prepared_stars_are_reused_until_the_catalog_changes(self) -> None:
        import json
        import tempfile
        from unittest import mock

        from photometry_app.core import blackhole_stars as bs
        from photometry_app.core.sky_atlas_catalog_storage import sky_atlas_catalog_root

        def catalog(count: int) -> str:
            stars = [{"ra_deg": 3.0 * k, "dec_deg": 0.5 * k, "magnitude": 5.0, "color": "#ffeedd"} for k in range(count)]
            return json.dumps({"objects": stars})

        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(bs.load_star_catalog_textures(9.5, Path(folder)))
            root = sky_atlas_catalog_root(Path(folder))
            root.mkdir(parents=True, exist_ok=True)
            source = root / "hipparcos_vmag_le_9p5.json"
            source.write_text(catalog(5), encoding="utf-8")
            first = bs.load_star_catalog_textures(9.5, Path(folder))
            with mock.patch.object(bs, "_read_catalog", side_effect=AssertionError("read again")):
                again = bs.load_star_catalog_textures(9.5, Path(folder))
            for name, value in vars(first).items():
                np.testing.assert_array_equal(value, getattr(again, name))
            source.write_text(catalog(8), encoding="utf-8")
            self.assertEqual(bs.load_star_catalog_textures(9.5, Path(folder)).star_count, 8)
            (root / bs.PREPARED_NAME).write_bytes(b"damaged")
            self.assertEqual(bs.load_star_catalog_textures(9.5, Path(folder)).star_count, 8)
            self.assertEqual([p.name for p in root.glob("*.part")], [])

    def test_every_nearby_direction_lists_the_star_brightest_first(self) -> None:
        count = 400
        ra = self.rng.uniform(0.0, 360.0, count)
        dec = np.degrees(np.arcsin(self.rng.uniform(-1.0, 1.0, count)))
        magnitude = self.rng.uniform(-1.0, 9.5, count)
        rgb = self.rng.integers(0, 256, (count, 3))
        grid = 96
        table, stars, _ = build_star_textures(ra, dec, magnitude, rgb, grid=grid)
        vectors = equatorial_vectors(ra, dec)
        for index, vector in enumerate(vectors):
            for _ in range(40):
                offset = self.rng.normal(size=3)
                offset -= offset.dot(vector) * vector
                offset *= self.rng.uniform(0.0, MARGIN) / np.linalg.norm(offset)
                column, row, _ = shader_cube_cell(tuple(vector + offset), grid)
                first, entries = (int(v) for v in table[row, column])
                listed = stars[first:first + entries]
                self.assertTrue(np.all(np.diff(listed[:, 3]) >= 0))
                self.assertTrue(
                    np.any(np.all(np.isclose(listed[:, :3], vector, atol=1e-6), axis=1)),
                    f"star {index} missing from a cell within the margin",
                )


@unittest.skipUnless(sys.platform == "win32", "The native black hole engine is built for Windows.")
class BlackHoleNativeEngineTest(unittest.TestCase):
    def test_library_is_built_and_matches_python_formulas(self) -> None:
        self.assertTrue(library_path().is_file(), "Run scripts/build_blackhole_native.ps1")
        lib = load_library()
        self.assertIsNotNone(lib)
        assert lib is not None
        for spin in (0.0, 0.3, 0.6, 0.9):
            self.assertAlmostEqual(lib.bh_kerr_isco(spin), kerr_isco(spin), places=9)
            self.assertAlmostEqual(lib.bh_kerr_horizon(spin), camera_horizon(spin), places=6)
        # 1e8 solar masses: GM/c^3 is about 492.5 s.
        self.assertAlmostEqual(lib.bh_gravitational_seconds(1e8), 492.5, delta=0.5)


@unittest.skipUnless(sys.platform == "win32", "The native black hole engine is built for Windows.")
class BlackHoleLookTest(unittest.TestCase):
    """Renders small frames offscreen; skipped where OpenGL 3.3 is unavailable."""

    WIDTH, HEIGHT = 480, 270

    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        cls.context = QOpenGLContext()
        cls.context.setFormat(fmt)
        if not cls.context.create():
            raise unittest.SkipTest("No OpenGL context.")
        cls.surface = QOffscreenSurface()
        cls.surface.setFormat(cls.context.format())
        cls.surface.create()
        lib = load_library()
        if lib is None or not cls.context.makeCurrent(cls.surface):
            raise unittest.SkipTest("No OpenGL context or engine.")
        try:
            cls.engine = BlackHoleEngine(lib)
        except RuntimeError as exc:
            cls.context.doneCurrent()
            raise unittest.SkipTest(str(exc)) from exc

    @classmethod
    def tearDownClass(cls) -> None:
        cls.context.makeCurrent(cls.surface)
        cls.engine.destroy()
        cls.context.doneCurrent()

    def render(self, **settings: float) -> np.ndarray:
        """Linear-ish luminance of a level, centered view on a black sky, top row first."""

        import tempfile

        from PySide6.QtGui import QImage

        engine = self.engine
        engine.reset_scene()
        view = dict(play=0, cameraSmoothing=0, scale=1, background=2, particles=0, flowGrid=32,
                    distance=60, inclination=80, fov=45, pan=0, roll=0, outer=20)
        for name, value in {**view, **settings}.items():
            engine.set(name, value)
        deadline = time.monotonic() + 60
        while True:
            self.assertTrue(engine.frame(_Input(), 0.1, self.WIDTH, self.HEIGHT, 0), engine.last_error())
            if engine.state().flowReady:
                break
            self.assertLess(time.monotonic(), deadline, engine.flow_status())
            time.sleep(0.01)
        self.assertTrue(engine.frame(_Input(), 0.1, self.WIDTH, self.HEIGHT, 0), engine.last_error())
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "frame.png")
            self.assertTrue(engine.save_png(path, self.WIDTH, self.HEIGHT), engine.last_error())
            image = QImage(path).convertToFormat(QImage.Format.Format_RGBA8888)
        pixels = np.frombuffer(bytes(image.constBits()), np.uint8).reshape(self.HEIGHT, self.WIDTH, 4)
        return pixels[:, :, :3].astype(float).mean(axis=2)

    def shown(self, frames: int = 1, **settings: float) -> np.ndarray:
        """What the window would show after some frames, without resetting the scene."""

        from PySide6.QtGui import QImage
        from PySide6.QtOpenGL import QOpenGLFramebufferObject

        for name, value in settings.items():
            self.engine.set(name, value)
        target = QOpenGLFramebufferObject(self.WIDTH, self.HEIGHT)
        for _ in range(frames):
            self.assertTrue(
                self.engine.frame(_Input(), 0.0, self.WIDTH, self.HEIGHT, target.handle()), self.engine.last_error()
            )
        image = target.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
        pixels = np.frombuffer(bytes(image.constBits()), np.uint8).reshape(self.HEIGHT, self.WIDTH, 4)
        return pixels[:, :, :3].astype(float).mean(axis=2)

    def test_fast_renderer_matches_the_original_at_rest_and_in_motion(self) -> None:
        views = (dict(), dict(inclination=30, particles=1), dict(metric=0), dict(physical=1), dict(yaw=130, distance=20))
        # The fine gas streaks are sampled differently, so they may differ a little more.
        for view, limit in [(dict(gasDetail=0, **view), 0.5) for view in views] + [(view, 1.0) for view in views]:
            with self.subTest(view=view):
                self.render(**view)
                original = self.shown(fastPaths=0)
                self.assertEqual(self.engine.get("fastActive"), 0)
                moving = self.shown(fastPaths=1)
                self.assertEqual(self.engine.get("fastActive"), 1)
                resting = self.shown(2)
                for frame in (moving, resting):
                    difference = np.abs(frame - original)
                    self.assertGreater(original.max(), 100)
                    self.assertLess(difference.mean(), limit)
                    self.assertLess((difference > 30).mean(), 0.002)

    @staticmethod
    def fineness(frame: np.ndarray) -> float:
        """Average difference between neighboring pixels: how much fine structure there is."""

        return float(np.abs(np.diff(frame, axis=1)).mean())

    def test_fine_gas_detail_adds_structure_at_the_same_brightness(self) -> None:
        for fast in (1, 0):
            with self.subTest(fast=fast):
                self.render(inclination=35, distance=30, bloom=0, streak=0)
                smooth = self.shown(2, fastPaths=fast, gasDetail=0)
                detailed = self.shown(2, gasDetail=1)
                self.assertEqual(self.engine.get("fastActive"), fast)
                self.assertGreater(self.fineness(detailed), 1.15 * self.fineness(smooth))
                self.assertLess(abs(detailed.mean() / smooth.mean() - 1), 0.06)
        for unaffected in (dict(physical=1), dict(physical=0, flowView=2)):
            plain = self.shown(2, gasDetail=0, **unaffected)
            np.testing.assert_array_equal(plain, self.shown(2, gasDetail=1))

    def test_sky_detail_sharpens_the_milky_way_without_brightening_it(self) -> None:
        from PySide6.QtGui import QImage

        from photometry_app.ui.blackhole_view import SKY_DETAIL_PATH

        path = resolve_cast_milky_way_path()
        self.engine.set_sky(QImage(str(path)))
        detail = QImage(str(SKY_DETAIL_PATH))
        self.assertEqual((detail.width(), detail.height()), (8192, 4096))
        if not self.engine.set_sky_detail(detail):
            self.skipTest("The graphics card has no room for the sky detail.")
        for fast in (1, 0):
            with self.subTest(fast=fast):
                # The opening view without gas: the bright band crosses the top of it.
                self.render(background=0, stars=0, distance=30, inclination=84, fov=55, pan=-5, roll=-14,
                            opacity=1e-6, bloom=0, streak=0)
                smooth = self.shown(2, fastPaths=fast, skyDetail=0)
                detailed = self.shown(2, skyDetail=1)
                self.assertGreater(self.fineness(detailed), 1.1 * self.fineness(smooth))
                self.assertGreater(smooth.mean(), 5)
                self.assertLess(abs(detailed.mean() / smooth.mean() - 1), 0.05)

    def test_sky_detail_is_packaged(self) -> None:
        name = "black_hole_sky_detail.jpg"
        self.assertIn(name, (ROOT / "packaging" / "public_app_data.txt").read_text().splitlines())
        self.assertIn(f"data/{name}", (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_fast_renderer_keeps_to_its_memory_limit(self) -> None:
        self.render(inclination=30, pathRefine=0)
        self.shown(pathMemory=1000)
        roomy, used = self.shown(), self.engine.get("fastMemory")
        batched = self.shown(2, pathMemory=16)  # The second is a resting frame, as roomy is.
        self.assertLess(self.engine.get("fastMemory"), min(used, 20))
        np.testing.assert_array_equal(roomy, batched)

    def test_fast_renderer_hands_over_to_the_original(self) -> None:
        self.render()
        original = self.shown(fastPaths=0)
        np.testing.assert_array_equal(self.shown(fastPaths=1, pathFail=1), original)
        self.shown(pathFail=0)
        self.assertEqual(self.engine.get("fastActive"), 0)  # Not retried at this size
        self.shown(fastPaths=0)
        self.shown(fastPaths=1)
        self.assertEqual(self.engine.get("fastActive"), 1)  # until switched back on.
        for unsupported in (dict(samples=4), dict(thickness=0.04), dict(flowView=1)):
            before = {name: self.engine.get(name) for name in unsupported}
            self.shown(**unsupported)
            self.assertEqual(self.engine.get("fastActive"), 0, unsupported)
            self.shown(**before)
            self.assertEqual(self.engine.get("fastActive"), 1)

    CAMERA = ("distance", "inclination", "yaw", "fov", "pan", "tilt", "roll")

    def play(self, seconds: float, step: float = 0.05, **inputs: float) -> list[tuple[float, ...]]:
        """Run the view at a fixed frame time; the camera after each frame."""

        given = _Input()
        for name, value in inputs.items():
            setattr(given, name, value)
        path = []
        for _ in range(round(seconds / step)):
            self.assertTrue(self.engine.frame(given, step, self.WIDTH, self.HEIGHT, 0), self.engine.last_error())
            path.append(tuple(self.engine.get(name) for name in self.CAMERA))
        return path

    def wait_for_gas(self) -> None:
        self.shown()  # Until a frame is drawn, the gas of the scene before counts.
        deadline = time.monotonic() + 60
        while not self.engine.state().flowReady and time.monotonic() < deadline:
            self.shown()
        self.assertTrue(self.engine.state().flowReady)

    def enter(self) -> tuple[float, ...]:
        """Start the entrance into the opening shot with the gas ready; returns that shot."""

        self.render()
        self.engine.reset_scene()
        self.wait_for_gas()
        target = tuple(self.engine.get(name) for name in self.CAMERA)
        self.engine.set("entrance", 1)
        return target

    def test_entrance_lights_the_disk_and_lands_on_the_opening_shot(self) -> None:
        target = self.enter()
        self.assertGreater(self.engine.get("distance"), 3 * target[0])
        self.assertEqual(self.shown().max(), 0)  # Starts in the dark.
        self.play(3)
        before = self.shown()
        path = self.play(14)
        self.assertGreater(self.shown().mean(), 1.5 * before.mean())  # The disk has lit.
        self.assertEqual((self.engine.get("entrance"), self.engine.get("entranceLight")), (1, 0))
        for index, name in enumerate(self.CAMERA):
            if name != "yaw":
                self.assertAlmostEqual(path[-1][index], target[index], places=4, msg=name)
        distances = [pose[0] for pose in path]
        self.assertEqual(distances, sorted(distances, reverse=True))
        # Landed, it drifts slowly around the hole, but not while paused.
        self.assertAlmostEqual(self.play(2)[-1][2] - path[-1][2], 1.2, places=2)
        self.engine.set("play", 0)
        paused = self.play(1)
        self.assertEqual(paused[0], paused[-1])

    def test_scene_after_the_entrance_is_the_one_without_it(self) -> None:
        still = dict(play=0, cameraSmoothing=0)  # The gas stays at its first moment.
        self.enter()
        self.engine.reset_scene()
        self.wait_for_gas()
        plain = {fast: self.shown(2, fastPaths=fast, **still) for fast in (1, 0)}
        for fast in (1, 0):
            with self.subTest(fast=fast):
                self.enter()
                self.shown(fastPaths=fast, **still)
                self.play(17, step=0.1)
                self.assertEqual(self.engine.get("entranceLight"), 0)
                np.testing.assert_array_equal(self.shown(2, yaw=0), plain[fast])

    def test_camera_input_takes_over_without_a_jump(self) -> None:
        takes = (dict(mouse=1, dragLeft=1, mouseDx=1.0), dict(mouse=1, wheel=0.1), dict(keyboard=1, keyW=1))
        for take in takes:
            with self.subTest(take=take):
                self.enter()
                path = self.play(6)
                step = abs(path[-1][0] - path[-2][0])
                taken = self.play(0.05, **take)[-1]
                self.assertEqual(self.engine.get("entrance"), 0)
                self.assertEqual(self.engine.get("entranceLight"), 1)  # The disk goes on burning.
                self.assertLess(abs(taken[0] - path[-1][0]), 8 * step + 2)
                self.play(10)
                self.assertEqual(self.engine.get("entranceLight"), 0)
                settled = self.play(1)
                self.assertEqual(settled[0], settled[-1])
        self.enter()
        self.play(1)
        self.engine.set("exposure", 1.2)  # Other settings leave the flight alone.
        self.assertEqual(self.engine.get("entrance"), 1)
        self.engine.set("distance", 50)
        self.assertEqual((self.engine.get("entrance"), self.engine.get("distance")), (0, 50))

    def test_original_renderer_shows_no_disk_before_it_lights(self) -> None:
        still = dict(play=0, cameraSmoothing=0, fastPaths=0, background=1, bloom=0, streak=0, scale=1)
        self.enter()
        self.shown(**still)
        self.play(1.9)  # Bright enough to see, not yet lit.
        waiting = self.shown()
        pose = {name: self.engine.get(name) for name in self.CAMERA}
        self.engine.reset_scene()
        without = self.shown(2, disk=0, **still, **pose)
        self.assertGreater(waiting.max(), 30)
        self.assertGreater(np.corrcoef(waiting.ravel(), without.ravel())[0, 1], 0.97)

    def test_held_entrance_waits_in_the_dark(self) -> None:
        self.enter()
        self.engine.set("entranceHold", 1)
        path = self.play(3)
        self.assertEqual(path[0], path[-1])
        self.assertEqual(self.shown().max(), 0)
        self.engine.set("entranceHold", 0)
        self.play(3)
        self.assertGreater(self.shown().max(), 50)
        self.engine.set("entrance", 1)
        self.engine.set("entranceHold", 1)
        self.play(0.05, mouse=1, wheel=1)  # Nobody is left in the dark.
        self.assertEqual(self.engine.get("entranceHold"), 0)

    def test_reset_skips_the_entrance(self) -> None:
        target = self.enter()
        self.play(1)
        self.play(0.05, keyboard=1, pressR=1)
        self.assertEqual((self.engine.get("entrance"), self.engine.get("entranceLight")), (0, 0))
        self.assertEqual(tuple(self.engine.get(name) for name in self.CAMERA), target)

    def artistic(self, **settings: float) -> None:
        """The Artistic version's opening scene, held still; back to Scientific after the test."""

        self.engine.set("artistic", 1)
        self.addCleanup(self.engine.set, "artistic", 0)
        self.engine.reset_scene()
        self.shown(play=0, cameraSmoothing=0, scale=1, stars=0, skyBrightness=0, **settings)

    def test_artistic_version_needs_no_gas_and_matches_in_both_renderers(self) -> None:
        views = (dict(), dict(inclination=30), dict(distance=20, fov=55), dict(metric=0), dict(yaw=130, inclination=95))
        for view in views:
            with self.subTest(view=view):
                self.artistic(**view)
                state = self.engine.state()
                self.assertEqual((state.flowReady, state.preparing), (1, 0))
                original = self.shown(fastPaths=0)
                moving = self.shown(fastPaths=1)
                resting = self.shown(2)
                self.assertEqual(self.engine.get("fastActive"), 1)
                self.assertGreater(original.max(), 150)
                for frame in (moving, resting):
                    # The original renderer filters the fibers less, so it shows more of them.
                    self.assertLess(np.abs(frame - original).mean(), 2.5)
                    # No tile may lose a crossing of the thin layer.
                    self.assertLess(((frame < 12) & (original > 60)).sum(), 12)

    def test_artistic_disk_can_leave_a_dark_gap_around_the_ring(self) -> None:
        self.artistic(film=0, artInner=9.26, haze=0, inclination=20, distance=70, pan=0, roll=0, bloom=0, streak=0)
        frame = self.shown(2)
        pixel = math.tan(math.radians(18)) / (self.HEIGHT / 2) * 70  # rg, near the middle and without lensing
        rows = frame[:, self.WIDTH // 2 - 2 : self.WIDTH // 2 + 2].mean(axis=1)
        distance = np.abs(np.arange(self.HEIGHT) + 0.5 - self.HEIGHT / 2) * pixel
        self.assertLess(rows[distance < 4].max(), 5)  # The shadow
        self.assertLess(rows[(distance > 7) & (distance < 8.5)].mean(), 12)  # The gap
        self.assertGreater(rows[(distance > 11) & (distance < 14)].mean(), 90)  # The disk

    def test_artistic_disk_moves_and_its_controls_work(self) -> None:
        self.artistic(bloom=0, streak=0)
        first = self.shown(2)
        self.engine.set("play", 1)
        self.play(3)
        self.engine.set("play", 0)
        self.assertGreater(np.abs(self.shown(2) - first).mean(), 0.5)
        plain = self.shown(2, artFibers=0)
        self.assertGreater(self.fineness(self.shown(2, artFibers=2)), 1.1 * self.fineness(plain))
        self.assertGreater(self.shown(2, artHeat=1.2).mean(), self.shown(2, artHeat=0.6).mean())
        self.assertNotEqual(self.shown(2, artInner=6).mean(), self.shown(2, artInner=12).mean())

    def test_artistic_fibers_sharpen_from_above_and_close(self) -> None:
        self.artistic(film=0)  # Without grain and overexposure, which would hide it.
        # The opening view is sharpened too, but too finely to measure at this size.
        self.assertGreater(np.abs(self.shown(2, artSharpness=1) - self.shown(2, artSharpness=0)).mean(), 0.2)
        for view in (dict(inclination=62, distance=42), dict(inclination=84.5, distance=14, fov=60)):
            with self.subTest(view=view):
                soft = self.shown(2, artSharpness=0, bloom=0, streak=0, **view)
                sharp = self.shown(2, artSharpness=1)
                self.assertGreater(self.fineness(sharp), 1.15 * self.fineness(soft))
                self.assertLess(abs(sharp.mean() / soft.mean() - 1), 0.12)

    def test_film_look_blows_out_the_disk_and_fogs_the_shadow(self) -> None:
        # At the film's published camera, where its frames were measured.
        shot = dict(distance=74.1, inclination=86.56, fov=22.45, pan=0, roll=0, grain=0)
        self.artistic(film=0, **shot)
        clean = self.shown(2)
        film = self.shown(2, film=1)
        middle = (slice(int(self.HEIGHT * 0.42), int(self.HEIGHT * 0.47)), slice(int(self.WIDTH * 0.48), int(self.WIDTH * 0.52)))
        corner = (slice(0, 20), slice(0, 20))
        self.assertLess(clean[middle].mean(), 40)
        self.assertTrue(60 < film[middle].mean() < 150, film[middle].mean())  # Haze
        self.assertGreater((film > 220).mean(), 2 * (clean > 220).mean())  # Overexposed
        self.assertLess(film[corner].mean(), 35)  # The sky stays dark
        fogless = self.shown(2, haze=0)
        self.assertLess(fogless[middle].mean(), film[middle].mean())

    def test_each_version_keeps_its_own_scene(self) -> None:
        self.render(distance=33, exposure=1.7)
        self.engine.set("artistic", 1)
        self.addCleanup(self.engine.set, "artistic", 0)
        self.engine.reset_scene()
        self.assertNotEqual(self.engine.get("distance"), 33)
        self.assertEqual(self.engine.get("particles"), 0)
        self.engine.set("distance", 61)
        self.engine.set("scale", 0.5)
        self.engine.set("artistic", 0)
        self.assertEqual((self.engine.get("distance"), round(self.engine.get("exposure"), 3)), (33, 1.7))
        self.assertEqual(self.engine.get("scale"), 0.5)  # How it is drawn belongs to both.
        self.engine.set("artistic", 1)
        self.assertEqual(self.engine.get("distance"), 61)
        self.engine.reset_scene()
        self.assertEqual(self.engine.get("artistic"), 1)

    def test_opening_shot_is_close_tilted_and_starry(self) -> None:
        self.engine.reset_scene()
        self.assertLess(self.engine.get("distance"), 40)
        self.assertNotEqual(self.engine.get("roll"), 0)
        self.assertNotEqual(self.engine.get("pan"), 0)
        self.assertEqual((self.engine.get("stars"), self.engine.get("starCatalog")), (1, 1))

    def test_doppler_contrast_brightens_the_side_physical_mode_does(self) -> None:
        def lopsided(**settings: float) -> float:
            frame = self.render(bloom=0, streak=0, **settings)
            rows = slice(int(self.HEIGHT * 0.42), int(self.HEIGHT * 0.49))
            left, right = (slice(int(self.WIDTH * a), int(self.WIDTH * b)) for a, b in ((0.40, 0.44), (0.57, 0.61)))
            return frame[rows, left].mean() / frame[rows, right].mean()

        balanced, strong, physical = lopsided(doppler=0), lopsided(doppler=1), lopsided(physical=1)
        self.assertGreater(physical, 1.2)
        self.assertGreater(strong, balanced * 1.3)

    def test_photon_ring_is_continuous_at_one_sample_per_pixel(self) -> None:
        # A nonspinning hole's ring hugs the circle of critical impact parameter sqrt(27).
        # Walk along it, adding up the light across its width: dots make that jump.
        frame = self.render(metric=0, bloom=0, streak=0)
        angle = math.asin(math.sqrt(27.0) * math.sqrt(1.0 - 2.0 / 60.0) / 60.0)
        radius = math.tan(angle) / math.tan(math.radians(22.5)) * self.HEIGHT / 2
        along = np.radians(np.arange(40.0, 140.0, 0.5))[:, None]
        across = radius + np.arange(-1.5, 2.51, 0.25)[None, :]
        x = self.WIDTH / 2 + across * np.cos(along) - 0.5
        y = self.HEIGHT / 2 - across * np.sin(along) - 0.5
        left, top = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - left, y - top
        light = ((1 - fy) * ((1 - fx) * frame[top, left] + fx * frame[top, left + 1])
                 + fy * ((1 - fx) * frame[top + 1, left] + fx * frame[top + 1, left + 1])).mean(axis=1)
        self.assertGreater(light.mean(), 10)
        self.assertLess(light.std() / light.mean(), 0.5)

    def test_glow_reaches_past_the_disk_but_not_into_the_shadow(self) -> None:
        plain, glowing = self.render(bloom=0, streak=0), self.render(bloom=1, streak=0)
        above = (slice(int(self.HEIGHT * 0.22), int(self.HEIGHT * 0.27)), slice(int(self.WIDTH * 0.45), int(self.WIDTH * 0.55)))
        shadow = (slice(int(self.HEIGHT * 0.42), int(self.HEIGHT * 0.47)), slice(int(self.WIDTH * 0.49), int(self.WIDTH * 0.53)))
        self.assertEqual(plain[above].max(), 0)
        self.assertEqual(plain[shadow].max(), 0)
        self.assertGreater(glowing[above].mean(), 3)
        self.assertLess(glowing[shadow].mean(), 25)



class BlackHoleFullScreenTest(unittest.TestCase):
    """The view moves between windows; nothing is shown on the real screen."""

    def setUp(self) -> None:
        from unittest import mock

        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QMainWindow, QStackedWidget, QWidget

        from photometry_app.ui import blackhole_view as bv

        self.app = QApplication.instance() or QApplication([])
        self.settings = mock.Mock()
        self.settings.value.side_effect = lambda name, default, *kind: default
        hidden = Qt.WidgetAttribute.WA_DontShowOnScreen

        def show_unseen(window) -> None:
            window.setAttribute(hidden, True)
            window.show()

        for target, name, value in (
            (bv._FullScreenWindow, "showFullScreen", show_unseen),
            (bv, "_FullScreenHint", mock.Mock()),
            (bv, "_settings", lambda: self.settings),
            (bv.BlackHolePanel, "_ensure_viewport", lambda panel: None),
        ):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.window = QMainWindow()
        self.window.setAttribute(hidden, True)
        self.panel = bv.BlackHolePanel(self.window)
        self.panel._viewport = mock.Mock(engine=None)
        self.panel._container = QWidget(self.panel._view_host)
        self.modes = QStackedWidget()
        self.modes.addWidget(self.panel)
        self.modes.addWidget(QWidget())
        self.window.setCentralWidget(self.modes)
        self.window.show()
        self.addCleanup(self.window.deleteLater)

    def assert_back_in_window(self) -> None:
        self.app.processEvents()
        self.assertFalse(self.panel.is_full_screen)
        self.assertIs(self.panel._stage.window(), self.window)
        self.assertEqual(self.panel._full_screen_button.text(), "Full screen")
        self.panel._viewport.set_hide_idle_cursor.assert_called_with(False)

    def test_full_screen_shows_only_the_view_and_restores_the_controls(self) -> None:
        self.panel.toggle_full_screen()
        window = self.panel._full_screen
        self.assertIs(self.panel._stage.window(), window)
        self.assertEqual(window.geometry(), self.window.screen().geometry())
        self.assertTrue(self.panel._scroll.isHidden())
        self.panel._viewport.set_hide_idle_cursor.assert_called_with(True)
        self.panel._toggle_controls()
        self.assertTrue(self.panel._scroll.isVisible())
        self.panel.toggle_full_screen()
        self.assert_back_in_window()
        self.assertTrue(self.panel._scroll.isVisible())

    def test_entrance_choice_is_remembered(self) -> None:
        self.settings.value.assert_any_call("entranceOnOpen", True, bool)
        self.assertTrue(self.panel._entrance_on_open.isChecked())
        self.panel._entrance_on_open.click()
        self.settings.setValue.assert_called_once_with("entranceOnOpen", False)

    def test_entrance_waits_for_the_star_catalog_but_not_forever(self) -> None:
        from unittest import mock

        engine = mock.Mock()
        self.panel._catalog_state = "loading"
        self.panel._release_entrance(engine)
        engine.set.assert_not_called()
        self.panel._entrance_held_since -= self.panel.ENTRANCE_WAIT_SECONDS + 1
        self.panel._release_entrance(engine)
        engine.set.assert_called_once_with("entranceHold", 0)
        engine.reset_mock()
        self.panel._entrance_held_since = 0.0
        self.panel._catalog_state = "missing"
        self.panel._release_entrance(engine)
        engine.set.assert_called_once_with("entranceHold", 0)

    def test_film_shots_set_every_part_of_the_camera(self) -> None:
        from photometry_app.ui.blackhole_view import FILM_SHOTS

        names = {"distance", "inclination", "yaw", "fov", "pan", "tilt", "roll"}
        for title, shot in FILM_SHOTS:
            self.assertEqual(set(shot), names, title)
        from unittest import mock

        engine = self.panel._viewport.engine = mock.Mock(alive=True)
        self.panel._film_shot.combo.setCurrentIndex(1)
        self.assertEqual({call.args for call in engine.set.call_args_list}, set(FILM_SHOTS[0][1].items()))

    def test_picture_is_shown_beside_the_view_at_the_same_size(self) -> None:
        from PySide6.QtGui import QPixmap

        self.window.resize(1400, 900)
        self.app.processEvents()
        picture = QPixmap(1600, 900)
        self.panel.compare_with(picture)
        self.app.processEvents()
        pane, host = self.panel._picture, self.panel._view_host
        self.assertTrue(pane.isVisible())
        self.assertLessEqual(abs(pane.width() - host.width()), 1)
        view = host.height() - 2 * host.layout().contentsMargins().top()
        self.assertAlmostEqual(host.width() / view, 1600 / 900, delta=0.02)
        self.assertEqual(self.panel._compare_button.text(), "Close picture")
        self.panel.compare_with(QPixmap())
        self.assertFalse(pane.isVisible())
        self.assertEqual(host.layout().contentsMargins().top(), 0)

    def test_version_choice_is_remembered(self) -> None:
        combo = self.panel._combos["artistic"].combo
        self.assertEqual([combo.itemText(k) for k in range(2)], ["Scientific", "Artistic"])
        combo.setCurrentIndex(1)
        self.settings.setValue.assert_called_with("version", "artistic")
        combo.setCurrentIndex(0)
        self.settings.setValue.assert_called_with("version", "scientific")

    def test_controls_hidden_before_full_screen_stay_hidden(self) -> None:
        self.panel._toggle_controls()
        self.panel.enter_full_screen()
        self.panel.leave_full_screen()
        self.assert_back_in_window()
        self.assertTrue(self.panel._scroll.isHidden())

    def test_closing_the_window_or_switching_mode_leaves_full_screen(self) -> None:
        self.panel.enter_full_screen()
        self.panel._full_screen.close()
        self.assert_back_in_window()
        window = self.panel._full_screen
        self.panel.enter_full_screen()
        self.assertIs(self.panel._full_screen, window)
        self.modes.setCurrentIndex(1)
        self.assertTrue(self.panel.is_full_screen)  # Never moved while Qt is hiding widgets.
        self.assert_back_in_window()

    def test_view_keys_and_double_click(self) -> None:
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QKeyEvent, QMouseEvent

        from photometry_app.ui.blackhole_view import BlackHoleViewport

        view = BlackHoleViewport()
        toggles, leaves = [], []
        view.toggleFullScreen.connect(lambda: toggles.append(1))
        view.leaveFullScreen.connect(lambda: leaves.append(1))
        plain = Qt.KeyboardModifier.NoModifier
        view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F11, plain))
        view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_F11, plain, "", True))
        self.assertEqual((len(toggles), len(leaves)), (1, 0))
        view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, plain))
        for button in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            view.mouseDoubleClickEvent(
                QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(5, 5), QPointF(5, 5), button, button, plain)
            )
        self.assertEqual((len(toggles), len(leaves)), (2, 1))


if __name__ == "__main__":
    unittest.main()
