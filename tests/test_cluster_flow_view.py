from __future__ import annotations

import importlib.util
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "native" / "cluster_flow" / "vendor"
LAB = ROOT.parent / "PhysicsEngine"


def _vendor_script():
    spec = importlib.util.spec_from_file_location("vendor_cluster_flow", ROOT / "scripts" / "vendor_cluster_flow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ClusterFlowVendoredSourceTest(unittest.TestCase):
    def test_core_has_no_front_end(self) -> None:
        core = (VENDOR / "apps" / "cosmic" / "cosmic_core.hpp").read_text(encoding="utf-8")
        core = core.split("#pragma once", 1)[1]
        for token in ("ImGui", "imgui", "glfw", "GLFW", "int main(", "int run(", "Options parse("):
            self.assertNotIn(token, core)
        for kept in ("class Worker", "void bakeFlow(", "int verifyWorker(", "void configure(", "Controls initialControls("):
            self.assertIn(kept, core)
        help_text = (VENDOR / "apps" / "cosmic" / "control_help.hpp").read_text(encoding="utf-8")
        self.assertNotIn("ImGui::", help_text)
        self.assertNotIn("#include <imgui", help_text)
        self.assertIn("inline char const* help(", help_text)

    @unittest.skipUnless((LAB / "apps" / "cosmic" / "main.cpp").is_file(), "PhysicsEngine checkout not present")
    def test_vendored_code_matches_the_lab(self) -> None:
        script = _vendor_script()
        for relative in script.LIBRARY:
            self.assertEqual((VENDOR / relative).read_bytes(), (LAB / relative).read_bytes(), relative)
        cosmic = LAB / "apps" / "cosmic"
        core = script.strip_core((cosmic / "main.cpp").read_text(encoding="utf-8"))
        self.assertEqual((VENDOR / "apps" / "cosmic" / "cosmic_core.hpp").read_text(encoding="utf-8"), core)
        help_text = script.strip_help((cosmic / "control_help.hpp").read_text(encoding="utf-8"))
        self.assertEqual((VENDOR / "apps" / "cosmic" / "control_help.hpp").read_text(encoding="utf-8"), help_text)


@unittest.skipUnless(sys.platform == "win32", "the Cluster Flow engine is Windows-only")
class ClusterFlowEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        from photometry_app.ui.cluster_flow_view import ClusterFlowPanel, library_error, load_library

        if load_library() is None:
            raise unittest.SkipTest(library_error())
        cls._app = QApplication.instance() or QApplication([])
        if cls._app.platformName() == "offscreen":
            raise unittest.SkipTest("Qt's offscreen platform cannot host OpenGL windows")
        cls.panel = ClusterFlowPanel()
        cls.panel.resize(1200, 800)
        cls.panel.show()
        cls.pump(lambda: cls.panel.viewport is not None and cls.panel.viewport.engine is not None, 10)
        cls.engine = cls.panel.viewport.engine if cls.panel.viewport is not None else None
        if cls.engine is None:
            cls.panel.close()
            raise unittest.SkipTest("no OpenGL 3.3 context")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.panel.close()
        cls._app.processEvents()

    @classmethod
    def pump(cls, done, seconds: float) -> None:
        from PySide6.QtCore import QEventLoop

        end = time.time() + seconds
        while time.time() < end and not done():
            cls._app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)

    def test_lab_worker_self_test(self) -> None:
        from photometry_app.ui.cluster_flow_view import load_library

        lib = load_library()
        self.assertEqual(lib.cf_verify_worker(), 1)

    def test_a_seed_grows_the_same_web_at_any_detail(self) -> None:
        from photometry_app.ui.cluster_flow_view import load_library

        for seed in (7, 27):
            self.assertGreater(load_library().cf_web_match(seed), 0.95)

    def test_opens_on_a_web_that_forms_and_can_be_scrubbed(self) -> None:
        engine, panel = self.engine, self.panel
        engine.set("artistic", 1)
        engine.set("matter", 0)
        engine.action("restart")
        if not engine.get("run"):  # A recording made by another test pauses the live run.
            engine.action("playPause")
        self.pump(lambda: engine.get("web.shown") and engine.get("web.age") < 1, 10)
        self.pump(lambda: engine.get("web.shown") and engine.get("web.moments") > 8, 30)
        self.assertTrue(engine.get("web.shown"), engine.text("status"))
        self.assertEqual(engine.get("web.particles"), 64**3)
        self.assertTrue(panel._web.isVisible())  # noqa: SLF001
        self.assertAlmostEqual(engine.get("web.todayAge"), 13.8, delta=0.1)
        ages = []
        self.pump(lambda: ages.append(engine.get("web.age")) or False, 1.0)
        self.assertEqual(ages, sorted(ages))
        self.assertGreater(ages[-1], ages[0])
        early = engine.get("web.firstAge") + 0.05
        engine.set("web.age", early)
        self.pump(lambda: False, 0.3)
        self.assertAlmostEqual(engine.get("web.age"), early, delta=0.01)  # It stays while the web goes on forming.
        engine.set("web.age", 99)
        before = engine.get("web.age")
        self.pump(lambda: engine.get("web.age") > before, 10)
        self.assertGreater(engine.get("web.age"), before)  # The end follows the live run again.

    def test_matter_streams_follow_the_time_on_show(self) -> None:
        engine, panel = self.engine, self.panel
        engine.set("artistic", 1)
        engine.set("matter", 0)
        engine.action("restart")
        if not engine.get("run"):
            engine.action("playPause")
        self.pump(lambda: engine.get("web.shown") and engine.get("web.age") < 1, 10)
        self.pump(lambda: engine.get("web.moments") > 12, 30)
        engine.set("streams", 1)
        try:
            self.pump(lambda: engine.get("streams.ready"), 5)
            self.assertEqual(engine.get("streams.count"), 60000)
            self.assertTrue(panel._stream_settings.isVisible())  # noqa: SLF001
            engine.set("web.age", engine.get("web.lastAge") - 0.1)
            with tempfile.TemporaryDirectory() as folder:
                shots = {}
                for name, light in (("on", 1), ("again", 1), ("dark", 0)):
                    engine.set("streams.light", light)
                    path = Path(folder) / name
                    panel.viewport.with_context(lambda e, p=path: e.render_png(p, 320, 180))
                    shots[name] = path.read_bytes()
            self.assertEqual(shots["on"], shots["again"])  # The same moment is the same picture.
            self.assertNotEqual(shots["on"], shots["dark"])
            engine.set("artistic", 0)
            self.pump(lambda: False, 0.3)
            self.assertFalse(panel._streams.isVisible())  # noqa: SLF001
        finally:
            engine.set("artistic", 1)
            engine.set("streams", 0)
            engine.set("streams.light", 1)

    def test_every_panel_control_has_an_engine_field_and_lab_tooltip(self) -> None:
        panel = self.panel
        keys = [key for key, _ in panel._sliders] + [key for key, _ in panel._checks]  # noqa: SLF001
        keys += [key for key, _, _ in panel._choices] + ["scene.seed"]  # noqa: SLF001
        missing = []
        for key in keys:
            try:
                self.engine.get(key)
            except KeyError:
                missing.append(key)
        self.assertEqual(missing, [])
        untipped = [slider.label for _, slider in panel._sliders if not slider.toolTip()]  # noqa: SLF001
        self.assertEqual(untipped, [])

    def test_versions_draw_the_same_scene_differently(self) -> None:
        from PySide6.QtGui import QImage

        engine, panel = self.engine, self.panel
        self.pump(lambda: engine.get("uploaded") and engine.get("shown.time") > 0, 20)
        before, matter = engine.get("artistic"), engine.get("matter")
        engine.set("matter", 1)  # Both versions draw the gas.
        pictures = {}
        try:
            with tempfile.TemporaryDirectory() as folder:
                for artistic in (0, 1):
                    engine.set("artistic", artistic)
                    self.pump(lambda: False, 0.3)
                    self.assertEqual(panel._artistic_view.isVisible(), bool(artistic))  # noqa: SLF001
                    self.assertEqual(panel._scientific_view.isVisible(), not artistic)  # noqa: SLF001
                    path = Path(folder) / f"{artistic}.png"
                    panel.viewport.with_context(lambda e, p=path: e.render_png(p, 320, 180))
                    image = QImage(str(path))
                    pixels = [image.pixelColor(x, y) for y in range(0, 180, 2) for x in range(0, 320, 2)]
                    pixels = [c for c in pixels if c.lightness() > 40]  # Lit gas, not the background.
                    self.assertGreater(len(pixels), 100)
                    pictures[artistic] = [sum(getattr(c, name)() for c in pixels) for name in ("red", "green", "blue")]
            self.assertEqual(engine.get("artistic"), 1, engine.text("status"))  # It falls back if it cannot draw.
            # Blue and violet gas, where the lab's picture is teal.
            _, green, blue = pictures[1]
            self.assertGreater(blue / green, 1.2 * pictures[0][2] / pictures[0][1])
        finally:
            engine.set("artistic", before)
            engine.set("matter", matter)

    def test_live_run_bake_and_replay(self) -> None:
        from PySide6.QtGui import QImage

        engine = self.engine
        self.pump(lambda: engine.get("uploaded") and engine.get("shown.time") > 0, 20)
        self.assertGreater(engine.get("shown.time"), 0)
        self.assertEqual(engine.text("status"), "")
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "view.png"
            self.panel.viewport.with_context(lambda e: e.render_png(image, 320, 180))
            picture = QImage(str(image))
            self.assertEqual((picture.width(), picture.height()), (320, 180))
            lit = sum(1 for y in range(0, 180, 4) for x in range(0, 320, 4) if picture.pixelColor(x, y).lightness() > 40)
            self.assertGreater(lit, 10)

            engine.set("bake.duration", 0.1)
            engine.set("bake.frames", 3)
            engine.set("bake.grid", 16)
            engine.set("bake.tracers", 500)
            cache = Path(folder) / "run.cflow"
            engine.bake(cache)
            self.pump(lambda: not engine.get("bake.busy") and engine.get("replay"), 120)
            self.assertTrue(engine.get("replay"), engine.text("status"))
            self.assertEqual(engine.get("replay.frames"), 3)
            self.assertIn("Cosmic Flow cache v4", engine.text("description"))
            self.assertEqual(cache.read_bytes()[:8], b"CFLOW005")  # With dark matter.
            self.assertTrue(engine.get("web.shown"))
            engine.set("playHead", 2)
            self.pump(lambda: False, 0.3)
            self.assertEqual(engine.get("playHead"), 2)
            engine.action("returnLive")
            self.pump(lambda: False, 0.3)
            self.assertFalse(engine.get("replay"))


if __name__ == "__main__":
    unittest.main()
