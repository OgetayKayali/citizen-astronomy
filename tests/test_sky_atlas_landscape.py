import math
from importlib import resources
from types import SimpleNamespace

import pytest
import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter

from photometry_app.core.sky_atlas_sun import Sun, lighting, terrain_skylight
from photometry_app.ui.sky_atlas_landscape import HorizonLandscape, _BOTTOM, _TOP, terrain_covers


def test_terrain_meets_the_geometric_horizon_at_every_bearing():
    asset = resources.files("photometry_app").joinpath("data/horizon_meadow.webp")
    with asset.open("rb") as stream, Image.open(stream) as image:
        zero_altitude = round(image.height * _TOP / (_TOP - _BOTTOM))
        assert image.getchannel("A").crop((0, zero_altitude, image.width, image.height)).getextrema() == (255, 255)


def test_southern_rock_ridge_has_no_step_at_the_former_stitch():
    asset = resources.files("photometry_app").joinpath("data/horizon_meadow.webp")
    with asset.open("rb") as stream, Image.open(stream) as image:
        heights = (np.asarray(image.getchannel("A")) >= 128).argmax(axis=0) * (_TOP - _BOTTOM) / image.height
        bearings = np.arange(image.width) * 360 / image.width
    # The original panorama jumped over one degree in a tenth of a degree of azimuth.
    ridge = np.interp(np.arange(183.0, 187.1, 0.1), bearings, heights)
    assert np.max(np.abs(np.diff(ridge))) < 0.3


def test_panorama_has_one_antialiased_skyline_around_the_full_circle():
    asset = resources.files("photometry_app").joinpath("data/horizon_meadow.webp")
    with asset.open("rb") as stream, Image.open(stream) as image:
        # Match the renderer: transparent WebP texels can carry arbitrary RGB.
        pixels = np.asarray(image.convert("RGBa"))
        # Angular sampling is the same vertically and horizontally.
        assert image.height / (_TOP - _BOTTOM) == pytest.approx(image.width / 360, rel=.005)
    alpha = pixels[..., 3]
    assert np.all(alpha[1:] >= alpha[:-1])
    # A dissolve between two skylines leaves a tall strip of translucent land.
    assert ((alpha > 0) & (alpha < 255)).sum(axis=0).max() <= 3
    assert np.any((alpha > 0) & (alpha < 255))
    # The circular join should have the same continuity as nearby terrain.
    band = pixels[:, np.r_[-16:0, 0:16], :].astype(np.int16)
    deltas = np.abs(np.diff(band, axis=1)).mean(axis=(0, 2))
    assert deltas[15] <= 2 * np.median(deltas)


def test_gl_wrap_just_west_of_north_does_not_draw_ground_in_clear_sky():
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFunctions_2_0
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    fmt = QSurfaceFormat()
    fmt.setVersion(2, 1)
    context = QOpenGLContext()
    context.setFormat(fmt)
    if not context.create() or context.isOpenGLES():
        pytest.skip("Desktop OpenGL unavailable")
    surface = QOffscreenSurface()
    surface.setFormat(context.format())
    surface.create()
    if not context.makeCurrent(surface):
        pytest.skip("Offscreen OpenGL unavailable")
    gl = QOpenGLFunctions_2_0()
    layer = HorizonLandscape()
    target = None
    try:
        if not gl.initializeOpenGLFunctions():
            pytest.skip("Compatibility functions unavailable")
        target = QOpenGLFramebufferObject(33, 33)
        assert target.bind()
        gl.glViewport(0, 0, 33, 33)
        gl.glClearColor(1, 0, 0, 1)
        for altitude, clear in ((0, False), (10.8, True)):
            gl.glClear(0x4000)  # GL_COLOR_BUFFER_BIT
            layer._draw_gl(gl, scene_at(-0.000001, altitude, 12))
            assert (target.toImage().pixelColor(16, 16) == QColor("red")) == clear
        scene = lit_scene(1., -7., 241.)
        scene.viewport_rect = QRectF(0, 0, 33, 33)
        gl.glClear(0x4000)
        layer._draw_gl(gl, scene)
        gpu = target.toImage().pixelColor(16, 16).getRgb()
        raster = terrain_sample(scene)
        assert gpu == pytest.approx(raster, abs=5)
    finally:
        layer.release_gl()
        if target is not None:
            target.release()
            del target
        context.doneCurrent()


def scene_at(azimuth, altitude, width=60):
    az, alt = map(math.radians, (azimuth, altitude))
    return SimpleNamespace(
        viewport_rect=QRectF(0, 0, 321, 241), device_pixel_ratio=1,
        field_width_deg=width, field_height_deg=width * 241 / 321,
        camera_forward=(math.sin(az)*math.cos(alt), math.cos(az)*math.cos(alt), math.sin(alt)),
        camera_up=(-math.sin(az)*math.sin(alt), -math.cos(az)*math.sin(alt), math.cos(alt)),
        camera_right=(math.cos(az), -math.sin(az), 0),
        interaction_state="stable", ground_base_color=QColor(5, 12, 9),
    )


def lit_scene(altitude, solar_altitude, solar_azimuth):
    scene = scene_at(241., altitude, 12.)
    az, alt = map(math.radians, (solar_azimuth, solar_altitude))
    sun = Sun(0., 0., .266, (math.sin(az)*math.cos(alt), math.cos(az)*math.cos(alt),
                              math.sin(alt)), solar_altitude)
    light = lighting(solar_altitude, 3, True)
    scene.terrain_gain = light.terrain_gain
    scene.terrain_skylight = terrain_skylight(sun, light)
    return scene


def terrain_sample(scene):
    size = scene.viewport_rect.size().toSize()
    frame = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
    frame.fill(0)
    with QPainter(frame) as painter:
        HorizonLandscape().draw(painter, scene)
    return frame.pixelColor(size.width()//2, size.height()//2).getRgb()


def test_sunset_relights_the_ridge_by_bearing_and_darkens_the_meadow():
    toward, opposite = [terrain_sample(lit_scene(1., -7., az)) for az in (241., 61.)]
    assert toward[3] == opposite[3] == 255
    assert toward[0] > toward[2] and toward[0] > opposite[0]+10
    samples = [terrain_sample(lit_scene(-15., alt, 241.)) for alt in (30., -7., -24.)]
    assert samples[0][1] > 2*samples[1][1] > 2*samples[2][1]
    assert max(samples[2][:3])-min(samples[2][:3]) < 7
    assert terrain_sample(lit_scene(-15., -7., 61.)) == samples[1]


@pytest.mark.parametrize(("az", "alt", "width", "covered"), [
    (0, -5, 60, True), (359.99, -5, 60, True), (0.01, -5, 60, True),
    (61, 7, 4, False), (180, 1, 4, True), (200, 16, 40, False), (90, 85, 5, False),
])
def test_rendered_terrain_matches_pick_mask_and_reuses_projection(az, alt, width, covered):
    scene = scene_at(az, alt, width)
    layer = HorizonLandscape()
    frame = QImage(321, 241, QImage.Format.Format_ARGB32_Premultiplied)
    frame.fill(0)
    with QPainter(frame) as painter:
        layer.draw(painter, scene)
        assert (frame.pixelColor(160, 120).alpha() >= 128) == covered
        assert terrain_covers(scene.camera_forward) == covered
        previous = layer._image
        layer.draw(painter, scene)
        assert layer._image is previous


@pytest.mark.parametrize("moving", ["drag", "wheel-settle", "camera-animation"])
def test_motion_and_rest_render_identical_detail(moving):
    scene = scene_at(180, 3, 18)
    scene.viewport_rect = QRectF(0, 0, 900, 550)
    scene.field_height_deg = 18 * 550 / 900
    layer = HorizonLandscape()
    frame = QImage(900, 550, QImage.Format.Format_ARGB32_Premultiplied)
    frame.fill(0)
    with QPainter(frame) as painter:
        scene.interaction_state = moving
        layer.draw(painter, scene)
        projection = layer._image
        assert projection is not None and projection.width() == 900
        scene.interaction_state = "stable"
        layer.draw(painter, scene)
        assert layer._image is projection
