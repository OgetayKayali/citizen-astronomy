import math
from types import SimpleNamespace

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter

from photometry_app.core.sky_atlas_moonlight import Moonlight, lunar_illumination
from photometry_app.ui.sky_atlas_sun import SolarRenderer, lunar_surface_exposure


def moon(phase_angle, altitude):
    return SimpleNamespace(altitude_deg=altitude, distance_km=384400, phase_angle_deg=phase_angle,
                           illuminated_fraction=(1+math.cos(math.radians(phase_angle)))/2)


def test_phase_and_altitude_control_sky_ground_and_glare():
    def light(angle, alt):
        return lunar_illumination(moon(angle, alt), 0., 3, True)
    assert light(180, 45) == light(0, -2) == Moonlight()
    for attribute in ('ground', 'sky', 'glare', 'magnitude_loss'):
        values = [getattr(light(angle, 45), attribute) for angle in (180, 150, 90, 0)]
        assert all(a < b for a,b in zip(values, values[1:]))
        assert getattr(light(0, 2), attribute) < getattr(light(0, 45), attribute)


def test_daylight_suppresses_glow_and_atmosphere_off_keeps_direct_light():
    state = moon(0, 30)
    dark = lunar_illumination(state, 0., 1, True)
    day = lunar_illumination(state, 3000., 1, True)
    assert day.glare < .001 and day.ground < .001
    assert lunar_illumination(state, 0., 9, True).magnitude_loss < dark.magnitude_loss
    clear = lunar_illumination(state, 0., 3, False)
    assert clear.ground > 0 and clear.sky == clear.glare == clear.magnitude_loss == 0


def test_lunar_surface_contrast_resolves_at_moderate_zoom():
    assert lunar_surface_exposure(82.) == 0.
    assert 0. < lunar_surface_exposure(12.) < lunar_surface_exposure(8.)
    assert lunar_surface_exposure(4.) > .95
    assert lunar_surface_exposure(3.) == 1.


def test_wide_field_glow_is_concentrated_around_the_moon():
    renderer = SolarRenderer()
    altitude = math.radians(25)
    toward = (math.cos(altitude), 0., math.sin(altitude))

    def sample(phase_angle, field):
        state = moon(phase_angle, 25)
        state.angular_diameter_deg = .5
        scene = SimpleNamespace(
            moon_state=state, moonlight=lunar_illumination(state, 0., 3, True),
            viewport_rect=QRectF(0, 0, 800, 400), field_width_deg=field, field_height_deg=field/2,
            camera_forward=toward, camera_right=(0., 1., 0.),
            camera_up=(-math.sin(altitude), 0., math.cos(altitude)), show_ground=False,
        )
        frame = QImage(800, 400, QImage.Format.Format_RGB32)
        frame.fill(0)
        painter = QPainter(frame)
        renderer.moonlight(painter, scene, toward, lambda _: (400., 200.))
        painter.end()
        return [frame.pixelColor(400 + offset, 200).green() for offset in (8, 30, 80, 300)]

    core, near, shoulder, sky = sample(0, 80)
    assert core > near + 45 and near > shoulder + 20 and shoulder > sky + 8
    crescent = sample(125, 80)
    assert 0 < crescent[0] - crescent[-1] < (core - sky) / 3
    close = sample(0, 1.1)
    assert max(close) - min(close) <= 2
