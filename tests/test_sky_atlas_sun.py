from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, get_sun
from astropy.time import Time
from astropy.utils import iers
from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from photometry_app.core.sky_atlas_sun import Sun, daylight_rgb, lighting, solar_luminance
from photometry_app.ui import sky_atlas_sun as surface
from photometry_app.ui.main_window import _SkyAtlasViewWidget


@pytest.mark.parametrize("latitude,longitude,month,hour", [
    (41, -74, 12, 17), (-34, 151, 6, 20), (68, 25, 6, 23),
])
def test_atlas_sun_agrees_with_offline_astropy(latitude, longitude, month, hour):
    app = QApplication.instance() or QApplication([])
    view = _SkyAtlasViewWidget()
    when = datetime(2025, month, 5, hour, tzinfo=UTC)
    view.set_observer_context(latitude, longitude, 0, configured=True)
    view.set_observation_time(when)
    site = EarthLocation.from_geodetic(longitude*u.deg, latitude*u.deg)
    with iers.conf.set_temp("auto_download", False):
        horizon = get_sun(Time(when)).transform_to(AltAz(obstime=Time(when), location=site))
    az, alt = horizon.az.rad, horizon.alt.rad
    direction = (np.sin(az)*np.cos(alt), np.cos(az)*np.cos(alt), np.sin(alt))
    assert np.degrees(np.arccos(np.clip(np.dot(view._sun.direction, direction), -1, 1))) < .03
    assert 0.26 < view._sun.radius < .28
    view.close()


def test_solar_lighting_through_twilight():
    levels = [-18, -15, -12, -6, -5, -1, 0, 10, 60]
    flux = [solar_luminance(h) for h in levels]
    assert flux == sorted(flux) and flux[0] == 0
    # The Patat V-band measurement at 5 degrees depression is 11.84 mag/arcsec².
    assert solar_luminance(-5) == pytest.approx(108000*10**(-.4*11.84), rel=.001)
    ground = [lighting(h, 3, True).terrain_gain for h in (-25, -7, 0, 45)]
    assert all(max(night) < min(day) for night, day in zip(ground, ground[1:]))
    assert lighting(-25, 3, False).terrain_gain == (1, 1, 1)
    assert min(lighting(45, 3, True).terrain_gain) > 2
    rural, city = (lighting(-12, b, True) for b in (1,9))
    assert rural.night_fraction < city.night_fraction
    assert lighting(45, 9, True).night_fraction < .001
    assert lighting(45, 9, False).magnitude_loss == 0


def test_hmi_midnight_rollover_rejects_stale_data_and_keeps_spots(monkeypatch):
    now = datetime(2026, 1, 1, 0, 10, tzinfo=UTC)
    y,x = np.ogrid[-512:512,-512:512]
    img = np.where(x*x+y*y < 470**2, 160, 0).astype('uint8')
    img[450:470,550:570] = 20
    img[995:,10:110] = 200  # archive caption
    buf = BytesIO()
    Image.fromarray(img).save(buf,format='JPEG')
    name = "20251231_235838_1024_HMII.jpg"
    def read(url, limit):
        if url.endswith(name):
            return buf.getvalue()
        if url.endswith('/2025/12/31/'):
            return f'<a href="{name}">'.encode()
        return b'<a href="20260101_015838_1024_HMII.jpg">'
    monkeypatch.setattr(surface, '_read', read)
    stamp, disk = surface.fetch_observation(now)
    assert stamp == datetime(2025,12,31,23,58,38,tzinfo=UTC)
    assert disk.shape == (939,939)
    assert disk[410,514] < .5*disk[410,540]
    with pytest.raises(ValueError):
        surface.fetch_observation(now+timedelta(days=2))


def test_sdo_failure_switches_to_spotless_and_retries_only_when_due(monkeypatch):
    app = QApplication.instance() or QApplication([])
    feed = surface.SolarSurface(None)
    now = datetime.now(UTC)
    calls = []
    def offline(moment):
        calls.append(moment)
        raise OSError("offline")
    monkeypatch.setattr(surface,'fetch_observation',offline)
    feed.set_mode('spotless')
    feed.refresh(now)
    assert feed._future is None
    feed.set_mode('observed')
    feed.refresh(now)
    with pytest.raises(OSError):
        feed._future.result(timeout=3)
    feed._finish()
    assert feed.image(now,(255,255,255)) is None and 'unavailable' in feed.status(now)
    feed.refresh(now)
    assert len(calls) == 1 and feed._future is None
    feed.observation = (now, np.ones((4,4)))
    assert feed.usable(now) and not feed.usable(now-timedelta(days=2))
    feed.set_mode('spotless')
    assert not feed.usable(now)


def test_solar_exposure_reveals_spots_only_at_close_zoom():
    app = QApplication.instance() or QApplication([])
    now = datetime.now(UTC)
    feed = surface.SolarSurface(None)
    feed._retry = float("inf")
    observation = np.ones((128,128))
    observation[54:74,54:74] = .1
    feed.observation = now, observation
    renderer = surface.SolarRenderer()
    sun = Sun(0., 0., .266, (0., 0., 1.), 90.)
    sky = QColor(90, 137, 191)
    def render(field, atmosphere=True):
        frame = QImage(400, 200, QImage.Format.Format_RGB32)
        frame.fill(sky)
        scene = SimpleNamespace(viewport_rect=QRectF(frame.rect()), field_width_deg=field,
                                field_height_deg=field/2, camera_forward=sun.direction,
                                device_pixel_ratio=1., observation_time_utc=now,
                                equatorial_to_horizon_matrix=np.eye(3), show_ground=False)
        painter = QPainter(frame)
        renderer.disk(painter, scene, sun, feed, lambda v: (200+v[0],100-v[1]), atmosphere)
        painter.end()
        return frame
    for field in (90., 28., 12.):
        frame = render(field)
        assert frame.pixelColor(200,100).red() >= 250
        assert frame.pixelColor(200,115).red() > sky.red()
        assert render(field, atmosphere=False).pixelColor(200,115) == sky
    samples = [render(field).pixelColor(200,100).red() for field in (6.,4.,2.,1.2)]
    assert samples[0] == 255 and samples[-1] < 32
    assert all(a>b for a,b in zip(samples, samples[1:]))
    feed.set_mode('spotless')
    close = render(1.2)
    assert close.pixelColor(200,100).red() > 250
    assert close.pixelColor(280,100).red() < 235


def test_low_sun_warms_sunward_horizon_and_keeps_zenith_blue():
    alt = 4.
    solar_altitude = np.sin(np.radians(alt))
    directions = np.array([solar_altitude, solar_altitude, 1.])
    toward, away, zenith = daylight_rgb(directions, np.array([1., -1., solar_altitude]),
                                        alt, lighting(alt, 3, True)).astype(int)
    assert toward[0] > toward[1] > toward[2]
    assert toward[0]-toward[2] > 45
    assert toward[0] > away[0]+25
    assert zenith[2] > zenith[0]+25


def test_compact_glare_fades_as_solar_limb_crosses_ridge(monkeypatch):
    ridge = np.sin(np.radians(4.))
    monkeypatch.setattr(surface, "terrain_covers", lambda ray: ray[2] <= ridge)
    def visibility(alt):
        angle = np.radians(alt)
        sun = Sun(0., 0., .266, (np.cos(angle), 0., np.sin(angle)), alt)
        return surface._visible_disk_fraction(sun.direction, sun.altitude, sun.radius)
    assert visibility(3.7) == 0.
    assert .35 < visibility(4.) < .65
    assert visibility(4.3) == 1.
