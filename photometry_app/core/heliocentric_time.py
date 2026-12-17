"""Heliocentric UTC dates for literature periods. An unknown observing site defaults to the geocenter."""
from dataclasses import dataclass
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers


@dataclass(frozen=True)
class HeliocentricEpoch:
    hjd: float
    ra_deg: float
    dec_deg: float

    def _delay(self, utc, location):
        site = location if location is not None else EarthLocation.from_geocentric(0., 0., 0., unit=u.m)
        target = SkyCoord(self.ra_deg, self.dec_deg, unit="deg")
        with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
            return utc.light_travel_time(target, location=site, kind="heliocentric", ephemeris="builtin")

    def observation_dates(self, dates, location=None):
        utc = Time(dates, scale="utc")
        return (utc + self._delay(utc, location)).utc.jd

    def observer_times(self, hjds, location=None):
        heliocentric = Time(hjds, format="jd", scale="utc")
        estimate = heliocentric
        for _ in range(3):
            estimate = heliocentric - self._delay(estimate, location)
        return estimate.utc
