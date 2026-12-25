"""Keep one active calculation and a bounded pair of neighboring time windows."""
from concurrent.futures import ThreadPoolExecutor
import logging
from time import monotonic

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from photometry_app.core.sky_atlas_ephemeris import END, START, PlanetEphemeris
from .planet_surfaces import maps, saturn


def _sample(provider, utc, site, moons):
    window = provider.sample(utc, site, moons=moons)
    maps.warm_maps(body.name for body in window.bodies)
    saturn.ring_profile()
    return window


class BodySampler(QObject):
    ready = Signal()

    def __init__(self, parent=None, provider=None, *, comets=()):
        super().__init__(parent)
        self._provider = provider or PlanetEphemeris(comets=comets)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="atlas-planets")
        self._timer = QTimer(self)
        self._timer.setInterval(12)
        self._timer.timeout.connect(self._collect)
        self._windows = []
        self._active = None
        self._failure = None
        self._retry_after = 0.
        self._last_key = None
        self._last_states = {}
        self.pending = False
        self.failed = False
        self._closed = False
        if parent is not None:
            parent.destroyed.connect(self.shutdown)

    @Slot()
    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        # QObject destruction can run after Python stops accepting new jobs.
        # Keep active kernel mappings open until the reader has finished.
        provider = self._provider
        if self._active is None:
            provider.close()
        else:
            self._active.add_done_callback(lambda _: provider.close())
        self._pool.shutdown(wait=False)
        self._windows.clear()
        self._last_states = {}

    @Slot()
    def _collect(self):
        if self._closed or self._active is None or not self._active.done():
            return
        self._timer.stop()
        future, self._active = self._active, None
        try:
            window = future.result()
        except Exception:
            logging.getLogger(__name__).exception("Unable to evaluate the atlas ephemeris")
            self._failure = self._request_key
            self._retry_after = monotonic() + 10
        else:
            self._windows = [(self._request_key, window), *self._windows[:1]]
            self._failure = None
        # The receiver asks again using the latest UTC/site. A stale job
        # can warm the cache but cannot install its old positions.
        self.ready.emit()

    def _start(self, utc, key):
        if self._active is not None or self._closed:
            return
        if self._failure == key and monotonic() < self._retry_after:
            return
        self._request_key = key
        self._active = self._pool.submit(_sample, self._provider, utc, key[0], key[2])
        self._timer.start()

    def states(self, utc, site, rate=0., *, moons=True):
        self.pending = False
        self.failed = False
        if self._closed:
            return {}
        timestamp = utc.timestamp()
        covered = START <= timestamp < END
        key = (site, covered, bool(moons and covered))
        if self._last_key == (utc, key):
            return self._last_states
        planets_only = None
        for saved_key, window in self._windows:
            if saved_key[:2] != key[:2]:
                continue
            if window.start <= timestamp <= window.end:
                if key[2] and not saved_key[2]:
                    planets_only = window
                    continue
                self._last_states = window.at(utc)
                self._last_key = (utc, key)
                if rate:
                    edge = window.end if rate > 0 else window.start
                    if abs(timestamp - edge) < 9000 and START + 1 < edge < END - 1:
                        next_time = utc.fromtimestamp(edge + (4200 if rate > 0 else -4200), utc.tzinfo)
                        if not any(k == key and w.start <= next_time.timestamp() <= w.end
                                   for k, w in self._windows):
                            self._start(next_time, key)
                return self._last_states
        self._start(utc, key)
        self.failed = self._failure == key and monotonic() < self._retry_after
        self.pending = not self.failed
        # Preserve the planets during a zoom while the satellites load. Never
        # reuse the previous site's directions or extrapolate to a new time.
        return planets_only.at(utc) if planets_only is not None else {}
