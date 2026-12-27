"""Release gate. All archives are synthetic and all files are temporary."""
import errno
import io
import os
import time
from email.utils import formatdate
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from astropy.io import fits
from requests.exceptions import ConnectTimeout

from photometry_app.core import research_images as images
from photometry_app.core.research_cache import ArchiveCache
from photometry_app.core.research_storage import FreeSpaceLow, StorageLimits, TemporaryLimitReached
from photometry_app.core.research_diagnostics import diagnosis
from research_server import tess_fits

URL = "https://stereo-ssc.nascom.nasa.gov/pub/ins_data/secchi/L0/a/img/cor2/20261220/20261220_095330_d4c2A.fts"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(StorageLimits, "check_free", lambda *args: None)
    return ArchiveCache(tmp_path)


def response(data, status=200, **headers):
    result = MagicMock(status_code=status, headers=headers)
    result.__enter__.return_value = result
    result.iter_content.return_value = [data]
    result.raw = io.BytesIO(data)
    return result


def frame():
    f = io.BytesIO()
    fits.writeto(f, np.ones((100, 100), dtype="i2"))
    return f.getvalue()


def test_frame_reuse_guards_and_corruption(tmp_path, cache):
    session = Mock(archive_cache=cache)
    session.get.return_value = response(frame())
    first = images.download(URL, tmp_path/"one", session)
    shapes = []
    assert images.download(URL, tmp_path/"two", session, on_shape=shapes.append) == first
    assert shapes == [(100, 100)]
    for exc in (TemporaryLimitReached(), FreeSpaceLow(), OSError(errno.ENOSPC, "full")):
        with pytest.raises(type(exc)):
            images.download(URL, tmp_path/"blocked", session, before_write=Mock(side_effect=exc))
        assert not (tmp_path/"blocked").exists()
    with pytest.raises(ValueError):
        images.download(URL, tmp_path/"incompatible", session, on_shape=Mock(side_effect=ValueError))
    assert session.get.call_count == 1
    path = cache._path(URL)
    path.write_bytes(bytes(path.stat().st_size))
    assert images.download(URL, tmp_path/"replacement", session) == first
    assert session.get.call_count == 2
    assert cache.read_bytes(URL, len(frame())) == frame()


def test_expiry_budget_disable_cleanup_and_interruption(cache, tmp_path):
    cache.budget = 70
    cache.put_bytes("a", b"abc")
    old = time.time()-60
    os.utime(cache._path("a"), (old, old))
    cache.put_bytes("b", b"abc")
    cache.put_bytes("c", b"abc")
    assert not cache._path("a").exists()
    assert cache.prune()[0] == 70
    os.utime(cache._path("b"), (0, 0))
    assert cache.read_bytes("b", 3) is None
    assert cache.prune() == (35, 35)
    disabled = ArchiveCache(tmp_path, StorageLimits(cache=0))
    assert disabled.read_bytes("c", 3) is None
    disabled.put_bytes("d", b"d")
    assert not cache._path("d").exists()
    with patch("os.replace", side_effect=PermissionError):
        cache.put_bytes("e", b"x")
    assert not cache._path("e").exists()
    personal = cache.root/"notes.txt"
    personal.write_bytes(b"precious")
    assert cache.prune(clear=True)[0] == 0
    assert personal.read_bytes() == b"precious" and not list(cache.root.glob("*.part"))


def test_low_space_disables_optional_cache(tmp_path):
    with patch.object(StorageLimits, "check_free", side_effect=FreeSpaceLow):
        cache = ArchiveCache(tmp_path)
        cache.put_bytes("a", b"a")
        assert cache.read_bytes("a", 1) is None


@pytest.mark.parametrize("payload,declared", [(b"<html>error</html>", 18), (frame(), 999999), (frame()[:100], 100)],
                         ids=["html", "bad-length", "truncated"])
def test_bad_payload_never_persists(cache, tmp_path, payload, declared):
    session = Mock(archive_cache=cache)
    session.get.return_value = response(payload, **{"Content-Length": str(declared)})
    with patch.object(images.time, "sleep"), pytest.raises(images.InvalidArchiveImage):
        images.download(URL, tmp_path/"frame", session)
    assert not (tmp_path/"frame").exists() and not cache._path(URL).exists()


@pytest.mark.parametrize("failure,calls", [
    (images.ImageArchiveError(403), 1), (images.ImageArchiveError(404), 1),
    (images.ImageArchiveError(429, "120"), 1), (images.ImageArchiveError(503, "12"), 5),
    (ConnectTimeout(), 5), (MemoryError(), 1), (InterruptedError(), 1),
])
def test_bounded_retry_policy(tmp_path, failure, calls):
    session = Mock()
    session.get.side_effect = failure
    with patch.object(images.time, "sleep") as sleep, pytest.raises(type(failure)):
        images.download(URL, tmp_path/"frame", session)
    assert session.get.call_count == calls and sleep.call_count == calls-1
    if getattr(failure, "status", None) == 503:
        assert all(call.args[0] >= 12 for call in sleep.call_args_list)


def test_capacity_rounds_down_and_keeps_reserve(tmp_path):
    from photometry_app.core import research_cpu
    free = Mock(free=2_000_000_000 + (400 << 20))
    with patch.object(research_cpu.shutil, "disk_usage", return_value=free), \
            patch.object(research_cpu, "available_memory", side_effect=[None, 4097 << 20]):
        assert research_cpu.claim_capacity(tmp_path, StorageLimits(), 1537, []) == dict(
            ram=None, temporary=384, vram=1536, avoid=[])
        free.free = 50_000_000_000
        assert research_cpu.claim_capacity(tmp_path, StorageLimits(temporary=1), 0, []) == dict(
            ram=4096, temporary=896, vram=0, avoid=[])


def test_cache_busy_writer_does_not_block_analysis(cache):
    with cache._writer():
        cache.put_bytes("busy", b"abc")
        assert cache.read_bytes("busy", 3) is None
    cache.put_bytes("busy", b"abc")
    assert cache.read_bytes("busy", 3) == b"abc"


def test_retry_date_and_sanitized_local_failures():
    with patch.object(images.time, "time", return_value=100):
        assert 60 <= images.retry_seconds(formatdate(160, usegmt=True)) <= 61
    assert images.retry_seconds("garbage") == 0
    for name, code in [("GpuUnavailable", "gpu"), ("MemoryError", "memory"),
                       ("TemporaryLimitReached", "storage"), ("WorkerExit", "worker_exit")]:
        event = diagnosis(dict(error=name, path="secret"), "Computing", 42, 1)
        assert event["code"] == code and "secret" not in str(event)


def cube(data, start, etag):
    return response(data, 206, ETag=etag, **{"Content-Range": f"bytes {start}-{start+len(data)-1}/100"})


def test_cube_rechecks_header_and_pins_exact_version(cache):
    session = Mock(archive_cache=cache)
    session.get.side_effect = [cube(b"ab", 0, '"one"'), cube(b"cd", 2, '"one"'),
                               cube(b"ab", 0, '"one"'), cube(b"ef", 4, '"two"')]
    for _ in range(2):
        reader = tess_fits._ByteRangeReader("https://test.invalid/cube", session=session)
        assert reader.read_range(0, 2) == b"ab"
        assert reader.read_range(2, 2) == b"cd"
    assert session.get.call_count == 3
    assert session.get.call_args_list[1].kwargs["headers"]["If-Match"] == '"one"'
    with pytest.raises(tess_fits.ArchiveRangeError):
        reader.read_range(4, 2)


def test_cube_throttle_cancels_queued_ranges(cache):
    session = Mock(archive_cache=cache, retry_seconds=images.retry_seconds)
    session.get.return_value = response(b"", 429, **{"Retry-After": "360"})
    reader = tess_fits._ByteRangeReader("https://test.invalid/cube", session=session)
    for i in range(4):
        with pytest.raises(tess_fits.ArchiveResponseError) as exc:
            reader.read_range(i, 1)
        assert exc.value.retry_after == 360
    assert session.get.call_count == 1
