"""Local NVIDIA CUDA GPU detection and desktop pacing for Research Network tasks."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import functools
import os

import numpy as np

MIN_COMPUTE = (6, 1)
MIN_FREE_VRAM_MB = 1536
_ATTR_MAJOR = 75
_ATTR_MINOR = 76


@dataclass(frozen=True)
class GpuCapability:
    available: bool
    name: str = ""
    compute_major: int = 0
    compute_minor: int = 0
    total_vram_mb: int = 0
    free_vram_mb: int = 0
    arch: str = ""
    reason: str = ""

    @property
    def summary(self) -> str:
        if not self.available:
            return self.reason or "No compatible NVIDIA CUDA GPU detected"
        return f"{self.name} ({self.total_vram_mb / 1024:.1f} GB VRAM · {self.arch})"


def gpu_pace_for_priority(gpu_priority: int) -> tuple[int, float]:
    """Return (batch_divisor, pause_seconds) to keep display GPUs responsive."""
    if gpu_priority <= 0:
        return 4, 0.015
    if gpu_priority == 1:
        return 2, 0.005
    return 1, 0.0


def _self_test_cuda() -> None:
    from photometry_app.core import nea_tracking_v3 as engine

    rng = np.random.default_rng(17)
    cube = rng.normal(0.0, 1.0, size=(4, 24, 24)).astype(np.float32)
    yy, xx = np.mgrid[:24, :24]
    times = np.array([0.0, 30.0, 60.0, 90.0])
    vx, vy = 1.0 / 30.0, 0.0
    for i, t in enumerate(times - 45.0):
        cube[i] += 12.0 * np.exp(-0.5 * ((xx - (12.0 + vx * t)) ** 2 + (yy - 12.0) ** 2) / 1.1 ** 2)
    vel = np.array([[vx, vy], [-vx, 0.0], [0.0, vx]], dtype=float)
    gpu_res = engine.search(cube, times, vel, fwhm=2.5, threshold=4.0, backend="cuda", max_candidates=5)
    cpu_res = engine.search(cube, times, vel, fwhm=2.5, threshold=4.0, backend="cpu", max_candidates=5)
    if gpu_res["backend"] != "cuda" or not gpu_res["candidates"] or not cpu_res["candidates"]:
        raise RuntimeError("CUDA self-test failed to recover synthetic mover")
    if abs(gpu_res["candidates"][0]["score"] - cpu_res["candidates"][0]["score"]) > 0.05:
        raise RuntimeError("CUDA self-test diverged from CPU reference")


def probe_gpu(*, min_free_vram_mb: int = MIN_FREE_VRAM_MB, self_test: bool = True) -> GpuCapability:
    """Detect a usable Windows NVIDIA CUDA GPU without requiring the CUDA Toolkit."""
    if os.name != "nt":
        return GpuCapability(False, reason="CUDA worker currently supports Windows with an NVIDIA GPU")
    try:
        api = ct.WinDLL("nvcuda.dll")
    except OSError:
        return GpuCapability(False, reason="No NVIDIA CUDA driver found")

    def check(symbol, *args):
        code = getattr(api, "cu" + symbol)(*args)
        if code:
            raise RuntimeError(f"CUDA {symbol} error {code}")

    ctx = ct.c_void_p()
    prev = ct.c_void_p()
    dev = ct.c_int()
    retained = False
    try:
        check("Init", 0)
        count = ct.c_int()
        check("DeviceGetCount", ct.byref(count))
        if count.value < 1:
            return GpuCapability(False, reason="No NVIDIA GPU detected")
        check("DeviceGet", ct.byref(dev), 0)
        buf = ct.create_string_buffer(128)
        check("DeviceGetName", buf, len(buf), dev)
        name = buf.value.decode("utf-8", errors="replace").strip() or "NVIDIA GPU"
        major, minor = ct.c_int(), ct.c_int()
        check("DeviceGetAttribute", ct.byref(major), _ATTR_MAJOR, dev)
        check("DeviceGetAttribute", ct.byref(minor), _ATTR_MINOR, dev)
        arch = f"sm_{major.value}{minor.value}"
        if (major.value, minor.value) < MIN_COMPUTE:
            return GpuCapability(
                False, name=name, compute_major=major.value, compute_minor=minor.value, arch=arch,
                reason=f"{name} ({arch}) is older than required compute capability {MIN_COMPUTE[0]}.{MIN_COMPUTE[1]}",
            )
        check("CtxGetCurrent", ct.byref(prev))
        check("DevicePrimaryCtxRetain", ct.byref(ctx), dev)
        retained = True
        check("CtxSetCurrent", ctx)
        free_b, total_b = ct.c_size_t(), ct.c_size_t()
        check("MemGetInfo_v2", ct.byref(free_b), ct.byref(total_b))
        free_mb = int(free_b.value // (1024 * 1024))
        total_mb = int(total_b.value // (1024 * 1024))
    except (OSError, RuntimeError, AttributeError) as exc:
        return GpuCapability(False, reason=f"CUDA unavailable ({exc})")
    finally:
        if retained:
            try:
                api.cuCtxSetCurrent(prev)
                api.cuDevicePrimaryCtxRelease_v2(dev)
            except Exception:
                pass

    if free_mb < min_free_vram_mb:
        return GpuCapability(
            False, name=name, compute_major=major.value, compute_minor=minor.value,
            total_vram_mb=total_mb, free_vram_mb=free_mb, arch=arch,
            reason=f"{name} has {free_mb} MiB free VRAM ({min_free_vram_mb} MiB required)",
        )
    if self_test:
        try:
            _self_test_cuda()
        except Exception as exc:
            return GpuCapability(
                False, name=name, compute_major=major.value, compute_minor=minor.value,
                total_vram_mb=total_mb, free_vram_mb=free_mb, arch=arch,
                reason=f"CUDA self-test failed ({type(exc).__name__})",
            )
    return GpuCapability(
        True, name=name, compute_major=major.value, compute_minor=minor.value,
        total_vram_mb=total_mb, free_vram_mb=free_mb, arch=arch,
    )


@functools.lru_cache(maxsize=1)
def cached_gpu_capability() -> GpuCapability:
    return probe_gpu()
