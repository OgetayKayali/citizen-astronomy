"""Shared Windows CUDA bindings for blind tracking. No CUDA calls at import."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes as ct
from dataclasses import dataclass
import functools
import os
from pathlib import Path

import numpy as np


@dataclass
class DeviceMemory:
    live: int = 0
    peak: int = 0


_meter = ContextVar('tracking_memory', default=None)


@contextmanager
def measure_device_memory():
    """Count successful simultaneous cuMemAlloc payloads in this task."""
    meter = DeviceMemory()
    token = _meter.set(meter)
    try:
        yield meter
    finally:
        _meter.reset(token)


@functools.lru_cache(maxsize=8)
def compile_ptx(source, arch="compute_75"):
    root = os.environ.get('CUDA_PATH')
    if os.name != 'nt' or not root:
        raise RuntimeError("CUDA backend requires Windows with an installed CUDA Toolkit")
    folder = Path(root)/'bin'
    dlls = sorted(folder.glob('nvrtc64_*.dll'))
    if not dlls:
        raise RuntimeError("No NVRTC compiler in CUDA_PATH")
    with os.add_dll_directory(str(folder)):
        nv = ct.WinDLL(str(dlls[-1]))
        program = ct.c_void_p()
        if nv.nvrtcCreateProgram(ct.byref(program), source.encode(), b'tracking.cu', 0, None, None):
            raise RuntimeError("Cannot construct NVRTC program")
        try:
            opts = (ct.c_char_p * 1)(f"--gpu-architecture={arch}".encode("ascii"))
            size = ct.c_size_t()
            if nv.nvrtcCompileProgram(program, len(opts), opts):
                nv.nvrtcGetProgramLogSize(program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                nv.nvrtcGetProgramLog(program, log)
                raise RuntimeError(log.value.decode(errors='replace'))
            if nv.nvrtcGetPTXSize(program, ct.byref(size)) or not size.value:
                raise RuntimeError("Empty NVRTC output")
            ptx = ct.create_string_buffer(size.value)
            if nv.nvrtcGetPTX(program, ptx):
                raise RuntimeError("Failed to retrieve compiled PTX")
            return ptx.value
        finally:
            nv.nvrtcDestroyProgram(ct.byref(program))


def load_ptx(source, *, precompiled=None):
    """Use verified precompiled PTX when available so volunteers need only nvcuda.dll."""
    if precompiled is not None:
        return precompiled
    return compile_ptx(source)


class Driver:
    """Minimal private CUDA driver bindings; retain and restore the thread context."""
    def __init__(self, source, *, ptx=None):
        if os.name != 'nt':
            raise RuntimeError("CUDA backend requires Windows")
        self.ptx = load_ptx(source, precompiled=ptx) if (source or ptx is not None) else None
        self.meter = _meter.get()
        self.api = ct.WinDLL('nvcuda.dll')
        self.module = ct.c_void_p()
        self.device = ct.c_int()
        self.ptrs = []
        self.functions = {}

    def call(self, symbol, *args):
        code = getattr(self.api, 'cu'+symbol)(*args)
        if code:
            msg = ct.c_char_p()
            self.api.cuGetErrorString(code, ct.byref(msg))
            raise RuntimeError(f"CUDA {symbol} failed ({code}): {msg.value}")

    @contextmanager
    def active(self):
        context = ct.c_void_p()
        previous = ct.c_void_p()
        self.call('Init', 0)
        self.call('DeviceGet', ct.byref(self.device), 0)
        self.call('CtxGetCurrent', ct.byref(previous))
        self.call('DevicePrimaryCtxRetain', ct.byref(context), self.device)
        try:
            self.call('CtxSetCurrent', context)
            if self.ptx:
                self.call('ModuleLoadData', ct.byref(self.module), self.ptx)
            yield self
        finally:
            for ptr, size in reversed(self.ptrs):
                if self.api.cuMemFree_v2(ptr) == 0 and self.meter is not None:
                    self.meter.live -= size
            self.ptrs.clear()
            if self.module:
                self.api.cuModuleUnload(self.module)
                self.module = ct.c_void_p()
                self.functions.clear()
            self.api.cuCtxSetCurrent(previous)
            self.api.cuDevicePrimaryCtxRelease_v2(self.device)

    def alloc(self, size):
        ptr = ct.c_uint64()
        self.call('MemAlloc_v2', ct.byref(ptr), ct.c_size_t(int(size)))
        self.ptrs.append((ptr, int(size)))
        if self.meter is not None:
            self.meter.live += int(size)
            self.meter.peak = max(self.meter.peak, self.meter.live)
        return ptr

    def put(self, buf, arr):
        assert arr.flags.c_contiguous
        self.call('MemcpyHtoD_v2', buf, ct.c_void_p(arr.ctypes.data), ct.c_size_t(arr.nbytes))

    def get(self, arr, buf):
        assert arr.flags.c_contiguous
        self.call('MemcpyDtoH_v2', ct.c_void_p(arr.ctypes.data), buf, ct.c_size_t(arr.nbytes))

    def launch(self, name, size, *args):
        if name not in self.functions:
            p = ct.c_void_p()
            self.call('ModuleGetFunction', ct.byref(p), self.module, name.encode())
            self.functions[name] = p
        params = [(ct.c_int(int(x)) if isinstance(x, (int, np.integer)) else x) for x in args]
        pointers = (ct.c_void_p*len(params))(*(ct.addressof(a) for a in params))
        self.call('LaunchKernel', self.functions[name], (size+255)//256, 1, 1, 256, 1, 1,
                  0, None, pointers, None)


@contextmanager
def cuda_session():
    """Keep a primary context warm across a batch. Per-search buffers still free."""
    with Driver(None).active():
        yield
