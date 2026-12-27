"""Local CPU limits for the Research Network panel and its isolated worker."""
import ctypes as ct
import os
import shutil

from photometry_app.core.research_storage import GB


def available_cpus():
    """Count logical CPUs this process is allowed to use, including affinity restrictions."""
    total = os.cpu_count() or 1
    if os.name == "nt":
        mask, system = ct.c_size_t(), ct.c_size_t()
        if ct.windll.kernel32.GetProcessAffinityMask(
                ct.c_void_p(-1), ct.byref(mask), ct.byref(system)) and mask.value:
            return min(total, mask.value.bit_count())
        return min(total, ct.sizeof(mask) * 8)
    if hasattr(os, "sched_getaffinity"):
        return max(1, min(total, len(os.sched_getaffinity(0))))
    return total


def preset_limits(count):
    return max(1, count // 8), max(1, count // 2), count


def available_memory():
    """Available physical bytes, or unknown when the OS does not expose them."""
    if os.name == "nt":
        # MEMORYSTATUSEX contains two DWORDs followed by seven DWORDLONGs.
        class Memory(ct.Structure):
            _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32),
                        ("total", ct.c_uint64), ("available", ct.c_uint64),
                        ("rest", ct.c_uint64 * 5)]

        memory = Memory()
        memory.length = ct.sizeof(memory)
        if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(memory)):
            return memory.available
    else:
        try:
            with open("/proc/meminfo", encoding="ascii") as source:
                for line in source:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        try:
            import psutil
            return psutil.virtual_memory().available
        except (ImportError, OSError, NotImplementedError):
            pass
    return None


def claim_capacity(folder, limits, vram, avoid):
    def bucket(mib):
        return max(0, min(1048576, int(mib) // 128 * 128))

    space = shutil.disk_usage(folder).free - limits.reserve * GB
    ram = available_memory()
    return dict(ram=None if ram is None else bucket(ram >> 20),
                temporary=bucket(min(space, limits.temporary * GB) >> 20),
                vram=bucket(vram), avoid=list(avoid)[-16:])


def frame_workers():
    """Recheck the child's current affinity and RAM before each parallel image stage."""
    count = available_cpus()
    memory = available_memory() if os.name == "nt" else None
    if memory is not None:
        # Leave 1 GiB for the stack and other apps and 512 MiB per concurrent frame.
        return min(count, max(1, (memory - 2**30) // (512 * 2**20)))
    return min(count, 3, int(os.getenv("CAST_WORKER_CORES", count)))
