"""Local CPU limits for the Research Network panel and its isolated worker."""
import ctypes as ct
import os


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


def frame_workers():
    """Recheck the child's current affinity and RAM before each parallel image stage."""
    count = available_cpus()
    if os.name == "nt":
        # MEMORYSTATUSEX contains two DWORDs followed by seven DWORDLONGs.
        class Memory(ct.Structure):
            _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32),
                        ("total", ct.c_uint64), ("available", ct.c_uint64),
                        ("rest", ct.c_uint64 * 5)]

        memory = Memory()
        memory.length = ct.sizeof(memory)
        if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(memory)):
            # Leave 1 GiB for the stack and other apps. Allow 512 MiB of
            # temporary arrays per concurrent full-quadrant detection.
            return min(count, max(1, (memory.available - 2**30) // (512 * 2**20)))
    return min(count, 3, int(os.getenv("CAST_WORKER_CORES", count)))
