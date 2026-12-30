"""Run a program pinned to one CPU, with optional hardware counters (Linux)."""
import ctypes
import json
import os
import struct
import time

BENCH_CPU = 4   # first thread of physical core 2
DRIVER_CPU = 12  # a different physical core

_libc = ctypes.CDLL(None, use_errno=True)
_PERF_EVENT_OPEN = 298  # x86-64 system call number
# name -> (perf type, config)
EVENTS = {
    "cycles": (0, 0),
    "instructions": (0, 1),
    "branch_misses": (0, 5),
    "l1d_misses": (3, 0 | (0 << 8) | (1 << 16)),
}
# disabled | inherit | exclude_kernel | exclude_hv | enable_on_exec
_FLAGS = 1 | 1 << 1 | 1 << 5 | 1 << 6 | 1 << 12


def _open_counter(pid, kind, config):
    attr = struct.pack("<IIQQQQQ", kind, 128, config, 0, 0, 3, _FLAGS).ljust(128, b"\0")
    fd = _libc.syscall(_PERF_EVENT_OPEN, attr, pid, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open failed")
    return fd


def _read_counter(fd):
    value, enabled, running = struct.unpack("<QQQ", os.read(fd, 24))
    os.close(fd)
    if running != enabled:
        raise RuntimeError("hardware counter was multiplexed")
    return value


def run(argv, counters=False):
    """Return (parsed JSON output, process measurements)."""
    out_read, out_write = os.pipe()
    go_read, go_write = os.pipe()
    start = time.perf_counter_ns()
    pid = os.fork()
    if pid == 0:
        try:
            os.sched_setaffinity(0, {BENCH_CPU})
            os.dup2(out_write, 1)
            os.close(go_write)
            os.read(go_read, 1)
            os.execv(argv[0], argv)
        finally:
            os._exit(127)
    os.close(out_write)
    os.close(go_read)
    fds = {name: _open_counter(pid, *event) for name, event in EVENTS.items()} if counters else {}
    os.close(go_write)
    with os.fdopen(out_read) as stream:
        text = stream.read()
    _, status, usage = os.wait4(pid, 0)
    end = time.perf_counter_ns()
    if status != 0:
        raise RuntimeError(f"exit status {status}: {' '.join(argv)}")
    process = {
        "process_wall_ns": end - start,
        "process_cpu_ns": round((usage.ru_utime + usage.ru_stime) * 1e9),
        "involuntary_switches": usage.ru_nivcsw,
        **{name: _read_counter(fd) for name, fd in fds.items()},
    }
    return json.loads(text), process
