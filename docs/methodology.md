# Methodology

The reasons behind each choice are in [implementation-plan.md](implementation-plan.md).

## Program interface

All three programs accept the same flags:

```
--algo NAME --inputs FILE,FILE --params NAME=VALUE,... --mode bench|verify|load --warmup N --reps N --inner N --out FILE
```

One **sample** is `inner` back-to-back kernel calls; reported times are divided by `inner`. Each program prints one JSON line. Kernels are never inlined into the timing loop, and inputs pass through `black_box`.

## What is measured, and how

| Metric | Source |
|---|---|
| Algorithm time | Monotonic clock inside the program |
| CPU time | `/proc/self/schedstat`, over all samples of a launch |
| Peak memory | `VmHWM` of the program. `wait4` is not used, because its value can include the driver's own memory |
| Algorithm memory | Peak of a full run minus peak of a load-only run |
| Instructions, cycles, cache misses | `perf_event_open`, user mode only, full run minus load-only run |
| Startup time | Process start to exit of a run that does nothing, seen by the driver |

## Protocol

- Programs are pinned to CPU 4; the driver is pinned to CPU 12, on another physical core.
- `inner` is calibrated per variant so that a sample lasts about 10 ms or more. For Rust and Blood on data larger than the 1 MiB L2 cache, the target is 50 ms. The preliminary phase A run did not do this yet.
- Primary Rust and Blood builds: 10 launches × 10 samples after 3 warm-up samples. Python: 5 launches × 2 samples after 1.
- When one call takes 50 ms or more, Rust and Blood take 3 samples after 1 warm-up. When a Python call takes a second or more, it skips the warm-up.
- `R6` (Rust with 64-byte aligned allocations) is measured everywhere, because memory alignment changed the matrix results.
- Other explanatory builds (R3, R4, R5, B1, B2): 5 launches, two sizes per algorithm.
- Configurations run in random order; variants of one configuration run back to back in random order.
- `R0-again` and `B0-again` are the same binaries as R0 and B0. Their differences give the noise floor.
- Python's garbage collector keeps its default settings.

## Rules for results

- `bench.py` refuses a build that has not passed `verify.py`, and compares every run's checksum with the verified one.
- Confidence intervals are 95% bootstrap intervals that resample whole launches.
- "Different" requires an interval that excludes 1 and a gap above the noise floor (95th percentile of the identical-binary differences).
- Outliers are never removed. Configurations above 5% variation are flagged. The plan's single rerun of flagged configurations was not done.
