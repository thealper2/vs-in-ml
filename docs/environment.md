# Environment

Inspected 2026-12-30. Everything here was read from the machine, except where marked *(docs)*.

## Hardware

| Item | Value |
|---|---|
| CPU | AMD Ryzen 7 260 (family 25, model 117), x86-64 |
| Cores / threads | 8 physical / 16 logical, one socket, one NUMA node |
| L1d / L1i | 32 KiB each per core (256 KiB total each) |
| L2 | 1 MiB per core (8 MiB total) |
| L3 | 16 MiB shared |
| RAM | 14 GiB visible to WSL (`.wslconfig` sets 16 GB), 4 GiB swap |
| SIMD | SSE to SSE4.2, AVX, AVX2, FMA, AVX-512 (F, DQ, BW, VL, IFMA, VBMI, VBMI2, VNNI, BF16, BITALG, VPOPCNTDQ) |
| CPU frequency | Not visible: WSL2 exposes no `cpufreq`. TSC runs at about 3.79 GHz (BogoMIPS / 2) |

## Operating system

| Item | Value |
|---|---|
| Host | Windows with WSL2 (Hyper-V virtual machine) |
| Guest | Ubuntu 24.04.5 LTS, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Clock source | `tsc` |
| Hardware counters | Available to normal users (`perf_event_paranoid` = 2). `blood profile` read instructions, cycles, branch and L1d misses; LLC misses were not available |

## Toolchains

| Tool | Version | Notes |
|---|---|---|
| Blood | 0.0.27 (`#b574eb11`) | `~/.blood/bin`, **not on `PATH`** |
| Blood backend | System Clang/LLVM **18.1.3** | Blood emits LLVM IR and calls Clang |
| rustc / cargo | 1.101.0 (4fe83d837, 2026-12-22) | Bundled LLVM **23.1.8** |
| Python | CPython 3.12.3, Ubuntu build, GCC 13.3, `-O2` | No JIT, standard GIL build |
| GCC / LLD | 13.3 / present | |
| `perf`, `hyperfine`, `valgrind` | Not installed | Not needed by the plan |
| NumPy / Matplotlib | Not in system Python; 2.3.5 / 3.10.7 in `~/venv` (Python 3.12.3) | For plots and the optional NumPy track only |
| BLAS / LAPACK | Reference 3.12.0 | Unused by the primary benchmark |

## Blood build configuration

Read from `blood build --help`, `blood guide perf` and the emitted IR directory.

- `blood build` **is already the release build**. The default, `--release` and `--opt 3` produced byte-identical executables. `--dev` is different.
- Release passes `-O3 -march=x86-64-v3 -ffp-contract=off` to Clang.
- `BLOOD_CPU=native|generic|<name>` changes the target CPU. `--lto thin|full` and `--pgo` exist.
- Integer overflow checks and bounds checks **stay on in release**. `@overflow(wrap)` turns overflow checks off per function. No documented flag turns bounds checks off.
- `blood test` caches passing verdicts, so a "pass" may not mean the test ran again.

## Blood capabilities checked by running code

| Need | Status |
|---|---|
| `f64` arithmetic, slices, `mut` slice outputs | Works |
| `sqrt`, `exp`, `ln`, `fma` | In `std.f64`. `exp` is Blood's own code, not glibc's |
| Read a binary file and decode little-endian `f64` | Works (`std.sys.Fs.read`, `std.bytes.load_u64_le`, `std.f64.from_bits`) |
| Command-line arguments, monotonic clock, `black_box` | `std.os.args`, `std.perf.now_ns`, `x.black_box()` |
| Recursion over a `Vec` of tree nodes | Works |
| Sorting indices by an `f64` key | Works with an explicit comparator; there is no `f64.total_cmp` |
| Explicit SIMD | `std.simd.f64x4` is in the API list; not run yet |
| Single-threaded by default | Observed 1 thread |

## Blood limitations that matter here

- Early pre-alpha, with no backward compatibility before 1.0 *(docs)*. The version must be pinned.
- The ownership checker "still accepts some unsafe programs" *(docs, SECURITY.md)*. Compiling is not proof of memory safety.
- No matrix or linear algebra type was found in the standard library. Matrices will be flat `Vec<f64>`.
- No operator overloading for arithmetic, no `Vec.iter()`, no associated types, no trait objects *(docs)*.
- Closures that capture variables cannot be stored *(docs)*.
- Literals often need a type annotation or suffix *(docs)*.
