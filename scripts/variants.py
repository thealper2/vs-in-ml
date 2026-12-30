"""Build variants. See docs/methodology.md for why each one exists."""
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
BLOOD = pathlib.Path(os.environ.get("BLOOD", pathlib.Path.home() / ".blood/bin/blood"))
BLOOD_VERSION = "0.0.27"
RUST = "1.101.0"  # must be the "stable" toolchain; build.py checks it
RUST_LLVM18 = "1.81.0"
V3 = "-C target-cpu=x86-64-v3"

# id -> (language, description, settings)
VARIANTS = {
    "B0": ("blood", "Blood release (x86-64-v3)", {}),
    "R0": ("rust", "Rust release (x86-64-v3)", {"flags": V3}),
    "P0": ("python", "CPython", {}),
    "R1": ("rust", "Rust with overflow checks", {"flags": f"{V3} -C overflow-checks=yes"}),
    "R2": ("rust", "Rust on LLVM 18", {"flags": V3, "toolchain": RUST_LLVM18}),
    "R6": ("rust", "Rust, 64-byte aligned allocations", {"flags": V3, "features": "aligned-alloc"}),
    "R3": ("rust", "Rust, plain cargo build --release", {"flags": "", "units": "16"}),
    "B1": ("blood", "Blood, native CPU", {"env": {"BLOOD_CPU": "native"}}),
    "R4": ("rust", "Rust, native CPU", {"flags": "-C target-cpu=native"}),
    "B2": ("blood", "Blood, thin LTO", {"args": ["--lto", "thin"]}),
    "R5": ("rust", "Rust, thin LTO", {"flags": V3, "lto": "thin"}),
}
# Same binary as another variant: measures the noise between identical programs.
ALIASES = {"R0-again": "R0", "B0-again": "B0"}


def base(variant):
    return ALIASES.get(variant, variant)


def language(variant):
    return VARIANTS[base(variant)][0]


def command(variant):
    variant = base(variant)
    if language(variant) == "python":
        return ["/usr/bin/python3", str(ROOT / "python/main.py")]
    return [str(BUILD / variant / "mlbench")]


def build_command(variant, target_dir):
    """Return (argv, cwd, extra environment, path of the built executable)."""
    kind, _, opts = VARIANTS[variant]
    target_dir = pathlib.Path(target_dir)
    if kind == "blood":
        out = target_dir / "mlbench"
        argv = [str(BLOOD), "build", "--release", *opts.get("args", []), "-o", str(out)]
        return argv, ROOT / "blood", opts.get("env", {}), out
    env = {"RUSTFLAGS": opts["flags"], "CARGO_TARGET_DIR": str(target_dir / "target")}
    if "units" in opts:
        env["CARGO_PROFILE_RELEASE_CODEGEN_UNITS"] = opts["units"]
    if "lto" in opts:
        env["CARGO_PROFILE_RELEASE_LTO"] = opts["lto"]
    argv = ["cargo", f"+{opts.get("toolchain", "stable")}", "build", "--release", "--quiet", "--offline"]
    if "features" in opts:
        argv += ["--features", opts["features"]]
    return argv, ROOT / "rust", env, target_dir / "target/release/mlbench"


def run_build(variant, target_dir, extra_env=None):
    argv, cwd, env, out = build_command(variant, target_dir)
    pathlib.Path(target_dir).mkdir(parents=True, exist_ok=True)
    done = subprocess.run(argv, cwd=cwd, env={**os.environ, **env, **(extra_env or {})}, capture_output=True, text=True)
    if done.returncode or not out.exists():
        raise SystemExit(f"{variant}: build failed\n{done.stdout}{done.stderr}")
    return out
