"""Build every variant and record exactly how: build/builds.json."""
import concurrent.futures
import hashlib
import json
import pathlib
import shutil
import subprocess

from variants import BLOOD, BLOOD_VERSION, BUILD, ROOT, RUST, RUST_LLVM18, VARIANTS, build_command, run_build


def output(*argv):
    return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()


def toolchain_versions():
    """Fail early if the installed tools are not the pinned ones."""
    versions = {
        "blood": output(str(BLOOD), "--version"),
        "clang": output("clang", "--version").splitlines()[0],
        "rust": output("rustc", "+stable", "-vV"),
        "rust_llvm18": output("rustc", f"+{RUST_LLVM18}", "-vV"),
        "python": output("/usr/bin/python3", "-VV"),
    }
    if f"blood {BLOOD_VERSION} " not in versions["blood"]:
        raise SystemExit(f"need Blood {BLOOD_VERSION}, found {versions['blood']}")
    if f"release: {RUST}\n" not in versions["rust"]:
        raise SystemExit(f"need Rust {RUST} as 'stable', found {versions['rust']}")
    return versions


def tree_hash(folder, pattern):
    digest = hashlib.sha256()
    for path in sorted(pathlib.Path(folder).rglob(pattern)):
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def build(variant):
    kind, description, _ = VARIANTS[variant]
    if kind == "python":
        return variant, {"description": description, "sha256": tree_hash(ROOT / "python", "*.py")}
    built = run_build(variant, BUILD / variant)
    final = BUILD / variant / "mlbench"
    if built != final:
        shutil.copy2(built, final)
    argv, _, env, _ = build_command(variant, BUILD / variant)
    shown = {k: v for k, v in env.items() if k != "CARGO_TARGET_DIR"}
    argv = [a.replace(str(ROOT) + "/", "").replace(str(pathlib.Path.home()), "~") for a in argv]
    return variant, {
        "description": description,
        "command": " ".join(argv),
        "env": shown,
        "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
    }


def main():
    versions = toolchain_versions()
    blood = [v for v in VARIANTS if VARIANTS[v][0] == "blood"]
    others = [v for v in VARIANTS if VARIANTS[v][0] != "blood"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        # Blood builds share one cache, so they run one after another.
        blood_builds = pool.submit(lambda: [build(v) for v in blood])
        entries = dict([*pool.map(build, others), *blood_builds.result()])
    record = {"toolchains": versions, "variants": {v: entries[v] for v in VARIANTS}}
    (BUILD / "builds.json").write_text(json.dumps(record, indent=1) + "\n")
    for variant in VARIANTS:
        print(variant, entries[variant]["sha256"][:12], entries[variant]["description"])


if __name__ == "__main__":
    main()
