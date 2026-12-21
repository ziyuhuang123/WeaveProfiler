"""Building and addressing the runtime injector for a disassembled-binary frontend.

Responsible for: compiling the recorder against the NVBit core, the identity of the
cached shared object, and the per-run environment that binds one instrumented run to its
plan, its allocation descriptor and its manifest.
Not responsible for: where probes go (the frontend), or reading the manifests back (the
device backend).
"""

import hashlib
import os
import re
import secrets
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from weaveprof.backends.runtimes.cuda import sass_nvbit as recorder
from weaveprof.engine.formats.feedback import Problem, Rejected
from weaveprof.engine.formats.vocab import Action, Check
from weaveprof.engine.frontends import base as fb

NVBIT_ENV = "WEAVEPROF_NVBIT_DIR"
CONSTANTS_ENV, PLAN_ENV = "WP_SASS_CONSTANTS", "WP_SASS_PLAN"
RUNTIME_ENV, ALLOC_ENV = "WP_SASS_RUNTIME", "WP_SASS_ALLOC"
RUN_ID_ENV, PLAN_DIGEST_ENV, TOOL_SHA_ENV = (
    "WP_SASS_RUN_ID", "WP_SASS_PLAN_DIGEST", "WP_SASS_TOOL_SHA256",
)
FUNC_DIGEST_ENV, EXPECTED_SM_ENV = "WP_SASS_FUNC_DIGEST", "WP_SASS_EXPECTED_SM"
PLAN_FILE, TOOL_SO = ".wp_sass_plan.tsv", ".wp_nvbit_tool.so"
_RUNTIME_PREFIX = ".wp_sass_runtime"
_ALLOC_PREFIX = ".wp_sass_alloc"
# The flags of all three build steps. The cache key covers every one of them, so a changed
# host `-cloning=no` or link line is a different tool, never a hit on the old object.
_DEV_FLAGS = ("-O3", "-Xptxas", "-astoolspatch", "--keep-device-functions", "-Xcompiler", "-fPIC")
_HOST_FLAGS = ("-O3", "-Xptxas", "-cloning=no", "-Xcompiler", "-fPIC")
_LINK_FLAGS = ("-O3", "-shared", "-Xcompiler", "-fPIC")
_LINK_LIBS = ("-lnvbit", "-lcuda")


def _prob(what: str, where: str, chk: Check = Check.ENVIRONMENT) -> Rejected:
    return Rejected([Problem(check=chk, what=what, where=where, action=Action.NONE, who="user")],
                    "Check the NVBit directory, the compiler and the declared architecture.")


def target_sm(arch: str | None, env: Mapping[str, str]) -> str:
    """The exact SM number to build for: the declared arch, else the visible device."""
    if m := re.match(r"^sm_(\d+)", arch or ""):
        return m.group(1)
    smi_env = dict(os.environ) | {k: env[k] for k in ("CUDA_VISIBLE_DEVICES",) if k in env}
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, env=smi_env,
        )
        rows = [ln.strip() for ln in done.stdout.splitlines() if "." in ln]
        vis = smi_env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        idx = int(vis) if vis.isdigit() and int(vis) < len(rows) else 0
        cand = rows[idx].replace(".", "") if rows else ""
        if done.returncode == 0 and cand.isdigit():
            return cand
    except (OSError, subprocess.SubprocessError):
        pass
    raise _prob("cannot determine the target SM architecture from the .sass header or the GPU",
                NVBIT_ENV)


def _host_cxx() -> str | None:
    found = shutil.which("g++") or shutil.which("c++")
    return str(Path(found).resolve()) if found else None


def _raw_plan_digest(path: Path) -> str:
    try:
        raw = path.read_bytes()
    except OSError as err:
        raise _prob(f"cannot read the exact injection plan bytes: {path}", PLAN_ENV) from err
    rows = raw.split(b"\n")
    if rows[-1] == b"":
        rows.pop()
    if not raw or b"\r" in raw or any(not row for row in rows):
        raise _prob("the injection plan contains a CR byte or an empty line", PLAN_ENV)
    return hashlib.sha256(raw).hexdigest()


def _cache_key(src: str, sm: str, core: Path, flags: tuple[str, ...]) -> str:
    """Hash the complete toolchain identity and every recursively included header."""
    digest = hashlib.sha256()
    digest.update(src.encode("utf-8"))
    digest.update(b"\0-DWP_NVBIT_DEVICE\0")
    digest.update(f"\0{sm}\0{flags!r}\0{_HOST_FLAGS!r}\0{_LINK_FLAGS!r}\0{_LINK_LIBS!r}\0".encode())
    for path in (core / "libnvbit.a", *sorted(core.rglob("*.h"))):
        digest.update(path.relative_to(core).as_posix().encode("utf-8"))
        digest.update(path.read_bytes() if path.is_file() else b"missing")
    for found in (shutil.which("nvcc"), _host_cxx()):
        if not found:
            continue
        resolved = str(Path(found).resolve())
        digest.update(resolved.encode("utf-8"))
        try:
            ver = subprocess.run(
                [resolved, "--version"], capture_output=True, text=True, timeout=30
            )
            digest.update((ver.stdout + ver.stderr).encode("utf-8"))
        except (OSError, subprocess.SubprocessError):
            digest.update(b"no-compiler-version")
    return digest.hexdigest()[:16]


def build(
    nvbit_dir: Path, copy_dir: Path, arch: str | None, env: Mapping[str, str]
) -> tuple[Path, str]:
    """Compile the recorder once per identity and place it in the copy; return (path, sha256)."""
    core = nvbit_dir / "core"
    if not core.is_dir():
        raise _prob(f"NVBit core directory not found at {core}", NVBIT_ENV)
    sm = target_sm(arch, env)
    src = recorder.source()
    gc = f"--generate-code=arch=compute_{sm},code=[compute_{sm},sm_{sm}]"
    flags = (*_DEV_FLAGS, gc)
    cache = copy_dir.parent / "lib"
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"wp_nvbit_sm{sm}_{_cache_key(src, sm, core, flags)}.so"
    if not so.is_file():
        tag = f"{os.getpid()}_{secrets.token_hex(4)}"
        src_p, inj_o = cache / f"wp_nvbit_{tag}.cu", cache / f"inj_{tag}.o"
        host_o, so_tmp = cache / f"host_{tag}.o", cache / f"wp_nvbit_{tag}.so"
        try:
            src_p.write_text(src, encoding="utf-8")
            cxx = _host_cxx()
            ccbin = ["-ccbin", cxx] if cxx else []
            for cmd in (
                ["nvcc", "-c", "-DWP_NVBIT_DEVICE", *ccbin, *flags,
                 str(src_p), "-o", str(inj_o)],
                ["nvcc", "-c", *ccbin, *_HOST_FLAGS, gc, f"-I{core}",
                 str(src_p), "-o", str(host_o)],
                ["nvcc", *ccbin, *_LINK_FLAGS, gc, str(inj_o), str(host_o),
                 f"-L{core}", *_LINK_LIBS, "-o", str(so_tmp)],
            ):
                try:
                    res = subprocess.run(cmd, capture_output=True, text=True)
                except (OSError, subprocess.SubprocessError) as err:
                    raise _prob(f"nvcc failed ({err})", NVBIT_ENV) from err
                if res.returncode != 0:
                    raise _prob(f"NVBit build failed ({res.returncode}): {res.stderr[-800:]}",
                                NVBIT_ENV)
            os.replace(so_tmp, so)
        finally:
            for tmp in (src_p, inj_o, host_o, so_tmp):
                tmp.unlink(missing_ok=True)
    dest = copy_dir / TOOL_SO
    tmp_dest = copy_dir / f".wp_tool_{os.getpid()}_{secrets.token_hex(4)}.tmp"
    shutil.copy2(so, tmp_dest)
    os.replace(tmp_dest, dest)
    return dest, "sha256:" + hashlib.sha256(dest.read_bytes()).hexdigest()


def runtime_env(
    plan: fb.InjectionPlan, copy_dir: Path, constants: fb.RecorderConstants,
    env: Mapping[str, str], arch: str | None, identity: tuple[str, str, int, str],
) -> dict[str, str]:
    """A fresh run identity and the addresses the injector and the helper share.

    Earlier runs' manifests are deliberately left in place: the timed runs' evidence that
    they injected the same plan is exactly what the recording run's manifest cannot prove.
    """
    nvbit_raw = (env.get(NVBIT_ENV) or os.environ.get(NVBIT_ENV) or "").strip()
    if not nvbit_raw:
        raise _prob(f"{NVBIT_ENV} is required to profile .sass inputs", NVBIT_ENV)
    plan_digest, func_digest, sm, _ = identity
    if _raw_plan_digest(copy_dir / PLAN_FILE) != plan_digest:
        raise _prob("the injection plan bytes differ from the trusted plan identity", PLAN_ENV,
                    Check.STRUCTURE)
    so, sha = build(Path(nvbit_raw), copy_dir, arch, env)
    run_id = secrets.token_hex(8)
    c = constants
    packed = f"{int(c.counting)},{c.n_segments},{c.launch},{c.segment_log2},{c.warps_per_cta}"
    return {
        CONSTANTS_ENV: packed,
        PLAN_ENV: str((copy_dir / PLAN_FILE).resolve()),
        RUNTIME_ENV: str((copy_dir / _RUNTIME_PREFIX).resolve()),
        ALLOC_ENV: str((copy_dir / _ALLOC_PREFIX).resolve()),
        RUN_ID_ENV: run_id,
        PLAN_DIGEST_ENV: plan_digest,
        FUNC_DIGEST_ENV: func_digest,
        EXPECTED_SM_ENV: str(sm),
        TOOL_SHA_ENV: sha,
        "CUDA_INJECTION64_PATH": str(so.resolve()),
    }


def sm_of(arch: str | None) -> int:
    m = re.match(r"^sm_(\d+)", arch or "")
    return int(m.group(1)) if m else 0
