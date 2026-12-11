"""The executor environment: Python 3.13 with pinned bpy 5.2.5 and sand3d 1.7.0, outside ComfyUI's.

ComfyUI's own Python never imports bpy or sand3d. At first use, `interpreter()` builds a private
virtual environment with uv (installing uv itself, privately, if it is missing) from the hashed lock
`requirements.lock`, under the pack's cache directory:

- `DUST_EXEC_HOME` if set;
- else Windows `%LOCALAPPDATA%\\comfyui_dust`, macOS `~/Library/Caches/comfyui_dust`,
  Linux `$XDG_CACHE_HOME/comfyui_dust` or `~/.cache/comfyui_dust`.

About 410 MB downloaded, 1.2 GB on disk. The interpreter is pinned to an exact patch version
(`PYTHON_VERSION`), so the environment does not depend on which uv builds it. `SAND3D_PYTHON` points
to an existing interpreter instead (it must import bpy and sand3d; versions other than the pins are
reported, not refused).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
LOCK = HERE / "requirements.lock"
PINS = {"bpy": "5.2.5", "sand3d": "1.7.0", "trimesh": "5.2.2"}
# Exact CPython patch release (uv-managed build). Without a patch number, uv picks the newest 3.13 it
# knows, which differs between uv releases (3.13.15 with UV_PIN, 3.13.18 with a newer uv).
PYTHON_VERSION = "3.13.15"
UV_PIN = "uv==0.12.12"
IS_WINDOWS = os.name == "nt"
log = logging.getLogger("comfyui_dust.execute")

PROBE = ("import json, sys, bpy, sand3d, trimesh, numpy; print(json.dumps({'python': sys.version.split()[0], "
         "'bpy': bpy.app.version_string.split()[0], 'sand3d': sand3d.__version__, 'trimesh': trimesh.__version__, "
         "'numpy': numpy.__version__}))")


class EnvError(RuntimeError):
    """The executor environment could not be found or built."""


def home() -> Path:
    if os.environ.get("DUST_EXEC_HOME"):
        return Path(os.environ["DUST_EXEC_HOME"]).expanduser()
    if IS_WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "comfyui_dust"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "comfyui_dust"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "comfyui_dust"


def lock_digest() -> str:
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()[:12]


def env_dir() -> Path:
    return home() / f"sand3d-py{PYTHON_VERSION.replace('.', '')}-{lock_digest()}"


def env_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def probe(python) -> dict:
    """Versions seen by `python`; raises EnvError when it cannot import bpy and sand3d."""
    try:
        out = subprocess.run([str(python), "-I", "-c", PROBE], capture_output=True, text=True,
                             timeout=300, env=_quiet_env())
    except (OSError, subprocess.TimeoutExpired) as error:
        raise EnvError(f"{python}: {error}") from error
    if out.returncode:
        detail = (out.stderr or out.stdout)[-1500:]
        if IS_WINDOWS and "DLL load failed" in detail:
            raise EnvError("bpy needs the Microsoft Visual C++ Redistributable (x64), which this "
                           "machine lacks. Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe "
                           "and run the node again (the environment is kept, nothing is downloaded "
                           f"again).\n{detail}")
        raise EnvError(f"{python} cannot import bpy and sand3d:\n{detail}")
    return json.loads(out.stdout.strip().splitlines()[-1])


_checked = {}


def interpreter(progress=None) -> tuple[str, dict]:
    """(path to the executor's python, its versions). Builds the environment the first time."""
    say = progress or (lambda text: log.info(text))
    override = os.environ.get("SAND3D_PYTHON")
    if override:
        if override not in _checked:
            versions = probe(override)
            drift = {k: (versions.get(k), v) for k, v in PINS.items() if versions.get(k) != v}
            if drift:
                say(f"SAND3D_PYTHON differs from the pins (seen, pinned): {drift}")
            _checked[override] = versions
        return override, _checked[override]
    directory = env_dir()
    python = env_python(directory)
    ready = directory / ".ready"
    if ready.exists() and python.exists():
        return str(python), json.loads(ready.read_text())
    home().mkdir(parents=True, exist_ok=True)
    with _FileLock(home() / ".build.lock"):
        if ready.exists() and python.exists():  # Built by another process meanwhile.
            return str(python), json.loads(ready.read_text())
        versions = build(directory, say)
        ready.write_text(json.dumps(versions))
    return str(python), versions


def build(directory: Path, say) -> dict:
    started = time.monotonic()
    say(f"Dust executor: first use, building Python {PYTHON_VERSION} + bpy {PINS['bpy']} + sand3d "
        f"{PINS['sand3d']} in {directory} (about 410 MB to download, 1.2 GB on disk)")
    if env_python(directory).exists():
        try:  # Installed by a previous run that stopped at the probe (e.g. a missing runtime).
            versions = probe(env_python(directory))
            if all(versions.get(k) == v for k, v in {**PINS, "python": PYTHON_VERSION}.items()):
                return versions
        except EnvError as error:
            if "Visual C++" in str(error):
                raise
    uv = find_uv(say)
    if directory.exists():
        shutil.rmtree(directory)  # A previous, interrupted build.
    env = {**_quiet_env(), "UV_PYTHON_INSTALL_DIR": str(home() / "python"),
           "UV_CACHE_DIR": str(home() / "uv-cache"), "UV_PYTHON_PREFERENCE": "only-managed",
           "UV_NO_PROGRESS": "1"}
    venv = ["venv", "--python", PYTHON_VERSION, str(directory)]
    try:
        _stream([uv, *venv], env, say, f"creating the venv (Python {PYTHON_VERSION})")
    except EnvError:
        private = private_uv(say)
        if private == uv:
            raise
        # An older uv on PATH may not know this exact Python release: retry with the pinned uv.
        say(f"Dust executor: {uv} could not provide Python {PYTHON_VERSION}, retrying with {UV_PIN}")
        uv = private
        shutil.rmtree(directory, ignore_errors=True)
        _stream([uv, *venv], env, say, f"creating the venv (Python {PYTHON_VERSION})")
    _stream([uv, "pip", "install", "--python", str(env_python(directory)), "--require-hashes",
             "--no-deps", "-r", str(LOCK)], env, say, "installing bpy and sand3d")
    versions = probe(env_python(directory))
    drift = {k: (versions.get(k), v) for k, v in {**PINS, "python": PYTHON_VERSION}.items()
             if versions.get(k) != v}
    if drift:
        raise EnvError(f"executor environment has unexpected versions (seen, pinned): {drift}")
    say(f"Dust executor ready in {time.monotonic() - started:.0f} s: {versions}")
    return versions


def find_uv(say) -> str:
    """uv on PATH, uv installed as a module in ComfyUI's env, or uv installed privately with pip."""
    found = shutil.which("uv")
    if found:
        return found
    try:
        import uv  # noqa: PLC0415  (the `uv` wheel ships the binary and this locator)
        return uv.find_uv_bin()
    except Exception:  # noqa: BLE001
        pass
    return private_uv(say)


def private_uv(say) -> str:
    """The pinned uv (UV_PIN), installed with pip in the pack's cache directory if needed."""
    target = home() / "uv-tool"
    binary = _uv_in(target)
    if binary:
        return binary
    say(f"Dust executor: installing {UV_PIN} privately in {target} (ComfyUI's environment is untouched)")
    out = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                          "--target", str(target), UV_PIN], capture_output=True, text=True)
    binary = _uv_in(target)
    if out.returncode or not binary:
        raise EnvError("uv is needed to build the executor environment and could not be installed "
                       f"with pip:\n{(out.stderr or out.stdout)[-1500:]}\nInstall uv "
                       "(https://docs.astral.sh/uv/) or set SAND3D_PYTHON to a Python 3.13 with "
                       f"bpy=={PINS['bpy']} and sand3d=={PINS['sand3d']}.")
    return binary


def _uv_in(target: Path):
    name = "uv.exe" if IS_WINDOWS else "uv"
    for candidate in (target / "bin" / name, target / "Scripts" / name, target / "uv" / name):
        if candidate.exists():
            return str(candidate)
    for candidate in target.rglob(name) if target.exists() else ():
        if candidate.is_file():
            return str(candidate)
    return None


def _quiet_env():
    """A minimal environment for uv and probes: no PYTHON* from ComfyUI, proxies kept for downloads."""
    keep = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA",
            "APPDATA", "LANG", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy",
            "no_proxy", "SSL_CERT_FILE", "SSL_CERT_DIR", "XDG_CACHE_HOME", "UV_INDEX_URL",
            "UV_DEFAULT_INDEX", "PIP_INDEX_URL")
    return {key: os.environ[key] for key in keep if key in os.environ}


def _stream(cmd, env, say, what):
    say(f"Dust executor: {what}...")
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace")
    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            lines.append(line)
            log.info("uv: %s", line)
            if any(word in line for word in ("Downloading", "Downloaded", "Installed", "Using CPython",
                                             "Creating virtual environment", "Prepared")):
                say(f"Dust executor: {line}")
    if proc.wait():
        raise EnvError(f"uv failed while {what}:\n" + "\n".join(lines[-30:]))


class _FileLock:
    """Exclusive lock across processes (one build at a time), without third-party packages."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.stream = open(self.path, "a+b")
        if IS_WINDOWS:
            import msvcrt
            while True:
                try:
                    msvcrt.locking(self.stream.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        try:
            if IS_WINDOWS:
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()
