"""Render a GLB to PNGs in the executor's confined process (bpy, Cycles on CPU).

    from comfyui_dust.execute.render import render_glb
    result = render_glb(glb_bytes)        # result.ok, result.pngs (bytes, one per view), result.log

The GLB comes from Sand3D Execute, so it is handled like a program's output: it is read only by
bpy inside the sandbox (no network, read-only system, limits on time, memory and files). The script
run there is the fixed render_worker.py, never a program.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile
import shutil

from . import env, sandbox
from . import MAX_GLB_BYTES, default_cpu_s

RENDER_WORKER = Path(__file__).resolve().parent / "render_worker.py"
DEFAULT_RENDER_TIMEOUT_S = 180
MIN_SIZE, MAX_SIZE = 256, 2048
# (azimuth, elevation) in degrees. Azimuth 0 is the front (from -Y), 90 the right side (from +X).
VIEWS = {
    "three-quarters": ((45, 30),),
    "front, side, back, three-quarters": ((0, 10), (90, 10), (180, 10), (45, 30)),
}
DEFAULT_VIEWS = "three-quarters"
MAX_PNG_BYTES = 64 * 1024 * 1024


@dataclass
class RenderResult:
    ok: bool
    status: str
    error: str | None = None
    pngs: list[bytes] = field(default_factory=list)
    log: str = ""
    parts: str = ""  # sizes, positions and faults of the parts, see measure.py


def render_glb(glb: bytes, *, size: int = 512, views: str = DEFAULT_VIEWS,
               timeout: float = DEFAULT_RENDER_TIMEOUT_S, memory_mb: int = 6144, file_mb: int = 512,
               python: str | None = None, interrupted=None) -> RenderResult:
    """Render the GLB from each of VIEWS[views], on a transparent background. Never raises for a bad
    GLB: see RenderResult.status (OK, ERR_ENV, ERR_EXPORT, ERR_TIMEOUT, ERR_LIMIT, ERR_RENDER, ERR_SANDBOX)."""
    if not MIN_SIZE <= size <= MAX_SIZE:
        raise ValueError(f"size must be between {MIN_SIZE} and {MAX_SIZE}, not {size}")
    if len(glb) > MAX_GLB_BYTES or glb[:4] != b"glTF":
        return RenderResult(False, "ERR_EXPORT", "Not a GLB file, or larger than the executor accepts")
    if python is None:
        try:
            python, _ = env.interpreter(None)
        except env.EnvError as error:
            return RenderResult(False, "ERR_ENV", str(error))
    work = Path(tempfile.mkdtemp(prefix="dust-render-"))
    try:
        return _run(glb, work, python, size=size, views=VIEWS[views], timeout=timeout, memory_mb=memory_mb,
                    file_mb=file_mb, interrupted=interrupted)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run(glb, work, python, *, size, views, timeout, memory_mb, file_mb, interrupted) -> RenderResult:
    (work / "mesh.glb").write_bytes(glb)
    limits = {"cpu_s": default_cpu_s(timeout), "memory_mb": int(memory_mb), "file_mb": int(file_mb),
              "cpus": sandbox.pick_cpus()}
    (work / "request.json").write_text(json.dumps({"size": size, "views": views, "limits": limits}), encoding="utf-8")
    try:
        code, stopped, log, usage = sandbox.run(python, work, timeout=timeout, interrupted=interrupted,
                                                script=RENDER_WORKER)
    except (OSError, RuntimeError) as error:
        return RenderResult(False, "ERR_SANDBOX", f"{type(error).__name__}: {error}", log="")
    if stopped:
        status = {"interrupted": "ERR_INTERRUPTED"}.get(stopped.split()[0]) or (
            "ERR_TIMEOUT" if stopped.startswith("timeout") else "ERR_LIMIT")
        return RenderResult(False, status, f"Render stopped: {stopped}", log=log)
    try:
        row = json.loads(sandbox.artifact(work / "result.json", max_bytes=1024 * 1024) or b"null")
    except (ValueError, OSError):
        row = None
    if not isinstance(row, dict):
        return RenderResult(False, "ERR_RENDER", f"The renderer exited without a result (exit code {code})",
                            log=log)
    if row.get("status") != "OK":
        return RenderResult(False, str(row.get("status", "ERR_RENDER")), str(row.get("error")), log=log)
    try:
        pngs = [sandbox.artifact(work / f"render_{i}.png", max_bytes=MAX_PNG_BYTES) for i in range(len(views))]
    except (ValueError, OSError) as error:
        return RenderResult(False, "ERR_RENDER", str(error), log=log)
    if not all(png and png[:8] == b"\x89PNG\r\n\x1a\n" for png in pngs):
        return RenderResult(False, "ERR_RENDER", "Missing or invalid PNG after a successful render", log=log)
    return RenderResult(True, "OK", pngs=pngs, log=log, parts=str(row.get("parts", "")))
