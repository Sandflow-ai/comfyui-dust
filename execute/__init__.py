"""Execute a Dust (sand3d) program safely and return its GLB.

    from comfyui_dust.execute import execute
    result = execute(program)          # result.ok, result.glb (bytes), result.log

Layers, in order (reports/exec/threat-model.md): static policy (policy.py) in the caller's
process, which never imports bpy or sand3d; the executor environment built apart (env.py); a
throwaway confined process (sandbox.py) running worker.py, which re-checks the policy, restricts
builtins and imports, disables sand3d's own I/O and installs an audit hook before running the
program; limits on time, memory, file size; the GLB read back without following links.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import os
import re
import secrets
import shutil
import signal
import tempfile
import time

from . import env, policy, sandbox

EXPORTS = ("materials", "geometry", "sand3d")
FORMS = ("auto", "parts", "flat")
DEFAULT_TIMEOUT_S = 240
MAX_GLB_BYTES = 256 * 1024 * 1024
# Lines Blender prints at start-up in every run, harmless: two optional glTF compression libraries (absent
# from the Linux bpy wheel, present in the Windows one), a mounted-file-systems probe that the sandbox's /proc makes fail, and the
# warm-up export of a cube (worker.warm_up). Hidden only before the worker's start marker, which
# carries a per-run nonce the program cannot know: nothing the program prints is ever hidden.
STARTUP_NOISE = re.compile(
    r"system\.path\s+\| WARNING Could not get a list of mounted file-systems"
    r"|^ERROR (Draco|MeshOptimizer) is not available because library could not be found at "
    r"|^INFO (Draco|MeshOptimizer) is available, use library at "  # Windows wheel ships them
    r"|\| INFO: (Starting glTF 2\.0 export|Extracting primitive: Cube|Primitives created: 1"
    r"|Finished glTF 2\.0 export in )")


@dataclass
class Result:
    ok: bool
    status: str
    error: str | None = None
    glb: bytes | None = None
    log: str = ""
    details: dict = field(default_factory=dict)
    seconds: float = 0.0
    sandbox: str = ""
    hidden_lines: int = 0  # Blender start-up lines left out of `log` (STARTUP_NOISE)


def clean_program(text: str) -> str:
    """The program from a model reply: drop a Markdown fence and chat end tokens, if any."""
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    return text.strip("\n") + "\n"


def execute(program: str, *, form: str = "auto", export: str = "materials", soft: bool = False,
            timeout: float = DEFAULT_TIMEOUT_S, memory_mb: int = 6144, file_mb: int = 512, cpu_s: int | None = None,
            python: str | None = None,
            progress=None, interrupted=None, audit: bool = True, audit_trace: bool = False,
            keep_dir: str | None = None, _unsafe_skip_policy_for_tests: bool = False) -> Result:
    """Run `program` in the executor sandbox. Never raises for a bad program: see Result.status
    (OK, ERR_POLICY, ERR_EXEC, ERR_TIMEOUT, ERR_LIMIT, ERR_INTERRUPTED, ERR_EXPORT, ERR_ENV,
    ERR_SANDBOX). ERR_TIMEOUT and ERR_LIMIT name the limit that stopped the program (wall-clock
    time, CPU time, memory, file size, output size). `cpu_s`: CPU-time limit, default
    sandbox.WORKER_CPUS x timeout + 10 (the worker runs on at most WORKER_CPUS CPUs, so the wall-clock
    timeout comes first)."""
    started = time.monotonic()
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    if export not in EXPORTS:
        raise ValueError(f"export must be one of {EXPORTS}")
    program = clean_program(program)
    # Tests of the run-time layers turn the static policy off (here and in the worker), to show what
    # each later layer stops by itself. Never set by the node.
    verdict = policy.Verdict(True) if _unsafe_skip_policy_for_tests else policy.check(program)
    if not verdict:
        return Result(False, "ERR_POLICY", "Program refused before execution:\n" + verdict.message(),
                      seconds=time.monotonic() - started)
    if python is None:
        try:
            python, _ = env.interpreter(progress)
        except env.EnvError as error:
            return Result(False, "ERR_ENV", str(error), seconds=time.monotonic() - started)
    work = Path(tempfile.mkdtemp(prefix="dust-exec-"))
    try:
        result = _run(program, work, python, form=form, export=export, soft=soft, timeout=timeout,
                      memory_mb=memory_mb, file_mb=file_mb, cpu_s=cpu_s, interrupted=interrupted, audit=audit,
                      audit_trace=audit_trace, check_policy=not _unsafe_skip_policy_for_tests)
    finally:
        if keep_dir:
            shutil.copytree(work, Path(keep_dir), dirs_exist_ok=True, symlinks=True)
        shutil.rmtree(work, ignore_errors=True)
    result.seconds = time.monotonic() - started
    return result


def _run(program, work, python, *, form, export, soft, timeout, memory_mb, file_mb, cpu_s, interrupted, audit,
         audit_trace, check_policy):
    (work / "program.py").write_text(program, encoding="utf-8")
    limits = {"cpu_s": int(cpu_s) if cpu_s else default_cpu_s(timeout), "memory_mb": int(memory_mb),
              "file_mb": int(file_mb), "cpus": sandbox.pick_cpus()}
    marker = f"--- dust worker {secrets.token_hex(8)}: program starts ---"
    request = {"form": form, "export": export, "soft": soft, "output": "mesh.glb", "audit": audit,
               "audit_trace": audit_trace, "policy": check_policy, "marker": marker, "limits": limits}
    (work / "request.json").write_text(json.dumps(request), encoding="utf-8")
    try:
        code, stopped, log, usage = sandbox.run(python, work, timeout=timeout, interrupted=interrupted)
    except (OSError, RuntimeError) as error:
        return Result(False, "ERR_SANDBOX", f"{type(error).__name__}: {error}", sandbox=sandbox.describe())
    log, hidden = strip_startup_noise(log, marker)
    result = Result(False, "ERR_EXEC", log=log, sandbox=sandbox.describe(), hidden_lines=hidden)
    if usage:
        result.details["usage"] = usage
    if stopped:
        result.status, result.error = explain_stop(stopped, timeout)
        return result
    try:
        raw = sandbox.artifact(work / "result.json", max_bytes=1024 * 1024)
        row = json.loads(raw) if raw else None
    except (ValueError, OSError):
        row = None
    if not isinstance(row, dict):
        result.status, result.error = explain_exit(code, usage, limits)
        return result
    result.status = str(row.get("status", "ERR_EXEC"))
    result.error = row.get("error")
    result.details.update({k: v for k, v in row.items() if k not in ("status", "error")})
    error = str(result.error or "")
    if result.status == "ERR_EXEC" and error.startswith("MemoryError"):
        result.status = "ERR_LIMIT"
        result.error = (f"Memory limit: the program asked for more memory than memory_mb = {limits['memory_mb']} MB "
                        f"allows ({error}). Raise memory_mb if the object is meant to be that large.")
    elif result.status == "ERR_EXEC" and "File too large" in error:  # EFBIG: Python ignores SIGXFSZ.
        result.status = "ERR_LIMIT"
        result.error = f"File-size limit: a file larger than {limits['file_mb']} MB was refused ({error})."
    if result.status == "OK":
        try:
            data = sandbox.artifact(work / "mesh.glb", max_bytes=MAX_GLB_BYTES)
        except (ValueError, OSError) as error:
            data, result.error = None, str(error)
        if not data or data[:4] != b"glTF":
            result.status = "ERR_EXPORT"
            result.error = result.error or "Missing or invalid GLB after a successful run"
        else:
            result.ok, result.glb = True, data
    return result


def default_cpu_s(timeout: float) -> int:
    """CPU-time limit for a wall-clock timeout: the worker runs on at most WORKER_CPUS logical CPUs, so
    its CPU time cannot pass WORKER_CPUS x timeout; 10 s on top for start-up and the parent's polling."""
    return sandbox.WORKER_CPUS * int(timeout) + 10


def strip_startup_noise(log: str, marker: str) -> tuple[str, int]:
    """(log without Blender's harmless start-up lines, number of lines hidden). Only the part before
    the worker's marker is filtered; without the marker the log is returned unchanged."""
    head, found, tail = log.partition(marker)
    if not found:
        return log, 0
    tail = tail[2:] if tail.startswith("\r\n") else tail[1:] if tail.startswith("\n") else tail
    kept, hidden = [], 0
    for line in head.splitlines():
        if not line.strip() or STARTUP_NOISE.search(line):
            hidden += bool(line.strip())
        else:
            kept.append(line)
    return "\n".join(kept + [tail]) if kept else tail, hidden


def explain_stop(stopped: str, timeout: float) -> tuple[str, str]:
    """Status and message for a worker the parent stopped (sandbox.run's `stopped`)."""
    kind = stopped.split()[0]
    if kind == "timeout":
        return "ERR_TIMEOUT", (f"Wall-clock limit: the program was still running after timeout_s = {timeout:g} s "
                               "and was stopped. Raise timeout_s for a very detailed object.")
    if kind == "interrupted":
        return "ERR_INTERRUPTED", "Execution interrupted from ComfyUI."
    if kind == "output":
        return "ERR_LIMIT", (f"Output-size limit: the program printed more than "
                             f"{sandbox.LOG_MAX_BYTES // 2**20} MB and was stopped.")
    return "ERR_LIMIT", f"Execution stopped: {stopped}"


# A peak this close to memory_mb counts as reaching it. On Linux the cap (RLIMIT_DATA) counts VmData
# (reserved private memory), sampled as "data_mb"; elsewhere the peak is resident/committed memory.
MEMORY_NEAR = 0.9
# The CPU time is sampled every poll interval (0.2 s): what the last interval used is unseen, up to
# 0.2 s per running thread.
CPU_SAMPLE_S = 0.2
SIGNALS = {getattr(signal, name): name for name in ("SIGKILL", "SIGSEGV", "SIGABRT", "SIGBUS", "SIGXCPU",
                                                     "SIGXFSZ", "SIGTERM") if hasattr(signal, name)}
WINDOWS_NO_MEMORY = (0xC0000017, 0xC000012D)  # STATUS_NO_MEMORY, STATUS_COMMITMENT_LIMIT


def explain_exit(code, usage: dict, limits: dict) -> tuple[str, str]:
    """Status and message for a worker that ended without writing its result: which limit stopped it,
    from its exit code and the CPU time and peak memory the OS reported (sandbox.run's `usage`)."""
    sig = None
    if os.name != "nt" and code is not None:
        # Negative: killed by a signal (plain process). 128 + n: bubblewrap reporting its child's signal.
        sig = -code if code < 0 else (code - 128 if 128 < code < 160 else None)
    name = SIGNALS.get(sig, f"signal {sig}") if sig else None
    cpu = usage.get("user_cpu_s", usage.get("cpu_s"))  # Windows caps user time; POSIX user + system.
    peak = usage.get("data_mb") or usage.get("peak_mb")
    running = usage.get("threads", 1)
    if limits.get("cpus"):  # Threads beyond the CPU cap wait: they add no unseen CPU time.
        running = min(running, len(limits["cpus"]))
    margin = 1 + CPU_SAMPLE_S * running
    cpu_limit, memory_mb, file_mb = limits["cpu_s"], limits["memory_mb"], limits["file_mb"]
    facts = ", ".join(part for part in (
        f"CPU time {cpu:.0f} s of {cpu_limit} s" if cpu is not None else "",
        f"peak memory {peak} MB, memory_mb = {memory_mb}" if peak is not None else "") if part)
    if cpu is not None and cpu < 0.05 and peak is not None and peak < 64:
        facts = ""  # Nothing was measured (e.g. the worker ran outside the sampled tree).
    how = f"exit code {code}" + (f", {name}" if name else "")
    if name == "SIGXCPU" or (cpu is not None and cpu >= cpu_limit - margin):
        return "ERR_LIMIT", (
            f"CPU-time limit: the program used {cpu if cpu is not None else cpu_limit:.0f} s of CPU time, the "
            f"limit is {cpu_limit} s (by default {sandbox.WORKER_CPUS} x timeout_s + 10 s; all of Blender's "
            f"threads count). Raise timeout_s to allow more. ({how})")
    if name == "SIGXFSZ":
        return "ERR_LIMIT", f"File-size limit: the program tried to write a file larger than {file_mb} MB. ({how})"
    if (peak is not None and peak >= MEMORY_NEAR * memory_mb) or (os.name == "nt" and code in WINDOWS_NO_MEMORY):
        return "ERR_LIMIT", (f"Memory limit: the program reached memory_mb = {memory_mb} MB ({facts}; {how}). "
                             "Raise memory_mb if the object is meant to be that large.")
    if name == "SIGKILL" and facts:
        return "ERR_EXEC", (
            f"The executor was killed (SIGKILL) below its CPU limit ({facts}). This node's limits did not "
            "do it: most likely the system's out-of-memory killer (the machine ran out of RAM, e.g. "
            "while ComfyUI holds large models). Free memory or lower memory_mb.")
    if name in ("SIGSEGV", "SIGABRT", "SIGBUS"):
        return "ERR_EXEC", (
            f"The executor crashed ({name}{'; ' + facts if facts else ''}). Blender's C code crashes instead of raising "
            f"MemoryError when an allocation is refused under memory_mb (which counts reserved memory, "
            "not only the peak shown): if the object is very large, raise memory_mb; otherwise it is a "
            "crash inside Blender on this program.")
    return "ERR_EXEC", f"The executor exited without a result ({how}" + (f"; {facts})" if facts else ")")
