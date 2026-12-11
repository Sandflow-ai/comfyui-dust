"""`Sand3D Execute`: a Dust program (STRING) -> GLB for ComfyUI's 3D nodes, plus a log.

The program never runs in ComfyUI's process: see `execute/` (static policy, private executor
environment with bpy and sand3d, confined throwaway process). The GLB is an in-memory
`Types.File3D` on a `File3DGLB` output, the type `Preview3D`, `Preview3DAdvanced` and `SaveGLB`
take in ComfyUI v0.47.0.
"""
from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
import json
import logging

from comfy_api.latest import IO, Types

from .execute import DEFAULT_TIMEOUT_S, EXPORTS, Result, execute, sandbox

log = logging.getLogger("comfyui_dust.execute")

DEFAULT_MEMORY_MB = 6144
# The worker output kept in the log, and the part of the log quoted in a failure message.
LOG_TAIL_CHARS = 8000
ERROR_TAIL_CHARS = 4000


class Sand3DExecute(IO.ComfyNode):
    """Runs a sand3d program in a confined process and returns its GLB and a readable log."""

    @classmethod
    def define_schema(cls) -> IO.Schema:
        """The program, how to read and export it, and the limits of the process that runs it."""
        return IO.Schema(
            node_id="DustSand3DExecute",
            display_name="Sand3D Execute",
            category="Sandflow/Dust",
            search_aliases=["sand3d", "dust", "program to glb", "execute program", "code to mesh"],
            description=("Runs a sand3d program (Dust's output) in a separate, confined process and "
                         "returns its GLB. The program is checked before it runs; anything that "
                         "reads or writes files, opens the network or starts processes is refused. "
                         "First use installs the executor (Python 3.13, bpy 5.2.5, sand3d 1.7.0: "
                         "about 410 MB to download, 1.2 GB on disk) outside ComfyUI's environment."),
            inputs=[
                IO.String.Input("program", multiline=True, tooltip="sand3d program, e.g. from Dust Generate."),
                IO.Combo.Input("form", options=["auto", "parts", "flat"], default="auto",
                               tooltip=("parts: the object is what the program's first function returns. "
                                        "flat: what the program leaves in the scene. auto: told from the code.")),
                IO.Boolean.Input("joints", default=False,
                                 tooltip=("Keep the articulation: export with sand3d's own exporter "
                                          "(joints in glTF extras). Parts programs only.")),
                IO.Combo.Input("export", options=["materials", "geometry"], default="materials",
                               tooltip=("materials: coloured surfaces, as authored. geometry: one merged "
                                        "mesh, as the benchmark scores it.")),
                IO.Boolean.Input("strict_booleans", default=True, advanced=True, optional=True,
                                 tooltip="A cut whose tool misses the part is an error (as in Dust's evaluation)."),
                IO.Int.Input("timeout_s", default=DEFAULT_TIMEOUT_S, min=10, max=1800, step=10, advanced=True,
                             optional=True),
                IO.Int.Input("memory_mb", default=DEFAULT_MEMORY_MB, min=1024, max=65536, step=512, advanced=True,
                             optional=True),
                IO.Boolean.Input("fail_on_error", default=True, advanced=True, optional=True,
                                 tooltip="Stop the workflow when the program fails; off: return no GLB and the log."),
            ],
            outputs=[
                IO.File3DGLB.Output(display_name="GLB"),
                IO.String.Output(display_name="log"),
            ],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, program, form, joints, export, strict_booleans=True, timeout_s=DEFAULT_TIMEOUT_S,
                memory_mb=DEFAULT_MEMORY_MB, fail_on_error=True) -> IO.NodeOutput:
        """Run the program; return (GLB, log), or (None, log) on failure when `fail_on_error` is off."""
        progress = _progress_reporter(cls.hidden.unique_id if cls.hidden else None)
        result = execute(program, form=form, export=_export_mode(joints, export), soft=not strict_booleans,
                         timeout=timeout_s, memory_mb=memory_mb, progress=progress,
                         interrupted=_processing_interrupted)
        text = _report(result)
        if not result.ok:
            _raise_if_interrupted(result)
            if fail_on_error:
                raise RuntimeError(f"Sand3D Execute: {result.status}: {result.error}\n\n{text[-ERROR_TAIL_CHARS:]}")
            return IO.NodeOutput(None, text)
        progress(f"Sand3D Execute: GLB ready ({len(result.glb) / 1024:.0f} kB, {result.seconds:.1f} s)")
        return IO.NodeOutput(Types.File3D(BytesIO(result.glb), file_format="glb"), text)


def _export_mode(joints: bool, export: str) -> str:
    """The executor's export mode: joints need sand3d's own exporter, which overrides `export`."""
    mode = "sand3d" if joints else export
    if mode not in EXPORTS:
        raise ValueError(f"Sand3D Execute: export must be one of {EXPORTS}, not {mode!r}")
    return mode


def _progress_reporter(node_id: str | None) -> Callable[[str], None]:
    """A callback that logs a progress line and shows it on the node in ComfyUI's interface."""

    def progress(text: str) -> None:
        log.info(text)
        try:
            from server import PromptServer
            if node_id is not None and PromptServer.instance is not None:
                PromptServer.instance.send_progress_text(text, node_id)
        except Exception:  # noqa: BLE001  (showing progress is best effort; the log line is kept)
            pass

    return progress


def _processing_interrupted() -> bool:
    """Whether the user pressed Cancel in ComfyUI; False when ComfyUI cannot be asked."""
    try:
        import comfy.model_management
        return comfy.model_management.processing_interrupted()
    except Exception:  # noqa: BLE001  (outside ComfyUI, e.g. in tests, nothing can interrupt)
        return False


def _raise_if_interrupted(result: Result) -> None:
    """Hand a cancelled run back to ComfyUI as its own interruption, not as a node error."""
    if result.status == "ERR_INTERRUPTED":
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()


def _report(result: Result) -> str:
    """The node's `log` output: status and sandbox, then details, error and the worker's output if any."""
    report = [f"status: {result.status} ({result.seconds:.1f} s)", f"sandbox: {sandbox.describe()}"]
    if result.details:
        report.append("details: " + json.dumps(result.details))
    if result.error:
        report.append("error: " + str(result.error))
    if result.log.strip():
        report.append("worker output:\n" + result.log.strip()[-LOG_TAIL_CHARS:])
    if result.hidden_lines:
        report.append(f"({result.hidden_lines} harmless Blender start-up lines hidden: optional Draco "
                      "and MeshOptimizer libraries, file-system probe, warm-up export)")
    return "\n".join(report)


NODE_CLASS_MAPPINGS = {"DustSand3DExecute": Sand3DExecute}
NODE_DISPLAY_NAME_MAPPINGS = {"DustSand3DExecute": "Sand3D Execute"}
