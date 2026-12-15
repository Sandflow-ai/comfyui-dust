"""ComfyUI node pack for Sandflow's Dust: image(s), text or both -> sand3d program -> GLB."""
from importlib import import_module
import logging

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

_log = logging.getLogger(__name__)

# One module per node family. A module that fails to import (missing dependency, bug) is logged
# and skipped, so the other family still registers.
for _name in ("nodes_generate", "nodes_execute", "nodes_render"):
    try:
        _module = import_module(f".{_name}", __name__)
    except ModuleNotFoundError as error:
        if error.name == f"{__name__}.{_name}":
            continue
        _log.exception("comfyui_dust: %s not loaded", _name)
        continue
    except Exception:
        _log.exception("comfyui_dust: %s not loaded", _name)
        continue
    NODE_CLASS_MAPPINGS.update(getattr(_module, "NODE_CLASS_MAPPINGS", {}))
    NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_module, "NODE_DISPLAY_NAME_MAPPINGS", {}))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
