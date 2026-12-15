"""Render a GLB to a transparent-background PNG in the executor environment (Python 3.13, bpy). Fixed script.

    python -I render_worker.py <work_dir>

Reads <work_dir>/request.json ({"size": int, "limits": {...}}) and <work_dir>/mesh.glb. Writes
<work_dir>/render.png and <work_dir>/result.json ({"status": "OK" | "ERR_RENDER", "error": ...}).
Runs in the same confined process as the program worker (sandbox.py), so a GLB that makes bpy fail
ends the process, never ComfyUI.
"""
import json
import math
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's directory off sys.path.

import worker  # noqa: E402  (apply_limits, pin_cpus: the same confinement as the program worker)

AZIMUTH = math.radians(45)    # three-quarters view
ELEVATION = math.radians(30)  # from above
FOV_HALF = math.radians(20)   # 50 mm lens on a 36 mm sensor
MARGIN = 1.15                 # room around the object, so it does not touch the frame edges
SAMPLES = 64
AMBIENT = 0.6
SUN_ENERGY = 2.5


def mesh_objects():
    import bpy

    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def bounds(objects):
    from mathutils import Vector

    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    low = Vector(tuple(min(c[i] for c in corners) for i in range(3)))
    high = Vector(tuple(max(c[i] for c in corners) for i in range(3)))
    return low, high


def add_camera(center, radius):
    import bpy
    from mathutils import Vector

    direction = Vector((math.sin(AZIMUTH) * math.cos(ELEVATION),
                        -math.cos(AZIMUTH) * math.cos(ELEVATION),
                        math.sin(ELEVATION)))
    distance = radius * MARGIN / math.sin(FOV_HALF)
    camera_data = bpy.data.cameras.new("render_camera")
    camera_data.lens = 50.0
    camera_data.sensor_width = 36.0
    camera = bpy.data.objects.new("render_camera", camera_data)
    camera.location = center + direction * distance
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera


def add_light(center, radius):
    import bpy
    from mathutils import Vector

    light_data = bpy.data.lights.new("render_sun", type="SUN")
    light_data.energy = SUN_ENERGY
    light = bpy.data.objects.new("render_sun", light_data)
    light.location = center + Vector((radius, -radius, 2 * radius))
    light.rotation_euler = (math.radians(50), 0.0, math.radians(35))
    bpy.context.scene.collection.objects.link(light)


def set_fill_world():
    """Soft ambient light from all sides. The background itself is transparent (configure), so the
    node composites the object on white and the lighting stays the same."""
    import bpy

    world = bpy.data.worlds.new("render_world")
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    background.inputs["Strength"].default_value = AMBIENT
    bpy.context.scene.world = world


def configure(size, output):
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.filepath = str(output)


def render(work, size):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(work / "mesh.glb"))
    objects = mesh_objects()
    if not objects:
        raise ValueError("the GLB holds no mesh to render")
    low, high = bounds(objects)
    center = (low + high) / 2
    radius = max((high - low).length / 2, 1e-6)
    set_fill_world()
    add_light(center, radius)
    add_camera(center, radius)
    configure(size, work / "render.png")
    bpy.ops.render.render(write_still=True)


def write_result(work, row):
    (work / "result.json").write_text(json.dumps(row), encoding="utf-8")


def main(work):
    request = json.loads((work / "request.json").read_text(encoding="utf-8"))
    size = int(request["size"])
    worker.pin_cpus(request["limits"].get("cpus"))
    worker.apply_limits(request["limits"])  # before bpy is imported, as in the program worker
    try:
        render(work, size)
    except Exception as error:  # noqa: BLE001  (reported to the node, with the traceback in the log)
        traceback.print_exc()
        write_result(work, {"status": "ERR_RENDER", "error": f"{type(error).__name__}: {error}"})
        return 1
    if not (work / "render.png").exists():
        write_result(work, {"status": "ERR_RENDER", "error": "Blender wrote no image"})
        return 1
    write_result(work, {"status": "OK"})
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
