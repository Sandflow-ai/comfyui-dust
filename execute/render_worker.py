"""Render a GLB to transparent-background PNGs in the executor environment (Python 3.13, bpy). Fixed script.

    python -I render_worker.py <work_dir>

Reads <work_dir>/request.json ({"size": int, "views": [[azimuth, elevation], ...], "limits": {...}},
angles in degrees) and <work_dir>/mesh.glb. Writes one <work_dir>/render_<i>.png per view and
<work_dir>/result.json ({"status": "OK" | "ERR_RENDER", "error": ..., "parts": measure.describe()}).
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

FOV_HALF = math.radians(20)   # 50 mm lens on a 36 mm sensor
MARGIN = 1.15                 # room around the object, so it does not touch the frame edges
SAMPLES = 64
AMBIENT = 0.6
SUN_ENERGY = 2.5
SUN_OFFSET = -10              # degrees from the camera's azimuth, so that every view is lit from its front


def mesh_objects():
    import bpy

    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]


def bounds(objects):
    from mathutils import Vector

    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    low = Vector(tuple(min(c[i] for c in corners) for i in range(3)))
    high = Vector(tuple(max(c[i] for c in corners) for i in range(3)))
    return low, high


def add_camera():
    import bpy

    camera_data = bpy.data.cameras.new("render_camera")
    camera_data.lens = 50.0
    camera_data.sensor_width = 36.0
    camera = bpy.data.objects.new("render_camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    return camera


def add_light(center, radius):
    import bpy
    from mathutils import Vector

    light_data = bpy.data.lights.new("render_sun", type="SUN")
    light_data.energy = SUN_ENERGY
    light = bpy.data.objects.new("render_sun", light_data)
    light.location = center + Vector((radius, -radius, 2 * radius))
    bpy.context.scene.collection.objects.link(light)
    return light


def aim(camera, light, center, radius, azimuth, elevation):
    """Point the camera at the object. Azimuth 0 looks at its front (from -Y), 90 at its right side (from +X)."""
    from mathutils import Vector

    around, above = math.radians(azimuth), math.radians(elevation)
    direction = Vector((math.sin(around) * math.cos(above), -math.cos(around) * math.cos(above), math.sin(above)))
    camera.location = center + direction * radius * MARGIN / math.sin(FOV_HALF)
    camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    light.rotation_euler = (math.radians(50), 0.0, math.radians(azimuth + SUN_OFFSET))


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


def configure(size):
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


def render(work, size, views):
    import bpy
    import measure  # after bpy, which brings mathutils

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(work / "mesh.glb"))
    objects = mesh_objects()
    if not objects:
        raise ValueError("the GLB holds no mesh to render")
    low, high = bounds(objects)
    center = (low + high) / 2
    radius = max((high - low).length / 2, 1e-6)
    set_fill_world()
    light, camera = add_light(center, radius), add_camera()
    configure(size)
    for i, (azimuth, elevation) in enumerate(views):
        aim(camera, light, center, radius, azimuth, elevation)
        bpy.context.scene.render.filepath = str(work / f"render_{i}.png")
        bpy.ops.render.render(write_still=True)
    try:
        return measure.describe(objects)
    except Exception as error:  # noqa: BLE001  (the pictures are good without the measures)
        traceback.print_exc()
        return f"not measured: {type(error).__name__}: {error}"


def write_result(work, row):
    (work / "result.json").write_text(json.dumps(row), encoding="utf-8")


def main(work):
    request = json.loads((work / "request.json").read_text(encoding="utf-8"))
    size, views = int(request["size"]), request["views"]
    worker.pin_cpus(request["limits"].get("cpus"))
    worker.apply_limits(request["limits"])  # before bpy is imported, as in the program worker
    try:
        parts = render(work, size, views)
    except Exception as error:  # noqa: BLE001  (reported to the node, with the traceback in the log)
        traceback.print_exc()
        write_result(work, {"status": "ERR_RENDER", "error": f"{type(error).__name__}: {error}"})
        return 1
    if not all((work / f"render_{i}.png").exists() for i in range(len(views))):
        write_result(work, {"status": "ERR_RENDER", "error": "Blender wrote no image"})
        return 1
    write_result(work, {"status": "OK", "parts": parts})
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
