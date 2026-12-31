"""Measure the parts of the scene, for a model that corrects the program (executor environment, bpy).

Pictures show badly where a part is, and not at all a part buried in another one. `describe` lists the
bounds of each part in program units (mm), and the parts that touch nothing or are hidden.
"""
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MM = 1000
MAX_ROWS = 60           # parts listed
MAX_PARTS = 250         # beyond, the pairwise checks are skipped
SAMPLES = 80            # vertices tested per part
TOUCH = 0.004           # gap still seen as contact, as a share of the object's diagonal
HIDDEN, BURIED = 0.97, 0.8
RAY = Vector((.3137, .2718, .9098)).normalized()  # a direction no modelled edge is likely to share


class Part:
    def __init__(self, obj):
        mesh = obj.data
        mesh.calc_loop_triangles()
        points = [obj.matrix_world @ v.co * MM for v in mesh.vertices]
        self.name = obj.name
        self.low = Vector([min(p[i] for p in points) for i in range(3)])
        self.high = Vector([max(p[i] for p in points) for i in range(3)])
        self.tree = BVHTree.FromPolygons(points, [tuple(t.vertices) for t in mesh.loop_triangles])
        self.samples = points[::max(1, len(points) // SAMPLES)]

    def near(self, other, gap=0.0):
        return all(self.low[i] - gap <= other.high[i] and other.low[i] - gap <= self.high[i] for i in range(3))

    def contains(self, point):
        """Whether the point is inside the surface: a ray from it crosses it an odd number of times."""
        start, crossed = point.copy(), 0
        while crossed < 64:
            hit = self.tree.ray_cast(start, RAY)[0]
            if hit is None:
                break
            start, crossed = hit + RAY * 1e-3, crossed + 1
        return crossed % 2 == 1

    def touches(self, other, gap):
        if not self.near(other, gap):
            return False
        return bool(self.tree.overlap(other.tree)) \
            or any(other.tree.find_nearest(p, gap)[0] is not None for p in self.samples) \
            or any(self.tree.find_nearest(p, gap)[0] is not None for p in other.samples) \
            or other.contains(self.samples[0]) or self.contains(other.samples[0])


def floating(parts, gap):
    """Groups of parts in contact, other than the largest."""
    group = list(range(len(parts)))

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for i, part in enumerate(parts):
        for j in range(i + 1, len(parts)):
            if root(i) != root(j) and part.touches(parts[j], gap):
                group[root(i)] = root(j)
    islands = {}
    for i, part in enumerate(parts):
        islands.setdefault(root(i), []).append(part)
    ranked = sorted(islands.values(), key=lambda g: sum((p.high - p.low).length for p in g), reverse=True)
    for island in ranked[1:]:
        names = ", ".join(p.name for p in island[:6]) + (f" and {len(island) - 6} more" if len(island) > 6 else "")
        yield f"DETACHED: {names} touches no other part"


def swallowed(parts):
    """Parts inside another one, copies of a part together."""
    found = {}
    for part in parts:
        for host in parts:
            if part is host or not part.near(host):
                continue
            share = sum(host.contains(p) for p in part.samples) / len(part.samples)
            if share > BURIED:
                key = (share > HIDDEN, part.name.split(".")[0], host.name.split(".")[0])
                found.setdefault(key, []).append(part.name)
                break
    for (hidden, name, host), names in found.items():
        what = names[0] if len(names) == 1 else f"{len(names)} copies of {name}"
        yield f"HIDDEN: {what} entirely inside {host}" if hidden else f"BURIED: {what} mostly inside {host}"


def describe(objects):
    parts = [Part(obj) for obj in objects if len(obj.data.polygons)]
    if not parts:
        return "no surface"
    low = Vector([min(p.low[i] for p in parts) for i in range(3)])
    high = Vector([max(p.high[i] for p in parts) for i in range(3)])
    size = high - low
    lines = [f"size in mm: {size.x:.0f} wide (x), {size.y:.0f} deep (y), {size.z:.0f} high (z), {len(parts)} parts"]
    if len(parts) <= MAX_PARTS:
        lines += [*floating(parts, size.length * TOUCH), *swallowed(parts)]
    lines.append("bounds of each part in mm (the front of the object is -y):")
    lines += [f"{p.name}: x {p.low.x:.0f} to {p.high.x:.0f}, front y {p.low.y:.0f}, back y {p.high.y:.0f}, "
              f"z {p.low.z:.0f} to {p.high.z:.0f}" for p in parts[:MAX_ROWS]]
    if len(parts) > MAX_ROWS:
        lines.append(f"... and {len(parts) - MAX_ROWS} more parts")
    return "\n".join(lines)
