"""Blender integration. All RNA and viewport updates run on the main thread."""

import json
import math
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import ClassVar

import bpy
import gpu
import numpy as np
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy.types import Operator, Panel, PropertyGroup, UIList
from bpy_extras.io_utils import ExportHelper, ImportHelper
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from . import model
from .solver import View, camera_matrix, fit, project, visible

ANGLES = {
    "FRONT": (0, 0),
    "LEFT": (-88, 0),
    "RIGHT": (88, 0),
    "L34": (-45, 0),
    "R34": (45, 0),
    "ABOVE": (0, 40),
    "BELOW": (0, -40),
}
LABELS = [
    "Front",
    "Left profile",
    "Right profile",
    "Left 3/4",
    "Right 3/4",
    "Above",
    "Below",
]
K = 21
_handle = None
_busy = False


def active(s):
    return s.refs[s.index] if 0 <= s.index < len(s.refs) else None


def sync(r):
    if r.camera and r.image:
        r.camera.matrix_world = Matrix(camera_matrix(np.array(r.pose)).tolist())
        r.camera.data.lens = r.lens


def angle_changed(r, context):
    r.use_hint = False
    r.pose[:2] = [math.radians(x) for x in ANGLES[r.angle]]
    sync(r)


def show(s, context):
    r = active(s)
    if not r or not r.camera or not r.image:
        return
    scene = context.scene
    scene.camera = r.camera
    scene.render.resolution_x, scene.render.resolution_y = r.image.size
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    sync(r)
    if context.area and context.area.type == "VIEW_3D":
        space = context.space_data
        space.camera = r.camera
        space.region_3d.view_perspective = "CAMERA"


class OHBPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    python: StringProperty(name="Detector Python", subtype="FILE_PATH")
    task: StringProperty(name="Face Landmarker model", subtype="FILE_PATH")

    def draw(self, context):
        self.layout.prop(self, "python")
        self.layout.prop(self, "task")


class Pin(PropertyGroup):
    uid: StringProperty()
    vertex: IntProperty(min=0)
    xy: FloatVectorProperty(size=2)
    weight: FloatProperty(name="Pin weight", default=1, min=0, max=10)
    enabled: BoolProperty(name="Use pin", default=True)
    automatic: BoolProperty()


class Ref(PropertyGroup):
    image: PointerProperty(type=bpy.types.Image)
    camera: PointerProperty(type=bpy.types.Object)
    pins: CollectionProperty(type=Pin)
    selected: IntProperty(default=-1)
    enabled: BoolProperty(name="Use reference", default=True)
    weight: FloatProperty(name="Reference weight", default=1, min=0, max=10)
    lens: FloatProperty(
        name="Focal length (mm)",
        default=55,
        min=10,
        max=600,
        update=lambda self, ctx: sync(self),
    )
    angle: EnumProperty(
        name="View",
        items=[(k, v, "") for k, v in zip(ANGLES, LABELS)],
        update=angle_changed,
    )
    pose: FloatVectorProperty(size=6, default=(0, 0, 0, 0, 0, 0.5))
    rms: FloatProperty(default=-1)
    hint: FloatProperty(default=0.0)
    use_hint: BoolProperty(name="Use detected yaw")


class State(PropertyGroup):
    head: PointerProperty(type=bpy.types.Object)
    base: PointerProperty(type=bpy.types.Mesh)
    refs: CollectionProperty(type=Ref)
    index: IntProperty(default=0, update=show)
    coeff: FloatVectorProperty(size=K)
    stiffness: FloatProperty(name="Geometry stiffness", default=1, min=0.01, max=100)
    symmetry: FloatProperty(name="Symmetry strength", default=1, min=0, max=100)
    locked: BoolProperty(name="Lock cameras")
    overlay: BoolProperty(name="Show projected pins", default=True)
    old_camera: PointerProperty(type=bpy.types.Object)
    old_render: FloatVectorProperty(size=4)


def vertices(mesh):
    a = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float)


def triangles(mesh):
    a = np.empty(len(mesh.polygons) * 3, np.int32)
    mesh.polygons.foreach_get("vertices", a)
    return a.reshape(-1, 3)


def geometry(s):
    if not s.head or not s.base or s.head.mode != "OBJECT":
        raise ValueError("Create a head and use Object Mode")
    v = vertices(s.head.data)
    if len(v) != len(s.base.vertices) or len(s.head.data.polygons) != len(
        s.base.polygons
    ):
        raise ValueError("Head topology has changed")
    return v, triangles(s.base)


def put(s, v, c):
    s.coeff = c.tolist()
    s.head.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
    s.head.data.update()


def create(s, v, f):
    if s.head:
        raise ValueError("Delete the current head first")
    model.validate(v, f)
    mesh = bpy.data.meshes.new("OHB Head")
    mesh.from_pydata(v.tolist(), [], f.tolist())
    mesh.update()
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    s.base = mesh.copy()
    s.head = bpy.data.objects.new("OHB Head", mesh)
    bpy.context.scene.collection.objects.link(s.head)
    s.head.show_wire = False
    s.head.display_type = "WIRE"
    s.head.lock_location = s.head.lock_rotation = s.head.lock_scale = (True,) * 3
    s.coeff = [0.0] * K


def add_image(context, s, path):
    image = bpy.data.images.load(str(path), check_existing=True)
    if not min(image.size):
        raise ValueError("Cannot load image")
    if not s.refs:
        render = context.scene.render
        s.old_render = (
            render.resolution_x,
            render.resolution_y,
            render.pixel_aspect_x,
            render.pixel_aspect_y,
        )
        s.old_camera = context.scene.camera
    data = bpy.data.cameras.new("OHB " + image.name)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36
    data.clip_start = 0.005
    data.show_background_images = True
    bg = data.background_images.new()
    bg.image = image
    bg.alpha = 1.0
    obj = bpy.data.objects.new(data.name, data)
    obj.lock_location = obj.lock_rotation = obj.lock_scale = (True,) * 3
    context.scene.collection.objects.link(obj)
    r = s.refs.add()
    r.image, r.camera = image, obj
    r.pose[5] = max(0.22, 0.29 * r.lens / 36 * image.size[0] / image.size[1])
    s.index = len(s.refs) - 1
    return r


def remove_image(context, s):
    r = active(s)
    if not r:
        return
    obj = r.camera
    s.refs.remove(s.index)
    if obj:
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data and not data.users:
            bpy.data.cameras.remove(data)
    s.index = max(0, min(s.index, len(s.refs) - 1))
    if not s.refs:
        context.scene.camera = s.old_camera
        render = context.scene.render
        x, y, a, b = s.old_render
        render.resolution_x, render.resolution_y = int(x), int(y)
        render.pixel_aspect_x, render.pixel_aspect_y = a, b


def view(r):
    if not r.image or not r.camera or not min(r.image.size):
        raise ValueError("Restore the missing reference or camera")
    return View(
        tuple(r.image.size),
        r.lens * r.image.size[0] / 36,
        np.array(r.pose),
        np.array([p.vertex for p in r.pins], int),
        np.array([p.xy[:] for p in r.pins], float).reshape(-1, 2),
        np.array([p.weight if p.enabled else 0 for p in r.pins], float),
        r.weight,
        r.enabled,
        r.hint
        if r.use_hint
        and any(p.automatic and p.enabled and p.weight > 0 for p in r.pins)
        else np.nan,
    )


def diagnostics(s):
    v, f = geometry(s)
    for r in s.refs:
        w = view(r)
        mask = w.active() & visible(v, f, w, w.ids)
        e = project(v[w.ids[mask]], w) - w.pixels[mask]
        r.rms = float(np.mean(np.sum(e**2, axis=1)) ** 0.5) if len(e) else -1.0


def add_pin(r, idx, xy, auto=False):
    p = r.pins.add()
    p.uid = uuid.uuid4().hex
    p.vertex, p.xy, p.automatic = int(idx), tuple(xy), auto
    r.selected = len(r.pins) - 1
    return p


class OHB_OT_images(Operator, ImportHelper):
    bl_idname = "ohb.images"
    bl_label = "Add Images"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.webp", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    directory: StringProperty(subtype="DIR_PATH")

    def execute(self, context):
        s = context.scene.ohb
        for path in [Path(self.directory) / f.name for f in self.files] or [
            Path(self.filepath)
        ]:
            try:
                add_image(context, s, path)
            except (ValueError, RuntimeError) as exc:
                self.report({"WARNING"}, str(exc))
        return {"FINISHED"}


class OHB_OT_import(Operator, ImportHelper):
    bl_idname = "ohb.import_base"
    bl_label = "Import Base Mesh"
    bl_options: ClassVar[set[str]] = {"REGISTER", "UNDO"}
    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})

    def execute(self, context):
        try:
            create(context.scene.ohb, *model.load_obj(self.filepath))
            return {"FINISHED"}
        except (ValueError, OSError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class OHB_OT_action(Operator):
    bl_idname = "ohb.action"
    bl_label = "Head Editing"
    bl_options: ClassVar[set[str]] = {"UNDO"}
    action: StringProperty()

    def execute(self, context):
        s = context.scene.ohb
        r = active(s)
        if self.action == "create":
            create(s, *model.neutral())
        elif self.action == "refresh":
            diagnostics(s)
        elif self.action == "delete":
            while s.refs:
                remove_image(context, s)
            obj, base = s.head, s.base
            s.head, s.base = None, None
            if obj:
                mesh = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
            if base and not base.users:
                bpy.data.meshes.remove(base)
        elif self.action == "reset":
            put(s, vertices(s.base), np.zeros(K))
            diagnostics(s)
        elif self.action == "camera":
            show(s, context)
        elif self.action == "remove":
            remove_image(context, s)
        elif self.action == "clear":
            r.pins.clear()
            r.selected = -1
            r.rms = -1
        elif self.action == "unpin" and 0 <= r.selected < len(r.pins):
            r.pins.remove(r.selected)
            r.selected = len(r.pins) - 1
            diagnostics(s)
        return {"FINISHED"}


# Approximate neutral anatomical anchors in millimetres for the optional detector.
ANCHORS = {
    1: (0, -121, -21),
    168: (0, -99, 9),
    2: (0, -105, -30),
    10: (0, -72, 74),
    33: (-45, -78, 5),
    133: (-16, -85, 4),
    362: (16, -85, 4),
    263: (45, -78, 5),
    70: (-44, -83, 21),
    107: (-16, -91, 24),
    336: (16, -91, 24),
    300: (44, -83, 21),
    98: (-15, -99, -25),
    327: (15, -99, -25),
    61: (-25, -86, -51),
    291: (25, -86, -51),
    0: (0, -96, -46),
    17: (0, -94, -57),
    152: (0, -65, -105),
    234: (-71, -20, -12),
    454: (71, -20, -12),
    172: (-52, -38, -73),
    397: (52, -38, -73),
}


def align(s, r, detection):
    points = np.asarray(detection["points"])
    v, f = geometry(s)
    base = vertices(s.base)
    for i in reversed(range(len(r.pins))):
        if r.pins[i].automatic:
            r.pins.remove(i)
    w = view(r)
    if not s.locked and not r.pins:
        r.hint = detection["yaw"]
        r.use_hint = True
        r.pose[0], r.pose[1] = r.hint, detection["pitch"]
        w = view(r)
        face_height = np.linalg.norm(points[10] - points[152])
        # Align the observed face centre to the projected brow/chin midpoint.
        # Off-axis views move this midpoint away from the head origin.
        axis = camera_matrix(w.pose)[:3, 2]
        anchors = np.array([ANCHORS[10], ANCHORS[152]]) * 0.001
        r.pose[5] = np.clip(
            w.focal * 0.18 / max(face_height, 1) + anchors.mean(0) @ axis, 0.2, 12.0
        )
        r.pose[3] = r.pose[4] = 0.0
        w = view(r)
        err = points[[10, 152]] - project(anchors, w)
        shift = (err * (r.pose[5] - anchors @ axis)[:, None]).mean(0) / w.focal
        r.pose[3], r.pose[4] = float(shift[0]), -float(shift[1])
        sync(r)
        w = view(r)
    idx = [np.linalg.norm(base * 1000 - a, axis=1).argmin() for a in ANCHORS.values()]
    used = set(w.ids)
    count = 0
    for key, i, seen in zip(ANCHORS, idx, visible(v, f, w, idx)):
        xy = points[key]
        if seen and i not in used and np.all(xy >= 0) and np.all(xy < w.size):
            p = add_pin(r, i, xy, True)
            p.weight = 0.5
            used.add(i)
            count += 1
    diagnostics(s)
    return count


def settings(s, action):
    return {
        "initial": list(s.coeff),
        "stiffness": s.stiffness,
        "symmetry": s.symmetry,
        "locked": s.locked,
        "camera_only": action == "camera",
    }


def snapshot(s, refs, action, folder):
    current, f = geometry(s)
    arrays = {}
    for j, r in enumerate(refs):
        for key, value in vars(view(r)).items():
            arrays[f"{j}_{key}"] = value
    np.savez(
        folder / "input.npz",
        base=vertices(s.base),
        faces=f,
        current=current,
        count=len(refs),
        settings=json.dumps(settings(s, action)),
        **arrays,
    )


def apply_fit(s, refs, folder):
    with np.load(folder / "output.npz", allow_pickle=False) as data:
        put(s, data["v"], data["c"])
        for r, p in zip(refs, data["p"]):
            r.pose = p.tolist()
            sync(r)
    diagnostics(s)


def interpreter():
    root = Path(bpy.utils.resource_path("LOCAL")) / "python" / "bin"
    py = root / (
        "python.exe"
        if sys.platform == "win32"
        else f"python{sys.version_info.major}.{sys.version_info.minor}"
    )
    if not py.is_file():
        raise ValueError("Blender's bundled Python executable is missing")
    return str(py)


class OHB_OT_fit(Operator):
    bl_idname = "ohb.fit"
    bl_label = "Reconstruct Head"
    bl_options: ClassVar[set[str]] = {"UNDO"}
    action: StringProperty(default="all")

    def execute(self, context):
        global _busy
        if _busy:
            return {"CANCELLED"}
        s = context.scene.ohb
        self.temp = tempfile.TemporaryDirectory(prefix="ohb_")
        folder = Path(self.temp.name)
        try:
            self.head_id = s.head.as_pointer()
            self.index = s.index
            args = [
                interpreter(),
                "-I",
                str(Path(__file__).with_name("worker.py")),
                str(folder),
            ]
            if self.action == "detect":
                prefs = context.preferences.addons[__package__].preferences
                if not all(Path(p).is_file() for p in (prefs.python, prefs.task)):
                    raise ValueError(
                        "Set detector Python and model in add-on preferences"
                    )
                args[0] = prefs.python
                args.extend([bpy.path.abspath(active(s).image.filepath), prefs.task])
            else:
                refs = list(s.refs) if self.action == "all" else [active(s)]
                snapshot(s, refs, self.action, folder)
            self.proc = subprocess.Popen(
                args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        except (ValueError, OSError) as exc:
            self.temp.cleanup()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _busy = True
        self.timer = context.window_manager.event_timer_add(0.08, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        global _busy
        if event.type == "ESC":
            self.proc.kill()
            self.proc.wait()
        elif event.type in {
            "MIDDLEMOUSE",
            "WHEELUPMOUSE",
            "WHEELDOWNMOUSE",
            "MOUSEMOVE",
            "TRACKPADPAN",
            "TRACKPADZOOM",
            "NDOF_MOTION",
        }:
            return {"PASS_THROUGH"}
        elif event.type != "TIMER" or self.proc.poll() is None:
            return {"RUNNING_MODAL"}
        context.window_manager.event_timer_remove(self.timer)
        _busy = False
        folder = Path(self.temp.name)
        try:
            if event.type == "ESC":
                return {"CANCELLED"}
            if self.proc.returncode:
                error = folder / "error.txt"
                raise ValueError(
                    error.read_text(encoding="utf-8")
                    if error.exists()
                    else "Check Python and installed packages"
                )
            s = context.scene.ohb
            if (
                not s.head
                or s.head.as_pointer() != self.head_id
                or s.index != self.index
            ):
                raise ValueError("Session changed during fit")
            if self.action == "detect":
                points = json.loads(
                    (folder / "points.json").read_text(encoding="utf-8")
                )
                count = align(s, active(s), points)
                self.report(
                    {"INFO"}, f"{count} visible anchors. Review and fit the camera"
                )
            else:
                apply_fit(
                    s, list(s.refs) if self.action == "all" else [active(s)], folder
                )
            return {"FINISHED"}
        except (ValueError, OSError, IndexError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            self.temp.cleanup()
            if context.area:
                context.area.tag_redraw()


def export(context, path, fbx):
    s = context.scene.ohb
    v, f = geometry(s)
    model.validate(v, f)
    bvh = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    if any(not set(f[i]).intersection(f[j]) for i, j in bvh.overlap(bvh)):
        raise ValueError(
            "Self-intersection detected. Increase stiffness or review pins"
        )
    if not fbx:
        model.save_obj(path, v, f)
        return
    selected = list(context.selected_objects)
    current = context.view_layer.objects.active
    try:
        for obj in selected:
            obj.select_set(False)
        s.head.select_set(True)
        context.view_layer.objects.active = s.head
        result = bpy.ops.export_scene.fbx(
            filepath=path,
            use_selection=True,
            object_types={"MESH"},
            use_mesh_modifiers=False,
            axis_forward="-Y",
            axis_up="Z",
            apply_unit_scale=True,
            bake_anim=False,
            mesh_smooth_type="FACE",
        )
        if "FINISHED" not in result:
            raise ValueError("FBX export failed")
    finally:
        s.head.select_set(False)
        for obj in selected:
            obj.select_set(True)
        context.view_layer.objects.active = current


class OHB_OT_export(Operator, ExportHelper):
    bl_idname = "ohb.export"
    bl_label = "Export Head"
    fbx: BoolProperty(options={"HIDDEN"})
    filename_ext = ".obj"

    def invoke(self, context, event):
        self.filename_ext = ".fbx" if self.fbx else ".obj"
        self.filepath = "head" + self.filename_ext
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        try:
            export(context, self.filepath, self.fbx)
            return {"FINISHED"}
        except (ValueError, OSError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


def screen_map(context, r):
    region = next((reg for reg in context.area.regions if reg.type == "WINDOW"), None)
    rv = context.space_data.region_3d
    if (
        not region
        or rv.view_perspective != "CAMERA"
        or context.space_data.camera != r.camera
    ):
        return None
    corners = [
        location_3d_to_region_2d(region, rv, r.camera.matrix_world @ p)
        for p in r.camera.data.view_frame(scene=context.scene)
    ]
    if None in corners:
        return None
    pts = np.array([tuple(p) for p in corners])
    lo, hi = pts.min(0), pts.max(0)
    return (
        region,
        np.array([lo[0], hi[1]]),
        (hi - lo) * [1, -1] / np.array(r.image.size),
    )


def draw_overlay():
    ctx = bpy.context
    s = ctx.scene.ohb
    r = active(s)
    if not (
        s.overlay
        and s.head
        and r
        and r.camera
        and r.image
        and min(r.image.size)
        and r.pins
    ):
        return
    mapping = screen_map(ctx, r)
    if not mapping:
        return
    _, origin, scale = mapping
    w = view(r)
    if max(w.ids) >= len(s.head.data.vertices):
        return
    v = np.array([s.head.data.vertices[int(i)].co[:] for i in w.ids])
    projected = project(v, w)
    a, b = origin + w.pixels * scale, origin + projected * scale
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    def draw(kind, pts, color):
        if len(pts):
            batch = batch_for_shader(
                shader, kind, {"pos": [(float(x), float(y), 0.0) for x, y in pts]}
            )
            shader.bind()
            shader.uniform_float("color", color)
            batch.draw(shader)

    bad = np.linalg.norm(w.pixels - projected, axis=1) > 6
    try:
        draw("LINES", np.stack([a, b], axis=1).reshape(-1, 2), (0.85, 0.85, 0.85, 1.0))
        gpu.state.point_size_set(9)
        draw("POINTS", a[~w.active()], (0.45, 0.45, 0.45, 1.0))
        draw("POINTS", a[w.active() & bad], (1.0, 0.09, 0.035, 1.0))
        draw("POINTS", a[w.active() & ~bad], (0.1, 1.0, 0.4, 1.0))
        gpu.state.point_size_set(5)
        draw("POINTS", b, (0.08, 0.7, 1.0, 1.0))
    finally:
        gpu.state.point_size_set(1)


class OHB_OT_pins(Operator):
    """Select a surface vertex and drag to the photo. Right-click removes a pin"""

    bl_idname = "ohb.pins"
    bl_label = "Edit Pins"
    bl_options: ClassVar[set[str]] = {"UNDO", "BLOCKING"}

    def invoke(self, context, event):
        s = context.scene.ohb
        show(s, context)
        s.overlay = True
        self.drag = False
        self.last = 0.0
        context.area.header_text_set(
            "Drag a vertex or pin  |  Right-click to remove  |  Esc to exit"
        )
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def finish(self, context):
        context.area.header_text_set(None)
        context.area.tag_redraw()

    def modal(self, context, event):
        s = context.scene.ohb
        r = active(s)
        if event.type in {"ESC", "RET"} or not r:
            if self.drag and r:
                r.pins[r.selected].xy = self.original
                put(s, self.v, self.c)
                if self.created:
                    r.pins.remove(r.selected)
                    r.selected = len(r.pins) - 1
            self.finish(context)
            return {"CANCELLED"}
        if event.type not in {"LEFTMOUSE", "RIGHTMOUSE", "MOUSEMOVE"}:
            return {"PASS_THROUGH"} if not self.drag else {"RUNNING_MODAL"}
        mapping = screen_map(context, r)
        if not mapping:
            return {"RUNNING_MODAL"}
        region, origin, scale = mapping
        mouse = np.array([event.mouse_x - region.x, event.mouse_y - region.y])
        xy = (mouse - origin) / scale
        if not self.drag and event.value == "PRESS":
            w = view(r)
            if np.any(xy < 0) or np.any(xy > w.size):
                self.finish(context)
                return {"CANCELLED"}
            distances = np.linalg.norm((w.pixels - xy) * scale, axis=1)
            near = len(distances) and distances.min() < 13
            if event.type == "RIGHTMOUSE":
                if near:
                    r.pins.remove(int(distances.argmin()))
                    r.selected = len(r.pins) - 1
                    diagnostics(s)
                    self.finish(context)
                    return {"FINISHED"}
                return {"RUNNING_MODAL"}
            self.v, f = geometry(s)
            self.c = np.array(s.coeff)
            self.created = not near
            if near:
                r.selected = int(distances.argmin())
            else:
                proj = project(self.v, w)
                d = np.linalg.norm((proj - xy) * scale, axis=1)
                candidates = np.argsort(d)[:16]
                ok = visible(self.v, f, w, candidates) & (d[candidates] < 25)
                if not ok.any():
                    self.report({"INFO"}, "Click closer to a visible mesh vertex")
                    return {"RUNNING_MODAL"}
                i = candidates[ok][0]
                add_pin(r, i, proj[i])
            self.original = r.pins[r.selected].xy[:]
            self.base = vertices(s.base)
            self.modes = model.basis(self.base)
            self.views = [view(ref) for ref in s.refs]
            for other in self.views:
                other.weights[~visible(self.v, f, other, other.ids)] = 0.0
            self.drag = True
        if self.drag:
            p = r.pins[r.selected]
            p.xy = np.clip(xy, 0, r.image.size).tolist()
            self.views[s.index].pixels[r.selected] = p.xy[:]
            if time.monotonic() - self.last > 0.045:
                if any(w.active().any() for w in self.views):
                    v, c, _ = fit(
                        self.base,
                        self.views,
                        initial=self.c,
                        stiffness=s.stiffness,
                        symmetry=s.symmetry,
                        locked=True,
                        preview=True,
                        modes=self.modes,
                    )
                    put(s, v, c)
                self.last = time.monotonic()
            context.area.tag_redraw()
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                p.automatic = False
                self.finish(context)
                if any(w.active().any() for w in self.views):
                    bpy.ops.ohb.fit(action="all")
                return {"FINISHED"}
        return {"RUNNING_MODAL"}


class OHB_UL_refs(UIList):
    def draw_item(
        self, context, layout, data, item, icon, active_data, active_propname, index
    ):
        layout.prop(item, "enabled", text="")
        layout.label(text=item.image.name if item.image else "Missing")
        if item.rms >= 0:
            layout.label(text=f"{item.rms:.1f} px")


class OHB_PT_main(Panel):
    bl_label = "OpenHeadBuilder"
    bl_idname = "OHB_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OpenHeadBuilder"

    def draw(self, context):
        s = context.scene.ohb
        r = active(s)
        layout = self.layout
        if _busy:
            layout.label(text="Computing… Esc cancels", icon="TIME")
            layout.enabled = False

        def section(name):
            box = layout.box()
            box.label(text=name)
            return box

        def button(row, text, action, op="ohb.action"):
            row.operator(op, text=text).action = action

        box = section("Head")
        if not s.head:
            if s.refs or s.base:
                button(box, "Clear Orphaned Session", "delete")
                return
            button(box, "Create Head", "create")
            box.operator("ohb.import_base")
            return
        box.prop(s.head, "display_type", text="Display")
        button(box, "Reset Geometry", "reset")
        button(box, "Delete Head", "delete")
        box = section("References")
        box.operator("ohb.images")
        if r:
            box.template_list("OHB_UL_refs", "", s, "refs", s, "index", rows=3)
            box.prop(r, "weight")
            button(box, "Remove Image", "remove")
            box.label(text="Camera Settings")
            box.prop(r, "angle")
            box.prop(r, "lens")
            if any(p.automatic for p in r.pins):
                box.prop(r, "use_hint")
            button(box, "View through Camera", "camera")
            box = section("Landmarks")
            button(box, "Auto Detect", "detect", "ohb.fit")
            box.operator("ohb.pins", text="Add Pin / Move Pin")
            box.prop(s, "overlay")
            if 0 <= r.selected < len(r.pins):
                p = r.pins[r.selected]
                box.label(text=f"Vertex {p.vertex} · {len(r.pins)} pins")
                box.prop(p, "enabled")
                box.prop(p, "weight")
                button(box, "Remove Pin", "unpin")
            button(box, "Reset Pins", "clear")
            box = section("Reconstruction")
            box.prop(s, "locked")
            box.prop(s, "stiffness")
            box.prop(s, "symmetry")
            row = box.row()
            row.enabled = not s.locked
            button(row, "Fit Camera", "camera", "ohb.fit")
            button(box, "Fit Current View", "current", "ohb.fit")
            button(box, "Fit All Views", "all", "ohb.fit")
            button(box, "Refresh Errors", "refresh")
            button(box, "Reset Shape", "reset")
        box = section("Export")
        row = box.row()
        row.operator("ohb.export", text="Export OBJ").fbx = False
        row.operator("ohb.export", text="Export FBX").fbx = True


classes = (
    OHBPreferences,
    Pin,
    Ref,
    State,
    OHB_OT_images,
    OHB_OT_import,
    OHB_OT_action,
    OHB_OT_fit,
    OHB_OT_export,
    OHB_OT_pins,
    OHB_UL_refs,
    OHB_PT_main,
)


def register():
    global _handle
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.ohb = PointerProperty(type=State)
    if not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(
            draw_overlay, (), "WINDOW", "POST_PIXEL"
        )


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    del bpy.types.Scene.ohb
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
