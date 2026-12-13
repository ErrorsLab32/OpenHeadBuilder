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
from .direct import apply_handle
from .solver import View, camera_matrix, fit, predicted, project, usable, visible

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
K = model.K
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
    r.prior = r.pose[:3]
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
    edit_order: IntProperty(default=0, min=0)
    radius_mm: FloatProperty(default=18, min=3, max=80)
    side: IntProperty(default=0, min=-2, max=2)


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
    prior: FloatVectorProperty(name="Pose estimate", size=3, subtype="EULER")
    stabilize: BoolProperty(name="Stabilize pose")
    use_hint: BoolProperty(name="Use detected yaw")


class State(PropertyGroup):
    head: PointerProperty(type=bpy.types.Object)
    base: PointerProperty(type=bpy.types.Mesh)
    eye_a: PointerProperty(type=bpy.types.Object)
    eye_b: PointerProperty(type=bpy.types.Object)
    show_eyes: BoolProperty(default=False)
    refs: CollectionProperty(type=Ref)
    index: IntProperty(default=0, update=show)
    shape_data: StringProperty(default="")
    drag_mode: EnumProperty(
        name="Pin drag",
        items=[
            (
                "DIRECT",
                "Direct",
                "Move the local surface immediately at fixed camera depth",
            ),
            ("FIT", "Fit", "Refit the whole head from all active views after release"),
        ],
        default="DIRECT",
    )
    radius_mm: FloatProperty(
        name="Radius (mm)",
        default=18.0,
        min=3.0,
        max=80.0,
        precision=1,
        description="Local falloff radius. Long drags automatically use a wider area",
    )

    @property
    def coeff(self):
        return json.loads(self.shape_data) if self.shape_data else [0.0] * K

    @coeff.setter
    def coeff(self, value):
        self.shape_data = json.dumps(list(value), allow_nan=False)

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


def eye_guides(s, v):
    """Optional independent display geometry. Excluded from the skin export."""
    import bmesh

    for flip, field in enumerate(("eye_a", "eye_b")):
        eye = getattr(s, field)
        if not s.show_eyes:
            if eye:
                mesh = eye.data
                bpy.data.objects.remove(eye, do_unlink=True)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
            continue
        if not eye:
            mesh = bpy.data.meshes.new("OHB Eye Guide")
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=48, radius=0.0135)
            bm.to_mesh(mesh)
            bm.free()
            eye = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.scene.collection.objects.link(eye)
            eye.hide_select = True
            setattr(s, field, eye)
            for title, color in [
                ("Sclera", (0.48, 0.455, 0.423, 1)),
                ("Iris", (0.105, 0.077, 0.055, 1)),
                ("Pupil", (0.018, 0.014, 0.013, 1)),
            ]:
                name = "OHB Guide " + title
                mat = bpy.data.materials.get(name)
                if mat is None:
                    mat = bpy.data.materials.new(name)
                    mat.diffuse_color = color
                    mat.roughness = 0.45
                mesh.materials.append(mat)
            for face in mesh.polygons:
                face.use_smooth = True
                x, y, z = face.center
                dist = math.hypot(x, z)
                if y < 0 and dist < 0.0057:
                    face.material_index = 2 if dist < 0.0026 or dist > 0.00525 else 1
        center = (v[model.vertex(1, flip)] + v[model.vertex(44, flip)]) * 0.5
        eye.location = (center + [0, 0.0142, 0]).tolist()
        eye.rotation_euler.x = -0.1


def put(s, v, c):
    s.coeff = c.tolist()
    s.head.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
    s.head.data.update()
    if s.show_eyes:
        eye_guides(s, v)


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
        np.asarray([p.side for p in r.pins], int),
        tuple(r.prior) if r.stabilize else (np.nan,) * 3,
    )


def diagnostics(s):
    v, f = geometry(s)
    for r in s.refs:
        w = view(r)
        uv = predicted(v, f, w)
        mask = usable(v, f, w) & np.isfinite(uv).all(1)
        e = uv[mask] - w.pixels[mask]
        r.rms = float(np.mean(np.sum(e**2, axis=1)) ** 0.5) if len(e) else -1.0


def handles(s, skip=""):
    """Read handles in edit order, independent of the selected reference."""
    items = []
    for r in s.refs:
        for i, p in enumerate(r.pins):
            if p.edit_order and p.uid != skip:
                items.append((p.edit_order, r, i))
    return sorted(items, key=lambda item: item[0])


def enabled_handle(r, p):
    return r.enabled and p.enabled and r.weight > 0 and p.weight > 0


def local_surface(s, positions, faces, skip=""):
    result = positions
    protected = set()
    for _, r, i in handles(s, skip):
        p = r.pins[i]
        if not enabled_handle(r, p):
            continue
        w = view(r)
        result, _ = apply_handle(result, faces, w, i, p.radius_mm * 0.001, protected)
        if not p.side:
            protected.add(p.vertex)
    return result


def rebuild(s):
    base = vertices(s.base)
    coeff = np.asarray(s.coeff)
    shape = model.deform(base, model.basis(base), coeff)
    put(s, local_surface(s, shape, triangles(s.base)), coeff)


def discard_edits(s):
    for _, r, i in handles(s):
        r.pins[i].edit_order = 0


def remove_pin(s, r, i):
    local = r.pins[i].edit_order
    r.pins.remove(i)
    r.selected = min(i, len(r.pins) - 1)
    if local:
        rebuild(s)
    diagnostics(s)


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
        elif self.action == "eyes":
            v, _ = geometry(s)
            if not s.show_eyes and (
                len(v) != len(model.assets()["base"])
                or not np.allclose(vertices(s.base), model.assets()["base"])
            ):
                self.report({"WARNING"}, "Eye guides require the built-in HM08 head")
                return {"CANCELLED"}
            s.show_eyes = not s.show_eyes
            eye_guides(s, v)
        elif self.action == "refresh":
            if handles(s):
                rebuild(s)
            diagnostics(s)
        elif self.action == "delete":
            s.show_eyes = False
            eye_guides(s, None)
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
        elif self.action == "clear_edits":
            discard_edits(s)
            rebuild(s)
            diagnostics(s)
        elif self.action == "reset":
            discard_edits(s)
            put(s, vertices(s.base), np.zeros(K))
            diagnostics(s)
        elif self.action == "camera":
            show(s, context)
        elif self.action == "remove":
            edited = any(p.edit_order for p in r.pins)
            remove_image(context, s)
            if edited:
                rebuild(s)
                diagnostics(s)
        elif self.action == "clear":
            edited = any(p.edit_order for p in r.pins)
            r.pins.clear()
            if edited:
                rebuild(s)
                diagnostics(s)
            r.selected = -1
            r.rms = -1
        elif self.action == "unpin" and 0 <= r.selected < len(r.pins):
            remove_pin(s, r, r.selected)
        return {"FINISHED"}


def align(s, r, detection):
    points = np.asarray(detection["points"])
    v, f = geometry(s)
    base = vertices(s.base)
    mapping = model.landmarks(base)
    if detection.get("reflected", False):
        raw = model.landmarks(model.assets()["base"])
        by_vertex = {v: j for j, v in raw.items()}
        points = points.copy()
        source = points.copy()
        for key, idx in raw.items():
            paired = by_vertex[model.assets()["mirror"][idx]]
            x, y = source[paired]
            points[key] = [r.image.size[0] - x, y]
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
        anchors = base[[mapping[10], mapping[152]]]
        r.pose[5] = np.clip(
            w.focal * np.linalg.norm(anchors[0] - anchors[1]) / max(face_height, 1)
            + anchors.mean(0) @ axis,
            0.2,
            12.0,
        )
        r.pose[3] = r.pose[4] = 0.0
        w = view(r)
        err = points[[10, 152]] - project(anchors, w)
        shift = (err * (r.pose[5] - anchors @ axis)[:, None]).mean(0) / w.focal
        r.pose[3], r.pose[4] = float(shift[0]), -float(shift[1])
        sync(r)
        w = view(r)
    idx = list(mapping.values())
    used = set(w.ids)
    count = 0
    for key, i, seen in zip(mapping, idx, visible(v, f, w, idx)):
        xy = points[key]
        # Face oval landmarks are view-dependent and cannot be fixed vertex pins.
        if key in {234, 454, 93, 323, 132, 361, 172, 397, 149, 378}:
            continue
        if seen and i not in used and np.all(xy >= 0) and np.all(xy < w.size):
            p = add_pin(r, i, xy, True)
            p.weight = (
                0.2
                if key
                in {
                    10,
                    70,
                    300,
                    105,
                    334,
                    107,
                    336,
                    234,
                    454,
                    93,
                    323,
                    132,
                    361,
                    172,
                    397,
                    149,
                    378,
                }
                else 0.8
            )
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
    if handles(s):
        base = vertices(s.base)
        shape = model.deform(base, model.basis(base), np.asarray(s.coeff))
        arrays["offset"] = (
            current - shape
            if action == "camera"
            else local_surface(s, shape, f) - shape
        )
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
        if handles(s) and not bool(data["camera_only"]):
            rebuild(s)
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
    projected = predicted(vertices(s.head.data), triangles(s.base), w)
    projected = np.where(np.isfinite(projected), projected, w.pixels)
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
        draw("POINTS", a[w.active() & (w.sides != 0)], (1.0, 0.55, 0.02, 1.0))
        direct = np.array([p.edit_order > 0 for p in r.pins])
        draw("POINTS", a[direct & w.active()], (1.0, 0.24, 0.76, 1.0))
        gpu.state.point_size_set(5)
        draw("POINTS", b, (0.08, 0.7, 1.0, 1.0))
    finally:
        gpu.state.point_size_set(1)


class OHB_OT_pins(Operator):
    """Select a surface vertex and drag to the photo. Right-click removes a pin"""

    bl_idname = "ohb.pins"
    bl_label = "Edit Pins"
    bl_options: ClassVar[set[str]] = {"UNDO", "BLOCKING"}

    contour: BoolProperty(default=False)

    def invoke(self, context, event):
        s = context.scene.ohb
        show(s, context)
        s.overlay = True
        self.drag = False
        self.last = 0.0
        context.area.header_text_set(
            "Click the outline, Shift for top or bottom"
            if self.contour
            else "Drag a pin or vertex  |  Ctrl creates a new pin  |  Right-click removes  |  Esc cancels"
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
        if (
            self.drag
            and self.direct
            and event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE"}
        ):
            self.radius = float(
                np.clip(
                    self.radius * (1.15 if event.type == "WHEELUPMOUSE" else 1 / 1.15),
                    3,
                    80,
                )
            )
            self.changed = True
        elif event.type not in {"LEFTMOUSE", "RIGHTMOUSE", "MOUSEMOVE"}:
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
            near = len(distances) and distances.min() < 13 and not event.ctrl
            if event.type == "RIGHTMOUSE":
                if near:
                    remove_pin(s, r, int(distances.argmin()))
                    self.finish(context)
                    return {"FINISHED"}
                return {"RUNNING_MODAL"}
            self.v, f = geometry(s)
            self.c = np.array(s.coeff)
            self.created = not near
            if near:
                r.selected = int(distances.argmin())
            elif self.contour:
                axis = 1 if event.shift else 0
                pin = add_pin(r, 0, xy)
                pin.side = (axis + 1) * (1 if xy[axis] >= w.size[axis] / 2 else -1)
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
            pin = r.pins[r.selected]
            self.original = pin.xy[:]
            self.press = mouse
            self.grab_offset = np.asarray(self.original) - xy if near else np.zeros(2)
            self.base = vertices(s.base)
            self.modes = model.basis(self.base)
            self.faces = f
            self.direct = s.drag_mode == "DIRECT"
            self.radius = s.radius_mm
            self.changed = False
            if self.direct:
                self.w = view(r)
                if not self.w.active()[r.selected]:
                    self.report(
                        {"INFO"}, "Enable the reference and pin and use nonzero weights"
                    )
                    if self.created:
                        r.pins.remove(r.selected)
                        r.selected = len(r.pins) - 1
                    self.finish(context)
                    return {"CANCELLED"}
                self.protected = {
                    ref.pins[i].vertex
                    for _, ref, i in handles(s, pin.uid)
                    if not ref.pins[i].side and enabled_handle(ref, ref.pins[i])
                }
                self.start = self.v
                if pin.edit_order:
                    self.start = local_surface(
                        s, model.deform(self.base, self.modes, self.c), f, pin.uid
                    )
            else:
                self.views = [view(ref) for ref in s.refs]
                for other in self.views:
                    other.weights[~usable(self.v, f, other)] = 0.0
                self.offset = local_surface(
                    s, model.deform(self.base, self.modes, self.c), f, pin.uid
                ) - model.deform(self.base, self.modes, self.c)
            self.drag = True
        if self.drag:
            p = r.pins[r.selected]
            released = event.type == "LEFTMOUSE" and event.value == "RELEASE"
            self.changed |= np.linalg.norm(mouse - self.press) >= 2
            if not self.changed and not self.created:
                if released:
                    self.finish(context)
                    return {"FINISHED"}
                return {"RUNNING_MODAL"}
            p.xy = np.clip(xy + self.grab_offset, 0, r.image.size).tolist()
            if self.direct:
                self.w.pixels[r.selected] = p.xy[:]
                result, extent = apply_handle(
                    self.start,
                    self.faces,
                    self.w,
                    r.selected,
                    self.radius * 0.001,
                    self.protected,
                )
                put(s, result, self.c)
                if extent is None:
                    context.area.header_text_set(
                        "Move onto a scan line crossing the head"
                    )
                else:
                    context.area.header_text_set(
                        f"Direct · radius {extent * 1000:.1f} mm · Wheel adjusts radius · Esc cancels"
                    )
                if released:
                    self.finish(context)
                    if extent is None:
                        p.xy = self.original
                        put(s, self.v, self.c)
                        if self.created:
                            r.pins.remove(r.selected)
                            r.selected = len(r.pins) - 1
                        self.report(
                            {"WARNING"},
                            "No matching silhouette. Try closer to the head",
                        )
                        return {"CANCELLED"}
                    p.automatic = False
                    p.radius_mm = self.radius
                    s.radius_mm = self.radius
                    p.edit_order = (
                        max((order for order, _, _ in handles(s)), default=0) + 1
                    )
                    diagnostics(s)
                    return {"FINISHED"}
                context.area.tag_redraw()
                return {"RUNNING_MODAL"}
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
                        faces=self.faces,
                        offset=self.offset,
                    )
                    put(s, v, c)
                self.last = time.monotonic()
            context.area.tag_redraw()
            if event.type == "LEFTMOUSE" and event.value == "RELEASE":
                p.automatic = False
                p.edit_order = 0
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
        button(box, "Hide Eye Guides" if s.show_eyes else "Show Eye Guides", "eyes")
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
            box.prop(r, "stabilize")
            if r.stabilize:
                box.prop(r, "prior", text="Yaw / Tilt / Roll")
            if any(p.automatic for p in r.pins):
                box.prop(r, "use_hint")
            button(box, "View through Camera", "camera")
            box = section("Landmarks")
            button(box, "Auto Detect", "detect", "ohb.fit")
            box.row(align=True).prop(s, "drag_mode", expand=True)
            if s.drag_mode == "DIRECT":
                box.prop(s, "radius_mm", slider=True)
            box.operator("ohb.pins", text="Add Pin / Move Pin")
            box.operator("ohb.pins", text="Add Silhouette Pin").contour = True
            box.prop(s, "overlay")
            if 0 <= r.selected < len(r.pins):
                p = r.pins[r.selected]
                box.label(
                    text="Silhouette"
                    if p.side
                    else f"Vertex {p.vertex} · {len(r.pins)} pins"
                )
                box.prop(p, "enabled")
                box.prop(p, "weight")
                button(box, "Remove Pin", "unpin")
            if handles(s):
                button(box, "Clear Local Edits", "clear_edits")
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
