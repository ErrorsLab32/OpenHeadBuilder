"""Run in background Blender with factory startup and isolated user resources."""

import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
if not os.environ.get("BLENDER_USER_RESOURCES"):
    raise RuntimeError("Set BLENDER_USER_RESOURCES to an empty test directory")
archive = root / "dist/openheadbuilder-0.3.0.zip"
print("Extension path", bpy.utils.user_resource("EXTENSIONS"))
repo = next(
    r for r in bpy.context.preferences.extensions.repos if r.module == "user_default"
)
bpy.ops.extensions.package_install_files(
    filepath=str(archive), repo=repo.module, enable_on_install=True
)
pkg = importlib.import_module("bl_ext.user_default.openheadbuilder")
a = pkg.addon
assert bpy.ops.ohb.action(action="create") == {"FINISHED"}
s = bpy.context.scene.ohb
v, f = a.geometry(s)
assert len(v) == 4284
assert bpy.ops.ohb.action(action="eyes") == {"FINISHED"}
assert s.eye_a and s.eye_b
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    image = bpy.data.images.new("Test", width=480, height=640)
    image.file_format = "PNG"
    image.filepath_raw = str(folder / "test.png")
    image.save()
    target = a.model.deform(v, a.model.basis(v), np.linspace(-0.4, 0.4, a.model.K))
    for angle in ["FRONT", "LEFT", "RIGHT", "L34", "R34", "ABOVE"]:
        r = a.add_image(bpy.context, s, image.filepath_raw)
        r.angle = angle
        w = a.view(r)
        ids = np.arange(100, len(v), 51)
        ids = ids[a.visible(v, f, w, ids)]
        for idx, xy in zip(ids, a.project(target[ids], w)):
            a.add_pin(r, idx, xy)
    a.snapshot(s, list(s.refs), "all", folder)
    subprocess.run(
        [
            a.interpreter(),
            "-I",
            a.__file__.replace("addon.py", "worker.py"),
            str(folder),
        ],
        check=True,
    )
    a.apply_fit(s, list(s.refs), folder)
    print("RMS", [r.rms for r in s.refs])
    assert max(r.rms for r in s.refs) < 1.0
    assert np.linalg.norm(s.coeff) > 0.1
    a.export(bpy.context, str(folder / "head.obj"), False)
    a.export(bpy.context, str(folder / "head.fbx"), True)
    assert (folder / "head.obj").stat().st_size > 10000
    assert (folder / "head.fbx").stat().st_size > 10000
    before = a.vertices(s.head.data)
    bpy.ops.wm.fbx_import(filepath=str(folder / "head.fbx"))
    imported = bpy.context.selected_objects[0]
    assert len(imported.data.vertices) == len(before)
    coords = a.vertices(imported.data)
    affine = np.array(imported.matrix_world)
    world = coords @ affine[:3, :3].T + affine[:3, 3]
    print("FBX round trip", np.ptp(world, axis=0), np.ptp(before, axis=0))
    np.testing.assert_allclose(np.ptp(world, axis=0), np.ptp(before, axis=0), atol=1e-5)
    uid = s.refs[0].pins[0].uid
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "session.blend"))
    bpy.ops.wm.open_mainfile(filepath=str(folder / "session.blend"))
    s = bpy.context.scene.ohb
    assert len(s.refs) == 6 and s.refs[0].pins[0].uid == uid
    assert s.base and s.refs[5].camera and s.refs[5].image
    assert len(s.coeff) == 103 and s.eye_a and s.eye_b
    np.testing.assert_allclose(before, a.vertices(s.head.data))
    assert s.drag_mode == "DIRECT"
    r = s.refs[0]
    pin = r.pins[0]
    pin.xy = (a.project(before[[pin.vertex]], a.view(r))[0] + [3, 0]).tolist()
    pin.edit_order = 1
    a.rebuild(s)
    for step in ("drag", "fit", "reopen"):
        if step == "fit":
            a.snapshot(s, list(s.refs), "all", folder)
            subprocess.run(
                [
                    a.interpreter(),
                    "-I",
                    a.__file__.replace("addon.py", "worker.py"),
                    str(folder),
                ],
                check=True,
            )
            a.apply_fit(s, list(s.refs), folder)
        elif step == "reopen":
            bpy.ops.wm.save_as_mainfile(filepath=str(folder / "edited.blend"))
            bpy.ops.wm.open_mainfile(filepath=str(folder / "edited.blend"))
            s = bpy.context.scene.ohb
        r = s.refs[0]
        pin = r.pins[0]
        assert pin.edit_order == 1
        projected = a.project(a.vertices(s.head.data)[[pin.vertex]], a.view(r))
        np.testing.assert_allclose(projected[0], pin.xy[:], atol=0.001)
    bpy.ops.ohb.action(action="clear_edits")
    assert not a.handles(s) and s.refs[0].pins[0].uid == uid
    bpy.ops.ohb.action(action="reset")
    np.testing.assert_allclose(v, a.vertices(s.head.data))
    bpy.ops.ohb.action(action="delete")
    assert not s.head and not s.refs and not s.eye_a and not s.eye_b
    if os.getenv("OHB_TEST_IMAGE"):
        import json

        bpy.ops.ohb.action(action="create")
        r = a.add_image(bpy.context, s, os.environ["OHB_TEST_IMAGE"])
        points = json.loads(Path(os.environ["OHB_TEST_POINTS"]).read_text())
        assert a.align(s, r, points) >= 10
        start = r.rms
        a.snapshot(s, [r], "all", folder)
        subprocess.run(
            [
                a.interpreter(),
                "-I",
                a.__file__.replace("addon.py", "worker.py"),
                str(folder),
            ],
            check=True,
        )
        a.apply_fit(s, [r], folder)
        print("Photo test", len(r.pins), start, r.rms)
        assert 0 < r.rms < start
print("Blender integration passed")
