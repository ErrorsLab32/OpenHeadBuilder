# OpenHeadBuilder

[![Tests](https://github.com/ErrorsLab32/OpenHeadBuilder/actions/workflows/tests.yml/badge.svg)](https://github.com/ErrorsLab32/OpenHeadBuilder/actions)

An offline Blender 5.3 extension for fitting a neutral head to multiple photographs. Each photograph has its own perspective camera. All views constrain the same mesh. The CPU solver needs no account, cloud service or CUDA.

**0.1.0 is an experimental release.** The original procedural mesh has 6,050 vertices and 21 deformation controls. The eye sockets, ears, lips and skull are simplified. Treat results as a starting point for sculpting. Likeness and MetaHuman Identity acceptance remain under evaluation.

## Install

1. Download **openheadbuilder-0.1.0.zip** from [Releases](https://github.com/ErrorsLab32/OpenHeadBuilder/releases). Use the extension asset, not GitHub's automatic source archive.
2. In Blender 5.3, open **Edit → Preferences → Get Extensions**. Choose **Install from Disk** in the top-right menu and select the intact ZIP.
3. Enable OpenHeadBuilder. In the 3D Viewport press **N** and select **OpenHeadBuilder**. The manual workflow uses Blender's bundled Python and NumPy.

## Fit a head

1. Start in an empty scene with default metric scale. Choose **Create Head** or import an outward-facing OBJ in metres, centred near the origin, Z up, face toward negative Y. Custom bases should have similar proportions and a height near 0.236 m. Keep vertex order, topology and object transforms unchanged.
2. **Add Images** accepts PNG, JPEG and WebP files. Select each row and choose a starting angle. Use close, centred, upright portraits with a neutral expression. Set the 36 mm sensor equivalent focal length if known. The camera view uses the reference dimensions and changes the scene render aspect. Removing the last reference restores the previous camera and dimensions.
3. Use **View through Camera**, then **Add Pin / Move Pin**. Press on a visible wire vertex and drag it onto the matching feature in the photograph. The tool finishes on release. Invoke it again to move another point or right-click a pin to remove it. Esc cancels a drag. For profiles, mark the visible ear, nose tip, chin and skull contour separately. Avoid occluded features.
4. For manual alignment, lock cameras while placing the first anchors. Use at least six well-spaced pins on stable features per photo, then unlock and **Fit Camera**. Pose updates need four distinct visible vertices. Each drag previews shape and triggers an all-view solve on release. Lock cameras after calibration if needed.
5. **Fit Current View** optimizes against one reference. **Fit All Views** refines all enabled cameras and the common shape. Blue marks show projections. Green targets turn red above six pixels of error. Grey targets are disabled. The reference list reports RMS error over visible active pins after a fit or **Refresh Errors**. Reduce weights on inconsistent features, disable bad references or increase stiffness. Symmetry discourages left/right differences.
6. Switch **Display** from Wire to Solid to inspect the surface. Save a private .blend and keep its linked photographs available. Pack resources in Blender for portability, but retain external files for automatic detection. A session stores the base mesh, coefficients, camera objects, images, pins and settings. Delete Head removes the reconstruction and reference cameras from the scene.
7. Export OBJ (metres, Z up) or FBX from Object Mode. Export validates triangle area, winding and non-adjacent intersections. Verify scale and direction in the target application before production use.

## Optional automatic landmarks

The detector runs locally in a separate Python environment. No weights or third-party wheels are bundled. Review [model terms](THIRD_PARTY_LICENSES.md) for your application.

1. With Python 3.14 on Windows, run `py -3.14 -m venv .venv` and `.venv\Scripts\python.exe -m pip install mediapipe==1.4.0 Pillow==13.0.0 numpy`.
2. Obtain the [Face Landmarker float16 v1 task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) from Google. Check the digest in the dependency review.
3. In **Preferences → Add-ons → OpenHeadBuilder**, select the absolute paths to the trusted virtual environment's python.exe and the .task file. No network access is needed during fitting.
4. Use **Auto Detect** on each reference. With unlocked cameras and no manual pins it initializes yaw, pitch and framing. **Use detected yaw** discourages profile drift. Changing the angle preset disables that hint. Up to 23 visible anatomical anchors are mapped to the neutral surface. Check correspondence before **Fit Camera**. Rerunning detection replaces automatic pins and retains manually edited pins.

## CLI and development

From the repository root with Python 3.13 or 3.14, install NumPy and Pillow. Use `python -m openheadbuilder input.json head.obj > solved.json` for pre-marked photographs. Keep both session files beside the referenced images. See the [JSON schema and solver notes](ARCHITECTURE.md).

Run `python -m unittest discover -s tests -v` and `python tools/package.py`. The latter builds the installation ZIP under dist. See [Contributing](CONTRIBUTING.md) for Blender validation.

[Roadmap](ROADMAP.md) · [Issues](https://github.com/ErrorsLab32/OpenHeadBuilder/issues) · [Changelog](CHANGELOG.md) · [GPL-3.0-or-later](LICENSE)
