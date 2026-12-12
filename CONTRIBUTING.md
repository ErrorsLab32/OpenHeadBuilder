# Contributing

Open an issue describing the expected result and a synthetic reproduction. Keep submitted work original and GPL-3.0-or-later compatible. Document third-party terms before proposing a dependency. Never attach identifiable photos, private scenes, proprietary resources, credentials or local paths.

Use English for documentation and code comments. Add regression tests for numerical changes and report Blender and Python versions for integration work. Submit focused commits with test results. Releases follow SemVer starting at 0.1.0.

Run `python -m unittest discover -s tests -v` with NumPy and Pillow. Build with `python tools/package.py`. Validate with `blender -b --factory-startup --command extension validate dist/openheadbuilder-0.2.0.zip`.

For the integration test, set BLENDER_USER_RESOURCES to an isolated temporary directory in the test shell. Run `blender -b --factory-startup --python-exit-code 1 --python tests/blender_smoke.py`. It installs the ZIP in that profile, fits six cameras, exports OBJ and FBX, checks FBX dimensions on reimport and reopens the saved project.
