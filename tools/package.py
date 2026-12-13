"""Build the extension from reviewed files only."""

import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(__file__).resolve().parents[1]
src = root / "openheadbuilder"
version = tomllib.loads((src / "blender_manifest.toml").read_text(encoding="utf-8"))[
    "version"
]
out = root / "dist" / f"openheadbuilder-{version}.zip"
out.parent.mkdir(exist_ok=True)
with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
    for name in (
        "blender_manifest.toml",
        "__init__.py",
        "__main__.py",
        "addon.py",
        "direct.py",
        "solver.py",
        "model.py",
        "hm08.npz",
        "CC0.txt",
        "worker.py",
    ):
        z.write(src / name, name)
    for name in ("LICENSE", "THIRD_PARTY_LICENSES.md", "README.md"):
        z.write(root / name, name)
print(out)
