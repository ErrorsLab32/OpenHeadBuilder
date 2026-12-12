# Dependency and model review

The extension code and asset compiler use GPL-3.0-or-later. The bundled anatomical data are CC0. Photographs, external detector weights and Python wheels are excluded.

## Bundled HM08 head

The MakeHuman community's [MPFB license, sections C and D](https://github.com/makehumancommunity/mpfb2/blob/3dd4b202ab5c2f1ac47e391d89302e0258ca3803/LICENSE.md) places the base mesh, morph targets and mesh metadata under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The full terms accompany the asset as CC0.txt. MPFB's separate program code is not bundled.

Source is [MPFB at 3dd4b20](https://github.com/makehumancommunity/mpfb2/tree/3dd4b202ab5c2f1ac47e391d89302e0258ca3803/src/mpfb/data). Inputs are 3dobjs/base.obj, the macro, facial, head, neck and asymmetry targets, vertex groups and mirror table. Changes include selecting the connected head above a closed neck loop, triangulation, metric alignment, combining adult macros and pairing source target displacements into signed fields.

- [Source ZIP](https://codeload.github.com/makehumancommunity/mpfb2/zip/3dd4b202ab5c2f1ac47e391d89302e0258ca3803) SHA-256 `a08f0e1ef45ef47d3321e6ad20dff68cc2bd9a84097d563270d585af9d0ce2ac`
- Bundled hm08.npz SHA-256 `23dc202288e31d189e1055ec08d62f79a33af92aa9a0c73dc2831f41db6e2ee9`
- Rebuild using `python tools/build_head.py path/to/mpfb.zip` with NumPy. The script verifies the source digest before processing.

CC0 allows redistribution, modification and commercial use of this geometry and resulting meshes. Rights in photos, characters, likenesses, third-party weights and other inputs remain separate. The software license applies when distributing the add-on. Exported geometry does not incorporate its code.

## Host and alternatives

| Component | Terms and distribution |
| --- | --- |
| [Blender](https://www.blender.org/about/license/) | GPL-2.0-or-later host, installed separately. The [extension format](https://docs.blender.org/manual/en/5.3/advanced/extensions/getting_started.html) supports GPL-3.0-or-later. |
| [Python](https://docs.python.org/3/license.html) | PSF license, provided by the host or CLI environment. |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | BSD-3-Clause core, GPLv3 compatible per the [GNU license list](https://www.gnu.org/licenses/license-list.html#ModifiedBSD). Use the host installation. Binary builds have separate bundled-library notices. |
| [FLAME](https://flame.is.tue.mpg.de/modellicense.html) | Evaluated and excluded. Only the 2023 Open grant explicitly allows commercial use with attribution and conditions. Additional use restrictions are stated. Other listed versions have separate academic terms. No rights to weights, textures, landmark maps or other auxiliary files are assumed. |
| [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [OpenCV](https://opencv.org/license/) | Optional candidates only. BSD-3-Clause and Apache-2.0 for modern OpenCV, respectively. Neither is directly required by the core or bundled. The external detector environment may include OpenCV. |

## External tools

- [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) 13.0.0 uses MIT-CMU. The standalone CLI and optional detector use it for image decoding. Retain the codec notices supplied with the installed wheel.
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) 1.4.0 uses Apache-2.0 for the library. It runs in a user-managed Python environment. OpenCV and other transitive packages in that environment remain separate from the add-on. See the [Face Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker).
- The optional Google Face Landmarker float16/1 task tested locally has SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. The library license alone does not establish permission to redistribute model weights. Obtain the task separately and verify terms for your intended use. The project makes no commercial license grant for external models.
- Development tools include [Ruff](https://github.com/astral-sh/ruff) (MIT), GitHub Actions checkout and setup-python (MIT). No development tool is packaged.
- The [scikit-image astronaut sample](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) is a public-domain NASA photograph used only for local validation. Neither the sample nor generated portraits are distributed.

Before adding a binary or model, record the exact artifact, source, digest, commercial and redistribution rights, attribution and transitive notices. Code licenses do not establish model rights.
