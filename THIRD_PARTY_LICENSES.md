# Dependency and model review

The project code and procedural mesh generator use GPL-3.0-or-later. The distribution contains no third-party model, photograph, Python wheel or training data.

| Component | Terms and distribution |
| --- | --- |
| [Blender](https://www.blender.org/about/license/) | GPL-2.0-or-later host, installed separately. The [extension format](https://docs.blender.org/manual/en/5.3/advanced/extensions/getting_started.html) supports GPL-3.0-or-later. |
| [Python](https://docs.python.org/3/license.html) | PSF license, provided by the host or CLI environment. |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | BSD-3-Clause core, GPLv3 compatible per the [GNU license list](https://www.gnu.org/licenses/license-list.html#ModifiedBSD). Use the host installation. Binary builds have separate bundled-library notices. |
| [FLAME](https://flame.is.tue.mpg.de/modellicense.html) | Evaluated and excluded. Only the 2023 Open grant explicitly allows commercial use with attribution and conditions. Additional use restrictions are stated. Other listed versions have separate academic terms. No rights to weights, textures, landmark maps or other auxiliary files are assumed. |
| [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [OpenCV](https://opencv.org/license/) | Optional candidates only. BSD-3-Clause and Apache-2.0 for modern OpenCV, respectively. Neither is required or distributed. |

Before adding a binary or model, record the exact artifact, source, digest, commercial and redistribution rights, attribution and transitive notices. Code licenses do not establish model rights.
