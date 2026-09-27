# Third-party notices

`async-pbt` is research-grade asynchronous population-based training for RL-Games.
Original contributions by LCK-Andy are distributed under the BSD-3-Clause license
in `LICENSE`. This does not replace upstream copyrights or dependency licenses.
See [provenance](docs/provenance.md) for the extraction boundary and evidence.

## Isaac Lab: adapted PBT code (BSD-3-Clause)

Upstream project: <https://github.com/isaac-sim/IsaacLab>.
Upstream PBT directory: `source/isaaclab_rl/isaaclab_rl/rl_games/pbt/`.

The mutation helpers and observer composition contain adapted Isaac Lab code.
The configuration and checkpoint/selection helper family also descends from the
LEAP package that identified itself as vendored from this directory; upstream
attribution is retained conservatively despite extensive rewrites. The extracted
exploration observer already carried a separate 2026 Isaac Lab attribution; it
is preserved without asserting that an upstream file or commit for it was found.

Retained source notices include:

> Copyright (c) 2022-2026, The Isaac Lab Project Developers
> (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
> All rights reserved.
> SPDX-License-Identifier: BSD-3-Clause

And, for the exploration observer:

> Copyright (c) 2026, The Isaac Lab Project Developers.
> All rights reserved.
> SPDX-License-Identifier: BSD-3-Clause

The following is the upstream project license verbatim, retrieved at the pinned
[comparison reference](https://github.com/isaac-sim/IsaacLab/blob/b0542fe2d45bf91c4e1d9ef6952b9c709c80b4e8/LICENSE).
Its 2022–2025 year range is reproduced as published, not used to override the
2022–2026 notices on PBT source files. The comparison reference is not a claim
about the original vendoring revision.

```text
Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).

All rights reserved.

SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## RL-Games: external integration dependency (MIT)

Project: <https://github.com/Denys88/rl_games>.
The integration targets RL-Games interfaces; the RL-Games package itself is not
vendored here. This dependency notice is provided for clarity and does not claim
ownership of, or relicense, RL-Games. The following license was verified in the
installed `rl-games` 1.6.5 distribution:

```text
MIT License

Copyright (c) 2019 Denys88

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Redistribution boundary

- Retain the applicable source headers, `LICENSE`, and this notice when
  redistributing adapted source. Binary distributions must carry the copyright
  notices, license conditions, and disclaimers in their accompanying materials.
- Do not imply endorsement by Isaac Lab, NVIDIA, RL-Games, or their contributors.
- Separately installed dependencies retain their own licenses. Bundling an
  environment, container, dependency wheel, simulator, robot asset, checkpoint,
  or dataset requires a separate license and redistribution review; this notice
  does not authorize that redistribution.
- No Isaac Sim binaries, robot assets, LEAP task implementations, or third-party
  research datasets are included in this package's intended source boundary.
