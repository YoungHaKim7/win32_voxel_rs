# Third-Party Notices & Provenance

This repository combines original macOS/Metal engine code with upstream Rust crates
from the reference voxel projects in `./rust_projects/` and Apple Metal Objective-C
ABI bindings from `metal-cpp-rs`.

Because this workspace integrates GPL-3.0-or-later crates from Veloren, the combined
workspace / binary distribution is licensed under **GPL-3.0-or-later**.

---

## 1. Veloren (`veloren-common*`, `veloren-network*`, `veloren-world`, `veloren_mesh`, Veloren shaders & assets)

- **Upstream**: https://gitlab.com/veloren/veloren (mirror: https://github.com/veloren/veloren)
- **Version**: 0.18.0
- **License**: GNU General Public License v3.0 or later (`GPL-3.0-or-later`)
- **Copied/derived components**:
  - `crates/veloren-common` (`veloren-common`, `veloren-common-base`, `veloren-common-i18n`,
    `veloren-common-assets`, `veloren-common-net`, `veloren-common-ecs`,
    `veloren-common-state`, `veloren-common-systems`, `veloren-common-frontend`,
    `veloren-common-dynlib`)
  - `crates/veloren-network` (`veloren-network`, `veloren-network-protocol`)
  - `crates/veloren-world` (`veloren-world`)
  - `crates/veloren_mesh` (terrain greedy mesher and vertex/atlas data lifted from `voxygen/src/mesh/` and `voxygen/src/render/`)
  - Metal Shading Language (MSL) shader ports derived from `assets/voxygen/shaders/`
  - Runtime assets under `assets/common/`, `assets/world/`, `assets/test/`, and `assets/voxygen/texture/`

---

## 2. Aetherwork (`content_loader`, `engine_core`, `world_save`, `aetherwork_net`, `aetherwork_server`, `voxel_mesh`, Aetherwork shaders & pack)

- **Upstream**: https://gitlab.com/rasters-tinkering/aetherwork
- **Version**: 0.4.1-alpha
- **Copyright**: Copyright (c) 2026 Hedgie/Raster
- **License**:
  - Upstream `LICENSE` file: **The Clear BSD License** (preserved verbatim below)
  - Upstream `Cargo.toml` metadata: `MIT OR Apache-2.0`
- **Copied/derived components**:
  - `crates/content_loader`, `crates/engine_core`, `crates/world_save`,
    `crates/aetherwork_net`, `crates/aetherwork_server`
  - `crates/voxel_mesh` (chunk mesher, math, lighting/uniforms, and pack atlas lifted from `client_app`)
  - Metal Shading Language (MSL) shader ports derived from `shaders/voxel.*`, `shaders/sky.*`, `shaders/shadow.*`
  - Runtime pack under `assets/packs/aetherwork_base/`

### The Clear BSD License (Aetherwork)

```text
The Clear BSD License

Copyright (c) 2026 Hedgie/Raster
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted (subject to the limitations in the disclaimer
below) provided that the following conditions are met:

     * Redistributions of source code must retain the above copyright notice,
     this list of conditions and the following disclaimer.

     * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

     * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from this
     software without specific prior written permission.

NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

---

## 3. `metal-cpp-rs`

- **Upstream**: https://github.com/YoungHaKim7/metal-cpp-rs (rev `feeae32`)
- **License**: `Apache-2.0`
- **Usage**: Raw Objective-C runtime ABI bindings for Apple Metal, Foundation, and QuartzCore; AppKit windowing patterns adapted from `examples/gui/appkit.rs` and `examples/gui/mod.rs`.
