# `win32_voxel_rs`

A **Windows-only** voxel game engine in Rust (**nightly**) built directly on Microsoft's official `windows` (`0.101`), `windows-window` (`0.101`), and `windows-webview` (`0.101`) crates — raw Win32 FFI/ABI, `extern "system"` WndProc, Raw Input relative mouse capture, COM Direct3D 11 + DXGI 1.2 flip-model swapchain, HLSL Shader Model 5.0 (`d3dcompiler_47.dll`), and x86_64 SSSE3 SIMD staging readback (**zero `wgpu`, `ash`, or `winit` dependencies**).

One shared Direct3D 11 renderer and native Win32 platform layer drives **two complete voxel world engines** plus **ECS and multiplayer networking**:

- **Aetherwork** (`--world aetherwork`): 16×256×16 chunks, 129-layer hardware-mipmapped `Texture2DArray` block atlas (`GenerateMips`), sky-islands & precursor structures, DDA raycast voxel break/place with instant dirty remeshing, 20 TPS `SimulationEngine`, walk/fly physics, and X25519/ChaCha20-Poly1305 encrypted TCP multiplayer (`aetherwork_net` + `aetherwork_server`).
- **Veloren** (`--world veloren`): full continent/erosion/river/biome/civilization `World::generate`, 32×32×Z `Chonk` chunks, flood-filled sunlight & emissive glow, 8-byte packed `TerrainVertex`/`FluidVertex` with per-chunk `R8G8B8A8_UNORM` `col_lights` and `R8_UINT` `kinds` textures, real Specs ECS (`veloren-common-state::State` + `veloren-common-systems` physics/controller), and Tokio async streams via `veloren-network`.

---

## Requirements & Toolchain

- **OS / GPU**: Windows 10/11 (`x86_64-pc-windows-msvc`) with any Direct3D 11 hardware GPU (automatic fallback to Microsoft WARP software rasterizer for headless/CI runs, or force via `WIN32_VOXEL_WARP=1`).
- **Rust toolchain**: Nightly (`rust-toolchain.toml` selects `nightly`, tested on `rustc 1.103.0-nightly 6537fe452 2026-12-31`), required by Veloren's `#![feature(...)]` + `specs`/`hashbrown` nightly features and `win32_platform`/`win32_renderer`'s nightly `#![feature(cold_path)]`, strict-provenance pointers, COM ABI, and FFI/unsafe engine internals.
- **Assets**: `.cargo/config.toml` sets `VELOREN_ASSETS = "assets"` so Veloren's worldgen data (`assets/world`, `assets/common`, `assets/voxygen/texture/noise.png`) and Aetherwork's packs (`assets/packs/aetherwork_base`) are discovered automatically when built or run via Cargo.

---

## Quick Start

### Interactive Win32 Windowed Runs

```powershell
# Launch Aetherwork world (default)
cargo run --release -p voxel_app -- --world aetherwork --seed 42026 --draw-chunks 8

# Launch Veloren world (continents, erosion, coastlines, ECS & networking)
cargo run --release -p voxel_app -- --world veloren --seed 7 --map-size-lg 6 --draw-chunks 6
```

### Multiplayer Servers & Clients

```powershell
# Start an Aetherwork encrypted TCP server (default port 25565)
cargo run -p aetherwork_server

# Connect win32-voxel to the Aetherwork server
cargo run -p voxel_app -- --world aetherwork --connect 127.0.0.1:25565 --player-name Win32Explorer

# Connect Veloren driver over TCP (defaults to local MPSC client<->server loopback when omitted)
cargo run -p voxel_app -- --world veloren --connect 127.0.0.1:14004
```

### Headless Offscreen Direct3D 11 Screenshot & Verification Harness

Both worlds support offscreen Direct3D 11 rendering with `GetDeviceRemovedReason()` validation and SSSE3-accelerated BGRA→RGBA PNG readback via CLI flags or environment variables (`WIN32_VOXEL_FRAMES`, `WIN32_VOXEL_SHOT`, `WIN32_VOXEL_CAM`, `WIN32_VOXEL_EDIT_TEST`):

```powershell
# Aetherwork daytime + automated break/place/remesh diff test
cargo run -p voxel_app -- --world aetherwork --seed 42026 --draw-chunks 6 `
  --frames 5 --shot target/aether_day.png --edit-test

# Veloren coastal daytime & golden dusk
cargo run -p voxel_app -- --world veloren --seed 7 --map-size-lg 6 --draw-chunks 6 `
  --day-phase 0.16 --frames 5 --shot target/veloren_coast_day.png

cargo run -p voxel_app -- --world veloren --seed 42 --map-size-lg 6 --draw-chunks 6 `
  --day-phase 0.45 --frames 5 --shot target/veloren_coast_dusk.png
```

---

## Controls

| Input | Action |
| --- | --- |
| `W` / `A` / `S` / `D` | Move forward / strafe / backward |
| Mouse movement (when captured) | Raw Input (`WM_INPUT`) first-person look |
| `Tab` or Left Click (uncaptured) | Toggle Win32 `ClipCursor` + `ShowCursor` mouse capture |
| `Space` | Jump (walk mode) / ascend (fly mode) |
| `Shift` | Sprint / fast fly |
| `Ctrl` or `Q` | Descend (fly mode) |
| `F` | Toggle between Walk physics (Aetherwork `PlayerPhysicsState` / Veloren Specs ECS `Controller`) and Free-Fly |
| `G` | Cycle Aetherwork graphics preset (`Potato` / `Balanced` / `Toon` / `Ultra`) |
| `T` | Advance time-of-day (dawn / noon / dusk / night) |
| Left Click / Right Click (captured, Aetherwork) | Break block / Place block (DDA raycast + instant dirty chunk remesh) |
| `Esc` | Release mouse capture; press again to quit |

---

## Architecture

```text
win32_voxel_rs/
├── Cargo.toml                  # Virtual workspace, windows 0.101 family, Veloren nightly specs patch
├── rust-toolchain.toml         # Nightly Rust toolchain
├── .cargo/config.toml          # VELOREN_ASSETS & workspace env vars
├── THIRD_PARTY_NOTICES.md      # Full upstream attributions & license notices
├── assets/
│   ├── packs/                  # Aetherwork base pack & Blockbench mod fixtures
│   ├── common/ & world/        # Veloren runtime worldgen & ECS manifests
│   └── voxygen/texture/        # Veloren noise.png water ripple texture
└── crates/
    ├── win32_platform/         # Raw Win32 FFI/ABI: WNDCLASSEXW, extern "system" WndProc, Raw Input WM_INPUT,
    │                           # ClipCursor/ShowCursor, Per-Monitor-V2 HiDPI, DWM dark mode, QPC timer,
    │                           # timeBeginPeriod(1), dynamic LoadLibraryW/GetProcAddress, C-ABI telemetry
    ├── win32_renderer/         # Shared Direct3D 11 + DXGI 1.2 + FXC HLSL SM5.0 renderer
    │   ├── core                # Device (HW+WARP), DXGI flip swapchain, D3DCompile, COM vtable ABI,
    │   │                       # dynamic cbuffers, 2D/R8Uint/mipmapped 2D-Array, SSSE3 SIMD PNG readback
    │   ├── aether              # 4-pass HLSL SM5.0 Aetherwork renderer (2048px shadow, opaque, sky, water)
    │   └── veloren             # 4-pass HLSL SM5.0 Veloren renderer (2048px shadow, opaque, sky, fluid)
    ├── voxel_mesh/             # Aetherwork greedy/smooth mesher, math (D3D11 RH reversed-Z), lighting, atlas
    ├── veloren_mesh/           # Veloren greedy terrain/fluid mesher, packed 8-byte verts, shelf atlas
    ├── voxel_app/              # `win32-voxel` binary: CLI, headless harness, Aetherwork & Veloren drivers
    ├── engine_core/            # Aetherwork worldgen, chunk/block sim, physics, 20 TPS engine
    ├── content_loader/         # Aetherwork JSON pack & biome loader
    ├── world_save/             # Aetherwork region/chunk persistence
    ├── aetherwork_net/         # Aetherwork X25519 + ChaCha20-Poly1305 encrypted TCP protocol
    ├── aetherwork_server/      # Aetherwork authoritative multiplayer server binary
    ├── veloren-common/         # Veloren voxel types, Chonk, blocks, comps, assets, base, ecs, state, systems
    ├── veloren-network/        # Veloren async Tokio network layer (MPSC, TCP, QUIC) + protocol
    └── veloren-world/          # Veloren continent/erosion/river/civ/site/chunk generator
```

---

## Testing & Verification

```powershell
# Build the entire workspace
cargo build --workspace

# Run clippy across all Windows engine crates
cargo clippy --no-deps -p voxel_mesh -p veloren_mesh -p win32_platform -p win32_renderer -p voxel_app

# Run engine, GPU 3D ABI smoke test, and ECS/networking tests
cargo test -p voxel_mesh -p veloren_mesh -p win32_platform -p win32_renderer -p voxel_app
```
