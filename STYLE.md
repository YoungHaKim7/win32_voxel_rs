# Rust House Style — win32_voxel_rs

Applies to every Rust file in this workspace (`crates/*/src/`, `examples/`,
`tests/`, `benches/`). This is the common house style adapted to this
project: a **Windows-only, unsafe-by-nature voxel engine** built directly on
Microsoft's `windows` crate family (0.101) — raw Win32 FFI, `extern "system"`
WndProc, COM Direct3D 11 + DXGI, no `wgpu`/`ash`/`winit` — on nightly Rust.
`unsafe` is not an exception here — in `win32_platform` / `win32_renderer` it
is the API surface — so the generic rules are adjusted below.

**Windows-only.** `x86_64-pc-windows-msvc` is the target of record and the
only target that needs checking (`cargo check --all-targets
--target x86_64-pc-windows-msvc`). The `windows` source group below is
therefore the main external group here, and the `#[cfg(target_arch = "x86_64")]`
gates in `win32_renderer` (SSSE3 readback) exist because x86_64 is the only
supported CPU — not because other architectures are.

**Minimize file movement.** Never split, merge, rename, or relocate files;
when a file is sent for reorganization, reorder it *in place* into the shape
below (sort items within the file), keep the grouped `use` block, and apply
the spacing rules. Reorganization is mechanical; line-level formatting
(indentation, wrapping) is settled afterwards by `cargo fmt`.

---

## 1. File header (before the `use` block)

In this exact order:

1. `//!` module-level doc comments — very first, nothing above them
2. `#![...]` inner attributes (`#![allow(...)]`, `#![cfg_attr(...)]`, etc.)
3. `extern crate` (not used in this crate; if present it goes here, above `use`)

```rust
//! Raw Win32 FFI, ABI, dynamic DLL symbol resolution, and QPC timing.

#![warn(implicit_provenance_casts)]
#![allow(unsafe_op_in_unsafe_fn)]
#![feature(likely_unlikely, strict_provenance_lints)]

use std::{ … };
```

Crate-wide feature gates and lint allowances live **once** in each crate's
`src/lib.rs` (`#![feature(likely_unlikely, strict_provenance_lints)]`,
`#![warn(implicit_provenance_casts)]`, `#![allow(unsafe_op_in_unsafe_fn)]` —
see `win32_platform/src/lib.rs` and `win32_renderer/src/lib.rs`). Do not
repeat them per file; add a file-level `#![allow(...)]` only when that file
genuinely needs an extra lint exception (e.g. `engine_core/src/caves.rs`).

## 2. Top-of-file `use` block

Four source groups, in this order, separated by a blank line:

1. `std` — standard library (`std`, `core`, `alloc` count as std here)
2. `external` — third-party crates (`serde`, `rayon`, `vek`, `specs`, …); in
   `examples/`, `tests/` and `benches/` this is also where the crate under
   test goes (e.g. `veloren_common::…`)
3. `windows` — the Microsoft `windows` crate family (`windows`,
   `windows-core`, `windows-window`, `windows-webview`); the main external
   group in `win32_platform` / `win32_renderer`
4. `crate` — own crate: `crate::`, `super::`, `self::`, and bare relative
   paths; order the statements `crate` → `self` → `super` within the group

```rust
use std::ffi::c_void;

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};

use crate::{
    ffi::{QpcTimer, WinMmTimerGuard},
    input::{InputState, key},
};
```

`pub use` follows the same source grouping — within a group, `use` comes
before `pub use` (private plumbing first, public re-exports second).

### 2.1 Brace grouping — one `use` statement per crate root

**Within one root, collapse all imports sharing a common prefix of two or
more segments into a single braced `use` statement.**

```rust
// Ungrouped — one line per import
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D11::ID3D11Device;
use windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext;

// Preferred — single statement per root, merged and deduplicated
use windows::Win32::{
    Foundation::HWND,
    Graphics::{
        Direct3D::Fxc::D3DCompile,
        Direct3D11::{ID3D11Device, ID3D11DeviceContext},
    },
};
```

Two project-specific carve-outs:

- **Relative single-segment re-exports stay one statement per module.**
  The `pub use submodule::*;` glob re-exports in `engine_core/src/lib.rs`
  (and `content_loader/src/lib.rs`) are kept as individual statements,
  sorted alphabetically — do **not** fold them into a `pub use self::{…}`
  tree.
- **Macro re-export lines are glued to their definition, not to the `use`
  block.** A `pub(crate) use mac;` line must stay immediately below its
  `macro_rules!` definition (macro_rules scoping is textual). It is not
  moved to the top-of-file `use` block.

When merging statements, union the leaves; a leaf that already exists is
silently deduplicated (never emitted twice — that would be E0252).

### 2.2 Within a brace group, ordering

1. `self` first, then glob `*`, then everything else.
2. The rest alphabetically, segment by segment, case-insensitive
   (`de` before `Deserialize`, matching `rustfmt`).
3. When a segment has both a leaf item and sub-paths, merge them with
   `self`.

```rust
use std::{
    collections::HashMap,
    io::{self, Read, Write},
};
```

### 2.3 Formatting

A braced group renders inline (`use a::{b, c};`) when the whole statement
fits in 100 columns; otherwise it expands one leaf per line, nested groups
indented by 4, short nested groups allowed to stay inline:

```rust
use windows::Win32::{
    Foundation::{HMODULE, HWND},
    Graphics::{
        Direct3D::Fxc::{D3DCOMPILE_ENABLE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile},
        Direct3D11::{
            D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_INDEX_BUFFER,
            D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_VERTEX_BUFFER,
            ID3D11Device, ID3D11DeviceContext,
        },
        Dxgi::{DXGI_FORMAT_B8G8R8A8_UNORM, IDXGISwapChain1},
    },
};
```

Line-level formatting here matches `cargo fmt` defaults — after
reorganizing a file, run `cargo fmt` and keep its output.

## 3. Module-level item order

| # | Category | Notes for this workspace |
|---|----------|----------------------|
| 1 | `//!` module docs | file header, nothing above |
| 2 | `#![...]` inner attributes | crate-wide allows belong in `lib.rs` only |
| 3 | `extern crate` | unused |
| 4 | `use` / `pub use` | per §2 |
| 5 | `mod` / `pub mod` | module tree |
| 6 | `extern "…" { }` blocks | FFI imports: hand-written `unsafe extern "system" { }` blocks with `#[link(name = "kernel32")]` (`win32_platform/src/ffi.rs`); whatever the `windows` crate already binds is imported per §2 instead |
| 7 | `const` / `static` | no blank line between them — see §4 |
| 8 | `type` aliases | `LightMapFn`, `SuspendedMesh`, `RegionKey`, `Fe`, … |
| 9 | `macro_rules!` | `impl_single_block_machine!` — must textually precede every invocation; re-export lines glued per §2.1 |
| 10 | `trait` | `Vertex`, `AtlasData`, `AtlasAllocator`, `WorldMachine` |
| 11 | `struct` / `enum` / `union` | includes **type-declaring macro invocations**, keyed by the declared type name — see §7 |
| 12 | `impl` | includes **impl-stamping macro invocations** (`impl_single_block_machine!(SteamBoiler, …);`), keyed by the self type; inherent impls before trait impls of the same type |
| 13 | `fn` | safe fns: `fn`, `pub fn`, `async fn`, `const fn` |
| 14 | `unsafe fn` | the Win32 call surface — `win32_platform/src/ffi.rs` is mostly this |
| 15 | `unsafe extern "…" fn` | ABI callbacks and exports (`wnd_proc`, `win32_voxel_query_telemetry`, the console `ctrl_handler`) |
| 16 | `fn main` | binary entry files only (`voxel_app/src/main.rs`, `aetherwork_server/src/main.rs`, `examples/*.rs`) |
| 17 | `#[cfg(test)] mod tests` | only in-file test mods go here; a test module in its own file (`#[cfg(test)] mod sim_tests;` in `engine_core/src/lib.rs`) is declared in the module tree (#5) instead |

**Mirror-file exception.** The vendored Veloren crates (`crates/veloren-common/**`,
`crates/veloren-network/**`, `crates/veloren-world`) are upstream Veloren
0.18 code copied in whole (see `THIRD_PARTY_NOTICES.md`): their declaration
order is upstream's, so diffs against upstream stay clean. In those files the
type bucket (#11) keeps **upstream declaration order** (section banners stay
where they are); every other bucket in those files (use block, impls) follows
the normal rules. Everywhere else, type items sort by name.

## 4. Spacing rules

- **One blank line** between top-level items of **different categories**.
- **One blank line** between adjacent items of the **same category**
  (e.g. two `impl` blocks, two `unsafe fn`s).
- **Exception:** `const` and `static` are placed **without** a blank line
  between them — they form a single "constants" block.
- **No blank line** within a single item (between its attributes, signature,
  and body).

## 5. Within-category ordering

### 5.1 Visibility (within a single category)

Order from widest to narrowest:

```
pub  →  pub(crate)  →  pub(super)  →  pub(self) / private
```

### 5.2 Attributes (on a single item)

Order outer attributes top-to-bottom; the same order applies to inner
`#![...]` attributes in the header:

1. `#[cfg(...)]` / `#[cfg_attr(...)]`
2. `#[allow(...)]` / `#[warn(...)]` / `#[deny(...)]` / `#[forbid(...)]`
3. `#[derive(...)]`
4. other attributes (`#[inline]`, `#[repr(...)]`, doc comments `///`, etc.)

```rust
#[cfg(target_arch = "x86_64")]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
/// C-ABI snapshot struct exported for external profilers / native DLL plugins.
pub struct Win32PlatformTelemetryC { … }
```

(When a doc comment is present it stays directly above the item it
documents, immediately before the signature, per rustfmt convention.)

## 6. Unsafe & ABI conventions (project-specific)

These rules are the project-specific core of the style; they are mandatory.

### 6.1 `unsafe` surface

- The Win32 / Direct3D 11 surface is reached through the `windows` crate's
  own `unsafe` bindings: **every hand-written function that calls Win32, COM
  or raw FFI is `pub unsafe fn`**, with a `///` doc comment naming the entry
  point it calls and a `# Safety` section stating the handle/pointer
  contract (e.g. "`hwnd` must be a valid window handle owned by the calling
  thread.").
- `win32_platform/src/lib.rs` and `win32_renderer/src/lib.rs` declare
  `#![allow(unsafe_op_in_unsafe_fn)]` crate-wide. Do **not** wrap Win32 calls
  inside `unsafe fn` bodies in nested `unsafe { }` blocks and do **not**
  sprinkle per-item allows.
- Strict provenance is enforced crate-wide by
  `#![feature(strict_provenance_lints)]` + `#![warn(implicit_provenance_casts)]`:
  data pointers and integers are never converted with a bare `as` — use
  `.expose_provenance()` / `.addr()` one way and
  `ptr::with_exposed_provenance[_mut]()` the other (`GWLP_USERDATA`,
  `WM_INPUT`'s `HRAWINPUT`).
- Any `unsafe { }` block inside *safe* code (`Drop`, the message pump)
  carries a short SAFETY rationale, in a `// SAFETY:` comment or in prose
  where the block is self-evident.

### 6.2 Win32 names and layouts are ABI

- Win32 and D3D11 names, constants and signatures come **verbatim** from the
  `windows` crate (`CreateWindowExW`, `ID3D11Device`,
  `DXGI_FORMAT_B8G8R8A8_UNORM`, `D3D11_TEXTURE2D_DESC`). Never redeclare,
  rename, or "clean up" a symbol it already provides; hand-written `extern`
  declarations are only for exports it lacks (`GetTickCount64`,
  `IsDebuggerPresent`).
- Callbacks handed to Win32 are `unsafe extern "system" fn` (`wnd_proc`,
  `ctrl_handler`) — never `extern "C" fn`; C-ABI exports are
  `#[unsafe(no_mangle)]` and keep their exact symbol
  (`win32_voxel_query_telemetry`).
- Struct layouts are likewise verbatim: `#[repr(C)]` snapshot structs are
  layout-asserted (`const _: () = assert!(size_of::<Win32PlatformTelemetryC>()
  == 40);`), and the packed GPU vertex layouts (`veloren_mesh`'s 8-byte
  `TerrainVertex` / `FluidVertex`) are the HLSL input signature — change
  one, change the other.

### 6.3 FFI declarations

- Hand-written system DLL entry points live in `unsafe extern "system" { }`
  blocks in the module that uses them (bucket #6), with
  `#[link(name = "kernel32")]` on the block (`win32_platform/src/ffi.rs`).
  Everything the `windows` crate already binds (user32, d3d11, dxgi,
  `d3dcompiler_47`) is imported per §2 instead of redeclared.
- Exports that may be absent are resolved at runtime through
  `LoadLibraryW` + `GetProcAddress` (`probe_dll_export`) rather than linked.

### 6.4 Ownership is COM's

- COM interface pointers (`ID3D11Device`, `ID3D11Buffer`,
  `IDXGISwapChain1`, …) are the owning handles: the `windows` crate
  `AddRef`s on clone and `Release`s on drop. Never call `AddRef`/`Release`
  by hand, never store a `*mut c_void` where an interface type will do, and
  query sibling interfaces with `Interface::cast`, not vtable arithmetic.
- Raw `HWND` / `HMODULE` / `HRAWINPUT` handles are non-owning `Copy`
  values; the struct that created the resource releases it —
  `PlatformWindow` → `DestroyWindow` in `Drop`, `WinMmTimerGuard` →
  `timeEndPeriod`. Heap state passed through `GWLP_USERDATA` is a pinned
  `NonNull<WindowState>` whose lifetime is the window's.

### 6.5 Naming

- Own types, methods and constants use plain Rust naming (`PlatformWindow`,
  `D3D11Context`, `COLOR_FORMAT`, `win32_voxel_query_telemetry`) — no
  `non_snake_case` allowances in the engine crates.
- Names that come from the `windows` crate keep its spelling
  (`CreateWindowExW`, `D3D11_CREATE_DEVICE_BGRA_SUPPORT`); wrap one in a
  snake_case method instead of renaming it. C-ABI exports keep their C
  symbol names.

## 7. Reorganization procedure

When reordering an existing file **in place** (no file moves):

1. Collect every top-level item, preserving its body **verbatim** (doc
   comments, attributes, and body bytes never change).
2. Bucket each item by category from the table in §3. Macro invocations
   bucket as: type-declaring macros → #11; impl-stamping macros
   (`impl_single_block_machine!`) → #12. The sort key for a macro invocation
   is the type name it declares (the first `struct`/`enum`/`union` ident
   inside it, or the first ident argument for impl stamps —
   `impl_single_block_machine!(SteamBoiler, …)` sorts as `SteamBoiler`), not
   the macro name.
3. Within each bucket, sort by §5 (visibility, then key; inherent impls
   before trait impls of the same self type) — except the vendored Veloren
   mirror files (§3), whose type bucket keeps declaration order.
4. Reattach attributes per §5.2; banner comments (`// --- … ---` and bare
   `//` section notes) attach to the item they precede and travel with it —
   after the mechanical pass, review banner placement and re-anchor any
   banner that no longer describes what follows it.
5. Emit buckets in order, applying §4 spacing.
6. Rebuild the `use` block per §2: four source groups, blank line between
   groups, one braced statement per root (≥2-segment rule, leaf
   deduplication), `use` before `pub use`, paths ordered per §2.2. The
   exception applies recursively: inside a nested module whose body is only
   `use` statements, that body's use block is rebuilt the same way.
7. Do not rename, merge, or rewrite any non-`use` item — only reorder and
   re-space. (`use` statements are the sole exception: they are merged and
   reformatted per §2. Macro re-export lines stay glued to their
   `macro_rules!` definitions.)
8. Verify: `cargo check --all-targets --target x86_64-pc-windows-msvc` must
   stay at **0 errors / 0 warnings** on rustc 1.103.0-nightly
   (6537fe452 2026-12-31), and the multiset of item bodies (comments
   stripped) must be identical before and after.

## 8. Canonical skeleton

```rust
//! Native Win32 windowing, `extern "system"` WndProc message pump, Raw Input
//! relative mouse capture, and high-resolution QPC timing.

#![warn(implicit_provenance_casts)]
#![allow(unsafe_op_in_unsafe_fn)]
#![feature(likely_unlikely, strict_provenance_lints)]

use std::{ptr::NonNull, sync::{Arc, atomic::AtomicU64}};

use vek::Vec3;

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};

use crate::{ffi::QpcTimer, input::InputState};

// Direct raw FFI declaration into `kernel32.dll`.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetTickCount64() -> u64;
}

pub const DEFAULT_TICKS_PER_SECOND: u32 = 20;
static PUMPED_MESSAGES_TOTAL: AtomicU64 = AtomicU64::new(0);

pub type LightMapFn = Arc<dyn Fn(Vec3<i32>) -> f32 + Send + Sync>;

macro_rules! impl_single_block_machine {
    ($ty:ty, $kind:expr, $field:ident) => { … };
}

pub trait WorldMachine { … }

/// Native Win32 top-level window backed by `CreateWindowExW`, Raw Input, and `HWND` swapchain interop.
pub struct PlatformWindow { … }

impl PlatformWindow {
    /// Pumps pending Win32 messages (`PeekMessageW`).
    pub fn pump_events(&mut self) -> bool { … }
}

/// Dynamically probes a Win32 DLL export via `LoadLibraryW` + `GetProcAddress`.
///
/// # Safety
/// Caller must pass valid NUL-free ASCII export names.
pub unsafe fn probe_dll_export(dll_name: &str, symbol_ascii: &str) -> usize { … }

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT { … }

fn main() { … }

#[cfg(test)]
mod tests { … }
```
