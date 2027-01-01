//! Lifted Veloren CPU greedy terrain mesher, packed vertex formats, and per-chunk
//! color/light/kind atlas builders (GPU-agnostic; consumed by `metal_renderer::veloren`).
//!
//! Derived from Veloren (`voxygen/src/mesh/{greedy,terrain}.rs` and
//! `voxygen/src/render/{mesh,pipelines/terrain,pipelines/fluid}.rs`), GPL-3.0-or-later.

pub mod greedy;
pub mod terrain;

use std::{iter::FromIterator, mem, ops::Range, sync::Arc};

use bytemuck::{Pod, Zeroable};
use vek::*;

/// The depth at which the intermediate zone between underground and surface begins.
pub const SHALLOW_ALT: f32 = 24.0;
/// The depth at which the intermediate zone between underground and surface ends.
pub const DEEP_ALT: f32 = 96.0;
/// The depth below the surface altitude at which the camera switches from
/// displaying surface elements to underground elements.
pub const UNDERGROUND_ALT: f32 = (SHALLOW_ALT + DEEP_ALT) * 0.5;

/// Optional per-chunk blocks of interest (placeholder compatible with Veloren's signature).
#[derive(Clone, Debug, Default)]
pub struct BlocksOfInterest {
    pub lights: Vec<(Vec3<i32>, u8)>,
}

/// Vertex-count split points for deep / shallow / surface terrain strata.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AltIndices {
    pub deep_end: usize,
    pub underground_end: usize,
}

/// Index format used for repeating quad index buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuadIndexFormat {
    Uint16,
    Uint32,
}

/// Vertex trait matching Veloren's `voxygen::render::Vertex` contract.
pub trait Vertex: Copy + Clone + Send + Sync + 'static {
    const QUADS_INDEX: Option<QuadIndexFormat>;
    const STRIDE: u64;
}

/// Packed 8-byte Veloren opaque terrain vertex (`pos_norm` + `atlas_pos`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TerrainVertex {
    pub pos_norm: u32,
    pub atlas_pos: u32,
}

// SAFETY: `TerrainVertex` is `#[repr(C)]` containing only two `u32` fields with no padding.
unsafe impl Zeroable for TerrainVertex {}
// SAFETY: Every bit pattern of two `u32` fields is valid and `TerrainVertex` is `Copy`.
unsafe impl Pod for TerrainVertex {}

impl TerrainVertex {
    /// Packs chunk-local position, face normal, water-contact flag (`meta`), and atlas texel
    /// coordinate into 8 bytes.
    ///
    /// Bit layout of `pos_norm`:
    /// - bits `0..6`:   `x` (`0..=63`, chunk range `0..=32`)
    /// - bits `6..12`:  `y` (`0..=63`, chunk range `0..=32`)
    /// - bits `12..28`: `(z + 32768.0)` (`0..=65535`)
    /// - bit  `28`:     `faces_fluid` (`meta`)
    /// - bits `29..32`: `norm_bits` (`0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z`)
    pub fn new(atlas_pos: Vec2<u16>, pos: Vec3<f32>, norm: Vec3<f32>, meta: bool) -> Self {
        const EXTRA_NEG_Z: f32 = 32768.0;

        #[expect(clippy::bool_to_int_with_if)]
        let norm_bits = if norm.x != 0.0 {
            if norm.x < 0.0 { 0 } else { 1 }
        } else if norm.y != 0.0 {
            if norm.y < 0.0 { 2 } else { 3 }
        } else if norm.z < 0.0 {
            4
        } else {
            5
        };

        Self {
            pos_norm: ((pos.x as u32) & 0x003F)
                | (((pos.y as u32) & 0x003F) << 6)
                | ((((pos + EXTRA_NEG_Z).z.clamp(0.0, (1 << 16) as f32) as u32) & 0xFFFF) << 12)
                | (u32::from(meta) << 28)
                | ((norm_bits & 0x7) << 29),
            atlas_pos: (u32::from(atlas_pos.x) & 0xFFFF)
                | ((u32::from(atlas_pos.y) & 0xFFFF) << 16),
        }
    }

    /// Packs `(light: 0..=31, glow: 0..=31, col: Rgb<u8>, ao: bool)` into one RGBA8 atlas texel
    /// matching Veloren's `srgb.glsl::greedy_extract_col_light_attr`.
    pub fn make_col_light(light: u8, glow: u8, col: Rgb<u8>, ao: bool) -> [u8; 4] {
        [
            (light.min(31) << 3) | ((col.r >> 1) & 0b111),
            (glow.min(31) << 3) | ((col.b >> 1) & 0b111),
            (col.r & 0b1111_0000) | (col.b >> 4),
            (col.g & 0xFE) | u8::from(ao),
        ]
    }
}

impl Vertex for TerrainVertex {
    const QUADS_INDEX: Option<QuadIndexFormat> = Some(QuadIndexFormat::Uint32);
    const STRIDE: u64 = mem::size_of::<Self>() as u64;
}

/// Packed 8-byte Veloren fluid vertex (`pos_norm` + packed river velocity).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FluidVertex {
    pub pos_norm: u32,
    pub vel: u32,
}

// SAFETY: `FluidVertex` is `#[repr(C)]` containing only two `u32` fields with no padding.
unsafe impl Zeroable for FluidVertex {}
// SAFETY: Every bit pattern of two `u32` fields is valid and `FluidVertex` is `Copy`.
unsafe impl Pod for FluidVertex {}

impl FluidVertex {
    /// Packs chunk-local fluid position, face normal (`0=-X, 1=+X, 2=-Y, 3=+Y, 4=-Z, 5=+Z`),
    /// and 2D river velocity into 8 bytes.
    pub fn new(pos: Vec3<f32>, norm: Vec3<f32>, river_velocity: Vec2<f32>) -> Self {
        let (norm_axis, norm_dir) = norm
            .as_slice()
            .iter()
            .enumerate()
            .find(|(_i, e)| **e != 0.0)
            .unwrap_or((0, &1.0));
        let norm_bits = ((norm_axis << 1) | usize::from(*norm_dir > 0.0)) as u32;

        const EXTRA_NEG_Z: f32 = 65536.0;

        Self {
            pos_norm: ((pos.x as u32) & 0x003F)
                | (((pos.y as u32) & 0x003F) << 6)
                | ((((pos.z + EXTRA_NEG_Z).clamp(0.0, (1 << 17) as f32) as u32) & 0x1FFFF) << 12)
                | ((norm_bits & 0x7) << 29),
            vel: river_velocity
                .map2(Vec2::new(0, 16), |e, off| {
                    ((e * 1000.0 + 32768.9) as u16 as u32) << off
                })
                .reduce_bitor(),
        }
    }
}

impl Vertex for FluidVertex {
    const QUADS_INDEX: Option<QuadIndexFormat> = Some(QuadIndexFormat::Uint32);
    const STRIDE: u64 = mem::size_of::<Self>() as u64;
}

/// CPU-side backing storage for greedy-meshed per-chunk textures.
pub trait AtlasData {
    type SliceMut<'a>: Iterator
    where
        Self: 'a;

    fn blank_with_size(sz: Vec2<u16>) -> Self;
    fn slice_mut(&mut self, range: Range<usize>) -> Self::SliceMut<'_>;
}

/// Per-chunk Veloren terrain atlas data: packed RGBA8 `col_lights` and R8Uint block `kinds`.
#[derive(Clone, Debug)]
pub struct TerrainAtlasData {
    pub col_lights: Vec<[u8; 4]>,
    pub kinds: Vec<u8>,
}

impl TerrainAtlasData {
    /// Returns raw RGBA8 bytes for uploading to a `PixelFormatRGBA8Unorm` texture.
    pub fn col_lights_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.col_lights)
    }

    /// Returns raw R8Uint block-kind bytes for uploading to a `PixelFormatR8Uint` texture.
    pub fn kinds_bytes(&self) -> &[u8] {
        &self.kinds
    }
}

impl AtlasData for TerrainAtlasData {
    type SliceMut<'a> =
        std::iter::Zip<std::slice::IterMut<'a, [u8; 4]>, std::slice::IterMut<'a, u8>>;

    fn blank_with_size(sz: Vec2<u16>) -> Self {
        let len = usize::from(sz.x) * usize::from(sz.y);
        let col_lights =
            vec![TerrainVertex::make_col_light(18, 0, Rgb::new(72, 92, 64), true); len];
        let kinds = vec![0; len];
        Self { col_lights, kinds }
    }

    fn slice_mut(&mut self, range: Range<usize>) -> Self::SliceMut<'_> {
        self.col_lights[range.clone()]
            .iter_mut()
            .zip(self.kinds[range].iter_mut())
    }
}

/// A `Vec`-based mesh structure storing quad/triangle vertices on the CPU.
pub struct Mesh<V: Vertex> {
    verts: Vec<V>,
}

impl<V: Vertex> Clone for Mesh<V> {
    fn clone(&self) -> Self {
        Self {
            verts: self.verts.clone(),
        }
    }
}

impl<V: Vertex> Default for Mesh<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: Vertex> Mesh<V> {
    pub fn new() -> Self {
        Self { verts: Vec::new() }
    }

    pub fn clear(&mut self) {
        self.verts.clear();
    }

    pub fn vertices(&self) -> &[V] {
        &self.verts
    }

    pub fn vertices_mut(&mut self) -> &mut [V] {
        &mut self.verts
    }

    pub fn vertices_mut_vec(&mut self) -> &mut Vec<V> {
        &mut self.verts
    }

    pub fn push(&mut self, vert: V) {
        self.verts.push(vert);
    }

    pub fn push_tri(&mut self, tri: Tri<V>) {
        self.verts.push(tri.a);
        self.verts.push(tri.b);
        self.verts.push(tri.c);
    }

    /// Pushes a quad using Veloren's `[b, c, a, d]` vertex ordering when `QUADS_INDEX` is enabled,
    /// matching repeating quad indices `[0, 1, 2, 2, 1, 3]` -> `(b, c, a), (a, c, d)` CCW.
    pub fn push_quad(&mut self, quad: Quad<V>) {
        if V::QUADS_INDEX.is_some() {
            self.verts.push(quad.b);
            self.verts.push(quad.c);
            self.verts.push(quad.a);
            self.verts.push(quad.d);
        } else {
            self.verts.push(quad.a);
            self.verts.push(quad.b);
            self.verts.push(quad.c);

            self.verts.push(quad.c);
            self.verts.push(quad.d);
            self.verts.push(quad.a);
        }
    }

    pub fn push_mesh(&mut self, other: &Mesh<V>) {
        self.verts.extend_from_slice(other.vertices());
    }

    pub fn iter(&self) -> std::slice::Iter<'_, V> {
        self.verts.iter()
    }

    pub fn len(&self) -> usize {
        self.verts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.verts.is_empty()
    }

    /// Number of indexed triangles produced by repeating quad indices (6 indices per 4 vertices).
    pub fn quad_index_count(&self) -> usize {
        if V::QUADS_INDEX.is_some() {
            (self.verts.len() / 4) * 6
        } else {
            self.verts.len()
        }
    }
}

impl<V: Vertex> IntoIterator for Mesh<V> {
    type IntoIter = std::vec::IntoIter<V>;
    type Item = V;

    fn into_iter(self) -> Self::IntoIter {
        self.verts.into_iter()
    }
}

impl<V: Vertex> FromIterator<Tri<V>> for Mesh<V> {
    fn from_iter<I: IntoIterator<Item = Tri<V>>>(tris: I) -> Self {
        let mut this = Self::new();
        let tris = tris.into_iter();
        let (lower, upper) = tris.size_hint();
        this.verts.reserve(3 * upper.unwrap_or(lower));
        tris.fold(this, |mut this, tri| {
            this.push_tri(tri);
            this
        })
    }
}

impl<V: Vertex> FromIterator<Quad<V>> for Mesh<V> {
    fn from_iter<I: IntoIterator<Item = Quad<V>>>(quads: I) -> Self {
        let mut this = Self::new();
        let quads = quads.into_iter();
        let (lower, upper) = quads.size_hint();
        this.verts
            .reserve(if V::QUADS_INDEX.is_some() { 4 } else { 6 } * upper.unwrap_or(lower));
        quads.fold(this, |mut this, quad| {
            this.push_quad(quad);
            this
        })
    }
}

/// CPU-side triangle.
pub struct Tri<V: Vertex> {
    pub a: V,
    pub b: V,
    pub c: V,
}

impl<V: Vertex> Tri<V> {
    pub fn new(a: V, b: V, c: V) -> Self {
        Self { a, b, c }
    }
}

/// CPU-side quad.
pub struct Quad<V: Vertex> {
    pub a: V,
    pub b: V,
    pub c: V,
    pub d: V,
}

impl<V: Vertex> Quad<V> {
    pub fn new(a: V, b: V, c: V, d: V) -> Self {
        Self { a, b, c, d }
    }

    #[must_use]
    pub fn rotated_by(self, n: usize) -> Self {
        let verts = [self.a, self.b, self.c, self.d];
        Self {
            a: verts[n % 4],
            b: verts[(1 + n) % 4],
            c: verts[(2 + n) % 4],
            d: verts[(3 + n) % 4],
        }
    }
}

/// Closure evaluating chunk light/glow values in world coordinates.
pub type LightMapFn = Arc<dyn Fn(Vec3<i32>) -> f32 + Send + Sync>;

/// Complete CPU mesh output for a single Veloren 32×32 terrain chunk.
pub struct VelorenChunkMesh {
    pub opaque: Mesh<TerrainVertex>,
    pub fluid: Mesh<FluidVertex>,
    pub atlas_data: TerrainAtlasData,
    pub atlas_size: Vec2<u16>,
    pub bounds: Aabb<f32>,
    pub alt_indices: AltIndices,
    pub sun_occluder_z_bounds: (f32, f32),
    pub light_map: LightMapFn,
    pub glow_map: LightMapFn,
}

/// Generates repeating `u32` quad indices `[0, 1, 2, 2, 1, 3, ...]` for `quad_count` quads.
pub fn build_quad_indices_u32(quad_count: usize) -> Vec<u32> {
    let mut indices = Vec::with_capacity(quad_count * 6);
    for q in 0..quad_count {
        let base = (q * 4) as u32;
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }
    indices
}
