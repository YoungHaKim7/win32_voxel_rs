//! Aetherwork CPU-side meshing, 3D math (Metal + Vulkan projections), lighting uniforms,
//! and procedural + pack-overridden 2D-array block texture atlas.

pub mod graphics;
pub mod math;
pub mod mesher;
pub mod packs;

use serde::{Deserialize, Serialize};
use std::mem::size_of;

/// 2D chunk column coordinate `(cx, cz)` in chunk-space (`16x16` blocks per chunk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChunkCoord {
    /// Chunk X index (`floor(world_x / 16)`).
    pub cx: i32,
    /// Chunk Z index (`floor(world_z / 16)`).
    pub cz: i32,
}

/// Vertex layout shared by chunk terrain, fixtures, entities, and water meshes (36 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlockVertex {
    /// World-space vertex position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Outward surface normal `[nx, ny, nz]`.
    pub normal: [f32; 3],
    /// Texture atlas UV coordinates `[u, v]` (or water flow vector for fluid quads).
    pub uv: [f32; 2],
    /// Bit-packed texture layer, sky/block light levels, ambient occlusion/depth, and flags.
    pub tex_layer: u32,
}

const _: () = assert!(size_of::<BlockVertex>() == 36);

/// Computes the axis-aligned bounding box `(min, max)` of a vertex slice, or `None` if empty.
pub fn compute_vertex_bounds(verts: &[BlockVertex]) -> Option<([f32; 3], [f32; 3])> {
    let first = verts.first()?;
    let mut min = first.pos;
    let mut max = first.pos;
    for v in &verts[1..] {
        for axis in 0..3 {
            if v.pos[axis] < min[axis] {
                min[axis] = v.pos[axis];
            }
            if v.pos[axis] > max[axis] {
                max[axis] = v.pos[axis];
            }
        }
    }
    Some((min, max))
}

/// CPU-side geometry for a meshed chunk, split into opaque and translucent/water passes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChunkMesh {
    /// Associated chunk coordinate (`None` for dynamic meshes).
    pub coord: Option<ChunkCoord>,
    /// Opaque/cutout geometry vertices.
    pub vertices: Vec<BlockVertex>,
    /// Opaque/cutout triangle indices.
    pub indices: Vec<u32>,
    /// Translucent water/glass/ice/crystal vertices.
    #[serde(default)]
    pub water_vertices: Vec<BlockVertex>,
    /// Translucent water/glass/ice/crystal triangle indices.
    #[serde(default)]
    pub water_indices: Vec<u32>,
}

impl ChunkMesh {
    /// Returns the AABB `(min, max)` of the opaque geometry, if non-empty.
    pub fn compute_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        compute_vertex_bounds(&self.vertices)
    }

    /// Returns the AABB `(min, max)` of the translucent geometry, if non-empty.
    pub fn compute_water_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        compute_vertex_bounds(&self.water_vertices)
    }
}
