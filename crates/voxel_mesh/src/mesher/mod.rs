//! Voxel chunk meshing for Aetherwork worlds.
//!
//! Lifted from `aetherwork::client_app::mesher` (chunk greedy/smooth-lit mesher,
//! 3x3 cross-chunk light BFS, custom 3D fixtures, water surfaces, and mod models).

use crate::{BlockVertex, ChunkCoord, ChunkMesh};
use content_loader::{ModModelAsset, ModelFace};
use engine_core::{
    block_light_attenuation, block_light_emission, collect_rivers_for_bounds_with_ceiling,
    fluid_def_of_block, is_block_collidable, is_block_opaque, is_block_solid, is_fluid_block,
    is_sapling_block, is_submerged_aquatic_block, is_translucent_solid_block, is_tree_leaf_block,
    is_water_block, is_wildflower_block, sample_river_from_segments, BlockPos, ChunkSection,
    VoxelChunk, WorldFluidDef, WorldFluidKind, BLOCK_ABYSSAL_ANEMONE, BLOCK_AETHER_CRYSTAL_CLUSTER,
    BLOCK_AETHER_CRYSTAL_SPIRE, BLOCK_AETHER_GLASS, BLOCK_AETHER_TORCH, BLOCK_AIR,
    BLOCK_BRASS_CASING, BLOCK_BRASS_LANTERN, BLOCK_CACTUS, BLOCK_CHERRY_LEAVES,
    BLOCK_CHERRY_SAPLING, BLOCK_COPPER_COIL, BLOCK_DESERT_SAGE, BLOCK_DESERT_SAND,
    BLOCK_DRIFT_ROOT, BLOCK_FOREST_FERN, BLOCK_FROST_BERRY_BUSH, BLOCK_FURNACE, BLOCK_GLOW_LICHEN,
    BLOCK_GLOW_MUSHROOM, BLOCK_GLOW_VINE, BLOCK_HEALING_CRYSTAL, BLOCK_ICE, BLOCK_KELP_FROND,
    BLOCK_LEAF_FOLIAGE, BLOCK_LOOM, BLOCK_LOTUS_PAD, BLOCK_MAPLE_LEAVES, BLOCK_MAPLE_SAPLING,
    BLOCK_MILLSTONE, BLOCK_MIXER_VAT, BLOCK_PINE_LEAVES, BLOCK_PINE_SAPLING, BLOCK_PRICKLY_PEAR,
    BLOCK_PRISM_CORAL, BLOCK_REDWOOD_LOG, BLOCK_REDWOOD_SAPLING, BLOCK_RED_TOADSTOOL,
    BLOCK_RIVER_WATER, BLOCK_SEAGRASS_TUFT, BLOCK_SKY_BLOSSOM_VINE, BLOCK_SNOW_DRIFT,
    BLOCK_SNOW_LAYER, BLOCK_STALACTITE, BLOCK_STORM_REED, BLOCK_STORM_SLATE, BLOCK_TALL_GRASS,
    BLOCK_TIMBER_LOG, BLOCK_TIMBER_PLANK, BLOCK_TROPICAL_HIBISCUS, BLOCK_WILDFLOWER_AETHER,
    BLOCK_WILDFLOWER_LAVENDER, BLOCK_WILDFLOWER_ROSE, BLOCK_WILD_SHRUB, BLOCK_WORKBENCH,
    CHUNK_SIZE_X, CHUNK_SIZE_Y, CHUNK_SIZE_Z, DEFAULT_WORLD_CEILING, SECTION_SIZE_Y,
};
use std::collections::VecDeque;
use std::sync::Arc;

pub const SHELTERED_TEX_LAYER_BIT: u32 = 1 << 31;
pub const CHUNK_VERTEX_BIT: u32 = 1 << 28;
pub(super) const SMOOTH_MASK_BIT: u32 = 1 << 29;
pub const SKY_LIGHT_SHIFT: u32 = 16;
pub const BLOCK_LIGHT_SHIFT: u32 = 20;
pub const AO_DEPTH_SHIFT: u32 = 24;
pub(super) const LIGHT_NIBBLE_MASK: u32 = 0xF;

#[inline(always)]
pub fn pack_rgb555_layer(rgb: [u8; 3]) -> u32 {
    let r = ((rgb[0] as u32) >> 3) & 31;
    let g = ((rgb[1] as u32) >> 3) & 31;
    let b = ((rgb[2] as u32) >> 3) & 31;
    0x8000 | (r << 10) | (g << 5) | b
}

#[inline(always)]
pub fn shade_rgb(rgb: [u8; 3], factor: f32) -> [u8; 3] {
    [
        ((rgb[0] as f32) * factor).clamp(0.0, 255.0) as u8,
        ((rgb[1] as f32) * factor).clamp(0.0, 255.0) as u8,
        ((rgb[2] as f32) * factor).clamp(0.0, 255.0) as u8,
    ]
}

#[inline(always)]
pub fn pack_light_bits(sky: u8, block: u8, ao_or_depth: u8) -> u32 {
    (((sky.min(15) as u32) & LIGHT_NIBBLE_MASK) << SKY_LIGHT_SHIFT)
        | (((block.min(15) as u32) & LIGHT_NIBBLE_MASK) << BLOCK_LIGHT_SHIFT)
        | (((ao_or_depth.min(15) as u32) & LIGHT_NIBBLE_MASK) << AO_DEPTH_SHIFT)
}

#[inline(always)]
pub fn resolve_block_tex_layer(block_id: u16) -> u32 {
    if (block_id as usize) < engine_core::MAX_BUILTIN_BLOCK_ID
        || (engine_core::MOD_BLOCK_ID_START..=engine_core::MOD_BLOCK_ID_MAX).contains(&block_id)
    {
        engine_core::block_def(block_id).tex_layer as u32
    } else {
        block_id as u32
    }
}

#[inline(always)]
pub fn pack_voxel_tex_layer(
    block_id: u16,
    sky: u8,
    block: u8,
    ao_or_depth: u8,
    sheltered: bool,
) -> u32 {
    resolve_block_tex_layer(block_id)
        | pack_light_bits(sky, block, ao_or_depth)
        | if sheltered {
            SHELTERED_TEX_LAYER_BIT
        } else {
            0
        }
}

#[inline(always)]
pub(super) fn snow_slab_height(block: u16) -> Option<f32> {
    match block {
        BLOCK_SNOW_LAYER => Some(0.26),
        BLOCK_SNOW_DRIFT => Some(0.62),
        _ => None,
    }
}

#[inline(always)]
pub(super) fn is_custom_fixture(block: u16) -> bool {
    engine_core::block_def(block).has(engine_core::BFLAG_CUSTOM_FIXTURE)
        || has_mod_model_for_block(block)
}

#[inline(always)]
pub(super) fn is_full_cube_solid(block: u16) -> bool {
    is_block_solid(block)
        && !is_translucent_solid_block(block)
        && snow_slab_height(block).is_none()
        && !is_fluid_block(block)
        && !is_custom_fixture(block)
}

const LIGHT_W: usize = CHUNK_SIZE_X + 2;
const LIGHT_D: usize = CHUNK_SIZE_Z + 2;
const LIGHT_XZ: usize = LIGHT_W * LIGHT_D;

mod chunk;

pub use chunk::{
    mesh_chunk, mesh_chunk_with_facings, mesh_chunk_with_seed, mesh_chunk_with_seed_and_ceiling,
};

/// Loaded 8-neighborhood of chunks around the chunk being meshed.
#[derive(Clone, Default)]
pub struct ChunkNeighbors {
    pub neg_x: Option<Arc<VoxelChunk>>,
    pub pos_x: Option<Arc<VoxelChunk>>,
    pub neg_z: Option<Arc<VoxelChunk>>,
    pub pos_z: Option<Arc<VoxelChunk>>,
    pub neg_x_neg_z: Option<Arc<VoxelChunk>>,
    pub pos_x_neg_z: Option<Arc<VoxelChunk>>,
    pub neg_x_pos_z: Option<Arc<VoxelChunk>>,
    pub pos_x_pos_z: Option<Arc<VoxelChunk>>,
}

#[allow(clippy::too_many_arguments)]
pub fn push_quad_uv(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    uv_scale: [f32; 2],
    tex_layer: u32,
) {
    let base = vertices.len() as u32;
    let [u, v] = uv_scale;
    vertices.push(BlockVertex {
        pos: p0,
        normal,
        uv: [0.0, 0.0],
        tex_layer,
    });
    vertices.push(BlockVertex {
        pos: p1,
        normal,
        uv: [u, 0.0],
        tex_layer,
    });
    vertices.push(BlockVertex {
        pos: p2,
        normal,
        uv: [u, v],
        tex_layer,
    });
    vertices.push(BlockVertex {
        pos: p3,
        normal,
        uv: [0.0, v],
        tex_layer,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn push_quad_uv_corner_tex(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    uv_scale: [f32; 2],
    tex_layers: [u32; 4],
) {
    let base = vertices.len() as u32;
    let [u, v] = uv_scale;
    vertices.push(BlockVertex {
        pos: p0,
        normal,
        uv: [0.0, 0.0],
        tex_layer: tex_layers[0],
    });
    vertices.push(BlockVertex {
        pos: p1,
        normal,
        uv: [u, 0.0],
        tex_layer: tex_layers[1],
    });
    vertices.push(BlockVertex {
        pos: p2,
        normal,
        uv: [u, v],
        tex_layer: tex_layers[2],
    });
    vertices.push(BlockVertex {
        pos: p3,
        normal,
        uv: [0.0, v],
        tex_layer: tex_layers[3],
    });
    let light_sum = |t: u32| -> u32 {
        ((t >> SKY_LIGHT_SHIFT) & LIGHT_NIBBLE_MASK)
            + ((t >> BLOCK_LIGHT_SHIFT) & LIGHT_NIBBLE_MASK)
            + ((t >> AO_DEPTH_SHIFT) & LIGHT_NIBBLE_MASK)
    };
    if light_sum(tex_layers[0]) + light_sum(tex_layers[2])
        < light_sum(tex_layers[1]) + light_sum(tex_layers[3])
    {
        indices.extend_from_slice(&[base + 1, base + 2, base + 3, base + 1, base + 3, base]);
    } else {
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn push_quad(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    tex_layer: u32,
) {
    push_quad_uv(
        vertices,
        indices,
        p0,
        p1,
        p2,
        p3,
        normal,
        [1.0, 1.0],
        tex_layer,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn push_quad_const_uv(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
    tex_layer: u32,
) {
    let base = vertices.len() as u32;
    vertices.push(BlockVertex {
        pos: p0,
        normal,
        uv,
        tex_layer,
    });
    vertices.push(BlockVertex {
        pos: p1,
        normal,
        uv,
        tex_layer,
    });
    vertices.push(BlockVertex {
        pos: p2,
        normal,
        uv,
        tex_layer,
    });
    vertices.push(BlockVertex {
        pos: p3,
        normal,
        uv,
        tex_layer,
    });
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

pub fn push_box(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    min: [f32; 3],
    max: [f32; 3],
    tex_layer: u32,
) {
    let (x0, x1) = (min[0].min(max[0]), min[0].max(max[0]));
    let (y0, y1) = (min[1].min(max[1]), min[1].max(max[1]));
    let (z0, z1) = (min[2].min(max[2]), min[2].max(max[2]));

    push_quad(
        vertices,
        indices,
        [x0, y1, z1],
        [x1, y1, z1],
        [x1, y1, z0],
        [x0, y1, z0],
        [0.0, 1.0, 0.0],
        tex_layer,
    );
    push_quad(
        vertices,
        indices,
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [x0, y0, z1],
        [0.0, -1.0, 0.0],
        tex_layer,
    );
    push_quad(
        vertices,
        indices,
        [x1, y0, z1],
        [x1, y0, z0],
        [x1, y1, z0],
        [x1, y1, z1],
        [1.0, 0.0, 0.0],
        tex_layer,
    );
    push_quad(
        vertices,
        indices,
        [x0, y0, z0],
        [x0, y0, z1],
        [x0, y1, z1],
        [x0, y1, z0],
        [-1.0, 0.0, 0.0],
        tex_layer,
    );
    push_quad(
        vertices,
        indices,
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
        [0.0, 0.0, 1.0],
        tex_layer,
    );
    push_quad(
        vertices,
        indices,
        [x1, y0, z0],
        [x0, y0, z0],
        [x0, y1, z0],
        [x1, y1, z0],
        [0.0, 0.0, -1.0],
        tex_layer,
    );
}

#[inline]
pub(super) fn rotate_euler_xyz(v: [f32; 3], origin: [f32; 3], rot_deg: [f32; 3]) -> [f32; 3] {
    let mut x = v[0] - origin[0];
    let mut y = v[1] - origin[1];
    let mut z = v[2] - origin[2];

    if rot_deg[0].abs() > 1e-4 {
        let (s, c) = rot_deg[0].to_radians().sin_cos();
        let ny = y * c - z * s;
        let nz = y * s + z * c;
        y = ny;
        z = nz;
    }
    if rot_deg[1].abs() > 1e-4 {
        let (s, c) = rot_deg[1].to_radians().sin_cos();
        let nx = x * c + z * s;
        let nz = -x * s + z * c;
        x = nx;
        z = nz;
    }
    if rot_deg[2].abs() > 1e-4 {
        let (s, c) = rot_deg[2].to_radians().sin_cos();
        let nx = x * c - y * s;
        let ny = x * s + y * c;
        x = nx;
        y = ny;
    }

    [x + origin[0], y + origin[1], z + origin[2]]
}

#[inline]
pub(super) fn resolve_model_face_layer(
    model: &ModModelAsset,
    face: Option<&ModelFace>,
    default_layer: u16,
) -> u16 {
    if let Some(tex_ref) = face.and_then(|f| f.texture.as_deref()) {
        let resolved = model
            .textures
            .get(tex_ref)
            .map(|s| s.as_str())
            .unwrap_or(tex_ref);
        let stem = resolved
            .rsplit('/')
            .next()
            .unwrap_or(resolved)
            .trim_end_matches(".png")
            .trim_end_matches(".tga")
            .trim_end_matches(".ppm");
        if let Some(layer) = crate::packs::layer_for_key(stem) {
            return layer as u16;
        }
    }
    default_layer
}

#[derive(Debug, Clone)]
pub struct ModModelEntry {
    pub asset: ModModelAsset,
    pub scale: f32,
    pub y_offset: f32,
    pub default_layer: u16,
}

#[derive(Default)]
struct ModModelRegistry {
    by_target: std::collections::HashMap<String, Arc<ModModelEntry>>,
    by_block_id: std::collections::HashMap<u16, Arc<ModModelEntry>>,
}

static HAS_MOD_MODELS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOD_MODEL_REGISTRY: std::sync::OnceLock<std::sync::RwLock<Arc<ModModelRegistry>>> =
    std::sync::OnceLock::new();

fn mod_model_registry_lock() -> &'static std::sync::RwLock<Arc<ModModelRegistry>> {
    MOD_MODEL_REGISTRY.get_or_init(|| std::sync::RwLock::new(Arc::new(ModModelRegistry::default())))
}

pub fn sync_mod_models_from_packs<F>(packs: &[content_loader::LoadedPack], resolve_block_id: F)
where
    F: Fn(&str) -> Option<u16>,
{
    let mut reg = ModModelRegistry::default();
    for pack in packs {
        for binding in &pack.model_bindings {
            let Some(asset) = pack.models.get(&binding.target_id) else {
                continue;
            };
            let default_layer = binding
                .default_texture
                .as_deref()
                .and_then(crate::packs::layer_for_key)
                .unwrap_or(BLOCK_BRASS_CASING as u32) as u16;
            let entry = Arc::new(ModModelEntry {
                asset: asset.clone(),
                scale: binding.scale.max(0.01),
                y_offset: binding.y_offset,
                default_layer,
            });
            if let Some(bid) = resolve_block_id(&binding.target_id) {
                reg.by_block_id.insert(bid, Arc::clone(&entry));
            }
            reg.by_target.insert(binding.target_id.clone(), entry);
        }
    }
    let non_empty = !reg.by_target.is_empty() || !reg.by_block_id.is_empty();
    if let Ok(mut guard) = mod_model_registry_lock().write() {
        *guard = Arc::new(reg);
        HAS_MOD_MODELS.store(non_empty, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
pub fn has_mod_model_for_block(block_id: u16) -> bool {
    if !HAS_MOD_MODELS.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    mod_model_registry_lock()
        .read()
        .ok()
        .is_some_and(|r| r.by_block_id.contains_key(&block_id))
}

#[inline]
pub fn mod_model_for_block(block_id: u16) -> Option<Arc<ModModelEntry>> {
    if !HAS_MOD_MODELS.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    mod_model_registry_lock()
        .read()
        .ok()
        .and_then(|r| r.by_block_id.get(&block_id).cloned())
}

#[inline]
fn rotate_y_around(p: [f32; 3], pivot: [f32; 3], yaw_rad: f32) -> [f32; 3] {
    if yaw_rad.abs() <= 1e-5 {
        return p;
    }
    let (sy, cy) = yaw_rad.sin_cos();
    let dx = p[0] - pivot[0];
    let dz = p[2] - pivot[2];
    [
        pivot[0] + dx * cy + dz * sy,
        p[1],
        pivot[2] - dx * sy + dz * cy,
    ]
}

#[allow(clippy::too_many_arguments)]
pub fn push_mod_model_geometry_animated(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    model: &ModModelAsset,
    world_origin: [f32; 3],
    scale: f32,
    yaw_rad: f32,
    _anim_time_secs: f32,
    _clip_hint: Option<&str>,
    default_layer: u16,
    sky: u8,
    blk: u8,
    ao: u8,
    sheltered: bool,
) {
    let s = scale.max(0.01);
    let tx_point = |p: [f32; 3]| -> [f32; 3] {
        let p = rotate_y_around(p, [0.5, 0.0, 0.5], yaw_rad);
        [
            world_origin[0] + p[0] * s,
            world_origin[1] + p[1] * s,
            world_origin[2] + p[2] * s,
        ]
    };
    let tx_normal = |n: [f32; 3]| -> [f32; 3] { rotate_y_around(n, [0.0, 0.0, 0.0], yaw_rad) };

    for cube in &model.cubes {
        let inf = cube.inflate;
        let x0 = cube.from[0].min(cube.to[0]) - inf;
        let y0 = cube.from[1].min(cube.to[1]) - inf;
        let z0 = cube.from[2].min(cube.to[2]) - inf;
        let x1 = cube.from[0].max(cube.to[0]) + inf;
        let y1 = cube.from[1].max(cube.to[1]) + inf;
        let z1 = cube.from[2].max(cube.to[2]) + inf;

        let xform = |p: [f32; 3]| tx_point(rotate_euler_xyz(p, cube.origin, cube.rotation_deg));
        let xform_n = |n: [f32; 3]| tx_normal(rotate_euler_xyz(n, [0.0; 3], cube.rotation_deg));

        let face_specs = [
            (
                [x0, y1, z1],
                [x1, y1, z1],
                [x1, y1, z0],
                [x0, y1, z0],
                [0.0, 1.0, 0.0],
                cube.faces.up.as_ref(),
            ),
            (
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y0, z1],
                [x0, y0, z1],
                [0.0, -1.0, 0.0],
                cube.faces.down.as_ref(),
            ),
            (
                [x1, y0, z1],
                [x1, y0, z0],
                [x1, y1, z0],
                [x1, y1, z1],
                [1.0, 0.0, 0.0],
                cube.faces.east.as_ref(),
            ),
            (
                [x0, y0, z0],
                [x0, y0, z1],
                [x0, y1, z1],
                [x0, y1, z0],
                [-1.0, 0.0, 0.0],
                cube.faces.west.as_ref(),
            ),
            (
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
                [0.0, 0.0, 1.0],
                cube.faces.south.as_ref(),
            ),
            (
                [x1, y0, z0],
                [x0, y0, z0],
                [x0, y1, z0],
                [x1, y1, z0],
                [0.0, 0.0, -1.0],
                cube.faces.north.as_ref(),
            ),
        ];

        for (p0, p1, p2, p3, n, face_opt) in face_specs {
            let layer_id = resolve_model_face_layer(model, face_opt, default_layer);
            let packed = pack_voxel_tex_layer(layer_id, sky, blk, ao, sheltered);
            let uv = face_opt.map(|f| f.uv).unwrap_or([0.0, 0.0, 1.0, 1.0]);
            let rn = xform_n(n);
            let base = vertices.len() as u32;
            vertices.push(BlockVertex {
                pos: xform(p0),
                normal: rn,
                uv: [uv[0], uv[3]],
                tex_layer: packed,
            });
            vertices.push(BlockVertex {
                pos: xform(p1),
                normal: rn,
                uv: [uv[2], uv[3]],
                tex_layer: packed,
            });
            vertices.push(BlockVertex {
                pos: xform(p2),
                normal: rn,
                uv: [uv[2], uv[1]],
                tex_layer: packed,
            });
            vertices.push(BlockVertex {
                pos: xform(p3),
                normal: rn,
                uv: [uv[0], uv[1]],
                tex_layer: packed,
            });
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    if !model.obj_vertices.is_empty() && !model.obj_indices.is_empty() {
        let packed = pack_voxel_tex_layer(default_layer, sky, blk, ao, sheltered);
        let base = vertices.len() as u32;
        for v in &model.obj_vertices {
            vertices.push(BlockVertex {
                pos: tx_point(v.pos),
                normal: tx_normal(v.normal),
                uv: v.uv,
                tex_layer: packed,
            });
        }
        for &idx in &model.obj_indices {
            indices.push(base + idx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn push_mod_model_geometry(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    model: &ModModelAsset,
    world_origin: [f32; 3],
    scale: f32,
    default_layer: u16,
    sky: u8,
    blk: u8,
    ao: u8,
    sheltered: bool,
) {
    push_mod_model_geometry_animated(
        vertices,
        indices,
        model,
        world_origin,
        scale,
        0.0,
        0.0,
        None,
        default_layer,
        sky,
        blk,
        ao,
        sheltered,
    );
}

#[inline]
pub(super) fn rotate_vertices_cardinal(verts: &mut [BlockVertex], cx: f32, cz: f32, facing: u8) {
    let f = facing & 3;
    if f == 0 {
        return;
    }
    for v in verts {
        let dx = v.pos[0] - cx;
        let dz = v.pos[2] - cz;
        let (rx, rz, rnx, rnz) = match f {
            1 => (-dz, dx, -v.normal[2], v.normal[0]),
            2 => (-dx, -dz, -v.normal[0], -v.normal[2]),
            _ => (dz, -dx, v.normal[2], -v.normal[0]),
        };
        v.pos[0] = cx + rx;
        v.pos[2] = cz + rz;
        v.normal[0] = rnx;
        v.normal[2] = rnz;
    }
}

pub fn append_chunk_mesh(dst: &mut ChunkMesh, src: &ChunkMesh) {
    if !src.vertices.is_empty() {
        let base = dst.vertices.len() as u32;
        dst.vertices.extend_from_slice(&src.vertices);
        dst.indices.reserve(src.indices.len());
        dst.indices
            .extend(src.indices.iter().map(|&idx| idx + base));
    }
    if !src.water_vertices.is_empty() {
        let base = dst.water_vertices.len() as u32;
        dst.water_vertices.extend_from_slice(&src.water_vertices);
        dst.water_indices.reserve(src.water_indices.len());
        dst.water_indices
            .extend(src.water_indices.iter().map(|&idx| idx + base));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{water_block_for_level, BLOCK_MEADOW_TURF, BLOCK_STORM_SLATE, BLOCK_WATER};

    #[test]
    fn greedy_meshing_reduces_flat_chunk_triangles_and_scales_uvs() {
        let mut chunk = VoxelChunk::new_empty(0, 0);
        for ly in 0..=20 {
            let block = if ly == 20 {
                BLOCK_MEADOW_TURF
            } else {
                BLOCK_STORM_SLATE
            };
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    chunk.set(lx, ly, lz, block);
                }
            }
        }

        let (_, mesh) = mesh_chunk(&chunk, &ChunkNeighbors::default());
        assert_eq!(mesh.vertices.len(), 36);
        assert_eq!(mesh.indices.len(), 54);
        assert!(mesh
            .vertices
            .iter()
            .any(|v| v.normal == [0.0, 1.0, 0.0] && v.uv == [16.0, 16.0]));
    }

    #[test]
    fn greedy_meshing_culls_across_chunk_neighbors() {
        let mut center = VoxelChunk::new_empty(0, 0);
        let mut pos_x = VoxelChunk::new_empty(1, 0);
        for ly in 0..=16 {
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    center.set(lx, ly, lz, BLOCK_STORM_SLATE);
                    pos_x.set(lx, ly, lz, BLOCK_STORM_SLATE);
                }
            }
        }

        let (_, isolated) = mesh_chunk(&center, &ChunkNeighbors::default());
        let neighbors = ChunkNeighbors {
            pos_x: Some(Arc::new(pos_x)),
            ..Default::default()
        };
        let (_, with_neighbor) = mesh_chunk(&center, &neighbors);

        assert!(with_neighbor.indices.len() < isolated.indices.len());
        assert!(!with_neighbor
            .vertices
            .iter()
            .any(|v| v.normal == [1.0, 0.0, 0.0]));
    }

    #[test]
    fn water_separates_into_translucent_mesh_and_high_peaks_mesh_fast() {
        let mut chunk = VoxelChunk::new_empty(47, 45);
        for sy in 0..560 {
            chunk.fill_section_uniform(sy, BLOCK_STORM_SLATE);
        }
        chunk.set(4, 8960, 4, BLOCK_MEADOW_TURF);
        chunk.set(5, 8960, 4, BLOCK_WATER);
        chunk.set(6, 8960, 4, water_block_for_level(6));

        let (_, mesh) = mesh_chunk_with_seed(42_026, &chunk, &ChunkNeighbors::default());
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.water_vertices.is_empty());
        assert!(!mesh.water_indices.is_empty());
        assert!(!mesh
            .vertices
            .iter()
            .any(|v| engine_core::is_water_block(v.tex_layer as u16)));
        assert!(mesh
            .water_vertices
            .iter()
            .any(|v| (v.tex_layer & 0xFFFF) == BLOCK_WATER as u32 && v.pos[1] > 8960.0));
    }

    #[test]
    fn water_stays_flat_without_falling_side_curtains_at_unloaded_render_edges() {
        let mut chunk = VoxelChunk::new_empty(0, 0);
        chunk.fill_section_uniform(0, BLOCK_STORM_SLATE);
        for z in 0..CHUNK_SIZE_Z {
            for x in 0..CHUNK_SIZE_X {
                chunk.set(x, 16, z, BLOCK_WATER);
            }
        }

        let (_, isolated) = mesh_chunk(&chunk, &ChunkNeighbors::default());
        assert!(!isolated.water_vertices.is_empty());
        assert!(isolated
            .water_vertices
            .iter()
            .all(|v| v.normal[1] > 0.99 && (v.pos[1] - 16.88).abs() < 1e-4));

        let mut air_pos_x = VoxelChunk::new_empty(1, 0);
        air_pos_x.fill_section_uniform(0, BLOCK_STORM_SLATE);
        let (_, with_air_neighbor) = mesh_chunk(
            &chunk,
            &ChunkNeighbors {
                pos_x: Some(Arc::new(air_pos_x)),
                ..Default::default()
            },
        );
        assert!(with_air_neighbor
            .water_vertices
            .iter()
            .any(|v| v.normal == [1.0, 0.0, 0.0]));
    }
}
