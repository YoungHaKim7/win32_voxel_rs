//! Deterministic aerial, surface, and marine megastructures:
//! - **Floating Aether-Drift Isles**: sculpted sky islands and companion satellite shards
//!   embedded with glowing `AetherCrystal` buoyancy cores, lush surface groves, occasional
//!   sky-spring waterfalls cascading into stone-founded plunge pools, and rich hanging
//!   underside curtains of `BLOCK_DRIFT_ROOT`, `BLOCK_SKY_BLOSSOM_VINE`, `BLOCK_GLOW_VINE`,
//!   and `BLOCK_STALACTITE`.
//! - **Massive Ancient Titan Trees**: biome-driven Elder Redwood Titans, Aether-Canopy
//!   World-Trees, and Lumina Canopy Ancients with grounded buttress roots, continuous
//!   stepped boughs, layered canopies, and hanging underside flora.
//! - **Surreal Surface Landmarks**: Aeolian Wind-Arches, Mirror-Salt Travertine Terraces,
//!   Basalt Organ Forests, Fulgurite Ribbon Arches, Petrified Spirals, and Bioluminescent
//!   Canopy Bridges.
//! - **Underwater Biodomes, Precursor Ruins & Marine Landmarks**: glass-domed submerged
//!   island refuges, Precursor Arcology rings, and sunken seabed foundation pillars.
//!
//! All generation depends strictly on world coordinates `(world_seed, world_ceiling, wx, wy, wz)`
//! and uses thread-local `192×192` / `160×160` region caches so chunk borders stitch seamlessly.

use std::cell::RefCell;
use std::sync::Arc;

use crate::biomes::sample_biome_at;
use crate::volcano::volcanic_region_hazard;
use crate::waterways::RiverSegment;
use crate::world::{
    clamp_world_ceiling, is_block_collidable, is_tree_leaf_block, max_terrain_y_for_ceiling,
    sample_raw_continental_height_with_ceiling, sea_level_for_ceiling, VoxelChunk,
    BLOCK_ABYSSAL_ANEMONE, BLOCK_AETHERIUM_ORE, BLOCK_AETHER_CRYSTAL, BLOCK_AETHER_CRYSTAL_CLUSTER,
    BLOCK_AETHER_CRYSTAL_SPIRE, BLOCK_AETHER_GLASS, BLOCK_AIR, BLOCK_AMBER_RESIN,
    BLOCK_ARCOLOGY_GLASS, BLOCK_BRASS_CASING, BLOCK_CAVERN_MOSS, BLOCK_CHERRY_LEAVES,
    BLOCK_COPPER_COIL, BLOCK_DESERT_SAND, BLOCK_DRIFT_ROOT, BLOCK_DRIPSTONE, BLOCK_FERROCRETE,
    BLOCK_FOREST_FERN, BLOCK_FROST_BERRY_BUSH, BLOCK_GLOW_MUSHROOM, BLOCK_GLOW_VINE, BLOCK_ICE,
    BLOCK_LAVENDER_TURF, BLOCK_LEAF_FOLIAGE, BLOCK_MAGMA_CRUST, BLOCK_MAPLE_LEAVES,
    BLOCK_MEADOW_TURF, BLOCK_OBSIDIAN_GLASS, BLOCK_PERMAFROST_TURF, BLOCK_PINE_LEAVES,
    BLOCK_PRECURSOR_ALLOY, BLOCK_PRECURSOR_PAVING, BLOCK_PRISM_CORAL, BLOCK_REDWOOD_LOG,
    BLOCK_RICH_LOAM, BLOCK_SALT_CRYSTAL, BLOCK_SANDSTONE_CARVED, BLOCK_SKY_BLOSSOM_VINE,
    BLOCK_SNOW_DRIFT, BLOCK_SOLAR_AETHER_CRYSTAL, BLOCK_STALACTITE, BLOCK_STORM_SLATE,
    BLOCK_SURGE_CONDUIT, BLOCK_TALL_GRASS, BLOCK_TIMBER_LOG, BLOCK_TROPICAL_TURF,
    BLOCK_VOID_AETHER_CRYSTAL, BLOCK_VOLCANIC_BASALT, BLOCK_WATER, BLOCK_WATER_FLOW_BASE,
    BLOCK_WILDFLOWER_AETHER, BLOCK_WILDFLOWER_LAVENDER, CHUNK_SIZE_X, CHUNK_SIZE_Y, CHUNK_SIZE_Z,
};
use content_loader::{BiomeClimate, BiomeDefPack};

#[inline]
fn hash_2d(seed: u64, ix: i32, iz: i32) -> f32 {
    let mut h = seed
        ^ (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn hash_3d(seed: u64, ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = seed
        ^ (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as i64 as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    ((h >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Horizontal region size for floating Aether-Drift Isles.
pub const SKY_ISLE_REGION_SIZE: i32 = 192;
/// Horizontal region size for Massive Ancient Titan Trees.
pub const ANCIENT_TREE_REGION_SIZE: i32 = 160;
/// Horizontal region size for surreal ocean, sea, and lake Marine Landmarks.
pub const MARINE_LANDMARK_REGION_SIZE: i32 = 224;

/// Archetype of a surreal marine landmark emerging from oceans, seas, or mineral lakes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarineLandmarkKind {
    PrismCoralAtoll,
    GlacialSeaArch,
    BasaltSeaStack,
    SunkenTidalRing,
    BrineSaltSpire,
    DrownedArcologySpan,
}

/// Lightweight LOD summary of a surreal marine landmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarineLandmarkLodSummary {
    pub kind: MarineLandmarkKind,
    pub cx: i32,
    pub cz: i32,
    pub sea_y: i32,
    pub floor_y: i32,
    pub radius: f32,
    pub height: i32,
    pub angle: f32,
    pub tilt: f32,
}

#[derive(Debug, Clone, Copy)]
struct MarineLandmarkSpec {
    kind: MarineLandmarkKind,
    cx: i32,
    cz: i32,
    sea_y: i32,
    floor_y: i32,
    radius: f32,
    height: i32,
    angle: f32,
    tilt: f32,
    min_x: i32,
    max_x: i32,
    min_z: i32,
    max_z: i32,
}

/// Lightweight tree placement on a floating Aether-Drift Isle for Horizon LOD meshing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkyIsleTreeLod {
    /// Tree trunk world X coordinate.
    pub wx: i32,
    /// Tree trunk world Z coordinate.
    pub wz: i32,
    /// Trunk height in blocks.
    pub trunk_h: i32,
    /// Canopy leaf block ID.
    pub leaf_block: u16,
}

/// Lightweight Sky-Spring waterfall summary for Horizon LOD meshing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkyIsleWaterfallLod {
    /// Spring pool center world X.
    pub pool_cx: i32,
    /// Spring pool center world Z.
    pub pool_cz: i32,
    /// Spring pool water surface Y.
    pub pool_y: i32,
    /// Falling waterfall curtain world X.
    pub fall_x: i32,
    /// Falling waterfall curtain world Z.
    pub fall_z: i32,
    /// Grounded plunge pool water surface Y.
    pub plunge_y: i32,
}

/// Lightweight summary of a floating Aether-Drift Isle for Horizon LOD meshing.
#[derive(Debug, Clone, PartialEq)]
pub struct SkyIsleLodSummary {
    /// Center world X coordinate.
    pub cx: i32,
    /// Center world Z coordinate.
    pub cz: i32,
    /// Nominal deck elevation of the island top surface.
    pub top_y: i32,
    /// Lowest rock keel elevation beneath the island center.
    pub bottom_y: i32,
    /// Keel depth below `top_y` at island center.
    pub bottom_depth: i32,
    /// Horizontal X radius in blocks.
    pub rx: f32,
    /// Horizontal Z radius in blocks.
    pub rz: f32,
    /// Deterministic radial lobe phase 1.
    pub p1: f32,
    /// Deterministic radial lobe phase 2.
    pub p2: f32,
    /// Deterministic radial lobe phase 3.
    pub p3: f32,
    /// Top turf voxel ID.
    pub turf_block: u16,
    /// Whether the island carries an exposed underside crystal spire.
    pub has_crystal_tip: bool,
    /// Exact tree placements seated on the island deck.
    pub trees: Vec<SkyIsleTreeLod>,
    /// Optional Sky-Spring waterfall cascading off the perimeter.
    pub waterfall: Option<SkyIsleWaterfallLod>,
    /// Interior glass dome height for submerged solarpunk biosphere domes (`0` for aerial Sky Isles).
    pub dome_height: i32,
}

impl SkyIsleLodSummary {
    /// Evaluates the exact `(bottom_y, top_y, r_norm)` column bounds of this Sky Isle at
    /// world column `(wx, wz)`, returning `None` outside the lobed perimeter (`r_norm > 1.0`).
    #[inline]
    pub fn sample_column(&self, world_seed: u64, wx: i32, wz: i32) -> Option<(i32, i32, f32)> {
        let dx = (wx - self.cx) as f32 / self.rx;
        let dz = (wz - self.cz) as f32 / self.rz;
        let theta = dz.atan2(dx);
        let r_mod = 1.0
            + 0.16 * (2.0 * theta + self.p1).sin()
            + 0.11 * (3.0 * theta + self.p2).cos()
            + 0.08 * (5.0 * theta + self.p3).sin();
        let r_norm = (dx * dx + dz * dz).sqrt() / r_mod.max(0.62);
        if r_norm > 1.0 {
            return None;
        }
        let mound = ((1.0 - r_norm * r_norm).max(0.0).sqrt() * 2.6).round() as i32;
        let top_y = self.top_y + mound;
        let keel_t = (1.0 - r_norm * r_norm).max(0.0).powf(0.88);
        let crag = (hash_2d(world_seed ^ 0x5151_C4A6, wx, wz) * 3.2 - 1.2).round() as i32;
        let raw_depth = ((self.bottom_depth as f32) * keel_t).round() as i32 + crag;
        let depth = raw_depth.max(if r_norm < 0.85 { 3 } else { 2 });
        let bottom_y = (self.top_y - depth).max(8);
        Some((bottom_y, top_y, r_norm))
    }
}

/// Lightweight summary of a Massive Ancient Titan Tree for Horizon LOD meshing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AncientTreeLodSummary {
    /// Center world X coordinate.
    pub cx: i32,
    /// Center world Z coordinate.
    pub cz: i32,
    /// Ground elevation at the trunk center.
    pub base_y: i32,
    /// Crown apex elevation.
    pub top_y: i32,
    /// Trunk base radius in blocks.
    pub trunk_r: f32,
    /// Outer canopy reach radius in blocks.
    pub crown_r: f32,
    /// Trunk wood block ID.
    pub trunk_block: u16,
    /// Canopy leaf block ID.
    pub leaf_block: u16,
}

#[derive(Debug, Clone)]
struct SkyIsleTree {
    wx: i32,
    wz: i32,
    trunk_h: i32,
    leaf_block: u16,
}

#[derive(Debug, Clone, Copy)]
struct SkyWaterfallSpec {
    pool_cx: i32,
    pool_cz: i32,
    pool_y: i32,
    fall_x: i32,
    fall_z: i32,
    plunge_y: i32,
}

#[derive(Debug, Clone)]
struct SkyIsleSpec {
    cx: i32,
    cz: i32,
    top_y: i32,
    bottom_depth: i32,
    rx: f32,
    rz: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    turf_block: u16,
    has_crystal_tip: bool,
    trees: Vec<SkyIsleTree>,
    waterfall: Option<SkyWaterfallSpec>,
    dome_h: i32,
    min_x: i32,
    max_x: i32,
    min_z: i32,
    max_z: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AncientTreeKind {
    ElderRedwood,
    WorldTree,
    LuminaAncient,
}

#[derive(Debug, Clone, Copy)]
struct LimbSpec {
    start_y: i32,
    end_x: i32,
    end_y: i32,
    end_z: i32,
    mid_x: i32,
    mid_y: i32,
    mid_z: i32,
    lobe_r: i32,
}

#[derive(Debug, Clone)]
struct AncientTreeSpec {
    kind: AncientTreeKind,
    cx: i32,
    cz: i32,
    base_y: i32,
    height: i32,
    trunk_r: f32,
    trunk_block: u16,
    leaf_block: u16,
    root_angles: Vec<f32>,
    limbs: Vec<LimbSpec>,
    min_x: i32,
    max_x: i32,
    min_z: i32,
    max_z: i32,
}

/// Horizontal region size for surreal surface landmarks.
pub const SURREAL_SURFACE_REGION_SIZE: i32 = 160;

/// Silhouette category used to render distant surreal surface landmarks cleanly in Horizon LODs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurrealSurfaceLodKind {
    Arch,
    RibbonArch,
    Spiral,
    CanopyBridge,
    Terrace,
    OrganForest,
    CrystalSanctum,
    AncientRing,
    PrecursorCity,
    PrecursorTower,
    PrecursorViaduct,
    PrecursorRelay,
}

/// Lightweight summary of a surreal surface landmark for Horizon LOD meshing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurrealSurfaceLodSummary {
    /// Center world X coordinate.
    pub cx: i32,
    /// Center world Z coordinate.
    pub cz: i32,
    /// Nominal ground elevation.
    pub base_y: i32,
    /// Highest crest elevation.
    pub top_y: i32,
    /// Half-span along the landmark's primary axis in blocks.
    pub half_span: f32,
    /// Orientation angle in radians.
    pub angle: f32,
    /// Number of tiers/columns for stepped landmarks.
    pub tiers: u8,
    /// Dominant structural block ID.
    pub primary_block: u16,
    /// Luminous or contrasting accent block ID.
    pub accent_block: u16,
    /// Landmark silhouette geometry kind.
    pub kind: SurrealSurfaceLodKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurrealSurfaceKind {
    AeolianWindArch,
    TravertineTerrace,
    BasaltOrganForest,
    FulguriteRibbonArch,
    PetrifiedSpiral,
    CanopyBridge,
    CrystalResonanceSanctum,
    AncientAetherRing,
    PrecursorCityRuins,
    PrecursorArcologyTower,
    PrecursorTransitViaduct,
    PrecursorRelayArray,
}

#[derive(Debug, Clone)]
struct SurrealSurfaceSpec {
    kind: SurrealSurfaceKind,
    cx: i32,
    cz: i32,
    base_y: i32,
    span: i32,
    arch_h: i32,
    angle: f32,
    tiers: usize,
    use_redwood: bool,
    min_x: i32,
    max_x: i32,
    min_z: i32,
    max_z: i32,
}

thread_local! {
    static SKY_ISLE_CACHE: RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), Arc<Vec<SkyIsleSpec>>>,
    > = RefCell::new(crate::BoundedRegionCache::new(64));
    static ANCIENT_TREE_CACHE: RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), Arc<Vec<AncientTreeSpec>>>,
    > = RefCell::new(crate::BoundedRegionCache::new(64));
    static SURREAL_SURFACE_CACHE: RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), Arc<Vec<SurrealSurfaceSpec>>>,
    > = RefCell::new(crate::BoundedRegionCache::new(64));
    static MARINE_LANDMARK_CACHE: RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), Arc<Vec<MarineLandmarkSpec>>>,
    > = RefCell::new(crate::BoundedRegionCache::new(192));
}

#[inline]
fn set_if_in_chunk(chunk: &mut VoxelChunk, wx: i32, wy: i32, wz: i32, bid: u16, only_air: bool) {
    if wy < 1 || wy >= (CHUNK_SIZE_Y as i32) - 1 {
        return;
    }
    let lx = wx - chunk.cx * (CHUNK_SIZE_X as i32);
    let lz = wz - chunk.cz * (CHUNK_SIZE_Z as i32);
    if !(0..(CHUNK_SIZE_X as i32)).contains(&lx) || !(0..(CHUNK_SIZE_Z as i32)).contains(&lz) {
        return;
    }
    let ulx = lx as usize;
    let uly = wy as usize;
    let ulz = lz as usize;
    if !only_air || chunk.get(ulx, uly, ulz) == BLOCK_AIR {
        chunk.set(ulx, uly, ulz, bid);
    }
}

#[inline]
fn get_if_in_chunk(chunk: &VoxelChunk, wx: i32, wy: i32, wz: i32) -> Option<u16> {
    if wy < 0 || wy >= CHUNK_SIZE_Y as i32 {
        return None;
    }
    let lx = wx - chunk.cx * (CHUNK_SIZE_X as i32);
    let lz = wz - chunk.cz * (CHUNK_SIZE_Z as i32);
    if !(0..(CHUNK_SIZE_X as i32)).contains(&lx) || !(0..(CHUNK_SIZE_Z as i32)).contains(&lz) {
        return None;
    }
    Some(chunk.get(lx as usize, wy as usize, lz as usize))
}

#[inline]
fn sky_isle_shape_r_norm(isle: &SkyIsleSpec, wx: i32, wz: i32) -> f32 {
    let dx = (wx - isle.cx) as f32 / isle.rx;
    let dz = (wz - isle.cz) as f32 / isle.rz;
    let theta = dz.atan2(dx);
    let r_mod = 1.0
        + 0.16 * (2.0 * theta + isle.p1).sin()
        + 0.11 * (3.0 * theta + isle.p2).cos()
        + 0.08 * (5.0 * theta + isle.p3).sin();
    (dx * dx + dz * dz).sqrt() / r_mod.max(0.62)
}

#[inline]
fn sky_isle_column_bounds(
    world_seed: u64,
    isle: &SkyIsleSpec,
    wx: i32,
    wz: i32,
) -> Option<(i32, i32, f32)> {
    let r_norm = sky_isle_shape_r_norm(isle, wx, wz);
    if r_norm > 1.0 {
        return None;
    }
    let mound = ((1.0 - r_norm * r_norm).max(0.0).sqrt() * 2.6).round() as i32;
    let top_y = isle.top_y + mound;
    let keel_t = (1.0 - r_norm * r_norm).max(0.0).powf(0.88);
    let crag = (hash_2d(world_seed ^ 0x5151_C4A6, wx, wz) * 3.2 - 1.2).round() as i32;
    let raw_depth = ((isle.bottom_depth as f32) * keel_t).round() as i32 + crag;
    let depth = raw_depth.max(if r_norm < 0.85 { 3 } else { 2 });
    let bottom_y = (isle.top_y - depth).max(8);
    Some((bottom_y, top_y, r_norm))
}

#[inline]
fn sky_isle_is_dome_interior(
    world_seed: u64,
    isle: &SkyIsleSpec,
    wx: i32,
    wy: i32,
    wz: i32,
) -> bool {
    if isle.dome_h <= 0 {
        return false;
    }
    let Some((_, col_top_y, r_norm)) = sky_isle_column_bounds(world_seed, isle, wx, wz) else {
        return false;
    };
    if r_norm > 0.96 || wy <= col_top_y {
        return false;
    }
    let dy = (wy - isle.top_y) as f32 / (isle.dome_h as f32);
    (r_norm * r_norm + dy * dy).sqrt() < 0.96
}

#[inline]
fn sky_isle_dome_ceiling_at(
    isle_cx: i32,
    isle_cz: i32,
    rx: f32,
    rz: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    top_y: i32,
    dome_h: i32,
    wx: i32,
    wz: i32,
) -> i32 {
    let dx = (wx - isle_cx) as f32 / rx;
    let dz = (wz - isle_cz) as f32 / rz;
    let theta = dz.atan2(dx);
    let r_mod = 1.0
        + 0.16 * (2.0 * theta + p1).sin()
        + 0.11 * (3.0 * theta + p2).cos()
        + 0.08 * (5.0 * theta + p3).sin();
    let r_norm = (dx * dx + dz * dz).sqrt() / r_mod.max(0.62);
    let rem = (0.96 * 0.96 - r_norm * r_norm).max(0.0).sqrt();
    top_y + (rem * dome_h as f32).floor() as i32
}

fn generate_region_sky_isles(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<SkyIsleSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let ceiling = clamp_world_ceiling(world_ceiling);
    let sea_level = sea_level_for_ceiling(ceiling);
    let small_world = ceiling <= 600;
    let tall_world = ceiling > 2_500;
    let max_top_y = (ceiling as i32 - 30).min((CHUNK_SIZE_Y as i32) - 42);
    if max_top_y <= sea_level + 34 {
        return Vec::new();
    }

    let reg_x0 = rx * SKY_ISLE_REGION_SIZE;
    let reg_z0 = rz * SKY_ISLE_REGION_SIZE;

    let cx = reg_x0 + 36 + (hash_3d(world_seed ^ 0x5C11_51E1, rx, 2, rz) * 120.0).round() as i32;
    let cz = reg_z0 + 36 + (hash_3d(world_seed ^ 0x5C11_51E2, rx, 3, rz) * 120.0).round() as i32;
    if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 72 * 72 {
        return Vec::new();
    }
    if volcanic_region_hazard(world_seed, cx, cz) >= 0.72 {
        return Vec::new();
    }

    let biome = sample_biome_at(world_seed, cx, cz, crate::biomes::builtin_biomes());
    let bid = biome.id.as_str();
    let is_sky_archipelago = matches!(
        bid,
        "aetherwork:sky_drift_highlands" | "aetherwork:aether_mist_archipelago"
    );
    let is_sky_affinity = is_sky_archipelago
        || matches!(
            bid,
            "aetherwork:aurora_snowfields"
                | "aetherwork:aether_blossom_meadow"
                | "aetherwork:jade_waterfall_terraces"
                | "aetherwork:crystalline_snow_plains"
        );
    let is_frost_sky = matches!(
        bid,
        "aetherwork:aurora_snowfields" | "aetherwork:crystalline_snow_plains"
    );
    let is_mist_arch = bid == "aetherwork:aether_mist_archipelago";
    let is_waterfall_sky = matches!(
        bid,
        "aetherwork:sky_drift_highlands" | "aetherwork:jade_waterfall_terraces"
    );

    let roll = hash_3d(world_seed ^ 0x5C11_51E0, rx, 1, rz);
    if roll >= if is_sky_affinity { 0.94 } else { 0.68 } {
        return Vec::new();
    }

    let surf = sample_raw_continental_height_with_ceiling(world_seed, ceiling, cx, cz);
    let (alt_lo, alt_hi) = if is_mist_arch {
        (20, if small_world { 40 } else { 58 })
    } else if small_world {
        (30, 56)
    } else if tall_world {
        (60, 240)
    } else {
        (44, 112)
    };
    let alt_t = hash_3d(world_seed ^ 0x5C11_51E3, rx, 4, rz);
    let desired_top = surf + alt_lo + ((alt_hi - alt_lo) as f32 * alt_t).round() as i32;
    let top_y = desired_top.min(max_top_y);
    if top_y < surf + if is_mist_arch { 18 } else { 24 } {
        return Vec::new();
    }

    let build_isle = |salt: u64,
                      icx: i32,
                      icz: i32,
                      raw_itop: i32,
                      irx: f32,
                      irz: f32,
                      depth: i32,
                      is_primary: bool|
     -> SkyIsleSpec {
        let local_ocean_surf =
            sample_raw_continental_height_with_ceiling(world_seed, ceiling, icx, icz);
        let mut itop = raw_itop;
        let mut dome_h = 0i32;
        if itop < sea_level + 8 {
            let candidate_dome_h = ((irx.max(irz) * 0.82).round() as i32).clamp(10, 18);
            if local_ocean_surf < sea_level - 22
                && sea_level - 4 - candidate_dome_h >= local_ocean_surf + depth + 6
            {
                itop = itop
                    .min(sea_level - 4 - candidate_dome_h)
                    .max(local_ocean_surf + depth + 6);
                dome_h = candidate_dome_h;
            } else {
                itop = itop.max(sea_level + 20).min(max_top_y);
                dome_h = 0;
            }
        }
        let turf_roll = hash_2d(world_seed ^ salt ^ 0x701F, icx, icz);
        let turf_block = if is_frost_sky {
            if turf_roll < 0.55 {
                BLOCK_PERMAFROST_TURF
            } else {
                BLOCK_SNOW_DRIFT
            }
        } else if is_sky_archipelago {
            if turf_roll < 0.65 {
                BLOCK_LAVENDER_TURF
            } else {
                BLOCK_MEADOW_TURF
            }
        } else if turf_roll < 0.42 {
            BLOCK_MEADOW_TURF
        } else if turf_roll < 0.74 {
            BLOCK_LAVENDER_TURF
        } else {
            BLOCK_TROPICAL_TURF
        };
        let leaf_block = if is_frost_sky {
            BLOCK_PINE_LEAVES
        } else if is_sky_archipelago || turf_block == BLOCK_LAVENDER_TURF {
            BLOCK_CHERRY_LEAVES
        } else if turf_roll > 0.88 {
            BLOCK_MAPLE_LEAVES
        } else {
            BLOCK_LEAF_FOLIAGE
        };

        let p1 = hash_2d(world_seed ^ salt ^ 11, icx, icz) * std::f32::consts::TAU;
        let p2 = hash_2d(world_seed ^ salt ^ 12, icx, icz) * std::f32::consts::TAU;
        let p3 = hash_2d(world_seed ^ salt ^ 13, icx, icz) * std::f32::consts::TAU;

        let waterfall = if dome_h == 0 && is_primary && irx >= 13.0 {
            let wf_roll = hash_2d(world_seed ^ salt ^ 21, icx, icz);
            if wf_roll < if is_waterfall_sky { 0.72 } else { 0.45 } {
                let fall_ang = hash_2d(world_seed ^ salt ^ 22, icx, icz) * std::f32::consts::TAU;
                let pool_cx = icx + (fall_ang.cos() * (irx * 0.42)).round() as i32;
                let pool_cz = icz + (fall_ang.sin() * (irz * 0.42)).round() as i32;
                // Anchor the plunge column right at the perimeter rim under the spring pool edge.
                let fall_x = pool_cx + (fall_ang.cos() * 3.0).round() as i32;
                let fall_z = pool_cz + (fall_ang.sin() * 3.0).round() as i32;
                let local_surf = crate::world::sample_surface_column_with_biomes_and_ceiling(
                    world_seed,
                    ceiling,
                    fall_x,
                    fall_z,
                    crate::biomes::builtin_biomes(),
                )
                .0;
                if (fall_x as i64) * (fall_x as i64) + (fall_z as i64) * (fall_z as i64)
                    >= 116 * 116
                    && local_surf >= sea_level + 2
                    && itop - local_surf >= 18
                    && itop - local_surf <= 96
                    && volcanic_region_hazard(world_seed, fall_x, fall_z) < 0.65
                {
                    Some(SkyWaterfallSpec {
                        pool_cx,
                        pool_cz,
                        pool_y: itop + 1,
                        fall_x,
                        fall_z,
                        plunge_y: local_surf,
                    })
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let tree_count = if is_primary {
            2 + (hash_2d(world_seed ^ salt ^ 31, icx, icz) * 2.99) as usize
        } else {
            usize::from(irx >= 7.0)
        };
        let mut trees = Vec::with_capacity(tree_count);
        for ti in 0..tree_count {
            let ang = (ti as f32) * std::f32::consts::TAU / (tree_count.max(1) as f32)
                + hash_2d(world_seed ^ salt ^ (32 + ti as u64), icx, icz) * 0.85;
            let dist = if is_primary {
                0.28 + hash_2d(world_seed ^ salt ^ (40 + ti as u64), icx, icz) * 0.30
            } else {
                0.15
            };
            let twx = icx + (ang.cos() * irx * dist).round() as i32;
            let twz = icz + (ang.sin() * irz * dist).round() as i32;
            if let Some(ref wf) = waterfall {
                if ((twx - wf.pool_cx) as f32).hypot((twz - wf.pool_cz) as f32) < 5.5 {
                    continue;
                }
            }
            let th = if dome_h > 0 {
                let ceil_y = sky_isle_dome_ceiling_at(
                    icx, icz, irx, irz, p1, p2, p3, itop, dome_h, twx, twz,
                );
                let headroom = ceil_y - itop;
                if headroom < 6 {
                    continue;
                }
                (headroom - 4).clamp(3, 5)
            } else {
                4 + (hash_2d(world_seed ^ salt ^ (50 + ti as u64), twx, twz) * 3.0) as i32
            };
            trees.push(SkyIsleTree {
                wx: twx,
                wz: twz,
                trunk_h: th,
                leaf_block,
            });
        }

        let extra_pad = if dome_h > 0 { 8 } else { 5 };
        let reach_x = (irx * 1.42).ceil() as i32 + extra_pad;
        let reach_z = (irz * 1.42).ceil() as i32 + extra_pad;
        let mut min_x = icx - reach_x;
        let mut max_x = icx + reach_x;
        let mut min_z = icz - reach_z;
        let mut max_z = icz + reach_z;
        if let Some(ref wf) = waterfall {
            min_x = min_x.min(wf.fall_x - 6);
            max_x = max_x.max(wf.fall_x + 6);
            min_z = min_z.min(wf.fall_z - 6);
            max_z = max_z.max(wf.fall_z + 6);
        }

        SkyIsleSpec {
            cx: icx,
            cz: icz,
            top_y: itop,
            bottom_depth: depth,
            rx: irx,
            rz: irz,
            p1,
            p2,
            p3,
            turf_block,
            has_crystal_tip: true,
            trees,
            waterfall,
            dome_h,
            min_x,
            max_x,
            min_z,
            max_z,
        }
    };

    let (irx, irz, depth) = if small_world {
        (
            8.5 + hash_3d(world_seed ^ 0x5C11_51E4, rx, 5, rz) * 5.5,
            8.5 + hash_3d(world_seed ^ 0x5C11_51E5, rx, 6, rz) * 5.5,
            8 + (hash_3d(world_seed ^ 0x5C11_51E6, rx, 7, rz) * 6.0).round() as i32,
        )
    } else {
        (
            11.0 + hash_3d(world_seed ^ 0x5C11_51E4, rx, 5, rz) * 10.0,
            11.0 + hash_3d(world_seed ^ 0x5C11_51E5, rx, 6, rz) * 10.0,
            12 + (hash_3d(world_seed ^ 0x5C11_51E6, rx, 7, rz) * 12.0).round() as i32,
        )
    };

    let mut out = Vec::with_capacity(2);
    out.push(build_isle(
        0x5C11_A000,
        cx,
        cz,
        top_y,
        irx,
        irz,
        depth,
        true,
    ));

    // Optional companion satellite shards forming an Aether-Drift Archipelago.
    let sat_roll = hash_3d(world_seed ^ 0x5C11_5A70, rx, 8, rz);
    if sat_roll < if is_sky_affinity { 0.82 } else { 0.42 } {
        let sat_ang = hash_3d(world_seed ^ 0x5C11_5A71, rx, 9, rz) * std::f32::consts::TAU;
        let sat_dist = 18.0 + hash_3d(world_seed ^ 0x5C11_5A72, rx, 10, rz) * 16.0;
        let scx = cx + (sat_ang.cos() * sat_dist).round() as i32;
        let scz = cz + (sat_ang.sin() * sat_dist).round() as i32;
        let sat_dy = -12 + (hash_3d(world_seed ^ 0x5C11_5A73, rx, 11, rz) * 24.0).round() as i32;
        let sat_surf = sample_raw_continental_height_with_ceiling(world_seed, ceiling, scx, scz);
        let sat_rx = 5.5 + hash_3d(world_seed ^ 0x5C11_5A74, rx, 12, rz) * 5.0;
        let sat_rz = 5.5 + hash_3d(world_seed ^ 0x5C11_5A75, rx, 13, rz) * 5.0;
        let sat_depth = (depth * 2 / 3).max(6);
        let sat_top = (top_y + sat_dy)
            .max(sat_surf + sat_depth + 4)
            .min(max_top_y);
        if (scx as i64) * (scx as i64) + (scz as i64) * (scz as i64) >= 72 * 72
            && sat_top >= sat_surf + sat_depth + 4
        {
            out.push(build_isle(
                0x5C11_B000,
                scx,
                scz,
                sat_top,
                sat_rx,
                sat_rz,
                sat_depth,
                false,
            ));
        }
        if is_sky_archipelago && hash_3d(world_seed ^ 0x5C11_5A80, rx, 14, rz) < 0.52 {
            let sat2_ang = sat_ang + 2.2;
            let sat2_dist = 16.0 + hash_3d(world_seed ^ 0x5C11_5A81, rx, 15, rz) * 14.0;
            let s2cx = cx + (sat2_ang.cos() * sat2_dist).round() as i32;
            let s2cz = cz + (sat2_ang.sin() * sat2_dist).round() as i32;
            let s2_dy = -10 + (hash_3d(world_seed ^ 0x5C11_5A82, rx, 16, rz) * 22.0).round() as i32;
            let s2_surf =
                sample_raw_continental_height_with_ceiling(world_seed, ceiling, s2cx, s2cz);
            let s2_rx = 4.5 + hash_3d(world_seed ^ 0x5C11_5A83, rx, 17, rz) * 3.0;
            let s2_rz = 4.5 + hash_3d(world_seed ^ 0x5C11_5A84, rx, 18, rz) * 3.0;
            let s2_depth = (depth / 2).max(5);
            let s2_top = (top_y + s2_dy).max(s2_surf + s2_depth + 4).min(max_top_y);
            if (s2cx as i64) * (s2cx as i64) + (s2cz as i64) * (s2cz as i64) >= 72 * 72
                && s2_top >= s2_surf + s2_depth + 4
            {
                out.push(build_isle(
                    0x5C11_C000,
                    s2cx,
                    s2cz,
                    s2_top,
                    s2_rx,
                    s2_rz,
                    s2_depth,
                    false,
                ));
            }
        }
    }

    out
}

fn get_cached_region_sky_isles(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Arc<Vec<SkyIsleSpec>> {
    let key = (world_seed, world_ceiling, rx, rz);
    SKY_ISLE_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = Arc::new(generate_region_sky_isles(world_seed, world_ceiling, rx, rz));
        cell.borrow_mut().insert(key, Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_sky_isles(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> Vec<SkyIsleSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let rx0 = base_wx.div_euclid(SKY_ISLE_REGION_SIZE);
    let rz0 = base_wz.div_euclid(SKY_ISLE_REGION_SIZE);

    let mut out = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_sky_isles(world_seed, world_ceiling, rx, rz);
            for isle in list.iter() {
                if isle.max_x >= base_wx
                    && isle.min_x <= max_wx
                    && isle.max_z >= base_wz
                    && isle.min_z <= max_wz
                {
                    out.push(isle.clone());
                }
            }
        }
    }
    out
}

/// Returns lightweight LOD summaries of all floating Aether-Drift Isles overlapping `[min_wx..=max_wx, min_wz..=max_wz]`.
pub fn collect_sky_isles_for_bounds(
    world_seed: u64,
    world_ceiling: u32,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
) -> Vec<SkyIsleLodSummary> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let rx0 = min_wx.div_euclid(SKY_ISLE_REGION_SIZE) - 1;
    let rx1 = max_wx.div_euclid(SKY_ISLE_REGION_SIZE) + 1;
    let rz0 = min_wz.div_euclid(SKY_ISLE_REGION_SIZE) - 1;
    let rz1 = max_wz.div_euclid(SKY_ISLE_REGION_SIZE) + 1;
    let mut out = Vec::new();
    for rz in rz0..=rz1 {
        for rx in rx0..=rx1 {
            let list = get_cached_region_sky_isles(world_seed, world_ceiling, rx, rz);
            for isle in list.iter() {
                if isle.max_x >= min_wx
                    && isle.min_x <= max_wx
                    && isle.max_z >= min_wz
                    && isle.min_z <= max_wz
                {
                    out.push(SkyIsleLodSummary {
                        cx: isle.cx,
                        cz: isle.cz,
                        top_y: isle.top_y,
                        bottom_y: (isle.top_y - isle.bottom_depth).max(8),
                        bottom_depth: isle.bottom_depth,
                        rx: isle.rx,
                        rz: isle.rz,
                        p1: isle.p1,
                        p2: isle.p2,
                        p3: isle.p3,
                        turf_block: isle.turf_block,
                        has_crystal_tip: isle.has_crystal_tip,
                        trees: isle
                            .trees
                            .iter()
                            .map(|t| SkyIsleTreeLod {
                                wx: t.wx,
                                wz: t.wz,
                                trunk_h: t.trunk_h,
                                leaf_block: t.leaf_block,
                            })
                            .collect(),
                        waterfall: isle.waterfall.map(|wf| SkyIsleWaterfallLod {
                            pool_cx: wf.pool_cx,
                            pool_cz: wf.pool_cz,
                            pool_y: wf.pool_y,
                            fall_x: wf.fall_x,
                            fall_z: wf.fall_z,
                            plunge_y: wf.plunge_y,
                        }),
                        dome_height: isle.dome_h,
                    });
                }
            }
        }
    }
    out
}

fn generate_region_ancient_trees(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
    biomes: &[BiomeDefPack],
) -> Vec<AncientTreeSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let ceiling = clamp_world_ceiling(world_ceiling);
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let treeline_alt = ((max_y - sea_level).max(1) as f32 * 0.32).clamp(100.0, 750.0) as i32;
    let small_world = ceiling <= 600;

    let reg_x0 = rx * ANCIENT_TREE_REGION_SIZE;
    let reg_z0 = rz * ANCIENT_TREE_REGION_SIZE;
    let cx = reg_x0 + 24 + (hash_3d(world_seed ^ 0xA4C1_0001, rx, 1, rz) * 112.0).round() as i32;
    let cz = reg_z0 + 24 + (hash_3d(world_seed ^ 0xA4C1_0002, rx, 2, rz) * 112.0).round() as i32;
    if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 64 * 64 {
        return Vec::new();
    }
    if volcanic_region_hazard(world_seed, cx, cz) >= 0.72 {
        return Vec::new();
    }

    let biome = sample_biome_at(world_seed, cx, cz, biomes);
    let is_ultra_prime = biome.id.contains("eldertree")
        || biome.id.contains("redwood")
        || biome.id.contains("lumina")
        || biome.id.contains("banyan");
    let is_prime_biome = is_ultra_prime
        || biome.id.contains("mystic")
        || biome.id.contains("cherry")
        || biome.id.contains("fern")
        || biome.id.contains("bamboo")
        || biome.id.contains("beech")
        || biome.id.contains("birch")
        || biome.id.contains("liana")
        || biome.id.contains("jade_rainforest")
        || biome.id.contains("jade_waterfall")
        || biome.id.contains("amber_resin")
        || biome.id.contains("aether_blossom")
        || biome.id.contains("sky_drift")
        || biome.id.contains("fungal_mycelium")
        || biome.id.contains("orchid_cloud");
    let is_lush_other = matches!(
        biome.climate,
        BiomeClimate::Temperate | BiomeClimate::Tropical
    ) && biome.surface_block_id != BLOCK_STORM_SLATE;
    if !is_prime_biome && !is_lush_other {
        return Vec::new();
    }
    let prob = if is_ultra_prime {
        0.88
    } else if is_prime_biome {
        0.75
    } else {
        0.22
    };
    let roll = hash_3d(world_seed ^ 0xA4C1_0003, rx, 3, rz);
    if roll >= prob {
        return Vec::new();
    }

    let base_y = crate::world::sample_surface_column_with_biomes_and_ceiling(
        world_seed, ceiling, cx, cz, biomes,
    )
    .0;
    if base_y < sea_level + 3
        || base_y > sea_level + treeline_alt
        || base_y >= (CHUNK_SIZE_Y as i32) - 80
    {
        return Vec::new();
    }
    let h_l = crate::world::sample_surface_column_with_biomes_and_ceiling(
        world_seed,
        ceiling,
        cx - 4,
        cz,
        biomes,
    )
    .0;
    let h_r = crate::world::sample_surface_column_with_biomes_and_ceiling(
        world_seed,
        ceiling,
        cx + 4,
        cz,
        biomes,
    )
    .0;
    let h_d = crate::world::sample_surface_column_with_biomes_and_ceiling(
        world_seed,
        ceiling,
        cx,
        cz - 4,
        biomes,
    )
    .0;
    let h_u = crate::world::sample_surface_column_with_biomes_and_ceiling(
        world_seed,
        ceiling,
        cx,
        cz + 4,
        biomes,
    )
    .0;
    if (base_y - h_l)
        .abs()
        .max((base_y - h_r).abs())
        .max((base_y - h_d).abs())
        .max((base_y - h_u).abs())
        > 5
    {
        return Vec::new();
    }

    let kind_roll = hash_3d(world_seed ^ 0xA4C1_0004, rx, 4, rz);
    let kind = if biome.id.contains("redwood") {
        AncientTreeKind::ElderRedwood
    } else if biome.id.contains("lumina")
        || biome.id.contains("fungal_mycelium")
        || biome.id.contains("mystic")
    {
        AncientTreeKind::LuminaAncient
    } else if biome.id.contains("cherry")
        || biome.id.contains("aether_blossom")
        || biome.id.contains("sky_drift")
    {
        AncientTreeKind::WorldTree
    } else if kind_roll < 0.38 {
        AncientTreeKind::ElderRedwood
    } else if kind_roll < 0.76 {
        AncientTreeKind::WorldTree
    } else {
        AncientTreeKind::LuminaAncient
    };

    let (height, trunk_r, trunk_block, leaf_block, limb_count): (i32, f32, u16, u16, usize) =
        match kind {
            AncientTreeKind::ElderRedwood => (
                if small_world {
                    24 + (hash_3d(world_seed ^ 0xA4C1_0005, rx, 5, rz) * 12.0).round() as i32
                } else {
                    36 + (hash_3d(world_seed ^ 0xA4C1_0005, rx, 5, rz) * 28.0).round() as i32
                },
                2.8 + hash_3d(world_seed ^ 0xA4C1_0006, rx, 6, rz) * 1.4,
                BLOCK_REDWOOD_LOG,
                BLOCK_PINE_LEAVES,
                7 + (hash_3d(world_seed ^ 0xA4C1_0007, rx, 7, rz) * 3.0).round() as usize,
            ),
            AncientTreeKind::WorldTree => {
                let lb = if biome.id.contains("cherry")
                    || biome.id.contains("aether_blossom")
                    || biome.id.contains("sky_drift")
                {
                    BLOCK_CHERRY_LEAVES
                } else if biome.id.contains("maple") || biome.id.contains("beech") {
                    BLOCK_MAPLE_LEAVES
                } else {
                    BLOCK_LEAF_FOLIAGE
                };
                (
                    if small_world {
                        20 + (hash_3d(world_seed ^ 0xA4C1_0005, rx, 5, rz) * 10.0).round() as i32
                    } else {
                        26 + (hash_3d(world_seed ^ 0xA4C1_0005, rx, 5, rz) * 20.0).round() as i32
                    },
                    2.5 + hash_3d(world_seed ^ 0xA4C1_0006, rx, 6, rz) * 1.3,
                    BLOCK_TIMBER_LOG,
                    lb,
                    5 + (hash_3d(world_seed ^ 0xA4C1_0007, rx, 7, rz) * 2.0).round() as usize,
                )
            }
            AncientTreeKind::LuminaAncient => (
                if small_world {
                    20 + (hash_3d(world_seed ^ 0xA4C1_0005, rx, 5, rz) * 10.0).round() as i32
                } else {
                    28 + (hash_3d(world_seed ^ 0xA4C1_0005, rx, 5, rz) * 18.0).round() as i32
                },
                2.4 + hash_3d(world_seed ^ 0xA4C1_0006, rx, 6, rz) * 1.2,
                BLOCK_TIMBER_LOG,
                BLOCK_LEAF_FOLIAGE,
                6 + (hash_3d(world_seed ^ 0xA4C1_0007, rx, 7, rz) * 2.0).round() as usize,
            ),
        };

    let root_count = 4 + (hash_3d(world_seed ^ 0xA4C1_0008, rx, 8, rz) * 2.99) as usize;
    let mut root_angles = Vec::with_capacity(root_count);
    for ri in 0..root_count {
        let ang = (ri as f32) * std::f32::consts::TAU / (root_count as f32)
            + hash_3d(world_seed ^ 0xA4C1_0010, rx, ri as i32, rz) * 0.45;
        root_angles.push(ang);
    }

    let mut limbs = Vec::with_capacity(limb_count);
    let mut min_x = cx - (trunk_r.ceil() as i32) - 8;
    let mut max_x = cx + (trunk_r.ceil() as i32) + 8;
    let mut min_z = cz - (trunk_r.ceil() as i32) - 8;
    let mut max_z = cz + (trunk_r.ceil() as i32) + 8;

    for li in 0..limb_count {
        let frac = (li as f32) / (limb_count.max(1) as f32);
        let ang =
            (li as f32) * 2.399_963 + hash_3d(world_seed ^ 0xA4C1_0020, rx, li as i32, rz) * 0.45;
        let (start_y, reach, rise, lobe_r) = match kind {
            AncientTreeKind::ElderRedwood => (
                base_y + (height as f32 * (0.44 + frac * 0.46)).round() as i32,
                (6.0 + (1.0 - frac * 0.35) * 6.0).round() as i32,
                1 + (hash_3d(world_seed ^ 0xA4C1_0021, rx, li as i32, rz) * 3.0).round() as i32,
                3,
            ),
            AncientTreeKind::WorldTree => (
                base_y + (height as f32 * (0.58 + frac * 0.28)).round() as i32,
                (8.0 + hash_3d(world_seed ^ 0xA4C1_0021, rx, li as i32, rz) * 6.0).round() as i32,
                4 + (hash_3d(world_seed ^ 0xA4C1_0022, rx, li as i32, rz) * 4.0).round() as i32,
                3,
            ),
            AncientTreeKind::LuminaAncient => (
                base_y + (height as f32 * (0.50 + frac * 0.34)).round() as i32,
                (7.0 + hash_3d(world_seed ^ 0xA4C1_0021, rx, li as i32, rz) * 5.0).round() as i32,
                3 + (hash_3d(world_seed ^ 0xA4C1_0022, rx, li as i32, rz) * 4.0).round() as i32,
                3,
            ),
        };
        let end_x = cx + (ang.cos() * reach as f32).round() as i32;
        let end_z = cz + (ang.sin() * reach as f32).round() as i32;
        let end_y = start_y + rise;
        let mid_x = (cx + end_x) / 2;
        let mid_z = (cz + end_z) / 2;
        let mid_y = start_y + (rise * 2 / 3).max(1);
        min_x = min_x.min(end_x - lobe_r - 1);
        max_x = max_x.max(end_x + lobe_r + 1);
        min_z = min_z.min(end_z - lobe_r - 1);
        max_z = max_z.max(end_z + lobe_r + 1);
        limbs.push(LimbSpec {
            start_y,
            end_x,
            end_y,
            end_z,
            mid_x,
            mid_y,
            mid_z,
            lobe_r,
        });
    }

    vec![AncientTreeSpec {
        kind,
        cx,
        cz,
        base_y,
        height,
        trunk_r,
        trunk_block,
        leaf_block,
        root_angles,
        limbs,
        min_x,
        max_x,
        min_z,
        max_z,
    }]
}

fn get_cached_region_ancient_trees(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
    biomes: &[BiomeDefPack],
) -> Arc<Vec<AncientTreeSpec>> {
    let key = (world_seed, world_ceiling, rx, rz);
    ANCIENT_TREE_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = Arc::new(generate_region_ancient_trees(
            world_seed,
            world_ceiling,
            rx,
            rz,
            biomes,
        ));
        cell.borrow_mut().insert(key, Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_ancient_trees(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
    biomes: &[BiomeDefPack],
) -> Vec<AncientTreeSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let rx0 = base_wx.div_euclid(ANCIENT_TREE_REGION_SIZE);
    let rz0 = base_wz.div_euclid(ANCIENT_TREE_REGION_SIZE);
    let mut out = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_ancient_trees(world_seed, world_ceiling, rx, rz, biomes);
            for t in list.iter() {
                if t.max_x >= base_wx
                    && t.min_x <= max_wx
                    && t.max_z >= base_wz
                    && t.min_z <= max_wz
                {
                    out.push(t.clone());
                }
            }
        }
    }
    out
}

/// Returns lightweight LOD summaries of all Massive Ancient Titan Trees overlapping `[min_wx..=max_wx, min_wz..=max_wz]`.
pub fn collect_ancient_trees_for_bounds(
    world_seed: u64,
    world_ceiling: u32,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
    biomes: &[BiomeDefPack],
    _rivers: &[RiverSegment],
) -> Vec<AncientTreeLodSummary> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let rx0 = min_wx.div_euclid(ANCIENT_TREE_REGION_SIZE) - 1;
    let rx1 = max_wx.div_euclid(ANCIENT_TREE_REGION_SIZE) + 1;
    let rz0 = min_wz.div_euclid(ANCIENT_TREE_REGION_SIZE) - 1;
    let rz1 = max_wz.div_euclid(ANCIENT_TREE_REGION_SIZE) + 1;
    let mut out = Vec::new();
    for rz in rz0..=rz1 {
        for rx in rx0..=rx1 {
            let list = get_cached_region_ancient_trees(world_seed, world_ceiling, rx, rz, biomes);
            for t in list.iter() {
                if t.max_x >= min_wx && t.min_x <= max_wx && t.max_z >= min_wz && t.min_z <= max_wz
                {
                    let crown_r = t
                        .limbs
                        .iter()
                        .map(|l| {
                            ((l.end_x - t.cx) as f32).hypot((l.end_z - t.cz) as f32)
                                + l.lobe_r as f32
                        })
                        .fold(6.0_f32, f32::max);
                    out.push(AncientTreeLodSummary {
                        cx: t.cx,
                        cz: t.cz,
                        base_y: t.base_y,
                        top_y: t.base_y + t.height + 4,
                        trunk_r: t.trunk_r,
                        crown_r,
                        trunk_block: t.trunk_block,
                        leaf_block: t.leaf_block,
                    });
                }
            }
        }
    }
    out
}

/// Stamps a stepped 1-voxel-continuous woody limb so every block connects back to its parent trunk.
fn stamp_connected_limb(
    chunk: &mut VoxelChunk,
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,
    trunk_block: u16,
) -> Vec<(i32, i32, i32)> {
    let mut cx = x0;
    let mut cy = y0;
    let mut cz = z0;
    let mut pts = vec![(cx, cy, cz)];
    set_if_in_chunk(chunk, cx, cy, cz, trunk_block, false);

    let max_steps = (x1 - x0).abs() + (y1 - y0).abs() + (z1 - z0).abs() + 2;
    for _ in 0..max_steps {
        if cx == x1 && cy == y1 && cz == z1 {
            break;
        }
        // Advance horizontally before stepping upward so every voxel keeps horizontal/lower support.
        let dx = (x1 - cx).signum();
        let dz = (z1 - cz).signum();
        let dy = (y1 - cy).signum();
        if dx != 0 && (dx.abs() * (x1 - cx).abs() >= (z1 - cz).abs() || dz == 0) {
            cx += dx;
        } else if dz != 0 {
            cz += dz;
        } else if dy != 0 {
            cy += dy;
        }
        set_if_in_chunk(chunk, cx, cy, cz, trunk_block, false);
        pts.push((cx, cy, cz));
        if dy != 0 && (dx != 0 || dz != 0) && (cx != x1 || cz != z1) && (cx + cz).rem_euclid(2) == 0
        {
            cy += dy;
            set_if_in_chunk(chunk, cx, cy, cz, trunk_block, false);
            pts.push((cx, cy, cz));
        }
    }
    pts
}

fn stamp_hanging_curtain(
    chunk: &mut VoxelChunk,
    wx: i32,
    anchor_y: i32,
    wz: i32,
    len: i32,
    block_id: u16,
) {
    let Some(anchor) = get_if_in_chunk(chunk, wx, anchor_y, wz) else {
        return;
    };
    if !is_block_collidable(anchor) && !is_tree_leaf_block(anchor) {
        return;
    }
    for step in 1..=len {
        let wy = anchor_y - step;
        if wy <= 6 {
            break;
        }
        if get_if_in_chunk(chunk, wx, wy, wz) != Some(BLOCK_AIR) {
            break;
        }
        set_if_in_chunk(chunk, wx, wy, wz, block_id, true);
    }
}

fn stamp_sky_isle(world_seed: u64, world_ceiling: u32, chunk: &mut VoxelChunk, isle: &SkyIsleSpec) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);

    // 1. Sculpted floating land mass with embedded AetherCrystal buoyancy core.
    for lz in 0..CHUNK_SIZE_Z {
        let wz = base_wz + (lz as i32);
        if wz < isle.min_z || wz > isle.max_z {
            continue;
        }
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            if wx < isle.min_x || wx > isle.max_x {
                continue;
            }
            let Some((bottom_y, top_y, r_norm)) = sky_isle_column_bounds(world_seed, isle, wx, wz)
            else {
                continue;
            };
            for wy in bottom_y..=top_y {
                let depth_from_top = top_y - wy;
                let bid = if depth_from_top == 0 {
                    isle.turf_block
                } else if depth_from_top <= 2 {
                    BLOCK_RICH_LOAM
                } else {
                    let core_roll = hash_3d(world_seed ^ 0xAE74_C02E, wx, wy, wz);
                    if isle.dome_h > 0
                        && r_norm < 0.18
                        && (depth_from_top == 4 || depth_from_top == 5)
                    {
                        BLOCK_SOLAR_AETHER_CRYSTAL
                    } else if r_norm < 0.28 && wy <= bottom_y + 2 && isle.has_crystal_tip {
                        if core_roll > 0.62 {
                            BLOCK_VOID_AETHER_CRYSTAL
                        } else {
                            BLOCK_AETHER_CRYSTAL
                        }
                    } else if r_norm < 0.34 && core_roll > 0.88 {
                        if core_roll > 0.94 {
                            BLOCK_VOID_AETHER_CRYSTAL
                        } else {
                            BLOCK_AETHER_CRYSTAL
                        }
                    } else if r_norm < 0.45 && core_roll > 0.82 {
                        BLOCK_AETHERIUM_ORE
                    } else if wy == bottom_y && core_roll > 0.45 {
                        BLOCK_DRIPSTONE
                    } else {
                        BLOCK_STORM_SLATE
                    }
                };
                set_if_in_chunk(chunk, wx, wy, wz, bid, false);
            }
        }
    }

    // 1b. Submerged Solarpunk Biosphere Dome (watertight Aether Glass shell + brass ribs + solar oculus).
    if isle.dome_h > 0 {
        let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
        let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
        let scan_x0 = base_wx.max(isle.min_x);
        let scan_x1 = max_wx.min(isle.max_x);
        let scan_z0 = base_wz.max(isle.min_z);
        let scan_z1 = max_wz.min(isle.max_z);
        let y_lo = isle.top_y.max(4);
        let y_hi = (isle.top_y + isle.dome_h + 2).min((CHUNK_SIZE_Y as i32) - 2);
        let oculus_mid = isle.top_y + isle.dome_h / 2;
        // Precompute 18x18 padded column metadata so neighbor dome-interior checks are O(1).
        let pad_x0 = scan_x0 - 1;
        let pad_z0 = scan_z0 - 1;
        let pad_w = (scan_x1 - scan_x0 + 3) as usize;
        let pad_d = (scan_z1 - scan_z0 + 3) as usize;
        let mut pad_top = [None::<i32>; 18 * 18];
        let mut pad_dome_max_y = [i32::MIN; 18 * 18];
        let mut pad_r = [f32::INFINITY; 18 * 18];
        for pz in 0..pad_d {
            let wz = pad_z0 + (pz as i32);
            for px in 0..pad_w {
                let wx = pad_x0 + (px as i32);
                let idx = pz * 18 + px;
                if let Some((_, col_top_y, r_norm)) =
                    sky_isle_column_bounds(world_seed, isle, wx, wz)
                {
                    pad_r[idx] = r_norm;
                    pad_top[idx] = Some(col_top_y);
                    if r_norm <= 0.96 {
                        let rem_sq = (0.96_f32 * 0.96_f32 - r_norm * r_norm).max(0.0);
                        let max_dy = (rem_sq.sqrt() * (isle.dome_h as f32)).ceil() as i32;
                        let mut hi = isle.top_y + max_dy;
                        while hi >= isle.top_y {
                            let dy = (hi - isle.top_y) as f32 / (isle.dome_h as f32);
                            if (r_norm * r_norm + dy * dy).sqrt() < 0.96 {
                                break;
                            }
                            hi -= 1;
                        }
                        pad_dome_max_y[idx] = hi;
                    }
                }
            }
        }
        let is_int_cached = |px: usize, wy: i32, pz: usize| -> bool {
            let idx = pz * 18 + px;
            pad_top[idx].is_some_and(|cy| wy > cy && wy <= pad_dome_max_y[idx])
        };
        for wz in scan_z0..=scan_z1 {
            let pz = (wz - pad_z0) as usize;
            for wx in scan_x0..=scan_x1 {
                let px = (wx - pad_x0) as usize;
                let idx = pz * 18 + px;
                let col_top_here = pad_top[idx];
                let r_here = pad_r[idx];
                for wy in y_lo..=y_hi {
                    if is_int_cached(px, wy, pz) {
                        set_if_in_chunk(chunk, wx, wy, wz, BLOCK_AIR, false);
                        continue;
                    }
                    if col_top_here.is_some_and(|cy| wy <= cy) {
                        continue;
                    }
                    let touches_interior = is_int_cached(px + 1, wy, pz)
                        || is_int_cached(px - 1, wy, pz)
                        || is_int_cached(px, wy + 1, pz)
                        || is_int_cached(px, wy - 1, pz)
                        || is_int_cached(px, wy, pz + 1)
                        || is_int_cached(px, wy, pz - 1);
                    if !touches_interior {
                        continue;
                    }
                    let is_zenith = wy >= isle.top_y + isle.dome_h - 2;
                    let shell_b =
                        if is_zenith && (wx - isle.cx).abs() <= 1 && (wz - isle.cz).abs() <= 1 {
                            BLOCK_SOLAR_AETHER_CRYSTAL
                        } else if is_zenith && r_here <= 0.28 {
                            BLOCK_BRASS_CASING
                        } else if wy <= isle.top_y + 2 {
                            if (wx + wz).rem_euclid(5) == 0 {
                                BLOCK_SOLAR_AETHER_CRYSTAL
                            } else {
                                BLOCK_BRASS_CASING
                            }
                        } else if wx == isle.cx || wz == isle.cz {
                            if wy == oculus_mid {
                                BLOCK_SOLAR_AETHER_CRYSTAL
                            } else {
                                BLOCK_BRASS_CASING
                            }
                        } else {
                            BLOCK_AETHER_GLASS
                        };
                    set_if_in_chunk(chunk, wx, wy, wz, shell_b, false);
                    if wy <= isle.top_y + 2 {
                        for sd in 1..=2_i32 {
                            let sy = wy - sd;
                            if let Some(cur) = get_if_in_chunk(chunk, wx, sy, wz) {
                                if !is_block_collidable(cur) {
                                    let skirt_b = if sd == 1 {
                                        BLOCK_BRASS_CASING
                                    } else {
                                        BLOCK_STORM_SLATE
                                    };
                                    set_if_in_chunk(chunk, wx, sy, wz, skirt_b, false);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Hang a 2-block Aether Crystal Spire chandelier from the interior zenith oculus.
        let ceil_center = sky_isle_dome_ceiling_at(
            isle.cx,
            isle.cz,
            isle.rx,
            isle.rz,
            isle.p1,
            isle.p2,
            isle.p3,
            isle.top_y,
            isle.dome_h,
            isle.cx,
            isle.cz,
        );
        for drop in 0..=2_i32 {
            let cy = ceil_center - drop;
            if sky_isle_is_dome_interior(world_seed, isle, isle.cx, cy, isle.cz) {
                set_if_in_chunk(
                    chunk,
                    isle.cx,
                    cy,
                    isle.cz,
                    BLOCK_AETHER_CRYSTAL_SPIRE,
                    true,
                );
            }
        }
    }

    // 2. Top trees & wildflower scatter seated solidly on island turf.
    for lz in 0..CHUNK_SIZE_Z {
        let wz = base_wz + (lz as i32);
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let Some((_, top_y, r_norm)) = sky_isle_column_bounds(world_seed, isle, wx, wz) else {
                continue;
            };
            if r_norm >= 0.88 {
                continue;
            }
            if let Some(ref wf) = isle.waterfall {
                if ((wx - wf.pool_cx) as f32).hypot((wz - wf.pool_cz) as f32) < 4.9 {
                    continue;
                }
            }
            let f_roll = hash_2d(world_seed ^ 0x5C11_F102, wx, wz);
            if f_roll > 0.84 {
                if isle.dome_h > 0
                    && !sky_isle_is_dome_interior(world_seed, isle, wx, top_y + 1, wz)
                {
                    continue;
                }
                let flora = if f_roll > 0.965 {
                    BLOCK_AETHER_CRYSTAL_CLUSTER
                } else if f_roll > 0.945 {
                    BLOCK_AETHER_CRYSTAL_SPIRE
                } else if matches!(isle.turf_block, BLOCK_PERMAFROST_TURF | BLOCK_SNOW_DRIFT) {
                    if f_roll > 0.92 {
                        BLOCK_AETHER_CRYSTAL
                    } else {
                        BLOCK_FROST_BERRY_BUSH
                    }
                } else if isle.turf_block == BLOCK_LAVENDER_TURF && f_roll > 0.90 {
                    BLOCK_WILDFLOWER_LAVENDER
                } else if f_roll > 0.92 {
                    BLOCK_WILDFLOWER_AETHER
                } else if f_roll > 0.88 {
                    BLOCK_FOREST_FERN
                } else {
                    BLOCK_TALL_GRASS
                };
                set_if_in_chunk(chunk, wx, top_y + 1, wz, flora, true);
            }
        }
    }
    for tree in &isle.trees {
        let Some((_, top_y, _)) = sky_isle_column_bounds(world_seed, isle, tree.wx, tree.wz) else {
            continue;
        };
        let allow_pos = |bx: i32, by: i32, bz: i32| -> bool {
            isle.dome_h == 0 || sky_isle_is_dome_interior(world_seed, isle, bx, by, bz)
        };
        for ty in (top_y + 1)..=(top_y + tree.trunk_h) {
            if allow_pos(tree.wx, ty, tree.wz) {
                set_if_in_chunk(chunk, tree.wx, ty, tree.wz, BLOCK_TIMBER_LOG, false);
            }
        }
        let crown_y = top_y + tree.trunk_h;
        for dy in -1..=1 {
            let rad = if dy == 1 { 1 } else { 2 };
            for dz in -rad..=rad_i32(rad) {
                for dx in -rad..=rad_i32(rad) {
                    if rad == 2 && dx.abs() == 2 && dz.abs() == 2 {
                        continue;
                    }
                    let lx = tree.wx + dx;
                    let ly = crown_y + dy;
                    let lz = tree.wz + dz;
                    if allow_pos(lx, ly, lz) {
                        set_if_in_chunk(chunk, lx, ly, lz, tree.leaf_block, true);
                    }
                    if isle.dome_h > 0
                        && dy == -1
                        && (dx != 0 || dz != 0)
                        && hash_2d(world_seed ^ 0xB105_910E, lx, lz) > 0.72
                    {
                        let vine_b = if (lx + lz) & 1 == 0 {
                            BLOCK_SKY_BLOSSOM_VINE
                        } else {
                            BLOCK_GLOW_VINE
                        };
                        let vlen = 1 + ((hash_2d(world_seed ^ 0xB105_910F, lx, lz) * 1.99) as i32);
                        for st in 1..=vlen {
                            let vy = ly - st;
                            if vy > top_y + 1
                                && allow_pos(lx, vy, lz)
                                && get_if_in_chunk(chunk, lx, vy, lz) == Some(BLOCK_AIR)
                            {
                                set_if_in_chunk(chunk, lx, vy, lz, vine_b, true);
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if allow_pos(tree.wx, crown_y + 2, tree.wz) {
            set_if_in_chunk(chunk, tree.wx, crown_y + 2, tree.wz, tree.leaf_block, true);
        }
    }

    // 3. Optional Sky-Spring Pool & continuous Sky-Waterfall cascading into a grounded Plunge Pool.
    if let Some(ref wf) = isle.waterfall {
        // Spring pool & rim seated inside island deck (strictly solid 2-block floor beneath pool water).
        for lz in 0..CHUNK_SIZE_Z {
            let wz = base_wz + (lz as i32);
            for lx in 0..CHUNK_SIZE_X {
                let wx = base_wx + (lx as i32);
                let d_pool = ((wx - wf.pool_cx) as f32).hypot((wz - wf.pool_cz) as f32);
                let d_fall = ((wx - wf.fall_x) as f32).hypot((wz - wf.fall_z) as f32);
                let is_curtain_col = d_fall <= 0.85;

                if d_pool <= 4.6 {
                    // Solid 2-block pool bed (skip inside vertical curtain column so cascade drops straight down).
                    if !is_curtain_col {
                        for fy in (wf.pool_y - 3)..=(wf.pool_y - 2) {
                            set_if_in_chunk(chunk, wx, fy, wz, BLOCK_STORM_SLATE, false);
                        }
                    }
                    if d_pool <= 3.2 {
                        for wy in (wf.pool_y - 1)..=wf.pool_y {
                            let bid = if is_curtain_col {
                                BLOCK_WATER_FLOW_BASE
                            } else {
                                BLOCK_WATER
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                        }
                        for ay in (wf.pool_y + 1)..=(wf.pool_y + 4) {
                            set_if_in_chunk(chunk, wx, ay, wz, BLOCK_AIR, false);
                        }
                    } else if !is_curtain_col {
                        // Watertight moss/crystal spring rim stopping strictly at pool_y.
                        for ry in (wf.pool_y - 2)..=wf.pool_y {
                            let rim_b = if ry == wf.pool_y && (wx + wz).rem_euclid(5) == 0 {
                                BLOCK_AETHER_CRYSTAL
                            } else if ry == wf.pool_y {
                                BLOCK_CAVERN_MOSS
                            } else {
                                BLOCK_DRIPSTONE
                            };
                            set_if_in_chunk(chunk, wx, ry, wz, rim_b, false);
                        }
                        for ay in (wf.pool_y + 1)..=(wf.pool_y + 3) {
                            set_if_in_chunk(chunk, wx, ay, wz, BLOCK_AIR, false);
                        }
                    }
                }

                // Grounded Plunge Pool resting solidly on terrain.
                if d_fall <= 5.2 {
                    let col_surf = sample_raw_continental_height_with_ceiling(
                        world_seed,
                        world_ceiling,
                        wx,
                        wz,
                    )
                    .min(wf.plunge_y + 2);
                    let f_bot = (col_surf - 2).min(wf.plunge_y - 3).max(2);
                    for fy in f_bot..=(wf.plunge_y - 2) {
                        set_if_in_chunk(chunk, wx, fy, wz, BLOCK_STORM_SLATE, false);
                    }
                    if d_fall <= 3.6 {
                        for wy in (wf.plunge_y - 1)..=wf.plunge_y {
                            set_if_in_chunk(chunk, wx, wy, wz, BLOCK_WATER, false);
                        }
                        if !is_curtain_col {
                            for ay in (wf.plunge_y + 1)..=(wf.plunge_y + 4) {
                                set_if_in_chunk(chunk, wx, ay, wz, BLOCK_AIR, false);
                            }
                        }
                    } else {
                        for ry in (wf.plunge_y - 2)..=wf.plunge_y {
                            let rim_b = if ry == wf.plunge_y && ((wx + wz) & 1) == 0 {
                                BLOCK_CAVERN_MOSS
                            } else {
                                BLOCK_STORM_SLATE
                            };
                            set_if_in_chunk(chunk, wx, ry, wz, rim_b, false);
                        }
                    }
                }

                // Continuous vertical Sky-Waterfall curtain anchored on top of plunge pool water.
                if is_curtain_col {
                    for wy in (wf.plunge_y + 1)..=wf.pool_y {
                        set_if_in_chunk(chunk, wx, wy, wz, BLOCK_WATER_FLOW_BASE, false);
                    }
                }
            }
        }
    }

    // 4. Hanging underside flora curtains strictly anchored beneath solid island rock.
    for lz in 0..CHUNK_SIZE_Z {
        let wz = base_wz + (lz as i32);
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let Some((bottom_y, _, r_norm)) = sky_isle_column_bounds(world_seed, isle, wx, wz)
            else {
                continue;
            };
            if let Some(ref wf) = isle.waterfall {
                if ((wx - wf.fall_x) as f32).hypot((wz - wf.fall_z) as f32) <= 1.8 {
                    continue;
                }
            }
            let h_roll = hash_2d(world_seed ^ 0x5C11_DA9E, wx, wz);
            let h_len_roll = hash_2d(world_seed ^ 0x5C11_1E47, wx, wz);
            if isle.dome_h > 0 {
                // Submerged biosphere keel: solid void/aether crystal tips + reef fauna (zero air pockets).
                if r_norm < 0.28 && h_roll > 0.62 {
                    let len = 1 + (h_len_roll * 2.99) as i32;
                    let tip_b = if h_roll > 0.80 {
                        BLOCK_VOID_AETHER_CRYSTAL
                    } else {
                        BLOCK_AETHER_CRYSTAL
                    };
                    for st in 1..=len {
                        let wy = bottom_y - st;
                        if wy > 6 && get_if_in_chunk(chunk, wx, wy, wz) == Some(BLOCK_WATER) {
                            set_if_in_chunk(chunk, wx, wy, wz, tip_b, false);
                        } else {
                            break;
                        }
                    }
                } else if h_roll > 0.72 {
                    let wy = bottom_y - 1;
                    if wy > 6 && get_if_in_chunk(chunk, wx, wy, wz) == Some(BLOCK_WATER) {
                        let fauna = if h_len_roll > 0.50 {
                            BLOCK_ABYSSAL_ANEMONE
                        } else {
                            BLOCK_PRISM_CORAL
                        };
                        set_if_in_chunk(chunk, wx, wy, wz, fauna, false);
                    }
                }
            } else if r_norm < 0.24 && h_roll > 0.66 {
                let len = 1 + (h_len_roll * 3.0) as i32;
                let tip_b = if h_len_roll > 0.45 {
                    BLOCK_AETHER_CRYSTAL_SPIRE
                } else {
                    BLOCK_STALACTITE
                };
                stamp_hanging_curtain(chunk, wx, bottom_y, wz, len, tip_b);
            } else if h_roll > 0.72 {
                let len = 3 + (h_len_roll * 8.9) as i32;
                stamp_hanging_curtain(chunk, wx, bottom_y, wz, len, BLOCK_DRIFT_ROOT);
            } else if h_roll > 0.50 {
                let len = 2 + (h_len_roll * 7.9) as i32;
                stamp_hanging_curtain(chunk, wx, bottom_y, wz, len, BLOCK_SKY_BLOSSOM_VINE);
            } else if h_roll > 0.40 {
                let len = 2 + (h_len_roll * 5.0) as i32;
                stamp_hanging_curtain(chunk, wx, bottom_y, wz, len, BLOCK_GLOW_VINE);
            }
        }
    }

    // 5. Occasional compact Ancient Sky-Beacon Ring on large aerial Sky Isles.
    if isle.dome_h == 0
        && isle.waterfall.is_none()
        && isle.rx >= 14.0
        && hash_2d(world_seed ^ 0x5C11_BEAC, isle.cx, isle.cz) < 0.22
    {
        let yaw = hash_2d(world_seed ^ 0x5C11_BEA1, isle.cx, isle.cz) * std::f32::consts::TAU;
        let deck_y = sky_isle_column_bounds(world_seed, isle, isle.cx, isle.cz)
            .map(|(_, ty, _)| ty)
            .unwrap_or(isle.top_y);
        let clear_of_trees = isle
            .trees
            .iter()
            .all(|t| ((t.wx - isle.cx) as f32).hypot((t.wz - isle.cz) as f32) >= 5.2);
        if clear_of_trees {
            stamp_beveled_ancient_ring(
                world_seed,
                chunk,
                isle.cx,
                deck_y + 5,
                isle.cz,
                4.5,
                1.05,
                yaw,
                0.0,
                deck_y - 1,
                None,
                BLOCK_SANDSTONE_CARVED,
                BLOCK_BRASS_CASING,
                BLOCK_COPPER_COIL,
                BLOCK_SOLAR_AETHER_CRYSTAL,
                BLOCK_AETHER_CRYSTAL,
                false,
            );
            let dir_x = yaw.cos();
            let dir_z = yaw.sin();
            for sgn in [-1.0_f32, 1.0] {
                let px = isle.cx + (dir_x * 4.5 * sgn).round() as i32;
                let pz = isle.cz + (dir_z * 4.5 * sgn).round() as i32;
                let p_deck = sky_isle_column_bounds(world_seed, isle, px, pz)
                    .map(|(_, ty, _)| ty)
                    .unwrap_or(deck_y);
                stamp_ancient_ring_pier(
                    chunk,
                    px,
                    pz,
                    p_deck - 1,
                    deck_y + 3,
                    BLOCK_STORM_SLATE,
                    BLOCK_BRASS_CASING,
                );
            }
            set_if_in_chunk(
                chunk,
                isle.cx,
                deck_y + 11,
                isle.cz,
                BLOCK_AETHER_CRYSTAL_SPIRE,
                true,
            );
        }
    }
}

#[inline]
fn angle_diff_abs(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % std::f32::consts::TAU;
    if d > std::f32::consts::PI {
        d -= std::f32::consts::TAU;
    } else if d < -std::f32::consts::PI {
        d += std::f32::consts::TAU;
    }
    d.abs()
}

/// Stamps a sculpted, symmetrically beveled 3D tilted-torus ancient clockwork-solarpunk ring.
///
/// Uses an exact world-coordinate orthonormal basis `(right, up_tilted, normal)` so diagonal and
/// tilted rings stay smooth and crisp without axis-aligned stepping bias.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stamp_beveled_ancient_ring(
    world_seed: u64,
    chunk: &mut VoxelChunk,
    cx: i32,
    cy: i32,
    cz: i32,
    radius: f32,
    minor_r: f32,
    yaw: f32,
    tilt: f32,
    min_y_cutoff: i32,
    gap_arc: Option<(f32, f32)>,
    outer_stone: u16,
    inner_metal: u16,
    coil_accent: u16,
    primary_crystal: u16,
    secondary_crystal: u16,
    underwater: bool,
) {
    let (sy, cy_ang) = yaw.sin_cos();
    let (st, ct) = tilt.sin_cos();
    let right = [cy_ang, 0.0_f32, sy];
    let up_tilted = [-sy * st, ct, cy_ang * st];
    let normal = [-sy * ct, -st, cy_ang * ct];

    let reach = (radius + minor_r + 2.5).ceil() as i32;
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;

    let x0 = base_wx.max(cx - reach);
    let x1 = max_wx.min(cx + reach);
    let z0 = base_wz.max(cz - reach);
    let z1 = max_wz.min(cz + reach);
    let y0 = min_y_cutoff.max(2);
    let y1 = (cy + reach).min((CHUNK_SIZE_Y as i32) - 2);
    if x0 > x1 || z0 > z1 || y0 > y1 {
        return;
    }

    for wy in y0..=y1 {
        let dy = (wy - cy) as f32;
        for wz in z0..=z1 {
            let dz = (wz - cz) as f32;
            for wx in x0..=x1 {
                let dx = (wx - cx) as f32;
                let x_p = dx * right[0] + dy * right[1] + dz * right[2];
                let y_p = dx * up_tilted[0] + dy * up_tilted[1] + dz * up_tilted[2];
                let z_n = dx * normal[0] + dy * normal[1] + dz * normal[2];
                if z_n.abs() > minor_r + 1.2 {
                    continue;
                }
                let r_p = x_p.hypot(y_p);
                let dr = r_p - radius;
                let dist_tube = dr.hypot(z_n);
                if dist_tube > minor_r + 0.55 {
                    continue;
                }
                let theta = y_p.atan2(x_p);
                if let Some((g_center, g_half)) = gap_arc {
                    let gd = angle_diff_abs(theta, g_center);
                    if gd < g_half {
                        continue;
                    }
                    if gd < g_half + 0.14
                        && dr.hypot(z_n) <= minor_r * 0.72
                        && hash_3d(world_seed ^ 0xA91C_F4AC, wx, wy, wz) > 0.62
                    {
                        let shard = if hash_3d(world_seed ^ 0xA91C_F4AD, wx, wy, wz) > 0.45 {
                            BLOCK_AETHER_CRYSTAL_SPIRE
                        } else {
                            BLOCK_AETHER_CRYSTAL_CLUSTER
                        };
                        if underwater {
                            set_if_in_chunk(chunk, wx, wy, wz, primary_crystal, false);
                        } else {
                            set_if_in_chunk(chunk, wx, wy, wz, shard, true);
                        }
                        continue;
                    }
                }
                let node_wave = (8.0 * theta).cos();
                let eff_r = minor_r + if node_wave > 0.72 { 0.55 } else { 0.0 };
                if dist_tube > eff_r || dr.abs() + z_n.abs() > eff_r * 1.32 {
                    continue;
                }
                let cardinal_wave = (4.0 * theta).cos();
                let bid = if node_wave > 0.78 && z_n.abs() <= 0.75 && dr.abs() <= 0.80 {
                    if cardinal_wave > 0.72 {
                        primary_crystal
                    } else {
                        secondary_crystal
                    }
                } else if dr <= -0.35 && z_n.abs() <= 0.85 {
                    let seg =
                        (((theta + std::f32::consts::PI) / std::f32::consts::TAU) * 32.0) as i32;
                    if (seg & 1) == 0 {
                        inner_metal
                    } else {
                        coil_accent
                    }
                } else if node_wave < -0.25 && z_n.abs() <= 0.45 && dr.abs() <= 0.50 {
                    BLOCK_AETHER_GLASS
                } else if node_wave > 0.58 && (dr.abs() > 0.65 || z_n.abs() > 0.65) {
                    inner_metal
                } else {
                    outer_stone
                };
                set_if_in_chunk(chunk, wx, wy, wz, bid, false);

                if underwater
                    && wy < cy - 1
                    && dist_tube > eff_r - 0.85
                    && hash_3d(world_seed ^ 0xA91C_C02A, wx, wy, wz) > 0.88
                {
                    let fauna = if hash_3d(world_seed ^ 0xA91C_C02B, wx, wy, wz) > 0.5 {
                        BLOCK_PRISM_CORAL
                    } else {
                        BLOCK_ABYSSAL_ANEMONE
                    };
                    let ny = wy - 1;
                    if get_if_in_chunk(chunk, wx, ny, wz) == Some(BLOCK_WATER) {
                        set_if_in_chunk(chunk, wx, ny, wz, fauna, false);
                    }
                }
            }
        }
    }
}

fn stamp_ancient_ring_pier(
    chunk: &mut VoxelChunk,
    wx: i32,
    wz: i32,
    y_bot: i32,
    y_top: i32,
    stone_b: u16,
    metal_b: u16,
) {
    let lo = y_bot.max(2);
    let hi = y_top.min((CHUNK_SIZE_Y as i32) - 2);
    for wy in lo..=hi {
        let bid = if wy == hi || (wy - lo).rem_euclid(4) == 0 {
            metal_b
        } else {
            stone_b
        };
        set_if_in_chunk(chunk, wx, wy, wz, bid, false);
    }
}

#[inline]
fn rad_i32(r: i32) -> i32 {
    r
}

fn stamp_ancient_tree(world_seed: u64, chunk: &mut VoxelChunk, tree: &AncientTreeSpec) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;

    // 1. Massive tapered trunk rooted down firmly below base_y.
    let trunk_pad = tree.trunk_r.ceil() as i32 + 1;
    if tree.cx + trunk_pad >= base_wx
        && tree.cx - trunk_pad <= max_wx
        && tree.cz + trunk_pad >= base_wz
        && tree.cz - trunk_pad <= max_wz
    {
        for dy in -5..=tree.height {
            let wy = tree.base_y + dy;
            let h_frac = (dy.max(0) as f32) / (tree.height.max(1) as f32);
            let rad = if dy < 4 {
                tree.trunk_r + (4 - dy.max(0)) as f32 * 0.25
            } else {
                (tree.trunk_r * (1.0 - h_frac * 0.58)).max(1.0)
            };
            let r_i = rad.ceil() as i32;
            for dz in -r_i..=r_i {
                for dx in -r_i..=r_i {
                    let dist = (dx as f32).hypot(dz as f32);
                    if dist <= rad {
                        let wx = tree.cx + dx;
                        let wz = tree.cz + dz;
                        let bid = if tree.kind == AncientTreeKind::LuminaAncient
                            && dist >= rad - 0.85
                            && dy >= 2
                            && dy <= tree.height - 6
                            && hash_3d(world_seed ^ 0x1011_9A01, wx, wy, wz) > 0.90
                        {
                            BLOCK_AETHER_CRYSTAL
                        } else if tree.kind == AncientTreeKind::LuminaAncient
                            && dist >= rad - 0.85
                            && (0..=8).contains(&dy)
                            && hash_3d(world_seed ^ 0x1011_9A02, wx, wy, wz) > 0.78
                        {
                            BLOCK_CAVERN_MOSS
                        } else {
                            tree.trunk_block
                        };
                        set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                    }
                }
            }
        }
    }

    // 2. Sprawling grounded buttress roots stepping out from trunk and dropping solidly to ground.
    for &ang in &tree.root_angles {
        let root_len = tree.trunk_r + 4.5;
        let max_steps = root_len.ceil() as i32;
        for s in 1..=max_steps {
            let t = (s as f32) / (root_len.max(1.0));
            let rx = tree.cx + (ang.cos() * (s as f32)).round() as i32;
            let rz = tree.cz + (ang.sin() * (s as f32)).round() as i32;
            let top_y = tree.base_y + ((1.0 - t) * 5.0).round() as i32;
            for wy in (tree.base_y - 6)..=top_y {
                if wy < 2 {
                    continue;
                }
                if let Some(cur) = get_if_in_chunk(chunk, rx, wy, rz) {
                    if wy < tree.base_y && is_block_collidable(cur) {
                        continue;
                    }
                    set_if_in_chunk(chunk, rx, wy, rz, tree.trunk_block, false);
                }
            }
        }
    }

    // 3. Connected spreading limbs + billowing canopy lobes (radius <= 3 from wood logs) + hanging flora.
    for (li, limb) in tree.limbs.iter().enumerate() {
        let pts_a = stamp_connected_limb(
            chunk,
            tree.cx,
            limb.start_y,
            tree.cz,
            limb.mid_x,
            limb.mid_y,
            limb.mid_z,
            tree.trunk_block,
        );
        let pts_b = stamp_connected_limb(
            chunk,
            limb.mid_x,
            limb.mid_y,
            limb.mid_z,
            limb.end_x,
            limb.end_y,
            limb.end_z,
            tree.trunk_block,
        );

        let r = limb.lobe_r.min(3);
        let mut hang_anchors: Vec<(i32, i32, i32)> = Vec::new();
        for &(lx, ly, lz) in pts_a.iter().chain(pts_b.iter()).step_by(2) {
            if tree.kind == AncientTreeKind::LuminaAncient
                && hash_2d(world_seed ^ 0x1011_B001, lx, lz) > 0.86
            {
                set_if_in_chunk(chunk, lx, ly + 1, lz, BLOCK_GLOW_MUSHROOM, true);
            }
            if ((lx - tree.cx) as f32).hypot((lz - tree.cz) as f32) >= tree.trunk_r + 1.0 {
                hang_anchors.push((lx, ly, lz));
            }
        }

        // Canopy cloud plate at limb midpoint and tip (leaf radius <= 3 around real limb logs).
        for &(cx_l, cy_l, cz_l, lr) in &[
            (limb.mid_x, limb.mid_y + 1, limb.mid_z, (r - 1).max(2)),
            (limb.end_x, limb.end_y + 1, limb.end_z, r),
        ] {
            for dy in -1..=2 {
                let rad = if dy == 2 || dy == -1 {
                    (lr - 1).max(1)
                } else {
                    lr
                };
                for dz in -rad..=rad {
                    for dx in -rad..=rad {
                        if rad >= 2 && dx.abs() == rad && dz.abs() == rad {
                            continue;
                        }
                        let wx = cx_l + dx;
                        let wy = cy_l + dy;
                        let wz = cz_l + dz;
                        set_if_in_chunk(chunk, wx, wy, wz, tree.leaf_block, true);
                        if dy == -1 && (wx + wz).rem_euclid(3) == 0 {
                            hang_anchors.push((wx, wy, wz));
                        }
                    }
                }
            }
        }

        // Hang luminous Sky-Blossom Vines, Glow Vines, and gnarled Drift-Roots under giant boughs.
        for (ai, &(hx, hy, hz)) in hang_anchors.iter().enumerate() {
            let h_roll = hash_3d(world_seed ^ 0xA4C1_DA9E, hx, hy + li as i32, hz);
            if h_roll < 0.72 {
                continue;
            }
            let len = 2 + (hash_2d(world_seed ^ 0xA4C1_1E47, hx + ai as i32, hz) * 4.5) as i32;
            let hang_b = match tree.kind {
                AncientTreeKind::ElderRedwood => {
                    if h_roll > 0.86 {
                        BLOCK_GLOW_VINE
                    } else {
                        BLOCK_DRIFT_ROOT
                    }
                }
                AncientTreeKind::WorldTree => {
                    if h_roll > 0.82 {
                        BLOCK_SKY_BLOSSOM_VINE
                    } else {
                        BLOCK_DRIFT_ROOT
                    }
                }
                AncientTreeKind::LuminaAncient => {
                    if h_roll > 0.84 {
                        BLOCK_SKY_BLOSSOM_VINE
                    } else {
                        BLOCK_GLOW_VINE
                    }
                }
            };
            stamp_hanging_curtain(chunk, hx, hy, hz, len, hang_b);
        }
    }

    // 4. Summit crown cap directly atop the trunk apex.
    let apex_y = tree.base_y + tree.height;
    for dy in -1..=3 {
        let rad: i32 = match dy {
            -1 | 0 => 3,
            1 | 2 => 2,
            _ => 1,
        };
        for dz in -rad..=rad {
            for dx in -rad..=rad {
                if rad >= 2 && dx.abs() == rad && dz.abs() == rad {
                    continue;
                }
                set_if_in_chunk(
                    chunk,
                    tree.cx + dx,
                    apex_y + dy,
                    tree.cz + dz,
                    tree.leaf_block,
                    true,
                );
            }
        }
    }
}

fn generate_region_surreal_surface(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
    biomes: &[BiomeDefPack],
) -> Vec<SurrealSurfaceSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let ceiling = clamp_world_ceiling(world_ceiling);
    let sea_level = sea_level_for_ceiling(ceiling);
    let small_world = ceiling <= 600;
    let reg_x0 = rx * SURREAL_SURFACE_REGION_SIZE;
    let reg_z0 = rz * SURREAL_SURFACE_REGION_SIZE;

    let cx = reg_x0 + 28 + (hash_3d(world_seed ^ 0x5091_EA02, rx, 2, rz) * 104.0).round() as i32;
    let cz = reg_z0 + 28 + (hash_3d(world_seed ^ 0x5091_EA03, rx, 3, rz) * 104.0).round() as i32;
    let dist_sq = (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64);
    if dist_sq < 68 * 68 {
        return Vec::new();
    }
    if volcanic_region_hazard(world_seed, cx, cz) >= 0.72 {
        return Vec::new();
    }

    let biome = sample_biome_at(world_seed, cx, cz, biomes);
    let bid = biome.id.as_str();
    let is_flagship_surreal = matches!(
        bid,
        "aetherwork:sky_drift_highlands"
            | "aetherwork:mirrored_salt_terraces"
            | "aetherwork:fulgurite_glass_dunes"
            | "aetherwork:petrified_titan_graveyard"
    );
    let is_precursor_biome = matches!(
        bid,
        "aetherwork:overgrown_arcology_ruins"
            | "aetherwork:aethereal_surge_glasslands"
            | "aetherwork:rimebound_relay_wastes"
            | "aetherwork:reclaimed_canopy_megalopolis"
    );
    let roll = hash_3d(world_seed ^ 0x5091_EA01, rx, 1, rz);
    let spawn_cap = if is_precursor_biome {
        0.90
    } else if is_flagship_surreal {
        0.88
    } else {
        0.66
    };
    if roll >= spawn_cap {
        return Vec::new();
    }
    let mut eligible: Vec<SurrealSurfaceKind> = Vec::with_capacity(4);
    if is_precursor_biome {
        match bid {
            "aetherwork:overgrown_arcology_ruins" | "aetherwork:reclaimed_canopy_megalopolis" => {
                eligible.push(SurrealSurfaceKind::PrecursorCityRuins);
                eligible.push(SurrealSurfaceKind::PrecursorArcologyTower);
                eligible.push(SurrealSurfaceKind::PrecursorTransitViaduct);
            }
            "aetherwork:aethereal_surge_glasslands" => {
                eligible.push(SurrealSurfaceKind::PrecursorArcologyTower);
                eligible.push(SurrealSurfaceKind::PrecursorRelayArray);
                eligible.push(SurrealSurfaceKind::PrecursorCityRuins);
            }
            _ => {
                eligible.push(SurrealSurfaceKind::PrecursorRelayArray);
                eligible.push(SurrealSurfaceKind::PrecursorTransitViaduct);
                eligible.push(SurrealSurfaceKind::PrecursorCityRuins);
            }
        }
    } else {
        if matches!(
            bid,
            "aetherwork:canyon_arches"
                | "aetherwork:ochre_badlands"
                | "aetherwork:terracotta_mesas"
                | "aetherwork:red_rock_mesa"
                | "aetherwork:chalk_bluffs"
                | "aetherwork:shale_highlands"
                | "aetherwork:sky_drift_highlands"
                | "aetherwork:redrock_gorge"
                | "aetherwork:vermilion_buttes"
        ) {
            eligible.push(SurrealSurfaceKind::AeolianWindArch);
        }
        if dist_sq >= 128 * 128
            && matches!(
                bid,
                "aetherwork:salt_pan_flats"
                    | "aetherwork:gypsum_dunes"
                    | "aetherwork:oasis_desert"
                    | "aetherwork:oasis_palms"
                    | "aetherwork:sunbaked_desert"
                    | "aetherwork:chalk_bluffs"
                    | "aetherwork:mirrored_salt_terraces"
                    | "aetherwork:mirage_alkali_flats"
            )
        {
            eligible.push(SurrealSurfaceKind::TravertineTerrace);
        }
        if matches!(
            bid,
            "aetherwork:basalt_columns"
                | "aetherwork:volcanic_crags"
                | "aetherwork:obsidian_wastes"
                | "aetherwork:polar_basalt_cliffs"
                | "aetherwork:cinder_dunes"
                | "aetherwork:scoria_fields"
                | "aetherwork:sulfur_caldera"
                | "aetherwork:fumarole_steppe"
        ) {
            eligible.push(SurrealSurfaceKind::BasaltOrganForest);
        }
        if matches!(
            bid,
            "aetherwork:amber_glass_desert"
                | "aetherwork:amber_dunes_coast"
                | "aetherwork:sunbaked_desert"
                | "aetherwork:red_rock_mesa"
                | "aetherwork:terracotta_mesas"
                | "aetherwork:obsidian_wastes"
                | "aetherwork:fulgurite_glass_dunes"
        ) {
            eligible.push(SurrealSurfaceKind::FulguriteRibbonArch);
        }
        if matches!(
            bid,
            "aetherwork:petrified_scrub"
                | "aetherwork:ochre_badlands"
                | "aetherwork:sunbaked_savanna"
                | "aetherwork:highland_moor"
                | "aetherwork:chaparral_savanna"
                | "aetherwork:petrified_titan_graveyard"
        ) {
            eligible.push(SurrealSurfaceKind::PetrifiedSpiral);
        }
        if matches!(
            bid,
            "aetherwork:liana_ravines"
                | "aetherwork:lumina_spore_jungle"
                | "aetherwork:mystic_grove"
                | "aetherwork:fern_canopy_basin"
                | "aetherwork:bamboo_jungle"
                | "aetherwork:emerald_bamboo_hills"
                | "aetherwork:redwood_forest"
                | "aetherwork:cherry_blossom_grove"
                | "aetherwork:sky_drift_highlands"
                | "aetherwork:eldertree_canopy"
                | "aetherwork:banyan_tangle"
                | "aetherwork:jade_waterfall_terraces"
                | "aetherwork:fungal_mycelium_grove"
                | "aetherwork:aether_blossom_meadow"
        ) {
            eligible.push(SurrealSurfaceKind::CanopyBridge);
        }
        if matches!(
            bid,
            "aetherwork:sky_drift_highlands"
                | "aetherwork:aether_blossom_meadow"
                | "aetherwork:aurora_snowfields"
                | "aetherwork:crystalline_snow_plains"
                | "aetherwork:mirrored_salt_terraces"
                | "aetherwork:aether_mist_archipelago"
                | "aetherwork:lavender_steppe"
                | "aetherwork:amber_glass_desert"
        ) {
            eligible.push(SurrealSurfaceKind::CrystalResonanceSanctum);
        }
        if matches!(
            bid,
            "aetherwork:aether_blossom_meadow"
                | "aetherwork:sky_drift_highlands"
                | "aetherwork:lavender_steppe"
                | "aetherwork:sunbaked_desert"
                | "aetherwork:amber_glass_desert"
                | "aetherwork:mirrored_salt_terraces"
                | "aetherwork:aurora_snowfields"
                | "aetherwork:highland_moor"
                | "aetherwork:ochre_badlands"
                | "aetherwork:emerald_meadow"
                | "aetherwork:birch_woods"
                | "aetherwork:autumn_taiga"
                | "aetherwork:mystic_grove"
        ) {
            eligible.push(SurrealSurfaceKind::AncientAetherRing);
        }
        // Scattered Precursor ruins across normal wilds so remnants appear worldwide.
        if dist_sq >= 110 * 110 && hash_3d(world_seed ^ 0xA9C0_5101, rx, 9, rz) < 0.18 {
            match (rx.wrapping_mul(7) ^ rz.wrapping_mul(11)).rem_euclid(4) {
                0 => eligible.push(SurrealSurfaceKind::PrecursorCityRuins),
                1 => eligible.push(SurrealSurfaceKind::PrecursorArcologyTower),
                2 => eligible.push(SurrealSurfaceKind::PrecursorTransitViaduct),
                _ => eligible.push(SurrealSurfaceKind::PrecursorRelayArray),
            }
        }
    } // end non-precursor biome branch
    if eligible.is_empty() {
        // Rare surreal highland fallback keeps open temperate/snowy vistas distinctive.
        if hash_3d(world_seed ^ 0x5091_EA04, rx, 4, rz) < 0.34 {
            let pick = ((rx.wrapping_mul(3) ^ rz.wrapping_mul(5)).rem_euclid(12)) as usize;
            let all = [
                SurrealSurfaceKind::AeolianWindArch,
                SurrealSurfaceKind::TravertineTerrace,
                SurrealSurfaceKind::BasaltOrganForest,
                SurrealSurfaceKind::FulguriteRibbonArch,
                SurrealSurfaceKind::PetrifiedSpiral,
                SurrealSurfaceKind::CanopyBridge,
                SurrealSurfaceKind::CrystalResonanceSanctum,
                SurrealSurfaceKind::AncientAetherRing,
                SurrealSurfaceKind::PrecursorCityRuins,
                SurrealSurfaceKind::PrecursorArcologyTower,
                SurrealSurfaceKind::PrecursorTransitViaduct,
                SurrealSurfaceKind::PrecursorRelayArray,
            ];
            let chosen = all[pick];
            if chosen == SurrealSurfaceKind::TravertineTerrace && dist_sq < 128 * 128 {
                eligible.push(SurrealSurfaceKind::AeolianWindArch);
            } else {
                eligible.push(chosen);
            }
        } else {
            return Vec::new();
        }
    }

    let base_y = crate::world::sample_surface_column_with_biomes_and_ceiling(
        world_seed, ceiling, cx, cz, biomes,
    )
    .0;
    if base_y < sea_level + 2 || base_y >= (CHUNK_SIZE_Y as i32) - 40 {
        return Vec::new();
    }

    let k_idx = (hash_3d(world_seed ^ 0x5091_EA05, rx, 5, rz) * (eligible.len() as f32))
        .floor()
        .clamp(0.0, (eligible.len() - 1) as f32) as usize;
    let kind = eligible[k_idx];
    let angle = hash_3d(world_seed ^ 0x5091_EA06, rx, 6, rz) * std::f32::consts::TAU;
    let (span, arch_h, tiers) = match kind {
        SurrealSurfaceKind::AeolianWindArch => (
            if small_world {
                22
            } else {
                24 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 16.0) as i32
            },
            if small_world {
                12
            } else {
                14 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 12.0) as i32
            },
            0,
        ),
        SurrealSurfaceKind::TravertineTerrace => (
            18,
            4,
            if bid == "aetherwork:mirrored_salt_terraces" && !small_world {
                5 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 2.99) as usize
            } else {
                3 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 2.99) as usize
            },
        ),
        SurrealSurfaceKind::BasaltOrganForest => (
            16,
            if small_world {
                14
            } else {
                16 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 10.0) as i32
            },
            10 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 6.99) as usize,
        ),
        SurrealSurfaceKind::FulguriteRibbonArch => (
            if small_world {
                18
            } else {
                18 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 14.0) as i32
            },
            if small_world {
                11
            } else {
                12 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 10.0) as i32
            },
            0,
        ),
        SurrealSurfaceKind::PetrifiedSpiral => (
            if small_world {
                9
            } else {
                9 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 6.0) as i32
            },
            if small_world {
                14
            } else {
                14 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 10.0) as i32
            },
            0,
        ),
        SurrealSurfaceKind::CanopyBridge => (
            if small_world {
                22
            } else {
                22 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 16.0) as i32
            },
            if small_world {
                9
            } else {
                10 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 8.0) as i32
            },
            0,
        ),
        SurrealSurfaceKind::CrystalResonanceSanctum => (
            if small_world {
                14
            } else {
                16 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 8.0) as i32
            },
            if small_world {
                14
            } else {
                16 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 10.0) as i32
            },
            (hash_3d(world_seed ^ 0x5091_EA07, rx, 11, rz) * 3.0) as usize,
        ),
        SurrealSurfaceKind::AncientAetherRing => (
            if small_world {
                20
            } else {
                24 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 10.0) as i32
            },
            if small_world {
                12
            } else {
                14 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 6.0) as i32
            },
            (hash_3d(world_seed ^ 0x5091_EA07, rx, 12, rz) * 3.0) as usize,
        ),
        SurrealSurfaceKind::PrecursorCityRuins => (
            if small_world {
                34
            } else {
                38 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 8.0) as i32
            },
            if small_world {
                14
            } else {
                18 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 8.0) as i32
            },
            (hash_3d(world_seed ^ 0x5091_EA07, rx, 13, rz) * 4.0) as usize,
        ),
        SurrealSurfaceKind::PrecursorArcologyTower => (
            if small_world {
                20
            } else {
                22 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 6.0) as i32
            },
            if small_world {
                18
            } else {
                26 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 16.0) as i32
            },
            (hash_3d(world_seed ^ 0x5091_EA07, rx, 14, rz) * 4.0) as usize,
        ),
        SurrealSurfaceKind::PrecursorTransitViaduct => (
            if small_world {
                34
            } else {
                42 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 14.0) as i32
            },
            if small_world {
                10
            } else {
                12 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 5.0) as i32
            },
            (hash_3d(world_seed ^ 0x5091_EA07, rx, 15, rz) * 2.0) as usize,
        ),
        SurrealSurfaceKind::PrecursorRelayArray => (
            if small_world {
                20
            } else {
                22 + (hash_3d(world_seed ^ 0x5091_EA07, rx, 7, rz) * 6.0) as i32
            },
            if small_world {
                18
            } else {
                22 + (hash_3d(world_seed ^ 0x5091_EA08, rx, 8, rz) * 10.0) as i32
            },
            (hash_3d(world_seed ^ 0x5091_EA07, rx, 16, rz) * 4.0) as usize,
        ),
    };
    let pad = if kind == SurrealSurfaceKind::TravertineTerrace {
        28
    } else {
        (span / 2) + 10
    };
    vec![SurrealSurfaceSpec {
        kind,
        cx,
        cz,
        base_y,
        span,
        arch_h,
        angle,
        tiers,
        use_redwood: bid.contains("redwood"),
        min_x: cx - pad,
        max_x: cx + pad,
        min_z: cz - pad,
        max_z: cz + pad,
    }]
}

fn get_cached_region_surreal_surface(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
    biomes: &[BiomeDefPack],
) -> Arc<Vec<SurrealSurfaceSpec>> {
    let key = (world_seed, world_ceiling, rx, rz);
    SURREAL_SURFACE_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = Arc::new(generate_region_surreal_surface(
            world_seed,
            world_ceiling,
            rx,
            rz,
            biomes,
        ));
        cell.borrow_mut().insert(key, Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_surreal_surface(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
    biomes: &[BiomeDefPack],
) -> Vec<SurrealSurfaceSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let rx0 = base_wx.div_euclid(SURREAL_SURFACE_REGION_SIZE);
    let rz0 = base_wz.div_euclid(SURREAL_SURFACE_REGION_SIZE);
    let mut out = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_surreal_surface(world_seed, world_ceiling, rx, rz, biomes);
            for s in list.iter() {
                if s.max_x >= base_wx
                    && s.min_x <= max_wx
                    && s.max_z >= base_wz
                    && s.min_z <= max_wz
                {
                    out.push(s.clone());
                }
            }
        }
    }
    out
}

/// Returns the lowest top-surface Y of any procedural floating overhang (Sky Isle or
/// floating Surreal Surface Arch/Bridge/Spiral) overlapping chunk `(cx, cz)`, or `None`
/// when no procedural floating overhang intersects the chunk.
pub fn chunk_floating_overhang_min_y(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
    biomes: &[BiomeDefPack],
) -> Option<i32> {
    if world_ceiling == 0 {
        return None;
    }
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let mut min_y: Option<i32> = None;

    let rx0 = base_wx.div_euclid(SKY_ISLE_REGION_SIZE);
    let rz0 = base_wz.div_euclid(SKY_ISLE_REGION_SIZE);
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_sky_isles(world_seed, world_ceiling, rx, rz);
            for isle in list.iter() {
                if isle.max_x >= base_wx
                    && isle.min_x <= max_wx
                    && isle.max_z >= base_wz
                    && isle.min_z <= max_wz
                {
                    let y = (isle.top_y - isle.bottom_depth).max(8);
                    min_y = Some(min_y.map_or(y, |cur| cur.min(y)));
                }
            }
        }
    }

    let srx0 = base_wx.div_euclid(SURREAL_SURFACE_REGION_SIZE);
    let srz0 = base_wz.div_euclid(SURREAL_SURFACE_REGION_SIZE);
    for rz in (srz0 - 1)..=(srz0 + 1) {
        for rx in (srx0 - 1)..=(srx0 + 1) {
            let list = get_cached_region_surreal_surface(world_seed, world_ceiling, rx, rz, biomes);
            for s in list.iter() {
                if s.max_x >= base_wx
                    && s.min_x <= max_wx
                    && s.max_z >= base_wz
                    && s.min_z <= max_wz
                    && matches!(
                        s.kind,
                        SurrealSurfaceKind::AeolianWindArch
                            | SurrealSurfaceKind::FulguriteRibbonArch
                            | SurrealSurfaceKind::CanopyBridge
                            | SurrealSurfaceKind::PetrifiedSpiral
                    )
                {
                    let y = s.base_y + 3;
                    min_y = Some(min_y.map_or(y, |cur| cur.min(y)));
                }
            }
        }
    }

    min_y
}

/// Returns lightweight LOD summaries of all surreal surface landmarks overlapping `[min_wx..=max_wx, min_wz..=max_wz]`.
pub fn collect_surreal_surface_for_bounds(
    world_seed: u64,
    world_ceiling: u32,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
    biomes: &[BiomeDefPack],
    _rivers: &[RiverSegment],
) -> Vec<SurrealSurfaceLodSummary> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let rx0 = min_wx.div_euclid(SURREAL_SURFACE_REGION_SIZE) - 1;
    let rx1 = max_wx.div_euclid(SURREAL_SURFACE_REGION_SIZE) + 1;
    let rz0 = min_wz.div_euclid(SURREAL_SURFACE_REGION_SIZE) - 1;
    let rz1 = max_wz.div_euclid(SURREAL_SURFACE_REGION_SIZE) + 1;
    let mut out = Vec::new();
    for rz in rz0..=rz1 {
        for rx in rx0..=rx1 {
            let list = get_cached_region_surreal_surface(world_seed, world_ceiling, rx, rz, biomes);
            for s in list.iter() {
                if s.max_x >= min_wx && s.min_x <= max_wx && s.max_z >= min_wz && s.min_z <= max_wz
                {
                    let (primary_block, accent_block, kind) = match s.kind {
                        SurrealSurfaceKind::AeolianWindArch => (
                            BLOCK_SANDSTONE_CARVED,
                            BLOCK_AMBER_RESIN,
                            SurrealSurfaceLodKind::Arch,
                        ),
                        SurrealSurfaceKind::TravertineTerrace => (
                            BLOCK_SALT_CRYSTAL,
                            BLOCK_WATER,
                            SurrealSurfaceLodKind::Terrace,
                        ),
                        SurrealSurfaceKind::BasaltOrganForest => (
                            BLOCK_VOLCANIC_BASALT,
                            BLOCK_SALT_CRYSTAL,
                            SurrealSurfaceLodKind::OrganForest,
                        ),
                        SurrealSurfaceKind::FulguriteRibbonArch => (
                            BLOCK_OBSIDIAN_GLASS,
                            BLOCK_AMBER_RESIN,
                            SurrealSurfaceLodKind::RibbonArch,
                        ),
                        SurrealSurfaceKind::PetrifiedSpiral => (
                            BLOCK_DRIPSTONE,
                            BLOCK_AMBER_RESIN,
                            SurrealSurfaceLodKind::Spiral,
                        ),
                        SurrealSurfaceKind::CanopyBridge => (
                            if s.use_redwood {
                                BLOCK_REDWOOD_LOG
                            } else {
                                BLOCK_TIMBER_LOG
                            },
                            BLOCK_CAVERN_MOSS,
                            SurrealSurfaceLodKind::CanopyBridge,
                        ),
                        SurrealSurfaceKind::CrystalResonanceSanctum => (
                            match s.tiers % 3 {
                                0 => BLOCK_VOID_AETHER_CRYSTAL,
                                1 => BLOCK_SOLAR_AETHER_CRYSTAL,
                                _ => BLOCK_AETHER_CRYSTAL,
                            },
                            BLOCK_AETHER_CRYSTAL,
                            SurrealSurfaceLodKind::CrystalSanctum,
                        ),
                        SurrealSurfaceKind::AncientAetherRing => (
                            BLOCK_SANDSTONE_CARVED,
                            BLOCK_SOLAR_AETHER_CRYSTAL,
                            SurrealSurfaceLodKind::AncientRing,
                        ),
                        SurrealSurfaceKind::PrecursorCityRuins => (
                            BLOCK_FERROCRETE,
                            BLOCK_SURGE_CONDUIT,
                            SurrealSurfaceLodKind::PrecursorCity,
                        ),
                        SurrealSurfaceKind::PrecursorArcologyTower => (
                            BLOCK_FERROCRETE,
                            BLOCK_SURGE_CONDUIT,
                            SurrealSurfaceLodKind::PrecursorTower,
                        ),
                        SurrealSurfaceKind::PrecursorTransitViaduct => (
                            BLOCK_FERROCRETE,
                            BLOCK_SURGE_CONDUIT,
                            SurrealSurfaceLodKind::PrecursorViaduct,
                        ),
                        SurrealSurfaceKind::PrecursorRelayArray => (
                            BLOCK_PRECURSOR_ALLOY,
                            BLOCK_SOLAR_AETHER_CRYSTAL,
                            SurrealSurfaceLodKind::PrecursorRelay,
                        ),
                    };
                    let half_span = (s.span as f32) * 0.5;
                    out.push(SurrealSurfaceLodSummary {
                        cx: s.cx,
                        cz: s.cz,
                        base_y: s.base_y,
                        top_y: s.base_y + s.arch_h,
                        half_span,
                        angle: s.angle,
                        tiers: s.tiers as u8,
                        primary_block,
                        accent_block,
                        kind,
                    });
                }
            }
        }
    }
    out
}

fn stamp_surreal_surface_landmark(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    s: &SurrealSurfaceSpec,
) {
    let dir_x = s.angle.cos();
    let dir_z = s.angle.sin();
    let perp_x = -dir_z;
    let perp_z = dir_x;

    let ground_anchor_col = |chunk: &mut VoxelChunk, wx: i32, wz: i32, top_y: i32, bid: u16| {
        let local_g = sample_raw_continental_height_with_ceiling(world_seed, world_ceiling, wx, wz)
            .min(s.base_y + 3);
        let mut lo = (local_g - 2).max(2).min(top_y - 1);
        // Extend downward through carved valleys/rivers until meeting solid terrain in-chunk.
        let floor_cap = (lo - 24).max(2);
        while lo > floor_cap {
            match get_if_in_chunk(chunk, wx, lo, wz) {
                Some(cur) if !is_block_collidable(cur) => lo -= 1,
                _ => break,
            }
        }
        for wy in lo..=top_y {
            set_if_in_chunk(chunk, wx, wy, wz, bid, false);
        }
    };

    match s.kind {
        SurrealSurfaceKind::AeolianWindArch => {
            let steps = s.span * 2;
            let half = (s.span as f32) * 0.5;
            for i in 0..=steps {
                let u = (i as f32) / (steps as f32) * 2.0 - 1.0;
                let arch_y = s.base_y + ((1.0 - u * u).max(0.0) * s.arch_h as f32).round() as i32;
                let sx = s.cx as f32 + dir_x * u * half;
                let sz = s.cz as f32 + dir_z * u * half;
                let is_pier = u.abs() > 0.80;
                for ac in -2..=2_i32 {
                    let wx = (sx + perp_x * ac as f32).round() as i32;
                    let wz = (sz + perp_z * ac as f32).round() as i32;
                    if is_pier {
                        ground_anchor_col(chunk, wx, wz, arch_y + 1, BLOCK_SANDSTONE_CARVED);
                    } else {
                        for dy in -1..=1_i32 {
                            let bid = if ac == 0 && dy == 0 {
                                BLOCK_AETHER_GLASS
                            } else if dy == -1 {
                                BLOCK_DRIPSTONE
                            } else {
                                BLOCK_SANDSTONE_CARVED
                            };
                            set_if_in_chunk(chunk, wx, arch_y + dy, wz, bid, false);
                        }
                        if ac == 0 && hash_2d(world_seed ^ 0xAE01_11A4, wx, wz) > 0.78 {
                            stamp_hanging_curtain(chunk, wx, arch_y - 1, wz, 2, BLOCK_STALACTITE);
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::TravertineTerrace => {
            let tiers = s.tiers.clamp(3, 5);
            // Stamp bottom-up so higher tiers seal their own floors/rims after lower-tier air clears.
            for ti in (0..tiers).rev() {
                let offset = (ti as f32 - (tiers - 1) as f32 * 0.5) * 6.0;
                let tcx = s.cx + (dir_x * offset).round() as i32;
                let tcz = s.cz + (dir_z * offset).round() as i32;
                let tier_y = (s.base_y + 2 - ti as i32).max(4);
                let pool_r = 5.0 + (tiers - ti) as f32 * 1.1;
                let rim_r = pool_r + 1.6;
                let ri = rim_r.ceil() as i32 + 1;
                for dz in -ri..=ri {
                    for dx in -ri..=ri {
                        let wx = tcx + dx;
                        let wz = tcz + dz;
                        let d = (dx as f32).hypot(dz as f32);
                        if d > rim_r {
                            continue;
                        }
                        // Solid foundation beneath the terrace down to local terrain.
                        ground_anchor_col(chunk, wx, wz, tier_y - 1, BLOCK_SALT_CRYSTAL);
                        if d <= pool_r {
                            set_if_in_chunk(chunk, wx, tier_y, wz, BLOCK_WATER, false);
                            for ay in (tier_y + 1)..=(tier_y + 3) {
                                set_if_in_chunk(chunk, wx, ay, wz, BLOCK_AIR, false);
                            }
                        } else {
                            let rim_b = if (wx + wz).rem_euclid(4) == 0 {
                                BLOCK_DRIPSTONE
                            } else {
                                BLOCK_SALT_CRYSTAL
                            };
                            set_if_in_chunk(chunk, wx, tier_y, wz, rim_b, false);
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::BasaltOrganForest => {
            let count = s.tiers.clamp(10, 16);
            for ci in 0..count {
                let ang = (ci as f32) * 2.399_963
                    + hash_2d(world_seed ^ 0xBA5A_1701, s.cx + ci as i32, s.cz) * 0.4;
                let dist = 1.5 + ((ci as f32) / (count as f32)) * 9.5;
                let px = s.cx + (ang.cos() * dist).round() as i32;
                let pz = s.cz + (ang.sin() * dist).round() as i32;
                let h = 10
                    + ((1.0 - (dist / 12.0).clamp(0.0, 0.85)) * s.arch_h as f32).round() as i32
                    + (hash_2d(world_seed ^ 0xBA5A_1702, px, pz) * 5.0) as i32;
                let col_r: i32 = if ci < 4 { 2 } else { 1 };
                for dz in -col_r..=col_r {
                    for dx in -col_r..=col_r {
                        if col_r == 2 && dx.abs() == 2 && dz.abs() == 2 {
                            continue;
                        }
                        let wx = px + dx;
                        let wz = pz + dz;
                        ground_anchor_col(chunk, wx, wz, s.base_y + h - 1, BLOCK_VOLCANIC_BASALT);
                        let cap_b = if dx == 0 && dz == 0 && ci % 3 == 0 {
                            if ci % 2 == 0 {
                                BLOCK_AETHER_CRYSTAL_SPIRE
                            } else {
                                BLOCK_VOID_AETHER_CRYSTAL
                            }
                        } else if dx == 0 && dz == 0 && ci % 5 == 0 {
                            BLOCK_MAGMA_CRUST
                        } else {
                            BLOCK_OBSIDIAN_GLASS
                        };
                        set_if_in_chunk(chunk, wx, s.base_y + h, wz, cap_b, false);
                        if cap_b == BLOCK_VOID_AETHER_CRYSTAL {
                            set_if_in_chunk(
                                chunk,
                                wx,
                                s.base_y + h + 1,
                                wz,
                                BLOCK_AETHER_CRYSTAL_SPIRE,
                                true,
                            );
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::FulguriteRibbonArch => {
            let steps = s.span * 2;
            let half = (s.span as f32) * 0.5;
            for i in 0..=steps {
                let t = (i as f32) / (steps as f32);
                let u = t * 2.0 - 1.0;
                let twist = (t * std::f32::consts::TAU).sin() * 2.4;
                let arch_y = s.base_y + ((1.0 - u * u).max(0.0) * s.arch_h as f32).round() as i32;
                let sx = s.cx as f32 + dir_x * u * half + perp_x * twist;
                let sz = s.cz as f32 + dir_z * u * half + perp_z * twist;
                let is_pier = u.abs() > 0.80;
                for ac in -1..=1_i32 {
                    let wx = (sx + perp_x * ac as f32).round() as i32;
                    let wz = (sz + perp_z * ac as f32).round() as i32;
                    if is_pier {
                        ground_anchor_col(chunk, wx, wz, arch_y + 1, BLOCK_OBSIDIAN_GLASS);
                    } else {
                        for dy in 0..=1_i32 {
                            let bid = if ac == 0 && dy == 1 {
                                BLOCK_AMBER_RESIN
                            } else if (i + ac).rem_euclid(3) == 0 {
                                BLOCK_AETHER_GLASS
                            } else {
                                BLOCK_OBSIDIAN_GLASS
                            };
                            set_if_in_chunk(chunk, wx, arch_y + dy, wz, bid, false);
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::PetrifiedSpiral => {
            let segs = 48usize;
            let max_r = s.span as f32;
            for i in 0..=segs {
                let t = (i as f32) / (segs as f32);
                let theta = -0.35 + t * std::f32::consts::PI * 1.75;
                let r = max_r * (1.0 - t * 0.62);
                let px = s.cx as f32 + dir_x * (theta.cos() * r);
                let pz = s.cz as f32 + dir_z * (theta.cos() * r);
                let py = s.base_y
                    + (s.arch_h as f32 * (0.15 + 0.85 * theta.sin().max(0.0))).round() as i32;
                let thick = if t < 0.25 { 2 } else { 1 };
                for ac in -thick..=thick {
                    let wx = (px + perp_x * ac as f32).round() as i32;
                    let wz = (pz + perp_z * ac as f32).round() as i32;
                    if i < 6 {
                        ground_anchor_col(chunk, wx, wz, py, BLOCK_DRIPSTONE);
                    } else {
                        for dy in 0..=1_i32 {
                            let bid = if ac == 0 && dy == 1 && i % 4 == 0 {
                                BLOCK_AMBER_RESIN
                            } else if (i + dy as usize) % 2 == 0 {
                                BLOCK_SANDSTONE_CARVED
                            } else {
                                BLOCK_DRIPSTONE
                            };
                            set_if_in_chunk(chunk, wx, py + dy, wz, bid, false);
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::CanopyBridge => {
            let log_b = if s.use_redwood {
                BLOCK_REDWOOD_LOG
            } else {
                BLOCK_TIMBER_LOG
            };
            let steps = s.span * 2;
            let half = (s.span as f32) * 0.5;
            let mut prev_y = s.base_y;
            for i in 0..=steps {
                let u = (i as f32) / (steps as f32) * 2.0 - 1.0;
                let raw_y = s.base_y + ((1.0 - u * u).max(0.0) * s.arch_h as f32).round() as i32;
                let arch_y = prev_y + (raw_y - prev_y).clamp(-1, 1);
                prev_y = arch_y;
                let sx = s.cx as f32 + dir_x * u * half;
                let sz = s.cz as f32 + dir_z * u * half;
                let is_pier = u.abs() > 0.78;
                for ac in -1..=1_i32 {
                    let wx = (sx + perp_x * ac as f32).round() as i32;
                    let wz = (sz + perp_z * ac as f32).round() as i32;
                    if is_pier {
                        ground_anchor_col(chunk, wx, wz, arch_y, log_b);
                    } else {
                        // 2-block-thick continuous wood arch ensures every log voxel stays supported.
                        set_if_in_chunk(chunk, wx, arch_y - 1, wz, log_b, false);
                        set_if_in_chunk(chunk, wx, arch_y, wz, log_b, false);
                        if ac == 0 && (i % 5 == 0) {
                            let cb = if i % 10 == 0 {
                                BLOCK_AETHER_CRYSTAL_SPIRE
                            } else {
                                BLOCK_AETHER_CRYSTAL_CLUSTER
                            };
                            set_if_in_chunk(chunk, wx, arch_y + 1, wz, cb, true);
                        } else if ac == 0 && (i % 2 == 0) {
                            set_if_in_chunk(chunk, wx, arch_y + 1, wz, BLOCK_CAVERN_MOSS, true);
                        }
                        if hash_2d(world_seed ^ 0xCA40_9B1D, wx, wz) > 0.70 {
                            let v_len =
                                2 + (hash_2d(world_seed ^ 0xCA40_9B1E, wx, wz) * 5.0) as i32;
                            let v_bid = match (wx.wrapping_add(wz)).rem_euclid(3) {
                                0 => BLOCK_SKY_BLOSSOM_VINE,
                                1 => BLOCK_DRIFT_ROOT,
                                _ => BLOCK_GLOW_VINE,
                            };
                            stamp_hanging_curtain(chunk, wx, arch_y - 1, wz, v_len, v_bid);
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::CrystalResonanceSanctum => {
            match s.tiers % 3 {
                0 => {
                    // Style 0: Radiating Crystal Star-Burst
                    let h = s.arch_h.max(12);
                    for wy in (s.base_y - 2)..=(s.base_y + h) {
                        let lean_x =
                            (((wy - s.base_y) as f32 / h as f32) * 2.5 * dir_x).round() as i32;
                        let lean_z =
                            (((wy - s.base_y) as f32 / h as f32) * 2.5 * dir_z).round() as i32;
                        let core_b = if (wy - s.base_y) % 3 == 0 {
                            BLOCK_VOID_AETHER_CRYSTAL
                        } else {
                            BLOCK_AETHER_CRYSTAL
                        };
                        let r = if wy <= s.base_y + 4 { 1 } else { 0 };
                        for dz in -r..=r {
                            for dx in -r..=r {
                                set_if_in_chunk(
                                    chunk,
                                    s.cx + lean_x + dx,
                                    wy,
                                    s.cz + lean_z + dz,
                                    core_b,
                                    false,
                                );
                            }
                        }
                    }
                    let tip_x = s.cx + (2.5 * dir_x).round() as i32;
                    let tip_z = s.cz + (2.5 * dir_z).round() as i32;
                    for st in 1..=3_i32 {
                        set_if_in_chunk(
                            chunk,
                            tip_x,
                            s.base_y + h + st,
                            tip_z,
                            BLOCK_AETHER_CRYSTAL_SPIRE,
                            true,
                        );
                    }
                    for si in 0..5_i32 {
                        let ang = s.angle + (si as f32) * (std::f32::consts::TAU / 5.0);
                        let shard_h = 6 + (si % 3) * 2;
                        for step in 0..=shard_h {
                            let sx = s.cx + (ang.cos() * (2.5 + step as f32 * 0.65)).round() as i32;
                            let sz = s.cz + (ang.sin() * (2.5 + step as f32 * 0.65)).round() as i32;
                            let sy = s.base_y + step;
                            if step == 0 {
                                ground_anchor_col(chunk, sx, sz, sy, BLOCK_STORM_SLATE);
                            }
                            let b = if step >= shard_h - 1 {
                                BLOCK_AETHER_CRYSTAL_SPIRE
                            } else if si % 2 == 0 {
                                BLOCK_AETHER_CRYSTAL
                            } else {
                                BLOCK_VOID_AETHER_CRYSTAL
                            };
                            set_if_in_chunk(chunk, sx, sy, sz, b, false);
                        }
                        let rx = s.cx + (ang.cos() * 4.5).round() as i32;
                        let rz = s.cz + (ang.sin() * 4.5).round() as i32;
                        set_if_in_chunk(
                            chunk,
                            rx,
                            s.base_y + 1,
                            rz,
                            BLOCK_AETHER_CRYSTAL_CLUSTER,
                            true,
                        );
                    }
                }
                1 => {
                    // Style 1: Solarpunk Crystal Resonance Ring
                    let rad = (s.span as f32 * 0.36).clamp(5.0, 8.0);
                    let ri = rad.ceil() as i32;
                    for dz in -ri..=ri {
                        for dx in -ri..=ri {
                            let d = (dx as f32).hypot(dz as f32);
                            if d <= rad - 1.2 {
                                ground_anchor_col(
                                    chunk,
                                    s.cx + dx,
                                    s.cz + dz,
                                    s.base_y,
                                    BLOCK_CAVERN_MOSS,
                                );
                                if d <= 2.4 && (dx + dz).rem_euclid(3) == 0 {
                                    set_if_in_chunk(
                                        chunk,
                                        s.cx + dx,
                                        s.base_y + 1,
                                        s.cz + dz,
                                        BLOCK_AETHER_CRYSTAL_CLUSTER,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                    // Floating Solar-Aether octahedron core
                    let core_y = s.base_y + 6;
                    for dy in -2..=2_i32 {
                        let hr = 2 - dy.abs();
                        for dz in -hr..=hr {
                            for dx in -hr..=hr {
                                if dx.abs() + dz.abs() <= hr {
                                    let cb = if dy == 0 && dx == 0 && dz == 0 {
                                        BLOCK_SOLAR_AETHER_CRYSTAL
                                    } else {
                                        BLOCK_AETHER_CRYSTAL
                                    };
                                    set_if_in_chunk(
                                        chunk,
                                        s.cx + dx,
                                        core_y + dy,
                                        s.cz + dz,
                                        cb,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                    set_if_in_chunk(
                        chunk,
                        s.cx,
                        core_y + 3,
                        s.cz,
                        BLOCK_AETHER_CRYSTAL_SPIRE,
                        true,
                    );
                    set_if_in_chunk(
                        chunk,
                        s.cx,
                        core_y - 3,
                        s.cz,
                        BLOCK_AETHER_CRYSTAL_SPIRE,
                        true,
                    );
                    for pi in 0..6_i32 {
                        let ang = s.angle + (pi as f32) * (std::f32::consts::TAU / 6.0);
                        let px = s.cx + (ang.cos() * rad).round() as i32;
                        let pz = s.cz + (ang.sin() * rad).round() as i32;
                        let ph = 8 + (pi % 2) * 2;
                        ground_anchor_col(chunk, px, pz, s.base_y + ph - 1, BLOCK_BRASS_CASING);
                        set_if_in_chunk(chunk, px, s.base_y + ph - 2, pz, BLOCK_STORM_SLATE, false);
                        set_if_in_chunk(
                            chunk,
                            px,
                            s.base_y + ph,
                            pz,
                            BLOCK_SOLAR_AETHER_CRYSTAL,
                            false,
                        );
                        set_if_in_chunk(
                            chunk,
                            px,
                            s.base_y + ph + 1,
                            pz,
                            BLOCK_AETHER_CRYSTAL_SPIRE,
                            true,
                        );
                    }
                }
                _ => {
                    // Style 2: Shattered Geode Rib-Cage
                    let half = (s.span as f32 * 0.44).clamp(6.0, 9.0);
                    for rib in -1..=1_i32 {
                        let off = rib as f32 * 4.5;
                        for step in 0..=18_i32 {
                            let u = (step as f32 / 18.0) * 2.0 - 1.0;
                            if u.abs() < 0.16 && rib == 0 {
                                continue;
                            }
                            let wx = (s.cx as f32 + dir_x * off + perp_x * u * half).round() as i32;
                            let wz = (s.cz as f32 + dir_z * off + perp_z * u * half).round() as i32;
                            let wy = s.base_y
                                + ((1.0 - u * u).max(0.0).sqrt() * s.arch_h as f32 * 0.72).round()
                                    as i32;
                            if u.abs() > 0.85 {
                                ground_anchor_col(chunk, wx, wz, wy, BLOCK_OBSIDIAN_GLASS);
                            } else {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_OBSIDIAN_GLASS, false);
                                if step % 3 == 0 {
                                    set_if_in_chunk(
                                        chunk,
                                        wx,
                                        wy - 1,
                                        wz,
                                        BLOCK_AETHER_CRYSTAL_CLUSTER,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                    for gx in [-2_i32, 0, 2] {
                        for gz in [-2_i32, 0, 2] {
                            let wx = s.cx + gx;
                            let wz = s.cz + gz;
                            let h = 2
                                + ((gx.abs() + gz.abs()) == 0) as i32 * 3
                                + ((wx + wz).rem_euclid(2));
                            ground_anchor_col(chunk, wx, wz, s.base_y, BLOCK_VOID_AETHER_CRYSTAL);
                            for dy in 1..=h {
                                let b = if dy == h {
                                    BLOCK_AETHER_CRYSTAL_SPIRE
                                } else if (gx + gz).rem_euclid(2) == 0 {
                                    BLOCK_VOID_AETHER_CRYSTAL
                                } else {
                                    BLOCK_AETHER_CRYSTAL
                                };
                                set_if_in_chunk(chunk, wx, s.base_y + dy, wz, b, false);
                            }
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::AncientAetherRing => {
            let radius = ((s.span as f32) * 0.36).clamp(7.0, 11.5);
            match s.tiers % 3 {
                0 => {
                    // Style 0: Fallen Solar Orrery / Sundial Plinth
                    let pl_r = (radius * 0.92).ceil() as i32;
                    for dz in -pl_r..=pl_r {
                        for dx in -pl_r..=pl_r {
                            let d = (dx as f32).hypot(dz as f32);
                            if d <= radius * 0.90 {
                                let wx = s.cx + dx;
                                let wz = s.cz + dz;
                                let step_b = if d <= 2.4 {
                                    BLOCK_BRASS_CASING
                                } else if (wx + wz).rem_euclid(5) == 0 {
                                    BLOCK_CAVERN_MOSS
                                } else {
                                    BLOCK_STORM_SLATE
                                };
                                ground_anchor_col(
                                    chunk,
                                    wx,
                                    wz,
                                    s.base_y + if d <= 3.0 { 1 } else { 0 },
                                    step_b,
                                );
                            }
                        }
                    }
                    // Angled brass gnomon spire tipped with solar crystal
                    for step in 0..=8_i32 {
                        let gx = s.cx + (dir_x * (step as f32 * 0.45)).round() as i32;
                        let gz = s.cz + (dir_z * (step as f32 * 0.45)).round() as i32;
                        let gy = s.base_y + 2 + step;
                        let gb = if step == 8 {
                            BLOCK_SOLAR_AETHER_CRYSTAL
                        } else if step % 3 == 0 {
                            BLOCK_COPPER_COIL
                        } else {
                            BLOCK_BRASS_CASING
                        };
                        set_if_in_chunk(chunk, gx, gy, gz, gb, false);
                    }
                    let tip_x = s.cx + (dir_x * 3.6).round() as i32;
                    let tip_z = s.cz + (dir_z * 3.6).round() as i32;
                    set_if_in_chunk(
                        chunk,
                        tip_x,
                        s.base_y + 11,
                        tip_z,
                        BLOCK_AETHER_CRYSTAL_SPIRE,
                        true,
                    );
                    stamp_beveled_ancient_ring(
                        world_seed,
                        chunk,
                        s.cx,
                        s.base_y + (radius * 0.35).round() as i32,
                        s.cz,
                        radius,
                        1.45,
                        s.angle,
                        0.48,
                        s.base_y - 2,
                        None,
                        BLOCK_SANDSTONE_CARVED,
                        BLOCK_BRASS_CASING,
                        BLOCK_COPPER_COIL,
                        BLOCK_SOLAR_AETHER_CRYSTAL,
                        BLOCK_AETHER_CRYSTAL,
                        false,
                    );
                    // Hanging sky-blossom drapes beneath upper ring arc
                    for si in -2..=2_i32 {
                        let vx = s.cx + (dir_x * si as f32 * 2.1).round() as i32;
                        let vz = s.cz + (dir_z * si as f32 * 2.1).round() as i32;
                        let vy = s.base_y + (radius * 1.15).round() as i32;
                        stamp_hanging_curtain(
                            chunk,
                            vx,
                            vy,
                            vz,
                            3 + (si.abs() % 2),
                            BLOCK_SKY_BLOSSOM_VINE,
                        );
                    }
                }
                1 => {
                    // Style 1: Dormant Aether Waygate
                    let cy = s.base_y + radius.round() as i32 - 1;
                    stamp_beveled_ancient_ring(
                        world_seed,
                        chunk,
                        s.cx,
                        cy,
                        s.cz,
                        radius,
                        1.65,
                        s.angle,
                        0.0,
                        s.base_y - 2,
                        None,
                        BLOCK_SANDSTONE_CARVED,
                        BLOCK_BRASS_CASING,
                        BLOCK_COPPER_COIL,
                        BLOCK_AETHER_CRYSTAL,
                        BLOCK_VOID_AETHER_CRYSTAL,
                        false,
                    );
                    for sgn in [-1.0_f32, 1.0] {
                        let pcx = s.cx + (dir_x * radius * sgn).round() as i32;
                        let pcz = s.cz + (dir_z * radius * sgn).round() as i32;
                        for dz in -2..=2_i32 {
                            for dx in -2..=2_i32 {
                                if dx.abs() == 2 && dz.abs() == 2 {
                                    continue;
                                }
                                let bid = if dx.abs() <= 1 && dz.abs() <= 1 {
                                    BLOCK_STORM_SLATE
                                } else {
                                    BLOCK_BRASS_CASING
                                };
                                ground_anchor_col(chunk, pcx + dx, pcz + dz, s.base_y + 1, bid);
                            }
                        }
                        set_if_in_chunk(
                            chunk,
                            pcx,
                            s.base_y + 2,
                            pcz,
                            BLOCK_AETHER_CRYSTAL_CLUSTER,
                            true,
                        );
                    }
                }
                _ => {
                    // Style 2: Shattered Ley-Line Conduit Pair
                    let pair_r = (radius * 0.80).clamp(6.0, 9.0);
                    let off = 7.0_f32;
                    let c1x = s.cx - (perp_x * off).round() as i32;
                    let c1z = s.cz - (perp_z * off).round() as i32;
                    let c2x = s.cx + (perp_x * off).round() as i32;
                    let c2z = s.cz + (perp_z * off).round() as i32;
                    let cy = s.base_y + pair_r.round() as i32 - 2;
                    stamp_beveled_ancient_ring(
                        world_seed,
                        chunk,
                        c1x,
                        cy,
                        c1z,
                        pair_r,
                        1.45,
                        s.angle,
                        0.0,
                        s.base_y - 2,
                        None,
                        BLOCK_STORM_SLATE,
                        BLOCK_BRASS_CASING,
                        BLOCK_COPPER_COIL,
                        BLOCK_SOLAR_AETHER_CRYSTAL,
                        BLOCK_AETHER_CRYSTAL,
                        false,
                    );
                    stamp_beveled_ancient_ring(
                        world_seed,
                        chunk,
                        c2x,
                        cy - 1,
                        c2z,
                        pair_r,
                        1.45,
                        s.angle,
                        0.18,
                        s.base_y - 2,
                        Some((std::f32::consts::FRAC_PI_2, 0.36)),
                        BLOCK_STORM_SLATE,
                        BLOCK_BRASS_CASING,
                        BLOCK_COPPER_COIL,
                        BLOCK_SOLAR_AETHER_CRYSTAL,
                        BLOCK_VOID_AETHER_CRYSTAL,
                        false,
                    );
                    // Fallen debris & crystal shards beneath fractured conduit
                    for di in -2..=2_i32 {
                        let wx = c2x + (dir_x * di as f32 * 1.4).round() as i32;
                        let wz = c2z + (dir_z * di as f32 * 1.4).round() as i32;
                        ground_anchor_col(
                            chunk,
                            wx,
                            wz,
                            s.base_y + 1,
                            if di == 0 {
                                BLOCK_BRASS_CASING
                            } else {
                                BLOCK_SANDSTONE_CARVED
                            },
                        );
                        if di.abs() == 1 {
                            set_if_in_chunk(
                                chunk,
                                wx,
                                s.base_y + 2,
                                wz,
                                BLOCK_AETHER_CRYSTAL_SPIRE,
                                true,
                            );
                        }
                    }
                }
            }
        }
        SurrealSurfaceKind::PrecursorCityRuins => {
            // 90-degree cardinal city grid keeps walls, curtain windows, and boulevards razor-sharp.
            let rot = (s.cx ^ s.cz).rem_euclid(4);
            let to_w = |u: i32, v: i32| -> (i32, i32) {
                match rot {
                    0 => (s.cx + u, s.cz + v),
                    1 => (s.cx - v, s.cz + u),
                    2 => (s.cx - u, s.cz - v),
                    _ => (s.cx + v, s.cz - u),
                }
            };
            let half = (s.span / 2).clamp(14, 22);
            let by = s.base_y;

            // Grounded paved plaza + cross-boulevard (-2..=2) with mossy overgrowth pockets.
            for v in -half..=half {
                for u in -half..=half {
                    let on_road = u.abs() <= 2 || v.abs() <= 2;
                    let in_lot = u.abs() <= 14 && v.abs() <= 14;
                    if !on_road && !in_lot {
                        continue;
                    }
                    let (wx, wz) = to_w(u, v);
                    let w_noise = hash_2d(world_seed ^ 0xC171_1001, wx, wz);
                    let is_curb = (u.abs() == 3 && v.abs() > 2) || (v.abs() == 3 && u.abs() > 2);
                    let top_b = if on_road {
                        if u == 0 && v.rem_euclid(5) == 0 && w_noise > 0.35 {
                            BLOCK_SURGE_CONDUIT
                        } else if w_noise > 0.84 {
                            BLOCK_CAVERN_MOSS
                        } else {
                            BLOCK_PRECURSOR_PAVING
                        }
                    } else if is_curb {
                        BLOCK_FERROCRETE
                    } else if w_noise > 0.68 {
                        BLOCK_MEADOW_TURF
                    } else if w_noise > 0.44 {
                        BLOCK_PRECURSOR_PAVING
                    } else {
                        BLOCK_RICH_LOAM
                    };
                    ground_anchor_col(chunk, wx, wz, by, top_b);
                    if top_b == BLOCK_MEADOW_TURF && w_noise > 0.90 {
                        set_if_in_chunk(chunk, wx, by + 1, wz, BLOCK_FOREST_FERN, true);
                    }
                }
            }

            // Q1 (+u, +v): Overgrown 3-4 story Mid-Rise Civic/Residential Shell (4..=12, 4..=12)
            let stories_q1 = if s.arch_h >= 16 { 4 } else { 3 };
            let h_q1 = stories_q1 * 4;
            for v in 4..=12_i32 {
                for u in 4..=12_i32 {
                    let edge_u = u == 4 || u == 12;
                    let edge_v = v == 4 || v == 12;
                    let is_wall = edge_u || edge_v;
                    let is_col = (u == 4 || u == 8 || u == 12) && (v == 4 || v == 8 || v == 12);
                    let (wx, wz) = to_w(u, v);
                    let ruin_cut = h_q1 - ((u - 4 + 12 - v) / 4).max(0);
                    for wy in (by + 1)..=(by + ruin_cut) {
                        let dy = wy - by;
                        let is_floor = dy % 4 == 0;
                        let h = hash_3d(world_seed ^ 0xC171_2001, wx, wy, wz);
                        if is_col {
                            set_if_in_chunk(chunk, wx, wy, wz, BLOCK_PRECURSOR_ALLOY, false);
                        } else if is_floor {
                            let fb = if h > 0.80 && wy >= by + ruin_cut - 2 {
                                BLOCK_MEADOW_TURF
                            } else {
                                BLOCK_FERROCRETE
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, fb, false);
                            if fb == BLOCK_MEADOW_TURF && h > 0.90 {
                                set_if_in_chunk(
                                    chunk,
                                    wx,
                                    wy + 1,
                                    wz,
                                    BLOCK_WILDFLOWER_AETHER,
                                    true,
                                );
                            }
                        } else if is_wall {
                            if dy % 4 == 2 && !(u == 4 && (v == 7 || v == 9) && dy < 4) {
                                // Shattered curtain-wall window bays (40% knocked out for centuries of age).
                                if h > 0.42 {
                                    set_if_in_chunk(chunk, wx, wy, wz, BLOCK_ARCOLOGY_GLASS, false);
                                }
                            } else if !(u == 4 && (v == 7 || v == 9) && dy <= 3)
                                && (h > 0.14 || dy < 4)
                            {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_FERROCRETE, false);
                            }
                        }
                    }
                    if edge_u && hash_2d(world_seed ^ 0xC171_2005, wx, wz) > 0.72 {
                        let vb = if (u + v) & 1 == 0 {
                            BLOCK_DRIFT_ROOT
                        } else {
                            BLOCK_GLOW_VINE
                        };
                        stamp_hanging_curtain(
                            chunk,
                            wx,
                            by + ruin_cut - 1,
                            wz,
                            3 + ((u + v) & 3),
                            vb,
                        );
                    }
                }
            }

            // Q2 (-u, +v): Collapsed Solarium / Atrium Arcade (-12..=-4, 4..=10)
            for v in 4..=10_i32 {
                for u in -12..=-4_i32 {
                    let (wx, wz) = to_w(u, v);
                    let arch_t = ((v - 7) as f32) / 3.0;
                    let roof_y =
                        by + 4 + ((1.0 - arch_t * arch_t).max(0.0).sqrt() * 3.0).round() as i32;
                    let is_rib = u == -12 || u == -8 || u == -4;
                    let is_side = v == 4 || v == 10;
                    if is_side {
                        for wy in (by + 1)..=(by + 4) {
                            let h = hash_3d(world_seed ^ 0xC171_3001, wx, wy, wz);
                            let bb = if is_rib {
                                BLOCK_PRECURSOR_ALLOY
                            } else if wy == by + 2 && h > 0.35 {
                                BLOCK_ARCOLOGY_GLASS
                            } else if wy == by + 1 || wy == by + 4 {
                                BLOCK_FERROCRETE
                            } else {
                                continue;
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bb, false);
                        }
                    }
                    if is_rib {
                        set_if_in_chunk(chunk, wx, roof_y, wz, BLOCK_PRECURSOR_ALLOY, false);
                    } else if hash_2d(world_seed ^ 0xC171_3002, wx, wz) > 0.45 {
                        set_if_in_chunk(chunk, wx, roof_y, wz, BLOCK_ARCOLOGY_GLASS, false);
                    }
                    if u == -12 && v == 7 {
                        for wy in (by + 1)..=(by + 3) {
                            set_if_in_chunk(chunk, wx, wy, wz, BLOCK_SURGE_CONDUIT, false);
                        }
                    } else if !is_side && hash_2d(world_seed ^ 0xC171_3003, wx, wz) > 0.78 {
                        set_if_in_chunk(chunk, wx, by + 1, wz, BLOCK_WILDFLOWER_LAVENDER, true);
                    }
                }
            }

            // Q3 (-u, -v): Ruined Sub-Station & Surge Scar (-11..=-5, -11..=-5)
            for v in -11..=-5_i32 {
                for u in -11..=-5_i32 {
                    let (wx, wz) = to_w(u, v);
                    let edge = u == -11 || u == -5 || v == -11 || v == -5;
                    let corner = (u == -11 || u == -5) && (v == -11 || v == -5);
                    if edge {
                        for wy in (by + 1)..=(by + 6) {
                            if u == -5 && (-9..=-7).contains(&v) && wy <= by + 3 {
                                continue;
                            }
                            if corner {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_PRECURSOR_ALLOY, false);
                            } else if wy == by + 3 && (u == -8 || v == -8) {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_SURGE_CONDUIT, false);
                            } else {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_FERROCRETE, false);
                            }
                        }
                    }
                    if hash_2d(world_seed ^ 0xC171_4001, wx, wz) > 0.25 {
                        set_if_in_chunk(chunk, wx, by + 7, wz, BLOCK_FERROCRETE, false);
                    }
                }
            }
            // Crystal Surge scar piercing the substation wall.
            for (su, sv, sh) in [(-10, -10, 4), (-9, -10, 3), (-10, -9, 2), (-8, -8, 4)] {
                let (wx, wz) = to_w(su, sv);
                for dy in 1..=sh {
                    let cb = if dy == sh {
                        BLOCK_AETHER_CRYSTAL_SPIRE
                    } else if (su + sv + dy) & 1 == 0 {
                        BLOCK_VOID_AETHER_CRYSTAL
                    } else {
                        BLOCK_SURGE_CONDUIT
                    };
                    set_if_in_chunk(chunk, wx, by + dy, wz, cb, false);
                }
            }

            // Q4 (+u, -v): Civic Promenade with planter beds & broken streetlamps.
            for (pu, pv) in [(6, -6), (10, -10), (-3, 12)] {
                let (wx, wz) = to_w(pu, pv);
                for dy in 1..=5_i32 {
                    set_if_in_chunk(chunk, wx, by + dy, wz, BLOCK_PRECURSOR_ALLOY, false);
                }
                let (lx, lz) = to_w(pu - 1, pv);
                set_if_in_chunk(chunk, lx, by + 5, lz, BLOCK_PRECURSOR_ALLOY, false);
                set_if_in_chunk(chunk, lx, by + 4, lz, BLOCK_SURGE_CONDUIT, false);
            }
            for v in -10..=-7_i32 {
                for u in 6..=9_i32 {
                    let (wx, wz) = to_w(u, v);
                    let border = u == 6 || u == 9 || v == -10 || v == -7;
                    set_if_in_chunk(
                        chunk,
                        wx,
                        by + 1,
                        wz,
                        if border {
                            BLOCK_FERROCRETE
                        } else {
                            BLOCK_MEADOW_TURF
                        },
                        false,
                    );
                    if !border {
                        set_if_in_chunk(chunk, wx, by + 2, wz, BLOCK_WILDFLOWER_AETHER, true);
                    }
                }
            }
        }
        SurrealSurfaceKind::PrecursorArcologyTower => {
            // Shattered stepped skyscraper husk sliced obliquely at its crown.
            let rot = (s.cx ^ s.cz).rem_euclid(4);
            let to_w = |u: i32, v: i32| -> (i32, i32) {
                match rot {
                    0 => (s.cx + u, s.cz + v),
                    1 => (s.cx - v, s.cz + u),
                    2 => (s.cx - u, s.cz - v),
                    _ => (s.cx + v, s.cz - u),
                }
            };
            let by = s.base_y;
            let total_h = s.arch_h.max(18);
            let pod_h = (total_h / 4).max(5);
            let mid_h = ((total_h * 7) / 10).max(pod_h + 6);

            // Grounded plaza apron under podium.
            for v in -9..=9_i32 {
                for u in -9..=9_i32 {
                    let (wx, wz) = to_w(u, v);
                    let w_noise = hash_2d(world_seed ^ 0xA7C0_0001, wx, wz);
                    let tb = if (u.abs() <= 7 && v.abs() <= 7) || w_noise > 0.45 {
                        BLOCK_PRECURSOR_PAVING
                    } else {
                        BLOCK_CAVERN_MOSS
                    };
                    ground_anchor_col(chunk, wx, wz, by, tb);
                }
            }

            for wy in (by + 1)..=(by + total_h) {
                let dy = wy - by;
                let hw: i32 = if dy <= pod_h {
                    7
                } else if dy <= mid_h {
                    5
                } else {
                    3
                };
                let is_floor = dy % 5 == 0;
                for v in -hw..=hw {
                    for u in -hw..=hw {
                        // Oblique fracture plane shears off upper stories dramatically.
                        let shear_h = total_h - ((u + hw) / 2) - ((v + 1).max(0) / 3);
                        if dy > shear_h {
                            continue;
                        }
                        let (wx, wz) = to_w(u, v);
                        let is_col = u.abs() == hw && v.abs() == hw
                            || (dy <= mid_h
                                && ((u.abs() == hw && v == 0) || (v.abs() == hw && u == 0)));
                        let is_wall = u.abs() == hw || v.abs() == hw;
                        let is_core = u == 0 && v == 0;
                        let h = hash_3d(world_seed ^ 0xA7C0_1001, wx, wy, wz);
                        if is_core {
                            set_if_in_chunk(chunk, wx, wy, wz, BLOCK_SURGE_CONDUIT, false);
                        } else if is_col {
                            set_if_in_chunk(chunk, wx, wy, wz, BLOCK_PRECURSOR_ALLOY, false);
                        } else if is_floor {
                            let fb = if dy > shear_h - 4 && h > 0.55 {
                                BLOCK_MEADOW_TURF
                            } else if dy > mid_h && h > 0.72 {
                                BLOCK_CAVERN_MOSS
                            } else {
                                BLOCK_FERROCRETE
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, fb, false);
                            if matches!(fb, BLOCK_MEADOW_TURF | BLOCK_CAVERN_MOSS) && h > 0.88 {
                                set_if_in_chunk(chunk, wx, wy + 1, wz, BLOCK_FOREST_FERN, true);
                            }
                        } else if is_wall {
                            if dy <= 3 && v == -hw && u.abs() <= 1 {
                                continue; // open entrance lobby
                            }
                            if h > 0.40 {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_ARCOLOGY_GLASS, false);
                            }
                        }
                    }
                }
                // Long overgrown drapes hanging off broken upper stories.
                if dy == mid_h || dy == pod_h {
                    for &(du, dv) in &[(-hw, -2), (hw, 2), (-2, hw), (2, -hw)] {
                        let (wx, wz) = to_w(du, dv);
                        stamp_hanging_curtain(
                            chunk,
                            wx,
                            wy - 1,
                            wz,
                            4 + (dy % 4),
                            BLOCK_DRIFT_ROOT,
                        );
                    }
                }
            }
            // Diagonal Aether Surge crystal scar erupting from the tower flank.
            for si in 0..=8_i32 {
                let (wx, wz) = to_w(-4 + si, -2 + (si / 3));
                let cy = by + 4 + si;
                let cb = if si == 8 {
                    BLOCK_AETHER_CRYSTAL_SPIRE
                } else if si % 2 == 0 {
                    BLOCK_VOID_AETHER_CRYSTAL
                } else {
                    BLOCK_AETHER_CRYSTAL
                };
                set_if_in_chunk(chunk, wx, cy, wz, cb, false);
                if (2..=6).contains(&si) {
                    set_if_in_chunk(chunk, wx, cy + 1, wz, BLOCK_AETHER_CRYSTAL_SPIRE, true);
                }
            }
        }
        SurrealSurfaceKind::PrecursorTransitViaduct => {
            // Elevated broken monorail/skyway aligned cleanly along cardinal X or Z.
            let along_x = (s.tiers & 1) == 0;
            let half = (s.span / 2).clamp(16, 28);
            let deck_y = s.base_y + s.arch_h.max(9);
            let gap_c = if half >= 22 { -5 } else { 0 };
            let gap_hw = 3;

            for lon in -half..=half {
                let in_gap = (lon - gap_c).abs() <= gap_hw;
                let is_pier = (lon + half).rem_euclid(11) == 0 && !in_gap;
                for lat in -2..=2_i32 {
                    let (wx, wz) = if along_x {
                        (s.cx + lon, s.cz + lat)
                    } else {
                        (s.cx + lat, s.cz + lon)
                    };
                    if is_pier && lat.abs() <= 1 {
                        let pb = if lat == 0 {
                            BLOCK_PRECURSOR_ALLOY
                        } else {
                            BLOCK_FERROCRETE
                        };
                        ground_anchor_col(chunk, wx, wz, deck_y - 1, pb);
                    }
                    if in_gap {
                        // Fallen rubble mound on ground below snapped viaduct span.
                        if lat.abs() <= 1 && hash_2d(world_seed ^ 0xF1AD_0001, wx, wz) > 0.45 {
                            ground_anchor_col(chunk, wx, wz, s.base_y + 1, BLOCK_FERROCRETE);
                        }
                        // Jagged overhanging girder stub at gap edge.
                        if (lon - gap_c).abs() == gap_hw && lat.abs() == 2 {
                            set_if_in_chunk(chunk, wx, deck_y, wz, BLOCK_PRECURSOR_ALLOY, false);
                        }
                        continue;
                    }
                    let under_b = if lat.abs() == 2 {
                        BLOCK_PRECURSOR_ALLOY
                    } else {
                        BLOCK_FERROCRETE
                    };
                    set_if_in_chunk(chunk, wx, deck_y - 1, wz, under_b, false);
                    let deck_b = if lat == 0 {
                        BLOCK_SURGE_CONDUIT
                    } else if lat.abs() == 2 {
                        BLOCK_PRECURSOR_ALLOY
                    } else {
                        BLOCK_PRECURSOR_PAVING
                    };
                    set_if_in_chunk(chunk, wx, deck_y, wz, deck_b, false);
                    if lat.abs() == 2 {
                        set_if_in_chunk(chunk, wx, deck_y + 1, wz, BLOCK_PRECURSOR_ALLOY, false);
                    }
                    if lat.abs() == 2 && hash_2d(world_seed ^ 0xF1AD_0002, wx, wz) > 0.80 {
                        stamp_hanging_curtain(
                            chunk,
                            wx,
                            deck_y - 2,
                            wz,
                            3 + (lon.abs() % 4),
                            BLOCK_GLOW_VINE,
                        );
                    }
                }
            }
        }
        SurrealSurfaceKind::PrecursorRelayArray => {
            // Reinforced listening bunker topped by a tilted alloy relay lattice mast & beacon dish.
            let by = s.base_y;
            let mast_h = s.arch_h.max(18);
            for dz in -5..=5_i32 {
                for dx in -5..=5_i32 {
                    let wx = s.cx + dx;
                    let wz = s.cz + dz;
                    ground_anchor_col(chunk, wx, wz, by, BLOCK_PRECURSOR_PAVING);
                    let edge = dx.abs() == 5 || dz.abs() == 5;
                    let corner = dx.abs() == 5 && dz.abs() == 5;
                    if edge {
                        for wy in (by + 1)..=(by + 4) {
                            if dz == 5 && dx.abs() <= 1 && wy <= by + 3 {
                                continue; // bunker entrance
                            }
                            let bb = if corner {
                                BLOCK_PRECURSOR_ALLOY
                            } else if wy == by + 2 && (dx.abs() <= 2 || dz.abs() <= 2) {
                                BLOCK_ARCOLOGY_GLASS
                            } else {
                                BLOCK_FERROCRETE
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bb, false);
                        }
                    } else if dx == 0 && dz == -2 {
                        set_if_in_chunk(chunk, wx, by + 1, wz, BLOCK_SURGE_CONDUIT, false);
                        set_if_in_chunk(chunk, wx, by + 2, wz, BLOCK_SURGE_CONDUIT, false);
                    }
                    set_if_in_chunk(chunk, wx, by + 5, wz, BLOCK_FERROCRETE, false);
                    if hash_2d(world_seed ^ 0x4E1A_0001, wx, wz) > 0.72 {
                        set_if_in_chunk(chunk, wx, by + 6, wz, BLOCK_CAVERN_MOSS, true);
                    }
                }
            }
            // Tilted lattice relay mast rising from bunker roof.
            let lean_x = dir_x * 0.14;
            let lean_z = dir_z * 0.14;
            for h in 0..=mast_h {
                let mx = s.cx + (h as f32 * lean_x).round() as i32;
                let mz = s.cz + (h as f32 * lean_z).round() as i32;
                let my = by + 6 + h;
                set_if_in_chunk(chunk, mx, my, mz, BLOCK_PRECURSOR_ALLOY, false);
                if h % 5 == 0 && h < mast_h - 3 {
                    let arm: i32 = if h < mast_h / 2 { 3 } else { 2 };
                    for ai in -arm..=arm {
                        let ax = mx + (perp_x * ai as f32).round() as i32;
                        let az = mz + (perp_z * ai as f32).round() as i32;
                        set_if_in_chunk(
                            chunk,
                            ax,
                            my,
                            az,
                            if ai.abs() == arm {
                                BLOCK_SURGE_CONDUIT
                            } else {
                                BLOCK_PRECURSOR_ALLOY
                            },
                            false,
                        );
                    }
                }
                if h == mast_h - 2 {
                    // Dish collector ring
                    for ai in 0..12_i32 {
                        let ang = (ai as f32) * (std::f32::consts::TAU / 12.0);
                        let dx = (ang.cos() * 3.5).round() as i32;
                        let dz = (ang.sin() * 3.5).round() as i32;
                        set_if_in_chunk(chunk, mx + dx, my, mz + dz, BLOCK_PRECURSOR_ALLOY, false);
                    }
                    set_if_in_chunk(chunk, mx, my, mz, BLOCK_SOLAR_AETHER_CRYSTAL, false);
                } else if h == mast_h {
                    set_if_in_chunk(chunk, mx, my, mz, BLOCK_SOLAR_AETHER_CRYSTAL, false);
                    set_if_in_chunk(chunk, mx, my + 1, mz, BLOCK_AETHER_CRYSTAL_SPIRE, true);
                }
            }
        }
    }
}

/// Stamps all deterministic floating Aether-Drift Isles (with hanging underside flora and
/// optional sky-waterfalls), Massive Ancient Titan Trees, surreal surface landmarks, and
/// surreal marine landmarks intersecting `chunk`.
pub fn stamp_chunk_megastructures(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    _solid_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    biomes: &[BiomeDefPack],
    _rivers: &[RiverSegment],
) {
    if world_ceiling == 0 {
        return;
    }
    let sky_isles = collect_chunk_sky_isles(world_seed, world_ceiling, chunk.cx, chunk.cz);
    for isle in &sky_isles {
        stamp_sky_isle(world_seed, world_ceiling, chunk, isle);
    }
    let ancient_trees =
        collect_chunk_ancient_trees(world_seed, world_ceiling, chunk.cx, chunk.cz, biomes);
    for tree in &ancient_trees {
        stamp_ancient_tree(world_seed, chunk, tree);
    }
    let surreal =
        collect_chunk_surreal_surface(world_seed, world_ceiling, chunk.cx, chunk.cz, biomes);
    for s in &surreal {
        stamp_surreal_surface_landmark(world_seed, world_ceiling, chunk, s);
    }
    let marine = collect_chunk_marine_landmarks(world_seed, world_ceiling, chunk.cx, chunk.cz);
    for m in &marine {
        stamp_marine_landmark(world_seed, chunk, m);
    }
}

fn generate_region_marine_landmarks(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<MarineLandmarkSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let sea_y = sea_level_for_ceiling(world_ceiling);
    let max_y = max_terrain_y_for_ceiling(world_ceiling);
    let r_base_x = rx * MARINE_LANDMARK_REGION_SIZE;
    let r_base_z = rz * MARINE_LANDMARK_REGION_SIZE;
    let mut out = Vec::new();

    for slot in 0..2_i32 {
        let s = world_seed ^ ((slot as u64).wrapping_mul(0x9E37_79B9));
        if hash_2d(s ^ 0xBA21_0001, rx, rz) > 0.52 {
            continue;
        }
        let cx = r_base_x
            + 32
            + (hash_2d(s ^ 0xBA21_0002, rx, rz) * (MARINE_LANDMARK_REGION_SIZE - 64) as f32) as i32;
        let cz = r_base_z
            + 32
            + (hash_2d(s ^ 0xBA21_0003, rx, rz) * (MARINE_LANDMARK_REGION_SIZE - 64) as f32) as i32;
        if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 180 * 180 {
            continue;
        }
        let floor_y = sample_raw_continental_height_with_ceiling(world_seed, world_ceiling, cx, cz);
        if floor_y >= sea_y - 2 {
            continue;
        }
        let ab = crate::aquatic::sample_aquatic_biome_at(
            world_seed,
            world_ceiling,
            cx,
            cz,
            floor_y,
            sea_y,
            false,
            0.0,
            0.0,
        );
        let (kind, radius, height) = match ab {
            crate::aquatic::AquaticBiome::SunlitPrismReef
            | crate::aquatic::AquaticBiome::AzureAtollLagoon => (
                MarineLandmarkKind::PrismCoralAtoll,
                10.0 + hash_2d(s ^ 0xBA21_0004, rx, rz) * 6.0,
                (6 + (hash_2d(s ^ 0xBA21_0005, rx, rz) * 4.0) as i32).min(max_y - sea_y - 2),
            ),
            crate::aquatic::AquaticBiome::PolarPackIceSea => (
                MarineLandmarkKind::GlacialSeaArch,
                9.0 + hash_2d(s ^ 0xBA21_0004, rx, rz) * 6.0,
                (10 + (hash_2d(s ^ 0xBA21_0005, rx, rz) * 10.0) as i32).min(max_y - sea_y - 2),
            ),
            crate::aquatic::AquaticBiome::EmeraldKelpForest
            | crate::aquatic::AquaticBiome::SapphireOpenOcean => (
                MarineLandmarkKind::BasaltSeaStack,
                6.0 + hash_2d(s ^ 0xBA21_0004, rx, rz) * 4.5,
                (14 + (hash_2d(s ^ 0xBA21_0005, rx, rz) * 18.0) as i32).min(max_y - sea_y - 2),
            ),
            crate::aquatic::AquaticBiome::SunkenClockworkShoals
            | crate::aquatic::AquaticBiome::TwilightGlassSea => (
                MarineLandmarkKind::SunkenTidalRing,
                11.0 + hash_2d(s ^ 0xBA21_0004, rx, rz) * 6.0,
                (12 + (hash_2d(s ^ 0xBA21_0005, rx, rz) * 14.0) as i32).min(max_y - sea_y - 2),
            ),
            crate::aquatic::AquaticBiome::AetherBrineInlandSea
            | crate::aquatic::AquaticBiome::GeothermalMineralLake => (
                MarineLandmarkKind::BrineSaltSpire,
                4.5 + hash_2d(s ^ 0xBA21_0004, rx, rz) * 3.5,
                (10 + (hash_2d(s ^ 0xBA21_0005, rx, rz) * 12.0) as i32).min(max_y - sea_y - 2),
            ),
            crate::aquatic::AquaticBiome::DrownedArcologyDistrict
            | crate::aquatic::AquaticBiome::SunkenConduitTrench => (
                MarineLandmarkKind::DrownedArcologySpan,
                9.0 + hash_2d(s ^ 0xBA21_0004, rx, rz) * 5.0,
                (14 + (hash_2d(s ^ 0xBA21_0005, rx, rz) * 12.0) as i32).min(max_y - sea_y - 2),
            ),
            _ => continue,
        };
        if height < 4 {
            continue;
        }
        if matches!(kind, MarineLandmarkKind::BasaltSeaStack)
            && slot == 1
            && hash_2d(s ^ 0xBA21_0008, rx, rz) > 0.45
        {
            continue;
        }
        let angle = hash_2d(s ^ 0xBA21_0006, rx, rz) * std::f32::consts::TAU;
        let tilt = 0.25 + hash_2d(s ^ 0xBA21_0007, rx, rz) * 0.45;
        let pad = if matches!(kind, MarineLandmarkKind::BasaltSeaStack) {
            (radius * 1.85 + 5.0).ceil() as i32
        } else if matches!(kind, MarineLandmarkKind::DrownedArcologySpan) {
            (radius * 1.9 + 6.0).ceil() as i32
        } else {
            (radius + 6.0).ceil() as i32
        };
        out.push(MarineLandmarkSpec {
            kind,
            cx,
            cz,
            sea_y,
            floor_y,
            radius,
            height,
            angle,
            tilt,
            min_x: cx - pad,
            max_x: cx + pad,
            min_z: cz - pad,
            max_z: cz + pad,
        });
    }
    out
}

fn get_cached_region_marine_landmarks(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Arc<Vec<MarineLandmarkSpec>> {
    let key = (world_seed, world_ceiling, rx, rz);
    MARINE_LANDMARK_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = Arc::new(generate_region_marine_landmarks(
            world_seed,
            world_ceiling,
            rx,
            rz,
        ));
        cell.borrow_mut().insert(key, Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_marine_landmarks(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> Vec<MarineLandmarkSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let rx0 = base_wx.div_euclid(MARINE_LANDMARK_REGION_SIZE);
    let rz0 = base_wz.div_euclid(MARINE_LANDMARK_REGION_SIZE);
    let mut out = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_marine_landmarks(world_seed, world_ceiling, rx, rz);
            for m in list.iter() {
                if m.max_x >= base_wx
                    && m.min_x <= max_wx
                    && m.max_z >= base_wz
                    && m.min_z <= max_wz
                {
                    out.push(*m);
                }
            }
        }
    }
    out
}

/// Returns lightweight LOD summaries of all surreal marine landmarks overlapping `[min_wx..=max_wx, min_wz..=max_wz]`.
pub fn collect_marine_landmarks_for_bounds(
    world_seed: u64,
    world_ceiling: u32,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
) -> Vec<MarineLandmarkLodSummary> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let rx0 = min_wx.div_euclid(MARINE_LANDMARK_REGION_SIZE) - 1;
    let rx1 = max_wx.div_euclid(MARINE_LANDMARK_REGION_SIZE) + 1;
    let rz0 = min_wz.div_euclid(MARINE_LANDMARK_REGION_SIZE) - 1;
    let rz1 = max_wz.div_euclid(MARINE_LANDMARK_REGION_SIZE) + 1;
    let mut out = Vec::new();
    for rz in rz0..=rz1 {
        for rx in rx0..=rx1 {
            let list = get_cached_region_marine_landmarks(world_seed, world_ceiling, rx, rz);
            for m in list.iter() {
                if m.max_x >= min_wx && m.min_x <= max_wx && m.max_z >= min_wz && m.min_z <= max_wz
                {
                    out.push(MarineLandmarkLodSummary {
                        kind: m.kind,
                        cx: m.cx,
                        cz: m.cz,
                        sea_y: m.sea_y,
                        floor_y: m.floor_y,
                        radius: m.radius,
                        height: m.height,
                        angle: m.angle,
                        tilt: m.tilt,
                    });
                }
            }
        }
    }
    out
}

fn stamp_marine_landmark(world_seed: u64, chunk: &mut VoxelChunk, m: &MarineLandmarkSpec) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let c_max_x = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let c_max_z = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let dir_x = m.angle.cos();
    let dir_z = m.angle.sin();
    let perp_x = -dir_z;
    let perp_z = dir_x;

    match m.kind {
        MarineLandmarkKind::PrismCoralAtoll => {
            let steps = 40_i32;
            for i in 0..=steps {
                let u = i as f32 / steps as f32;
                let theta = m.angle + (u - 0.5) * 4.2;
                let px = m.cx as f32 + theta.cos() * m.radius;
                let pz = m.cz as f32 + theta.sin() * m.radius;
                let crest_h = 2 + (4.0 * (u * std::f32::consts::PI).sin()).round() as i32;
                let rad_i = 2_i32;
                for dz in -rad_i..=rad_i {
                    for dx in -rad_i..=rad_i {
                        let wx = px.round() as i32 + dx;
                        let wz = pz.round() as i32 + dz;
                        if wx < base_wx || wx > c_max_x || wz < base_wz || wz > c_max_z {
                            continue;
                        }
                        let d2 = dx * dx + dz * dz;
                        if d2 > rad_i * rad_i + 1 {
                            continue;
                        }
                        let top_y = m.sea_y
                            + if d2 == 0 {
                                crest_h
                            } else {
                                (crest_h - 1).max(1)
                            };
                        let bot_y = (m.floor_y - 2).max(2);
                        for wy in bot_y..=top_y {
                            let bid = if wy == top_y && d2 == 0 && u > 0.30 && u < 0.70 {
                                BLOCK_TROPICAL_TURF
                            } else if wy >= m.sea_y {
                                BLOCK_DESERT_SAND
                            } else if wy >= m.sea_y - 2 {
                                BLOCK_SANDSTONE_CARVED
                            } else if (wx + wz + wy).rem_euclid(4) == 0 {
                                BLOCK_STORM_SLATE
                            } else {
                                BLOCK_SANDSTONE_CARVED
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                        }
                        // Underwater prism coral ring around outer shoal
                        if d2 >= 2 && m.sea_y >= 4 {
                            let cw_y = m.sea_y - 2;
                            if chunk.get(
                                (wx - base_wx) as usize,
                                cw_y as usize,
                                (wz - base_wz) as usize,
                            ) == BLOCK_WATER
                            {
                                set_if_in_chunk(chunk, wx, cw_y, wz, BLOCK_PRISM_CORAL, false);
                            }
                        }
                    }
                }
            }
            // Small coral-sandstone sea arch across crescent gap
            let arch_span = (m.radius * 0.65).max(5.0);
            for i in 0..=20_i32 {
                let t = i as f32 / 20.0;
                let ang = t * std::f32::consts::PI;
                let px = m.cx as f32 + perp_x * ((t - 0.5) * 2.0 * arch_span);
                let pz = m.cz as f32 + perp_z * ((t - 0.5) * 2.0 * arch_span);
                let py = m.sea_y + (ang.sin() * (m.height as f32)).round() as i32;
                let wx = px.round() as i32;
                let wz = pz.round() as i32;
                for oy in -1..=0_i32 {
                    set_if_in_chunk(chunk, wx, py + oy, wz, BLOCK_SANDSTONE_CARVED, false);
                }
                if i == 10 {
                    set_if_in_chunk(chunk, wx, py + 1, wz, BLOCK_SOLAR_AETHER_CRYSTAL, true);
                    set_if_in_chunk(chunk, wx, py + 2, wz, BLOCK_AETHER_CRYSTAL_SPIRE, true);
                }
            }
        }
        MarineLandmarkKind::GlacialSeaArch => {
            let steps = 32_i32;
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let u = t * 2.0 - 1.0;
                let px = m.cx as f32 + dir_x * u * m.radius;
                let pz = m.cz as f32 + dir_z * u * m.radius;
                let py = m.sea_y - 2
                    + ((1.0 - u * u).max(0.0).sqrt() * (m.height as f32 + 2.0)).round() as i32;
                let thick = if u.abs() > 0.72 { 2 } else { 1 };
                let pier_bot = (m.floor_y - 2).max(2);
                for ac in -thick..=thick {
                    let wx = (px + perp_x * ac as f32).round() as i32;
                    let wz = (pz + perp_z * ac as f32).round() as i32;
                    for ay in -1..=1_i32 {
                        let bid = if ay == 1 && u.abs() < 0.65 {
                            BLOCK_SNOW_DRIFT
                        } else {
                            BLOCK_ICE
                        };
                        set_if_in_chunk(chunk, wx, py + ay, wz, bid, false);
                    }
                    // Ground outer arch piers all the way down to the seafloor.
                    if u.abs() > 0.78 && py - 2 >= pier_bot {
                        for wy in pier_bot..=(py - 2) {
                            let bid = if wy < m.sea_y - 3 && (wx + wz + wy).rem_euclid(5) == 0 {
                                BLOCK_STORM_SLATE
                            } else {
                                BLOCK_ICE
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                        }
                    }
                }
            }
        }
        MarineLandmarkKind::BasaltSeaStack => {
            // Overgrown above-water caps of colossal forgotten Precursor sunken structures
            // descending all the way down to the ocean floor (`m.floor_y`).
            let style = (m.cx ^ m.cz).rem_euclid(3);
            let top_y = m.sea_y + m.height;
            let bot_y = (m.floor_y - 4).max(2);
            let plinth_top = (m.floor_y + 14).min(m.sea_y - 2);
            let sub_span = (m.sea_y - plinth_top).max(1) as f32;
            let cap_span = m.height.max(1) as f32;
            let sanctum_open = m.floor_y + 13 < m.sea_y && m.radius >= 5.5;
            let sanctum_y0 = m.floor_y + 2;
            let sanctum_y1 = m.floor_y + 11;

            let tower_r_at = |wy: i32| -> f32 {
                if wy <= plinth_top {
                    let pt =
                        ((wy - bot_y) as f32 / (plinth_top - bot_y).max(1) as f32).clamp(0.0, 1.0);
                    m.radius * (1.65 - 0.47 * pt)
                } else if wy <= m.sea_y {
                    let st = ((wy - plinth_top) as f32 / sub_span).clamp(0.0, 1.0);
                    m.radius * (1.18 - 0.18 * st)
                } else {
                    let ct = ((wy - m.sea_y) as f32 / cap_span).clamp(0.0, 1.0);
                    let taper = match style {
                        0 => 0.34,
                        1 => 0.56,
                        _ => 0.24,
                    };
                    (m.radius * (1.0 - taper * ct)).max(2.4)
                }
            };

            let oct_dist = |dx: i32, dz: i32| -> f32 {
                let ax = dx.abs() as f32;
                let az = dz.abs() as f32;
                ax.max(az) * 0.72 + (ax + az) * 0.42
            };

            // Determine watertight dry observation chamber floor heights strictly below sea_y.
            // Each chamber is 5 blocks tall (cy0..=cy0 + 4) with solid 2-block floors/ceilings
            // and >= 2-block octagonal wall thickness (`inner_r = shaft_r - 2.4`).
            let mut chamber_floors: Vec<i32> = Vec::new();
            let mut cand_y = m.sea_y - 12;
            while cand_y >= plinth_top + 4 {
                if tower_r_at(cand_y + 4) >= 4.2 && cand_y + 6 <= m.sea_y {
                    chamber_floors.push(cand_y);
                }
                cand_y -= 28;
            }

            let max_r = (m.radius * 1.65 + 2.4).ceil() as i32;
            for wy in bot_y..=top_y {
                let shaft_r = tower_r_at(wy);
                let is_collar =
                    wy <= m.sea_y && wy > plinth_top && (m.sea_y - wy).rem_euclid(16) <= 1;
                let is_plinth_rim = wy >= plinth_top - 1 && wy <= plinth_top;
                let in_cap = wy > m.sea_y;
                let cap_from_top = top_y - wy;

                let chamber_y0 = chamber_floors
                    .iter()
                    .copied()
                    .find(|&cy0| wy >= cy0 && wy <= cy0 + 4);
                let chamber_band_y0 = chamber_floors
                    .iter()
                    .copied()
                    .find(|&cy0| wy >= cy0 - 2 && wy <= cy0 + 6);
                let in_sanctum_y = sanctum_open && wy >= sanctum_y0 && wy <= sanctum_y1;

                let ri = max_r.min((shaft_r + if wy <= m.sea_y { 2.8 } else { 1.8 }).ceil() as i32);
                for dz in -ri..=ri {
                    for dx in -ri..=ri {
                        let wx = m.cx + dx;
                        let wz = m.cz + dz;
                        if wx < base_wx || wx > c_max_x || wz < base_wz || wz > c_max_z {
                            continue;
                        }
                        let d_oct = oct_dist(dx, dz);
                        let is_cardinal_fin = wy <= m.sea_y && (dx.abs() <= 1 || dz.abs() <= 1);
                        let fin_ext = if is_cardinal_fin { 1.2 } else { 0.0 };
                        let collar_ext = if is_collar || is_plinth_rim {
                            0.75
                        } else {
                            0.0
                        };
                        let outer_r = shaft_r + fin_ext + collar_ext;

                        // Encrust outer submerged ledges with occasional prism coral / anemone.
                        if d_oct > outer_r {
                            if wy < m.sea_y - 3 && wy > m.floor_y + 1 && d_oct <= outer_r + 1.15 {
                                let lx = (wx - base_wx) as usize;
                                let lz = (wz - base_wz) as usize;
                                if chunk.get(lx, wy as usize, lz) == BLOCK_WATER {
                                    let h = hash_2d(
                                        world_seed ^ 0xC07A_1001 ^ (wy as u64).wrapping_mul(31),
                                        wx,
                                        wz,
                                    );
                                    if h < 0.09 {
                                        let cb = if h < 0.05 {
                                            BLOCK_PRISM_CORAL
                                        } else {
                                            BLOCK_ABYSSAL_ANEMONE
                                        };
                                        set_if_in_chunk(chunk, wx, wy, wz, cb, false);
                                    }
                                }
                            }
                            continue;
                        }

                        // Flooded 4-arch seabed sanctum around central Aether Power Core.
                        if in_sanctum_y {
                            let sanctum_t =
                                (wy - sanctum_y0) as f32 / (sanctum_y1 - sanctum_y0).max(1) as f32;
                            let inner_sanctum_r =
                                (shaft_r - 3.0) * (1.0 - 0.18 * sanctum_t * sanctum_t);
                            let arch_half_w = if wy <= sanctum_y1 - 2 {
                                2
                            } else if wy == sanctum_y1 - 1 {
                                1
                            } else {
                                0
                            };
                            let in_arch = dx.abs() <= arch_half_w || dz.abs() <= arch_half_w;
                            let in_core_axis = dx == 0 && dz == 0;
                            let in_core_ring = (dx.abs() + dz.abs() == 1)
                                && (wy == sanctum_y0 || wy == sanctum_y1);

                            if in_core_axis {
                                let core_bid = if wy == sanctum_y0 || wy == sanctum_y1 {
                                    BLOCK_BRASS_CASING
                                } else if wy == sanctum_y0 + 1 || wy == sanctum_y1 - 1 {
                                    BLOCK_COPPER_COIL
                                } else if wy == sanctum_y0 + 4 || wy == sanctum_y0 + 5 {
                                    BLOCK_SOLAR_AETHER_CRYSTAL
                                } else if (wy - sanctum_y0) % 2 == 0 {
                                    BLOCK_VOID_AETHER_CRYSTAL
                                } else {
                                    BLOCK_AETHER_CRYSTAL
                                };
                                set_if_in_chunk(chunk, wx, wy, wz, core_bid, false);
                                continue;
                            }
                            if in_core_ring {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_BRASS_CASING, false);
                                continue;
                            }
                            if d_oct <= inner_sanctum_r || in_arch {
                                // Flooded interior: always BLOCK_WATER (zero air pockets).
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_WATER, false);
                                continue;
                            }
                        }

                        // Watertight dry observation chambers in the submerged shaft.
                        if let Some(cy0) = chamber_y0 {
                            let inner_r = (shaft_r - 2.4).max(1.2);
                            let is_cardinal_axis = dx == 0 || dz == 0;
                            // 1-block-wide collidable glass porthole channels on 4 cardinal faces.
                            if wy == cy0 + 2 && is_cardinal_axis && d_oct > inner_r {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_AETHER_GLASS, false);
                                continue;
                            }
                            // Riveted brass porthole trim above & below the outer glass lens.
                            if (wy == cy0 + 1 || wy == cy0 + 3)
                                && is_cardinal_axis
                                && d_oct > shaft_r - 1.15
                            {
                                set_if_in_chunk(chunk, wx, wy, wz, BLOCK_BRASS_CASING, false);
                                continue;
                            }
                            if d_oct <= inner_r {
                                if dx == 0 && dz == 0 {
                                    let cb = if wy == cy0 {
                                        BLOCK_BRASS_CASING
                                    } else if wy == cy0 + 1 {
                                        BLOCK_AETHER_CRYSTAL_CLUSTER
                                    } else if wy == cy0 + 2 {
                                        BLOCK_SOLAR_AETHER_CRYSTAL
                                    } else {
                                        BLOCK_AIR
                                    };
                                    set_if_in_chunk(chunk, wx, wy, wz, cb, false);
                                } else {
                                    set_if_in_chunk(chunk, wx, wy, wz, BLOCK_AIR, false);
                                }
                                continue;
                            }
                        }

                        // Solid 2-block brass/stone floor and ceiling bounding each chamber.
                        if let Some(cy0) = chamber_band_y0 {
                            if (wy == cy0 - 1 || wy == cy0 + 5) && d_oct <= shaft_r - 1.2 {
                                let fb = if (dx + dz).rem_euclid(3) == 0 {
                                    BLOCK_BRASS_CASING
                                } else {
                                    BLOCK_SANDSTONE_CARVED
                                };
                                set_if_in_chunk(chunk, wx, wy, wz, fb, false);
                                continue;
                            }
                        }

                        // Above-water Precursor ruins cap matching the 3 architectural styles.
                        if in_cap {
                            let weather = hash_2d(world_seed ^ 0xBA5A_17C0, wx, wz);
                            let edge = d_oct > shaft_r - 1.25;
                            let bid = match style {
                                0 => {
                                    // Sunken Precursor Watchtower: brass cornice, mossy crenellations, lantern gallery.
                                    let parapet_y = top_y - 3;
                                    if wy == top_y {
                                        if dx == 0 && dz == 0 {
                                            BLOCK_AETHER_CRYSTAL_SPIRE
                                        } else {
                                            continue;
                                        }
                                    } else if wy == top_y - 1 {
                                        if d_oct <= 1.8 {
                                            BLOCK_BRASS_CASING
                                        } else {
                                            continue;
                                        }
                                    } else if wy == top_y - 2 {
                                        if dx == 0 && dz == 0 {
                                            BLOCK_SOLAR_AETHER_CRYSTAL
                                        } else if d_oct <= 1.6 && (dx == 0 || dz == 0) {
                                            BLOCK_AETHER_GLASS
                                        } else if d_oct <= 2.4 {
                                            BLOCK_BRASS_CASING
                                        } else {
                                            continue;
                                        }
                                    } else if wy == parapet_y {
                                        if edge && (dx + dz).rem_euclid(2) == 0 {
                                            if weather < 0.45 {
                                                BLOCK_MEADOW_TURF
                                            } else {
                                                BLOCK_SANDSTONE_CARVED
                                            }
                                        } else if edge {
                                            continue;
                                        } else if d_oct <= 1.6 {
                                            BLOCK_BRASS_CASING
                                        } else {
                                            BLOCK_RICH_LOAM
                                        }
                                    } else if wy == parapet_y - 1 && edge {
                                        BLOCK_BRASS_CASING
                                    } else if wy == parapet_y - 2 && edge && weather < 0.35 {
                                        BLOCK_CAVERN_MOSS
                                    } else if (dx == 0 || dz == 0)
                                        && d_oct > shaft_r - 1.1
                                        && wy % 4 == 0
                                    {
                                        BLOCK_AETHER_GLASS
                                    } else if (wy + dx + dz).rem_euclid(4) == 0 {
                                        BLOCK_VOLCANIC_BASALT
                                    } else {
                                        BLOCK_STORM_SLATE
                                    }
                                }
                                1 => {
                                    // Submerged Clockwork Aether-Pylon: fluted obelisk with coil rings & crystal slits.
                                    let is_ring =
                                        (wy - m.sea_y).rem_euclid(5) == 0 && wy < top_y - 1;
                                    if wy == top_y {
                                        if dx == 0 && dz == 0 {
                                            BLOCK_AETHER_CRYSTAL_SPIRE
                                        } else {
                                            continue;
                                        }
                                    } else if wy == top_y - 1 && d_oct <= 1.5 {
                                        BLOCK_SOLAR_AETHER_CRYSTAL
                                    } else if wy == top_y - 2 && edge && weather < 0.55 {
                                        BLOCK_CAVERN_MOSS
                                    } else if is_ring && edge {
                                        if (dx + dz).rem_euclid(2) == 0 {
                                            BLOCK_BRASS_CASING
                                        } else {
                                            BLOCK_COPPER_COIL
                                        }
                                    } else if (dx == 0 || dz == 0)
                                        && wy > m.sea_y + 2
                                        && wy < top_y - 2
                                    {
                                        if d_oct > shaft_r - 0.9 {
                                            BLOCK_AETHER_GLASS
                                        } else if wy % 2 == 0 {
                                            BLOCK_AETHER_CRYSTAL
                                        } else {
                                            BLOCK_VOID_AETHER_CRYSTAL
                                        }
                                    } else if (wx + wz).rem_euclid(3) == 0 {
                                        BLOCK_SANDSTONE_CARVED
                                    } else if (wy + wx + wz).rem_euclid(2) == 0 {
                                        BLOCK_VOLCANIC_BASALT
                                    } else {
                                        BLOCK_STORM_SLATE
                                    }
                                }
                                _ => {
                                    // Drowned Citadel Buttress Turret: broad ruined keep with mossy battlements & relics.
                                    let notch = (weather * 4.0) as i32;
                                    if edge && cap_from_top < notch % 3 {
                                        continue;
                                    }
                                    if cap_from_top == 0 {
                                        if weather > 0.78 {
                                            BLOCK_AETHER_CRYSTAL_CLUSTER
                                        } else if weather > 0.30 {
                                            BLOCK_MEADOW_TURF
                                        } else {
                                            BLOCK_CAVERN_MOSS
                                        }
                                    } else if cap_from_top == 1 {
                                        BLOCK_RICH_LOAM
                                    } else if cap_from_top == 3 && edge {
                                        BLOCK_BRASS_CASING
                                    } else if (dx.abs() <= 1 || dz.abs() <= 1) && edge {
                                        BLOCK_SANDSTONE_CARVED
                                    } else if (wx + wz + wy).rem_euclid(3) == 0 {
                                        BLOCK_VOLCANIC_BASALT
                                    } else {
                                        BLOCK_STORM_SLATE
                                    }
                                }
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                            continue;
                        }

                        // Submerged plinth & tower shaft masonry with brass / copper-coil belt collars.
                        let bid = if is_collar || is_plinth_rim {
                            if (m.sea_y - wy).rem_euclid(16) == 0 || wy == plinth_top {
                                BLOCK_BRASS_CASING
                            } else if (dx + dz).rem_euclid(2) == 0 {
                                BLOCK_COPPER_COIL
                            } else {
                                BLOCK_BRASS_CASING
                            }
                        } else if d_oct > shaft_r && is_cardinal_fin {
                            if wy % 8 == 0 {
                                BLOCK_BRASS_CASING
                            } else {
                                BLOCK_SANDSTONE_CARVED
                            }
                        } else if wy <= m.floor_y + 1 {
                            BLOCK_VOLCANIC_BASALT
                        } else if (wy - m.floor_y).rem_euclid(9) == 0 && d_oct > shaft_r - 1.2 {
                            BLOCK_SANDSTONE_CARVED
                        } else if (wx + wz + wy).rem_euclid(3) == 0 {
                            BLOCK_VOLCANIC_BASALT
                        } else {
                            BLOCK_STORM_SLATE
                        };
                        set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                    }
                }
            }

            // Hanging root/vine drapes from upper cap lip.
            let drape_y = (top_y - if style == 2 { 2 } else { 4 }).max(m.sea_y + 2);
            let drape_r = tower_r_at(drape_y) * 0.78;
            for a in 0..8_i32 {
                let ang = (a as f32) * (std::f32::consts::TAU / 8.0) + m.angle;
                let vx = m.cx + (ang.cos() * drape_r).round() as i32;
                let vz = m.cz + (ang.sin() * drape_r).round() as i32;
                let vb = if a % 2 == 0 {
                    BLOCK_DRIFT_ROOT
                } else {
                    BLOCK_GLOW_VINE
                };
                stamp_hanging_curtain(chunk, vx, drape_y, vz, 3 + (a % 4), vb);
            }
        }
        MarineLandmarkKind::SunkenTidalRing => {
            let style = (m.cx ^ m.cz).rem_euclid(3);
            let center_y = m.sea_y + (m.height as f32 * 0.16).round() as i32;
            let ring_r = m.radius.max(7.5);
            let floor_anchor = m.floor_y.max(2).min(m.sea_y - 4);
            let gap_arc = if style == 2 {
                Some((std::f32::consts::FRAC_PI_2, 0.34))
            } else {
                None
            };
            // Twin grounded seafloor pier footings anchoring the ring down to the seabed
            for sgn in [-1.0_f32, 1.0] {
                let px = m.cx + (dir_x * ring_r * sgn).round() as i32;
                let pz = m.cz + (dir_z * ring_r * sgn).round() as i32;
                for dz in -1..=1_i32 {
                    for dx in -1..=1_i32 {
                        if dx.abs() == 1 && dz.abs() == 1 {
                            continue;
                        }
                        stamp_ancient_ring_pier(
                            chunk,
                            px + dx,
                            pz + dz,
                            floor_anchor - 2,
                            center_y,
                            BLOCK_SANDSTONE_CARVED,
                            BLOCK_BRASS_CASING,
                        );
                    }
                }
            }
            stamp_beveled_ancient_ring(
                world_seed,
                chunk,
                m.cx,
                center_y,
                m.cz,
                ring_r,
                1.65,
                m.angle,
                m.tilt,
                floor_anchor,
                gap_arc,
                BLOCK_SANDSTONE_CARVED,
                BLOCK_BRASS_CASING,
                BLOCK_COPPER_COIL,
                BLOCK_SOLAR_AETHER_CRYSTAL,
                if style == 2 {
                    BLOCK_VOID_AETHER_CRYSTAL
                } else {
                    BLOCK_AETHER_CRYSTAL
                },
                true,
            );
            if style == 1 {
                // Twin Concentric Astrolabe Gimbal: perpendicular inner brass-and-crystal ring
                stamp_beveled_ancient_ring(
                    world_seed,
                    chunk,
                    m.cx,
                    center_y,
                    m.cz,
                    ring_r * 0.62,
                    1.20,
                    m.angle + std::f32::consts::FRAC_PI_2,
                    -m.tilt * 0.85,
                    floor_anchor,
                    None,
                    BLOCK_BRASS_CASING,
                    BLOCK_COPPER_COIL,
                    BLOCK_SANDSTONE_CARVED,
                    BLOCK_AETHER_CRYSTAL,
                    BLOCK_SOLAR_AETHER_CRYSTAL,
                    true,
                );
            }
        }
        MarineLandmarkKind::BrineSaltSpire => {
            for s_idx in 0..3_i32 {
                let off_ang = m.angle + (s_idx as f32) * 2.1;
                let off_d = if s_idx == 0 { 0.0 } else { m.radius * 0.85 };
                let sx = m.cx + (off_ang.cos() * off_d).round() as i32;
                let sz = m.cz + (off_ang.sin() * off_d).round() as i32;
                let sh = if s_idx == 0 {
                    m.height
                } else {
                    (m.height * 2) / 3
                };
                let top_y = m.sea_y + sh;
                let bot_y = (m.floor_y - 2).max(2);
                for wy in bot_y..=top_y {
                    let r = if wy >= m.sea_y - 2 {
                        let h_t =
                            (wy - (m.sea_y - 2)) as f32 / (top_y - (m.sea_y - 2)).max(1) as f32;
                        ((1.0 - h_t * 0.82) * 2.8).max(0.4)
                    } else {
                        let sub_t = (wy - bot_y) as f32 / ((m.sea_y - 2) - bot_y).max(1) as f32;
                        2.8 + (1.0 - sub_t) * 1.4
                    };
                    let ri = r.ceil() as i32;
                    for dz in -ri..=ri {
                        for dx in -ri..=ri {
                            if (dx as f32).hypot(dz as f32) > r {
                                continue;
                            }
                            let bid = if wy == top_y {
                                BLOCK_AETHER_CRYSTAL_SPIRE
                            } else if wy == top_y - 1 {
                                BLOCK_VOID_AETHER_CRYSTAL
                            } else if wy < m.sea_y - 4 && (dx + dz + wy).rem_euclid(5) == 0 {
                                BLOCK_STORM_SLATE
                            } else {
                                BLOCK_SALT_CRYSTAL
                            };
                            set_if_in_chunk(chunk, sx + dx, wy, sz + dz, bid, false);
                        }
                    }
                }
            }
        }
        MarineLandmarkKind::DrownedArcologySpan => {
            // Twin full-depth shattered arcology piers linked by a broken skyway span.
            // Every voxel below `m.sea_y` writes with `only_air = false` and fills open
            // window bays with `BLOCK_WATER` so ZERO underwater air leaks can ever occur.
            let along_x = ((m.cx ^ m.cz) & 1) == 0;
            let bot_y = (m.floor_y - 4).max(2);
            let sep = (m.radius * 0.85).round().max(8.0) as i32;
            let hw = 4_i32;
            let h_a = m.sea_y + m.height;
            let h_b = m.sea_y + ((m.height * 2) / 3).max(4) + 2;
            let bridge_y = (m.sea_y + 4).min(h_b - 2).max(m.sea_y + 1);

            for &(sgn, top_y) in &[(-1_i32, h_a), (1_i32, h_b)] {
                let tcx = m.cx + if along_x { sgn * sep } else { 0 };
                let tcz = m.cz + if along_x { 0 } else { sgn * sep };
                for wy in bot_y..=top_y {
                    let is_floor = (wy - bot_y) % 5 == 0;
                    for dz in -hw..=hw {
                        for dx in -hw..=hw {
                            let shear = top_y - ((dx * sgn + hw).max(0) / 3);
                            if wy > shear {
                                continue;
                            }
                            let wx = tcx + dx;
                            let wz = tcz + dz;
                            let is_corner = dx.abs() == hw && dz.abs() == hw;
                            let is_wall = dx.abs() == hw || dz.abs() == hw;
                            let is_core = dx == 0 && dz == 0;
                            let h = hash_3d(world_seed ^ 0xD201_0001, wx, wy, wz);
                            let prev = get_if_in_chunk(chunk, wx, wy, wz);
                            let in_open_water =
                                matches!(prev, Some(b) if crate::world::is_water_block(b));
                            let bid = if is_core {
                                BLOCK_SURGE_CONDUIT
                            } else if is_corner {
                                BLOCK_PRECURSOR_ALLOY
                            } else if is_floor {
                                if wy > m.sea_y && wy >= shear - 2 && h > 0.45 {
                                    BLOCK_MEADOW_TURF
                                } else {
                                    BLOCK_FERROCRETE
                                }
                            } else if is_wall {
                                if h > 0.36 {
                                    BLOCK_ARCOLOGY_GLASS
                                } else if wy <= m.sea_y {
                                    if in_open_water {
                                        BLOCK_WATER
                                    } else {
                                        BLOCK_FERROCRETE
                                    }
                                } else {
                                    continue;
                                }
                            } else if wy <= m.sea_y {
                                if in_open_water {
                                    BLOCK_WATER
                                } else {
                                    continue;
                                }
                            } else {
                                continue;
                            };
                            set_if_in_chunk(chunk, wx, wy, wz, bid, false);
                        }
                    }
                    // Submerged prism coral / anemone encrustation on outer ledges.
                    if wy < m.sea_y - 3 && wy > m.floor_y + 1 {
                        for &(ox, oz) in &[(-hw - 1, 0), (hw + 1, 0), (0, -hw - 1), (0, hw + 1)] {
                            let wx = tcx + ox;
                            let wz = tcz + oz;
                            let h = hash_3d(world_seed ^ 0xD201_0002, wx, wy, wz);
                            if h < 0.14 && get_if_in_chunk(chunk, wx, wy, wz) == Some(BLOCK_WATER) {
                                let cb = if h < 0.08 {
                                    BLOCK_PRISM_CORAL
                                } else {
                                    BLOCK_ABYSSAL_ANEMONE
                                };
                                set_if_in_chunk(chunk, wx, wy, wz, cb, false);
                            }
                        }
                    }
                }
            }

            // Broken drowned skyway bridge spanning between the inner faces of the two piers.
            let span_inner = (sep - hw).max(2);
            for lon in -span_inner..=span_inner {
                if lon.abs() <= 1 {
                    continue; // dramatic snapped central gap
                }
                for lat in -2..=2_i32 {
                    let (wx, wz) = if along_x {
                        (m.cx + lon, m.cz + lat)
                    } else {
                        (m.cx + lat, m.cz + lon)
                    };
                    set_if_in_chunk(chunk, wx, bridge_y - 1, wz, BLOCK_FERROCRETE, false);
                    let db = if lat == 0 {
                        BLOCK_SURGE_CONDUIT
                    } else if lat.abs() == 2 {
                        BLOCK_PRECURSOR_ALLOY
                    } else {
                        BLOCK_PRECURSOR_PAVING
                    };
                    set_if_in_chunk(chunk, wx, bridge_y, wz, db, false);
                    if lat.abs() == 2 {
                        set_if_in_chunk(chunk, wx, bridge_y + 1, wz, BLOCK_PRECURSOR_ALLOY, false);
                        if hash_2d(world_seed ^ 0xD201_0003, wx, wz) > 0.65 {
                            stamp_hanging_curtain(chunk, wx, bridge_y - 2, wz, 3, BLOCK_GLOW_VINE);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biomes::builtin_biomes;
    use crate::world::{generate_chunk_with_ceiling, is_hanging_flora_block};

    #[test]
    fn sky_isles_generate_with_hanging_underside_flora_and_zero_floating_fluids() {
        assert!(
            collect_sky_isles_for_bounds(42_026, 0, -512, 512, -512, 512).is_empty(),
            "flat worlds (ceiling 0) must not generate sky isles"
        );

        for &ceiling in &[256u32, 1_000, 2_000, 4_000, 10_000] {
            let isles = collect_sky_isles_for_bounds(42_026, ceiling, -960, 960, -960, 960);
            assert!(
                !isles.is_empty(),
                "ceiling {ceiling}: expected floating Aether-Drift Isles"
            );
            let max_y_limit = (ceiling as i32 - 20).min(CHUNK_SIZE_Y as i32 - 16);
            for isle in &isles {
                assert!(
                    isle.top_y <= max_y_limit && isle.bottom_y >= 8,
                    "ceiling {ceiling}: isle out of vertical bounds ({}..{})",
                    isle.bottom_y,
                    isle.top_y
                );
            }

            // Generate the center chunk of an aerial floating isle and verify hanging flora + zero floating fluids.
            let Some(sample) = isles.iter().find(|i| i.dome_height == 0) else {
                continue;
            };
            let cx = sample.cx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = sample.cz.div_euclid(CHUNK_SIZE_Z as i32);
            let chunk = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);

            let mut solid_isle_voxels = 0usize;
            let mut hanging_flora = 0usize;
            let mut detached_hanging = 0usize;
            let mut floating_fluids = 0usize;
            for wy in
                (sample.bottom_y - 12).max(2)..(sample.top_y + 12).min(CHUNK_SIZE_Y as i32 - 1)
            {
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let b = chunk.get(lx, wy as usize, lz);
                        if is_block_collidable(b) && wy >= sample.bottom_y {
                            solid_isle_voxels += 1;
                        }
                        if is_hanging_flora_block(b) {
                            hanging_flora += 1;
                            let above = chunk.get(lx, (wy + 1) as usize, lz);
                            if !is_block_collidable(above)
                                && !is_tree_leaf_block(above)
                                && above != b
                            {
                                detached_hanging += 1;
                            }
                        }
                        if crate::fluids::is_fluid_block(b)
                            && chunk.get(lx, (wy - 1) as usize, lz) == BLOCK_AIR
                        {
                            floating_fluids += 1;
                        }
                    }
                }
            }
            assert!(
                solid_isle_voxels > 0,
                "ceiling {ceiling}: expected solid floating isle terrain in center chunk ({cx},{cz})"
            );
            assert!(
                hanging_flora > 0,
                "ceiling {ceiling}: expected hanging underside flora beneath floating isle in ({cx},{cz})"
            );
            assert_eq!(
                detached_hanging, 0,
                "ceiling {ceiling}: found detached hanging underside flora block"
            );
            assert_eq!(
                floating_fluids, 0,
                "ceiling {ceiling}: sky isle fluids must never float over air"
            );
        }
    }

    #[test]
    fn marine_landmarks_generate_on_non_flat_worlds_and_skip_flat_and_spawn() {
        assert!(
            collect_marine_landmarks_for_bounds(42_026, 0, -2048, 2048, -2048, 2048).is_empty(),
            "flat world must not spawn marine landmarks"
        );
        let list = collect_marine_landmarks_for_bounds(42_026, 2_000, -2400, 2400, -2400, 2400);
        assert!(
            !list.is_empty(),
            "expected surreal marine landmarks across 2k ocean/sea search bounds"
        );
        for m in &list {
            assert!(
                (m.cx as i64) * (m.cx as i64) + (m.cz as i64) * (m.cz as i64) >= 180 * 180,
                "marine landmark encroached on starter sanctuary: {m:?}"
            );
            assert!(m.height >= 4);
        }
    }

    #[test]
    fn massive_ancient_trees_stitch_cleanly_with_grounded_roots_and_boughs() {
        let biomes = builtin_biomes();
        assert!(
            collect_ancient_trees_for_bounds(42_026, 0, -512, 512, -512, 512, biomes, &[])
                .is_empty(),
            "flat worlds must not generate Massive Ancient Titan Trees"
        );

        for &ceiling in &[256u32, 2_000, 10_000] {
            let trees = collect_ancient_trees_for_bounds(
                42_026,
                ceiling,
                -1200,
                1200,
                -1200,
                1200,
                biomes,
                &[],
            );
            assert!(
                !trees.is_empty(),
                "ceiling {ceiling}: expected Massive Ancient Titan Trees"
            );
            let sample = trees[0];
            assert!(
                sample.top_y - sample.base_y >= 20,
                "ceiling {ceiling}: ancient tree height too small ({} -> {})",
                sample.base_y,
                sample.top_y
            );
            let cx = sample.cx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = sample.cz.div_euclid(CHUNK_SIZE_Z as i32);
            let chunk = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
            let mut logs = 0usize;
            for wy in sample.base_y.max(1)..=(sample.top_y.min(CHUNK_SIZE_Y as i32 - 2)) {
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let b = chunk.get(lx, wy as usize, lz);
                        if b == sample.trunk_block {
                            logs += 1;
                        }
                    }
                }
            }
            assert!(
                logs >= 20,
                "ceiling {ceiling}: expected massive trunk logs in chunk ({cx},{cz}), got {logs}"
            );
        }
    }

    #[test]
    fn surreal_surface_landmarks_generate_across_biomes_with_zero_floating_fluids() {
        let biomes = builtin_biomes();
        assert!(
            collect_surreal_surface_for_bounds(42_026, 0, -512, 512, -512, 512, biomes, &[])
                .is_empty(),
            "flat worlds must not generate surreal surface landmarks"
        );

        let mut saw_kinds = std::collections::HashSet::new();
        let mut terrace_sample = None;
        for rz in -12..=12 {
            for rx in -12..=12 {
                for s in generate_region_surreal_surface(42_026, 2_000, rx, rz, biomes) {
                    saw_kinds.insert(format!("{:?}", s.kind));
                    if s.kind == SurrealSurfaceKind::TravertineTerrace && terrace_sample.is_none() {
                        terrace_sample = Some(s);
                    }
                }
            }
        }
        for required in [
            "AeolianWindArch",
            "TravertineTerrace",
            "BasaltOrganForest",
            "FulguriteRibbonArch",
            "PetrifiedSpiral",
            "CanopyBridge",
            "CrystalResonanceSanctum",
            "AncientAetherRing",
        ] {
            assert!(
                saw_kinds.contains(required),
                "expected surreal surface landmark kind {required}, saw {:?}",
                saw_kinds
            );
        }

        if let Some(t) = terrace_sample {
            let cx = t.cx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = t.cz.div_euclid(CHUNK_SIZE_Z as i32);
            let chunk = generate_chunk_with_ceiling(42_026, 2_000, cx, cz);
            let mut floating = 0usize;
            for wy in (t.base_y - 4).max(2)..=(t.base_y + 8).min(CHUNK_SIZE_Y as i32 - 2) {
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let b = chunk.get(lx, wy as usize, lz);
                        if crate::fluids::is_fluid_block(b)
                            && chunk.get(lx, (wy - 1) as usize, lz) == BLOCK_AIR
                        {
                            floating += 1;
                        }
                    }
                }
            }
            assert_eq!(
                floating, 0,
                "travertine terraces must never leave floating fluids"
            );
        }

        // Verify the 4 new surreal overworld biomes appear in world sampling and Sky Isles
        // cluster more densely over sky-affinity regions than non-affinity regions.
        let mut saw_new_biomes = std::collections::HashSet::new();
        for gz in -36..=36 {
            for gx in -36..=36 {
                let b = sample_biome_at(42_026, gx * 180, gz * 180, biomes);
                saw_new_biomes.insert(b.id.as_str());
            }
        }
        for req_id in [
            "aetherwork:sky_drift_highlands",
            "aetherwork:mirrored_salt_terraces",
            "aetherwork:fulgurite_glass_dunes",
            "aetherwork:petrified_titan_graveyard",
        ] {
            assert!(
                saw_new_biomes.contains(req_id),
                "expected surreal overworld biome {req_id} to appear in world sampling"
            );
        }

        let mut aff_regions = 0usize;
        let mut aff_isles = 0usize;
        let mut std_regions = 0usize;
        let mut std_isles = 0usize;
        for rz in -14..=14 {
            for rx in -14..=14 {
                let cx = rx * SKY_ISLE_REGION_SIZE
                    + 36
                    + (hash_3d(42_026 ^ 0x5C11_51E1, rx, 2, rz) * 120.0).round() as i32;
                let cz = rz * SKY_ISLE_REGION_SIZE
                    + 36
                    + (hash_3d(42_026 ^ 0x5C11_51E2, rx, 3, rz) * 120.0).round() as i32;
                if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 72 * 72
                    || volcanic_region_hazard(42_026, cx, cz) >= 0.72
                {
                    continue;
                }
                let bid = sample_biome_at(42_026, cx, cz, biomes).id.as_str();
                let is_aff = matches!(
                    bid,
                    "aetherwork:sky_drift_highlands"
                        | "aetherwork:aether_mist_archipelago"
                        | "aetherwork:aurora_snowfields"
                        | "aetherwork:aether_blossom_meadow"
                        | "aetherwork:jade_waterfall_terraces"
                        | "aetherwork:crystalline_snow_plains"
                );
                let count = generate_region_sky_isles(42_026, 2_000, rx, rz).len();
                if is_aff {
                    aff_regions += 1;
                    aff_isles += count;
                } else {
                    std_regions += 1;
                    std_isles += count;
                }
            }
        }
        assert!(aff_regions > 0 && std_regions > 0);
        let aff_avg = aff_isles as f32 / aff_regions as f32;
        let std_avg = std_isles as f32 / std_regions as f32;
        assert!(
            aff_avg > std_avg,
            "expected higher Sky-Isle density over sky-affinity biomes ({aff_avg:.2} vs {std_avg:.2})"
        );
    }

    #[test]
    fn submerged_biosphere_domes_stay_watertight_with_trees_and_zero_water_leaks() {
        let ceiling = 2_000u32;
        let isles = collect_sky_isles_for_bounds(42_026, ceiling, -2400, 2400, -2400, 2400);
        let dome_summary = isles
            .iter()
            .find(|i| i.dome_height > 0 && i.rx.max(i.rz) >= 9.0)
            .expect("expected at least one submerged biosphere dome in 2k ocean bounds");

        // Reconstruct exact SkyIsleSpec for checking interior coordinates.
        let rx = dome_summary.cx.div_euclid(SKY_ISLE_REGION_SIZE);
        let rz = dome_summary.cz.div_euclid(SKY_ISLE_REGION_SIZE);
        let mut exact_spec = None;
        for dz in -1..=1 {
            for dx in -1..=1 {
                for spec in generate_region_sky_isles(42_026, ceiling, rx + dx, rz + dz) {
                    if spec.cx == dome_summary.cx
                        && spec.cz == dome_summary.cz
                        && spec.dome_h == dome_summary.dome_height
                    {
                        exact_spec = Some(spec);
                    }
                }
            }
        }
        let spec = exact_spec.expect("expected matching SkyIsleSpec for dome summary");
        assert!(
            spec.waterfall.is_none(),
            "submerged biosphere dome must not spawn waterfall"
        );

        // Generate all chunks intersecting the dome.
        let cx0 = spec.min_x.div_euclid(CHUNK_SIZE_X as i32);
        let cx1 = spec.max_x.div_euclid(CHUNK_SIZE_X as i32);
        let cz0 = spec.min_z.div_euclid(CHUNK_SIZE_Z as i32);
        let cz1 = spec.max_z.div_euclid(CHUNK_SIZE_Z as i32);
        let mut chunks = std::collections::BTreeMap::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                chunks.insert(
                    (cx, cz),
                    generate_chunk_with_ceiling(42_026, ceiling, cx, cz),
                );
            }
        }
        let get_w = |wx: i32, wy: i32, wz: i32| -> u16 {
            let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
            let lx = wx.rem_euclid(CHUNK_SIZE_X as i32) as usize;
            let lz = wz.rem_euclid(CHUNK_SIZE_Z as i32) as usize;
            chunks
                .get(&(cx, cz))
                .map(|c| c.get(lx, wy as usize, lz))
                .unwrap_or(BLOCK_AIR)
        };

        let mut glass_count = 0usize;
        let mut brass_count = 0usize;
        let mut solar_count = 0usize;
        let mut air_count = 0usize;
        let mut wood_or_leaf_count = 0usize;
        let mut water_leaks = 0usize;
        let mut floating_fluids = 0usize;

        for wz in spec.min_z..=spec.max_z {
            for wx in spec.min_x..=spec.max_x {
                for wy in (spec.top_y - 2).max(2)
                    ..=(spec.top_y + spec.dome_h + 2).min(CHUNK_SIZE_Y as i32 - 2)
                {
                    let b = get_w(wx, wy, wz);
                    match b {
                        BLOCK_AETHER_GLASS => glass_count += 1,
                        BLOCK_BRASS_CASING => brass_count += 1,
                        BLOCK_SOLAR_AETHER_CRYSTAL => solar_count += 1,
                        BLOCK_TIMBER_LOG | BLOCK_LEAF_FOLIAGE | BLOCK_CHERRY_LEAVES
                        | BLOCK_PINE_LEAVES | BLOCK_MAPLE_LEAVES => {
                            if sky_isle_is_dome_interior(42_026, &spec, wx, wy, wz) {
                                wood_or_leaf_count += 1;
                            }
                        }
                        _ => {}
                    }
                    if sky_isle_is_dome_interior(42_026, &spec, wx, wy, wz) {
                        if b == BLOCK_AIR {
                            air_count += 1;
                            for (dx, dy, dz) in [
                                (1, 0, 0),
                                (-1, 0, 0),
                                (0, 1, 0),
                                (0, -1, 0),
                                (0, 0, 1),
                                (0, 0, -1),
                            ] {
                                if crate::world::is_water_block(get_w(wx + dx, wy + dy, wz + dz)) {
                                    water_leaks += 1;
                                }
                            }
                        }
                    }
                    if crate::fluids::is_fluid_block(b) && get_w(wx, wy - 1, wz) == BLOCK_AIR {
                        floating_fluids += 1;
                    }
                }
            }
        }
        assert!(
            glass_count > 50,
            "dome must build glass shell (got {glass_count})"
        );
        assert!(
            brass_count > 20,
            "dome must build brass ribs & bezel (got {brass_count})"
        );
        assert!(
            solar_count > 0,
            "dome must build solar crystal oculus/beacons"
        );
        assert!(air_count > 50, "dome interior must contain dry air");
        assert!(
            wood_or_leaf_count > 0 || spec.trees.is_empty(),
            "dome must keep intact trees inside its interior"
        );
        assert_eq!(
            water_leaks, 0,
            "submerged biosphere dome leaked ocean water into interior air"
        );
        assert_eq!(
            floating_fluids, 0,
            "submerged biosphere dome left floating fluids"
        );
    }

    #[test]
    fn ancient_ring_remnants_stamp_beveled_marine_and_overworld_structures_cleanly() {
        let ceiling = 2_000u32;
        let biomes = builtin_biomes();
        let marine = collect_marine_landmarks_for_bounds(42_026, ceiling, -3200, 3200, -3200, 3200);
        let sea_ring = marine
            .iter()
            .find(|m| m.kind == MarineLandmarkKind::SunkenTidalRing)
            .expect("expected a SunkenTidalRing marine landmark");
        let sr_cx0 = (sea_ring.cx - 14).div_euclid(CHUNK_SIZE_X as i32);
        let sr_cx1 = (sea_ring.cx + 14).div_euclid(CHUNK_SIZE_X as i32);
        let sr_cz0 = (sea_ring.cz - 14).div_euclid(CHUNK_SIZE_Z as i32);
        let sr_cz1 = (sea_ring.cz + 14).div_euclid(CHUNK_SIZE_Z as i32);
        let mut s_brass = 0usize;
        let mut s_stone = 0usize;
        let mut s_glass = 0usize;
        let mut s_crystal = 0usize;
        let mut s_floating = 0usize;
        for cz in sr_cz0..=sr_cz1 {
            for cx in sr_cx0..=sr_cx1 {
                let ch = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
                for wy in (sea_ring.floor_y.max(2))
                    ..=(sea_ring.sea_y + sea_ring.height + 16).min(CHUNK_SIZE_Y as i32 - 2)
                {
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            let b = ch.get(lx, wy as usize, lz);
                            match b {
                                BLOCK_BRASS_CASING => s_brass += 1,
                                BLOCK_SANDSTONE_CARVED => s_stone += 1,
                                BLOCK_AETHER_GLASS => s_glass += 1,
                                x if crate::world::is_aether_crystal_block(x) => s_crystal += 1,
                                _ => {}
                            }
                            if crate::fluids::is_fluid_block(b)
                                && ch.get(lx, (wy - 1) as usize, lz) == BLOCK_AIR
                            {
                                s_floating += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(s_brass > 10 && s_stone > 20 && s_glass > 0 && s_crystal > 0, "SunkenTidalRing missing sculpted materials (brass={s_brass}, stone={s_stone}, glass={s_glass}, crystal={s_crystal})");
        assert_eq!(
            s_floating, 0,
            "SunkenTidalRing must not leave floating fluids"
        );

        let mut land_ring = None;
        'find_land: for rz in -12..=12 {
            for rx in -12..=12 {
                for s in generate_region_surreal_surface(42_026, ceiling, rx, rz, biomes) {
                    if s.kind == SurrealSurfaceKind::AncientAetherRing {
                        land_ring = Some(s);
                        break 'find_land;
                    }
                }
            }
        }
        let lr = land_ring.expect("expected an AncientAetherRing overworld remnant");
        let lr_cx0 = lr.min_x.div_euclid(CHUNK_SIZE_X as i32);
        let lr_cx1 = lr.max_x.div_euclid(CHUNK_SIZE_X as i32);
        let lr_cz0 = lr.min_z.div_euclid(CHUNK_SIZE_Z as i32);
        let lr_cz1 = lr.max_z.div_euclid(CHUNK_SIZE_Z as i32);
        let mut l_brass = 0usize;
        let mut l_stone = 0usize;
        let mut l_glass = 0usize;
        let mut l_crystal = 0usize;
        let mut l_floating = 0usize;
        for cz in lr_cz0..=lr_cz1 {
            for cx in lr_cx0..=lr_cx1 {
                let ch = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
                for wy in (lr.base_y - 4).max(2)
                    ..=(lr.base_y + lr.arch_h + 14).min(CHUNK_SIZE_Y as i32 - 2)
                {
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            let b = ch.get(lx, wy as usize, lz);
                            match b {
                                BLOCK_BRASS_CASING => l_brass += 1,
                                BLOCK_SANDSTONE_CARVED | BLOCK_STORM_SLATE => l_stone += 1,
                                BLOCK_AETHER_GLASS => l_glass += 1,
                                x if crate::world::is_aether_crystal_block(x) => l_crystal += 1,
                                _ => {}
                            }
                            if crate::fluids::is_fluid_block(b)
                                && ch.get(lx, (wy - 1) as usize, lz) == BLOCK_AIR
                            {
                                l_floating += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(l_brass > 10 && l_stone > 20 && l_glass > 0 && l_crystal > 0, "AncientAetherRing missing sculpted materials (brass={l_brass}, stone={l_stone}, glass={l_glass}, crystal={l_crystal})");
        assert_eq!(
            l_floating, 0,
            "AncientAetherRing must not leave floating fluids"
        );
    }

    #[test]
    fn sunken_sea_towers_descend_to_seafloor_with_watertight_chambers_and_base_plinth() {
        use std::collections::HashMap;
        let seed = 42_026_u64;
        let ceiling = 2_000_u32;
        let landmarks =
            collect_marine_landmarks_for_bounds(seed, ceiling, -3_072, 3_072, -3_072, 3_072);
        let tower = landmarks
            .into_iter()
            .find(|m| {
                matches!(m.kind, MarineLandmarkKind::BasaltSeaStack) && m.sea_y - m.floor_y >= 20
            })
            .expect("expected a deep BasaltSeaStack sunken tower under ceiling 2000");

        let pad = (tower.radius * 1.85 + 5.0).ceil() as i32;
        let min_x = tower.cx - pad;
        let max_x = tower.cx + pad;
        let min_z = tower.cz - pad;
        let max_z = tower.cz + pad;
        let cx0 = min_x.div_euclid(CHUNK_SIZE_X as i32);
        let cx1 = max_x.div_euclid(CHUNK_SIZE_X as i32);
        let cz0 = min_z.div_euclid(CHUNK_SIZE_Z as i32);
        let cz1 = max_z.div_euclid(CHUNK_SIZE_Z as i32);

        let mut chunks: HashMap<(i32, i32), VoxelChunk> = HashMap::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                chunks.insert((cx, cz), generate_chunk_with_ceiling(seed, ceiling, cx, cz));
            }
        }
        let get_w = |wx: i32, wy: i32, wz: i32| -> u16 {
            if wy < 0 || wy >= CHUNK_SIZE_Y as i32 {
                return BLOCK_AIR;
            }
            let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
            let lx = wx.rem_euclid(CHUNK_SIZE_X as i32) as usize;
            let lz = wz.rem_euclid(CHUNK_SIZE_Z as i32) as usize;
            chunks
                .get(&(cx, cz))
                .map(|c| c.get(lx, wy as usize, lz))
                .unwrap_or(BLOCK_AIR)
        };

        let mid_y = (tower.sea_y + tower.floor_y) / 2;
        let mut saw_brass = 0usize;
        let mut saw_glass = 0usize;
        let mut saw_crystal = 0usize;
        let mut air_water_leaks = 0usize;
        let mut floating_fluids = 0usize;

        for wy in tower.floor_y..=(tower.sea_y + tower.height) {
            let mut solid_on_layer = 0usize;
            for wz in min_z..=max_z {
                for wx in min_x..=max_x {
                    let b = get_w(wx, wy, wz);
                    if b == BLOCK_BRASS_CASING {
                        saw_brass += 1;
                    } else if b == BLOCK_AETHER_GLASS {
                        saw_glass += 1;
                    } else if crate::world::is_aether_crystal_block(b) {
                        saw_crystal += 1;
                    }
                    if b != BLOCK_AIR && !crate::fluids::is_fluid_block(b) {
                        solid_on_layer += 1;
                    }
                    if wy > tower.floor_y
                        && crate::fluids::is_fluid_block(b)
                        && get_w(wx, wy - 1, wz) == BLOCK_AIR
                    {
                        floating_fluids += 1;
                    }
                    if wy >= tower.floor_y + 2 && wy < tower.sea_y && b == BLOCK_AIR {
                        for (ox, oy, oz) in [
                            (1, 0, 0),
                            (-1, 0, 0),
                            (0, 0, 1),
                            (0, 0, -1),
                            (0, 1, 0),
                            (0, -1, 0),
                        ] {
                            let nb = get_w(wx + ox, wy + oy, wz + oz);
                            if nb == BLOCK_WATER {
                                air_water_leaks += 1;
                            }
                        }
                    }
                }
            }
            if wy <= tower.sea_y + 2 {
                assert!(
                    solid_on_layer > 0,
                    "sunken tower disconnected at y={wy} (floor_y={}, mid_y={mid_y}, sea_y={})",
                    tower.floor_y,
                    tower.sea_y
                );
            }
        }
        assert!(
            saw_brass > 0 && saw_glass > 0 && saw_crystal > 0,
            "sunken tower missing architectural materials (brass={saw_brass}, glass={saw_glass}, crystal={saw_crystal})"
        );
        assert_eq!(
            air_water_leaks, 0,
            "sunken tower chambers must be watertight below sea_y"
        );
        assert_eq!(
            floating_fluids, 0,
            "sunken tower must not leave floating fluids"
        );
    }

    #[test]
    fn precursor_city_ruins_and_drowned_arcologies_stamp_cleanly_without_leaks() {
        use std::collections::HashMap;
        let seed = 42_026_u64;
        let ceiling = 2_000_u32;
        let biomes = builtin_biomes();

        // 1. Overworld Precursor city/infrastructure ruins stamp Precursor materials without floating fluids.
        let surface = collect_surreal_surface_for_bounds(
            seed,
            ceiling,
            -3_072,
            3_072,
            -3_072,
            3_072,
            biomes,
            &[],
        );
        let mut saw_surface_kinds = [false; 4];
        for lm in &surface {
            let idx = match lm.kind {
                SurrealSurfaceLodKind::PrecursorCity => 0,
                SurrealSurfaceLodKind::PrecursorTower => 1,
                SurrealSurfaceLodKind::PrecursorViaduct => 2,
                SurrealSurfaceLodKind::PrecursorRelay => 3,
                _ => continue,
            };
            if saw_surface_kinds[idx] {
                continue;
            }
            saw_surface_kinds[idx] = true;
            let cx0 = (lm.cx - lm.half_span.ceil() as i32 - 8).div_euclid(CHUNK_SIZE_X as i32);
            let cx1 = (lm.cx + lm.half_span.ceil() as i32 + 8).div_euclid(CHUNK_SIZE_X as i32);
            let cz0 = (lm.cz - lm.half_span.ceil() as i32 - 8).div_euclid(CHUNK_SIZE_Z as i32);
            let cz1 = (lm.cz + lm.half_span.ceil() as i32 + 8).div_euclid(CHUNK_SIZE_Z as i32);
            let mut fc = 0usize;
            let mut al = 0usize;
            let mut sc = 0usize;
            let mut floating = 0usize;
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    let ch = generate_chunk_with_ceiling(seed, ceiling, cx, cz);
                    for wy in (lm.base_y - 4).max(2)..=(lm.top_y + 12).min(CHUNK_SIZE_Y as i32 - 2)
                    {
                        for lz in 0..CHUNK_SIZE_Z {
                            for lx in 0..CHUNK_SIZE_X {
                                let b = ch.get(lx, wy as usize, lz);
                                match b {
                                    BLOCK_FERROCRETE => fc += 1,
                                    BLOCK_PRECURSOR_ALLOY => al += 1,
                                    BLOCK_SURGE_CONDUIT => sc += 1,
                                    _ => {}
                                }
                                if crate::fluids::is_fluid_block(b)
                                    && ch.get(lx, (wy - 1) as usize, lz) == BLOCK_AIR
                                {
                                    floating += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                fc > 0 && al > 0 && sc > 0,
                "Precursor surface landmark {:?} missing blocks (fc={fc}, al={al}, sc={sc})",
                lm.kind
            );
            assert_eq!(
                floating, 0,
                "Precursor surface landmark {:?} left floating fluids",
                lm.kind
            );
        }
        assert!(
            saw_surface_kinds.iter().all(|&x| x),
            "expected all 4 Precursor overworld landmark kinds under ceiling 2000, saw {saw_surface_kinds:?}"
        );

        // 2. Marine DrownedArcologySpan descends solidly to floor_y with 0 underwater air leaks.
        let marine =
            collect_marine_landmarks_for_bounds(seed, ceiling, -4_096, 4_096, -4_096, 4_096);
        let span = marine
            .into_iter()
            .find(|m| {
                matches!(m.kind, MarineLandmarkKind::DrownedArcologySpan)
                    && m.sea_y - m.floor_y >= 16
            })
            .expect("expected a deep DrownedArcologySpan under ceiling 2000");
        let pad = (span.radius * 1.9 + 6.0).ceil() as i32;
        let min_x = span.cx - pad;
        let max_x = span.cx + pad;
        let min_z = span.cz - pad;
        let max_z = span.cz + pad;
        let cx0 = min_x.div_euclid(CHUNK_SIZE_X as i32);
        let cx1 = max_x.div_euclid(CHUNK_SIZE_X as i32);
        let cz0 = min_z.div_euclid(CHUNK_SIZE_Z as i32);
        let cz1 = max_z.div_euclid(CHUNK_SIZE_Z as i32);
        let mut chunks: HashMap<(i32, i32), VoxelChunk> = HashMap::new();
        for cz in cz0..=cz1 {
            for cx in cx0..=cx1 {
                chunks.insert((cx, cz), generate_chunk_with_ceiling(seed, ceiling, cx, cz));
            }
        }
        let get_w = |wx: i32, wy: i32, wz: i32| -> u16 {
            if wy < 0 || wy >= CHUNK_SIZE_Y as i32 {
                return BLOCK_AIR;
            }
            let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
            let lx = wx.rem_euclid(CHUNK_SIZE_X as i32) as usize;
            let lz = wz.rem_euclid(CHUNK_SIZE_Z as i32) as usize;
            chunks
                .get(&(cx, cz))
                .map(|c| c.get(lx, wy as usize, lz))
                .unwrap_or(BLOCK_AIR)
        };
        let mut fc = 0usize;
        let mut ag = 0usize;
        let mut sc = 0usize;
        let mut leaks = 0usize;
        let mut floating = 0usize;
        for wy in span.floor_y..=(span.sea_y + span.height) {
            let mut solid_on_layer = 0usize;
            for wz in min_z..=max_z {
                for wx in min_x..=max_x {
                    let b = get_w(wx, wy, wz);
                    match b {
                        BLOCK_FERROCRETE => fc += 1,
                        BLOCK_ARCOLOGY_GLASS => ag += 1,
                        BLOCK_SURGE_CONDUIT => sc += 1,
                        _ => {}
                    }
                    if b != BLOCK_AIR && !crate::fluids::is_fluid_block(b) {
                        solid_on_layer += 1;
                    }
                    if wy > span.floor_y
                        && crate::fluids::is_fluid_block(b)
                        && get_w(wx, wy - 1, wz) == BLOCK_AIR
                    {
                        floating += 1;
                    }
                    if wy >= span.floor_y + 2 && wy < span.sea_y && b == BLOCK_AIR {
                        for (ox, oy, oz) in [
                            (1, 0, 0),
                            (-1, 0, 0),
                            (0, 0, 1),
                            (0, 0, -1),
                            (0, 1, 0),
                            (0, -1, 0),
                        ] {
                            if get_w(wx + ox, wy + oy, wz + oz) == BLOCK_WATER {
                                leaks += 1;
                            }
                        }
                    }
                }
            }
            if wy <= span.sea_y + 2 {
                assert!(
                    solid_on_layer > 0,
                    "DrownedArcologySpan disconnected at y={wy}"
                );
            }
        }
        assert!(
            fc > 0 && ag > 0 && sc > 0,
            "DrownedArcologySpan missing materials (fc={fc}, ag={ag}, sc={sc})"
        );
        assert_eq!(
            leaks, 0,
            "DrownedArcologySpan must have zero air-water leaks below sea_y"
        );
        assert_eq!(
            floating, 0,
            "DrownedArcologySpan must leave zero floating fluids"
        );
    }

    #[test]
    fn travertine_terrace_bottom_up_tiers_never_leak_or_float() {
        let spec = SurrealSurfaceSpec {
            kind: SurrealSurfaceKind::TravertineTerrace,
            cx: 0,
            cz: 0,
            base_y: 40,
            span: 18,
            arch_h: 4,
            angle: 0.0,
            tiers: 5,
            use_redwood: false,
            min_x: -28,
            max_x: 28,
            min_z: -28,
            max_z: 28,
        };
        let mut chunks = std::collections::HashMap::new();
        for cz in -2..=2 {
            for cx in -2..=2 {
                let mut ch = VoxelChunk::new_empty(cx, cz);
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        for wy in 0..=36 {
                            ch.set(lx, wy, lz, BLOCK_STORM_SLATE);
                        }
                    }
                }
                stamp_surreal_surface_landmark(42_026, 2_000, &mut ch, &spec);
                chunks.insert((cx, cz), ch);
            }
        }
        let get_w = |wx: i32, wy: i32, wz: i32| -> u16 {
            let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
            let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
            let lx = wx.rem_euclid(CHUNK_SIZE_X as i32) as usize;
            let lz = wz.rem_euclid(CHUNK_SIZE_Z as i32) as usize;
            chunks
                .get(&(cx, cz))
                .map(|c| c.get(lx, wy as usize, lz))
                .unwrap_or(BLOCK_AIR)
        };
        let mut water_cells = 0usize;
        for wy in 35..=48 {
            for wz in -28..=28 {
                for wx in -28..=28 {
                    let b = get_w(wx, wy, wz);
                    if !crate::world::is_water_block(b) {
                        continue;
                    }
                    water_cells += 1;
                    assert_ne!(
                        get_w(wx, wy - 1, wz),
                        BLOCK_AIR,
                        "TravertineTerrace water floating at ({wx},{wy},{wz})"
                    );
                    for (ox, oz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        assert_ne!(
                            get_w(wx + ox, wy, wz + oz),
                            BLOCK_AIR,
                            "TravertineTerrace water leaking sideways at ({wx},{wy},{wz}) toward ({ox},{oz})"
                        );
                    }
                }
            }
        }
        assert!(water_cells > 0, "TravertineTerrace must stamp water pools");
    }
}
