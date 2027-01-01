#![allow(clippy::needless_range_loop)]

//! Core voxel chunk representation, block registry, and procedural world generation.
//!
//! # Role in `engine_core`
//! Defines the canonical [`VoxelChunk`] storage format, block ID constants and property
//! queries (collision, opacity, light emission/attenuation, water levels), RLE
//! serialization, and the deterministic terrain/chunk generation pipeline.
//!
//! # Chunk Layout & Coordinate Spaces
//! - **World coordinates** `(wx, wy, wz)`: `wy` spans `0..CHUNK_SIZE_Y` (`10_240`).
//! - **Chunk coordinates** `(cx, cz)`: `wx.div_euclid(16)`, `wz.div_euclid(16)`.
//! - **Local coordinates** `(lx, ly, lz)`: `lx, lz in 0..16`, `ly in 0..10_240`.
//! - **Sparse vertical sections**: Each [`VoxelChunk`] stores a `Vec<Option<ChunkSection>>`
//!   indexed by section Y `sy = ly / 16` (`0..MAX_SECTIONS_Y`), always trimmed of trailing `None`s.
//!   Absent sections are implicitly
//!   [`BLOCK_AIR`]. Uniform 16×16×16 sections are stored as `ChunkSection::Uniform(id)` (no
//!   allocation), while mixed sections use copy-on-write [`DenseSectionData`] (`Arc<Vec<u16>>`)
//!   indexed in `Y-Z-X` order: `(ry * 16 + lz) * 16 + lx`.
//! - **RLE compression**: [`VoxelChunk::encode_rle`] / [`VoxelChunk::decode_rle`] serialize
//!   sections `0..=max_section_y` as `(block_id, run_len)` pairs, splitting runs at `u16::MAX`
//!   and stripping trailing air runs.
//!
//! # Procedural Terrain Pipeline
//! - `world_ceiling == 0`: strictly flat world at [`FLAT_WORLD_SURFACE_Y`] (`266`).
//! - `world_ceiling in 1..=10_000`: sea level at `world_ceiling / 2`, scaling peaks toward
//!   `world_ceiling` via `soft_clamp_ceiling`.
//! - Pipeline stages: domain-warped continental fBm + per-seed macro landmarks
//!   ([`seed_macro_landmarks`]) -> seamless 256×256m hydraulic/thermal erosion tiles
//!   (26-cell halo, two-tier FIFO cache) -> 4m-stride biome blend lattice -> river carving
//!   ([`crate::waterways`]) -> stratovolcano cones/calderas ([`crate::volcano`]) -> 3D hybrid
//!   cave carving ([`crate::caves`]) -> ore veins & crude-oil/tar-shale pockets -> fluid
//!   sanitization (`sanitize_chunk_fluids`) -> starter outpost, trees, and wild flora.

use crate::caves::{carve_chunk_caves_with_climates_and_rivers, is_cave_air_with_ceiling};
use crate::waterways::{
    collect_rivers_for_bounds_with_ceiling, sample_river_at_with_ceiling,
    sample_river_from_segments, RiverSample, RiverSegment,
};
use crate::{builtin_biomes, sample_biome_at};
use content_loader::{BiomeClimate, BiomeDefPack};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ops::Deref;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Chunk width along the X axis (in blocks).
pub const CHUNK_SIZE_X: usize = 16;
/// Height of a single vertical [`ChunkSection`] (in blocks).
pub const SECTION_SIZE_Y: usize = 16;
/// Maximum world/chunk height along the Y axis (supports up to 10k mountain ceilings).
pub const CHUNK_SIZE_Y: usize = 10_240;
/// Chunk depth along the Z axis (in blocks).
pub const CHUNK_SIZE_Z: usize = 16;
/// Total number of voxels in one 16×16×16 [`ChunkSection`] (`4_096`).
pub const SECTION_VOLUME: usize = CHUNK_SIZE_X * SECTION_SIZE_Y * CHUNK_SIZE_Z;
/// Maximum number of vertical sections per chunk (`640`).
pub const MAX_SECTIONS_Y: usize = CHUNK_SIZE_Y / SECTION_SIZE_Y;
/// Total addressable voxel volume of a full-height chunk (`2_621_440`).
pub const CHUNK_VOLUME: usize = CHUNK_SIZE_X * CHUNK_SIZE_Y * CHUNK_SIZE_Z;

pub const BLOCK_AIR: u16 = 0;
pub const BLOCK_STORM_SLATE: u16 = 1;
pub const BLOCK_RICH_LOAM: u16 = 2;
pub const BLOCK_MEADOW_TURF: u16 = 3;
pub const BLOCK_BRASS_CASING: u16 = 4;
pub const BLOCK_COPPER_COIL: u16 = 5;
pub const BLOCK_AETHER_GLASS: u16 = 6;
pub const BLOCK_WATER: u16 = 7;
pub const BLOCK_CROP_WHEAT: u16 = 8;
pub const BLOCK_PLAYER_BEACON: u16 = 9;
pub const BLOCK_TIMBER_LOG: u16 = 16;
pub const BLOCK_LEAF_FOLIAGE: u16 = 17;
pub const BLOCK_SNOW_LAYER: u16 = 18;
pub const BLOCK_SNOW_DRIFT: u16 = 19;
pub const BLOCK_DESERT_SAND: u16 = 20;
pub const BLOCK_TROPICAL_TURF: u16 = 21;
pub const BLOCK_PERMAFROST_TURF: u16 = 22;
pub const BLOCK_TIMBER_PLANK: u16 = 23;
/// Flowing water levels 7 down to 1 (`24` = level 7, `30` = level 1).
pub const BLOCK_WATER_FLOW_BASE: u16 = 24;
pub const BLOCK_WATER_FLOW_MAX: u16 = 30;
/// Sloped, directional flowing river water.
pub const BLOCK_RIVER_WATER: u16 = 31;
pub const BLOCK_CAVERN_MOSS: u16 = 32;
pub const BLOCK_AETHER_CRYSTAL: u16 = 33;
pub const BLOCK_RIVER_GRAVEL: u16 = 34;
pub const BLOCK_CACTUS: u16 = 35;
pub const BLOCK_BAMBOO: u16 = 36;
pub const BLOCK_CHERRY_LEAVES: u16 = 37;
pub const BLOCK_REDWOOD_LOG: u16 = 38;
pub const BLOCK_RED_SAND: u16 = 39;
pub const BLOCK_VOLCANIC_BASALT: u16 = 40;
pub const BLOCK_MUD_PEAT: u16 = 41;
pub const BLOCK_LAVENDER_TURF: u16 = 42;
pub const BLOCK_PINE_LEAVES: u16 = 43;
pub const BLOCK_MAPLE_LEAVES: u16 = 44;
pub const BLOCK_AETHER_TORCH: u16 = 60;
pub const BLOCK_BRASS_LANTERN: u16 = 61;
pub const BLOCK_COPPER_ORE: u16 = 62;
pub const BLOCK_ZINC_ORE: u16 = 63;
pub const BLOCK_COAL_SEAM: u16 = 64;
pub const BLOCK_IRON_ORE: u16 = 65;
pub const BLOCK_GOLD_ORE: u16 = 66;
pub const BLOCK_AETHERIUM_ORE: u16 = 67;
pub const BLOCK_STORM_REED: u16 = 68;
pub const BLOCK_FROST_BERRY_BUSH: u16 = 69;
pub const BLOCK_WORKBENCH: u16 = 70;
pub const BLOCK_MILLSTONE: u16 = 71;
pub const BLOCK_LOOM: u16 = 72;
pub const BLOCK_MIXER_VAT: u16 = 73;
pub const BLOCK_FURNACE: u16 = 74;
pub const BLOCK_ICE: u16 = 75;
pub const BLOCK_TIMBER_SAPLING: u16 = 76;
pub const BLOCK_CHERRY_SAPLING: u16 = 77;
pub const BLOCK_PINE_SAPLING: u16 = 78;
pub const BLOCK_MAPLE_SAPLING: u16 = 79;
pub const BLOCK_REDWOOD_SAPLING: u16 = 80;
pub const BLOCK_WILDFLOWER_AETHER: u16 = 81;
pub const BLOCK_WILDFLOWER_SUN: u16 = 82;
pub const BLOCK_TALL_GRASS: u16 = 83;
pub const BLOCK_FOREST_FERN: u16 = 84;
pub const BLOCK_WILDFLOWER_ROSE: u16 = 85;
pub const BLOCK_WILDFLOWER_LAVENDER: u16 = 86;
pub const BLOCK_WILD_SHRUB: u16 = 87;
pub const BLOCK_DESERT_SAGE: u16 = 88;
pub const BLOCK_PRICKLY_PEAR: u16 = 89;
pub const BLOCK_GLOW_MUSHROOM: u16 = 90;
pub const BLOCK_RED_TOADSTOOL: u16 = 91;
pub const BLOCK_TROPICAL_HIBISCUS: u16 = 92;
pub const BLOCK_DRIPSTONE: u16 = 93;
pub const BLOCK_STALACTITE: u16 = 94;
pub const BLOCK_MAGMA_CRUST: u16 = 95;
pub const BLOCK_MYCELIUM_TURF: u16 = 96;
pub const BLOCK_GLOW_VINE: u16 = 97;
pub const BLOCK_AMBER_RESIN: u16 = 98;
pub const BLOCK_SALT_CRYSTAL: u16 = 99;
pub const BLOCK_OBSIDIAN_GLASS: u16 = 100;
pub const BLOCK_GLOW_LICHEN: u16 = 101;
pub const BLOCK_SANDSTONE_CARVED: u16 = 102;
pub const BLOCK_SULFUR_CRUST: u16 = 103;
/// Floating pink Healing Crystal station block (restores party Kin HP via 6 orb slots).
pub const BLOCK_HEALING_CRYSTAL: u16 = 104;
/// Tier 1 Timber Chest storage block (27 slots).
pub const BLOCK_CHEST_WOOD: u16 = 105;
/// Tier 2 Copper Chest storage block (36 slots).
pub const BLOCK_CHEST_COPPER: u16 = 106;
/// Tier 3 Iron Chest storage block (45 slots).
pub const BLOCK_CHEST_IRON: u16 = 107;
/// Tier 4 Brass Clockwork Chest storage block (54 slots).
pub const BLOCK_CHEST_BRASS: u16 = 108;
/// Tier 5 Aetherium Vault Chest storage block (63 slots).
pub const BLOCK_CHEST_AETHERIUM: u16 = 109;
/// Rotational shaft block for transmitting kinetic power.
pub const BLOCK_SHAFT: u16 = 110;
/// Small cogwheel block (`1:1` adjacent / `2:1` diagonal gearing).
pub const BLOCK_COGWHEEL: u16 = 111;
/// Large cogwheel block (`1:1` adjacent / `1:2` diagonal gearing).
pub const BLOCK_LARGE_COGWHEEL: u16 = 112;
/// 90-degree kinetic gearbox block.
pub const BLOCK_GEARBOX: u16 = 113;
/// Kinetic clutch block (disconnects downstream network when disengaged).
pub const BLOCK_CLUTCH: u16 = 114;
/// Kinetic gearshift block (reverses downstream rotation when active).
pub const BLOCK_GEARSHIFT: u16 = 115;
/// Windmill bearing kinetic source block.
pub const BLOCK_WINDMILL_BEARING: u16 = 116;
/// Water wheel kinetic source block.
pub const BLOCK_WATER_WHEEL: u16 = 117;
/// Steam boiler / engine kinetic source block.
pub const BLOCK_STEAM_BOILER: u16 = 118;
/// Kinetic-to-electrical dynamo consumer block (T1 basic 1×1×1 model).
pub const BLOCK_KINETIC_DYNAMO: u16 = 119;
/// Upgraded 2×2×2 T2 industrial kinetic dynamo (higher wattage & KU capacity).
pub const BLOCK_KINETIC_DYNAMO_T2: u16 = 147;
/// Refractory brick casing used to build variable-size Crucible Foundry multiblocks.
pub const BLOCK_REFRACTORY_BRICK: u16 = 148;
/// Crucible Foundry multiblock controller (melts ores, alloys metals, tracks temperature/fuel).
pub const BLOCK_CRUCIBLE_CORE: u16 = 149;
/// Molten metal pour spout mounted against a Crucible Foundry (feeds tables, basins, and pipes).
pub const BLOCK_CRUCIBLE_SPOUT: u16 = 150;
/// Single-ingot casting table (`144 mB` mold) that cools molten metal into ingots.
pub const BLOCK_CASTING_TABLE: u16 = 151;
/// Bulk casting basin (`1,296 mB` = 9 ingots) for large alloy and metal pours.
pub const BLOCK_CASTING_BASIN: u16 = 152;
/// Belt-fed kinetic crushing mill that pulverizes ores and coal into dust.
pub const BLOCK_CRUSHING_MILL: u16 = 153;
/// Tin ore vein (shallow-to-mid strata; alloyed with copper to make bronze).
pub const BLOCK_TIN_ORE: u16 = 154;
/// Silver ore vein (mid-to-deep strata; alloyed with gold to make electrum).
pub const BLOCK_SILVER_ORE: u16 = 155;
/// Lead ore vein (mid-to-deep dense strata; industrial shielding and batteries).
pub const BLOCK_LEAD_ORE: u16 = 156;
/// Bauxite / aluminum ore vein (shallow-to-mid strata; lightweight structural metal).
pub const BLOCK_ALUMINUM_ORE: u16 = 157;
/// Tinker's Assembly Bench for assembling, repairing, and augmenting modular tools.
pub const BLOCK_FORGE_ANVIL: u16 = 158;
/// Viscous underground crude oil reservoir block (pumpable into pipes for distillation).
pub const BLOCK_CRUDE_OIL: u16 = 159;
/// Oil-bearing tar shale rock surrounding crude oil reservoirs.
pub const BLOCK_TAR_SHALE: u16 = 160;
/// Fractional distillation still (crude oil + heat/steam -> refined fuel, bitumen, naphtha, CO2).
pub const BLOCK_DISTILLATION_STILL: u16 = 161;
/// Molten lava source block (incandescent hazard; cools to Obsidian on water contact).
pub const BLOCK_LAVA: u16 = 162;
/// Flowing molten lava base (`163` = level 3 down to `165` = level 1; sluggish 3-step spread).
pub const BLOCK_LAVA_FLOW_BASE: u16 = 163;
/// Lowest-level flowing molten lava block (`level 1`).
pub const BLOCK_LAVA_FLOW_MAX: u16 = 165;
/// Flowing viscous crude oil base (`166` = level 4 down to `169` = level 1; 4-step spread).
pub const BLOCK_CRUDE_OIL_FLOW_BASE: u16 = 166;
/// Lowest-level flowing crude oil block (`level 1`).
pub const BLOCK_CRUDE_OIL_FLOW_MAX: u16 = 169;
/// Luminous hanging vine with rose-gold and cyan sky-bell blossoms draping beneath floating isles and ancient boughs.
pub const BLOCK_SKY_BLOSSOM_VINE: u16 = 170;
/// Gnarled mossy woody root hanging in tapering curtains beneath floating landmasses and giant tree limbs.
pub const BLOCK_DRIFT_ROOT: u16 = 171;
/// Tall submerged multi-block Aether Kelp frond swaying in emerald ocean shelves.
pub const BLOCK_KELP_FROND: u16 = 172;
/// Submerged Sea Meadow Grass cluster blanketing warm shoals, lagoons, and rivers.
pub const BLOCK_SEAGRASS_TUFT: u16 = 173;
/// Vibrant branching crystalline Prism Coral growing across sunlit shallow reefs.
pub const BLOCK_PRISM_CORAL: u16 = 174;
/// Deep-sea bioluminescent Abyssal Sea-Anemone lighting trenches and hydrothermal rims.
pub const BLOCK_ABYSSAL_ANEMONE: u16 = 175;
/// Broad floating Sun-Lotus Pad resting atop calm lakes, fens, and river backwaters.
pub const BLOCK_LOTUS_PAD: u16 = 176;
/// Solid volcanic seafloor Hydrothermal Vent chimney emitting warm mineral light.
pub const BLOCK_THERMAL_VENT: u16 = 177;
/// Unbreakable primordial planetary crust sealing the bottom layer (`y = 0`) of every world.
pub const BLOCK_MANTLETITE: u16 = 178;
/// Sculpted multi-shape faceted Aether Crystal spire needle that stacks vertically or hangs.
pub const BLOCK_AETHER_CRYSTAL_SPIRE: u16 = 179;
/// Sculpted multi-shape prismatic Aether Crystal geode druse / rosette cluster.
pub const BLOCK_AETHER_CRYSTAL_CLUSTER: u16 = 180;
/// Translucent warm golden Helios Amber Aether Crystal cube used in solarpunk domes and shrines.
pub const BLOCK_SOLAR_AETHER_CRYSTAL: u16 = 181;
/// Translucent deep royal Umbral Violet Aether Crystal cube found in deep rifts and sky keels.
pub const BLOCK_VOID_AETHER_CRYSTAL: u16 = 182;
/// Weathered reinforced pre-Surge architectural concrete found in Precursor city ruins.
pub const BLOCK_FERROCRETE: u16 = 183;
/// Riveted gunmetal-titanium Precursor structural girder and bulkhead plating.
pub const BLOCK_PRECURSOR_ALLOY: u16 = 184;
/// Tinted translucent mullioned Precursor skyscraper and arcology curtain glass.
pub const BLOCK_ARCOLOGY_GLASS: u16 = 185;
/// Residual teal-amber Aether power trunking salvaged from Precursor ruins and vaults.
pub const BLOCK_SURGE_CONDUIT: u16 = 186;
/// Cracked mossy geometric tilework forming Precursor boulevards, plazas, and transit decks.
pub const BLOCK_PRECURSOR_PAVING: u16 = 187;
/// Mechanical belt pulley / span block.
pub const BLOCK_MECHANICAL_BELT: u16 = 120;
/// Vertical gravity chute block.
pub const BLOCK_CHUTE: u16 = 121;
/// Chest/belt item funnel block.
pub const BLOCK_FUNNEL: u16 = 122;
/// Mechanical press kinetic processing block.
pub const BLOCK_MECHANICAL_PRESS: u16 = 123;
/// Mechanical saw kinetic processing block.
pub const BLOCK_MECHANICAL_SAW: u16 = 124;
/// Encased fan kinetic processing block.
pub const BLOCK_ENCASED_FAN: u16 = 125;
/// Cream canvas windmill sail block used to build rotating windmill blades.
pub const BLOCK_WINDMILL_SAIL: u16 = 126;
/// Force field generator emitter block.
pub const BLOCK_FORCE_FIELD_EMITTER: u16 = 127;
/// Storm lightning rod block that captures lightning strikes to charge the grid battery.
pub const BLOCK_LIGHTNING_ROD: u16 = 128;
/// Vertical conveyor lift block with configurable height (2..=20) and reversible flow.
pub const BLOCK_CONVEYOR_LIFT: u16 = 129;
/// Mechanical mixer kinetic processing block (works standalone or over conveyor belts).
pub const BLOCK_MECHANICAL_MIXER: u16 = 130;
/// 3×1×2 tunnel food oven with internal kinetic belt, fuel/grid heating, and configurable speed & temperature.
pub const BLOCK_FOOD_OVEN: u16 = 131;
/// Copper fluid/gas pipe (low pressure limit, moderate flow).
pub const BLOCK_PIPE_COPPER: u16 = 132;
/// Iron fluid/gas pipe (medium pressure limit, higher flow).
pub const BLOCK_PIPE_IRON: u16 = 133;
/// Brass fluid/gas pipe (high pressure limit, high flow).
pub const BLOCK_PIPE_BRASS: u16 = 134;
/// Kinetic mechanical pump that draws water into connected pipes.
pub const BLOCK_MECHANICAL_PUMP: u16 = 135;
/// Structural casing block used to build variable-size multiblock boilers.
pub const BLOCK_BOILER_CASING: u16 = 136;
/// Multiblock high-pressure steam boiler controller.
pub const BLOCK_MULTIBLOCK_BOILER: u16 = 137;
/// Pressurized steam tank (explodes violently if overpressured).
pub const BLOCK_PRESSURE_TANK: u16 = 138;
/// High-output kinetic steam turbine driven by piped steam (T1 basic model).
pub const BLOCK_STEAM_TURBINE: u16 = 139;
/// Upgraded high-pressure T2 steam turbine (larger output, steam capacity, and dual exhaust).
pub const BLOCK_STEAM_TURBINE_T2: u16 = 146;
/// Exhaust capture tank for boiler CO2 emissions.
pub const BLOCK_EXHAUST_TANK: u16 = 140;
/// Active CO2 exhaust filter/scrubber attachment.
pub const BLOCK_CO2_FILTER: u16 = 141;
/// Inline shutoff valve that blocks or allows fluid/gas flow when toggled.
pub const BLOCK_PIPE_VALVE: u16 = 142;
/// Inline one-way check valve with live flow-rate metering sight glass.
pub const BLOCK_PIPE_FLOW_METER: u16 = 143;
/// Inline one-way pressure regulator that caps downstream PSI to a configurable setpoint.
pub const BLOCK_PIPE_REGULATOR: u16 = 144;
/// Inline centrifugal flow governor that caps throughput (mB/tick) to a configurable setpoint.
pub const BLOCK_PIPE_GOVERNOR: u16 = 145;

/// Returns `true` if `id` is any kinetic mechanism or belt-logistics block.
#[inline]
pub fn is_kinetic_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_KINETIC)
}

/// Returns `true` if `id` is any tiered fluid/gas pipe or inline control fitting block.
#[inline]
pub fn is_pipe_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_PIPE)
}

/// Returns `true` if `id` is any block that a fluid/gas pipe visually and logically connects to.
#[inline]
pub fn is_fluid_network_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_FLUID_NET)
}

/// Returns `true` if `id` is any Crucible Foundry or casting block.
#[inline]
pub fn is_foundry_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_FOUNDRY)
}

/// Returns `true` if `id` is any tiered storage chest block.
#[inline]
pub fn is_chest_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_CHEST)
}

/// Default deterministic world seed used when none is specified.
pub const DEFAULT_WORLD_SEED: u64 = 42_026;
/// Minimum world ceiling (`0` = flat world mode).
pub const MIN_WORLD_CEILING: u32 = 0;
/// Maximum supported world ceiling (`10_000` blocks).
pub const MAX_WORLD_CEILING: u32 = 10_000;
/// Default world ceiling (`2_000` blocks, placing sea level at `1_000`).
pub const DEFAULT_WORLD_CEILING: u32 = 2_000;
/// Default sea level Y coordinate for [`DEFAULT_WORLD_CEILING`].
pub const SEA_LEVEL_Y: i32 = (DEFAULT_WORLD_CEILING as i32) / 2;
/// Surface Y coordinate used everywhere when `world_ceiling == 0` (flat world mode).
pub const FLAT_WORLD_SURFACE_Y: i32 = 266;

/// Clamps `ceiling` into `[MIN_WORLD_CEILING, MAX_WORLD_CEILING]`.
#[inline]
pub fn clamp_world_ceiling(ceiling: u32) -> u32 {
    ceiling.clamp(MIN_WORLD_CEILING, MAX_WORLD_CEILING)
}

/// Returns the sea-level Y coordinate for `world_ceiling` (`FLAT_WORLD_SURFACE_Y` when `0`,
/// otherwise `world_ceiling / 2` clamped to `[24, CHUNK_SIZE_Y / 2]`).
#[inline]
pub fn sea_level_for_ceiling(world_ceiling: u32) -> i32 {
    let c = clamp_world_ceiling(world_ceiling);
    if c == 0 {
        FLAT_WORLD_SURFACE_Y
    } else {
        ((c as i32) / 2).clamp(24, (CHUNK_SIZE_Y as i32) / 2)
    }
}

/// Formats a world ceiling value for UI/CLI display (e.g. `"FLAT (0)"`, `"2K"`, `"10K"`).
pub fn format_world_ceiling(ceiling: u32) -> String {
    let c = clamp_world_ceiling(ceiling);
    if c == 0 {
        "FLAT (0)".to_string()
    } else if c % 1_000 == 0 {
        format!("{}K", c / 1_000)
    } else {
        format!("{c}")
    }
}

/// Parses a ceiling string (`"flat"`, `"none"`, `"2k"`, `"10000"`) and clamps it to valid bounds.
pub fn parse_world_ceiling_str(raw: &str) -> Option<u32> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    if matches!(s.as_str(), "flat" | "none") {
        return Some(MIN_WORLD_CEILING);
    }
    if let Some(prefix) = s.strip_suffix('k') {
        if let Ok(n) = prefix.trim().parse::<f64>() {
            if n.is_finite() && n >= 0.0 {
                return Some(clamp_world_ceiling((n * 1_000.0).round() as u32));
            }
        }
        return None;
    }
    s.parse::<u32>().ok().map(clamp_world_ceiling)
}

/// Parses a seed string (`"random"`, `"0x..."`, decimal `u64`, or arbitrary text hashed via FNV-1a).
pub fn parse_world_seed_str(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.eq_ignore_ascii_case("random") || s.eq_ignore_ascii_case("rand") {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        let mut x = nanos ^ 0xA076_1D64_78BD_642F;
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        return Some(x.max(1));
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        if let Ok(v) = u64::from_str_radix(hex, 16) {
            return Some(v);
        }
    }
    if let Ok(v) = s.parse::<u64>() {
        return Some(v);
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in s.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    Some(hash)
}

/// World generation parameters shared across client/server chunk generators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldGenConfig {
    /// Deterministic 64-bit world seed.
    pub seed: u64,
    /// Terrain height ceiling (`0` = flat, `1..=10_000` = scaled terrain).
    pub ceiling: u32,
}

impl Default for WorldGenConfig {
    fn default() -> Self {
        Self {
            seed: DEFAULT_WORLD_SEED,
            ceiling: DEFAULT_WORLD_CEILING,
        }
    }
}

impl WorldGenConfig {
    /// Creates a new [`WorldGenConfig`], clamping `ceiling` to `[MIN_WORLD_CEILING, MAX_WORLD_CEILING]`.
    pub fn new(seed: u64, ceiling: u32) -> Self {
        Self {
            seed,
            ceiling: clamp_world_ceiling(ceiling),
        }
    }
}

/// Returns `true` if `id` is a mineable mineral or fuel ore block.
#[inline]
pub fn is_ore_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_ORE)
}

/// Returns `true` if `id` is a tree sapling block.
#[inline]
pub fn is_sapling_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_SAPLING)
}

/// Returns `true` if `id` is a decorative wildflower block.
#[inline]
pub fn is_wildflower_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_WILDFLOWER)
}

/// Returns `true` if `id` is a small ground-cover plant, mushroom, or vine block.
#[inline]
pub fn is_small_plant_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_SMALL_PLANT)
}

/// Returns `true` if `id` is any non-woody flora block that can be harvested by hand.
#[inline]
pub fn is_harvestable_flora_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_HARVEST_FLORA)
}

/// Returns `true` if `id` is a tree trunk log block.
#[inline]
pub fn is_tree_log_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_TREE_LOG)
}

/// Returns `true` if `id` is a tree canopy leaf block.
#[inline]
pub fn is_tree_leaf_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_TREE_LEAF)
}

/// Returns `true` if `id` is a tall segmented plant stem (`BLOCK_CACTUS` or `BLOCK_BAMBOO`).
#[inline]
pub fn is_tall_plant_stem_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_TALL_PLANT)
}

/// Returns `true` if `id` is a ceiling-/canopy-anchored hanging flora block.
#[inline]
pub fn is_hanging_flora_block(id: u16) -> bool {
    matches!(
        id,
        BLOCK_GLOW_VINE | BLOCK_SKY_BLOSSOM_VINE | BLOCK_DRIFT_ROOT
    )
}

/// Returns `true` if `id` is a submerged aquatic flora/reef block that renders inside water
/// with zero surrounding air-pocket faces.
#[inline]
pub fn is_submerged_aquatic_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_SUBMERGED_AQUATIC)
}

/// Returns `true` if `id` is strictly unbreakable in all game modes and simulation passes.
#[inline]
pub fn is_unbreakable_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_UNBREAKABLE)
}

/// Returns `true` for classic and variant Aether Crystal blocks (solid cubes and sculpted formations).
#[inline]
pub const fn is_aether_crystal_block(id: u16) -> bool {
    matches!(
        id,
        BLOCK_AETHER_CRYSTAL
            | BLOCK_AETHER_CRYSTAL_SPIRE
            | BLOCK_AETHER_CRYSTAL_CLUSTER
            | BLOCK_SOLAR_AETHER_CRYSTAL
            | BLOCK_VOID_AETHER_CRYSTAL
    )
}

/// Returns `true` for post-Surge Precursor architectural and salvage blocks.
#[inline]
pub const fn is_precursor_block(id: u16) -> bool {
    matches!(
        id,
        BLOCK_FERROCRETE
            | BLOCK_PRECURSOR_ALLOY
            | BLOCK_ARCOLOGY_GLASS
            | BLOCK_SURGE_CONDUIT
            | BLOCK_PRECURSOR_PAVING
    )
}

/// Returns `true` if a [`BLOCK_THERMAL_VENT`] at `(wx, wy, wz)` is geothermally active (~45% of vents).
#[inline]
pub const fn is_thermal_vent_active(world_seed: u64, wx: i32, wy: i32, wz: i32) -> bool {
    let mut h = world_seed
        ^ (wx as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (wy as i64 as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (wz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0x7E43_A107_F10E_55AA;
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h % 100) < 45
}

/// Returns `true` for natural worldgen terrain, rock, water, wood, crystal, and overhang blocks
/// that should be separated from player-built structures in Horizon LOD terrain summaries.
#[inline]
pub fn is_natural_overhang_block(b: u16) -> bool {
    is_water_block(b)
        || matches!(
            b,
            BLOCK_STORM_SLATE
                | BLOCK_RICH_LOAM
                | BLOCK_MEADOW_TURF
                | BLOCK_TROPICAL_TURF
                | BLOCK_PERMAFROST_TURF
                | BLOCK_LAVENDER_TURF
                | BLOCK_MYCELIUM_TURF
                | BLOCK_CAVERN_MOSS
                | BLOCK_DESERT_SAND
                | BLOCK_RED_SAND
                | BLOCK_RIVER_GRAVEL
                | BLOCK_MUD_PEAT
                | BLOCK_SNOW_DRIFT
                | BLOCK_ICE
                | BLOCK_VOLCANIC_BASALT
                | BLOCK_DRIPSTONE
                | BLOCK_MAGMA_CRUST
                | BLOCK_AMBER_RESIN
                | BLOCK_SALT_CRYSTAL
                | BLOCK_OBSIDIAN_GLASS
                | BLOCK_SANDSTONE_CARVED
                | BLOCK_SULFUR_CRUST
                | BLOCK_TAR_SHALE
                | BLOCK_MANTLETITE
                | BLOCK_AETHER_CRYSTAL
                | BLOCK_AETHER_CRYSTAL_SPIRE
                | BLOCK_AETHER_CRYSTAL_CLUSTER
                | BLOCK_SOLAR_AETHER_CRYSTAL
                | BLOCK_VOID_AETHER_CRYSTAL
                | BLOCK_FERROCRETE
                | BLOCK_PRECURSOR_ALLOY
                | BLOCK_ARCOLOGY_GLASS
                | BLOCK_SURGE_CONDUIT
                | BLOCK_PRECURSOR_PAVING
                | BLOCK_AETHER_GLASS
                | BLOCK_AETHERIUM_ORE
                | BLOCK_TIMBER_LOG
                | BLOCK_REDWOOD_LOG
                | BLOCK_WATER
                | BLOCK_RIVER_WATER
        )
}

/// Returns `true` if `id` is a choppable trunk or tall plant stem.
#[inline]
pub fn is_choppable_flora_block(id: u16) -> bool {
    is_tree_log_block(id) || is_tall_plant_stem_block(id)
}

/// Returns `true` if `id` is any water block (still ocean/lake, river, or flowing level 1..=7).
#[inline]
pub fn is_water_block(id: u16) -> bool {
    id == BLOCK_WATER
        || id == BLOCK_RIVER_WATER
        || (BLOCK_WATER_FLOW_BASE..=BLOCK_WATER_FLOW_MAX).contains(&id)
}

/// Returns `true` if `id` is a finite-level flowing water block (`BLOCK_WATER_FLOW_BASE..=BLOCK_WATER_FLOW_MAX`).
#[inline]
pub fn is_flow_water_block(id: u16) -> bool {
    (BLOCK_WATER_FLOW_BASE..=BLOCK_WATER_FLOW_MAX).contains(&id)
}

/// Returns the fluid level (`8` for source/river water, `7` down to `1` for flowing water), or `None`.
#[inline]
pub fn water_level(id: u16) -> Option<u8> {
    if id == BLOCK_WATER || id == BLOCK_RIVER_WATER {
        Some(8)
    } else if is_flow_water_block(id) {
        Some((31 - id) as u8)
    } else {
        None
    }
}

/// Converts a fluid level (`>= 8` -> `BLOCK_WATER`, `1..=7` -> flowing water, `0` -> `BLOCK_AIR`) to a block ID.
#[inline]
pub fn water_block_for_level(level: u8) -> u16 {
    if level >= 8 {
        BLOCK_WATER
    } else if level >= 1 {
        31 - (level as u16)
    } else {
        BLOCK_AIR
    }
}

/// Returns `true` if `id` is any molten lava block (source or flowing level `3..=1`).
#[inline]
pub const fn is_lava_block(id: u16) -> bool {
    id == BLOCK_LAVA || (id >= BLOCK_LAVA_FLOW_BASE && id <= BLOCK_LAVA_FLOW_MAX)
}

/// Returns `true` if `id` is a flowing molten lava block (`163..=165`).
#[inline]
pub const fn is_flow_lava_block(id: u16) -> bool {
    id >= BLOCK_LAVA_FLOW_BASE && id <= BLOCK_LAVA_FLOW_MAX
}

/// Returns the lava level (`4` = source, `3..=1` = flowing), or `None`.
#[inline]
pub const fn lava_level(id: u16) -> Option<u8> {
    if id == BLOCK_LAVA {
        Some(4)
    } else if is_flow_lava_block(id) {
        Some((166 - id) as u8)
    } else {
        None
    }
}

/// Converts a lava level (`>= 4` -> `BLOCK_LAVA`, `1..=3` -> flowing lava, `0` -> `BLOCK_AIR`).
#[inline]
pub const fn lava_block_for_level(level: u8) -> u16 {
    if level >= 4 {
        BLOCK_LAVA
    } else if level >= 1 {
        166 - (level as u16)
    } else {
        BLOCK_AIR
    }
}

/// Returns `true` if `id` is any crude oil block (source or flowing level `4..=1`).
#[inline]
pub const fn is_crude_oil_block(id: u16) -> bool {
    id == BLOCK_CRUDE_OIL || (id >= BLOCK_CRUDE_OIL_FLOW_BASE && id <= BLOCK_CRUDE_OIL_FLOW_MAX)
}

/// Returns `true` if `id` is a flowing crude oil block (`166..=169`).
#[inline]
pub const fn is_flow_crude_oil_block(id: u16) -> bool {
    id >= BLOCK_CRUDE_OIL_FLOW_BASE && id <= BLOCK_CRUDE_OIL_FLOW_MAX
}

/// Returns the crude oil level (`5` = source, `4..=1` = flowing), or `None`.
#[inline]
pub const fn crude_oil_level(id: u16) -> Option<u8> {
    if id == BLOCK_CRUDE_OIL {
        Some(5)
    } else if is_flow_crude_oil_block(id) {
        Some((170 - id) as u8)
    } else {
        None
    }
}

/// Converts a crude oil level (`>= 5` -> `BLOCK_CRUDE_OIL`, `1..=4` -> flowing oil, `0` -> `BLOCK_AIR`).
#[inline]
pub const fn crude_oil_block_for_level(level: u8) -> u16 {
    if level >= 5 {
        BLOCK_CRUDE_OIL
    } else if level >= 1 {
        170 - (level as u16)
    } else {
        BLOCK_AIR
    }
}

/// Returns `true` if `id` is any non-air block (including water and non-collidable flora).
#[inline]
pub fn is_block_solid(id: u16) -> bool {
    id != BLOCK_AIR
}

/// Returns `true` if entities collide with `id` (excludes air, water, snow layers, and passable flora).
#[inline]
pub fn is_block_collidable(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_COLLIDABLE)
}

/// Returns `true` if `id` is a solid translucent block (`AETHER_GLASS`, `AETHER_CRYSTAL`, `ICE`).
#[inline]
pub fn is_translucent_solid_block(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_TRANSLUCENT_SOLID)
}

/// Returns `true` if `id` is a full opaque cube for face culling and ambient occlusion.
#[inline]
pub fn is_block_opaque(id: u16) -> bool {
    crate::blocks::block_def(id).has(crate::blocks::BFLAG_OPAQUE)
}

/// Returns the block-light emission level in `0..=15` for `id`.
#[inline]
pub fn block_light_emission(id: u16) -> u8 {
    crate::blocks::block_def(id).light_emission
}

/// Returns how many light levels (`1..=15`) are subtracted when light passes through `id`.
#[inline]
pub fn block_light_attenuation(id: u16) -> u8 {
    crate::blocks::block_def(id).light_attenuation
}

#[derive(Debug)]
struct DenseSectionInner {
    blocks: Vec<u16>,
    /// `0` = uncomputed, `1` = no emissive blocks (`emission > 0`), `2` = contains emissive block.
    emissive_cache: AtomicU8,
}

impl Clone for DenseSectionInner {
    fn clone(&self) -> Self {
        Self {
            blocks: self.blocks.clone(),
            emissive_cache: AtomicU8::new(self.emissive_cache.load(Ordering::Relaxed)),
        }
    }
}

/// Copy-on-write storage for a mixed 16×16×16 [`ChunkSection`], backed by `Arc`.
///
/// Cloning a chunk shares dense sections by reference until [`DenseSectionData::make_mut`]
/// is called on a modified section. Caches whether any voxel emits block light (`> 0`).
#[derive(Debug, Clone)]
pub struct DenseSectionData(Arc<DenseSectionInner>);

impl PartialEq for DenseSectionData {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.blocks == other.0.blocks
    }
}

impl Eq for DenseSectionData {}

impl DenseSectionData {
    /// Wraps a `SECTION_VOLUME`-length block buffer in a shared `Arc`.
    #[inline]
    pub fn new(vec: Vec<u16>) -> Self {
        Self(Arc::new(DenseSectionInner {
            blocks: vec,
            emissive_cache: AtomicU8::new(0),
        }))
    }

    /// Returns a mutable reference to the underlying `Vec<u16>`, cloning on write if shared,
    /// and resets the cached emissive flag so subsequent light scans stay exact.
    #[inline]
    pub fn make_mut(&mut self) -> &mut Vec<u16> {
        let inner = Arc::make_mut(&mut self.0);
        inner.emissive_cache.store(0, Ordering::Relaxed);
        &mut inner.blocks
    }

    /// Returns `true` if any voxel in this section has `block_light_emission(id) > 0` (cached).
    #[inline]
    pub fn has_emissive_blocks(&self) -> bool {
        match self.0.emissive_cache.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let any = self.0.blocks.iter().any(|&b| block_light_emission(b) > 0);
                self.0
                    .emissive_cache
                    .store(if any { 2 } else { 1 }, Ordering::Relaxed);
                any
            }
        }
    }

    /// Returns the number of strong `Arc` references to this section buffer.
    #[inline]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

impl From<Vec<u16>> for DenseSectionData {
    #[inline]
    fn from(vec: Vec<u16>) -> Self {
        Self::new(vec)
    }
}

impl Deref for DenseSectionData {
    type Target = Vec<u16>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0.blocks
    }
}

impl Serialize for DenseSectionData {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.0.blocks.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for DenseSectionData {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Vec::<u16>::deserialize(deserializer).map(Self::new)
    }
}

/// A 16×16×16 vertical slice of a [`VoxelChunk`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChunkSection {
    /// Entire 4,096-voxel section is filled with a single block ID (zero heap allocation).
    Uniform(u16),
    /// Mixed voxel array of length `SECTION_VOLUME` in `Y-Z-X` order.
    Dense(DenseSectionData),
}

impl ChunkSection {
    /// Computes the flat `Y-Z-X` index `(ry * 16 + lz) * 16 + lx` inside a `Dense` section.
    #[inline]
    pub fn index(lx: usize, ry: usize, lz: usize) -> usize {
        (ry * CHUNK_SIZE_Z + lz) * CHUNK_SIZE_X + lx
    }

    /// Reads the block ID at section-local `(lx, ry, lz)`.
    #[inline]
    pub fn get(&self, lx: usize, ry: usize, lz: usize) -> u16 {
        match self {
            ChunkSection::Uniform(b) => *b,
            ChunkSection::Dense(vec) => vec[Self::index(lx, ry, lz)],
        }
    }

    /// Writes `block_id` at section-local `(lx, ry, lz)`, promoting `Uniform` -> `Dense` on demand.
    #[inline]
    pub fn set(&mut self, lx: usize, ry: usize, lz: usize, block_id: u16) {
        match self {
            ChunkSection::Uniform(b) => {
                if *b == block_id {
                    return;
                }
                let mut vec = vec![*b; SECTION_VOLUME];
                vec[Self::index(lx, ry, lz)] = block_id;
                *self = ChunkSection::Dense(DenseSectionData::new(vec));
            }
            ChunkSection::Dense(vec) => {
                let idx = Self::index(lx, ry, lz);
                if vec[idx] != block_id {
                    vec.make_mut()[idx] = block_id;
                }
            }
        }
    }

    /// Returns `true` if any voxel in this section satisfies `pred`.
    pub fn contains_block_by<F>(&self, pred: &F) -> bool
    where
        F: Fn(u16) -> bool,
    {
        match self {
            ChunkSection::Uniform(b) => pred(*b),
            ChunkSection::Dense(vec) => vec.iter().copied().any(pred),
        }
    }

    /// Counts how many voxels in this section satisfy `pred`.
    pub fn count_block_by<F>(&self, pred: &F) -> usize
    where
        F: Fn(u16) -> bool,
    {
        match self {
            ChunkSection::Uniform(b) => {
                if pred(*b) {
                    SECTION_VOLUME
                } else {
                    0
                }
            }
            ChunkSection::Dense(vec) => vec.iter().copied().filter(|&b| pred(b)).count(),
        }
    }

    /// Returns `true` if any voxel in this section has `block_light_emission(id) > 0` (cached for `Dense`).
    #[inline]
    pub fn has_emissive_blocks(&self) -> bool {
        match self {
            ChunkSection::Uniform(b) => block_light_emission(*b) > 0,
            ChunkSection::Dense(vec) => vec.has_emissive_blocks(),
        }
    }

    /// Returns `true` if every voxel in this section is `BLOCK_AIR`.
    pub fn is_all_air(&self) -> bool {
        match self {
            ChunkSection::Uniform(b) => *b == BLOCK_AIR,
            ChunkSection::Dense(vec) => vec.iter().all(|&b| b == BLOCK_AIR),
        }
    }

    /// Collapses a `Dense` section back into `Uniform` if all 4,096 voxels are identical.
    pub fn simplify(&mut self) {
        if let ChunkSection::Dense(vec) = self {
            if let Some(&first) = vec.first() {
                if vec.iter().all(|&b| b == first) {
                    *self = ChunkSection::Uniform(first);
                }
            }
        }
    }
}

/// Sparse 16×10,240×16 voxel column composed of 16×16×16 [`ChunkSection`]s.
#[derive(Debug, Clone, Eq, Serialize, Deserialize)]
pub struct VoxelChunk {
    /// Chunk X coordinate (`wx.div_euclid(16)`).
    pub cx: i32,
    /// Chunk Z coordinate (`wz.div_euclid(16)`).
    pub cz: i32,
    /// Non-air vertical sections indexed by section Y (`ly / 16` in `0..MAX_SECTIONS_Y`).
    /// Trailing `None` entries are always trimmed so `PartialEq` stays exact and
    /// [`Self::max_section_y`] is O(1).
    pub sections: Vec<Option<ChunkSection>>,
    /// `true` once modified by player edits, machines, or simulation (or loaded from a save).
    /// Procedural chunks leave this `false` so evicting untouched terrain needs no archiving.
    pub modified: bool,
}

impl PartialEq for VoxelChunk {
    fn eq(&self, other: &Self) -> bool {
        self.cx == other.cx && self.cz == other.cz && self.sections == other.sections
    }
}

impl VoxelChunk {
    /// Creates an empty (all-air) chunk at `(cx, cz)`.
    pub fn new_empty(cx: i32, cz: i32) -> Self {
        Self {
            cx,
            cz,
            sections: Vec::new(),
            modified: false,
        }
    }

    /// Removes trailing `None` slots so `sections.len()` always reflects `max_section_y + 1`.
    #[inline]
    pub fn trim_trailing_none(&mut self) {
        while matches!(self.sections.last(), Some(None)) {
            self.sections.pop();
        }
    }

    /// Returns a reference to section `sy`, if present.
    #[inline]
    pub fn section(&self, sy: i32) -> Option<&ChunkSection> {
        if sy < 0 {
            return None;
        }
        self.sections.get(sy as usize).and_then(|o| o.as_ref())
    }

    /// Returns a mutable reference to section `sy`, if present.
    #[inline]
    pub fn section_mut(&mut self, sy: i32) -> Option<&mut ChunkSection> {
        if sy < 0 {
            return None;
        }
        self.sections.get_mut(sy as usize).and_then(|o| o.as_mut())
    }

    /// Inserts or replaces section `sy`, extending `sections` with `None` slots as needed.
    #[inline]
    pub fn set_section(&mut self, sy: i32, sec: ChunkSection) {
        if sy < 0 || (sy as usize) >= MAX_SECTIONS_Y {
            return;
        }
        let idx = sy as usize;
        if idx >= self.sections.len() {
            self.sections.resize_with(idx + 1, || None);
        }
        self.sections[idx] = Some(sec);
    }

    /// Removes section `sy` if present and trims trailing `None` entries.
    #[inline]
    pub fn remove_section(&mut self, sy: i32) {
        if sy < 0 {
            return;
        }
        let idx = sy as usize;
        if idx < self.sections.len() {
            self.sections[idx] = None;
            self.trim_trailing_none();
        }
    }

    /// Iterates over populated `(sy, &ChunkSection)` pairs in ascending `sy` order.
    #[inline]
    pub fn iter_sections(&self) -> impl DoubleEndedIterator<Item = (i32, &ChunkSection)> {
        self.sections
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.as_ref().map(|s| (i as i32, s)))
    }

    /// Iterates over populated `(sy, &ChunkSection)` pairs with `sy >= min_sy`.
    #[inline]
    pub fn iter_sections_from(
        &self,
        min_sy: i32,
    ) -> impl DoubleEndedIterator<Item = (i32, &ChunkSection)> {
        let start = min_sy.max(0) as usize;
        let slice = if start < self.sections.len() {
            &self.sections[start..]
        } else {
            &[]
        };
        slice
            .iter()
            .enumerate()
            .filter_map(move |(i, o)| o.as_ref().map(|s| ((start + i) as i32, s)))
    }

    /// Iterates mutably over populated `(sy, &mut ChunkSection)` pairs in ascending `sy` order.
    #[inline]
    pub fn iter_sections_mut(
        &mut self,
    ) -> impl DoubleEndedIterator<Item = (i32, &mut ChunkSection)> {
        self.sections
            .iter_mut()
            .enumerate()
            .filter_map(|(i, o)| o.as_mut().map(|s| (i as i32, s)))
    }

    /// Retains only populated sections for which `f(sy, sec)` returns `true`, trimming trailing `None`s.
    #[inline]
    pub fn retain_sections<F>(&mut self, mut f: F)
    where
        F: FnMut(i32, &mut ChunkSection) -> bool,
    {
        for (i, slot) in self.sections.iter_mut().enumerate() {
            let remove = match slot {
                Some(sec) => !f(i as i32, sec),
                None => false,
            };
            if remove {
                *slot = None;
            }
        }
        self.trim_trailing_none();
    }

    /// Ensures section `sy` is allocated as `Dense` (promoting `None` or `Uniform`) and returns
    /// a mutable slice of its 4,096 voxels.
    #[inline]
    pub fn ensure_dense_section_mut(&mut self, sy: i32) -> Option<&mut [u16]> {
        if sy < 0 || (sy as usize) >= MAX_SECTIONS_Y {
            return None;
        }
        let idx = sy as usize;
        if idx >= self.sections.len() {
            self.sections.resize_with(idx + 1, || None);
        }
        let slot = &mut self.sections[idx];
        match slot {
            None => {
                *slot = Some(ChunkSection::Dense(DenseSectionData::new(vec![
                    BLOCK_AIR;
                    SECTION_VOLUME
                ])));
            }
            Some(ChunkSection::Uniform(b)) => {
                let fill = *b;
                *slot = Some(ChunkSection::Dense(DenseSectionData::new(vec![
                    fill;
                    SECTION_VOLUME
                ])));
            }
            Some(ChunkSection::Dense(_)) => {}
        }
        match slot {
            Some(ChunkSection::Dense(dense)) => Some(dense.make_mut().as_mut_slice()),
            _ => None,
        }
    }

    /// Reads the block ID at chunk-local `(lx, ly, lz)`, returning `BLOCK_AIR` if out of bounds or absent.
    #[inline]
    pub fn get(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        if lx >= CHUNK_SIZE_X || ly >= CHUNK_SIZE_Y || lz >= CHUNK_SIZE_Z {
            return BLOCK_AIR;
        }
        let sy = (ly / SECTION_SIZE_Y) as i32;
        let ry = ly % SECTION_SIZE_Y;
        self.section(sy)
            .map(|s| s.get(lx, ry, lz))
            .unwrap_or(BLOCK_AIR)
    }

    /// Writes `block_id` at chunk-local `(lx, ly, lz)`, allocating a dense section if needed.
    #[inline]
    pub fn set(&mut self, lx: usize, ly: usize, lz: usize, block_id: u16) {
        if lx >= CHUNK_SIZE_X || ly >= CHUNK_SIZE_Y || lz >= CHUNK_SIZE_Z {
            return;
        }
        let sy = (ly / SECTION_SIZE_Y) as i32;
        let ry = ly % SECTION_SIZE_Y;
        if let Some(sec) = self.section_mut(sy) {
            sec.set(lx, ry, lz, block_id);
        } else if block_id != BLOCK_AIR {
            let mut vec = vec![BLOCK_AIR; SECTION_VOLUME];
            vec[ChunkSection::index(lx, ry, lz)] = block_id;
            self.set_section(sy, ChunkSection::Dense(DenseSectionData::new(vec)));
        }
    }

    /// Sets an entire 16×16×16 section `sy` to `block_id` (removing it if `BLOCK_AIR`).
    #[inline]
    pub fn fill_section_uniform(&mut self, sy: i32, block_id: u16) {
        if sy < 0 || (sy as usize) >= MAX_SECTIONS_Y {
            return;
        }
        if block_id == BLOCK_AIR {
            self.remove_section(sy);
        } else {
            self.set_section(sy, ChunkSection::Uniform(block_id));
        }
    }

    /// Returns the highest populated section Y index, or `None` if the chunk is empty.
    #[inline]
    pub fn max_section_y(&self) -> Option<i32> {
        self.sections.len().checked_sub(1).map(|i| i as i32)
    }

    /// Returns `true` if any populated section contains a voxel matching `pred`.
    pub fn contains_block_by<F>(&self, pred: F) -> bool
    where
        F: Fn(u16) -> bool,
    {
        self.iter_sections()
            .any(|(_, s)| s.contains_block_by(&pred))
    }

    /// Returns `true` if any populated section contains `block_id`.
    pub fn contains_block(&self, block_id: u16) -> bool {
        self.contains_block_by(|b| b == block_id)
    }

    /// Counts total voxels across all sections matching `pred`.
    pub fn count_block_by<F>(&self, pred: F) -> usize
    where
        F: Fn(u16) -> bool,
    {
        self.iter_sections()
            .map(|(_, s)| s.count_block_by(&pred))
            .sum()
    }

    /// Replaces every voxel matching `pred` with `BLOCK_AIR`, pruning any sections that become all-air.
    pub fn replace_blocks_with_air<F>(&mut self, pred: F) -> bool
    where
        F: Fn(u16) -> bool,
    {
        let mut changed = false;
        self.retain_sections(|_, sec| match sec {
            ChunkSection::Uniform(b) => {
                if pred(*b) {
                    changed = true;
                    false
                } else {
                    true
                }
            }
            ChunkSection::Dense(vec) => {
                if vec.iter().any(|&b| pred(b)) {
                    let mut_vec = vec.make_mut();
                    for b in mut_vec.iter_mut() {
                        if pred(*b) {
                            *b = BLOCK_AIR;
                        }
                    }
                    changed = true;
                    mut_vec.iter().any(|&b| b != BLOCK_AIR)
                } else {
                    true
                }
            }
        });
        changed
    }

    /// Returns `(ly, block_id)` of the highest non-air voxel in column `(lx, lz)`, or `None`.
    pub fn top_solid_or_water_column(&self, lx: usize, lz: usize) -> Option<(i32, u16)> {
        if lx >= CHUNK_SIZE_X || lz >= CHUNK_SIZE_Z {
            return None;
        }
        for (sy, sec) in self.iter_sections().rev() {
            match sec {
                ChunkSection::Uniform(b) => {
                    if *b != BLOCK_AIR {
                        let top_ly = (sy as usize) * SECTION_SIZE_Y + (SECTION_SIZE_Y - 1);
                        return Some((top_ly as i32, *b));
                    }
                }
                ChunkSection::Dense(vec) => {
                    for ry in (0..SECTION_SIZE_Y).rev() {
                        let b = vec[ChunkSection::index(lx, ry, lz)];
                        if b != BLOCK_AIR {
                            let ly = (sy as usize) * SECTION_SIZE_Y + ry;
                            return Some((ly as i32, b));
                        }
                    }
                }
            }
        }
        None
    }

    /// Returns the grounded terrain/water column height and block ID for Horizon LOD summaries,
    /// skipping foliage, logs, bamboo, cacti, stalactites, and thin floating overhangs (Sky Isles,
    /// arches) while preserving crafted player-placed blocks at any height.
    pub fn terrain_surface_column(&self, lx: usize, lz: usize) -> Option<(i32, u16)> {
        self.terrain_surface_column_with_overhang_min_y(lx, lz, Some(0))
    }

    /// Returns the grounded terrain/water column height and block ID for Horizon LOD summaries,
    /// only discarding natural floating overhangs (`air_gap >= 4`, thickness `<= 38`) whose top
    /// elevation lies at or above `overhang_min_y`. When `overhang_min_y` is `None`, the scan
    /// returns on the first non-foliage solid or water voxel so shallow caves never punch holes.
    pub fn terrain_surface_column_with_overhang_min_y(
        &self,
        lx: usize,
        lz: usize,
        overhang_min_y: Option<i32>,
    ) -> Option<(i32, u16)> {
        if lx >= CHUNK_SIZE_X || lz >= CHUNK_SIZE_Z {
            return None;
        }
        let mut cur_layer_top: Option<(i32, u16)> = None;
        let mut cur_layer_thickness: i32 = 0;
        let mut air_gap: i32 = 0;
        let mut fallback_top: Option<(i32, u16)> = None;
        let mut prev_sy: Option<i32> = None;

        for (sy, sec) in self.iter_sections().rev() {
            if let Some(psy) = prev_sy {
                if cur_layer_top.is_some() {
                    air_gap += (psy - sy - 1).max(0) * (SECTION_SIZE_Y as i32);
                }
            }
            prev_sy = Some(sy);

            match sec {
                ChunkSection::Uniform(b_ref) => {
                    let b = *b_ref;
                    let skip = b == BLOCK_AIR
                        || is_tree_leaf_block(b)
                        || is_hanging_flora_block(b)
                        || matches!(
                            b,
                            BLOCK_BAMBOO
                                | BLOCK_CACTUS
                                | BLOCK_STALACTITE
                                | BLOCK_TIMBER_LOG
                                | BLOCK_REDWOOD_LOG
                        )
                        || (!is_block_collidable(b) && !is_water_block(b));
                    if skip {
                        if cur_layer_top.is_some() {
                            air_gap += SECTION_SIZE_Y as i32;
                        }
                        continue;
                    }
                    let y = ((sy as usize) * SECTION_SIZE_Y + (SECTION_SIZE_Y - 1)) as i32;
                    let span = SECTION_SIZE_Y as i32;
                    if !is_natural_overhang_block(b) {
                        if let Some((top_y, _)) = cur_layer_top {
                            if air_gap < 4 || overhang_min_y.is_none_or(|m| top_y < m) {
                                return cur_layer_top;
                            }
                        }
                        return Some((y, b));
                    }
                    let Some(min_y) = overhang_min_y else {
                        return Some((y, b));
                    };
                    fallback_top.get_or_insert((y, b));
                    if cur_layer_top.is_none() || (air_gap >= 4 && cur_layer_thickness <= 38) {
                        if y < min_y {
                            return Some((y, b));
                        }
                        cur_layer_top = Some((y, b));
                        cur_layer_thickness = span;
                        air_gap = 0;
                    } else {
                        cur_layer_thickness += span + air_gap;
                        air_gap = 0;
                    }
                    if cur_layer_thickness >= 39 {
                        return cur_layer_top;
                    }
                }
                ChunkSection::Dense(vec) => {
                    for ry in (0..SECTION_SIZE_Y).rev() {
                        let b = vec[ChunkSection::index(lx, ry, lz)];
                        let skip = b == BLOCK_AIR
                            || is_tree_leaf_block(b)
                            || is_hanging_flora_block(b)
                            || matches!(
                                b,
                                BLOCK_BAMBOO
                                    | BLOCK_CACTUS
                                    | BLOCK_STALACTITE
                                    | BLOCK_TIMBER_LOG
                                    | BLOCK_REDWOOD_LOG
                            )
                            || (!is_block_collidable(b) && !is_water_block(b));
                        if skip {
                            if cur_layer_top.is_some() {
                                air_gap += 1;
                            }
                            continue;
                        }
                        let y = ((sy as usize) * SECTION_SIZE_Y + ry) as i32;
                        let span = 1;
                        if !is_natural_overhang_block(b) {
                            if let Some((top_y, _)) = cur_layer_top {
                                if air_gap < 4 || overhang_min_y.is_none_or(|m| top_y < m) {
                                    return cur_layer_top;
                                }
                            }
                            return Some((y, b));
                        }
                        let Some(min_y) = overhang_min_y else {
                            return Some((y, b));
                        };
                        fallback_top.get_or_insert((y, b));
                        if cur_layer_top.is_none() || (air_gap >= 4 && cur_layer_thickness <= 38) {
                            if y < min_y {
                                return Some((y, b));
                            }
                            cur_layer_top = Some((y, b));
                            cur_layer_thickness = span;
                            air_gap = 0;
                        } else {
                            cur_layer_thickness += span + air_gap;
                            air_gap = 0;
                        }
                        if cur_layer_thickness >= 39 {
                            return cur_layer_top;
                        }
                    }
                }
            }
        }
        cur_layer_top.or(fallback_top)
    }

    /// Returns `true` if any collidable block exists strictly above `wy` in column `(lx, lz)`.
    pub fn has_roof_above(&self, lx: usize, wy: i32, lz: usize) -> bool {
        if lx >= CHUNK_SIZE_X || lz >= CHUNK_SIZE_Z {
            return false;
        }
        let next_y = wy.saturating_add(1);
        if next_y >= CHUNK_SIZE_Y as i32 {
            return false;
        }
        let min_sy = (next_y.max(0) as usize / SECTION_SIZE_Y) as i32;
        for (sy, sec) in self.iter_sections_from(min_sy) {
            let sec_base_y = sy * (SECTION_SIZE_Y as i32);
            match sec {
                ChunkSection::Uniform(b) => {
                    if is_block_collidable(*b) {
                        return true;
                    }
                }
                ChunkSection::Dense(vec) => {
                    let start_ry = if sec_base_y < next_y {
                        (next_y - sec_base_y) as usize
                    } else {
                        0
                    };
                    for ry in start_ry..SECTION_SIZE_Y {
                        let b = vec[ChunkSection::index(lx, ry, lz)];
                        if is_block_collidable(b) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Run-length encodes sections `0..=max_section_y` as `(block_id, run_length)` pairs.
    ///
    /// Runs exceeding `u16::MAX` are split across consecutive entries, and trailing
    /// `BLOCK_AIR` runs are stripped so sparse tall chunks serialize compactly.
    pub fn encode_rle(&self) -> Vec<(u16, u16)> {
        let mut out: Vec<(u16, u16)> = Vec::new();
        let Some(max_sy) = self.max_section_y() else {
            return out;
        };

        #[inline]
        fn push_run(out: &mut Vec<(u16, u16)>, block_id: u16, mut count: usize) {
            while count > 0 {
                if let Some((last_id, last_cnt)) = out.last_mut() {
                    if *last_id == block_id && *last_cnt < u16::MAX {
                        let room = (u16::MAX - *last_cnt) as usize;
                        let add = count.min(room);
                        *last_cnt += add as u16;
                        count -= add;
                        continue;
                    }
                }
                let take = count.min(u16::MAX as usize);
                out.push((block_id, take as u16));
                count -= take;
            }
        }

        for sy in 0..=max_sy {
            match self.section(sy) {
                None => push_run(&mut out, BLOCK_AIR, SECTION_VOLUME),
                Some(ChunkSection::Uniform(b)) => push_run(&mut out, *b, SECTION_VOLUME),
                Some(ChunkSection::Dense(vec)) => {
                    let mut iter = vec.iter().copied();
                    if let Some(mut cur) = iter.next() {
                        let mut run = 1usize;
                        for b in iter {
                            if b == cur {
                                run += 1;
                            } else {
                                push_run(&mut out, cur, run);
                                cur = b;
                                run = 1;
                            }
                        }
                        push_run(&mut out, cur, run);
                    }
                }
            }
        }

        while out.last().is_some_and(|&(b, _)| b == BLOCK_AIR) {
            out.pop();
        }
        out
    }

    /// Reconstructs a [`VoxelChunk`] at `(cx, cz)` from an RLE stream produced by [`Self::encode_rle`].
    ///
    /// Whole-section runs are stored as `ChunkSection::Uniform`, partial runs promote to `Dense`,
    /// and all sections are simplified and air-pruned at the end.
    pub fn decode_rle(cx: i32, cz: i32, rle: &[(u16, u16)]) -> Self {
        let mut chunk = Self::new_empty(cx, cz);
        let mut idx = 0usize;

        for &(block_id, count) in rle.iter().take(CHUNK_VOLUME) {
            if idx >= CHUNK_VOLUME {
                break;
            }
            if count == 0 {
                continue;
            }
            let remaining = CHUNK_VOLUME.saturating_sub(idx);
            let mut rem = (count as usize).min(remaining);
            while rem > 0 {
                let sy = (idx / SECTION_VOLUME) as i32;
                let offset = idx % SECTION_VOLUME;
                let take = rem.min(SECTION_VOLUME - offset);

                if block_id == BLOCK_AIR && chunk.section(sy).is_none() {
                    idx += take;
                    rem -= take;
                    continue;
                }

                if offset == 0 && take == SECTION_VOLUME {
                    if block_id == BLOCK_AIR {
                        chunk.remove_section(sy);
                    } else {
                        chunk.set_section(sy, ChunkSection::Uniform(block_id));
                    }
                } else {
                    if chunk.section(sy).is_none() {
                        chunk.set_section(sy, ChunkSection::Uniform(BLOCK_AIR));
                    }
                    if let Some(sec) = chunk.section_mut(sy) {
                        if let ChunkSection::Uniform(prev) = sec {
                            if *prev != block_id {
                                let mut vec = vec![*prev; SECTION_VOLUME];
                                vec[offset..offset + take].fill(block_id);
                                *sec = ChunkSection::Dense(DenseSectionData::new(vec));
                            }
                        } else if let ChunkSection::Dense(vec) = sec {
                            vec.make_mut()[offset..offset + take].fill(block_id);
                        }
                    }
                }

                idx += take;
                rem -= take;
            }
            if idx >= CHUNK_VOLUME {
                break;
            }
        }
        chunk.retain_sections(|_, sec| {
            sec.simplify();
            !sec.is_all_air()
        });
        chunk
    }
}

/// Network-replicated snapshot of a remote player's transform and character profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemotePlayerState {
    /// Unique player/session identifier.
    pub id: u64,
    /// Display name.
    pub name: String,
    /// World-space position `[x, y, z]`.
    pub pos: [f32; 3],
    /// Horizontal look yaw (radians).
    pub yaw: f32,
    /// Vertical look pitch (radians).
    pub pitch: f32,
    /// Visual character customization profile.
    #[serde(default)]
    pub character: crate::PlayerCharacterProfile,
}

#[inline]
fn hash_2d(seed: u64, ix: i32, iz: i32) -> f64 {
    let mut h = seed
        ^ ((ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h & 0x00FF_FFFF) as f64 / 16_777_215.0
}

#[inline]
fn hash_3d(seed: u64, ix: i32, iy: i32, iz: i32) -> f64 {
    let mut h = seed
        ^ ((ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((iy as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
        ^ ((iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h & 0x00FF_FFFF) as f64 / 16_777_215.0
}

#[inline]
fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn value_noise_2d(seed: u64, x: f64, z: f64) -> f64 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smoothstep(x - (ix as f64));
    let fz = smoothstep(z - (iz as f64));

    let v00 = hash_2d(seed, ix, iz);
    let v10 = hash_2d(seed, ix + 1, iz);
    let v01 = hash_2d(seed, ix, iz + 1);
    let v11 = hash_2d(seed, ix + 1, iz + 1);

    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fz
}

fn fbm_2d(seed: u64, x: f64, z: f64, octaves: u32, lacunarity: f64, gain: f64) -> f64 {
    let mut sum = 0.0;
    let mut amp = 1.0;
    let mut norm = 0.0;
    let mut freq = 1.0;
    for oct in 0..octaves {
        let s = seed.wrapping_add((oct as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        sum += value_noise_2d(s, x * freq, z * freq) * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    if norm > 0.0 {
        sum / norm
    } else {
        0.5
    }
}

#[inline]
fn ridged_noise_2d(seed: u64, x: f64, z: f64) -> f64 {
    let n = value_noise_2d(seed, x, z) * 2.0 - 1.0;
    let r = 1.0 - n.abs();
    r * r
}

#[inline]
fn elevation_jitter_at(world_seed: u64, wx: i32, wz: i32) -> i32 {
    ((value_noise_2d(
        world_seed ^ 0x9999,
        (wx as f64) * 0.032,
        (wz as f64) * 0.032,
    ) - 0.5)
        * 52.0)
        .round() as i32
}

/// Deterministic per-seed macro landmark placement `(hill_xz, ocean_xz, peak_xz, starter_cont)`
/// so each world seed places its nearby foothill, ocean basin, and alpine massif in distinct
/// directions and distances while preserving the classic default layout on `DEFAULT_WORLD_SEED`.
pub fn seed_macro_landmarks(world_seed: u64) -> ((f64, f64), (f64, f64), (f64, f64), f64) {
    if world_seed == DEFAULT_WORLD_SEED {
        return ((240.0, 165.0), (-440.0, -360.0), (920.0, 860.0), 0.08);
    }
    let tau = std::f64::consts::TAU;
    let base_angle = hash_2d(world_seed ^ 0xA11C_E001, 1, 2) * tau;
    let hill_angle = base_angle + (hash_2d(world_seed ^ 0xA11C_E002, 3, 4) - 0.5) * 0.9;
    let hill_r = 240.0 + hash_2d(world_seed ^ 0xA11C_E003, 5, 6) * 110.0;
    let ocean_angle =
        base_angle + std::f64::consts::PI * (0.75 + hash_2d(world_seed ^ 0xA11C_E004, 7, 8) * 0.65);
    let ocean_r = 420.0 + hash_2d(world_seed ^ 0xA11C_E005, 9, 10) * 320.0;
    let peak_angle = base_angle + (hash_2d(world_seed ^ 0xA11C_E006, 11, 12) - 0.5) * 1.4;
    let peak_r = 860.0 + hash_2d(world_seed ^ 0xA11C_E007, 13, 14) * 520.0;
    let starter_cont = 0.05 + hash_2d(world_seed ^ 0x57A7_0001, 0, 0) * 0.06;
    (
        (hill_angle.cos() * hill_r, hill_angle.sin() * hill_r),
        (ocean_angle.cos() * ocean_r, ocean_angle.sin() * ocean_r),
        (peak_angle.cos() * peak_r, peak_angle.sin() * peak_r),
        starter_cont,
    )
}

/// Finds a deterministic continental noise offset `(ox, oz)` for `world_seed` where the natural
/// macro terrain is a broad, gentle lowland plain (avoiding placing spawn on a mountainside or in
/// an ocean trench). Cached per-thread for O(1) lookup during chunk generation.
fn seed_flat_plains_origin(world_seed: u64) -> (f64, f64) {
    thread_local! {
        static CACHE: std::cell::Cell<(u64, f64, f64, bool)> = const { std::cell::Cell::new((0, 0.0, 0.0, false)) };
    }
    let cached = CACHE.with(|c| c.get());
    if cached.3 && cached.0 == world_seed {
        return (cached.1, cached.2);
    }

    let sample_cont = |x: f64, z: f64| -> f64 {
        let raw = fbm_2d(world_seed ^ 0x3333, x * 0.00095, z * 0.00095, 2, 2.25, 0.42);
        ((raw - 0.48) * 2.35).clamp(-1.0, 1.0)
    };

    let mut best_score = f64::INFINITY;
    let mut best_offset = (0.0, 0.0);
    // Evaluate a 7x7 macro grid (step 420 blocks) to locate a naturally flat lowland basin
    for gz in -3..=3 {
        for gx in -3..=3 {
            let ox = (gx as f64) * 420.0;
            let oz = (gz as f64) * 420.0;
            let c0 = sample_cont(ox, oz);
            let cxp = sample_cont(ox + 180.0, oz);
            let cxn = sample_cont(ox - 180.0, oz);
            let czp = sample_cont(ox, oz + 180.0);
            let czn = sample_cont(ox, oz - 180.0);
            let max_c = c0.max(cxp).max(cxn).max(czp).max(czn);
            let min_c = c0.min(cxp).min(cxn).min(czp).min(czn);
            let relief = max_c - min_c;
            // Ideal lowland plain: continentalness ~0.04..0.12 with very low surrounding relief
            let target_err = (c0 - 0.06).abs() * 3.0;
            let mountain_pen = (max_c - 0.16).max(0.0) * 14.0;
            let ocean_pen = (-0.03 - min_c).max(0.0) * 10.0;
            let score = target_err + relief * 4.5 + mountain_pen + ocean_pen;
            if score < best_score {
                best_score = score;
                best_offset = (ox, oz);
            }
        }
    }

    CACHE.with(|c| c.set((world_seed, best_offset.0, best_offset.1, true)));
    best_offset
}

/// Pure continental + ridged multifractal mountain + deep ocean height before river carving.
/// `world_ceiling == 0` produces a strictly flat world at `FLAT_WORLD_SURFACE_Y` (`266`).
/// `world_ceiling > 0` (`1..=10_000`) centers sea level near `world_ceiling / 2` (so valleys,
/// rivers, oceans, and caves sit near the halfway medium) and scales alpine peaks up toward
/// `world_ceiling` (default `2_000`, max `10_000` inside `CHUNK_SIZE_Y = 10_240`).
/// Grid spacing (in blocks) between erosion simulation nodes.
const EROSION_STEP: i32 = 8;
/// Number of `EROSION_STEP` cells per output tile edge (`32` -> `256m` tile).
const EROSION_TILE_CELLS: i32 = 32;
/// Side length (in blocks) of one cached erosion delta tile (`256`).
const EROSION_TILE_BLOCKS: i32 = EROSION_STEP * EROSION_TILE_CELLS; // 256m
/// Halo width (in cells) simulated around each tile so multi-pass droplets are border-exact.
const EROSION_HALO: i32 = 26;
/// Simulation grid dimension including halo on both sides (`85`).
const EROSION_SIM_DIM: usize = (EROSION_TILE_CELLS + 1 + 2 * EROSION_HALO) as usize; // 85
/// Output tile grid dimension (`33 x 33` nodes, sharing border nodes with adjacent tiles).
const EROSION_OUT_DIM: usize = (EROSION_TILE_CELLS + 1) as usize; // 33
/// Capacity of the global erosion tile cache.
const GLOBAL_EROSION_CACHE_CAP: usize = 1024;
/// Capacity of each thread-local erosion tile cache.
const LOCAL_EROSION_CACHE_CAP: usize = 256;

/// Bounded FIFO cache for `33 x 33` erosion height-delta tiles keyed by `(seed, ceiling, tx, tz)`.
struct BoundedErosionCache {
    last: Option<((u64, u32, i32, i32), Arc<Vec<f32>>)>,
    map: HashMap<(u64, u32, i32, i32), Arc<Vec<f32>>>,
    order: VecDeque<(u64, u32, i32, i32)>,
    cap: usize,
}

impl BoundedErosionCache {
    fn new(cap: usize) -> Self {
        Self {
            last: None,
            map: HashMap::with_capacity(cap.min(256)),
            order: VecDeque::with_capacity(cap.min(256)),
            cap,
        }
    }

    fn get(&self, key: &(u64, u32, i32, i32)) -> Option<Arc<Vec<f32>>> {
        if let Some((last_k, last_v)) = &self.last {
            if last_k == key {
                return Some(last_v.clone());
            }
        }
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: (u64, u32, i32, i32), val: Arc<Vec<f32>>) {
        self.last = Some((key, val.clone()));
        if self.map.contains_key(&key) {
            return;
        }
        while self.order.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            } else {
                break;
            }
        }
        self.order.push_back(key);
        self.map.insert(key, val);
    }
}

struct ErosionScratch {
    base_h: Vec<f32>,
    h: Vec<f32>,
    dh: Vec<f32>,
    thermal_next: Vec<f32>,
}

impl ErosionScratch {
    fn new() -> Self {
        let len = EROSION_SIM_DIM * EROSION_SIM_DIM;
        Self {
            base_h: vec![0.0_f32; len],
            h: vec![0.0_f32; len],
            dh: vec![0.0_f32; len],
            thermal_next: vec![0.0_f32; len],
        }
    }
}

fn global_erosion_cache() -> &'static Mutex<BoundedErosionCache> {
    static CACHE: OnceLock<Mutex<BoundedErosionCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedErosionCache::new(GLOBAL_EROSION_CACHE_CAP)))
}

thread_local! {
    static LOCAL_EROSION_CACHE: RefCell<BoundedErosionCache> =
        RefCell::new(BoundedErosionCache::new(LOCAL_EROSION_CACHE_CAP));
    static EROSION_SCRATCH: RefCell<ErosionScratch> = RefCell::new(ErosionScratch::new());
}

#[inline]
fn erosion_cell_hash(seed: u64, gx: i32, gz: i32) -> u64 {
    let mut h = seed
        ^ ((gx as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((gz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

#[inline]
fn sample_grid_bilinear(
    grid: &[f32],
    tile_gx0: i32,
    tile_gz0: i32,
    wx: f64,
    wz: f64,
) -> (f32, f32, f32) {
    let gx = wx.floor() as i32;
    let gz = wz.floor() as i32;
    let u = (wx - gx as f64) as f32;
    let v = (wz - gz as f64) as f32;
    let ix = (gx - tile_gx0 + EROSION_HALO).clamp(0, (EROSION_SIM_DIM as i32) - 2) as usize;
    let iz = (gz - tile_gz0 + EROSION_HALO).clamp(0, (EROSION_SIM_DIM as i32) - 2) as usize;

    let i00 = iz * EROSION_SIM_DIM + ix;
    let h00 = grid[i00];
    let h10 = grid[i00 + 1];
    let h01 = grid[i00 + EROSION_SIM_DIM];
    let h11 = grid[i00 + EROSION_SIM_DIM + 1];

    let h = h00 * (1.0 - u) * (1.0 - v) + h10 * u * (1.0 - v) + h01 * (1.0 - u) * v + h11 * u * v;
    let grad_x = (h10 - h00) * (1.0 - v) + (h11 - h01) * v;
    let grad_z = (h01 - h00) * (1.0 - u) + (h11 - h10) * u;
    (h, grad_x, grad_z)
}

#[inline]
fn splat_grid_bilinear(
    dh: &mut [f32],
    tile_gx0: i32,
    tile_gz0: i32,
    wx: f64,
    wz: f64,
    amount: f32,
) {
    let gx = wx.floor() as i32;
    let gz = wz.floor() as i32;
    let u = (wx - gx as f64) as f32;
    let v = (wz - gz as f64) as f32;
    let ix = (gx - tile_gx0 + EROSION_HALO).clamp(0, (EROSION_SIM_DIM as i32) - 2) as usize;
    let iz = (gz - tile_gz0 + EROSION_HALO).clamp(0, (EROSION_SIM_DIM as i32) - 2) as usize;
    let i00 = iz * EROSION_SIM_DIM + ix;
    dh[i00] += amount * (1.0 - u) * (1.0 - v);
    dh[i00 + 1] += amount * u * (1.0 - v);
    dh[i00 + EROSION_SIM_DIM] += amount * (1.0 - u) * v;
    dh[i00 + EROSION_SIM_DIM + 1] += amount * u * v;
}

/// Runs one read-only batch of deterministic hydraulic rain/snowmelt droplets over
/// `spawn_lo..=spawn_hi` in world-cell coordinates, accumulating erosion and deposition
/// into `dh_out` without order-dependent border drift.
fn run_hydraulic_batch_pass(
    world_seed: u64,
    pass_salt: u64,
    sea: f32,
    relief_scale: f32,
    tile_gx0: i32,
    tile_gz0: i32,
    spawn_lo: i32,
    spawn_hi: i32,
    max_steps: usize,
    h_grid: &[f32],
    dh_out: &mut [f32],
) {
    dh_out.fill(0.0);
    let capacity_scale = 1.15 * relief_scale;
    let erode_rate = 0.22;
    let deposit_rate = 0.48;
    let inertia = 0.35_f32;
    let gravity = 4.0_f32;
    let evap = 0.14_f32;

    let min_gx = (tile_gx0 - EROSION_HALO + 1) as f64;
    let max_gx = (tile_gx0 + EROSION_TILE_CELLS + EROSION_HALO - 2) as f64;
    let min_gz = (tile_gz0 - EROSION_HALO + 1) as f64;
    let max_gz = (tile_gz0 + EROSION_TILE_CELLS + EROSION_HALO - 2) as f64;

    for lz in spawn_lo..=spawn_hi {
        let gz = tile_gz0 + lz;
        let sz = (lz + EROSION_HALO) as usize;
        for lx in spawn_lo..=spawn_hi {
            let gx = tile_gx0 + lx;
            let sx = (lx + EROSION_HALO) as usize;
            let h0 = h_grid[sz * EROSION_SIM_DIM + sx];
            // Focus hydraulic rain/snowmelt droplets on upland hills & mountainsides so coastal
            // plains remain smooth and rivers reach the sea naturally.
            if h0 <= sea + 14.0 {
                continue;
            }

            let h_hash = erosion_cell_hash(world_seed ^ pass_salt, gx, gz);
            let jitter_x = ((h_hash & 0xFFFF) as f64) / 65535.0;
            let jitter_z = (((h_hash >> 16) & 0xFFFF) as f64) / 65535.0;

            let mut px = (gx as f64) + jitter_x;
            let mut pz = (gz as f64) + jitter_z;
            let mut dir_x = 0.0_f32;
            let mut dir_z = 0.0_f32;
            let mut speed = 1.0_f32;
            let mut water = 1.0_f32;
            let mut sediment = 0.0_f32;

            for _ in 0..max_steps {
                let (h_old, grad_x, grad_z) =
                    sample_grid_bilinear(h_grid, tile_gx0, tile_gz0, px, pz);
                dir_x = dir_x * inertia - grad_x * (1.0 - inertia);
                dir_z = dir_z * inertia - grad_z * (1.0 - inertia);
                let len = (dir_x * dir_x + dir_z * dir_z).sqrt();
                if len < 1e-4 {
                    break;
                }
                dir_x /= len;
                dir_z /= len;

                let nx = px + (dir_x as f64);
                let nz = pz + (dir_z as f64);
                if nx < min_gx || nx >= max_gx || nz < min_gz || nz >= max_gz {
                    break;
                }

                let (h_new, _, _) = sample_grid_bilinear(h_grid, tile_gx0, tile_gz0, nx, nz);
                let h_diff = h_new - h_old;

                let cap = ((-h_diff).max(0.02 * relief_scale)) * speed * water * capacity_scale;
                if sediment > cap || h_diff > 0.0 {
                    let dep = if h_diff > 0.0 {
                        (h_diff * 0.85).min(sediment)
                    } else {
                        (sediment - cap) * deposit_rate
                    };
                    sediment -= dep;
                    splat_grid_bilinear(dh_out, tile_gx0, tile_gz0, px, pz, dep);
                } else {
                    // Only carve upland slopes; deposit on lower foothills
                    let upland_erode_w = ((h_old - (sea + 8.0)) / 24.0).clamp(0.0, 1.0);
                    let erode =
                        ((cap - sediment) * erode_rate * upland_erode_w).min((-h_diff) * 0.65);
                    if erode > 0.0 {
                        sediment += erode;
                        splat_grid_bilinear(dh_out, tile_gx0, tile_gz0, px, pz, -erode);
                    }
                }

                if h_new <= sea + 2.0 {
                    if sediment > 0.0 {
                        splat_grid_bilinear(dh_out, tile_gx0, tile_gz0, px, pz, sediment * 0.65);
                    }
                    break;
                }

                speed = (speed * speed + (-h_diff) * gravity).max(0.15).sqrt();
                water *= 1.0 - evap;
                px = nx;
                pz = nz;
            }
        }
    }
}

/// Generates a seamless, cached `256m x 256m` erosion-delta tile (`33 x 33` nodes at `8m` stride)
/// using a `26`-cell halo, two hydraulic droplet passes, and two thermal talus-relaxation passes.
fn generate_erosion_tile_uncached(world_seed: u64, ceiling: u32, tx: i32, tz: i32) -> Vec<f32> {
    if ceiling == 0 {
        return vec![0.0; EROSION_OUT_DIM * EROSION_OUT_DIM];
    }
    let sea = sea_level_for_ceiling(ceiling) as f32;
    let max_y = max_terrain_y_for_ceiling(ceiling) as f32;
    let headroom = (max_y - sea).max(4.0);
    let relief_scale = (headroom / 952.0).clamp(0.08, 4.5);

    let tile_gx0 = tx * EROSION_TILE_CELLS;
    let tile_gz0 = tz * EROSION_TILE_CELLS;

    EROSION_SCRATCH.with(|scratch_cell| {
        let mut scratch = scratch_cell.borrow_mut();
        let ErosionScratch {
            base_h,
            h,
            dh,
            thermal_next,
        } = &mut *scratch;
        for sz in 0..EROSION_SIM_DIM {
            let wz = (tile_gz0 + (sz as i32) - EROSION_HALO) * EROSION_STEP;
            for sx in 0..EROSION_SIM_DIM {
                let wx = (tile_gx0 + (sx as i32) - EROSION_HALO) * EROSION_STEP;
                base_h[sz * EROSION_SIM_DIM + sx] =
                    sample_pre_erosion_continental_height_f64(world_seed, ceiling, wx, wz) as f32;
            }
        }

        h.copy_from_slice(base_h);

        // Pass 1: 5-step hydraulic droplets over [-19..=51] -> exact on [-13..=45]
        run_hydraulic_batch_pass(
            world_seed,
            0xE105_1001,
            sea,
            relief_scale * 1.4,
            tile_gx0,
            tile_gz0,
            -19,
            EROSION_TILE_CELLS + 19,
            5,
            h,
            dh,
        );
        for (v, d) in h.iter_mut().zip(dh.iter()) {
            *v += *d;
        }

        // Pass 2: 4-step hydraulic droplets over [-9..=41] -> exact on [-4..=36]
        run_hydraulic_batch_pass(
            world_seed,
            0xE105_2002,
            sea,
            relief_scale * 1.4,
            tile_gx0,
            tile_gz0,
            -9,
            EROSION_TILE_CELLS + 9,
            4,
            h,
            dh,
        );
        for (v, d) in h.iter_mut().zip(dh.iter()) {
            *v += *d;
        }

        // Pass 3: 2 Jacobi thermal/talus relaxation iterations over [-2..=34] -> exact on [0..=32]
        let talus_thresh = 5.5 * (0.45 + 0.55 * relief_scale);
        thermal_next.copy_from_slice(h);
        for _ in 0..2 {
            let lo = (EROSION_HALO - 2) as usize;
            let hi = (EROSION_HALO + EROSION_TILE_CELLS + 2) as usize;
            for sz in lo..=hi {
                for sx in lo..=hi {
                    let idx = sz * EROSION_SIM_DIM + sx;
                    let hc = h[idx];
                    if hc <= sea - 2.0 {
                        thermal_next[idx] = hc;
                        continue;
                    }
                    let mut sum_excess = 0.0_f32;
                    for nidx in [
                        idx - 1,
                        idx + 1,
                        idx - EROSION_SIM_DIM,
                        idx + EROSION_SIM_DIM,
                    ] {
                        let diff = hc - h[nidx];
                        if diff > talus_thresh {
                            sum_excess += diff - talus_thresh;
                        } else if diff < -talus_thresh {
                            sum_excess -= (-diff) - talus_thresh;
                        }
                    }
                    thermal_next[idx] = hc - sum_excess * 0.14;
                }
            }
            h.copy_from_slice(thermal_next);
        }

        let max_cut = 14.0 * relief_scale.clamp(0.25, 2.5);
        let max_dep = 10.0 * relief_scale.clamp(0.25, 2.5);
        let mut out = vec![0.0_f32; EROSION_OUT_DIM * EROSION_OUT_DIM];
        for oz in 0..EROSION_OUT_DIM {
            let sz = oz + (EROSION_HALO as usize);
            for ox in 0..EROSION_OUT_DIM {
                let sx = ox + (EROSION_HALO as usize);
                let idx = sz * EROSION_SIM_DIM + sx;
                let pre = base_h[idx];
                if pre < sea - 3.0 {
                    out[oz * EROSION_OUT_DIM + ox] = 0.0;
                } else {
                    let delta = (h[idx] - pre).clamp(-max_cut, max_dep);
                    out[oz * EROSION_OUT_DIM + ox] = delta;
                }
            }
        }
        out
    })
}

#[inline]
fn bilinear_erosion_tile(tile: &[f32], wx: i32, wz: i32, tx: i32, tz: i32) -> f64 {
    let lx = (wx - tx * EROSION_TILE_BLOCKS) as f32 / (EROSION_STEP as f32);
    let lz = (wz - tz * EROSION_TILE_BLOCKS) as f32 / (EROSION_STEP as f32);
    let ix = (lx.floor() as usize).min(EROSION_OUT_DIM - 2);
    let iz = (lz.floor() as usize).min(EROSION_OUT_DIM - 2);
    let u = (lx - ix as f32).clamp(0.0, 1.0);
    let v = (lz - iz as f32).clamp(0.0, 1.0);
    let i00 = iz * EROSION_OUT_DIM + ix;
    let d00 = tile[i00];
    let d10 = tile[i00 + 1];
    let d01 = tile[i00 + EROSION_OUT_DIM];
    let d11 = tile[i00 + EROSION_OUT_DIM + 1];
    (d00 * (1.0 - u) * (1.0 - v) + d10 * u * (1.0 - v) + d01 * (1.0 - u) * v + d11 * u * v) as f64
}

fn cached_erosion_tile(world_seed: u64, ceiling: u32, tx: i32, tz: i32) -> Arc<Vec<f32>> {
    let key = (world_seed, ceiling, tx, tz);
    if let Some(hit) = LOCAL_EROSION_CACHE.with(|c| c.borrow().get(&key)) {
        return hit;
    }
    if let Ok(global) = global_erosion_cache().lock() {
        if let Some(hit) = global.get(&key) {
            LOCAL_EROSION_CACHE.with(|c| c.borrow_mut().insert(key, hit.clone()));
            return hit;
        }
    }
    let computed = Arc::new(generate_erosion_tile_uncached(world_seed, ceiling, tx, tz));
    if let Ok(mut global) = global_erosion_cache().lock() {
        if let Some(existing) = global.get(&key) {
            LOCAL_EROSION_CACHE.with(|c| c.borrow_mut().insert(key, existing.clone()));
            return existing;
        }
        global.insert(key, computed.clone());
    }
    LOCAL_EROSION_CACHE.with(|c| c.borrow_mut().insert(key, computed.clone()));
    computed
}

/// Bilinearly samples the cached hydraulic + thermal erosion height delta at `(wx, wz)`.
#[inline]
fn sample_erosion_delta_at(world_seed: u64, ceiling: u32, wx: i32, wz: i32) -> f64 {
    if ceiling == 0 {
        return 0.0;
    }
    let tx = wx.div_euclid(EROSION_TILE_BLOCKS);
    let tz = wz.div_euclid(EROSION_TILE_BLOCKS);
    let key = (world_seed, ceiling, tx, tz);
    if let Some(sample) = LOCAL_EROSION_CACHE.with(|c| {
        let mut cache = c.borrow_mut();
        if let Some((last_k, last_v)) = &cache.last {
            if *last_k == key {
                return Some(bilinear_erosion_tile(last_v, wx, wz, tx, tz));
            }
        }
        if let Some(found) = cache.map.get(&key).cloned() {
            let val = bilinear_erosion_tile(&found, wx, wz, tx, tz);
            cache.last = Some((key, found));
            return Some(val);
        }
        None
    }) {
        return sample;
    }
    let tile = cached_erosion_tile(world_seed, ceiling, tx, tz);
    bilinear_erosion_tile(&tile, wx, wz, tx, tz)
}

/// Maximum ocean trench depth amplitude (in blocks) for `ceiling`.
#[inline]
pub fn ocean_depth_amp_for_ceiling(ceiling: u32) -> f64 {
    let c = clamp_world_ceiling(ceiling);
    if c == 0 {
        return 0.0;
    }
    let sea = sea_level_for_ceiling(c);
    let headroom_below = (sea - 24).max(8) as f64;
    (headroom_below * 0.62).clamp(24.0, 2_200.0)
}

/// Evaluates the pure world-coordinate continentalness field in `[-1.0, 1.35]` at `(wx, wz)`.
#[inline]
fn compute_continentalness_at(
    world_seed: u64,
    wx: i32,
    wz: i32,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let fx = wx as f64;
    let fz = wz as f64;
    let dist = (fx * fx + fz * fz).sqrt();

    let warp_x = (fbm_2d(world_seed ^ 0x1111, fx * 0.0014, fz * 0.0014, 2, 2.0, 0.5) - 0.5) * 140.0;
    let warp_z = (fbm_2d(
        world_seed ^ 0x2222,
        fx * 0.0014 + 31.7,
        fz * 0.0014 - 17.3,
        2,
        2.0,
        0.5,
    ) - 0.5)
        * 140.0;
    let sx = fx + warp_x;
    let sz = fz + warp_z;

    let (plain_ox, plain_oz) = seed_flat_plains_origin(world_seed);
    let csx = sx + plain_ox;
    let csz = sz + plain_oz;
    let cont_raw = fbm_2d(
        world_seed ^ 0x3333,
        csx * 0.00095,
        csz * 0.00095,
        2,
        2.25,
        0.42,
    );
    let cont_noise = ((cont_raw - 0.48) * 2.35).clamp(-1.0, 1.0);

    let ((hill_x, hill_z), (sea_x, sea_z), (peak_x, peak_z), starter_target_cont) =
        seed_macro_landmarks(world_seed);
    let dx_hill = fx - hill_x;
    let dz_hill = fz - hill_z;
    let hill_boost = (-((dx_hill * dx_hill + dz_hill * dz_hill) / (110.0 * 110.0))).exp() * 0.34;

    let dx_sea = fx - sea_x;
    let dz_sea = fz - sea_z;
    let ocean_dip = (-((dx_sea * dx_sea + dz_sea * dz_sea) / (240.0 * 240.0))).exp() * 0.98;

    let dx_peak = fx - peak_x;
    let dz_peak = fz - peak_z;
    let peak_uplift = (-((dx_peak * dx_peak + dz_peak * dz_peak) / (380.0 * 380.0))).exp() * 1.18;

    let unblended_cont = (cont_noise + hill_boost + peak_uplift - ocean_dip).clamp(-1.0, 1.35);

    let valley_w = 1.0 - smoothstep((dist - 130.0) / 150.0);
    let alpine_calm_w = 1.0 - smoothstep((dist - 180.0) / 200.0);
    let continentalness =
        (unblended_cont * (1.0 - valley_w) + starter_target_cont * valley_w).clamp(-1.0, 1.35);
    (continentalness, dist, valley_w, alpine_calm_w, sx, sz, csx)
}

/// Evaluates normalized Great Inland Lake basin depth in `[0.0, 1.0]` at `(wx, wz)`.
///
/// Strictly `0.0` within the starter sanctuary (`r < 150`) and restricted to gentle lowland/midland
/// continents (`0.00 <= continentalness <= 0.42`).
#[inline]
pub fn sample_inland_lake_basin(world_seed: u64, wx: i32, wz: i32, continentalness: f64) -> f64 {
    if !(0.00..=0.42).contains(&continentalness) {
        return 0.0;
    }
    let fx = wx as f64;
    let fz = wz as f64;
    let dist = (fx * fx + fz * fz).sqrt();
    if dist < 150.0 {
        return 0.0;
    }
    let sanctuary_w = smoothstep((dist - 150.0) / 70.0);
    let cont_w =
        smoothstep(continentalness / 0.06) * (1.0 - smoothstep((continentalness - 0.34) / 0.08));
    if cont_w <= 0.001 {
        return 0.0;
    }
    let warp_x = (value_noise_2d(world_seed ^ 0x4C41_0001, fx * 0.0036, fz * 0.0036) - 0.5) * 72.0;
    let warp_z = (value_noise_2d(
        world_seed ^ 0x4C41_0002,
        fx * 0.0036 + 23.1,
        fz * 0.0036 - 17.7,
    ) - 0.5)
        * 72.0;
    let n = fbm_2d(
        world_seed ^ 0x4C41_4B45,
        (fx + warp_x) * 0.0030,
        (fz + warp_z) * 0.0030,
        2,
        2.0,
        0.5,
    );
    let basin = ((n - 0.60) / 0.25).clamp(0.0, 1.0);
    basin * basin * sanctuary_w * cont_w
}

/// Returns `true` when `(wx, wz)` falls inside a carved Great Inland Lake basin.
#[inline]
pub fn is_inland_lake_at(world_seed: u64, world_ceiling: u32, wx: i32, wz: i32) -> bool {
    if clamp_world_ceiling(world_ceiling) == 0 {
        return false;
    }
    let (cont, _, _, _, _, _, _) = compute_continentalness_at(world_seed, wx, wz);
    sample_inland_lake_basin(world_seed, wx, wz, cont) > 0.04
}

/// Pre-erosion continental + ridged mountain + ocean height in floating point before river carving.
#[inline]
fn sample_pre_erosion_continental_height_f64(
    world_seed: u64,
    ceiling: u32,
    wx: i32,
    wz: i32,
) -> f64 {
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y as f64;
    }

    let sea = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let headroom_above = (max_y - sea).max(4) as f64;
    let headroom_below = (sea - 24).max(8) as f64;

    let fx = wx as f64;
    let fz = wz as f64;

    let hill_scale = (headroom_above / 120.0).clamp(0.05, 1.0);
    let ocean_depth_amp = ocean_depth_amp_for_ceiling(ceiling);
    let mountain_scale = headroom_above / 11_500.0;

    let (continentalness, dist, valley_w, alpine_calm_w, sx, sz, csx) =
        compute_continentalness_at(world_seed, wx, wz);
    let (_, plain_oz) = seed_flat_plains_origin(world_seed);
    let csz = sz + plain_oz;

    // 2. Rolling hill detail, damped smoothly across the starter meadow so slopes stay walkable
    let hill_fbm = fbm_2d(world_seed, fx * 0.011, fz * 0.011, 3, 2.35, 0.45);
    let starter_flat = 1.0 - smoothstep((dist - 36.0) / 84.0);
    let valley_damping = 1.0 - starter_flat * 0.78;
    let hill_undulation = (hill_fbm - 0.5) * 24.0 * valley_damping * hill_scale;

    // 3. C1/C2 continuous elevation response from ocean trench -> wide shelves -> lakes -> plains -> alpine massif
    let mut raw_h = if continentalness < -0.10 {
        let ocean_t = ((-0.10 - continentalness) / 0.90).clamp(0.0, 1.0);
        // Broad shallow continental shelf for sunlit coral reefs, kelp forests & lagoons
        let shelf = smoothstep(ocean_t);
        let base_curve = if ocean_t < 0.25 {
            let st = ocean_t / 0.25;
            st * st * 0.095
        } else {
            let dt = (ocean_t - 0.25) / 0.75;
            0.095 + dt * dt * (0.42 + 0.485 * shelf)
        };
        let bathy_relief = if ocean_t > 0.50 {
            let deep_t = smoothstep((ocean_t - 0.50) / 0.50);
            let seamount =
                ridged_noise_2d(world_seed ^ 0x5EA1_1001, sx * 0.0028, sz * 0.0028) - 0.45;
            let trench = (ridged_noise_2d(
                world_seed ^ 0x5EA1_2002,
                sx * 0.0036 + 19.0,
                sz * 0.0036 - 11.0,
            ) - 0.62)
                .max(0.0);
            (seamount * 0.14 - trench * 0.42) * deep_t * ocean_depth_amp
        } else {
            0.0
        };
        (sea as f64) - 1.0 - base_curve * ocean_depth_amp
            + bathy_relief
            + hill_undulation * (1.0 - ocean_t * 0.65)
    } else {
        let coastal_t = ((continentalness + 0.10) / 0.18).clamp(0.0, 1.0);
        let inland_t = ((continentalness + 0.04) / 0.36).clamp(0.0, 1.0);
        let valley_rise = (smoothstep(coastal_t) * 14.0 + smoothstep(inland_t) * 26.0) * hill_scale;

        let m = ((continentalness - 0.18) / 0.92).clamp(0.0, 1.35);
        let (foothill_lift, alpine_lift) = if m > 0.0 && alpine_calm_w < 1.0 {
            let foothill_ramp = smoothstep(m / 0.45);
            let ridge1 = ridged_noise_2d(world_seed ^ 0x5555, sx * 0.0020, sz * 0.0020);
            let ridge2 = ridged_noise_2d(world_seed ^ 0x6666, sx * 0.0052, sz * 0.0052);
            let ridge3 = ridged_noise_2d(world_seed ^ 0x7777, sx * 0.013, sz * 0.013);
            let ridge_field = ridge1 * 0.56 + ridge2 * 0.30 + ridge3 * 0.14;
            let erosion = fbm_2d(
                world_seed ^ 0x4444,
                csx * 0.0014,
                csz * 0.0014,
                3,
                2.1,
                0.50,
            );
            let erosion_relief = 1.18 - erosion * 0.42;
            let alpine = foothill_ramp
                * (m * m * 0.88 + m * 0.12)
                * (1.0 - alpine_calm_w)
                * erosion_relief
                * (1_350.0 + ridge_field * 5_600.0)
                * mountain_scale;
            let foothill = m
                * 140.0
                * foothill_ramp
                * (1.0 - alpine_calm_w)
                * (0.20 + 0.80 * hill_scale * (0.35 + 0.65 * mountain_scale));
            (foothill, alpine)
        } else {
            (0.0, 0.0)
        };

        let mut h = (sea as f64) - 1.0
            + valley_rise
            + foothill_lift
            + alpine_lift
            + hill_undulation * (1.0 + m * 0.85 * (1.0 - valley_w));

        let basin_t = sample_inland_lake_basin(world_seed, wx, wz, continentalness);
        if basin_t > 0.0 {
            let lake_depth = (5.0 + 23.0 * (headroom_below / 976.0).clamp(0.20, 2.5)) * basin_t;
            let target_lake_bed = (sea as f64) - 1.0 - lake_depth;
            let carve_w = smoothstep((basin_t * 2.4).clamp(0.0, 1.0));
            h = h * (1.0 - carve_w) + target_lake_bed * carve_w;
        }
        h
    };

    // Smoothly level the immediate outpost pad (r <= 14 exact plateau, blending out to r = 34)
    let outpost_flatten = 1.0 - smoothstep((dist - 14.0) / 20.0);
    let outpost_offset = (headroom_above.round() as i32).clamp(2, 10) as f64;
    let outpost_target = (sea as f64) + outpost_offset;
    raw_h = raw_h * (1.0 - outpost_flatten) + outpost_target * outpost_flatten;

    raw_h
}

/// Samples the eroded continental terrain height (without biome modulation or river carving)
/// for `world_ceiling`, soft-clamped below `max_terrain_y_for_ceiling(ceiling)`.
pub fn sample_raw_continental_height_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let pre_h = sample_pre_erosion_continental_height_f64(world_seed, ceiling, wx, wz);
    let dist = ((wx as f64) * (wx as f64) + (wz as f64) * (wz as f64)).sqrt();
    let erosion_fade = smoothstep((dist - 80.0) / 60.0);
    let eroded_h = if erosion_fade > 0.0 {
        pre_h + sample_erosion_delta_at(world_seed, ceiling, wx, wz) * erosion_fade
    } else {
        pre_h
    };
    (soft_clamp_ceiling(eroded_h, sea_level_for_ceiling(ceiling), max_y).round() as i32)
        .clamp(18, max_y)
}

/// Hyperbolic soft-knee clamp above 78% of headroom so peaks retain ridge relief instead of flat-topping.
#[inline]
fn soft_clamp_ceiling(h: f64, sea: i32, max_y: i32) -> f64 {
    let headroom = (max_y - sea).max(4) as f64;
    let knee = (sea as f64) + headroom * 0.78;
    let cap = (max_y as f64) - 2.0;
    if h <= knee || cap <= knee {
        h.clamp(18.0, max_y as f64)
    } else {
        let span = cap - knee;
        let excess = h - knee;
        (knee + span * (excess / (excess + span))).clamp(18.0, max_y as f64)
    }
}

/// Convenience wrapper around [`sample_raw_continental_height_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn sample_raw_continental_height(world_seed: u64, wx: i32, wz: i32) -> i32 {
    sample_raw_continental_height_with_ceiling(world_seed, DEFAULT_WORLD_CEILING, wx, wz)
}

#[inline]
pub(crate) fn max_terrain_y_for_ceiling(world_ceiling: u32) -> i32 {
    let c = clamp_world_ceiling(world_ceiling);
    if c == 0 {
        FLAT_WORLD_SURFACE_Y
    } else {
        let sea = sea_level_for_ceiling(c);
        (c as i32).max(sea + 4).min((CHUNK_SIZE_Y as i32) - 48)
    }
}

#[inline]
fn apply_river_bank_to_land_height(
    land_h: i32,
    river: crate::waterways::RiverSample,
    sea_level: i32,
) -> i32 {
    if river.bank_blend <= 0.0 || land_h < sea_level {
        return land_h;
    }
    let bank_target = river.water_y + 1;
    // Near sea level, never lift low shoreline ground up into a sand rim around mouths/lakes.
    if river.water_y <= sea_level + 1 && land_h <= bank_target {
        return land_h;
    }
    let diff = (land_h - bank_target) as f32;
    if diff <= 0.0 {
        let h_f = (land_h as f32) * (1.0 - river.bank_blend * 0.72)
            + (bank_target as f32) * (river.bank_blend * 0.72);
        return h_f.round() as i32;
    }
    // Soft-cap outer bank carving beside steep hills/mountainsides so rivers follow natural
    // valley floors without gouging deep V-trenches into adjacent mountain cliffs.
    let eff_drop = if diff <= 9.0 {
        diff
    } else {
        9.0 + ((diff - 9.0) * 0.20).min(5.0)
    };
    ((land_h as f32) - eff_drop * (river.bank_blend * 0.74)).round() as i32
}

#[inline]
fn resolve_riverbed_block(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    bed_y: i32,
    sea_level: i32,
    river: crate::waterways::RiverSample,
) -> u16 {
    if river.water_y <= sea_level && bed_y >= sea_level - 10 {
        let flow_speed =
            (river.flow_xz[0] * river.flow_xz[0] + river.flow_xz[1] * river.flow_xz[1]).sqrt();
        let sand_t = ((0.68 - flow_speed) / 0.44).clamp(0.0, 1.0);
        if sand_t > 0.0 {
            let jitter =
                value_noise_2d(world_seed ^ 0x5EAB, (wx as f64) * 0.35, (wz as f64) * 0.35) as f32;
            if sand_t > jitter {
                return BLOCK_DESERT_SAND;
            }
        }
    }
    let ab = crate::aquatic::sample_aquatic_biome_at(
        world_seed,
        world_ceiling,
        wx,
        wz,
        bed_y,
        river.water_y,
        true,
        river.stream_strength,
        river.half_width,
    );
    crate::aquatic::resolve_aquatic_floor_block(world_seed, wx, wz, bed_y, river.water_y, ab)
}

#[inline]
fn apply_river_to_land_height(
    land_h: i32,
    river: Option<crate::waterways::RiverSample>,
    sea_level: i32,
    max_y: i32,
) -> i32 {
    let mut h = land_h;
    if let Some(river) = river {
        if river.in_channel {
            h = river.cascade_top_y.max(river.water_y);
        } else {
            h = apply_river_bank_to_land_height(h, river, sea_level);
        }
    }
    h.clamp(18, max_y)
}

#[inline]
fn sample_biome_modulated_height_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biome: &BiomeDefPack,
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }

    // Smoothly blended biome terrain character modulation across ±28m so biome borders roll gently
    let (blended_elev, blended_rough) =
        crate::sample_blended_biome_terrain(world_seed, wx, wz, biome, builtin_biomes());
    sample_biome_modulated_height_from_blended(
        world_seed,
        ceiling,
        wx,
        wz,
        blended_elev,
        blended_rough,
    )
}

#[inline]
fn sample_biome_land_height_from_blended(
    world_seed: u64,
    ceiling: u32,
    wx: i32,
    wz: i32,
    blended_elev: f64,
    blended_rough: f64,
) -> i32 {
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let sea = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let headroom_above = (max_y - sea).max(4) as f64;
    let base_h = sample_raw_continental_height_with_ceiling(world_seed, ceiling, wx, wz) as f64;
    let dist_sq = (wx as f64) * (wx as f64) + (wz as f64) * (wz as f64);
    let biome_blend = ((dist_sq.sqrt() - 64.0) / 56.0).clamp(0.0, 1.0);
    let biome_elev_scale = (headroom_above / 320.0).clamp(0.10, 3.0);
    let biome_rough_scale = (headroom_above / 640.0).clamp(0.10, 2.2);

    let micro = value_noise_2d(world_seed ^ 0x8888, (wx as f64) * 0.09, (wz as f64) * 0.09) - 0.5;
    let biome_offset = (blended_elev * 2.2 * biome_elev_scale
        + micro * ((blended_rough - 1.0) * 14.0 * biome_rough_scale))
        * biome_blend;
    soft_clamp_ceiling(base_h + biome_offset, sea, max_y).round() as i32
}

#[inline]
fn sample_biome_modulated_height_from_blended(
    world_seed: u64,
    ceiling: u32,
    wx: i32,
    wz: i32,
    blended_elev: f64,
    blended_rough: f64,
) -> i32 {
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let sea = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let base_land = sample_biome_land_height_from_blended(
        world_seed,
        ceiling,
        wx,
        wz,
        blended_elev,
        blended_rough,
    );
    if let Some(vc) = crate::volcano::sample_volcano_column(world_seed, ceiling, wx, wz, base_land)
    {
        soft_clamp_ceiling((base_land + vc.delta_y) as f64, sea, max_y).round() as i32
    } else {
        base_land
    }
}

#[inline]
pub(crate) fn sample_unrivered_height_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let biomes = builtin_biomes();
    let biome = sample_biome_at(world_seed, wx, wz, biomes);
    sample_biome_modulated_height_with_ceiling(world_seed, ceiling, wx, wz, biome)
}

#[inline]
pub(crate) fn sample_fast_unrivered_probe_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let biomes = builtin_biomes();
    let biome = sample_biome_at(world_seed, wx, wz, biomes);
    sample_biome_modulated_height_from_blended(
        world_seed,
        ceiling,
        wx,
        wz,
        biome.elevation_bias as f64,
        biome.roughness as f64,
    )
}

/// Samples final surface elevation at `(wx, wz)` using pre-fetched `biome` and `rivers` for `world_ceiling`.
pub fn sample_surface_height_with_biome_and_rivers_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biome: &BiomeDefPack,
    rivers: &[RiverSegment],
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let river = sample_river_from_segments(rivers, wx, wz);
    if let Some(r) = river {
        if r.in_channel {
            return r.cascade_top_y.max(r.water_y).clamp(18, max_y);
        }
    }
    let h = sample_biome_modulated_height_with_ceiling(world_seed, ceiling, wx, wz, biome);
    apply_river_to_land_height(h, river, sea_level, max_y)
}

/// Convenience wrapper around [`sample_surface_height_with_biome_and_rivers_and_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn sample_surface_height_with_biome_and_rivers(
    world_seed: u64,
    wx: i32,
    wz: i32,
    biome: &BiomeDefPack,
    rivers: &[RiverSegment],
) -> i32 {
    sample_surface_height_with_biome_and_rivers_and_ceiling(
        world_seed,
        DEFAULT_WORLD_CEILING,
        wx,
        wz,
        biome,
        rivers,
    )
}

/// Samples final surface elevation at `(wx, wz)` for a given `biome`, querying river networks automatically.
pub fn sample_surface_height_with_biome_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biome: &BiomeDefPack,
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let river = sample_river_at_with_ceiling(world_seed, ceiling, wx, wz);
    if let Some(r) = river {
        if r.in_channel {
            return r.cascade_top_y.max(r.water_y).clamp(18, max_y);
        }
    }
    let h = sample_biome_modulated_height_with_ceiling(world_seed, ceiling, wx, wz, biome);
    apply_river_to_land_height(h, river, sea_level, max_y)
}

/// Convenience wrapper around [`sample_surface_height_with_biome_and_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn sample_surface_height_with_biome(
    world_seed: u64,
    wx: i32,
    wz: i32,
    biome: &BiomeDefPack,
) -> i32 {
    sample_surface_height_with_biome_and_ceiling(world_seed, DEFAULT_WORLD_CEILING, wx, wz, biome)
}

/// Samples final surface elevation at `(wx, wz)` for `world_ceiling`, resolving biome and rivers automatically.
pub fn sample_surface_height_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
) -> i32 {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let biomes = builtin_biomes();
    let biome = sample_biome_at(world_seed, wx, wz, biomes);
    sample_surface_height_with_biome_and_ceiling(world_seed, ceiling, wx, wz, biome)
}

/// Convenience wrapper around [`sample_surface_height_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn sample_surface_height(world_seed: u64, wx: i32, wz: i32) -> i32 {
    sample_surface_height_with_ceiling(world_seed, DEFAULT_WORLD_CEILING, wx, wz)
}

#[inline]
fn resolve_surface_material_with_slope(
    world_seed: u64,
    wx: i32,
    wz: i32,
    surface_y: i32,
    slope: i32,
    biome: &BiomeDefPack,
    is_river: bool,
    sea_level: i32,
    max_y: i32,
) -> u16 {
    if is_river {
        return BLOCK_RIVER_WATER;
    }
    if surface_y < sea_level {
        return BLOCK_WATER;
    }
    let headroom = (max_y - sea_level).max(1) as f32;
    let snow_alt = (headroom * 0.62).clamp(220.0, 2_200.0) as i32;
    let permafrost_alt = (headroom * 0.36).clamp(120.0, 1_100.0) as i32;
    let slate_alt = (headroom * 0.20).clamp(60.0, 520.0) as i32;
    let eff_alt = (surface_y - sea_level) + elevation_jitter_at(world_seed, wx, wz);
    if eff_alt >= snow_alt && biome.climate != BiomeClimate::Desert {
        return if slope <= 5 {
            BLOCK_SNOW_DRIFT
        } else {
            BLOCK_STORM_SLATE
        };
    }
    if eff_alt >= permafrost_alt {
        return if slope <= 3 {
            BLOCK_PERMAFROST_TURF
        } else {
            BLOCK_STORM_SLATE
        };
    }
    if slope >= 3 && surface_y > sea_level + 3 {
        if biome.surface_block_id == BLOCK_RED_SAND {
            return BLOCK_RED_SAND;
        }
        if biome.surface_block_id == BLOCK_VOLCANIC_BASALT {
            return BLOCK_VOLCANIC_BASALT;
        }
        return BLOCK_STORM_SLATE;
    }
    if eff_alt >= slate_alt
        && biome.climate != BiomeClimate::Desert
        && biome.surface_block_id != BLOCK_VOLCANIC_BASALT
    {
        return BLOCK_STORM_SLATE;
    }
    if surface_y <= sea_level + 2 && slope <= 2 && biome.climate != BiomeClimate::Snowy {
        if biome.surface_block_id == BLOCK_MUD_PEAT {
            return BLOCK_MUD_PEAT;
        }
        if biome.surface_block_id == BLOCK_RED_SAND {
            return BLOCK_RED_SAND;
        }
        return BLOCK_DESERT_SAND;
    }
    biome.surface_block_id
}

/// Applies volcano cone elevation and caldera/lava surface materials to a dry-land sample.
#[inline]
fn apply_volcano_surface_to_sample(
    world_seed: u64,
    ceiling: u32,
    wx: i32,
    wz: i32,
    surface_y: i32,
    mat: u16,
    max_y: i32,
) -> (i32, u16, i32, u16) {
    if ceiling == 0 {
        return (surface_y, mat, surface_y, mat);
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    if let Some(vc) = crate::volcano::sample_volcano_column(world_seed, ceiling, wx, wz, surface_y)
    {
        if vc.in_caldera {
            let bowl_y = soft_clamp_ceiling((surface_y + vc.delta_y) as f64, sea_level, max_y)
                .round() as i32;
            let lava_y = vc.caldera_lava_y.clamp(2, max_y);
            if bowl_y < lava_y {
                let cap = if vc.active {
                    BLOCK_LAVA
                } else {
                    BLOCK_OBSIDIAN_GLASS
                };
                return (lava_y, cap, bowl_y, BLOCK_MAGMA_CRUST);
            }
            return (bowl_y, BLOCK_VOLCANIC_BASALT, bowl_y, BLOCK_VOLCANIC_BASALT);
        }
        if vc.delta_y > 0 || vc.on_slope {
            let vy = soft_clamp_ceiling((surface_y + vc.delta_y) as f64, sea_level, max_y).round()
                as i32;
            return (vy, BLOCK_VOLCANIC_BASALT, vy, BLOCK_VOLCANIC_BASALT);
        }
    }
    (surface_y, mat, surface_y, mat)
}

/// Samples `(surface_y, surface_block, bed_y, bed_block)` at `(wx, wz)` using pre-fetched `biomes` and `rivers`.
///
/// For water/river columns, `surface_y` is the water surface and `bed_y` is the submerged floor/riverbed;
/// for dry land columns, `bed_y == surface_y` and `bed_block == surface_block`.
#[inline]
pub fn sample_surface_and_bed_with_biomes_and_rivers_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
    rivers: &[RiverSegment],
) -> (i32, u16, i32, u16) {
    let list = if biomes.is_empty() {
        builtin_biomes()
    } else {
        biomes
    };
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        let biome = sample_biome_at(world_seed, wx, wz, list);
        return (
            FLAT_WORLD_SURFACE_Y,
            biome.surface_block_id,
            FLAT_WORLD_SURFACE_Y,
            biome.surface_block_id,
        );
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let river = sample_river_from_segments(rivers, wx, wz);
    if let Some(r) = river {
        if r.in_channel {
            let surf_h = r.cascade_top_y.max(r.water_y).clamp(18, max_y);
            let bed_h = r.riverbed_y.max(4).min(surf_h - 1);
            let bed_b = resolve_riverbed_block(world_seed, ceiling, wx, wz, bed_h, sea_level, r);
            return (surf_h, BLOCK_RIVER_WATER, bed_h, bed_b);
        }
    }
    let biome = sample_biome_at(world_seed, wx, wz, list);
    let (blended_elev, blended_rough) =
        crate::sample_blended_biome_terrain(world_seed, wx, wz, biome, list);
    let base_h = sample_biome_land_height_from_blended(
        world_seed,
        ceiling,
        wx,
        wz,
        blended_elev,
        blended_rough,
    );
    let surface_y = apply_river_to_land_height(base_h, river, sea_level, max_y);
    let vol_y = if let Some(vc) =
        crate::volcano::sample_volcano_column(world_seed, ceiling, wx, wz, surface_y)
    {
        soft_clamp_ceiling((surface_y + vc.delta_y) as f64, sea_level, max_y).round() as i32
    } else {
        surface_y
    };
    if vol_y < sea_level {
        let ab = crate::aquatic::sample_aquatic_biome_at(
            world_seed,
            ceiling,
            wx,
            wz,
            surface_y.max(2),
            sea_level,
            false,
            0.0,
            0.0,
        );
        let floor_b = crate::aquatic::resolve_aquatic_floor_block(
            world_seed,
            wx,
            wz,
            surface_y.max(2),
            sea_level,
            ab,
        );
        (sea_level, BLOCK_WATER, surface_y.max(2), floor_b)
    } else {
        let h_l = sample_biome_modulated_height_from_blended(
            world_seed,
            ceiling,
            wx - 1,
            wz,
            blended_elev,
            blended_rough,
        );
        let h_r = sample_biome_modulated_height_from_blended(
            world_seed,
            ceiling,
            wx + 1,
            wz,
            blended_elev,
            blended_rough,
        );
        let h_d = sample_biome_modulated_height_from_blended(
            world_seed,
            ceiling,
            wx,
            wz - 1,
            blended_elev,
            blended_rough,
        );
        let h_u = sample_biome_modulated_height_from_blended(
            world_seed,
            ceiling,
            wx,
            wz + 1,
            blended_elev,
            blended_rough,
        );
        let slope = (base_h - h_l)
            .abs()
            .max((base_h - h_r).abs())
            .max((base_h - h_d).abs())
            .max((base_h - h_u).abs());
        let mat = resolve_surface_material_with_slope(
            world_seed, wx, wz, surface_y, slope, biome, false, sea_level, max_y,
        );
        apply_volcano_surface_to_sample(world_seed, ceiling, wx, wz, surface_y, mat, max_y)
    }
}

/// Fast coarse terrain + material sampler for distant LOD sections (`level >= 5`), skipping
/// multi-neighbor biome blending, river carving, and 4-neighbor slope probes.
#[inline]
pub fn sample_coarse_lod_cell_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
) -> (i32, u16, i32, u16) {
    let list = if biomes.is_empty() {
        builtin_biomes()
    } else {
        biomes
    };
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        let biome = sample_biome_at(world_seed, wx, wz, list);
        return (
            FLAT_WORLD_SURFACE_Y,
            biome.surface_block_id,
            FLAT_WORLD_SURFACE_Y,
            biome.surface_block_id,
        );
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let biome = sample_biome_at(world_seed, wx, wz, list);
    let surface_y = sample_biome_land_height_from_blended(
        world_seed,
        ceiling,
        wx,
        wz,
        biome.elevation_bias as f64,
        biome.roughness as f64,
    );
    let vol_y = if let Some(vc) =
        crate::volcano::sample_volcano_column(world_seed, ceiling, wx, wz, surface_y)
    {
        soft_clamp_ceiling((surface_y + vc.delta_y) as f64, sea_level, max_y).round() as i32
    } else {
        surface_y
    };
    if vol_y < sea_level {
        let ab = crate::aquatic::sample_aquatic_biome_at(
            world_seed,
            ceiling,
            wx,
            wz,
            surface_y.max(2),
            sea_level,
            false,
            0.0,
            0.0,
        );
        let floor_b = crate::aquatic::resolve_aquatic_floor_block(
            world_seed,
            wx,
            wz,
            surface_y.max(2),
            sea_level,
            ab,
        );
        (sea_level, BLOCK_WATER, surface_y.max(2), floor_b)
    } else {
        let mat = resolve_surface_material_with_slope(
            world_seed, wx, wz, surface_y, 0, biome, false, sea_level, max_y,
        );
        apply_volcano_surface_to_sample(world_seed, ceiling, wx, wz, surface_y, mat, max_y)
    }
}

/// Samples `(surface_y, surface_block)` at `(wx, wz)` using pre-fetched `biomes` and `rivers` for `world_ceiling`.
#[inline]
pub fn sample_surface_column_with_biomes_and_rivers_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
    rivers: &[RiverSegment],
) -> (i32, u16) {
    let (h, b, _, _) = sample_surface_and_bed_with_biomes_and_rivers_and_ceiling(
        world_seed,
        world_ceiling,
        wx,
        wz,
        biomes,
        rivers,
    );
    (h, b)
}

/// Convenience wrapper around [`sample_surface_column_with_biomes_and_rivers_and_ceiling`] using `DEFAULT_WORLD_CEILING`.
#[inline]
pub fn sample_surface_column_with_biomes_and_rivers(
    world_seed: u64,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
    rivers: &[RiverSegment],
) -> (i32, u16) {
    sample_surface_column_with_biomes_and_rivers_and_ceiling(
        world_seed,
        DEFAULT_WORLD_CEILING,
        wx,
        wz,
        biomes,
        rivers,
    )
}

/// Samples `(surface_y, surface_block)` at `(wx, wz)` for `world_ceiling`, querying rivers automatically.
#[inline]
pub fn sample_surface_column_with_biomes_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
) -> (i32, u16) {
    let list = if biomes.is_empty() {
        builtin_biomes()
    } else {
        biomes
    };
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        let biome = sample_biome_at(world_seed, wx, wz, list);
        return (FLAT_WORLD_SURFACE_Y, biome.surface_block_id);
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let river = sample_river_at_with_ceiling(world_seed, ceiling, wx, wz);
    if let Some(r) = river {
        if r.in_channel {
            return (
                r.cascade_top_y.max(r.water_y).clamp(18, max_y),
                BLOCK_RIVER_WATER,
            );
        }
    }
    let biome = sample_biome_at(world_seed, wx, wz, list);
    let (blended_elev, blended_rough) =
        crate::sample_blended_biome_terrain(world_seed, wx, wz, biome, list);
    let base_h = sample_biome_land_height_from_blended(
        world_seed,
        ceiling,
        wx,
        wz,
        blended_elev,
        blended_rough,
    );
    let surface_y = apply_river_to_land_height(base_h, river, sea_level, max_y);
    let vol_y = if let Some(vc) =
        crate::volcano::sample_volcano_column(world_seed, ceiling, wx, wz, surface_y)
    {
        soft_clamp_ceiling((surface_y + vc.delta_y) as f64, sea_level, max_y).round() as i32
    } else {
        surface_y
    };
    if vol_y < sea_level {
        (sea_level, BLOCK_WATER)
    } else {
        let mat = resolve_surface_material_with_slope(
            world_seed, wx, wz, surface_y, 0, biome, false, sea_level, max_y,
        );
        let (vh, vb, _, _) =
            apply_volcano_surface_to_sample(world_seed, ceiling, wx, wz, surface_y, mat, max_y);
        (vh, vb)
    }
}

/// Convenience wrapper around [`sample_surface_column_with_biomes_and_ceiling`] using `DEFAULT_WORLD_CEILING`.
#[inline]
pub fn sample_surface_column_with_biomes(
    world_seed: u64,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
) -> (i32, u16) {
    sample_surface_column_with_biomes_and_ceiling(world_seed, DEFAULT_WORLD_CEILING, wx, wz, biomes)
}

/// Samples `(surface_y, surface_block)` at `(wx, wz)` for `world_ceiling` using built-in biomes.
#[inline]
pub fn sample_surface_column_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
) -> (i32, u16) {
    sample_surface_column_with_biomes_and_ceiling(
        world_seed,
        world_ceiling,
        wx,
        wz,
        builtin_biomes(),
    )
}

/// Convenience wrapper around [`sample_surface_column_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
#[inline]
pub fn sample_surface_column(world_seed: u64, wx: i32, wz: i32) -> (i32, u16) {
    sample_surface_column_with_biomes_and_ceiling(
        world_seed,
        DEFAULT_WORLD_CEILING,
        wx,
        wz,
        builtin_biomes(),
    )
}

/// Generates a full [`VoxelChunk`] at `(cx, cz)` for `world_ceiling` using built-in biomes.
pub fn generate_chunk_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> VoxelChunk {
    generate_chunk_with_biomes_and_ceiling(world_seed, world_ceiling, cx, cz, builtin_biomes())
}

/// Generates a full [`VoxelChunk`] at `(cx, cz)` using `DEFAULT_WORLD_CEILING` and built-in biomes.
pub fn generate_chunk(world_seed: u64, cx: i32, cz: i32) -> VoxelChunk {
    generate_chunk_with_biomes_and_ceiling(
        world_seed,
        DEFAULT_WORLD_CEILING,
        cx,
        cz,
        builtin_biomes(),
    )
}

/// Generates a full [`VoxelChunk`] at `(cx, cz)` using `DEFAULT_WORLD_CEILING` and custom `biomes`.
pub fn generate_chunk_with_biomes(
    world_seed: u64,
    cx: i32,
    cz: i32,
    biomes: &[BiomeDefPack],
) -> VoxelChunk {
    generate_chunk_with_biomes_and_ceiling(world_seed, DEFAULT_WORLD_CEILING, cx, cz, biomes)
}

/// Generates a full [`VoxelChunk`] at `(cx, cz)` with custom `biomes` and `world_ceiling`.
///
/// Synthesizes terrain strata, river channels/banks, 3D caves, ore veins, the starter outpost,
/// multi-chunk trees, and biome-tailored wild flora, then simplifies uniform/air sections.
pub fn generate_chunk_with_biomes_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
    biomes: &[BiomeDefPack],
) -> VoxelChunk {
    let ceiling = clamp_world_ceiling(world_ceiling);
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let subsurface_stone_alt =
        ((max_y - sea_level).max(1) as f32 * 0.34).clamp(110.0, 900.0) as i32;
    let biome_list = if biomes.is_empty() {
        builtin_biomes()
    } else {
        biomes
    };
    let mut chunk = VoxelChunk::new_empty(cx, cz);
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let outpost_y = sample_raw_continental_height_with_ceiling(world_seed, ceiling, 0, 0);
    let chunk_volcano = crate::volcano::chunk_volcano_site(world_seed, ceiling, cx, cz);

    let rivers = collect_rivers_for_bounds_with_ceiling(
        world_seed,
        ceiling,
        base_wx - 12,
        base_wx + (CHUNK_SIZE_X as i32) + 12,
        base_wz - 12,
        base_wz + (CHUNK_SIZE_Z as i32) + 12,
    );

    let mut solid_tops = [[0i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut surface_blocks = [[BLOCK_MEADOW_TURF; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut subsurface_blocks = [[BLOCK_RICH_LOAM; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut water_tops = [[0i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut is_river_col = [[false; CHUNK_SIZE_X]; CHUNK_SIZE_Z];

    // Precompute padded 18x18 land heights for seamless slope/cliff detection across chunk borders
    let mut padded_land_h = [[0i32; CHUNK_SIZE_X + 2]; CHUNK_SIZE_Z + 2];
    let mut col_biomes: Vec<&BiomeDefPack> = Vec::with_capacity(CHUNK_SIZE_X * CHUNK_SIZE_Z);
    let mut col_rivers: Vec<Option<crate::waterways::RiverSample>> =
        Vec::with_capacity(CHUNK_SIZE_X * CHUNK_SIZE_Z);

    // World-aligned 6x6 lattice (stride 4 covering lx/lz in -1..=16 via nodes {-4, 0, 4, 8, 12, 16}).
    // Because CHUNK_SIZE_X/Z = 16 is a multiple of 4, adjacent chunks share identical boundary nodes,
    // guaranteeing 100% seamless chunk borders while cutting biome-blend & continental height work by ~9x!
    let mut blend_grid = [[(0.0_f64, 1.0_f64); 6]; 6];
    let mut base_h_grid = [[FLAT_WORLD_SURFACE_Y as f64; 6]; 6];
    let mut uniform_biome: Option<&BiomeDefPack> = None;
    if ceiling > 0 {
        // Quick check: if the 4 outer corners + center share one biome and the ±32m halo also matches,
        // we can skip all 324 per-column biome lookups AND all 36x8 neighborhood blend lookups!
        let c_biome = sample_biome_at(world_seed, base_wx + 8, base_wz + 8, biome_list);
        let halo_same = sample_biome_at(world_seed, base_wx - 28, base_wz - 28, biome_list).id
            == c_biome.id
            && sample_biome_at(world_seed, base_wx + 44, base_wz - 28, biome_list).id == c_biome.id
            && sample_biome_at(world_seed, base_wx - 28, base_wz + 44, biome_list).id == c_biome.id
            && sample_biome_at(world_seed, base_wx + 44, base_wz + 44, biome_list).id == c_biome.id
            && sample_biome_at(world_seed, base_wx + 8, base_wz - 28, biome_list).id == c_biome.id
            && sample_biome_at(world_seed, base_wx + 8, base_wz + 44, biome_list).id == c_biome.id
            && sample_biome_at(world_seed, base_wx - 28, base_wz + 8, biome_list).id == c_biome.id
            && sample_biome_at(world_seed, base_wx + 44, base_wz + 8, biome_list).id == c_biome.id;
        let mut all_lattice_same = halo_same;
        let mut lattice_biomes = [[c_biome; 6]; 6];
        for gz in 0..6 {
            let wz = base_wz - 4 + (gz as i32) * 4;
            for gx in 0..6 {
                let wx = base_wx - 4 + (gx as i32) * 4;
                base_h_grid[gz][gx] =
                    sample_raw_continental_height_with_ceiling(world_seed, ceiling, wx, wz) as f64;
                let sb = sample_biome_at(world_seed, wx, wz, biome_list);
                if sb.id != c_biome.id {
                    all_lattice_same = false;
                }
                lattice_biomes[gz][gx] = sb;
            }
        }
        for gz in 0..6 {
            let wz = base_wz - 4 + (gz as i32) * 4;
            for gx in 0..6 {
                let wx = base_wx - 4 + (gx as i32) * 4;
                let b = lattice_biomes[gz][gx];
                blend_grid[gz][gx] = if all_lattice_same {
                    (b.elevation_bias as f64, b.roughness as f64)
                } else {
                    crate::sample_blended_biome_terrain(world_seed, wx, wz, b, biome_list)
                };
            }
        }
        if all_lattice_same {
            uniform_biome = Some(c_biome);
        }
    }

    let sea_f = sea_level_for_ceiling(ceiling) as f64;
    let headroom_above = (max_y as f64 - sea_f).max(4.0);
    let biome_elev_scale = (headroom_above / 320.0).clamp(0.10, 3.0);
    let biome_rough_scale = (headroom_above / 640.0).clamp(0.10, 2.2);

    for pz in 0..(CHUNK_SIZE_Z + 2) {
        let rel_z = (pz as i32) + 3; // lx/lz = pz - 1, shifted by +4 => 3..=20
        let gz0 = ((rel_z / 4) as usize).min(4);
        let tz = ((rel_z - (gz0 as i32) * 4) as f64) * 0.25;
        for px in 0..(CHUNK_SIZE_X + 2) {
            let wx = base_wx + (px as i32) - 1;
            let wz = base_wz + (pz as i32) - 1;
            let biome = match uniform_biome {
                Some(ub) => ub,
                None => sample_biome_at(world_seed, wx, wz, biome_list),
            };
            let land_h = if ceiling == 0 {
                (FLAT_WORLD_SURFACE_Y, false)
            } else {
                let rel_x = (px as i32) + 3;
                let gx0 = ((rel_x / 4) as usize).min(4);
                let tx = ((rel_x - (gx0 as i32) * 4) as f64) * 0.25;
                let (e00, r00) = blend_grid[gz0][gx0];
                let (e10, r10) = blend_grid[gz0][gx0 + 1];
                let (e01, r01) = blend_grid[gz0 + 1][gx0];
                let (e11, r11) = blend_grid[gz0 + 1][gx0 + 1];
                let e0 = e00 + (e10 - e00) * tx;
                let e1 = e01 + (e11 - e01) * tx;
                let r0 = r00 + (r10 - r00) * tx;
                let r1 = r01 + (r11 - r01) * tx;
                let blended_elev = e0 + (e1 - e0) * tz;
                let blended_rough = r0 + (r1 - r0) * tz;

                let base_h = if wx.abs() <= 48 && wz.abs() <= 48 {
                    sample_raw_continental_height_with_ceiling(world_seed, ceiling, wx, wz) as f64
                } else {
                    let h00 = base_h_grid[gz0][gx0];
                    let h10 = base_h_grid[gz0][gx0 + 1];
                    let h01 = base_h_grid[gz0 + 1][gx0];
                    let h11 = base_h_grid[gz0 + 1][gx0 + 1];
                    let h0 = h00 + (h10 - h00) * tx;
                    let h1 = h01 + (h11 - h01) * tx;
                    h0 + (h1 - h0) * tz
                };

                let dist_sq = (wx as f64) * (wx as f64) + (wz as f64) * (wz as f64);
                let biome_blend = ((dist_sq.sqrt() - 64.0) / 56.0).clamp(0.0, 1.0);
                let micro =
                    value_noise_2d(world_seed ^ 0x8888, (wx as f64) * 0.09, (wz as f64) * 0.09)
                        - 0.5;
                let biome_offset = (blended_elev * 2.2 * biome_elev_scale
                    + micro * ((blended_rough - 1.0) * 14.0 * biome_rough_scale))
                    * biome_blend;
                let mut h_val =
                    soft_clamp_ceiling(base_h + biome_offset, sea_level, max_y).round() as i32;
                let mut volcano_blocks_river = false;
                if let Some(vc) = chunk_volcano.and_then(|(vrx, vrz, site)| {
                    crate::volcano::sample_volcano_column_for_site(
                        world_seed, vrx, vrz, site, wx, wz, h_val,
                    )
                }) {
                    h_val = soft_clamp_ceiling((h_val + vc.delta_y) as f64, sea_level, max_y)
                        .round() as i32;
                    volcano_blocks_river = vc.in_caldera || vc.slope_t > 0.25;
                }
                if dist_sq < 112.0 * 112.0 {
                    h_val = h_val.max(sea_level + 2);
                }
                (h_val, volcano_blocks_river)
            };
            let (mut land_h, volcano_blocks_river) = land_h;
            let river = if !volcano_blocks_river
                && (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) >= 112 * 112
            {
                sample_river_from_segments(&rivers, wx, wz)
            } else {
                None
            };
            if let Some(r) = river {
                if !r.in_channel {
                    land_h = apply_river_bank_to_land_height(land_h, r, sea_level);
                }
            }
            padded_land_h[pz][px] = land_h;
            if (1..=CHUNK_SIZE_X).contains(&px) && (1..=CHUNK_SIZE_Z).contains(&pz) {
                col_biomes.push(biome);
                col_rivers.push(river);
            }
        }
    }

    let mut min_solid_y = i32::MAX;

    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let wz = base_wz + (lz as i32);
            let idx = lz * CHUNK_SIZE_X + lx;
            let biome = col_biomes[idx];
            let river = col_rivers[idx];
            let land_h = padded_land_h[lz + 1][lx + 1];

            if let Some(r) = river {
                if r.in_channel {
                    let bed = r.riverbed_y.max(4);
                    let wtop = r
                        .cascade_top_y
                        .max(r.water_y)
                        .min((CHUNK_SIZE_Y as i32) - 2);
                    let bed_b =
                        resolve_riverbed_block(world_seed, ceiling, wx, wz, bed, sea_level, r);
                    solid_tops[lz][lx] = bed;
                    water_tops[lz][lx] = wtop;
                    is_river_col[lz][lx] = true;
                    surface_blocks[lz][lx] = bed_b;
                    subsurface_blocks[lz][lx] = bed_b;
                    min_solid_y = min_solid_y.min(bed);
                    continue;
                }
            }

            let slope = (land_h - padded_land_h[lz + 1][lx])
                .abs()
                .max((land_h - padded_land_h[lz + 1][lx + 2]).abs())
                .max((land_h - padded_land_h[lz][lx + 1]).abs())
                .max((land_h - padded_land_h[lz + 2][lx + 1]).abs());

            solid_tops[lz][lx] = land_h;
            min_solid_y = min_solid_y.min(land_h);

            if ceiling == 0 {
                water_tops[lz][lx] = 0;
                surface_blocks[lz][lx] = if is_block_collidable(biome.surface_block_id) {
                    biome.surface_block_id
                } else {
                    BLOCK_PERMAFROST_TURF
                };
                subsurface_blocks[lz][lx] = biome.subsurface_block_id;
            } else if land_h < sea_level {
                water_tops[lz][lx] = sea_level;
                let ab = crate::aquatic::sample_aquatic_biome_at(
                    world_seed,
                    ceiling,
                    wx,
                    wz,
                    land_h.max(2),
                    sea_level,
                    false,
                    0.0,
                    0.0,
                );
                let floor_b = crate::aquatic::resolve_aquatic_floor_block(
                    world_seed,
                    wx,
                    wz,
                    land_h.max(2),
                    sea_level,
                    ab,
                );
                surface_blocks[lz][lx] = floor_b;
                subsurface_blocks[lz][lx] = BLOCK_STORM_SLATE;
            } else {
                water_tops[lz][lx] = 0;
                let mat = resolve_surface_material_with_slope(
                    world_seed, wx, wz, land_h, slope, biome, false, sea_level, max_y,
                );
                let volc_col = chunk_volcano.and_then(|(vrx, vrz, site)| {
                    crate::volcano::sample_volcano_column_for_site(
                        world_seed, vrx, vrz, site, wx, wz, land_h,
                    )
                });
                if let Some(vc) = volc_col.filter(|v| v.on_slope) {
                    let fumarole = value_noise_2d(
                        world_seed ^ 0x564F_4C4D,
                        wx as f64 * 0.14,
                        wz as f64 * 0.14,
                    );
                    let fissure = value_noise_2d(
                        world_seed ^ 0x564F_4C4E,
                        wx as f64 * 0.22,
                        wz as f64 * 0.22,
                    );
                    let slope_b = if vc.active && vc.slope_t > 0.74 && fissure > 0.72 {
                        BLOCK_MAGMA_CRUST
                    } else if vc.slope_t > 0.35 && fumarole > 0.80 {
                        BLOCK_SULFUR_CRUST
                    } else if vc.slope_t < 0.22 && fissure < 0.42 {
                        BLOCK_STORM_SLATE
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    };
                    surface_blocks[lz][lx] = slope_b;
                    subsurface_blocks[lz][lx] = BLOCK_VOLCANIC_BASALT;
                } else if let Some(vc) = volc_col.filter(|v| v.in_caldera) {
                    surface_blocks[lz][lx] = if land_h <= vc.caldera_lava_y {
                        BLOCK_MAGMA_CRUST
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    };
                    subsurface_blocks[lz][lx] = BLOCK_VOLCANIC_BASALT;
                } else {
                    surface_blocks[lz][lx] = mat;
                    subsurface_blocks[lz][lx] =
                        if land_h >= sea_level + subsurface_stone_alt || mat == BLOCK_STORM_SLATE {
                            BLOCK_STORM_SLATE
                        } else {
                            biome.subsurface_block_id
                        };
                }
            }
        }
    }

    // Fast uniform stone fill for every 16x16x16 section strictly below all column strata tops!
    let uniform_stone_top = (min_solid_y - 4).max(0);
    let uniform_sy_count = (uniform_stone_top as usize) / SECTION_SIZE_Y;
    for sy in 0..uniform_sy_count {
        chunk.fill_section_uniform(sy as i32, BLOCK_STORM_SLATE);
    }

    let strata_start_y = (uniform_sy_count * SECTION_SIZE_Y) as i32;
    let mut max_strata_y = strata_start_y;
    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            max_strata_y = max_strata_y.max(solid_tops[lz][lx]).max(water_tops[lz][lx]);
        }
    }
    let max_strata_sy = (max_strata_y.max(0) as usize) / SECTION_SIZE_Y;
    for sy in uniform_sy_count..=max_strata_sy {
        let sec_y0 = (sy * SECTION_SIZE_Y) as i32;
        let sec_y1 = (sec_y0 + (SECTION_SIZE_Y as i32) - 1).min((CHUNK_SIZE_Y as i32) - 1);
        let Some(sec_slice) = chunk.ensure_dense_section_mut(sy as i32) else {
            continue;
        };
        for lz in 0..CHUNK_SIZE_Z {
            let lz_off = lz * CHUNK_SIZE_X;
            for lx in 0..CHUNK_SIZE_X {
                let surf_y = solid_tops[lz][lx];
                let surf_b = surface_blocks[lz][lx];
                let sub_b = subsurface_blocks[lz][lx];
                let wtop = water_tops[lz][lx];
                let river_col = is_river_col[lz][lx];

                let s_lo = sec_y0.max(0);
                let s_hi = surf_y.min(sec_y1);
                for y in s_lo..=s_hi {
                    let b = if y == 0 {
                        BLOCK_MANTLETITE
                    } else if y < surf_y - 3 {
                        BLOCK_STORM_SLATE
                    } else if y < surf_y {
                        sub_b
                    } else {
                        surf_b
                    };
                    let ry = (y - sec_y0) as usize;
                    sec_slice[ry * (CHUNK_SIZE_Z * CHUNK_SIZE_X) + lz_off + lx] = b;
                }

                if wtop > surf_y {
                    let w_lo = (surf_y + 1).max(sec_y0);
                    let w_hi = wtop.min(sec_y1);
                    if w_lo <= w_hi {
                        let water_id = if river_col {
                            BLOCK_RIVER_WATER
                        } else {
                            BLOCK_WATER
                        };
                        let freeze_surface = if !river_col
                            && col_biomes[lz * CHUNK_SIZE_X + lx].climate == BiomeClimate::Snowy
                        {
                            let wx_i = base_wx + (lx as i32);
                            let wz_i = base_wz + (lz as i32);
                            let floe_n = fbm_2d(
                                world_seed ^ 0x1CE0_F10E,
                                wx_i as f64 * 0.055,
                                wz_i as f64 * 0.055,
                                2,
                                2.0,
                                0.5,
                            );
                            floe_n > 0.42
                        } else {
                            false
                        };
                        for wy in w_lo..=w_hi {
                            let b = if freeze_surface && wy == wtop {
                                BLOCK_ICE
                            } else {
                                water_id
                            };
                            let ry = (wy - sec_y0) as usize;
                            sec_slice[ry * (CHUNK_SIZE_Z * CHUNK_SIZE_X) + lz_off + lx] = b;
                        }
                    }
                }
            }
        }
    }

    if ceiling > 0 {
        // Carve 3D cave tunnels, vaulted caverns, underground aquifers & diverse subterranean biomes
        let mut col_climates = [BiomeClimate::Temperate; CHUNK_SIZE_X * CHUNK_SIZE_Z];
        for (dst, biome) in col_climates.iter_mut().zip(col_biomes.iter()) {
            *dst = biome.climate;
        }
        carve_chunk_caves_with_climates_and_rivers(
            world_seed,
            ceiling,
            &mut chunk,
            &solid_tops,
            &rivers,
            &col_climates,
            Some(&is_river_col),
        );
    }

    // Seed mineable mineral & fuel veins inside rock strata and cave walls
    stamp_chunk_ore_veins(world_seed, outpost_y, &mut chunk, &solid_tops);
    stamp_chunk_oil_reservoirs(world_seed, ceiling, outpost_y, &mut chunk, &solid_tops);
    if ceiling > 0 {
        // Fill volcano calderas and active vertical magma conduits down to the deep magma table.
        if let Some((vrx, vrz, vsite)) = chunk_volcano {
            let lava_table = crate::caves::lava_table_y_for_ceiling(ceiling);
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    if is_river_col[lz][lx] {
                        continue;
                    }
                    let wx = base_wx + (lx as i32);
                    let wz = base_wz + (lz as i32);
                    let land_h = solid_tops[lz][lx];
                    if water_tops[lz][lx] > land_h {
                        continue;
                    }
                    if let Some(vc) = crate::volcano::sample_volcano_column_for_site(
                        world_seed, vrx, vrz, vsite, wx, wz, land_h,
                    ) {
                        let fill_top = vc.caldera_lava_y.min((CHUNK_SIZE_Y as i32) - 2);
                        let seal_cell =
                            |chunk: &mut VoxelChunk,
                             lx: usize,
                             wy: usize,
                             lz: usize,
                             fallback_lava_ok: bool| {
                                let b = chunk.get(lx, wy, lz);
                                if fallback_lava_ok && is_lava_block(b) {
                                    return;
                                }
                                if is_water_block(b) || b == BLOCK_ICE {
                                    chunk.set(lx, wy, lz, BLOCK_OBSIDIAN_GLASS);
                                } else if !is_block_collidable(b)
                                    || (crate::is_fluid_block(b) && !is_lava_block(b))
                                {
                                    chunk.set(lx, wy, lz, BLOCK_VOLCANIC_BASALT);
                                }
                            };
                        if vc.in_caldera {
                            // Restore caldera floor if cave carving or non-solid blocks punched through the bowl.
                            if land_h > 0 && land_h < CHUNK_SIZE_Y as i32 {
                                let floor_y = land_h as usize;
                                let fb = chunk.get(lx, floor_y, lz);
                                if !is_block_collidable(fb)
                                    || fb == BLOCK_ICE
                                    || (crate::is_fluid_block(fb) && !is_lava_block(fb))
                                {
                                    chunk.set(
                                        lx,
                                        floor_y,
                                        lz,
                                        if is_water_block(fb) || fb == BLOCK_ICE {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else if land_h <= fill_top {
                                            BLOCK_MAGMA_CRUST
                                        } else {
                                            BLOCK_VOLCANIC_BASALT
                                        },
                                    );
                                }
                                if land_h > 1 {
                                    seal_cell(&mut chunk, lx, (land_h - 1) as usize, lz, false);
                                }
                            }
                            if land_h < fill_top {
                                let cap_b = if vc.active {
                                    BLOCK_LAVA
                                } else {
                                    BLOCK_OBSIDIAN_GLASS
                                };
                                for wy in (land_h + 1)..=fill_top {
                                    if wy > 0 {
                                        chunk.set(lx, wy as usize, lz, cap_b);
                                    }
                                }
                            } else {
                                // Seal any cave/oil/ice/flora pockets inside dry inner crater walls.
                                let seal_lo = (fill_top - 10).max(2);
                                let seal_hi = land_h.min((CHUNK_SIZE_Y as i32) - 2);
                                for wy in seal_lo..=seal_hi {
                                    seal_cell(&mut chunk, lx, wy as usize, lz, false);
                                }
                            }
                            if vc.in_conduit && vc.active {
                                for wy in lava_table.max(2)..=fill_top {
                                    chunk.set(lx, wy as usize, lz, BLOCK_LAVA);
                                    // Encase conduit shafts cutting through caves/water/oil/ice below land_h.
                                    if wy < land_h {
                                        for (dx, dz) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)]
                                        {
                                            let nx = lx as isize + dx;
                                            let nz = lz as isize + dz;
                                            if nx >= 0
                                                && nx < CHUNK_SIZE_X as isize
                                                && nz >= 0
                                                && nz < CHUNK_SIZE_Z as isize
                                            {
                                                seal_cell(
                                                    &mut chunk,
                                                    nx as usize,
                                                    wy as usize,
                                                    nz as usize,
                                                    true,
                                                );
                                            }
                                        }
                                    }
                                }
                            } else if vc.in_conduit_wall && vc.active {
                                let wall_hi = land_h.min(fill_top);
                                for wy in lava_table.max(2)..=wall_hi {
                                    seal_cell(&mut chunk, lx, wy as usize, lz, false);
                                }
                            }
                        } else if vc.on_slope && land_h >= fill_top - 1 {
                            // Seal any cave/oil/ice/flora pockets near the outer crater rim so lava cannot leak out.
                            let seal_lo = (fill_top - 10).max(2);
                            let seal_hi = land_h.min((CHUNK_SIZE_Y as i32) - 2);
                            for wy in seal_lo..=seal_hi {
                                seal_cell(&mut chunk, lx, wy as usize, lz, false);
                            }
                        }
                    }
                }
            }
        }
        crate::megastructures::stamp_chunk_megastructures(
            world_seed,
            ceiling,
            &mut chunk,
            &solid_tops,
            biome_list,
            &rivers,
        );
        // Final worldgen fluid pass: cool lava-water contacts and seal floating fluid cells.
        crate::caves::sanitize_chunk_fluids(&mut chunk);
        stamp_chunk_aquatic_features(
            world_seed,
            ceiling,
            &mut chunk,
            &solid_tops,
            &water_tops,
            &is_river_col,
            &col_biomes,
            &col_rivers,
        );
    }

    // Starter Aetherwork outpost & irrigated farm around (0, outpost_y, 0)
    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let wz = base_wz + (lz as i32);

            if (-4..=4).contains(&wx) && (-4..=4).contains(&wz) {
                for clear_y in (outpost_y + 1)..(outpost_y + 8).min(CHUNK_SIZE_Y as i32) {
                    chunk.set(lx, clear_y as usize, lz, BLOCK_AIR);
                }
                let is_rim = wx.abs() == 4 || wz.abs() == 4;
                let floor_block = if is_rim {
                    BLOCK_COPPER_COIL
                } else {
                    BLOCK_BRASS_CASING
                };
                chunk.set(lx, outpost_y as usize, lz, floor_block);

                if wx == 0 && wz == 0 {
                    chunk.set(lx, (outpost_y + 1) as usize, lz, BLOCK_COPPER_COIL);
                }

                if wx.abs() == 4 && wz.abs() == 4 {
                    chunk.set(lx, (outpost_y + 1) as usize, lz, BLOCK_BRASS_CASING);
                    chunk.set(lx, (outpost_y + 2) as usize, lz, BLOCK_AETHER_GLASS);
                }
            }

            if (6..=10).contains(&wx) && (-3..=3).contains(&wz) {
                let farm_y = outpost_y;
                chunk.set(lx, (farm_y + 1) as usize, lz, BLOCK_AIR);
                if wx == 8 {
                    chunk.set(lx, farm_y as usize, lz, BLOCK_WATER);
                } else {
                    chunk.set(lx, farm_y as usize, lz, BLOCK_RICH_LOAM);
                }
            }
        }
    }

    stamp_chunk_trees(
        world_seed,
        ceiling,
        &mut chunk,
        biome_list,
        &rivers,
        Some(&col_rivers),
    );
    stamp_chunk_wild_flora(
        world_seed,
        ceiling,
        &mut chunk,
        &solid_tops,
        &water_tops,
        &is_river_col,
        &col_biomes,
        &col_rivers,
    );
    stamp_chunk_mantletite_floor(world_seed, ceiling, &mut chunk);
    chunk.retain_sections(|_, sec| {
        sec.simplify();
        !sec.is_all_air()
    });
    chunk.modified = false;
    chunk
}

/// Seals `y = 0` solidly with unbreakable [`BLOCK_MANTLETITE`] across every world ceiling, and on
/// non-flat worlds (`ceiling > 0`) adds a deterministic jagged crust transition into existing solid
/// rock at `y = 1..=2` without disturbing carved caves or fluids.
fn stamp_chunk_mantletite_floor(world_seed: u64, ceiling: u32, chunk: &mut VoxelChunk) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            chunk.set(lx, 0, lz, BLOCK_MANTLETITE);
            if ceiling > 0 {
                let wx = base_wx + lx as i32;
                let wz = base_wz + lz as i32;
                let u1 = hash_2d(world_seed ^ 0x4D41_4E54_4C45_0001, wx, wz);
                if u1 < 0.56 && is_block_collidable(chunk.get(lx, 1, lz)) {
                    chunk.set(lx, 1, lz, BLOCK_MANTLETITE);
                    let u2 = hash_2d(world_seed ^ 0x4D41_4E54_4C45_0002, wx, wz);
                    if u2 < 0.24 && is_block_collidable(chunk.get(lx, 2, lz)) {
                        chunk.set(lx, 2, lz, BLOCK_MANTLETITE);
                    }
                }
            }
        }
    }
}

/// Stamps biome-specific submerged aquatic flora, coral reef mounds, hydrothermal chimneys,
/// floating Sun-Lotus Pads, polar ice hummocks, and shoreline reeds into water columns.
#[allow(clippy::too_many_arguments)]
fn stamp_chunk_aquatic_features(
    world_seed: u64,
    ceiling: u32,
    chunk: &mut VoxelChunk,
    solid_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    water_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    is_river_col: &[[bool; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    col_biomes: &[&BiomeDefPack],
    col_rivers: &[Option<RiverSample>],
) {
    use crate::aquatic::{sample_aquatic_biome_at, AquaticBiome};
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_y = (CHUNK_SIZE_Y as i32) - 2;

    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            let wtop = water_tops[lz][lx];
            let floor_y = solid_tops[lz][lx];
            if wtop <= floor_y || floor_y <= 1 || wtop >= max_y {
                continue;
            }
            let floor_b = chunk.get(lx, floor_y as usize, lz);
            if !is_block_collidable(floor_b) {
                continue;
            }
            let wx = base_wx + (lx as i32);
            let wz = base_wz + (lz as i32);
            let depth = wtop - floor_y;
            let idx = lz * CHUNK_SIZE_X + lx;
            let rv = col_rivers[idx];
            let is_river = is_river_col[lz][lx];
            let stream_s = rv.map(|r| r.stream_strength).unwrap_or(0.0);
            let half_w = rv.map(|r| r.half_width).unwrap_or(0.0);
            let ab = sample_aquatic_biome_at(
                world_seed, ceiling, wx, wz, floor_y, wtop, is_river, stream_s, half_w,
            );

            let r1 = hash_2d(world_seed ^ 0xA0A1_7101, wx, wz);
            let r2 = hash_2d(world_seed ^ 0xA0A1_7202, wx, wz);
            let patch = value_noise_2d(
                world_seed ^ 0xA0A1_7303,
                (wx as f64) * 0.14,
                (wz as f64) * 0.14,
            );
            let top_b = chunk.get(lx, wtop as usize, lz);
            let above_top = chunk.get(lx, (wtop + 1) as usize, lz);

            match ab {
                AquaticBiome::PolarPackIceSea => {
                    if top_b == BLOCK_ICE
                        && above_top == BLOCK_AIR
                        && col_biomes[idx].climate == BiomeClimate::Snowy
                    {
                        let floe_n = fbm_2d(
                            world_seed ^ 0x1CE0_F10E,
                            wx as f64 * 0.055,
                            wz as f64 * 0.055,
                            2,
                            2.0,
                            0.5,
                        );
                        if floe_n > 0.76 && r1 > 0.35 {
                            chunk.set(lx, (wtop + 1) as usize, lz, BLOCK_SNOW_DRIFT);
                        }
                    }
                }
                AquaticBiome::EmeraldKelpForest => {
                    if depth >= 5 && patch > 0.36 && r1 > 0.42 {
                        let max_h = (depth - 2).clamp(3, 18);
                        let kelp_h = 3 + ((r2 * max_h as f64) as i32).min(max_h);
                        for dy in 1..=kelp_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, BLOCK_KELP_FROND);
                            }
                        }
                    } else if depth >= 2 && patch > 0.28 && r1 > 0.36 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_SEAGRASS_TUFT);
                        }
                    }
                }
                AquaticBiome::SargassoAmberSea => {
                    if depth >= 5 && patch > 0.42 && r1 > 0.48 {
                        let max_h = (depth - 2).clamp(3, 14);
                        let kelp_h = 3 + ((r2 * max_h as f64) as i32).min(max_h);
                        for dy in 1..=kelp_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, BLOCK_KELP_FROND);
                            }
                        }
                    }
                    if is_water_block(top_b) && above_top == BLOCK_AIR && patch > 0.56 && r2 > 0.52
                    {
                        chunk.set(lx, (wtop + 1) as usize, lz, BLOCK_LOTUS_PAD);
                    }
                }
                AquaticBiome::SunkenClockworkShoals => {
                    if depth >= 5 && patch > 0.50 && r1 > 0.58 {
                        let max_h = (depth - 2).clamp(3, 12);
                        let kelp_h = 3 + ((r2 * max_h as f64) as i32).min(max_h);
                        for dy in 1..=kelp_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, BLOCK_KELP_FROND);
                            }
                        }
                    } else if depth >= 2 && r1 > 0.72 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_SEAGRASS_TUFT);
                        }
                    }
                }
                AquaticBiome::DrownedArcologyDistrict => {
                    if depth >= 4 && patch > 0.54 && r1 > 0.84 {
                        let stub_h = (2 + (r2 * 3.99) as i32).min(depth - 2);
                        let mut top_stub = floor_y;
                        for dy in 1..=stub_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                let pb = if dy == stub_h && r2 > 0.68 {
                                    BLOCK_SURGE_CONDUIT
                                } else if (wx + wz + dy).rem_euclid(3) == 0 {
                                    BLOCK_PRECURSOR_ALLOY
                                } else {
                                    BLOCK_FERROCRETE
                                };
                                chunk.set(lx, y, lz, pb);
                                top_stub = floor_y + dy;
                            }
                        }
                        if top_stub + 1 < wtop
                            && is_water_block(chunk.get(lx, (top_stub + 1) as usize, lz))
                            && r2 > 0.35
                        {
                            chunk.set(lx, (top_stub + 1) as usize, lz, BLOCK_PRISM_CORAL);
                        }
                    } else if depth >= 5 && patch > 0.48 && r1 > 0.62 {
                        let kelp_h = (2 + (r2 * 6.0) as i32).min(depth - 2);
                        for dy in 1..=kelp_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, BLOCK_KELP_FROND);
                            }
                        }
                    }
                }
                AquaticBiome::SunkenConduitTrench => {
                    if depth >= 5 && patch > 0.50 && r1 > 0.82 {
                        let post_h = (2 + (r2 * 4.99) as i32).min(depth - 2);
                        let mut top_post = floor_y;
                        for dy in 1..=post_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                let pb = if dy == post_h {
                                    BLOCK_SURGE_CONDUIT
                                } else {
                                    BLOCK_PRECURSOR_ALLOY
                                };
                                chunk.set(lx, y, lz, pb);
                                top_post = floor_y + dy;
                            }
                        }
                        if top_post + 1 < wtop
                            && is_water_block(chunk.get(lx, (top_post + 1) as usize, lz))
                            && r2 > 0.58
                        {
                            chunk.set(lx, (top_post + 1) as usize, lz, BLOCK_ABYSSAL_ANEMONE);
                        }
                    } else if depth >= 4 && patch > 0.70 && r1 > 0.90 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_THERMAL_VENT);
                        }
                    }
                }
                AquaticBiome::SapphireOpenOcean => {
                    if (5..=28).contains(&depth) && patch > 0.56 && r1 > 0.68 {
                        let max_h = (depth - 2).clamp(3, 12);
                        let kelp_h = 3 + ((r2 * max_h as f64) as i32).min(max_h);
                        for dy in 1..=kelp_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, BLOCK_KELP_FROND);
                            }
                        }
                    }
                }
                AquaticBiome::SunlitPrismReef | AquaticBiome::AzureAtollLagoon => {
                    if depth >= 4 && patch > 0.58 && r1 > 0.60 {
                        let mound_h = 1 + ((r2 * 2.99) as i32).min((depth - 2).clamp(1, 3));
                        let mound_b = match (wx.wrapping_add(wz)).rem_euclid(3) {
                            0 => BLOCK_SANDSTONE_CARVED,
                            1 => BLOCK_SALT_CRYSTAL,
                            _ => BLOCK_GLOW_LICHEN,
                        };
                        let mut top_mound_y = floor_y;
                        for dy in 1..=mound_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, mound_b);
                                top_mound_y = floor_y + dy;
                            }
                        }
                        if top_mound_y + 1 < wtop
                            && is_water_block(chunk.get(lx, (top_mound_y + 1) as usize, lz))
                        {
                            chunk.set(lx, (top_mound_y + 1) as usize, lz, BLOCK_PRISM_CORAL);
                        }
                    } else if depth >= 2 && r1 > 0.60 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(
                                lx,
                                y,
                                lz,
                                if r2 > 0.44 {
                                    BLOCK_PRISM_CORAL
                                } else {
                                    BLOCK_SEAGRASS_TUFT
                                },
                            );
                        }
                    } else if depth >= 2 && patch > 0.34 && r1 > 0.36 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_SEAGRASS_TUFT);
                        }
                    }
                }
                AquaticBiome::AbyssalBiolumeTrench | AquaticBiome::TwilightGlassSea => {
                    if depth >= 6 && patch > 0.66 && r1 > 0.80 {
                        let spire_h = (1 + (r2 * 3.0) as i32).min(depth - 2);
                        let spire_b = if ab == AquaticBiome::TwilightGlassSea && r2 > 0.68 {
                            BLOCK_AETHER_GLASS
                        } else if r2 > 0.56 {
                            BLOCK_VOID_AETHER_CRYSTAL
                        } else if r2 > 0.42 {
                            BLOCK_SOLAR_AETHER_CRYSTAL
                        } else {
                            BLOCK_AETHER_CRYSTAL
                        };
                        for dy in 1..=spire_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, spire_b);
                            }
                        }
                    } else if depth >= 3 && r1 > 0.72 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_ABYSSAL_ANEMONE);
                        }
                    }
                }
                AquaticBiome::HydrothermalVentAbyss | AquaticBiome::GeothermalMineralLake => {
                    if depth >= 4 && patch > 0.56 && r1 > 0.76 {
                        let max_ch = if ab == AquaticBiome::HydrothermalVentAbyss {
                            9
                        } else {
                            5
                        };
                        let chim_h = (2 + (r2 * (max_ch - 1) as f64) as i32).min(depth - 2);
                        if chim_h >= 2 {
                            for dy in 1..chim_h {
                                let y = (floor_y + dy) as usize;
                                if is_water_block(chunk.get(lx, y, lz)) {
                                    let b = if dy == 1 && r2 > 0.48 {
                                        BLOCK_SULFUR_CRUST
                                    } else {
                                        BLOCK_VOLCANIC_BASALT
                                    };
                                    chunk.set(lx, y, lz, b);
                                }
                            }
                            let vent_y = (floor_y + chim_h) as usize;
                            if is_water_block(chunk.get(lx, vent_y, lz)) {
                                chunk.set(lx, vent_y, lz, BLOCK_THERMAL_VENT);
                            }
                        }
                    } else if depth >= 2 && r1 > 0.68 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_ABYSSAL_ANEMONE);
                        }
                    }
                }
                AquaticBiome::LuminousLotusLake | AquaticBiome::SunkenCypressFen => {
                    if depth >= 2 && patch > 0.34 && r1 > 0.50 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_SEAGRASS_TUFT);
                        }
                    }
                    if is_water_block(top_b) && above_top == BLOCK_AIR && patch > 0.40 && r2 > 0.48
                    {
                        chunk.set(lx, (wtop + 1) as usize, lz, BLOCK_LOTUS_PAD);
                    }
                    if depth <= 2 && is_water_block(top_b) && above_top == BLOCK_AIR && r1 > 0.78 {
                        let reed_b = if ab == AquaticBiome::SunkenCypressFen && r2 > 0.58 {
                            BLOCK_TIMBER_LOG
                        } else {
                            BLOCK_STORM_REED
                        };
                        let rh = 1 + ((r2 * 2.5) as i32).min(2);
                        for dy in 1..=rh {
                            let y = (wtop + dy) as usize;
                            if y < CHUNK_SIZE_Y && chunk.get(lx, y, lz) == BLOCK_AIR {
                                chunk.set(lx, y, lz, reed_b);
                            }
                        }
                    }
                }
                AquaticBiome::GrandAlluvialRiver | AquaticBiome::TidalMangroveEstuary => {
                    if depth >= 2 && patch > 0.36 && r1 > 0.52 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            let b = if ab == AquaticBiome::TidalMangroveEstuary && r2 > 0.74 {
                                BLOCK_PRISM_CORAL
                            } else {
                                BLOCK_SEAGRASS_TUFT
                            };
                            chunk.set(lx, y, lz, b);
                        }
                    }
                    if ab == AquaticBiome::GrandAlluvialRiver
                        && (stream_s < 0.72 || depth <= 4)
                        && is_water_block(top_b)
                        && above_top == BLOCK_AIR
                        && patch > 0.54
                        && r2 > 0.62
                    {
                        chunk.set(lx, (wtop + 1) as usize, lz, BLOCK_LOTUS_PAD);
                    }
                    if depth <= 2 && is_water_block(top_b) && above_top == BLOCK_AIR && r1 > 0.80 {
                        let prop_b = if ab == AquaticBiome::TidalMangroveEstuary && r2 > 0.50 {
                            BLOCK_TIMBER_LOG
                        } else {
                            BLOCK_STORM_REED
                        };
                        let rh = 1 + ((r2 * 2.2) as i32).min(2);
                        for dy in 1..=rh {
                            let y = (wtop + dy) as usize;
                            if y < CHUNK_SIZE_Y && chunk.get(lx, y, lz) == BLOCK_AIR {
                                chunk.set(lx, y, lz, prop_b);
                            }
                        }
                    }
                }
                AquaticBiome::AetherBrineInlandSea => {
                    if depth >= 3 && patch > 0.62 && r1 > 0.78 {
                        let spire_h = (1 + (r2 * 2.2) as i32).min(depth - 1);
                        for dy in 1..=spire_h {
                            let y = (floor_y + dy) as usize;
                            if is_water_block(chunk.get(lx, y, lz)) {
                                chunk.set(lx, y, lz, BLOCK_SALT_CRYSTAL);
                            }
                        }
                    }
                }
                AquaticBiome::MirrorAlpineTarn | AquaticBiome::EmeraldGorgeRiver => {
                    if depth >= 2 && patch > 0.50 && r1 > 0.70 {
                        let y = (floor_y + 1) as usize;
                        if is_water_block(chunk.get(lx, y, lz)) {
                            chunk.set(lx, y, lz, BLOCK_SEAGRASS_TUFT);
                        }
                    }
                }
            }
        }
    }
}

/// Stamps depth-stratified ore veins (Coal, Copper, Zinc, Iron, Gold, Aetherium) into dense stone sections.
fn stamp_chunk_ore_veins(
    world_seed: u64,
    outpost_y: i32,
    chunk: &mut VoxelChunk,
    solid_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let gx_min = (base_wx - 2).div_euclid(8);
    let gx_max = (base_wx + (CHUNK_SIZE_X as i32) + 1).div_euclid(8);
    let gz_min = (base_wz - 2).div_euclid(8);
    let gz_max = (base_wz + (CHUNK_SIZE_Z as i32) + 1).div_euclid(8);

    let stone_sections: Vec<(i32, Option<u16>)> = chunk
        .iter_sections()
        .filter_map(|(sy, sec)| match sec {
            ChunkSection::Dense(_) => Some((sy, None)),
            ChunkSection::Uniform(b) if matches!(*b, BLOCK_STORM_SLATE | BLOCK_VOLCANIC_BASALT) => {
                Some((sy, Some(*b)))
            }
            _ => None,
        })
        .collect();

    for (sy, uniform_b) in stone_sections {
        let sec_y0 = sy * (SECTION_SIZE_Y as i32);
        let sec_y1 = (sec_y0 + (SECTION_SIZE_Y as i32) - 1).min((CHUNK_SIZE_Y as i32) - 2);
        if sec_y1 < 4 {
            continue;
        }
        let mut lazy_vec: Option<Vec<u16>> = None;
        let gy_min = (sec_y0 - 2).div_euclid(8);
        let gy_max = (sec_y1 + 2).div_euclid(8);

        for gy in gy_min..=gy_max {
            for gz in gz_min..=gz_max {
                for gx in gx_min..=gx_max {
                    let vein_roll = hash_3d(world_seed ^ 0x4F52_4556, gx, gy, gz);
                    if vein_roll >= 0.34 {
                        continue;
                    }
                    let vx = gx * 8 + 2 + (hash_3d(world_seed ^ 0x101, gx, gy, gz) * 4.99) as i32;
                    let vy = gy * 8 + 2 + (hash_3d(world_seed ^ 0x202, gx, gy, gz) * 4.99) as i32;
                    let vz = gz * 8 + 2 + (hash_3d(world_seed ^ 0x303, gx, gy, gz) * 4.99) as i32;
                    if vy < 4 || vy >= (CHUNK_SIZE_Y as i32) - 2 {
                        continue;
                    }
                    if (vx as i64) * (vx as i64) + (vz as i64) * (vz as i64) < 10 * 10
                        && vy > outpost_y - 6
                    {
                        continue;
                    }

                    let clx = (vx - base_wx).clamp(0, (CHUNK_SIZE_X as i32) - 1) as usize;
                    let clz = (vz - base_wz).clamp(0, (CHUNK_SIZE_Z as i32) - 1) as usize;
                    let surf_approx = solid_tops[clz][clx];
                    if vy > surf_approx - 2 {
                        continue;
                    }
                    let depth = (surf_approx - vy).max(0);
                    let kind_roll = hash_3d(world_seed ^ 0x91E3_7A21, gx, gy, gz);
                    let ore_block = crate::materials::select_ore_for_depth(depth, kind_roll);

                    let max_manhattan = if vein_roll < 0.16 { 2 } else { 1 };
                    for dy in -1_i32..=1 {
                        let wy = vy + dy;
                        if wy < sec_y0 || wy > sec_y1 {
                            continue;
                        }
                        let ry = (wy - sec_y0) as usize;
                        for dz in -1_i32..=1 {
                            let wz = vz + dz;
                            let lz = wz - base_wz;
                            if !(0..(CHUNK_SIZE_Z as i32)).contains(&lz) {
                                continue;
                            }
                            for dx in -1_i32..=1 {
                                if dx.abs() + dy.abs() + dz.abs() > max_manhattan {
                                    continue;
                                }
                                let wx = vx + dx;
                                let lx = wx - base_wx;
                                if !(0..(CHUNK_SIZE_X as i32)).contains(&lx) {
                                    continue;
                                }
                                let idx = ry * (CHUNK_SIZE_Z * CHUNK_SIZE_X)
                                    + (lz as usize) * CHUNK_SIZE_X
                                    + (lx as usize);
                                if let Some(ub) = uniform_b {
                                    let v =
                                        lazy_vec.get_or_insert_with(|| vec![ub; SECTION_VOLUME]);
                                    v[idx] = ore_block;
                                } else if let Some(ChunkSection::Dense(dense)) =
                                    chunk.section_mut(sy)
                                {
                                    let v = dense.make_mut();
                                    if matches!(v[idx], BLOCK_STORM_SLATE | BLOCK_VOLCANIC_BASALT) {
                                        v[idx] = ore_block;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(v) = lazy_vec {
            chunk.set_section(sy, ChunkSection::Dense(DenseSectionData::new(v)));
        }
    }
}

/// Stamps underground crude oil reservoirs ringed by oil-bearing tar shale (`depth 22..=62`
/// on all worlds, plus deeper sedimentary pockets inside `Dense` rock strata on non-flat worlds).
fn stamp_chunk_oil_reservoirs(
    world_seed: u64,
    world_ceiling: u32,
    outpost_y: i32,
    chunk: &mut VoxelChunk,
    solid_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let gx_min = (base_wx - 4).div_euclid(8);
    let gx_max = (base_wx + (CHUNK_SIZE_X as i32) + 3).div_euclid(8);
    let gz_min = (base_wz - 4).div_euclid(8);
    let gz_max = (base_wz + (CHUNK_SIZE_Z as i32) + 3).div_euclid(8);
    let lava_table_y = crate::caves::lava_table_y_for_ceiling(world_ceiling);

    let stone_sections: Vec<(i32, Option<u16>)> = chunk
        .iter_sections()
        .filter_map(|(sy, sec)| match sec {
            ChunkSection::Dense(_) => Some((sy, None)),
            ChunkSection::Uniform(b) if matches!(*b, BLOCK_STORM_SLATE | BLOCK_VOLCANIC_BASALT) => {
                Some((sy, Some(*b)))
            }
            _ => None,
        })
        .collect();

    for (sy, uniform_b) in stone_sections {
        let sec_y0 = sy * (SECTION_SIZE_Y as i32);
        let sec_y1 = (sec_y0 + (SECTION_SIZE_Y as i32) - 1).min((CHUNK_SIZE_Y as i32) - 2);
        if sec_y1 < 6 {
            continue;
        }
        let mut lazy_vec: Option<Vec<u16>> = None;
        let gy_min = (sec_y0 - 3).div_euclid(8);
        let gy_max = (sec_y1 + 3).div_euclid(8);

        for gy in gy_min..=gy_max {
            for gz in gz_min..=gz_max {
                for gx in gx_min..=gx_max {
                    let oil_roll = hash_3d(world_seed ^ 0x4F1D_017A, gx, gy, gz);
                    if oil_roll >= 0.095 {
                        continue;
                    }
                    let vx = gx * 8 + 1 + (hash_3d(world_seed ^ 0x611, gx, gy, gz) * 5.99) as i32;
                    let vy = gy * 8 + 1 + (hash_3d(world_seed ^ 0x722, gx, gy, gz) * 5.99) as i32;
                    let vz = gz * 8 + 1 + (hash_3d(world_seed ^ 0x833, gx, gy, gz) * 5.99) as i32;
                    if vy < 6 || vy >= (CHUNK_SIZE_Y as i32) - 4 {
                        continue;
                    }
                    if (vx as i64) * (vx as i64) + (vz as i64) * (vz as i64) < 12 * 12
                        && vy > outpost_y - 10
                    {
                        continue;
                    }
                    let center_surf = sample_raw_continental_height_with_ceiling(
                        world_seed,
                        world_ceiling,
                        vx,
                        vz,
                    );
                    let depth = (center_surf - vy).max(0);
                    let in_shallow = (22..=62).contains(&depth);
                    let in_deep = world_ceiling > 0
                        && depth > 62
                        && vy >= lava_table_y + 12
                        && oil_roll < 0.036;
                    if !in_shallow && !in_deep {
                        continue;
                    }
                    // Skip solid-rock oil pockets centered inside carved cave air so shells never float.
                    if world_ceiling > 0 {
                        if is_cave_air_with_ceiling(
                            world_seed,
                            world_ceiling,
                            vx,
                            vy,
                            vz,
                            center_surf,
                        ) {
                            continue;
                        }
                        let clx_c = vx - base_wx;
                        let clz_c = vz - base_wz;
                        if (0..(CHUNK_SIZE_X as i32)).contains(&clx_c)
                            && (0..(CHUNK_SIZE_Z as i32)).contains(&clz_c)
                            && (0..(CHUNK_SIZE_Y as i32)).contains(&vy)
                            && chunk.get(clx_c as usize, vy as usize, clz_c as usize) == BLOCK_AIR
                        {
                            continue;
                        }
                    }
                    for dy in -3_i32..=2 {
                        let wy = vy + dy;
                        if wy < sec_y0 || wy > sec_y1 {
                            continue;
                        }
                        let ry = (wy - sec_y0) as usize;
                        for dz in -3_i32..=3 {
                            let wz = vz + dz;
                            let lz = wz - base_wz;
                            if !(0..(CHUNK_SIZE_Z as i32)).contains(&lz) {
                                continue;
                            }
                            for dx in -3_i32..=3 {
                                let wx = vx + dx;
                                let lx = wx - base_wx;
                                if !(0..(CHUNK_SIZE_X as i32)).contains(&lx) {
                                    continue;
                                }
                                let idx = ry * (CHUNK_SIZE_Z * CHUNK_SIZE_X)
                                    + (lz as usize) * CHUNK_SIZE_X
                                    + (lx as usize);
                                let cur_b = if let Some(ub) = uniform_b {
                                    lazy_vec.as_ref().map_or(ub, |v| v[idx])
                                } else if let Some(ChunkSection::Dense(dense)) = chunk.section(sy) {
                                    dense[idx]
                                } else {
                                    continue;
                                };
                                let ulx = lx as usize;
                                let uwy = wy as usize;
                                let ulz = lz as usize;
                                let thin_suspended_sliver = uwy > 0
                                    && uwy + 1 < CHUNK_SIZE_Y
                                    && chunk.get(ulx, uwy - 1, ulz) == BLOCK_AIR
                                    && chunk.get(ulx, uwy + 1, ulz) == BLOCK_AIR;
                                let write_b = if dy == -3 {
                                    let floor_ell = (dx * dx) as f32 / 6.25
                                        + ((-2_i32 * -2_i32) as f32) / 2.0
                                        + (dz * dz) as f32 / 6.25;
                                    if !thin_suspended_sliver
                                        && floor_ell <= 1.25
                                        && matches!(
                                            cur_b,
                                            BLOCK_STORM_SLATE | BLOCK_VOLCANIC_BASALT
                                        )
                                    {
                                        Some(BLOCK_TAR_SHALE)
                                    } else {
                                        None
                                    }
                                } else {
                                    let ell = (dx * dx) as f32 / 6.25
                                        + (dy * dy) as f32 / 2.0
                                        + (dz * dz) as f32 / 6.25;
                                    if ell > 1.85 || thin_suspended_sliver {
                                        None
                                    } else if ell <= 1.0 {
                                        if matches!(
                                            cur_b,
                                            BLOCK_STORM_SLATE | BLOCK_VOLCANIC_BASALT
                                        ) {
                                            let col_surf = solid_tops[ulz][ulx];
                                            let is_exposed_neighbor = |nb: u16| {
                                                !is_block_collidable(nb) && !is_crude_oil_block(nb)
                                            };
                                            let mut exposed_to_air = (uwy + 1 < CHUNK_SIZE_Y
                                                && is_exposed_neighbor(chunk.get(
                                                    ulx,
                                                    uwy + 1,
                                                    ulz,
                                                )))
                                                || (uwy > 0
                                                    && is_exposed_neighbor(chunk.get(
                                                        ulx,
                                                        uwy - 1,
                                                        ulz,
                                                    )))
                                                || (ulx > 0
                                                    && is_exposed_neighbor(chunk.get(
                                                        ulx - 1,
                                                        uwy,
                                                        ulz,
                                                    )))
                                                || (ulx + 1 < CHUNK_SIZE_X
                                                    && is_exposed_neighbor(chunk.get(
                                                        ulx + 1,
                                                        uwy,
                                                        ulz,
                                                    )))
                                                || (ulz > 0
                                                    && is_exposed_neighbor(chunk.get(
                                                        ulx,
                                                        uwy,
                                                        ulz - 1,
                                                    )))
                                                || (ulz + 1 < CHUNK_SIZE_Z
                                                    && is_exposed_neighbor(chunk.get(
                                                        ulx,
                                                        uwy,
                                                        ulz + 1,
                                                    )));
                                            if !exposed_to_air
                                                && world_ceiling > 0
                                                && (ulx == 0
                                                    || ulx + 1 == CHUNK_SIZE_X
                                                    || ulz == 0
                                                    || ulz + 1 == CHUNK_SIZE_Z)
                                            {
                                                let neighbor_exposed = |nx: i32, nz: i32| {
                                                    let n_surf =
                                                        sample_raw_continental_height_with_ceiling(
                                                            world_seed,
                                                            world_ceiling,
                                                            nx,
                                                            nz,
                                                        );
                                                    wy > n_surf - 2
                                                        || is_cave_air_with_ceiling(
                                                            world_seed,
                                                            world_ceiling,
                                                            nx,
                                                            wy,
                                                            nz,
                                                            col_surf,
                                                        )
                                                };
                                                exposed_to_air = (ulx == 0
                                                    && neighbor_exposed(wx - 1, wz))
                                                    || (ulx + 1 == CHUNK_SIZE_X
                                                        && neighbor_exposed(wx + 1, wz))
                                                    || (ulz == 0 && neighbor_exposed(wx, wz - 1))
                                                    || (ulz + 1 == CHUNK_SIZE_Z
                                                        && neighbor_exposed(wx, wz + 1));
                                            }
                                            let near_lava = !exposed_to_air
                                                && world_ceiling > 0
                                                && ((uwy + 1 < CHUNK_SIZE_Y
                                                    && is_lava_block(chunk.get(ulx, uwy + 1, ulz)))
                                                    || (uwy > 0
                                                        && is_lava_block(chunk.get(ulx, uwy - 1, ulz)))
                                                    || (ulx > 0
                                                        && is_lava_block(chunk.get(ulx - 1, uwy, ulz)))
                                                    || (ulx + 1 < CHUNK_SIZE_X
                                                        && is_lava_block(chunk.get(ulx + 1, uwy, ulz)))
                                                    || (ulz > 0
                                                        && is_lava_block(chunk.get(ulx, uwy, ulz - 1)))
                                                    || (ulz + 1 < CHUNK_SIZE_Z
                                                        && is_lava_block(chunk.get(ulx, uwy, ulz + 1)))
                                                    || crate::caves::is_coord_near_subterranean_lava(
                                                        world_seed,
                                                        world_ceiling,
                                                        wx,
                                                        wy,
                                                        wz,
                                                        col_surf,
                                                    ));
                                            Some(if near_lava || exposed_to_air {
                                                BLOCK_TAR_SHALE
                                            } else {
                                                BLOCK_CRUDE_OIL
                                            })
                                        } else {
                                            None
                                        }
                                    } else if matches!(
                                        cur_b,
                                        BLOCK_STORM_SLATE | BLOCK_VOLCANIC_BASALT
                                    ) {
                                        Some(BLOCK_TAR_SHALE)
                                    } else {
                                        None
                                    }
                                };
                                if let Some(wb) = write_b {
                                    if let Some(ub) = uniform_b {
                                        let v = lazy_vec
                                            .get_or_insert_with(|| vec![ub; SECTION_VOLUME]);
                                        v[idx] = wb;
                                    } else if let Some(ChunkSection::Dense(dense)) =
                                        chunk.section_mut(sy)
                                    {
                                        dense.make_mut()[idx] = wb;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(v) = lazy_vec {
            chunk.set_section(sy, ChunkSection::Dense(DenseSectionData::new(v)));
        }
    }
}

/// Places biome-specific ground flora (reeds, sage, cactus pears, berry bushes, flowers, ferns, mushrooms).
fn stamp_chunk_wild_flora(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    solid_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    water_tops: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    is_river_col: &[[bool; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    col_biomes: &[&BiomeDefPack],
    col_rivers: &[Option<RiverSample>],
) {
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);

    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let wz = base_wz + (lz as i32);
            if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < 14 * 14 {
                continue;
            }
            if is_river_col[lz][lx] {
                continue;
            }
            let surf_y = solid_tops[lz][lx];
            if surf_y <= 0 || surf_y + 1 >= (CHUNK_SIZE_Y as i32) {
                continue;
            }
            if water_tops[lz][lx] > surf_y {
                continue;
            }
            let surf_b = chunk.get(lx, surf_y as usize, lz);
            if !is_block_collidable(surf_b) {
                continue;
            }
            if chunk.get(lx, (surf_y + 1) as usize, lz) != BLOCK_AIR {
                continue;
            }

            let biome = col_biomes[lz * CHUNK_SIZE_X + lx];
            let bid = biome.id.as_str();

            // 0. Signature surreal biome surface outcrops, resonance spires & mineral crusts
            if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) >= 24 * 24 {
                let outcrop_roll = hash_2d(world_seed ^ 0x07C2_0901, wx, wz);
                let outcrop_sub = hash_2d(world_seed ^ 0x07C2_0902, wx, wz);
                let clear_above = |ch: &VoxelChunk, h: i32| -> bool {
                    if surf_y + h >= (CHUNK_SIZE_Y as i32) - 2 {
                        return false;
                    }
                    (1..=h).all(|dy| ch.get(lx, (surf_y + dy) as usize, lz) == BLOCK_AIR)
                };
                if matches!(
                    bid,
                    "aetherwork:aether_blossom_meadow"
                        | "aetherwork:sky_drift_highlands"
                        | "aetherwork:aether_mist_archipelago"
                        | "aetherwork:aurora_snowfields"
                        | "aetherwork:crystalline_snow_plains"
                ) {
                    if outcrop_roll > 0.978 {
                        let variant = (outcrop_sub * 4.0) as u32;
                        let h = 1 + (outcrop_sub * 2.99) as i32;
                        if variant == 0 && clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_AETHER_CRYSTAL);
                            }
                            continue;
                        } else if variant == 1 && clear_above(chunk, h + 1) {
                            let core_b = if matches!(
                                bid,
                                "aetherwork:aurora_snowfields"
                                    | "aetherwork:crystalline_snow_plains"
                            ) {
                                BLOCK_VOID_AETHER_CRYSTAL
                            } else {
                                BLOCK_AETHER_CRYSTAL
                            };
                            chunk.set(lx, (surf_y + 1) as usize, lz, core_b);
                            for dy in 2..=(h + 1) {
                                chunk.set(
                                    lx,
                                    (surf_y + dy) as usize,
                                    lz,
                                    BLOCK_AETHER_CRYSTAL_SPIRE,
                                );
                            }
                            continue;
                        } else if variant == 2 && clear_above(chunk, 1) {
                            chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_AETHER_CRYSTAL_CLUSTER);
                            continue;
                        } else if clear_above(chunk, h) {
                            let solid_b = if outcrop_sub > 0.88 {
                                BLOCK_SOLAR_AETHER_CRYSTAL
                            } else {
                                BLOCK_VOID_AETHER_CRYSTAL
                            };
                            chunk.set(lx, (surf_y + 1) as usize, lz, solid_b);
                            if h >= 2 {
                                chunk.set(
                                    lx,
                                    (surf_y + 2) as usize,
                                    lz,
                                    BLOCK_AETHER_CRYSTAL_SPIRE,
                                );
                            }
                            continue;
                        }
                    } else if matches!(
                        bid,
                        "aetherwork:aurora_snowfields" | "aetherwork:crystalline_snow_plains"
                    ) && matches!(
                        surf_b,
                        BLOCK_SNOW_DRIFT | BLOCK_ICE | BLOCK_PERMAFROST_TURF
                    ) && outcrop_roll > 0.960
                    {
                        let h = 1 + (outcrop_sub * 1.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_ICE);
                            }
                            continue;
                        }
                    }
                } else if matches!(
                    bid,
                    "aetherwork:amber_glass_desert" | "aetherwork:fulgurite_glass_dunes"
                ) {
                    if outcrop_roll > 0.964 {
                        let h = 1 + (outcrop_sub * 2.99) as i32;
                        if clear_above(chunk, h) {
                            let tip = if outcrop_sub > 0.72 {
                                BLOCK_SOLAR_AETHER_CRYSTAL
                            } else if outcrop_sub > 0.42 {
                                BLOCK_AMBER_RESIN
                            } else {
                                BLOCK_AETHER_GLASS
                            };
                            for dy in 1..=h {
                                let id = if dy == h { tip } else { BLOCK_OBSIDIAN_GLASS };
                                chunk.set(lx, (surf_y + dy) as usize, lz, id);
                            }
                            if tip == BLOCK_SOLAR_AETHER_CRYSTAL && clear_above(chunk, h + 1) {
                                chunk.set(
                                    lx,
                                    (surf_y + h + 1) as usize,
                                    lz,
                                    BLOCK_AETHER_CRYSTAL_SPIRE,
                                );
                            }
                            continue;
                        }
                    } else if outcrop_roll > 0.946 && clear_above(chunk, 1) {
                        chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_AMBER_RESIN);
                        continue;
                    }
                } else if matches!(
                    bid,
                    "aetherwork:obsidian_wastes" | "aetherwork:cinder_dunes"
                ) {
                    if outcrop_roll > 0.986 && surf_b == BLOCK_VOLCANIC_BASALT {
                        chunk.set(lx, surf_y as usize, lz, BLOCK_MAGMA_CRUST);
                        continue;
                    } else if outcrop_roll > 0.962 {
                        let h = 1 + (outcrop_sub * 1.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_OBSIDIAN_GLASS);
                            }
                            continue;
                        }
                    }
                } else if matches!(
                    bid,
                    "aetherwork:salt_pan_flats"
                        | "aetherwork:mirrored_salt_terraces"
                        | "aetherwork:gypsum_dunes"
                        | "aetherwork:mirage_alkali_flats"
                ) {
                    if outcrop_roll > 0.988 && clear_above(chunk, 1) {
                        let cb = if outcrop_sub > 0.66 {
                            BLOCK_AETHER_CRYSTAL_CLUSTER
                        } else if outcrop_sub > 0.33 {
                            BLOCK_AETHER_CRYSTAL_SPIRE
                        } else {
                            BLOCK_AETHER_CRYSTAL
                        };
                        chunk.set(lx, (surf_y + 1) as usize, lz, cb);
                        continue;
                    } else if outcrop_roll > 0.964 {
                        let h = 1 + (outcrop_sub * 1.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_SALT_CRYSTAL);
                            }
                            continue;
                        }
                    }
                } else if matches!(
                    bid,
                    "aetherwork:basalt_columns"
                        | "aetherwork:volcanic_crags"
                        | "aetherwork:polar_basalt_cliffs"
                        | "aetherwork:scoria_fields"
                ) {
                    if outcrop_roll > 0.962 {
                        let h = 1 + (outcrop_sub * 2.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_VOLCANIC_BASALT);
                            }
                            continue;
                        }
                    }
                } else if matches!(
                    bid,
                    "aetherwork:sulfur_caldera" | "aetherwork:fumarole_steppe"
                ) {
                    if outcrop_roll > 0.964 {
                        let h = 1 + (outcrop_sub * 1.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_SULFUR_CRUST);
                            }
                            continue;
                        }
                    }
                } else if matches!(
                    bid,
                    "aetherwork:petrified_scrub"
                        | "aetherwork:petrified_titan_graveyard"
                        | "aetherwork:ochre_badlands"
                        | "aetherwork:canyon_arches"
                ) {
                    if outcrop_roll > 0.968 {
                        let h = 1 + (outcrop_sub * 2.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                let id = if dy == h && outcrop_sub > 0.55 {
                                    BLOCK_AMBER_RESIN
                                } else {
                                    BLOCK_DRIPSTONE
                                };
                                chunk.set(lx, (surf_y + dy) as usize, lz, id);
                            }
                            continue;
                        }
                    }
                } else if matches!(
                    bid,
                    "aetherwork:overgrown_arcology_ruins"
                        | "aetherwork:reclaimed_canopy_megalopolis"
                ) {
                    let on_grid = wx.rem_euclid(16) < 4 || wz.rem_euclid(16) < 4;
                    let lane_patch =
                        hash_2d(world_seed ^ 0xA9C0_1101, wx.div_euclid(4), wz.div_euclid(4));
                    if on_grid && lane_patch > 0.34 {
                        chunk.set(lx, surf_y as usize, lz, BLOCK_PRECURSOR_PAVING);
                        if outcrop_roll > 0.965 && clear_above(chunk, 1) {
                            chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_FERROCRETE);
                        }
                        continue;
                    } else if outcrop_roll > 0.980 {
                        let h = 2 + (outcrop_sub * 2.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                chunk.set(lx, (surf_y + dy) as usize, lz, BLOCK_PRECURSOR_ALLOY);
                            }
                            continue;
                        }
                    } else if outcrop_roll > 0.958 && clear_above(chunk, 2) {
                        chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_FERROCRETE);
                        if outcrop_sub > 0.55 {
                            chunk.set(lx, (surf_y + 2) as usize, lz, BLOCK_FERROCRETE);
                        }
                        continue;
                    }
                } else if bid == "aetherwork:aethereal_surge_glasslands" {
                    if outcrop_roll > 0.982 {
                        let h = 1 + (outcrop_sub * 2.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                let id = if dy == h {
                                    if outcrop_sub > 0.62 {
                                        BLOCK_VOID_AETHER_CRYSTAL
                                    } else {
                                        BLOCK_AETHER_CRYSTAL_SPIRE
                                    }
                                } else {
                                    BLOCK_FERROCRETE
                                };
                                chunk.set(lx, (surf_y + dy) as usize, lz, id);
                            }
                            continue;
                        }
                    } else if outcrop_roll > 0.964 && clear_above(chunk, 1) {
                        chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_SURGE_CONDUIT);
                        continue;
                    }
                } else if bid == "aetherwork:rimebound_relay_wastes" {
                    if outcrop_roll > 0.980 {
                        let h = 2 + (outcrop_sub * 2.99) as i32;
                        if clear_above(chunk, h) {
                            for dy in 1..=h {
                                let id = if dy == h && outcrop_sub > 0.65 {
                                    BLOCK_SURGE_CONDUIT
                                } else if dy == 1 && outcrop_sub < 0.45 {
                                    BLOCK_FERROCRETE
                                } else {
                                    BLOCK_PRECURSOR_ALLOY
                                };
                                chunk.set(lx, (surf_y + dy) as usize, lz, id);
                            }
                            continue;
                        }
                    } else if outcrop_roll > 0.960 && clear_above(chunk, 1) {
                        chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_FERROCRETE);
                        continue;
                    } else if outcrop_roll > 0.954 && clear_above(chunk, 1) {
                        chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_ICE);
                        continue;
                    }
                }
            }

            let near_bank = if world_ceiling == 0 {
                false
            } else {
                surf_y <= sea_level + 6
                    || col_rivers[lz * CHUNK_SIZE_X + lx]
                        .is_some_and(|r| !r.in_channel && r.bank_blend > 0.06)
            };

            // 1. Riparian Storm Reeds along rivers, coasts, and bayous
            let reed_patch = hash_2d(world_seed ^ 0x1122_3344, wx.div_euclid(4), wz.div_euclid(4));
            let reed_roll = hash_2d(world_seed ^ 0x5245_4544, wx, wz);
            let reed_surface = matches!(
                surf_b,
                BLOCK_MUD_PEAT
                    | BLOCK_TROPICAL_TURF
                    | BLOCK_MEADOW_TURF
                    | BLOCK_RICH_LOAM
                    | BLOCK_RIVER_GRAVEL
            );
            if reed_surface
                && (near_bank || surf_b == BLOCK_MUD_PEAT)
                && reed_patch > 0.56
                && reed_roll > 0.68
            {
                chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_STORM_REED);
                continue;
            }

            // 2. Desert & Mesa flora (Arid Sagebrush & Flowering Prickly Pear)
            if matches!(surf_b, BLOCK_DESERT_SAND | BLOCK_RED_SAND) {
                let scrub_patch =
                    hash_2d(world_seed ^ 0x5341_4745, wx.div_euclid(6), wz.div_euclid(6));
                let scrub_roll = hash_2d(world_seed ^ 0x4453_5254, wx, wz);
                if scrub_patch > 0.55 && scrub_roll > 0.87 {
                    let desert_plant = if scrub_roll > 0.945 {
                        BLOCK_PRICKLY_PEAR
                    } else {
                        BLOCK_DESERT_SAGE
                    };
                    chunk.set(lx, (surf_y + 1) as usize, lz, desert_plant);
                }
                continue;
            }

            // 3. Frost Berry Bushes across meadows, tundra, lavender & tropical fringes
            let berry_patch = hash_2d(world_seed ^ 0x5566_7788, wx.div_euclid(5), wz.div_euclid(5));
            let berry_roll = hash_2d(world_seed ^ 0x4245_5259, wx, wz);
            if matches!(
                surf_b,
                BLOCK_MEADOW_TURF
                    | BLOCK_LAVENDER_TURF
                    | BLOCK_PERMAFROST_TURF
                    | BLOCK_TROPICAL_TURF
            ) && berry_patch > 0.68
                && berry_roll > 0.85
            {
                chunk.set(lx, (surf_y + 1) as usize, lz, BLOCK_FROST_BERRY_BUSH);
                continue;
            }

            // 4. Biome-tailored small plants: flowers, shrubs, ferns, mushrooms & grass tufts
            let patch = hash_2d(world_seed ^ 0x464C_4F57, wx.div_euclid(5), wz.div_euclid(5));
            let roll = hash_2d(world_seed ^ 0x5045_5441, wx, wz);
            let sub = hash_2d(world_seed ^ 0x7711_8822, wx, wz);
            let planted: Option<u16> = match surf_b {
                BLOCK_TROPICAL_TURF => {
                    if biome.id.contains("bamboo") {
                        if roll > 0.88 {
                            Some(BLOCK_GLOW_MUSHROOM)
                        } else if roll > 0.62 {
                            Some(BLOCK_FOREST_FERN)
                        } else if roll > 0.44 && patch > 0.40 {
                            Some(BLOCK_TALL_GRASS)
                        } else {
                            None
                        }
                    } else if roll > 0.86 {
                        Some(if sub > 0.45 {
                            BLOCK_TROPICAL_HIBISCUS
                        } else {
                            BLOCK_WILDFLOWER_AETHER
                        })
                    } else if roll > 0.64 {
                        Some(BLOCK_FOREST_FERN)
                    } else if roll > 0.48 && patch > 0.45 {
                        Some(BLOCK_TALL_GRASS)
                    } else if roll > 0.42 && patch > 0.65 {
                        Some(BLOCK_WILD_SHRUB)
                    } else {
                        None
                    }
                }
                BLOCK_LAVENDER_TURF => {
                    let is_aether_sky = matches!(
                        bid,
                        "aetherwork:aether_blossom_meadow"
                            | "aetherwork:sky_drift_highlands"
                            | "aetherwork:aether_mist_archipelago"
                    );
                    if is_aether_sky {
                        if roll > 0.88 {
                            Some(BLOCK_GLOW_LICHEN)
                        } else if roll > 0.60 {
                            Some(if sub > 0.42 {
                                BLOCK_WILDFLOWER_AETHER
                            } else {
                                BLOCK_WILDFLOWER_LAVENDER
                            })
                        } else if roll > 0.46 {
                            Some(BLOCK_TALL_GRASS)
                        } else {
                            None
                        }
                    } else if roll > 0.68 {
                        Some(if sub > 0.25 {
                            BLOCK_WILDFLOWER_LAVENDER
                        } else {
                            BLOCK_WILDFLOWER_AETHER
                        })
                    } else if roll > 0.50 {
                        Some(BLOCK_TALL_GRASS)
                    } else {
                        None
                    }
                }
                BLOCK_MYCELIUM_TURF => {
                    if roll > 0.88 {
                        Some(if sub > 0.55 {
                            BLOCK_GLOW_MUSHROOM
                        } else {
                            BLOCK_RED_TOADSTOOL
                        })
                    } else if roll > 0.78 {
                        Some(BLOCK_GLOW_LICHEN)
                    } else if roll > 0.68 {
                        Some(BLOCK_WILDFLOWER_AETHER)
                    } else if roll > 0.54 {
                        Some(BLOCK_FOREST_FERN)
                    } else {
                        None
                    }
                }
                BLOCK_MUD_PEAT => {
                    if roll > 0.84 {
                        Some(if biome.id.contains("bayou") || sub > 0.50 {
                            BLOCK_GLOW_MUSHROOM
                        } else {
                            BLOCK_RED_TOADSTOOL
                        })
                    } else if roll > 0.66 {
                        Some(BLOCK_FOREST_FERN)
                    } else if roll > 0.56 && patch > 0.50 {
                        Some(BLOCK_WILDFLOWER_LAVENDER)
                    } else {
                        None
                    }
                }
                BLOCK_PERMAFROST_TURF => {
                    if roll > 0.88 {
                        Some(if sub > 0.55 {
                            BLOCK_FOREST_FERN
                        } else {
                            BLOCK_RED_TOADSTOOL
                        })
                    } else if roll > 0.82 && patch > 0.58 {
                        Some(BLOCK_DESERT_SAGE)
                    } else {
                        None
                    }
                }
                BLOCK_MEADOW_TURF | BLOCK_RICH_LOAM => {
                    let is_deep_wood = biome.id.contains("redwood")
                        || biome.id.contains("maple")
                        || biome.id.contains("taiga");
                    let is_mystic = biome.id.contains("mystic")
                        || matches!(
                            bid,
                            "aetherwork:aether_blossom_meadow"
                                | "aetherwork:sky_drift_highlands"
                                | "aetherwork:aether_mist_archipelago"
                        );
                    let is_cherry_or_orchard =
                        biome.id.contains("cherry") || biome.id.contains("orchard");
                    let is_savanna = biome.id.contains("savanna");

                    if is_deep_wood {
                        if roll > 0.89 {
                            Some(BLOCK_RED_TOADSTOOL)
                        } else if roll > 0.72 {
                            Some(BLOCK_FOREST_FERN)
                        } else if roll > 0.64 && patch > 0.52 {
                            Some(BLOCK_WILD_SHRUB)
                        } else if roll > 0.54 {
                            Some(BLOCK_TALL_GRASS)
                        } else {
                            None
                        }
                    } else if is_mystic {
                        if roll > 0.90 {
                            Some(BLOCK_GLOW_LICHEN)
                        } else if roll > 0.82 {
                            Some(if sub > 0.45 {
                                BLOCK_WILDFLOWER_AETHER
                            } else {
                                BLOCK_GLOW_MUSHROOM
                            })
                        } else if roll > 0.70 {
                            Some(BLOCK_WILDFLOWER_LAVENDER)
                        } else if roll > 0.56 {
                            Some(BLOCK_FOREST_FERN)
                        } else {
                            None
                        }
                    } else if is_savanna {
                        if roll > 0.88 {
                            Some(BLOCK_DESERT_SAGE)
                        } else if roll > 0.80 && patch > 0.55 {
                            Some(BLOCK_WILD_SHRUB)
                        } else if roll > 0.58 {
                            Some(BLOCK_TALL_GRASS)
                        } else {
                            None
                        }
                    } else if roll > 0.84 && patch > 0.45 {
                        Some(if is_cherry_or_orchard && sub > 0.35 {
                            BLOCK_WILDFLOWER_ROSE
                        } else if sub < 0.34 {
                            BLOCK_WILDFLOWER_SUN
                        } else if sub < 0.68 {
                            BLOCK_WILDFLOWER_ROSE
                        } else {
                            BLOCK_WILDFLOWER_AETHER
                        })
                    } else if roll > 0.78 && patch > 0.62 {
                        Some(BLOCK_WILD_SHRUB)
                    } else if roll > 0.56 {
                        Some(BLOCK_TALL_GRASS)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(flora_id) = planted {
                chunk.set(lx, (surf_y + 1) as usize, lz, flora_id);
            }
        }
    }
}

/// Growth form used to stamp a [`TreeDescriptor`] into voxel chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeArchetype {
    /// Standard rounded-canopy deciduous tree (`Timber`, `Cherry`, `Maple`).
    Broadleaf,
    /// Tapered pyramidal evergreen (`Pine`).
    Conifer,
    /// Tall redwood with tiered canopy and optional 2×2 buttressed trunk.
    Redwood { wide: bool },
    /// Desert saguaro cactus with optional lateral arm.
    Cactus { arm_dx: i32, arm_dz: i32 },
    /// Multi-stalk bamboo cluster with sparse top foliage.
    Bamboo,
    /// Giant bioluminescent spore mushroom with umbrella cap and hanging tendrils.
    GiantSpore,
}

/// Deterministic specification of a single tree/cactus/bamboo cluster anchored on an 8×8m grid cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeDescriptor {
    /// Tree grid X index (`wx.div_euclid(8)`).
    pub gx: i32,
    /// Tree grid Z index (`wz.div_euclid(8)`).
    pub gz: i32,
    /// World X coordinate of the primary trunk base.
    pub tx: i32,
    /// World Z coordinate of the primary trunk base.
    pub tz: i32,
    /// Ground surface Y coordinate beneath the trunk.
    pub surface_y: i32,
    /// Trunk/stalk height in blocks.
    pub trunk_h: i32,
    /// World Y coordinate of the top trunk block (`surface_y + trunk_h`).
    pub top_y: i32,
    /// Block ID used for the trunk/stem.
    pub trunk_block: u16,
    /// Block ID used for the canopy leaves (or `BLOCK_CACTUS` for cacti).
    pub canopy_block: u16,
    /// Horizontal canopy radius in blocks (`0` for cacti).
    pub canopy_radius: i32,
    /// Growth archetype determining stamping geometry.
    pub archetype: TreeArchetype,
    /// Deterministic `[0, 100]` variant roll used for procedural styling.
    pub variant_roll_pct: u8,
}

fn sample_lattice_land_height_with_ceiling(
    world_seed: u64,
    ceiling: u32,
    wx: i32,
    wz: i32,
    sea_level: i32,
    biomes: &[BiomeDefPack],
) -> i32 {
    if ceiling == 0 {
        return FLAT_WORLD_SURFACE_Y;
    }
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let sea_f = sea_level as f64;
    let headroom_above = (max_y as f64 - sea_f).max(4.0);
    let biome_elev_scale = (headroom_above / 320.0).clamp(0.10, 3.0);
    let biome_rough_scale = (headroom_above / 640.0).clamp(0.10, 2.2);

    let lx0 = wx.div_euclid(4) * 4;
    let lz0 = wz.div_euclid(4) * 4;
    let tx = (wx - lx0) as f64 * 0.25;
    let tz = (wz - lz0) as f64 * 0.25;

    let mut blend_2x2 = [[(0.0_f64, 1.0_f64); 2]; 2];
    let mut base_2x2 = [[0.0_f64; 2]; 2];
    for gz in 0..2 {
        let nz = lz0 + (gz as i32) * 4;
        for gx in 0..2 {
            let nx = lx0 + (gx as i32) * 4;
            base_2x2[gz][gx] =
                sample_raw_continental_height_with_ceiling(world_seed, ceiling, nx, nz) as f64;
            let nb = sample_biome_at(world_seed, nx, nz, biomes);
            blend_2x2[gz][gx] = crate::sample_blended_biome_terrain(world_seed, nx, nz, nb, biomes);
        }
    }
    let b0 = blend_2x2[0][0].0 + (blend_2x2[0][1].0 - blend_2x2[0][0].0) * tx;
    let b1 = blend_2x2[1][0].0 + (blend_2x2[1][1].0 - blend_2x2[1][0].0) * tx;
    let blended_elev = b0 + (b1 - b0) * tz;

    let r0 = blend_2x2[0][0].1 + (blend_2x2[0][1].1 - blend_2x2[0][0].1) * tx;
    let r1 = blend_2x2[1][0].1 + (blend_2x2[1][1].1 - blend_2x2[1][0].1) * tx;
    let blended_rough = r0 + (r1 - r0) * tz;

    let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
    let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
    let base_h = if cx.abs() <= 2 && cz.abs() <= 2 {
        sample_raw_continental_height_with_ceiling(world_seed, ceiling, wx, wz) as f64
    } else {
        let h0 = base_2x2[0][0] + (base_2x2[0][1] - base_2x2[0][0]) * tx;
        let h1 = base_2x2[1][0] + (base_2x2[1][1] - base_2x2[1][0]) * tx;
        h0 + (h1 - h0) * tz
    };

    let dist_sq = (wx as f64) * (wx as f64) + (wz as f64) * (wz as f64);
    let biome_blend = ((dist_sq.sqrt() - 64.0) / 56.0).clamp(0.0, 1.0);
    let micro = value_noise_2d(world_seed ^ 0x8888, (wx as f64) * 0.09, (wz as f64) * 0.09) - 0.5;
    let biome_offset = (blended_elev * 2.2 * biome_elev_scale
        + micro * ((blended_rough - 1.0) * 14.0 * biome_rough_scale))
        * biome_blend;
    let mut h_val = soft_clamp_ceiling(base_h + biome_offset, sea_level, max_y).round() as i32;
    if let Some(vc) = crate::volcano::sample_volcano_column(world_seed, ceiling, wx, wz, h_val) {
        h_val = soft_clamp_ceiling((h_val + vc.delta_y) as f64, sea_level, max_y).round() as i32;
    }
    if dist_sq < 112.0 * 112.0 {
        h_val = h_val.max(sea_level + 2);
    }
    h_val
}

#[inline]
fn lookup_river_cached(
    wx: i32,
    wz: i32,
    rivers: &[RiverSegment],
    chunk_rivers: Option<(i32, i32, &[Option<RiverSample>])>,
) -> Option<RiverSample> {
    if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < 112 * 112 {
        return None;
    }
    if let Some((base_wx, base_wz, col_rivers)) = chunk_rivers {
        let lx = wx - base_wx;
        let lz = wz - base_wz;
        if (0..(CHUNK_SIZE_X as i32)).contains(&lx) && (0..(CHUNK_SIZE_Z as i32)).contains(&lz) {
            return col_rivers[(lz as usize) * CHUNK_SIZE_X + (lx as usize)];
        }
    }
    sample_river_from_segments(rivers, wx, wz)
}

fn sample_land_surface_y_for_plant(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    sea_level: i32,
    biomes: &[BiomeDefPack],
    river: Option<RiverSample>,
) -> Option<i32> {
    if let Some(r) = river {
        if r.in_channel {
            return None;
        }
    }
    let ceiling = clamp_world_ceiling(world_ceiling);
    let mut surface_y = if ceiling == 0 {
        FLAT_WORLD_SURFACE_Y
    } else {
        sample_lattice_land_height_with_ceiling(world_seed, ceiling, wx, wz, sea_level, biomes)
    };
    if let Some(r) = river {
        surface_y = apply_river_bank_to_land_height(surface_y, r, sea_level);
    }
    if world_ceiling > 0
        && (is_cave_air_with_ceiling(world_seed, world_ceiling, wx, surface_y, wz, surface_y)
            || is_cave_air_with_ceiling(
                world_seed,
                world_ceiling,
                wx,
                (surface_y - 1).max(1),
                wz,
                surface_y,
            )
            || is_cave_air_with_ceiling(
                world_seed,
                world_ceiling,
                wx,
                (surface_y - 2).max(1),
                wz,
                surface_y,
            ))
    {
        return None;
    }
    Some(surface_y)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_tree_grid_cell_with_ceiling<'a>(
    world_seed: u64,
    world_ceiling: u32,
    gx: i32,
    gz: i32,
    sea_level: i32,
    treeline_alt: i32,
    biomes: &'a [BiomeDefPack],
    rivers: &[RiverSegment],
    chunk_rivers: Option<(i32, i32, &[Option<RiverSample>])>,
) -> Option<(TreeDescriptor, &'a BiomeDefPack)> {
    let density = hash_2d(world_seed.wrapping_add(0x7433), gx, gz);
    let ox = 1 + (hash_2d(world_seed.wrapping_add(11), gx, gz) * 5.99) as i32;
    let oz = 1 + (hash_2d(world_seed.wrapping_add(29), gx, gz) * 5.99) as i32;
    let tx = gx * 8 + ox;
    let tz = gz * 8 + oz;

    // Keep starter outpost, farm, and spawn courtyard free of overhanging trees
    if ((tx as i64) * (tx as i64) + (tz as i64) * (tz as i64)) < 22 * 22
        || ((-6..=14).contains(&tx) && (-16..=8).contains(&tz))
    {
        return None;
    }
    let river = lookup_river_cached(tx, tz, rivers, chunk_rivers);
    if river.is_some_and(|r| r.in_channel) {
        return None;
    }

    let biome = sample_biome_at(world_seed, tx, tz, biomes);
    let is_cactus_biome = biome.climate == BiomeClimate::Desert
        && matches!(biome.surface_block_id, BLOCK_DESERT_SAND | BLOCK_RED_SAND)
        && !matches!(
            biome.id.as_str(),
            "aetherwork:amber_glass_desert"
                | "aetherwork:fulgurite_glass_dunes"
                | "aetherwork:petrified_titan_graveyard"
                | "aetherwork:quartz_sand_flats"
        );
    let is_spore_biome = matches!(
        biome.id.as_str(),
        "aetherwork:fungal_mycelium_grove" | "aetherwork:lumina_spore_jungle"
    );
    let is_bamboo_biome = biome.id.contains("bamboo");
    let is_redwood_biome = biome.id.contains("redwood") || biome.id.contains("eldertree");
    let is_cherry_biome = biome.id.contains("cherry");
    let is_maple_biome = biome.id.contains("maple");
    let is_conifer_biome = biome.climate == BiomeClimate::Snowy
        || biome.id.contains("taiga")
        || biome.id.contains("boreal");

    let effective_density = if is_cactus_biome {
        (biome.tree_density as f64).max(0.20)
    } else {
        biome.tree_density as f64
    };
    let threshold = (1.0 - effective_density).clamp(0.04, 0.99);
    if density < threshold {
        return None;
    }

    let surface_y = sample_land_surface_y_for_plant(
        world_seed,
        world_ceiling,
        tx,
        tz,
        sea_level,
        biomes,
        river,
    )?;
    // Alpine treeline cutoff so high mountain rock & snow peaks stay clean
    if world_ceiling > 0 {
        if surface_y < sea_level + 2
            || surface_y > sea_level + treeline_alt
            || surface_y >= (CHUNK_SIZE_Y as i32) - 22
        {
            return None;
        }
    } else if surface_y >= (CHUNK_SIZE_Y as i32) - 22 {
        return None;
    }

    if world_ceiling > 0 {
        // Avoid placing trees/plants on steep rocky cliff faces
        let h_l = sample_surface_height_with_biome_and_rivers_and_ceiling(
            world_seed,
            world_ceiling,
            tx - 2,
            tz,
            biome,
            rivers,
        );
        let h_r = sample_surface_height_with_biome_and_rivers_and_ceiling(
            world_seed,
            world_ceiling,
            tx + 2,
            tz,
            biome,
            rivers,
        );
        let h_d = sample_surface_height_with_biome_and_rivers_and_ceiling(
            world_seed,
            world_ceiling,
            tx,
            tz - 2,
            biome,
            rivers,
        );
        let h_u = sample_surface_height_with_biome_and_rivers_and_ceiling(
            world_seed,
            world_ceiling,
            tx,
            tz + 2,
            biome,
            rivers,
        );
        let tree_slope = (surface_y - h_l)
            .abs()
            .max((surface_y - h_r).abs())
            .max((surface_y - h_d).abs())
            .max((surface_y - h_u).abs());
        if tree_slope >= 4 {
            return None;
        }
    }

    let variant_roll = hash_2d(world_seed.wrapping_add(53), gx, gz);
    let variant_roll_pct = (variant_roll * 100.0).clamp(0.0, 100.0) as u8;

    let desc = if is_cactus_biome {
        let cactus_h = 3 + (variant_roll * 2.99) as i32;
        let (arm_dx, arm_dz) = if cactus_h >= 4 && variant_roll > 0.38 {
            if (gx + gz).rem_euclid(2) == 0 {
                (1, 0)
            } else {
                (0, 1)
            }
        } else {
            (0, 0)
        };
        TreeDescriptor {
            gx,
            gz,
            tx,
            tz,
            surface_y,
            trunk_h: cactus_h,
            top_y: surface_y + cactus_h,
            trunk_block: BLOCK_CACTUS,
            canopy_block: BLOCK_CACTUS,
            canopy_radius: 0,
            archetype: TreeArchetype::Cactus { arm_dx, arm_dz },
            variant_roll_pct,
        }
    } else if is_spore_biome && variant_roll < 0.72 {
        let stalk_h = 5 + (variant_roll * 4.99) as i32;
        TreeDescriptor {
            gx,
            gz,
            tx,
            tz,
            surface_y,
            trunk_h: stalk_h,
            top_y: surface_y + stalk_h,
            trunk_block: BLOCK_SANDSTONE_CARVED,
            canopy_block: if variant_roll < 0.42 {
                BLOCK_MYCELIUM_TURF
            } else {
                BLOCK_AMBER_RESIN
            },
            canopy_radius: 2,
            archetype: TreeArchetype::GiantSpore,
            variant_roll_pct,
        }
    } else if is_bamboo_biome && variant_roll < 0.88 {
        let stalk_h = if world_ceiling <= 600 {
            14 + (hash_2d(world_seed.wrapping_add(97), tx, tz) * 10.99) as i32
        } else {
            18 + (hash_2d(world_seed.wrapping_add(97), tx, tz) * 20.99) as i32
        };
        TreeDescriptor {
            gx,
            gz,
            tx,
            tz,
            surface_y,
            trunk_h: stalk_h,
            top_y: surface_y + stalk_h,
            trunk_block: BLOCK_BAMBOO,
            canopy_block: BLOCK_LEAF_FOLIAGE,
            canopy_radius: 2,
            archetype: TreeArchetype::Bamboo,
            variant_roll_pct,
        }
    } else if is_redwood_biome && (!biome.id.contains("eldertree") || variant_roll < 0.55) {
        let trunk_h = 10 + (variant_roll * 7.99) as i32;
        TreeDescriptor {
            gx,
            gz,
            tx,
            tz,
            surface_y,
            trunk_h,
            top_y: surface_y + trunk_h,
            trunk_block: BLOCK_REDWOOD_LOG,
            canopy_block: BLOCK_PINE_LEAVES,
            canopy_radius: 3,
            archetype: TreeArchetype::Redwood {
                wide: trunk_h >= 13,
            },
            variant_roll_pct,
        }
    } else if is_conifer_biome {
        let trunk_h = 6 + (variant_roll * 3.99) as i32;
        TreeDescriptor {
            gx,
            gz,
            tx,
            tz,
            surface_y,
            trunk_h,
            top_y: surface_y + trunk_h,
            trunk_block: BLOCK_TIMBER_LOG,
            canopy_block: BLOCK_PINE_LEAVES,
            canopy_radius: 2,
            archetype: TreeArchetype::Conifer,
            variant_roll_pct,
        }
    } else {
        let bid = biome.id.as_str();
        let leaf_block = if is_cherry_biome
            || (matches!(
                bid,
                "aetherwork:aether_blossom_meadow" | "aetherwork:sky_drift_highlands"
            ) && variant_roll < 0.65)
        {
            BLOCK_CHERRY_LEAVES
        } else if is_maple_biome
            || matches!(
                bid,
                "aetherwork:amber_resin_rainforest"
                    | "aetherwork:crimson_canopy_tropics"
                    | "aetherwork:copper_beech_woods"
            )
        {
            BLOCK_MAPLE_LEAVES
        } else {
            BLOCK_LEAF_FOLIAGE
        };
        let trunk_h = if matches!(
            bid,
            "aetherwork:banyan_tangle"
                | "aetherwork:liana_ravines"
                | "aetherwork:eldertree_canopy"
                | "aetherwork:jade_waterfall_terraces"
                | "aetherwork:lumina_spore_jungle"
        ) {
            6 + (variant_roll * 4.99) as i32
        } else {
            4 + (variant_roll * 2.99) as i32
        };
        TreeDescriptor {
            gx,
            gz,
            tx,
            tz,
            surface_y,
            trunk_h,
            top_y: surface_y + trunk_h,
            trunk_block: BLOCK_TIMBER_LOG,
            canopy_block: leaf_block,
            canopy_radius: 2,
            archetype: TreeArchetype::Broadleaf,
            variant_roll_pct,
        }
    };

    Some((desc, biome))
}

/// Collects all [`TreeDescriptor`]s within `[min_wx, max_wx] x [min_wz, max_wz]` (padded by 4m for canopies).
pub fn collect_trees_for_bounds_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
    biomes: &[BiomeDefPack],
    rivers: &[RiverSegment],
) -> Vec<TreeDescriptor> {
    let ceiling = clamp_world_ceiling(world_ceiling);
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = max_terrain_y_for_ceiling(ceiling);
    let treeline_alt = ((max_y - sea_level).max(1) as f32 * 0.32).clamp(100.0, 750.0) as i32;
    let biome_list = if biomes.is_empty() {
        builtin_biomes()
    } else {
        biomes
    };
    let min_gx = (min_wx - 4).div_euclid(8);
    let max_gx = (max_wx + 4).div_euclid(8);
    let min_gz = (min_wz - 4).div_euclid(8);
    let max_gz = (max_wz + 4).div_euclid(8);

    let mut out = Vec::new();
    for gz in min_gz..=max_gz {
        for gx in min_gx..=max_gx {
            if let Some((desc, _)) = eval_tree_grid_cell_with_ceiling(
                world_seed,
                ceiling,
                gx,
                gz,
                sea_level,
                treeline_alt,
                biome_list,
                rivers,
                None,
            ) {
                out.push(desc);
            }
        }
    }
    out
}

/// Stamps all trees whose 8×8m grid cells overlap `chunk` (including canopies extending from neighbors).
fn stamp_chunk_trees(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    biomes: &[BiomeDefPack],
    rivers: &[RiverSegment],
    col_rivers: Option<&[Option<RiverSample>]>,
) {
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let max_y = max_terrain_y_for_ceiling(world_ceiling);
    let treeline_alt = ((max_y - sea_level).max(1) as f32 * 0.32).clamp(100.0, 750.0) as i32;
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let chunk_rivers = col_rivers.map(|r| (base_wx, base_wz, r));
    let min_gx = (base_wx - 4).div_euclid(8);
    let max_gx = (base_wx + (CHUNK_SIZE_X as i32) + 4).div_euclid(8);
    let min_gz = (base_wz - 4).div_euclid(8);
    let max_gz = (base_wz + (CHUNK_SIZE_Z as i32) + 4).div_euclid(8);

    let set_world_if_in_chunk =
        |ch: &mut VoxelChunk, wx: i32, wy: i32, wz: i32, id: u16, only_air: bool| {
            if wy < 0 || wy >= (CHUNK_SIZE_Y as i32) {
                return;
            }
            let lx = wx - base_wx;
            let lz = wz - base_wz;
            if lx >= 0
                && lx < (CHUNK_SIZE_X as i32)
                && lz >= 0
                && lz < (CHUNK_SIZE_Z as i32)
                && (!only_air || ch.get(lx as usize, wy as usize, lz as usize) == BLOCK_AIR)
            {
                ch.set(lx as usize, wy as usize, lz as usize, id);
            }
        };

    let has_solid_ground_at = |ch: &VoxelChunk, wx: i32, wy: i32, wz: i32| -> bool {
        if wy < 0 || wy + 1 >= (CHUNK_SIZE_Y as i32) {
            return false;
        }
        let lx = wx - base_wx;
        let lz = wz - base_wz;
        if lx >= 0 && lx < (CHUNK_SIZE_X as i32) && lz >= 0 && lz < (CHUNK_SIZE_Z as i32) {
            let ground = ch.get(lx as usize, wy as usize, lz as usize);
            let above = ch.get(lx as usize, (wy + 1) as usize, lz as usize);
            is_block_collidable(ground) && above == BLOCK_AIR
        } else {
            true
        }
    };

    for gz in min_gz..=max_gz {
        for gx in min_gx..=max_gx {
            let Some((desc, biome)) = eval_tree_grid_cell_with_ceiling(
                world_seed,
                world_ceiling,
                gx,
                gz,
                sea_level,
                treeline_alt,
                biomes,
                rivers,
                chunk_rivers,
            ) else {
                continue;
            };
            let tx = desc.tx;
            let tz = desc.tz;
            let surface_y = desc.surface_y;
            let top_y = desc.top_y;

            if !matches!(desc.archetype, TreeArchetype::Bamboo)
                && !has_solid_ground_at(chunk, tx, surface_y, tz)
            {
                continue;
            }

            match desc.archetype {
                TreeArchetype::Cactus { arm_dx, arm_dz } => {
                    for cy in (surface_y + 1)..=top_y {
                        set_world_if_in_chunk(chunk, tx, cy, tz, BLOCK_CACTUS, false);
                    }
                    if arm_dx != 0 || arm_dz != 0 {
                        let arm_y = surface_y + 2;
                        set_world_if_in_chunk(
                            chunk,
                            tx + arm_dx,
                            arm_y,
                            tz + arm_dz,
                            BLOCK_CACTUS,
                            true,
                        );
                        set_world_if_in_chunk(
                            chunk,
                            tx + arm_dx,
                            arm_y + 1,
                            tz + arm_dz,
                            BLOCK_CACTUS,
                            true,
                        );
                    }
                }
                TreeArchetype::Bamboo => {
                    let small_world = world_ceiling > 0 && world_ceiling <= 600;
                    let is_mega_pillar = desc.variant_roll_pct < 30;
                    let base_offsets: &[(i32, i32)] =
                        &[(0, 0), (2, 1), (-1, 2), (-2, -1), (1, -2), (3, -1), (-2, 1)];
                    let cluster_count = 5 + ((desc.variant_roll_pct as usize) % 3);
                    let stamp_bamboo_foliage =
                        |chunk: &mut VoxelChunk, bx: i32, top_y: i32, bz: i32, stalk_h: i32| {
                            if stalk_h < 14 {
                                return;
                            }
                            let plume_layers: &[(i32, i32)] = &[(-6, 1), (-3, 2), (0, 2), (1, 1)];
                            for &(dy, rad) in plume_layers {
                                let ly = top_y + dy;
                                for dz in -rad..=rad {
                                    for dx in -rad..=rad {
                                        if rad >= 2 && dx.abs() == rad && dz.abs() == rad {
                                            continue;
                                        }
                                        let lx_w = bx + dx;
                                        let lz_w = bz + dz;
                                        set_world_if_in_chunk(
                                            chunk,
                                            lx_w,
                                            ly,
                                            lz_w,
                                            BLOCK_LEAF_FOLIAGE,
                                            true,
                                        );
                                        if dy == -3
                                            && (dx != 0 || dz != 0)
                                            && hash_2d(world_seed ^ 0xBA4B_0077, lx_w, lz_w) > 0.86
                                        {
                                            let v_len = 1
                                                + (hash_2d(world_seed ^ 0xBA4B_0088, lx_w, lz_w)
                                                    * 2.9)
                                                    as i32;
                                            let v_bid =
                                                if hash_2d(world_seed ^ 0xBA4B_0099, lx_w, lz_w)
                                                    > 0.55
                                                {
                                                    BLOCK_SKY_BLOSSOM_VINE
                                                } else {
                                                    BLOCK_GLOW_VINE
                                                };
                                            for step in 1..=v_len {
                                                set_world_if_in_chunk(
                                                    chunk,
                                                    lx_w,
                                                    ly - step,
                                                    lz_w,
                                                    v_bid,
                                                    true,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        };

                    // Optional colossal 2x2 Ancient Mega-Bamboo Pillar (~30% of bamboo cells).
                    if is_mega_pillar {
                        let pillar_h = if small_world {
                            16 + (hash_2d(world_seed.wrapping_add(131), tx, tz) * 10.99) as i32
                        } else {
                            24 + (hash_2d(world_seed.wrapping_add(131), tx, tz) * 18.99) as i32
                        };
                        let pillar_top = surface_y + pillar_h;
                        let mut any_grounded = false;
                        for (ox_b, oz_b) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let bx = tx + ox_b;
                            let bz = tz + oz_b;
                            if (bx as i64) * (bx as i64) + (bz as i64) * (bz as i64) < 22 * 22 {
                                continue;
                            }
                            let b_river = lookup_river_cached(bx, bz, rivers, chunk_rivers);
                            let Some(b_surf) = sample_land_surface_y_for_plant(
                                world_seed,
                                world_ceiling,
                                bx,
                                bz,
                                sea_level,
                                biomes,
                                b_river,
                            ) else {
                                continue;
                            };
                            if (world_ceiling > 0 && b_surf < sea_level + 2)
                                || (b_surf - surface_y).abs() > 3
                                || !has_solid_ground_at(chunk, bx, b_surf, bz)
                            {
                                continue;
                            }
                            any_grounded = true;
                            for by in (b_surf + 1)..=pillar_top {
                                set_world_if_in_chunk(chunk, bx, by, bz, BLOCK_BAMBOO, false);
                            }
                        }
                        if any_grounded {
                            stamp_bamboo_foliage(chunk, tx, pillar_top, tz, pillar_h);
                        }
                    }

                    // Towering dense slender bamboo culm cluster (5..=7 stalks).
                    for (c_idx, &(ox_b, oz_b)) in
                        base_offsets.iter().take(cluster_count).enumerate()
                    {
                        if is_mega_pillar && (0..=1).contains(&ox_b) && (0..=1).contains(&oz_b) {
                            continue;
                        }
                        let bx = tx + ox_b;
                        let bz = tz + oz_b;
                        if (bx as i64) * (bx as i64) + (bz as i64) * (bz as i64) < 22 * 22 {
                            continue;
                        }
                        let b_river = lookup_river_cached(bx, bz, rivers, chunk_rivers);
                        let Some(b_surf) = sample_land_surface_y_for_plant(
                            world_seed,
                            world_ceiling,
                            bx,
                            bz,
                            sea_level,
                            biomes,
                            b_river,
                        ) else {
                            continue;
                        };
                        if (world_ceiling > 0 && b_surf < sea_level + 2)
                            || (b_surf - surface_y).abs() > 3
                            || !has_solid_ground_at(chunk, bx, b_surf, bz)
                        {
                            continue;
                        }
                        let stalk_h = if small_world {
                            14 + (hash_2d(world_seed.wrapping_add(97 + c_idx as u64), bx, bz)
                                * 10.99) as i32
                        } else {
                            18 + (hash_2d(world_seed.wrapping_add(97 + c_idx as u64), bx, bz)
                                * 20.99) as i32
                        };
                        for by in (b_surf + 1)..=(b_surf + stalk_h) {
                            set_world_if_in_chunk(chunk, bx, by, bz, BLOCK_BAMBOO, false);
                        }
                        stamp_bamboo_foliage(chunk, bx, b_surf + stalk_h, bz, stalk_h);
                    }
                }
                TreeArchetype::Redwood { wide } => {
                    for ty in (surface_y + 1)..=top_y {
                        set_world_if_in_chunk(chunk, tx, ty, tz, BLOCK_REDWOOD_LOG, false);
                    }
                    if wide {
                        let half_top = surface_y + desc.trunk_h / 2;
                        for (ox, oz) in [(1, 0), (0, 1), (1, 1)] {
                            let rx = tx + ox;
                            let rz = tz + oz;
                            let r_river = lookup_river_cached(rx, rz, rivers, chunk_rivers);
                            let Some(col_surf_y) = sample_land_surface_y_for_plant(
                                world_seed,
                                world_ceiling,
                                rx,
                                rz,
                                sea_level,
                                biomes,
                                r_river,
                            ) else {
                                continue;
                            };
                            if (col_surf_y - surface_y).abs() > 2
                                || !has_solid_ground_at(chunk, rx, col_surf_y, rz)
                            {
                                continue;
                            }
                            for ty in (col_surf_y + 1)..=half_top {
                                set_world_if_in_chunk(chunk, rx, ty, rz, BLOCK_REDWOOD_LOG, false);
                            }
                        }
                    }
                    for tier in 0..4 {
                        let ly = top_y - 4 + tier * 2;
                        let rad = (3 - (tier / 2)).max(1);
                        let drape_canopy = tier == 0
                            && matches!(
                                biome.id.as_str(),
                                "aetherwork:banyan_tangle"
                                    | "aetherwork:liana_ravines"
                                    | "aetherwork:lumina_spore_jungle"
                                    | "aetherwork:eldertree_canopy"
                                    | "aetherwork:mystic_grove"
                                    | "aetherwork:jade_waterfall_terraces"
                                    | "aetherwork:aether_blossom_meadow"
                                    | "aetherwork:sky_drift_highlands"
                            );
                        for dz in -rad..=rad {
                            for dx in -rad..=rad {
                                if dx.abs() == rad && dz.abs() == rad {
                                    continue;
                                }
                                let lx_w = tx + dx;
                                let lz_w = tz + dz;
                                set_world_if_in_chunk(
                                    chunk,
                                    lx_w,
                                    ly,
                                    lz_w,
                                    BLOCK_PINE_LEAVES,
                                    true,
                                );
                                if drape_canopy
                                    && (dx.abs() == rad || dz.abs() == rad)
                                    && hash_2d(world_seed ^ 0xD2A9_E101, lx_w, lz_w) > 0.72
                                {
                                    let v_len = 1
                                        + (hash_2d(world_seed ^ 0xD2A9_E102, lx_w, lz_w) * 2.99)
                                            as i32;
                                    let v_bid = match (lx_w.wrapping_add(lz_w)).rem_euclid(3) {
                                        0 => BLOCK_SKY_BLOSSOM_VINE,
                                        1 => BLOCK_DRIFT_ROOT,
                                        _ => BLOCK_GLOW_VINE,
                                    };
                                    for step in 1..=v_len {
                                        set_world_if_in_chunk(
                                            chunk,
                                            lx_w,
                                            ly - step,
                                            lz_w,
                                            v_bid,
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    set_world_if_in_chunk(chunk, tx, top_y + 3, tz, BLOCK_PINE_LEAVES, true);
                }
                TreeArchetype::GiantSpore => {
                    let cap_block = desc.canopy_block;
                    for ty in (surface_y + 1)..=top_y {
                        set_world_if_in_chunk(chunk, tx, ty, tz, BLOCK_SANDSTONE_CARVED, false);
                    }
                    for dz in -2..=2_i32 {
                        for dx in -2..=2_i32 {
                            if dx.abs() == 2 && dz.abs() == 2 {
                                continue;
                            }
                            let lx_w = tx + dx;
                            let lz_w = tz + dz;
                            if dx != 0 || dz != 0 {
                                set_world_if_in_chunk(chunk, lx_w, top_y, lz_w, cap_block, true);
                            }
                            if (dx.abs() == 2 || dz.abs() == 2)
                                && hash_2d(world_seed ^ 0x5902_E101, lx_w, lz_w) > 0.62
                            {
                                let v_len = 1
                                    + (hash_2d(world_seed ^ 0x5902_E102, lx_w, lz_w) * 1.99) as i32;
                                let v_bid = if (lx_w.wrapping_add(lz_w)).rem_euclid(2) == 0 {
                                    BLOCK_GLOW_VINE
                                } else {
                                    BLOCK_SKY_BLOSSOM_VINE
                                };
                                for step in 1..=v_len {
                                    set_world_if_in_chunk(
                                        chunk,
                                        lx_w,
                                        top_y - step,
                                        lz_w,
                                        v_bid,
                                        true,
                                    );
                                }
                            }
                        }
                    }
                    for dz in -1..=1_i32 {
                        for dx in -1..=1_i32 {
                            set_world_if_in_chunk(
                                chunk,
                                tx + dx,
                                top_y + 1,
                                tz + dz,
                                cap_block,
                                true,
                            );
                        }
                    }
                }
                TreeArchetype::Conifer => {
                    for ty in (surface_y + 1)..=top_y {
                        set_world_if_in_chunk(chunk, tx, ty, tz, BLOCK_TIMBER_LOG, false);
                    }
                    for (dy, rad) in [(-2i32, 2i32), (-1, 2), (0, 1), (1, 1)] {
                        for dz in -rad..=rad {
                            for dx in -rad..=rad {
                                if rad >= 2 && dx.abs() == rad && dz.abs() == rad {
                                    continue;
                                }
                                set_world_if_in_chunk(
                                    chunk,
                                    tx + dx,
                                    top_y + dy,
                                    tz + dz,
                                    BLOCK_PINE_LEAVES,
                                    true,
                                );
                            }
                        }
                    }
                    set_world_if_in_chunk(chunk, tx, top_y + 2, tz, BLOCK_PINE_LEAVES, true);
                }
                TreeArchetype::Broadleaf => {
                    let leaf_block = desc.canopy_block;
                    for ty in (surface_y + 1)..=top_y {
                        set_world_if_in_chunk(chunk, tx, ty, tz, BLOCK_TIMBER_LOG, false);
                    }
                    let drape_canopy = matches!(
                        biome.id.as_str(),
                        "aetherwork:banyan_tangle"
                            | "aetherwork:liana_ravines"
                            | "aetherwork:lumina_spore_jungle"
                            | "aetherwork:eldertree_canopy"
                            | "aetherwork:mystic_grove"
                            | "aetherwork:jade_waterfall_terraces"
                            | "aetherwork:aether_blossom_meadow"
                            | "aetherwork:sky_drift_highlands"
                    );
                    for dy in -1..=0 {
                        for dz in -2..=2_i32 {
                            for dx in -2..=2_i32 {
                                if dx.abs() == 2 && dz.abs() == 2 {
                                    continue;
                                }
                                let lx_w = tx + dx;
                                let lz_w = tz + dz;
                                set_world_if_in_chunk(
                                    chunk,
                                    lx_w,
                                    top_y + dy,
                                    lz_w,
                                    leaf_block,
                                    true,
                                );
                                if drape_canopy
                                    && dy == -1
                                    && (dx.abs() == 2 || dz.abs() == 2)
                                    && hash_2d(world_seed ^ 0xD2A9_E201, lx_w, lz_w) > 0.72
                                {
                                    let v_len = 1
                                        + (hash_2d(world_seed ^ 0xD2A9_E202, lx_w, lz_w) * 2.99)
                                            as i32;
                                    let v_bid = match (lx_w.wrapping_add(lz_w)).rem_euclid(3) {
                                        0 => BLOCK_SKY_BLOSSOM_VINE,
                                        1 => BLOCK_DRIFT_ROOT,
                                        _ => BLOCK_GLOW_VINE,
                                    };
                                    for step in 1..=v_len {
                                        set_world_if_in_chunk(
                                            chunk,
                                            lx_w,
                                            top_y - 1 - step,
                                            lz_w,
                                            v_bid,
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    for dz in -1..=1_i32 {
                        for dx in -1..=1_i32 {
                            set_world_if_in_chunk(
                                chunk,
                                tx + dx,
                                top_y + 1,
                                tz + dz,
                                leaf_block,
                                true,
                            );
                        }
                    }
                    for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                        set_world_if_in_chunk(chunk, tx + dx, top_y + 2, tz + dz, leaf_block, true);
                    }
                }
            }
        }
    }
}

/// Scans a `±1536m` grid around origin to return `(wx, wy, wz)` of a prominent alpine peak for `world_ceiling`.
pub fn find_tall_peak_coords_with_ceiling(world_seed: u64, world_ceiling: u32) -> (i32, i32, i32) {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return (0, FLAT_WORLD_SURFACE_Y, 0);
    }
    let (_, _, (peak_x, peak_z), _) = seed_macro_landmarks(world_seed);
    let px0 = peak_x.round() as i32;
    let pz0 = peak_z.round() as i32;
    let mut best = (
        px0,
        sample_surface_height_with_ceiling(world_seed, ceiling, px0, pz0),
        pz0,
    );
    for z in (-1536..=1536).step_by(64) {
        for x in (-1536..=1536).step_by(64) {
            let h = sample_surface_height_with_ceiling(world_seed, ceiling, x, z);
            if h > best.1 {
                best = (x, h, z);
            }
        }
    }
    best
}

/// Convenience wrapper around [`find_tall_peak_coords_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn find_tall_peak_coords(world_seed: u64) -> (i32, i32, i32) {
    find_tall_peak_coords_with_ceiling(world_seed, DEFAULT_WORLD_CEILING)
}

/// Scans a `±1536m` grid around origin to return `(wx, wy, wz)` of a deep ocean trench for `world_ceiling`.
pub fn find_deep_ocean_coords_with_ceiling(world_seed: u64, world_ceiling: u32) -> (i32, i32, i32) {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return (0, FLAT_WORLD_SURFACE_Y, 0);
    }
    let (_, (sea_x, sea_z), _, _) = seed_macro_landmarks(world_seed);
    let ox0 = sea_x.round() as i32;
    let oz0 = sea_z.round() as i32;
    let mut best = (
        ox0,
        sample_raw_continental_height_with_ceiling(world_seed, ceiling, ox0, oz0),
        oz0,
    );
    for z in (-1536..=1536).step_by(64) {
        for x in (-1536..=1536).step_by(64) {
            let h = sample_raw_continental_height_with_ceiling(world_seed, ceiling, x, z);
            if h < best.1 {
                best = (x, h, z);
            }
        }
    }
    best
}

/// Convenience wrapper around [`find_deep_ocean_coords_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn find_deep_ocean_coords(world_seed: u64) -> (i32, i32, i32) {
    find_deep_ocean_coords_with_ceiling(world_seed, DEFAULT_WORLD_CEILING)
}

/// Converts world `(wx, wz)` block coordinates into `(cx, cz, lx, lz)` using Euclidean division.
#[inline]
pub fn world_to_chunk_coord(wx: i32, wz: i32) -> (i32, i32, usize, usize) {
    let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
    let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
    let lx = wx.rem_euclid(CHUNK_SIZE_X as i32) as usize;
    let lz = wz.rem_euclid(CHUNK_SIZE_Z as i32) as usize;
    (cx, cz, lx, lz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_sections_support_10k_peaks_deep_oceans_and_fast_rle() {
        assert_eq!(sea_level_for_ceiling(DEFAULT_WORLD_CEILING), 1_000);
        assert_eq!(sea_level_for_ceiling(MAX_WORLD_CEILING), 5_000);
        assert_eq!(sea_level_for_ceiling(1_000), 500);
        assert_eq!(
            sea_level_for_ceiling(MIN_WORLD_CEILING),
            FLAT_WORLD_SURFACE_Y
        );

        let (_px, peak_y_10k, _pz) = find_tall_peak_coords_with_ceiling(42_026, MAX_WORLD_CEILING);
        assert!(
            (7_000..=MAX_WORLD_CEILING as i32).contains(&peak_y_10k),
            "expected colossal 10k mountain peak in 7,000..=10,000, got {peak_y_10k}"
        );

        let (_ox, sea_floor_y, _oz) = find_deep_ocean_coords(42_026);
        assert!(
            sea_floor_y < sea_level_for_ceiling(DEFAULT_WORLD_CEILING) - 200,
            "expected deep 2k ocean trench >200m deep, got seafloor {sea_floor_y} vs sea level {}",
            sea_level_for_ceiling(DEFAULT_WORLD_CEILING)
        );

        let (_ox10, sea_floor_10k, _oz10) =
            find_deep_ocean_coords_with_ceiling(42_026, MAX_WORLD_CEILING);
        assert!(
            sea_floor_10k < sea_level_for_ceiling(MAX_WORLD_CEILING) - 1_000,
            "expected deep 10k ocean trench >1,000m deep, got seafloor {sea_floor_10k} vs sea level {}",
            sea_level_for_ceiling(MAX_WORLD_CEILING)
        );

        let mut chunk = generate_chunk(42_026, 0, 0);
        // Set a block near the 10k sky ceiling to test sparse section storage & RLE roundtrip
        chunk.set(3, 9_500, 7, BLOCK_AETHER_CRYSTAL);
        let rle = chunk.encode_rle();
        let decoded = VoxelChunk::decode_rle(0, 0, &rle);
        assert_eq!(chunk, decoded);
        assert_eq!(decoded.get(3, 9_500, 7), BLOCK_AETHER_CRYSTAL);
    }

    #[test]
    fn world_ceiling_flat_default_and_10k_ranges() {
        // Minimum ceiling = 0 -> strictly flat surface everywhere
        for &(wx, wz) in &[(0, 0), (880, 820), (-440, -360), (2000, -1500)] {
            assert_eq!(
                sample_surface_height_with_ceiling(42_026, MIN_WORLD_CEILING, wx, wz),
                FLAT_WORLD_SURFACE_Y
            );
        }
        let flat_chunk = generate_chunk_with_ceiling(42_026, MIN_WORLD_CEILING, 55, 51);
        for lz in 0..CHUNK_SIZE_Z {
            for lx in 0..CHUNK_SIZE_X {
                assert!(is_block_collidable(flat_chunk.get(
                    lx,
                    FLAT_WORLD_SURFACE_Y as usize,
                    lz
                )));
                assert_eq!(
                    flat_chunk.get(lx, FLAT_WORLD_SURFACE_Y as usize + 12, lz),
                    BLOCK_AIR
                );
            }
        }

        // Default ceiling = 2_000 -> halfway sea level (1_000) & peaks up to 2_000
        let (_dx, peak_2k, _dz) = find_tall_peak_coords(42_026);
        assert!(
            (1_400..=DEFAULT_WORLD_CEILING as i32).contains(&peak_2k),
            "expected default 2k ceiling peak in 1400..=2000, got {peak_2k}"
        );

        // Average terrain height across a wide regional grid sits near halfway (world_ceiling / 2)
        for &(ceiling, lo, hi) in &[
            (DEFAULT_WORLD_CEILING, 800.0_f64, 1_300.0_f64),
            (MAX_WORLD_CEILING, 4_000.0_f64, 6_500.0_f64),
        ] {
            let mut sum = 0_i64;
            let mut count = 0_i64;
            for wz in (-1600..=1600).step_by(320) {
                for wx in (-1600..=1600).step_by(320) {
                    sum +=
                        sample_raw_continental_height_with_ceiling(42_026, ceiling, wx, wz) as i64;
                    count += 1;
                }
            }
            let mean = (sum as f64) / (count as f64);
            assert!(
                (lo..=hi).contains(&mean),
                "ceiling {ceiling}: expected average terrain near halfway ({}), got {mean:.1}",
                sea_level_for_ceiling(ceiling)
            );
        }

        // Ceiling clamps safely to 0..=10_000
        assert_eq!(parse_world_ceiling_str("flat"), Some(0));
        assert_eq!(parse_world_ceiling_str("2k"), Some(2_000));
        assert_eq!(parse_world_ceiling_str("10k"), Some(10_000));
        assert_eq!(parse_world_ceiling_str("99999"), Some(10_000));
        assert_eq!(parse_world_seed_str("42026"), Some(42_026));
        assert!(parse_world_seed_str("aetherwork_test").is_some());
    }

    #[test]
    fn mountains_and_biomes_scale_with_ceiling_without_flat_cutoff() {
        let (px, py_2k, pz) = find_tall_peak_coords_with_ceiling(42_026, DEFAULT_WORLD_CEILING);
        assert!(
            py_2k >= 1_400 && py_2k < DEFAULT_WORLD_CEILING as i32,
            "2k peak should scale tall without hitting a flat ceiling cutoff, got {py_2k}"
        );
        // Neighboring samples around the peak should retain natural slope/ridge variation
        let mut distinct_heights = std::collections::HashSet::new();
        for dz in -3..=3 {
            for dx in -3..=3 {
                distinct_heights.insert(sample_surface_height_with_ceiling(
                    42_026,
                    DEFAULT_WORLD_CEILING,
                    px + dx * 4,
                    pz + dz * 4,
                ));
            }
        }
        assert!(
            distinct_heights.len() >= 4,
            "peak summit should retain ridge relief instead of a flat ceiling plateau: {distinct_heights:?}"
        );

        let (_px10, py_10k, _pz10) = find_tall_peak_coords_with_ceiling(42_026, MAX_WORLD_CEILING);
        assert!(
            py_10k > py_2k * 3 && py_10k < MAX_WORLD_CEILING as i32,
            "10k peak should scale proportionally above 2k peak without flat-topping: 2k={py_2k}, 10k={py_10k}"
        );
    }

    #[test]
    fn starter_valley_is_easy_smooth_and_temperate_across_seeds() {
        let biomes = builtin_biomes();
        for seed in [1_u64, 42_026, 777_777, 0xDEAD_BEEF_CAFE_1234, u64::MAX / 3] {
            for wz in (-72..=72).step_by(4) {
                for wx in (-72..=72).step_by(4) {
                    if wx * wx + wz * wz > 72 * 72 {
                        continue;
                    }
                    let biome = sample_biome_at(seed, wx, wz, biomes);
                    assert_eq!(
                        biome.climate,
                        BiomeClimate::Temperate,
                        "seed {seed}: expected gentle temperate starter climate at ({wx}, {wz})"
                    );
                    let h = sample_raw_continental_height(seed, wx, wz);
                    let min_h = if wx * wx + wz * wz <= 48 * 48 {
                        SEA_LEVEL_Y + 4
                    } else {
                        SEA_LEVEL_Y
                    };
                    assert!(
                        h >= min_h && h <= SEA_LEVEL_Y + 42,
                        "seed {seed}: starter valley height out of easy range at ({wx}, {wz}): {h} (min {min_h})"
                    );
                    let hx = sample_raw_continental_height(seed, wx + 1, wz);
                    let hz = sample_raw_continental_height(seed, wx, wz + 1);
                    assert!(
                        (h - hx).abs() <= 2 && (h - hz).abs() <= 2,
                        "seed {seed}: sheer cliff in starter valley at ({wx}, {wz}): h={h}, hx={hx}, hz={hz}"
                    );
                }
            }

            // Ensure no cave sinkholes punch through the immediate spawn & outpost courtyard (r < 24)
            let c00 = generate_chunk(seed, 0, 0);
            let cn1 = generate_chunk(seed, -1, -1);
            for (chunk, cx, cz) in [(&c00, 0, 0), (&cn1, -1, -1)] {
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = cx * 16 + lx as i32;
                        let wz = cz * 16 + lz as i32;
                        if wx * wx + wz * wz < 24 * 24 {
                            let surf = sample_raw_continental_height(seed, wx, wz);
                            let blk = chunk.get(lx, surf as usize, lz);
                            let is_farm_canal = wx == 8 && (-3..=3).contains(&wz);
                            assert!(
                                if is_farm_canal {
                                    blk == BLOCK_WATER
                                } else {
                                    is_block_collidable(blk)
                                },
                                "seed {seed}: expected solid surface without sinkhole at ({wx}, {surf}, {wz}), got {blk}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn distinct_seeds_generate_distinct_biomes_landmarks_and_terrain() {
        let seed_a = DEFAULT_WORLD_SEED;
        let seed_b = 87_110_679_u64;

        assert_ne!(seed_macro_landmarks(seed_a), seed_macro_landmarks(seed_b));
        assert_ne!(find_tall_peak_coords(seed_a), find_tall_peak_coords(seed_b));
        assert_ne!(
            find_deep_ocean_coords(seed_a),
            find_deep_ocean_coords(seed_b)
        );
        assert_ne!(
            crate::waterways::starter_spring_coords(seed_a),
            crate::waterways::starter_spring_coords(seed_b)
        );
        assert_ne!(
            crate::caves::starter_grotto_coords(seed_a),
            crate::caves::starter_grotto_coords(seed_b)
        );

        let mut height_diffs = 0usize;
        for wz in (-384..=384).step_by(64) {
            for wx in (-384..=384).step_by(64) {
                let ha = sample_surface_height(seed_a, wx, wz);
                let hb = sample_surface_height(seed_b, wx, wz);
                if (ha - hb).abs() >= 10 {
                    height_diffs += 1;
                }
            }
        }
        assert!(
            height_diffs >= 80,
            "expected seed {seed_b} vs {seed_a} to differ across macro terrain, only {height_diffs} sample points differed by >=10m"
        );
    }

    #[test]
    fn ore_veins_and_wild_flora_generate_deterministically() {
        let mut ore_counts = [0usize; 12];
        let mut flora_counts = [0usize; 2];
        for cz in -3..=3 {
            for cx in -3..=3 {
                let chunk = generate_chunk(DEFAULT_WORLD_SEED, cx, cz);
                for (_sy, sec) in chunk.iter_sections() {
                    match sec {
                        ChunkSection::Uniform(b) => {
                            if *b == BLOCK_COPPER_ORE {
                                ore_counts[0] += 1;
                            }
                        }
                        ChunkSection::Dense(vec) => {
                            for &b in vec.iter() {
                                match b {
                                    BLOCK_COPPER_ORE => ore_counts[0] += 1,
                                    BLOCK_ZINC_ORE => ore_counts[1] += 1,
                                    BLOCK_COAL_SEAM => ore_counts[2] += 1,
                                    BLOCK_IRON_ORE => ore_counts[3] += 1,
                                    BLOCK_GOLD_ORE => ore_counts[4] += 1,
                                    BLOCK_AETHERIUM_ORE => ore_counts[5] += 1,
                                    BLOCK_TIN_ORE => ore_counts[6] += 1,
                                    BLOCK_SILVER_ORE => ore_counts[7] += 1,
                                    BLOCK_LEAD_ORE => ore_counts[8] += 1,
                                    BLOCK_ALUMINUM_ORE => ore_counts[9] += 1,
                                    BLOCK_CRUDE_OIL => ore_counts[10] += 1,
                                    BLOCK_TAR_SHALE => ore_counts[11] += 1,
                                    BLOCK_STORM_REED => flora_counts[0] += 1,
                                    BLOCK_FROST_BERRY_BUSH => flora_counts[1] += 1,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            ore_counts[0] > 0,
            "expected Copper Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[1] > 0,
            "expected Zinc Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[2] > 0,
            "expected Aether Coal seams across 7x7 chunks"
        );
        assert!(
            ore_counts[3] > 0,
            "expected Iron Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[4] > 0,
            "expected Gold Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[5] > 0,
            "expected deep Aetherium Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[6] > 0,
            "expected Tin Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[7] > 0,
            "expected Silver Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[8] > 0,
            "expected Lead Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[9] > 0,
            "expected Aluminum Ore veins across 7x7 chunks"
        );
        assert!(
            ore_counts[10] > 0,
            "expected Crude Oil reservoirs across 7x7 chunks"
        );
        assert!(
            ore_counts[11] > 0,
            "expected Tar Shale halos across 7x7 chunks"
        );
        assert!(
            flora_counts[0] > 0 || flora_counts[1] > 0,
            "expected wild Storm Reeds or Frost Berry Bushes across 7x7 chunks, got {flora_counts:?}"
        );
        assert!(is_ore_block(BLOCK_COPPER_ORE));
        assert!(is_harvestable_flora_block(BLOCK_STORM_REED));
        assert!(!is_block_collidable(BLOCK_STORM_REED));
        assert!(!is_block_collidable(BLOCK_FROST_BERRY_BUSH));
        assert!(block_light_emission(BLOCK_AETHERIUM_ORE) > 0);
    }

    #[test]
    fn river_mouths_merge_with_water_without_sand_rings() {
        let ceiling = DEFAULT_WORLD_CEILING;
        let sea_level = sea_level_for_ceiling(ceiling);
        let biomes = builtin_biomes();
        let mut verified_mouths = 0usize;

        for &seed in &[DEFAULT_WORLD_SEED, 1, 1337, 99_999, 20_260_401] {
            for rz in -1..=1 {
                for rx in -1..=1 {
                    let segs =
                        crate::waterways::cached_region_rivers_with_ceiling(seed, ceiling, rx, rz);
                    let Some(mouth) = segs.last() else {
                        continue;
                    };
                    if mouth.y1 != sea_level || mouth.b1 > 0.01 {
                        continue;
                    }
                    let mx = mouth.x1.round() as i32;
                    let mz = mouth.z1.round() as i32;
                    let nearby = collect_rivers_for_bounds_with_ceiling(
                        seed,
                        ceiling,
                        mx - 64,
                        mx + 64,
                        mz - 64,
                        mz + 64,
                    );

                    let raw_h_mouth =
                        sample_raw_continental_height_with_ceiling(seed, ceiling, mx, mz);
                    let mut river_water_cols = 0usize;
                    let mut ocean_water_cols = 0usize;
                    let mut found_direct_water_merge = false;
                    for dz in -56..=56 {
                        for dx in -56..=56 {
                            let wx = mx + dx;
                            let wz = mz + dz;
                            let biome = sample_biome_at(seed, wx, wz, biomes);
                            let base_h = sample_biome_modulated_height_with_ceiling(
                                seed, ceiling, wx, wz, biome,
                            );
                            let (surf_y, surf_b, _, _) =
                                sample_surface_and_bed_with_biomes_and_rivers_and_ceiling(
                                    seed, ceiling, wx, wz, biomes, &nearby,
                                );
                            if surf_b == BLOCK_WATER {
                                ocean_water_cols += 1;
                            } else if surf_b == BLOCK_RIVER_WATER {
                                river_water_cols += 1;
                            }

                            // Underwater ocean/lake columns around the mouth must NEVER be lifted
                            // above sea level into dry sand.
                            if base_h < sea_level {
                                assert!(
                                    is_water_block(surf_b),
                                    "seed {seed} mouth ({mx},{mz}) offset ({dx},{dz}): submerged base_h={base_h} (< sea {sea_level}) became non-water block {surf_b} at y={surf_y}"
                                );
                            }

                            if surf_b == BLOCK_RIVER_WATER {
                                for (nx, nz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                                    let (_, nb, _, _) =
                                        sample_surface_and_bed_with_biomes_and_rivers_and_ceiling(
                                            seed,
                                            ceiling,
                                            wx + nx,
                                            wz + nz,
                                            biomes,
                                            &nearby,
                                        );
                                    if nb == BLOCK_WATER {
                                        found_direct_water_merge = true;
                                    }
                                }
                            }
                        }
                    }

                    // Also spot-check actual VoxelChunk generation at the river mouth endpoint.
                    let (cx, cz, lx, lz) = world_to_chunk_coord(mx, mz);
                    let chunk = generate_chunk_with_ceiling(seed, ceiling, cx, cz);
                    let mouth_block = chunk.get(lx, sea_level as usize, lz);
                    assert!(
                        is_water_block(mouth_block),
                        "seed {seed} mouth ({mx},{mz}): chunk block at sea_level={sea_level} was {mouth_block}, expected water"
                    );
                    assert!(
                        found_direct_water_merge,
                        "seed {seed} region ({rx},{rz}) mouth ({mx},{mz}): raw_h={raw_h_mouth}, sea={sea_level}, river_cols={river_water_cols}, ocean_cols={ocean_water_cols}, w1={}, seg_len={} — expected BLOCK_RIVER_WATER to touch BLOCK_WATER",
                        mouth.w1,
                        segs.len()
                    );
                    verified_mouths += 1;
                }
            }
        }

        assert!(
            verified_mouths >= 10,
            "expected at least 10 sea-level river mouths to verify, got {verified_mouths}"
        );
    }

    #[test]
    fn erosion_tiles_are_bit_identical_across_tile_borders() {
        let ceiling = DEFAULT_WORLD_CEILING;
        for &seed in &[DEFAULT_WORLD_SEED, 1, 1337, 99_999] {
            let t00 = cached_erosion_tile(seed, ceiling, 0, 0);
            let t10 = cached_erosion_tile(seed, ceiling, 1, 0);
            let t01 = cached_erosion_tile(seed, ceiling, 0, 1);
            let tn1 = cached_erosion_tile(seed, ceiling, -1, 0);

            // Shared vertical border x = 256: col EROSION_TILE_CELLS of t00 vs col 0 of t10
            for oz in 0..EROSION_OUT_DIM {
                let left = t00[oz * EROSION_OUT_DIM + (EROSION_TILE_CELLS as usize)];
                let right = t10[oz * EROSION_OUT_DIM];
                assert!(
                    (left - right).abs() < 1e-2,
                    "seed {seed}: vertical erosion border mismatch at oz={oz}: {left} vs {right}"
                );
            }

            // Shared horizontal border z = 256: row EROSION_TILE_CELLS of t00 vs row 0 of t01
            for ox in 0..EROSION_OUT_DIM {
                let top = t00[(EROSION_TILE_CELLS as usize) * EROSION_OUT_DIM + ox];
                let bot = t01[ox];
                assert!(
                    (top - bot).abs() < 1e-2,
                    "seed {seed}: horizontal erosion border mismatch at ox={ox}: {top} vs {bot}"
                );
            }

            // Shared vertical border x = 0 (negative tile to positive tile)
            for oz in 0..EROSION_OUT_DIM {
                let left = tn1[oz * EROSION_OUT_DIM + (EROSION_TILE_CELLS as usize)];
                let right = t00[oz * EROSION_OUT_DIM];
                assert!(
                    (left - right).abs() < 1e-2,
                    "seed {seed}: origin erosion border mismatch at oz={oz}: {left} vs {right}"
                );
            }
        }
    }

    #[test]
    fn hydraulic_and_thermal_erosion_shapes_mountains_and_preserves_starter_valley() {
        let ceiling = DEFAULT_WORLD_CEILING;
        let seeds = [DEFAULT_WORLD_SEED, 1, 1337, 99_999, 20_260_401];
        let mut carved_samples = 0usize;
        let mut deposited_samples = 0usize;

        for &seed in &seeds {
            // Starter valley (r <= 72) must remain completely unaffected by erosion.
            for wz in (-64..=64).step_by(16) {
                for wx in (-64..=64).step_by(16) {
                    if wx * wx + wz * wz <= 72 * 72 {
                        let pre = sample_pre_erosion_continental_height_f64(seed, ceiling, wx, wz)
                            .round() as i32;
                        let post =
                            sample_raw_continental_height_with_ceiling(seed, ceiling, wx, wz);
                        assert_eq!(
                            pre, post,
                            "seed {seed}: starter valley ({wx},{wz}) should not be altered by erosion"
                        );
                    }
                }
            }

            // Sample around the seed's alpine peak landmark to verify both gully carving and
            // alluvial/talus deposition occur.
            let (_, _, (peak_x, peak_z), _) = seed_macro_landmarks(seed);
            let px0 = peak_x.round() as i32;
            let pz0 = peak_z.round() as i32;
            for dz in (-280..=280).step_by(16) {
                for dx in (-280..=280).step_by(16) {
                    let wx = px0 + dx;
                    let wz = pz0 + dz;
                    let delta = sample_erosion_delta_at(seed, ceiling, wx, wz);
                    if delta < -0.5 {
                        carved_samples += 1;
                    } else if delta > 0.25 {
                        deposited_samples += 1;
                    }
                }
            }
        }

        assert!(
            carved_samples >= 40,
            "expected hydraulic/thermal erosion to carve mountain gullies/ridges (>=40 samples), got {carved_samples}"
        );
        assert!(
            deposited_samples >= 20,
            "expected hydraulic/thermal erosion to deposit alluvial/talus aprons (>=20 samples), got {deposited_samples}"
        );
    }

    #[test]
    fn trees_cacti_and_bamboo_never_spawn_floating() {
        for seed in [42_u64, 1337] {
            for cz in -4..=4 {
                for cx in -4..=4 {
                    let chunk = generate_chunk_with_ceiling(seed, DEFAULT_WORLD_CEILING, cx, cz);
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            let wx = cx * (CHUNK_SIZE_X as i32) + (lx as i32);
                            let wz = cz * (CHUNK_SIZE_Z as i32) + (lz as i32);
                            let approx_surf = sample_surface_height_with_ceiling(
                                seed,
                                DEFAULT_WORLD_CEILING,
                                wx,
                                wz,
                            );
                            let min_y = (approx_surf - 8).max(2) as usize;
                            for y in min_y..CHUNK_SIZE_Y {
                                let b = chunk.get(lx, y, lz);
                                let is_leaf = matches!(
                                    b,
                                    BLOCK_LEAF_FOLIAGE
                                        | BLOCK_PINE_LEAVES
                                        | BLOCK_CHERRY_LEAVES
                                        | BLOCK_MAPLE_LEAVES
                                );
                                if is_leaf
                                    && lx >= 4
                                    && lx + 4 < CHUNK_SIZE_X
                                    && lz >= 4
                                    && lz + 4 < CHUNK_SIZE_Z
                                {
                                    let mut found_stem = false;
                                    'stem_search: for dz in -4_i32..=4 {
                                        for dx in -4_i32..=4 {
                                            for dy in -8_i32..=2 {
                                                let sy = (y as i32 + dy)
                                                    .clamp(1, CHUNK_SIZE_Y as i32 - 1)
                                                    as usize;
                                                let nb = chunk.get(
                                                    (lx as i32 + dx) as usize,
                                                    sy,
                                                    (lz as i32 + dz) as usize,
                                                );
                                                if matches!(
                                                    nb,
                                                    BLOCK_TIMBER_LOG
                                                        | BLOCK_REDWOOD_LOG
                                                        | BLOCK_BAMBOO
                                                ) {
                                                    found_stem = true;
                                                    break 'stem_search;
                                                }
                                            }
                                        }
                                    }
                                    assert!(
                                        found_stem,
                                        "seed {seed} chunk ({cx},{cz}) local ({lx},{y},{lz}) leaf block {b} floating without nearby trunk"
                                    );
                                }
                                let is_plant_stem = matches!(
                                    b,
                                    BLOCK_TIMBER_LOG | BLOCK_REDWOOD_LOG | BLOCK_BAMBOO
                                );
                                if is_plant_stem {
                                    let below = chunk.get(lx, y - 1, lz);
                                    let has_branch_support =
                                        matches!(b, BLOCK_TIMBER_LOG | BLOCK_REDWOOD_LOG)
                                            && ((lx > 0 && chunk.get(lx - 1, y, lz) == b)
                                                || (lx + 1 < CHUNK_SIZE_X
                                                    && chunk.get(lx + 1, y, lz) == b)
                                                || (lz > 0 && chunk.get(lx, y, lz - 1) == b)
                                                || (lz + 1 < CHUNK_SIZE_Z
                                                    && chunk.get(lx, y, lz + 1) == b)
                                                || (lx > 0 && chunk.get(lx - 1, y - 1, lz) == b)
                                                || (lx + 1 < CHUNK_SIZE_X
                                                    && chunk.get(lx + 1, y - 1, lz) == b)
                                                || (lz > 0 && chunk.get(lx, y - 1, lz - 1) == b)
                                                || (lz + 1 < CHUNK_SIZE_Z
                                                    && chunk.get(lx, y - 1, lz + 1) == b)
                                                || lx == 0
                                                || lx + 1 == CHUNK_SIZE_X
                                                || lz == 0
                                                || lz + 1 == CHUNK_SIZE_Z);
                                    assert!(
                                        below == b || is_block_collidable(below) || has_branch_support,
                                        "seed {seed} chunk ({cx},{cz}) local ({lx},{y},{lz}) plant block {b} floating above {below}"
                                    );
                                } else if b == BLOCK_CACTUS {
                                    let below = chunk.get(lx, y - 1, lz);
                                    let has_horiz_cactus = (lx > 0
                                        && chunk.get(lx - 1, y, lz) == BLOCK_CACTUS)
                                        || (lx + 1 < CHUNK_SIZE_X
                                            && chunk.get(lx + 1, y, lz) == BLOCK_CACTUS)
                                        || (lz > 0 && chunk.get(lx, y, lz - 1) == BLOCK_CACTUS)
                                        || (lz + 1 < CHUNK_SIZE_Z
                                            && chunk.get(lx, y, lz + 1) == BLOCK_CACTUS)
                                        || lx == 0
                                        || lx + 1 == CHUNK_SIZE_X
                                        || lz == 0
                                        || lz + 1 == CHUNK_SIZE_Z;
                                    assert!(
                                        below == BLOCK_CACTUS || is_block_collidable(below) || has_horiz_cactus,
                                        "seed {seed} chunk ({cx},{cz}) local ({lx},{y},{lz}) cactus floating above {below}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn great_bamboo_forest_grows_towering_culms_and_mega_pillars() {
        let biomes = builtin_biomes();
        let sea_level = sea_level_for_ceiling(DEFAULT_WORLD_CEILING);
        let mut found_cell = None;
        'search: for gz_m in -32..=32 {
            for gx_m in -32..=32 {
                let wx = gx_m * 160;
                let wz = gz_m * 160;
                let b = sample_biome_at(42_026, wx, wz, biomes);
                if !b.id.contains("bamboo") {
                    continue;
                }
                let gx0 = wx.div_euclid(8);
                let gz0 = wz.div_euclid(8);
                for gz in (gz0 - 6)..=(gz0 + 6) {
                    for gx in (gx0 - 6)..=(gx0 + 6) {
                        if let Some((desc, biome)) = eval_tree_grid_cell_with_ceiling(
                            42_026,
                            DEFAULT_WORLD_CEILING,
                            gx,
                            gz,
                            sea_level,
                            400,
                            biomes,
                            &[],
                            None,
                        ) {
                            if biome.id.contains("bamboo")
                                && desc.archetype == TreeArchetype::Bamboo
                            {
                                found_cell = Some(desc);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let desc = found_cell.expect("expected a Great Bamboo Forest tree cell in search bounds");
        assert!(
            desc.trunk_h >= 18,
            "expected towering Great Bamboo culms >= 18 blocks tall, got {}",
            desc.trunk_h
        );
        let cx = desc.tx.div_euclid(CHUNK_SIZE_X as i32);
        let cz = desc.tz.div_euclid(CHUNK_SIZE_Z as i32);
        let chunk = generate_chunk_with_ceiling(42_026, DEFAULT_WORLD_CEILING, cx, cz);
        let mut max_bamboo_y = 0i32;
        let mut min_bamboo_y = i32::MAX;
        let mut floating_bamboo = 0usize;
        for y in 1..CHUNK_SIZE_Y {
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    if chunk.get(lx, y, lz) == BLOCK_BAMBOO {
                        max_bamboo_y = max_bamboo_y.max(y as i32);
                        min_bamboo_y = min_bamboo_y.min(y as i32);
                        let below = chunk.get(lx, y - 1, lz);
                        if below != BLOCK_BAMBOO && !is_block_collidable(below) {
                            floating_bamboo += 1;
                        }
                    }
                }
            }
        }
        assert!(
            max_bamboo_y - min_bamboo_y >= 17,
            "expected generated Great Bamboo stalk height >= 18 blocks, got {}..{}",
            min_bamboo_y,
            max_bamboo_y
        );
        assert_eq!(floating_bamboo, 0, "no bamboo culm may spawn floating");
    }

    #[test]
    fn spawn_valley_is_free_of_water_features() {
        let sea_level = sea_level_for_ceiling(DEFAULT_WORLD_CEILING);
        for seed in [42_u64, 1337, 9001] {
            for cz in -6..=6 {
                for cx in -6..=6 {
                    let chunk = generate_chunk_with_ceiling(seed, DEFAULT_WORLD_CEILING, cx, cz);
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            let wx = cx * (CHUNK_SIZE_X as i32) + (lx as i32);
                            let wz = cz * (CHUNK_SIZE_Z as i32) + (lz as i32);
                            if wx * wx + wz * wz >= 110 * 110 {
                                continue;
                            }
                            // Exclude intentional starter farm irrigation trench at wx==8, wz in -3..=3
                            if wx == 8 && (-3..=3).contains(&wz) {
                                continue;
                            }
                            let surf = sample_surface_height_with_ceiling(
                                seed,
                                DEFAULT_WORLD_CEILING,
                                wx,
                                wz,
                            );
                            for y in surf.max(1)..=(sea_level + 16).max(surf + 4) {
                                let b = chunk.get(lx, y as usize, lz);
                                assert!(
                                    !matches!(b, BLOCK_WATER | BLOCK_RIVER_WATER | BLOCK_ICE),
                                    "seed {seed} spawn valley ({wx},{y},{wz}) unexpectedly has surface water/ice block {b}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn oil_reservoirs_never_stamp_shells_into_cave_air() {
        let seed = crate::DEFAULT_WORLD_SEED;
        let ceiling = DEFAULT_WORLD_CEILING;
        let outpost_y = sample_surface_height_with_ceiling(seed, ceiling, 0, 0);
        let mut stamped_shale = 0usize;
        let mut stamped_oil = 0usize;

        for cz in 1..=5 {
            for cx in 1..=5 {
                let base_wx = cx * (CHUNK_SIZE_X as i32);
                let base_wz = cz * (CHUNK_SIZE_Z as i32);
                let mut solid_tops = [[0i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
                let mut min_surf = i32::MAX;
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let surf = sample_surface_height_with_ceiling(
                            seed,
                            ceiling,
                            base_wx + lx as i32,
                            base_wz + lz as i32,
                        );
                        solid_tops[lz][lx] = surf;
                        min_surf = min_surf.min(surf);
                    }
                }

                let mut chunk = VoxelChunk::new_empty(cx, cz);
                let full_secs = min_surf.max(0) / (SECTION_SIZE_Y as i32);
                for sy in 0..full_secs {
                    chunk.set_section(sy, ChunkSection::Uniform(BLOCK_STORM_SLATE));
                }
                let start_y = full_secs * (SECTION_SIZE_Y as i32);
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        for wy in start_y..=solid_tops[lz][lx] {
                            if wy >= 0 {
                                chunk.set(lx, wy as usize, lz, BLOCK_STORM_SLATE);
                            }
                        }
                    }
                }

                crate::caves::carve_chunk_caves_with_ceiling(
                    seed,
                    ceiling,
                    &mut chunk,
                    &solid_tops,
                    &[],
                );
                let before = chunk.clone();
                stamp_chunk_oil_reservoirs(seed, ceiling, outpost_y, &mut chunk, &solid_tops);

                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let max_y = (solid_tops[lz][lx] - 4).max(7) as usize;
                        for wy in 6..max_y {
                            let b0 = before.get(lx, wy, lz);
                            let b1 = chunk.get(lx, wy, lz);
                            if b0 == BLOCK_AIR {
                                assert_eq!(
                                    b1,
                                    BLOCK_AIR,
                                    "oil reservoir stamped block {b1} into cave air at ({},{},{})",
                                    base_wx + lx as i32,
                                    wy,
                                    base_wz + lz as i32
                                );
                            }
                            if b1 != b0 && b1 == BLOCK_TAR_SHALE {
                                stamped_shale += 1;
                                assert!(
                                    !(chunk.get(lx, wy - 1, lz) == BLOCK_AIR
                                        && chunk.get(lx, wy + 1, lz) == BLOCK_AIR),
                                    "oil reservoir stamped thin suspended tar shale sliver at ({},{},{})",
                                    base_wx + lx as i32,
                                    wy,
                                    base_wz + lz as i32
                                );
                            }
                            if b1 != b0 && b1 == BLOCK_CRUDE_OIL {
                                stamped_oil += 1;
                                assert_ne!(
                                    chunk.get(lx, wy - 1, lz),
                                    BLOCK_AIR,
                                    "stamped crude oil exposed below at ({},{},{})",
                                    base_wx + lx as i32,
                                    wy,
                                    base_wz + lz as i32
                                );
                                assert_ne!(
                                    chunk.get(lx, wy + 1, lz),
                                    BLOCK_AIR,
                                    "stamped crude oil exposed above at ({},{},{})",
                                    base_wx + lx as i32,
                                    wy,
                                    base_wz + lz as i32
                                );
                                if lx > 0 {
                                    assert_ne!(
                                        chunk.get(lx - 1, wy, lz),
                                        BLOCK_AIR,
                                        "stamped crude oil exposed at -X ({},{},{})",
                                        base_wx + lx as i32,
                                        wy,
                                        base_wz + lz as i32
                                    );
                                }
                                if lx + 1 < CHUNK_SIZE_X {
                                    assert_ne!(
                                        chunk.get(lx + 1, wy, lz),
                                        BLOCK_AIR,
                                        "stamped crude oil exposed at +X ({},{},{})",
                                        base_wx + lx as i32,
                                        wy,
                                        base_wz + lz as i32
                                    );
                                }
                                if lz > 0 {
                                    assert_ne!(
                                        chunk.get(lx, wy, lz - 1),
                                        BLOCK_AIR,
                                        "stamped crude oil exposed at -Z ({},{},{})",
                                        base_wx + lx as i32,
                                        wy,
                                        base_wz + lz as i32
                                    );
                                }
                                if lz + 1 < CHUNK_SIZE_Z {
                                    assert_ne!(
                                        chunk.get(lx, wy, lz + 1),
                                        BLOCK_AIR,
                                        "stamped crude oil exposed at +Z ({},{},{})",
                                        base_wx + lx as i32,
                                        wy,
                                        base_wz + lz as i32
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        assert!(
            stamped_shale > 0 && stamped_oil > 0,
            "expected stamped tar shale ({stamped_shale}) and crude oil ({stamped_oil}) across 5x5 patch"
        );
    }

    #[test]
    fn giant_spore_trees_and_surreal_surface_outcrops_generate_cleanly() {
        let biomes = builtin_biomes();
        let sea_level = sea_level_for_ceiling(DEFAULT_WORLD_CEILING);
        let find_chunk_for = |target: &[&str]| -> Option<(i32, i32, String)> {
            for gz in -36..=36 {
                for gx in -36..=36 {
                    let wx = gx * 160;
                    let wz = gz * 160;
                    let b = sample_biome_at(42_026, wx, wz, biomes);
                    if target.contains(&b.id.as_str()) {
                        return Some((
                            wx.div_euclid(CHUNK_SIZE_X as i32),
                            wz.div_euclid(CHUNK_SIZE_Z as i32),
                            b.id.clone(),
                        ));
                    }
                }
            }
            None
        };

        // 1. GiantSpore tree descriptor + grounded cap stamping in fungal/lumina biome
        let mut found_spore = None;
        'spore: for gz_m in -36..=36 {
            for gx_m in -36..=36 {
                let wx = gx_m * 160;
                let wz = gz_m * 160;
                let b = sample_biome_at(42_026, wx, wz, biomes);
                if !matches!(
                    b.id.as_str(),
                    "aetherwork:fungal_mycelium_grove" | "aetherwork:lumina_spore_jungle"
                ) {
                    continue;
                }
                let gx0 = wx.div_euclid(8);
                let gz0 = wz.div_euclid(8);
                for gz in (gz0 - 5)..=(gz0 + 5) {
                    for gx in (gx0 - 5)..=(gx0 + 5) {
                        if let Some((desc, _)) = eval_tree_grid_cell_with_ceiling(
                            42_026,
                            DEFAULT_WORLD_CEILING,
                            gx,
                            gz,
                            sea_level,
                            400,
                            biomes,
                            &[],
                            None,
                        ) {
                            if desc.archetype == TreeArchetype::GiantSpore {
                                found_spore = Some(desc);
                                break 'spore;
                            }
                        }
                    }
                }
            }
        }
        let spore = found_spore.expect("expected a GiantSpore tree in fungal/lumina biomes");
        let scx = spore.tx.div_euclid(CHUNK_SIZE_X as i32);
        let scz = spore.tz.div_euclid(CHUNK_SIZE_Z as i32);
        let schunk = generate_chunk_with_ceiling(42_026, DEFAULT_WORLD_CEILING, scx, scz);
        let slx = (spore.tx - scx * CHUNK_SIZE_X as i32) as usize;
        let slz = (spore.tz - scz * CHUNK_SIZE_Z as i32) as usize;
        assert_eq!(
            schunk.get(slx, spore.top_y as usize, slz),
            BLOCK_SANDSTONE_CARVED,
            "GiantSpore center stalk must reach top_y"
        );
        assert_eq!(
            schunk.get(slx, (spore.top_y + 1) as usize, slz),
            spore.canopy_block,
            "GiantSpore crown must sit atop stalk"
        );

        // 2. Signature outcrops & zero cacti in salt / fulgurite dunes
        let (fcx, fcz, _) =
            find_chunk_for(&["aetherwork:fulgurite_glass_dunes"]).expect("find fulgurite dunes");
        let mut saw_fulgurite = false;
        let mut fulg_cacti = 0usize;
        for dz in -2..=2 {
            for dx in -2..=2 {
                let ch =
                    generate_chunk_with_ceiling(42_026, DEFAULT_WORLD_CEILING, fcx + dx, fcz + dz);
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = (fcx + dx) * CHUNK_SIZE_X as i32 + lx as i32;
                        let wz = (fcz + dz) * CHUNK_SIZE_Z as i32 + lz as i32;
                        let bid = sample_biome_at(42_026, wx, wz, biomes).id.as_str();
                        if bid != "aetherwork:fulgurite_glass_dunes" {
                            continue;
                        }
                        let surf = sample_surface_height_with_ceiling(
                            42_026,
                            DEFAULT_WORLD_CEILING,
                            wx,
                            wz,
                        );
                        for wy in (surf + 1).max(1)..=(surf + 4).min(CHUNK_SIZE_Y as i32 - 1) {
                            let b = ch.get(lx, wy as usize, lz);
                            if matches!(b, BLOCK_OBSIDIAN_GLASS | BLOCK_AMBER_RESIN) {
                                saw_fulgurite = true;
                            } else if b == BLOCK_CACTUS {
                                fulg_cacti += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            saw_fulgurite,
            "fulgurite_glass_dunes should spawn obsidian/amber shards"
        );
        assert_eq!(fulg_cacti, 0, "fulgurite_glass_dunes must not spawn cacti");

        let (acx, acz, _) =
            find_chunk_for(&["aetherwork:salt_pan_flats"]).expect("find salt pan flats");
        let mut saw_salt = false;
        let mut salt_cacti = 0usize;
        for dz in -2..=2 {
            for dx in -2..=2 {
                let ch =
                    generate_chunk_with_ceiling(42_026, DEFAULT_WORLD_CEILING, acx + dx, acz + dz);
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = (acx + dx) * CHUNK_SIZE_X as i32 + lx as i32;
                        let wz = (acz + dz) * CHUNK_SIZE_Z as i32 + lz as i32;
                        if sample_biome_at(42_026, wx, wz, biomes).id != "aetherwork:salt_pan_flats"
                        {
                            continue;
                        }
                        let surf = sample_surface_height_with_ceiling(
                            42_026,
                            DEFAULT_WORLD_CEILING,
                            wx,
                            wz,
                        );
                        for wy in (surf + 1).max(1)..=(surf + 3).min(CHUNK_SIZE_Y as i32 - 1) {
                            let b = ch.get(lx, wy as usize, lz);
                            if b == BLOCK_SALT_CRYSTAL {
                                saw_salt = true;
                            } else if b == BLOCK_CACTUS {
                                salt_cacti += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            saw_salt,
            "salt_pan_flats should spawn salt crystal pinnacles"
        );
        assert_eq!(salt_cacti, 0, "salt_pan_flats must not spawn cacti");

        let (sky_cx, sky_cz, sky_id) = find_chunk_for(&[
            "aetherwork:sky_drift_highlands",
            "aetherwork:aether_blossom_meadow",
        ])
        .expect("find sky/aether blossom biome");
        let mut saw_crystal = false;
        'crystal: for dz in -2..=2 {
            for dx in -2..=2 {
                let ch = generate_chunk_with_ceiling(
                    42_026,
                    DEFAULT_WORLD_CEILING,
                    sky_cx + dx,
                    sky_cz + dz,
                );
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = (sky_cx + dx) * CHUNK_SIZE_X as i32 + lx as i32;
                        let wz = (sky_cz + dz) * CHUNK_SIZE_Z as i32 + lz as i32;
                        if sample_biome_at(42_026, wx, wz, biomes).id != sky_id {
                            continue;
                        }
                        let surf = sample_surface_height_with_ceiling(
                            42_026,
                            DEFAULT_WORLD_CEILING,
                            wx,
                            wz,
                        );
                        for wy in (surf + 1).max(1)..=(surf + 3).min(CHUNK_SIZE_Y as i32 - 1) {
                            if ch.get(lx, wy as usize, lz) == BLOCK_AETHER_CRYSTAL {
                                saw_crystal = true;
                                break 'crystal;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            saw_crystal,
            "{sky_id} should spawn Aether Crystal resonance spires"
        );
    }

    #[test]
    fn mantletite_floor_seals_y0_across_all_world_ceilings() {
        for ceiling in [
            MIN_WORLD_CEILING,
            256,
            DEFAULT_WORLD_CEILING,
            MAX_WORLD_CEILING,
        ] {
            let chunk = generate_chunk_with_ceiling(42_026, ceiling, 3, -2);
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    assert_eq!(
                        chunk.get(lx, 0, lz),
                        BLOCK_MANTLETITE,
                        "y=0 must be Mantletite at ceiling {ceiling} ({lx}, {lz})"
                    );
                    if ceiling == MIN_WORLD_CEILING {
                        assert_ne!(
                            chunk.get(lx, 1, lz),
                            BLOCK_MANTLETITE,
                            "flat world must keep Mantletite strictly at y=0"
                        );
                        assert_ne!(
                            chunk.get(lx, 2, lz),
                            BLOCK_MANTLETITE,
                            "flat world must keep Mantletite strictly at y=0"
                        );
                    } else if chunk.get(lx, 2, lz) == BLOCK_MANTLETITE {
                        assert_eq!(
                            chunk.get(lx, 1, lz),
                            BLOCK_MANTLETITE,
                            "y=2 Mantletite must sit directly above y=1 Mantletite at ceiling {ceiling}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn thermal_vent_activity_is_deterministic_and_mixed() {
        let mut active = 0usize;
        let total = 400usize;
        for z in 0..20 {
            for x in 0..20 {
                let a1 = is_thermal_vent_active(42_026, x * 3, 24, z * 5);
                let a2 = is_thermal_vent_active(42_026, x * 3, 24, z * 5);
                assert_eq!(a1, a2, "thermal vent activity must be deterministic");
                if a1 {
                    active += 1;
                }
            }
        }
        assert!(
            active >= total * 30 / 100 && active <= total * 60 / 100,
            "expected roughly 45% active vents, got {active}/{total}"
        );
    }
}
