//! Universal O(1) block metadata lookup table (`BLOCK_DEFS`) and runtime mod block registry.
//!
//! Built-in blocks resolve lock-free from a compile-time `.rodata` table (`BLOCK_DEFS`) indexed
//! directly by `block_id`, while data-driven blocks from `blocks.json` allocate dynamic IDs in
//! `MOD_BLOCK_ID_START..=MOD_BLOCK_ID_MAX` via [`register_mod_block`]. Both share the same
//! [`BlockDef`] schema covering collision, opacity, translucency, custom-fixture rendering, light
//! emission/attenuation, pickaxe tier, preferred tool, hardness, atlas/RGB555 texture layer, and
//! cartographic map color.

use crate::fluids::{FLUID_CRUDE_OIL, FLUID_LAVA, FLUID_WATER};
use crate::world::*;

/// Exclusive upper bound of built-in block IDs covered directly by [`BLOCK_DEFS`].
pub const MAX_BUILTIN_BLOCK_ID: usize = 188;

pub const BFLAG_COLLIDABLE: u32 = 1 << 0;
pub const BFLAG_OPAQUE: u32 = 1 << 1;
pub const BFLAG_TRANSLUCENT_SOLID: u32 = 1 << 2;
pub const BFLAG_CUSTOM_FIXTURE: u32 = 1 << 3;
pub const BFLAG_ORE: u32 = 1 << 4;
pub const BFLAG_KINETIC: u32 = 1 << 5;
pub const BFLAG_PIPE: u32 = 1 << 6;
pub const BFLAG_FLUID_NET: u32 = 1 << 7;
pub const BFLAG_FOUNDRY: u32 = 1 << 8;
pub const BFLAG_CHEST: u32 = 1 << 9;
pub const BFLAG_SAPLING: u32 = 1 << 10;
pub const BFLAG_WILDFLOWER: u32 = 1 << 11;
pub const BFLAG_SMALL_PLANT: u32 = 1 << 12;
pub const BFLAG_HARVEST_FLORA: u32 = 1 << 13;
pub const BFLAG_TREE_LOG: u32 = 1 << 14;
pub const BFLAG_TREE_LEAF: u32 = 1 << 15;
pub const BFLAG_TALL_PLANT: u32 = 1 << 16;
pub const BFLAG_SUBMERGED_AQUATIC: u32 = 1 << 17;
pub const BFLAG_UNBREAKABLE: u32 = 1 << 18;

/// Preferred tool encoding stored compactly on [`BlockDef::preferred_tool`].
pub const BTOOL_NONE: u8 = 0;
pub const BTOOL_PICKAXE: u8 = 1;
pub const BTOOL_AXE: u8 = 2;

/// Property record for a built-in or runtime-registered mod voxel block ID.
#[derive(Debug, Clone, Copy)]
pub struct BlockDef {
    pub flags: u32,
    pub light_emission: u8,
    pub light_attenuation: u8,
    pub pickaxe_tier: u8,
    pub preferred_tool: u8,
    pub hardness_secs: f32,
    /// Texture atlas layer (`0..129`, i.e. `1..=128` mapped layers), inline RGB555 color (`bit 15 == 1`), or raw block ID.
    pub tex_layer: u16,
    /// Default cartographic RGB color (`0.0..=1.0`); seasonal biome tints override in `map.rs`.
    pub map_rgb: [f32; 3],
}

impl BlockDef {
    #[inline(always)]
    pub const fn has(self, flag: u32) -> bool {
        (self.flags & flag) != 0
    }
}

const DEFAULT_BLOCK_DEF: BlockDef = BlockDef {
    flags: BFLAG_COLLIDABLE | BFLAG_OPAQUE,
    light_emission: 0,
    light_attenuation: 15,
    pickaxe_tier: 0,
    preferred_tool: BTOOL_NONE,
    hardness_secs: 1.25,
    tex_layer: 0,
    map_rgb: [0.42, 0.46, 0.52],
};

#[inline(always)]
const fn pack_rgb555_u16(r: u8, g: u8, b: u8) -> u16 {
    0x8000
        | (((r as u16) >> 3) & 31) << 10
        | (((g as u16) >> 3) & 31) << 5
        | (((b as u16) >> 3) & 31)
}

const fn build_block_defs() -> [BlockDef; MAX_BUILTIN_BLOCK_ID] {
    let mut t = [DEFAULT_BLOCK_DEF; MAX_BUILTIN_BLOCK_ID];
    let mut i = 0usize;
    while i < MAX_BUILTIN_BLOCK_ID {
        t[i].tex_layer = i as u16;
        i += 1;
    }

    // Air
    t[BLOCK_AIR as usize].flags = 0;
    t[BLOCK_AIR as usize].light_attenuation = 1;
    t[BLOCK_AIR as usize].hardness_secs = 0.0;

    // Kinetic blocks
    let kinetics = [
        BLOCK_SHAFT,
        BLOCK_COGWHEEL,
        BLOCK_LARGE_COGWHEEL,
        BLOCK_GEARBOX,
        BLOCK_CLUTCH,
        BLOCK_GEARSHIFT,
        BLOCK_WINDMILL_BEARING,
        BLOCK_WATER_WHEEL,
        BLOCK_STEAM_BOILER,
        BLOCK_KINETIC_DYNAMO,
        BLOCK_KINETIC_DYNAMO_T2,
        BLOCK_MECHANICAL_BELT,
        BLOCK_CHUTE,
        BLOCK_FUNNEL,
        BLOCK_MECHANICAL_PRESS,
        BLOCK_MECHANICAL_SAW,
        BLOCK_ENCASED_FAN,
        BLOCK_CONVEYOR_LIFT,
        BLOCK_MECHANICAL_MIXER,
        BLOCK_FOOD_OVEN,
        BLOCK_MECHANICAL_PUMP,
        BLOCK_STEAM_TURBINE,
        BLOCK_STEAM_TURBINE_T2,
        BLOCK_CRUSHING_MILL,
    ];
    let mut k = 0;
    while k < kinetics.len() {
        let id = kinetics[k] as usize;
        t[id].flags |= BFLAG_KINETIC | BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !BFLAG_OPAQUE;
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Pipe blocks
    let pipes = [
        BLOCK_PIPE_COPPER,
        BLOCK_PIPE_IRON,
        BLOCK_PIPE_BRASS,
        BLOCK_PIPE_VALVE,
        BLOCK_PIPE_FLOW_METER,
        BLOCK_PIPE_REGULATOR,
        BLOCK_PIPE_GOVERNOR,
    ];
    let mut k = 0;
    while k < pipes.len() {
        let id = pipes[k] as usize;
        t[id].flags |= BFLAG_PIPE | BFLAG_FLUID_NET | BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !BFLAG_OPAQUE;
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Non-pipe fluid network blocks
    let fluid_nets = [
        BLOCK_MECHANICAL_PUMP,
        BLOCK_STEAM_BOILER,
        BLOCK_BOILER_CASING,
        BLOCK_MULTIBLOCK_BOILER,
        BLOCK_PRESSURE_TANK,
        BLOCK_STEAM_TURBINE,
        BLOCK_STEAM_TURBINE_T2,
        BLOCK_EXHAUST_TANK,
        BLOCK_CO2_FILTER,
        BLOCK_DISTILLATION_STILL,
        BLOCK_REFRACTORY_BRICK,
        BLOCK_CRUCIBLE_CORE,
    ];
    let mut k = 0;
    while k < fluid_nets.len() {
        let id = fluid_nets[k] as usize;
        t[id].flags |= BFLAG_FLUID_NET;
        if (t[id].flags & BFLAG_OPAQUE) == 0 {
            t[id].light_attenuation = 1;
        }
        k += 1;
    }

    // Foundry blocks
    let foundries = [
        BLOCK_REFRACTORY_BRICK,
        BLOCK_CRUCIBLE_CORE,
        BLOCK_CRUCIBLE_SPOUT,
        BLOCK_CASTING_TABLE,
        BLOCK_CASTING_BASIN,
        BLOCK_FORGE_ANVIL,
    ];
    let mut k = 0;
    while k < foundries.len() {
        let id = foundries[k] as usize;
        t[id].flags |= BFLAG_FOUNDRY;
        if (t[id].flags & BFLAG_OPAQUE) == 0 {
            t[id].light_attenuation = 1;
        }
        k += 1;
    }

    // Chest blocks
    let chests = [
        BLOCK_CHEST_WOOD,
        BLOCK_CHEST_COPPER,
        BLOCK_CHEST_IRON,
        BLOCK_CHEST_BRASS,
        BLOCK_CHEST_AETHERIUM,
    ];
    let mut k = 0;
    while k < chests.len() {
        let id = chests[k] as usize;
        t[id].flags |= BFLAG_CHEST | BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !BFLAG_OPAQUE;
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Non-opaque, non-kinetic custom fixtures (collidable by default)
    let fixtures = [
        BLOCK_BRASS_LANTERN,
        BLOCK_WORKBENCH,
        BLOCK_MILLSTONE,
        BLOCK_LOOM,
        BLOCK_MIXER_VAT,
        BLOCK_FURNACE,
        BLOCK_HEALING_CRYSTAL,
        BLOCK_WINDMILL_SAIL,
        BLOCK_FORCE_FIELD_EMITTER,
        BLOCK_LIGHTNING_ROD,
        BLOCK_PRESSURE_TANK,
        BLOCK_EXHAUST_TANK,
        BLOCK_CO2_FILTER,
        BLOCK_CRUCIBLE_SPOUT,
        BLOCK_CASTING_TABLE,
        BLOCK_CASTING_BASIN,
        BLOCK_FORGE_ANVIL,
        BLOCK_DISTILLATION_STILL,
    ];
    let mut k = 0;
    while k < fixtures.len() {
        let id = fixtures[k] as usize;
        t[id].flags |= BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !BFLAG_OPAQUE;
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Translucent solids
    let translucent = [
        BLOCK_AETHER_GLASS,
        BLOCK_ARCOLOGY_GLASS,
        BLOCK_AETHER_CRYSTAL,
        BLOCK_SOLAR_AETHER_CRYSTAL,
        BLOCK_VOID_AETHER_CRYSTAL,
        BLOCK_ICE,
    ];
    let mut k = 0;
    while k < translucent.len() {
        let id = translucent[k] as usize;
        t[id].flags |= BFLAG_TRANSLUCENT_SOLID;
        t[id].flags &= !BFLAG_OPAQUE;
        t[id].light_attenuation = if id == BLOCK_ICE as usize { 2 } else { 1 };
        k += 1;
    }

    // Tree logs
    t[BLOCK_TIMBER_LOG as usize].flags |= BFLAG_TREE_LOG;
    t[BLOCK_REDWOOD_LOG as usize].flags |= BFLAG_TREE_LOG;

    // Tree leaves
    let leaves = [
        BLOCK_LEAF_FOLIAGE,
        BLOCK_CHERRY_LEAVES,
        BLOCK_PINE_LEAVES,
        BLOCK_MAPLE_LEAVES,
    ];
    let mut k = 0;
    while k < leaves.len() {
        let id = leaves[k] as usize;
        t[id].flags |= BFLAG_TREE_LEAF;
        t[id].flags &= !BFLAG_OPAQUE;
        t[id].light_attenuation = 2;
        k += 1;
    }

    // Tall plant stems
    t[BLOCK_CACTUS as usize].flags |= BFLAG_TALL_PLANT;
    t[BLOCK_BAMBOO as usize].flags |= BFLAG_TALL_PLANT;

    // Saplings
    let saplings = [
        BLOCK_TIMBER_SAPLING,
        BLOCK_CHERRY_SAPLING,
        BLOCK_PINE_SAPLING,
        BLOCK_MAPLE_SAPLING,
        BLOCK_REDWOOD_SAPLING,
    ];
    let mut k = 0;
    while k < saplings.len() {
        let id = saplings[k] as usize;
        t[id].flags |= BFLAG_SAPLING | BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !(BFLAG_COLLIDABLE | BFLAG_OPAQUE);
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Wildflowers
    let flowers = [
        BLOCK_WILDFLOWER_AETHER,
        BLOCK_WILDFLOWER_SUN,
        BLOCK_WILDFLOWER_ROSE,
        BLOCK_WILDFLOWER_LAVENDER,
        BLOCK_TROPICAL_HIBISCUS,
    ];
    let mut k = 0;
    while k < flowers.len() {
        let id = flowers[k] as usize;
        t[id].flags |= BFLAG_WILDFLOWER | BFLAG_HARVEST_FLORA | BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !(BFLAG_COLLIDABLE | BFLAG_OPAQUE);
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Small plants
    let small_plants = [
        BLOCK_TALL_GRASS,
        BLOCK_FOREST_FERN,
        BLOCK_WILD_SHRUB,
        BLOCK_DESERT_SAGE,
        BLOCK_PRICKLY_PEAR,
        BLOCK_GLOW_MUSHROOM,
        BLOCK_RED_TOADSTOOL,
        BLOCK_GLOW_VINE,
        BLOCK_SKY_BLOSSOM_VINE,
        BLOCK_DRIFT_ROOT,
        BLOCK_GLOW_LICHEN,
    ];
    let mut k = 0;
    while k < small_plants.len() {
        let id = small_plants[k] as usize;
        t[id].flags |= BFLAG_SMALL_PLANT | BFLAG_HARVEST_FLORA | BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !(BFLAG_COLLIDABLE | BFLAG_OPAQUE);
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Other non-collidable, non-opaque blocks
    let extra_passable_fixtures = [
        BLOCK_AETHER_TORCH,
        BLOCK_STORM_REED,
        BLOCK_FROST_BERRY_BUSH,
        BLOCK_STALACTITE,
    ];
    let mut k = 0;
    while k < extra_passable_fixtures.len() {
        let id = extra_passable_fixtures[k] as usize;
        t[id].flags |= BFLAG_CUSTOM_FIXTURE;
        t[id].flags &= !(BFLAG_COLLIDABLE | BFLAG_OPAQUE);
        t[id].light_attenuation = 1;
        k += 1;
    }
    t[BLOCK_STORM_REED as usize].flags |= BFLAG_HARVEST_FLORA;
    t[BLOCK_FROST_BERRY_BUSH as usize].flags |= BFLAG_HARVEST_FLORA;

    // Submerged aquatic flora & reef blocks (render inside water with zero air-pocket walls)
    t[BLOCK_KELP_FROND as usize].flags =
        BFLAG_SUBMERGED_AQUATIC | BFLAG_CUSTOM_FIXTURE | BFLAG_HARVEST_FLORA;
    t[BLOCK_KELP_FROND as usize].light_attenuation = 2;
    t[BLOCK_SEAGRASS_TUFT as usize].flags =
        BFLAG_SUBMERGED_AQUATIC | BFLAG_CUSTOM_FIXTURE | BFLAG_SMALL_PLANT | BFLAG_HARVEST_FLORA;
    t[BLOCK_SEAGRASS_TUFT as usize].light_attenuation = 2;
    t[BLOCK_PRISM_CORAL as usize].flags =
        BFLAG_SUBMERGED_AQUATIC | BFLAG_CUSTOM_FIXTURE | BFLAG_HARVEST_FLORA;
    t[BLOCK_PRISM_CORAL as usize].light_attenuation = 2;
    t[BLOCK_ABYSSAL_ANEMONE as usize].flags =
        BFLAG_SUBMERGED_AQUATIC | BFLAG_CUSTOM_FIXTURE | BFLAG_HARVEST_FLORA;
    t[BLOCK_ABYSSAL_ANEMONE as usize].light_attenuation = 2;
    t[BLOCK_LOTUS_PAD as usize].flags = BFLAG_CUSTOM_FIXTURE | BFLAG_HARVEST_FLORA;
    t[BLOCK_LOTUS_PAD as usize].light_attenuation = 1;
    t[BLOCK_THERMAL_VENT as usize].flags = BFLAG_COLLIDABLE | BFLAG_OPAQUE;
    t[BLOCK_THERMAL_VENT as usize].light_attenuation = 15;
    t[BLOCK_THERMAL_VENT as usize].pickaxe_tier = 1;

    // Unbreakable primordial planetary crust (seals y = 0)
    t[BLOCK_MANTLETITE as usize].flags = BFLAG_COLLIDABLE | BFLAG_OPAQUE | BFLAG_UNBREAKABLE;
    t[BLOCK_MANTLETITE as usize].light_emission = 0;
    t[BLOCK_MANTLETITE as usize].light_attenuation = 15;
    t[BLOCK_MANTLETITE as usize].pickaxe_tier = 0;
    t[BLOCK_MANTLETITE as usize].preferred_tool = BTOOL_PICKAXE;
    t[BLOCK_MANTLETITE as usize].hardness_secs = f32::INFINITY;

    // Aether Crystal sculpted variants (non-collidable custom fixtures)
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].flags = BFLAG_CUSTOM_FIXTURE;
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].light_attenuation = 1;
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].flags = BFLAG_CUSTOM_FIXTURE;
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].light_attenuation = 1;

    let passable_non_fixture = [BLOCK_CROP_WHEAT, BLOCK_SNOW_LAYER, BLOCK_SNOW_DRIFT];
    let mut k = 0;
    while k < passable_non_fixture.len() {
        let id = passable_non_fixture[k] as usize;
        t[id].flags &= !(BFLAG_COLLIDABLE | BFLAG_OPAQUE);
        t[id].light_attenuation = 1;
        k += 1;
    }

    // Fluids (driven directly from WorldFluidDef templates)
    t[BLOCK_WATER as usize].flags = 0;
    t[BLOCK_WATER as usize].light_emission = FLUID_WATER.light_emission_source;
    t[BLOCK_WATER as usize].light_attenuation = FLUID_WATER.light_attenuation;
    t[BLOCK_RIVER_WATER as usize].flags = 0;
    t[BLOCK_RIVER_WATER as usize].light_emission = FLUID_WATER.light_emission_source;
    t[BLOCK_RIVER_WATER as usize].light_attenuation = FLUID_WATER.light_attenuation;
    let mut id = BLOCK_WATER_FLOW_BASE as usize;
    while id <= BLOCK_WATER_FLOW_MAX as usize {
        t[id].flags = 0;
        t[id].light_emission = FLUID_WATER.light_emission_flow;
        t[id].light_attenuation = FLUID_WATER.light_attenuation;
        id += 1;
    }

    t[BLOCK_LAVA as usize].flags = 0;
    t[BLOCK_LAVA as usize].light_emission = FLUID_LAVA.light_emission_source;
    t[BLOCK_LAVA as usize].light_attenuation = FLUID_LAVA.light_attenuation;
    t[BLOCK_LAVA as usize].tex_layer = 112;
    let mut id = BLOCK_LAVA_FLOW_BASE as usize;
    while id <= BLOCK_LAVA_FLOW_MAX as usize {
        t[id].flags = 0;
        t[id].light_emission = FLUID_LAVA.light_emission_flow;
        t[id].light_attenuation = FLUID_LAVA.light_attenuation;
        t[id].tex_layer = 112;
        id += 1;
    }

    t[BLOCK_CRUDE_OIL as usize].flags = 0;
    t[BLOCK_CRUDE_OIL as usize].light_emission = FLUID_CRUDE_OIL.light_emission_source;
    t[BLOCK_CRUDE_OIL as usize].light_attenuation = FLUID_CRUDE_OIL.light_attenuation;
    t[BLOCK_CRUDE_OIL as usize].tex_layer = 110;
    let mut id = BLOCK_CRUDE_OIL_FLOW_BASE as usize;
    while id <= BLOCK_CRUDE_OIL_FLOW_MAX as usize {
        t[id].flags = 0;
        t[id].light_emission = FLUID_CRUDE_OIL.light_emission_flow;
        t[id].light_attenuation = FLUID_CRUDE_OIL.light_attenuation;
        t[id].tex_layer = 110;
        id += 1;
    }

    // Ores
    let ores = [
        BLOCK_COPPER_ORE,
        BLOCK_ZINC_ORE,
        BLOCK_TIN_ORE,
        BLOCK_ALUMINUM_ORE,
        BLOCK_COAL_SEAM,
        BLOCK_IRON_ORE,
        BLOCK_SILVER_ORE,
        BLOCK_LEAD_ORE,
        BLOCK_GOLD_ORE,
        BLOCK_AETHERIUM_ORE,
        BLOCK_TAR_SHALE,
    ];
    let mut k = 0;
    while k < ores.len() {
        t[ores[k] as usize].flags |= BFLAG_ORE;
        k += 1;
    }

    // Light emission
    t[BLOCK_BRASS_LANTERN as usize].light_emission = 15;
    t[BLOCK_AETHER_TORCH as usize].light_emission = 14;
    t[BLOCK_PLAYER_BEACON as usize].light_emission = 13;
    t[BLOCK_FURNACE as usize].light_emission = 13;
    t[BLOCK_AETHER_CRYSTAL as usize].light_emission = 8;
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].light_emission = 7;
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].light_emission = 6;
    t[BLOCK_SOLAR_AETHER_CRYSTAL as usize].light_emission = 10;
    t[BLOCK_VOID_AETHER_CRYSTAL as usize].light_emission = 7;
    t[BLOCK_SURGE_CONDUIT as usize].light_emission = 8;
    t[BLOCK_HEALING_CRYSTAL as usize].light_emission = 12;
    t[BLOCK_MAGMA_CRUST as usize].light_emission = 7;
    t[BLOCK_FORCE_FIELD_EMITTER as usize].light_emission = 10;
    t[BLOCK_FOOD_OVEN as usize].light_emission = 10;
    t[BLOCK_MULTIBLOCK_BOILER as usize].light_emission = 10;
    t[BLOCK_CRUCIBLE_CORE as usize].light_emission = 10;
    t[BLOCK_GLOW_LICHEN as usize].light_emission = 6;
    t[BLOCK_GLOW_VINE as usize].light_emission = 5;
    t[BLOCK_SKY_BLOSSOM_VINE as usize].light_emission = 4;
    t[BLOCK_DRIFT_ROOT as usize].light_emission = 0;
    t[BLOCK_KELP_FROND as usize].light_emission = 2;
    t[BLOCK_SEAGRASS_TUFT as usize].light_emission = 0;
    t[BLOCK_PRISM_CORAL as usize].light_emission = 4;
    t[BLOCK_ABYSSAL_ANEMONE as usize].light_emission = 8;
    t[BLOCK_LOTUS_PAD as usize].light_emission = 2;
    t[BLOCK_THERMAL_VENT as usize].light_emission = 7;
    t[BLOCK_AETHERIUM_ORE as usize].light_emission = 4;
    t[BLOCK_GLOW_MUSHROOM as usize].light_emission = 4;
    t[BLOCK_AMBER_RESIN as usize].light_emission = 4;
    t[BLOCK_LIGHTNING_ROD as usize].light_emission = 6;
    t[BLOCK_CHEST_AETHERIUM as usize].light_emission = 6;
    t[BLOCK_CAVERN_MOSS as usize].light_emission = 3;
    t[BLOCK_SULFUR_CRUST as usize].light_emission = 3;
    t[BLOCK_MYCELIUM_TURF as usize].light_emission = 2;
    t[BLOCK_WILDFLOWER_AETHER as usize].light_emission = 2;
    t[BLOCK_AETHER_GLASS as usize].light_emission = 2;

    // Pickaxe tier requirements
    t[BLOCK_COPPER_ORE as usize].pickaxe_tier = 1;
    t[BLOCK_ZINC_ORE as usize].pickaxe_tier = 1;
    t[BLOCK_TIN_ORE as usize].pickaxe_tier = 1;
    t[BLOCK_ALUMINUM_ORE as usize].pickaxe_tier = 1;
    t[BLOCK_IRON_ORE as usize].pickaxe_tier = 2;
    t[BLOCK_GOLD_ORE as usize].pickaxe_tier = 2;
    t[BLOCK_SILVER_ORE as usize].pickaxe_tier = 2;
    t[BLOCK_LEAD_ORE as usize].pickaxe_tier = 2;
    t[BLOCK_TAR_SHALE as usize].pickaxe_tier = 2;
    t[BLOCK_AETHERIUM_ORE as usize].pickaxe_tier = 3;
    t[BLOCK_AETHER_CRYSTAL as usize].pickaxe_tier = 3;
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].pickaxe_tier = 2;
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].pickaxe_tier = 2;
    t[BLOCK_SOLAR_AETHER_CRYSTAL as usize].pickaxe_tier = 3;
    t[BLOCK_VOID_AETHER_CRYSTAL as usize].pickaxe_tier = 3;
    t[BLOCK_FERROCRETE as usize].pickaxe_tier = 1;
    t[BLOCK_ARCOLOGY_GLASS as usize].pickaxe_tier = 1;
    t[BLOCK_PRECURSOR_PAVING as usize].pickaxe_tier = 1;
    t[BLOCK_PRECURSOR_ALLOY as usize].pickaxe_tier = 2;
    t[BLOCK_SURGE_CONDUIT as usize].pickaxe_tier = 2;

    // Preferred tools
    let axe_blocks = [
        BLOCK_TIMBER_LOG,
        BLOCK_REDWOOD_LOG,
        BLOCK_TIMBER_PLANK,
        BLOCK_WORKBENCH,
        BLOCK_LOOM,
        BLOCK_MIXER_VAT,
        BLOCK_CHEST_WOOD,
        BLOCK_WINDMILL_BEARING,
        BLOCK_WATER_WHEEL,
        BLOCK_WINDMILL_SAIL,
        BLOCK_CACTUS,
        BLOCK_BAMBOO,
        BLOCK_LEAF_FOLIAGE,
        BLOCK_CHERRY_LEAVES,
        BLOCK_PINE_LEAVES,
        BLOCK_MAPLE_LEAVES,
        BLOCK_DRIFT_ROOT,
    ];
    let mut k = 0;
    while k < axe_blocks.len() {
        t[axe_blocks[k] as usize].preferred_tool = BTOOL_AXE;
        k += 1;
    }

    let pick_blocks = [
        BLOCK_STORM_SLATE,
        BLOCK_VOLCANIC_BASALT,
        BLOCK_DRIPSTONE,
        BLOCK_STALACTITE,
        BLOCK_MAGMA_CRUST,
        BLOCK_AMBER_RESIN,
        BLOCK_SALT_CRYSTAL,
        BLOCK_OBSIDIAN_GLASS,
        BLOCK_SANDSTONE_CARVED,
        BLOCK_SULFUR_CRUST,
        BLOCK_BRASS_CASING,
        BLOCK_COPPER_COIL,
        BLOCK_BRASS_LANTERN,
        BLOCK_MILLSTONE,
        BLOCK_FURNACE,
        BLOCK_ICE,
        BLOCK_AETHER_CRYSTAL,
        BLOCK_AETHER_CRYSTAL_SPIRE,
        BLOCK_AETHER_CRYSTAL_CLUSTER,
        BLOCK_SOLAR_AETHER_CRYSTAL,
        BLOCK_VOID_AETHER_CRYSTAL,
        BLOCK_FERROCRETE,
        BLOCK_PRECURSOR_ALLOY,
        BLOCK_ARCOLOGY_GLASS,
        BLOCK_SURGE_CONDUIT,
        BLOCK_PRECURSOR_PAVING,
        BLOCK_HEALING_CRYSTAL,
        BLOCK_CHEST_COPPER,
        BLOCK_CHEST_IRON,
        BLOCK_CHEST_BRASS,
        BLOCK_CHEST_AETHERIUM,
        BLOCK_COPPER_ORE,
        BLOCK_ZINC_ORE,
        BLOCK_TIN_ORE,
        BLOCK_ALUMINUM_ORE,
        BLOCK_COAL_SEAM,
        BLOCK_IRON_ORE,
        BLOCK_SILVER_ORE,
        BLOCK_LEAD_ORE,
        BLOCK_GOLD_ORE,
        BLOCK_AETHERIUM_ORE,
        BLOCK_TAR_SHALE,
        BLOCK_FORGE_ANVIL,
        BLOCK_PLAYER_BEACON,
        BLOCK_REFRACTORY_BRICK,
        BLOCK_CRUCIBLE_CORE,
        BLOCK_CRUCIBLE_SPOUT,
        BLOCK_CASTING_TABLE,
        BLOCK_CASTING_BASIN,
        BLOCK_CRUSHING_MILL,
        BLOCK_DISTILLATION_STILL,
        BLOCK_BOILER_CASING,
        BLOCK_MULTIBLOCK_BOILER,
        BLOCK_PRESSURE_TANK,
        BLOCK_STEAM_TURBINE,
        BLOCK_STEAM_TURBINE_T2,
        BLOCK_KINETIC_DYNAMO,
        BLOCK_KINETIC_DYNAMO_T2,
        BLOCK_STEAM_BOILER,
        BLOCK_EXHAUST_TANK,
        BLOCK_CO2_FILTER,
        BLOCK_FOOD_OVEN,
        BLOCK_MECHANICAL_PUMP,
        BLOCK_PIPE_COPPER,
        BLOCK_PIPE_IRON,
        BLOCK_PIPE_BRASS,
        BLOCK_PIPE_VALVE,
        BLOCK_PIPE_FLOW_METER,
        BLOCK_PIPE_REGULATOR,
        BLOCK_PIPE_GOVERNOR,
        BLOCK_FORCE_FIELD_EMITTER,
        BLOCK_LIGHTNING_ROD,
        BLOCK_MECHANICAL_PRESS,
        BLOCK_MECHANICAL_SAW,
        BLOCK_MECHANICAL_MIXER,
        BLOCK_ENCASED_FAN,
        BLOCK_CHUTE,
        BLOCK_FUNNEL,
        BLOCK_CONVEYOR_LIFT,
        BLOCK_MECHANICAL_BELT,
        BLOCK_GEARBOX,
        BLOCK_CLUTCH,
        BLOCK_GEARSHIFT,
        BLOCK_SHAFT,
        BLOCK_COGWHEEL,
        BLOCK_LARGE_COGWHEEL,
        BLOCK_PRISM_CORAL,
        BLOCK_THERMAL_VENT,
    ];
    let mut k = 0;
    while k < pick_blocks.len() {
        t[pick_blocks[k] as usize].preferred_tool = BTOOL_PICKAXE;
        k += 1;
    }

    // Hardness (seconds bare-handed)
    let h_016 = [
        BLOCK_WILDFLOWER_AETHER,
        BLOCK_WILDFLOWER_SUN,
        BLOCK_WILDFLOWER_ROSE,
        BLOCK_WILDFLOWER_LAVENDER,
        BLOCK_TROPICAL_HIBISCUS,
        BLOCK_TALL_GRASS,
        BLOCK_FOREST_FERN,
        BLOCK_GLOW_MUSHROOM,
        BLOCK_RED_TOADSTOOL,
        BLOCK_GLOW_VINE,
        BLOCK_SKY_BLOSSOM_VINE,
        BLOCK_DRIFT_ROOT,
        BLOCK_GLOW_LICHEN,
        BLOCK_TIMBER_SAPLING,
        BLOCK_CHERRY_SAPLING,
        BLOCK_PINE_SAPLING,
        BLOCK_MAPLE_SAPLING,
        BLOCK_REDWOOD_SAPLING,
        BLOCK_STORM_REED,
        BLOCK_CROP_WHEAT,
        BLOCK_AETHER_TORCH,
    ];
    let mut k = 0;
    while k < h_016.len() {
        t[h_016[k] as usize].hardness_secs = 0.16;
        k += 1;
    }

    let h_034 = [
        BLOCK_FROST_BERRY_BUSH,
        BLOCK_WILD_SHRUB,
        BLOCK_DESERT_SAGE,
        BLOCK_PRICKLY_PEAR,
        BLOCK_LEAF_FOLIAGE,
        BLOCK_CHERRY_LEAVES,
        BLOCK_PINE_LEAVES,
        BLOCK_MAPLE_LEAVES,
        BLOCK_SNOW_LAYER,
    ];
    let mut k = 0;
    while k < h_034.len() {
        t[h_034[k] as usize].hardness_secs = 0.34;
        k += 1;
    }

    t[BLOCK_SNOW_DRIFT as usize].hardness_secs = 0.48;
    t[BLOCK_BAMBOO as usize].hardness_secs = 0.48;
    t[BLOCK_CACTUS as usize].hardness_secs = 0.48;
    t[BLOCK_AETHER_GLASS as usize].hardness_secs = 0.55;
    t[BLOCK_ICE as usize].hardness_secs = 0.55;

    let h_065 = [
        BLOCK_RICH_LOAM,
        BLOCK_MEADOW_TURF,
        BLOCK_TROPICAL_TURF,
        BLOCK_LAVENDER_TURF,
        BLOCK_MUD_PEAT,
        BLOCK_DESERT_SAND,
        BLOCK_RED_SAND,
        BLOCK_RIVER_GRAVEL,
        BLOCK_CAVERN_MOSS,
        BLOCK_MYCELIUM_TURF,
    ];
    let mut k = 0;
    while k < h_065.len() {
        t[h_065[k] as usize].hardness_secs = 0.65;
        k += 1;
    }
    t[BLOCK_PERMAFROST_TURF as usize].hardness_secs = 0.95;

    let h_160 = [
        BLOCK_TIMBER_PLANK,
        BLOCK_WORKBENCH,
        BLOCK_LOOM,
        BLOCK_MIXER_VAT,
        BLOCK_CHEST_WOOD,
        BLOCK_WINDMILL_SAIL,
    ];
    let mut k = 0;
    while k < h_160.len() {
        t[h_160[k] as usize].hardness_secs = 1.60;
        k += 1;
    }
    let h_240 = [
        BLOCK_PIPE_COPPER,
        BLOCK_PIPE_IRON,
        BLOCK_PIPE_BRASS,
        BLOCK_PIPE_VALVE,
        BLOCK_PIPE_FLOW_METER,
        BLOCK_PIPE_REGULATOR,
        BLOCK_PIPE_GOVERNOR,
        BLOCK_SHAFT,
        BLOCK_COGWHEEL,
        BLOCK_LARGE_COGWHEEL,
        BLOCK_CHUTE,
        BLOCK_FUNNEL,
        BLOCK_MECHANICAL_BELT,
        BLOCK_CRUCIBLE_SPOUT,
        BLOCK_EXHAUST_TANK,
        BLOCK_CO2_FILTER,
    ];
    let mut k = 0;
    while k < h_240.len() {
        t[h_240[k] as usize].hardness_secs = 2.40;
        k += 1;
    }
    t[BLOCK_CHEST_COPPER as usize].hardness_secs = 2.20;
    t[BLOCK_CHEST_IRON as usize].hardness_secs = 2.80;
    t[BLOCK_CHEST_BRASS as usize].hardness_secs = 3.40;
    t[BLOCK_CHEST_AETHERIUM as usize].hardness_secs = 4.20;
    t[BLOCK_TIMBER_LOG as usize].hardness_secs = 2.10;
    t[BLOCK_REDWOOD_LOG as usize].hardness_secs = 2.50;
    t[BLOCK_COAL_SEAM as usize].hardness_secs = 2.60;

    let h_320 = [
        BLOCK_STORM_SLATE,
        BLOCK_DRIPSTONE,
        BLOCK_SANDSTONE_CARVED,
        BLOCK_SALT_CRYSTAL,
        BLOCK_SULFUR_CRUST,
        BLOCK_MILLSTONE,
        BLOCK_FURNACE,
        BLOCK_HEALING_CRYSTAL,
        BLOCK_REFRACTORY_BRICK,
        BLOCK_CASTING_TABLE,
        BLOCK_CASTING_BASIN,
        BLOCK_GEARBOX,
        BLOCK_CLUTCH,
        BLOCK_GEARSHIFT,
        BLOCK_CONVEYOR_LIFT,
        BLOCK_WINDMILL_BEARING,
        BLOCK_WATER_WHEEL,
        BLOCK_MECHANICAL_PUMP,
        BLOCK_ENCASED_FAN,
        BLOCK_FOOD_OVEN,
        BLOCK_LIGHTNING_ROD,
    ];
    let mut k = 0;
    while k < h_320.len() {
        t[h_320[k] as usize].hardness_secs = 3.20;
        k += 1;
    }
    t[BLOCK_STALACTITE as usize].hardness_secs = 1.80;
    t[BLOCK_SKY_BLOSSOM_VINE as usize].hardness_secs = 0.25;
    t[BLOCK_DRIFT_ROOT as usize].hardness_secs = 0.45;
    t[BLOCK_KELP_FROND as usize].hardness_secs = 0.25;
    t[BLOCK_SEAGRASS_TUFT as usize].hardness_secs = 0.15;
    t[BLOCK_PRISM_CORAL as usize].hardness_secs = 0.45;
    t[BLOCK_ABYSSAL_ANEMONE as usize].hardness_secs = 0.35;
    t[BLOCK_LOTUS_PAD as usize].hardness_secs = 0.20;
    t[BLOCK_THERMAL_VENT as usize].hardness_secs = 2.40;
    t[BLOCK_AMBER_RESIN as usize].hardness_secs = 2.40;
    t[BLOCK_COPPER_ORE as usize].hardness_secs = 3.60;
    t[BLOCK_ZINC_ORE as usize].hardness_secs = 3.60;
    t[BLOCK_TIN_ORE as usize].hardness_secs = 3.60;
    t[BLOCK_ALUMINUM_ORE as usize].hardness_secs = 3.60;
    let h_380 = [
        BLOCK_VOLCANIC_BASALT,
        BLOCK_MAGMA_CRUST,
        BLOCK_BRASS_CASING,
        BLOCK_COPPER_COIL,
        BLOCK_BRASS_LANTERN,
        BLOCK_BOILER_CASING,
        BLOCK_STEAM_BOILER,
        BLOCK_KINETIC_DYNAMO,
        BLOCK_MECHANICAL_PRESS,
        BLOCK_MECHANICAL_SAW,
        BLOCK_MECHANICAL_MIXER,
        BLOCK_CRUSHING_MILL,
        BLOCK_DISTILLATION_STILL,
        BLOCK_FORGE_ANVIL,
        BLOCK_PRESSURE_TANK,
    ];
    let mut k = 0;
    while k < h_380.len() {
        t[h_380[k] as usize].hardness_secs = 3.80;
        k += 1;
    }
    t[BLOCK_IRON_ORE as usize].hardness_secs = 4.20;
    t[BLOCK_GOLD_ORE as usize].hardness_secs = 4.20;
    t[BLOCK_SILVER_ORE as usize].hardness_secs = 4.20;
    t[BLOCK_LEAD_ORE as usize].hardness_secs = 4.20;
    t[BLOCK_TAR_SHALE as usize].hardness_secs = 4.20;
    let h_440 = [
        BLOCK_CRUCIBLE_CORE,
        BLOCK_MULTIBLOCK_BOILER,
        BLOCK_STEAM_TURBINE,
        BLOCK_STEAM_TURBINE_T2,
        BLOCK_KINETIC_DYNAMO_T2,
        BLOCK_FORCE_FIELD_EMITTER,
    ];
    let mut k = 0;
    while k < h_440.len() {
        t[h_440[k] as usize].hardness_secs = 4.40;
        k += 1;
    }
    t[BLOCK_AETHER_CRYSTAL as usize].hardness_secs = 5.20;
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].hardness_secs = 2.40;
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].hardness_secs = 1.60;
    t[BLOCK_SOLAR_AETHER_CRYSTAL as usize].hardness_secs = 4.80;
    t[BLOCK_VOID_AETHER_CRYSTAL as usize].hardness_secs = 5.40;
    t[BLOCK_FERROCRETE as usize].hardness_secs = 2.60;
    t[BLOCK_PRECURSOR_ALLOY as usize].hardness_secs = 4.00;
    t[BLOCK_ARCOLOGY_GLASS as usize].hardness_secs = 1.60;
    t[BLOCK_SURGE_CONDUIT as usize].hardness_secs = 3.40;
    t[BLOCK_PRECURSOR_PAVING as usize].hardness_secs = 2.00;
    t[BLOCK_AETHERIUM_ORE as usize].hardness_secs = 5.20;
    t[BLOCK_OBSIDIAN_GLASS as usize].hardness_secs = 5.20;
    t[BLOCK_PLAYER_BEACON as usize].hardness_secs = 5.20;

    // Atlas / RGB555 texture layer overrides
    t[BLOCK_BOILER_CASING as usize].tex_layer = pack_rgb555_u16(76, 80, 90);
    t[BLOCK_MULTIBLOCK_BOILER as usize].tex_layer = pack_rgb555_u16(94, 82, 76);
    t[BLOCK_HEALING_CRYSTAL as usize].tex_layer = pack_rgb555_u16(246, 118, 198);
    t[BLOCK_TIN_ORE as usize].tex_layer = 104;
    t[BLOCK_SILVER_ORE as usize].tex_layer = 105;
    t[BLOCK_LEAD_ORE as usize].tex_layer = 106;
    t[BLOCK_ALUMINUM_ORE as usize].tex_layer = 107;
    t[BLOCK_REFRACTORY_BRICK as usize].tex_layer = 108;
    t[BLOCK_CRUCIBLE_CORE as usize].tex_layer = 109;
    t[BLOCK_TAR_SHALE as usize].tex_layer = 111;
    t[BLOCK_SKY_BLOSSOM_VINE as usize].tex_layer = 97;
    t[BLOCK_DRIFT_ROOT as usize].tex_layer = 16;
    t[BLOCK_KELP_FROND as usize].tex_layer = 113;
    t[BLOCK_SEAGRASS_TUFT as usize].tex_layer = 114;
    t[BLOCK_PRISM_CORAL as usize].tex_layer = 115;
    t[BLOCK_ABYSSAL_ANEMONE as usize].tex_layer = 116;
    t[BLOCK_LOTUS_PAD as usize].tex_layer = 117;
    t[BLOCK_THERMAL_VENT as usize].tex_layer = 118;
    t[BLOCK_MANTLETITE as usize].tex_layer = 119;
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].tex_layer = 120;
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].tex_layer = 121;
    t[BLOCK_SOLAR_AETHER_CRYSTAL as usize].tex_layer = 122;
    t[BLOCK_VOID_AETHER_CRYSTAL as usize].tex_layer = 123;
    t[BLOCK_FERROCRETE as usize].tex_layer = 124;
    t[BLOCK_PRECURSOR_ALLOY as usize].tex_layer = 125;
    t[BLOCK_ARCOLOGY_GLASS as usize].tex_layer = 126;
    t[BLOCK_SURGE_CONDUIT as usize].tex_layer = 127;
    t[BLOCK_PRECURSOR_PAVING as usize].tex_layer = 128;

    // Cartographic map colors
    t[BLOCK_TROPICAL_TURF as usize].map_rgb = [0.18, 0.64, 0.34];
    t[BLOCK_LAVENDER_TURF as usize].map_rgb = [0.54, 0.44, 0.78];
    t[BLOCK_PERMAFROST_TURF as usize].map_rgb = [0.60, 0.72, 0.78];
    t[BLOCK_PINE_LEAVES as usize].map_rgb = [0.15, 0.42, 0.23];
    t[BLOCK_CHERRY_LEAVES as usize].map_rgb = [0.92, 0.64, 0.76];
    t[BLOCK_SNOW_LAYER as usize].map_rgb = [0.91, 0.95, 0.99];
    t[BLOCK_SNOW_DRIFT as usize].map_rgb = [0.91, 0.95, 0.99];
    t[BLOCK_DESERT_SAND as usize].map_rgb = [0.86, 0.74, 0.45];
    t[BLOCK_RED_SAND as usize].map_rgb = [0.76, 0.42, 0.24];
    t[BLOCK_STORM_SLATE as usize].map_rgb = [0.42, 0.46, 0.52];
    t[BLOCK_COAL_SEAM as usize].map_rgb = [0.42, 0.46, 0.52];
    t[BLOCK_VOLCANIC_BASALT as usize].map_rgb = [0.24, 0.25, 0.29];
    t[BLOCK_RIVER_GRAVEL as usize].map_rgb = [0.58, 0.57, 0.53];
    t[BLOCK_RICH_LOAM as usize].map_rgb = [0.46, 0.33, 0.22];
    t[BLOCK_MUD_PEAT as usize].map_rgb = [0.46, 0.33, 0.22];
    t[BLOCK_TIMBER_LOG as usize].map_rgb = [0.46, 0.28, 0.18];
    t[BLOCK_REDWOOD_LOG as usize].map_rgb = [0.46, 0.28, 0.18];
    t[BLOCK_TIMBER_PLANK as usize].map_rgb = [0.74, 0.55, 0.31];
    let green_flora = [
        BLOCK_CACTUS,
        BLOCK_BAMBOO,
        BLOCK_STORM_REED,
        BLOCK_CROP_WHEAT,
        BLOCK_TIMBER_SAPLING,
        BLOCK_PINE_SAPLING,
        BLOCK_REDWOOD_SAPLING,
    ];
    let mut k = 0;
    while k < green_flora.len() {
        t[green_flora[k] as usize].map_rgb = [0.44, 0.74, 0.30];
        k += 1;
    }
    t[BLOCK_CHERRY_SAPLING as usize].map_rgb = [0.96, 0.66, 0.82];
    t[BLOCK_MAPLE_SAPLING as usize].map_rgb = [0.90, 0.46, 0.18];
    t[BLOCK_WILDFLOWER_AETHER as usize].map_rgb = [0.38, 0.84, 0.98];
    t[BLOCK_WILDFLOWER_SUN as usize].map_rgb = [0.98, 0.82, 0.22];
    t[BLOCK_TALL_GRASS as usize].map_rgb = [0.32, 0.64, 0.26];
    t[BLOCK_WILD_SHRUB as usize].map_rgb = [0.32, 0.64, 0.26];
    t[BLOCK_FOREST_FERN as usize].map_rgb = [0.16, 0.56, 0.28];
    t[BLOCK_WILDFLOWER_ROSE as usize].map_rgb = [0.90, 0.18, 0.28];
    t[BLOCK_WILDFLOWER_LAVENDER as usize].map_rgb = [0.64, 0.44, 0.92];
    t[BLOCK_DESERT_SAGE as usize].map_rgb = [0.58, 0.68, 0.52];
    t[BLOCK_PRICKLY_PEAR as usize].map_rgb = [0.88, 0.34, 0.62];
    t[BLOCK_GLOW_MUSHROOM as usize].map_rgb = [0.28, 0.90, 0.94];
    t[BLOCK_RED_TOADSTOOL as usize].map_rgb = [0.86, 0.20, 0.18];
    t[BLOCK_TROPICAL_HIBISCUS as usize].map_rgb = [0.98, 0.46, 0.16];
    t[BLOCK_DRIPSTONE as usize].map_rgb = [0.64, 0.56, 0.44];
    t[BLOCK_STALACTITE as usize].map_rgb = [0.64, 0.56, 0.44];
    t[BLOCK_MAGMA_CRUST as usize].map_rgb = [0.92, 0.34, 0.10];
    t[BLOCK_MYCELIUM_TURF as usize].map_rgb = [0.46, 0.32, 0.68];
    t[BLOCK_GLOW_VINE as usize].map_rgb = [0.34, 0.92, 0.68];
    t[BLOCK_SKY_BLOSSOM_VINE as usize].map_rgb = [0.46, 0.88, 0.78];
    t[BLOCK_DRIFT_ROOT as usize].map_rgb = [0.44, 0.34, 0.24];
    t[BLOCK_KELP_FROND as usize].map_rgb = [0.16, 0.56, 0.36];
    t[BLOCK_SEAGRASS_TUFT as usize].map_rgb = [0.20, 0.62, 0.42];
    t[BLOCK_PRISM_CORAL as usize].map_rgb = [0.88, 0.44, 0.56];
    t[BLOCK_ABYSSAL_ANEMONE as usize].map_rgb = [0.34, 0.88, 0.94];
    t[BLOCK_LOTUS_PAD as usize].map_rgb = [0.28, 0.68, 0.34];
    t[BLOCK_THERMAL_VENT as usize].map_rgb = [0.28, 0.22, 0.20];
    t[BLOCK_MANTLETITE as usize].map_rgb = [0.13, 0.12, 0.17];
    t[BLOCK_AMBER_RESIN as usize].map_rgb = [0.94, 0.64, 0.14];
    t[BLOCK_SALT_CRYSTAL as usize].map_rgb = [0.92, 0.86, 0.88];
    t[BLOCK_OBSIDIAN_GLASS as usize].map_rgb = [0.14, 0.10, 0.22];
    t[BLOCK_GLOW_LICHEN as usize].map_rgb = [0.92, 0.34, 0.78];
    t[BLOCK_SANDSTONE_CARVED as usize].map_rgb = [0.84, 0.68, 0.42];
    t[BLOCK_SULFUR_CRUST as usize].map_rgb = [0.88, 0.84, 0.18];
    t[BLOCK_FROST_BERRY_BUSH as usize].map_rgb = [0.56, 0.80, 0.90];
    t[BLOCK_AETHER_GLASS as usize].map_rgb = [0.56, 0.88, 0.96];
    t[BLOCK_ICE as usize].map_rgb = [0.68, 0.90, 0.99];
    t[BLOCK_WORKBENCH as usize].map_rgb = [0.78, 0.56, 0.28];
    t[BLOCK_LOOM as usize].map_rgb = [0.78, 0.56, 0.28];
    t[BLOCK_MILLSTONE as usize].map_rgb = [0.60, 0.64, 0.68];
    t[BLOCK_MIXER_VAT as usize].map_rgb = [0.36, 0.74, 0.82];
    t[BLOCK_FURNACE as usize].map_rgb = [0.64, 0.36, 0.26];
    t[BLOCK_BRASS_CASING as usize].map_rgb = [0.92, 0.72, 0.28];
    t[BLOCK_BRASS_LANTERN as usize].map_rgb = [0.92, 0.72, 0.28];
    t[BLOCK_COPPER_COIL as usize].map_rgb = [0.92, 0.72, 0.28];
    t[BLOCK_AETHER_TORCH as usize].map_rgb = [0.92, 0.72, 0.28];
    t[BLOCK_PLAYER_BEACON as usize].map_rgb = [0.30, 0.90, 0.96];
    t[BLOCK_AETHER_CRYSTAL as usize].map_rgb = [0.30, 0.90, 0.96];
    t[BLOCK_AETHER_CRYSTAL_SPIRE as usize].map_rgb = [0.42, 0.94, 0.99];
    t[BLOCK_AETHER_CRYSTAL_CLUSTER as usize].map_rgb = [0.58, 0.62, 0.96];
    t[BLOCK_SOLAR_AETHER_CRYSTAL as usize].map_rgb = [0.96, 0.78, 0.28];
    t[BLOCK_VOID_AETHER_CRYSTAL as usize].map_rgb = [0.58, 0.30, 0.92];
    t[BLOCK_FERROCRETE as usize].map_rgb = [0.58, 0.60, 0.59];
    t[BLOCK_PRECURSOR_ALLOY as usize].map_rgb = [0.30, 0.37, 0.41];
    t[BLOCK_ARCOLOGY_GLASS as usize].map_rgb = [0.42, 0.64, 0.68];
    t[BLOCK_SURGE_CONDUIT as usize].map_rgb = [0.22, 0.74, 0.68];
    t[BLOCK_PRECURSOR_PAVING as usize].map_rgb = [0.45, 0.49, 0.45];
    t[BLOCK_CAVERN_MOSS as usize].map_rgb = [0.24, 0.56, 0.36];
    t[BLOCK_REFRACTORY_BRICK as usize].map_rgb = [0.38, 0.34, 0.32];
    t[BLOCK_CRUCIBLE_CORE as usize].map_rgb = [0.52, 0.34, 0.24];
    t[BLOCK_CASTING_TABLE as usize].map_rgb = [0.42, 0.40, 0.38];
    t[BLOCK_CASTING_BASIN as usize].map_rgb = [0.42, 0.40, 0.38];
    t[BLOCK_CRUCIBLE_SPOUT as usize].map_rgb = [0.42, 0.40, 0.38];
    t[BLOCK_BOILER_CASING as usize].map_rgb = [0.30, 0.32, 0.36];
    t[BLOCK_MULTIBLOCK_BOILER as usize].map_rgb = [0.38, 0.32, 0.30];
    t[BLOCK_PRESSURE_TANK as usize].map_rgb = [0.66, 0.58, 0.38];
    t[BLOCK_STEAM_TURBINE as usize].map_rgb = [0.76, 0.62, 0.30];
    t[BLOCK_STEAM_TURBINE_T2 as usize].map_rgb = [0.76, 0.62, 0.30];
    t[BLOCK_KINETIC_DYNAMO as usize].map_rgb = [0.76, 0.62, 0.30];
    t[BLOCK_KINETIC_DYNAMO_T2 as usize].map_rgb = [0.76, 0.62, 0.30];
    t[BLOCK_STEAM_BOILER as usize].map_rgb = [0.76, 0.62, 0.30];
    t[BLOCK_EXHAUST_TANK as usize].map_rgb = [0.36, 0.42, 0.40];
    t[BLOCK_CO2_FILTER as usize].map_rgb = [0.36, 0.42, 0.40];
    t[BLOCK_CRUSHING_MILL as usize].map_rgb = [0.44, 0.46, 0.50];
    t[BLOCK_FORGE_ANVIL as usize].map_rgb = [0.34, 0.36, 0.42];
    t[BLOCK_DISTILLATION_STILL as usize].map_rgb = [0.42, 0.56, 0.64];
    t[BLOCK_FOOD_OVEN as usize].map_rgb = [0.62, 0.44, 0.30];
    t[BLOCK_FORCE_FIELD_EMITTER as usize].map_rgb = [0.30, 0.82, 0.96];
    t[BLOCK_LIGHTNING_ROD as usize].map_rgb = [0.82, 0.66, 0.32];
    t[BLOCK_HEALING_CRYSTAL as usize].map_rgb = [0.96, 0.46, 0.78];
    let metal_ores = [
        BLOCK_IRON_ORE,
        BLOCK_COPPER_ORE,
        BLOCK_GOLD_ORE,
        BLOCK_ZINC_ORE,
        BLOCK_TIN_ORE,
        BLOCK_SILVER_ORE,
        BLOCK_LEAD_ORE,
        BLOCK_ALUMINUM_ORE,
        BLOCK_AETHERIUM_ORE,
    ];
    let mut k = 0;
    while k < metal_ores.len() {
        t[metal_ores[k] as usize].map_rgb = [0.54, 0.58, 0.64];
        k += 1;
    }
    t[BLOCK_CRUDE_OIL as usize].map_rgb = [0.12, 0.11, 0.16];
    let mut id = BLOCK_CRUDE_OIL_FLOW_BASE as usize;
    while id <= BLOCK_CRUDE_OIL_FLOW_MAX as usize {
        t[id].map_rgb = [0.12, 0.11, 0.16];
        id += 1;
    }
    t[BLOCK_TAR_SHALE as usize].map_rgb = [0.24, 0.24, 0.28];
    t[BLOCK_LAVA as usize].map_rgb = [0.98, 0.36, 0.08];
    let mut id = BLOCK_LAVA_FLOW_BASE as usize;
    while id <= BLOCK_LAVA_FLOW_MAX as usize {
        t[id].map_rgb = [0.98, 0.36, 0.08];
        id += 1;
    }

    t
}

/// Compile-time lookup table storing every built-in block's properties in `.rodata`.
pub const BLOCK_DEFS: [BlockDef; MAX_BUILTIN_BLOCK_ID] = build_block_defs();

/// First dynamic block ID allocated for data-driven mod blocks from `blocks.json`.
pub const MOD_BLOCK_ID_START: u16 = 256;
/// Maximum dynamic block ID allocated for data-driven mod blocks (exclusive of inline RGB555).
pub const MOD_BLOCK_ID_MAX: u16 = 1023;

/// Metadata record for a runtime-registered custom mod block from `blocks.json`.
#[derive(Debug, Clone)]
pub struct ModBlockMeta {
    pub id: String,
    pub name: String,
    pub def: BlockDef,
    pub drop_item_id: Option<String>,
}

#[derive(Default)]
struct ModBlockRegistry {
    by_id: std::collections::HashMap<String, u16>,
    slots: Vec<ModBlockMeta>,
}

static MOD_BLOCK_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static MOD_BLOCKS: std::sync::OnceLock<std::sync::RwLock<ModBlockRegistry>> =
    std::sync::OnceLock::new();

#[inline]
fn mod_blocks_lock() -> &'static std::sync::RwLock<ModBlockRegistry> {
    MOD_BLOCKS.get_or_init(|| std::sync::RwLock::new(ModBlockRegistry::default()))
}

/// Resolves a built-in texture layer key (numeric `"1".."128"` or snake_case name, with optional
/// `"aetherwork:"` prefix) to its atlas layer index (`1..=128`).
pub fn resolve_builtin_texture_key(key: &str) -> Option<u16> {
    let trimmed = key.trim();
    if let Ok(num) = trimmed.parse::<u16>() {
        if (1..=128).contains(&num) {
            return Some(num);
        }
    }
    let norm = trimmed.to_ascii_lowercase();
    let stem = norm.strip_prefix("aetherwork:").unwrap_or(&norm);
    let layer = match stem {
        "storm_slate" => 1,
        "rich_loam" => 2,
        "meadow_turf" => 3,
        "brass_casing" => 4,
        "copper_coil" => 5,
        "aether_glass" => 6,
        "water" => 7,
        "sun_wheat" => 8,
        "player_avatar" => 9,
        "force_field" => 10,
        "wild_kin" => 11,
        "tornado_funnel" => 12,
        "machinery" => 13,
        "kin_crest" => 14,
        "crop_sprout" => 15,
        "timber_log" => 16,
        "leaf_foliage" => 17,
        "snow_layer" => 18,
        "snow_drift" => 19,
        "desert_sand" => 20,
        "tropical_turf" => 21,
        "permafrost_turf" => 22,
        "timber_plank" => 23,
        "water_flow" => 24,
        "river_water" => 31,
        "cavern_moss" => 32,
        "aether_crystal" => 33,
        "river_gravel" => 34,
        "cactus" => 35,
        "bamboo_culm" => 36,
        "cherry_leaves" => 37,
        "redwood_bark" => 38,
        "red_sand" => 39,
        "volcanic_basalt" => 40,
        "mud_peat" => 41,
        "lavender_turf" => 42,
        "pine_leaves" => 43,
        "maple_leaves" => 44,
        "aether_torch" => 60,
        "brass_lantern" => 61,
        "copper_ore" => 62,
        "zinc_ore" => 63,
        "coal_seam" => 64,
        "iron_ore" => 65,
        "gold_ore" => 66,
        "aetherium_ore" => 67,
        "storm_reed" => 68,
        "frost_berry_bush" => 69,
        "workbench" => 70,
        "millstone" => 71,
        "loom" => 72,
        "mixer_vat" => 73,
        "arc_furnace" => 74,
        "ice" => 75,
        "timber_sapling" => 76,
        "cherry_sapling" => 77,
        "pine_sapling" => 78,
        "maple_sapling" => 79,
        "redwood_sapling" => 80,
        "aetherbloom" => 81,
        "sunblossom" => 82,
        "meadow_grass" => 83,
        "forest_fern" => 84,
        "crimson_rose" => 85,
        "lavender_sprig" => 86,
        "meadow_shrub" => 87,
        "desert_sage" => 88,
        "prickly_pear" => 89,
        "lumina_mushroom" => 90,
        "crimson_toadstool" => 91,
        "flame_hibiscus" => 92,
        "dripstone" => 93,
        "dripstone_spire" => 94,
        "magma_crust" => 95,
        "mycelium_turf" => 96,
        "glow_vine" => 97,
        "amber_resin" => 98,
        "salt_crystal" => 99,
        "obsidian_glass" => 100,
        "glow_lichen" => 101,
        "carved_sandstone" => 102,
        "sulfur_crust" => 103,
        "tin_ore" => 104,
        "silver_ore" => 105,
        "lead_ore" => 106,
        "aluminum_ore" => 107,
        "refractory_brick" => 108,
        "crucible_core" => 109,
        "crude_oil" => 110,
        "tar_shale" => 111,
        "lava" => 112,
        "kelp_frond" => 113,
        "seagrass_tuft" => 114,
        "prism_coral" => 115,
        "abyssal_anemone" => 116,
        "lotus_pad" => 117,
        "thermal_vent" => 118,
        "mantletite" => 119,
        "aether_crystal_spire" => 120,
        "aether_crystal_cluster" => 121,
        "solar_aether_crystal" => 122,
        "void_aether_crystal" => 123,
        "ferrocrete" => 124,
        "precursor_alloy" => 125,
        "arcology_glass" => 126,
        "surge_conduit" => 127,
        "precursor_paving" => 128,
        _ => return None,
    };
    Some(layer)
}

/// Registers (or updates) a data-driven block from `blocks.json`, returning its numeric block ID.
///
/// Built-in IDs matched via [`crate::inventory::block_id_for_item`] keep their built-in slot so
/// base pack metadata entries never allocate duplicate mod block IDs.
pub fn register_mod_block(spec: &content_loader::BlockDefPack) -> u16 {
    if let Some(builtin) = crate::inventory::block_id_for_item(&spec.id) {
        return builtin;
    }
    let is_opaque = spec.opaque && !spec.translucent && !spec.custom_model;
    let mut flags = 0u32;
    if spec.solid {
        flags |= BFLAG_COLLIDABLE;
    }
    if is_opaque {
        flags |= BFLAG_OPAQUE;
    }
    if spec.translucent {
        flags |= BFLAG_TRANSLUCENT_SOLID;
    }
    if spec.custom_model {
        flags |= BFLAG_CUSTOM_FIXTURE;
    }
    let preferred_tool = match spec
        .preferred_tool
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("pickaxe") => BTOOL_PICKAXE,
        Some("axe") => BTOOL_AXE,
        _ => BTOOL_NONE,
    };
    let hardness_secs = if spec.hardness.is_finite() && spec.hardness >= 0.0 {
        spec.hardness
    } else {
        1.25
    };
    let tex_layer = spec
        .texture
        .as_deref()
        .and_then(resolve_builtin_texture_key)
        .unwrap_or_else(|| {
            if let Some(sw) = spec.swatch_rgba {
                pack_rgb555_u16(
                    (sw[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (sw[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (sw[2].clamp(0.0, 1.0) * 255.0) as u8,
                )
            } else {
                4
            }
        });
    let map_rgb = spec
        .swatch_rgba
        .map(|sw| {
            [
                sw[0].clamp(0.0, 1.0),
                sw[1].clamp(0.0, 1.0),
                sw[2].clamp(0.0, 1.0),
            ]
        })
        .unwrap_or([0.55, 0.52, 0.48]);
    let def = BlockDef {
        flags,
        light_emission: spec.light_emission.min(15),
        light_attenuation: if is_opaque { 15 } else { 1 },
        pickaxe_tier: spec.pickaxe_tier.min(4),
        preferred_tool,
        hardness_secs,
        tex_layer,
        map_rgb,
    };
    let meta = ModBlockMeta {
        id: spec.id.clone(),
        name: spec.name.clone(),
        def,
        drop_item_id: spec.drop_item_id.clone(),
    };
    let Ok(mut reg) = mod_blocks_lock().write() else {
        return BLOCK_STORM_SLATE;
    };
    if let Some(&existing_id) = reg.by_id.get(&spec.id) {
        let slot = (existing_id - MOD_BLOCK_ID_START) as usize;
        if let Some(entry) = reg.slots.get_mut(slot) {
            *entry = meta;
        }
        return existing_id;
    }
    let max_slots = (MOD_BLOCK_ID_MAX - MOD_BLOCK_ID_START + 1) as usize;
    if reg.slots.len() >= max_slots {
        return BLOCK_STORM_SLATE;
    }
    let new_id = MOD_BLOCK_ID_START + reg.slots.len() as u16;
    reg.slots.push(meta);
    reg.by_id.insert(spec.id.clone(), new_id);
    MOD_BLOCK_COUNT.store(reg.slots.len(), std::sync::atomic::Ordering::Release);
    new_id
}

/// Looks up the dynamic block ID allocated for a namespaced mod block `id`.
#[inline]
pub fn mod_block_id_by_name(id: &str) -> Option<u16> {
    if MOD_BLOCK_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    mod_blocks_lock()
        .read()
        .ok()
        .and_then(|reg| reg.by_id.get(id).copied())
}

/// Returns a cloned [`ModBlockMeta`] for a registered mod block ID in `MOD_BLOCK_ID_START..=MOD_BLOCK_ID_MAX`.
#[inline]
pub fn mod_block_meta(id: u16) -> Option<ModBlockMeta> {
    if !(MOD_BLOCK_ID_START..=MOD_BLOCK_ID_MAX).contains(&id)
        || MOD_BLOCK_COUNT.load(std::sync::atomic::Ordering::Acquire) == 0
    {
        return None;
    }
    let slot = (id - MOD_BLOCK_ID_START) as usize;
    mod_blocks_lock()
        .read()
        .ok()
        .and_then(|reg| reg.slots.get(slot).cloned())
}

/// Returns the [`BlockDef`] for `id` in O(1), checking [`BLOCK_DEFS`] lock-free for built-in IDs
/// and the mod block registry for registered IDs in `MOD_BLOCK_ID_START..=MOD_BLOCK_ID_MAX`.
#[inline(always)]
pub fn block_def(id: u16) -> BlockDef {
    let idx = id as usize;
    if idx < MAX_BUILTIN_BLOCK_ID {
        return BLOCK_DEFS[idx];
    }
    if (MOD_BLOCK_ID_START..=MOD_BLOCK_ID_MAX).contains(&id)
        && MOD_BLOCK_COUNT.load(std::sync::atomic::Ordering::Acquire) > 0
    {
        let slot = (id - MOD_BLOCK_ID_START) as usize;
        if let Ok(reg) = mod_blocks_lock().read() {
            if let Some(meta) = reg.slots.get(slot) {
                return meta.def;
            }
        }
    }
    DEFAULT_BLOCK_DEF
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_defs_preserve_core_invariants_and_texture_bounds() {
        for id in 0..MAX_BUILTIN_BLOCK_ID as u16 {
            let def = block_def(id);
            if def.has(BFLAG_KINETIC) {
                assert!(
                    def.has(BFLAG_CUSTOM_FIXTURE),
                    "kinetic {id} must be custom fixture"
                );
                assert!(!def.has(BFLAG_OPAQUE), "kinetic {id} must not be opaque");
                assert_eq!(def.light_attenuation, 1);
            }
            if def.has(BFLAG_PIPE) {
                assert!(def.has(BFLAG_FLUID_NET), "pipe {id} must be fluid network");
                assert!(
                    def.has(BFLAG_CUSTOM_FIXTURE),
                    "pipe {id} must be custom fixture"
                );
            }
            if crate::fluids::is_fluid_block(id) {
                assert!(
                    !def.has(BFLAG_COLLIDABLE),
                    "fluid {id} must not be collidable"
                );
                assert!(!def.has(BFLAG_OPAQUE), "fluid {id} must not be opaque");
            }
            if def.has(BFLAG_SUBMERGED_AQUATIC) {
                assert!(
                    !def.has(BFLAG_COLLIDABLE),
                    "submerged aquatic {id} must not be collidable"
                );
                assert!(
                    !def.has(BFLAG_OPAQUE),
                    "submerged aquatic {id} must not be opaque"
                );
                assert!(
                    def.has(BFLAG_CUSTOM_FIXTURE),
                    "submerged aquatic {id} must be custom fixture"
                );
            }
            let is_assigned = def.tex_layer < 129 || (def.tex_layer & 0x8000) != 0;
            if !def.has(BFLAG_CUSTOM_FIXTURE) && def.has(BFLAG_OPAQUE) && id >= 124 {
                assert!(
                    is_assigned,
                    "opaque solid block {id} has unmapped tex_layer {}",
                    def.tex_layer
                );
            }
        }
        assert_eq!(block_def(BLOCK_REFRACTORY_BRICK).tex_layer, 108);
        assert_eq!(block_def(BLOCK_CRUCIBLE_CORE).tex_layer, 109);
        assert_eq!(block_def(BLOCK_CRUDE_OIL).tex_layer, 110);
        assert_eq!(block_def(BLOCK_TAR_SHALE).tex_layer, 111);
        assert_eq!(block_def(BLOCK_LAVA).tex_layer, 112);
        assert_eq!(block_def(BLOCK_KELP_FROND).tex_layer, 113);
        assert_eq!(block_def(BLOCK_SEAGRASS_TUFT).tex_layer, 114);
        assert_eq!(block_def(BLOCK_PRISM_CORAL).tex_layer, 115);
        assert_eq!(block_def(BLOCK_ABYSSAL_ANEMONE).tex_layer, 116);
        assert_eq!(block_def(BLOCK_LOTUS_PAD).tex_layer, 117);
        assert_eq!(block_def(BLOCK_THERMAL_VENT).tex_layer, 118);
        assert_eq!(block_def(BLOCK_MANTLETITE).tex_layer, 119);
        assert!(block_def(BLOCK_MANTLETITE).has(BFLAG_UNBREAKABLE));
        assert!(block_def(BLOCK_MANTLETITE).hardness_secs.is_infinite());
        assert_eq!(block_def(BLOCK_AETHER_CRYSTAL_SPIRE).tex_layer, 120);
        assert!(block_def(BLOCK_AETHER_CRYSTAL_SPIRE).has(BFLAG_CUSTOM_FIXTURE));
        assert_eq!(block_def(BLOCK_AETHER_CRYSTAL_CLUSTER).tex_layer, 121);
        assert!(block_def(BLOCK_AETHER_CRYSTAL_CLUSTER).has(BFLAG_CUSTOM_FIXTURE));
        assert_eq!(block_def(BLOCK_SOLAR_AETHER_CRYSTAL).tex_layer, 122);
        assert!(block_def(BLOCK_SOLAR_AETHER_CRYSTAL).has(BFLAG_TRANSLUCENT_SOLID));
        assert_eq!(block_def(BLOCK_VOID_AETHER_CRYSTAL).tex_layer, 123);
        assert!(block_def(BLOCK_VOID_AETHER_CRYSTAL).has(BFLAG_TRANSLUCENT_SOLID));
        assert_eq!(block_def(BLOCK_FERROCRETE).tex_layer, 124);
        assert_eq!(block_def(BLOCK_PRECURSOR_ALLOY).tex_layer, 125);
        assert_eq!(block_def(BLOCK_ARCOLOGY_GLASS).tex_layer, 126);
        assert!(block_def(BLOCK_ARCOLOGY_GLASS).has(BFLAG_TRANSLUCENT_SOLID));
        assert_eq!(block_def(BLOCK_SURGE_CONDUIT).tex_layer, 127);
        assert_eq!(block_def(BLOCK_SURGE_CONDUIT).light_emission, 8);
        assert_eq!(block_def(BLOCK_PRECURSOR_PAVING).tex_layer, 128);
        assert_eq!(block_def(BLOCK_CRUDE_OIL_FLOW_MAX).tex_layer, 110);
        assert_eq!(block_def(BLOCK_LAVA_FLOW_MAX).tex_layer, 112);
        assert_eq!(block_def(999).flags, DEFAULT_BLOCK_DEF.flags);
    }
}
