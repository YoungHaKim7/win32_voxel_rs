#![allow(clippy::needless_range_loop)]

//! Hybrid subterranean cave network carving, hydrologically grounded underground rivers, and 36-biome decoration.
//!
//! Cave generation runs per [`VoxelChunk`] via `carve_chunk_caves_with_climates_and_rivers`
//! (with fluid contacts later sanitized by `sanitize_chunk_fluids` in chunk assembly):
//! 1. **Hybrid 3D domain-warped carving**: Evaluates a coarse `5×5×5` stride-4 lattice per
//!    `16×16×16` [`ChunkSection`] (reusing the `gy = 4` plane across consecutive vertical sections)
//!    and trilinearly interpolates inside active `4×4×4` cells. Combines three `CaveArchetype`
//!    regions (`Spaghetti`, `Cheese`, `Ravine`) with 3-tier vertical depth progression (shallow,
//!    mid, deep), 3D domain warping, 2-tier 2D ridged ravines, 2D Voronoi cavern pillars, regional
//!    karst aquifer sills, and ceiling-scaled 3D Perlin worms. Full-crust carving runs
//!    continuously for `world_ceiling <= 4_500` (with 6 broad strata, fluid-range carving, and
//!    `25%` abyssal shafts above `4_500`).
//! 2. **Integrated underground rivers, aqueduct ribbons & caverns**: Generates region-cached
//!    (`128×128`) spring/magma-vent-fed `SubterraneanRiver` chains flowing strictly downhill with
//!    continuous waterfall/lavafall cascades into receiving basins, aquifers, magma tables, or
//!    terminal sumps; surreal cavern-weaving water & lava aqueduct ribbons (with glowing lips and
//!    spillover plunge pools); and multi-stratum open-shoreline water lakes, magma chambers, and
//!    crude oil tar-shale caverns with cross-chunk-safe bank guards and
//!    `BLOCK_OBSIDIAN_GLASS` / `BLOCK_MAGMA_CRUST` clash buffers.
//! 3. **Post-carving subterranean biomes, surreal landmarks & Precursor vaults**: Inspects only
//!    `Dense` sections containing carved cavities, samples [`CaveBiome`] across 36 underground
//!    biomes on a `4×4×4` lattice, freezes aquifers in glacial caves, applies cohesive geological
//!    wall strata and arched stone ribs, stamps deep surreal landmarks (Suspended Geode Moons,
//!    Slanted Alien Monolith Fields, Thermal Prism Crossings) and Precursor subterranean vaults
//!    (Precursor Metro Vaults & Kin Genesis Chambers), and places signature floors, ceilings,
//!    hanging vines, and stalactites/stalagmites.
//!
//! Surface invariants: starter courtyard (`r < 48 m`, `wy > surf - 20`), ocean seafloors
//! (`surf < sea_level`, `wy >= surf - 6`), and active river channels (`wy >= surf - 4`) are
//! protected from sinkholes, while [`starter_grotto_coords`] guarantees one scenic surface cave mouth.

use crate::waterways::RiverSegment;
use crate::world::{
    sea_level_for_ceiling, ChunkSection, VoxelChunk, BLOCK_AETHERIUM_ORE, BLOCK_AETHER_CRYSTAL,
    BLOCK_AETHER_CRYSTAL_CLUSTER, BLOCK_AETHER_CRYSTAL_SPIRE, BLOCK_AETHER_GLASS, BLOCK_AIR,
    BLOCK_ALUMINUM_ORE, BLOCK_AMBER_RESIN, BLOCK_ARCOLOGY_GLASS, BLOCK_BAMBOO, BLOCK_BRASS_CASING,
    BLOCK_CAVERN_MOSS, BLOCK_COAL_SEAM, BLOCK_COPPER_COIL, BLOCK_COPPER_ORE, BLOCK_CRUDE_OIL,
    BLOCK_DESERT_SAGE, BLOCK_DESERT_SAND, BLOCK_DRIFT_ROOT, BLOCK_DRIPSTONE, BLOCK_FERROCRETE,
    BLOCK_FOREST_FERN, BLOCK_FROST_BERRY_BUSH, BLOCK_GLOW_LICHEN, BLOCK_GLOW_MUSHROOM,
    BLOCK_GLOW_VINE, BLOCK_GOLD_ORE, BLOCK_ICE, BLOCK_IRON_ORE, BLOCK_LAVA, BLOCK_LAVA_FLOW_BASE,
    BLOCK_LAVENDER_TURF, BLOCK_LEAD_ORE, BLOCK_MAGMA_CRUST, BLOCK_MUD_PEAT, BLOCK_MYCELIUM_TURF,
    BLOCK_OBSIDIAN_GLASS, BLOCK_PERMAFROST_TURF, BLOCK_PRECURSOR_ALLOY, BLOCK_PRECURSOR_PAVING,
    BLOCK_PRICKLY_PEAR, BLOCK_REDWOOD_LOG, BLOCK_RED_SAND, BLOCK_RED_TOADSTOOL, BLOCK_RICH_LOAM,
    BLOCK_RIVER_GRAVEL, BLOCK_RIVER_WATER, BLOCK_SALT_CRYSTAL, BLOCK_SANDSTONE_CARVED,
    BLOCK_SILVER_ORE, BLOCK_SKY_BLOSSOM_VINE, BLOCK_SNOW_DRIFT, BLOCK_SOLAR_AETHER_CRYSTAL,
    BLOCK_STALACTITE, BLOCK_STORM_REED, BLOCK_STORM_SLATE, BLOCK_SULFUR_CRUST, BLOCK_SURGE_CONDUIT,
    BLOCK_TALL_GRASS, BLOCK_TAR_SHALE, BLOCK_TIMBER_LOG, BLOCK_TIN_ORE, BLOCK_VOID_AETHER_CRYSTAL,
    BLOCK_VOLCANIC_BASALT, BLOCK_WATER, BLOCK_WATER_FLOW_BASE, BLOCK_WILDFLOWER_AETHER,
    BLOCK_WILD_SHRUB, BLOCK_ZINC_ORE, CHUNK_SIZE_X, CHUNK_SIZE_Y, CHUNK_SIZE_Z,
    DEFAULT_WORLD_CEILING, SECTION_SIZE_Y,
};
use content_loader::BiomeClimate;
use serde::{Deserialize, Serialize};

/// Default aquifer water table elevation (in blocks) for the standard 2k world ceiling.
pub const AQUIFER_WATER_Y: i32 = 220;

/// Subterranean biome classification controlling cave temperature, humidity, and signature blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaveBiome {
    // Upper & Temperate Subterranean Biomes (6)
    StormSlateCavern,
    LushMossGrotto,
    DripstoneKarst,
    RootboundHollow,
    FloodedLimestoneVault,
    AmberFossilCavern,
    // Fungal & Bioluminescent Biomes (4)
    FungalHollow,
    LuminaSporeGarden,
    PeatBogCavern,
    SunkenCoralGrotto,
    // Arid, Canyon & Mineral Biomes (5)
    SandstoneCatacomb,
    RedMesaCanyon,
    HaliteSaltCavern,
    CopperVeinedMine,
    QuartzChalkGrotto,
    // Cold & Glacial Biomes (3)
    GlacialIceCave,
    PermafrostCrypt,
    CrystalFrostVault,
    // Volcanic, Geothermal & Abyssal Biomes (6)
    MagmaVent,
    SulfurFumarole,
    ObsidianAbyss,
    BasaltColumnHall,
    CrystalGeode,
    AetherRiftSanctum,
    // Ancient, Mineral, Geothermal & Clockwork-Frontier Biomes (6)
    PetrifiedRootVault,
    GildedPyriteSeam,
    GeothermalTerrace,
    SunkenClockworkCistern,
    BitumenTarHollow,
    BioluminescentCanopy,
    // Signature Surreal Subterranean Biomes (4)
    AetherRootUndercroft,
    PrismSaltMirrorVault,
    FulguriteGlassRift,
    BrassVeinFoundryCavern,
    // Precursor Post-Surge Subterranean Biomes (2)
    BuriedTransitConcourse,
    SurgeContainmentUndercroft,
}

/// Static metadata record describing a subterranean [`CaveBiome`].
#[derive(Debug, Clone, Copy)]
pub struct CaveBiomeDef {
    pub id: &'static str,
    pub name: &'static str,
    pub temperature_c: f32,
    pub humidity: f32,
}

/// Complete declarative table of all 36 subterranean cave biomes indexed by `CaveBiome as usize`.
pub const CAVE_BIOME_DEFS: [CaveBiomeDef; 36] = [
    CaveBiomeDef {
        id: "aetherwork:storm_slate_cavern",
        name: "Storm-Slate Cavern",
        temperature_c: 11.0,
        humidity: 0.45,
    },
    CaveBiomeDef {
        id: "aetherwork:lush_moss_grotto",
        name: "Lush Moss Grotto",
        temperature_c: 17.5,
        humidity: 0.88,
    },
    CaveBiomeDef {
        id: "aetherwork:dripstone_karst",
        name: "Dripstone Karst",
        temperature_c: 14.5,
        humidity: 0.30,
    },
    CaveBiomeDef {
        id: "aetherwork:rootbound_hollow",
        name: "Rootbound Hollow",
        temperature_c: 13.0,
        humidity: 0.62,
    },
    CaveBiomeDef {
        id: "aetherwork:flooded_limestone_vault",
        name: "Flooded Limestone Vault",
        temperature_c: 15.0,
        humidity: 0.92,
    },
    CaveBiomeDef {
        id: "aetherwork:amber_fossil_cavern",
        name: "Amber Fossil Cavern",
        temperature_c: 16.0,
        humidity: 0.40,
    },
    CaveBiomeDef {
        id: "aetherwork:fungal_hollow",
        name: "Fungal Hollow",
        temperature_c: 13.5,
        humidity: 0.84,
    },
    CaveBiomeDef {
        id: "aetherwork:lumina_spore_garden",
        name: "Lumina Spore Garden",
        temperature_c: 15.5,
        humidity: 0.90,
    },
    CaveBiomeDef {
        id: "aetherwork:peat_bog_cavern",
        name: "Peat Bog Cavern",
        temperature_c: 12.0,
        humidity: 0.94,
    },
    CaveBiomeDef {
        id: "aetherwork:sunken_coral_grotto",
        name: "Sunken Coral Grotto",
        temperature_c: 19.0,
        humidity: 0.96,
    },
    CaveBiomeDef {
        id: "aetherwork:sandstone_catacomb",
        name: "Sandstone Catacomb",
        temperature_c: 23.0,
        humidity: 0.16,
    },
    CaveBiomeDef {
        id: "aetherwork:red_mesa_canyon",
        name: "Red Mesa Canyon",
        temperature_c: 25.0,
        humidity: 0.14,
    },
    CaveBiomeDef {
        id: "aetherwork:halite_salt_cavern",
        name: "Halite Salt Cavern",
        temperature_c: 12.5,
        humidity: 0.18,
    },
    CaveBiomeDef {
        id: "aetherwork:copper_veined_mine",
        name: "Copper-Veined Lode",
        temperature_c: 13.5,
        humidity: 0.34,
    },
    CaveBiomeDef {
        id: "aetherwork:quartz_chalk_grotto",
        name: "Chalk & Gravel Grotto",
        temperature_c: 11.5,
        humidity: 0.36,
    },
    CaveBiomeDef {
        id: "aetherwork:glacial_ice_cave",
        name: "Glacial Ice Cave",
        temperature_c: -7.0,
        humidity: 0.55,
    },
    CaveBiomeDef {
        id: "aetherwork:permafrost_crypt",
        name: "Permafrost Crypt",
        temperature_c: -4.0,
        humidity: 0.38,
    },
    CaveBiomeDef {
        id: "aetherwork:crystal_frost_vault",
        name: "Crystal Frost Vault",
        temperature_c: -9.0,
        humidity: 0.42,
    },
    CaveBiomeDef {
        id: "aetherwork:magma_vent",
        name: "Volcanic Magma Vent",
        temperature_c: 46.0,
        humidity: 0.12,
    },
    CaveBiomeDef {
        id: "aetherwork:sulfur_fumarole",
        name: "Sulfur Fumarole",
        temperature_c: 52.0,
        humidity: 0.24,
    },
    CaveBiomeDef {
        id: "aetherwork:obsidian_abyss",
        name: "Obsidian Abyss",
        temperature_c: 38.0,
        humidity: 0.10,
    },
    CaveBiomeDef {
        id: "aetherwork:basalt_column_hall",
        name: "Basalt Column Hall",
        temperature_c: 34.0,
        humidity: 0.18,
    },
    CaveBiomeDef {
        id: "aetherwork:crystal_geode",
        name: "Aether Crystal Geode",
        temperature_c: 12.0,
        humidity: 0.35,
    },
    CaveBiomeDef {
        id: "aetherwork:aether_rift_sanctum",
        name: "Aether Rift Sanctum",
        temperature_c: 18.0,
        humidity: 0.52,
    },
    CaveBiomeDef {
        id: "aetherwork:petrified_root_vault",
        name: "Petrified Root Vault",
        temperature_c: 13.5,
        humidity: 0.58,
    },
    CaveBiomeDef {
        id: "aetherwork:gilded_pyrite_seam",
        name: "Gilded Pyrite Seam",
        temperature_c: 17.0,
        humidity: 0.26,
    },
    CaveBiomeDef {
        id: "aetherwork:geothermal_terrace",
        name: "Geothermal Hot-Springs",
        temperature_c: 36.0,
        humidity: 0.86,
    },
    CaveBiomeDef {
        id: "aetherwork:sunken_clockwork_cistern",
        name: "Sunken Clockwork Cistern",
        temperature_c: 14.0,
        humidity: 0.74,
    },
    CaveBiomeDef {
        id: "aetherwork:bitumen_tar_hollow",
        name: "Bitumen Tar Hollow",
        temperature_c: 20.5,
        humidity: 0.34,
    },
    CaveBiomeDef {
        id: "aetherwork:bioluminescent_canopy",
        name: "Bioluminescent Canopy",
        temperature_c: 16.5,
        humidity: 0.94,
    },
    CaveBiomeDef {
        id: "aetherwork:aether_root_undercroft",
        name: "Aether-Root Undercroft",
        temperature_c: 14.5,
        humidity: 0.78,
    },
    CaveBiomeDef {
        id: "aetherwork:prism_salt_mirror_vault",
        name: "Prism-Salt Mirror Vault",
        temperature_c: 13.0,
        humidity: 0.46,
    },
    CaveBiomeDef {
        id: "aetherwork:fulgurite_glass_rift",
        name: "Fulgurite Glass Rift",
        temperature_c: 31.0,
        humidity: 0.14,
    },
    CaveBiomeDef {
        id: "aetherwork:brass_vein_foundry_cavern",
        name: "Brass-Vein Foundry Cavern",
        temperature_c: 29.0,
        humidity: 0.24,
    },
    CaveBiomeDef {
        id: "aetherwork:buried_transit_concourse",
        name: "Buried Transit Concourse",
        temperature_c: 13.5,
        humidity: 0.58,
    },
    CaveBiomeDef {
        id: "aetherwork:surge_containment_undercroft",
        name: "Surge Containment Undercroft",
        temperature_c: 21.0,
        humidity: 0.42,
    },
];

/// Well-spaced 5D Voronoi centroids `(temp, humid, geology, exotic, pref_depth)` for all 36 cave biomes.
const CAVE_BIOME_CENTROIDS: [(f32, f32, f32, f32, f32); 36] = [
    (0.48, 0.48, 0.50, 0.18, 0.40), // StormSlateCavern
    (0.56, 0.82, 0.48, 0.25, 0.28), // LushMossGrotto
    (0.50, 0.26, 0.52, 0.22, 0.35), // DripstoneKarst
    (0.46, 0.64, 0.72, 0.24, 0.18), // RootboundHollow
    (0.52, 0.88, 0.22, 0.28, 0.55), // FloodedLimestoneVault
    (0.62, 0.38, 0.22, 0.36, 0.34), // AmberFossilCavern
    (0.40, 0.78, 0.46, 0.30, 0.42), // FungalHollow
    (0.46, 0.86, 0.76, 0.72, 0.50), // LuminaSporeGarden
    (0.36, 0.90, 0.18, 0.22, 0.36), // PeatBogCavern
    (0.66, 0.92, 0.80, 0.52, 0.52), // SunkenCoralGrotto
    (0.70, 0.14, 0.26, 0.22, 0.26), // SandstoneCatacomb
    (0.78, 0.12, 0.76, 0.28, 0.24), // RedMesaCanyon
    (0.42, 0.14, 0.82, 0.38, 0.48), // HaliteSaltCavern
    (0.46, 0.30, 0.54, 0.58, 0.46), // CopperVeinedMine
    (0.38, 0.22, 0.20, 0.44, 0.38), // QuartzChalkGrotto
    (0.14, 0.74, 0.48, 0.26, 0.30), // GlacialIceCave
    (0.16, 0.28, 0.32, 0.24, 0.32), // PermafrostCrypt
    (0.14, 0.52, 0.72, 0.82, 0.48), // CrystalFrostVault
    (0.90, 0.18, 0.54, 0.32, 0.82), // MagmaVent
    (0.92, 0.36, 0.84, 0.44, 0.76), // SulfurFumarole
    (0.86, 0.14, 0.16, 0.50, 0.90), // ObsidianAbyss
    (0.80, 0.26, 0.38, 0.26, 0.68), // BasaltColumnHall
    (0.48, 0.36, 0.58, 0.90, 0.58), // CrystalGeode
    (0.58, 0.56, 0.78, 0.94, 0.84), // AetherRiftSanctum
    (0.44, 0.60, 0.86, 0.52, 0.22), // PetrifiedRootVault
    (0.56, 0.22, 0.74, 0.76, 0.52), // GildedPyriteSeam
    (0.82, 0.82, 0.42, 0.58, 0.62), // GeothermalTerrace
    (0.48, 0.76, 0.22, 0.84, 0.54), // SunkenClockworkCistern
    (0.68, 0.34, 0.16, 0.60, 0.60), // BitumenTarHollow
    (0.58, 0.90, 0.54, 0.88, 0.44), // BioluminescentCanopy
    (0.52, 0.78, 0.88, 0.80, 0.24), // AetherRootUndercroft
    (0.34, 0.44, 0.88, 0.84, 0.56), // PrismSaltMirrorVault
    (0.84, 0.12, 0.72, 0.86, 0.66), // FulguriteGlassRift
    (0.76, 0.26, 0.42, 0.88, 0.74), // BrassVeinFoundryCavern
    (0.48, 0.56, 0.66, 0.78, 0.36), // BuriedTransitConcourse
    (0.64, 0.42, 0.84, 0.92, 0.72), // SurgeContainmentUndercroft
];

impl CaveBiome {
    /// Complete list of all 36 subterranean [`CaveBiome`] variants.
    pub const ALL: [CaveBiome; 36] = [
        CaveBiome::StormSlateCavern,
        CaveBiome::LushMossGrotto,
        CaveBiome::DripstoneKarst,
        CaveBiome::RootboundHollow,
        CaveBiome::FloodedLimestoneVault,
        CaveBiome::AmberFossilCavern,
        CaveBiome::FungalHollow,
        CaveBiome::LuminaSporeGarden,
        CaveBiome::PeatBogCavern,
        CaveBiome::SunkenCoralGrotto,
        CaveBiome::SandstoneCatacomb,
        CaveBiome::RedMesaCanyon,
        CaveBiome::HaliteSaltCavern,
        CaveBiome::CopperVeinedMine,
        CaveBiome::QuartzChalkGrotto,
        CaveBiome::GlacialIceCave,
        CaveBiome::PermafrostCrypt,
        CaveBiome::CrystalFrostVault,
        CaveBiome::MagmaVent,
        CaveBiome::SulfurFumarole,
        CaveBiome::ObsidianAbyss,
        CaveBiome::BasaltColumnHall,
        CaveBiome::CrystalGeode,
        CaveBiome::AetherRiftSanctum,
        CaveBiome::PetrifiedRootVault,
        CaveBiome::GildedPyriteSeam,
        CaveBiome::GeothermalTerrace,
        CaveBiome::SunkenClockworkCistern,
        CaveBiome::BitumenTarHollow,
        CaveBiome::BioluminescentCanopy,
        CaveBiome::AetherRootUndercroft,
        CaveBiome::PrismSaltMirrorVault,
        CaveBiome::FulguriteGlassRift,
        CaveBiome::BrassVeinFoundryCavern,
        CaveBiome::BuriedTransitConcourse,
        CaveBiome::SurgeContainmentUndercroft,
    ];

    /// Returns the static metadata definition for this cave biome.
    #[inline]
    pub const fn def(self) -> &'static CaveBiomeDef {
        &CAVE_BIOME_DEFS[self as usize]
    }

    /// Returns the namespaced string identifier (e.g. `"aetherwork:lush_moss_grotto"`).
    #[inline]
    pub const fn id(self) -> &'static str {
        self.def().id
    }

    /// Returns the human-readable display name for UI and diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        self.def().name
    }

    /// Returns the ambient cave temperature in `°C` (ranging from `-9.0 °C` in frost vaults to `52.0 °C` in sulfur fumaroles).
    #[inline]
    pub const fn temperature_c(self) -> f32 {
        self.def().temperature_c
    }

    /// Returns the normalized ambient cave humidity in `[0.0, 1.0]`.
    #[inline]
    pub const fn humidity(self) -> f32 {
        self.def().humidity
    }

    /// Resolves a cave biome from its namespaced ID (e.g. `"aetherwork:magma_vent"`).
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|b| b.id() == id)
    }
}

/// Contrast-stretches trilinear `value_noise_3d` out of its `[0.35, 0.65]` cluster back across `[0.0, 1.0]`.
#[inline]
fn stretch_noise_01(n: f32) -> f32 {
    smooth_f32(((n - 0.5) * 2.75 + 0.5).clamp(0.0, 1.0))
}

/// Deterministically samples one of 36 subterranean cave biomes at `(wx, wy, wz)` using
/// domain-warped, contrast-stretched 4D climate/geology/exotic noise plus preferred depth.
#[inline]
pub fn sample_cave_biome_at(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wy: i32,
    wz: i32,
    surface_y: i32,
    surface_climate: BiomeClimate,
) -> CaveBiome {
    let fx = wx as f32;
    let fy = wy as f32;
    let fz = wz as f32;
    let depth = (surface_y - wy).max(0);
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);

    // Gentle 3D domain warp (±12m) so biome borders curve organically through caverns.
    let warp_x =
        (value_noise_3d(world_seed ^ 0xCB10_8001, fx * 0.015, fy * 0.020, fz * 0.015) - 0.5) * 24.0;
    let warp_y = (value_noise_3d(
        world_seed ^ 0xCB10_8002,
        fx * 0.015 + 17.3,
        fy * 0.020,
        fz * 0.015,
    ) - 0.5)
        * 16.0;
    let warp_z = (value_noise_3d(
        world_seed ^ 0xCB10_8003,
        fx * 0.015,
        fy * 0.020 + 23.1,
        fz * 0.015,
    ) - 0.5)
        * 24.0;
    let bx = fx + warp_x;
    let by = fy + warp_y;
    let bz = fz + warp_z;

    // Coherent ~85m horizontal, ~52m vertical biome cells, contrast-stretched across [0, 1].
    let mut temp = stretch_noise_01(value_noise_3d(
        world_seed ^ 0xCB10_7E01,
        bx * 0.0118,
        by * 0.0190,
        bz * 0.0118,
    ));
    let mut humid = stretch_noise_01(value_noise_3d(
        world_seed ^ 0xCB10_4002,
        bx * 0.0122 + 31.7,
        by * 0.0195 - 13.3,
        bz * 0.0122 + 19.1,
    ));
    let geology = stretch_noise_01(value_noise_3d(
        world_seed ^ 0xCB10_6E04,
        bx * 0.0128 + 53.2,
        by * 0.0200 + 11.4,
        bz * 0.0128 - 27.8,
    ));
    let exotic = stretch_noise_01(value_noise_3d(
        world_seed ^ 0xCB10_AE03,
        bx * 0.0132 - 17.4,
        by * 0.0205 + 23.9,
        bz * 0.0132 + 7.6,
    ));

    // Gentle influence from surface climate in upper caves.
    let shallow_cap = (sea_level / 7).clamp(32, 160);
    if depth < shallow_cap {
        let surf_weight = (1.0 - (depth as f32) / (shallow_cap as f32)) * 0.14;
        match surface_climate {
            BiomeClimate::Snowy => temp -= surf_weight,
            BiomeClimate::Desert => {
                temp += surf_weight * 0.65;
                humid -= surf_weight * 0.75;
            }
            BiomeClimate::Tropical => {
                temp += surf_weight * 0.45;
                humid += surf_weight * 0.75;
            }
            BiomeClimate::Coastal => {
                humid += surf_weight * 0.45;
            }
            BiomeClimate::Temperate => {}
        }
    }

    // Proportional depth & geothermal gradient spanning all world ceilings.
    let depth_frac = (depth as f32 / (sea_level.max(120) as f32)).clamp(0.0, 1.0);
    temp += (depth_frac - 0.38).max(0.0) * 0.24;

    // Subtle aquifer humidity boost near subterranean water table.
    let aq_pad = (sea_level / 24).clamp(16, 40);
    if wy <= aquifer_y + aq_pad && wy >= aquifer_y - aq_pad / 2 {
        humid += 0.06;
    }

    let t = temp.clamp(0.0, 1.0);
    let h = humid.clamp(0.0, 1.0);
    let mut best_idx = 0usize;
    let mut best_dist = f32::INFINITY;
    for (idx, &(ct, ch, cg, ce, cd)) in CAVE_BIOME_CENTROIDS.iter().enumerate() {
        let dt = t - ct;
        let dh = h - ch;
        let dg = geology - cg;
        let de = exotic - ce;
        let dd = depth_frac - cd;
        let dist = dt * dt + dh * dh + dg * dg + de * de + 0.30 * dd * dd;
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    CaveBiome::ALL[best_idx]
}

/// Returns the subterranean aquifer water table Y-level for a given `world_ceiling`
/// (`sea_level * 22 / 100`, clamped to `[16, 440]`, or `0` for flat/zero-ceiling worlds).
#[inline]
pub fn aquifer_water_y_for_ceiling(world_ceiling: u32) -> i32 {
    if world_ceiling == 0 {
        0
    } else {
        (sea_level_for_ceiling(world_ceiling) * 22 / 100).clamp(16, 440)
    }
}

/// Returns the deep subterranean molten magma table Y-level
/// (`sea_level * 7 / 100`, clamped to `[8, 220]`, or `0` for flat/zero-ceiling worlds).
#[inline]
pub fn lava_table_y_for_ceiling(world_ceiling: u32) -> i32 {
    if world_ceiling == 0 {
        0
    } else {
        (sea_level_for_ceiling(world_ceiling) * 7 / 100).clamp(8, 220)
    }
}

/// Number of vertical subterranean river strata generated per `128×128` region for `world_ceiling`.
#[inline]
fn sub_river_slots_for_ceiling(world_ceiling: u32) -> i32 {
    if world_ceiling <= 600 {
        4
    } else if world_ceiling <= 2_500 {
        6
    } else if world_ceiling <= 5_000 {
        8
    } else {
        11
    }
}

/// Number of vertical surreal aqueduct ribbon strata generated per `128×128` region for `world_ceiling`.
#[inline]
fn sub_ribbon_slots_for_ceiling(world_ceiling: u32) -> i32 {
    if world_ceiling == 0 {
        0
    } else if world_ceiling <= 600 {
        3
    } else if world_ceiling <= 2_500 {
        5
    } else if world_ceiling <= 5_000 {
        8
    } else {
        12
    }
}

/// Number of vertical lake/magma-chamber basin slots per `64×64` cell for `world_ceiling`.
#[inline]
fn basin_slot_count(world_ceiling: u32) -> i32 {
    if world_ceiling <= 600 {
        2
    } else if world_ceiling <= 2_500 {
        3
    } else if world_ceiling <= 5_000 {
        5
    } else {
        7
    }
}

/// Number of region-scoped 3D Perlin worms generated per `128×128` region for `world_ceiling`.
#[inline]
fn worm_count_for_ceiling(world_ceiling: u32) -> i32 {
    if world_ceiling <= 600 {
        3
    } else if world_ceiling <= 2_500 {
        5
    } else if world_ceiling <= 5_000 {
        7
    } else {
        10
    }
}

/// Low-frequency 2D mask (`0.0..=1.0`) partitioning the deep crust into:
/// - `> 0.44`: flooded subterranean aquifer basins below `aquifer_y`
/// - `0.36..=0.44`: natural karst rock dike/sill separating flooded and dry basins below `aquifer_y + 2`
/// - `< 0.36`: dry deep cathedral basins extending down to `lava_table_y + 1`
#[inline]
fn sample_aquifer_basin_mask(world_seed: u64, wx: i32, wz: i32) -> f32 {
    value_noise_2d(
        world_seed ^ 0xA0F1_BA51,
        wx as f32 * 0.0055,
        wz as f32 * 0.0055,
    )
}

/// Returns the voxel placed inside a carved cave/worm cavity below the surface.
#[inline]
fn carved_cavern_fill(
    aquifer_mask: f32,
    wy: i32,
    surf: i32,
    _sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) -> u16 {
    if wy <= lava_table_y {
        BLOCK_LAVA
    } else if wy == lava_table_y + 1 && aquifer_mask > 0.44 && wy <= aquifer_y && wy <= surf - 8 {
        BLOCK_OBSIDIAN_GLASS
    } else if wy <= aquifer_y && aquifer_mask > 0.44 && wy <= surf - 8 {
        BLOCK_WATER
    } else {
        BLOCK_AIR
    }
}

/// Deterministic 3D integer lattice hash returning a uniform value in `[0.0, 1.0]`.
#[inline]
fn hash_3d(seed: u64, ix: i32, iy: i32, iz: i32) -> f32 {
    let mut h = seed
        ^ ((ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((iy as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        ^ ((iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Cubic Hermite smoothstep (`3t² - 2t³`) for 3D value noise interpolation.
#[inline]
fn smooth_f32(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Trilinear 3D value noise in `[0.0, 1.0]` at continuous coordinates `(x, y, z)`.
#[inline]
fn value_noise_3d(seed: u64, x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smooth_f32(x - (ix as f32));
    let fy = smooth_f32(y - (iy as f32));
    let fz = smooth_f32(z - (iz as f32));

    let c000 = hash_3d(seed, ix, iy, iz);
    let c100 = hash_3d(seed, ix + 1, iy, iz);
    let c010 = hash_3d(seed, ix, iy + 1, iz);
    let c110 = hash_3d(seed, ix + 1, iy + 1, iz);
    let c001 = hash_3d(seed, ix, iy, iz + 1);
    let c101 = hash_3d(seed, ix + 1, iy, iz + 1);
    let c011 = hash_3d(seed, ix, iy + 1, iz + 1);
    let c111 = hash_3d(seed, ix + 1, iy + 1, iz + 1);

    let x00 = c000 + (c100 - c000) * fx;
    let x10 = c010 + (c110 - c010) * fx;
    let x01 = c001 + (c101 - c001) * fx;
    let x11 = c011 + (c111 - c011) * fx;

    let y0 = x00 + (x10 - x00) * fy;
    let y1 = x01 + (x11 - x01) * fy;
    y0 + (y1 - y0) * fz
}

/// Dominant subterranean cave archetype chosen by low-frequency 3D control noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CaveArchetype {
    SpaghettiTunnels,
    CheeseCaverns,
    RavineChasm,
}

/// Bilinear 2D value noise in `[0.0, 1.0]` at continuous coordinates `(x, z)`.
#[inline]
fn value_noise_2d(seed: u64, x: f32, z: f32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smooth_f32(x - (ix as f32));
    let fz = smooth_f32(z - (iz as f32));

    let c00 = hash_3d(seed, ix, 0, iz);
    let c10 = hash_3d(seed, ix + 1, 0, iz);
    let c01 = hash_3d(seed, ix, 0, iz + 1);
    let c11 = hash_3d(seed, ix + 1, 0, iz + 1);

    let x0 = c00 + (c10 - c00) * fx;
    let x1 = c01 + (c11 - c01) * fx;
    x0 + (x1 - x0) * fz
}

/// Continuous `[0.0, 1.0]` low-frequency control noise governing cave archetype transitions.
#[inline]
fn sample_archetype_control(world_seed: u64, fx: f32, fy: f32, fz: f32) -> f32 {
    value_noise_3d(
        world_seed ^ 0xCA7E_A2C1,
        fx * 0.0055,
        fy * 0.0090,
        fz * 0.0055,
    )
}

/// Returns the dominant [`CaveArchetype`] at world voxel `(wx, wy, wz)`.
#[inline]
pub fn sample_cave_archetype_at(world_seed: u64, wx: i32, wy: i32, wz: i32) -> CaveArchetype {
    let ctrl = sample_archetype_control(world_seed, wx as f32, wy as f32, wz as f32);
    if ctrl < 0.38 {
        CaveArchetype::SpaghettiTunnels
    } else if ctrl < 0.72 {
        CaveArchetype::CheeseCaverns
    } else {
        CaveArchetype::RavineChasm
    }
}

/// Deterministic 2D Voronoi cavern-pillar normalized radial distance (`< 1.0` = inside pillar).
#[inline]
fn sample_voronoi_pillar_2d(world_seed: u64, wx: i32, wz: i32) -> f32 {
    const CELL: i32 = 24;
    let gx = wx.div_euclid(CELL);
    let gz = wz.div_euclid(CELL);
    let fx = wx as f32;
    let fz = wz as f32;
    let mut min_ratio = 99.0_f32;
    for oz in -1..=1 {
        for ox in -1..=1 {
            let cx = gx + ox;
            let cz = gz + oz;
            if hash_3d(world_seed ^ 0x5011_A401, cx, 1, cz) <= 0.56 {
                continue;
            }
            let jx = 0.2 + hash_3d(world_seed ^ 0x5011_A402, cx, 2, cz) * 0.6;
            let jz = 0.2 + hash_3d(world_seed ^ 0x5011_A403, cx, 3, cz) * 0.6;
            let px = (cx as f32 + jx) * (CELL as f32);
            let pz = (cz as f32 + jz) * (CELL as f32);
            let radius = 1.6 + hash_3d(world_seed ^ 0x5011_A404, cx, 4, cz) * 1.4;
            let dx = fx - px;
            let dz = fz - pz;
            let ratio = (dx * dx + dz * dz).sqrt() / radius;
            if ratio < min_ratio {
                min_ratio = ratio;
            }
        }
    }
    min_ratio
}

/// Three-tier 2D ridged ravine/chasm masks scaled proportionally across `surf - lava_table_y`:
/// - Tier 0: Upper Canyon Ravines
/// - Tier 1: Mid-Crust Chasm Ravines
/// - Tier 2: Deep Tectonic Rift Ravines
#[inline]
fn sample_ravine_tiers_2d(
    world_seed: u64,
    wx: i32,
    wz: i32,
    surf: i32,
    sea_level: i32,
    lava_table_y: i32,
) -> [Option<(f32, i32, i32)>; 3] {
    let min_surf = lava_table_y + (sea_level / 10).clamp(20, 44);
    if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < 56 * 56 || surf < min_surf {
        return [None, None, None];
    }
    let fx = wx as f32;
    let fz = wz as f32;
    let crust_span = (surf - lava_table_y).max(24) as f32;
    let h_scale = (sea_level as f32 / 1_000.0).clamp(0.55, 1.50);

    let eval_tier = |salt: u64,
                     mask_thresh: f32,
                     w_base: f32,
                     w_var: f32,
                     s_dist_max: f32,
                     half_base: f32,
                     half_var: f32,
                     center_lo: i32,
                     center_hi: i32,
                     y_hi_margin: i32|
     -> Option<(f32, i32, i32)> {
        if value_noise_2d(world_seed ^ salt ^ 1, fx * 0.0040, fz * 0.0040) <= mask_thresh {
            return None;
        }
        let warp_x = (value_noise_2d(world_seed ^ salt ^ 2, fx * 0.014, fz * 0.014) - 0.5) * 34.0;
        let warp_z = (value_noise_2d(world_seed ^ salt ^ 3, fx * 0.014 + 19.7, fz * 0.014 - 11.3)
            - 0.5)
            * 34.0;
        let ridge = (value_noise_2d(
            world_seed ^ salt ^ 4,
            (fx + warp_x) * 0.012,
            (fz + warp_z) * 0.012,
        ) - 0.5)
            .abs();
        let width_n = value_noise_2d(world_seed ^ salt ^ 5, fx * 0.017 + 7.1, fz * 0.017);
        let width = w_base + w_var * width_n;
        let signed_dist = ridge - width;
        if signed_dist > s_dist_max {
            return None;
        }
        let band_h_n = value_noise_2d(world_seed ^ salt ^ 6, fx * 0.008 - 13.4, fz * 0.008 + 5.2);
        let depth_n = value_noise_2d(world_seed ^ salt ^ 7, fx * 0.007 + 23.1, fz * 0.007 - 9.8);
        let half_h = ((half_base + band_h_n * half_var) * h_scale) as i32;
        if center_hi <= center_lo {
            return None;
        }
        let center_y = center_lo + (depth_n * (center_hi - center_lo) as f32) as i32;
        let y_lo = (center_y - half_h).max(5);
        let y_hi = (center_y + half_h).min(surf - y_hi_margin);
        (y_hi > y_lo + 4).then_some((signed_dist, y_lo, y_hi))
    };

    // Tier 0: Upper Canyon Ravines (surf - 8%..28% of crust span)
    let t0_lo = (surf - (crust_span * 0.28) as i32).max(lava_table_y + 12);
    let t0_hi = (surf - (crust_span * 0.08) as i32)
        .max(t0_lo)
        .min(surf - 14);
    let t0 = eval_tier(
        0x7A71_0000,
        0.48,
        0.022,
        0.018,
        0.038,
        18.0,
        18.0,
        t0_lo,
        t0_hi,
        10,
    );

    // Tier 1: Mid-Crust Chasm Ravines (34%..68% above lava table)
    let t1_lo = lava_table_y + (crust_span * 0.34) as i32;
    let t1_hi = (lava_table_y + (crust_span * 0.68) as i32).min(surf - 16);
    let t1 = eval_tier(
        0x7A72_0000,
        0.47,
        0.023,
        0.019,
        0.039,
        22.0,
        20.0,
        t1_lo,
        t1_hi,
        12,
    );

    // Tier 2: Deep Tectonic Rift Ravines (6%..36% above lava table)
    let t2_lo = lava_table_y + (crust_span * 0.06) as i32;
    let t2_hi = (lava_table_y + (crust_span * 0.36) as i32).min(surf - 18);
    let t2 = eval_tier(
        0x7A73_0000,
        0.46,
        0.024,
        0.020,
        0.040,
        24.0,
        22.0,
        t2_lo,
        t2_hi,
        12,
    );

    [t0, t1, t2]
}

/// Sparse 2D surface-breach mask (`0.0..=1.0`) opening natural hillside cave entrances in uplands.
#[inline]
fn surface_breach_strength_2d(world_seed: u64, wx: i32, wz: i32, surf: i32, sea_level: i32) -> f32 {
    if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < 56 * 56 || surf < sea_level + 8 {
        return 0.0;
    }
    let n = value_noise_2d(
        world_seed ^ 0x5B4E_AC01,
        wx as f32 * 0.011,
        wz as f32 * 0.011,
    );
    if n > 0.79 {
        ((n - 0.79) / 0.14).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

const WORM_REGION_SIZE: i32 = 128;

#[derive(Clone, Copy)]
struct WormSegment {
    p0: [f32; 3],
    p1: [f32; 3],
    r0: f32,
    r1: f32,
    min: [i32; 3],
    max: [i32; 3],
}

#[derive(Clone)]
struct PerlinWorm {
    min: [i32; 3],
    max: [i32; 3],
    segments: Vec<WormSegment>,
}

thread_local! {
    static WORM_REGION_CACHE: std::cell::RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), std::sync::Arc<Vec<PerlinWorm>>>,
    > = std::cell::RefCell::new(crate::BoundedRegionCache::new(64));
}

#[allow(clippy::too_many_arguments)]
fn push_worm_chain(
    world_seed: u64,
    salt: u64,
    start: [f32; 3],
    mut yaw: f32,
    mut pitch: f32,
    base_radius: f32,
    steps: usize,
    y_min: f32,
    y_max: f32,
    vertical_connector: bool,
    segments: &mut Vec<WormSegment>,
    w_min: &mut [i32; 3],
    w_max: &mut [i32; 3],
) {
    let mut p = start;
    let step_len = 6.0_f32;
    for s in 0..steps {
        let t = (s as f32) / (steps.max(1) as f32);
        let t_next = ((s + 1) as f32) / (steps.max(1) as f32);
        let taper = |u: f32| -> f32 {
            let env = (u * std::f32::consts::PI).sin().max(0.35);
            (base_radius * (0.58 + 0.55 * env)).clamp(2.2, 6.2)
        };
        let r0 = taper(t);
        let r1 = taper(t_next);
        let dyaw = (value_noise_3d(
            world_seed ^ salt ^ 0x1111,
            p[0] * 0.016,
            p[1] * 0.016,
            p[2] * 0.016,
        ) - 0.5)
            * 1.35;
        let dpitch = (value_noise_3d(
            world_seed ^ salt ^ 0x2222,
            p[0] * 0.016 + 13.7,
            p[1] * 0.016,
            p[2] * 0.016 - 7.9,
        ) - 0.5)
            * 0.65;
        yaw += dyaw;
        let dive = if vertical_connector {
            -0.36
        } else if hash_3d(
            world_seed ^ salt ^ 0x3333,
            s as i32,
            p[0] as i32,
            p[2] as i32,
        ) > 0.86
        {
            -0.28
        } else {
            0.0
        };
        let (pitch_min, pitch_max) = if vertical_connector {
            (-1.05, 0.25)
        } else {
            (-0.70, 0.45)
        };
        pitch = (pitch * 0.82 + dpitch + dive).clamp(pitch_min, pitch_max);
        let cp = pitch.cos();
        let mut next = [
            p[0] + yaw.cos() * cp * step_len,
            (p[1] + pitch.sin() * step_len).clamp(y_min, y_max),
            p[2] + yaw.sin() * cp * step_len,
        ];
        // Clamp horizontal wander inside <= 116m of start so worms never exit ±1 region collection bounds.
        let wx_off = next[0] - start[0];
        let wz_off = next[2] - start[2];
        let h_dist = wx_off.hypot(wz_off);
        if h_dist > 116.0 {
            let scale = 116.0 / h_dist;
            next[0] = start[0] + wx_off * scale;
            next[2] = start[2] + wz_off * scale;
            yaw = (-wz_off).atan2(-wx_off);
        }
        let pad = r0.max(r1).ceil() as i32 + 1;
        let seg_min = [
            p[0].min(next[0]).floor() as i32 - pad,
            p[1].min(next[1]).floor() as i32 - pad,
            p[2].min(next[2]).floor() as i32 - pad,
        ];
        let seg_max = [
            p[0].max(next[0]).ceil() as i32 + pad,
            p[1].max(next[1]).ceil() as i32 + pad,
            p[2].max(next[2]).ceil() as i32 + pad,
        ];
        for k in 0..3 {
            w_min[k] = w_min[k].min(seg_min[k]);
            w_max[k] = w_max[k].max(seg_max[k]);
        }
        segments.push(WormSegment {
            p0: p,
            p1: next,
            r0,
            r1,
            min: seg_min,
            max: seg_max,
        });
        p = next;
    }
}

/// Deterministically generates ceiling-scaled multi-stratum 3D Perlin worms per region with AABBs.
fn generate_region_worms(world_seed: u64, world_ceiling: u32, rx: i32, rz: i32) -> Vec<PerlinWorm> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    let base_x = rx * WORM_REGION_SIZE;
    let base_z = rz * WORM_REGION_SIZE;
    let total_worms = worm_count_for_ceiling(world_ceiling);
    let vertical_count = if world_ceiling <= 2_500 {
        1
    } else if world_ceiling <= 5_000 {
        2
    } else {
        3
    };
    let horiz_count = (total_worms - vertical_count).max(1);
    let mut out = Vec::with_capacity(total_worms as usize);

    for wi in 0..total_worms {
        let salt = 0x9021_0000u64 ^ ((wi as u64) << 16);
        let sx = base_x
            + (hash_3d(world_seed ^ salt ^ 1, rx, wi, rz) * (WORM_REGION_SIZE - 1) as f32).round()
                as i32;
        let sz = base_z
            + (hash_3d(world_seed ^ salt ^ 2, rx, wi + 4, rz) * (WORM_REGION_SIZE - 1) as f32)
                .round() as i32;
        let surf = crate::world::sample_raw_continental_height_with_ceiling(
            world_seed,
            world_ceiling,
            sx,
            sz,
        );
        if wi == 0
            && (((sx as i64) * (sx as i64) + (sz as i64) * (sz as i64) < 56 * 56)
                || surf < sea_level + 2)
        {
            continue;
        }
        let vertical_connector = wi >= horiz_count;
        let y_min = (lava_table_y + if vertical_connector { 6 } else { 10 }) as f32;
        let y_max = (surf - 14).max(lava_table_y + 12) as f32;
        if y_max <= y_min + 2.0 {
            continue;
        }
        let span = y_max - y_min;
        let sy_t = hash_3d(world_seed ^ salt ^ 3, rx, wi + 8, rz);
        let r_roll = hash_3d(world_seed ^ salt ^ 6, rx, wi + 20, rz);
        let step_roll = hash_3d(world_seed ^ salt ^ 7, rx, wi + 24, rz);
        let p_roll = hash_3d(world_seed ^ salt ^ 5, rx, wi + 16, rz);

        let (sy, base_r, steps, pitch) = if !vertical_connector {
            let band_lo = (wi as f32) / (horiz_count as f32);
            let band_hi = ((wi + 1) as f32) / (horiz_count as f32);
            let sy = y_min + span * (band_lo + sy_t * (band_hi - band_lo));
            let base_r = if world_ceiling <= 400 {
                2.0 + r_roll * 1.6
            } else {
                2.6 + r_roll * 3.2
            };
            let steps = if world_ceiling <= 600 {
                26 + (step_roll * 10.0).round() as usize
            } else if world_ceiling <= 2_500 {
                30 + (step_roll * 12.0).round() as usize
            } else if world_ceiling <= 5_000 {
                40 + (step_roll * 14.0).round() as usize
            } else {
                48 + (step_roll * 16.0).round() as usize
            };
            let pitch = (p_roll - 0.5) * 0.55;
            (sy, base_r, steps, pitch)
        } else {
            let vi = (wi - horiz_count) as f32;
            let frac = (vi + 0.5) / (vertical_count as f32);
            let start_band = 0.55 + frac * 0.35;
            let sy = y_min + span * (start_band - sy_t * 0.14).clamp(0.25, 0.92);
            let base_r = if world_ceiling <= 400 {
                2.0 + r_roll * 1.4
            } else {
                2.6 + r_roll * 2.0
            };
            let steps = if world_ceiling <= 600 {
                26 + (step_roll * 10.0).round() as usize
            } else if world_ceiling <= 2_500 {
                30 + (step_roll * 10.0).round() as usize
            } else if world_ceiling <= 5_000 {
                40 + (step_roll * 14.0).round() as usize
            } else {
                48 + (step_roll * 16.0).round() as usize
            };
            let pitch = -0.58 - p_roll * 0.27;
            (sy, base_r, steps, pitch)
        };
        let yaw = hash_3d(world_seed ^ salt ^ 4, rx, wi + 12, rz) * std::f32::consts::TAU;

        let mut segments = Vec::with_capacity(steps + 44);
        let mut w_min = [i32::MAX; 3];
        let mut w_max = [i32::MIN; 3];
        push_worm_chain(
            world_seed,
            salt ^ ((rx as i64 as u64).wrapping_mul(0x9E37)) ^ (rz as i64 as u64),
            [sx as f32, sy, sz as f32],
            yaw,
            pitch,
            base_r,
            steps,
            y_min,
            y_max,
            vertical_connector,
            &mut segments,
            &mut w_min,
            &mut w_max,
        );

        // 68% chance to spawn a secondary branch tunnel from the worm midpoint.
        let main_len = segments.len();
        if hash_3d(world_seed ^ salt ^ 8, rx, wi + 28, rz) > 0.32 && main_len > 6 {
            let mid = segments[main_len / 2].p0;
            let b_yaw = yaw + (if (wi & 1) == 0 { 1.15 } else { -1.15 });
            let b_pitch = (hash_3d(world_seed ^ salt ^ 9, rx, wi + 32, rz) - 0.55) * 0.65;
            let b_steps =
                14 + (hash_3d(world_seed ^ salt ^ 10, rx, wi + 36, rz) * 8.0).round() as usize;
            push_worm_chain(
                world_seed,
                salt ^ 0xBEEF_4400 ^ ((rx as i64 as u64).wrapping_mul(0xBF58)),
                mid,
                b_yaw,
                b_pitch,
                (base_r * 0.85).max(2.2),
                b_steps,
                y_min,
                y_max,
                false,
                &mut segments,
                &mut w_min,
                &mut w_max,
            );
        }
        // 30% chance to spawn a second opposite-side branch at 3/4 length.
        if hash_3d(world_seed ^ salt ^ 11, rx, wi + 40, rz) > 0.70 && main_len > 8 {
            let q3 = segments[(main_len * 3) / 4].p0;
            let b_yaw = yaw + (if (wi & 1) == 0 { -1.25 } else { 1.25 });
            let b_pitch = (hash_3d(world_seed ^ salt ^ 12, rx, wi + 44, rz) - 0.50) * 0.65;
            let b_steps =
                14 + (hash_3d(world_seed ^ salt ^ 13, rx, wi + 48, rz) * 8.0).round() as usize;
            push_worm_chain(
                world_seed,
                salt ^ 0xCAFE_7700 ^ ((rx as i64 as u64).wrapping_mul(0xD6E8)),
                q3,
                b_yaw,
                b_pitch,
                (base_r * 0.82).max(2.2),
                b_steps,
                y_min,
                y_max,
                false,
                &mut segments,
                &mut w_min,
                &mut w_max,
            );
        }

        if !segments.is_empty() {
            out.push(PerlinWorm {
                min: w_min,
                max: w_max,
                segments,
            });
        }
    }
    out
}

fn get_cached_region_worms(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> std::sync::Arc<Vec<PerlinWorm>> {
    let key = (world_seed, world_ceiling, rx, rz);
    WORM_REGION_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = std::sync::Arc::new(generate_region_worms(world_seed, world_ceiling, rx, rz));
        cell.borrow_mut().insert(key, std::sync::Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_worm_segments(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> Vec<WormSegment> {
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let rx0 = base_wx.div_euclid(WORM_REGION_SIZE);
    let rz0 = base_wz.div_euclid(WORM_REGION_SIZE);

    let mut segs = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let worms = get_cached_region_worms(world_seed, world_ceiling, rx, rz);
            for w in worms.iter() {
                if w.max[0] < base_wx
                    || w.min[0] > max_wx
                    || w.max[2] < base_wz
                    || w.min[2] > max_wz
                {
                    continue;
                }
                for seg in &w.segments {
                    if seg.max[0] >= base_wx
                        && seg.min[0] <= max_wx
                        && seg.max[2] >= base_wz
                        && seg.min[2] <= max_wz
                    {
                        segs.push(*seg);
                    }
                }
            }
        }
    }
    segs
}

#[inline]
fn dist_to_worm_segment(seg: &WormSegment, px: f32, py: f32, pz: f32) -> (f32, f32) {
    let vx = seg.p1[0] - seg.p0[0];
    let vy = seg.p1[1] - seg.p0[1];
    let vz = seg.p1[2] - seg.p0[2];
    let len_sq = (vx * vx + vy * vy + vz * vz).max(1e-4);
    let t = (((px - seg.p0[0]) * vx + (py - seg.p0[1]) * vy + (pz - seg.p0[2]) * vz) / len_sq)
        .clamp(0.0, 1.0);
    let cx = seg.p0[0] + vx * t;
    let cy = seg.p0[1] + vy * t;
    let cz = seg.p0[2] + vz * t;
    let dx = px - cx;
    let dy = py - cy;
    let dz = pz - cz;
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    let rad = seg.r0 + (seg.r1 - seg.r0) * t;
    (dist, rad)
}

fn point_in_worm(world_seed: u64, world_ceiling: u32, wx: i32, wy: i32, wz: i32) -> bool {
    let rx0 = wx.div_euclid(WORM_REGION_SIZE);
    let rz0 = wz.div_euclid(WORM_REGION_SIZE);
    let fx = wx as f32;
    let fy = wy as f32;
    let fz = wz as f32;
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let worms = get_cached_region_worms(world_seed, world_ceiling, rx, rz);
            for w in worms.iter() {
                if wx < w.min[0]
                    || wx > w.max[0]
                    || wy < w.min[1]
                    || wy > w.max[1]
                    || wz < w.min[2]
                    || wz > w.max[2]
                {
                    continue;
                }
                for seg in &w.segments {
                    if wx < seg.min[0]
                        || wx > seg.max[0]
                        || wy < seg.min[1]
                        || wy > seg.max[1]
                        || wz < seg.min[2]
                        || wz > seg.max[2]
                    {
                        continue;
                    }
                    let (dist, rad) = dist_to_worm_segment(seg, fx, fy, fz);
                    let rough = (hash_3d(world_seed ^ 0x9021_FFFF, wx, wy, wz) - 0.5) * 0.55;
                    if dist < rad + rough {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn carve_worm_segments_in_chunk(
    world_seed: u64,
    chunk: &mut VoxelChunk,
    segments: &[WormSegment],
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    breach_col: &[[f32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    aquifer_col: &[[f32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    rivers: &[RiverSegment],
    is_river_col: Option<&[[bool; CHUNK_SIZE_X]; CHUNK_SIZE_Z]>,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let max_wy = (CHUNK_SIZE_Y as i32) - 2;

    for seg in segments {
        let wx0 = seg.min[0].max(base_wx);
        let wx1 = seg.max[0].min(max_wx);
        let wy0 = seg.min[1].max(4);
        let wy1 = seg.max[1].min(max_wy);
        let wz0 = seg.min[2].max(base_wz);
        let wz1 = seg.max[2].min(max_wz);
        if wx0 > wx1 || wy0 > wy1 || wz0 > wz1 {
            continue;
        }
        for wy in wy0..=wy1 {
            let fy = wy as f32;
            for wz in wz0..=wz1 {
                let lz = (wz - base_wz) as usize;
                let fz = wz as f32;
                for wx in wx0..=wx1 {
                    let lx = (wx - base_wx) as usize;
                    let surf = surface_heights[lz][lx];
                    let breach = breach_col[lz][lx];
                    if wy > surf - (if breach > 0.0 { 0 } else { 2 }) {
                        continue;
                    }
                    let aq_mask = aquifer_col[lz][lx];
                    // Preserve natural karst dike/sill between flooded and dry deep aquifer basins.
                    if wy <= aquifer_y + 2 && (0.36..=0.44).contains(&aq_mask) {
                        continue;
                    }
                    if surf < sea_level && wy >= surf - 6 {
                        continue;
                    }
                    let dist_sq = (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64);
                    if dist_sq < 48 * 48 && wy > surf - 20 {
                        continue;
                    }
                    if wy >= surf - 4 {
                        let in_river = match is_river_col {
                            Some(grid) => grid[lz][lx],
                            None => {
                                !rivers.is_empty()
                                    && crate::waterways::sample_river_from_segments(rivers, wx, wz)
                                        .is_some_and(|s| s.in_channel)
                            }
                        };
                        if in_river {
                            continue;
                        }
                    }
                    let (dist, rad) = dist_to_worm_segment(seg, wx as f32, fy, fz);
                    let rough = (hash_3d(world_seed ^ 0x9021_FFFF, wx, wy, wz) - 0.5) * 0.55;
                    if dist < rad + rough {
                        let fill = carved_cavern_fill(
                            aq_mask,
                            wy,
                            surf,
                            sea_level,
                            aquifer_y,
                            lava_table_y,
                        );
                        chunk.set(lx, wy as usize, lz, fill);
                    }
                }
            }
        }
    }
}

/// Evaluates the domain-warped `(tunnel_carve, chamber_carve)` signed distance-like metrics
/// at `(wx, wy, wz)`. Depends strictly on `(world_seed, world_ceiling, wx, wy, wz)` so
/// chunk-border samples and reused `gy = 4` lattice planes stay bit-identical.
#[inline]
fn sample_cave_parts_warped(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wy: i32,
    wz: i32,
) -> (f32, f32) {
    let fx = wx as f32;
    let fy = wy as f32;
    let fz = wz as f32;
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let deep_t = ((sea_level - wy) as f32 / (sea_level.max(128) as f32)).clamp(0.0, 1.0);
    let warp_amp = 8.0 + deep_t * 7.5;

    let warp_x = (value_noise_3d(world_seed ^ 0xCA7E_9001, fx * 0.018, fy * 0.018, fz * 0.018)
        - 0.5)
        * 2.0
        * warp_amp;
    let warp_y = (value_noise_3d(
        world_seed ^ 0xCA7E_9002,
        fx * 0.018 + 31.4,
        fy * 0.018,
        fz * 0.018,
    ) - 0.5)
        * 2.0
        * (warp_amp * 0.65);
    let warp_z = (value_noise_3d(
        world_seed ^ 0xCA7E_9003,
        fx * 0.018,
        fy * 0.018 + 17.2,
        fz * 0.018,
    ) - 0.5)
        * 2.0
        * warp_amp;

    let wx_w = fx + warp_x;
    let wy_w = fy + warp_y;
    let wz_w = fz + warp_z;

    let ctrl = sample_archetype_control(world_seed, fx, fy, fz);
    let spaghetti_bias = if ctrl < 0.44 {
        (0.44 - ctrl) * 0.038
    } else {
        -((ctrl - 0.44) * 0.004)
    };
    let cheese_bias = if (0.30..=0.78).contains(&ctrl) {
        let mid = 1.0 - ((ctrl - 0.54).abs() / 0.24).clamp(0.0, 1.0);
        mid * 0.052
    } else {
        -0.005
    };

    // 1. Warped 3D spaghetti/noodle ridge intersection (|a| + |b| close to 0 -> air)
    let a = value_noise_3d(
        world_seed ^ 0xCA7E_0001,
        wx_w * 0.028,
        wy_w * 0.036,
        wz_w * 0.028,
    ) - 0.5;
    let b = value_noise_3d(
        world_seed ^ 0xCA7E_0002,
        wx_w * 0.028 + 19.3,
        wy_w * 0.036 - 7.1,
        wz_w * 0.028 + 11.7,
    ) - 0.5;
    let tunnel = (a * a + b * b).sqrt();

    // 2. Y-squashed warped karst cheese caverns (wider and flatter for navigation)
    let cheese = value_noise_3d(
        world_seed ^ 0xCA7E_0003,
        wx_w * 0.015,
        wy_w * 0.024 * 1.45,
        wz_w * 0.015,
    );
    let cheese_detail = value_noise_3d(
        world_seed ^ 0xCA7E_0004,
        wx_w * 0.044,
        wy_w * 0.056 * 1.45,
        wz_w * 0.044,
    );
    let chamber = cheese * 0.76 + cheese_detail * 0.24;

    let tunnel_carve = tunnel - (0.088 + spaghetti_bias);
    let chamber_carve = (0.665 - cheese_bias) - chamber;
    (tunnel_carve, chamber_carve)
}

/// Pure world-coordinate 2D abyssal shaft mask so mega-tall `> 4_500` worlds match across chunk borders.
#[inline]
fn is_abyssal_shaft_at(world_seed: u64, wx: i32, wz: i32) -> bool {
    if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < 40 * 40 {
        return false;
    }
    value_noise_2d(
        world_seed ^ 0x54AF_7101,
        wx as f32 * 0.014,
        wz as f32 * 0.014,
    ) > 0.62
}

/// Returns the `(wx, wz)` world coordinates of the guaranteed scenic starter grotto mouth
/// (`(-42, 38)` for [`crate::world::DEFAULT_WORLD_SEED`], or a ring `48–72 m` from origin).
pub fn starter_grotto_coords(world_seed: u64) -> (i32, i32) {
    if world_seed == crate::world::DEFAULT_WORLD_SEED {
        return (-42, 38);
    }
    let angle = hash_3d(world_seed ^ 0x9077_0001, 1, 2, 3) * std::f32::consts::TAU;
    let radius = 48.0 + hash_3d(world_seed ^ 0x9077_0002, 4, 5, 6) * 24.0;
    (
        (angle.cos() * radius).round() as i32,
        (angle.sin() * radius).round() as i32,
    )
}

/// Computes the signed carve metric (`< 0.0` = air) for the sloped starter grotto tunnel
/// descending outward from `(grotto_x, grotto_surf_y, grotto_z)`.
#[inline]
fn sample_grotto_carve(
    wx: i32,
    wy: i32,
    wz: i32,
    grotto_x: i32,
    grotto_z: i32,
    grotto_surf_y: f32,
) -> f32 {
    let fx = wx as f32;
    let fy = wy as f32;
    let fz = wz as f32;
    let base_gx = grotto_x as f32;
    let base_gz = grotto_z as f32;
    let gx = fx - base_gx;
    let gz = fz - base_gz;
    if gx.abs() >= 28.0 || gz.abs() >= 28.0 {
        return 1.0;
    }
    // Scenic guaranteed surface cave mouth sloping outward/downward from the starter grotto
    let out_len = (base_gx * base_gx + base_gz * base_gz).sqrt().max(1.0);
    let dir_x = base_gx / out_len;
    let dir_z = base_gz / out_len;
    let t = ((gx * dir_x + gz * dir_z) / 24.0).clamp(0.0, 1.0);
    let cx = base_gx + t * dir_x * 21.0;
    let cz = base_gz + t * dir_z * 21.0;
    let cy = (grotto_surf_y - 1.5) - t * 62.0;
    let dx = fx - cx;
    let dy = (fy - cy) * 1.15;
    let dz = fz - cz;
    let grotto_d = (dx * dx + dy * dy + dz * dz).sqrt();
    let radius = 3.2 + t * 2.8;
    if grotto_d < radius {
        -(radius - grotto_d) * 0.08
    } else {
        1.0
    }
}

/// Combines domain-warped tunnels, Y-squashed cheese chambers, 3-tier 2D ridged ravines, Voronoi
/// pillars, karst aquifer sills, and starter grotto with proportional 3-tier depth progression.
#[inline]
#[allow(clippy::too_many_arguments)]
fn combine_hybrid_cave_metric(
    tunnel: f32,
    mut chamber: f32,
    grotto: f32,
    ravines: [Option<(f32, i32, i32)>; 3],
    pillar_ratio: f32,
    breach: f32,
    aquifer_mask: f32,
    wx: i32,
    wy: i32,
    wz: i32,
    surf: i32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) -> f32 {
    // Natural karst rock dike/sill separating flooded and dry deep aquifer basins.
    if wy <= aquifer_y + 2 && (0.36..=0.44).contains(&aquifer_mask) {
        return 0.35;
    }

    let overburden = (surf - wy).max(0) as f32;
    let shallow_depth = (sea_level as f32 * 0.08).clamp(16.0, 48.0);
    let deep_depth = (sea_level as f32 * 0.25).clamp(48.0, 180.0);

    // Proportional 3-tier vertical depth progression.
    let mut adj_tunnel = tunnel;
    if overburden < shallow_depth {
        // Shallow caves: gentle narrowing unless breaking through an upland hillside entrance.
        adj_tunnel += 0.004;
    } else if overburden < deep_depth {
        // Mid-depth: higher connectivity + thin voxel shelf bridges inside open chambers.
        adj_tunnel -= 0.012;
        chamber -= 0.018;
        let shelf = ((wy as f32) * 0.19 + ((wx + wz) as f32) * 0.03).sin().abs();
        if shelf < 0.095 && chamber > -0.065 {
            chamber += 0.08;
        }
    } else {
        // Deep caverns: massive cathedral vaults with flattened floors beside aquifer/magma tables.
        adj_tunnel -= 0.014;
        chamber -= 0.048;
    }
    if wy <= aquifer_y + 48 {
        chamber -= 0.020;
    }
    // Height-gradient floor flattening right above magma and aquifer water tables.
    if wy <= lava_table_y + 6 && wy >= lava_table_y {
        let floor_t = (lava_table_y + 6 - wy) as f32 / 6.0;
        chamber += floor_t * floor_t * 0.085;
    } else if wy <= aquifer_y + 6 && wy >= aquifer_y {
        let floor_t = (aquifer_y + 6 - wy) as f32 / 6.0;
        chamber += floor_t * floor_t * 0.065;
    }

    // 2D Voronoi stone columns support large deep vaults without sealing narrow tunnels.
    if overburden >= 26.0 && pillar_ratio < 1.0 {
        chamber += (1.0 - pillar_ratio) * 0.42;
    }

    // Large karst chambers stay buried under solid rock cover (>= 14-16 blocks).
    let chamber_cover = ((16.0 - overburden) / 10.0).clamp(0.0, 1.0) * 0.45;
    // Tunnels taper shut under shallow lowland soil unless inside an upland breach or tall cliff.
    let tunnel_cover = if surf > sea_level + 48 {
        0.0
    } else if breach > 0.0 {
        ((9.0 - overburden) / 9.0).clamp(0.0, 1.0) * 0.085 * (1.0 - breach * 0.85)
    } else {
        ((9.0 - overburden) / 9.0).clamp(0.0, 1.0) * 0.085
    };

    let mut metric = (adj_tunnel + tunnel_cover)
        .min((chamber + chamber_cover) * 0.45)
        .min(grotto);

    for ravine in ravines.into_iter().flatten() {
        let (r_signed, y_lo, y_hi) = ravine;
        if wy >= y_lo && wy <= y_hi {
            let mid = (y_lo + y_hi) as f32 * 0.5;
            let half = ((y_hi - y_lo) as f32 * 0.5).max(1.0);
            let v_t = ((wy as f32 - mid) / half).abs();
            let ravine_metric = r_signed + (v_t * v_t * v_t) * 0.035;
            metric = metric.min(ravine_metric * 2.2);
        }
    }
    metric
}

/// Point-query predicate returning `true` if `(wx, wy, wz)` is carved as cave air/water
/// under `world_ceiling` and `surface_y` (respecting starter courtyard and seafloor guards).
#[inline]
pub fn is_cave_air_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wy: i32,
    wz: i32,
    surface_y: i32,
) -> bool {
    if world_ceiling == 0 || wy <= 3 || wy > surface_y {
        return false;
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    // Keep starter valley courtyard & shallow bedrock safe from sinkholes
    let dist_sq = (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64);
    if dist_sq < 48 * 48 && wy > surface_y - 20 {
        return false;
    }
    // Prevent deep oceans from draining straight into cave voids on the seafloor
    if surface_y < sea_level && wy > surface_y - 7 {
        return false;
    }
    let aquifer_mask = sample_aquifer_basin_mask(world_seed, wx, wz);
    let (tunnel, chamber) = sample_cave_parts_warped(world_seed, world_ceiling, wx, wy, wz);
    let (grotto_x, grotto_z) = starter_grotto_coords(world_seed);
    let grotto = if (wx - grotto_x).abs() < 28 && (wz - grotto_z).abs() < 28 {
        let grotto_surf = crate::world::sample_raw_continental_height_with_ceiling(
            world_seed,
            world_ceiling,
            grotto_x,
            grotto_z,
        ) as f32;
        sample_grotto_carve(wx, wy, wz, grotto_x, grotto_z, grotto_surf)
    } else {
        1.0
    };
    let ravines = sample_ravine_tiers_2d(world_seed, wx, wz, surface_y, sea_level, lava_table_y);
    let pillar_ratio = sample_voronoi_pillar_2d(world_seed, wx, wz);
    let breach = surface_breach_strength_2d(world_seed, wx, wz, surface_y, sea_level);
    if combine_hybrid_cave_metric(
        tunnel,
        chamber,
        grotto,
        ravines,
        pillar_ratio,
        breach,
        aquifer_mask,
        wx,
        wy,
        wz,
        surface_y,
        sea_level,
        aquifer_y,
        lava_table_y,
    ) < 0.0
    {
        return true;
    }
    if wy <= aquifer_y + 2 && (0.36..=0.44).contains(&aquifer_mask) {
        return false;
    }
    if wy <= surface_y - (if breach > 0.0 { 0 } else { 2 }) {
        return point_in_worm(world_seed, world_ceiling, wx, wy, wz);
    }
    false
}

/// Convenience wrapper around [`is_cave_air_with_ceiling`] using [`DEFAULT_WORLD_CEILING`].
#[inline]
pub fn is_cave_air(world_seed: u64, wx: i32, wy: i32, wz: i32, surface_y: i32) -> bool {
    is_cave_air_with_ceiling(world_seed, DEFAULT_WORLD_CEILING, wx, wy, wz, surface_y)
}

/// Carves sprawling multi-layer 3D caves (domain-warped tunnels, vaulted caverns, 3-tier ravines,
/// ceiling-scaled Perlin worms, karst aquifer sills, and integrated multi-tier water/lava networks)
/// using a 5×5×5 coarse lattice per 16×16×16 section. When `world_ceiling <= 4_500`, the entire
/// subterranean crust below the surface is continuously carved; above `4_500`, six broad vertical
/// strata, fluid-envelope carving, and 25% abyssal shafts keep chunk generation fast and integrated.
/// Convenience wrapper around [`carve_chunk_caves_with_ceiling`] using [`DEFAULT_WORLD_CEILING`].
pub fn carve_chunk_caves(
    world_seed: u64,
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    rivers: &[RiverSegment],
) {
    carve_chunk_caves_with_ceiling(
        world_seed,
        DEFAULT_WORLD_CEILING,
        chunk,
        surface_heights,
        rivers,
    );
}

/// Convenience wrapper around [`carve_chunk_caves_with_climates`] assuming [`BiomeClimate::Temperate`]
/// across the entire chunk.
pub fn carve_chunk_caves_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    rivers: &[RiverSegment],
) {
    let default_climates = [BiomeClimate::Temperate; CHUNK_SIZE_X * CHUNK_SIZE_Z];
    carve_chunk_caves_with_climates(
        world_seed,
        world_ceiling,
        chunk,
        surface_heights,
        rivers,
        &default_climates,
    );
}

/// Carves 3D caves into `chunk` and decorates exposed surfaces according to 30 subterranean
/// [`CaveBiome`]s, modulated by `surface_climates` and `rivers`.
pub fn carve_chunk_caves_with_climates(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    rivers: &[RiverSegment],
    surface_climates: &[BiomeClimate; CHUNK_SIZE_X * CHUNK_SIZE_Z],
) {
    carve_chunk_caves_with_climates_and_rivers(
        world_seed,
        world_ceiling,
        chunk,
        surface_heights,
        rivers,
        surface_climates,
        None,
    );
}

/// Internal variant allowing chunk generation to supply a precomputed `is_river_col` mask.
pub(crate) fn carve_chunk_caves_with_climates_and_rivers(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    rivers: &[RiverSegment],
    surface_climates: &[BiomeClimate; CHUNK_SIZE_X * CHUNK_SIZE_Z],
    is_river_col: Option<&[[bool; CHUNK_SIZE_X]; CHUNK_SIZE_Z]>,
) {
    if world_ceiling == 0 {
        return;
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);

    let mut min_surf = i32::MAX;
    let mut max_surf = i32::MIN;
    for row in surface_heights {
        for &h in row {
            min_surf = min_surf.min(h);
            max_surf = max_surf.max(h);
        }
    }
    if max_surf <= 6 {
        return;
    }

    let (grotto_x, grotto_z) = starter_grotto_coords(world_seed);
    let chunk_near_grotto = (base_wx - grotto_x).abs() < 28 + (CHUNK_SIZE_X as i32)
        && (base_wz - grotto_z).abs() < 28 + (CHUNK_SIZE_Z as i32);
    let grotto_surf_y = if chunk_near_grotto {
        crate::world::sample_raw_continental_height_with_ceiling(
            world_seed,
            world_ceiling,
            grotto_x,
            grotto_z,
        ) as f32
    } else {
        0.0
    };

    let full_crust_carve = world_ceiling <= 4_500;
    let deep_band_top = 640;
    let mid_centers = [
        sea_level * 23 / 100,
        sea_level * 39 / 100,
        sea_level * 55 / 100,
        sea_level * 71 / 100,
    ];
    let upper_band_floor = (sea_level - 768).max(4);
    let min_sy = 0i32;
    let max_sy = (max_surf + 1).min((CHUNK_SIZE_Y as i32) - 1) / (SECTION_SIZE_Y as i32);

    // Collect deterministic water lake, magma chamber & oil cavern specs before lattice carving
    // so mega-tall worlds (`> 4_500`) always carve 3D caves around intersecting fluid features.
    let water_basins = collect_chunk_basin_specs(
        world_seed,
        world_ceiling,
        chunk.cx,
        chunk.cz,
        aquifer_y,
        lava_table_y,
        BasinFluidKind::Water,
    );
    let lava_basins = collect_chunk_basin_specs(
        world_seed,
        world_ceiling,
        chunk.cx,
        chunk.cz,
        aquifer_y,
        lava_table_y,
        BasinFluidKind::Lava,
    );
    let oil_basins = collect_chunk_basin_specs(
        world_seed,
        world_ceiling,
        chunk.cx,
        chunk.cz,
        aquifer_y,
        lava_table_y,
        BasinFluidKind::CrudeOil,
    );
    let (water_rivers, lava_rivers) =
        collect_chunk_sub_rivers(world_seed, world_ceiling, chunk.cx, chunk.cz);
    let (water_ribbons, lava_ribbons) =
        collect_chunk_sub_ribbons(world_seed, world_ceiling, chunk.cx, chunk.cz);
    let deep_landmarks =
        collect_chunk_deep_landmarks(world_seed, world_ceiling, chunk.cx, chunk.cz);

    let mut fluid_aabbs: Vec<(i32, i32, i32, i32, i32, i32)> = Vec::new();
    if !full_crust_carve {
        let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
        let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
        for b in water_basins
            .iter()
            .chain(lava_basins.iter())
            .chain(oil_basins.iter())
        {
            let bx0 = b.cx - (b.rx * 1.35).ceil() as i32;
            let bx1 = b.cx + (b.rx * 1.35).ceil() as i32;
            let bz0 = b.cz - (b.rz * 1.35).ceil() as i32;
            let bz1 = b.cz + (b.rz * 1.35).ceil() as i32;
            if bx1 >= base_wx && bx0 <= max_wx && bz1 >= base_wz && bz0 <= max_wz {
                fluid_aabbs.push((bx0, bx1, b.cy - b.depth - 8, b.cy + b.dome_h + 12, bz0, bz1));
            }
        }
        for r in water_rivers.iter().chain(lava_rivers.iter()) {
            let rx0 = r.min_x - 8;
            let rx1 = r.max_x + 8;
            let rz0 = r.min_z - 8;
            let rz1 = r.max_z + 8;
            if rx1 >= base_wx && rx0 <= max_wx && rz1 >= base_wz && rz0 <= max_wz {
                fluid_aabbs.push((rx0, rx1, r.min_y - 6, r.max_y + 10, rz0, rz1));
            }
        }
        for rib in water_ribbons.iter().chain(lava_ribbons.iter()) {
            let rx0 = rib.min_x - 8;
            let rx1 = rib.max_x + 8;
            let rz0 = rib.min_z - 8;
            let rz1 = rib.max_z + 8;
            if rx1 >= base_wx && rx0 <= max_wx && rz1 >= base_wz && rz0 <= max_wz {
                fluid_aabbs.push((rx0, rx1, rib.min_y - 6, rib.max_y + 10, rz0, rz1));
            }
        }
        for lm in &deep_landmarks {
            let lx0 = lm.min_x - 8;
            let lx1 = lm.max_x + 8;
            let lz0 = lm.min_z - 8;
            let lz1 = lm.max_z + 8;
            if lx1 >= base_wx && lx0 <= max_wx && lz1 >= base_wz && lz0 <= max_wz {
                fluid_aabbs.push((lx0, lx1, lm.min_y - 4, lm.max_y + 4, lz0, lz1));
            }
        }
    }

    // Precompute 3-tier ravines, Voronoi pillars, surface breaches, aquifer sills, shafts, and worm segments.
    let mut ravine_col = [[[None; 3]; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut pillar_col = [[99.0_f32; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut breach_col = [[0.0_f32; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut aquifer_col = [[0.5_f32; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut shaft_col = [[false; CHUNK_SIZE_X]; CHUNK_SIZE_Z];
    let mut chunk_has_shaft = false;
    let mut ravine_y_min = i32::MAX;
    let mut ravine_y_max = i32::MIN;
    for lz in 0..CHUNK_SIZE_Z {
        let wz = base_wz + (lz as i32);
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let surf = surface_heights[lz][lx];
            let rvs = sample_ravine_tiers_2d(world_seed, wx, wz, surf, sea_level, lava_table_y);
            for rv in rvs.into_iter().flatten() {
                let (r_signed, y_lo, y_hi) = rv;
                if r_signed < 0.0 {
                    ravine_y_min = ravine_y_min.min(y_lo);
                    ravine_y_max = ravine_y_max.max(y_hi);
                }
            }
            ravine_col[lz][lx] = rvs;
            pillar_col[lz][lx] = sample_voronoi_pillar_2d(world_seed, wx, wz);
            breach_col[lz][lx] = surface_breach_strength_2d(world_seed, wx, wz, surf, sea_level);
            aquifer_col[lz][lx] = sample_aquifer_basin_mask(world_seed, wx, wz);
            if !full_crust_carve && is_abyssal_shaft_at(world_seed, wx, wz) {
                shaft_col[lz][lx] = true;
                chunk_has_shaft = true;
            }
        }
    }
    let chunk_worm_segments =
        collect_chunk_worm_segments(world_seed, world_ceiling, chunk.cx, chunk.cz);

    // Coarse 5x5x5 lattice for 16x16x16 section at stride 4 (indices 0, 4, 8, 12, 16)
    let mut grid = [[[[0.0_f32; 2]; 5]; 5]; 5];
    let mut prev_sampled_sy: Option<i32> = None;

    for sy in min_sy..=max_sy {
        let sec_y0 = sy * (SECTION_SIZE_Y as i32);
        let sec_y1 = sec_y0 + (SECTION_SIZE_Y as i32) - 1;

        if sec_y0 > max_surf {
            continue;
        }
        let sec_has_ravine = ravine_y_min <= sec_y1 && ravine_y_max >= sec_y0;
        let sec_has_fluid = !full_crust_carve
            && fluid_aabbs
                .iter()
                .any(|&(_, _, lo, hi, _, _)| lo <= sec_y1 && hi >= sec_y0);
        if !full_crust_carve && !sec_has_ravine && !sec_has_fluid && !chunk_has_shaft {
            let in_deep_band = sec_y0 <= deep_band_top;
            let in_mid_band = mid_centers
                .iter()
                .any(|&c| sec_y1 >= (c - 256).max(4) && sec_y0 <= c + 256);
            let in_upper_band = sec_y1 >= upper_band_floor;
            if !in_deep_band && !in_mid_band && !in_upper_band {
                continue;
            }
        }

        // Fill coarse 5x5x5 grid with (tunnel, chamber), reusing gy=4 plane if consecutive sy
        let mut any_potential_carve =
            sec_has_ravine || (chunk_near_grotto && sec_y0 <= (grotto_surf_y as i32 + 6));
        let gy_start = if prev_sampled_sy == Some(sy - 1) {
            grid[0] = grid[4];
            if !any_potential_carve {
                for gz in 0..5 {
                    for gx in 0..5 {
                        let [t, c] = grid[0][gz][gx];
                        if t < 0.065 || c < 0.125 {
                            any_potential_carve = true;
                        }
                    }
                }
            }
            1
        } else {
            0
        };
        for gy in gy_start..5 {
            let wy = sec_y0 + (gy as i32) * 4;
            for gz in 0..5 {
                let wz = base_wz + (gz as i32) * 4;
                for gx in 0..5 {
                    let wx = base_wx + (gx as i32) * 4;
                    let (t, c) = sample_cave_parts_warped(world_seed, world_ceiling, wx, wy, wz);
                    if t < 0.065 || c < 0.125 {
                        any_potential_carve = true;
                    }
                    grid[gy][gz][gx] = [t, c];
                }
            }
        }
        prev_sampled_sy = Some(sy);
        if !any_potential_carve {
            continue;
        }

        for gy0 in 0..4 {
            let sub_y0 = sec_y0 + (gy0 as i32) * 4;
            if sub_y0 > max_surf || sub_y0 + 3 <= 3 || sub_y0 >= CHUNK_SIZE_Y as i32 {
                continue;
            }
            for gz0 in 0..4 {
                for gx0 in 0..4 {
                    if !chunk_near_grotto && !sec_has_ravine {
                        let mut may_carve_t = false;
                        let mut may_carve_c = false;
                        for dy in 0..=1 {
                            for dz in 0..=1 {
                                for dx in 0..=1 {
                                    let [t, c] = grid[gy0 + dy][gz0 + dz][gx0 + dx];
                                    if t < 0.055 {
                                        may_carve_t = true;
                                    }
                                    if c < 0.115 {
                                        may_carve_c = true;
                                    }
                                }
                            }
                        }
                        if !may_carve_t && !may_carve_c {
                            continue;
                        }
                    }

                    let t000 = grid[gy0][gz0][gx0][0];
                    let t100 = grid[gy0][gz0][gx0 + 1][0];
                    let t010 = grid[gy0][gz0 + 1][gx0][0];
                    let t110 = grid[gy0][gz0 + 1][gx0 + 1][0];
                    let t001 = grid[gy0 + 1][gz0][gx0][0];
                    let t101 = grid[gy0 + 1][gz0][gx0 + 1][0];
                    let t011 = grid[gy0 + 1][gz0 + 1][gx0][0];
                    let t111 = grid[gy0 + 1][gz0 + 1][gx0 + 1][0];

                    let c000 = grid[gy0][gz0][gx0][1];
                    let c100 = grid[gy0][gz0][gx0 + 1][1];
                    let c010 = grid[gy0][gz0 + 1][gx0][1];
                    let c110 = grid[gy0][gz0 + 1][gx0 + 1][1];
                    let c001 = grid[gy0 + 1][gz0][gx0][1];
                    let c101 = grid[gy0 + 1][gz0][gx0 + 1][1];
                    let c011 = grid[gy0 + 1][gz0 + 1][gx0][1];
                    let c111 = grid[gy0 + 1][gz0 + 1][gx0 + 1][1];

                    for dy in 0..4 {
                        let wy = sub_y0 + dy;
                        if wy <= 3 || wy >= CHUNK_SIZE_Y as i32 {
                            continue;
                        }
                        let ty = (dy as f32) * 0.25;
                        for dz in 0..4 {
                            let lz = gz0 * 4 + dz;
                            let wz = base_wz + (lz as i32);
                            let tz = (dz as f32) * 0.25;
                            for dx in 0..4 {
                                let lx = gx0 * 4 + dx;
                                let surf = surface_heights[lz][lx];
                                if wy > surf {
                                    continue;
                                }
                                if surf < sea_level && wy >= surf - 6 {
                                    continue;
                                }
                                let wx = base_wx + (lx as i32);
                                let dist_sq = (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64);
                                if dist_sq < 48 * 48 && wy > surf - 20 {
                                    continue;
                                }
                                let in_river = match is_river_col {
                                    Some(grid) => grid[lz][lx],
                                    None => {
                                        !rivers.is_empty()
                                            && crate::waterways::sample_river_from_segments(
                                                rivers, wx, wz,
                                            )
                                            .is_some_and(|s| s.in_channel)
                                    }
                                };
                                if wy >= surf - 4 && in_river {
                                    continue;
                                }
                                if !full_crust_carve {
                                    let in_band = wy <= deep_band_top
                                        || wy >= upper_band_floor
                                        || mid_centers
                                            .iter()
                                            .any(|&c| wy >= (c - 256).max(4) && wy <= c + 256);
                                    if !in_band && !shaft_col[lz][lx] {
                                        let in_ravine = ravine_col[lz][lx]
                                            .into_iter()
                                            .flatten()
                                            .any(|(rs, lo, hi)| rs < 0.0 && wy >= lo && wy <= hi);
                                        let in_fluid = !in_ravine
                                            && fluid_aabbs.iter().any(
                                                |&(x0, x1, y0, y1, z0, z1)| {
                                                    wx >= x0
                                                        && wx <= x1
                                                        && wy >= y0
                                                        && wy <= y1
                                                        && wz >= z0
                                                        && wz <= z1
                                                },
                                            );
                                        if !in_ravine && !in_fluid {
                                            continue;
                                        }
                                    }
                                }

                                let tx = (dx as f32) * 0.25;
                                let tx00 = t000 + (t100 - t000) * tx;
                                let tx10 = t010 + (t110 - t010) * tx;
                                let tx01 = t001 + (t101 - t001) * tx;
                                let tx11 = t011 + (t111 - t011) * tx;
                                let ty0 = tx00 + (tx10 - tx00) * tz;
                                let ty1 = tx01 + (tx11 - tx01) * tz;
                                let tunnel = ty0 + (ty1 - ty0) * ty;

                                let cx00 = c000 + (c100 - c000) * tx;
                                let cx10 = c010 + (c110 - c010) * tx;
                                let cx01 = c001 + (c101 - c001) * tx;
                                let cx11 = c011 + (c111 - c011) * tx;
                                let cy0 = cx00 + (cx10 - cx00) * tz;
                                let cy1 = cx01 + (cx11 - cx01) * tz;
                                let chamber = cy0 + (cy1 - cy0) * ty;

                                let grotto = if chunk_near_grotto {
                                    sample_grotto_carve(
                                        wx,
                                        wy,
                                        wz,
                                        grotto_x,
                                        grotto_z,
                                        grotto_surf_y,
                                    )
                                } else {
                                    1.0
                                };
                                let aq_mask = aquifer_col[lz][lx];
                                let metric = combine_hybrid_cave_metric(
                                    tunnel,
                                    chamber,
                                    grotto,
                                    ravine_col[lz][lx],
                                    pillar_col[lz][lx],
                                    breach_col[lz][lx],
                                    aq_mask,
                                    wx,
                                    wy,
                                    wz,
                                    surf,
                                    sea_level,
                                    aquifer_y,
                                    lava_table_y,
                                );
                                if metric < 0.0 {
                                    let fill = carved_cavern_fill(
                                        aq_mask,
                                        wy,
                                        surf,
                                        sea_level,
                                        aquifer_y,
                                        lava_table_y,
                                    );
                                    chunk.set(lx, wy as usize, lz, fill);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if !chunk_worm_segments.is_empty() {
        carve_worm_segments_in_chunk(
            world_seed,
            chunk,
            &chunk_worm_segments,
            surface_heights,
            &breach_col,
            &aquifer_col,
            rivers,
            is_river_col,
            sea_level,
            aquifer_y,
            lava_table_y,
        );
    }

    // Pass 2 & 3 (BEFORE biome decoration): stamp open-shoreline cave lakes, spring-fed downhill
    // water rivers with waterfalls, surreal cavern-weaving water aqueduct ribbons, magma chambers,
    // vent-fed lava rivers, surreal lava aqueduct ribbons, and crude oil caverns so all shorelines,
    // ledges, and steam vaults receive full 30-biome cave detailing.
    stamp_underground_basin_list(
        chunk,
        surface_heights,
        &water_basins,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_underground_sub_rivers(
        chunk,
        surface_heights,
        SubRiverKind::Water,
        &water_rivers,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_underground_sub_ribbons(
        chunk,
        surface_heights,
        SubRiverKind::Water,
        &water_ribbons,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_underground_basin_list(
        chunk,
        surface_heights,
        &lava_basins,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_underground_sub_rivers(
        chunk,
        surface_heights,
        SubRiverKind::Lava,
        &lava_rivers,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_underground_sub_ribbons(
        chunk,
        surface_heights,
        SubRiverKind::Lava,
        &lava_ribbons,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_underground_basin_list(
        chunk,
        surface_heights,
        &oil_basins,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );
    stamp_deep_landmarks(
        chunk,
        surface_heights,
        &deep_landmarks,
        &water_basins,
        &water_rivers,
        &water_ribbons,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        &oil_basins,
        world_seed,
        world_ceiling,
        sea_level,
        aquifer_y,
        lava_table_y,
    );

    // Pass 4: Subterranean biome decoration across all Dense sections containing carved air.
    let dense_sections: Vec<i32> = chunk
        .iter_sections()
        .filter_map(|(sy, sec)| {
            (matches!(sec, ChunkSection::Dense(_)) && sec.contains_block_by(&|b| b == BLOCK_AIR))
                .then_some(sy)
        })
        .collect();
    let mut extra_placements: Vec<(usize, usize, usize, u16)> = Vec::new();
    for sy in dense_sections {
        let sec_y0 = sy * (SECTION_SIZE_Y as i32);
        let sec_y1 = (sec_y0 + (SECTION_SIZE_Y as i32) - 1).min((CHUNK_SIZE_Y as i32) - 2);
        if sec_y1 < 4 {
            continue;
        }
        let ry_start = (4 - sec_y0).max(0) as usize;
        let ry_end = (sec_y1 - sec_y0) as usize;

        // Sample cave biome on a coarse 4x4x4 lattice for this 16x16x16 section (64 samples vs 4096).
        let mut biome_grid = [[[CaveBiome::StormSlateCavern; 4]; 4]; 4];
        for by in 0..4 {
            let wy = sec_y0 + (by as i32) * 4 + 2;
            for bz in 0..4 {
                let lz = bz * 4 + 2;
                let wz = base_wz + (lz as i32);
                for bx in 0..4 {
                    let lx = bx * 4 + 2;
                    let wx = base_wx + (lx as i32);
                    let surf = surface_heights[lz][lx];
                    let clim = surface_climates[lz * CHUNK_SIZE_X + lx];
                    biome_grid[by][bz][bx] =
                        sample_cave_biome_at(world_seed, world_ceiling, wx, wy, wz, surf, clim);
                }
            }
        }

        // Reuse buffer for hanging/rising vertical features across sections
        extra_placements.clear();

        let interior_end = ry_end.min(SECTION_SIZE_Y - 2);
        let interior_start = ry_start.max(1);

        if interior_start <= interior_end {
            if let Some(ChunkSection::Dense(dense)) = chunk.section_mut(sy) {
                let vec = dense.make_mut();
                for ry in interior_start..=interior_end {
                    let wy = sec_y0 + (ry as i32);
                    let row_base = ry * (CHUNK_SIZE_Z * CHUNK_SIZE_X);
                    let by = ry >> 2;
                    for lz in 0..CHUNK_SIZE_Z {
                        let wz = base_wz + (lz as i32);
                        let z_base = row_base + lz * CHUNK_SIZE_X;
                        let bz = lz >> 2;
                        for lx in 0..CHUNK_SIZE_X {
                            let idx = z_base + lx;
                            if vec[idx] != BLOCK_AIR {
                                continue;
                            }
                            let surf = surface_heights[lz][lx];
                            if surf < 20 || wy > surf - 5 {
                                continue;
                            }
                            let below = vec[idx - 256];
                            let above = vec[idx + 256];
                            let has_floor = below == BLOCK_STORM_SLATE;
                            let has_ceil = above == BLOCK_STORM_SLATE;
                            let has_water_floor = below == BLOCK_WATER;
                            let side_xm = lx > 0 && vec[idx - 1] == BLOCK_STORM_SLATE;
                            let side_xp =
                                lx + 1 < CHUNK_SIZE_X && vec[idx + 1] == BLOCK_STORM_SLATE;
                            let side_zm = lz > 0 && vec[idx - CHUNK_SIZE_X] == BLOCK_STORM_SLATE;
                            let side_zp = lz + 1 < CHUNK_SIZE_Z
                                && vec[idx + CHUNK_SIZE_X] == BLOCK_STORM_SLATE;
                            let has_side_wall = side_xm || side_xp || side_zm || side_zp;
                            if !has_floor && !has_ceil && !has_water_floor && !has_side_wall {
                                continue;
                            }
                            let wx = base_wx + (lx as i32);
                            let cave_biome = biome_grid[by][bz][lx >> 2];

                            // Freeze aquifer water surfaces inside cold ice caves (avoiding lava contacts across seams)
                            if has_water_floor
                                && matches!(
                                    cave_biome,
                                    CaveBiome::GlacialIceCave
                                        | CaveBiome::PermafrostCrypt
                                        | CaveBiome::CrystalFrostVault
                                )
                            {
                                if !coord_touches_lava_network(
                                    world_seed,
                                    world_ceiling,
                                    &lava_basins,
                                    &lava_rivers,
                                    &lava_ribbons,
                                    wx,
                                    wy - 1,
                                    wz,
                                    surf,
                                    sea_level,
                                    lava_table_y,
                                ) {
                                    vec[idx - 256] = BLOCK_ICE;
                                }
                                continue;
                            }
                            if !has_floor && !has_ceil && !has_side_wall {
                                continue;
                            }

                            let roll2 = hash_3d(world_seed ^ 0x5EED_C47E, wx, wy, wz);
                            let deep_cave = wy < surf - 40;

                            if has_floor || has_ceil {
                                let roll = hash_3d(world_seed ^ 0xA37C_9105, wx, wy, wz);
                                let patch_roll = sample_floor_patch_field(world_seed, wx, wy, wz);

                                let (
                                    floor_rep,
                                    here_rep,
                                    ceil_rep,
                                    hang_block,
                                    hang_len,
                                    rise_block,
                                ) = choose_cave_decoration(
                                    cave_biome, has_floor, has_ceil, wy, aquifer_y, deep_cave,
                                    roll, patch_roll,
                                );
                                if let Some(fb) = floor_rep {
                                    if fb != BLOCK_ICE
                                        || !coord_touches_lava_network(
                                            world_seed,
                                            world_ceiling,
                                            &lava_basins,
                                            &lava_rivers,
                                            &lava_ribbons,
                                            wx,
                                            wy - 1,
                                            wz,
                                            surf,
                                            sea_level,
                                            lava_table_y,
                                        )
                                    {
                                        vec[idx - 256] = fb;
                                    }
                                }
                                if let Some(cb) = ceil_rep {
                                    if cb != BLOCK_ICE
                                        || !coord_touches_lava_network(
                                            world_seed,
                                            world_ceiling,
                                            &lava_basins,
                                            &lava_rivers,
                                            &lava_ribbons,
                                            wx,
                                            wy + 1,
                                            wz,
                                            surf,
                                            sea_level,
                                            lava_table_y,
                                        )
                                    {
                                        vec[idx + 256] = cb;
                                    }
                                }
                                if let Some(hb) = here_rep {
                                    if hb != BLOCK_ICE
                                        || !coord_touches_lava_network(
                                            world_seed,
                                            world_ceiling,
                                            &lava_basins,
                                            &lava_rivers,
                                            &lava_ribbons,
                                            wx,
                                            wy,
                                            wz,
                                            surf,
                                            sea_level,
                                            lava_table_y,
                                        )
                                    {
                                        vec[idx] = hb;
                                    }
                                }
                                if let Some((hb, len)) = hang_block.zip(Some(hang_len)) {
                                    for step in 1..=len {
                                        let ty = wy - (step as i32);
                                        if ty > 4 {
                                            extra_placements.push((lx, ty as usize, lz, hb));
                                        }
                                    }
                                }
                                if let Some(rb) = rise_block {
                                    if wy + 1 < surf - 4 && wy + 1 < (CHUNK_SIZE_Y as i32) - 1 {
                                        extra_placements.push((lx, (wy + 1) as usize, lz, rb));
                                    }
                                }
                            }

                            // Cohesive geological strata wall pass: replace exposed vertical Storm Slate walls (±X/±Z).
                            if has_side_wall {
                                if side_xm && vec[idx - 1] == BLOCK_STORM_SLATE {
                                    if let Some(wb) = choose_cave_wall_block(
                                        cave_biome,
                                        deep_cave,
                                        wy,
                                        sample_wall_strata_field(world_seed, wx - 1, wy, wz),
                                        hash_3d(world_seed ^ 0x4A11_0001, wx - 1, wy, wz),
                                        roll2,
                                    ) {
                                        if wb != BLOCK_ICE
                                            || !coord_touches_lava_network(
                                                world_seed,
                                                world_ceiling,
                                                &lava_basins,
                                                &lava_rivers,
                                                &lava_ribbons,
                                                wx - 1,
                                                wy,
                                                wz,
                                                surf,
                                                sea_level,
                                                lava_table_y,
                                            )
                                        {
                                            vec[idx - 1] = wb;
                                        }
                                    }
                                }
                                if side_xp && vec[idx + 1] == BLOCK_STORM_SLATE {
                                    if let Some(wb) = choose_cave_wall_block(
                                        cave_biome,
                                        deep_cave,
                                        wy,
                                        sample_wall_strata_field(world_seed, wx + 1, wy, wz),
                                        hash_3d(world_seed ^ 0x4A11_0002, wx + 1, wy, wz),
                                        roll2,
                                    ) {
                                        if wb != BLOCK_ICE
                                            || !coord_touches_lava_network(
                                                world_seed,
                                                world_ceiling,
                                                &lava_basins,
                                                &lava_rivers,
                                                &lava_ribbons,
                                                wx + 1,
                                                wy,
                                                wz,
                                                surf,
                                                sea_level,
                                                lava_table_y,
                                            )
                                        {
                                            vec[idx + 1] = wb;
                                        }
                                    }
                                }
                                if side_zm && vec[idx - CHUNK_SIZE_X] == BLOCK_STORM_SLATE {
                                    if let Some(wb) = choose_cave_wall_block(
                                        cave_biome,
                                        deep_cave,
                                        wy,
                                        sample_wall_strata_field(world_seed, wx, wy, wz - 1),
                                        hash_3d(world_seed ^ 0x4A11_0003, wx, wy, wz - 1),
                                        roll2,
                                    ) {
                                        if wb != BLOCK_ICE
                                            || !coord_touches_lava_network(
                                                world_seed,
                                                world_ceiling,
                                                &lava_basins,
                                                &lava_rivers,
                                                &lava_ribbons,
                                                wx,
                                                wy,
                                                wz - 1,
                                                surf,
                                                sea_level,
                                                lava_table_y,
                                            )
                                        {
                                            vec[idx - CHUNK_SIZE_X] = wb;
                                        }
                                    }
                                }
                                if side_zp && vec[idx + CHUNK_SIZE_X] == BLOCK_STORM_SLATE {
                                    if let Some(wb) = choose_cave_wall_block(
                                        cave_biome,
                                        deep_cave,
                                        wy,
                                        sample_wall_strata_field(world_seed, wx, wy, wz + 1),
                                        hash_3d(world_seed ^ 0x4A11_0004, wx, wy, wz + 1),
                                        roll2,
                                    ) {
                                        if wb != BLOCK_ICE
                                            || !coord_touches_lava_network(
                                                world_seed,
                                                world_ceiling,
                                                &lava_basins,
                                                &lava_rivers,
                                                &lava_ribbons,
                                                wx,
                                                wy,
                                                wz + 1,
                                                surf,
                                                sea_level,
                                                lava_table_y,
                                            )
                                        {
                                            vec[idx + CHUNK_SIZE_X] = wb;
                                        }
                                    }
                                }
                            }

                            // Procedural arched stone ribs along deep tall cavern ceiling edges.
                            let arch_stride = if matches!(
                                cave_biome,
                                CaveBiome::SunkenClockworkCistern
                                    | CaveBiome::AetherRiftSanctum
                                    | CaveBiome::BrassVeinFoundryCavern
                                    | CaveBiome::FulguriteGlassRift
                                    | CaveBiome::BuriedTransitConcourse
                                    | CaveBiome::SurgeContainmentUndercroft
                            ) {
                                14
                            } else {
                                28
                            };
                            let arch_thresh = if arch_stride == 14 { 0.56 } else { 0.72 };
                            if has_ceil
                                && deep_cave
                                && has_side_wall
                                && ry >= 4
                                && vec[idx - 256] == BLOCK_AIR
                                && vec[idx - 512] == BLOCK_AIR
                                && (wx.rem_euclid(arch_stride) == 0
                                    || wz.rem_euclid(arch_stride) == 0)
                                && value_noise_2d(
                                    world_seed ^ 0xA4C4_21B1,
                                    wx as f32 * 0.03,
                                    wz as f32 * 0.03,
                                ) > arch_thresh
                            {
                                let arch_b = if cave_biome == CaveBiome::SunkenClockworkCistern {
                                    BLOCK_SANDSTONE_CARVED
                                } else {
                                    choose_cave_arch_block(cave_biome)
                                };
                                extra_placements.push((lx, wy as usize, lz, arch_b));
                                if wy - 1 > 4 {
                                    extra_placements.push((lx, (wy - 1) as usize, lz, arch_b));
                                }
                                if arch_stride == 14 && wy - 2 > 4 && vec[idx - 768] == BLOCK_AIR {
                                    let cap_b = if cave_biome == CaveBiome::SunkenClockworkCistern {
                                        if ((wx + wz) & 1) == 0 {
                                            BLOCK_BRASS_CASING
                                        } else {
                                            BLOCK_COPPER_COIL
                                        }
                                    } else {
                                        arch_b
                                    };
                                    extra_placements.push((lx, (wy - 2) as usize, lz, cap_b));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Section boundary rows ry == 0 and ry == 15 (if inside valid wy range)
        for ry in [0usize, SECTION_SIZE_Y - 1] {
            if ry < ry_start || ry > ry_end {
                continue;
            }
            let wy = sec_y0 + (ry as i32);
            let by = ry >> 2;
            for lz in 0..CHUNK_SIZE_Z {
                let wz = base_wz + (lz as i32);
                let bz = lz >> 2;
                for lx in 0..CHUNK_SIZE_X {
                    let surf = surface_heights[lz][lx];
                    if surf < 20 || wy > surf - 5 {
                        continue;
                    }
                    let wx = base_wx + (lx as i32);
                    let cave_biome = biome_grid[by][bz][lx >> 2];
                    decorate_cave_cell(
                        world_seed,
                        world_ceiling,
                        sea_level,
                        aquifer_y,
                        lava_table_y,
                        &lava_basins,
                        &lava_rivers,
                        &lava_ribbons,
                        cave_biome,
                        chunk,
                        lx,
                        lz,
                        wx,
                        wy,
                        wz,
                        surf,
                        &mut extra_placements,
                    );
                }
            }
        }

        // Apply multi-block hanging vines, stalactites, and stalagmites only into empty air
        for &(lx, uy, lz, block_id) in &extra_placements {
            if chunk.get(lx, uy, lz) == BLOCK_AIR {
                chunk.set(lx, uy, lz, block_id);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BasinFluidKind {
    Water,
    Lava,
    CrudeOil,
}

#[derive(Clone, Copy)]
struct BasinSpec {
    cx: i32,
    cy: i32,
    cz: i32,
    rx: f32,
    rz: f32,
    depth: i32,
    dome_h: i32,
    kind: BasinFluidKind,
}

const SUB_RIVER_REGION_SIZE: i32 = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubRiverKind {
    Water,
    Lava,
}

#[derive(Clone, Copy, Debug)]
struct SubRiverNode {
    x: f32,
    y: i32,
    z: f32,
    half_w: f32,
    depth: i32,
    vault_h: i32,
}

#[derive(Clone, Copy, Debug)]
struct SubRiverPool {
    cx: i32,
    cy: i32,
    cz: i32,
    rx: f32,
    rz: f32,
    depth: i32,
    dome_h: i32,
}

#[derive(Clone, Debug)]
struct SubterraneanRiver {
    kind: SubRiverKind,
    nodes: Vec<SubRiverNode>,
    source_pool: SubRiverPool,
    terminal_pool: Option<SubRiverPool>,
    #[cfg_attr(not(test), allow(dead_code))]
    drains_to_existing: bool,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    min_z: i32,
    max_z: i32,
}

const SUB_RIBBON_REGION_SIZE: i32 = 128;

#[derive(Clone, Copy, Debug)]
struct SubRibbonNode {
    x: f32,
    y: i32,
    z: f32,
    half_w: f32,
    depth: i32,
    vault_h: i32,
}

#[derive(Clone, Copy, Debug)]
struct SubRibbonCascade {
    src_x: f32,
    src_z: f32,
    x: i32,
    z: i32,
    top_y: i32,
    pool_y: i32,
    pool_r: f32,
    pool_depth: i32,
    curtain_r: f32,
}

#[derive(Clone, Debug)]
struct SubterraneanRibbon {
    kind: SubRiverKind,
    nodes: Vec<SubRibbonNode>,
    start_pool: SubRiverPool,
    end_pool: SubRiverPool,
    cascades: Vec<SubRibbonCascade>,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    min_z: i32,
    max_z: i32,
}

const DEEP_LANDMARK_REGION_SIZE: i32 = 192;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DeepLandmarkKind {
    GeodeMoon,
    SlantedMonoliths,
    ThermalPrismCrossing,
    BuriedAetherRing,
    CollapsedMetroVault,
    KinGenesisChamber,
}

#[derive(Clone, Debug)]
struct DeepLandmarkSpec {
    kind: DeepLandmarkKind,
    cx: i32,
    cy: i32,
    cz: i32,
    rx: i32,
    rz: i32,
    dome_h: i32,
    moon_r: i32,
    tilt_x: f32,
    tilt_z: f32,
    angle: f32,
    monoliths: Vec<(i32, i32, i32, i32)>,
    min_x: i32,
    max_x: i32,
    min_y: i32,
    max_y: i32,
    min_z: i32,
    max_z: i32,
}

#[inline]
fn deep_landmark_slots_for_ceiling(world_ceiling: u32) -> i32 {
    if world_ceiling == 0 {
        0
    } else if world_ceiling <= 600 {
        1
    } else if world_ceiling <= 2_500 {
        2
    } else if world_ceiling <= 5_000 {
        3
    } else {
        5
    }
}

thread_local! {
    static SUB_RIVER_REGION_CACHE: std::cell::RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), std::sync::Arc<Vec<SubterraneanRiver>>>,
    > = std::cell::RefCell::new(crate::BoundedRegionCache::new(64));
    static SUB_RIBBON_REGION_CACHE: std::cell::RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), std::sync::Arc<Vec<SubterraneanRibbon>>>,
    > = std::cell::RefCell::new(crate::BoundedRegionCache::new(64));
    static DEEP_LANDMARK_CACHE: std::cell::RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32), std::sync::Arc<Vec<DeepLandmarkSpec>>>,
    > = std::cell::RefCell::new(crate::BoundedRegionCache::new(64));
    static BASIN_CHUNK_CACHE: std::cell::RefCell<
        crate::BoundedRegionCache<(u64, u32, i32, i32, u8), std::sync::Arc<Vec<BasinSpec>>>,
    > = std::cell::RefCell::new(crate::BoundedRegionCache::new(128));
}

#[inline]
fn deep_landmark_kind_for_biome(biome: CaveBiome) -> DeepLandmarkKind {
    match biome {
        CaveBiome::CrystalGeode
        | CaveBiome::AetherRiftSanctum
        | CaveBiome::CrystalFrostVault
        | CaveBiome::BioluminescentCanopy
        | CaveBiome::AetherRootUndercroft
        | CaveBiome::PrismSaltMirrorVault
        | CaveBiome::LuminaSporeGarden
        | CaveBiome::AmberFossilCavern
        | CaveBiome::LushMossGrotto
        | CaveBiome::FungalHollow
        | CaveBiome::RootboundHollow => DeepLandmarkKind::GeodeMoon,
        CaveBiome::SunkenClockworkCistern
        | CaveBiome::BrassVeinFoundryCavern
        | CaveBiome::SandstoneCatacomb
        | CaveBiome::CopperVeinedMine
        | CaveBiome::QuartzChalkGrotto => DeepLandmarkKind::BuriedAetherRing,
        CaveBiome::BuriedTransitConcourse => DeepLandmarkKind::CollapsedMetroVault,
        CaveBiome::SurgeContainmentUndercroft => DeepLandmarkKind::KinGenesisChamber,
        CaveBiome::ObsidianAbyss
        | CaveBiome::BasaltColumnHall
        | CaveBiome::PermafrostCrypt
        | CaveBiome::StormSlateCavern
        | CaveBiome::FulguriteGlassRift
        | CaveBiome::RedMesaCanyon
        | CaveBiome::HaliteSaltCavern
        | CaveBiome::GlacialIceCave
        | CaveBiome::PetrifiedRootVault => DeepLandmarkKind::SlantedMonoliths,
        CaveBiome::GeothermalTerrace
        | CaveBiome::MagmaVent
        | CaveBiome::SulfurFumarole
        | CaveBiome::FloodedLimestoneVault
        | CaveBiome::SunkenCoralGrotto
        | CaveBiome::DripstoneKarst
        | CaveBiome::BitumenTarHollow
        | CaveBiome::GildedPyriteSeam
        | CaveBiome::PeatBogCavern => DeepLandmarkKind::ThermalPrismCrossing,
    }
}

#[inline]
fn is_ribbon_affinity_biome(biome: CaveBiome) -> bool {
    matches!(
        biome,
        CaveBiome::AetherRiftSanctum
            | CaveBiome::GeothermalTerrace
            | CaveBiome::SunkenClockworkCistern
            | CaveBiome::ObsidianAbyss
            | CaveBiome::PrismSaltMirrorVault
            | CaveBiome::FulguriteGlassRift
            | CaveBiome::BrassVeinFoundryCavern
            | CaveBiome::SurgeContainmentUndercroft
    )
}

fn generate_region_deep_landmarks(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<DeepLandmarkSpec> {
    let slots = deep_landmark_slots_for_ceiling(world_ceiling);
    if slots == 0 {
        return Vec::new();
    }
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    let small_world = world_ceiling <= 600;
    let max_y_check = (CHUNK_SIZE_Y as i32) - 8;
    let reg_x0 = rx * DEEP_LANDMARK_REGION_SIZE;
    let reg_z0 = rz * DEEP_LANDMARK_REGION_SIZE;
    let mut out = Vec::with_capacity(slots as usize);

    for slot in 0..slots {
        let salt = 0xD339_1A4Du64 ^ ((slot as u64).wrapping_mul(0x9E37_79B9));
        let cx = reg_x0
            + 36
            + (hash_3d(world_seed ^ salt ^ 1, rx, slot * 16 + 1, rz) * 120.0).round() as i32;
        let cz = reg_z0
            + 36
            + (hash_3d(world_seed ^ salt ^ 2, rx, slot * 16 + 2, rz) * 120.0).round() as i32;
        if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 72 * 72 {
            continue;
        }
        let surf = crate::world::sample_raw_continental_height_with_ceiling(
            world_seed,
            world_ceiling,
            cx,
            cz,
        )
        .min(max_y_check);
        let lo = lava_table_y + 14;
        let hi = surf - 32;
        if hi <= lo + 8 {
            continue;
        }
        let span = (hi - lo) as f32;
        let band_lo = lo + (span * (slot as f32) / (slots as f32)) as i32;
        let band_hi = (lo + (span * ((slot + 1) as f32) / (slots as f32)) as i32).max(band_lo);
        let yt = hash_3d(world_seed ^ salt ^ 3, rx, slot * 16 + 3, rz);
        let cy = band_lo + ((band_hi - band_lo) as f32 * yt).round() as i32;
        let angle = hash_3d(world_seed ^ salt ^ 4, rx, slot * 16 + 4, rz) * std::f32::consts::TAU;
        let surf_clim =
            crate::biomes::sample_biome_at(world_seed, cx, cz, crate::biomes::builtin_biomes())
                .climate;
        let local_biome =
            sample_cave_biome_at(world_seed, world_ceiling, cx, cy, cz, surf, surf_clim);
        let kind = deep_landmark_kind_for_biome(local_biome);

        let (rx_v, rz_v, dome_h, moon_r, tilt_x, tilt_z, monoliths, pad_y_lo, pad_y_hi) = match kind
        {
            DeepLandmarkKind::GeodeMoon => {
                let mr = if small_world {
                    5 + (hash_3d(world_seed ^ salt ^ 5, rx, slot * 16 + 5, rz) * 2.0) as i32
                } else {
                    6 + (hash_3d(world_seed ^ salt ^ 5, rx, slot * 16 + 5, rz) * 4.0) as i32
                };
                let cr = mr + 7;
                (cr, cr, cr, mr, 0.0, 0.0, Vec::new(), cr + 2, cr + 2)
            }
            DeepLandmarkKind::SlantedMonoliths => {
                let crx = if small_world {
                    13
                } else {
                    14 + (hash_3d(world_seed ^ salt ^ 5, rx, slot * 16 + 5, rz) * 6.0) as i32
                };
                let crz = if small_world {
                    13
                } else {
                    14 + (hash_3d(world_seed ^ salt ^ 6, rx, slot * 16 + 6, rz) * 6.0) as i32
                };
                let dh = if small_world {
                    14
                } else {
                    16 + (hash_3d(world_seed ^ salt ^ 7, rx, slot * 16 + 7, rz) * 8.0) as i32
                };
                let tilt_mag = 0.30 + hash_3d(world_seed ^ salt ^ 8, rx, slot * 16 + 8, rz) * 0.14;
                let count =
                    4 + (hash_3d(world_seed ^ salt ^ 9, rx, slot * 16 + 9, rz) * 3.9) as usize;
                let mut ms = Vec::with_capacity(count);
                for mi in 0..count {
                    let mang = (mi as f32) * std::f32::consts::TAU / (count as f32) + angle;
                    let dist = 3.0
                        + hash_3d(
                            world_seed ^ salt ^ (10 + mi as u64),
                            rx,
                            slot * 16 + mi as i32,
                            rz,
                        ) * 6.5;
                    let ox = (mang.cos() * dist).round() as i32;
                    let oz = (mang.sin() * dist).round() as i32;
                    let hw = if mi == 0 { 2 } else { 1 };
                    let h = if small_world {
                        10 + (mi as i32 % 4) * 2
                    } else {
                        11 + (mi as i32 % 5) * 2
                    };
                    ms.push((ox, oz, hw, h));
                }
                (
                    crx,
                    crz,
                    dh,
                    0,
                    angle.cos() * tilt_mag,
                    angle.sin() * tilt_mag,
                    ms,
                    4,
                    dh + 2,
                )
            }
            DeepLandmarkKind::ThermalPrismCrossing => {
                if cy - 8 < lava_table_y + 4 || cy + 16 >= surf - 18 {
                    continue;
                }
                if cy - 4 <= aquifer_y + 2
                    && [(0, 0), (12, 0), (-12, 0), (0, 12), (0, -12)]
                        .iter()
                        .any(|&(ox, oz)| {
                            sample_aquifer_basin_mask(world_seed, cx + ox, cz + oz) > 0.38
                        })
                {
                    continue;
                }
                (17, 17, 16, 0, 0.0, 0.0, Vec::new(), 10, 18)
            }
            DeepLandmarkKind::BuriedAetherRing => {
                let ring_r = if small_world {
                    8 + (hash_3d(world_seed ^ salt ^ 5, rx, slot * 16 + 5, rz) * 2.0) as i32
                } else {
                    9 + (hash_3d(world_seed ^ salt ^ 5, rx, slot * 16 + 5, rz) * 2.99) as i32
                };
                (16, 16, 15, ring_r, 0.0, 0.0, Vec::new(), ring_r + 3, 16)
            }
            DeepLandmarkKind::CollapsedMetroVault => {
                let along_x = ((rx ^ rz ^ slot) & 1) == 0;
                let (crx, crz) = if along_x { (18, 10) } else { (10, 18) };
                (crx, crz, 11, 0, 0.0, 0.0, Vec::new(), 4, 13)
            }
            DeepLandmarkKind::KinGenesisChamber => (15, 15, 14, 0, 0.0, 0.0, Vec::new(), 4, 16),
        };

        let pad_xz = rx_v.max(rz_v) + 4;
        out.push(DeepLandmarkSpec {
            kind,
            cx,
            cy,
            cz,
            rx: rx_v,
            rz: rz_v,
            dome_h,
            moon_r,
            tilt_x,
            tilt_z,
            angle,
            monoliths,
            min_x: cx - pad_xz,
            max_x: cx + pad_xz,
            min_y: (cy - pad_y_lo).max(4),
            max_y: (cy + pad_y_hi).min(max_y_check),
            min_z: cz - pad_xz,
            max_z: cz + pad_xz,
        });
    }
    out
}

fn get_cached_region_deep_landmarks(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> std::sync::Arc<Vec<DeepLandmarkSpec>> {
    let key = (world_seed, world_ceiling, rx, rz);
    DEEP_LANDMARK_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = std::sync::Arc::new(generate_region_deep_landmarks(
            world_seed,
            world_ceiling,
            rx,
            rz,
        ));
        cell.borrow_mut().insert(key, std::sync::Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_deep_landmarks(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> Vec<DeepLandmarkSpec> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let rx0 = base_wx.div_euclid(DEEP_LANDMARK_REGION_SIZE);
    let rz0 = base_wz.div_euclid(DEEP_LANDMARK_REGION_SIZE);
    let mut out = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_deep_landmarks(world_seed, world_ceiling, rx, rz);
            for lm in list.iter() {
                if lm.max_x >= base_wx - 2
                    && lm.min_x <= max_wx + 2
                    && lm.max_z >= base_wz - 2
                    && lm.min_z <= max_wz + 2
                {
                    out.push(lm.clone());
                }
            }
        }
    }
    out
}

#[inline]
fn point_in_prism_water(lm: &DeepLandmarkSpec, wx: i32, wy: i32, wz: i32) -> bool {
    if lm.kind != DeepLandmarkKind::ThermalPrismCrossing || wy < lm.cy + 2 || wy > lm.cy + 3 {
        return false;
    }
    let dx = (wx - lm.cx) as f32;
    let dz = (wz - lm.cz) as f32;
    let wdir_x = -lm.angle.sin();
    let wdir_z = lm.angle.cos();
    let along = (dx * wdir_x + dz * wdir_z).abs();
    let across = (dx * lm.angle.cos() + dz * lm.angle.sin()).abs();
    along <= 12.0 && across <= 2.4
}

#[inline]
fn point_in_prism_lava(lm: &DeepLandmarkSpec, wx: i32, wy: i32, wz: i32) -> bool {
    if lm.kind != DeepLandmarkKind::ThermalPrismCrossing || wy < lm.cy - 5 || wy > lm.cy - 4 {
        return false;
    }
    let dx = (wx - lm.cx) as f32;
    let dz = (wz - lm.cz) as f32;
    let ldir_x = lm.angle.cos();
    let ldir_z = lm.angle.sin();
    let along = (dx * ldir_x + dz * ldir_z).abs();
    let across = (-dx * ldir_z + dz * ldir_x).abs();
    along <= 13.0 && across <= 2.8
}

#[inline]
fn point_in_any_deep_prism_water(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wy: i32,
    wz: i32,
) -> bool {
    if world_ceiling == 0 {
        return false;
    }
    let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
    let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
    let rx0 = (cx * CHUNK_SIZE_X as i32).div_euclid(DEEP_LANDMARK_REGION_SIZE);
    let rz0 = (cz * CHUNK_SIZE_Z as i32).div_euclid(DEEP_LANDMARK_REGION_SIZE);
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_deep_landmarks(world_seed, world_ceiling, rx, rz);
            for lm in list.iter() {
                if lm.kind == DeepLandmarkKind::ThermalPrismCrossing
                    && wx >= lm.min_x
                    && wx <= lm.max_x
                    && wz >= lm.min_z
                    && wz <= lm.max_z
                    && point_in_prism_water(lm, wx, wy, wz)
                {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn point_in_any_deep_prism_lava(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wy: i32,
    wz: i32,
) -> bool {
    if world_ceiling == 0 {
        return false;
    }
    let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
    let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
    let rx0 = (cx * CHUNK_SIZE_X as i32).div_euclid(DEEP_LANDMARK_REGION_SIZE);
    let rz0 = (cz * CHUNK_SIZE_Z as i32).div_euclid(DEEP_LANDMARK_REGION_SIZE);
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_deep_landmarks(world_seed, world_ceiling, rx, rz);
            for lm in list.iter() {
                if lm.kind == DeepLandmarkKind::ThermalPrismCrossing
                    && wx >= lm.min_x
                    && wx <= lm.max_x
                    && wz >= lm.min_z
                    && wz <= lm.max_z
                    && point_in_prism_lava(lm, wx, wy, wz)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Projects 2D point `(px, pz)` onto segment `(x0, z0) -> (x1, z1)`, returning `(t, dist)`.
#[inline]
fn point_to_seg_2d(px: f32, pz: f32, x0: f32, z0: f32, x1: f32, z1: f32) -> (f32, f32) {
    let vx = x1 - x0;
    let vz = z1 - z0;
    let len_sq = vx * vx + vz * vz;
    if len_sq <= 1e-4 {
        return (0.0, (px - x0).hypot(pz - z0));
    }
    let t = (((px - x0) * vx + (pz - z0) * vz) / len_sq).clamp(0.0, 1.0);
    let cx = x0 + vx * t;
    let cz = z0 + vz * t;
    (t, (px - cx).hypot(pz - cz))
}

/// Generates all deterministic subterranean spring/vent-fed downhill river chains anchored
/// inside the `128×128` region `(rx, rz)`.
fn generate_region_sub_rivers(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<SubterraneanRiver> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    let slots = sub_river_slots_for_ceiling(world_ceiling);
    let small_world = world_ceiling <= 600;
    let max_y_check = (CHUNK_SIZE_Y as i32) - 8;
    let reg_x0 = rx * SUB_RIVER_REGION_SIZE;
    let reg_z0 = rz * SUB_RIVER_REGION_SIZE;

    let mut out = Vec::with_capacity((slots as usize) * 2);

    for kind in [SubRiverKind::Water, SubRiverKind::Lava] {
        let k_salt = match kind {
            SubRiverKind::Water => 0x5741_5200u64,
            SubRiverKind::Lava => 0x4C41_5200u64,
        };
        let basin_kind = match kind {
            SubRiverKind::Water => BasinFluidKind::Water,
            SubRiverKind::Lava => BasinFluidKind::Lava,
        };

        for slot in 0..slots {
            let s_salt = k_salt ^ ((slot as u64).wrapping_mul(0x9E37_0123));
            let sx = reg_x0
                + 12
                + (hash_3d(world_seed ^ s_salt ^ 1, rx, slot * 16 + 1, rz) * 104.0).round() as i32;
            let sz = reg_z0
                + 12
                + (hash_3d(world_seed ^ s_salt ^ 2, rx, slot * 16 + 2, rz) * 104.0).round() as i32;
            if (sx as i64) * (sx as i64) + (sz as i64) * (sz as i64) < 56 * 56 {
                continue;
            }
            let surf = crate::world::sample_raw_continental_height_with_ceiling(
                world_seed,
                world_ceiling,
                sx,
                sz,
            )
            .min(max_y_check);

            let (range_lo, range_hi, min_cover_lava) = match kind {
                SubRiverKind::Water => {
                    let lo = aquifer_y + if small_world { 10 } else { 18 };
                    let hi = surf - if small_world { 14 } else { 22 };
                    if surf < sea_level - 12 || hi <= lo + 4 {
                        continue;
                    }
                    (lo, hi, 0)
                }
                SubRiverKind::Lava => {
                    let volc = crate::volcano::volcanic_region_hazard(world_seed, sx, sz);
                    if slot + 1 == slots
                        && volc < 0.35
                        && value_noise_2d(
                            world_seed ^ 0x4C41_6E01,
                            sx as f32 * 0.0065,
                            sz as f32 * 0.0065,
                        ) <= 0.35
                    {
                        continue;
                    }
                    let min_cover = if small_world {
                        12
                    } else if volc >= 0.65 {
                        (sea_level / 26).clamp(14, 28)
                    } else {
                        (sea_level / 18).clamp(18, 48)
                    };
                    let lo = lava_table_y + if small_world { 8 } else { 14 };
                    let hi = surf - min_cover;
                    if hi <= lo + 4 {
                        continue;
                    }
                    (lo, hi, min_cover)
                }
            };

            let span = (range_hi - range_lo) as f32;
            let band_lo = range_lo + (span * (slot as f32) / (slots as f32)) as i32;
            let band_hi =
                (range_lo + (span * ((slot + 1) as f32) / (slots as f32)) as i32).max(band_lo);
            let yt = hash_3d(world_seed ^ s_salt ^ 3, rx, slot * 16 + 3, rz);
            let sy = band_lo + ((band_hi - band_lo) as f32 * yt).round() as i32;

            let (src_rx, src_rz, src_depth, src_dome_h) = if small_world {
                (
                    4.8 + hash_3d(world_seed ^ s_salt ^ 4, rx, slot * 16 + 4, rz) * 1.2,
                    4.8 + hash_3d(world_seed ^ s_salt ^ 5, rx, slot * 16 + 5, rz) * 1.2,
                    2,
                    4 + (hash_3d(world_seed ^ s_salt ^ 6, rx, slot * 16 + 6, rz) * 2.0).round()
                        as i32,
                )
            } else {
                (
                    5.3 + hash_3d(world_seed ^ s_salt ^ 4, rx, slot * 16 + 4, rz) * 2.0,
                    5.3 + hash_3d(world_seed ^ s_salt ^ 5, rx, slot * 16 + 5, rz) * 2.0,
                    2 + (hash_3d(world_seed ^ s_salt ^ 6, rx, slot * 16 + 6, rz) * 1.0).round()
                        as i32,
                    5 + (hash_3d(world_seed ^ s_salt ^ 7, rx, slot * 16 + 7, rz) * 3.0).round()
                        as i32,
                )
            };
            if sy + src_dome_h >= surf - 7 {
                continue;
            }

            let source_pool = SubRiverPool {
                cx: sx,
                cy: sy,
                cz: sz,
                rx: src_rx,
                rz: src_rz,
                depth: src_depth,
                dome_h: src_dome_h,
            };

            let nearby_basins = collect_basins_around_point(
                world_seed,
                world_ceiling,
                sx,
                sz,
                aquifer_y,
                lava_table_y,
                basin_kind,
            );
            let max_drop_global = (sea_level / 8).clamp(20, 88);
            let mut target_basin: Option<(BasinSpec, f32)> = None;
            for b in &nearby_basins {
                let d = ((b.cx - sx) as f32).hypot((b.cz - sz) as f32);
                if !(28.0..=100.0).contains(&d) {
                    continue;
                }
                let local_max_drop =
                    max_drop_global.min(((d / 5.5) * 4.0).clamp(16.0, 60.0) as i32);
                if b.cy <= sy - 3 && b.cy >= sy - local_max_drop
                    && target_basin.is_none_or(|(_, bd)| d < bd) {
                        target_basin = Some((*b, d));
                    }
            }

            let deep_target_y = match kind {
                SubRiverKind::Water => {
                    if target_basin.is_none()
                        && sy <= aquifer_y + (sea_level / 10).clamp(14, 52)
                        && sample_aquifer_basin_mask(world_seed, sx, sz) > 0.46
                    {
                        Some(aquifer_y)
                    } else {
                        None
                    }
                }
                SubRiverKind::Lava => {
                    if target_basin.is_none() && sy <= lava_table_y + (sea_level / 10).clamp(12, 46)
                    {
                        Some(lava_table_y)
                    } else {
                        None
                    }
                }
            };

            let floor_limit = match kind {
                SubRiverKind::Water => aquifer_y + if small_world { 6 } else { 10 },
                SubRiverKind::Lava => lava_table_y + if small_world { 6 } else { 10 },
            };

            let step_len = 5.5_f32;
            let (total_steps, target_y, mut drains_to_existing, target_xz): (
                usize,
                i32,
                bool,
                Option<(f32, f32)>,
            ) = if let Some((b, d)) = target_basin {
                let steps = ((d / step_len).ceil() as usize + 1).clamp(6, 19);
                (steps, b.cy, true, Some((b.cx as f32, b.cz as f32)))
            } else if let Some(ty) = deep_target_y {
                let steps = 8
                    + (hash_3d(world_seed ^ s_salt ^ 8, rx, slot * 16 + 8, rz) * 7.0).round()
                        as usize;
                (steps.clamp(8, 15), ty, true, None)
            } else {
                let steps = 10
                    + (hash_3d(world_seed ^ s_salt ^ 8, rx, slot * 16 + 8, rz) * 7.0).round()
                        as usize;
                let max_sump_drop = (sy - floor_limit).max(6);
                let desired_drop = (6
                    + (hash_3d(world_seed ^ s_salt ^ 9, rx, slot * 16 + 9, rz) * 18.0).round()
                        as i32)
                    .min(max_sump_drop);
                (
                    steps.clamp(10, 17),
                    (sy - desired_drop).max(floor_limit),
                    false,
                    None,
                )
            };

            let base_depth = if kind == SubRiverKind::Lava || small_world {
                2
            } else {
                3
            };
            let base_vault_h = if small_world {
                4 + (hash_3d(world_seed ^ s_salt ^ 10, rx, slot * 16 + 10, rz) * 2.0).round() as i32
            } else {
                6 + (hash_3d(world_seed ^ s_salt ^ 10, rx, slot * 16 + 10, rz) * 3.0).round() as i32
            };
            let start_hw = if small_world { 2.1 } else { 2.7 };
            let end_hw = if small_world {
                2.7 + hash_3d(world_seed ^ s_salt ^ 11, rx, slot * 16 + 11, rz) * 0.8
            } else {
                3.5 + hash_3d(world_seed ^ s_salt ^ 11, rx, slot * 16 + 11, rz) * 1.2
            };

            let mut nodes = Vec::with_capacity(total_steps + 1);
            nodes.push(SubRiverNode {
                x: sx as f32,
                y: sy,
                z: sz as f32,
                half_w: start_hw,
                depth: base_depth,
                vault_h: base_vault_h,
            });

            let mut px = sx as f32;
            let mut pz = sz as f32;
            let mut py = sy;
            let mut heading =
                hash_3d(world_seed ^ s_salt ^ 12, rx, slot * 16 + 12, rz) * std::f32::consts::TAU;
            if let Some((tx, tz)) = target_xz {
                heading = (tz - pz).atan2(tx - px);
            }
            let mid_step = total_steps / 2;
            let cascade_roll = hash_3d(world_seed ^ s_salt ^ 13, rx, slot * 16 + 13, rz);
            let cascade_roll2 = hash_3d(world_seed ^ s_salt ^ 14, rx, slot * 16 + 14, rz);
            let mut aborted_early = false;

            for step in 1..=total_steps {
                let rem_steps = (total_steps - step + 1) as i32;
                let rem_drop = (py - target_y).max(0);
                let step_hash = hash_3d(
                    world_seed ^ s_salt ^ 15,
                    rx + step as i32,
                    slot * 16 + 15,
                    rz,
                );

                let (nx, nz) = if let Some((tx, tz)) = target_xz {
                    let dx = tx - px;
                    let dz = tz - pz;
                    let d = dx.hypot(dz);
                    if step == total_steps || d <= step_len * 1.4 {
                        (tx, tz)
                    } else {
                        let target_ang = dz.atan2(dx);
                        let meander = ((step as f32) * 0.72 + cascade_roll * std::f32::consts::TAU).sin() * 0.30;
                        let ang = target_ang + meander * (d / 40.0).clamp(0.15, 1.0);
                        (px + ang.cos() * step_len, pz + ang.sin() * step_len)
                    }
                } else {
                    let drift = (step_hash - 0.5) * 0.55;
                    heading += drift;
                    (px + heading.cos() * step_len, pz + heading.sin() * step_len)
                };

                // Hard horizontal radius bound so the entire river + pool radii stay inside ±128 of region.
                let from_src_d = (nx - sx as f32).hypot(nz - sz as f32);
                if from_src_d > 104.0 {
                    aborted_early = true;
                    break;
                }
                let nxi = nx.round() as i32;
                let nzi = nz.round() as i32;
                if (nxi as i64) * (nxi as i64) + (nzi as i64) * (nzi as i64) < 52 * 52 {
                    aborted_early = true;
                    break;
                }

                let next_y = if step == total_steps {
                    target_y.min(py)
                } else if target_xz.is_none()
                    && deep_target_y.is_none()
                    && step == mid_step
                    && rem_drop >= 6
                    && cascade_roll > 0.45
                {
                    let drop = (3 + (cascade_roll2 * 6.0).round() as i32).min(rem_drop);
                    (py - drop).max(target_y)
                } else if rem_drop > rem_steps {
                    let drop = ((rem_drop + rem_steps - 1) / rem_steps)
                        .clamp(2, 9)
                        .min(rem_drop);
                    (py - drop).max(target_y)
                } else if rem_drop > 0 {
                    if step_hash < (rem_drop as f32) / (rem_steps as f32) {
                        py - 1
                    } else {
                        py
                    }
                } else {
                    py
                };

                let next_surf = crate::world::sample_raw_continental_height_with_ceiling(
                    world_seed,
                    world_ceiling,
                    nxi,
                    nzi,
                )
                .min(max_y_check);
                let cover_ok = match kind {
                    SubRiverKind::Water => {
                        next_surf >= sea_level - 10 && next_y + base_vault_h < next_surf - 7
                    }
                    SubRiverKind::Lava => {
                        next_y + base_vault_h < next_surf - (min_cover_lava / 2).max(8)
                    }
                };
                if !cover_ok {
                    aborted_early = true;
                    break;
                }

                let t_frac = (step as f32) / (total_steps as f32);
                nodes.push(SubRiverNode {
                    x: nx,
                    y: next_y,
                    z: nz,
                    half_w: start_hw + (end_hw - start_hw) * t_frac,
                    depth: base_depth,
                    vault_h: base_vault_h,
                });
                px = nx;
                pz = nz;
                py = next_y;

                if target_xz.is_some_and(|(tx, tz)| (px - tx).hypot(pz - tz) < 0.5) {
                    if py > target_y {
                        // Ensure final snapped basin node drops cleanly into receiving basin elevation.
                        nodes.last_mut().expect("non-empty").y = target_y;
                    }
                    break;
                }
            }

            if nodes.len() < 4 {
                continue;
            }
            if aborted_early {
                drains_to_existing = false;
            } else if target_basin.is_some() {
                // Only keep drains_to_existing if we actually snapped onto the basin center.
                if let Some((tx, tz)) = target_xz {
                    if (px - tx).hypot(pz - tz) > 2.0 {
                        drains_to_existing = false;
                    }
                }
            } else if deep_target_y.is_some()
                && kind == SubRiverKind::Water
                && sample_aquifer_basin_mask(world_seed, px.round() as i32, pz.round() as i32)
                    <= 0.44
            {
                drains_to_existing = false;
            }

            let terminal_pool = if drains_to_existing {
                None
            } else {
                let last = *nodes.last().expect("non-empty");
                let (trx, trz, td, tdh) = if small_world {
                    (
                        4.8 + hash_3d(world_seed ^ s_salt ^ 16, rx, slot * 16 + 16, rz) * 1.4,
                        4.8 + hash_3d(world_seed ^ s_salt ^ 17, rx, slot * 16 + 17, rz) * 1.4,
                        2 + (hash_3d(world_seed ^ s_salt ^ 18, rx, slot * 16 + 18, rz) * 1.0)
                            .round() as i32,
                        5 + (hash_3d(world_seed ^ s_salt ^ 19, rx, slot * 16 + 19, rz) * 2.0)
                            .round() as i32,
                    )
                } else {
                    (
                        5.5 + hash_3d(world_seed ^ s_salt ^ 16, rx, slot * 16 + 16, rz) * 3.0,
                        5.5 + hash_3d(world_seed ^ s_salt ^ 17, rx, slot * 16 + 17, rz) * 3.0,
                        3 + (hash_3d(world_seed ^ s_salt ^ 18, rx, slot * 16 + 18, rz) * 1.0)
                            .round() as i32,
                        6 + (hash_3d(world_seed ^ s_salt ^ 19, rx, slot * 16 + 19, rz) * 3.0)
                            .round() as i32,
                    )
                };
                Some(SubRiverPool {
                    cx: last.x.round() as i32,
                    cy: last.y,
                    cz: last.z.round() as i32,
                    rx: trx,
                    rz: trz,
                    depth: td,
                    dome_h: tdh,
                })
            };

            let mut min_x = i32::MAX;
            let mut max_x = i32::MIN;
            let mut min_y = i32::MAX;
            let mut max_y = i32::MIN;
            let mut min_z = i32::MAX;
            let mut max_z = i32::MIN;

            let expand_pool = |p: &SubRiverPool,
                               mnx: &mut i32,
                               mxx: &mut i32,
                               mny: &mut i32,
                               mxy: &mut i32,
                               mnz: &mut i32,
                               mxz: &mut i32| {
                let pxp = (p.rx + 3.0).ceil() as i32;
                let pzp = (p.rz + 3.0).ceil() as i32;
                *mnx = (*mnx).min(p.cx - pxp);
                *mxx = (*mxx).max(p.cx + pxp);
                *mnz = (*mnz).min(p.cz - pzp);
                *mxz = (*mxz).max(p.cz + pzp);
                *mny = (*mny).min(p.cy - p.depth - 3);
                *mxy = (*mxy).max(p.cy + p.dome_h + 2);
            };
            expand_pool(
                &source_pool,
                &mut min_x,
                &mut max_x,
                &mut min_y,
                &mut max_y,
                &mut min_z,
                &mut max_z,
            );
            if let Some(ref tp) = terminal_pool {
                expand_pool(
                    tp, &mut min_x, &mut max_x, &mut min_y, &mut max_y, &mut min_z, &mut max_z,
                );
            }
            for w in nodes.windows(2) {
                let n0 = w[0];
                let n1 = w[1];
                let pad0 = (n0.half_w + 3.5).ceil() as i32;
                let pad1 = (n1.half_w + 3.5).ceil() as i32;
                min_x = min_x
                    .min((n0.x.floor() as i32) - pad0)
                    .min((n1.x.floor() as i32) - pad1);
                max_x = max_x
                    .max((n0.x.ceil() as i32) + pad0)
                    .max((n1.x.ceil() as i32) + pad1);
                min_z = min_z
                    .min((n0.z.floor() as i32) - pad0)
                    .min((n1.z.floor() as i32) - pad1);
                max_z = max_z
                    .max((n0.z.ceil() as i32) + pad0)
                    .max((n1.z.ceil() as i32) + pad1);
                min_y = min_y.min(n0.y - n0.depth - 4).min(n1.y - n1.depth - 4);
                max_y = max_y.max(n0.y + n0.vault_h + 2).max(n1.y + n1.vault_h + 2);
                if n0.y - n1.y >= 2 {
                    let pr = ((n1.half_w + 2.2).max(4.5) + 3.0).ceil() as i32;
                    min_x = min_x.min((n1.x.floor() as i32) - pr);
                    max_x = max_x.max((n1.x.ceil() as i32) + pr);
                    min_z = min_z.min((n1.z.floor() as i32) - pr);
                    max_z = max_z.max((n1.z.ceil() as i32) + pr);
                    min_y = min_y.min(n1.y - 5);
                }
            }

            out.push(SubterraneanRiver {
                kind,
                nodes,
                source_pool,
                terminal_pool,
                drains_to_existing,
                min_x,
                max_x,
                min_y,
                max_y,
                min_z,
                max_z,
            });
        }
    }
    out
}

/// Continuous elevation along a `SubterraneanRibbon` segment for smooth steep diagonal ramps.
#[inline]
fn sub_ribbon_seg_top_y(n0_y: i32, n1_y: i32, t: f32) -> i32 {
    ((n0_y as f32) + ((n1_y - n0_y) as f32) * t).round() as i32
}

/// Generates deterministic surreal cavern-weaving aqueduct ribbons anchored inside
/// the `128×128` region `(rx, rz)`.
fn generate_region_sub_ribbons(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<SubterraneanRibbon> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    let slots = sub_ribbon_slots_for_ceiling(world_ceiling);
    let small_world = world_ceiling <= 600;
    let max_y_check = (CHUNK_SIZE_Y as i32) - 8;
    let reg_x0 = rx * SUB_RIBBON_REGION_SIZE;
    let reg_z0 = rz * SUB_RIBBON_REGION_SIZE;

    let mut out = Vec::with_capacity((slots as usize) * 2);

    for kind in [SubRiverKind::Water, SubRiverKind::Lava] {
        let k_salt = match kind {
            SubRiverKind::Water => 0x5249_4257u64,
            SubRiverKind::Lava => 0x5249_424Cu64,
        };
        for slot in 0..=slots {
            let s_salt = k_salt ^ ((slot as u64).wrapping_mul(0x9E37_79B9));
            let ax = reg_x0
                + 16
                + (hash_3d(world_seed ^ s_salt ^ 1, rx, slot * 24 + 1, rz) * 96.0).round() as i32;
            let az = reg_z0
                + 16
                + (hash_3d(world_seed ^ s_salt ^ 2, rx, slot * 24 + 2, rz) * 96.0).round() as i32;
            if (ax as i64) * (ax as i64) + (az as i64) * (az as i64) < 36 * 36 {
                continue;
            }
            let surf = crate::world::sample_raw_continental_height_with_ceiling(
                world_seed,
                world_ceiling,
                ax,
                az,
            )
            .min(max_y_check);

            let (range_lo, range_hi) = match kind {
                SubRiverKind::Water => {
                    let lo = aquifer_y + if small_world { 12 } else { 22 };
                    let hi = surf - if small_world { 16 } else { 24 };
                    if hi <= lo + 6 {
                        continue;
                    }
                    (lo, hi)
                }
                SubRiverKind::Lava => {
                    let volc = crate::volcano::volcanic_region_hazard(world_seed, ax, az);
                    let min_cover = if small_world {
                        14
                    } else if volc >= 0.60 {
                        (sea_level / 24).clamp(16, 30)
                    } else {
                        (sea_level / 16).clamp(20, 50)
                    };
                    let lo = lava_table_y + if small_world { 10 } else { 18 };
                    let hi = surf - min_cover;
                    if hi <= lo + 6 {
                        continue;
                    }
                    (lo, hi)
                }
            };

            let span = (range_hi - range_lo) as f32;
            let (band_lo, band_hi) = if slot < slots {
                let lo = range_lo + (span * (slot as f32) / (slots as f32)) as i32;
                let hi = (range_lo + (span * ((slot + 1) as f32) / (slots as f32)) as i32).max(lo);
                (lo, hi)
            } else {
                let lo = range_lo + (span * 0.15) as i32;
                let hi = (range_lo + (span * 0.85) as i32).max(lo);
                (lo, hi)
            };
            let yt = hash_3d(world_seed ^ s_salt ^ 3, rx, slot * 24 + 3, rz);
            let base_y = band_lo + ((band_hi - band_lo) as f32 * yt).round() as i32;
            let surf_clim =
                crate::biomes::sample_biome_at(world_seed, ax, az, crate::biomes::builtin_biomes())
                    .climate;
            let local_biome =
                sample_cave_biome_at(world_seed, world_ceiling, ax, base_y, az, surf, surf_clim);
            let is_affinity = is_ribbon_affinity_biome(local_biome);
            if slot == slots && !is_affinity {
                continue;
            }

            let mut total_nodes = 20
                + (hash_3d(world_seed ^ s_salt ^ 4, rx, slot * 24 + 4, rz) * 10.0).round() as usize;
            if is_affinity {
                total_nodes += 4;
            }
            let base_heading =
                hash_3d(world_seed ^ s_salt ^ 5, rx, slot * 24 + 5, rz) * std::f32::consts::TAU;
            let bend_kind = ((slot as u32)
                + (hash_3d(world_seed ^ s_salt ^ 23, rx, slot * 24 + 23, rz) * 4.0) as u32)
                % 4;
            let sweep_amp = 0.55
                + hash_3d(world_seed ^ s_salt ^ 6, rx, slot * 24 + 6, rz) * 0.70
                + if bend_kind == 2 { 0.30 } else { 0.0 };
            let sweep_cycles =
                0.85 + hash_3d(world_seed ^ s_salt ^ 7, rx, slot * 24 + 7, rz) * 1.15;
            let sweep_phase =
                hash_3d(world_seed ^ s_salt ^ 8, rx, slot * 24 + 8, rz) * std::f32::consts::TAU;
            let vertical_scale = ((range_hi - range_lo) as f32 / 360.0).clamp(0.45, 1.55);
            let h9 = hash_3d(world_seed ^ s_salt ^ 9, rx, slot * 24 + 9, rz);
            let ramp_mag = if small_world {
                ((30.0 + h9 * 24.0) * vertical_scale).max(14.0)
            } else {
                (30.0 + h9 * 24.0) * vertical_scale
            };
            let diag_mag = if small_world {
                ((44.0 + h9 * 30.0) * vertical_scale).max(18.0)
            } else {
                (44.0 + h9 * 30.0) * vertical_scale
            };
            let wave_amp = if small_world {
                ((12.0 + h9 * 8.0) * vertical_scale).max(6.0)
            } else {
                (12.0 + h9 * 8.0) * vertical_scale
            };
            let wave_cycles =
                1.0 + hash_3d(world_seed ^ s_salt ^ 10, rx, slot * 24 + 10, rz) * 1.25;
            let wave_phase =
                hash_3d(world_seed ^ s_salt ^ 11, rx, slot * 24 + 11, rz) * std::f32::consts::TAU;
            let h12 = hash_3d(world_seed ^ s_salt ^ 12, rx, slot * 24 + 12, rz);
            let base_hw = if bend_kind <= 2 {
                if small_world {
                    1.65 + h12 * 0.60
                } else {
                    1.85 + h12 * 0.80
                }
            } else if small_world {
                1.85 + h12 * 0.70
            } else {
                2.15 + h12 * 1.00
            };
            let depth = if kind == SubRiverKind::Lava || small_world {
                2
            } else {
                2 + (hash_3d(world_seed ^ s_salt ^ 13, rx, slot * 24 + 13, rz) * 1.0).round() as i32
            };
            let base_vault_h = if small_world {
                6 + (hash_3d(world_seed ^ s_salt ^ 14, rx, slot * 24 + 14, rz) * 2.0).round() as i32
            } else {
                9 + (hash_3d(world_seed ^ s_salt ^ 14, rx, slot * 24 + 14, rz) * 3.0).round() as i32
            };
            let vault_h = if is_affinity {
                (base_vault_h + 2).min((surf - 12 - base_y).max(base_vault_h))
            } else {
                base_vault_h
            };
            let min_y_floor = match kind {
                SubRiverKind::Water => (aquifer_y + 6).max(lava_table_y + 10).max(10),
                SubRiverKind::Lava => (lava_table_y + 6).max(10),
            };
            if base_y < min_y_floor || base_y + vault_h >= surf - 10 {
                continue;
            }
            let headroom_up = (surf - 14 - vault_h) - base_y;
            let headroom_down = base_y - min_y_floor;
            let bend_up = if headroom_up >= 32 && headroom_down < 24 {
                true
            } else if headroom_down >= 32 && headroom_up < 24 {
                false
            } else {
                ((slot & 1) == 1) && headroom_up >= 24
            };

            // Keep `step_len >= 3.05` with `dy.clamp(-3, 3)` (`3 / 3.05 < 1.0`) so every 4-connected step stays <= 1 block high.
            let step_len = if bend_kind <= 2 { 3.05_f32 } else { 3.20_f32 };
            let mut nodes = Vec::with_capacity(total_nodes);
            let mut px = ax as f32;
            let mut pz = az as f32;
            let mut py = base_y;
            nodes.push(SubRibbonNode {
                x: px,
                y: py,
                z: pz,
                half_w: base_hw,
                depth,
                vault_h,
            });

            for idx in 1..total_nodes {
                let progress = (idx as f32) / ((total_nodes - 1).max(1) as f32);
                let ang = base_heading
                    + sweep_amp
                        * (progress * std::f32::consts::TAU * sweep_cycles + sweep_phase).sin();
                let nx = px + ang.cos() * step_len;
                let nz = pz + ang.sin() * step_len;
                if (nx - ax as f32).hypot(nz - az as f32) > 98.0 {
                    break;
                }
                let nxi = nx.round() as i32;
                let nzi = nz.round() as i32;
                if (nxi as i64) * (nxi as i64) + (nzi as i64) * (nzi as i64) < 28 * 28 {
                    break;
                }
                let local_surf = crate::world::sample_raw_continental_height_with_ceiling(
                    world_seed,
                    world_ceiling,
                    nxi,
                    nzi,
                )
                .min(max_y_check);
                let y_offset = match bend_kind {
                    0 => {
                        // Steep plunge & bend chute via smoothstep across progress 0.18..=0.82.
                        let u = ((progress - 0.18) / 0.64).clamp(0.0, 1.0);
                        let s = u * u * (3.0 - 2.0 * u);
                        let sign = if bend_up { 1.0 } else { -1.0 };
                        sign * ramp_mag * s
                    }
                    1 => {
                        // Soaring full-length ~45-degree diagonal sky-chute with gentle arch.
                        let sign = if bend_up { 1.0 } else { -1.0 };
                        sign * diag_mag * (progress - 0.5)
                            + 3.5 * (progress * std::f32::consts::PI).sin()
                    }
                    2 => {
                        // Vertical cascading curtain chute with stepped steep S-descent/climb.
                        let sign = if bend_up { 1.0 } else { -1.0 };
                        let stepped = (progress
                            + 0.12 * (progress * std::f32::consts::TAU * 2.0).sin())
                        .clamp(0.0, 1.0);
                        sign * ramp_mag * stepped
                    }
                    _ => {
                        // High-amplitude undulating S-wave ribbon.
                        let w1 =
                            (progress * std::f32::consts::TAU * wave_cycles + wave_phase).sin();
                        let w2 = (progress * std::f32::consts::TAU * 2.0 * wave_cycles
                            + wave_phase)
                            .sin();
                        wave_amp * (w1 + 0.35 * w2)
                    }
                };
                let target_y = base_y + y_offset.round() as i32;
                let ny = (py + (target_y - py).clamp(-3, 3))
                    .max(min_y_floor)
                    .min(max_y_check - vault_h - 4);
                if ny + vault_h >= local_surf - 10 {
                    break;
                }
                let hw_mod = 0.88 + 0.24 * (progress * std::f32::consts::PI).sin();
                nodes.push(SubRibbonNode {
                    x: nx,
                    y: ny,
                    z: nz,
                    half_w: base_hw * hw_mod,
                    depth,
                    vault_h,
                });
                px = nx;
                pz = nz;
                py = ny;
            }

            if nodes.len() < 8 {
                continue;
            }

            let first = nodes[0];
            let last = *nodes.last().expect("non-empty");
            let pool_r0 = 3.8 + hash_3d(world_seed ^ s_salt ^ 15, rx, slot * 24 + 15, rz) * 1.2;
            let pool_r1 = 3.8 + hash_3d(world_seed ^ s_salt ^ 16, rx, slot * 24 + 16, rz) * 1.2;
            let start_pool = SubRiverPool {
                cx: first.x.round() as i32,
                cy: first.y,
                cz: first.z.round() as i32,
                rx: pool_r0,
                rz: pool_r0,
                depth: depth.max(2),
                dome_h: vault_h.clamp(5, 8),
            };
            let end_pool = SubRiverPool {
                cx: last.x.round() as i32,
                cy: last.y,
                cz: last.z.round() as i32,
                rx: pool_r1,
                rz: pool_r1,
                depth: depth.max(2),
                dome_h: vault_h.clamp(5, 8),
            };

            // Add towering wide spillover cascades on drop chutes and mid-span bends.
            let is_drop_chute = bend_kind == 1 || bend_kind == 2;
            let h17 = hash_3d(world_seed ^ s_salt ^ 17, rx, slot * 24 + 17, rz);
            let cascade_count = if is_drop_chute {
                if h17 > 0.35 {
                    3usize
                } else {
                    2usize
                }
            } else if h17 > 0.40 {
                2usize
            } else {
                1usize
            };
            let curtain_r = if is_drop_chute {
                if bend_kind == 2 {
                    1.75
                } else {
                    1.65
                }
            } else {
                1.25
            };
            let mut cascades = Vec::with_capacity(cascade_count);
            let min_pool_y = match kind {
                SubRiverKind::Water => (aquifer_y + 2).max(lava_table_y + 8).max(8),
                SubRiverKind::Lava => (lava_table_y + 3).max(8),
            };
            for ci in 0..cascade_count {
                let frac = if cascade_count == 3 {
                    match ci {
                        0 => 0.26,
                        1 => 0.52,
                        _ => 0.78,
                    }
                } else if cascade_count == 2 {
                    if ci == 0 {
                        0.33
                    } else {
                        0.68
                    }
                } else {
                    0.50
                };
                let n_idx = ((nodes.len() - 1) as f32 * frac)
                    .round()
                    .clamp(2.0, (nodes.len() - 3) as f32) as usize;
                let n = nodes[n_idx];
                let prev = nodes[n_idx - 1];
                let next = nodes[n_idx + 1];
                let tx = next.x - prev.x;
                let tz = next.z - prev.z;
                let tlen = tx.hypot(tz).max(1e-3);
                let side_sign = if ci % 2 == 0 { 1.0 } else { -1.0 };
                let perp_x = (-tz / tlen) * side_sign;
                let perp_z = (tx / tlen) * side_sign;
                let off = n.half_w + 1.1;
                let cx = (n.x + perp_x * off).round() as i32;
                let cz = (n.z + perp_z * off).round() as i32;
                if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 28 * 28 {
                    continue;
                }
                let h18 = hash_3d(
                    world_seed ^ s_salt ^ (18 + ci as u64),
                    rx,
                    slot * 24 + 18 + ci as i32,
                    rz,
                );
                let desired_drop = if is_drop_chute {
                    let raw = if small_world {
                        11.0 + h18 * 9.0
                    } else {
                        18.0 + h18 * 26.0
                    };
                    (raw * vertical_scale.max(0.85)).round() as i32
                } else if small_world {
                    7 + (h18 * 6.0).round() as i32
                } else {
                    10 + (h18 * 12.0).round() as i32
                };
                let pool_y = (n.y - desired_drop).max(min_pool_y);
                if pool_y > n.y - 5 {
                    continue;
                }
                let h20 = hash_3d(
                    world_seed ^ s_salt ^ (20 + ci as u64),
                    rx,
                    slot * 24 + 20 + ci as i32,
                    rz,
                );
                let pool_r = if is_drop_chute {
                    (4.5 + h20 * 2.0).max(curtain_r + 2.5)
                } else {
                    (3.8 + h20 * 1.6).max(curtain_r + 2.2)
                };
                let pool_depth = 2
                    + (hash_3d(
                        world_seed ^ s_salt ^ (22 + ci as u64),
                        rx,
                        slot * 24 + 22 + ci as i32,
                        rz,
                    ) * 1.0)
                        .round() as i32;
                cascades.push(SubRibbonCascade {
                    src_x: n.x,
                    src_z: n.z,
                    x: cx,
                    z: cz,
                    top_y: n.y,
                    pool_y,
                    pool_r,
                    pool_depth,
                    curtain_r,
                });
            }

            let mut min_x = i32::MAX;
            let mut max_x = i32::MIN;
            let mut min_y = i32::MAX;
            let mut max_y = i32::MIN;
            let mut min_z = i32::MAX;
            let mut max_z = i32::MIN;

            let expand_pool = |p: &SubRiverPool,
                               mnx: &mut i32,
                               mxx: &mut i32,
                               mny: &mut i32,
                               mxy: &mut i32,
                               mnz: &mut i32,
                               mxz: &mut i32| {
                let pxp = (p.rx + 3.0).ceil() as i32;
                let pzp = (p.rz + 3.0).ceil() as i32;
                *mnx = (*mnx).min(p.cx - pxp);
                *mxx = (*mxx).max(p.cx + pxp);
                *mnz = (*mnz).min(p.cz - pzp);
                *mxz = (*mxz).max(p.cz + pzp);
                *mny = (*mny).min(p.cy - p.depth - 3);
                *mxy = (*mxy).max(p.cy + p.dome_h + 2);
            };
            expand_pool(
                &start_pool,
                &mut min_x,
                &mut max_x,
                &mut min_y,
                &mut max_y,
                &mut min_z,
                &mut max_z,
            );
            expand_pool(
                &end_pool, &mut min_x, &mut max_x, &mut min_y, &mut max_y, &mut min_z, &mut max_z,
            );
            for w in nodes.windows(2) {
                let n0 = w[0];
                let n1 = w[1];
                let pad0 = (n0.half_w + 3.0).ceil() as i32;
                let pad1 = (n1.half_w + 3.0).ceil() as i32;
                min_x = min_x
                    .min((n0.x.floor() as i32) - pad0)
                    .min((n1.x.floor() as i32) - pad1);
                max_x = max_x
                    .max((n0.x.ceil() as i32) + pad0)
                    .max((n1.x.ceil() as i32) + pad1);
                min_z = min_z
                    .min((n0.z.floor() as i32) - pad0)
                    .min((n1.z.floor() as i32) - pad1);
                max_z = max_z
                    .max((n0.z.ceil() as i32) + pad0)
                    .max((n1.z.ceil() as i32) + pad1);
                min_y = min_y.min(n0.y - n0.depth - 12).min(n1.y - n1.depth - 12);
                max_y = max_y.max(n0.y + n0.vault_h + 2).max(n1.y + n1.vault_h + 2);
            }
            for c in &cascades {
                let cp = (c.pool_r + 3.0).ceil() as i32;
                min_x = min_x.min(c.x - cp).min(c.src_x.floor() as i32 - 2);
                max_x = max_x.max(c.x + cp).max(c.src_x.ceil() as i32 + 2);
                min_z = min_z.min(c.z - cp).min(c.src_z.floor() as i32 - 2);
                max_z = max_z.max(c.z + cp).max(c.src_z.ceil() as i32 + 2);
                min_y = min_y.min(c.pool_y - c.pool_depth - 3);
                max_y = max_y.max(c.top_y + 5);
            }

            out.push(SubterraneanRibbon {
                kind,
                nodes,
                start_pool,
                end_pool,
                cascades,
                min_x,
                max_x,
                min_y,
                max_y,
                min_z,
                max_z,
            });
        }
    }
    out
}

fn get_cached_region_sub_ribbons(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> std::sync::Arc<Vec<SubterraneanRibbon>> {
    let key = (world_seed, world_ceiling, rx, rz);
    SUB_RIBBON_REGION_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = std::sync::Arc::new(generate_region_sub_ribbons(
            world_seed,
            world_ceiling,
            rx,
            rz,
        ));
        cell.borrow_mut().insert(key, std::sync::Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_sub_ribbons(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> (Vec<SubterraneanRibbon>, Vec<SubterraneanRibbon>) {
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let min_qx = base_wx - 2;
    let max_qx = base_wx + (CHUNK_SIZE_X as i32) + 1;
    let min_qz = base_wz - 2;
    let max_qz = base_wz + (CHUNK_SIZE_Z as i32) + 1;
    let rx0 = base_wx.div_euclid(SUB_RIBBON_REGION_SIZE);
    let rz0 = base_wz.div_euclid(SUB_RIBBON_REGION_SIZE);

    let mut water = Vec::new();
    let mut lava = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_sub_ribbons(world_seed, world_ceiling, rx, rz);
            for r in list.iter() {
                if r.max_x < min_qx || r.min_x > max_qx || r.max_z < min_qz || r.min_z > max_qz {
                    continue;
                }
                match r.kind {
                    SubRiverKind::Water => water.push(r.clone()),
                    SubRiverKind::Lava => lava.push(r.clone()),
                }
            }
        }
    }
    (water, lava)
}

/// Pure world-coordinate membership test matching `stamp_underground_sub_ribbons` channel body
/// geometry (pools + aqueduct segments, excluding spillover cascades).
fn point_in_sub_ribbon_body(r: &SubterraneanRibbon, wx: i32, wy: i32, wz: i32) -> bool {
    if point_in_sub_river_pool(&r.start_pool, wx, wy, wz)
        || point_in_sub_river_pool(&r.end_pool, wx, wy, wz)
    {
        return true;
    }
    let px = wx as f32;
    let pz = wz as f32;
    for w in r.nodes.windows(2) {
        let n0 = w[0];
        let n1 = w[1];
        let hi_y = n0.y.max(n1.y);
        let lo_y = (n0.y.min(n1.y) - n0.depth + 1).max(6);
        if wy < lo_y || wy > hi_y {
            continue;
        }
        let (t, dist) = point_to_seg_2d(px, pz, n0.x, n0.z, n1.x, n1.z);
        let core_r = n0.half_w + (n1.half_w - n0.half_w) * t;
        if dist <= core_r {
            let top_y = sub_ribbon_seg_top_y(n0.y, n1.y, t);
            let bed_y = (top_y - n0.depth + 1).max(6);
            if wy >= bed_y && wy <= top_y {
                return true;
            }
        }
    }
    false
}

/// Pure world-coordinate membership test matching `stamp_underground_sub_ribbons` fluid geometry
/// (anchor pools, undulating aqueduct segments, spillover bridges, curtains, and plunge pools).
fn point_in_sub_ribbon(r: &SubterraneanRibbon, wx: i32, wy: i32, wz: i32) -> bool {
    if wx < r.min_x || wx > r.max_x || wz < r.min_z || wz > r.max_z || wy < r.min_y || wy > r.max_y
    {
        return false;
    }
    if point_in_sub_ribbon_body(r, wx, wy, wz) {
        return true;
    }
    let px = wx as f32;
    let pz = wz as f32;
    for c in &r.cascades {
        let d = ((wx - c.x) as f32).hypot((wz - c.z) as f32);
        if d <= c.curtain_r && wy > c.pool_y && wy <= c.top_y {
            return true;
        }
        if d <= c.pool_r && wy > c.pool_y - c.pool_depth && wy <= c.pool_y {
            return true;
        }
        if wy == c.top_y {
            let (_, d_bridge) = point_to_seg_2d(px, pz, c.src_x, c.src_z, c.x as f32, c.z as f32);
            if d_bridge <= c.curtain_r.min(1.45) {
                return true;
            }
        }
    }
    false
}

fn get_cached_region_sub_rivers(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> std::sync::Arc<Vec<SubterraneanRiver>> {
    let key = (world_seed, world_ceiling, rx, rz);
    SUB_RIVER_REGION_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = std::sync::Arc::new(generate_region_sub_rivers(
            world_seed,
            world_ceiling,
            rx,
            rz,
        ));
        cell.borrow_mut().insert(key, std::sync::Arc::clone(&arc));
        arc
    })
}

fn collect_chunk_sub_rivers(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> (Vec<SubterraneanRiver>, Vec<SubterraneanRiver>) {
    let base_wx = cx * (CHUNK_SIZE_X as i32);
    let base_wz = cz * (CHUNK_SIZE_Z as i32);
    let min_qx = base_wx - 2;
    let max_qx = base_wx + (CHUNK_SIZE_X as i32) + 1;
    let min_qz = base_wz - 2;
    let max_qz = base_wz + (CHUNK_SIZE_Z as i32) + 1;
    let rx0 = base_wx.div_euclid(SUB_RIVER_REGION_SIZE);
    let rz0 = base_wz.div_euclid(SUB_RIVER_REGION_SIZE);

    let mut water = Vec::new();
    let mut lava = Vec::new();
    for rz in (rz0 - 1)..=(rz0 + 1) {
        for rx in (rx0 - 1)..=(rx0 + 1) {
            let list = get_cached_region_sub_rivers(world_seed, world_ceiling, rx, rz);
            for r in list.iter() {
                if r.max_x < min_qx || r.min_x > max_qx || r.max_z < min_qz || r.min_z > max_qz {
                    continue;
                }
                match r.kind {
                    SubRiverKind::Water => water.push(r.clone()),
                    SubRiverKind::Lava => lava.push(r.clone()),
                }
            }
        }
    }
    (water, lava)
}

#[inline]
fn point_in_sub_river_pool(p: &SubRiverPool, wx: i32, wy: i32, wz: i32) -> bool {
    if wy > p.cy || wy < p.cy - p.depth {
        return false;
    }
    let dx = (wx - p.cx) as f32 / p.rx;
    let dz = (wz - p.cz) as f32 / p.rz;
    let r_norm = (dx * dx + dz * dz).sqrt();
    if r_norm <= 1.0 {
        let local_d = ((1.0 - r_norm * r_norm).max(0.0).sqrt() * (p.depth as f32)).ceil() as i32;
        wy >= p.cy - local_d && wy <= p.cy
    } else {
        false
    }
}

/// Pure world-coordinate membership test matching `stamp_underground_sub_rivers` geometry
/// across pools, channels, cascade lips, falling curtains, and plunge pools.
fn point_in_sub_river(r: &SubterraneanRiver, wx: i32, wy: i32, wz: i32) -> bool {
    if wx < r.min_x || wx > r.max_x || wy < r.min_y || wy > r.max_y || wz < r.min_z || wz > r.max_z
    {
        return false;
    }
    if point_in_sub_river_pool(&r.source_pool, wx, wy, wz) {
        return true;
    }
    if r.terminal_pool
        .as_ref()
        .is_some_and(|tp| point_in_sub_river_pool(tp, wx, wy, wz))
    {
        return true;
    }
    let px = wx as f32;
    let pz = wz as f32;
    for w in r.nodes.windows(2) {
        let n0 = w[0];
        let n1 = w[1];
        let drop = n0.y - n1.y;
        if drop <= 1 {
            let (t, dist) = point_to_seg_2d(px, pz, n0.x, n0.z, n1.x, n1.z);
            let core_r = n0.half_w + (n1.half_w - n0.half_w) * t;
            if dist <= core_r {
                let top_y = if drop == 0 || t < 0.5 { n0.y } else { n1.y };
                let bed_y = (top_y - n0.depth + 1).max(6);
                if wy >= bed_y && wy <= top_y {
                    return true;
                }
            }
        } else {
            let pr = (n1.half_w + 2.2).max(4.5);
            let dist_n1 = (px - n1.x).hypot(pz - n1.z);
            if dist_n1 <= pr && wy >= n1.y - 2 && wy <= n1.y {
                return true;
            }
            let pmx = 0.5 * (n0.x + n1.x);
            let pmz = 0.5 * (n0.z + n1.z);
            let (_, dist_lip) = point_to_seg_2d(px, pz, n0.x, n0.z, pmx, pmz);
            let bed_y = (n0.y - n0.depth + 1).max(6);
            if dist_lip <= n0.half_w && wy >= bed_y && wy <= n0.y {
                return true;
            }
            let cr = (n0.half_w * 0.65).clamp(1.2, 1.9);
            let (_, dist_curtain) = point_to_seg_2d(px, pz, pmx, pmz, n1.x, n1.z);
            if dist_n1 <= pr - 0.5 && dist_curtain <= cr && wy > n1.y && wy <= n0.y {
                return true;
            }
        }
    }
    false
}

/// Pure world-coordinate predicate returning `true` if `(wx, wy, wz)` falls inside any
/// subterranean water source (deep aquifer, downhill water rivers, or nearby water lake basins),
/// so lava stamps place `BLOCK_OBSIDIAN_GLASS` deterministically even across chunk borders.
#[inline]
#[allow(clippy::too_many_arguments)]
fn is_water_network_at(
    world_seed: u64,
    world_ceiling: u32,
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    wx: i32,
    wy: i32,
    wz: i32,
    surf_hint: i32,
    aquifer_y: i32,
) -> bool {
    // 1. Deep regional flooded aquifer bounded smoothly by the karst sill.
    if wy <= aquifer_y
        && wy <= surf_hint - 6
        && sample_aquifer_basin_mask(world_seed, wx, wz) > 0.44
    {
        return true;
    }
    // 2. Any region-cached subterranean downhill water river chain.
    for r in water_rivers {
        if point_in_sub_river(r, wx, wy, wz) {
            return true;
        }
    }
    // 3. Any region-cached surreal water aqueduct ribbon.
    for rib in water_ribbons {
        if point_in_sub_ribbon(rib, wx, wy, wz) {
            return true;
        }
    }
    // 4. Any deterministic water lake basin overlapping `(wx, wy, wz)`.
    for b in water_basins {
        if wy > b.cy || wy < b.cy - b.depth {
            continue;
        }
        let dx = (wx - b.cx) as f32 / b.rx;
        let dz = (wz - b.cz) as f32 / b.rz;
        let r_norm = (dx * dx + dz * dz).sqrt();
        if r_norm < 0.88 {
            let local_d =
                ((1.0 - r_norm * r_norm).max(0.0).sqrt() * (b.depth as f32)).ceil() as i32;
            if wy >= b.cy - local_d && wy <= b.cy {
                return true;
            }
        }
    }
    // 5. Upper water aqueduct of any Thermal Prism Crossing landmark.
    point_in_any_deep_prism_water(world_seed, world_ceiling, wx, wy, wz)
}

/// Pure world-coordinate predicate returning `true` if `(wx, wy, wz)` falls inside any
/// subterranean lava source (global magma table, downhill lava rivers, surreal lava ribbons,
/// magma chamber basins, or Thermal Prism Crossing lower channels), so cold cave biome
/// decoration never places `BLOCK_ICE` directly adjacent to lava across seams.
#[inline]
#[allow(clippy::too_many_arguments)]
fn is_lava_network_at(
    world_seed: u64,
    world_ceiling: u32,
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    wx: i32,
    wy: i32,
    wz: i32,
    lava_table_y: i32,
) -> bool {
    if wy <= lava_table_y {
        return true;
    }
    for r in lava_rivers {
        if point_in_sub_river(r, wx, wy, wz) {
            return true;
        }
    }
    for rib in lava_ribbons {
        if point_in_sub_ribbon(rib, wx, wy, wz) {
            return true;
        }
    }
    for b in lava_basins {
        if wy > b.cy || wy < b.cy - b.depth {
            continue;
        }
        let dx = (wx - b.cx) as f32 / b.rx;
        let dz = (wz - b.cz) as f32 / b.rz;
        let r_norm = (dx * dx + dz * dz).sqrt();
        if r_norm < 0.88 {
            let local_d =
                ((1.0 - r_norm * r_norm).max(0.0).sqrt() * (b.depth as f32)).ceil() as i32;
            if wy >= b.cy - local_d && wy <= b.cy {
                return true;
            }
        }
    }
    point_in_any_deep_prism_lava(world_seed, world_ceiling, wx, wy, wz)
}

/// Checks whether placing reactive ice or crude oil at `(wx, wy, wz)` would touch lava in the
/// deterministic world-coordinate subterranean lava network (including across chunk boundaries).
#[inline]
#[allow(clippy::too_many_arguments)]
fn coord_touches_lava_network(
    world_seed: u64,
    world_ceiling: u32,
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    wx: i32,
    wy: i32,
    wz: i32,
    _surf_hint: i32,
    _sea_level: i32,
    lava_table_y: i32,
) -> bool {
    for (nx, ny, nz) in [
        (wx, wy, wz),
        (wx - 1, wy, wz),
        (wx + 1, wy, wz),
        (wx, wy, wz - 1),
        (wx, wy, wz + 1),
        (wx, wy + 1, wz),
        (wx, wy - 1, wz),
    ] {
        if is_lava_network_at(
            world_seed,
            world_ceiling,
            lava_basins,
            lava_rivers,
            lava_ribbons,
            nx,
            ny,
            nz,
            lava_table_y,
        ) {
            return true;
        }
    }
    false
}

/// Returns `true` if world coordinate `(wx, wy, wz)` lies inside or directly adjacent to any
/// subterranean lava feature (global magma table, downhill lava rivers, surreal lava ribbons,
/// or magma chamber basins).
pub(crate) fn is_coord_near_subterranean_lava(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wy: i32,
    wz: i32,
    surf_hint: i32,
) -> bool {
    if world_ceiling == 0 {
        return false;
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let aquifer_y = aquifer_water_y_for_ceiling(world_ceiling);
    let lava_table_y = lava_table_y_for_ceiling(world_ceiling);
    if wy <= lava_table_y + 1 {
        return true;
    }
    let cx = wx.div_euclid(CHUNK_SIZE_X as i32);
    let cz = wz.div_euclid(CHUNK_SIZE_Z as i32);
    let lava_basins = collect_chunk_basin_specs(
        world_seed,
        world_ceiling,
        cx,
        cz,
        aquifer_y,
        lava_table_y,
        BasinFluidKind::Lava,
    );
    let (_, lava_rivers) = collect_chunk_sub_rivers(world_seed, world_ceiling, cx, cz);
    let (_, lava_ribbons) = collect_chunk_sub_ribbons(world_seed, world_ceiling, cx, cz);
    coord_touches_lava_network(
        world_seed,
        world_ceiling,
        &lava_basins,
        &lava_rivers,
        &lava_ribbons,
        wx,
        wy,
        wz,
        surf_hint,
        sea_level,
        lava_table_y,
    )
}

/// Checks whether placing lava at `(wx, wy, wz)` touches or borders water in-chunk or in the
/// deterministic world-coordinate water network (including across chunk boundaries).
#[inline]
#[allow(clippy::too_many_arguments)]
fn lava_touches_water_any(
    chunk: &VoxelChunk,
    lx: usize,
    lz: usize,
    world_seed: u64,
    world_ceiling: u32,
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    wx: i32,
    wy: i32,
    wz: i32,
    surf: i32,
    _sea_level: i32,
    aquifer_y: i32,
) -> bool {
    let is_w = |id: u16| crate::world::is_water_block(id) || id == BLOCK_ICE;
    if is_w(chunk.get(lx, wy as usize, lz))
        || (wy + 1 < CHUNK_SIZE_Y as i32 && is_w(chunk.get(lx, (wy + 1) as usize, lz)))
        || (wy > 0 && is_w(chunk.get(lx, (wy - 1) as usize, lz)))
        || (lx > 0 && is_w(chunk.get(lx - 1, wy as usize, lz)))
        || (lx + 1 < CHUNK_SIZE_X && is_w(chunk.get(lx + 1, wy as usize, lz)))
        || (lz > 0 && is_w(chunk.get(lx, wy as usize, lz - 1)))
        || (lz + 1 < CHUNK_SIZE_Z && is_w(chunk.get(lx, wy as usize, lz + 1)))
    {
        return true;
    }
    for (nx, ny, nz) in [
        (wx, wy, wz),
        (wx - 1, wy, wz),
        (wx + 1, wy, wz),
        (wx, wy, wz - 1),
        (wx, wy, wz + 1),
        (wx, wy + 1, wz),
        (wx, wy - 1, wz),
    ] {
        if is_water_network_at(
            world_seed,
            world_ceiling,
            water_basins,
            water_rivers,
            water_ribbons,
            nx,
            ny,
            nz,
            surf,
            aquifer_y,
        ) {
            return true;
        }
    }
    false
}

/// Checks whether `(wx, wy, wz)` sits inside any deterministic crude-oil basin fluid interior.
#[inline]
fn is_oil_basin_fluid_at(oil_basins: &[BasinSpec], wx: i32, wy: i32, wz: i32) -> bool {
    for b in oil_basins {
        if wy > b.cy || wy < b.cy - b.depth {
            continue;
        }
        let dx = (wx - b.cx) as f32 / b.rx;
        let dz = (wz - b.cz) as f32 / b.rz;
        let r_norm = (dx * dx + dz * dz).sqrt();
        if r_norm < 0.88 {
            let local_d =
                ((1.0 - r_norm * r_norm).max(0.0).sqrt() * (b.depth as f32)).ceil() as i32;
            if wy >= b.cy - local_d && wy <= b.cy {
                return true;
            }
        }
    }
    false
}

/// Safe vault air-carve helper that preserves fluids, supporting floors, and adjacent retaining
/// walls both inside the chunk and across chunk boundaries.
#[inline]
#[allow(clippy::too_many_arguments)]
fn carve_open_vault_air_border_safe(
    chunk: &mut VoxelChunk,
    lx: usize,
    uy: usize,
    lz: usize,
    wx: i32,
    wz: i32,
    col_surf: i32,
    world_seed: u64,
    world_ceiling: u32,
    aquifer_y: i32,
    lava_table_y: i32,
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    oil_basins: &[BasinSpec],
) {
    if uy >= CHUNK_SIZE_Y - 1 {
        return;
    }
    let cur = chunk.get(lx, uy, lz);
    let above = chunk.get(lx, uy + 1, lz);
    if crate::fluids::is_fluid_block(cur) || crate::fluids::is_fluid_block(above) {
        return;
    }
    if (lx > 0 && crate::fluids::is_fluid_block(chunk.get(lx - 1, uy, lz)))
        || (lx + 1 < CHUNK_SIZE_X && crate::fluids::is_fluid_block(chunk.get(lx + 1, uy, lz)))
        || (lz > 0 && crate::fluids::is_fluid_block(chunk.get(lx, uy, lz - 1)))
        || (lz + 1 < CHUNK_SIZE_Z && crate::fluids::is_fluid_block(chunk.get(lx, uy, lz + 1)))
    {
        return;
    }
    if lx == 0 || lx + 1 == CHUNK_SIZE_X || lz == 0 || lz + 1 == CHUNK_SIZE_Z {
        let wy = uy as i32;
        let adj_cross = |nx: i32, nz: i32| {
            is_water_network_at(
                world_seed,
                world_ceiling,
                water_basins,
                water_rivers,
                water_ribbons,
                nx,
                wy,
                nz,
                col_surf,
                aquifer_y,
            ) || is_lava_network_at(
                world_seed,
                world_ceiling,
                lava_basins,
                lava_rivers,
                lava_ribbons,
                nx,
                wy,
                nz,
                lava_table_y,
            ) || is_oil_basin_fluid_at(oil_basins, nx, wy, nz)
        };
        if (lx == 0 && adj_cross(wx - 1, wz))
            || (lx + 1 == CHUNK_SIZE_X && adj_cross(wx + 1, wz))
            || (lz == 0 && adj_cross(wx, wz - 1))
            || (lz + 1 == CHUNK_SIZE_Z && adj_cross(wx, wz + 1))
        {
            return;
        }
    }
    chunk.set(lx, uy, lz, BLOCK_AIR);
}

/// Collects ceiling-scaled deterministic water lake, magma chamber, or crude oil cavern specs
/// from `3×3` horizontal cells around world position `(ref_wx, ref_wz)`.
fn collect_basins_around_point(
    world_seed: u64,
    world_ceiling: u32,
    ref_wx: i32,
    ref_wz: i32,
    aquifer_y: i32,
    lava_table_y: i32,
    kind: BasinFluidKind,
) -> Vec<BasinSpec> {
    let cell_xz: i32 = if kind == BasinFluidKind::CrudeOil {
        48
    } else {
        64
    };
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let max_y_check = (CHUNK_SIZE_Y as i32) - 4;
    let gcx = ref_wx.div_euclid(cell_xz);
    let gcz = ref_wz.div_euclid(cell_xz);
    let slots = basin_slot_count(world_ceiling);
    let small_world = world_ceiling <= 600;

    let mut basins = Vec::with_capacity((slots as usize) * 4);
    for oz in -1..=1 {
        for ox in -1..=1 {
            let gx = gcx + ox;
            let gz = gcz + oz;
            // Evenly partition the crust across `slots` vertical strata per cell.
            for slot in 0..slots {
                let s_salt = (slot as u64).wrapping_mul(0x51F7_0123);
                let (cx_salt, cz_salt) = if kind == BasinFluidKind::CrudeOil {
                    (0x4F1D_B501 ^ s_salt, 0x4F1D_B502 ^ s_salt)
                } else {
                    (0x4C41_4B01 ^ s_salt, 0x4C41_4B02 ^ s_salt)
                };
                let max_off = (cell_xz - 1) as f32;
                let off_x =
                    (hash_3d(world_seed ^ cx_salt, gx, slot * 10 + 1, gz) * max_off).round() as i32;
                let off_z =
                    (hash_3d(world_seed ^ cz_salt, gx, slot * 10 + 2, gz) * max_off).round() as i32;
                let cx = gx * cell_xz + off_x.clamp(0, cell_xz - 1);
                let cz = gz * cell_xz + off_z.clamp(0, cell_xz - 1);
                if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 48 * 48 {
                    continue;
                }
                let surf = crate::world::sample_raw_continental_height_with_ceiling(
                    world_seed,
                    world_ceiling,
                    cx,
                    cz,
                )
                .min(max_y_check);
                let volc = crate::volcano::volcanic_region_hazard(world_seed, cx, cz);

                match kind {
                    BasinFluidKind::Water => {
                        let p_roll =
                            hash_3d(world_seed ^ 0x4C41_4B03 ^ s_salt, gx, slot * 10 + 3, gz);
                        let w_lo = aquifer_y + 12;
                        let w_hi = surf - 18;
                        if p_roll >= 0.64 || surf < sea_level || w_hi <= w_lo {
                            continue;
                        }
                        let span = (w_hi - w_lo) as f32;
                        let frac_lo = (slot as f32) / (slots as f32);
                        let frac_hi = ((slot + 1) as f32) / (slots as f32);
                        let cy_min = w_lo + (span * frac_lo) as i32;
                        let cy_max = (w_lo + (span * frac_hi) as i32).max(cy_min);
                        let t = hash_3d(world_seed ^ 0x4C41_4B04 ^ s_salt, gx, slot * 10 + 4, gz);
                        let cy = cy_min + ((cy_max - cy_min) as f32 * t).round() as i32;
                        let (rx, rz, dome_h) = if small_world {
                            (
                                6.0 + hash_3d(
                                    world_seed ^ 0x4C41_4B05 ^ s_salt,
                                    gx,
                                    slot * 10 + 5,
                                    gz,
                                ) * 5.0,
                                6.0 + hash_3d(
                                    world_seed ^ 0x4C41_4B06 ^ s_salt,
                                    gx,
                                    slot * 10 + 6,
                                    gz,
                                ) * 5.0,
                                4 + (hash_3d(
                                    world_seed ^ 0x4C41_4B08 ^ s_salt,
                                    gx,
                                    slot * 10 + 8,
                                    gz,
                                ) * 3.0)
                                    .round() as i32,
                            )
                        } else {
                            (
                                9.5 + hash_3d(
                                    world_seed ^ 0x4C41_4B05 ^ s_salt,
                                    gx,
                                    slot * 10 + 5,
                                    gz,
                                ) * 9.0,
                                9.5 + hash_3d(
                                    world_seed ^ 0x4C41_4B06 ^ s_salt,
                                    gx,
                                    slot * 10 + 6,
                                    gz,
                                ) * 9.0,
                                6 + (hash_3d(
                                    world_seed ^ 0x4C41_4B08 ^ s_salt,
                                    gx,
                                    slot * 10 + 8,
                                    gz,
                                ) * 7.0)
                                    .round() as i32,
                            )
                        };
                        let depth = 3
                            + (hash_3d(world_seed ^ 0x4C41_4B07 ^ s_salt, gx, slot * 10 + 7, gz)
                                * 3.0)
                                .round() as i32;
                        if cy + dome_h < surf - 6 {
                            basins.push(BasinSpec {
                                cx,
                                cy,
                                cz,
                                rx,
                                rz,
                                depth,
                                dome_h,
                                kind,
                            });
                        }
                    }
                    BasinFluidKind::Lava => {
                        let m_roll =
                            hash_3d(world_seed ^ 0x4D41_4701 ^ s_salt, gx, slot * 10 + 11, gz);
                        let wants_magma = m_roll > 0.34 || (volc >= 0.55 && m_roll > 0.16);
                        let min_depth = if volc >= 0.65 {
                            (sea_level / 24).clamp(14, 30)
                        } else {
                            (sea_level / 18).clamp(20, 52)
                        };
                        let l_lo = lava_table_y + 8;
                        let l_hi = surf - min_depth;
                        if !wants_magma || l_hi <= l_lo {
                            continue;
                        }
                        let span = (l_hi - l_lo) as f32;
                        let frac_lo = (slot as f32) / (slots as f32);
                        let frac_hi = ((slot + 1) as f32) / (slots as f32);
                        let cy_min = l_lo + (span * frac_lo) as i32;
                        let cy_max = (l_lo + (span * frac_hi) as i32).max(cy_min);
                        let t = hash_3d(world_seed ^ 0x4D41_4702 ^ s_salt, gx, slot * 10 + 12, gz);
                        let cy = cy_min + ((cy_max - cy_min) as f32 * t).round() as i32;
                        let (rx, rz, dome_h) = if small_world {
                            (
                                6.0 + hash_3d(
                                    world_seed ^ 0x4D41_4703 ^ s_salt,
                                    gx,
                                    slot * 10 + 13,
                                    gz,
                                ) * 5.0,
                                6.0 + hash_3d(
                                    world_seed ^ 0x4D41_4704 ^ s_salt,
                                    gx,
                                    slot * 10 + 14,
                                    gz,
                                ) * 5.0,
                                4 + (hash_3d(
                                    world_seed ^ 0x4D41_4706 ^ s_salt,
                                    gx,
                                    slot * 10 + 16,
                                    gz,
                                ) * 3.0)
                                    .round() as i32,
                            )
                        } else {
                            (
                                8.5 + hash_3d(
                                    world_seed ^ 0x4D41_4703 ^ s_salt,
                                    gx,
                                    slot * 10 + 13,
                                    gz,
                                ) * 8.0,
                                8.5 + hash_3d(
                                    world_seed ^ 0x4D41_4704 ^ s_salt,
                                    gx,
                                    slot * 10 + 14,
                                    gz,
                                ) * 8.0,
                                6 + (hash_3d(
                                    world_seed ^ 0x4D41_4706 ^ s_salt,
                                    gx,
                                    slot * 10 + 16,
                                    gz,
                                ) * 7.0)
                                    .round() as i32,
                            )
                        };
                        let depth = 2
                            + (hash_3d(world_seed ^ 0x4D41_4705 ^ s_salt, gx, slot * 10 + 15, gz)
                                * 3.0)
                                .round() as i32;
                        if cy >= l_lo && cy + dome_h < surf - 6 {
                            basins.push(BasinSpec {
                                cx,
                                cy,
                                cz,
                                rx,
                                rz,
                                depth,
                                dome_h,
                                kind,
                            });
                        }
                    }
                    BasinFluidKind::CrudeOil => {
                        let o_roll =
                            hash_3d(world_seed ^ 0x4F1D_B503 ^ s_salt, gx, slot * 10 + 21, gz);
                        let prob = if volc < 0.50 { 0.34 } else { 0.14 };
                        let min_depth = (sea_level / 22).clamp(16, 40);
                        let o_lo = lava_table_y + 14;
                        let o_hi = surf - min_depth;
                        if o_roll >= prob || o_hi <= o_lo {
                            continue;
                        }
                        let span = (o_hi - o_lo) as f32;
                        let frac_lo = (slot as f32) / (slots as f32);
                        let frac_hi = ((slot + 1) as f32) / (slots as f32);
                        let cy_min = o_lo + (span * frac_lo) as i32;
                        let cy_max = (o_lo + (span * frac_hi) as i32).max(cy_min);
                        let t = hash_3d(world_seed ^ 0x4F1D_B504 ^ s_salt, gx, slot * 10 + 22, gz);
                        let cy = cy_min + ((cy_max - cy_min) as f32 * t).round() as i32;
                        let (rx, rz, depth, dome_h) = if small_world {
                            (
                                5.0 + hash_3d(
                                    world_seed ^ 0x4F1D_B505 ^ s_salt,
                                    gx,
                                    slot * 10 + 23,
                                    gz,
                                ) * 4.5,
                                5.0 + hash_3d(
                                    world_seed ^ 0x4F1D_B506 ^ s_salt,
                                    gx,
                                    slot * 10 + 24,
                                    gz,
                                ) * 4.5,
                                2 + (hash_3d(
                                    world_seed ^ 0x4F1D_B507 ^ s_salt,
                                    gx,
                                    slot * 10 + 25,
                                    gz,
                                ) * 2.0)
                                    .round() as i32,
                                4 + (hash_3d(
                                    world_seed ^ 0x4F1D_B508 ^ s_salt,
                                    gx,
                                    slot * 10 + 26,
                                    gz,
                                ) * 3.0)
                                    .round() as i32,
                            )
                        } else {
                            (
                                7.0 + hash_3d(
                                    world_seed ^ 0x4F1D_B505 ^ s_salt,
                                    gx,
                                    slot * 10 + 23,
                                    gz,
                                ) * 8.0,
                                7.0 + hash_3d(
                                    world_seed ^ 0x4F1D_B506 ^ s_salt,
                                    gx,
                                    slot * 10 + 24,
                                    gz,
                                ) * 8.0,
                                2 + (hash_3d(
                                    world_seed ^ 0x4F1D_B507 ^ s_salt,
                                    gx,
                                    slot * 10 + 25,
                                    gz,
                                ) * 3.0)
                                    .round() as i32,
                                6 + (hash_3d(
                                    world_seed ^ 0x4F1D_B508 ^ s_salt,
                                    gx,
                                    slot * 10 + 26,
                                    gz,
                                ) * 6.0)
                                    .round() as i32,
                            )
                        };
                        if cy >= o_lo && cy + dome_h < surf - 6 {
                            basins.push(BasinSpec {
                                cx,
                                cy,
                                cz,
                                rx,
                                rz,
                                depth,
                                dome_h,
                                kind,
                            });
                        }
                    }
                }
            }
        }
    }
    basins
}

/// Collects deterministic basin specs surrounding chunk `(chunk_cx, chunk_cz)`.
#[inline]
fn collect_chunk_basin_specs(
    world_seed: u64,
    world_ceiling: u32,
    chunk_cx: i32,
    chunk_cz: i32,
    aquifer_y: i32,
    lava_table_y: i32,
    kind: BasinFluidKind,
) -> std::sync::Arc<Vec<BasinSpec>> {
    let key = (world_seed, world_ceiling, chunk_cx, chunk_cz, kind as u8);
    BASIN_CHUNK_CACHE.with(|cell| {
        if let Some(arc) = cell.borrow().get(&key) {
            return arc;
        }
        let arc = std::sync::Arc::new(collect_basins_around_point(
            world_seed,
            world_ceiling,
            chunk_cx * (CHUNK_SIZE_X as i32),
            chunk_cz * (CHUNK_SIZE_Z as i32),
            aquifer_y,
            lava_table_y,
            kind,
        ));
        cell.borrow_mut().insert(key, std::sync::Arc::clone(&arc));
        arc
    })
}

/// Stamps open-shoreline subterranean water lakes, magma chambers, or crude oil tar-shale caverns
/// with 2-block-thick floors, waterline-only retaining rims, wide grotto domes, and reactive guards.
#[allow(clippy::too_many_arguments)]
fn stamp_underground_basin_list(
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    basins: &[BasinSpec],
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    oil_basins: &[BasinSpec],
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_y_check = (CHUNK_SIZE_Y as i32) - 4;

    for &b in basins {
        let min_x = b.cx - (b.rx * 1.35).ceil() as i32;
        let max_x = b.cx + (b.rx * 1.35).ceil() as i32;
        let min_z = b.cz - (b.rz * 1.35).ceil() as i32;
        let max_z = b.cz + (b.rz * 1.35).ceil() as i32;
        if max_x < base_wx
            || min_x >= base_wx + (CHUNK_SIZE_X as i32)
            || max_z < base_wz
            || min_z >= base_wz + (CHUNK_SIZE_Z as i32)
        {
            continue;
        }
        for lz in 0..CHUNK_SIZE_Z {
            let wz = base_wz + (lz as i32);
            let dz = (wz - b.cz) as f32 / b.rz;
            for lx in 0..CHUNK_SIZE_X {
                let wx = base_wx + (lx as i32);
                if (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < 48 * 48 {
                    continue;
                }
                let dx = (wx - b.cx) as f32 / b.rx;
                let r_norm = (dx * dx + dz * dz).sqrt();
                if r_norm > 1.32 {
                    continue;
                }
                let col_surf = surface_heights[lz][lx].min(max_y_check);
                let rim_cap = (col_surf - 2).min(max_y_check);
                let fluid_cap = (col_surf - 5).min(max_y_check);

                let local_d =
                    ((1.0 - r_norm * r_norm).max(0.0).sqrt() * (b.depth as f32)).ceil() as i32;
                let floor_top = b.cy - local_d - 1;
                let floor_bot = floor_top - 1;

                // 2-block-thick watertight basin floor
                if r_norm <= 1.25 {
                    for fy in floor_bot..=floor_top {
                        if fy >= 4 && fy < rim_cap {
                            let existing = chunk.get(lx, fy as usize, lz);
                            let blk = match b.kind {
                                BasinFluidKind::Lava => {
                                    if crate::world::is_water_block(existing) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else if fy == floor_top && ((wx + wz) & 1) == 0 {
                                        BLOCK_MAGMA_CRUST
                                    } else {
                                        BLOCK_VOLCANIC_BASALT
                                    }
                                }
                                BasinFluidKind::Water => {
                                    if crate::world::is_lava_block(existing) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else if fy == floor_top && ((wx + wz) & 1) == 0 {
                                        BLOCK_RIVER_GRAVEL
                                    } else {
                                        BLOCK_STORM_SLATE
                                    }
                                }
                                BasinFluidKind::CrudeOil => {
                                    if crate::world::is_lava_block(existing) {
                                        BLOCK_MAGMA_CRUST
                                    } else if fy == floor_top {
                                        BLOCK_TAR_SHALE
                                    } else {
                                        BLOCK_STORM_SLATE
                                    }
                                }
                            };
                            chunk.set(lx, fy as usize, lz, blk);
                        }
                    }
                }

                if (0.86..=1.25).contains(&r_norm) {
                    // Low retaining shoreline rim strictly up to waterline `b.cy`.
                    for ry in (b.cy - local_d - 1)..=b.cy {
                        if ry >= 4 && ry < rim_cap {
                            let existing = chunk.get(lx, ry as usize, lz);
                            match b.kind {
                                BasinFluidKind::Lava => {
                                    if crate::world::is_water_block(existing) {
                                        chunk.set(lx, ry as usize, lz, BLOCK_OBSIDIAN_GLASS);
                                    } else if existing == BLOCK_AIR
                                        || !crate::world::is_block_collidable(existing)
                                    {
                                        let rim_blk = if ry == b.cy && ((wx + wz) & 1) == 0 {
                                            BLOCK_MAGMA_CRUST
                                        } else {
                                            BLOCK_VOLCANIC_BASALT
                                        };
                                        chunk.set(lx, ry as usize, lz, rim_blk);
                                    }
                                }
                                BasinFluidKind::Water => {
                                    if crate::world::is_lava_block(existing) {
                                        chunk.set(lx, ry as usize, lz, BLOCK_OBSIDIAN_GLASS);
                                    } else if existing == BLOCK_AIR
                                        || !crate::world::is_block_collidable(existing)
                                    {
                                        let rim_blk = if ry == b.cy && ((wx + wz) & 1) == 0 {
                                            BLOCK_CAVERN_MOSS
                                        } else if ((wx * 3 + wz + ry) & 3) == 0 {
                                            BLOCK_DRIPSTONE
                                        } else {
                                            BLOCK_STORM_SLATE
                                        };
                                        chunk.set(lx, ry as usize, lz, rim_blk);
                                    }
                                }
                                BasinFluidKind::CrudeOil => {
                                    if crate::world::is_lava_block(existing) {
                                        chunk.set(lx, ry as usize, lz, BLOCK_MAGMA_CRUST);
                                    } else if existing == BLOCK_AIR
                                        || !crate::world::is_block_collidable(existing)
                                    {
                                        let rim_blk = if ((wx * 3 + wz + ry) & 7) == 0 {
                                            BLOCK_COAL_SEAM
                                        } else if ((wx + wz * 2 + ry) & 3) == 0 {
                                            BLOCK_STORM_SLATE
                                        } else {
                                            BLOCK_TAR_SHALE
                                        };
                                        chunk.set(lx, ry as usize, lz, rim_blk);
                                    }
                                }
                            }
                        }
                    }
                } else if r_norm < 0.86 && local_d > 0 {
                    for ly in (b.cy - local_d)..=b.cy {
                        if ly >= 4 && ly < fluid_cap {
                            let existing = chunk.get(lx, ly as usize, lz);
                            let place = match b.kind {
                                BasinFluidKind::Lava => {
                                    if lava_touches_water_any(
                                        chunk,
                                        lx,
                                        lz,
                                        world_seed,
                                        world_ceiling,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        wx,
                                        ly,
                                        wz,
                                        col_surf,
                                        sea_level,
                                        aquifer_y,
                                    ) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_LAVA
                                    }
                                }
                                BasinFluidKind::Water => {
                                    if crate::world::is_lava_block(existing) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_WATER
                                    }
                                }
                                BasinFluidKind::CrudeOil => {
                                    let uy = ly as usize;
                                    let touches_lava_in_chunk =
                                        crate::world::is_lava_block(existing)
                                            || (uy + 1 < CHUNK_SIZE_Y
                                                && crate::world::is_lava_block(chunk.get(
                                                    lx,
                                                    uy + 1,
                                                    lz,
                                                )))
                                            || (uy > 0
                                                && crate::world::is_lava_block(chunk.get(
                                                    lx,
                                                    uy - 1,
                                                    lz,
                                                )))
                                            || (lx > 0
                                                && crate::world::is_lava_block(chunk.get(
                                                    lx - 1,
                                                    uy,
                                                    lz,
                                                )))
                                            || (lx + 1 < CHUNK_SIZE_X
                                                && crate::world::is_lava_block(chunk.get(
                                                    lx + 1,
                                                    uy,
                                                    lz,
                                                )))
                                            || (lz > 0
                                                && crate::world::is_lava_block(chunk.get(
                                                    lx,
                                                    uy,
                                                    lz - 1,
                                                )))
                                            || (lz + 1 < CHUNK_SIZE_Z
                                                && crate::world::is_lava_block(chunk.get(
                                                    lx,
                                                    uy,
                                                    lz + 1,
                                                )));
                                    if touches_lava_in_chunk
                                        || coord_touches_lava_network(
                                            world_seed,
                                            world_ceiling,
                                            lava_basins,
                                            lava_rivers,
                                            lava_ribbons,
                                            wx,
                                            ly,
                                            wz,
                                            col_surf,
                                            sea_level,
                                            lava_table_y,
                                        )
                                    {
                                        BLOCK_MAGMA_CRUST
                                    } else if crate::world::is_water_block(existing) {
                                        BLOCK_TAR_SHALE
                                    } else {
                                        BLOCK_CRUDE_OIL
                                    }
                                }
                            };
                            chunk.set(lx, ly as usize, lz, place);
                        }
                    }
                }

                // Wide open grotto dome extending past the shoreline so tunnels/worms open into it.
                if r_norm < 1.30 {
                    let dome_t = (r_norm / 1.30).min(1.0);
                    let dome_h = ((1.0 - dome_t * dome_t).max(0.0).sqrt() * (b.dome_h as f32))
                        .round() as i32;
                    for ay in (b.cy + 1)..=(b.cy + dome_h) {
                        if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                            carve_open_vault_air_border_safe(
                                chunk,
                                lx,
                                ay as usize,
                                lz,
                                wx,
                                wz,
                                col_surf,
                                world_seed,
                                world_ceiling,
                                aquifer_y,
                                lava_table_y,
                                water_basins,
                                water_rivers,
                                water_ribbons,
                                lava_basins,
                                lava_rivers,
                                lava_ribbons,
                                oil_basins,
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Stamps a spring/vent source pool or terminal receiving sump with a 2-block watertight floor,
/// retaining rim up to `pool.cy` (preserving same-fluid channels), and guarded overhead dome.
#[allow(clippy::too_many_arguments)]
fn stamp_sub_river_pool(
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    kind: SubRiverKind,
    pool: &SubRiverPool,
    is_source: bool,
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    oil_basins: &[BasinSpec],
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_y_check = (CHUNK_SIZE_Y as i32) - 6;
    let pad_x = (pool.rx + 3.0).ceil() as i32;
    let pad_z = (pool.rz + 3.0).ceil() as i32;
    if pool.cx + pad_x < base_wx
        || pool.cx - pad_x >= base_wx + (CHUNK_SIZE_X as i32)
        || pool.cz + pad_z < base_wz
        || pool.cz - pad_z >= base_wz + (CHUNK_SIZE_Z as i32)
    {
        return;
    }

    for lz in 0..CHUNK_SIZE_Z {
        let wz = base_wz + (lz as i32);
        let dz = (wz - pool.cz) as f32 / pool.rz;
        for lx in 0..CHUNK_SIZE_X {
            let wx = base_wx + (lx as i32);
            let dx = (wx - pool.cx) as f32 / pool.rx;
            let r_norm = (dx * dx + dz * dz).sqrt();
            let rim_max_x = (pool.rx + 2.2) / pool.rx;
            let rim_max_z = (pool.rz + 2.2) / pool.rz;
            let rim_scale = rim_max_x.max(rim_max_z).max(1.32);
            if r_norm > rim_scale {
                continue;
            }
            let col_surf = surface_heights[lz][lx].min(max_y_check);
            let rim_cap = (col_surf - 2).min(max_y_check);
            let fluid_cap = (col_surf - 5).min(max_y_check);
            let local_d =
                ((1.0 - r_norm * r_norm).max(0.0).sqrt() * (pool.depth as f32)).ceil() as i32;
            let floor_top = pool.cy - local_d - 1;
            let floor_bot = floor_top - 1;

            if r_norm <= 1.0 {
                for fy in floor_bot..=floor_top {
                    if fy >= 4 && fy < rim_cap {
                        let existing = chunk.get(lx, fy as usize, lz);
                        let blk = match kind {
                            SubRiverKind::Water => {
                                if crate::world::is_lava_block(existing) {
                                    BLOCK_OBSIDIAN_GLASS
                                } else if fy == floor_top && is_source && r_norm < 0.35 {
                                    BLOCK_AETHER_CRYSTAL
                                } else if fy == floor_top && ((wx + wz) & 1) == 0 {
                                    BLOCK_RIVER_GRAVEL
                                } else {
                                    BLOCK_STORM_SLATE
                                }
                            }
                            SubRiverKind::Lava => {
                                if crate::world::is_water_block(existing) {
                                    BLOCK_OBSIDIAN_GLASS
                                } else if fy == floor_top
                                    && ((is_source && r_norm < 0.40) || ((wx + wz) & 1) == 0)
                                {
                                    BLOCK_MAGMA_CRUST
                                } else {
                                    BLOCK_VOLCANIC_BASALT
                                }
                            }
                        };
                        chunk.set(lx, fy as usize, lz, blk);
                    }
                }
                for ly in (pool.cy - local_d)..=pool.cy {
                    if ly >= 4 && ly < fluid_cap {
                        let existing = chunk.get(lx, ly as usize, lz);
                        let place = match kind {
                            SubRiverKind::Water => {
                                if crate::world::is_lava_block(existing) {
                                    BLOCK_OBSIDIAN_GLASS
                                } else {
                                    BLOCK_WATER
                                }
                            }
                            SubRiverKind::Lava => {
                                if lava_touches_water_any(
                                    chunk,
                                    lx,
                                    lz,
                                    world_seed,
                                    world_ceiling,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    wx,
                                    ly,
                                    wz,
                                    col_surf,
                                    sea_level,
                                    aquifer_y,
                                ) {
                                    BLOCK_OBSIDIAN_GLASS
                                } else {
                                    BLOCK_LAVA
                                }
                            }
                        };
                        chunk.set(lx, ly as usize, lz, place);
                    }
                }
            } else {
                // Guarantee >= 2-block-thick retaining rim strictly up to pool.cy (preserving same-fluid channels).
                let rim_bot = (pool.cy - pool.depth - 2).max(4);
                for ry in rim_bot..=pool.cy {
                    if ry >= 4 && ry < max_y_check {
                        let cur = chunk.get(lx, ry as usize, lz);
                        match kind {
                            SubRiverKind::Water => {
                                if crate::world::is_lava_block(cur) {
                                    chunk.set(lx, ry as usize, lz, BLOCK_OBSIDIAN_GLASS);
                                } else if !crate::world::is_water_block(cur)
                                    && (cur == BLOCK_AIR || !crate::world::is_block_collidable(cur))
                                {
                                    let bank = if ry == pool.cy && ((wx + wz) & 1) == 0 {
                                        BLOCK_CAVERN_MOSS
                                    } else {
                                        BLOCK_STORM_SLATE
                                    };
                                    chunk.set(lx, ry as usize, lz, bank);
                                }
                            }
                            SubRiverKind::Lava => {
                                if crate::world::is_water_block(cur) {
                                    chunk.set(lx, ry as usize, lz, BLOCK_OBSIDIAN_GLASS);
                                } else if !crate::world::is_lava_block(cur)
                                    && (cur == BLOCK_AIR || !crate::world::is_block_collidable(cur))
                                {
                                    let bank = if ry == pool.cy && ((wx + wz) & 1) == 0 {
                                        BLOCK_MAGMA_CRUST
                                    } else {
                                        BLOCK_VOLCANIC_BASALT
                                    };
                                    chunk.set(lx, ry as usize, lz, bank);
                                }
                            }
                        }
                    }
                }
            }

            // Guarded overhead dome opening above pool waterline.
            let dome_t = (r_norm / rim_scale).min(1.0);
            let dome_h =
                ((1.0 - dome_t * dome_t).max(0.0).sqrt() * (pool.dome_h as f32)).round() as i32;
            for ay in (pool.cy + 1)..=(pool.cy + dome_h) {
                if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                    carve_open_vault_air_border_safe(
                        chunk,
                        lx,
                        ay as usize,
                        lz,
                        wx,
                        wz,
                        col_surf,
                        world_seed,
                        world_ceiling,
                        aquifer_y,
                        lava_table_y,
                        water_basins,
                        water_rivers,
                        water_ribbons,
                        lava_basins,
                        lava_rivers,
                        lava_ribbons,
                        oil_basins,
                    );
                }
            }
        }
    }
}

/// Stamps region-cached downhill [`SubterraneanRiver`] chains including source/terminal pools,
/// airtight channel banks, continuous waterfall/lavafall curtains, and watertight plunge pools.
#[allow(clippy::too_many_arguments)]
fn stamp_underground_sub_rivers(
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    kind: SubRiverKind,
    rivers: &[SubterraneanRiver],
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    oil_basins: &[BasinSpec],
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let max_y_check = (CHUNK_SIZE_Y as i32) - 6;

    for r in rivers {
        if r.max_x < base_wx || r.min_x > max_wx || r.max_z < base_wz || r.min_z > max_wz {
            continue;
        }
        stamp_sub_river_pool(
            chunk,
            surface_heights,
            kind,
            &r.source_pool,
            true,
            water_basins,
            water_rivers,
            water_ribbons,
            lava_basins,
            lava_rivers,
            lava_ribbons,
            oil_basins,
            world_seed,
            world_ceiling,
            sea_level,
            aquifer_y,
            lava_table_y,
        );
        if let Some(ref tp) = r.terminal_pool {
            stamp_sub_river_pool(
                chunk,
                surface_heights,
                kind,
                tp,
                false,
                water_basins,
                water_rivers,
                water_ribbons,
                lava_basins,
                lava_rivers,
                lava_ribbons,
                oil_basins,
                world_seed,
                world_ceiling,
                sea_level,
                aquifer_y,
                lava_table_y,
            );
        }

        for w in r.nodes.windows(2) {
            let n0 = w[0];
            let n1 = w[1];
            let drop = n0.y - n1.y;
            let seg_pad = if drop >= 2 {
                ((n1.half_w + 2.2).max(4.5) + 3.0).ceil() as i32
            } else {
                (n0.half_w.max(n1.half_w) + 3.2).ceil() as i32
            };
            let smin_x = (n0.x.min(n1.x).floor() as i32) - seg_pad;
            let smax_x = (n0.x.max(n1.x).ceil() as i32) + seg_pad;
            let smin_z = (n0.z.min(n1.z).floor() as i32) - seg_pad;
            let smax_z = (n0.z.max(n1.z).ceil() as i32) + seg_pad;
            if smax_x < base_wx || smin_x > max_wx || smax_z < base_wz || smin_z > max_wz {
                continue;
            }

            if drop <= 1 {
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let pz = wz as f32;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let px = wx as f32;
                        let (t, dist) = point_to_seg_2d(px, pz, n0.x, n0.z, n1.x, n1.z);
                        let core_r = n0.half_w + (n1.half_w - n0.half_w) * t;
                        let bank_r = core_r + 2.2;
                        if dist > bank_r {
                            continue;
                        }
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        let top_y = if drop == 0 || t < 0.5 { n0.y } else { n1.y };
                        let bed_y = (top_y - n0.depth + 1).max(6);
                        let vh = n0.vault_h;
                        if top_y + 2 >= col_surf - 5 {
                            continue;
                        }

                        if dist <= core_r {
                            for fy in (bed_y - 2)..bed_y {
                                if fy >= 4 {
                                    let existing = chunk.get(lx, fy as usize, lz);
                                    let floor_b = match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(existing) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else if fy == bed_y - 1 && ((wx + wz) & 1) == 0 {
                                                BLOCK_RIVER_GRAVEL
                                            } else if fy == bed_y - 1 {
                                                BLOCK_CAVERN_MOSS
                                            } else {
                                                BLOCK_STORM_SLATE
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if crate::world::is_water_block(existing) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else if fy == bed_y - 1 && ((wx * 3 + wz) & 1) == 0 {
                                                BLOCK_VOLCANIC_BASALT
                                            } else if fy == bed_y - 1 {
                                                BLOCK_MAGMA_CRUST
                                            } else {
                                                BLOCK_VOLCANIC_BASALT
                                            }
                                        }
                                    };
                                    chunk.set(lx, fy as usize, lz, floor_b);
                                }
                            }
                            for wy in bed_y..=top_y {
                                if wy >= 4 && wy < max_y_check {
                                    let existing = chunk.get(lx, wy as usize, lz);
                                    let place = match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(existing) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_RIVER_WATER
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if lava_touches_water_any(
                                                chunk,
                                                lx,
                                                lz,
                                                world_seed,
                                                world_ceiling,
                                                water_basins,
                                                water_rivers,
                                                water_ribbons,
                                                wx,
                                                wy,
                                                wz,
                                                col_surf,
                                                sea_level,
                                                aquifer_y,
                                            ) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_LAVA
                                            }
                                        }
                                    };
                                    chunk.set(lx, wy as usize, lz, place);
                                }
                            }
                            for ay in (top_y + 1)..=(top_y + vh) {
                                if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        ay as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                }
                            }
                        } else {
                            // Low airtight retaining bank strictly up to top_y (never overwriting same fluid).
                            for by in (bed_y - 2)..=top_y {
                                if by >= 4 && by < max_y_check {
                                    let cur = chunk.get(lx, by as usize, lz);
                                    match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(cur) {
                                                chunk.set(
                                                    lx,
                                                    by as usize,
                                                    lz,
                                                    BLOCK_OBSIDIAN_GLASS,
                                                );
                                            } else if !crate::world::is_water_block(cur)
                                                && (cur == BLOCK_AIR
                                                    || !crate::world::is_block_collidable(cur))
                                            {
                                                let bank_b = if by == top_y && ((wx + wz) & 1) == 0
                                                {
                                                    BLOCK_CAVERN_MOSS
                                                } else {
                                                    BLOCK_STORM_SLATE
                                                };
                                                chunk.set(lx, by as usize, lz, bank_b);
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if crate::world::is_water_block(cur) {
                                                chunk.set(
                                                    lx,
                                                    by as usize,
                                                    lz,
                                                    BLOCK_OBSIDIAN_GLASS,
                                                );
                                            } else if !crate::world::is_lava_block(cur)
                                                && (cur == BLOCK_AIR
                                                    || !crate::world::is_block_collidable(cur))
                                            {
                                                let bank_b = if by == top_y && ((wx + wz) & 1) == 0
                                                {
                                                    BLOCK_MAGMA_CRUST
                                                } else {
                                                    BLOCK_VOLCANIC_BASALT
                                                };
                                                chunk.set(lx, by as usize, lz, bank_b);
                                            }
                                        }
                                    }
                                }
                            }
                            let ledge_h = (vh * 2 / 3).max(4);
                            for ay in (top_y + 1)..=(top_y + ledge_h) {
                                if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        ay as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                }
                            }
                        }
                    }
                }
            } else {
                // Waterfall / Lavafall cascade segment (drop >= 2):
                // 1. Open plunge cavern dome, 2. Watertight plunge pool,
                // 3. Upper approach lip channel, 4. Continuous vertical falling curtain inside plunge pool.
                let pr = (n1.half_w + 2.2).max(4.5);
                let rim_r = pr + 2.2;
                let pmx = 0.5 * (n0.x + n1.x);
                let pmz = 0.5 * (n0.z + n1.z);
                let cr = (n0.half_w * 0.65).clamp(1.2, 1.9);
                let upper_bed_y = (n0.y - n0.depth + 1).max(6);

                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let pz = wz as f32;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let px = wx as f32;
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        let dist_n1 = (px - n1.x).hypot(pz - n1.z);
                        let (_, dist_lip) = point_to_seg_2d(px, pz, n0.x, n0.z, pmx, pmz);
                        let (_, dist_curtain) = point_to_seg_2d(px, pz, pmx, pmz, n1.x, n1.z);

                        // 1. Plunge cavern dome
                        if dist_n1 <= pr {
                            let dome_top = (n0.y + n0.vault_h).min(col_surf - 6).min(max_y_check);
                            for ay in (n1.y + 1)..=dome_top {
                                if ay >= 4 {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        ay as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                }
                            }
                        }

                        // 2. Watertight plunge pool centered at n1
                        if dist_n1 <= rim_r && n1.y + 2 < col_surf - 5 {
                            for fy in (n1.y - 4)..=(n1.y - 3) {
                                if fy >= 4 && fy < max_y_check {
                                    let existing = chunk.get(lx, fy as usize, lz);
                                    let floor_b = match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(existing) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else if fy == n1.y - 3 && ((wx + wz) & 1) == 0 {
                                                BLOCK_RIVER_GRAVEL
                                            } else {
                                                BLOCK_STORM_SLATE
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if crate::world::is_water_block(existing) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else if fy == n1.y - 3 && ((wx + wz) & 1) == 0 {
                                                BLOCK_MAGMA_CRUST
                                            } else {
                                                BLOCK_VOLCANIC_BASALT
                                            }
                                        }
                                    };
                                    chunk.set(lx, fy as usize, lz, floor_b);
                                }
                            }
                            if dist_n1 <= pr {
                                for wy in (n1.y - 2)..=n1.y {
                                    if wy >= 4 && wy < max_y_check {
                                        let existing = chunk.get(lx, wy as usize, lz);
                                        let place = match kind {
                                            SubRiverKind::Water => {
                                                if crate::world::is_lava_block(existing) {
                                                    BLOCK_OBSIDIAN_GLASS
                                                } else {
                                                    BLOCK_WATER
                                                }
                                            }
                                            SubRiverKind::Lava => {
                                                if lava_touches_water_any(
                                                    chunk,
                                                    lx,
                                                    lz,
                                                    world_seed,
                                                    world_ceiling,
                                                    water_basins,
                                                    water_rivers,
                                                    water_ribbons,
                                                    wx,
                                                    wy,
                                                    wz,
                                                    col_surf,
                                                    sea_level,
                                                    aquifer_y,
                                                ) {
                                                    BLOCK_OBSIDIAN_GLASS
                                                } else {
                                                    BLOCK_LAVA
                                                }
                                            }
                                        };
                                        chunk.set(lx, wy as usize, lz, place);
                                    }
                                }
                            } else {
                                for ry in (n1.y - 2)..=n1.y {
                                    if ry >= 4 && ry < max_y_check {
                                        let cur = chunk.get(lx, ry as usize, lz);
                                        match kind {
                                            SubRiverKind::Water => {
                                                if crate::world::is_lava_block(cur) {
                                                    chunk.set(
                                                        lx,
                                                        ry as usize,
                                                        lz,
                                                        BLOCK_OBSIDIAN_GLASS,
                                                    );
                                                } else if !crate::world::is_water_block(cur)
                                                    && (cur == BLOCK_AIR
                                                        || !crate::world::is_block_collidable(cur))
                                                {
                                                    chunk.set(
                                                        lx,
                                                        ry as usize,
                                                        lz,
                                                        BLOCK_STORM_SLATE,
                                                    );
                                                }
                                            }
                                            SubRiverKind::Lava => {
                                                if crate::world::is_water_block(cur) {
                                                    chunk.set(
                                                        lx,
                                                        ry as usize,
                                                        lz,
                                                        BLOCK_OBSIDIAN_GLASS,
                                                    );
                                                } else if !crate::world::is_lava_block(cur)
                                                    && (cur == BLOCK_AIR
                                                        || !crate::world::is_block_collidable(cur))
                                                {
                                                    chunk.set(
                                                        lx,
                                                        ry as usize,
                                                        lz,
                                                        BLOCK_VOLCANIC_BASALT,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let in_curtain = dist_n1 <= pr - 0.5 && dist_curtain <= cr;

                        // 3. Upper approach lip channel (n0 -> pm), leaving forward curtain lip open
                        if dist_lip <= n0.half_w + 2.2 && n0.y + 2 < col_surf - 5 {
                            if dist_lip <= n0.half_w {
                                if !in_curtain {
                                    for fy in (upper_bed_y - 2)..upper_bed_y {
                                        if fy >= 4 {
                                            let existing = chunk.get(lx, fy as usize, lz);
                                            let floor_b = match kind {
                                                SubRiverKind::Water => {
                                                    if crate::world::is_lava_block(existing) {
                                                        BLOCK_OBSIDIAN_GLASS
                                                    } else if fy == upper_bed_y - 1 {
                                                        BLOCK_RIVER_GRAVEL
                                                    } else {
                                                        BLOCK_STORM_SLATE
                                                    }
                                                }
                                                SubRiverKind::Lava => {
                                                    if crate::world::is_water_block(existing) {
                                                        BLOCK_OBSIDIAN_GLASS
                                                    } else if fy == upper_bed_y - 1 {
                                                        BLOCK_MAGMA_CRUST
                                                    } else {
                                                        BLOCK_VOLCANIC_BASALT
                                                    }
                                                }
                                            };
                                            chunk.set(lx, fy as usize, lz, floor_b);
                                        }
                                    }
                                    for wy in upper_bed_y..=n0.y {
                                        if wy >= 4 && wy < max_y_check {
                                            let existing = chunk.get(lx, wy as usize, lz);
                                            let place = match kind {
                                                SubRiverKind::Water => {
                                                    if crate::world::is_lava_block(existing) {
                                                        BLOCK_OBSIDIAN_GLASS
                                                    } else {
                                                        BLOCK_RIVER_WATER
                                                    }
                                                }
                                                SubRiverKind::Lava => {
                                                    if lava_touches_water_any(
                                                        chunk,
                                                        lx,
                                                        lz,
                                                        world_seed,
                                                        world_ceiling,
                                                        water_basins,
                                                        water_rivers,
                                                        water_ribbons,
                                                        wx,
                                                        wy,
                                                        wz,
                                                        col_surf,
                                                        sea_level,
                                                        aquifer_y,
                                                    ) {
                                                        BLOCK_OBSIDIAN_GLASS
                                                    } else {
                                                        BLOCK_LAVA
                                                    }
                                                }
                                            };
                                            chunk.set(lx, wy as usize, lz, place);
                                        }
                                    }
                                }
                                for ay in (n0.y + 1)..=(n0.y + n0.vault_h) {
                                    if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                        carve_open_vault_air_border_safe(
                                            chunk,
                                            lx,
                                            ay as usize,
                                            lz,
                                            wx,
                                            wz,
                                            col_surf,
                                            world_seed,
                                            world_ceiling,
                                            aquifer_y,
                                            lava_table_y,
                                            water_basins,
                                            water_rivers,
                                            water_ribbons,
                                            lava_basins,
                                            lava_rivers,
                                            lava_ribbons,
                                            oil_basins,
                                        );
                                    }
                                }
                            } else if !in_curtain {
                                for by in (upper_bed_y - 2)..=n0.y {
                                    if by >= 4 && by < max_y_check {
                                        let cur = chunk.get(lx, by as usize, lz);
                                        match kind {
                                            SubRiverKind::Water => {
                                                if crate::world::is_lava_block(cur) {
                                                    chunk.set(
                                                        lx,
                                                        by as usize,
                                                        lz,
                                                        BLOCK_OBSIDIAN_GLASS,
                                                    );
                                                } else if !crate::world::is_water_block(cur)
                                                    && (cur == BLOCK_AIR
                                                        || !crate::world::is_block_collidable(cur))
                                                {
                                                    chunk.set(
                                                        lx,
                                                        by as usize,
                                                        lz,
                                                        BLOCK_STORM_SLATE,
                                                    );
                                                }
                                            }
                                            SubRiverKind::Lava => {
                                                if crate::world::is_water_block(cur) {
                                                    chunk.set(
                                                        lx,
                                                        by as usize,
                                                        lz,
                                                        BLOCK_OBSIDIAN_GLASS,
                                                    );
                                                } else if !crate::world::is_lava_block(cur)
                                                    && (cur == BLOCK_AIR
                                                        || !crate::world::is_block_collidable(cur))
                                                {
                                                    chunk.set(
                                                        lx,
                                                        by as usize,
                                                        lz,
                                                        BLOCK_VOLCANIC_BASALT,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // 4. Continuous vertical falling cascade curtain strictly inside plunge pool
                        if in_curtain && n0.y < col_surf - 5 && n0.y < max_y_check {
                            let crest = match kind {
                                SubRiverKind::Water => {
                                    if crate::world::is_lava_block(chunk.get(lx, n0.y as usize, lz))
                                    {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_RIVER_WATER
                                    }
                                }
                                SubRiverKind::Lava => {
                                    if lava_touches_water_any(
                                        chunk,
                                        lx,
                                        lz,
                                        world_seed,
                                        world_ceiling,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        wx,
                                        n0.y,
                                        wz,
                                        col_surf,
                                        sea_level,
                                        aquifer_y,
                                    ) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_LAVA
                                    }
                                }
                            };
                            chunk.set(lx, n0.y as usize, lz, crest);
                            for wy in (n1.y + 1)..=(n0.y - 1) {
                                if wy >= 4 && wy < max_y_check {
                                    let existing = chunk.get(lx, wy as usize, lz);
                                    let fall_b = match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(existing) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_WATER_FLOW_BASE
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if lava_touches_water_any(
                                                chunk,
                                                lx,
                                                lz,
                                                world_seed,
                                                world_ceiling,
                                                water_basins,
                                                water_rivers,
                                                water_ribbons,
                                                wx,
                                                wy,
                                                wz,
                                                col_surf,
                                                sea_level,
                                                aquifer_y,
                                            ) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_LAVA_FLOW_BASE
                                            }
                                        }
                                    };
                                    chunk.set(lx, wy as usize, lz, fall_b);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Stamps sweeping surreal cavern-weaving [`SubterraneanRibbon`] aqueducts with anchor pools,
/// sculpted glowing retaining lips, arched cavern undercuts, and spillover cascades into
/// watertight plunge pools.
#[allow(clippy::too_many_arguments)]
fn stamp_underground_sub_ribbons(
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    kind: SubRiverKind,
    ribbons: &[SubterraneanRibbon],
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    oil_basins: &[BasinSpec],
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let max_y_check = (CHUNK_SIZE_Y as i32) - 6;

    for r in ribbons {
        if r.max_x < base_wx || r.min_x > max_wx || r.max_z < base_wz || r.min_z > max_wz {
            continue;
        }
        stamp_sub_river_pool(
            chunk,
            surface_heights,
            kind,
            &r.start_pool,
            true,
            water_basins,
            water_rivers,
            water_ribbons,
            lava_basins,
            lava_rivers,
            lava_ribbons,
            oil_basins,
            world_seed,
            world_ceiling,
            sea_level,
            aquifer_y,
            lava_table_y,
        );
        stamp_sub_river_pool(
            chunk,
            surface_heights,
            kind,
            &r.end_pool,
            false,
            water_basins,
            water_rivers,
            water_ribbons,
            lava_basins,
            lava_rivers,
            lava_ribbons,
            oil_basins,
            world_seed,
            world_ceiling,
            sea_level,
            aquifer_y,
            lava_table_y,
        );

        let last_seg_idx = r.nodes.len().saturating_sub(2).max(1);
        for (idx, w) in r.nodes.windows(2).enumerate() {
            let n0 = w[0];
            let n1 = w[1];
            let progress = (idx as f32) / (last_seg_idx as f32);
            let seg_pad = (n0.half_w.max(n1.half_w) + 3.0).ceil() as i32;
            let smin_x = (n0.x.min(n1.x).floor() as i32) - seg_pad;
            let smax_x = (n0.x.max(n1.x).ceil() as i32) + seg_pad;
            let smin_z = (n0.z.min(n1.z).floor() as i32) - seg_pad;
            let smax_z = (n0.z.max(n1.z).ceil() as i32) + seg_pad;
            if smax_x < base_wx || smin_x > max_wx || smax_z < base_wz || smin_z > max_wz {
                continue;
            }

            for lz in 0..CHUNK_SIZE_Z {
                let wz = base_wz + (lz as i32);
                let pz = wz as f32;
                for lx in 0..CHUNK_SIZE_X {
                    let wx = base_wx + (lx as i32);
                    let px = wx as f32;
                    let (t, dist) = point_to_seg_2d(px, pz, n0.x, n0.z, n1.x, n1.z);
                    let core_r = n0.half_w + (n1.half_w - n0.half_w) * t;
                    let bank_r = core_r + 1.85;
                    if dist > bank_r {
                        continue;
                    }
                    let col_surf = surface_heights[lz][lx].min(max_y_check);
                    let rim_cap = (col_surf - 2).min(max_y_check);
                    let fluid_cap = (col_surf - 5).min(max_y_check);
                    let top_y = sub_ribbon_seg_top_y(n0.y, n1.y, t);
                    let t_lo = (t - 0.35).clamp(0.0, 1.0);
                    let t_hi = (t + 0.35).clamp(0.0, 1.0);
                    let y_a = sub_ribbon_seg_top_y(n0.y, n1.y, t_lo);
                    let y_b = sub_ribbon_seg_top_y(n0.y, n1.y, t_hi);
                    let bank_top_y = y_a.max(y_b);
                    let bank_bot_y = (y_a.min(y_b) - n0.depth).max(4);
                    let bed_y = (top_y - n0.depth + 1).max(6);
                    let vh = n0.vault_h;

                    if dist <= core_r {
                        // Solid 2-block aqueduct keel directly underneath the fluid bed.
                        for fy in (bed_y - 2)..bed_y {
                            if fy >= 4 && fy < rim_cap {
                                let existing = chunk.get(lx, fy as usize, lz);
                                let floor_b = match kind {
                                    SubRiverKind::Water => {
                                        if crate::world::is_lava_block(existing) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else if fy == bed_y - 1 && (wx + wz).rem_euclid(5) == 0 {
                                            BLOCK_AETHER_CRYSTAL
                                        } else if fy == bed_y - 1 && ((wx + wz) & 1) == 0 {
                                            BLOCK_DRIPSTONE
                                        } else {
                                            BLOCK_STORM_SLATE
                                        }
                                    }
                                    SubRiverKind::Lava => {
                                        if crate::world::is_water_block(existing) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else if fy == bed_y - 1 && (wx + wz).rem_euclid(5) == 0 {
                                            BLOCK_MAGMA_CRUST
                                        } else {
                                            BLOCK_VOLCANIC_BASALT
                                        }
                                    }
                                };
                                chunk.set(lx, fy as usize, lz, floor_b);
                            }
                        }
                        // Tapered lower keel spine for sculpted V-keel silhouette.
                        if dist <= core_r * 0.55 && bed_y - 3 >= 4 && bed_y - 3 < fluid_cap {
                            let existing = chunk.get(lx, (bed_y - 3) as usize, lz);
                            let keel_b = match kind {
                                SubRiverKind::Water => {
                                    if crate::world::is_lava_block(existing) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_STORM_SLATE
                                    }
                                }
                                SubRiverKind::Lava => {
                                    if crate::world::is_water_block(existing) {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_VOLCANIC_BASALT
                                    }
                                }
                            };
                            chunk.set(lx, (bed_y - 3) as usize, lz, keel_b);
                        }
                        // Mid-span arched cavern undercut strictly below the solid keel.
                        if (0.10..=0.90).contains(&progress) {
                            let uc_lo = (bed_y - 10).max(5).max(lava_table_y + 2);
                            let uc_hi = bed_y - 4;
                            if uc_hi >= uc_lo {
                                for ay in uc_lo..=uc_hi {
                                    if ay < col_surf - 5 && ay < max_y_check {
                                        carve_open_vault_air_border_safe(
                                            chunk,
                                            lx,
                                            ay as usize,
                                            lz,
                                            wx,
                                            wz,
                                            col_surf,
                                            world_seed,
                                            world_ceiling,
                                            aquifer_y,
                                            lava_table_y,
                                            water_basins,
                                            water_rivers,
                                            water_ribbons,
                                            lava_basins,
                                            lava_rivers,
                                            lava_ribbons,
                                            oil_basins,
                                        );
                                    }
                                }
                            }
                        }
                        // Fluid channel fill with cross-chunk reactive guards.
                        for wy in bed_y..=top_y {
                            if wy >= 4 && wy < max_y_check {
                                let existing = chunk.get(lx, wy as usize, lz);
                                let place = match kind {
                                    SubRiverKind::Water => {
                                        if crate::world::is_lava_block(existing)
                                            || coord_touches_lava_network(
                                                world_seed,
                                                world_ceiling,
                                                lava_basins,
                                                lava_rivers,
                                                lava_ribbons,
                                                wx,
                                                wy,
                                                wz,
                                                col_surf,
                                                sea_level,
                                                lava_table_y,
                                            )
                                        {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else {
                                            BLOCK_RIVER_WATER
                                        }
                                    }
                                    SubRiverKind::Lava => {
                                        if lava_touches_water_any(
                                            chunk,
                                            lx,
                                            lz,
                                            world_seed,
                                            world_ceiling,
                                            water_basins,
                                            water_rivers,
                                            water_ribbons,
                                            wx,
                                            wy,
                                            wz,
                                            col_surf,
                                            sea_level,
                                            aquifer_y,
                                        ) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else {
                                            BLOCK_LAVA
                                        }
                                    }
                                };
                                chunk.set(lx, wy as usize, lz, place);
                            }
                        }
                        // Overhead vaulted cavern air above the ribbon.
                        for ay in (top_y + 1)..=(top_y + vh) {
                            if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    ay as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            }
                        }
                    } else {
                        // Sculpted luminous aqueduct retaining lip stopping strictly at bank_top_y.
                        for wy in bank_bot_y..=bank_top_y {
                            if wy >= 4
                                && wy < max_y_check
                                && !point_in_sub_ribbon_body(r, wx, wy, wz)
                            {
                                let cur = chunk.get(lx, wy as usize, lz);
                                match kind {
                                    SubRiverKind::Water => {
                                        if crate::world::is_lava_block(cur) {
                                            chunk.set(lx, wy as usize, lz, BLOCK_OBSIDIAN_GLASS);
                                        } else if !crate::world::is_water_block(cur) {
                                            let rim_b = if wy == bank_top_y
                                                && (wx * 3 + wz * 5).rem_euclid(6) == 0
                                            {
                                                BLOCK_AETHER_CRYSTAL
                                            } else if wy == bank_top_y && ((wx + wz) & 1) == 0 {
                                                BLOCK_DRIPSTONE
                                            } else {
                                                BLOCK_STORM_SLATE
                                            };
                                            chunk.set(lx, wy as usize, lz, rim_b);
                                        }
                                    }
                                    SubRiverKind::Lava => {
                                        if crate::world::is_water_block(cur) {
                                            chunk.set(lx, wy as usize, lz, BLOCK_OBSIDIAN_GLASS);
                                        } else if !crate::world::is_lava_block(cur) {
                                            let rim_b = if wy == bank_top_y
                                                && (wx * 3 + wz * 5).rem_euclid(5) == 0
                                            {
                                                BLOCK_MAGMA_CRUST
                                            } else if wy == bank_top_y && ((wx + wz) & 1) == 0 {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_VOLCANIC_BASALT
                                            };
                                            chunk.set(lx, wy as usize, lz, rim_b);
                                        }
                                    }
                                }
                            }
                        }
                        let rim_air_top = bank_top_y + (vh - 1).max(4);
                        for ay in (bank_top_y + 1)..=rim_air_top {
                            if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    ay as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            }
                        }
                        if (0.12..=0.88).contains(&progress) {
                            let uc_lo = (bank_bot_y - 8).max(5).max(lava_table_y + 2);
                            let uc_hi = bank_bot_y - 2;
                            if uc_hi >= uc_lo {
                                for ay in uc_lo..=uc_hi {
                                    if ay < col_surf - 5 && ay < max_y_check {
                                        carve_open_vault_air_border_safe(
                                            chunk,
                                            lx,
                                            ay as usize,
                                            lz,
                                            wx,
                                            wz,
                                            col_surf,
                                            world_seed,
                                            world_ceiling,
                                            aquifer_y,
                                            lava_table_y,
                                            water_basins,
                                            water_rivers,
                                            water_ribbons,
                                            lava_basins,
                                            lava_rivers,
                                            lava_ribbons,
                                            oil_basins,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Stamp spillover cascades LAST so notches cut cleanly through the aqueduct lip.
        for c in &r.cascades {
            let rim_r = c.pool_r + 2.0;
            let halo_pad = (c.pool_r + 3.0).ceil() as i32;
            let cmin_x = (c.x - halo_pad).min(c.src_x.floor() as i32 - 2);
            let cmax_x = (c.x + halo_pad).max(c.src_x.ceil() as i32 + 2);
            let cmin_z = (c.z - halo_pad).min(c.src_z.floor() as i32 - 2);
            let cmax_z = (c.z + halo_pad).max(c.src_z.ceil() as i32 + 2);
            if cmax_x < base_wx || cmin_x > max_wx || cmax_z < base_wz || cmin_z > max_wz {
                continue;
            }

            let floor_bot = (c.pool_y - c.pool_depth - 1).max(4);
            let floor_top = (c.pool_y - c.pool_depth).max(4);
            let bridge_r = c.curtain_r.min(1.45);
            for lz in 0..CHUNK_SIZE_Z {
                let wz = base_wz + (lz as i32);
                let pz = wz as f32;
                for lx in 0..CHUNK_SIZE_X {
                    let wx = base_wx + (lx as i32);
                    let px = wx as f32;
                    let col_surf = surface_heights[lz][lx].min(max_y_check);
                    let rim_cap = (col_surf - 2).min(max_y_check);
                    let fluid_cap = (col_surf - 5).min(max_y_check);
                    let d_pool = ((wx - c.x) as f32).hypot((wz - c.z) as f32);
                    let (_, d_bridge) =
                        point_to_seg_2d(px, pz, c.src_x, c.src_z, c.x as f32, c.z as f32);
                    let in_curtain = d_pool <= c.curtain_r;

                    // 1. Watertight plunge pool
                    if d_pool <= rim_r {
                        for fy in floor_bot..=floor_top {
                            if fy < rim_cap {
                                let existing = chunk.get(lx, fy as usize, lz);
                                let fb = match kind {
                                    SubRiverKind::Water => {
                                        if crate::world::is_lava_block(existing) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else if fy == floor_top && ((wx + wz) & 1) == 0 {
                                            BLOCK_RIVER_GRAVEL
                                        } else {
                                            BLOCK_STORM_SLATE
                                        }
                                    }
                                    SubRiverKind::Lava => {
                                        if crate::world::is_water_block(existing) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else if fy == floor_top && ((wx + wz) & 1) == 0 {
                                            BLOCK_MAGMA_CRUST
                                        } else {
                                            BLOCK_VOLCANIC_BASALT
                                        }
                                    }
                                };
                                chunk.set(lx, fy as usize, lz, fb);
                            }
                        }
                        if d_pool <= c.pool_r {
                            for wy in (floor_top + 1)..=c.pool_y {
                                if wy >= 4 && wy < fluid_cap {
                                    let existing = chunk.get(lx, wy as usize, lz);
                                    let place = match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(existing)
                                                || coord_touches_lava_network(
                                                    world_seed,
                                                    world_ceiling,
                                                    lava_basins,
                                                    lava_rivers,
                                                    lava_ribbons,
                                                    wx,
                                                    wy,
                                                    wz,
                                                    col_surf,
                                                    sea_level,
                                                    lava_table_y,
                                                )
                                            {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_WATER
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if lava_touches_water_any(
                                                chunk,
                                                lx,
                                                lz,
                                                world_seed,
                                                world_ceiling,
                                                water_basins,
                                                water_rivers,
                                                water_ribbons,
                                                wx,
                                                wy,
                                                wz,
                                                col_surf,
                                                sea_level,
                                                aquifer_y,
                                            ) {
                                                BLOCK_OBSIDIAN_GLASS
                                            } else {
                                                BLOCK_LAVA
                                            }
                                        }
                                    };
                                    chunk.set(lx, wy as usize, lz, place);
                                }
                            }
                        } else {
                            for ry in (floor_top + 1)..=c.pool_y {
                                if ry >= 4 && ry < max_y_check {
                                    let cur = chunk.get(lx, ry as usize, lz);
                                    match kind {
                                        SubRiverKind::Water => {
                                            if crate::world::is_lava_block(cur) {
                                                chunk.set(
                                                    lx,
                                                    ry as usize,
                                                    lz,
                                                    BLOCK_OBSIDIAN_GLASS,
                                                );
                                            } else if !crate::world::is_water_block(cur)
                                                && (cur == BLOCK_AIR
                                                    || !crate::world::is_block_collidable(cur))
                                            {
                                                let rim_b = if ry == c.pool_y
                                                    && (wx * 3 + wz * 5).rem_euclid(5) == 0
                                                {
                                                    BLOCK_AETHER_CRYSTAL
                                                } else {
                                                    BLOCK_STORM_SLATE
                                                };
                                                chunk.set(lx, ry as usize, lz, rim_b);
                                            }
                                        }
                                        SubRiverKind::Lava => {
                                            if crate::world::is_water_block(cur) {
                                                chunk.set(
                                                    lx,
                                                    ry as usize,
                                                    lz,
                                                    BLOCK_OBSIDIAN_GLASS,
                                                );
                                            } else if !crate::world::is_lava_block(cur)
                                                && (cur == BLOCK_AIR
                                                    || !crate::world::is_block_collidable(cur))
                                            {
                                                let rim_b = if ry == c.pool_y
                                                    && (wx * 3 + wz * 5).rem_euclid(5) == 0
                                                {
                                                    BLOCK_MAGMA_CRUST
                                                } else {
                                                    BLOCK_VOLCANIC_BASALT
                                                };
                                                chunk.set(lx, ry as usize, lz, rim_b);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Open cavern air around the curtain above the plunge pool.
                    if d_pool <= c.pool_r + 2.2 && !in_curtain && d_bridge > bridge_r {
                        for ay in (c.pool_y + 1)..=(c.top_y + 4) {
                            if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    ay as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            }
                        }
                    }

                    // 2. Continuous vertical falling curtain anchored on top of plunge pool fluid.
                    if in_curtain {
                        for wy in (c.pool_y + 1)..=c.top_y {
                            if wy >= 4 && wy < max_y_check {
                                let existing = chunk.get(lx, wy as usize, lz);
                                let fall_b = match kind {
                                    SubRiverKind::Water => {
                                        if crate::world::is_lava_block(existing)
                                            || coord_touches_lava_network(
                                                world_seed,
                                                world_ceiling,
                                                lava_basins,
                                                lava_rivers,
                                                lava_ribbons,
                                                wx,
                                                wy,
                                                wz,
                                                col_surf,
                                                sea_level,
                                                lava_table_y,
                                            )
                                        {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else {
                                            BLOCK_WATER_FLOW_BASE
                                        }
                                    }
                                    SubRiverKind::Lava => {
                                        if lava_touches_water_any(
                                            chunk,
                                            lx,
                                            lz,
                                            world_seed,
                                            world_ceiling,
                                            water_basins,
                                            water_rivers,
                                            water_ribbons,
                                            wx,
                                            wy,
                                            wz,
                                            col_surf,
                                            sea_level,
                                            aquifer_y,
                                        ) {
                                            BLOCK_VOLCANIC_BASALT
                                        } else {
                                            BLOCK_LAVA_FLOW_BASE
                                        }
                                    }
                                };
                                chunk.set(lx, wy as usize, lz, fall_b);
                            }
                        }
                    }

                    // 3. Spillway connector bridge pouring out of the notched lip into the curtain.
                    if d_bridge <= bridge_r && !in_curtain && c.top_y >= 5 && c.top_y < max_y_check
                    {
                        let sill_y = (c.top_y - 1) as usize;
                        let sill_cur = chunk.get(lx, sill_y, lz);
                        if !crate::fluids::is_fluid_block(sill_cur)
                            && !crate::world::is_block_collidable(sill_cur)
                        {
                            let sill_b = match kind {
                                SubRiverKind::Water => BLOCK_STORM_SLATE,
                                SubRiverKind::Lava => BLOCK_VOLCANIC_BASALT,
                            };
                            chunk.set(lx, sill_y, lz, sill_b);
                        }
                        let existing = chunk.get(lx, c.top_y as usize, lz);
                        let flow_b = match kind {
                            SubRiverKind::Water => {
                                if crate::world::is_lava_block(existing)
                                    || coord_touches_lava_network(
                                        world_seed,
                                        world_ceiling,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        wx,
                                        c.top_y,
                                        wz,
                                        col_surf,
                                        sea_level,
                                        lava_table_y,
                                    )
                                {
                                    BLOCK_OBSIDIAN_GLASS
                                } else {
                                    BLOCK_WATER_FLOW_BASE
                                }
                            }
                            SubRiverKind::Lava => {
                                if lava_touches_water_any(
                                    chunk,
                                    lx,
                                    lz,
                                    world_seed,
                                    world_ceiling,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    wx,
                                    c.top_y,
                                    wz,
                                    col_surf,
                                    sea_level,
                                    aquifer_y,
                                ) {
                                    BLOCK_VOLCANIC_BASALT
                                } else {
                                    BLOCK_LAVA_FLOW_BASE
                                }
                            }
                        };
                        chunk.set(lx, c.top_y as usize, lz, flow_b);
                        for ay in (c.top_y + 1)..=(c.top_y + 4) {
                            if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    ay as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Stamps deep surreal cavern landmarks: Suspended Geode "Moons", Slanted Alien Monolith Fields,
/// and Thermal Prism Crossings (water aqueduct arching cleanly above a lava channel).
#[allow(clippy::too_many_arguments)]
fn stamp_deep_landmarks(
    chunk: &mut VoxelChunk,
    surface_heights: &[[i32; CHUNK_SIZE_X]; CHUNK_SIZE_Z],
    landmarks: &[DeepLandmarkSpec],
    water_basins: &[BasinSpec],
    water_rivers: &[SubterraneanRiver],
    water_ribbons: &[SubterraneanRibbon],
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    oil_basins: &[BasinSpec],
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
) {
    let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
    let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
    let max_wx = base_wx + (CHUNK_SIZE_X as i32) - 1;
    let max_wz = base_wz + (CHUNK_SIZE_Z as i32) - 1;
    let max_y_check = (CHUNK_SIZE_Y as i32) - 6;

    for lm in landmarks {
        if lm.max_x < base_wx || lm.min_x > max_wx || lm.max_z < base_wz || lm.min_z > max_wz {
            continue;
        }
        match lm.kind {
            DeepLandmarkKind::GeodeMoon => {
                let mr = lm.moon_r as f32;
                let cr = (lm.moon_r + 7) as f32;
                let adx = lm.angle.cos();
                let adz = lm.angle.sin();
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = (wz - lm.cz) as f32;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = (wx - lm.cx) as f32;
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        if lm.cy + lm.dome_h >= col_surf - 5 {
                            continue;
                        }
                        let horiz_sq = dx * dx + dz * dz;
                        if horiz_sq > (cr + 2.0) * (cr + 2.0) {
                            continue;
                        }
                        let y_lo = (lm.cy - lm.moon_r - 7).max(4);
                        let y_hi = (lm.cy + lm.moon_r + 7).min(col_surf - 6).min(max_y_check);
                        let across = (-dx * adz + dz * adx).abs();
                        for wy in y_lo..=y_hi {
                            let dy = (wy - lm.cy) as f32;
                            let d = (horiz_sq + dy * dy).sqrt();
                            if d <= cr && d > mr {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    wy as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            } else if d <= mr && d >= mr - 1.2 {
                                if across <= 2.0 && dy.abs() <= 2.0 {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        wy as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                } else {
                                    let rind = if ((wx + wy + wz) & 3) == 0 {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_STORM_SLATE
                                    };
                                    chunk.set(lx, wy as usize, lz, rind);
                                }
                            } else if d < mr - 1.2 && d >= mr - 2.2 {
                                if across <= 2.0 && dy.abs() <= 2.0 {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        wy as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                } else {
                                    let inner = if hash_3d(world_seed ^ 0x6E0D_E111, wx, wy, wz)
                                        > 0.78
                                    {
                                        BLOCK_AMBER_RESIN
                                    } else if hash_3d(world_seed ^ 0x6E0D_E112, wx, wy, wz) > 0.56 {
                                        BLOCK_VOID_AETHER_CRYSTAL
                                    } else {
                                        BLOCK_AETHER_CRYSTAL
                                    };
                                    chunk.set(lx, wy as usize, lz, inner);
                                }
                            } else if d < mr - 2.2 {
                                let floor_y = lm.cy - (lm.moon_r - 3);
                                if wy == floor_y {
                                    chunk.set(lx, wy as usize, lz, BLOCK_CAVERN_MOSS);
                                } else if wy == floor_y + 1
                                    && hash_3d(world_seed ^ 0x6E0D_E222, wx, 0, wz) > 0.80
                                {
                                    chunk.set(lx, wy as usize, lz, BLOCK_GLOW_MUSHROOM);
                                } else {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        wy as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                }
                            }
                        }
                    }
                }
                // Diagonal crystal spokes anchoring the hollow Geode Moon into the chamber walls.
                for si in 0..4 {
                    let sang = lm.angle + (si as f32) * std::f32::consts::FRAC_PI_2 + 0.35;
                    let sy_sign = if (si & 1) == 0 { 0.45_f32 } else { -0.45_f32 };
                    let sdir_x = sang.cos();
                    let sdir_z = sang.sin();
                    let steps = (lm.moon_r + 9) * 2;
                    for st in (lm.moon_r * 2 - 1)..=steps {
                        let dist = (st as f32) * 0.5;
                        let wx = lm.cx + (sdir_x * dist).round() as i32;
                        let wy = lm.cy + (sy_sign * dist).round() as i32;
                        let wz = lm.cz + (sdir_z * dist).round() as i32;
                        let lx = wx - base_wx;
                        let lz = wz - base_wz;
                        if (0..(CHUNK_SIZE_X as i32)).contains(&lx)
                            && (0..(CHUNK_SIZE_Z as i32)).contains(&lz)
                            && wy >= 4
                            && wy < max_y_check
                        {
                            let sb = if (st & 2) == 0 {
                                BLOCK_AETHER_CRYSTAL
                            } else {
                                BLOCK_DRIPSTONE
                            };
                            chunk.set(lx as usize, wy as usize, lz as usize, sb);
                        }
                    }
                }
                // Hanging Sky-Blossom tendrils anchored directly under solid geode rock.
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = (wz - lm.cz) as f32;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = (wx - lm.cx) as f32;
                        if dx * dx + dz * dz > mr * mr {
                            continue;
                        }
                        if hash_3d(world_seed ^ 0x6E0D_E333, wx, 0, wz) < 0.72 {
                            continue;
                        }
                        for wy in (lm.cy - lm.moon_r - 1)..=(lm.cy + lm.moon_r - 1) {
                            if wy <= 5 || wy + 1 >= max_y_check {
                                continue;
                            }
                            if chunk.get(lx, wy as usize, lz) == BLOCK_AIR
                                && crate::world::is_block_collidable(chunk.get(
                                    lx,
                                    (wy + 1) as usize,
                                    lz,
                                ))
                            {
                                let len =
                                    1 + (hash_3d(world_seed ^ 0x6E0D_E444, wx, 0, wz) * 3.0) as i32;
                                for step in 0..len {
                                    let ty = wy - step;
                                    if ty > 4 && chunk.get(lx, ty as usize, lz) == BLOCK_AIR {
                                        chunk.set(lx, ty as usize, lz, BLOCK_SKY_BLOSSOM_VINE);
                                    } else {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            DeepLandmarkKind::SlantedMonoliths => {
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = (wz - lm.cz) as f32 / (lm.rz.max(1) as f32);
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = (wx - lm.cx) as f32 / (lm.rx.max(1) as f32);
                        let r_norm = (dx * dx + dz * dz).sqrt();
                        if r_norm > 1.05 {
                            continue;
                        }
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        if lm.cy + lm.dome_h >= col_surf - 5 {
                            continue;
                        }
                        // Leveled solid floor.
                        for fy in (lm.cy - 2)..=lm.cy {
                            if fy >= 4 && fy < max_y_check {
                                let cur = chunk.get(lx, fy as usize, lz);
                                if !crate::fluids::is_fluid_block(cur) {
                                    let fb = if fy == lm.cy && ((wx + wz) & 1) == 0 {
                                        BLOCK_VOLCANIC_BASALT
                                    } else {
                                        BLOCK_STORM_SLATE
                                    };
                                    chunk.set(lx, fy as usize, lz, fb);
                                }
                            }
                        }
                        let dh = ((1.0 - (r_norm / 1.05).min(1.0).powi(2)).max(0.0).sqrt()
                            * lm.dome_h as f32)
                            .round() as i32;
                        for ay in (lm.cy + 1)..=(lm.cy + dh) {
                            if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    ay as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            }
                        }
                    }
                }
                // Parallel tilted obsidian/basalt monolith slabs with glowing crystal veins.
                for &(ox, oz, hw, h) in &lm.monoliths {
                    for dy in -1..=h {
                        let wy = lm.cy + dy;
                        if wy < 4 || wy >= max_y_check {
                            continue;
                        }
                        let shift_x = (lm.tilt_x * dy as f32).round() as i32;
                        let shift_z = (lm.tilt_z * dy as f32).round() as i32;
                        for mz in -hw..=hw {
                            for mx in -hw..=hw {
                                let wx = lm.cx + ox + shift_x + mx;
                                let wz = lm.cz + oz + shift_z + mz;
                                let lx = wx - base_wx;
                                let lz = wz - base_wz;
                                if (0..(CHUNK_SIZE_X as i32)).contains(&lx)
                                    && (0..(CHUNK_SIZE_Z as i32)).contains(&lz)
                                {
                                    let mb = if mx == 0 && mz == 0 && dy > 2 && dy % 3 == 0 {
                                        if (ox + oz) & 1 == 0 {
                                            BLOCK_AETHER_CRYSTAL
                                        } else {
                                            BLOCK_SULFUR_CRUST
                                        }
                                    } else if (mx.abs() == hw && mz.abs() == hw) || dy % 4 == 0 {
                                        BLOCK_OBSIDIAN_GLASS
                                    } else {
                                        BLOCK_VOLCANIC_BASALT
                                    };
                                    chunk.set(lx as usize, wy as usize, lz as usize, mb);
                                }
                            }
                        }
                    }
                }
            }
            DeepLandmarkKind::ThermalPrismCrossing => {
                let ldir_x = lm.angle.cos();
                let ldir_z = lm.angle.sin();
                let wdir_x = -ldir_z;
                let wdir_z = ldir_x;

                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = (wz - lm.cz) as f32;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = (wx - lm.cx) as f32;
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        if lm.cy + lm.dome_h >= col_surf - 5 {
                            continue;
                        }
                        let r_norm = (dx * dx + dz * dz).sqrt() / (lm.rx.max(1) as f32);
                        if r_norm <= 1.05 {
                            let dh = ((1.0 - (r_norm / 1.05).min(1.0).powi(2)).max(0.0).sqrt()
                                * lm.dome_h as f32)
                                .round() as i32;
                            for ay in (lm.cy - 5)..=(lm.cy + dh) {
                                if ay >= 4 && ay < col_surf - 5 && ay < max_y_check {
                                    carve_open_vault_air_border_safe(
                                        chunk,
                                        lx,
                                        ay as usize,
                                        lz,
                                        wx,
                                        wz,
                                        col_surf,
                                        world_seed,
                                        world_ceiling,
                                        aquifer_y,
                                        lava_table_y,
                                        water_basins,
                                        water_rivers,
                                        water_ribbons,
                                        lava_basins,
                                        lava_rivers,
                                        lava_ribbons,
                                        oil_basins,
                                    );
                                }
                            }
                            for fy in (lm.cy - 7)..=(lm.cy - 6) {
                                if fy >= 4 && fy < max_y_check {
                                    let cur = chunk.get(lx, fy as usize, lz);
                                    if !crate::fluids::is_fluid_block(cur) {
                                        chunk.set(lx, fy as usize, lz, BLOCK_VOLCANIC_BASALT);
                                    }
                                }
                            }
                        }

                        // Lower Lava Channel along `angle`.
                        let l_along = (dx * ldir_x + dz * ldir_z).abs();
                        let l_across = (dx * wdir_x + dz * wdir_z).abs();
                        if l_along <= 15.0 && l_across <= 4.6 {
                            for fy in (lm.cy - 7)..=(lm.cy - 6) {
                                if fy >= 4 && fy < max_y_check {
                                    chunk.set(lx, fy as usize, lz, BLOCK_VOLCANIC_BASALT);
                                }
                            }
                            if l_along <= 13.0 && l_across <= 2.8 {
                                for wy in (lm.cy - 5)..=(lm.cy - 4) {
                                    if wy >= 4 && wy < max_y_check {
                                        let place = if lava_touches_water_any(
                                            chunk,
                                            lx,
                                            lz,
                                            world_seed,
                                            world_ceiling,
                                            water_basins,
                                            water_rivers,
                                            water_ribbons,
                                            wx,
                                            wy,
                                            wz,
                                            col_surf,
                                            sea_level,
                                            aquifer_y,
                                        ) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else {
                                            BLOCK_LAVA
                                        };
                                        chunk.set(lx, wy as usize, lz, place);
                                    }
                                }
                            } else {
                                for ry in (lm.cy - 5)..=(lm.cy - 4) {
                                    if ry >= 4 && ry < max_y_check {
                                        let rb = if ry == lm.cy - 4 && ((wx + wz) & 1) == 0 {
                                            BLOCK_MAGMA_CRUST
                                        } else {
                                            BLOCK_VOLCANIC_BASALT
                                        };
                                        chunk.set(lx, ry as usize, lz, rb);
                                    }
                                }
                            }
                        }

                        // 4 Obsidian-Crystal Prism Pillars framing the crossing corners.
                        for &(px_off, pz_off) in
                            &[(-4.5_f32, -4.5_f32), (4.5, -4.5), (-4.5, 4.5), (4.5, 4.5)]
                        {
                            if (dx - (ldir_x * px_off + wdir_x * pz_off)).abs() <= 1.0
                                && (dz - (ldir_z * px_off + wdir_z * pz_off)).abs() <= 1.0
                            {
                                for py in (lm.cy - 6)..=(lm.cy + 8) {
                                    if py >= 4 && py < max_y_check {
                                        let pb = if (py - lm.cy).rem_euclid(6) == 0 {
                                            BLOCK_SOLAR_AETHER_CRYSTAL
                                        } else if (py - lm.cy).rem_euclid(3) == 0 {
                                            BLOCK_VOID_AETHER_CRYSTAL
                                        } else {
                                            BLOCK_OBSIDIAN_GLASS
                                        };
                                        chunk.set(lx, py as usize, lz, pb);
                                    }
                                }
                            }
                        }

                        // Upper Water Aqueduct Bridge perpendicular to the lava channel (7 blocks above lava).
                        let w_along = (dx * wdir_x + dz * wdir_z).abs();
                        let w_across = (dx * ldir_x + dz * ldir_z).abs();
                        if w_along <= 14.0 && w_across <= 4.0 {
                            for fy in lm.cy..=(lm.cy + 1) {
                                if fy >= 4 && fy < max_y_check {
                                    let kb = if fy == lm.cy + 1 && ((wx + wz) & 3) == 0 {
                                        BLOCK_AETHER_CRYSTAL
                                    } else {
                                        BLOCK_OBSIDIAN_GLASS
                                    };
                                    chunk.set(lx, fy as usize, lz, kb);
                                }
                            }
                            if w_along <= 12.0 && w_across <= 2.4 {
                                for wy in (lm.cy + 2)..=(lm.cy + 3) {
                                    if wy >= 4 && wy < max_y_check {
                                        let place = if coord_touches_lava_network(
                                            world_seed,
                                            world_ceiling,
                                            lava_basins,
                                            lava_rivers,
                                            lava_ribbons,
                                            wx,
                                            wy,
                                            wz,
                                            col_surf,
                                            sea_level,
                                            lava_table_y,
                                        ) {
                                            BLOCK_OBSIDIAN_GLASS
                                        } else {
                                            BLOCK_RIVER_WATER
                                        };
                                        chunk.set(lx, wy as usize, lz, place);
                                    }
                                }
                            } else {
                                for ry in (lm.cy + 2)..=(lm.cy + 3) {
                                    if ry >= 4 && ry < max_y_check {
                                        let rb = if ry == lm.cy + 3 && ((wx + wz) & 1) == 0 {
                                            BLOCK_AETHER_CRYSTAL
                                        } else {
                                            BLOCK_OBSIDIAN_GLASS
                                        };
                                        chunk.set(lx, ry as usize, lz, rb);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            DeepLandmarkKind::BuriedAetherRing => {
                let r_ring = lm.moon_r.max(8) as f32;
                let vault_rx = lm.rx as f32;
                let vault_rz = lm.rz as f32;
                let vault_h = lm.dome_h as f32;
                let floor_y = (lm.cy - lm.moon_r + 1).max(4);
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = (wz - lm.cz) as f32;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = (wx - lm.cx) as f32;
                        let r2 = (dx / vault_rx).powi(2) + (dz / vault_rz).powi(2);
                        if r2 > 1.0 {
                            continue;
                        }
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        // Seal a solid weathered vault floor so buried rings rest solidly.
                        for fy in (floor_y - 2).max(2)..=floor_y {
                            if fy < col_surf - 6 && fy < max_y_check {
                                let fb = if fy == floor_y && ((wx + wz) & 3) == 0 {
                                    BLOCK_BRASS_CASING
                                } else {
                                    BLOCK_VOLCANIC_BASALT
                                };
                                chunk.set(lx, fy as usize, lz, fb);
                            }
                        }
                        let ceil_y =
                            (floor_y as f32 + (1.0 - r2).max(0.0).sqrt() * vault_h).round() as i32;
                        for wy in (floor_y + 1)..=ceil_y {
                            if wy >= 4 && wy < col_surf - 6 && wy < max_y_check {
                                carve_open_vault_air_border_safe(
                                    chunk,
                                    lx,
                                    wy as usize,
                                    lz,
                                    wx,
                                    wz,
                                    col_surf,
                                    world_seed,
                                    world_ceiling,
                                    aquifer_y,
                                    lava_table_y,
                                    water_basins,
                                    water_rivers,
                                    water_ribbons,
                                    lava_basins,
                                    lava_rivers,
                                    lava_ribbons,
                                    oil_basins,
                                );
                            }
                        }
                    }
                }
                let gap = if ((lm.cx ^ lm.cz) & 1) == 0 {
                    Some((std::f32::consts::FRAC_PI_2, 0.30))
                } else {
                    None
                };
                crate::megastructures::stamp_beveled_ancient_ring(
                    world_seed,
                    chunk,
                    lm.cx,
                    lm.cy,
                    lm.cz,
                    r_ring,
                    1.45,
                    lm.angle,
                    0.32,
                    floor_y,
                    gap,
                    BLOCK_VOLCANIC_BASALT,
                    BLOCK_BRASS_CASING,
                    BLOCK_COPPER_COIL,
                    BLOCK_VOID_AETHER_CRYSTAL,
                    BLOCK_SOLAR_AETHER_CRYSTAL,
                    false,
                );
            }
            DeepLandmarkKind::CollapsedMetroVault => {
                let along_x = lm.rx >= lm.rz;
                let floor_y = lm.cy.max(5);
                let rx_f = lm.rx as f32;
                let rz_f = lm.rz as f32;
                let dome_h = lm.dome_h as f32;
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = wz - lm.cz;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = wx - lm.cx;
                        let (lon, lat, lon_max, lat_max) = if along_x {
                            (dx, dz, rx_f, rz_f)
                        } else {
                            (dz, dx, rz_f, rx_f)
                        };
                        let r_ell = (dx as f32 / rx_f).powi(2) + (dz as f32 / rz_f).powi(2);
                        if r_ell > 1.0
                            && (lon.abs() as f32 > lon_max - 1.0
                                || lat.abs() as f32 > lat_max - 1.0)
                        {
                            continue;
                        }
                        if r_ell > 1.0 {
                            continue;
                        }
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        if floor_y >= col_surf - 8 {
                            continue;
                        }
                        // Solid 3-block sealed ferrocrete subfloor so fluids never sit over caves.
                        for fy in (floor_y - 3).max(2)..=floor_y - 1 {
                            if fy < col_surf - 6 {
                                chunk.set(lx, fy as usize, lz, BLOCK_FERROCRETE);
                            }
                        }
                        let lat_frac = (lat.abs() as f32 / lat_max).clamp(0.0, 1.0);
                        let ceil_y = (floor_y as f32
                            + (1.0 - lat_frac * lat_frac).max(0.0).sqrt() * dome_h)
                            .round() as i32;
                        let ceil_cap = ceil_y.min(col_surf - 6).min(max_y_check);

                        // Recessed central transit trackbed (-2..=2) with glowing conduit rails.
                        if lat.abs() <= 2 {
                            let bed_y = (floor_y - 1).max(3);
                            let bed_b = if lat.abs() == 1 {
                                BLOCK_SURGE_CONDUIT
                            } else if lon.rem_euclid(3) == 0 {
                                BLOCK_PRECURSOR_ALLOY
                            } else {
                                BLOCK_FERROCRETE
                            };
                            chunk.set(lx, bed_y as usize, lz, bed_b);
                            carve_open_vault_air_border_safe(
                                chunk,
                                lx,
                                floor_y as usize,
                                lz,
                                wx,
                                wz,
                                col_surf,
                                world_seed,
                                world_ceiling,
                                aquifer_y,
                                lava_table_y,
                                water_basins,
                                water_rivers,
                                water_ribbons,
                                lava_basins,
                                lava_rivers,
                                lava_ribbons,
                                oil_basins,
                            );
                        } else {
                            let pf_b = if hash_3d(world_seed ^ 0x9E70_1001, wx, 0, wz) > 0.78 {
                                BLOCK_CAVERN_MOSS
                            } else {
                                BLOCK_PRECURSOR_PAVING
                            };
                            chunk.set(lx, floor_y as usize, lz, pf_b);
                        }

                        // Carve vaulted concourse air.
                        for wy in (floor_y + 1)..=ceil_cap {
                            carve_open_vault_air_border_safe(
                                chunk,
                                lx,
                                wy as usize,
                                lz,
                                wx,
                                wz,
                                col_surf,
                                world_seed,
                                world_ceiling,
                                aquifer_y,
                                lava_table_y,
                                water_basins,
                                water_rivers,
                                water_ribbons,
                                lava_basins,
                                lava_rivers,
                                lava_ribbons,
                                oil_basins,
                            );
                        }
                        // Periodic arched Precursor Alloy ribs along the vault roof.
                        if lon.rem_euclid(6) == 0 && ceil_cap > floor_y + 3 {
                            if lat.abs() as f32 >= lat_max - 2.0 {
                                for wy in (floor_y + 1)..ceil_cap {
                                    chunk.set(lx, wy as usize, lz, BLOCK_PRECURSOR_ALLOY);
                                }
                            }
                            chunk.set(lx, ceil_cap as usize, lz, BLOCK_PRECURSOR_ALLOY);
                        }
                        // Shattered control/ticket booth along one platform edge.
                        if (3..=7).contains(&lon) && (4..=6).contains(&lat) && ceil_cap > floor_y + 4 {
                            let edge = lon == 3 || lon == 7 || lat == 4 || lat == 6;
                            if edge {
                                for wy in (floor_y + 1)..=(floor_y + 3) {
                                    let is_glass = wy == floor_y + 2 && !(lon == 3 && lat == 4);
                                    let broken =
                                        hash_3d(world_seed ^ 0x9E70_2002, wx, wy, wz) > 0.62;
                                    if broken && is_glass {
                                        continue;
                                    }
                                    let bb = if is_glass {
                                        BLOCK_ARCOLOGY_GLASS
                                    } else if lon == 3 || lon == 7 {
                                        BLOCK_PRECURSOR_ALLOY
                                    } else {
                                        BLOCK_FERROCRETE
                                    };
                                    chunk.set(lx, wy as usize, lz, bb);
                                }
                            }
                            chunk.set(lx, (floor_y + 4) as usize, lz, BLOCK_FERROCRETE);
                        }
                        // Hanging glow vines from cracked ceiling.
                        if ceil_cap > floor_y + 5
                            && hash_3d(world_seed ^ 0x9E70_3003, wx, 0, wz) > 0.90
                        {
                            for dy in 0..=2_i32 {
                                let vy = ceil_cap - dy;
                                if vy > floor_y + 2 && chunk.get(lx, vy as usize, lz) == BLOCK_AIR {
                                    chunk.set(lx, vy as usize, lz, BLOCK_GLOW_VINE);
                                }
                            }
                        }
                    }
                }
            }
            DeepLandmarkKind::KinGenesisChamber => {
                let floor_y = lm.cy.max(5);
                let vr = lm.rx as f32;
                let dome_h = lm.dome_h as f32;
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let dz = wz - lm.cz;
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + (lx as i32);
                        let dx = wx - lm.cx;
                        let dist = (dx as f32).hypot(dz as f32);
                        if dist > vr {
                            continue;
                        }
                        let col_surf = surface_heights[lz][lx].min(max_y_check);
                        if floor_y >= col_surf - 8 {
                            continue;
                        }
                        for fy in (floor_y - 3).max(2)..=floor_y - 1 {
                            if fy < col_surf - 6 {
                                chunk.set(lx, fy as usize, lz, BLOCK_FERROCRETE);
                            }
                        }
                        let r_frac = (dist / vr).clamp(0.0, 1.0);
                        let ceil_y = (floor_y as f32
                            + (1.0 - r_frac * r_frac).max(0.0).sqrt() * dome_h)
                            .round() as i32;
                        let ceil_cap = ceil_y.min(col_surf - 6).min(max_y_check);

                        let floor_b = if (dist - 4.0).abs() < 0.65 || (dist - 9.0).abs() < 0.65 {
                            BLOCK_SURGE_CONDUIT
                        } else if hash_3d(world_seed ^ 0x6E1E_1001, wx, 0, wz) > 0.80 {
                            BLOCK_CAVERN_MOSS
                        } else if (dx + dz).rem_euclid(2) == 0 {
                            BLOCK_PRECURSOR_PAVING
                        } else {
                            BLOCK_FERROCRETE
                        };
                        chunk.set(lx, floor_y as usize, lz, floor_b);

                        for wy in (floor_y + 1)..=ceil_cap {
                            carve_open_vault_air_border_safe(
                                chunk,
                                lx,
                                wy as usize,
                                lz,
                                wx,
                                wz,
                                col_surf,
                                world_seed,
                                world_ceiling,
                                aquifer_y,
                                lava_table_y,
                                water_basins,
                                water_rivers,
                                water_ribbons,
                                lava_basins,
                                lava_rivers,
                                lava_ribbons,
                                oil_basins,
                            );
                        }
                        // Upper Precursor Alloy observation gantry ring.
                        let gantry_y = floor_y + 6;
                        if (8.5..=10.8).contains(&dist) && gantry_y < ceil_cap - 1 {
                            chunk.set(lx, gantry_y as usize, lz, BLOCK_PRECURSOR_ALLOY);
                        }
                        // Central vertical Surge Crystal Nexus.
                        if dx == 0 && dz == 0 {
                            for wy in (floor_y + 1)..=(floor_y + 8).min(ceil_cap) {
                                let nb = if wy == floor_y + 1 || wy == floor_y + 8 {
                                    BLOCK_SURGE_CONDUIT
                                } else if wy == floor_y + 4 || wy == floor_y + 5 {
                                    BLOCK_SOLAR_AETHER_CRYSTAL
                                } else {
                                    BLOCK_VOID_AETHER_CRYSTAL
                                };
                                chunk.set(lx, wy as usize, lz, nb);
                            }
                            if floor_y + 9 <= ceil_cap {
                                chunk.set(
                                    lx,
                                    (floor_y + 9) as usize,
                                    lz,
                                    BLOCK_AETHER_CRYSTAL_SPIRE,
                                );
                            }
                        }
                    }
                }
                // Six tall stasis pods around perimeter (3 intact glowing, 3 shattered & mossy).
                for pi in 0..6_i32 {
                    let ang = lm.angle + (pi as f32) * (std::f32::consts::TAU / 6.0);
                    let px = lm.cx + (ang.cos() * 10.0).round() as i32;
                    let pz = lm.cz + (ang.sin() * 10.0).round() as i32;
                    let intact = pi % 2 == 0;
                    for dy in -1..=1_i32 {
                        for dx in -1..=1_i32 {
                            let wx = px + dx;
                            let wz = pz + dy;
                            let lx = wx - base_wx;
                            let lz = wz - base_wz;
                            if !(0..CHUNK_SIZE_X as i32).contains(&lx)
                                || !(0..CHUNK_SIZE_Z as i32).contains(&lz)
                            {
                                continue;
                            }
                            let ux = lx as usize;
                            let uz = lz as usize;
                            let col_surf = surface_heights[uz][ux].min(max_y_check);
                            if floor_y + 5 >= col_surf - 6 {
                                continue;
                            }
                            let is_corner = dx.abs() == 1 && dy.abs() == 1;
                            if is_corner {
                                continue;
                            }
                            let is_center = dx == 0 && dy == 0;
                            if is_center {
                                chunk.set(ux, (floor_y + 1) as usize, uz, BLOCK_PRECURSOR_ALLOY);
                                if intact {
                                    let core = if pi == 0 {
                                        BLOCK_SOLAR_AETHER_CRYSTAL
                                    } else {
                                        BLOCK_AETHER_CRYSTAL
                                    };
                                    chunk.set(ux, (floor_y + 2) as usize, uz, core);
                                    chunk.set(ux, (floor_y + 3) as usize, uz, core);
                                } else if chunk.get(ux, (floor_y + 2) as usize, uz) == BLOCK_AIR
                                    && crate::world::is_block_collidable(chunk.get(
                                        ux,
                                        (floor_y + 1) as usize,
                                        uz,
                                    ))
                                {
                                    chunk.set(
                                        ux,
                                        (floor_y + 2) as usize,
                                        uz,
                                        BLOCK_WILDFLOWER_AETHER,
                                    );
                                }
                                chunk.set(ux, (floor_y + 4) as usize, uz, BLOCK_PRECURSOR_ALLOY);
                            } else {
                                chunk.set(ux, (floor_y + 1) as usize, uz, BLOCK_PRECURSOR_ALLOY);
                                if intact || dy < 0 {
                                    chunk.set(ux, (floor_y + 2) as usize, uz, BLOCK_ARCOLOGY_GLASS);
                                    if intact {
                                        chunk.set(
                                            ux,
                                            (floor_y + 3) as usize,
                                            uz,
                                            BLOCK_ARCOLOGY_GLASS,
                                        );
                                    }
                                } else {
                                    chunk.set(ux, (floor_y + 1) as usize, uz, BLOCK_CAVERN_MOSS);
                                }
                                chunk.set(ux, (floor_y + 4) as usize, uz, BLOCK_PRECURSOR_ALLOY);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Ensures generated chunks never leave reactive fluids uncooled (lava-water/ice/oil)
/// and never leave any fluid suspended over cave air.
pub(crate) fn sanitize_chunk_fluids(chunk: &mut VoxelChunk) {
    let fluid_sections: Vec<i32> = chunk
        .iter_sections()
        .filter_map(|(sy, sec)| {
            sec.contains_block_by(&crate::fluids::is_fluid_block)
                .then_some(sy)
        })
        .collect();
    if fluid_sections.is_empty() {
        return;
    }

    // Pass 1: Cool/ignite any in-chunk reactive contacts around molten lava.
    let mut reactive_edits: Vec<(usize, usize, usize, u16)> = Vec::new();
    for &sy in &fluid_sections {
        let Some(sec) = chunk.section(sy) else {
            continue;
        };
        if !sec.contains_block_by(&crate::world::is_lava_block) {
            continue;
        }
        let is_uniform = matches!(sec, ChunkSection::Uniform(_));
        let y0 = (sy as usize) * SECTION_SIZE_Y;
        for ry in 0..SECTION_SIZE_Y {
            let wy = y0 + ry;
            if wy == 0 || wy + 1 >= CHUNK_SIZE_Y {
                continue;
            }
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    if is_uniform
                        && ry > 0
                        && ry + 1 < SECTION_SIZE_Y
                        && lx > 0
                        && lx + 1 < CHUNK_SIZE_X
                        && lz > 0
                        && lz + 1 < CHUNK_SIZE_Z
                    {
                        continue;
                    }
                    let b = sec.get(lx, ry, lz);
                    if !crate::world::is_lava_block(b) {
                        continue;
                    }
                    let below_b = chunk.get(lx, wy - 1, lz);
                    if crate::world::is_water_block(below_b) || below_b == BLOCK_ICE {
                        reactive_edits.push((lx, wy - 1, lz, BLOCK_STORM_SLATE));
                    }
                    // Char/burn any adjacent crude oil pockets touching lava.
                    for (nx, ny, nz) in [
                        (lx as isize + 1, wy, lz as isize),
                        (lx as isize - 1, wy, lz as isize),
                        (lx as isize, wy, lz as isize + 1),
                        (lx as isize, wy, lz as isize - 1),
                        (lx as isize, wy + 1, lz as isize),
                        (lx as isize, wy - 1, lz as isize),
                    ] {
                        if nx >= 0
                            && nx < CHUNK_SIZE_X as isize
                            && nz >= 0
                            && nz < CHUNK_SIZE_Z as isize
                        {
                            let nb = chunk.get(nx as usize, ny, nz as usize);
                            if nb == BLOCK_CRUDE_OIL {
                                reactive_edits.push((
                                    nx as usize,
                                    ny,
                                    nz as usize,
                                    BLOCK_MAGMA_CRUST,
                                ));
                            } else if crate::world::is_flow_crude_oil_block(nb)
                                || matches!(nb, crate::BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT)
                            {
                                reactive_edits.push((nx as usize, ny, nz as usize, BLOCK_AIR));
                            }
                        }
                    }
                    let is_water_or_ice =
                        |id: u16| crate::world::is_water_block(id) || id == BLOCK_ICE;
                    let mut touches_water = is_water_or_ice(chunk.get(lx, wy + 1, lz));
                    if !touches_water && lx > 0 {
                        touches_water = is_water_or_ice(chunk.get(lx - 1, wy, lz));
                    }
                    if !touches_water && lx + 1 < CHUNK_SIZE_X {
                        touches_water = is_water_or_ice(chunk.get(lx + 1, wy, lz));
                    }
                    if !touches_water && lz > 0 {
                        touches_water = is_water_or_ice(chunk.get(lx, wy, lz - 1));
                    }
                    if !touches_water && lz + 1 < CHUNK_SIZE_Z {
                        touches_water = is_water_or_ice(chunk.get(lx, wy, lz + 1));
                    }
                    if touches_water {
                        let cooled = if b == BLOCK_LAVA {
                            BLOCK_OBSIDIAN_GLASS
                        } else {
                            BLOCK_VOLCANIC_BASALT
                        };
                        reactive_edits.push((lx, wy, lz, cooled));
                    }
                }
            }
        }
    }
    for (lx, wy, lz, bid) in reactive_edits {
        chunk.set(lx, wy, lz, bid);
    }

    // Pass 2: Seal any remaining fluid cell whose block directly beneath it is open air.
    let mut support_edits: Vec<(usize, usize, usize, u16)> = Vec::new();
    for &sy in &fluid_sections {
        let Some(sec) = chunk.section(sy) else {
            continue;
        };
        let is_uniform = matches!(sec, ChunkSection::Uniform(_));
        let y0 = (sy as usize) * SECTION_SIZE_Y;
        let ry_limit = if is_uniform { 1 } else { SECTION_SIZE_Y };
        for ry in 0..ry_limit {
            let wy = y0 + ry;
            if wy <= 1 || wy >= CHUNK_SIZE_Y {
                continue;
            }
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    let b = sec.get(lx, ry, lz);
                    let Some(def) = crate::fluids::fluid_def_of_block(b) else {
                        continue;
                    };
                    if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                        support_edits.push((lx, wy - 1, lz, def.worldgen_seal_block));
                    }
                }
            }
        }
    }
    for (lx, wy, lz, bid) in support_edits {
        chunk.set(lx, wy, lz, bid);
    }
}

/// Selects biome-specific decoration blocks for a single carved air cell bordering floor and/or ceiling rock.
///
/// Returns `(floor_rep, here_rep, ceil_rep, hang_block, hang_len, rise_block)` where:
/// - `floor_rep` replaces the solid `BLOCK_STORM_SLATE` directly beneath the air cell.
/// - `here_rep` replaces the air cell itself (flora, crystals, stalactite base, hanging vine root).
/// - `ceil_rep` replaces the solid `BLOCK_STORM_SLATE` directly above the air cell.
/// - `hang_block` / `hang_len` queue `1..=hang_len` downward air-cell placements (vines/stalactites).
/// - `rise_block` queues a 1-block upward spire/stalagmite placement into `extra_placements`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn choose_cave_decoration(
    biome: CaveBiome,
    has_floor: bool,
    has_ceil: bool,
    wy: i32,
    aquifer_y: i32,
    deep_cave: bool,
    roll: f32,
    roll2: f32,
) -> (
    Option<u16>,
    Option<u16>,
    Option<u16>,
    Option<u16>,
    u8,
    Option<u16>,
) {
    let mut floor_rep = None;
    let mut here_rep = None;
    let mut ceil_rep = None;
    let mut hang_block = None;
    let mut hang_len = 0u8;
    let mut rise_block = None;

    match biome {
        CaveBiome::StormSlateCavern => {
            if has_floor {
                if wy <= aquifer_y + 4 && roll > 0.62 {
                    floor_rep = Some(BLOCK_RIVER_GRAVEL);
                } else if roll > 0.86 {
                    floor_rep = Some(BLOCK_CAVERN_MOSS);
                    if roll > 0.955 {
                        here_rep = Some(BLOCK_GLOW_MUSHROOM);
                    }
                } else if roll < 0.012 && deep_cave {
                    here_rep = Some(BLOCK_AETHER_CRYSTAL);
                }
            } else if has_ceil && roll > 0.988 && deep_cave {
                here_rep = Some(BLOCK_AETHER_CRYSTAL);
            }
        }
        CaveBiome::LushMossGrotto => {
            if has_floor {
                if roll > 0.24 {
                    floor_rep = Some(if roll2 > 0.22 {
                        BLOCK_CAVERN_MOSS
                    } else {
                        BLOCK_RICH_LOAM
                    });
                    if roll2 > 0.88 {
                        here_rep = Some(BLOCK_GLOW_MUSHROOM);
                    } else if roll2 > 0.78 {
                        here_rep = Some(BLOCK_FOREST_FERN);
                    } else if roll2 > 0.70 {
                        here_rep = Some(BLOCK_TALL_GRASS);
                    } else if roll2 > 0.65 {
                        here_rep = Some(BLOCK_WILDFLOWER_AETHER);
                    } else if roll2 > 0.61 {
                        here_rep = Some(BLOCK_WILD_SHRUB);
                    }
                } else if wy <= aquifer_y + 6 {
                    floor_rep = Some(BLOCK_RIVER_GRAVEL);
                }
            }
            if has_ceil {
                if roll > 0.42 {
                    ceil_rep = Some(BLOCK_CAVERN_MOSS);
                }
                if here_rep.is_none() && roll > 0.84 {
                    let hang = if roll2 > 0.78 {
                        BLOCK_SKY_BLOSSOM_VINE
                    } else if roll2 < 0.22 {
                        BLOCK_DRIFT_ROOT
                    } else {
                        BLOCK_GLOW_VINE
                    };
                    here_rep = Some(hang);
                    hang_block = Some(hang);
                    hang_len = if roll2 > 0.72 {
                        3
                    } else if roll2 > 0.40 {
                        2
                    } else {
                        1
                    };
                }
            }
        }
        CaveBiome::DripstoneKarst => {
            if has_floor {
                if roll > 0.16 {
                    floor_rep = Some(if roll < 0.195 && roll2 > 0.75 {
                        BLOCK_COPPER_ORE
                    } else {
                        BLOCK_DRIPSTONE
                    });
                    if roll > 0.87 {
                        here_rep = Some(BLOCK_STALACTITE);
                        if roll2 > 0.72 {
                            rise_block = Some(BLOCK_STALACTITE);
                        }
                    }
                } else if wy <= aquifer_y + 4 {
                    floor_rep = Some(BLOCK_RIVER_GRAVEL);
                }
            }
            if has_ceil {
                if roll > 0.18 {
                    ceil_rep = Some(BLOCK_DRIPSTONE);
                }
                if here_rep.is_none() && roll > 0.85 {
                    here_rep = Some(BLOCK_STALACTITE);
                    if roll2 > 0.50 {
                        hang_block = Some(BLOCK_STALACTITE);
                        hang_len = if roll2 > 0.82 {
                            3
                        } else if roll2 > 0.62 {
                            2
                        } else {
                            1
                        };
                    }
                }
            }
        }
        CaveBiome::RootboundHollow => {
            if has_floor
                && roll > 0.20 {
                    floor_rep = Some(if roll2 > 0.35 {
                        BLOCK_RICH_LOAM
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                    if roll > 0.88 {
                        here_rep = Some(BLOCK_RED_TOADSTOOL);
                    } else if roll > 0.79 {
                        here_rep = Some(BLOCK_FOREST_FERN);
                    } else if roll > 0.74 {
                        here_rep = Some(BLOCK_WILD_SHRUB);
                    }
                }
            if has_ceil {
                if roll > 0.35 {
                    ceil_rep = Some(if roll2 > 0.55 {
                        BLOCK_TIMBER_LOG
                    } else {
                        BLOCK_RICH_LOAM
                    });
                }
                if here_rep.is_none() && roll > 0.84 {
                    if roll2 > 0.35 {
                        here_rep = Some(BLOCK_DRIFT_ROOT);
                        hang_block = Some(BLOCK_DRIFT_ROOT);
                        hang_len = if roll2 > 0.72 { 3 } else { 2 };
                    } else {
                        here_rep = Some(BLOCK_GLOW_VINE);
                        hang_block = Some(BLOCK_GLOW_VINE);
                        hang_len = 1;
                    }
                }
            }
        }
        CaveBiome::FloodedLimestoneVault => {
            if has_floor
                && roll > 0.16 {
                    floor_rep = Some(if roll2 > 0.45 {
                        BLOCK_DRIPSTONE
                    } else {
                        BLOCK_RIVER_GRAVEL
                    });
                    if roll > 0.88 {
                        here_rep = Some(BLOCK_STORM_REED);
                    } else if roll < 0.24 {
                        here_rep = Some(BLOCK_STALACTITE);
                    }
                }
            if has_ceil {
                if roll > 0.24 {
                    ceil_rep = Some(if roll2 > 0.35 {
                        BLOCK_DRIPSTONE
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                }
                if here_rep.is_none() && roll > 0.87 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::AmberFossilCavern => {
            if has_floor
                && roll > 0.14 {
                    floor_rep = Some(if roll > 0.78 {
                        BLOCK_AMBER_RESIN
                    } else if roll2 > 0.40 {
                        BLOCK_DRIPSTONE
                    } else {
                        BLOCK_RICH_LOAM
                    });
                }
            if has_ceil {
                if roll > 0.22 {
                    ceil_rep = Some(if roll > 0.82 {
                        BLOCK_AMBER_RESIN
                    } else {
                        BLOCK_DRIPSTONE
                    });
                }
                if here_rep.is_none() && roll > 0.92 {
                    here_rep = Some(BLOCK_AMBER_RESIN);
                }
            }
        }
        CaveBiome::FungalHollow => {
            if has_floor
                && roll > 0.14 {
                    floor_rep = Some(if roll2 > 0.28 {
                        BLOCK_MYCELIUM_TURF
                    } else {
                        BLOCK_MUD_PEAT
                    });
                    if roll > 0.80 {
                        here_rep = Some(if roll2 > 0.36 {
                            BLOCK_GLOW_MUSHROOM
                        } else {
                            BLOCK_RED_TOADSTOOL
                        });
                    }
                }
            if has_ceil {
                if roll > 0.72 {
                    ceil_rep = Some(BLOCK_CAVERN_MOSS);
                }
                if here_rep.is_none() && roll > 0.93 {
                    here_rep = Some(BLOCK_GLOW_VINE);
                    hang_block = Some(BLOCK_GLOW_VINE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::LuminaSporeGarden => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(if roll2 > 0.45 {
                        BLOCK_MYCELIUM_TURF
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                    if roll > 0.74 {
                        here_rep = Some(if roll2 > 0.30 {
                            BLOCK_GLOW_MUSHROOM
                        } else {
                            BLOCK_WILDFLOWER_AETHER
                        });
                    }
                }
            if has_ceil {
                if roll > 0.38 {
                    ceil_rep = Some(BLOCK_CAVERN_MOSS);
                }
                if here_rep.is_none() && roll > 0.80 {
                    here_rep = Some(BLOCK_GLOW_VINE);
                    hang_block = Some(BLOCK_GLOW_VINE);
                    hang_len = if roll2 > 0.70 {
                        3
                    } else if roll2 > 0.42 {
                        2
                    } else {
                        1
                    };
                }
            }
        }
        CaveBiome::PeatBogCavern => {
            if has_floor
                && roll > 0.12 {
                    floor_rep = Some(if roll2 > 0.90 {
                        BLOCK_TAR_SHALE
                    } else if roll2 > 0.30 {
                        BLOCK_MUD_PEAT
                    } else {
                        BLOCK_RIVER_GRAVEL
                    });
                    if roll > 0.84 {
                        here_rep = Some(if roll2 > 0.65 {
                            BLOCK_STORM_REED
                        } else if roll2 > 0.35 {
                            BLOCK_FOREST_FERN
                        } else {
                            BLOCK_RED_TOADSTOOL
                        });
                    }
                }
            if has_ceil && roll > 0.52 {
                ceil_rep = Some(BLOCK_CAVERN_MOSS);
            }
        }
        CaveBiome::SunkenCoralGrotto => {
            if has_floor
                && roll > 0.12 {
                    floor_rep = Some(if roll2 > 0.45 {
                        BLOCK_DESERT_SAND
                    } else if roll2 > 0.18 {
                        BLOCK_RIVER_GRAVEL
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                    if roll > 0.76 {
                        here_rep = Some(BLOCK_GLOW_LICHEN);
                    } else if roll < 0.16 && deep_cave {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL);
                    }
                }
            if has_ceil {
                if roll > 0.45 {
                    ceil_rep = Some(BLOCK_CAVERN_MOSS);
                }
                if here_rep.is_none() && roll > 0.88 {
                    here_rep = Some(BLOCK_GLOW_VINE);
                    hang_block = Some(BLOCK_GLOW_VINE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::SandstoneCatacomb => {
            if has_floor
                && roll > 0.12 {
                    floor_rep = Some(if roll2 > 0.30 {
                        BLOCK_SANDSTONE_CARVED
                    } else if roll2 > 0.06 {
                        BLOCK_DESERT_SAND
                    } else {
                        BLOCK_GOLD_ORE
                    });
                    if roll > 0.90 {
                        here_rep = Some(if roll2 > 0.5 {
                            BLOCK_STALACTITE
                        } else {
                            BLOCK_DESERT_SAGE
                        });
                    }
                }
            if has_ceil {
                if roll > 0.18 {
                    ceil_rep = Some(BLOCK_SANDSTONE_CARVED);
                }
                if here_rep.is_none() && roll > 0.89 {
                    here_rep = Some(BLOCK_STALACTITE);
                }
            }
        }
        CaveBiome::RedMesaCanyon => {
            if has_floor
                && roll > 0.12 {
                    floor_rep = Some(if roll2 > 0.45 {
                        BLOCK_RED_SAND
                    } else if roll2 > 0.12 {
                        BLOCK_SANDSTONE_CARVED
                    } else {
                        BLOCK_COPPER_ORE
                    });
                    if roll > 0.91 {
                        here_rep = Some(BLOCK_PRICKLY_PEAR);
                    }
                }
            if has_ceil && roll > 0.20 {
                ceil_rep = Some(if roll2 > 0.5 {
                    BLOCK_SANDSTONE_CARVED
                } else {
                    BLOCK_DRIPSTONE
                });
            }
        }
        CaveBiome::HaliteSaltCavern => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(BLOCK_SALT_CRYSTAL);
                    if roll > 0.88 {
                        here_rep = Some(BLOCK_STALACTITE);
                    }
                }
            if has_ceil {
                if roll > 0.14 {
                    ceil_rep = Some(BLOCK_SALT_CRYSTAL);
                }
                if here_rep.is_none() && roll > 0.86 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::CopperVeinedMine => {
            if has_floor
                && roll > 0.22 {
                    floor_rep = Some(if roll > 0.84 {
                        BLOCK_COPPER_ORE
                    } else if roll > 0.78 {
                        BLOCK_TIN_ORE
                    } else if roll > 0.72 {
                        BLOCK_ZINC_ORE
                    } else if roll > 0.67 {
                        BLOCK_IRON_ORE
                    } else if roll > 0.63 {
                        BLOCK_LEAD_ORE
                    } else if roll > 0.59 {
                        BLOCK_ALUMINUM_ORE
                    } else if roll > 0.56 {
                        BLOCK_SILVER_ORE
                    } else {
                        BLOCK_DRIPSTONE
                    });
                }
            if has_ceil && roll > 0.68 {
                ceil_rep = Some(if roll2 > 0.65 {
                    BLOCK_COPPER_ORE
                } else if roll2 > 0.35 {
                    BLOCK_TIN_ORE
                } else {
                    BLOCK_ZINC_ORE
                });
            }
        }
        CaveBiome::QuartzChalkGrotto => {
            if has_floor
                && roll > 0.15 {
                    floor_rep = Some(if roll2 > 0.55 {
                        BLOCK_SALT_CRYSTAL
                    } else if roll2 > 0.25 {
                        BLOCK_RIVER_GRAVEL
                    } else {
                        BLOCK_DRIPSTONE
                    });
                    if roll > 0.90 {
                        here_rep = Some(BLOCK_STALACTITE);
                    }
                }
            if has_ceil {
                if roll > 0.25 {
                    ceil_rep = Some(BLOCK_SALT_CRYSTAL);
                }
                if here_rep.is_none() && roll > 0.88 {
                    here_rep = Some(BLOCK_STALACTITE);
                }
            }
        }
        CaveBiome::GlacialIceCave => {
            if has_floor {
                if roll > 0.14 {
                    if roll2 > 0.42 {
                        floor_rep = Some(BLOCK_ICE);
                    } else if roll2 > 0.16 {
                        floor_rep = Some(BLOCK_PERMAFROST_TURF);
                    } else {
                        floor_rep = Some(BLOCK_PERMAFROST_TURF);
                        here_rep = Some(BLOCK_SNOW_DRIFT);
                    }
                }
                if here_rep.is_none() && roll > 0.92 {
                    here_rep = Some(BLOCK_STALACTITE);
                }
            }
            if has_ceil {
                if roll > 0.25 {
                    ceil_rep = Some(BLOCK_ICE);
                }
                if here_rep.is_none() && roll > 0.88 {
                    here_rep = Some(BLOCK_ICE);
                    if roll2 > 0.72 {
                        hang_block = Some(BLOCK_STALACTITE);
                        hang_len = 1;
                    }
                }
            }
        }
        CaveBiome::PermafrostCrypt => {
            if has_floor
                && roll > 0.16 {
                    floor_rep = Some(if roll2 > 0.35 {
                        BLOCK_PERMAFROST_TURF
                    } else {
                        BLOCK_ICE
                    });
                    if roll > 0.91 {
                        here_rep = Some(BLOCK_FROST_BERRY_BUSH);
                    }
                }
            if has_ceil && roll > 0.58 {
                ceil_rep = Some(BLOCK_ICE);
            }
        }
        CaveBiome::CrystalFrostVault => {
            if has_floor {
                if roll > 0.12 {
                    floor_rep = Some(if roll2 > 0.92 {
                        BLOCK_AETHERIUM_ORE
                    } else if roll2 > 0.30 {
                        BLOCK_ICE
                    } else {
                        BLOCK_PERMAFROST_TURF
                    });
                }
                if roll > 0.84 {
                    here_rep = Some(BLOCK_AETHER_CRYSTAL);
                }
            }
            if has_ceil {
                if roll > 0.20 {
                    ceil_rep = Some(BLOCK_ICE);
                }
                if here_rep.is_none() && roll > 0.86 {
                    here_rep = Some(BLOCK_AETHER_CRYSTAL);
                }
            }
        }
        CaveBiome::MagmaVent => {
            if has_floor {
                if roll > 0.78 {
                    floor_rep = Some(BLOCK_MAGMA_CRUST);
                } else if roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.96 {
                        BLOCK_GOLD_ORE
                    } else if roll2 > 0.92 {
                        BLOCK_COAL_SEAM
                    } else if roll2 > 0.80 {
                        BLOCK_TAR_SHALE
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                }
            }
            if has_ceil
                && roll > 0.16 {
                    ceil_rep = Some(if roll > 0.90 {
                        BLOCK_MAGMA_CRUST
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                }
        }
        CaveBiome::SulfurFumarole => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(if roll > 0.56 {
                        BLOCK_SULFUR_CRUST
                    } else if roll > 0.44 {
                        BLOCK_MAGMA_CRUST
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                }
            if has_ceil && roll > 0.22 {
                ceil_rep = Some(if roll > 0.70 {
                    BLOCK_SULFUR_CRUST
                } else {
                    BLOCK_VOLCANIC_BASALT
                });
            }
        }
        CaveBiome::ObsidianAbyss => {
            if has_floor {
                if roll > 0.86 {
                    floor_rep = Some(BLOCK_MAGMA_CRUST);
                } else if roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.94 {
                        BLOCK_AETHERIUM_ORE
                    } else if roll2 > 0.35 {
                        BLOCK_OBSIDIAN_GLASS
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                }
            }
            if has_ceil && roll > 0.14 {
                ceil_rep = Some(if roll2 > 0.40 {
                    BLOCK_OBSIDIAN_GLASS
                } else {
                    BLOCK_VOLCANIC_BASALT
                });
            }
        }
        CaveBiome::BasaltColumnHall => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(if roll2 > 0.93 {
                        BLOCK_COAL_SEAM
                    } else if roll2 > 0.87 {
                        BLOCK_IRON_ORE
                    } else if roll2 > 0.22 {
                        BLOCK_VOLCANIC_BASALT
                    } else {
                        BLOCK_OBSIDIAN_GLASS
                    });
                    if roll > 0.87 {
                        here_rep = Some(BLOCK_STALACTITE);
                        if roll2 > 0.72 {
                            rise_block = Some(BLOCK_STALACTITE);
                        }
                    }
                }
            if has_ceil {
                if roll > 0.14 {
                    ceil_rep = Some(BLOCK_VOLCANIC_BASALT);
                }
                if here_rep.is_none() && roll > 0.86 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::CrystalGeode => {
            if has_floor {
                if roll > 0.18 {
                    floor_rep = Some(if roll2 > 0.93 {
                        BLOCK_AETHERIUM_ORE
                    } else if roll2 > 0.45 {
                        BLOCK_VOLCANIC_BASALT
                    } else {
                        BLOCK_OBSIDIAN_GLASS
                    });
                }
                if roll > 0.84 {
                    if roll2 > 0.72 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                        if roll2 > 0.88 {
                            rise_block = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                        }
                    } else if roll2 > 0.44 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL_CLUSTER);
                    } else if roll2 > 0.22 {
                        here_rep = Some(BLOCK_VOID_AETHER_CRYSTAL);
                    } else {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL);
                    }
                }
            }
            if has_ceil {
                if roll > 0.24 {
                    ceil_rep = Some(if roll2 > 0.94 {
                        BLOCK_AETHERIUM_ORE
                    } else if roll2 > 0.84 {
                        BLOCK_VOID_AETHER_CRYSTAL
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                }
                if here_rep.is_none() && roll > 0.86 {
                    if roll2 > 0.62 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                        hang_block = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                        hang_len = if roll2 > 0.82 { 3 } else { 2 };
                    } else if roll2 > 0.34 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL_CLUSTER);
                    } else {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL);
                    }
                }
            }
        }
        CaveBiome::AetherRiftSanctum => {
            if has_floor {
                if roll > 0.10 {
                    floor_rep = Some(if roll2 > 0.91 {
                        BLOCK_AETHERIUM_ORE
                    } else if roll2 > 0.45 {
                        BLOCK_OBSIDIAN_GLASS
                    } else {
                        BLOCK_MYCELIUM_TURF
                    });
                }
                if roll > 0.82 {
                    here_rep = Some(if roll2 > 0.78 {
                        BLOCK_VOID_AETHER_CRYSTAL
                    } else if roll2 > 0.60 {
                        BLOCK_AETHER_CRYSTAL_SPIRE
                    } else if roll2 > 0.42 {
                        BLOCK_AETHER_CRYSTAL_CLUSTER
                    } else if roll2 > 0.26 {
                        BLOCK_AETHER_CRYSTAL
                    } else {
                        BLOCK_GLOW_LICHEN
                    });
                    if here_rep == Some(BLOCK_AETHER_CRYSTAL_SPIRE) && roll2 > 0.68 {
                        rise_block = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                    }
                }
            }
            if has_ceil {
                if roll > 0.18 {
                    ceil_rep = Some(BLOCK_OBSIDIAN_GLASS);
                }
                if here_rep.is_none() && roll > 0.82 {
                    if roll2 > 0.76 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                        hang_block = Some(BLOCK_AETHER_CRYSTAL_SPIRE);
                        hang_len = 2;
                    } else if roll2 > 0.55 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL);
                    } else if roll2 > 0.25 {
                        here_rep = Some(BLOCK_SKY_BLOSSOM_VINE);
                        hang_block = Some(BLOCK_SKY_BLOSSOM_VINE);
                        hang_len = if roll2 > 0.40 { 3 } else { 2 };
                    } else {
                        here_rep = Some(BLOCK_GLOW_VINE);
                        hang_block = Some(BLOCK_GLOW_VINE);
                        hang_len = 2;
                    }
                }
            }
        }
        CaveBiome::PetrifiedRootVault => {
            if has_floor
                && roll > 0.12 {
                    floor_rep = Some(if roll2 > 0.82 {
                        BLOCK_AMBER_RESIN
                    } else if roll2 > 0.45 {
                        BLOCK_RICH_LOAM
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                    if roll > 0.84 {
                        here_rep = Some(if roll2 > 0.55 {
                            BLOCK_FOREST_FERN
                        } else if roll2 > 0.28 {
                            BLOCK_RED_TOADSTOOL
                        } else {
                            BLOCK_WILD_SHRUB
                        });
                    }
                }
            if has_ceil {
                if roll > 0.24 {
                    ceil_rep = Some(if roll2 > 0.45 {
                        BLOCK_REDWOOD_LOG
                    } else {
                        BLOCK_TIMBER_LOG
                    });
                }
                if here_rep.is_none() && roll > 0.80 {
                    if roll2 > 0.40 {
                        here_rep = Some(BLOCK_DRIFT_ROOT);
                        hang_block = Some(BLOCK_DRIFT_ROOT);
                        hang_len = if roll2 > 0.72 { 3 } else { 2 };
                    } else {
                        here_rep = Some(BLOCK_GLOW_VINE);
                        hang_block = Some(BLOCK_GLOW_VINE);
                        hang_len = if roll2 > 0.22 { 2 } else { 1 };
                    }
                }
            }
        }
        CaveBiome::GildedPyriteSeam => {
            if has_floor
                && roll > 0.14 {
                    floor_rep = Some(if roll > 0.86 {
                        BLOCK_GOLD_ORE
                    } else if roll > 0.78 {
                        BLOCK_SILVER_ORE
                    } else if roll > 0.70 {
                        BLOCK_COPPER_ORE
                    } else if roll > 0.64 {
                        BLOCK_ZINC_ORE
                    } else if roll2 > 0.45 {
                        BLOCK_SANDSTONE_CARVED
                    } else {
                        BLOCK_DRIPSTONE
                    });
                    if roll > 0.90 {
                        here_rep = Some(BLOCK_STALACTITE);
                    }
                }
            if has_ceil {
                if roll > 0.24 {
                    ceil_rep = Some(if roll2 > 0.84 {
                        BLOCK_GOLD_ORE
                    } else if roll2 > 0.68 {
                        BLOCK_COPPER_ORE
                    } else {
                        BLOCK_DRIPSTONE
                    });
                }
                if here_rep.is_none() && roll > 0.88 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = if roll2 > 0.65 { 2 } else { 1 };
                }
            }
        }
        CaveBiome::GeothermalTerrace => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(if roll2 > 0.72 {
                        BLOCK_SALT_CRYSTAL
                    } else if roll2 > 0.50 {
                        BLOCK_DRIPSTONE
                    } else if roll2 > 0.32 {
                        BLOCK_SULFUR_CRUST
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                    if roll > 0.82 {
                        here_rep = Some(BLOCK_GLOW_LICHEN);
                    }
                }
            if has_ceil && roll > 0.24 {
                ceil_rep = Some(if roll2 > 0.58 {
                    BLOCK_SALT_CRYSTAL
                } else if roll2 > 0.25 {
                    BLOCK_DRIPSTONE
                } else {
                    BLOCK_SULFUR_CRUST
                });
            }
        }
        CaveBiome::SunkenClockworkCistern => {
            if has_floor {
                if roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.94 {
                        BLOCK_BRASS_CASING
                    } else if roll2 > 0.89 {
                        BLOCK_COPPER_COIL
                    } else if roll2 > 0.52 {
                        BLOCK_SANDSTONE_CARVED
                    } else if roll2 > 0.24 {
                        BLOCK_DRIPSTONE
                    } else {
                        BLOCK_STORM_SLATE
                    });
                }
                if roll > 0.90 {
                    here_rep = Some(if roll2 > 0.66 {
                        BLOCK_SOLAR_AETHER_CRYSTAL
                    } else if roll2 > 0.36 {
                        BLOCK_AETHER_CRYSTAL_CLUSTER
                    } else {
                        BLOCK_AETHER_CRYSTAL
                    });
                }
            }
            if has_ceil {
                if roll > 0.20 {
                    ceil_rep = Some(if roll2 > 0.94 {
                        BLOCK_BRASS_CASING
                    } else if roll2 > 0.45 {
                        BLOCK_SANDSTONE_CARVED
                    } else {
                        BLOCK_DRIPSTONE
                    });
                }
                if here_rep.is_none() && roll > 0.88 {
                    here_rep = Some(if roll2 > 0.55 {
                        BLOCK_AETHER_CRYSTAL_SPIRE
                    } else {
                        BLOCK_SOLAR_AETHER_CRYSTAL
                    });
                }
            }
        }
        CaveBiome::BitumenTarHollow => {
            if has_floor
                && roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.92 {
                        BLOCK_AMBER_RESIN
                    } else if roll2 > 0.78 {
                        BLOCK_COAL_SEAM
                    } else if roll2 > 0.36 {
                        BLOCK_TAR_SHALE
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                    if roll > 0.90 {
                        here_rep = Some(BLOCK_STALACTITE);
                    }
                }
            if has_ceil && roll > 0.16 {
                ceil_rep = Some(if roll2 > 0.45 {
                    BLOCK_TAR_SHALE
                } else {
                    BLOCK_VOLCANIC_BASALT
                });
            }
        }
        CaveBiome::BioluminescentCanopy => {
            if has_floor
                && roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.45 {
                        BLOCK_CAVERN_MOSS
                    } else {
                        BLOCK_MYCELIUM_TURF
                    });
                    if roll > 0.72 {
                        here_rep = Some(if roll2 > 0.72 {
                            BLOCK_BAMBOO
                        } else if roll2 > 0.46 {
                            BLOCK_GLOW_MUSHROOM
                        } else if roll2 > 0.24 {
                            BLOCK_GLOW_LICHEN
                        } else {
                            BLOCK_WILDFLOWER_AETHER
                        });
                    }
                }
            if has_ceil {
                if roll > 0.22 {
                    ceil_rep = Some(BLOCK_CAVERN_MOSS);
                }
                if here_rep.is_none() && roll > 0.72 {
                    let hang = if roll2 > 0.52 {
                        BLOCK_SKY_BLOSSOM_VINE
                    } else {
                        BLOCK_GLOW_VINE
                    };
                    here_rep = Some(hang);
                    hang_block = Some(hang);
                    hang_len = if roll2 > 0.75 {
                        4
                    } else if roll2 > 0.45 {
                        3
                    } else {
                        2
                    };
                }
            }
        }
        CaveBiome::AetherRootUndercroft => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(if roll2 > 0.62 {
                        BLOCK_CAVERN_MOSS
                    } else if roll2 > 0.32 {
                        BLOCK_LAVENDER_TURF
                    } else {
                        BLOCK_RICH_LOAM
                    });
                    if roll > 0.80 {
                        here_rep = Some(if roll2 > 0.50 {
                            BLOCK_WILDFLOWER_AETHER
                        } else {
                            BLOCK_GLOW_MUSHROOM
                        });
                    }
                }
            if has_ceil {
                if roll > 0.18 {
                    ceil_rep = Some(if roll2 > 0.42 {
                        BLOCK_REDWOOD_LOG
                    } else {
                        BLOCK_CAVERN_MOSS
                    });
                }
                if here_rep.is_none() && roll > 0.72 {
                    let hang = if roll2 > 0.45 {
                        BLOCK_DRIFT_ROOT
                    } else {
                        BLOCK_SKY_BLOSSOM_VINE
                    };
                    here_rep = Some(hang);
                    hang_block = Some(hang);
                    hang_len = if roll2 > 0.76 {
                        4
                    } else if roll2 > 0.42 {
                        3
                    } else {
                        2
                    };
                }
            }
        }
        CaveBiome::PrismSaltMirrorVault => {
            if has_floor
                && roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.36 {
                        BLOCK_SALT_CRYSTAL
                    } else {
                        BLOCK_AETHER_GLASS
                    });
                    if roll > 0.84 {
                        here_rep = Some(BLOCK_AETHER_CRYSTAL);
                    }
                }
            if has_ceil {
                if roll > 0.12 {
                    ceil_rep = Some(BLOCK_SALT_CRYSTAL);
                }
                if here_rep.is_none() && roll > 0.84 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = if roll2 > 0.65 { 2 } else { 1 };
                }
            }
        }
        CaveBiome::FulguriteGlassRift => {
            if has_floor
                && roll > 0.08 {
                    floor_rep = Some(if roll2 > 0.58 {
                        BLOCK_OBSIDIAN_GLASS
                    } else if roll2 > 0.30 {
                        BLOCK_AMBER_RESIN
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                    if roll > 0.82 {
                        here_rep = Some(if roll2 > 0.52 {
                            BLOCK_AETHER_GLASS
                        } else {
                            BLOCK_STALACTITE
                        });
                        if here_rep == Some(BLOCK_STALACTITE) && roll2 > 0.72 {
                            rise_block = Some(BLOCK_STALACTITE);
                        }
                    }
                }
            if has_ceil {
                if roll > 0.14 {
                    ceil_rep = Some(if roll2 > 0.38 {
                        BLOCK_OBSIDIAN_GLASS
                    } else {
                        BLOCK_AMBER_RESIN
                    });
                }
                if here_rep.is_none() && roll > 0.84 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::BrassVeinFoundryCavern => {
            if has_floor
                && roll > 0.10 {
                    floor_rep = Some(if roll > 0.86 {
                        BLOCK_COPPER_ORE
                    } else if roll > 0.78 {
                        BLOCK_ZINC_ORE
                    } else if roll > 0.70 {
                        BLOCK_TIN_ORE
                    } else if roll > 0.62 {
                        BLOCK_AMBER_RESIN
                    } else if roll2 > 0.42 {
                        BLOCK_VOLCANIC_BASALT
                    } else {
                        BLOCK_DRIPSTONE
                    });
                    if roll > 0.90 {
                        here_rep = Some(BLOCK_STALACTITE);
                    }
                }
            if has_ceil {
                if roll > 0.18 {
                    ceil_rep = Some(if roll2 > 0.78 {
                        BLOCK_COPPER_ORE
                    } else if roll2 > 0.62 {
                        BLOCK_ZINC_ORE
                    } else {
                        BLOCK_VOLCANIC_BASALT
                    });
                }
                if here_rep.is_none() && roll > 0.86 {
                    here_rep = Some(BLOCK_STALACTITE);
                    hang_block = Some(BLOCK_STALACTITE);
                    hang_len = 1;
                }
            }
        }
        CaveBiome::BuriedTransitConcourse => {
            if has_floor && roll > 0.08 {
                floor_rep = Some(if roll > 0.93 {
                    BLOCK_SURGE_CONDUIT
                } else if roll > 0.76 {
                    BLOCK_CAVERN_MOSS
                } else if roll2 > 0.42 {
                    BLOCK_PRECURSOR_PAVING
                } else {
                    BLOCK_FERROCRETE
                });
            }
            if has_ceil {
                if roll > 0.14 {
                    ceil_rep = Some(if roll2 > 0.76 {
                        BLOCK_PRECURSOR_ALLOY
                    } else {
                        BLOCK_FERROCRETE
                    });
                }
                if here_rep.is_none() && roll > 0.84 {
                    let vb = if roll2 > 0.45 {
                        BLOCK_GLOW_VINE
                    } else {
                        BLOCK_DRIFT_ROOT
                    };
                    here_rep = Some(vb);
                    hang_block = Some(vb);
                    hang_len = 2 + (roll2 * 3.0) as u8;
                }
            }
        }
        CaveBiome::SurgeContainmentUndercroft => {
            if has_floor && roll > 0.08 {
                floor_rep = Some(if roll > 0.90 {
                    BLOCK_SURGE_CONDUIT
                } else if roll > 0.78 {
                    BLOCK_PRECURSOR_ALLOY
                } else if roll2 > 0.56 {
                    BLOCK_OBSIDIAN_GLASS
                } else {
                    BLOCK_FERROCRETE
                });
                if roll > 0.91 {
                    here_rep = Some(if roll2 > 0.5 {
                        BLOCK_VOID_AETHER_CRYSTAL
                    } else {
                        BLOCK_AETHER_CRYSTAL_CLUSTER
                    });
                }
            }
            if has_ceil && roll > 0.14 {
                ceil_rep = Some(if roll2 > 0.80 {
                    BLOCK_ARCOLOGY_GLASS
                } else if roll2 > 0.52 {
                    BLOCK_PRECURSOR_ALLOY
                } else {
                    BLOCK_FERROCRETE
                });
            }
        }
    }

    (
        floor_rep, here_rep, ceil_rep, hang_block, hang_len, rise_block,
    )
}

/// Smooth 3D geological strata + patch field (`0.0..=1.0`) replacing uncorrelated per-voxel wall speckles.
#[inline]
fn sample_wall_strata_field(world_seed: u64, wx: i32, wy: i32, wz: i32) -> f32 {
    let fx = wx as f32;
    let fy = wy as f32;
    let fz = wz as f32;
    let patch = value_noise_3d(world_seed ^ 0x4A11_7701, fx * 0.14, fy * 0.20, fz * 0.14);
    let wave = value_noise_2d(world_seed ^ 0x4A11_7702, fx * 0.06, fz * 0.06);
    let strata = ((fy * 0.42 + wave * 4.5).sin() * 0.5) + 0.5;
    stretch_noise_01(patch * 0.65 + strata * 0.35)
}

/// Smooth 3D geological patch field (`0.0..=1.0`) for organic floor/ceiling material beds.
#[inline]
fn sample_floor_patch_field(world_seed: u64, wx: i32, wy: i32, wz: i32) -> f32 {
    stretch_noise_01(value_noise_3d(
        world_seed ^ 0x5EED_C47E,
        wx as f32 * 0.16,
        wy as f32 * 0.18,
        wz as f32 * 0.16,
    ))
}

/// Selects cohesive stratified vertical wall replacement blocks for `BLOCK_STORM_SLATE` bordering cave air.
#[inline]
fn choose_cave_wall_block(
    biome: CaveBiome,
    deep_cave: bool,
    wy: i32,
    strata: f32,
    fine_roll: f32,
    roll2: f32,
) -> Option<u16> {
    if deep_cave && fine_roll > 0.968 {
        return Some(match wy.abs() % 4 {
            0 => BLOCK_IRON_ORE,
            1 => BLOCK_COPPER_ORE,
            2 => BLOCK_TIN_ORE,
            _ => BLOCK_COAL_SEAM,
        });
    }
    match biome {
        CaveBiome::LushMossGrotto | CaveBiome::RootboundHollow => {
            if strata > 0.42 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::PeatBogCavern => {
            if strata > 0.80 {
                Some(BLOCK_TAR_SHALE)
            } else if strata > 0.36 {
                Some(BLOCK_MUD_PEAT)
            } else if strata > 0.22 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::FungalHollow | CaveBiome::LuminaSporeGarden => {
            if strata > 0.48 {
                Some(BLOCK_MYCELIUM_TURF)
            } else if strata > 0.26 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::DripstoneKarst
        | CaveBiome::FloodedLimestoneVault
        | CaveBiome::AmberFossilCavern => {
            if matches!(biome, CaveBiome::AmberFossilCavern) && fine_roll > 0.91 && strata > 0.55 {
                Some(BLOCK_AMBER_RESIN)
            } else if strata > 0.24 {
                Some(BLOCK_DRIPSTONE)
            } else {
                None
            }
        }
        CaveBiome::SandstoneCatacomb => {
            if strata > 0.16 {
                Some(if strata > 0.78 {
                    BLOCK_DESERT_SAND
                } else {
                    BLOCK_SANDSTONE_CARVED
                })
            } else {
                None
            }
        }
        CaveBiome::RedMesaCanyon => {
            if strata > 0.16 {
                Some(if strata > 0.60 {
                    BLOCK_RED_SAND
                } else {
                    BLOCK_SANDSTONE_CARVED
                })
            } else {
                None
            }
        }
        CaveBiome::HaliteSaltCavern | CaveBiome::QuartzChalkGrotto => {
            if strata > 0.26 {
                Some(BLOCK_SALT_CRYSTAL)
            } else {
                None
            }
        }
        CaveBiome::CopperVeinedMine => {
            if fine_roll > 0.91 {
                Some(if roll2 > 0.6 {
                    BLOCK_COPPER_ORE
                } else if roll2 > 0.3 {
                    BLOCK_TIN_ORE
                } else {
                    BLOCK_ZINC_ORE
                })
            } else if strata > 0.34 {
                Some(BLOCK_DRIPSTONE)
            } else {
                None
            }
        }
        CaveBiome::GlacialIceCave | CaveBiome::CrystalFrostVault => {
            if strata > 0.28 {
                Some(BLOCK_ICE)
            } else {
                None
            }
        }
        CaveBiome::PermafrostCrypt => {
            if strata > 0.54 {
                Some(BLOCK_PERMAFROST_TURF)
            } else if strata > 0.24 {
                Some(BLOCK_ICE)
            } else {
                None
            }
        }
        CaveBiome::MagmaVent | CaveBiome::BasaltColumnHall => {
            if fine_roll > 0.93 && strata > 0.60 {
                Some(BLOCK_MAGMA_CRUST)
            } else if strata > 0.18 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else {
                None
            }
        }
        CaveBiome::SulfurFumarole => {
            if strata > 0.52 {
                Some(BLOCK_SULFUR_CRUST)
            } else if strata > 0.18 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else {
                None
            }
        }
        CaveBiome::ObsidianAbyss | CaveBiome::AetherRiftSanctum => {
            if strata > 0.44 {
                Some(BLOCK_OBSIDIAN_GLASS)
            } else if strata > 0.18 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else {
                None
            }
        }
        CaveBiome::CrystalGeode => {
            if strata > 0.42 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else if strata > 0.22 {
                Some(BLOCK_OBSIDIAN_GLASS)
            } else {
                None
            }
        }
        CaveBiome::StormSlateCavern | CaveBiome::SunkenCoralGrotto => {
            if strata > 0.72 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::PetrifiedRootVault => {
            if strata > 0.72 {
                Some(BLOCK_REDWOOD_LOG)
            } else if strata > 0.36 {
                Some(BLOCK_RICH_LOAM)
            } else if strata > 0.24 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::GildedPyriteSeam => {
            if fine_roll > 0.91 {
                Some(if roll2 > 0.62 {
                    BLOCK_GOLD_ORE
                } else if roll2 > 0.36 {
                    BLOCK_SILVER_ORE
                } else {
                    BLOCK_COPPER_ORE
                })
            } else if strata > 0.48 {
                Some(BLOCK_SANDSTONE_CARVED)
            } else if strata > 0.24 {
                Some(BLOCK_DRIPSTONE)
            } else {
                None
            }
        }
        CaveBiome::GeothermalTerrace => {
            if strata > 0.68 {
                Some(BLOCK_SALT_CRYSTAL)
            } else if strata > 0.42 {
                Some(BLOCK_DRIPSTONE)
            } else if strata > 0.28 {
                Some(BLOCK_SULFUR_CRUST)
            } else if strata > 0.18 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::SunkenClockworkCistern => {
            if fine_roll > 0.955 {
                Some(if roll2 > 0.45 {
                    BLOCK_BRASS_CASING
                } else {
                    BLOCK_COPPER_COIL
                })
            } else if strata > 0.56 {
                Some(BLOCK_SANDSTONE_CARVED)
            } else if strata > 0.28 {
                Some(BLOCK_DRIPSTONE)
            } else {
                None
            }
        }
        CaveBiome::BitumenTarHollow => {
            if fine_roll > 0.93 {
                Some(BLOCK_COAL_SEAM)
            } else if strata > 0.38 {
                Some(BLOCK_TAR_SHALE)
            } else if strata > 0.16 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else {
                None
            }
        }
        CaveBiome::BioluminescentCanopy => {
            if strata > 0.50 {
                Some(BLOCK_CAVERN_MOSS)
            } else if strata > 0.26 {
                Some(BLOCK_MYCELIUM_TURF)
            } else {
                None
            }
        }
        CaveBiome::AetherRootUndercroft => {
            if strata > 0.62 {
                Some(BLOCK_REDWOOD_LOG)
            } else if strata > 0.28 {
                Some(BLOCK_CAVERN_MOSS)
            } else {
                None
            }
        }
        CaveBiome::PrismSaltMirrorVault => {
            if strata > 0.64 {
                Some(BLOCK_AETHER_GLASS)
            } else if strata > 0.22 {
                Some(BLOCK_SALT_CRYSTAL)
            } else {
                None
            }
        }
        CaveBiome::FulguriteGlassRift => {
            if fine_roll > 0.90 && strata > 0.50 {
                Some(BLOCK_AMBER_RESIN)
            } else if strata > 0.42 {
                Some(BLOCK_OBSIDIAN_GLASS)
            } else if strata > 0.16 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else {
                None
            }
        }
        CaveBiome::BrassVeinFoundryCavern => {
            if fine_roll > 0.90 {
                Some(if roll2 > 0.68 {
                    BLOCK_COPPER_ORE
                } else if roll2 > 0.42 {
                    BLOCK_ZINC_ORE
                } else if roll2 > 0.20 {
                    BLOCK_TIN_ORE
                } else {
                    BLOCK_AMBER_RESIN
                })
            } else if strata > 0.22 {
                Some(BLOCK_VOLCANIC_BASALT)
            } else {
                None
            }
        }
        CaveBiome::BuriedTransitConcourse => {
            if fine_roll > 0.955 {
                Some(BLOCK_SURGE_CONDUIT)
            } else if wy.rem_euclid(5) == 0 && strata > 0.22 {
                Some(BLOCK_PRECURSOR_ALLOY)
            } else if strata > 0.20 {
                Some(BLOCK_FERROCRETE)
            } else {
                None
            }
        }
        CaveBiome::SurgeContainmentUndercroft => {
            if fine_roll > 0.945 {
                Some(if roll2 > 0.45 {
                    BLOCK_SURGE_CONDUIT
                } else {
                    BLOCK_ARCOLOGY_GLASS
                })
            } else if wy.rem_euclid(4) == 0 || strata > 0.68 {
                Some(BLOCK_PRECURSOR_ALLOY)
            } else if strata > 0.16 {
                Some(BLOCK_FERROCRETE)
            } else {
                None
            }
        }
    }
}

/// Selects the stone/timber/brass material for procedural arched ribs inside deep tall caverns.
#[inline]
fn choose_cave_arch_block(biome: CaveBiome) -> u16 {
    match biome {
        CaveBiome::DripstoneKarst
        | CaveBiome::FloodedLimestoneVault
        | CaveBiome::AmberFossilCavern
        | CaveBiome::GildedPyriteSeam
        | CaveBiome::GeothermalTerrace => BLOCK_DRIPSTONE,
        CaveBiome::MagmaVent
        | CaveBiome::SulfurFumarole
        | CaveBiome::ObsidianAbyss
        | CaveBiome::BasaltColumnHall
        | CaveBiome::CrystalGeode
        | CaveBiome::AetherRiftSanctum
        | CaveBiome::BitumenTarHollow => BLOCK_VOLCANIC_BASALT,
        CaveBiome::SandstoneCatacomb | CaveBiome::RedMesaCanyon => BLOCK_SANDSTONE_CARVED,
        CaveBiome::PetrifiedRootVault => BLOCK_REDWOOD_LOG,
        CaveBiome::SunkenClockworkCistern => BLOCK_BRASS_CASING,
        CaveBiome::AetherRootUndercroft => BLOCK_REDWOOD_LOG,
        CaveBiome::PrismSaltMirrorVault => BLOCK_SALT_CRYSTAL,
        CaveBiome::FulguriteGlassRift => BLOCK_OBSIDIAN_GLASS,
        CaveBiome::BrassVeinFoundryCavern => BLOCK_COPPER_COIL,
        CaveBiome::BuriedTransitConcourse => BLOCK_PRECURSOR_ALLOY,
        CaveBiome::SurgeContainmentUndercroft => BLOCK_FERROCRETE,
        _ => BLOCK_STORM_SLATE,
    }
}

/// Fallback cell decorator for section boundary rows (`ry == 0` and `ry == 15`), where
/// `below`/`above` neighbor lookups cross [`ChunkSection`] boundaries via `chunk.get`/`chunk.set`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn decorate_cave_cell(
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    aquifer_y: i32,
    lava_table_y: i32,
    lava_basins: &[BasinSpec],
    lava_rivers: &[SubterraneanRiver],
    lava_ribbons: &[SubterraneanRibbon],
    cave_biome: CaveBiome,
    chunk: &mut VoxelChunk,
    lx: usize,
    lz: usize,
    wx: i32,
    wy: i32,
    wz: i32,
    surf: i32,
    extra_placements: &mut Vec<(usize, usize, usize, u16)>,
) {
    let uy = wy as usize;
    let here = chunk.get(lx, uy, lz);
    if here != BLOCK_AIR {
        return;
    }
    let below = chunk.get(lx, uy - 1, lz);
    let above = chunk.get(lx, uy + 1, lz);
    if below == BLOCK_WATER
        && matches!(
            cave_biome,
            CaveBiome::GlacialIceCave | CaveBiome::PermafrostCrypt | CaveBiome::CrystalFrostVault
        )
    {
        if !coord_touches_lava_network(
            world_seed,
            world_ceiling,
            lava_basins,
            lava_rivers,
            lava_ribbons,
            wx,
            wy - 1,
            wz,
            surf,
            sea_level,
            lava_table_y,
        ) {
            chunk.set(lx, uy - 1, lz, BLOCK_ICE);
        }
        return;
    }
    let has_floor = below == BLOCK_STORM_SLATE;
    let has_ceil = above == BLOCK_STORM_SLATE;
    let roll = hash_3d(world_seed ^ 0xA37C_9105, wx, wy, wz);
    let roll2 = hash_3d(world_seed ^ 0x5EED_C47E, wx, wy, wz);
    let deep_cave = wy < surf - 40;

    // Apply vertical wall gradient on section boundary rows too.
    for (dx, dz, salt) in [
        (-1isize, 0isize, 0x4A11_0001u64),
        (1, 0, 0x4A11_0002),
        (0, -1, 0x4A11_0003),
        (0, 1, 0x4A11_0004),
    ] {
        let nx = lx as isize + dx;
        let nz = lz as isize + dz;
        if nx >= 0 && nx < CHUNK_SIZE_X as isize && nz >= 0 && nz < CHUNK_SIZE_Z as isize {
            let unx = nx as usize;
            let unz = nz as usize;
            if chunk.get(unx, uy, unz) == BLOCK_STORM_SLATE {
                if let Some(wb) = choose_cave_wall_block(
                    cave_biome,
                    deep_cave,
                    wy,
                    sample_wall_strata_field(world_seed, wx + dx as i32, wy, wz + dz as i32),
                    hash_3d(world_seed ^ salt, wx + dx as i32, wy, wz + dz as i32),
                    roll2,
                ) {
                    if !crate::fluids::fluid_is_reactive_neighbor(
                        crate::fluids::WorldFluidKind::Lava,
                        wb,
                    ) || !coord_touches_lava_network(
                        world_seed,
                        world_ceiling,
                        lava_basins,
                        lava_rivers,
                        lava_ribbons,
                        wx + dx as i32,
                        wy,
                        wz + dz as i32,
                        surf,
                        sea_level,
                        lava_table_y,
                    ) {
                        chunk.set(unx, uy, unz, wb);
                    }
                }
            }
        }
    }

    if !has_floor && !has_ceil {
        return;
    }

    let patch_roll = sample_floor_patch_field(world_seed, wx, wy, wz);
    let (floor_rep, here_rep, ceil_rep, hang_block, hang_len, rise_block) = choose_cave_decoration(
        cave_biome, has_floor, has_ceil, wy, aquifer_y, deep_cave, roll, patch_roll,
    );
    if let Some(fb) = floor_rep {
        if !crate::fluids::fluid_is_reactive_neighbor(crate::fluids::WorldFluidKind::Lava, fb)
            || !coord_touches_lava_network(
                world_seed,
                world_ceiling,
                lava_basins,
                lava_rivers,
                lava_ribbons,
                wx,
                wy - 1,
                wz,
                surf,
                sea_level,
                lava_table_y,
            )
        {
            chunk.set(lx, uy - 1, lz, fb);
        }
    }
    if let Some(cb) = ceil_rep {
        if !crate::fluids::fluid_is_reactive_neighbor(crate::fluids::WorldFluidKind::Lava, cb)
            || !coord_touches_lava_network(
                world_seed,
                world_ceiling,
                lava_basins,
                lava_rivers,
                lava_ribbons,
                wx,
                wy + 1,
                wz,
                surf,
                sea_level,
                lava_table_y,
            )
        {
            chunk.set(lx, uy + 1, lz, cb);
        }
    }
    if let Some(hb) = here_rep {
        if !crate::fluids::fluid_is_reactive_neighbor(crate::fluids::WorldFluidKind::Lava, hb)
            || !coord_touches_lava_network(
                world_seed,
                world_ceiling,
                lava_basins,
                lava_rivers,
                lava_ribbons,
                wx,
                wy,
                wz,
                surf,
                sea_level,
                lava_table_y,
            )
        {
            chunk.set(lx, uy, lz, hb);
        }
    }
    if let Some(hb) = hang_block {
        for step in 1..=hang_len {
            let ty = wy - (step as i32);
            if ty > 4 {
                extra_placements.push((lx, ty as usize, lz, hb));
            }
        }
    }
    if let Some(rb) = rise_block {
        if wy + 1 < surf - 4 && wy + 1 < (CHUNK_SIZE_Y as i32) - 1 {
            extra_placements.push((lx, (wy + 1) as usize, lz, rb));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::{
        generate_chunk, generate_chunk_with_ceiling, sample_surface_height_with_ceiling,
        MAX_WORLD_CEILING,
    };

    #[test]
    fn caves_carve_subterranean_passages_and_grotto_mouth() {
        let mut found_air = false;
        let mut found_deep_air = false;
        let mut found_crystal_or_moss = false;
        for cz in 1..=3 {
            for cx in -4..=-1 {
                let chunk = generate_chunk(42_026, cx, cz);
                let base_wx = cx * 16;
                let base_wz = cz * 16;
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + lx as i32;
                        let wz = base_wz + lz as i32;
                        let surf = crate::world::sample_surface_height(42_026, wx, wz);
                        for wy in 6..(surf - 4).max(7) {
                            let b = chunk.get(lx, wy as usize, lz);
                            if b == BLOCK_AIR {
                                found_air = true;
                                if wy < surf - 300 {
                                    found_deep_air = true;
                                }
                            } else if matches!(
                                b,
                                BLOCK_AETHER_CRYSTAL
                                    | BLOCK_CAVERN_MOSS
                                    | BLOCK_RIVER_GRAVEL
                                    | BLOCK_DRIPSTONE
                                    | BLOCK_STALACTITE
                                    | BLOCK_MAGMA_CRUST
                                    | BLOCK_MYCELIUM_TURF
                                    | BLOCK_GLOW_VINE
                                    | BLOCK_ICE
                                    | BLOCK_VOLCANIC_BASALT
                            ) {
                                found_crystal_or_moss = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(found_air, "expected carved underground cave air passages");
        assert!(
            found_deep_air,
            "expected deep cave passages >300m below the surface under 2k ceiling"
        );
        assert!(
            found_crystal_or_moss,
            "expected subterranean moss, gravel, or glowing crystals inside caves"
        );

        let deep_10k = generate_chunk_with_ceiling(42_026, MAX_WORLD_CEILING, -2, 2);
        let surf_10k = sample_surface_height_with_ceiling(42_026, MAX_WORLD_CEILING, -32, 32);
        assert!(surf_10k >= 4_900);
        let mut has_deep_10k_caves = false;
        for ry in 100..500 {
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    if deep_10k.get(lx, ry, lz) == BLOCK_AIR {
                        has_deep_10k_caves = true;
                        break;
                    }
                }
            }
        }
        assert!(
            has_deep_10k_caves,
            "expected deep crustal caverns thousands of meters below 10k surface"
        );
    }

    #[test]
    fn diverse_cave_biomes_distribute_and_produce_signature_blocks() {
        use std::collections::HashMap;

        assert_eq!(CaveBiome::ALL.len(), 36);
        let mut counts: HashMap<CaveBiome, usize> = HashMap::new();
        let mut total = 0usize;
        for &clim in &[
            BiomeClimate::Temperate,
            BiomeClimate::Snowy,
            BiomeClimate::Desert,
            BiomeClimate::Tropical,
            BiomeClimate::Coastal,
        ] {
            for gx in -18..=18 {
                for gz in -18..=18 {
                    for &wy in &[980, 900, 780, 620, 420, 240, 110] {
                        let b = sample_cave_biome_at(
                            42_026,
                            DEFAULT_WORLD_CEILING,
                            gx * 64,
                            wy,
                            gz * 64,
                            1_040,
                            clim,
                        );
                        *counts.entry(b).or_insert(0) += 1;
                        total += 1;
                    }
                }
            }
        }
        for expected in CaveBiome::ALL {
            assert!(
                counts.get(&expected).copied().unwrap_or(0) > 0,
                "expected cave biome {expected:?} to appear in subterranean sampling"
            );
        }
        for (biome, count) in &counts {
            let share = (*count as f32) / (total as f32);
            assert!(
                share <= 0.15,
                "cave biome {biome:?} dominated with {:.1}% share (>15%)",
                share * 100.0
            );
        }

        // Verify signature blocks for each specialized cave biome
        let mut saw_glow_vine = false;
        let mut saw_dripstone = false;
        let mut saw_spire = false;
        let mut saw_mycelium = false;
        let mut saw_crystal = false;
        let mut saw_ice = false;
        let mut saw_magma = false;

        for i in 0..200 {
            let r1 = (i as f32) / 200.0;
            let r2 = ((i * 73) % 200) as f32 / 200.0;

            let (_, h, _, hang, _, _) = choose_cave_decoration(
                CaveBiome::LushMossGrotto,
                false,
                true,
                700,
                125,
                true,
                r1,
                r2,
            );
            if h == Some(BLOCK_GLOW_VINE) || hang == Some(BLOCK_GLOW_VINE) {
                saw_glow_vine = true;
            }

            let (f, h, _, _, _, _) = choose_cave_decoration(
                CaveBiome::DripstoneKarst,
                true,
                false,
                700,
                125,
                true,
                r1,
                r2,
            );
            if f == Some(BLOCK_DRIPSTONE) {
                saw_dripstone = true;
            }
            if h == Some(BLOCK_STALACTITE) {
                saw_spire = true;
            }

            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::FungalHollow,
                true,
                false,
                600,
                125,
                true,
                r1,
                r2,
            );
            if f == Some(BLOCK_MYCELIUM_TURF) {
                saw_mycelium = true;
            }

            let (_, h, _, _, _, _) = choose_cave_decoration(
                CaveBiome::CrystalGeode,
                true,
                false,
                500,
                125,
                true,
                r1,
                r2,
            );
            if h == Some(BLOCK_AETHER_CRYSTAL) {
                saw_crystal = true;
            }

            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::GlacialIceCave,
                true,
                false,
                850,
                125,
                false,
                r1,
                r2,
            );
            if f == Some(BLOCK_ICE) {
                saw_ice = true;
            }

            let (f, _, _, _, _, _) =
                choose_cave_decoration(CaveBiome::MagmaVent, true, false, 180, 125, true, r1, r2);
            if f == Some(BLOCK_MAGMA_CRUST) {
                saw_magma = true;
            }
        }

        assert!(
            saw_glow_vine,
            "LushMossGrotto should generate Hanging Glow Vines"
        );
        assert!(
            saw_dripstone,
            "DripstoneKarst should generate Karst Dripstone"
        );
        assert!(saw_spire, "DripstoneKarst should generate Dripstone Spires");
        assert!(saw_mycelium, "FungalHollow should generate Lumina Mycelium");
        assert!(saw_crystal, "CrystalGeode should generate Aether Crystals");
        assert!(saw_ice, "GlacialIceCave should generate Glacial Ice");
        assert!(saw_magma, "MagmaVent should generate Magma Basalt");
    }

    #[test]
    fn hybrid_cave_archetypes_worms_and_depth_progression_work() {
        use std::collections::HashSet;

        // 1. All 3 cave archetypes appear deterministically across world coordinates.
        let mut archetypes = HashSet::new();
        for gz in -16..=16 {
            for gx in -16..=16 {
                archetypes.insert(sample_cave_archetype_at(42_026, gx * 48, 700, gz * 48));
            }
        }
        assert!(archetypes.contains(&CaveArchetype::SpaghettiTunnels));
        assert!(archetypes.contains(&CaveArchetype::CheeseCaverns));
        assert!(archetypes.contains(&CaveArchetype::RavineChasm));

        // 2. Deterministic region worms with valid AABBs.
        let w1 = generate_region_worms(42_026, DEFAULT_WORLD_CEILING, 2, 2);
        let w2 = generate_region_worms(42_026, DEFAULT_WORLD_CEILING, 2, 2);
        assert!(
            !w1.is_empty(),
            "expected at least one Perlin worm in region (2, 2)"
        );
        assert_eq!(w1.len(), w2.len());
        for (a, b) in w1.iter().zip(w2.iter()) {
            assert_eq!(a.min, b.min);
            assert_eq!(a.max, b.max);
            assert_eq!(a.segments.len(), b.segments.len());
            assert!(a.min[0] <= a.max[0] && a.min[1] <= a.max[1] && a.min[2] <= a.max[2]);
        }

        // 3. Voronoi cavern pillars produce both solid columns (< 1.0) and open space (> 1.0).
        let mut saw_pillar = false;
        let mut saw_open = false;
        for wz in 0..96 {
            for wx in 0..96 {
                let r = sample_voronoi_pillar_2d(42_026, wx, wz);
                if r < 1.0 {
                    saw_pillar = true;
                } else if r > 1.5 {
                    saw_open = true;
                }
            }
        }
        assert!(
            saw_pillar && saw_open,
            "Voronoi pillars must carve columns and open halls"
        );

        // 4. Chunk-border determinism (point query matches across x=15/16 and z=15/16 seams) +
        //    wall-gradient detailing & zero floating fluids in generated chunks.
        let mut saw_wall_variant = false;
        for (cx, cz) in [(4, 4), (5, 4), (4, 5)] {
            let chunk = generate_chunk(42_026, cx, cz);
            for wy in 4..CHUNK_SIZE_Y - 1 {
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let b = chunk.get(lx, wy, lz);
                        if crate::fluids::is_fluid_block(b) {
                            assert_ne!(
                                chunk.get(lx, wy - 1, lz),
                                BLOCK_AIR,
                                "floating fluid at ({}, {wy}, {}) in chunk ({cx},{cz})",
                                cx * 16 + lx as i32,
                                cz * 16 + lz as i32
                            );
                        }
                        if matches!(
                            b,
                            BLOCK_CAVERN_MOSS
                                | BLOCK_DRIPSTONE
                                | BLOCK_SANDSTONE_CARVED
                                | BLOCK_SALT_CRYSTAL
                                | BLOCK_VOLCANIC_BASALT
                                | BLOCK_OBSIDIAN_GLASS
                                | BLOCK_ICE
                                | BLOCK_SULFUR_CRUST
                                | BLOCK_MYCELIUM_TURF
                                | BLOCK_MUD_PEAT
                        ) {
                            let adj_air = (lx > 0 && chunk.get(lx - 1, wy, lz) == BLOCK_AIR)
                                || (lx + 1 < CHUNK_SIZE_X
                                    && chunk.get(lx + 1, wy, lz) == BLOCK_AIR)
                                || (lz > 0 && chunk.get(lx, wy, lz - 1) == BLOCK_AIR)
                                || (lz + 1 < CHUNK_SIZE_Z
                                    && chunk.get(lx, wy, lz + 1) == BLOCK_AIR);
                            if adj_air {
                                saw_wall_variant = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            saw_wall_variant,
            "expected vertical cave walls to receive biome gradient blocks"
        );
    }

    #[test]
    fn caves_sprawl_across_all_vertical_strata_in_2k_world() {
        let mut band_air = [0usize; 4];
        for cz in 2..=6 {
            for cx in 2..=6 {
                let chunk = generate_chunk(42_026, cx, cz);
                for wy in 75..980 {
                    let band = if wy >= 750 {
                        0
                    } else if wy >= 500 {
                        1
                    } else if wy >= 250 {
                        2
                    } else {
                        3
                    };
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            if chunk.get(lx, wy, lz) == BLOCK_AIR {
                                band_air[band] += 1;
                            }
                        }
                    }
                }
            }
        }
        let labels = [
            "upper (750..980)",
            "mid-upper (500..750)",
            "mid-lower (250..500)",
            "deep (75..250)",
        ];
        for (idx, label) in labels.iter().enumerate() {
            assert!(
                band_air[idx] >= 5_000,
                "expected sprawling cave air in {label}, got {} voxels",
                band_air[idx]
            );
        }
    }

    #[test]
    fn underground_water_and_lava_networks_rise_higher_and_integrate_with_caves() {
        let mut chunks: std::collections::HashMap<(i32, i32), VoxelChunk> =
            std::collections::HashMap::new();
        let mut deep_water = 0usize;
        let mut raised_open_water = 0usize;
        let mut deep_lava = 0usize;
        let mut raised_open_lava = 0usize;
        let mut obsidian_seams = 0usize;
        let mut floating_fluids = 0usize;
        let mut uncooled_in_chunk = 0usize;

        for cz in -4..=4 {
            for cx in -4..=4 {
                let chunk = generate_chunk(42_026, cx, cz);
                for (sy, sec) in chunk.iter_sections() {
                    if !sec.contains_block_by(&|b| {
                        crate::world::is_water_block(b)
                            || crate::world::is_lava_block(b)
                            || b == BLOCK_OBSIDIAN_GLASS
                    }) {
                        continue;
                    }
                    let y0 = (sy as usize) * SECTION_SIZE_Y;
                    let is_uniform = matches!(sec, ChunkSection::Uniform(_));
                    for ry in 0..SECTION_SIZE_Y {
                        let wy = y0 + ry;
                        if wy <= 1 || wy + 1 >= CHUNK_SIZE_Y {
                            continue;
                        }
                        for lz in 0..CHUNK_SIZE_Z {
                            for lx in 0..CHUNK_SIZE_X {
                                if is_uniform
                                    && ry > 0
                                    && ry + 1 < SECTION_SIZE_Y
                                    && lx > 0
                                    && lx + 1 < CHUNK_SIZE_X
                                    && lz > 0
                                    && lz + 1 < CHUNK_SIZE_Z
                                {
                                    continue;
                                }
                                let b = sec.get(lx, ry, lz);
                                if b == BLOCK_OBSIDIAN_GLASS {
                                    obsidian_seams += 1;
                                    continue;
                                }
                                let is_w = crate::world::is_water_block(b);
                                let is_l = crate::world::is_lava_block(b);
                                if !is_w && !is_l {
                                    continue;
                                }
                                if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                                    floating_fluids += 1;
                                }
                                let above = chunk.get(lx, wy + 1, lz);
                                if is_w {
                                    if wy < 250 {
                                        deep_water += 1;
                                    } else if (320..=960).contains(&wy) && above == BLOCK_AIR {
                                        raised_open_water += 1;
                                    }
                                }
                                if is_l {
                                    if wy <= 120 {
                                        deep_lava += 1;
                                    } else if (200..=800).contains(&wy) && above == BLOCK_AIR {
                                        raised_open_lava += 1;
                                    }
                                    let is_reactive = |id: u16| {
                                        crate::world::is_water_block(id)
                                            || id == BLOCK_ICE
                                            || crate::world::is_crude_oil_block(id)
                                    };
                                    let mut touches = is_reactive(chunk.get(lx, wy - 1, lz))
                                        || is_reactive(above);
                                    if !touches && lx > 0 {
                                        touches = is_reactive(chunk.get(lx - 1, wy, lz));
                                    }
                                    if !touches && lx + 1 < CHUNK_SIZE_X {
                                        touches = is_reactive(chunk.get(lx + 1, wy, lz));
                                    }
                                    if !touches && lz > 0 {
                                        touches = is_reactive(chunk.get(lx, wy, lz - 1));
                                    }
                                    if !touches && lz + 1 < CHUNK_SIZE_Z {
                                        touches = is_reactive(chunk.get(lx, wy, lz + 1));
                                    }
                                    if touches {
                                        uncooled_in_chunk += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                chunks.insert((cx, cz), chunk);
            }
        }

        // Cross-chunk seam audit: zero uncooled lava <-> water/ice/oil across chunk borders.
        let mut uncooled_cross_chunk = 0usize;
        let is_reactive = |id: u16| {
            crate::world::is_water_block(id)
                || id == BLOCK_ICE
                || crate::world::is_crude_oil_block(id)
        };
        for cz in -4..=4 {
            for cx in -4..=4 {
                let c_a = &chunks[&(cx, cz)];
                if let Some(c_x) = chunks.get(&(cx + 1, cz)) {
                    for wy in 2..CHUNK_SIZE_Y - 1 {
                        for lz in 0..CHUNK_SIZE_Z {
                            let ba = c_a.get(CHUNK_SIZE_X - 1, wy, lz);
                            let bb = c_x.get(0, wy, lz);
                            if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                || (crate::world::is_lava_block(bb) && is_reactive(ba))
                            {
                                uncooled_cross_chunk += 1;
                            }
                        }
                    }
                }
                if let Some(c_z) = chunks.get(&(cx, cz + 1)) {
                    for wy in 2..CHUNK_SIZE_Y - 1 {
                        for lx in 0..CHUNK_SIZE_X {
                            let ba = c_a.get(lx, wy, CHUNK_SIZE_Z - 1);
                            let bb = c_z.get(lx, wy, 0);
                            if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                || (crate::world::is_lava_block(bb) && is_reactive(ba))
                            {
                                uncooled_cross_chunk += 1;
                            }
                        }
                    }
                }
            }
        }

        assert!(deep_water > 0, "expected deep aquifer water below y=250");
        assert!(
            raised_open_water > 0,
            "expected raised open-air underground water in y=320..960 (got {raised_open_water})"
        );
        assert!(deep_lava > 0, "expected deep lava below y=120");
        assert!(
            raised_open_lava > 0,
            "expected raised open-air underground lava in y=200..800 (got {raised_open_lava})"
        );
        assert!(
            obsidian_seams > 0,
            "expected obsidian glass clash seams where water and lava networks interact"
        );
        assert_eq!(floating_fluids, 0, "no generated fluid may float over air");
        assert_eq!(
            uncooled_in_chunk, 0,
            "no uncooled in-chunk lava contacts allowed"
        );
        assert_eq!(
            uncooled_cross_chunk, 0,
            "no uncooled cross-chunk lava contacts allowed"
        );
    }

    #[test]
    fn all_non_flat_world_ceilings_balance_caves_water_and_lava() {
        // Flat world (`world_ceiling == 0`) must remain untouched with zero fluid tables or caves.
        assert_eq!(aquifer_water_y_for_ceiling(0), 0);
        assert_eq!(lava_table_y_for_ceiling(0), 0);
        let flat = generate_chunk_with_ceiling(42_026, 0, 3, 3);
        let flat_surf = sample_surface_height_with_ceiling(42_026, 0, 48, 48);
        for wy in 4..(flat_surf - 2) as usize {
            assert_ne!(
                flat.get(0, wy, 0),
                BLOCK_AIR,
                "flat world must stay solid below surface"
            );
            assert_ne!(
                flat.get(0, wy, 0),
                BLOCK_LAVA,
                "flat world must not spawn cave lava"
            );
        }

        let is_reactive = |id: u16| {
            crate::world::is_water_block(id)
                || id == BLOCK_ICE
                || crate::world::is_crude_oil_block(id)
        };

        for &ceiling in &[256u32, 1_000, 2_000, 4_000, 10_000] {
            let aquifer_y = aquifer_water_y_for_ceiling(ceiling);
            let lava_y = lava_table_y_for_ceiling(ceiling);
            let sea_level = sea_level_for_ceiling(ceiling);
            assert!(
                aquifer_y > lava_y,
                "ceiling {ceiling}: aquifer_y ({aquifer_y}) must sit above lava_y ({lava_y})"
            );

            let mut chunks: std::collections::HashMap<(i32, i32), VoxelChunk> =
                std::collections::HashMap::new();
            let mut band_air = [0usize; 3];
            let mut open_water = 0usize;
            let mut open_lava = 0usize;
            let mut open_oil = 0usize;
            let mut floating_fluids = 0usize;
            let mut uncooled_in_chunk = 0usize;

            let lo_y = (lava_y + 2).max(4) as usize;
            let hi_y = (sea_level - 10).max(lo_y as i32 + 9) as usize;
            let third = ((hi_y - lo_y) / 3).max(1);

            for cz in 2..=5 {
                for cx in 2..=5 {
                    let chunk = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
                    for (sy, sec) in chunk.iter_sections() {
                        let has_air = sec.contains_block_by(&|b| b == BLOCK_AIR);
                        let has_fluid = sec.contains_block_by(&crate::fluids::is_fluid_block);
                        if !has_air && !has_fluid {
                            continue;
                        }
                        let y0 = (sy as usize) * SECTION_SIZE_Y;
                        let is_uniform = matches!(sec, ChunkSection::Uniform(_));
                        for ry in 0..SECTION_SIZE_Y {
                            let wy = y0 + ry;
                            if wy <= 1 || wy + 1 >= CHUNK_SIZE_Y {
                                continue;
                            }
                            for lz in 0..CHUNK_SIZE_Z {
                                for lx in 0..CHUNK_SIZE_X {
                                    if is_uniform
                                        && ry > 0
                                        && ry + 1 < SECTION_SIZE_Y
                                        && lx > 0
                                        && lx + 1 < CHUNK_SIZE_X
                                        && lz > 0
                                        && lz + 1 < CHUNK_SIZE_Z
                                    {
                                        continue;
                                    }
                                    let b = sec.get(lx, ry, lz);
                                    if b == BLOCK_AIR && wy >= lo_y && wy < hi_y {
                                        let idx = ((wy - lo_y) / third).min(2);
                                        band_air[idx] += 1;
                                        continue;
                                    }
                                    let is_w = crate::world::is_water_block(b);
                                    let is_l = crate::world::is_lava_block(b);
                                    let is_o = crate::world::is_crude_oil_block(b);
                                    if !is_w && !is_l && !is_o {
                                        continue;
                                    }
                                    if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                                        floating_fluids += 1;
                                    }
                                    let above = chunk.get(lx, wy + 1, lz);
                                    if is_w
                                        && (wy as i32) > aquifer_y
                                        && (wy as i32) < sea_level - 4
                                        && above == BLOCK_AIR
                                    {
                                        open_water += 1;
                                    }
                                    if is_o && (wy as i32) < sea_level - 4 && above == BLOCK_AIR {
                                        open_oil += 1;
                                    }
                                    if is_l {
                                        if (wy as i32) > lava_y
                                            && (wy as i32) < sea_level - 4
                                            && above == BLOCK_AIR
                                        {
                                            open_lava += 1;
                                        }
                                        let mut touches = is_reactive(chunk.get(lx, wy - 1, lz))
                                            || is_reactive(above);
                                        if !touches && lx > 0 {
                                            touches = is_reactive(chunk.get(lx - 1, wy, lz));
                                        }
                                        if !touches && lx + 1 < CHUNK_SIZE_X {
                                            touches = is_reactive(chunk.get(lx + 1, wy, lz));
                                        }
                                        if !touches && lz > 0 {
                                            touches = is_reactive(chunk.get(lx, wy, lz - 1));
                                        }
                                        if !touches && lz + 1 < CHUNK_SIZE_Z {
                                            touches = is_reactive(chunk.get(lx, wy, lz + 1));
                                        }
                                        if touches {
                                            uncooled_in_chunk += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    chunks.insert((cx, cz), chunk);
                }
            }

            let mut uncooled_cross_chunk = 0usize;
            for cz in 2..=5 {
                for cx in 2..=5 {
                    let c_a = &chunks[&(cx, cz)];
                    if let Some(c_x) = chunks.get(&(cx + 1, cz)) {
                        for wy in 2..CHUNK_SIZE_Y - 1 {
                            for lz in 0..CHUNK_SIZE_Z {
                                let ba = c_a.get(CHUNK_SIZE_X - 1, wy, lz);
                                let bb = c_x.get(0, wy, lz);
                                if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                    || (crate::world::is_lava_block(bb) && is_reactive(ba))
                                {
                                    uncooled_cross_chunk += 1;
                                }
                            }
                        }
                    }
                    if let Some(c_z) = chunks.get(&(cx, cz + 1)) {
                        for wy in 2..CHUNK_SIZE_Y - 1 {
                            for lx in 0..CHUNK_SIZE_X {
                                let ba = c_a.get(lx, wy, CHUNK_SIZE_Z - 1);
                                let bb = c_z.get(lx, wy, 0);
                                if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                    || (crate::world::is_lava_block(bb) && is_reactive(ba))
                                {
                                    uncooled_cross_chunk += 1;
                                }
                            }
                        }
                    }
                }
            }

            let min_air = if ceiling <= 400 { 400 } else { 1_500 };
            for (idx, name) in ["lower", "mid", "upper"].iter().enumerate() {
                assert!(
                    band_air[idx] >= min_air,
                    "ceiling {ceiling}: expected sprawling cave air in {name} third, got {}",
                    band_air[idx]
                );
            }
            assert!(
                open_water > 0,
                "ceiling {ceiling}: expected open-air underground water above aquifer_y ({aquifer_y})"
            );
            assert!(
                open_lava > 0,
                "ceiling {ceiling}: expected open-air underground lava above lava_y ({lava_y})"
            );
            assert!(
                open_oil > 0,
                "ceiling {ceiling}: expected open-air underground crude oil below sea_level ({sea_level})"
            );
            assert_eq!(
                floating_fluids, 0,
                "ceiling {ceiling}: floating fluids detected"
            );
            assert_eq!(
                uncooled_in_chunk, 0,
                "ceiling {ceiling}: uncooled in-chunk lava detected"
            );
            assert_eq!(
                uncooled_cross_chunk, 0,
                "ceiling {ceiling}: uncooled cross-chunk lava detected"
            );
        }
    }

    #[test]
    fn new_cave_biomes_and_oil_tar_shale_have_no_floating_pods() {
        // Verify signature blocks for the 6 newly added original cave biomes.
        let mut saw_root_log = false;
        let mut saw_pyrite_gold = false;
        let mut saw_terrace_salt = false;
        let mut saw_cistern_brass = false;
        let mut saw_bitumen_shale = false;
        let mut saw_canopy_bamboo = false;
        let mut saw_canopy_curtain = false;
        for i in 0..200 {
            let r1 = (i as f32) / 200.0;
            let r2 = ((i * 73) % 200) as f32 / 200.0;
            let (_, _, c, _, _, _) = choose_cave_decoration(
                CaveBiome::PetrifiedRootVault,
                false,
                true,
                750,
                220,
                false,
                r1,
                r2,
            );
            if c == Some(BLOCK_REDWOOD_LOG) {
                saw_root_log = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::GildedPyriteSeam,
                true,
                false,
                600,
                220,
                true,
                r1,
                r2,
            );
            if f == Some(BLOCK_GOLD_ORE) {
                saw_pyrite_gold = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::GeothermalTerrace,
                true,
                false,
                450,
                220,
                true,
                r1,
                r2,
            );
            if f == Some(BLOCK_SALT_CRYSTAL) {
                saw_terrace_salt = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::SunkenClockworkCistern,
                true,
                false,
                520,
                220,
                true,
                r1,
                r2,
            );
            if f == Some(BLOCK_BRASS_CASING) {
                saw_cistern_brass = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::BitumenTarHollow,
                true,
                false,
                480,
                220,
                true,
                r1,
                r2,
            );
            if f == Some(BLOCK_TAR_SHALE) {
                saw_bitumen_shale = true;
            }
            let (_, h, _, _, _, _) = choose_cave_decoration(
                CaveBiome::BioluminescentCanopy,
                true,
                false,
                640,
                220,
                true,
                r1,
                r2,
            );
            if h == Some(BLOCK_BAMBOO) {
                saw_canopy_bamboo = true;
            }
            let (_, _, _, _, hang_len, _) = choose_cave_decoration(
                CaveBiome::BioluminescentCanopy,
                false,
                true,
                640,
                220,
                true,
                r1,
                r2,
            );
            if hang_len >= 3 {
                saw_canopy_curtain = true;
            }
        }
        assert!(
            saw_root_log,
            "PetrifiedRootVault should place redwood log root ceilings"
        );
        assert!(
            saw_pyrite_gold,
            "GildedPyriteSeam should place gold ore floors"
        );
        assert!(
            saw_terrace_salt,
            "GeothermalTerrace should place salt crystal terraces"
        );
        assert!(
            saw_cistern_brass,
            "SunkenClockworkCistern should place brass trim accents"
        );
        assert!(
            saw_bitumen_shale,
            "BitumenTarHollow should place tar shale floors"
        );
        assert!(
            saw_canopy_bamboo,
            "BioluminescentCanopy should place bamboo pillars"
        );
        assert!(
            saw_canopy_curtain,
            "BioluminescentCanopy should drape 3-4 block glow vine curtains"
        );

        // Verify signature blocks for the 4 newly added surreal cave biomes and Pass A upgrades.
        let mut saw_root_drift = false;
        let mut saw_prism_glass = false;
        let mut saw_fulgurite_obsidian = false;
        let mut saw_foundry_copper = false;
        let mut saw_rift_blossom = false;
        let mut saw_hollow_drift = false;
        for i in 0..200 {
            let r1 = (i as f32) / 200.0;
            let r2 = ((i * 73) % 200) as f32 / 200.0;
            let (_, h, _, _, _, _) = choose_cave_decoration(
                CaveBiome::AetherRootUndercroft,
                false,
                true,
                760,
                220,
                false,
                r1,
                r2,
            );
            if matches!(h, Some(BLOCK_DRIFT_ROOT) | Some(BLOCK_SKY_BLOSSOM_VINE)) {
                saw_root_drift = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::PrismSaltMirrorVault,
                true,
                false,
                520,
                220,
                true,
                r1,
                r2,
            );
            if matches!(f, Some(BLOCK_AETHER_GLASS) | Some(BLOCK_SALT_CRYSTAL)) {
                saw_prism_glass = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::FulguriteGlassRift,
                true,
                false,
                440,
                220,
                true,
                r1,
                r2,
            );
            if matches!(f, Some(BLOCK_OBSIDIAN_GLASS) | Some(BLOCK_AMBER_RESIN)) {
                saw_fulgurite_obsidian = true;
            }
            let (f, _, _, _, _, _) = choose_cave_decoration(
                CaveBiome::BrassVeinFoundryCavern,
                true,
                false,
                360,
                220,
                true,
                r1,
                r2,
            );
            if matches!(f, Some(BLOCK_COPPER_ORE) | Some(BLOCK_ZINC_ORE)) {
                saw_foundry_copper = true;
            }
            let (_, h, _, _, _, _) = choose_cave_decoration(
                CaveBiome::AetherRiftSanctum,
                false,
                true,
                240,
                220,
                true,
                r1,
                r2,
            );
            if h == Some(BLOCK_SKY_BLOSSOM_VINE) {
                saw_rift_blossom = true;
            }
            let (_, h, _, _, _, _) = choose_cave_decoration(
                CaveBiome::RootboundHollow,
                false,
                true,
                820,
                220,
                false,
                r1,
                r2,
            );
            if h == Some(BLOCK_DRIFT_ROOT) {
                saw_hollow_drift = true;
            }
        }
        assert!(
            saw_root_drift,
            "AetherRootUndercroft should hang DriftRoot or SkyBlossomVine"
        );
        assert!(
            saw_prism_glass,
            "PrismSaltMirrorVault should place AetherGlass or SaltCrystal floors"
        );
        assert!(
            saw_fulgurite_obsidian,
            "FulguriteGlassRift should place ObsidianGlass or AmberResin floors"
        );
        assert!(
            saw_foundry_copper,
            "BrassVeinFoundryCavern should place rich CopperOre or ZincOre floors"
        );
        assert!(
            saw_rift_blossom,
            "AetherRiftSanctum should hang SkyBlossomVine curtains"
        );
        assert!(
            saw_hollow_drift,
            "RootboundHollow should hang DriftRoot tendrils"
        );

        // Verify tar shale and crude oil generate cleanly without floating crude oil.
        // Hollow cave-air shell prevention is tested directly in
        // `world::tests::oil_reservoirs_never_stamp_shells_into_cave_air`.
        let mut tar_shale_count = 0usize;
        let mut crude_oil_count = 0usize;
        let mut floating_crude_oil = 0usize;
        for cz in 1..=5 {
            for cx in 1..=5 {
                let chunk = generate_chunk(crate::DEFAULT_WORLD_SEED, cx, cz);
                let base_wx = cx * 16;
                let base_wz = cz * 16;
                for lz in 0..CHUNK_SIZE_Z {
                    for lx in 0..CHUNK_SIZE_X {
                        let wx = base_wx + lx as i32;
                        let wz = base_wz + lz as i32;
                        let surf =
                            crate::world::sample_surface_height(crate::DEFAULT_WORLD_SEED, wx, wz);
                        for wy in 6..(surf - 4).max(7) as usize {
                            let b = chunk.get(lx, wy, lz);
                            if b == BLOCK_CRUDE_OIL {
                                crude_oil_count += 1;
                                if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                                    floating_crude_oil += 1;
                                }
                            } else if b == BLOCK_TAR_SHALE {
                                tar_shale_count += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            tar_shale_count > 0 && crude_oil_count > 0,
            "expected tar shale and crude oil in 5x5 patch"
        );
        assert_eq!(
            floating_crude_oil, 0,
            "crude oil must never float above open cave air"
        );
    }

    #[test]
    fn subterranean_rivers_have_sources_monotonic_downhill_flow_and_terminations() {
        let mut saw_any_existing_term = false;
        let mut saw_any_cascade = false;

        for &ceiling in &[256u32, 2_000, 10_000] {
            let mut water_count = 0usize;
            let mut lava_count = 0usize;
            for rz in -2..=2 {
                for rx in -2..=2 {
                    let rivers = generate_region_sub_rivers(42_026, ceiling, rx, rz);
                    let reg_min_x = rx * SUB_RIVER_REGION_SIZE - SUB_RIVER_REGION_SIZE;
                    let reg_max_x = (rx + 1) * SUB_RIVER_REGION_SIZE + SUB_RIVER_REGION_SIZE;
                    let reg_min_z = rz * SUB_RIVER_REGION_SIZE - SUB_RIVER_REGION_SIZE;
                    let reg_max_z = (rz + 1) * SUB_RIVER_REGION_SIZE + SUB_RIVER_REGION_SIZE;

                    for r in &rivers {
                        match r.kind {
                            SubRiverKind::Water => water_count += 1,
                            SubRiverKind::Lava => lava_count += 1,
                        }
                        assert!(
                            r.nodes.len() >= 4,
                            "ceiling {ceiling}: river must have >= 4 nodes"
                        );
                        assert!(
                            r.source_pool.rx >= 3.5 && r.source_pool.depth >= 2,
                            "ceiling {ceiling}: river must start at a real source pool"
                        );
                        assert!(
                            r.drains_to_existing || r.terminal_pool.is_some(),
                            "ceiling {ceiling}: river must terminate in a basin/table or dedicated sump"
                        );
                        if r.drains_to_existing {
                            saw_any_existing_term = true;
                        }
                        for w in r.nodes.windows(2) {
                            assert!(
                                w[1].y <= w[0].y,
                                "ceiling {ceiling}: subterranean river flowed uphill ({} -> {})",
                                w[0].y,
                                w[1].y
                            );
                            if w[0].y - w[1].y >= 2 {
                                saw_any_cascade = true;
                            }
                        }
                        assert!(
                            r.min_x >= reg_min_x && r.max_x <= reg_max_x && r.min_z >= reg_min_z && r.max_z <= reg_max_z,
                            "ceiling {ceiling}: river AABB ({}..{}, {}..{}) exceeded ±128 of region ({rx},{rz})",
                            r.min_x,
                            r.max_x,
                            r.min_z,
                            r.max_z
                        );
                    }
                }
            }
            assert!(
                water_count > 0 && lava_count > 0,
                "ceiling {ceiling}: expected both water ({water_count}) and lava ({lava_count}) subterranean rivers"
            );
        }

        assert!(
            saw_any_existing_term,
            "expected at least one subterranean river draining to an existing basin or deep fluid table"
        );
        assert!(
            saw_any_cascade,
            "expected at least one subterranean waterfall/lavafall cascade (drop >= 2)"
        );

        // Generated chunk integrity audit across 4x4 patch at default 2K ceiling.
        let mut chunks: std::collections::HashMap<(i32, i32), VoxelChunk> =
            std::collections::HashMap::new();
        let is_reactive = |id: u16| {
            crate::world::is_water_block(id)
                || id == BLOCK_ICE
                || crate::world::is_crude_oil_block(id)
        };
        let mut floating_fluids = 0usize;
        let mut uncooled_in_chunk = 0usize;
        for cz in 1..=4 {
            for cx in 1..=4 {
                let chunk = generate_chunk(42_026, cx, cz);
                for (sy, sec) in chunk.iter_sections() {
                    if !sec.contains_block_by(&crate::fluids::is_fluid_block) {
                        continue;
                    }
                    let y0 = (sy as usize) * SECTION_SIZE_Y;
                    let is_uniform = matches!(sec, ChunkSection::Uniform(_));
                    for ry in 0..SECTION_SIZE_Y {
                        let wy = y0 + ry;
                        if wy <= 1 || wy + 1 >= CHUNK_SIZE_Y {
                            continue;
                        }
                        for lz in 0..CHUNK_SIZE_Z {
                            for lx in 0..CHUNK_SIZE_X {
                                if is_uniform
                                    && ry > 0
                                    && ry + 1 < SECTION_SIZE_Y
                                    && lx > 0
                                    && lx + 1 < CHUNK_SIZE_X
                                    && lz > 0
                                    && lz + 1 < CHUNK_SIZE_Z
                                {
                                    continue;
                                }
                                let b = sec.get(lx, ry, lz);
                                if !crate::fluids::is_fluid_block(b) {
                                    continue;
                                }
                                if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                                    floating_fluids += 1;
                                }
                                if crate::world::is_lava_block(b) {
                                    let mut touches = is_reactive(chunk.get(lx, wy - 1, lz))
                                        || is_reactive(chunk.get(lx, wy + 1, lz));
                                    if !touches && lx > 0 {
                                        touches = is_reactive(chunk.get(lx - 1, wy, lz));
                                    }
                                    if !touches && lx + 1 < CHUNK_SIZE_X {
                                        touches = is_reactive(chunk.get(lx + 1, wy, lz));
                                    }
                                    if !touches && lz > 0 {
                                        touches = is_reactive(chunk.get(lx, wy, lz - 1));
                                    }
                                    if !touches && lz + 1 < CHUNK_SIZE_Z {
                                        touches = is_reactive(chunk.get(lx, wy, lz + 1));
                                    }
                                    if touches {
                                        uncooled_in_chunk += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                chunks.insert((cx, cz), chunk);
            }
        }
        let mut uncooled_cross_chunk = 0usize;
        for cz in 1..=4 {
            for cx in 1..=4 {
                let c_a = &chunks[&(cx, cz)];
                if let Some(c_x) = chunks.get(&(cx + 1, cz)) {
                    for wy in 2..CHUNK_SIZE_Y - 1 {
                        for lz in 0..CHUNK_SIZE_Z {
                            let ba = c_a.get(CHUNK_SIZE_X - 1, wy, lz);
                            let bb = c_x.get(0, wy, lz);
                            if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                || (crate::world::is_lava_block(bb) && is_reactive(ba))
                            {
                                uncooled_cross_chunk += 1;
                            }
                        }
                    }
                }
                if let Some(c_z) = chunks.get(&(cx, cz + 1)) {
                    for wy in 2..CHUNK_SIZE_Y - 1 {
                        for lx in 0..CHUNK_SIZE_X {
                            let ba = c_a.get(lx, wy, CHUNK_SIZE_Z - 1);
                            let bb = c_z.get(lx, wy, 0);
                            if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                || (crate::world::is_lava_block(bb) && is_reactive(ba))
                            {
                                uncooled_cross_chunk += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            floating_fluids, 0,
            "no generated fluid may float over open cave air"
        );
        assert_eq!(
            uncooled_in_chunk, 0,
            "no uncooled in-chunk lava contacts allowed"
        );
        assert_eq!(
            uncooled_cross_chunk, 0,
            "no uncooled cross-chunk lava contacts allowed"
        );
    }

    #[test]
    fn subterranean_ribbons_weave_across_ceilings_with_cradles_cascades_and_zero_floating_fluids() {
        assert!(
            generate_region_sub_ribbons(42_026, 0, 1, 1).is_empty(),
            "flat worlds (ceiling 0) must not generate subterranean aqueduct ribbons"
        );

        let is_reactive = |id: u16| {
            crate::world::is_water_block(id)
                || id == BLOCK_ICE
                || crate::world::is_crude_oil_block(id)
        };

        for &ceiling in &[256u32, 1_000, 2_000, 4_000, 10_000] {
            let mut water_ribbons = 0usize;
            let mut lava_ribbons = 0usize;
            let mut saw_undulation = false;
            let mut saw_steep_bend = false;
            let mut saw_cascade = false;
            let mut saw_tall_steep_chute = false;
            let mut saw_tall_vertical_cascade = false;
            let min_chute_span = if ceiling <= 600 { 12 } else { 24 };
            let min_cascade_drop = if ceiling <= 600 { 10 } else { 18 };

            for rz in -1..=1 {
                for rx in -1..=1 {
                    let ribbons = generate_region_sub_ribbons(42_026, ceiling, rx, rz);
                    let reg_min_x = rx * SUB_RIBBON_REGION_SIZE - SUB_RIBBON_REGION_SIZE;
                    let reg_max_x = (rx + 1) * SUB_RIBBON_REGION_SIZE + SUB_RIBBON_REGION_SIZE;
                    let reg_min_z = rz * SUB_RIBBON_REGION_SIZE - SUB_RIBBON_REGION_SIZE;
                    let reg_max_z = (rz + 1) * SUB_RIBBON_REGION_SIZE + SUB_RIBBON_REGION_SIZE;

                    for rib in &ribbons {
                        match rib.kind {
                            SubRiverKind::Water => water_ribbons += 1,
                            SubRiverKind::Lava => lava_ribbons += 1,
                        }
                        assert!(
                            rib.nodes.len() >= 8,
                            "ceiling {ceiling}: ribbon must have >= 8 nodes"
                        );
                        let mut rose = false;
                        let mut fell = false;
                        let mut steep_segs = 0usize;
                        let mut node_min_y = i32::MAX;
                        let mut node_max_y = i32::MIN;
                        for n in &rib.nodes {
                            node_min_y = node_min_y.min(n.y);
                            node_max_y = node_max_y.max(n.y);
                        }
                        for w in rib.nodes.windows(2) {
                            let dy = w[1].y - w[0].y;
                            assert!(
                                dy.abs() <= 3,
                                "ceiling {ceiling}: ribbon step delta must stay <= 3 blocks, got {} -> {}",
                                w[0].y,
                                w[1].y
                            );
                            if dy.abs() >= 2 {
                                saw_steep_bend = true;
                                steep_segs += 1;
                            }
                            if dy > 0 {
                                rose = true;
                            }
                            if dy < 0 {
                                fell = true;
                            }
                        }
                        if node_max_y - node_min_y >= min_chute_span && steep_segs >= 4 {
                            saw_tall_steep_chute = true;
                        }
                        if rose && fell {
                            saw_undulation = true;
                        }
                        for c in &rib.cascades {
                            saw_cascade = true;
                            if c.top_y - c.pool_y >= min_cascade_drop && c.curtain_r >= 1.6 {
                                saw_tall_vertical_cascade = true;
                            }
                            assert!(
                                c.pool_y <= c.top_y - 5,
                                "ceiling {ceiling}: ribbon cascade plunge pool must sit >= 5 blocks below lip"
                            );
                            assert!(
                                point_in_sub_ribbon(rib, c.x, c.pool_y, c.z),
                                "ceiling {ceiling}: point_in_sub_ribbon must include cascade plunge pool"
                            );
                        }
                        assert!(
                            rib.min_x >= reg_min_x
                                && rib.max_x <= reg_max_x
                                && rib.min_z >= reg_min_z
                                && rib.max_z <= reg_max_z,
                            "ceiling {ceiling}: ribbon AABB exceeded ±128 of region ({rx},{rz})"
                        );
                    }
                }
            }

            assert!(
                water_ribbons > 0 && lava_ribbons > 0,
                "ceiling {ceiling}: expected both water ({water_ribbons}) and lava ({lava_ribbons}) ribbons"
            );
            assert!(
                saw_undulation,
                "ceiling {ceiling}: expected at least one undulating ribbon rising and falling"
            );
            assert!(
                saw_steep_bend,
                "ceiling {ceiling}: expected at least one steep ribbon bend (|dy| >= 2)"
            );
            assert!(
                saw_cascade,
                "ceiling {ceiling}: expected at least one ribbon spillover cascade"
            );
            assert!(
                saw_tall_steep_chute,
                "ceiling {ceiling}: expected at least one tall steep chute spanning >= {min_chute_span} blocks with >= 4 steep segments"
            );
            assert!(
                saw_tall_vertical_cascade,
                "ceiling {ceiling}: expected at least one tall vertical cascade dropping >= {min_cascade_drop} blocks with curtain_r >= 1.6"
            );

            // Audit a 2x2 chunk patch at each non-flat ceiling for floating fluids and reactive seams.
            let mut chunks: std::collections::HashMap<(i32, i32), VoxelChunk> =
                std::collections::HashMap::new();
            let mut floating_fluids = 0usize;
            let mut uncooled_in_chunk = 0usize;
            for cz in 5..=6 {
                for cx in 5..=6 {
                    let chunk = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
                    for (sy, sec) in chunk.iter_sections() {
                        if !sec.contains_block_by(&crate::fluids::is_fluid_block) {
                            continue;
                        }
                        let y0 = (sy as usize) * SECTION_SIZE_Y;
                        let is_uniform = matches!(sec, ChunkSection::Uniform(_));
                        for ry in 0..SECTION_SIZE_Y {
                            let wy = y0 + ry;
                            if wy <= 1 || wy + 1 >= CHUNK_SIZE_Y {
                                continue;
                            }
                            for lz in 0..CHUNK_SIZE_Z {
                                for lx in 0..CHUNK_SIZE_X {
                                    if is_uniform
                                        && ry > 0
                                        && ry + 1 < SECTION_SIZE_Y
                                        && lx > 0
                                        && lx + 1 < CHUNK_SIZE_X
                                        && lz > 0
                                        && lz + 1 < CHUNK_SIZE_Z
                                    {
                                        continue;
                                    }
                                    let b = sec.get(lx, ry, lz);
                                    if !crate::fluids::is_fluid_block(b) {
                                        continue;
                                    }
                                    if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                                        floating_fluids += 1;
                                    }
                                    if crate::world::is_lava_block(b) {
                                        let mut touches = is_reactive(chunk.get(lx, wy - 1, lz))
                                            || is_reactive(chunk.get(lx, wy + 1, lz));
                                        if !touches && lx > 0 {
                                            touches = is_reactive(chunk.get(lx - 1, wy, lz));
                                        }
                                        if !touches && lx + 1 < CHUNK_SIZE_X {
                                            touches = is_reactive(chunk.get(lx + 1, wy, lz));
                                        }
                                        if !touches && lz > 0 {
                                            touches = is_reactive(chunk.get(lx, wy, lz - 1));
                                        }
                                        if !touches && lz + 1 < CHUNK_SIZE_Z {
                                            touches = is_reactive(chunk.get(lx, wy, lz + 1));
                                        }
                                        if touches {
                                            uncooled_in_chunk += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    chunks.insert((cx, cz), chunk);
                }
            }
            let mut uncooled_cross_chunk = 0usize;
            for cz in 5..=6 {
                for cx in 5..=6 {
                    let c_a = &chunks[&(cx, cz)];
                    if let Some(c_x) = chunks.get(&(cx + 1, cz)) {
                        for wy in 2..CHUNK_SIZE_Y - 1 {
                            for lz in 0..CHUNK_SIZE_Z {
                                let ba = c_a.get(CHUNK_SIZE_X - 1, wy, lz);
                                let bb = c_x.get(0, wy, lz);
                                if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                    || (crate::world::is_lava_block(bb) && is_reactive(ba))
                                {
                                    uncooled_cross_chunk += 1;
                                }
                            }
                        }
                    }
                    if let Some(c_z) = chunks.get(&(cx, cz + 1)) {
                        for wy in 2..CHUNK_SIZE_Y - 1 {
                            for lx in 0..CHUNK_SIZE_X {
                                let ba = c_a.get(lx, wy, CHUNK_SIZE_Z - 1);
                                let bb = c_z.get(lx, wy, 0);
                                if (crate::world::is_lava_block(ba) && is_reactive(bb))
                                    || (crate::world::is_lava_block(bb) && is_reactive(ba))
                                {
                                    uncooled_cross_chunk += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(
                floating_fluids, 0,
                "ceiling {ceiling}: no ribbon/cave fluid may float over open air"
            );
            assert_eq!(
                uncooled_in_chunk, 0,
                "ceiling {ceiling}: no uncooled in-chunk lava contacts allowed"
            );
            assert_eq!(
                uncooled_cross_chunk, 0,
                "ceiling {ceiling}: no uncooled cross-chunk lava contacts allowed"
            );
        }
    }

    #[test]
    fn deep_surreal_landmarks_generate_geode_moons_monoliths_and_thermal_prism_crossings() {
        assert!(
            generate_region_deep_landmarks(42_026, 0, 1, 1).is_empty(),
            "flat worlds (ceiling 0) must not generate deep surreal landmarks"
        );
        let is_reactive = |id: u16| {
            crate::world::is_water_block(id)
                || id == BLOCK_ICE
                || crate::world::is_crude_oil_block(id)
        };

        for &ceiling in &[256u32, 1_000, 2_000, 4_000, 10_000] {
            let mut saw_geode = None;
            let mut saw_monolith = None;
            let mut saw_ring = None;
            let mut crossings: Vec<DeepLandmarkSpec> = Vec::new();
            for rz in -2..=2 {
                for rx in -2..=2 {
                    for lm in generate_region_deep_landmarks(42_026, ceiling, rx, rz) {
                        let surf_clim = crate::biomes::sample_biome_at(
                            42_026,
                            lm.cx,
                            lm.cz,
                            crate::biomes::builtin_biomes(),
                        )
                        .climate;
                        let surf = crate::world::sample_raw_continental_height_with_ceiling(
                            42_026, ceiling, lm.cx, lm.cz,
                        )
                        .min((CHUNK_SIZE_Y as i32) - 8);
                        let local_biome = sample_cave_biome_at(
                            42_026, ceiling, lm.cx, lm.cy, lm.cz, surf, surf_clim,
                        );
                        assert_eq!(
                            lm.kind,
                            deep_landmark_kind_for_biome(local_biome),
                            "ceiling {ceiling}: deep landmark at ({},{},{}) must match biome {local_biome:?}",
                            lm.cx,
                            lm.cy,
                            lm.cz
                        );
                        match lm.kind {
                            DeepLandmarkKind::GeodeMoon if saw_geode.is_none() => {
                                saw_geode = Some(lm)
                            }
                            DeepLandmarkKind::SlantedMonoliths if saw_monolith.is_none() => {
                                saw_monolith = Some(lm)
                            }
                            DeepLandmarkKind::BuriedAetherRing if saw_ring.is_none() => {
                                saw_ring = Some(lm)
                            }
                            DeepLandmarkKind::ThermalPrismCrossing => crossings.push(lm),
                            _ => {}
                        }
                    }
                }
            }
            assert!(
                saw_geode.is_some()
                    && saw_monolith.is_some()
                    && saw_ring.is_some()
                    && !crossings.is_empty(),
                "ceiling {ceiling}: expected all 4 deep surreal landmark types (geode={}, monolith={}, ring={}, crossings={})",
                saw_geode.is_some(),
                saw_monolith.is_some(),
                saw_ring.is_some(),
                crossings.len()
            );

            if let Some(ring_lm) = saw_ring.as_ref() {
                let cx = ring_lm.cx.div_euclid(CHUNK_SIZE_X as i32);
                let cz = ring_lm.cz.div_euclid(CHUNK_SIZE_Z as i32);
                let chunk = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
                let mut floating = 0usize;
                let mut uncooled = 0usize;
                for wy in (ring_lm.cy - ring_lm.moon_r - 2).max(2)
                    ..=(ring_lm.cy + ring_lm.dome_h + 2).min(CHUNK_SIZE_Y as i32 - 2)
                {
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            let b = chunk.get(lx, wy as usize, lz);
                            if crate::world::is_lava_block(b) {
                                let mut touches = is_reactive(chunk.get(lx, (wy - 1) as usize, lz))
                                    || is_reactive(chunk.get(lx, (wy + 1) as usize, lz));
                                if !touches && lx > 0 {
                                    touches = is_reactive(chunk.get(lx - 1, wy as usize, lz));
                                }
                                if !touches && lx + 1 < CHUNK_SIZE_X {
                                    touches = is_reactive(chunk.get(lx + 1, wy as usize, lz));
                                }
                                if !touches && lz > 0 {
                                    touches = is_reactive(chunk.get(lx, wy as usize, lz - 1));
                                }
                                if !touches && lz + 1 < CHUNK_SIZE_Z {
                                    touches = is_reactive(chunk.get(lx, wy as usize, lz + 1));
                                }
                                if touches {
                                    uncooled += 1;
                                }
                            }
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
                    "ceiling {ceiling}: buried ring in ({cx},{cz}) must have 0 floating fluids"
                );
                assert_eq!(uncooled, 0, "ceiling {ceiling}: buried ring in ({cx},{cz}) must have 0 uncooled lava contacts");
            }

            let mut any_dual_fluid = false;
            for crossing in crossings.iter().take(3) {
                let cx = crossing.cx.div_euclid(CHUNK_SIZE_X as i32);
                let cz = crossing.cz.div_euclid(CHUNK_SIZE_Z as i32);
                let chunk = generate_chunk_with_ceiling(42_026, ceiling, cx, cz);
                let mut floating = 0usize;
                let mut uncooled = 0usize;
                let mut found_water = false;
                let mut found_lava = false;
                for wy in (crossing.cy - 8).max(2)..=(crossing.cy + 6).min(CHUNK_SIZE_Y as i32 - 2)
                {
                    for lz in 0..CHUNK_SIZE_Z {
                        for lx in 0..CHUNK_SIZE_X {
                            let b = chunk.get(lx, wy as usize, lz);
                            if crate::world::is_water_block(b) {
                                found_water = true;
                            }
                            if crate::world::is_lava_block(b) {
                                found_lava = true;
                                let mut touches = is_reactive(chunk.get(lx, (wy - 1) as usize, lz))
                                    || is_reactive(chunk.get(lx, (wy + 1) as usize, lz));
                                if !touches && lx > 0 {
                                    touches = is_reactive(chunk.get(lx - 1, wy as usize, lz));
                                }
                                if !touches && lx + 1 < CHUNK_SIZE_X {
                                    touches = is_reactive(chunk.get(lx + 1, wy as usize, lz));
                                }
                                if !touches && lz > 0 {
                                    touches = is_reactive(chunk.get(lx, wy as usize, lz - 1));
                                }
                                if !touches && lz + 1 < CHUNK_SIZE_Z {
                                    touches = is_reactive(chunk.get(lx, wy as usize, lz + 1));
                                }
                                if touches {
                                    uncooled += 1;
                                }
                            }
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
                    "ceiling {ceiling}: thermal prism crossing in ({cx},{cz}) must have 0 floating fluids"
                );
                assert_eq!(
                    uncooled, 0,
                    "ceiling {ceiling}: thermal prism crossing in ({cx},{cz}) must have 0 uncooled lava contacts"
                );
                any_dual_fluid |= found_water && found_lava;
            }
            assert!(
                any_dual_fluid,
                "ceiling {ceiling}: expected at least one checked Thermal Prism Crossing (out of {}) to contain both live water and lava",
                crossings.len()
            );
        }
    }

    #[test]
    fn precursor_metro_vaults_and_kin_genesis_chambers_generate_cleanly() {
        let seed = 42_026_u64;
        let ceiling = 2_000_u32;
        let mut saw_metro = None;
        let mut saw_genesis = None;
        for rz in -8..=8 {
            for rx in -8..=8 {
                for lm in generate_region_deep_landmarks(seed, ceiling, rx, rz) {
                    match lm.kind {
                        DeepLandmarkKind::CollapsedMetroVault if saw_metro.is_none() => {
                            saw_metro = Some(lm)
                        }
                        DeepLandmarkKind::KinGenesisChamber if saw_genesis.is_none() => {
                            saw_genesis = Some(lm)
                        }
                        _ => {}
                    }
                }
            }
        }
        let is_reactive = |b: u16| {
            crate::world::is_water_block(b) || b == BLOCK_ICE || crate::world::is_crude_oil_block(b)
        };
        for (label, lm) in [
            (
                "CollapsedMetroVault",
                saw_metro.expect("expected a CollapsedMetroVault"),
            ),
            (
                "KinGenesisChamber",
                saw_genesis.expect("expected a KinGenesisChamber"),
            ),
        ] {
            let cx0 = lm.min_x.div_euclid(CHUNK_SIZE_X as i32);
            let cx1 = lm.max_x.div_euclid(CHUNK_SIZE_X as i32);
            let cz0 = lm.min_z.div_euclid(CHUNK_SIZE_Z as i32);
            let cz1 = lm.max_z.div_euclid(CHUNK_SIZE_Z as i32);
            let mut fc = 0usize;
            let mut al = 0usize;
            let mut sc = 0usize;
            let mut floating = 0usize;
            let mut uncooled = 0usize;
            for cz in cz0..=cz1 {
                for cx in cx0..=cx1 {
                    let ch = generate_chunk_with_ceiling(seed, ceiling, cx, cz);
                    for wy in lm.min_y.max(2)..=lm.max_y.min(CHUNK_SIZE_Y as i32 - 2) {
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
                                if crate::world::is_lava_block(b) {
                                    let mut touches =
                                        is_reactive(ch.get(lx, (wy - 1) as usize, lz))
                                            || is_reactive(ch.get(lx, (wy + 1) as usize, lz));
                                    if !touches && lx > 0 {
                                        touches = is_reactive(ch.get(lx - 1, wy as usize, lz));
                                    }
                                    if !touches && lx + 1 < CHUNK_SIZE_X {
                                        touches = is_reactive(ch.get(lx + 1, wy as usize, lz));
                                    }
                                    if !touches && lz > 0 {
                                        touches = is_reactive(ch.get(lx, wy as usize, lz - 1));
                                    }
                                    if !touches && lz + 1 < CHUNK_SIZE_Z {
                                        touches = is_reactive(ch.get(lx, wy as usize, lz + 1));
                                    }
                                    if touches {
                                        uncooled += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(
                fc > 0 && al > 0 && sc > 0,
                "{label} missing Precursor materials (fc={fc}, al={al}, sc={sc})"
            );
            assert_eq!(floating, 0, "{label} must have 0 floating fluids");
            assert_eq!(uncooled, 0, "{label} must have 0 uncooled lava contacts");
        }
    }
}
