//! Aquatic biome catalog, deterministic classification, seabed palettes, and compass search
//! across Oceans, Seas, Lakes, and Grand Rivers.
//!
//! All queries depend strictly on world coordinates `(world_seed, world_ceiling, wx, wz)` so
//! chunk generation, underwater fog, cartographic maps, Horizon LODs, and the Biome Dictionary
//! agree seamlessly across chunk borders and threads.

use crate::biomes::{builtin_biomes, sample_biome_at, sample_climate_at};
use crate::volcano::volcanic_region_hazard;
use crate::waterways::sample_river_at_with_ceiling;
use crate::world::{
    clamp_world_ceiling, is_inland_lake_at, ocean_depth_amp_for_ceiling,
    sample_surface_and_bed_with_biomes_and_rivers_and_ceiling, sea_level_for_ceiling,
    BLOCK_AETHERIUM_ORE, BLOCK_AETHER_CRYSTAL, BLOCK_AETHER_GLASS, BLOCK_AMBER_RESIN,
    BLOCK_CAVERN_MOSS, BLOCK_COPPER_ORE, BLOCK_DESERT_SAND, BLOCK_DRIPSTONE, BLOCK_FERROCRETE,
    BLOCK_GLOW_LICHEN, BLOCK_MAGMA_CRUST, BLOCK_MUD_PEAT, BLOCK_OBSIDIAN_GLASS,
    BLOCK_PERMAFROST_TURF, BLOCK_PRECURSOR_ALLOY, BLOCK_PRECURSOR_PAVING, BLOCK_RICH_LOAM,
    BLOCK_RIVER_GRAVEL, BLOCK_SALT_CRYSTAL, BLOCK_SANDSTONE_CARVED, BLOCK_STORM_SLATE,
    BLOCK_SULFUR_CRUST, BLOCK_SURGE_CONDUIT, BLOCK_VOLCANIC_BASALT, BLOCK_WATER,
};
use content_loader::{BiomeClimate, BiomeDefPack};
use serde::{Deserialize, Serialize};

/// Broad hydrological category of an [`AquaticBiome`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WaterBodyKind {
    Ocean,
    Sea,
    Lake,
    River,
}

impl WaterBodyKind {
    /// Human-readable label shown in HUD tags and the Biome Dictionary.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ocean => "Ocean",
            Self::Sea => "Sea",
            Self::Lake => "Lake",
            Self::River => "River",
        }
    }
}

/// Complete set of 20 built-in aquatic biomes spanning Oceans, Seas, Lakes, and Rivers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AquaticBiome {
    // Oceans (4)
    SapphireOpenOcean,
    AbyssalBiolumeTrench,
    HydrothermalVentAbyss,
    SunkenConduitTrench,
    // Seas (9)
    SunlitPrismReef,
    EmeraldKelpForest,
    PolarPackIceSea,
    TwilightGlassSea,
    SunkenClockworkShoals,
    DrownedArcologyDistrict,
    AzureAtollLagoon,
    AetherBrineInlandSea,
    SargassoAmberSea,
    // Lakes (4)
    MirrorAlpineTarn,
    LuminousLotusLake,
    GeothermalMineralLake,
    SunkenCypressFen,
    // Rivers (3)
    GrandAlluvialRiver,
    EmeraldGorgeRiver,
    TidalMangroveEstuary,
}

impl AquaticBiome {
    /// Ordered slice of all 20 aquatic biomes.
    pub const ALL: [Self; 20] = [
        Self::SapphireOpenOcean,
        Self::AbyssalBiolumeTrench,
        Self::HydrothermalVentAbyss,
        Self::SunkenConduitTrench,
        Self::SunlitPrismReef,
        Self::EmeraldKelpForest,
        Self::PolarPackIceSea,
        Self::TwilightGlassSea,
        Self::SunkenClockworkShoals,
        Self::DrownedArcologyDistrict,
        Self::AzureAtollLagoon,
        Self::AetherBrineInlandSea,
        Self::SargassoAmberSea,
        Self::MirrorAlpineTarn,
        Self::LuminousLotusLake,
        Self::GeothermalMineralLake,
        Self::SunkenCypressFen,
        Self::GrandAlluvialRiver,
        Self::EmeraldGorgeRiver,
        Self::TidalMangroveEstuary,
    ];

    /// Static metadata record for this aquatic biome.
    #[inline]
    pub const fn def(self) -> &'static AquaticBiomeDef {
        &AQUATIC_BIOME_DEFS[self as usize]
    }

    #[inline]
    pub const fn id(self) -> &'static str {
        self.def().id
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        self.def().name
    }

    #[inline]
    pub const fn body(self) -> WaterBodyKind {
        self.def().body
    }

    /// Resolves an aquatic biome from its namespaced ID (e.g. `"aetherwork:sunlit_prism_reef"`).
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|b| b.id() == id)
    }
}

/// Static visual, thermal, cartographic, and underwater-fog metadata for an [`AquaticBiome`].
#[derive(Debug, Clone, Copy)]
pub struct AquaticBiomeDef {
    pub id: &'static str,
    pub name: &'static str,
    pub body: WaterBodyKind,
    pub temperature_c: f32,
    pub map_shallow_rgb: [f32; 3],
    pub map_deep_rgb: [f32; 3],
    pub underwater_fog_shallow_rgb: [f32; 3],
    pub underwater_fog_deep_rgb: [f32; 3],
    /// Extinction multiplier applied to submerged water fog rate (`< 1.0` = clearer, `> 1.0` = murkier).
    pub underwater_clarity_mult: f32,
    pub description: &'static str,
}

/// Complete declarative table indexed by `AquaticBiome as usize`.
pub const AQUATIC_BIOME_DEFS: [AquaticBiomeDef; 20] = [
    // --- OCEANS (4) ---
    AquaticBiomeDef {
        id: "aetherwork:sapphire_open_ocean",
        name: "Sapphire Open Ocean",
        body: WaterBodyKind::Ocean,
        temperature_c: 13.0,
        map_shallow_rgb: [0.10, 0.44, 0.72],
        map_deep_rgb: [0.03, 0.14, 0.42],
        underwater_fog_shallow_rgb: [0.04, 0.24, 0.44],
        underwater_fog_deep_rgb: [0.01, 0.04, 0.14],
        underwater_clarity_mult: 1.0,
        description: "Vast blue swells rolling over slate abyssal plains and scattered seamounts.",
    },
    AquaticBiomeDef {
        id: "aetherwork:abyssal_biolume_trench",
        name: "Abyssal Biolume Trench",
        body: WaterBodyKind::Ocean,
        temperature_c: 4.0,
        map_shallow_rgb: [0.05, 0.22, 0.48],
        map_deep_rgb: [0.02, 0.06, 0.20],
        underwater_fog_shallow_rgb: [0.02, 0.14, 0.30],
        underwater_fog_deep_rgb: [0.01, 0.03, 0.09],
        underwater_clarity_mult: 1.24,
        description: "Crushing indigo ocean chasms lit by glowing sea-anemones and drifting Aether crystals.",
    },
    AquaticBiomeDef {
        id: "aetherwork:hydrothermal_vent_abyss",
        name: "Hydrothermal Vent Abyss",
        body: WaterBodyKind::Ocean,
        temperature_c: 28.0,
        map_shallow_rgb: [0.18, 0.30, 0.44],
        map_deep_rgb: [0.08, 0.08, 0.16],
        underwater_fog_shallow_rgb: [0.10, 0.18, 0.24],
        underwater_fog_deep_rgb: [0.06, 0.04, 0.06],
        underwater_clarity_mult: 1.18,
        description: "Volcanic ocean depths bristling with sulfur-ringed black-smoker chimneys and glowing vents.",
    },
    AquaticBiomeDef {
        id: "aetherwork:sunken_conduit_trench",
        name: "Sunken Conduit Trench",
        body: WaterBodyKind::Ocean,
        temperature_c: 6.5,
        map_shallow_rgb: [0.09, 0.28, 0.44],
        map_deep_rgb: [0.03, 0.09, 0.20],
        underwater_fog_shallow_rgb: [0.04, 0.20, 0.30],
        underwater_fog_deep_rgb: [0.01, 0.05, 0.11],
        underwater_clarity_mult: 1.08,
        description: "Deep ocean trenches laced with half-buried Precursor alloy trunk cables and pulsing surge conduits.",
    },
    // --- SEAS (9) ---
    AquaticBiomeDef {
        id: "aetherwork:sunlit_prism_reef",
        name: "Sunlit Prism Reef",
        body: WaterBodyKind::Sea,
        temperature_c: 25.5,
        map_shallow_rgb: [0.22, 0.80, 0.82],
        map_deep_rgb: [0.10, 0.50, 0.72],
        underwater_fog_shallow_rgb: [0.09, 0.42, 0.50],
        underwater_fog_deep_rgb: [0.02, 0.14, 0.26],
        underwater_clarity_mult: 0.72,
        description: "Crystal-clear turquoise shallows teeming with crystalline prism coral mounds and seagrass.",
    },
    AquaticBiomeDef {
        id: "aetherwork:emerald_kelp_forest",
        name: "Emerald Kelp Forest",
        body: WaterBodyKind::Sea,
        temperature_c: 13.5,
        map_shallow_rgb: [0.14, 0.56, 0.50],
        map_deep_rgb: [0.05, 0.28, 0.34],
        underwater_fog_shallow_rgb: [0.05, 0.30, 0.28],
        underwater_fog_deep_rgb: [0.01, 0.10, 0.12],
        underwater_clarity_mult: 0.96,
        description: "Towering underwater canopies of swaying Aether Kelp rooted in gravel and rich loam.",
    },
    AquaticBiomeDef {
        id: "aetherwork:polar_pack_ice_sea",
        name: "Polar Pack-Ice Sea",
        body: WaterBodyKind::Sea,
        temperature_c: -6.0,
        map_shallow_rgb: [0.46, 0.72, 0.88],
        map_deep_rgb: [0.14, 0.32, 0.54],
        underwater_fog_shallow_rgb: [0.08, 0.28, 0.44],
        underwater_fog_deep_rgb: [0.02, 0.08, 0.18],
        underwater_clarity_mult: 0.88,
        description: "Frigid northern seas fractured into drifting ice floes, deep leads, and vaulted sea arches.",
    },
    AquaticBiomeDef {
        id: "aetherwork:twilight_glass_sea",
        name: "Twilight Glass Sea",
        body: WaterBodyKind::Sea,
        temperature_c: 16.0,
        map_shallow_rgb: [0.22, 0.50, 0.78],
        map_deep_rgb: [0.12, 0.20, 0.46],
        underwater_fog_shallow_rgb: [0.07, 0.22, 0.44],
        underwater_fog_deep_rgb: [0.03, 0.06, 0.20],
        underwater_clarity_mult: 0.80,
        description: "Otherworldly indigo shelves inlaid with obsidian glass veins, aether-glass shoals, and glowing flora.",
    },
    AquaticBiomeDef {
        id: "aetherwork:sunken_clockwork_shoals",
        name: "Sunken Clockwork Shoals",
        body: WaterBodyKind::Sea,
        temperature_c: 17.5,
        map_shallow_rgb: [0.34, 0.58, 0.64],
        map_deep_rgb: [0.14, 0.30, 0.40],
        underwater_fog_shallow_rgb: [0.08, 0.28, 0.34],
        underwater_fog_deep_rgb: [0.03, 0.10, 0.16],
        underwater_clarity_mult: 0.94,
        description: "Shallow sandstone terraces studded with oxidized copper seams and tilted monumental brass tidal rings.",
    },
    AquaticBiomeDef {
        id: "aetherwork:drowned_arcology_district",
        name: "Drowned Arcology District",
        body: WaterBodyKind::Sea,
        temperature_c: 16.0,
        map_shallow_rgb: [0.22, 0.50, 0.56],
        map_deep_rgb: [0.09, 0.24, 0.34],
        underwater_fog_shallow_rgb: [0.06, 0.26, 0.32],
        underwater_fog_deep_rgb: [0.02, 0.09, 0.14],
        underwater_clarity_mult: 0.94,
        description: "Submerged pre-Surge city blocks where coral and kelp drape cracked plazas and shattered glass towers.",
    },
    AquaticBiomeDef {
        id: "aetherwork:azure_atoll_lagoon",
        name: "Azure Atoll Lagoon",
        body: WaterBodyKind::Sea,
        temperature_c: 26.5,
        map_shallow_rgb: [0.28, 0.84, 0.88],
        map_deep_rgb: [0.12, 0.56, 0.78],
        underwater_fog_shallow_rgb: [0.10, 0.46, 0.54],
        underwater_fog_deep_rgb: [0.03, 0.18, 0.30],
        underwater_clarity_mult: 0.70,
        description: "Sun-bleached crescent sandbars encircling radiant coral lagoons and calm turquoise pools.",
    },
    AquaticBiomeDef {
        id: "aetherwork:aether_brine_inland_sea",
        name: "Aether Brine Sea",
        body: WaterBodyKind::Sea,
        temperature_c: 23.0,
        map_shallow_rgb: [0.46, 0.82, 0.84],
        map_deep_rgb: [0.18, 0.52, 0.66],
        underwater_fog_shallow_rgb: [0.14, 0.42, 0.48],
        underwater_fog_deep_rgb: [0.05, 0.16, 0.24],
        underwater_clarity_mult: 0.76,
        description: "Hypersaline mirror seas encrusted with gleaming halite terraces and crystalline salt spires.",
    },
    AquaticBiomeDef {
        id: "aetherwork:sargasso_amber_sea",
        name: "Sargasso Amber Sea",
        body: WaterBodyKind::Sea,
        temperature_c: 22.0,
        map_shallow_rgb: [0.26, 0.62, 0.52],
        map_deep_rgb: [0.10, 0.32, 0.38],
        underwater_fog_shallow_rgb: [0.10, 0.32, 0.28],
        underwater_fog_deep_rgb: [0.03, 0.12, 0.14],
        underwater_clarity_mult: 1.06,
        description: "Calm gyres blanketed in amber-flecked kelp rafts, floating lotus beds, and fossil resin shoals.",
    },
    // --- LAKES (4) ---
    AquaticBiomeDef {
        id: "aetherwork:mirror_alpine_tarn",
        name: "Mirror Alpine Tarn",
        body: WaterBodyKind::Lake,
        temperature_c: 6.5,
        map_shallow_rgb: [0.28, 0.72, 0.88],
        map_deep_rgb: [0.08, 0.36, 0.64],
        underwater_fog_shallow_rgb: [0.08, 0.34, 0.48],
        underwater_fog_deep_rgb: [0.02, 0.10, 0.22],
        underwater_clarity_mult: 0.68,
        description: "Glacial-clear highland basins mirroring sky-peaks over polished slate and river gravel.",
    },
    AquaticBiomeDef {
        id: "aetherwork:luminous_lotus_lake",
        name: "Luminous Lotus Lake",
        body: WaterBodyKind::Lake,
        temperature_c: 19.5,
        map_shallow_rgb: [0.22, 0.68, 0.64],
        map_deep_rgb: [0.08, 0.40, 0.52],
        underwater_fog_shallow_rgb: [0.07, 0.34, 0.36],
        underwater_fog_deep_rgb: [0.02, 0.12, 0.18],
        underwater_clarity_mult: 0.84,
        description: "Tranquil inland lakes dappled with floating Sun-Lotus Pads, seagrass meadows, and mossy beds.",
    },
    AquaticBiomeDef {
        id: "aetherwork:geothermal_mineral_lake",
        name: "Geothermal Mineral Lake",
        body: WaterBodyKind::Lake,
        temperature_c: 33.0,
        map_shallow_rgb: [0.34, 0.78, 0.70],
        map_deep_rgb: [0.16, 0.42, 0.44],
        underwater_fog_shallow_rgb: [0.12, 0.34, 0.30],
        underwater_fog_deep_rgb: [0.05, 0.14, 0.14],
        underwater_clarity_mult: 1.04,
        description: "Steaming travertine and sulfur-rimmed lakes heated by submerged hydrothermal vent chimneys.",
    },
    AquaticBiomeDef {
        id: "aetherwork:sunken_cypress_fen",
        name: "Sunken Cypress Fen",
        body: WaterBodyKind::Lake,
        temperature_c: 18.0,
        map_shallow_rgb: [0.22, 0.48, 0.42],
        map_deep_rgb: [0.09, 0.24, 0.24],
        underwater_fog_shallow_rgb: [0.07, 0.22, 0.18],
        underwater_fog_deep_rgb: [0.02, 0.08, 0.08],
        underwater_clarity_mult: 1.30,
        description: "Misty peat-bedded backwaters tangled with shoreline drift-roots, storm reeds, and lotus clusters.",
    },
    // --- RIVERS (3) ---
    AquaticBiomeDef {
        id: "aetherwork:grand_alluvial_river",
        name: "Grand Alluvial River",
        body: WaterBodyKind::River,
        temperature_c: 16.5,
        map_shallow_rgb: [0.22, 0.68, 0.86],
        map_deep_rgb: [0.08, 0.40, 0.66],
        underwater_fog_shallow_rgb: [0.07, 0.32, 0.44],
        underwater_fog_deep_rgb: [0.02, 0.12, 0.22],
        underwater_clarity_mult: 0.86,
        description: "Broad meandering trunk rivers cutting wide sand-and-gravel channels toward the sea.",
    },
    AquaticBiomeDef {
        id: "aetherwork:emerald_gorge_river",
        name: "Emerald Gorge River",
        body: WaterBodyKind::River,
        temperature_c: 11.5,
        map_shallow_rgb: [0.20, 0.74, 0.78],
        map_deep_rgb: [0.07, 0.44, 0.58],
        underwater_fog_shallow_rgb: [0.06, 0.34, 0.38],
        underwater_fog_deep_rgb: [0.02, 0.12, 0.18],
        underwater_clarity_mult: 0.74,
        description: "Brisk highland rivers tumbling through cool slate and mossy boulder corridors.",
    },
    AquaticBiomeDef {
        id: "aetherwork:tidal_mangrove_estuary",
        name: "Tidal Mangrove Estuary",
        body: WaterBodyKind::River,
        temperature_c: 24.5,
        map_shallow_rgb: [0.24, 0.70, 0.74],
        map_deep_rgb: [0.10, 0.42, 0.56],
        underwater_fog_shallow_rgb: [0.08, 0.32, 0.36],
        underwater_fog_deep_rgb: [0.03, 0.12, 0.18],
        underwater_clarity_mult: 1.02,
        description: "Wide tidal river mouths where fresh water meets warm coastal sandbars, roots, and coral patches.",
    },
];

#[inline]
fn aquatic_hash_2d(seed: u64, ix: i32, iz: i32) -> f64 {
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
fn aquatic_smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn aquatic_noise_2d(seed: u64, x: f64, z: f64) -> f64 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = aquatic_smoothstep(x - (ix as f64));
    let fz = aquatic_smoothstep(z - (iz as f64));
    let v00 = aquatic_hash_2d(seed, ix, iz);
    let v10 = aquatic_hash_2d(seed, ix + 1, iz);
    let v01 = aquatic_hash_2d(seed, ix, iz + 1);
    let v11 = aquatic_hash_2d(seed, ix + 1, iz + 1);
    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fz
}

/// Pure world-coordinate aquatic biome classification across Oceans, Seas, Lakes, and Rivers.
#[allow(clippy::too_many_arguments)]
pub fn sample_aquatic_biome_at(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    floor_y: i32,
    water_top_y: i32,
    is_river: bool,
    river_stream_strength: f32,
    river_half_width: f32,
) -> AquaticBiome {
    let ceiling = clamp_world_ceiling(world_ceiling);
    let sea_level = sea_level_for_ceiling(ceiling);
    let depth = (water_top_y - floor_y).max(0) as f64;
    let ocean_amp = ocean_depth_amp_for_ceiling(ceiling).max(24.0);
    let shallow_thresh = (ocean_amp * 0.14).clamp(8.0, 48.0);
    let deep_thresh = (ocean_amp * 0.48).clamp(24.0, 260.0);

    let (temp_c, humidity) = sample_climate_at(world_seed, wx, wz);
    let fx = wx as f64;
    let fz = wz as f64;
    let warp_x =
        (aquatic_noise_2d(world_seed ^ 0xA0A1_0001, fx * 0.0045, fz * 0.0045) - 0.5) * 44.0;
    let warp_z = (aquatic_noise_2d(
        world_seed ^ 0xA0A1_0002,
        fx * 0.0045 + 19.3,
        fz * 0.0045 - 23.7,
    ) - 0.5)
        * 44.0;
    let sx = fx + warp_x;
    let sz = fz + warp_z;
    let variety = aquatic_noise_2d(world_seed ^ 0xA0A1_1111, sx * 0.0021, sz * 0.0021);
    let exotic = aquatic_noise_2d(
        world_seed ^ 0xA0A1_2222,
        sx * 0.0018 + 37.0,
        sz * 0.0018 - 13.0,
    );
    let volcanic = volcanic_region_hazard(world_seed, wx, wz);

    // 1. Rivers (flowing channels and tidal estuary mouths)
    if is_river && river_stream_strength > 0.08 {
        if water_top_y <= sea_level + 1 && river_stream_strength < 0.78 && temp_c >= 15.0 {
            return AquaticBiome::TidalMangroveEstuary;
        }
        if water_top_y >= sea_level + 14
            || temp_c < 9.5
            || (river_half_width < 6.5 && variety > 0.58)
        {
            return AquaticBiome::EmeraldGorgeRiver;
        }
        return AquaticBiome::GrandAlluvialRiver;
    }

    // 2. Lakes (river terminal lakes, Great Inland Lake basins, or elevated freshwater basins)
    let is_lake_basin = (is_river && river_stream_strength <= 0.08)
        || water_top_y > sea_level
        || is_inland_lake_at(world_seed, ceiling, wx, wz);
    if is_lake_basin {
        if temp_c < 8.5 || water_top_y >= sea_level + 18 {
            return AquaticBiome::MirrorAlpineTarn;
        }
        if volcanic >= 0.55 || (volcanic >= 0.20 && exotic > 0.72) {
            return AquaticBiome::GeothermalMineralLake;
        }
        if humidity > 0.68 && variety < 0.48 {
            return AquaticBiome::SunkenCypressFen;
        }
        return AquaticBiome::LuminousLotusLake;
    }

    // 3. Polar pack-ice seas (cold climates override depth down to shelf edge)
    if temp_c <= 2.5 && depth <= deep_thresh * 1.45 {
        return AquaticBiome::PolarPackIceSea;
    }

    // 4. Deep ocean strata
    if depth >= deep_thresh {
        if volcanic >= 0.35 || exotic > 0.78 {
            return AquaticBiome::HydrothermalVentAbyss;
        }
        if variety < 0.38 || (temp_c < 14.0 && exotic > 0.48 && exotic <= 0.56) {
            return AquaticBiome::AbyssalBiolumeTrench;
        }
        if exotic > 0.56 && exotic <= 0.78 && variety >= 0.38 {
            return AquaticBiome::SunkenConduitTrench;
        }
        return AquaticBiome::SapphireOpenOcean;
    }

    // 5. Shallow & mid-depth seas
    if depth <= shallow_thresh {
        if temp_c >= 20.0 {
            if exotic > 0.68 && variety > 0.46 {
                return AquaticBiome::AzureAtollLagoon;
            }
            if humidity < 0.38 || (variety < 0.24 && exotic < 0.50) {
                return AquaticBiome::AetherBrineInlandSea;
            }
            if variety > 0.60 && humidity > 0.55 {
                return AquaticBiome::SargassoAmberSea;
            }
            return AquaticBiome::SunlitPrismReef;
        }
        if variety < 0.30 && exotic > 0.58 {
            return AquaticBiome::SunkenClockworkShoals;
        }
        if (0.30..0.52).contains(&variety) && exotic > 0.58 {
            return AquaticBiome::DrownedArcologyDistrict;
        }
        if exotic > 0.70 {
            return AquaticBiome::TwilightGlassSea;
        }
        if humidity < 0.30 && variety > 0.55 {
            return AquaticBiome::AetherBrineInlandSea;
        }
        if variety > 0.66 {
            return AquaticBiome::SargassoAmberSea;
        }
        return AquaticBiome::EmeraldKelpForest;
    }

    // Mid-depth transition between shelf seas and open ocean
    if temp_c >= 21.0 && variety > 0.62 {
        return AquaticBiome::SargassoAmberSea;
    }
    if (0.30..0.52).contains(&variety) && exotic > 0.58 {
        return AquaticBiome::DrownedArcologyDistrict;
    }
    if exotic > 0.72 && variety < 0.52 {
        return AquaticBiome::TwilightGlassSea;
    }
    if variety < 0.28 {
        return AquaticBiome::SunkenClockworkShoals;
    }
    if variety < 0.58 {
        return AquaticBiome::EmeraldKelpForest;
    }
    AquaticBiome::SapphireOpenOcean
}

/// Resolves the organic seabed, lakebed, or riverbed voxel block for `biome`.
pub fn resolve_aquatic_floor_block(
    world_seed: u64,
    wx: i32,
    wz: i32,
    floor_y: i32,
    water_top_y: i32,
    biome: AquaticBiome,
) -> u16 {
    let n = aquatic_noise_2d(
        world_seed ^ 0xB3D0_7711,
        (wx as f64) * 0.11,
        (wz as f64) * 0.11,
    );
    let patch = aquatic_noise_2d(
        world_seed ^ 0xB3D0_9933,
        (wx as f64) * 0.045 + 11.7,
        (wz as f64) * 0.045 - 8.3,
    );
    let h = aquatic_hash_2d(world_seed ^ 0xB3D0_55AA, wx, wz);
    let depth = (water_top_y - floor_y).max(0);

    match biome {
        AquaticBiome::SapphireOpenOcean => {
            if depth <= 10 && n > 0.42 {
                BLOCK_RIVER_GRAVEL
            } else if patch > 0.72 && n > 0.55 {
                BLOCK_DESERT_SAND
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::AbyssalBiolumeTrench => {
            if patch > 0.74 && h > 0.90 {
                BLOCK_AETHERIUM_ORE
            } else if n > 0.68 {
                BLOCK_OBSIDIAN_GLASS
            } else if n < 0.24 {
                BLOCK_CAVERN_MOSS
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::HydrothermalVentAbyss => {
            if patch > 0.70 && n > 0.62 {
                BLOCK_SULFUR_CRUST
            } else if n > 0.80 && h > 0.72 {
                BLOCK_MAGMA_CRUST
            } else if n < 0.28 {
                BLOCK_STORM_SLATE
            } else {
                BLOCK_VOLCANIC_BASALT
            }
        }
        AquaticBiome::SunlitPrismReef => {
            if patch > 0.72 && n > 0.56 {
                BLOCK_SANDSTONE_CARVED
            } else if n > 0.84 && h > 0.72 {
                BLOCK_GLOW_LICHEN
            } else {
                BLOCK_DESERT_SAND
            }
        }
        AquaticBiome::EmeraldKelpForest => {
            if patch > 0.62 && n > 0.45 {
                BLOCK_RICH_LOAM
            } else if n < 0.30 {
                BLOCK_DESERT_SAND
            } else {
                BLOCK_RIVER_GRAVEL
            }
        }
        AquaticBiome::PolarPackIceSea => {
            if depth <= 8 && n > 0.58 {
                BLOCK_PERMAFROST_TURF
            } else if n > 0.36 {
                BLOCK_RIVER_GRAVEL
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::TwilightGlassSea => {
            if patch > 0.72 && n > 0.64 {
                BLOCK_AETHER_GLASS
            } else if n > 0.78 && h > 0.82 {
                BLOCK_AETHER_CRYSTAL
            } else if n > 0.42 {
                BLOCK_OBSIDIAN_GLASS
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::SunkenClockworkShoals => {
            if patch > 0.76 && h > 0.84 {
                BLOCK_COPPER_ORE
            } else if n > 0.52 {
                BLOCK_SANDSTONE_CARVED
            } else if n > 0.28 {
                BLOCK_RIVER_GRAVEL
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::DrownedArcologyDistrict => {
            let on_lane = wx.rem_euclid(16) < 4 || wz.rem_euclid(16) < 4;
            if on_lane && n > 0.24 {
                BLOCK_PRECURSOR_PAVING
            } else if patch > 0.68 && h > 0.82 {
                BLOCK_PRECURSOR_ALLOY
            } else if n > 0.42 {
                BLOCK_FERROCRETE
            } else {
                BLOCK_DESERT_SAND
            }
        }
        AquaticBiome::SunkenConduitTrench => {
            let on_cable = wx.rem_euclid(16) <= 1 || wz.rem_euclid(16) <= 1;
            if on_cable && patch > 0.42 {
                if (wx + wz).rem_euclid(4) == 0 {
                    BLOCK_SURGE_CONDUIT
                } else {
                    BLOCK_PRECURSOR_ALLOY
                }
            } else if n > 0.58 {
                BLOCK_FERROCRETE
            } else {
                BLOCK_VOLCANIC_BASALT
            }
        }
        AquaticBiome::AzureAtollLagoon => {
            if patch > 0.76 && n > 0.68 {
                BLOCK_SALT_CRYSTAL
            } else {
                BLOCK_DESERT_SAND
            }
        }
        AquaticBiome::AetherBrineInlandSea => {
            if patch > 0.52 || n > 0.48 {
                BLOCK_SALT_CRYSTAL
            } else if n < 0.22 {
                BLOCK_SANDSTONE_CARVED
            } else {
                BLOCK_DESERT_SAND
            }
        }
        AquaticBiome::SargassoAmberSea => {
            if patch > 0.74 && n > 0.66 {
                BLOCK_AMBER_RESIN
            } else if n > 0.46 {
                BLOCK_RICH_LOAM
            } else if n > 0.24 {
                BLOCK_MUD_PEAT
            } else {
                BLOCK_DESERT_SAND
            }
        }
        AquaticBiome::MirrorAlpineTarn => {
            if depth <= 6 && n > 0.38 {
                BLOCK_RIVER_GRAVEL
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::LuminousLotusLake => {
            if patch > 0.66 && n > 0.54 {
                BLOCK_CAVERN_MOSS
            } else if n > 0.32 {
                BLOCK_RICH_LOAM
            } else {
                BLOCK_DESERT_SAND
            }
        }
        AquaticBiome::GeothermalMineralLake => {
            if patch > 0.66 && n > 0.58 {
                BLOCK_SULFUR_CRUST
            } else if n > 0.76 {
                BLOCK_DRIPSTONE
            } else if n > 0.34 {
                BLOCK_VOLCANIC_BASALT
            } else {
                BLOCK_SALT_CRYSTAL
            }
        }
        AquaticBiome::SunkenCypressFen => {
            if patch > 0.70 && n > 0.56 {
                BLOCK_CAVERN_MOSS
            } else if n > 0.28 {
                BLOCK_MUD_PEAT
            } else {
                BLOCK_RICH_LOAM
            }
        }
        AquaticBiome::GrandAlluvialRiver => {
            if depth >= 5 && n > 0.46 {
                BLOCK_RIVER_GRAVEL
            } else if n > 0.64 {
                BLOCK_DESERT_SAND
            } else {
                BLOCK_RIVER_GRAVEL
            }
        }
        AquaticBiome::EmeraldGorgeRiver => {
            if patch > 0.70 && n > 0.56 {
                BLOCK_CAVERN_MOSS
            } else if n > 0.36 {
                BLOCK_RIVER_GRAVEL
            } else {
                BLOCK_STORM_SLATE
            }
        }
        AquaticBiome::TidalMangroveEstuary => {
            if patch > 0.58 && n > 0.48 {
                BLOCK_MUD_PEAT
            } else if n > 0.30 {
                BLOCK_DESERT_SAND
            } else {
                BLOCK_RIVER_GRAVEL
            }
        }
    }
}

/// Returns the surface [`AquaticBiome`] at `(wx, wz)` if that column is an ocean, sea, lake, or river.
pub fn sample_aquatic_biome_column(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
) -> Option<AquaticBiome> {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return None;
    }
    let list = if biomes.is_empty() {
        builtin_biomes()
    } else {
        biomes
    };
    let river = sample_river_at_with_ceiling(world_seed, ceiling, wx, wz);
    if let Some(r) = river {
        if r.in_channel {
            return Some(sample_aquatic_biome_at(
                world_seed,
                ceiling,
                wx,
                wz,
                r.riverbed_y,
                r.water_y,
                true,
                r.stream_strength,
                r.half_width,
            ));
        }
    }
    let (surf_y, surf_b, bed_y, _) = sample_surface_and_bed_with_biomes_and_rivers_and_ceiling(
        world_seed,
        ceiling,
        wx,
        wz,
        list,
        &[],
    );
    if surf_b == BLOCK_WATER && bed_y < surf_y {
        return Some(sample_aquatic_biome_at(
            world_seed, ceiling, wx, wz, bed_y, surf_y, false, 0.0, 0.0,
        ));
    }
    let sea_level = sea_level_for_ceiling(ceiling);
    let b = sample_biome_at(world_seed, wx, wz, list);
    if b.climate == BiomeClimate::Snowy && surf_y == sea_level && bed_y < sea_level {
        return Some(sample_aquatic_biome_at(
            world_seed, ceiling, wx, wz, bed_y, surf_y, false, 0.0, 0.0,
        ));
    }
    None
}

/// Concentric ring search for the nearest column belonging to `target` within `max_radius` blocks.
pub fn find_nearest_aquatic_biome(
    world_seed: u64,
    world_ceiling: u32,
    origin_x: i32,
    origin_z: i32,
    target: AquaticBiome,
    max_radius: i32,
) -> Option<(i32, i32, f32)> {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 || max_radius <= 0 {
        return None;
    }
    let biomes = builtin_biomes();
    let is_river_target = target.body() == WaterBodyKind::River;
    let is_lake_target = target.body() == WaterBodyKind::Lake;
    let sea_level = sea_level_for_ceiling(ceiling);
    let max_y = crate::world::max_terrain_y_for_ceiling(ceiling);
    let biome_elev_scale = ((max_y - sea_level).max(4) as f64 / 320.0).clamp(0.10, 3.0);
    let ocean_margin = (24.0 * biome_elev_scale).ceil() as i32;
    let step_inner = if is_river_target { 16_i32 } else { 24_i32 };
    let step_outer = if is_river_target { 24_i32 } else { 48_i32 };
    let max_r = max_radius.min(16_000);

    let mut r = 0_i32;
    while r <= max_r {
        let step = if r <= 2_400 { step_inner } else { step_outer };
        if r == 0 {
            if sample_aquatic_biome_column(world_seed, ceiling, origin_x, origin_z, biomes)
                == Some(target)
            {
                return Some((origin_x, origin_z, 0.0));
            }
            r += step;
            continue;
        }
        let mut best: Option<(i32, i32, f32)> = None;
        let check = |wx: i32, wz: i32, best: &mut Option<(i32, i32, f32)>| {
            let matched = if is_river_target {
                sample_river_at_with_ceiling(world_seed, ceiling, wx, wz).is_some_and(|rv| {
                    rv.in_channel
                        && sample_aquatic_biome_at(
                            world_seed,
                            ceiling,
                            wx,
                            wz,
                            rv.riverbed_y,
                            rv.water_y,
                            true,
                            rv.stream_strength,
                            rv.half_width,
                        ) == target
                })
            } else if is_lake_target {
                // Alpine tarns and highland lakes sit well above sea_level.
                sample_aquatic_biome_column(world_seed, ceiling, wx, wz, biomes) == Some(target)
            } else {
                let raw_h = crate::world::sample_raw_continental_height_with_ceiling(
                    world_seed, ceiling, wx, wz,
                );
                if raw_h > sea_level + ocean_margin {
                    false
                } else {
                    sample_aquatic_biome_column(world_seed, ceiling, wx, wz, biomes) == Some(target)
                }
            };
            if matched {
                let dist = ((wx - origin_x) as f32).hypot((wz - origin_z) as f32);
                if best.is_none_or(|(_, _, bd)| dist < bd) {
                    *best = Some((wx, wz, dist));
                }
            }
        };

        let mut d = -r;
        while d <= r {
            check(origin_x + d, origin_z - r, &mut best);
            check(origin_x + d, origin_z + r, &mut best);
            if d > -r && d < r {
                check(origin_x - r, origin_z + d, &mut best);
                check(origin_x + r, origin_z + d, &mut best);
            }
            d += step;
        }
        if let Some(found) = best {
            return Some(found);
        }
        r += step;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn aquatic_biome_ids_are_unique_and_disjoint_from_overworld_biomes() {
        let mut seen: HashSet<&str> = HashSet::new();
        for ab in AquaticBiome::ALL {
            assert!(
                seen.insert(ab.id()),
                "duplicate aquatic biome ID {}",
                ab.id()
            );
        }
        for b in builtin_biomes() {
            assert!(
                !seen.contains(b.id.as_str()),
                "aquatic biome ID collides with overworld biome {}",
                b.id
            );
        }
        assert_eq!(AquaticBiome::ALL.len(), 20);
        assert_eq!(
            AquaticBiome::from_id("aetherwork:sunlit_prism_reef"),
            Some(AquaticBiome::SunlitPrismReef)
        );
    }

    #[test]
    fn flat_world_has_no_aquatic_biomes_and_non_flat_worlds_span_all_water_bodies() {
        let seed = 42_026;
        let biomes = builtin_biomes();
        assert_eq!(sample_aquatic_biome_column(seed, 0, 0, 0, biomes), None);
        assert_eq!(
            find_nearest_aquatic_biome(seed, 0, 0, 0, AquaticBiome::SapphireOpenOcean, 1024),
            None
        );

        for ceiling in [256_u32, 1_000, 2_000, 4_000, 10_000] {
            let mut bodies = HashSet::new();
            let mut seen = HashSet::new();
            for gz in -32..=32 {
                for gx in -32..=32 {
                    let wx = gx * 48;
                    let wz = gz * 48;
                    if let Some(ab) = sample_aquatic_biome_column(seed, ceiling, wx, wz, biomes) {
                        bodies.insert(ab.body());
                        seen.insert(ab);
                    }
                }
            }
            assert!(
                bodies.contains(&WaterBodyKind::Ocean),
                "ceiling {ceiling}: expected Ocean biome"
            );
            assert!(
                bodies.contains(&WaterBodyKind::Sea),
                "ceiling {ceiling}: expected Sea biome"
            );
            assert!(
                bodies.contains(&WaterBodyKind::Lake),
                "ceiling {ceiling}: expected Lake biome"
            );
            assert!(
                bodies.contains(&WaterBodyKind::River),
                "ceiling {ceiling}: expected River biome"
            );
            assert!(
                seen.len() >= 8,
                "ceiling {ceiling}: expected >=8 distinct aquatic biomes, got {}",
                seen.len()
            );
        }

        for target in [
            AquaticBiome::SapphireOpenOcean,
            AquaticBiome::AbyssalBiolumeTrench,
            AquaticBiome::SunkenConduitTrench,
            AquaticBiome::SunlitPrismReef,
            AquaticBiome::EmeraldKelpForest,
            AquaticBiome::DrownedArcologyDistrict,
            AquaticBiome::LuminousLotusLake,
            AquaticBiome::GrandAlluvialRiver,
        ] {
            let found = find_nearest_aquatic_biome(seed, 2_000, 0, 0, target, 8_000);
            assert!(
                found.is_some(),
                "expected find_nearest_aquatic_biome to locate {target:?}"
            );
        }
    }

    #[test]
    fn generated_aquatic_chunks_populate_flora_without_floating_or_reactive_fluids() {
        let seed = 42_026;
        let ceiling = 2_000;
        let mut counts = [0usize; 6];
        let mut precursor_blocks = 0usize;
        for target in [
            AquaticBiome::EmeraldKelpForest,
            AquaticBiome::SunlitPrismReef,
            AquaticBiome::AbyssalBiolumeTrench,
            AquaticBiome::HydrothermalVentAbyss,
            AquaticBiome::LuminousLotusLake,
            AquaticBiome::DrownedArcologyDistrict,
            AquaticBiome::SunkenConduitTrench,
        ] {
            if let Some((wx, wz, _)) =
                find_nearest_aquatic_biome(seed, ceiling, 0, 0, target, 8_000)
            {
                let (cx, cz, _, _) = crate::world::world_to_chunk_coord(wx, wz);
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        let chunk = crate::world::generate_chunk_with_ceiling(
                            seed,
                            ceiling,
                            cx + dx,
                            cz + dz,
                        );
                        for (sy, sec) in chunk.iter_sections() {
                            let y0 = (sy as usize) * crate::world::SECTION_SIZE_Y;
                            for ry in 0..crate::world::SECTION_SIZE_Y {
                                let wy = y0 + ry;
                                for lz in 0..crate::world::CHUNK_SIZE_Z {
                                    for lx in 0..crate::world::CHUNK_SIZE_X {
                                        let b = sec.get(lx, ry, lz);
                                        match b {
                                            crate::world::BLOCK_KELP_FROND => counts[0] += 1,
                                            crate::world::BLOCK_SEAGRASS_TUFT => counts[1] += 1,
                                            crate::world::BLOCK_PRISM_CORAL => counts[2] += 1,
                                            crate::world::BLOCK_ABYSSAL_ANEMONE => counts[3] += 1,
                                            crate::world::BLOCK_LOTUS_PAD => counts[4] += 1,
                                            crate::world::BLOCK_THERMAL_VENT => counts[5] += 1,
                                            x if crate::world::is_precursor_block(x) => {
                                                precursor_blocks += 1
                                            }
                                            _ => {}
                                        }
                                        if crate::fluids::is_fluid_block(b) && wy > 1 {
                                            assert_ne!(
                                                chunk.get(lx, wy - 1, lz),
                                                crate::world::BLOCK_AIR,
                                                "floating fluid {b} at ({lx},{wy},{lz}) in chunk ({},{})",
                                                chunk.cx,
                                                chunk.cz
                                            );
                                        }
                                        if crate::world::is_lava_block(b) {
                                            for (dx, dy, dz) in [
                                                (1_isize, 0_isize, 0_isize),
                                                (-1, 0, 0),
                                                (0, 1, 0),
                                                (0, -1, 0),
                                                (0, 0, 1),
                                                (0, 0, -1),
                                            ] {
                                                let nx = lx as isize + dx;
                                                let ny = wy as isize + dy;
                                                let nz = lz as isize + dz;
                                                if (0..crate::world::CHUNK_SIZE_X as isize)
                                                    .contains(&nx)
                                                    && (0..crate::world::CHUNK_SIZE_Y as isize)
                                                        .contains(&ny)
                                                    && (0..crate::world::CHUNK_SIZE_Z as isize)
                                                        .contains(&nz)
                                                {
                                                    let nb = chunk.get(
                                                        nx as usize,
                                                        ny as usize,
                                                        nz as usize,
                                                    );
                                                    assert!(
                                                        !crate::world::is_water_block(nb)
                                                            && nb != crate::world::BLOCK_ICE,
                                                        "uncooled lava-water/ice contact at ({lx},{wy},{lz}) neighbor {nb} in chunk ({},{})",
                                                        chunk.cx,
                                                        chunk.cz
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            counts[0] > 0,
            "expected kelp fronds in Emerald Kelp Forest, counts={counts:?}"
        );
        assert!(counts[1] > 0, "expected seagrass tufts, counts={counts:?}");
        assert!(
            counts[2] > 0,
            "expected prism coral in Sunlit Prism Reef, counts={counts:?}"
        );
        assert!(
            counts[3] > 0,
            "expected abyssal anemones in trench/vents, counts={counts:?}"
        );
        assert!(
            counts[4] > 0,
            "expected lotus pads in Luminous Lotus Lake, counts={counts:?}"
        );
        assert!(
            counts[5] > 0,
            "expected hydrothermal vents in vent abyss, counts={counts:?}"
        );
        assert!(
            precursor_blocks > 0,
            "expected Precursor seafloor blocks in DrownedArcologyDistrict/SunkenConduitTrench"
        );
    }
}
