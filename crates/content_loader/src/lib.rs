//! Data-driven content and mod pack loader for Aetherwork.
//!
//! Each content pack is a directory containing an optional `manifest.json`, JSON
//! definition tables (items, biomes, Kin species, moves, blocks, crafting recipes,
//! crops, seasons, dynamos, force fields, Kin augments), and optional 3D model assets
//! under `models/` and `models.json`.
//!
//! # Precedence & Load Order
//! - Within a single pack, `dictionaries/*.json` entries take precedence over root
//!   `*.json` entries with the same ID (see [`load_pack_concurrent`]).
//! - Across multiple packs, [`load_packs_from_dir`] always orders `aetherwork_base`
//!   first, followed by mods sorted by [`PackManifest::load_order`] and path.
//! - [`merge_loaded_packs`] folds packs in load order so later packs override earlier
//!   definitions by ID.
//!
//! All pack JSON files are read and deserialized concurrently using
//! `std::thread::scope`.

/// 3D model asset types and parsers (`.bbmodel`, Blockbench `.json`, `.obj`).
pub mod models;
pub use models::*;

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;

/// Errors returned while loading a content pack or its 3D models.
#[derive(Debug)]
pub enum PackLoadError {
    /// Filesystem I/O failure reading a pack file or directory.
    Io {
        /// Path that failed to read.
        path: PathBuf,
        /// Underlying OS I/O error.
        source: std::io::Error,
    },
    /// JSON deserialization failure in a pack definition file.
    Json {
        /// Path to the malformed JSON file.
        path: PathBuf,
        /// Underlying `serde_json` error.
        source: serde_json::Error,
    },
    /// Failure loading or parsing a 3D model asset referenced by the pack.
    Model(ModelLoadError),
}

impl fmt::Display for PackLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackLoadError::Io { path, source } => {
                write!(f, "I/O error reading {}: {source}", path.display())
            }
            PackLoadError::Json { path, source } => {
                write!(f, "JSON parse error in {}: {source}", path.display())
            }
            PackLoadError::Model(err) => write!(f, "Model load error: {err}"),
        }
    }
}

impl std::error::Error for PackLoadError {}

/// Serde default helper returning `true`.
fn default_true() -> bool {
    true
}

/// Serde default helper returning `"ITM"` for [`ItemDefPack::short_code`].
fn default_short_code() -> String {
    "ITM".into()
}

/// Serde default helper returning `"Material"` for item/recipe categories.
fn default_category() -> String {
    "Material".into()
}

/// Serde default helper returning `999` for [`ItemDefPack::stack_size`].
fn default_stack_size() -> u32 {
    999
}

/// Serde default helper returning a neutral grey RGBA swatch.
fn default_swatch() -> [f32; 4] {
    [0.68, 0.70, 0.74, 1.0]
}

/// Serde default helper returning `1.0`.
fn default_one_f32() -> f32 {
    1.0
}

/// Serde default helper returning `0.5`.
fn default_half_f32() -> f32 {
    0.5
}

/// Serde default helper returning block ID `3` (turf) for [`BiomeDefPack::surface_block_id`].
fn default_turf_block() -> u16 {
    3
}

/// Serde default helper returning block ID `2` (loam) for [`BiomeDefPack::subsurface_block_id`].
fn default_loam_block() -> u16 {
    2
}

/// Serde default helper returning `0.56` for [`BiomeDefPack::tree_density`].
fn default_tree_density() -> f32 {
    0.56
}

/// Serde default helper returning `"Green"` for [`BiomeSeasonEffectPack::foliage_mode`].
fn default_foliage_mode() -> String {
    "Green".into()
}

/// Serde default helper returning the default grass/turf RGB tint.
fn default_turf_tint() -> [f32; 3] {
    [0.28, 0.58, 0.25]
}

/// Serde default helper returning the default foliage RGB tint.
fn default_foliage_tint() -> [f32; 3] {
    [0.22, 0.52, 0.22]
}

/// Serde default helper returning the default sky/fog RGB tint.
fn default_fog_tint() -> [f32; 3] {
    [0.68, 0.84, 1.0]
}

/// Serde default helper returning crafting tier `1`.
fn default_tier() -> u32 {
    1
}

/// Metadata from a pack's `manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackManifest {
    /// Unique pack identifier (used as namespace prefix for discovered models).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Semantic version string of the pack.
    pub version: String,
    /// Optional SPDX or free-form license identifier.
    pub license: Option<String>,
    /// Optional list of pack authors.
    pub authors: Option<Vec<String>>,
    /// Optional pack summary shown in mod lists.
    #[serde(default)]
    pub description: Option<String>,
    /// Optional minimum compatible Aetherwork engine version.
    #[serde(default)]
    pub min_engine_version: Option<String>,
    /// IDs of other packs required by this pack.
    #[serde(default)]
    pub dependencies: Vec<String>,
    /// Relative load order among non-base packs (lower values load earlier).
    #[serde(default)]
    pub load_order: i32,
}

/// Definition of an inventory item loaded from `items.json` or `dictionaries/items.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemDefPack {
    /// Namespaced item ID (e.g. `"aetherwork:copper_ingot"`).
    pub id: String,
    /// Localized display name.
    pub name: String,
    /// Short 3-character badge code shown in compact UI slots.
    #[serde(default = "default_short_code")]
    pub short_code: String,
    /// Inventory/crafting category (e.g. `"Material"`, `"Crystal"`).
    #[serde(default = "default_category")]
    pub category: String,
    /// Maximum stack count per inventory slot.
    #[serde(default = "default_stack_size")]
    pub stack_size: u32,
    /// Numeric block ID placed in the world if this item is placeable.
    #[serde(default)]
    pub placeable_block_id: Option<u16>,
    /// Optional namespaced block ID defined in `blocks.json` to place when used.
    #[serde(default)]
    pub placeable_block: Option<String>,
    /// Fallback RGBA icon swatch `[r, g, b, a]` in `0.0..=1.0`.
    #[serde(default = "default_swatch")]
    pub swatch_rgba: [f32; 4],
    /// Flavor or tooltip description.
    #[serde(default)]
    pub description: String,
    /// Arbitrary classification tags for recipe/filter matching.
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Broad climate classification for a biome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BiomeClimate {
    /// Mild seasonal temperatures and moderate precipitation.
    Temperate,
    /// Hot, arid climate with minimal precipitation.
    Desert,
    /// Warm, humid climate with dense vegetation.
    Tropical,
    /// Cold climate supporting persistent snow and frost.
    Snowy,
    /// Maritime climate influenced by nearby ocean/shorelines.
    Coastal,
}

/// Per-season climate and gameplay modifiers applied inside a [`BiomeDefPack`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomeSeasonEffectPack {
    /// Season name (e.g. `"Spring"`, `"Summer"`, `"Autumn"`, `"Winter"`).
    pub season: String,
    /// Temperature offset in degrees Celsius added to the biome's base temperature.
    #[serde(default)]
    pub temperature_delta_c: f32,
    /// Whether snow can settle on surfaces during this season.
    #[serde(default)]
    pub allows_snow_accumulation: bool,
    /// Relative rate of snow accumulation when snowing.
    #[serde(default = "default_one_f32")]
    pub snow_accumulation_rate: f32,
    /// Multiplier applied to crop growth ticks in this biome/season.
    #[serde(default = "default_one_f32")]
    pub crop_growth_multiplier: f32,
    /// Foliage palette mode identifier (e.g. `"Green"`, `"AridDry"`, `"Autumn"`).
    #[serde(default = "default_foliage_mode")]
    pub foliage_mode: String,
    /// Relative probability multiplier for rain weather events.
    #[serde(default = "default_one_f32")]
    pub weather_rain_multiplier: f32,
    /// Relative probability multiplier for snow weather events.
    #[serde(default = "default_one_f32")]
    pub weather_snow_multiplier: f32,
    /// Relative probability multiplier for severe storm events.
    #[serde(default = "default_one_f32")]
    pub weather_storm_multiplier: f32,
    /// Authoring/lore notes describing the seasonal transition.
    #[serde(default)]
    pub seasonal_notes: String,
}

/// World-generation and environmental definition for a biome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BiomeDefPack {
    /// Namespaced biome ID (e.g. `"aetherwork:emerald_meadow"`).
    pub id: String,
    /// Display name.
    pub name: String,
    /// Broad climate category.
    pub climate: BiomeClimate,
    /// Baseline ambient temperature in degrees Celsius.
    pub base_temperature_c: f32,
    /// Normalized humidity in `0.0..=1.0`.
    #[serde(default = "default_half_f32")]
    pub humidity: f32,
    /// Terrain height offset applied during world generation.
    #[serde(default)]
    pub elevation_bias: f32,
    /// Terrain noise amplitude multiplier.
    #[serde(default = "default_one_f32")]
    pub roughness: f32,
    /// Numeric block ID used for the top surface layer.
    #[serde(default = "default_turf_block")]
    pub surface_block_id: u16,
    /// Numeric block ID used for the subsurface soil/rock layer.
    #[serde(default = "default_loam_block")]
    pub subsurface_block_id: u16,
    /// Normalized tree placement density (`0.0..=1.0`).
    #[serde(default = "default_tree_density")]
    pub tree_density: f32,
    /// RGB tint `[r, g, b]` applied to surface turf blocks.
    #[serde(default = "default_turf_tint")]
    pub turf_tint_rgb: [f32; 3],
    /// RGB tint `[r, g, b]` applied to leaves and flora.
    #[serde(default = "default_foliage_tint")]
    pub foliage_tint_rgb: [f32; 3],
    /// RGB tint `[r, g, b]` applied to atmospheric fog.
    #[serde(default = "default_fog_tint")]
    pub fog_tint_rgb: [f32; 3],
    /// Season-specific overrides for temperature, weather, foliage, and crops.
    #[serde(default)]
    pub seasonal_effects: Vec<BiomeSeasonEffectPack>,
    /// Kin species IDs native to this biome's spawn pool.
    #[serde(default)]
    pub native_kin: Vec<String>,
    /// Description shown in world/codex UI.
    #[serde(default)]
    pub description: String,
}

/// Rarity tier for a Kin species, governing spawn frequency, stat scaling, and UI badge color.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum KinRarity {
    /// Most frequent tier (weight `60`, `1.0x` stats).
    #[default]
    Common,
    /// Moderately uncommon tier (weight `24`, `1.08x` stats).
    Uncommon,
    /// Scarce tier (weight `9`, `1.18x` stats).
    Rare,
    /// Very rare tier (weight `3`, `1.30x` stats).
    Epic,
    /// Apex/unique tier (weight `1`, `1.48x` stats).
    Legendary,
}

impl KinRarity {
    /// Returns the relative spawn-table weight for this rarity tier.
    pub fn spawn_weight(self) -> u32 {
        match self {
            KinRarity::Common => 60,
            KinRarity::Uncommon => 24,
            KinRarity::Rare => 9,
            KinRarity::Epic => 3,
            KinRarity::Legendary => 1,
        }
    }

    /// Returns the uppercase UI badge label for this rarity tier.
    pub fn label(self) -> &'static str {
        match self {
            KinRarity::Common => "COMMON",
            KinRarity::Uncommon => "UNCOMMON",
            KinRarity::Rare => "RARE",
            KinRarity::Epic => "EPIC",
            KinRarity::Legendary => "LEGENDARY",
        }
    }

    /// Returns the base-stat multiplier associated with this rarity tier.
    pub fn stat_multiplier(self) -> f32 {
        match self {
            KinRarity::Common => 1.0,
            KinRarity::Uncommon => 1.08,
            KinRarity::Rare => 1.18,
            KinRarity::Epic => 1.30,
            KinRarity::Legendary => 1.48,
        }
    }

    /// Returns the RGBA UI accent color `[r, g, b, a]` for this rarity tier.
    pub fn color_rgba(self) -> [f32; 4] {
        match self {
            KinRarity::Common => [0.68, 0.74, 0.78, 1.0],
            KinRarity::Uncommon => [0.36, 0.84, 0.54, 1.0],
            KinRarity::Rare => [0.34, 0.68, 0.98, 1.0],
            KinRarity::Epic => [0.76, 0.44, 0.98, 1.0],
            KinRarity::Legendary => [1.0, 0.78, 0.24, 1.0],
        }
    }
}

/// Procedural/rigged body archetype used to select a Kin's base silhouette and locomotion style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KinBodyArchetype {
    /// Four-legged terrestrial creature.
    #[default]
    Quadruped,
    /// Long-eared hopping lagomorph/rodent creature.
    Rabbit,
    /// Sleek, lithe cat/lynx/panther creature.
    Feline,
    /// Wolf/fox/jackal/hound creature with bushy tail and pointed snout.
    Canine,
    /// Hoofed/horned grazing or charging quadruped (horse, bull, boar, rhino).
    Ungulate,
    /// Hopping/crawling frog, toad, or newt amphibian.
    Amphibian,
    /// Armored pincer-bearing crab, scorpion, or trilobite crustacean.
    Crustacean,
    /// Pulsing bell jellyfish with trailing tentacles.
    Jellyfish,
    /// Gelatinous wobbling ooze/slime creature.
    Slime,
    /// Hinged bivalve, spiral ammonite, or starfish shellfish.
    Shellfish,
    /// Broad-shouldered, long-armed monkey/ape primate.
    Primate,
    /// Winged flying or gliding creature.
    Avian,
    /// Winged nocturnal/cave bat creature with pointed ears and leathery wings.
    Bat,
    /// Multi-legged arthropod/beetle creature.
    Insectoid,
    /// Swimming or amphibious aquatic creature.
    Aquatic,
    /// Limbless or elongated serpentine creature.
    Serpent,
    /// Heavy mineral/construct body.
    Golem,
    /// Winged or armored draconic creature.
    Draconic,
    /// Upright two-legged creature.
    Biped,
    /// Plant/fungal creature.
    Flora,
    /// Ethereal/floating wisp or spirit.
    Spirit,
    /// Domed-mantle cephalopod swimmer with undulating tentacles (squid, kraken).
    Cephalopod,
    /// Broad diamond-winged gliding ray with sweeping pectoral wings and whip tail.
    Manta,
    /// Layered domed armored carapace creature with four flippers or legs.
    Turtle,
    /// Cephalothorax and raised abdomen arthropod with eight splayed articulated legs.
    Arachnid,
    /// Precursor or clockwork chassis with glowing Aether core ring and optical visor.
    Automaton,
    /// Heavy pillar-legged megafauna with long arched neck and counterbalancing tail.
    Sauropod,
    /// Streamlined whale or narwhal swimmer with horizontal pitching fluke tail.
    Cetacean,
}

/// Species definition for a Kin creature loaded from `kin.json` or `dictionaries/kin.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KinDef {
    /// Namespaced species ID (e.g. `"aetherwork:mossling"`).
    pub id: String,
    /// Display name.
    pub name: String,
    /// 1-based codex/dex index.
    #[serde(default)]
    pub dex_number: u16,
    /// Rarity tier affecting spawn weight and stat scaling.
    #[serde(default)]
    pub rarity: KinRarity,
    /// Normalized tendency (`0.0..=1.0`) to initiate hostile behavior on sight.
    #[serde(default)]
    pub aggression_tendency: f32,
    /// Body plan archetype for procedural mesh/animation selection.
    #[serde(default)]
    pub body_archetype: KinBodyArchetype,
    /// Visual/collider scale multiplier (default `1.0`).
    #[serde(default = "default_one_f32")]
    pub size_scale: f32,
    /// Elemental affinities (1 or 2 element names).
    pub elements: Vec<String>,
    /// Base hit points stat.
    pub base_hp: u32,
    /// Base physical attack stat.
    pub base_attack: u32,
    /// Base physical defense stat.
    pub base_defense: u32,
    /// Base special/aether attack stat.
    pub base_sp_attack: u32,
    /// Base special/aether defense stat.
    pub base_sp_defense: u32,
    /// Base speed/initiative stat.
    pub base_speed: u32,
    /// Base capture rate (`0..=255`).
    pub catch_rate: u8,
    /// Biome IDs where this species preferentially spawns.
    #[serde(default)]
    pub preferred_biomes: Vec<String>,
    /// Seasons in which this species is most active.
    #[serde(default)]
    pub preferred_seasons: Vec<String>,
    /// Move IDs known by default when spawned.
    #[serde(default)]
    pub default_moves: Vec<String>,
    /// Codex lore description.
    #[serde(default)]
    pub description: String,
}

/// Definition of a combat move/ability loaded from `moves.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveDefPack {
    /// Namespaced move ID.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Elemental affinity of the move.
    pub element: String,
    /// Move category (e.g. `"Physical"`, `"Special"`, `"Status"`).
    pub category: String,
    /// Base power (`0` for pure status moves).
    pub power: u32,
    /// Hit accuracy percentage (`0..=100`).
    pub accuracy: u8,
    /// Turn-order priority bracket (`-7..=7`).
    pub priority: i8,
    /// Probability (`0.0..=1.0`) of applying `inflicts_status`.
    pub status_chance: f32,
    /// Optional status condition ID inflicted on hit.
    pub inflicts_status: Option<String>,
}

/// Definition of a voxel block type loaded from `blocks.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlockDefPack {
    /// Namespaced block ID.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Whether entities collide with this block.
    pub solid: bool,
    /// Whether this block occludes adjacent faces during chunk meshing.
    pub opaque: bool,
    /// Mining hardness (base mining time in seconds).
    pub hardness: f32,
    /// Whether the block renders in the sorted translucent pass (like glass or crystal).
    #[serde(default)]
    pub translucent: bool,
    /// Light emission level (`0..=15`).
    #[serde(default)]
    pub light_emission: u8,
    /// Optional preferred tool (`"pickaxe"`, `"axe"`, or `"none"`).
    #[serde(default)]
    pub preferred_tool: Option<String>,
    /// Optional minimum pickaxe tier (`0..=4`) required for full mining speed / drops.
    #[serde(default)]
    pub pickaxe_tier: u8,
    /// Optional built-in texture layer key (e.g. `"brass_casing"`, `"solar_aether_crystal"`).
    #[serde(default)]
    pub texture: Option<String>,
    /// Optional fallback RGBA swatch `[r, g, b, a]` in `0.0..=1.0` used for RGB555 coloring and maps.
    #[serde(default)]
    pub swatch_rgba: Option<[f32; 4]>,
    /// Optional item ID dropped when broken in survival (defaults to `id`).
    #[serde(default)]
    pub drop_item_id: Option<String>,
    /// If `true`, suppresses the default `1×1×1` cube so a custom `models.json` mesh renders instead.
    #[serde(default)]
    pub custom_model: bool,
}

/// A single item stack requirement in a [`RecipeDefPack`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeIngredientPack {
    /// Required item ID.
    pub item_id: String,
    /// Quantity consumed per craft.
    pub count: u32,
}

/// A single item stack produced by a [`RecipeDefPack`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeOutputPack {
    /// Produced item ID.
    pub item_id: String,
    /// Quantity produced when the output roll succeeds.
    pub count: u32,
    /// Drop/success probability in `0.0..=1.0`.
    pub chance: f32,
}

/// Crafting or machine-processing recipe loaded from `recipes.json` or `dictionaries/crafting.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeDefPack {
    /// Namespaced recipe ID.
    pub id: String,
    /// Optional human-readable recipe title.
    #[serde(default)]
    pub name: Option<String>,
    /// Machine or workstation ID required to execute this recipe.
    pub machine_id: String,
    /// Recipe book category (e.g. `"Alloys"`, `"Material"`).
    #[serde(default = "default_category")]
    pub category: String,
    /// Progression/tech tier required to craft.
    #[serde(default = "default_tier")]
    pub tier: u32,
    /// Processing duration in simulation ticks.
    pub duration_ticks: u32,
    /// Input ingredients consumed at craft start.
    pub inputs: Vec<RecipeIngredientPack>,
    /// Output items produced upon completion.
    pub outputs: Vec<RecipeOutputPack>,
    /// Whether players know this recipe from the start of a save.
    #[serde(default = "default_true")]
    pub unlocked_by_default: bool,
    /// Optional recipe tooltip description.
    #[serde(default)]
    pub description: String,
}

/// Definition of a growable crop loaded from `crops.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CropPackDef {
    /// Namespaced crop ID.
    pub id: String,
    /// Item ID of the seed used to plant this crop.
    pub seed_item_id: String,
    /// Item ID yielded when harvested at maturity.
    pub harvest_item_id: String,
    /// Number of harvested items per mature crop.
    pub harvest_count: u32,
    /// Simulation ticks required to advance one growth stage.
    pub growth_ticks_per_stage: u32,
    /// Maximum growth stage index (mature when `stage == max_stage`).
    pub max_stage: u8,
    /// Growth speed multiplier when planted in hydrated soil.
    pub hydrated_speed_multiplier: f32,
}

/// Global seasonal parameters loaded from `seasons.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeasonPackDef {
    /// Season name (e.g. `"Spring"`, `"Summer"`, `"Autumn"`, `"Winter"`).
    pub season: String,
    /// Baseline crop growth rate multiplier for this season.
    pub crop_growth_multiplier: f32,
    /// Optional percentage chance (`0..=100`) of blizzard events.
    pub blizzard_chance_pct: Option<u32>,
    /// Optional percentage chance (`0..=100`) of tornado warning events.
    pub tornado_warning_chance_pct: Option<u32>,
    /// Optional percentage chance (`0..=100`) of hurricane events.
    pub hurricane_chance_pct: Option<u32>,
}

/// Mechanical-to-electrical dynamo parameters loaded from `dynamos.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DynamoPackDef {
    /// Namespaced dynamo machine ID.
    pub id: String,
    /// Rotational Kinetic Units (KU) consumed per RPM.
    #[serde(alias = "stress_per_rpm")]
    pub ku_per_rpm: f32,
    /// Electrical watts generated per RPM.
    pub watts_per_rpm: f32,
}

/// Weather/hazard force-field emitter parameters loaded from `force_fields.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForceFieldPackDef {
    /// Namespaced force-field emitter ID.
    pub id: String,
    /// Protection radius in blocks.
    pub radius_blocks: f64,
    /// Baseline power draw in watts per tick.
    pub base_watts_per_tick: f32,
    /// Additional power draw during severe storms.
    pub severe_storm_extra_watts: f32,
    /// Whether the field blocks high-wind/tornado damage.
    pub shields_wind: bool,
    /// Whether the field intercepts lightning strikes.
    pub shields_lightning: bool,
    /// Whether the field prevents frost/freeze damage.
    pub shields_frost: bool,
}

/// Passive base/player augment granted by a Kin species, loaded from `kin_augments.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KinAugmentPackDef {
    /// Kin species ID this augment belongs to.
    pub species_id: String,
    /// Augment effect kind identifier.
    pub kind: String,
    /// Numeric magnitude of the augment effect.
    pub magnitude: f32,
}

/// Point offset relative to surface ground height (or absolute world Y when `absolute_y` is true)
/// used inside [`TitleSceneDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct TitleScenePointDef {
    /// World X coordinate.
    pub x: i32,
    /// Vertical offset above surface height (or absolute Y when `absolute_y` is `true`).
    pub y_offset: i32,
    /// World Z coordinate.
    pub z: i32,
    /// When `true`, `y_offset` is treated as an absolute world Y coordinate.
    pub absolute_y: bool,
}

impl Default for TitleScenePointDef {
    fn default() -> Self {
        Self {
            x: 0,
            y_offset: 1,
            z: 0,
            absolute_y: false,
        }
    }
}

/// Custom block placement inside [`TitleSceneDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct TitleSceneBlockDef {
    /// World X coordinate.
    pub x: i32,
    /// Vertical offset above surface height (or absolute Y when `absolute_y` is `true`).
    pub y_offset: i32,
    /// World Z coordinate.
    pub z: i32,
    /// Numeric block ID to place.
    pub block_id: u16,
    /// When `true`, `y_offset` is treated as an absolute world Y coordinate.
    pub absolute_y: bool,
}

impl Default for TitleSceneBlockDef {
    fn default() -> Self {
        Self {
            x: 0,
            y_offset: 1,
            z: 0,
            block_id: 1,
            absolute_y: false,
        }
    }
}

/// Custom crop plot placement inside [`TitleSceneDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct TitleSceneCropDef {
    /// World X coordinate.
    pub x: i32,
    /// Vertical offset above surface height (or absolute Y when `absolute_y` is `true`).
    pub y_offset: i32,
    /// World Z coordinate.
    pub z: i32,
    /// Namespaced crop ID (e.g. `"aetherwork:sun_wheat"`).
    pub crop_id: String,
    /// Initial growth stage (`0..=4`).
    pub stage: u8,
    /// Whether the plot starts hydrated.
    pub hydrated: bool,
    /// When `true`, `y_offset` is treated as an absolute world Y coordinate.
    pub absolute_y: bool,
}

impl Default for TitleSceneCropDef {
    fn default() -> Self {
        Self {
            x: 0,
            y_offset: 1,
            z: 0,
            crop_id: "aetherwork:sun_wheat".into(),
            stage: 2,
            hydrated: true,
            absolute_y: false,
        }
    }
}

/// Custom wild Kin spawn inside [`TitleSceneDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TitleSceneKinDef {
    /// Namespaced Kin species ID (e.g. `"aetherwork:cinder_kit"`).
    pub species_id: String,
    /// World X coordinate.
    pub x: f32,
    /// Vertical offset above surface height (or absolute Y when `absolute_y` is `true`).
    pub y_offset: f32,
    /// World Z coordinate.
    pub z: f32,
    /// When `true`, `y_offset` is treated as an absolute world Y coordinate.
    pub absolute_y: bool,
}

impl Default for TitleSceneKinDef {
    fn default() -> Self {
        Self {
            species_id: "aetherwork:cinderkit".into(),
            x: 2.0,
            y_offset: 1.0,
            z: 2.0,
            absolute_y: false,
        }
    }
}

/// Custom Aether Force-Field dome placement inside [`TitleSceneDef`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TitleSceneForceFieldDef {
    /// World X coordinate.
    pub x: i32,
    /// Vertical offset above surface height (or absolute Y when `absolute_y` is `true`).
    pub y_offset: i32,
    /// World Z coordinate.
    pub z: i32,
    /// Dome radius in blocks.
    pub radius: f32,
    /// Whether the dome is active.
    pub active: bool,
    /// When `true`, `y_offset` is treated as an absolute world Y coordinate.
    pub absolute_y: bool,
}

impl Default for TitleSceneForceFieldDef {
    fn default() -> Self {
        Self {
            x: 0,
            y_offset: 1,
            z: 0,
            radius: 24.0,
            active: true,
            absolute_y: false,
        }
    }
}

/// Optional title-screen living diorama configuration loaded from `title_scene.json`.
///
/// Allows mod packs to customize or completely replace the opening menu diorama's terrain seed,
/// weather, time of day, rail camera path, placed blocks, crops, healing crystals, force fields,
/// and wild Kin.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TitleSceneDef {
    /// Optional world seed override for the diorama terrain.
    pub world_seed: Option<u64>,
    /// Chunk radius around `(0, 0)` to prebake synchronously (`1..=5`, default `3`).
    pub chunk_radius: i32,
    /// If `true`, clears the default starter outpost and uses only `title_scene.json` placements.
    /// If `false`, layers custom placements on top of the starter outpost.
    pub replace_default_outpost: bool,
    /// Optional normalized day phase (`0.0` = 06:00 sunrise, `0.25` = noon, `0.5` = dusk, `0.75` = midnight).
    pub day_phase: Option<f32>,
    /// Optional weather override (`"Clear"`, `"Rain"`, `"Snow"`, `"Thunderstorm"`, `"Blizzard"`, `"Hurricane"`).
    pub weather: Option<String>,
    /// Rail camera focal point `[x, y_offset_above_surface, z]` (default `[2.0, 2.2, 0.0]`).
    pub camera_focus: [f32; 3],
    /// Base rail orbit radius in blocks around `camera_focus` (default `19.0`).
    pub camera_radius: f32,
    /// Sinusoidal radius breathing amplitude in blocks (default `4.5`).
    pub camera_radius_wave: f32,
    /// Rail height clearance above the orbit perimeter ground in blocks (default `8.5`).
    pub camera_height_above_ground: f32,
    /// Sinusoidal vertical wave amplitude in blocks (default `1.8`).
    pub camera_height_wave: f32,
    /// Angular speed around the rail in radians/sec (default `0.14`).
    pub camera_orbit_speed: f32,
    /// Custom voxel blocks placed into the diorama.
    pub blocks: Vec<TitleSceneBlockDef>,
    /// Custom Healing Crystal placements.
    pub healing_crystals: Vec<TitleScenePointDef>,
    /// Custom crop plot placements.
    pub crops: Vec<TitleSceneCropDef>,
    /// Custom wild Kin spawns.
    pub wild_kin: Vec<TitleSceneKinDef>,
    /// Custom Aether Force-Field domes.
    pub force_fields: Vec<TitleSceneForceFieldDef>,
}

impl Default for TitleSceneDef {
    fn default() -> Self {
        Self {
            world_seed: None,
            chunk_radius: 3,
            replace_default_outpost: false,
            day_phase: None,
            weather: None,
            camera_focus: [2.0, 2.2, 0.0],
            camera_radius: 19.0,
            camera_radius_wave: 4.5,
            camera_height_above_ground: 8.5,
            camera_height_wave: 1.8,
            camera_orbit_speed: 0.14,
            blocks: Vec::new(),
            healing_crystals: Vec::new(),
            crops: Vec::new(),
            wild_kin: Vec::new(),
            force_fields: Vec::new(),
        }
    }
}

/// Complete in-memory representation of a loaded (or merged) content pack.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoadedPack {
    /// Filesystem root directory of the pack (or the first pack when merged).
    pub root_dir: PathBuf,
    /// Parsed `manifest.json`, if present.
    pub manifest: Option<PackManifest>,
    /// Item definitions.
    pub items: Vec<ItemDefPack>,
    /// Biome definitions.
    pub biomes: Vec<BiomeDefPack>,
    /// Kin species definitions.
    pub kin: Vec<KinDef>,
    /// Combat move definitions.
    pub moves: Vec<MoveDefPack>,
    /// Voxel block definitions.
    pub blocks: Vec<BlockDefPack>,
    /// Crafting/machine recipe definitions.
    pub recipes: Vec<RecipeDefPack>,
    /// Crop definitions.
    pub crops: Vec<CropPackDef>,
    /// Global season definitions.
    pub seasons: Vec<SeasonPackDef>,
    /// Dynamo definitions.
    pub dynamos: Vec<DynamoPackDef>,
    /// Force-field emitter definitions.
    pub force_fields: Vec<ForceFieldPackDef>,
    /// Kin species augment definitions.
    pub kin_augments: Vec<KinAugmentPackDef>,
    /// Loaded 3D model assets keyed by model/target ID.
    #[serde(default)]
    pub models: HashMap<String, ModModelAsset>,
    /// Explicit `models.json` target-to-file bindings.
    #[serde(default)]
    pub model_bindings: Vec<ModelBindingDef>,
    /// Optional opening-menu diorama scene configuration loaded from `title_scene.json`.
    #[serde(default)]
    pub title_scene: Option<TitleSceneDef>,
}

impl LoadedPack {
    /// Builds a lookup table of items keyed by item ID.
    pub fn item_by_id(&self) -> HashMap<&str, &ItemDefPack> {
        self.items.iter().map(|i| (i.id.as_str(), i)).collect()
    }

    /// Builds a lookup table of biomes keyed by biome ID.
    pub fn biome_by_id(&self) -> HashMap<&str, &BiomeDefPack> {
        self.biomes.iter().map(|b| (b.id.as_str(), b)).collect()
    }

    /// Builds a lookup table of Kin species keyed by species ID.
    pub fn kin_by_id(&self) -> HashMap<&str, &KinDef> {
        self.kin.iter().map(|k| (k.id.as_str(), k)).collect()
    }

    /// Builds a lookup table of crops keyed by crop ID.
    pub fn crop_by_id(&self) -> HashMap<&str, &CropPackDef> {
        self.crops.iter().map(|c| (c.id.as_str(), c)).collect()
    }

    /// Builds a lookup table of recipes keyed by recipe ID.
    pub fn recipe_by_id(&self) -> HashMap<&str, &RecipeDefPack> {
        self.recipes.iter().map(|r| (r.id.as_str(), r)).collect()
    }
}

/// Reads and deserializes a JSON file if it exists, returning `Ok(None)` when absent.
fn read_optional_json<T: for<'de> Deserialize<'de>>(
    path: &Path,
) -> Result<Option<T>, PackLoadError> {
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(path).map_err(|source| PackLoadError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let parsed = serde_json::from_str::<T>(&raw).map_err(|source| PackLoadError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(Some(parsed))
}

/// Merges two definition lists by ID, keeping all `primary` entries first and appending
/// `fallback` entries whose IDs were not already present in `primary`.
fn merge_by_id<T, F>(primary: Vec<T>, fallback: Vec<T>, id_of: F) -> Vec<T>
where
    F: Fn(&T) -> &str,
{
    let mut out = Vec::with_capacity(primary.len() + fallback.len());
    let mut seen: HashMap<String, usize> = HashMap::new();
    for item in primary {
        let id = id_of(&item).to_string();
        if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(id) {
            e.insert(out.len());
            out.push(item);
        }
    }
    for item in fallback {
        let id = id_of(&item).to_string();
        if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(id) {
            e.insert(out.len());
            out.push(item);
        }
    }
    out
}

/// Returns `true` if `raw` is a safe relative path confined inside a pack directory
/// (rejecting empty strings, absolute paths, Windows prefixes, and `..` parent traversal).
pub fn is_safe_pack_relative_path(raw: &str) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return false;
    }
    let normalized = trimmed.replace('\\', "/");
    let path = Path::new(&normalized);
    !path.is_absolute()
        && path.components().all(|c| {
            matches!(
                c,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )
        })
}

/// Loads a single content pack from `root` (delegates to [`load_pack_concurrent`]).
pub fn load_pack(root: impl AsRef<Path>) -> Result<LoadedPack, PackLoadError> {
    load_pack_concurrent(root)
}

/// Concurrently loads all JSON definition tables and 3D models from a content pack directory.
///
/// Missing optional JSON files are treated as empty. When both `dictionaries/*.json` and root
/// `*.json` exist for the same category (items, biomes, kin, recipes/crafting), `dictionaries/`
/// entries take precedence over root entries with the same ID.
pub fn load_pack_concurrent(root: impl AsRef<Path>) -> Result<LoadedPack, PackLoadError> {
    let root_dir = root.as_ref().to_path_buf();
    if !root_dir.is_dir() {
        return Err(PackLoadError::Io {
            path: root_dir,
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "pack directory does not exist",
            ),
        });
    }

    fn spawn_json<'scope, T: for<'de> Deserialize<'de> + Send + 'static>(
        s: &'scope thread::Scope<'scope, '_>,
        base_dir: &Path,
        rel_path: &'static str,
    ) -> thread::ScopedJoinHandle<'scope, Result<Option<T>, PackLoadError>> {
        let path = base_dir.join(rel_path);
        s.spawn(move || read_optional_json::<T>(&path))
    }

    let (
        manifest,
        dict_items,
        root_items,
        dict_biomes,
        root_biomes,
        dict_kin,
        root_kin,
        moves,
        blocks,
        dict_crafting,
        root_recipes,
        crops,
        seasons,
        dynamos,
        force_fields,
        kin_augments,
        model_bindings,
        title_scene,
    ) = thread::scope(|s| -> Result<_, PackLoadError> {
        let h_manifest = spawn_json::<PackManifest>(s, &root_dir, "manifest.json");
        let h_dict_items = spawn_json::<Vec<ItemDefPack>>(s, &root_dir, "dictionaries/items.json");
        let h_root_items = spawn_json::<Vec<ItemDefPack>>(s, &root_dir, "items.json");
        let h_dict_biomes =
            spawn_json::<Vec<BiomeDefPack>>(s, &root_dir, "dictionaries/biomes.json");
        let h_root_biomes = spawn_json::<Vec<BiomeDefPack>>(s, &root_dir, "biomes.json");
        let h_dict_kin = spawn_json::<Vec<KinDef>>(s, &root_dir, "dictionaries/kin.json");
        let h_root_kin = spawn_json::<Vec<KinDef>>(s, &root_dir, "kin.json");
        let h_moves = spawn_json::<Vec<MoveDefPack>>(s, &root_dir, "moves.json");
        let h_blocks = spawn_json::<Vec<BlockDefPack>>(s, &root_dir, "blocks.json");
        let h_dict_crafting =
            spawn_json::<Vec<RecipeDefPack>>(s, &root_dir, "dictionaries/crafting.json");
        let h_root_recipes = spawn_json::<Vec<RecipeDefPack>>(s, &root_dir, "recipes.json");
        let h_crops = spawn_json::<Vec<CropPackDef>>(s, &root_dir, "crops.json");
        let h_seasons = spawn_json::<Vec<SeasonPackDef>>(s, &root_dir, "seasons.json");
        let h_dynamos = spawn_json::<Vec<DynamoPackDef>>(s, &root_dir, "dynamos.json");
        let h_shields = spawn_json::<Vec<ForceFieldPackDef>>(s, &root_dir, "force_fields.json");
        let h_augments = spawn_json::<Vec<KinAugmentPackDef>>(s, &root_dir, "kin_augments.json");
        let h_model_bindings = spawn_json::<Vec<ModelBindingDef>>(s, &root_dir, "models.json");
        let h_title_scene = spawn_json::<TitleSceneDef>(s, &root_dir, "title_scene.json");

        Ok((
            h_manifest.join().unwrap()?,
            h_dict_items.join().unwrap()?.unwrap_or_default(),
            h_root_items.join().unwrap()?.unwrap_or_default(),
            h_dict_biomes.join().unwrap()?.unwrap_or_default(),
            h_root_biomes.join().unwrap()?.unwrap_or_default(),
            h_dict_kin.join().unwrap()?.unwrap_or_default(),
            h_root_kin.join().unwrap()?.unwrap_or_default(),
            h_moves.join().unwrap()?.unwrap_or_default(),
            h_blocks.join().unwrap()?.unwrap_or_default(),
            h_dict_crafting.join().unwrap()?.unwrap_or_default(),
            h_root_recipes.join().unwrap()?.unwrap_or_default(),
            h_crops.join().unwrap()?.unwrap_or_default(),
            h_seasons.join().unwrap()?.unwrap_or_default(),
            h_dynamos.join().unwrap()?.unwrap_or_default(),
            h_shields.join().unwrap()?.unwrap_or_default(),
            h_augments.join().unwrap()?.unwrap_or_default(),
            h_model_bindings.join().unwrap()?.unwrap_or_default(),
            h_title_scene.join().unwrap()?,
        ))
    })?;

    // Derive namespace prefix: manifest.id -> folder name -> "custom_pack".
    let pack_id = manifest
        .as_ref()
        .map(|m| m.id.as_str())
        .or_else(|| root_dir.file_name().and_then(|n| n.to_str()))
        .unwrap_or("custom_pack");
    let mut models =
        discover_models_in_dir(pack_id, &root_dir.join("models")).map_err(PackLoadError::Model)?;
    // Load explicit `models.json` target bindings if not already registered under `target_id`.
    for binding in &model_bindings {
        if !is_safe_pack_relative_path(&binding.model_path) {
            continue;
        }
        let model_file = root_dir.join(&binding.model_path);
        if model_file.is_file() && !models.contains_key(&binding.target_id) {
            let asset = load_model_file(binding.target_id.clone(), &model_file)
                .map_err(PackLoadError::Model)?;
            models.insert(binding.target_id.clone(), asset);
        }
    }

    // `dictionaries/*` overrides root `*.json` on ID collisions.
    let items = merge_by_id(dict_items, root_items, |i| &i.id);
    let biomes = merge_by_id(dict_biomes, root_biomes, |b| &b.id);
    let kin = merge_by_id(dict_kin, root_kin, |k| &k.id);
    let recipes = merge_by_id(dict_crafting, root_recipes, |r| &r.id);

    Ok(LoadedPack {
        root_dir,
        manifest,
        items,
        biomes,
        kin,
        moves,
        blocks,
        recipes,
        crops,
        seasons,
        dynamos,
        force_fields,
        kin_augments,
        models,
        model_bindings,
        title_scene,
    })
}

/// Severity level for an issue reported by [`validate_pack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackValidationSeverity {
    /// Non-fatal authoring issue (e.g. missing manifest, duplicate item ID, empty model).
    Warning,
    /// Fatal authoring error (e.g. empty manifest ID, recipe without inputs/outputs, missing model file).
    Error,
}

/// A single diagnostic produced by [`validate_pack`].
#[derive(Debug, Clone)]
pub struct PackValidationIssue {
    /// Whether this issue is a warning or a hard error.
    pub severity: PackValidationSeverity,
    /// Human-readable description of the problem.
    pub message: String,
}

/// Canonical list of all valid Kin elemental affinity names.
pub const VALID_KIN_ELEMENTS: &[&str] = &[
    "Ember", "Tide", "Flora", "Volt", "Stone", "Terra", "Gale", "Frost", "Shadow", "Aether",
    "Beast", "Metal", "Draconic", "Mystic",
];

/// Known recipe `machine_id` values recognized by Aetherwork's UI stations, belt machines, and Codex.
pub const KNOWN_MACHINE_IDS: &[&str] = &[
    "aetherwork:hand",
    "aetherwork:field_bench",
    "aetherwork:workbench",
    "aetherwork:steam_assembler",
    "aetherwork:millstone",
    "aetherwork:loom_press",
    "aetherwork:mixer_vat",
    "aetherwork:arc_smelter",
    "aetherwork:mechanical_press",
    "aetherwork:mechanical_saw",
    "aetherwork:crushing_mill",
    "aetherwork:food_oven",
    "aetherwork:crucible_foundry",
    "aetherwork:casting_table",
    "aetherwork:forge_anvil",
    "aetherwork:distillation_still",
];

/// Parses a `major.minor.patch` version string (ignoring any `-alpha`/`+build` suffix).
fn parse_semver_triple(raw: &str) -> Option<(u32, u32, u32)> {
    let core = raw.trim().split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor, patch))
}

/// Validates a loaded content/mod pack for common authoring mistakes (missing manifest,
/// duplicate IDs, invalid Kin elements, unrecognized `machine_id`s, broken cross-references,
/// broken `models.json`/`textures.json`/`sounds/sounds.json` paths, empty models, invalid recipes).
pub fn validate_pack(pack: &LoadedPack) -> Vec<PackValidationIssue> {
    let mut issues = Vec::new();
    if pack.manifest.is_none() {
        issues.push(PackValidationIssue {
            severity: PackValidationSeverity::Warning,
            message: "Missing manifest.json (pack will use folder name as ID)".to_string(),
        });
    } else if let Some(m) = &pack.manifest {
        if m.id.trim().is_empty() {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: "manifest.json has an empty `id`".to_string(),
            });
        }
    }

    let mut seen_items = HashSet::new();
    for item in &pack.items {
        if !seen_items.insert(item.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate item ID '{}'", item.id),
            });
        }
    }

    let mut seen_biomes = HashSet::new();
    for b in &pack.biomes {
        if !seen_biomes.insert(b.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate biome ID '{}'", b.id),
            });
        }
    }

    let mut seen_moves = HashSet::new();
    for mv in &pack.moves {
        if !seen_moves.insert(mv.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate move ID '{}'", mv.id),
            });
        }
    }

    let mut seen_blocks = HashSet::new();
    for blk in &pack.blocks {
        if !seen_blocks.insert(blk.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate block ID '{}'", blk.id),
            });
        }
    }

    let mut seen_crops = HashSet::new();
    for crop in &pack.crops {
        if !seen_crops.insert(crop.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate crop ID '{}'", crop.id),
            });
        }
        if !pack.items.is_empty() {
            if !seen_items.contains(crop.seed_item_id.as_str()) {
                issues.push(PackValidationIssue {
                    severity: PackValidationSeverity::Warning,
                    message: format!(
                        "Crop '{}' references seed_item_id '{}' not defined in this pack's items",
                        crop.id, crop.seed_item_id
                    ),
                });
            }
            if !seen_items.contains(crop.harvest_item_id.as_str()) {
                issues.push(PackValidationIssue {
                    severity: PackValidationSeverity::Warning,
                    message: format!(
                        "Crop '{}' references harvest_item_id '{}' not defined in this pack's items",
                        crop.id, crop.harvest_item_id
                    ),
                });
            }
        }
    }

    let mut seen_kin = HashSet::new();
    let mut seen_dex = HashSet::new();
    for k in &pack.kin {
        if !seen_kin.insert(k.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate Kin ID '{}'", k.id),
            });
        }
        if k.dex_number > 0 && !seen_dex.insert(k.dex_number) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate Kin dex_number {} on '{}'", k.dex_number, k.id),
            });
        }
        if k.elements.is_empty() {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: format!("Kin '{}' must declare at least one element", k.id),
            });
        } else {
            for el in &k.elements {
                if !VALID_KIN_ELEMENTS.contains(&el.as_str()) {
                    issues.push(PackValidationIssue {
                        severity: PackValidationSeverity::Error,
                        message: format!(
                            "Kin '{}' has invalid element '{}' (valid: {})",
                            k.id,
                            el,
                            VALID_KIN_ELEMENTS.join(", ")
                        ),
                    });
                }
            }
        }
        if k.size_scale <= 0.0 {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!(
                    "Kin '{}' has non-positive size_scale {}",
                    k.id, k.size_scale
                ),
            });
        }
        if !pack.moves.is_empty() {
            for mv_id in &k.default_moves {
                if !seen_moves.contains(mv_id.as_str()) {
                    issues.push(PackValidationIssue {
                        severity: PackValidationSeverity::Warning,
                        message: format!(
                            "Kin '{}' references default_move '{}' not defined in this pack's moves",
                            k.id, mv_id
                        ),
                    });
                }
            }
        }
    }

    let mut seen_augments = HashSet::new();
    for aug in &pack.kin_augments {
        if !seen_augments.insert(aug.species_id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate kin_augments species_id '{}'", aug.species_id),
            });
        }
        if !pack.kin.is_empty() && !seen_kin.contains(aug.species_id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!(
                    "kin_augments entry references unknown species_id '{}'",
                    aug.species_id
                ),
            });
        }
    }

    let mut seen_recipes = HashSet::new();
    for recipe in &pack.recipes {
        if !seen_recipes.insert(recipe.id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Duplicate recipe ID '{}'", recipe.id),
            });
        }
        if recipe.inputs.is_empty() || recipe.outputs.is_empty() {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: format!(
                    "Recipe '{}' must have at least one input and one output",
                    recipe.id
                ),
            });
        }
        if !KNOWN_MACHINE_IDS.contains(&recipe.machine_id.as_str()) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!(
                    "Recipe '{}' uses unrecognized machine_id '{}'",
                    recipe.id, recipe.machine_id
                ),
            });
        }
    }

    for binding in &pack.model_bindings {
        if !is_safe_pack_relative_path(&binding.model_path) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: format!(
                    "models.json binding '{}' uses unsafe path '{}'",
                    binding.target_id, binding.model_path
                ),
            });
            continue;
        }
        let model_file = pack.root_dir.join(&binding.model_path);
        if !model_file.is_file() {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: format!(
                    "models.json binding '{}' points to missing file '{}'",
                    binding.target_id, binding.model_path
                ),
            });
        }
    }

    for (id, model) in &pack.models {
        if model.cubes.is_empty() && model.obj_indices.is_empty() {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!("Model '{id}' contains no cubes or OBJ triangles"),
            });
        }
    }

    let tex_manifest = pack.root_dir.join("textures.json");
    if tex_manifest.is_file() {
        match fs::read_to_string(&tex_manifest)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        {
            None => issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: "textures.json could not be parsed as valid JSON".to_string(),
            }),
            Some(val) => {
                if let Some(layers) = val.get("layers").and_then(|v| v.as_object()) {
                    for (k, v) in layers {
                        let Some(rel) = v.as_str() else {
                            issues.push(PackValidationIssue {
                                severity: PackValidationSeverity::Error,
                                message: format!("textures.json layer '{k}' path must be a string"),
                            });
                            continue;
                        };
                        if !is_safe_pack_relative_path(rel) {
                            issues.push(PackValidationIssue {
                                severity: PackValidationSeverity::Error,
                                message: format!(
                                    "textures.json layer '{k}' uses unsafe path '{rel}'"
                                ),
                            });
                        } else if !pack.root_dir.join(rel).is_file() {
                            issues.push(PackValidationIssue {
                                severity: PackValidationSeverity::Error,
                                message: format!(
                                    "textures.json layer '{k}' points to missing file '{rel}'"
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    let sounds_dir = pack.root_dir.join("sounds");
    let sounds_manifest = sounds_dir.join("sounds.json");
    if sounds_manifest.is_file() {
        match fs::read_to_string(&sounds_manifest)
            .ok()
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        {
            None => issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Error,
                message: "sounds/sounds.json could not be parsed as valid JSON".to_string(),
            }),
            Some(val) => {
                if let Some(events) = val.get("events").and_then(|v| v.as_object()) {
                    for (k, v) in events {
                        let Some(rel) = v.as_str() else {
                            issues.push(PackValidationIssue {
                                severity: PackValidationSeverity::Error,
                                message: format!(
                                    "sounds/sounds.json event '{k}' path must be a string"
                                ),
                            });
                            continue;
                        };
                        if !is_safe_pack_relative_path(rel) {
                            issues.push(PackValidationIssue {
                                severity: PackValidationSeverity::Error,
                                message: format!(
                                    "sounds/sounds.json event '{k}' uses unsafe path '{rel}'"
                                ),
                            });
                        } else if !sounds_dir.join(rel).is_file() {
                            issues.push(PackValidationIssue {
                                severity: PackValidationSeverity::Error,
                                message: format!(
                                    "sounds/sounds.json event '{k}' points to missing file '{rel}'"
                                ),
                            });
                        }
                    }
                }
            }
        }
    }

    if let Some(scene) = &pack.title_scene {
        if !(1..=5).contains(&scene.chunk_radius) {
            issues.push(PackValidationIssue {
                severity: PackValidationSeverity::Warning,
                message: format!(
                    "title_scene.json chunk_radius {} will be clamped to 1..=5",
                    scene.chunk_radius
                ),
            });
        }
        if let Some(w) = &scene.weather {
            let valid = matches!(
                w.to_ascii_lowercase().as_str(),
                "clear" | "rain" | "snow" | "thunderstorm" | "blizzard" | "hurricane"
            );
            if !valid {
                issues.push(PackValidationIssue {
                    severity: PackValidationSeverity::Warning,
                    message: format!("title_scene.json has unrecognized weather '{}'", w),
                });
            }
        }
    }

    issues
}

/// Validates cross-pack dependencies, load ordering, and `min_engine_version` hints across `packs`.
pub fn validate_pack_set(packs: &[LoadedPack]) -> Vec<PackValidationIssue> {
    let mut issues = Vec::new();
    let engine_ver = parse_semver_triple(env!("CARGO_PKG_VERSION"));
    let index_by_id: HashMap<&str, usize> = packs
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.manifest.as_ref().map(|m| (m.id.as_str(), i)))
        .collect();

    for (idx, pack) in packs.iter().enumerate() {
        let Some(m) = &pack.manifest else {
            continue;
        };
        if let (Some(req_raw), Some(cur)) = (m.min_engine_version.as_deref(), engine_ver) {
            if let Some(req) = parse_semver_triple(req_raw) {
                if req > cur {
                    issues.push(PackValidationIssue {
                        severity: PackValidationSeverity::Warning,
                        message: format!(
                            "Pack '{}' requires engine version >= {req_raw} (current: {})",
                            m.id,
                            env!("CARGO_PKG_VERSION")
                        ),
                    });
                }
            }
        }
        for dep in &m.dependencies {
            match index_by_id.get(dep.as_str()) {
                None => issues.push(PackValidationIssue {
                    severity: PackValidationSeverity::Error,
                    message: format!("Pack '{}' requires missing dependency '{}'", m.id, dep),
                }),
                Some(&dep_idx) if dep_idx > idx => issues.push(PackValidationIssue {
                    severity: PackValidationSeverity::Warning,
                    message: format!(
                        "Pack '{}' depends on '{}' which loads later (adjust load_order)",
                        m.id, dep
                    ),
                }),
                Some(_) => {}
            }
        }
    }
    issues
}

/// Merges multiple packs in load order so later mods cleanly override or extend earlier packs.
pub fn merge_loaded_packs(packs: &[LoadedPack]) -> LoadedPack {
    let mut merged = LoadedPack {
        root_dir: packs
            .first()
            .map(|p| p.root_dir.clone())
            .unwrap_or_default(),
        manifest: packs.first().and_then(|p| p.manifest.clone()),
        items: Vec::new(),
        biomes: Vec::new(),
        kin: Vec::new(),
        moves: Vec::new(),
        blocks: Vec::new(),
        recipes: Vec::new(),
        crops: Vec::new(),
        seasons: Vec::new(),
        dynamos: Vec::new(),
        force_fields: Vec::new(),
        kin_augments: Vec::new(),
        models: HashMap::new(),
        model_bindings: Vec::new(),
        title_scene: None,
    };

    // Fold in load order, passing the newer pack as `primary` so it overrides earlier entries by ID.
    for pack in packs {
        merged.items = merge_by_id(pack.items.clone(), merged.items, |x| &x.id);
        merged.biomes = merge_by_id(pack.biomes.clone(), merged.biomes, |x| &x.id);
        merged.kin = merge_by_id(pack.kin.clone(), merged.kin, |x| &x.id);
        merged.moves = merge_by_id(pack.moves.clone(), merged.moves, |x| &x.id);
        merged.blocks = merge_by_id(pack.blocks.clone(), merged.blocks, |x| &x.id);
        merged.recipes = merge_by_id(pack.recipes.clone(), merged.recipes, |x| &x.id);
        merged.crops = merge_by_id(pack.crops.clone(), merged.crops, |x| &x.id);
        merged.seasons = merge_by_id(pack.seasons.clone(), merged.seasons, |x| &x.season);
        merged.dynamos = merge_by_id(pack.dynamos.clone(), merged.dynamos, |x| &x.id);
        merged.force_fields =
            merge_by_id(pack.force_fields.clone(), merged.force_fields, |x| &x.id);
        merged.kin_augments = merge_by_id(pack.kin_augments.clone(), merged.kin_augments, |x| {
            &x.species_id
        });
        for (k, v) in &pack.models {
            merged.models.insert(k.clone(), v.clone());
        }
        merged.model_bindings =
            merge_by_id(pack.model_bindings.clone(), merged.model_bindings, |x| {
                &x.target_id
            });
        if pack.title_scene.is_some() {
            merged.title_scene = pack.title_scene.clone();
        }
    }

    merged
}

/// Discovers and loads all mod packs inside `packs_root`, loading `aetherwork_base` first
/// followed by additional mod folders sorted alphabetically.
pub fn load_packs_from_dir(packs_root: impl AsRef<Path>) -> Result<Vec<LoadedPack>, PackLoadError> {
    let root = packs_root.as_ref();
    if !root.exists() {
        return Ok(Vec::new());
    }
    let entries = fs::read_dir(root).map_err(|source| PackLoadError::Io {
        path: root.to_path_buf(),
        source,
    })?;

    let mut dirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        // Only treat directories with a `manifest.json` or `dictionaries/` subfolder as packs.
        if p.is_dir() && (p.join("manifest.json").exists() || p.join("dictionaries").is_dir()) {
            dirs.push(p);
        }
    }
    // Pre-sort by folder name with `aetherwork_base` first before reading manifests.
    dirs.sort_by(|a, b| {
        let a_base = a.file_name().and_then(|n| n.to_str()) == Some("aetherwork_base");
        let b_base = b.file_name().and_then(|n| n.to_str()) == Some("aetherwork_base");
        b_base.cmp(&a_base).then_with(|| a.cmp(b))
    });

    let mut packs = Vec::with_capacity(dirs.len());
    for dir in dirs {
        packs.push(load_pack_concurrent(dir)?);
    }
    // Re-sort after loading so `manifest.load_order` is honored while keeping `aetherwork_base` first.
    packs.sort_by(|a, b| {
        let a_base = a.manifest.as_ref().map(|m| m.id.as_str()) == Some("aetherwork_base");
        let b_base = b.manifest.as_ref().map(|m| m.id.as_str()) == Some("aetherwork_base");
        let a_ord = a.manifest.as_ref().map(|m| m.load_order).unwrap_or(0);
        let b_ord = b.manifest.as_ref().map(|m| m.load_order).unwrap_or(0);
        b_base
            .cmp(&a_base)
            .then_with(|| a_ord.cmp(&b_ord))
            .then_with(|| a.root_dir.cmp(&b.root_dir))
    });
    Ok(packs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_pack_dir() -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("aetherwork_pack_test_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn loads_pack_concurrently() {
        let dir = temp_pack_dir();
        fs::write(
            dir.join("manifest.json"),
            r#"{ "id": "aetherwork_base", "name": "Aetherwork Base", "version": "0.1.0" }"#,
        )
        .unwrap();
        fs::write(
            dir.join("crops.json"),
            r#"[{
              "id": "aetherwork:sun_wheat",
              "seed_item_id": "aetherwork:sun_wheat_seeds",
              "harvest_item_id": "aetherwork:sun_wheat_sheaf",
              "harvest_count": 3,
              "growth_ticks_per_stage": 40,
              "max_stage": 4,
              "hydrated_speed_multiplier": 1.75
            }]"#,
        )
        .unwrap();

        let pack = load_pack_concurrent(&dir).expect("pack should load");
        assert_eq!(pack.manifest.as_ref().unwrap().id, "aetherwork_base");
        assert_eq!(pack.crops.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loads_moddable_dictionaries_directory() {
        let dir = temp_pack_dir();
        fs::create_dir_all(dir.join("dictionaries")).unwrap();
        fs::write(
            dir.join("manifest.json"),
            r#"{ "id": "mod_test", "name": "Mod Test", "version": "0.1.0" }"#,
        )
        .unwrap();
        fs::write(
            dir.join("dictionaries/items.json"),
            r#"[{
              "id": "mod_test:sun_crystal",
              "name": "Sun Crystal",
              "short_code": "SUN",
              "category": "Crystal",
              "stack_size": 64,
              "swatch_rgba": [0.98, 0.82, 0.22, 1.0],
              "description": "Warm crystal harvested from desert dunes."
            }]"#,
        )
        .unwrap();
        fs::write(
            dir.join("dictionaries/biomes.json"),
            r#"[{
              "id": "mod_test:glass_desert",
              "name": "Glass Desert",
              "climate": "Desert",
              "base_temperature_c": 39.0,
              "humidity": 0.08,
              "seasonal_effects": [{
                "season": "Winter",
                "temperature_delta_c": -10.0,
                "allows_snow_accumulation": false,
                "snow_accumulation_rate": 0.0,
                "crop_growth_multiplier": 0.9,
                "foliage_mode": "AridDry"
              }]
            }]"#,
        )
        .unwrap();
        fs::write(
            dir.join("dictionaries/crafting.json"),
            r#"[{
              "id": "mod_test:fuse_crystal",
              "name": "Fuse Sun Crystal",
              "machine_id": "aetherwork:arc_smelter",
              "category": "Alloys",
              "tier": 2,
              "duration_ticks": 30,
              "inputs": [{ "item_id": "aetherwork:copper_ingot", "count": 2 }],
              "outputs": [{ "item_id": "mod_test:sun_crystal", "count": 1, "chance": 1.0 }]
            }]"#,
        )
        .unwrap();

        let pack = load_pack_concurrent(&dir).expect("dictionary pack should load");
        assert_eq!(pack.items.len(), 1);
        assert_eq!(pack.items[0].short_code, "SUN");
        assert_eq!(pack.biomes.len(), 1);
        assert_eq!(pack.biomes[0].climate, BiomeClimate::Desert);
        assert_eq!(pack.recipes.len(), 1);
        assert_eq!(pack.recipes[0].tier, 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn aetherwork_base_loads_185_kin_all_rarities_and_archetypes() {
        use std::collections::BTreeSet;
        let base_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs/aetherwork_base");
        let pack = load_pack_concurrent(&base_dir).expect("aetherwork_base pack should load");
        assert_eq!(pack.kin.len(), 185, "expected 185 Kin species");
        assert_eq!(pack.kin_augments.len(), 185, "expected 185 Kin augments");

        let legacy_ids = [
            "aetherwork:mossling",
            "aetherwork:cinderkit",
            "aetherwork:tide_otter",
            "aetherwork:galefin",
            "aetherwork:aegis_moth",
            "aetherwork:zephyr_owl",
            "aetherwork:volt_hare",
            "aetherwork:dune_scorp",
            "aetherwork:rime_fox",
            "aetherwork:canopy_dart",
        ];
        for id in legacy_ids {
            assert!(
                pack.kin.iter().any(|k| k.id == id),
                "missing legacy species {id}"
            );
        }

        let mut dex_nums = BTreeSet::new();
        let mut rarities = BTreeSet::new();
        let mut archetypes = BTreeSet::new();
        let mut kin_ids = BTreeSet::new();
        let mut kin_names = BTreeSet::new();
        let banned_ip_terms = [
            "mew",
            "kabuto",
            "raiju",
            "raichu",
            "pikachu",
            "vulpix",
            "ninetales",
            "eevee",
            "vaporeon",
            "jolteon",
            "flareon",
            "ditto",
            "snorlax",
            "venomoth",
            "gengar",
            "alakazam",
            "machamp",
            "exeggcute",
            "exeggutor",
            "tauros",
            "magikarp",
            "chansey",
            "kangaskhan",
            "articuno",
            "zapdos",
            "moltres",
            "nine-tailed",
            "three-tailed",
        ];
        for k in &pack.kin {
            dex_nums.insert(k.dex_number);
            rarities.insert(format!("{:?}", k.rarity));
            archetypes.insert(format!("{:?}", k.body_archetype));
            assert!(kin_ids.insert(k.id.as_str()), "duplicate Kin ID {}", k.id);
            assert!(
                kin_names.insert(k.name.as_str()),
                "duplicate Kin name {}",
                k.name
            );
            let combined = format!("{} {} {}", k.id, k.name, k.description).to_ascii_lowercase();
            for term in banned_ip_terms {
                assert!(
                    !combined.contains(term),
                    "Kin {} ({}) contains banned IP term '{term}'",
                    k.id,
                    k.name
                );
            }
        }
        for aug in &pack.kin_augments {
            assert!(
                kin_ids.contains(aug.species_id.as_str()),
                "kin_augments references missing species_id {}",
                aug.species_id
            );
        }
        for biome in &pack.biomes {
            for native in &biome.native_kin {
                assert!(
                    kin_ids.contains(native.as_str()),
                    "biome {} native_kin references missing species_id {native}",
                    biome.id
                );
            }
        }
        assert_eq!(dex_nums.len(), 185);
        assert_eq!(*dex_nums.iter().next().unwrap(), 1);
        assert_eq!(*dex_nums.iter().next_back().unwrap(), 185);
        assert_eq!(rarities.len(), 5, "expected all 5 rarity tiers");
        assert_eq!(archetypes.len(), 28, "expected all 28 body archetypes");

        for req_item in [
            "aetherwork:vitality_salve",
            "aetherwork:aether_elixir",
            "aetherwork:copper_buckler",
            "aetherwork:aegis_ward_charm",
            "aetherwork:copper_spear",
            "aetherwork:aether_blade",
            "aetherwork:kin_essence",
        ] {
            assert!(
                pack.items.iter().any(|it| it.id == req_item),
                "missing survival combat/healing item {req_item}"
            );
        }
    }

    #[test]
    fn example_blockbench_mod_loads_validates_and_merges_cleanly() {
        let base_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs/aetherwork_base");
        let mod_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/packs/example_blockbench_mod");
        let base = load_pack_concurrent(&base_dir).expect("base pack loads");
        let ex_mod = load_pack_concurrent(&mod_dir).expect("example blockbench mod loads");

        let issues = validate_pack(&ex_mod);
        assert!(
            issues.is_empty(),
            "unexpected validation issues: {issues:?}"
        );
        assert_eq!(ex_mod.model_bindings.len(), 3);
        let orrery = ex_mod
            .models
            .get("example_blockbench_mod:aether_orrery")
            .expect("orrery bbmodel bound");
        assert_eq!(orrery.cubes.len(), 3);
        assert_eq!(orrery.bones.len(), 2);
        assert_eq!(orrery.animations.len(), 1);

        let merged = merge_loaded_packs(&[base, ex_mod]);
        assert!(merged
            .items
            .iter()
            .any(|i| i.id == "example_blockbench_mod:aether_orrery"));
        assert!(merged
            .models
            .contains_key("example_blockbench_mod:clockwork_beetle"));
    }

    #[test]
    fn title_scene_json_loads_validates_and_overrides_on_merge() {
        let dir = std::env::temp_dir().join("aetherwork_title_scene_pack_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp pack dir");
        fs::write(
            dir.join("manifest.json"),
            r#"{"id":"diorama_mod","name":"Diorama Mod","version":"1.0.0","load_order":5}"#,
        )
        .expect("write manifest");
        fs::write(
            dir.join("title_scene.json"),
            r#"{
                "world_seed": 9999,
                "chunk_radius": 2,
                "replace_default_outpost": true,
                "day_phase": 0.75,
                "weather": "Snow",
                "camera_radius": 24.0,
                "blocks": [{"x": 1, "y_offset": 2, "z": -1, "block_id": 15}],
                "healing_crystals": [{"x": 0, "y_offset": 1, "z": 0}],
                "wild_kin": [{"species_id": "aetherwork:cinderkit", "x": 3.0, "y_offset": 1.0, "z": 3.0}]
            }"#,
        )
        .expect("write title_scene.json");

        let pack = load_pack_concurrent(&dir).expect("load title_scene pack");
        let issues = validate_pack(&pack);
        assert!(
            issues.is_empty(),
            "unexpected validation issues: {issues:?}"
        );
        let scene = pack.title_scene.as_ref().expect("title_scene parsed");
        assert_eq!(scene.world_seed, Some(9999));
        assert_eq!(scene.chunk_radius, 2);
        assert!(scene.replace_default_outpost);
        assert_eq!(scene.weather.as_deref(), Some("Snow"));
        assert_eq!(scene.blocks.len(), 1);
        assert_eq!(scene.healing_crystals.len(), 1);
        assert_eq!(scene.wild_kin.len(), 1);

        let base = LoadedPack::default();
        let merged = merge_loaded_packs(&[base, pack]);
        assert_eq!(
            merged.title_scene.as_ref().and_then(|s| s.world_seed),
            Some(9999)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validator_rejects_missing_dir_invalid_elements_paths_and_deps() {
        let missing = std::env::temp_dir().join("aetherwork_definitely_missing_pack_dir_987654");
        let _ = fs::remove_dir_all(&missing);
        assert!(
            load_pack_concurrent(&missing).is_err(),
            "missing pack dir must return Err"
        );

        let dir = temp_pack_dir();
        fs::create_dir_all(dir.join("sounds")).unwrap();
        fs::write(
            dir.join("manifest.json"),
            r#"{"id":"bad_mod","name":"Bad Mod","version":"1.0.0","dependencies":["missing_dep"],"min_engine_version":"99.0.0"}"#,
        )
        .unwrap();
        fs::write(
            dir.join("kin.json"),
            r#"[{"id":"bad_mod:bug","name":"Bug","elements":["Insectoid"],"base_hp":10,"base_attack":10,"base_defense":10,"base_sp_attack":10,"base_sp_defense":10,"base_speed":10,"catch_rate":50}]"#,
        )
        .unwrap();
        fs::write(
            dir.join("textures.json"),
            r#"{"layers":{"storm_slate":"../escape.png"}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("sounds/sounds.json"),
            r#"{"events":{"ui_click":"missing.wav"}}"#,
        )
        .unwrap();

        let pack = load_pack_concurrent(&dir).expect("pack JSON parses");
        let issues = validate_pack(&pack);
        assert!(issues.iter().any(|i| i.message.contains("invalid element")));
        assert!(issues.iter().any(|i| i.message.contains("unsafe path")));
        assert!(issues.iter().any(|i| i.message.contains("missing file")));

        let set_issues = validate_pack_set(&[pack]);
        assert!(set_issues
            .iter()
            .any(|i| i.message.contains("missing dependency 'missing_dep'")));
        assert!(set_issues
            .iter()
            .any(|i| i.message.contains("requires engine version >= 99.0.0")));
        let _ = fs::remove_dir_all(&dir);
    }
}
