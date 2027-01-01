//! Core deterministic voxel/simulation engine for Aetherwork.
//!
//! `engine_core` owns the authoritative world state (`SimulationEngine`) and runs a fixed-timestep
//! simulation loop defaulting to 20 ticks per second (`DEFAULT_TICKS_PER_SECOND`). Rendering, audio,
//! and networking layers feed frame delta times into `SimulationEngine::advance_frame` and consume
//! dirty chunk coordinates, block updates, and `SimEvent`s produced by `step_single_tick`.
//!
//! # Major Subsystems
//! - **World, Terrain & Caves (`world`, `caves`, `biomes`, `volcano`)**: Procedural 3D voxel terrain
//!   with 16×10,240×16 sparse-section chunks (configurable world ceiling `0..=10_000`), RLE/dense
//!   sections, hybrid cave networks, volcanic regions & stratovolcanoes, and starter outpost structures.
//! - **Block, Fluid & Material Registries (`blocks`, `fluids`, `materials`)**: Centralized static
//!   tables (`BLOCK_DEFS`, `FLUID_DEFS`, `MATERIAL_DEFS`) for block metadata, unified world fluids
//!   (Water, Lava, Crude Oil), and metal/alloy/tool tiers.
//! - **Time, Seasons & Weather**: 72,000-tick day/night cycle (`DAY_CYCLE_TICKS`), 4-season
//!   `SeasonCalendar`, Markov-style seasonal weather transitions, and rare `ActiveDisaster`s
//!   (tornadoes, hurricanes, blizzards, lightning strikes, and `VolcanicEruption`).
//! - **Kinetics, Pipes & Force Fields (`kinetics`, `machines`)**: Steam boilers, windmills, water
//!   wheels, T1/T2 steam turbines & kinetic dynamos, discrete BFS torque solver, fluid/gas pipe
//!   networks with inline fittings (`Valve`, `FlowMeter`, `Regulator`, `Governor`), belts/lifts/ovens/
//!   crushers, `DistillationStill`, `MachineSpatialIndex`, and `ForceFieldEmitter` domes.
//! - **Foundry & Modular Tools (`foundry`, `tools`)**: Multiblock `CrucibleFoundry` melting/alloying,
//!   `CastingStation` tables/basins, and Clockwork Forgecraft modular forged tools (`ForgeAnvil`).
//! - **Farming & Flora**: `CropPlot` growth (modulated by season and hydration), `PlantedSapling`
//!   maturation, and tree/cactus/bamboo felling (`FallingPlantEvent`).
//! - **Kin & Combat (`kin`)**: Wild Kin spawning/AI, partner Kin summoning/riding/foraging,
//!   turn-based `EncounterState` battles, capture, and `KinAugmentation` outpost bonuses.
//! - **Players, Inventory & Crafting (`character`, `inventory`, `crafting`, `physics`)**: Multi-player
//!   state snapshots, health/shields, inventories, station-gated crafting queues, and 3D `DroppedItemEntity`
//!   physics.
//! - **Unified Fluids & Waterways (`fluids`, `water`, `waterways`)**: Queue-driven cellular simulation
//!   for Water, Lava, and Crude Oil (with reactive contact cooling) plus deterministic river watersheds.
//! - **Content Packs**: `SimulationEngine::register_pack` merges `LoadedPack` definitions (items,
//!   biomes, Kin, moves, recipes, crops, seasons, dynamos, force fields, augments) at runtime.
//!
//! # Coordinate & Time Conventions
//! - World coordinates `(wx, wy, wz)` are in integer blocks (`i32`); `+Y` is up.
//! - Simulation runs deterministically from `world_seed` via `DeterministicRng` (xorshift64).

pub mod aquatic;
pub mod biomes;
pub mod blocks;
pub mod caves;
pub mod character;
pub mod crafting;
pub mod fluids;
pub mod foundry;
pub mod inventory;
pub mod kin;
pub mod kinetics;
pub mod machines;
pub mod materials;
pub mod megastructures;
pub mod physics;
mod sim_fluids;
mod sim_steam_foundry;
#[cfg(test)]
mod sim_tests;
pub mod tools;
pub mod volcano;
pub mod water;
pub mod waterways;
pub mod world;
pub use aquatic::*;
pub use biomes::*;
pub use blocks::*;
pub use caves::*;
pub use character::*;
pub use crafting::*;
pub use fluids::*;
pub use foundry::*;
pub use inventory::*;
pub use kin::*;
pub use kinetics::*;
pub use machines::*;
pub use materials::*;
pub use megastructures::*;
pub use physics::*;
pub use tools::*;
pub use volcano::*;
pub use water::*;
pub use waterways::*;
pub use world::*;

pub use content_loader::{
    BiomeClimate, BiomeDefPack, CropPackDef, DynamoPackDef, ForceFieldPackDef, ItemDefPack,
    KinAugmentPackDef, KinBodyArchetype, KinDef, KinRarity, LoadedPack, MoveDefPack, RecipeDefPack,
    SeasonPackDef,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::Arc;

/// Default fixed simulation tick rate (20 ticks per second).
pub const DEFAULT_TICKS_PER_SECOND: u32 = 20;

/// Fixed-capacity FIFO-evicting cache with O(1) hash lookup for thread-local worldgen regions.
pub(crate) struct BoundedRegionCache<K, V> {
    map: HashMap<K, V>,
    order: VecDeque<K>,
    cap: usize,
}

impl<K: Eq + std::hash::Hash + Copy, V: Clone> BoundedRegionCache<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            map: HashMap::with_capacity(cap.min(64)),
            order: VecDeque::with_capacity(cap.min(64)),
            cap: cap.max(1),
        }
    }

    #[inline]
    pub(crate) fn get(&self, key: &K) -> Option<V> {
        self.map.get(key).cloned()
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: K, value: V) {
        if let std::collections::hash_map::Entry::Occupied(mut e) = self.map.entry(key) {
            e.insert(value);
            return;
        }
        while self.order.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(key);
        self.map.insert(key, value);
    }
}
/// Fixed simulation step duration in seconds (`0.05s` at 20 TPS).
pub const DEFAULT_TICK_DT_SECONDS: f64 = 1.0 / (DEFAULT_TICKS_PER_SECOND as f64);
/// Safe starter sanctuary radius around world origin `(0, 0)` where aggressive wild Kin cannot spawn or escalate.
pub const SPAWN_SANCTUARY_RADIUS: f32 = 64.0;
/// Maximum distance (in blocks) from a placed Workbench block to unlock station crafting.
pub const WORKBENCH_PROXIMITY_RADIUS: f32 = 6.0;

/// Persistent snapshot of a player's state, keyed by normalized player name for save/restore across sessions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedPlayerRecord {
    /// Display name of the player.
    pub name: String,
    /// Last saved world position `[x, y, z]` (eye/reference position).
    pub pos: [f32; 3],
    /// Camera yaw in radians.
    pub yaw: f32,
    /// Camera pitch in radians.
    pub pitch: f32,
    /// Player inventory (hotbar, main slots, armor/accessories).
    pub inventory: PlayerInventory,
    /// Captured Kin party/roster.
    pub roster: Vec<KinInstance>,
    /// Active game mode (e.g., Survival or Creative).
    pub mode: GameMode,
    /// Current health, max health, and shield state.
    pub health: PlayerHealthState,
    /// Character appearance, species, class, and modular traits.
    pub character: PlayerCharacterProfile,
    /// Queued timed crafting jobs for this player.
    pub crafting_queue: Vec<CraftingQueueJob>,
    /// Selected roster index for the active partner Kin.
    pub active_partner_idx: usize,
    /// Whether the active partner Kin was summoned when saved.
    pub partner_summoned: bool,
    /// UID of the currently mounted partner Kin, if any.
    pub mounted_kin_uid: Option<u64>,
    /// Whether this player has already claimed a starter class kit.
    pub granted_starter_kit: bool,
}

/// Normalizes a player name into a canonical case-insensitive save key.
pub fn normalize_player_save_key(name: &str) -> String {
    name.trim().to_ascii_lowercase()
}

/// The four-season annual cycle affecting weather probabilities, snow accumulation, and crop growth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    /// Advances to the next season in chronological order, wrapping `Winter -> Spring`.
    pub fn next(self) -> Self {
        match self {
            Season::Spring => Season::Summer,
            Season::Summer => Season::Autumn,
            Season::Autumn => Season::Winter,
            Season::Winter => Season::Spring,
        }
    }

    /// Returns the zero-based season index (`0..=3`) for Spring..Winter.
    #[inline]
    pub fn index(self) -> u32 {
        match self {
            Season::Spring => 0,
            Season::Summer => 1,
            Season::Autumn => 2,
            Season::Winter => 3,
        }
    }

    /// Returns the human-readable season name.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Season::Spring => "Spring",
            Season::Summer => "Summer",
            Season::Autumn => "Autumn",
            Season::Winter => "Winter",
        }
    }
}

/// Tracks the current season and year derived deterministically from the simulation tick count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeasonCalendar {
    /// Currently active season.
    pub current_season: Season,
    /// Current 1-based in-game year.
    pub year: u32,
    /// Number of simulation ticks per season (clamped to `>= 1`).
    pub ticks_per_season: u64,
    /// Optional growth multiplier override loaded from a `SeasonPackDef`.
    pub custom_growth_multiplier: Option<f32>,
}

impl SeasonCalendar {
    /// Creates a new calendar starting in Year 1 Spring with the given season length in ticks.
    pub fn new(ticks_per_season: u64) -> Self {
        Self {
            current_season: Season::Spring,
            year: 1,
            ticks_per_season: ticks_per_season.max(1),
            custom_growth_multiplier: None,
        }
    }

    /// Recomputes year and season from `tick`, returning `Some(new_season)` if a transition occurred.
    pub fn sync_from_tick(&mut self, tick: u64) -> Option<Season> {
        let tps = self.ticks_per_season.max(1);
        self.ticks_per_season = tps;
        let total_seasons = tick / tps;
        let computed_year = ((total_seasons / 4) + 1) as u32;
        let season_idx = total_seasons % 4;
        let computed_season = match season_idx {
            0 => Season::Spring,
            1 => Season::Summer,
            2 => Season::Autumn,
            _ => Season::Winter,
        };

        self.year = computed_year;
        if computed_season != self.current_season {
            self.current_season = computed_season;
            Some(computed_season)
        } else {
            None
        }
    }

    /// Returns the active crop growth speed multiplier (custom pack override or seasonal default).
    pub fn crop_growth_multiplier(&self) -> f32 {
        if let Some(m) = self.custom_growth_multiplier {
            return m.max(0.05);
        }
        match self.current_season {
            Season::Spring => 1.15,
            Season::Summer => 1.30,
            Season::Autumn => 0.90,
            Season::Winter => 0.35,
        }
    }
}

/// Global/regional weather state rolled periodically according to season and `WeatherSettings`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Weather {
    Clear,
    Rain,
    Thunderstorm,
    TornadoWarning,
    Hurricane,
    Snow,
    Blizzard,
}

impl Weather {
    /// Returns `true` for severe weather states that increase force-field power draw and can spawn disasters.
    pub fn is_severe(self) -> bool {
        matches!(
            self,
            Weather::Thunderstorm
                | Weather::TornadoWarning
                | Weather::Hurricane
                | Weather::Blizzard
        )
    }
}

/// Classification of an active localized environmental disaster.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisasterKind {
    Tornado,
    Hurricane,
    BlizzardFreeze,
    LightningStrike,
    VolcanicEruption,
}

/// A moving, time-bounded environmental hazard in the XZ plane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveDisaster {
    /// Unique identifier for this disaster instance.
    pub id: String,
    /// Disaster type (determines damage/protection rules).
    pub kind: DisasterKind,
    /// Current center X coordinate in world space.
    pub x: f64,
    /// Current center Z coordinate in world space.
    pub z: f64,
    /// Per-tick velocity along X (blocks/tick).
    pub vx: f64,
    /// Per-tick velocity along Z (blocks/tick).
    pub vz: f64,
    /// Horizontal radius of effect in blocks.
    pub radius: f32,
    /// Normalized intensity/severity scalar.
    pub intensity: f32,
    /// Remaining lifetime in simulation ticks.
    pub ticks_remaining: u32,
}

impl ActiveDisaster {
    /// Returns `true` if world `(x, z)` lies within this disaster's horizontal radius.
    pub fn contains_xz(&self, x: f64, z: f64) -> bool {
        let dx = x - self.x;
        let dz = z - self.z;
        let r = self.radius as f64;
        (dx * dx + dz * dz) <= (r * r)
    }

    /// Advances the disaster's position by one tick and decrements its lifetime; returns `true` if still active.
    pub fn step_tick(&mut self) -> bool {
        self.x += self.vx;
        self.z += self.vz;
        if self.ticks_remaining > 0 {
            self.ticks_remaining -= 1;
        }
        self.ticks_remaining > 0
    }
}

/// Integer 3D block coordinate in world space (`+Y` up).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlockPos {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// Category of passive outpost bonus granted by assigning a Kin to an augmentation slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KinAugmentKind {
    /// Reduces force-field wattage demand.
    ShieldEfficiency,
    /// Increases energy harvested from lightning rods during storms.
    LightningHarvest,
    /// Boosts steam boiler / thermal power generation.
    ThermalOutput,
    /// Accelerates crop growth and cargo/outpost throughput.
    CropAndCargoBoost,
}

/// Active Kin-based outpost augmentation contributing a bonus magnitude to a `KinAugmentKind`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KinAugmentation {
    /// Instance ID of the assigned Kin.
    pub kin_instance_id: String,
    /// Species ID of the assigned Kin.
    pub species_id: String,
    /// Type of outpost bonus provided.
    pub kind: KinAugmentKind,
    /// Bonus magnitude (typically fractional, e.g., `0.15` for +15%).
    pub magnitude: f32,
}

fn default_true() -> bool {
    true
}

/// Powered defensive dome emitter that protects structures and crops inside its XZ radius from disasters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForceFieldEmitter {
    /// Unique identifier for this emitter.
    pub id: String,
    /// Block position of the emitter.
    pub pos: BlockPos,
    /// Horizontal protection radius in blocks (clamped to `>= 4.0`).
    pub radius_blocks: f64,
    /// Baseline power draw in watts at reference radius (`16.0` blocks).
    pub base_watts_per_tick: f32,
    /// Additional power draw in watts during severe weather.
    pub severe_storm_extra_watts: f32,
    /// Runtime state: `true` if enabled AND sufficiently powered this tick.
    pub active: bool,
    /// User/debug toggle; when `false`, the emitter draws no power and provides no shielding.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Whether this emitter blocks wind disasters (tornadoes/hurricanes).
    pub shields_wind: bool,
    /// Whether this emitter blocks lightning strikes.
    pub shields_lightning: bool,
    /// Whether this emitter blocks blizzard/frost damage.
    pub shields_frost: bool,
}

impl ForceFieldEmitter {
    /// Creates a new enabled (initially unpowered) force-field emitter with default wattage parameters.
    pub fn new(id: impl Into<String>, pos: BlockPos, radius_blocks: f64) -> Self {
        Self {
            id: id.into(),
            pos,
            radius_blocks: radius_blocks.max(4.0),
            base_watts_per_tick: 250.0,
            severe_storm_extra_watts: 650.0,
            active: false,
            enabled: true,
            shields_wind: true,
            shields_lightning: true,
            shields_frost: true,
        }
    }

    /// Returns `true` if the emitter is currently active and `(x, z)` is within its horizontal radius.
    pub fn covers_xz(&self, x: f64, z: f64) -> bool {
        if !self.active {
            return false;
        }
        let dx = x - (self.pos.x as f64);
        let dz = z - (self.pos.z as f64);
        (dx * dx + dz * dz) <= (self.radius_blocks * self.radius_blocks)
    }

    /// Computes instantaneous wattage required by this emitter, scaling linearly with `radius_blocks / 16.0`.
    pub fn required_watts(&self, severe_weather: bool) -> f32 {
        let radius_factor = ((self.radius_blocks / 16.0) as f32).max(0.5);
        let base = self.base_watts_per_tick * radius_factor;
        if severe_weather {
            base + self.severe_storm_extra_watts * radius_factor
        } else {
            base
        }
    }
}

/// Storage chest progression tier (`Wood` 48 -> `Copper` 64 -> `Iron` 80 -> `Brass` 96 -> `Aetherium` 128).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ChestTier {
    /// Tier 1 Timber Chest (48 slots / 3×16).
    Wood,
    /// Tier 2 Copper Chest (64 slots / 4×16).
    Copper,
    /// Tier 3 Iron Chest (80 slots / 5×16).
    Iron,
    /// Tier 4 Brass Clockwork Chest (96 slots / 6×16).
    Brass,
    /// Tier 5 Aetherium Vault Chest (128 slots / 8×16).
    Aetherium,
}

impl ChestTier {
    /// Returns the world block ID for this chest tier.
    #[inline]
    pub const fn block_id(self) -> u16 {
        match self {
            ChestTier::Wood => BLOCK_CHEST_WOOD,
            ChestTier::Copper => BLOCK_CHEST_COPPER,
            ChestTier::Iron => BLOCK_CHEST_IRON,
            ChestTier::Brass => BLOCK_CHEST_BRASS,
            ChestTier::Aetherium => BLOCK_CHEST_AETHERIUM,
        }
    }

    /// Maps a world block ID to its [`ChestTier`], if any.
    #[inline]
    pub const fn from_block_id(block_id: u16) -> Option<Self> {
        match block_id {
            BLOCK_CHEST_WOOD => Some(ChestTier::Wood),
            BLOCK_CHEST_COPPER => Some(ChestTier::Copper),
            BLOCK_CHEST_IRON => Some(ChestTier::Iron),
            BLOCK_CHEST_BRASS => Some(ChestTier::Brass),
            BLOCK_CHEST_AETHERIUM => Some(ChestTier::Aetherium),
            _ => None,
        }
    }

    /// Returns the number of storage slots provided by this tier.
    #[inline]
    pub const fn slot_count(self) -> usize {
        match self {
            ChestTier::Wood => 48,
            ChestTier::Copper => 64,
            ChestTier::Iron => 80,
            ChestTier::Brass => 96,
            ChestTier::Aetherium => 128,
        }
    }

    /// Returns the human-readable name for this tier.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            ChestTier::Wood => "Timber Chest",
            ChestTier::Copper => "Copper Chest",
            ChestTier::Iron => "Iron Chest",
            ChestTier::Brass => "Brass Chest",
            ChestTier::Aetherium => "Aetherium Vault",
        }
    }

    /// Returns the 1-based tier index (`1..=5`).
    #[inline]
    pub const fn tier_number(self) -> u8 {
        match self {
            ChestTier::Wood => 1,
            ChestTier::Copper => 2,
            ChestTier::Iron => 3,
            ChestTier::Brass => 4,
            ChestTier::Aetherium => 5,
        }
    }

    /// Returns the next upgrade tier, or `None` if already at [`ChestTier::Aetherium`].
    #[inline]
    pub const fn next_tier(self) -> Option<Self> {
        match self {
            ChestTier::Wood => Some(ChestTier::Copper),
            ChestTier::Copper => Some(ChestTier::Iron),
            ChestTier::Iron => Some(ChestTier::Brass),
            ChestTier::Brass => Some(ChestTier::Aetherium),
            ChestTier::Aetherium => None,
        }
    }

    /// Returns the dedicated upgrade kit `item_id` that upgrades *from* this tier to [`Self::next_tier`].
    #[inline]
    pub const fn upgrade_kit_item_id(self) -> Option<&'static str> {
        match self {
            ChestTier::Wood => Some("aetherwork:copper_chest_upgrade"),
            ChestTier::Copper => Some("aetherwork:iron_chest_upgrade"),
            ChestTier::Iron => Some("aetherwork:brass_chest_upgrade"),
            ChestTier::Brass => Some("aetherwork:aetherium_chest_upgrade"),
            ChestTier::Aetherium => None,
        }
    }

    /// Returns the direct ingot `(item_id, count)` cost to upgrade this chest in-UI without a kit.
    #[inline]
    pub const fn upgrade_material_cost(self) -> Option<(&'static str, u32)> {
        match self {
            ChestTier::Wood => Some(("aetherwork:copper_ingot", 4)),
            ChestTier::Copper => Some(("aetherwork:iron_ingot", 4)),
            ChestTier::Iron => Some(("aetherwork:brass_ingot", 4)),
            ChestTier::Brass => Some(("aetherwork:aetherium_ingot", 4)),
            ChestTier::Aetherium => None,
        }
    }

    /// Returns the RGB accent color used by the 3D chest trim and UI header.
    #[inline]
    pub const fn accent_rgb(self) -> [f32; 3] {
        match self {
            ChestTier::Wood => [0.76, 0.56, 0.30],
            ChestTier::Copper => [0.88, 0.50, 0.28],
            ChestTier::Iron => [0.78, 0.82, 0.88],
            ChestTier::Brass => [0.92, 0.76, 0.28],
            ChestTier::Aetherium => [0.46, 0.84, 1.00],
        }
    }
}

/// Persistent in-world storage chest state at `pos`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChestStorage {
    /// World voxel coordinates of the chest block.
    pub pos: BlockPos,
    /// Current storage tier (`Wood`..`Aetherium`).
    pub tier: ChestTier,
    /// Stored item slots (length always matches `tier.slot_count()`).
    pub slots: Vec<Option<ItemStack>>,
    /// Cardinal facing direction (`0 = +Z`, `1 = -X`, `2 = -Z`, `3 = +X`) toward the player.
    #[serde(default)]
    pub facing: u8,
}

impl ChestStorage {
    /// Creates an empty chest of `tier` at `pos`.
    pub fn new(pos: BlockPos, tier: ChestTier) -> Self {
        Self {
            pos,
            tier,
            slots: vec![None; tier.slot_count()],
            facing: 0,
        }
    }

    /// Updates `self.tier` and resizes `self.slots`, preserving existing stored items.
    pub fn set_tier(&mut self, new_tier: ChestTier) {
        self.tier = new_tier;
        self.slots.resize(new_tier.slot_count(), None);
    }

    /// Inserts `stack` into matching partial stacks or empty slots, returning any leftover.
    pub fn insert_stack(&mut self, mut stack: ItemStack) -> Option<ItemStack> {
        if stack.count == 0 {
            return None;
        }
        let max_stack = max_stack_size_for_item(&stack.item_id);
        for existing in self.slots.iter_mut().flatten() {
            if existing.item_id == stack.item_id && existing.count < max_stack {
                let take = (max_stack - existing.count).min(stack.count);
                existing.count += take;
                stack.count -= take;
                if stack.count == 0 {
                    return None;
                }
            }
        }
        for slot in &mut self.slots {
            if slot.is_none() {
                let put = stack.count.min(max_stack);
                *slot = Some(ItemStack {
                    item_id: stack.item_id.clone(),
                    count: put,
                });
                stack.count -= put;
                if stack.count == 0 {
                    return None;
                }
            }
        }
        Some(stack)
    }
}

/// A planted crop plot tracked by the simulation for staged growth, hydration, and disaster vulnerability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CropPlot {
    /// Unique identifier for this crop plot.
    pub id: String,
    /// World block position of the crop.
    pub pos: BlockPos,
    /// Crop definition ID (matches `CropPackDef::id`).
    pub crop_id: String,
    /// Current growth stage (`0..=max_stage`).
    pub stage: u8,
    /// Final mature stage index.
    pub max_stage: u8,
    /// Accumulated growth progress within the current stage.
    pub ticks_in_stage: u32,
    /// Base ticks required to advance one stage (before seasonal/hydration/augment multipliers).
    pub growth_ticks_per_stage: u32,
    /// Whether the plot is currently hydrated (by rain or nearby water).
    pub hydrated: bool,
    /// Speed multiplier applied when `hydrated` is `true`.
    pub hydrated_speed_multiplier: f32,
    /// Transient cached index into active biome list (skipped on serde).
    #[serde(skip)]
    pub cached_biome_idx: Option<usize>,
}

/// Human-readable inspection data for the block currently targeted by a player's crosshair raycast.
#[derive(Debug, Clone, PartialEq)]
pub struct LookTargetInfo {
    /// World block coordinates `[x, y, z]`.
    pub coords: [i32; 3],
    /// Numeric block ID at `coords`.
    pub block_id: u16,
    /// Localized/display name of the block or crop.
    pub display_name: String,
    /// Content namespace (e.g., `"core"` or pack namespace).
    pub namespace: String,
    /// Short HUD badge code for the block.
    pub short_code: String,
    /// Representative RGBA color swatch `[r, g, b, a]` in `0.0..=1.0`.
    pub swatch_rgba: [f32; 4],
    /// Extra contextual detail (e.g., water level, crop stage, hydration).
    pub detail: String,
}

/// Fixed-timestep accumulator configuration for `SimulationEngine::advance_frame`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TickConfig {
    /// Target simulation ticks per second (default: `20`).
    pub ticks_per_second: u32,
    /// Upper clamp on a single frame's `dt_seconds` to prevent spiral-of-death after stalls.
    pub max_frame_dt_seconds: f64,
    /// Maximum number of fixed ticks executed per `advance_frame` call.
    pub max_substeps_per_frame: u32,
}

impl Default for TickConfig {
    fn default() -> Self {
        Self {
            ticks_per_second: DEFAULT_TICKS_PER_SECOND,
            max_frame_dt_seconds: 0.15,
            max_substeps_per_frame: 3,
        }
    }
}

fn default_weather_min_duration_secs() -> u32 {
    180
}

fn default_weather_max_duration_secs() -> u32 {
    420
}

fn default_weather_scale_one() -> f32 {
    1.0
}

fn default_disaster_cooldown_secs() -> u32 {
    1_200
}

/// Tunable parameters governing weather duration, transition frequency, and disaster rarity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WeatherSettings {
    /// Minimum weather pattern duration in seconds before scaling (clamped to `10..=86_400`).
    #[serde(default = "default_weather_min_duration_secs")]
    pub min_duration_secs: u32,
    /// Maximum weather pattern duration in seconds before scaling (clamped to `min_duration_secs..=86_400`).
    #[serde(default = "default_weather_max_duration_secs")]
    pub max_duration_secs: u32,
    /// Multiplier on weather transition speed (`0.0` freezes weather; higher values shorten durations).
    #[serde(default = "default_weather_scale_one")]
    pub change_frequency: f32,
    /// Multiplier on disaster spawn probability (`0.0` disables random disasters).
    #[serde(default = "default_weather_scale_one")]
    pub disaster_frequency: f32,
    /// Minimum cooldown in seconds between consecutive random disasters.
    #[serde(default = "default_disaster_cooldown_secs")]
    pub disaster_cooldown_secs: u32,
}

impl Default for WeatherSettings {
    fn default() -> Self {
        Self {
            min_duration_secs: default_weather_min_duration_secs(),
            max_duration_secs: default_weather_max_duration_secs(),
            change_frequency: default_weather_scale_one(),
            disaster_frequency: default_weather_scale_one(),
            disaster_cooldown_secs: default_disaster_cooldown_secs(),
        }
    }
}

impl WeatherSettings {
    /// Returns a copy with all fields clamped to safe, finite simulation bounds.
    pub fn sanitized(self) -> Self {
        let min_duration_secs = self.min_duration_secs.clamp(10, 86_400);
        let max_duration_secs = self.max_duration_secs.clamp(min_duration_secs, 86_400);
        let change_frequency = if self.change_frequency.is_finite() {
            self.change_frequency.clamp(0.0, 20.0)
        } else {
            1.0
        };
        let disaster_frequency = if self.disaster_frequency.is_finite() {
            self.disaster_frequency.clamp(0.0, 10.0)
        } else {
            1.0
        };
        let disaster_cooldown_secs = self.disaster_cooldown_secs.min(86_400);
        Self {
            min_duration_secs,
            max_duration_secs,
            change_frequency,
            disaster_frequency,
            disaster_cooldown_secs,
        }
    }

    /// Rolls a deterministic duration in ticks for `weather`, scaling clear/severe patterns and `change_frequency`.
    pub fn roll_duration_ticks(self, ticks_per_second: u32, rng_val: u32, weather: Weather) -> u32 {
        let s = self.sanitized();
        let tps = ticks_per_second.max(1);
        let span = (s.max_duration_secs - s.min_duration_secs).saturating_add(1);
        let base_secs = s.min_duration_secs + (rng_val % span);
        // Clear skies linger slightly longer; severe storms pass faster.
        let weather_scale = match weather {
            Weather::Clear => 1.25,
            Weather::TornadoWarning | Weather::Hurricane | Weather::Blizzard => 0.45,
            _ => 1.0,
        };
        let freq = s.change_frequency.max(0.05);
        let scaled_secs = ((base_secs as f32) * weather_scale / freq).clamp(10.0, 86_400.0);
        (scaled_secs * (tps as f32)).round().max(tps as f32) as u32
    }

    /// Converts `disaster_cooldown_secs` into simulation ticks at the given tick rate.
    pub fn disaster_cooldown_ticks(self, ticks_per_second: u32) -> u32 {
        let s = self.sanitized();
        let tps = ticks_per_second.max(1);
        s.disaster_cooldown_secs.saturating_mul(tps)
    }
}

/// High-level simulation events emitted during `step_single_tick` for UI, audio, and logging consumers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SimEvent {
    SeasonChanged {
        tick: u64,
        season: Season,
        year: u32,
    },
    WeatherChanged {
        tick: u64,
        weather: Weather,
    },
    DisasterSpawned {
        tick: u64,
        id: String,
        kind: DisasterKind,
    },
    PlayerDamaged {
        tick: u64,
        player_id: u64,
        amount: f32,
        source: String,
    },
    PlayerRespawned {
        tick: u64,
        player_id: u64,
    },
}

/// 30 minutes (36,000 ticks @ 20 TPS) for day and 30 minutes (36,000 ticks @ 20 TPS) for night.
pub const DAY_HALF_TICKS: u64 = 36_000;
/// Full 60-minute (72,000 ticks @ 20 TPS) day-night cycle length.
pub const DAY_CYCLE_TICKS: u64 = DAY_HALF_TICKS * 2;
/// 09:00 morning start (0 ticks = 06:00 sunrise, 18,000 = 12:00 noon, 36,000 = 18:00 dusk, 54,000 = 00:00 midnight).
pub const DEFAULT_START_TIME_TICKS: u64 = 9_000;

/// Named time-of-day presets used by debug commands and HUD controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimePreset {
    Dawn,
    Noon,
    Dusk,
    Midnight,
}

impl TimePreset {
    /// Returns the tick offset within `0..DAY_CYCLE_TICKS` corresponding to this preset.
    pub fn tick_of_day(self) -> u64 {
        match self {
            Self::Dawn => 0,
            Self::Noon => DAY_HALF_TICKS / 2,
            Self::Dusk => DAY_HALF_TICKS,
            Self::Midnight => DAY_HALF_TICKS + DAY_HALF_TICKS / 2,
        }
    }

    /// Returns a display label with the corresponding 24-hour clock time.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dawn => "Dawn (06:00)",
            Self::Noon => "Noon (12:00)",
            Self::Dusk => "Dusk (18:00)",
            Self::Midnight => "Midnight (00:00)",
        }
    }
}

/// Administrative/debug commands executed via `SimulationEngine::execute_debug_command`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DebugCommand {
    SetWeather(Weather),
    SpawnDisaster {
        kind: DisasterKind,
    },
    ClearDisasters,
    AdvanceSeason,
    SetSeason(Season),
    SetTimePreset(TimePreset),
    AdvanceTimeTicks(u64),
    ToggleTimePause,
    SetForceFieldsEnabled(bool),
    GiveItem {
        item_id: String,
        count: u32,
    },
    ClearInventory,
    SpawnWildKin {
        species_id: Option<String>,
    },
    SpawnAggressiveKin {
        species_id: Option<String>,
    },
    SpawnRandomKinByRarity {
        rarity: KinRarity,
    },
    CalmAllWildKin,
    GrantRosterKin {
        species_id: String,
        level: u32,
    },
    /// Heals all Kin in the player's roster to full HP and optionally grants +1 level.
    HealAndLevelRoster {
        level_up: bool,
    },
    /// Grants enough XP to level up every Kin in the player's roster by +1 without altering HP.
    LevelUpRoster,
    HealPlayerFull,
    DamagePlayer {
        amount: u32,
    },
    GrantPlayerShield {
        amount: u32,
    },
    AdjustPlayerMaxHp {
        delta: i32,
    },
    GrowAllCrops,
    ChargePowerGrid,
    SetGameMode(GameMode),
    TeleportSpawn,
    TeleportTo {
        x: i32,
        y: Option<i32>,
        z: i32,
        label: String,
    },
}

/// Deterministic xorshift64 PRNG used for reproducible world/weather/AI simulation from `world_seed`.
#[derive(Debug, Clone, Copy)]
struct DeterministicRng(u64);

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        // Avoid the xorshift64 fixed-point at 0 by substituting the golden-ratio constant.
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Plant structure category for animated felling events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FallingPlantKind {
    Tree,
    Cactus,
    Bamboo,
}

/// Single voxel block belonging to a felled plant, stored relative to the event's `pivot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FallingPlantBlock {
    pub dx: i16,
    pub dy: i16,
    pub dz: i16,
    pub block_id: u16,
}

/// Visual/physics event emitted when a tree, cactus, or bamboo stalk is felled so the client can animate it tipping over.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallingPlantEvent {
    pub id: u64,
    pub pivot: [f32; 3],
    pub fall_yaw: f32,
    pub kind: FallingPlantKind,
    pub duration_secs: f32,
    pub blocks: Vec<FallingPlantBlock>,
}

/// Physical item dropped in the 3D world (falls with gravity, merges nearby identical stacks,
/// and magnetically flies into nearby players' inventories after a short grace delay).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DroppedItemEntity {
    pub id: u64,
    pub item_id: String,
    pub count: u32,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub age_ticks: u32,
    pub pickup_delay_ticks: u16,
}

/// A player-planted sapling ticking toward full tree generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlantedSapling {
    pub pos: BlockPos,
    pub block_id: u16,
    pub growth_ticks: u32,
    pub required_ticks: u32,
}

/// An in-world Arc Furnace block that smelts ores, bakes bread, or fires glass/coal over ticks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldFurnace {
    pub pos: BlockPos,
    pub input_item: Option<(String, u32)>,
    pub output_item: Option<(String, u32)>,
    #[serde(default)]
    pub pending_output: Option<(String, u32)>,
    #[serde(default)]
    pub fuel_ticks_remaining: u32,
    pub progress_ticks: u32,
    pub total_ticks: u32,
}

impl WorldFurnace {
    pub const TICKS_PER_COAL: u32 = 200;

    pub fn new(pos: BlockPos) -> Self {
        Self {
            pos,
            input_item: None,
            output_item: None,
            pending_output: None,
            fuel_ticks_remaining: 0,
            progress_ticks: 0,
            total_ticks: 45,
        }
    }

    /// Maps an input item ID to `(output_id, output_count, duration_ticks)` for in-world smelting/baking.
    pub fn resolve_smelt(input_id: &str) -> Option<(&'static str, u32, u32)> {
        match input_id {
            "aetherwork:raw_copper" | "aetherwork:copper_dust" => {
                Some(("aetherwork:copper_ingot", 1, 45))
            }
            "aetherwork:raw_iron" | "aetherwork:iron_dust" => {
                Some(("aetherwork:iron_ingot", 1, 55))
            }
            "aetherwork:raw_gold" | "aetherwork:gold_dust" => {
                Some(("aetherwork:gold_ingot", 1, 60))
            }
            "aetherwork:raw_zinc" | "aetherwork:zinc_dust" => {
                Some(("aetherwork:zinc_ingot", 1, 45))
            }
            "aetherwork:raw_tin" | "aetherwork:tin_dust" => Some(("aetherwork:tin_ingot", 1, 40)),
            "aetherwork:raw_silver" | "aetherwork:silver_dust" => {
                Some(("aetherwork:silver_ingot", 1, 55))
            }
            "aetherwork:raw_lead" | "aetherwork:lead_dust" => {
                Some(("aetherwork:lead_ingot", 1, 45))
            }
            "aetherwork:raw_aluminum" | "aetherwork:aluminum_dust" => {
                Some(("aetherwork:aluminum_ingot", 1, 60))
            }
            "aetherwork:dough" => Some(("aetherwork:bread", 2, 40)),
            "aetherwork:timber_log" => Some(("aetherwork:aether_coal", 1, 40)),
            "aetherwork:desert_sand" | "aetherwork:red_sand" => {
                Some(("aetherwork:aether_glass", 1, 50))
            }
            "aetherwork:storm_slate" => Some(("aetherwork:volcanic_basalt", 1, 45)),
            _ => None,
        }
    }
}

/// Authoritative world and gameplay simulation state.
///
/// Advances in fixed-size steps via `step_single_tick` (or `advance_frame` with an accumulator).
#[derive(Debug, Clone)]
pub struct SimulationEngine {
    /// Master seed used for deterministic terrain generation and `rng`.
    pub world_seed: u64,
    /// Maximum world build height (`Y` ceiling in blocks).
    pub world_ceiling: u32,
    /// Total number of simulation ticks elapsed since world creation.
    pub tick_count: u64,
    /// Current tick counter for the day/night cycle (wraps modulo `DAY_CYCLE_TICKS` on read).
    pub time_of_day_ticks: u64,
    /// When `true`, `time_of_day_ticks` does not advance during `step_single_tick`.
    pub time_paused: bool,
    /// Sub-tick leftover time accumulated across `advance_frame` calls.
    pub accumulator_seconds: f64,
    /// Fixed-timestep configuration.
    pub config: TickConfig,
    /// Weather duration and disaster frequency settings.
    pub weather_settings: WeatherSettings,
    /// Current season and year tracker.
    pub calendar: SeasonCalendar,
    /// Active global weather state.
    pub weather: Weather,
    /// Ticks remaining before the next weather roll.
    pub weather_ticks_remaining: u32,
    /// Remaining cooldown ticks before another random disaster may spawn.
    pub disaster_cooldown_ticks: u32,
    /// Currently active localized disasters.
    pub active_disasters: Vec<ActiveDisaster>,
    /// World coordinates of placed lightning rods (harvest storm energy and protect nearby targets).
    pub lightning_rod_positions: Vec<BlockPos>,
    /// World coordinates of placed Healing Crystals.
    pub healing_crystals: Vec<BlockPos>,
    /// Placed tiered storage chests and their item inventories.
    pub chests: Vec<ChestStorage>,
    /// Cardinal facing overrides (`0 = +Z`, `1 = -X`, `2 = -Z`, `3 = +X`) for placed stations/chests.
    pub block_facings: HashMap<BlockPos, u8>,
    /// Monotonic counter incremented whenever `block_facings` changes (including in-place updates).
    pub block_facings_epoch: u64,
    /// Active crop plots being simulated.
    pub crop_plots: Vec<CropPlot>,
    /// Placed force-field emitters.
    pub force_fields: Vec<ForceFieldEmitter>,
    /// Active Kin augmentations assigned to outpost slots.
    pub active_kin_augments: Vec<KinAugmentation>,
    /// Total electrical power supplied this tick in watts.
    pub electrical_supplied_w: f32,
    /// Total electrical power demanded by consumers (e.g., force fields) this tick in watts.
    pub electrical_demand_w: f32,
    /// Stored battery energy in watt-hours.
    pub battery_stored_wh: f64,
    /// Global winter snow depth scalar (`0.0..=1.0`).
    pub snow_accumulation: f32,
    /// Chunk coordinates dirtied by seasonal snow placement/melting.
    pub seasonal_dirty_chunks: BTreeSet<(i32, i32)>,
    /// FIFO queues of block coordinates pending cellular fluid updates, indexed by [`WorldFluidKind::index`].
    pub fluid_queues: [VecDeque<(i32, i32, i32)>; FLUID_COUNT],
    /// O(1) membership mirrors of `fluid_queues` to avoid per-tick/per-chunk-load queue scans.
    pub fluid_queue_sets: [HashSet<(i32, i32, i32)>; FLUID_COUNT],
    /// Reusable visited set scratch buffer for `step_fluid_queue_with_scratch`.
    pub(crate) fluid_visited_scratch: HashSet<(i32, i32, i32)>,
    /// Set whenever a windmill bearing, sail block, or chunk hosting windmills changes.
    pub(crate) windmill_sails_dirty: bool,
    /// Chunk coordinates dirtied by water simulation steps.
    pub water_dirty_chunks: BTreeSet<(i32, i32)>,
    /// Incremental block updates `(wx, wy, wz, block_id)` for client mesh/network sync.
    pub dirty_block_updates: Vec<(i32, i32, i32, u16)>,
    /// Set if `dirty_block_updates` exceeded its per-frame cap and requires full chunk remeshing.
    pub dirty_block_updates_overflow: bool,
    /// Queued plant felling animations to be consumed by the client renderer.
    pub pending_falling_plants: Vec<FallingPlantEvent>,
    /// Queued high-level simulation events emitted during ticks.
    pub events: Vec<SimEvent>,

    /// Registered content packs in load order.
    pub packs: Vec<LoadedPack>,
    /// Item definitions keyed by item ID.
    pub pack_items: HashMap<String, ItemDefPack>,
    /// Overworld biome definitions (augmented/overridden by packs).
    pub pack_biomes: Vec<BiomeDefPack>,
    /// Kin species definitions keyed by species ID.
    pub pack_kin: HashMap<String, KinDef>,
    /// Precomputed set of biome IDs that have at least one swimming-capable native/preferred Kin.
    swimmer_native_biomes: HashSet<String>,
    /// Reusable scratch buffer for per-tick wild Kin separation pushes.
    wild_sep_scratch: Vec<[f32; 2]>,
    /// Kin combat move definitions keyed by move ID.
    pub pack_moves: HashMap<String, MoveDefPack>,
    /// Crafting recipes registered from content packs.
    pub pack_recipes: Vec<RecipeDefPack>,
    /// Merged active recipes (`default_recipes()` overridden/extended by `pack_recipes`).
    merged_recipes: Vec<RecipeDefPack>,
    /// Crop definitions keyed by crop ID.
    pub pack_crops: HashMap<String, CropPackDef>,
    /// Seasonal growth overrides keyed by `Season`.
    pub pack_seasons: HashMap<Season, SeasonPackDef>,
    /// Kinetic dynamo definitions from content packs.
    pub pack_dynamos: Vec<DynamoPackDef>,
    /// Force-field emitter definitions from content packs.
    pub pack_force_fields: Vec<ForceFieldPackDef>,
    /// Kin augmentation definitions keyed by species ID.
    pub pack_kin_augments: HashMap<String, KinAugmentPackDef>,

    /// Loaded voxel terrain chunks keyed by `(cx, cz)` chunk coordinates.
    pub chunks: BTreeMap<(i32, i32), VoxelChunk>,
    /// RLE-compressed modified chunks evicted from `chunks` so singleplayer edits survive
    /// exploration and save/autosave cycles.
    pub archived_chunks: HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    /// Connected/active players keyed by `player_id`.
    pub players: BTreeMap<u64, RemotePlayerState>,
    /// Persistent player save records keyed by `normalize_player_save_key(name)`.
    pub saved_players: BTreeMap<String, SavedPlayerRecord>,
    /// Placed steam boilers in the world.
    pub boilers: Vec<SteamBoiler>,
    /// Placed windmill bearings in the world.
    pub windmills: Vec<WindmillBearing>,
    /// Placed water wheels in the world.
    pub water_wheels: Vec<WaterWheel>,
    /// Placed kinetic dynamos in the world.
    pub dynamos: Vec<KineticDynamo>,
    /// Discrete Create-style kinetic network graph (shafts, cogwheels, gearboxes, clutches, sources, consumers).
    pub kinetic_graph: KineticNetworkGraph,
    /// Placed mechanical belts spanning between shafts.
    pub mechanical_belts: Vec<MechanicalBelt>,
    /// Placed vertical conveyor lifts with configurable height and reversible flow.
    pub conveyor_lifts: Vec<ConveyorLift>,
    /// Placed 3×1×2 tunnel food ovens with internal belts and configurable speed & temperature.
    pub food_ovens: Vec<FoodOven>,
    /// Placed tiered fluid/gas pipe nodes.
    pub fluid_pipes: Vec<FluidPipeNode>,
    /// Placed kinetic mechanical water pumps.
    pub mechanical_pumps: Vec<MechanicalPump>,
    /// Placed variable-size multiblock high-pressure boilers.
    pub multiblock_boilers: Vec<MultiblockBoiler>,
    /// Placed pressurized steam tanks (explode if overpressured).
    pub pressure_tanks: Vec<PressureTank>,
    /// Placed high-output kinetic steam turbines.
    pub steam_turbines: Vec<SteamTurbine>,
    /// Placed CO2 exhaust tanks and filters.
    pub exhaust_units: Vec<ExhaustUnit>,
    /// Placed multiblock Crucible Foundries (molten metal smelting & alloying).
    pub crucible_foundries: Vec<CrucibleFoundry>,
    /// Placed Crucible Pour Spouts (mounted against foundry walls to pour into casting molds).
    pub crucible_spouts: Vec<BlockPos>,
    /// Placed Casting Tables (`144 mB`) and Casting Basins (`1,296 mB`).
    pub casting_stations: Vec<CastingStation>,
    /// Placed Tinker's Assembly Benches for modular tool assembly, repair, and augments.
    pub forge_anvils: Vec<ForgeAnvil>,
    /// Placed Fractional Distillation Stills refining crude oil into fuel and byproducts.
    pub distillation_stills: Vec<DistillationStill>,
    /// Placed vertical gravity chutes.
    pub kinetic_chutes: Vec<KineticChute>,
    /// Placed item funnels connecting chests with belts, chutes, or machines.
    pub kinetic_funnels: Vec<KineticFunnel>,
    /// Placed kinetic processing machines (Press, Saw, EncasedFan, Millstone, Loom, Mixer).
    pub kinetic_machines: Vec<KineticMachine>,
    /// Placed in-world Arc Furnaces capable of autonomous timed smelting and baking.
    pub world_furnaces: Vec<WorldFurnace>,
    /// Runtime O(1) spatial hash index mapping every machine footprint cell to its vector slot.
    pub machine_index: MachineSpatialIndex,
    /// Aggregated kinetic/electrical grid telemetry for HUD display.
    pub kinetic_summary: KineticGridSummary,
    /// Active wild Kin entities in the world.
    pub wild_kin: Vec<WildKinEntity>,
    /// Physical dropped item entities in the world.
    pub dropped_items: Vec<DroppedItemEntity>,
    /// Player-planted saplings awaiting maturation.
    pub planted_saplings: Vec<PlantedSapling>,
    /// Recently planted wild flora (reeds/berry bushes) that only return their shoot if broken early.
    pub maturing_flora: HashMap<BlockPos, u32>,
    /// Player IDs whose inventories changed and need UI/network sync.
    pub dirty_inventory_players: BTreeSet<u64>,
    /// Per-player inventories keyed by `player_id`.
    pub player_inventories: BTreeMap<u64, PlayerInventory>,
    /// Per-player active timed crafting queues.
    pub player_crafting_queues: BTreeMap<u64, Vec<CraftingQueueJob>>,
    /// Per-player captured Kin rosters.
    pub player_rosters: BTreeMap<u64, Vec<KinInstance>>,
    /// Per-player game modes (Survival/Creative).
    pub player_modes: BTreeMap<u64, GameMode>,
    /// Per-player health and shield state.
    pub player_health: BTreeMap<u64, PlayerHealthState>,
    /// Per-player character profile (species, gender, class, traits).
    pub player_characters: BTreeMap<u64, PlayerCharacterProfile>,
    /// Active turn-based Kin encounters keyed by `player_id`.
    pub active_encounters: BTreeMap<u64, EncounterState>,
    /// Summoned partner Kin entities keyed by `player_id`.
    pub partner_kin: BTreeMap<u64, PartnerKinEntity>,
    /// Selected roster index for each player's partner Kin.
    pub player_partner_roster_idx: BTreeMap<u64, usize>,
    /// Whether each player's partner Kin is currently summoned into the world.
    pub player_partner_summoned: BTreeMap<u64, bool>,
    /// Active player-to-mounted-entity mapping (`player_id -> mount_uid`).
    pub player_mounts: BTreeMap<u64, u64>,
    /// Normalized player names that have already claimed their one-time starter class kit.
    pub granted_starter_kits: BTreeSet<String>,
    /// Per-player cooldown ticks for partner Kin autonomous actions (foraging/defense).
    partner_action_cooldowns: BTreeMap<u64, u32>,
    /// Most recent status/feedback toast message per player.
    pub last_player_feedback: BTreeMap<u64, String>,
    /// Monotonic entity UID allocator.
    pub next_entity_uid: u64,
    /// Reusable scratch buffer for column coordinates during seasonal snow updates.
    snow_coords_scratch: Vec<(i32, i32)>,

    /// Deterministic PRNG driving weather, spawns, and combat rolls.
    rng: DeterministicRng,
}

impl SimulationEngine {
    /// Returns the world sea-level Y coordinate for the configured `world_ceiling`.
    pub fn sea_level(&self) -> i32 {
        sea_level_for_ceiling(self.world_ceiling)
    }

    /// Returns all active overworld biomes (including any modded biomes loaded from content packs).
    pub fn active_biomes(&self) -> &[BiomeDefPack] {
        if self.pack_biomes.is_empty() {
            builtin_biomes()
        } else {
            &self.pack_biomes
        }
    }

    /// Creates a new simulation engine with `DEFAULT_WORLD_CEILING` and the given seed and tick config.
    pub fn new(world_seed: u64, config: TickConfig) -> Self {
        Self::new_with_config(world_seed, DEFAULT_WORLD_CEILING, config)
    }

    /// Creates a new simulation engine with an explicit `world_ceiling` (clamped to valid bounds).
    pub fn new_with_config(world_seed: u64, world_ceiling: u32, config: TickConfig) -> Self {
        let mut rng = DeterministicRng::new(world_seed);
        let weather_settings = WeatherSettings::default();
        let initial_weather_ticks = weather_settings.roll_duration_ticks(
            config.ticks_per_second,
            rng.next_u32(),
            Weather::Clear,
        );
        Self {
            world_seed,
            world_ceiling: clamp_world_ceiling(world_ceiling),
            tick_count: 0,
            time_of_day_ticks: DEFAULT_START_TIME_TICKS,
            time_paused: false,
            accumulator_seconds: 0.0,
            config,
            weather_settings,
            calendar: SeasonCalendar::new(24_000),
            weather: Weather::Clear,
            weather_ticks_remaining: initial_weather_ticks,
            disaster_cooldown_ticks: 0,
            active_disasters: Vec::new(),
            lightning_rod_positions: Vec::new(),
            healing_crystals: Vec::new(),
            chests: Vec::new(),
            block_facings: HashMap::new(),
            block_facings_epoch: 0,
            crop_plots: Vec::new(),
            force_fields: Vec::new(),
            active_kin_augments: Vec::new(),
            electrical_supplied_w: 1_500.0,
            electrical_demand_w: 0.0,
            battery_stored_wh: 500.0,
            snow_accumulation: 0.0,
            seasonal_dirty_chunks: BTreeSet::new(),
            fluid_queues: std::array::from_fn(|_| VecDeque::new()),
            fluid_queue_sets: std::array::from_fn(|_| HashSet::new()),
            fluid_visited_scratch: HashSet::new(),
            windmill_sails_dirty: true,
            water_dirty_chunks: BTreeSet::new(),
            dirty_block_updates: Vec::new(),
            dirty_block_updates_overflow: false,
            pending_falling_plants: Vec::new(),
            events: Vec::new(),
            packs: Vec::new(),
            pack_items: HashMap::new(),
            pack_biomes: default_biomes(),
            pack_kin: HashMap::new(),
            swimmer_native_biomes: HashSet::new(),
            wild_sep_scratch: Vec::new(),
            pack_moves: HashMap::new(),
            pack_recipes: Vec::new(),
            merged_recipes: default_recipes(),
            pack_crops: HashMap::new(),
            pack_seasons: HashMap::new(),
            pack_dynamos: Vec::new(),
            pack_force_fields: Vec::new(),
            pack_kin_augments: HashMap::new(),
            chunks: BTreeMap::new(),
            archived_chunks: HashMap::new(),
            players: BTreeMap::new(),
            saved_players: BTreeMap::new(),
            boilers: Vec::new(),
            windmills: Vec::new(),
            water_wheels: Vec::new(),
            dynamos: Vec::new(),
            kinetic_graph: KineticNetworkGraph::default(),
            mechanical_belts: Vec::new(),
            conveyor_lifts: Vec::new(),
            food_ovens: Vec::new(),
            fluid_pipes: Vec::new(),
            mechanical_pumps: Vec::new(),
            multiblock_boilers: Vec::new(),
            pressure_tanks: Vec::new(),
            steam_turbines: Vec::new(),
            exhaust_units: Vec::new(),
            crucible_foundries: Vec::new(),
            crucible_spouts: Vec::new(),
            casting_stations: Vec::new(),
            forge_anvils: Vec::new(),
            distillation_stills: Vec::new(),
            kinetic_chutes: Vec::new(),
            kinetic_funnels: Vec::new(),
            kinetic_machines: Vec::new(),
            world_furnaces: Vec::new(),
            machine_index: MachineSpatialIndex::new(),
            kinetic_summary: KineticGridSummary::default(),
            wild_kin: Vec::new(),
            dropped_items: Vec::new(),
            planted_saplings: Vec::new(),
            maturing_flora: HashMap::new(),
            dirty_inventory_players: BTreeSet::new(),
            player_inventories: BTreeMap::new(),
            player_crafting_queues: BTreeMap::new(),
            player_rosters: BTreeMap::new(),
            player_modes: BTreeMap::new(),
            player_health: BTreeMap::new(),
            player_characters: BTreeMap::new(),
            active_encounters: BTreeMap::new(),
            partner_kin: BTreeMap::new(),
            player_partner_roster_idx: BTreeMap::new(),
            player_partner_summoned: BTreeMap::new(),
            player_mounts: BTreeMap::new(),
            granted_starter_kits: BTreeSet::new(),
            partner_action_cooldowns: BTreeMap::new(),
            last_player_feedback: BTreeMap::new(),
            next_entity_uid: 100,
            snow_coords_scratch: Vec::new(),
            rng,
        }
    }

    /// Returns the raw deterministic PRNG state for world save persistence.
    pub fn rng_state(&self) -> u64 {
        self.rng.0
    }

    /// Restores the raw deterministic PRNG state from a saved snapshot.
    pub fn set_rng_state(&mut self, state: u64) {
        self.rng = DeterministicRng::new(state);
    }

    /// Marks `player_name` as having claimed a starter class kit; returns `true` only the first time.
    pub fn mark_starter_kit_granted(&mut self, player_name: &str) -> bool {
        let key = normalize_player_save_key(player_name);
        if key.is_empty() {
            return false;
        }
        self.granted_starter_kits.insert(key)
    }

    /// Returns `true` if `player_name` has already claimed a starter class kit.
    pub fn has_granted_starter_kit(&self, player_name: &str) -> bool {
        let key = normalize_player_save_key(player_name);
        !key.is_empty() && self.granted_starter_kits.contains(&key)
    }

    /// Pops and returns the latest unread feedback toast for `player_id`, if any.
    pub fn take_player_feedback(&mut self, player_id: u64) -> Option<String> {
        self.last_player_feedback.remove(&player_id)
    }

    /// Applies new `WeatherSettings` (sanitized) and optionally re-rolls the active weather timer.
    pub fn set_weather_settings(&mut self, settings: WeatherSettings, re_roll_timer: bool) {
        let sanitized = settings.sanitized();
        self.weather_settings = sanitized;
        if re_roll_timer {
            let roll = self.rng.next_u32();
            self.weather_ticks_remaining =
                sanitized.roll_duration_ticks(self.config.ticks_per_second, roll, self.weather);
        }
    }

    /// Returns a `WorldGenConfig` matching this engine's seed and ceiling.
    pub fn world_gen_config(&self) -> WorldGenConfig {
        WorldGenConfig::new(self.world_seed, self.world_ceiling)
    }

    /// Resets the world state, chunks, entities, and simulation clocks for a fresh seed/ceiling.
    ///
    /// Registered content packs (`pack_*` fields) and `weather_settings` are preserved.
    pub fn reset_world_for_gen(&mut self, world_seed: u64, world_ceiling: u32) {
        self.world_seed = world_seed;
        self.world_ceiling = clamp_world_ceiling(world_ceiling);
        self.tick_count = 0;
        self.time_of_day_ticks = DEFAULT_START_TIME_TICKS;
        self.time_paused = false;
        self.accumulator_seconds = 0.0;
        self.calendar = SeasonCalendar::new(24_000);
        self.weather = Weather::Clear;
        self.rng = DeterministicRng::new(world_seed);
        let initial_roll = self.rng.next_u32();
        self.weather_ticks_remaining = self.weather_settings.roll_duration_ticks(
            self.config.ticks_per_second,
            initial_roll,
            Weather::Clear,
        );
        self.disaster_cooldown_ticks = 0;
        self.active_disasters.clear();
        self.lightning_rod_positions.clear();
        self.healing_crystals.clear();
        self.chests.clear();
        if !self.block_facings.is_empty() {
            self.block_facings.clear();
            self.block_facings_epoch = self.block_facings_epoch.wrapping_add(1);
        }
        self.crop_plots.clear();
        self.force_fields.clear();
        self.active_kin_augments.clear();
        self.electrical_supplied_w = 1_500.0;
        self.electrical_demand_w = 0.0;
        self.battery_stored_wh = 500.0;
        self.snow_accumulation = 0.0;
        self.seasonal_dirty_chunks.clear();
        for q in &mut self.fluid_queues {
            q.clear();
        }
        for s in &mut self.fluid_queue_sets {
            s.clear();
        }
        self.fluid_visited_scratch.clear();
        self.windmill_sails_dirty = true;
        self.water_dirty_chunks.clear();
        self.dirty_block_updates.clear();
        self.dirty_block_updates_overflow = false;
        self.pending_falling_plants.clear();
        self.events.clear();
        self.chunks.clear();
        self.archived_chunks.clear();
        self.planted_saplings.clear();
        self.maturing_flora.clear();
        self.players.clear();
        self.saved_players.clear();
        self.boilers.clear();
        self.windmills.clear();
        self.water_wheels.clear();
        self.dynamos.clear();
        self.kinetic_graph = KineticNetworkGraph::default();
        self.mechanical_belts.clear();
        self.conveyor_lifts.clear();
        self.food_ovens.clear();
        self.fluid_pipes.clear();
        self.mechanical_pumps.clear();
        self.multiblock_boilers.clear();
        self.pressure_tanks.clear();
        self.steam_turbines.clear();
        self.exhaust_units.clear();
        self.crucible_foundries.clear();
        self.crucible_spouts.clear();
        self.casting_stations.clear();
        self.forge_anvils.clear();
        self.distillation_stills.clear();
        self.kinetic_chutes.clear();
        self.kinetic_funnels.clear();
        self.kinetic_machines.clear();
        self.world_furnaces.clear();
        self.machine_index.clear();
        self.kinetic_summary = KineticGridSummary::default();
        self.wild_kin.clear();
        self.dropped_items.clear();
        self.player_inventories.clear();
        self.player_rosters.clear();
        self.player_characters.clear();
        self.player_modes.clear();
        self.player_crafting_queues.clear();
        self.player_health.clear();
        self.active_encounters.clear();
        self.partner_kin.clear();
        self.player_partner_roster_idx.clear();
        self.player_partner_summoned.clear();
        self.player_mounts.clear();
        self.granted_starter_kits.clear();
        self.partner_action_cooldowns.clear();
        self.last_player_feedback.clear();
        self.snow_coords_scratch.clear();
    }

    /// Returns the current tick within the day/night cycle (`0..DAY_CYCLE_TICKS`).
    #[inline]
    pub fn time_of_day_tick(&self) -> u64 {
        self.time_of_day_ticks % DAY_CYCLE_TICKS
    }

    /// Fraction in `[0.0, 1.0)` where `0.0` = dawn (06:00), `0.25` = noon (12:00),
    /// `0.50` = dusk (18:00), and `0.75` = midnight (00:00).
    #[inline]
    pub fn day_phase(&self) -> f32 {
        (self.time_of_day_tick() as f32) / (DAY_CYCLE_TICKS as f32)
    }

    /// Returns `true` during the nighttime half of the cycle (`18:00..06:00`).
    #[inline]
    pub fn is_night(&self) -> bool {
        self.time_of_day_tick() >= DAY_HALF_TICKS
    }

    /// Returns `true` during the daytime half of the cycle (`06:00..18:00`).
    #[inline]
    pub fn is_day(&self) -> bool {
        !self.is_night()
    }

    /// Returns the 1-based in-game day number elapsed since `time_of_day_ticks = 0`.
    #[inline]
    pub fn world_day_number(&self) -> u32 {
        (self.time_of_day_ticks / DAY_CYCLE_TICKS) as u32 + 1
    }

    /// Returns `(day_number, hour_24, minute, period_label)`.
    pub fn clock_hms_and_period(&self) -> (u32, u8, u8, &'static str) {
        let tod = self.time_of_day_tick();
        // Offset by +360 minutes (06:00) so tick 0 maps to 06:00 sunrise.
        let total_minutes = ((tod * 1440) / DAY_CYCLE_TICKS + 360) % 1440;
        let hour = (total_minutes / 60) as u8;
        let minute = (total_minutes % 60) as u8;
        let period = if !(3_000..69_000).contains(&tod) {
            "DAWN"
        } else if tod < 33_000 {
            "DAY"
        } else if tod < 39_000 {
            "DUSK"
        } else {
            "NIGHT"
        };
        (self.world_day_number(), hour, minute, period)
    }

    /// Formats the current day, 24-hour clock, period, and pause state for HUD display.
    pub fn format_clock_hud(&self) -> String {
        let (day, hour, minute, period) = self.clock_hms_and_period();
        let paused_tag = if self.time_paused { " [PAUSED]" } else { "" };
        format!("DAY {day} {hour:02}:{minute:02} {period}{paused_tag}")
    }

    /// Returns a reference to chunk `(cx, cz)`, restoring from `archived_chunks` or generating
    /// it deterministically if not yet loaded.
    pub fn ensure_chunk(&mut self, cx: i32, cz: i32) -> &VoxelChunk {
        let seed = self.world_seed;
        let ceiling = self.world_ceiling;
        let has_windmills = !self.windmills.is_empty();
        let mut inserted_new = false;
        let biomes = &self.pack_biomes;
        let archived = &mut self.archived_chunks;
        self.chunks.entry((cx, cz)).or_insert_with(|| {
            inserted_new = true;
            if let Some(rle) = archived.remove(&(cx, cz)) {
                let mut chunk = VoxelChunk::decode_rle(cx, cz, &rle);
                chunk.modified = true;
                chunk
            } else {
                generate_chunk_with_biomes_and_ceiling(seed, ceiling, cx, cz, biomes)
            }
        });
        if inserted_new && has_windmills {
            self.windmill_sails_dirty = true;
        }
        self.chunks.get(&(cx, cz)).unwrap()
    }

    /// Removes chunk `(cx, cz)` from `chunks`, archiving it in `archived_chunks` if modified.
    /// Returns `true` if the chunk was archived (modified), `false` if discarded as untouched.
    pub fn archive_or_evict_chunk(&mut self, cx: i32, cz: i32) -> bool {
        let Some(chunk) = self.chunks.remove(&(cx, cz)) else {
            return false;
        };
        if chunk.modified {
            self.archived_chunks
                .insert((cx, cz), Arc::new(chunk.encode_rle()));
            true
        } else {
            false
        }
    }

    /// Pre-generates/loads all chunks in the square `[-radius, +radius]` around `(center_cx, center_cz)`.
    pub fn ensure_chunks_around(&mut self, center_cx: i32, center_cz: i32, radius: i32) {
        for cz in (center_cz - radius)..=(center_cz + radius) {
            for cx in (center_cx - radius)..=(center_cx + radius) {
                self.ensure_chunk(cx, cz);
            }
        }
    }

    /// Reads the block ID at world coordinates `(wx, wy, wz)`, returning `BLOCK_AIR` if out of bounds or unloaded.
    pub fn get_block(&self, wx: i32, wy: i32, wz: i32) -> u16 {
        if wy < 0 || wy >= CHUNK_SIZE_Y as i32 {
            return BLOCK_AIR;
        }
        let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
        self.chunks
            .get(&(cx, cz))
            .map(|c| c.get(lx, wy as usize, lz))
            .unwrap_or(BLOCK_AIR)
    }

    /// Sets the block ID at `(wx, wy, wz)` (generating the chunk if needed) and returns `Some((cx, cz))`,
    /// or `None` if `wy` is at/below bedrock (`<= 0`) or above `CHUNK_SIZE_Y`.
    pub fn set_block(&mut self, wx: i32, wy: i32, wz: i32, block_id: u16) -> Option<(i32, i32)> {
        if wy <= 0 || wy >= CHUNK_SIZE_Y as i32 {
            return None;
        }
        let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
        let seed = self.world_seed;
        let ceiling = self.world_ceiling;
        let biomes = &self.pack_biomes;
        let archived = &mut self.archived_chunks;
        let chunk = self.chunks.entry((cx, cz)).or_insert_with(|| {
            if let Some(rle) = archived.remove(&(cx, cz)) {
                let mut c = VoxelChunk::decode_rle(cx, cz, &rle);
                c.modified = true;
                c
            } else {
                generate_chunk_with_biomes_and_ceiling(seed, ceiling, cx, cz, biomes)
            }
        });
        let prev = chunk.get(lx, wy as usize, lz);
        if is_unbreakable_block(prev) {
            return None;
        }
        chunk.set(lx, wy as usize, lz, block_id);
        chunk.modified = true;
        if prev != block_id
            && (prev == BLOCK_WINDMILL_BEARING
                || block_id == BLOCK_WINDMILL_BEARING
                || Self::windmill_sail_weight(prev) > 0
                || Self::windmill_sail_weight(block_id) > 0)
        {
            self.windmill_sails_dirty = true;
        }
        let pos = BlockPos {
            x: wx,
            y: wy,
            z: wz,
        };
        if prev != BLOCK_AIR && prev != block_id {
            self.cleanup_removed_block_state(pos, prev, block_id);
        }
        if block_id == BLOCK_HEALING_CRYSTAL && !self.healing_crystals.contains(&pos) {
            self.healing_crystals.push(pos);
        }
        if block_id != BLOCK_AIR {
            if is_kinetic_block(block_id)
                || is_fluid_network_block(block_id)
                || is_foundry_block(block_id)
            {
                self.register_placed_kinetic_block(pos, block_id);
            } else if block_id == BLOCK_FURNACE && !self.world_furnaces.iter().any(|f| f.pos == pos)
            {
                self.world_furnaces.push(WorldFurnace::new(pos));
            } else if block_id == BLOCK_FORCE_FIELD_EMITTER
                && !self.force_fields.iter().any(|f| f.pos == pos)
            {
                let uid = format!("ff_{}_{}_{}", pos.x, pos.y, pos.z);
                self.force_fields
                    .push(ForceFieldEmitter::new(uid, pos, 24.0));
            } else if block_id == BLOCK_LIGHTNING_ROD
                && !self.lightning_rod_positions.contains(&pos)
            {
                self.lightning_rod_positions.push(pos);
            }
        }
        if let Some(new_tier) = ChestTier::from_block_id(block_id) {
            if let Some(existing) = self.chests.iter_mut().find(|c| c.pos == pos) {
                existing.set_tier(new_tier);
            } else {
                self.chests.push(ChestStorage::new(pos, new_tier));
            }
        } else if is_chest_block(prev) {
            let drained = self.drain_chest_contents_at(pos);
            self.chests.retain(|c| c.pos != pos);
            let drop_pos = [pos.x as f32 + 0.5, pos.y as f32 + 0.5, pos.z as f32 + 0.5];
            for stack in drained {
                if stack.count > 0 {
                    self.spawn_dropped_item(&stack.item_id, stack.count, drop_pos);
                }
            }
        }
        if (block_id == BLOCK_AIR
            || (!is_chest_block(block_id) && !Self::is_directional_station_block(block_id)))
            && self.block_facings.remove(&pos).is_some() {
                self.block_facings_epoch = self.block_facings_epoch.wrapping_add(1);
            }
        let touched_machine = |id: u16| {
            is_kinetic_block(id)
                || is_fluid_network_block(id)
                || is_foundry_block(id)
                || is_chest_block(id)
                || id == BLOCK_FURNACE
                || id == BLOCK_FORCE_FIELD_EMITTER
        };
        if touched_machine(prev) || touched_machine(block_id) {
            self.rebuild_machine_index();
        }
        Some((cx, cz))
    }

    /// Cleans up machine/entity state and drops any stored items or molds when a non-air block is
    /// broken or overwritten by a different block ID.
    fn cleanup_removed_block_state(&mut self, pos: BlockPos, prev: u16, new_block_id: u16) {
        let drop_pos = [pos.x as f32 + 0.5, pos.y as f32 + 0.45, pos.z as f32 + 0.5];
        let mut drops: Vec<(String, u32)> = Vec::new();

        self.maturing_flora.remove(&pos);
        if is_sapling_block(prev) {
            self.planted_saplings.retain(|s| s.pos != pos);
        }
        if prev == BLOCK_HEALING_CRYSTAL {
            self.healing_crystals.retain(|p| *p != pos);
        }

        self.kinetic_graph.remove_node(pos);
        self.boilers.retain(|b| b.pos != pos);
        if let Some(w_idx) = self.windmills.iter().position(|w| w.pos == pos) {
            self.disassemble_windmill_contraption(w_idx);
            self.windmills.remove(w_idx);
        }
        self.water_wheels.retain(|w| w.pos != pos);

        let mut removed_belts = Vec::new();
        self.mechanical_belts.retain(|b| {
            if b.contains_pos(pos) {
                removed_belts.push(b.clone());
                false
            } else {
                true
            }
        });
        for belt in removed_belts {
            for it in belt.items {
                if it.count > 0 {
                    drops.push((it.item_id, it.count));
                }
            }
            self.kinetic_graph.remove_belt_link(belt.start, belt.end);
            let step_x = (belt.end.x - belt.start.x).signum();
            let step_y = (belt.end.y - belt.start.y).signum();
            let step_z = (belt.end.z - belt.start.z).signum();
            let mut cur = BlockPos {
                x: belt.start.x + step_x,
                y: belt.start.y + step_y,
                z: belt.start.z + step_z,
            };
            let mut guard = 0usize;
            while cur != belt.end && guard < 64 {
                guard += 1;
                if cur != pos && cur.y >= 0 && (cur.y as usize) < CHUNK_SIZE_Y {
                    let (cx, cz, lx, lz) = world_to_chunk_coord(cur.x, cur.z);
                    if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                        if chunk.get(lx, cur.y as usize, lz) == BLOCK_MECHANICAL_BELT {
                            chunk.set(lx, cur.y as usize, lz, BLOCK_AIR);
                            chunk.modified = true;
                            self.dirty_block_updates
                                .push((cur.x, cur.y, cur.z, BLOCK_AIR));
                        }
                    }
                }
                cur.x += step_x;
                cur.y += step_y;
                cur.z += step_z;
            }
        }

        let mut removed_lifts = Vec::new();
        self.conveyor_lifts.retain(|l| {
            if l.contains_pos(pos) {
                removed_lifts.push(l.clone());
                false
            } else {
                true
            }
        });
        for lift in removed_lifts {
            for it in lift.items {
                if it.count > 0 {
                    drops.push((it.item_id, it.count));
                }
            }
            self.kinetic_graph.remove_node(lift.base);
            for dy in 0..(lift.height as i32) {
                let ly = lift.base.y + dy;
                let fp = BlockPos {
                    x: lift.base.x,
                    y: ly,
                    z: lift.base.z,
                };
                if fp != pos && ly >= 0 && (ly as usize) < CHUNK_SIZE_Y {
                    let (cx, cz, lx, lz) = world_to_chunk_coord(lift.base.x, lift.base.z);
                    if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                        if chunk.get(lx, ly as usize, lz) == BLOCK_CONVEYOR_LIFT {
                            chunk.set(lx, ly as usize, lz, BLOCK_AIR);
                            chunk.modified = true;
                            self.dirty_block_updates.push((
                                lift.base.x,
                                ly,
                                lift.base.z,
                                BLOCK_AIR,
                            ));
                        }
                    }
                }
            }
        }

        let mut removed_ovens = Vec::new();
        self.food_ovens.retain(|o| {
            if o.contains_pos(pos) {
                removed_ovens.push(o.clone());
                false
            } else {
                true
            }
        });
        for oven in removed_ovens {
            for it in &oven.items {
                if it.count > 0 {
                    drops.push((it.item_id.clone(), it.count));
                }
            }
            if let Some((ref out_id, out_cnt)) = oven.output_buffer {
                if out_cnt > 0 {
                    drops.push((out_id.clone(), out_cnt));
                }
            }
            self.kinetic_graph.remove_node(oven.drive_pos());
            for fp in oven.footprint_blocks() {
                if fp != pos && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                    let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                    if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                        if chunk.get(lx, fp.y as usize, lz) == BLOCK_FOOD_OVEN {
                            chunk.set(lx, fp.y as usize, lz, BLOCK_AIR);
                            chunk.modified = true;
                            self.dirty_block_updates.push((fp.x, fp.y, fp.z, BLOCK_AIR));
                        }
                    }
                }
            }
        }

        self.kinetic_chutes.retain(|c| {
            if c.pos == pos {
                if let Some(ref item_id) = c.item_id {
                    if c.count > 0 {
                        drops.push((item_id.clone(), c.count));
                    }
                }
                false
            } else {
                true
            }
        });
        self.kinetic_funnels.retain(|f| f.pos != pos);
        self.kinetic_machines.retain(|m| {
            if m.pos == pos {
                if let Some((ref in_id, in_cnt)) = m.input_item {
                    if in_cnt > 0 {
                        drops.push((in_id.clone(), in_cnt));
                    }
                }
                if let Some((ref out_id, out_cnt)) = m.output_item {
                    if out_cnt > 0 {
                        drops.push((out_id.clone(), out_cnt));
                    }
                }
                false
            } else {
                true
            }
        });
        self.fluid_pipes.retain(|p| p.pos != pos);
        self.mechanical_pumps.retain(|p| p.pos != pos);
        self.pressure_tanks.retain(|t| t.pos != pos);

        let mut removed_turbines = Vec::new();
        self.steam_turbines.retain(|t| {
            if t.contains_pos(pos) {
                removed_turbines.push(t.clone());
                false
            } else {
                true
            }
        });
        for turb in removed_turbines {
            self.kinetic_graph.remove_node(turb.pos);
            let far = turb.far_axle_pos();
            if far != turb.pos {
                self.kinetic_graph.remove_node(far);
            }
            for fp in turb.footprint_blocks() {
                if fp != pos && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                    let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                    if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                        if matches!(
                            chunk.get(lx, fp.y as usize, lz),
                            BLOCK_STEAM_TURBINE | BLOCK_STEAM_TURBINE_T2
                        ) {
                            chunk.set(lx, fp.y as usize, lz, BLOCK_AIR);
                            chunk.modified = true;
                        }
                    }
                    self.dirty_block_updates.push((fp.x, fp.y, fp.z, BLOCK_AIR));
                }
            }
        }
        self.exhaust_units.retain(|e| e.pos != pos);

        let mut removed_dynamos = Vec::new();
        self.dynamos.retain(|d| {
            if d.contains_pos(pos) {
                removed_dynamos.push(d.clone());
                false
            } else {
                true
            }
        });
        for dyn_b in removed_dynamos {
            self.kinetic_graph.remove_node(dyn_b.pos);
            let far = dyn_b.far_axle_pos();
            if far != dyn_b.pos {
                self.kinetic_graph.remove_node(far);
            }
            for fp in dyn_b.footprint_blocks() {
                if fp != pos && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                    let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                    if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                        if matches!(
                            chunk.get(lx, fp.y as usize, lz),
                            BLOCK_KINETIC_DYNAMO | BLOCK_KINETIC_DYNAMO_T2
                        ) {
                            chunk.set(lx, fp.y as usize, lz, BLOCK_AIR);
                            chunk.modified = true;
                        }
                    }
                    self.dirty_block_updates.push((fp.x, fp.y, fp.z, BLOCK_AIR));
                }
            }
        }

        self.multiblock_boilers.retain(|b| b.controller != pos);
        if matches!(prev, BLOCK_BOILER_CASING | BLOCK_MULTIBLOCK_BOILER)
            && !matches!(new_block_id, BLOCK_BOILER_CASING | BLOCK_MULTIBLOCK_BOILER)
        {
            self.recompute_all_multiblock_boilers();
        }
        self.crucible_foundries.retain(|f| f.controller != pos);
        if matches!(prev, BLOCK_REFRACTORY_BRICK | BLOCK_CRUCIBLE_CORE)
            && !matches!(new_block_id, BLOCK_REFRACTORY_BRICK | BLOCK_CRUCIBLE_CORE)
        {
            self.recompute_all_crucible_foundries();
        }
        self.crucible_spouts.retain(|&p| p != pos);
        self.casting_stations.retain(|c| {
            if c.pos == pos {
                if let Some((ref out_id, out_cnt)) = c.output_item {
                    if out_cnt > 0 {
                        drops.push((out_id.clone(), out_cnt));
                    }
                }
                if let Some(mold) = c.mold {
                    drops.push((mold.pattern_item_id().to_string(), 1));
                }
                false
            } else {
                true
            }
        });
        self.forge_anvils.retain(|a| {
            if a.pos == pos {
                let mut copy = a.clone();
                for item_id in copy.take_all_items() {
                    drops.push((item_id, 1));
                }
                false
            } else {
                true
            }
        });
        self.distillation_stills.retain(|s| {
            if s.pos == pos {
                if s.bitumen_count > 0 {
                    drops.push(("aetherwork:bitumen_pitch".to_string(), s.bitumen_count));
                }
                if s.naphtha_count > 0 {
                    drops.push(("aetherwork:naphtha_solvent".to_string(), s.naphtha_count));
                }
                false
            } else {
                true
            }
        });
        self.force_fields.retain(|f| f.pos != pos);
        if prev == BLOCK_FURNACE {
            self.world_furnaces.retain(|f| {
                if f.pos == pos {
                    if let Some((ref item_id, count)) = f.input_item {
                        if count > 0 {
                            drops.push((item_id.clone(), count));
                        }
                    }
                    if let Some((ref item_id, count)) = f.output_item {
                        if count > 0 {
                            drops.push((item_id.clone(), count));
                        }
                    }
                    false
                } else {
                    true
                }
            });
        }
        self.lightning_rod_positions.retain(|&p| p != pos);

        for (item_id, count) in drops {
            self.spawn_dropped_item(&item_id, count, drop_pos);
        }
    }

    /// Rebuilds the O(1) [`MachineSpatialIndex`] from all 23 machine and storage vectors.
    pub fn rebuild_machine_index(&mut self) {
        self.machine_index.clear();
        self.machine_index.insert_slice(&self.boilers);
        self.machine_index.insert_slice(&self.windmills);
        self.machine_index.insert_slice(&self.water_wheels);
        self.machine_index.insert_slice(&self.dynamos);
        self.machine_index.insert_slice(&self.mechanical_belts);
        self.machine_index.insert_slice(&self.conveyor_lifts);
        self.machine_index.insert_slice(&self.food_ovens);
        self.machine_index.insert_slice(&self.fluid_pipes);
        self.machine_index.insert_slice(&self.mechanical_pumps);
        self.machine_index.insert_slice(&self.multiblock_boilers);
        self.machine_index.insert_slice(&self.pressure_tanks);
        self.machine_index.insert_slice(&self.steam_turbines);
        self.machine_index.insert_slice(&self.exhaust_units);
        self.machine_index.insert_slice(&self.crucible_foundries);
        self.machine_index.insert_slice(&self.casting_stations);
        self.machine_index.insert_slice(&self.forge_anvils);
        self.machine_index.insert_slice(&self.distillation_stills);
        self.machine_index.insert_slice(&self.kinetic_chutes);
        self.machine_index.insert_slice(&self.kinetic_funnels);
        self.machine_index.insert_slice(&self.kinetic_machines);
        self.machine_index.insert_slice(&self.world_furnaces);
        self.machine_index.insert_slice(&self.chests);
        self.machine_index.insert_slice(&self.force_fields);
        self.windmill_sails_dirty = true;
    }

    /// Registers a newly placed kinetic block into `kinetic_graph` and its component list.
    fn register_placed_kinetic_block(&mut self, pos: BlockPos, block_id: u16) {
        let uid = format!("k_{}_{}_{}", pos.x, pos.y, pos.z);
        match block_id {
            BLOCK_SHAFT => self.kinetic_graph.insert_node(
                pos,
                KineticComponentKind::Shaft {
                    axis: KineticAxis::Z,
                },
            ),
            BLOCK_COGWHEEL => self.kinetic_graph.insert_node(
                pos,
                KineticComponentKind::Cogwheel {
                    axis: KineticAxis::Y,
                    large: false,
                },
            ),
            BLOCK_LARGE_COGWHEEL => self.kinetic_graph.insert_node(
                pos,
                KineticComponentKind::Cogwheel {
                    axis: KineticAxis::Y,
                    large: true,
                },
            ),
            BLOCK_GEARBOX => self
                .kinetic_graph
                .insert_node(pos, KineticComponentKind::Gearbox { vertical: false }),
            BLOCK_CLUTCH => self.kinetic_graph.insert_node(
                pos,
                KineticComponentKind::Clutch {
                    axis: KineticAxis::Z,
                    engaged: true,
                },
            ),
            BLOCK_GEARSHIFT => self.kinetic_graph.insert_node(
                pos,
                KineticComponentKind::Gearshift {
                    axis: KineticAxis::Z,
                    inverted: false,
                },
            ),
            BLOCK_WINDMILL_BEARING => {
                let sails = if self.is_chunk_loaded_at(pos.x, pos.z) {
                    self.count_attached_windmill_sails(pos)
                } else {
                    16
                };
                if !self.windmills.iter().any(|w| w.pos == pos) {
                    let mut wm = WindmillBearing::new(uid, pos, KineticAxis::Z, sails);
                    wm.active = false; // Assembled & started manually with the Tinker's Spanner
                    self.windmills.push(wm);
                }
                self.kinetic_graph.insert_node(
                    pos,
                    KineticComponentKind::Source {
                        axis: KineticAxis::Z,
                        base_rpm: 0.0,
                        ku_capacity: 0.0,
                    },
                );
            }
            BLOCK_WATER_WHEEL => {
                if !self.water_wheels.iter().any(|w| w.pos == pos) {
                    self.water_wheels
                        .push(WaterWheel::new(uid, pos, KineticAxis::Z, false, 0));
                }
                self.kinetic_graph.insert_node(
                    pos,
                    KineticComponentKind::Source {
                        axis: KineticAxis::Z,
                        base_rpm: 0.0,
                        ku_capacity: 0.0,
                    },
                );
            }
            BLOCK_STEAM_BOILER => {
                if !self.boilers.iter().any(|b| b.pos == pos) {
                    self.boilers.push(SteamBoiler::new(uid, pos));
                }
                self.kinetic_graph.insert_node(
                    pos,
                    KineticComponentKind::Source {
                        axis: KineticAxis::Z,
                        base_rpm: 32.0,
                        ku_capacity: 2048.0,
                    },
                );
            }
            BLOCK_PIPE_COPPER
            | BLOCK_PIPE_IRON
            | BLOCK_PIPE_BRASS
            | BLOCK_PIPE_VALVE
            | BLOCK_PIPE_FLOW_METER
            | BLOCK_PIPE_REGULATOR
            | BLOCK_PIPE_GOVERNOR => {
                if let (Some(tier), Some(fitting)) = (
                    PipeTier::from_block_id(block_id),
                    PipeFittingKind::from_block_id(block_id),
                ) {
                    if !self.fluid_pipes.iter().any(|p| p.pos == pos) {
                        self.fluid_pipes.push(FluidPipeNode::new_fitting(
                            pos,
                            tier,
                            fitting,
                            [1, 0, 0],
                        ));
                    }
                }
            }
            BLOCK_MECHANICAL_PUMP => {
                if !self.mechanical_pumps.iter().any(|p| p.pos == pos) {
                    self.mechanical_pumps
                        .push(MechanicalPump::new(uid, pos, KineticAxis::Z));
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Consumer {
                            axis: KineticAxis::Z,
                            ku_impact: MechanicalPump::DEFAULT_KU_IMPACT,
                        },
                    );
                }
            }
            BLOCK_BOILER_CASING => {
                self.recompute_all_multiblock_boilers();
            }
            BLOCK_MULTIBLOCK_BOILER => {
                if !self.multiblock_boilers.iter().any(|b| b.controller == pos) {
                    self.multiblock_boilers
                        .push(MultiblockBoiler::new(uid, pos, pos, pos, 0));
                }
                self.recompute_all_multiblock_boilers();
            }
            BLOCK_PRESSURE_TANK => {
                if !self.pressure_tanks.iter().any(|t| t.pos == pos) {
                    self.pressure_tanks.push(PressureTank::new(uid, pos));
                }
            }
            BLOCK_STEAM_TURBINE | BLOCK_STEAM_TURBINE_T2 => {
                if !self.steam_turbines.iter().any(|t| t.contains_pos(pos)) {
                    let turbine = if block_id == BLOCK_STEAM_TURBINE_T2 {
                        SteamTurbine::new_t2(uid, pos, KineticAxis::Z)
                    } else {
                        SteamTurbine::new(uid, pos, KineticAxis::Z)
                    };
                    if turbine.tier >= 2 {
                        for fp in turbine.footprint_blocks() {
                            if fp != pos && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                                let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                                if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                                    if chunk.get(lx, fp.y as usize, lz) == BLOCK_AIR {
                                        chunk.set(lx, fp.y as usize, lz, BLOCK_STEAM_TURBINE_T2);
                                        chunk.modified = true;
                                        self.dirty_block_updates.push((
                                            fp.x,
                                            fp.y,
                                            fp.z,
                                            BLOCK_STEAM_TURBINE_T2,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Source {
                            axis: KineticAxis::Z,
                            base_rpm: 0.0,
                            ku_capacity: 0.0,
                        },
                    );
                    let far = turbine.far_axle_pos();
                    if far != pos {
                        self.kinetic_graph
                            .insert_node(far, KineticComponentKind::Shaft { axis: turbine.axis });
                    }
                    self.steam_turbines.push(turbine);
                }
            }
            BLOCK_EXHAUST_TANK => {
                if !self.exhaust_units.iter().any(|e| e.pos == pos) {
                    self.exhaust_units
                        .push(ExhaustUnit::new(uid, pos, ExhaustUnitKind::Tank));
                }
            }
            BLOCK_CO2_FILTER => {
                if !self.exhaust_units.iter().any(|e| e.pos == pos) {
                    self.exhaust_units
                        .push(ExhaustUnit::new(uid, pos, ExhaustUnitKind::Co2Filter));
                }
            }
            BLOCK_REFRACTORY_BRICK => {
                self.recompute_all_crucible_foundries();
            }
            BLOCK_CRUCIBLE_CORE => {
                if !self.crucible_foundries.iter().any(|f| f.controller == pos) {
                    self.crucible_foundries
                        .push(CrucibleFoundry::new(uid, pos, pos, pos, 0));
                }
                self.recompute_all_crucible_foundries();
            }
            BLOCK_CRUCIBLE_SPOUT => {
                if !self.crucible_spouts.contains(&pos) {
                    self.crucible_spouts.push(pos);
                }
            }
            BLOCK_CASTING_TABLE => {
                if !self.casting_stations.iter().any(|c| c.pos == pos) {
                    self.casting_stations
                        .push(CastingStation::new(uid, pos, false));
                }
            }
            BLOCK_CASTING_BASIN => {
                if !self.casting_stations.iter().any(|c| c.pos == pos) {
                    self.casting_stations
                        .push(CastingStation::new(uid, pos, true));
                }
            }
            BLOCK_FORGE_ANVIL => {
                if !self.forge_anvils.iter().any(|a| a.pos == pos) {
                    self.forge_anvils.push(ForgeAnvil::new(uid, pos));
                }
            }
            BLOCK_DISTILLATION_STILL => {
                if !self.distillation_stills.iter().any(|s| s.pos == pos) {
                    self.distillation_stills
                        .push(DistillationStill::new(uid, pos));
                }
            }
            BLOCK_KINETIC_DYNAMO | BLOCK_KINETIC_DYNAMO_T2 => {
                if !self.dynamos.iter().any(|d| d.contains_pos(pos)) {
                    let dynamo = if block_id == BLOCK_KINETIC_DYNAMO_T2 {
                        KineticDynamo::new_t2(uid, pos, KineticAxis::Z)
                    } else {
                        KineticDynamo::new(uid, pos, "aetherwork:copper_dynamo", 32.0, 4.0, 8.0)
                    };
                    let ku_impact = dynamo.ku_per_rpm;
                    if dynamo.tier >= 2 {
                        for fp in dynamo.footprint_blocks() {
                            if fp != pos && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                                let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                                if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                                    if chunk.get(lx, fp.y as usize, lz) == BLOCK_AIR {
                                        chunk.set(lx, fp.y as usize, lz, BLOCK_KINETIC_DYNAMO_T2);
                                        chunk.modified = true;
                                        self.dirty_block_updates.push((
                                            fp.x,
                                            fp.y,
                                            fp.z,
                                            BLOCK_KINETIC_DYNAMO_T2,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Consumer {
                            axis: KineticAxis::Z,
                            ku_impact,
                        },
                    );
                    let far = dynamo.far_axle_pos();
                    if far != pos {
                        self.kinetic_graph
                            .insert_node(far, KineticComponentKind::Shaft { axis: dynamo.axis });
                    }
                    self.dynamos.push(dynamo);
                }
            }
            BLOCK_MECHANICAL_BELT => {
                // Find the nearest unconnected Mechanical Belt pulley within 16 blocks along X, Y, or Z.
                let mut best_partner: Option<(BlockPos, i32, KineticAxis)> = None;
                for &(nx, ny, nz) in self.kinetic_graph.nodes.keys() {
                    let cand = BlockPos {
                        x: nx,
                        y: ny,
                        z: nz,
                    };
                    if cand == pos || self.get_block(nx, ny, nz) != BLOCK_MECHANICAL_BELT {
                        continue;
                    }
                    let already_linked = self
                        .mechanical_belts
                        .iter()
                        .any(|b| b.start == cand || b.end == cand);
                    if already_linked {
                        continue;
                    }
                    let dx = (pos.x - cand.x).abs();
                    let dy = (pos.y - cand.y).abs();
                    let dz = (pos.z - cand.z).abs();
                    let match_axis = if dx > 0 && dx <= 16 && dy == 0 && dz == 0 {
                        Some((dx, KineticAxis::Z))
                    } else if dz > 0 && dz <= 16 && dx == 0 && dy == 0 {
                        Some((dz, KineticAxis::X))
                    } else if dy > 0 && dy <= 16 && dx == 0 && dz == 0 {
                        Some((dy, KineticAxis::Z))
                    } else {
                        None
                    };
                    if let Some((dist, axis)) = match_axis {
                        if best_partner.is_none_or(|(_, bd, _)| dist < bd) {
                            best_partner = Some((cand, dist, axis));
                        }
                    }
                }

                let pulley_axis = best_partner.map(|(_, _, a)| a).unwrap_or(KineticAxis::Z);
                self.kinetic_graph
                    .insert_node(pos, KineticComponentKind::Shaft { axis: pulley_axis });
                if let Some((partner_pos, _, axis)) = best_partner {
                    self.kinetic_graph
                        .insert_node(partner_pos, KineticComponentKind::Shaft { axis });
                    self.mechanical_belts
                        .push(MechanicalBelt::new(uid, partner_pos, pos, axis));
                    self.kinetic_graph.add_belt_link(partner_pos, pos);
                    // Fill intermediate air blocks along the span so the entire belt is solid/interactable.
                    let step_x = (pos.x - partner_pos.x).signum();
                    let step_y = (pos.y - partner_pos.y).signum();
                    let step_z = (pos.z - partner_pos.z).signum();
                    let mut cur = BlockPos {
                        x: partner_pos.x + step_x,
                        y: partner_pos.y + step_y,
                        z: partner_pos.z + step_z,
                    };
                    while cur != pos {
                        if self.get_block(cur.x, cur.y, cur.z) == BLOCK_AIR {
                            let (cx, cz, lx, lz) = world_to_chunk_coord(cur.x, cur.z);
                            if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                                if cur.y >= 0 && (cur.y as usize) < CHUNK_SIZE_Y {
                                    chunk.set(lx, cur.y as usize, lz, BLOCK_MECHANICAL_BELT);
                                    chunk.modified = true;
                                    self.dirty_block_updates.push((
                                        cur.x,
                                        cur.y,
                                        cur.z,
                                        BLOCK_MECHANICAL_BELT,
                                    ));
                                }
                            }
                        }
                        cur.x += step_x;
                        cur.y += step_y;
                        cur.z += step_z;
                    }
                }
            }
            BLOCK_CONVEYOR_LIFT => {
                if !self.conveyor_lifts.iter().any(|l| l.contains_pos(pos)) {
                    let lift = ConveyorLift::new(uid, pos, 4);
                    let ku_impact = lift.ku_impact();
                    let height = lift.height;
                    self.conveyor_lifts.push(lift);
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Consumer {
                            axis: KineticAxis::Z,
                            ku_impact,
                        },
                    );
                    let (cx, cz, lx, lz) = world_to_chunk_coord(pos.x, pos.z);
                    if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                        for dy in 1..(height as i32) {
                            let ly = pos.y + dy;
                            if ly >= 0
                                && (ly as usize) < CHUNK_SIZE_Y
                                && chunk.get(lx, ly as usize, lz) == BLOCK_AIR
                            {
                                chunk.set(lx, ly as usize, lz, BLOCK_CONVEYOR_LIFT);
                                chunk.modified = true;
                                self.dirty_block_updates.push((
                                    pos.x,
                                    ly,
                                    pos.z,
                                    BLOCK_CONVEYOR_LIFT,
                                ));
                            }
                        }
                    }
                }
            }
            BLOCK_CHUTE => {
                if !self.kinetic_chutes.iter().any(|c| c.pos == pos) {
                    self.kinetic_chutes.push(KineticChute::new(uid, pos));
                }
            }
            BLOCK_FUNNEL => {
                if !self.kinetic_funnels.iter().any(|f| f.pos == pos) {
                    self.kinetic_funnels
                        .push(KineticFunnel::new(uid, pos, (0, 0, 1), true));
                }
            }
            BLOCK_MECHANICAL_PRESS => {
                if !self.kinetic_machines.iter().any(|m| m.pos == pos) {
                    let machine =
                        KineticMachine::new(uid, pos, KineticAxis::Z, KineticMachineKind::Press);
                    let ku_impact = machine.ku_impact;
                    self.kinetic_machines.push(machine);
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Consumer {
                            axis: KineticAxis::Z,
                            ku_impact,
                        },
                    );
                }
            }
            BLOCK_MECHANICAL_SAW => {
                if !self.kinetic_machines.iter().any(|m| m.pos == pos) {
                    let machine =
                        KineticMachine::new(uid, pos, KineticAxis::Z, KineticMachineKind::Saw);
                    let ku_impact = machine.ku_impact;
                    self.kinetic_machines.push(machine);
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Consumer {
                            axis: KineticAxis::Z,
                            ku_impact,
                        },
                    );
                }
            }
            BLOCK_MECHANICAL_MIXER => {
                if !self.kinetic_machines.iter().any(|m| m.pos == pos) {
                    let below_pos = BlockPos {
                        x: pos.x,
                        y: pos.y - 1,
                        z: pos.z,
                    };
                    let axis = self
                        .mechanical_belts
                        .iter()
                        .find(|b| b.contains_pos(below_pos))
                        .map(|b| b.axis)
                        .unwrap_or(KineticAxis::Z);
                    let machine = KineticMachine::new(uid, pos, axis, KineticMachineKind::Mixer);
                    let ku_impact = machine.ku_impact;
                    self.kinetic_machines.push(machine);
                    self.kinetic_graph
                        .insert_node(pos, KineticComponentKind::Consumer { axis, ku_impact });
                }
            }
            BLOCK_CRUSHING_MILL => {
                if !self.kinetic_machines.iter().any(|m| m.pos == pos) {
                    let below_pos = BlockPos {
                        x: pos.x,
                        y: pos.y - 1,
                        z: pos.z,
                    };
                    let axis = self
                        .mechanical_belts
                        .iter()
                        .find(|b| b.contains_pos(below_pos))
                        .map(|b| b.axis)
                        .unwrap_or(KineticAxis::Z);
                    let machine = KineticMachine::new(uid, pos, axis, KineticMachineKind::Crusher);
                    let ku_impact = machine.ku_impact;
                    self.kinetic_machines.push(machine);
                    self.kinetic_graph
                        .insert_node(pos, KineticComponentKind::Consumer { axis, ku_impact });
                }
            }
            BLOCK_FOOD_OVEN => {
                if !self.food_ovens.iter().any(|o| o.contains_pos(pos)) {
                    // Snap orientation parallel to a belt underneath or adjacent to `pos`.
                    let mut axis = KineticAxis::X;
                    let mut dir_sign = 1_i8;
                    let below_pos = BlockPos {
                        x: pos.x,
                        y: pos.y - 1,
                        z: pos.z,
                    };
                    if let Some(belt) = self
                        .mechanical_belts
                        .iter()
                        .find(|b| b.contains_pos(below_pos))
                    {
                        let bdx = belt.end.x - belt.start.x;
                        let bdz = belt.end.z - belt.start.z;
                        let raw_rpm = self
                            .kinetic_graph
                            .get_node(belt.start)
                            .map(|n| n.rpm)
                            .unwrap_or(1.0);
                        let flow_sign = if belt.effective_rpm(raw_rpm) < 0.0 {
                            -1_i8
                        } else {
                            1_i8
                        };
                        if bdx.abs() >= bdz.abs() {
                            axis = KineticAxis::X;
                            dir_sign = if bdx >= 0 { flow_sign } else { -flow_sign };
                        } else {
                            axis = KineticAxis::Z;
                            dir_sign = if bdz >= 0 { flow_sign } else { -flow_sign };
                        }
                    } else {
                        let checks = [
                            (
                                BlockPos {
                                    x: pos.x - 1,
                                    y: pos.y,
                                    z: pos.z,
                                },
                                KineticAxis::X,
                                1_i8,
                            ),
                            (
                                BlockPos {
                                    x: pos.x + 1,
                                    y: pos.y,
                                    z: pos.z,
                                },
                                KineticAxis::X,
                                -1_i8,
                            ),
                            (
                                BlockPos {
                                    x: pos.x,
                                    y: pos.y,
                                    z: pos.z - 1,
                                },
                                KineticAxis::Z,
                                1_i8,
                            ),
                            (
                                BlockPos {
                                    x: pos.x,
                                    y: pos.y,
                                    z: pos.z + 1,
                                },
                                KineticAxis::Z,
                                -1_i8,
                            ),
                        ];
                        for (cand, cand_axis, cand_sign) in checks {
                            if let Some(belt) =
                                self.mechanical_belts.iter().find(|b| b.contains_pos(cand))
                            {
                                let bdx = belt.end.x - belt.start.x;
                                let bdz = belt.end.z - belt.start.z;
                                if bdx != 0 || bdz != 0 {
                                    if bdx.abs() >= bdz.abs() {
                                        axis = KineticAxis::X;
                                        dir_sign = if matches!(cand_axis, KineticAxis::X) {
                                            cand_sign
                                        } else if bdx >= 0 {
                                            1
                                        } else {
                                            -1
                                        };
                                    } else {
                                        axis = KineticAxis::Z;
                                        dir_sign = if matches!(cand_axis, KineticAxis::Z) {
                                            cand_sign
                                        } else if bdz >= 0 {
                                            1
                                        } else {
                                            -1
                                        };
                                    }
                                } else {
                                    axis = cand_axis;
                                    dir_sign = cand_sign;
                                }
                                break;
                            }
                        }
                    }
                    let oven = FoodOven::new(uid, pos, axis, dir_sign);
                    let ku_impact = oven.ku_impact;
                    for fp in oven.footprint_blocks() {
                        if fp != pos && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                            let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                            if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                                if chunk.get(lx, fp.y as usize, lz) == BLOCK_AIR {
                                    chunk.set(lx, fp.y as usize, lz, BLOCK_FOOD_OVEN);
                                    chunk.modified = true;
                                    self.dirty_block_updates.push((
                                        fp.x,
                                        fp.y,
                                        fp.z,
                                        BLOCK_FOOD_OVEN,
                                    ));
                                }
                            }
                        }
                    }
                    self.kinetic_graph.insert_node(
                        oven.drive_pos(),
                        KineticComponentKind::Consumer {
                            axis: oven.drive_axis(),
                            ku_impact,
                        },
                    );
                    self.food_ovens.push(oven);
                }
            }
            BLOCK_ENCASED_FAN
                if !self.kinetic_machines.iter().any(|m| m.pos == pos) => {
                    let machine = KineticMachine::new(
                        uid,
                        pos,
                        KineticAxis::Z,
                        KineticMachineKind::EncasedFan {
                            wash_mode: true,
                            facing_sign: 1,
                        },
                    );
                    let ku_impact = machine.ku_impact;
                    self.kinetic_machines.push(machine);
                    self.kinetic_graph.insert_node(
                        pos,
                        KineticComponentKind::Consumer {
                            axis: KineticAxis::Z,
                            ku_impact,
                        },
                    );
                }
            _ => {}
        }
    }

    /// Reverses a [`MechanicalBelt`]'s flow direction directly (used by UI/network reverse actions).
    pub fn reverse_belt_direction(&mut self, pos: BlockPos) -> Result<String, String> {
        let Some(belt_idx) = self
            .mechanical_belts
            .iter()
            .position(|b| b.contains_pos(pos))
        else {
            return Err("No mechanical belt at target position".into());
        };
        self.mechanical_belts[belt_idx].reversed = !self.mechanical_belts[belt_idx].reversed;
        let state = if self.mechanical_belts[belt_idx].reversed {
            "REVERSED"
        } else {
            "NORMAL"
        };
        Ok(format!("Conveyor Strap flow: {state}"))
    }

    /// Reverses a [`ConveyorLift`]'s vertical flow direction directly (used by UI button without requiring a wrench).
    pub fn reverse_conveyor_lift_direction(&mut self, pos: BlockPos) -> Result<String, String> {
        let Some(l_idx) = self.conveyor_lifts.iter().position(|l| l.contains_pos(pos)) else {
            return Err("No Conveyor Lift at target position".into());
        };
        self.conveyor_lifts[l_idx].upward = !self.conveyor_lifts[l_idx].upward;
        let dir = if self.conveyor_lifts[l_idx].upward {
            "UP"
        } else {
            "DOWN"
        };
        Ok(format!("Conveyor Lift flow: {dir}"))
    }

    /// Withdraws a stack from `chest_slot` in the chest at `pos` into `player_id`'s inventory.
    pub fn chest_withdraw_slot(
        &mut self,
        player_id: u64,
        pos: BlockPos,
        chest_slot: usize,
    ) -> Result<Option<String>, String> {
        let taken = self
            .chest_at_mut(pos)
            .ok_or_else(|| "No chest at target position".to_string())?
            .slots
            .get_mut(chest_slot)
            .and_then(|s| s.take());
        let Some(stack) = taken else {
            return Ok(None);
        };
        self.ensure_player_profile(player_id);
        let rem = if let Some(inv) = self.player_inventories.get_mut(&player_id) {
            inv.add_item_checked(&stack.item_id, stack.count)
        } else {
            stack.count
        };
        self.dirty_inventory_players.insert(player_id);
        if rem > 0 {
            if let Some(slot) = self
                .chest_at_mut(pos)
                .and_then(|c| c.slots.get_mut(chest_slot))
            {
                *slot = Some(ItemStack {
                    item_id: stack.item_id,
                    count: rem,
                });
            }
            return Ok(Some("Pack full — leftover items stayed in chest".into()));
        }
        Ok(None)
    }

    /// Deposits a stack from `player_slot` in `player_id`'s inventory into the chest at `pos`.
    pub fn chest_deposit_slot(
        &mut self,
        player_id: u64,
        pos: BlockPos,
        player_slot: usize,
    ) -> Result<Option<String>, String> {
        if self.chest_at(pos).is_none() {
            return Err("No chest at target position".into());
        }
        self.ensure_player_profile(player_id);
        let taken = self
            .player_inventories
            .get_mut(&player_id)
            .and_then(|inv| inv.slots.get_mut(player_slot))
            .and_then(|s| s.take());
        let Some(stack) = taken else {
            return Ok(None);
        };
        let leftover = self.chest_at_mut(pos).and_then(|c| c.insert_stack(stack));
        self.dirty_inventory_players.insert(player_id);
        if let Some(rem) = leftover {
            if let Some(slot) = self
                .player_inventories
                .get_mut(&player_id)
                .and_then(|inv| inv.slots.get_mut(player_slot))
            {
                *slot = Some(rem);
            }
            return Ok(Some("Chest full — leftover items stayed in pack".into()));
        }
        Ok(None)
    }

    /// Inserts the player's held item onto a [`MechanicalBelt`] at `pos`, or extracts the latest
    /// item from the belt if the player's hand is empty or the belt cannot accept the held item.
    pub fn interact_with_belt(&mut self, player_id: u64, pos: BlockPos) -> Result<String, String> {
        let Some(belt_idx) = self
            .mechanical_belts
            .iter()
            .position(|b| b.contains_pos(pos))
        else {
            return Err("No mechanical belt at target position".into());
        };
        let holding_wrench = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .is_some_and(|st| st.item_id == "aetherwork:wrench");
        if holding_wrench {
            self.mechanical_belts[belt_idx].reversed = !self.mechanical_belts[belt_idx].reversed;
            let state = if self.mechanical_belts[belt_idx].reversed {
                "REVERSED"
            } else {
                "NORMAL"
            };
            return Ok(format!("Conveyor Strap flow: {state}"));
        }
        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let held_id = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|st| st.item_id.clone());

        if let Some(ref item_id) = held_id {
            if item_id != "aetherwork:mechanical_belt" {
                let at_end = self.mechanical_belts[belt_idx].end == pos
                    && self.mechanical_belts[belt_idx].start != pos;
                if self.mechanical_belts[belt_idx].try_insert(item_id, 1, at_end) {
                    if !is_creative {
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            inv.consume_selected(1);
                        }
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!(
                        "Placed {} on belt",
                        self.resolve_item_name(item_id)
                    ));
                }
            }
        }

        if let Some(removed) = self.mechanical_belts[belt_idx].items.pop() {
            let name = self.resolve_item_name(&removed.item_id);
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                inv.add_item(&removed.item_id, removed.count);
            }
            self.dirty_inventory_players.insert(player_id);
            Ok(format!("Took {name} x{} from belt", removed.count))
        } else {
            Err("Belt is empty (hold an item to place it)".into())
        }
    }

    /// Updates a [`ConveyorLift`]'s vertical height (`2..=20`), updating column blocks and KU load.
    pub fn set_conveyor_lift_height(
        &mut self,
        pos: BlockPos,
        new_height: u8,
    ) -> Result<u8, String> {
        let Some(l_idx) = self.conveyor_lifts.iter().position(|l| l.contains_pos(pos)) else {
            return Err("No Conveyor Lift at target position".into());
        };
        let clamped = new_height.clamp(ConveyorLift::MIN_HEIGHT, ConveyorLift::MAX_HEIGHT);
        let base = self.conveyor_lifts[l_idx].base;
        let old_height = self.conveyor_lifts[l_idx].height;
        self.conveyor_lifts[l_idx].set_height(clamped);
        let ku_impact = self.conveyor_lifts[l_idx].ku_impact();

        let (cx, cz, lx, lz) = world_to_chunk_coord(base.x, base.z);
        if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
            if clamped < old_height {
                for dy in (clamped as i32)..(old_height as i32) {
                    let ly = base.y + dy;
                    if ly >= 0
                        && (ly as usize) < CHUNK_SIZE_Y
                        && chunk.get(lx, ly as usize, lz) == BLOCK_CONVEYOR_LIFT
                    {
                        chunk.set(lx, ly as usize, lz, BLOCK_AIR);
                        chunk.modified = true;
                        self.dirty_block_updates
                            .push((base.x, ly, base.z, BLOCK_AIR));
                    }
                }
            } else if clamped > old_height {
                for dy in (old_height as i32)..(clamped as i32) {
                    let ly = base.y + dy;
                    if ly >= 0
                        && (ly as usize) < CHUNK_SIZE_Y
                        && chunk.get(lx, ly as usize, lz) == BLOCK_AIR
                    {
                        chunk.set(lx, ly as usize, lz, BLOCK_CONVEYOR_LIFT);
                        chunk.modified = true;
                        self.dirty_block_updates
                            .push((base.x, ly, base.z, BLOCK_CONVEYOR_LIFT));
                    }
                }
            }
        }
        self.seasonal_dirty_chunks.insert((cx, cz));
        self.kinetic_graph.insert_node(
            base,
            KineticComponentKind::Consumer {
                axis: KineticAxis::Z,
                ku_impact,
            },
        );
        self.kinetic_graph.solve();
        self.rebuild_machine_index();
        Ok(clamped)
    }

    /// Reverses a [`ConveyorLift`]'s vertical flow when using a Tinker's Spanner, or inserts/removes items.
    pub fn interact_with_conveyor_lift(
        &mut self,
        player_id: u64,
        pos: BlockPos,
    ) -> Result<String, String> {
        let Some(l_idx) = self.conveyor_lifts.iter().position(|l| l.contains_pos(pos)) else {
            return Err("No Conveyor Lift at target position".into());
        };
        let holding_wrench = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .is_some_and(|st| st.item_id == "aetherwork:wrench");
        if holding_wrench {
            self.conveyor_lifts[l_idx].upward = !self.conveyor_lifts[l_idx].upward;
            let dir = if self.conveyor_lifts[l_idx].upward {
                "UP"
            } else {
                "DOWN"
            };
            return Ok(format!("Conveyor Lift flow: {dir}"));
        }
        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let held_id = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|st| st.item_id.clone());
        if let Some(ref item_id) = held_id {
            if item_id != "aetherwork:conveyor_lift"
                && self.conveyor_lifts[l_idx].try_insert_entry(item_id, 1)
            {
                if !is_creative {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.consume_selected(1);
                    }
                }
                self.dirty_inventory_players.insert(player_id);
                return Ok(format!(
                    "Loaded {} into Conveyor Lift",
                    self.resolve_item_name(item_id)
                ));
            }
        }
        if let Some(removed) = self.conveyor_lifts[l_idx].items.pop() {
            let name = self.resolve_item_name(&removed.item_id);
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                inv.add_item(&removed.item_id, removed.count);
            }
            self.dirty_inventory_players.insert(player_id);
            Ok(format!("Took {name} x{} from Conveyor Lift", removed.count))
        } else {
            let h = self.conveyor_lifts[l_idx].height;
            let dir = if self.conveyor_lifts[l_idx].upward {
                "UP"
            } else {
                "DOWN"
            };
            Ok(format!("Conveyor Lift ({h}m | {dir})"))
        }
    }

    /// Updates a placed [`FoodOven`]'s target temperature (`100..=300°C`) and internal belt speed (`0.25..=2.0`).
    pub fn set_food_oven_params(
        &mut self,
        pos: BlockPos,
        target_temp_c: f32,
        belt_speed: f32,
    ) -> Result<String, String> {
        let Some(oven) = self.food_ovens.iter_mut().find(|o| o.contains_pos(pos)) else {
            return Err("Hearth Tunnel Oven not found".into());
        };
        oven.set_target_temp(target_temp_c);
        oven.set_belt_speed(belt_speed);
        Ok(format!(
            "Oven set to {:.0}°C @ {:.2}x belt speed",
            oven.target_temp_c, oven.belt_speed
        ))
    }

    /// Re-orients a placed [`FoodOven`] anchored at `anchor` along `axis` and `dir_sign` (if not belt-snapped).
    pub fn set_food_oven_orientation(&mut self, anchor: BlockPos, axis: KineticAxis, dir_sign: i8) {
        let Some(o_idx) = self.food_ovens.iter().position(|o| o.anchor == anchor) else {
            return;
        };
        let old_drive = self.food_ovens[o_idx].drive_pos();
        self.kinetic_graph.remove_node(old_drive);
        let old_fp = self.food_ovens[o_idx].footprint_blocks();
        for fp in old_fp {
            if fp != anchor && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                let mut changed = false;
                if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                    if chunk.get(lx, fp.y as usize, lz) == BLOCK_FOOD_OVEN {
                        chunk.set(lx, fp.y as usize, lz, BLOCK_AIR);
                        chunk.modified = true;
                        changed = true;
                    }
                }
                if changed {
                    self.record_dirty_block_update(fp.x, fp.y, fp.z, BLOCK_AIR);
                }
            }
        }
        let h_axis = if matches!(axis, KineticAxis::Y) {
            KineticAxis::X
        } else {
            axis
        };
        self.food_ovens[o_idx].axis = h_axis;
        self.food_ovens[o_idx].dir_sign = if dir_sign < 0 { -1 } else { 1 };
        let new_fp = self.food_ovens[o_idx].footprint_blocks();
        for fp in new_fp {
            if fp != anchor && fp.y >= 0 && (fp.y as usize) < CHUNK_SIZE_Y {
                let (cx, cz, lx, lz) = world_to_chunk_coord(fp.x, fp.z);
                let mut changed = false;
                if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                    if chunk.get(lx, fp.y as usize, lz) == BLOCK_AIR {
                        chunk.set(lx, fp.y as usize, lz, BLOCK_FOOD_OVEN);
                        chunk.modified = true;
                        changed = true;
                    }
                }
                if changed {
                    self.record_dirty_block_update(fp.x, fp.y, fp.z, BLOCK_FOOD_OVEN);
                }
            }
        }
        let new_drive = self.food_ovens[o_idx].drive_pos();
        let new_drive_axis = self.food_ovens[o_idx].drive_axis();
        self.kinetic_graph.insert_node(
            new_drive,
            KineticComponentKind::Consumer {
                axis: new_drive_axis,
                ku_impact: self.food_ovens[o_idx].ku_impact,
            },
        );
        self.kinetic_graph.solve();
        self.rebuild_machine_index();
    }

    /// Interacts with a [`FoodOven`]: collects finished output, adds fuel, inserts food, or reports status.
    pub fn interact_with_food_oven(
        &mut self,
        player_id: u64,
        pos: BlockPos,
    ) -> Result<String, String> {
        let Some(o_idx) = self.food_ovens.iter().position(|o| o.contains_pos(pos)) else {
            return Err("Hearth Tunnel Oven not registered".into());
        };
        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let held_id = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|st| st.item_id.clone());

        if let Some((out_id, out_cnt)) = self.food_ovens[o_idx].output_buffer.take() {
            let name = self.resolve_item_name(&out_id);
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                inv.add_item(&out_id, out_cnt);
            }
            self.dirty_inventory_players.insert(player_id);
            return Ok(format!(
                "Collected {name} x{out_cnt} from Hearth Tunnel Oven"
            ));
        }

        if let Some(ref item_id) = held_id {
            if let Some(fuel_secs) = FoodOven::fuel_duration_secs(item_id) {
                self.food_ovens[o_idx].fuel_remaining_sec += fuel_secs;
                if !is_creative {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.consume_selected(1);
                    }
                }
                self.dirty_inventory_players.insert(player_id);
                return Ok(format!(
                    "Added {} (+{:.0}s heat)",
                    self.resolve_item_name(item_id),
                    fuel_secs
                ));
            }
            if self.food_ovens[o_idx].try_insert_item_with_recipes(item_id, 1, &self.merged_recipes)
            {
                if !is_creative {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.consume_selected(1);
                    }
                }
                self.dirty_inventory_players.insert(player_id);
                return Ok(format!(
                    "Loaded {} onto Hearth Tunnel Oven belt",
                    self.resolve_item_name(item_id)
                ));
            }
        }

        let o = &self.food_ovens[o_idx];
        Ok(format!(
            "Hearth Tunnel Oven: {:.0}°C / {:.0}°C | {:.2}x | {} items",
            o.current_temp_c,
            o.target_temp_c,
            o.belt_speed,
            o.items.len()
        ))
    }

    /// Sets the rotational [`KineticAxis`] of a placed [`WindmillBearing`] (e.g. from placement face).
    pub fn set_windmill_axis(&mut self, pos: BlockPos, axis: KineticAxis) {
        self.set_kinetic_block_axis(pos, axis);
    }

    /// Resolves the best [`KineticAxis`] for a newly placed kinetic block at `pos`:
    /// keeps `preferred` (the clicked face normal) if a neighbor along `preferred` connects on
    /// that axis, otherwise snaps to any adjacent kinetic neighbor with an open axial connector
    /// pointing into `pos`, falling back to `preferred`.
    pub fn resolve_kinetic_placement_axis(
        &self,
        pos: BlockPos,
        preferred: KineticAxis,
    ) -> KineticAxis {
        let neighbor_connects = |ax: KineticAxis| -> bool {
            let [dx, dy, dz] = ax.unit_vec();
            for sign in [-1, 1] {
                let nb_pos = BlockPos {
                    x: pos.x + dx * sign,
                    y: pos.y + dy * sign,
                    z: pos.z + dz * sign,
                };
                if let Some(nb) = self.kinetic_graph.get_node(nb_pos) {
                    if nb.kind.connects_along_axis(ax) {
                        return true;
                    }
                }
            }
            false
        };

        if neighbor_connects(preferred) {
            return preferred;
        }
        for ax in [KineticAxis::X, KineticAxis::Y, KineticAxis::Z] {
            if ax != preferred && neighbor_connects(ax) {
                return ax;
            }
        }
        preferred
    }

    /// Sets the rotational [`KineticAxis`] of any axial kinetic block at `pos` and re-solves
    /// the kinetic network graph.
    pub fn set_kinetic_block_axis(&mut self, pos: BlockPos, axis: KineticAxis) {
        if let Some(wm) = self.windmills.iter_mut().find(|w| w.pos == pos) {
            wm.axis = axis;
        }
        if let Some(ww) = self.water_wheels.iter_mut().find(|w| w.pos == pos) {
            ww.axis = axis;
        }
        if let Some(pump) = self.mechanical_pumps.iter_mut().find(|p| p.pos == pos) {
            pump.axis = axis;
        }
        if let Some(machine) = self.kinetic_machines.iter_mut().find(|m| m.pos == pos) {
            machine.axis = axis;
        }
        let mut graph_pos = pos;
        if let Some(turbine) = self.steam_turbines.iter_mut().find(|t| t.contains_pos(pos)) {
            graph_pos = turbine.pos;
            let old_far = turbine.far_axle_pos();
            turbine.axis = axis;
            let new_far = turbine.far_axle_pos();
            if old_far != turbine.pos && old_far != new_far {
                self.kinetic_graph.remove_node(old_far);
            }
            if new_far != turbine.pos {
                self.kinetic_graph
                    .insert_node(new_far, KineticComponentKind::Shaft { axis });
            }
        }
        if let Some(dynamo) = self.dynamos.iter_mut().find(|d| d.contains_pos(pos)) {
            graph_pos = dynamo.pos;
            let old_far = dynamo.far_axle_pos();
            dynamo.axis = axis;
            let new_far = dynamo.far_axle_pos();
            if old_far != dynamo.pos && old_far != new_far {
                self.kinetic_graph.remove_node(old_far);
            }
            if new_far != dynamo.pos {
                self.kinetic_graph
                    .insert_node(new_far, KineticComponentKind::Shaft { axis });
            }
        }
        self.rebuild_machine_index();
        if let Some(node) = self.kinetic_graph.get_node(graph_pos).cloned() {
            let updated = match node.kind {
                KineticComponentKind::Shaft { .. } => KineticComponentKind::Shaft { axis },
                KineticComponentKind::Cogwheel { large, .. } => {
                    KineticComponentKind::Cogwheel { axis, large }
                }
                KineticComponentKind::Clutch { engaged, .. } => {
                    KineticComponentKind::Clutch { axis, engaged }
                }
                KineticComponentKind::Gearshift { inverted, .. } => {
                    KineticComponentKind::Gearshift { axis, inverted }
                }
                KineticComponentKind::Source {
                    base_rpm,
                    ku_capacity,
                    ..
                } => KineticComponentKind::Source {
                    axis,
                    base_rpm,
                    ku_capacity,
                },
                KineticComponentKind::Consumer { ku_impact, .. } => {
                    KineticComponentKind::Consumer { axis, ku_impact }
                }
                KineticComponentKind::Gearbox { .. } => KineticComponentKind::Gearbox {
                    vertical: axis != KineticAxis::Y,
                },
            };
            self.kinetic_graph.insert_node(graph_pos, updated);
        }
    }

    /// Orients a placed Feed Nozzle (`BLOCK_FUNNEL`) along `facing` (`±1` on one axis).
    pub fn set_funnel_facing(&mut self, pos: BlockPos, facing: (i32, i32, i32)) {
        if let Some(f) = self.kinetic_funnels.iter_mut().find(|f| f.pos == pos) {
            f.facing = facing;
        }
    }

    /// Resolves the best horizontal facing `(dx, 0, dz)` for a newly placed [`KineticFunnel`],
    /// preferring a direction that bridges a chest at `pos - dir` to a belt/machine at `pos + dir`.
    pub fn resolve_funnel_placement_facing(
        &self,
        pos: BlockPos,
        preferred: (i32, i32, i32),
    ) -> (i32, i32, i32) {
        let has_chest_behind = |dir: (i32, i32, i32)| -> bool {
            let cp = BlockPos {
                x: pos.x - dir.0,
                y: pos.y - dir.1,
                z: pos.z - dir.2,
            };
            is_chest_block(self.get_block(cp.x, cp.y, cp.z))
                || self.chests.iter().any(|c| c.pos == cp)
        };
        let has_belt_or_machine_ahead = |dir: (i32, i32, i32)| -> bool {
            let tp = BlockPos {
                x: pos.x + dir.0,
                y: pos.y + dir.1,
                z: pos.z + dir.2,
            };
            self.mechanical_belts.iter().any(|b| b.contains_pos(tp))
                || self.kinetic_machines.iter().any(|m| m.pos == tp)
        };
        let dirs = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)];
        if let Some(&bridge) = dirs
            .iter()
            .find(|&&d| has_chest_behind(d) && has_belt_or_machine_ahead(d))
        {
            return bridge;
        }
        if preferred.1 == 0
            && (preferred.0 != 0 || preferred.2 != 0)
            && (has_chest_behind(preferred) || has_belt_or_machine_ahead(preferred))
        {
            return preferred;
        }
        if let Some(&connected) = dirs
            .iter()
            .find(|&&d| has_chest_behind(d) || has_belt_or_machine_ahead(d))
        {
            return connected;
        }
        preferred
    }

    /// Orients a placed Bellows Blower (`BLOCK_ENCASED_FAN`) so its fan face points along `axis`
    /// with sign `facing_sign` (`+1` or `-1`) toward the player.
    pub fn set_blower_facing(&mut self, pos: BlockPos, axis: KineticAxis, facing_sign: i8) {
        let sign = if facing_sign < 0 { -1 } else { 1 };
        if let Some(machine) = self.kinetic_machines.iter_mut().find(|m| m.pos == pos) {
            machine.axis = axis;
            if let KineticMachineKind::EncasedFan {
                facing_sign: ref mut cur_sign,
                ..
            } = machine.kind
            {
                *cur_sign = sign;
            }
        }
        self.set_kinetic_block_axis(pos, axis);
    }

    fn windmill_sail_weight(b: u16) -> u16 {
        match b {
            BLOCK_WINDMILL_SAIL => 2,
            BLOCK_TIMBER_PLANK | BLOCK_BAMBOO | BLOCK_LEAF_FOLIAGE | BLOCK_CHERRY_LEAVES
            | BLOCK_PINE_LEAVES | BLOCK_MAPLE_LEAVES | BLOCK_BRASS_CASING | BLOCK_AETHER_GLASS => 1,
            _ => 0,
        }
    }

    fn collect_windmill_sail_positions(&self, center: BlockPos) -> (u16, Vec<(BlockPos, u16)>) {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        let mut out = Vec::new();
        visited.insert(center);
        for (dx, dy, dz) in [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ] {
            let nb = BlockPos {
                x: center.x + dx,
                y: center.y + dy,
                z: center.z + dz,
            };
            let b = self.get_block(nb.x, nb.y, nb.z);
            if Self::windmill_sail_weight(b) > 0 && visited.insert(nb) {
                queue.push_back(nb);
            }
        }
        let mut power: u16 = 0;
        while let Some(cur) = queue.pop_front() {
            let b = self.get_block(cur.x, cur.y, cur.z);
            let w = Self::windmill_sail_weight(b);
            if w == 0 {
                continue;
            }
            out.push((cur, b));
            power = power.saturating_add(w).min(128);
            if out.len() >= 128 {
                break;
            }
            for (dx, dy, dz) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                let nb = BlockPos {
                    x: cur.x + dx,
                    y: cur.y + dy,
                    z: cur.z + dz,
                };
                if !visited.contains(&nb)
                    && Self::windmill_sail_weight(self.get_block(nb.x, nb.y, nb.z)) > 0
                {
                    visited.insert(nb);
                    queue.push_back(nb);
                }
            }
        }
        (power, out)
    }

    /// Re-evaluates all windmills against sky access, force-field shielding, and weather,
    /// updating `kinetic_graph` and solving if `solve_now` and any node changed. Returns `(total_ku, graph_dirty)`.
    fn recompute_windmill_kinetic_nodes(&mut self, solve_now: bool) -> (f32, bool) {
        let weather_wind_mult = match self.weather {
            Weather::Clear => 1.0_f32,
            Weather::Rain | Weather::Snow => 1.25_f32,
            Weather::Thunderstorm | Weather::Blizzard => 1.55_f32,
            Weather::TornadoWarning | Weather::Hurricane => 1.85_f32,
        };
        let mut total_ku_capacity = 0.0_f32;
        let mut graph_dirty = false;
        let mut all_unassembled_loaded = true;
        let sails_dirty = self.windmill_sails_dirty;
        let wm_count = self.windmills.len();
        for i in 0..wm_count {
            let pos = self.windmills[i].pos;
            let sky = self.has_sky_access(pos.x, pos.y + 1, pos.z);
            let shielded = self
                .force_fields
                .iter()
                .any(|f| f.active && f.shields_wind && f.covers_xz(pos.x as f64, pos.z as f64));
            if sails_dirty && self.windmills[i].assembled_blocks.is_empty() {
                if self.is_chunk_loaded_at(pos.x, pos.z) {
                    let sails = self.count_attached_windmill_sails(pos);
                    self.windmills[i].sail_count = sails;
                } else {
                    all_unassembled_loaded = false;
                }
            }
            let windmill = &self.windmills[i];
            let (rpm, ku) = windmill.evaluate(sky, shielded, weather_wind_mult);
            total_ku_capacity += ku;
            if self.kinetic_graph.get_node(windmill.pos).is_some() {
                graph_dirty |= self.kinetic_graph.update_node_if_changed(
                    windmill.pos,
                    KineticComponentKind::Source {
                        axis: windmill.axis,
                        base_rpm: rpm,
                        ku_capacity: ku,
                    },
                );
            }
        }
        if sails_dirty && all_unassembled_loaded {
            self.windmill_sails_dirty = false;
        }
        if solve_now && graph_dirty && !self.kinetic_graph.nodes.is_empty() {
            self.kinetic_graph.solve();
        }
        (total_ku_capacity, graph_dirty)
    }

    /// Counts connected sail power attached to a [`WindmillBearing`] at `center`.
    pub fn count_attached_windmill_sails(&self, center: BlockPos) -> u16 {
        self.collect_windmill_sail_positions(center).0
    }

    /// Finds the [`WindmillBearing`] connected to a sail block at `sail_pos`, if any.
    pub fn find_windmill_bearing_for_sail(&self, sail_pos: BlockPos) -> Option<BlockPos> {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(sail_pos);
        queue.push_back(sail_pos);
        while let Some(cur) = queue.pop_front() {
            for (dx, dy, dz) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                let nb = BlockPos {
                    x: cur.x + dx,
                    y: cur.y + dy,
                    z: cur.z + dz,
                };
                if !visited.insert(nb) {
                    continue;
                }
                let b = self.get_block(nb.x, nb.y, nb.z);
                if b == BLOCK_WINDMILL_BEARING && self.windmills.iter().any(|w| w.pos == nb) {
                    return Some(nb);
                }
                if Self::windmill_sail_weight(b) > 0 && visited.len() < 192 {
                    queue.push_back(nb);
                }
            }
        }
        None
    }

    /// Assembles connected sail blocks around `self.windmills[idx]` into a rotating contraption.
    pub fn assemble_windmill_contraption(&mut self, idx: usize) {
        let Some(wm) = self.windmills.get(idx) else {
            return;
        };
        if !wm.assembled_blocks.is_empty() {
            return;
        }
        let center = wm.pos;
        let (power, blocks) = self.collect_windmill_sail_positions(center);
        if power < 8 || blocks.is_empty() {
            return;
        }
        let mut assembled = Vec::with_capacity(blocks.len());
        for (bpos, bid) in blocks {
            let (cx, cz, lx, lz) = world_to_chunk_coord(bpos.x, bpos.z);
            if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                if bpos.y >= 0 && (bpos.y as usize) < CHUNK_SIZE_Y {
                    chunk.set(lx, bpos.y as usize, lz, BLOCK_AIR);
                    chunk.modified = true;
                    self.seasonal_dirty_chunks.insert((cx, cz));
                    self.dirty_block_updates_overflow = true;
                }
            }
            assembled.push((bpos.x - center.x, bpos.y - center.y, bpos.z - center.z, bid));
        }
        if let Some(wm) = self.windmills.get_mut(idx) {
            wm.sail_count = power;
            wm.assembled_blocks = assembled;
        }
    }

    /// Restores assembled contraption blocks back into voxel chunks when paused or broken.
    pub fn disassemble_windmill_contraption(&mut self, idx: usize) {
        let (center, blocks) = {
            let Some(wm) = self.windmills.get_mut(idx) else {
                return;
            };
            if wm.assembled_blocks.is_empty() {
                return;
            }
            (wm.pos, std::mem::take(&mut wm.assembled_blocks))
        };
        for (dx, dy, dz, bid) in blocks {
            let wx = center.x + dx;
            let wy = center.y + dy;
            let wz = center.z + dz;
            if self.get_block(wx, wy, wz) == BLOCK_AIR {
                let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
                if let Some(chunk) = self.chunks.get_mut(&(cx, cz)) {
                    if wy >= 0 && (wy as usize) < CHUNK_SIZE_Y {
                        chunk.set(lx, wy as usize, lz, bid);
                        chunk.modified = true;
                        self.seasonal_dirty_chunks.insert((cx, cz));
                        self.dirty_block_updates_overflow = true;
                    }
                }
            }
        }
        self.windmill_sails_dirty = true;
    }

    /// Interacts with an in-world Arc Furnace at `pos`:
    /// - Collects finished `output_item` if present.
    /// - Inserts 1 held smeltable/bakable item if compatible.
    /// - Reports current smelting progress if busy.
    /// - Returns `Ok(None)` when empty and not holding a smeltable item so the caller can open UI.
    pub fn interact_with_furnace(
        &mut self,
        player_id: u64,
        pos: BlockPos,
    ) -> Result<Option<String>, String> {
        if self.get_block(pos.x, pos.y, pos.z) != BLOCK_FURNACE {
            return Err("No Arc Furnace at target".into());
        }
        if !self.world_furnaces.iter().any(|f| f.pos == pos) {
            self.world_furnaces.push(WorldFurnace::new(pos));
            self.rebuild_machine_index();
        }
        let f_idx = self
            .world_furnaces
            .iter()
            .position(|f| f.pos == pos)
            .ok_or_else(|| "Furnace missing".to_string())?;

        if let Some((out_id, out_cnt)) = self.world_furnaces[f_idx].output_item.take() {
            let name = self.resolve_item_name(&out_id);
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                inv.add_item(&out_id, out_cnt);
            }
            self.dirty_inventory_players.insert(player_id);
            return Ok(Some(format!(
                "Collected {name} x{out_cnt} from Arc Furnace"
            )));
        }

        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let held_id = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|st| st.item_id.clone());

        if let Some(ref item_id) = held_id {
            if item_id == "aetherwork:aether_coal" {
                self.world_furnaces[f_idx].fuel_ticks_remaining = self.world_furnaces[f_idx]
                    .fuel_ticks_remaining
                    .saturating_add(WorldFurnace::TICKS_PER_COAL);
                if !is_creative {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.consume_selected(1);
                    }
                }
                self.dirty_inventory_players.insert(player_id);
                return Ok(Some(
                    "Added Aether Coal to Arc Furnace (fuel ready)".to_string(),
                ));
            }
            if let Some((_, _, dur)) = WorldFurnace::resolve_smelt(item_id) {
                let can_insert = self.world_furnaces[f_idx].pending_output.is_none()
                    && match &self.world_furnaces[f_idx].input_item {
                        None => true,
                        Some((cur_id, cur_cnt)) => cur_id == item_id && *cur_cnt < 16,
                    };
                if can_insert {
                    if let Some((_, ref mut cnt)) = self.world_furnaces[f_idx].input_item {
                        *cnt += 1;
                    } else {
                        self.world_furnaces[f_idx].input_item = Some((item_id.clone(), 1));
                        self.world_furnaces[f_idx].progress_ticks = 0;
                        self.world_furnaces[f_idx].total_ticks = dur;
                    }
                    if !is_creative {
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            inv.consume_selected(1);
                        }
                    }
                    self.dirty_inventory_players.insert(player_id);
                    let name = self.resolve_item_name(item_id);
                    return Ok(Some(
                        if self.world_furnaces[f_idx].fuel_ticks_remaining > 0 {
                            format!("Placed {name} into Arc Furnace (smelting...)")
                        } else {
                            format!("Placed {name} into Arc Furnace (needs Aether Coal)")
                        },
                    ));
                }
            }
        }

        if let Some((ref in_id, in_cnt)) = self.world_furnaces[f_idx].input_item {
            let pct = ((self.world_furnaces[f_idx].progress_ticks as f32
                / self.world_furnaces[f_idx].total_ticks.max(1) as f32)
                * 100.0)
                .clamp(0.0, 100.0);
            let name = self.resolve_item_name(in_id);
            return Ok(Some(
                if self.world_furnaces[f_idx].fuel_ticks_remaining > 0 {
                    format!("Arc Furnace smelting {name} x{in_cnt} ({pct:.0}%)")
                } else {
                    format!("Arc Furnace has {name} x{in_cnt} — add Aether Coal to smelt")
                },
            ));
        }

        Ok(None)
    }

    /// Starts an `aetherwork:arc_smelter` recipe inside the physical [`WorldFurnace`] at `pos`
    /// by consuming its inputs from `player_id`'s inventory.
    pub fn start_furnace_recipe(
        &mut self,
        player_id: u64,
        pos: BlockPos,
        recipe_id: &str,
    ) -> Result<String, String> {
        if self.get_block(pos.x, pos.y, pos.z) != BLOCK_FURNACE {
            return Err("No Arc Furnace at target".into());
        }
        let recipes = self.available_recipes();
        let recipe = recipes
            .into_iter()
            .find(|r| r.id == recipe_id)
            .ok_or_else(|| format!("Unknown recipe '{recipe_id}'"))?;
        if recipe.machine_id != "aetherwork:arc_smelter" {
            return Err("Recipe is not an Arc Furnace recipe".into());
        }
        if !self.world_furnaces.iter().any(|f| f.pos == pos) {
            self.world_furnaces.push(WorldFurnace::new(pos));
            self.rebuild_machine_index();
        }
        let f_idx = self
            .world_furnaces
            .iter()
            .position(|f| f.pos == pos)
            .ok_or_else(|| "Furnace missing".to_string())?;
        if self.world_furnaces[f_idx].input_item.is_some()
            || self.world_furnaces[f_idx].output_item.is_some()
        {
            return Err("Arc Furnace is busy or has uncollected output".into());
        }
        let recipe_uses_coal = recipe
            .inputs
            .iter()
            .any(|i| i.item_id == "aetherwork:aether_coal");
        let need_extra_coal =
            !recipe_uses_coal && self.world_furnaces[f_idx].fuel_ticks_remaining == 0;
        let inv = self
            .player_inventories
            .get_mut(&player_id)
            .ok_or_else(|| "Player inventory missing".to_string())?;
        let recipe_name = recipe.name.as_deref().unwrap_or(&recipe.id);
        for ing in &recipe.inputs {
            if inv.count_item(&ing.item_id) < ing.count {
                let name = self.resolve_item_name(&ing.item_id);
                return Err(format!("Need {} x{} for {}", name, ing.count, recipe_name));
            }
        }
        if need_extra_coal && inv.count_item("aetherwork:aether_coal") < 1 {
            return Err("Need Aether Coal x1 to fuel Arc Furnace".into());
        }
        for ing in &recipe.inputs {
            inv.consume_item(&ing.item_id, ing.count);
        }
        if need_extra_coal {
            inv.consume_item("aetherwork:aether_coal", 1);
        }
        self.dirty_inventory_players.insert(player_id);
        let display_in = recipe
            .inputs
            .iter()
            .find(|i| i.item_id != "aetherwork:aether_coal")
            .or_else(|| recipe.inputs.first())
            .map(|i| i.item_id.clone())
            .unwrap_or_else(|| "aetherwork:aether_coal".into());
        let out = recipe
            .outputs
            .first()
            .map(|o| (o.item_id.clone(), o.count.max(1)))
            .ok_or_else(|| "Recipe has no output".to_string())?;
        let dur = recipe.duration_ticks.max(20);
        let f = &mut self.world_furnaces[f_idx];
        f.input_item = Some((display_in, 1));
        f.pending_output = Some(out);
        if recipe_uses_coal || need_extra_coal {
            f.fuel_ticks_remaining = f
                .fuel_ticks_remaining
                .saturating_add(WorldFurnace::TICKS_PER_COAL);
        }
        f.progress_ticks = 0;
        f.total_ticks = dur;
        Ok(format!("Started {recipe_name} in Arc Furnace"))
    }

    /// Inspects `player_id`'s 3x3 `craft_grid` when closing or crafting at the Arc Furnace at `pos`.
    /// If the grid matches an `arc_smelter` recipe or contains a smeltable item, consumes those
    /// items and starts smelting/baking inside the physical [`WorldFurnace`] at `pos`.
    pub fn try_start_furnace_from_grid(&mut self, player_id: u64, pos: BlockPos) -> Option<String> {
        if self.get_block(pos.x, pos.y, pos.z) != BLOCK_FURNACE {
            return None;
        }
        if !self.world_furnaces.iter().any(|f| f.pos == pos) {
            self.world_furnaces.push(WorldFurnace::new(pos));
            self.rebuild_machine_index();
        }
        let f_idx = self.world_furnaces.iter().position(|f| f.pos == pos)?;
        let furnace_empty = self.world_furnaces[f_idx].input_item.is_none()
            && self.world_furnaces[f_idx].output_item.is_none();

        let grid = self.player_inventories.get(&player_id)?.craft_grid.clone();
        if furnace_empty {
            let recipes = self.available_recipes();
            let access = StationAccess {
                arc_smelter: true,
                ..StationAccess::default()
            };
            if let Some(m) = match_crafting_grid(&grid, &recipes, access) {
                if m.recipe.machine_id == "aetherwork:arc_smelter" {
                    let batches = m
                        .consume_plan
                        .iter()
                        .enumerate()
                        .filter(|(_, &take)| take > 0)
                        .map(|(gi, &take)| grid[gi].as_ref().map(|st| st.count / take).unwrap_or(0))
                        .min()
                        .unwrap_or(1)
                        .clamp(1, 32);
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        for (gi, &take) in m.consume_plan.iter().enumerate() {
                            let total_take = take.saturating_mul(batches);
                            if total_take > 0 {
                                if let Some(st) = &mut inv.craft_grid[gi] {
                                    if st.count <= total_take {
                                        inv.craft_grid[gi] = None;
                                    } else {
                                        st.count -= total_take;
                                    }
                                }
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                    }
                    let display_in = m
                        .recipe
                        .inputs
                        .iter()
                        .find(|i| i.item_id != "aetherwork:aether_coal")
                        .or_else(|| m.recipe.inputs.first())
                        .map(|i| i.item_id.clone())
                        .unwrap_or_else(|| "aetherwork:aether_coal".into());
                    let out = m
                        .recipe
                        .outputs
                        .first()
                        .map(|o| (o.item_id.clone(), o.count.max(1)))?;
                    let coal_per_batch: u32 = m
                        .recipe
                        .inputs
                        .iter()
                        .filter(|i| i.item_id == "aetherwork:aether_coal")
                        .map(|i| i.count)
                        .sum();
                    let recipe_name = m.recipe.name.as_deref().unwrap_or(&m.recipe.id);
                    let f = &mut self.world_furnaces[f_idx];
                    f.input_item = Some((display_in, batches));
                    f.pending_output = Some(out);
                    if coal_per_batch > 0 {
                        f.fuel_ticks_remaining = f.fuel_ticks_remaining.saturating_add(
                            WorldFurnace::TICKS_PER_COAL
                                .saturating_mul(coal_per_batch)
                                .saturating_mul(batches),
                        );
                    }
                    f.progress_ticks = 0;
                    f.total_ticks = m.recipe.duration_ticks.max(20);
                    return Some(format!("Started {recipe_name} x{batches} in Arc Furnace"));
                }
            }
        }

        // Fallback / top-up: add matching smeltable items (up to 64 total), then take ONLY the
        // Aether Coal needed to cover any remaining fuel deficit for the queued items.
        let mut added_item: Option<(String, u32, u32)> = None;
        let existing_input = self.world_furnaces[f_idx].input_item.clone();
        if let Some((ref cur_id, cur_cnt)) = existing_input {
            if self.world_furnaces[f_idx].pending_output.is_none() {
                if let Some((_, _, dur)) = WorldFurnace::resolve_smelt(cur_id) {
                    let mut space = 64u32.saturating_sub(cur_cnt);
                    let mut total_added = 0u32;
                    if space > 0 {
                        for (gi, slot) in grid.iter().enumerate() {
                            if space == 0 {
                                break;
                            }
                            if let Some(st) = slot {
                                if &st.item_id == cur_id {
                                    let take = st.count.min(space);
                                    if take > 0 {
                                        if let Some(inv) =
                                            self.player_inventories.get_mut(&player_id)
                                        {
                                            if st.count <= take {
                                                inv.craft_grid[gi] = None;
                                            } else if let Some(cur) = &mut inv.craft_grid[gi] {
                                                cur.count -= take;
                                            }
                                            self.dirty_inventory_players.insert(player_id);
                                        }
                                        space -= take;
                                        total_added += take;
                                    }
                                }
                            }
                        }
                    }
                    if total_added > 0 {
                        if let Some((_, ref mut cnt)) = self.world_furnaces[f_idx].input_item {
                            *cnt += total_added;
                        }
                        added_item = Some((cur_id.clone(), total_added, dur));
                    }
                }
            }
        } else if self.world_furnaces[f_idx].output_item.is_none() {
            for (gi, slot) in grid.iter().enumerate() {
                if let Some(st) = slot {
                    if let Some((_, _, dur)) = WorldFurnace::resolve_smelt(&st.item_id) {
                        let take = st.count.min(64);
                        let item_id = st.item_id.clone();
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            if st.count <= take {
                                inv.craft_grid[gi] = None;
                            } else if let Some(cur) = &mut inv.craft_grid[gi] {
                                cur.count -= take;
                            }
                            self.dirty_inventory_players.insert(player_id);
                        }
                        let f = &mut self.world_furnaces[f_idx];
                        f.input_item = Some((item_id.clone(), take));
                        f.pending_output = None;
                        f.progress_ticks = 0;
                        f.total_ticks = dur;
                        added_item = Some((item_id, take, dur));
                        break;
                    }
                }
            }
        }

        // Compute exact fuel ticks needed for whatever is currently queued in the furnace.
        let ticks_needed = {
            let f = &self.world_furnaces[f_idx];
            if let Some((ref in_id, cnt)) = f.input_item {
                let dur = if f.pending_output.is_some() {
                    f.total_ticks.max(20)
                } else {
                    WorldFurnace::resolve_smelt(in_id)
                        .map(|(_, _, d)| d)
                        .unwrap_or(f.total_ticks.max(20))
                };
                dur.saturating_mul(cnt).saturating_sub(f.progress_ticks)
            } else {
                0
            }
        };
        let deficit = ticks_needed.saturating_sub(self.world_furnaces[f_idx].fuel_ticks_remaining);
        let mut coal_needed = deficit.div_ceil(WorldFurnace::TICKS_PER_COAL);
        let mut added_coal = false;
        if coal_needed > 0 {
            for (gi, slot) in grid.iter().enumerate() {
                if coal_needed == 0 {
                    break;
                }
                if let Some(st) = slot {
                    if st.item_id == "aetherwork:aether_coal" {
                        let take = st.count.min(coal_needed);
                        if take > 0 {
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                if st.count <= take {
                                    inv.craft_grid[gi] = None;
                                } else if let Some(slot_mut) = inv.craft_grid[gi].as_mut() {
                                    slot_mut.count -= take;
                                }
                                self.dirty_inventory_players.insert(player_id);
                            }
                            self.world_furnaces[f_idx].fuel_ticks_remaining = self.world_furnaces
                                [f_idx]
                                .fuel_ticks_remaining
                                .saturating_add(WorldFurnace::TICKS_PER_COAL.saturating_mul(take));
                            coal_needed -= take;
                            added_coal = true;
                        }
                    }
                }
            }
        }

        if let Some((item_id, count, _)) = added_item {
            let fueled = self.world_furnaces[f_idx].fuel_ticks_remaining > 0;
            let name = self.resolve_item_name(&item_id);
            let total_q = self.world_furnaces[f_idx]
                .input_item
                .as_ref()
                .map(|(_, c)| *c)
                .unwrap_or(count);
            return Some(if fueled {
                format!("Queued {name} x{total_q} in Arc Furnace (smelting...)")
            } else {
                format!("Placed {name} x{total_q} into Arc Furnace (needs Aether Coal)")
            });
        }
        if added_coal {
            return Some("Added Aether Coal to Arc Furnace (fuel ready)".to_string());
        }
        None
    }

    /// Sets the inline flow direction `[dx, dy, dz]` of a pipe fitting or facing of a distillation still.
    pub fn set_pipe_fitting_dir(&mut self, pos: BlockPos, dir: [i8; 3]) {
        if let Some(p) = self.fluid_pipes.iter_mut().find(|p| p.pos == pos) {
            if p.fitting != PipeFittingKind::Pipe {
                p.flow_dir = FluidPipeNode::sanitize_dir(dir);
            }
        }
        if dir[1] == 0 && (dir[0].abs() + dir[2].abs()) == 1 {
            if let Some(s) = self.distillation_stills.iter_mut().find(|s| s.pos == pos) {
                s.facing = [dir[0] as i32, 0, dir[2] as i32];
            }
        }
    }

    /// Cycles the inline flow direction of a pipe fitting across all 6 axes, or rotates a still horizontally.
    pub fn rotate_pipe_fitting(&mut self, pos: BlockPos) -> Result<String, String> {
        if let Some(s) = self.distillation_stills.iter_mut().find(|s| s.pos == pos) {
            let next = match s.facing {
                [0, 0, 1] => [1, 0, 0],
                [1, 0, 0] => [0, 0, -1],
                [0, 0, -1] => [-1, 0, 0],
                _ => [0, 0, 1],
            };
            s.facing = next;
            return Ok(format!(
                "Distillation Still facing {}",
                format_flow_dir([next[0] as i8, 0, next[2] as i8])
            ));
        }
        let Some(p) = self.fluid_pipes.iter_mut().find(|p| p.pos == pos) else {
            return Err("Pipe fitting not registered".into());
        };
        if p.fitting == PipeFittingKind::Pipe {
            return Err("Standard pipes connect on all sides".into());
        }
        let dir = p.cycle_flow_dir();
        let label = match p.fitting {
            PipeFittingKind::Valve => {
                format!("Pipe Valve aligned along {} axis", format_flow_axis(dir))
            }
            PipeFittingKind::FlowMeter => {
                format!("Flow Check Valve oriented {}", format_flow_dir(dir))
            }
            PipeFittingKind::Regulator => {
                format!("Pressure Regulator oriented {}", format_flow_dir(dir))
            }
            PipeFittingKind::Governor => format!("Flow Governor oriented {}", format_flow_dir(dir)),
            PipeFittingKind::Pipe => unreachable!(),
        };
        Ok(label)
    }

    /// Toggles a valve, flips a flow meter direction, or cycles a regulator PSI setpoint.
    pub fn interact_with_pipe_fitting(&mut self, pos: BlockPos) -> Result<String, String> {
        let Some(p) = self.fluid_pipes.iter_mut().find(|p| p.pos == pos) else {
            return Err("Pipe fitting not registered".into());
        };
        match p.fitting {
            PipeFittingKind::Valve => {
                p.valve_open = !p.valve_open;
                let state = if p.valve_open { "OPEN" } else { "CLOSED" };
                Ok(format!(
                    "Pipe Valve {state} ({} axis)",
                    format_flow_axis(p.flow_dir)
                ))
            }
            PipeFittingKind::FlowMeter => {
                p.flow_dir = [-p.flow_dir[0], -p.flow_dir[1], -p.flow_dir[2]];
                Ok(format!(
                    "Flow Check Valve direction: {} | {:.1} mB/t",
                    format_flow_dir(p.flow_dir),
                    p.flow_mb_per_tick
                ))
            }
            PipeFittingKind::Regulator => {
                let psi = p.cycle_regulator_psi();
                Ok(format!(
                    "Pressure Regulator set to {:.0} PSI ({})",
                    psi,
                    format_flow_dir(p.flow_dir)
                ))
            }
            PipeFittingKind::Governor => {
                let cap = p.cycle_governor_flow();
                Ok(format!(
                    "Flow Governor capped at {:.0} mB/t ({})",
                    cap,
                    format_flow_dir(p.flow_dir)
                ))
            }
            PipeFittingKind::Pipe => {
                let fl = p.fluid.map(|f| f.label()).unwrap_or("EMPTY");
                Ok(format!(
                    "Pipe: {fl} {:.0}/{:.0} mB | {:.0}/{:.0} PSI | {:.1} mB/t",
                    p.amount_mb,
                    p.max_mb,
                    p.pressure_psi,
                    p.tier.max_pressure_psi(),
                    p.flow_mb_per_tick
                ))
            }
        }
    }

    /// Toggles/interacts with a placed kinetic machine, source, clutch, gearshift, chute, or funnel.
    pub fn interact_with_kinetic_block(
        &mut self,
        player_id: u64,
        pos: BlockPos,
    ) -> Result<String, String> {
        let block_id = self.get_block(pos.x, pos.y, pos.z);
        match block_id {
            BLOCK_CLUTCH => {
                let Some(node) = self.kinetic_graph.get_node(pos).cloned() else {
                    return Err("Clutch not registered".into());
                };
                if let KineticComponentKind::Clutch { engaged, .. } = node.kind {
                    let next = !engaged;
                    self.kinetic_graph.set_clutch_engaged(pos, next);
                    Ok(if next {
                        "Torque Coupler ENGAGED (power connected)".into()
                    } else {
                        "Torque Coupler DISENGAGED (power disconnected)".into()
                    })
                } else {
                    Err("No clutch at target".into())
                }
            }
            BLOCK_GEARSHIFT => {
                let Some(node) = self.kinetic_graph.get_node(pos).cloned() else {
                    return Err("Gearshift not registered".into());
                };
                if let KineticComponentKind::Gearshift { inverted, .. } = node.kind {
                    let next = !inverted;
                    self.kinetic_graph.set_gearshift_inverted(pos, next);
                    Ok(if next {
                        "Phase Reverser INVERTED (rotation reversed)".into()
                    } else {
                        "Phase Reverser NORMAL".into()
                    })
                } else {
                    Err("No gearshift at target".into())
                }
            }
            BLOCK_GEARBOX => {
                let holding_wrench = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .is_some_and(|st| st.item_id == "aetherwork:wrench");
                if !holding_wrench {
                    return Err("Use a Tinker's Spanner to switch Bevel Junction mode".into());
                }
                let Some(node) = self.kinetic_graph.get_node(pos).cloned() else {
                    return Err("Bevel Junction not registered".into());
                };
                if let KineticComponentKind::Gearbox { vertical } = node.kind {
                    let next = !vertical;
                    self.kinetic_graph.set_gearbox_vertical(pos, next);
                    Ok(if next {
                        "Bevel Junction: VERTICAL (X/Y/Z axes)".into()
                    } else {
                        "Bevel Junction: HORIZONTAL (X/Z axes)".into()
                    })
                } else {
                    Err("No Bevel Junction at target".into())
                }
            }
            BLOCK_WINDMILL_BEARING => {
                let holding_wrench = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .is_some_and(|st| st.item_id == "aetherwork:wrench");
                if !holding_wrench {
                    return Err("Use a Tinker's Spanner to assemble/start the Zephyr Rotor".into());
                }
                let Some(w_idx) = self.windmills.iter().position(|w| w.pos == pos) else {
                    return Err("Windmill Bearing not registered".into());
                };
                let currently_assembled = self.windmills[w_idx].active
                    && !self.windmills[w_idx].assembled_blocks.is_empty();
                let next_active = !currently_assembled;
                self.windmills[w_idx].active = next_active;
                if next_active {
                    self.assemble_windmill_contraption(w_idx);
                } else {
                    self.disassemble_windmill_contraption(w_idx);
                }
                let sails = if !self.windmills[w_idx].assembled_blocks.is_empty() {
                    self.windmills[w_idx].sail_count
                } else if self.is_chunk_loaded_at(pos.x, pos.z) {
                    let s = self.count_attached_windmill_sails(pos);
                    self.windmills[w_idx].sail_count = s;
                    s
                } else {
                    self.windmills[w_idx].sail_count
                };
                if next_active && sails < 8 {
                    self.windmills[w_idx].active = false;
                }
                let sky = self.has_sky_access(pos.x, pos.y + 1, pos.z);
                let shielded = self
                    .force_fields
                    .iter()
                    .any(|f| f.active && f.shields_wind && f.covers_xz(pos.x as f64, pos.z as f64));
                let weather_wind_mult = match self.weather {
                    Weather::Clear => 1.0_f32,
                    Weather::Rain | Weather::Snow => 1.25_f32,
                    Weather::Thunderstorm | Weather::Blizzard => 1.55_f32,
                    Weather::TornadoWarning | Weather::Hurricane => 1.85_f32,
                };
                let (rpm, ku) = self.windmills[w_idx].evaluate(sky, shielded, weather_wind_mult);
                let active = self.windmills[w_idx].active;
                let axis = self.windmills[w_idx].axis;
                self.kinetic_graph.insert_node(
                    pos,
                    KineticComponentKind::Source {
                        axis,
                        base_rpm: rpm,
                        ku_capacity: ku,
                    },
                );
                if !active {
                    Ok("Zephyr Rotor PAUSED (vanes restored for editing)".into())
                } else if sails < 8 {
                    Err(format!(
                        "Zephyr Rotor needs 8+ Vane power attached ({sails}/8)"
                    ))
                } else if shielded {
                    Err("Zephyr Rotor blocked: inside Aegis Field Dome".into())
                } else if !sky {
                    Err("Zephyr Rotor blocked: needs sky access above".into())
                } else {
                    Ok(format!(
                        "Zephyr Rotor ACTIVE: {sails} vane power | {rpm:.1} RPM | {ku:.0} KU"
                    ))
                }
            }
            BLOCK_STEAM_BOILER => {
                let Some(b_idx) = self.boilers.iter().position(|b| b.pos == pos) else {
                    return Err("Steam Boiler not registered".into());
                };
                let is_creative =
                    self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
                let held_id = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .map(|st| st.item_id.clone());
                if held_id.as_deref() == Some("aetherwork:water_source") {
                    let b = &mut self.boilers[b_idx];
                    if b.water_mb >= b.max_water_mb - 1.0 {
                        return Ok("Steam Boiler water tank is full".into());
                    }
                    b.water_mb = (b.water_mb + 1_000.0).min(b.max_water_mb);
                    if !is_creative {
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            inv.consume_selected(1);
                        }
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!(
                        "Added 1,000 mB water ({:.0}/{:.0} mB)",
                        b.water_mb, b.max_water_mb
                    ));
                }
                let b = &mut self.boilers[b_idx];
                b.active = !b.active;
                Ok(if b.active {
                    "Steam Boiler ACTIVE".into()
                } else {
                    "Steam Boiler PAUSED".into()
                })
            }
            BLOCK_MULTIBLOCK_BOILER | BLOCK_BOILER_CASING => {
                if self.get_block(pos.x, pos.y, pos.z) == BLOCK_MULTIBLOCK_BOILER
                    && !self.multiblock_boilers.iter().any(|b| b.controller == pos)
                {
                    let uid = format!("mb_boiler_{}_{}_{}", pos.x, pos.y, pos.z);
                    self.multiblock_boilers
                        .push(MultiblockBoiler::new(uid, pos, pos, pos, 0));
                    self.recompute_all_multiblock_boilers();
                }
                let Some(b_idx) = self
                    .multiblock_boilers
                    .iter()
                    .position(|b| b.contains_pos(pos))
                else {
                    return Err("Not part of an active Industrial Boiler (place Controller + 2x2x2..4x4x4 Casing)".into());
                };
                let is_creative =
                    self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
                let held_id = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .map(|st| st.item_id.clone());
                if let Some(ref item_id) = held_id {
                    if item_id == "aetherwork:water_source" {
                        let b = &mut self.multiblock_boilers[b_idx];
                        if b.water_mb >= b.max_water_mb - 0.5 {
                            return Ok(format!(
                                "Water tank already full ({:.0}/{:.0} mB)",
                                b.water_mb, b.max_water_mb
                            ));
                        }
                        b.water_mb = (b.water_mb + 1_000.0).min(b.max_water_mb);
                        if !is_creative {
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                inv.consume_selected(1);
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Added 1,000 mB water ({:.0}/{:.0} mB)",
                            b.water_mb, b.max_water_mb
                        ));
                    }
                    if item_id == "aetherwork:liquid_fuel_canister"
                        || item_id == "aetherwork:refined_fuel_canister"
                        || item_id == "aetherwork:lava_canister"
                    {
                        let b = &mut self.multiblock_boilers[b_idx];
                        if b.liquid_fuel_mb >= b.max_liquid_fuel_mb - 0.5 {
                            return Ok(format!(
                                "Liquid fuel tank already full ({:.0}/{:.0} mB)",
                                b.liquid_fuel_mb, b.max_liquid_fuel_mb
                            ));
                        }
                        let add_mb = if item_id == "aetherwork:lava_canister" {
                            1_500.0
                        } else if item_id == "aetherwork:refined_fuel_canister" {
                            1_000.0
                        } else {
                            500.0
                        };
                        b.liquid_fuel_mb = (b.liquid_fuel_mb + add_mb).min(b.max_liquid_fuel_mb);
                        if !is_creative {
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                inv.consume_selected(1);
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Added {:.0} mB liquid fuel ({:.0}/{:.0} mB)",
                            add_mb, b.liquid_fuel_mb, b.max_liquid_fuel_mb
                        ));
                    }
                    if let Some(fuel_secs) = FoodOven::fuel_duration_secs(item_id) {
                        self.multiblock_boilers[b_idx].solid_fuel_secs += fuel_secs;
                        if !is_creative {
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                inv.consume_selected(1);
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Loaded {} (+{:.0}s fuel)",
                            self.resolve_item_name(item_id),
                            fuel_secs
                        ));
                    }
                }
                let b = &self.multiblock_boilers[b_idx];
                Ok(format!(
                    "Industrial Boiler ({} blk | {:.0}C/{:.0}C | {:.0} PSI | FUEL {:.0}s | LIQ {:.0}mB | H2O {:.0}mB | STM {:.0}mB | CO2 {:.0}mB{})",
                    b.volume_blocks,
                    b.current_temp_c,
                    b.max_temp_c(),
                    b.rated_pressure_psi(),
                    b.solid_fuel_secs,
                    b.liquid_fuel_mb,
                    b.water_mb,
                    b.steam_mb,
                    b.co2_mb,
                    if b.water_mb <= 0.0 {
                        " | NO WATER"
                    } else if b.stalled_by_exhaust {
                        " | NO EXHAUST"
                    } else {
                        ""
                    }
                ))
            }
            BLOCK_REFRACTORY_BRICK
            | BLOCK_CRUCIBLE_CORE
            | BLOCK_CRUCIBLE_SPOUT
            | BLOCK_CASTING_TABLE
            | BLOCK_CASTING_BASIN
            | BLOCK_FORGE_ANVIL => self.interact_with_foundry_block(player_id, pos),
            BLOCK_DISTILLATION_STILL => self.interact_with_distillation_still(player_id, pos),
            BLOCK_PRESSURE_TANK => {
                let Some(t) = self.pressure_tanks.iter().find(|t| t.pos == pos) else {
                    return Err("Pressure Tank not registered".into());
                };
                Ok(format!(
                    "Pressure Tank: {:.0}/{:.0} mB | {:.0}/{:.0} PSI",
                    t.steam_mb, t.max_steam_mb, t.pressure_psi, t.max_pressure_psi
                ))
            }
            BLOCK_PIPE_VALVE
            | BLOCK_PIPE_FLOW_METER
            | BLOCK_PIPE_REGULATOR
            | BLOCK_PIPE_GOVERNOR => self.interact_with_pipe_fitting(pos),
            BLOCK_EXHAUST_TANK | BLOCK_CO2_FILTER => {
                let Some(e) = self.exhaust_units.iter().find(|e| e.pos == pos) else {
                    return Err("Exhaust unit not registered".into());
                };
                match e.kind {
                    ExhaustUnitKind::Tank => Ok(format!(
                        "Exhaust Tank: {:.0}/{:.0} mB CO2",
                        e.co2_mb, e.max_co2_mb
                    )),
                    ExhaustUnitKind::Co2Filter => Ok(format!(
                        "CO2 Filter: scrubbed {:.0} mB CO2",
                        e.total_scrubbed_mb
                    )),
                }
            }
            BLOCK_FORCE_FIELD_EMITTER => {
                let Some(f) = self.force_fields.iter_mut().find(|f| f.pos == pos) else {
                    return Err("Force Field Generator not registered".into());
                };
                f.enabled = !f.enabled;
                if !f.enabled {
                    f.active = false;
                } else if self.battery_stored_wh > 0.5
                    || self.electrical_supplied_w >= f.base_watts_per_tick
                {
                    f.active = true;
                }
                let state = if !f.enabled {
                    "DISABLED"
                } else if f.active {
                    "ACTIVE"
                } else {
                    "UNPOWERED"
                };
                let radius_blocks = f.radius_blocks;
                self.recompute_windmill_kinetic_nodes(true);
                Ok(format!(
                    "Force Field {state} | Battery {:.0} Wh | Radius {radius_blocks:.0}m",
                    self.battery_stored_wh
                ))
            }
            BLOCK_LIGHTNING_ROD => {
                let sky = self.has_sky_access(pos.x, pos.y + 1, pos.z);
                let storm = matches!(self.weather, Weather::Thunderstorm | Weather::Hurricane);
                let linked_domes = self
                    .force_fields
                    .iter()
                    .filter(|f| f.covers_xz(pos.x as f64, pos.z as f64))
                    .count();
                let state = if !sky {
                    "BLOCKED (needs sky access)"
                } else if storm {
                    "CHARGING (+125 Wh/strike)"
                } else {
                    "STANDBY (charges grid in storms)"
                };
                Ok(format!(
                    "Storm Lightning Rod: {state} | Linked Grid: {:.0} Wh ({linked_domes} dome(s) in range) | R32m",
                    self.battery_stored_wh
                ))
            }
            BLOCK_KINETIC_DYNAMO | BLOCK_KINETIC_DYNAMO_T2 => {
                let Some(d) = self.dynamos.iter_mut().find(|d| d.contains_pos(pos)) else {
                    return Err("Kinetic Dynamo not registered".into());
                };
                d.active = !d.active;
                Ok(if d.active {
                    format!("Kinetic Dynamo (T{}) ACTIVE", d.tier)
                } else {
                    format!("Kinetic Dynamo (T{}) PAUSED", d.tier)
                })
            }
            BLOCK_FUNNEL => {
                let Some(f) = self.kinetic_funnels.iter_mut().find(|f| f.pos == pos) else {
                    return Err("Funnel not registered".into());
                };
                f.extract_from_chest = !f.extract_from_chest;
                Ok(if f.extract_from_chest {
                    "Feed Nozzle mode: EXTRACT from chest".into()
                } else {
                    "Feed Nozzle mode: INSERT into chest".into()
                })
            }
            BLOCK_CHUTE => {
                let Some(c_idx) = self.kinetic_chutes.iter().position(|c| c.pos == pos) else {
                    return Err("Chute not registered".into());
                };
                let is_creative =
                    self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
                let held_id = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .map(|st| st.item_id.clone());
                if self.kinetic_chutes[c_idx].item_id.is_none() {
                    if let Some(ref item_id) = held_id {
                        self.kinetic_chutes[c_idx].item_id = Some(item_id.clone());
                        self.kinetic_chutes[c_idx].count = 1;
                        if !is_creative {
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                inv.consume_selected(1);
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Dropped {} into Drop Hopper",
                            self.resolve_item_name(item_id)
                        ));
                    }
                    return Err("Drop Hopper is empty (hold an item to drop)".into());
                }
                if let Some(item_id) = self.kinetic_chutes[c_idx].item_id.take() {
                    let count = self.kinetic_chutes[c_idx].count.max(1);
                    self.kinetic_chutes[c_idx].count = 0;
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.add_item(&item_id, count);
                    }
                    self.dirty_inventory_players.insert(player_id);
                    Ok(format!(
                        "Took {} x{count} from Drop Hopper",
                        self.resolve_item_name(&item_id)
                    ))
                } else {
                    Err("Drop Hopper is empty".into())
                }
            }
            BLOCK_MECHANICAL_PRESS
            | BLOCK_MECHANICAL_SAW
            | BLOCK_ENCASED_FAN
            | BLOCK_MECHANICAL_MIXER
            | BLOCK_CRUSHING_MILL => {
                let Some(m_idx) = self.kinetic_machines.iter().position(|m| m.pos == pos) else {
                    return Err("Kinetic machine not registered".into());
                };
                let is_creative =
                    self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
                let held_id = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .map(|st| st.item_id.clone());

                if let Some((out_id, out_cnt)) = self.kinetic_machines[m_idx].output_item.take() {
                    let name = self.resolve_item_name(&out_id);
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.add_item(&out_id, out_cnt);
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!("Collected {name} x{out_cnt}"));
                }

                if let Some(ref item_id) = held_id {
                    if self.kinetic_machines[m_idx].try_insert_input(item_id, 1) {
                        if !is_creative {
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                inv.consume_selected(1);
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Inserted {} into machine",
                            self.resolve_item_name(item_id)
                        ));
                    }
                }

                if let Some((in_id, in_cnt)) = self.kinetic_machines[m_idx].input_item.take() {
                    self.kinetic_machines[m_idx].progress = 0.0;
                    let name = self.resolve_item_name(&in_id);
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.add_item(&in_id, in_cnt);
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!("Removed {name} x{in_cnt}"));
                }

                if let KineticMachineKind::EncasedFan { wash_mode, .. } =
                    &mut self.kinetic_machines[m_idx].kind
                {
                    *wash_mode = !*wash_mode;
                    return Ok(if *wash_mode {
                        "Bellows Blower mode: BULK WASH".into()
                    } else {
                        "Bellows Blower mode: BULK SMELT".into()
                    });
                }
                Err("Hold a compatible item to process".into())
            }
            BLOCK_FOOD_OVEN => self.interact_with_food_oven(player_id, pos),
            _ => Err("Not an interactive kinetic block".into()),
        }
    }

    /// Returns `true` if the chunk containing `(wx, wz)` is currently loaded in `self.chunks`.
    #[inline]
    pub fn is_chunk_loaded_at(&self, wx: i32, wz: i32) -> bool {
        let (cx, cz, _, _) = world_to_chunk_coord(wx, wz);
        self.chunks.contains_key(&(cx, cz))
    }

    /// Returns `true` if `(wx, wy, wz)` has unobstructed access to the sky (no solid roof above).
    #[inline]
    pub fn has_sky_access(&self, wx: i32, wy: i32, wz: i32) -> bool {
        let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
        match self.chunks.get(&(cx, cz)) {
            Some(chunk) => !chunk.has_roof_above(lx, wy, lz),
            None => true,
        }
    }

    /// Checks whether a player can safely stand at `(wx, foot_y, wz)` (solid non-foliage floor,
    /// 2-block air clearance, and no player AABB collision).
    pub fn is_stand_spot_safe(&self, wx: i32, foot_y: i32, wz: i32) -> bool {
        if foot_y <= 1 || foot_y + 2 >= CHUNK_SIZE_Y as i32 {
            return false;
        }
        let floor = self.get_block(wx, foot_y - 1, wz);
        if !is_block_collidable(floor)
            || is_water_block(floor)
            || matches!(floor, BLOCK_LEAF_FOLIAGE | BLOCK_TIMBER_LOG)
        {
            return false;
        }
        for dy in 0..2 {
            let b = self.get_block(wx, foot_y + dy, wz);
            if is_block_collidable(b) || is_water_block(b) {
                return false;
            }
        }
        let feet = [wx as f32 + 0.5, foot_y as f32 + 0.02, wz as f32 + 0.5];
        let probe =
            PlayerPhysicsState::from_eye_pos([feet[0], feet[1] + PLAYER_EYE_HEIGHT, feet[2]]);
        !probe.aabb_collides_at(feet, &|x, y, z| {
            is_block_collidable(self.get_block(x, y, z))
        })
    }

    /// Searches outward in concentric square rings (`r = 0..=16`) around `(target_wx, target_wz)`
    /// for a safe standing position and returns the player's eye position `[x, y, z]`.
    pub fn find_safe_stand_pos(&self, target_wx: i32, target_wz: i32) -> [f32; 3] {
        let biomes = if self.pack_biomes.is_empty() {
            builtin_biomes()
        } else {
            &self.pack_biomes
        };

        for r in 0..=16_i32 {
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dz.abs()) != r {
                        continue;
                    }
                    let wx = target_wx + dx;
                    let wz = target_wz + dz;
                    let (pred_y, pred_mat) = sample_surface_column_with_biomes_and_ceiling(
                        self.world_seed,
                        self.world_ceiling,
                        wx,
                        wz,
                        biomes,
                    );

                    if self.is_chunk_loaded_at(wx, wz) {
                        let y_hi = (pred_y + 32).min((CHUNK_SIZE_Y as i32) - 4);
                        let y_lo = (pred_y - 24).max(2);
                        let mut best_foot_y: Option<i32> = None;
                        let mut best_dist = i32::MAX;
                        for foot_y in y_lo..=y_hi {
                            if self.is_stand_spot_safe(wx, foot_y, wz) {
                                let d = (foot_y - (pred_y + 1)).abs();
                                if d < best_dist {
                                    best_dist = d;
                                    best_foot_y = Some(foot_y);
                                }
                            }
                        }
                        if let Some(foot_y) = best_foot_y {
                            return [
                                wx as f32 + 0.5,
                                foot_y as f32 + 0.02 + PLAYER_EYE_HEIGHT,
                                wz as f32 + 0.5,
                            ];
                        }
                    } else if pred_y >= self.sea_level()
                        && !is_water_block(pred_mat)
                        && !is_cave_air_with_ceiling(
                            self.world_seed,
                            self.world_ceiling,
                            wx,
                            pred_y,
                            wz,
                            pred_y,
                        )
                        && !is_cave_air_with_ceiling(
                            self.world_seed,
                            self.world_ceiling,
                            wx,
                            pred_y - 1,
                            wz,
                            pred_y,
                        )
                        && !(wx.abs() <= 1 && wz.abs() <= 1)
                    {
                        return [
                            wx as f32 + 0.5,
                            (pred_y + 1) as f32 + 0.02 + PLAYER_EYE_HEIGHT,
                            wz as f32 + 0.5,
                        ];
                    }
                }
            }
        }

        let pred_y = sample_surface_height_with_biome_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            target_wx,
            target_wz,
            sample_biome_at(self.world_seed, target_wx, target_wz, biomes),
        );
        let sea = self.sea_level();
        if self.is_chunk_loaded_at(target_wx, target_wz) {
            for foot_y in (pred_y.max(sea) + 1)..(CHUNK_SIZE_Y as i32 - 4) {
                let clear = (0..3).all(|dy| {
                    !is_block_collidable(self.get_block(target_wx, foot_y + dy, target_wz))
                });
                if clear {
                    return [
                        target_wx as f32 + 0.5,
                        foot_y as f32 + 0.02 + PLAYER_EYE_HEIGHT,
                        target_wz as f32 + 0.5,
                    ];
                }
            }
        }
        [
            target_wx as f32 + 0.5,
            (pred_y.max(sea) + 1) as f32 + 0.02 + PLAYER_EYE_HEIGHT,
            target_wz as f32 + 0.5,
        ]
    }

    /// Resolves a safe teleport eye position at `(target_wx, target_wz)`, honoring `target_foot_y`
    /// if provided and unobstructed, or otherwise snapping to the surface/top solid column.
    pub fn safe_teleport_eye_pos(
        &self,
        target_wx: i32,
        target_foot_y: Option<i32>,
        target_wz: i32,
    ) -> [f32; 3] {
        let clamped_x = target_wx as f32 + 0.5;
        let clamped_z = target_wz as f32 + 0.5;
        if let Some(foot_y) = target_foot_y {
            let fy = foot_y.clamp(2, (CHUNK_SIZE_Y as i32) - 4);
            if !self.is_chunk_loaded_at(target_wx, target_wz)
                || (!is_block_collidable(self.get_block(target_wx, fy, target_wz))
                    && !is_block_collidable(self.get_block(target_wx, fy + 1, target_wz)))
            {
                return [clamped_x, fy as f32 + 0.02 + PLAYER_EYE_HEIGHT, clamped_z];
            }
        }
        let sea = self.sea_level();
        if self.is_chunk_loaded_at(target_wx, target_wz) {
            let (cx, cz, lx, lz) = world_to_chunk_coord(target_wx, target_wz);
            if let Some(chunk) = self.chunks.get(&(cx, cz)) {
                let top_y = chunk
                    .top_solid_or_water_column(lx, lz)
                    .map(|(y, _)| y)
                    .unwrap_or(sea);
                for fy in (top_y.max(2))..((CHUNK_SIZE_Y as i32) - 3) {
                    if !is_block_collidable(self.get_block(target_wx, fy, target_wz))
                        && !is_block_collidable(self.get_block(target_wx, fy + 1, target_wz))
                    {
                        return [clamped_x, fy as f32 + 0.02 + PLAYER_EYE_HEIGHT, clamped_z];
                    }
                }
            }
        }
        let biomes = if self.pack_biomes.is_empty() {
            builtin_biomes()
        } else {
            &self.pack_biomes
        };
        let (pred_y, _) = sample_surface_column_with_biomes_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            target_wx,
            target_wz,
            biomes,
        );
        let fy = (pred_y.max(sea) + 1).clamp(2, (CHUNK_SIZE_Y as i32) - 4);
        [clamped_x, fy as f32 + 0.02 + PLAYER_EYE_HEIGHT, clamped_z]
    }

    /// Searches loaded chunks around `(target_wx, target_wz)` for an underground cave stand spot
    /// (below surface height with a solid roof 3..=16 blocks overhead), falling back to surface spawn.
    pub fn find_safe_cave_pos(&self, target_wx: i32, target_wz: i32) -> [f32; 3] {
        let biomes = if self.pack_biomes.is_empty() {
            builtin_biomes()
        } else {
            &self.pack_biomes
        };
        for r in 0..=16_i32 {
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dz.abs()) != r {
                        continue;
                    }
                    let wx = target_wx + dx;
                    let wz = target_wz + dz;
                    if !self.is_chunk_loaded_at(wx, wz) {
                        continue;
                    }
                    let surf_y = sample_surface_height_with_biome_and_ceiling(
                        self.world_seed,
                        self.world_ceiling,
                        wx,
                        wz,
                        sample_biome_at(self.world_seed, wx, wz, biomes),
                    );
                    let y_hi = (surf_y - 1).max(6);
                    let y_lo = (surf_y - 52).max(6);
                    for foot_y in (y_lo..=y_hi).rev() {
                        if !self.is_stand_spot_safe(wx, foot_y, wz) {
                            continue;
                        }
                        let has_roof = (3..=16)
                            .any(|dy| is_block_collidable(self.get_block(wx, foot_y + dy, wz)));
                        if has_roof {
                            return [
                                wx as f32 + 0.5,
                                foot_y as f32 + 0.02 + PLAYER_EYE_HEIGHT,
                                wz as f32 + 0.5,
                            ];
                        }
                    }
                }
            }
        }
        self.find_safe_stand_pos(target_wx, target_wz)
    }

    /// If `feet` currently collides with solid blocks in a loaded chunk, searches nearby vertical
    /// and horizontal offsets for the closest safe stand spot and returns its eye position.
    pub fn find_unstuck_eye_pos(&self, feet: [f32; 3]) -> Option<[f32; 3]> {
        let wx = feet[0].floor() as i32;
        let wz = feet[2].floor() as i32;
        if !self.is_chunk_loaded_at(wx, wz) {
            return None;
        }
        let probe =
            PlayerPhysicsState::from_eye_pos([feet[0], feet[1] + PLAYER_EYE_HEIGHT, feet[2]]);
        if !probe.aabb_collides_at(feet, &|x, y, z| {
            is_block_collidable(self.get_block(x, y, z))
        }) {
            return None;
        }

        let cur_fy = feet[1].floor() as i32;
        let lo = (cur_fy - 4).max(2);
        let hi = (cur_fy + 24).min((CHUNK_SIZE_Y as i32) - 4);
        let mut best: Option<(i32, i32)> = None;
        for fy in lo..=hi {
            if self.is_stand_spot_safe(wx, fy, wz) {
                let dist = (fy - cur_fy).abs();
                if best.map(|(bd, _)| dist < bd).unwrap_or(true) {
                    best = Some((dist, fy));
                }
            }
        }
        if let Some((_, fy)) = best {
            return Some([
                wx as f32 + 0.5,
                fy as f32 + 0.02 + PLAYER_EYE_HEIGHT,
                wz as f32 + 0.5,
            ]);
        }

        // Check nearby loaded blocks in the cave/immediate area before scanning surface noise columns.
        let local_lo = (cur_fy - 4).max(2);
        let local_hi = (cur_fy + 8).min((CHUNK_SIZE_Y as i32) - 3);
        let mut local_best: Option<(i32, i32, i32, i32)> = None;
        for r in 1..=3_i32 {
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs().max(dz.abs()) != r {
                        continue;
                    }
                    let nx = wx + dx;
                    let nz = wz + dz;
                    if !self.is_chunk_loaded_at(nx, nz) {
                        continue;
                    }
                    for fy in local_lo..=local_hi {
                        if self.is_stand_spot_safe(nx, fy, nz) {
                            let score = dx * dx + dz * dz + (fy - cur_fy).pow(2) * 2;
                            if local_best.map(|(bs, _, _, _)| score < bs).unwrap_or(true) {
                                local_best = Some((score, nx, fy, nz));
                            }
                        }
                    }
                }
            }
            if let Some((_, nx, fy, nz)) = local_best {
                return Some([
                    nx as f32 + 0.5,
                    fy as f32 + 0.02 + PLAYER_EYE_HEIGHT,
                    nz as f32 + 0.5,
                ]);
            }
        }

        Some(self.find_safe_stand_pos(wx, wz))
    }

    /// Returns the default world spawn eye position near `(0, -10)`.
    pub fn spawn_pos(&self) -> [f32; 3] {
        self.find_safe_stand_pos(0, -10)
    }

    /// Populates the starter outpost around `(0, 0)` with an active force-field dome, steam boiler,
    /// kinetic dynamo, lightning rod, starter sun-wheat crop plots, and initial wild Kin.
    pub fn seed_starter_outpost_entities(&mut self) {
        let outpost_y =
            sample_surface_height_with_ceiling(self.world_seed, self.world_ceiling, 0, 0);
        if self.force_fields.is_empty() {
            let fpos = BlockPos {
                x: 0,
                y: outpost_y + 1,
                z: 0,
            };
            let mut dome = ForceFieldEmitter::new("starter_aether_dome", fpos, 24.0);
            dome.active = true;
            self.force_fields.push(dome);
            self.set_block(fpos.x, fpos.y, fpos.z, BLOCK_FORCE_FIELD_EMITTER);
        }
        if self.boilers.is_empty() {
            let bpos = BlockPos {
                x: -2,
                y: outpost_y + 1,
                z: 2,
            };
            let mut boiler = SteamBoiler::new("starter_boiler", bpos);
            boiler.base_rpm = 128.0;
            self.boilers.push(boiler);
            self.set_block(bpos.x, bpos.y, bpos.z, BLOCK_STEAM_BOILER);
        }
        if self.dynamos.is_empty() {
            let (def_id, ku_per_rpm, watts) = if let Some(d) = self.pack_dynamos.first() {
                (d.id.clone(), d.ku_per_rpm, d.watts_per_rpm)
            } else {
                ("aetherwork:brass_steam_dynamo".into(), 4.0, 12.5)
            };
            let dpos = BlockPos {
                x: -2,
                y: outpost_y + 1,
                z: 1,
            };
            let mut starter_dyn =
                KineticDynamo::new("starter_dynamo", dpos, def_id, 128.0, ku_per_rpm, watts);
            starter_dyn.max_watts = 1_600.0;
            self.dynamos.push(starter_dyn);
            self.set_block(dpos.x, dpos.y, dpos.z, BLOCK_KINETIC_DYNAMO);
        }
        self.rebuild_machine_index();
        if self.lightning_rod_positions.is_empty() {
            let rpos = BlockPos {
                x: 4,
                y: outpost_y + 3,
                z: 4,
            };
            self.set_block(rpos.x, rpos.y, rpos.z, BLOCK_LIGHTNING_ROD);
        }
        if self.healing_crystals.is_empty() {
            self.set_block(-3, outpost_y + 1, -2, BLOCK_HEALING_CRYSTAL);
        }
        if self.crop_plots.is_empty() {
            for wz in [-2, 0, 2] {
                for wx in [6, 7, 9, 10] {
                    let id = format!("starter_crop_{wx}_{wz}");
                    let pos = BlockPos {
                        x: wx,
                        y: outpost_y + 1,
                        z: wz,
                    };
                    if self
                        .spawn_pack_crop_plot(id.clone(), pos, "aetherwork:sun_wheat")
                        .is_none()
                    {
                        self.crop_plots.push(CropPlot {
                            id,
                            pos,
                            crop_id: "aetherwork:sun_wheat".into(),
                            stage: 1,
                            max_stage: 4,
                            ticks_in_stage: 0,
                            growth_ticks_per_stage: 60,
                            hydrated: true,
                            hydrated_speed_multiplier: 1.75,
                            cached_biome_idx: None,
                        });
                    } else if let Some(last) = self.crop_plots.last_mut() {
                        last.hydrated = true;
                    }
                }
            }
        }
        if self.wild_kin.is_empty() {
            for _ in 0..9 {
                self.spawn_wild_kin();
            }
        }
    }

    /// Returns `true` for tree logs, leaves, cactus, and bamboo blocks that Kin should not treat as terrain ground.
    fn is_foliage_or_trunk_block(b: u16) -> bool {
        matches!(
            b,
            BLOCK_TIMBER_LOG
                | BLOCK_LEAF_FOLIAGE
                | BLOCK_CACTUS
                | BLOCK_BAMBOO
                | BLOCK_CHERRY_LEAVES
                | BLOCK_REDWOOD_LOG
                | BLOCK_PINE_LEAVES
                | BLOCK_MAPLE_LEAVES
        )
    }

    /// Resolves the surface ground Y and whether the column is water (`(y, is_water)`) for Kin spawning.
    fn find_kin_ground_y_with_biomes(
        &self,
        wx: i32,
        wz: i32,
        biomes: &[BiomeDefPack],
    ) -> (i32, bool) {
        let sea = self.sea_level();
        let (col_y, col_mat) = sample_surface_column_with_biomes_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            wx,
            wz,
            biomes,
        );
        let pred_water = is_water_block(col_mat) || col_y < sea;

        if self.is_chunk_loaded_at(wx, wz) {
            let y_hi = (col_y + 28).min((CHUNK_SIZE_Y as i32) - 3);
            let y_lo = (col_y - 24).max(2);
            for y in (y_lo..=y_hi).rev() {
                let b = self.get_block(wx, y, wz);
                if is_block_collidable(b)
                    && b != BLOCK_MAGMA_CRUST
                    && !Self::is_foliage_or_trunk_block(b)
                {
                    let above1 = self.get_block(wx, y + 1, wz);
                    let above2 = self.get_block(wx, y + 2, wz);
                    if !is_block_collidable(above1)
                        && !is_fluid_block(above1)
                        && !is_block_collidable(above2)
                    {
                        return (y + 1, false);
                    }
                }
                if is_water_block(b) {
                    let above1 = self.get_block(wx, y + 1, wz);
                    if !is_block_collidable(above1) && !is_fluid_block(above1) {
                        return (y + 1, true);
                    }
                }
            }
        }

        if pred_water {
            (col_y.max(sea) + 1, true)
        } else {
            (col_y + 1, false)
        }
    }

    /// Finds the vertical water span `(bed_y, surface_y)` at `(wx, wz)` for aquatic Kin, or `None` if dry.
    pub fn find_kin_water_column_with_biomes(
        &self,
        wx: i32,
        wz: i32,
        biomes: &[BiomeDefPack],
    ) -> Option<(i32, i32)> {
        let sea = self.sea_level();
        let (surf_h, surf_b, bed_h, _) = sample_surface_and_bed_with_biomes_and_rivers_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            wx,
            wz,
            biomes,
            &[],
        );

        if self.is_chunk_loaded_at(wx, wz) {
            let y_hi = (surf_h.max(sea) + 24).min((CHUNK_SIZE_Y as i32) - 3);
            let y_lo = (bed_h.min(sea) - 80).max(2);
            let mut water_surface: Option<i32> = None;
            for y in (y_lo..=y_hi).rev() {
                let b = self.get_block(wx, y, wz);
                if water_surface.is_none() {
                    if is_water_block(b) {
                        let above1 = self.get_block(wx, y + 1, wz);
                        if !is_block_collidable(above1) && !is_water_block(above1) {
                            water_surface = Some(y);
                        }
                    } else if is_block_collidable(b) && !Self::is_foliage_or_trunk_block(b) {
                        return None;
                    }
                } else if !is_water_block(b) {
                    if let Some(sy) = water_surface {
                        return Some(((y + 1).min(sy), sy));
                    }
                }
            }
            if let Some(sy) = water_surface {
                return Some((y_lo.min(sy), sy));
            }
            return None;
        }

        if is_water_block(surf_b) || bed_h < sea {
            let sy = surf_h.max(sea);
            Some(((bed_h + 1).max(2).min(sy), sy))
        } else {
            None
        }
    }

    /// Finds an elevated perch/roost Y (including tree canopies) at `(wx, wz)` for avian/gliding Kin.
    pub fn find_kin_roost_y_with_biomes(&self, wx: i32, wz: i32, biomes: &[BiomeDefPack]) -> i32 {
        let (col_y, col_mat) = sample_surface_column_with_biomes_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            wx,
            wz,
            biomes,
        );
        if self.is_chunk_loaded_at(wx, wz) && !is_water_block(col_mat) {
            let y_hi = (col_y + 28).min((CHUNK_SIZE_Y as i32) - 3);
            let y_lo = (col_y - 16).max(2);
            for y in (y_lo..=y_hi).rev() {
                let b = self.get_block(wx, y, wz);
                if is_block_collidable(b) || Self::is_foliage_or_trunk_block(b) {
                    let above1 = self.get_block(wx, y + 1, wz);
                    let above2 = self.get_block(wx, y + 2, wz);
                    if !is_block_collidable(above1)
                        && !Self::is_foliage_or_trunk_block(above1)
                        && !is_water_block(above1)
                        && !is_block_collidable(above2)
                    {
                        return y + 1;
                    }
                }
            }
        }
        self.find_kin_ground_y_with_biomes(wx, wz, biomes).0
    }

    /// Returns `true` if `(wx, wy, wz)` is inside a loaded chunk, lacks sky access, and is at least 4 blocks below the surface.
    #[inline]
    fn is_subterranean_cave_at(&self, wx: i32, wy: i32, wz: i32, biomes: &[BiomeDefPack]) -> bool {
        if !self.is_chunk_loaded_at(wx, wz) || self.has_sky_access(wx, wy, wz) {
            return false;
        }
        let (col_y, _) = sample_surface_column_with_biomes_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            wx,
            wz,
            biomes,
        );
        wy <= col_y - 4
    }

    /// Scans upward from `floor_y + 2` to find the nearest solid cave ceiling block Y.
    fn find_kin_cave_ceiling_y(&self, wx: i32, floor_y: i32, wz: i32) -> i32 {
        let y_hi = (floor_y + 30).min((CHUNK_SIZE_Y as i32) - 2);
        for y in (floor_y + 2)..=y_hi {
            if is_block_collidable(self.get_block(wx, y, wz)) {
                return y;
            }
        }
        (floor_y + 18).min((CHUNK_SIZE_Y as i32) - 2)
    }

    /// Searches a loaded subterranean column near `ref_y` for a dry walkable/flyable cave floor.
    /// Returns `Some((spawn_floor_y, cave_ceiling_y, is_water))`.
    fn find_kin_cave_floor_near_y(
        &self,
        wx: i32,
        ref_y: i32,
        wz: i32,
        y_radius: i32,
        biomes: &[BiomeDefPack],
    ) -> Option<(i32, i32, bool)> {
        if !self.is_chunk_loaded_at(wx, wz) {
            return None;
        }
        let (col_y, _) = sample_surface_column_with_biomes_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            wx,
            wz,
            biomes,
        );
        let max_floor_y = (col_y - 4).min((CHUNK_SIZE_Y as i32) - 4);
        if max_floor_y < 2 {
            return None;
        }
        let center_y = ref_y.clamp(2, max_floor_y);
        for step in 0..=y_radius {
            let dirs: &[i32] = if step == 0 { &[0] } else { &[step, -step] };
            for &dy in dirs {
                let fy = center_y + dy;
                if fy < 2 || fy > max_floor_y {
                    continue;
                }
                let floor_b = self.get_block(wx, fy, wz);
                if !is_block_collidable(floor_b)
                    || Self::is_foliage_or_trunk_block(floor_b)
                    || floor_b == BLOCK_MAGMA_CRUST
                {
                    continue;
                }
                let above1 = self.get_block(wx, fy + 1, wz);
                let above2 = self.get_block(wx, fy + 2, wz);
                if !is_block_collidable(above1)
                    && !is_fluid_block(above1)
                    && !is_block_collidable(above2)
                    && !is_fluid_block(above2)
                    && !self.has_sky_access(wx, fy + 1, wz)
                {
                    let ceil_y = self
                        .find_kin_cave_ceiling_y(wx, fy + 1, wz)
                        .min(col_y.max(fy + 3));
                    return Some((fy + 1, ceil_y, false));
                }
            }
        }
        None
    }

    /// Returns `(in_lava, on_magma)` for an entity standing with its feet at `pos`.
    fn is_pos_in_lava_hazard(&self, pos: [f32; 3]) -> (bool, bool) {
        if self.chunks.is_empty() {
            return (false, false);
        }
        let fx = pos[0].floor() as i32;
        let fy = (pos[1] + 0.08).floor() as i32;
        let fy_hi = (pos[1] + 0.85).floor() as i32;
        let fy_lo = (pos[1] - 0.18).floor() as i32;
        let fz = pos[2].floor() as i32;
        let feet_b = self.get_block(fx, fy, fz);
        let body_b = self.get_block(fx, fy_hi, fz);
        let below_b = self.get_block(fx, fy_lo, fz);
        let in_lava = is_lava_block(feet_b) || is_lava_block(body_b) || is_lava_block(below_b);
        let on_magma = !in_lava && below_b == BLOCK_MAGMA_CRUST;
        (in_lava, on_magma)
    }

    /// Returns `true` if `(wx, wy, wz)` is within `radius` blocks of lava or magma crust,
    /// or inside/near an active volcano crater/cone.
    fn is_near_lava_at(&self, wx: i32, wy: i32, wz: i32, radius: i32) -> bool {
        let r = radius.clamp(1, 6);
        let x0 = wx - r;
        let x1 = wx + r;
        let z0 = wz - r;
        let z1 = wz + r;
        let y_lo = (wy - 2).max(1);
        let y_hi = (wy + 2).min((CHUNK_SIZE_Y as i32) - 2);
        let sy_lo = y_lo.div_euclid(SECTION_SIZE_Y as i32);
        let sy_hi = y_hi.div_euclid(SECTION_SIZE_Y as i32);
        let cx0 = x0.div_euclid(CHUNK_SIZE_X as i32);
        let cx1 = x1.div_euclid(CHUNK_SIZE_X as i32);
        let cz0 = z0.div_euclid(CHUNK_SIZE_Z as i32);
        let cz1 = z1.div_euclid(CHUNK_SIZE_Z as i32);
        for cz in cz0..=cz1 {
            let base_wz = cz * (CHUNK_SIZE_Z as i32);
            let lz0 = (z0.max(base_wz) - base_wz) as usize;
            let lz1 = (z1.min(base_wz + (CHUNK_SIZE_Z as i32) - 1) - base_wz) as usize;
            for cx in cx0..=cx1 {
                let Some(chunk) = self.chunks.get(&(cx, cz)) else {
                    continue;
                };
                let base_wx = cx * (CHUNK_SIZE_X as i32);
                let lx0 = (x0.max(base_wx) - base_wx) as usize;
                let lx1 = (x1.min(base_wx + (CHUNK_SIZE_X as i32) - 1) - base_wx) as usize;
                for sy in sy_lo..=sy_hi {
                    let Some(sec) = chunk.section(sy) else {
                        continue;
                    };
                    match sec {
                        ChunkSection::Uniform(b) => {
                            if is_lava_block(*b) || *b == BLOCK_MAGMA_CRUST {
                                return true;
                            }
                        }
                        ChunkSection::Dense(dense) => {
                            let sec_y0 = sy * (SECTION_SIZE_Y as i32);
                            let ly0 = (y_lo.max(sec_y0) - sec_y0) as usize;
                            let ly1 =
                                (y_hi.min(sec_y0 + (SECTION_SIZE_Y as i32) - 1) - sec_y0) as usize;
                            for ly in ly0..=ly1 {
                                let y_off = ly << 8;
                                for lz in lz0..=lz1 {
                                    let row = y_off | (lz << 4);
                                    for lx in lx0..=lx1 {
                                        let b = dense[row | lx];
                                        if is_lava_block(b) || b == BLOCK_MAGMA_CRUST {
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some((_, _, site)) = chunk_volcano_site(
            self.world_seed,
            self.world_ceiling,
            wx.div_euclid(16),
            wz.div_euclid(16),
        ) {
            if site.active {
                let dx = (wx - site.center_x) as i64;
                let dz = (wz - site.center_z) as i64;
                let cone_r = (site.crater_radius + 10).max(16) as i64;
                if dx * dx + dz * dz <= cone_r * cone_r && (wy - site.caldera_lava_y).abs() <= 14 {
                    return true;
                }
            }
        }
        false
    }

    /// Finds the nearest safe non-lava target position around `pos` for a panicking Kin.
    fn find_lava_escape_target(
        &self,
        pos: [f32; 3],
        can_fly: bool,
        can_swim: bool,
        _biomes: &[BiomeDefPack],
    ) -> Option<[f32; 3]> {
        let cx = pos[0].floor() as i32;
        let cy = pos[1].floor() as i32;
        let cz = pos[2].floor() as i32;
        if can_fly {
            for r in 1..=6 {
                for (ox, oz) in [
                    (r, 0),
                    (-r, 0),
                    (0, r),
                    (0, -r),
                    (r, r),
                    (-r, r),
                    (r, -r),
                    (-r, -r),
                ] {
                    let tx = cx + ox;
                    let tz = cz + oz;
                    if !self.is_chunk_loaded_at(tx, tz) {
                        continue;
                    }
                    let b_low = self.get_block(tx, cy, tz);
                    if is_lava_block(b_low) {
                        continue;
                    }
                    for dy in [1, 2, 3] {
                        let ty = (cy + dy).min((CHUNK_SIZE_Y as i32) - 3);
                        let b = self.get_block(tx, ty, tz);
                        let b_above = self.get_block(tx, ty + 1, tz);
                        if !is_lava_block(b)
                            && !is_block_collidable(b)
                            && !is_block_collidable(b_above)
                        {
                            return Some([tx as f32 + 0.5, ty as f32, tz as f32 + 0.5]);
                        }
                    }
                }
            }
            let up_y = (cy + 3).min((CHUNK_SIZE_Y as i32) - 3);
            if !is_block_collidable(self.get_block(cx, up_y, cz))
                && !is_block_collidable(self.get_block(cx, up_y + 1, cz))
            {
                return Some([pos[0], up_y as f32, pos[2]]);
            }
            return None;
        }
        let dirs: &[(i32, i32)] = &[
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ];
        for r in 1..=7 {
            for &(dx, dz) in dirs {
                let tx = cx + dx * r;
                let tz = cz + dz * r;
                if !self.is_chunk_loaded_at(tx, tz) {
                    continue;
                }
                for dy in [0, 1, 2, -1, 3, -2] {
                    let ty = cy + dy;
                    if ty < 2 || ty >= (CHUNK_SIZE_Y as i32) - 2 {
                        continue;
                    }
                    let floor_b = self.get_block(tx, ty - 1, tz);
                    let body1 = self.get_block(tx, ty, tz);
                    let body2 = self.get_block(tx, ty + 1, tz);
                    let floor_ok = (is_block_collidable(floor_b) && floor_b != BLOCK_MAGMA_CRUST)
                        || (can_swim && is_water_block(floor_b));
                    let space_ok = !is_block_collidable(body1)
                        && !is_lava_block(body1)
                        && !is_block_collidable(body2)
                        && !is_lava_block(body2)
                        && !is_lava_block(floor_b);
                    if floor_ok && space_ok {
                        return Some([tx as f32 + 0.5, ty as f32, tz as f32 + 0.5]);
                    }
                }
            }
        }
        None
    }

    /// Resolves local terrain ground for a Kin without snapping subterranean Kin up onto the surface roof.
    fn find_kin_local_ground_y(
        &self,
        wx: i32,
        cur_y: f32,
        wz: i32,
        biomes: &[BiomeDefPack],
    ) -> Option<(i32, bool)> {
        if self.is_chunk_loaded_at(wx, wz) {
            let (col_y, _) = sample_surface_column_with_biomes_and_ceiling(
                self.world_seed,
                self.world_ceiling,
                wx,
                wz,
                biomes,
            );
            let cy_i = cur_y.floor() as i32;
            if cy_i > col_y + 10 {
                // Local probe for elevated sky islands so island Kin do not snap down to the ground.
                let y_lo = (cy_i - 6).max(2);
                let y_hi = (cy_i + 6).min((CHUNK_SIZE_Y as i32) - 3);
                for y in (y_lo..=y_hi).rev() {
                    let b = self.get_block(wx, y, wz);
                    if is_block_collidable(b)
                        && b != BLOCK_MAGMA_CRUST
                        && !Self::is_foliage_or_trunk_block(b)
                    {
                        let above1 = self.get_block(wx, y + 1, wz);
                        let above2 = self.get_block(wx, y + 2, wz);
                        if !is_block_collidable(above1)
                            && !is_fluid_block(above1)
                            && !is_block_collidable(above2)
                        {
                            return Some((y + 1, false));
                        }
                    }
                    if is_water_block(b) {
                        let above1 = self.get_block(wx, y + 1, wz);
                        if !is_block_collidable(above1) && !is_fluid_block(above1) {
                            return Some((y + 1, true));
                        }
                    }
                }
                return None;
            }
            if cy_i < col_y - 3 {
                if !self.has_sky_access(wx, cy_i + 1, wz) {
                    return self
                        .find_kin_cave_floor_near_y(wx, cy_i, wz, 3, biomes)
                        .map(|(fy, _ceil, is_w)| (fy, is_w));
                }
                let (gy, is_w) = self.find_kin_ground_y_with_biomes(wx, wz, biomes);
                return ((gy - cy_i).abs() <= 4).then_some((gy, is_w));
            }
        }
        Some(self.find_kin_ground_y_with_biomes(wx, wz, biomes))
    }

    /// Samples the highest walkable ground Y across a Kin's horizontal footprint (`±r` around
    /// `(nx, nz)`) using exact voxel `.floor()` coordinates so Kin never clip into adjacent
    /// slope/step blocks or walk straight up sheer cliffs.
    pub fn find_kin_footprint_ground_y(
        &self,
        nx: f32,
        cur_y: f32,
        nz: f32,
        size_scale: f32,
        biomes: &[BiomeDefPack],
    ) -> Option<(i32, bool)> {
        let r = (0.26 * size_scale).clamp(0.18, 0.42);
        let cwx = nx.floor() as i32;
        let cwz = nz.floor() as i32;
        let (center_gy, center_water) = self.find_kin_local_ground_y(cwx, cur_y, cwz, biomes)?;
        let cur_yi = cur_y.floor() as i32;
        if center_gy > cur_yi + 2 {
            return None;
        }
        let mut best_gy = center_gy;
        let mut any_water = center_water;
        let corners = [
            ((nx - r).floor() as i32, (nz - r).floor() as i32),
            ((nx + r).floor() as i32, (nz - r).floor() as i32),
            ((nx - r).floor() as i32, (nz + r).floor() as i32),
            ((nx + r).floor() as i32, (nz + r).floor() as i32),
        ];
        for (i, &(wx, wz)) in corners.iter().enumerate() {
            if (wx == cwx && wz == cwz) || corners[..i].iter().any(|&(px, pz)| px == wx && pz == wz)
            {
                continue;
            }
            if let Some((gy, is_w)) = self.find_kin_local_ground_y(wx, cur_y, wz, biomes) {
                if gy > cur_yi + 2 {
                    // Sheer wall blocking this corner of the Kin's body
                    return None;
                }
                if gy > best_gy {
                    best_gy = gy;
                    any_water = is_w;
                }
            }
        }
        Some((best_gy, any_water))
    }

    /// Built-in fallback metadata `(name, element, base_hp, archetype, aggression)` when no pack defines `species_id`.
    fn kin_metadata_fallback(
        species_id: &str,
        climate: BiomeClimate,
    ) -> (&'static str, &'static str, u32, KinBodyArchetype, f32) {
        match species_id {
            "aetherwork:aegis_moth" => (
                "Aegis Moth",
                "Aether",
                68,
                KinBodyArchetype::Insectoid,
                0.15,
            ),
            "aetherwork:volt_hare" => ("Volt Hare", "Volt", 58, KinBodyArchetype::Rabbit, 0.25),
            "aetherwork:cinderkit" => ("Cinderkit", "Ember", 62, KinBodyArchetype::Feline, 0.30),
            "aetherwork:mossling" => ("Mossling", "Flora", 74, KinBodyArchetype::Flora, 0.10),
            "aetherwork:tide_otter" => ("Tide Otter", "Tide", 70, KinBodyArchetype::Aquatic, 0.15),
            "aetherwork:galefin" => ("Galefin", "Aether", 82, KinBodyArchetype::Aquatic, 0.40),
            "aetherwork:dune_scorp" => (
                "Dune Scorp",
                "Ember",
                76,
                KinBodyArchetype::Crustacean,
                0.78,
            ),
            "aetherwork:canopy_dart" => ("Canopy Dart", "Flora", 64, KinBodyArchetype::Avian, 0.20),
            "aetherwork:rime_fox" => ("Rime Fox", "Frost", 72, KinBodyArchetype::Canine, 0.35),
            "aetherwork:zephyr_owl" => ("Zephyr Owl", "Gale", 68, KinBodyArchetype::Avian, 0.25),
            _ => match climate {
                BiomeClimate::Desert => (
                    "Dune Scorp",
                    "Ember",
                    76,
                    KinBodyArchetype::Crustacean,
                    0.78,
                ),
                BiomeClimate::Snowy => ("Rime Fox", "Frost", 72, KinBodyArchetype::Canine, 0.35),
                BiomeClimate::Tropical => {
                    ("Canopy Dart", "Flora", 64, KinBodyArchetype::Avian, 0.20)
                }
                BiomeClimate::Coastal => {
                    ("Tide Otter", "Tide", 70, KinBodyArchetype::Aquatic, 0.15)
                }
                BiomeClimate::Temperate => {
                    ("Volt Hare", "Volt", 58, KinBodyArchetype::Rabbit, 0.25)
                }
            },
        }
    }

    /// Extracts a normalized spawn tuple from a loaded `KinDef`.
    fn spawn_spec_from_def(
        def: &KinDef,
    ) -> (
        String,
        String,
        String,
        Option<String>,
        u16,
        KinRarity,
        f32,
        KinBodyArchetype,
        f32,
        u32,
        u32,
    ) {
        (
            def.id.clone(),
            def.name.clone(),
            def.elements
                .first()
                .cloned()
                .unwrap_or_else(|| "Aether".into()),
            def.elements.get(1).cloned(),
            def.dex_number,
            def.rarity,
            def.aggression_tendency.clamp(0.0, 1.0),
            def.body_archetype,
            def.size_scale.clamp(0.55, 2.2),
            def.base_hp,
            def.base_attack,
        )
    }

    /// Rolls initial wild Kin disposition (`Docile`, `Wary`, or `Aggressive`) from `aggression_tendency`.
    fn roll_kin_disposition(
        &mut self,
        aggression_tendency: f32,
        force_aggressive: bool,
    ) -> KinDisposition {
        if force_aggressive {
            return KinDisposition::Aggressive;
        }
        let ag = aggression_tendency.clamp(0.0, 1.0);
        let roll = (self.rng.next_u32() % 1000) as f32 / 1000.0;
        if ag >= 0.72 {
            if roll < 0.85 {
                KinDisposition::Aggressive
            } else {
                KinDisposition::Wary
            }
        } else if roll < ag {
            KinDisposition::Aggressive
        } else if roll < (ag * 1.85).clamp(0.15, 0.88) {
            KinDisposition::Wary
        } else {
            KinDisposition::Docile
        }
    }

    /// Returns `true` if `biome` has at least one native or preferred Kin species capable of swimming.
    fn biome_has_swimmer_native(&self, biome: &BiomeDefPack) -> bool {
        if biome.climate == BiomeClimate::Coastal {
            return true;
        }
        if self.pack_kin.is_empty() {
            return biome.native_kin.iter().any(|id| {
                let (_, elem, _, arch, _) = Self::kin_metadata_fallback(id, biome.climate);
                kin_can_swim(id, elem, arch)
            });
        }
        self.swimmer_native_biomes.contains(&biome.id)
    }

    /// Selects a weighted Kin species appropriate for `biome`, `is_water`, `water_depth`, and the current season.
    #[cfg_attr(not(test), allow(dead_code))]
    fn select_kin_for_biome(
        &mut self,
        biome: &BiomeDefPack,
        is_water: bool,
        water_depth: i32,
    ) -> (
        String,
        String,
        String,
        Option<String>,
        u16,
        KinRarity,
        f32,
        KinBodyArchetype,
        f32,
        u32,
        u32,
    ) {
        let eff_temp = effective_temperature_c(biome, self.calendar.current_season, self.weather);
        self.select_kin_for_habitat(biome, None, is_water, water_depth, eff_temp, false, false)
    }

    /// Selects a weighted Kin species respecting overworld biome, aquatic biome, effective
    /// temperature, current season, sky-isle altitude, and strict near-lava habitat filtering.
    #[allow(clippy::too_many_arguments)]
    fn select_kin_for_habitat(
        &mut self,
        biome: &BiomeDefPack,
        aquatic_biome: Option<AquaticBiome>,
        is_water: bool,
        water_depth: i32,
        effective_temp_c: f32,
        near_lava: bool,
        elevated_sky_isle: bool,
    ) -> (
        String,
        String,
        String,
        Option<String>,
        u16,
        KinRarity,
        f32,
        KinBodyArchetype,
        f32,
        u32,
        u32,
    ) {
        let season_str = self.calendar.current_season.as_str();

        if !self.pack_kin.is_empty() {
            let mut keys: Vec<String> = self.pack_kin.keys().cloned().collect();
            keys.sort();

            let mut weighted_candidates: Vec<(&KinDef, u32)> = Vec::new();
            if near_lava {
                // Hard-filter: only true lava-adapted Ember / volcanic Stone non-swimmer Kin near lava or craters.
                for key in &keys {
                    let def = &self.pack_kin[key];
                    if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                        continue;
                    }
                    let therm =
                        kin_thermal_season_affinity(def, effective_temp_c, season_str, false, true);
                    if therm == 0 {
                        continue;
                    }
                    let mut aff = therm;
                    if biome.native_kin.iter().any(|id| id == &def.id) {
                        aff += 3;
                    }
                    if def.preferred_biomes.iter().any(|b| b == &biome.id) {
                        aff += 3;
                    }
                    weighted_candidates.push((def, (def.rarity.spawn_weight() * aff).max(1)));
                }
            } else if is_water {
                let aq_id = aquatic_biome.map(AquaticBiome::id);
                for key in &keys {
                    let def = &self.pack_kin[key];
                    let elem = def.elements.first().map(|s| s.as_str()).unwrap_or("");
                    if !kin_can_spawn_in_water(&def.id, elem, def.body_archetype, water_depth) {
                        continue;
                    }
                    let therm =
                        kin_thermal_season_affinity(def, effective_temp_c, season_str, true, false);
                    if therm == 0 {
                        continue;
                    }
                    let matches_aq =
                        aq_id.is_some_and(|aid| def.preferred_biomes.iter().any(|b| b == aid));
                    let is_native = biome.native_kin.iter().any(|id| id == &def.id);
                    let is_pref = def.preferred_biomes.iter().any(|b| b == &biome.id);
                    if matches_aq || is_native || is_pref {
                        let mut aff = therm;
                        if matches_aq {
                            aff += 8;
                        }
                        if is_native {
                            aff += 4;
                        }
                        if is_pref {
                            aff += 3;
                        }
                        if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                            aff += 3;
                        }
                        weighted_candidates.push((def, (def.rarity.spawn_weight() * aff).max(1)));
                    }
                }
                if weighted_candidates.is_empty() {
                    // Fallback pool filtered by water body type & water temperature
                    let body_hint = aquatic_biome.map(AquaticBiome::body);
                    for key in &keys {
                        let def = &self.pack_kin[key];
                        let elem = def.elements.first().map(|s| s.as_str()).unwrap_or("");
                        if !kin_can_spawn_in_water(&def.id, elem, def.body_archetype, water_depth) {
                            continue;
                        }
                        let therm = kin_thermal_season_affinity(
                            def,
                            effective_temp_c,
                            season_str,
                            true,
                            false,
                        );
                        if therm == 0 {
                            continue;
                        }
                        let body_match = match body_hint {
                            Some(WaterBodyKind::Ocean) => matches!(
                                def.body_archetype,
                                KinBodyArchetype::Cetacean
                                    | KinBodyArchetype::Cephalopod
                                    | KinBodyArchetype::Jellyfish
                                    | KinBodyArchetype::Manta
                                    | KinBodyArchetype::Aquatic
                                    | KinBodyArchetype::Shellfish
                            ),
                            Some(WaterBodyKind::Sea) => {
                                kin_is_pure_swimmer(&def.id, def.body_archetype)
                                    || matches!(def.body_archetype, KinBodyArchetype::Turtle)
                            }
                            Some(WaterBodyKind::Lake | WaterBodyKind::River) => !matches!(
                                def.body_archetype,
                                KinBodyArchetype::Cetacean | KinBodyArchetype::Cephalopod
                            ),
                            None => true,
                        };
                        if body_match {
                            let boost = if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                                4
                            } else {
                                2
                            };
                            weighted_candidates
                                .push((def, (def.rarity.spawn_weight() * (therm + boost)).max(1)));
                        }
                    }
                }
            } else {
                // Dry land spawning: match biome natives + preferred_biomes gated by thermal & seasonal affinity
                for key in &keys {
                    let def = &self.pack_kin[key];
                    if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                        continue;
                    }
                    let therm = kin_thermal_season_affinity(
                        def,
                        effective_temp_c,
                        season_str,
                        false,
                        false,
                    );
                    if therm == 0 {
                        continue;
                    }
                    let is_native = biome.native_kin.iter().any(|id| id == &def.id);
                    let is_pref = def.preferred_biomes.iter().any(|b| b == &biome.id);
                    let sky_boost = if elevated_sky_isle
                        && (kin_can_fly(&def.id, def.body_archetype)
                            || def
                                .elements
                                .iter()
                                .any(|e| e.eq_ignore_ascii_case("Aether")))
                    {
                        5
                    } else {
                        0
                    };
                    if is_native || is_pref || sky_boost > 0 {
                        let mut aff = therm + sky_boost;
                        if is_native {
                            aff += 4;
                        }
                        if is_pref {
                            aff += 3;
                        }
                        weighted_candidates.push((def, (def.rarity.spawn_weight() * aff).max(1)));
                    }
                }

                if weighted_candidates.is_empty() {
                    let preferred_elements: &[&str] = if effective_temp_c <= 2.0 {
                        &["Frost", "Aether", "Gale", "Stone"]
                    } else if effective_temp_c >= 24.0 {
                        match biome.climate {
                            BiomeClimate::Tropical => &["Flora", "Gale", "Tide"],
                            _ => &["Ember", "Stone", "Volt"],
                        }
                    } else {
                        match biome.climate {
                            BiomeClimate::Coastal => &["Tide", "Gale", "Volt"],
                            BiomeClimate::Tropical => &["Flora", "Gale", "Tide"],
                            BiomeClimate::Snowy => &["Frost", "Aether", "Gale"],
                            BiomeClimate::Desert => &["Ember", "Stone", "Volt"],
                            BiomeClimate::Temperate => {
                                &["Flora", "Volt", "Aether", "Gale", "Beast"]
                            }
                        }
                    };
                    for key in &keys {
                        let def = &self.pack_kin[key];
                        if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                            continue;
                        }
                        let therm = kin_thermal_season_affinity(
                            def,
                            effective_temp_c,
                            season_str,
                            false,
                            false,
                        );
                        if therm == 0 {
                            continue;
                        }
                        if def
                            .elements
                            .iter()
                            .any(|e| preferred_elements.contains(&e.as_str()))
                        {
                            weighted_candidates
                                .push((def, (def.rarity.spawn_weight() * therm).max(1)));
                        }
                    }
                }
            }

            // Soft fallback when thermal filter yielded empty (never bypass near_lava hard guard!)
            if weighted_candidates.is_empty() && !near_lava {
                for key in &keys {
                    let def = &self.pack_kin[key];
                    let elem = def.elements.first().map(|s| s.as_str()).unwrap_or("");
                    if is_water {
                        if !kin_can_spawn_in_water(&def.id, elem, def.body_archetype, water_depth) {
                            continue;
                        }
                    } else if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                        continue;
                    }
                    let therm = kin_thermal_season_affinity(
                        def,
                        effective_temp_c,
                        season_str,
                        is_water,
                        false,
                    );
                    if therm > 0 {
                        weighted_candidates.push((def, (def.rarity.spawn_weight() * therm).max(1)));
                    }
                }
            }

            if weighted_candidates.is_empty() && !near_lava {
                for key in &keys {
                    let def = &self.pack_kin[key];
                    let elem = def.elements.first().map(|s| s.as_str()).unwrap_or("");
                    if is_water {
                        if !kin_can_spawn_in_water(&def.id, elem, def.body_archetype, water_depth) {
                            continue;
                        }
                    } else if kin_is_pure_swimmer(&def.id, def.body_archetype) {
                        continue;
                    }
                    weighted_candidates.push((def, def.rarity.spawn_weight().max(1)));
                }
            }

            if !weighted_candidates.is_empty() {
                let total_weight: u32 = weighted_candidates.iter().map(|(_, w)| *w).sum();
                let mut roll = self.rng.next_u32() % total_weight.max(1);
                let mut picked = weighted_candidates[0].0;
                for (def, w) in weighted_candidates {
                    if roll < w {
                        picked = def;
                        break;
                    }
                    roll -= w;
                }
                return Self::spawn_spec_from_def(picked);
            }
        }

        if near_lava {
            return (
                "aetherwork:magma_tortoise".into(),
                "Magma Tortoise".into(),
                "Ember".into(),
                Some("Stone".into()),
                168,
                KinRarity::Rare,
                0.25,
                KinBodyArchetype::Turtle,
                1.38,
                108,
                82,
            );
        }

        let filtered_native: Vec<&String> = biome
            .native_kin
            .iter()
            .filter(|sid| {
                let (_, elem, _, arch, _) = Self::kin_metadata_fallback(sid, biome.climate);
                if is_water {
                    kin_can_spawn_in_water(sid, elem, arch, water_depth)
                } else {
                    !kin_is_pure_swimmer(sid, arch)
                }
            })
            .collect();
        if !filtered_native.is_empty() {
            let idx = (self.rng.next_u32() as usize) % filtered_native.len();
            let sid = filtered_native[idx];
            let (name, elem, base_hp, arch, aggr) = Self::kin_metadata_fallback(sid, biome.climate);
            return (
                sid.clone(),
                name.into(),
                elem.into(),
                None,
                0,
                KinRarity::Common,
                aggr,
                arch,
                1.0,
                base_hp,
                base_hp,
            );
        }

        if is_water {
            let (sid, name, elem, arch, base_hp, aggr) = if effective_temp_c <= 4.0 {
                (
                    "aetherwork:glacial_walrus",
                    "Glacial Walrus",
                    "Tide",
                    KinBodyArchetype::Aquatic,
                    72,
                    0.35,
                )
            } else {
                (
                    "aetherwork:galefin",
                    "Galefin",
                    "Tide",
                    KinBodyArchetype::Aquatic,
                    58,
                    0.20,
                )
            };
            return (
                sid.into(),
                name.into(),
                elem.into(),
                None,
                0,
                KinRarity::Common,
                aggr,
                arch,
                1.0,
                base_hp,
                base_hp,
            );
        }

        let (fallback_name, fallback_elem, base_hp, arch, aggr) =
            Self::kin_metadata_fallback("", biome.climate);
        let fallback_id = match biome.climate {
            BiomeClimate::Desert => "aetherwork:dune_scorp",
            BiomeClimate::Snowy => "aetherwork:rime_fox",
            BiomeClimate::Tropical => "aetherwork:canopy_dart",
            BiomeClimate::Coastal => "aetherwork:tide_otter",
            BiomeClimate::Temperate => "aetherwork:volt_hare",
        };
        (
            fallback_id.into(),
            fallback_name.into(),
            fallback_elem.into(),
            None,
            0,
            KinRarity::Common,
            aggr,
            arch,
            1.0,
            base_hp,
            base_hp,
        )
    }

    /// Selects a weighted Kin species suited for subterranean caves (preferring cave-affine pack Kin).
    #[cfg_attr(not(test), allow(dead_code))]
    fn select_kin_for_cave(
        &mut self,
    ) -> (
        String,
        String,
        String,
        Option<String>,
        u16,
        KinRarity,
        f32,
        KinBodyArchetype,
        f32,
        u32,
        u32,
    ) {
        self.select_kin_for_cave_biome(CaveBiome::StormSlateCavern, false)
    }

    /// Selects a weighted Kin species suited for `cave_biome`, hard-filtering to lava-adapted
    /// Ember/volcanic-Stone Kin when `near_lava` is `true` or inside volcanic cave chambers.
    fn select_kin_for_cave_biome(
        &mut self,
        cave_biome: CaveBiome,
        near_lava: bool,
    ) -> (
        String,
        String,
        String,
        Option<String>,
        u16,
        KinRarity,
        f32,
        KinBodyArchetype,
        f32,
        u32,
        u32,
    ) {
        let season_str = self.calendar.current_season.as_str();
        let cave_temp = cave_biome.def().temperature_c;
        let cave_id = cave_biome.id();
        let lava_zone = near_lava
            || matches!(
                cave_biome,
                CaveBiome::MagmaVent | CaveBiome::SulfurFumarole | CaveBiome::ObsidianAbyss
            );

        if !self.pack_kin.is_empty() {
            let mut keys: Vec<String> = self.pack_kin.keys().cloned().collect();
            keys.sort();

            let mut weighted: Vec<(&KinDef, u32)> = Vec::new();
            for key in &keys {
                let def = &self.pack_kin[key];
                let base_aff = kin_cave_affinity(
                    &def.id,
                    &def.elements,
                    &def.preferred_biomes,
                    def.body_archetype,
                );
                if base_aff == 0 {
                    continue;
                }
                let therm =
                    kin_thermal_season_affinity(def, cave_temp, season_str, false, lava_zone);
                if therm == 0 {
                    continue;
                }
                let mut aff = base_aff + therm;
                if def.preferred_biomes.iter().any(|b| b == cave_id) {
                    aff += 10;
                }
                let weight = (def.rarity.spawn_weight() * aff).max(1);
                weighted.push((def, weight));
            }

            if weighted.is_empty() && lava_zone {
                for key in &keys {
                    let def = &self.pack_kin[key];
                    if !kin_is_pure_swimmer(&def.id, def.body_archetype)
                        && kin_is_lava_habitat_native(&def.id, &def.elements, &def.preferred_biomes)
                    {
                        weighted.push((def, def.rarity.spawn_weight().max(1)));
                    }
                }
            }

            if !weighted.is_empty() {
                let total_weight: u32 = weighted.iter().map(|(_, w)| *w).sum();
                let mut roll = self.rng.next_u32() % total_weight.max(1);
                let mut picked = weighted[0].0;
                for (def, w) in weighted {
                    if roll < w {
                        picked = def;
                        break;
                    }
                    roll -= w;
                }
                return Self::spawn_spec_from_def(picked);
            }
        }

        if lava_zone {
            return (
                "aetherwork:pyro_serpent".into(),
                "Pyro Serpent".into(),
                "Ember".into(),
                Some("Stone".into()),
                175,
                KinRarity::Uncommon,
                0.58,
                KinBodyArchetype::Serpent,
                1.38,
                80,
                90,
            );
        }

        const FALLBACK_CAVE_KIN: [(&str, &str, &str, u16, KinBodyArchetype, f32, u32); 6] = [
            (
                "aetherwork:cave_flutter",
                "Cave Flutter",
                "Shadow",
                41,
                KinBodyArchetype::Bat,
                0.22,
                56,
            ),
            (
                "aetherwork:quartz_wyrm",
                "Quartz Wyrm",
                "Stone",
                95,
                KinBodyArchetype::Serpent,
                0.55,
                88,
            ),
            (
                "aetherwork:slate_chunk",
                "Slate Chunk",
                "Stone",
                74,
                KinBodyArchetype::Golem,
                0.20,
                76,
            ),
            (
                "aetherwork:obsidian_scorp",
                "Obsidian Scorp",
                "Stone",
                28,
                KinBodyArchetype::Crustacean,
                0.72,
                74,
            ),
            (
                "aetherwork:loam_mole",
                "Loam Mole",
                "Stone",
                50,
                KinBodyArchetype::Quadruped,
                0.18,
                64,
            ),
            (
                "aetherwork:phosphor_moth",
                "Phosphor Moth",
                "Mystic",
                49,
                KinBodyArchetype::Insectoid,
                0.20,
                60,
            ),
        ];
        let idx = (self.rng.next_u32() as usize) % FALLBACK_CAVE_KIN.len();
        let (id, name, elem, dex, arch, aggr, hp) = FALLBACK_CAVE_KIN[idx];
        (
            id.into(),
            name.into(),
            elem.into(),
            None,
            dex,
            KinRarity::Common,
            aggr,
            arch,
            1.0,
            hp,
            hp,
        )
    }

    /// Spawns a wild Kin near world origin `(0.0, 0.0)`.
    pub fn spawn_wild_kin(&mut self) {
        self.spawn_wild_kin_near(0.0, 0.0);
    }

    /// Determines initial Y height, `KinBehavior`, and behavior timer for a newly spawned wild Kin
    /// based on its habitat (water, sky/cave ceiling, or ground) and diurnal/nocturnal schedule.
    fn initial_behavior_and_height(
        &mut self,
        wx: i32,
        wz: i32,
        gy: i32,
        is_water: bool,
        water_col: Option<(i32, i32)>,
        cave_ceiling_y: Option<i32>,
        species_id: &str,
        primary_element: &str,
        body_archetype: KinBodyArchetype,
        biomes: &[BiomeDefPack],
    ) -> (f32, KinBehavior, u16) {
        let timer = 90 + (self.rng.next_u32() % 150) as u16;
        let nocturnal = kin_is_nocturnal(species_id, primary_element, body_archetype);
        let resting_phase = self.is_night() != nocturnal;
        if is_water && kin_can_swim(species_id, primary_element, body_archetype) {
            let (floor_y, surface_y) = water_col.unwrap_or(((gy - 3).max(2), gy - 1));
            let y = if kin_is_pure_swimmer(species_id, body_archetype) {
                let min_y = floor_y as f32 + 0.45;
                let max_y = (surface_y as f32 - 0.30).max(min_y);
                let depth_offset = 0.85 + ((self.rng.next_u32() % 22) as f32) * 0.1;
                (surface_y as f32 - depth_offset).clamp(min_y, max_y)
            } else {
                (surface_y as f32 - 0.18).max(floor_y as f32 + 0.2)
            };
            let beh = if resting_phase && self.rng.next_u32() % 100 < 55 {
                KinBehavior::Sleeping
            } else {
                KinBehavior::Swimming
            };
            return (y, beh, timer);
        }

        if kin_can_fly(species_id, body_archetype) {
            if let Some(ceil_y) = cave_ceiling_y {
                let headroom = ceil_y - gy;
                let active_fly_pct = if resting_phase { 22 } else { 76 };
                if headroom >= 3 && (self.rng.next_u32() % 100) < active_fly_pct {
                    let min_fly = gy as f32 + 1.25;
                    let max_fly = (ceil_y as f32 - 1.15).max(min_fly);
                    let frac = (self.rng.next_u32() % 100) as f32 / 100.0;
                    return (
                        min_fly + (max_fly - min_fly) * frac,
                        KinBehavior::Flying,
                        timer,
                    );
                } else {
                    let roost_y = if headroom >= 4
                        && matches!(
                            species_id,
                            "aetherwork:cave_flutter" | "aetherwork:dusk_fang"
                        ) {
                        (ceil_y as f32 - 1.2).max(gy as f32)
                    } else {
                        gy as f32
                    };
                    let beh = if resting_phase && self.rng.next_u32() % 100 < 55 {
                        KinBehavior::Sleeping
                    } else {
                        KinBehavior::Roosting
                    };
                    return (roost_y, beh, timer);
                }
            }

            let active_fly_pct = if resting_phase { 18 } else { 76 };
            if self.rng.next_u32() % 100 < active_fly_pct {
                let base_roost = self.find_kin_roost_y_with_biomes(wx, wz, biomes) as f32;
                let cruise_alt = 3.8 + ((self.rng.next_u32() % 42) as f32) * 0.1;
                let max_y = (CHUNK_SIZE_Y as f32) - 8.0;
                return (
                    (base_roost + cruise_alt).min(max_y),
                    KinBehavior::Flying,
                    timer,
                );
            } else {
                let roost_y = self.find_kin_roost_y_with_biomes(wx, wz, biomes) as f32;
                let beh = if resting_phase && self.rng.next_u32() % 100 < 55 {
                    KinBehavior::Sleeping
                } else {
                    KinBehavior::Roosting
                };
                return (roost_y, beh, timer);
            }
        }

        let roll = self.rng.next_u32() % 100;
        let behavior = if resting_phase {
            if roll < 68 {
                KinBehavior::Sleeping
            } else if roll < 86 {
                KinBehavior::Feeding
            } else {
                KinBehavior::Walking
            }
        } else if roll < 24 {
            KinBehavior::Feeding
        } else {
            KinBehavior::Walking
        };
        (gy as f32, behavior, timer)
    }

    /// Spawns a wild Kin in the surface/water vicinity around `(center_x, center_z)`.
    pub fn spawn_wild_kin_near(&mut self, center_x: f32, center_z: f32) {
        if self.pack_biomes.is_empty() {
            self.spawn_wild_kin_near_with_biomes(center_x, center_z, builtin_biomes());
        } else {
            let biomes = std::mem::take(&mut self.pack_biomes);
            self.spawn_wild_kin_near_with_biomes(center_x, center_z, &biomes);
            self.pack_biomes = biomes;
        }
    }

    fn spawn_wild_kin_near_with_biomes(
        &mut self,
        center_x: f32,
        center_z: f32,
        biomes: &[BiomeDefPack],
    ) {
        self.spawn_wild_kin_near_for_pos_with_biomes(center_x, None, center_z, biomes);
    }

    /// Spawns a wild Kin around `(center_x, center_y, center_z)`, automatically choosing
    /// subterranean cave spots when `center_y` is underground or surface/water spots otherwise.
    fn spawn_wild_kin_near_for_pos_with_biomes(
        &mut self,
        center_x: f32,
        center_y: Option<f32>,
        center_z: f32,
        biomes: &[BiomeDefPack],
    ) {
        let underground_spawn = center_y.is_some_and(|cy| {
            self.is_subterranean_cave_at(
                center_x.floor() as i32,
                (cy + 1.0).floor() as i32,
                center_z.floor() as i32,
                biomes,
            )
        });

        let (x, gy, z, yaw, is_water, water_col, cave_ceiling_y) = if underground_spawn {
            let ref_y = center_y.unwrap_or(0.0).floor() as i32;
            let mut cave_spots: Vec<(f32, i32, i32, f32, f32)> = Vec::with_capacity(18);
            for i in 0..18 {
                let angle = ((self.rng.next_u32() % 360) as f32).to_radians();
                let dist = if i < 6 {
                    5.0 + ((self.rng.next_u32() % 1000) as f32 / 1000.0) * 12.0
                } else {
                    10.0 + ((self.rng.next_u32() % 1000) as f32 / 1000.0) * 28.0
                };
                let cx = center_x + angle.cos() * dist;
                let cz = center_z + angle.sin() * dist;
                let wx = cx.floor() as i32;
                let wz = cz.floor() as i32;
                if let Some((fy, ceil_y, false)) =
                    self.find_kin_cave_floor_near_y(wx, ref_y, wz, 16, biomes)
                {
                    let too_close = self.wild_kin.iter().any(|k| {
                        let dx = k.pos[0] - cx;
                        let dz = k.pos[2] - cz;
                        let dy = k.pos[1] - fy as f32;
                        dx * dx + dz * dz < 2.5 * 2.5 && dy.abs() < 3.0
                    });
                    if !too_close {
                        cave_spots.push((cx, fy, ceil_y, cz, angle));
                    }
                }
            }
            if cave_spots.is_empty() {
                return;
            }
            let slot = (self.rng.next_u32() as usize) % cave_spots.len();
            let (cx, fy, ceil_y, cz, angle) = cave_spots[slot];
            (cx, fy, cz, angle, false, None, Some(ceil_y))
        } else {
            let near_origin = center_x.hypot(center_z) < 20.0;
            let min_r = if near_origin { 16.0 } else { 14.0 };
            let span_r = if near_origin { 28.0 } else { 42.0 };

            // Store (cx, gy/floor_y, [surf_y], cz, angle, is_loaded, has_swimmer_native) to avoid cloning BiomeDefPack 12x.
            let mut dry_spots: Vec<(f32, i32, f32, f32, bool)> = Vec::with_capacity(12);
            let mut water_spots: Vec<(f32, i32, i32, f32, f32, bool, bool)> =
                Vec::with_capacity(12);

            for _ in 0..12 {
                let angle = ((self.rng.next_u32() % 360) as f32).to_radians();
                let dist = min_r + ((self.rng.next_u32() % 1000) as f32 / 1000.0) * span_r;
                let mut cx = center_x + angle.cos() * dist;
                let mut cz = center_z + angle.sin() * dist;
                if near_origin {
                    // Keep initial spawns safely clear of the player's login pad at (0, -10).
                    let d_spawn = cx.hypot(cz + 10.0);
                    if d_spawn < 14.0 {
                        let push = 16.0;
                        cx = angle.cos() * push;
                        cz = -10.0 + angle.sin() * push;
                    }
                }
                let wx = cx.floor() as i32;
                let wz = cz.floor() as i32;
                let too_close = self.wild_kin.iter().any(|k| {
                    let dx = k.pos[0] - cx;
                    let dz = k.pos[2] - cz;
                    dx * dx + dz * dz < 2.6 * 2.6
                });
                if too_close {
                    continue;
                }
                let is_loaded = self.chunks.is_empty() || self.is_chunk_loaded_at(wx, wz);
                let (gy, is_water) = self.find_kin_ground_y_with_biomes(wx, wz, biomes);

                if !is_water {
                    dry_spots.push((cx, gy, cz, angle, is_loaded));
                } else {
                    let (floor_y, surf_y) = self
                        .find_kin_water_column_with_biomes(wx, wz, biomes)
                        .unwrap_or(((gy - 3).max(2), gy - 1));
                    let biome = sample_biome_at(self.world_seed, wx, wz, biomes);
                    let has_swimmer = self.biome_has_swimmer_native(biome);
                    water_spots.push((cx, floor_y, surf_y, cz, angle, is_loaded, has_swimmer));
                }
            }

            let any_loaded_dry = dry_spots.iter().any(|s| s.4);
            let any_loaded_water = water_spots.iter().any(|s| s.5);

            let eligible_water_indices: Vec<usize> = water_spots
                .iter()
                .enumerate()
                .filter_map(|(i, &(_, floor_y, surf_y, _, _, is_loaded, has_swimmer))| {
                    if any_loaded_water && !is_loaded {
                        return None;
                    }
                    let depth = surf_y - floor_y + 1;
                    if dry_spots.is_empty() || (depth >= 2 && (has_swimmer || depth >= 3)) {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();

            let pick_water = !eligible_water_indices.is_empty()
                && (dry_spots.is_empty() || (self.rng.next_u32() % 100) < 42);

            if pick_water {
                let slot = eligible_water_indices
                    [(self.rng.next_u32() as usize) % eligible_water_indices.len()];
                let (cx, floor_y, surf_y, cz, angle, _, _) = water_spots[slot];
                (
                    cx,
                    surf_y + 1,
                    cz,
                    angle,
                    true,
                    Some((floor_y, surf_y)),
                    None,
                )
            } else if !dry_spots.is_empty() {
                let slot = if any_loaded_dry {
                    let loaded_indices: Vec<usize> = dry_spots
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| s.4.then_some(i))
                        .collect();
                    loaded_indices[(self.rng.next_u32() as usize) % loaded_indices.len()]
                } else {
                    (self.rng.next_u32() as usize) % dry_spots.len()
                };
                let (cx, gy, cz, angle, _) = dry_spots[slot];
                (cx, gy, cz, angle, false, None, None)
            } else if !water_spots.is_empty() {
                let slot = (self.rng.next_u32() as usize) % water_spots.len();
                let (cx, floor_y, surf_y, cz, angle, _, _) = water_spots[slot];
                (
                    cx,
                    surf_y + 1,
                    cz,
                    angle,
                    true,
                    Some((floor_y, surf_y)),
                    None,
                )
            } else {
                let angle = ((self.rng.next_u32() % 360) as f32).to_radians();
                let cx = center_x + angle.cos() * min_r;
                let cz = center_z + angle.sin() * min_r;
                let wx = cx.floor() as i32;
                let wz = cz.floor() as i32;
                let (gy, is_water) = self.find_kin_ground_y_with_biomes(wx, wz, biomes);
                let wcol = if is_water {
                    self.find_kin_water_column_with_biomes(wx, wz, biomes)
                } else {
                    None
                };
                (cx, gy, cz, angle, is_water, wcol, None)
            }
        };

        let uid = self.next_entity_uid;
        self.next_entity_uid += 1;

        let spawn_wx = x.floor() as i32;
        let spawn_wz = z.floor() as i32;
        let biome = sample_biome_at(self.world_seed, spawn_wx, spawn_wz, biomes);
        let water_depth = water_col.map_or(0, |(floor_y, surf_y)| (surf_y - floor_y + 1).max(1));
        let (surf_col_y, _) = sample_surface_column_with_biomes_and_ceiling(
            self.world_seed,
            self.world_ceiling,
            spawn_wx,
            spawn_wz,
            biomes,
        );
        let near_lava = self.is_near_lava_at(spawn_wx, gy, spawn_wz, 4);
        let (
            species_id,
            name,
            primary_element,
            secondary_element,
            dex_number,
            rarity,
            aggression_tendency,
            body_archetype,
            size_scale,
            base_hp,
            base_attack,
        ) = if underground_spawn {
            let cave_biome = sample_cave_biome_at(
                self.world_seed,
                self.world_ceiling,
                spawn_wx,
                gy,
                spawn_wz,
                surf_col_y,
                biome.climate,
            );
            self.select_kin_for_cave_biome(cave_biome, near_lava)
        } else {
            let aquatic_biome = if is_water && self.world_ceiling != 0 {
                let (floor_y, surf_y) = water_col.unwrap_or(((gy - water_depth).max(2), gy - 1));
                let river = sample_river_at_with_ceiling(
                    self.world_seed,
                    self.world_ceiling,
                    spawn_wx,
                    spawn_wz,
                );
                let ab = if let Some(r) = river.filter(|r| r.in_channel) {
                    sample_aquatic_biome_at(
                        self.world_seed,
                        self.world_ceiling,
                        spawn_wx,
                        spawn_wz,
                        floor_y,
                        surf_y,
                        true,
                        r.stream_strength,
                        r.half_width,
                    )
                } else {
                    sample_aquatic_biome_at(
                        self.world_seed,
                        self.world_ceiling,
                        spawn_wx,
                        spawn_wz,
                        floor_y,
                        surf_y,
                        false,
                        0.0,
                        0.0,
                    )
                };
                Some(ab)
            } else {
                None
            };
            let air_temp =
                effective_temperature_c(biome, self.calendar.current_season, self.weather);
            let eff_temp = aquatic_biome
                .map(|ab| ab.def().temperature_c)
                .unwrap_or(air_temp);
            let elevated_sky_isle = !is_water && gy >= surf_col_y + 18;
            self.select_kin_for_habitat(
                biome,
                aquatic_biome,
                is_water,
                water_depth,
                eff_temp,
                near_lava && !is_water,
                elevated_sky_isle,
            )
        };

        let (y, behavior, behavior_ticks) = self.initial_behavior_and_height(
            x.floor() as i32,
            z.floor() as i32,
            gy,
            is_water,
            water_col,
            cave_ceiling_y,
            &species_id,
            &primary_element,
            body_archetype,
            biomes,
        );

        let origin_dist = x.hypot(z);
        let dist_bonus = ((origin_dist / 220.0).floor() as u32).min(12);
        let elev_bonus = if y > 400.0 {
            (((y - 400.0) / 350.0).floor() as u32).min(6)
        } else {
            0
        };
        let rarity_level_bonus = match rarity {
            KinRarity::Common => 0,
            KinRarity::Uncommon => 1,
            KinRarity::Rare => 3,
            KinRarity::Epic => 6,
            KinRarity::Legendary => 10,
        };
        let level = (3 + (self.rng.next_u32() % 5) + dist_bonus + elev_bonus + rarity_level_bonus)
            .clamp(3, 35);
        let scaled_hp = (base_hp as f32 * rarity.stat_multiplier()).round() as u32;
        let max_hp = ((scaled_hp * 2 * level) / 100) + level + 12;
        // Keep starter spawn sanctuary peaceful: only Docile Kin spawn inside it.
        // Subterranean caves also lean strongly toward Docile/Wary fauna rather than constant ambushes.
        let disposition = if origin_dist <= SPAWN_SANCTUARY_RADIUS {
            KinDisposition::Docile
        } else if underground_spawn {
            self.roll_kin_disposition((aggression_tendency * 0.40).min(0.45), false)
        } else {
            self.roll_kin_disposition(aggression_tendency, false)
        };
        let attack_damage = ((base_attack as f32 * rarity.stat_multiplier()) * 0.08
            + (level as f32) * 0.45)
            .clamp(5.0, 32.0);

        self.wild_kin.push(WildKinEntity {
            id: uid,
            species_id,
            name,
            primary_element,
            secondary_element,
            dex_number,
            rarity,
            disposition,
            aggression_tendency,
            body_archetype,
            size_scale,
            attack_damage,
            attack_cooldown_ticks: 0,
            level,
            pos: [x, y, z],
            yaw,
            hp: max_hp,
            max_hp,
            behavior,
            behavior_ticks,
        });
    }

    fn resolve_kin_default_moves(&self, def: &KinDef) -> Vec<String> {
        let moves: Vec<String> = def
            .default_moves
            .iter()
            .filter(|id| self.pack_moves.contains_key(*id))
            .cloned()
            .collect();
        if moves.is_empty() {
            default_moves_for_elements(&def.elements, &self.pack_moves)
        } else {
            moves
        }
    }

    /// Lazily initializes an empty inventory (`PlayerInventory::new_empty()`), starter Kin roster,
    /// game mode, character profile, and health for `player_id` if not already present.
    pub fn ensure_player_profile(&mut self, player_id: u64) {
        let inv = self
            .player_inventories
            .entry(player_id)
            .or_insert_with(PlayerInventory::new_empty);
        inv.normalize_slots();
        if !self.player_rosters.contains_key(&player_id) {
            let uid = self.next_entity_uid;
            self.next_entity_uid += 1;
            let starter = if let Some(def) = self.pack_kin.get("aetherwork:cinderkit") {
                let moves = self.resolve_kin_default_moves(def);
                KinInstance::from_def(uid, def, 5, moves)
            } else {
                KinInstance::starter_default(uid)
            };
            self.player_rosters.insert(player_id, vec![starter]);
        }
        self.player_modes
            .entry(player_id)
            .or_insert(GameMode::Survival);
        let profile = self.player_characters.entry(player_id).or_default().clone();
        let mods = profile.modifiers();
        let desired_max_hp = (100.0 + mods.max_hp_bonus).clamp(60.0, 500.0);
        let health = self.player_health.entry(player_id).or_default();
        if (health.max_hp - desired_max_hp).abs() > 0.1 {
            let was_full = (health.hp - health.max_hp).abs() < 0.1;
            health.max_hp = desired_max_hp;
            if was_full {
                health.hp = desired_max_hp;
            } else {
                health.hp = health.hp.min(desired_max_hp);
            }
        }
        if let Some(player) = self.players.get_mut(&player_id) {
            player.character = profile;
        }
    }

    /// Removes all transient per-player runtime state and summoned partner Kin when a player disconnects.
    pub fn cleanup_disconnected_player(&mut self, player_id: u64) {
        self.players.remove(&player_id);
        self.active_encounters.remove(&player_id);
        self.player_inventories.remove(&player_id);
        self.player_rosters.remove(&player_id);
        self.player_modes.remove(&player_id);
        self.player_characters.remove(&player_id);
        self.player_health.remove(&player_id);
        self.player_partner_roster_idx.remove(&player_id);
        self.player_partner_summoned.remove(&player_id);
        self.player_mounts.remove(&player_id);
        self.player_crafting_queues.remove(&player_id);
        self.dirty_inventory_players.remove(&player_id);
        self.partner_action_cooldowns.remove(&player_id);
        self.last_player_feedback.remove(&player_id);
        self.partner_kin.remove(&player_id);
    }

    /// Captures a persistent `SavedPlayerRecord` snapshot for `player_id` into `self.saved_players`.
    pub fn snapshot_active_player(&mut self, player_id: u64) {
        let Some(player) = self.players.get(&player_id).cloned() else {
            return;
        };
        let key = normalize_player_save_key(&player.name);
        if key.is_empty() {
            return;
        }
        let mut inventory = self
            .player_inventories
            .get(&player_id)
            .cloned()
            .unwrap_or_else(PlayerInventory::new_empty);
        inventory.normalize_slots();
        let roster = self
            .player_rosters
            .get(&player_id)
            .cloned()
            .unwrap_or_default();
        let mode = self
            .player_modes
            .get(&player_id)
            .copied()
            .unwrap_or(GameMode::Survival);
        let health = self
            .player_health
            .get(&player_id)
            .copied()
            .unwrap_or_default();
        let character = self
            .player_characters
            .get(&player_id)
            .cloned()
            .unwrap_or_else(|| player.character.clone());
        let crafting_queue = self
            .player_crafting_queues
            .get(&player_id)
            .cloned()
            .unwrap_or_default();
        let active_partner_idx = self
            .player_partner_roster_idx
            .get(&player_id)
            .copied()
            .unwrap_or(0);
        let partner_summoned = self
            .player_partner_summoned
            .get(&player_id)
            .copied()
            .unwrap_or(false);
        let mounted_kin_uid = self.player_mounts.get(&player_id).copied();
        let granted_starter_kit = self.granted_starter_kits.contains(&key);
        self.saved_players.insert(
            key,
            SavedPlayerRecord {
                name: player.name,
                pos: player.pos,
                yaw: player.yaw,
                pitch: player.pitch,
                inventory,
                roster,
                mode,
                health,
                character,
                crafting_queue,
                active_partner_idx,
                partner_summoned,
                mounted_kin_uid,
                granted_starter_kit,
            },
        );
    }

    /// Snapshots all currently active players into `self.saved_players`.
    pub fn snapshot_all_active_players(&mut self) {
        let ids: Vec<u64> = self.players.keys().copied().collect();
        for id in ids {
            self.snapshot_active_player(id);
        }
    }

    /// Restores inventory, roster, mode, health, and character profile for `player_id` from
    /// `self.saved_players` by normalized `player_name`, returning the loaded record if found.
    pub fn restore_player_from_saved(
        &mut self,
        player_id: u64,
        player_name: &str,
    ) -> Option<SavedPlayerRecord> {
        let key = normalize_player_save_key(player_name);
        if key.is_empty() {
            return None;
        }
        let mut rec = self.saved_players.get(&key)?.clone();
        rec.inventory.normalize_slots();
        self.player_inventories
            .insert(player_id, rec.inventory.clone());
        if !rec.roster.is_empty() {
            self.player_rosters.insert(player_id, rec.roster.clone());
        }
        self.player_modes.insert(player_id, rec.mode);
        self.player_health.insert(player_id, rec.health);
        self.player_characters
            .insert(player_id, rec.character.clone());
        if rec.crafting_queue.is_empty() {
            self.player_crafting_queues.remove(&player_id);
        } else {
            self.player_crafting_queues
                .insert(player_id, rec.crafting_queue.clone());
        }
        self.player_partner_roster_idx
            .insert(player_id, rec.active_partner_idx);
        let valid_mount = rec
            .mounted_kin_uid
            .filter(|uid| rec.roster.iter().any(|k| k.uid == *uid));
        if let Some(uid) = valid_mount {
            self.player_mounts.insert(player_id, uid);
            self.player_partner_summoned.insert(player_id, true);
        } else {
            self.player_mounts.remove(&player_id);
            self.player_partner_summoned
                .insert(player_id, rec.partner_summoned);
        }
        if rec.granted_starter_kit {
            self.granted_starter_kits.insert(key);
        }
        Some(rec)
    }

    /// Returns the character profile for `player_id` (or default profile if unset).
    pub fn player_character_profile(&self, player_id: u64) -> PlayerCharacterProfile {
        self.player_characters
            .get(&player_id)
            .cloned()
            .unwrap_or_default()
    }

    /// Computes gameplay stat modifiers derived from `player_id`'s character profile.
    pub fn player_character_modifiers(&self, player_id: u64) -> CharacterModifiers {
        self.player_character_profile(player_id).modifiers()
    }

    /// Updates `player_id`'s character profile, rescales max/current HP proportionally, and
    /// optionally grants the chosen class's starter kit items.
    pub fn set_player_character(
        &mut self,
        player_id: u64,
        profile: PlayerCharacterProfile,
        grant_class_kit: bool,
    ) -> String {
        self.ensure_player_profile(player_id);
        let prev_max = self
            .player_health
            .get(&player_id)
            .map(|h| h.max_hp)
            .unwrap_or(100.0);
        let mods = profile.modifiers();
        let next_max = (100.0 + mods.max_hp_bonus).clamp(60.0, 500.0);

        self.player_characters.insert(player_id, profile.clone());
        if let Some(player) = self.players.get_mut(&player_id) {
            player.character = profile.clone();
        }
        let health = self.player_health.entry(player_id).or_default();
        let ratio = if prev_max > 0.0 {
            (health.hp / prev_max).clamp(0.0, 1.0)
        } else {
            1.0
        };
        health.max_hp = next_max;
        health.hp = (next_max * ratio).clamp(1.0, next_max);
        health.shield_hp = health.shield_hp.min(next_max);

        if grant_class_kit {
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                for &(item_id, count) in profile.class.starter_kit_items() {
                    inv.add_item(item_id, count);
                }
            }
            format!(
                "Character updated: {} {} ({}) + {} starter kit",
                profile.gender.label(),
                profile.species.label(),
                profile.class.label(),
                profile.class.label()
            )
        } else {
            format!(
                "Character updated: {} {} ({})",
                profile.gender.label(),
                profile.species.label(),
                profile.class.label()
            )
        }
    }

    /// Returns the current health and shield state for `player_id`.
    pub fn player_health_state(&self, player_id: u64) -> PlayerHealthState {
        self.player_health
            .get(&player_id)
            .copied()
            .unwrap_or_default()
    }

    /// Heals `player_id` by up to `amount` HP (capped at `max_hp`) and returns actual HP restored.
    pub fn heal_player(&mut self, player_id: u64, amount: f32) -> f32 {
        self.ensure_player_profile(player_id);
        let state = self.player_health.entry(player_id).or_default();
        let before = state.hp;
        state.hp = (state.hp + amount.max(0.0)).min(state.max_hp);
        (state.hp - before).max(0.0)
    }

    /// Grants up to `amount` shield HP (capped at `max_hp`) and returns actual shield gained.
    pub fn grant_player_shield(&mut self, player_id: u64, amount: f32) -> f32 {
        self.ensure_player_profile(player_id);
        let state = self.player_health.entry(player_id).or_default();
        let cap = state.max_hp;
        let before = state.shield_hp;
        state.shield_hp = (state.shield_hp + amount.max(0.0)).min(cap);
        (state.shield_hp - before).max(0.0)
    }

    /// Applies `raw_amount` damage to `player_id` after armor/character reductions and shield absorption.
    ///
    /// Returns `(effective_damage, did_respawn)`. Creative-mode players and players within
    /// `invuln_ticks` (unless `bypass_invuln` is `true`) take `0.0` damage.
    pub fn apply_damage_to_player(
        &mut self,
        player_id: u64,
        raw_amount: f32,
        source: &str,
        bypass_invuln: bool,
    ) -> (f32, bool) {
        self.ensure_player_profile(player_id);
        if self.player_modes.get(&player_id).copied() == Some(GameMode::Creative) {
            return (0.0, false);
        }
        let mods = self.player_character_modifiers(player_id);
        let gear_reduction = self
            .player_inventories
            .get(&player_id)
            .map(inventory_damage_reduction)
            .unwrap_or(0.0);
        let total_reduction = (gear_reduction + mods.damage_reduction_bonus).clamp(0.0, 0.80);
        let fall_mult = if source.to_ascii_lowercase().contains("fall") {
            mods.fall_damage_mult
        } else {
            1.0
        };
        let state = self.player_health.entry(player_id).or_default();
        if !bypass_invuln && state.invuln_ticks > 0 {
            return (0.0, false);
        }
        let effective = (raw_amount.max(0.0) * fall_mult * (1.0 - total_reduction)).max(1.0);
        let absorbed = state.shield_hp.min(effective);
        state.shield_hp -= absorbed;
        let hp_loss = (effective - absorbed).max(0.0);
        state.hp = (state.hp - hp_loss).max(0.0);
        state.invuln_ticks = 15;
        state.damage_flash_ticks = 12;

        self.events.push(SimEvent::PlayerDamaged {
            tick: self.tick_count,
            player_id,
            amount: effective,
            source: source.to_string(),
        });

        let mut respawned = false;
        if state.hp <= 0.0 {
            state.hp = state.max_hp;
            state.shield_hp = 0.0;
            state.invuln_ticks = 40;
            respawned = true;
            let sp = self.spawn_pos();
            if let Some(player) = self.players.get_mut(&player_id) {
                player.pos = sp;
            }
            self.events.push(SimEvent::PlayerRespawned {
                tick: self.tick_count,
                player_id,
            });
        }
        (effective, respawned)
    }

    /// Uses the currently selected hotbar item on `player_id` (healing/shielding).
    pub fn use_selected_item_self(&mut self, player_id: u64) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let item_id = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|s| s.item_id.clone())
            .ok_or_else(|| "No item selected in hotbar".to_string())?;
        self.use_specific_item_self(player_id, &item_id, true)
    }

    /// Uses the selected self-usable item or falls back to the first available healing/shield item in inventory.
    pub fn use_first_healing_item(&mut self, player_id: u64) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let chosen_id = {
            let needs_hp = self
                .player_health
                .get(&player_id)
                .is_none_or(|ph| ph.hp < ph.max_hp - 0.01);
            let inv = self
                .player_inventories
                .get(&player_id)
                .ok_or_else(|| "Missing inventory".to_string())?;
            if let Some(sel) = inv.selected_stack() {
                let (h, s, _) = item_heal_and_shield(&sel.item_id);
                if h > 0.0 || s > 0.0 {
                    Some(sel.item_id.clone())
                } else {
                    None
                }
            } else {
                None
            }
            .or_else(|| {
                let mut best_hp: Option<(f32, f32, &str)> = None;
                let mut best_shield: Option<(f32, f32, &str)> = None;
                for stack in inv.slots.iter().flatten() {
                    if stack.count == 0 {
                        continue;
                    }
                    let (h, s, _) = item_heal_and_shield(&stack.item_id);
                    if h > 0.0 && best_hp.is_none_or(|(bh, bs, _)| h > bh || (h == bh && s > bs)) {
                        best_hp = Some((h, s, stack.item_id.as_str()));
                    }
                    if s > 0.0
                        && best_shield.is_none_or(|(bs, bh, _)| s > bs || (s == bs && h > bh))
                    {
                        best_shield = Some((s, h, stack.item_id.as_str()));
                    }
                }
                if needs_hp {
                    best_hp
                        .map(|(_, _, id)| id.to_string())
                        .or_else(|| best_shield.map(|(_, _, id)| id.to_string()))
                } else {
                    best_shield
                        .map(|(_, _, id)| id.to_string())
                        .or_else(|| best_hp.map(|(_, _, id)| id.to_string()))
                }
            })
        }
        .ok_or_else(|| "No healing or shield items in inventory".to_string())?;

        self.use_specific_item_self(player_id, &chosen_id, false)
    }

    /// Fully restores HP for up to 6 active party Kin in `player_id`'s roster (and active partner)
    /// when a Healing Crystal finishes slotting its 6 Kin orbs.
    pub fn heal_party_from_crystal(&mut self, player_id: u64) -> Result<usize, String> {
        self.ensure_player_profile(player_id);
        let mut healed_count = 0usize;
        if let Some(roster) = self.player_rosters.get_mut(&player_id) {
            for kin in roster.iter_mut().take(6) {
                if kin.hp < kin.max_hp {
                    kin.hp = kin.max_hp;
                    healed_count += 1;
                }
            }
            if let Some(partner) = self.partner_kin.get_mut(&player_id) {
                if let Some(match_kin) = roster.iter().find(|k| k.uid == partner.kin_uid) {
                    partner.hp = match_kin.hp;
                    partner.max_hp = match_kin.max_hp;
                } else {
                    partner.hp = partner.max_hp;
                }
            }
        }
        Ok(healed_count)
    }

    /// Consumes one `aetherwork:vitality_salve` from `player_id`'s inventory to heal the roster
    /// Kin at `roster_index` (and syncs the summoned partner entity if that Kin is active).
    pub fn heal_kin_with_salve(
        &mut self,
        player_id: u64,
        roster_index: usize,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let mods = self.player_character_modifiers(player_id);
        let heal_amt = (50.0 * mods.heal_power_mult).round().max(1.0) as u32;

        let (kin_uid, kin_name, cur_hp, max_hp) = {
            let roster = self
                .player_rosters
                .get(&player_id)
                .ok_or_else(|| "Missing Kin roster".to_string())?;
            let kin = roster
                .get(roster_index)
                .ok_or_else(|| "Invalid Kin slot".to_string())?;
            (kin.uid, kin.name.clone(), kin.hp, kin.max_hp)
        };
        if cur_hp >= max_hp {
            return Err(format!("{kin_name} is already at full HP"));
        }
        {
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Missing inventory".to_string())?;
            if !inv.consume_item("aetherwork:vitality_salve", 1) {
                return Err("Need Vitality Salve to heal Kin".to_string());
            }
        }
        let new_hp = (cur_hp + heal_amt).min(max_hp);
        if let Some(roster) = self.player_rosters.get_mut(&player_id) {
            if let Some(kin) = roster.get_mut(roster_index) {
                kin.hp = new_hp;
            }
        }
        if let Some(partner) = self.partner_kin.get_mut(&player_id) {
            if partner.kin_uid == kin_uid {
                partner.hp = new_hp;
            }
        }
        Ok(format!(
            "Applied Vitality Salve to {kin_name} ({new_hp}/{max_hp} HP)"
        ))
    }

    /// Applies one `aetherwork:vitality_salve` from `player_id` to their currently summoned partner Kin.
    pub fn heal_active_partner_with_salve(&mut self, player_id: u64) -> Result<String, String> {
        let partner_uid = self
            .partner_kin
            .get(&player_id)
            .map(|p| p.kin_uid)
            .ok_or_else(|| "No active partner Kin summoned".to_string())?;
        let idx = self
            .player_rosters
            .get(&player_id)
            .and_then(|r| r.iter().position(|k| k.uid == partner_uid))
            .ok_or_else(|| "Active partner not found in roster".to_string())?;
        self.heal_kin_with_salve(player_id, idx)
    }

    /// Consumes one `aetherwork:vitality_salve` from `player_id` to heal a wild Kin in the field.
    pub fn heal_wild_kin_with_salve(
        &mut self,
        player_id: u64,
        wild_kin_id: u64,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let mods = self.player_character_modifiers(player_id);
        let heal_amt = (50.0 * mods.heal_power_mult).round().max(1.0) as u32;
        let idx = self
            .wild_kin
            .iter()
            .position(|k| k.id == wild_kin_id)
            .ok_or_else(|| "Target Kin no longer nearby".to_string())?;
        let (name, hp, max_hp) = {
            let k = &self.wild_kin[idx];
            (k.name.clone(), k.hp, k.max_hp)
        };
        if hp >= max_hp {
            return Err(format!("{name} is already at full HP"));
        }
        {
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Missing inventory".to_string())?;
            if !inv.consume_item("aetherwork:vitality_salve", 1) {
                return Err("Need Vitality Salve to heal Kin".to_string());
            }
        }
        let new_hp = (hp + heal_amt).min(max_hp);
        self.wild_kin[idx].hp = new_hp;
        Ok(format!(
            "Applied Vitality Salve to {name} ({new_hp}/{max_hp} HP)"
        ))
    }

    fn use_specific_item_self(
        &mut self,
        player_id: u64,
        item_id: &str,
        from_selected_slot: bool,
    ) -> Result<String, String> {
        let (base_heal, base_shield, consumed) = item_heal_and_shield(item_id);
        if base_heal <= 0.0 && base_shield <= 0.0 {
            return Err(format!(
                "{} cannot be used directly",
                self.resolve_item_name(item_id)
            ));
        }
        let mods = self.player_character_modifiers(player_id);
        let heal_amt = (base_heal * mods.heal_power_mult).round();
        let shield_amt = (base_shield * mods.shield_power_mult).round();

        let health = self.player_health_state(player_id);
        if !consumed && health.shield_cooldown_ticks > 0 {
            return Err(format!(
                "{} recharging ({:.1}s)",
                self.resolve_item_name(item_id),
                health.shield_cooldown_ticks as f32 / self.config.ticks_per_second.max(1) as f32
            ));
        }
        let needs_hp = heal_amt > 0.0 && health.hp < health.max_hp - 0.01;
        let needs_shield = shield_amt > 0.0 && health.shield_hp < health.max_hp - 0.01;
        if !needs_hp && !needs_shield {
            return Err("Health and shield are already full".into());
        }

        if consumed {
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Missing inventory".to_string())?;
            let ok = if from_selected_slot {
                inv.consume_selected(1).is_some()
            } else {
                inv.consume_item(item_id, 1)
            };
            if !ok {
                return Err(format!("Out of {}", self.resolve_item_name(item_id)));
            }
        } else if let Some(h) = self.player_health.get_mut(&player_id) {
            h.shield_cooldown_ticks = 60;
        }

        let gained_hp = if needs_hp {
            self.heal_player(player_id, heal_amt)
        } else {
            0.0
        };
        let gained_shield = if needs_shield {
            self.grant_player_shield(player_id, shield_amt)
        } else {
            0.0
        };
        let item_name = self.resolve_item_name(item_id);
        if gained_hp > 0.0 && gained_shield > 0.0 {
            Ok(format!(
                "Used {item_name}: +{:.0} HP, +{:.0} Shield",
                gained_hp, gained_shield
            ))
        } else if gained_hp > 0.0 {
            Ok(format!("Used {item_name}: +{:.0} HP", gained_hp))
        } else {
            Ok(format!("Raised {item_name}: +{:.0} Shield", gained_shield))
        }
    }

    /// Performs a melee strike from `player_id` against `wild_kin_id`, applying knockback,
    /// provoking aggression, and awarding Kin Essence + lead Kin XP on defeat.
    pub fn melee_attack_wild_kin(
        &mut self,
        player_id: u64,
        wild_kin_id: u64,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let selected_item = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|s| s.item_id.clone())
            .unwrap_or_default();
        let mods = self.player_character_modifiers(player_id);
        let silver_bonus = if parse_modular_tool(&selected_item)
            .is_some_and(|s| s.head == ToolMaterial::Silver && s.durability > 0)
        {
            4.0
        } else {
            0.0
        };
        let lead_kb = if parse_modular_tool(&selected_item)
            .is_some_and(|s| s.head == ToolMaterial::Lead && s.durability > 0)
        {
            1.6
        } else {
            1.0
        };
        let dmg = ((item_weapon_damage(&selected_item) as f32 + silver_bonus)
            * mods.melee_damage_mult)
            .round()
            .max(1.0) as u32;
        let player_pos = self.players.get(&player_id).map(|p| p.pos);

        let idx = self
            .wild_kin
            .iter()
            .position(|k| k.id == wild_kin_id)
            .ok_or_else(|| "Target wild Kin no longer exists".to_string())?;

        if let Some(ppos) = player_pos {
            let kpos = self.wild_kin[idx].pos;
            let dist = ((kpos[0] - ppos[0]).powi(2)
                + (kpos[1] - ppos[1]).powi(2)
                + (kpos[2] - ppos[2]).powi(2))
            .sqrt();
            if dist > 6.5 {
                return Err("Target wild Kin is out of melee reach".into());
            }
            let dx = kpos[0] - ppos[0];
            let dz = kpos[2] - ppos[2];
            let horiz = dx.hypot(dz).max(0.001);
            self.wild_kin[idx].pos[0] += (dx / horiz) * 1.1 * lead_kb;
            self.wild_kin[idx].pos[2] += (dz / horiz) * 1.1 * lead_kb;
            self.wild_kin[idx].yaw = (-dz).atan2(-dx);
        }

        self.wild_kin[idx].disposition = KinDisposition::Aggressive;
        self.wear_selected_tool(player_id, 1);
        let name = self.wild_kin[idx].name.clone();
        let level = self.wild_kin[idx].level;
        let rarity = self.wild_kin[idx].rarity;

        if self.wild_kin[idx].hp <= dmg {
            self.wild_kin.remove(idx);
            let essence_drop = match rarity {
                KinRarity::Common => 1,
                KinRarity::Uncommon => 2,
                KinRarity::Rare => 3,
                KinRarity::Epic => 5,
                KinRarity::Legendary => 10,
            };
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                inv.add_item("aetherwork:kin_essence", essence_drop);
                if matches!(
                    rarity,
                    KinRarity::Rare | KinRarity::Epic | KinRarity::Legendary
                ) {
                    inv.add_item("aetherwork:aether_orb", 1);
                }
            }
            if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                if let Some(lead) = roster.first_mut() {
                    lead.grant_xp(12 + level * 2);
                }
            }
            Ok(format!(
                "Defeated wild {name} Lv.{level} ({dmg} dmg) — +{essence_drop} Kin Essence!"
            ))
        } else {
            self.wild_kin[idx].hp -= dmg;
            let rem = self.wild_kin[idx].hp;
            let max_hp = self.wild_kin[idx].max_hp;
            Ok(format!("Struck {name} for {dmg} dmg ({rem}/{max_hp} HP)!"))
        }
    }

    /// Resolves display name for `item_id` from registered packs or built-in item tables.
    pub fn resolve_item_name(&self, item_id: &str) -> String {
        self.pack_items
            .get(item_id)
            .map(|d| d.name.clone())
            .unwrap_or_else(|| item_display_name(item_id))
    }

    /// Resolves short HUD badge code for `item_id`.
    pub fn resolve_item_short_code(&self, item_id: &str) -> String {
        self.pack_items
            .get(item_id)
            .map(|d| d.short_code.clone())
            .unwrap_or_else(|| item_short_code(item_id).to_string())
    }

    /// Resolves RGBA color swatch for `item_id`.
    pub fn resolve_item_swatch(&self, item_id: &str) -> [f32; 4] {
        self.pack_items
            .get(item_id)
            .map(|d| d.swatch_rgba)
            .unwrap_or_else(|| item_swatch_rgba(item_id))
    }

    /// Resolves the placeable voxel block ID for `item_id`, if the item is a placeable block.
    pub fn resolve_block_id_for_item(&self, item_id: &str) -> Option<u16> {
        if let Some(def) = self.pack_items.get(item_id) {
            if let Some(bid) = def.placeable_block_id {
                return Some(bid);
            }
            if let Some(ref bid_str) = def.placeable_block {
                if let Some(bid) =
                    block_id_for_item(bid_str).or_else(|| blocks::mod_block_id_by_name(bid_str))
                {
                    return Some(bid);
                }
            }
        }
        blocks::mod_block_id_by_name(item_id).or_else(|| block_id_for_item(item_id))
    }

    /// Resolves the item ID dropped/used for `block_id`, preferring built-in mappings, then
    /// registered mod block metadata, then pack items.
    pub fn resolve_item_for_block(&self, block_id: u16) -> Option<String> {
        if let Some(builtin) = item_id_for_block(block_id) {
            return Some(builtin.to_string());
        }
        if let Some(meta) = blocks::mod_block_meta(block_id) {
            return meta.drop_item_id.or(Some(meta.id));
        }
        self.pack_items
            .values()
            .filter(|d| d.placeable_block_id == Some(block_id))
            .map(|d| d.id.clone())
            .min()
    }

    /// Inspects `(wx, wy, wz)` for HUD target readout (crop plots, water levels, or solid blocks).
    pub fn describe_target_block(&self, wx: i32, wy: i32, wz: i32) -> Option<LookTargetInfo> {
        if let Some(plot) = self
            .crop_plots
            .iter()
            .find(|p| p.pos.x == wx && p.pos.y == wy && p.pos.z == wz)
        {
            let crop_name = self
                .pack_crops
                .get(&plot.crop_id)
                .map(|c| self.resolve_item_name(&c.harvest_item_id))
                .unwrap_or_else(|| item_display_name(&plot.crop_id));
            let namespace = plot
                .crop_id
                .split(':')
                .next()
                .unwrap_or("aetherwork")
                .to_ascii_uppercase();
            let hyd = if plot.hydrated { "HYD" } else { "DRY" };
            let detail = format!(
                "{namespace} | CROP {}/{} {hyd} | {wx}, {wy}, {wz}",
                plot.stage, plot.max_stage
            );
            return Some(LookTargetInfo {
                coords: [wx, wy, wz],
                block_id: BLOCK_CROP_WHEAT,
                display_name: crop_name,
                namespace,
                short_code: "CRP".into(),
                swatch_rgba: [0.94, 0.78, 0.24, 1.0],
                detail,
            });
        }

        let block_id = self.get_block(wx, wy, wz);
        if block_id == BLOCK_AIR {
            return None;
        }

        let (default_name, default_ns, default_code, default_swatch, category) =
            inventory::block_display_meta(block_id);
        let custom_pack_item = self
            .pack_items
            .values()
            .filter(|d| {
                d.placeable_block_id == Some(block_id)
                    || d.placeable_block
                        .as_deref()
                        .and_then(blocks::mod_block_id_by_name)
                        == Some(block_id)
                    || blocks::mod_block_id_by_name(&d.id) == Some(block_id)
            })
            .min_by(|a, b| a.id.cmp(&b.id));

        let (display_name, namespace, short_code, swatch_rgba) =
            if let Some(pack_def) = custom_pack_item {
                let ns = pack_def
                    .id
                    .split(':')
                    .next()
                    .unwrap_or(default_ns)
                    .to_string();
                (
                    pack_def.name.clone(),
                    ns,
                    pack_def.short_code.clone(),
                    pack_def.swatch_rgba,
                )
            } else if let Some(meta) = (block_id >= blocks::MOD_BLOCK_ID_START)
                .then(|| blocks::mod_block_meta(block_id))
                .flatten()
            {
                let ns = meta.id.split(':').next().unwrap_or("mod").to_string();
                if let Some(item_def) = self.pack_items.get(&meta.id) {
                    (
                        item_def.name.clone(),
                        ns,
                        item_def.short_code.clone(),
                        item_def.swatch_rgba,
                    )
                } else {
                    (
                        meta.name,
                        ns,
                        "MOD".to_string(),
                        [
                            meta.def.map_rgb[0],
                            meta.def.map_rgb[1],
                            meta.def.map_rgb[2],
                            1.0,
                        ],
                    )
                }
            } else {
                (
                    default_name.to_string(),
                    default_ns.to_string(),
                    default_code.to_string(),
                    default_swatch,
                )
            };

        let pos = BlockPos {
            x: wx,
            y: wy,
            z: wz,
        };
        let req_tier = block_required_pickaxe_tier(block_id);
        let detail = if let Some(belt) = self
            .machine_index
            .find(pos, MachineKind::MechanicalBelt)
            .and_then(|i| self.mechanical_belts.get(i))
        {
            let node_opt = self.kinetic_graph.get_node(belt.start);
            let rpm = node_opt.map(|n| n.rpm).unwrap_or(0.0);
            let net = node_opt
                .and_then(|n| n.network_id)
                .and_then(|id| self.kinetic_graph.networks.iter().find(|n| n.id == id));
            let ku_str = net
                .map(|n| format!("KU {:.0}/{:.0}", n.total_ku_load, n.total_ku_capacity))
                .unwrap_or_else(|| "KU 0/0".to_string());
            let status_tag = if net.is_some_and(|n| n.speed_conflict) {
                " | SPEED CONFLICT"
            } else if net.is_some_and(|n| n.overloaded) {
                " | OVERLOADED"
            } else {
                ""
            };
            format!(
                "{} | {:+.1} RPM | {ku_str} | ITEMS {}/{}{status_tag}",
                namespace.to_ascii_uppercase(),
                rpm,
                belt.items.len(),
                belt.max_items
            )
        } else if let Some(lift) = self
            .machine_index
            .find(pos, MachineKind::ConveyorLift)
            .and_then(|i| self.conveyor_lifts.get(i))
        {
            let node_opt = self.kinetic_graph.get_node(lift.base);
            let rpm = node_opt.map(|n| n.rpm).unwrap_or(0.0);
            let net = node_opt
                .and_then(|n| n.network_id)
                .and_then(|id| self.kinetic_graph.networks.iter().find(|n| n.id == id));
            let ku_str = net
                .map(|n| format!("KU {:.0}/{:.0}", n.total_ku_load, n.total_ku_capacity))
                .unwrap_or_else(|| format!("REQ {:.0} KU", lift.ku_impact()));
            let dir_str = if lift.upward { "UP" } else { "DOWN" };
            format!(
                "{} | {dir_str} {}m | {:+.1} RPM | {ku_str} | ITEMS {}/{}",
                namespace.to_ascii_uppercase(),
                lift.height,
                rpm,
                lift.items.len(),
                lift.max_items
            )
        } else if let Some(oven) = self
            .machine_index
            .find(pos, MachineKind::FoodOven)
            .and_then(|i| self.food_ovens.get(i))
        {
            let node_opt = self.kinetic_graph.get_node(oven.drive_pos());
            let mut rpm = node_opt.map(|n| n.rpm).unwrap_or(0.0);
            if rpm.abs() <= 1e-4 {
                let below_entry = BlockPos {
                    x: oven.anchor.x,
                    y: oven.anchor.y - 1,
                    z: oven.anchor.z,
                };
                if let Some(belt) = self
                    .mechanical_belts
                    .iter()
                    .find(|b| b.contains_pos(below_entry))
                {
                    let b_rpm = self
                        .kinetic_graph
                        .get_node(belt.start)
                        .map(|n| n.rpm)
                        .unwrap_or(0.0);
                    rpm = belt.effective_rpm(b_rpm);
                }
            }
            let heat_src = if oven.powered_by_grid {
                "GRID".to_string()
            } else if oven.fuel_remaining_sec > 0.0 {
                format!("FUEL {:.0}s", oven.fuel_remaining_sec)
            } else {
                "NO HEAT".to_string()
            };
            format!(
                "{} | {:.0}°C/{:.0}°C | {:.2}x | {:+.1} RPM | {heat_src} | ITEMS {}",
                namespace.to_ascii_uppercase(),
                oven.current_temp_c,
                oven.target_temp_c,
                oven.belt_speed,
                rpm,
                oven.items.len()
            )
        } else if let Some(p) = self
            .machine_index
            .find(pos, MachineKind::FluidPipe)
            .and_then(|i| self.fluid_pipes.get(i))
        {
            let fl = p.fluid.map(|f| f.label()).unwrap_or("EMPTY");
            match p.fitting {
                PipeFittingKind::Pipe => format!(
                    "{} | {fl} {:.0}/{:.0}mB | {:.0}/{:.0} PSI | {:.1}mB/t",
                    namespace.to_ascii_uppercase(),
                    p.amount_mb,
                    p.max_mb,
                    p.pressure_psi,
                    p.tier.max_pressure_psi(),
                    p.flow_mb_per_tick
                ),
                PipeFittingKind::Valve => format!(
                    "{} | {} | {} AXIS | {fl} {:.0}mB | {:.0} PSI",
                    namespace.to_ascii_uppercase(),
                    if p.valve_open { "OPEN" } else { "CLOSED" },
                    format_flow_axis(p.flow_dir),
                    p.amount_mb,
                    p.pressure_psi
                ),
                PipeFittingKind::FlowMeter => format!(
                    "{} | DIR {} | FLOW {:.1}mB/t | {fl} {:.0}mB | {:.0} PSI",
                    namespace.to_ascii_uppercase(),
                    format_flow_dir(p.flow_dir),
                    p.flow_mb_per_tick,
                    p.amount_mb,
                    p.pressure_psi
                ),
                PipeFittingKind::Regulator => format!(
                    "{} | SET {:.0} PSI | DIR {} | IN {:.0} OUT {:.0} PSI | {fl}",
                    namespace.to_ascii_uppercase(),
                    p.target_psi,
                    format_flow_dir(p.flow_dir),
                    p.pressure_psi,
                    p.effective_output_psi()
                ),
                PipeFittingKind::Governor => format!(
                    "{} | CAP {:.0}mB/t | FLOW {:.1}mB/t | DIR {} | {fl} {:.0} PSI",
                    namespace.to_ascii_uppercase(),
                    p.target_flow_mb_per_tick,
                    p.flow_mb_per_tick,
                    format_flow_dir(p.flow_dir),
                    p.pressure_psi
                ),
            }
        } else if let Some(t) = self
            .machine_index
            .find(pos, MachineKind::PressureTank)
            .and_then(|i| self.pressure_tanks.get(i))
        {
            format!(
                "{} | STEAM {:.0}/{:.0}mB | {:.0}/{:.0} PSI",
                namespace.to_ascii_uppercase(),
                t.steam_mb,
                t.max_steam_mb,
                t.pressure_psi,
                t.max_pressure_psi
            )
        } else if let Some(e) = self
            .machine_index
            .find(pos, MachineKind::ExhaustUnit)
            .and_then(|i| self.exhaust_units.get(i))
        {
            match e.kind {
                ExhaustUnitKind::Tank => format!(
                    "{} | CO2 {:.0}/{:.0}mB",
                    namespace.to_ascii_uppercase(),
                    e.co2_mb,
                    e.max_co2_mb
                ),
                ExhaustUnitKind::Co2Filter => format!(
                    "{} | SCRUBBED {:.0}mB CO2",
                    namespace.to_ascii_uppercase(),
                    e.total_scrubbed_mb
                ),
            }
        } else if let Some(cf) = self
            .machine_index
            .find(pos, MachineKind::CrucibleFoundry)
            .and_then(|i| self.crucible_foundries.get(i))
        {
            if !cf.is_valid_structure() {
                format!(
                    "{} | INVALID STRUCTURE (NEED 2x2x2..4x4x4 REFRACTORY)",
                    namespace.to_ascii_uppercase()
                )
            } else {
                format!(
                    "{} | {} BLK | {:.0}C/{:.0}C | FUEL {:.0}s | {:.0}/{:.0}mB | {} | Q:{}",
                    namespace.to_ascii_uppercase(),
                    cf.volume_blocks,
                    cf.current_temp_c,
                    cf.max_temp_c(),
                    cf.fuel_secs,
                    cf.total_molten_mb(),
                    cf.max_molten_mb,
                    cf.molten_summary(),
                    cf.melt_queue.len()
                )
            }
        } else if let Some(cs) = self
            .machine_index
            .find(pos, MachineKind::CastingStation)
            .and_then(|i| self.casting_stations.get(i))
        {
            let kind = if cs.is_basin { "BASIN" } else { "TABLE" };
            let mold_tag = match cs.mold {
                Some(m) => format!(
                    " | MOLD: {} ({:.0}mB)",
                    m.label().to_ascii_uppercase(),
                    m.mb_cost()
                ),
                None => String::new(),
            };
            if let Some((item, count)) = &cs.output_item {
                format!(
                    "{} | {kind}{mold_tag} | READY: {} x{count} [RMB]",
                    namespace.to_ascii_uppercase(),
                    self.resolve_item_name(item)
                )
            } else if let Some(metal) = cs.metal {
                format!(
                    "{} | {kind}{mold_tag} | {} {:.0}/{:.0}mB | COOL {:.0}%",
                    namespace.to_ascii_uppercase(),
                    metal.label(),
                    cs.amount_mb,
                    cs.capacity_mb,
                    cs.cool_progress * 100.0
                )
            } else {
                format!(
                    "{} | {kind}{mold_tag} | EMPTY (0/{:.0}mB)",
                    namespace.to_ascii_uppercase(),
                    cs.capacity_mb
                )
            }
        } else if let Some(a) = self
            .machine_index
            .find(pos, MachineKind::ForgeAnvil)
            .and_then(|i| self.forge_anvils.get(i))
        {
            if let Some(tool) = &a.tool_slot {
                let dur = parse_item_durability(tool)
                    .map(|(c, m)| format!(" {c}/{m}"))
                    .unwrap_or_default();
                format!(
                    "{} | SEATED: {}{dur} | [RMB] INGOT=REPAIR / CATALYST=AUGMENT",
                    namespace.to_ascii_uppercase(),
                    self.resolve_item_name(tool)
                )
            } else {
                let h = a
                    .head_part
                    .as_deref()
                    .map(|s| self.resolve_item_name(s))
                    .unwrap_or_else(|| "NONE".into());
                let hd = a
                    .handle_part
                    .as_deref()
                    .map(|s| self.resolve_item_name(s))
                    .unwrap_or_else(|| "NONE".into());
                let c = a
                    .collar_part
                    .as_deref()
                    .map(|s| self.resolve_item_name(s))
                    .unwrap_or_else(|| "AUTO".into());
                format!(
                    "{} | HEAD: {h} | HANDLE: {hd} | COLLAR: {c} | [RMB] FORGE",
                    namespace.to_ascii_uppercase()
                )
            }
        } else if let Some(s) = self
            .machine_index
            .find(pos, MachineKind::DistillationStill)
            .and_then(|i| self.distillation_stills.get(i))
        {
            let st = if s.active { "ACTIVE" } else { "IDLE" };
            format!(
                "{} | {st} | CRUDE {:.0}/{:.0}mB | STM {:.0}mB | FUEL {:.0}s | RFL {:.0}mB | BTM x{} NPH x{} | IN:BACK/BOT STM:SIDES OUT:FRONT CO2:TOP",
                namespace.to_ascii_uppercase(),
                s.crude_mb,
                s.max_crude_mb,
                s.steam_mb,
                s.solid_fuel_secs,
                s.refined_fuel_mb,
                s.bitumen_count,
                s.naphtha_count
            )
        } else if block_id == BLOCK_CRUCIBLE_SPOUT {
            let cf_opt = [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ]
            .into_iter()
            .find_map(|(dx, dy, dz)| {
                let nb = BlockPos {
                    x: pos.x + dx,
                    y: pos.y + dy,
                    z: pos.z + dz,
                };
                self.machine_index
                    .find(nb, MachineKind::CrucibleFoundry)
                    .and_then(|i| self.crucible_foundries.get(i))
                    .filter(|f| f.is_face_adjacent(pos))
            });
            if let Some(cf) = cf_opt {
                format!(
                    "{} | LINKED | {} | [RMB] POUR",
                    namespace.to_ascii_uppercase(),
                    cf.molten_summary()
                )
            } else {
                format!("{} | NOT LINKED TO FOUNDRY", namespace.to_ascii_uppercase())
            }
        } else if let Some(mb) = self
            .machine_index
            .find(pos, MachineKind::MultiblockBoiler)
            .and_then(|i| self.multiblock_boilers.get(i))
        {
            if !mb.is_valid_structure() {
                format!(
                    "{} | INVALID STRUCTURE (NEED 2x2x2..4x4x4 CASING)",
                    namespace.to_ascii_uppercase()
                )
            } else {
                let ex_tag = if mb.water_mb <= 0.0 {
                    " | NO WATER"
                } else if mb.stalled_by_exhaust {
                    " | EXHAUST BLOCKED"
                } else {
                    ""
                };
                format!(
                    "{} | {} BLK | {:.0}C | {:.0} PSI | FUEL {:.0}s | H2O {:.0}mB | STM {:.0}mB{ex_tag}",
                    namespace.to_ascii_uppercase(),
                    mb.volume_blocks,
                    mb.current_temp_c,
                    mb.rated_pressure_psi(),
                    mb.solid_fuel_secs,
                    mb.water_mb,
                    mb.steam_mb
                )
            }
        } else if let Some(t) = self
            .machine_index
            .find(pos, MachineKind::SteamTurbine)
            .and_then(|i| self.steam_turbines.get(i))
        {
            let rpm = self
                .kinetic_graph
                .get_node(t.pos)
                .map(|n| n.rpm)
                .unwrap_or(0.0);
            let axle_hint = if t.tier >= 2 {
                let face = match t.axis {
                    KineticAxis::X => "±X",
                    KineticAxis::Z => "±Z",
                    KineticAxis::Y => "±Y",
                };
                format!(" | AXLE @ ({},{},{}) [{face}]", t.pos.x, t.pos.y, t.pos.z)
            } else {
                format!(" | AXLE {:?}", t.axis)
            };
            format!(
                "{} | T{} | {:.0} RPM | STM {:.0}/{:.0}mB | {:.0}/{:.0} PSI{axle_hint}",
                namespace.to_ascii_uppercase(),
                t.tier,
                rpm,
                t.steam_mb,
                t.max_steam_mb,
                t.current_pressure_psi,
                t.rated_pressure_psi()
            )
        } else if let Some(d) = self
            .machine_index
            .find(pos, MachineKind::Dynamo)
            .and_then(|i| self.dynamos.get(i))
        {
            let state = if d.active { "ACTIVE" } else { "PAUSED" };
            let cap = if d.max_watts > 0.0 {
                format!("/{:.0}W", d.max_watts)
            } else {
                "W".to_string()
            };
            let axle_hint = if d.tier >= 2 {
                let face = match d.axis {
                    KineticAxis::X => "±X",
                    KineticAxis::Z => "±Z",
                    KineticAxis::Y => "±Y",
                };
                format!(" | AXLE @ ({},{},{}) [{face}]", d.pos.x, d.pos.y, d.pos.z)
            } else {
                String::new()
            };
            format!(
                "{} | T{} | {state} | {:.0}{cap} | {:.1} KU/RPM{axle_hint}",
                namespace.to_ascii_uppercase(),
                d.tier,
                d.current_watts,
                d.ku_per_rpm
            )
        } else if let Some(node) = self.kinetic_graph.get_node(pos) {
            let net = node
                .network_id
                .and_then(|id| self.kinetic_graph.networks.iter().find(|n| n.id == id));
            let ku_str = net
                .map(|n| format!("KU {:.0}/{:.0}", n.total_ku_load, n.total_ku_capacity))
                .unwrap_or_else(|| "KU 0/0".to_string());
            let status_tag = if net.is_some_and(|n| n.speed_conflict) {
                " | SPEED CONFLICT"
            } else if net.is_some_and(|n| n.overloaded) {
                " | OVERLOADED"
            } else {
                ""
            };
            let extra_tag = if let Some(b) = self
                .machine_index
                .find(pos, MachineKind::SteamBoiler)
                .and_then(|i| self.boilers.get(i))
            {
                format!(" | H2O {:.0}/{:.0}mB", b.water_mb, b.max_water_mb)
            } else if let Some(t) = self
                .machine_index
                .find(pos, MachineKind::SteamTurbine)
                .and_then(|i| self.steam_turbines.get(i))
            {
                format!(
                    " | T{} | STM {:.0}/{:.0}mB | {:.0}/{:.0} PSI",
                    t.tier,
                    t.steam_mb,
                    t.max_steam_mb,
                    t.current_pressure_psi,
                    t.rated_pressure_psi()
                )
            } else if let Some(p) = self
                .machine_index
                .find(pos, MachineKind::MechanicalPump)
                .and_then(|i| self.mechanical_pumps.get(i))
            {
                format!(
                    " | {} BUF {:.0}mB",
                    p.pumped_fluid.label(),
                    p.water_buffer_mb
                )
            } else if let Some(d) = self
                .machine_index
                .find(pos, MachineKind::Dynamo)
                .and_then(|i| self.dynamos.get(i))
            {
                format!(" | {:.0}W", d.current_watts)
            } else if let Some(wm) = self
                .machine_index
                .find(pos, MachineKind::Windmill)
                .and_then(|i| self.windmills.get(i))
            {
                let sky = self.has_sky_access(pos.x, pos.y + 1, pos.z);
                let shielded = self
                    .force_fields
                    .iter()
                    .any(|f| f.active && f.shields_wind && f.covers_xz(pos.x as f64, pos.z as f64));
                let (style, face_hint) = match wm.axis {
                    KineticAxis::Y => ("CAROUSEL-Y", "TOP/BTM WOOD PLATES"),
                    KineticAxis::X => ("TOWER-X", "E/W WOOD PLATES"),
                    KineticAxis::Z => ("TOWER-Z", "N/S WOOD PLATES"),
                };
                if !wm.active {
                    format!(" | {style} PAUSED | VANES ON {face_hint}")
                } else if wm.sail_count < 8 {
                    format!(
                        " | {style} NEED 8+ VANES ({}/8) ON {face_hint}",
                        wm.sail_count
                    )
                } else if shielded {
                    format!(" | {style} SHIELDED BY DOME")
                } else if !sky {
                    format!(" | {style} NO SKY ACCESS")
                } else {
                    format!(" | {style} PWR {}", wm.sail_count)
                }
            } else if let Some(ww) = self
                .machine_index
                .find(pos, MachineKind::WaterWheel)
                .and_then(|i| self.water_wheels.get(i))
            {
                if ww.flowing_sides == 0 {
                    " | NEED FLOWING WATER (0/4)".to_string()
                } else {
                    format!(" | FLOW {}/4", ww.flowing_sides)
                }
            } else if let Some(m) = self
                .machine_index
                .find(pos, MachineKind::KineticMachine)
                .and_then(|i| self.kinetic_machines.get(i))
            {
                if let Some((ref out_id, out_cnt)) = m.output_item {
                    format!(" | OUT {} x{out_cnt}", self.resolve_item_name(out_id))
                } else if let Some((ref in_id, _)) = m.input_item {
                    let pct = ((m.progress / m.work_required.max(1.0)) * 100.0).clamp(0.0, 100.0);
                    format!(" | IN {} ({pct:.0}%)", self.resolve_item_name(in_id))
                } else if let KineticMachineKind::EncasedFan { wash_mode, .. } = m.kind {
                    if wash_mode {
                        " | WASH MODE".to_string()
                    } else {
                        " | SMELT MODE".to_string()
                    }
                } else {
                    " | IDLE".to_string()
                }
            } else if let KineticComponentKind::Clutch { engaged, .. } = node.kind {
                if engaged {
                    " | ENGAGED".to_string()
                } else {
                    " | DISENGAGED".to_string()
                }
            } else if let KineticComponentKind::Gearshift { inverted, .. } = node.kind {
                if inverted {
                    " | INVERTED".to_string()
                } else {
                    " | NORMAL".to_string()
                }
            } else if let KineticComponentKind::Gearbox { vertical } = node.kind {
                if vertical {
                    " | VERTICAL (X/Y/Z)".to_string()
                } else {
                    " | HORIZONTAL (X/Z)".to_string()
                }
            } else {
                String::new()
            };
            format!(
                "{} | {:+.1} RPM | {ku_str}{extra_tag}{status_tag}",
                namespace.to_ascii_uppercase(),
                node.rpm
            )
        } else if let Some(f) = self.force_fields.iter().find(|f| f.pos == pos) {
            let state = if !f.enabled {
                "DISABLED"
            } else if f.active {
                "ACTIVE"
            } else {
                "UNPOWERED"
            };
            format!(
                "{} | {state} | R{:.0}m | {:.0}W | BAT {:.0}Wh",
                namespace.to_ascii_uppercase(),
                f.radius_blocks,
                f.base_watts_per_tick,
                self.battery_stored_wh
            )
        } else if block_id == BLOCK_LIGHTNING_ROD {
            let sky = self.has_sky_access(pos.x, pos.y + 1, pos.z);
            let storm = matches!(self.weather, Weather::Thunderstorm | Weather::Hurricane);
            let linked_domes = self
                .force_fields
                .iter()
                .filter(|f| f.covers_xz(pos.x as f64, pos.z as f64))
                .count();
            let state = if !sky {
                "NO SKY ACCESS"
            } else if storm {
                "CHARGING (+125Wh/strike)"
            } else {
                "STANDBY (STORMS)"
            };
            format!(
                "{} | {state} | GRID BAT {:.0}Wh ({linked_domes} DOME) | R32m",
                namespace.to_ascii_uppercase(),
                self.battery_stored_wh
            )
        } else if block_id == BLOCK_FURNACE {
            if let Some(f) = self.world_furnaces.iter().find(|f| f.pos == pos) {
                if let Some((ref out_id, out_cnt)) = f.output_item {
                    format!(
                        "{} | DONE: {} x{out_cnt} (Right-Click to collect)",
                        namespace.to_ascii_uppercase(),
                        self.resolve_item_name(out_id)
                    )
                } else if let Some((ref in_id, in_cnt)) = f.input_item {
                    let pct = ((f.progress_ticks as f32 / f.total_ticks.max(1) as f32) * 100.0)
                        .clamp(0.0, 100.0);
                    if f.fuel_ticks_remaining > 0 {
                        format!(
                            "{} | SMELTING {} x{in_cnt} ({pct:.0}%)",
                            namespace.to_ascii_uppercase(),
                            self.resolve_item_name(in_id)
                        )
                    } else {
                        format!(
                            "{} | NEEDS AETHER COAL: {} x{in_cnt}",
                            namespace.to_ascii_uppercase(),
                            self.resolve_item_name(in_id)
                        )
                    }
                } else {
                    format!(
                        "{} | IDLE (Place item or Right-Click to craft)",
                        namespace.to_ascii_uppercase()
                    )
                }
            } else {
                format!(
                    "{} | IDLE (Place item or Right-Click to craft)",
                    namespace.to_ascii_uppercase()
                )
            }
        } else if let Some(chute) = self
            .machine_index
            .find(pos, MachineKind::KineticChute)
            .and_then(|i| self.kinetic_chutes.get(i))
        {
            if let Some(ref item_id) = chute.item_id {
                format!(
                    "{} | HOLDING {} x{}",
                    namespace.to_ascii_uppercase(),
                    self.resolve_item_name(item_id),
                    chute.count
                )
            } else {
                format!("{} | EMPTY", namespace.to_ascii_uppercase())
            }
        } else if let Some(funnel) = self
            .machine_index
            .find(pos, MachineKind::KineticFunnel)
            .and_then(|i| self.kinetic_funnels.get(i))
        {
            let mode = if funnel.extract_from_chest {
                "EXTRACT"
            } else {
                "INSERT"
            };
            let dir = format_flow_dir([
                funnel.facing.0 as i8,
                funnel.facing.1 as i8,
                funnel.facing.2 as i8,
            ]);
            let filter_tag = match funnel.filter_item.as_deref() {
                Some(flt) => format!(" | FILTER {}", self.resolve_item_name(flt)),
                None => String::new(),
            };
            format!(
                "{} | {mode} | DIR {dir}{filter_tag}",
                namespace.to_ascii_uppercase()
            )
        } else if let Some(chest) = self
            .machine_index
            .find(pos, MachineKind::Chest)
            .and_then(|i| self.chests.get(i))
        {
            let used = chest.slots.iter().filter(|s| s.is_some()).count();
            format!(
                "{} | {} | SLOTS {}/{}",
                namespace.to_ascii_uppercase(),
                chest.tier.display_name().to_ascii_uppercase(),
                used,
                chest.slots.len()
            )
        } else if block_id == BLOCK_PLAYER_BEACON {
            format!(
                "{} | RESPAWN BEACON [RMB SET] | {wx}, {wy}, {wz}",
                namespace.to_ascii_uppercase()
            )
        } else if block_id == BLOCK_HEALING_CRYSTAL {
            format!(
                "{} | PARTY HEAL CRYSTAL [RMB] | {wx}, {wy}, {wz}",
                namespace.to_ascii_uppercase()
            )
        } else if let Some(fdef) = fluid_def_of_block(block_id) {
            let lvl = fdef.level(block_id).unwrap_or(0);
            format!(
                "{} | FLUID L{lvl} | {wx}, {wy}, {wz}",
                namespace.to_ascii_uppercase()
            )
        } else if block_id == BLOCK_SKY_BLOSSOM_VINE {
            format!("Aether Sky-Blossom · Hanging Luminous Flora | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_DRIFT_ROOT {
            format!("Aerial Drift-Root · Hanging Canopy/Isle Root | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_KELP_FROND {
            format!("Aether Kelp · Submerged Canopy Flora | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_SEAGRASS_TUFT {
            format!("Sea Meadow Grass · Submerged Shoal Flora | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_PRISM_CORAL {
            format!("Prism Coral · Crystalline Reef Formation | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_ABYSSAL_ANEMONE {
            format!("Abyssal Sea-Anemone · Bioluminescent Trench Flora | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_LOTUS_PAD {
            format!("Sun-Lotus Pad · Floating Calm-Water Flora | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_THERMAL_VENT {
            if is_thermal_vent_active(self.world_seed, wx, wy, wz) {
                format!("Hydrothermal Vent (Active) · Venting Bubbles & Steam | {wx}, {wy}, {wz}")
            } else {
                format!("Hydrothermal Vent (Dormant) · Mineral Seafloor Chimney | {wx}, {wy}, {wz}")
            }
        } else if block_id == BLOCK_AETHER_CRYSTAL_SPIRE {
            format!("Aether Crystal Spire · Faceted Resonance Needle | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_AETHER_CRYSTAL_CLUSTER {
            format!("Prismatic Crystal Cluster · Geode Druse Formation | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_SOLAR_AETHER_CRYSTAL {
            format!("Helios Amber Crystal · Solarpunk Luminous Crystal | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_VOID_AETHER_CRYSTAL {
            format!("Umbral Violet Crystal · Deep-Crust Resonant Crystal | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_FERROCRETE {
            format!("Weathered Ferrocrete · Pre-Surge Architectural Concrete (Crushes to Gravel) | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_PRECURSOR_ALLOY {
            format!("Precursor Alloy Girder · Salvageable Structural Frame (Crushes/Smelts to Steel) | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_ARCOLOGY_GLASS {
            format!("Arcology Curtain Glass · Tinted Pre-Surge Facade Glazing | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_SURGE_CONDUIT {
            format!("Surge-Fused Conduit · Residual Aether Power Trunking (Crushes to Copper/Aether) | {wx}, {wy}, {wz}")
        } else if block_id == BLOCK_PRECURSOR_PAVING {
            format!("Cracked Plaza Paving · Overgrown Pre-Surge Boulevard Tile | {wx}, {wy}, {wz}")
        } else if is_unbreakable_block(block_id) {
            format!(
                "{} | UNBREAKABLE PLANETARY CRUST | {wx}, {wy}, {wz}",
                namespace.to_ascii_uppercase()
            )
        } else if req_tier > 0 {
            let tier_tag = match req_tier {
                1 => "SLATE+ PICK",
                2 => "COPPER+ PICK",
                3 => "IRON+ PICK",
                _ => "AETHERIUM PICK",
            };
            format!(
                "{} | {category} ({tier_tag}) | {wx}, {wy}, {wz}",
                namespace.to_ascii_uppercase()
            )
        } else {
            format!(
                "{} | {category} | {wx}, {wy}, {wz}",
                namespace.to_ascii_uppercase()
            )
        };
        let detail = if req_tier > 0
            && matches!(
                block_id,
                BLOCK_THERMAL_VENT
                    | BLOCK_AETHER_CRYSTAL_SPIRE
                    | BLOCK_AETHER_CRYSTAL_CLUSTER
                    | BLOCK_SOLAR_AETHER_CRYSTAL
                    | BLOCK_VOID_AETHER_CRYSTAL
                    | BLOCK_FERROCRETE
                    | BLOCK_PRECURSOR_ALLOY
                    | BLOCK_ARCOLOGY_GLASS
                    | BLOCK_SURGE_CONDUIT
                    | BLOCK_PRECURSOR_PAVING
            ) {
            let tier_tag = match req_tier {
                1 => "SLATE+ PICK",
                2 => "COPPER+ PICK",
                3 => "IRON+ PICK",
                _ => "AETHERIUM PICK",
            };
            format!("{detail} [{tier_tag}]")
        } else {
            detail
        };

        Some(LookTargetInfo {
            coords: [wx, wy, wz],
            block_id,
            display_name,
            namespace,
            short_code,
            swatch_rgba,
            detail,
        })
    }

    /// Returns the effective world fluid at `(wx, wy, wz)`, treating submerged aquatic flora
    /// surrounded by or sitting beneath water as water so swimming and underwater fog stay seamless.
    pub fn effective_fluid_at(&self, wx: i32, wy: i32, wz: i32) -> Option<WorldFluidKind> {
        let b = self.get_block(wx, wy, wz);
        if let Some(fk) = fluid_of_block(b) {
            return Some(fk);
        }
        if is_submerged_aquatic_block(b) {
            let above = self.get_block(wx, wy + 1, wz);
            if is_water_block(above) || is_submerged_aquatic_block(above) {
                return Some(WorldFluidKind::Water);
            }
            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nb = self.get_block(wx + dx, wy, wz + dz);
                if is_water_block(nb) || is_submerged_aquatic_block(nb) {
                    return Some(WorldFluidKind::Water);
                }
            }
        }
        None
    }

    /// Returns the active [`AquaticBiome`] when `(wx, wy, wz)` is in or above an ocean, sea,
    /// lake, or river (returns `None` on flat worlds or when inside a subterranean cave).
    pub fn current_aquatic_biome_at(&self, wx: i32, wy: i32, wz: i32) -> Option<AquaticBiome> {
        if self.world_ceiling == 0 || self.current_cave_biome_at(wx, wy, wz).is_some() {
            return None;
        }
        let ab = sample_aquatic_biome_column(
            self.world_seed,
            self.world_ceiling,
            wx,
            wz,
            &self.pack_biomes,
        )?;
        let sea_level = sea_level_for_ceiling(self.world_ceiling);
        let in_water_here = self.effective_fluid_at(wx, wy, wz) == Some(WorldFluidKind::Water);
        let on_ice_over_water = self.get_block(wx, wy.saturating_sub(1), wz) == BLOCK_ICE
            || self.get_block(wx, wy, wz) == BLOCK_ICE;
        let near_surface = if ab.body() == WaterBodyKind::River {
            sample_river_at_with_ceiling(self.world_seed, self.world_ceiling, wx, wz)
                .is_some_and(|rv| (wy - rv.water_y) <= 48)
        } else {
            (wy - sea_level) <= 48
        };
        if in_water_here || on_ice_over_water || near_surface {
            Some(ab)
        } else {
            None
        }
    }

    /// Returns the overworld `BiomeDefPack` at world column `(wx, wz)`.
    pub fn current_biome_at(&self, wx: i32, wz: i32) -> &BiomeDefPack {
        sample_biome_at(self.world_seed, wx, wz, &self.pack_biomes)
    }

    /// Returns the active subterranean `CaveBiome` when `(wx, wy, wz)` is underground inside a
    /// cave (sheltered from sky and at least 5 blocks below the terrain surface), or `None` on the surface.
    pub fn current_cave_biome_at(&self, wx: i32, wy: i32, wz: i32) -> Option<CaveBiome> {
        if self.world_ceiling == 0 {
            return None;
        }
        if self.is_chunk_loaded_at(wx, wz) && self.has_sky_access(wx, wy + 1, wz) {
            return None;
        }
        let surface_y =
            sample_surface_height_with_ceiling(self.world_seed, self.world_ceiling, wx, wz);
        if wy > surface_y - 5 {
            return None;
        }
        let surface_biome = self.current_biome_at(wx, wz);
        Some(sample_cave_biome_at(
            self.world_seed,
            self.world_ceiling,
            wx,
            wy,
            wz,
            surface_y,
            surface_biome.climate,
        ))
    }

    /// Computes effective ambient temperature (°C) at `(wx, wz)` factoring in biome, season, and weather.
    pub fn effective_temperature_at(&self, wx: i32, wz: i32) -> f32 {
        let biome = self.current_biome_at(wx, wz);
        effective_temperature_c(biome, self.calendar.current_season, self.weather)
    }

    /// Drains and returns all queued `FallingPlantEvent`s for client-side felling animations.
    pub fn drain_pending_falling_plants(&mut self) -> Vec<FallingPlantEvent> {
        std::mem::take(&mut self.pending_falling_plants)
    }

    /// Flood-fills connected tree logs + crown leaves (or cactus/bamboo stems) above `(root_x, root_y, root_z)`
    /// to fell the entire plant as one unit while sparing player cabins and neighboring trees.
    fn collect_felled_plant_blocks(
        &self,
        root_x: i32,
        root_y: i32,
        root_z: i32,
        root_block: u16,
    ) -> Option<(FallingPlantKind, Vec<((i32, i32, i32), u16)>)> {
        if is_tree_log_block(root_block) {
            let mut logs: HashSet<(i32, i32, i32)> = HashSet::new();
            let mut log_order: Vec<((i32, i32, i32), u16)> = Vec::new();
            let mut queue: VecDeque<(i32, i32, i32)> = VecDeque::new();
            logs.insert((root_x, root_y, root_z));
            queue.push_back((root_x, root_y, root_z));

            while let Some((cx, cy, cz)) = queue.pop_front() {
                let bid = self.get_block(cx, cy, cz);
                if !is_tree_log_block(bid) {
                    continue;
                }
                log_order.push(((cx, cy, cz), bid));
                if log_order.len() >= 128 {
                    // Leave colossal Ancient Titan trees to block-by-block harvesting.
                    return None;
                }
                for dy in -1..=1 {
                    let ny = cy + dy;
                    if ny < root_y {
                        continue;
                    }
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let npos = (cx + dx, ny, cz + dz);
                            if !logs.contains(&npos)
                                && is_tree_log_block(self.get_block(npos.0, npos.1, npos.2))
                            {
                                logs.insert(npos);
                                queue.push_back(npos);
                            }
                        }
                    }
                }
            }

            // Flood outward from collected logs into attached crown foliage (up to distance 3)
            let mut leaves: HashMap<(i32, i32, i32), u16> = HashMap::new();
            let mut leaf_queue: VecDeque<((i32, i32, i32), u8)> = VecDeque::new();
            for &((lx, ly, lz), _) in &log_order {
                for dy in -1..=2 {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            let pos = (lx + dx, ly + dy, lz + dz);
                            if logs.contains(&pos) || leaves.contains_key(&pos) {
                                continue;
                            }
                            let bid = self.get_block(pos.0, pos.1, pos.2);
                            if is_tree_leaf_block(bid) {
                                leaves.insert(pos, bid);
                                leaf_queue.push_back((pos, 1));
                            }
                        }
                    }
                }
            }

            while let Some(((fx, fy, fz), dist)) = leaf_queue.pop_front() {
                if dist >= 3 || leaves.len() >= 220 {
                    continue;
                }
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let npos = (fx + dx, fy + dy, fz + dz);
                            if logs.contains(&npos) || leaves.contains_key(&npos) {
                                continue;
                            }
                            let bid = self.get_block(npos.0, npos.1, npos.2);
                            if is_tree_leaf_block(bid) {
                                // Neighbor-tree guard: avoid stripping leaves strictly closer to an unchopped trunk
                                let mut owned_by_other_trunk = false;
                                let next_dist = (dist + 1) as i32;
                                'other_check: for ody in -2..=2 {
                                    for odz in -2..=2 {
                                        for odx in -2..=2 {
                                            let cpos = (npos.0 + odx, npos.1 + ody, npos.2 + odz);
                                            if !logs.contains(&cpos)
                                                && is_tree_log_block(
                                                    self.get_block(cpos.0, cpos.1, cpos.2),
                                                )
                                            {
                                                let other_d =
                                                    odx.abs().max(ody.abs()).max(odz.abs());
                                                if other_d <= next_dist && other_d <= 1 {
                                                    owned_by_other_trunk = true;
                                                    break 'other_check;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !owned_by_other_trunk {
                                    leaves.insert(npos, bid);
                                    leaf_queue.push_back((npos, dist + 1));
                                }
                            }
                        }
                    }
                }
            }

            // Require at least one attached leaf block so player-built log cabins break single-block
            if leaves.is_empty() {
                return None;
            }
            let mut all = log_order;
            all.extend(leaves);
            return Some((FallingPlantKind::Tree, all));
        }

        if is_tall_plant_stem_block(root_block) {
            let kind = if root_block == BLOCK_CACTUS {
                FallingPlantKind::Cactus
            } else {
                FallingPlantKind::Bamboo
            };
            let mut visited: HashSet<(i32, i32, i32)> = HashSet::new();
            let mut collected: Vec<((i32, i32, i32), u16)> = Vec::new();
            let mut queue: VecDeque<(i32, i32, i32)> = VecDeque::new();
            visited.insert((root_x, root_y, root_z));
            queue.push_back((root_x, root_y, root_z));

            while let Some((cx, cy, cz)) = queue.pop_front() {
                let bid = self.get_block(cx, cy, cz);
                if bid != root_block {
                    continue;
                }
                collected.push(((cx, cy, cz), bid));
                if collected.len() >= 64 {
                    // Leave colossal 2x2 Mega-Bamboo pillars to block-by-block harvesting.
                    return None;
                }
                for dy in 0..=1 {
                    for dz in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let npos = (cx + dx, cy + dy, cz + dz);
                            if !visited.contains(&npos)
                                && self.get_block(npos.0, npos.1, npos.2) == root_block
                            {
                                visited.insert(npos);
                                queue.push_back(npos);
                            }
                        }
                    }
                }
            }

            if kind == FallingPlantKind::Bamboo {
                let stem_snapshot = collected.clone();
                for ((bx, by, bz), _) in stem_snapshot {
                    let tip = (bx, by + 1, bz);
                    if !visited.contains(&tip)
                        && is_tree_leaf_block(self.get_block(tip.0, tip.1, tip.2))
                    {
                        visited.insert(tip);
                        collected.push((tip, self.get_block(tip.0, tip.1, tip.2)));
                    }
                }
            }

            let stem_count = collected
                .iter()
                .filter(|(_, bid)| *bid == root_block)
                .count();
            if stem_count < 2 {
                return None;
            }
            return Some((kind, collected));
        }

        None
    }

    /// Harvests a mature crop plot or mines/fells the block at `(x, y, z)` for `player_id`.
    ///
    /// Enforces tool tier requirements in Survival mode, enqueues adjacent water updates,
    /// spawns dropped items/saplings, and returns the modified chunk coordinate if any.
    pub fn harvest_or_break_block(
        &mut self,
        player_id: u64,
        x: i32,
        y: i32,
        z: i32,
    ) -> Option<(i32, i32)> {
        self.ensure_player_profile(player_id);
        self.last_player_feedback.remove(&player_id);

        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let selected_tool = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .and_then(|stack| item_tool_info(&stack.item_id));
        let pick_tier = selected_tool
            .filter(|(k, _)| *k == ToolKind::Pickaxe)
            .map(|(_, t)| t)
            .unwrap_or(0);
        let axe_tier = selected_tool
            .filter(|(k, _)| *k == ToolKind::Axe)
            .map(|(_, t)| t)
            .unwrap_or(0);

        if let Some(plot_idx) = self
            .crop_plots
            .iter()
            .position(|p| p.pos.x == x && p.pos.y == y && p.pos.z == z)
        {
            let harvest_bonus =
                (self.augment_bonus_for(KinAugmentKind::CropAndCargoBoost) * 2.0).round() as u32;
            let (crop_id, ripe) = {
                let plot = &self.crop_plots[plot_idx];
                (plot.crop_id.clone(), plot.stage >= plot.max_stage)
            };
            let drop_pos = [x as f32 + 0.5, y as f32 + 0.45, z as f32 + 0.5];
            if ripe {
                let (harvest_item, harvest_count, seed_item) =
                    if let Some(def) = self.pack_crops.get(&crop_id) {
                        (
                            def.harvest_item_id.clone(),
                            def.harvest_count + harvest_bonus,
                            def.seed_item_id.clone(),
                        )
                    } else {
                        (
                            "aetherwork:sun_wheat_sheaf".into(),
                            3 + harvest_bonus,
                            "aetherwork:sun_wheat_seeds".into(),
                        )
                    };
                if !is_creative {
                    self.spawn_dropped_item(&harvest_item, harvest_count, drop_pos);
                    self.spawn_dropped_item(&seed_item, 1, drop_pos);
                }
                let plot = &mut self.crop_plots[plot_idx];
                plot.stage = 0;
                plot.ticks_in_stage = 0;
                return None;
            } else {
                self.crop_plots.remove(plot_idx);
                if !is_creative {
                    self.spawn_dropped_item("aetherwork:sun_wheat_seeds", 1, drop_pos);
                }
                return None;
            }
        }

        let existing = self.get_block(x, y, z);
        if existing == BLOCK_AIR {
            return None;
        }
        if y <= 0 || is_unbreakable_block(existing) {
            let (bname, _, _, _, _) = inventory::block_display_meta(existing);
            self.last_player_feedback
                .insert(player_id, format!("{bname} is unbreakable!"));
            return None;
        }

        let req_tier = block_required_pickaxe_tier(existing);
        if !is_creative && req_tier > 0 && pick_tier < req_tier {
            let (bname, _, _, _, _) = inventory::block_display_meta(existing);
            let req_label = required_pickaxe_label(req_tier);
            self.last_player_feedback
                .insert(player_id, format!("Need {req_label} to mine {bname}!"));
            return None;
        }

        if let Some((kind, felled)) = self.collect_felled_plant_blocks(x, y, z, existing) {
            let primary_chunk = self.set_block(x, y, z, BLOCK_AIR)?;
            self.seasonal_dirty_chunks.insert(primary_chunk);

            let mut max_dy = 1i32;
            let mut leaf_counter = 0usize;
            let mut logs_felled = 0u32;
            let mut has_redwood_log = false;
            let mut dominant_leaf_block = BLOCK_LEAF_FOLIAGE;
            let mut dominant_log_item = "aetherwork:timber_log";
            let mut event_blocks = Vec::with_capacity(felled.len());
            let mut drop_buckets: BTreeMap<String, (u32, [f32; 3])> = BTreeMap::new();
            for ((bx, by, bz), bid) in felled {
                let adj_water = self.has_adjacent_fluid_kind(WorldFluidKind::Water, bx, by, bz);
                let adj_lava = self.has_adjacent_fluid_kind(WorldFluidKind::Lava, bx, by, bz);
                let adj_oil = self.has_adjacent_fluid_kind(WorldFluidKind::CrudeOil, bx, by, bz);
                if let Some(chunk_coord) = self.set_block(bx, by, bz, BLOCK_AIR) {
                    self.seasonal_dirty_chunks.insert(chunk_coord);
                    self.enqueue_fluid_queues_from_flags(
                        bx, by, bz, bid, BLOCK_AIR, adj_water, adj_lava, adj_oil,
                    );
                }
                max_dy = max_dy.max(by - y + 1);
                event_blocks.push(FallingPlantBlock {
                    dx: (bx - x) as i16,
                    dy: (by - y) as i16,
                    dz: (bz - z) as i16,
                    block_id: bid,
                });

                let give_drop = if is_tree_leaf_block(bid) {
                    dominant_leaf_block = bid;
                    let grant = leaf_counter % 8 == 0;
                    leaf_counter += 1;
                    grant
                } else {
                    if is_tree_log_block(bid) {
                        logs_felled += 1;
                        if bid == BLOCK_REDWOOD_LOG {
                            has_redwood_log = true;
                            dominant_log_item = "aetherwork:redwood_log";
                        }
                    }
                    true
                };
                if !is_creative && give_drop {
                    if let Some(item_id) = self.resolve_item_for_block(bid) {
                        let dpos = [
                            x as f32 + 0.5 + ((bx - x) as f32).clamp(-1.8, 1.8) * 0.45,
                            (y as f32 + 0.65).max(by as f32 - (by - y) as f32 * 0.65 + 0.45),
                            z as f32 + 0.5 + ((bz - z) as f32).clamp(-1.8, 1.8) * 0.45,
                        ];
                        drop_buckets
                            .entry(item_id)
                            .and_modify(|(c, _)| *c += 1)
                            .or_insert((1, dpos));
                    }
                }
            }
            if !is_creative {
                if kind == FallingPlantKind::Tree && axe_tier >= 1 && logs_felled > 0 {
                    let bonus = if axe_tier >= 3 { 2 } else { 1 };
                    let base_pos = [x as f32 + 0.5, y as f32 + 0.7, z as f32 + 0.5];
                    drop_buckets
                        .entry(dominant_log_item.to_string())
                        .and_modify(|(c, _)| *c += bonus)
                        .or_insert((bonus, base_pos));
                }
                for (item_id, (count, dpos)) in drop_buckets {
                    self.spawn_dropped_item(&item_id, count, dpos);
                }
                if kind == FallingPlantKind::Tree {
                    let sapling_item =
                        Self::sapling_item_for_tree(has_redwood_log, dominant_leaf_block);
                    let sapling_count = (1 + (leaf_counter / 14) as u32).clamp(1, 3);
                    let sap_pos = [x as f32 + 0.5, y as f32 + 1.15, z as f32 + 0.5];
                    self.spawn_dropped_item(sapling_item, sapling_count, sap_pos);
                }
            }

            let fall_yaw = if let Some(player) = self.players.get(&player_id) {
                let vx = (x as f32 + 0.5) - player.pos[0];
                let vz = (z as f32 + 0.5) - player.pos[2];
                if vx * vx + vz * vz > 0.04 {
                    vz.atan2(vx)
                } else {
                    player.yaw
                }
            } else {
                let h = ((x as i64 * 73856093) ^ (z as i64 * 19349663)).unsigned_abs() as f32;
                (h * 0.017453) % std::f32::consts::TAU
            };
            let duration_secs = match kind {
                FallingPlantKind::Tree => (0.95 + (max_dy as f32) * 0.045).clamp(1.0, 1.55),
                FallingPlantKind::Cactus => 0.72,
                FallingPlantKind::Bamboo => 0.68,
            };
            let id = self.next_entity_uid;
            self.next_entity_uid += 1;
            self.pending_falling_plants.push(FallingPlantEvent {
                id,
                pivot: [x as f32 + 0.5, y as f32, z as f32 + 0.5],
                fall_yaw,
                kind,
                duration_secs,
                blocks: event_blocks,
            });
            let wear: u32 = match kind {
                FallingPlantKind::Tree => logs_felled.clamp(1, 6),
                _ => 1,
            };
            self.wear_selected_tool(player_id, wear);
            return Some(primary_chunk);
        }

        let adj_water = self.has_adjacent_fluid_kind(WorldFluidKind::Water, x, y, z);
        let adj_lava = self.has_adjacent_fluid_kind(WorldFluidKind::Lava, x, y, z);
        let adj_oil = self.has_adjacent_fluid_kind(WorldFluidKind::CrudeOil, x, y, z);
        let bpos = BlockPos { x, y, z };
        let is_belt_interior = existing == BLOCK_MECHANICAL_BELT
            && self
                .mechanical_belts
                .iter()
                .any(|b| b.contains_pos(bpos) && bpos != b.start && bpos != b.end);

        let was_immature_flora = self.maturing_flora.contains_key(&bpos);
        let replacement_block = if is_submerged_aquatic_block(existing) {
            let above = self.get_block(x, y + 1, z);
            let horiz_wet = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                .into_iter()
                .filter(|(dx, dz)| {
                    let nb = self.get_block(x + dx, y, z + dz);
                    is_water_block(nb) || is_submerged_aquatic_block(nb)
                })
                .count();
            if is_water_block(above) || is_submerged_aquatic_block(above) || horiz_wet >= 2 {
                BLOCK_WATER
            } else {
                BLOCK_AIR
            }
        } else {
            BLOCK_AIR
        };
        let chunk_coord = self.set_block(x, y, z, replacement_block);
        if chunk_coord.is_some() {
            self.maturing_flora.remove(&bpos);
            if is_sapling_block(existing) {
                self.planted_saplings
                    .retain(|s| s.pos != BlockPos { x, y, z });
            }
            self.enqueue_fluid_queues_from_flags(
                x,
                y,
                z,
                existing,
                replacement_block,
                adj_water,
                adj_lava,
                adj_oil,
            );
            if !is_creative && !is_belt_interior {
                let drop_pos = [x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5];
                if was_immature_flora
                    && matches!(existing, BLOCK_STORM_REED | BLOCK_FROST_BERRY_BUSH)
                {
                    let shoot_item = if existing == BLOCK_STORM_REED {
                        "aetherwork:storm_reed_shoot"
                    } else {
                        "aetherwork:frost_berry_shoot"
                    };
                    self.spawn_dropped_item(shoot_item, 1, drop_pos);
                } else {
                    if let Some(item_id) = self.resolve_item_for_block(existing) {
                        let mods = self.player_character_modifiers(player_id);
                        let self_placeable =
                            self.resolve_block_id_for_item(&item_id) == Some(existing);
                        let mut drop_count: u32 = if self_placeable {
                            1
                        } else {
                            match existing {
                                BLOCK_STORM_REED => {
                                    if axe_tier >= 1 {
                                        3
                                    } else {
                                        2
                                    }
                                }
                                BLOCK_FROST_BERRY_BUSH => 2,
                                BLOCK_COAL_SEAM => {
                                    if pick_tier >= 3 {
                                        3
                                    } else if pick_tier >= 1 {
                                        2
                                    } else {
                                        1
                                    }
                                }
                                b if is_ore_block(b) || is_aether_crystal_block(b) => {
                                    if pick_tier >= 4 {
                                        3
                                    } else if pick_tier > req_tier {
                                        2
                                    } else {
                                        1
                                    }
                                }
                                _ => 1,
                            }
                        };
                        if !self_placeable
                            && mods.harvest_bonus_chance > 0.0
                            && (is_ore_block(existing)
                                || is_harvestable_flora_block(existing)
                                || is_aether_crystal_block(existing)
                                || existing == BLOCK_COAL_SEAM
                                || existing == BLOCK_TIMBER_LOG)
                        {
                            let roll = self.drop_roll_unit(x, y, z, player_id);
                            if roll < mods.harvest_bonus_chance.clamp(0.0, 0.95) {
                                drop_count += 1;
                            }
                        }
                        self.spawn_dropped_item(&item_id, drop_count, drop_pos);
                    }
                    // Secondary plant, grass, shrub, and leaf drops
                    match existing {
                        BLOCK_STORM_REED => {
                            self.spawn_dropped_item("aetherwork:storm_reed_shoot", 1, drop_pos);
                        }
                        BLOCK_FROST_BERRY_BUSH => {
                            self.spawn_dropped_item("aetherwork:frost_berry_shoot", 1, drop_pos);
                        }
                        BLOCK_TALL_GRASS => {
                            if self.drop_roll_unit(x, y, z, 0x5EED) < 0.28 {
                                self.spawn_dropped_item("aetherwork:sun_wheat_seeds", 1, drop_pos);
                            }
                        }
                        BLOCK_WILD_SHRUB => {
                            if self.drop_roll_unit(x, y, z, 0x548B) < 0.55 {
                                self.spawn_dropped_item("aetherwork:leaf_foliage", 1, drop_pos);
                            }
                        }
                        BLOCK_DESERT_SAGE => {
                            if self.drop_roll_unit(x, y, z, 0x5A6E) < 0.45 {
                                self.spawn_dropped_item("aetherwork:storm_reed_fiber", 1, drop_pos);
                            }
                        }
                        b if is_tree_leaf_block(b)
                            && self.drop_roll_unit(x, y, z, 0x5A91) < 0.28 => {
                                let sap = Self::sapling_item_for_tree(false, b);
                                self.spawn_dropped_item(sap, 1, drop_pos);
                            }
                        _ => {}
                    }
                }
            }
        }
        if chunk_coord.is_some() {
            self.wear_selected_tool(player_id, 1);
        }
        chunk_coord
    }

    /// Applies durability wear to a player's currently selected tool in Survival mode.
    pub fn wear_selected_tool(&mut self, player_id: u64, wear: u32) {
        if wear == 0 || self.player_modes.get(&player_id).copied() == Some(GameMode::Creative) {
            return;
        }
        let outcome = {
            let Some(inv) = self.player_inventories.get(&player_id) else {
                return;
            };
            let Some(stack) = inv.selected_stack() else {
                return;
            };
            let res = apply_tool_wear(&stack.item_id, wear);
            (res, stack.item_id.clone())
        };
        let (wear_res, old_id) = outcome;
        match wear_res {
            ToolWearResult::Unchanged => {}
            ToolWearResult::Updated(new_id) => {
                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                    let sel = inv.selected_slot;
                    if let Some(Some(st)) = inv.slots.get_mut(sel) {
                        st.item_id = new_id;
                    }
                }
                self.dirty_inventory_players.insert(player_id);
            }
            ToolWearResult::BrokenKept(new_id) => {
                let name = self.resolve_item_name(&old_id);
                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                    let sel = inv.selected_slot;
                    if let Some(Some(st)) = inv.slots.get_mut(sel) {
                        st.item_id = new_id;
                    }
                }
                self.dirty_inventory_players.insert(player_id);
                self.last_player_feedback.insert(
                    player_id,
                    format!("{name} is broken! Repair at a Tinker's Assembly Bench."),
                );
            }
            ToolWearResult::Shattered => {
                let name = self.resolve_item_name(&old_id);
                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                    let sel = inv.selected_slot;
                    if let Some(slot) = inv.slots.get_mut(sel) {
                        *slot = None;
                    }
                }
                self.dirty_inventory_players.insert(player_id);
                self.last_player_feedback
                    .insert(player_id, format!("Your {name} broke!"));
            }
        }
    }

    /// Maps a felled tree's log/leaf block types to its corresponding sapling item ID.
    #[inline]
    fn sapling_item_for_tree(has_redwood_log: bool, leaf_block: u16) -> &'static str {
        if has_redwood_log {
            "aetherwork:redwood_sapling"
        } else {
            match leaf_block {
                BLOCK_CHERRY_LEAVES => "aetherwork:cherry_sapling",
                BLOCK_PINE_LEAVES => "aetherwork:pine_sapling",
                BLOCK_MAPLE_LEAVES => "aetherwork:maple_sapling",
                _ => "aetherwork:timber_sapling",
            }
        }
    }

    /// Deterministic `[0.0, 1.0)` hash roll seeded by block coordinates, `tick_count`, and `salt`.
    #[inline]
    fn drop_roll_unit(&self, x: i32, y: i32, z: i32, salt: u64) -> f32 {
        let mut h = ((x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ ((z as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ self.tick_count.wrapping_add(salt);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        ((h >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// Spawns a physical `DroppedItemEntity` at `pos`, merging into any identical stack within 1.45 blocks.
    pub fn spawn_dropped_item(&mut self, item_id: &str, count: u32, pos: [f32; 3]) {
        if count == 0 || item_id.is_empty() {
            return;
        }
        // Merge into an existing nearby drop of the same item to keep entity count clean
        for existing in &mut self.dropped_items {
            if existing.item_id == item_id && existing.count < 999 {
                let dx = existing.pos[0] - pos[0];
                let dy = existing.pos[1] - pos[1];
                let dz = existing.pos[2] - pos[2];
                if dx * dx + dy * dy + dz * dz <= 1.45 * 1.45 {
                    existing.count = (existing.count + count).min(999);
                    existing.vel[1] = existing.vel[1].max(0.10);
                    return;
                }
            }
        }
        if self.dropped_items.len() >= 512 {
            self.dropped_items.remove(0);
        }
        let id = self.next_entity_uid;
        self.next_entity_uid += 1;
        let angle = ((self.rng.next_u32() % 360) as f32).to_radians();
        let horiz = 0.055 + ((self.rng.next_u32() % 100) as f32 / 100.0) * 0.055;
        let vy = 0.17 + ((self.rng.next_u32() % 100) as f32 / 100.0) * 0.06;
        self.dropped_items.push(DroppedItemEntity {
            id,
            item_id: item_id.to_string(),
            count,
            pos,
            vel: [angle.cos() * horiz, vy, angle.sin() * horiz],
            age_ticks: 0,
            pickup_delay_ticks: 6,
        });
    }

    /// Advances all `dropped_items` by one tick: despawning expired drops, magnetically pulling
    /// ready drops into nearby players' inventories, and integrating water buoyancy/gravity/collisions.
    pub fn step_dropped_items(&mut self) {
        if self.dropped_items.is_empty() {
            return;
        }
        const MAX_DROP_AGE_TICKS: u32 = 6_000;
        const MAGNET_RADIUS_SQ: f32 = 2.55 * 2.55;
        const PICKUP_RADIUS_SQ: f32 = 1.25 * 1.25;

        let player_targets: Vec<(u64, [f32; 3])> = self
            .players
            .values()
            .map(|p| (p.id, [p.pos[0], p.pos[1] - 0.65, p.pos[2]]))
            .collect();

        let mut remaining = Vec::with_capacity(self.dropped_items.len());
        for mut item in std::mem::take(&mut self.dropped_items) {
            item.age_ticks = item.age_ticks.saturating_add(1);
            if item.age_ticks >= MAX_DROP_AGE_TICKS {
                continue;
            }
            if item.pickup_delay_ticks > 0 {
                item.pickup_delay_ticks -= 1;
            }

            // Check magnetic pull & pickup against nearby players
            if item.pickup_delay_ticks == 0 && !player_targets.is_empty() {
                let mut best_player: Option<(u64, [f32; 3], f32)> = None;
                for &(pid, ppos) in &player_targets {
                    let dx = ppos[0] - item.pos[0];
                    let dy = ppos[1] - item.pos[1];
                    let dz = ppos[2] - item.pos[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= MAGNET_RADIUS_SQ
                        && best_player.is_none_or(|(_, _, best_d2)| d2 < best_d2)
                    {
                        best_player = Some((pid, ppos, d2));
                    }
                }
                if let Some((pid, ppos, d2)) = best_player {
                    if d2 <= PICKUP_RADIUS_SQ {
                        self.ensure_player_profile(pid);
                        let leftover = if let Some(inv) = self.player_inventories.get_mut(&pid) {
                            inv.add_item_checked(&item.item_id, item.count)
                        } else {
                            item.count
                        };
                        let picked = item.count.saturating_sub(leftover);
                        if picked > 0 {
                            self.dirty_inventory_players.insert(pid);
                            let iname = self.resolve_item_name(&item.item_id);
                            self.last_player_feedback
                                .insert(pid, format!("+{picked} {iname}"));
                        }
                        if leftover > 0 {
                            let mut rem_item = item;
                            rem_item.count = leftover;
                            remaining.push(rem_item);
                        }
                        continue;
                    }
                    let dist = d2.sqrt().max(0.01);
                    let pull = 0.24;
                    item.vel[0] = ((ppos[0] - item.pos[0]) / dist) * pull;
                    item.vel[1] = ((ppos[1] - item.pos[1]) / dist) * pull;
                    item.vel[2] = ((ppos[2] - item.pos[2]) / dist) * pull;
                    item.pos[0] += item.vel[0];
                    item.pos[1] += item.vel[1];
                    item.pos[2] += item.vel[2];
                    remaining.push(item);
                    continue;
                }
            }

            // Physics: water buoyancy or gravity + solid block collision
            let bx = item.pos[0].floor() as i32;
            let by = item.pos[1].floor() as i32;
            let bz = item.pos[2].floor() as i32;
            let cur_block = self.get_block(bx, by, bz);
            let is_resting_on_solid = !is_water_block(cur_block)
                && item.vel[1] == 0.0
                && item.vel[0].abs() < 1e-4
                && item.vel[2].abs() < 1e-4
                && is_block_collidable(self.get_block(bx, (item.pos[1] - 0.16).floor() as i32, bz));
            if !is_resting_on_solid {
                if is_water_block(cur_block) {
                    item.vel[1] = (item.vel[1] + 0.018).clamp(-0.08, 0.08);
                    item.vel[0] *= 0.85;
                    item.vel[2] *= 0.85;
                } else {
                    item.vel[1] = (item.vel[1] - 0.042).max(-0.55);
                }

                let nx = item.pos[0] + item.vel[0];
                if is_block_collidable(self.get_block(nx.floor() as i32, by, bz)) {
                    item.vel[0] = -item.vel[0] * 0.25;
                } else {
                    item.pos[0] = nx;
                }

                let nz = item.pos[2] + item.vel[2];
                if is_block_collidable(self.get_block(
                    item.pos[0].floor() as i32,
                    by,
                    nz.floor() as i32,
                )) {
                    item.vel[2] = -item.vel[2] * 0.25;
                } else {
                    item.pos[2] = nz;
                }

                let ny = item.pos[1] + item.vel[1];
                let foot_y = (ny - 0.16).floor() as i32;
                let check_bx = item.pos[0].floor() as i32;
                let check_bz = item.pos[2].floor() as i32;
                if item.vel[1] < 0.0
                    && is_block_collidable(self.get_block(check_bx, foot_y, check_bz))
                {
                    item.pos[1] = (foot_y as f32) + 1.16;
                    item.vel[1] = 0.0;
                    item.vel[0] *= 0.65;
                    item.vel[2] *= 0.65;
                } else if item.vel[1] > 0.0
                    && is_block_collidable(self.get_block(
                        check_bx,
                        (ny + 0.16).floor() as i32,
                        check_bz,
                    ))
                {
                    item.vel[1] = 0.0;
                } else {
                    item.pos[1] = ny;
                    item.vel[0] *= 0.94;
                    item.vel[2] *= 0.94;
                }
            }

            remaining.push(item);
        }
        self.dropped_items = remaining;
    }

    /// Advances all `planted_saplings` (growing at 2× speed during rain/thunderstorms) and
    /// matures ready saplings into full trees.
    pub fn step_planted_saplings(&mut self) {
        if self.planted_saplings.is_empty() {
            return;
        }
        let growth_step: u32 = if matches!(self.weather, Weather::Rain | Weather::Thunderstorm) {
            2
        } else {
            1
        };
        let mut ready: Vec<PlantedSapling> = Vec::new();
        let mut keep: Vec<PlantedSapling> = Vec::with_capacity(self.planted_saplings.len());
        for mut sap in std::mem::take(&mut self.planted_saplings) {
            if self.get_block(sap.pos.x, sap.pos.y, sap.pos.z) != sap.block_id {
                continue;
            }
            sap.growth_ticks = sap.growth_ticks.saturating_add(growth_step);
            if sap.growth_ticks >= sap.required_ticks {
                ready.push(sap);
            } else {
                keep.push(sap);
            }
        }
        self.planted_saplings = keep;

        for sap in ready {
            if !self.grow_sapling_into_tree(sap.pos, sap.block_id) {
                self.planted_saplings.push(sap);
            }
        }
    }

    /// Replaces the sapling at `pos` with a procedural trunk and leaf crown if vertical headroom is clear.
    pub fn grow_sapling_into_tree(&mut self, pos: BlockPos, sapling_block: u16) -> bool {
        let (trunk_block, leaf_block, trunk_h, radius) = match sapling_block {
            BLOCK_CHERRY_SAPLING => (BLOCK_TIMBER_LOG, BLOCK_CHERRY_LEAVES, 5_i32, 2_i32),
            BLOCK_PINE_SAPLING => (BLOCK_TIMBER_LOG, BLOCK_PINE_LEAVES, 6, 2),
            BLOCK_MAPLE_SAPLING => (BLOCK_TIMBER_LOG, BLOCK_MAPLE_LEAVES, 5, 2),
            BLOCK_REDWOOD_SAPLING => (BLOCK_REDWOOD_LOG, BLOCK_PINE_LEAVES, 8, 2),
            _ => (BLOCK_TIMBER_LOG, BLOCK_LEAF_FOLIAGE, 5, 2),
        };
        // Verify minimal vertical clearance above the sapling
        for dy in 1..=trunk_h {
            let b = self.get_block(pos.x, pos.y + dy, pos.z);
            if b != BLOCK_AIR && !is_tree_leaf_block(b) {
                return false;
            }
        }
        for dy in 0..trunk_h {
            if let Some(c) = self.set_block(pos.x, pos.y + dy, pos.z, trunk_block) {
                self.seasonal_dirty_chunks.insert(c);
                self.record_dirty_block_update(pos.x, pos.y + dy, pos.z, trunk_block);
            }
        }
        let crown_base = pos.y + trunk_h - 2;
        for dy in 0..=3_i32 {
            let r = if dy == 3 {
                1
            } else if dy == 0 && sapling_block == BLOCK_PINE_SAPLING {
                radius
            } else if dy == 2 {
                1
            } else {
                radius
            };
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs() == r && dz.abs() == r && (dy == 3 || dy == 2) {
                        continue;
                    }
                    let wx = pos.x + dx;
                    let wy = crown_base + dy;
                    let wz = pos.z + dz;
                    if self.get_block(wx, wy, wz) == BLOCK_AIR {
                        if let Some(c) = self.set_block(wx, wy, wz, leaf_block) {
                            self.seasonal_dirty_chunks.insert(c);
                            self.record_dirty_block_update(wx, wy, wz, leaf_block);
                        }
                    }
                }
            }
        }
        true
    }

    /// Places the currently selected hotbar item (seed -> `CropPlot`, sapling -> `PlantedSapling`,
    /// or placeable voxel block) at `(x, y, z)` for `player_id`, consuming 1 item from inventory.
    pub fn place_selected_item(
        &mut self,
        player_id: u64,
        x: i32,
        y: i32,
        z: i32,
    ) -> Option<(i32, i32)> {
        self.ensure_player_profile(player_id);
        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let selected_item = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|s| s.item_id.clone())?;

        if selected_item == "aetherwork:sun_wheat_seeds" {
            let below = self.get_block(x, y - 1, z);
            if !matches!(
                below,
                BLOCK_RICH_LOAM | BLOCK_MEADOW_TURF | BLOCK_TROPICAL_TURF
            ) {
                return None;
            }
            if self
                .crop_plots
                .iter()
                .any(|p| p.pos.x == x && p.pos.y == y && p.pos.z == z)
            {
                return None;
            }
            if !is_creative {
                self.player_inventories
                    .get_mut(&player_id)?
                    .consume_selected(1)?;
                self.dirty_inventory_players.insert(player_id);
            }
            let id = format!("crop_{}_{}_{}", x, y, z);
            let pos = BlockPos { x, y, z };
            if self
                .spawn_pack_crop_plot(id.clone(), pos, "aetherwork:sun_wheat")
                .is_none()
            {
                self.crop_plots.push(CropPlot {
                    id,
                    pos,
                    crop_id: "aetherwork:sun_wheat".into(),
                    stage: 0,
                    max_stage: 4,
                    ticks_in_stage: 0,
                    growth_ticks_per_stage: 60,
                    hydrated: below == BLOCK_RICH_LOAM,
                    hydrated_speed_multiplier: 1.75,
                    cached_biome_idx: None,
                });
            }
            return None;
        }

        if y <= 0 || y >= CHUNK_SIZE_Y as i32 {
            return None;
        }
        let block_id = self.resolve_block_id_for_item(&selected_item)?;
        let cur = self.get_block(x, y, z);
        if block_id == BLOCK_CROP_WHEAT
            || (cur != BLOCK_AIR && (!is_fluid_block(cur) || block_id == cur))
        {
            return None;
        }
        if matches!(block_id, BLOCK_STEAM_TURBINE_T2 | BLOCK_KINETIC_DYNAMO_T2) {
            for dy in 0..=1 {
                for dz in 0..=1 {
                    for dx in 0..=1 {
                        let py = y + dy;
                        if py <= 0 || py >= CHUNK_SIZE_Y as i32 {
                            self.last_player_feedback
                                .insert(player_id, "Not enough clear space for multiblock!".into());
                            return None;
                        }
                        let occ = self.get_block(x + dx, py, z + dz);
                        if occ != BLOCK_AIR && !is_fluid_block(occ) {
                            self.last_player_feedback
                                .insert(player_id, "Not enough clear space for multiblock!".into());
                            return None;
                        }
                    }
                }
            }
        } else if block_id == BLOCK_CONVEYOR_LIFT {
            for dy in 0..4 {
                let py = y + dy;
                if py <= 0 || py >= CHUNK_SIZE_Y as i32 {
                    self.last_player_feedback
                        .insert(player_id, "Not enough clear space for multiblock!".into());
                    return None;
                }
                let occ = self.get_block(x, py, z);
                if occ != BLOCK_AIR && !is_fluid_block(occ) {
                    self.last_player_feedback
                        .insert(player_id, "Not enough clear space for multiblock!".into());
                    return None;
                }
            }
        }
        if is_hanging_flora_block(block_id) {
            let above = self.get_block(x, y + 1, z);
            if !is_block_collidable(above) && above != block_id && !is_tree_leaf_block(above) {
                return None;
            }
        } else if is_sapling_block(block_id)
            || is_wildflower_block(block_id)
            || is_harvestable_flora_block(block_id)
        {
            let below = self.get_block(x, y - 1, z);
            let allowed_ground = matches!(
                below,
                BLOCK_MEADOW_TURF
                    | BLOCK_RICH_LOAM
                    | BLOCK_TROPICAL_TURF
                    | BLOCK_LAVENDER_TURF
                    | BLOCK_PERMAFROST_TURF
                    | BLOCK_MUD_PEAT
                    | BLOCK_RIVER_GRAVEL
                    | BLOCK_DESERT_SAND
                    | BLOCK_RED_SAND
                    | BLOCK_CAVERN_MOSS
                    | BLOCK_MYCELIUM_TURF
            ) || (matches!(
                block_id,
                BLOCK_GLOW_MUSHROOM | BLOCK_RED_TOADSTOOL | BLOCK_GLOW_LICHEN
            ) && is_block_collidable(below));
            if !allowed_ground {
                return None;
            }
        }
        let adj_water = self.has_adjacent_fluid_kind(WorldFluidKind::Water, x, y, z);
        let adj_lava = self.has_adjacent_fluid_kind(WorldFluidKind::Lava, x, y, z);
        let adj_oil = self.has_adjacent_fluid_kind(WorldFluidKind::CrudeOil, x, y, z);
        let res = self.set_block(x, y, z, block_id)?;
        if !is_creative {
            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                let _ = inv.consume_selected(1);
                self.dirty_inventory_players.insert(player_id);
            }
        }
        if is_chest_block(block_id) || Self::is_directional_station_block(block_id) {
            let pos = BlockPos { x, y, z };
            let facing = self
                .players
                .get(&player_id)
                .map(|p| Self::facing_toward_player(p.pos, x, z))
                .unwrap_or(0);
            self.block_facings.insert(pos, facing);
            self.block_facings_epoch = self.block_facings_epoch.wrapping_add(1);
            if let Some(chest) = self.chest_at_mut(pos) {
                chest.facing = facing;
            }
        }
        if is_sapling_block(block_id) {
            let pos = BlockPos { x, y, z };
            self.planted_saplings.retain(|s| s.pos != pos);
            self.planted_saplings.push(PlantedSapling {
                pos,
                block_id,
                growth_ticks: 0,
                required_ticks: 600,
            });
        }
        if matches!(block_id, BLOCK_STORM_REED | BLOCK_FROST_BERRY_BUSH) {
            self.maturing_flora.insert(BlockPos { x, y, z }, 600);
        }
        self.enqueue_fluid_queues_from_flags(x, y, z, cur, block_id, adj_water, adj_lava, adj_oil);
        Some(res)
    }

    /// Attempts an out-of-battle Aether Orb resonance scan/capture on `wild_kin_id` within 14 blocks.
    ///
    /// Consumes 1 `aetherwork:aether_orb` and, on success, moves the Kin into `player_id`'s roster.
    pub fn scan_wild_kin(
        &mut self,
        player_id: u64,
        wild_kin_id: u64,
    ) -> Result<(bool, String), String> {
        self.ensure_player_profile(player_id);
        if self.active_encounters.contains_key(&player_id) {
            return Err("Already in an active encounter".into());
        }
        let wild_idx = self
            .wild_kin
            .iter()
            .position(|k| k.id == wild_kin_id)
            .ok_or_else(|| "Target wild Kin not found".to_string())?;
        let wild = self.wild_kin[wild_idx].clone();
        if let Some(player) = self.players.get(&player_id) {
            let dx = player.pos[0] - wild.pos[0];
            let dy = player.pos[1] - wild.pos[1];
            let dz = player.pos[2] - wild.pos[2];
            if dx * dx + dy * dy + dz * dz > 14.0 * 14.0 {
                return Err("Move closer to scan this Kin".into());
            }
        }
        let consumed = self
            .player_inventories
            .get_mut(&player_id)
            .map(|inv| inv.consume_item("aetherwork:aether_orb", 1))
            .unwrap_or(false);
        if !consumed {
            return Err("No Aether Orbs in inventory to scan!".into());
        }
        self.dirty_inventory_players.insert(player_id);

        let def = self.pack_kin.get(&wild.species_id);
        let catch_rate = def.map(|d| d.catch_rate).unwrap_or(140);
        let hp_factor = 1.0 - (wild.hp as f32 / wild.max_hp.max(1) as f32) * 0.65;
        let sync_prob = ((catch_rate as f32 / 255.0) * hp_factor * 1.45).clamp(0.12, 0.95);
        let roll = (self.rng.next_u32() % 1000) as f32 / 1000.0;
        if roll <= sync_prob {
            let uid = self.next_entity_uid;
            self.next_entity_uid += 1;
            let mut synced = if let Some(d) = def {
                let moves = self.resolve_kin_default_moves(d);
                KinInstance::from_def(uid, d, wild.level, moves)
            } else {
                let mut k = KinInstance::starter_default(uid);
                k.species_id = wild.species_id.clone();
                k.name = wild.name.clone();
                k.dex_number = wild.dex_number;
                k.body_archetype = wild.body_archetype;
                k.elements = if let Some(sec) = &wild.secondary_element {
                    vec![wild.primary_element.clone(), sec.clone()]
                } else {
                    vec![wild.primary_element.clone()]
                };
                k.level = wild.level;
                k.size_scale = wild.size_scale;
                k
            };
            synced.rarity = wild.rarity;
            synced.hp = synced.max_hp;
            self.wild_kin.remove(wild_idx);
            if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                roster.push(synced.clone());
            }
            Ok((
                true,
                format!(
                    "Scan complete! Synced {} (Lv.{}) to your roster.",
                    synced.name, synced.level
                ),
            ))
        } else {
            Ok((
                false,
                format!("Resonance scan incomplete! {} resisted sync.", wild.name),
            ))
        }
    }

    /// Initiates a turn-based `EncounterState` between `player_id`'s active roster Kin and `wild_kin_id`.
    ///
    /// Dismounts and recalls any overworld partner Kin while the encounter is active.
    pub fn start_encounter(
        &mut self,
        player_id: u64,
        wild_kin_id: u64,
    ) -> Result<&EncounterState, String> {
        self.ensure_player_profile(player_id);
        if self.active_encounters.contains_key(&player_id) {
            return Err("Already in an active encounter".into());
        }
        let wild = self
            .wild_kin
            .iter()
            .find(|w| w.id == wild_kin_id)
            .cloned()
            .ok_or_else(|| "Target wild Kin not found".to_string())?;

        // Dismount cleanly and recall overworld partner entity when entering battle
        self.player_mounts.remove(&player_id);
        self.partner_kin.remove(&player_id);

        let preferred_idx = self
            .player_partner_roster_idx
            .get(&player_id)
            .copied()
            .unwrap_or(0);
        let roster = self
            .player_rosters
            .get_mut(&player_id)
            .ok_or_else(|| "Missing player roster".to_string())?;
        if roster.is_empty() {
            return Err("No Kin in roster".into());
        }
        let active_idx = preferred_idx.min(roster.len() - 1);
        if roster[active_idx].hp == 0 {
            roster[active_idx].hp = roster[active_idx].max_hp;
        }
        let player_kin = roster[active_idx].clone();

        let enemy_uid = self.next_entity_uid;
        self.next_entity_uid += 1;
        let mut enemy_kin = if let Some(def) = self.pack_kin.get(&wild.species_id) {
            let moves = self.resolve_kin_default_moves(def);
            KinInstance::from_def(enemy_uid, def, wild.level, moves)
        } else {
            let mut fallback = KinInstance::starter_default(enemy_uid);
            fallback.species_id = wild.species_id.clone();
            fallback.name = wild.name.clone();
            fallback.dex_number = wild.dex_number;
            fallback.body_archetype = wild.body_archetype;
            fallback.elements = if let Some(sec) = &wild.secondary_element {
                vec![wild.primary_element.clone(), sec.clone()]
            } else {
                vec![wild.primary_element.clone()]
            };
            fallback.level = wild.level;
            fallback.size_scale = wild.size_scale;
            fallback
        };
        enemy_kin.hp = wild.hp.min(enemy_kin.max_hp).max(1);
        enemy_kin.size_scale = wild.size_scale;

        let enc_id = self.next_entity_uid;
        self.next_entity_uid += 1;
        let state = EncounterState {
            id: enc_id,
            player_id,
            wild_entity_id: wild_kin_id,
            player_kin: player_kin.clone(),
            enemy_kin: enemy_kin.clone(),
            turn: 1,
            outcome: EncounterOutcome::Ongoing,
            last_log: vec![format!(
                "Wild {} (Lv.{}) appeared! Go, {} (Lv.{})!",
                enemy_kin.name, enemy_kin.level, player_kin.name, player_kin.level
            )],
            active_roster_index: active_idx,
            last_player_action: None,
            last_enemy_action: None,
        };
        self.active_encounters.insert(player_id, state);
        Ok(self.active_encounters.get(&player_id).unwrap())
    }

    /// Executes one player `BattleCommand` (`Flee`, `UseMove`, `Capture`, or `SwitchKin`) and
    /// resolves the enemy Kin's counter-turn, XP/loot rewards, and encounter completion.
    pub fn step_encounter_action(
        &mut self,
        player_id: u64,
        cmd: BattleCommand,
    ) -> Result<EncounterState, String> {
        let mut enc = self
            .active_encounters
            .remove(&player_id)
            .ok_or_else(|| "No active encounter".to_string())?;
        enc.last_log.clear();
        enc.last_player_action = None;
        enc.last_enemy_action = None;

        match cmd {
            BattleCommand::Flee => {
                enc.outcome = EncounterOutcome::Fled;
                enc.last_player_action = Some(BattleActionEvent {
                    actor_is_player: true,
                    kind: BattleActionKind::Flee,
                    attack_style: BattleAttackStyle::PhysicalSlam,
                    move_name: "Flee".into(),
                    element: "Gale".into(),
                    damage: 0,
                    effectiveness: 1.0,
                    healed_hp: 0,
                    captured: false,
                });
                enc.last_log
                    .push(format!("Got away safely from {}!", enc.enemy_kin.name));
                return Ok(enc);
            }
            BattleCommand::SwitchKin(target_idx) => {
                let switched = self
                    .player_rosters
                    .get(&player_id)
                    .and_then(|r| r.get(target_idx).cloned());
                let Some(next_kin) = switched else {
                    enc.last_log.push("Invalid Kin slot to switch to!".into());
                    self.active_encounters.insert(player_id, enc.clone());
                    return Ok(enc);
                };
                if target_idx == enc.active_roster_index {
                    enc.last_log
                        .push(format!("{} is already in battle!", enc.player_kin.name));
                    self.active_encounters.insert(player_id, enc.clone());
                    return Ok(enc);
                }
                if next_kin.hp == 0 {
                    enc.last_log
                        .push(format!("{} has no HP left!", next_kin.name));
                    self.active_encounters.insert(player_id, enc.clone());
                    return Ok(enc);
                }
                // Save outgoing Kin state back to roster
                if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                    if let Some(slot) = roster.get_mut(enc.active_roster_index) {
                        *slot = enc.player_kin.clone();
                    }
                }
                enc.active_roster_index = target_idx;
                enc.player_kin = next_kin.clone();
                self.player_partner_roster_idx.insert(player_id, target_idx);
                enc.last_player_action = Some(BattleActionEvent {
                    actor_is_player: true,
                    kind: BattleActionKind::Switch,
                    attack_style: BattleAttackStyle::EnergyVortex,
                    move_name: format!("Go, {}!", next_kin.name),
                    element: next_kin
                        .elements
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "Aether".into()),
                    damage: 0,
                    effectiveness: 1.0,
                    healed_hp: 0,
                    captured: false,
                });
                enc.last_log.push(format!(
                    "Switched to {} (Lv.{}, {})!",
                    next_kin.name,
                    next_kin.level,
                    next_kin.nature.label()
                ));
            }
            BattleCommand::UseHealItem => {
                let heal_items: [(&str, &str, u32); 5] = [
                    ("aetherwork:aether_elixir", "Aether Elixir", 60),
                    ("aetherwork:vitality_salve", "Vitality Salve", 42),
                    ("aetherwork:frost_berry", "Frost Berry", 24),
                    ("aetherwork:sun_wheat_sheaf", "Sun Wheat Sheaf", 18),
                    ("aetherwork:aetherbloom", "Azure Aetherbloom", 14),
                ];
                let mut used: Option<(&str, u32)> = None;
                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                    for &(item_id, label, amt) in &heal_items {
                        if inv.consume_item(item_id, 1) {
                            used = Some((label, amt));
                            self.dirty_inventory_players.insert(player_id);
                            break;
                        }
                    }
                }
                let Some((label, amt)) = used else {
                    enc.last_log.push(
                        "No healing items (Elixir / Salve / Frost Berry / Sun Wheat Sheaf / Aetherbloom) in bag!".into(),
                    );
                    self.active_encounters.insert(player_id, enc.clone());
                    return Ok(enc);
                };
                let before = enc.player_kin.hp;
                enc.player_kin.hp = (enc.player_kin.hp + amt).min(enc.player_kin.max_hp);
                let healed = enc.player_kin.hp.saturating_sub(before);
                enc.player_kin.add_friendliness(2);
                enc.last_player_action = Some(BattleActionEvent {
                    actor_is_player: true,
                    kind: BattleActionKind::Heal,
                    attack_style: BattleAttackStyle::EnergyVortex,
                    move_name: label.into(),
                    element: "Flora".into(),
                    damage: 0,
                    effectiveness: 1.0,
                    healed_hp: healed,
                    captured: false,
                });
                enc.last_log.push(format!(
                    "Used {}! {} recovered {} HP and feels happier!",
                    label, enc.player_kin.name, healed
                ));
            }
            BattleCommand::ThrowCaptureOrb => {
                let consumed = self
                    .player_inventories
                    .get_mut(&player_id)
                    .map(|inv| inv.consume_item("aetherwork:aether_orb", 1))
                    .unwrap_or(false);
                if !consumed {
                    enc.last_log
                        .push("No Aether Orbs to power a Kin scan!".to_string());
                    self.active_encounters.insert(player_id, enc.clone());
                    return Ok(enc);
                }
                self.dirty_inventory_players.insert(player_id);

                let hp_factor =
                    1.0 - (enc.enemy_kin.hp as f32 / enc.enemy_kin.max_hp.max(1) as f32) * 0.65;
                let catch_prob = ((enc.enemy_kin.catch_rate as f32 / 255.0) * hp_factor * 1.45)
                    .clamp(0.12, 0.95);
                let roll = (self.rng.next_u32() % 1000) as f32 / 1000.0;
                if roll <= catch_prob {
                    enc.outcome = EncounterOutcome::Captured;
                    enc.last_player_action = Some(BattleActionEvent {
                        actor_is_player: true,
                        kind: BattleActionKind::ThrowOrb,
                        attack_style: BattleAttackStyle::EnergyStream,
                        move_name: "Resonance Scan".into(),
                        element: "Aether".into(),
                        damage: 0,
                        effectiveness: 1.0,
                        healed_hp: 0,
                        captured: true,
                    });
                    enc.last_log.push(format!(
                        "Scan complete! Synced {} (Lv.{}, {}) to your roster.",
                        enc.enemy_kin.name,
                        enc.enemy_kin.level,
                        enc.enemy_kin.nature.label()
                    ));
                    self.wild_kin.retain(|w| w.id != enc.wild_entity_id);
                    if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                        if let Some(slot) = roster.get_mut(enc.active_roster_index) {
                            enc.player_kin.add_friendliness(2);
                            *slot = enc.player_kin.clone();
                        }
                        let mut captured = enc.enemy_kin.clone();
                        captured.hp = captured.max_hp;
                        roster.push(captured);
                    }
                    return Ok(enc);
                } else {
                    enc.last_player_action = Some(BattleActionEvent {
                        actor_is_player: true,
                        kind: BattleActionKind::ThrowOrb,
                        attack_style: BattleAttackStyle::EnergyStream,
                        move_name: "Resonance Scan".into(),
                        element: "Aether".into(),
                        damage: 0,
                        effectiveness: 1.0,
                        healed_hp: 0,
                        captured: false,
                    });
                    enc.last_log.push(format!(
                        "Resonance scan incomplete! {} resisted sync.",
                        enc.enemy_kin.name
                    ));
                }
            }
            BattleCommand::UseMove(move_idx) => {
                let move_id = enc
                    .player_kin
                    .moves
                    .get(move_idx)
                    .or_else(|| enc.player_kin.moves.first())
                    .cloned()
                    .unwrap_or_else(|| "aetherwork:cinder_claw".into());
                let move_def = self.pack_moves.get(&move_id);
                let move_el = move_def
                    .map(|m| m.element.clone())
                    .or_else(|| enc.player_kin.elements.first().cloned())
                    .unwrap_or_else(|| "Beast".into());
                let (base_dmg, eff, mname) =
                    compute_move_damage(&enc.player_kin, &enc.enemy_kin, move_def);
                // High friendliness grants up to +15% bond bonus damage!
                let bond_mult = 1.0 + (enc.player_kin.friendliness as f32 / 100.0) * 0.15;
                let dmg = ((base_dmg as f32) * bond_mult).round().max(1.0) as u32;
                enc.enemy_kin.hp = enc.enemy_kin.hp.saturating_sub(dmg);
                let move_cat = move_def.map(|m| m.category.as_str()).unwrap_or("Physical");
                let attack_style = BattleAttackStyle::from_move(&mname, move_cat);
                enc.last_player_action = Some(BattleActionEvent {
                    actor_is_player: true,
                    kind: BattleActionKind::Attack,
                    attack_style,
                    move_name: mname.clone(),
                    element: move_el,
                    damage: dmg,
                    effectiveness: eff,
                    healed_hp: 0,
                    captured: false,
                });
                let eff_note = if eff > 1.05 {
                    " (Super effective!)"
                } else if eff < 0.95 {
                    " (Resisted)"
                } else {
                    ""
                };
                enc.last_log.push(format!(
                    "{} used {} for {} dmg{}!",
                    enc.player_kin.name, mname, dmg, eff_note
                ));

                if enc.enemy_kin.hp == 0 {
                    enc.outcome = EncounterOutcome::Victory;
                    let xp_gain = enc.enemy_kin.level * 12;
                    let leveled = enc.player_kin.grant_xp(xp_gain);
                    enc.player_kin.add_friendliness(3);
                    enc.last_log.push(format!(
                        "Wild {} fainted! {} gained {} XP{}",
                        enc.enemy_kin.name,
                        enc.player_kin.name,
                        xp_gain,
                        if leveled { " and leveled up!" } else { "!" }
                    ));
                    self.wild_kin.retain(|w| w.id != enc.wild_entity_id);
                    if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                        if let Some(slot) = roster.get_mut(enc.active_roster_index) {
                            *slot = enc.player_kin.clone();
                        }
                    }
                    return Ok(enc);
                }
            }
        }

        // Enemy counter-attack
        let enemy_move_idx = (self.rng.next_u32() as usize) % enc.enemy_kin.moves.len().max(1);
        let enemy_move_id = enc
            .enemy_kin
            .moves
            .get(enemy_move_idx)
            .cloned()
            .unwrap_or_else(|| "aetherwork:arc_spark".into());
        let enemy_move_def = self.pack_moves.get(&enemy_move_id);
        let enemy_el = enemy_move_def
            .map(|m| m.element.clone())
            .or_else(|| enc.enemy_kin.elements.first().cloned())
            .unwrap_or_else(|| "Beast".into());
        let (edmg, eeff, emname) =
            compute_move_damage(&enc.enemy_kin, &enc.player_kin, enemy_move_def);
        enc.player_kin.hp = enc.player_kin.hp.saturating_sub(edmg);
        let enemy_cat = enemy_move_def
            .map(|m| m.category.as_str())
            .unwrap_or("Physical");
        let enemy_style = BattleAttackStyle::from_move(&emname, enemy_cat);
        enc.last_enemy_action = Some(BattleActionEvent {
            actor_is_player: false,
            kind: BattleActionKind::Attack,
            attack_style: enemy_style,
            move_name: emname.clone(),
            element: enemy_el,
            damage: edmg,
            effectiveness: eeff,
            healed_hp: 0,
            captured: false,
        });
        enc.last_log.push(format!(
            "Wild {} used {} for {} dmg! ({} HP: {}/{})",
            enc.enemy_kin.name,
            emname,
            edmg,
            enc.player_kin.name,
            enc.player_kin.hp,
            enc.player_kin.max_hp
        ));

        if let Some(w) = self
            .wild_kin
            .iter_mut()
            .find(|w| w.id == enc.wild_entity_id)
        {
            w.hp = enc.enemy_kin.hp;
        }
        if let Some(roster) = self.player_rosters.get_mut(&player_id) {
            if let Some(slot) = roster.get_mut(enc.active_roster_index) {
                *slot = enc.player_kin.clone();
            }
        }

        if enc.player_kin.hp == 0 {
            let fainted_name = enc.player_kin.name.clone();
            let next_healthy = self.player_rosters.get(&player_id).and_then(|roster| {
                roster
                    .iter()
                    .enumerate()
                    .find(|(idx, k)| *idx != enc.active_roster_index && k.hp > 0)
                    .map(|(idx, k)| (idx, k.clone()))
            });
            if let Some((next_idx, next_kin)) = next_healthy {
                enc.active_roster_index = next_idx;
                enc.player_kin = next_kin.clone();
                enc.last_log.push(format!(
                    "{fainted_name} fainted! Go, {} (Lv.{})!",
                    next_kin.name, next_kin.level
                ));
            } else {
                enc.outcome = EncounterOutcome::Defeat;
                enc.last_log.push(format!(
                    "{fainted_name} fainted and retreated to the outpost!"
                ));
                if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                    for slot in roster.iter_mut() {
                        if slot.hp == 0 {
                            slot.hp = slot.max_hp;
                        }
                    }
                }
                return Ok(enc);
            }
        }

        enc.turn += 1;
        self.active_encounters.insert(player_id, enc.clone());
        Ok(enc)
    }

    /// Returns the currently selected partner `KinInstance` from `player_id`'s roster.
    pub fn active_partner_kin_instance(&self, player_id: u64) -> Option<&KinInstance> {
        let roster = self.player_rosters.get(&player_id)?;
        if roster.is_empty() {
            return None;
        }
        let idx = self
            .player_partner_roster_idx
            .get(&player_id)
            .copied()
            .unwrap_or(0)
            .min(roster.len() - 1);
        roster.get(idx)
    }

    /// Returns the `KinRideCapability` of `player_id`'s currently mounted Kin (or `None`).
    pub fn player_mount_capability(&self, player_id: u64) -> KinRideCapability {
        let Some(&mounted_uid) = self.player_mounts.get(&player_id) else {
            return KinRideCapability::None;
        };
        self.player_rosters
            .get(&player_id)
            .and_then(|r| r.iter().find(|k| k.uid == mounted_uid))
            .map(KinInstance::ride_capability)
            .unwrap_or(KinRideCapability::None)
    }

    /// Summons or recalls `player_id`'s active partner Kin in the overworld, returning `(is_summoned, message)`.
    pub fn toggle_partner_summon(&mut self, player_id: u64) -> Result<(bool, String), String> {
        self.ensure_player_profile(player_id);
        let currently = self
            .player_partner_summoned
            .get(&player_id)
            .copied()
            .unwrap_or(true);
        let next = !currently;
        if next {
            if let Some(kin) = self.active_partner_kin_instance(player_id) {
                if kin.hp == 0 {
                    let msg = format!(
                        "{} is fainted and needs healing before being sent out!",
                        kin.name
                    );
                    self.last_player_feedback.insert(player_id, msg.clone());
                    return Err(msg);
                }
            }
        }
        self.player_partner_summoned.insert(player_id, next);
        if !next {
            self.player_mounts.remove(&player_id);
            let name = self
                .partner_kin
                .remove(&player_id)
                .map(|p| p.name)
                .unwrap_or_else(|| "Partner Kin".into());
            let msg = format!("Recalled {} to your roster.", name);
            self.last_player_feedback.insert(player_id, msg.clone());
            Ok((false, msg))
        } else {
            let name = self
                .active_partner_kin_instance(player_id)
                .map(|k| k.name.clone())
                .unwrap_or_else(|| "Partner Kin".into());
            let msg = format!("Sent out {} to walk beside you!", name);
            self.last_player_feedback.insert(player_id, msg.clone());
            Ok((true, msg))
        }
    }

    /// Selects `roster_index` as `player_id`'s active partner Kin and summons it.
    pub fn set_active_partner(
        &mut self,
        player_id: u64,
        roster_index: usize,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let roster = self
            .player_rosters
            .get(&player_id)
            .ok_or_else(|| "Missing roster".to_string())?;
        let kin = roster
            .get(roster_index)
            .ok_or_else(|| "Invalid Kin roster slot".to_string())?;
        let name = kin.name.clone();
        let nature = kin.nature.label();
        let ride = kin.ride_capability();
        let alive = kin.hp > 0;
        let friendliness = kin.friendliness;
        self.player_partner_roster_idx
            .insert(player_id, roster_index);
        self.player_partner_summoned.insert(player_id, alive);
        self.player_mounts.remove(&player_id);
        self.partner_kin.remove(&player_id);
        let msg = if !alive {
            format!("Active Partner: {} (fainted — heal to send out)", name)
        } else if ride.is_rideable() {
            format!(
                "Active Partner: {} ({}, ♥{}, {})",
                name,
                nature,
                friendliness,
                ride.label()
            )
        } else {
            format!("Active Partner: {} ({}, ♥{})", name, nature, friendliness)
        };
        self.last_player_feedback.insert(player_id, msg.clone());
        Ok(msg)
    }

    /// Pets/interacts with `player_id`'s active partner Kin, boosting friendliness and restoring HP.
    pub fn interact_partner(&mut self, player_id: u64) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let idx = self
            .player_partner_roster_idx
            .get(&player_id)
            .copied()
            .unwrap_or(0);
        let roster = self
            .player_rosters
            .get_mut(&player_id)
            .ok_or_else(|| "Missing roster".to_string())?;
        if roster.is_empty() {
            return Err("No Kin in roster".into());
        }
        let idx = idx.min(roster.len() - 1);
        let kin = &mut roster[idx];
        kin.add_friendliness(5);
        kin.hp = (kin.hp + (kin.max_hp / 5).max(3)).min(kin.max_hp);
        let reaction = match kin.nature {
            KinNature::Brave => "stands proudly at attention!",
            KinNature::Curious => "tilts its head and sniffs around eagerly!",
            KinNature::Gentle => "nuzzles your hand warmly!",
            KinNature::Swift => "hops excitedly in a quick circle!",
            KinNature::Guardian => "rumbles softly and watches the horizon!",
            KinNature::Playful => "wags and bounds joyfully!",
            KinNature::Stoic => "gives a calm, appreciative nod.",
            KinNature::Fierce => "flexes fiercely, ready for action!",
        };
        let msg = format!("Petted {} (♥{}): {}", kin.name, kin.friendliness, reaction);
        let friendliness = kin.friendliness;
        let hp = kin.hp;
        if let Some(p) = self.partner_kin.get_mut(&player_id) {
            p.friendliness = friendliness;
            p.hp = hp;
            p.action_state = PartnerActionState::Cheering;
            p.last_action_text = Some(msg.clone());
        }
        self.last_player_feedback.insert(player_id, msg.clone());
        Ok(msg)
    }

    /// Mounts or dismounts `player_id`'s active partner Kin if its effective size supports riding.
    pub fn toggle_mount_partner(
        &mut self,
        player_id: u64,
    ) -> Result<(Option<KinRideCapability>, String), String> {
        self.ensure_player_profile(player_id);
        if self.active_encounters.contains_key(&player_id) {
            return Err("Cannot mount while in a Kin battle!".into());
        }
        if let Some(uid) = self.player_mounts.remove(&player_id) {
            let name = self
                .player_rosters
                .get(&player_id)
                .and_then(|r| r.iter().find(|k| k.uid == uid))
                .map(|k| k.name.clone())
                .unwrap_or_else(|| "Partner Kin".into());
            if let Some(p) = self.partner_kin.get_mut(&player_id) {
                p.action_state = PartnerActionState::Following;
            }
            let msg = format!("Dismounted {}.", name);
            self.last_player_feedback.insert(player_id, msg.clone());
            return Ok((None, msg));
        }

        let Some(kin) = self.active_partner_kin_instance(player_id).cloned() else {
            return Err("No active partner Kin to mount!".into());
        };
        if kin.hp == 0 {
            let msg = format!("{} is fainted and cannot be mounted!", kin.name);
            self.last_player_feedback.insert(player_id, msg.clone());
            return Err(msg);
        }
        let cap = kin.ride_capability();
        if !cap.is_rideable() {
            let msg = format!(
                "{} is too small to ride (size {:.2}x; need >= 1.22x)!",
                kin.name,
                kin.effective_size_scale()
            );
            self.last_player_feedback.insert(player_id, msg.clone());
            return Err(msg);
        }
        self.player_partner_summoned.insert(player_id, true);
        self.player_mounts.insert(player_id, kin.uid);
        let mode_hint = match cap {
            KinRideCapability::Fly => "FLY (Space ascend / Shift descend)",
            KinRideCapability::SwimDive => "SWIM & DIVE (Space surface / Shift dive)",
            KinRideCapability::Swim => "SWIM (fast water travel)",
            KinRideCapability::Ground => "RIDE (fast ground gallop)",
            KinRideCapability::None => "",
        };
        let msg = format!("Mounted {}! [{}]", kin.name, mode_hint);
        self.last_player_feedback.insert(player_id, msg.clone());
        Ok((Some(cap), msg))
    }

    /// Updates all summoned overworld partner Kin each tick: mount synchronization, follow positioning,
    /// lava damage/panic escape, autonomous defense against aggressive wild Kin, and nature-based foraging.
    fn tick_partner_kin(&mut self) {
        let player_ids: Vec<u64> = self.players.keys().copied().collect();
        // Clean up partners for disconnected players
        self.partner_kin
            .retain(|pid, _| self.players.contains_key(pid));
        self.player_mounts
            .retain(|pid, _| self.players.contains_key(pid));

        let pack_biomes_taken = std::mem::take(&mut self.pack_biomes);
        let biomes: &[BiomeDefPack] = if pack_biomes_taken.is_empty() {
            builtin_biomes()
        } else {
            &pack_biomes_taken
        };

        for pid in player_ids {
            let summoned = self
                .player_partner_summoned
                .get(&pid)
                .copied()
                .unwrap_or(true);
            if !summoned || self.active_encounters.contains_key(&pid) {
                self.partner_kin.remove(&pid);
                continue;
            }
            let Some((player_pos, player_yaw)) = self.players.get(&pid).map(|p| (p.pos, p.yaw))
            else {
                continue;
            };
            let Some(kin) = self.active_partner_kin_instance(pid).cloned() else {
                self.partner_kin.remove(&pid);
                continue;
            };
            if kin.hp == 0 {
                self.player_mounts.remove(&pid);
                self.partner_kin.remove(&pid);
                self.player_partner_summoned.insert(pid, false);
                self.dirty_inventory_players.insert(pid);
                continue;
            }
            let mounted = self.player_mounts.get(&pid).copied() == Some(kin.uid);
            let primary_el = kin
                .elements
                .first()
                .cloned()
                .unwrap_or_else(|| "Beast".into());
            let secondary_el = kin.elements.get(1).cloned();
            let eff_scale = kin.effective_size_scale();
            let ride_cap = kin.ride_capability();
            let can_fly = kin_can_fly(&kin.species_id, kin.body_archetype);
            let can_swim = kin_can_swim(&kin.species_id, &primary_el, kin.body_archetype);
            let lava_tolerant = kin_is_lava_tolerant(&primary_el, secondary_el.as_deref());

            // Spawn or refresh partner entity if species/uid changed
            let needs_spawn = self
                .partner_kin
                .get(&pid)
                .map(|p| p.kin_uid != kin.uid)
                .unwrap_or(true);
            if needs_spawn {
                let spawn_x = player_pos[0] - player_yaw.sin() * 2.2 + 1.1;
                let spawn_z = player_pos[2] - player_yaw.cos() * 2.2 + 0.9;
                let spawn_y = (player_pos[1] - PLAYER_EYE_HEIGHT).max(1.0);
                let mut init_pos = [spawn_x, spawn_y, spawn_z];
                let bad_wall = is_block_collidable(self.get_block(
                    init_pos[0].floor() as i32,
                    init_pos[1].floor() as i32,
                    init_pos[2].floor() as i32,
                ));
                let bad_lava =
                    !lava_tolerant && self.is_pos_in_lava_hazard(init_pos) != (false, false);
                if bad_wall || bad_lava {
                    init_pos = self
                        .find_lava_escape_target(init_pos, can_fly, can_swim, biomes)
                        .unwrap_or([
                            player_pos[0],
                            (player_pos[1] - PLAYER_EYE_HEIGHT).max(1.0),
                            player_pos[2],
                        ]);
                }
                self.partner_kin.insert(
                    pid,
                    PartnerKinEntity {
                        owner_player_id: pid,
                        kin_uid: kin.uid,
                        species_id: kin.species_id.clone(),
                        name: kin.name.clone(),
                        primary_element: primary_el.clone(),
                        secondary_element: secondary_el.clone(),
                        body_archetype: kin.body_archetype,
                        size_scale: eff_scale,
                        nature: kin.nature,
                        friendliness: kin.friendliness,
                        level: kin.level,
                        hp: kin.hp,
                        max_hp: kin.max_hp,
                        pos: init_pos,
                        yaw: player_yaw,
                        behavior: if can_fly {
                            KinBehavior::Flying
                        } else {
                            KinBehavior::Walking
                        },
                        action_state: PartnerActionState::Following,
                        ride_capability: ride_cap,
                        attack_anim_ticks: 0,
                        last_action_text: None,
                    },
                );
            }

            // Sync stats & decrement cooldowns
            let cd = self.partner_action_cooldowns.entry(pid).or_insert(40);
            if *cd > 0 {
                *cd -= 1;
            }
            let current_cd = *cd;

            let Some(mut partner) = self.partner_kin.remove(&pid) else {
                continue;
            };
            partner.level = kin.level;
            partner.hp = kin.hp;
            partner.max_hp = kin.max_hp;
            partner.friendliness = kin.friendliness;
            partner.nature = kin.nature;
            partner.size_scale = eff_scale;
            partner.ride_capability = ride_cap;
            if partner.attack_anim_ticks > 0 {
                partner.attack_anim_ticks -= 1;
            }

            let player_feet = [
                player_pos[0],
                player_pos[1] - PLAYER_EYE_HEIGHT,
                player_pos[2],
            ];
            let target_x_catch = player_feet[0] - player_yaw.sin() * 2.1 + player_yaw.cos() * 1.0;
            let target_z_catch = player_feet[2] - player_yaw.cos() * 2.1 - player_yaw.sin() * 1.0;
            if mounted {
                // Sync mounted position before checking lava hazards so checks use live rider coords.
                partner.pos = [
                    player_feet[0],
                    (player_feet[1] - 0.15).max(0.0),
                    player_feet[2],
                ];
            } else {
                let p_dist =
                    (player_feet[0] - partner.pos[0]).hypot(player_feet[2] - partner.pos[2]);
                if p_dist > 26.0 || (player_feet[1] - partner.pos[1]).abs() > 22.0 {
                    let catch_pos = [target_x_catch, player_feet[1].max(1.0), target_z_catch];
                    let safe_pos = if !lava_tolerant
                        && self.is_pos_in_lava_hazard(catch_pos) != (false, false)
                    {
                        self.find_lava_escape_target(catch_pos, can_fly, can_swim, biomes)
                            .unwrap_or([player_feet[0], player_feet[1].max(1.0), player_feet[2]])
                    } else {
                        catch_pos
                    };
                    partner.pos = safe_pos;
                    partner.yaw =
                        (player_feet[2] - safe_pos[2]).atan2(player_feet[0] - safe_pos[0]);
                    partner.action_state = PartnerActionState::Following;
                    partner.behavior = if can_fly {
                        KinBehavior::Flying
                    } else {
                        KinBehavior::Walking
                    };
                }
            }

            // 0. Lava hazard check (non-Fire/non-Stone partners take damage, panic, and escape!)
            let (in_lava, on_magma) = self.is_pos_in_lava_hazard(partner.pos);
            if !lava_tolerant && (in_lava || on_magma) {
                let was_panicking = partner.action_state == PartnerActionState::Panicking;
                let interval = if in_lava { 12 } else { 18 };
                if self.tick_count.is_multiple_of(interval) {
                    let dmg = if in_lava {
                        (partner.max_hp / 8).max(2)
                    } else {
                        1
                    };
                    let mut recalled = false;
                    if let Some(roster) = self.player_rosters.get_mut(&pid) {
                        if let Some(slot) = roster.iter_mut().find(|k| k.uid == kin.uid) {
                            slot.hp = slot.hp.saturating_sub(dmg);
                            partner.hp = slot.hp;
                            recalled = slot.hp == 0;
                        }
                    } else {
                        partner.hp = partner.hp.saturating_sub(dmg);
                        recalled = partner.hp == 0;
                    }
                    self.dirty_inventory_players.insert(pid);
                    if recalled {
                        self.player_partner_summoned.insert(pid, false);
                        self.player_mounts.remove(&pid);
                        let msg = format!(
                            "{} was scorched by lava and recalled to its orb!",
                            partner.name
                        );
                        self.last_player_feedback.insert(pid, msg);
                        continue;
                    }
                }
                if !was_panicking {
                    let msg = format!("{} is panicking in lava!", partner.name);
                    partner.last_action_text = Some(msg.clone());
                    self.last_player_feedback.insert(pid, msg);
                }
                if !mounted {
                    partner.action_state = PartnerActionState::Panicking;
                    partner.behavior = KinBehavior::Panicking;
                    if let Some(target) =
                        self.find_lava_escape_target(partner.pos, can_fly, can_swim, biomes)
                    {
                        let dx = target[0] - partner.pos[0];
                        let dy = target[1] - partner.pos[1];
                        let dz = target[2] - partner.pos[2];
                        let hdist = dx.hypot(dz).max(0.001);
                        let step = 0.30_f32.min(hdist);
                        partner.yaw = dz.atan2(dx);
                        let nx = partner.pos[0] + (dx / hdist) * step;
                        let nz = partner.pos[2] + (dz / hdist) * step;
                        let climb = if can_fly || dy > 0.05 || in_lava {
                            0.34
                        } else {
                            0.18
                        };
                        let ny = partner.pos[1] + dy.clamp(-0.22, climb);
                        if !is_block_collidable(self.get_block(
                            nx.floor() as i32,
                            ny.floor() as i32,
                            nz.floor() as i32,
                        )) {
                            partner.pos = [nx, ny, nz];
                        } else if !is_block_collidable(self.get_block(
                            partner.pos[0].floor() as i32,
                            (partner.pos[1] + 0.30).floor() as i32,
                            partner.pos[2].floor() as i32,
                        )) {
                            partner.pos[1] =
                                (partner.pos[1] + 0.30).min((CHUNK_SIZE_Y as f32) - 4.0);
                        }
                    } else if in_lava {
                        let px = partner.pos[0].floor() as i32;
                        let py = partner.pos[1].floor() as i32;
                        let pz = partner.pos[2].floor() as i32;
                        if is_lava_block(self.get_block(px, py, pz))
                            && !is_block_collidable(self.get_block(px, py + 1, pz))
                        {
                            partner.pos[1] =
                                (partner.pos[1] + 0.30).min((CHUNK_SIZE_Y as f32) - 4.0);
                        }
                    }
                    self.partner_kin.insert(pid, partner);
                    continue;
                }
            }

            if mounted {
                // Mounted: lock partner directly beneath rider facing rider yaw
                partner.pos = [
                    player_feet[0],
                    (player_feet[1] - 0.15).max(0.0),
                    player_feet[2],
                ];
                partner.yaw = player_yaw;
                partner.action_state = if !lava_tolerant && (in_lava || on_magma) {
                    PartnerActionState::Panicking
                } else {
                    PartnerActionState::Mounted
                };
                let in_water = is_water_block(self.get_block(
                    player_feet[0].floor() as i32,
                    (player_feet[1] + 0.3).floor() as i32,
                    player_feet[2].floor() as i32,
                ));
                partner.behavior = if !lava_tolerant && (in_lava || on_magma) {
                    KinBehavior::Panicking
                } else if in_water && ride_cap.can_swim() {
                    KinBehavior::Swimming
                } else if ride_cap.can_fly()
                    && !is_block_collidable(self.get_block(
                        player_feet[0].floor() as i32,
                        (player_feet[1] - 0.5).floor() as i32,
                        player_feet[2].floor() as i32,
                    ))
                {
                    KinBehavior::Flying
                } else {
                    KinBehavior::Walking
                };
                // Bonding while riding together
                if self.tick_count % 400 == 0 {
                    if let Some(roster) = self.player_rosters.get_mut(&pid) {
                        if let Some(slot) = roster.iter_mut().find(|k| k.uid == kin.uid) {
                            slot.add_friendliness(1);
                            partner.friendliness = slot.friendliness;
                        }
                    }
                }
                self.partner_kin.insert(pid, partner);
                continue;
            }

            // 1. Defend trainer: scan for nearby aggressive wild Kin
            let combat_range =
                (9.5 + (kin.friendliness as f32) * 0.07) * kin.nature.combat_affinity();
            let mut threat: Option<(usize, f32)> = None;
            for (w_idx, wk) in self.wild_kin.iter().enumerate() {
                if wk.disposition != KinDisposition::Aggressive {
                    continue;
                }
                if self
                    .active_encounters
                    .values()
                    .any(|e| e.wild_entity_id == wk.id)
                {
                    continue;
                }
                let d_player = (wk.pos[0] - player_feet[0]).hypot(wk.pos[2] - player_feet[2]);
                if d_player <= combat_range && (wk.pos[1] - player_feet[1]).abs() <= 14.0
                    && threat.map(|(_, best)| d_player < best).unwrap_or(true) {
                        threat = Some((w_idx, d_player));
                    }
            }

            if let Some((w_idx, _)) = threat {
                let wpos = self.wild_kin[w_idx].pos;
                let dx = wpos[0] - partner.pos[0];
                let dz = wpos[2] - partner.pos[2];
                let dist = dx.hypot(dz);
                partner.yaw = dz.atan2(dx);
                partner.action_state = PartnerActionState::Attacking;
                if dist > 2.2 {
                    let step =
                        (0.34 * kin.nature.combat_affinity().clamp(0.85, 1.35)).min(dist - 1.4);
                    let nx = partner.pos[0] + (dx / dist) * step;
                    let nz = partner.pos[2] + (dz / dist) * step;
                    let ny = if can_fly {
                        partner.pos[1] + ((wpos[1] + 0.8 - partner.pos[1]) * 0.18)
                    } else if let Some((gy, _)) = self.find_kin_footprint_ground_y(
                        nx,
                        partner.pos[1],
                        nz,
                        partner.size_scale,
                        biomes,
                    ) {
                        gy as f32
                    } else {
                        partner.pos[1]
                    };
                    if lava_tolerant || self.is_pos_in_lava_hazard([nx, ny, nz]) == (false, false) {
                        partner.pos = [nx, ny, nz];
                    }
                    partner.behavior = if can_fly {
                        KinBehavior::Flying
                    } else {
                        KinBehavior::Stalking
                    };
                } else if current_cd == 0 {
                    // Strike the aggressive wild Kin!
                    let base_dmg = ((kin.attack.max(kin.sp_attack) as f32) * 0.45
                        + (kin.level as f32) * 0.85)
                        * kin.nature.combat_affinity()
                        * (1.0 + (kin.friendliness as f32 / 100.0) * 0.25);
                    let dmg = base_dmg.round().max(3.0) as u32;
                    self.wild_kin[w_idx].hp = self.wild_kin[w_idx].hp.saturating_sub(dmg);
                    partner.attack_anim_ticks = 14;
                    let wname = self.wild_kin[w_idx].name.clone();
                    let defeated = self.wild_kin[w_idx].hp == 0;
                    if defeated {
                        let wlevel = self.wild_kin[w_idx].level;
                        self.wild_kin.remove(w_idx);
                        let xp = (wlevel * 8).max(6);
                        if let Some(roster) = self.player_rosters.get_mut(&pid) {
                            if let Some(slot) = roster.iter_mut().find(|k| k.uid == kin.uid) {
                                let lvl_up = slot.grant_xp(xp);
                                slot.add_friendliness(2);
                                partner.friendliness = slot.friendliness;
                                partner.level = slot.level;
                                let msg = format!(
                                    "{} defended you and defeated wild {} (+{} XP{})!",
                                    partner.name,
                                    wname,
                                    xp,
                                    if lvl_up { ", LEVEL UP!" } else { "" }
                                );
                                partner.last_action_text = Some(msg.clone());
                                self.last_player_feedback.insert(pid, msg);
                            }
                        }
                    } else {
                        let msg = format!(
                            "{} struck aggressive {} for {} dmg!",
                            partner.name, wname, dmg
                        );
                        partner.last_action_text = Some(msg);
                    }
                    self.partner_action_cooldowns.insert(pid, 24);
                }
                self.partner_kin.insert(pid, partner);
                continue;
            }

            // 2. Cheer / heal trainer when hurt & friendly
            if current_cd == 0 && kin.friendliness >= 25 {
                let needs_heal = self
                    .player_health
                    .get(&pid)
                    .map(|h| h.hp > 0.0 && h.hp < h.max_hp * 0.85)
                    .unwrap_or(false);
                if needs_heal {
                    let heal = (8.0
                        * kin.nature.support_affinity()
                        * (1.0 + (kin.friendliness as f32 / 100.0) * 0.5))
                        .round();
                    if let Some(h) = self.player_health.get_mut(&pid) {
                        h.hp = (h.hp + heal).min(h.max_hp);
                    }
                    partner.action_state = PartnerActionState::Cheering;
                    let msg = format!(
                        "{} cheered you on and restored {:.0} HP!",
                        partner.name, heal
                    );
                    partner.last_action_text = Some(msg.clone());
                    self.last_player_feedback.insert(pid, msg);
                    let next_cd = (260.0 / kin.nature.support_affinity()).round() as u32;
                    self.partner_action_cooldowns.insert(pid, next_cd.max(120));
                    self.partner_kin.insert(pid, partner);
                    continue;
                }
            }

            // 3. Forage / search for items for trainer (scaled by Nature & Friendliness)
            if current_cd == 0 {
                let forage_table: &[(&str, &str, u8)] = &[
                    ("aetherwork:aetherbloom", "Aetherbloom", 0),
                    ("aetherwork:sun_wheat_sheaf", "Sun Wheat Sheaf", 0),
                    ("aetherwork:frost_berry", "Frost Berry", 15),
                    ("aetherwork:raw_copper", "Raw Copper", 25),
                    ("aetherwork:raw_iron", "Raw Iron", 45),
                    ("aetherwork:aether_crystal", "Aether Crystal", 65),
                    ("aetherwork:aether_orb", "Aether Orb", 80),
                ];
                let eligible: Vec<&(&str, &str, u8)> = forage_table
                    .iter()
                    .filter(|&&(_, _, min_f)| kin.friendliness >= min_f)
                    .collect();
                if !eligible.is_empty() {
                    let pick = eligible[(self.rng.next_u32() as usize) % eligible.len()];
                    if let Some(inv) = self.player_inventories.get_mut(&pid) {
                        inv.add_item(pick.0, 1);
                        self.dirty_inventory_players.insert(pid);
                    }
                    if let Some(roster) = self.player_rosters.get_mut(&pid) {
                        if let Some(slot) = roster.iter_mut().find(|k| k.uid == kin.uid) {
                            slot.add_friendliness(1);
                            partner.friendliness = slot.friendliness;
                        }
                    }
                    partner.action_state = PartnerActionState::Foraging;
                    partner.behavior = KinBehavior::Feeding;
                    let msg = format!(
                        "{} ({}) searched the area and found 1x {}!",
                        partner.name,
                        partner.nature.label(),
                        pick.1
                    );
                    partner.last_action_text = Some(msg.clone());
                    self.last_player_feedback.insert(pid, msg);
                    // Cooldown: ~20s–36s, faster for Curious/Playful & high friendliness
                    let base_cd = 520.0 - (kin.friendliness as f32) * 2.2;
                    let next_cd =
                        (base_cd / kin.nature.forage_affinity()).clamp(180.0, 640.0) as u32;
                    self.partner_action_cooldowns.insert(pid, next_cd);
                }
            }

            // 4. Smoothly follow trainer with hysteresis (stay put when only looking around!)
            let player_dx = player_feet[0] - partner.pos[0];
            let player_dz = player_feet[2] - partner.pos[2];
            let player_dist = player_dx.hypot(player_dz);
            let target_x = player_feet[0] - player_yaw.sin() * 2.1 + player_yaw.cos() * 1.0;
            let target_z = player_feet[2] - player_yaw.cos() * 2.1 - player_yaw.sin() * 1.0;
            let dx = target_x - partner.pos[0];
            let dz = target_z - partner.pos[2];
            let dist = dx.hypot(dz);
            let already_following = partner.action_state == PartnerActionState::Following;
            let should_move = if already_following {
                dist > 0.75 || player_dist > 2.5 || player_dist < 1.15
            } else {
                player_dist > 2.75 || player_dist < 1.1
            };
            if player_dist > 26.0 || (player_feet[1] - partner.pos[1]).abs() > 22.0 {
                // Teleport catch-up if trainer got far ahead (never drop a non-lava Kin directly into lava)
                let catch_pos = [target_x, player_feet[1].max(1.0), target_z];
                let safe_pos =
                    if !lava_tolerant && self.is_pos_in_lava_hazard(catch_pos) != (false, false) {
                        self.find_lava_escape_target(catch_pos, can_fly, can_swim, biomes)
                            .unwrap_or([player_feet[0], player_feet[1].max(1.0), player_feet[2]])
                    } else {
                        catch_pos
                    };
                partner.pos = safe_pos;
                partner.yaw = (player_feet[2] - safe_pos[2]).atan2(player_feet[0] - safe_pos[0]);
            } else if should_move && dist > 0.75 {
                let speed: f32 = if dist > 5.0 { 0.42 } else { 0.25 };
                let step = speed.min((dist - 0.55).max(0.05));
                let nx = partner.pos[0] + (dx / dist) * step;
                let nz = partner.pos[2] + (dz / dist) * step;
                partner.yaw = dz.atan2(dx);
                let in_water = is_water_block(self.get_block(
                    nx.floor() as i32,
                    (player_feet[1] + 0.2).floor() as i32,
                    nz.floor() as i32,
                ));
                let ny = if can_fly {
                    let desired_y = player_feet[1] + 1.45;
                    partner.pos[1] + (desired_y - partner.pos[1]) * 0.16
                } else if in_water && can_swim {
                    player_feet[1] + 0.1
                } else if let Some((gy, _)) = self.find_kin_footprint_ground_y(
                    nx,
                    partner.pos[1],
                    nz,
                    partner.size_scale,
                    biomes,
                ) {
                    gy as f32
                } else {
                    player_feet[1]
                };
                if lava_tolerant || self.is_pos_in_lava_hazard([nx, ny, nz]) == (false, false) {
                    partner.pos = [nx, ny, nz];
                }
                partner.behavior = if can_fly {
                    KinBehavior::Flying
                } else if in_water && can_swim {
                    KinBehavior::Swimming
                } else {
                    KinBehavior::Walking
                };
                if partner.action_state != PartnerActionState::Cheering {
                    partner.action_state = PartnerActionState::Following;
                }
            } else {
                if partner.action_state == PartnerActionState::Cheering {
                    partner.yaw = player_dz.atan2(player_dx);
                } else if partner.action_state != PartnerActionState::Foraging {
                    partner.action_state = PartnerActionState::Idle;
                }
                let in_water = is_water_block(self.get_block(
                    partner.pos[0].floor() as i32,
                    (partner.pos[1] + 0.2).floor() as i32,
                    partner.pos[2].floor() as i32,
                ));
                partner.behavior = if can_fly {
                    KinBehavior::Flying
                } else if in_water && can_swim {
                    KinBehavior::Swimming
                } else {
                    KinBehavior::Walking
                };
            }

            self.partner_kin.insert(pid, partner);
        }

        if !pack_biomes_taken.is_empty() {
            self.pack_biomes = pack_biomes_taken;
        }
    }

    /// Assigns the Kin at `kin_index` in `player_id`'s roster to an outpost augmentation slot.
    pub fn assign_kin_augment(
        &mut self,
        player_id: u64,
        kin_index: usize,
    ) -> Result<KinAugmentation, String> {
        self.ensure_player_profile(player_id);
        let roster = self
            .player_rosters
            .get(&player_id)
            .ok_or_else(|| "Missing roster".to_string())?;
        let kin = roster
            .get(kin_index)
            .ok_or_else(|| "No Kin at that roster slot".to_string())?;
        let instance_id = format!("p{player_id}_kin_{}", kin.uid);
        if self
            .active_kin_augments
            .iter()
            .any(|a| a.kin_instance_id == instance_id)
        {
            return Err(format!("{} is already augmenting the outpost", kin.name));
        }

        let (kind, magnitude) = self.preview_kin_augment(&kin.species_id);

        let aug = KinAugmentation {
            kin_instance_id: instance_id,
            species_id: kin.species_id.clone(),
            kind,
            magnitude,
        };
        self.active_kin_augments.push(aug.clone());
        Ok(aug)
    }

    /// Returns the `(KinAugmentKind, magnitude)` bonus that `species_id` would provide if assigned.
    pub fn preview_kin_augment(&self, species_id: &str) -> (KinAugmentKind, f32) {
        if let Some(def) = self.pack_kin_augments.get(species_id) {
            let k = match def.kind.as_str() {
                "ShieldEfficiency" => KinAugmentKind::ShieldEfficiency,
                "LightningHarvest" => KinAugmentKind::LightningHarvest,
                "ThermalOutput" => KinAugmentKind::ThermalOutput,
                _ => KinAugmentKind::CropAndCargoBoost,
            };
            (k, def.magnitude)
        } else {
            (KinAugmentKind::ThermalOutput, 0.20)
        }
    }

    /// Toggles outpost augmentation on or off for the Kin at `kin_index` in `player_id`'s roster.
    pub fn toggle_kin_augment(
        &mut self,
        player_id: u64,
        kin_index: usize,
    ) -> Result<(bool, String), String> {
        self.ensure_player_profile(player_id);
        let (kin_name, kin_uid) = {
            let roster = self
                .player_rosters
                .get(&player_id)
                .ok_or_else(|| "Missing roster".to_string())?;
            let kin = roster
                .get(kin_index)
                .ok_or_else(|| "No Kin at that roster slot".to_string())?;
            (kin.name.clone(), kin.uid)
        };
        let instance_id = format!("p{player_id}_kin_{}", kin_uid);
        if let Some(pos) = self
            .active_kin_augments
            .iter()
            .position(|a| a.kin_instance_id == instance_id)
        {
            self.active_kin_augments.remove(pos);
            let msg = format!("Deactivated {}'s outpost augmentation.", kin_name);
            self.last_player_feedback.insert(player_id, msg.clone());
            return Ok((false, msg));
        }
        let aug = self.assign_kin_augment(player_id, kin_index)?;
        let msg = format!(
            "Assigned {} ({:?} +{:.0}%) to outpost",
            kin_name,
            aug.kind,
            aug.magnitude * 100.0
        );
        self.last_player_feedback.insert(player_id, msg.clone());
        Ok((true, msg))
    }

    /// Swaps two Kin slots in `player_id`'s roster, preserving the active partner selection index.
    pub fn swap_kin_roster_slots(
        &mut self,
        player_id: u64,
        from_index: usize,
        to_index: usize,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let moved_name = {
            let roster = self
                .player_rosters
                .get_mut(&player_id)
                .ok_or_else(|| "Missing roster".to_string())?;
            if from_index >= roster.len() || to_index >= roster.len() {
                return Err("Invalid Kin roster slot".to_string());
            }
            if from_index == to_index {
                return Ok(format!(
                    "{} is already in slot #{}.",
                    roster[to_index].name,
                    to_index + 1
                ));
            }
            roster.swap(from_index, to_index);
            roster[to_index].name.clone()
        };
        let active_idx = self
            .player_partner_roster_idx
            .get(&player_id)
            .copied()
            .unwrap_or(0);
        if active_idx == from_index {
            self.player_partner_roster_idx.insert(player_id, to_index);
        } else if active_idx == to_index {
            self.player_partner_roster_idx.insert(player_id, from_index);
        }
        let msg = format!("Moved {} to party slot #{}.", moved_name, to_index + 1);
        self.last_player_feedback.insert(player_id, msg.clone());
        Ok(msg)
    }

    /// Returns the number of active crafting recipes (pack-defined or built-in defaults).
    pub fn available_recipes_count(&self) -> usize {
        self.merged_recipes.len()
    }

    /// Returns all active crafting recipes (`default_recipes()` merged with content packs).
    pub fn available_recipes(&self) -> Vec<RecipeDefPack> {
        self.merged_recipes.clone()
    }

    /// Returns a borrowed slice of all active crafting recipes without cloning.
    #[inline]
    pub fn available_recipes_slice(&self) -> &[RecipeDefPack] {
        &self.merged_recipes
    }

    /// Collects a deduplicated list of all known item IDs across built-ins, loaded packs, and recipes.
    pub fn catalog_item_ids(&self) -> Vec<String> {
        let mut seen: HashSet<String> = HashSet::new();
        let mut items: Vec<String> = Vec::new();
        let mut push_id = |id: &str| {
            if seen.insert(id.to_string()) {
                items.push(id.to_string());
            }
        };
        for &id in BUILTIN_ITEM_IDS {
            push_id(id);
        }
        let mut pack_ids: Vec<&String> = self.pack_items.keys().collect();
        pack_ids.sort();
        for id in pack_ids {
            push_id(id);
        }
        for recipe in self.available_recipes() {
            for out in &recipe.outputs {
                push_id(&out.item_id);
            }
            for ing in &recipe.inputs {
                push_id(&ing.item_id);
            }
        }
        items
    }

    /// Scans blocks within `radius` around `pos` to determine which crafting stations are nearby.
    pub fn nearby_station_blocks_at(&self, pos: [f32; 3], radius: f32) -> StationAccess {
        let mut access = StationAccess::default();
        let r = radius.ceil() as i32;
        let r_sq = radius * radius;
        let cx = pos[0].floor() as i32;
        let cy = pos[1].floor() as i32;
        let cz = pos[2].floor() as i32;
        for dy in -r..=r {
            let wy = cy + dy;
            if wy < 0 {
                continue;
            }
            for dz in -r..=r {
                let wz = cz + dz;
                for dx in -r..=r {
                    let wx = cx + dx;
                    let block = self.get_block(wx, wy, wz);
                    let Some(st) = CraftingStation::from_block_id(block) else {
                        continue;
                    };
                    let bdx = (wx as f32 + 0.5) - pos[0];
                    let bdy = (wy as f32 + 0.5) - pos[1];
                    let bdz = (wz as f32 + 0.5) - pos[2];
                    if bdx * bdx + bdy * bdy + bdz * bdz <= r_sq {
                        match st {
                            CraftingStation::Hand => {}
                            CraftingStation::FieldBench => access.field_bench = true,
                            CraftingStation::Millstone => access.millstone = true,
                            CraftingStation::LoomPress => access.loom_press = true,
                            CraftingStation::MixerVat => access.mixer_vat = true,
                            CraftingStation::ArcSmelter => access.arc_smelter = true,
                        }
                        if access.field_bench
                            && access.millstone
                            && access.loom_press
                            && access.mixer_vat
                            && access.arc_smelter
                        {
                            return access;
                        }
                    }
                }
            }
        }
        access
    }

    /// Returns `true` if a Field Workbench block is within `radius` blocks of `pos`.
    pub fn has_nearby_workbench_at(&self, pos: [f32; 3], radius: f32) -> bool {
        self.nearby_station_blocks_at(pos, radius).field_bench
    }

    /// Computes effective `StationAccess` from Creative mode, nearby placed stations, and portable station items.
    pub fn crafting_access_for_state(
        &self,
        pos: [f32; 3],
        mode: GameMode,
        inventory: Option<&PlayerInventory>,
    ) -> StationAccess {
        if mode == GameMode::Creative {
            return StationAccess::all();
        }
        let mut access = self.nearby_station_blocks_at(pos, WORKBENCH_PROXIMITY_RADIUS);
        if let Some(inv) = inventory {
            if inv.count_item("aetherwork:portable_workbench") > 0 {
                access.field_bench = true;
            }
            if inv.count_item("aetherwork:portable_millstone") > 0 {
                access.millstone = true;
            }
            if inv.count_item("aetherwork:portable_loom") > 0 {
                access.loom_press = true;
            }
            if inv.count_item("aetherwork:portable_mixer_vat") > 0 {
                access.mixer_vat = true;
            }
            if inv.count_item("aetherwork:portable_furnace") > 0 {
                access.arc_smelter = true;
            }
        }
        access
    }

    /// Returns the effective crafting `StationAccess` for `player_id`.
    pub fn player_crafting_access(&self, player_id: u64) -> StationAccess {
        let mode = self
            .player_modes
            .get(&player_id)
            .copied()
            .unwrap_or(GameMode::Survival);
        let inv = self.player_inventories.get(&player_id);
        let pos = self
            .players
            .get(&player_id)
            .map(|p| p.pos)
            .unwrap_or_else(|| self.spawn_pos());
        self.crafting_access_for_state(pos, mode, inv)
    }

    /// Checks whether `player_id` currently has station access required to craft `recipe`.
    pub fn can_player_craft_recipe(
        &self,
        player_id: u64,
        recipe: &RecipeDefPack,
    ) -> Result<(), String> {
        let access = self.player_crafting_access(player_id);
        if !access.allows_machine_id(&recipe.machine_id) {
            return Err(StationAccess::missing_station_error(&recipe.machine_id));
        }
        Ok(())
    }

    /// Immediately crafts one batch of `recipe_id` into `player_id`'s inventory.
    pub fn craft_recipe(&mut self, player_id: u64, recipe_id: &str) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let recipe = self
            .available_recipes()
            .into_iter()
            .find(|r| r.id == recipe_id)
            .ok_or_else(|| format!("Unknown recipe: {recipe_id}"))?;
        self.can_player_craft_recipe(player_id, &recipe)?;

        let rng = &mut self.rng;
        let mut roll_fn = || ((rng.next_u32() % 1000) as f32) / 1000.0;
        let outputs = {
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Missing player inventory".to_string())?;
            execute_recipe_immediate(inv, &recipe, 1, &mut roll_fn)?
        };

        let produced_parts: Vec<String> = outputs
            .into_iter()
            .map(|(item_id, count)| format!("{} x{}", self.resolve_item_name(&item_id), count))
            .collect();
        Ok(format!("Crafted {}", produced_parts.join(" + ")))
    }

    /// Enqueues `batch_count` of `recipe_id` into `player_id`'s timed crafting queue (or crafts immediately if `instant`).
    pub fn enqueue_craft(
        &mut self,
        player_id: u64,
        recipe_id: &str,
        batch_count: u32,
        instant: bool,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let recipe = self
            .available_recipes()
            .into_iter()
            .find(|r| r.id == recipe_id)
            .ok_or_else(|| format!("Unknown recipe: {recipe_id}"))?;
        self.can_player_craft_recipe(player_id, &recipe)?;

        let rng = &mut self.rng;
        let mut roll_fn = || ((rng.next_u32() % 1000) as f32) / 1000.0;
        let queued = {
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Missing player inventory".to_string())?;
            let queue = self.player_crafting_queues.entry(player_id).or_default();
            enqueue_craft_job(inv, queue, &recipe, batch_count, instant, &mut roll_fn)?
        };

        match queued {
            Some(job) => Ok(format!(
                "Queued {} x{} at {} ({} ticks)",
                job.recipe_name,
                job.batch_count,
                station_short_label(&job.machine_id),
                job.ticks_remaining
            )),
            None => Ok(format!(
                "Crafted {} x{}",
                recipe_display_name(&recipe),
                batch_count.max(1)
            )),
        }
    }

    /// Validates whether an inventory slot transfer `from -> to` is permitted given station/workbench access.
    pub fn can_transfer_inventory_slots_with_state(
        &self,
        pos: [f32; 3],
        mode: GameMode,
        inv: Option<&PlayerInventory>,
        from: usize,
        to: usize,
        move_one: bool,
    ) -> bool {
        if from >= TOTAL_INVENTORY_SLOTS || to >= TOTAL_INVENTORY_SLOTS || from == to {
            return false;
        }
        let has_workbench = self
            .crafting_access_for_state(pos, mode, inv)
            .has_workbench();
        let is_locked = |idx: usize| {
            !has_workbench
                && PlayerInventory::is_craft_grid_slot(idx)
                && !PlayerInventory::is_hand_grid_slot(idx)
        };
        if is_locked(to) {
            return false;
        }
        if is_locked(from) && !move_one {
            let Some(inv) = inv else {
                return false;
            };
            match (inv.slot_ref(from), inv.slot_ref(to)) {
                (None, _) => return false,
                (Some(_), None) => {}
                (Some(src), Some(dst)) => {
                    if src.item_id != dst.item_id {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Convenience wrapper around `can_transfer_inventory_slots_with_state` for a live `player_id`.
    pub fn can_transfer_inventory_slots(
        &self,
        player_id: u64,
        from: usize,
        to: usize,
        move_one: bool,
    ) -> bool {
        let mode = self
            .player_modes
            .get(&player_id)
            .copied()
            .unwrap_or(GameMode::Survival);
        let inv = self.player_inventories.get(&player_id);
        let pos = self
            .players
            .get(&player_id)
            .map(|p| p.pos)
            .unwrap_or_else(|| self.spawn_pos());
        self.can_transfer_inventory_slots_with_state(pos, mode, inv, from, to, move_one)
    }

    /// Crafts the recipe currently arranged in `player_id`'s 2×2/3×3 crafting grid.
    pub fn craft_from_grid(&mut self, player_id: u64) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let access = self.player_crafting_access(player_id);
        let recipes = self.available_recipes();
        let rng = &mut self.rng;
        let mut roll_fn = || ((rng.next_u32() % 1000) as f32) / 1000.0;
        let (_recipe_name, outputs) = {
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Missing player inventory".to_string())?;
            execute_grid_craft(inv, &recipes, access, &mut roll_fn)?
        };
        let produced_parts: Vec<String> = outputs
            .into_iter()
            .map(|(item_id, count)| format!("{} x{}", self.resolve_item_name(&item_id), count))
            .collect();
        Ok(format!("Crafted {}", produced_parts.join(" + ")))
    }

    /// Returns all items from `player_id`'s crafting grid back to their main inventory.
    pub fn clear_craft_grid(&mut self, player_id: u64) -> bool {
        self.player_inventories
            .get_mut(&player_id)
            .is_some_and(|inv| inv.return_craft_grid_to_inventory())
    }

    /// Populates `player_id`'s crafting grid with ingredients for `recipe_id` from inventory.
    pub fn load_recipe_into_grid(
        &mut self,
        player_id: u64,
        recipe_id: &str,
    ) -> Result<String, String> {
        self.ensure_player_profile(player_id);
        let has_workbench = self.player_crafting_access(player_id).has_workbench();
        let recipe = self
            .available_recipes()
            .into_iter()
            .find(|r| r.id == recipe_id)
            .ok_or_else(|| format!("Unknown recipe: {recipe_id}"))?;
        let inv = self
            .player_inventories
            .get_mut(&player_id)
            .ok_or_else(|| "Missing player inventory".to_string())?;
        load_recipe_to_grid(inv, &recipe, has_workbench)
    }

    /// Returns a HUD summary of `player_id`'s active crafting queue.
    pub fn crafting_summary(&self, player_id: u64) -> CraftingSummary {
        let Some(queue) = self.player_crafting_queues.get(&player_id) else {
            return CraftingSummary::default();
        };
        if let Some(front) = queue.first() {
            CraftingSummary {
                queued_jobs: queue.len(),
                active_recipe_name: Some(front.recipe_name.clone()),
                active_progress: front.progress_fraction(),
            }
        } else {
            CraftingSummary::default()
        }
    }

    /// Executes an administrative/debug command on behalf of `player_id` at `player_pos`.
    pub fn execute_debug_command(
        &mut self,
        player_id: u64,
        player_pos: [f32; 3],
        cmd: DebugCommand,
    ) -> Result<String, String> {
        match cmd {
            DebugCommand::SetWeather(w) => {
                self.weather = w;
                self.weather_ticks_remaining = 600;
                self.events.push(SimEvent::WeatherChanged {
                    tick: self.tick_count,
                    weather: w,
                });
                if matches!(w, Weather::Snow | Weather::Blizzard) {
                    self.snow_accumulation = self.snow_accumulation.max(0.35);
                    self.step_seasonal_snow(self.tick_count, 512);
                }
                Ok(format!("Weather set to {w:?}"))
            }
            DebugCommand::SpawnDisaster { kind } => {
                let uid = self.next_entity_uid;
                self.next_entity_uid += 1;
                let id = format!("debug_disaster_{}_{}", self.tick_count, uid);
                let (mut x, mut z) = ((player_pos[0] as f64) + 12.0, (player_pos[2] as f64) + 12.0);
                let (vx, vz, radius, ticks_remaining) = match kind {
                    DisasterKind::LightningStrike => (0.0, 0.0, 8.0, 60),
                    DisasterKind::VolcanicEruption => {
                        if let Some(v) = crate::volcano::nearest_volcano_for_pos(
                            self.world_seed,
                            self.world_ceiling,
                            player_pos[0].floor() as i32,
                            player_pos[2].floor() as i32,
                            220,
                        ) {
                            x = v.center_x as f64;
                            z = v.center_z as f64;
                        } else {
                            x = (player_pos[0] as f64) + 16.0;
                            z = (player_pos[2] as f64) + 16.0;
                        }
                        (0.0, 0.0, 56.0, 900)
                    }
                    _ => (0.10, -0.05, 48.0, 500),
                };
                self.active_disasters.push(ActiveDisaster {
                    id: id.clone(),
                    kind,
                    x,
                    z,
                    vx,
                    vz,
                    radius,
                    intensity: 1.0,
                    ticks_remaining,
                });
                self.events.push(SimEvent::DisasterSpawned {
                    tick: self.tick_count,
                    id,
                    kind,
                });
                Ok(format!("Spawned {kind:?} at ({x:.0}, {z:.0})"))
            }
            DebugCommand::ClearDisasters => {
                let n = self.active_disasters.len();
                self.active_disasters.clear();
                self.weather = Weather::Clear;
                self.weather_ticks_remaining = 600;
                Ok(format!("Cleared {n} disaster(s); weather Clear"))
            }
            DebugCommand::AdvanceSeason => {
                let tps = self.calendar.ticks_per_season.max(1);
                self.calendar.ticks_per_season = tps;
                self.tick_count += tps;
                if let Some(new_season) = self.calendar.sync_from_tick(self.tick_count) {
                    self.calendar.custom_growth_multiplier = self
                        .pack_seasons
                        .get(&new_season)
                        .map(|def| def.crop_growth_multiplier);
                    self.events.push(SimEvent::SeasonChanged {
                        tick: self.tick_count,
                        season: new_season,
                        year: self.calendar.year,
                    });
                }
                self.apply_season_debug_transition(self.calendar.current_season);
                Ok(format!(
                    "Advanced to {:?} Year {}",
                    self.calendar.current_season, self.calendar.year
                ))
            }
            DebugCommand::SetSeason(season) => {
                let tps = self.calendar.ticks_per_season.max(1);
                self.calendar.ticks_per_season = tps;
                let year_idx = self.calendar.year.saturating_sub(1) as u64;
                let rem = self.tick_count % tps;
                self.tick_count = (year_idx * 4 + (season.index() as u64)) * tps + rem;
                self.calendar.current_season = season;
                self.calendar.custom_growth_multiplier = self
                    .pack_seasons
                    .get(&season)
                    .map(|def| def.crop_growth_multiplier);
                self.events.push(SimEvent::SeasonChanged {
                    tick: self.tick_count,
                    season,
                    year: self.calendar.year,
                });
                self.apply_season_debug_transition(season);
                Ok(format!(
                    "Season set to {:?} Year {}",
                    season, self.calendar.year
                ))
            }
            DebugCommand::SetTimePreset(preset) => {
                let day_base = (self.time_of_day_ticks / DAY_CYCLE_TICKS) * DAY_CYCLE_TICKS;
                self.time_of_day_ticks = day_base + preset.tick_of_day();
                for kin in &mut self.wild_kin {
                    kin.behavior_ticks = 0;
                }
                Ok(format!(
                    "Time set to {} ({})",
                    preset.label(),
                    self.format_clock_hud()
                ))
            }
            DebugCommand::AdvanceTimeTicks(ticks) => {
                self.time_of_day_ticks = self.time_of_day_ticks.wrapping_add(ticks);
                for kin in &mut self.wild_kin {
                    kin.behavior_ticks = 0;
                }
                Ok(format!("Advanced time -> {}", self.format_clock_hud()))
            }
            DebugCommand::ToggleTimePause => {
                self.time_paused = !self.time_paused;
                Ok(if self.time_paused {
                    format!("Day/Night cycle PAUSED at {}", self.format_clock_hud())
                } else {
                    format!("Day/Night cycle RUNNING at {}", self.format_clock_hud())
                })
            }
            DebugCommand::SetForceFieldsEnabled(enabled) => {
                let count = self.force_fields.len();
                for emitter in &mut self.force_fields {
                    emitter.enabled = enabled;
                    emitter.active = enabled;
                }
                if enabled {
                    Ok(format!("Force fields ENABLED ({count} emitter(s))"))
                } else {
                    Ok(format!(
                        "Force fields DISABLED ({count} emitter(s)) — outpost exposed!"
                    ))
                }
            }
            DebugCommand::GiveItem { item_id, count } => {
                self.ensure_player_profile(player_id);
                let qty = count.max(1);
                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                    inv.add_item(&item_id, qty);
                }
                Ok(format!(
                    "Granted {} x{}",
                    self.resolve_item_name(&item_id),
                    qty
                ))
            }
            DebugCommand::ClearInventory => {
                self.ensure_player_profile(player_id);
                let selected = self
                    .player_inventories
                    .get(&player_id)
                    .map(|inv| inv.selected_slot)
                    .unwrap_or(0);
                let mut empty = PlayerInventory::new_empty();
                empty.select_hotbar(selected);
                self.player_inventories.insert(player_id, empty);
                Ok("Cleared player inventory".into())
            }
            DebugCommand::SpawnWildKin { species_id } => {
                let (name, level, disp) =
                    self.debug_spawn_wild_kin_near_player(player_pos, species_id, None, false);
                Ok(format!(
                    "Spawned wild {name} Lv.{level} ({}) nearby",
                    disp.label()
                ))
            }
            DebugCommand::SpawnAggressiveKin { species_id } => {
                let (name, level, _) =
                    self.debug_spawn_wild_kin_near_player(player_pos, species_id, None, true);
                Ok(format!("Spawned HOSTILE wild {name} Lv.{level} nearby!"))
            }
            DebugCommand::SpawnRandomKinByRarity { rarity } => {
                let (name, level, disp) =
                    self.debug_spawn_wild_kin_near_player(player_pos, None, Some(rarity), false);
                Ok(format!(
                    "Spawned {} {name} Lv.{level} ({})",
                    rarity.label(),
                    disp.label()
                ))
            }
            DebugCommand::CalmAllWildKin => {
                let mut calmed = 0usize;
                for kin in &mut self.wild_kin {
                    if kin.disposition != KinDisposition::Docile {
                        kin.disposition = KinDisposition::Docile;
                        kin.attack_cooldown_ticks = 40;
                        calmed += 1;
                    }
                }
                Ok(format!("Calmed {calmed} wild Kin to Docile"))
            }
            DebugCommand::GrantRosterKin { species_id, level } => {
                self.ensure_player_profile(player_id);
                let uid = self.next_entity_uid;
                self.next_entity_uid += 1;
                let lvl = level.max(1);
                let kin = if let Some(def) = self.pack_kin.get(&species_id) {
                    let moves = self.resolve_kin_default_moves(def);
                    KinInstance::from_def(uid, def, lvl, moves)
                } else {
                    let mut fallback = KinInstance::starter_default(uid);
                    fallback.species_id = species_id.clone();
                    fallback.name = item_display_name(&species_id);
                    fallback.level = lvl;
                    fallback
                };
                let name = kin.name.clone();
                self.player_rosters.entry(player_id).or_default().push(kin);
                Ok(format!("Added {name} Lv.{lvl} to roster"))
            }
            DebugCommand::HealAndLevelRoster { level_up } => {
                self.ensure_player_profile(player_id);
                let mut count = 0usize;
                if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                    for kin in roster.iter_mut() {
                        kin.hp = kin.max_hp;
                        kin.status = None;
                        if level_up {
                            let need = kin.level * 25;
                            kin.grant_xp(need);
                        }
                        count += 1;
                    }
                }
                if level_up {
                    Ok(format!("Healed & leveled up {count} roster Kin"))
                } else {
                    Ok(format!("Healed {count} roster Kin"))
                }
            }
            DebugCommand::LevelUpRoster => {
                self.ensure_player_profile(player_id);
                let mut count = 0usize;
                if let Some(roster) = self.player_rosters.get_mut(&player_id) {
                    for kin in roster.iter_mut() {
                        let prev_hp = kin.hp;
                        let need = kin.level * 25;
                        kin.grant_xp(need);
                        kin.hp = prev_hp.min(kin.max_hp);
                        count += 1;
                    }
                }
                Ok(format!("Leveled up {count} roster Kin"))
            }
            DebugCommand::HealPlayerFull => {
                self.ensure_player_profile(player_id);
                let st = self.player_health.entry(player_id).or_default();
                st.hp = st.max_hp;
                st.damage_flash_ticks = 0;
                Ok(format!(
                    "Player healed to full ({:.0}/{:.0} HP)",
                    st.hp, st.max_hp
                ))
            }
            DebugCommand::DamagePlayer { amount } => {
                let (dealt, respawned) =
                    self.apply_damage_to_player(player_id, amount as f32, "Debug Test", true);
                if self.player_modes.get(&player_id).copied() == Some(GameMode::Creative) {
                    Ok("Skipped damage (Player is in Creative mode)".into())
                } else if respawned {
                    Ok(format!(
                        "Dealt {dealt:.0} dmg — player downed and respawned!"
                    ))
                } else {
                    let st = self.player_health_state(player_id);
                    Ok(format!(
                        "Dealt {dealt:.0} dmg (HP {:.0}/{:.0}, Shield {:.0})",
                        st.hp, st.max_hp, st.shield_hp
                    ))
                }
            }
            DebugCommand::GrantPlayerShield { amount } => {
                let gained = self.grant_player_shield(player_id, amount as f32);
                let st = self.player_health_state(player_id);
                Ok(format!(
                    "Granted +{gained:.0} Shield (Shield {:.0}/{:.0})",
                    st.shield_hp, st.max_hp
                ))
            }
            DebugCommand::AdjustPlayerMaxHp { delta } => {
                self.ensure_player_profile(player_id);
                let st = self.player_health.entry(player_id).or_default();
                let next_max = (st.max_hp + delta as f32).clamp(40.0, 500.0);
                st.max_hp = next_max;
                if delta > 0 {
                    st.hp = (st.hp + delta as f32).min(next_max);
                } else {
                    st.hp = st.hp.min(next_max);
                }
                Ok(format!(
                    "Player Max HP adjusted to {:.0} (HP {:.0}/{:.0})",
                    st.max_hp, st.hp, st.max_hp
                ))
            }
            DebugCommand::GrowAllCrops => {
                for plot in &mut self.crop_plots {
                    plot.stage = plot.max_stage;
                    plot.ticks_in_stage = 0;
                }
                Ok(format!("Matured {} crop plot(s)", self.crop_plots.len()))
            }
            DebugCommand::ChargePowerGrid => {
                self.battery_stored_wh = 10_000.0;
                for boiler in &mut self.boilers {
                    boiler.active = true;
                    boiler.water_mb = boiler.max_water_mb;
                    boiler.fuel_ticks_remaining = 12_000;
                }
                for emitter in &mut self.force_fields {
                    emitter.enabled = true;
                    emitter.active = true;
                }
                Ok("Grid charged (10000 Wh), boilers & force fields active".into())
            }
            DebugCommand::SetGameMode(mode) => {
                self.ensure_player_profile(player_id);
                self.player_modes.insert(player_id, mode);
                Ok(match mode {
                    GameMode::Creative => "Switched to Creative mode (V to fly)".into(),
                    GameMode::Survival => "Switched to Survival mode (flight disabled)".into(),
                })
            }
            DebugCommand::TeleportSpawn => {
                let sp = self.spawn_pos();
                if let Some(p) = self.players.get_mut(&player_id) {
                    p.pos = sp;
                }
                Ok(format!(
                    "Teleported to Outpost Spawn ({:.1}, {:.1}, {:.1})",
                    sp[0], sp[1], sp[2]
                ))
            }
            DebugCommand::TeleportTo { x, y, z, label } => {
                let (cx, cz, _, _) = world_to_chunk_coord(x, z);
                self.ensure_chunk(cx, cz);
                let dest = self.safe_teleport_eye_pos(x, y, z);
                if let Some(p) = self.players.get_mut(&player_id) {
                    p.pos = dest;
                }
                let clean_label = if label.trim().is_empty() {
                    "Waypoint"
                } else {
                    label.trim()
                };
                Ok(format!(
                    "Teleported to {clean_label} ({:.1}, {:.1}, {:.1})",
                    dest[0], dest[1], dest[2]
                ))
            }
        }
    }

    /// Spawns a wild Kin near `player_pos` for debug or mod scene authoring.
    pub fn debug_spawn_wild_kin_near_player(
        &mut self,
        player_pos: [f32; 3],
        species_id: Option<String>,
        rarity_filter: Option<KinRarity>,
        force_aggressive: bool,
    ) -> (String, u32, KinDisposition) {
        let uid = self.next_entity_uid;
        self.next_entity_uid += 1;

        let angle = ((self.rng.next_u32() % 360) as f32).to_radians();
        let dist = 4.5 + ((self.rng.next_u32() % 40) as f32) * 0.1;
        let x = player_pos[0] + angle.cos() * dist;
        let z = player_pos[2] + angle.sin() * dist;
        let wx = x.round() as i32;
        let wz = z.round() as i32;

        let biomes: Vec<BiomeDefPack> = if self.pack_biomes.is_empty() {
            builtin_biomes().to_vec()
        } else {
            self.pack_biomes.clone()
        };
        let biome = sample_biome_at(self.world_seed, wx, wz, &biomes).clone();
        let underground = self.is_subterranean_cave_at(
            player_pos[0].round() as i32,
            (player_pos[1] + 1.0).round() as i32,
            player_pos[2].round() as i32,
            &biomes,
        );
        let (gy, is_water, cave_ceiling_y) = if underground {
            if let Some((fy, ceil_y, is_w)) =
                self.find_kin_cave_floor_near_y(wx, player_pos[1].round() as i32, wz, 8, &biomes)
            {
                (fy, is_w, Some(ceil_y))
            } else {
                let fy = player_pos[1].round() as i32;
                (fy, false, Some(self.find_kin_cave_ceiling_y(wx, fy, wz)))
            }
        } else {
            let (gy, is_w) = self.find_kin_ground_y_with_biomes(wx, wz, &biomes);
            (gy, is_w, None)
        };

        let wcol = if is_water {
            self.find_kin_water_column_with_biomes(wx, wz, &biomes)
        } else {
            None
        };
        let water_depth = wcol.map_or(0, |(floor_y, surf_y)| (surf_y - floor_y + 1).max(1));

        let (
            chosen_id,
            name,
            primary_element,
            secondary_element,
            dex_number,
            rarity,
            aggression_tendency,
            body_archetype,
            size_scale,
            base_hp,
            base_attack,
        ) = if let Some(req_id) = species_id {
            if let Some(def) = self.pack_kin.get(&req_id) {
                Self::spawn_spec_from_def(def)
            } else {
                let (fb_name, fb_elem, fb_hp, arch, aggr) =
                    Self::kin_metadata_fallback(&req_id, biome.climate);
                let name = if fb_name == "Volt Hare" && req_id != "aetherwork:volt_hare" {
                    item_display_name(&req_id)
                } else {
                    fb_name.to_string()
                };
                (
                    req_id,
                    name,
                    fb_elem.to_string(),
                    None,
                    0,
                    KinRarity::Common,
                    aggr,
                    arch,
                    1.0,
                    fb_hp,
                    fb_hp,
                )
            }
        } else if let Some(target_rarity) = rarity_filter {
            let mut matching: Vec<&KinDef> = self
                .pack_kin
                .values()
                .filter(|d| d.rarity == target_rarity)
                .collect();
            matching.sort_by(|a, b| a.dex_number.cmp(&b.dex_number).then(a.id.cmp(&b.id)));
            if matching.is_empty() {
                self.select_kin_for_biome(&biome, is_water, water_depth)
            } else {
                let idx = (self.rng.next_u32() as usize) % matching.len();
                Self::spawn_spec_from_def(matching[idx])
            }
        } else if force_aggressive {
            let mut hostile: Vec<&KinDef> = self
                .pack_kin
                .values()
                .filter(|d| d.aggression_tendency >= 0.45)
                .collect();
            hostile.sort_by(|a, b| a.dex_number.cmp(&b.dex_number).then(a.id.cmp(&b.id)));
            if hostile.is_empty() {
                self.select_kin_for_biome(&biome, is_water, water_depth)
            } else {
                let idx = (self.rng.next_u32() as usize) % hostile.len();
                Self::spawn_spec_from_def(hostile[idx])
            }
        } else if underground {
            self.select_kin_for_cave()
        } else {
            self.select_kin_for_biome(&biome, is_water, water_depth)
        };
        let (y, behavior, behavior_ticks) = self.initial_behavior_and_height(
            wx,
            wz,
            gy,
            is_water,
            wcol,
            cave_ceiling_y,
            &chosen_id,
            &primary_element,
            body_archetype,
            &biomes,
        );

        let level = match rarity {
            KinRarity::Common => 5,
            KinRarity::Uncommon => 8,
            KinRarity::Rare => 12,
            KinRarity::Epic => 18,
            KinRarity::Legendary => 25,
        };
        let scaled_hp = (base_hp as f32 * rarity.stat_multiplier()).round() as u32;
        let max_hp = ((scaled_hp * 2 * level) / 100) + level + 12;
        let effective_aggr = if underground && !force_aggressive {
            (aggression_tendency * 0.40).min(0.45)
        } else {
            aggression_tendency
        };
        let disposition = self.roll_kin_disposition(effective_aggr, force_aggressive);
        let attack_damage = ((base_attack as f32 * rarity.stat_multiplier()) * 0.08
            + (level as f32) * 0.45)
            .clamp(5.0, 32.0);

        self.wild_kin.push(WildKinEntity {
            id: uid,
            species_id: chosen_id,
            name: name.clone(),
            primary_element,
            secondary_element,
            dex_number,
            rarity,
            disposition,
            aggression_tendency,
            body_archetype,
            size_scale,
            attack_damage,
            attack_cooldown_ticks: 0,
            level,
            pos: [x, y, z],
            yaw: angle,
            hp: max_hp,
            max_hp,
            behavior,
            behavior_ticks,
        });
        (name, level, disposition)
    }

    /// Registers a `LoadedPack`, merging its items, biomes, Kin, moves, recipes, crops,
    /// seasonal overrides, dynamos, force fields, and Kin augments into the engine.
    pub fn register_pack(&mut self, pack: LoadedPack) {
        for item in &pack.items {
            if item.stack_size > 0 && item.stack_size != MAX_STACK_SIZE {
                inventory::register_item_stack_size(&item.id, item.stack_size);
            }
            self.pack_items.insert(item.id.clone(), item.clone());
        }
        if !pack.biomes.is_empty() {
            for biome in &pack.biomes {
                if let Some(existing) = self.pack_biomes.iter_mut().find(|b| b.id == biome.id) {
                    *existing = biome.clone();
                } else {
                    self.pack_biomes.push(biome.clone());
                }
            }
            for plot in &mut self.crop_plots {
                plot.cached_biome_idx = None;
            }
        }
        for k in &pack.kin {
            self.pack_kin.insert(k.id.clone(), k.clone());
        }
        if !pack.kin.is_empty() || !pack.biomes.is_empty() {
            let swimmer_ids: HashSet<&str> = self
                .pack_kin
                .values()
                .filter(|def| {
                    let elem = def.elements.first().map(|s| s.as_str()).unwrap_or("");
                    kin_can_swim(&def.id, elem, def.body_archetype)
                })
                .map(|def| def.id.as_str())
                .collect();
            self.swimmer_native_biomes.clear();
            let biomes_src = if self.pack_biomes.is_empty() {
                builtin_biomes()
            } else {
                self.pack_biomes.as_slice()
            };
            for biome in biomes_src {
                if biome
                    .native_kin
                    .iter()
                    .any(|id| swimmer_ids.contains(id.as_str()))
                {
                    self.swimmer_native_biomes.insert(biome.id.clone());
                }
            }
            for def in self.pack_kin.values() {
                if swimmer_ids.contains(def.id.as_str()) {
                    for b in &def.preferred_biomes {
                        self.swimmer_native_biomes.insert(b.clone());
                    }
                }
            }
        }
        for m in &pack.moves {
            self.pack_moves.insert(m.id.clone(), m.clone());
        }
        for r in &pack.recipes {
            if let Some(existing) = self.pack_recipes.iter_mut().find(|er| er.id == r.id) {
                *existing = r.clone();
            } else {
                self.pack_recipes.push(r.clone());
            }
            if let Some(existing) = self.merged_recipes.iter_mut().find(|er| er.id == r.id) {
                *existing = r.clone();
            } else {
                self.merged_recipes.push(r.clone());
            }
        }

        for crop in &pack.crops {
            self.pack_crops.insert(crop.id.clone(), crop.clone());
        }

        for s in &pack.seasons {
            let parsed = match s.season.to_ascii_lowercase().as_str() {
                "spring" => Some(Season::Spring),
                "summer" => Some(Season::Summer),
                "autumn" | "fall" => Some(Season::Autumn),
                "winter" => Some(Season::Winter),
                _ => None,
            };
            if let Some(season_enum) = parsed {
                if self.calendar.current_season == season_enum {
                    self.calendar.custom_growth_multiplier = Some(s.crop_growth_multiplier);
                }
                self.pack_seasons.insert(season_enum, s.clone());
            }
        }

        for d in &pack.dynamos {
            if let Some(existing) = self.pack_dynamos.iter_mut().find(|x| x.id == d.id) {
                *existing = d.clone();
            } else {
                self.pack_dynamos.push(d.clone());
            }
        }
        for f in &pack.force_fields {
            if let Some(existing) = self.pack_force_fields.iter_mut().find(|x| x.id == f.id) {
                *existing = f.clone();
            } else {
                self.pack_force_fields.push(f.clone());
            }
        }

        for aug in &pack.kin_augments {
            self.pack_kin_augments
                .insert(aug.species_id.clone(), aug.clone());
        }

        for block in &pack.blocks {
            let mut spec = block.clone();
            spec.custom_model |= pack.model_bindings.iter().any(|m| m.target_id == spec.id);
            blocks::register_mod_block(&spec);
        }

        self.packs.push(pack);
    }

    /// Spawns a `CropPlot` at `pos` using the `CropPackDef` registered for `crop_id`, returning its index.
    pub fn spawn_pack_crop_plot(
        &mut self,
        plot_id: impl Into<String>,
        pos: BlockPos,
        crop_id: &str,
    ) -> Option<usize> {
        let def = self.pack_crops.get(crop_id)?;
        let idx = self.crop_plots.len();
        self.crop_plots.push(CropPlot {
            id: plot_id.into(),
            pos,
            crop_id: def.id.clone(),
            stage: 0,
            max_stage: def.max_stage,
            ticks_in_stage: 0,
            growth_ticks_per_stage: def.growth_ticks_per_stage.max(1),
            hydrated: false,
            hydrated_speed_multiplier: def.hydrated_speed_multiplier.max(1.0),
            cached_biome_idx: None,
        });
        Some(idx)
    }

    /// Places a `ForceFieldEmitter` at `pos` using the `ForceFieldPackDef` matching `def_id`, returning its index.
    pub fn place_pack_force_field(
        &mut self,
        emitter_id: impl Into<String>,
        pos: BlockPos,
        def_id: &str,
    ) -> Option<usize> {
        let def = self.pack_force_fields.iter().find(|f| f.id == def_id)?;
        let mut emitter = ForceFieldEmitter::new(emitter_id, pos, def.radius_blocks);
        emitter.base_watts_per_tick = def.base_watts_per_tick;
        emitter.severe_storm_extra_watts = def.severe_storm_extra_watts;
        emitter.shields_wind = def.shields_wind;
        emitter.shields_lightning = def.shields_lightning;
        emitter.shields_frost = def.shields_frost;
        let idx = self.force_fields.len();
        self.force_fields.push(emitter);
        self.rebuild_machine_index();
        Some(idx)
    }

    /// Sums the total passive bonus magnitude from all active Kin augmentations of `kind`.
    pub fn augment_bonus_for(&self, kind: KinAugmentKind) -> f32 {
        self.active_kin_augments
            .iter()
            .filter(|a| a.kind == kind)
            .map(|a| a.magnitude.max(0.0))
            .sum()
    }

    /// Returns `true` if `(x, z)` is covered by an active wind-shielding force-field dome.
    pub fn is_shielded_wind(&self, x: f64, z: f64) -> bool {
        self.force_fields
            .iter()
            .any(|f| f.active && f.shields_wind && f.covers_xz(x, z))
    }

    /// Returns `true` if `(x, z)` is covered by an active lightning-shielding force-field dome.
    pub fn is_shielded_lightning(&self, x: f64, z: f64) -> bool {
        self.force_fields
            .iter()
            .any(|f| f.active && f.shields_lightning && f.covers_xz(x, z))
    }

    /// Returns `true` if `(x, z)` is covered by an active frost-shielding force-field dome.
    pub fn is_shielded_frost(&self, x: f64, z: f64) -> bool {
        self.force_fields
            .iter()
            .any(|f| f.active && f.shields_frost && f.covers_xz(x, z))
    }

    /// Accumulates `dt_seconds` (clamped to `max_frame_dt_seconds`) and executes up to
    /// `max_substeps_per_frame` fixed-timestep ticks, returning the number of ticks stepped.
    pub fn advance_frame(&mut self, dt_seconds: f64) -> u32 {
        let clamped_dt = dt_seconds.clamp(0.0, self.config.max_frame_dt_seconds);
        let tick_dt = 1.0 / (self.config.ticks_per_second.max(1) as f64);
        self.accumulator_seconds += clamped_dt;

        let mut steps = 0;
        while self.accumulator_seconds >= tick_dt && steps < self.config.max_substeps_per_frame {
            self.accumulator_seconds -= tick_dt;
            self.step_single_tick();
            steps += 1;
        }
        steps
    }

    /// Advances the entire simulation by one fixed tick (default 50 ms at 20 TPS).
    ///
    /// Executes in order:
    /// 1. Tick & day/night clock advancement, season sync, and Markov weather/disaster rolls.
    /// 2. Kinetic grid (steam boilers -> dynamos -> electrical supply/battery -> force-field activation).
    /// 3. Crop plot hydration/growth and disaster damage (respecting force-field domes).
    /// 4. Player health timers, timed crafting queues, partner Kin AI, and wild Kin spawning/AI.
    /// 5. Active disaster movement, cellular water simulation, seasonal snow, dropped items, and saplings.
    pub fn step_single_tick(&mut self) {
        self.tick_count += 1;
        if !self.time_paused {
            self.time_of_day_ticks = self.time_of_day_ticks.wrapping_add(1);
        }
        let current_tick = self.tick_count;

        if let Some(new_season) = self.calendar.sync_from_tick(current_tick) {
            self.calendar.custom_growth_multiplier = self
                .pack_seasons
                .get(&new_season)
                .map(|def| def.crop_growth_multiplier);
            self.events.push(SimEvent::SeasonChanged {
                tick: current_tick,
                season: new_season,
                year: self.calendar.year,
            });
        }

        if self.disaster_cooldown_ticks > 0 {
            self.disaster_cooldown_ticks -= 1;
        }

        let ws = self.weather_settings.sanitized();
        if ws.change_frequency > 0.0 {
            if self.weather_ticks_remaining == 0 {
                let roll = self.rng.next_u32() % 1000;
                let can_disaster = self.disaster_cooldown_ticks == 0 && ws.disaster_frequency > 0.0;
                let disaster_permille = |base_permille: u32| -> u32 {
                    if !can_disaster {
                        0
                    } else {
                        ((base_permille as f32) * ws.disaster_frequency)
                            .round()
                            .clamp(0.0, 350.0) as u32
                    }
                };

                let next_weather = match (self.calendar.current_season, self.weather) {
                    // Cross-season normalization if season changed during cold/tropical extremes
                    (
                        Season::Spring | Season::Summer | Season::Autumn,
                        Weather::Snow | Weather::Blizzard,
                    ) => {
                        if roll < 500 {
                            Weather::Rain
                        } else {
                            Weather::Clear
                        }
                    }
                    (
                        Season::Winter,
                        Weather::TornadoWarning
                        | Weather::Hurricane
                        | Weather::Rain
                        | Weather::Thunderstorm,
                    ) => {
                        if roll < 600 {
                            Weather::Snow
                        } else {
                            Weather::Clear
                        }
                    }

                    // Spring: calm escalation Clear <-> Rain <-> Thunderstorm -> rare TornadoWarning
                    (Season::Spring, Weather::Clear) => {
                        if roll < 560 {
                            Weather::Clear
                        } else if roll < 920 {
                            Weather::Rain
                        } else {
                            Weather::Thunderstorm
                        }
                    }
                    (Season::Spring, Weather::Rain) => {
                        if roll < 420 {
                            Weather::Clear
                        } else if roll < 820 {
                            Weather::Rain
                        } else {
                            Weather::Thunderstorm
                        }
                    }
                    (Season::Spring, Weather::Thunderstorm) => {
                        let tornado_p = disaster_permille(100);
                        if roll < tornado_p {
                            Weather::TornadoWarning
                        } else if roll < tornado_p + 620 {
                            Weather::Rain
                        } else {
                            Weather::Clear
                        }
                    }
                    (Season::Spring, Weather::TornadoWarning) => {
                        if roll < 450 {
                            Weather::Thunderstorm
                        } else {
                            Weather::Rain
                        }
                    }

                    // Summer: warm Clear <-> Rain <-> Thunderstorm -> rare Hurricane
                    (Season::Summer, Weather::Clear) => {
                        if roll < 640 {
                            Weather::Clear
                        } else if roll < 900 {
                            Weather::Rain
                        } else {
                            Weather::Thunderstorm
                        }
                    }
                    (Season::Summer, Weather::Rain) => {
                        if roll < 480 {
                            Weather::Clear
                        } else if roll < 800 {
                            Weather::Rain
                        } else {
                            Weather::Thunderstorm
                        }
                    }
                    (Season::Summer, Weather::Thunderstorm) => {
                        let hurricane_p = disaster_permille(100);
                        if roll < hurricane_p {
                            Weather::Hurricane
                        } else if roll < hurricane_p + 560 {
                            Weather::Rain
                        } else {
                            Weather::Clear
                        }
                    }
                    (Season::Summer, Weather::Hurricane) => {
                        if roll < 450 {
                            Weather::Thunderstorm
                        } else {
                            Weather::Rain
                        }
                    }

                    // Autumn: steady Clear <-> Rain <-> Thunderstorm
                    (Season::Autumn, Weather::Clear) => {
                        if roll < 560 {
                            Weather::Clear
                        } else if roll < 930 {
                            Weather::Rain
                        } else {
                            Weather::Thunderstorm
                        }
                    }
                    (Season::Autumn, Weather::Rain) => {
                        if roll < 420 {
                            Weather::Clear
                        } else if roll < 860 {
                            Weather::Rain
                        } else {
                            Weather::Thunderstorm
                        }
                    }
                    (Season::Autumn, Weather::Thunderstorm) => {
                        if roll < 640 {
                            Weather::Rain
                        } else {
                            Weather::Clear
                        }
                    }

                    // Winter: Clear <-> Snow -> rare Blizzard
                    (Season::Winter, Weather::Clear) => {
                        if roll < 580 {
                            Weather::Clear
                        } else {
                            Weather::Snow
                        }
                    }
                    (Season::Winter, Weather::Snow) => {
                        let blizzard_p = disaster_permille(70);
                        if roll < blizzard_p {
                            Weather::Blizzard
                        } else if roll < blizzard_p + 430 {
                            Weather::Clear
                        } else {
                            Weather::Snow
                        }
                    }
                    (Season::Winter, Weather::Blizzard) => {
                        if roll < 800 {
                            Weather::Snow
                        } else {
                            Weather::Clear
                        }
                    }

                    // Fallback for any debug-set out-of-season severe weather
                    _ => Weather::Rain,
                };

                if next_weather != self.weather {
                    self.weather = next_weather;
                    self.events.push(SimEvent::WeatherChanged {
                        tick: current_tick,
                        weather: next_weather,
                    });
                }
                let dur_roll = self.rng.next_u32();
                let next_duration =
                    ws.roll_duration_ticks(self.config.ticks_per_second, dur_roll, next_weather);
                self.weather_ticks_remaining = next_duration;

                if matches!(
                    next_weather,
                    Weather::TornadoWarning | Weather::Hurricane | Weather::Blizzard
                ) {
                    self.disaster_cooldown_ticks =
                        ws.disaster_cooldown_ticks(self.config.ticks_per_second);
                    let volc_anchor = self.players.values().find_map(|p| {
                        let px = p.pos[0].floor() as i32;
                        let pz = p.pos[2].floor() as i32;
                        (crate::volcano::volcanic_region_hazard(self.world_seed, px, pz) >= 0.70)
                            .then(|| {
                                crate::volcano::nearest_volcano_for_pos(
                                    self.world_seed,
                                    self.world_ceiling,
                                    px,
                                    pz,
                                    260,
                                )
                            })
                            .flatten()
                    });
                    let (kind, dx, dz, vx, vz, radius, dur) =
                        if let (Some(v), true) = (volc_anchor, (self.rng.next_u32() % 100) < 35) {
                            (
                                DisasterKind::VolcanicEruption,
                                v.center_x as f64,
                                v.center_z as f64,
                                0.0,
                                0.0,
                                56.0,
                                900,
                            )
                        } else {
                            let k = match next_weather {
                                Weather::TornadoWarning => DisasterKind::Tornado,
                                Weather::Hurricane => DisasterKind::Hurricane,
                                _ => DisasterKind::BlizzardFreeze,
                            };
                            (
                                k,
                                ((self.rng.next_u32() % 128) as f64) - 64.0,
                                ((self.rng.next_u32() % 128) as f64) - 64.0,
                                0.15,
                                -0.08,
                                48.0,
                                next_duration.clamp(600, 2_400),
                            )
                        };
                    let id = format!("disaster_{current_tick}");
                    self.active_disasters.push(ActiveDisaster {
                        id: id.clone(),
                        kind,
                        x: dx,
                        z: dz,
                        vx,
                        vz,
                        radius,
                        intensity: 1.0,
                        ticks_remaining: dur,
                    });
                    self.events.push(SimEvent::DisasterSpawned {
                        tick: current_tick,
                        id,
                        kind,
                    });
                }
            } else {
                self.weather_ticks_remaining -= 1;
            }
        }

        let rain_hydrates = matches!(
            self.weather,
            Weather::Rain | Weather::Thunderstorm | Weather::Hurricane
        );

        // Lightning strike rolls during severe electrical storms + rod surge capture
        if matches!(self.weather, Weather::Thunderstorm | Weather::Hurricane)
            && (self.rng.next_u32() % 200) == 0
        {
            let strike_x = ((self.rng.next_u32() % 80) as f64) - 40.0;
            let strike_z = ((self.rng.next_u32() % 80) as f64) - 40.0;
            let rod_hit = self.lightning_rod_positions.iter().any(|rod| {
                let dx = strike_x - (rod.x as f64);
                let dz = strike_z - (rod.z as f64);
                (dx * dx + dz * dz) <= (32.0 * 32.0) && self.has_sky_access(rod.x, rod.y + 1, rod.z)
            });
            if rod_hit {
                let harvest_mult = 1.0 + self.augment_bonus_for(KinAugmentKind::LightningHarvest);
                self.battery_stored_wh =
                    (self.battery_stored_wh + 125.0 * (harvest_mult as f64)).min(10_000.0);
            } else {
                let id = format!("lightning_{current_tick}");
                self.active_disasters.push(ActiveDisaster {
                    id: id.clone(),
                    kind: DisasterKind::LightningStrike,
                    x: strike_x,
                    z: strike_z,
                    vx: 0.0,
                    vz: 0.0,
                    radius: 6.0,
                    intensity: 1.0,
                    ticks_remaining: 20,
                });
                self.events.push(SimEvent::DisasterSpawned {
                    tick: current_tick,
                    id,
                    kind: DisasterKind::LightningStrike,
                });
            }
        }

        let severe = self.weather.is_severe();
        let shield_discount = self
            .augment_bonus_for(KinAugmentKind::ShieldEfficiency)
            .min(0.75);
        let dome_demand_w: f32 = self
            .force_fields
            .iter()
            .filter(|f| f.enabled)
            .map(|f| f.required_watts(severe) * (1.0 - shield_discount))
            .sum();
        self.electrical_demand_w = dome_demand_w;

        // Step Steam Boilers, Windmills, Water Wheels & Kinetic Graph -> Dynamos -> Battery grid
        if !self.boilers.is_empty()
            || !self.dynamos.is_empty()
            || !self.windmills.is_empty()
            || !self.water_wheels.is_empty()
            || !self.kinetic_graph.nodes.is_empty()
            || !self.mechanical_belts.is_empty()
            || !self.conveyor_lifts.is_empty()
            || !self.kinetic_chutes.is_empty()
            || !self.kinetic_funnels.is_empty()
            || !self.kinetic_machines.is_empty()
            || !self.food_ovens.is_empty()
            || !self.fluid_pipes.is_empty()
            || !self.mechanical_pumps.is_empty()
            || !self.multiblock_boilers.is_empty()
            || !self.pressure_tanks.is_empty()
            || !self.steam_turbines.is_empty()
            || !self.exhaust_units.is_empty()
            || !self.crucible_foundries.is_empty()
            || !self.casting_stations.is_empty()
            || !self.distillation_stills.is_empty()
        {
            let thermal_mult = 1.0 + self.augment_bonus_for(KinAugmentKind::ThermalOutput);
            let mut total_ku_capacity = 0.0_f32;
            let mut graph_dirty = false;
            for boiler in &mut self.boilers {
                if boiler.fuel_ticks_remaining == 0 {
                    // Self-sustaining starter fuel cycle until fuel logistics are added
                    boiler.fuel_ticks_remaining = 1_200;
                }
                let mut boiler_ku = 0.0_f32;
                let mut boiler_rpm = 0.0_f32;
                if boiler.active && boiler.water_mb >= 2.0 && boiler.fuel_ticks_remaining > 0 {
                    boiler.water_mb -= 2.0;
                    boiler.fuel_ticks_remaining -= 1;
                    boiler_ku = boiler.base_ku_capacity * thermal_mult;
                    boiler_rpm = boiler.base_rpm;
                    total_ku_capacity += boiler_ku;
                }
                if let Some(existing) = self.kinetic_graph.get_node(boiler.pos).cloned() {
                    let axis = match existing.kind {
                        KineticComponentKind::Source { axis, .. }
                        | KineticComponentKind::Shaft { axis } => axis,
                        _ => KineticAxis::Z,
                    };
                    graph_dirty |= self.kinetic_graph.update_node_if_changed(
                        boiler.pos,
                        KineticComponentKind::Source {
                            axis,
                            base_rpm: boiler_rpm,
                            ku_capacity: boiler_ku,
                        },
                    );
                }
            }

            let (wm_ku, wm_dirty) = self.recompute_windmill_kinetic_nodes(false);
            total_ku_capacity += wm_ku;
            graph_dirty |= wm_dirty;
            let pipe_dt = 1.0_f32 / self.config.ticks_per_second.max(1) as f32;
            let (turbine_ku, turbine_dirty) = self.step_fluid_pipe_network(pipe_dt);
            total_ku_capacity += turbine_ku;
            graph_dirty |= turbine_dirty;
            self.step_crucible_foundries(pipe_dt);
            let wheel_count = self.water_wheels.len();
            for i in 0..wheel_count {
                let (pos, axis) = {
                    let w = &self.water_wheels[i];
                    (w.pos, w.axis)
                };
                if self.is_chunk_loaded_at(pos.x, pos.z) {
                    let radial_offsets: [(i32, i32, i32); 4] = match axis {
                        KineticAxis::X => [(0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
                        KineticAxis::Y => [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)],
                        KineticAxis::Z => [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)],
                    };
                    let mut detected: u8 = 0;
                    for (dx, dy, dz) in radial_offsets {
                        let b = self.get_block(pos.x + dx, pos.y + dy, pos.z + dz);
                        if b == crate::world::BLOCK_RIVER_WATER
                            || (is_water_block(b) && b != crate::world::BLOCK_WATER)
                        {
                            detected = detected.saturating_add(1);
                        }
                    }
                    self.water_wheels[i].flowing_sides = detected;
                }
                let (rpm, ku) = self.water_wheels[i].evaluate();
                total_ku_capacity += ku;
                if self.kinetic_graph.get_node(pos).is_some() {
                    graph_dirty |= self.kinetic_graph.update_node_if_changed(
                        pos,
                        KineticComponentKind::Source {
                            axis,
                            base_rpm: rpm,
                            ku_capacity: ku,
                        },
                    );
                }
            }

            for dynamo in &self.dynamos {
                if let Some(existing) = self.kinetic_graph.get_node(dynamo.pos).cloned() {
                    let axis = match existing.kind {
                        KineticComponentKind::Consumer { axis, .. }
                        | KineticComponentKind::Shaft { axis } => axis,
                        _ => KineticAxis::Z,
                    };
                    graph_dirty |= self.kinetic_graph.update_node_if_changed(
                        dynamo.pos,
                        KineticComponentKind::Consumer {
                            axis,
                            ku_impact: if dynamo.active {
                                dynamo.ku_per_rpm
                            } else {
                                0.0
                            },
                        },
                    );
                }
            }

            for machine in &self.kinetic_machines {
                graph_dirty |= self.kinetic_graph.update_node_if_changed(
                    machine.pos,
                    KineticComponentKind::Consumer {
                        axis: machine.axis,
                        ku_impact: machine.ku_impact,
                    },
                );
            }
            if self.kinetic_graph.belt_links.len() != self.mechanical_belts.len() {
                for belt in &self.mechanical_belts {
                    graph_dirty |= self
                        .kinetic_graph
                        .add_belt_link_unsolved(belt.start, belt.end);
                }
            }

            if graph_dirty && !self.kinetic_graph.nodes.is_empty() {
                self.kinetic_graph.solve();
            }

            let dt_sec = 1.0_f32 / self.config.ticks_per_second.max(1) as f32;
            for machine in &mut self.kinetic_machines {
                let rpm = self
                    .kinetic_graph
                    .get_node(machine.pos)
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                let below_pos = BlockPos {
                    x: machine.pos.x,
                    y: machine.pos.y - 1,
                    z: machine.pos.z,
                };
                if rpm.abs() > 1e-4
                    && matches!(
                        machine.kind,
                        KineticMachineKind::Press
                            | KineticMachineKind::Saw
                            | KineticMachineKind::Mixer
                            | KineticMachineKind::Crusher
                    )
                    && machine.input_item.is_none()
                    && machine.output_item.is_none()
                {
                    if let Some(belt) = self
                        .machine_index
                        .find(below_pos, MachineKind::MechanicalBelt)
                        .map(|bi| &mut self.mechanical_belts[bi])
                        .filter(|b| b.contains_pos(below_pos))
                    {
                        let span = belt.span_blocks();
                        let d = (below_pos.x - belt.start.x).abs()
                            + (below_pos.y - belt.start.y).abs()
                            + (below_pos.z - belt.start.z).abs();
                        let target_p = (d as f32 / span).clamp(0.0, 1.0);
                        let single_block = belt.start == belt.end;
                        if let Some(idx) = belt.items.iter().position(|it| {
                            (single_block || (it.progress - target_p).abs() <= 0.12)
                                && machine
                                    .resolve_recipe_with_packs(&it.item_id, &self.merged_recipes)
                                    .is_some()
                        }) {
                            let item_id = belt.items[idx].item_id.clone();
                            if machine.try_insert_input_with_recipes(
                                &item_id,
                                1,
                                &self.merged_recipes,
                            ) {
                                if belt.items[idx].count > 1 {
                                    belt.items[idx].count -= 1;
                                } else {
                                    belt.items.remove(idx);
                                }
                            }
                        }
                    }
                }
                let in_id_before = machine.input_item.as_ref().map(|(id, _)| id.clone());
                let produced = machine.tick_with_recipes(rpm, dt_sec, &self.merged_recipes);
                if produced {
                    if let Some(in_id) = in_id_before.as_deref() {
                        if let Some((sec_id, sec_cnt, sec_chance)) =
                            machine.resolve_secondary_output_with_packs(in_id, &self.merged_recipes)
                        {
                            let roll = (self.rng.next_u32() % 1000) as f32 / 1000.0;
                            if roll < sec_chance {
                                let placed_on_belt = self
                                    .machine_index
                                    .find(below_pos, MachineKind::MechanicalBelt)
                                    .map(|bi| &mut self.mechanical_belts[bi])
                                    .filter(|b| b.contains_pos(below_pos))
                                    .is_some_and(|belt| {
                                        let span = belt.span_blocks();
                                        let d = (below_pos.x - belt.start.x).abs()
                                            + (below_pos.y - belt.start.y).abs()
                                            + (below_pos.z - belt.start.z).abs();
                                        let p = (d as f32 / span).clamp(0.0, 1.0);
                                        belt.try_insert_machine_output(&sec_id, sec_cnt, p)
                                    });
                                if !placed_on_belt {
                                    let id = self.next_entity_uid;
                                    self.next_entity_uid += 1;
                                    self.dropped_items.push(DroppedItemEntity {
                                        id,
                                        item_id: sec_id,
                                        count: sec_cnt,
                                        pos: [
                                            machine.pos.x as f32 + 0.5,
                                            machine.pos.y as f32 + 0.25,
                                            machine.pos.z as f32 + 0.5,
                                        ],
                                        vel: [0.0, 0.12, 0.0],
                                        age_ticks: 0,
                                        pickup_delay_ticks: 6,
                                    });
                                }
                            }
                        }
                    }
                }
                if let Some((out_id, out_cnt)) = machine.output_item.clone() {
                    let mpos = machine.pos;
                    let mut released = false;
                    if let Some(belt) = self
                        .machine_index
                        .find(below_pos, MachineKind::MechanicalBelt)
                        .map(|bi| &mut self.mechanical_belts[bi])
                        .filter(|b| b.contains_pos(below_pos))
                    {
                        let b_rpm = self
                            .kinetic_graph
                            .get_node(belt.start)
                            .map(|n| n.rpm)
                            .unwrap_or(0.0);
                        let b_eff = belt.effective_rpm(b_rpm);
                        let span = belt.span_blocks();
                        let d = (below_pos.x - belt.start.x).abs()
                            + (below_pos.y - belt.start.y).abs()
                            + (below_pos.z - belt.start.z).abs();
                        let base_p = if belt.start == belt.end {
                            if b_eff >= 0.0 {
                                0.65
                            } else {
                                0.35
                            }
                        } else {
                            let step_p = if b_eff >= 0.0 {
                                0.32 / span
                            } else {
                                -0.32 / span
                            };
                            ((d as f32 / span) + step_p).clamp(0.0, 1.0)
                        };
                        if belt.try_insert_machine_output(&out_id, out_cnt, base_p) {
                            machine.output_item = None;
                            released = true;
                        }
                    }
                    if !released {
                        let out_candidates = [
                            BlockPos {
                                x: mpos.x + 1,
                                y: mpos.y,
                                z: mpos.z,
                            },
                            BlockPos {
                                x: mpos.x - 1,
                                y: mpos.y,
                                z: mpos.z,
                            },
                            BlockPos {
                                x: mpos.x,
                                y: mpos.y,
                                z: mpos.z + 1,
                            },
                            BlockPos {
                                x: mpos.x,
                                y: mpos.y,
                                z: mpos.z - 1,
                            },
                            BlockPos {
                                x: mpos.x,
                                y: mpos.y - 1,
                                z: mpos.z,
                            },
                        ];
                        for cand in out_candidates {
                            if let Some(belt) = self
                                .machine_index
                                .find(cand, MachineKind::MechanicalBelt)
                                .map(|bi| &mut self.mechanical_belts[bi])
                                .filter(|b| b.contains_pos(cand))
                            {
                                let b_rpm = self
                                    .kinetic_graph
                                    .get_node(belt.start)
                                    .map(|n| n.rpm)
                                    .unwrap_or(0.0);
                                let b_eff = belt.effective_rpm(b_rpm);
                                if b_eff.abs() > 1e-4 {
                                    let b_exit = if b_eff > 0.0 { belt.end } else { belt.start };
                                    if cand == b_exit {
                                        continue;
                                    }
                                    if belt.try_insert_at(&out_id, out_cnt, cand) {
                                        machine.output_item = None;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for oven in &mut self.food_ovens {
                let anchor = oven.anchor;
                let mut o_rpm = self
                    .kinetic_graph
                    .get_node(oven.drive_pos())
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                let below_entry = BlockPos {
                    x: anchor.x,
                    y: anchor.y - 1,
                    z: anchor.z,
                };
                if o_rpm.abs() <= 1e-4 {
                    if let Some(belt) = self
                        .machine_index
                        .find(below_entry, MachineKind::MechanicalBelt)
                        .map(|bi| &self.mechanical_belts[bi])
                        .filter(|b| b.contains_pos(below_entry))
                    {
                        let b_rpm = self
                            .kinetic_graph
                            .get_node(belt.start)
                            .map(|n| n.rpm)
                            .unwrap_or(0.0);
                        o_rpm = belt.effective_rpm(b_rpm);
                    }
                }
                if o_rpm.abs() > 1e-4 {
                    if let Some(belt) = self
                        .machine_index
                        .find(below_entry, MachineKind::MechanicalBelt)
                        .map(|bi| &mut self.mechanical_belts[bi])
                        .filter(|b| b.contains_pos(below_entry))
                    {
                        let span = belt.span_blocks();
                        let d = (below_entry.x - belt.start.x).abs()
                            + (below_entry.y - belt.start.y).abs()
                            + (below_entry.z - belt.start.z).abs();
                        let target_p = (d as f32 / span).clamp(0.0, 1.0);
                        let single_block = belt.start == belt.end;
                        if let Some(idx) = belt.items.iter().position(|it| {
                            (single_block || (it.progress - target_p).abs() <= 0.12)
                                && FoodOven::accepts_item_with_recipes(
                                    &it.item_id,
                                    &self.merged_recipes,
                                )
                        }) {
                            let item_id = belt.items[idx].item_id.clone();
                            if oven.try_insert_item_with_recipes(&item_id, 1, &self.merged_recipes)
                            {
                                if belt.items[idx].count > 1 {
                                    belt.items[idx].count -= 1;
                                } else {
                                    belt.items.remove(idx);
                                }
                            }
                        }
                    }
                }
            }
            // Pre-bucket belt hold positions in O(M + O + B) instead of O(B * (M + O)).
            let mut belt_holds: HashMap<usize, Vec<f32>> = HashMap::new();
            for machine in &self.kinetic_machines {
                if !matches!(
                    machine.kind,
                    KineticMachineKind::Press
                        | KineticMachineKind::Saw
                        | KineticMachineKind::Mixer
                        | KineticMachineKind::Crusher
                ) {
                    continue;
                }
                if machine.input_item.is_none() && machine.output_item.is_none() {
                    continue;
                }
                let m_rpm = self
                    .kinetic_graph
                    .get_node(machine.pos)
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                if m_rpm.abs() <= 1e-4 {
                    continue;
                }
                let below_pos = BlockPos {
                    x: machine.pos.x,
                    y: machine.pos.y - 1,
                    z: machine.pos.z,
                };
                if let Some(b_idx) = self
                    .machine_index
                    .find(below_pos, MachineKind::MechanicalBelt)
                {
                    let belt = &self.mechanical_belts[b_idx];
                    if belt.contains_pos(below_pos) {
                        let raw_rpm = self
                            .kinetic_graph
                            .get_node(belt.start)
                            .map(|n| n.rpm)
                            .unwrap_or(0.0);
                        let rpm = belt.effective_rpm(raw_rpm);
                        let span = belt.span_blocks();
                        let dir = if rpm >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                        let d = (below_pos.x - belt.start.x).abs()
                            + (below_pos.y - belt.start.y).abs()
                            + (below_pos.z - belt.start.z).abs();
                        let hold_p = if belt.start == belt.end {
                            if rpm >= 0.0 {
                                0.35
                            } else {
                                0.65
                            }
                        } else {
                            ((d as f32 / span) - dir * (0.32 / span)).clamp(0.0, 1.0)
                        };
                        belt_holds.entry(b_idx).or_default().push(hold_p);
                    }
                }
            }
            for oven in &self.food_ovens {
                let o_busy = oven.items.len() >= oven.max_items
                    || oven.items.iter().any(|it| it.progress < 0.22);
                if !o_busy {
                    continue;
                }
                let below_entry = BlockPos {
                    x: oven.anchor.x,
                    y: oven.anchor.y - 1,
                    z: oven.anchor.z,
                };
                if let Some(b_idx) = self
                    .machine_index
                    .find(below_entry, MachineKind::MechanicalBelt)
                {
                    let belt = &self.mechanical_belts[b_idx];
                    if belt.contains_pos(below_entry) {
                        let raw_rpm = self
                            .kinetic_graph
                            .get_node(belt.start)
                            .map(|n| n.rpm)
                            .unwrap_or(0.0);
                        let rpm = belt.effective_rpm(raw_rpm);
                        let mut o_rpm = self
                            .kinetic_graph
                            .get_node(oven.drive_pos())
                            .map(|n| n.rpm)
                            .unwrap_or(0.0);
                        if o_rpm.abs() <= 1e-4 {
                            o_rpm = rpm;
                        }
                        if o_rpm.abs() <= 1e-4 {
                            continue;
                        }
                        let span = belt.span_blocks();
                        let dir = if rpm >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                        let d = (below_entry.x - belt.start.x).abs()
                            + (below_entry.y - belt.start.y).abs()
                            + (below_entry.z - belt.start.z).abs();
                        let hold_p = if belt.start == belt.end {
                            if rpm >= 0.0 {
                                0.35
                            } else {
                                0.65
                            }
                        } else {
                            ((d as f32 / span) - dir * (0.32 / span)).clamp(0.0, 1.0)
                        };
                        belt_holds.entry(b_idx).or_default().push(hold_p);
                    }
                }
            }
            for (b_idx, belt) in self.mechanical_belts.iter_mut().enumerate() {
                let raw_rpm = self
                    .kinetic_graph
                    .get_node(belt.start)
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                let holds = belt_holds.get(&b_idx).map(|v| v.as_slice()).unwrap_or(&[]);
                belt.tick_with_holds(raw_rpm, dt_sec, holds);
            }
            // Transfer items from the exit end of any belt onto an adjacent receiving belt.
            let belt_count = self.mechanical_belts.len();
            for i in 0..belt_count {
                let raw_rpm = self
                    .kinetic_graph
                    .get_node(self.mechanical_belts[i].start)
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                let rpm = self.mechanical_belts[i].effective_rpm(raw_rpm);
                if rpm.abs() <= 1e-4 {
                    continue;
                }
                let forward = rpm > 0.0;
                let has_ready = self.mechanical_belts[i].items.iter().any(|it| {
                    if forward {
                        it.progress >= 0.99
                    } else {
                        it.progress <= 0.01
                    }
                });
                if !has_ready {
                    continue;
                }
                let (b_start, b_end) =
                    (self.mechanical_belts[i].start, self.mechanical_belts[i].end);
                let exit_pos = if forward { b_end } else { b_start };
                let step_x = if forward {
                    (b_end.x - b_start.x).signum()
                } else {
                    (b_start.x - b_end.x).signum()
                };
                let step_y = if forward {
                    (b_end.y - b_start.y).signum()
                } else {
                    (b_start.y - b_end.y).signum()
                };
                let step_z = if forward {
                    (b_end.z - b_start.z).signum()
                } else {
                    (b_start.z - b_end.z).signum()
                };
                let candidates = [
                    BlockPos {
                        x: exit_pos.x + step_x,
                        y: exit_pos.y + step_y,
                        z: exit_pos.z + step_z,
                    },
                    BlockPos {
                        x: exit_pos.x + 1,
                        y: exit_pos.y,
                        z: exit_pos.z,
                    },
                    BlockPos {
                        x: exit_pos.x - 1,
                        y: exit_pos.y,
                        z: exit_pos.z,
                    },
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y,
                        z: exit_pos.z + 1,
                    },
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y,
                        z: exit_pos.z - 1,
                    },
                ];
                let mut target_belt: Option<(usize, BlockPos)> = None;
                for cand in candidates {
                    if cand.x == exit_pos.x - step_x
                        && cand.y == exit_pos.y - step_y
                        && cand.z == exit_pos.z - step_z
                    {
                        continue;
                    }
                    if let Some(j) = self.machine_index.find(cand, MachineKind::MechanicalBelt) {
                        if j != i && self.mechanical_belts[j].contains_pos(cand) {
                            let j_raw_rpm = self
                                .kinetic_graph
                                .get_node(self.mechanical_belts[j].start)
                                .map(|n| n.rpm)
                                .unwrap_or(0.0);
                            let j_rpm = self.mechanical_belts[j].effective_rpm(j_raw_rpm);
                            if j_rpm.abs() > 1e-4 {
                                let j_exit = if j_rpm > 0.0 {
                                    self.mechanical_belts[j].end
                                } else {
                                    self.mechanical_belts[j].start
                                };
                                if cand == j_exit {
                                    continue;
                                }
                            }
                            target_belt = Some((j, cand));
                            break;
                        }
                    }
                }
                if let Some((j, target_pos)) = target_belt {
                    let ready_idx = self.mechanical_belts[i].items.iter().position(|it| {
                        if forward {
                            it.progress >= 0.99
                        } else {
                            it.progress <= 0.01
                        }
                    });
                    if let Some(r_idx) = ready_idx {
                        let (item_id, count) = (
                            self.mechanical_belts[i].items[r_idx].item_id.clone(),
                            self.mechanical_belts[i].items[r_idx].count,
                        );
                        if self.mechanical_belts[j].try_insert_at(&item_id, count, target_pos) {
                            self.mechanical_belts[i].items.remove(r_idx);
                        }
                    }
                } else {
                    let ready_idx = self.mechanical_belts[i].items.iter().position(|it| {
                        if forward {
                            it.progress >= 0.99
                        } else {
                            it.progress <= 0.01
                        }
                    });
                    if let Some(r_idx) = ready_idx {
                        let (item_id, count) = (
                            self.mechanical_belts[i].items[r_idx].item_id.clone(),
                            self.mechanical_belts[i].items[r_idx].count,
                        );
                        let machine_candidates = [
                            candidates[0],
                            candidates[1],
                            candidates[2],
                            candidates[3],
                            candidates[4],
                            BlockPos {
                                x: exit_pos.x,
                                y: exit_pos.y + 1,
                                z: exit_pos.z,
                            },
                            BlockPos {
                                x: exit_pos.x + step_x,
                                y: exit_pos.y + 1,
                                z: exit_pos.z + step_z,
                            },
                        ];
                        let mut fed_machine = false;
                        for cand in machine_candidates {
                            if let Some(m) = self
                                .machine_index
                                .find(cand, MachineKind::KineticMachine)
                                .map(|mi| &mut self.kinetic_machines[mi])
                            {
                                if m.try_insert_input_with_recipes(
                                    &item_id,
                                    count,
                                    &self.merged_recipes,
                                ) {
                                    self.mechanical_belts[i].items.remove(r_idx);
                                    fed_machine = true;
                                    break;
                                }
                            }
                        }
                        if !fed_machine {
                            let mut fed_oven = false;
                            for cand in &candidates[..5] {
                                if let Some(oven) = self
                                    .machine_index
                                    .find(*cand, MachineKind::FoodOven)
                                    .map(|oi| &mut self.food_ovens[oi])
                                    .filter(|o| o.entry_pos() == *cand)
                                {
                                    if oven.try_insert_item_with_recipes(
                                        &item_id,
                                        count,
                                        &self.merged_recipes,
                                    ) {
                                        self.mechanical_belts[i].items.remove(r_idx);
                                        fed_oven = true;
                                        break;
                                    }
                                }
                            }
                            let mut fed_lift = false;
                            if !fed_oven {
                                for cand in &candidates[..5] {
                                    if let Some(lift) = self
                                        .machine_index
                                        .find(*cand, MachineKind::ConveyorLift)
                                        .map(|li| &mut self.conveyor_lifts[li])
                                        .filter(|l| l.entry_pos() == *cand)
                                    {
                                        if lift.try_insert_entry(&item_id, count) {
                                            self.mechanical_belts[i].items.remove(r_idx);
                                            fed_lift = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if !fed_oven && !fed_lift {
                                let chute_candidates = [
                                    candidates[0],
                                    candidates[1],
                                    candidates[2],
                                    candidates[3],
                                    candidates[4],
                                    BlockPos {
                                        x: exit_pos.x,
                                        y: exit_pos.y - 1,
                                        z: exit_pos.z,
                                    },
                                ];
                                for cand in chute_candidates {
                                    if let Some(chute) = self
                                        .machine_index
                                        .find(cand, MachineKind::KineticChute)
                                        .map(|ci| &mut self.kinetic_chutes[ci])
                                        .filter(|c| c.item_id.is_none())
                                    {
                                        chute.item_id = Some(item_id);
                                        chute.count = count;
                                        chute.cooldown_ticks = 8;
                                        self.mechanical_belts[i].items.remove(r_idx);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let lift_count = self.conveyor_lifts.len();
            for i in 0..lift_count {
                let rpm = self
                    .kinetic_graph
                    .get_node(self.conveyor_lifts[i].base)
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                self.conveyor_lifts[i].tick(rpm, dt_sec);
                if rpm.abs() <= 1e-4 {
                    continue;
                }
                let upward = self.conveyor_lifts[i].upward;
                let has_ready = self.conveyor_lifts[i].items.iter().any(|it| {
                    if upward {
                        it.progress >= 0.99
                    } else {
                        it.progress <= 0.01
                    }
                });
                if !has_ready {
                    continue;
                }
                let exit_pos = self.conveyor_lifts[i].exit_pos();
                let vert_cand = if upward {
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y + 1,
                        z: exit_pos.z,
                    }
                } else {
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y - 1,
                        z: exit_pos.z,
                    }
                };
                let candidates = [
                    BlockPos {
                        x: exit_pos.x + 1,
                        y: exit_pos.y,
                        z: exit_pos.z,
                    },
                    BlockPos {
                        x: exit_pos.x - 1,
                        y: exit_pos.y,
                        z: exit_pos.z,
                    },
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y,
                        z: exit_pos.z + 1,
                    },
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y,
                        z: exit_pos.z - 1,
                    },
                    vert_cand,
                ];
                let ready_idx = self.conveyor_lifts[i].items.iter().position(|it| {
                    if upward {
                        it.progress >= 0.99
                    } else {
                        it.progress <= 0.01
                    }
                });
                if let Some(r_idx) = ready_idx {
                    let (item_id, count) = (
                        self.conveyor_lifts[i].items[r_idx].item_id.clone(),
                        self.conveyor_lifts[i].items[r_idx].count,
                    );
                    let mut transferred = false;
                    for &cand in &candidates {
                        if let Some(belt) = self
                            .machine_index
                            .find(cand, MachineKind::MechanicalBelt)
                            .map(|bi| &mut self.mechanical_belts[bi])
                            .filter(|b| b.contains_pos(cand))
                        {
                            if belt.try_insert_at(&item_id, count, cand) {
                                transferred = true;
                                break;
                            }
                        }
                    }
                    if !transferred {
                        for &cand in &candidates {
                            if let Some(m) = self
                                .machine_index
                                .find(cand, MachineKind::KineticMachine)
                                .map(|mi| &mut self.kinetic_machines[mi])
                            {
                                if m.try_insert_input_with_recipes(
                                    &item_id,
                                    count,
                                    &self.merged_recipes,
                                ) {
                                    transferred = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !transferred {
                        for &cand in &candidates {
                            if let Some(chute) = self
                                .machine_index
                                .find(cand, MachineKind::KineticChute)
                                .map(|ci| &mut self.kinetic_chutes[ci])
                                .filter(|c| c.item_id.is_none())
                            {
                                chute.item_id = Some(item_id.clone());
                                chute.count = count;
                                chute.cooldown_ticks = 8;
                                transferred = true;
                                break;
                            }
                        }
                    }
                    if !transferred {
                        for &cand in &candidates {
                            if let Some(chest) = self
                                .machine_index
                                .find(cand, MachineKind::Chest)
                                .map(|ci| &mut self.chests[ci])
                            {
                                if chest
                                    .insert_stack(ItemStack {
                                        item_id: item_id.clone(),
                                        count,
                                    })
                                    .is_none()
                                {
                                    transferred = true;
                                    break;
                                }
                            }
                        }
                    }
                    if transferred {
                        self.conveyor_lifts[i].items.remove(r_idx);
                    }
                }
            }
            let oven_count = self.food_ovens.len();
            for i in 0..oven_count {
                let anchor = self.food_ovens[i].anchor;
                let mut rpm = self
                    .kinetic_graph
                    .get_node(self.food_ovens[i].drive_pos())
                    .map(|n| n.rpm)
                    .unwrap_or(0.0);
                if rpm.abs() <= 1e-4 {
                    let below_entry = BlockPos {
                        x: anchor.x,
                        y: anchor.y - 1,
                        z: anchor.z,
                    };
                    if let Some(belt) = self
                        .mechanical_belts
                        .iter()
                        .find(|b| b.contains_pos(below_entry))
                    {
                        let b_rpm = self
                            .kinetic_graph
                            .get_node(belt.start)
                            .map(|n| n.rpm)
                            .unwrap_or(0.0);
                        rpm = belt.effective_rpm(b_rpm);
                    }
                }
                // Use surplus electrical grid power (20W) or battery reserve if no fuel is loaded.
                let tick_hours = (1.0 / self.config.ticks_per_second.max(1) as f64) / 3600.0;
                let max_battery_w = if self.battery_stored_wh > 0.0 {
                    ((self.battery_stored_wh / tick_hours.max(1e-9)) as f32).min(1_200.0)
                } else {
                    0.0
                };
                let total_after = self.electrical_demand_w + 20.0;
                let grid_has_heat = self.electrical_supplied_w >= total_after
                    || (self.battery_stored_wh > 0.0 && max_battery_w >= total_after);
                if grid_has_heat && self.food_ovens[i].fuel_remaining_sec <= 0.0 {
                    self.electrical_demand_w += 20.0;
                    self.food_ovens[i].powered_by_grid = true;
                } else {
                    self.food_ovens[i].powered_by_grid = false;
                }
                let exited = self.food_ovens[i].tick(rpm, dt_sec);
                if exited.is_empty() {
                    continue;
                }
                let exit_pos = self.food_ovens[i].exit_pos();
                let (dx, dz) = self.food_ovens[i].step_xz();
                let out_candidates = [
                    BlockPos {
                        x: exit_pos.x,
                        y: exit_pos.y - 1,
                        z: exit_pos.z,
                    },
                    BlockPos {
                        x: exit_pos.x + dx,
                        y: exit_pos.y,
                        z: exit_pos.z + dz,
                    },
                    BlockPos {
                        x: exit_pos.x + dz,
                        y: exit_pos.y,
                        z: exit_pos.z + dx,
                    },
                    BlockPos {
                        x: exit_pos.x - dz,
                        y: exit_pos.y,
                        z: exit_pos.z - dx,
                    },
                    BlockPos {
                        x: exit_pos.x + dx,
                        y: exit_pos.y - 1,
                        z: exit_pos.z + dz,
                    },
                ];
                for (out_id, out_cnt) in exited {
                    let mut transferred = false;
                    for &cand in &out_candidates {
                        if let Some(belt) = self
                            .machine_index
                            .find(cand, MachineKind::MechanicalBelt)
                            .map(|bi| &mut self.mechanical_belts[bi])
                            .filter(|b| b.contains_pos(cand))
                        {
                            let b_rpm = self
                                .kinetic_graph
                                .get_node(belt.start)
                                .map(|n| n.rpm)
                                .unwrap_or(0.0);
                            let b_eff = belt.effective_rpm(b_rpm);
                            let b_exit = if b_eff >= 0.0 { belt.end } else { belt.start };
                            if cand == b_exit && belt.start != belt.end {
                                continue;
                            }
                            if belt.try_insert_at(&out_id, out_cnt, cand) {
                                transferred = true;
                                break;
                            }
                        }
                    }
                    if !transferred {
                        for &cand in &out_candidates {
                            if let Some(lift) = self
                                .machine_index
                                .find(cand, MachineKind::ConveyorLift)
                                .map(|li| &mut self.conveyor_lifts[li])
                                .filter(|l| l.entry_pos() == cand)
                            {
                                if lift.try_insert_entry(&out_id, out_cnt) {
                                    transferred = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !transferred {
                        for &cand in &out_candidates {
                            if let Some(chute) = self
                                .machine_index
                                .find(cand, MachineKind::KineticChute)
                                .map(|ci| &mut self.kinetic_chutes[ci])
                                .filter(|c| c.item_id.is_none())
                            {
                                chute.item_id = Some(out_id.clone());
                                chute.count = out_cnt;
                                chute.cooldown_ticks = 8;
                                transferred = true;
                                break;
                            }
                        }
                    }
                    if !transferred {
                        for &cand in &out_candidates {
                            if let Some(chest) = self
                                .machine_index
                                .find(cand, MachineKind::Chest)
                                .map(|ci| &mut self.chests[ci])
                            {
                                if chest
                                    .insert_stack(ItemStack {
                                        item_id: out_id.clone(),
                                        count: out_cnt,
                                    })
                                    .is_none()
                                {
                                    transferred = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !transferred {
                        match &mut self.food_ovens[i].output_buffer {
                            None => {
                                self.food_ovens[i].output_buffer = Some((out_id, out_cnt));
                            }
                            Some((cur_id, cur_cnt))
                                if *cur_id == out_id && *cur_cnt + out_cnt <= 64 =>
                            {
                                *cur_cnt += out_cnt;
                            }
                            _ => {
                                self.food_ovens[i].items.push(FoodOvenItem {
                                    item_id: out_id,
                                    count: out_cnt,
                                    progress: 1.0,
                                    cook_secs: 0.0,
                                    burn_secs: 0.0,
                                    custom_recipe: None,
                                });
                            }
                        }
                    }
                }
            }
            let chute_count = self.kinetic_chutes.len();
            for i in 0..chute_count {
                if self.kinetic_chutes[i].cooldown_ticks > 0 {
                    self.kinetic_chutes[i].cooldown_ticks -= 1;
                    continue;
                }
                if self.kinetic_chutes[i].item_id.is_none() {
                    let above = BlockPos {
                        x: self.kinetic_chutes[i].pos.x,
                        y: self.kinetic_chutes[i].pos.y + 1,
                        z: self.kinetic_chutes[i].pos.z,
                    };
                    if let Some(m) = self
                        .machine_index
                        .find(above, MachineKind::KineticMachine)
                        .map(|mi| &mut self.kinetic_machines[mi])
                    {
                        if let Some((out_id, out_cnt)) = m.output_item.take() {
                            self.kinetic_chutes[i].item_id = Some(out_id);
                            self.kinetic_chutes[i].count = out_cnt;
                        }
                    }
                }
                let Some(item_id) = self.kinetic_chutes[i].item_id.clone() else {
                    continue;
                };
                let count = self.kinetic_chutes[i].count;
                let below = BlockPos {
                    x: self.kinetic_chutes[i].pos.x,
                    y: self.kinetic_chutes[i].pos.y - 1,
                    z: self.kinetic_chutes[i].pos.z,
                };
                let mut moved = false;
                if let Some(belt) = self
                    .machine_index
                    .find(below, MachineKind::MechanicalBelt)
                    .map(|bi| &mut self.mechanical_belts[bi])
                    .filter(|b| b.contains_pos(below))
                {
                    if belt.try_insert_at(&item_id, count, below) {
                        moved = true;
                    }
                } else if let Some(lift) = self
                    .machine_index
                    .find(below, MachineKind::ConveyorLift)
                    .map(|li| &mut self.conveyor_lifts[li])
                    .filter(|l| l.entry_pos() == below)
                {
                    if lift.try_insert_entry(&item_id, count) {
                        moved = true;
                    }
                } else if let Some(chest) = self
                    .machine_index
                    .find(below, MachineKind::Chest)
                    .map(|ci| &mut self.chests[ci])
                {
                    if chest
                        .insert_stack(ItemStack {
                            item_id: item_id.clone(),
                            count,
                        })
                        .is_none()
                    {
                        moved = true;
                    }
                } else if let Some(m) = self
                    .machine_index
                    .find(below, MachineKind::KineticMachine)
                    .map(|mi| &mut self.kinetic_machines[mi])
                {
                    if m.try_insert_input(&item_id, count) {
                        moved = true;
                    }
                } else if let Some(j) = self
                    .machine_index
                    .find(below, MachineKind::KineticChute)
                    .filter(|&j| j != i && self.kinetic_chutes[j].item_id.is_none())
                {
                    self.kinetic_chutes[j].item_id = Some(item_id);
                    self.kinetic_chutes[j].count = count;
                    self.kinetic_chutes[j].cooldown_ticks = 8;
                    moved = true;
                }
                if moved {
                    self.kinetic_chutes[i].item_id = None;
                    self.kinetic_chutes[i].count = 0;
                    self.kinetic_chutes[i].cooldown_ticks = 8;
                }
            }
            let funnel_count = self.kinetic_funnels.len();
            for i in 0..funnel_count {
                if self.kinetic_funnels[i].cooldown_ticks > 0 {
                    self.kinetic_funnels[i].cooldown_ticks -= 1;
                    continue;
                }
                let (pos, facing, extract, filter) = {
                    let f = &self.kinetic_funnels[i];
                    (f.pos, f.facing, f.extract_from_chest, f.filter_item.clone())
                };
                let chest_pos = BlockPos {
                    x: pos.x - facing.0,
                    y: pos.y - facing.1,
                    z: pos.z - facing.2,
                };
                let target_pos = BlockPos {
                    x: pos.x + facing.0,
                    y: pos.y + facing.1,
                    z: pos.z + facing.2,
                };
                let mut transferred = false;
                if let Some(ci) = self.machine_index.find(chest_pos, MachineKind::Chest) {
                    if extract {
                        let chest = &mut self.chests[ci];
                        let slot_idx = chest.slots.iter().position(|s| match s {
                            Some(st) if st.count > 0 => {
                                filter.as_ref().is_none_or(|flt| flt == &st.item_id)
                            }
                            _ => false,
                        });
                        if let Some(si) = slot_idx {
                            if let Some(ref mut st) = chest.slots[si] {
                                let item_id = st.item_id.clone();
                                if let Some(belt) = self
                                    .machine_index
                                    .find(target_pos, MachineKind::MechanicalBelt)
                                    .map(|bi| &mut self.mechanical_belts[bi])
                                    .filter(|b| b.contains_pos(target_pos))
                                {
                                    if belt.try_insert_at(&item_id, 1, target_pos) {
                                        st.count -= 1;
                                        if st.count == 0 {
                                            chest.slots[si] = None;
                                        }
                                        transferred = true;
                                    }
                                } else if let Some(lift) = self
                                    .machine_index
                                    .find(target_pos, MachineKind::ConveyorLift)
                                    .map(|li| &mut self.conveyor_lifts[li])
                                    .filter(|l| l.entry_pos() == target_pos)
                                {
                                    if lift.try_insert_entry(&item_id, 1) {
                                        st.count -= 1;
                                        if st.count == 0 {
                                            chest.slots[si] = None;
                                        }
                                        transferred = true;
                                    }
                                } else if let Some(m) = self
                                    .machine_index
                                    .find(target_pos, MachineKind::KineticMachine)
                                    .map(|mi| &mut self.kinetic_machines[mi])
                                {
                                    if m.try_insert_input(&item_id, 1) {
                                        st.count -= 1;
                                        if st.count == 0 {
                                            chest.slots[si] = None;
                                        }
                                        transferred = true;
                                    }
                                }
                            }
                        }
                    } else if let Some(belt) = self
                        .machine_index
                        .find(target_pos, MachineKind::MechanicalBelt)
                        .map(|bi| &mut self.mechanical_belts[bi])
                        .filter(|b| b.contains_pos(target_pos))
                    {
                        let chest = &mut self.chests[ci];
                        let span = belt.span_blocks();
                        let d = (target_pos.x - belt.start.x).abs()
                            + (target_pos.y - belt.start.y).abs()
                            + (target_pos.z - belt.start.z).abs();
                        let target_p = (d as f32 / span).clamp(0.0, 1.0);
                        if let Some(idx) = belt.items.iter().position(|it| {
                            (it.progress - target_p).abs() <= 0.15
                                && filter.as_ref().is_none_or(|flt| flt == &it.item_id)
                        }) {
                            let item_id = belt.items[idx].item_id.clone();
                            let count = belt.items[idx].count;
                            match chest.insert_stack(ItemStack { item_id, count }) {
                                None => {
                                    belt.items.remove(idx);
                                    transferred = true;
                                }
                                Some(leftover) if leftover.count < count => {
                                    belt.items[idx].count = leftover.count;
                                    transferred = true;
                                }
                                Some(_) => {}
                            }
                        }
                    }
                }
                if transferred {
                    self.kinetic_funnels[i].cooldown_ticks = 8;
                }
            }

            let unlinked_dynamo_load: f32 = self
                .dynamos
                .iter()
                .filter(|d| d.active && self.kinetic_graph.get_node(d.pos).is_none())
                .map(|d| d.target_rpm * d.ku_per_rpm)
                .sum();
            let overloaded = unlinked_dynamo_load > total_ku_capacity;
            let load_scale = if unlinked_dynamo_load <= 0.0 {
                0.0
            } else if overloaded {
                (total_ku_capacity / unlinked_dynamo_load).clamp(0.0, 1.0)
            } else {
                1.0
            };

            let mut generated_watts = 0.0_f32;
            for dynamo in &mut self.dynamos {
                if dynamo.active {
                    let effective_rpm = if let Some(node) = self.kinetic_graph.get_node(dynamo.pos)
                    {
                        node.rpm.abs()
                    } else {
                        dynamo.target_rpm * load_scale
                    };
                    let raw_watts = effective_rpm * dynamo.watts_per_rpm;
                    dynamo.current_watts = if dynamo.max_watts > 0.0 {
                        raw_watts.min(dynamo.max_watts)
                    } else {
                        raw_watts
                    };
                    generated_watts += dynamo.current_watts;
                } else {
                    dynamo.current_watts = 0.0;
                }
            }

            let tick_hours = (1.0 / self.config.ticks_per_second.max(1) as f64) / 3600.0;
            let surplus = generated_watts - self.electrical_demand_w;
            let supplied_w = if surplus >= 0.0 {
                self.battery_stored_wh =
                    (self.battery_stored_wh + (surplus as f64) * tick_hours).min(10_000.0);
                generated_watts
            } else {
                let deficit = (-surplus).min(1_200.0) as f64;
                let needed_wh = deficit * tick_hours;
                if self.battery_stored_wh >= needed_wh {
                    self.battery_stored_wh -= needed_wh;
                    generated_watts + (deficit as f32)
                } else {
                    let avail_w = (self.battery_stored_wh / tick_hours.max(1e-9)) as f32;
                    self.battery_stored_wh = 0.0;
                    generated_watts + avail_w
                }
            };
            self.electrical_supplied_w = supplied_w;
            let graph_ku_load: f32 = self
                .kinetic_graph
                .networks
                .iter()
                .map(|n| n.total_ku_load)
                .sum();
            let graph_ku_cap: f32 = self
                .kinetic_graph
                .networks
                .iter()
                .map(|n| n.total_ku_capacity)
                .sum();
            let graph_overloaded = self.kinetic_graph.networks.iter().any(|n| n.overloaded);
            self.kinetic_summary = KineticGridSummary {
                total_ku_capacity: total_ku_capacity.max(graph_ku_cap),
                total_ku_load: graph_ku_load + unlinked_dynamo_load,
                overloaded: graph_overloaded || overloaded,
                generated_watts,
            };
        }

        let power_ratio = if dome_demand_w <= 0.0 {
            1.0
        } else {
            self.electrical_supplied_w / dome_demand_w
        };
        for emitter in &mut self.force_fields {
            emitter.active = emitter.enabled && power_ratio >= 0.95;
        }

        if !self.crop_plots.is_empty() {
            let tornadoes: Vec<(f64, f64, f64)> = if self.active_disasters.is_empty() {
                Vec::new()
            } else {
                self.active_disasters
                    .iter()
                    .filter(|d| matches!(d.kind, DisasterKind::Tornado | DisasterKind::Hurricane))
                    .map(|d| {
                        let r = d.radius as f64;
                        (d.x, d.z, r * r)
                    })
                    .collect()
            };
            let blizzards: Vec<(f64, f64, f64)> = if self.active_disasters.is_empty() {
                Vec::new()
            } else {
                self.active_disasters
                    .iter()
                    .filter(|d| matches!(d.kind, DisasterKind::BlizzardFreeze))
                    .map(|d| {
                        let r = d.radius as f64;
                        (d.x, d.z, r * r)
                    })
                    .collect()
            };
            let eruptions: Vec<(f64, f64, f64)> = if self.active_disasters.is_empty() {
                Vec::new()
            } else {
                self.active_disasters
                    .iter()
                    .filter(|d| matches!(d.kind, DisasterKind::VolcanicEruption))
                    .map(|d| {
                        let r = d.radius as f64;
                        (d.x, d.z, r * r)
                    })
                    .collect()
            };
            let domes: Vec<(f64, f64, f64, bool, bool)> = if self.force_fields.is_empty() {
                Vec::new()
            } else {
                self.force_fields
                    .iter()
                    .filter(|f| f.active)
                    .map(|f| {
                        (
                            f.pos.x as f64,
                            f.pos.z as f64,
                            f.radius_blocks * f.radius_blocks,
                            f.shields_wind,
                            f.shields_frost,
                        )
                    })
                    .collect()
            };

            let custom_season_mult = self.calendar.custom_growth_multiplier;
            let current_season = self.calendar.current_season;
            let world_seed = self.world_seed;
            let crop_aug_mult = 1.0 + self.augment_bonus_for(KinAugmentKind::CropAndCargoBoost);
            let pack_biomes = &self.pack_biomes;
            let chunks_ref = &self.chunks;

            for plot in &mut self.crop_plots {
                let sky_open = {
                    let (cx, cz, lx, lz) = world_to_chunk_coord(plot.pos.x, plot.pos.z);
                    chunks_ref
                        .get(&(cx, cz))
                        .map(|chunk| !chunk.has_roof_above(lx, plot.pos.y, lz))
                        .unwrap_or(true)
                };
                let px = plot.pos.x as f64;
                let pz = plot.pos.z as f64;
                let hit_wind = sky_open
                    && !tornadoes.is_empty()
                    && tornadoes
                        .iter()
                        .any(|(dx, dz, r_sq)| (px - dx).powi(2) + (pz - dz).powi(2) <= *r_sq);
                let hit_frost = sky_open
                    && !blizzards.is_empty()
                    && blizzards
                        .iter()
                        .any(|(dx, dz, r_sq)| (px - dx).powi(2) + (pz - dz).powi(2) <= *r_sq);
                let hit_eruption = sky_open
                    && !eruptions.is_empty()
                    && eruptions
                        .iter()
                        .any(|(dx, dz, r_sq)| (px - dx).powi(2) + (pz - dz).powi(2) <= *r_sq);
                let shielded_w = hit_wind
                    && domes.iter().any(|(fx, fz, r_sq, w, _)| {
                        *w && (px - fx).powi(2) + (pz - fz).powi(2) <= *r_sq
                    });
                let shielded_f = hit_frost
                    && domes.iter().any(|(fx, fz, r_sq, _, f)| {
                        *f && (px - fx).powi(2) + (pz - fz).powi(2) <= *r_sq
                    });
                let shielded_e = hit_eruption
                    && domes.iter().any(|(fx, fz, r_sq, w, f)| {
                        (*w || *f) && (px - fx).powi(2) + (pz - fz).powi(2) <= *r_sq
                    });

                let hydrated = (sky_open && rain_hydrates) || plot.hydrated;
                let uprooted = (hit_wind && !shielded_w) || (hit_eruption && !shielded_e);
                let frozen = hit_frost && !shielded_f;

                plot.hydrated = hydrated;
                if uprooted {
                    plot.stage = 0;
                    plot.ticks_in_stage = 0;
                    continue;
                }
                if frozen {
                    plot.ticks_in_stage = 0;
                    continue;
                }
                if plot.stage < plot.max_stage {
                    let season_mult = custom_season_mult.unwrap_or_else(|| {
                        let biomes = if pack_biomes.is_empty() {
                            builtin_biomes()
                        } else {
                            pack_biomes
                        };
                        let idx = match plot.cached_biome_idx {
                            Some(i) if i < biomes.len() => i,
                            _ => {
                                let biome =
                                    sample_biome_at(world_seed, plot.pos.x, plot.pos.z, biomes);
                                let found =
                                    biomes.iter().position(|b| b.id == biome.id).unwrap_or(0);
                                plot.cached_biome_idx = Some(found);
                                found
                            }
                        };
                        biome_crop_growth_multiplier(&biomes[idx], current_season)
                    });
                    let hydro_mult = if plot.hydrated {
                        plot.hydrated_speed_multiplier
                    } else {
                        1.0
                    };
                    let speed = (season_mult * hydro_mult * crop_aug_mult).max(0.1);
                    plot.ticks_in_stage += 1;
                    let needed = ((plot.growth_ticks_per_stage as f32) / speed)
                        .ceil()
                        .max(1.0) as u32;
                    if plot.ticks_in_stage >= needed {
                        plot.ticks_in_stage = 0;
                        plot.stage += 1;
                    }
                }
            }
        }

        // Step in-world Arc Furnaces (autonomous timed smelting/baking).
        for f in &mut self.world_furnaces {
            let Some((ref in_id, in_cnt)) = f.input_item else {
                f.progress_ticks = 0;
                f.pending_output = None;
                continue;
            };
            let (out_id, out_cnt, dur) = if let Some((ref p_id, p_cnt)) = f.pending_output {
                (p_id.as_str(), p_cnt, f.total_ticks.max(1))
            } else if let Some(res) = WorldFurnace::resolve_smelt(in_id) {
                res
            } else {
                f.progress_ticks = 0;
                continue;
            };
            let output_ready = match &f.output_item {
                None => true,
                Some((cur_out, cur_cnt)) => cur_out == out_id && *cur_cnt + out_cnt <= 64,
            };
            if !output_ready || f.fuel_ticks_remaining == 0 {
                continue;
            }
            f.fuel_ticks_remaining -= 1;
            f.total_ticks = dur;
            f.progress_ticks += 1;
            if f.progress_ticks >= f.total_ticks {
                f.progress_ticks = 0;
                let out_id_owned = out_id.to_string();
                if in_cnt <= 1 {
                    f.input_item = None;
                    f.pending_output = None;
                } else if let Some((_, ref mut c)) = f.input_item {
                    *c -= 1;
                }
                if let Some((_, ref mut oc)) = f.output_item {
                    *oc += out_cnt;
                } else {
                    f.output_item = Some((out_id_owned, out_cnt));
                }
            }
        }

        // Step active timed crafting queues without touching deterministic world RNG
        if !self.player_crafting_queues.is_empty() {
            let queue_pids: Vec<u64> = self.player_crafting_queues.keys().copied().collect();
            for pid in queue_pids {
                if let (Some(inv), Some(queue)) = (
                    self.player_inventories.get_mut(&pid),
                    self.player_crafting_queues.get_mut(&pid),
                ) {
                    if step_crafting_queue(inv, queue).is_some() {
                        self.dirty_inventory_players.insert(pid);
                    }
                }
            }
        }

        let tps = self.config.ticks_per_second.max(1) as f32;
        for (&pid, state) in &mut self.player_health {
            state.invuln_ticks = state.invuln_ticks.saturating_sub(1);
            state.shield_cooldown_ticks = state.shield_cooldown_ticks.saturating_sub(1);
            state.damage_flash_ticks = state.damage_flash_ticks.saturating_sub(1);
            if state.hp > 0.0 && state.hp < state.max_hp {
                let regen = self
                    .player_characters
                    .get(&pid)
                    .map(|p| p.modifiers().regen_hp_per_sec)
                    .unwrap_or(0.0);
                if regen > 0.0 {
                    state.hp = (state.hp + regen / tps).min(state.max_hp);
                }
            }
        }
        for kin in &mut self.wild_kin {
            kin.attack_cooldown_ticks = kin.attack_cooldown_ticks.saturating_sub(1);
        }

        // Aggressive wild Kin pursuit & melee strikes against nearby Survival players (every tick for smooth movement)
        if !self.wild_kin.is_empty() && !self.players.is_empty() {
            let has_encounters = !self.active_encounters.is_empty();
            let mut sp_stack: [(u64, [f32; 3]); 8] = [(0, [0.0; 3]); 8];
            let mut sp_len = 0usize;
            let mut sp_overflow: Vec<(u64, [f32; 3])> = Vec::new();
            for (pid, p) in &self.players {
                // Players in Creative mode or currently in an active Kin battle are protected
                // from aggressive wild Kin pursuit and attacks.
                if self
                    .player_modes
                    .get(pid)
                    .copied()
                    .unwrap_or(GameMode::Survival)
                    != GameMode::Creative
                    && !self.active_encounters.contains_key(pid)
                {
                    if sp_len < sp_stack.len() {
                        sp_stack[sp_len] = (*pid, p.pos);
                        sp_len += 1;
                    } else {
                        if sp_overflow.is_empty() {
                            sp_overflow.extend_from_slice(&sp_stack);
                        }
                        sp_overflow.push((*pid, p.pos));
                    }
                }
            }
            let survival_players: &[(u64, [f32; 3])] = if !sp_overflow.is_empty() {
                &sp_overflow
            } else {
                &sp_stack[..sp_len]
            };

            let is_night_now = self.is_night();
            if !survival_players.is_empty() {
                let mut pending_hits: Vec<(u64, f32, String)> = Vec::new();
                for idx in 0..self.wild_kin.len() {
                    let kin_id = self.wild_kin[idx].id;
                    if self.wild_kin[idx].behavior == KinBehavior::Panicking {
                        continue;
                    }
                    if has_encounters
                        && self
                            .active_encounters
                            .values()
                            .any(|e| e.wild_entity_id == kin_id)
                    {
                        continue;
                    }
                    let kpos = self.wild_kin[idx].pos;
                    let mut nearest: Option<(u64, [f32; 3], f32)> = None;
                    for &(pid, ppos) in survival_players {
                        let dx = ppos[0] - kpos[0];
                        let dy = ppos[1] - kpos[1];
                        let dz = ppos[2] - kpos[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if nearest.map(|(_, _, best)| d2 < best).unwrap_or(true) {
                            nearest = Some((pid, ppos, d2));
                        }
                    }
                    let Some((target_pid, target_pos, dist_sq)) = nearest else {
                        continue;
                    };
                    let nocturnal = kin_is_nocturnal(
                        &self.wild_kin[idx].species_id,
                        &self.wild_kin[idx].primary_element,
                        self.wild_kin[idx].body_archetype,
                    );
                    let kin_in_sanctuary = kpos[0].hypot(kpos[2]) <= SPAWN_SANCTUARY_RADIUS;
                    let target_in_sanctuary =
                        target_pos[0].hypot(target_pos[2]) <= SPAWN_SANCTUARY_RADIUS;
                    if self.wild_kin[idx].disposition == KinDisposition::Wary
                        && !kin_in_sanctuary
                        && self.wild_kin[idx].aggression_tendency >= 0.45
                        && dist_sq <= 5.2 * 5.2
                    {
                        let biomes: &[BiomeDefPack] = if self.pack_biomes.is_empty() {
                            builtin_biomes()
                        } else {
                            &self.pack_biomes
                        };
                        let in_cave = !self.chunks.is_empty()
                            && self.is_subterranean_cave_at(
                                kpos[0].floor() as i32,
                                (kpos[1].floor() as i32) + 1,
                                kpos[2].floor() as i32,
                                biomes,
                            );
                        let wary_radius = if in_cave {
                            2.2
                        } else if is_night_now && nocturnal {
                            5.2
                        } else {
                            3.5
                        };
                        if dist_sq <= wary_radius * wary_radius {
                            self.wild_kin[idx].disposition = KinDisposition::Aggressive;
                        }
                    }
                    if self.wild_kin[idx].disposition != KinDisposition::Aggressive {
                        continue;
                    }
                    // Wild predators outside the spawn sanctuary must not chase players inside it.
                    if !kin_in_sanctuary && target_in_sanctuary {
                        continue;
                    }
                    // Sleeping diurnal Kin won't agro unless the player walks very close
                    if self.wild_kin[idx].behavior == KinBehavior::Sleeping && dist_sq > 5.0 * 5.0 {
                        continue;
                    }
                    let chase_radius = if is_night_now && !nocturnal {
                        14.0
                    } else {
                        18.0
                    };
                    if dist_sq > chase_radius * chase_radius {
                        continue;
                    }
                    self.wild_kin[idx].behavior = KinBehavior::Stalking;

                    let dx = target_pos[0] - kpos[0];
                    let dz = target_pos[2] - kpos[2];
                    let horiz_dist = dx.hypot(dz);
                    let target_yaw = dz.atan2(dx);
                    let mut dyaw = target_yaw - self.wild_kin[idx].yaw;
                    while dyaw > std::f32::consts::PI {
                        dyaw -= std::f32::consts::TAU;
                    }
                    while dyaw < -std::f32::consts::PI {
                        dyaw += std::f32::consts::TAU;
                    }
                    self.wild_kin[idx].yaw += dyaw.clamp(-0.32, 0.32);

                    if horiz_dist > 1.55 {
                        let can_fly = kin_can_fly(
                            &self.wild_kin[idx].species_id,
                            self.wild_kin[idx].body_archetype,
                        );
                        let pure_swimmer = kin_is_pure_swimmer(
                            &self.wild_kin[idx].species_id,
                            self.wild_kin[idx].body_archetype,
                        );
                        let step = 0.145_f32.min(horiz_dist - 1.35).max(0.0);
                        let nx = kpos[0] + (dx / horiz_dist.max(0.001)) * step;
                        let nz = kpos[2] + (dz / horiz_dist.max(0.001)) * step;
                        if self.chunks.is_empty() {
                            self.wild_kin[idx].pos = [nx, kpos[1], nz];
                        } else {
                            let biomes: &[BiomeDefPack] = if self.pack_biomes.is_empty() {
                                builtin_biomes()
                            } else {
                                &self.pack_biomes
                            };
                            let iwx = nx.floor() as i32;
                            let iwz = nz.floor() as i32;
                            if pure_swimmer {
                                if let Some((floor_y, surf_y)) =
                                    self.find_kin_water_column_with_biomes(iwx, iwz, biomes)
                                {
                                    let min_y = floor_y as f32 + 0.35;
                                    let max_y = (surf_y as f32 - 0.20).max(min_y);
                                    let desired_y = (target_pos[1] + 0.3).clamp(min_y, max_y);
                                    let ny = kpos[1] + (desired_y - kpos[1]).clamp(-0.18, 0.18);
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                }
                            } else if can_fly {
                                let kwy = kpos[1].floor() as i32;
                                if self.is_subterranean_cave_at(iwx, kwy, iwz, biomes) {
                                    if let Some((floor_y, ceil_y, _)) =
                                        self.find_kin_cave_floor_near_y(iwx, kwy, iwz, 10, biomes)
                                    {
                                        let min_y = floor_y as f32 + 0.35;
                                        let max_y = (ceil_y as f32 - 1.15).max(min_y);
                                        let desired_y = (target_pos[1] + 0.45).clamp(min_y, max_y);
                                        let ny = kpos[1] + (desired_y - kpos[1]).clamp(-0.18, 0.18);
                                        self.wild_kin[idx].pos = [nx, ny, nz];
                                    }
                                } else {
                                    let (gy, _) =
                                        self.find_kin_ground_y_with_biomes(iwx, iwz, biomes);
                                    let desired_y = (target_pos[1] + 0.45).max(gy as f32);
                                    let ny = kpos[1] + (desired_y - kpos[1]).clamp(-0.18, 0.18);
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                }
                            } else if let Some((gy, is_w)) = self.find_kin_footprint_ground_y(
                                nx,
                                kpos[1],
                                nz,
                                self.wild_kin[idx].size_scale,
                                biomes,
                            ) {
                                if !is_w
                                    || kin_can_swim(
                                        &self.wild_kin[idx].species_id,
                                        &self.wild_kin[idx].primary_element,
                                        self.wild_kin[idx].body_archetype,
                                    )
                                {
                                    let lava_tol = kin_is_lava_tolerant(
                                        &self.wild_kin[idx].primary_element,
                                        self.wild_kin[idx].secondary_element.as_deref(),
                                    );
                                    if lava_tol
                                        || self.is_pos_in_lava_hazard([nx, gy as f32, nz])
                                            == (false, false)
                                    {
                                        self.wild_kin[idx].pos = [nx, gy as f32, nz];
                                    }
                                }
                            }
                        }
                    }

                    let strike_reach = 2.65 * self.wild_kin[idx].size_scale.clamp(0.8, 1.5);
                    let new_kpos = self.wild_kin[idx].pos;
                    let strike_dist_sq = (target_pos[0] - new_kpos[0]).powi(2)
                        + (target_pos[1] - new_kpos[1]).powi(2)
                        + (target_pos[2] - new_kpos[2]).powi(2);
                    if strike_dist_sq <= strike_reach * strike_reach
                        && self.wild_kin[idx].attack_cooldown_ticks == 0
                    {
                        let dmg = self.wild_kin[idx].attack_damage.max(5.0);
                        let src = self.wild_kin[idx].name.clone();
                        self.wild_kin[idx].attack_cooldown_ticks = 28;
                        pending_hits.push((target_pid, dmg, src));
                    }
                }
                for (pid, dmg, src) in pending_hits {
                    if !self.active_encounters.contains_key(&pid) {
                        self.apply_damage_to_player(pid, dmg, &src, false);
                    }
                }
            }
        }

        const MAX_SIM_EVENTS: usize = 1024;
        if self.events.len() > MAX_SIM_EVENTS {
            let excess = self.events.len() - MAX_SIM_EVENTS;
            self.events.drain(..excess);
        }
        // Active partner Kin companion AI (follow, defend against aggressive Kin, forage, cheer, mount sync)
        self.tick_partner_kin();

        // Smooth wild Kin wandering, ecological behaviors, despawning, & denser biome-aware spawning
        if !self.chunks.is_empty() {
            let has_encounters = !self.active_encounters.is_empty();
            let pack_biomes_taken = std::mem::take(&mut self.pack_biomes);
            let biomes: &[BiomeDefPack] = if pack_biomes_taken.is_empty() {
                builtin_biomes()
            } else {
                &pack_biomes_taken
            };
            let is_night_now = self.is_night();

            let spawn_anchor = self.spawn_pos();
            let mut anchor_stack: [[f32; 4]; 8] =
                [[spawn_anchor[0], spawn_anchor[1], spawn_anchor[2], 0.0]; 8];
            let mut anchor_len = 0usize;
            let mut anchor_overflow: Vec<[f32; 4]> = Vec::new();
            if self.players.is_empty() {
                anchor_len = 1;
            } else {
                for p in self.players.values() {
                    let is_ug = if self.is_subterranean_cave_at(
                        p.pos[0].floor() as i32,
                        (p.pos[1] + 1.0).floor() as i32,
                        p.pos[2].floor() as i32,
                        biomes,
                    ) {
                        1.0
                    } else {
                        0.0
                    };
                    let pt = [p.pos[0], p.pos[1], p.pos[2], is_ug];
                    if anchor_len < anchor_stack.len() {
                        anchor_stack[anchor_len] = pt;
                        anchor_len += 1;
                    } else {
                        if anchor_overflow.is_empty() {
                            anchor_overflow.extend_from_slice(&anchor_stack);
                        }
                        anchor_overflow.push(pt);
                    }
                }
            }
            let player_anchors: &[[f32; 4]] = if !anchor_overflow.is_empty() {
                &anchor_overflow
            } else {
                &anchor_stack[..anchor_len]
            };

            if current_tick % 8 == 0 {
                const KIN_DESPAWN_RADIUS_SQ: f32 = 104.0 * 104.0;
                let active_encounters = &self.active_encounters;
                self.wild_kin.retain(|kin| {
                    if has_encounters
                        && active_encounters
                            .values()
                            .any(|e| e.wild_entity_id == kin.id)
                    {
                        return true;
                    }
                    player_anchors.iter().any(|&[ax, ay, az, is_ug]| {
                        let dx = kin.pos[0] - ax;
                        let dz = kin.pos[2] - az;
                        dx * dx + dz * dz <= KIN_DESPAWN_RADIUS_SQ
                            && (is_ug < 0.5 || (kin.pos[1] - ay).abs() <= 56.0)
                    })
                });
            }

            let mut dead_wild_indices: Vec<usize> = Vec::new();
            for idx in 0..self.wild_kin.len() {
                let kin_id = self.wild_kin[idx].id;
                if has_encounters
                    && self
                        .active_encounters
                        .values()
                        .any(|e| e.wild_entity_id == kin_id)
                {
                    continue;
                }
                let lava_tolerant = kin_is_lava_tolerant(
                    &self.wild_kin[idx].primary_element,
                    self.wild_kin[idx].secondary_element.as_deref(),
                );
                let (in_lava, on_magma) = self.is_pos_in_lava_hazard(self.wild_kin[idx].pos);
                if !lava_tolerant && (in_lava || on_magma) {
                    self.wild_kin[idx].behavior = KinBehavior::Panicking;
                    self.wild_kin[idx].behavior_ticks = self.wild_kin[idx].behavior_ticks.max(45);
                    let dmg = if in_lava && (current_tick + kin_id) % 10 == 0 {
                        (self.wild_kin[idx].max_hp / 8).max(3)
                    } else if on_magma && (current_tick + kin_id) % 16 == 0 {
                        2
                    } else {
                        0
                    };
                    if dmg > 0 {
                        self.wild_kin[idx].hp = self.wild_kin[idx].hp.saturating_sub(dmg);
                        if self.wild_kin[idx].hp == 0 {
                            dead_wild_indices.push(idx);
                            continue;
                        }
                    }
                }
                if self.wild_kin[idx].behavior != KinBehavior::Panicking
                    && self.wild_kin[idx].disposition == KinDisposition::Aggressive
                {
                    let near_survival = self.players.iter().any(|(pid, p)| {
                        self.player_modes
                            .get(pid)
                            .copied()
                            .unwrap_or(GameMode::Survival)
                            != GameMode::Creative
                            && !self.active_encounters.contains_key(pid)
                            && (p.pos[0] - self.wild_kin[idx].pos[0])
                                .hypot(p.pos[2] - self.wild_kin[idx].pos[2])
                                <= 18.0
                            && (p.pos[1] - self.wild_kin[idx].pos[1]).abs() <= 20.0
                    });
                    if near_survival {
                        continue;
                    }
                }

                let can_fly = kin_can_fly(
                    &self.wild_kin[idx].species_id,
                    self.wild_kin[idx].body_archetype,
                );
                let pure_swimmer = kin_is_pure_swimmer(
                    &self.wild_kin[idx].species_id,
                    self.wild_kin[idx].body_archetype,
                );
                let can_swim = kin_can_swim(
                    &self.wild_kin[idx].species_id,
                    &self.wild_kin[idx].primary_element,
                    self.wild_kin[idx].body_archetype,
                );

                // Reset Stalking back to natural activity once threat is gone
                if self.wild_kin[idx].behavior == KinBehavior::Stalking {
                    self.wild_kin[idx].behavior = if pure_swimmer {
                        KinBehavior::Swimming
                    } else if can_fly {
                        KinBehavior::Flying
                    } else {
                        KinBehavior::Walking
                    };
                    self.wild_kin[idx].behavior_ticks = 90;
                }

                if self.wild_kin[idx].behavior_ticks == 0 {
                    let roll = self.rng.next_u32() % 100;
                    let dur = 100 + (self.rng.next_u32() % 160) as u16;
                    let cur_wx = self.wild_kin[idx].pos[0].floor() as i32;
                    let cur_wz = self.wild_kin[idx].pos[2].floor() as i32;
                    let in_water_now = self
                        .find_kin_water_column_with_biomes(cur_wx, cur_wz, biomes)
                        .is_some();
                    let nocturnal = kin_is_nocturnal(
                        &self.wild_kin[idx].species_id,
                        &self.wild_kin[idx].primary_element,
                        self.wild_kin[idx].body_archetype,
                    );
                    let resting_phase = is_night_now != nocturnal;

                    let next_behavior = if pure_swimmer {
                        if resting_phase {
                            if roll < 58 {
                                KinBehavior::Sleeping
                            } else if roll < 82 {
                                KinBehavior::Feeding
                            } else {
                                KinBehavior::Swimming
                            }
                        } else if roll < 68 {
                            KinBehavior::Swimming
                        } else if roll < 92 {
                            KinBehavior::Feeding
                        } else {
                            KinBehavior::Sleeping
                        }
                    } else if can_fly {
                        if resting_phase {
                            if roll < 44 {
                                KinBehavior::Sleeping
                            } else if roll < 82 {
                                KinBehavior::Roosting
                            } else {
                                KinBehavior::Flying
                            }
                        } else if roll < 62 {
                            KinBehavior::Flying
                        } else if roll < 82 {
                            KinBehavior::Roosting
                        } else if roll < 94 {
                            KinBehavior::Feeding
                        } else {
                            KinBehavior::Sleeping
                        }
                    } else if can_swim && in_water_now {
                        if resting_phase {
                            if roll < 58 {
                                KinBehavior::Sleeping
                            } else if roll < 84 {
                                KinBehavior::Feeding
                            } else {
                                KinBehavior::Swimming
                            }
                        } else if roll < 62 {
                            KinBehavior::Swimming
                        } else if roll < 88 {
                            KinBehavior::Feeding
                        } else {
                            KinBehavior::Sleeping
                        }
                    } else if resting_phase {
                        if roll < 68 {
                            KinBehavior::Sleeping
                        } else if roll < 86 {
                            KinBehavior::Feeding
                        } else {
                            KinBehavior::Walking
                        }
                    } else if roll < 55 {
                        KinBehavior::Walking
                    } else if roll < 84 {
                        KinBehavior::Feeding
                    } else {
                        KinBehavior::Sleeping
                    };
                    self.wild_kin[idx].behavior = next_behavior;
                    self.wild_kin[idx].behavior_ticks = dur;
                } else {
                    self.wild_kin[idx].behavior_ticks =
                        self.wild_kin[idx].behavior_ticks.saturating_sub(1);
                }

                let behavior = self.wild_kin[idx].behavior;
                let cur_pos = self.wild_kin[idx].pos;
                let kin_scale = self.wild_kin[idx].size_scale;
                let speed_mult = 0.78 + ((kin_id.wrapping_mul(2_654_435_761) % 45) as f32) * 0.01;
                let turn_sign = if kin_id % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
                let cur_wx = cur_pos[0].floor() as i32;
                let cur_wy = cur_pos[1].floor() as i32;
                let cur_wz = cur_pos[2].floor() as i32;
                let in_cave = self.is_subterranean_cave_at(cur_wx, cur_wy + 1, cur_wz, biomes);

                match behavior {
                    KinBehavior::Panicking => {
                        let panic_speed = 0.26_f32;
                        if !lava_tolerant && (in_lava || on_magma) {
                            if let Some(target) =
                                self.find_lava_escape_target(cur_pos, can_fly, can_swim, biomes)
                            {
                                let dx = target[0] - cur_pos[0];
                                let dy = target[1] - cur_pos[1];
                                let dz = target[2] - cur_pos[2];
                                let hdist = dx.hypot(dz).max(0.001);
                                let step = panic_speed.min(hdist);
                                let nx = cur_pos[0] + (dx / hdist) * step;
                                let nz = cur_pos[2] + (dz / hdist) * step;
                                self.wild_kin[idx].yaw = dz.atan2(dx);
                                let climb = if can_fly || dy > 0.05 || in_lava {
                                    0.34
                                } else {
                                    0.18
                                };
                                let ny = cur_pos[1] + dy.clamp(-0.22, climb);
                                if !is_block_collidable(self.get_block(
                                    nx.floor() as i32,
                                    ny.floor() as i32,
                                    nz.floor() as i32,
                                )) {
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                } else if !is_block_collidable(self.get_block(
                                    cur_pos[0].floor() as i32,
                                    (cur_pos[1] + 0.30).floor() as i32,
                                    cur_pos[2].floor() as i32,
                                )) {
                                    self.wild_kin[idx].pos[1] =
                                        (cur_pos[1] + 0.30).min((CHUNK_SIZE_Y as f32) - 4.0);
                                }
                            } else if in_lava {
                                let wx = cur_pos[0].floor() as i32;
                                let wy = cur_pos[1].floor() as i32;
                                let wz = cur_pos[2].floor() as i32;
                                if is_lava_block(self.get_block(wx, wy, wz))
                                    && !is_block_collidable(self.get_block(wx, wy + 1, wz))
                                {
                                    self.wild_kin[idx].pos[1] =
                                        (cur_pos[1] + 0.30).min((CHUNK_SIZE_Y as f32) - 4.0);
                                }
                            }
                        } else {
                            // Already clear of lava — sprint away along escape yaw until timer ends
                            let yaw = self.wild_kin[idx].yaw;
                            let nx = cur_pos[0] + yaw.cos() * (panic_speed * 0.85);
                            let nz = cur_pos[2] + yaw.sin() * (panic_speed * 0.85);
                            if can_fly {
                                let ny = cur_pos[1].min((CHUNK_SIZE_Y as f32) - 4.0);
                                if !is_block_collidable(self.get_block(
                                    nx.floor() as i32,
                                    ny.floor() as i32,
                                    nz.floor() as i32,
                                )) && (lava_tolerant
                                    || self.is_pos_in_lava_hazard([nx, ny, nz]) == (false, false))
                                {
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                } else {
                                    self.wild_kin[idx].yaw = yaw + turn_sign * 1.2;
                                }
                            } else if pure_swimmer {
                                let iwx = nx.floor() as i32;
                                let iwz = nz.floor() as i32;
                                if let Some((floor_y, surf_y)) =
                                    self.find_kin_water_column_with_biomes(iwx, iwz, biomes)
                                {
                                    let ny = cur_pos[1].clamp(
                                        floor_y as f32 + 0.35,
                                        (surf_y as f32 - 0.20).max(floor_y as f32 + 0.35),
                                    );
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                } else {
                                    self.wild_kin[idx].yaw = yaw + turn_sign * 1.2;
                                }
                            } else if let Some((ny, is_w)) = self
                                .find_kin_footprint_ground_y(nx, cur_pos[1], nz, kin_scale, biomes)
                            {
                                if (lava_tolerant
                                    || self.is_pos_in_lava_hazard([nx, ny as f32, nz])
                                        == (false, false))
                                    && (!is_w || can_swim)
                                {
                                    self.wild_kin[idx].pos = [nx, ny as f32, nz];
                                } else {
                                    self.wild_kin[idx].yaw = yaw + turn_sign * 1.2;
                                }
                            } else {
                                self.wild_kin[idx].yaw = yaw + turn_sign * 1.2;
                            }
                        }
                    }
                    KinBehavior::Sleeping => {
                        if pure_swimmer {
                            if let Some((floor_y, surf_y)) =
                                self.find_kin_water_column_with_biomes(cur_wx, cur_wz, biomes)
                            {
                                let min_y = floor_y as f32 + 0.40;
                                let max_y = (surf_y as f32 - 0.30).max(min_y);
                                let rest_y = (floor_y as f32 + 0.75).clamp(min_y, max_y);
                                let ny = cur_pos[1] + (rest_y - cur_pos[1]).clamp(-0.08, 0.08);
                                self.wild_kin[idx].pos[1] = ny;
                            }
                        } else if can_fly {
                            if in_cave {
                                if let Some((fy, _ceil_y, _)) = self
                                    .find_kin_cave_floor_near_y(cur_wx, cur_wy, cur_wz, 10, biomes)
                                {
                                    let roost_y = fy as f32;
                                    let ny = cur_pos[1] + (roost_y - cur_pos[1]).clamp(-0.14, 0.14);
                                    self.wild_kin[idx].pos[1] = ny;
                                }
                            } else {
                                let roost_y = self
                                    .find_kin_roost_y_with_biomes(cur_wx, cur_wz, biomes)
                                    as f32;
                                let ny = cur_pos[1] + (roost_y - cur_pos[1]).clamp(-0.14, 0.14);
                                self.wild_kin[idx].pos[1] = ny;
                            }
                        } else if can_swim
                            && self
                                .find_kin_water_column_with_biomes(cur_wx, cur_wz, biomes)
                                .is_some()
                        {
                            // Floating calmly in place
                        } else if let Some((gy, _)) = self.find_kin_footprint_ground_y(
                            cur_pos[0], cur_pos[1], cur_pos[2], kin_scale, biomes,
                        ) {
                            self.wild_kin[idx].pos[1] = gy as f32;
                        }
                    }
                    KinBehavior::Roosting => {
                        if in_cave {
                            if let Some((fy, _ceil_y, _)) =
                                self.find_kin_cave_floor_near_y(cur_wx, cur_wy, cur_wz, 10, biomes)
                            {
                                let roost_y = fy as f32;
                                let ny = cur_pos[1] + (roost_y - cur_pos[1]).clamp(-0.14, 0.14);
                                self.wild_kin[idx].pos[1] = ny;
                            }
                        } else {
                            let roost_y =
                                self.find_kin_roost_y_with_biomes(cur_wx, cur_wz, biomes) as f32;
                            let ny = cur_pos[1] + (roost_y - cur_pos[1]).clamp(-0.14, 0.14);
                            self.wild_kin[idx].pos[1] = ny;
                        }
                        if (current_tick + kin_id) % 45 == 0 {
                            let look = ((self.rng.next_u32() % 100) as f32 / 100.0 - 0.5) * 0.7;
                            self.wild_kin[idx].yaw += look;
                        }
                    }
                    KinBehavior::Flying => {
                        let turn_step = if (current_tick + kin_id) % 18 == 0 {
                            ((self.rng.next_u32() % 100) as f32 / 100.0 - 0.5) * 0.65
                        } else {
                            (((current_tick as f32 * 0.04) + (kin_id as f32) * 0.7).sin()) * 0.018
                        };
                        let yaw = self.wild_kin[idx].yaw + turn_step;
                        let speed = match self.wild_kin[idx].body_archetype {
                            KinBodyArchetype::Draconic => 0.115,
                            KinBodyArchetype::Avian => 0.105,
                            _ => 0.088,
                        } * speed_mult;
                        let nx = cur_pos[0] + yaw.cos() * speed;
                        let nz = cur_pos[2] + yaw.sin() * speed;
                        let nwx = nx.floor() as i32;
                        let nwz = nz.floor() as i32;
                        if in_cave {
                            let probe_y = cur_wy.max(2);
                            if !is_block_collidable(self.get_block(nwx, probe_y, nwz)) {
                                if let Some((fy, ceil_y, false)) =
                                    self.find_kin_cave_floor_near_y(nwx, probe_y, nwz, 10, biomes)
                                {
                                    if ceil_y - fy >= 3 {
                                        let min_y = fy as f32 + 1.2;
                                        let max_y = (ceil_y as f32 - 1.1).max(min_y);
                                        let wave = (0.5
                                            + 0.35
                                                * (current_tick as f32 * 0.06 + kin_id as f32)
                                                    .sin())
                                        .clamp(0.15, 0.9);
                                        let target_y =
                                            (min_y + (max_y - min_y) * wave).clamp(min_y, max_y);
                                        let ny =
                                            cur_pos[1] + (target_y - cur_pos[1]).clamp(-0.14, 0.14);
                                        self.wild_kin[idx].yaw = yaw;
                                        self.wild_kin[idx].pos = [nx, ny, nz];
                                        continue;
                                    }
                                }
                            }
                            self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2 + 0.35;
                        } else {
                            let roost_base =
                                self.find_kin_roost_y_with_biomes(nwx, nwz, biomes) as f32;
                            let cruise_offset = 4.2
                                + ((kin_id % 5) as f32) * 0.85
                                + ((current_tick as f32 * 0.055 + kin_id as f32).sin() * 1.1);
                            let target_y =
                                (roost_base + cruise_offset).min((CHUNK_SIZE_Y as f32) - 8.0);
                            let ny = cur_pos[1] + (target_y - cur_pos[1]).clamp(-0.15, 0.18);
                            self.wild_kin[idx].yaw = yaw;
                            self.wild_kin[idx].pos = [nx, ny, nz];
                        }
                    }
                    KinBehavior::Swimming => {
                        let turn_period = 15 + (kin_id % 13);
                        let turn_step = if (current_tick + kin_id).is_multiple_of(turn_period) {
                            ((self.rng.next_u32() % 100) as f32 / 100.0 - 0.5) * 0.95
                        } else {
                            (((current_tick as f32 * 0.032) + (kin_id as f32) * 1.13).sin()) * 0.016
                        };
                        let yaw = self.wild_kin[idx].yaw + turn_step;
                        let speed = (if pure_swimmer { 0.075 } else { 0.062 }) * speed_mult;
                        let nx = cur_pos[0] + yaw.cos() * speed;
                        let nz = cur_pos[2] + yaw.sin() * speed;
                        let nwx = nx.floor() as i32;
                        let nwz = nz.floor() as i32;
                        if let Some((floor_y, surf_y)) =
                            self.find_kin_water_column_with_biomes(nwx, nwz, biomes)
                        {
                            let target_y = if pure_swimmer {
                                let min_y = floor_y as f32 + 0.42;
                                let max_y = (surf_y as f32 - 0.30).max(min_y);
                                let depth_wave =
                                    ((current_tick as f32 * 0.06 + kin_id as f32).sin()) * 0.55;
                                let pref_depth = 1.15 + ((kin_id % 3) as f32) * 0.55 + depth_wave;
                                (surf_y as f32 - pref_depth).clamp(min_y, max_y)
                            } else {
                                (surf_y as f32 - 0.18).max(floor_y as f32 + 0.20)
                            };
                            let ny = cur_pos[1] + (target_y - cur_pos[1]).clamp(-0.10, 0.10);
                            self.wild_kin[idx].yaw = yaw;
                            self.wild_kin[idx].pos = [nx, ny, nz];
                        } else if pure_swimmer {
                            // Keep ocean creatures inside ocean water instead of swimming onto dry land
                            self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2 + 0.35;
                        } else {
                            // Amphibious Tide Kin walks onto shore cleanly
                            let (gy, _) = self.find_kin_ground_y_with_biomes(nwx, nwz, biomes);
                            self.wild_kin[idx].yaw = yaw;
                            self.wild_kin[idx].pos = [nx, gy as f32, nz];
                            self.wild_kin[idx].behavior = KinBehavior::Walking;
                        }
                    }
                    KinBehavior::Feeding => {
                        let turn_period = 24 + (kin_id % 17);
                        let turn_step = if (current_tick + kin_id).is_multiple_of(turn_period) {
                            ((self.rng.next_u32() % 100) as f32 / 100.0 - 0.5) * 1.05
                        } else {
                            (((current_tick as f32 * 0.025) + (kin_id as f32) * 1.41).sin()) * 0.012
                        };
                        let yaw = self.wild_kin[idx].yaw + turn_step;
                        let feed_speed = (if pure_swimmer { 0.024 } else { 0.016 }) * speed_mult;
                        let nx = cur_pos[0] + yaw.cos() * feed_speed;
                        let nz = cur_pos[2] + yaw.sin() * feed_speed;
                        let nwx = nx.floor() as i32;
                        let nwz = nz.floor() as i32;
                        if pure_swimmer {
                            if let Some((floor_y, surf_y)) =
                                self.find_kin_water_column_with_biomes(nwx, nwz, biomes)
                            {
                                let min_y = floor_y as f32 + 0.40;
                                let max_y = (surf_y as f32 - 0.30).max(min_y);
                                let graze_y = (floor_y as f32 + 0.60).clamp(min_y, max_y);
                                let ny = cur_pos[1] + (graze_y - cur_pos[1]).clamp(-0.08, 0.08);
                                self.wild_kin[idx].yaw = yaw;
                                self.wild_kin[idx].pos = [nx, ny, nz];
                            } else {
                                self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2;
                            }
                        } else if can_fly {
                            if in_cave {
                                if let Some((fy, _ceil_y, false)) =
                                    self.find_kin_cave_floor_near_y(nwx, cur_wy, nwz, 8, biomes)
                                {
                                    let forage_y = fy as f32 + 0.25;
                                    let ny =
                                        cur_pos[1] + (forage_y - cur_pos[1]).clamp(-0.14, 0.14);
                                    self.wild_kin[idx].yaw = yaw;
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                } else {
                                    self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2;
                                }
                            } else {
                                let forage_y = if self.wild_kin[idx].body_archetype
                                    == KinBodyArchetype::Insectoid
                                {
                                    self.find_kin_roost_y_with_biomes(nwx, nwz, biomes) as f32
                                        + 0.25
                                } else {
                                    let (gy, is_w) =
                                        self.find_kin_ground_y_with_biomes(nwx, nwz, biomes);
                                    if is_w {
                                        self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2;
                                        continue;
                                    }
                                    gy as f32
                                };
                                let ny = cur_pos[1] + (forage_y - cur_pos[1]).clamp(-0.14, 0.14);
                                self.wild_kin[idx].yaw = yaw;
                                self.wild_kin[idx].pos = [nx, ny, nz];
                            }
                        } else if let Some((gy, is_w)) =
                            self.find_kin_footprint_ground_y(nx, cur_pos[1], nz, kin_scale, biomes)
                        {
                            if is_w && !can_swim {
                                self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2;
                            } else if !lava_tolerant
                                && self.is_pos_in_lava_hazard([nx, gy as f32, nz]) != (false, false)
                            {
                                self.wild_kin[idx].yaw =
                                    yaw + turn_sign * (std::f32::consts::FRAC_PI_2 + 0.35);
                            } else if is_w && can_swim {
                                if let Some((floor_y, surf_y)) =
                                    self.find_kin_water_column_with_biomes(nwx, nwz, biomes)
                                {
                                    let ny = (surf_y as f32 - 0.18).max(floor_y as f32 + 0.2);
                                    self.wild_kin[idx].yaw = yaw;
                                    self.wild_kin[idx].pos = [nx, ny, nz];
                                }
                            } else {
                                self.wild_kin[idx].yaw = yaw;
                                self.wild_kin[idx].pos = [nx, gy as f32, nz];
                            }
                        } else {
                            self.wild_kin[idx].yaw = yaw + std::f32::consts::FRAC_PI_2 + 0.25;
                        }
                    }
                    KinBehavior::Walking | KinBehavior::Stalking => {
                        let turn_period = 18 + (kin_id % 17);
                        let turn_step = if (current_tick + kin_id).is_multiple_of(turn_period) {
                            ((self.rng.next_u32() % 100) as f32 / 100.0 - 0.5) * 1.25
                        } else {
                            (((current_tick as f32 * 0.035) + (kin_id as f32) * 1.37).sin()) * 0.022
                        };
                        let yaw = self.wild_kin[idx].yaw + turn_step;
                        let step_speed = match self.wild_kin[idx].body_archetype {
                            KinBodyArchetype::Avian => 0.082,
                            KinBodyArchetype::Golem | KinBodyArchetype::Flora => 0.052,
                            _ => 0.068,
                        } * speed_mult;
                        let nx = cur_pos[0] + yaw.cos() * step_speed;
                        let nz = cur_pos[2] + yaw.sin() * step_speed;
                        let nwx = nx.floor() as i32;
                        let nwz = nz.floor() as i32;
                        if let Some((ny, is_water)) =
                            self.find_kin_footprint_ground_y(nx, cur_pos[1], nz, kin_scale, biomes)
                        {
                            if is_water && !can_swim {
                                self.wild_kin[idx].yaw =
                                    yaw + turn_sign * (std::f32::consts::FRAC_PI_2 + 0.15);
                            } else if !lava_tolerant
                                && self.is_pos_in_lava_hazard([nx, ny as f32, nz]) != (false, false)
                            {
                                self.wild_kin[idx].yaw =
                                    yaw + turn_sign * (std::f32::consts::FRAC_PI_2 + 0.35);
                            } else if is_water && can_swim {
                                if let Some((floor_y, surf_y)) =
                                    self.find_kin_water_column_with_biomes(nwx, nwz, biomes)
                                {
                                    let swim_y = if pure_swimmer {
                                        (surf_y as f32 - 1.0).max(floor_y as f32 + 0.45)
                                    } else {
                                        (surf_y as f32 - 0.18).max(floor_y as f32 + 0.2)
                                    };
                                    self.wild_kin[idx].yaw = yaw;
                                    self.wild_kin[idx].pos = [nx, swim_y, nz];
                                    self.wild_kin[idx].behavior = KinBehavior::Swimming;
                                }
                            } else {
                                self.wild_kin[idx].yaw = yaw;
                                self.wild_kin[idx].pos = [nx, ny as f32, nz];
                            }
                        } else {
                            self.wild_kin[idx].yaw =
                                yaw + turn_sign * (std::f32::consts::FRAC_PI_2 + 0.25);
                        }
                    }
                }

                // Steer unprovoked roaming predators away from drifting into starter spawn sanctuary.
                if self.wild_kin[idx].disposition == KinDisposition::Aggressive
                    && cur_pos[0].hypot(cur_pos[2]) > SPAWN_SANCTUARY_RADIUS - 2.0
                    && self.wild_kin[idx].pos[0].hypot(self.wild_kin[idx].pos[2])
                        <= SPAWN_SANCTUARY_RADIUS
                {
                    let outward_yaw = cur_pos[2].atan2(cur_pos[0]);
                    self.wild_kin[idx].pos[0] = cur_pos[0];
                    self.wild_kin[idx].pos[2] = cur_pos[2];
                    self.wild_kin[idx].yaw = outward_yaw;
                }
            }

            if !dead_wild_indices.is_empty() {
                for dead_idx in dead_wild_indices.into_iter().rev() {
                    if dead_idx < self.wild_kin.len() {
                        self.wild_kin.remove(dead_idx);
                    }
                }
            }

            // Soft Kin-to-Kin separation so nearby Kin do not overlap or stay stacked.
            let kin_len = self.wild_kin.len();
            if kin_len > 1 {
                let mut sep_pushes = std::mem::take(&mut self.wild_sep_scratch);
                sep_pushes.clear();
                sep_pushes.resize(kin_len, [0.0_f32; 2]);
                for i in 0..kin_len {
                    for j in (i + 1)..kin_len {
                        let pi = self.wild_kin[i].pos;
                        let pj = self.wild_kin[j].pos;
                        if (pi[1] - pj[1]).abs() > 2.2 {
                            continue;
                        }
                        let min_sep = (0.75
                            * (self.wild_kin[i].size_scale + self.wild_kin[j].size_scale))
                            .max(1.35);
                        let dx = pj[0] - pi[0];
                        let dz = pj[2] - pi[2];
                        let dist_sq = dx * dx + dz * dz;
                        if dist_sq >= min_sep * min_sep {
                            continue;
                        }
                        let (ux, uz, dist) = if dist_sq > 1e-6 {
                            let d = dist_sq.sqrt();
                            (dx / d, dz / d, d)
                        } else {
                            let ang =
                                ((self.wild_kin[i].id % 16) as f32) * std::f32::consts::FRAC_PI_8;
                            (ang.cos(), ang.sin(), 0.0)
                        };
                        let push = ((min_sep - dist) * 0.35).min(0.28);
                        if self.wild_kin[i].behavior != KinBehavior::Sleeping {
                            sep_pushes[i][0] -= ux * push;
                            sep_pushes[i][1] -= uz * push;
                        }
                        if self.wild_kin[j].behavior != KinBehavior::Sleeping {
                            sep_pushes[j][0] += ux * push;
                            sep_pushes[j][1] += uz * push;
                        }
                    }
                }
                for (i, &push) in sep_pushes.iter().enumerate() {
                    if push[0] == 0.0 && push[1] == 0.0 {
                        continue;
                    }
                    let (px, pz) = (push[0].clamp(-0.32, 0.32), push[1].clamp(-0.32, 0.32));
                    let pi = self.wild_kin[i].pos;
                    let nx = pi[0] + px;
                    let nz = pi[2] + pz;
                    let lava_tol = kin_is_lava_tolerant(
                        &self.wild_kin[i].primary_element,
                        self.wild_kin[i].secondary_element.as_deref(),
                    );
                    if !lava_tol && self.is_pos_in_lava_hazard([nx, pi[1], nz]) != (false, false) {
                        continue;
                    }
                    let mut moved = false;
                    let is_airborne = matches!(
                        self.wild_kin[i].behavior,
                        KinBehavior::Flying | KinBehavior::Roosting
                    ) && kin_can_fly(
                        &self.wild_kin[i].species_id,
                        self.wild_kin[i].body_archetype,
                    );
                    if is_airborne {
                        if !is_block_collidable(self.get_block(
                            nx.floor() as i32,
                            pi[1].floor() as i32,
                            nz.floor() as i32,
                        )) {
                            self.wild_kin[i].pos[0] = nx;
                            self.wild_kin[i].pos[2] = nz;
                            moved = true;
                        }
                    } else if let Some((ny, is_w)) = self.find_kin_footprint_ground_y(
                        nx,
                        pi[1],
                        nz,
                        self.wild_kin[i].size_scale,
                        biomes,
                    ) {
                        if self.wild_kin[i].behavior == KinBehavior::Swimming {
                            if is_w {
                                self.wild_kin[i].pos[0] = nx;
                                self.wild_kin[i].pos[2] = nz;
                                moved = true;
                            }
                        } else if !is_w {
                            self.wild_kin[i].pos[0] = nx;
                            self.wild_kin[i].pos[1] = ny as f32;
                            self.wild_kin[i].pos[2] = nz;
                            moved = true;
                        }
                    } else if !is_block_collidable(self.get_block(
                        nx.floor() as i32,
                        pi[1].floor() as i32,
                        nz.floor() as i32,
                    )) {
                        // Fallback when perched on snow drifts/flowers/ledges so Kin don't stay stuck overlapping.
                        self.wild_kin[i].pos[0] = nx;
                        self.wild_kin[i].pos[2] = nz;
                        moved = true;
                    }
                    if moved {
                        self.wild_kin[i].yaw = pz.atan2(px);
                    }
                }
                self.wild_sep_scratch = sep_pushes;
            }

            if current_tick % 8 == 0 {
                const KIN_SPAWN_CHECK_RADIUS_SQ: f32 = 68.0 * 68.0;
                const TARGET_NEARBY_KIN: usize = 18;
                const TARGET_CAVE_KIN: usize = 8;
                let global_cap = (player_anchors.len() * 32).clamp(32, 128);
                for &[ax, ay, az, is_ug] in player_anchors {
                    if self.wild_kin.len() >= global_cap {
                        break;
                    }
                    let underground_anchor = is_ug > 0.5;
                    let target_nearby = if underground_anchor {
                        TARGET_CAVE_KIN
                    } else {
                        TARGET_NEARBY_KIN
                    };
                    let nearby = self
                        .wild_kin
                        .iter()
                        .filter(|kin| {
                            if has_encounters
                                && self
                                    .active_encounters
                                    .values()
                                    .any(|e| e.wild_entity_id == kin.id)
                            {
                                return false;
                            }
                            let dx = kin.pos[0] - ax;
                            let dz = kin.pos[2] - az;
                            if dx * dx + dz * dz > KIN_SPAWN_CHECK_RADIUS_SQ {
                                return false;
                            }
                            let kwx = kin.pos[0].floor() as i32;
                            let kwy = (kin.pos[1].floor() as i32) + 1;
                            let kwz = kin.pos[2].floor() as i32;
                            let kin_in_cave = self.is_subterranean_cave_at(kwx, kwy, kwz, biomes);
                            if underground_anchor {
                                kin_in_cave && (kin.pos[1] - ay).abs() <= 26.0
                            } else {
                                !kin_in_cave || (kin.pos[1] - ay).abs() <= 48.0
                            }
                        })
                        .count();
                    if nearby < target_nearby {
                        let desired_burst = if nearby < 8 {
                            4
                        } else if nearby < 13 {
                            3
                        } else {
                            2
                        };
                        let to_spawn = desired_burst
                            .min(target_nearby - nearby)
                            .min(global_cap - self.wild_kin.len());
                        for _ in 0..to_spawn {
                            if self.wild_kin.len() >= global_cap {
                                break;
                            }
                            self.spawn_wild_kin_near_for_pos_with_biomes(ax, Some(ay), az, biomes);
                        }
                    }
                }
            }

            if !pack_biomes_taken.is_empty() {
                self.pack_biomes = pack_biomes_taken;
            }
        }

        let mut alive = Vec::with_capacity(self.active_disasters.len());
        for mut d in std::mem::take(&mut self.active_disasters) {
            if d.step_tick() {
                alive.push(d);
            }
        }
        self.active_disasters = alive;

        // Active volcanic eruption bombs & heat/ash hazard (every 20 ticks).
        if current_tick % 20 == 0 && !self.active_disasters.is_empty() {
            let er_centers: Vec<(f64, f64)> = self
                .active_disasters
                .iter()
                .filter(|d| matches!(d.kind, DisasterKind::VolcanicEruption))
                .map(|d| (d.x, d.z))
                .collect();
            for (ex, ez) in er_centers {
                let bx = ex.round() as i32 + ((self.rng.next_u32() % 29) as i32 - 14);
                let bz = ez.round() as i32 + ((self.rng.next_u32() % 29) as i32 - 14);
                let in_dome = self.force_fields.iter().any(|f| {
                    f.active
                        && (f.shields_wind || f.shields_frost)
                        && f.covers_xz(bx as f64, bz as f64)
                });
                if !in_dome && self.is_chunk_loaded_at(bx, bz) {
                    let sy = sample_surface_height_with_ceiling(
                        self.world_seed,
                        self.world_ceiling,
                        bx,
                        bz,
                    );
                    let place_y = (sy + 1).clamp(1, (CHUNK_SIZE_Y as i32) - 2);
                    if self.get_block(bx, place_y, bz) == BLOCK_AIR {
                        let bomb = if (self.rng.next_u32() % 3) == 0 {
                            BLOCK_LAVA_FLOW_BASE
                        } else {
                            BLOCK_MAGMA_CRUST
                        };
                        if let Some(coord) = self.set_block(bx, place_y, bz, bomb) {
                            self.seasonal_dirty_chunks.insert(coord);
                            self.record_dirty_block_update(bx, place_y, bz, bomb);
                        }
                        if is_lava_block(bomb) {
                            self.enqueue_fluid_neighbors_for(WorldFluidKind::Lava, bx, place_y, bz);
                        }
                    }
                }
                let p_ids: Vec<(u64, [f32; 3])> =
                    self.players.iter().map(|(&pid, p)| (pid, p.pos)).collect();
                for (pid, ppos) in p_ids {
                    let px = ppos[0].floor() as i32;
                    let py = ppos[1].floor() as i32;
                    let pz = ppos[2].floor() as i32;
                    let dist2 = (ppos[0] as f64 - ex).powi(2) + (ppos[2] as f64 - ez).powi(2);
                    let shielded = self
                        .force_fields
                        .iter()
                        .any(|f| f.active && f.covers_xz(ppos[0] as f64, ppos[2] as f64))
                        || !self.has_sky_access(px, py + 1, pz);
                    if dist2 <= 16.0 * 16.0 && !shielded {
                        let _ = self.apply_damage_to_player(pid, 2.0, "Volcanic Ash", true);
                    }
                }
            }
        }

        // Template-driven fluid contact hazards & magma scorch for Survival players.
        if !self.players.is_empty() {
            let player_positions: Vec<(u64, [f32; 3])> =
                self.players.iter().map(|(&pid, p)| (pid, p.pos)).collect();
            for (pid, ppos) in player_positions {
                let bx = ppos[0].floor() as i32;
                let feet_y = ppos[1] - PLAYER_EYE_HEIGHT;
                let feet_by = (feet_y + 0.05).floor() as i32;
                let head_by = (ppos[1] - 0.05).floor() as i32;
                let floor_by = (feet_y - 0.15).floor() as i32;
                let bz = ppos[2].floor() as i32;
                let feet_b = self.get_block(bx, feet_by, bz);
                let head_b = self.get_block(bx, head_by, bz);
                let floor_b = self.get_block(bx, floor_by, bz);
                let hazard_def = fluid_def_of_block(feet_b)
                    .filter(|d| d.contact_damage > 0.0 && d.damage_interval_ticks > 0)
                    .or_else(|| {
                        fluid_def_of_block(head_b)
                            .filter(|d| d.contact_damage > 0.0 && d.damage_interval_ticks > 0)
                    });
                if let Some(fdef) = hazard_def {
                    if current_tick.is_multiple_of(fdef.damage_interval_ticks) {
                        let (dmg, _) = self.apply_damage_to_player(
                            pid,
                            fdef.contact_damage,
                            fdef.damage_source,
                            true,
                        );
                        if dmg > 0.0 && !fdef.damage_feedback.is_empty() {
                            self.last_player_feedback
                                .insert(pid, fdef.damage_feedback.into());
                        }
                    }
                } else if current_tick % 20 == 0 && floor_b == BLOCK_MAGMA_CRUST {
                    let _ = self.apply_damage_to_player(pid, 2.0, "Magma Basalt", true);
                }
            }
        }

        for kind in WorldFluidKind::ALL {
            let def = kind.def();
            if current_tick.is_multiple_of(def.tick_interval) && !self.fluid_queues[kind.index()].is_empty()
            {
                self.step_fluid_simulation(kind, def.step_budget);
            }
        }

        let snow_budget = if current_tick % 4 == 0 { 32 } else { 0 };
        self.step_seasonal_snow(current_tick, snow_budget);
        self.step_dropped_items();
        self.step_planted_saplings();
        if !self.maturing_flora.is_empty() {
            self.maturing_flora.retain(|_, ticks| {
                *ticks = ticks.saturating_sub(1);
                *ticks > 0
            });
        }
    }

    /// Immediately applies snow accumulation or clearing when switching seasons via debug commands.
    fn apply_season_debug_transition(&mut self, season: Season) {
        if season == Season::Winter {
            self.snow_accumulation = self.snow_accumulation.max(0.45);
            self.step_seasonal_snow(self.tick_count.wrapping_add(7), 768);
        } else {
            self.snow_accumulation = 0.0;
            if matches!(self.weather, Weather::Snow | Weather::Blizzard) {
                self.weather = Weather::Clear;
            }
            self.clear_all_snow_blocks();
        }
    }

    /// Strips all `BLOCK_SNOW_LAYER` and `BLOCK_SNOW_DRIFT` blocks from loaded chunks and marks them dirty.
    fn clear_all_snow_blocks(&mut self) {
        for (&coord, chunk) in &mut self.chunks {
            if chunk.replace_blocks_with_air(|b| matches!(b, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT)) {
                self.seasonal_dirty_chunks.insert(coord);
                self.dirty_block_updates_overflow = true;
            }
        }
    }

    /// Records an incremental block update for client/network sync, setting `dirty_block_updates_overflow`
    /// if more than 256 updates occur in a single batch.
    #[inline]
    pub(crate) fn record_dirty_block_update(&mut self, wx: i32, wy: i32, wz: i32, block_id: u16) {
        if !self.dirty_block_updates_overflow {
            if self.dirty_block_updates.len() < 256 {
                self.dirty_block_updates.push((wx, wy, wz, block_id));
            } else {
                self.dirty_block_updates_overflow = true;
                for &(dx, _, dz, _) in &self.dirty_block_updates {
                    self.seasonal_dirty_chunks.insert((
                        dx.div_euclid(CHUNK_SIZE_X as i32),
                        dz.div_euclid(CHUNK_SIZE_Z as i32),
                    ));
                }
                self.seasonal_dirty_chunks.insert((
                    wx.div_euclid(CHUNK_SIZE_X as i32),
                    wz.div_euclid(CHUNK_SIZE_Z as i32),
                ));
            }
        } else {
            self.seasonal_dirty_chunks.insert((
                wx.div_euclid(CHUNK_SIZE_X as i32),
                wz.div_euclid(CHUNK_SIZE_Z as i32),
            ));
        }
    }

    /// Updates global `snow_accumulation` and samples `column_budget` random columns in loaded chunks
    /// to deposit snow/ice (when `biome_allows_snow`, unshielded, and sky-exposed) or melt it away.
    pub fn step_seasonal_snow(&mut self, tick_seed: u64, column_budget: usize) {
        self.snow_accumulation = if matches!(self.weather, Weather::Blizzard) {
            (self.snow_accumulation + 0.025).min(1.0)
        } else if matches!(self.weather, Weather::Snow) {
            (self.snow_accumulation + 0.015).min(0.88)
        } else if self.calendar.current_season == Season::Winter {
            (self.snow_accumulation + 0.008).min(0.68)
        } else if matches!(
            self.weather,
            Weather::Rain | Weather::Thunderstorm | Weather::Hurricane
        ) {
            (self.snow_accumulation - 0.035).max(0.0)
        } else {
            (self.snow_accumulation - 0.018).max(0.0)
        };

        if self.chunks.is_empty() || column_budget == 0 {
            return;
        }

        let frost_domes: Vec<(f64, f64, f64)> = self
            .force_fields
            .iter()
            .filter(|f| f.active && f.shields_frost)
            .map(|f| {
                (
                    f.pos.x as f64,
                    f.pos.z as f64,
                    f.radius_blocks * f.radius_blocks,
                )
            })
            .collect();

        self.snow_coords_scratch.clear();
        self.snow_coords_scratch.extend(self.chunks.keys().copied());
        let n_chunks = self.snow_coords_scratch.len();
        if n_chunks == 0 {
            return;
        }

        let world_seed = self.world_seed;
        let current_season = self.calendar.current_season;
        let current_weather = self.weather;

        for step in 0..column_budget {
            let mut h = tick_seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            h ^= h >> 30;
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 27;

            let coord = self.snow_coords_scratch[(h as usize) % n_chunks];
            let lx = ((h >> 16) as usize) % CHUNK_SIZE_X;
            let lz = ((h >> 24) as usize) % CHUNK_SIZE_Z;
            let wx = coord.0 * (CHUNK_SIZE_X as i32) + (lx as i32);
            let wz = coord.1 * (CHUNK_SIZE_Z as i32) + (lz as i32);

            let biomes = self.active_biomes();
            let chunk_biome = sample_biome_at(world_seed, wx, wz, biomes);
            let (biome_snows, snow_rate) =
                biome_allows_snow(chunk_biome, current_season, current_weather);

            let shielded = frost_domes.iter().any(|(fx, fz, r_sq)| {
                let dx = (wx as f64) - *fx;
                let dz = (wz as f64) - *fz;
                dx * dx + dz * dz <= *r_sq
            });

            let mut changed_block: Option<(i32, u16)> = None;
            if let Some(chunk) = self.chunks.get_mut(&coord) {
                if let Some((top_y, top_b)) = chunk.top_solid_or_water_column(lx, lz) {
                    let y_usize = top_y as usize;
                    let sky_open = !chunk.has_roof_above(lx, top_y, lz);
                    if biome_snows && !shielded && sky_open {
                        if top_b == BLOCK_WATER {
                            chunk.set(lx, y_usize, lz, BLOCK_ICE);
                            chunk.modified = true;
                            self.seasonal_dirty_chunks.insert(coord);
                            changed_block = Some((top_y, BLOCK_ICE));
                        } else if top_b == BLOCK_SNOW_LAYER
                            && (self.snow_accumulation >= 0.58 || snow_rate >= 1.15)
                        {
                            chunk.set(lx, y_usize, lz, BLOCK_SNOW_DRIFT);
                            chunk.modified = true;
                            self.seasonal_dirty_chunks.insert(coord);
                            changed_block = Some((top_y, BLOCK_SNOW_DRIFT));
                        } else if matches!(
                            top_b,
                            BLOCK_MEADOW_TURF
                                | BLOCK_RICH_LOAM
                                | BLOCK_STORM_SLATE
                                | BLOCK_LEAF_FOLIAGE
                                | BLOCK_PERMAFROST_TURF
                                | BLOCK_ICE
                        ) && (y_usize + 1) < CHUNK_SIZE_Y
                        {
                            chunk.set(lx, y_usize + 1, lz, BLOCK_SNOW_LAYER);
                            chunk.modified = true;
                            self.seasonal_dirty_chunks.insert(coord);
                            changed_block = Some((top_y + 1, BLOCK_SNOW_LAYER));
                        }
                    } else if matches!(top_b, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT) {
                        chunk.set(lx, y_usize, lz, BLOCK_AIR);
                        chunk.modified = true;
                        self.seasonal_dirty_chunks.insert(coord);
                        changed_block = Some((top_y, BLOCK_AIR));
                    } else if top_b == BLOCK_ICE
                        && y_usize > 0
                        && chunk.get(lx, y_usize - 1, lz) == BLOCK_WATER
                    {
                        chunk.set(lx, y_usize, lz, BLOCK_WATER);
                        chunk.modified = true;
                        self.seasonal_dirty_chunks.insert(coord);
                        changed_block = Some((top_y, BLOCK_WATER));
                    }
                }
            }
            if let Some((wy, block_id)) = changed_block {
                self.record_dirty_block_update(wx, wy, wz, block_id);
            }
        }
    }
}
