//! Compact base64-RLE JSON world persistence for the Aetherwork simulation engine.
//!
//! This crate serializes [`SimulationEngine`] state into a [`SaveSnapshot`] and
//! restores it back into a running engine. Key design points:
//!
//! - **Modified-only chunk persistence**: Only chunks with `chunk.modified == true`
//!   (and archived modified chunks) are persisted; untouched chunks regenerate
//!   deterministically from `(world_seed, world_ceiling)` on demand.
//! - **Compact base64 RLE encoding**: Each chunk's `(block_id, run_length)` pairs
//!   are packed as little-endian 4-byte runs and base64-encoded into a compact string.
//! - **Atomic writes**: [`SaveSnapshot::save_atomic`] writes to a sibling
//!   `.json.tmp` file, flushes and `sync_all()`s it to disk, and atomically
//!   renames it over the target path so a crash never leaves a half-written save.
//! - **Pack state**: Content packs are not embedded in snapshots; after calling
//!   [`SaveSnapshot::into_engine_full`], callers must re-register packs on the
//!   engine and call [`SaveSnapshot::sync_pack_overrides`].

use engine_core::{
    ActiveDisaster, BlockPos, CastingStation, ChestStorage, ConveyorLift, CraftingQueueJob,
    CropPlot, CrucibleFoundry, DistillationStill, DroppedItemEntity, ExhaustUnit, FluidPipeNode,
    FoodOven, ForceFieldEmitter, ForgeAnvil, GameMode, KinAugmentation, KinInstance, KineticChute,
    KineticDynamo, KineticFunnel, KineticMachine, KineticNetworkGraph, MechanicalBelt,
    MechanicalPump, MultiblockBoiler, PartnerKinEntity, PlantedSapling, PlayerCharacterProfile,
    PlayerHealthState, PlayerInventory, PressureTank, SavedPlayerRecord, SeasonCalendar,
    SimulationEngine, SteamBoiler, SteamTurbine, TickConfig, VoxelChunk, WaterWheel, Weather,
    WeatherSettings, WildKinEntity, WindmillBearing, WorldFurnace,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Errors that can occur when saving or loading a [`SaveSnapshot`].
#[derive(Debug)]
pub enum SaveError {
    /// Filesystem I/O failure (creating directories, writing, syncing, renaming, or reading).
    Io {
        /// Path associated with the failing I/O operation.
        path: PathBuf,
        /// Underlying OS I/O error.
        source: std::io::Error,
    },
    /// JSON serialization or deserialization failure.
    Json {
        /// Path of the save file being encoded or decoded.
        path: PathBuf,
        /// Underlying `serde_json` error.
        source: serde_json::Error,
    },
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::Io { path, source } => {
                write!(f, "save/load I/O error at {}: {source}", path.display())
            }
            SaveError::Json { path, source } => {
                write!(f, "save/load JSON error at {}: {source}", path.display())
            }
        }
    }
}

impl std::error::Error for SaveError {}

/// Complete serializable snapshot of a [`SimulationEngine`] world.
///
/// Captures deterministic world configuration, simulation clocks, weather/disasters,
/// base64-encoded RLE modified voxel chunks, machinery, entities, and per-player records.
/// Content-pack definitions are excluded and must be re-registered after loading.
///
/// Keep `format_version`, `world_seed`, `world_ceiling`, and `tick_count` as the first four
/// fields so `client_app::menu::read_world_save_header` can parse save headers from an 8 KiB prefix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveSnapshot {
    /// Schema version of this snapshot (see [`SaveSnapshot::CURRENT_FORMAT_VERSION`]).
    pub format_version: u32,
    /// Deterministic PRNG seed used for terrain and biome generation.
    pub world_seed: u64,
    /// Maximum build/terrain height limit (`0` for flat worlds).
    pub world_ceiling: u32,
    /// Total simulation ticks elapsed since world creation.
    pub tick_count: u64,
    /// Current time-of-day within the diurnal cycle, in simulation ticks.
    pub time_of_day_ticks: u64,
    /// Whether the day/night clock is currently paused.
    pub time_paused: bool,
    /// Simulation tick-rate and timing configuration.
    pub tick_config: TickConfig,
    /// User/world weather and disaster frequency configuration.
    pub weather_settings: WeatherSettings,
    /// Current season, day, and year tracker.
    pub calendar: SeasonCalendar,
    /// Active weather state.
    pub weather: Weather,
    /// Simulation ticks remaining before the next weather transition.
    pub weather_ticks_remaining: u32,
    /// Cooldown ticks remaining before another natural disaster can trigger.
    pub disaster_cooldown_ticks: u32,
    /// Currently active world disasters (e.g., hurricanes).
    pub active_disasters: Vec<ActiveDisaster>,
    /// Block coordinates of placed lightning rods.
    pub lightning_rod_positions: Vec<BlockPos>,
    /// Block coordinates of placed Healing Crystals.
    pub healing_crystals: Vec<BlockPos>,
    /// Placed tiered storage chests and their stored item stacks.
    pub chests: Vec<ChestStorage>,
    /// Cardinal facing overrides (`0 = +Z`, `1 = -X`, `2 = -Z`, `3 = +X`) for placed stations/chests.
    pub block_facings: Vec<(BlockPos, u8)>,
    /// Active planted crop plots and their growth state.
    pub crop_plots: Vec<CropPlot>,
    /// Active protective force-field emitters/domes.
    pub force_fields: Vec<ForceFieldEmitter>,
    /// Kin augmentations currently active in the world.
    pub active_kin_augments: Vec<KinAugmentation>,
    /// Modified voxel chunks stored as `(chunk_x, chunk_z, base64_le_rle)`.
    pub rle_chunks: Vec<(i32, i32, String)>,
    /// Placed steam boilers in the world.
    pub boilers: Vec<SteamBoiler>,
    /// Placed kinetic dynamos in the world.
    pub dynamos: Vec<KineticDynamo>,
    /// Discrete kinetic network graph (shafts, cogwheels, gearboxes, clutches, sources, consumers).
    pub kinetic_graph: KineticNetworkGraph,
    /// Placed windmill bearings in the world.
    pub windmills: Vec<WindmillBearing>,
    /// Placed water wheels in the world.
    pub water_wheels: Vec<WaterWheel>,
    /// Placed mechanical belts in the world.
    pub mechanical_belts: Vec<MechanicalBelt>,
    /// Placed vertical conveyor lifts in the world.
    pub conveyor_lifts: Vec<ConveyorLift>,
    /// Placed 3×1×2 tunnel food ovens in the world.
    pub food_ovens: Vec<FoodOven>,
    /// Placed tiered fluid/gas pipes.
    pub fluid_pipes: Vec<FluidPipeNode>,
    /// Placed mechanical water pumps.
    pub mechanical_pumps: Vec<MechanicalPump>,
    /// Placed variable-size multiblock high-pressure boilers.
    pub multiblock_boilers: Vec<MultiblockBoiler>,
    /// Placed pressurized steam tanks.
    pub pressure_tanks: Vec<PressureTank>,
    /// Placed kinetic steam turbines.
    pub steam_turbines: Vec<SteamTurbine>,
    /// Placed CO2 exhaust tanks and filters.
    pub exhaust_units: Vec<ExhaustUnit>,
    /// Placed multiblock Crucible Foundries.
    pub crucible_foundries: Vec<CrucibleFoundry>,
    /// Placed Crucible Pour Spouts.
    pub crucible_spouts: Vec<BlockPos>,
    /// Placed Casting Tables and Basins.
    pub casting_stations: Vec<CastingStation>,
    /// Placed Tinker's Assembly Benches.
    pub forge_anvils: Vec<ForgeAnvil>,
    /// Placed Fractional Distillation Stills.
    pub distillation_stills: Vec<DistillationStill>,
    /// Placed vertical gravity chutes in the world.
    pub kinetic_chutes: Vec<KineticChute>,
    /// Placed item funnels in the world.
    pub kinetic_funnels: Vec<KineticFunnel>,
    /// Placed kinetic processing machines in the world.
    pub kinetic_machines: Vec<KineticMachine>,
    /// Placed in-world Arc Furnaces.
    pub world_furnaces: Vec<WorldFurnace>,
    /// Total electrical power currently supplied by generators, in watts.
    pub electrical_supplied_w: f32,
    /// Total energy currently stored in grid batteries, in watt-hours.
    pub battery_stored_wh: f64,
    /// Wild Kin entities currently roaming the world.
    pub wild_kin: Vec<WildKinEntity>,
    /// Per-player inventories keyed by runtime player ID.
    pub player_inventories: BTreeMap<u64, PlayerInventory>,
    /// Per-player Kin rosters keyed by runtime player ID.
    pub player_rosters: BTreeMap<u64, Vec<KinInstance>>,
    /// Per-player health state keyed by runtime player ID.
    pub player_health: BTreeMap<u64, PlayerHealthState>,
    /// Per-player character customization profiles keyed by runtime player ID.
    pub player_characters: BTreeMap<u64, PlayerCharacterProfile>,
    /// Persistent player records keyed by normalized player name.
    pub saved_players: BTreeMap<String, SavedPlayerRecord>,
    /// Monotonic entity UID generator state.
    pub next_entity_uid: u64,
    /// Dropped item stacks resting in the world.
    pub dropped_items: Vec<DroppedItemEntity>,
    /// Growing saplings awaiting tree maturation.
    pub planted_saplings: Vec<PlantedSapling>,
    /// Per-player timed crafting queues.
    pub player_crafting_queues: BTreeMap<u64, Vec<CraftingQueueJob>>,
    /// Per-player game modes (Survival/Creative).
    pub player_modes: BTreeMap<u64, GameMode>,
    /// Accumulated seasonal snow depth (`0.0..=1.0`).
    pub snow_accumulation: f32,
    /// Summoned overworld partner Kin entities keyed by owner player ID.
    pub partner_kin: BTreeMap<u64, PartnerKinEntity>,
    /// Active partner roster index per player.
    pub player_partner_roster_idx: BTreeMap<u64, usize>,
    /// Whether each player's partner Kin is currently summoned.
    pub player_partner_summoned: BTreeMap<u64, bool>,
    /// Active player-to-mounted-entity mapping (`player_id -> mount_uid`).
    pub player_mounts: BTreeMap<u64, u64>,
    /// Normalized player names that have already claimed their one-time starter class kit.
    pub granted_starter_kits: std::collections::BTreeSet<String>,
    /// Deterministic PRNG state for reproducible simulation across saves.
    pub rng_state: u64,
    /// Pending cellular fluid simulation cells indexed by [`engine_core::WorldFluidKind::index`].
    pub fluid_queues: [Vec<(i32, i32, i32)>; engine_core::FLUID_COUNT],
}

const BASE64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

impl SaveSnapshot {
    /// Current snapshot format version written by [`SaveSnapshot::from_engine_with_rle`].
    pub const CURRENT_FORMAT_VERSION: u32 = 5;

    /// Packs `(block_id, run_len)` RLE pairs as little-endian 4-byte records and base64-encodes them.
    pub fn encode_rle_runs(runs: &[(u16, u16)]) -> String {
        if runs.is_empty() {
            return String::new();
        }
        let raw_len = runs.len() * 4;
        let mut raw = Vec::with_capacity(raw_len);
        for &(bid, len) in runs {
            raw.extend_from_slice(&bid.to_le_bytes());
            raw.extend_from_slice(&len.to_le_bytes());
        }
        let mut out = String::with_capacity(raw_len.div_ceil(3) * 4);
        let mut i = 0;
        while i < raw.len() {
            let b0 = raw[i];
            let has_b1 = i + 1 < raw.len();
            let has_b2 = i + 2 < raw.len();
            let b1 = if has_b1 { raw[i + 1] } else { 0 };
            let b2 = if has_b2 { raw[i + 2] } else { 0 };
            let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
            out.push(BASE64_ALPHA[((n >> 18) & 0x3F) as usize] as char);
            out.push(BASE64_ALPHA[((n >> 12) & 0x3F) as usize] as char);
            out.push(if has_b1 {
                BASE64_ALPHA[((n >> 6) & 0x3F) as usize] as char
            } else {
                '='
            });
            out.push(if has_b2 {
                BASE64_ALPHA[(n & 0x3F) as usize] as char
            } else {
                '='
            });
            i += 3;
        }
        out
    }

    /// Decodes a standard base64 string produced by [`Self::encode_rle_runs`] back into `(block_id, run_len)` pairs.
    pub fn decode_rle_runs(b64: &str) -> Result<Vec<(u16, u16)>, String> {
        let mut quad = [0u8; 4];
        let mut qlen = 0usize;
        let mut saw_pad = false;
        let mut raw = Vec::with_capacity((b64.len() / 4) * 3);

        for byte in b64.bytes() {
            if byte.is_ascii_whitespace() {
                continue;
            }
            if byte == b'=' {
                if qlen < 2 {
                    return Err("invalid base64 padding position".into());
                }
                saw_pad = true;
                quad[qlen] = b'=';
                qlen += 1;
            } else {
                if saw_pad {
                    return Err("unexpected data after base64 padding".into());
                }
                if b64_val(byte).is_none() {
                    return Err(format!("invalid base64 byte 0x{byte:02x}"));
                }
                quad[qlen] = byte;
                qlen += 1;
            }
            if qlen == 4 {
                let c0 = b64_val(quad[0]).ok_or_else(|| "invalid base64 char".to_string())?;
                let c1 = b64_val(quad[1]).ok_or_else(|| "invalid base64 char".to_string())?;
                let p2 = quad[2] == b'=';
                let p3 = quad[3] == b'=';
                if p2 && !p3 {
                    return Err("invalid base64 padding sequence".into());
                }
                let c2 = if p2 {
                    0
                } else {
                    b64_val(quad[2]).ok_or_else(|| "invalid base64 char".to_string())?
                };
                let c3 = if p3 {
                    0
                } else {
                    b64_val(quad[3]).ok_or_else(|| "invalid base64 char".to_string())?
                };
                let n =
                    ((c0 as u32) << 18) | ((c1 as u32) << 12) | ((c2 as u32) << 6) | (c3 as u32);
                raw.push(((n >> 16) & 0xFF) as u8);
                if !p2 {
                    raw.push(((n >> 8) & 0xFF) as u8);
                }
                if !p3 {
                    raw.push((n & 0xFF) as u8);
                }
                qlen = 0;
            }
        }
        if qlen != 0 {
            return Err("truncated base64 RLE payload".into());
        }
        if raw.len() % 4 != 0 {
            return Err(format!(
                "RLE byte length {} is not a multiple of 4",
                raw.len()
            ));
        }
        let mut runs = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.as_chunks::<4>().0 {
            let bid = u16::from_le_bytes([chunk[0], chunk[1]]);
            let len = u16::from_le_bytes([chunk[2], chunk[3]]);
            runs.push((bid, len));
        }
        Ok(runs)
    }

    /// Builds a [`SaveSnapshot`] from `engine` using pre-encoded base64 RLE chunk payloads.
    ///
    /// Useful when the caller already compressed chunks (e.g., on a background thread)
    /// and wants to avoid re-encoding them.
    pub fn from_engine_with_rle(
        engine: &SimulationEngine,
        rle_chunks: Vec<(i32, i32, String)>,
    ) -> Self {
        Self {
            format_version: Self::CURRENT_FORMAT_VERSION,
            world_seed: engine.world_seed,
            world_ceiling: engine.world_ceiling,
            tick_count: engine.tick_count,
            time_of_day_ticks: engine.time_of_day_ticks,
            time_paused: engine.time_paused,
            tick_config: engine.config.clone(),
            weather_settings: engine.weather_settings,
            calendar: engine.calendar.clone(),
            weather: engine.weather,
            weather_ticks_remaining: engine.weather_ticks_remaining,
            disaster_cooldown_ticks: engine.disaster_cooldown_ticks,
            active_disasters: engine.active_disasters.clone(),
            lightning_rod_positions: engine.lightning_rod_positions.clone(),
            healing_crystals: engine.healing_crystals.clone(),
            chests: engine.chests.clone(),
            block_facings: engine.block_facings.iter().map(|(&p, &f)| (p, f)).collect(),
            crop_plots: engine.crop_plots.clone(),
            force_fields: engine.force_fields.clone(),
            active_kin_augments: engine.active_kin_augments.clone(),
            rle_chunks,
            boilers: engine.boilers.clone(),
            dynamos: engine.dynamos.clone(),
            kinetic_graph: engine.kinetic_graph.clone(),
            windmills: engine.windmills.clone(),
            water_wheels: engine.water_wheels.clone(),
            mechanical_belts: engine.mechanical_belts.clone(),
            conveyor_lifts: engine.conveyor_lifts.clone(),
            food_ovens: engine.food_ovens.clone(),
            fluid_pipes: engine.fluid_pipes.clone(),
            mechanical_pumps: engine.mechanical_pumps.clone(),
            multiblock_boilers: engine.multiblock_boilers.clone(),
            pressure_tanks: engine.pressure_tanks.clone(),
            steam_turbines: engine.steam_turbines.clone(),
            exhaust_units: engine.exhaust_units.clone(),
            crucible_foundries: engine.crucible_foundries.clone(),
            crucible_spouts: engine.crucible_spouts.clone(),
            casting_stations: engine.casting_stations.clone(),
            forge_anvils: engine.forge_anvils.clone(),
            distillation_stills: engine.distillation_stills.clone(),
            kinetic_chutes: engine.kinetic_chutes.clone(),
            kinetic_funnels: engine.kinetic_funnels.clone(),
            kinetic_machines: engine.kinetic_machines.clone(),
            world_furnaces: engine.world_furnaces.clone(),
            electrical_supplied_w: engine.electrical_supplied_w,
            battery_stored_wh: engine.battery_stored_wh,
            wild_kin: engine.wild_kin.clone(),
            player_inventories: engine.player_inventories.clone(),
            player_rosters: engine.player_rosters.clone(),
            player_health: engine.player_health.clone(),
            player_characters: engine.player_characters.clone(),
            saved_players: engine.saved_players.clone(),
            next_entity_uid: engine.next_entity_uid,
            dropped_items: engine.dropped_items.clone(),
            planted_saplings: engine.planted_saplings.clone(),
            player_crafting_queues: engine.player_crafting_queues.clone(),
            player_modes: engine.player_modes.clone(),
            snow_accumulation: engine.snow_accumulation,
            partner_kin: engine.partner_kin.clone(),
            player_partner_roster_idx: engine.player_partner_roster_idx.clone(),
            player_partner_summoned: engine.player_partner_summoned.clone(),
            player_mounts: engine.player_mounts.clone(),
            granted_starter_kits: engine.granted_starter_kits.clone(),
            rng_state: engine.rng_state(),
            fluid_queues: std::array::from_fn(|i| engine.fluid_queues[i].iter().copied().collect()),
        }
    }

    /// Base64-RLE-encodes modified pre-snapshotted chunk `Arc`s sequentially and sorts by `(cx, cz)`.
    ///
    /// Untouched chunks (`!chunk.modified`) are skipped because they regenerate deterministically.
    pub fn encode_chunk_arcs_sequential(
        chunks: &[((i32, i32), std::sync::Arc<VoxelChunk>)],
    ) -> Vec<(i32, i32, String)> {
        let mut rle_chunks: Vec<(i32, i32, String)> = chunks
            .iter()
            .filter(|(_, chunk)| chunk.modified)
            .map(|((cx, cz), chunk)| (*cx, *cz, Self::encode_rle_runs(&chunk.encode_rle())))
            .collect();
        rle_chunks.sort_unstable_by_key(|&(cx, cz, _)| (cx, cz));
        rle_chunks
    }

    /// Merges base64-encoded archived modified chunks into `rle_chunks` when absent and sorts by `(cx, cz)`.
    pub fn merge_archived_rle(
        rle_chunks: &mut Vec<(i32, i32, String)>,
        archived: &[((i32, i32), std::sync::Arc<Vec<(u16, u16)>>)],
    ) {
        if archived.is_empty() {
            return;
        }
        let present: std::collections::HashSet<(i32, i32)> =
            rle_chunks.iter().map(|&(cx, cz, _)| (cx, cz)).collect();
        let mut added = false;
        for ((cx, cz), rle) in archived {
            if !present.contains(&(*cx, *cz)) {
                rle_chunks.push((*cx, *cz, Self::encode_rle_runs(rle)));
                added = true;
            }
        }
        if added {
            rle_chunks.sort_unstable_by_key(|&(cx, cz, _)| (cx, cz));
        }
    }

    /// Captures a full [`SaveSnapshot`] from `engine`, base64-RLE-encoding only modified loaded
    /// chunks in parallel and preserving any archived modified chunks.
    pub fn from_engine(engine: &SimulationEngine) -> Self {
        let entries: Vec<((i32, i32), &VoxelChunk)> = engine
            .chunks
            .iter()
            .filter(|(_, ch)| ch.modified)
            .map(|(&c, ch)| (c, ch))
            .collect();
        let mut rle_chunks: Vec<(i32, i32, String)> = entries
            .into_par_iter()
            .map(|((cx, cz), chunk)| (cx, cz, Self::encode_rle_runs(&chunk.encode_rle())))
            .collect();
        if !engine.archived_chunks.is_empty() {
            let archived: Vec<((i32, i32), std::sync::Arc<Vec<(u16, u16)>>)> = engine
                .archived_chunks
                .iter()
                .map(|(&c, rle)| (c, std::sync::Arc::clone(rle)))
                .collect();
            Self::merge_archived_rle(&mut rle_chunks, &archived);
        } else {
            rle_chunks.sort_unstable_by_key(|&(cx, cz, _)| (cx, cz));
        }
        Self::from_engine_with_rle(engine, rle_chunks)
    }

    /// Reconstructs a [`SimulationEngine`] from this snapshot.
    ///
    /// Note that content packs are not stored in the snapshot; callers should
    /// re-register packs on the returned engine and then call
    /// [`SaveSnapshot::sync_pack_overrides`].
    pub fn into_engine_full(self) -> SimulationEngine {
        let mut engine = SimulationEngine::new_with_config(
            self.world_seed,
            self.world_ceiling,
            self.tick_config,
        );
        engine.tick_count = self.tick_count;
        engine.time_of_day_ticks = self.time_of_day_ticks;
        engine.time_paused = self.time_paused;
        // Clamp/normalize loaded settings so out-of-range values from edited or legacy files stay safe.
        engine.weather_settings = self.weather_settings.sanitized();
        engine.calendar = self.calendar;
        engine.calendar.ticks_per_season = engine.calendar.ticks_per_season.max(1);
        engine.weather = self.weather;
        engine.weather_ticks_remaining = self.weather_ticks_remaining;
        engine.disaster_cooldown_ticks = self.disaster_cooldown_ticks;
        engine.active_disasters = self.active_disasters;
        engine.lightning_rod_positions = self.lightning_rod_positions;
        engine.healing_crystals = self.healing_crystals;
        engine.chests = self.chests;
        engine.block_facings = self.block_facings.into_iter().collect();
        engine.crop_plots = self.crop_plots;
        engine.force_fields = self.force_fields;
        engine.active_kin_augments = self.active_kin_augments;
        let decoded: Vec<((i32, i32), VoxelChunk)> = self
            .rle_chunks
            .into_par_iter()
            .filter_map(|(cx, cz, b64)| {
                let runs = match Self::decode_rle_runs(&b64) {
                    Ok(r) => r,
                    Err(err) => {
                        eprintln!(
                            "[Save] Skipping corrupt RLE chunk ({cx}, {cz}) so terrain regenerates: {err}"
                        );
                        return None;
                    }
                };
                let mut chunk = VoxelChunk::decode_rle(cx, cz, &runs);
                chunk.modified = true;
                Some(((cx, cz), chunk))
            })
            .collect();
        engine.chunks = decoded.into_iter().collect();
        engine.boilers = self.boilers;
        engine.dynamos = self.dynamos;
        engine.kinetic_graph = self.kinetic_graph;
        engine.windmills = self.windmills;
        engine.water_wheels = self.water_wheels;
        engine.mechanical_belts = self.mechanical_belts;
        engine.conveyor_lifts = self.conveyor_lifts;
        engine.food_ovens = self.food_ovens;
        engine.fluid_pipes = self.fluid_pipes;
        engine.mechanical_pumps = self.mechanical_pumps;
        engine.multiblock_boilers = self.multiblock_boilers;
        engine.pressure_tanks = self.pressure_tanks;
        engine.steam_turbines = self.steam_turbines;
        engine.exhaust_units = self.exhaust_units;
        engine.crucible_foundries = self.crucible_foundries;
        engine.crucible_spouts = self.crucible_spouts;
        engine.casting_stations = self.casting_stations;
        engine.forge_anvils = self.forge_anvils;
        engine.distillation_stills = self.distillation_stills;
        engine.kinetic_chutes = self.kinetic_chutes;
        engine.kinetic_funnels = self.kinetic_funnels;
        engine.kinetic_machines = self.kinetic_machines;
        engine.world_furnaces = self.world_furnaces;
        engine.rebuild_machine_index();
        if !engine.kinetic_graph.nodes.is_empty() {
            engine.kinetic_graph.solve();
        }
        engine.electrical_supplied_w = self.electrical_supplied_w;
        engine.battery_stored_wh = self.battery_stored_wh;
        engine.wild_kin = self.wild_kin;
        engine.player_inventories = self.player_inventories;
        engine.player_rosters = self.player_rosters;
        engine.player_health = self.player_health;
        engine.player_characters = self.player_characters;
        engine.saved_players = self.saved_players;
        engine.dropped_items = self.dropped_items;
        engine.planted_saplings = self.planted_saplings;
        engine.player_crafting_queues = self.player_crafting_queues;
        engine.player_modes = self.player_modes;
        engine.snow_accumulation = self.snow_accumulation.clamp(0.0, 1.0);
        engine.partner_kin = self.partner_kin;
        engine.player_partner_roster_idx = self.player_partner_roster_idx;
        engine.player_partner_summoned = self.player_partner_summoned;
        engine.player_mounts = self.player_mounts;
        engine.granted_starter_kits = self.granted_starter_kits;
        engine.set_rng_state(self.rng_state);
        for (i, src) in self.fluid_queues.into_iter().enumerate() {
            let dst = &mut engine.fluid_queues[i];
            let set = &mut engine.fluid_queue_sets[i];
            dst.clear();
            set.clear();
            for pos in src {
                if set.insert(pos) {
                    dst.push_back(pos);
                }
            }
        }
        engine.enqueue_unstable_fluids_in_loaded_chunks();
        let max_uid = engine
            .wild_kin
            .iter()
            .map(|k| k.id)
            .chain(engine.partner_kin.values().map(|p| p.kin_uid))
            .chain(engine.player_rosters.values().flatten().map(|k| k.uid))
            .chain(
                engine
                    .saved_players
                    .values()
                    .flat_map(|s| s.roster.iter().map(|k| k.uid)),
            )
            .max()
            .unwrap_or(99);
        engine.next_entity_uid = self.next_entity_uid.max(max_uid.saturating_add(1));
        engine
    }

    /// Re-applies pack-defined overrides (such as seasonal crop growth multipliers)
    /// after packs have been registered on a restored [`SimulationEngine`].
    pub fn sync_pack_overrides(engine: &mut SimulationEngine) {
        if let Some(season_def) = engine.pack_seasons.get(&engine.calendar.current_season) {
            engine.calendar.custom_growth_multiplier = Some(season_def.crop_growth_multiplier);
        }
    }

    /// Serializes this snapshot to JSON and writes it atomically to `path`.
    ///
    /// Creates missing parent directories, writes to a `.json.tmp` sibling file,
    /// calls `sync_all()` to flush data to disk, and renames over `path` so an
    /// interrupted write never corrupts an existing save file.
    pub fn save_atomic(&self, path: impl AsRef<Path>) -> Result<(), SaveError> {
        let target = path.as_ref();
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| SaveError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
        }

        // Write to a PID-scoped temporary sibling file first so rename() is atomic on the same filesystem.
        let file_name = target
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("save.json");
        let tmp_path = target.with_file_name(format!("{file_name}.tmp.{}", std::process::id()));
        let write_res: Result<(), SaveError> = (|| {
            let file = fs::File::create(&tmp_path).map_err(|source| SaveError::Io {
                path: tmp_path.clone(),
                source,
            })?;
            let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
            serde_json::to_writer(&mut writer, self).map_err(|source| SaveError::Json {
                path: target.to_path_buf(),
                source,
            })?;
            writer.flush().map_err(|source| SaveError::Io {
                path: tmp_path.clone(),
                source,
            })?;
            let file = writer.into_inner().map_err(|err| SaveError::Io {
                path: tmp_path.clone(),
                source: err.into_error(),
            })?;
            // Ensure file contents hit stable storage before replacing the target.
            file.sync_all().map_err(|source| SaveError::Io {
                path: tmp_path.clone(),
                source,
            })?;
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }

        if let Err(source) = fs::rename(&tmp_path, target) {
            let _ = fs::remove_file(&tmp_path);
            return Err(SaveError::Io {
                path: target.to_path_buf(),
                source,
            });
        }
        Ok(())
    }

    /// Reads and deserializes a [`SaveSnapshot`] from a JSON file at `path`.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, SaveError> {
        let p = path.as_ref();
        let bytes = fs::read(p).map_err(|source| SaveError::Io {
            path: p.to_path_buf(),
            source,
        })?;
        serde_json::from_slice::<Self>(&bytes).map_err(|source| SaveError::Json {
            path: p.to_path_buf(),
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{DisasterKind, Season};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn snapshot_round_trip() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("aetherwork_snap_{nanos}.json"));

        let mut sim = SimulationEngine::new_with_config(9001, 10_000, TickConfig::default());
        sim.ensure_chunks_around(0, 0, 1);
        sim.seed_starter_outpost_entities();
        sim.ensure_player_profile(1);
        assert!(sim
            .set_block(1, 30, 1, engine_core::BLOCK_COPPER_COIL)
            .is_some());
        sim.weather = Weather::Hurricane;
        sim.active_disasters.push(ActiveDisaster {
            id: "d1".into(),
            kind: DisasterKind::Hurricane,
            x: 10.0,
            z: 20.0,
            vx: 0.1,
            vz: -0.1,
            radius: 50.0,
            intensity: 1.5,
            ticks_remaining: 200,
        });
        let mut hero = PlayerCharacterProfile::default();
        hero.gender = engine_core::Gender::Female;
        hero.apply_species_preset(engine_core::PlayerSpecies::Catkin);
        hero.apply_class_preset(engine_core::PlayerClass::Mage);
        sim.set_player_character(1, hero.clone(), false);
        sim.players.insert(
            1,
            engine_core::RemotePlayerState {
                id: 1,
                name: "Hedgie".into(),
                pos: [72.5, 290.0, -18.5],
                yaw: 2.1,
                pitch: -0.15,
                character: hero.clone(),
            },
        );
        sim.snapshot_active_player(1);
        sim.step_single_tick();

        SaveSnapshot::from_engine(&sim).save_atomic(&path).unwrap();
        let loaded = SaveSnapshot::load_from_file(&path).unwrap();
        assert_eq!(loaded.format_version, SaveSnapshot::CURRENT_FORMAT_VERSION);
        assert_eq!(loaded.world_ceiling, 10_000);
        assert!(
            loaded.rle_chunks.len() < sim.chunks.len(),
            "only modified chunks should be persisted ({} vs {})",
            loaded.rle_chunks.len(),
            sim.chunks.len()
        );
        let mut restored = loaded.into_engine_full();

        assert_eq!(restored.world_seed, 9001);
        assert_eq!(restored.world_ceiling, 10_000);
        assert_eq!(restored.tick_count, sim.tick_count);
        assert_eq!(restored.weather, Weather::Hurricane);
        assert_eq!(restored.active_disasters.len(), 1);
        assert_eq!(restored.calendar.current_season, Season::Spring);
        assert_eq!(restored.get_block(1, 30, 1), engine_core::BLOCK_COPPER_COIL);
        // Untouched chunk regenerates deterministically from seed + ceiling.
        restored.ensure_chunk(1, 1);
        assert_eq!(restored.chunks.get(&(1, 1)), sim.chunks.get(&(1, 1)));
        assert_eq!(restored.boilers.len(), sim.boilers.len());
        assert_eq!(restored.dynamos.len(), sim.dynamos.len());
        assert_eq!(restored.wild_kin.len(), sim.wild_kin.len());
        assert!(restored.player_inventories.contains_key(&1));
        assert!(restored.player_rosters.contains_key(&1));
        assert_eq!(restored.player_character_profile(1), hero);
        assert_eq!(
            restored.saved_players.get("hedgie").map(|r| r.pos),
            Some([72.5, 290.0, -18.5])
        );
        assert!((restored.battery_stored_wh - sim.battery_stored_wh).abs() < 1e-6);

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn snapshot_preserves_flat_ceiling_and_weather_settings() {
        let mut sim = SimulationEngine::new_with_config(777, 0, TickConfig::default());
        sim.weather_settings = WeatherSettings {
            min_duration_secs: 240,
            max_duration_secs: 600,
            change_frequency: 0.5,
            disaster_frequency: 0.25,
            disaster_cooldown_secs: 1_800,
        };
        sim.disaster_cooldown_ticks = 900;

        let snap = SaveSnapshot::from_engine(&sim);
        assert_eq!(snap.format_version, SaveSnapshot::CURRENT_FORMAT_VERSION);
        let json = serde_json::to_string(&snap).unwrap();
        let restored: SaveSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.world_ceiling, 0);
        assert_eq!(restored.weather_settings, sim.weather_settings);
        assert_eq!(restored.disaster_cooldown_ticks, 900);
        let restored_engine = restored.into_engine_full();
        assert_eq!(restored_engine.world_ceiling, 0);
        assert_eq!(restored_engine.weather_settings, sim.weather_settings);
        assert_eq!(restored_engine.disaster_cooldown_ticks, 900);
    }

    #[test]
    fn phase_3c_rle_base64_roundtrip_and_modified_only_persistence() {
        let cases: [Vec<(u16, u16)>; 5] = [
            vec![],
            vec![(1, 4096)],
            vec![(0, 128), (42, 513)],
            vec![(7, 1), (19, 300), (65535, 65535)],
            (0..100u16).map(|i| (i * 3, i + 1)).collect(),
        ];
        for runs in &cases {
            let enc = SaveSnapshot::encode_rle_runs(runs);
            let dec = SaveSnapshot::decode_rle_runs(&enc).expect("valid base64 RLE");
            assert_eq!(&dec, runs);
        }
        assert!(SaveSnapshot::decode_rle_runs("abc").is_err());
        assert!(SaveSnapshot::decode_rle_runs("!!!!").is_err());
        assert!(SaveSnapshot::decode_rle_runs("A===").is_err());
        assert!(SaveSnapshot::decode_rle_runs("AA==AAAA").is_err());

        let mut sim = SimulationEngine::new_with_config(2026, 256, TickConfig::default());
        sim.ensure_chunk(0, 0); // untouched
        sim.ensure_chunk(1, 0); // modified and kept loaded
        sim.ensure_chunk(2, 0); // modified and archived
        sim.chunks.get_mut(&(0, 0)).unwrap().modified = false;
        sim.set_block(16 + 2, 18, 3, engine_core::BLOCK_BRASS_CASING);
        sim.set_block(32 + 4, 18, 5, engine_core::BLOCK_COPPER_COIL);
        assert!(sim.archive_or_evict_chunk(2, 0));

        let snap = SaveSnapshot::from_engine(&sim);
        let saved_coords: Vec<(i32, i32)> = snap
            .rle_chunks
            .iter()
            .map(|&(cx, cz, _)| (cx, cz))
            .collect();
        assert_eq!(saved_coords, vec![(1, 0), (2, 0)]);

        let restored = snap.into_engine_full();
        assert!(!restored.chunks.contains_key(&(0, 0)));
        assert_eq!(
            restored.get_block(16 + 2, 18, 3),
            engine_core::BLOCK_BRASS_CASING
        );
        assert_eq!(
            restored.get_block(32 + 4, 18, 5),
            engine_core::BLOCK_COPPER_COIL
        );
    }

    #[test]
    fn archived_modified_chunk_restores_and_persists_in_save_snapshot() {
        let mut sim = SimulationEngine::new_with_config(888, 256, TickConfig::default());
        sim.ensure_chunk(5, 5);
        sim.set_block(5 * 16 + 3, 20, 5 * 16 + 4, engine_core::BLOCK_BRASS_CASING);
        assert!(sim.chunks.get(&(5, 5)).unwrap().modified);

        let archived = sim.archive_or_evict_chunk(5, 5);
        assert!(archived);
        assert!(!sim.chunks.contains_key(&(5, 5)));
        assert!(sim.archived_chunks.contains_key(&(5, 5)));

        // Save snapshot must include archived modified chunk even while evicted from `sim.chunks`.
        let snap = SaveSnapshot::from_engine(&sim);
        let restored = snap.into_engine_full();
        assert_eq!(
            restored.get_block(5 * 16 + 3, 20, 5 * 16 + 4),
            engine_core::BLOCK_BRASS_CASING
        );
        assert!(restored.chunks.get(&(5, 5)).unwrap().modified);

        // Restoring directly on `sim` via `ensure_chunk` restores modified voxels and clears archive.
        sim.ensure_chunk(5, 5);
        assert!(!sim.archived_chunks.contains_key(&(5, 5)));
        assert_eq!(
            sim.get_block(5 * 16 + 3, 20, 5 * 16 + 4),
            engine_core::BLOCK_BRASS_CASING
        );
    }

    #[test]
    fn phase_2c2_snapshot_preserves_rng_mounts_kits_and_full_player_record() {
        let mut sim = SimulationEngine::new_with_config(31415, 256, TickConfig::default());
        sim.ensure_chunk(0, 0);
        sim.ensure_player_profile(1);
        sim.set_rng_state(0xDEAD_BEEF_CAFE_BABE);
        let kin_uid = sim.player_rosters[&1][0].uid;
        sim.players.insert(
            1,
            engine_core::RemotePlayerState {
                id: 1,
                name: "Mira".into(),
                pos: [2.5, 30.0, 2.5],
                yaw: 0.5,
                pitch: -0.1,
                character: PlayerCharacterProfile::default(),
            },
        );
        sim.player_health.entry(1).or_default().hp = 55.0;
        sim.player_crafting_queues.insert(
            1,
            vec![CraftingQueueJob {
                recipe_id: "aetherwork:craft_wrench".into(),
                recipe_name: "Tinker's Spanner".into(),
                machine_id: "aetherwork:hand".into(),
                batch_count: 2,
                ticks_remaining: 8,
                total_ticks: 20,
                resolved_outputs: vec![("aetherwork:wrench".into(), 2)],
            }],
        );
        sim.player_partner_roster_idx.insert(1, 0);
        sim.player_partner_summoned.insert(1, true);
        sim.player_mounts.insert(1, kin_uid);
        assert!(sim.mark_starter_kit_granted("Mira"));
        sim.snapshot_active_player(1);

        let snap = SaveSnapshot::from_engine(&sim);
        assert_eq!(snap.format_version, SaveSnapshot::CURRENT_FORMAT_VERSION);
        let json = serde_json::to_string(&snap).unwrap();
        let reloaded: SaveSnapshot = serde_json::from_str(&json).unwrap();
        let restored = reloaded.into_engine_full();
        assert_eq!(restored.rng_state(), 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(restored.player_mounts.get(&1).copied(), Some(kin_uid));
        assert!(restored.has_granted_starter_kit("mira"));
        let rec = restored.saved_players.get("mira").expect("saved mira");
        assert!((rec.health.hp - 55.0).abs() < 1e-4);
        assert_eq!(rec.crafting_queue.len(), 1);
        assert!(rec.partner_summoned);
        assert_eq!(rec.mounted_kin_uid, Some(kin_uid));
        assert!(rec.granted_starter_kit);
    }
}
