//! Client-server network protocol, encrypted transport, and length-prefixed framing for Aetherwork.
//!
//! Messages between the game client and authoritative simulation server are serialized as JSON
//! over a byte stream (typically TCP). Live sessions negotiate the `AETHSEC2` encrypted transport
//! (`client_handshake` / `server_handshake`: X25519 key exchange + HKDF-SHA256 + ChaCha20-Poly1305
//! AEAD with monotonic `u64` replay-protection nonces) via `SecureReader` and `SecureWriter`;
//! raw framing helpers [`write_frame`] and [`read_frame`] handle the underlying length-prefixed
//! frames.
//!
//! High-frequency world replication uses delta-encoded `WorldTickSnapshot` payloads
//! (`WorldStaticStateDelta`, `WorldFactoryStateDelta`) and batched `ServerMessage::BlocksUpdated`
//! diffs to avoid resending unchanged world or factory state. Session handshakes also exchange
//! `loaded_packs` (`(pack_id, version)`) in [`ClientMessage::Hello`] and
//! [`ServerMessage::Welcome`] so missing required server packs are rejected and version mismatches
//! surface clear warnings.
//!
//! ## Wire Framing
//!
//! Each frame has the layout:
//! - **4-byte big-endian `u32`**: payload byte length `N`.
//! - **`N` bytes**: UTF-8 JSON encoding of [`ClientMessage`] or [`ServerMessage`] (or AEAD
//!   ciphertext + tag when sent over `SecureReader` / `SecureWriter`).
//!
//! Frames larger than [`MAX_FRAME_BYTES`] (16 MiB) are rejected on both send and
//! receive to guard against malformed length prefixes and unbounded allocations.

pub mod crypto;

use crypto::{
    chacha20_poly1305_open_into, chacha20_poly1305_seal_into, fill_random, hkdf_sha256, sha256,
    x25519, x25519_public,
};
use engine_core::{
    ActiveDisaster, BattleCommand, BlockPos, CastingStation, ChestStorage, ConveyorLift, CropPlot,
    CrucibleFoundry, DebugCommand, DistillationStill, DroppedItemEntity, EncounterOutcome,
    EncounterState, ExhaustUnit, FallingPlantEvent, FluidPipeNode, FoodOven, ForceFieldEmitter,
    ForgeAnvil, GameMode, KinAugmentation, KinInstance, KinRideCapability, KineticAxis,
    KineticChute, KineticDynamo, KineticFunnel, KineticGridSummary, KineticMachine,
    KineticNetworkGraph, MechanicalBelt, MechanicalPump, MultiblockBoiler, PartnerKinEntity,
    PlayerCharacterProfile, PlayerHealthState, PlayerInventory, PressureTank, RemotePlayerState,
    Season, SteamBoiler, SteamTurbine, WaterWheel, Weather, WildKinEntity, WindmillBearing,
    WorldFurnace,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::io::{self, Read, Write};

/// Default TCP port used by the dedicated Aetherwork server.
pub const DEFAULT_SERVER_PORT: u16 = 27420;
/// Default `host:port` address the dedicated server binds to and the client connects to.
pub const DEFAULT_SERVER_ADDR: &str = "127.0.0.1:27420";
/// Maximum allowed JSON payload size per network frame (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Stricter maximum inbound JSON payload size for client-to-server control messages (128 KiB).
pub const MAX_CLIENT_FRAME_BYTES: usize = 128 * 1024;
/// Protocol magic header for the Noise-style static+ephemeral X25519 + ChaCha20-Poly1305 handshake.
const HANDSHAKE_MAGIC: &[u8; 8] = b"AETHSEC2";
/// Maximum allowed length for a sanitized player display name.
pub const MAX_PLAYER_NAME_LEN: usize = 24;

/// Sanitizes a player display name, stripping control characters, clamping to
/// [`MAX_PLAYER_NAME_LEN`], and falling back to `"Pioneer"` if empty.
pub fn sanitize_player_name(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | ' '))
        .take(MAX_PLAYER_NAME_LEN)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "Pioneer".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Messages sent from a game client to the authoritative simulation server.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ClientMessage {
    /// Initial handshake identifying and authenticating the connecting player.
    Hello {
        /// Display/account name used to load or create the player's save record.
        player_name: String,
        /// Optional persistent per-client authentication token (prevents offline name impersonation).
        #[serde(default)]
        auth_token: Option<String>,
        /// Optional server join password when the server requires one.
        #[serde(default)]
        password: Option<String>,
        /// Loaded content packs `(pack_id, version)` reported by the client.
        #[serde(default)]
        loaded_packs: Vec<(String, String)>,
    },
    /// Player position and look-orientation update.
    Move {
        /// World-space coordinates `[x, y, z]` in blocks.
        pos: [f32; 3],
        /// Horizontal look angle in radians.
        yaw: f32,
        /// Vertical look angle in radians.
        pitch: f32,
    },
    /// Requests RLE-compressed terrain data for the specified `(cx, cz)` chunk coordinates.
    RequestChunks {
        /// List of `(chunk_x, chunk_z)` coordinates to stream to the client.
        coords: Vec<(i32, i32)>,
    },
    /// Requests breaking a solid block or harvesting a mature crop at `(x, y, z)`.
    BreakOrHarvestBlock {
        /// World X block coordinate.
        x: i32,
        /// World Y block coordinate.
        y: i32,
        /// World Z block coordinate.
        z: i32,
    },
    /// Requests placing the currently selected hotbar item/block at `(x, y, z)`.
    PlaceSelected {
        /// World X block coordinate.
        x: i32,
        /// World Y block coordinate.
        y: i32,
        /// World Z block coordinate.
        z: i32,
    },
    /// Uses/activates the item in the currently selected hotbar slot.
    UseSelectedItem,
    /// Triggers the quick-heal action (consumes a healing item if available).
    UseQuickHeal,
    /// Initiates a melee/overworld attack against a wild Kin entity.
    AttackWildKin {
        /// Runtime entity ID of the targeted wild Kin.
        wild_kin_id: u64,
    },
    /// Changes the active hotbar slot index.
    SelectHotbar {
        /// Zero-based hotbar slot index.
        slot: usize,
    },
    /// Swaps two inventory slots or merges identical stackable items into `to`.
    InventorySwapOrMerge {
        /// Source inventory slot index.
        from: usize,
        /// Destination inventory slot index.
        to: usize,
    },
    /// Moves a single item from `from` to `to` (used for splitting stacks into the craft grid).
    InventoryMoveOne {
        /// Source inventory slot index.
        from: usize,
        /// Destination inventory slot index.
        to: usize,
    },
    /// Crafts a specific recipe directly by ID from available inventory materials.
    CraftRecipe {
        /// Namespaced recipe identifier (e.g., `"aetherwork:craft_aether_orb"`).
        recipe_id: String,
    },
    /// Crafts whatever recipe matches the current 3x3 crafting grid contents.
    CraftFromGrid,
    /// Returns all items currently in the crafting grid back to the player's inventory.
    ClearCraftGrid,
    /// Auto-populates the crafting grid with ingredients for `recipe_id`.
    LoadRecipeToGrid {
        /// Namespaced recipe identifier to stage in the crafting grid.
        recipe_id: String,
    },
    /// Starts a turn-based Kin battle encounter with a wild Kin.
    StartEncounter {
        /// Runtime entity ID of the wild Kin to engage.
        wild_kin_id: u64,
    },
    /// Submits a player command during an active turn-based Kin encounter.
    BattleAction {
        /// Chosen battle action (move, capture orb, switch, or flee).
        action: BattleCommand,
    },
    /// Assigns a roster Kin to a nearby machinery augmentation slot.
    AssignKinAugment {
        /// Zero-based index into the player's Kin roster.
        kin_index: usize,
    },
    /// Toggles an existing Kin augmentation between active and paused.
    ToggleKinAugment {
        /// Zero-based index into the player's Kin roster.
        kin_index: usize,
    },
    /// Reorders two Kin in the player's roster.
    SwapKinRosterSlots {
        /// First roster slot index.
        from_index: usize,
        /// Second roster slot index.
        to_index: usize,
    },
    /// Summons or recalls the player's active partner Kin in the overworld.
    TogglePartnerSummon,
    /// Mounts or dismounts the player's active rideable partner Kin.
    ToggleMountKin,
    /// Interacts with the summoned partner Kin (e.g., bonding/petting).
    InteractPartner,
    /// Selects which roster Kin is designated as the active overworld partner.
    SetActivePartner {
        /// Zero-based index into the player's Kin roster.
        roster_index: usize,
    },
    /// Updates the player's character appearance/species/class profile.
    SetCharacterProfile {
        /// Updated character customization profile.
        profile: PlayerCharacterProfile,
        /// If `true`, grants the starter kit associated with the selected class.
        grant_class_kit: bool,
    },
    /// Updates a placed Conveyor Lift's vertical height (`2..=20`).
    SetConveyorLiftHeight {
        /// Any block position belonging to the Conveyor Lift.
        pos: BlockPos,
        /// Target height in blocks (`2..=20`).
        height: u8,
    },
    /// Updates a placed Hearth Tunnel Oven's target temperature and internal belt speed.
    SetFoodOvenParams {
        /// Any block position belonging to the Hearth Tunnel Oven.
        pos: BlockPos,
        /// Target temperature in °C (`100..=300`).
        target_temp_c: f32,
        /// Internal belt speed multiplier (`0.25..=2.0`).
        belt_speed: f32,
    },
    /// Sets a placed kinetic block's orientation axis (e.g. Steam Turbine).
    SetKineticBlockAxis {
        /// Target block position.
        pos: BlockPos,
        /// Orientation axis (`X`, `Y`, or `Z`).
        axis: KineticAxis,
    },
    /// Sets a placed Hearth Tunnel Oven's standalone orientation.
    SetFoodOvenOrientation {
        /// Anchor position of the Hearth Tunnel Oven.
        pos: BlockPos,
        /// Horizontal axis (`X` or `Z`).
        axis: KineticAxis,
        /// Direction sign (`1` or `-1`).
        dir_sign: i8,
    },
    /// Interacts with a Hearth Tunnel Oven (load fuel/food or collect output).
    InteractFoodOven {
        /// Any block position belonging to the Hearth Tunnel Oven.
        pos: BlockPos,
    },
    /// Interacts with a Steam Boiler, Multiblock Boiler, Pressure Tank, or Exhaust unit.
    InteractSteamBlock {
        /// Target block position.
        pos: BlockPos,
    },
    /// Interacts with any kinetic, power, pulverizer, steam, foundry, still, or inline pipe block.
    InteractKineticBlock {
        /// Target block position.
        pos: BlockPos,
    },
    /// Inserts/extracts an item on a Mechanical Belt or reverses it with a Tinker's Spanner.
    InteractBelt {
        /// Any block position belonging to the Mechanical Belt.
        pos: BlockPos,
    },
    /// Deposits a player inventory slot into an open tiered storage chest.
    ChestDeposit {
        /// Chest block position.
        pos: BlockPos,
        /// Source slot index in the player's inventory.
        player_slot: usize,
    },
    /// Withdraws a chest slot into the player's inventory.
    ChestWithdraw {
        /// Chest block position.
        pos: BlockPos,
        /// Source slot index inside the chest.
        chest_slot: usize,
    },
    /// Upgrades a placed storage chest directly or with a chest upgrade kit item.
    ChestUpgrade {
        /// Chest block position.
        pos: BlockPos,
        /// Optional upgrade kit item ID held by the player (`None` upgrades from modal button).
        kit_item_id: Option<String>,
    },
    /// Direct right-click interaction with an Arc Furnace (collect output or insert fuel/ore).
    InteractFurnace {
        /// Arc Furnace block position.
        pos: BlockPos,
    },
    /// Starts a specific Arc Smelter recipe inside a placed Arc Furnace.
    StartFurnaceRecipe {
        /// Arc Furnace block position.
        pos: BlockPos,
        /// Recipe ID matching `machine_id == "aetherwork:arc_smelter"`.
        recipe_id: String,
    },
    /// Starts smelting from the player's 3x3 crafting grid into the open Arc Furnace.
    StartFurnaceFromGrid {
        /// Arc Furnace block position.
        pos: BlockPos,
    },
    /// Restores the player's party Kin using a nearby Healing Crystal station.
    UseHealingCrystal,
    /// Applies one Vitality Salve to the player's summoned partner Kin.
    UseVitalitySalvePartner,
    /// Applies one Vitality Salve to a nearby wild Kin.
    UseVitalitySalveWildKin {
        /// Runtime entity ID of the wild Kin.
        wild_kin_id: u64,
    },
    /// Applies one Vitality Salve to a Kin in the player's roster.
    UseVitalitySalveRoster {
        /// Zero-based index into the player's Kin roster.
        roster_index: usize,
    },
    /// Scans a wild Kin out-of-battle using an Aether Orb.
    ScanWildKin {
        /// Runtime entity ID of the wild Kin.
        wild_kin_id: u64,
    },
    /// Sets the inline flow direction of a placed pipe valve, flow meter, or regulator.
    SetPipeFittingDir {
        /// Target block position.
        pos: BlockPos,
        /// Unit cardinal direction `[dx, dy, dz]`.
        dir: [i8; 3],
    },
    /// Cycles the inline orientation of a pipe valve, flow meter, or regulator.
    RotatePipeFitting {
        /// Target block position.
        pos: BlockPos,
    },
    /// Reverses flow direction on a Conveyor Strap or Conveyor Lift using a Tinker's Spanner.
    ReverseKineticFlow {
        /// Any block position belonging to the Conveyor Strap or Conveyor Lift.
        pos: BlockPos,
    },
    /// Executes a developer/admin debug command on the server.
    DebugCommand {
        /// Debug command payload (e.g., weather override, teleport).
        cmd: DebugCommand,
    },
    /// Graceful disconnect notification before closing the stream.
    Disconnect,
}

/// Serde default for `ServerMessage::Welcome::world_ceiling` when talking to older servers.
fn default_world_ceiling() -> u32 {
    engine_core::DEFAULT_WORLD_CEILING
}

/// Serde default for `ServerMessage::WorldTickSnapshot::time_of_day_ticks`.
fn default_time_of_day_ticks() -> u64 {
    engine_core::DEFAULT_START_TIME_TICKS
}

/// Slow-changing static world placement & structure state shipped only when dirty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldStaticStateDelta {
    /// Active protective force-field emitters.
    pub force_fields: Vec<ForceFieldEmitter>,
    /// Active planted crop plots.
    pub crop_plots: Vec<CropPlot>,
    /// Active Kin machinery augmentations.
    pub active_kin_augments: Vec<KinAugmentation>,
    /// Block positions of placed lightning rods.
    pub lightning_rod_positions: Vec<BlockPos>,
    /// Placed tiered storage chests and their stored item stacks.
    pub chests: Vec<ChestStorage>,
    /// Block coordinates of placed Healing Crystals.
    pub healing_crystals: Vec<BlockPos>,
    /// Cardinal facing overrides for placed stations/chests.
    pub block_facings: Vec<(BlockPos, u8)>,
    /// Placed Crucible Pour Spouts.
    pub crucible_spouts: Vec<BlockPos>,
    /// Placed Tinker's Assembly Benches.
    pub forge_anvils: Vec<ForgeAnvil>,
}

/// Factory, kinetic, fluid, and furnace machinery state shipped only when dirty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldFactoryStateDelta {
    /// Steam boilers in the world.
    pub boilers: Vec<SteamBoiler>,
    /// Kinetic dynamos in the world.
    pub dynamos: Vec<KineticDynamo>,
    /// Aggregate kinetic power network summary.
    pub kinetic_summary: KineticGridSummary,
    /// Discrete kinetic network graph state.
    pub kinetic_graph: KineticNetworkGraph,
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
    /// Placed variable-size multiblock boilers.
    pub multiblock_boilers: Vec<MultiblockBoiler>,
    /// Placed pressurized steam tanks.
    pub pressure_tanks: Vec<PressureTank>,
    /// Placed kinetic steam turbines.
    pub steam_turbines: Vec<SteamTurbine>,
    /// Placed CO2 exhaust tanks and filters.
    pub exhaust_units: Vec<ExhaustUnit>,
    /// Placed multiblock Crucible Foundries.
    pub crucible_foundries: Vec<CrucibleFoundry>,
    /// Placed Casting Tables and Basins.
    pub casting_stations: Vec<CastingStation>,
    /// Placed Fractional Distillation Stills.
    pub distillation_stills: Vec<DistillationStill>,
    /// Placed vertical gravity chutes in the world.
    pub kinetic_chutes: Vec<KineticChute>,
    /// Placed item funnels in the world.
    pub kinetic_funnels: Vec<KineticFunnel>,
    /// Placed kinetic processing machines in the world.
    pub kinetic_machines: Vec<KineticMachine>,
    /// Placed windmill bearings in the world.
    pub windmills: Vec<WindmillBearing>,
    /// Placed water wheels in the world.
    pub water_wheels: Vec<WaterWheel>,
    /// Placed in-world Arc Furnaces.
    pub world_furnaces: Vec<WorldFurnace>,
}

/// Messages sent from the authoritative simulation server to a connected client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ServerMessage {
    /// Handshake response sent after [`ClientMessage::Hello`], establishing world parameters.
    Welcome {
        /// Server-assigned runtime player ID for this session.
        player_id: u64,
        /// Deterministic world seed used by the server.
        world_seed: u64,
        /// Maximum terrain/build height limit (`0` for flat worlds).
        #[serde(default = "default_world_ceiling")]
        world_ceiling: u32,
        /// Current server simulation tick at join time.
        tick: u64,
        /// Initial world-space spawn position `[x, y, z]`.
        spawn_pos: [f32; 3],
        /// Active server content packs `(pack_id, version)` for compatibility checks.
        #[serde(default)]
        loaded_packs: Vec<(String, String)>,
    },
    /// RLE-compressed voxel data for a single `16 x H x 16` chunk.
    ChunkData {
        /// Chunk X coordinate.
        cx: i32,
        /// Chunk Z coordinate.
        cz: i32,
        /// Run-length encoded `(block_id, run_length)` pairs matching `VoxelChunk::decode_rle`.
        rle_blocks: Vec<(u16, u16)>,
    },
    /// Incremental single-block state change broadcast to clients.
    BlockUpdated {
        /// World X block coordinate.
        x: i32,
        /// World Y block coordinate.
        y: i32,
        /// World Z block coordinate.
        z: i32,
        /// New block ID at `(x, y, z)`.
        block_id: u16,
    },
    /// Batched multi-block state changes `(x, y, z, block_id)` for a single chunk update.
    BlocksUpdated {
        /// List of `(x, y, z, block_id)` updates to apply atomically.
        updates: Vec<(i32, i32, i32, u16)>,
    },
    /// Visual/gameplay event emitted when a tree or tall plant is felled.
    PlantFelled(FallingPlantEvent),
    /// Periodic authoritative snapshot of shared world state for the current tick.
    WorldTickSnapshot {
        /// Current simulation tick counter.
        tick: u64,
        /// Current in-game season.
        season: Season,
        /// Current in-game year.
        year: u32,
        /// Active weather state.
        weather: Weather,
        /// Simulation ticks remaining before the next weather change.
        weather_ticks_remaining: u32,
        /// Current snow accumulation level (`0.0` = none).
        snow_accumulation: f32,
        /// Current time-of-day in simulation ticks.
        #[serde(default = "default_time_of_day_ticks")]
        time_of_day_ticks: u64,
        /// Whether the day/night clock is paused.
        time_paused: bool,
        /// Currently active natural disasters.
        active_disasters: Vec<ActiveDisaster>,
        /// All connected players' poses and character profiles.
        players: Vec<RemotePlayerState>,
        /// Wild Kin entities currently in the world.
        wild_kin: Vec<WildKinEntity>,
        /// Summoned partner Kin entities currently in the world.
        partner_kin: Vec<PartnerKinEntity>,
        /// Dropped item pickups lying in the world.
        dropped_items: Vec<DroppedItemEntity>,
        /// Total electrical power supplied, in watts.
        electrical_supplied_w: f32,
        /// Total electrical power demanded, in watts.
        electrical_demand_w: f32,
        /// Energy stored in grid batteries, in watt-hours.
        battery_stored_wh: f64,
        /// Slow-changing static world structures/placements (omitted on the wire when unchanged).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        static_world: Option<WorldStaticStateDelta>,
        /// Kinetic/fluid/foundry/furnace machinery state (omitted on the wire when unchanged).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        factory_state: Option<WorldFactoryStateDelta>,
    },
    /// Authoritative private state sync for the receiving player.
    PlayerSync {
        /// Player's inventory, hotbar, and crafting grid.
        inventory: PlayerInventory,
        /// Player's captured Kin roster.
        kin_roster: Vec<KinInstance>,
        /// Active turn-based encounter state, if the player is currently in battle.
        encounter: Option<EncounterState>,
        /// Player's current game mode (e.g., Survival/Creative).
        #[serde(default)]
        game_mode: GameMode,
        /// Player's current HP/stamina/status state.
        #[serde(default)]
        player_health: PlayerHealthState,
        /// Player's character customization profile.
        #[serde(default)]
        character: PlayerCharacterProfile,
        /// Index in `kin_roster` of the currently selected partner Kin.
        #[serde(default)]
        active_partner_index: usize,
        /// Unique ID of the Kin the player is currently riding, if mounted.
        #[serde(default)]
        mounted_kin_uid: Option<u64>,
        /// Ride/mount movement capability of the active or mounted Kin.
        #[serde(default)]
        mount_capability: KinRideCapability,
    },
    /// Turn-by-turn combat log lines and final outcome of a Kin encounter.
    EncounterLog {
        /// Human-readable battle log lines produced by the last turn.
        lines: Vec<String>,
        /// Current or concluding outcome of the encounter.
        outcome: EncounterOutcome,
    },
    /// Server-authoritative pose override (e.g., on teleport or saved-position restore).
    SetPlayerPose {
        /// Target world-space coordinates `[x, y, z]`.
        pos: [f32; 3],
        /// Target horizontal look angle in radians.
        yaw: f32,
        /// Target vertical look angle in radians.
        pitch: f32,
        /// Optional status banner shown to the player explaining the move.
        #[serde(default)]
        notice: Option<String>,
    },
    /// Transient informational or error message displayed on the client HUD.
    Notification {
        /// Notification text.
        message: String,
    },
}

/// Serializes `msg` as JSON and writes a length-prefixed frame to `writer`.
///
/// Wire format: `[4-byte big-endian u32 length][JSON bytes]`. Rejects payloads
/// exceeding [`MAX_FRAME_BYTES`] and flushes `writer` after writing.
pub fn write_frame<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> io::Result<()> {
    let bytes =
        serde_json::to_vec(msg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "network frame exceeds maximum size",
        ));
    }
    // Prefix with a 4-byte big-endian length so the receiver can read exact frame boundaries.
    let len = bytes.len() as u32;
    writer.write_all(&len.to_be_bytes())?;
    writer.write_all(&bytes)?;
    writer.flush()
}

/// Reads a single length-prefixed JSON frame from `reader` and deserializes it as `T`.
///
/// Rejects frames whose declared length exceeds [`MAX_FRAME_BYTES`] before
/// allocating the payload buffer.
pub fn read_frame<R: Read, T: DeserializeOwned>(reader: &mut R) -> io::Result<T> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf)?;
    let len = u32::from_be_bytes(len_buf) as usize;
    // Validate frame size before allocating to prevent OOM on corrupt or hostile streams.
    if len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "incoming network frame exceeds maximum size",
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    serde_json::from_slice(&buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

#[inline]
fn seq_nonce(seq: u64) -> [u8; 12] {
    let mut nonce = [0u8; 12];
    nonce[4..12].copy_from_slice(&seq.to_be_bytes());
    nonce
}

/// Persistent static X25519 server identity keypair used for Noise-style server authentication.
#[derive(Clone)]
pub struct ServerIdentityKey {
    /// 32-byte X25519 private scalar.
    pub secret: [u8; 32],
    /// 32-byte X25519 public key.
    pub public: [u8; 32],
}

impl ServerIdentityKey {
    /// Generates a fresh random [`ServerIdentityKey`] from the OS CSPRNG.
    pub fn generate() -> io::Result<Self> {
        let mut secret = [0u8; 32];
        fill_random(&mut secret)?;
        Ok(Self::from_secret(secret))
    }

    /// Reconstructs a [`ServerIdentityKey`] from an existing 32-byte private key.
    pub fn from_secret(secret: [u8; 32]) -> Self {
        let public = x25519_public(secret);
        Self { secret, public }
    }

    /// Returns a 16-hex-char SHA-256 fingerprint of the server's static public key.
    pub fn fingerprint(&self) -> String {
        pubkey_fingerprint(&self.public)
    }
}

/// Formats a 16-hex-char SHA-256 fingerprint of a 32-byte X25519 public key.
pub fn pubkey_fingerprint(pubkey: &[u8; 32]) -> String {
    let h = sha256(pubkey);
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

fn derive_session_keys_ik(
    ee_shared: &[u8; 32],
    es_shared: &[u8; 32],
    client_eph_pub: &[u8; 32],
    server_eph_pub: &[u8; 32],
    server_static_pub: &[u8; 32],
) -> io::Result<([u8; 32], [u8; 32])> {
    if ee_shared.iter().all(|&b| b == 0) || es_shared.iter().all(|&b| b == 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "rejected degenerate X25519 shared secret",
        ));
    }
    let mut ikm = [0u8; 64];
    ikm[..32].copy_from_slice(ee_shared);
    ikm[32..].copy_from_slice(es_shared);

    let mut transcript = [0u8; 96];
    transcript[..32].copy_from_slice(client_eph_pub);
    transcript[32..64].copy_from_slice(server_eph_pub);
    transcript[64..].copy_from_slice(server_static_pub);
    let salt = sha256(&transcript);

    let mut okm = [0u8; 64];
    hkdf_sha256(&salt, &ikm, b"aetherwork-session-v2", &mut okm);
    let mut c2s = [0u8; 32];
    let mut s2c = [0u8; 32];
    c2s.copy_from_slice(&okm[..32]);
    s2c.copy_from_slice(&okm[32..]);
    Ok((c2s, s2c))
}

/// Encrypted, authenticated, replay-protected outbound frame writer using ChaCha20-Poly1305.
pub struct SecureWriter<W: Write> {
    inner: W,
    key: [u8; 32],
    seq: u64,
    plain_buf: Vec<u8>,
    sealed_buf: Vec<u8>,
    wire_buf: Vec<u8>,
}

impl<W: Write> SecureWriter<W> {
    /// Creates a new [`SecureWriter`] from `inner` and a 256-bit session key.
    pub fn new(inner: W, key: [u8; 32]) -> Self {
        Self {
            inner,
            key,
            seq: 0,
            plain_buf: Vec::new(),
            sealed_buf: Vec::new(),
            wire_buf: Vec::new(),
        }
    }

    fn write_sealed_frame(&mut self, len: u32) -> io::Result<()> {
        self.wire_buf.clear();
        self.wire_buf.reserve(4 + self.sealed_buf.len());
        self.wire_buf.extend_from_slice(&len.to_be_bytes());
        self.wire_buf.extend_from_slice(&self.sealed_buf);
        self.inner.write_all(&self.wire_buf)?;
        self.inner.flush()
    }

    /// Encrypts, authenticates, and writes a JSON-serialized message frame, reusing internal scratch buffers.
    pub fn send<T: Serialize>(&mut self, msg: &T) -> io::Result<()> {
        self.plain_buf.clear();
        serde_json::to_writer(&mut self.plain_buf, msg)?;
        if self.plain_buf.len() > MAX_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "frame exceeds MAX_FRAME_BYTES",
            ));
        }
        if self.seq == u64::MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "session nonce space exhausted",
            ));
        }
        let seq = self.seq;
        self.seq += 1;
        let nonce = seq_nonce(seq);
        let aad = seq.to_be_bytes();
        chacha20_poly1305_seal_into(
            &self.key,
            &nonce,
            &aad,
            &self.plain_buf,
            &mut self.sealed_buf,
        );
        let len = u32::try_from(self.sealed_buf.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
        self.write_sealed_frame(len)
    }

    /// Encrypts, authenticates, and writes raw `payload` bytes.
    pub fn send_bytes(&mut self, payload: &[u8]) -> io::Result<()> {
        if payload.len() > MAX_FRAME_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "frame exceeds MAX_FRAME_BYTES",
            ));
        }
        if self.seq == u64::MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "session nonce space exhausted",
            ));
        }
        let seq = self.seq;
        self.seq += 1;
        let nonce = seq_nonce(seq);
        let aad = seq.to_be_bytes();
        chacha20_poly1305_seal_into(&self.key, &nonce, &aad, payload, &mut self.sealed_buf);
        let len = u32::try_from(self.sealed_buf.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
        self.write_sealed_frame(len)
    }
}

/// Encrypted, authenticated, replay-protected inbound frame reader using ChaCha20-Poly1305.
pub struct SecureReader<R: Read> {
    inner: std::io::BufReader<R>,
    key: [u8; 32],
    seq: u64,
    sealed_buf: Vec<u8>,
    plain_buf: Vec<u8>,
}

impl<R: Read> SecureReader<R> {
    /// Creates a new [`SecureReader`] from `inner` and a 256-bit session key.
    pub fn new(inner: R, key: [u8; 32]) -> Self {
        Self {
            inner: std::io::BufReader::with_capacity(64 * 1024, inner),
            key,
            seq: 0,
            sealed_buf: Vec::new(),
            plain_buf: Vec::new(),
        }
    }

    /// Reads, authenticates, decrypts, and deserializes a message frame capped at `max_plaintext_bytes`.
    pub fn recv<T: DeserializeOwned>(&mut self, max_plaintext_bytes: usize) -> io::Result<T> {
        self.recv_into(max_plaintext_bytes)?;
        serde_json::from_slice(&self.plain_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    /// Reads, authenticates, and decrypts raw plaintext bytes capped at `max_plaintext_bytes`.
    pub fn recv_bytes(&mut self, max_plaintext_bytes: usize) -> io::Result<Vec<u8>> {
        self.recv_into(max_plaintext_bytes)?;
        Ok(self.plain_buf.clone())
    }

    fn recv_into(&mut self, max_plaintext_bytes: usize) -> io::Result<()> {
        let mut len_buf = [0u8; 4];
        self.inner.read_exact(&mut len_buf)?;
        let len = u32::from_be_bytes(len_buf) as usize;
        if len < 16 || len > max_plaintext_bytes.saturating_add(16) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("encrypted frame length out of bounds: {len}"),
            ));
        }
        if self.seq == u64::MAX {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "session nonce space exhausted",
            ));
        }
        let seq = self.seq;
        self.seq += 1;
        self.sealed_buf.resize(len, 0);
        self.inner.read_exact(&mut self.sealed_buf)?;
        let nonce = seq_nonce(seq);
        let aad = seq.to_be_bytes();
        if !chacha20_poly1305_open_into(
            &self.key,
            &nonce,
            &aad,
            &self.sealed_buf,
            &mut self.plain_buf,
        ) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "AEAD authentication failed (tampered or out-of-order frame)",
            ));
        }
        Ok(())
    }
}

/// Performs the client-side Noise-style static+ephemeral X25519 + ChaCha20-Poly1305 handshake.
///
/// Returns `(reader, writer, server_static_fingerprint)` where `server_static_fingerprint`
/// is a 16-hex-char SHA-256 digest of the server's persistent static public key (for TOFU pinning).
pub fn client_handshake<R: Read, W: Write>(
    mut read_stream: R,
    mut write_stream: W,
) -> io::Result<(SecureReader<R>, SecureWriter<W>, String)> {
    let mut priv_key = [0u8; 32];
    fill_random(&mut priv_key)?;
    let client_pub = x25519_public(priv_key);

    let mut hello = [0u8; 40];
    hello[..8].copy_from_slice(HANDSHAKE_MAGIC);
    hello[8..].copy_from_slice(&client_pub);
    write_stream.write_all(&hello)?;
    write_stream.flush()?;

    let mut srv_hello = [0u8; 72];
    read_stream.read_exact(&mut srv_hello)?;
    if &srv_hello[..8] != HANDSHAKE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid server security handshake magic",
        ));
    }
    let mut server_eph_pub = [0u8; 32];
    server_eph_pub.copy_from_slice(&srv_hello[8..40]);
    let mut server_static_pub = [0u8; 32];
    server_static_pub.copy_from_slice(&srv_hello[40..72]);

    let ee_shared = x25519(priv_key, server_eph_pub);
    let es_shared = x25519(priv_key, server_static_pub);
    let (c2s_key, s2c_key) = derive_session_keys_ik(
        &ee_shared,
        &es_shared,
        &client_pub,
        &server_eph_pub,
        &server_static_pub,
    )?;
    let mut reader = SecureReader::new(read_stream, s2c_key);
    let mut writer = SecureWriter::new(write_stream, c2s_key);

    // Key-confirmation exchange proves the server holds `server_identity.secret`.
    writer.send_bytes(b"AUTH_OK")?;
    let ack = reader.recv_bytes(64)?;
    if ack.as_slice() != b"AUTH_OK" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "server key-confirmation failed",
        ));
    }

    Ok((reader, writer, pubkey_fingerprint(&server_static_pub)))
}

/// Performs the server-side Noise-style static+ephemeral X25519 + ChaCha20-Poly1305 handshake.
pub fn server_handshake<R: Read, W: Write>(
    mut read_stream: R,
    mut write_stream: W,
    server_identity: &ServerIdentityKey,
) -> io::Result<(SecureReader<R>, SecureWriter<W>)> {
    let mut cli_hello = [0u8; 40];
    read_stream.read_exact(&mut cli_hello)?;
    if &cli_hello[..8] != HANDSHAKE_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid client security handshake magic",
        ));
    }
    let mut client_pub = [0u8; 32];
    client_pub.copy_from_slice(&cli_hello[8..]);

    let mut eph_priv = [0u8; 32];
    fill_random(&mut eph_priv)?;
    let server_eph_pub = x25519_public(eph_priv);

    let mut srv_hello = [0u8; 72];
    srv_hello[..8].copy_from_slice(HANDSHAKE_MAGIC);
    srv_hello[8..40].copy_from_slice(&server_eph_pub);
    srv_hello[40..72].copy_from_slice(&server_identity.public);
    write_stream.write_all(&srv_hello)?;
    write_stream.flush()?;

    let ee_shared = x25519(eph_priv, client_pub);
    let es_shared = x25519(server_identity.secret, client_pub);
    let (c2s_key, s2c_key) = derive_session_keys_ik(
        &ee_shared,
        &es_shared,
        &client_pub,
        &server_eph_pub,
        &server_identity.public,
    )?;
    let mut reader = SecureReader::new(read_stream, c2s_key);
    let mut writer = SecureWriter::new(write_stream, s2c_key);

    let ack = reader.recv_bytes(64)?;
    if ack.as_slice() != b"AUTH_OK" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "client key-confirmation failed",
        ));
    }
    writer.send_bytes(b"AUTH_OK")?;

    Ok((reader, writer))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn frame_round_trip() {
        let messages = [
            ClientMessage::PlaceSelected { x: 3, y: 22, z: -5 },
            ClientMessage::BattleAction {
                action: BattleCommand::ThrowCaptureOrb,
            },
            ClientMessage::SelectHotbar { slot: 5 },
            ClientMessage::InventorySwapOrMerge { from: 9, to: 0 },
            ClientMessage::InventoryMoveOne { from: 0, to: 10 },
            ClientMessage::CraftRecipe {
                recipe_id: "aetherwork:craft_aether_orb".into(),
            },
            ClientMessage::CraftFromGrid,
            ClientMessage::ClearCraftGrid,
            ClientMessage::LoadRecipeToGrid {
                recipe_id: "aetherwork:craft_workbench".into(),
            },
            ClientMessage::SetCharacterProfile {
                profile: PlayerCharacterProfile::default(),
                grant_class_kit: true,
            },
            ClientMessage::DebugCommand {
                cmd: DebugCommand::SetWeather(Weather::Thunderstorm),
            },
            ClientMessage::DebugCommand {
                cmd: DebugCommand::TeleportSpawn,
            },
            ClientMessage::DebugCommand {
                cmd: DebugCommand::TeleportTo {
                    x: -120,
                    y: Some(88),
                    z: 240,
                    label: "Crystal Camp".into(),
                },
            },
        ];
        for msg in messages {
            let mut buf = Vec::new();
            write_frame(&mut buf, &msg).unwrap();
            let mut cursor = Cursor::new(buf);
            let decoded: ClientMessage = read_frame(&mut cursor).unwrap();
            match (&msg, &decoded) {
                (
                    ClientMessage::PlaceSelected { x, y, z },
                    ClientMessage::PlaceSelected {
                        x: dx,
                        y: dy,
                        z: dz,
                    },
                ) => assert_eq!((x, y, z), (dx, dy, dz)),
                (
                    ClientMessage::BattleAction { action: a },
                    ClientMessage::BattleAction { action: b },
                ) => assert_eq!(a, b),
                (
                    ClientMessage::SelectHotbar { slot: a },
                    ClientMessage::SelectHotbar { slot: b },
                ) => assert_eq!(a, b),
                (
                    ClientMessage::InventorySwapOrMerge { from: f1, to: t1 },
                    ClientMessage::InventorySwapOrMerge { from: f2, to: t2 },
                ) => assert_eq!((f1, t1), (f2, t2)),
                (
                    ClientMessage::InventoryMoveOne { from: f1, to: t1 },
                    ClientMessage::InventoryMoveOne { from: f2, to: t2 },
                ) => assert_eq!((f1, t1), (f2, t2)),
                (
                    ClientMessage::CraftRecipe { recipe_id: r1 },
                    ClientMessage::CraftRecipe { recipe_id: r2 },
                ) => assert_eq!(r1, r2),
                (ClientMessage::CraftFromGrid, ClientMessage::CraftFromGrid) => {}
                (ClientMessage::ClearCraftGrid, ClientMessage::ClearCraftGrid) => {}
                (
                    ClientMessage::LoadRecipeToGrid { recipe_id: r1 },
                    ClientMessage::LoadRecipeToGrid { recipe_id: r2 },
                ) => assert_eq!(r1, r2),
                (
                    ClientMessage::SetCharacterProfile {
                        profile: p1,
                        grant_class_kit: g1,
                    },
                    ClientMessage::SetCharacterProfile {
                        profile: p2,
                        grant_class_kit: g2,
                    },
                ) => {
                    assert_eq!(p1, p2);
                    assert_eq!(g1, g2);
                }
                (
                    ClientMessage::DebugCommand { cmd: c1 },
                    ClientMessage::DebugCommand { cmd: c2 },
                ) => assert_eq!(c1, c2),
                _ => panic!("unexpected variant"),
            }
        }
    }

    #[test]
    fn welcome_world_ceiling_and_legacy_default() {
        let msg = ServerMessage::Welcome {
            player_id: 7,
            world_seed: 99_999,
            world_ceiling: 10_000,
            tick: 42,
            spawn_pos: [0.5, 267.0, 0.5],
            loaded_packs: vec![("aetherwork_base".into(), "0.5.15".into())],
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &msg).unwrap();
        let mut cursor = Cursor::new(buf);
        let decoded: ServerMessage = read_frame(&mut cursor).unwrap();
        match decoded {
            ServerMessage::Welcome {
                player_id,
                world_seed,
                world_ceiling,
                tick,
                loaded_packs,
                ..
            } => {
                assert_eq!(player_id, 7);
                assert_eq!(world_seed, 99_999);
                assert_eq!(world_ceiling, 10_000);
                assert_eq!(tick, 42);
                assert_eq!(
                    loaded_packs,
                    vec![("aetherwork_base".into(), "0.5.15".into())]
                );
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let pose_msg = ServerMessage::SetPlayerPose {
            pos: [12.5, 270.0, -8.5],
            yaw: 1.5,
            pitch: -0.25,
            notice: Some("Restored position".into()),
        };
        let mut pose_buf = Vec::new();
        write_frame(&mut pose_buf, &pose_msg).unwrap();
        let mut pose_cursor = Cursor::new(pose_buf);
        let decoded_pose: ServerMessage = read_frame(&mut pose_cursor).unwrap();
        match decoded_pose {
            ServerMessage::SetPlayerPose {
                pos,
                yaw,
                pitch,
                notice,
            } => {
                assert_eq!(pos, [12.5, 270.0, -8.5]);
                assert!((yaw - 1.5).abs() < 1e-6);
                assert!((pitch + 0.25).abs() < 1e-6);
                assert_eq!(notice.as_deref(), Some("Restored position"));
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let legacy_json = r#"{"Welcome":{"player_id":1,"world_seed":42026,"tick":0,"spawn_pos":[0.5,267.0,0.5]}}"#;
        let legacy: ServerMessage = serde_json::from_str(legacy_json).unwrap();
        match legacy {
            ServerMessage::Welcome {
                world_ceiling,
                loaded_packs,
                ..
            } => {
                assert_eq!(world_ceiling, engine_core::DEFAULT_WORLD_CEILING);
                assert!(loaded_packs.is_empty());
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let legacy_hello = r#"{"Hello":{"player_name":"Legacy"}}"#;
        let decoded_hello: ClientMessage = serde_json::from_str(legacy_hello).unwrap();
        match decoded_hello {
            ClientMessage::Hello {
                player_name,
                loaded_packs,
                ..
            } => {
                assert_eq!(player_name, "Legacy");
                assert!(loaded_packs.is_empty());
            }
            other => panic!("unexpected variant: {other:?}"),
        }
    }

    #[test]
    fn secure_handshake_and_encrypted_channel_round_trip() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let srv_handle = std::thread::spawn(move || {
            let (read_s, _) = listener.accept().unwrap();
            let write_s = read_s.try_clone().unwrap();
            let srv_id = ServerIdentityKey::generate().unwrap();
            let (mut r, mut w) = server_handshake(read_s, write_s, &srv_id).unwrap();
            let msg: ClientMessage = r.recv(MAX_CLIENT_FRAME_BYTES).unwrap();
            match msg {
                ClientMessage::Hello {
                    player_name,
                    auth_token,
                    password,
                    loaded_packs,
                } => {
                    assert_eq!(player_name, "Alice");
                    assert_eq!(auth_token.as_deref(), Some("tok123"));
                    assert!(password.is_none());
                    assert_eq!(loaded_packs, vec![("example_mod".into(), "1.2.3".into())]);
                }
                other => panic!("unexpected {other:?}"),
            }
            w.send(&ServerMessage::Notification {
                message: "Encrypted OK".into(),
            })
            .unwrap();
        });

        let read_c = std::net::TcpStream::connect(addr).unwrap();
        let write_c = read_c.try_clone().unwrap();
        let (mut cr, mut cw, fp) = client_handshake(read_c, write_c).unwrap();
        assert_eq!(fp.len(), 16);
        cw.send(&ClientMessage::Hello {
            player_name: sanitize_player_name("  Alice\n\x07 "),
            auth_token: Some("tok123".into()),
            password: None,
            loaded_packs: vec![("example_mod".into(), "1.2.3".into())],
        })
        .unwrap();
        let reply: ServerMessage = cr.recv(MAX_FRAME_BYTES).unwrap();
        match reply {
            ServerMessage::Notification { message } => assert_eq!(message, "Encrypted OK"),
            other => panic!("unexpected {other:?}"),
        }
        srv_handle.join().unwrap();
    }

    #[test]
    fn phase_3c_blocks_updated_and_delta_snapshot_roundtrip() {
        let batch = ServerMessage::BlocksUpdated {
            updates: vec![(1, 20, 3, 5), (2, 20, 3, 0)],
        };
        let mut buf = Vec::new();
        write_frame(&mut buf, &batch).unwrap();
        let decoded: ServerMessage = read_frame(&mut Cursor::new(buf)).unwrap();
        match decoded {
            ServerMessage::BlocksUpdated { updates } => {
                assert_eq!(updates, vec![(1, 20, 3, 5), (2, 20, 3, 0)]);
            }
            other => panic!("unexpected {other:?}"),
        }

        let slim = ServerMessage::WorldTickSnapshot {
            tick: 42,
            season: Season::Summer,
            year: 1,
            weather: Weather::Clear,
            weather_ticks_remaining: 100,
            snow_accumulation: 0.0,
            time_of_day_ticks: 6000,
            time_paused: false,
            active_disasters: Vec::new(),
            players: Vec::new(),
            wild_kin: Vec::new(),
            partner_kin: Vec::new(),
            dropped_items: Vec::new(),
            electrical_supplied_w: 0.0,
            electrical_demand_w: 0.0,
            battery_stored_wh: 0.0,
            static_world: None,
            factory_state: None,
        };
        let slim_json = serde_json::to_string(&slim).unwrap();
        assert!(!slim_json.contains("static_world"));
        assert!(!slim_json.contains("factory_state"));
        let slim_back: ServerMessage = serde_json::from_str(&slim_json).unwrap();
        match slim_back {
            ServerMessage::WorldTickSnapshot {
                static_world,
                factory_state,
                ..
            } => {
                assert!(static_world.is_none());
                assert!(factory_state.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }

        let full = ServerMessage::WorldTickSnapshot {
            tick: 43,
            season: Season::Summer,
            year: 1,
            weather: Weather::Clear,
            weather_ticks_remaining: 99,
            snow_accumulation: 0.0,
            time_of_day_ticks: 6001,
            time_paused: false,
            active_disasters: Vec::new(),
            players: Vec::new(),
            wild_kin: Vec::new(),
            partner_kin: Vec::new(),
            dropped_items: Vec::new(),
            electrical_supplied_w: 10.0,
            electrical_demand_w: 5.0,
            battery_stored_wh: 20.0,
            static_world: Some(WorldStaticStateDelta {
                force_fields: Vec::new(),
                crop_plots: Vec::new(),
                active_kin_augments: Vec::new(),
                lightning_rod_positions: vec![BlockPos { x: 1, y: 2, z: 3 }],
                chests: Vec::new(),
                healing_crystals: Vec::new(),
                block_facings: vec![(BlockPos { x: 1, y: 2, z: 3 }, 2)],
                crucible_spouts: Vec::new(),
                forge_anvils: Vec::new(),
            }),
            factory_state: Some(WorldFactoryStateDelta {
                boilers: Vec::new(),
                dynamos: Vec::new(),
                kinetic_summary: KineticGridSummary::default(),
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
                casting_stations: Vec::new(),
                distillation_stills: Vec::new(),
                kinetic_chutes: Vec::new(),
                kinetic_funnels: Vec::new(),
                kinetic_machines: Vec::new(),
                windmills: Vec::new(),
                water_wheels: Vec::new(),
                world_furnaces: Vec::new(),
            }),
        };
        let full_json = serde_json::to_string(&full).unwrap();
        assert!(full_json.contains("static_world"));
        assert!(full_json.contains("factory_state"));
        assert!(full_json.len() > slim_json.len());
        let full_back: ServerMessage = serde_json::from_str(&full_json).unwrap();
        match full_back {
            ServerMessage::WorldTickSnapshot {
                static_world,
                factory_state,
                ..
            } => {
                assert_eq!(static_world.unwrap().lightning_rod_positions.len(), 1);
                assert!(factory_state.is_some());
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}
