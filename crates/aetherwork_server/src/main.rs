//! Dedicated multiplayer server binary for the Aetherwork voxel/simulation engine.
//!
//! # Role & Architecture
//! This binary is the authoritative host for Aetherwork worlds. It owns a single
//! [`SimulationEngine`] on the main thread and drives it at a fixed **20 TPS**
//! (`50 ms` per tick), while offloading blocking I/O and CPU-heavy tasks to
//! dedicated background threads:
//! - **Networking (`aetherwork-accept`, `aetherwork-net-in-*`, `aetherwork-net-out-*`)**:
//!   Accepts TCP connections (`TcpListener`), establishes `AETHSEC2`-encrypted sessions
//!   (via `server_handshake`), and runs per-client reader/writer threads exchanging
//!   length-prefixed frames over `mpsc` channels (`NetEvent` inbound, `ServerMessage`
//!   outbound). Uses `ServerSnapshotTracker` to delta-hash and pre-serialize broadcast
//!   snapshots plus batched `ServerMessage::BlocksUpdated` diffs.
//! - **Run-ahead worldgen (`aetherwork-worldgen-*`)**: A `Condvar`-backed worker
//!   pool (`RunAheadWorldGen`) that generates missing [`VoxelChunk`]s and
//!   pre-encodes their RLE representations ahead of moving players using a
//!   4-tier priority queue, while evicting and archiving idle chunks outside player radii.
//! - **Background autosave (`aetherwork-autosave`)**: Periodically snapshots
//!   world state and RLE chunks every 1,200 ticks (60 seconds) and on client
//!   disconnect, writing atomically via [`SaveSnapshot::save_atomic`] without
//!   stalling the 20 TPS loop.
//!
//! # Key Invariants
//! - **Configuration precedence**: Explicit CLI flags override JSON settings
//!   (`--settings` or auto-loaded `./settings.json`), which in turn override
//!   built-in defaults. When loading an existing `--save`, the save's stored
//!   `world_seed` and `world_ceiling` always take precedence.
//! - **Chunk streaming & RLE cache**: `rle_cache` stores `Arc<Vec<(u16, u16)>>`
//!   RLE payloads keyed by `(cx, cz)`. Any chunk mutation (player block edit,
//!   water flow, seasonal update, or debug command) **must** invalidate the
//!   corresponding `rle_cache` entry so clients never receive stale chunk data.
//! - **Coordinate spaces**: Player positions are world-space `[f32; 3]` (`[x, y, z]`),
//!   mapped to 2D chunk coordinates `(cx, cz)` via [`world_to_chunk_coord`].

use aetherwork_net::crypto::{constant_time_eq, sha256};
use aetherwork_net::{
    sanitize_player_name, server_handshake, ClientMessage, ServerIdentityKey, ServerMessage,
    WorldFactoryStateDelta, WorldStaticStateDelta, DEFAULT_SERVER_ADDR, MAX_CLIENT_FRAME_BYTES,
};
use content_loader::{load_pack_concurrent, load_packs_from_dir, BiomeDefPack};
use engine_core::{
    clamp_world_ceiling, format_world_ceiling, generate_chunk_with_biomes_and_ceiling,
    parse_world_ceiling_str, parse_world_seed_str, world_to_chunk_coord, EncounterOutcome,
    RemotePlayerState, SimulationEngine, TickConfig, VoxelChunk, WeatherSettings, CHUNK_SIZE_Y,
    DEFAULT_WORLD_CEILING, DEFAULT_WORLD_SEED,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet};
use std::env;
use std::fs;
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use world_save::SaveSnapshot;

/// Maximum number of predictive chunk generation tasks kept queued at once.
const MAX_PREDICTIVE_QUEUE: usize = 128;
/// Per-client cap on `ChunkData` messages flushed during a single 50 ms tick.
const MAX_STREAM_CHUNKS_PER_TICK_PER_CLIENT: usize = 24;
/// Number of nearby chunks burst-sent immediately when a client connects or teleports.
const INITIAL_CONNECT_BURST: usize = 24;
/// Default number of chunks pre-generated in a spiral around `(0, 0)` at startup.
const DEFAULT_PREGEN_CHUNKS: usize = 256;
/// Settings filename auto-loaded from the working directory when `--settings` is omitted.
const DEFAULT_SETTINGS_FILENAME: &str = "settings.json";
/// Maximum simultaneous connected clients accepted by the server.
const MAX_CONCURRENT_CLIENTS: usize = 64;
/// Maximum simultaneous unauthenticated handshakes allowed in-flight (slowloris defense).
const MAX_HANDSHAKES_IN_FLIGHT: usize = 16;
/// Maximum simultaneous connections permitted from a single remote IP address.
const MAX_CONNS_PER_IP: usize = 4;
/// Maximum inbound control messages accepted per client per second before rate-limiting drops excess.
const MAX_CLIENT_MSGS_PER_SEC: u32 = 120;
/// Maximum chunk coordinates a client may request in a single `RequestChunks` frame.
const MAX_REQUESTED_CHUNKS_PER_MSG: usize = 64;
/// Maximum per-update Survival movement step in blocks before snapping back (anti-teleport/speedhack).
const MAX_SURVIVAL_MOVE_STEP: f32 = 18.0;
/// Maximum squared block reach distance for `BreakOrHarvestBlock` and `PlaceSelected`.
const MAX_BLOCK_REACH_SQ: f32 = 12.0 * 12.0;
/// Maximum squared entity reach distance for `AttackWildKin` and `StartEncounter`.
const MAX_KIN_REACH_SQ: f32 = 18.0 * 18.0;

/// JSON helper allowing `seed` in `settings.json` to be either an integer or a string
/// (e.g., `"random"` or a numeric string).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
enum SeedOrString {
    /// Numeric 64-bit world seed.
    Int(u64),
    /// String seed expression parsed via [`parse_world_seed_str`].
    Str(String),
}

/// JSON helper allowing `world_ceiling` in `settings.json` to be either a raw integer
/// or a shorthand string (e.g., `"flat"`, `"2k"`, `"10k"`).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
enum CeilingOrString {
    /// Numeric world height ceiling in blocks.
    Int(u32),
    /// String ceiling expression parsed via [`parse_world_ceiling_str`].
    Str(String),
}

/// Nested `"weather"` object schema within [`ServerSettingsFile`].
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct ServerWeatherSettingsFile {
    /// Minimum duration (in seconds) of a weather pattern before it can change.
    min_duration_secs: Option<u32>,
    /// Maximum duration (in seconds) of a weather pattern.
    max_duration_secs: Option<u32>,
    /// Multiplier for how frequently weather transitions occur (`0.0` = static).
    change_frequency: Option<f32>,
    /// Multiplier for natural disaster probability (`0.0` = disabled).
    disaster_frequency: Option<f32>,
    /// Minimum cooldown (in seconds) between natural disasters.
    disaster_cooldown_secs: Option<u32>,
}

/// Deserializable representation of `settings.json` for server configuration.
///
/// Supports both a nested `weather` object and legacy/flat `weather_*` top-level keys.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(default)]
struct ServerSettingsFile {
    /// TCP socket address to bind (e.g. `"0.0.0.0:27420"`).
    bind: Option<String>,
    /// Path to a single content pack directory (if omitted, all packs in `./packs` load).
    pack: Option<PathBuf>,
    /// Path to the world save JSON file for load-on-start and periodic autosaves.
    save: Option<PathBuf>,
    /// World seed for newly created worlds.
    seed: Option<SeedOrString>,
    /// Maximum buildable/terrain height ceiling.
    world_ceiling: Option<CeilingOrString>,
    /// Initial chunk radius streamed around spawn/players (clamped to `1..=64`).
    chunk_radius: Option<i32>,
    /// Number of spiral chunks to pre-generate synchronously on startup (`0..=4096`).
    pregen_chunks: Option<usize>,
    /// Number of background worldgen worker threads (`0` = auto core-aware count).
    worldgen_workers: Option<usize>,
    /// Whether remote clients are permitted to invoke `DebugCommand`s (default `false`).
    allow_debug_commands: Option<bool>,
    /// Optional server join password required from all connecting clients.
    password: Option<String>,
    /// Nested weather configuration block.
    weather: Option<ServerWeatherSettingsFile>,
    /// Top-level fallback for `weather.min_duration_secs`.
    weather_min_duration_secs: Option<u32>,
    /// Top-level fallback for `weather.max_duration_secs`.
    weather_max_duration_secs: Option<u32>,
    /// Top-level fallback for `weather.change_frequency`.
    weather_change_frequency: Option<f32>,
    /// Top-level fallback for `weather.disaster_frequency`.
    disaster_frequency: Option<f32>,
    /// Top-level fallback for `weather.disaster_cooldown_secs`.
    disaster_cooldown_secs: Option<u32>,
}

/// Resolved server startup configuration combining CLI flags and optional JSON settings.
///
/// Tracks `*_explicit` flags so [`resolve_args_with_settings`] knows which fields were
/// explicitly supplied on the command line and must not be overwritten by `settings.json`.
struct ServerArgs {
    /// Explicit `--settings` / `--config` path, if provided.
    settings_path: Option<PathBuf>,
    /// TCP address to listen on.
    bind_addr: String,
    /// `true` if `--bind` was passed on the CLI.
    bind_explicit: bool,
    /// Optional single content pack directory (`--pack`).
    pack_dir: Option<PathBuf>,
    /// Optional world save file path (`--save`).
    save_path: Option<PathBuf>,
    /// World generation seed.
    seed: u64,
    /// `true` if `--seed` (or settings `seed`) was explicitly set.
    seed_explicit: bool,
    /// World height ceiling in blocks.
    world_ceiling: u32,
    /// `true` if `--world-ceiling` (or settings `world_ceiling`) was explicitly set.
    ceiling_explicit: bool,
    /// Base chunk streaming radius around players (`1..=64`).
    chunk_radius: i32,
    /// `true` if `--radius` was passed on the CLI.
    radius_explicit: bool,
    /// Number of chunks to pre-generate around `(0, 0)` on startup (`0..=4096`).
    pregen_chunks: usize,
    /// `true` if `--pregen-chunks` / `--prime-chunks` was passed on the CLI.
    pregen_explicit: bool,
    /// Optional explicit worker thread count for [`RunAheadWorldGen`].
    worldgen_workers: Option<usize>,
    /// `true` if `--workers` / `--worldgen-workers` was passed on the CLI.
    workers_explicit: bool,
    /// Sanitized weather and disaster simulation parameters.
    weather_settings: WeatherSettings,
    /// `true` if any weather option was overridden via CLI or settings file.
    weather_overridden: bool,
    /// Raw CLI override for `min_duration_secs`, retained for precedence merging.
    cli_weather_min_secs: Option<u32>,
    /// Raw CLI override for `max_duration_secs`, retained for precedence merging.
    cli_weather_max_secs: Option<u32>,
    /// Raw CLI override for `change_frequency`, retained for precedence merging.
    cli_weather_frequency: Option<f32>,
    /// Raw CLI override for `disaster_frequency`, retained for precedence merging.
    cli_disaster_frequency: Option<f32>,
    /// Raw CLI override for `disaster_cooldown_secs`, retained for precedence merging.
    cli_disaster_cooldown_secs: Option<u32>,
    /// Whether remote clients are allowed to execute `DebugCommand`s (`--allow-debug`, default `false`).
    allow_debug_commands: bool,
    /// `true` if `--allow-debug` or `--no-debug` was passed on the CLI.
    allow_debug_explicit: bool,
    /// Optional server join password (`--password <pw>`).
    server_password: Option<String>,
    /// `true` if `--password` was passed on the CLI.
    password_explicit: bool,
    /// `true` if `-h` or `--help` was requested.
    show_help: bool,
}

/// Parses command-line arguments (excluding `argv[0]`) into [`ServerArgs`].
///
/// Supports both `--flag value` and `--flag=value` forms. Unknown flags are ignored,
/// and invalid numeric/seed values log a warning to stderr and fall back to defaults.
fn parse_args_from<I>(args: I) -> ServerArgs
where
    I: IntoIterator<Item = String>,
{
    let mut settings_path: Option<PathBuf> = None;
    let mut bind_addr = DEFAULT_SERVER_ADDR.to_string();
    let mut bind_explicit = false;
    let mut pack_dir: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut seed: u64 = DEFAULT_WORLD_SEED;
    let mut seed_explicit = false;
    let mut world_ceiling: u32 = DEFAULT_WORLD_CEILING;
    let mut ceiling_explicit = false;
    let mut chunk_radius: i32 = 3;
    let mut radius_explicit = false;
    let mut pregen_chunks: usize = DEFAULT_PREGEN_CHUNKS;
    let mut pregen_explicit = false;
    let mut worldgen_workers: Option<usize> = None;
    let mut workers_explicit = false;
    let mut cli_weather_min_secs: Option<u32> = None;
    let mut cli_weather_max_secs: Option<u32> = None;
    let mut cli_weather_frequency: Option<f32> = None;
    let mut cli_disaster_frequency: Option<f32> = None;
    let mut cli_disaster_cooldown_secs: Option<u32> = None;
    let mut allow_debug_commands = false;
    let mut allow_debug_explicit = false;
    let mut server_password: Option<String> = None;
    let mut password_explicit = false;
    let mut show_help = false;

    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v.to_string())),
            None => (arg.as_str(), None),
        };
        let mut take_val = || inline_val.clone().or_else(|| args.next());
        match flag {
            "-h" | "--help" => {
                show_help = true;
            }
            "--settings" | "--config" => {
                if let Some(val) = take_val() {
                    settings_path = Some(PathBuf::from(val));
                }
            }
            "--bind" => {
                if let Some(val) = take_val() {
                    bind_addr = val;
                    bind_explicit = true;
                }
            }
            "--pack" => {
                if let Some(val) = take_val() {
                    pack_dir = Some(PathBuf::from(val));
                }
            }
            "--save" => {
                if let Some(val) = take_val() {
                    save_path = Some(PathBuf::from(val));
                }
            }
            "--seed" => {
                if let Some(val) = take_val() {
                    if let Some(parsed) = parse_world_seed_str(&val) {
                        seed = parsed;
                        seed_explicit = true;
                    } else {
                        eprintln!("Invalid --seed '{val}', keeping default {DEFAULT_WORLD_SEED}");
                    }
                }
            }
            "--world-ceiling" | "--ceiling" => {
                if let Some(val) = take_val() {
                    if let Some(parsed) = parse_world_ceiling_str(&val) {
                        world_ceiling = parsed;
                        ceiling_explicit = true;
                    } else {
                        eprintln!(
                            "Invalid {flag} '{val}' (expected flat|0..10000|2k|10k), keeping default {DEFAULT_WORLD_CEILING}"
                        );
                    }
                }
            }
            "--radius" => {
                if let Some(val) = take_val() {
                    if let Ok(r) = val.parse::<i32>() {
                        chunk_radius = r.clamp(1, 64);
                        radius_explicit = true;
                    }
                }
            }
            "--pregen-chunks" | "--prime-chunks" => {
                if let Some(val) = take_val() {
                    if let Ok(n) = val.parse::<usize>() {
                        pregen_chunks = n.min(4096);
                        pregen_explicit = true;
                    } else {
                        eprintln!(
                            "Invalid {flag} '{val}', keeping default {DEFAULT_PREGEN_CHUNKS}"
                        );
                    }
                }
            }
            "--workers" | "--worldgen-workers" => {
                if let Some(val) = take_val() {
                    if let Ok(n) = val.parse::<usize>() {
                        worldgen_workers = if n == 0 { None } else { Some(n.clamp(1, 32)) };
                        workers_explicit = true;
                    } else {
                        eprintln!("Invalid {flag} '{val}', keeping auto core-aware worker count");
                    }
                }
            }
            "--allow-debug" => {
                allow_debug_commands = true;
                allow_debug_explicit = true;
            }
            "--no-debug" => {
                allow_debug_commands = false;
                allow_debug_explicit = true;
            }
            "--password" => {
                if let Some(val) = take_val() {
                    if !val.is_empty() {
                        server_password = Some(val);
                        password_explicit = true;
                    }
                }
            }
            "--weather-frequency" => {
                if let Some(val) = take_val() {
                    if let Ok(f) = val.parse::<f32>() {
                        cli_weather_frequency = Some(f);
                    } else {
                        eprintln!("Invalid --weather-frequency '{val}', ignoring");
                    }
                }
            }
            "--weather-min-secs" => {
                if let Some(val) = take_val() {
                    if let Ok(s) = val.parse::<u32>() {
                        cli_weather_min_secs = Some(s);
                    } else {
                        eprintln!("Invalid --weather-min-secs '{val}', ignoring");
                    }
                }
            }
            "--weather-max-secs" => {
                if let Some(val) = take_val() {
                    if let Ok(s) = val.parse::<u32>() {
                        cli_weather_max_secs = Some(s);
                    } else {
                        eprintln!("Invalid --weather-max-secs '{val}', ignoring");
                    }
                }
            }
            "--disaster-frequency" => {
                if let Some(val) = take_val() {
                    if let Ok(f) = val.parse::<f32>() {
                        cli_disaster_frequency = Some(f);
                    } else {
                        eprintln!("Invalid --disaster-frequency '{val}', ignoring");
                    }
                }
            }
            "--disaster-cooldown-secs" => {
                if let Some(val) = take_val() {
                    if let Ok(s) = val.parse::<u32>() {
                        cli_disaster_cooldown_secs = Some(s);
                    } else {
                        eprintln!("Invalid --disaster-cooldown-secs '{val}', ignoring");
                    }
                }
            }
            _ => {}
        }
    }

    let mut weather_settings = WeatherSettings::default();
    let weather_overridden = cli_weather_min_secs.is_some()
        || cli_weather_max_secs.is_some()
        || cli_weather_frequency.is_some()
        || cli_disaster_frequency.is_some()
        || cli_disaster_cooldown_secs.is_some();
    if let Some(v) = cli_weather_min_secs {
        weather_settings.min_duration_secs = v;
    }
    if let Some(v) = cli_weather_max_secs {
        weather_settings.max_duration_secs = v;
    }
    if let Some(v) = cli_weather_frequency {
        weather_settings.change_frequency = v;
    }
    if let Some(v) = cli_disaster_frequency {
        weather_settings.disaster_frequency = v;
    }
    if let Some(v) = cli_disaster_cooldown_secs {
        weather_settings.disaster_cooldown_secs = v;
    }
    weather_settings = weather_settings.sanitized();

    ServerArgs {
        settings_path,
        bind_addr,
        bind_explicit,
        pack_dir,
        save_path,
        seed,
        seed_explicit,
        world_ceiling,
        ceiling_explicit,
        chunk_radius,
        radius_explicit,
        pregen_chunks,
        pregen_explicit,
        worldgen_workers,
        workers_explicit,
        weather_settings,
        weather_overridden,
        cli_weather_min_secs,
        cli_weather_max_secs,
        cli_weather_frequency,
        cli_disaster_frequency,
        cli_disaster_cooldown_secs,
        allow_debug_commands,
        allow_debug_explicit,
        server_password,
        password_explicit,
        show_help,
    }
}

/// Reads and deserializes a JSON [`ServerSettingsFile`] from `path`.
fn load_settings_file(path: &Path) -> Result<ServerSettingsFile, Box<dyn std::error::Error>> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read settings file {}: {e}", path.display()))?;
    let parsed = serde_json::from_str::<ServerSettingsFile>(&raw)
        .map_err(|e| format!("failed to parse JSON settings {}: {e}", path.display()))?;
    Ok(parsed)
}

/// Merges CLI [`ServerArgs`] with a JSON settings file, if one is specified or auto-discovered.
///
/// Precedence is `CLI flag > settings.json > built-in default`. Returns the merged
/// configuration and the path of the settings file that was loaded (if any).
fn resolve_args_with_settings(
    mut args: ServerArgs,
    auto_settings_path: Option<&Path>,
) -> Result<(ServerArgs, Option<PathBuf>), Box<dyn std::error::Error>> {
    let chosen_path = if let Some(explicit) = &args.settings_path {
        Some(explicit.clone())
    } else if let Some(auto_p) = auto_settings_path {
        if auto_p.is_file() {
            Some(auto_p.to_path_buf())
        } else {
            None
        }
    } else {
        None
    };

    let Some(path) = chosen_path else {
        return Ok((args, None));
    };

    let file = load_settings_file(&path)?;

    if !args.bind_explicit {
        if let Some(b) = file.bind {
            if !b.trim().is_empty() {
                args.bind_addr = b;
            }
        }
    }
    if args.pack_dir.is_none() {
        args.pack_dir = file.pack;
    }
    if args.save_path.is_none() {
        args.save_path = file.save;
    }
    if !args.seed_explicit {
        if let Some(seed_val) = file.seed {
            let parsed = match seed_val {
                SeedOrString::Int(v) => Some(v),
                SeedOrString::Str(ref s) => parse_world_seed_str(s),
            };
            if let Some(v) = parsed {
                args.seed = v;
                args.seed_explicit = true;
            } else {
                return Err(format!("invalid 'seed' value in {}", path.display()).into());
            }
        }
    }
    if !args.ceiling_explicit {
        if let Some(ceil_val) = file.world_ceiling {
            let parsed = match ceil_val {
                CeilingOrString::Int(v) => Some(clamp_world_ceiling(v)),
                CeilingOrString::Str(ref s) => parse_world_ceiling_str(s),
            };
            if let Some(v) = parsed {
                args.world_ceiling = v;
                args.ceiling_explicit = true;
            } else {
                return Err(format!("invalid 'world_ceiling' value in {}", path.display()).into());
            }
        }
    }
    if !args.radius_explicit {
        if let Some(r) = file.chunk_radius {
            args.chunk_radius = r.clamp(1, 64);
        }
    }
    if !args.pregen_explicit {
        if let Some(n) = file.pregen_chunks {
            args.pregen_chunks = n.min(4096);
        }
    }
    if !args.workers_explicit {
        if let Some(n) = file.worldgen_workers {
            args.worldgen_workers = if n == 0 { None } else { Some(n.clamp(1, 32)) };
        }
    }
    if !args.allow_debug_explicit {
        if let Some(allow) = file.allow_debug_commands {
            args.allow_debug_commands = allow;
        }
    }
    if !args.password_explicit {
        if let Some(pw) = file.password {
            if !pw.is_empty() {
                args.server_password = Some(pw);
            }
        }
    }

    // Nested `weather` block takes precedence over flat top-level `weather_*` keys.
    let file_weather = file.weather.unwrap_or_default();
    let f_min = file_weather
        .min_duration_secs
        .or(file.weather_min_duration_secs);
    let f_max = file_weather
        .max_duration_secs
        .or(file.weather_max_duration_secs);
    let f_freq = file_weather
        .change_frequency
        .or(file.weather_change_frequency);
    let f_dis = file_weather.disaster_frequency.or(file.disaster_frequency);
    let f_cd = file_weather
        .disaster_cooldown_secs
        .or(file.disaster_cooldown_secs);

    let mut ws = args.weather_settings;
    if args.cli_weather_min_secs.is_none() {
        if let Some(v) = f_min {
            ws.min_duration_secs = v;
            args.weather_overridden = true;
        }
    }
    if args.cli_weather_max_secs.is_none() {
        if let Some(v) = f_max {
            ws.max_duration_secs = v;
            args.weather_overridden = true;
        }
    }
    if args.cli_weather_frequency.is_none() {
        if let Some(v) = f_freq {
            ws.change_frequency = v;
            args.weather_overridden = true;
        }
    }
    if args.cli_disaster_frequency.is_none() {
        if let Some(v) = f_dis {
            ws.disaster_frequency = v;
            args.weather_overridden = true;
        }
    }
    if args.cli_disaster_cooldown_secs.is_none() {
        if let Some(v) = f_cd {
            ws.disaster_cooldown_secs = v;
            args.weather_overridden = true;
        }
    }
    args.weather_settings = ws.sanitized();

    Ok((args, Some(path)))
}

/// Prints CLI usage and option descriptions to stdout.
fn print_server_help() {
    println!(
        "Aetherwork Dedicated Server\n\
         \n\
         Usage: aetherwork_server [OPTIONS]\n\
         \n\
         Options:\n\
           --settings <path>            Load world/server JSON settings (auto-loads ./settings.json if present)\n\
           --bind <addr>                Listen address (default: {DEFAULT_SERVER_ADDR})\n\
           --pack <dir>                 Content pack directory (default: all packs in ./packs)\n\
           --save <path>                World save JSON path (loads if exists, autosaves periodically)\n\
           --seed <seed|random>         World seed for new worlds (default: {DEFAULT_WORLD_SEED})\n\
           --world-ceiling <0..10k|flat> World height ceiling (default: 2k)\n\
           --radius <chunks>            Initial spawn chunk radius 1..64 (default: 3)\n\
           --pregen-chunks <n>          Number of spawn chunks to pre-generate on startup\n\
           --workers <n>                Background worldgen worker threads\n\
           --allow-debug                Enable client debug/creative commands\n\
           --no-debug                   Disable client debug/creative commands\n\
           --password <pw>              Require server password during client Hello\n\
           --weather-frequency <scale>  Weather change speed multiplier (1.0=default slow, 0.5=2x slower, 0=static)\n\
           --weather-min-secs <secs>    Min seconds per weather pattern (default: 180)\n\
           --weather-max-secs <secs>    Max seconds per weather pattern (default: 420)\n\
           --disaster-frequency <scale> Disaster probability multiplier (1.0=rare default, 0=disabled)\n\
           --disaster-cooldown-secs <s> Min seconds between natural disasters (default: 1200)\n\
           -h, --help                   Show this help message"
    );
}

/// Priority-ordered chunk generation job stored in [`PregenQueueState`]'s max-heap.
///
/// Field order is significant because [`Ord`] derives lexicographical comparison:
/// higher `priority_tier` wins first, then higher `neg_score` (i.e. lower raw distance
/// score), then higher `rev_seq` (FIFO tie-breaker for earlier enqueues).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PregenTask {
    /// Urgency tier: `3` = explicit client request / teleport, `2` = immediate spawn/near ring,
    /// `1` = velocity/look-ahead cone, `0` = outer background ring.
    priority_tier: u8,
    /// Negated distance/heuristic score so [`BinaryHeap`] pops the smallest raw score first.
    neg_score: i64,
    /// `u64::MAX - seq` so older tasks win ties in the max-heap.
    rev_seq: u64,
    /// Target chunk X coordinate.
    cx: i32,
    /// Target chunk Z coordinate.
    cz: i32,
}

/// Shared priority queue state for background chunk generation workers.
///
/// Tracks the highest active `priority_tier` per `(cx, cz)` in `queued` so duplicate
/// or superseded lower-tier entries in `heap` can be skipped lazily on pop without
/// needing an O(n) heap removal.
struct PregenQueueState {
    /// Max-heap of pending generation tasks (may contain stale superseded entries).
    heap: BinaryHeap<PregenTask>,
    /// Active highest-queued tier per chunk coordinate `(cx, cz)`.
    queued: HashMap<(i32, i32), u8>,
    /// Monotonic sequence counter for FIFO tie-breaking.
    next_seq: u64,
    /// Signals worker threads to exit when `true`.
    shutdown: bool,
}

impl PregenQueueState {
    /// Creates an empty priority queue.
    fn new() -> Self {
        Self {
            heap: BinaryHeap::new(),
            queued: HashMap::new(),
            next_seq: 0,
            shutdown: false,
        }
    }

    /// Enqueues `(cx, cz)` at `tier` and `score`, returning `true` if inserted/upgraded.
    ///
    /// If the chunk is already queued at an equal or higher tier, this is a no-op.
    /// Upgrading an existing chunk to a higher tier pushes a new heap entry; the older
    /// entry is discarded lazily by [`Self::pop_next`].
    fn enqueue(&mut self, cx: i32, cz: i32, tier: u8, score: i64) -> bool {
        if self.queued.get(&(cx, cz)).copied() >= Some(tier) {
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.queued.insert((cx, cz), tier);
        self.heap.push(PregenTask {
            priority_tier: tier,
            neg_score: -score,
            rev_seq: u64::MAX - seq,
            cx,
            cz,
        });
        true
    }

    /// Pops the highest-priority non-superseded task, skipping stale lower-tier duplicates.
    fn pop_next(&mut self) -> Option<PregenTask> {
        while let Some(task) = self.heap.pop() {
            let coord = (task.cx, task.cz);
            if let Some(&active_tier) = self.queued.get(&coord) {
                if task.priority_tier >= active_tier {
                    self.queued.remove(&coord);
                    return Some(task);
                }
            }
        }
        None
    }
}

/// Completed chunk produced by a [`RunAheadWorldGen`] worker, including its pre-encoded RLE payload.
struct GeneratedChunk {
    /// Chunk X coordinate.
    cx: i32,
    /// Chunk Z coordinate.
    cz: i32,
    /// Generated voxel chunk data.
    chunk: VoxelChunk,
    /// Pre-encoded `(block_id, run_length)` RLE payload ready for network streaming and autosave.
    rle: Arc<Vec<(u16, u16)>>,
}

/// Asynchronous worker pool that generates and RLE-encodes chunks ahead of player movement.
///
/// Dropping this struct sets `shutdown = true`, wakes all workers via `Condvar`, and joins
/// every worker thread cleanly.
struct RunAheadWorldGen {
    /// Shared priority queue and condition variable used to wake idle workers.
    state: Arc<(Mutex<PregenQueueState>, Condvar)>,
    /// Channel receiving completed chunks from worker threads.
    result_rx: Receiver<GeneratedChunk>,
    /// Join handles for spawned `aetherwork-worldgen-*` threads.
    workers: Vec<JoinHandle<()>>,
    /// Number of active worker threads.
    worker_count: usize,
}

/// Core-aware default worker count for worldgen: uses ~half of logical threads (avoiding
/// SMT oversubscription with the 20 TPS tick loop, networking, or a co-hosted client).
/// Admins on dedicated high-core hosts can override explicitly with `--workers <N>`.
fn recommended_worldgen_workers(cores: usize) -> usize {
    if cores <= 2 {
        1
    } else {
        (cores / 2).clamp(2, 8)
    }
}

impl RunAheadWorldGen {
    /// Spawns `thread_override` (or core-aware default) background worldgen workers.
    fn new(
        world_seed: u64,
        world_ceiling: u32,
        biomes: Vec<BiomeDefPack>,
        thread_override: Option<usize>,
    ) -> Self {
        let world_ceiling = clamp_world_ceiling(world_ceiling);
        let cores = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let worker_count = thread_override
            .map(|n| n.clamp(1, 32))
            .unwrap_or_else(|| recommended_worldgen_workers(cores));
        let biomes = Arc::new(biomes);
        let state = Arc::new((Mutex::new(PregenQueueState::new()), Condvar::new()));
        let (result_tx, result_rx) = mpsc::channel::<GeneratedChunk>();
        let mut workers = Vec::with_capacity(worker_count);

        for idx in 0..worker_count {
            let shared = Arc::clone(&state);
            let biomes_arc = Arc::clone(&biomes);
            let tx = result_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("aetherwork-worldgen-{idx}"))
                .spawn(move || loop {
                    let task = {
                        let (lock, cvar) = &*shared;
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        loop {
                            if guard.shutdown {
                                return;
                            }
                            if let Some(task) = guard.pop_next() {
                                break task;
                            }
                            guard = match cvar.wait(guard) {
                                Ok(g) => g,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                        }
                    };
                    let chunk = generate_chunk_with_biomes_and_ceiling(
                        world_seed,
                        world_ceiling,
                        task.cx,
                        task.cz,
                        &biomes_arc,
                    );
                    let rle = Arc::new(chunk.encode_rle());
                    if tx
                        .send(GeneratedChunk {
                            cx: task.cx,
                            cz: task.cz,
                            chunk,
                            rle,
                        })
                        .is_err()
                    {
                        return;
                    }
                })
                .expect("failed to spawn run-ahead worldgen worker");
            workers.push(handle);
        }

        Self {
            state,
            result_rx,
            workers,
            worker_count,
        }
    }

    /// Enqueues `(cx, cz)` for generation at `(tier, score)` and wakes one worker if added.
    fn enqueue(&self, cx: i32, cz: i32, tier: u8, score: i64) -> bool {
        let (lock, cvar) = &*self.state;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let inserted = guard.enqueue(cx, cz, tier, score);
        if inserted {
            cvar.notify_one();
        }
        inserted
    }

    /// Enqueues up to `headroom` items under a single mutex lock and wakes workers once.
    fn enqueue_batch(
        &self,
        candidates: &[((i32, i32), u8, i64)],
        in_flight_gen: &mut HashMap<(i32, i32), u8>,
    ) {
        if candidates.is_empty() {
            return;
        }
        let (lock, cvar) = &*self.state;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let headroom = MAX_PREDICTIVE_QUEUE.saturating_sub(guard.queued.len());
        let mut added_any = false;
        for &((cx, cz), tier, score) in candidates.iter().take(headroom) {
            if guard.enqueue(cx, cz, tier, score) {
                in_flight_gen.insert((cx, cz), tier + 1);
                added_any = true;
            }
        }
        if added_any {
            cvar.notify_all();
        }
    }

    /// Returns the number of distinct chunk coordinates currently waiting in the queue.
    fn pending_len(&self) -> usize {
        let (lock, _) = &*self.state;
        let guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.queued.len()
    }
}

impl Drop for RunAheadWorldGen {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.state;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.shutdown = true;
            cvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Global shutdown flag raised by `SIGINT` / `SIGTERM` (or Windows Ctrl+C) for clean exit + save.
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: i32) {
    SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe {
        let _ = signal(SIGINT, handle_shutdown_signal);
        let _ = signal(SIGTERM, handle_shutdown_signal);
    }
}

#[cfg(windows)]
fn install_signal_handlers() {
    extern "system" fn ctrl_handler(_ctrl_type: u32) -> i32 {
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
        1
    }
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(ctrl_handler), 1);
    }
}

#[cfg(not(any(unix, windows)))]
fn install_signal_handlers() {}

/// Unions chunk coordinates from water, seasonal, and `dirty_block_updates` sources so multi-block
/// machine edits, pipe ruptures, blasts, and volcanic bombs never drop out of server replication.
fn collect_dirty_chunk_coords(
    water_dirty: &BTreeSet<(i32, i32)>,
    seasonal_dirty: &BTreeSet<(i32, i32)>,
    block_deltas: &[(i32, i32, i32, u16)],
) -> BTreeSet<(i32, i32)> {
    let mut all = BTreeSet::new();
    all.extend(water_dirty.iter().copied());
    all.extend(seasonal_dirty.iter().copied());
    for &(wx, _, wz, _) in block_deltas {
        let (cx, cz, _, _) = world_to_chunk_coord(wx, wz);
        all.insert((cx, cz));
    }
    all
}

/// Syncs a respawned player's authoritative pose and spawn-area chunks back to their client.
#[allow(clippy::too_many_arguments)]
fn handle_player_respawn_sync(
    player_id: u64,
    engine: &mut SimulationEngine,
    clients: &mut HashMap<u64, ClientStreamState>,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    run_ahead: &RunAheadWorldGen,
    in_flight_gen: &mut HashMap<(i32, i32), u8>,
    chunk_radius: i32,
) {
    let (spawn_pos, yaw, pitch) = engine
        .players
        .get(&player_id)
        .map(|p| (p.pos, p.yaw, p.pitch))
        .unwrap_or_else(|| (engine.spawn_pos(), std::f32::consts::FRAC_PI_2, -0.15));
    if let Some(client) = clients.get_mut(&player_id) {
        queue_chunks_for_pose(
            client,
            engine,
            rle_cache,
            run_ahead,
            in_flight_gen,
            spawn_pos,
            yaw,
            chunk_radius,
        );
        client.try_send_msg(ServerMessage::SetPlayerPose {
            pos: spawn_pos,
            yaw,
            pitch,
            notice: Some("You were downed and returned to outpost spawn!".into()),
        });
    }
}

/// Restores an archived modified chunk immediately if present, otherwise enqueues generation.
fn ensure_or_enqueue_chunk(
    engine: &mut SimulationEngine,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    run_ahead: &RunAheadWorldGen,
    in_flight_gen: &mut HashMap<(i32, i32), u8>,
    coord: (i32, i32),
    tier: u8,
    score: i64,
) {
    if engine.chunks.contains_key(&coord) {
        return;
    }
    if let Some(archived_rle) = engine.archived_chunks.get(&coord).cloned() {
        engine.ensure_chunk(coord.0, coord.1);
        rle_cache.insert(coord, archived_rle);
        in_flight_gen.remove(&coord);
        return;
    }
    if in_flight_gen.get(&coord).copied().unwrap_or(0) < tier + 1
        && run_ahead.enqueue(coord.0, coord.1, tier, score)
    {
        in_flight_gen.insert(coord, tier + 1);
    }
}

/// Evicts loaded server chunks beyond `keep_radius` (Chebyshev) of all connected clients
/// (or spawn when empty), archiving modified chunks and dropping untouched ones.
fn evict_distant_server_chunks(
    engine: &mut SimulationEngine,
    clients: &HashMap<u64, ClientStreamState>,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    dirty_broadcasts: &mut BTreeSet<(i32, i32)>,
    keep_radius: i32,
) -> usize {
    let anchors: Vec<(i32, i32)> = if clients.is_empty() {
        let sp = engine.spawn_pos();
        let (cx, cz, _, _) = world_to_chunk_coord(sp[0].floor() as i32, sp[2].floor() as i32);
        vec![(cx, cz)]
    } else {
        clients
            .values()
            .map(|c| {
                let (cx, cz, _, _) = world_to_chunk_coord(
                    c.last_pos[0].floor() as i32,
                    c.last_pos[2].floor() as i32,
                );
                (cx, cz)
            })
            .collect()
    };
    let distant: Vec<(i32, i32)> = engine
        .chunks
        .keys()
        .copied()
        .filter(|&(cx, cz)| {
            !anchors
                .iter()
                .any(|&(acx, acz)| (cx - acx).abs().max((cz - acz).abs()) <= keep_radius)
        })
        .collect();
    let evicted = distant.len();
    for (cx, cz) in distant {
        let _ = engine.archive_or_evict_chunk(cx, cz);
        rle_cache.remove(&(cx, cz));
        dirty_broadcasts.remove(&(cx, cz));
    }
    evicted
}

/// Outbound frame queued for a client writer thread (either structured or pre-serialized JSON).
#[derive(Clone)]
enum OutboundFrame {
    Message(Box<ServerMessage>),
    PreSerialized(Arc<Vec<u8>>),
}

fn serialize_server_msg(msg: &ServerMessage) -> Option<Arc<Vec<u8>>> {
    serde_json::to_vec(msg).ok().map(Arc::new)
}

/// Reaps a completed autosave handle before starting another.
fn reap_finished_autosave(slot: &mut Option<JoinHandle<()>>) {
    if slot.as_ref().is_some_and(|h| h.is_finished()) {
        if let Some(h) = slot.take() {
            let _ = h.join();
        }
    }
}

/// Per-client network sender, motion tracking, and chunk streaming state.
struct ClientStreamState {
    /// Outbound bounded channel to the client's dedicated `aetherwork-net-out-*` writer thread.
    tx: SyncSender<OutboundFrame>,
    /// Socket handle used to terminate the client reader thread on auth failure or overflow.
    shutdown_stream: Option<TcpStream>,
    /// Last known world-space position `[x, y, z]`.
    last_pos: [f32; 3],
    /// Exponentially smoothed horizontal velocity `[vx, vz]` (blocks per move update).
    vel_xz: [f32; 2],
    /// Last known yaw angle in radians.
    yaw: f32,
    /// Chunks already sent to this client (used to filter `BlockUpdated` / `ChunkData` broadcasts
    /// and avoid duplicate predictive sends).
    sent_chunks: HashSet<(i32, i32)>,
    /// Queue of chunk coordinates waiting to be sent to this client.
    pending_sends: Vec<(i32, i32)>,
    /// Deduplication set mirroring `pending_sends` for O(1) membership checks.
    pending_set: HashSet<(i32, i32)>,
    /// Tracks whether this client has already claimed a starter class kit this session.
    granted_starter_kit: bool,
    /// Tracks whether this client has passed `Hello` authentication.
    authenticated: bool,
    /// When the TCP connection completed its handshake (used for pre-`Hello` deadline).
    connected_at: Instant,
    /// Set if a snapshot containing static world delta was dropped due to channel backpressure.
    needs_static_resync: bool,
    /// Set if a snapshot containing factory state delta was dropped due to channel backpressure.
    needs_factory_resync: bool,
    /// Per-chunk cooldown map preventing `RequestChunks` spam.
    last_chunk_resend: HashMap<(i32, i32), Instant>,
}

impl ClientStreamState {
    /// Initializes streaming state for a newly connected client at `spawn_pos`.
    fn new(
        tx: SyncSender<OutboundFrame>,
        shutdown_stream: Option<TcpStream>,
        spawn_pos: [f32; 3],
    ) -> Self {
        Self {
            tx,
            shutdown_stream,
            last_pos: spawn_pos,
            vel_xz: [0.0; 2],
            yaw: std::f32::consts::FRAC_PI_2,
            sent_chunks: HashSet::new(),
            pending_sends: Vec::new(),
            pending_set: HashSet::new(),
            granted_starter_kit: false,
            authenticated: false,
            connected_at: Instant::now(),
            needs_static_resync: false,
            needs_factory_resync: false,
            last_chunk_resend: HashMap::new(),
        }
    }

    #[inline]
    fn try_send_msg(&self, msg: ServerMessage) -> bool {
        self.tx
            .try_send(OutboundFrame::Message(Box::new(msg)))
            .is_ok()
    }

    #[inline]
    fn try_send_bytes(&self, bytes: Arc<Vec<u8>>) -> bool {
        self.tx
            .try_send(OutboundFrame::PreSerialized(bytes))
            .is_ok()
    }

    fn close_socket(&self) {
        if let Some(sock) = &self.shutdown_stream {
            let _ = sock.shutdown(Shutdown::Both);
        }
    }

    /// Enqueues a final notification and shuts down only the read side so the writer thread
    /// can flush the message before closing the TCP stream.
    fn send_notice_and_close(self, message: String) {
        let _ = self.try_send_msg(ServerMessage::Notification { message });
        if let Some(sock) = &self.shutdown_stream {
            let _ = sock.shutdown(Shutdown::Read);
        }
        drop(self.tx);
    }

    /// Queues `coord` for streaming if it has neither been sent nor already queued.
    fn queue_chunk(&mut self, coord: (i32, i32)) {
        if self.sent_chunks.contains(&coord) || !self.pending_set.insert(coord) {
            return;
        }
        self.pending_sends.push(coord);
    }

    /// Queues `coord` in response to an explicit client request or teleport, allowing re-send
    /// after a short per-chunk cooldown.
    fn queue_requested_chunk(&mut self, coord: (i32, i32)) {
        let now = Instant::now();
        if self
            .last_chunk_resend
            .get(&coord)
            .is_some_and(|t| now.duration_since(*t) < Duration::from_millis(1500))
        {
            return;
        }
        self.last_chunk_resend.insert(coord, now);
        // Explicit client RequestChunks means the client evicted or missed this chunk and needs it sent.
        self.sent_chunks.remove(&coord);
        if !self.pending_set.insert(coord) {
            return;
        }
        self.pending_sends.push(coord);
    }

    /// Drops chunk tracking entries farther than `keep_radius` (Chebyshev distance) from the client.
    ///
    /// Keeps `sent_chunks` bounded in memory and allows chunks to be re-streamed if the
    /// player travels far away and later returns.
    fn prune_distant_tracking(&mut self, keep_radius: i32) {
        let (pcx, pcz, _, _) = world_to_chunk_coord(
            self.last_pos[0].floor() as i32,
            self.last_pos[2].floor() as i32,
        );
        self.sent_chunks
            .retain(|&(cx, cz)| (cx - pcx).abs().max((cz - pcz).abs()) <= keep_radius);
        self.pending_sends
            .retain(|&(cx, cz)| (cx - pcx).abs().max((cz - pcz).abs()) <= keep_radius);
        self.pending_set
            .retain(|&(cx, cz)| (cx - pcx).abs().max((cz - pcz).abs()) <= keep_radius);
        self.last_chunk_resend
            .retain(|&(cx, cz), _| (cx - pcx).abs().max((cz - pcz).abs()) <= keep_radius);
    }

    /// Updates smoothed horizontal velocity, position, and yaw from a new pose.
    fn update_motion(&mut self, pos: [f32; 3], yaw: f32) {
        let dx = pos[0] - self.last_pos[0];
        let dz = pos[2] - self.last_pos[2];
        // Guard against teleports (>64 blocks in one step) distorting smoothed velocity.
        if dx * dx + dz * dz < 64.0 * 64.0 {
            self.vel_xz[0] = self.vel_xz[0] * 0.65 + dx * 0.35;
            self.vel_xz[1] = self.vel_xz[1] * 0.65 + dz * 0.35;
        } else {
            self.vel_xz = [0.0; 2];
        }
        self.last_pos = pos;
        self.yaw = yaw;
    }

    /// Returns a unit XZ heading vector from velocity (if moving) or fallback look `yaw`.
    fn heading_xz(&self) -> [f32; 2] {
        let speed_sq = self.vel_xz[0] * self.vel_xz[0] + self.vel_xz[1] * self.vel_xz[1];
        // Threshold 0.0016 = 0.04^2 blocks/update; below this, use look direction instead.
        if speed_sq > 0.0016 {
            let inv = speed_sq.sqrt().recip();
            [self.vel_xz[0] * inv, self.vel_xz[1] * inv]
        } else {
            [self.yaw.cos(), self.yaw.sin()]
        }
    }
}

/// Computes prioritized chunk targets around `pos` for predictive background generation.
///
/// Returns `(coord, tier, score)` tuples where:
/// - **Tier 2 (`near_r = base_radius + 1`)**: immediate neighborhood around the player.
/// - **Tier 1 (`cone_r = (base_radius + 6).min(12)`, `cos_angle >= 0.35`)**: forward
///   velocity/look-ahead cone (~70° half-angle).
/// - **Tier 0 (`outer_r = base_radius + 4`)**: remaining outer ring.
///
/// Lower `score` is higher priority within a tier, biasing toward closer chunks and
/// chunks aligned with the player's heading.
fn compute_predictive_targets(
    pos: [f32; 3],
    vel_xz: [f32; 2],
    yaw: f32,
    base_radius: i32,
) -> Vec<((i32, i32), u8, i64)> {
    let (pcx, pcz, _, _) = world_to_chunk_coord(pos[0].floor() as i32, pos[2].floor() as i32);
    let speed_sq = vel_xz[0] * vel_xz[0] + vel_xz[1] * vel_xz[1];
    let dir = if speed_sq > 0.0016 {
        let inv = speed_sq.sqrt().recip();
        [vel_xz[0] * inv, vel_xz[1] * inv]
    } else {
        [yaw.cos(), yaw.sin()]
    };

    let near_r = base_radius + 1;
    let outer_r = base_radius + 4;
    let cone_r = (base_radius + 6).min(12);

    let mut targets = Vec::new();
    for dz in -cone_r..=cone_r {
        for dx in -cone_r..=cone_r {
            let cheb = dx.abs().max(dz.abs());
            let dist_sq = (dx * dx + dz * dz) as i64;
            let dot = (dx as f32) * dir[0] + (dz as f32) * dir[1];
            let dist = (dist_sq as f32).sqrt();
            let cos_angle = if dist > 0.0 { dot / dist } else { 0.0 };

            if cheb <= near_r {
                let score = dist_sq * 10 - (dot.max(0.0) * 6.0) as i64;
                targets.push(((pcx + dx, pcz + dz), 2u8, score));
            } else if cos_angle >= 0.35 && cheb <= cone_r {
                let score = (dist * 10.0 - cos_angle * 25.0) as i64;
                targets.push(((pcx + dx, pcz + dz), 1u8, score));
            } else if cheb <= outer_r {
                let score = dist_sq * 10 - (dot.max(0.0) * 12.0) as i64;
                targets.push(((pcx + dx, pcz + dz), 0u8, score));
            }
        }
    }
    targets
}

/// Returns the cached RLE payload for `coord`, encoding and caching it from `engine` on a miss.
fn get_or_encode_rle(
    engine: &SimulationEngine,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    coord: (i32, i32),
) -> Option<Arc<Vec<(u16, u16)>>> {
    if let Some(cached) = rle_cache.get(&coord) {
        return Some(Arc::clone(cached));
    }
    let chunk = engine.chunks.get(&coord)?;
    let encoded = Arc::new(chunk.encode_rle());
    rle_cache.insert(coord, Arc::clone(&encoded));
    Some(encoded)
}

/// Flushes up to `max_to_send` queued chunks to `client`, sorted nearest-and-forward first.
///
/// Any chunks not yet generated in `engine.chunks` (or exceeding `max_to_send`) remain
/// in `client.pending_sends` for subsequent ticks.
fn flush_client_pending_sends(
    client: &mut ClientStreamState,
    engine: &SimulationEngine,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    max_to_send: usize,
) {
    if client.pending_sends.is_empty() || max_to_send == 0 {
        return;
    }
    let (pcx, pcz, _, _) = world_to_chunk_coord(
        client.last_pos[0].floor() as i32,
        client.last_pos[2].floor() as i32,
    );
    let heading = client.heading_xz();

    let score_fn = |&(cx, cz): &(i32, i32)| {
        let dx = (cx - pcx) as f32;
        let dz = (cz - pcz) as f32;
        let dist_sq = dx * dx + dz * dz;
        let forward = dx * heading[0] + dz * heading[1];
        ((dist_sq * 10.0) - (forward.max(0.0) * 8.0)) as i64
    };
    if client.pending_sends.len() > max_to_send {
        client
            .pending_sends
            .select_nth_unstable_by_key(max_to_send - 1, score_fn);
        client.pending_sends[..max_to_send].sort_by_key(score_fn);
    } else {
        client.pending_sends.sort_by_key(score_fn);
    }

    let mut sent = 0usize;
    let mut deferred = Vec::new();
    let pending = std::mem::take(&mut client.pending_sends);
    for coord in pending {
        if client.sent_chunks.contains(&coord) {
            client.pending_set.remove(&coord);
            continue;
        }
        if sent < max_to_send {
            if let Some(rle) = get_or_encode_rle(engine, rle_cache, coord) {
                client.try_send_msg(ServerMessage::ChunkData {
                    cx: coord.0,
                    cz: coord.1,
                    rle_blocks: (*rle).clone(),
                });
                client.sent_chunks.insert(coord);
                client.pending_set.remove(&coord);
                sent += 1;
                continue;
            }
        }
        deferred.push(coord);
    }
    client.pending_sends = deferred;
}

/// Schedules predictive run-ahead chunk generation around all connected clients (or spawn if empty).
///
/// Respects [`MAX_PREDICTIVE_QUEUE`] and `in_flight_gen` so already-generating chunks are
/// only re-submitted if a client needs them at a strictly higher priority tier, and restores
/// archived modified chunks directly from `engine.archived_chunks` without regenerating them.
fn schedule_predictive_run_ahead(
    engine: &mut SimulationEngine,
    clients: &HashMap<u64, ClientStreamState>,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    run_ahead: &RunAheadWorldGen,
    in_flight_gen: &mut HashMap<(i32, i32), u8>,
    base_radius: i32,
) {
    if run_ahead.pending_len() >= MAX_PREDICTIVE_QUEUE {
        return;
    }

    let mut best_by_coord: HashMap<(i32, i32), (u8, i64)> = HashMap::new();
    if clients.is_empty() {
        for ((cx, cz), tier, score) in
            compute_predictive_targets(engine.spawn_pos(), [0.0; 2], 0.0, base_radius)
        {
            if tier >= 2 {
                best_by_coord.insert((cx, cz), (tier, score));
            }
        }
    } else {
        for client in clients.values() {
            for (coord, tier, score) in
                compute_predictive_targets(client.last_pos, client.vel_xz, client.yaw, base_radius)
            {
                best_by_coord
                    .entry(coord)
                    .and_modify(|e| {
                        if tier > e.0 || (tier == e.0 && score < e.1) {
                            *e = (tier, score);
                        }
                    })
                    .or_insert((tier, score));
            }
        }
    }

    let mut archived_to_restore: Vec<(i32, i32)> = Vec::new();
    let mut candidates: Vec<((i32, i32), u8, i64)> = Vec::new();
    for (coord, (tier, score)) in best_by_coord {
        if engine.chunks.contains_key(&coord) {
            continue;
        }
        if engine.archived_chunks.contains_key(&coord) {
            archived_to_restore.push(coord);
            continue;
        }
        if in_flight_gen.get(&coord).copied().unwrap_or(0) < tier + 1 {
            candidates.push((coord, tier, score));
        }
    }
    for coord in archived_to_restore {
        if let Some(archived_rle) = engine.archived_chunks.get(&coord).cloned() {
            engine.ensure_chunk(coord.0, coord.1);
            rle_cache.insert(coord, archived_rle);
            in_flight_gen.remove(&coord);
        }
    }

    candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));
    run_ahead.enqueue_batch(&candidates, in_flight_gen);
}

/// Events forwarded from per-client TCP reader threads to the main simulation loop.
#[allow(clippy::enum_variant_names)]
enum NetEvent {
    /// A new TCP client completed setup with its outbound writer channel `tx`.
    ClientConnected {
        /// Server-assigned monotonic player ID.
        player_id: u64,
        /// Remote socket address string for logging.
        peer: String,
        /// Bounded channel to the client's `aetherwork-net-out-*` writer thread.
        tx: SyncSender<OutboundFrame>,
        /// Socket handle allowing the main loop to close the connection on auth rejection.
        shutdown_stream: Option<TcpStream>,
    },
    /// A decoded [`ClientMessage`] received from `player_id`.
    ClientMessage {
        /// Sender's player ID.
        player_id: u64,
        /// Decoded protocol message.
        msg: ClientMessage,
    },
    /// The client's reader loop exited (EOF, socket error, or explicit `Disconnect`).
    ClientDisconnected {
        /// Disconnected player ID.
        player_id: u64,
    },
}

/// Per-client TCP session driver running on `aetherwork-net-in-{player_id}`.
///
/// Spawns a paired `aetherwork-net-out-{player_id}` writer thread for outbound
/// [`ServerMessage`] frames, notifies the main loop of connection, then blocks
/// reading inbound [`ClientMessage`] frames until disconnect or socket error.
/// Shared per-IP, total, and in-flight handshake connection counters.
struct ConnectionTracker {
    total: usize,
    handshakes_in_flight: usize,
    per_ip: HashMap<IpAddr, usize>,
}

/// RAII guard that decrements [`ConnectionTracker`] when a client connection thread exits.
struct ConnectionLease {
    tracker: Arc<Mutex<ConnectionTracker>>,
    ip: Option<IpAddr>,
}

impl Drop for ConnectionLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tracker.lock() {
            guard.total = guard.total.saturating_sub(1);
            if let Some(ip) = self.ip {
                if let Some(cnt) = guard.per_ip.get_mut(&ip) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        guard.per_ip.remove(&ip);
                    }
                }
            }
        }
    }
}

/// RAII guard that releases the pre-auth `handshakes_in_flight` slot once `server_handshake` finishes.
struct HandshakeLease {
    tracker: Arc<Mutex<ConnectionTracker>>,
}

impl Drop for HandshakeLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.tracker.lock() {
            guard.handshakes_in_flight = guard.handshakes_in_flight.saturating_sub(1);
        }
    }
}

fn hex_encode_32(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn hex_decode_32(raw: &str) -> Option<[u8; 32]> {
    let s = raw.trim();
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

fn write_file_atomic(
    path: &Path,
    bytes: &[u8],
    #[allow(unused_variables)] owner_only: bool,
) -> std::io::Result<()> {
    use std::io::Write;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let tmp = parent.join(format!("{fname}.tmp.{}", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    if owner_only {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    std::fs::rename(&tmp, path)
}

/// Loads or creates the persistent [`ServerIdentityKey`] at `<dir>/server_identity.key`.
fn load_or_create_server_identity(save_path: Option<&Path>) -> ServerIdentityKey {
    let key_path = save_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(|dir| dir.join("server_identity.key"))
        .unwrap_or_else(|| PathBuf::from("saves/server_identity.key"));

    if let Ok(raw) = std::fs::read_to_string(&key_path) {
        if let Some(secret) = hex_decode_32(&raw) {
            return ServerIdentityKey::from_secret(secret);
        }
    }
    let key = ServerIdentityKey::generate().expect("CSPRNG failed generating server identity key");
    let _ = write_file_atomic(&key_path, hex_encode_32(&key.secret).as_bytes(), true);
    key
}

fn player_auth_path(save_path: Option<&Path>) -> PathBuf {
    save_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(|dir| dir.join("player_auth.json"))
        .unwrap_or_else(|| PathBuf::from("saves/player_auth.json"))
}

fn load_player_auth_hashes(path: &Path) -> HashMap<String, String> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_player_auth_hashes(path: &Path, map: &HashMap<String, String>) {
    if let Ok(json) = serde_json::to_string_pretty(map) {
        let _ = write_file_atomic(path, json.as_bytes(), false);
    }
}

/// Performs the Noise-style X25519 + ChaCha20-Poly1305 handshake, enforces timeouts and inbound
/// rate limits, and pumps encrypted frames for a single connected client.
fn handle_client_connection(
    player_id: u64,
    read_stream: TcpStream,
    event_tx: Sender<NetEvent>,
    server_identity: Arc<ServerIdentityKey>,
    _lease: ConnectionLease,
    hs_lease: HandshakeLease,
) {
    let peer = read_stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_else(|_| "unknown".into());

    // Enforce a strict 5-second timeout during the unauthenticated handshake.
    let _ = read_stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = read_stream.set_write_timeout(Some(Duration::from_secs(5)));

    let Ok(write_stream) = read_stream.try_clone() else {
        return;
    };
    let timeout_handle = read_stream.try_clone().ok();

    let handshake_res = server_handshake(read_stream, write_stream, &server_identity);
    drop(hs_lease);
    let Ok((mut sec_reader, mut sec_writer)) = handshake_res else {
        eprintln!("Client #{player_id} ({peer}) failed security handshake");
        return;
    };
    // Clear the tight handshake timeout once authenticated; allow 120s idle timeout.
    let writer_shutdown = timeout_handle.as_ref().and_then(|s| s.try_clone().ok());
    let event_shutdown = timeout_handle.as_ref().and_then(|s| s.try_clone().ok());
    if let Some(sock) = timeout_handle {
        let _ = sock.set_read_timeout(Some(Duration::from_secs(120)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(30)));
    }

    let (out_tx, out_rx) = mpsc::sync_channel::<OutboundFrame>(256);

    thread::Builder::new()
        .name(format!("aetherwork-net-out-{player_id}"))
        .spawn(move || {
            while let Ok(frame) = out_rx.recv() {
                let res = match frame {
                    OutboundFrame::Message(msg) => sec_writer.send(&msg),
                    OutboundFrame::PreSerialized(bytes) => sec_writer.send_bytes(&bytes),
                };
                if res.is_err() {
                    if let Some(sock) = &writer_shutdown {
                        let _ = sock.shutdown(Shutdown::Both);
                    }
                    break;
                }
            }
        })
        .ok();

    if event_tx
        .send(NetEvent::ClientConnected {
            player_id,
            peer,
            tx: out_tx,
            shutdown_stream: event_shutdown,
        })
        .is_err()
    {
        return;
    }

    let mut window_start = Instant::now();
    let mut msgs_in_window = 0u32;

    while let Ok(msg) = sec_reader.recv::<ClientMessage>(MAX_CLIENT_FRAME_BYTES) {
        if window_start.elapsed() >= Duration::from_secs(1) {
            window_start = Instant::now();
            msgs_in_window = 0;
        }
        msgs_in_window = msgs_in_window.saturating_add(1);
        if msgs_in_window > MAX_CLIENT_MSGS_PER_SEC {
            // Drop excess flood packets (except Disconnect) without killing legitimate bursts.
            if !matches!(msg, ClientMessage::Disconnect) {
                continue;
            }
        }
        let is_disconnect = matches!(msg, ClientMessage::Disconnect);
        if event_tx
            .send(NetEvent::ClientMessage { player_id, msg })
            .is_err()
        {
            break;
        }
        if is_disconnect {
            break;
        }
    }

    let _ = event_tx.send(NetEvent::ClientDisconnected { player_id });
}

/// Hashes slow-changing static world structures/placements without cloning.
fn hash_static_world_state(engine: &SimulationEngine) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut h = DefaultHasher::new();
    engine.force_fields.len().hash(&mut h);
    for f in &engine.force_fields {
        f.id.hash(&mut h);
        f.pos.hash(&mut h);
        f.radius_blocks.to_bits().hash(&mut h);
        f.base_watts_per_tick.to_bits().hash(&mut h);
        f.severe_storm_extra_watts.to_bits().hash(&mut h);
        f.active.hash(&mut h);
        f.enabled.hash(&mut h);
        f.shields_wind.hash(&mut h);
        f.shields_lightning.hash(&mut h);
        f.shields_frost.hash(&mut h);
    }
    engine.crop_plots.len().hash(&mut h);
    for c in &engine.crop_plots {
        c.id.hash(&mut h);
        c.pos.hash(&mut h);
        c.crop_id.hash(&mut h);
        c.stage.hash(&mut h);
        c.max_stage.hash(&mut h);
        c.ticks_in_stage.hash(&mut h);
        c.growth_ticks_per_stage.hash(&mut h);
        c.hydrated.hash(&mut h);
        c.hydrated_speed_multiplier.to_bits().hash(&mut h);
    }
    engine.active_kin_augments.len().hash(&mut h);
    for a in &engine.active_kin_augments {
        a.kin_instance_id.hash(&mut h);
        a.species_id.hash(&mut h);
        std::mem::discriminant(&a.kind).hash(&mut h);
        a.magnitude.to_bits().hash(&mut h);
    }
    engine.lightning_rod_positions.hash(&mut h);
    engine.chests.len().hash(&mut h);
    for ch in &engine.chests {
        ch.pos.hash(&mut h);
        std::mem::discriminant(&ch.tier).hash(&mut h);
        ch.facing.hash(&mut h);
        ch.slots.len().hash(&mut h);
        for slot in &ch.slots {
            match slot {
                Some(st) => {
                    true.hash(&mut h);
                    st.item_id.hash(&mut h);
                    st.count.hash(&mut h);
                }
                None => false.hash(&mut h),
            }
        }
    }
    engine.healing_crystals.hash(&mut h);
    engine.block_facings_epoch.hash(&mut h);
    engine.crucible_spouts.hash(&mut h);
    engine.forge_anvils.len().hash(&mut h);
    for fa in &engine.forge_anvils {
        fa.id.hash(&mut h);
        fa.pos.hash(&mut h);
        fa.head_part.hash(&mut h);
        fa.handle_part.hash(&mut h);
        fa.collar_part.hash(&mut h);
        fa.tool_slot.hash(&mut h);
    }
    h.finish()
}

/// Hashes kinetic, fluid, foundry, and furnace machinery state without cloning.
fn hash_factory_state(engine: &SimulationEngine) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut h = DefaultHasher::new();
    engine.boilers.len().hash(&mut h);
    for b in &engine.boilers {
        b.id.hash(&mut h);
        b.pos.hash(&mut h);
        b.fuel_ticks_remaining.hash(&mut h);
        b.water_mb.to_bits().hash(&mut h);
        b.max_water_mb.to_bits().hash(&mut h);
        b.base_rpm.to_bits().hash(&mut h);
        b.base_ku_capacity.to_bits().hash(&mut h);
        b.active.hash(&mut h);
    }
    engine.dynamos.len().hash(&mut h);
    for d in &engine.dynamos {
        d.id.hash(&mut h);
        d.pos.hash(&mut h);
        d.def_id.hash(&mut h);
        d.tier.hash(&mut h);
        std::mem::discriminant(&d.axis).hash(&mut h);
        d.target_rpm.to_bits().hash(&mut h);
        d.ku_per_rpm.to_bits().hash(&mut h);
        d.watts_per_rpm.to_bits().hash(&mut h);
        d.max_watts.to_bits().hash(&mut h);
        d.active.hash(&mut h);
        d.current_watts.to_bits().hash(&mut h);
    }
    engine
        .kinetic_summary
        .total_ku_capacity
        .to_bits()
        .hash(&mut h);
    engine.kinetic_summary.total_ku_load.to_bits().hash(&mut h);
    engine.kinetic_summary.overloaded.hash(&mut h);
    engine
        .kinetic_summary
        .generated_watts
        .to_bits()
        .hash(&mut h);
    engine.kinetic_graph.nodes.len().hash(&mut h);
    for (k, n) in &engine.kinetic_graph.nodes {
        k.hash(&mut h);
        n.pos.hash(&mut h);
        std::mem::discriminant(&n.kind).hash(&mut h);
        match n.kind {
            engine_core::KineticComponentKind::Shaft { axis } => {
                std::mem::discriminant(&axis).hash(&mut h);
            }
            engine_core::KineticComponentKind::Cogwheel { axis, large } => {
                std::mem::discriminant(&axis).hash(&mut h);
                large.hash(&mut h);
            }
            engine_core::KineticComponentKind::Gearbox { vertical } => {
                vertical.hash(&mut h);
            }
            engine_core::KineticComponentKind::Clutch { axis, engaged } => {
                std::mem::discriminant(&axis).hash(&mut h);
                engaged.hash(&mut h);
            }
            engine_core::KineticComponentKind::Gearshift { axis, inverted } => {
                std::mem::discriminant(&axis).hash(&mut h);
                inverted.hash(&mut h);
            }
            engine_core::KineticComponentKind::Source {
                axis,
                base_rpm,
                ku_capacity,
            } => {
                std::mem::discriminant(&axis).hash(&mut h);
                base_rpm.to_bits().hash(&mut h);
                ku_capacity.to_bits().hash(&mut h);
            }
            engine_core::KineticComponentKind::Consumer { axis, ku_impact } => {
                std::mem::discriminant(&axis).hash(&mut h);
                ku_impact.to_bits().hash(&mut h);
            }
        }
        n.network_id.hash(&mut h);
        n.rpm.to_bits().hash(&mut h);
    }
    engine.kinetic_graph.networks.len().hash(&mut h);
    for net in &engine.kinetic_graph.networks {
        net.id.hash(&mut h);
        net.total_ku_capacity.to_bits().hash(&mut h);
        net.total_ku_load.to_bits().hash(&mut h);
        net.overloaded.hash(&mut h);
        net.speed_conflict.hash(&mut h);
        net.member_positions.hash(&mut h);
    }
    engine.kinetic_graph.belt_links.hash(&mut h);
    engine.mechanical_belts.len().hash(&mut h);
    for b in &engine.mechanical_belts {
        b.id.hash(&mut h);
        b.start.hash(&mut h);
        b.end.hash(&mut h);
        std::mem::discriminant(&b.axis).hash(&mut h);
        b.max_items.hash(&mut h);
        b.reversed.hash(&mut h);
        b.items.len().hash(&mut h);
        for it in &b.items {
            it.item_id.hash(&mut h);
            it.count.hash(&mut h);
            it.progress.to_bits().hash(&mut h);
        }
    }
    engine.conveyor_lifts.len().hash(&mut h);
    for l in &engine.conveyor_lifts {
        l.id.hash(&mut h);
        l.base.hash(&mut h);
        l.height.hash(&mut h);
        l.upward.hash(&mut h);
        l.max_items.hash(&mut h);
        l.items.len().hash(&mut h);
        for it in &l.items {
            it.item_id.hash(&mut h);
            it.count.hash(&mut h);
            it.progress.to_bits().hash(&mut h);
        }
    }
    engine.food_ovens.len().hash(&mut h);
    for o in &engine.food_ovens {
        o.id.hash(&mut h);
        o.anchor.hash(&mut h);
        std::mem::discriminant(&o.axis).hash(&mut h);
        o.dir_sign.hash(&mut h);
        o.belt_speed.to_bits().hash(&mut h);
        o.target_temp_c.to_bits().hash(&mut h);
        o.current_temp_c.to_bits().hash(&mut h);
        o.fuel_remaining_sec.to_bits().hash(&mut h);
        o.powered_by_grid.hash(&mut h);
        o.ku_impact.to_bits().hash(&mut h);
        o.max_items.hash(&mut h);
        o.output_buffer.hash(&mut h);
        o.items.len().hash(&mut h);
        for it in &o.items {
            it.item_id.hash(&mut h);
            it.count.hash(&mut h);
            it.progress.to_bits().hash(&mut h);
            it.cook_secs.to_bits().hash(&mut h);
            it.burn_secs.to_bits().hash(&mut h);
            if let Some((ref cid, ccnt, csec)) = it.custom_recipe {
                true.hash(&mut h);
                cid.hash(&mut h);
                ccnt.hash(&mut h);
                csec.to_bits().hash(&mut h);
            } else {
                false.hash(&mut h);
            }
        }
    }
    engine.fluid_pipes.len().hash(&mut h);
    for p in &engine.fluid_pipes {
        p.pos.hash(&mut h);
        std::mem::discriminant(&p.tier).hash(&mut h);
        p.fluid.as_ref().map(std::mem::discriminant).hash(&mut h);
        p.amount_mb.to_bits().hash(&mut h);
        p.max_mb.to_bits().hash(&mut h);
        p.pressure_psi.to_bits().hash(&mut h);
        std::mem::discriminant(&p.fitting).hash(&mut h);
        p.flow_dir.hash(&mut h);
        p.valve_open.hash(&mut h);
        p.flow_mb_per_tick.to_bits().hash(&mut h);
        p.target_psi.to_bits().hash(&mut h);
        p.target_flow_mb_per_tick.to_bits().hash(&mut h);
    }
    engine.mechanical_pumps.len().hash(&mut h);
    for p in &engine.mechanical_pumps {
        p.id.hash(&mut h);
        p.pos.hash(&mut h);
        std::mem::discriminant(&p.axis).hash(&mut h);
        p.ku_impact.to_bits().hash(&mut h);
        p.water_buffer_mb.to_bits().hash(&mut h);
        std::mem::discriminant(&p.pumped_fluid).hash(&mut h);
    }
    engine.multiblock_boilers.len().hash(&mut h);
    for mb in &engine.multiblock_boilers {
        mb.id.hash(&mut h);
        mb.controller.hash(&mut h);
        mb.min_corner.hash(&mut h);
        mb.max_corner.hash(&mut h);
        mb.volume_blocks.hash(&mut h);
        mb.water_mb.to_bits().hash(&mut h);
        mb.max_water_mb.to_bits().hash(&mut h);
        mb.steam_mb.to_bits().hash(&mut h);
        mb.max_steam_mb.to_bits().hash(&mut h);
        mb.co2_mb.to_bits().hash(&mut h);
        mb.max_co2_mb.to_bits().hash(&mut h);
        mb.solid_fuel_secs.to_bits().hash(&mut h);
        mb.liquid_fuel_mb.to_bits().hash(&mut h);
        mb.max_liquid_fuel_mb.to_bits().hash(&mut h);
        mb.current_temp_c.to_bits().hash(&mut h);
        mb.exhaust_connected.hash(&mut h);
        mb.stalled_by_exhaust.hash(&mut h);
    }
    engine.pressure_tanks.len().hash(&mut h);
    for t in &engine.pressure_tanks {
        t.id.hash(&mut h);
        t.pos.hash(&mut h);
        t.steam_mb.to_bits().hash(&mut h);
        t.max_steam_mb.to_bits().hash(&mut h);
        t.pressure_psi.to_bits().hash(&mut h);
        t.max_pressure_psi.to_bits().hash(&mut h);
    }
    engine.steam_turbines.len().hash(&mut h);
    for t in &engine.steam_turbines {
        t.id.hash(&mut h);
        t.pos.hash(&mut h);
        std::mem::discriminant(&t.axis).hash(&mut h);
        t.tier.hash(&mut h);
        t.steam_mb.to_bits().hash(&mut h);
        t.max_steam_mb.to_bits().hash(&mut h);
        t.current_pressure_psi.to_bits().hash(&mut h);
        t.base_ku_capacity.to_bits().hash(&mut h);
        t.base_rpm.to_bits().hash(&mut h);
    }
    engine.exhaust_units.len().hash(&mut h);
    for e in &engine.exhaust_units {
        e.id.hash(&mut h);
        e.pos.hash(&mut h);
        std::mem::discriminant(&e.kind).hash(&mut h);
        e.co2_mb.to_bits().hash(&mut h);
        e.max_co2_mb.to_bits().hash(&mut h);
        e.total_scrubbed_mb.to_bits().hash(&mut h);
    }
    engine.crucible_foundries.len().hash(&mut h);
    for cf in &engine.crucible_foundries {
        cf.id.hash(&mut h);
        cf.controller.hash(&mut h);
        cf.min_corner.hash(&mut h);
        cf.max_corner.hash(&mut h);
        cf.volume_blocks.hash(&mut h);
        cf.fuel_secs.to_bits().hash(&mut h);
        cf.current_temp_c.to_bits().hash(&mut h);
        cf.max_molten_mb.to_bits().hash(&mut h);
        cf.molten.len().hash(&mut h);
        for (m, amt) in &cf.molten {
            std::mem::discriminant(m).hash(&mut h);
            amt.to_bits().hash(&mut h);
        }
        cf.melt_queue.len().hash(&mut h);
        for job in &cf.melt_queue {
            std::mem::discriminant(&job.metal).hash(&mut h);
            job.yield_mb.to_bits().hash(&mut h);
            job.progress.to_bits().hash(&mut h);
        }
    }
    engine.casting_stations.len().hash(&mut h);
    for cs in &engine.casting_stations {
        cs.id.hash(&mut h);
        cs.pos.hash(&mut h);
        cs.is_basin.hash(&mut h);
        cs.metal.as_ref().map(std::mem::discriminant).hash(&mut h);
        cs.amount_mb.to_bits().hash(&mut h);
        cs.capacity_mb.to_bits().hash(&mut h);
        cs.cool_progress.to_bits().hash(&mut h);
        cs.output_item.hash(&mut h);
        cs.mold.as_ref().map(std::mem::discriminant).hash(&mut h);
    }
    engine.distillation_stills.len().hash(&mut h);
    for s in &engine.distillation_stills {
        s.id.hash(&mut h);
        s.pos.hash(&mut h);
        s.facing.hash(&mut h);
        s.crude_mb.to_bits().hash(&mut h);
        s.max_crude_mb.to_bits().hash(&mut h);
        s.steam_mb.to_bits().hash(&mut h);
        s.max_steam_mb.to_bits().hash(&mut h);
        s.solid_fuel_secs.to_bits().hash(&mut h);
        s.refined_fuel_mb.to_bits().hash(&mut h);
        s.max_refined_fuel_mb.to_bits().hash(&mut h);
        s.co2_mb.to_bits().hash(&mut h);
        s.progress.to_bits().hash(&mut h);
        s.bitumen_count.hash(&mut h);
        s.naphtha_count.hash(&mut h);
        s.active.hash(&mut h);
    }
    engine.kinetic_chutes.len().hash(&mut h);
    for c in &engine.kinetic_chutes {
        c.id.hash(&mut h);
        c.pos.hash(&mut h);
        c.item_id.hash(&mut h);
        c.count.hash(&mut h);
        c.cooldown_ticks.hash(&mut h);
    }
    engine.kinetic_funnels.len().hash(&mut h);
    for f in &engine.kinetic_funnels {
        f.id.hash(&mut h);
        f.pos.hash(&mut h);
        f.facing.hash(&mut h);
        f.extract_from_chest.hash(&mut h);
        f.filter_item.hash(&mut h);
        f.cooldown_ticks.hash(&mut h);
    }
    engine.kinetic_machines.len().hash(&mut h);
    for m in &engine.kinetic_machines {
        m.id.hash(&mut h);
        m.pos.hash(&mut h);
        std::mem::discriminant(&m.axis).hash(&mut h);
        std::mem::discriminant(&m.kind).hash(&mut h);
        if let engine_core::KineticMachineKind::EncasedFan {
            wash_mode,
            facing_sign,
        } = m.kind
        {
            wash_mode.hash(&mut h);
            facing_sign.hash(&mut h);
        }
        m.ku_impact.to_bits().hash(&mut h);
        m.input_item.hash(&mut h);
        m.output_item.hash(&mut h);
        m.progress.to_bits().hash(&mut h);
        m.work_required.to_bits().hash(&mut h);
    }
    engine.windmills.len().hash(&mut h);
    for w in &engine.windmills {
        w.id.hash(&mut h);
        w.pos.hash(&mut h);
        std::mem::discriminant(&w.axis).hash(&mut h);
        w.sail_count.hash(&mut h);
        w.active.hash(&mut h);
        w.assembled_blocks.hash(&mut h);
    }
    engine.water_wheels.len().hash(&mut h);
    for w in &engine.water_wheels {
        w.id.hash(&mut h);
        w.pos.hash(&mut h);
        std::mem::discriminant(&w.axis).hash(&mut h);
        w.large.hash(&mut h);
        w.flowing_sides.hash(&mut h);
        w.active.hash(&mut h);
    }
    engine.world_furnaces.len().hash(&mut h);
    for wf in &engine.world_furnaces {
        wf.pos.hash(&mut h);
        wf.input_item.hash(&mut h);
        wf.output_item.hash(&mut h);
        wf.pending_output.hash(&mut h);
        wf.fuel_ticks_remaining.hash(&mut h);
        wf.progress_ticks.hash(&mut h);
        wf.total_ticks.hash(&mut h);
    }
    h.finish()
}

fn clone_static_world_delta(engine: &SimulationEngine) -> WorldStaticStateDelta {
    WorldStaticStateDelta {
        force_fields: engine.force_fields.clone(),
        crop_plots: engine.crop_plots.clone(),
        active_kin_augments: engine.active_kin_augments.clone(),
        lightning_rod_positions: engine.lightning_rod_positions.clone(),
        chests: engine.chests.clone(),
        healing_crystals: engine.healing_crystals.clone(),
        block_facings: engine
            .block_facings
            .iter()
            .map(|(&pos, &dir)| (pos, dir))
            .collect(),
        crucible_spouts: engine.crucible_spouts.clone(),
        forge_anvils: engine.forge_anvils.clone(),
    }
}

fn clone_factory_state_delta(engine: &SimulationEngine) -> WorldFactoryStateDelta {
    WorldFactoryStateDelta {
        boilers: engine.boilers.clone(),
        dynamos: engine.dynamos.clone(),
        kinetic_summary: engine.kinetic_summary,
        kinetic_graph: engine.kinetic_graph.clone(),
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
        casting_stations: engine.casting_stations.clone(),
        distillation_stills: engine.distillation_stills.clone(),
        kinetic_chutes: engine.kinetic_chutes.clone(),
        kinetic_funnels: engine.kinetic_funnels.clone(),
        kinetic_machines: engine.kinetic_machines.clone(),
        windmills: engine.windmills.clone(),
        water_wheels: engine.water_wheels.clone(),
        world_furnaces: engine.world_furnaces.clone(),
    }
}

fn build_snapshot_with_deltas(
    engine: &SimulationEngine,
    static_world: Option<WorldStaticStateDelta>,
    factory_state: Option<WorldFactoryStateDelta>,
) -> ServerMessage {
    ServerMessage::WorldTickSnapshot {
        tick: engine.tick_count,
        season: engine.calendar.current_season,
        year: engine.calendar.year,
        weather: engine.weather,
        weather_ticks_remaining: engine.weather_ticks_remaining,
        snow_accumulation: engine.snow_accumulation,
        time_of_day_ticks: engine.time_of_day_ticks,
        time_paused: engine.time_paused,
        active_disasters: engine.active_disasters.clone(),
        players: engine.players.values().cloned().collect(),
        wild_kin: engine.wild_kin.clone(),
        partner_kin: engine.partner_kin.values().cloned().collect(),
        dropped_items: engine.dropped_items.clone(),
        electrical_supplied_w: engine.electrical_supplied_w,
        electrical_demand_w: engine.electrical_demand_w,
        battery_stored_wh: engine.battery_stored_wh,
        static_world,
        factory_state,
    }
}

/// Builds a complete [`ServerMessage::WorldTickSnapshot`] including static and factory state
/// (used for newly joined clients).
fn build_full_snapshot_msg(engine: &SimulationEngine) -> ServerMessage {
    build_snapshot_with_deltas(
        engine,
        Some(clone_static_world_delta(engine)),
        Some(clone_factory_state_delta(engine)),
    )
}

/// Tracks hashes of slow-changing static and factory state so tick broadcasts omit unchanged payloads.
#[derive(Default)]
struct ServerSnapshotTracker {
    last_static_hash: Option<u64>,
    last_factory_hash: Option<u64>,
}

impl ServerSnapshotTracker {
    fn build_delta_snapshot(&mut self, engine: &SimulationEngine) -> ServerMessage {
        let s_hash = hash_static_world_state(engine);
        let f_hash = hash_factory_state(engine);
        let static_world = if self.last_static_hash != Some(s_hash) {
            self.last_static_hash = Some(s_hash);
            Some(clone_static_world_delta(engine))
        } else {
            None
        };
        let factory_state = if self.last_factory_hash != Some(f_hash) {
            self.last_factory_hash = Some(f_hash);
            Some(clone_factory_state_delta(engine))
        } else {
            None
        };
        build_snapshot_with_deltas(engine, static_world, factory_state)
    }
}

/// Builds a per-player [`ServerMessage::PlayerSync`] containing private inventory, Kin roster,
/// active encounter, health, character profile, and mount state.
fn build_player_sync_msg(engine: &SimulationEngine, player_id: u64) -> Option<ServerMessage> {
    let inventory = engine.player_inventories.get(&player_id)?.clone();
    let kin_roster = engine.player_rosters.get(&player_id)?.clone();
    let encounter = engine.active_encounters.get(&player_id).cloned();
    let game_mode = engine
        .player_modes
        .get(&player_id)
        .copied()
        .unwrap_or_default();
    let player_health = engine.player_health_state(player_id);
    let character = engine.player_character_profile(player_id);
    let active_partner_index = engine
        .player_partner_roster_idx
        .get(&player_id)
        .copied()
        .unwrap_or(0);
    let mounted_kin_uid = engine.player_mounts.get(&player_id).copied();
    let mount_capability = engine.player_mount_capability(player_id);
    Some(ServerMessage::PlayerSync {
        inventory,
        kin_roster,
        encounter,
        game_mode,
        player_health,
        character,
        active_partner_index,
        mounted_kin_uid,
        mount_capability,
    })
}

/// Sends a [`ServerMessage::PlayerSync`] to `player_id` if connected and initialized.
fn send_player_sync(
    engine: &SimulationEngine,
    clients: &HashMap<u64, ClientStreamState>,
    player_id: u64,
) {
    if let (Some(client), Some(msg)) = (
        clients.get(&player_id),
        build_player_sync_msg(engine, player_id),
    ) {
        client.try_send_msg(msg);
    }
}

/// Returns `true` if `pos` is within `MAX_BLOCK_REACH_SQ` of the client's last known pose.
#[inline]
fn block_within_reach(client: &ClientStreamState, pos: engine_core::BlockPos) -> bool {
    let dx = (pos.x as f32 + 0.5) - client.last_pos[0];
    let dy = (pos.y as f32 + 0.5) - client.last_pos[1];
    let dz = (pos.z as f32 + 0.5) - client.last_pos[2];
    dx * dx + dy * dy + dz * dz <= MAX_BLOCK_REACH_SQ
}

/// Broadcasts a [`ServerMessage`] to all authenticated clients, serializing JSON once.
fn broadcast(clients: &HashMap<u64, ClientStreamState>, msg: &ServerMessage) {
    if !clients.values().any(|c| c.authenticated) {
        return;
    }
    if let Some(bytes) = serialize_server_msg(msg) {
        for client in clients.values() {
            if client.authenticated {
                client.try_send_bytes(Arc::clone(&bytes));
            }
        }
    }
}

/// Queues and burst-flushes chunks within `chunk_radius + 1` around `pos`, restoring archived
/// chunks immediately and enqueueing ungenerated chunks at urgent Tier 3 priority.
fn queue_chunks_for_pose(
    client: &mut ClientStreamState,
    engine: &mut SimulationEngine,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    run_ahead: &RunAheadWorldGen,
    in_flight_gen: &mut HashMap<(i32, i32), u8>,
    pos: [f32; 3],
    yaw: f32,
    chunk_radius: i32,
) {
    client.update_motion(pos, yaw);
    let (pcx, pcz, _, _) = world_to_chunk_coord(pos[0].floor() as i32, pos[2].floor() as i32);
    let r = chunk_radius + 1;
    for dz in -r..=r {
        for dx in -r..=r {
            let coord = (pcx + dx, pcz + dz);
            client.queue_requested_chunk(coord);
            let dist_sq = (dx * dx + dz * dz) as i64;
            ensure_or_enqueue_chunk(
                engine,
                rle_cache,
                run_ahead,
                in_flight_gen,
                coord,
                3,
                dist_sq,
            );
        }
    }
    flush_client_pending_sends(client, engine, rle_cache, INITIAL_CONNECT_BURST);
}

/// Handles [`ClientMessage::Hello`], restoring a returning player's saved pose/inventory
/// by name, streaming chunks around their restored position, and syncing all clients.
///
/// Returns `false` if `restore_player_from_saved` found no matching profile.
#[allow(clippy::too_many_arguments)]
fn handle_client_hello(
    player_id: u64,
    player_name: String,
    engine: &mut SimulationEngine,
    clients: &mut HashMap<u64, ClientStreamState>,
    rle_cache: &mut HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    run_ahead: &RunAheadWorldGen,
    in_flight_gen: &mut HashMap<(i32, i32), u8>,
    chunk_radius: i32,
    snapshot_tracker: &mut ServerSnapshotTracker,
) -> bool {
    let mut clean_name = sanitize_player_name(&player_name);
    // Prevent impersonating an already-connected online player's name/profile.
    let name_taken = engine
        .players
        .iter()
        .any(|(&pid, p)| pid != player_id && p.name.eq_ignore_ascii_case(&clean_name));
    if name_taken {
        clean_name = format!("{clean_name}#{player_id}");
    }
    let effective_name = {
        if let Some(p) = engine.players.get_mut(&player_id) {
            p.name = clean_name.clone();
        }
        clean_name
    };

    let Some(restored) = engine.restore_player_from_saved(player_id, &effective_name) else {
        return false;
    };

    if let Some(p) = engine.players.get_mut(&player_id) {
        p.pos = restored.pos;
        p.yaw = restored.yaw;
        p.pitch = restored.pitch;
        p.character = restored.character.clone();
    }
    if let Some(client) = clients.get_mut(&player_id) {
        queue_chunks_for_pose(
            client,
            engine,
            rle_cache,
            run_ahead,
            in_flight_gen,
            restored.pos,
            restored.yaw,
            chunk_radius,
        );
        client.try_send_msg(ServerMessage::SetPlayerPose {
            pos: restored.pos,
            yaw: restored.yaw,
            pitch: restored.pitch,
            notice: Some(format!(
                "Welcome back, {effective_name}! Restored your last position."
            )),
        });
        client.try_send_msg(build_full_snapshot_msg(engine));
    }
    send_player_sync(engine, clients, player_id);
    if clients
        .iter()
        .any(|(&pid, c)| pid != player_id && c.authenticated)
    {
        let delta = snapshot_tracker.build_delta_snapshot(engine);
        if let Some(bytes) = serialize_server_msg(&delta) {
            for (&pid, client) in clients.iter() {
                if pid != player_id && client.authenticated {
                    client.try_send_bytes(Arc::clone(&bytes));
                }
            }
        }
    }
    true
}

/// Returns `count` chunk coordinates `(cx, cz)` spiraling outward from `(0, 0)`.
fn spiral_chunk_coords(count: usize) -> Vec<(i32, i32)> {
    let mut coords = Vec::with_capacity(count);
    if count == 0 {
        return coords;
    }
    let mut x = 0i32;
    let mut z = 0i32;
    coords.push((x, z));
    let mut step = 1i32;
    let dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    let mut dir_idx = 0usize;
    while coords.len() < count {
        for _ in 0..2 {
            let (dx, dz) = dirs[dir_idx % 4];
            for _ in 0..step {
                if coords.len() >= count {
                    return coords;
                }
                x += dx;
                z += dz;
                coords.push((x, z));
            }
            dir_idx += 1;
        }
        step += 1;
    }
    coords
}

/// Primes the server world by generating up to `target_chunks` chunks in an outward spiral
/// around `(0, 0)` across parallel CPU workers, skipping any chunks already loaded.
fn prime_world_chunks(engine: &mut SimulationEngine, target_chunks: usize) -> usize {
    let coords = spiral_chunk_coords(target_chunks);
    let missing: Vec<(i32, i32)> = coords
        .into_iter()
        .filter(|c| !engine.chunks.contains_key(c))
        .collect();
    if missing.is_empty() {
        return 0;
    }
    let seed = engine.world_seed;
    let ceiling = engine.world_ceiling;
    let biomes = engine.pack_biomes.clone();
    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 8)
        .min(missing.len());
    let chunk_size = missing.len().div_ceil(workers);
    let generated: Vec<((i32, i32), VoxelChunk)> = thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        for slice in missing.chunks(chunk_size) {
            let b_ref = &biomes;
            handles.push(s.spawn(move || {
                slice
                    .iter()
                    .map(|&(cx, cz)| {
                        let ch =
                            generate_chunk_with_biomes_and_ceiling(seed, ceiling, cx, cz, b_ref);
                        ((cx, cz), ch)
                    })
                    .collect::<Vec<_>>()
            }));
        }
        let mut out = Vec::with_capacity(missing.len());
        for h in handles {
            if let Ok(part) = h.join() {
                out.extend(part);
            }
        }
        out
    });
    let count = generated.len();
    for (coord, chunk) in generated {
        engine.chunks.insert(coord, chunk);
        engine.enqueue_unstable_fluids_in_chunk(coord.0, coord.1);
    }
    count
}

/// Server entry point: loads settings/packs/save, primes worldgen, starts TCP accept
/// threads, and runs the authoritative 20 TPS (`50 ms`) simulation loop.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli_args = parse_args_from(env::args().skip(1));
    if cli_args.show_help {
        print_server_help();
        return Ok(());
    }
    let (mut args, loaded_settings_path) =
        resolve_args_with_settings(cli_args, Some(Path::new(DEFAULT_SETTINGS_FILENAME)))?;
    if let Some(settings_path) = &loaded_settings_path {
        println!("Loaded server settings from {}", settings_path.display());
    }

    let loaded_packs = if let Some(dir) = &args.pack_dir {
        vec![load_pack_concurrent(dir)?]
    } else {
        load_packs_from_dir("packs")?
    };

    let loaded_from_save = args.save_path.as_ref().is_some_and(|p| p.exists());
    // Fresh worlds without an explicit seed pick a random seed rather than the static default.
    if !args.seed_explicit && !loaded_from_save {
        if let Some(rand_seed) = parse_world_seed_str("random") {
            args.seed = rand_seed;
        }
    }

    let mut engine = if let Some(save_path) = &args.save_path {
        if save_path.exists() {
            let snap = SaveSnapshot::load_from_file(save_path)?;
            if (args.seed_explicit && snap.world_seed != args.seed)
                || (args.ceiling_explicit && snap.world_ceiling != args.world_ceiling)
            {
                eprintln!(
                    "Warning: {} already exists with seed={} ceiling={}; ignoring CLI/settings seed/world-ceiling (use a new --save path or omit --save to generate a fresh world).",
                    save_path.display(),
                    snap.world_seed,
                    format_world_ceiling(snap.world_ceiling),
                );
            }
            println!(
                "Restored server world from {} (tick {}, seed={}, ceiling={})",
                save_path.display(),
                snap.tick_count,
                snap.world_seed,
                format_world_ceiling(snap.world_ceiling),
            );
            let mut restored = snap.into_engine_full();
            if args.weather_overridden {
                restored.set_weather_settings(args.weather_settings, false);
            }
            restored
        } else {
            let mut created = SimulationEngine::new_with_config(
                args.seed,
                args.world_ceiling,
                TickConfig::default(),
            );
            created.set_weather_settings(args.weather_settings, true);
            created
        }
    } else {
        let mut created =
            SimulationEngine::new_with_config(args.seed, args.world_ceiling, TickConfig::default());
        created.set_weather_settings(args.weather_settings, true);
        created
    };
    println!(
        "Weather Config: duration={}..{}s, change_freq={:.2}x, disaster_freq={:.2}x, disaster_cooldown={}s",
        engine.weather_settings.min_duration_secs,
        engine.weather_settings.max_duration_secs,
        engine.weather_settings.change_frequency,
        engine.weather_settings.disaster_frequency,
        engine.weather_settings.disaster_cooldown_secs,
    );

    for pack in loaded_packs {
        let pack_id = pack
            .manifest
            .as_ref()
            .map(|m| m.id.clone())
            .unwrap_or_else(|| "unnamed".into());
        println!(
            "Loaded pack '{}' ({} items, {} biomes, {} kin, {} recipes, {} crops)",
            pack_id,
            pack.items.len(),
            pack.biomes.len(),
            pack.kin.len(),
            pack.recipes.len(),
            pack.crops.len()
        );
        engine.register_pack(pack);
        SaveSnapshot::sync_pack_overrides(&mut engine);
    }

    let server_packs: Vec<(String, String)> = engine
        .packs
        .iter()
        .map(|p| {
            if let Some(m) = &p.manifest {
                (m.id.clone(), m.version.clone())
            } else {
                let id = p
                    .root_dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unnamed")
                    .to_string();
                (id, "0.0.0".to_string())
            }
        })
        .collect();

    // Ensure the immediate spawn area is available synchronously before priming/entities.
    engine.ensure_chunks_around(0, 0, args.chunk_radius);
    if args.pregen_chunks > 0 {
        let t0 = Instant::now();
        let primed = prime_world_chunks(&mut engine, args.pregen_chunks);
        if primed > 0 {
            println!(
                "Primed world: pre-generated {} chunks (total loaded: {}) in {:.2}s",
                primed,
                engine.chunks.len(),
                t0.elapsed().as_secs_f32()
            );
        }
    }
    engine.seed_starter_outpost_entities();

    let run_ahead = RunAheadWorldGen::new(
        engine.world_seed,
        engine.world_ceiling,
        engine.pack_biomes.clone(),
        args.worldgen_workers,
    );
    let mut rle_cache: HashMap<(i32, i32), Arc<Vec<(u16, u16)>>> = HashMap::new();
    // Tracks chunks queued in `RunAheadWorldGen` by `tier + 1` so higher-urgency requests
    // can upgrade an in-flight chunk without duplicating lower-tier work.
    let mut in_flight_gen: HashMap<(i32, i32), u8> = HashMap::new();
    // Chunks whose RLE payload changed (water/seasonal/debug) and need full re-broadcast.
    let mut dirty_broadcasts: BTreeSet<(i32, i32)> = BTreeSet::new();

    println!(
        "World Gen: seed={} ceiling={} | Generated {} chunks (radius {}), {} force-field emitters, {} crop plots, {} wild Kin (run-ahead workers={})",
        engine.world_seed,
        format_world_ceiling(engine.world_ceiling),
        engine.chunks.len(),
        args.chunk_radius,
        engine.force_fields.len(),
        engine.crop_plots.len(),
        engine.wild_kin.len(),
        run_ahead.worker_count
    );

    let listener = TcpListener::bind(&args.bind_addr)?;
    let server_identity = Arc::new(load_or_create_server_identity(args.save_path.as_deref()));
    let auth_path = player_auth_path(args.save_path.as_deref());
    let mut player_auth_hashes = load_player_auth_hashes(&auth_path);
    println!(
        "Aetherwork server listening on {} (identity fp: {})",
        listener.local_addr()?,
        server_identity.fingerprint()
    );

    let conn_tracker = Arc::new(Mutex::new(ConnectionTracker {
        total: 0,
        handshakes_in_flight: 0,
        per_ip: HashMap::new(),
    }));
    let (event_tx, event_rx): (Sender<NetEvent>, Receiver<NetEvent>) = mpsc::channel();
    let accept_tx = event_tx.clone();
    let accept_identity = Arc::clone(&server_identity);
    thread::Builder::new()
        .name("aetherwork-accept".into())
        .spawn(move || {
            let mut next_player_id: u64 = 1;
            for stream_res in listener.incoming() {
                match stream_res {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        let peer_ip = stream.peer_addr().ok().map(|a| a.ip());
                        let allowed = if let Ok(mut guard) = conn_tracker.lock() {
                            let ip_count = peer_ip
                                .and_then(|ip| guard.per_ip.get(&ip).copied())
                                .unwrap_or(0);
                            if guard.total >= MAX_CONCURRENT_CLIENTS
                                || guard.handshakes_in_flight >= MAX_HANDSHAKES_IN_FLIGHT
                                || ip_count >= MAX_CONNS_PER_IP
                            {
                                false
                            } else {
                                guard.total += 1;
                                guard.handshakes_in_flight += 1;
                                if let Some(ip) = peer_ip {
                                    *guard.per_ip.entry(ip).or_insert(0) += 1;
                                }
                                true
                            }
                        } else {
                            false
                        };
                        if !allowed {
                            eprintln!("Rejected connection from {peer_ip:?}: connection/handshake limit reached");
                            drop(stream);
                            continue;
                        }
                        let lease = ConnectionLease {
                            tracker: Arc::clone(&conn_tracker),
                            ip: peer_ip,
                        };
                        let hs_lease = HandshakeLease {
                            tracker: Arc::clone(&conn_tracker),
                        };
                        let id = next_player_id;
                        next_player_id += 1;
                        let tx_clone = accept_tx.clone();
                        let id_clone = Arc::clone(&accept_identity);
                        thread::Builder::new()
                            .name(format!("aetherwork-net-in-{id}"))
                            .spawn(move || {
                                handle_client_connection(
                                    id,
                                    stream,
                                    tx_clone,
                                    id_clone,
                                    lease,
                                    hs_lease,
                                )
                            })
                            .ok();
                    }
                    Err(err) => {
                        eprintln!("Accept error: {err}");
                    }
                }
            }
        })?;

    let mut clients: HashMap<u64, ClientStreamState> = HashMap::new();
    let mut snapshot_tracker = ServerSnapshotTracker::default();
    let autosave_in_flight = Arc::new(AtomicBool::new(false));
    let mut autosave_handle: Option<JoinHandle<()>> = None;
    let mut pending_disconnect_save = false;
    install_signal_handlers();
    // Fixed 20 TPS simulation cadence (50 ms per tick).
    let tick_duration = Duration::from_millis(50);
    let mut next_tick_at = Instant::now() + tick_duration;

    loop {
        if SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
            println!("Shutdown signal received; saving world and shutting down cleanly...");
            engine.snapshot_all_active_players();
            let notice = ServerMessage::Notification {
                message: "Server shutting down...".into(),
            };
            if let Some(bytes) = serialize_server_msg(&notice) {
                for client in clients.values() {
                    client.try_send_bytes(Arc::clone(&bytes));
                    client.close_socket();
                }
            } else {
                for client in clients.values() {
                    client.close_socket();
                }
            }
            if let Some(h) = autosave_handle.take() {
                let _ = h.join();
            }
            if let Some(save_path) = &args.save_path {
                match SaveSnapshot::from_engine(&engine).save_atomic(save_path) {
                    Ok(()) => println!("Saved world to {}", save_path.display()),
                    Err(err) => eprintln!("Final shutdown save failed: {err}"),
                }
            }
            break Ok(());
        }
        reap_finished_autosave(&mut autosave_handle);

        // 1. Drain completed background worldgen chunks into engine storage and RLE cache.
        while let Ok(generated) = run_ahead.result_rx.try_recv() {
            let coord = (generated.cx, generated.cz);
            in_flight_gen.remove(&coord);
            if !engine.chunks.contains_key(&coord) {
                if let Some(archived_rle) = engine.archived_chunks.get(&coord).cloned() {
                    engine.ensure_chunk(coord.0, coord.1);
                    rle_cache.insert(coord, archived_rle);
                } else {
                    engine.chunks.insert(coord, generated.chunk);
                    engine.enqueue_unstable_fluids_in_chunk(coord.0, coord.1);
                    rle_cache.insert(coord, generated.rle);
                }
            }
        }

        // 2. Process all pending inbound network events before advancing the simulation tick.
        while let Ok(ev) = event_rx.try_recv() {
            match ev {
                NetEvent::ClientConnected {
                    player_id,
                    peer,
                    tx,
                    shutdown_stream,
                } => {
                    let spawn_pos = engine.spawn_pos();
                    println!("Client #{player_id} connected from {peer} (awaiting Hello auth)");
                    clients.insert(
                        player_id,
                        ClientStreamState::new(tx, shutdown_stream, spawn_pos),
                    );
                }
                NetEvent::ClientMessage { player_id, msg } => {
                    if !matches!(msg, ClientMessage::Hello { .. } | ClientMessage::Disconnect)
                        && !clients.get(&player_id).is_some_and(|c| c.authenticated)
                    {
                        continue;
                    }
                    match msg {
                        ClientMessage::Hello {
                            player_name,
                            auth_token,
                            password,
                            loaded_packs,
                        } => {
                            if !clients.get(&player_id).is_some_and(|c| !c.authenticated) {
                                continue;
                            }
                            if let Some(expected_pw) = &args.server_password {
                                let provided_hash =
                                    sha256(password.as_deref().unwrap_or("").as_bytes());
                                let expected_hash = sha256(expected_pw.as_bytes());
                                if !constant_time_eq(&provided_hash, &expected_hash) {
                                    eprintln!(
                                        "Rejected Client #{player_id}: invalid server password"
                                    );
                                    if let Some(c) = clients.remove(&player_id) {
                                        c.send_notice_and_close(
                                            "Authentication failed: invalid server password."
                                                .into(),
                                        );
                                    }
                                    engine.players.remove(&player_id);
                                    continue;
                                }
                            }
                            let clean_name = sanitize_player_name(&player_name);
                            let auth_key = clean_name.to_ascii_lowercase();
                            let duplicate_live = engine.players.iter().any(|(&pid, p)| {
                                pid != player_id
                                    && p.name.eq_ignore_ascii_case(&clean_name)
                                    && clients.get(&pid).is_some_and(|c| c.authenticated)
                            });
                            if duplicate_live {
                                eprintln!("Rejected Client #{player_id}: player '{clean_name}' is already online");
                                if let Some(c) = clients.remove(&player_id) {
                                    c.send_notice_and_close(format!(
                                        "Player '{clean_name}' is already online."
                                    ));
                                }
                                engine.players.remove(&player_id);
                                continue;
                            }
                            if let Some(tok) =
                                auth_token.as_deref().filter(|t| !t.trim().is_empty())
                            {
                                let tok_hash = hex_encode_32(&sha256(tok.as_bytes()));
                                if let Some(stored) = player_auth_hashes.get(&auth_key) {
                                    if !constant_time_eq(stored.as_bytes(), tok_hash.as_bytes()) {
                                        eprintln!("Rejected Client #{player_id}: auth token mismatch for '{clean_name}'");
                                        if let Some(c) = clients.remove(&player_id) {
                                            c.send_notice_and_close(format!(
                                            "Authentication failed for '{clean_name}': token mismatch."
                                        ));
                                        }
                                        engine.players.remove(&player_id);
                                        continue;
                                    }
                                } else {
                                    player_auth_hashes.insert(auth_key, tok_hash);
                                    save_player_auth_hashes(&auth_path, &player_auth_hashes);
                                }
                            } else if player_auth_hashes.contains_key(&auth_key) {
                                eprintln!("Rejected Client #{player_id}: missing auth token for '{clean_name}'");
                                if let Some(c) = clients.remove(&player_id) {
                                    c.send_notice_and_close(format!(
                                        "Authentication required for '{clean_name}'."
                                    ));
                                }
                                engine.players.remove(&player_id);
                                continue;
                            }
                            let mut pack_warnings: Vec<String> = Vec::new();
                            if !loaded_packs.is_empty() {
                                let client_map: HashMap<&str, &str> = loaded_packs
                                    .iter()
                                    .map(|(id, ver)| (id.as_str(), ver.as_str()))
                                    .collect();
                                let server_map: HashMap<&str, &str> = server_packs
                                    .iter()
                                    .map(|(id, ver)| (id.as_str(), ver.as_str()))
                                    .collect();
                                let missing: Vec<String> = server_packs
                                    .iter()
                                    .filter(|(id, _)| {
                                        id != "aetherwork_base"
                                            && !client_map.contains_key(id.as_str())
                                    })
                                    .map(|(id, ver)| format!("{id}@{ver}"))
                                    .collect();
                                if !missing.is_empty() {
                                    eprintln!(
                                        "Rejected Client #{player_id}: missing server pack(s): {}",
                                        missing.join(", ")
                                    );
                                    if let Some(c) = clients.remove(&player_id) {
                                        c.send_notice_and_close(format!(
                                            "Missing required server content pack(s): {}",
                                            missing.join(", ")
                                        ));
                                    }
                                    engine.players.remove(&player_id);
                                    continue;
                                }
                                for (sid, sver) in &server_packs {
                                    if let Some(&cver) = client_map.get(sid.as_str()) {
                                        if cver != sver.as_str() {
                                            pack_warnings.push(format!(
                                                "{sid} (client {cver} vs server {sver})"
                                            ));
                                        }
                                    }
                                }
                                for (cid, cver) in &loaded_packs {
                                    if cid != "aetherwork_base"
                                        && !server_map.contains_key(cid.as_str())
                                    {
                                        pack_warnings
                                            .push(format!("extra client pack {cid}@{cver}"));
                                    }
                                }
                            }
                            if let Some(c) = clients.get_mut(&player_id) {
                                c.authenticated = true;
                            }
                            let spawn_pos = engine.spawn_pos();
                            if !engine.players.contains_key(&player_id) {
                                engine.players.insert(
                                    player_id,
                                    RemotePlayerState {
                                        id: player_id,
                                        name: clean_name.clone(),
                                        pos: spawn_pos,
                                        yaw: std::f32::consts::FRAC_PI_2,
                                        pitch: -0.15,
                                        character: engine.player_character_profile(player_id),
                                    },
                                );
                            }
                            engine.ensure_player_profile(player_id);
                            if let Some(c) = clients.get(&player_id) {
                                c.try_send_msg(ServerMessage::Welcome {
                                    player_id,
                                    world_seed: engine.world_seed,
                                    world_ceiling: engine.world_ceiling,
                                    tick: engine.tick_count,
                                    spawn_pos,
                                    loaded_packs: server_packs.clone(),
                                });
                                if !pack_warnings.is_empty() {
                                    c.try_send_msg(ServerMessage::Notification {
                                        message: format!(
                                            "Pack mismatch: {}",
                                            pack_warnings.join(", ")
                                        ),
                                    });
                                }
                            }
                            let restored = handle_client_hello(
                                player_id,
                                clean_name,
                                &mut engine,
                                &mut clients,
                                &mut rle_cache,
                                &run_ahead,
                                &mut in_flight_gen,
                                args.chunk_radius,
                                &mut snapshot_tracker,
                            );
                            if !restored {
                                if let Some(c) = clients.get_mut(&player_id) {
                                    let (spawn_cx, spawn_cz, _, _) = world_to_chunk_coord(
                                        spawn_pos[0].floor() as i32,
                                        spawn_pos[2].floor() as i32,
                                    );
                                    let r = args.chunk_radius + 1;
                                    for dz in -r..=r {
                                        for dx in -r..=r {
                                            let coord = (spawn_cx + dx, spawn_cz + dz);
                                            c.queue_chunk(coord);
                                            let dist_sq = (dx as i64) * (dx as i64)
                                                + (dz as i64) * (dz as i64);
                                            ensure_or_enqueue_chunk(
                                                &mut engine,
                                                &mut rle_cache,
                                                &run_ahead,
                                                &mut in_flight_gen,
                                                coord,
                                                2,
                                                dist_sq,
                                            );
                                        }
                                    }
                                    flush_client_pending_sends(
                                        c,
                                        &engine,
                                        &mut rle_cache,
                                        INITIAL_CONNECT_BURST,
                                    );
                                    c.try_send_msg(build_full_snapshot_msg(&engine));
                                    if let Some(sync_msg) =
                                        build_player_sync_msg(&engine, player_id)
                                    {
                                        c.try_send_msg(sync_msg);
                                    }
                                }
                            } else if let Some(c) = clients.get_mut(&player_id) {
                                flush_client_pending_sends(
                                    c,
                                    &engine,
                                    &mut rle_cache,
                                    INITIAL_CONNECT_BURST,
                                );
                            }
                        }
                        ClientMessage::Move {
                            mut pos,
                            yaw,
                            pitch,
                        } => {
                            if pos.iter().all(|v| v.is_finite() && v.abs() <= 100_000.0)
                                && yaw.is_finite()
                                && pitch.is_finite()
                            {
                                pos[1] = pos[1].clamp(0.0, CHUNK_SIZE_Y as f32);
                                let is_creative = engine
                                    .player_modes
                                    .get(&player_id)
                                    .is_some_and(|m| *m == engine_core::GameMode::Creative);
                                let mut accept_move = true;
                                if !is_creative {
                                    if let Some(client) = clients.get(&player_id) {
                                        let dx = pos[0] - client.last_pos[0];
                                        let dy = pos[1] - client.last_pos[1];
                                        let dz = pos[2] - client.last_pos[2];
                                        let step = (dx * dx + dy * dy + dz * dz).sqrt();
                                        if step > MAX_SURVIVAL_MOVE_STEP {
                                            accept_move = false;
                                            let keep_pitch = engine
                                                .players
                                                .get(&player_id)
                                                .map(|p| p.pitch)
                                                .unwrap_or(0.0);
                                            client.try_send_msg(ServerMessage::SetPlayerPose {
                                                pos: client.last_pos,
                                                yaw: client.yaw,
                                                pitch: keep_pitch,
                                                notice: Some("Movement clamped by server.".into()),
                                            });
                                        }
                                    }
                                }
                                if accept_move {
                                    let clamped_pitch = pitch.clamp(
                                        -std::f32::consts::FRAC_PI_2,
                                        std::f32::consts::FRAC_PI_2,
                                    );
                                    if let Some(p) = engine.players.get_mut(&player_id) {
                                        p.pos = pos;
                                        p.yaw = yaw;
                                        p.pitch = clamped_pitch;
                                    }
                                    if let Some(client) = clients.get_mut(&player_id) {
                                        client.update_motion(pos, yaw);
                                    }
                                }
                            }
                        }
                        ClientMessage::RequestChunks { coords } => {
                            if let Some(client) = clients.get_mut(&player_id) {
                                let (pcx, pcz, _, _) = world_to_chunk_coord(
                                    client.last_pos[0].floor() as i32,
                                    client.last_pos[2].floor() as i32,
                                );
                                let max_r = (args.chunk_radius + 8) as i64;
                                for (cx, cz) in
                                    coords.into_iter().take(MAX_REQUESTED_CHUNKS_PER_MSG)
                                {
                                    let dx = (cx as i64) - (pcx as i64);
                                    let dz = (cz as i64) - (pcz as i64);
                                    if dx.abs() > max_r || dz.abs() > max_r {
                                        continue;
                                    }
                                    let coord = (cx, cz);
                                    client.queue_requested_chunk(coord);
                                    ensure_or_enqueue_chunk(
                                        &mut engine,
                                        &mut rle_cache,
                                        &run_ahead,
                                        &mut in_flight_gen,
                                        coord,
                                        3,
                                        dx * dx + dz * dz,
                                    );
                                }
                            }
                        }
                        ClientMessage::BreakOrHarvestBlock { x, y, z } => {
                            let in_reach = clients.get(&player_id).is_some_and(|c| {
                                let dx = (x as f32 + 0.5) - c.last_pos[0];
                                let dy = (y as f32 + 0.5) - c.last_pos[1];
                                let dz = (z as f32 + 0.5) - c.last_pos[2];
                                dx * dx + dy * dy + dz * dz <= MAX_BLOCK_REACH_SQ
                            });
                            if in_reach {
                                let prev_seasonal_dirty = engine.seasonal_dirty_chunks.clone();
                                let prev_delta_len = engine.dirty_block_updates.len();
                                if let Some(coord) =
                                    engine.harvest_or_break_block(player_id, x, y, z)
                                {
                                    let felled_events = engine.drain_pending_falling_plants();
                                    if felled_events.is_empty() {
                                        rle_cache.remove(&coord);
                                        let actual_bid = engine.get_block(x, y, z);
                                        let upd = ServerMessage::BlockUpdated {
                                            x,
                                            y,
                                            z,
                                            block_id: actual_bid,
                                        };
                                        if let Some(bytes) = serialize_server_msg(&upd) {
                                            for c in clients.values() {
                                                if c.authenticated && c.sent_chunks.contains(&coord)
                                                {
                                                    c.try_send_bytes(Arc::clone(&bytes));
                                                }
                                            }
                                        }
                                    } else {
                                        // `PlantFelled` already carries the exact block list; suppress
                                        // duplicate full-chunk RLE resends while keeping `rle_cache` clean.
                                        rle_cache.remove(&coord);
                                        let added_dirty: Vec<(i32, i32)> = engine
                                            .seasonal_dirty_chunks
                                            .difference(&prev_seasonal_dirty)
                                            .copied()
                                            .collect();
                                        for dirty_c in added_dirty {
                                            rle_cache.remove(&dirty_c);
                                            engine.seasonal_dirty_chunks.remove(&dirty_c);
                                        }
                                        engine.dirty_block_updates.truncate(prev_delta_len);
                                        for ev in felled_events {
                                            let px = ev.pivot[0].floor() as i32;
                                            let pz = ev.pivot[2].floor() as i32;
                                            let mut ev_chunks = HashSet::new();
                                            ev_chunks.insert(coord);
                                            for blk in &ev.blocks {
                                                let (bcx, bcz, _, _) = world_to_chunk_coord(
                                                    px + i32::from(blk.dx),
                                                    pz + i32::from(blk.dz),
                                                );
                                                rle_cache.remove(&(bcx, bcz));
                                                ev_chunks.insert((bcx, bcz));
                                            }
                                            let msg = ServerMessage::PlantFelled(ev);
                                            if let Some(bytes) = serialize_server_msg(&msg) {
                                                for c in clients.values() {
                                                    if c.authenticated
                                                        && ev_chunks
                                                            .iter()
                                                            .any(|cc| c.sent_chunks.contains(cc))
                                                    {
                                                        c.try_send_bytes(Arc::clone(&bytes));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(msg) = engine.take_player_feedback(player_id) {
                                if let Some(client) = clients.get(&player_id) {
                                    client
                                        .try_send_msg(ServerMessage::Notification { message: msg });
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::PlaceSelected { x, y, z } => {
                            let in_reach = clients.get(&player_id).is_some_and(|c| {
                                let dx = (x as f32 + 0.5) - c.last_pos[0];
                                let dy = (y as f32 + 0.5) - c.last_pos[1];
                                let dz = (z as f32 + 0.5) - c.last_pos[2];
                                dx * dx + dy * dy + dz * dz <= MAX_BLOCK_REACH_SQ
                            });
                            if in_reach {
                                if let Some(coord) = engine.place_selected_item(player_id, x, y, z)
                                {
                                    rle_cache.remove(&coord);
                                    let block_id = engine.get_block(x, y, z);
                                    let upd = ServerMessage::BlockUpdated { x, y, z, block_id };
                                    if let Some(bytes) = serialize_server_msg(&upd) {
                                        for c in clients.values() {
                                            if c.authenticated && c.sent_chunks.contains(&coord) {
                                                c.try_send_bytes(Arc::clone(&bytes));
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(msg) = engine.take_player_feedback(player_id) {
                                if let Some(client) = clients.get(&player_id) {
                                    client
                                        .try_send_msg(ServerMessage::Notification { message: msg });
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::UseSelectedItem => {
                            let message = match engine.use_selected_item_self(player_id) {
                                Ok(m) | Err(m) => m,
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::UseQuickHeal => {
                            let message = match engine.use_first_healing_item(player_id) {
                                Ok(m) | Err(m) => m,
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::AttackWildKin { wild_kin_id } => {
                            let in_reach = clients.get(&player_id).is_some_and(|c| {
                                engine
                                    .wild_kin
                                    .iter()
                                    .find(|k| k.id == wild_kin_id)
                                    .is_some_and(|k| {
                                        let dx = k.pos[0] - c.last_pos[0];
                                        let dy = k.pos[1] - c.last_pos[1];
                                        let dz = k.pos[2] - c.last_pos[2];
                                        dx * dx + dy * dy + dz * dz <= MAX_KIN_REACH_SQ
                                    })
                            });
                            let message = if !in_reach {
                                "Target wild Kin is out of reach.".to_string()
                            } else {
                                match engine.melee_attack_wild_kin(player_id, wild_kin_id) {
                                    Ok(m) | Err(m) => m,
                                }
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::SelectHotbar { slot } => {
                            engine.ensure_player_profile(player_id);
                            if let Some(inv) = engine.player_inventories.get_mut(&player_id) {
                                inv.select_hotbar(slot);
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::InventorySwapOrMerge { from, to } => {
                            engine.ensure_player_profile(player_id);
                            if engine.can_transfer_inventory_slots(player_id, from, to, false) {
                                if let Some(inv) = engine.player_inventories.get_mut(&player_id) {
                                    inv.swap_or_merge_slots(from, to);
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::InventoryMoveOne { from, to } => {
                            engine.ensure_player_profile(player_id);
                            if engine.can_transfer_inventory_slots(player_id, from, to, true) {
                                if let Some(inv) = engine.player_inventories.get_mut(&player_id) {
                                    inv.move_one_between_slots(from, to);
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::CraftRecipe { recipe_id } => {
                            let res = engine.craft_recipe(player_id, &recipe_id);
                            let message = match res {
                                Ok(ok_msg) => ok_msg,
                                Err(err_msg) => err_msg,
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::CraftFromGrid => {
                            let res = engine.craft_from_grid(player_id);
                            let message = match res {
                                Ok(ok_msg) => ok_msg,
                                Err(err_msg) => err_msg,
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::ClearCraftGrid => {
                            engine.clear_craft_grid(player_id);
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::LoadRecipeToGrid { recipe_id } => {
                            let (Ok(message) | Err(message)) =
                                engine.load_recipe_into_grid(player_id, &recipe_id);
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::StartEncounter { wild_kin_id } => {
                            let in_reach = engine
                                .wild_kin
                                .iter()
                                .find(|k| k.id == wild_kin_id)
                                .zip(clients.get(&player_id))
                                .is_some_and(|(k, c)| {
                                    let dx = k.pos[0] - c.last_pos[0];
                                    let dy = k.pos[1] - c.last_pos[1];
                                    let dz = k.pos[2] - c.last_pos[2];
                                    dx * dx + dy * dy + dz * dz <= MAX_KIN_REACH_SQ
                                });
                            if !in_reach {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target wild Kin is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.start_encounter(player_id, wild_kin_id) {
                                Ok(enc) => {
                                    let lines = enc.last_log.clone();
                                    let outcome = enc.outcome;
                                    println!(
                                        "Client #{player_id} engaged wild {} (id={wild_kin_id})",
                                        enc.enemy_kin.name
                                    );
                                    if let Some(client) = clients.get(&player_id) {
                                        client.try_send_msg(ServerMessage::EncounterLog {
                                            lines,
                                            outcome,
                                        });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::BattleAction { action } => {
                            match engine.step_encounter_action(player_id, action) {
                                Ok(enc) => {
                                    if enc.outcome != EncounterOutcome::Ongoing {
                                        println!(
                                            "Client #{player_id} encounter vs {} ended: {:?}",
                                            enc.enemy_kin.name, enc.outcome
                                        );
                                    }
                                    if let Some(client) = clients.get(&player_id) {
                                        client.try_send_msg(ServerMessage::EncounterLog {
                                            lines: enc.last_log,
                                            outcome: enc.outcome,
                                        });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::AssignKinAugment { kin_index } => {
                            match engine.assign_kin_augment(player_id, kin_index) {
                                Ok(aug) => {
                                    let message = format!(
                                        "Assigned {} ({:?} +{:.0}%) to outpost",
                                        aug.species_id,
                                        aug.kind,
                                        aug.magnitude * 100.0
                                    );
                                    println!("Client #{player_id}: {message}");
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::ToggleKinAugment { kin_index } => {
                            match engine.toggle_kin_augment(player_id, kin_index) {
                                Ok((_, message)) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::SwapKinRosterSlots {
                            from_index,
                            to_index,
                        } => match engine.swap_kin_roster_slots(player_id, from_index, to_index) {
                            Ok(message) => {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification { message });
                                }
                                send_player_sync(&engine, &clients, player_id);
                            }
                            Err(message) => {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification { message });
                                }
                            }
                        },
                        ClientMessage::TogglePartnerSummon => {
                            match engine.toggle_partner_summon(player_id) {
                                Ok((_, message)) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::ToggleMountKin => {
                            match engine.toggle_mount_partner(player_id) {
                                Ok((_, message)) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::InteractPartner => {
                            match engine.interact_partner(player_id) {
                                Ok(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::SetActivePartner { roster_index } => {
                            match engine.set_active_partner(player_id, roster_index) {
                                Ok(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                    send_player_sync(&engine, &clients, player_id);
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::SetCharacterProfile {
                            profile,
                            grant_class_kit,
                        } => {
                            let allow_kit = if grant_class_kit {
                                let player_name = engine
                                    .players
                                    .get(&player_id)
                                    .map(|p| p.name.clone())
                                    .unwrap_or_default();
                                let granted = engine.mark_starter_kit_granted(&player_name);
                                if granted {
                                    if let Some(client) = clients.get_mut(&player_id) {
                                        client.granted_starter_kit = true;
                                    }
                                }
                                granted
                            } else {
                                false
                            };
                            let message =
                                engine.set_player_character(player_id, profile, allow_kit);
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::DebugCommand { cmd } => {
                            if !args.allow_debug_commands {
                                eprintln!(
                                    "Blocked unauthorized DebugCommand from Client #{player_id}"
                                );
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                    message: "Debug commands are disabled on this server (start with --allow-debug to enable).".into(),
                                });
                                }
                                continue;
                            }
                            let is_tp_pose = matches!(
                                cmd,
                                engine_core::DebugCommand::TeleportSpawn
                                    | engine_core::DebugCommand::TeleportTo { .. }
                            );
                            let pos = engine
                                .players
                                .get(&player_id)
                                .map(|p| p.pos)
                                .unwrap_or_else(|| engine.spawn_pos());
                            let message = match engine.execute_debug_command(player_id, pos, cmd) {
                                Ok(ok_msg) => ok_msg,
                                Err(err_msg) => err_msg,
                            };
                            println!("Client #{player_id} [Debug]: {message}");
                            if is_tp_pose {
                                let (dest, yaw, pitch) = engine
                                    .players
                                    .get(&player_id)
                                    .map(|p| (p.pos, p.yaw, p.pitch))
                                    .unwrap_or_else(|| {
                                        (engine.spawn_pos(), std::f32::consts::FRAC_PI_2, -0.15)
                                    });
                                if let Some(client) = clients.get_mut(&player_id) {
                                    queue_chunks_for_pose(
                                        client,
                                        &mut engine,
                                        &mut rle_cache,
                                        &run_ahead,
                                        &mut in_flight_gen,
                                        dest,
                                        yaw,
                                        args.chunk_radius,
                                    );
                                    client.try_send_msg(ServerMessage::SetPlayerPose {
                                        pos: dest,
                                        yaw,
                                        pitch,
                                        notice: None,
                                    });
                                }
                            }
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            let dirty: Vec<(i32, i32)> =
                                std::mem::take(&mut engine.seasonal_dirty_chunks)
                                    .into_iter()
                                    .collect();
                            for coord in dirty {
                                rle_cache.remove(&coord);
                                if !clients.is_empty() {
                                    dirty_broadcasts.insert(coord);
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::SetConveyorLiftHeight { pos, height } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.set_conveyor_lift_height(pos, height) {
                                Ok(h) => {
                                    let (cx, cz, _, _) =
                                        engine_core::world_to_chunk_coord(pos.x, pos.z);
                                    rle_cache.remove(&(cx, cz));
                                    if let Some(client) = clients.get(&player_id) {
                                        client.try_send_msg(ServerMessage::Notification {
                                            message: format!("Conveyor Lift height set to {h}m"),
                                        });
                                    }
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::SetFoodOvenParams {
                            pos,
                            target_temp_c,
                            belt_speed,
                        } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.set_food_oven_params(pos, target_temp_c, belt_speed) {
                                Ok(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::SetFoodOvenOrientation {
                            pos,
                            axis,
                            dir_sign,
                        } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            engine.set_food_oven_orientation(pos, axis, dir_sign);
                            let (cx, cz, _, _) = engine_core::world_to_chunk_coord(pos.x, pos.z);
                            rle_cache.remove(&(cx, cz));
                        }
                        ClientMessage::InteractFoodOven { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.interact_with_food_oven(player_id, pos) {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::SetKineticBlockAxis { pos, axis } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            engine.set_kinetic_block_axis(pos, axis);
                        }
                        ClientMessage::InteractSteamBlock { pos }
                        | ClientMessage::InteractKineticBlock { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.interact_with_kinetic_block(player_id, pos) {
                                Ok(message) | Err(message) => {
                                    let (cx, cz, _, _) =
                                        engine_core::world_to_chunk_coord(pos.x, pos.z);
                                    rle_cache.remove(&(cx, cz));
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::InteractBelt { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.interact_with_belt(player_id, pos) {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::ChestDeposit { pos, player_slot } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target chest is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.chest_deposit_slot(player_id, pos, player_slot) {
                                Ok(Some(message)) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                                Ok(None) => {}
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::ChestWithdraw { pos, chest_slot } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target chest is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.chest_withdraw_slot(player_id, pos, chest_slot) {
                                Ok(Some(message)) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                                Ok(None) => {}
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::ChestUpgrade { pos, kit_item_id } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target chest is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            let res = match kit_item_id {
                                Some(ref kit) => engine.upgrade_chest_with_kit(player_id, pos, kit),
                                None => engine.upgrade_chest_at(player_id, pos),
                            };
                            match res {
                                Ok(next_tier) => {
                                    let (cx, cz, _, _) =
                                        engine_core::world_to_chunk_coord(pos.x, pos.z);
                                    rle_cache.remove(&(cx, cz));
                                    let block_id = engine.get_block(pos.x, pos.y, pos.z);
                                    broadcast(
                                        &clients,
                                        &ServerMessage::BlockUpdated {
                                            x: pos.x,
                                            y: pos.y,
                                            z: pos.z,
                                            block_id,
                                        },
                                    );
                                    if let Some(client) = clients.get(&player_id) {
                                        client.try_send_msg(ServerMessage::Notification {
                                            message: format!(
                                                "Upgraded chest to {} ({} slots)!",
                                                next_tier.display_name(),
                                                next_tier.slot_count()
                                            ),
                                        });
                                    }
                                }
                                Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::InteractFurnace { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target furnace is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.interact_with_furnace(player_id, pos) {
                                Ok(Some(message)) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                                Ok(None) => {}
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::StartFurnaceRecipe { pos, recipe_id } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target furnace is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.start_furnace_recipe(player_id, pos, &recipe_id) {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::StartFurnaceFromGrid { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target furnace is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            if let Some(message) =
                                engine.try_start_furnace_from_grid(player_id, pos)
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification { message });
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::UseHealingCrystal => {
                            let near_crystal = clients.get(&player_id).is_some_and(|c| {
                                engine
                                    .healing_crystals
                                    .iter()
                                    .any(|&p| block_within_reach(c, p))
                            });
                            if near_crystal {
                                let message = match engine.heal_party_from_crystal(player_id) {
                                    Ok(_) => "Healing Crystal restored your party Kin!".to_string(),
                                    Err(err) => err,
                                };
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification { message });
                                }
                                send_player_sync(&engine, &clients, player_id);
                            } else if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification {
                                    message: "No Healing Crystal within reach.".to_string(),
                                });
                            }
                        }
                        ClientMessage::UseVitalitySalvePartner => {
                            match engine.heal_active_partner_with_salve(player_id) {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::UseVitalitySalveWildKin { wild_kin_id } => {
                            let in_reach = clients.get(&player_id).is_some_and(|c| {
                                engine
                                    .wild_kin
                                    .iter()
                                    .find(|k| k.id == wild_kin_id)
                                    .is_some_and(|k| {
                                        let dx = k.pos[0] - c.last_pos[0];
                                        let dy = k.pos[1] - c.last_pos[1];
                                        let dz = k.pos[2] - c.last_pos[2];
                                        dx * dx + dy * dy + dz * dz <= MAX_KIN_REACH_SQ
                                    })
                            });
                            let message = if !in_reach {
                                "Target wild Kin is out of reach.".to_string()
                            } else {
                                match engine.heal_wild_kin_with_salve(player_id, wild_kin_id) {
                                    Ok(m) | Err(m) => m,
                                }
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::UseVitalitySalveRoster { roster_index } => {
                            match engine.heal_kin_with_salve(player_id, roster_index) {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::ScanWildKin { wild_kin_id } => {
                            let in_reach = clients.get(&player_id).is_some_and(|c| {
                                engine
                                    .wild_kin
                                    .iter()
                                    .find(|k| k.id == wild_kin_id)
                                    .is_some_and(|k| {
                                        let dx = k.pos[0] - c.last_pos[0];
                                        let dy = k.pos[1] - c.last_pos[1];
                                        let dz = k.pos[2] - c.last_pos[2];
                                        dx * dx + dy * dy + dz * dz <= MAX_KIN_REACH_SQ
                                    })
                            });
                            let message = if !in_reach {
                                "Target wild Kin is out of reach.".to_string()
                            } else {
                                match engine.scan_wild_kin(player_id, wild_kin_id) {
                                    Ok((_, m)) | Err(m) => m,
                                }
                            };
                            if let Some(client) = clients.get(&player_id) {
                                client.try_send_msg(ServerMessage::Notification { message });
                            }
                            send_player_sync(&engine, &clients, player_id);
                        }
                        ClientMessage::SetPipeFittingDir { pos, dir } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            engine.set_pipe_fitting_dir(pos, dir);
                        }
                        ClientMessage::RotatePipeFitting { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            match engine.rotate_pipe_fitting(pos) {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::ReverseKineticFlow { pos } => {
                            if !clients
                                .get(&player_id)
                                .is_some_and(|c| block_within_reach(c, pos))
                            {
                                if let Some(client) = clients.get(&player_id) {
                                    client.try_send_msg(ServerMessage::Notification {
                                        message: "Target block is out of reach.".to_string(),
                                    });
                                }
                                continue;
                            }
                            let res = if engine.get_block(pos.x, pos.y, pos.z)
                                == engine_core::BLOCK_CONVEYOR_LIFT
                            {
                                engine.reverse_conveyor_lift_direction(pos)
                            } else {
                                engine.reverse_belt_direction(pos)
                            };
                            match res {
                                Ok(message) | Err(message) => {
                                    if let Some(client) = clients.get(&player_id) {
                                        client
                                            .try_send_msg(ServerMessage::Notification { message });
                                    }
                                }
                            }
                        }
                        ClientMessage::Disconnect => {
                            engine.snapshot_active_player(player_id);
                        }
                    }
                }
                NetEvent::ClientDisconnected { player_id } => {
                    let was_authenticated =
                        clients.remove(&player_id).is_some_and(|c| c.authenticated);
                    if was_authenticated {
                        engine.snapshot_active_player(player_id);
                    }
                    engine.cleanup_disconnected_player(player_id);
                    println!("Client #{player_id} disconnected");
                    if was_authenticated && args.save_path.is_some() {
                        pending_disconnect_save = true;
                    }
                }
            }
        }

        // Enforce a 10-second pre-Hello authentication deadline on idle connections.
        let unauth_expired: Vec<u64> = clients
            .iter()
            .filter(|(_, c)| {
                !c.authenticated && c.connected_at.elapsed() >= Duration::from_secs(10)
            })
            .map(|(&pid, _)| pid)
            .collect();
        for pid in unauth_expired {
            eprintln!("Disconnecting Client #{pid}: pre-Hello authentication deadline exceeded");
            if let Some(c) = clients.remove(&pid) {
                c.send_notice_and_close("Authentication timed out.".into());
            }
            engine.players.remove(&pid);
        }

        // 3. Advance simulation by one 50 ms tick and forward player-facing events/syncs.
        let prev_event_len = engine.events.len();
        let prev_health: Vec<(u64, u32, u32)> = clients
            .iter()
            .filter(|(_, c)| c.authenticated)
            .map(|(&pid, _)| {
                let h = engine.player_health_state(pid);
                (pid, h.hp.to_bits(), h.shield_hp.to_bits())
            })
            .collect();
        engine.step_single_tick();
        if !engine.dirty_inventory_players.is_empty() && !clients.is_empty() {
            let dirty_pids: Vec<u64> = std::mem::take(&mut engine.dirty_inventory_players)
                .into_iter()
                .collect();
            for pid in dirty_pids {
                send_player_sync(&engine, &clients, pid);
                if let Some(msg) = engine.take_player_feedback(pid) {
                    if let Some(client) = clients.get(&pid) {
                        client.try_send_msg(ServerMessage::Notification { message: msg });
                    }
                }
            }
        } else {
            engine.dirty_inventory_players.clear();
        }
        for (pid, prev_hp, prev_sh) in prev_health {
            let h = engine.player_health_state(pid);
            if h.hp.to_bits() != prev_hp || h.shield_hp.to_bits() != prev_sh {
                send_player_sync(&engine, &clients, pid);
            }
        }
        if !engine.last_player_feedback.is_empty() {
            let pending_fb = std::mem::take(&mut engine.last_player_feedback);
            for (pid, message) in pending_fb {
                if let Some(client) = clients.get(&pid) {
                    client.try_send_msg(ServerMessage::Notification { message });
                }
            }
        }
        if engine.events.len() > prev_event_len && !clients.is_empty() {
            let mut sync_pids: Vec<u64> = Vec::new();
            let mut respawned_pids: Vec<u64> = Vec::new();
            for ev in &engine.events[prev_event_len..] {
                match ev {
                    engine_core::SimEvent::PlayerDamaged {
                        player_id,
                        amount,
                        source,
                        ..
                    } => {
                        sync_pids.push(*player_id);
                        if let Some(client) = clients.get(player_id) {
                            client.try_send_msg(ServerMessage::Notification {
                                message: format!("Hit by {source} for {amount:.0} dmg!"),
                            });
                        }
                    }
                    engine_core::SimEvent::PlayerRespawned { player_id, .. } => {
                        sync_pids.push(*player_id);
                        respawned_pids.push(*player_id);
                    }
                    _ => {}
                }
            }
            for pid in respawned_pids {
                handle_player_respawn_sync(
                    pid,
                    &mut engine,
                    &mut clients,
                    &mut rle_cache,
                    &run_ahead,
                    &mut in_flight_gen,
                    args.chunk_radius,
                );
            }
            sync_pids.sort_unstable();
            sync_pids.dedup();
            for pid in sync_pids {
                send_player_sync(&engine, &clients, pid);
            }
        }
        // Bound the retained simulation event log so long-running servers don't grow unboundedly.
        if engine.events.len() > 256 {
            let drain_n = engine.events.len() - 128;
            engine.events.drain(..drain_n);
        }

        // 4. Refill background worldgen queue ahead of moving players (throttled to every 4 ticks).
        if engine.tick_count % 4 == 0 {
            schedule_predictive_run_ahead(
                &mut engine,
                &clients,
                &mut rle_cache,
                &run_ahead,
                &mut in_flight_gen,
                args.chunk_radius,
            );
        }

        // 5. Replicate world mutations (batched block deltas or full chunk RLEs) and stream chunks.
        let water_dirty = std::mem::take(&mut engine.water_dirty_chunks);
        let seasonal_dirty = std::mem::take(&mut engine.seasonal_dirty_chunks);
        let block_deltas = std::mem::take(&mut engine.dirty_block_updates);
        let deltas_overflow = std::mem::replace(&mut engine.dirty_block_updates_overflow, false);

        let all_dirty_chunks =
            collect_dirty_chunk_coords(&water_dirty, &seasonal_dirty, &block_deltas);

        if !clients.is_empty() {
            // Fast path: if block deltas didn't overflow, send one `BlockUpdated` or batched
            // `BlocksUpdated` per chunk with <= 16 changed blocks; otherwise queue a full RLE resend.
            if !deltas_overflow && !block_deltas.is_empty() {
                let mut per_chunk: HashMap<(i32, i32), Vec<(i32, i32, i32, u16)>> = HashMap::new();
                for (wx, wy, wz, bid) in block_deltas {
                    let (cx, cz, _, _) = world_to_chunk_coord(wx, wz);
                    per_chunk
                        .entry((cx, cz))
                        .or_default()
                        .push((wx, wy, wz, bid));
                }

                for coord in all_dirty_chunks {
                    rle_cache.remove(&coord);
                    if let Some(updates) = per_chunk.get(&coord) {
                        if updates.len() <= 16 {
                            let msg = if updates.len() == 1 {
                                let (x, y, z, block_id) = updates[0];
                                ServerMessage::BlockUpdated { x, y, z, block_id }
                            } else {
                                ServerMessage::BlocksUpdated {
                                    updates: updates.clone(),
                                }
                            };
                            if clients
                                .values()
                                .any(|c| c.authenticated && c.sent_chunks.contains(&coord))
                            {
                                if let Some(bytes) = serialize_server_msg(&msg) {
                                    for client in clients.values() {
                                        if client.authenticated
                                            && client.sent_chunks.contains(&coord)
                                        {
                                            client.try_send_bytes(Arc::clone(&bytes));
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    dirty_broadcasts.insert(coord);
                }
            } else {
                for coord in all_dirty_chunks {
                    rle_cache.remove(&coord);
                    dirty_broadcasts.insert(coord);
                }
            }

            // Cap full-chunk dirty re-broadcasts to 12 per tick to avoid network spikes.
            if !dirty_broadcasts.is_empty() {
                let batch: Vec<(i32, i32)> = dirty_broadcasts.iter().copied().take(12).collect();
                for coord in batch {
                    dirty_broadcasts.remove(&coord);
                    if clients
                        .values()
                        .any(|c| c.authenticated && c.sent_chunks.contains(&coord))
                    {
                        if let Some(rle) = get_or_encode_rle(&engine, &mut rle_cache, coord) {
                            let msg = ServerMessage::ChunkData {
                                cx: coord.0,
                                cz: coord.1,
                                rle_blocks: (*rle).clone(),
                            };
                            if let Some(bytes) = serialize_server_msg(&msg) {
                                for client in clients.values() {
                                    if client.authenticated && client.sent_chunks.contains(&coord) {
                                        client.try_send_bytes(Arc::clone(&bytes));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for client in clients.values_mut() {
                flush_client_pending_sends(
                    client,
                    &engine,
                    &mut rle_cache,
                    MAX_STREAM_CHUNKS_PER_TICK_PER_CLIENT,
                );
            }

            let snap = snapshot_tracker.build_delta_snapshot(&engine);
            let snap_has_static = matches!(
                &snap,
                ServerMessage::WorldTickSnapshot {
                    static_world: Some(_),
                    ..
                }
            );
            let snap_has_factory = matches!(
                &snap,
                ServerMessage::WorldTickSnapshot {
                    factory_state: Some(_),
                    ..
                }
            );
            if clients.values().any(|c| c.authenticated) {
                if let Some(bytes) = serialize_server_msg(&snap) {
                    let mut resync_static_pids = Vec::new();
                    let mut resync_factory_pids = Vec::new();
                    for (&pid, client) in &mut clients {
                        if !client.authenticated {
                            continue;
                        }
                        if (client.needs_static_resync && !snap_has_static)
                            || (client.needs_factory_resync && !snap_has_factory)
                        {
                            let s = client
                                .needs_static_resync
                                .then(|| clone_static_world_delta(&engine));
                            let f = client
                                .needs_factory_resync
                                .then(|| clone_factory_state_delta(&engine));
                            let recovery = build_snapshot_with_deltas(&engine, s, f);
                            if client.try_send_msg(recovery) {
                                client.needs_static_resync = false;
                                client.needs_factory_resync = false;
                            }
                            continue;
                        }
                        if client.try_send_bytes(Arc::clone(&bytes)) {
                            if snap_has_static {
                                client.needs_static_resync = false;
                            }
                            if snap_has_factory {
                                client.needs_factory_resync = false;
                            }
                        } else {
                            if snap_has_static {
                                resync_static_pids.push(pid);
                            }
                            if snap_has_factory {
                                resync_factory_pids.push(pid);
                            }
                        }
                    }
                    for pid in resync_static_pids {
                        if let Some(c) = clients.get_mut(&pid) {
                            c.needs_static_resync = true;
                        }
                    }
                    for pid in resync_factory_pids {
                        if let Some(c) = clients.get_mut(&pid) {
                            c.needs_factory_resync = true;
                        }
                    }
                }
            }
        } else {
            for coord in all_dirty_chunks {
                rle_cache.remove(&coord);
            }
            dirty_broadcasts.clear();
        }

        // 6. Periodic maintenance every 200 ticks (10 seconds): evict distant chunks and prune tracking.
        if engine.tick_count % 200 == 0 {
            let keep_radius = (args.chunk_radius + 12).max(24);
            for client in clients.values_mut() {
                client.prune_distant_tracking(keep_radius);
            }
            let _ = evict_distant_server_chunks(
                &mut engine,
                &clients,
                &mut rle_cache,
                &mut dirty_broadcasts,
                keep_radius,
            );
            if rle_cache.len() > 2048 {
                if clients.is_empty() {
                    rle_cache.clear();
                } else {
                    let player_chunks: Vec<(i32, i32)> = clients
                        .values()
                        .map(|c| {
                            let (cx, cz, _, _) = world_to_chunk_coord(
                                c.last_pos[0].floor() as i32,
                                c.last_pos[2].floor() as i32,
                            );
                            (cx, cz)
                        })
                        .collect();
                    rle_cache.retain(|&(cx, cz), _| {
                        player_chunks.iter().any(|&(pcx, pcz)| {
                            (cx - pcx).abs().max((cz - pcz).abs()) <= keep_radius
                        })
                    });
                }
            }
            println!(
                "[tick {}] season={:?} Y{} weather={:?} grid={:.0}W/{:.0}W bat={:.1}Wh wild_kin={} augs={} players={} chunks={} pregen_q={}",
                engine.tick_count,
                engine.calendar.current_season,
                engine.calendar.year,
                engine.weather,
                engine.electrical_supplied_w,
                engine.electrical_demand_w,
                engine.battery_stored_wh,
                engine.wild_kin.len(),
                engine.active_kin_augments.len(),
                clients.len(),
                engine.chunks.len(),
                run_ahead.pending_len()
            );
        }

        // 7. Periodic background autosave every 1,200 ticks (60 seconds), plus retry pending disconnect saves.
        if let Some(save_path) = &args.save_path {
            let need_retry = pending_disconnect_save && !autosave_in_flight.load(Ordering::Acquire);
            if need_retry || engine.tick_count % 1200 == 0 {
                reap_finished_autosave(&mut autosave_handle);
                engine.snapshot_all_active_players();
                if let Some(h) = spawn_background_autosave(
                    &engine,
                    &rle_cache,
                    save_path.clone(),
                    Arc::clone(&autosave_in_flight),
                ) {
                    autosave_handle = Some(h);
                    pending_disconnect_save = false;
                }
            }
        }

        // 8. Pace loop to 20 TPS; clamp catch-up if a tick ran >250 ms behind schedule.
        let now = Instant::now();
        if next_tick_at > now {
            thread::sleep(next_tick_at - now);
        } else if now - next_tick_at > Duration::from_millis(250) {
            next_tick_at = now;
        }
        next_tick_at += tick_duration;
    }
}

/// RAII guard that clears the `autosave_in_flight` flag even if the autosave thread panics.
struct ResetBoolOnDrop(Arc<AtomicBool>);
impl Drop for ResetBoolOnDrop {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Captures a [`SaveSnapshot`] on the main thread (persisting only modified + archived chunks,
/// reusing `rle_cache` entries where present) and writes it atomically on `aetherwork-autosave`.
///
/// Returns `None` if an autosave is already in flight or if thread spawning fails.
fn spawn_background_autosave(
    engine: &SimulationEngine,
    rle_cache: &HashMap<(i32, i32), Arc<Vec<(u16, u16)>>>,
    save_path: PathBuf,
    in_flight: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    if in_flight.swap(true, Ordering::AcqRel) {
        return None;
    }

    let mut snap = SaveSnapshot::from_engine_with_rle(engine, Vec::new());
    let mut cached_rle: Vec<(i32, i32, Arc<Vec<(u16, u16)>>)> = Vec::new();
    let mut uncached_chunks: Vec<VoxelChunk> = Vec::new();
    for (&coord, chunk) in &engine.chunks {
        if !chunk.modified {
            continue;
        }
        if let Some(rle) = rle_cache.get(&coord) {
            cached_rle.push((coord.0, coord.1, Arc::clone(rle)));
        } else {
            uncached_chunks.push(chunk.clone());
        }
    }
    let archived_rle: Vec<((i32, i32), Arc<Vec<(u16, u16)>>)> = engine
        .archived_chunks
        .iter()
        .map(|(&c, rle)| (c, Arc::clone(rle)))
        .collect();

    let thread_in_flight = Arc::clone(&in_flight);
    match thread::Builder::new()
        .name("aetherwork-autosave".into())
        .spawn(move || {
            use rayon::prelude::*;
            let _guard = ResetBoolOnDrop(thread_in_flight);
            let mut all_rle: Vec<(i32, i32, String)> =
                Vec::with_capacity(cached_rle.len() + uncached_chunks.len() + archived_rle.len());
            let cached_enc: Vec<(i32, i32, String)> = cached_rle
                .into_par_iter()
                .map(|(cx, cz, rle)| (cx, cz, SaveSnapshot::encode_rle_runs(&rle)))
                .collect();
            let uncached_enc: Vec<(i32, i32, String)> = uncached_chunks
                .into_par_iter()
                .map(|chunk| {
                    (
                        chunk.cx,
                        chunk.cz,
                        SaveSnapshot::encode_rle_runs(&chunk.encode_rle()),
                    )
                })
                .collect();
            all_rle.extend(cached_enc);
            all_rle.extend(uncached_enc);
            SaveSnapshot::merge_archived_rle(&mut all_rle, &archived_rle);
            all_rle.sort_unstable_by_key(|(cx, cz, _)| (*cx, *cz));
            snap.rle_chunks = all_rle;
            if let Err(err) = snap.save_atomic(&save_path) {
                eprintln!("Autosave failed: {err}");
            }
        }) {
        Ok(handle) => Some(handle),
        Err(err) => {
            in_flight.store(false, Ordering::Release);
            eprintln!("Failed spawning autosave thread: {err}");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{builtin_biomes, BLOCK_STORM_SLATE};
    use std::collections::BTreeSet;

    fn recv_server_msg(rx: &Receiver<OutboundFrame>) -> Option<ServerMessage> {
        match rx.try_recv().ok()? {
            OutboundFrame::Message(msg) => Some(*msg),
            OutboundFrame::PreSerialized(bytes) => serde_json::from_slice(&bytes).ok(),
        }
    }

    #[test]
    fn pregen_queue_prioritizes_urgent_requests_over_predictive_and_background() {
        let mut q = PregenQueueState::new();
        assert!(q.enqueue(5, 5, 0, 10));
        assert!(q.enqueue(2, 0, 1, 50));
        assert!(q.enqueue(10, 10, 3, 200));
        // Upgrading existing low-tier chunk promotes it ahead of Tier 1/0.
        assert!(q.enqueue(5, 5, 3, 5));

        let first = q.pop_next().unwrap();
        assert_eq!((first.cx, first.cz, first.priority_tier), (5, 5, 3));

        let second = q.pop_next().unwrap();
        assert_eq!((second.cx, second.cz, second.priority_tier), (10, 10, 3));

        let third = q.pop_next().unwrap();
        assert_eq!((third.cx, third.cz, third.priority_tier), (2, 0, 1));

        // Superseded Tier 0 duplicate for (5, 5) was pruned cleanly.
        assert!(q.pop_next().is_none());
    }

    #[test]
    fn predictive_targets_prioritize_look_ahead_and_velocity_cone() {
        let targets = compute_predictive_targets([0.0, 260.0, 0.0], [1.5, 0.0], 0.0, 3);
        let ahead_pos_x = targets
            .iter()
            .find(|(coord, _, _)| *coord == (9, 0))
            .expect("ahead +X chunk within cone_r should be targeted in velocity cone");
        assert_eq!(ahead_pos_x.1, 1);

        let behind_outer_edge = targets
            .iter()
            .find(|(coord, _, _)| *coord == (-7, 0))
            .expect("behind chunk inside outer_r gets background Tier 0");
        assert_eq!(behind_outer_edge.1, 0);

        let behind_neg_x = targets.iter().find(|(coord, _, _)| *coord == (-9, 0));
        assert!(behind_neg_x.is_none());
    }

    #[test]
    fn run_ahead_workers_match_synchronous_generation_and_rle_cache_reuses_and_invalidates() {
        let seed = 42_026u64;
        let ceiling = DEFAULT_WORLD_CEILING;
        let gen = RunAheadWorldGen::new(seed, ceiling, Vec::new(), Some(2));
        gen.enqueue(1, -2, 3, 5);
        gen.enqueue(-1, 1, 2, 2);

        let mut results = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(10);
        while results.len() < 2 && Instant::now() < deadline {
            if let Ok(item) = gen.result_rx.recv_timeout(Duration::from_millis(200)) {
                results.push(item);
            }
        }
        assert_eq!(results.len(), 2);

        let mut engine = SimulationEngine::new_with_config(seed, ceiling, TickConfig::default());
        let mut rle_cache = HashMap::new();
        for item in results {
            let expected = generate_chunk_with_biomes_and_ceiling(
                seed,
                ceiling,
                item.cx,
                item.cz,
                builtin_biomes(),
            );
            assert_eq!(item.chunk, expected);
            assert_eq!(*item.rle, expected.encode_rle());
            let coord = (item.cx, item.cz);
            engine.chunks.insert(coord, item.chunk);
            engine.enqueue_unstable_fluids_in_chunk(coord.0, coord.1);
            rle_cache.insert(coord, item.rle);
        }

        let first_ptr = Arc::as_ptr(&get_or_encode_rle(&engine, &mut rle_cache, (1, -2)).unwrap());
        let second_ptr = Arc::as_ptr(&get_or_encode_rle(&engine, &mut rle_cache, (1, -2)).unwrap());
        assert_eq!(first_ptr, second_ptr);

        // Mutating chunk invalidates cached RLE and re-encodes updated data.
        if let Some(chunk) = engine.chunks.get_mut(&(1, -2)) {
            chunk.set(2, 10, 2, BLOCK_STORM_SLATE);
        }
        rle_cache.remove(&(1, -2));
        let refreshed = get_or_encode_rle(&engine, &mut rle_cache, (1, -2)).unwrap();
        let decoded = VoxelChunk::decode_rle(1, -2, &refreshed);
        assert_eq!(decoded.get(2, 10, 2), BLOCK_STORM_SLATE);
    }

    #[test]
    fn client_stream_flushes_throttled_nearest_first() {
        let mut engine = SimulationEngine::new(42_026, TickConfig::default());
        for cx in -1..=3 {
            engine.ensure_chunk(cx, 0);
        }
        let mut rle_cache = HashMap::new();
        let (tx, rx) = mpsc::sync_channel(64);
        let mut client = ClientStreamState::new(tx, None, [0.5, 260.0, 0.5]);
        client.vel_xz = [1.0, 0.0];
        for cx in -1..=3 {
            client.queue_chunk((cx, 0));
        }

        flush_client_pending_sends(&mut client, &engine, &mut rle_cache, 2);
        let mut received = BTreeSet::new();
        while let Some(ServerMessage::ChunkData { cx, cz, .. }) = recv_server_msg(&rx) {
            received.insert((cx, cz));
        }
        assert_eq!(received.len(), 2);
        assert!(received.contains(&(0, 0)));
        assert_eq!(client.pending_sends.len(), 3);
    }

    #[test]
    fn explicit_request_resends_previously_evicted_chunk_and_prunes_distant() {
        let mut engine = SimulationEngine::new(42_026, TickConfig::default());
        engine.ensure_chunk(0, 0);
        let mut rle_cache = HashMap::new();
        let (tx, rx) = mpsc::sync_channel(64);
        let mut client = ClientStreamState::new(tx, None, [0.5, 260.0, 0.5]);

        client.queue_chunk((0, 0));
        flush_client_pending_sends(&mut client, &engine, &mut rle_cache, 4);
        assert!(matches!(
            recv_server_msg(&rx),
            Some(ServerMessage::ChunkData { cx: 0, cz: 0, .. })
        ));
        assert!(client.sent_chunks.contains(&(0, 0)));

        // Predictive queue_chunk ignores already-sent chunks.
        client.queue_chunk((0, 0));
        flush_client_pending_sends(&mut client, &engine, &mut rle_cache, 4);
        assert!(recv_server_msg(&rx).is_none());

        // Explicit client request (after client evicted and returned) MUST re-send the chunk.
        client.queue_requested_chunk((0, 0));
        flush_client_pending_sends(&mut client, &engine, &mut rle_cache, 4);
        assert!(matches!(
            recv_server_msg(&rx),
            Some(ServerMessage::ChunkData { cx: 0, cz: 0, .. })
        ));

        // Moving far away prunes stale sent_chunks beyond keep_radius.
        client.sent_chunks.insert((120, 120));
        client.prune_distant_tracking(72);
        assert!(!client.sent_chunks.contains(&(120, 120)));
        assert!(client.sent_chunks.contains(&(0, 0)));
    }

    #[test]
    fn parse_args_from_accepts_user_seed_and_inline_equals_flags() {
        let parsed = parse_args_from(
            [
                "--pack",
                "packs/aetherwork_base",
                "--seed",
                "87110679",
                "--world-ceiling",
                "2k",
                "--bind",
                "0.0.0.0:27420",
            ]
            .into_iter()
            .map(String::from),
        );
        assert_eq!(
            parsed.pack_dir,
            Some(PathBuf::from("packs/aetherwork_base"))
        );
        assert_eq!(parsed.seed, 87_110_679);
        assert!(parsed.seed_explicit);
        assert_eq!(parsed.world_ceiling, 2_000);
        assert!(parsed.ceiling_explicit);
        assert_eq!(parsed.bind_addr, "0.0.0.0:27420");

        let parsed_eq = parse_args_from(
            [
                "--seed=87110679",
                "--world-ceiling=10k",
                "--save=saves/custom.json",
            ]
            .into_iter()
            .map(String::from),
        );
        assert_eq!(parsed_eq.seed, 87_110_679);
        assert_eq!(parsed_eq.world_ceiling, 10_000);
        assert_eq!(
            parsed_eq.save_path,
            Some(PathBuf::from("saves/custom.json"))
        );
    }

    #[test]
    fn background_autosave_reuses_rle_cache_and_skips_when_in_flight() {
        let mut engine = SimulationEngine::new(98_765, TickConfig::default());
        engine.ensure_chunk(0, 0); // modified & cached
        engine.ensure_chunk(1, 0); // untouched (must be omitted)
        engine.ensure_chunk(2, 0); // modified & archived (must persist)
        engine.chunks.get_mut(&(1, 0)).unwrap().modified = false;
        engine.set_block(2, 20, 2, BLOCK_STORM_SLATE);
        engine.set_block(32 + 3, 20, 3, engine_core::BLOCK_BRASS_CASING);
        assert!(engine.archive_or_evict_chunk(2, 0));

        let mut rle_cache = HashMap::new();
        let _ = get_or_encode_rle(&engine, &mut rle_cache, (0, 0)).unwrap();

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let save_path = std::env::temp_dir().join(format!("aetherwork_bg_autosave_{stamp}.json"));
        let in_flight = Arc::new(AtomicBool::new(true));

        assert!(
            spawn_background_autosave(
                &engine,
                &rle_cache,
                save_path.clone(),
                Arc::clone(&in_flight)
            )
            .is_none(),
            "must skip spawning another autosave while one is in flight"
        );

        in_flight.store(false, Ordering::Release);
        let handle = spawn_background_autosave(
            &engine,
            &rle_cache,
            save_path.clone(),
            Arc::clone(&in_flight),
        )
        .expect("autosave thread should spawn when idle");
        handle.join().expect("autosave thread should succeed");
        assert!(!in_flight.load(Ordering::Acquire));

        let loaded = SaveSnapshot::load_from_file(&save_path).expect("saved snapshot should load");
        let saved_coords: Vec<(i32, i32)> = loaded
            .rle_chunks
            .iter()
            .map(|&(cx, cz, _)| (cx, cz))
            .collect();
        assert_eq!(saved_coords, vec![(0, 0), (2, 0)]);
        let loaded_engine = loaded.into_engine_full();
        assert_eq!(
            loaded_engine.chunks.get(&(0, 0)),
            engine.chunks.get(&(0, 0))
        );
        assert!(!loaded_engine.chunks.contains_key(&(1, 0)));
        assert_eq!(
            loaded_engine.get_block(32 + 3, 20, 3),
            engine_core::BLOCK_BRASS_CASING
        );
        let _ = std::fs::remove_file(&save_path);
    }

    #[test]
    fn settings_json_loads_world_and_weather_options_and_cli_overrides() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let settings_path = std::env::temp_dir().join(format!("aetherwork_settings_{stamp}.json"));
        let json = r#"{
            "bind": "0.0.0.0:25566",
            "pack": "packs/aetherwork_base",
            "save": "saves/custom_world.json",
            "seed": 87110679,
            "world_ceiling": "2k",
            "chunk_radius": 5,
            "weather": {
                "min_duration_secs": 300,
                "max_duration_secs": 900,
                "change_frequency": 0.5,
                "disaster_frequency": 0.25,
                "disaster_cooldown_secs": 2400
            }
        }"#;
        fs::write(&settings_path, json).unwrap();

        let cli = parse_args_from([
            "--settings".to_string(),
            settings_path.to_string_lossy().into_owned(),
            "--bind".to_string(),
            "127.0.0.1:25570".to_string(),
            "--weather-frequency".to_string(),
            "0.75".to_string(),
        ]);
        let (resolved, used_path) = resolve_args_with_settings(cli, None).unwrap();
        assert_eq!(used_path.as_deref(), Some(settings_path.as_path()));
        // CLI overrides bind & weather change_frequency while settings.json fills the rest
        assert_eq!(resolved.bind_addr, "127.0.0.1:25570");
        assert_eq!(
            resolved.pack_dir,
            Some(PathBuf::from("packs/aetherwork_base"))
        );
        assert_eq!(
            resolved.save_path,
            Some(PathBuf::from("saves/custom_world.json"))
        );
        assert_eq!(resolved.seed, 87_110_679);
        assert!(resolved.seed_explicit);
        assert_eq!(resolved.world_ceiling, 2_000);
        assert!(resolved.ceiling_explicit);
        assert_eq!(resolved.chunk_radius, 5);
        assert!(resolved.weather_overridden);
        assert_eq!(resolved.weather_settings.min_duration_secs, 300);
        assert_eq!(resolved.weather_settings.max_duration_secs, 900);
        assert!((resolved.weather_settings.change_frequency - 0.75).abs() < 1e-6);
        assert!((resolved.weather_settings.disaster_frequency - 0.25).abs() < 1e-6);
        assert_eq!(resolved.weather_settings.disaster_cooldown_secs, 2400);

        let _ = fs::remove_file(&settings_path);
    }

    #[test]
    fn logoff_position_persists_across_save_and_restores_on_hello() {
        let mut engine = SimulationEngine::new(42_026, TickConfig::default());
        let target_pos = [64.5, 272.0, -32.25];
        engine.ensure_chunks_around(4, -2, 1);
        engine.ensure_player_profile(1);
        engine.players.insert(
            1,
            RemotePlayerState {
                id: 1,
                name: "Hedgie".into(),
                pos: target_pos,
                yaw: 2.34,
                pitch: -0.22,
                character: engine_core::PlayerCharacterProfile::default(),
            },
        );
        engine
            .player_inventories
            .get_mut(&1)
            .unwrap()
            .add_item("aetherwork:portable_loom", 1);

        // Simulate disconnect snapshot & world save reload
        engine.snapshot_active_player(1);
        engine.players.remove(&1);
        let snap = SaveSnapshot::from_engine(&engine);
        let json = serde_json::to_string(&snap).unwrap();
        let reloaded_snap: SaveSnapshot = serde_json::from_str(&json).unwrap();
        let mut restored_engine = reloaded_snap.into_engine_full();

        // Simulate reconnect on fresh player_id=2 starting at spawn before Hello arrives
        let spawn = restored_engine.spawn_pos();
        restored_engine.ensure_chunks_around(0, 0, 1);
        restored_engine.players.insert(
            2,
            RemotePlayerState {
                id: 2,
                name: "Pioneer-2".into(),
                pos: spawn,
                yaw: 0.0,
                pitch: 0.0,
                character: engine_core::PlayerCharacterProfile::default(),
            },
        );
        restored_engine.ensure_player_profile(2);

        let (tx, rx) = mpsc::sync_channel(64);
        let mut clients = HashMap::new();
        clients.insert(2, ClientStreamState::new(tx, None, spawn));
        let mut rle_cache = HashMap::new();
        let run_ahead = RunAheadWorldGen::new(
            restored_engine.world_seed,
            restored_engine.world_ceiling,
            builtin_biomes().to_vec(),
            Some(1),
        );
        let mut in_flight_gen = HashMap::new();
        let mut snapshot_tracker = ServerSnapshotTracker::default();

        let did_restore = handle_client_hello(
            2,
            "Hedgie".into(),
            &mut restored_engine,
            &mut clients,
            &mut rle_cache,
            &run_ahead,
            &mut in_flight_gen,
            1,
            &mut snapshot_tracker,
        );
        assert!(did_restore);
        assert_eq!(restored_engine.players[&2].pos, target_pos);
        assert!((restored_engine.players[&2].yaw - 2.34).abs() < 1e-6);
        assert_eq!(
            restored_engine.player_inventories[&2].count_item("aetherwork:portable_loom"),
            1
        );

        let mut got_pose = None;
        let mut got_sync = false;
        while let Some(msg) = recv_server_msg(&rx) {
            match msg {
                ServerMessage::SetPlayerPose {
                    pos,
                    yaw,
                    pitch,
                    notice,
                } => {
                    got_pose = Some((pos, yaw, pitch, notice));
                }
                ServerMessage::PlayerSync { inventory, .. } => {
                    assert_eq!(inventory.count_item("aetherwork:portable_loom"), 1);
                    got_sync = true;
                }
                _ => {}
            }
        }
        let (pos, yaw, pitch, notice) = got_pose.expect("expected SetPlayerPose message");
        assert_eq!(pos, target_pos);
        assert!((yaw - 2.34).abs() < 1e-6);
        assert!((pitch + 0.22).abs() < 1e-6);
        assert!(notice.unwrap_or_default().contains("Hedgie"));
        assert!(got_sync);
    }

    #[test]
    fn phase_2c2_dirty_chunks_include_deltas_and_respawn_sends_pose() {
        let water_dirty = BTreeSet::new();
        let seasonal_dirty = BTreeSet::new();
        let deltas = vec![(32, 20, -17, BLOCK_STORM_SLATE)];
        let all = collect_dirty_chunk_coords(&water_dirty, &seasonal_dirty, &deltas);
        assert!(all.contains(&(2, -2)));

        let mut engine = SimulationEngine::new(42_026, TickConfig::default());
        engine.ensure_chunks_around(0, 0, 1);
        let spawn = engine.spawn_pos();
        engine.players.insert(
            1,
            RemotePlayerState {
                id: 1,
                name: "Runner".into(),
                pos: spawn,
                yaw: 0.75,
                pitch: 0.0,
                character: engine_core::PlayerCharacterProfile::default(),
            },
        );
        let (tx, rx) = mpsc::sync_channel(64);
        let mut clients = HashMap::new();
        clients.insert(1, ClientStreamState::new(tx, None, [500.0, 40.0, 500.0]));
        let mut rle_cache = HashMap::new();
        let run_ahead = RunAheadWorldGen::new(
            engine.world_seed,
            engine.world_ceiling,
            builtin_biomes().to_vec(),
            Some(1),
        );
        let mut in_flight_gen = HashMap::new();

        handle_player_respawn_sync(
            1,
            &mut engine,
            &mut clients,
            &mut rle_cache,
            &run_ahead,
            &mut in_flight_gen,
            1,
        );
        assert_eq!(clients[&1].last_pos, spawn);
        let mut got_pose = false;
        while let Some(msg) = recv_server_msg(&rx) {
            if let ServerMessage::SetPlayerPose { pos, .. } = msg {
                assert_eq!(pos, spawn);
                got_pose = true;
            }
        }
        assert!(got_pose, "respawn must send SetPlayerPose");
    }

    #[test]
    fn phase_3c_server_chunk_eviction_archives_modified_and_restores_without_overwrite() {
        let mut engine = SimulationEngine::new(42_026, TickConfig::default());
        engine.ensure_chunk(0, 0);
        engine.ensure_chunk(40, 0); // untouched distant
        engine.ensure_chunk(41, 0); // modified distant
        engine.chunks.get_mut(&(40, 0)).unwrap().modified = false;
        engine.set_block(41 * 16 + 5, 22, 6, engine_core::BLOCK_BRASS_CASING);

        let mut rle_cache = HashMap::new();
        let _ = get_or_encode_rle(&engine, &mut rle_cache, (40, 0));
        let _ = get_or_encode_rle(&engine, &mut rle_cache, (41, 0));
        let mut dirty_broadcasts = BTreeSet::new();
        dirty_broadcasts.insert((41, 0));

        let (tx, _rx) = mpsc::sync_channel(16);
        let mut clients = HashMap::new();
        clients.insert(1, ClientStreamState::new(tx, None, [0.5, 260.0, 0.5]));

        let evicted = evict_distant_server_chunks(
            &mut engine,
            &clients,
            &mut rle_cache,
            &mut dirty_broadcasts,
            24,
        );
        assert_eq!(evicted, 2);
        assert!(engine.chunks.contains_key(&(0, 0)));
        assert!(!engine.chunks.contains_key(&(40, 0)));
        assert!(!engine.archived_chunks.contains_key(&(40, 0)));
        assert!(!engine.chunks.contains_key(&(41, 0)));
        assert!(engine.archived_chunks.contains_key(&(41, 0)));
        assert!(!rle_cache.contains_key(&(41, 0)));
        assert!(!dirty_broadcasts.contains(&(41, 0)));

        let run_ahead = RunAheadWorldGen::new(
            engine.world_seed,
            engine.world_ceiling,
            builtin_biomes().to_vec(),
            Some(1),
        );
        let mut in_flight_gen = HashMap::new();
        ensure_or_enqueue_chunk(
            &mut engine,
            &mut rle_cache,
            &run_ahead,
            &mut in_flight_gen,
            (41, 0),
            3,
            0,
        );
        assert!(engine.chunks.contains_key(&(41, 0)));
        assert!(!engine.archived_chunks.contains_key(&(41, 0)));
        assert_eq!(
            engine.get_block(41 * 16 + 5, 22, 6),
            engine_core::BLOCK_BRASS_CASING
        );
    }

    #[test]
    fn phase_3c_snapshot_tracker_omits_unchanged_deltas_and_broadcast_preserializes() {
        let mut engine = SimulationEngine::new(1234, TickConfig::default());
        let mut tracker = ServerSnapshotTracker::default();

        match tracker.build_delta_snapshot(&engine) {
            ServerMessage::WorldTickSnapshot {
                static_world,
                factory_state,
                ..
            } => {
                assert!(static_world.is_some());
                assert!(factory_state.is_some());
            }
            other => panic!("unexpected {other:?}"),
        }

        // Unchanged tick omits both deltas.
        match tracker.build_delta_snapshot(&engine) {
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

        // Mutating a chest dirties only `static_world`.
        engine.chests.push(engine_core::ChestStorage::new(
            engine_core::BlockPos { x: 1, y: 20, z: 1 },
            engine_core::ChestTier::Wood,
        ));
        match tracker.build_delta_snapshot(&engine) {
            ServerMessage::WorldTickSnapshot {
                static_world,
                factory_state,
                ..
            } => {
                assert!(static_world.is_some());
                assert!(factory_state.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }

        // Mutating a pipe dirties only `factory_state`.
        engine.fluid_pipes.push(engine_core::FluidPipeNode::new(
            engine_core::BlockPos { x: 2, y: 20, z: 2 },
            engine_core::PipeTier::Brass,
        ));
        match tracker.build_delta_snapshot(&engine) {
            ServerMessage::WorldTickSnapshot {
                static_world,
                factory_state,
                ..
            } => {
                assert!(static_world.is_none());
                assert!(factory_state.is_some());
            }
            other => panic!("unexpected {other:?}"),
        }

        // `broadcast` pre-serializes once into a shared `Arc<Vec<u8>>` across clients.
        let (tx1, rx1) = mpsc::sync_channel(8);
        let (tx2, rx2) = mpsc::sync_channel(8);
        let mut c1 = ClientStreamState::new(tx1, None, [0.0; 3]);
        let mut c2 = ClientStreamState::new(tx2, None, [0.0; 3]);
        c1.authenticated = true;
        c2.authenticated = true;
        let mut clients = HashMap::new();
        clients.insert(1, c1);
        clients.insert(2, c2);
        broadcast(
            &clients,
            &ServerMessage::Notification {
                message: "shared".into(),
            },
        );
        match (rx1.try_recv().unwrap(), rx2.try_recv().unwrap()) {
            (OutboundFrame::PreSerialized(a), OutboundFrame::PreSerialized(b)) => {
                assert!(
                    Arc::ptr_eq(&a, &b),
                    "broadcast must share one serialized Arc buffer"
                );
            }
            _ => panic!("expected PreSerialized broadcast frames"),
        }
    }
}
