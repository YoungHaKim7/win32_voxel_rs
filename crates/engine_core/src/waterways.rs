//! Deterministic procedural watershed, river network, confluence, and estuary generation.
//!
//! # Role in `engine_core`
//! Terrain generation in [`crate::world`] queries this module to carve riverbeds, place
//! flowing water (`BLOCK_RIVER_WATER`), blend riverbanks, and form waterfalls and terminal
//! lakes. All queries are pure functions of `(world_seed, world_ceiling, wx, wz)` so chunks
//! can be generated in any order or thread without cross-chunk state.
//!
//! # Pipeline Overview
//! 1. **Spring Seeding & Raw Tracing** (`generate_raw_region_rivers_uncached`, `trace_raw_river`):
//!    Divides the XZ plane into `WATERSHED_REGION_SIZE` (384×384) regions. Each region
//!    evaluates candidate headwaters (plus the starter spring near the seed's macro highland),
//!    rejecting coastal capes, sheer cliffs, and the spawn exclusion zone. A greedy
//!    valley-hugging tracer steps downhill toward the best reachable large water body
//!    (`find_target_water_body`).
//! 2. **Confluence Resolution** (`resolve_disposition_uncached`, `RiverDisposition`):
//!    Rivers are totally ordered by `RiverPriority`. Lower-priority rivers that approach or
//!    cross a higher-priority trunk either merge cleanly into a trunk vertex/terminal lake
//!    (`MergesInto`) or are absorbed at source (`AbsorbedAtSource`), guaranteeing zero
//!    crisscrossing and a DAG watershed hierarchy.
//! 3. **Hydrology & Estuary Tapering** (`compute_river_hydrology_uncached`):
//!    Accumulates tributary discharge downstream to scale channel half-width and depth,
//!    enforces a strict monotonic downhill water surface, and feathers `bank_scale` and
//!    `stream_strength` at ocean/lake mouths so river plumes blend into ambient ocean drift.
//! 4. **Spatial Queries** ([`collect_rivers_for_bounds_with_ceiling`], [`sample_river_at_with_ceiling`]):
//!    Gathers [`RiverSegment`]s from padded region neighborhoods and samples channel depth,
//!    water level, waterfall cascades, bank blend, and flow vectors at any `(wx, wz)` block.
//!
//! # Caching & Thread Safety
//! Results are memoized in a two-tier FIFO-bounded cache: a lock-free `thread_local!`
//! `BoundedCache` backed by a global `OnceLock<Mutex<BoundedCache>>` shared across worker
//! threads.

use crate::world::{
    clamp_world_ceiling, sample_fast_unrivered_probe_with_ceiling,
    sample_raw_continental_height_with_ceiling, sample_unrivered_height_with_ceiling,
    sea_level_for_ceiling, DEFAULT_WORLD_CEILING,
};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, OnceLock};

/// Side length (in blocks) of a square watershed region in XZ world space.
pub const WATERSHED_REGION_SIZE: i32 = 384;
/// Minimum distance (in blocks) from world origin `(0, 0)` where river springs may spawn.
pub const SPAWN_WATER_EXCLUSION_RADIUS: f32 = 128.0;
/// Squared radius (in blocks²) around world origin `(0, 0)` where river sampling is suppressed.
const SPAWN_WATER_EXCLUSION_SQ: i32 = 112 * 112;
/// Maximum straight-line distance (in blocks) a traced river may travel from its spring.
const MAX_RIVER_DIST: f32 = 860.0;
/// Maximum reach (in blocks) used when expanding watershed region search bounds for neighbors.
const MAX_SPRING_REACH: i32 = 960;
/// Padding (in blocks) added around point/chunk queries to catch rivers originating in adjacent regions.
const RIVER_QUERY_PAD: i32 = 960;
/// Lateral distance (in blocks) within which a tributary can be captured by a trunk channel.
const CHANNEL_CAPTURE_DIST: f32 = 28.0;
/// Broad-phase proximity bound (in blocks) between raw river polylines before confluence checks.
const RAW_INTERACTION_BOUND: f32 = 96.0;
/// Capacity of each process-wide `Mutex<BoundedCache>` (regions).
const GLOBAL_REGION_CACHE_CAP: usize = 1024;
/// Capacity of each thread-local `BoundedCache` (regions).
const LOCAL_REGION_CACHE_CAP: usize = 256;
/// Capacity of each process-wide `Mutex<BoundedCache>` (individual springs).
const GLOBAL_SPRING_CACHE_CAP: usize = 2048;
/// Capacity of each thread-local `BoundedCache` (individual springs).
const LOCAL_SPRING_CACHE_CAP: usize = 512;

/// Fixed-capacity FIFO cache used to bound memory across region and spring memoization tables.
struct BoundedCache<K, V> {
    map: HashMap<K, V>,
    order: VecDeque<K>,
    cap: usize,
}

impl<K: Eq + Hash + Copy, V: Clone> BoundedCache<K, V> {
    fn new(cap: usize) -> Self {
        Self {
            map: HashMap::with_capacity(cap.min(256)),
            order: VecDeque::with_capacity(cap.min(256)),
            cap,
        }
    }

    fn get(&self, key: &K) -> Option<V> {
        self.map.get(key).cloned()
    }

    fn insert(&mut self, key: K, val: V) {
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

type RegionKey = (u64, u32, i32, i32);
type SpringKey = (u64, u32, SpringId);

fn global_river_cache() -> &'static Mutex<BoundedCache<RegionKey, Arc<Vec<RiverSegment>>>> {
    static CACHE: OnceLock<Mutex<BoundedCache<RegionKey, Arc<Vec<RiverSegment>>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedCache::new(GLOBAL_REGION_CACHE_CAP)))
}

fn global_raw_river_cache() -> &'static Mutex<BoundedCache<RegionKey, Arc<Vec<RawRiver>>>> {
    static CACHE: OnceLock<Mutex<BoundedCache<RegionKey, Arc<Vec<RawRiver>>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedCache::new(GLOBAL_REGION_CACHE_CAP)))
}

fn global_truncation_cache() -> &'static Mutex<BoundedCache<SpringKey, RiverDisposition>> {
    static CACHE: OnceLock<Mutex<BoundedCache<SpringKey, RiverDisposition>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedCache::new(GLOBAL_SPRING_CACHE_CAP)))
}

fn global_hydrology_cache() -> &'static Mutex<BoundedCache<SpringKey, Arc<RiverHydrology>>> {
    static CACHE: OnceLock<Mutex<BoundedCache<SpringKey, Arc<RiverHydrology>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(BoundedCache::new(GLOBAL_SPRING_CACHE_CAP)))
}

thread_local! {
    static LOCAL_RIVER_CACHE: RefCell<BoundedCache<RegionKey, Arc<Vec<RiverSegment>>>> =
        RefCell::new(BoundedCache::new(LOCAL_REGION_CACHE_CAP));
    static LOCAL_RAW_RIVER_CACHE: RefCell<BoundedCache<RegionKey, Arc<Vec<RawRiver>>>> =
        RefCell::new(BoundedCache::new(LOCAL_REGION_CACHE_CAP));
    static LOCAL_TRUNCATION_CACHE: RefCell<BoundedCache<SpringKey, RiverDisposition>> =
        RefCell::new(BoundedCache::new(LOCAL_SPRING_CACHE_CAP));
    static LOCAL_HYDROLOGY_CACHE: RefCell<BoundedCache<SpringKey, Arc<RiverHydrology>>> =
        RefCell::new(BoundedCache::new(LOCAL_SPRING_CACHE_CAP));
}

/// A resolved vertex along a river centerline after hydrology and confluence sizing.
#[derive(Debug, Clone, Copy)]
pub struct RiverNode {
    /// World X coordinate of the node center.
    pub x: f32,
    /// World Z coordinate of the node center.
    pub z: f32,
    /// Water surface elevation (world Y, clamped at or above sea level).
    pub water_y: i32,
    /// Half-width of the water channel in blocks.
    pub half_width: f32,
    /// Channel carve depth below `water_y` at the centerline (in blocks).
    pub depth: i32,
    /// Bank terrain blending multiplier in `[0.0, 1.0]` (`0.0` at sea/estuary mouths).
    pub bank_scale: f32,
    /// River current strength in `[0.0, 1.0]` (`0.0` in lakes and ocean mouths).
    pub stream_strength: f32,
}

/// A tapered capsule segment connecting two [`RiverNode`]s, with precomputed AABB bounds.
#[derive(Debug, Clone)]
pub struct RiverSegment {
    /// Start vertex world X.
    pub x0: f32,
    /// Start vertex world Z.
    pub z0: f32,
    /// End vertex world X.
    pub x1: f32,
    /// End vertex world Z.
    pub z1: f32,
    /// Start vertex water surface Y.
    pub y0: i32,
    /// End vertex water surface Y.
    pub y1: i32,
    /// Start vertex channel half-width (blocks).
    pub w0: f32,
    /// End vertex channel half-width (blocks).
    pub w1: f32,
    /// Start vertex centerline depth (blocks).
    pub d0: i32,
    /// End vertex centerline depth (blocks).
    pub d1: i32,
    /// Start vertex bank blend scale `[0.0, 1.0]`.
    pub b0: f32,
    /// End vertex bank blend scale `[0.0, 1.0]`.
    pub b1: f32,
    /// Start vertex stream strength `[0.0, 1.0]`.
    pub s0: f32,
    /// End vertex stream strength `[0.0, 1.0]`.
    pub s1: f32,
    /// Unit horizontal flow direction `[dx, dz]` from start to end.
    pub flow_xz: [f32; 2],
    /// Minimum padded world X of this segment's bounding box (inclusive).
    pub min_x: i32,
    /// Maximum padded world X of this segment's bounding box (inclusive).
    pub max_x: i32,
    /// Minimum padded world Z of this segment's bounding box (inclusive).
    pub min_z: i32,
    /// Maximum padded world Z of this segment's bounding box (inclusive).
    pub max_z: i32,
}

/// Evaluated river influence at a single `(wx, wz)` world column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverSample {
    /// Water surface elevation (world Y) at this column.
    pub water_y: i32,
    /// Carved riverbed elevation (world Y) at this column.
    pub riverbed_y: i32,
    /// Top elevation of any waterfall cascade column (equals `water_y` when flat).
    pub cascade_top_y: i32,
    /// Smoothstepped bank-shaping weight in `[0.0, 1.0]` (`1.0` inside channel).
    pub bank_blend: f32,
    /// Whether `(wx, wz)` lies inside the water channel (`dist <= half_width`).
    pub in_channel: bool,
    /// Blended horizontal flow vector `[dx, dz]` (converges to ambient ocean drift at mouths).
    pub flow_xz: [f32; 2],
    /// Blended river current strength in `[0.0, 1.0]` (`0.0` in terminal lakes / estuary rims).
    pub stream_strength: f32,
    /// Interpolated local channel half-width in blocks.
    pub half_width: f32,
}

/// Deterministic 2D integer hash returning a uniform-ish float in `[0.0, 1.0]`.
#[inline]
fn hash_2d_i32(seed: u64, ix: i32, iz: i32) -> f64 {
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

#[derive(Debug, Clone, Copy)]
struct WaterBodyEval {
    depth: i32,
    inner_hits: u8,
    span_score: f32,
    is_large: bool,
    center_x: f32,
    center_z: f32,
}

/// Fast pre-river terrain height sampler used during spring placement and river tracing.
///
/// Uses the cheap raw continental height deep underwater (`<= sea_level - 28`), the fast
/// probe high inland (`>= sea_level + 22`), and the full unrivered height only near coastlines.
#[inline]
fn sample_surface_before_rivers(
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    wx: i32,
    wz: i32,
) -> i32 {
    let raw_h = sample_raw_continental_height_with_ceiling(world_seed, world_ceiling, wx, wz);
    if raw_h <= sea_level - 48 {
        return raw_h;
    }
    if raw_h >= sea_level + 36 {
        return sample_fast_unrivered_probe_with_ceiling(world_seed, world_ceiling, wx, wz);
    }
    sample_unrivered_height_with_ceiling(world_seed, world_ceiling, wx, wz)
}

/// Evaluates whether a submerged point `(wx, wz)` belongs to a large lake or ocean
/// rather than a small isolated pond, by tracing contiguous water along 8 compass rays.
fn measure_water_body_size(
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    wx: f32,
    wz: f32,
) -> Option<WaterBodyEval> {
    let h0 = sample_surface_before_rivers(
        world_seed,
        world_ceiling,
        sea_level,
        wx.round() as i32,
        wz.round() as i32,
    );
    if h0 >= sea_level {
        return None;
    }

    let mut min_h = h0;
    let mut inner_hits = 0_u8;
    let mut mid_hits = 0_u8;
    let mut outer_hits = 0_u8;
    let mut span_score = 1.0_f32;
    let mut sum_x = wx;
    let mut sum_z = wz;
    let mut count = 1.0_f32;

    const RING_RADII: [f32; 3] = [36.0, 72.0, 112.0];
    const RING_WEIGHTS: [f32; 3] = [1.0, 1.4, 1.8];

    for dir_i in 0..8 {
        let ang = (dir_i as f32) * (std::f32::consts::TAU / 8.0);
        let dx = ang.cos();
        let dz = ang.sin();
        for (ring_idx, &r) in RING_RADII.iter().enumerate() {
            let sx = wx + dx * r;
            let sz = wz + dz * r;
            let sh = sample_surface_before_rivers(
                world_seed,
                world_ceiling,
                sea_level,
                sx.round() as i32,
                sz.round() as i32,
            );
            if sh < sea_level {
                min_h = min_h.min(sh);
                span_score += RING_WEIGHTS[ring_idx];
                sum_x += sx;
                sum_z += sz;
                count += 1.0;
                match ring_idx {
                    0 => inner_hits += 1,
                    1 => mid_hits += 1,
                    _ => outer_hits += 1,
                }
            } else {
                // Stop ray at dry land so disconnected small ponds don't combine.
                break;
            }
        }
    }

    let depth = (sea_level - min_h).max(0);
    // Require contiguous open water extending >= ~72-112m out (diameter ~144m+) and real depth.
    let is_large =
        depth >= 3 && ((inner_hits >= 5 && mid_hits >= 4) || (mid_hits >= 3 && outer_hits >= 2));

    Some(WaterBodyEval {
        depth,
        inner_hits,
        span_score,
        is_large,
        center_x: sum_x / count,
        center_z: sum_z / count,
    })
}

/// Checks whether `(px, pz)` has reached a large lake or ocean (either well inside one or
/// right on its shoreline looking seaward), rejecting small isolated ponds so rivers flow past them.
fn is_at_large_water_body(
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    px: f32,
    pz: f32,
    flow_x: f32,
    flow_z: f32,
) -> Option<(f32, f32, i32)> {
    let eval = measure_water_body_size(world_seed, world_ceiling, sea_level, px, pz)?;
    if eval.is_large {
        return Some((eval.center_x, eval.center_z, eval.depth));
    }
    // On a shoreline edge, half the rays hit the bank behind us; probe deeper toward the
    // water centroid and forward flow direction to distinguish an ocean/large-lake shore from a pond.
    for &(tx, tz) in &[
        (eval.center_x, eval.center_z),
        (px + flow_x * 46.0, pz + flow_z * 46.0),
    ] {
        let mid_h = sample_surface_before_rivers(
            world_seed,
            world_ceiling,
            sea_level,
            ((px + tx) * 0.5).round() as i32,
            ((pz + tz) * 0.5).round() as i32,
        );
        if mid_h >= sea_level {
            continue;
        }
        if let Some(inward) = measure_water_body_size(world_seed, world_ceiling, sea_level, tx, tz)
        {
            if inward.is_large {
                return Some((inward.center_x, inward.center_z, inward.depth));
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct RiverTarget {
    x: f32,
    z: f32,
    is_large_water: bool,
}

/// Searches expanding rings around a spring (plus the seed's macro ocean landmark) to locate
/// the best reachable large body of water (ocean or large lake). Falls back to the largest
/// water basin or deepest lowland valley if no large lake/ocean lies within reach.
fn find_target_water_body(
    world_seed: u64,
    world_ceiling: u32,
    sea_level: i32,
    start_x: f32,
    start_z: f32,
    start_h: i32,
) -> Option<RiverTarget> {
    let mut best_large: Option<(f32, RiverTarget)> = None;
    let mut best_any_water: Option<(f32, RiverTarget)> = None;
    let mut best_lowland: Option<(f32, RiverTarget)> = None;

    let mut consider_water_point = |cx: f32, cz: f32| {
        if cx * cx + cz * cz < 40.0 * 40.0 {
            return;
        }
        let Some(mut eval) = measure_water_body_size(world_seed, world_ceiling, sea_level, cx, cz)
        else {
            return;
        };
        // Re-center once onto the water body's interior so shoreline grazes are measured fairly.
        if !eval.is_large && eval.inner_hits >= 2 {
            if let Some(recentered) = measure_water_body_size(
                world_seed,
                world_ceiling,
                sea_level,
                eval.center_x,
                eval.center_z,
            ) {
                if recentered.span_score > eval.span_score {
                    eval = recentered;
                }
            }
        }

        let tx = eval.center_x;
        let tz = eval.center_z;
        let dist = (tx - start_x).hypot(tz - start_z);
        if dist < 40.0 || dist > 1180.0 {
            return;
        }

        // Measure peak terrain ridge barrier along the direct line so rivers prefer coastal
        // passes on the downhill side of mountain ranges rather than aiming through mountains.
        let mut max_barrier = 0.0_f32;
        for frac in [0.12_f32, 0.25, 0.38, 0.50, 0.62, 0.75, 0.88] {
            let mx = (start_x + (tx - start_x) * frac).round() as i32;
            let mz = (start_z + (tz - start_z) * frac).round() as i32;
            let mh = sample_surface_before_rivers(world_seed, world_ceiling, sea_level, mx, mz);
            max_barrier = max_barrier.max((mh - start_h) as f32);
        }

        let score = dist + max_barrier * 14.0
            - eval.span_score * 16.0
            - (eval.depth as f32).min(48.0) * 2.5;

        let target = RiverTarget {
            x: tx,
            z: tz,
            is_large_water: eval.is_large,
        };
        if eval.is_large {
            if best_large.map(|(bs, _)| score < bs).unwrap_or(true) {
                best_large = Some((score, target));
            }
        } else {
            // Secondary fallback only if no large lake/ocean is found anywhere nearby.
            let any_score = score + 220.0;
            if best_any_water.map(|(bs, _)| any_score < bs).unwrap_or(true) {
                best_any_water = Some((any_score, target));
            }
        }
    };

    const SEARCH_RINGS: [(f32, usize); 9] = [
        (64.0, 12),
        (100.0, 14),
        (140.0, 14),
        (240.0, 16),
        (360.0, 18),
        (500.0, 20),
        (660.0, 24),
        (820.0, 24),
        (980.0, 24),
    ];

    for (ring_i, &(radius, n_dirs)) in SEARCH_RINGS.iter().enumerate() {
        let phase = (ring_i as f32) * 0.27;
        for d in 0..n_dirs {
            let ang = phase + (d as f32 / n_dirs as f32) * std::f32::consts::TAU;
            let wx = start_x + ang.cos() * radius;
            let wz = start_z + ang.sin() * radius;
            if wx * wx + wz * wz < 40.0 * 40.0 {
                continue;
            }
            let h = sample_surface_before_rivers(
                world_seed,
                world_ceiling,
                sea_level,
                wx.round() as i32,
                wz.round() as i32,
            );
            if h < sea_level {
                consider_water_point(wx, wz);
            } else if (240.0..=820.0).contains(&radius) {
                let low_score = (h as f32) + radius * 0.04;
                if best_lowland.map(|(bs, _)| low_score < bs).unwrap_or(true) {
                    best_lowland = Some((
                        low_score,
                        RiverTarget {
                            x: wx,
                            z: wz,
                            is_large_water: false,
                        },
                    ));
                }
            }
        }
    }

    // Always evaluate the seed's guaranteed macro ocean basin if within extended reach.
    let (_, (ocean_x, ocean_z), _, _) = crate::world::seed_macro_landmarks(world_seed);
    let ox = ocean_x as f32;
    let oz = ocean_z as f32;
    if (ox - start_x).hypot(oz - start_z) <= 1150.0 {
        consider_water_point(ox, oz);
    }

    best_large
        .or(best_any_water)
        .or(best_lowland)
        .map(|(_, t)| t)
}

/// Unique deterministic identifier for a river spring (`slot = 0` is starter, `slot = 1` is regional).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SpringId {
    rx: i32,
    rz: i32,
    slot: u8,
}

/// Total ordering key for resolving confluences without cycles.
///
/// Rivers that reach large water bodies, have more nodes, or start higher take precedence
/// as trunks over shorter/lower tributaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RiverPriority {
    reaches_large_water: bool,
    node_count: u32,
    start_h: i32,
    is_starter: bool,
    tie_hash: u64,
    rx: i32,
    rz: i32,
    slot: u8,
}

/// Untapered centerline vertex produced by [`trace_raw_river`] before hydrology sizing.
#[derive(Debug, Clone, Copy)]
struct RawNode {
    x: f32,
    z: f32,
    water_y: i32,
    bank_scale: f32,
}

/// Geometry specification for an inland terminal lake formed when a river cannot reach the ocean.
#[derive(Debug, Clone, Copy)]
struct TerminalLakeSpec {
    base_cx: f32,
    base_cz: f32,
    base_radius: f32,
    fx: f32,
    fz: f32,
    bank_scale: f32,
}

/// Unmerged river polyline and metadata produced for a single spring.
#[derive(Debug, Clone)]
struct RawRiver {
    id: SpringId,
    priority: RiverPriority,
    nodes: Vec<RawNode>,
    reached_large_water: bool,
    terminal_lake: Option<TerminalLakeSpec>,
    bbox: (i32, i32, i32, i32),
}

/// Target vertex or terminal lake on a higher-priority trunk where a tributary merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConfluenceTarget {
    ChannelNode {
        trunk_id: SpringId,
        trunk_node_idx: usize,
    },
    TerminalLake {
        trunk_id: SpringId,
    },
}

impl ConfluenceTarget {
    #[inline]
    fn trunk_id(self) -> SpringId {
        match self {
            Self::ChannelNode { trunk_id, .. } | Self::TerminalLake { trunk_id } => trunk_id,
        }
    }
}

/// Resolved merge point between a tributary and a trunk river.
#[derive(Debug, Clone, Copy)]
struct ConfluenceHit {
    target: ConfluenceTarget,
    last_keep_idx: usize,
    join_x: f32,
    join_z: f32,
}

/// Hierarchical role of a [`RawRiver`] within the watershed DAG.
#[derive(Debug, Clone, Copy)]
enum RiverDisposition {
    /// Spring spawned inside or immediately adjacent to an existing trunk; contributes discharge only.
    AbsorbedAtSource {
        trunk_id: SpringId,
        trunk_node_idx: usize,
    },
    /// Flows independently up to `last_keep_idx`, then welds into `target`.
    MergesInto(ConfluenceHit),
    /// Root trunk that reaches a large water body or forms its own terminal lake.
    IndependentTrunk,
}

/// Resolved channel geometry and discharge summary for a single river after tributary inflows.
#[derive(Debug, Clone)]
struct RiverHydrology {
    nodes: Vec<RiverNode>,
    terminal_lake_node: Option<RiverNode>,
    terminal_lake_flow: [f32; 2],
    outlet_discharge: f32,
    outlet_water_y: i32,
    reached_large_water: bool,
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn spring_tie_hash(world_seed: u64, id: SpringId) -> u64 {
    let h = world_seed
        ^ ((id.rx as i64 as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93))
        ^ ((id.rz as i64 as u64).wrapping_mul(0xA5A3_5625_E3C2_1B47))
        ^ ((id.slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    splitmix64(h)
}

#[inline]
fn cross_2d(ax: f32, az: f32, bx: f32, bz: f32) -> f32 {
    ax * bz - az * bx
}

#[inline]
fn point_to_segment_proj(px: f32, pz: f32, ax: f32, az: f32, bx: f32, bz: f32) -> (f32, f32) {
    let abx = bx - ax;
    let abz = bz - az;
    let len_sq = abx * abx + abz * abz;
    let t = if len_sq > 1e-6 {
        (((px - ax) * abx + (pz - az) * abz) / len_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dx = px - (ax + abx * t);
    let dz = pz - (az + abz * t);
    (t, (dx * dx + dz * dz).sqrt())
}

/// Computes `(s, t, min_dist)` where `s in [0, 1]` along `p0->p1` and `t in [0, 1]` along `q0->q1`
/// minimize Euclidean distance. If the two segments intersect, `min_dist == 0.0` and `(s, t)` is
/// the exact intersection point.
#[inline]
fn segment_closest_points_2d(
    p0: (f32, f32),
    p1: (f32, f32),
    q0: (f32, f32),
    q1: (f32, f32),
) -> (f32, f32, f32) {
    let ux = p1.0 - p0.0;
    let uz = p1.1 - p0.1;
    let vx = q1.0 - q0.0;
    let vz = q1.1 - q0.1;
    let denom = cross_2d(ux, uz, vx, vz);
    if denom.abs() > 1e-6 {
        let wx = q0.0 - p0.0;
        let wz = q0.1 - p0.1;
        let s = cross_2d(wx, wz, vx, vz) / denom;
        let t = cross_2d(wx, wz, ux, uz) / denom;
        if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
            return (s, t, 0.0);
        }
    }

    let (t0, d0) = point_to_segment_proj(p0.0, p0.1, q0.0, q0.1, q1.0, q1.1);
    let mut best = (0.0_f32, t0, d0);

    let (t1, d1) = point_to_segment_proj(p1.0, p1.1, q0.0, q0.1, q1.0, q1.1);
    if d1 < best.2 {
        best = (1.0, t1, d1);
    }

    let (s0, d2) = point_to_segment_proj(q0.0, q0.1, p0.0, p0.1, p1.0, p1.1);
    if d2 < best.2 {
        best = (s0, 0.0, d2);
    }

    let (s1, d3) = point_to_segment_proj(q1.0, q1.1, p0.0, p0.1, p1.0, p1.1);
    if d3 < best.2 {
        best = (s1, 1.0, d3);
    }

    best
}

/// Checks if `p0->p1` has an interior/proper intersection with `q0->q1`, ignoring shared target vertices.
#[inline]
fn proper_segment_intersection_2d(
    p0: (f32, f32),
    p1: (f32, f32),
    q0: (f32, f32),
    q1: (f32, f32),
) -> Option<(f32, f32)> {
    let shared_endpoint = ((p0.0 - q0.0).hypot(p0.1 - q0.1) < 0.15)
        || ((p0.0 - q1.0).hypot(p0.1 - q1.1) < 0.15)
        || ((p1.0 - q0.0).hypot(p1.1 - q0.1) < 0.15)
        || ((p1.0 - q1.0).hypot(p1.1 - q1.1) < 0.15);
    if shared_endpoint {
        return None;
    }
    let ux = p1.0 - p0.0;
    let uz = p1.1 - p0.1;
    let vx = q1.0 - q0.0;
    let vz = q1.1 - q0.1;
    let denom = cross_2d(ux, uz, vx, vz);
    if denom.abs() <= 1e-6 {
        return None;
    }
    let wx = q0.0 - p0.0;
    let wz = q0.1 - p0.1;
    let s = cross_2d(wx, wz, vx, vz) / denom;
    let t = cross_2d(wx, wz, ux, uz) / denom;
    if (-1e-4..=1.0001).contains(&s) && (-1e-4..=1.0001).contains(&t) {
        Some((s.clamp(0.0, 1.0), t.clamp(0.0, 1.0)))
    } else {
        None
    }
}

#[inline]
fn bboxes_overlap(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> bool {
    a.1 >= b.0 && a.0 <= b.1 && a.3 >= b.2 && a.2 <= b.3
}

/// Traces a raw river polyline downhill from `(start_x, start_z)` using 24-direction
/// lookahead probes, valley-hugging elevation penalties, and target-water seeking.
fn trace_raw_river(
    world_seed: u64,
    world_ceiling: u32,
    id: SpringId,
    start_x: f32,
    start_z: f32,
    max_steps: usize,
    stream_seed: u64,
    is_starter: bool,
) -> Option<RawRiver> {
    if world_ceiling == 0 {
        return None;
    }
    if start_x * start_x + start_z * start_z
        < SPAWN_WATER_EXCLUSION_RADIUS * SPAWN_WATER_EXCLUSION_RADIUS
    {
        return None;
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let start_h = sample_surface_before_rivers(
        world_seed,
        world_ceiling,
        sea_level,
        start_x.round() as i32,
        start_z.round() as i32,
    );
    if start_h <= sea_level + 6 {
        return None;
    }

    let target = find_target_water_body(
        world_seed,
        world_ceiling,
        sea_level,
        start_x,
        start_z,
        start_h,
    );

    let mut nodes: Vec<RawNode> = Vec::with_capacity(max_steps + 2);
    let mut px = start_x;
    let mut pz = start_z;
    let mut prev_dir_x = 0.0_f32;
    let mut prev_dir_z = 0.0_f32;
    let mut current_water_y = start_h.max(sea_level + 4);
    let mut stalled_steps = 0_usize;
    let mut post_large_water_steps = 0_usize;
    let mut reached_large_water = false;
    let mut water_entry_target: Option<(f32, f32)> = None;

    let step_len = 14.0_f32;
    let dir_count = 24usize;

    for step_idx in 0..=max_steps {
        let h_here = sample_unrivered_height_with_ceiling(
            world_seed,
            world_ceiling,
            px.round() as i32,
            pz.round() as i32,
        );
        let prev_water_y = current_water_y;
        // Monotonic downhill rule: river water level never flows uphill.
        current_water_y = current_water_y.min(h_here).max(sea_level);
        if current_water_y < prev_water_y {
            stalled_steps = 0;
        } else {
            stalled_steps = stalled_steps.saturating_add(1);
        }

        let large_water_here = if h_here < sea_level {
            is_at_large_water_body(
                world_seed,
                world_ceiling,
                sea_level,
                px,
                pz,
                prev_dir_x,
                prev_dir_z,
            )
        } else {
            None
        };
        let is_submerged_mouth = large_water_here.is_some();

        let node_bank_scale = if h_here < sea_level || reached_large_water || is_submerged_mouth {
            0.0
        } else if current_water_y <= sea_level + 2 {
            ((h_here - sea_level) as f32 / 4.0).clamp(0.0, 1.0)
        } else {
            1.0
        };

        nodes.push(RawNode {
            x: px,
            z: pz,
            water_y: current_water_y,
            bank_scale: node_bank_scale,
        });

        let dist_from_start = (px - start_x).hypot(pz - start_z);
        if dist_from_start >= MAX_RIVER_DIST {
            break;
        }

        // Only stop in surface water if it's a genuinely large lake or ocean;
        // step 2-3 nodes into genuinely open water (local_depth >= 5) so the mouth never
        // terminates behind a shallow shoreline bar or biome-modulated coastal shelf.
        if h_here < sea_level && step_idx >= 1 {
            if let Some((wcx, wcz, _)) = large_water_here {
                reached_large_water = true;
                water_entry_target = Some((wcx, wcz));
                post_large_water_steps += 1;
                let local_depth = sea_level - h_here;
                if local_depth >= 5 || post_large_water_steps >= 3 {
                    break;
                }
            }
        }

        // Choose steepest valley-hugging path biased smoothly toward the large water target.
        let mut best_score = f32::INFINITY;
        let mut best_dx = prev_dir_x;
        let mut best_dz = prev_dir_z;
        let mut found_step = false;

        let probe_near = 22.0_f32;
        let probe_mid = 46.0_f32;

        let active_target = water_entry_target
            .map(|(x, z)| RiverTarget {
                x,
                z,
                is_large_water: true,
            })
            .or(target);

        let (has_target, to_tx, to_tz, dist_to_target, target_is_water) = match active_target {
            Some(t) => {
                let dtx = t.x - px;
                let dtz = t.z - pz;
                let d = dtx.hypot(dtz);
                if d > 1.0 {
                    (true, dtx / d, dtz / d, d, t.is_large_water)
                } else {
                    (false, 0.0, 0.0, 0.0, t.is_large_water)
                }
            }
            None => (false, 0.0, 0.0, f32::INFINITY, false),
        };

        let progress_frac = (dist_from_start / MAX_RIVER_DIST).clamp(0.0, 1.0);
        let meander_damp = if water_entry_target.is_some() {
            0.0
        } else if dist_to_target < 120.0 {
            (dist_to_target / 120.0).clamp(0.25, 1.0)
        } else {
            1.0
        };
        let meander_angle = ((step_idx as f32) * 0.44
            + (hash_2d_i32(stream_seed, step_idx as i32, 0) as f32) * 1.4)
            .sin()
            * 0.38
            * meander_damp;

        for d in 0..dir_count {
            let base_ang = (d as f32 / dir_count as f32) * std::f32::consts::TAU;
            let dx = base_ang.cos();
            let dz = base_ang.sin();

            // Prevent sharp U-turns
            if step_idx > 0 && (dx * prev_dir_x + dz * prev_dir_z) < -0.25 {
                continue;
            }

            let next_x = px + dx * step_len;
            let next_z = pz + dz * step_len;
            let mid_x = px + dx * (step_len * 0.5);
            let mid_z = pz + dz * (step_len * 0.5);

            // Keep rivers & bank blends clear of the starter outpost plateau (r < 24 protected zone + bank buffer).
            if next_x * next_x + next_z * next_z < 38.0 * 38.0
                || mid_x * mid_x + mid_z * mid_z < 36.0 * 36.0
            {
                continue;
            }

            // Prevent tight loops and any self-crossings along earlier segments.
            let loop_hit = (nodes.len() > 4
                && nodes[..nodes.len() - 3].iter().any(|n| {
                    let rx = next_x - n.x;
                    let rz = next_z - n.z;
                    rx * rx + rz * rz < 24.0 * 24.0
                }))
                || (nodes.len() >= 3
                    && nodes[..nodes.len() - 2].windows(2).any(|w| {
                        proper_segment_intersection_2d(
                            (px, pz),
                            (next_x, next_z),
                            (w[0].x, w[0].z),
                            (w[1].x, w[1].z),
                        )
                        .is_some()
                    }));
            if loop_hit {
                continue;
            }

            let h_mid = sample_surface_before_rivers(
                world_seed,
                world_ceiling,
                sea_level,
                mid_x.round() as i32,
                mid_z.round() as i32,
            );
            let h_next = sample_surface_before_rivers(
                world_seed,
                world_ceiling,
                sea_level,
                next_x.round() as i32,
                next_z.round() as i32,
            );

            // Once we've reached the ocean/large lake, never step back onto dry land.
            if reached_large_water
                && (h_next >= sea_level
                    || sample_unrivered_height_with_ceiling(
                        world_seed,
                        world_ceiling,
                        next_x.round() as i32,
                        next_z.round() as i32,
                    ) >= sea_level)
            {
                continue;
            }

            // Prevent rivers from driving into or cutting deeply through mountainsides:
            // reject any step whose exact unrivered terrain rises more than 11 blocks above current water level.
            if water_entry_target.is_none() && h_mid.max(h_next) >= sea_level {
                let exact_mid = sample_unrivered_height_with_ceiling(
                    world_seed,
                    world_ceiling,
                    mid_x.round() as i32,
                    mid_z.round() as i32,
                );
                let exact_next = sample_unrivered_height_with_ceiling(
                    world_seed,
                    world_ceiling,
                    next_x.round() as i32,
                    next_z.round() as i32,
                );
                if exact_mid > current_water_y + 11 || exact_next > current_water_y + 11 {
                    continue;
                }
            }

            let sx_near = (px + dx * probe_near).round() as i32;
            let sz_near = (pz + dz * probe_near).round() as i32;
            let sx_mid = (px + dx * probe_mid).round() as i32;
            let sz_mid = (pz + dz * probe_mid).round() as i32;

            let nh_near = sample_surface_before_rivers(
                world_seed,
                world_ceiling,
                sea_level,
                sx_near,
                sz_near,
            ) as f32;
            let nh_mid =
                sample_surface_before_rivers(world_seed, world_ceiling, sea_level, sx_mid, sz_mid)
                    as f32;

            // Clamp deep sea floor drops so local coastal cliffs don't overpower the chosen basin.
            let water_floor = (sea_level - 8) as f32;
            let eff_step = ((h_mid.max(h_next)) as f32).max(water_floor);
            let eff_near = nh_near.max(water_floor);
            let eff_mid = nh_mid.max(water_floor);
            let terrain_h = eff_step * 0.34 + eff_near * 0.38 + eff_mid * 0.28;
            let step_peak = (h_mid.max(h_next) as f32).max(nh_near);
            // Once a river enters an inlet/bay (`h_here < sea_level`), keep it flowing out through
            // the water rather than climbing back onto a coastal cape or peninsula.
            let land_exit_pen = if h_here < sea_level && h_next >= sea_level {
                85.0
            } else {
                0.0
            };
            let climb_pen = if water_entry_target.is_some() && step_peak < sea_level as f32 {
                0.0
            } else {
                let rise = (step_peak - current_water_y as f32).max(0.0);
                if rise <= 3.0 {
                    rise * 3.2
                } else {
                    let over = rise - 3.0;
                    9.6 + over * 9.5 + over * over * 2.2
                }
            } + land_exit_pen;

            let seek_bonus = if has_target {
                let base_w = if water_entry_target.is_some() {
                    42.0
                } else if target_is_water {
                    20.0
                } else {
                    15.0
                };
                let stall_boost = (stalled_steps as f32).min(5.0) * 3.2;
                let approach_boost = if dist_to_target < 150.0 { 18.0 } else { 0.0 };
                let progress_boost = progress_frac * 12.0;
                (dx * to_tx + dz * to_tz) * (base_w + stall_boost + approach_boost + progress_boost)
            } else {
                0.0
            };

            let momentum_bonus = if step_idx > 0 {
                let target_x = prev_dir_x * meander_angle.cos() - prev_dir_z * meander_angle.sin();
                let target_z = prev_dir_x * meander_angle.sin() + prev_dir_z * meander_angle.cos();
                (dx * target_x + dz * target_z) * 9.5
            } else {
                0.0
            };

            let cand_r = (px + dx * 12.0).hypot(pz + dz * 12.0);
            let near_r = (sx_near as f32).hypot(sz_near as f32);
            let min_spawn_r = cand_r.min(near_r);
            let spawn_avoid_pen = if min_spawn_r < SPAWN_WATER_EXCLUSION_RADIUS + 28.0 {
                (SPAWN_WATER_EXCLUSION_RADIUS + 28.0 - min_spawn_r) * 3.5
            } else {
                0.0
            };

            let score = terrain_h + climb_pen + spawn_avoid_pen - seek_bonus - momentum_bonus;
            if score < best_score {
                best_score = score;
                best_dx = dx;
                best_dz = dz;
                found_step = true;
            }
        }

        if !found_step {
            break;
        }

        prev_dir_x = best_dx;
        prev_dir_z = best_dz;
        px += best_dx * step_len;
        pz += best_dz * step_len;
    }

    if nodes.len() < 3 {
        return None;
    }

    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for n in &nodes {
        min_x = min_x.min(n.x);
        max_x = max_x.max(n.x);
        min_z = min_z.min(n.z);
        max_z = max_z.max(n.z);
    }

    let terminal_lake = if reached_large_water {
        None
    } else {
        let end_node = *nodes.last().unwrap();
        let dir_len = prev_dir_x.hypot(prev_dir_z);
        let (fx, fz) = if dir_len > 0.01 {
            (prev_dir_x / dir_len, prev_dir_z / dir_len)
        } else {
            (1.0, 0.0)
        };
        let jitter = hash_2d_i32(stream_seed ^ 0x7A4E, end_node.x as i32, end_node.z as i32) as f32;
        let base_radius = 18.0 + jitter * 6.0;
        let mut base_cx = end_node.x + fx * (base_radius * 0.72);
        let mut base_cz = end_node.z + fz * (base_radius * 0.72);
        if base_cx * base_cx + base_cz * base_cz < 68.0 * 68.0 {
            base_cx = end_node.x + fx * 3.0;
            base_cz = end_node.z + fz * 3.0;
        }
        let bank_scale = if end_node.water_y <= sea_level + 2 {
            0.0
        } else {
            0.75
        };
        min_x = min_x.min(base_cx - 56.0 - 12.0);
        max_x = max_x.max(base_cx + 56.0 + 12.0);
        min_z = min_z.min(base_cz - 56.0 - 12.0);
        max_z = max_z.max(base_cz + 56.0 + 12.0);
        Some(TerminalLakeSpec {
            base_cx,
            base_cz,
            base_radius,
            fx,
            fz,
            bank_scale,
        })
    };

    let pad = 56;
    let bbox = (
        min_x.floor() as i32 - pad,
        max_x.ceil() as i32 + pad,
        min_z.floor() as i32 - pad,
        max_z.ceil() as i32 + pad,
    );

    let priority = RiverPriority {
        reaches_large_water: reached_large_water,
        node_count: nodes.len() as u32,
        start_h,
        is_starter,
        tie_hash: spring_tie_hash(world_seed, id),
        rx: id.rx,
        rz: id.rz,
        slot: id.slot,
    };

    Some(RawRiver {
        id,
        priority,
        nodes,
        reached_large_water,
        terminal_lake,
        bbox,
    })
}

#[inline]
fn channel_half_width_for_discharge(discharge: f32) -> f32 {
    let eff_q = (discharge - 4.0).max(0.0);
    (2.2 + 0.96 * eff_q.sqrt()).clamp(2.2, 26.0)
}

#[inline]
fn channel_depth_for_discharge(discharge: f32, ceiling_depth_scale: f32) -> i32 {
    let eff_q = (discharge - 4.0).max(0.0);
    let q_norm = (eff_q / 42.0).powf(0.42);
    (3.0 + 9.2 * q_norm * ceiling_depth_scale)
        .round()
        .clamp(2.0, 24.0) as i32
}

#[inline]
fn push_segment_pair(segments: &mut Vec<RiverSegment>, a: RiverNode, b: RiverNode) {
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let len = (dx * dx + dz * dz).sqrt();
    if len < 0.25 {
        return;
    }
    let pad = a.half_width.max(b.half_width).ceil() as i32 + 16;
    segments.push(RiverSegment {
        x0: a.x,
        z0: a.z,
        x1: b.x,
        z1: b.z,
        y0: a.water_y,
        y1: b.water_y,
        w0: a.half_width,
        w1: b.half_width,
        d0: a.depth,
        d1: b.depth,
        b0: a.bank_scale,
        b1: b.bank_scale,
        s0: a.stream_strength,
        s1: b.stream_strength,
        flow_xz: [dx / len, dz / len],
        min_x: a.x.min(b.x).floor() as i32 - pad,
        max_x: a.x.max(b.x).ceil() as i32 + pad,
        min_z: a.z.min(b.z).floor() as i32 - pad,
        max_z: a.z.max(b.z).ceil() as i32 + pad,
    });
}

#[inline]
fn emit_terminal_lake_lobe(segments: &mut Vec<RiverSegment>, lake_node: RiverNode, flow: [f32; 2]) {
    let fx = flow[0];
    let fz = flow[1];
    let perp_x = -fz;
    let perp_z = fx;
    let lobe_span = lake_node.half_width * 0.55;
    let lx0 = lake_node.x - perp_x * lobe_span;
    let lz0 = lake_node.z - perp_z * lobe_span;
    let lx1 = lake_node.x + perp_x * lobe_span;
    let lz1 = lake_node.z + perp_z * lobe_span;
    let lobe_w = lake_node.half_width * 0.88;
    let lobe_pad = lobe_w.ceil() as i32 + 16;
    segments.push(RiverSegment {
        x0: lx0,
        z0: lz0,
        x1: lx1,
        z1: lz1,
        y0: lake_node.water_y,
        y1: lake_node.water_y,
        w0: lobe_w,
        w1: lobe_w,
        d0: lake_node.depth,
        d1: lake_node.depth,
        b0: lake_node.bank_scale,
        b1: lake_node.bank_scale,
        s0: lake_node.stream_strength,
        s1: lake_node.stream_strength,
        flow_xz: [fx, fz],
        min_x: lx0.min(lx1).floor() as i32 - lobe_pad,
        max_x: lx0.max(lx1).ceil() as i32 + lobe_pad,
        min_z: lz0.min(lz1).floor() as i32 - lobe_pad,
        max_z: lz0.max(lz1).ceil() as i32 + lobe_pad,
    });
    // Secondary angled lobe gives terminal lakes an organic asymmetric silhouette.
    let ang_x = fx * 0.80 - fz * 0.60;
    let ang_z = fx * 0.60 + fz * 0.80;
    let l2_span = lake_node.half_width * 0.42;
    let ax0 = lake_node.x - ang_x * l2_span * 0.5;
    let az0 = lake_node.z - ang_z * l2_span * 0.5;
    let ax1 = lake_node.x + ang_x * l2_span;
    let az1 = lake_node.z + ang_z * l2_span;
    let l2_w = lake_node.half_width * 0.72;
    let l2_pad = l2_w.ceil() as i32 + 16;
    segments.push(RiverSegment {
        x0: ax0,
        z0: az0,
        x1: ax1,
        z1: az1,
        y0: lake_node.water_y,
        y1: lake_node.water_y,
        w0: l2_w,
        w1: l2_w,
        d0: lake_node.depth,
        d1: lake_node.depth,
        b0: lake_node.bank_scale,
        b1: lake_node.bank_scale,
        s0: lake_node.stream_strength,
        s1: lake_node.stream_strength,
        flow_xz: [fx, fz],
        min_x: ax0.min(ax1).floor() as i32 - l2_pad,
        max_x: ax0.max(ax1).ceil() as i32 + l2_pad,
        min_z: az0.min(az1).floor() as i32 - l2_pad,
        max_z: az0.max(az1).ceil() as i32 + l2_pad,
    });
}

/// Standalone single-spring river builder (used by unit tests inspecting an isolated spring).
#[cfg(test)]
fn generate_river_from_spring(
    world_seed: u64,
    world_ceiling: u32,
    start_x: f32,
    start_z: f32,
    max_steps: usize,
    stream_seed: u64,
) -> Vec<RiverSegment> {
    let dummy_id = SpringId {
        rx: (start_x.floor() as i32).div_euclid(WATERSHED_REGION_SIZE),
        rz: (start_z.floor() as i32).div_euclid(WATERSHED_REGION_SIZE),
        slot: 0,
    };
    let Some(raw) = trace_raw_river(
        world_seed,
        world_ceiling,
        dummy_id,
        start_x,
        start_z,
        max_steps,
        stream_seed,
        false,
    ) else {
        return Vec::new();
    };
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let hydro = build_hydrology_from_inflows(&raw, sea_level, None, &[]);
    emit_segments_for_trunk(&hydro)
}

/// Returns the world `(x, z)` coordinates of the guaranteed starter spring near the seed's macro highland.
pub fn starter_spring_coords(world_seed: u64) -> (f32, f32) {
    let ((hx, hz), _, _, _) = crate::world::seed_macro_landmarks(world_seed);
    (hx as f32 * 0.94, hz as f32 * 0.94)
}

/// Generates unmerged [`RawRiver`]s for watershed region `(rx, rz)` (starter spring if applicable + best regional headwater).
fn generate_raw_region_rivers_uncached(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<RawRiver> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let sea_level = sea_level_for_ceiling(world_ceiling);
    let mut out = Vec::with_capacity(2);

    let (spring_x, spring_z) = starter_spring_coords(world_seed);
    let spring_rx = (spring_x.floor() as i32).div_euclid(WATERSHED_REGION_SIZE);
    let spring_rz = (spring_z.floor() as i32).div_euclid(WATERSHED_REGION_SIZE);
    let is_starter_region = rx == spring_rx && rz == spring_rz;
    if is_starter_region {
        if let Some(raw) = trace_raw_river(
            world_seed,
            world_ceiling,
            SpringId { rx, rz, slot: 0 },
            spring_x,
            spring_z,
            76,
            world_seed ^ 0x517E_AA01,
            true,
        ) {
            out.push(raw);
        }
    }

    let mut best_x = 0.0_f32;
    let mut best_z = 0.0_f32;
    let mut best_h = i32::MIN;
    let mut best_spring_score = f32::NEG_INFINITY;
    let region_seed = world_seed
        ^ ((rx as i64 as u64).wrapping_mul(0xA24B_AED4_963E_E407))
        ^ ((rz as i64 as u64).wrapping_mul(0x9FB2_1C65_1E98_DF25));

    let max_spring_alt =
        (((world_ceiling as i32 - sea_level).max(40) as f32) * 0.68).clamp(48.0, 680.0) as i32;

    for idx in 0..14 {
        let u = hash_2d_i32(region_seed, idx, 17) as f32;
        let v = hash_2d_i32(region_seed, idx, 73) as f32;
        let wx = ((rx as f32) + 0.08 + u * 0.84) * (WATERSHED_REGION_SIZE as f32);
        let wz = ((rz as f32) + 0.08 + v * 0.84) * (WATERSHED_REGION_SIZE as f32);
        if is_starter_region {
            let dsx = wx - spring_x;
            let dsz = wz - spring_z;
            if dsx * dsx + dsz * dsz < 72.0 * 72.0 {
                continue;
            }
        }
        let ix = wx.round() as i32;
        let iz = wz.round() as i32;
        let h = sample_surface_before_rivers(world_seed, world_ceiling, sea_level, ix, iz);
        if h < sea_level + 18 || h > sea_level + max_spring_alt {
            continue;
        }

        // Reject coastal capes, peninsulas, and inlet spits where open sea/inlet water lies within 40m.
        let mut near_coast = false;
        for dir_i in 0..8 {
            let ang = (dir_i as f32) * (std::f32::consts::TAU / 8.0);
            let cx = (wx + ang.cos() * 40.0).round() as i32;
            let cz = (wz + ang.sin() * 40.0).round() as i32;
            if sample_surface_before_rivers(world_seed, world_ceiling, sea_level, cx, cz)
                < sea_level
            {
                near_coast = true;
                break;
            }
        }
        if near_coast {
            continue;
        }

        // Favor upland foothill headwaters and occasional alpine snowmelt benches/cirques
        // (for natural mountain waterfalls), while rejecting sheer vertical cliff faces.
        let h_px = sample_surface_before_rivers(world_seed, world_ceiling, sea_level, ix + 10, iz);
        let h_nx = sample_surface_before_rivers(world_seed, world_ceiling, sea_level, ix - 10, iz);
        let h_pz = sample_surface_before_rivers(world_seed, world_ceiling, sea_level, ix, iz + 10);
        let h_nz = sample_surface_before_rivers(world_seed, world_ceiling, sea_level, ix, iz - 10);
        let min_10m = h_px.min(h_nx).min(h_pz).min(h_nz);
        let relief_10m = (h - h_px)
            .abs()
            .max((h - h_nx).abs())
            .max((h - h_pz).abs())
            .max((h - h_nz).abs()) as f32;
        let alt = (h - sea_level) as f32;
        let is_alpine_snowmelt = alt >= 180.0 && min_10m <= h - 4 && relief_10m <= 28.0;
        if relief_10m > 16.0 && !is_alpine_snowmelt {
            continue;
        }
        let spring_score = if is_alpine_snowmelt {
            // Uncommon (~20%) high-mountain snowmelt watersheds that feed waterfalls
            let snow_roll = hash_2d_i32(region_seed ^ 0x5A0E, idx, 91) as f32;
            if snow_roll < 0.22 {
                160.0 - (relief_10m - 10.0).max(0.0) * 3.5
            } else {
                95.0 - (alt - 180.0) * 0.25 - (relief_10m - 10.0).max(0.0) * 4.0
            }
        } else {
            let spire_pen = (alt - 135.0).max(0.0) * 1.15 + (relief_10m - 7.0).max(0.0) * 6.0;
            alt.min(135.0) - spire_pen
        };
        if spring_score > best_spring_score {
            best_spring_score = spring_score;
            best_h = h;
            best_x = wx;
            best_z = wz;
        }
    }

    if best_h > sea_level + 12 && (best_x * best_x + best_z * best_z) > 48.0 * 48.0 {
        if let Some(raw) = trace_raw_river(
            world_seed,
            world_ceiling,
            SpringId { rx, rz, slot: 1 },
            best_x,
            best_z,
            82,
            region_seed,
            false,
        ) {
            out.push(raw);
        }
    }

    out
}

fn cached_raw_region_rivers(world_seed: u64, ceiling: u32, rx: i32, rz: i32) -> Arc<Vec<RawRiver>> {
    let key = (world_seed, ceiling, rx, rz);
    if let Some(hit) = LOCAL_RAW_RIVER_CACHE.with(|c| c.borrow().get(&key)) {
        return hit;
    }
    if let Ok(global) = global_raw_river_cache().lock() {
        if let Some(hit) = global.get(&key) {
            LOCAL_RAW_RIVER_CACHE.with(|c| c.borrow_mut().insert(key, hit.clone()));
            return hit;
        }
    }
    let computed = Arc::new(generate_raw_region_rivers_uncached(
        world_seed, ceiling, rx, rz,
    ));
    if let Ok(mut global) = global_raw_river_cache().lock() {
        if let Some(existing) = global.get(&key) {
            LOCAL_RAW_RIVER_CACHE.with(|c| c.borrow_mut().insert(key, existing.clone()));
            return existing;
        }
        global.insert(key, computed.clone());
    }
    LOCAL_RAW_RIVER_CACHE.with(|c| c.borrow_mut().insert(key, computed.clone()));
    computed
}

fn find_raw_river(world_seed: u64, ceiling: u32, id: SpringId) -> Option<RawRiver> {
    let region = cached_raw_region_rivers(world_seed, ceiling, id.rx, id.rz);
    region.iter().find(|r| r.id == id).cloned()
}

/// Fast bounding-box-filtered proximity test between two raw river polylines (and any
/// terminal lake basin on `b`), avoiding full segment-to-segment distance math when far apart.
fn raw_polylines_within_bound(a: &RawRiver, b: &RawRiver, max_dist: f32) -> bool {
    for wa in a.nodes.windows(2) {
        let p0 = (wa[0].x, wa[0].z);
        let p1 = (wa[1].x, wa[1].z);
        let a_min_x = p0.0.min(p1.0) - max_dist;
        let a_max_x = p0.0.max(p1.0) + max_dist;
        let a_min_z = p0.1.min(p1.1) - max_dist;
        let a_max_z = p0.1.max(p1.1) + max_dist;
        for wb in b.nodes.windows(2) {
            let q0 = (wb[0].x, wb[0].z);
            let q1 = (wb[1].x, wb[1].z);
            if q0.0.max(q1.0) < a_min_x
                || q0.0.min(q1.0) > a_max_x
                || q0.1.max(q1.1) < a_min_z
                || q0.1.min(q1.1) > a_max_z
            {
                continue;
            }
            let (_, _, d) = segment_closest_points_2d(p0, p1, q0, q1);
            if d <= max_dist {
                return true;
            }
        }
        if let Some(lake) = b.terminal_lake {
            let r_pad = lake.base_radius + max_dist;
            if lake.base_cx + r_pad >= p0.0.min(p1.0)
                && lake.base_cx - r_pad <= p0.0.max(p1.0)
                && lake.base_cz + r_pad >= p0.1.min(p1.1)
                && lake.base_cz - r_pad <= p0.1.max(p1.1)
            {
                let (_, d) =
                    point_to_segment_proj(lake.base_cx, lake.base_cz, p0.0, p0.1, p1.0, p1.1);
                if d <= r_pad {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Clone, Copy)]
struct ActiveTrunkSeg {
    p0: (f32, f32),
    p1: (f32, f32),
    upstream_target: ConfluenceTarget,
    downstream_target: ConfluenceTarget,
    next_downstream_target: Option<(ConfluenceTarget, (f32, f32))>,
}

struct ActiveTrunk {
    id: SpringId,
    segs: Vec<ActiveTrunkSeg>,
    lake: Option<(TerminalLakeSpec, (f32, f32))>,
}

fn build_active_trunk(raw: &RawRiver, disp: RiverDisposition) -> Option<ActiveTrunk> {
    match disp {
        RiverDisposition::AbsorbedAtSource { .. } => None,
        RiverDisposition::IndependentTrunk => {
            let n = raw.nodes.len();
            let mut segs = Vec::with_capacity(n);
            for i in 0..n - 1 {
                let next_down = if i + 2 < n {
                    Some((
                        ConfluenceTarget::ChannelNode {
                            trunk_id: raw.id,
                            trunk_node_idx: i + 2,
                        },
                        (raw.nodes[i + 2].x, raw.nodes[i + 2].z),
                    ))
                } else {
                    None
                };
                segs.push(ActiveTrunkSeg {
                    p0: (raw.nodes[i].x, raw.nodes[i].z),
                    p1: (raw.nodes[i + 1].x, raw.nodes[i + 1].z),
                    upstream_target: ConfluenceTarget::ChannelNode {
                        trunk_id: raw.id,
                        trunk_node_idx: i,
                    },
                    downstream_target: ConfluenceTarget::ChannelNode {
                        trunk_id: raw.id,
                        trunk_node_idx: i + 1,
                    },
                    next_downstream_target: next_down,
                });
            }
            let lake = raw
                .terminal_lake
                .map(|spec| (spec, (raw.nodes[n - 1].x, raw.nodes[n - 1].z)));
            Some(ActiveTrunk {
                id: raw.id,
                segs,
                lake,
            })
        }
        RiverDisposition::MergesInto(hit) => {
            let last = hit.last_keep_idx.min(raw.nodes.len() - 1);
            let mut segs = Vec::with_capacity(last + 1);
            for i in 0..last {
                let next_down = if i + 2 <= last {
                    Some((
                        ConfluenceTarget::ChannelNode {
                            trunk_id: raw.id,
                            trunk_node_idx: i + 2,
                        },
                        (raw.nodes[i + 2].x, raw.nodes[i + 2].z),
                    ))
                } else {
                    Some((hit.target, (hit.join_x, hit.join_z)))
                };
                segs.push(ActiveTrunkSeg {
                    p0: (raw.nodes[i].x, raw.nodes[i].z),
                    p1: (raw.nodes[i + 1].x, raw.nodes[i + 1].z),
                    upstream_target: ConfluenceTarget::ChannelNode {
                        trunk_id: raw.id,
                        trunk_node_idx: i,
                    },
                    downstream_target: ConfluenceTarget::ChannelNode {
                        trunk_id: raw.id,
                        trunk_node_idx: i + 1,
                    },
                    next_downstream_target: next_down,
                });
            }
            segs.push(ActiveTrunkSeg {
                p0: (raw.nodes[last].x, raw.nodes[last].z),
                p1: (hit.join_x, hit.join_z),
                upstream_target: ConfluenceTarget::ChannelNode {
                    trunk_id: raw.id,
                    trunk_node_idx: last,
                },
                downstream_target: hit.target,
                next_downstream_target: None,
            });
            Some(ActiveTrunk {
                id: raw.id,
                segs,
                lake: None,
            })
        }
    }
}

fn connector_crosses_any_active_trunk(
    b0: (f32, f32),
    join_pt: (f32, f32),
    trunks: &[ActiveTrunk],
) -> Option<(f32, ActiveTrunkSeg)> {
    let mut earliest: Option<(f32, ActiveTrunkSeg)> = None;
    for trunk in trunks {
        for &seg in &trunk.segs {
            if let Some((s, _)) = proper_segment_intersection_2d(b0, join_pt, seg.p0, seg.p1) {
                if earliest.map(|(bs, _)| s < bs).unwrap_or(true) {
                    earliest = Some((s, seg));
                }
            }
        }
        if let Some((spec, inlet_pt)) = trunk.lake {
            let lake_center = (spec.base_cx, spec.base_cz);
            let entry_seg = ActiveTrunkSeg {
                p0: inlet_pt,
                p1: lake_center,
                upstream_target: ConfluenceTarget::ChannelNode {
                    trunk_id: trunk.id,
                    trunk_node_idx: trunk.segs.len(),
                },
                downstream_target: ConfluenceTarget::TerminalLake { trunk_id: trunk.id },
                next_downstream_target: None,
            };
            if let Some((s, _)) = proper_segment_intersection_2d(b0, join_pt, inlet_pt, lake_center)
            {
                if earliest.map(|(bs, _)| s < bs).unwrap_or(true) {
                    earliest = Some((s, entry_seg));
                }
            }
            let perp_x = -spec.fz;
            let perp_z = spec.fx;
            let lobe_span = 56.0 * 0.55;
            let l0 = (
                spec.base_cx - perp_x * lobe_span,
                spec.base_cz - perp_z * lobe_span,
            );
            let l1 = (
                spec.base_cx + perp_x * lobe_span,
                spec.base_cz + perp_z * lobe_span,
            );
            if let Some((s, _)) = proper_segment_intersection_2d(b0, join_pt, l0, l1) {
                if earliest.map(|(bs, _)| s < bs).unwrap_or(true) {
                    earliest = Some((s, entry_seg));
                }
            }
            let ang_x = spec.fx * 0.80 - spec.fz * 0.60;
            let ang_z = spec.fx * 0.60 + spec.fz * 0.80;
            let l2_span = 56.0 * 0.42;
            let a0 = (
                spec.base_cx - ang_x * l2_span * 0.5,
                spec.base_cz - ang_z * l2_span * 0.5,
            );
            let a1 = (
                spec.base_cx + ang_x * l2_span,
                spec.base_cz + ang_z * l2_span,
            );
            if let Some((s, _)) = proper_segment_intersection_2d(b0, join_pt, a0, a1) {
                if earliest.map(|(bs, _)| s < bs).unwrap_or(true) {
                    earliest = Some((s, entry_seg));
                }
            }
        }
    }
    earliest
}

fn connector_crosses_own_prefix(b0: (f32, f32), join_pt: (f32, f32), prefix: &[RawNode]) -> bool {
    if join_pt.0 * join_pt.0 + join_pt.1 * join_pt.1 < 38.0 * 38.0 {
        return true;
    }
    let mid_x = (b0.0 + join_pt.0) * 0.5;
    let mid_z = (b0.1 + join_pt.1) * 0.5;
    if mid_x * mid_x + mid_z * mid_z < 36.0 * 36.0 {
        return true;
    }
    prefix.windows(2).any(|w| {
        proper_segment_intersection_2d(b0, join_pt, (w[0].x, w[0].z), (w[1].x, w[1].z)).is_some()
    })
}

fn connector_cuts_ridge(
    world_seed: u64,
    ceiling: u32,
    sea_level: i32,
    b0: (f32, f32),
    join_pt: (f32, f32),
    b0_water_y: i32,
) -> bool {
    for frac in [0.33_f32, 0.67] {
        let mx = (b0.0 + (join_pt.0 - b0.0) * frac).round() as i32;
        let mz = (b0.1 + (join_pt.1 - b0.1) * frac).round() as i32;
        let mh = sample_surface_before_rivers(world_seed, ceiling, sea_level, mx, mz);
        if mh >= sea_level && mh > b0_water_y + 9 {
            return true;
        }
    }
    false
}

/// Determines whether `raw` remains an independent trunk, merges into a higher-priority trunk,
/// or is absorbed at its source, while guaranteeing zero self-crossings or inter-river crossings.
fn resolve_disposition_uncached(world_seed: u64, ceiling: u32, raw: &RawRiver) -> RiverDisposition {
    let sea_level = sea_level_for_ceiling(ceiling);
    let min_rx = (raw.bbox.0 - MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);
    let max_rx = (raw.bbox.1 + MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);
    let min_rz = (raw.bbox.2 - MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);
    let max_rz = (raw.bbox.3 + MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);

    let mut active_trunks = Vec::new();
    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            let neighbors = cached_raw_region_rivers(world_seed, ceiling, rx, rz);
            for cand in neighbors.iter() {
                let padded_cand_bbox = (
                    cand.bbox.0 - 48,
                    cand.bbox.1 + 48,
                    cand.bbox.2 - 48,
                    cand.bbox.3 + 48,
                );
                if cand.priority <= raw.priority || !bboxes_overlap(raw.bbox, padded_cand_bbox) {
                    continue;
                }
                if !raw_polylines_within_bound(raw, cand, RAW_INTERACTION_BOUND) {
                    continue;
                }
                let cand_disp = cached_river_disposition(world_seed, ceiling, cand);
                if let Some(active) = build_active_trunk(cand, cand_disp) {
                    active_trunks.push(active);
                }
            }
        }
    }

    if active_trunks.is_empty() {
        return RiverDisposition::IndependentTrunk;
    }

    for j in 0..raw.nodes.len() - 1 {
        let b0 = (raw.nodes[j].x, raw.nodes[j].z);
        let b1 = (raw.nodes[j + 1].x, raw.nodes[j + 1].z);
        let b0_y = raw.nodes[j].water_y;

        #[derive(Clone, Copy)]
        enum HitCandidate {
            Seg {
                s_b: f32,
                dist: f32,
                seg: ActiveTrunkSeg,
            },
            Lake {
                s_b: f32,
                dist: f32,
                trunk_id: SpringId,
                spec: TerminalLakeSpec,
                inlet_idx_pt: (f32, f32),
            },
        }

        let mut best_hit: Option<HitCandidate> = None;
        let is_better = |sb: f32, d: f32, cur: &Option<HitCandidate>| -> bool {
            match cur {
                None => true,
                Some(HitCandidate::Seg {
                    s_b: cs, dist: cd, ..
                })
                | Some(HitCandidate::Lake {
                    s_b: cs, dist: cd, ..
                }) => {
                    let sb_key = (sb * 50.0).round();
                    let cs_key = (*cs * 50.0).round();
                    (d == 0.0 && *cd > 0.0 && sb <= *cs + 0.15)
                        || (sb_key < cs_key && !(*cd == 0.0 && d > 0.0 && *cs <= sb + 0.15))
                        || (sb_key == cs_key && d < *cd)
                }
            }
        };

        for trunk in &active_trunks {
            for &seg in &trunk.segs {
                let (s_b, _t_a, dist) = segment_closest_points_2d(b0, b1, seg.p0, seg.p1);
                if dist <= CHANNEL_CAPTURE_DIST {
                    if dist > 0.5
                        && connector_cuts_ridge(world_seed, ceiling, sea_level, b0, seg.p1, b0_y)
                        && connector_cuts_ridge(world_seed, ceiling, sea_level, b0, seg.p0, b0_y)
                    {
                        continue;
                    }
                    if is_better(s_b, dist, &best_hit) {
                        best_hit = Some(HitCandidate::Seg { s_b, dist, seg });
                    }
                }
            }
            if let Some((spec, inlet_pt)) = trunk.lake {
                let (s_b, dist) =
                    point_to_segment_proj(spec.base_cx, spec.base_cz, b0.0, b0.1, b1.0, b1.1);
                let lake_cap = (spec.base_radius * 1.25 + 16.0).clamp(24.0, 56.0) + 10.0;
                if dist <= lake_cap && is_better(s_b, dist, &best_hit) {
                    best_hit = Some(HitCandidate::Lake {
                        s_b,
                        dist,
                        trunk_id: trunk.id,
                        spec,
                        inlet_idx_pt: inlet_pt,
                    });
                }
            }
        }

        let Some(hit) = best_hit else {
            continue;
        };

        if j == 0 {
            let (trunk_id, trunk_node_idx) = match hit {
                HitCandidate::Seg { seg, .. } => match seg.downstream_target {
                    ConfluenceTarget::ChannelNode {
                        trunk_id,
                        trunk_node_idx,
                    } => (trunk_id, trunk_node_idx),
                    ConfluenceTarget::TerminalLake { trunk_id } => (trunk_id, 0),
                },
                HitCandidate::Lake { trunk_id, .. } => (trunk_id, 0),
            };
            return RiverDisposition::AbsorbedAtSource {
                trunk_id,
                trunk_node_idx,
            };
        }

        // Incoming direction into b0 for smooth Y-confluence angle selection
        let prev_pt = (raw.nodes[j - 1].x, raw.nodes[j - 1].z);
        let in_dx = b0.0 - prev_pt.0;
        let in_dz = b0.1 - prev_pt.1;
        let in_len = in_dx.hypot(in_dz).max(1e-4);
        let in_ux = in_dx / in_len;
        let in_uz = in_dz / in_len;
        let own_prefix = &raw.nodes[..=j];

        match hit {
            HitCandidate::Lake {
                trunk_id,
                spec,
                inlet_idx_pt,
                ..
            } => {
                let to_cx = spec.base_cx - b0.0;
                let to_cz = spec.base_cz - b0.1;
                let to_len = to_cx.hypot(to_cz).max(1e-4);
                let plunge_dist = (to_len - spec.base_radius * 0.62).max(4.0);
                let join_pt = (
                    b0.0 + (to_cx / to_len) * plunge_dist,
                    b0.1 + (to_cz / to_len) * plunge_dist,
                );
                if let Some((_, crossed_seg)) =
                    connector_crosses_any_active_trunk(b0, join_pt, &active_trunks)
                {
                    let (target, pt) =
                        if !connector_crosses_own_prefix(b0, crossed_seg.p1, own_prefix)
                            && connector_crosses_any_active_trunk(
                                b0,
                                crossed_seg.p1,
                                &active_trunks,
                            )
                            .is_none()
                        {
                            (crossed_seg.downstream_target, crossed_seg.p1)
                        } else {
                            (crossed_seg.upstream_target, crossed_seg.p0)
                        };
                    if !connector_crosses_own_prefix(b0, pt, own_prefix)
                        && connector_crosses_any_active_trunk(b0, pt, &active_trunks).is_none()
                    {
                        return RiverDisposition::MergesInto(ConfluenceHit {
                            target,
                            last_keep_idx: j,
                            join_x: pt.0,
                            join_z: pt.1,
                        });
                    }
                } else if !connector_crosses_own_prefix(b0, join_pt, own_prefix) {
                    let _ = inlet_idx_pt;
                    return RiverDisposition::MergesInto(ConfluenceHit {
                        target: ConfluenceTarget::TerminalLake { trunk_id },
                        last_keep_idx: j,
                        join_x: join_pt.0,
                        join_z: join_pt.1,
                    });
                }
                return RiverDisposition::AbsorbedAtSource {
                    trunk_id,
                    trunk_node_idx: 0,
                };
            }
            HitCandidate::Seg { seg, .. } => {
                // Score candidate confluence vertices on the trunk by forward continuation and
                // downstream Y-angle alignment with the trunk river's flow vector.
                let t_dx = seg.p1.0 - seg.p0.0;
                let t_dz = seg.p1.1 - seg.p0.1;
                let t_len = t_dx.hypot(t_dz).max(1e-4);
                let trunk_ux = t_dx / t_len;
                let trunk_uz = t_dz / t_len;

                let mut raw_cands: Vec<(ConfluenceTarget, (f32, f32), bool)> =
                    Vec::with_capacity(3);
                if let Some((nd_t, nd_pt)) = seg.next_downstream_target {
                    raw_cands.push((nd_t, nd_pt, true));
                }
                raw_cands.push((seg.downstream_target, seg.p1, false));
                raw_cands.push((seg.upstream_target, seg.p0, false));

                let mut scored: Vec<(f32, ConfluenceTarget, (f32, f32))> = Vec::with_capacity(3);
                for &(cand_target, cand_pt, is_far_down) in &raw_cands {
                    let cdx = cand_pt.0 - b0.0;
                    let cdz = cand_pt.1 - b0.1;
                    let clen = cdx.hypot(cdz);
                    if is_far_down && clen > 46.0 {
                        continue;
                    }
                    let (cux, cuz) = if clen > 1e-4 {
                        (cdx / clen, cdz / clen)
                    } else {
                        (in_ux, in_uz)
                    };
                    let align_in = cux * in_ux + cuz * in_uz;
                    let align_trunk = cux * trunk_ux + cuz * trunk_uz;
                    if is_far_down && align_in < 0.05 {
                        continue;
                    }
                    let score = align_in * 1.35 + align_trunk * 1.15 - (clen / 46.0) * 0.45;
                    scored.push((score, cand_target, cand_pt));
                }
                scored.sort_by(|a, b| b.0.total_cmp(&a.0));

                for &(_, cand_target, cand_pt) in &scored {
                    let cdx = cand_pt.0 - b0.0;
                    let cdz = cand_pt.1 - b0.1;
                    let clen = cdx.hypot(cdz);
                    let foldback =
                        clen > 1e-4 && ((cdx / clen) * in_ux + (cdz / clen) * in_uz) < -0.65;
                    if !foldback
                        && !connector_crosses_own_prefix(b0, cand_pt, own_prefix)
                        && connector_crosses_any_active_trunk(b0, cand_pt, &active_trunks).is_none()
                    {
                        return RiverDisposition::MergesInto(ConfluenceHit {
                            target: cand_target,
                            last_keep_idx: j,
                            join_x: cand_pt.0,
                            join_z: cand_pt.1,
                        });
                    }
                }

                // Fallback if a sharp bend intervened along b0 -> cand_pt: snap directly to the first crossed segment's clean vertex.
                let primary_pt = scored.first().map(|x| x.2).unwrap_or(seg.p1);
                if let Some((_, first_crossed)) =
                    connector_crosses_any_active_trunk(b0, primary_pt, &active_trunks)
                {
                    for (ft, fpt) in [
                        (first_crossed.downstream_target, first_crossed.p1),
                        (first_crossed.upstream_target, first_crossed.p0),
                    ] {
                        if !connector_crosses_own_prefix(b0, fpt, own_prefix)
                            && connector_crosses_any_active_trunk(b0, fpt, &active_trunks).is_none()
                        {
                            return RiverDisposition::MergesInto(ConfluenceHit {
                                target: ft,
                                last_keep_idx: j,
                                join_x: fpt.0,
                                join_z: fpt.1,
                            });
                        }
                    }

                    // Ultra-rare tight corner fallback: step back one node on R if possible, else absorb.
                    if j >= 2 {
                        let prev_b = (raw.nodes[j - 1].x, raw.nodes[j - 1].z);
                        let prev_prefix = &raw.nodes[..=j - 1];
                        if !connector_crosses_own_prefix(prev_b, first_crossed.p1, prev_prefix)
                            && connector_crosses_any_active_trunk(
                                prev_b,
                                first_crossed.p1,
                                &active_trunks,
                            )
                            .is_none()
                        {
                            return RiverDisposition::MergesInto(ConfluenceHit {
                                target: first_crossed.downstream_target,
                                last_keep_idx: j - 1,
                                join_x: first_crossed.p1.0,
                                join_z: first_crossed.p1.1,
                            });
                        }
                    }
                    let trunk_id = first_crossed.downstream_target.trunk_id();
                    return RiverDisposition::AbsorbedAtSource {
                        trunk_id,
                        trunk_node_idx: 0,
                    };
                }

                let trunk_id = seg.downstream_target.trunk_id();
                return RiverDisposition::AbsorbedAtSource {
                    trunk_id,
                    trunk_node_idx: 0,
                };
            }
        }
    }

    if !raw.reached_large_water {
        if let Some(spec) = raw.terminal_lake {
            let last = raw.nodes.len() - 1;
            let last_pt = (raw.nodes[last].x, raw.nodes[last].z);
            let lake_c = (spec.base_cx, spec.base_cz);
            let perp_x = -spec.fz;
            let perp_z = spec.fx;
            let lobe_span = 56.0 * 0.55;
            let l0 = (
                spec.base_cx - perp_x * lobe_span,
                spec.base_cz - perp_z * lobe_span,
            );
            let l1 = (
                spec.base_cx + perp_x * lobe_span,
                spec.base_cz + perp_z * lobe_span,
            );
            let ang_x = spec.fx * 0.80 - spec.fz * 0.60;
            let ang_z = spec.fx * 0.60 + spec.fz * 0.80;
            let l2_span = 56.0 * 0.42;
            let a0 = (
                spec.base_cx - ang_x * l2_span * 0.5,
                spec.base_cz - ang_z * l2_span * 0.5,
            );
            let a1 = (
                spec.base_cx + ang_x * l2_span,
                spec.base_cz + ang_z * l2_span,
            );
            let mut crossed_opt = None;
            for (p0, p1) in [(last_pt, lake_c), (l0, l1), (a0, a1)] {
                if let Some((_, crossed_seg)) =
                    connector_crosses_any_active_trunk(p0, p1, &active_trunks)
                {
                    crossed_opt = Some(crossed_seg);
                    break;
                }
            }
            if let Some(crossed_seg) = crossed_opt {
                for k in (1..=last).rev() {
                    let kb = (raw.nodes[k].x, raw.nodes[k].z);
                    let k_prefix = &raw.nodes[..=k];
                    for (ft, fpt) in [
                        (crossed_seg.downstream_target, crossed_seg.p1),
                        (crossed_seg.upstream_target, crossed_seg.p0),
                    ] {
                        if !connector_crosses_own_prefix(kb, fpt, k_prefix)
                            && connector_crosses_any_active_trunk(kb, fpt, &active_trunks).is_none()
                        {
                            return RiverDisposition::MergesInto(ConfluenceHit {
                                target: ft,
                                last_keep_idx: k,
                                join_x: fpt.0,
                                join_z: fpt.1,
                            });
                        }
                    }
                }
                return RiverDisposition::AbsorbedAtSource {
                    trunk_id: crossed_seg.downstream_target.trunk_id(),
                    trunk_node_idx: 0,
                };
            }
        }
    }

    RiverDisposition::IndependentTrunk
}

fn cached_river_disposition(world_seed: u64, ceiling: u32, raw: &RawRiver) -> RiverDisposition {
    let key = (world_seed, ceiling, raw.id);
    if let Some(hit) = LOCAL_TRUNCATION_CACHE.with(|c| c.borrow().get(&key)) {
        return hit;
    }
    if let Ok(global) = global_truncation_cache().lock() {
        if let Some(hit) = global.get(&key) {
            LOCAL_TRUNCATION_CACHE.with(|c| c.borrow_mut().insert(key, hit));
            return hit;
        }
    }
    let computed = resolve_disposition_uncached(world_seed, ceiling, raw);
    if let Ok(mut global) = global_truncation_cache().lock() {
        if let Some(existing) = global.get(&key) {
            LOCAL_TRUNCATION_CACHE.with(|c| c.borrow_mut().insert(key, existing));
            return existing;
        }
        global.insert(key, computed);
    }
    LOCAL_TRUNCATION_CACHE.with(|c| c.borrow_mut().insert(key, computed));
    computed
}

#[derive(Clone, Copy)]
struct TributaryInflow {
    node_idx: usize,
    discharge: f32,
    arrival_y: Option<i32>,
    into_terminal_lake: bool,
}

/// Computes channel widths, depths, monotonic water elevations, estuary mouth tapering, and
/// optional terminal lake geometry from `raw` and all direct [`TributaryInflow`]s.
fn build_hydrology_from_inflows(
    raw: &RawRiver,
    sea_level: i32,
    keep_up_to: Option<usize>,
    inflows: &[TributaryInflow],
) -> RiverHydrology {
    let active_len = keep_up_to
        .map(|k| (k + 1).min(raw.nodes.len()))
        .unwrap_or(raw.nodes.len());
    let is_independent_trunk = keep_up_to.is_none();

    let mut water_ys: Vec<i32> = raw.nodes[..active_len]
        .iter()
        .map(|n| n.water_y.max(sea_level))
        .collect();
    let mut added_q = vec![0.0_f32; active_len];
    let mut min_confluence_q = vec![0.0_f32; active_len];
    let mut lake_extra_q = 0.0_f32;

    for inf in inflows {
        if inf.into_terminal_lake {
            lake_extra_q += inf.discharge;
            if let Some(ay) = inf.arrival_y {
                let last_i = active_len - 1;
                let min_allowed = raw.nodes[last_i].water_y.saturating_sub(4).max(sea_level);
                water_ys[last_i] = water_ys[last_i].min(ay.max(min_allowed)).max(sea_level);
            }
        } else {
            let idx = inf.node_idx.min(active_len - 1);
            if let Some(ay) = inf.arrival_y {
                let min_allowed = raw.nodes[idx].water_y.saturating_sub(4).max(sea_level);
                water_ys[idx] = water_ys[idx].min(ay.max(min_allowed)).max(sea_level);
            }
            min_confluence_q[idx] = min_confluence_q[idx].max(inf.discharge + 2.0);
            // Ramp tributary discharge across the confluence node and one step downstream
            // so the merged trunk immediately becomes wider than both incoming branches.
            if idx + 1 < active_len {
                added_q[idx] += inf.discharge * 0.70;
                added_q[idx + 1] += inf.discharge * 0.30;
            } else {
                added_q[idx] += inf.discharge;
            }
        }
    }

    // Enforce strict monotonic downhill water surface after applying tributary elevation constraints.
    for i in 1..active_len {
        water_ys[i] = water_ys[i].min(water_ys[i - 1]).max(sea_level);
    }

    let ceiling_depth_scale = ((sea_level as f32) / 1_000.0).clamp(0.40, 1.85);
    let reach_scale = if is_independent_trunk {
        ((raw.nodes.len() as f32) / 26.0).clamp(0.55, 1.0)
    } else {
        1.0
    };
    let grand_trunk_boost = if is_independent_trunk && !raw.nodes.is_empty() {
        let roll = hash_2d_i32(
            0x4752_414E_4452_4956,
            raw.nodes[0].x.round() as i32,
            raw.nodes[0].z.round() as i32,
        );
        if roll > 0.70 {
            1.55_f32
        } else {
            1.0_f32
        }
    } else {
        1.0_f32
    };

    let mut nodes = Vec::with_capacity(active_len);
    let mut cumulative_trib_q = 0.0_f32;
    let mut running_q_floor = 0.0_f32;
    let mut final_q = 4.0_f32;

    for i in 0..active_len {
        cumulative_trib_q += added_q[i];
        running_q_floor = running_q_floor.max(min_confluence_q[i]);
        let local_runoff = (i as f32) * reach_scale;
        let q = ((4.0 + local_runoff + cumulative_trib_q) * grand_trunk_boost).max(running_q_floor);
        final_q = q;
        let rn = raw.nodes[i];
        let mut half_width = channel_half_width_for_discharge(q);
        let r = rn.x.hypot(rn.z);
        if r < 54.0 {
            half_width = half_width.min((r - 26.0).max(2.0));
        }
        nodes.push(RiverNode {
            x: rn.x,
            z: rn.z,
            water_y: water_ys[i],
            half_width,
            depth: channel_depth_for_discharge(q, ceiling_depth_scale),
            bank_scale: rn.bank_scale,
            stream_strength: 1.0,
        });
    }

    let reached_large_water = is_independent_trunk && raw.reached_large_water;
    if reached_large_water {
        // Flare mouth channel into open water (wider for merged multi-tributary rivers),
        // taper bank reshaping to 0, and smoothly decelerate river current/texture strength
        // across the estuary mouth so it blends seamlessly into ocean/lake water.
        if active_len >= 3 {
            nodes[active_len - 3].stream_strength = 0.72;
        }
        if active_len >= 2 {
            nodes[active_len - 2].bank_scale *= 0.45;
            nodes[active_len - 2].stream_strength = 0.30;
        }
        if let Some(last) = nodes.last_mut() {
            let mouth_flare = 3.0 + ((cumulative_trib_q / 36.0).sqrt() * 1.6).min(6.0);
            last.bank_scale = 0.0;
            last.stream_strength = 0.0;
            last.half_width = (last.half_width + mouth_flare).clamp(10.0, 30.0);
            last.depth = (last.depth + 2).clamp(5, 24);
        }
    }

    let (terminal_lake_node, terminal_lake_flow) =
        if is_independent_trunk && !raw.reached_large_water {
            if let Some(spec) = raw.terminal_lake {
                if let Some(inlet_last) = nodes.last_mut() {
                    inlet_last.stream_strength = 0.45;
                }
                let end_node = *nodes.last().unwrap();
                let total_lake_q = final_q + lake_extra_q;
                let extra_q = (total_lake_q - 46.0).max(0.0);
                let lake_radius =
                    (spec.base_radius * 1.25 + (extra_q.sqrt() * 1.15).min(16.0)).clamp(24.0, 56.0);
                let lake_cx = spec.base_cx;
                let lake_cz = spec.base_cz;
                let lake_bank_scale = if end_node.water_y <= sea_level + 2 {
                    0.0
                } else {
                    spec.bank_scale
                };
                let lake_depth = (end_node.depth + 3).clamp(5, 24);
                (
                    Some(RiverNode {
                        x: lake_cx,
                        z: lake_cz,
                        water_y: end_node.water_y,
                        half_width: lake_radius,
                        depth: lake_depth,
                        bank_scale: lake_bank_scale,
                        stream_strength: 0.0,
                    }),
                    [spec.fx, spec.fz],
                )
            } else {
                (None, [1.0, 0.0])
            }
        } else {
            (None, [1.0, 0.0])
        };

    let outlet_water_y = nodes.last().map(|n| n.water_y).unwrap_or(sea_level);
    let outlet_discharge = final_q + lake_extra_q + 1.0;

    RiverHydrology {
        nodes,
        terminal_lake_node,
        terminal_lake_flow,
        outlet_discharge,
        outlet_water_y,
        reached_large_water,
    }
}

/// Collects all lower-priority tributaries merging into `raw` and builds its [`RiverHydrology`].
fn compute_river_hydrology_uncached(
    world_seed: u64,
    ceiling: u32,
    raw: &RawRiver,
) -> RiverHydrology {
    let sea_level = sea_level_for_ceiling(ceiling);
    let disp = cached_river_disposition(world_seed, ceiling, raw);
    let keep_up_to = match disp {
        RiverDisposition::AbsorbedAtSource { .. } => {
            return RiverHydrology {
                nodes: Vec::new(),
                terminal_lake_node: None,
                terminal_lake_flow: [1.0, 0.0],
                outlet_discharge: 2.5,
                outlet_water_y: raw.nodes[0].water_y.max(sea_level),
                reached_large_water: false,
            };
        }
        RiverDisposition::MergesInto(hit) => Some(hit.last_keep_idx),
        RiverDisposition::IndependentTrunk => None,
    };

    // Gather all lower-priority tributaries that merge directly into `raw.id`.
    let min_rx = (raw.bbox.0 - MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);
    let max_rx = (raw.bbox.1 + MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);
    let min_rz = (raw.bbox.2 - MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);
    let max_rz = (raw.bbox.3 + MAX_SPRING_REACH).div_euclid(WATERSHED_REGION_SIZE);

    let mut inflows = Vec::new();
    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            let neighbors = cached_raw_region_rivers(world_seed, ceiling, rx, rz);
            for cand in neighbors.iter() {
                if cand.priority >= raw.priority || !bboxes_overlap(raw.bbox, cand.bbox) {
                    continue;
                }
                if !raw_polylines_within_bound(cand, raw, RAW_INTERACTION_BOUND) {
                    continue;
                }
                match cached_river_disposition(world_seed, ceiling, cand) {
                    RiverDisposition::AbsorbedAtSource {
                        trunk_id,
                        trunk_node_idx,
                    } if trunk_id == raw.id => {
                        inflows.push(TributaryInflow {
                            node_idx: trunk_node_idx,
                            discharge: 2.5,
                            arrival_y: None,
                            into_terminal_lake: false,
                        });
                    }
                    RiverDisposition::MergesInto(hit) if hit.target.trunk_id() == raw.id => {
                        let trib_hydro = cached_river_hydrology(world_seed, ceiling, cand);
                        match hit.target {
                            ConfluenceTarget::ChannelNode { trunk_node_idx, .. } => {
                                inflows.push(TributaryInflow {
                                    node_idx: trunk_node_idx,
                                    discharge: trib_hydro.outlet_discharge,
                                    arrival_y: Some(trib_hydro.outlet_water_y),
                                    into_terminal_lake: false,
                                });
                            }
                            ConfluenceTarget::TerminalLake { .. } => {
                                inflows.push(TributaryInflow {
                                    node_idx: raw.nodes.len() - 1,
                                    discharge: trib_hydro.outlet_discharge,
                                    arrival_y: Some(trib_hydro.outlet_water_y),
                                    into_terminal_lake: true,
                                });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    build_hydrology_from_inflows(raw, sea_level, keep_up_to, &inflows)
}

fn cached_river_hydrology(world_seed: u64, ceiling: u32, raw: &RawRiver) -> Arc<RiverHydrology> {
    let key = (world_seed, ceiling, raw.id);
    if let Some(hit) = LOCAL_HYDROLOGY_CACHE.with(|c| c.borrow().get(&key)) {
        return hit;
    }
    if let Ok(global) = global_hydrology_cache().lock() {
        if let Some(hit) = global.get(&key) {
            LOCAL_HYDROLOGY_CACHE.with(|c| c.borrow_mut().insert(key, hit.clone()));
            return hit;
        }
    }
    let computed = Arc::new(compute_river_hydrology_uncached(world_seed, ceiling, raw));
    if let Ok(mut global) = global_hydrology_cache().lock() {
        if let Some(existing) = global.get(&key) {
            LOCAL_HYDROLOGY_CACHE.with(|c| c.borrow_mut().insert(key, existing.clone()));
            return existing;
        }
        global.insert(key, computed.clone());
    }
    LOCAL_HYDROLOGY_CACHE.with(|c| c.borrow_mut().insert(key, computed.clone()));
    computed
}

fn emit_segments_for_trunk(hydro: &RiverHydrology) -> Vec<RiverSegment> {
    let mut segments = Vec::with_capacity(hydro.nodes.len() + 2);
    for pair in hydro.nodes.windows(2) {
        push_segment_pair(&mut segments, pair[0], pair[1]);
    }
    if !hydro.reached_large_water {
        if let (Some(&end_node), Some(lake_node)) = (hydro.nodes.last(), hydro.terminal_lake_node) {
            push_segment_pair(&mut segments, end_node, lake_node);
            emit_terminal_lake_lobe(&mut segments, lake_node, hydro.terminal_lake_flow);
        }
    }
    segments
}

/// Emits the final tapered [`RiverSegment`]s for `raw`, including any confluence weld segments
/// or terminal lake lobes.
fn emit_resolved_river_segments(
    world_seed: u64,
    ceiling: u32,
    raw: &RawRiver,
) -> Vec<RiverSegment> {
    let disp = cached_river_disposition(world_seed, ceiling, raw);
    let hydro = cached_river_hydrology(world_seed, ceiling, raw);
    match disp {
        RiverDisposition::AbsorbedAtSource { .. } => Vec::new(),
        RiverDisposition::IndependentTrunk => emit_segments_for_trunk(&hydro),
        RiverDisposition::MergesInto(hit) => {
            if hydro.nodes.is_empty() {
                return Vec::new();
            }
            let mut segments = Vec::with_capacity(hydro.nodes.len() + 2);
            for pair in hydro.nodes.windows(2) {
                push_segment_pair(&mut segments, pair[0], pair[1]);
            }
            let b0 = *hydro.nodes.last().unwrap();

            let Some(trunk_raw) = find_raw_river(world_seed, ceiling, hit.target.trunk_id()) else {
                return segments;
            };
            let trunk_hydro = cached_river_hydrology(world_seed, ceiling, &trunk_raw);

            match hit.target {
                ConfluenceTarget::ChannelNode { trunk_node_idx, .. } => {
                    if trunk_hydro.nodes.is_empty() {
                        return segments;
                    }
                    let v = trunk_hydro.nodes[trunk_node_idx.min(trunk_hydro.nodes.len() - 1)];
                    let join_y = v.water_y.min(b0.water_y);
                    let end_w = (b0.half_width * 1.10).min(v.half_width.max(b0.half_width));
                    let end_d = b0.depth.max(v.depth);
                    let end_b = b0.bank_scale.min(v.bank_scale);

                    let dx = v.x - b0.x;
                    let dz = v.z - b0.z;
                    let dist = dx.hypot(dz);
                    let shore_offset = (v.half_width * 0.85).min(dist * 0.50);

                    // Drop tributary water elevation to the trunk's surface right at the trunk's
                    // shoreline edge, then weld level across into the trunk centerline.
                    if dist > v.half_width + 5.0 && shore_offset >= 2.0 {
                        let t_shore = ((dist - shore_offset) / dist).clamp(0.25, 0.85);
                        let shore_s = b0.stream_strength * (1.0 - 0.35 * t_shore)
                            + v.stream_strength * (0.35 * t_shore);
                        let shore_y = ((b0.water_y + join_y) / 2).max(join_y);
                        let shore_node = RiverNode {
                            x: b0.x + dx * t_shore,
                            z: b0.z + dz * t_shore,
                            water_y: shore_y,
                            half_width: b0.half_width + (end_w - b0.half_width) * t_shore,
                            depth: b0.depth.max((end_d + b0.depth) / 2),
                            bank_scale: b0.bank_scale * (1.0 - 0.5 * t_shore)
                                + end_b * (0.5 * t_shore),
                            stream_strength: shore_s,
                        };
                        let weld_node = RiverNode {
                            x: v.x,
                            z: v.z,
                            water_y: join_y,
                            half_width: end_w,
                            depth: end_d,
                            bank_scale: end_b,
                            stream_strength: v.stream_strength,
                        };
                        push_segment_pair(&mut segments, b0, shore_node);
                        push_segment_pair(&mut segments, shore_node, weld_node);
                    } else {
                        let weld_node = RiverNode {
                            x: v.x,
                            z: v.z,
                            water_y: join_y,
                            half_width: end_w,
                            depth: end_d,
                            bank_scale: end_b,
                            stream_strength: v.stream_strength,
                        };
                        push_segment_pair(&mut segments, b0, weld_node);
                    }
                }
                ConfluenceTarget::TerminalLake { .. } => {
                    let Some(lake_node) = trunk_hydro.terminal_lake_node else {
                        return segments;
                    };
                    let join_y = lake_node.water_y.min(b0.water_y);
                    let to_cx = lake_node.x - b0.x;
                    let to_cz = lake_node.z - b0.z;
                    let dist_c = to_cx.hypot(to_cz).max(1e-4);
                    let ux = to_cx / dist_c;
                    let uz = to_cz / dist_c;

                    let shore_dist = (dist_c - lake_node.half_width * 0.92).max(2.0);
                    let plunge_dist = (dist_c - lake_node.half_width * 0.62).max(shore_dist + 2.5);
                    let end_w = (b0.half_width * 1.18).min(lake_node.half_width * 0.75);
                    let end_d = b0.depth.max(lake_node.depth);

                    if dist_c > lake_node.half_width + 5.0 && plunge_dist > shore_dist + 2.0 {
                        let shore_y = ((b0.water_y + join_y) / 2).max(join_y);
                        let shore_node = RiverNode {
                            x: b0.x + ux * shore_dist,
                            z: b0.z + uz * shore_dist,
                            water_y: shore_y,
                            half_width: (b0.half_width + end_w) * 0.5,
                            depth: (b0.depth + end_d) / 2,
                            bank_scale: (b0.bank_scale * 0.35).min(lake_node.bank_scale),
                            stream_strength: 0.45,
                        };
                        let plunge_node = RiverNode {
                            x: b0.x + ux * plunge_dist.min(dist_c * 0.92),
                            z: b0.z + uz * plunge_dist.min(dist_c * 0.92),
                            water_y: join_y,
                            half_width: end_w,
                            depth: end_d,
                            bank_scale: 0.0,
                            stream_strength: 0.0,
                        };
                        push_segment_pair(&mut segments, b0, shore_node);
                        push_segment_pair(&mut segments, shore_node, plunge_node);
                    } else {
                        let plunge_node = RiverNode {
                            x: hit.join_x,
                            z: hit.join_z,
                            water_y: join_y,
                            half_width: end_w,
                            depth: end_d,
                            bank_scale: 0.0,
                            stream_strength: 0.0,
                        };
                        push_segment_pair(&mut segments, b0, plunge_node);
                    }
                }
            }

            segments
        }
    }
}

fn generate_region_rivers_uncached(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Vec<RiverSegment> {
    if world_ceiling == 0 {
        return Vec::new();
    }
    let raw_rivers = cached_raw_region_rivers(world_seed, world_ceiling, rx, rz);
    let mut out = Vec::new();
    for raw in raw_rivers.iter() {
        out.extend(emit_resolved_river_segments(world_seed, world_ceiling, raw));
    }
    out
}

/// Returns the cached resolved [`RiverSegment`]s originating in watershed region `(rx, rz)` for `world_ceiling`.
///
/// Uses a two-tier (thread-local + global) FIFO cache. Returns an empty `Vec` for flat worlds (`ceiling == 0`).
pub fn cached_region_rivers_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Arc<Vec<RiverSegment>> {
    let ceiling = clamp_world_ceiling(world_ceiling);
    let key = (world_seed, ceiling, rx, rz);
    if let Some(hit) = LOCAL_RIVER_CACHE.with(|c| c.borrow().get(&key)) {
        return hit;
    }

    if let Ok(global) = global_river_cache().lock() {
        if let Some(hit) = global.get(&key) {
            LOCAL_RIVER_CACHE.with(|c| c.borrow_mut().insert(key, hit.clone()));
            return hit;
        }
    }

    let computed = Arc::new(generate_region_rivers_uncached(world_seed, ceiling, rx, rz));
    if let Ok(mut global) = global_river_cache().lock() {
        if let Some(existing) = global.get(&key) {
            LOCAL_RIVER_CACHE.with(|c| c.borrow_mut().insert(key, existing.clone()));
            return existing;
        }
        global.insert(key, computed.clone());
    }
    LOCAL_RIVER_CACHE.with(|c| c.borrow_mut().insert(key, computed.clone()));
    computed
}

/// Convenience wrapper around [`cached_region_rivers_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn cached_region_rivers(world_seed: u64, rx: i32, rz: i32) -> Arc<Vec<RiverSegment>> {
    cached_region_rivers_with_ceiling(world_seed, DEFAULT_WORLD_CEILING, rx, rz)
}

/// Returns an owned clone of the resolved [`RiverSegment`]s for watershed region `(rx, rz)`.
pub fn generate_region_rivers(world_seed: u64, rx: i32, rz: i32) -> Vec<RiverSegment> {
    (*cached_region_rivers(world_seed, rx, rz)).clone()
}

/// Collects all [`RiverSegment`]s whose padded bounding boxes intersect `[min_wx, max_wx] x [min_wz, max_wz]`.
///
/// Expands the watershed region query by `RIVER_QUERY_PAD` so long rivers originating outside the
/// query bounds are still included.
pub fn collect_rivers_for_bounds_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
) -> Vec<RiverSegment> {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0 {
        return Vec::new();
    }
    let min_rx = (min_wx - RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);
    let max_rx = (max_wx + RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);
    let min_rz = (min_wz - RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);
    let max_rz = (max_wz + RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);

    let mut out = Vec::new();
    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            let region = cached_region_rivers_with_ceiling(world_seed, ceiling, rx, rz);
            for seg in region.iter() {
                if seg.max_x >= min_wx
                    && seg.min_x <= max_wx
                    && seg.max_z >= min_wz
                    && seg.min_z <= max_wz
                {
                    out.push(seg.clone());
                }
            }
        }
    }
    out
}

/// Convenience wrapper around [`collect_rivers_for_bounds_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn collect_rivers_for_bounds(
    world_seed: u64,
    min_wx: i32,
    max_wx: i32,
    min_wz: i32,
    max_wz: i32,
) -> Vec<RiverSegment> {
    collect_rivers_for_bounds_with_ceiling(
        world_seed,
        DEFAULT_WORLD_CEILING,
        min_wx,
        max_wx,
        min_wz,
        max_wz,
    )
}

/// Accumulator that blends overlapping [`RiverSegment`]s (e.g., at confluences and estuary mouths)
/// into a single [`RiverSample`] at `(wx, wz)`.
#[derive(Default)]
struct RiverSampleAccum {
    best: Option<(f32, RiverSample)>,
    min_channel_water_y: i32,
    min_channel_bed_y: i32,
    max_channel_cascade_y: i32,
    flow_sum_x: f32,
    flow_sum_z: f32,
    max_stream_strength: f32,
    max_half_width: f32,
    has_channel: bool,
}

impl RiverSampleAccum {
    #[inline]
    fn new() -> Self {
        Self {
            best: None,
            min_channel_water_y: i32::MAX,
            min_channel_bed_y: i32::MAX,
            max_channel_cascade_y: i32::MIN,
            flow_sum_x: 0.0,
            flow_sum_z: 0.0,
            max_stream_strength: 0.0,
            max_half_width: 0.0,
            has_channel: false,
        }
    }

    #[inline]
    fn finish(self) -> Option<RiverSample> {
        const AMBIENT_DRIFT_X: f32 = 0.16;
        const AMBIENT_DRIFT_Z: f32 = 0.09;
        let (_, mut sample) = self.best?;
        if self.has_channel && sample.in_channel {
            sample.water_y = self.min_channel_water_y.min(sample.water_y);
            sample.riverbed_y = self.min_channel_bed_y.min(sample.water_y - 1);
            sample.cascade_top_y = sample.cascade_top_y.max(self.max_channel_cascade_y);
            let flen =
                (self.flow_sum_x * self.flow_sum_x + self.flow_sum_z * self.flow_sum_z).sqrt();
            let (dir_x, dir_z) = if flen > 1e-4 {
                (self.flow_sum_x / flen, self.flow_sum_z / flen)
            } else {
                (sample.flow_xz[0], sample.flow_xz[1])
            };
            let s = self.max_stream_strength.clamp(0.0, 1.0);
            sample.flow_xz = [
                AMBIENT_DRIFT_X * (1.0 - s) + dir_x * s,
                AMBIENT_DRIFT_Z * (1.0 - s) + dir_z * s,
            ];
            sample.stream_strength = s;
            sample.half_width = self.max_half_width.max(sample.half_width);
        }
        Some(sample)
    }
}

/// Projects `(px, pz)` onto each segment in `segments` whose AABB contains `(wx, wz)`, updating `acc`.
#[inline]
fn accumulate_segments_at(
    segments: &[RiverSegment],
    wx: i32,
    wz: i32,
    px: f32,
    pz: f32,
    acc: &mut RiverSampleAccum,
) {
    const BANK_WIDTH: f32 = 11.0;
    for seg in segments {
        if wx < seg.min_x || wx > seg.max_x || wz < seg.min_z || wz > seg.max_z {
            continue;
        }
        let abx = seg.x1 - seg.x0;
        let abz = seg.z1 - seg.z0;
        let len_sq = (abx * abx + abz * abz).max(1e-4);
        let t = (((px - seg.x0) * abx + (pz - seg.z0) * abz) / len_sq).clamp(0.0, 1.0);
        let cx = seg.x0 + abx * t;
        let cz = seg.z0 + abz * t;
        let dx = px - cx;
        let dz = pz - cz;
        let dist = (dx * dx + dz * dz).sqrt();

        let half_w = seg.w0 + (seg.w1 - seg.w0) * t;
        let bank_outer = half_w + BANK_WIDTH;
        if dist > bank_outer {
            continue;
        }

        let water_y = ((seg.y0 as f32) + ((seg.y1 - seg.y0) as f32) * t).floor() as i32;
        let depth_f = (seg.d0 as f32) + ((seg.d1 - seg.d0) as f32) * t;
        let in_channel = dist <= half_w;
        let center_ratio = (1.0 - (dist / half_w.max(0.5))).clamp(0.0, 1.0);
        let depth = (depth_f * (0.45 + 0.55 * center_ratio)).ceil().max(1.0) as i32;
        let riverbed_y = water_y - depth;

        // Connect drops between nodes vertically as waterfall cascades
        let cascade_top_y = if in_channel && seg.y0 > seg.y1 && t < 0.35 {
            seg.y0
        } else {
            water_y
        };

        let bank_scale = (seg.b0 + (seg.b1 - seg.b0) * t).clamp(0.0, 1.0);
        let bank_blend = if in_channel {
            1.0
        } else if bank_scale <= 0.0 {
            0.0
        } else {
            let b = 1.0 - ((dist - half_w) / BANK_WIDTH).clamp(0.0, 1.0);
            b * b * (3.0 - 2.0 * b) * bank_scale
        };

        // Inside channel: normalized center ratio [0, 1].
        // Outside channel (bank): shoreline distance [1, 2] so narrow tributary banks entering
        // wide trunk rivers or lakes are never overridden by a wide body's outer bank edge.
        let prox_score = if in_channel {
            dist / half_w.max(1.0)
        } else {
            1.0 + (dist - half_w) / BANK_WIDTH
        };

        if in_channel {
            acc.has_channel = true;
            acc.min_channel_water_y = acc.min_channel_water_y.min(water_y);
            acc.min_channel_bed_y = acc.min_channel_bed_y.min(riverbed_y);
            acc.max_channel_cascade_y = acc.max_channel_cascade_y.max(cascade_top_y);
            let stream_s = (seg.s0 + (seg.s1 - seg.s0) * t).clamp(0.0, 1.0);
            // Across estuary mouths and terminal lakes (`stream_s < 0.98`), feather river plume
            // strength to 0.0 at the lateral rim so every border block touching open lake/ocean
            // matches ambient water drift and color with zero seam.
            let eff_s = if stream_s >= 0.98 {
                stream_s
            } else {
                let rim_span = 0.35 + 0.40 * (1.0 - stream_s);
                let rim_t = ((1.0 - prox_score) / rim_span).clamp(0.0, 1.0);
                stream_s * (rim_t * rim_t * (3.0 - 2.0 * rim_t))
            };
            acc.max_stream_strength = acc.max_stream_strength.max(eff_s);
            acc.max_half_width = acc.max_half_width.max(half_w);
            let flow_w = (1.15 - prox_score).max(0.15) * half_w.max(1.5) * (0.15 + 0.85 * eff_s);
            acc.flow_sum_x += seg.flow_xz[0] * flow_w;
            acc.flow_sum_z += seg.flow_xz[1] * flow_w;
        }

        let stream_s_raw = (seg.s0 + (seg.s1 - seg.s0) * t).clamp(0.0, 1.0);
        let sample = RiverSample {
            water_y,
            riverbed_y,
            cascade_top_y,
            bank_blend,
            in_channel,
            flow_xz: seg.flow_xz,
            stream_strength: if in_channel { stream_s_raw } else { 0.0 },
            half_width: half_w,
        };

        if acc
            .best
            .map(|(bd, bs)| {
                (in_channel && !bs.in_channel) || (in_channel == bs.in_channel && prox_score < bd)
            })
            .unwrap_or(true)
        {
            acc.best = Some((prox_score, sample));
        }
    }
}

/// Samples river influence at `(wx, wz)` from a pre-collected slice of [`RiverSegment`]s.
///
/// Returns `None` if `segments` is empty, `(wx, wz)` is inside the spawn exclusion zone,
/// or no segment/bank reaches `(wx, wz)`.
pub fn sample_river_from_segments(
    segments: &[RiverSegment],
    wx: i32,
    wz: i32,
) -> Option<RiverSample> {
    if segments.is_empty()
        || (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < (SPAWN_WATER_EXCLUSION_SQ as i64)
    {
        return None;
    }
    let px = wx as f32 + 0.5;
    let pz = wz as f32 + 0.5;
    let mut acc = RiverSampleAccum::new();
    accumulate_segments_at(segments, wx, wz, px, pz, &mut acc);
    acc.finish()
}

/// Samples river influence at `(wx, wz)` by querying all padded watershed regions for `world_ceiling`.
pub fn sample_river_at_with_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
) -> Option<RiverSample> {
    let ceiling = clamp_world_ceiling(world_ceiling);
    if ceiling == 0
        || (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64) < SPAWN_WATER_EXCLUSION_SQ as i64
    {
        return None;
    }
    let min_rx = (wx - 2 - RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);
    let max_rx = (wx + 2 + RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);
    let min_rz = (wz - 2 - RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);
    let max_rz = (wz + 2 + RIVER_QUERY_PAD).div_euclid(WATERSHED_REGION_SIZE);

    let px = wx as f32 + 0.5;
    let pz = wz as f32 + 0.5;
    let mut acc = RiverSampleAccum::new();

    for rz in min_rz..=max_rz {
        for rx in min_rx..=max_rx {
            let region = cached_region_rivers_with_ceiling(world_seed, ceiling, rx, rz);
            if !region.is_empty() {
                accumulate_segments_at(&region, wx, wz, px, pz, &mut acc);
            }
        }
    }
    acc.finish()
}

/// Convenience wrapper around [`sample_river_at_with_ceiling`] using `DEFAULT_WORLD_CEILING`.
pub fn sample_river_at(world_seed: u64, wx: i32, wz: i32) -> Option<RiverSample> {
    sample_river_at_with_ceiling(world_seed, DEFAULT_WORLD_CEILING, wx, wz)
}

/// Returns the horizontal river flow vector `[dx, dz]` at `(wx, wz)`, or `[0.0, 0.0]` outside channels.
pub fn sample_river_flow_at(world_seed: u64, wx: i32, wz: i32) -> [f32; 2] {
    sample_river_at(world_seed, wx, wz)
        .filter(|s| s.in_channel)
        .map(|s| s.flow_xz)
        .unwrap_or([0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn river_segments_flow_monotonically_downhill() {
        let segs = generate_region_rivers(42_026, 0, 0);
        assert!(!segs.is_empty(), "expected scenic region (0,0) rivers");
        let mut max_depth = 0;
        for seg in &segs {
            assert!(
                seg.y0 >= seg.y1,
                "river segment flowed uphill: {} -> {}",
                seg.y0,
                seg.y1
            );
            assert!(seg.y1 >= sea_level_for_ceiling(DEFAULT_WORLD_CEILING));
            max_depth = max_depth.max(seg.d0).max(seg.d1);
            let mag = (seg.flow_xz[0] * seg.flow_xz[0] + seg.flow_xz[1] * seg.flow_xz[1]).sqrt();
            assert!((mag - 1.0).abs() < 0.02);
        }
        assert!(
            max_depth >= 6,
            "expected deep river channels (>=6 blocks), got max_depth={max_depth}"
        );

        let segs_10k = cached_region_rivers_with_ceiling(42_026, 10_000, 0, 0);
        assert!(!segs_10k.is_empty(), "expected 10k rivers");
        let sea_10k = sea_level_for_ceiling(10_000);
        assert!(segs_10k.iter().all(|s| s.y1 >= sea_10k));

        // Every river should terminate in a wide estuary or inland lake basin (half_width >= 8.5)
        let max_w = segs.iter().map(|s| s.w0.max(s.w1)).fold(0.0_f32, f32::max);
        assert!(
            max_w >= 8.5,
            "expected river to terminate in a wide estuary/lake basin (half_width >= 8.5), got {max_w:.2}"
        );

        // Cached region pointer reuse check
        let a = cached_region_rivers(42_026, 0, 0);
        let b = cached_region_rivers(42_026, 0, 0);
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn water_body_size_distinguishes_macro_ocean_from_small_inland_pockets() {
        let seed = 42_026;
        let ceiling = DEFAULT_WORLD_CEILING;
        let sea_level = sea_level_for_ceiling(ceiling);
        let (_, (ocean_x, ocean_z), _, _) = crate::world::seed_macro_landmarks(seed);

        let ocean_eval =
            measure_water_body_size(seed, ceiling, sea_level, ocean_x as f32, ocean_z as f32)
                .expect("macro ocean landmark should be submerged");
        assert!(
            ocean_eval.is_large,
            "macro ocean landmark ({ocean_x}, {ocean_z}) should be classified as large water, got {ocean_eval:?}"
        );
        assert!(
            is_at_large_water_body(
                seed,
                ceiling,
                sea_level,
                ocean_x as f32,
                ocean_z as f32,
                1.0,
                0.0
            )
            .is_some(),
            "is_at_large_water_body should accept macro ocean"
        );

        // Dry highland spring must never be classified as a water body.
        let (sx, sz) = starter_spring_coords(seed);
        assert!(measure_water_body_size(seed, ceiling, sea_level, sx, sz).is_none());

        // Find an actual small inland pocket / isolated pond across sampled coordinates and verify
        // measure_water_body_size classifies it as non-large (`is_large == false`).
        let mut found_small_pocket = false;
        'search: for test_seed in [42_026_u64, 1, 1337, 99_999, 20_260_401] {
            for gz in (-1800..=1800).step_by(48) {
                for gx in (-1800..=1800).step_by(48) {
                    if let Some(eval) =
                        measure_water_body_size(test_seed, ceiling, sea_level, gx as f32, gz as f32)
                    {
                        if !eval.is_large && eval.inner_hits == 0 {
                            assert!(
                                is_at_large_water_body(
                                    test_seed,
                                    ceiling,
                                    sea_level,
                                    gx as f32,
                                    gz as f32,
                                    1.0,
                                    0.0
                                )
                                .is_none(),
                                "small isolated pocket ({gx},{gz}) on seed {test_seed} should not trigger large-water termination"
                            );
                            found_small_pocket = true;
                            break 'search;
                        }
                    }
                }
            }
        }
        assert!(
            found_small_pocket,
            "expected to find at least one small inland water pocket/cove for classification check"
        );
    }

    #[test]
    fn rivers_seek_large_water_bodies_across_seeds() {
        let ceiling = DEFAULT_WORLD_CEILING;
        let sea_level = sea_level_for_ceiling(ceiling);
        let seeds = [42_026_u64, 1, 1337, 99_999, 20_260_401];
        let mut total_rivers = 0usize;
        let mut large_water_rivers = 0usize;

        for &seed in &seeds {
            // Starter spring must reach sea level / large water or carve a long path toward it.
            let (sx, sz) = starter_spring_coords(seed);
            let starter_segs =
                generate_river_from_spring(seed, ceiling, sx, sz, 76, seed ^ 0x517E_AA01);
            assert!(
                !starter_segs.is_empty(),
                "seed {seed}: starter spring ({sx}, {sz}) produced no river"
            );
            for seg in &starter_segs {
                assert!(
                    seg.y0 >= seg.y1 && seg.y1 >= sea_level,
                    "seed {seed}: invalid starter river elevation {} -> {}",
                    seg.y0,
                    seg.y1
                );
            }

            // Inspect regional rivers in a 3x3 watershed grid around origin.
            for rz in -1..=1 {
                for rx in -1..=1 {
                    let segs = cached_region_rivers_with_ceiling(seed, ceiling, rx, rz);
                    if segs.is_empty() {
                        continue;
                    }
                    // Region (0,0) can contain both starter + regional river; count by mouth lobes
                    // or inspect endpoint characteristics of the last segment before perpendicular lobe.
                    for seg in segs.iter() {
                        assert!(
                            seg.y0 >= seg.y1 && seg.y1 >= sea_level,
                            "seed {seed} region ({rx},{rz}): uphill/sub-sea segment {} -> {}",
                            seg.y0,
                            seg.y1
                        );
                    }
                    if !segs.is_empty() {
                        let mouth = segs.last().unwrap();
                        let prev_mouth = if segs.len() >= 2 {
                            &segs[segs.len() - 2]
                        } else {
                            mouth
                        };
                        let check_end = |s: &RiverSegment| {
                            let dir_len = s.flow_xz[0].hypot(s.flow_xz[1]).max(1e-4);
                            let fx = s.flow_xz[0] / dir_len;
                            let fz = s.flow_xz[1] / dir_len;
                            is_at_large_water_body(seed, ceiling, sea_level, s.x1, s.z1, fx, fz)
                                .is_some()
                                || is_at_large_water_body(
                                    seed, ceiling, sea_level, s.x0, s.z0, fx, fz,
                                )
                                .is_some()
                        };
                        total_rivers += 1;
                        if check_end(mouth) || check_end(prev_mouth) {
                            large_water_rivers += 1;
                            assert!(
                                mouth.b1 <= 0.001,
                                "seed {seed} region ({rx},{rz}): expected mouth bank_scale=0.0 at large water body, got {}",
                                mouth.b1
                            );
                        }
                    }
                }
            }
        }

        assert!(
            total_rivers >= 10,
            "expected substantial regional rivers across seeds, got {total_rivers}"
        );
        let ratio = large_water_rivers as f32 / total_rivers as f32;
        assert!(
            ratio >= 0.70,
            "expected at least 70% of regional rivers to reach large water bodies, got {large_water_rivers}/{total_rivers} ({:.1}%)",
            ratio * 100.0
        );
    }

    #[test]
    fn cross_region_river_queries_match_bounds_and_point_samples() {
        let seed = 42_026;
        let ceiling = DEFAULT_WORLD_CEILING;
        let (sx, sz) = starter_spring_coords(seed);
        let spring_rx = (sx.floor() as i32).div_euclid(WATERSHED_REGION_SIZE);
        let spring_rz = (sz.floor() as i32).div_euclid(WATERSHED_REGION_SIZE);
        let resolved_segs = cached_region_rivers_with_ceiling(seed, ceiling, spring_rx, spring_rz);
        assert!(
            resolved_segs.len() > 10,
            "expected substantial resolved rivers in starter region, got {} segments",
            resolved_segs.len()
        );

        let far_seg = resolved_segs
            .iter()
            .max_by(|a, b| {
                let da = (a.x1 - sx).hypot(a.z1 - sz);
                let db = (b.x1 - sx).hypot(b.z1 - sz);
                da.total_cmp(&db)
            })
            .unwrap();
        let mid_x = ((far_seg.x0 + far_seg.x1) * 0.5).round() as i32;
        let mid_z = ((far_seg.z0 + far_seg.z1) * 0.5).round() as i32;

        let point_sample = sample_river_at_with_ceiling(seed, ceiling, mid_x, mid_z)
            .expect("sample_river_at_with_ceiling should find far river segment");
        let bounded = collect_rivers_for_bounds_with_ceiling(
            seed,
            ceiling,
            mid_x - 8,
            mid_x + 8,
            mid_z - 8,
            mid_z + 8,
        );
        let bound_sample = sample_river_from_segments(&bounded, mid_x, mid_z)
            .expect("collect_rivers_for_bounds_with_ceiling should include far river segment");

        assert_eq!(
            point_sample, bound_sample,
            "cross-region point sample and bounded query diverged at ({mid_x}, {mid_z})"
        );
    }

    #[test]
    fn rivers_never_crisscross_and_merge_into_larger_trunks() {
        let ceiling = DEFAULT_WORLD_CEILING;
        let sea_level = sea_level_for_ceiling(ceiling);
        let seeds = [
            42_026_u64,
            1,
            7,
            1337,
            8_675_309,
            99_999,
            20_260_401,
            0xA37E_2026,
        ];

        let mut total_confluences = 0usize;
        let mut channel_confluences_widened = 0usize;

        for &seed in &seeds {
            let mut per_spring_segments: Vec<(SpringId, bool, Vec<RiverSegment>)> = Vec::new();
            let mut raw_list: Vec<RawRiver> = Vec::new();

            for rz in -2..=2 {
                for rx in -2..=2 {
                    let raws = cached_raw_region_rivers(seed, ceiling, rx, rz);
                    for raw in raws.iter() {
                        let disp = cached_river_disposition(seed, ceiling, raw);
                        let has_terminal_lobe = matches!(disp, RiverDisposition::IndependentTrunk)
                            && !raw.reached_large_water;
                        let segs = emit_resolved_river_segments(seed, ceiling, raw);
                        if !segs.is_empty() {
                            per_spring_segments.push((raw.id, has_terminal_lobe, segs));
                        }
                        raw_list.push(raw.clone());
                    }
                }
            }

            // 1. Verify ZERO inter-river crossings and ZERO self-crossings across the entire 5x5 watershed!
            for idx_a in 0..per_spring_segments.len() {
                let (id_a, has_lobe_a, ref segs_a) = per_spring_segments[idx_a];
                let chan_len_a = if has_lobe_a && segs_a.len() >= 2 {
                    segs_a.len() - 1
                } else {
                    segs_a.len()
                };

                // Self-crossing check on channel polyline
                for i in 0..chan_len_a {
                    for k in (i + 2)..chan_len_a {
                        let sa = &segs_a[i];
                        let sb = &segs_a[k];
                        assert!(
                            proper_segment_intersection_2d(
                                (sa.x0, sa.z0),
                                (sa.x1, sa.z1),
                                (sb.x0, sb.z0),
                                (sb.x1, sb.z1),
                            )
                            .is_none(),
                            "seed {seed}: river {id_a:?} self-intersected between seg {i} and seg {k}"
                        );
                    }
                }

                // Inter-river crossing check against every other river in the 5x5 grid
                for idx_b in (idx_a + 1)..per_spring_segments.len() {
                    let (id_b, _, ref segs_b) = per_spring_segments[idx_b];
                    for (ia, sa) in segs_a.iter().enumerate() {
                        for (ib, sb) in segs_b.iter().enumerate() {
                            if !bboxes_overlap(
                                (sa.min_x, sa.max_x, sa.min_z, sa.max_z),
                                (sb.min_x, sb.max_x, sb.min_z, sb.max_z),
                            ) {
                                continue;
                            }
                            if let Some((u, v)) = proper_segment_intersection_2d(
                                (sa.x0, sa.z0),
                                (sa.x1, sa.z1),
                                (sb.x0, sb.z0),
                                (sb.x1, sb.z1),
                            ) {
                                panic!(
                                    "seed {seed}: rivers crisscrossed! {id_a:?} seg[{ia}] ({:.1},{:.1})->({:.1},{:.1}) crossed {id_b:?} seg[{ib}] ({:.1},{:.1})->({:.1},{:.1}) at u={u:.3}, v={v:.3}",
                                    sa.x0, sa.z0, sa.x1, sa.z1, sb.x0, sb.z0, sb.x1, sb.z1
                                );
                            }
                        }
                    }
                }
            }

            // 2. Verify confluences merge into a wider/deeper trunk river and trace continuously to a body of water!
            for raw in &raw_list {
                let disp = cached_river_disposition(seed, ceiling, raw);
                if let RiverDisposition::MergesInto(hit) = disp {
                    total_confluences += 1;
                    let trib_segs = emit_resolved_river_segments(seed, ceiling, raw);
                    assert!(
                        !trib_segs.is_empty(),
                        "seed {seed}: Merging tributary {:?} should emit approach segments",
                        raw.id
                    );
                    for s in &trib_segs {
                        assert!(
                            s.y0 >= s.y1 && s.y1 >= sea_level,
                            "seed {seed}: tributary {:?} flowed uphill {} -> {}",
                            raw.id,
                            s.y0,
                            s.y1
                        );
                    }

                    // Step along the final confluence segment into the trunk and verify unbroken channel water
                    // and monotonically non-increasing water surface elevation.
                    let last_seg = trib_segs.last().unwrap();
                    let mut prev_sample_y = i32::MAX;
                    for step in 0..=6 {
                        let frac = step as f32 / 6.0;
                        let wx = (last_seg.x0 + (last_seg.x1 - last_seg.x0) * frac).round() as i32;
                        let wz = (last_seg.z0 + (last_seg.z1 - last_seg.z0) * frac).round() as i32;
                        let sample = sample_river_at_with_ceiling(seed, ceiling, wx, wz)
                            .expect("confluence weld point must sample as river");
                        assert!(
                            sample.in_channel,
                            "seed {seed}: dry gap at confluence step {step}/6 ({wx}, {wz}) for {:?}",
                            raw.id
                        );
                        assert!(
                            sample.water_y <= prev_sample_y,
                            "seed {seed}: uphill water jump across confluence ({prev_sample_y} -> {}) at ({wx}, {wz})",
                            sample.water_y
                        );
                        prev_sample_y = sample.water_y;
                    }

                    // Verify trunk river grows wider and carries greater discharge downstream of confluence
                    let trunk_raw = find_raw_river(seed, ceiling, hit.target.trunk_id())
                        .expect("trunk river must exist");
                    let trunk_keep = match cached_river_disposition(seed, ceiling, &trunk_raw) {
                        RiverDisposition::MergesInto(th) => Some(th.last_keep_idx),
                        _ => None,
                    };
                    let merged_trunk = cached_river_hydrology(seed, ceiling, &trunk_raw);
                    let unmerged_trunk =
                        build_hydrology_from_inflows(&trunk_raw, sea_level, trunk_keep, &[]);
                    let trib_hydro = cached_river_hydrology(seed, ceiling, raw);
                    assert!(
                        merged_trunk.outlet_discharge > unmerged_trunk.outlet_discharge + 2.0,
                        "seed {seed}: expected merged trunk {:?} discharge ({:.1}) > unmerged ({:.1})",
                        trunk_raw.id,
                        merged_trunk.outlet_discharge,
                        unmerged_trunk.outlet_discharge
                    );

                    if let ConfluenceTarget::ChannelNode { trunk_node_idx, .. } = hit.target {
                        let check_idx =
                            (trunk_node_idx + 1).min(merged_trunk.nodes.len().saturating_sub(1));
                        if check_idx < merged_trunk.nodes.len()
                            && check_idx < unmerged_trunk.nodes.len()
                        {
                            let check_node = merged_trunk.nodes[check_idx];
                            let check_r = check_node.x.hypot(check_node.z);
                            let merged_w = check_node.half_width;
                            let solo_w = unmerged_trunk.nodes[check_idx].half_width;
                            let trib_pre_w =
                                trib_hydro.nodes.last().map(|n| n.half_width).unwrap_or(2.0);
                            if check_r >= 54.0 {
                                assert!(
                                    merged_w > solo_w + 0.20,
                                    "seed {seed}: expected trunk {:?} to widen downstream of confluence (merged {merged_w:.2} vs solo {solo_w:.2})",
                                    trunk_raw.id
                                );
                                assert!(
                                    merged_w > trib_pre_w,
                                    "seed {seed}: expected merged trunk width ({merged_w:.2}) > incoming tributary width ({trib_pre_w:.2})",
                                );
                                channel_confluences_widened += 1;
                            }
                            assert!(
                                check_node.depth >= unmerged_trunk.nodes[check_idx].depth,
                                "seed {seed}: expected merged trunk depth >= solo depth"
                            );
                        }
                    }

                    // Follow hierarchy down to the root trunk and verify it reaches a body of water.
                    let mut cur_id = hit.target.trunk_id();
                    let mut hops = 0usize;
                    loop {
                        hops += 1;
                        assert!(hops <= 12, "unexpectedly deep confluence chain");
                        let cur_raw =
                            find_raw_river(seed, ceiling, cur_id).expect("ancestor river exists");
                        match cached_river_disposition(seed, ceiling, &cur_raw) {
                            RiverDisposition::IndependentTrunk => {
                                let root_hydro = cached_river_hydrology(seed, ceiling, &cur_raw);
                                assert!(
                                    root_hydro.reached_large_water
                                        || root_hydro.terminal_lake_node.is_some(),
                                    "seed {seed}: root trunk {cur_id:?} must reach large water or form a terminal lake"
                                );
                                break;
                            }
                            RiverDisposition::MergesInto(next_hit) => {
                                cur_id = next_hit.target.trunk_id();
                            }
                            RiverDisposition::AbsorbedAtSource { trunk_id, .. } => {
                                cur_id = trunk_id;
                            }
                        }
                    }
                }
            }
        }

        assert!(
            total_confluences >= 8,
            "expected multiple river confluences across 8 seeds, got {total_confluences}"
        );
        assert!(
            channel_confluences_widened >= 5,
            "expected channel confluences to visibly widen downstream trunks, got {channel_confluences_widened}"
        );
    }

    #[test]
    fn rivers_avoid_deep_mountainside_cuts_and_taper_mouth_plumes() {
        let ceiling = DEFAULT_WORLD_CEILING;
        let seeds = [42_026_u64, 1, 7, 1337, 8_675_309, 99_999, 20_260_401];
        let mut verified_ocean_mouths = 0usize;

        for &seed in &seeds {
            for rz in -2..=2 {
                for rx in -2..=2 {
                    let raws = cached_raw_region_rivers(seed, ceiling, rx, rz);
                    for raw in raws.iter() {
                        let disp = cached_river_disposition(seed, ceiling, raw);
                        let segs = emit_resolved_river_segments(seed, ceiling, raw);
                        if segs.is_empty() {
                            continue;
                        }
                        let has_lobe = matches!(disp, RiverDisposition::IndependentTrunk)
                            && !raw.reached_large_water;
                        let is_lake_merge = matches!(
                            disp,
                            RiverDisposition::MergesInto(ConfluenceHit {
                                target: ConfluenceTarget::TerminalLake { .. },
                                ..
                            })
                        );
                        let chan_count = if has_lobe && segs.len() >= 3 {
                            segs.len() - 3
                        } else if is_lake_merge && segs.len() >= 1 {
                            segs.len() - 1
                        } else {
                            segs.len()
                        };

                        for (si, seg) in segs[..chan_count].iter().enumerate() {
                            for frac in [0.0_f32, 0.5, 1.0] {
                                let wx = (seg.x0 + (seg.x1 - seg.x0) * frac).round() as i32;
                                let wz = (seg.z0 + (seg.z1 - seg.z0) * frac).round() as i32;
                                let wy = ((seg.y0 as f32) + ((seg.y1 - seg.y0) as f32) * frac)
                                    .floor() as i32;
                                let unrivered_h =
                                    sample_unrivered_height_with_ceiling(seed, ceiling, wx, wz);
                                let incision = unrivered_h - wy;
                                assert!(
                                    incision <= 18,
                                    "seed {seed} river {:?} seg[{si}] at ({wx},{wz}) cut too deeply into terrain: unrivered_h={unrivered_h}, water_y={wy} (incision={incision})",
                                    raw.id
                                );
                            }
                        }

                        if matches!(disp, RiverDisposition::IndependentTrunk)
                            && raw.reached_large_water
                            && segs.len() >= 4
                        {
                            let inland_seg = &segs[0];
                            let ix = ((inland_seg.x0 + inland_seg.x1) * 0.5).round() as i32;
                            let iz = ((inland_seg.z0 + inland_seg.z1) * 0.5).round() as i32;
                            if let Some(inland_sample) =
                                sample_river_at_with_ceiling(seed, ceiling, ix, iz)
                            {
                                let inland_speed =
                                    inland_sample.flow_xz[0].hypot(inland_sample.flow_xz[1]);
                                assert!(
                                    inland_speed > 0.85,
                                    "seed {seed}: inland river channel should keep full current speed, got {inland_speed:.2}"
                                );
                            }

                            let mouth_seg = segs.last().unwrap();
                            assert!(
                                mouth_seg.s1 <= 0.01,
                                "seed {seed}: ocean mouth tip stream_strength should taper to 0.0, got {}",
                                mouth_seg.s1
                            );
                            let mx = mouth_seg.x1.round() as i32;
                            let mz = mouth_seg.z1.round() as i32;
                            if let Some(mouth_sample) =
                                sample_river_at_with_ceiling(seed, ceiling, mx, mz)
                            {
                                let dx_drift = mouth_sample.flow_xz[0] - 0.16;
                                let dz_drift = mouth_sample.flow_xz[1] - 0.09;
                                let drift_err = dx_drift.hypot(dz_drift);
                                assert!(
                                    drift_err < 0.12,
                                    "seed {seed}: mouth tip flow {:?} should converge to ambient ocean drift [0.16, 0.09] (err={drift_err:.3})",
                                    mouth_sample.flow_xz
                                );
                                verified_ocean_mouths += 1;
                            }
                        }
                    }
                }
            }
        }

        assert!(
            verified_ocean_mouths >= 20,
            "expected to verify mouth plume taper on >=20 ocean mouths, got {verified_ocean_mouths}"
        );
    }

    #[test]
    fn rivers_avoid_capes_inlets_and_preserve_alpine_waterfalls() {
        let ceiling = DEFAULT_WORLD_CEILING;
        let sea_level = sea_level_for_ceiling(ceiling);
        let seeds = [42_026_u64, 1, 7, 1337, 8_675_309, 99_999, 20_260_401];
        let mut waterfall_segments = 0usize;
        let mut snowmelt_headwaters = 0usize;

        for &seed in &seeds {
            for rz in -2..=2 {
                for rx in -2..=2 {
                    let raws = cached_raw_region_rivers(seed, ceiling, rx, rz);
                    for raw in raws.iter() {
                        // 1. No regional spring may spawn on a coastal cape or inlet spit.
                        let sx = raw.nodes[0].x;
                        let sz = raw.nodes[0].z;
                        if raw.id.slot == 1 {
                            assert!(
                                raw.nodes[0].water_y >= sea_level + 18,
                                "seed {seed} spring {:?} too close to sea level ({} vs sea {sea_level})",
                                raw.id,
                                raw.nodes[0].water_y
                            );
                            for dir_i in 0..8 {
                                let ang = (dir_i as f32) * (std::f32::consts::TAU / 8.0);
                                let cx = (sx + ang.cos() * 40.0).round() as i32;
                                let cz = (sz + ang.sin() * 40.0).round() as i32;
                                let ch =
                                    sample_surface_before_rivers(seed, ceiling, sea_level, cx, cz);
                                assert!(
                                    ch >= sea_level,
                                    "seed {seed} spring {:?} at ({sx:.1},{sz:.1}) spawned on a cape/inlet near water ({cx},{cz})={ch}",
                                    raw.id
                                );
                            }
                        }

                        if raw.nodes[0].water_y >= sea_level + 180 {
                            snowmelt_headwaters += 1;
                        }

                        // 2. Once a river enters a large water body or coastal bay, it must not climb back onto dry land.
                        let mut entered_large_water = false;
                        for n in &raw.nodes {
                            let nh = sample_unrivered_height_with_ceiling(
                                seed,
                                ceiling,
                                n.x.round() as i32,
                                n.z.round() as i32,
                            );
                            if nh < sea_level
                                && is_at_large_water_body(
                                    seed, ceiling, sea_level, n.x, n.z, 0.0, 0.0,
                                )
                                .is_some()
                            {
                                entered_large_water = true;
                            } else if entered_large_water {
                                assert!(
                                    nh <= sea_level + 1,
                                    "seed {seed} river {:?} entered large water then climbed back onto dry land (h={nh}) at ({:.1},{:.1})",
                                    raw.id,
                                    n.x,
                                    n.z
                                );
                            }
                        }

                        let segs = emit_resolved_river_segments(seed, ceiling, raw);
                        for s in &segs {
                            if s.y0 - s.y1 >= 4 {
                                waterfall_segments += 1;
                            }
                        }
                    }
                }
            }
        }

        assert!(
            snowmelt_headwaters >= 3,
            "expected uncommon alpine snowmelt headwaters (>=3 across 7 seeds), got {snowmelt_headwaters}"
        );
        assert!(
            waterfall_segments >= 5,
            "expected natural mountain waterfalls (drop >=4 blocks) across 7 seeds, got {waterfall_segments}"
        );
    }
}
