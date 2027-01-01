//! Universal template-driven cellular voxel fluid simulation and flow-vector sampling.
//!
//! Runs Water, Molten Lava, and Crude Oil through a single [`step_fluid_queue`] engine
//! parameterized by [`WorldFluidDef`]:
//! - **Vertical falling:** Fluids above air (or lower-level flow of the same fluid) spawn a
//!   full-strength falling column (`def.flow_base`).
//! - **Horizontal spread:** Controlled per fluid by `max_flow_level`, `ledge_bias` (Water),
//!   and `infinite_2source_refill` (Water). Flowing cells only fan out sideways when supported
//!   from below by solid ground or a same-fluid source block.
//! - **Cross-fluid & thermal reactions:**
//!   - Water × Lava source -> `BLOCK_OBSIDIAN_GLASS`; Water × flowing Lava -> `BLOCK_VOLCANIC_BASALT`.
//!   - Lava directly over Water -> `BLOCK_STORM_SLATE`.
//!   - Lava × Ice -> melts to `BLOCK_WATER` on wave 1 and quenches on wave 2.
//!   - Lava × Snow -> melts to `BLOCK_AIR`.
//!   - Lava × Crude Oil source -> chars to `BLOCK_MAGMA_CRUST`; Lava × flowing Oil -> burns to `BLOCK_AIR`.
//!   - Water × Crude Oil -> immiscible (neither overwrites the other).

use crate::fluids::{fluid_def_of_block, WorldFluidDef, WorldFluidKind};
use crate::waterways::sample_river_at_with_ceiling;
use crate::world::{
    is_block_collidable, is_flow_crude_oil_block, is_flow_lava_block, is_lava_block,
    is_water_block, world_to_chunk_coord, VoxelChunk, BLOCK_AIR, BLOCK_CRUDE_OIL, BLOCK_ICE,
    BLOCK_LAVA, BLOCK_MAGMA_CRUST, BLOCK_OBSIDIAN_GLASS, BLOCK_RIVER_WATER, BLOCK_SNOW_DRIFT,
    BLOCK_SNOW_LAYER, BLOCK_STORM_SLATE, BLOCK_VOLCANIC_BASALT, BLOCK_WATER, CHUNK_SIZE_Y,
    DEFAULT_WORLD_CEILING,
};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

const CARDINAL_6: [(i32, i32, i32); 6] = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
];

const CARDINAL_5_SIDE_DOWN: [(i32, i32, i32); 5] =
    [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];

/// Enqueues `(wx, wy, wz)` and its 6 cardinal neighbors for fluid simulation updates.
#[inline]
pub fn enqueue_fluid_neighbors(queue: &mut VecDeque<(i32, i32, i32)>, wx: i32, wy: i32, wz: i32) {
    for (dx, dy, dz) in [
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, 0, -1),
        (0, 1, 0),
        (0, -1, 0),
    ] {
        let pos = (wx + dx, wy + dy, wz + dz);
        if pos.1 > 0 && pos.1 < CHUNK_SIZE_Y as i32 && !queue.contains(&pos) {
            queue.push_back(pos);
        }
    }
}

/// Maximum number of pending coordinates kept per cellular fluid queue to bound memory and work.
pub const MAX_FLUID_QUEUE_LEN: usize = 65_536;

/// Fast-path neighbor enqueuer backed by a `HashSet` mirror of `queue` for `O(1)` deduplication.
#[inline]
pub fn enqueue_fluid_neighbors_with_set(
    queue: &mut VecDeque<(i32, i32, i32)>,
    queued: &mut HashSet<(i32, i32, i32)>,
    wx: i32,
    wy: i32,
    wz: i32,
) {
    if queue.len() >= MAX_FLUID_QUEUE_LEN {
        return;
    }
    for (dx, dy, dz) in [
        (0, 0, 0),
        (1, 0, 0),
        (-1, 0, 0),
        (0, 0, 1),
        (0, 0, -1),
        (0, 1, 0),
        (0, -1, 0),
    ] {
        if queue.len() >= MAX_FLUID_QUEUE_LEN {
            return;
        }
        let pos = (wx + dx, wy + dy, wz + dz);
        if pos.1 > 0 && pos.1 < CHUNK_SIZE_Y as i32 && queued.insert(pos) {
            queue.push_back(pos);
        }
    }
}

#[inline]
fn enqueue_fluid_neighbors_fast(
    queue: &mut VecDeque<(i32, i32, i32)>,
    queued: &mut HashSet<(i32, i32, i32)>,
    wx: i32,
    wy: i32,
    wz: i32,
) {
    enqueue_fluid_neighbors_with_set(queue, queued, wx, wy, wz);
}

/// Single-slot active-chunk read cache avoiding repeated `BTreeMap` lookups across local neighbor probes.
struct ChunkReadCache<'a> {
    chunks: &'a BTreeMap<(i32, i32), VoxelChunk>,
    last_coord: (i32, i32),
    last_chunk: Option<&'a VoxelChunk>,
}

impl<'a> ChunkReadCache<'a> {
    #[inline]
    fn new(chunks: &'a BTreeMap<(i32, i32), VoxelChunk>) -> Self {
        Self {
            chunks,
            last_coord: (i32::MIN, i32::MIN),
            last_chunk: None,
        }
    }

    #[inline]
    fn get(&mut self, wx: i32, wy: i32, wz: i32) -> Option<u16> {
        if wy < 0 || wy >= CHUNK_SIZE_Y as i32 {
            return None;
        }
        let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
        if (cx, cz) != self.last_coord {
            self.last_coord = (cx, cz);
            self.last_chunk = self.chunks.get(&(cx, cz));
        }
        self.last_chunk.map(|c| c.get(lx, wy as usize, lz))
    }
}

/// Reads a block ID from `chunks` if `(wx, wy, wz)` is in vertical bounds and its chunk is loaded.
#[inline]
fn get_loaded_block(
    chunks: &BTreeMap<(i32, i32), VoxelChunk>,
    wx: i32,
    wy: i32,
    wz: i32,
) -> Option<u16> {
    if wy < 0 || wy >= CHUNK_SIZE_Y as i32 {
        return None;
    }
    let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
    chunks.get(&(cx, cz)).map(|c| c.get(lx, wy as usize, lz))
}

/// Writes `block_id` into a loaded chunk, marks the chunk dirty for remeshing, and optionally
/// appends the change to `deltas` (capping at 256 entries and setting `overflow = true` beyond).
#[inline]
fn set_loaded_block(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: &mut Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    wx: i32,
    wy: i32,
    wz: i32,
    block_id: u16,
) {
    if wy <= 0 || wy >= CHUNK_SIZE_Y as i32 {
        return;
    }
    let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
    if let Some(chunk) = chunks.get_mut(&(cx, cz)) {
        if crate::world::is_unbreakable_block(chunk.get(lx, wy as usize, lz)) {
            return;
        }
        chunk.set(lx, wy as usize, lz, block_id);
        chunk.modified = true;
        dirty_chunks.insert((cx, cz));
        if let Some((list, overflow)) = deltas.as_mut() {
            if !**overflow {
                if list.len() < 256 {
                    list.push((wx, wy, wz, block_id));
                } else {
                    **overflow = true;
                }
            }
        }
    }
}

/// Returns `true` if a fluid cell at `(wx, wy, wz)` is allowed to spread horizontally.
///
/// Permanent sources always spread sideways; flowing cells only spread horizontally when
/// supported from below by a collidable block or a source block of the same fluid.
#[inline]
fn supports_fluid_horizontal_spread(
    def: &WorldFluidDef,
    reader: &mut ChunkReadCache<'_>,
    wx: i32,
    wy: i32,
    wz: i32,
) -> bool {
    let Some(here) = reader.get(wx, wy, wz) else {
        return false;
    };
    if def.is_source(here) {
        return true;
    }
    if def.level(here).is_none() {
        return false;
    }
    let below = reader.get(wx, wy - 1, wz).unwrap_or(BLOCK_AIR);
    !def.can_replace(below)
}

/// Finds axial distance (`0..=3`) to the nearest unobstructed vertical drop for ledge-biased flow.
fn nearest_drop_distance(
    def: &WorldFluidDef,
    reader: &mut ChunkReadCache<'_>,
    sx: i32,
    sy: i32,
    sz: i32,
) -> Option<u8> {
    if sy <= 1 {
        return None;
    }
    let start_below = reader.get(sx, sy - 1, sz)?;
    if def.can_replace(start_below) {
        return Some(0);
    }
    let mut best: Option<u8> = None;
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        for step in 1..=3_i32 {
            let nx = sx + dx * step;
            let nz = sz + dz * step;
            let Some(nb) = reader.get(nx, sy, nz) else {
                break;
            };
            if is_block_collidable(nb) {
                break;
            }
            if let Some(nb_below) = reader.get(nx, sy - 1, nz) {
                if def.can_replace(nb_below) {
                    let s = step as u8;
                    best = Some(best.map_or(s, |b| b.min(s)));
                    break;
                }
            }
        }
    }
    best
}

/// Checks whether a ledge-biased source at `(sx, sy, sz)` allows spreading sideways to `(tx, tz)`.
fn source_allows_spread_to(
    def: &WorldFluidDef,
    reader: &mut ChunkReadCache<'_>,
    sx: i32,
    sy: i32,
    sz: i32,
    tx: i32,
    tz: i32,
) -> bool {
    if !def.ledge_bias {
        return true;
    }
    let mut best_drop = u8::MAX;
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let (nx, nz) = (sx + dx, sz + dz);
        if let Some(nb) = reader.get(nx, sy, nz) {
            if def.can_replace(nb) && def.level(nb).unwrap_or(0) < def.max_flow_level {
                if let Some(d) = nearest_drop_distance(def, reader, nx, sy, nz) {
                    best_drop = best_drop.min(d);
                }
            }
        }
    }
    if best_drop == u8::MAX {
        return true;
    }
    nearest_drop_distance(def, reader, tx, sy, tz).unwrap_or(u8::MAX) <= best_drop
}

/// Water cools any adjacent lava (source -> Obsidian Glass, flowing -> Volcanic Basalt).
#[inline]
#[allow(clippy::too_many_arguments)]
fn water_cool_adjacent_lava<N>(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: &mut Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    queued: &mut HashSet<(i32, i32, i32)>,
    cross_notify: &mut N,
    wx: i32,
    wy: i32,
    wz: i32,
) where
    N: FnMut(WorldFluidKind, i32, i32, i32),
{
    // Exclude `(0, +1, 0)` so lava directly above water turns the water below into Storm Slate.
    for (dx, dy, dz) in CARDINAL_5_SIDE_DOWN {
        let (nx, ny, nz) = (wx + dx, wy + dy, wz + dz);
        if let Some(nb) = get_loaded_block(chunks, nx, ny, nz) {
            if nb == BLOCK_LAVA {
                set_loaded_block(
                    chunks,
                    dirty_chunks,
                    deltas,
                    nx,
                    ny,
                    nz,
                    BLOCK_OBSIDIAN_GLASS,
                );
                enqueue_fluid_neighbors_fast(queue, queued, nx, ny, nz);
                cross_notify(WorldFluidKind::Lava, nx, ny, nz);
            } else if is_flow_lava_block(nb) {
                set_loaded_block(
                    chunks,
                    dirty_chunks,
                    deltas,
                    nx,
                    ny,
                    nz,
                    BLOCK_VOLCANIC_BASALT,
                );
                enqueue_fluid_neighbors_fast(queue, queued, nx, ny, nz);
                cross_notify(WorldFluidKind::Lava, nx, ny, nz);
            }
        }
    }
    // Wake lava sitting directly above this water cell so it turns the water into Storm Slate.
    if let Some(above_b) = get_loaded_block(chunks, wx, wy + 1, wz) {
        if is_lava_block(above_b) {
            cross_notify(WorldFluidKind::Lava, wx, wy + 1, wz);
        }
    }
}

/// Lava melts adjacent ice into water, melts snow into air, and chars/burns adjacent crude oil.
/// Returns `true` if any `BLOCK_ICE` melted into `BLOCK_WATER`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn lava_melt_ice_and_ignite_oil<N>(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: &mut Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    queued: &mut HashSet<(i32, i32, i32)>,
    cross_notify: &mut N,
    wx: i32,
    wy: i32,
    wz: i32,
) -> bool
where
    N: FnMut(WorldFluidKind, i32, i32, i32),
{
    let mut melted_ice = false;
    // Check all 6 cardinal neighbors so lava directly below ice/snow/oil also melts or ignites it.
    for (dx, dy, dz) in CARDINAL_6 {
        let (nx, ny, nz) = (wx + dx, wy + dy, wz + dz);
        if let Some(nb) = get_loaded_block(chunks, nx, ny, nz) {
            if nb == BLOCK_ICE {
                set_loaded_block(chunks, dirty_chunks, deltas, nx, ny, nz, BLOCK_WATER);
                enqueue_fluid_neighbors_fast(queue, queued, nx, ny, nz);
                cross_notify(WorldFluidKind::Water, nx, ny, nz);
                melted_ice = true;
            } else if matches!(nb, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT) {
                set_loaded_block(chunks, dirty_chunks, deltas, nx, ny, nz, BLOCK_AIR);
                enqueue_fluid_neighbors_fast(queue, queued, nx, ny, nz);
            } else if nb == BLOCK_CRUDE_OIL {
                set_loaded_block(chunks, dirty_chunks, deltas, nx, ny, nz, BLOCK_MAGMA_CRUST);
                enqueue_fluid_neighbors_fast(queue, queued, nx, ny, nz);
                cross_notify(WorldFluidKind::CrudeOil, nx, ny, nz);
            } else if is_flow_crude_oil_block(nb) {
                set_loaded_block(chunks, dirty_chunks, deltas, nx, ny, nz, BLOCK_AIR);
                enqueue_fluid_neighbors_fast(queue, queued, nx, ny, nz);
                cross_notify(WorldFluidKind::CrudeOil, nx, ny, nz);
            }
        }
    }
    melted_ice
}

#[inline]
fn any_neighbor_is_lava(reader: &mut ChunkReadCache<'_>, wx: i32, wy: i32, wz: i32) -> bool {
    CARDINAL_6.iter().any(|&(dx, dy, dz)| {
        reader
            .get(wx + dx, wy + dy, wz + dz)
            .is_some_and(is_lava_block)
    })
}

/// Universal template-driven cellular fluid simulation step.
#[allow(clippy::too_many_arguments)]
pub fn step_fluid_queue<N>(
    kind: WorldFluidKind,
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    queued: &mut HashSet<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    cross_notify: &mut N,
    max_updates: usize,
) -> usize
where
    N: FnMut(WorldFluidKind, i32, i32, i32),
{
    let mut visited: HashSet<(i32, i32, i32)> = HashSet::with_capacity(max_updates.min(256));
    step_fluid_queue_with_scratch(
        kind,
        chunks,
        queue,
        queued,
        dirty_chunks,
        deltas,
        cross_notify,
        &mut visited,
        max_updates,
    )
}

/// Reusable-scratch variant of [`step_fluid_queue`] that clears and reuses `visited` across ticks.
#[allow(clippy::too_many_arguments)]
pub fn step_fluid_queue_with_scratch<N>(
    kind: WorldFluidKind,
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    queued: &mut HashSet<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    mut deltas: Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    cross_notify: &mut N,
    visited: &mut HashSet<(i32, i32, i32)>,
    max_updates: usize,
) -> usize
where
    N: FnMut(WorldFluidKind, i32, i32, i32),
{
    if queue.is_empty() {
        queued.clear();
        return 0;
    }
    if max_updates == 0 {
        return 0;
    }
    if queue.len() > queued.len() {
        queued.extend(queue.iter().copied());
    }
    let def = kind.def();
    let mut processed = 0usize;
    visited.clear();

    let mut wave_remaining = queue.len();
    while processed < max_updates && wave_remaining > 0 {
        let Some((wx, wy, wz)) = queue.pop_front() else {
            break;
        };
        wave_remaining -= 1;
        if !visited.insert((wx, wy, wz)) {
            continue;
        }
        queued.remove(&(wx, wy, wz));
        let (cur, mut below, above) = {
            let mut reader = ChunkReadCache::new(chunks);
            let Some(cur) = reader.get(wx, wy, wz) else {
                continue;
            };
            let below = reader.get(wx, wy - 1, wz).unwrap_or(BLOCK_AIR);
            let above = reader.get(wx, wy + 1, wz).unwrap_or(BLOCK_AIR);
            (cur, below, above)
        };
        processed += 1;

        let is_cur_fluid = def.matches_block(cur);

        // Pre-step reactions for existing fluid cells.
        if is_cur_fluid {
            match kind {
                WorldFluidKind::Water => {
                    water_cool_adjacent_lava(
                        chunks,
                        dirty_chunks,
                        &mut deltas,
                        queue,
                        queued,
                        cross_notify,
                        wx,
                        wy,
                        wz,
                    );
                }
                WorldFluidKind::Lava => {
                    if lava_melt_ice_and_ignite_oil(
                        chunks,
                        dirty_chunks,
                        &mut deltas,
                        queue,
                        queued,
                        cross_notify,
                        wx,
                        wy,
                        wz,
                    ) {
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
                        continue;
                    }
                    if wy > 1 && is_water_block(below) {
                        set_loaded_block(
                            chunks,
                            dirty_chunks,
                            &mut deltas,
                            wx,
                            wy - 1,
                            wz,
                            BLOCK_STORM_SLATE,
                        );
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy - 1, wz);
                        cross_notify(WorldFluidKind::Water, wx, wy - 1, wz);
                        below = BLOCK_STORM_SLATE;
                    }
                    let side_or_above_water = {
                        let mut reader = ChunkReadCache::new(chunks);
                        CARDINAL_5_SIDE_DOWN.iter().any(|&(dx, dy, dz)| {
                            dy >= 0
                                && reader
                                    .get(wx + dx, wy + dy, wz + dz)
                                    .is_some_and(is_water_block)
                        }) || reader.get(wx, wy + 1, wz).is_some_and(is_water_block)
                    };
                    if side_or_above_water {
                        let cooled = if def.is_source(cur) {
                            BLOCK_OBSIDIAN_GLASS
                        } else {
                            BLOCK_VOLCANIC_BASALT
                        };
                        set_loaded_block(chunks, dirty_chunks, &mut deltas, wx, wy, wz, cooled);
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
                        cross_notify(WorldFluidKind::Water, wx, wy, wz);
                        continue;
                    }
                }
                WorldFluidKind::CrudeOil => {
                    let touches_lava = {
                        let mut reader = ChunkReadCache::new(chunks);
                        any_neighbor_is_lava(&mut reader, wx, wy, wz)
                    };
                    if touches_lava {
                        let charred = if def.is_source(cur) {
                            BLOCK_MAGMA_CRUST
                        } else {
                            BLOCK_AIR
                        };
                        set_loaded_block(chunks, dirty_chunks, &mut deltas, wx, wy, wz, charred);
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
                        cross_notify(WorldFluidKind::Lava, wx, wy, wz);
                        continue;
                    }
                }
            }
        }

        let solid_support = wy <= 1 || !def.can_replace(below);
        let refill_support = wy <= 1 || is_block_collidable(below) || def.is_source(below);

        // Source cells stay intact and push downward / outward.
        if def.is_source(cur) {
            if wy > 1 && def.can_replace(below) && def.level(below) != Some(def.max_flow_level) {
                set_loaded_block(
                    chunks,
                    dirty_chunks,
                    &mut deltas,
                    wx,
                    wy - 1,
                    wz,
                    def.flow_base,
                );
                enqueue_fluid_neighbors_fast(queue, queued, wx, wy - 1, wz);
            }
            if solid_support {
                let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)];
                let mut best_drop = u8::MAX;
                let mut eligible = [false; 4];
                let mut drop_dists = [u8::MAX; 4];
                {
                    let mut reader = ChunkReadCache::new(chunks);
                    for (idx, (dx, dz)) in dirs.iter().enumerate() {
                        let (nx, nz) = (wx + dx, wz + dz);
                        if let Some(nb) = reader.get(nx, wy, nz) {
                            if def.can_replace(nb)
                                && def.level(nb).unwrap_or(0) < def.max_flow_level
                            {
                                if def.ledge_bias {
                                    if let Some(d) =
                                        nearest_drop_distance(def, &mut reader, nx, wy, nz)
                                    {
                                        drop_dists[idx] = d;
                                        best_drop = best_drop.min(d);
                                    }
                                }
                                eligible[idx] = true;
                            }
                        }
                    }
                }
                for (idx, (dx, dz)) in dirs.iter().enumerate() {
                    if !eligible[idx] {
                        continue;
                    }
                    let (nx, nz) = (wx + dx, wz + dz);
                    if def.ledge_bias && best_drop < u8::MAX && drop_dists[idx] > best_drop {
                        continue;
                    }
                    set_loaded_block(chunks, dirty_chunks, &mut deltas, nx, wy, nz, def.flow_base);
                    enqueue_fluid_neighbors_fast(queue, queued, nx, wy, nz);
                }
            }
            continue;
        }

        // Ignore solid blocks that cannot turn into this fluid.
        let is_meltable_snow = def.melts_snow && matches!(cur, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT);
        if cur != BLOCK_AIR && !is_cur_fluid && !is_meltable_snow {
            continue;
        }

        // Compute desired level for air / flowing / meltable-snow cell.
        let mut horiz_sources = 0usize;
        let mut max_neighbor_spread = 0u8;
        {
            let mut reader = ChunkReadCache::new(chunks);
            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, nz) = (wx + dx, wz + dz);
                let Some(nb) = reader.get(nx, wy, nz) else {
                    continue;
                };
                if def.infinite_2source_refill && nb == def.source_block {
                    horiz_sources += 1;
                }
                if supports_fluid_horizontal_spread(def, &mut reader, nx, wy, nz) {
                    if def.ledge_bias
                        && def.is_source(nb)
                        && !source_allows_spread_to(def, &mut reader, nx, wy, nz, wx, wz)
                    {
                        continue;
                    }
                    if let Some(nlvl) = def.level(nb) {
                        if nlvl > 1 {
                            max_neighbor_spread = max_neighbor_spread.max(nlvl - 1);
                        }
                    }
                }
            }
        }

        let new_block = if def.infinite_2source_refill && horiz_sources >= 2 && refill_support {
            def.source_block
        } else if def.matches_block(above) {
            def.flow_base
        } else if max_neighbor_spread > 0 {
            def.block_for_level(max_neighbor_spread)
        } else {
            BLOCK_AIR
        };

        // Pre-write reactions for newly arriving Lava or Crude Oil.
        if def.matches_block(new_block) {
            match kind {
                WorldFluidKind::Lava => {
                    lava_melt_ice_and_ignite_oil(
                        chunks,
                        dirty_chunks,
                        &mut deltas,
                        queue,
                        queued,
                        cross_notify,
                        wx,
                        wy,
                        wz,
                    );
                    let side_or_above_water = {
                        let mut reader = ChunkReadCache::new(chunks);
                        below = reader.get(wx, wy - 1, wz).unwrap_or(BLOCK_AIR);
                        CARDINAL_5_SIDE_DOWN.iter().any(|&(dx, dy, dz)| {
                            dy >= 0
                                && reader
                                    .get(wx + dx, wy + dy, wz + dz)
                                    .is_some_and(is_water_block)
                        }) || reader.get(wx, wy + 1, wz).is_some_and(is_water_block)
                    };
                    if side_or_above_water {
                        set_loaded_block(
                            chunks,
                            dirty_chunks,
                            &mut deltas,
                            wx,
                            wy,
                            wz,
                            BLOCK_VOLCANIC_BASALT,
                        );
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
                        cross_notify(WorldFluidKind::Water, wx, wy, wz);
                        continue;
                    }
                    if wy > 1 && is_water_block(below) {
                        if new_block != cur {
                            set_loaded_block(
                                chunks,
                                dirty_chunks,
                                &mut deltas,
                                wx,
                                wy,
                                wz,
                                new_block,
                            );
                        }
                        set_loaded_block(
                            chunks,
                            dirty_chunks,
                            &mut deltas,
                            wx,
                            wy - 1,
                            wz,
                            BLOCK_STORM_SLATE,
                        );
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
                        enqueue_fluid_neighbors_fast(queue, queued, wx, wy - 1, wz);
                        cross_notify(WorldFluidKind::Water, wx, wy - 1, wz);
                        continue;
                    }
                }
                WorldFluidKind::CrudeOil => {
                    let touches_lava = {
                        let mut reader = ChunkReadCache::new(chunks);
                        any_neighbor_is_lava(&mut reader, wx, wy, wz)
                    };
                    if touches_lava {
                        if cur != BLOCK_AIR {
                            set_loaded_block(
                                chunks,
                                dirty_chunks,
                                &mut deltas,
                                wx,
                                wy,
                                wz,
                                BLOCK_AIR,
                            );
                            enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
                        }
                        cross_notify(WorldFluidKind::Lava, wx, wy, wz);
                        continue;
                    }
                }
                WorldFluidKind::Water => {}
            }
        }

        if new_block != cur {
            set_loaded_block(chunks, dirty_chunks, &mut deltas, wx, wy, wz, new_block);
            enqueue_fluid_neighbors_fast(queue, queued, wx, wy, wz);
        }

        if kind == WorldFluidKind::Water && def.matches_block(new_block) {
            water_cool_adjacent_lava(
                chunks,
                dirty_chunks,
                &mut deltas,
                queue,
                queued,
                cross_notify,
                wx,
                wy,
                wz,
            );
        }

        // Propagate downward or outward when landing on solid support.
        if let Some(new_lvl) = def.level(new_block) {
            if wy > 1 && def.can_replace(below) && def.level(below) != Some(def.max_flow_level) {
                set_loaded_block(
                    chunks,
                    dirty_chunks,
                    &mut deltas,
                    wx,
                    wy - 1,
                    wz,
                    def.flow_base,
                );
                enqueue_fluid_neighbors_fast(queue, queued, wx, wy - 1, wz);
            } else if solid_support && new_lvl > 1 {
                let mut to_enqueue = [(0i32, 0i32); 4];
                let mut enqueue_len = 0usize;
                {
                    let mut reader = ChunkReadCache::new(chunks);
                    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        let (nx, nz) = (wx + dx, wz + dz);
                        if let Some(nb) = reader.get(nx, wy, nz) {
                            if def.can_replace(nb) && def.level(nb).unwrap_or(0) + 1 < new_lvl {
                                to_enqueue[enqueue_len] = (nx, nz);
                                enqueue_len += 1;
                            }
                        }
                    }
                }
                for &(nx, nz) in &to_enqueue[..enqueue_len] {
                    enqueue_fluid_neighbors_fast(queue, queued, nx, wy, nz);
                }
            }
        }
    }

    processed
}

/// Samples a normalized horizontal `[fx, fz]` flow vector for any [`WorldFluidKind`].
///
/// Uses deterministic river channel direction for `BLOCK_RIVER_WATER`, finite-difference level
/// gradients for flowing blocks, and `[0.0, 0.0]` for still source blocks or dry cells.
pub fn sample_fluid_flow_vector_with_ceiling<F>(
    world_seed: u64,
    world_ceiling: u32,
    get_block: &F,
    wx: i32,
    wy: i32,
    wz: i32,
) -> [f32; 2]
where
    F: Fn(i32, i32, i32) -> u16,
{
    let b = get_block(wx, wy, wz);
    if b == BLOCK_RIVER_WATER {
        if let Some(sample) = sample_river_at_with_ceiling(world_seed, world_ceiling, wx, wz) {
            if sample.in_channel {
                return sample.flow_xz;
            }
        }
        return [0.0, 0.0];
    }

    let Some(def) = fluid_def_of_block(b) else {
        return [0.0, 0.0];
    };
    let Some(here_lvl) = def.level(b) else {
        return [0.0, 0.0];
    };
    if here_lvl > def.max_flow_level {
        return [0.0, 0.0];
    }

    let mut fx = 0.0_f32;
    let mut fz = 0.0_f32;
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let nb = get_block(wx + dx, wy, wz + dz);
        if nb == BLOCK_AIR {
            fx += dx as f32;
            fz += dz as f32;
        } else if let Some(nl) = def.level(nb) {
            let diff = (here_lvl as f32) - (nl as f32);
            fx += (dx as f32) * diff * 0.5;
            fz += (dz as f32) * diff * 0.5;
        }
    }
    let len = (fx * fx + fz * fz).sqrt();
    if len > 1e-3 {
        [fx / len, fz / len]
    } else {
        [0.0, 0.0]
    }
}

/// Convenience wrapper around [`sample_fluid_flow_vector_with_ceiling`] using [`DEFAULT_WORLD_CEILING`].
pub fn sample_fluid_flow_vector<F>(
    world_seed: u64,
    get_block: &F,
    wx: i32,
    wy: i32,
    wz: i32,
) -> [f32; 2]
where
    F: Fn(i32, i32, i32) -> u16,
{
    sample_fluid_flow_vector_with_ceiling(world_seed, DEFAULT_WORLD_CEILING, get_block, wx, wy, wz)
}

// --- Backward-compatible Water & Lava wrappers ---

#[inline]
pub fn enqueue_water_neighbors(queue: &mut VecDeque<(i32, i32, i32)>, wx: i32, wy: i32, wz: i32) {
    enqueue_fluid_neighbors(queue, wx, wy, wz);
}

#[inline]
pub fn enqueue_lava_neighbors(queue: &mut VecDeque<(i32, i32, i32)>, wx: i32, wy: i32, wz: i32) {
    enqueue_fluid_neighbors(queue, wx, wy, wz);
}

pub fn step_water_queue(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    max_updates: usize,
) -> usize {
    step_water_queue_with_deltas(chunks, queue, dirty_chunks, None, max_updates)
}

pub fn step_water_queue_with_deltas(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    max_updates: usize,
) -> usize {
    step_water_queue_with_cross_queue(chunks, queue, dirty_chunks, deltas, None, max_updates)
}

pub fn step_water_queue_with_cross_queue(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    mut other_queue: Option<&mut VecDeque<(i32, i32, i32)>>,
    max_updates: usize,
) -> usize {
    let mut notify = |k: WorldFluidKind, x: i32, y: i32, z: i32| {
        if k == WorldFluidKind::Lava {
            if let Some(oq) = other_queue.as_deref_mut() {
                enqueue_fluid_neighbors(oq, x, y, z);
            }
        }
    };
    let mut queued: HashSet<(i32, i32, i32)> = queue.iter().copied().collect();
    step_fluid_queue(
        WorldFluidKind::Water,
        chunks,
        queue,
        &mut queued,
        dirty_chunks,
        deltas,
        &mut notify,
        max_updates,
    )
}

pub fn step_lava_queue(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    max_updates: usize,
) -> usize {
    step_lava_queue_with_deltas(chunks, queue, dirty_chunks, None, max_updates)
}

pub fn step_lava_queue_with_deltas(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    max_updates: usize,
) -> usize {
    step_lava_queue_with_cross_queue(chunks, queue, dirty_chunks, deltas, None, max_updates)
}

pub fn step_lava_queue_with_cross_queue(
    chunks: &mut BTreeMap<(i32, i32), VoxelChunk>,
    queue: &mut VecDeque<(i32, i32, i32)>,
    dirty_chunks: &mut BTreeSet<(i32, i32)>,
    deltas: Option<(&mut Vec<(i32, i32, i32, u16)>, &mut bool)>,
    mut other_queue: Option<&mut VecDeque<(i32, i32, i32)>>,
    max_updates: usize,
) -> usize {
    let mut notify = |k: WorldFluidKind, x: i32, y: i32, z: i32| {
        if k == WorldFluidKind::Water {
            if let Some(oq) = other_queue.as_deref_mut() {
                enqueue_fluid_neighbors(oq, x, y, z);
            }
        }
    };
    let mut queued: HashSet<(i32, i32, i32)> = queue.iter().copied().collect();
    step_fluid_queue(
        WorldFluidKind::Lava,
        chunks,
        queue,
        &mut queued,
        dirty_chunks,
        deltas,
        &mut notify,
        max_updates,
    )
}

#[inline]
pub fn sample_water_flow_vector<F>(
    world_seed: u64,
    get_block: &F,
    wx: i32,
    wy: i32,
    wz: i32,
) -> [f32; 2]
where
    F: Fn(i32, i32, i32) -> u16,
{
    sample_fluid_flow_vector(world_seed, get_block, wx, wy, wz)
}

#[inline]
pub fn sample_lava_flow_vector<F>(get_block: &F, wx: i32, wy: i32, wz: i32) -> [f32; 2]
where
    F: Fn(i32, i32, i32) -> u16,
{
    sample_fluid_flow_vector(0, get_block, wx, wy, wz)
}
