//! Volcanic region hazard scoring, stratovolcano landmarks, and eruption anchor selection.
//!
//! Integrates directly with Aetherwork's existing volcanic surface biomes
//! (`volcanic_crags`, `obsidian_wastes`, `cinder_dunes`, `scoria_fields`, `basalt_columns`,
//! `volcanic_jungle_slopes`) so volcanic regions naturally host cones with lava calderas and
//! vertical magma conduits connecting down to the deep underground magma sea, and also carry
//! a heightened chance of triggering [`crate::DisasterKind::VolcanicEruption`] events.

use crate::biomes::{builtin_biomes, sample_biome_at};
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};

const LOCAL_VOLCANO_CACHE_CAP: usize = 64;

struct LocalVolcanoCache {
    last: Option<((u64, u32, i32, i32), Option<VolcanoSite>)>,
    map: HashMap<(u64, u32, i32, i32), Option<VolcanoSite>>,
    order: VecDeque<(u64, u32, i32, i32)>,
}

impl LocalVolcanoCache {
    fn new() -> Self {
        Self {
            last: None,
            map: HashMap::with_capacity(LOCAL_VOLCANO_CACHE_CAP),
            order: VecDeque::with_capacity(LOCAL_VOLCANO_CACHE_CAP),
        }
    }

    fn get(&mut self, key: (u64, u32, i32, i32)) -> Option<Option<VolcanoSite>> {
        if let Some((last_k, last_v)) = self.last {
            if last_k == key {
                return Some(last_v);
            }
        }
        if let Some(&val) = self.map.get(&key) {
            self.last = Some((key, val));
            return Some(val);
        }
        None
    }

    fn insert(&mut self, key: (u64, u32, i32, i32), val: Option<VolcanoSite>) {
        self.last = Some((key, val));
        if self.map.contains_key(&key) {
            return;
        }
        while self.order.len() >= LOCAL_VOLCANO_CACHE_CAP {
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

thread_local! {
    static LOCAL_VOLCANO_CACHE: RefCell<LocalVolcanoCache> =
        RefCell::new(LocalVolcanoCache::new());
}

/// Size of each deterministic volcano candidate grid cell in blocks (`256 × 256`).
pub const VOLCANO_REGION_SIZE: i32 = 256;

/// Returns `true` if `id` is one of Aetherwork's volcanic/basaltic surface biomes.
#[inline]
pub fn is_volcanic_biome_id(id: &str) -> bool {
    matches!(
        id,
        "aetherwork:volcanic_crags"
            | "aetherwork:obsidian_wastes"
            | "aetherwork:cinder_dunes"
            | "aetherwork:scoria_fields"
            | "aetherwork:basalt_columns"
            | "aetherwork:volcanic_jungle_slopes"
    )
}

/// Returns normalized regional volcanic hazard score (`0.05` temperate, `0.25` hot arid, `0.85` volcanic).
pub fn volcanic_region_hazard(world_seed: u64, wx: i32, wz: i32) -> f32 {
    let biome = sample_biome_at(world_seed, wx, wz, builtin_biomes());
    if is_volcanic_biome_id(&biome.id) {
        0.85
    } else if biome.base_temperature_c >= 30.0 {
        0.25
    } else {
        0.05
    }
}

/// Deterministic stratovolcano site placed within a `256 × 256` region cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolcanoSite {
    pub center_x: i32,
    pub center_z: i32,
    pub base_radius: i32,
    pub cone_height: i32,
    pub crater_radius: i32,
    pub base_y: i32,
    pub rim_y: i32,
    pub caldera_lava_y: i32,
    pub active: bool,
}

/// Column-level elevation & lava-structure descriptor for a world `(wx, wz)` column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolcanoColumnSample {
    pub delta_y: i32,
    pub in_caldera: bool,
    pub in_conduit: bool,
    pub in_conduit_wall: bool,
    pub on_slope: bool,
    pub slope_t: f32,
    pub rim_y: i32,
    pub caldera_lava_y: i32,
    pub active: bool,
}

#[inline]
fn hash_2d(seed: u64, ix: i32, iz: i32) -> f32 {
    let mut h = seed
        ^ ((ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    (h & 0x00FF_FFFF) as f32 / 16_777_215.0
}

/// Computes the deterministic candidate center `(cx, cz)` inside region `(rx, rz)`.
/// Always stays `>= 64` blocks inside cell borders (`> max effective base radius ~61`) so cones never bleed.
#[inline]
pub fn candidate_center(world_seed: u64, rx: i32, rz: i32) -> (i32, i32) {
    let ox = 64 + (hash_2d(world_seed ^ 0x564F_4C31, rx, rz) * 128.0) as i32;
    let oz = 64 + (hash_2d(world_seed ^ 0x564F_4C32, rx, rz) * 128.0) as i32;
    (
        rx.saturating_mul(VOLCANO_REGION_SIZE).saturating_add(ox),
        rz.saturating_mul(VOLCANO_REGION_SIZE).saturating_add(oz),
    )
}

/// Returns the deterministic [`VolcanoSite`] in region `(rx, rz)`, if one spawns there.
pub fn volcano_in_region(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Option<VolcanoSite> {
    if world_ceiling == 0 {
        return None;
    }
    let key = (world_seed, world_ceiling, rx, rz);
    if let Some(cached) = LOCAL_VOLCANO_CACHE.with(|c| c.borrow_mut().get(key)) {
        return cached;
    }
    let site = compute_volcano_in_region(world_seed, world_ceiling, rx, rz);
    LOCAL_VOLCANO_CACHE.with(|c| c.borrow_mut().insert(key, site));
    site
}

fn compute_volcano_in_region(
    world_seed: u64,
    world_ceiling: u32,
    rx: i32,
    rz: i32,
) -> Option<VolcanoSite> {
    let (cx, cz) = candidate_center(world_seed, rx, rz);
    // Keep starter spawn clearing completely free of volcanic cones.
    if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 140 * 140 {
        return None;
    }
    let biome = sample_biome_at(world_seed, cx, cz, builtin_biomes());
    let is_volc = is_volcanic_biome_id(&biome.id);
    let spawn_chance = if is_volc { 0.68 } else { 0.04 };
    let roll = hash_2d(world_seed ^ 0x564F_4C33, rx, rz);
    if roll >= spawn_chance {
        return None;
    }
    let sea_level = crate::world::sea_level_for_ceiling(world_ceiling);
    let max_y = crate::world::max_terrain_y_for_ceiling(world_ceiling);
    let raw_h =
        crate::world::sample_raw_continental_height_with_ceiling(world_seed, world_ceiling, cx, cz);
    if raw_h < sea_level - 2 {
        return None;
    }
    let headroom = (max_y - sea_level).max(16) as f32;
    let biome_elev_scale = (headroom / 320.0).clamp(0.10, 3.0);
    let safe_cap = (sea_level as f32 + headroom * 0.76).floor() as i32;
    let base_y = (raw_h as f32 + biome.elevation_bias * 2.2 * biome_elev_scale)
        .clamp(sea_level as f32, max_y as f32)
        .round() as i32;
    if base_y + 18 > safe_cap {
        return None;
    }
    let cone_scale = (headroom / 360.0).clamp(0.45, 1.20);
    let raw_cone = 24.0 + hash_2d(world_seed ^ 0x564F_4C35, rx, rz) * 22.0;
    let cone_height = (raw_cone * cone_scale)
        .round()
        .clamp(18.0, (safe_cap - base_y).min(52) as f32) as i32;
    let crater_radius = 5 + (hash_2d(world_seed ^ 0x564F_4C36, rx, rz) * 3.99) as i32;
    let base_radius =
        ((cone_height as f32 * 1.15) + 4.0 + hash_2d(world_seed ^ 0x564F_4C34, rx, rz) * 8.0)
            .round()
            .clamp(34.0, 56.0) as i32;
    let rim_y = (base_y + cone_height).min(safe_cap);
    let caldera_lava_y = rim_y - 4;
    let active = is_volc || hash_2d(world_seed ^ 0x564F_4C37, rx, rz) < 0.60;
    Some(VolcanoSite {
        center_x: cx,
        center_z: cz,
        base_radius,
        cone_height,
        crater_radius,
        base_y,
        rim_y,
        caldera_lava_y,
        active,
    })
}

/// Resolves the single potential [`VolcanoSite`] whose cone/caldera can overlap the padded
/// `18×18` footprint of chunk `(cx, cz)`.
///
/// Candidate centers always stay `>= 64` blocks inside `256×256` region cells while effective
/// base radii stay `<= 61`, so at most one region can overlap any chunk.
#[inline]
pub fn chunk_volcano_site(
    world_seed: u64,
    world_ceiling: u32,
    cx: i32,
    cz: i32,
) -> Option<(i32, i32, VolcanoSite)> {
    if world_ceiling == 0 {
        return None;
    }
    let base_wx = cx * 16;
    let base_wz = cz * 16;
    let rx = base_wx.div_euclid(VOLCANO_REGION_SIZE);
    let rz = base_wz.div_euclid(VOLCANO_REGION_SIZE);
    let (vcx, vcz) = candidate_center(world_seed, rx, rz);
    let nx = vcx.clamp(base_wx - 1, base_wx + 16);
    let nz = vcz.clamp(base_wz - 1, base_wz + 16);
    let dx = (nx - vcx) as i64;
    let dz = (nz - vcz) as i64;
    if dx * dx + dz * dz > 62 * 62 {
        return None;
    }
    volcano_in_region(world_seed, world_ceiling, rx, rz).map(|s| (rx, rz, s))
}

/// Evaluates a pre-resolved [`VolcanoSite`] at column `(wx, wz)`.
#[inline]
pub fn sample_volcano_column_for_site(
    world_seed: u64,
    rx: i32,
    rz: i32,
    site: VolcanoSite,
    wx: i32,
    wz: i32,
    base_land_y: i32,
) -> Option<VolcanoColumnSample> {
    let dx = (wx - site.center_x) as f32;
    let dz = (wz - site.center_z) as f32;
    let r2 = dx * dx + dz * dz;
    if r2 > (62.0 * 62.0) {
        return None;
    }
    let r = r2.sqrt();
    let angle = dz.atan2(dx);
    let p1 = hash_2d(world_seed ^ 0x564F_4C38, rx, rz) * std::f32::consts::TAU;
    let p2 = hash_2d(world_seed ^ 0x564F_4C39, rx, rz) * std::f32::consts::TAU;
    let ridge = (angle * 5.0 + p1).sin() * 0.6 + (angle * 9.0 + p2).cos() * 0.4;
    let eff_base_r = site.base_radius as f32 * (1.0 + ridge * 0.08);
    if r > eff_base_r {
        return None;
    }
    let crater_r = site.crater_radius as f32;
    if r > crater_r {
        let t = ((eff_base_r - r) / (eff_base_r - crater_r).max(1.0)).clamp(0.0, 1.0);
        // Smooth concave-up stratovolcano slope rising continuously to `site.rim_y` at the crater edge.
        let profile = t.powf(1.35);
        let rim_blend = ((t - 0.84) / 0.16).clamp(0.0, 1.0);
        let smooth_rim = rim_blend * rim_blend * (3.0 - 2.0 * rim_blend);
        let rim_crag = ((ridge + 0.9) * 1.35 * t * t).max(0.0);
        let cone_y = site.base_y as f32
            + site.cone_height as f32 * (profile * (1.0 - smooth_rim) + smooth_rim)
            + rim_crag;
        let smooth = t * t * (3.0 - 2.0 * t);
        let mut final_y =
            (base_land_y as f32 + (cone_y - base_land_y as f32) * smooth).round() as i32;
        if t >= 0.92 {
            final_y = final_y.max(site.rim_y);
        }
        final_y = final_y.max(base_land_y);
        Some(VolcanoColumnSample {
            delta_y: (final_y - base_land_y).max(0),
            in_caldera: false,
            in_conduit: false,
            in_conduit_wall: false,
            on_slope: t > 0.12,
            slope_t: t,
            rim_y: site.rim_y,
            caldera_lava_y: site.caldera_lava_y,
            active: site.active,
        })
    } else {
        let u = (r / crater_r.max(1.0)).clamp(0.0, 1.0);
        let bowl_depth = (10.0 * (1.0 - u * u)).round() as i32;
        let bowl_y = (site.rim_y - bowl_depth).max(site.base_y + 2);
        Some(VolcanoColumnSample {
            delta_y: bowl_y - base_land_y,
            in_caldera: true,
            in_conduit: r <= 2.8,
            in_conduit_wall: r > 2.8 && r <= 4.5,
            on_slope: false,
            slope_t: 1.0,
            rim_y: site.rim_y,
            caldera_lava_y: site.caldera_lava_y,
            active: site.active,
        })
    }
}

/// Evaluates whether column `(wx, wz)` falls on a stratovolcano cone, caldera, or magma conduit.
/// Fast-rejects columns outside the candidate footprint before querying biomes or continental height.
pub fn sample_volcano_column(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    base_land_y: i32,
) -> Option<VolcanoColumnSample> {
    if world_ceiling == 0 {
        return None;
    }
    let rx = wx.div_euclid(VOLCANO_REGION_SIZE);
    let rz = wz.div_euclid(VOLCANO_REGION_SIZE);
    let (cx, cz) = candidate_center(world_seed, rx, rz);
    let dx = (wx - cx) as f32;
    let dz = (wz - cz) as f32;
    if dx * dx + dz * dz > (62.0 * 62.0) {
        return None;
    }
    let site = volcano_in_region(world_seed, world_ceiling, rx, rz)?;
    sample_volcano_column_for_site(world_seed, rx, rz, site, wx, wz, base_land_y)
}

/// Finds the nearest [`VolcanoSite`] within `max_dist` blocks horizontally of `(wx, wz)`.
pub fn nearest_volcano_for_pos(
    world_seed: u64,
    world_ceiling: u32,
    wx: i32,
    wz: i32,
    max_dist: i32,
) -> Option<VolcanoSite> {
    if world_ceiling == 0 {
        return None;
    }
    let rx0 = wx.div_euclid(VOLCANO_REGION_SIZE);
    let rz0 = wz.div_euclid(VOLCANO_REGION_SIZE);
    let span = (max_dist / VOLCANO_REGION_SIZE).clamp(1, 3);
    let max_d2 = (max_dist as i64) * (max_dist as i64);
    let mut best: Option<(i64, VolcanoSite)> = None;
    for rz in (rz0 - span)..=(rz0 + span) {
        for rx in (rx0 - span)..=(rx0 + span) {
            let Some(site) = volcano_in_region(world_seed, world_ceiling, rx, rz) else {
                continue;
            };
            let dx = (site.center_x - wx) as i64;
            let dz = (site.center_z - wz) as i64;
            let d2 = dx * dx + dz * dz;
            if d2 <= max_d2 && best.is_none_or(|(bd, _)| d2 < bd) {
                best = Some((d2, site));
            }
        }
    }
    best.map(|(_, s)| s)
}
