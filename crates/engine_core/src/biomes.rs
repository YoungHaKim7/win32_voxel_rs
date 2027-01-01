//! Overworld biome definitions, macro-climate noise sampling, and seasonal weather rules.
//!
//! This module drives surface biome selection and climate behavior across the engine:
//! - **Built-in catalog ([`default_biomes`] / [`builtin_biomes`])**: 136 overworld biomes across
//!   five [`BiomeClimate`] families (`Temperate`, `Desert`, `Tropical`, `Snowy`, `Coastal`), kept in
//!   sync with `packs/aetherwork_base/dictionaries/biomes.json`.
//! - **Macro-climate sampling ([`sample_climate_at`])**: Domain-warped 2D value noise producing
//!   `(temperature_c, humidity)` in `[-10.0, 38.0] °C` and `[0.05, 0.95]`, with a smooth transition
//!   out of a mild `(17.0 °C, 0.55)` starter valley between `80 m` and `184 m` from `(0, 0)`.
//! - **4D biome lookup ([`sample_biome_at`])**: Matches `(temp, humidity, variety1, variety2)`
//!   against a temperature-sorted `BiomeLookupTable` using binary search and outward pruning,
//!   so biomes sharing a climate band form distinct regional patches rather than a single winner.
//! - **Terrain blending ([`sample_blended_biome_terrain`])**: 9-tap weighted filter over a `±28 m`
//!   neighborhood to prevent sudden elevation cliffs at biome seams.
//! - **Thread safety**: Built-in biomes and their lookup table are lazily initialized in
//!   [`OnceLock`] statics; custom data-driven packs use a thread-local cache keyed by slice
//!   pointer, length, and first/last biome IDs.

use crate::{Season, Weather};
use content_loader::{BiomeClimate, BiomeDefPack, BiomeSeasonEffectPack};
use std::sync::OnceLock;

/// Lazily initialized catalog of all 136 built-in overworld biomes.
static BUILTIN_BIOMES: OnceLock<Vec<BiomeDefPack>> = OnceLock::new();
/// Lazily initialized 4D lookup table for [`BUILTIN_BIOMES`].
static BUILTIN_BIOME_TABLE: OnceLock<BiomeLookupTable> = OnceLock::new();

/// Temperature-sorted acceleration structure for 4D nearest-neighbor biome lookup.
#[derive(Clone)]
struct BiomeLookupTable {
    /// Sorted ascending by `base_temperature_c`: `(original_idx, [temp_c, humidity, slot1, slot2])`.
    sorted: Vec<(usize, [f32; 4])>,
}

impl BiomeLookupTable {
    /// Builds a temperature-sorted lookup table from a slice of biome definitions.
    fn build(biomes: &[BiomeDefPack]) -> Self {
        let mut sorted: Vec<(usize, [f32; 4])> = biomes
            .iter()
            .enumerate()
            .map(|(idx, b)| {
                (
                    idx,
                    [
                        b.base_temperature_c,
                        b.humidity,
                        biome_id_slot(&b.id),
                        biome_id_slot_alt(&b.id),
                    ],
                )
            })
            .collect();
        // Tie-break on original index to guarantee deterministic ordering when temperatures match.
        sorted.sort_by(|a, b| {
            a.1[0]
                .partial_cmp(&b.1[0])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        Self { sorted }
    }

    /// Exact nearest-neighbor search in 4D `(temp, humidity, variety1, variety2)` space using
    /// binary search on temperature + outward early-exit pruning (`dt*dt >= best_dist`).
    #[inline]
    fn find_best(&self, target_temp_c: f32, target_humidity: f32, v1: f32, v2: f32) -> usize {
        if self.sorted.is_empty() {
            return 0;
        }
        // Normalize temperature (~16 °C band) and humidity (~0.42 band) so both axes contribute
        // comparably to Euclidean distance, while variety axes are weighted at 0.55.
        let inv_t = 1.0_f32 / 16.0;
        let inv_h = 1.0_f32 / 0.42;
        let mid = self.sorted.partition_point(|k| k.1[0] < target_temp_c);

        let mut best_idx = self.sorted[mid.min(self.sorted.len() - 1)].0;
        let mut best_dist = f32::INFINITY;

        // Scan right (ascending temp >= target_temp_c); once dt² >= best_dist, no further entry can win.
        for &(orig_idx, [bt, bh, s1, s2]) in &self.sorted[mid..] {
            let dt = (bt - target_temp_c) * inv_t;
            let dt2 = dt * dt;
            if dt2 >= best_dist {
                break;
            }
            let dh = (bh - target_humidity) * inv_h;
            let dv1 = v1 - s1;
            let dv2 = v2 - s2;
            let d = dt2 + dh * dh + (dv1 * dv1 + dv2 * dv2) * 0.55;
            if d < best_dist || (d == best_dist && orig_idx < best_idx) {
                best_dist = d;
                best_idx = orig_idx;
            }
        }

        // Scan left (descending temp < target_temp_c) with the same early-exit bound.
        for &(orig_idx, [bt, bh, s1, s2]) in self.sorted[..mid].iter().rev() {
            let dt = (target_temp_c - bt) * inv_t;
            let dt2 = dt * dt;
            if dt2 >= best_dist {
                break;
            }
            let dh = (bh - target_humidity) * inv_h;
            let dv1 = v1 - s1;
            let dv2 = v2 - s2;
            let d = dt2 + dh * dh + (dv1 * dv1 + dv2 * dv2) * 0.55;
            if d < best_dist || (d == best_dist && orig_idx < best_idx) {
                best_dist = d;
                best_idx = orig_idx;
            }
        }

        best_idx
    }
}

/// Returns a cached `'static` slice of all 136 built-in overworld biomes.
pub fn builtin_biomes() -> &'static [BiomeDefPack] {
    BUILTIN_BIOMES.get_or_init(default_biomes)
}

/// Returns the cached 4D lookup table for [`builtin_biomes`].
fn builtin_biome_table() -> &'static BiomeLookupTable {
    BUILTIN_BIOME_TABLE.get_or_init(|| BiomeLookupTable::build(builtin_biomes()))
}

/// Returns the canonical display label for a [`Season`] (used when matching pack seasonal effects).
pub fn season_label(season: Season) -> &'static str {
    match season {
        Season::Spring => "Spring",
        Season::Summer => "Summer",
        Season::Autumn => "Autumn",
        Season::Winter => "Winter",
    }
}

/// Looks up the [`BiomeSeasonEffectPack`] entry on `biome` matching `season` (case-insensitive,
/// also accepting `"Fall"` as an alias for [`Season::Autumn`]).
pub fn biome_season_effect(biome: &BiomeDefPack, season: Season) -> Option<&BiomeSeasonEffectPack> {
    let target = season_label(season);
    biome.seasonal_effects.iter().find(|e| {
        e.season.eq_ignore_ascii_case(target)
            || (season == Season::Autumn && e.season.eq_ignore_ascii_case("Fall"))
    })
}

/// Computes the effective air temperature in `°C` for `biome` under the given `season` and `weather`,
/// summing `biome.base_temperature_c`, the seasonal delta (or a default if unspecified), and the weather delta.
pub fn effective_temperature_c(biome: &BiomeDefPack, season: Season, weather: Weather) -> f32 {
    let season_delta = biome_season_effect(biome, season)
        .map(|e| e.temperature_delta_c)
        .unwrap_or_else(|| match season {
            Season::Spring => -1.0,
            Season::Summer => 6.0,
            Season::Autumn => -3.0,
            Season::Winter => -14.0,
        });
    let weather_delta = match weather {
        Weather::Clear => 0.0,
        Weather::Rain => -2.0,
        Weather::Thunderstorm => -3.5,
        Weather::TornadoWarning => -2.5,
        Weather::Hurricane => -3.0,
        Weather::Snow => -6.0,
        Weather::Blizzard => -11.0,
    };
    biome.base_temperature_c + season_delta + weather_delta
}

/// Returns `(allows_snow, accumulation_rate)` for `biome` given the current `season` and `weather`.
///
/// Seasonal definitions with `allows_snow_accumulation` take precedence; otherwise active
/// `Snow`/`Blizzard` weather deposits snow whenever [`effective_temperature_c`] is `<= 3.0 °C`.
pub fn biome_allows_snow(biome: &BiomeDefPack, season: Season, weather: Weather) -> (bool, f32) {
    let effect = biome_season_effect(biome, season);
    if let Some(eff) = effect {
        if eff.allows_snow_accumulation {
            return (true, eff.snow_accumulation_rate.max(0.1));
        }
    }
    if matches!(weather, Weather::Snow | Weather::Blizzard) {
        let temp_c = effective_temperature_c(biome, season, weather);
        if temp_c <= 3.0 {
            let rate = if matches!(weather, Weather::Blizzard) {
                1.15
            } else {
                0.75
            };
            return (true, rate);
        }
    }
    (false, 0.0)
}

/// Returns the crop growth rate multiplier for `biome` in `season`, clamped to at least `0.05`
/// (defaulting to `1.0` if no seasonal entry is present).
pub fn biome_crop_growth_multiplier(biome: &BiomeDefPack, season: Season) -> f32 {
    biome_season_effect(biome, season)
        .map(|e| e.crop_growth_multiplier.max(0.05))
        .unwrap_or(1.0)
}

/// Deterministic 2D integer lattice hash returning a uniform value in `[0.0, 1.0]`.
fn climate_hash_2d(seed: u64, ix: i32, iz: i32) -> f64 {
    let mut h = seed
        ^ ((ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((iz as i64 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    // Use the lower 24 bits for exact conversion into IEEE-754 f64.
    (h & 0x00FF_FFFF) as f64 / 16_777_215.0
}

/// Cubic Hermite smoothstep (`3t² - 2t³`) for C¹-continuous value noise interpolation.
fn climate_smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear 2D value noise in `[0.0, 1.0]` at continuous world-scaled coordinates `(x, z)`.
fn climate_noise_2d(seed: u64, x: f64, z: f64) -> f64 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = climate_smoothstep(x - (ix as f64));
    let fz = climate_smoothstep(z - (iz as f64));

    let v00 = climate_hash_2d(seed, ix, iz);
    let v10 = climate_hash_2d(seed, ix + 1, iz);
    let v01 = climate_hash_2d(seed, ix, iz + 1);
    let v11 = climate_hash_2d(seed, ix + 1, iz + 1);

    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fz
}

/// Samples macro-climate `(temperature_c, humidity)` at world column `(wx, wz)`.
///
/// Within `80 m` of the world origin `(0, 0)`, returns a fixed mild `(17.0 °C, 0.55)` so the
/// starter valley is always habitable; between `80 m` and `184 m` it smoothsteps into
/// domain-warped continental climate noise spanning `[-10.0, 38.0] °C` and `[0.05, 0.95]`.
pub fn sample_climate_at(world_seed: u64, wx: i32, wz: i32) -> (f32, f32) {
    let dist_sq = (wx as f64) * (wx as f64) + (wz as f64) * (wz as f64);
    let blend = ((dist_sq.sqrt() - 80.0) / 104.0).clamp(0.0, 1.0);
    if blend <= 0.0 {
        return (17.0, 0.55);
    }

    let fx = wx as f64;
    let fz = wz as f64;
    // Gentle low-frequency domain warp for natural, non-grid biome borders
    let warp_x =
        (climate_noise_2d(world_seed ^ 0x7A11_0001, fx * 0.0085, fz * 0.0085) - 0.5) * 28.0;
    let warp_z = (climate_noise_2d(
        world_seed ^ 0x7A11_0002,
        fx * 0.0085 + 17.3,
        fz * 0.0085 - 11.9,
    ) - 0.5)
        * 28.0;
    let sx = fx + warp_x;
    let sz = fz + warp_z;

    // Wide continental climate frequencies (~650-750m spans) for expansive, sweeping biomes
    let raw_t = climate_noise_2d(world_seed.wrapping_add(0x4B10), sx * 0.00145, sz * 0.00145);
    let raw_h = climate_noise_2d(world_seed.wrapping_add(0x91D3), sx * 0.00165, sz * 0.00165);

    // Contrast stretch so extreme climates (Desert, Tropical, Snowy) appear reliably
    let stretched_t = ((raw_t - 0.5) * 1.65 + 0.5).clamp(0.0, 1.0);
    let stretched_h = ((raw_h - 0.5) * 1.55 + 0.5).clamp(0.0, 1.0);

    let macro_temp_c = -10.0 + stretched_t * 48.0;
    let macro_humidity = 0.05 + stretched_h * 0.90;

    let smooth_blend = blend * blend * (3.0 - 2.0 * blend);
    let temp_c = 17.0 * (1.0 - smooth_blend) + macro_temp_c * smooth_blend;
    let humidity = 0.55 * (1.0 - smooth_blend) + macro_humidity * smooth_blend;
    (temp_c as f32, humidity as f32)
}

/// Primary FNV-1a-style hash mapping a biome ID string to `[0.0, 1.0]` for 4D variety matching.
fn biome_id_slot(id: &str) -> f32 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &byte in id.as_bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    (h & 0xFFFF) as f32 / 65535.0
}

/// Secondary orthogonal hash mapping a biome ID string to `[0.0, 1.0]` for the 2nd variety axis.
fn biome_id_slot_alt(id: &str) -> f32 {
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    for b in id.as_bytes() {
        h ^= (*b as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        h = h.rotate_left(7).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h ^= h >> 31;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 29;
    (h & 0xFFFF) as f32 / 65535.0
}

/// Deterministically selects the surface biome at world column `(wx, wz)` from `biomes`.
///
/// Within `76 m` of `(0, 0)`, guarantees a temperate starter biome (`aetherwork:temperate_meadow`
/// for [`crate::DEFAULT_WORLD_SEED`], or a seed-selected temperate biome for custom seeds).
/// Outside that radius, queries [`sample_climate_at`] plus two low-frequency variety noise fields
/// and performs an exact 4D nearest-neighbor lookup.
pub fn sample_biome_at(
    world_seed: u64,
    wx: i32,
    wz: i32,
    biomes: &[BiomeDefPack],
) -> &BiomeDefPack {
    let dist_sq = (wx as i64) * (wx as i64) + (wz as i64) * (wz as i64);
    if dist_sq < 76 * 76 {
        if world_seed == crate::DEFAULT_WORLD_SEED {
            if let Some(meadow) = biomes
                .iter()
                .find(|b| b.id == "aetherwork:temperate_meadow")
            {
                return meadow;
            }
        }
        let temperate_count = biomes
            .iter()
            .filter(|b| b.climate == BiomeClimate::Temperate)
            .count();
        if temperate_count > 0 {
            let pick = (climate_hash_2d(world_seed ^ 0xB10E_57A7, 0, 0) * (temperate_count as f64))
                as usize;
            let idx = pick.min(temperate_count - 1);
            if let Some(chosen) = biomes
                .iter()
                .filter(|b| b.climate == BiomeClimate::Temperate)
                .nth(idx)
            {
                return chosen;
            }
        }
        if let Some(temperate) = biomes
            .iter()
            .find(|b| b.id == "aetherwork:temperate_meadow" || b.climate == BiomeClimate::Temperate)
        {
            return temperate;
        }
    }

    let (target_temp_c, target_humidity) = sample_climate_at(world_seed, wx, wz);
    // Low-frequency (~1050-1135m) variety fields spread biomes that share similar climate bands.
    let variety1 = climate_noise_2d(
        world_seed.wrapping_add(0xBEEF_4242),
        (wx as f64) * 0.00095,
        (wz as f64) * 0.00095,
    ) as f32;
    let variety2 = climate_noise_2d(
        world_seed.wrapping_add(0xCAFE_9001),
        (wx as f64) * 0.00088 + 41.3,
        (wz as f64) * 0.00088 - 27.9,
    ) as f32;

    let builtin = builtin_biomes();
    if biomes.as_ptr() == builtin.as_ptr() && biomes.len() == builtin.len() {
        let best_idx =
            builtin_biome_table().find_best(target_temp_c, target_humidity, variety1, variety2);
        return &biomes[best_idx];
    }

    // Thread-local cached lookup table for data-driven pack biomes (eliminates per-call string hashing)
    thread_local! {
        static PACK_TABLE_CACHE: std::cell::RefCell<Option<(usize, usize, u64, BiomeLookupTable)>> =
            const { std::cell::RefCell::new(None) };
    }
    let ptr = biomes.as_ptr() as usize;
    let len = biomes.len();
    let tag = biomes
        .first()
        .map(|b| b.id.len() as u64 ^ (b.id.as_bytes().first().copied().unwrap_or(0) as u64))
        .unwrap_or(0)
        ^ biomes
            .last()
            .map(|b| (b.id.len() as u64).rotate_left(16))
            .unwrap_or(0);
    let best_idx = PACK_TABLE_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let needs_rebuild = match guard.as_ref() {
            Some((c_ptr, c_len, c_tag, _)) => *c_ptr != ptr || *c_len != len || *c_tag != tag,
            None => true,
        };
        if needs_rebuild {
            *guard = Some((ptr, len, tag, BiomeLookupTable::build(biomes)));
        }
        guard
            .as_ref()
            .unwrap()
            .3
            .find_best(target_temp_c, target_humidity, variety1, variety2)
    });
    &biomes[best_idx]
}

/// Smoothly blends `(elevation_bias, roughness)` across a `±28 m` neighborhood so terrain height
/// transitions gently between neighboring biomes without sudden cliffs at biome seams.
///
/// Uses a 9-tap kernel: center weight `2.0`, 4 cardinal taps at `±28 m` with weight `1.0`, and
/// 4 diagonal taps at `(±20 m, ±20 m)` with weight `0.7` (total weight `8.8`).
pub fn sample_blended_biome_terrain(
    world_seed: u64,
    wx: i32,
    wz: i32,
    center_biome: &BiomeDefPack,
    biomes: &[BiomeDefPack],
) -> (f64, f64) {
    let mut sum_elev = (center_biome.elevation_bias as f64) * 2.0;
    let mut sum_rough = (center_biome.roughness as f64) * 2.0;
    let mut total_w = 2.0_f64;
    for (dx, dz, w) in [
        (-28, 0, 1.0),
        (28, 0, 1.0),
        (0, -28, 1.0),
        (0, 28, 1.0),
        (-20, -20, 0.7),
        (20, -20, 0.7),
        (-20, 20, 0.7),
        (20, 20, 0.7),
    ] {
        let nb = sample_biome_at(world_seed, wx + dx, wz + dz, biomes);
        sum_elev += (nb.elevation_bias as f64) * w;
        sum_rough += (nb.roughness as f64) * w;
        total_w += w;
    }
    (sum_elev / total_w, sum_rough / total_w)
}

/// Searches outward from `(origin_x, origin_z)` in concentric square rings to find the closest
/// world coordinates `(wx, wz, distance)` belonging to `target_biome_id` (works for built-in and
/// modded biomes).
///
/// Returns `None` if `target_biome_id` is not present in `biomes` or is not encountered within
/// `max_radius.max(256)` blocks. Uses adaptive ring steps (`48 m` -> `96 m` -> `160 m`) as radius grows.
pub fn find_nearest_biome(
    world_seed: u64,
    origin_x: i32,
    origin_z: i32,
    target_biome_id: &str,
    biomes: &[BiomeDefPack],
    max_radius: i32,
) -> Option<(i32, i32, f32)> {
    if !biomes.iter().any(|b| b.id == target_biome_id) {
        return None;
    }
    if sample_biome_at(world_seed, origin_x, origin_z, biomes).id == target_biome_id {
        return Some((origin_x, origin_z, 0.0));
    }

    let max_r = max_radius.max(256);
    let mut best: Option<(i32, i32, f64)> = None;
    let mut r = 48_i32;
    while r <= max_r {
        let step = if r <= 1_600 {
            48
        } else if r <= 6_400 {
            96
        } else {
            160
        };
        let mut found_in_ring = false;
        let mut check = |wx: i32, wz: i32| {
            if sample_biome_at(world_seed, wx, wz, biomes).id == target_biome_id {
                let dx = (wx - origin_x) as f64;
                let dz = (wz - origin_z) as f64;
                let d2 = dx * dx + dz * dz;
                if best.map(|(_, _, b)| d2 < b).unwrap_or(true) {
                    best = Some((wx, wz, d2));
                }
                found_in_ring = true;
            }
        };

        let mut d = -r;
        while d <= r {
            check(origin_x + d, origin_z - r);
            check(origin_x + d, origin_z + r);
            d += step;
        }
        let mut d = -r + step;
        while d <= r - step {
            check(origin_x - r, origin_z + d);
            check(origin_x + r, origin_z + d);
            d += step;
        }
        if found_in_ring {
            if let Some((bx, bz, d2)) = best {
                return Some((bx, bz, d2.sqrt() as f32));
            }
        }
        r += step;
    }
    best.map(|(bx, bz, d2)| (bx, bz, d2.sqrt() as f32))
}

/// Helper to construct a [`BiomeSeasonEffectPack`] entry with owned strings.
fn season_pack(
    season: &str,
    temperature_delta_c: f32,
    allows_snow_accumulation: bool,
    snow_accumulation_rate: f32,
    crop_growth_multiplier: f32,
    foliage_mode: &str,
    weather_rain_multiplier: f32,
    weather_snow_multiplier: f32,
    weather_storm_multiplier: f32,
    seasonal_notes: &str,
) -> BiomeSeasonEffectPack {
    BiomeSeasonEffectPack {
        season: season.into(),
        temperature_delta_c,
        allows_snow_accumulation,
        snow_accumulation_rate,
        crop_growth_multiplier,
        foliage_mode: foliage_mode.into(),
        weather_rain_multiplier,
        weather_snow_multiplier,
        weather_storm_multiplier,
        seasonal_notes: seasonal_notes.into(),
    }
}

/// Default 4-season profile for temperate biomes with configurable winter snow accumulation.
fn four_seasons_temperate(winter_snow_rate: f32) -> Vec<BiomeSeasonEffectPack> {
    vec![
        season_pack(
            "Spring",
            -1.0,
            false,
            0.0,
            1.25,
            "Blossom",
            1.25,
            0.0,
            1.1,
            "Fresh turf and lively spring showers.",
        ),
        season_pack(
            "Summer",
            7.5,
            false,
            0.0,
            1.35,
            "Green",
            0.9,
            0.0,
            1.2,
            "Warm sun accelerates crop growth.",
        ),
        season_pack(
            "Autumn",
            -3.5,
            false,
            0.0,
            0.9,
            "AutumnWarm",
            1.1,
            0.2,
            1.0,
            "Gold and crimson canopy over amber grass.",
        ),
        season_pack(
            "Winter",
            -16.0,
            true,
            winter_snow_rate,
            0.35,
            "DormantFrost",
            0.15,
            1.6,
            0.8,
            "Snow blankets unshielded lowlands.",
        ),
    ]
}

/// Default 4-season profile for arid/desert biomes (hot summers, cool dry snow-free winters).
fn four_seasons_desert() -> Vec<BiomeSeasonEffectPack> {
    vec![
        season_pack(
            "Spring",
            -2.0,
            false,
            0.0,
            0.75,
            "AridDry",
            0.2,
            0.0,
            0.8,
            "Warm dry winds sweep arid basins.",
        ),
        season_pack(
            "Summer",
            8.5,
            false,
            0.0,
            0.5,
            "AridDry",
            0.05,
            0.0,
            1.15,
            "Blistering heatwaves across open flats.",
        ),
        season_pack(
            "Autumn",
            -4.0,
            false,
            0.0,
            0.8,
            "AridDry",
            0.25,
            0.0,
            0.9,
            "Mild arid days and clear starlit nights.",
        ),
        season_pack(
            "Winter",
            -13.0,
            false,
            0.0,
            0.95,
            "AridDry",
            0.3,
            0.0,
            0.6,
            "Coolest dry season; remains snow-free.",
        ),
    ]
}

/// Default 4-season profile for tropical biomes (evergreen year-round, monsoon summers).
fn four_seasons_tropical() -> Vec<BiomeSeasonEffectPack> {
    vec![
        season_pack(
            "Spring",
            0.5,
            false,
            0.0,
            1.4,
            "Evergreen",
            1.5,
            0.0,
            1.25,
            "Lush emerald foliage and warm rainfall.",
        ),
        season_pack(
            "Summer",
            3.0,
            false,
            0.0,
            1.45,
            "Evergreen",
            1.7,
            0.0,
            1.6,
            "Monsoon storms surge across the canopy.",
        ),
        season_pack(
            "Autumn",
            0.0,
            false,
            0.0,
            1.35,
            "Evergreen",
            1.45,
            0.0,
            1.35,
            "Remains warm and evergreen year-round.",
        ),
        season_pack(
            "Winter",
            -2.5,
            false,
            0.0,
            1.2,
            "Evergreen",
            1.1,
            0.0,
            0.9,
            "Balmy evergreen season with zero frost.",
        ),
    ]
}

/// Default 4-season profile for snowy/alpine biomes (snow accumulation in spring, autumn, winter).
fn four_seasons_snowy(winter_snow_rate: f32) -> Vec<BiomeSeasonEffectPack> {
    vec![
        season_pack(
            "Spring",
            1.0,
            true,
            0.65,
            0.55,
            "DormantFrost",
            0.35,
            1.5,
            1.0,
            "Highland snow flurries linger on ridges.",
        ),
        season_pack(
            "Summer",
            6.5,
            false,
            0.0,
            0.75,
            "Evergreen",
            0.7,
            0.4,
            0.8,
            "Cool highland summer reveals hardy conifers.",
        ),
        season_pack(
            "Autumn",
            -4.0,
            true,
            1.15,
            0.4,
            "DormantFrost",
            0.2,
            1.8,
            1.0,
            "Early snowdrifts accumulate ahead of winter.",
        ),
        season_pack(
            "Winter",
            -15.0,
            true,
            winter_snow_rate,
            0.15,
            "DormantFrost",
            0.0,
            2.4,
            1.4,
            "Deep polar freeze builds thick drifts.",
        ),
    ]
}

/// Default 4-season profile for coastal/maritime biomes (mild winters, stormier summers/autumns).
fn four_seasons_coastal() -> Vec<BiomeSeasonEffectPack> {
    vec![
        season_pack(
            "Spring",
            -0.5,
            false,
            0.0,
            1.15,
            "Blossom",
            1.35,
            0.0,
            1.25,
            "Sea mists nourish coastal reed beds.",
        ),
        season_pack(
            "Summer",
            5.5,
            false,
            0.0,
            1.25,
            "Green",
            1.2,
            0.0,
            1.5,
            "Warm sea air fuels coastal storms.",
        ),
        season_pack(
            "Autumn",
            -2.0,
            false,
            0.0,
            0.95,
            "AutumnWarm",
            1.4,
            0.1,
            1.3,
            "Bronze coastal bluffs buffeted by autumn gales.",
        ),
        season_pack(
            "Winter",
            -10.5,
            true,
            0.55,
            0.55,
            "DormantFrost",
            0.85,
            0.9,
            1.2,
            "Brisk coastal winter with light shore snow.",
        ),
    ]
}

/// Constructs the full 136-entry catalog of built-in overworld [`BiomeDefPack`] definitions.
///
/// Composed of 27 primary hand-authored biomes across all five climate families plus 105
/// compactly specified `extra_specs` biomes. Must stay synchronized with
/// `packs/aetherwork_base/dictionaries/biomes.json`.
pub fn default_biomes() -> Vec<BiomeDefPack> {
    let mut biomes = vec![
        // ---- Temperate (10) ----
        BiomeDefPack {
            id: "aetherwork:temperate_meadow".into(),
            name: "Temperate Meadow".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 17.0,
            humidity: 0.55,
            elevation_bias: 0.0,
            roughness: 1.0,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.56,
            turf_tint_rgb: [0.28, 0.59, 0.25],
            foliage_tint_rgb: [0.23, 0.53, 0.23],
            fog_tint_rgb: [0.68, 0.84, 1.0],
            seasonal_effects: four_seasons_temperate(1.0),
            native_kin: vec![
                "aetherwork:aegis_moth".into(),
                "aetherwork:volt_hare".into(),
                "aetherwork:mossling".into(),
                "aetherwork:zephyr_owl".into(),
                "aetherwork:winter_hare".into(),
            ],
            description: "Balanced four-season grasslands surrounding the pioneer outpost.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:cherry_blossom_grove".into(),
            name: "Cherry Blossom Grove".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 16.0,
            humidity: 0.62,
            elevation_bias: 0.8,
            roughness: 0.94,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.68,
            turf_tint_rgb: [0.32, 0.64, 0.28],
            foliage_tint_rgb: [0.95, 0.63, 0.78],
            fog_tint_rgb: [0.90, 0.84, 0.94],
            seasonal_effects: four_seasons_temperate(0.85),
            native_kin: vec![
                "aetherwork:aegis_moth".into(),
                "aetherwork:mossling".into(),
                "aetherwork:zephyr_owl".into(),
            ],
            description:
                "Serene flowering sakura groves shedding soft rose petals across spring meadows."
                    .into(),
        },
        BiomeDefPack {
            id: "aetherwork:lavender_fields".into(),
            name: "Lavender Fields".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 18.5,
            humidity: 0.48,
            elevation_bias: 0.2,
            roughness: 0.78,
            surface_block_id: 42,
            subsurface_block_id: 2,
            tree_density: 0.22,
            turf_tint_rgb: [0.58, 0.44, 0.78],
            foliage_tint_rgb: [0.34, 0.56, 0.30],
            fog_tint_rgb: [0.80, 0.78, 0.96],
            seasonal_effects: four_seasons_temperate(0.75),
            native_kin: vec![
                "aetherwork:aegis_moth".into(),
                "aetherwork:volt_hare".into(),
                "aetherwork:zephyr_owl".into(),
            ],
            description: "Fragrant purple rolling hills dotted with solitary flowering trees."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:maple_woods".into(),
            name: "Maple Woods".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 14.5,
            humidity: 0.60,
            elevation_bias: 1.4,
            roughness: 1.06,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.72,
            turf_tint_rgb: [0.34, 0.54, 0.24],
            foliage_tint_rgb: [0.86, 0.36, 0.14],
            fog_tint_rgb: [0.88, 0.80, 0.72],
            seasonal_effects: four_seasons_temperate(1.05),
            native_kin: vec![
                "aetherwork:mossling".into(),
                "aetherwork:cinderkit".into(),
                "aetherwork:zephyr_owl".into(),
            ],
            description: "Amber and scarlet broadleaf woodlands prized for warm hardwood timber."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:redwood_forest".into(),
            name: "Redwood Forest".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 13.5,
            humidity: 0.74,
            elevation_bias: 2.0,
            roughness: 1.15,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.80,
            turf_tint_rgb: [0.22, 0.48, 0.24],
            foliage_tint_rgb: [0.14, 0.40, 0.22],
            fog_tint_rgb: [0.64, 0.78, 0.74],
            seasonal_effects: four_seasons_temperate(0.9),
            native_kin: vec![
                "aetherwork:mossling".into(),
                "aetherwork:canopy_titan".into(),
                "aetherwork:zephyr_owl".into(),
                "aetherwork:squall_hawk".into(),
                "aetherwork:antler_beetle".into(),
            ],
            description: "Cathedral-tall ancient sequoias towering above misty fern floors.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:mystic_grove".into(),
            name: "Mystic Grove".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 15.5,
            humidity: 0.78,
            elevation_bias: 1.0,
            roughness: 1.02,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.74,
            turf_tint_rgb: [0.20, 0.62, 0.54],
            foliage_tint_rgb: [0.26, 0.70, 0.66],
            fog_tint_rgb: [0.66, 0.86, 0.94],
            seasonal_effects: four_seasons_temperate(0.8),
            native_kin: vec![
                "aetherwork:aegis_moth".into(),
                "aetherwork:mossling".into(),
                "aetherwork:rime_fox".into(),
            ],
            description: "Luminescent teal glades humming with wild ambient Aether currents."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:golden_prairie".into(),
            name: "Golden Prairie".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 20.0,
            humidity: 0.38,
            elevation_bias: -0.5,
            roughness: 0.65,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.14,
            turf_tint_rgb: [0.56, 0.62, 0.24],
            foliage_tint_rgb: [0.46, 0.56, 0.22],
            fog_tint_rgb: [0.84, 0.86, 0.72],
            seasonal_effects: four_seasons_temperate(0.75),
            native_kin: vec![
                "aetherwork:volt_hare".into(),
                "aetherwork:zephyr_owl".into(),
                "aetherwork:cinderkit".into(),
            ],
            description:
                "Sunlit wind-swept grasslands ideal for sweeping rail lines and wind farms.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:orchard_vale".into(),
            name: "Orchard Vale".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 18.0,
            humidity: 0.58,
            elevation_bias: 0.5,
            roughness: 0.85,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.60,
            turf_tint_rgb: [0.30, 0.62, 0.26],
            foliage_tint_rgb: [0.26, 0.58, 0.24],
            fog_tint_rgb: [0.74, 0.88, 0.96],
            seasonal_effects: four_seasons_temperate(0.85),
            native_kin: vec![
                "aetherwork:mossling".into(),
                "aetherwork:volt_hare".into(),
                "aetherwork:aegis_moth".into(),
            ],
            description:
                "Fertile sheltered vales dotted with fruitwood copses and sunny clearings.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:highland_moor".into(),
            name: "Highland Moor".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 10.5,
            humidity: 0.68,
            elevation_bias: 3.5,
            roughness: 1.24,
            surface_block_id: 41,
            subsurface_block_id: 2,
            tree_density: 0.20,
            turf_tint_rgb: [0.34, 0.42, 0.26],
            foliage_tint_rgb: [0.28, 0.40, 0.22],
            fog_tint_rgb: [0.68, 0.76, 0.84],
            seasonal_effects: four_seasons_temperate(1.2),
            native_kin: vec![
                "aetherwork:zephyr_owl".into(),
                "aetherwork:rime_fox".into(),
                "aetherwork:galefin".into(),
            ],
            description: "Windswept heather uplands and dark peat terraces veiled in mist.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:autumn_taiga".into(),
            name: "Autumn Taiga".into(),
            climate: BiomeClimate::Temperate,
            base_temperature_c: 9.5,
            humidity: 0.56,
            elevation_bias: 2.8,
            roughness: 1.18,
            surface_block_id: 3,
            subsurface_block_id: 1,
            tree_density: 0.68,
            turf_tint_rgb: [0.42, 0.46, 0.24],
            foliage_tint_rgb: [0.16, 0.40, 0.26],
            fog_tint_rgb: [0.74, 0.82, 0.88],
            seasonal_effects: four_seasons_temperate(1.25),
            native_kin: vec![
                "aetherwork:rime_fox".into(),
                "aetherwork:zephyr_owl".into(),
                "aetherwork:mossling".into(),
            ],
            description:
                "Brisk spruce foothills transitioning from temperate lowlands to alpine peaks."
                    .into(),
        },
        // ---- Desert / Arid (5) ----
        BiomeDefPack {
            id: "aetherwork:sunbaked_desert".into(),
            name: "Sunbaked Desert".into(),
            climate: BiomeClimate::Desert,
            base_temperature_c: 36.0,
            humidity: 0.12,
            elevation_bias: -1.5,
            roughness: 0.72,
            surface_block_id: 20,
            subsurface_block_id: 20,
            tree_density: 0.04,
            turf_tint_rgb: [0.87, 0.75, 0.46],
            foliage_tint_rgb: [0.58, 0.56, 0.28],
            fog_tint_rgb: [0.96, 0.84, 0.64],
            seasonal_effects: four_seasons_desert(),
            native_kin: vec![
                "aetherwork:dune_scorp".into(),
                "aetherwork:cinderkit".into(),
                "aetherwork:mirage_gazelle".into(),
                "aetherwork:ochre_wyvern".into(),
                "aetherwork:pyrelynx".into(),
            ],
            description: "Arid quartz-sand dunes studded with towering saguaro cacti.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:red_rock_mesa".into(),
            name: "Red Rock Mesa".into(),
            climate: BiomeClimate::Desert,
            base_temperature_c: 34.0,
            humidity: 0.14,
            elevation_bias: 4.5,
            roughness: 1.32,
            surface_block_id: 39,
            subsurface_block_id: 39,
            tree_density: 0.12,
            turf_tint_rgb: [0.76, 0.38, 0.22],
            foliage_tint_rgb: [0.46, 0.54, 0.24],
            fog_tint_rgb: [0.95, 0.76, 0.58],
            seasonal_effects: four_seasons_desert(),
            native_kin: vec![
                "aetherwork:dune_scorp".into(),
                "aetherwork:ochre_wyvern".into(),
                "aetherwork:canyon_cub".into(),
                "aetherwork:cairn_warden".into(),
            ],
            description: "Terraced iron-rich red canyons and sunlit badland plateaus.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:crimson_outback".into(),
            name: "Crimson Outback".into(),
            climate: BiomeClimate::Desert,
            base_temperature_c: 32.5,
            humidity: 0.22,
            elevation_bias: 0.8,
            roughness: 0.92,
            surface_block_id: 39,
            subsurface_block_id: 2,
            tree_density: 0.18,
            turf_tint_rgb: [0.74, 0.44, 0.24],
            foliage_tint_rgb: [0.44, 0.52, 0.24],
            fog_tint_rgb: [0.92, 0.78, 0.62],
            seasonal_effects: four_seasons_desert(),
            native_kin: vec![
                "aetherwork:cinderkit".into(),
                "aetherwork:volt_hare".into(),
                "aetherwork:dune_scorp".into(),
            ],
            description:
                "Warm terracotta scrubland speckled with hardy desert cacti and dry grass.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:oasis_desert".into(),
            name: "Oasis Basin".into(),
            climate: BiomeClimate::Desert,
            base_temperature_c: 31.0,
            humidity: 0.30,
            elevation_bias: -2.0,
            roughness: 0.68,
            surface_block_id: 20,
            subsurface_block_id: 20,
            tree_density: 0.24,
            turf_tint_rgb: [0.84, 0.74, 0.46],
            foliage_tint_rgb: [0.34, 0.62, 0.28],
            fog_tint_rgb: [0.92, 0.86, 0.70],
            seasonal_effects: four_seasons_desert(),
            native_kin: vec![
                "aetherwork:volt_hare".into(),
                "aetherwork:dune_scorp".into(),
                "aetherwork:tide_otter".into(),
            ],
            description: "Low dune basins sheltering cacti and desert springs.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:volcanic_crags".into(),
            name: "Volcanic Crags".into(),
            climate: BiomeClimate::Desert,
            base_temperature_c: 35.0,
            humidity: 0.18,
            elevation_bias: 5.0,
            roughness: 1.48,
            surface_block_id: 40,
            subsurface_block_id: 40,
            tree_density: 0.02,
            turf_tint_rgb: [0.22, 0.22, 0.26],
            foliage_tint_rgb: [0.42, 0.36, 0.26],
            fog_tint_rgb: [0.68, 0.56, 0.52],
            seasonal_effects: four_seasons_desert(),
            native_kin: vec![
                "aetherwork:magma_tortoise".into(),
                "aetherwork:caldera_golem".into(),
                "aetherwork:obsidian_scorp".into(),
                "aetherwork:pyro_serpent".into(),
                "aetherwork:basalt_bront".into(),
                "aetherwork:cinder_weaver".into(),
                "aetherwork:kiln_fiend".into(),
            ],
            description: "Jagged basalt calderas radiating dry geothermal warmth year-round."
                .into(),
        },
        // ---- Tropical (5) ----
        BiomeDefPack {
            id: "aetherwork:tropical_canopy".into(),
            name: "Tropical Canopy".into(),
            climate: BiomeClimate::Tropical,
            base_temperature_c: 29.0,
            humidity: 0.90,
            elevation_bias: 1.5,
            roughness: 1.18,
            surface_block_id: 21,
            subsurface_block_id: 2,
            tree_density: 0.88,
            turf_tint_rgb: [0.16, 0.66, 0.34],
            foliage_tint_rgb: [0.12, 0.56, 0.24],
            fog_tint_rgb: [0.58, 0.86, 0.82],
            seasonal_effects: four_seasons_tropical(),
            native_kin: vec![
                "aetherwork:canopy_dart".into(),
                "aetherwork:mossling".into(),
                "aetherwork:canopy_titan".into(),
                "aetherwork:emerald_wyvern".into(),
                "aetherwork:amber_spinner".into(),
            ],
            description: "Steamy evergreen rainforests rich in moisture and monsoon energy.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:bamboo_jungle".into(),
            name: "Bamboo Jungle".into(),
            climate: BiomeClimate::Tropical,
            base_temperature_c: 27.5,
            humidity: 0.86,
            elevation_bias: 1.2,
            roughness: 1.10,
            surface_block_id: 21,
            subsurface_block_id: 2,
            tree_density: 0.92,
            turf_tint_rgb: [0.22, 0.70, 0.30],
            foliage_tint_rgb: [0.34, 0.74, 0.24],
            fog_tint_rgb: [0.66, 0.88, 0.76],
            seasonal_effects: four_seasons_tropical(),
            native_kin: vec![
                "aetherwork:canopy_dart".into(),
                "aetherwork:mossling".into(),
            ],
            description: "Dense sky-reaching bamboo stalks rustling over lush emerald ridges."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:jade_bayou".into(),
            name: "Jade Bayou".into(),
            climate: BiomeClimate::Tropical,
            base_temperature_c: 25.5,
            humidity: 0.92,
            elevation_bias: -2.2,
            roughness: 0.65,
            surface_block_id: 41,
            subsurface_block_id: 41,
            tree_density: 0.64,
            turf_tint_rgb: [0.22, 0.34, 0.20],
            foliage_tint_rgb: [0.20, 0.48, 0.24],
            fog_tint_rgb: [0.58, 0.76, 0.68],
            seasonal_effects: four_seasons_tropical(),
            native_kin: vec![
                "aetherwork:tide_otter".into(),
                "aetherwork:swirl_toad".into(),
                "aetherwork:bayou_newt".into(),
                "aetherwork:lotus_terrapin".into(),
                "aetherwork:bog_ooze".into(),
            ],
            description: "Humid cypress wetlands draped in dark peat banks and warm river eddies."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:rainforest_vales".into(),
            name: "Rainforest Vales".into(),
            climate: BiomeClimate::Tropical,
            base_temperature_c: 28.0,
            humidity: 0.80,
            elevation_bias: 2.0,
            roughness: 1.25,
            surface_block_id: 21,
            subsurface_block_id: 2,
            tree_density: 0.82,
            turf_tint_rgb: [0.18, 0.64, 0.30],
            foliage_tint_rgb: [0.14, 0.54, 0.22],
            fog_tint_rgb: [0.62, 0.84, 0.80],
            seasonal_effects: four_seasons_tropical(),
            native_kin: vec![
                "aetherwork:canopy_dart".into(),
                "aetherwork:tide_otter".into(),
            ],
            description: "Steep emerald valleys carved by warm waterfalls and dense jungle groves."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:chaparral_savanna".into(),
            name: "Chaparral Savanna".into(),
            climate: BiomeClimate::Tropical,
            base_temperature_c: 26.5,
            humidity: 0.42,
            elevation_bias: 0.2,
            roughness: 0.80,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.28,
            turf_tint_rgb: [0.56, 0.60, 0.24],
            foliage_tint_rgb: [0.36, 0.54, 0.22],
            fog_tint_rgb: [0.84, 0.86, 0.72],
            seasonal_effects: four_seasons_tropical(),
            native_kin: vec![
                "aetherwork:volt_hare".into(),
                "aetherwork:cinderkit".into(),
                "aetherwork:canopy_dart".into(),
            ],
            description:
                "Warm acacia-like grasslands bridging dry deserts and rainforest canopies.".into(),
        },
        // ---- Snowy (4) ----
        BiomeDefPack {
            id: "aetherwork:alpine_tundra".into(),
            name: "Alpine Tundra".into(),
            climate: BiomeClimate::Snowy,
            base_temperature_c: -7.0,
            humidity: 0.50,
            elevation_bias: 5.5,
            roughness: 1.42,
            surface_block_id: 22,
            subsurface_block_id: 1,
            tree_density: 0.24,
            turf_tint_rgb: [0.64, 0.74, 0.80],
            foliage_tint_rgb: [0.22, 0.40, 0.34],
            fog_tint_rgb: [0.80, 0.88, 0.96],
            seasonal_effects: four_seasons_snowy(1.75),
            native_kin: vec![
                "aetherwork:rime_fox".into(),
                "aetherwork:hoarfrost_stag".into(),
                "aetherwork:frost_burrow".into(),
                "aetherwork:winter_hare".into(),
                "aetherwork:snow_weaver".into(),
            ],
            description: "High-altitude permafrost ridges where snow dominates most of the year."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:snowy_conifer_taiga".into(),
            name: "Snowy Conifer Taiga".into(),
            climate: BiomeClimate::Snowy,
            base_temperature_c: -5.5,
            humidity: 0.62,
            elevation_bias: 2.2,
            roughness: 1.16,
            surface_block_id: 22,
            subsurface_block_id: 1,
            tree_density: 0.72,
            turf_tint_rgb: [0.62, 0.72, 0.78],
            foliage_tint_rgb: [0.14, 0.34, 0.24],
            fog_tint_rgb: [0.78, 0.86, 0.94],
            seasonal_effects: four_seasons_snowy(1.65),
            native_kin: vec!["aetherwork:rime_fox".into(), "aetherwork:zephyr_owl".into()],
            description: "Dense frost-laden pine forests echoing across snowy northern hills."
                .into(),
        },
        BiomeDefPack {
            id: "aetherwork:boreal_pinewood".into(),
            name: "Boreal Pinewood".into(),
            climate: BiomeClimate::Snowy,
            base_temperature_c: -3.5,
            humidity: 0.58,
            elevation_bias: 1.5,
            roughness: 1.08,
            surface_block_id: 22,
            subsurface_block_id: 2,
            tree_density: 0.66,
            turf_tint_rgb: [0.58, 0.68, 0.74],
            foliage_tint_rgb: [0.16, 0.38, 0.26],
            fog_tint_rgb: [0.76, 0.86, 0.92],
            seasonal_effects: four_seasons_snowy(1.45),
            native_kin: vec![
                "aetherwork:rime_fox".into(),
                "aetherwork:aegis_moth".into(),
                "aetherwork:zephyr_owl".into(),
            ],
            description: "Cold northern spruce woods sheltering frost-adapted Kin.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:glacier_spires".into(),
            name: "Glacier Spires".into(),
            climate: BiomeClimate::Snowy,
            base_temperature_c: -10.0,
            humidity: 0.44,
            elevation_bias: 7.5,
            roughness: 1.55,
            surface_block_id: 19,
            subsurface_block_id: 1,
            tree_density: 0.08,
            turf_tint_rgb: [0.84, 0.91, 0.98],
            foliage_tint_rgb: [0.22, 0.42, 0.38],
            fog_tint_rgb: [0.84, 0.92, 1.0],
            seasonal_effects: four_seasons_snowy(2.0),
            native_kin: vec![
                "aetherwork:rime_fox".into(),
                "aetherwork:aurora_fox".into(),
                "aetherwork:permafrost_titan".into(),
                "aetherwork:icicle_tortoise".into(),
                "aetherwork:boreal_seraph".into(),
            ],
            description: "Towering deep-snow peaks swept by polar winds and aurora skies.".into(),
        },
        // ---- Coastal (3) ----
        BiomeDefPack {
            id: "aetherwork:storm_coast".into(),
            name: "Storm Coast".into(),
            climate: BiomeClimate::Coastal,
            base_temperature_c: 14.0,
            humidity: 0.78,
            elevation_bias: -2.5,
            roughness: 0.85,
            surface_block_id: 3,
            subsurface_block_id: 2,
            tree_density: 0.36,
            turf_tint_rgb: [0.24, 0.56, 0.36],
            foliage_tint_rgb: [0.20, 0.50, 0.32],
            fog_tint_rgb: [0.60, 0.78, 0.90],
            seasonal_effects: four_seasons_coastal(),
            native_kin: vec![
                "aetherwork:tide_otter".into(),
                "aetherwork:galefin".into(),
                "aetherwork:kelp_turtle".into(),
                "aetherwork:shingle_crab".into(),
                "aetherwork:zephyr_owl".into(),
            ],
            description: "Wind-carved maritime headlands linking meadows to storm seas.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:amber_dunes_coast".into(),
            name: "Amber Dunes Coast".into(),
            climate: BiomeClimate::Coastal,
            base_temperature_c: 20.5,
            humidity: 0.66,
            elevation_bias: -2.8,
            roughness: 0.72,
            surface_block_id: 20,
            subsurface_block_id: 20,
            tree_density: 0.14,
            turf_tint_rgb: [0.85, 0.74, 0.48],
            foliage_tint_rgb: [0.34, 0.60, 0.30],
            fog_tint_rgb: [0.76, 0.88, 0.96],
            seasonal_effects: four_seasons_coastal(),
            native_kin: vec!["aetherwork:tide_otter".into(), "aetherwork:galefin".into()],
            description: "Golden sandy barrier beaches washed by warm coastal tides.".into(),
        },
        BiomeDefPack {
            id: "aetherwork:peat_estuary".into(),
            name: "Peat Estuary".into(),
            climate: BiomeClimate::Coastal,
            base_temperature_c: 13.0,
            humidity: 0.86,
            elevation_bias: -2.8,
            roughness: 0.68,
            surface_block_id: 41,
            subsurface_block_id: 41,
            tree_density: 0.30,
            turf_tint_rgb: [0.26, 0.32, 0.22],
            foliage_tint_rgb: [0.22, 0.44, 0.28],
            fog_tint_rgb: [0.64, 0.78, 0.82],
            seasonal_effects: four_seasons_coastal(),
            native_kin: vec!["aetherwork:tide_otter".into(), "aetherwork:mossling".into()],
            description: "Tidal mudflats and brackish river deltas rich in peat and clay.".into(),
        },
    ];

    // 105 additional diverse overworld biomes across all 5 climate families -> 132 base biomes (4 Precursor biomes follow for 136 total overworld biomes).
    #[allow(clippy::type_complexity)]
    let extra_specs: &[(
        &str,
        &str,
        BiomeClimate,
        f32,
        f32,
        f32,
        f32,
        u16,
        u16,
        f32,
        [f32; 3],
        [f32; 3],
        [f32; 3],
        &str,
    )] = &[
        // --- TEMPERATE (26) ---
        ("aetherwork:clover_downs", "Clover Downs", BiomeClimate::Temperate, 16.0, 0.54, 1.0, 0.85, 3, 2, 0.16, [0.34, 0.72, 0.30], [0.28, 0.66, 0.26], [0.68, 0.84, 0.96], "Gentle clover-carpeted rolling downs with soft breezes."),
        ("aetherwork:silver_birch_grove", "Silver Birch Grove", BiomeClimate::Temperate, 13.5, 0.60, 1.5, 0.95, 3, 2, 0.58, [0.42, 0.74, 0.34], [0.54, 0.78, 0.36], [0.72, 0.86, 0.96], "Bright pale-barked birch woods shimmering in dappled sun."),
        ("aetherwork:amber_orchard", "Amber Orchard", BiomeClimate::Temperate, 17.5, 0.56, 1.2, 0.88, 3, 2, 0.44, [0.56, 0.68, 0.28], [0.78, 0.56, 0.22], [0.80, 0.84, 0.90], "Sun-warmed orchard hills bursting with golden fruit trees."),
        ("aetherwork:whispering_heather", "Whispering Heather", BiomeClimate::Temperate, 11.5, 0.66, 2.2, 1.05, 42, 2, 0.14, [0.54, 0.44, 0.66], [0.42, 0.50, 0.44], [0.68, 0.72, 0.86], "Purple heather moors swept by cool highland winds."),
        ("aetherwork:sunlit_steppe", "Sunlit Steppe", BiomeClimate::Temperate, 19.5, 0.34, 0.8, 0.80, 3, 2, 0.08, [0.66, 0.68, 0.32], [0.52, 0.60, 0.28], [0.78, 0.86, 0.92], "Expansive dry-grass steppe stretching toward the horizon."),
        ("aetherwork:copper_beech_woods", "Copper Beech Woods", BiomeClimate::Temperate, 14.0, 0.64, 2.0, 1.02, 3, 2, 0.66, [0.46, 0.58, 0.26], [0.72, 0.36, 0.20], [0.74, 0.78, 0.88], "Tall beech groves glowing with burnished copper canopies."),
        ("aetherwork:fern_hollow", "Fern Hollow", BiomeClimate::Temperate, 15.0, 0.78, -0.5, 0.92, 3, 2, 0.52, [0.24, 0.64, 0.30], [0.20, 0.58, 0.28], [0.60, 0.78, 0.84], "Shaded fern-choked hollows fed by cool woodland springs."),
        ("aetherwork:mossy_moorland", "Mossy Moorland", BiomeClimate::Temperate, 10.5, 0.76, 1.8, 1.08, 41, 2, 0.12, [0.36, 0.54, 0.32], [0.32, 0.48, 0.30], [0.62, 0.70, 0.78], "Soggy mossy moorlands dotted with weathered slate outcrops."),
        ("aetherwork:willow_fen", "Willow Fen", BiomeClimate::Temperate, 16.5, 0.86, -1.2, 0.78, 41, 2, 0.42, [0.32, 0.58, 0.34], [0.36, 0.64, 0.38], [0.64, 0.78, 0.82], "Quiet wetlands draped in weeping willow boughs."),
        ("aetherwork:briar_thicket", "Briar Thicket", BiomeClimate::Temperate, 14.5, 0.58, 1.4, 1.12, 3, 2, 0.62, [0.30, 0.50, 0.26], [0.26, 0.44, 0.24], [0.60, 0.72, 0.80], "Tangled thorny woodlands hiding rare berries and Kin."),
        ("aetherwork:chalk_bluffs", "Chalk Bluffs", BiomeClimate::Temperate, 15.5, 0.46, 3.2, 1.15, 3, 1, 0.18, [0.46, 0.70, 0.36], [0.38, 0.64, 0.32], [0.76, 0.86, 0.96], "Bright grassy ridges perched above pale limestone ledges."),
        ("aetherwork:marigold_prairie", "Marigold Prairie", BiomeClimate::Temperate, 20.5, 0.38, 0.4, 0.74, 3, 2, 0.06, [0.76, 0.68, 0.30], [0.62, 0.58, 0.26], [0.82, 0.86, 0.90], "Marigold-strewn prairies rippling under wide open skies."),
        ("aetherwork:emerald_glade", "Emerald Glade", BiomeClimate::Temperate, 16.8, 0.68, 0.6, 0.82, 3, 2, 0.48, [0.22, 0.76, 0.34], [0.18, 0.70, 0.32], [0.66, 0.86, 0.92], "Lush emerald clearings alive with wildflowers and butterflies."),
        ("aetherwork:misty_cedar_vale", "Misty Cedar Vale", BiomeClimate::Temperate, 11.8, 0.74, 2.4, 1.10, 3, 2, 0.70, [0.24, 0.54, 0.36], [0.18, 0.48, 0.34], [0.64, 0.76, 0.86], "Fragrant cedar valleys wrapped in silver morning mist."),
        ("aetherwork:poppy_terrace", "Poppy Terrace", BiomeClimate::Temperate, 18.0, 0.50, 1.6, 0.90, 3, 2, 0.14, [0.44, 0.70, 0.30], [0.84, 0.32, 0.28], [0.76, 0.84, 0.94], "Stepped meadow terraces ablaze with scarlet wildflowers."),
        ("aetherwork:cypress_marsh", "Cypress Marsh", BiomeClimate::Temperate, 19.0, 0.90, -1.5, 0.80, 41, 2, 0.54, [0.28, 0.52, 0.32], [0.26, 0.48, 0.30], [0.58, 0.72, 0.74], "Still peat waters studded with buttressed cypress trunks."),
        ("aetherwork:aspen_ridge", "Aspen Ridge", BiomeClimate::Temperate, 12.2, 0.52, 3.0, 1.14, 3, 2, 0.56, [0.50, 0.68, 0.30], [0.88, 0.76, 0.24], [0.74, 0.84, 0.94], "Quaking golden-leaved aspen groves crowning windy ridges."),
        ("aetherwork:saffron_pasture", "Saffron Pasture", BiomeClimate::Temperate, 17.2, 0.48, 0.7, 0.78, 3, 2, 0.10, [0.72, 0.66, 0.32], [0.66, 0.58, 0.26], [0.80, 0.86, 0.92], "Warm saffron-tinted pastures ideal for homesteading."),
        ("aetherwork:limestone_karst", "Limestone Karst", BiomeClimate::Temperate, 16.0, 0.62, 3.6, 1.24, 3, 1, 0.36, [0.34, 0.66, 0.34], [0.26, 0.58, 0.30], [0.70, 0.82, 0.92], "Dramatic mossy limestone towers rising from green valleys."),
        ("aetherwork:aether_blossom_meadow", "Aether Blossom Meadow", BiomeClimate::Temperate, 15.8, 0.64, 1.0, 0.86, 42, 2, 0.32, [0.46, 0.62, 0.82], [0.62, 0.74, 0.96], [0.72, 0.84, 0.98], "Radiant blue-violet meadows humming with ambient Aether."),
        ("aetherwork:eldertree_canopy", "Eldertree Canopy", BiomeClimate::Temperate, 14.2, 0.72, 2.0, 1.04, 3, 2, 0.82, [0.22, 0.56, 0.28], [0.18, 0.50, 0.24], [0.58, 0.74, 0.82], "Ancient cathedral-like hardwood forests with towering crowns."),
        ("aetherwork:shale_highlands", "Shale Highlands", BiomeClimate::Temperate, 9.8, 0.54, 4.0, 1.28, 1, 1, 0.16, [0.42, 0.52, 0.36], [0.34, 0.46, 0.32], [0.64, 0.72, 0.82], "Rugged slate-and-shale uplands overlooking deep valleys."),
        ("aetherwork:peat_boglands", "Peat Boglands", BiomeClimate::Temperate, 11.2, 0.88, -1.0, 0.84, 41, 2, 0.20, [0.34, 0.46, 0.28], [0.30, 0.42, 0.26], [0.56, 0.66, 0.70], "Dark earthy peat bogs rich in ancient organic deposits."),
        ("aetherwork:clover_riverlands", "Clover Riverlands", BiomeClimate::Temperate, 16.4, 0.70, -0.4, 0.76, 3, 2, 0.30, [0.30, 0.74, 0.34], [0.26, 0.68, 0.30], [0.68, 0.86, 0.94], "Fertile braided river plains framed by lush green banks."),
        ("aetherwork:cobalt_lavender_hills", "Cobalt Lavender Hills", BiomeClimate::Temperate, 15.2, 0.56, 2.4, 1.02, 42, 2, 0.24, [0.40, 0.46, 0.78], [0.54, 0.46, 0.86], [0.70, 0.76, 0.94], "Deep indigo lavender hills scented with crisp mountain air."),
        ("aetherwork:fungal_mycelium_grove", "Fungal Mycelium Grove", BiomeClimate::Temperate, 13.8, 0.84, 0.8, 0.96, 96, 2, 0.34, [0.56, 0.48, 0.66], [0.68, 0.44, 0.72], [0.66, 0.64, 0.82], "Soft violet mycelium turf dotted with glowing surface caps."),
        // --- DESERT / ARID / VOLCANIC (22) ---
        ("aetherwork:ochre_badlands", "Ochre Badlands", BiomeClimate::Desert, 33.0, 0.14, 2.8, 1.24, 39, 102, 0.04, [0.78, 0.52, 0.28], [0.64, 0.48, 0.26], [0.88, 0.74, 0.58], "Sun-scorched ochre ridges eroded into dramatic hoodoos."),
        ("aetherwork:salt_pan_flats", "Salt Pan Flats", BiomeClimate::Desert, 36.0, 0.06, -0.6, 0.45, 99, 20, 0.01, [0.90, 0.90, 0.88], [0.78, 0.78, 0.74], [0.92, 0.92, 0.90], "Blindingly bright crystalline salt flats shimmering with heat."),
        ("aetherwork:canyon_arches", "Canyon Arches", BiomeClimate::Desert, 31.5, 0.16, 3.8, 1.32, 102, 39, 0.05, [0.82, 0.48, 0.30], [0.58, 0.52, 0.28], [0.88, 0.72, 0.56], "Carved sandstone canyons and towering terracotta natural bridges."),
        ("aetherwork:obsidian_wastes", "Obsidian Wastes", BiomeClimate::Desert, 38.0, 0.10, 2.6, 1.26, 40, 1, 0.02, [0.24, 0.20, 0.28], [0.42, 0.22, 0.28], [0.46, 0.40, 0.48], "Jagged volcanic basalt and dark glass flows beneath ember haze."),
        ("aetherwork:sulfur_caldera", "Sulfur Caldera", BiomeClimate::Desert, 39.5, 0.12, 3.2, 1.30, 103, 40, 0.02, [0.84, 0.78, 0.26], [0.66, 0.58, 0.24], [0.82, 0.78, 0.52], "Steaming geothermal basins crusted in bright yellow sulfur."),
        ("aetherwork:cinder_dunes", "Cinder Dunes", BiomeClimate::Desert, 35.0, 0.11, 1.8, 1.06, 40, 39, 0.02, [0.36, 0.30, 0.28], [0.58, 0.34, 0.24], [0.62, 0.52, 0.48], "Sweeping charcoal-ash dunes blown down from volcanic cones."),
        ("aetherwork:amber_glass_desert", "Amber Glass Desert", BiomeClimate::Desert, 37.0, 0.08, 1.0, 0.92, 20, 102, 0.03, [0.92, 0.70, 0.28], [0.76, 0.56, 0.24], [0.92, 0.80, 0.58], "Golden dunes peppered with lightning-fused amber shards."),
        ("aetherwork:sagebrush_basin", "Sagebrush Basin", BiomeClimate::Desert, 26.5, 0.24, 0.8, 0.88, 20, 2, 0.10, [0.56, 0.62, 0.44], [0.46, 0.56, 0.40], [0.82, 0.84, 0.78], "Semi-arid high desert scented with silvery desert sage."),
        ("aetherwork:terracotta_mesas", "Terracotta Mesas", BiomeClimate::Desert, 32.0, 0.15, 4.2, 1.28, 39, 102, 0.04, [0.78, 0.42, 0.26], [0.54, 0.48, 0.26], [0.88, 0.70, 0.54], "Flat-topped crimson mesas layered with ancient sediment."),
        ("aetherwork:oasis_palms", "Oasis Palms", BiomeClimate::Desert, 30.0, 0.42, -0.8, 0.72, 20, 2, 0.36, [0.36, 0.74, 0.34], [0.28, 0.68, 0.28], [0.84, 0.88, 0.78], "Verdant spring-fed desert oases ringed by date palms."),
        ("aetherwork:quartz_sand_flats", "Quartz Sand Flats", BiomeClimate::Desert, 34.0, 0.09, 0.4, 0.68, 20, 102, 0.02, [0.94, 0.90, 0.80], [0.72, 0.68, 0.52], [0.92, 0.90, 0.84], "Pale ivory quartz sands that glow silver under moonlight."),
        ("aetherwork:petrified_scrub", "Petrified Scrub", BiomeClimate::Desert, 29.0, 0.18, 1.6, 1.02, 39, 1, 0.08, [0.64, 0.54, 0.36], [0.50, 0.48, 0.32], [0.84, 0.78, 0.66], "Dry scrublands strewn with mineralized ancient tree trunks."),
        ("aetherwork:scoria_fields", "Scoria Fields", BiomeClimate::Desert, 36.5, 0.13, 2.2, 1.18, 40, 40, 0.03, [0.46, 0.28, 0.24], [0.52, 0.32, 0.24], [0.64, 0.50, 0.46], "Rust-red volcanic gravel fields rich in iron and copper."),
        ("aetherwork:redrock_gorge", "Redrock Gorge", BiomeClimate::Desert, 32.5, 0.17, 3.4, 1.34, 39, 102, 0.05, [0.80, 0.38, 0.24], [0.56, 0.46, 0.26], [0.88, 0.68, 0.54], "Steep iron-rich redstone ravines carved by flash floods."),
        ("aetherwork:gypsum_dunes", "Gypsum Dunes", BiomeClimate::Desert, 33.5, 0.10, 1.2, 0.84, 99, 20, 0.02, [0.92, 0.88, 0.84], [0.70, 0.66, 0.56], [0.92, 0.90, 0.88], "Soft snow-white gypsum dunes under a scorching sky."),
        ("aetherwork:sunbaked_savanna", "Sunbaked Savanna", BiomeClimate::Desert, 28.5, 0.28, 0.8, 0.82, 20, 2, 0.18, [0.74, 0.62, 0.28], [0.52, 0.56, 0.24], [0.86, 0.84, 0.72], "Golden dry-grass savannas dotted with wide flat-top acacias."),
        ("aetherwork:basalt_columns", "Basalt Columns", BiomeClimate::Desert, 34.5, 0.16, 3.6, 1.30, 40, 1, 0.04, [0.30, 0.32, 0.36], [0.40, 0.44, 0.38], [0.58, 0.58, 0.64], "Hexagonal volcanic basalt terraces stepping down to ash plains."),
        ("aetherwork:dusty_outback", "Dusty Outback", BiomeClimate::Desert, 31.0, 0.20, 1.0, 0.90, 39, 2, 0.10, [0.74, 0.48, 0.28], [0.46, 0.54, 0.30], [0.86, 0.76, 0.62], "Rust-red plains of hardy eucalyptus scrub and red earth."),
        ("aetherwork:vermilion_buttes", "Vermilion Buttes", BiomeClimate::Desert, 33.0, 0.14, 4.0, 1.26, 39, 102, 0.03, [0.86, 0.36, 0.24], [0.60, 0.44, 0.24], [0.90, 0.68, 0.54], "Tall vermilion sandstone spires glowing at sunset."),
        ("aetherwork:fumarole_steppe", "Fumarole Steppe", BiomeClimate::Desert, 35.5, 0.19, 2.0, 1.12, 103, 40, 0.04, [0.68, 0.64, 0.32], [0.54, 0.52, 0.28], [0.76, 0.74, 0.60], "Mineral-stained geothermal steppe venting warm steam."),
        ("aetherwork:thorny_chaparral", "Thorny Chaparral", BiomeClimate::Desert, 27.0, 0.26, 1.8, 1.04, 20, 2, 0.22, [0.54, 0.58, 0.32], [0.44, 0.52, 0.28], [0.82, 0.82, 0.74], "Sun-drenched dry hillsides tangled with aromatic scrub."),
        ("aetherwork:mirage_alkali_flats", "Mirage Alkali Flats", BiomeClimate::Desert, 37.5, 0.07, -0.4, 0.52, 99, 102, 0.01, [0.88, 0.86, 0.78], [0.74, 0.70, 0.58], [0.92, 0.88, 0.80], "Cracked mineral basins where horizon mirages dance."),
        // --- TROPICAL / JUNGLE / HUMID (20) ---
        ("aetherwork:jade_rainforest", "Jade Rainforest", BiomeClimate::Tropical, 28.0, 0.92, 1.4, 1.06, 21, 2, 0.86, [0.14, 0.74, 0.34], [0.12, 0.68, 0.30], [0.62, 0.86, 0.84], "Multi-layered jade rainforests alive with bird-song."),
        ("aetherwork:orchid_cloud_forest", "Orchid Cloud Forest", BiomeClimate::Tropical, 23.5, 0.94, 3.2, 1.18, 21, 2, 0.76, [0.22, 0.74, 0.44], [0.72, 0.46, 0.78], [0.70, 0.86, 0.92], "High-altitude tropical woods draped in orchids and clouds."),
        ("aetherwork:monsoon_floodplains", "Monsoon Floodplains", BiomeClimate::Tropical, 29.0, 0.96, -1.0, 0.72, 41, 2, 0.48, [0.20, 0.68, 0.32], [0.18, 0.62, 0.28], [0.62, 0.80, 0.80], "Rich tropical river flats nourished by seasonal monsoons."),
        ("aetherwork:emerald_bamboo_hills", "Emerald Bamboo Hills", BiomeClimate::Tropical, 25.5, 0.84, 2.4, 1.12, 21, 2, 0.78, [0.28, 0.78, 0.32], [0.36, 0.82, 0.34], [0.66, 0.88, 0.84], "Steep emerald hills carpeted in towering bamboo culms."),
        ("aetherwork:hibiscus_valleys", "Hibiscus Valleys", BiomeClimate::Tropical, 27.5, 0.82, 0.8, 0.88, 21, 2, 0.54, [0.22, 0.76, 0.34], [0.92, 0.34, 0.46], [0.72, 0.88, 0.86], "Warm valleys bursting with scarlet and coral hibiscus blooms."),
        ("aetherwork:mangrove_labyrinth", "Mangrove Labyrinth", BiomeClimate::Tropical, 28.5, 0.95, -1.4, 0.76, 41, 2, 0.64, [0.22, 0.58, 0.30], [0.18, 0.54, 0.28], [0.60, 0.76, 0.78], "Winding brackish channels shaded by stilted mangrove roots."),
        ("aetherwork:volcanic_jungle_slopes", "Volcanic Jungle Slopes", BiomeClimate::Tropical, 27.0, 0.86, 3.6, 1.24, 21, 40, 0.70, [0.18, 0.66, 0.30], [0.22, 0.62, 0.28], [0.64, 0.80, 0.80], "Lush jungle foliage clinging to fertile black basalt ridges."),
        ("aetherwork:teak_highlands", "Teak Highlands", BiomeClimate::Tropical, 26.0, 0.76, 2.6, 1.08, 21, 2, 0.66, [0.28, 0.68, 0.28], [0.24, 0.62, 0.24], [0.68, 0.84, 0.82], "Broad-leafed teak forests overlooking tropical valleys."),
        ("aetherwork:lumina_spore_jungle", "Lumina Spore Jungle", BiomeClimate::Tropical, 25.0, 0.90, 1.0, 1.00, 96, 2, 0.68, [0.26, 0.76, 0.68], [0.34, 0.88, 0.78], [0.58, 0.86, 0.90], "Bioluminescent spore groves glowing teal beneath dense fronds."),
        ("aetherwork:banyan_tangle", "Banyan Tangle", BiomeClimate::Tropical, 28.5, 0.88, 1.0, 0.98, 21, 2, 0.82, [0.18, 0.68, 0.30], [0.16, 0.62, 0.26], [0.62, 0.82, 0.80], "Colossal spreading banyan trees with hanging aerial roots."),
        ("aetherwork:fern_canopy_basin", "Fern Canopy Basin", BiomeClimate::Tropical, 26.5, 0.90, -0.4, 0.90, 21, 2, 0.62, [0.20, 0.76, 0.36], [0.22, 0.72, 0.34], [0.64, 0.86, 0.84], "Primeval basins filled with giant tree ferns and mist."),
        ("aetherwork:cacao_foothills", "Cacao Foothills", BiomeClimate::Tropical, 27.0, 0.80, 1.8, 0.96, 21, 2, 0.60, [0.26, 0.70, 0.30], [0.34, 0.64, 0.26], [0.68, 0.86, 0.84], "Warm humid foothills rich with wild cacao and spice trees."),
        ("aetherwork:steaming_geyser_jungle", "Steaming Geyser Jungle", BiomeClimate::Tropical, 30.5, 0.88, 1.6, 1.10, 21, 40, 0.56, [0.24, 0.72, 0.38], [0.30, 0.68, 0.36], [0.74, 0.86, 0.86], "Hot-spring jungle terraces veiled in rising geothermal vapor."),
        ("aetherwork:liana_ravines", "Liana Ravines", BiomeClimate::Tropical, 27.5, 0.88, 2.8, 1.26, 21, 1, 0.72, [0.16, 0.70, 0.32], [0.14, 0.64, 0.28], [0.60, 0.82, 0.82], "Deep emerald gorges bridged by curtains of hanging vines."),
        ("aetherwork:papaya_savanna", "Papaya Savanna", BiomeClimate::Tropical, 29.5, 0.66, 0.6, 0.82, 21, 2, 0.30, [0.44, 0.74, 0.28], [0.48, 0.72, 0.26], [0.78, 0.88, 0.82], "Sun-bright tropical grasslands dotted with fruit groves."),
        ("aetherwork:jade_waterfall_terraces", "Jade Waterfall Terraces", BiomeClimate::Tropical, 26.0, 0.92, 3.0, 1.16, 21, 1, 0.58, [0.16, 0.78, 0.42], [0.18, 0.74, 0.40], [0.64, 0.88, 0.90], "Tiered turquoise cascades tumbling through mossy jungle rock."),
        ("aetherwork:amber_resin_rainforest", "Amber Resin Rainforest", BiomeClimate::Tropical, 27.8, 0.84, 1.6, 1.02, 21, 2, 0.74, [0.34, 0.70, 0.26], [0.68, 0.58, 0.22], [0.74, 0.84, 0.78], "Ancient resinous rainforests dripping with golden sap."),
        ("aetherwork:coral_jungle_atoll", "Coral Jungle Atoll", BiomeClimate::Tropical, 28.8, 0.86, -0.6, 0.80, 20, 2, 0.44, [0.24, 0.78, 0.42], [0.22, 0.74, 0.36], [0.68, 0.90, 0.92], "Sandy tropical islands crowned with dense palm jungles."),
        ("aetherwork:mist_palm_estuary", "Mist Palm Estuary", BiomeClimate::Tropical, 28.0, 0.90, -1.0, 0.74, 21, 20, 0.46, [0.26, 0.72, 0.38], [0.24, 0.68, 0.34], [0.68, 0.86, 0.88], "Warm coastal river mouths lined with swaying palms."),
        ("aetherwork:crimson_canopy_tropics", "Crimson Canopy Tropics", BiomeClimate::Tropical, 26.8, 0.86, 2.0, 1.04, 21, 2, 0.76, [0.30, 0.68, 0.28], [0.84, 0.28, 0.30], [0.76, 0.82, 0.84], "Exotic rainforests crowned with brilliant crimson blossoms."),
        // --- SNOWY / BOREAL / ALPINE (19) ---
        ("aetherwork:rime_spruce_taiga", "Rime Spruce Taiga", BiomeClimate::Snowy, -4.5, 0.64, 1.6, 1.02, 22, 2, 0.66, [0.28, 0.48, 0.42], [0.22, 0.44, 0.38], [0.76, 0.84, 0.92], "Frost-coated spruce forests hushed beneath deep winter snow."),
        ("aetherwork:glacier_moraine", "Glacier Moraine", BiomeClimate::Snowy, -9.0, 0.54, 3.2, 1.24, 22, 1, 0.08, [0.68, 0.76, 0.82], [0.52, 0.62, 0.70], [0.80, 0.88, 0.96], "Rocky glacial gravel ridges carved by receding ice sheets."),
        ("aetherwork:frost_lichen_tundra", "Frost Lichen Tundra", BiomeClimate::Snowy, -6.5, 0.48, 0.8, 0.86, 22, 2, 0.06, [0.54, 0.64, 0.56], [0.46, 0.58, 0.50], [0.78, 0.86, 0.94], "Open sub-arctic plains patterned with hardy pale lichen."),
        ("aetherwork:frozen_larch_woods", "Frozen Larch Woods", BiomeClimate::Snowy, -3.5, 0.58, 1.8, 0.98, 22, 2, 0.54, [0.46, 0.56, 0.40], [0.76, 0.66, 0.30], [0.78, 0.84, 0.92], "Northern larch woods turning golden before the deep freeze."),
        ("aetherwork:blue_ice_shelf", "Blue Ice Shelf", BiomeClimate::Snowy, -13.0, 0.60, 0.6, 0.78, 75, 75, 0.01, [0.62, 0.84, 0.96], [0.56, 0.80, 0.94], [0.80, 0.90, 0.98], "Translucent sapphire ice sheets gleaming in polar sunlight."),
        ("aetherwork:snowy_birch_slopes", "Snowy Birch Slopes", BiomeClimate::Snowy, -2.5, 0.62, 2.2, 1.04, 22, 2, 0.48, [0.44, 0.60, 0.48], [0.58, 0.70, 0.54], [0.78, 0.86, 0.94], "White-barked birch groves standing bright against snowy hills."),
        ("aetherwork:alpine_scree_crags", "Alpine Scree Crags", BiomeClimate::Snowy, -8.0, 0.52, 4.6, 1.38, 1, 1, 0.05, [0.58, 0.62, 0.68], [0.42, 0.50, 0.52], [0.78, 0.84, 0.94], "High-altitude slate peaks dusted with eternal snowdrifts."),
        ("aetherwork:aurora_snowfields", "Aurora Snowfields", BiomeClimate::Snowy, -11.5, 0.66, 1.0, 0.76, 19, 22, 0.03, [0.78, 0.90, 0.96], [0.54, 0.86, 0.82], [0.74, 0.88, 0.96], "Vast powder-snow plains shimmering beneath northern lights."),
        ("aetherwork:subarctic_bog", "Subarctic Bog", BiomeClimate::Snowy, -2.0, 0.82, -0.6, 0.82, 41, 22, 0.18, [0.38, 0.48, 0.40], [0.34, 0.44, 0.36], [0.70, 0.78, 0.86], "Half-frozen mossy muskeg dotted with stunted black spruce."),
        ("aetherwork:windswept_ice_spires", "Windswept Ice Spires", BiomeClimate::Snowy, -12.5, 0.58, 4.2, 1.34, 75, 1, 0.01, [0.68, 0.86, 0.98], [0.60, 0.82, 0.96], [0.82, 0.90, 0.98], "Sculpted crystalline ice pinnacles carved by katabatic gales."),
        ("aetherwork:frost_pine_highlands", "Frost Pine Highlands", BiomeClimate::Snowy, -5.0, 0.62, 3.0, 1.14, 22, 2, 0.58, [0.26, 0.48, 0.44], [0.22, 0.44, 0.40], [0.76, 0.84, 0.94], "Elevated snow-laden pine ridges overlooking frozen valleys."),
        ("aetherwork:hoarfrost_valley", "Hoarfrost Valley", BiomeClimate::Snowy, -6.0, 0.70, 0.4, 0.88, 22, 2, 0.34, [0.60, 0.74, 0.78], [0.52, 0.68, 0.74], [0.80, 0.88, 0.96], "Sheltered valleys where every twig sparkles with feathery rime."),
        ("aetherwork:glacier_fed_cirque", "Glacier-Fed Cirque", BiomeClimate::Snowy, -7.5, 0.68, 3.8, 1.28, 22, 1, 0.12, [0.54, 0.70, 0.76], [0.42, 0.58, 0.64], [0.78, 0.88, 0.96], "Amphitheater-like alpine bowls cradling icy meltwater tarns."),
        ("aetherwork:permafrost_barrens", "Permafrost Barrens", BiomeClimate::Snowy, -10.0, 0.42, 1.2, 0.94, 22, 1, 0.03, [0.56, 0.60, 0.62], [0.46, 0.52, 0.54], [0.76, 0.82, 0.90], "Bleak frozen steppe where frost-heaved stone breaks the turf."),
        ("aetherwork:snow_cedar_ridge", "Snow Cedar Ridge", BiomeClimate::Snowy, -3.8, 0.66, 2.8, 1.12, 22, 2, 0.60, [0.24, 0.46, 0.42], [0.20, 0.42, 0.38], [0.74, 0.84, 0.92], "Aromatic snow-draped cedars clinging to chilly mountain spines."),
        ("aetherwork:crystalline_snow_plains", "Crystalline Snow Plains", BiomeClimate::Snowy, -10.8, 0.56, 0.6, 0.70, 19, 75, 0.02, [0.84, 0.92, 0.98], [0.74, 0.88, 0.96], [0.84, 0.92, 0.98], "Diamond-dust snowfields sparkling under crisp polar skies."),
        ("aetherwork:polar_basalt_cliffs", "Polar Basalt Cliffs", BiomeClimate::Snowy, -9.5, 0.54, 4.0, 1.32, 40, 1, 0.03, [0.36, 0.40, 0.48], [0.44, 0.50, 0.58], [0.72, 0.80, 0.90], "Stark dark basalt precipices streaked with windblown snow."),
        ("aetherwork:winter_willow_tundra", "Winter Willow Tundra", BiomeClimate::Snowy, -5.5, 0.58, 0.8, 0.84, 22, 2, 0.16, [0.48, 0.58, 0.52], [0.56, 0.64, 0.54], [0.78, 0.86, 0.92], "Low dwarf-willow thickets sheltering hardy winter Kin."),
        ("aetherwork:ice_sheet_plateau", "Ice Sheet Plateau", BiomeClimate::Snowy, -14.0, 0.52, 2.6, 0.66, 75, 75, 0.01, [0.78, 0.90, 0.98], [0.70, 0.86, 0.96], [0.84, 0.92, 0.98], "High flat polar ice cap swept clean by relentless winds."),
        // --- COASTAL / MARITIME (14) ---
        ("aetherwork:sea_stack_cliffs", "Sea Stack Cliffs", BiomeClimate::Coastal, 14.0, 0.76, 3.2, 1.26, 3, 1, 0.16, [0.34, 0.64, 0.36], [0.28, 0.58, 0.32], [0.68, 0.82, 0.92], "Dramatic coastal headlands towering above foaming surf."),
        ("aetherwork:shell_sand_shoals", "Shell Sand Shoals", BiomeClimate::Coastal, 21.0, 0.74, -1.0, 0.66, 20, 34, 0.06, [0.88, 0.84, 0.74], [0.42, 0.72, 0.44], [0.76, 0.88, 0.96], "Warm pale beaches flecked with pearlescent sea shells."),
        ("aetherwork:kelp_lagoon_shore", "Kelp Lagoon Shore", BiomeClimate::Coastal, 16.5, 0.84, -1.2, 0.72, 34, 20, 0.14, [0.28, 0.62, 0.46], [0.24, 0.58, 0.40], [0.66, 0.82, 0.90], "Sheltered turquoise lagoons fringed with swaying kelp beds."),
        ("aetherwork:saltmarsh_estuary", "Saltmarsh Estuary", BiomeClimate::Coastal, 15.5, 0.88, -1.4, 0.68, 41, 34, 0.12, [0.42, 0.60, 0.36], [0.38, 0.56, 0.34], [0.68, 0.80, 0.86], "Winding tidal creeks threading through golden cordgrass."),
        ("aetherwork:black_sand_beach", "Black Sand Beach", BiomeClimate::Coastal, 19.0, 0.76, -0.8, 0.78, 40, 34, 0.08, [0.28, 0.28, 0.32], [0.26, 0.56, 0.34], [0.66, 0.76, 0.86], "Volcanic obsidian-sand shores contrasting with white sea spray."),
        ("aetherwork:dune_grass_spit", "Dune Grass Spit", BiomeClimate::Coastal, 18.0, 0.68, -0.4, 0.82, 20, 20, 0.10, [0.62, 0.72, 0.42], [0.54, 0.66, 0.38], [0.76, 0.88, 0.94], "Wind-sculpted coastal sand dunes stabilized by marram grass."),
        ("aetherwork:tidepool_ledges", "Tidepool Ledges", BiomeClimate::Coastal, 15.0, 0.82, -0.6, 0.96, 34, 1, 0.08, [0.36, 0.60, 0.52], [0.30, 0.54, 0.46], [0.68, 0.82, 0.90], "Terraced coastal rock shelves brimming with marine life."),
        ("aetherwork:driftwood_cove", "Driftwood Cove", BiomeClimate::Coastal, 14.5, 0.78, -0.8, 0.80, 34, 20, 0.22, [0.44, 0.60, 0.40], [0.34, 0.56, 0.36], [0.70, 0.82, 0.90], "Quiet pebbled coves strewn with salt-bleached cedar driftwood."),
        ("aetherwork:emerald_fjord_shore", "Emerald Fjord Shore", BiomeClimate::Coastal, 9.5, 0.80, 3.6, 1.30, 3, 1, 0.42, [0.26, 0.56, 0.38], [0.22, 0.50, 0.34], [0.66, 0.80, 0.92], "Steep pine-clad cliffs plunging into deep glacial inlets."),
        ("aetherwork:chalk_sea_headlands", "Chalk Sea Headlands", BiomeClimate::Coastal, 14.8, 0.72, 3.0, 1.18, 3, 99, 0.12, [0.42, 0.70, 0.36], [0.36, 0.64, 0.32], [0.74, 0.86, 0.96], "Gleaming white cliffs crowned with breezy coastal meadows."),
        ("aetherwork:coral_reef_shallows", "Coral Reef Shallows", BiomeClimate::Coastal, 25.0, 0.86, -1.6, 0.70, 20, 20, 0.08, [0.34, 0.84, 0.76], [0.88, 0.46, 0.54], [0.72, 0.92, 0.96], "Crystal-clear warm shallows glowing with vibrant reef hues."),
        ("aetherwork:amber_pebble_strand", "Amber Pebble Strand", BiomeClimate::Coastal, 16.0, 0.74, -0.8, 0.76, 34, 20, 0.10, [0.68, 0.58, 0.42], [0.44, 0.60, 0.36], [0.74, 0.84, 0.92], "Shingle beaches where tides wash smooth amber pebbles ashore."),
        ("aetherwork:storm_breaker_cape", "Storm Breaker Cape", BiomeClimate::Coastal, 12.0, 0.84, 2.4, 1.22, 1, 1, 0.14, [0.36, 0.52, 0.44], [0.28, 0.46, 0.38], [0.60, 0.74, 0.84], "Windswept rocky promontories battered by rolling ocean swells."),
        ("aetherwork:aether_mist_archipelago", "Aether Mist Archipelago", BiomeClimate::Coastal, 17.0, 0.82, 0.4, 0.94, 42, 34, 0.28, [0.44, 0.72, 0.84], [0.54, 0.76, 0.92], [0.72, 0.86, 0.98], "Dreamlike sea-mist islands humming with coastal Aether currents."),
        // --- SIGNATURE SURREAL BIOMES (4) ---
        ("aetherwork:sky_drift_highlands", "Sky-Drift Highlands", BiomeClimate::Temperate, 14.2, 0.66, 3.4, 1.18, 42, 1, 0.34, [0.46, 0.72, 0.86], [0.64, 0.80, 0.96], [0.74, 0.88, 0.98], "Elevated crystal-veined plateaus crowned by clustered Aether-Drift Isles and drifting waterfalls."),
        ("aetherwork:mirrored_salt_terraces", "Mirrored Salt Terraces", BiomeClimate::Desert, 30.8, 0.22, 0.8, 0.64, 99, 102, 0.02, [0.84, 0.94, 0.94], [0.56, 0.84, 0.82], [0.86, 0.94, 0.96], "Stepped mineral salt basins cradling luminous turquoise travertine terraces under pale skies."),
        ("aetherwork:fulgurite_glass_dunes", "Fulgurite Glass Dunes", BiomeClimate::Desert, 38.5, 0.07, 1.4, 1.08, 20, 100, 0.03, [0.86, 0.66, 0.34], [0.78, 0.54, 0.28], [0.84, 0.72, 0.56], "Storm-fused dunes bristling with obsidian glass arcs and glowing amber fulgurite spines."),
        ("aetherwork:petrified_titan_graveyard", "Petrified Titan Graveyard", BiomeClimate::Desert, 27.8, 0.16, 2.0, 1.10, 39, 93, 0.05, [0.68, 0.52, 0.36], [0.58, 0.50, 0.34], [0.82, 0.74, 0.62], "Wind-carved red badlands strewn with fossilized colossal trunks, amber hollows, and spiral monoliths."),
        // --- PRECURSOR POST-SURGE BIOMES (4) ---
        ("aetherwork:overgrown_arcology_ruins", "Overgrown Arcology Ruins", BiomeClimate::Temperate, 16.2, 0.68, 1.2, 0.86, 3, 183, 0.38, [0.36, 0.64, 0.42], [0.28, 0.62, 0.40], [0.68, 0.78, 0.80], "Centuries-reclaimed Kindred city foundations swallowed by mossy turf, shattered concrete avenues, and wild groves."),
        ("aetherwork:aethereal_surge_glasslands", "Aethereal Surge Glasslands", BiomeClimate::Desert, 34.2, 0.11, 1.4, 1.04, 100, 183, 0.02, [0.36, 0.56, 0.62], [0.46, 0.76, 0.78], [0.66, 0.80, 0.86], "Vitrified Surge impact plains where pre-Surge towers melted into dark glass flats laced with glowing conduits."),
        ("aetherwork:rimebound_relay_wastes", "Rimebound Relay Wastes", BiomeClimate::Snowy, -8.4, 0.56, 2.4, 1.12, 22, 183, 0.10, [0.54, 0.66, 0.74], [0.44, 0.60, 0.68], [0.72, 0.82, 0.92], "Frigid polar listening fields littered with half-buried ferrocrete bunkers, frosted girders, and tilted relay pylons."),
        ("aetherwork:reclaimed_canopy_megalopolis", "Reclaimed Canopy Megalopolis", BiomeClimate::Tropical, 27.4, 0.89, 1.6, 1.02, 21, 187, 0.64, [0.22, 0.68, 0.40], [0.24, 0.74, 0.48], [0.62, 0.82, 0.82], "Ancient tropical megacity overtaken by colossal roots splitting paved boulevards and curtaining ruined glass towers."),
    ];

    for &(
        id,
        name,
        climate,
        base_temp,
        humidity,
        elev_bias,
        roughness,
        surface_block_id,
        subsurface_block_id,
        tree_density,
        turf_tint_rgb,
        foliage_tint_rgb,
        fog_tint_rgb,
        desc,
    ) in extra_specs
    {
        let (seasonal_effects, native_kin): (Vec<BiomeSeasonEffectPack>, Vec<String>) = match id {
            // Snowy special biomes
            "aetherwork:blue_ice_shelf" | "aetherwork:ice_sheet_plateau" => (
                four_seasons_snowy(1.65),
                vec![
                    "aetherwork:slush_pup".into(),
                    "aetherwork:glacial_walrus".into(),
                    "aetherwork:glacier_puffin".into(),
                    "aetherwork:permafrost_titan".into(),
                ],
            ),
            "aetherwork:rimebound_relay_wastes" => (
                four_seasons_snowy(1.45),
                vec![
                    "aetherwork:relay_drone".into(),
                    "aetherwork:rime_fox".into(),
                    "aetherwork:arcology_sentinel".into(),
                    "aetherwork:winter_hare".into(),
                ],
            ),
            // Volcanic / magma desert biomes
            "aetherwork:sulfur_caldera"
            | "aetherwork:obsidian_wastes"
            | "aetherwork:scoria_fields"
            | "aetherwork:cinder_dunes"
            | "aetherwork:basalt_columns"
            | "aetherwork:fumarole_steppe" => (
                four_seasons_desert(),
                vec![
                    "aetherwork:magma_tortoise".into(),
                    "aetherwork:caldera_golem".into(),
                    "aetherwork:obsidian_scorp".into(),
                    "aetherwork:pyro_serpent".into(),
                    "aetherwork:basalt_bront".into(),
                    "aetherwork:sulfur_newt".into(),
                    "aetherwork:cinder_weaver".into(),
                    "aetherwork:basalt_roll".into(),
                ],
            ),
            // Glass / salt / precursor deserts
            "aetherwork:fulgurite_glass_dunes" | "aetherwork:amber_glass_desert" => (
                four_seasons_desert(),
                vec![
                    "aetherwork:glass_stalker".into(),
                    "aetherwork:dune_scorp".into(),
                    "aetherwork:mirage_gazelle".into(),
                    "aetherwork:cinderkit".into(),
                ],
            ),
            "aetherwork:aethereal_surge_glasslands" => (
                four_seasons_desert(),
                vec![
                    "aetherwork:relay_drone".into(),
                    "aetherwork:forge_automaton".into(),
                    "aetherwork:glass_stalker".into(),
                    "aetherwork:brass_automaton".into(),
                ],
            ),
            "aetherwork:mirrored_salt_terraces" => (
                four_seasons_desert(),
                vec![
                    "aetherwork:crystal_longneck".into(),
                    "aetherwork:geode_crawler".into(),
                    "aetherwork:mirage_gazelle".into(),
                ],
            ),
            "aetherwork:petrified_titan_graveyard" => (
                four_seasons_desert(),
                vec![
                    "aetherwork:ochre_wyvern".into(),
                    "aetherwork:amber_spinner".into(),
                    "aetherwork:obsidian_scorp".into(),
                    "aetherwork:basalt_bront".into(),
                ],
            ),
            // Tropical special biomes
            "aetherwork:volcanic_jungle_slopes" | "aetherwork:steaming_geyser_jungle" => (
                four_seasons_tropical(),
                vec![
                    "aetherwork:sulfur_newt".into(),
                    "aetherwork:basalt_bront".into(),
                    "aetherwork:mossling".into(),
                    "aetherwork:calderarch".into(),
                ],
            ),
            "aetherwork:reclaimed_canopy_megalopolis" => (
                four_seasons_tropical(),
                vec![
                    "aetherwork:arcology_sentinel".into(),
                    "aetherwork:canopy_titan".into(),
                    "aetherwork:brass_automaton".into(),
                    "aetherwork:relay_drone".into(),
                ],
            ),
            "aetherwork:monsoon_floodplains"
            | "aetherwork:mangrove_labyrinth"
            | "aetherwork:mist_palm_estuary" => (
                four_seasons_tropical(),
                vec![
                    "aetherwork:swirl_toad".into(),
                    "aetherwork:bayou_newt".into(),
                    "aetherwork:tide_otter".into(),
                    "aetherwork:lotus_terrapin".into(),
                    "aetherwork:bog_ooze".into(),
                ],
            ),
            // Temperate wetlands, canopies, Sky-Drift & Precursor
            "aetherwork:cypress_marsh" | "aetherwork:peat_boglands" | "aetherwork:willow_fen" => (
                four_seasons_temperate(if base_temp < 13.0 { 0.85 } else { 0.55 }),
                vec![
                    "aetherwork:swirl_toad".into(),
                    "aetherwork:bayou_newt".into(),
                    "aetherwork:bog_ooze".into(),
                    "aetherwork:lotus_terrapin".into(),
                    "aetherwork:tide_otter".into(),
                ],
            ),
            "aetherwork:eldertree_canopy" => (
                four_seasons_temperate(0.75),
                vec![
                    "aetherwork:canopy_titan".into(),
                    "aetherwork:zephyr_owl".into(),
                    "aetherwork:squall_hawk".into(),
                    "aetherwork:mossling".into(),
                    "aetherwork:antler_beetle".into(),
                ],
            ),
            "aetherwork:sky_drift_highlands" => (
                four_seasons_temperate(0.75),
                vec![
                    "aetherwork:driftwing_ray".into(),
                    "aetherwork:crystal_longneck".into(),
                    "aetherwork:tempest_roc".into(),
                    "aetherwork:aegis_moth".into(),
                ],
            ),
            "aetherwork:overgrown_arcology_ruins" => (
                four_seasons_temperate(0.65),
                vec![
                    "aetherwork:arcology_sentinel".into(),
                    "aetherwork:brass_automaton".into(),
                    "aetherwork:mossling".into(),
                    "aetherwork:relay_drone".into(),
                ],
            ),
            // Coastal special biomes
            "aetherwork:coral_reef_shallows" | "aetherwork:shell_sand_shoals" => (
                four_seasons_coastal(),
                vec![
                    "aetherwork:coral_seahorse".into(),
                    "aetherwork:prism_manta".into(),
                    "aetherwork:kelp_turtle".into(),
                    "aetherwork:shingle_crab".into(),
                    "aetherwork:tide_otter".into(),
                ],
            ),
            "aetherwork:emerald_fjord_shore" => (
                four_seasons_coastal(),
                vec![
                    "aetherwork:glacier_puffin".into(),
                    "aetherwork:slush_pup".into(),
                    "aetherwork:tide_otter".into(),
                    "aetherwork:galefin".into(),
                ],
            ),
            "aetherwork:black_sand_beach" => (
                four_seasons_coastal(),
                vec![
                    "aetherwork:shingle_crab".into(),
                    "aetherwork:basalt_roll".into(),
                    "aetherwork:obsidian_scorp".into(),
                    "aetherwork:tide_otter".into(),
                ],
            ),
            "aetherwork:aether_mist_archipelago" => (
                four_seasons_coastal(),
                vec![
                    "aetherwork:driftwing_ray".into(),
                    "aetherwork:galefin".into(),
                    "aetherwork:prism_manta".into(),
                    "aetherwork:aegis_moth".into(),
                ],
            ),
            // Climate defaults for remaining biomes
            _ => match climate {
                BiomeClimate::Temperate => (
                    four_seasons_temperate(if base_temp < 13.0 { 0.85 } else { 0.55 }),
                    vec![
                        "aetherwork:volt_hare".into(),
                        "aetherwork:mossling".into(),
                        "aetherwork:aegis_moth".into(),
                        "aetherwork:zephyr_owl".into(),
                        "aetherwork:beaklet".into(),
                        "aetherwork:brass_kitten".into(),
                        "aetherwork:stampede_bull".into(),
                        "aetherwork:prism_ferret".into(),
                        "aetherwork:winter_hare".into(),
                    ],
                ),
                BiomeClimate::Desert => (
                    four_seasons_desert(),
                    vec![
                        "aetherwork:dune_scorp".into(),
                        "aetherwork:cinderkit".into(),
                        "aetherwork:mirage_gazelle".into(),
                        "aetherwork:ochre_wyvern".into(),
                        "aetherwork:pyrelynx".into(),
                        "aetherwork:ember_pup".into(),
                        "aetherwork:cinder_colt".into(),
                        "aetherwork:canyon_cub".into(),
                        "aetherwork:cairn_warden".into(),
                    ],
                ),
                BiomeClimate::Tropical => (
                    four_seasons_tropical(),
                    vec![
                        "aetherwork:canopy_dart".into(),
                        "aetherwork:mossling".into(),
                        "aetherwork:briarback".into(),
                        "aetherwork:canopy_titan".into(),
                        "aetherwork:emerald_wyvern".into(),
                        "aetherwork:amber_spinner".into(),
                        "aetherwork:scrap_chimp".into(),
                        "aetherwork:brawl_mandrill".into(),
                        "aetherwork:scythe_mantis".into(),
                    ],
                ),
                BiomeClimate::Snowy => (
                    four_seasons_snowy(if base_temp < -8.0 { 1.45 } else { 1.15 }),
                    vec![
                        "aetherwork:rime_fox".into(),
                        "aetherwork:aurora_fox".into(),
                        "aetherwork:hoarfrost_stag".into(),
                        "aetherwork:frost_burrow".into(),
                        "aetherwork:rime_badger".into(),
                        "aetherwork:glacier_queen".into(),
                        "aetherwork:winter_hare".into(),
                        "aetherwork:icicle_tortoise".into(),
                        "aetherwork:permafrost_titan".into(),
                        "aetherwork:snow_weaver".into(),
                        "aetherwork:glacier_puffin".into(),
                        "aetherwork:boreal_seraph".into(),
                    ],
                ),
                BiomeClimate::Coastal => (
                    four_seasons_coastal(),
                    vec![
                        "aetherwork:kelp_turtle".into(),
                        "aetherwork:tide_otter".into(),
                        "aetherwork:surge_marten".into(),
                        "aetherwork:galefin".into(),
                        "aetherwork:shingle_crab".into(),
                        "aetherwork:coral_hermit".into(),
                        "aetherwork:zephyr_owl".into(),
                        "aetherwork:brine_bell".into(),
                    ],
                ),
            },
        };
        biomes.push(BiomeDefPack {
            id: id.into(),
            name: name.into(),
            climate,
            base_temperature_c: base_temp,
            humidity,
            elevation_bias: elev_bias,
            roughness,
            surface_block_id,
            subsurface_block_id,
            tree_density,
            turf_tint_rgb,
            foliage_tint_rgb,
            fog_tint_rgb,
            seasonal_effects,
            native_kin,
            description: desc.into(),
        });
    }

    biomes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biome_seasonal_temperatures_and_snow_rules_behave_accurately() {
        let biomes = default_biomes();
        assert_eq!(
            biomes.len(),
            136,
            "expected 136 overworld biomes, got {}",
            biomes.len()
        );
        let unique_ids: std::collections::HashSet<&str> =
            biomes.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(
            unique_ids.len(),
            136,
            "all 136 overworld biome IDs must be unique"
        );
        let origin_biome = sample_biome_at(42_026, 0, 0, &biomes);
        assert_eq!(origin_biome.climate, BiomeClimate::Temperate);

        let desert = biomes
            .iter()
            .find(|b| b.climate == BiomeClimate::Desert)
            .unwrap();
        let snowy = biomes
            .iter()
            .find(|b| b.climate == BiomeClimate::Snowy)
            .unwrap();
        let tropical = biomes
            .iter()
            .find(|b| b.climate == BiomeClimate::Tropical)
            .unwrap();

        assert!(effective_temperature_c(desert, Season::Summer, Weather::Clear) > 40.0);
        assert!(effective_temperature_c(desert, Season::Winter, Weather::Clear) > 18.0);
        assert!(!biome_allows_snow(desert, Season::Winter, Weather::Clear).0);
        assert!(!biome_allows_snow(tropical, Season::Winter, Weather::Clear).0);

        assert!(effective_temperature_c(snowy, Season::Winter, Weather::Blizzard) < -25.0);
        let (snowy_winter_snows, winter_rate) =
            biome_allows_snow(snowy, Season::Winter, Weather::Clear);
        assert!(snowy_winter_snows);
        assert!(winter_rate > 1.0);
        assert!(biome_allows_snow(snowy, Season::Autumn, Weather::Clear).0);

        // Distant coordinates across a wide grid should surface diverse climates and multiple distinct biomes
        let mut seen_climates = std::collections::HashSet::new();
        let mut seen_biomes = std::collections::HashSet::new();
        for gz in -12..=12 {
            for gx in -12..=12 {
                let b = sample_biome_at(42_026, gx * 128, gz * 128, &biomes);
                seen_climates.insert(b.climate);
                seen_biomes.insert(b.id.as_str());
            }
        }
        assert!(seen_climates.contains(&BiomeClimate::Desert));
        assert!(seen_climates.contains(&BiomeClimate::Tropical));
        assert!(seen_climates.contains(&BiomeClimate::Snowy));
        assert!(seen_climates.contains(&BiomeClimate::Temperate));
        assert!(
            seen_biomes.len() >= 10,
            "expected >= 10 distinct sampled biomes across world grid, got {}",
            seen_biomes.len()
        );

        let mut starter_ids = std::collections::HashSet::new();
        for seed in [42_026_u64, 87_110_679, 1, 777_777, 9_999_999] {
            let b = sample_biome_at(seed, 0, 0, &biomes);
            assert_eq!(b.climate, BiomeClimate::Temperate);
            starter_ids.insert(b.id.as_str());
        }
        assert!(
            starter_ids.len() >= 2,
            "expected different seeds to pick varied temperate starter biomes, got {:?}",
            starter_ids
        );
    }

    #[test]
    fn all_136_overworld_biomes_are_unique_and_synced_with_base_pack() {
        let biomes = builtin_biomes();
        assert_eq!(biomes.len(), 136);
        let required_surreal = [
            "aetherwork:sky_drift_highlands",
            "aetherwork:mirrored_salt_terraces",
            "aetherwork:fulgurite_glass_dunes",
            "aetherwork:petrified_titan_graveyard",
            "aetherwork:overgrown_arcology_ruins",
            "aetherwork:aethereal_surge_glasslands",
            "aetherwork:rimebound_relay_wastes",
            "aetherwork:reclaimed_canopy_megalopolis",
        ];
        for id in required_surreal {
            assert!(
                biomes.iter().any(|b| b.id == id),
                "missing surreal overworld biome {id} in builtin_biomes"
            );
        }
        let mut seen = std::collections::HashSet::new();
        for gz in -28..=28 {
            for gx in -28..=28 {
                let b = sample_biome_at(42_026, gx * 180, gz * 180, biomes);
                seen.insert(b.id.as_str());
            }
        }
        assert!(
            seen.len() >= 60,
            "expected >= 60 distinct biomes across a wide world grid, got {}",
            seen.len()
        );
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/packs/aetherwork_base/dictionaries/biomes.json");
        let raw = std::fs::read_to_string(&json_path).expect("read base biomes.json");
        let pack_biomes: Vec<BiomeDefPack> =
            serde_json::from_str(&raw).expect("parse base biomes.json");
        assert_eq!(
            pack_biomes.len(),
            136,
            "base pack dictionaries/biomes.json should contain all 136 overworld biomes"
        );
        for id in required_surreal {
            assert!(
                pack_biomes.iter().any(|b| b.id == id),
                "missing surreal overworld biome {id} in base pack biomes.json"
            );
        }
        for id in [
            "aetherwork:overgrown_arcology_ruins",
            "aetherwork:aethereal_surge_glasslands",
            "aetherwork:rimebound_relay_wastes",
            "aetherwork:reclaimed_canopy_megalopolis",
        ] {
            assert!(
                find_nearest_biome(42_026, 0, 0, id, biomes, 24_000).is_some(),
                "expected find_nearest_biome to locate Precursor overworld biome {id} within 24km"
            );
        }
        // Verify sorted outward-scan lookup matches brute-force linear scan identically
        let table = BiomeLookupTable::build(&pack_biomes);
        for gz in -8..=8 {
            for gx in -8..=8 {
                let wx = gx * 211;
                let wz = gz * 211;
                let (tc, hum) = sample_climate_at(42_026, wx, wz);
                let v1 = climate_noise_2d(
                    42_026_u64.wrapping_add(0xBEEF_4242),
                    wx as f64 * 0.00095,
                    wz as f64 * 0.00095,
                ) as f32;
                let v2 = climate_noise_2d(
                    42_026_u64.wrapping_add(0xCAFE_9001),
                    wx as f64 * 0.00088 + 41.3,
                    wz as f64 * 0.00088 - 27.9,
                ) as f32;
                let fast_idx = table.find_best(tc, hum, v1, v2);
                let mut brute_idx = 0usize;
                let mut brute_dist = f32::INFINITY;
                for (idx, b) in pack_biomes.iter().enumerate() {
                    let dt = (b.base_temperature_c - tc) / 16.0;
                    let dh = (b.humidity - hum) / 0.42;
                    let dv1 = v1 - biome_id_slot(&b.id);
                    let dv2 = v2 - biome_id_slot_alt(&b.id);
                    let d = dt * dt + dh * dh + (dv1 * dv1 + dv2 * dv2) * 0.55;
                    if d < brute_dist {
                        brute_dist = d;
                        brute_idx = idx;
                    }
                }
                assert_eq!(
                    fast_idx, brute_idx,
                    "fast biome lookup must match brute force at ({wx}, {wz})"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn export_builtin_biomes_to_base_pack_json() {
        let biomes = default_biomes();
        let json = serde_json::to_string_pretty(&biomes).expect("serialize biomes");
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets/packs/aetherwork_base/dictionaries/biomes.json");
        std::fs::write(&json_path, format!("{json}\n")).expect("write biomes.json");
    }
}
