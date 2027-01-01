//! Universal template definition for in-world voxel fluids (Water, Lava, Crude Oil).
//!
//! Centralizes block-ID ranges, cellular flow rules, physics drag/buoyancy, contact damage,
//! lighting, sloped meshing parameters, pipe-pump fluid mapping, and submerged camera fog
//! so adding or tuning a fluid happens in one place.

use crate::kinetics::FluidKind;
use crate::world::{
    BLOCK_AIR, BLOCK_CRUDE_OIL, BLOCK_CRUDE_OIL_FLOW_BASE, BLOCK_CRUDE_OIL_FLOW_MAX, BLOCK_ICE,
    BLOCK_LAVA, BLOCK_LAVA_FLOW_BASE, BLOCK_LAVA_FLOW_MAX, BLOCK_RIVER_WATER, BLOCK_SNOW_DRIFT,
    BLOCK_SNOW_LAYER, BLOCK_STORM_SLATE, BLOCK_TAR_SHALE, BLOCK_VOLCANIC_BASALT, BLOCK_WATER,
    BLOCK_WATER_FLOW_BASE, BLOCK_WATER_FLOW_MAX,
};
use serde::{Deserialize, Serialize};

/// Total number of built-in world fluid kinds.
pub const FLUID_COUNT: usize = 3;

/// Canonical kind of in-world flowing voxel fluid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WorldFluidKind {
    Water,
    Lava,
    CrudeOil,
}

impl WorldFluidKind {
    /// Complete ordered list of built-in world fluid kinds.
    pub const ALL: [Self; FLUID_COUNT] = [Self::Water, Self::Lava, Self::CrudeOil];

    /// Compact array index (`0` = Water, `1` = Lava, `2` = CrudeOil).
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Water => 0,
            Self::Lava => 1,
            Self::CrudeOil => 2,
        }
    }

    /// Numeric submersion mode passed to shaders (`1` = Water, `2` = Lava, `3` = Crude Oil).
    #[inline]
    pub const fn submersion_mode(self) -> u8 {
        match self {
            Self::Water => 1,
            Self::Lava => 2,
            Self::CrudeOil => 3,
        }
    }

    /// Converts a shader submersion mode back to its [`WorldFluidKind`].
    #[inline]
    pub const fn from_submersion_mode(mode: u8) -> Option<Self> {
        match mode {
            1 => Some(Self::Water),
            2 => Some(Self::Lava),
            3 => Some(Self::CrudeOil),
            _ => None,
        }
    }

    /// Returns the static template definition for this fluid.
    #[inline]
    pub const fn def(self) -> &'static WorldFluidDef {
        match self {
            Self::Water => &FLUID_WATER,
            Self::Lava => &FLUID_LAVA,
            Self::CrudeOil => &FLUID_CRUDE_OIL,
        }
    }
}

/// Complete declarative template describing an in-world voxel fluid across simulation,
/// physics, hazards, worldgen sealing, meshing, and submerged camera fog.
#[derive(Debug, Clone, Copy)]
pub struct WorldFluidDef {
    pub kind: WorldFluidKind,
    pub source_block: u16,
    pub alt_source_block: Option<u16>,
    pub flow_base: u16,
    pub flow_max: u16,
    pub max_flow_level: u8,
    pub pipe_fluid: Option<FluidKind>,
    pub harvestable_source: bool,
    pub tick_interval: u64,
    pub step_budget: usize,
    pub infinite_2source_refill: bool,
    pub ledge_bias: bool,
    pub melts_snow: bool,
    pub worldgen_seal_block: u16,
    pub horiz_speed_mult: f32,
    pub swim_up_vel: f32,
    pub sink_down_vel: f32,
    pub passive_gravity: f32,
    pub max_sink_speed: f32,
    pub flow_push_speed: f32,
    pub contact_damage: f32,
    pub damage_interval_ticks: u64,
    pub damage_source: &'static str,
    pub damage_feedback: &'static str,
    pub translucent_pass: bool,
    pub blocks_skylight: bool,
    pub light_emission_source: u8,
    pub light_emission_flow: u8,
    pub light_attenuation: u8,
    pub source_height: f32,
    pub min_flow_height: f32,
    pub open_corner_height: f32,
    pub idle_flow_uv: [f32; 2],
    pub cascade_uv_y: f32,
    pub submerged_shallow_rgb: [f32; 3],
    pub submerged_deep_rgb: [f32; 3],
    pub submerged_depth_scale: f32,
    pub submerged_fog_rate_base: f32,
    pub submerged_fog_rate_depth: f32,
    pub submerged_fog_max: f32,
    pub submerged_fog_flat: f32,
    pub submerged_pulse_amp: f32,
    pub sky_clear_rgb: [f32; 3],
    pub hud_tag: &'static str,
}

/// Built-in template definition for Water (ocean, aquifer, and river water).
pub const FLUID_WATER: WorldFluidDef = WorldFluidDef {
    kind: WorldFluidKind::Water,
    source_block: BLOCK_WATER,
    alt_source_block: Some(BLOCK_RIVER_WATER),
    flow_base: BLOCK_WATER_FLOW_BASE,
    flow_max: BLOCK_WATER_FLOW_MAX,
    max_flow_level: 7,
    pipe_fluid: Some(FluidKind::Water),
    harvestable_source: false,
    tick_interval: 2,
    step_budget: 160,
    infinite_2source_refill: true,
    ledge_bias: true,
    melts_snow: false,
    worldgen_seal_block: BLOCK_STORM_SLATE,
    horiz_speed_mult: 0.60,
    swim_up_vel: 4.6,
    sink_down_vel: -4.2,
    passive_gravity: 5.5,
    max_sink_speed: -3.2,
    flow_push_speed: 3.8,
    contact_damage: 0.0,
    damage_interval_ticks: 0,
    damage_source: "",
    damage_feedback: "",
    translucent_pass: true,
    blocks_skylight: false,
    light_emission_source: 0,
    light_emission_flow: 0,
    light_attenuation: 2,
    source_height: 0.88,
    min_flow_height: 0.14,
    open_corner_height: 0.08,
    idle_flow_uv: [0.16, 0.09],
    cascade_uv_y: -1.5,
    submerged_shallow_rgb: [0.05, 0.26, 0.40],
    submerged_deep_rgb: [0.01, 0.04, 0.10],
    submerged_depth_scale: 14.0,
    submerged_fog_rate_base: 0.055,
    submerged_fog_rate_depth: 0.05,
    submerged_fog_max: 0.94,
    submerged_fog_flat: 0.68,
    submerged_pulse_amp: 0.0,
    sky_clear_rgb: [0.04, 0.22, 0.34],
    hud_tag: "SWIM",
};

/// Built-in template definition for Molten Lava.
pub const FLUID_LAVA: WorldFluidDef = WorldFluidDef {
    kind: WorldFluidKind::Lava,
    source_block: BLOCK_LAVA,
    alt_source_block: None,
    flow_base: BLOCK_LAVA_FLOW_BASE,
    flow_max: BLOCK_LAVA_FLOW_MAX,
    max_flow_level: 3,
    pipe_fluid: None,
    harvestable_source: true,
    tick_interval: 4,
    step_budget: 96,
    infinite_2source_refill: false,
    ledge_bias: false,
    melts_snow: true,
    worldgen_seal_block: BLOCK_VOLCANIC_BASALT,
    horiz_speed_mult: 0.35,
    swim_up_vel: 3.6,
    sink_down_vel: -2.0,
    passive_gravity: 3.0,
    max_sink_speed: -1.6,
    flow_push_speed: 1.4,
    contact_damage: 6.0,
    damage_interval_ticks: 10,
    damage_source: "Molten Lava",
    damage_feedback: "Burning in molten lava!",
    translucent_pass: false,
    blocks_skylight: true,
    light_emission_source: 10,
    light_emission_flow: 9,
    light_attenuation: 15,
    source_height: 0.88,
    min_flow_height: 0.22,
    open_corner_height: 0.12,
    idle_flow_uv: [0.09, 0.06],
    cascade_uv_y: -1.2,
    submerged_shallow_rgb: [0.86, 0.24, 0.03],
    submerged_deep_rgb: [0.46, 0.07, 0.01],
    submerged_depth_scale: 6.0,
    submerged_fog_rate_base: 0.48,
    submerged_fog_rate_depth: 0.28,
    submerged_fog_max: 0.985,
    submerged_fog_flat: 0.92,
    submerged_pulse_amp: 0.07,
    sky_clear_rgb: [0.78, 0.20, 0.03],
    hud_tag: "LAVA",
};

/// Built-in template definition for Crude Oil.
pub const FLUID_CRUDE_OIL: WorldFluidDef = WorldFluidDef {
    kind: WorldFluidKind::CrudeOil,
    source_block: BLOCK_CRUDE_OIL,
    alt_source_block: None,
    flow_base: BLOCK_CRUDE_OIL_FLOW_BASE,
    flow_max: BLOCK_CRUDE_OIL_FLOW_MAX,
    max_flow_level: 4,
    pipe_fluid: Some(FluidKind::CrudeOil),
    harvestable_source: true,
    tick_interval: 3,
    step_budget: 96,
    infinite_2source_refill: false,
    ledge_bias: false,
    melts_snow: false,
    worldgen_seal_block: BLOCK_TAR_SHALE,
    horiz_speed_mult: 0.42,
    swim_up_vel: 3.8,
    sink_down_vel: -2.2,
    passive_gravity: 3.4,
    max_sink_speed: -1.8,
    flow_push_speed: 1.6,
    contact_damage: 0.0,
    damage_interval_ticks: 0,
    damage_source: "",
    damage_feedback: "",
    translucent_pass: false,
    blocks_skylight: true,
    light_emission_source: 0,
    light_emission_flow: 0,
    light_attenuation: 15,
    source_height: 0.88,
    min_flow_height: 0.18,
    open_corner_height: 0.10,
    idle_flow_uv: [0.06, 0.05],
    cascade_uv_y: -1.0,
    submerged_shallow_rgb: [0.06, 0.045, 0.09],
    submerged_deep_rgb: [0.015, 0.01, 0.025],
    submerged_depth_scale: 4.0,
    submerged_fog_rate_base: 0.72,
    submerged_fog_rate_depth: 0.32,
    submerged_fog_max: 0.992,
    submerged_fog_flat: 0.95,
    submerged_pulse_amp: 0.02,
    sky_clear_rgb: [0.03, 0.02, 0.05],
    hud_tag: "OIL",
};

impl WorldFluidDef {
    /// Returns `true` if `id` is any source block of this fluid.
    #[inline]
    pub const fn is_source(&self, id: u16) -> bool {
        if id == self.source_block {
            true
        } else {
            match self.alt_source_block {
                Some(alt) => id == alt,
                None => false,
            }
        }
    }

    /// Returns `true` if `id` is a finite-level flowing block of this fluid.
    #[inline]
    pub const fn is_flow(&self, id: u16) -> bool {
        id >= self.flow_base && id <= self.flow_max
    }

    /// Returns `true` if `id` is a source or flowing block of this fluid.
    #[inline]
    pub const fn matches_block(&self, id: u16) -> bool {
        self.is_source(id) || self.is_flow(id)
    }

    /// Returns the level (`max_flow_level + 1` for sources, `max_flow_level..=1` for flowing),
    /// or `None` if `id` does not belong to this fluid.
    #[inline]
    pub const fn level(&self, id: u16) -> Option<u8> {
        if self.is_source(id) {
            Some(self.max_flow_level + 1)
        } else if self.is_flow(id) {
            Some((self.flow_max + 1 - id) as u8)
        } else {
            None
        }
    }

    /// Converts a level (`>= max_flow_level + 1` -> `source_block`, `1..=max_flow_level` -> flow,
    /// `0` -> `BLOCK_AIR`).
    #[inline]
    pub const fn block_for_level(&self, level: u8) -> u16 {
        if level > self.max_flow_level {
            self.source_block
        } else if level >= 1 {
            self.flow_max + 1 - (level as u16)
        } else {
            BLOCK_AIR
        }
    }

    /// Returns `true` if flowing cells of this fluid can overwrite `id`.
    #[inline]
    pub const fn can_replace(&self, id: u16) -> bool {
        id == BLOCK_AIR
            || self.is_flow(id)
            || (self.melts_snow && (id == BLOCK_SNOW_LAYER || id == BLOCK_SNOW_DRIFT))
    }

    /// Computes interpolated submerged fog RGB for the given contiguous fluid column depth.
    #[inline]
    pub fn submerged_fog_rgb(&self, depth: f32) -> [f32; 3] {
        let t = (depth / self.submerged_depth_scale.max(0.5)).clamp(0.0, 1.0);
        [
            self.submerged_shallow_rgb[0]
                + (self.submerged_deep_rgb[0] - self.submerged_shallow_rgb[0]) * t,
            self.submerged_shallow_rgb[1]
                + (self.submerged_deep_rgb[1] - self.submerged_shallow_rgb[1]) * t,
            self.submerged_shallow_rgb[2]
                + (self.submerged_deep_rgb[2] - self.submerged_shallow_rgb[2]) * t,
        ]
    }

    /// Computes exponential submerged fog extinction rate for the given contiguous column depth.
    #[inline]
    pub fn submerged_fog_rate(&self, depth: f32) -> f32 {
        let t = (depth / self.submerged_depth_scale.max(0.5)).clamp(0.0, 1.0);
        self.submerged_fog_rate_base + self.submerged_fog_rate_depth * t
    }
}

/// Identifies which [`WorldFluidKind`] owns `id`, if any.
#[inline]
pub const fn fluid_of_block(id: u16) -> Option<WorldFluidKind> {
    if FLUID_WATER.matches_block(id) {
        Some(WorldFluidKind::Water)
    } else if FLUID_LAVA.matches_block(id) {
        Some(WorldFluidKind::Lava)
    } else if FLUID_CRUDE_OIL.matches_block(id) {
        Some(WorldFluidKind::CrudeOil)
    } else {
        None
    }
}

/// Returns the static [`WorldFluidDef`] template for `id`, if `id` is a fluid block.
#[inline]
pub const fn fluid_def_of_block(id: u16) -> Option<&'static WorldFluidDef> {
    match fluid_of_block(id) {
        Some(kind) => Some(kind.def()),
        None => None,
    }
}

/// Returns `true` if `id` is any source or flowing in-world fluid block.
#[inline]
pub const fn is_fluid_block(id: u16) -> bool {
    fluid_of_block(id).is_some()
}

/// Returns `true` if `id` is a finite-level flowing block of any in-world fluid.
#[inline]
pub const fn is_flow_fluid_block(id: u16) -> bool {
    match fluid_def_of_block(id) {
        Some(def) => def.is_flow(id),
        None => false,
    }
}

/// Returns `true` if `id` is a source block of any in-world fluid.
#[inline]
pub const fn is_source_fluid_block(id: u16) -> bool {
    match fluid_def_of_block(id) {
        Some(def) => def.is_source(id),
        None => false,
    }
}

/// Returns the fluid level of `id` in its owning fluid's scale, or `None` for non-fluid blocks.
#[inline]
pub const fn fluid_level(id: u16) -> Option<u8> {
    match fluid_def_of_block(id) {
        Some(def) => def.level(id),
        None => None,
    }
}

/// Returns `true` if a cell of `kind` reacts chemically/thermally with `neighbor_block`.
///
/// - Water reacts with Lava (cooling to Obsidian Glass / Volcanic Basalt).
/// - Lava reacts with Water, Crude Oil, Ice, and Snow.
/// - Crude Oil reacts with Lava (charring/burning) and stays immiscible with Water.
#[inline]
pub const fn fluid_is_reactive_neighbor(kind: WorldFluidKind, neighbor_block: u16) -> bool {
    match kind {
        WorldFluidKind::Water => FLUID_LAVA.matches_block(neighbor_block),
        WorldFluidKind::Lava => {
            FLUID_WATER.matches_block(neighbor_block)
                || FLUID_CRUDE_OIL.matches_block(neighbor_block)
                || neighbor_block == BLOCK_ICE
                || neighbor_block == BLOCK_SNOW_LAYER
                || neighbor_block == BLOCK_SNOW_DRIFT
        }
        WorldFluidKind::CrudeOil => FLUID_LAVA.matches_block(neighbor_block),
    }
}
