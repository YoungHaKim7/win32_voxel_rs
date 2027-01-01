//! Stylized graphics presets, day/night celestial lighting, and GPU uniform buffer packing.
//!
//! This module bridges user-facing quality settings ([`GraphicsSettings`] / [`GraphicsPreset`])
//! and per-frame world lighting state ([`DayNightLightingState`]) into the `#[repr(C)]`
//! [`GraphicsSettingsUbo`] consumed by the Vulkan voxel, water, sky, and shadow shaders.
//!
//! # Key Concepts & Invariants
//! - **GPU UBO layout**: [`GraphicsSettingsUbo`] is strictly 304 bytes (`std140`-compatible
//!   `[u32; 4]` / `[f32; 4]` / `[[f32; 4]; 4]` fields), enforced by a compile-time size assertion.
//! - **Day/night orbit**: `day_phase` wraps in `[0.0, 1.0)` where `0.0` = dawn (`+X`),
//!   `0.25` = noon (`+Y`), `0.50` = dusk (`-X`), and `0.75` = midnight (`-Y`).
//! - **Texel-snapped shadows**: The directional shadow orthographic frustum snaps its center
//!   to world-space shadow texel increments (`SHADOW_ORTHO_HALF_EXTENT * 2 / SHADOW_MAP_RESOLUTION`)
//!   to eliminate shadow-edge shimmering during camera movement.

use serde::{Deserialize, Serialize};
use std::mem::size_of;

/// High-level stylized rendering quality tiers, from integrated-GPU-friendly to full fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GraphicsPreset {
    /// Potato-PC-first default: lightweight shader path, crisp nearest-neighbor atlas,
    /// minimal ALU instructions, and conservative 25% weather particle budget.
    #[default]
    Potato,
    /// Balanced mid-tier: 3-band cel shading, subtle crease accents, and stylized water ripples.
    Balanced,
    /// Original Aetherwork signature stylized look ("AetherToon"): crisp cel bands,
    /// warm-sun/cool-sky bounce, vibrant non-washed palette, rim light, and expressive Ghibli-like water.
    AetherToon,
    /// Maximum stylized fidelity: 4-band silky cel ramp, crisp contours, full caustics, and full particles.
    Ultra,
}

impl GraphicsPreset {
    /// Parses a preset name or common alias (case-insensitive) from CLI/config input.
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "potato" | "low" | "fast" => Some(Self::Potato),
            "balanced" | "medium" | "med" => Some(Self::Balanced),
            "toon" | "aethertoon" | "aether_toon" | "stylized" | "high" => Some(Self::AetherToon),
            "ultra" | "max" => Some(Self::Ultra),
            _ => None,
        }
    }

    /// Returns the short uppercase HUD/settings label for this preset.
    pub fn label(self) -> &'static str {
        match self {
            Self::Potato => "POTATO",
            Self::Balanced => "BALANCED",
            Self::AetherToon => "TOON",
            Self::Ultra => "ULTRA",
        }
    }

    /// Returns the numeric tier index (`0..=3`) uploaded in [`GraphicsSettingsUbo::flags0`].
    pub fn tier_u32(self) -> u32 {
        match self {
            Self::Potato => 0,
            Self::Balanced => 1,
            Self::AetherToon => 2,
            Self::Ultra => 3,
        }
    }

    /// Advances to the next preset in cyclic order (`Potato -> Balanced -> AetherToon -> Ultra -> Potato`).
    pub fn next(self) -> Self {
        match self {
            Self::Potato => Self::Balanced,
            Self::Balanced => Self::AetherToon,
            Self::AetherToon => Self::Ultra,
            Self::Ultra => Self::Potato,
        }
    }

    /// Returns the multiplier applied to far-LOD terrain horizon distance for this preset.
    pub fn lod_horizon_scale(self) -> f32 {
        match self {
            Self::Potato => 0.55,
            Self::Balanced => 1.0,
            Self::AetherToon => 1.75,
            Self::Ultra => 3.0,
        }
    }

    /// Returns the default far-terrain horizon cutoff distance in blocks.
    pub fn default_horizon_blocks(self) -> f32 {
        match self {
            Self::Potato => 2_048.0,
            Self::Balanced => 4_096.0,
            Self::AetherToon => 8_192.0,
            Self::Ultra => 16_384.0,
        }
    }
}

/// Sky cloud rendering mode encoded into bits `6..=7` of [`GraphicsSettingsUbo::flags0`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CloudQuality {
    /// Clouds disabled.
    Off,
    /// Lightweight 2D procedural cloud layer.
    #[default]
    Fast,
    /// Multi-sample volumetric cloud rendering.
    Fancy,
}

impl CloudQuality {
    /// Returns the uppercase UI label for this cloud quality setting.
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Fast => "FAST",
            Self::Fancy => "VOLUMETRIC",
        }
    }

    /// Cycles through `Off -> Fast -> Fancy -> Off`.
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::Fast,
            Self::Fast => Self::Fancy,
            Self::Fancy => Self::Off,
        }
    }

    /// Returns the 2-bit integer representation (`0..=2`) packed into the shader feature mask.
    #[inline]
    pub fn u32_bits(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Fast => 1,
            Self::Fancy => 2,
        }
    }
}

/// Mutable client graphics configuration derived from a [`GraphicsPreset`] and customizable per-toggle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GraphicsSettings {
    /// Active base preset tier.
    pub preset: GraphicsPreset,
    /// Enables quantized cel-shading light bands in the voxel fragment shader.
    pub cel_shading: bool,
    /// Enables subtle edge/crease darkening outlines on block silhouettes.
    pub crease_outlines: bool,
    /// Enables stylized water ripples, foam, and caustics.
    pub water_fx: bool,
    /// Enables full atmospheric sky/sun warmth scattering.
    pub atmosphere_fx: bool,
    /// Enables metallic/mineral specular highlights and sky Fresnel reflections.
    #[serde(default)]
    pub material_reflections: bool,
    /// Uses bilinear filtering on the block texture atlas when `true`, nearest-neighbor when `false`.
    pub linear_texture_filter: bool,
    /// Sky cloud rendering quality.
    #[serde(default)]
    pub cloud_quality: CloudQuality,
    /// Blend weight (`0.0..=1.0`) between flat vertex color and sampled texture-pack detail.
    pub texture_pack_strength: f32,
    /// Multiplier (`0.0..=1.0`) applied to weather particle counts.
    pub particle_budget_scale: f32,
    /// Maximum number of near-field chunk meshes uploaded to the GPU per frame.
    pub chunk_uploads_per_frame: usize,
    /// Maximum number of distant LOD region meshes built per frame.
    pub lod_builds_per_frame: usize,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self::from_preset(GraphicsPreset::Potato)
    }
}

impl GraphicsSettings {
    /// Constructs the default settings for a given [`GraphicsPreset`].
    pub fn from_preset(preset: GraphicsPreset) -> Self {
        match preset {
            GraphicsPreset::Potato => Self {
                preset,
                cel_shading: true,
                crease_outlines: false,
                water_fx: false,
                atmosphere_fx: false,
                material_reflections: false,
                linear_texture_filter: false,
                cloud_quality: CloudQuality::Fast,
                texture_pack_strength: 1.0,
                particle_budget_scale: 0.25,
                chunk_uploads_per_frame: 6,
                lod_builds_per_frame: 3,
            },
            GraphicsPreset::Balanced => Self {
                preset,
                cel_shading: true,
                crease_outlines: true,
                water_fx: true,
                atmosphere_fx: false,
                material_reflections: true,
                linear_texture_filter: false,
                cloud_quality: CloudQuality::Fast,
                texture_pack_strength: 1.0,
                particle_budget_scale: 0.60,
                chunk_uploads_per_frame: 12,
                lod_builds_per_frame: 5,
            },
            GraphicsPreset::AetherToon => Self {
                preset,
                cel_shading: true,
                crease_outlines: true,
                water_fx: true,
                atmosphere_fx: true,
                material_reflections: true,
                linear_texture_filter: false,
                cloud_quality: CloudQuality::Fancy,
                texture_pack_strength: 1.0,
                particle_budget_scale: 1.0,
                chunk_uploads_per_frame: 16,
                lod_builds_per_frame: 6,
            },
            GraphicsPreset::Ultra => Self {
                preset,
                cel_shading: true,
                crease_outlines: true,
                water_fx: true,
                atmosphere_fx: true,
                material_reflections: true,
                linear_texture_filter: false,
                cloud_quality: CloudQuality::Fancy,
                texture_pack_strength: 1.0,
                particle_budget_scale: 1.0,
                chunk_uploads_per_frame: 24,
                lod_builds_per_frame: 8,
            },
        }
    }

    /// Resets all settings to the defaults of `preset`.
    pub fn apply_preset(&mut self, preset: GraphicsPreset) {
        *self = Self::from_preset(preset);
    }

    /// Advances to the next [`GraphicsPreset`], applies its defaults, and returns the new preset.
    pub fn cycle_preset(&mut self) -> GraphicsPreset {
        let next = self.preset.next();
        self.apply_preset(next);
        next
    }

    /// Packs settings into a [`GraphicsSettingsUbo`] using default daytime lighting and no LOD fade.
    pub fn to_ubo(&self, atlas_enabled: bool, season_id: u32) -> GraphicsSettingsUbo {
        self.to_ubo_with_lod_fade(atlas_enabled, season_id, None)
    }

    /// Packs settings into a [`GraphicsSettingsUbo`] using default daytime lighting and optional
    /// `(fade_start, fade_end)` block radii for near-to-LOD cross-fading.
    pub fn to_ubo_with_lod_fade(
        &self,
        atlas_enabled: bool,
        season_id: u32,
        lod_fade_radii: Option<(f32, f32)>,
    ) -> GraphicsSettingsUbo {
        let default_lighting = DayNightLightingState::default_daytime(season_id);
        self.to_ubo_with_lighting(atlas_enabled, lod_fade_radii, &default_lighting)
    }

    /// Packs settings, feature bitmask, LOD fade radii, and live [`DayNightLightingState`]
    /// into a GPU-ready [`GraphicsSettingsUbo`].
    pub fn to_ubo_with_lighting(
        &self,
        atlas_enabled: bool,
        lod_fade_radii: Option<(f32, f32)>,
        lighting: &DayNightLightingState,
    ) -> GraphicsSettingsUbo {
        // Feature bitmask layout (must match shader `flags0.y` bit checks):
        // bit 0: cel_shading, bit 1: crease_outlines, bit 2: water_fx, bit 3: atmosphere_fx,
        // bit 4: atlas_enabled, bit 5: rim_light, bits 6..=7: cloud_quality,
        // bit 8: material_reflections, bits 16..=31: world sea level Y for caustics.
        let mut mask = 0_u32;
        if self.cel_shading {
            mask |= 1 << 0;
        }
        if self.crease_outlines {
            mask |= 1 << 1;
        }
        if self.water_fx {
            mask |= 1 << 2;
        }
        if self.atmosphere_fx {
            mask |= 1 << 3;
        }
        if atlas_enabled {
            mask |= 1 << 4;
        }
        if matches!(
            self.preset,
            GraphicsPreset::AetherToon | GraphicsPreset::Ultra
        ) {
            mask |= 1 << 5; // rim light
        }
        // Bits 6..=7: cloud quality (0 = Off, 1 = Fast, 2 = Fancy)
        mask |= (self.cloud_quality.u32_bits() & 3) << 6;
        if self.material_reflections {
            mask |= 1 << 8;
        }
        mask |= lighting.sea_level.min(0xFFFF) << 16;

        let cel_bands = match self.preset {
            GraphicsPreset::Potato => 2,
            GraphicsPreset::Balanced | GraphicsPreset::AetherToon => 3,
            GraphicsPreset::Ultra => 4,
        };

        let vibrance = match self.preset {
            GraphicsPreset::Potato => 1.02,
            GraphicsPreset::Balanced => 1.06,
            GraphicsPreset::AetherToon => 1.13,
            GraphicsPreset::Ultra => 1.17,
        };

        let outline_strength = if self.crease_outlines {
            match self.preset {
                GraphicsPreset::Potato => 0.0,
                GraphicsPreset::Balanced => 0.14,
                GraphicsPreset::AetherToon => 0.20,
                GraphicsPreset::Ultra => 0.24,
            }
        } else {
            0.0
        };

        let water_ripple_scale = if self.water_fx {
            match self.preset {
                GraphicsPreset::Potato => 0.0,
                GraphicsPreset::Balanced => 0.75,
                GraphicsPreset::AetherToon => 1.0,
                GraphicsPreset::Ultra => 1.25,
            }
        } else {
            0.0
        };

        let rim_strength = if (mask & (1 << 5)) != 0 {
            if self.preset == GraphicsPreset::Ultra {
                0.16
            } else {
                0.12
            }
        } else {
            0.0
        };

        // Pack `(fade_start, fade_end)` into two 16-bit unsigned ints (`low = start`, `high = end`)
        // to avoid dedicating extra vec4 slots in the UBO.
        let packed_lod_fade = match lod_fade_radii {
            Some((r_start, r_end)) if r_end > r_start + 0.5 => {
                let rs = (r_start.round().clamp(1.0, 65535.0)) as u32;
                let re = (r_end.round().clamp((rs + 1) as f32, 65535.0)) as u32;
                rs | (re << 16)
            }
            _ => 0,
        };

        let horizon_end = self.preset.default_horizon_blocks();
        GraphicsSettingsUbo {
            flags0: [self.preset.tier_u32(), mask, cel_bands, packed_lod_fade],
            params0: [
                self.texture_pack_strength.clamp(0.0, 1.0),
                vibrance,
                outline_strength,
                water_ripple_scale,
            ],
            sun_dir_warmth: [
                lighting.sun_dir[0],
                lighting.sun_dir[1],
                lighting.sun_dir[2],
                if self.atmosphere_fx {
                    lighting.sun_warmth
                } else {
                    lighting.sun_warmth.min(0.14)
                },
            ],
            ambient_cool_tint: [
                lighting.ambient_cool_rgb[0],
                lighting.ambient_cool_rgb[1],
                lighting.ambient_cool_rgb[2],
                rim_strength,
            ],
            moon_dir_intensity: [
                lighting.moon_dir[0],
                lighting.moon_dir[1],
                lighting.moon_dir[2],
                lighting.moon_intensity,
            ],
            sky_zenith_night: [
                lighting.sky_zenith[0],
                lighting.sky_zenith[1],
                lighting.sky_zenith[2],
                lighting.night_amount,
            ],
            sky_horizon_twilight: [
                lighting.sky_horizon[0],
                lighting.sky_horizon[1],
                lighting.sky_horizon[2],
                lighting.twilight_amount,
            ],
            held_light_pos_radius: lighting.held_light_pos_radius,
            held_light_color_depth: lighting.held_light_color_depth,
            celestial_params: [
                lighting.lunar_phase,
                lighting.star_visibility,
                lighting.weather_dim,
                // Skip directional shadow pass & 2x2 PCF lookups on Potato for integrated-GPU performance.
                if self.preset == GraphicsPreset::Potato {
                    0.0
                } else {
                    lighting.shadow_strength
                },
            ],
            inv_view_proj: lighting.inv_view_proj,
            shadow_view_proj: lighting.shadow_view_proj,
            lod_horizon_params: [horizon_end, horizon_end * 0.72, 0.0, 0.0],
        }
    }
}

/// Width and height (in texels) of the directional shadow depth map.
pub const SHADOW_MAP_RESOLUTION: u32 = 2048;
/// Half-extent (in world blocks) of the orthographic shadow frustum centered on the camera.
pub const SHADOW_ORTHO_HALF_EXTENT: f32 = 144.0;

/// Per-frame computed sky, celestial, shadow, and held-light state for a given time of day and weather.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DayNightLightingState {
    /// Normalized world-space direction toward the sun.
    pub sun_dir: [f32; 3],
    /// Direct sun light intensity (`0.0..=1.0`), attenuated by horizon elevation and overcast level.
    pub sun_intensity: f32,
    /// Warm tint factor applied to sunlit faces, peaking during twilight and warmer seasons.
    pub sun_warmth: f32,
    /// Normalized world-space direction toward the moon (opposite `sun_dir`).
    pub moon_dir: [f32; 3],
    /// Direct moonlight intensity (`0.0..=1.0`), modulated by lunar phase and weather.
    pub moon_intensity: f32,
    /// Linear RGB sky color at the zenith.
    pub sky_zenith: [f32; 3],
    /// Linear RGB sky color at the horizon.
    pub sky_horizon: [f32; 3],
    /// Linear RGB distance fog target color (switches to deep-water tint when submerged).
    pub fog_sky_rgb: [f32; 3],
    /// Linear RGB cool fill/shadow tint for indirect sky bounce.
    pub ambient_cool_rgb: [f32; 3],
    /// Smooth `[0.0, 1.0]` night factor (`1.0` when sun is well below the horizon).
    pub night_amount: f32,
    /// Smooth `[0.0, 1.0]` dawn/dusk twilight factor peaking near the horizon.
    pub twilight_amount: f32,
    /// Normalized 8-day lunar cycle phase in `[0.0, 1.0)`.
    pub lunar_phase: f32,
    /// Starfield visibility `[0.0, 1.0]`, suppressed by daylight and heavy cloud cover.
    pub star_visibility: f32,
    /// Overcast/precipitation dimming factor in `[0.0, 0.88]`.
    pub weather_dim: f32,
    /// Active shadow opacity `[0.0, 1.0]` (fades near horizon transitions and in storms).
    pub shadow_strength: f32,
    /// Normalized direction toward the active shadow caster (sun by day, moon by night).
    pub shadow_dir: [f32; 3],
    /// Combined orthographic light-space `projection * view` matrix for shadow mapping.
    pub shadow_view_proj: [[f32; 4]; 4],
    /// Inverse of the camera's `view_proj` matrix for sky/ray reconstruction in shaders.
    pub inv_view_proj: [[f32; 4]; 4],
    /// `[x, y, z, radius]` of the player's held light source (`radius == 0.0` when inactive).
    pub held_light_pos_radius: [f32; 4],
    /// `[r, g, b, camera_water_depth]` for held-light color and underwater fog/caustics depth.
    pub held_light_color_depth: [f32; 4],
    /// Exponential submerged fog extinction rate driven by the active `WorldFluidDef`.
    pub submerged_fog_rate: f32,
    /// Maximum submerged fog blend clamp driven by the active `WorldFluidDef`.
    pub submerged_fog_max: f32,
    /// World sea level Y coordinate (packed into `flags0.y` bits `16..=31` for underwater caustics).
    pub sea_level: u32,
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
    ]
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl DayNightLightingState {
    /// Returns a clear mid-morning lighting state for `season_id` (useful for previews/defaults).
    pub fn default_daytime(season_id: u32) -> Self {
        Self::compute(
            0.22,
            1,
            0,
            0.0,
            0.0,
            [0.68, 0.84, 1.0],
            season_id,
            [0.0, 268.0, 0.0],
            None,
            None,
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
    }

    /// Computes the full celestial, atmospheric, and shadow-matrix state for the current frame.
    ///
    /// - `day_phase`: normalized time of day (`0.0` = dawn, `0.25` = noon, `0.5` = dusk, `0.75` = midnight).
    /// - `weather_overcast_level`: `0` clear, `1` rain/snow, `2` storm/blizzard/tornado, `3+` hurricane.
    /// - `season_id`: `0` spring, `1` summer, `2` autumn, `3+` winter.
    /// - `held_light`: optional `(world_pos, rgb_color, radius_blocks)` for handheld light sources.
    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        day_phase: f32,
        world_day: u32,
        weather_overcast_level: u8,
        precipitation_intensity: f32,
        lightning_flash: f32,
        weather_sky_tint_rgb: [f32; 3],
        season_id: u32,
        camera_pos: [f32; 3],
        camera_submersion: Option<(engine_core::WorldFluidKind, f32)>,
        held_light: Option<([f32; 3], [f32; 3], f32)>,
        view_proj: [[f32; 4]; 4],
    ) -> Self {
        let phase = day_phase.rem_euclid(1.0);
        let angle = phase * std::f32::consts::TAU;
        // 0.0 = Dawn (+X), 0.25 = Noon (+Y), 0.50 = Dusk (-X), 0.75 = Midnight (-Y)
        let sun_dir =
            crate::math::normalize([angle.cos(), angle.sin(), 0.26 * (angle.cos() * 0.35 + 1.0)]);
        let moon_dir = [-sun_dir[0], -sun_dir[1], -sun_dir[2]];
        let elev = sun_dir[1];

        let day_amount = smoothstep_f32(-0.08, 0.20, elev);
        let night_amount = smoothstep_f32(0.06, -0.18, elev);
        let twilight_amount = (1.0 - (elev / 0.22).abs()).clamp(0.0, 1.0).powf(1.35);

        let weather_dim: f32 = match weather_overcast_level {
            0 => 0.0_f32,
            1 => 0.42_f32, // Rain / Snow
            2 => 0.72_f32, // Thunderstorm / Blizzard / TornadoWarning
            _ => 0.85_f32, // Hurricane
        }
        .max(precipitation_intensity * 0.75)
        .clamp(0.0, 0.88);

        let lunar_phase = ((world_day.saturating_sub(1)) % 8) as f32 / 8.0;
        let moon_fullness = 0.55 + 0.45 * (lunar_phase * std::f32::consts::TAU).cos().abs();
        let moon_up = smoothstep_f32(-0.02, 0.16, moon_dir[1]);
        let moon_intensity = (night_amount * 0.52 + twilight_amount * 0.12)
            * moon_up
            * moon_fullness
            * (1.0 - weather_dim * 0.78);
        let sun_intensity = smoothstep_f32(-0.04, 0.14, elev) * (1.0 - weather_dim * 0.52);

        let (base_day_zenith, base_day_horizon, season_sun_warmth, season_cool_shadow): (
            [f32; 3],
            [f32; 3],
            f32,
            [f32; 3],
        ) = match season_id {
            0 => (
                [0.12, 0.43, 0.88],
                [0.55, 0.78, 0.96],
                0.24,
                [0.34, 0.48, 0.74],
            ),
            1 => (
                [0.10, 0.40, 0.86],
                [0.54, 0.77, 0.95],
                0.28,
                [0.35, 0.50, 0.78],
            ),
            2 => (
                [0.16, 0.40, 0.78],
                [0.72, 0.68, 0.80],
                0.32,
                [0.40, 0.36, 0.64],
            ),
            _ => (
                [0.18, 0.43, 0.80],
                [0.66, 0.78, 0.92],
                0.14,
                [0.38, 0.54, 0.80],
            ),
        };

        let twilight_zenith = [0.18, 0.20, 0.46];
        let twilight_horizon = [0.96, 0.48, 0.28];
        let night_zenith = [0.015, 0.025, 0.068];
        let night_horizon = [0.055, 0.085, 0.175];

        let mut sky_zenith = lerp_rgb(night_zenith, base_day_zenith, day_amount);
        sky_zenith = lerp_rgb(sky_zenith, twilight_zenith, twilight_amount * 0.78);

        let mut sky_horizon = lerp_rgb(night_horizon, base_day_horizon, day_amount);
        sky_horizon = lerp_rgb(sky_horizon, twilight_horizon, twilight_amount * 0.86);

        let storm_overcast_zenith = lerp_rgb(
            [0.04, 0.05, 0.08],
            weather_sky_tint_rgb,
            day_amount.max(0.18),
        );
        let storm_overcast_horizon = lerp_rgb(
            [0.07, 0.09, 0.13],
            weather_sky_tint_rgb,
            day_amount.max(0.22),
        );
        sky_zenith = lerp_rgb(sky_zenith, storm_overcast_zenith, weather_dim);
        sky_horizon = lerp_rgb(sky_horizon, storm_overcast_horizon, weather_dim);

        if lightning_flash > 0.001 {
            let f = lightning_flash.clamp(0.0, 0.5);
            sky_zenith = lerp_rgb(sky_zenith, [0.85, 0.92, 1.0], f);
            sky_horizon = lerp_rgb(sky_horizon, [0.88, 0.94, 1.0], f);
        }

        let (fog_sky_rgb, submerged_fog_rate, submerged_fog_max, encoded_fluid_depth) =
            if let Some((fkind, depth)) = camera_submersion {
                let fdef = fkind.def();
                let encoded = match fkind {
                    engine_core::WorldFluidKind::Water => depth,
                    engine_core::WorldFluidKind::Lava => -depth,
                    engine_core::WorldFluidKind::CrudeOil => -(100.0 + depth),
                };
                (
                    fdef.submerged_fog_rgb(depth),
                    fdef.submerged_fog_rate(depth),
                    fdef.submerged_fog_max,
                    encoded,
                )
            } else {
                (sky_horizon, 0.0, 0.94, 0.0)
            };

        let low_sun_warmth = smoothstep_f32(0.78, 0.14, elev) * day_amount * 0.22;
        let sun_warmth = (season_sun_warmth + low_sun_warmth + twilight_amount * 0.55)
            * (1.0 - night_amount * 0.85);
        let night_cool_shadow = [0.10, 0.15, 0.28];
        let mut ambient_cool_rgb = lerp_rgb(night_cool_shadow, season_cool_shadow, day_amount);
        ambient_cool_rgb = lerp_rgb(ambient_cool_rgb, [0.46, 0.34, 0.52], twilight_amount * 0.55);

        let star_visibility = (night_amount * 1.15 + twilight_amount * 0.35).clamp(0.0, 1.0)
            * (1.0 - weather_dim * 0.92);

        // Choose active shadow caster: Sun during day, Moon during night, fading cleanly near horizon.
        let (shadow_dir, raw_shadow_strength) = if sun_dir[1] >= 0.0 {
            (sun_dir, smoothstep_f32(0.01, 0.16, sun_dir[1]))
        } else {
            (moon_dir, smoothstep_f32(0.01, 0.16, moon_dir[1]) * 0.68)
        };
        let shadow_strength = (raw_shadow_strength * (1.0 - weather_dim * 0.72)).clamp(0.0, 1.0);

        // Snap the orthographic shadow frustum center to discrete shadow-map texel steps
        // along the light's local right/up axes so shadows don't shimmer as the camera moves.
        let up_axis = if shadow_dir[1].abs() > 0.95 {
            [0.0, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let s_axis = crate::math::normalize(crate::math::cross(
            [-shadow_dir[0], -shadow_dir[1], -shadow_dir[2]],
            up_axis,
        ));
        let u_axis = crate::math::cross(s_axis, [-shadow_dir[0], -shadow_dir[1], -shadow_dir[2]]);
        let texel_world = (2.0 * SHADOW_ORTHO_HALF_EXTENT) / (SHADOW_MAP_RESOLUTION as f32);
        let cam_s = crate::math::dot(camera_pos, s_axis);
        let cam_u = crate::math::dot(camera_pos, u_axis);
        let snap_s = (cam_s / texel_world).round() * texel_world;
        let snap_u = (cam_u / texel_world).round() * texel_world;
        let ds = snap_s - cam_s;
        let du = snap_u - cam_u;
        let snapped_center = crate::math::add3(
            camera_pos,
            crate::math::add3(
                crate::math::scale3(s_axis, ds),
                crate::math::scale3(u_axis, du),
            ),
        );
        let light_eye = crate::math::add3(snapped_center, crate::math::scale3(shadow_dir, 320.0));
        let light_view = crate::math::look_at_dir_rh(
            light_eye,
            [-shadow_dir[0], -shadow_dir[1], -shadow_dir[2]],
            up_axis,
        );
        let light_proj = crate::math::ortho_vulkan_rh_zo(
            -SHADOW_ORTHO_HALF_EXTENT,
            SHADOW_ORTHO_HALF_EXTENT,
            -SHADOW_ORTHO_HALF_EXTENT,
            SHADOW_ORTHO_HALF_EXTENT,
            0.5,
            640.0,
        );
        let shadow_view_proj = crate::math::mul_mat4(light_proj, light_view);
        let inv_view_proj = crate::math::sky_ray_matrix_from_view_proj(view_proj);

        let (held_light_pos_radius, held_light_color_depth) =
            if let Some((pos, col, rad)) = held_light {
                (
                    [pos[0], pos[1], pos[2], rad],
                    [col[0], col[1], col[2], encoded_fluid_depth],
                )
            } else {
                ([0.0, 0.0, 0.0, 0.0], [1.0, 0.78, 0.44, encoded_fluid_depth])
            };

        Self {
            sun_dir,
            sun_intensity,
            sun_warmth,
            moon_dir,
            moon_intensity,
            sky_zenith,
            sky_horizon,
            fog_sky_rgb,
            ambient_cool_rgb,
            night_amount,
            twilight_amount,
            lunar_phase,
            star_visibility,
            weather_dim,
            shadow_strength,
            shadow_dir,
            shadow_view_proj,
            inv_view_proj,
            held_light_pos_radius,
            held_light_color_depth,
            submerged_fog_rate,
            submerged_fog_max,
            sea_level: 256,
        }
    }

    /// Same as [`Self::compute`], but builds `shadow_view_proj` with Metal Y-up clip space
    /// (`ortho_metal_rh_zo`) so Metal shadow-map rendering and sampling match without Y-inversion.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_metal(
        day_phase: f32,
        world_day: u32,
        weather_overcast_level: u8,
        precipitation_intensity: f32,
        lightning_flash: f32,
        weather_sky_tint_rgb: [f32; 3],
        season_id: u32,
        camera_pos: [f32; 3],
        camera_submersion: Option<(engine_core::WorldFluidKind, f32)>,
        held_light: Option<([f32; 3], [f32; 3], f32)>,
        view_proj_metal: [[f32; 4]; 4],
    ) -> Self {
        let mut s = Self::compute(
            day_phase,
            world_day,
            weather_overcast_level,
            precipitation_intensity,
            lightning_flash,
            weather_sky_tint_rgb,
            season_id,
            camera_pos,
            camera_submersion,
            held_light,
            view_proj_metal,
        );
        // Symmetric ortho (-H..+H): Metal Y-up negates row 1 relative to Vulkan Y-down.
        for col in &mut s.shadow_view_proj {
            col[1] = -col[1];
        }
        s
    }
}

/// GPU uniform buffer uploaded each frame to drive voxel, water, sky, and shadow shaders.
///
/// Layout is `#[repr(C)]` and strictly 304 bytes to match the Vulkan `std140` uniform block.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphicsSettingsUbo {
    /// `[quality_tier, feature_mask, cel_bands, packed_lod_fade_radii]`
    pub flags0: [u32; 4],
    /// `[tex_blend, vibrance, outline_strength, water_ripple_scale]`
    pub params0: [f32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, sun_warmth]`
    pub sun_dir_warmth: [f32; 4],
    /// `[cool_shadow.r, cool_shadow.g, cool_shadow.b, rim_strength]`
    pub ambient_cool_tint: [f32; 4],
    /// `[moon_dir.x, moon_dir.y, moon_dir.z, moon_intensity]`
    pub moon_dir_intensity: [f32; 4],
    /// `[sky_zenith.r, sky_zenith.g, sky_zenith.b, night_amount]`
    pub sky_zenith_night: [f32; 4],
    /// `[sky_horizon.r, sky_horizon.g, sky_horizon.b, twilight_amount]`
    pub sky_horizon_twilight: [f32; 4],
    /// `[held_pos.x, held_pos.y, held_pos.z, held_radius]`
    pub held_light_pos_radius: [f32; 4],
    /// `[held_color.r, held_color.g, held_color.b, camera_water_depth]`
    pub held_light_color_depth: [f32; 4],
    /// `[lunar_phase, star_visibility, weather_dim, shadow_strength]`
    pub celestial_params: [f32; 4],
    /// Inverse camera `view_proj` matrix for world-space reconstruction in sky/post passes.
    pub inv_view_proj: [[f32; 4]; 4],
    /// Directional shadow caster `projection * view` matrix.
    pub shadow_view_proj: [[f32; 4]; 4],
    /// `[horizon_end_blocks, horizon_fade_start_blocks, 0.0, 0.0]`
    pub lod_horizon_params: [f32; 4],
}

const _: () = assert!(size_of::<GraphicsSettingsUbo>() == 304);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_to_potato_and_ratchets_up_cleanly() {
        let def = GraphicsSettings::default();
        assert_eq!(def.preset, GraphicsPreset::Potato);
        assert!(!def.crease_outlines);
        assert!(!def.water_fx);
        assert!(!def.atmosphere_fx);
        assert!(!def.material_reflections);
        assert!(def.particle_budget_scale <= 0.30);

        let potato_ubo = def.to_ubo(true, 0);
        assert_eq!(potato_ubo.flags0[0], 0);
        assert_eq!(potato_ubo.flags0[2], 2);

        let mut ratchet = def;
        ratchet.apply_preset(GraphicsPreset::AetherToon);
        assert!(ratchet.cel_shading);
        assert!(ratchet.crease_outlines);
        assert!(ratchet.water_fx);
        assert!(ratchet.atmosphere_fx);
        assert!(ratchet.material_reflections);
        assert_eq!(ratchet.particle_budget_scale, 1.0);
        let toon_ubo = ratchet.to_ubo(true, 2);
        assert_eq!(toon_ubo.flags0[0], 2);
        assert_eq!(toon_ubo.flags0[2], 3);
        assert!(toon_ubo.params0[1] > 1.1);
        assert!(toon_ubo.ambient_cool_tint[3] > 0.1);
    }

    #[test]
    fn day_night_lighting_orbits_sun_moon_casts_shadows_and_tracks_held_light() {
        let cam = crate::math::Camera::default();
        let vp = cam.view_proj(16.0 / 9.0);
        let noon = DayNightLightingState::compute(
            0.25,
            1,
            0,
            0.0,
            0.0,
            [0.68, 0.84, 1.0],
            0,
            cam.pos,
            None,
            Some(([1.0, 270.0, -9.0], [1.0, 0.8, 0.4], 14.0)),
            vp,
        );
        assert!(noon.sun_dir[1] > 0.9, "noon sun should be high");
        assert!(noon.moon_dir[1] < -0.9, "noon moon should be below horizon");
        assert!(noon.night_amount < 0.05);
        assert!(noon.star_visibility < 0.05);
        assert!(noon.shadow_strength > 0.9);
        assert_eq!(noon.held_light_pos_radius[3], 14.0);

        let midnight = DayNightLightingState::compute(
            0.75,
            3,
            0,
            0.0,
            0.0,
            [0.68, 0.84, 1.0],
            0,
            cam.pos,
            None,
            None,
            vp,
        );
        assert!(midnight.sun_dir[1] < -0.9);
        assert!(midnight.moon_dir[1] > 0.9);
        assert!(midnight.night_amount > 0.95);
        assert!(midnight.star_visibility > 0.9);
        assert!(midnight.moon_intensity > 0.25);
        assert!(
            midnight.shadow_strength > 0.4,
            "moon should cast softer night shadows"
        );
        assert!(midnight.sky_zenith[2] < noon.sky_zenith[2]);

        let deep_ocean = DayNightLightingState::compute(
            0.25,
            1,
            0,
            0.0,
            0.0,
            [0.68, 0.84, 1.0],
            0,
            cam.pos,
            Some((engine_core::WorldFluidKind::Water, 12.0)),
            None,
            vp,
        );
        assert!(deep_ocean.fog_sky_rgb[2] < 0.25);
        assert_eq!(deep_ocean.held_light_color_depth[3], 12.0);
    }

    #[test]
    fn ubo_packs_sea_level_without_disturbing_feature_flags() {
        assert_eq!(size_of::<GraphicsSettingsUbo>(), 304);
        let settings = GraphicsSettings::from_preset(GraphicsPreset::Ultra);
        let mut lighting = DayNightLightingState::default_daytime(0);
        lighting.sea_level = 1024;
        let ubo = settings.to_ubo_with_lighting(true, None, &lighting);
        assert_eq!(ubo.flags0[1] >> 16, 1024);
        assert_ne!(ubo.flags0[1] & 1, 0, "cel_shading bit must remain set");
        assert_ne!(
            ubo.flags0[1] & (1 << 4),
            0,
            "atlas_enabled bit must remain set"
        );
        assert_ne!(
            ubo.flags0[1] & (1 << 8),
            0,
            "material_reflections bit must remain set"
        );
    }
}
