//! Multiblock Crucible Foundry and molten metal casting simulation for Aetherwork.
//!
//! Inspired by multiblock smeltery mechanics while keeping all names, recipes, and
//! progression original to Aetherwork's clockwork-solarpunk identity:
//! - [`MoltenMetal`] — 15 liquid metals, fluxes, and alloys (`Copper`, `Zinc`, `Tin`, `Iron`,
//!   `Gold`, `Silver`, `Lead`, `Aluminum`, `Carbon`, `Bronze`, `Brass`, `Steel`, `Electrum`,
//!   `AetherFlux`, `Aetherium`), with properties backed by `crate::materials::MATERIAL_DEFS`.
//! - [`CrucibleFoundry`] — rectangular `2×2×2..=4×4×4` Refractory Brick multiblock
//!   with a Crucible Core controller that melts ores (2× ingot yield), mixes alloys
//!   automatically, and feeds adjacent Pour Spouts.
//! - [`CastingStation`] — Casting Table (`144 mB` = 1 ingot) and Casting Basin
//!   (`1,296 mB` = 9 ingots) that cool molten metal into solid items.

use crate::BlockPos;
use serde::{Deserialize, Serialize};

/// Millibuckets corresponding to 1 standard metal ingot.
pub const MB_PER_INGOT: f32 = 144.0;
/// Millibuckets corresponding to 1 full metal block / basin batch (`9` ingots).
pub const MB_PER_BASIN_BATCH: f32 = MB_PER_INGOT * 9.0;

/// Liquid metals, fluxes, and alloys processed inside a [`CrucibleFoundry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MoltenMetal {
    Copper,
    Zinc,
    Tin,
    Iron,
    Gold,
    Silver,
    Lead,
    Aluminum,
    Carbon,
    Bronze,
    Brass,
    Steel,
    Electrum,
    AetherFlux,
    Aetherium,
}

impl MoltenMetal {
    /// Display name shown in WAILA and player banners.
    #[inline]
    pub const fn label(self) -> &'static str {
        match crate::materials::material_def_for_molten(self).molten_label {
            Some(label) => label,
            None => "MOLTEN METAL",
        }
    }

    /// RGB swatch (`0..=255`) for 3D molten liquid rendering.
    #[inline]
    pub const fn color_rgb(self) -> [u8; 3] {
        crate::materials::material_def_for_molten(self).molten_color_rgb
    }

    /// Item ID produced when solidified on a Casting Table or Basin.
    #[inline]
    pub const fn ingot_item_id(self) -> &'static str {
        crate::materials::material_def_for_molten(self).ingot_item_id
    }

    /// Minimum foundry temperature (°C) required to melt this material.
    #[inline]
    pub const fn melting_temp_c(self) -> f32 {
        match crate::materials::material_def_for_molten(self).melting_temp_c {
            Some(temp) => temp,
            None => 400.0,
        }
    }

    /// Resolves a meltable item ID to `(metal, yield_mb)`.
    /// Raw ores yield `2×` ingots (`288 mB`); dusts/ingots/crystals yield `1×` (`144 mB`).
    pub fn from_input_item(item_id: &str) -> Option<(Self, f32)> {
        crate::materials::resolve_foundry_input(item_id)
    }
}

/// Fuel value in seconds for items inserted into a [`CrucibleFoundry`].
pub fn foundry_fuel_secs(item_id: &str) -> Option<f32> {
    match item_id {
        "aetherwork:aether_coal" => Some(90.0),
        "aetherwork:liquid_fuel_canister" => Some(180.0),
        "aetherwork:refined_fuel_canister" => Some(360.0),
        "aetherwork:lava_canister" => Some(480.0),
        "aetherwork:naphtha_solvent" => Some(240.0),
        "aetherwork:bitumen_pitch" => Some(95.0),
        "aetherwork:crude_oil_canister" => Some(110.0),
        "aetherwork:timber_log" | "aetherwork:redwood_log" => Some(30.0),
        "aetherwork:timber_plank" => Some(15.0),
        _ => None,
    }
}

/// A queued solid item currently melting inside a [`CrucibleFoundry`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeltJob {
    pub metal: MoltenMetal,
    pub yield_mb: f32,
    /// `0.0..=1.0` melting completion.
    pub progress: f32,
}

/// Multiblock Refractory Brick foundry (`2×2×2..=4×4×4`) controlled by a Crucible Core.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrucibleFoundry {
    pub id: String,
    pub controller: BlockPos,
    pub min_corner: BlockPos,
    pub max_corner: BlockPos,
    pub volume_blocks: u32,
    pub fuel_secs: f32,
    pub current_temp_c: f32,
    pub max_molten_mb: f32,
    /// Stored liquid metals (ordered list for deterministic serialization).
    #[serde(default)]
    pub molten: Vec<(MoltenMetal, f32)>,
    /// Queued solid items currently melting.
    #[serde(default)]
    pub melt_queue: Vec<MeltJob>,
}

impl CrucibleFoundry {
    pub const MIN_VOLUME: u32 = 8;
    pub const MAX_VOLUME: u32 = 64;
    pub const MAX_QUEUE: usize = 16;
    pub const MAX_FUEL_SECS: f32 = 1_200.0;

    pub fn new(
        id: impl Into<String>,
        controller: BlockPos,
        min_corner: BlockPos,
        max_corner: BlockPos,
        volume_blocks: u32,
    ) -> Self {
        let mut f = Self {
            id: id.into(),
            controller,
            min_corner,
            max_corner,
            volume_blocks: 0,
            fuel_secs: 0.0,
            current_temp_c: 20.0,
            max_molten_mb: 4_000.0,
            molten: Vec::new(),
            melt_queue: Vec::new(),
        };
        f.update_bounds(min_corner, max_corner, volume_blocks);
        f
    }

    pub fn update_bounds(
        &mut self,
        min_corner: BlockPos,
        max_corner: BlockPos,
        volume_blocks: u32,
    ) {
        self.min_corner = min_corner;
        self.max_corner = max_corner;
        self.volume_blocks = volume_blocks;
        self.max_molten_mb = 4_000.0 * self.size_scale();
    }

    /// Size multiplier (`1.0` at `2×2×2` = 8 blocks, up to `8.0` at `4×4×4` = 64 blocks).
    #[inline]
    pub fn size_scale(&self) -> f32 {
        (self.volume_blocks.max(Self::MIN_VOLUME) as f32) / 8.0
    }

    #[inline]
    pub fn is_valid_structure(&self) -> bool {
        self.volume_blocks >= Self::MIN_VOLUME && self.volume_blocks <= Self::MAX_VOLUME
    }

    #[inline]
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        pos.x >= self.min_corner.x
            && pos.x <= self.max_corner.x
            && pos.y >= self.min_corner.y
            && pos.y <= self.max_corner.y
            && pos.z >= self.min_corner.z
            && pos.z <= self.max_corner.z
    }

    /// True if `pos` is directly face-adjacent to any block of this foundry's outer shell.
    pub fn is_face_adjacent(&self, pos: BlockPos) -> bool {
        if !self.is_valid_structure() || self.contains_pos(pos) {
            return false;
        }
        let faces = ((pos.x < self.min_corner.x || pos.x > self.max_corner.x) as u8)
            + ((pos.y < self.min_corner.y || pos.y > self.max_corner.y) as u8)
            + ((pos.z < self.min_corner.z || pos.z > self.max_corner.z) as u8);
        faces == 1
            && pos.x >= self.min_corner.x - 1
            && pos.x <= self.max_corner.x + 1
            && pos.y >= self.min_corner.y - 1
            && pos.y <= self.max_corner.y + 1
            && pos.z >= self.min_corner.z - 1
            && pos.z <= self.max_corner.z + 1
    }

    /// Peak operating temperature in °C (scales from `650°C` at `2×2×2` to `1,000°C` at `4×4×4`).
    #[inline]
    pub fn max_temp_c(&self) -> f32 {
        600.0 + 50.0 * self.size_scale()
    }

    /// Total liquid metal currently stored inside the crucible.
    pub fn total_molten_mb(&self) -> f32 {
        self.molten.iter().map(|(_, amt)| *amt).sum()
    }

    pub fn molten_amount(&self, metal: MoltenMetal) -> f32 {
        self.molten
            .iter()
            .find(|(m, _)| *m == metal)
            .map(|(_, amt)| *amt)
            .unwrap_or(0.0)
    }

    /// Adds molten metal up to remaining capacity. Returns accepted mB.
    pub fn add_molten(&mut self, metal: MoltenMetal, amount_mb: f32) -> f32 {
        if amount_mb <= 0.0 {
            return 0.0;
        }
        let room = (self.max_molten_mb - self.total_molten_mb()).max(0.0);
        let add = amount_mb.min(room);
        if add <= 0.0 {
            return 0.0;
        }
        if let Some((_, existing)) = self.molten.iter_mut().find(|(m, _)| *m == metal) {
            *existing += add;
        } else {
            self.molten.push((metal, add));
        }
        add
    }

    /// Removes up to `amount_mb` of `metal`. Returns removed mB.
    pub fn take_molten(&mut self, metal: MoltenMetal, amount_mb: f32) -> f32 {
        if amount_mb <= 0.0 {
            return 0.0;
        }
        let mut taken = 0.0;
        if let Some(pos) = self.molten.iter().position(|(m, _)| *m == metal) {
            let take = self.molten[pos].1.min(amount_mb);
            self.molten[pos].1 -= take;
            taken = take;
            if self.molten[pos].1 <= 0.01 {
                self.molten.remove(pos);
            }
        }
        taken
    }

    /// Liquid fuel input port: lower `-X` face at `(min_x - 1, min_y, max_z)`.
    #[inline]
    pub fn is_fuel_port_neighbor(&self, nb: BlockPos) -> bool {
        self.is_valid_structure()
            && nb
                == BlockPos {
                    x: self.min_corner.x - 1,
                    y: self.min_corner.y,
                    z: self.max_corner.z,
                }
    }

    /// Primary molten metal (first stored metal with at least `min_mb` available).
    pub fn primary_metal(&self, min_mb: f32) -> Option<MoltenMetal> {
        self.molten
            .iter()
            .find(|(_, amt)| *amt >= min_mb)
            .map(|(m, _)| *m)
    }

    /// First stored molten metal with at least `min_mb` available that satisfies `pred`.
    pub fn primary_metal_matching(
        &self,
        min_mb: f32,
        mut pred: impl FnMut(MoltenMetal) -> bool,
    ) -> Option<MoltenMetal> {
        self.molten
            .iter()
            .find(|(m, amt)| *amt >= min_mb && pred(*m))
            .map(|(m, _)| *m)
    }

    /// Advances fuel burning, temperature, ore melting, and automatic molten alloying.
    pub fn step_tick(&mut self, dt_sec: f32) {
        if !self.is_valid_structure() {
            self.current_temp_c = (self.current_temp_c - dt_sec * 18.0).max(20.0);
            return;
        }
        let scale = self.size_scale();
        if self.fuel_secs > 0.0 {
            self.fuel_secs = (self.fuel_secs - dt_sec).max(0.0);
            let max_t = self.max_temp_c();
            self.current_temp_c = (self.current_temp_c + dt_sec * (32.0 + 10.0 * scale)).min(max_t);
        } else {
            self.current_temp_c = (self.current_temp_c - dt_sec * 12.0).max(20.0);
        }

        // Melt queued items when temperature exceeds the metal's melting point.
        // Hold finished jobs at `1.0` when there is not enough room instead of discarding metal.
        let speed_mult = 0.35 + 0.15 * scale;
        let mut avail_room = (self.max_molten_mb - self.total_molten_mb()).max(0.0);
        let mut finished = Vec::new();
        for (idx, job) in self.melt_queue.iter_mut().enumerate() {
            if self.current_temp_c >= job.metal.melting_temp_c() {
                if job.progress < 1.0 {
                    job.progress = (job.progress + dt_sec * speed_mult).min(1.0);
                }
                if job.progress >= 1.0 && avail_room + 0.01 >= job.yield_mb {
                    avail_room = (avail_room - job.yield_mb).max(0.0);
                    finished.push(idx);
                }
            }
        }
        for idx in finished.into_iter().rev() {
            let job = self.melt_queue.remove(idx);
            let _ = self.add_molten(job.metal, job.yield_mb);
        }

        // Automatic alloying inside the heated crucible:
        // 1) Copper + Tin -> 2x Bronze (at >= 400°C)
        if self.current_temp_c >= 400.0 {
            let pair = self
                .molten_amount(MoltenMetal::Copper)
                .min(self.molten_amount(MoltenMetal::Tin))
                .min(MB_PER_INGOT * 0.5);
            if pair > 1.0 {
                self.take_molten(MoltenMetal::Copper, pair);
                self.take_molten(MoltenMetal::Tin, pair);
                self.add_molten(MoltenMetal::Bronze, pair * 2.0);
            }
        }
        // 2) Copper + Zinc -> 2x Brass (at >= 420°C)
        if self.current_temp_c >= 420.0 {
            let pair = self
                .molten_amount(MoltenMetal::Copper)
                .min(self.molten_amount(MoltenMetal::Zinc))
                .min(MB_PER_INGOT * 0.5);
            if pair > 1.0 {
                self.take_molten(MoltenMetal::Copper, pair);
                self.take_molten(MoltenMetal::Zinc, pair);
                self.add_molten(MoltenMetal::Brass, pair * 2.0);
            }
        }
        // 3) Gold + Silver -> 2x Electrum (at >= 460°C)
        if self.current_temp_c >= 460.0 {
            let pair = self
                .molten_amount(MoltenMetal::Gold)
                .min(self.molten_amount(MoltenMetal::Silver))
                .min(MB_PER_INGOT * 0.5);
            if pair > 1.0 {
                self.take_molten(MoltenMetal::Gold, pair);
                self.take_molten(MoltenMetal::Silver, pair);
                self.add_molten(MoltenMetal::Electrum, pair * 2.0);
            }
        }
        // 4) Iron + Carbon (from Coal Dust) -> 2x Steel (at >= 560°C)
        if self.current_temp_c >= 560.0 {
            let pair = self
                .molten_amount(MoltenMetal::Iron)
                .min(self.molten_amount(MoltenMetal::Carbon))
                .min(MB_PER_INGOT * 0.5);
            if pair > 1.0 {
                self.take_molten(MoltenMetal::Iron, pair);
                self.take_molten(MoltenMetal::Carbon, pair);
                self.add_molten(MoltenMetal::Steel, pair * 2.0);
            }
        }
        // 5) Brass + Aether Flux -> 2x Aetherium (at >= 650°C)
        if self.current_temp_c >= 650.0 {
            let pair = self
                .molten_amount(MoltenMetal::Brass)
                .min(self.molten_amount(MoltenMetal::AetherFlux))
                .min(MB_PER_INGOT * 0.5);
            if pair > 1.0 {
                self.take_molten(MoltenMetal::Brass, pair);
                self.take_molten(MoltenMetal::AetherFlux, pair);
                self.add_molten(MoltenMetal::Aetherium, pair * 2.0);
            }
        }
    }

    /// Compact summary of stored metals for WAILA/notifications.
    pub fn molten_summary(&self) -> String {
        if self.molten.is_empty() {
            return "EMPTY".into();
        }
        self.molten
            .iter()
            .map(|(m, amt)| {
                let short = match m {
                    MoltenMetal::Copper => "Cu",
                    MoltenMetal::Zinc => "Zn",
                    MoltenMetal::Tin => "Sn",
                    MoltenMetal::Iron => "Fe",
                    MoltenMetal::Gold => "Au",
                    MoltenMetal::Silver => "Ag",
                    MoltenMetal::Lead => "Pb",
                    MoltenMetal::Aluminum => "Al",
                    MoltenMetal::Carbon => "C",
                    MoltenMetal::Bronze => "Bz",
                    MoltenMetal::Brass => "Br",
                    MoltenMetal::Steel => "St",
                    MoltenMetal::Electrum => "El",
                    MoltenMetal::AetherFlux => "AF",
                    MoltenMetal::Aetherium => "At",
                };
                format!("{short}:{:.0}", amt)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Casting Table (`144 mB` ingot mold or reusable Brass Pattern part mold)
/// or Casting Basin (`1,296 mB` 9× batch mold).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CastingStation {
    pub id: String,
    pub pos: BlockPos,
    pub is_basin: bool,
    pub metal: Option<MoltenMetal>,
    pub amount_mb: f32,
    pub capacity_mb: f32,
    /// `0.0..=1.0` cooling progress toward solidification.
    pub cool_progress: f32,
    /// Solidified item ready to collect `(item_id, count)`.
    pub output_item: Option<(String, u32)>,
    /// Optional reusable Brass Pattern installed on a Casting Table.
    #[serde(default)]
    pub mold: Option<crate::tools::ToolPartKind>,
}

impl CastingStation {
    pub fn new(id: impl Into<String>, pos: BlockPos, is_basin: bool) -> Self {
        Self {
            id: id.into(),
            pos,
            is_basin,
            metal: None,
            amount_mb: 0.0,
            capacity_mb: if is_basin {
                MB_PER_BASIN_BATCH
            } else {
                MB_PER_INGOT
            },
            cool_progress: 0.0,
            output_item: None,
            mold: None,
        }
    }

    /// Installs or clears a reusable Brass Pattern mold on a Casting Table (no-op on basins).
    pub fn set_mold(&mut self, mold: Option<crate::tools::ToolPartKind>) {
        if self.is_basin {
            return;
        }
        self.mold = mold;
        self.capacity_mb = mold.map(|m| m.mb_cost()).unwrap_or(MB_PER_INGOT);
    }

    /// Pours molten metal from a foundry into this mold. Returns accepted mB.
    pub fn try_pour(&mut self, metal: MoltenMetal, available_mb: f32) -> f32 {
        if self.output_item.is_some() || available_mb <= 0.0 {
            return 0.0;
        }
        if self.mold.is_some() && crate::tools::ToolMaterial::from_molten(metal).is_none() {
            return 0.0;
        }
        if let Some(existing) = self.metal {
            if existing != metal && self.amount_mb > 0.1 {
                return 0.0;
            }
        }
        let room = (self.capacity_mb - self.amount_mb).max(0.0);
        let poured = available_mb.min(room);
        if poured > 0.0 {
            self.metal = Some(metal);
            self.amount_mb += poured;
            self.cool_progress = 0.0;
        }
        poured
    }

    /// Cools filled molten metal until it solidifies into `output_item`.
    pub fn step_tick(&mut self, dt_sec: f32) {
        if self.output_item.is_some() {
            return;
        }
        let Some(metal) = self.metal else {
            return;
        };
        if self.amount_mb + 0.5 < self.capacity_mb {
            return;
        }
        let cool_rate = if self.is_basin { 0.22 } else { 0.45 };
        self.cool_progress = (self.cool_progress + dt_sec * cool_rate).min(1.0);
        if self.cool_progress >= 1.0 {
            if !self.is_basin {
                if let Some(mold) = self.mold {
                    let out_id = match crate::tools::ToolMaterial::from_molten(metal) {
                        Some(mat) => crate::tools::encode_tool_part(mold, mat),
                        None => metal.ingot_item_id().to_string(),
                    };
                    self.output_item = Some((out_id, 1));
                } else {
                    self.output_item = Some((metal.ingot_item_id().to_string(), 1));
                }
            } else {
                self.output_item = Some((metal.ingot_item_id().to_string(), 9));
            }
            self.metal = None;
            self.amount_mb = 0.0;
            self.cool_progress = 0.0;
        }
    }
}
