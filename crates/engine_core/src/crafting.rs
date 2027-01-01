//! Crafting stations, station access gating, recipe execution, crafting queue, and 3×3 grid matching.
//!
//! This module is part of `engine_core` and provides:
//! - [`CraftingStation`] & [`StationAccess`]: maps recipe `machine_id`s, placed world blocks,
//!   and portable inventory items to station permissions.
//! - Direct & queued recipe execution ([`execute_recipe_immediate`], [`enqueue_craft_job`],
//!   [`step_crafting_queue`]): consumes inputs up-front from [`PlayerInventory::slots`], pre-rolls
//!   probabilistic outputs via `rng_roll`, and grants outputs either immediately or once
//!   [`CraftingQueueJob::ticks_remaining`] reaches `0`.
//! - 3×3 crafting grid matching ([`match_crafting_grid`], [`execute_grid_craft`],
//!   [`load_recipe_to_grid`]):
//!   - **Priority 1 (Shaped)**: normalizes the non-empty bounding box of `craft_grid` and matches
//!     against canonical tight-bounded patterns in `shaped_patterns_for_recipe`.
//!   - **Priority 2 (Shapeless)**: matches total ingredient counts across `craft_grid` without
//!     stray items, ranking candidates by `(station_ok << 2) | (exact_count_match << 1) | is_hand`.
//! - [`default_recipes`]: the built-in recipe catalog across all six stations.

use crate::{
    item_display_name, ItemStack, PlayerInventory, CRAFT_GRID_SLOTS, CRAFT_GRID_SLOT_BASE,
};
use content_loader::{RecipeDefPack, RecipeIngredientPack, RecipeOutputPack};
use serde::{Deserialize, Serialize};

/// Crafting station tiers and specialized machines supported by `engine_core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CraftingStation {
    /// Bare-handed crafting available anywhere (2×2 grid / instant hand recipes).
    Hand,
    /// General workshop crafting (Workbench block or Portable Workbench).
    FieldBench,
    /// Grinding and milling station (Millstone block or Portable Millstone).
    Millstone,
    /// Fiber weaving and pressing station (Loom block or Portable Loom).
    LoomPress,
    /// Liquid/paste blending and terrain culturing (Mixer Vat block or Portable Mixer Vat).
    MixerVat,
    /// High-temperature smelting and alloying (Arc Furnace block or Portable Furnace).
    ArcSmelter,
}

impl CraftingStation {
    /// All crafting stations in canonical progression order.
    pub const ALL: [CraftingStation; 6] = [
        CraftingStation::Hand,
        CraftingStation::FieldBench,
        CraftingStation::Millstone,
        CraftingStation::LoomPress,
        CraftingStation::MixerVat,
        CraftingStation::ArcSmelter,
    ];

    /// Returns the namespaced `machine_id` string used in [`RecipeDefPack::machine_id`].
    pub fn machine_id(self) -> &'static str {
        match self {
            CraftingStation::Hand => "aetherwork:hand",
            CraftingStation::FieldBench => "aetherwork:field_bench",
            CraftingStation::Millstone => "aetherwork:millstone",
            CraftingStation::LoomPress => "aetherwork:loom_press",
            CraftingStation::MixerVat => "aetherwork:mixer_vat",
            CraftingStation::ArcSmelter => "aetherwork:arc_smelter",
        }
    }

    /// Returns the human-readable station name for UI headers and tooltips.
    pub fn display_name(self) -> &'static str {
        match self {
            CraftingStation::Hand => "Hand Crafting",
            CraftingStation::FieldBench => "Field Bench",
            CraftingStation::Millstone => "Millstone",
            CraftingStation::LoomPress => "Loom Press",
            CraftingStation::MixerVat => "Mixer Vat",
            CraftingStation::ArcSmelter => "Arc Smelter",
        }
    }

    /// Returns a short uppercase badge tag for compact recipe list rows.
    pub fn short_tag(self) -> &'static str {
        match self {
            CraftingStation::Hand => "HAND",
            CraftingStation::FieldBench => "BENCH",
            CraftingStation::Millstone => "MILL",
            CraftingStation::LoomPress => "LOOM",
            CraftingStation::MixerVat => "MIXER",
            CraftingStation::ArcSmelter => "SMELT",
        }
    }

    /// Returns `true` if this station requires a placed block or portable item (i.e. not [`CraftingStation::Hand`]).
    pub fn requires_workbench(self) -> bool {
        !matches!(self, CraftingStation::Hand)
    }

    /// Returns the placed world block ID that grants access to this station, or `None` for [`CraftingStation::Hand`].
    pub fn block_id(self) -> Option<u16> {
        match self {
            CraftingStation::Hand => None,
            CraftingStation::FieldBench => Some(crate::BLOCK_WORKBENCH),
            CraftingStation::Millstone => Some(crate::BLOCK_MILLSTONE),
            CraftingStation::LoomPress => Some(crate::BLOCK_LOOM),
            CraftingStation::MixerVat => Some(crate::BLOCK_MIXER_VAT),
            CraftingStation::ArcSmelter => Some(crate::BLOCK_FURNACE),
        }
    }

    /// Returns the portable inventory `item_id` that unlocks this station anywhere, or `None` for [`CraftingStation::Hand`].
    pub fn portable_item_id(self) -> Option<&'static str> {
        match self {
            CraftingStation::Hand => None,
            CraftingStation::FieldBench => Some("aetherwork:portable_workbench"),
            CraftingStation::Millstone => Some("aetherwork:portable_millstone"),
            CraftingStation::LoomPress => Some("aetherwork:portable_loom"),
            CraftingStation::MixerVat => Some("aetherwork:portable_mixer_vat"),
            CraftingStation::ArcSmelter => Some("aetherwork:portable_furnace"),
        }
    }

    /// Returns a player-facing hint explaining how to unlock this station.
    pub fn required_hint(self) -> &'static str {
        match self {
            CraftingStation::Hand => "Hand Crafting",
            CraftingStation::FieldBench => {
                "Requires a placed Workbench nearby or Portable Workbench in your inventory"
            }
            CraftingStation::Millstone => {
                "Requires a placed Millstone nearby or Portable Millstone in your inventory"
            }
            CraftingStation::LoomPress => {
                "Requires a placed Loom nearby or Portable Loom in your inventory"
            }
            CraftingStation::MixerVat => {
                "Requires a placed Mixer Vat nearby or Portable Mixer Vat in your inventory"
            }
            CraftingStation::ArcSmelter => {
                "Requires a placed Arc Furnace nearby or Portable Furnace in your inventory"
            }
        }
    }

    /// Maps a placed world `block_id` to its [`CraftingStation`], if it is a crafting station block.
    pub fn from_block_id(block_id: u16) -> Option<Self> {
        match block_id {
            crate::BLOCK_WORKBENCH => Some(CraftingStation::FieldBench),
            crate::BLOCK_MILLSTONE => Some(CraftingStation::Millstone),
            crate::BLOCK_LOOM => Some(CraftingStation::LoomPress),
            crate::BLOCK_MIXER_VAT => Some(CraftingStation::MixerVat),
            crate::BLOCK_FURNACE => Some(CraftingStation::ArcSmelter),
            _ => None,
        }
    }

    /// Maps a portable station `item_id` to the [`CraftingStation`] it unlocks.
    pub fn from_portable_item_id(item_id: &str) -> Option<Self> {
        match item_id {
            "aetherwork:portable_workbench" => Some(CraftingStation::FieldBench),
            "aetherwork:portable_millstone" => Some(CraftingStation::Millstone),
            "aetherwork:portable_loom" => Some(CraftingStation::LoomPress),
            "aetherwork:portable_mixer_vat" => Some(CraftingStation::MixerVat),
            "aetherwork:portable_furnace" => Some(CraftingStation::ArcSmelter),
            _ => None,
        }
    }

    /// Maps a recipe `machine_id` to its [`CraftingStation`], accepting `"aetherwork:workbench"`
    /// and legacy `"aetherwork:steam_assembler"` as aliases for [`CraftingStation::FieldBench`].
    pub fn from_machine_id(id: &str) -> Option<Self> {
        match id {
            "aetherwork:hand" => Some(CraftingStation::Hand),
            "aetherwork:field_bench" | "aetherwork:workbench" | "aetherwork:steam_assembler" => {
                Some(CraftingStation::FieldBench)
            }
            "aetherwork:millstone" => Some(CraftingStation::Millstone),
            "aetherwork:loom_press" => Some(CraftingStation::LoomPress),
            "aetherwork:mixer_vat" => Some(CraftingStation::MixerVat),
            "aetherwork:arc_smelter" => Some(CraftingStation::ArcSmelter),
            _ => None,
        }
    }
}

/// Bitflag-like struct describing which crafting stations the player currently has access to
/// (via nearby placed blocks, portable station items, or Creative mode).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StationAccess {
    /// Creative mode bypasses all station requirements.
    pub creative: bool,
    /// Access to [`CraftingStation::FieldBench`] recipes.
    pub field_bench: bool,
    /// Access to [`CraftingStation::Millstone`] recipes.
    pub millstone: bool,
    /// Access to [`CraftingStation::LoomPress`] recipes.
    pub loom_press: bool,
    /// Access to [`CraftingStation::MixerVat`] recipes.
    pub mixer_vat: bool,
    /// Access to [`CraftingStation::ArcSmelter`] recipes.
    pub arc_smelter: bool,
}

impl StationAccess {
    /// Returns a [`StationAccess`] with `creative` and every station enabled.
    pub fn all() -> Self {
        Self {
            creative: true,
            field_bench: true,
            millstone: true,
            loom_press: true,
            mixer_vat: true,
            arc_smelter: true,
        }
    }

    /// Returns a [`StationAccess`] with only [`CraftingStation::FieldBench`] enabled (plus Hand).
    pub fn with_bench() -> Self {
        Self {
            field_bench: true,
            ..Self::default()
        }
    }

    /// Returns `true` if the player has Workbench access (or Creative mode).
    pub fn has_workbench(self) -> bool {
        self.creative || self.field_bench
    }

    /// Returns `true` if `station` is usable under this [`StationAccess`].
    pub fn allows_station(self, station: CraftingStation) -> bool {
        if self.creative {
            return true;
        }
        match station {
            CraftingStation::Hand => true,
            CraftingStation::FieldBench => self.field_bench,
            CraftingStation::Millstone => self.millstone,
            CraftingStation::LoomPress => self.loom_press,
            CraftingStation::MixerVat => self.mixer_vat,
            CraftingStation::ArcSmelter => self.arc_smelter,
        }
    }

    /// Returns `true` if `machine_id` is usable under this [`StationAccess`].
    ///
    /// In-world processing machines cannot be bypassed at a Workbench.
    /// Unknown/custom `machine_id`s fall back to requiring Workbench access.
    pub fn allows_machine_id(self, machine_id: &str) -> bool {
        match CraftingStation::from_machine_id(machine_id) {
            Some(st) => self.allows_station(st),
            None if is_in_world_machine_id(machine_id) => false,
            None => self.has_workbench(),
        }
    }

    /// Returns a player-facing error message explaining which station is missing for `machine_id`.
    pub fn missing_station_error(machine_id: &str) -> String {
        if let Some(hint) = in_world_machine_hint(machine_id) {
            return hint.to_string();
        }
        CraftingStation::from_machine_id(machine_id)
            .map(|st| st.required_hint().to_string())
            .unwrap_or_else(|| CraftingStation::FieldBench.required_hint().to_string())
    }

    /// Formats a concise HUD status string summarizing currently active stations.
    pub fn status_label(self) -> String {
        if self.creative {
            return "CREATIVE (ALL STATIONS)".into();
        }
        let mut active = Vec::new();
        if self.field_bench {
            active.push("BENCH");
        }
        if self.millstone {
            active.push("MILL");
        }
        if self.loom_press {
            active.push("LOOM");
        }
        if self.mixer_vat {
            active.push("MIXER");
        }
        if self.arc_smelter {
            active.push("FURNACE");
        }
        if active.is_empty() {
            "HAND ONLY (PLACE STATION)".into()
        } else {
            format!("ACTIVE: {}", active.join(" "))
        }
    }
}

/// Returns `true` if `machine_id` belongs to an in-world machine that cannot be crafted at a Workbench.
pub fn is_in_world_machine_id(machine_id: &str) -> bool {
    in_world_machine_hint(machine_id).is_some()
}

/// Returns a player-facing instruction for in-world machine recipes, or `None` for bench/station recipes.
pub fn in_world_machine_hint(machine_id: &str) -> Option<&'static str> {
    match machine_id {
        "aetherwork:casting_table" => Some("Use a Casting Table in-world"),
        "aetherwork:forge_anvil" => Some("Use a Tinker's Forge Anvil in-world"),
        "aetherwork:distillation_still" => Some("Use a Fractional Distillation Still in-world"),
        "aetherwork:crushing_mill" => Some("Use a Crushing Mill in-world"),
        "aetherwork:mechanical_press" => Some("Use a Stamping Ram in-world"),
        "aetherwork:crucible_foundry" => Some("Use a Crucible Foundry in-world"),
        "aetherwork:food_oven" => Some("Use a Hearth Tunnel Oven in-world"),
        _ => None,
    }
}

/// Returns `true` if `machine_id` requires a crafting station (defaults to `true` for unknown IDs).
pub fn recipe_requires_workbench(machine_id: &str) -> bool {
    CraftingStation::from_machine_id(machine_id)
        .map(|s| s.requires_workbench())
        .unwrap_or(true)
}

/// Returns a short uppercase station label for `machine_id`, falling back to the first 6 characters
/// of the namespaced ID suffix.
pub fn station_short_label(machine_id: &str) -> String {
    if let Some(st) = CraftingStation::from_machine_id(machine_id) {
        return st.short_tag().to_string();
    }
    let tail = machine_id.split(':').next_back().unwrap_or(machine_id);
    tail.chars()
        .take(6)
        .collect::<String>()
        .to_ascii_uppercase()
}

/// An in-progress timed crafting job in the player's crafting queue.
///
/// Ingredients are deducted and probabilistic outputs are resolved when the job is enqueued;
/// `resolved_outputs` are added to the inventory once `ticks_remaining` reaches `0`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CraftingQueueJob {
    /// Recipe identifier being crafted.
    pub recipe_id: String,
    /// Human-readable recipe name for HUD progress display.
    pub recipe_name: String,
    /// Station `machine_id` that owns this recipe.
    pub machine_id: String,
    /// Remaining simulation ticks until completion.
    pub ticks_remaining: u32,
    /// Total duration in simulation ticks (`recipe.duration_ticks * batch_count`).
    pub total_ticks: u32,
    /// Number of recipe batches queued in this job.
    pub batch_count: u32,
    /// Pre-rolled `(item_id, count)` outputs to grant upon completion.
    pub resolved_outputs: Vec<(String, u32)>,
}

impl CraftingQueueJob {
    /// Returns normalized completion progress in `0.0..=1.0`.
    pub fn progress_fraction(&self) -> f32 {
        if self.total_ticks == 0 {
            return 1.0;
        }
        let elapsed = self.total_ticks.saturating_sub(self.ticks_remaining);
        (elapsed as f32 / self.total_ticks as f32).clamp(0.0, 1.0)
    }
}

/// Lightweight snapshot of the player's crafting queue for HUD/network synchronization.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CraftingSummary {
    /// Number of jobs currently in the crafting queue.
    pub queued_jobs: usize,
    /// Display name of the active (front-of-queue) recipe, if any.
    pub active_recipe_name: Option<String>,
    /// Completion fraction (`0.0..=1.0`) of the active job.
    pub active_progress: f32,
}

/// Returns the display name for `recipe`, falling back to its primary output item name or `recipe.id`.
pub fn recipe_display_name(recipe: &RecipeDefPack) -> String {
    if let Some(name) = &recipe.name {
        if !name.trim().is_empty() {
            return name.clone();
        }
    }
    if let Some(out) = recipe.outputs.first() {
        return item_display_name(&out.item_id);
    }
    item_display_name(&recipe.id)
}

/// Returns `true` if `inv` has enough items in its main slots to craft one batch of `recipe`.
pub fn can_craft_recipe(inv: &PlayerInventory, recipe: &RecipeDefPack) -> bool {
    recipe
        .inputs
        .iter()
        .all(|ing| inv.count_item(&ing.item_id) >= ing.count)
}

/// Returns the maximum number of batches of `recipe` craftable from `inv`'s main slots.
pub fn max_craftable_batches(inv: &PlayerInventory, recipe: &RecipeDefPack) -> u32 {
    if recipe.inputs.is_empty() {
        return 1;
    }
    recipe
        .inputs
        .iter()
        .map(|ing| {
            inv.count_item(&ing.item_id)
                .checked_div(ing.count)
                .unwrap_or(999)
        })
        .min()
        .unwrap_or(0)
}

/// Filters `recipes` to those matching `station` (or clones all if `station` is `None`).
pub fn filter_recipes_by_station(
    recipes: &[RecipeDefPack],
    station: Option<CraftingStation>,
) -> Vec<RecipeDefPack> {
    match station {
        None => recipes.to_vec(),
        Some(st) => recipes
            .iter()
            .filter(|r| r.machine_id == st.machine_id())
            .cloned()
            .collect(),
    }
}

/// Filters `recipes` by case-insensitive `category` (returns all if `"All"` or empty).
pub fn filter_recipes_by_category(recipes: &[RecipeDefPack], category: &str) -> Vec<RecipeDefPack> {
    if category.eq_ignore_ascii_case("All") || category.trim().is_empty() {
        return recipes.to_vec();
    }
    recipes
        .iter()
        .filter(|r| r.category.eq_ignore_ascii_case(category))
        .cloned()
        .collect()
}

/// Evaluates `recipe.outputs` over `batch_count` batches using `rng_roll` (expected to return `[0.0, 1.0)`),
/// aggregating identical output `item_id`s.
pub fn roll_recipe_outputs(
    recipe: &RecipeDefPack,
    batch_count: u32,
    rng_roll: &mut dyn FnMut() -> f32,
) -> Vec<(String, u32)> {
    let mut aggregated: Vec<(String, u32)> = Vec::new();
    let batches = batch_count.max(1);
    for _ in 0..batches {
        for out in &recipe.outputs {
            let hit = if out.chance >= 1.0 {
                true
            } else if out.chance <= 0.0 {
                false
            } else {
                rng_roll() < out.chance
            };
            if hit && out.count > 0 {
                if let Some((_, existing_cnt)) =
                    aggregated.iter_mut().find(|(id, _)| *id == out.item_id)
                {
                    *existing_cnt += out.count;
                } else {
                    aggregated.push((out.item_id.clone(), out.count));
                }
            }
        }
    }
    aggregated
}

/// Validates that `inv` has all ingredients for `batch_count` batches, returning a descriptive error if not.
fn missing_ingredient_error(
    inv: &PlayerInventory,
    recipe: &RecipeDefPack,
    batch_count: u32,
) -> Option<String> {
    let batches = batch_count.max(1);
    for ing in &recipe.inputs {
        let need = ing.count * batches;
        let have = inv.count_item(&ing.item_id);
        if have < need {
            return Some(format!(
                "Need {} x{} (have {}) to craft {}",
                item_display_name(&ing.item_id),
                need,
                have,
                recipe
                    .outputs
                    .first()
                    .map(|o| item_display_name(&o.item_id))
                    .unwrap_or_else(|| recipe_display_name(recipe))
            ));
        }
    }
    None
}

/// Immediately consumes inputs for `batch_count` batches of `recipe` and adds rolled outputs to `inv`.
///
/// Returns the aggregated `(item_id, count)` outputs produced, or a player-facing error string.
pub fn execute_recipe_immediate(
    inv: &mut PlayerInventory,
    recipe: &RecipeDefPack,
    batch_count: u32,
    rng_roll: &mut dyn FnMut() -> f32,
) -> Result<Vec<(String, u32)>, String> {
    let batches = batch_count.max(1);
    if let Some(err) = missing_ingredient_error(inv, recipe, batches) {
        return Err(err);
    }
    let outputs = roll_recipe_outputs(recipe, batches, rng_roll);
    for ing in &recipe.inputs {
        if !inv.consume_item(&ing.item_id, ing.count * batches) {
            return Err("Insufficient ingredients".into());
        }
    }
    for (item_id, count) in &outputs {
        inv.add_item(item_id, *count);
    }
    Ok(outputs)
}

/// Crafts `recipe` either immediately (when `instant` is `true` or `recipe.duration_ticks == 0`)
/// or by deducting inputs now and appending a [`CraftingQueueJob`] to `queue`.
///
/// Returns `Ok(None)` when crafted immediately, or `Ok(Some(job))` when queued.
pub fn enqueue_craft_job(
    inv: &mut PlayerInventory,
    queue: &mut Vec<CraftingQueueJob>,
    recipe: &RecipeDefPack,
    batch_count: u32,
    instant: bool,
    rng_roll: &mut dyn FnMut() -> f32,
) -> Result<Option<CraftingQueueJob>, String> {
    let batches = batch_count.max(1);
    if instant || recipe.duration_ticks == 0 {
        execute_recipe_immediate(inv, recipe, batches, rng_roll)?;
        return Ok(None);
    }

    if let Some(err) = missing_ingredient_error(inv, recipe, batches) {
        return Err(err);
    }
    // Pre-roll outputs and deduct ingredients up-front so queue state is deterministic.
    let resolved_outputs = roll_recipe_outputs(recipe, batches, rng_roll);
    for ing in &recipe.inputs {
        if !inv.consume_item(&ing.item_id, ing.count * batches) {
            return Err("Insufficient ingredients".into());
        }
    }

    let total_ticks = recipe.duration_ticks.saturating_mul(batches).max(1);
    let job = CraftingQueueJob {
        recipe_id: recipe.id.clone(),
        recipe_name: recipe_display_name(recipe),
        machine_id: recipe.machine_id.clone(),
        ticks_remaining: total_ticks,
        total_ticks,
        batch_count: batches,
        resolved_outputs,
    };
    queue.push(job.clone());
    Ok(Some(job))
}

/// Advances the front-of-queue [`CraftingQueueJob`] by one simulation tick.
///
/// When `ticks_remaining` reaches `0`, removes the job, adds its `resolved_outputs` to `inv`,
/// and returns `Some(finished_job)`.
pub fn step_crafting_queue(
    inv: &mut PlayerInventory,
    queue: &mut Vec<CraftingQueueJob>,
) -> Option<CraftingQueueJob> {
    if queue.is_empty() {
        return None;
    }
    if queue[0].ticks_remaining > 0 {
        queue[0].ticks_remaining -= 1;
    }
    if queue[0].ticks_remaining == 0 {
        let finished = queue.remove(0);
        for (item_id, count) in &finished.resolved_outputs {
            inv.add_item(item_id, *count);
        }
        return Some(finished);
    }
    None
}

/// Result of matching a 3×3 crafting grid against the recipe catalog.
#[derive(Debug, Clone)]
pub struct GridMatchResult {
    /// Matched recipe definition.
    pub recipe: RecipeDefPack,
    /// Per-slot item counts to deduct from `PlayerInventory::craft_grid` (`0..9`) on craft.
    pub consume_plan: [u32; CRAFT_GRID_SLOTS],
    /// Whether the player's current [`StationAccess`] permits crafting this recipe.
    pub station_ok: bool,
}

// Item ID shorthands used in `shaped_patterns_for_recipe` for readability.
const P_LOG: &str = "aetherwork:timber_log";
const P_REDWOOD: &str = "aetherwork:redwood_log";
const P_PLANK: &str = "aetherwork:timber_plank";
const P_BAMBOO: &str = "aetherwork:bamboo_culm";
const P_REED: &str = "aetherwork:storm_reed_fiber";
const P_COAL: &str = "aetherwork:aether_coal";
const P_SLATE: &str = "aetherwork:storm_slate";
const P_GRAVEL: &str = "aetherwork:river_gravel";
const P_COPPER: &str = "aetherwork:copper_ingot";
const P_BRASS: &str = "aetherwork:brass_ingot";
const P_BRASS_SHEET: &str = "aetherwork:brass_sheet";
const P_GEAR: &str = "aetherwork:brass_gear";
const P_CASING: &str = "aetherwork:brass_casing";
const P_IRON: &str = "aetherwork:iron_ingot";
const P_AETH: &str = "aetherwork:aetherium_ingot";
const P_GLASS: &str = "aetherwork:aether_glass";
const P_CRYSTAL: &str = "aetherwork:aether_crystal";
const P_WHEAT: &str = "aetherwork:sun_wheat_sheaf";
const P_FLOUR: &str = "aetherwork:golden_flour";
const P_SHAFT: &str = "aetherwork:shaft";
const P_COG: &str = "aetherwork:cogwheel";
const P_COIL: &str = "aetherwork:copper_coil_block";
const P_MESH: &str = "aetherwork:insulated_aether_mesh";
const P_BENCH: &str = "aetherwork:workbench";
const P_MILL: &str = "aetherwork:millstone";
const P_LOOM: &str = "aetherwork:loom";
const P_VAT: &str = "aetherwork:mixer_vat";
const P_FURNACE: &str = "aetherwork:arc_furnace";

/// Returns canonical shaped 2D patterns (row-major) for `recipe_id`, using `"."` for empty cells.
///
/// Invariant: every pattern must be tightly bounded (no completely empty outer row or column)
/// and its item counts must match `recipe.inputs` so bounding-box matching in
/// [`match_crafting_grid`] works unambiguously.
fn shaped_patterns_for_recipe(recipe_id: &str) -> &'static [&'static [&'static [&'static str]]] {
    match recipe_id {
        "aetherwork:saw_timber_planks" => &[&[&[P_LOG]]],
        "aetherwork:saw_redwood_planks" => &[&[&[P_REDWOOD]]],
        "aetherwork:bundle_bamboo_planks" => &[&[&[P_BAMBOO, P_BAMBOO], &[P_BAMBOO, P_BAMBOO]]],
        "aetherwork:craft_workbench" => &[&[&[P_PLANK, P_PLANK], &[P_PLANK, P_PLANK]]],
        "aetherwork:craft_millstone" => {
            &[&[&[P_SLATE, P_SLATE, P_SLATE], &[P_PLANK, P_SLATE, P_PLANK]]]
        }
        "aetherwork:craft_loom" => {
            &[&[&[P_PLANK, P_PLANK], &[P_REED, P_REED], &[P_PLANK, P_PLANK]]]
        }
        "aetherwork:craft_arc_furnace" => &[&[
            &[P_SLATE, P_SLATE, P_SLATE],
            &[P_SLATE, P_GRAVEL, P_SLATE],
            &[P_GRAVEL, P_PLANK, P_SLATE],
        ]],
        "aetherwork:craft_mixer_vat" => &[&[
            &[P_PLANK, ".", P_PLANK],
            &[P_PLANK, P_SLATE, P_PLANK],
            &[P_COPPER, ".", P_COPPER],
        ]],
        "aetherwork:craft_portable_workbench" => &[&[
            &[".", P_IRON, "."],
            &[P_GEAR, P_BENCH, P_GEAR],
            &[P_MESH, P_IRON, P_MESH],
        ]],
        "aetherwork:craft_portable_millstone" => {
            &[&[&[P_GEAR, P_MILL, P_GEAR], &[P_IRON, ".", P_IRON]]]
        }
        "aetherwork:craft_portable_loom" => &[&[&[P_GEAR, P_LOOM, P_GEAR], &[P_MESH, ".", P_MESH]]],
        "aetherwork:craft_portable_mixer_vat" => {
            &[&[&[P_GEAR, P_VAT, P_GEAR], &[P_GLASS, ".", P_GLASS]]]
        }
        "aetherwork:craft_portable_furnace" => &[&[
            &[".", P_IRON, "."],
            &[P_GEAR, P_FURNACE, P_GEAR],
            &[P_MESH, P_IRON, P_MESH],
        ]],
        "aetherwork:craft_aether_torch" => &[&[&[P_REED], &[P_PLANK]], &[&[P_REED, P_PLANK]]],
        "aetherwork:craft_coal_aether_torch" => &[&[&[P_COAL], &[P_PLANK]], &[&[P_COAL, P_PLANK]]],
        "aetherwork:craft_drift_root_to_planks" => &[
            &[&["aetherwork:drift_root", "aetherwork:drift_root"]],
            &[&["aetherwork:drift_root"], &["aetherwork:drift_root"]],
        ],
        "aetherwork:craft_sky_blossom_elixir" => &[&[&[
            "aetherwork:sky_blossom_vine",
            "aetherwork:frost_berry",
            "aetherwork:sky_blossom_vine",
        ]]],
        "aetherwork:craft_kelp_fiber" => &[
            &[&["aetherwork:kelp_frond", "aetherwork:kelp_frond"]],
            &[&["aetherwork:kelp_frond"], &["aetherwork:kelp_frond"]],
        ],
        "aetherwork:craft_seagrass_compost" => &[&[&[
            "aetherwork:seagrass_tuft",
            "aetherwork:seagrass_tuft",
            "aetherwork:seagrass_tuft",
        ]]],
        "aetherwork:craft_coral_aether_glass" => &[
            &[&["aetherwork:prism_coral", "aetherwork:desert_sand"]],
            &[&["aetherwork:prism_coral"], &["aetherwork:desert_sand"]],
        ],
        "aetherwork:craft_abyssal_lantern" => &[
            &[&["aetherwork:abyssal_anemone", "aetherwork:brass_casing"]],
            &[
                &["aetherwork:abyssal_anemone"],
                &["aetherwork:brass_casing"],
            ],
        ],
        "aetherwork:craft_lotus_salve" => &[&[&[
            "aetherwork:lotus_pad",
            "aetherwork:frost_berry",
            "aetherwork:lotus_pad",
        ]]],
        "aetherwork:craft_thermal_vent" => &[&[
            &[".", "aetherwork:sulfur_crust", "."],
            &[
                "aetherwork:volcanic_basalt",
                "aetherwork:magma_crust",
                "aetherwork:volcanic_basalt",
            ],
            &[".", "aetherwork:volcanic_basalt", "."],
        ]],
        "aetherwork:craft_aether_crystal_spire" => &[&[&[P_CRYSTAL]]],
        "aetherwork:craft_aether_crystal_cluster" => &[&[&[P_CRYSTAL, P_CRYSTAL]]],
        "aetherwork:kiln_aether_coal" => &[&[&[P_LOG, P_LOG]], &[&[P_LOG], &[P_LOG]]],
        "aetherwork:compact_gravel_to_slate" => &[&[&[P_GRAVEL, P_GRAVEL]]],
        "aetherwork:grind_gravel_to_sand" => &[&[&[P_GRAVEL], &[P_GRAVEL]]],
        "aetherwork:thresh_sun_wheat_seeds" => &[&[&[P_WHEAT]]],
        "aetherwork:mill_sun_wheat" => &[&[&[P_WHEAT, P_WHEAT]], &[&[P_WHEAT], &[P_WHEAT]]],
        "aetherwork:mill_wheat_flour" => &[&[&[P_WHEAT, P_WHEAT, P_WHEAT]]],
        "aetherwork:craft_slate_pickaxe" => &[&[
            &[P_SLATE, P_SLATE, P_SLATE],
            &[".", P_PLANK, "."],
            &[".", P_PLANK, "."],
        ]],
        "aetherwork:craft_copper_pickaxe" => &[&[
            &[P_COPPER, P_COPPER, P_COPPER],
            &[".", P_PLANK, "."],
            &[".", P_PLANK, "."],
        ]],
        "aetherwork:craft_iron_pickaxe" => &[
            &[
                &[P_IRON, P_IRON, P_IRON],
                &[P_GEAR, P_PLANK, "."],
                &[".", P_PLANK, "."],
            ],
            &[
                &[P_IRON, P_IRON, P_IRON],
                &[".", P_PLANK, P_GEAR],
                &[".", P_PLANK, "."],
            ],
        ],
        "aetherwork:craft_aetherium_pickaxe" => &[&[
            &[P_AETH, P_AETH, P_AETH],
            &[P_GEAR, P_PLANK, P_GEAR],
            &[".", P_PLANK, "."],
        ]],
        "aetherwork:craft_slate_axe" => &[
            &[&[P_SLATE, P_SLATE], &[P_SLATE, P_PLANK], &[".", P_PLANK]],
            &[&[P_SLATE, P_SLATE], &[P_PLANK, P_SLATE], &[P_PLANK, "."]],
        ],
        "aetherwork:craft_copper_axe" => &[
            &[&[P_COPPER, P_COPPER], &[P_COPPER, P_PLANK], &[".", P_PLANK]],
            &[&[P_COPPER, P_COPPER], &[P_PLANK, P_COPPER], &[P_PLANK, "."]],
        ],
        "aetherwork:craft_iron_axe" => &[
            &[
                &[P_IRON, P_IRON, "."],
                &[P_IRON, P_PLANK, P_GEAR],
                &[".", P_PLANK, "."],
            ],
            &[
                &[".", P_IRON, P_IRON],
                &[P_GEAR, P_PLANK, P_IRON],
                &[".", P_PLANK, "."],
            ],
        ],
        "aetherwork:craft_aetherium_axe" => &[
            &[
                &[P_AETH, P_AETH, "."],
                &[P_AETH, P_PLANK, P_GEAR],
                &[P_GEAR, P_PLANK, "."],
            ],
            &[
                &[".", P_AETH, P_AETH],
                &[P_GEAR, P_PLANK, P_AETH],
                &[".", P_PLANK, P_GEAR],
            ],
        ],
        "aetherwork:craft_slate_spear" => &[
            &[
                &[".", P_SLATE, P_SLATE],
                &[".", P_PLANK, "."],
                &[P_PLANK, ".", "."],
            ],
            &[
                &[P_SLATE, P_SLATE, "."],
                &[".", P_PLANK, "."],
                &[".", ".", P_PLANK],
            ],
        ],
        "aetherwork:forge_copper_spear" => &[
            &[
                &[".", P_COPPER, "."],
                &[P_COPPER, P_PLANK, P_COPPER],
                &[".", P_PLANK, "."],
            ],
            &[
                &[".", P_COPPER, P_COPPER],
                &[".", P_PLANK, P_COPPER],
                &[P_PLANK, ".", "."],
            ],
        ],
        "aetherwork:forge_brass_halberd" => &[
            &[
                &[P_BRASS, P_BRASS, P_BRASS],
                &[".", P_PLANK, "."],
                &[".", P_PLANK, "."],
            ],
            &[&[P_BRASS, P_BRASS], &[P_BRASS, P_PLANK], &[".", P_PLANK]],
            &[&[P_BRASS, P_BRASS], &[P_PLANK, P_BRASS], &[P_PLANK, "."]],
        ],
        "aetherwork:forge_iron_broadsword" => &[
            &[
                &[".", P_IRON, "."],
                &[".", P_IRON, "."],
                &[P_GEAR, P_PLANK, P_IRON],
            ],
            &[
                &[".", P_IRON, "."],
                &[P_IRON, P_IRON, P_GEAR],
                &[".", P_PLANK, "."],
            ],
        ],
        "aetherwork:forge_copper_buckler" => &[
            &[
                &[P_COPPER, P_CASING, P_COPPER],
                &[".", P_COPPER, "."],
                &[".", P_COPPER, "."],
            ],
            &[&[P_COPPER, P_CASING, P_COPPER], &[P_COPPER, P_COPPER, "."]],
        ],
        "aetherwork:forge_iron_buckler" => &[
            &[
                &[P_IRON, P_CASING, P_IRON],
                &[".", P_IRON, "."],
                &[".", P_IRON, "."],
            ],
            &[&[P_IRON, P_CASING, P_IRON], &[P_IRON, P_IRON, "."]],
        ],
        "aetherwork:craft_brass_lantern" => &[
            &[&[P_CASING], &[P_CRYSTAL], &[P_GLASS]],
            &[&[".", P_CASING], &[P_GLASS, P_CRYSTAL]],
            &[&[P_CASING, "."], &[P_CRYSTAL, P_GLASS]],
        ],
        "aetherwork:craft_windmill_bearing" => &[&[
            &[P_PLANK, P_GEAR, P_PLANK],
            &[P_IRON, P_CASING, P_IRON],
            &[".", P_GEAR, "."],
        ]],
        "aetherwork:craft_windmill_sail" => &[&[
            &[P_PLANK, P_REED, P_PLANK],
            &[P_REED, P_COPPER, P_REED],
            &[P_PLANK, P_REED, P_PLANK],
        ]],
        "aetherwork:craft_water_wheel" => &[&[
            &[P_PLANK, P_COPPER, P_PLANK],
            &[P_GEAR, P_CASING, P_GEAR],
            &[P_PLANK, P_COPPER, P_PLANK],
        ]],
        "aetherwork:craft_mechanical_press" => &[&[
            &[P_PLANK, P_GEAR, P_PLANK],
            &[P_IRON, P_CASING, P_IRON],
            &[".", P_IRON, "."],
        ]],
        "aetherwork:knead_dough" => &[&[&[P_FLOUR, P_FLOUR]], &[&[P_FLOUR], &[P_FLOUR]]],
        "aetherwork:craft_shaft" => &[&[&[P_IRON], &[P_IRON]]],
        "aetherwork:craft_cogwheel" => &[&[&[P_PLANK, P_SHAFT, P_PLANK]]],
        "aetherwork:craft_large_cogwheel" => &[&[
            &[".", P_PLANK, "."],
            &[P_PLANK, P_SHAFT, P_PLANK],
            &[".", P_PLANK, "."],
        ]],
        "aetherwork:craft_gearbox" => &[&[&[P_COG, P_CASING, P_COG]]],
        "aetherwork:craft_clutch" => &[&[&[P_SHAFT, P_CASING, P_COPPER]]],
        "aetherwork:craft_gearshift" => &[&[&[P_COG, P_CASING, P_COPPER]]],
        "aetherwork:craft_mechanical_belt" => {
            &[&[&[P_REED, P_REED, P_REED], &[P_SHAFT, P_REED, P_SHAFT]]]
        }
        "aetherwork:craft_conveyor_lift" => &[&[
            &[P_CASING, P_REED, P_CASING],
            &[P_SHAFT, P_REED, P_SHAFT],
            &[P_CASING, P_REED, P_CASING],
        ]],
        "aetherwork:craft_chute" => &[&[&[P_IRON, ".", P_IRON], &[P_IRON, ".", P_IRON]]],
        "aetherwork:craft_funnel" => &[&[
            &[P_BRASS, ".", P_BRASS],
            &[".", P_REED, "."],
            &[".", P_REED, "."],
        ]],
        "aetherwork:craft_mechanical_saw" => &[&[
            &[P_IRON, P_IRON, P_IRON],
            &[".", P_CASING, "."],
            &[".", P_SHAFT, "."],
        ]],
        "aetherwork:craft_mechanical_mixer" => &[&[
            &[".", P_COG, "."],
            &[".", P_CASING, "."],
            &[P_IRON, P_COPPER, P_IRON],
        ]],
        "aetherwork:craft_food_oven" => &[&[
            &[P_SLATE, P_SLATE, P_SLATE],
            &[P_CASING, P_REED, P_CASING],
            &[P_COPPER, P_SHAFT, P_COPPER],
        ]],
        "aetherwork:craft_copper_pipe" => &[&[&[P_COPPER, P_COPPER, P_COPPER]]],
        "aetherwork:craft_iron_pipe" => &[&[&[P_IRON, P_IRON, P_IRON]]],
        "aetherwork:craft_brass_pipe" => &[&[&[P_BRASS, P_BRASS, P_BRASS]]],
        "aetherwork:craft_mechanical_pump" => {
            &[&[&[P_COPPER, P_COG, P_COPPER], &[P_COPPER, P_SHAFT, P_COPPER]]]
        }
        "aetherwork:craft_boiler_casing" => &[&[
            &[P_IRON, P_SLATE, P_IRON],
            &[P_SLATE, ".", P_SLATE],
            &[P_IRON, P_SLATE, P_IRON],
        ]],
        "aetherwork:craft_multiblock_boiler" => &[&[
            &[P_BRASS, P_CASING, P_BRASS],
            &[P_COPPER, P_SLATE, P_COPPER],
            &[P_IRON, P_COAL, P_IRON],
        ]],
        "aetherwork:craft_pressure_tank" => &[&[
            &[P_IRON, P_BRASS, P_IRON],
            &[P_IRON, ".", P_IRON],
            &[P_IRON, P_BRASS, P_IRON],
        ]],
        "aetherwork:craft_steam_turbine" => &[&[
            &[P_BRASS, P_IRON, P_BRASS],
            &[P_IRON, P_SHAFT, P_IRON],
            &[P_BRASS, P_COG, P_BRASS],
        ]],
        "aetherwork:craft_steam_turbine_t2" => &[&[
            &[P_BRASS, P_CRYSTAL, P_BRASS],
            &[P_IRON, P_COPPER, P_IRON],
            &[P_BRASS, P_COG, P_BRASS],
        ]],
        "aetherwork:craft_exhaust_tank" => {
            &[&[&[P_SLATE, P_IRON, P_SLATE], &[P_SLATE, ".", P_SLATE]]]
        }
        "aetherwork:craft_co2_filter" => {
            &[&[&[P_IRON, P_REED, P_IRON], &[P_SLATE, P_COAL, P_SLATE]]]
        }
        "aetherwork:craft_pipe_valve" => &[&[&[".", P_COPPER, "."], &[P_IRON, P_COG, P_IRON]]],
        "aetherwork:craft_pipe_flow_meter" => {
            &[&[&[".", P_BRASS, "."], &[P_COPPER, P_IRON, P_COPPER]]]
        }
        "aetherwork:craft_pipe_regulator" => &[&[
            &[".", P_BRASS, "."],
            &[P_BRASS, P_COG, P_BRASS],
            &[P_IRON, P_COPPER, P_IRON],
        ]],
        "aetherwork:craft_pipe_governor" => &[&[
            &[P_BRASS, P_SHAFT, P_BRASS],
            &[P_COPPER, P_COG, P_COPPER],
            &[".", P_IRON, "."],
        ]],
        "aetherwork:craft_encased_fan" => &[&[
            &[P_PLANK, P_SHAFT, P_PLANK],
            &[P_COPPER, P_CASING, P_COPPER],
        ]],
        "aetherwork:craft_steam_boiler" => &[&[
            &[P_COPPER, P_IRON, P_COPPER],
            &[P_COPPER, P_CASING, P_COPPER],
            &[".", P_IRON, "."],
        ]],
        "aetherwork:craft_copper_dynamo" => &[&[
            &[".", P_COIL, "."],
            &[P_GEAR, P_CASING, P_GEAR],
            &[".", P_SHAFT, "."],
        ]],
        "aetherwork:craft_kinetic_dynamo_t2" => &[&[
            &[P_BRASS, P_COIL, P_BRASS],
            &[P_COIL, P_CRYSTAL, P_COIL],
            &[P_IRON, P_SHAFT, P_IRON],
        ]],
        "aetherwork:craft_wrench" => &[&[
            &[P_BRASS, ".", P_BRASS],
            &[".", P_GEAR, "."],
            &[".", P_IRON, "."],
        ]],
        "aetherwork:craft_refractory_brick" => &[&[&[P_SLATE, P_GRAVEL], &[P_GRAVEL, P_SLATE]]],
        "aetherwork:craft_crucible_core" => &[&[
            &[P_COPPER, P_BRASS, P_COPPER],
            &[P_SLATE, P_COAL, P_SLATE],
            &[P_IRON, P_SLATE, P_IRON],
        ]],
        "aetherwork:craft_crucible_spout" => &[&[&[P_BRASS, ".", P_BRASS], &[".", P_COPPER, "."]]],
        "aetherwork:craft_casting_table" => &[&[
            &[P_SLATE, P_IRON, P_SLATE],
            &[P_SLATE, ".", P_SLATE],
            &[P_SLATE, ".", P_SLATE],
        ]],
        "aetherwork:craft_casting_basin" => &[&[
            &[P_SLATE, ".", P_SLATE],
            &[P_SLATE, ".", P_SLATE],
            &[P_SLATE, P_IRON, P_SLATE],
        ]],
        "aetherwork:craft_crushing_mill" => &[&[
            &[P_IRON, P_SHAFT, P_IRON],
            &[P_COG, P_CASING, P_COG],
            &[P_SLATE, P_IRON, P_SLATE],
        ]],
        "aetherwork:craft_forge_anvil" => &[&[
            &[P_IRON, P_IRON, P_IRON],
            &[".", P_CASING, "."],
            &[P_PLANK, P_IRON, P_PLANK],
        ]],
        "aetherwork:craft_pattern_blank" => {
            &[&[&[P_BRASS_SHEET, P_PLANK], &[P_PLANK, P_BRASS_SHEET]]]
        }
        "aetherwork:craft_distillation_still" => &[&[
            &[P_GLASS, P_IRON, P_GLASS],
            &[P_COPPER, P_CASING, P_COPPER],
            &[P_IRON, P_IRON, P_IRON],
        ]],
        _ => &[],
    }
}

/// Checks whether the bounding box `(min_r..=max_r, min_c..=max_c)` of `grid` matches `pattern`,
/// returning a `consume_plan` taking `1` item per occupied pattern cell.
fn match_shaped_pattern(
    grid: &[Option<ItemStack>; CRAFT_GRID_SLOTS],
    min_r: usize,
    max_r: usize,
    min_c: usize,
    max_c: usize,
    pattern: &[&[&str]],
) -> Option<[u32; CRAFT_GRID_SLOTS]> {
    let box_h = max_r - min_r + 1;
    let box_w = max_c - min_c + 1;
    if pattern.len() != box_h || pattern.first().is_some_and(|row| row.len() != box_w) {
        return None;
    }
    let mut plan = [0u32; CRAFT_GRID_SLOTS];
    for (pr, row) in pattern.iter().enumerate() {
        if row.len() != box_w {
            return None;
        }
        for (pc, &cell_id) in row.iter().enumerate() {
            let gi = (min_r + pr) * 3 + (min_c + pc);
            match (cell_id, &grid[gi]) {
                (".", None) => {}
                (".", Some(_)) => return None,
                (expected, Some(stack)) if stack.item_id == expected && stack.count >= 1 => {
                    plan[gi] = 1;
                }
                _ => return None,
            }
        }
    }
    Some(plan)
}

/// Matches a 3×3 `grid` against `recipes` under `access`.
///
/// 1. Computes the tight bounding box of non-empty cells in `grid`.
/// 2. **Priority 1 (Shaped)**: checks canonical shaped patterns; returns immediately if a
///    station-accessible match is found, or remembers the first station-locked shaped match.
/// 3. **Priority 2 (Shapeless)**: aggregates item totals across `grid` (rejecting recipes if
///    any stray item is present) and selects the highest-scoring candidate by
///    `(station_ok << 2) | (exact_count_match << 1) | is_hand`.
pub fn match_crafting_grid(
    grid: &[Option<ItemStack>; CRAFT_GRID_SLOTS],
    recipes: &[RecipeDefPack],
    access: StationAccess,
) -> Option<GridMatchResult> {
    let mut min_r = 3usize;
    let mut max_r = 0usize;
    let mut min_c = 3usize;
    let mut max_c = 0usize;
    let mut non_empty_cells = 0usize;
    for r in 0..3 {
        for c in 0..3 {
            let gi = r * 3 + c;
            if grid[gi].as_ref().is_some_and(|s| s.count > 0) {
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                min_c = min_c.min(c);
                max_c = max_c.max(c);
                non_empty_cells += 1;
            }
        }
    }
    if non_empty_cells == 0 {
        return None;
    }

    // Priority 1: Canonical shaped pattern match
    let mut locked_shaped: Option<GridMatchResult> = None;
    for recipe in recipes {
        let patterns = shaped_patterns_for_recipe(&recipe.id);
        for &pat in patterns {
            if let Some(plan) = match_shaped_pattern(grid, min_r, max_r, min_c, max_c, pat) {
                let station_ok = access.allows_machine_id(&recipe.machine_id);
                let res = GridMatchResult {
                    recipe: recipe.clone(),
                    consume_plan: plan,
                    station_ok,
                };
                if station_ok {
                    return Some(res);
                }
                if locked_shaped.is_none() {
                    locked_shaped = Some(res);
                }
            }
        }
    }
    if locked_shaped.is_some() {
        return locked_shaped;
    }

    // Priority 2: Shapeless / stack-count match across grid slots
    let mut totals: Vec<(&str, u32)> = Vec::new();
    let mut total_items_in_grid = 0u32;
    for stack in grid.iter().flatten() {
        if stack.count == 0 {
            continue;
        }
        total_items_in_grid = total_items_in_grid.saturating_add(stack.count);
        if let Some((_, cnt)) = totals
            .iter_mut()
            .find(|(id, _)| *id == stack.item_id.as_str())
        {
            *cnt += stack.count;
        } else {
            totals.push((stack.item_id.as_str(), stack.count));
        }
    }

    let mut best_match: Option<(u8, GridMatchResult)> = None;
    for recipe in recipes {
        if recipe.inputs.is_empty() {
            continue;
        }
        // Reject if the grid holds any stray item not part of this recipe
        if totals
            .iter()
            .any(|(id, _)| !recipe.inputs.iter().any(|ing| ing.item_id == *id))
        {
            continue;
        }
        // Require every input count to be met
        if !recipe.inputs.iter().all(|ing| {
            totals
                .iter()
                .find(|(id, _)| *id == ing.item_id.as_str())
                .is_some_and(|(_, have)| *have >= ing.count)
        }) {
            continue;
        }
        // Build consume_plan across grid slots
        let mut plan = [0u32; CRAFT_GRID_SLOTS];
        for ing in &recipe.inputs {
            let mut need = ing.count;
            for (gi, slot) in grid.iter().enumerate() {
                if need == 0 {
                    break;
                }
                if let Some(stack) = slot {
                    if stack.item_id == ing.item_id {
                        let avail = stack.count.saturating_sub(plan[gi]);
                        let take = need.min(avail);
                        plan[gi] += take;
                        need -= take;
                    }
                }
            }
        }

        let station_ok = access.allows_machine_id(&recipe.machine_id);
        let recipe_sum: u32 = recipe.inputs.iter().map(|i| i.count).sum();
        let exact_count_match = total_items_in_grid == recipe_sum;
        let is_hand = !recipe_requires_workbench(&recipe.machine_id);
        // Prefer: accessible station > exact item count (no leftovers) > hand-craftable.
        let score = ((station_ok as u8) << 2) | ((exact_count_match as u8) << 1) | (is_hand as u8);

        let candidate = GridMatchResult {
            recipe: recipe.clone(),
            consume_plan: plan,
            station_ok,
        };
        if best_match
            .as_ref()
            .is_none_or(|(best_s, _)| score > *best_s)
        {
            best_match = Some((score, candidate));
        }
    }
    best_match.map(|(_, m)| m)
}

/// Executes one craft from `inv.craft_grid` using [`match_crafting_grid`].
///
/// Validates station access, rolls probabilistic outputs, deducts `consume_plan` from
/// `inv.craft_grid`, and adds the crafted outputs to `inv.slots`.
pub fn execute_grid_craft(
    inv: &mut PlayerInventory,
    recipes: &[RecipeDefPack],
    access: StationAccess,
    rng_roll: &mut dyn FnMut() -> f32,
) -> Result<(String, Vec<(String, u32)>), String> {
    let matched = match_crafting_grid(&inv.craft_grid, recipes, access)
        .ok_or_else(|| "Arrange valid recipe ingredients in the crafting grid".to_string())?;
    if !matched.station_ok {
        return Err(StationAccess::missing_station_error(
            &matched.recipe.machine_id,
        ));
    }
    let outputs = roll_recipe_outputs(&matched.recipe, 1, rng_roll);
    for (gi, &take) in matched.consume_plan.iter().enumerate() {
        if take == 0 {
            continue;
        }
        if let Some(stack) = inv.craft_grid[gi].as_mut() {
            if stack.count <= take {
                inv.craft_grid[gi] = None;
            } else {
                stack.count -= take;
            }
        }
    }
    for (item_id, count) in &outputs {
        inv.add_item(item_id, *count);
    }
    Ok((recipe_display_name(&matched.recipe), outputs))
}

/// Returns a suggested `(grid_slot_index, item_id, count)` layout for placing `recipe` into
/// the 3×3 crafting grid (`0..9`).
///
/// Uses the first canonical shaped pattern if one exists; otherwise places shapeless
/// ingredients into the top-left 2×2 hand sub-grid first (`[0, 1, 3, 4]`) before spilling
/// into the remaining 3×3 slots.
pub fn grid_layout_for_recipe(recipe: &RecipeDefPack) -> Vec<(usize, String, u32)> {
    if let Some(&pattern) = shaped_patterns_for_recipe(&recipe.id).first() {
        let mut cells = Vec::new();
        for (r, row) in pattern.iter().enumerate() {
            for (c, &cell_id) in row.iter().enumerate() {
                if cell_id != "." && r < 3 && c < 3 {
                    cells.push((r * 3 + c, cell_id.to_string(), 1));
                }
            }
        }
        if !cells.is_empty() {
            return cells;
        }
    }
    // Place the first 4 shapeless ingredients in the 2x2 hand-craftable sub-grid (0, 1, 3, 4).
    const SHAPELESS_SLOT_ORDER: [usize; CRAFT_GRID_SLOTS] = [0, 1, 3, 4, 2, 5, 6, 7, 8];
    recipe
        .inputs
        .iter()
        .take(CRAFT_GRID_SLOTS)
        .enumerate()
        .map(|(i, ing)| (SHAPELESS_SLOT_ORDER[i], ing.item_id.clone(), ing.count))
        .collect()
}

/// Clears `inv.craft_grid` back to inventory, verifies ingredients and grid size (`2×2` vs `3×3`
/// based on `has_workbench`), and moves one batch of `recipe` inputs into `inv.craft_grid`.
pub fn load_recipe_to_grid(
    inv: &mut PlayerInventory,
    recipe: &RecipeDefPack,
    has_workbench: bool,
) -> Result<String, String> {
    inv.return_craft_grid_to_inventory();
    if inv.craft_grid.iter().any(|s| s.is_some()) {
        return Err("Inventory full — clear crafting grid space first".to_string());
    }
    if let Some(err) = missing_ingredient_error(inv, recipe, 1) {
        return Err(err);
    }
    let layout = grid_layout_for_recipe(recipe);
    if !has_workbench
        && layout
            .iter()
            .any(|(gi, _, _)| !PlayerInventory::is_hand_grid_slot(CRAFT_GRID_SLOT_BASE + gi))
    {
        return Err("Requires a Workbench to arrange 3x3 recipes in the grid".to_string());
    }
    for (gi, item_id, count) in layout {
        if inv.consume_item(&item_id, count) {
            inv.craft_grid[gi] = Some(ItemStack { item_id, count });
        }
    }
    Ok(format!(
        "Loaded {} into crafting grid",
        recipe_display_name(recipe)
    ))
}

/// Helper constructor for defining a built-in [`RecipeDefPack`] unlocked by default.
fn make_recipe(
    id: &str,
    name: &str,
    machine_id: &str,
    category: &str,
    tier: u32,
    duration_ticks: u32,
    inputs: &[(&str, u32)],
    outputs: &[(&str, u32, f32)],
    description: &str,
) -> RecipeDefPack {
    RecipeDefPack {
        id: id.into(),
        name: Some(name.into()),
        machine_id: machine_id.into(),
        category: category.into(),
        tier,
        duration_ticks,
        inputs: inputs
            .iter()
            .map(|(item_id, count)| RecipeIngredientPack {
                item_id: (*item_id).into(),
                count: *count,
            })
            .collect(),
        outputs: outputs
            .iter()
            .map(|(item_id, count, chance)| RecipeOutputPack {
                item_id: (*item_id).into(),
                count: *count,
                chance: *chance,
            })
            .collect(),
        unlocked_by_default: true,
        description: description.into(),
    }
}

/// Returns the built-in recipe catalog across Hand, Field Bench, Millstone, Loom Press,
/// Mixer Vat, and Arc Smelter stations.
pub fn default_recipes() -> Vec<RecipeDefPack> {
    vec![
        // --- Hand Crafting (No Workbench Required) ---
        make_recipe(
            "aetherwork:saw_timber_planks",
            "Saw Timber Planks",
            "aetherwork:hand",
            "Building",
            1,
            0,
            &[("aetherwork:timber_log", 1)],
            &[("aetherwork:timber_plank", 4, 1.0)],
            "Splits a felled Timber Log into four sturdy building planks by hand.",
        ),
        make_recipe(
            "aetherwork:saw_redwood_planks",
            "Saw Redwood Planks",
            "aetherwork:hand",
            "Building",
            1,
            0,
            &[("aetherwork:redwood_log", 1)],
            &[("aetherwork:timber_plank", 6, 1.0)],
            "Splits a dense Giant Redwood Log into six sturdy building planks.",
        ),
        make_recipe(
            "aetherwork:bundle_bamboo_planks",
            "Bind Bamboo Planks",
            "aetherwork:hand",
            "Building",
            1,
            0,
            &[("aetherwork:bamboo_culm", 4)],
            &[("aetherwork:timber_plank", 2, 1.0)],
            "Lashes four harvested Bamboo Culms into usable construction planks.",
        ),
        make_recipe(
            "aetherwork:craft_workbench",
            "Craft Workbench",
            "aetherwork:hand",
            "Station",
            1,
            0,
            &[("aetherwork:timber_plank", 4)],
            &[("aetherwork:workbench", 1, 1.0)],
            "Assembles a sturdy in-world Workbench. Place and interact (or stand nearby) to unlock workshop crafting.",
        ),
        make_recipe(
            "aetherwork:craft_aether_torch",
            "Bind Aether Torches",
            "aetherwork:hand",
            "Light",
            1,
            0,
            &[("aetherwork:timber_plank", 1), ("aetherwork:storm_reed_fiber", 1)],
            &[("aetherwork:aether_torch", 6, 1.0)],
            "Soaks seasoned timber staves in luminous reed resin for six bright torches.",
        ),
        make_recipe(
            "aetherwork:craft_coal_aether_torch",
            "Bind Coal Torches",
            "aetherwork:hand",
            "Light",
            1,
            0,
            &[("aetherwork:aether_coal", 1), ("aetherwork:timber_plank", 1)],
            &[("aetherwork:aether_torch", 6, 1.0)],
            "Packs volatile Aether Coal onto timber staves for six long-burning torches.",
        ),
        make_recipe(
            "aetherwork:craft_drift_root_to_planks",
            "Reclaim Drift-Root Timber",
            "aetherwork:hand",
            "Building",
            1,
            0,
            &[("aetherwork:drift_root", 2)],
            &[("aetherwork:timber_plank", 2, 1.0)],
            "Splits gnarled Aerial Drift-Roots harvested beneath floating isles into seasoned timber planks.",
        ),
        make_recipe(
            "aetherwork:craft_sky_blossom_elixir",
            "Steep Sky-Blossom Elixir",
            "aetherwork:hand",
            "Consumable",
            1,
            0,
            &[
                ("aetherwork:sky_blossom_vine", 2),
                ("aetherwork:frost_berry", 1),
            ],
            &[("aetherwork:aether_elixir", 1, 1.0)],
            "Infuses luminous Aether Sky-Blossom bells with crushed Frost Berry into a restorative elixir.",
        ),
        make_recipe(
            "aetherwork:craft_kelp_fiber",
            "Ret Aether Kelp Fiber",
            "aetherwork:hand",
            "Material",
            1,
            0,
            &[("aetherwork:kelp_frond", 2)],
            &[("aetherwork:storm_reed_fiber", 2, 1.0)],
            "Dries and braids tough Aether Kelp fronds into flexible marine fiber.",
        ),
        make_recipe(
            "aetherwork:craft_seagrass_compost",
            "Compost Sea Meadow Grass",
            "aetherwork:hand",
            "Building",
            1,
            0,
            &[("aetherwork:seagrass_tuft", 3)],
            &[("aetherwork:rich_loam", 2, 1.0)],
            "Presses mineral-rich Sea Meadow Grass into fertile loam.",
        ),
        make_recipe(
            "aetherwork:craft_coral_aether_glass",
            "Fuse Coral Aether Glass",
            "aetherwork:hand",
            "Building",
            1,
            0,
            &[
                ("aetherwork:prism_coral", 1),
                ("aetherwork:desert_sand", 1),
            ],
            &[("aetherwork:aether_glass", 2, 1.0)],
            "Vitrifies crystalline Prism Coral with sunbaked sand into luminous Aether Glass.",
        ),
        make_recipe(
            "aetherwork:craft_abyssal_lantern",
            "Mount Abyssal Brass Lantern",
            "aetherwork:hand",
            "Light",
            1,
            0,
            &[
                ("aetherwork:abyssal_anemone", 1),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:brass_lantern", 2, 1.0)],
            "Seals a bioluminescent Abyssal Sea-Anemone inside a brass casing for two permanent lanterns.",
        ),
        make_recipe(
            "aetherwork:craft_lotus_salve",
            "Press Sun-Lotus Salve",
            "aetherwork:hand",
            "Consumable",
            1,
            0,
            &[
                ("aetherwork:lotus_pad", 2),
                ("aetherwork:frost_berry", 1),
            ],
            &[("aetherwork:vitality_salve", 1, 1.0)],
            "Crushes floating Sun-Lotus Pads with Frost Berry nectar into a soothing vitality salve.",
        ),
        make_recipe(
            "aetherwork:craft_thermal_vent",
            "Assemble Hydrothermal Vent",
            "aetherwork:field_bench",
            "Building",
            2,
            24,
            &[
                ("aetherwork:volcanic_basalt", 3),
                ("aetherwork:sulfur_crust", 1),
                ("aetherwork:magma_crust", 1),
            ],
            &[("aetherwork:thermal_vent", 1, 1.0)],
            "Rings a magma-warmed volcanic flue with sulfur deposits to recreate an abyssal vent chimney.",
        ),
        make_recipe(
            "aetherwork:craft_aether_crystal_spire",
            "Cut Aether Crystal Spires",
            "aetherwork:field_bench",
            "Building",
            2,
            20,
            &[("aetherwork:aether_crystal", 1)],
            &[("aetherwork:aether_crystal_spire", 2, 1.0)],
            "Cleaves a resonant Aether Crystal block into two faceted spire needles.",
        ),
        make_recipe(
            "aetherwork:craft_aether_crystal_cluster",
            "Cluster Prismatic Crystals",
            "aetherwork:field_bench",
            "Building",
            2,
            20,
            &[("aetherwork:aether_crystal", 2)],
            &[("aetherwork:aether_crystal_cluster", 6, 1.0)],
            "Arranges resonant shards into luminous multi-point geode druse rosettes.",
        ),
        // --- Field Bench, World Stations & Portable Variants ---
        make_recipe(
            "aetherwork:craft_millstone",
            "Build Millstone",
            "aetherwork:field_bench",
            "Station",
            1,
            20,
            &[
                ("aetherwork:storm_slate", 4),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:millstone", 1, 1.0)],
            "Dresses heavy Storm Slate grinding wheels on a timber frame to unlock Milling recipes.",
        ),
        make_recipe(
            "aetherwork:craft_loom",
            "Build Loom",
            "aetherwork:field_bench",
            "Station",
            1,
            20,
            &[
                ("aetherwork:timber_plank", 4),
                ("aetherwork:storm_reed_fiber", 2),
            ],
            &[("aetherwork:loom", 1, 1.0)],
            "Strings a reed-heddle timber Loom frame to weave mesh, yarn, and sails.",
        ),
        make_recipe(
            "aetherwork:craft_arc_furnace",
            "Build Arc Furnace",
            "aetherwork:field_bench",
            "Station",
            1,
            25,
            &[
                ("aetherwork:storm_slate", 6),
                ("aetherwork:river_gravel", 2),
                ("aetherwork:timber_plank", 1),
            ],
            &[("aetherwork:arc_furnace", 1, 1.0)],
            "Constructs a refractory Storm Slate hearth to smelt raw ores, glass, and alloys.",
        ),
        make_recipe(
            "aetherwork:craft_mixer_vat",
            "Build Mixer Vat",
            "aetherwork:field_bench",
            "Station",
            1,
            25,
            &[
                ("aetherwork:timber_plank", 4),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:storm_slate", 1),
            ],
            &[("aetherwork:mixer_vat", 1, 1.0)],
            "Coopered mixing vat for blending elixirs, glaze, batter, and Kin feed.",
        ),
        make_recipe(
            "aetherwork:craft_portable_workbench",
            "Craft Portable Workbench",
            "aetherwork:field_bench",
            "Station",
            2,
            45,
            &[
                ("aetherwork:workbench", 1),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:insulated_aether_mesh", 2),
            ],
            &[("aetherwork:portable_workbench", 1, 1.0)],
            "Builds a compact brass-geared bench that unlocks Workbench recipes anywhere you carry it.",
        ),
        make_recipe(
            "aetherwork:craft_portable_millstone",
            "Craft Portable Millstone",
            "aetherwork:field_bench",
            "Station",
            2,
            45,
            &[
                ("aetherwork:millstone", 1),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:iron_ingot", 2),
            ],
            &[("aetherwork:portable_millstone", 1, 1.0)],
            "Gear-driven hand quern that unlocks Millstone recipes anywhere in your pack.",
        ),
        make_recipe(
            "aetherwork:craft_portable_loom",
            "Craft Portable Loom",
            "aetherwork:field_bench",
            "Station",
            2,
            45,
            &[
                ("aetherwork:loom", 1),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:insulated_aether_mesh", 2),
            ],
            &[("aetherwork:portable_loom", 1, 1.0)],
            "Folding tension-frame Loom that unlocks weaving recipes while traveling.",
        ),
        make_recipe(
            "aetherwork:craft_portable_mixer_vat",
            "Craft Portable Mixer Vat",
            "aetherwork:field_bench",
            "Station",
            2,
            45,
            &[
                ("aetherwork:mixer_vat", 1),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:aether_glass", 2),
            ],
            &[("aetherwork:portable_mixer_vat", 1, 1.0)],
            "Sealed brass-agitated Flask Vat that unlocks Mixer recipes on the move.",
        ),
        make_recipe(
            "aetherwork:craft_portable_furnace",
            "Craft Portable Arc Furnace",
            "aetherwork:field_bench",
            "Station",
            2,
            45,
            &[
                ("aetherwork:arc_furnace", 1),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:insulated_aether_mesh", 2),
            ],
            &[("aetherwork:portable_furnace", 1, 1.0)],
            "Insulated pocket crucible that unlocks Arc Furnace smelting anywhere you carry it.",
        ),
        make_recipe(
            "aetherwork:craft_aether_orb",
            "Forge Aether Orbs",
            "aetherwork:field_bench",
            "Kin Care",
            1,
            0,
            &[("aetherwork:brass_casing", 1), ("aetherwork:copper_ingot", 1)],
            &[("aetherwork:aether_orb", 4, 1.0)],
            "Assembles four resonant Aether Orbs for bonding with wild Kin.",
        ),
        make_recipe(
            "aetherwork:craft_biome_dictionary",
            "Bind Biome Dictionary",
            "aetherwork:hand",
            "Exploration",
            1,
            0,
            &[
                ("aetherwork:timber_plank", 2),
                ("aetherwork:copper_ingot", 1),
                ("aetherwork:aetherbloom", 1),
            ],
            &[("aetherwork:biome_dictionary", 1, 1.0)],
            "Field atlas & compass that lists every biome (including modded ones) and points to the nearest instance.",
        ),
        make_recipe(
            "aetherwork:craft_copper_coil",
            "Wind Copper Coil",
            "aetherwork:field_bench",
            "Power",
            1,
            0,
            &[("aetherwork:copper_ingot", 2), ("aetherwork:brass_casing", 1)],
            &[("aetherwork:copper_coil_block", 2, 1.0)],
            "Winds conductive copper around a brass core for outpost grids.",
        ),
        make_recipe(
            "aetherwork:assemble_brass_casing",
            "Assemble Brass Casing",
            "aetherwork:field_bench",
            "Building",
            1,
            0,
            &[("aetherwork:brass_ingot", 2), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:brass_casing", 2, 1.0)],
            "Clads timber framing in storm-resistant alloyed brass plates.",
        ),
        make_recipe(
            "aetherwork:craft_brass_gear",
            "Mill Brass Gears",
            "aetherwork:field_bench",
            "Components",
            1,
            0,
            &[("aetherwork:brass_ingot", 2)],
            &[("aetherwork:brass_gear", 2, 1.0)],
            "Cuts precision interlocking brass gears for high-tier tools and machines.",
        ),
        make_recipe(
            "aetherwork:craft_windmill_bearing",
            "Assemble Zephyr Rotor Hub",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:timber_plank", 2),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:windmill_bearing", 1, 1.0)],
            "Mounts a geared iron axle inside a brass housing to drive a Zephyr Rotor.",
        ),
        make_recipe(
            "aetherwork:craft_windmill_sail",
            "Weave Canvas Vanes",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:timber_plank", 4),
                ("aetherwork:storm_reed_fiber", 4),
                ("aetherwork:copper_ingot", 1),
            ],
            &[("aetherwork:windmill_sail", 4, 1.0)],
            "Braces woven storm-reed canvas across timber spars to catch high-altitude wind.",
        ),
        make_recipe(
            "aetherwork:craft_water_wheel",
            "Assemble Hydro Turbine",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:timber_plank", 4),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:water_wheel", 1, 1.0)],
            "Balances copper-bound paddles around a geared brass hub to harvest flowing rivers.",
        ),
        make_recipe(
            "aetherwork:craft_mechanical_press",
            "Forge Stamping Ram",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:timber_plank", 2),
                ("aetherwork:brass_gear", 1),
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:mechanical_press", 1, 1.0)],
            "Forges a heavy iron stamping ram driven by a geared brass housing.",
        ),
        make_recipe(
            "aetherwork:knead_dough",
            "Knead Bread Dough",
            "aetherwork:field_bench",
            "Food",
            1,
            0,
            &[("aetherwork:golden_flour", 2)],
            &[("aetherwork:dough", 1, 1.0)],
            "Kneads milled Golden Flour into ready-to-bake Bread Dough.",
        ),
        make_recipe(
            "aetherwork:craft_shaft",
            "Turn Drive Axles",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:iron_ingot", 2)],
            &[("aetherwork:shaft", 4, 1.0)],
            "Turns forged iron into four straight Drive Axles for kinetic transmission.",
        ),
        make_recipe(
            "aetherwork:craft_cogwheel",
            "Assemble Clockwork Pinions",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:shaft", 1), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:cogwheel", 2, 1.0)],
            "Mounts toothed timber gear rings onto an iron Drive Axle.",
        ),
        make_recipe(
            "aetherwork:craft_large_cogwheel",
            "Assemble Large Pinion",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:shaft", 1), ("aetherwork:timber_plank", 4)],
            &[("aetherwork:large_cogwheel", 1, 1.0)],
            "Builds a wide-diameter pinion to step rotational speed up or down 2:1.",
        ),
        make_recipe(
            "aetherwork:craft_gearbox",
            "Assemble Bevel Junction",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:brass_casing", 1), ("aetherwork:cogwheel", 2)],
            &[("aetherwork:gearbox", 1, 1.0)],
            "Redirects rotational power 90 degrees across horizontal or vertical axes.",
        ),
        make_recipe(
            "aetherwork:craft_clutch",
            "Assemble Torque Coupler",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:shaft", 1),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:copper_ingot", 1),
            ],
            &[("aetherwork:clutch", 1, 1.0)],
            "Engages or disconnects downstream kinetic lines on demand.",
        ),
        make_recipe(
            "aetherwork:craft_gearshift",
            "Assemble Phase Reverser",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:cogwheel", 1),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:copper_ingot", 1),
            ],
            &[("aetherwork:gearshift", 1, 1.0)],
            "Inverts rotational direction along a kinetic axle when toggled.",
        ),
        make_recipe(
            "aetherwork:craft_mechanical_belt",
            "Weave Conveyor Belts",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:storm_reed_fiber", 4), ("aetherwork:shaft", 2)],
            &[("aetherwork:mechanical_belt", 2, 1.0)],
            "Links two aligned Drive Axles to transmit rotation and transport items.",
        ),
        make_recipe(
            "aetherwork:craft_conveyor_lift",
            "Assemble Conveyor Lift",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:brass_casing", 4),
                ("aetherwork:storm_reed_fiber", 3),
                ("aetherwork:shaft", 2),
            ],
            &[("aetherwork:conveyor_lift", 1, 1.0)],
            "Vertical conveyor column (2-20 blocks) that lifts or lowers items using KU.",
        ),
        make_recipe(
            "aetherwork:craft_mechanical_mixer",
            "Assemble Mechanical Mixer",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:cogwheel", 1),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:copper_ingot", 1),
            ],
            &[("aetherwork:mechanical_mixer", 1, 1.0)],
            "Kinetic whisk mixer that blends ingredients standalone or above a Conveyor Strap.",
        ),
        make_recipe(
            "aetherwork:craft_food_oven",
            "Assemble Hearth Tunnel Oven",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 3),
                ("aetherwork:brass_casing", 2),
                ("aetherwork:storm_reed_fiber", 1),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:shaft", 1),
            ],
            &[("aetherwork:food_oven", 1, 1.0)],
            "3x1x2 tunnel food oven with an internal kinetic belt and configurable speed & temperature.",
        ),
        make_recipe(
            "aetherwork:craft_raw_berry_tart",
            "Prepare Raw Berry Tart",
            "aetherwork:hand",
            "Food",
            1,
            0,
            &[("aetherwork:dough", 1), ("aetherwork:frost_berry", 2)],
            &[("aetherwork:raw_berry_tart", 1, 1.0)],
            "Unbaked frost berry tart ready for the Hearth Tunnel Oven.",
        ),
        make_recipe(
            "aetherwork:oven_bake_bread",
            "Tunnel-Bake Bread",
            "aetherwork:food_oven",
            "Food",
            1,
            60,
            &[("aetherwork:dough", 1)],
            &[("aetherwork:bread", 1, 1.0)],
            "Baked along a Hearth Tunnel Oven belt at 175–235 °C for 3.0 s.",
        ),
        make_recipe(
            "aetherwork:oven_roast_frost_berry",
            "Roast Frost Berry",
            "aetherwork:food_oven",
            "Food",
            1,
            44,
            &[("aetherwork:frost_berry", 1)],
            &[("aetherwork:roasted_frost_berry", 1, 1.0)],
            "Slow-roasted inside a Hearth Tunnel Oven at 120–170 °C for 2.2 s.",
        ),
        make_recipe(
            "aetherwork:oven_bake_frost_berry_tart",
            "Tunnel-Bake Frost Berry Tart",
            "aetherwork:food_oven",
            "Food",
            1,
            110,
            &[("aetherwork:raw_berry_tart", 1)],
            &[("aetherwork:frost_berry_tart", 1, 1.0)],
            "Crisped inside a Hearth Tunnel Oven at 160–210 °C for 5.5 s.",
        ),
        make_recipe(
            "aetherwork:craft_copper_pipe",
            "Forge Copper Fluid Pipes",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:copper_ingot", 3)],
            &[("aetherwork:copper_pipe", 4, 1.0)],
            "Low-pressure fluid/gas pipe (up to 150 PSI, 40 mB/tick flow).",
        ),
        make_recipe(
            "aetherwork:craft_iron_pipe",
            "Forge Iron Pressure Pipes",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:iron_ingot", 3)],
            &[("aetherwork:iron_pipe", 4, 1.0)],
            "Medium-pressure fluid/gas pipe (up to 350 PSI, 100 mB/tick flow).",
        ),
        make_recipe(
            "aetherwork:craft_brass_pipe",
            "Forge Brass High-Pressure Pipes",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:brass_ingot", 3)],
            &[("aetherwork:brass_pipe", 4, 1.0)],
            "High-pressure fluid/gas pipe (up to 800 PSI, 250 mB/tick flow).",
        ),
        make_recipe(
            "aetherwork:craft_mechanical_pump",
            "Assemble Mechanical Water Pump",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:copper_ingot", 4),
                ("aetherwork:cogwheel", 1),
                ("aetherwork:shaft", 1),
            ],
            &[("aetherwork:mechanical_pump", 1, 1.0)],
            "Kinetic pump that draws water from adjacent water blocks into connected pipes.",
        ),
        make_recipe(
            "aetherwork:craft_boiler_casing",
            "Forge Boiler Firebox Casing",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 4),
                ("aetherwork:storm_slate", 4),
            ],
            &[("aetherwork:boiler_casing", 4, 1.0)],
            "Pressure-rated casing for building variable-size Industrial Boilers (2x2x2 to 4x4x4).",
        ),
        make_recipe(
            "aetherwork:craft_multiblock_boiler",
            "Assemble Industrial Boiler Controller",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 2),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:storm_slate", 1),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:multiblock_boiler", 1, 1.0)],
            "Core controller for variable-size multiblock high-pressure steam boilers.",
        ),
        make_recipe(
            "aetherwork:craft_pressure_tank",
            "Forge Steam Pressure Tank",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 6),
                ("aetherwork:brass_ingot", 2),
            ],
            &[("aetherwork:pressure_tank", 1, 1.0)],
            "Stores pressurized steam (up to 400 PSI). Explodes violently if overpressured!",
        ),
        make_recipe(
            "aetherwork:craft_steam_turbine",
            "Assemble Steam Turbine",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 4),
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:shaft", 1),
                ("aetherwork:cogwheel", 1),
            ],
            &[("aetherwork:steam_turbine", 1, 1.0)],
            "T1 basic turbine converting piped steam into moderate rotational RPM & KU.",
        ),
        make_recipe(
            "aetherwork:craft_steam_turbine_t2",
            "Assemble High-Pressure Turbine (T2)",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 4),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:copper_ingot", 1),
                ("aetherwork:cogwheel", 1),
                ("aetherwork:aether_crystal", 1),
            ],
            &[("aetherwork:steam_turbine_t2", 1, 1.0)],
            "T2 high-pressure turbine with 4x KU capacity, dual exhaust, and 400 PSI scaling.",
        ),
        make_recipe(
            "aetherwork:craft_exhaust_tank",
            "Assemble Exhaust Capture Tank",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 4),
                ("aetherwork:iron_ingot", 1),
            ],
            &[("aetherwork:exhaust_tank", 1, 1.0)],
            "Captures piped CO2 exhaust gas from Industrial Boilers.",
        ),
        make_recipe(
            "aetherwork:craft_co2_filter",
            "Assemble CO2 Exhaust Filter",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:storm_reed_fiber", 1),
                ("aetherwork:storm_slate", 2),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:co2_filter", 1, 1.0)],
            "Scrubs piped CO2 exhaust gas cleanly from Industrial Boilers.",
        ),
        make_recipe(
            "aetherwork:craft_pipe_valve",
            "Forge Pipe Shutoff Valve",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:copper_ingot", 1),
                ("aetherwork:cogwheel", 1),
            ],
            &[("aetherwork:pipe_valve", 2, 1.0)],
            "Inline handwheel valve that opens or shuts off fluid and gas pipe lines.",
        ),
        make_recipe(
            "aetherwork:craft_pipe_flow_meter",
            "Forge Flow Check Valve",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:iron_ingot", 1),
                ("aetherwork:brass_ingot", 1),
            ],
            &[("aetherwork:pipe_flow_meter", 2, 1.0)],
            "One-way check valve with live flow-rate sight glass that prevents backflow.",
        ),
        make_recipe(
            "aetherwork:craft_pipe_regulator",
            "Assemble Pressure Regulator",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 3),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:copper_ingot", 1),
                ("aetherwork:cogwheel", 1),
            ],
            &[("aetherwork:pipe_regulator", 1, 1.0)],
            "One-way inline regulator capping downstream pressure to protect pipes and tanks.",
        ),
        make_recipe(
            "aetherwork:craft_pipe_governor",
            "Assemble Flow Governor",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 2),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:iron_ingot", 1),
                ("aetherwork:shaft", 1),
                ("aetherwork:cogwheel", 1),
            ],
            &[("aetherwork:pipe_governor", 1, 1.0)],
            "Centrifugal flyball governor capping inline pipe throughput in mB/tick.",
        ),
        make_recipe(
            "aetherwork:craft_liquid_fuel_canister",
            "Distill Coal-Tar Fuel",
            "aetherwork:mixer_vat",
            "Processing",
            1,
            30,
            &[
                ("aetherwork:coal_dust", 2),
                ("aetherwork:water_source", 1),
            ],
            &[("aetherwork:liquid_fuel_canister", 2, 1.0)],
            "High-yield coal-tar distillate for Industrial Boilers and Crucible Foundries (produces CO2 exhaust).",
        ),
        make_recipe(
            "aetherwork:craft_liquid_fuel_canister_raw",
            "Render Coal-Tar Fuel (Raw Coal)",
            "aetherwork:mixer_vat",
            "Kinetic",
            1,
            40,
            &[
                ("aetherwork:aether_coal", 2),
                ("aetherwork:water_source", 1),
            ],
            &[("aetherwork:liquid_fuel_canister", 1, 1.0)],
            "Early low-yield coal-tar rendering before building a Crushing Mill.",
        ),
        make_recipe(
            "aetherwork:craft_chute",
            "Forge Drop Hoppers",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:iron_ingot", 4)],
            &[("aetherwork:chute", 2, 1.0)],
            "Feeds items vertically between belts, machines, and storage.",
        ),
        make_recipe(
            "aetherwork:craft_funnel",
            "Craft Brass Funnels",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[("aetherwork:brass_ingot", 2), ("aetherwork:storm_reed_fiber", 2)],
            &[("aetherwork:funnel", 2, 1.0)],
            "Transfers items cleanly onto or off of Conveyor Belts.",
        ),
        make_recipe(
            "aetherwork:craft_mechanical_saw",
            "Assemble Rotary Saw",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:shaft", 1),
            ],
            &[("aetherwork:mechanical_saw", 1, 1.0)],
            "Drives a high-speed toothed blade for milling timber logs into planks.",
        ),
        make_recipe(
            "aetherwork:craft_encased_fan",
            "Assemble Bellows Blower",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:timber_plank", 2),
                ("aetherwork:shaft", 1),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:encased_fan", 1, 1.0)],
            "Drives an encased impeller for bulk washing, baking, and smelting.",
        ),
        make_recipe(
            "aetherwork:craft_steam_boiler",
            "Assemble Steam Boiler",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:copper_ingot", 4),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:steam_boiler", 1, 1.0)],
            "Boils water over fuel to supply high-capacity rotational Kinetic Units.",
        ),
        make_recipe(
            "aetherwork:craft_copper_dynamo",
            "Assemble Kinetic Dynamo",
            "aetherwork:field_bench",
            "Power",
            1,
            0,
            &[
                ("aetherwork:copper_coil_block", 1),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:shaft", 1),
            ],
            &[("aetherwork:copper_dynamo", 1, 1.0)],
            "T1 dynamo converting rotational KU into up to 600W of electrical power.",
        ),
        make_recipe(
            "aetherwork:craft_kinetic_dynamo_t2",
            "Assemble Industrial Dynamo (T2)",
            "aetherwork:field_bench",
            "Power",
            1,
            0,
            &[
                ("aetherwork:copper_coil_block", 3),
                ("aetherwork:brass_ingot", 2),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:aether_crystal", 1),
                ("aetherwork:shaft", 1),
            ],
            &[("aetherwork:kinetic_dynamo_t2", 1, 1.0)],
            "2x2x2 industrial dynamo generating up to 6,000W from high-capacity turbines.",
        ),
        make_recipe(
            "aetherwork:craft_refractory_brick",
            "Fire Refractory Brick",
            "aetherwork:field_bench",
            "Smelting",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 2),
                ("aetherwork:river_gravel", 2),
            ],
            &[("aetherwork:refractory_brick", 4, 1.0)],
            "Heat-resistant masonry used to construct Crucible Foundry multiblocks.",
        ),
        make_recipe(
            "aetherwork:craft_crucible_core",
            "Assemble Crucible Core",
            "aetherwork:field_bench",
            "Smelting",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 3),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:iron_ingot", 2),
                ("aetherwork:brass_ingot", 1),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:crucible_core", 1, 1.0)],
            "Controller for a 2x2x2..4x4x4 Crucible Foundry that melts ores (2x) and alloys metals.",
        ),
        make_recipe(
            "aetherwork:craft_crucible_spout",
            "Forge Crucible Pour Spout",
            "aetherwork:field_bench",
            "Smelting",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 2),
                ("aetherwork:copper_ingot", 1),
            ],
            &[("aetherwork:crucible_spout", 2, 1.0)],
            "Pours molten metals from a Crucible Foundry into Casting Tables or Basins.",
        ),
        make_recipe(
            "aetherwork:craft_casting_table",
            "Forge Casting Table",
            "aetherwork:field_bench",
            "Smelting",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 6),
                ("aetherwork:iron_ingot", 1),
            ],
            &[("aetherwork:casting_table", 1, 1.0)],
            "Single-ingot mold (144 mB) that cools molten metals into finished ingots.",
        ),
        make_recipe(
            "aetherwork:craft_casting_basin",
            "Forge Casting Basin",
            "aetherwork:field_bench",
            "Smelting",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 6),
                ("aetherwork:iron_ingot", 1),
            ],
            &[("aetherwork:casting_basin", 1, 1.0)],
            "Deep 9x batch mold (1,296 mB) that cools molten metals into ingot bundles.",
        ),
        make_recipe(
            "aetherwork:craft_crushing_mill",
            "Assemble Crushing Mill",
            "aetherwork:field_bench",
            "Kinetic",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:storm_slate", 2),
                ("aetherwork:cogwheel", 2),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:shaft", 1),
            ],
            &[("aetherwork:crushing_mill", 1, 1.0)],
            "Belt-fed dual-roller mill that pulverizes ores and coal into dust (2x yield).",
        ),
        make_recipe(
            "aetherwork:craft_ferrocrete",
            "Cast Ferrocrete",
            "aetherwork:field_bench",
            "Building",
            1,
            0,
            &[
                ("aetherwork:storm_slate", 2),
                ("aetherwork:river_gravel", 2),
                ("aetherwork:iron_dust", 1),
            ],
            &[("aetherwork:ferrocrete", 4, 1.0)],
            "Recreates weathered reinforced pre-Surge concrete from slate, gravel, and iron grit.",
        ),
        make_recipe(
            "aetherwork:craft_precursor_paving",
            "Lay Precursor Paving",
            "aetherwork:field_bench",
            "Building",
            1,
            0,
            &[
                ("aetherwork:ferrocrete", 2),
                ("aetherwork:storm_slate", 2),
            ],
            &[("aetherwork:precursor_paving", 4, 1.0)],
            "Cuts geometric boulevard tilework inspired by Kindred's ancient avenues.",
        ),
        make_recipe(
            "aetherwork:craft_precursor_alloy",
            "Assemble Precursor Alloy Girder",
            "aetherwork:field_bench",
            "Building",
            2,
            0,
            &[
                ("aetherwork:steel_ingot", 2),
                ("aetherwork:tin_ingot", 1),
            ],
            &[("aetherwork:precursor_alloy", 2, 1.0)],
            "Rivets steel and tin into gunmetal-grade structural girders matching ruins framing.",
        ),
        make_recipe(
            "aetherwork:craft_surge_conduit",
            "Wire Surge-Fused Conduit",
            "aetherwork:field_bench",
            "Components",
            2,
            0,
            &[
                ("aetherwork:precursor_alloy", 2),
                ("aetherwork:copper_coil_block", 2),
                ("aetherwork:aether_crystal", 1),
            ],
            &[("aetherwork:surge_conduit", 2, 1.0)],
            "Houses resonant Aether power coils inside armored Precursor trunking.",
        ),
        // ---- Modular Tool Forging (Clockwork Forgecraft) ----
        make_recipe(
            "aetherwork:craft_forge_anvil",
            "Assemble Tinker's Bench",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:iron_ingot", 4),
                ("aetherwork:brass_casing", 1),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:forge_anvil", 1, 1.0)],
            "Assembles forged tool heads, handles, and collars; repairs and augments alloy tools.",
        ),
        make_recipe(
            "aetherwork:craft_pattern_blank",
            "Press Blank Brass Pattern",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:brass_sheet", 2),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:pattern_blank", 2, 1.0)],
            "Reusable brass template base carved into casting molds for a Casting Table.",
        ),
        make_recipe(
            "aetherwork:craft_wrench",
            "Forge Tinker's Spanner",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:brass_ingot", 2),
                ("aetherwork:iron_ingot", 1),
                ("aetherwork:brass_gear", 1),
            ],
            &[("aetherwork:wrench", 1, 1.0)],
            "Precision brass spanner for rotating kinetic shafts, valves, pipes, and belts.",
        ),
        make_recipe(
            "aetherwork:craft_pattern_pick_head",
            "Etch Pickaxe Head Pattern",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:pattern_blank", 1),
                ("aetherwork:storm_slate", 1),
            ],
            &[("aetherwork:pattern_pick_head", 1, 1.0)],
            "Reusable Casting Table mold (288 mB molten metal) for Pickaxe Heads.",
        ),
        make_recipe(
            "aetherwork:craft_pattern_axe_head",
            "Etch Hatchet Head Pattern",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:pattern_blank", 1),
                ("aetherwork:timber_plank", 1),
            ],
            &[("aetherwork:pattern_axe_head", 1, 1.0)],
            "Reusable Casting Table mold (288 mB molten metal) for Hatchet Heads.",
        ),
        make_recipe(
            "aetherwork:craft_pattern_blade",
            "Etch Forge Blade Pattern",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:pattern_blank", 1),
                ("aetherwork:copper_ingot", 1),
            ],
            &[("aetherwork:pattern_blade", 1, 1.0)],
            "Reusable Casting Table mold (288 mB molten metal) for Forge Blades.",
        ),
        make_recipe(
            "aetherwork:craft_pattern_handle",
            "Etch Tool Handle Pattern",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:pattern_blank", 1),
                ("aetherwork:timber_log", 1),
            ],
            &[("aetherwork:pattern_handle", 1, 1.0)],
            "Reusable Casting Table mold (144 mB molten metal) for Tool Handles.",
        ),
        make_recipe(
            "aetherwork:craft_pattern_collar",
            "Etch Riveted Collar Pattern",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:pattern_blank", 1),
                ("aetherwork:brass_ingot", 1),
            ],
            &[("aetherwork:pattern_collar", 1, 1.0)],
            "Reusable Casting Table mold (144 mB molten metal) for Riveted Collars.",
        ),
        make_recipe(
            "aetherwork:craft_part_handle_timber",
            "Whittle Timber Tool Handle",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[("aetherwork:timber_plank", 2)],
            &[("aetherwork:part_handle_timber", 1, 1.0)],
            "Lightweight starter handle for modular forged tools.",
        ),
        make_recipe(
            "aetherwork:craft_part_handle_slate",
            "Shape Slate Tool Handle",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[("aetherwork:storm_slate", 2)],
            &[("aetherwork:part_handle_slate", 1, 1.0)],
            "Sturdy stone handle for early forged tool assemblies.",
        ),
        make_recipe(
            "aetherwork:cast_bronze_pick_head",
            "Cast Bronze Pickaxe Head",
            "aetherwork:casting_table",
            "Smelting",
            1,
            40,
            &[
                ("aetherwork:pattern_pick_head", 1),
                ("aetherwork:bronze_ingot", 2),
            ],
            &[("aetherwork:part_pick_head_bronze", 1, 1.0)],
            "Pour 288 mB molten Bronze over a Pickaxe Head Pattern (pattern is reused).",
        ),
        make_recipe(
            "aetherwork:cast_steel_pick_head",
            "Cast Steel Pickaxe Head",
            "aetherwork:casting_table",
            "Smelting",
            2,
            45,
            &[
                ("aetherwork:pattern_pick_head", 1),
                ("aetherwork:steel_ingot", 2),
            ],
            &[("aetherwork:part_pick_head_steel", 1, 1.0)],
            "Pour 288 mB molten Steel over a Pickaxe Head Pattern (pattern is reused).",
        ),
        make_recipe(
            "aetherwork:cast_electrum_blade",
            "Cast Electrum Forge Blade",
            "aetherwork:casting_table",
            "Smelting",
            2,
            45,
            &[
                ("aetherwork:pattern_blade", 1),
                ("aetherwork:electrum_ingot", 2),
            ],
            &[("aetherwork:part_blade_electrum", 1, 1.0)],
            "Pour 288 mB molten Electrum over a Blade Pattern (pattern is reused).",
        ),
        make_recipe(
            "aetherwork:forge_example_bronze_pickaxe",
            "Assemble Bronze Forged Pickaxe",
            "aetherwork:forge_anvil",
            "Tools",
            1,
            0,
            &[
                ("aetherwork:part_pick_head_bronze", 1),
                ("aetherwork:part_handle_timber", 1),
                ("aetherwork:part_collar_copper", 1),
            ],
            &[("aetherwork:forged_pickaxe@bronze.timber.copper.none", 1, 1.0)],
            "Assemble Head + Handle + Collar on a Tinker's Bench. Repair with Bronze Ingots.",
        ),
        make_recipe(
            "aetherwork:forge_example_steel_pickaxe",
            "Assemble Steel Forged Pickaxe",
            "aetherwork:forge_anvil",
            "Tools",
            2,
            0,
            &[
                ("aetherwork:part_pick_head_steel", 1),
                ("aetherwork:part_handle_bronze", 1),
                ("aetherwork:part_collar_brass", 1),
            ],
            &[("aetherwork:forged_pickaxe@steel.bronze.brass.none", 1, 1.0)],
            "Assemble Head + Handle + Collar on a Tinker's Bench. Repair with Steel Ingots.",
        ),
        make_recipe(
            "aetherwork:forge_example_electrum_blade",
            "Assemble Electrum Forged Blade",
            "aetherwork:forge_anvil",
            "Tools",
            2,
            0,
            &[
                ("aetherwork:part_blade_electrum", 1),
                ("aetherwork:part_handle_steel", 1),
                ("aetherwork:part_collar_brass", 1),
            ],
            &[("aetherwork:forged_blade@electrum.steel.brass.none", 1, 1.0)],
            "Assemble Head + Handle + Collar on a Tinker's Bench. Repair with Electrum Ingots.",
        ),
        // ---- Underground Crude Oil & Fractional Distillation ----
        make_recipe(
            "aetherwork:craft_distillation_still",
            "Build Fractional Distillation Still",
            "aetherwork:field_bench",
            "Kinetic",
            2,
            0,
            &[
                ("aetherwork:iron_ingot", 4),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:aether_glass", 2),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:distillation_still", 1, 1.0)],
            "Refines Crude Oil into high-density Refined Fuel, Bitumen Pitch, Volatile Naphtha, and CO2.",
        ),
        make_recipe(
            "aetherwork:distill_crude_oil",
            "Distill Crude Oil",
            "aetherwork:distillation_still",
            "Processing",
            2,
            40,
            &[("aetherwork:crude_oil_canister", 2)],
            &[
                ("aetherwork:refined_fuel_canister", 2, 1.0),
                ("aetherwork:bitumen_pitch", 1, 1.0),
                ("aetherwork:naphtha_solvent", 1, 1.0),
            ],
            "Steam- or fuel-heated fractional cracking of Crude Oil (2x boiler efficiency).",
        ),
        make_recipe(
            "aetherwork:distill_tar_shale",
            "Retort Oil-Bearing Tar Shale",
            "aetherwork:distillation_still",
            "Processing",
            2,
            45,
            &[("aetherwork:tar_shale", 2)],
            &[
                ("aetherwork:refined_fuel_canister", 1, 1.0),
                ("aetherwork:bitumen_pitch", 2, 1.0),
            ],
            "Extracts fuel oil and carbon-rich Bitumen Pitch from mined Tar Shale.",
        ),
        make_recipe(
            "aetherwork:crush_tar_shale",
            "Crush Tar Shale",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:tar_shale", 1)],
            &[("aetherwork:bitumen_pitch", 2, 1.0)],
            "Pulverizes Tar Shale into 2x Bitumen Pitch (rich Crucible Carbon feedstock).",
        ),
        make_recipe(
            "aetherwork:compact_gravel_to_slate",
            "Dress Storm Slate",
            "aetherwork:field_bench",
            "Building",
            1,
            15,
            &[("aetherwork:river_gravel", 2)],
            &[("aetherwork:storm_slate", 2, 1.0)],
            "Compresses rough river gravel into solid Storm-Hardened Slate blocks.",
        ),
        // --- Tiered Harvesting & Mining Tools ---
        make_recipe(
            "aetherwork:craft_slate_pickaxe",
            "Craft Slate Pickaxe",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[("aetherwork:storm_slate", 3), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:slate_pickaxe", 1, 1.0)],
            "Knaps a chipped slate pickaxe capable of mining Copper and Zinc seams.",
        ),
        make_recipe(
            "aetherwork:craft_copper_pickaxe",
            "Forge Copper Pickaxe",
            "aetherwork:field_bench",
            "Tools",
            1,
            25,
            &[("aetherwork:copper_ingot", 3), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:copper_pickaxe", 1, 1.0)],
            "Tempered copper pickaxe able to extract Iron and Gold veins.",
        ),
        make_recipe(
            "aetherwork:craft_iron_pickaxe",
            "Forge Iron Pickaxe",
            "aetherwork:field_bench",
            "Tools",
            2,
            35,
            &[
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:brass_gear", 1),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:iron_pickaxe", 1, 1.0)],
            "Reinforced iron pickaxe tough enough to shatter Aetherium and Aether Crystals.",
        ),
        make_recipe(
            "aetherwork:craft_aetherium_pickaxe",
            "Forge Aetherium Pickaxe",
            "aetherwork:field_bench",
            "Tools",
            3,
            50,
            &[
                ("aetherwork:aetherium_ingot", 3),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:aetherium_pickaxe", 1, 1.0)],
            "Luminous masterwork pickaxe that illuminates tunnels and triples ore yields.",
        ),
        make_recipe(
            "aetherwork:craft_slate_axe",
            "Craft Slate Axe",
            "aetherwork:field_bench",
            "Tools",
            1,
            0,
            &[("aetherwork:storm_slate", 3), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:slate_axe", 1, 1.0)],
            "Heavy slate hatchet that fells timber faster with bonus logs.",
        ),
        make_recipe(
            "aetherwork:craft_copper_axe",
            "Forge Copper Axe",
            "aetherwork:field_bench",
            "Tools",
            1,
            25,
            &[("aetherwork:copper_ingot", 3), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:copper_axe", 1, 1.0)],
            "Balanced copper woodsman axe for rapid timber harvesting.",
        ),
        make_recipe(
            "aetherwork:craft_iron_axe",
            "Forge Iron Axe",
            "aetherwork:field_bench",
            "Tools",
            2,
            35,
            &[
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:brass_gear", 1),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:iron_axe", 1, 1.0)],
            "Hardened iron broad-axe yielding +2 bonus timber per tree.",
        ),
        make_recipe(
            "aetherwork:craft_aetherium_axe",
            "Forge Aetherium Axe",
            "aetherwork:field_bench",
            "Tools",
            3,
            50,
            &[
                ("aetherwork:aetherium_ingot", 3),
                ("aetherwork:brass_gear", 2),
                ("aetherwork:timber_plank", 2),
            ],
            &[("aetherwork:aetherium_axe", 1, 1.0)],
            "Arc-honed Aetherium great-axe that glows in dark forests.",
        ),
        // --- Weapons, Shields & Charms ---
        make_recipe(
            "aetherwork:craft_slate_spear",
            "Craft Slate Spear",
            "aetherwork:field_bench",
            "Combat",
            1,
            0,
            &[("aetherwork:storm_slate", 2), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:slate_spear", 1, 1.0)],
            "Simple slate-tipped hunting spear for early defense.",
        ),
        make_recipe(
            "aetherwork:forge_copper_spear",
            "Forge Copper Spear",
            "aetherwork:field_bench",
            "Combat",
            1,
            40,
            &[("aetherwork:copper_ingot", 3), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:copper_spear", 1, 1.0)],
            "Hammers a sturdy copper spearhead onto a seasoned timber shaft.",
        ),
        make_recipe(
            "aetherwork:forge_brass_halberd",
            "Forge Brass Halberd",
            "aetherwork:field_bench",
            "Combat",
            2,
            45,
            &[("aetherwork:brass_ingot", 3), ("aetherwork:timber_plank", 2)],
            &[("aetherwork:brass_halberd", 1, 1.0)],
            "Long-reach alloyed brass polearm balanced for sweeping strikes.",
        ),
        make_recipe(
            "aetherwork:forge_iron_broadsword",
            "Forge Iron Broadsword",
            "aetherwork:field_bench",
            "Combat",
            2,
            55,
            &[
                ("aetherwork:iron_ingot", 3),
                ("aetherwork:brass_gear", 1),
                ("aetherwork:timber_plank", 1),
            ],
            &[("aetherwork:iron_broadsword", 1, 1.0)],
            "Full-tang forged iron blade capable of fending off deep-cavern Kin.",
        ),
        make_recipe(
            "aetherwork:forge_copper_buckler",
            "Forge Copper Buckler",
            "aetherwork:field_bench",
            "Defense",
            1,
            45,
            &[("aetherwork:copper_ingot", 4), ("aetherwork:brass_casing", 1)],
            &[("aetherwork:copper_buckler", 1, 1.0)],
            "Rivets heavy copper plating onto a braced buckler frame.",
        ),
        make_recipe(
            "aetherwork:forge_iron_buckler",
            "Forge Iron Buckler",
            "aetherwork:field_bench",
            "Defense",
            2,
            55,
            &[("aetherwork:iron_ingot", 4), ("aetherwork:brass_casing", 1)],
            &[("aetherwork:iron_buckler", 1, 1.0)],
            "Heavy riveted iron shield granting +40 shield and 25% damage reduction.",
        ),
        make_recipe(
            "aetherwork:craft_aegis_ward_charm",
            "Craft Aegis Ward Charm",
            "aetherwork:field_bench",
            "Defense",
            2,
            75,
            &[
                ("aetherwork:storm_capacitor_core", 1),
                ("aetherwork:kin_essence", 3),
                ("aetherwork:insulated_aether_mesh", 1),
            ],
            &[("aetherwork:aegis_ward_charm", 1, 1.0)],
            "Tunes a personal kinetic shield talisman to deflect hostile Kin strikes.",
        ),
        // --- Lights & Consumables at Bench ---
        make_recipe(
            "aetherwork:craft_brass_lantern",
            "Craft Brass Storm Lantern",
            "aetherwork:field_bench",
            "Light",
            1,
            15,
            &[
                ("aetherwork:brass_casing", 1),
                ("aetherwork:aether_glass", 1),
                ("aetherwork:aether_crystal", 1),
            ],
            &[("aetherwork:brass_lantern", 1, 1.0)],
            "Encases an illuminated Aether Crystal inside a weatherproof brass lantern.",
        ),
        make_recipe(
            "aetherwork:brew_vitality_salve",
            "Brew Vitality Salve",
            "aetherwork:field_bench",
            "Consumable",
            1,
            30,
            &[
                ("aetherwork:frost_berry", 2),
                ("aetherwork:storm_reed_fiber", 1),
            ],
            &[("aetherwork:vitality_salve", 2, 1.0)],
            "Grinds frost berries with reed nectar into soothing field salves.",
        ),
        make_recipe(
            "aetherwork:distill_aether_elixir",
            "Distill Aether Elixir",
            "aetherwork:field_bench",
            "Consumable",
            2,
            50,
            &[
                ("aetherwork:vitality_salve", 1),
                ("aetherwork:kin_essence", 2),
                ("aetherwork:aether_glass", 1),
            ],
            &[("aetherwork:aether_elixir", 1, 1.0)],
            "Infuses Vitality Salve with Kin Essence for rapid recovery and shielding.",
        ),
        make_recipe(
            "aetherwork:craft_healing_crystal",
            "Craft Healing Crystal",
            "aetherwork:field_bench",
            "Station",
            2,
            60,
            &[
                ("aetherwork:aether_crystal", 2),
                ("aetherwork:aether_orb", 2),
                ("aetherwork:brass_casing", 1),
            ],
            &[("aetherwork:healing_crystal", 1, 1.0)],
            "Forges a floating pink Healing Crystal with 6 Kin orb slots to restore your party.",
        ),
        make_recipe(
            "aetherwork:craft_lightning_rod",
            "Lightning Rod",
            "aetherwork:field_bench",
            "Kinetics",
            1,
            25,
            &[
                ("aetherwork:copper_ingot", 3),
                ("aetherwork:brass_ingot", 1),
            ],
            &[("aetherwork:lightning_rod", 1, 1.0)],
            "Captures thunderstorm lightning strikes under open sky to recharge Aether batteries.",
        ),
        // --- Stamping Ram ---
        make_recipe(
            "aetherwork:press_copper_sheet",
            "Stamp Copper Sheet",
            "aetherwork:mechanical_press",
            "Kinetics",
            1,
            30,
            &[("aetherwork:copper_ingot", 1)],
            &[("aetherwork:copper_sheet", 1, 1.0)],
            "Flattens Copper Ingots into Copper Sheets under a Stamping Ram.",
        ),
        make_recipe(
            "aetherwork:press_iron_sheet",
            "Stamp Iron Sheet",
            "aetherwork:mechanical_press",
            "Kinetics",
            1,
            30,
            &[("aetherwork:iron_ingot", 1)],
            &[("aetherwork:iron_sheet", 1, 1.0)],
            "Flattens Iron Ingots into Iron Sheets under a Stamping Ram.",
        ),
        make_recipe(
            "aetherwork:press_gold_sheet",
            "Stamp Gold Sheet",
            "aetherwork:mechanical_press",
            "Kinetics",
            1,
            30,
            &[("aetherwork:gold_ingot", 1)],
            &[("aetherwork:gold_sheet", 1, 1.0)],
            "Flattens Gold Ingots into Gold Sheets under a Stamping Ram.",
        ),
        make_recipe(
            "aetherwork:press_brass_sheet",
            "Stamp Brass Sheet",
            "aetherwork:mechanical_press",
            "Kinetics",
            1,
            30,
            &[("aetherwork:brass_ingot", 1)],
            &[("aetherwork:brass_sheet", 1, 1.0)],
            "Flattens Brass Ingots into Brass Sheets under a Stamping Ram.",
        ),
        // --- Millstone ---
        make_recipe(
            "aetherwork:mill_wheat_flour",
            "Mill Wheat Flour",
            "aetherwork:millstone",
            "Agriculture",
            1,
            30,
            &[("aetherwork:sun_wheat_sheaf", 3)],
            &[("aetherwork:wheat_flour", 6, 1.0)],
            "Grinds Sun Wheat Sheaves into fine Wheat Flour for dough and baking.",
        ),
        make_recipe(
            "aetherwork:mill_sun_wheat",
            "Mill Sun Wheat",
            "aetherwork:millstone",
            "Agriculture",
            1,
            40,
            &[("aetherwork:sun_wheat_sheaf", 2)],
            &[
                ("aetherwork:golden_flour", 3, 1.0),
                ("aetherwork:sun_wheat_seeds", 1, 0.5),
            ],
            "Grinds harvested sheaves into Golden Flour with a chance to recover seeds.",
        ),
        make_recipe(
            "aetherwork:thresh_sun_wheat_seeds",
            "Thresh Sun Wheat Seeds",
            "aetherwork:millstone",
            "Agriculture",
            1,
            20,
            &[("aetherwork:sun_wheat_sheaf", 1)],
            &[("aetherwork:sun_wheat_seeds", 2, 1.0)],
            "Separates viable Sun Wheat Seeds cleanly from harvested sheaves.",
        ),
        make_recipe(
            "aetherwork:compost_rich_loam",
            "Compost Rich Loam",
            "aetherwork:millstone",
            "Agriculture",
            1,
            25,
            &[("aetherwork:leaf_foliage", 4), ("aetherwork:desert_sand", 1)],
            &[("aetherwork:rich_loam", 2, 1.0)],
            "Mulches leaves and silt into fertile irrigated farmland.",
        ),
        make_recipe(
            "aetherwork:crush_slate_to_gravel",
            "Crush Slate Gravel",
            "aetherwork:millstone",
            "Building",
            1,
            20,
            &[("aetherwork:storm_slate", 2)],
            &[("aetherwork:river_gravel", 2, 1.0)],
            "Pulverizes Storm Slate blocks into coarse river gravel.",
        ),
        make_recipe(
            "aetherwork:grind_gravel_to_sand",
            "Grind Silica Sand",
            "aetherwork:millstone",
            "Building",
            1,
            20,
            &[("aetherwork:river_gravel", 2)],
            &[("aetherwork:desert_sand", 2, 1.0)],
            "Grinds crushed gravel into fine silica sand for glassblowing.",
        ),
        // --- Loom Press ---
        make_recipe(
            "aetherwork:spin_storm_insulation",
            "Weave Storm Insulation",
            "aetherwork:loom_press",
            "Components",
            1,
            60,
            &[("aetherwork:storm_reed_fiber", 4)],
            &[("aetherwork:insulated_aether_mesh", 1, 1.0)],
            "Compresses storm reeds into lightning-proof dielectric cloth.",
        ),
        make_recipe(
            "aetherwork:shred_bamboo_fiber",
            "Shred Bamboo Fiber",
            "aetherwork:loom_press",
            "Components",
            1,
            20,
            &[("aetherwork:bamboo_culm", 2)],
            &[("aetherwork:storm_reed_fiber", 2, 1.0)],
            "Pulps fibrous Bamboo Culms into usable weaving fibers.",
        ),
        // --- Mixer Vat ---
        make_recipe(
            "aetherwork:press_kin_ration",
            "Press Hearty Kin Treat",
            "aetherwork:mixer_vat",
            "Kin Care",
            1,
            50,
            &[("aetherwork:golden_flour", 2), ("aetherwork:frost_berry", 1)],
            &[("aetherwork:hearty_kin_treat", 2, 1.0)],
            "Combines flour and Frost Berries into nourishing Kin rations.",
        ),
        make_recipe(
            "aetherwork:mix_bread_dough",
            "Mix Bread Dough",
            "aetherwork:mixer_vat",
            "Food",
            1,
            25,
            &[("aetherwork:golden_flour", 2), ("aetherwork:water_source", 1)],
            &[("aetherwork:dough", 2, 1.0)],
            "Hydrates milled Golden Flour into two loaves' worth of Bread Dough.",
        ),
        make_recipe(
            "aetherwork:infuse_frost_capacitor",
            "Condense Frost Capacitor",
            "aetherwork:mixer_vat",
            "Power",
            2,
            55,
            &[
                ("aetherwork:snow_clump", 4),
                ("aetherwork:copper_ingot", 2),
                ("aetherwork:frost_berry", 1),
            ],
            &[("aetherwork:frost_capacitor", 1, 1.0)],
            "Binds packed snow and conductive copper for high-efficiency cooling.",
        ),
        make_recipe(
            "aetherwork:seed_meadow_turf",
            "Seed Meadow Turf",
            "aetherwork:mixer_vat",
            "Terrain",
            1,
            25,
            &[("aetherwork:rich_loam", 2), ("aetherwork:sun_wheat_seeds", 1)],
            &[("aetherwork:meadow_turf", 2, 1.0)],
            "Cultures lush meadow grass across fertile Rich Loam sod.",
        ),
        make_recipe(
            "aetherwork:culture_tropical_turf",
            "Culture Tropical Turf",
            "aetherwork:mixer_vat",
            "Terrain",
            1,
            25,
            &[("aetherwork:rich_loam", 2), ("aetherwork:bamboo_culm", 2)],
            &[("aetherwork:tropical_turf", 2, 1.0)],
            "Blends tropical shoots into vibrant jungle sod blocks.",
        ),
        make_recipe(
            "aetherwork:infuse_lavender_turf",
            "Infuse Lavender Turf",
            "aetherwork:mixer_vat",
            "Terrain",
            1,
            25,
            &[("aetherwork:rich_loam", 2), ("aetherwork:kin_essence", 1)],
            &[("aetherwork:lavender_turf", 2, 1.0)],
            "Tints meadow loam with luminous Kin essence for lavender fields.",
        ),
        make_recipe(
            "aetherwork:freeze_permafrost_turf",
            "Chill Permafrost Turf",
            "aetherwork:mixer_vat",
            "Terrain",
            1,
            25,
            &[("aetherwork:rich_loam", 2), ("aetherwork:snow_clump", 2)],
            &[("aetherwork:permafrost_turf", 2, 1.0)],
            "Compacts packed snow into frost-hardened highland turf.",
        ),
        make_recipe(
            "aetherwork:soak_peat_mud",
            "Soak Bayou Peat Mud",
            "aetherwork:mixer_vat",
            "Terrain",
            1,
            20,
            &[("aetherwork:rich_loam", 2), ("aetherwork:water_source", 1)],
            &[("aetherwork:peat_mud", 2, 1.0)],
            "Saturates rich loam into dark marshland peat mud.",
        ),
        make_recipe(
            "aetherwork:cultivate_cavern_moss",
            "Cultivate Cavern Moss",
            "aetherwork:mixer_vat",
            "Terrain",
            1,
            25,
            &[("aetherwork:leaf_foliage", 2), ("aetherwork:kin_essence", 1)],
            &[("aetherwork:cavern_moss", 2, 1.0)],
            "Cultures softly glowing moss mats for subterranean builds.",
        ),
        make_recipe(
            "aetherwork:melt_snow_water",
            "Melt Snow Flask",
            "aetherwork:mixer_vat",
            "Fluid",
            1,
            20,
            &[("aetherwork:snow_clump", 4)],
            &[("aetherwork:water_source", 2, 1.0)],
            "Melts four packed snow clumps into fresh Aether Water Flasks.",
        ),
        make_recipe(
            "aetherwork:press_cactus_water",
            "Press Cactus Water",
            "aetherwork:mixer_vat",
            "Fluid",
            1,
            20,
            &[("aetherwork:cactus_segment", 2)],
            &[("aetherwork:water_source", 1, 1.0)],
            "Extracts clean hydration from desert saguaro cactus segments.",
        ),
        // --- Arc Smelter ---
        make_recipe(
            "aetherwork:smelt_copper_ingot",
            "Smelt Copper Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            35,
            &[("aetherwork:raw_copper", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:copper_ingot", 2, 1.0)],
            "Smelts raw copper ore with Aether Coal into conductive Copper Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_zinc_ingot",
            "Smelt Zinc Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            35,
            &[("aetherwork:raw_zinc", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:zinc_ingot", 2, 1.0)],
            "Refines pale raw zinc ore into bright Zinc Ingots.",
        ),
        make_recipe(
            "aetherwork:alloy_brass_ingot",
            "Alloy Brass Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            40,
            &[
                ("aetherwork:copper_ingot", 1),
                ("aetherwork:zinc_ingot", 1),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:brass_ingot", 2, 1.0)],
            "Fuses copper and zinc in an electric arc into corrosion-proof Brass Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_iron_ingot",
            "Smelt Iron Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            45,
            &[("aetherwork:raw_iron", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:iron_ingot", 2, 1.0)],
            "Reduces hematite iron ore into tough forged Iron Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_gold_ingot",
            "Smelt Gold Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            55,
            &[("aetherwork:raw_gold", 2), ("aetherwork:aether_coal", 2)],
            &[("aetherwork:gold_ingot", 2, 1.0)],
            "Purifies raw gold nuggets into gleaming conductive Gold Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_tin_ingot",
            "Smelt Tin Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            32,
            &[("aetherwork:raw_tin", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:tin_ingot", 2, 1.0)],
            "Smelts soft raw tin ore into workable Tin Ingots for bronze alloying.",
        ),
        make_recipe(
            "aetherwork:smelt_silver_ingot",
            "Smelt Silver Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            50,
            &[("aetherwork:raw_silver", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:silver_ingot", 2, 1.0)],
            "Refines raw silver ore into bright conductive Silver Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_lead_ingot",
            "Smelt Lead Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            40,
            &[("aetherwork:raw_lead", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:lead_ingot", 2, 1.0)],
            "Casts heavy raw lead ore into dense Lead Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_aluminum_ingot",
            "Smelt Aluminum Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            55,
            &[("aetherwork:raw_aluminum", 2), ("aetherwork:aether_coal", 2)],
            &[("aetherwork:aluminum_ingot", 2, 1.0)],
            "Refines light bauxite ore into crisp Aluminum Ingots.",
        ),
        // ---- Alloys ----
        make_recipe(
            "aetherwork:alloy_bronze_ingot",
            "Alloy Bronze Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            38,
            &[
                ("aetherwork:copper_ingot", 1),
                ("aetherwork:tin_ingot", 1),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:bronze_ingot", 2, 1.0)],
            "Fuses copper and tin into durable clockwork Bronze Ingots.",
        ),
        make_recipe(
            "aetherwork:alloy_steel_ingot",
            "Alloy Steel Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            60,
            &[
                ("aetherwork:iron_ingot", 1),
                ("aetherwork:coal_dust", 1),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:steel_ingot", 2, 1.0)],
            "Carburizes molten iron with pulverized coal dust into high-strength Steel.",
        ),
        make_recipe(
            "aetherwork:alloy_electrum_ingot",
            "Alloy Electrum Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            52,
            &[
                ("aetherwork:gold_ingot", 1),
                ("aetherwork:silver_ingot", 1),
                ("aetherwork:aether_coal", 1),
            ],
            &[("aetherwork:electrum_ingot", 2, 1.0)],
            "Blends gold and silver into gleaming conductive Electrum Ingots.",
        ),
        // ---- Dust Smelting (from Crushing Mill) ----
        make_recipe(
            "aetherwork:smelt_copper_dust",
            "Smelt Copper Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            24,
            &[("aetherwork:copper_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:copper_ingot", 2, 1.0)],
            "Sinters crushed copper dust into clean Copper Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_zinc_dust",
            "Smelt Zinc Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            24,
            &[("aetherwork:zinc_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:zinc_ingot", 2, 1.0)],
            "Sinters crushed zinc dust into bright Zinc Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_tin_dust",
            "Smelt Tin Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            22,
            &[("aetherwork:tin_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:tin_ingot", 2, 1.0)],
            "Sinters crushed tin dust into workable Tin Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_iron_dust",
            "Smelt Iron Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            30,
            &[("aetherwork:iron_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:iron_ingot", 2, 1.0)],
            "Sinters crushed iron dust into forged Iron Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_silver_dust",
            "Smelt Silver Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            32,
            &[("aetherwork:silver_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:silver_ingot", 2, 1.0)],
            "Sinters crushed silver dust into bright Silver Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_lead_dust",
            "Smelt Lead Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            28,
            &[("aetherwork:lead_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:lead_ingot", 2, 1.0)],
            "Sinters crushed lead dust into dense Lead Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_gold_dust",
            "Smelt Gold Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            34,
            &[("aetherwork:gold_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:gold_ingot", 2, 1.0)],
            "Sinters crushed gold dust into pure Gold Ingots.",
        ),
        make_recipe(
            "aetherwork:smelt_aluminum_dust",
            "Smelt Aluminum Dust",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            36,
            &[("aetherwork:aluminum_dust", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:aluminum_ingot", 2, 1.0)],
            "Sinters crushed bauxite dust into crisp Aluminum Ingots.",
        ),
        // ---- Crushing Mill Processing ----
        make_recipe(
            "aetherwork:crush_raw_copper",
            "Crush Copper Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:raw_copper", 1)],
            &[("aetherwork:copper_dust", 2, 1.0)],
            "Pulverizes raw copper ore into 2x Copper Dust for smelting or purification.",
        ),
        make_recipe(
            "aetherwork:crush_raw_zinc",
            "Crush Zinc Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:raw_zinc", 1)],
            &[("aetherwork:zinc_dust", 2, 1.0)],
            "Pulverizes raw zinc ore into 2x Zinc Dust.",
        ),
        make_recipe(
            "aetherwork:crush_raw_tin",
            "Crush Tin Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:raw_tin", 1)],
            &[("aetherwork:tin_dust", 2, 1.0)],
            "Pulverizes raw tin ore into 2x Tin Dust.",
        ),
        make_recipe(
            "aetherwork:crush_raw_iron",
            "Crush Iron Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            22,
            &[("aetherwork:raw_iron", 1)],
            &[("aetherwork:iron_dust", 2, 1.0)],
            "Pulverizes raw iron ore into 2x Iron Dust.",
        ),
        make_recipe(
            "aetherwork:crush_raw_silver",
            "Crush Silver Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            22,
            &[("aetherwork:raw_silver", 1)],
            &[("aetherwork:silver_dust", 2, 1.0)],
            "Pulverizes raw silver ore into 2x Silver Dust.",
        ),
        make_recipe(
            "aetherwork:crush_raw_lead",
            "Crush Lead Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            22,
            &[("aetherwork:raw_lead", 1)],
            &[("aetherwork:lead_dust", 2, 1.0)],
            "Pulverizes raw lead ore into 2x Lead Dust.",
        ),
        make_recipe(
            "aetherwork:crush_raw_gold",
            "Crush Gold Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            24,
            &[("aetherwork:raw_gold", 1)],
            &[("aetherwork:gold_dust", 2, 1.0)],
            "Pulverizes raw gold ore into 2x Gold Dust.",
        ),
        make_recipe(
            "aetherwork:crush_raw_aluminum",
            "Crush Bauxite Ore",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            24,
            &[("aetherwork:raw_aluminum", 1)],
            &[("aetherwork:aluminum_dust", 2, 1.0)],
            "Pulverizes raw bauxite ore into 2x Aluminum Dust.",
        ),
        make_recipe(
            "aetherwork:crush_aether_coal",
            "Crush Aether Coal",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            18,
            &[("aetherwork:aether_coal", 1)],
            &[("aetherwork:coal_dust", 2, 1.0)],
            "Grinds aether coal into 2x Coal Dust for steel alloying.",
        ),
        make_recipe(
            "aetherwork:crush_thermal_vent",
            "Pulverize Hydrothermal Vent",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            28,
            &[("aetherwork:thermal_vent", 1)],
            &[
                ("aetherwork:sulfur_crust", 2, 1.0),
                ("aetherwork:volcanic_basalt", 2, 1.0),
            ],
            "Crushes mineralized seafloor vent chimneys to recover Sulfur Crust and Volcanic Basalt.",
        ),
        make_recipe(
            "aetherwork:crush_aether_crystal_spire",
            "Reclaim Crystal from Spires",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            24,
            &[("aetherwork:aether_crystal_spire", 2)],
            &[("aetherwork:aether_crystal", 1, 1.0)],
            "Compacts faceted crystal spires back into a solid Aether Crystal block.",
        ),
        make_recipe(
            "aetherwork:crush_aether_crystal_cluster",
            "Reclaim Crystal from Clusters",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            24,
            &[("aetherwork:aether_crystal_cluster", 3)],
            &[("aetherwork:aether_crystal", 1, 1.0)],
            "Recovers resonant Aether Crystal from shattered druse clusters.",
        ),
        make_recipe(
            "aetherwork:crush_solar_aether_crystal",
            "Pulverize Helios Amber Crystal",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            28,
            &[("aetherwork:solar_aether_crystal", 1)],
            &[
                ("aetherwork:aetherium_shard", 2, 1.0),
                ("aetherwork:amber_resin", 1, 1.0),
            ],
            "Breaks warm Helios Amber Crystal into Aetherium Shards and Fossil Amber.",
        ),
        make_recipe(
            "aetherwork:crush_void_aether_crystal",
            "Pulverize Umbral Violet Crystal",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            28,
            &[("aetherwork:void_aether_crystal", 1)],
            &[
                ("aetherwork:aetherium_shard", 2, 1.0),
                ("aetherwork:obsidian_glass", 1, 1.0),
            ],
            "Splits deep Umbral Violet Crystal into Aetherium Shards and Obsidian Glass.",
        ),
        make_recipe(
            "aetherwork:crush_ferrocrete",
            "Salvage Weathered Ferrocrete",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:ferrocrete", 1)],
            &[("aetherwork:river_gravel", 2, 1.0)],
            "Breaks down ancient concrete rubble into usable aggregate gravel.",
        ),
        make_recipe(
            "aetherwork:crush_precursor_alloy",
            "Salvage Precursor Alloy Girder",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            28,
            &[("aetherwork:precursor_alloy", 1)],
            &[
                ("aetherwork:iron_dust", 2, 1.0),
                ("aetherwork:tin_dust", 1, 0.5),
            ],
            "Shreds weathered pre-Surge framing into iron dust with trace tin alloy recovery.",
        ),
        make_recipe(
            "aetherwork:crush_arcology_glass",
            "Salvage Arcology Curtain Glass",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:arcology_glass", 1)],
            &[("aetherwork:desert_sand", 2, 1.0)],
            "Pulverizes tinted skyscraper glazing back into fine silica sand.",
        ),
        make_recipe(
            "aetherwork:crush_surge_conduit",
            "Salvage Surge-Fused Conduit",
            "aetherwork:crushing_mill",
            "Processing",
            2,
            30,
            &[("aetherwork:surge_conduit", 1)],
            &[
                ("aetherwork:copper_dust", 2, 1.0),
                ("aetherwork:aetherium_shard", 1, 0.5),
            ],
            "Strips armored pre-Surge busbars for copper dust and residual Aetherium shards.",
        ),
        make_recipe(
            "aetherwork:crush_precursor_paving",
            "Salvage Cracked Plaza Paving",
            "aetherwork:crushing_mill",
            "Processing",
            1,
            20,
            &[("aetherwork:precursor_paving", 1)],
            &[("aetherwork:river_gravel", 2, 1.0)],
            "Crushes mossy boulevard tilework into aggregate gravel.",
        ),
        make_recipe(
            "aetherwork:smelt_aetherium_ingot",
            "Smelt Aetherium Ingots",
            "aetherwork:arc_smelter",
            "Smelting",
            3,
            70,
            &[
                ("aetherwork:aetherium_shard", 2),
                ("aetherwork:aether_crystal", 1),
                ("aetherwork:gold_ingot", 1),
            ],
            &[("aetherwork:aetherium_ingot", 2, 1.0)],
            "Stabilizes volatile Aetherium Shards in molten gold and crystal.",
        ),
        make_recipe(
            "aetherwork:kiln_aether_coal",
            "Kiln Aether Charcoal",
            "aetherwork:arc_smelter",
            "Smelting",
            1,
            30,
            &[("aetherwork:timber_log", 2)],
            &[("aetherwork:aether_coal", 2, 1.0)],
            "Carbonizes felled Timber Logs into high-energy Aether Coal fuel.",
        ),
        make_recipe(
            "aetherwork:bake_bread",
            "Bake Bread",
            "aetherwork:arc_smelter",
            "Food",
            1,
            25,
            &[("aetherwork:dough", 1), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:bread", 2, 1.0)],
            "Bakes kneaded Bread Dough into warm, crusty loaves of Bread.",
        ),
        make_recipe(
            "aetherwork:smelt_aether_glass",
            "Smelt Aether Glass",
            "aetherwork:arc_smelter",
            "Building",
            1,
            45,
            &[("aetherwork:desert_sand", 4), ("aetherwork:copper_ingot", 1)],
            &[("aetherwork:aether_glass", 4, 1.0)],
            "Fuses sunbaked silica sand in an electric arc into clear Aether Glass.",
        ),
        make_recipe(
            "aetherwork:smelt_red_sand_glass",
            "Smelt Mesa Glass",
            "aetherwork:arc_smelter",
            "Building",
            1,
            45,
            &[("aetherwork:red_sand", 4), ("aetherwork:copper_ingot", 1)],
            &[("aetherwork:aether_glass", 4, 1.0)],
            "Refines iron-rich red mesa sand into translucent Aether Glass panes.",
        ),
        make_recipe(
            "aetherwork:reclaim_precursor_steel",
            "Reclaim Precursor Steel",
            "aetherwork:arc_smelter",
            "Smelting",
            2,
            60,
            &[
                ("aetherwork:precursor_alloy", 2),
                ("aetherwork:coal_dust", 1),
            ],
            &[("aetherwork:steel_ingot", 2, 1.0)],
            "Re-melts salvaged pre-Surge structural girders with coal dust to reclaim steel.",
        ),
        make_recipe(
            "aetherwork:smelt_arcology_glass",
            "Smelt Arcology Curtain Glass",
            "aetherwork:arc_smelter",
            "Building",
            2,
            50,
            &[
                ("aetherwork:desert_sand", 4),
                ("aetherwork:precursor_alloy", 1),
            ],
            &[("aetherwork:arcology_glass", 4, 1.0)],
            "Fuses silica sand inside tinted alloy mullions matching ancient tower facades.",
        ),
        make_recipe(
            "aetherwork:kiln_volcanic_basalt",
            "Kiln Volcanic Basalt",
            "aetherwork:arc_smelter",
            "Building",
            1,
            35,
            &[("aetherwork:storm_slate", 2), ("aetherwork:aether_coal", 1)],
            &[("aetherwork:volcanic_basalt", 2, 1.0)],
            "Fires dense Storm Slate at high temperature into dark Volcanic Basalt.",
        ),
        make_recipe(
            "aetherwork:quench_lava_obsidian",
            "Quench Lava into Obsidian",
            "aetherwork:arc_smelter",
            "Processing",
            1,
            25,
            &[("aetherwork:lava_canister", 1), ("aetherwork:water_source", 1)],
            &[("aetherwork:obsidian_glass", 2, 1.0)],
            "Water meeting source lava solidifies into Obsidian Glass (flowing lava cools into Volcanic Basalt).",
        ),
        make_recipe(
            "aetherwork:crystallize_aether_crystal",
            "Crystallize Aether Crystal",
            "aetherwork:arc_smelter",
            "Components",
            2,
            65,
            &[("aetherwork:aetherium_shard", 2), ("aetherwork:aether_glass", 2)],
            &[("aetherwork:aether_crystal", 1, 1.0)],
            "Grows a luminous resonant Aether Crystal inside fused glass.",
        ),
        make_recipe(
            "aetherwork:crystallize_solar_aether_crystal",
            "Crystallize Helios Amber Crystal",
            "aetherwork:arc_smelter",
            "Components",
            2,
            70,
            &[
                ("aetherwork:aether_crystal", 1),
                ("aetherwork:amber_resin", 1),
                ("aetherwork:gold_ingot", 1),
            ],
            &[("aetherwork:solar_aether_crystal", 2, 1.0)],
            "Infuses Aether Crystal with gilded Fossil Amber to forge warm solarpunk light cores.",
        ),
        make_recipe(
            "aetherwork:crystallize_void_aether_crystal",
            "Crystallize Umbral Violet Crystal",
            "aetherwork:arc_smelter",
            "Components",
            2,
            70,
            &[
                ("aetherwork:aether_crystal", 1),
                ("aetherwork:obsidian_glass", 2),
            ],
            &[("aetherwork:void_aether_crystal", 2, 1.0)],
            "Tempers Aether Crystal in deep obsidian to form royal violet resonant prisms.",
        ),
        make_recipe(
            "aetherwork:polish_solar_prism",
            "Polish Solar Prism",
            "aetherwork:arc_smelter",
            "Components",
            2,
            65,
            &[("aetherwork:aether_glass", 2), ("aetherwork:copper_ingot", 2)],
            &[("aetherwork:solar_prism", 1, 1.0)],
            "Shapes annealed Aether Glass into a high-gain optical prism.",
        ),
        make_recipe(
            "aetherwork:refine_aether_capacitor_core",
            "Refine Storm Capacitor Core",
            "aetherwork:arc_smelter",
            "Power",
            2,
            100,
            &[
                ("aetherwork:insulated_aether_mesh", 2),
                ("aetherwork:copper_ingot", 4),
            ],
            &[("aetherwork:storm_capacitor_core", 1, 1.0)],
            "Sinters insulated mesh and copper bars into a storm-grade capacitor.",
        ),
        make_recipe(
            "aetherwork:craft_force_field_emitter",
            "Assemble Aegis Field Pylon",
            "aetherwork:field_bench",
            "Power",
            3,
            0,
            &[
                ("aetherwork:brass_casing", 2),
                ("aetherwork:storm_capacitor_core", 1),
                ("aetherwork:aether_crystal", 2),
                ("aetherwork:copper_coil_block", 1),
            ],
            &[("aetherwork:force_field_emitter", 1, 1.0)],
            "Projects a protective aether barrier around outposts when supplied with grid power.",
        ),
        make_recipe(
            "aetherwork:forge_aether_blade",
            "Forge Aether Blade",
            "aetherwork:arc_smelter",
            "Combat",
            3,
            85,
            &[
                ("aetherwork:iron_broadsword", 1),
                ("aetherwork:aetherium_ingot", 2),
                ("aetherwork:storm_capacitor_core", 1),
                ("aetherwork:kin_essence", 3),
            ],
            &[("aetherwork:aether_blade", 1, 1.0)],
            "Arc-welds luminous Aetherium edges onto a storm-capacitive blade.",
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn station_and_category_filters_and_queued_crafting_work() {
        let recipes = default_recipes();
        let hand_only = filter_recipes_by_station(&recipes, Some(CraftingStation::Hand));
        assert!(hand_only
            .iter()
            .any(|r| r.id == "aetherwork:craft_workbench"));
        assert!(hand_only
            .iter()
            .all(|r| !recipe_requires_workbench(&r.machine_id)));

        let bench_only = filter_recipes_by_station(&recipes, Some(CraftingStation::FieldBench));
        assert!(bench_only.len() >= 10);
        assert!(bench_only
            .iter()
            .any(|r| r.id == "aetherwork:craft_portable_workbench"));
        assert!(bench_only
            .iter()
            .all(|r| r.machine_id == "aetherwork:field_bench"));

        let smelt_only = filter_recipes_by_station(&recipes, Some(CraftingStation::ArcSmelter));
        assert!(smelt_only.len() >= 10);
        assert!(smelt_only
            .iter()
            .any(|r| r.id == "aetherwork:smelt_copper_ingot"));
        assert!(smelt_only
            .iter()
            .any(|r| r.id == "aetherwork:smelt_aetherium_ingot"));

        let power_only = filter_recipes_by_category(&recipes, "Power");
        assert!(power_only
            .iter()
            .any(|r| r.id == "aetherwork:craft_copper_coil"));
        assert!(power_only
            .iter()
            .any(|r| r.id == "aetherwork:refine_aether_capacitor_core"));

        let mut inv = PlayerInventory::starter_kit();
        let mut queue = Vec::new();
        let mill_recipe = recipes
            .iter()
            .find(|r| r.id == "aetherwork:mill_sun_wheat")
            .unwrap();
        let before_flour = inv.count_item("aetherwork:golden_flour");
        let before_wheat = inv.count_item("aetherwork:sun_wheat_sheaf");

        let mut fixed_roll = || 0.25_f32;
        let queued =
            enqueue_craft_job(&mut inv, &mut queue, mill_recipe, 1, false, &mut fixed_roll)
                .expect("starter kit has wheat for millstone");
        assert!(queued.is_some());
        assert_eq!(queue.len(), 1);
        assert_eq!(
            inv.count_item("aetherwork:sun_wheat_sheaf"),
            before_wheat - 2
        );
        assert_eq!(inv.count_item("aetherwork:golden_flour"), before_flour);

        for _ in 0..39 {
            assert!(step_crafting_queue(&mut inv, &mut queue).is_none());
        }
        let done = step_crafting_queue(&mut inv, &mut queue).expect("40th tick finishes job");
        assert_eq!(done.recipe_id, "aetherwork:mill_sun_wheat");
        assert!(queue.is_empty());
        assert_eq!(inv.count_item("aetherwork:golden_flour"), before_flour + 3);
    }

    #[test]
    fn smelting_alloying_and_tool_forging_progression_works() {
        let recipes = default_recipes();
        let find = |id: &str| recipes.iter().find(|r| r.id == id).unwrap();
        let mut inv = PlayerInventory::new_empty();
        inv.add_item("aetherwork:raw_copper", 4);
        inv.add_item("aetherwork:raw_zinc", 4);
        inv.add_item("aetherwork:raw_iron", 4);
        inv.add_item("aetherwork:aether_coal", 9);
        inv.add_item("aetherwork:timber_log", 2);

        let mut roll = || 0.5_f32;
        execute_recipe_immediate(&mut inv, find("aetherwork:saw_timber_planks"), 2, &mut roll)
            .unwrap();
        execute_recipe_immediate(
            &mut inv,
            find("aetherwork:smelt_copper_ingot"),
            2,
            &mut roll,
        )
        .unwrap();
        execute_recipe_immediate(&mut inv, find("aetherwork:smelt_zinc_ingot"), 2, &mut roll)
            .unwrap();
        assert_eq!(inv.count_item("aetherwork:copper_ingot"), 4);
        assert_eq!(inv.count_item("aetherwork:zinc_ingot"), 4);

        execute_recipe_immediate(&mut inv, find("aetherwork:alloy_brass_ingot"), 3, &mut roll)
            .unwrap();
        assert_eq!(inv.count_item("aetherwork:brass_ingot"), 6);

        execute_recipe_immediate(&mut inv, find("aetherwork:craft_brass_gear"), 1, &mut roll)
            .unwrap();
        execute_recipe_immediate(&mut inv, find("aetherwork:smelt_iron_ingot"), 2, &mut roll)
            .unwrap();
        execute_recipe_immediate(
            &mut inv,
            find("aetherwork:craft_iron_pickaxe"),
            1,
            &mut roll,
        )
        .unwrap();
        execute_recipe_immediate(
            &mut inv,
            find("aetherwork:forge_brass_halberd"),
            1,
            &mut roll,
        )
        .unwrap();

        assert_eq!(inv.count_item("aetherwork:iron_pickaxe"), 1);
        assert_eq!(inv.count_item("aetherwork:brass_halberd"), 1);
    }

    #[test]
    fn crafting_grid_shaped_shapeless_and_load_work() {
        let recipes = default_recipes();
        let find = |id: &str| recipes.iter().find(|r| r.id == id).unwrap().clone();

        // 1. Hand 2x2 workbench recipe works without workbench
        let mut grid: [Option<ItemStack>; CRAFT_GRID_SLOTS] = std::array::from_fn(|_| None);
        for gi in [0, 1, 3, 4] {
            grid[gi] = Some(ItemStack {
                item_id: "aetherwork:timber_plank".into(),
                count: 1,
            });
        }
        let m = match_crafting_grid(&grid, &recipes, StationAccess::default())
            .expect("2x2 planks should match workbench");
        assert_eq!(m.recipe.id, "aetherwork:craft_workbench");
        assert!(m.station_ok);

        // 2. Shaped disambiguation: 3 slate + 2 planks in pickaxe vs axe shapes
        let mut pick_grid: [Option<ItemStack>; CRAFT_GRID_SLOTS] = std::array::from_fn(|_| None);
        for gi in [0, 1, 2] {
            pick_grid[gi] = Some(ItemStack {
                item_id: "aetherwork:storm_slate".into(),
                count: 1,
            });
        }
        for gi in [4, 7] {
            pick_grid[gi] = Some(ItemStack {
                item_id: "aetherwork:timber_plank".into(),
                count: 1,
            });
        }
        let mp = match_crafting_grid(&pick_grid, &recipes, StationAccess::with_bench()).unwrap();
        assert_eq!(mp.recipe.id, "aetherwork:craft_slate_pickaxe");
        assert!(mp.station_ok);
        let mp_locked =
            match_crafting_grid(&pick_grid, &recipes, StationAccess::default()).unwrap();
        assert_eq!(mp_locked.recipe.id, "aetherwork:craft_slate_pickaxe");
        assert!(!mp_locked.station_ok);

        let mut axe_grid: [Option<ItemStack>; CRAFT_GRID_SLOTS] = std::array::from_fn(|_| None);
        for gi in [0, 1, 3] {
            axe_grid[gi] = Some(ItemStack {
                item_id: "aetherwork:storm_slate".into(),
                count: 1,
            });
        }
        for gi in [4, 7] {
            axe_grid[gi] = Some(ItemStack {
                item_id: "aetherwork:timber_plank".into(),
                count: 1,
            });
        }
        let ma = match_crafting_grid(&axe_grid, &recipes, StationAccess::with_bench()).unwrap();
        assert_eq!(ma.recipe.id, "aetherwork:craft_slate_axe");

        // 3. Log in single cell vs 2 adjacent logs
        let mut single_log: [Option<ItemStack>; CRAFT_GRID_SLOTS] = std::array::from_fn(|_| None);
        single_log[0] = Some(ItemStack {
            item_id: "aetherwork:timber_log".into(),
            count: 4,
        });
        let ml = match_crafting_grid(&single_log, &recipes, StationAccess::default()).unwrap();
        assert_eq!(ml.recipe.id, "aetherwork:saw_timber_planks");
        assert_eq!(ml.consume_plan[0], 1);

        let mut two_logs: [Option<ItemStack>; CRAFT_GRID_SLOTS] = std::array::from_fn(|_| None);
        two_logs[0] = Some(ItemStack {
            item_id: "aetherwork:timber_log".into(),
            count: 1,
        });
        two_logs[1] = Some(ItemStack {
            item_id: "aetherwork:timber_log".into(),
            count: 1,
        });
        let furnace_only = StationAccess {
            arc_smelter: true,
            ..StationAccess::default()
        };
        let mc = match_crafting_grid(&two_logs, &recipes, furnace_only).unwrap();
        assert_eq!(mc.recipe.id, "aetherwork:kiln_aether_coal");
        assert!(mc.station_ok);

        // 4. Shapeless multi-stack match + execute_grid_craft (Arc Furnace gated)
        let mut inv = PlayerInventory::new_empty();
        inv.craft_grid[0] = Some(ItemStack {
            item_id: "aetherwork:desert_sand".into(),
            count: 4,
        });
        inv.craft_grid[1] = Some(ItemStack {
            item_id: "aetherwork:copper_ingot".into(),
            count: 2,
        });
        let mut roll = || 0.5_f32;
        let err = execute_grid_craft(&mut inv, &recipes, StationAccess::with_bench(), &mut roll)
            .unwrap_err();
        assert!(err.contains("Arc Furnace"), "unexpected error: {err}");
        let (_, outs) = execute_grid_craft(&mut inv, &recipes, furnace_only, &mut roll).unwrap();
        assert_eq!(outs, vec![("aetherwork:aether_glass".to_string(), 4)]);
        assert!(inv.craft_grid[0].is_none());
        assert_eq!(inv.craft_grid[1].as_ref().unwrap().count, 1);
        assert_eq!(inv.count_item("aetherwork:aether_glass"), 4);

        // 5. Load recipe into grid respects 2x2 vs 3x3 and transfers ingredients
        let mut load_inv = PlayerInventory::new_empty();
        load_inv.add_item("aetherwork:storm_slate", 3);
        load_inv.add_item("aetherwork:timber_plank", 2);
        let pick_recipe = find("aetherwork:craft_slate_pickaxe");
        assert!(load_recipe_to_grid(&mut load_inv, &pick_recipe, false).is_err());
        load_recipe_to_grid(&mut load_inv, &pick_recipe, true).unwrap();
        assert_eq!(load_inv.count_item("aetherwork:storm_slate"), 0);
        assert_eq!(load_inv.count_item("aetherwork:timber_plank"), 0);
        let loaded_match =
            match_crafting_grid(&load_inv.craft_grid, &recipes, StationAccess::with_bench())
                .unwrap();
        assert_eq!(loaded_match.recipe.id, "aetherwork:craft_slate_pickaxe");

        // 6. Verify every shaped pattern has tight bounding box and exact recipe.inputs counts
        for recipe in &recipes {
            for pat in shaped_patterns_for_recipe(&recipe.id) {
                let h = pat.len();
                let w = pat[0].len();
                assert!((1..=3).contains(&h) && (1..=3).contains(&w));
                assert!(pat.iter().all(|r| r.len() == w));
                // Top/bottom rows and left/right cols must not be completely empty '.'
                assert!(
                    pat[0].iter().any(|&c| c != "."),
                    "empty top row on {}",
                    recipe.id
                );
                assert!(
                    pat[h - 1].iter().any(|&c| c != "."),
                    "empty bottom row on {}",
                    recipe.id
                );
                assert!(
                    pat.iter().any(|r| r[0] != "."),
                    "empty left col on {}",
                    recipe.id
                );
                assert!(
                    pat.iter().any(|r| r[w - 1] != "."),
                    "empty right col on {}",
                    recipe.id
                );
                for ing in &recipe.inputs {
                    let count: u32 = pat
                        .iter()
                        .flat_map(|r| r.iter())
                        .filter(|&&c| c == ing.item_id)
                        .count() as u32;
                    assert_eq!(
                        count, ing.count,
                        "mismatch for {} in {}",
                        ing.item_id, recipe.id
                    );
                }
            }
        }
    }
}
