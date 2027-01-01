//! Player inventory storage, unified slot addressing, and item/block metadata.
//!
//! This module is part of `engine_core` and provides:
//! - [`PlayerInventory`] and [`ItemStack`]: serializable storage for the player's
//!   hotbar, backpack, and 3×3 crafting grid.
//! - Unified slot indexing across all 45 slots:
//!   - `0..HOTBAR_SLOTS` (`0..9`): hotbar slots, indexed by `selected_slot`.
//!   - `HOTBAR_SLOTS..INVENTORY_SLOTS` (`9..36`): 27-slot backpack.
//!   - `CRAFT_GRID_SLOT_BASE..TOTAL_INVENTORY_SLOTS` (`36..45`): 3×3 crafting grid
//!     (row-major). The top-left 2×2 sub-grid (`36, 37, 39, 40`) is usable for
//!     hand crafting without a workbench.
//! - Static item/block lookup tables for block placement/harvesting
//!   ([`block_id_for_item`], [`item_id_for_block`]), UI presentation
//!   ([`item_display_name`], [`item_short_code`], [`item_swatch_rgba`],
//!   [`block_display_meta`]), mining & combat stats ([`item_tool_info`],
//!   [`block_break_duration_secs`], [`item_weapon_damage`],
//!   [`inventory_damage_reduction`]), consumables ([`item_heal_and_shield`]),
//!   and handheld light sources ([`item_handheld_light`]).

use serde::{Deserialize, Serialize};

/// Number of slots in the player's quick-select hotbar (`0..9`).
pub const HOTBAR_SLOTS: usize = 9;
/// Number of slots in the player's main backpack (`9..36`).
pub const BACKPACK_SLOTS: usize = 27;
/// Total number of main inventory slots (hotbar + backpack = 36).
pub const INVENTORY_SLOTS: usize = HOTBAR_SLOTS + BACKPACK_SLOTS;
/// Number of slots in the 3×3 crafting grid (`36..45`).
pub const CRAFT_GRID_SLOTS: usize = 9;
/// Starting unified slot index for the 3×3 crafting grid.
pub const CRAFT_GRID_SLOT_BASE: usize = INVENTORY_SLOTS;
/// Total number of addressable slots across inventory and crafting grid (45).
pub const TOTAL_INVENTORY_SLOTS: usize = INVENTORY_SLOTS + CRAFT_GRID_SLOTS;
/// Maximum number of items allowed in a single [`ItemStack`].
pub const MAX_STACK_SIZE: u32 = 999;

/// Serde default helper so older saves without `craft_grid` deserialize cleanly.
fn default_craft_grid() -> [Option<ItemStack>; CRAFT_GRID_SLOTS] {
    std::array::from_fn(|_| None)
}

/// A stack of identical items held in an inventory or crafting grid slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ItemStack {
    /// Namespaced item identifier (e.g., `"aetherwork:brass_casing"`).
    pub item_id: String,
    /// Quantity of items in this stack (typically `1..=MAX_STACK_SIZE`).
    pub count: u32,
}

/// Player inventory state including hotbar, backpack, and 3×3 crafting grid.
///
/// Main storage lives in `slots` (`0..36`), while the 3×3 crafting grid lives
/// in `craft_grid` (`0..9`, addressed globally as `36..45`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerInventory {
    /// Main inventory slots: `0..HOTBAR_SLOTS` are the hotbar,
    /// `HOTBAR_SLOTS..INVENTORY_SLOTS` are the backpack.
    pub slots: Vec<Option<ItemStack>>,
    /// Currently active hotbar slot index (`0..HOTBAR_SLOTS`).
    pub selected_slot: usize,
    /// 3×3 row-major crafting grid (unified indices `36..45`).
    #[serde(default = "default_craft_grid")]
    pub craft_grid: [Option<ItemStack>; CRAFT_GRID_SLOTS],
}

impl Default for PlayerInventory {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl PlayerInventory {
    /// Creates an empty inventory with 36 slots, hotbar slot 0 selected, and an empty crafting grid.
    pub fn new_empty() -> Self {
        Self {
            slots: vec![None; INVENTORY_SLOTS],
            selected_slot: 0,
            craft_grid: default_craft_grid(),
        }
    }

    /// Creates a pre-populated starter inventory with building blocks, tools, combat gear,
    /// and basic crafting materials for immediate gameplay and testing.
    pub fn starter_kit() -> Self {
        let mut inv = Self::new_empty();
        // Hotbar slots 0..9
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:brass_casing".into(),
            count: 64,
        });
        inv.slots[1] = Some(ItemStack {
            item_id: "aetherwork:copper_coil_block".into(),
            count: 32,
        });
        inv.slots[2] = Some(ItemStack {
            item_id: "aetherwork:aether_glass".into(),
            count: 32,
        });
        inv.slots[3] = Some(ItemStack {
            item_id: "aetherwork:storm_slate".into(),
            count: 64,
        });
        inv.slots[4] = Some(ItemStack {
            item_id: "aetherwork:rich_loam".into(),
            count: 64,
        });
        inv.slots[5] = Some(ItemStack {
            item_id: "aetherwork:sun_wheat_seeds".into(),
            count: 16,
        });
        inv.slots[6] = Some(ItemStack {
            item_id: "aetherwork:aether_orb".into(),
            count: 12,
        });
        inv.slots[7] = Some(ItemStack {
            item_id: "aetherwork:copper_spear".into(),
            count: 1,
        });
        inv.slots[8] = Some(ItemStack {
            item_id: "aetherwork:vitality_salve".into(),
            count: 3,
        });

        // Starter backpack materials (slots 9..36) for immediate crafting & logistics testing
        inv.slots[9] = Some(ItemStack {
            item_id: "aetherwork:storm_reed_fiber".into(),
            count: 8,
        });
        inv.slots[10] = Some(ItemStack {
            item_id: "aetherwork:frost_berry".into(),
            count: 4,
        });
        inv.slots[11] = Some(ItemStack {
            item_id: "aetherwork:copper_ingot".into(),
            count: 8,
        });
        inv.slots[12] = Some(ItemStack {
            item_id: "aetherwork:sun_wheat_sheaf".into(),
            count: 6,
        });
        inv.slots[13] = Some(ItemStack {
            item_id: "aetherwork:water_source".into(),
            count: 16,
        });
        inv.slots[14] = Some(ItemStack {
            item_id: "aetherwork:copper_buckler".into(),
            count: 1,
        });
        inv.slots[15] = Some(ItemStack {
            item_id: "aetherwork:aether_torch".into(),
            count: 16,
        });
        inv.slots[16] = Some(ItemStack {
            item_id: "aetherwork:brass_lantern".into(),
            count: 2,
        });
        inv.slots[17] = Some(ItemStack {
            item_id: "aetherwork:slate_pickaxe".into(),
            count: 1,
        });
        inv.slots[18] = Some(ItemStack {
            item_id: "aetherwork:slate_axe".into(),
            count: 1,
        });
        inv
    }

    /// Ensures `slots` has at least `INVENTORY_SLOTS` entries and `selected_slot` is within the hotbar.
    ///
    /// Called before slot mutations to keep invariants intact after deserializing older or partial saves.
    pub fn normalize_slots(&mut self) {
        if self.slots.len() < INVENTORY_SLOTS {
            self.slots.resize(INVENTORY_SLOTS, None);
        }
        if self.selected_slot >= HOTBAR_SLOTS {
            self.selected_slot = 0;
        }
    }

    /// Returns a reference to the [`ItemStack`] in the currently selected hotbar slot, if any.
    pub fn selected_stack(&self) -> Option<&ItemStack> {
        self.slots.get(self.selected_slot).and_then(|s| s.as_ref())
    }

    /// Sets `selected_slot` to `slot` if it is a valid hotbar index (`0..HOTBAR_SLOTS`).
    pub fn select_hotbar(&mut self, slot: usize) {
        if slot < HOTBAR_SLOTS {
            self.selected_slot = slot;
        }
    }

    /// Returns the total count of `item_id` across all main inventory `slots` (excluding `craft_grid`).
    pub fn count_item(&self, item_id: &str) -> u32 {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref())
            .filter(|s| s.item_id == item_id)
            .map(|s| s.count)
            .sum()
    }

    /// Adds `count` of `item_id` into main inventory `slots`, respecting [`MAX_STACK_SIZE`].
    ///
    /// Tops up existing matching stacks first, then fills empty slots. Any remainder that cannot
    /// fit in a full inventory is silently dropped.
    pub fn add_item(&mut self, item_id: &str, count: u32) {
        let _ = self.add_item_checked(item_id, count);
    }

    /// Tops up existing matching stacks first, then fills empty slots, returning any leftover count
    /// that did not fit in the inventory.
    pub fn add_item_checked(&mut self, item_id: &str, mut count: u32) -> u32 {
        self.normalize_slots();
        if count == 0 {
            return 0;
        }
        let max_stack = max_stack_size_for_item(item_id);
        // Pass 1: top up existing stacks of the same item before claiming empty slots.
        for stack in self.slots.iter_mut().flatten() {
            if stack.item_id == item_id && stack.count < max_stack {
                let add = count.min(max_stack - stack.count);
                stack.count += add;
                count -= add;
                if count == 0 {
                    return 0;
                }
            }
        }
        // Pass 2: spill remaining items into empty slots.
        for slot in &mut self.slots {
            if slot.is_none() {
                let put = count.min(max_stack);
                *slot = Some(ItemStack {
                    item_id: item_id.to_string(),
                    count: put,
                });
                count -= put;
                if count == 0 {
                    return 0;
                }
            }
        }
        count
    }

    /// Atomically removes `count` of `item_id` from main inventory `slots`.
    ///
    /// Returns `false` without mutating the inventory if fewer than `count` items are available.
    pub fn consume_item(&mut self, item_id: &str, count: u32) -> bool {
        // Pre-check total availability so failed consumption never leaves partial deductions.
        if self.count_item(item_id) < count {
            return false;
        }
        let mut remaining = count;
        for slot in &mut self.slots {
            if let Some(stack) = slot {
                if stack.item_id == item_id {
                    let take = remaining.min(stack.count);
                    stack.count -= take;
                    remaining -= take;
                    if stack.count == 0 {
                        *slot = None;
                    }
                    if remaining == 0 {
                        return true;
                    }
                }
            }
        }
        true
    }

    /// Consumes `count` items from the currently selected hotbar slot, returning its `item_id`.
    ///
    /// Clears the slot if its count reaches zero; returns `None` if empty or insufficient.
    pub fn consume_selected(&mut self, count: u32) -> Option<String> {
        let slot = self.slots.get_mut(self.selected_slot)?;
        let stack = slot.as_mut()?;
        if stack.count < count {
            return None;
        }
        let item_id = stack.item_id.clone();
        stack.count -= count;
        if stack.count == 0 {
            *slot = None;
        }
        Some(item_id)
    }

    /// Returns `true` if `idx` refers to a slot in the 3×3 crafting grid (`36..45`).
    pub fn is_craft_grid_slot(idx: usize) -> bool {
        (CRAFT_GRID_SLOT_BASE..TOTAL_INVENTORY_SLOTS).contains(&idx)
    }

    /// Returns `true` if `idx` is inside the top-left 2×2 hand-crafting sub-grid (`36, 37, 39, 40`).
    pub fn is_hand_grid_slot(idx: usize) -> bool {
        if !Self::is_craft_grid_slot(idx) {
            return false;
        }
        let gi = idx - CRAFT_GRID_SLOT_BASE;
        // Row-major 3x3: row = gi / 3, col = gi % 3; hand crafting only accesses rows 0..2, cols 0..2.
        (gi / 3) < 2 && (gi % 3) < 2
    }

    /// Returns a reference to the [`ItemStack`] at unified slot index `idx` (`0..45`), if occupied.
    pub fn slot_ref(&self, idx: usize) -> Option<&ItemStack> {
        self.slot_entry(idx).and_then(|s| s.as_ref())
    }

    /// Returns a shared reference to the slot container at unified index `idx` (`0..45`).
    pub fn slot_entry(&self, idx: usize) -> Option<&Option<ItemStack>> {
        if idx < self.slots.len() {
            self.slots.get(idx)
        } else if (CRAFT_GRID_SLOT_BASE..TOTAL_INVENTORY_SLOTS).contains(&idx) {
            self.craft_grid.get(idx - CRAFT_GRID_SLOT_BASE)
        } else {
            None
        }
    }

    /// Returns a mutable reference to the slot container at unified index `idx` (`0..45`).
    pub fn slot_entry_mut(&mut self, idx: usize) -> Option<&mut Option<ItemStack>> {
        if idx < self.slots.len() {
            self.slots.get_mut(idx)
        } else if (CRAFT_GRID_SLOT_BASE..TOTAL_INVENTORY_SLOTS).contains(&idx) {
            self.craft_grid.get_mut(idx - CRAFT_GRID_SLOT_BASE)
        } else {
            None
        }
    }

    /// Moves all items from `craft_grid` back into main inventory `slots`, returning `true` if any
    /// grid slot was non-empty.
    ///
    /// Merges into existing stacks first, then claims empty slots. Any overflow that cannot fit
    /// remains in its `craft_grid` slot so items are never lost.
    pub fn return_craft_grid_to_inventory(&mut self) -> bool {
        self.normalize_slots();
        let mut changed = false;
        for gi in 0..CRAFT_GRID_SLOTS {
            let Some(mut stack) = self.craft_grid[gi].take() else {
                continue;
            };
            changed = true;
            let max_stack = max_stack_size_for_item(&stack.item_id);
            // First fill existing matching stacks in slots
            for dst in self.slots.iter_mut().flatten() {
                if dst.item_id == stack.item_id && dst.count < max_stack {
                    let add = stack.count.min(max_stack - dst.count);
                    dst.count += add;
                    stack.count -= add;
                    if stack.count == 0 {
                        break;
                    }
                }
            }
            // Then place remainder in empty slots
            if stack.count > 0 {
                for slot in &mut self.slots {
                    if slot.is_none() {
                        let put = stack.count.min(max_stack);
                        *slot = Some(ItemStack {
                            item_id: stack.item_id.clone(),
                            count: put,
                        });
                        stack.count -= put;
                        if stack.count == 0 {
                            break;
                        }
                    }
                }
            }
            // Keep any overflow safely in the grid slot
            if stack.count > 0 {
                self.craft_grid[gi] = Some(stack);
            }
        }
        changed
    }

    /// Move items from `from` to `to`, merging if they share `item_id` (up to `MAX_STACK_SIZE`) or
    /// swapping otherwise. Works across both inventory slots (`0..36`) and crafting grid (`36..45`).
    pub fn swap_or_merge_slots(&mut self, from: usize, to: usize) -> bool {
        self.normalize_slots();
        if from >= TOTAL_INVENTORY_SLOTS || to >= TOTAL_INVENTORY_SLOTS || from == to {
            return false;
        }
        let from_val = self.slot_entry(from).cloned().flatten();
        let to_val = self.slot_entry(to).cloned().flatten();
        if from_val.is_none() && to_val.is_none() {
            return false;
        }
        if let (Some(src), Some(dst)) = (&from_val, &to_val) {
            if src.item_id == dst.item_id {
                let max_stack = max_stack_size_for_item(&dst.item_id);
                if dst.count >= max_stack {
                    return false;
                }
                let transfer = src.count.min(max_stack - dst.count);
                let remaining = src.count - transfer;
                if let Some(dst_mut) = self.slot_entry_mut(to).and_then(|s| s.as_mut()) {
                    dst_mut.count += transfer;
                }
                if remaining == 0 {
                    if let Some(slot) = self.slot_entry_mut(from) {
                        *slot = None;
                    }
                } else if let Some(src_mut) = self.slot_entry_mut(from).and_then(|s| s.as_mut()) {
                    src_mut.count = remaining;
                }
                return true;
            }
        }
        if let Some(slot) = self.slot_entry_mut(from) {
            *slot = to_val;
        }
        if let Some(slot) = self.slot_entry_mut(to) {
            *slot = from_val;
        }
        true
    }

    /// Move a single item from `from` to `to` (into an empty slot or matching stack below cap).
    /// Works across both inventory slots (`0..36`) and crafting grid (`36..45`).
    pub fn move_one_between_slots(&mut self, from: usize, to: usize) -> bool {
        self.normalize_slots();
        if from >= TOTAL_INVENTORY_SLOTS || to >= TOTAL_INVENTORY_SLOTS || from == to {
            return false;
        }
        let Some(src) = self.slot_ref(from).cloned() else {
            return false;
        };
        if src.count == 0 {
            if let Some(slot) = self.slot_entry_mut(from) {
                *slot = None;
            }
            return false;
        }
        let Some(dst_entry) = self.slot_entry_mut(to) else {
            return false;
        };
        match dst_entry {
            None => {
                *dst_entry = Some(ItemStack {
                    item_id: src.item_id,
                    count: 1,
                });
            }
            Some(dst) => {
                let max_stack = max_stack_size_for_item(&src.item_id);
                if dst.item_id != src.item_id || dst.count >= max_stack {
                    return false;
                }
                dst.count += 1;
            }
        }
        if let Some(src_mut) = self.slot_entry_mut(from).and_then(|s| s.as_mut()) {
            src_mut.count -= 1;
            if src_mut.count == 0 {
                if let Some(slot) = self.slot_entry_mut(from) {
                    *slot = None;
                }
            }
        }
        true
    }
}

/// Maps a placeable `item_id` to its corresponding voxel block ID, or `None` for non-block items
/// (tools, consumables, portable stations, ingots, etc.).
pub fn block_id_for_item(item_id: &str) -> Option<u16> {
    match item_id {
        "aetherwork:storm_slate" => Some(crate::BLOCK_STORM_SLATE),
        "aetherwork:rich_loam" => Some(crate::BLOCK_RICH_LOAM),
        "aetherwork:meadow_turf" => Some(crate::BLOCK_MEADOW_TURF),
        "aetherwork:brass_casing" => Some(crate::BLOCK_BRASS_CASING),
        "aetherwork:copper_coil_block" => Some(crate::BLOCK_COPPER_COIL),
        "aetherwork:aether_glass" => Some(crate::BLOCK_AETHER_GLASS),
        "aetherwork:water_source" => Some(crate::BLOCK_WATER),
        "aetherwork:sun_wheat_seeds" => Some(crate::BLOCK_CROP_WHEAT),
        "aetherwork:timber_log" => Some(crate::BLOCK_TIMBER_LOG),
        "aetherwork:leaf_foliage" => Some(crate::BLOCK_LEAF_FOLIAGE),
        "aetherwork:snow_clump" => Some(crate::BLOCK_SNOW_LAYER),
        "aetherwork:desert_sand" => Some(crate::BLOCK_DESERT_SAND),
        "aetherwork:tropical_turf" => Some(crate::BLOCK_TROPICAL_TURF),
        "aetherwork:permafrost_turf" => Some(crate::BLOCK_PERMAFROST_TURF),
        "aetherwork:timber_plank" => Some(crate::BLOCK_TIMBER_PLANK),
        "aetherwork:cavern_moss" => Some(crate::BLOCK_CAVERN_MOSS),
        "aetherwork:aether_crystal" => Some(crate::BLOCK_AETHER_CRYSTAL),
        "aetherwork:aether_crystal_spire" => Some(crate::BLOCK_AETHER_CRYSTAL_SPIRE),
        "aetherwork:aether_crystal_cluster" => Some(crate::BLOCK_AETHER_CRYSTAL_CLUSTER),
        "aetherwork:solar_aether_crystal" => Some(crate::BLOCK_SOLAR_AETHER_CRYSTAL),
        "aetherwork:void_aether_crystal" => Some(crate::BLOCK_VOID_AETHER_CRYSTAL),
        "aetherwork:ferrocrete" => Some(crate::BLOCK_FERROCRETE),
        "aetherwork:precursor_alloy" => Some(crate::BLOCK_PRECURSOR_ALLOY),
        "aetherwork:arcology_glass" => Some(crate::BLOCK_ARCOLOGY_GLASS),
        "aetherwork:surge_conduit" => Some(crate::BLOCK_SURGE_CONDUIT),
        "aetherwork:precursor_paving" => Some(crate::BLOCK_PRECURSOR_PAVING),
        "aetherwork:river_gravel" => Some(crate::BLOCK_RIVER_GRAVEL),
        "aetherwork:cactus_segment" => Some(crate::BLOCK_CACTUS),
        "aetherwork:bamboo_culm" => Some(crate::BLOCK_BAMBOO),
        "aetherwork:cherry_blossom_leaves" => Some(crate::BLOCK_CHERRY_LEAVES),
        "aetherwork:redwood_log" => Some(crate::BLOCK_REDWOOD_LOG),
        "aetherwork:red_sand" => Some(crate::BLOCK_RED_SAND),
        "aetherwork:volcanic_basalt" => Some(crate::BLOCK_VOLCANIC_BASALT),
        "aetherwork:peat_mud" => Some(crate::BLOCK_MUD_PEAT),
        "aetherwork:lavender_turf" => Some(crate::BLOCK_LAVENDER_TURF),
        "aetherwork:pine_needles" => Some(crate::BLOCK_PINE_LEAVES),
        "aetherwork:maple_leaves" => Some(crate::BLOCK_MAPLE_LEAVES),
        "aetherwork:aether_torch" => Some(crate::BLOCK_AETHER_TORCH),
        "aetherwork:brass_lantern" => Some(crate::BLOCK_BRASS_LANTERN),
        "aetherwork:workbench" => Some(crate::BLOCK_WORKBENCH),
        "aetherwork:millstone" => Some(crate::BLOCK_MILLSTONE),
        "aetherwork:loom" => Some(crate::BLOCK_LOOM),
        "aetherwork:mixer_vat" => Some(crate::BLOCK_MIXER_VAT),
        "aetherwork:arc_furnace" => Some(crate::BLOCK_FURNACE),
        "aetherwork:healing_crystal" => Some(crate::BLOCK_HEALING_CRYSTAL),
        "aetherwork:wood_chest" => Some(crate::BLOCK_CHEST_WOOD),
        "aetherwork:copper_chest" => Some(crate::BLOCK_CHEST_COPPER),
        "aetherwork:iron_chest" => Some(crate::BLOCK_CHEST_IRON),
        "aetherwork:brass_chest" => Some(crate::BLOCK_CHEST_BRASS),
        "aetherwork:aetherium_chest" => Some(crate::BLOCK_CHEST_AETHERIUM),
        "aetherwork:ice" => Some(crate::BLOCK_ICE),
        "aetherwork:timber_sapling" => Some(crate::BLOCK_TIMBER_SAPLING),
        "aetherwork:cherry_sapling" => Some(crate::BLOCK_CHERRY_SAPLING),
        "aetherwork:pine_sapling" => Some(crate::BLOCK_PINE_SAPLING),
        "aetherwork:maple_sapling" => Some(crate::BLOCK_MAPLE_SAPLING),
        "aetherwork:redwood_sapling" => Some(crate::BLOCK_REDWOOD_SAPLING),
        "aetherwork:aetherbloom" => Some(crate::BLOCK_WILDFLOWER_AETHER),
        "aetherwork:sunblossom" => Some(crate::BLOCK_WILDFLOWER_SUN),
        "aetherwork:meadow_grass" => Some(crate::BLOCK_TALL_GRASS),
        "aetherwork:forest_fern" => Some(crate::BLOCK_FOREST_FERN),
        "aetherwork:crimson_rose" => Some(crate::BLOCK_WILDFLOWER_ROSE),
        "aetherwork:lavender_sprig" => Some(crate::BLOCK_WILDFLOWER_LAVENDER),
        "aetherwork:meadow_shrub" => Some(crate::BLOCK_WILD_SHRUB),
        "aetherwork:desert_sage" => Some(crate::BLOCK_DESERT_SAGE),
        "aetherwork:prickly_pear" => Some(crate::BLOCK_PRICKLY_PEAR),
        "aetherwork:lumina_mushroom" => Some(crate::BLOCK_GLOW_MUSHROOM),
        "aetherwork:crimson_toadstool" => Some(crate::BLOCK_RED_TOADSTOOL),
        "aetherwork:flame_hibiscus" => Some(crate::BLOCK_TROPICAL_HIBISCUS),
        "aetherwork:dripstone" => Some(crate::BLOCK_DRIPSTONE),
        "aetherwork:dripstone_spire" => Some(crate::BLOCK_STALACTITE),
        "aetherwork:magma_crust" => Some(crate::BLOCK_MAGMA_CRUST),
        "aetherwork:mycelium_turf" => Some(crate::BLOCK_MYCELIUM_TURF),
        "aetherwork:glow_vine" => Some(crate::BLOCK_GLOW_VINE),
        "aetherwork:sky_blossom_vine" => Some(crate::BLOCK_SKY_BLOSSOM_VINE),
        "aetherwork:drift_root" => Some(crate::BLOCK_DRIFT_ROOT),
        "aetherwork:kelp_frond" => Some(crate::BLOCK_KELP_FROND),
        "aetherwork:seagrass_tuft" => Some(crate::BLOCK_SEAGRASS_TUFT),
        "aetherwork:prism_coral" => Some(crate::BLOCK_PRISM_CORAL),
        "aetherwork:abyssal_anemone" => Some(crate::BLOCK_ABYSSAL_ANEMONE),
        "aetherwork:lotus_pad" => Some(crate::BLOCK_LOTUS_PAD),
        "aetherwork:thermal_vent" => Some(crate::BLOCK_THERMAL_VENT),
        "aetherwork:mantletite" => Some(crate::BLOCK_MANTLETITE),
        "aetherwork:amber_resin" => Some(crate::BLOCK_AMBER_RESIN),
        "aetherwork:salt_crystal" => Some(crate::BLOCK_SALT_CRYSTAL),
        "aetherwork:obsidian_glass" => Some(crate::BLOCK_OBSIDIAN_GLASS),
        "aetherwork:glow_lichen" => Some(crate::BLOCK_GLOW_LICHEN),
        "aetherwork:carved_sandstone" => Some(crate::BLOCK_SANDSTONE_CARVED),
        "aetherwork:sulfur_crust" => Some(crate::BLOCK_SULFUR_CRUST),
        "aetherwork:storm_reed_shoot" => Some(crate::BLOCK_STORM_REED),
        "aetherwork:frost_berry_shoot" => Some(crate::BLOCK_FROST_BERRY_BUSH),
        "aetherwork:shaft" => Some(crate::BLOCK_SHAFT),
        "aetherwork:cogwheel" => Some(crate::BLOCK_COGWHEEL),
        "aetherwork:large_cogwheel" => Some(crate::BLOCK_LARGE_COGWHEEL),
        "aetherwork:gearbox" => Some(crate::BLOCK_GEARBOX),
        "aetherwork:clutch" => Some(crate::BLOCK_CLUTCH),
        "aetherwork:gearshift" => Some(crate::BLOCK_GEARSHIFT),
        "aetherwork:windmill_bearing" => Some(crate::BLOCK_WINDMILL_BEARING),
        "aetherwork:water_wheel" => Some(crate::BLOCK_WATER_WHEEL),
        "aetherwork:steam_boiler" => Some(crate::BLOCK_STEAM_BOILER),
        "aetherwork:copper_dynamo" => Some(crate::BLOCK_KINETIC_DYNAMO),
        "aetherwork:kinetic_dynamo_t2" => Some(crate::BLOCK_KINETIC_DYNAMO_T2),
        "aetherwork:refractory_brick" => Some(crate::BLOCK_REFRACTORY_BRICK),
        "aetherwork:crucible_core" => Some(crate::BLOCK_CRUCIBLE_CORE),
        "aetherwork:crucible_spout" => Some(crate::BLOCK_CRUCIBLE_SPOUT),
        "aetherwork:casting_table" => Some(crate::BLOCK_CASTING_TABLE),
        "aetherwork:casting_basin" => Some(crate::BLOCK_CASTING_BASIN),
        "aetherwork:forge_anvil" => Some(crate::BLOCK_FORGE_ANVIL),
        "aetherwork:crushing_mill" => Some(crate::BLOCK_CRUSHING_MILL),
        "aetherwork:tar_shale" => Some(crate::BLOCK_TAR_SHALE),
        "aetherwork:distillation_still" => Some(crate::BLOCK_DISTILLATION_STILL),
        "aetherwork:mechanical_belt" => Some(crate::BLOCK_MECHANICAL_BELT),
        "aetherwork:conveyor_lift" => Some(crate::BLOCK_CONVEYOR_LIFT),
        "aetherwork:chute" => Some(crate::BLOCK_CHUTE),
        "aetherwork:funnel" => Some(crate::BLOCK_FUNNEL),
        "aetherwork:mechanical_press" => Some(crate::BLOCK_MECHANICAL_PRESS),
        "aetherwork:mechanical_saw" => Some(crate::BLOCK_MECHANICAL_SAW),
        "aetherwork:encased_fan" => Some(crate::BLOCK_ENCASED_FAN),
        "aetherwork:mechanical_mixer" => Some(crate::BLOCK_MECHANICAL_MIXER),
        "aetherwork:food_oven" => Some(crate::BLOCK_FOOD_OVEN),
        "aetherwork:copper_pipe" => Some(crate::BLOCK_PIPE_COPPER),
        "aetherwork:iron_pipe" => Some(crate::BLOCK_PIPE_IRON),
        "aetherwork:brass_pipe" => Some(crate::BLOCK_PIPE_BRASS),
        "aetherwork:mechanical_pump" => Some(crate::BLOCK_MECHANICAL_PUMP),
        "aetherwork:boiler_casing" => Some(crate::BLOCK_BOILER_CASING),
        "aetherwork:multiblock_boiler" => Some(crate::BLOCK_MULTIBLOCK_BOILER),
        "aetherwork:pressure_tank" => Some(crate::BLOCK_PRESSURE_TANK),
        "aetherwork:steam_turbine" => Some(crate::BLOCK_STEAM_TURBINE),
        "aetherwork:steam_turbine_t2" => Some(crate::BLOCK_STEAM_TURBINE_T2),
        "aetherwork:exhaust_tank" => Some(crate::BLOCK_EXHAUST_TANK),
        "aetherwork:co2_filter" => Some(crate::BLOCK_CO2_FILTER),
        "aetherwork:pipe_valve" => Some(crate::BLOCK_PIPE_VALVE),
        "aetherwork:pipe_flow_meter" => Some(crate::BLOCK_PIPE_FLOW_METER),
        "aetherwork:pipe_regulator" => Some(crate::BLOCK_PIPE_REGULATOR),
        "aetherwork:pipe_governor" => Some(crate::BLOCK_PIPE_GOVERNOR),
        "aetherwork:windmill_sail" => Some(crate::BLOCK_WINDMILL_SAIL),
        "aetherwork:force_field_emitter" => Some(crate::BLOCK_FORCE_FIELD_EMITTER),
        "aetherwork:lightning_rod" => Some(crate::BLOCK_LIGHTNING_ROD),
        _ => None,
    }
}

/// Maps a harvested/broken `block_id` to the `item_id` it drops, or `None` if non-droppable.
///
/// Note that some blocks drop a different item than their block name (e.g. `BLOCK_MEADOW_TURF`
/// drops `"aetherwork:rich_loam"`, `BLOCK_CROP_WHEAT` drops `"aetherwork:sun_wheat_sheaf"`, and
/// ore veins drop raw ore items).
pub fn item_id_for_block(block_id: u16) -> Option<&'static str> {
    match block_id {
        crate::BLOCK_STORM_SLATE => Some("aetherwork:storm_slate"),
        crate::BLOCK_RICH_LOAM => Some("aetherwork:rich_loam"),
        crate::BLOCK_MEADOW_TURF => Some("aetherwork:rich_loam"),
        crate::BLOCK_BRASS_CASING => Some("aetherwork:brass_casing"),
        crate::BLOCK_COPPER_COIL => Some("aetherwork:copper_coil_block"),
        crate::BLOCK_AETHER_GLASS => Some("aetherwork:aether_glass"),
        crate::BLOCK_WATER => Some("aetherwork:water_source"),
        crate::BLOCK_CROP_WHEAT => Some("aetherwork:sun_wheat_sheaf"),
        crate::BLOCK_TIMBER_LOG => Some("aetherwork:timber_log"),
        crate::BLOCK_LEAF_FOLIAGE => Some("aetherwork:leaf_foliage"),
        crate::BLOCK_SNOW_LAYER | crate::BLOCK_SNOW_DRIFT => Some("aetherwork:snow_clump"),
        crate::BLOCK_DESERT_SAND => Some("aetherwork:desert_sand"),
        crate::BLOCK_TROPICAL_TURF => Some("aetherwork:tropical_turf"),
        crate::BLOCK_PERMAFROST_TURF => Some("aetherwork:permafrost_turf"),
        crate::BLOCK_TIMBER_PLANK => Some("aetherwork:timber_plank"),
        crate::BLOCK_CAVERN_MOSS => Some("aetherwork:cavern_moss"),
        crate::BLOCK_AETHER_CRYSTAL => Some("aetherwork:aether_crystal"),
        crate::BLOCK_AETHER_CRYSTAL_SPIRE => Some("aetherwork:aether_crystal_spire"),
        crate::BLOCK_AETHER_CRYSTAL_CLUSTER => Some("aetherwork:aether_crystal_cluster"),
        crate::BLOCK_SOLAR_AETHER_CRYSTAL => Some("aetherwork:solar_aether_crystal"),
        crate::BLOCK_VOID_AETHER_CRYSTAL => Some("aetherwork:void_aether_crystal"),
        crate::BLOCK_FERROCRETE => Some("aetherwork:ferrocrete"),
        crate::BLOCK_PRECURSOR_ALLOY => Some("aetherwork:precursor_alloy"),
        crate::BLOCK_ARCOLOGY_GLASS => Some("aetherwork:arcology_glass"),
        crate::BLOCK_SURGE_CONDUIT => Some("aetherwork:surge_conduit"),
        crate::BLOCK_PRECURSOR_PAVING => Some("aetherwork:precursor_paving"),
        crate::BLOCK_RIVER_GRAVEL => Some("aetherwork:river_gravel"),
        crate::BLOCK_CACTUS => Some("aetherwork:cactus_segment"),
        crate::BLOCK_BAMBOO => Some("aetherwork:bamboo_culm"),
        crate::BLOCK_CHERRY_LEAVES => Some("aetherwork:cherry_blossom_leaves"),
        crate::BLOCK_REDWOOD_LOG => Some("aetherwork:redwood_log"),
        crate::BLOCK_RED_SAND => Some("aetherwork:red_sand"),
        crate::BLOCK_VOLCANIC_BASALT => Some("aetherwork:volcanic_basalt"),
        crate::BLOCK_MUD_PEAT => Some("aetherwork:peat_mud"),
        crate::BLOCK_LAVENDER_TURF => Some("aetherwork:lavender_turf"),
        crate::BLOCK_PINE_LEAVES => Some("aetherwork:pine_needles"),
        crate::BLOCK_MAPLE_LEAVES => Some("aetherwork:maple_leaves"),
        crate::BLOCK_AETHER_TORCH => Some("aetherwork:aether_torch"),
        crate::BLOCK_BRASS_LANTERN => Some("aetherwork:brass_lantern"),
        crate::BLOCK_COPPER_ORE => Some("aetherwork:raw_copper"),
        crate::BLOCK_ZINC_ORE => Some("aetherwork:raw_zinc"),
        crate::BLOCK_TIN_ORE => Some("aetherwork:raw_tin"),
        crate::BLOCK_ALUMINUM_ORE => Some("aetherwork:raw_aluminum"),
        crate::BLOCK_COAL_SEAM => Some("aetherwork:aether_coal"),
        crate::BLOCK_IRON_ORE => Some("aetherwork:raw_iron"),
        crate::BLOCK_SILVER_ORE => Some("aetherwork:raw_silver"),
        crate::BLOCK_LEAD_ORE => Some("aetherwork:raw_lead"),
        crate::BLOCK_GOLD_ORE => Some("aetherwork:raw_gold"),
        crate::BLOCK_AETHERIUM_ORE => Some("aetherwork:aetherium_shard"),
        crate::BLOCK_CRUDE_OIL => Some("aetherwork:crude_oil_canister"),
        crate::BLOCK_TAR_SHALE => Some("aetherwork:tar_shale"),
        crate::BLOCK_LAVA => Some("aetherwork:lava_canister"),
        crate::BLOCK_STORM_REED => Some("aetherwork:storm_reed_fiber"),
        crate::BLOCK_FROST_BERRY_BUSH => Some("aetherwork:frost_berry"),
        crate::BLOCK_WORKBENCH => Some("aetherwork:workbench"),
        crate::BLOCK_MILLSTONE => Some("aetherwork:millstone"),
        crate::BLOCK_LOOM => Some("aetherwork:loom"),
        crate::BLOCK_MIXER_VAT => Some("aetherwork:mixer_vat"),
        crate::BLOCK_FURNACE => Some("aetherwork:arc_furnace"),
        crate::BLOCK_HEALING_CRYSTAL => Some("aetherwork:healing_crystal"),
        crate::BLOCK_CHEST_WOOD => Some("aetherwork:wood_chest"),
        crate::BLOCK_CHEST_COPPER => Some("aetherwork:copper_chest"),
        crate::BLOCK_CHEST_IRON => Some("aetherwork:iron_chest"),
        crate::BLOCK_CHEST_BRASS => Some("aetherwork:brass_chest"),
        crate::BLOCK_CHEST_AETHERIUM => Some("aetherwork:aetherium_chest"),
        crate::BLOCK_ICE => Some("aetherwork:ice"),
        crate::BLOCK_TIMBER_SAPLING => Some("aetherwork:timber_sapling"),
        crate::BLOCK_CHERRY_SAPLING => Some("aetherwork:cherry_sapling"),
        crate::BLOCK_PINE_SAPLING => Some("aetherwork:pine_sapling"),
        crate::BLOCK_MAPLE_SAPLING => Some("aetherwork:maple_sapling"),
        crate::BLOCK_REDWOOD_SAPLING => Some("aetherwork:redwood_sapling"),
        crate::BLOCK_WILDFLOWER_AETHER => Some("aetherwork:aetherbloom"),
        crate::BLOCK_WILDFLOWER_SUN => Some("aetherwork:sunblossom"),
        crate::BLOCK_TALL_GRASS => Some("aetherwork:meadow_grass"),
        crate::BLOCK_FOREST_FERN => Some("aetherwork:forest_fern"),
        crate::BLOCK_WILDFLOWER_ROSE => Some("aetherwork:crimson_rose"),
        crate::BLOCK_WILDFLOWER_LAVENDER => Some("aetherwork:lavender_sprig"),
        crate::BLOCK_WILD_SHRUB => Some("aetherwork:meadow_shrub"),
        crate::BLOCK_DESERT_SAGE => Some("aetherwork:desert_sage"),
        crate::BLOCK_PRICKLY_PEAR => Some("aetherwork:prickly_pear"),
        crate::BLOCK_GLOW_MUSHROOM => Some("aetherwork:lumina_mushroom"),
        crate::BLOCK_RED_TOADSTOOL => Some("aetherwork:crimson_toadstool"),
        crate::BLOCK_TROPICAL_HIBISCUS => Some("aetherwork:flame_hibiscus"),
        crate::BLOCK_DRIPSTONE => Some("aetherwork:dripstone"),
        crate::BLOCK_STALACTITE => Some("aetherwork:dripstone_spire"),
        crate::BLOCK_MAGMA_CRUST => Some("aetherwork:magma_crust"),
        crate::BLOCK_MYCELIUM_TURF => Some("aetherwork:mycelium_turf"),
        crate::BLOCK_GLOW_VINE => Some("aetherwork:glow_vine"),
        crate::BLOCK_SKY_BLOSSOM_VINE => Some("aetherwork:sky_blossom_vine"),
        crate::BLOCK_DRIFT_ROOT => Some("aetherwork:drift_root"),
        crate::BLOCK_KELP_FROND => Some("aetherwork:kelp_frond"),
        crate::BLOCK_SEAGRASS_TUFT => Some("aetherwork:seagrass_tuft"),
        crate::BLOCK_PRISM_CORAL => Some("aetherwork:prism_coral"),
        crate::BLOCK_ABYSSAL_ANEMONE => Some("aetherwork:abyssal_anemone"),
        crate::BLOCK_LOTUS_PAD => Some("aetherwork:lotus_pad"),
        crate::BLOCK_THERMAL_VENT => Some("aetherwork:thermal_vent"),
        crate::BLOCK_MANTLETITE => Some("aetherwork:mantletite"),
        crate::BLOCK_AMBER_RESIN => Some("aetherwork:amber_resin"),
        crate::BLOCK_SALT_CRYSTAL => Some("aetherwork:salt_crystal"),
        crate::BLOCK_OBSIDIAN_GLASS => Some("aetherwork:obsidian_glass"),
        crate::BLOCK_GLOW_LICHEN => Some("aetherwork:glow_lichen"),
        crate::BLOCK_SANDSTONE_CARVED => Some("aetherwork:carved_sandstone"),
        crate::BLOCK_SULFUR_CRUST => Some("aetherwork:sulfur_crust"),
        crate::BLOCK_SHAFT => Some("aetherwork:shaft"),
        crate::BLOCK_COGWHEEL => Some("aetherwork:cogwheel"),
        crate::BLOCK_LARGE_COGWHEEL => Some("aetherwork:large_cogwheel"),
        crate::BLOCK_GEARBOX => Some("aetherwork:gearbox"),
        crate::BLOCK_CLUTCH => Some("aetherwork:clutch"),
        crate::BLOCK_GEARSHIFT => Some("aetherwork:gearshift"),
        crate::BLOCK_WINDMILL_BEARING => Some("aetherwork:windmill_bearing"),
        crate::BLOCK_WATER_WHEEL => Some("aetherwork:water_wheel"),
        crate::BLOCK_STEAM_BOILER => Some("aetherwork:steam_boiler"),
        crate::BLOCK_KINETIC_DYNAMO => Some("aetherwork:copper_dynamo"),
        crate::BLOCK_KINETIC_DYNAMO_T2 => Some("aetherwork:kinetic_dynamo_t2"),
        crate::BLOCK_REFRACTORY_BRICK => Some("aetherwork:refractory_brick"),
        crate::BLOCK_CRUCIBLE_CORE => Some("aetherwork:crucible_core"),
        crate::BLOCK_CRUCIBLE_SPOUT => Some("aetherwork:crucible_spout"),
        crate::BLOCK_CASTING_TABLE => Some("aetherwork:casting_table"),
        crate::BLOCK_CASTING_BASIN => Some("aetherwork:casting_basin"),
        crate::BLOCK_FORGE_ANVIL => Some("aetherwork:forge_anvil"),
        crate::BLOCK_CRUSHING_MILL => Some("aetherwork:crushing_mill"),
        crate::BLOCK_DISTILLATION_STILL => Some("aetherwork:distillation_still"),
        crate::BLOCK_MECHANICAL_BELT => Some("aetherwork:mechanical_belt"),
        crate::BLOCK_CONVEYOR_LIFT => Some("aetherwork:conveyor_lift"),
        crate::BLOCK_CHUTE => Some("aetherwork:chute"),
        crate::BLOCK_FUNNEL => Some("aetherwork:funnel"),
        crate::BLOCK_MECHANICAL_PRESS => Some("aetherwork:mechanical_press"),
        crate::BLOCK_MECHANICAL_SAW => Some("aetherwork:mechanical_saw"),
        crate::BLOCK_ENCASED_FAN => Some("aetherwork:encased_fan"),
        crate::BLOCK_MECHANICAL_MIXER => Some("aetherwork:mechanical_mixer"),
        crate::BLOCK_FOOD_OVEN => Some("aetherwork:food_oven"),
        crate::BLOCK_PIPE_COPPER => Some("aetherwork:copper_pipe"),
        crate::BLOCK_PIPE_IRON => Some("aetherwork:iron_pipe"),
        crate::BLOCK_PIPE_BRASS => Some("aetherwork:brass_pipe"),
        crate::BLOCK_MECHANICAL_PUMP => Some("aetherwork:mechanical_pump"),
        crate::BLOCK_BOILER_CASING => Some("aetherwork:boiler_casing"),
        crate::BLOCK_MULTIBLOCK_BOILER => Some("aetherwork:multiblock_boiler"),
        crate::BLOCK_PRESSURE_TANK => Some("aetherwork:pressure_tank"),
        crate::BLOCK_STEAM_TURBINE => Some("aetherwork:steam_turbine"),
        crate::BLOCK_STEAM_TURBINE_T2 => Some("aetherwork:steam_turbine_t2"),
        crate::BLOCK_EXHAUST_TANK => Some("aetherwork:exhaust_tank"),
        crate::BLOCK_CO2_FILTER => Some("aetherwork:co2_filter"),
        crate::BLOCK_PIPE_VALVE => Some("aetherwork:pipe_valve"),
        crate::BLOCK_PIPE_FLOW_METER => Some("aetherwork:pipe_flow_meter"),
        crate::BLOCK_PIPE_REGULATOR => Some("aetherwork:pipe_regulator"),
        crate::BLOCK_PIPE_GOVERNOR => Some("aetherwork:pipe_governor"),
        crate::BLOCK_WINDMILL_SAIL => Some("aetherwork:windmill_sail"),
        crate::BLOCK_FORCE_FIELD_EMITTER => Some("aetherwork:force_field_emitter"),
        crate::BLOCK_LIGHTNING_ROD => Some("aetherwork:lightning_rod"),
        _ => None,
    }
}

/// Returns the human-readable UI display name for `item_id`.
///
/// Unknown or modded item IDs fall back to title-casing the post-colon snake_case identifier.
pub fn item_display_name(item_id: &str) -> String {
    if let Some(spec) = crate::tools::parse_modular_tool(item_id) {
        let aug = if spec.augment != crate::tools::ToolAugment::None {
            format!(" [{}]", spec.augment.label())
        } else {
            String::new()
        };
        let brk = if spec.durability == 0 {
            " (BROKEN)"
        } else {
            ""
        };
        return format!("{} {}{}{}", spec.head.label(), spec.kind.label(), aug, brk);
    }
    if let Some((part, mat)) = crate::tools::parse_tool_part(item_id) {
        return format!("{} {}", mat.label(), part.label());
    }
    let broken_suffix = if crate::tools::is_item_broken(item_id) {
        " (BROKEN)"
    } else {
        ""
    };
    let item_id = crate::tools::base_item_id(item_id);
    let label: String = match item_id {
        "aetherwork:forge_anvil" => "Tinker's Assembly Bench".into(),
        "aetherwork:pattern_blank" => "Blank Brass Pattern".into(),
        "aetherwork:pattern_pick_head" => "Pickaxe Head Pattern".into(),
        "aetherwork:pattern_axe_head" => "Hatchet Head Pattern".into(),
        "aetherwork:pattern_blade" => "Forge Blade Pattern".into(),
        "aetherwork:pattern_handle" => "Tool Handle Pattern".into(),
        "aetherwork:pattern_collar" => "Riveted Collar Pattern".into(),
        "aetherwork:crude_oil_canister" => "Crude Oil Canister".into(),
        "aetherwork:tar_shale" => "Oil-Bearing Tar Shale".into(),
        "aetherwork:distillation_still" => "Fractional Distillation Still".into(),
        "aetherwork:refined_fuel_canister" => "Refined Fuel Canister".into(),
        "aetherwork:lava_canister" => "Magma Thermal Canister".into(),
        "aetherwork:bitumen_pitch" => "Bitumen Pitch".into(),
        "aetherwork:naphtha_solvent" => "Volatile Naphtha".into(),
        "aetherwork:brass_casing" => "Brass Casing".into(),
        "aetherwork:copper_coil_block" => "Copper Coil Block".into(),
        "aetherwork:aether_glass" => "Aether Glass".into(),
        "aetherwork:ice" => "Glacial Ice".into(),
        "aetherwork:timber_sapling" => "Timber Sapling".into(),
        "aetherwork:cherry_sapling" => "Cherry Sapling".into(),
        "aetherwork:pine_sapling" => "Pine Sapling".into(),
        "aetherwork:maple_sapling" => "Maple Sapling".into(),
        "aetherwork:redwood_sapling" => "Redwood Sapling".into(),
        "aetherwork:aetherbloom" => "Azure Aetherbloom".into(),
        "aetherwork:sunblossom" => "Golden Sunblossom".into(),
        "aetherwork:meadow_grass" => "Meadow Grass Tuft".into(),
        "aetherwork:forest_fern" => "Emerald Forest Fern".into(),
        "aetherwork:crimson_rose" => "Crimson Wildrose".into(),
        "aetherwork:lavender_sprig" => "Aether Lavender".into(),
        "aetherwork:meadow_shrub" => "Wild Leafy Shrub".into(),
        "aetherwork:desert_sage" => "Arid Sagebrush".into(),
        "aetherwork:prickly_pear" => "Flowering Prickly Pear".into(),
        "aetherwork:lumina_mushroom" => "Lumina Cap Mushroom".into(),
        "aetherwork:crimson_toadstool" => "Crimson Toadstool".into(),
        "aetherwork:flame_hibiscus" => "Flame Hibiscus".into(),
        "aetherwork:dripstone" => "Karst Dripstone".into(),
        "aetherwork:dripstone_spire" => "Dripstone Spire".into(),
        "aetherwork:magma_crust" => "Magma Basalt".into(),
        "aetherwork:mycelium_turf" => "Lumina Mycelium".into(),
        "aetherwork:glow_vine" => "Hanging Glow Vine".into(),
        "aetherwork:sky_blossom_vine" => "Aether Sky-Blossom".into(),
        "aetherwork:drift_root" => "Aerial Drift-Root".into(),
        "aetherwork:kelp_frond" => "Aether Kelp".into(),
        "aetherwork:seagrass_tuft" => "Sea Meadow Grass".into(),
        "aetherwork:prism_coral" => "Prism Coral".into(),
        "aetherwork:abyssal_anemone" => "Abyssal Sea-Anemone".into(),
        "aetherwork:lotus_pad" => "Sun-Lotus Pad".into(),
        "aetherwork:thermal_vent" => "Hydrothermal Vent".into(),
        "aetherwork:mantletite" => "Mantletite".into(),
        "aetherwork:amber_resin" => "Fossil Amber".into(),
        "aetherwork:salt_crystal" => "Halite Salt".into(),
        "aetherwork:obsidian_glass" => "Abyssal Obsidian".into(),
        "aetherwork:glow_lichen" => "Bioluminescent Coral".into(),
        "aetherwork:carved_sandstone" => "Ochre Sandstone".into(),
        "aetherwork:sulfur_crust" => "Sulfur Crust".into(),
        "aetherwork:storm_reed_shoot" => "Storm Reed Shoot".into(),
        "aetherwork:frost_berry_shoot" => "Frost Berry Shoot".into(),
        "aetherwork:water_source" => "Aether Water Flask".into(),
        "aetherwork:storm_slate" => "Storm Slate".into(),
        "aetherwork:rich_loam" => "Rich Loam".into(),
        "aetherwork:meadow_turf" => "Meadow Turf".into(),
        "aetherwork:desert_sand" => "Sunbaked Sand".into(),
        "aetherwork:tropical_turf" => "Tropical Turf".into(),
        "aetherwork:permafrost_turf" => "Permafrost Turf".into(),
        "aetherwork:timber_plank" => "Timber Plank".into(),
        "aetherwork:cavern_moss" => "Cavern Moss".into(),
        "aetherwork:aether_crystal" => "Aether Crystal".into(),
        "aetherwork:aether_crystal_spire" => "Aether Crystal Spire".into(),
        "aetherwork:aether_crystal_cluster" => "Prismatic Crystal Cluster".into(),
        "aetherwork:solar_aether_crystal" => "Helios Amber Crystal".into(),
        "aetherwork:void_aether_crystal" => "Umbral Violet Crystal".into(),
        "aetherwork:ferrocrete" => "Weathered Ferrocrete".into(),
        "aetherwork:precursor_alloy" => "Precursor Alloy Girder".into(),
        "aetherwork:arcology_glass" => "Arcology Curtain Glass".into(),
        "aetherwork:surge_conduit" => "Surge-Fused Conduit".into(),
        "aetherwork:precursor_paving" => "Cracked Plaza Paving".into(),
        "aetherwork:healing_crystal" => "Healing Crystal".into(),
        "aetherwork:wood_chest" => "Timber Chest".into(),
        "aetherwork:copper_chest" => "Copper Chest".into(),
        "aetherwork:iron_chest" => "Iron Chest".into(),
        "aetherwork:brass_chest" => "Brass Chest".into(),
        "aetherwork:aetherium_chest" => "Aetherium Vault".into(),
        "aetherwork:copper_chest_upgrade" => "Copper Chest Upgrade".into(),
        "aetherwork:iron_chest_upgrade" => "Iron Chest Upgrade".into(),
        "aetherwork:brass_chest_upgrade" => "Brass Chest Upgrade".into(),
        "aetherwork:aetherium_chest_upgrade" => "Aetherium Chest Upgrade".into(),
        "aetherwork:river_gravel" => "River Gravel".into(),
        "aetherwork:cactus_segment" => "Saguaro Cactus".into(),
        "aetherwork:bamboo_culm" => "Bamboo Culm".into(),
        "aetherwork:cherry_blossom_leaves" => "Cherry Blossom Leaves".into(),
        "aetherwork:redwood_log" => "Redwood Log".into(),
        "aetherwork:red_sand" => "Mesa Red Sand".into(),
        "aetherwork:volcanic_basalt" => "Volcanic Basalt".into(),
        "aetherwork:peat_mud" => "Peat Mud".into(),
        "aetherwork:lavender_turf" => "Lavender Turf".into(),
        "aetherwork:pine_needles" => "Pine Needles".into(),
        "aetherwork:maple_leaves" => "Autumn Maple Leaves".into(),
        "aetherwork:aether_torch" => "Aether Torch".into(),
        "aetherwork:brass_lantern" => "Brass Storm Lantern".into(),
        "aetherwork:sun_wheat_seeds" => "Sun Wheat Seeds".into(),
        "aetherwork:sun_wheat_sheaf" => "Sun Wheat Sheaf".into(),
        "aetherwork:timber_log" => "Timber Log".into(),
        "aetherwork:leaf_foliage" => "Leaf Foliage".into(),
        "aetherwork:snow_clump" => "Snow Clump".into(),
        "aetherwork:golden_flour" => "Golden Flour".into(),
        "aetherwork:aether_orb" => "Aether Orb".into(),
        "aetherwork:biome_dictionary" => "Biome Dictionary".into(),
        "aetherwork:storm_reed_fiber" => "Storm Reed Fiber".into(),
        "aetherwork:insulated_aether_mesh" => "Insulated Aether Mesh".into(),
        "aetherwork:frost_berry" => "Frost Berry".into(),
        "aetherwork:hearty_kin_treat" => "Hearty Kin Treat".into(),
        "aetherwork:aether_coal" => "Aether Coal".into(),
        "aetherwork:raw_copper" => "Raw Copper".into(),
        "aetherwork:copper_ingot" => "Copper Ingot".into(),
        "aetherwork:raw_zinc" => "Raw Zinc".into(),
        "aetherwork:zinc_ingot" => "Zinc Ingot".into(),
        "aetherwork:brass_ingot" => "Brass Ingot".into(),
        "aetherwork:brass_gear" => "Brass Gear".into(),
        "aetherwork:raw_iron" => "Raw Iron".into(),
        "aetherwork:iron_ingot" => "Iron Ingot".into(),
        "aetherwork:raw_gold" => "Raw Gold".into(),
        "aetherwork:gold_ingot" => "Gold Ingot".into(),
        "aetherwork:aetherium_shard" => "Aetherium Shard".into(),
        "aetherwork:aetherium_ingot" => "Aetherium Ingot".into(),
        "aetherwork:tin_ingot" => "Tin Ingot".into(),
        "aetherwork:raw_tin" => "Raw Tin".into(),
        "aetherwork:raw_silver" => "Raw Silver".into(),
        "aetherwork:raw_lead" => "Raw Lead".into(),
        "aetherwork:raw_aluminum" => "Raw Aluminum".into(),
        "aetherwork:silver_ingot" => "Silver Ingot".into(),
        "aetherwork:bronze_ingot" => "Bronze Ingot".into(),
        "aetherwork:steel_ingot" => "Steel Ingot".into(),
        "aetherwork:lead_ingot" => "Lead Ingot".into(),
        "aetherwork:aluminum_ingot" => "Aluminum Ingot".into(),
        "aetherwork:electrum_ingot" => "Electrum Ingot".into(),
        "aetherwork:copper_dust" => "Copper Dust".into(),
        "aetherwork:zinc_dust" => "Zinc Dust".into(),
        "aetherwork:iron_dust" => "Iron Dust".into(),
        "aetherwork:gold_dust" => "Gold Dust".into(),
        "aetherwork:tin_dust" => "Tin Dust".into(),
        "aetherwork:silver_dust" => "Silver Dust".into(),
        "aetherwork:lead_dust" => "Lead Dust".into(),
        "aetherwork:aluminum_dust" => "Aluminum Dust".into(),
        "aetherwork:coal_dust" => "Coal Dust".into(),
        "aetherwork:crushing_mill" => "Crushing Mill".into(),
        "aetherwork:slate_pickaxe" => "Slate Pickaxe".into(),
        "aetherwork:copper_pickaxe" => "Copper Pickaxe".into(),
        "aetherwork:iron_pickaxe" => "Iron Pickaxe".into(),
        "aetherwork:aetherium_pickaxe" => "Aetherium Pickaxe".into(),
        "aetherwork:slate_axe" => "Slate Axe".into(),
        "aetherwork:copper_axe" => "Copper Axe".into(),
        "aetherwork:iron_axe" => "Iron Axe".into(),
        "aetherwork:aetherium_axe" => "Aetherium Axe".into(),
        "aetherwork:slate_spear" => "Slate Spear".into(),
        "aetherwork:brass_halberd" => "Brass Halberd".into(),
        "aetherwork:iron_broadsword" => "Iron Broadsword".into(),
        "aetherwork:iron_buckler" => "Iron Buckler".into(),
        "aetherwork:storm_capacitor_core" => "Storm Capacitor Core".into(),
        "aetherwork:frost_capacitor" => "Frost Capacitor".into(),
        "aetherwork:solar_prism" => "Solar Prism".into(),
        "aetherwork:vitality_salve" => "Vitality Salve".into(),
        "aetherwork:aether_elixir" => "Aether Elixir".into(),
        "aetherwork:copper_buckler" => "Copper Buckler".into(),
        "aetherwork:aegis_ward_charm" => "Aegis Ward Charm".into(),
        "aetherwork:copper_spear" => "Copper Spear".into(),
        "aetherwork:aether_blade" => "Aether Blade".into(),
        "aetherwork:kin_essence" => "Kin Essence".into(),
        "aetherwork:workbench" => "Workbench".into(),
        "aetherwork:portable_workbench" => "Portable Workbench".into(),
        "aetherwork:millstone" => "Millstone".into(),
        "aetherwork:portable_millstone" => "Portable Millstone".into(),
        "aetherwork:loom" => "Loom".into(),
        "aetherwork:portable_loom" => "Portable Loom".into(),
        "aetherwork:mixer_vat" => "Mixer Vat".into(),
        "aetherwork:portable_mixer_vat" => "Portable Mixer Vat".into(),
        "aetherwork:arc_furnace" => "Arc Furnace".into(),
        "aetherwork:portable_furnace" => "Portable Furnace".into(),
        "aetherwork:shaft" => "Drive Axle".into(),
        "aetherwork:cogwheel" => "Clockwork Pinion".into(),
        "aetherwork:large_cogwheel" => "Crown Gear".into(),
        "aetherwork:gearbox" => "Bevel Junction".into(),
        "aetherwork:clutch" => "Torque Coupler".into(),
        "aetherwork:gearshift" => "Phase Reverser".into(),
        "aetherwork:windmill_bearing" => "Zephyr Rotor Hub".into(),
        "aetherwork:water_wheel" => "Hydro Turbine".into(),
        "aetherwork:steam_boiler" => "Aether Boiler".into(),
        "aetherwork:copper_dynamo" => "Flux Dynamo (T1)".into(),
        "aetherwork:kinetic_dynamo_t2" => "Industrial Dynamo (T2)".into(),
        "aetherwork:refractory_brick" => "Refractory Brick".into(),
        "aetherwork:crucible_core" => "Crucible Core".into(),
        "aetherwork:crucible_spout" => "Crucible Pour Spout".into(),
        "aetherwork:casting_table" => "Casting Table".into(),
        "aetherwork:casting_basin" => "Casting Basin".into(),
        "aetherwork:mechanical_belt" => "Conveyor Strap".into(),
        "aetherwork:conveyor_lift" => "Conveyor Lift".into(),
        "aetherwork:chute" => "Drop Hopper".into(),
        "aetherwork:funnel" => "Feed Nozzle".into(),
        "aetherwork:mechanical_press" => "Forge Stamping Ram".into(),
        "aetherwork:mechanical_saw" => "Rotary Timber Mill".into(),
        "aetherwork:encased_fan" => "Bellows Blower".into(),
        "aetherwork:mechanical_mixer" => "Mechanical Mixer".into(),
        "aetherwork:food_oven" => "Hearth Tunnel Oven".into(),
        "aetherwork:copper_pipe" => "Copper Fluid Pipe".into(),
        "aetherwork:iron_pipe" => "Iron Pressure Pipe".into(),
        "aetherwork:brass_pipe" => "Brass High-Pressure Pipe".into(),
        "aetherwork:mechanical_pump" => "Mechanical Water Pump".into(),
        "aetherwork:boiler_casing" => "Boiler Firebox Casing".into(),
        "aetherwork:multiblock_boiler" => "Industrial Boiler Controller".into(),
        "aetherwork:pressure_tank" => "Steam Pressure Tank".into(),
        "aetherwork:steam_turbine" => "Steam Turbine (T1)".into(),
        "aetherwork:steam_turbine_t2" => "High-Pressure Turbine (T2)".into(),
        "aetherwork:exhaust_tank" => "Exhaust Capture Tank".into(),
        "aetherwork:co2_filter" => "CO2 Exhaust Filter".into(),
        "aetherwork:pipe_valve" => "Pipe Shutoff Valve".into(),
        "aetherwork:pipe_flow_meter" => "Flow Check Valve".into(),
        "aetherwork:pipe_regulator" => "Pressure Regulator".into(),
        "aetherwork:pipe_governor" => "Flow Governor".into(),
        "aetherwork:liquid_fuel_canister" => "Coal-Tar Fuel Canister".into(),
        "aetherwork:windmill_sail" => "Canvas Vane".into(),
        "aetherwork:force_field_emitter" => "Aegis Field Pylon".into(),
        "aetherwork:lightning_rod" => "Storm Lightning Rod".into(),
        "aetherwork:wrench" => "Tinker's Spanner".into(),
        "aetherwork:copper_sheet" => "Copper Sheet".into(),
        "aetherwork:iron_sheet" => "Iron Sheet".into(),
        "aetherwork:gold_sheet" => "Gold Sheet".into(),
        "aetherwork:brass_sheet" => "Brass Sheet".into(),
        "aetherwork:wheat_flour" => "Wheat Flour".into(),
        "aetherwork:dough" => "Dough".into(),
        "aetherwork:bread" => "Bread".into(),
        "aetherwork:raw_berry_tart" => "Raw Berry Tart".into(),
        "aetherwork:frost_berry_tart" => "Frost Berry Tart".into(),
        "aetherwork:roasted_frost_berry" => "Roasted Frost Berry".into(),
        "aetherwork:charred_food" => "Charred Food".into(),
        other => {
            let short = other.split(':').next_back().unwrap_or(other);
            short
                .split('_')
                .filter(|w| !w.is_empty())
                .map(|w| {
                    let mut chars = w.chars();
                    match chars.next() {
                        Some(first) => {
                            format!("{}{}", first.to_ascii_uppercase(), chars.as_str())
                        }
                        None => String::new(),
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        }
    };
    if broken_suffix.is_empty() {
        label
    } else {
        format!("{label}{broken_suffix}")
    }
}

/// Returns a 3-letter uppercase badge code for `item_id` used in compact HUD/slot overlays.
///
/// Falls back to `"ITM"` for unrecognized item IDs.
pub fn item_short_code(item_id: &str) -> &'static str {
    if crate::tools::parse_modular_tool(item_id).is_some() {
        return "FRG";
    }
    if crate::tools::parse_tool_part(item_id).is_some() {
        return "PRT";
    }
    let item_id = crate::tools::base_item_id(item_id);
    match item_id {
        "aetherwork:forge_anvil" => "ANV",
        "aetherwork:pattern_blank" => "PTB",
        "aetherwork:pattern_pick_head" => "PTP",
        "aetherwork:pattern_axe_head" => "PTA",
        "aetherwork:pattern_blade" => "PTL",
        "aetherwork:pattern_handle" => "PTH",
        "aetherwork:pattern_collar" => "PTC",
        "aetherwork:crude_oil_canister" => "OIL",
        "aetherwork:tar_shale" => "TSH",
        "aetherwork:distillation_still" => "DST",
        "aetherwork:refined_fuel_canister" => "RFL",
        "aetherwork:lava_canister" => "LVC",
        "aetherwork:bitumen_pitch" => "BTM",
        "aetherwork:naphtha_solvent" => "NPH",
        "aetherwork:brass_casing" => "BRS",
        "aetherwork:copper_coil_block" => "COL",
        "aetherwork:aether_glass" => "GLS",
        "aetherwork:ice" => "ICE",
        "aetherwork:timber_sapling" => "SAP",
        "aetherwork:cherry_sapling" => "CSP",
        "aetherwork:pine_sapling" => "PSP",
        "aetherwork:maple_sapling" => "MSP",
        "aetherwork:redwood_sapling" => "RSP",
        "aetherwork:aetherbloom" => "ABL",
        "aetherwork:sunblossom" => "SBL",
        "aetherwork:meadow_grass" => "GRS",
        "aetherwork:forest_fern" => "FRN",
        "aetherwork:crimson_rose" => "ROS",
        "aetherwork:lavender_sprig" => "LVD",
        "aetherwork:meadow_shrub" => "SHB",
        "aetherwork:desert_sage" => "SAG",
        "aetherwork:prickly_pear" => "PPR",
        "aetherwork:lumina_mushroom" => "LMN",
        "aetherwork:crimson_toadstool" => "TDS",
        "aetherwork:flame_hibiscus" => "HBC",
        "aetherwork:dripstone" => "DRP",
        "aetherwork:dripstone_spire" => "SPR",
        "aetherwork:magma_crust" => "MGM",
        "aetherwork:mycelium_turf" => "MYC",
        "aetherwork:glow_vine" => "GVN",
        "aetherwork:sky_blossom_vine" => "SBL",
        "aetherwork:drift_root" => "DRT",
        "aetherwork:kelp_frond" => "KLP",
        "aetherwork:seagrass_tuft" => "SGR",
        "aetherwork:prism_coral" => "PCR",
        "aetherwork:abyssal_anemone" => "ANM",
        "aetherwork:lotus_pad" => "LTS",
        "aetherwork:thermal_vent" => "TVT",
        "aetherwork:mantletite" => "MNT",
        "aetherwork:amber_resin" => "AMB",
        "aetherwork:salt_crystal" => "SLT",
        "aetherwork:obsidian_glass" => "OBS",
        "aetherwork:glow_lichen" => "CRL",
        "aetherwork:carved_sandstone" => "SST",
        "aetherwork:sulfur_crust" => "SLF",
        "aetherwork:storm_reed_shoot" => "RDS",
        "aetherwork:frost_berry_shoot" => "FBS",
        "aetherwork:water_source" => "WTR",
        "aetherwork:storm_slate" => "SLT",
        "aetherwork:rich_loam" => "LOM",
        "aetherwork:meadow_turf" => "TRF",
        "aetherwork:desert_sand" => "SND",
        "aetherwork:tropical_turf" => "TRP",
        "aetherwork:permafrost_turf" => "PRM",
        "aetherwork:timber_plank" => "PLK",
        "aetherwork:cavern_moss" => "MOS",
        "aetherwork:aether_crystal" => "CRY",
        "aetherwork:aether_crystal_spire" => "ACS",
        "aetherwork:aether_crystal_cluster" => "ACL",
        "aetherwork:solar_aether_crystal" => "SAC",
        "aetherwork:void_aether_crystal" => "VAC",
        "aetherwork:ferrocrete" => "FRC",
        "aetherwork:precursor_alloy" => "PAG",
        "aetherwork:arcology_glass" => "ACG",
        "aetherwork:surge_conduit" => "SGC",
        "aetherwork:precursor_paving" => "PPV",
        "aetherwork:healing_crystal" => "HLC",
        "aetherwork:wood_chest" => "CHS",
        "aetherwork:copper_chest" => "CCH",
        "aetherwork:iron_chest" => "ICH",
        "aetherwork:brass_chest" => "BCH",
        "aetherwork:aetherium_chest" => "ACH",
        "aetherwork:copper_chest_upgrade" => "UCU",
        "aetherwork:iron_chest_upgrade" => "UIU",
        "aetherwork:brass_chest_upgrade" => "UBU",
        "aetherwork:aetherium_chest_upgrade" => "UAU",
        "aetherwork:river_gravel" => "GRV",
        "aetherwork:cactus_segment" => "CAC",
        "aetherwork:bamboo_culm" => "BMB",
        "aetherwork:cherry_blossom_leaves" => "CHR",
        "aetherwork:redwood_log" => "RDW",
        "aetherwork:red_sand" => "RSD",
        "aetherwork:volcanic_basalt" => "BSL",
        "aetherwork:peat_mud" => "PET",
        "aetherwork:lavender_turf" => "LAV",
        "aetherwork:pine_needles" => "PIN",
        "aetherwork:maple_leaves" => "MPL",
        "aetherwork:aether_torch" => "TRC",
        "aetherwork:brass_lantern" => "LNT",
        "aetherwork:sun_wheat_seeds" => "SED",
        "aetherwork:sun_wheat_sheaf" => "WHT",
        "aetherwork:timber_log" => "LOG",
        "aetherwork:leaf_foliage" => "LEF",
        "aetherwork:snow_clump" => "SNW",
        "aetherwork:golden_flour" => "FLR",
        "aetherwork:aether_orb" => "ORB",
        "aetherwork:biome_dictionary" => "BIO",
        "aetherwork:storm_reed_fiber" => "FBR",
        "aetherwork:insulated_aether_mesh" => "MSH",
        "aetherwork:frost_berry" => "BRY",
        "aetherwork:hearty_kin_treat" => "TRT",
        "aetherwork:aether_coal" => "ACL",
        "aetherwork:raw_copper" => "RCP",
        "aetherwork:copper_ingot" => "COP",
        "aetherwork:raw_zinc" => "RZN",
        "aetherwork:zinc_ingot" => "ZNC",
        "aetherwork:brass_ingot" => "BRN",
        "aetherwork:brass_gear" => "GER",
        "aetherwork:raw_iron" => "RIR",
        "aetherwork:iron_ingot" => "IRN",
        "aetherwork:raw_gold" => "RGD",
        "aetherwork:gold_ingot" => "GLD",
        "aetherwork:aetherium_shard" => "ASH",
        "aetherwork:aetherium_ingot" => "ATH",
        "aetherwork:tin_ingot" => "TIN",
        "aetherwork:raw_tin" => "RTN",
        "aetherwork:raw_silver" => "RSV",
        "aetherwork:raw_lead" => "RLD",
        "aetherwork:raw_aluminum" => "RAL",
        "aetherwork:silver_ingot" => "SLV",
        "aetherwork:bronze_ingot" => "BRZ",
        "aetherwork:steel_ingot" => "STL",
        "aetherwork:lead_ingot" => "LED",
        "aetherwork:aluminum_ingot" => "ALU",
        "aetherwork:electrum_ingot" => "ELC",
        "aetherwork:copper_dust" => "CPD",
        "aetherwork:zinc_dust" => "ZND",
        "aetherwork:iron_dust" => "IRD",
        "aetherwork:gold_dust" => "GDD",
        "aetherwork:tin_dust" => "TND",
        "aetherwork:silver_dust" => "SVD",
        "aetherwork:lead_dust" => "LDD",
        "aetherwork:aluminum_dust" => "ALD",
        "aetherwork:coal_dust" => "CLD",
        "aetherwork:crushing_mill" => "CRU",
        "aetherwork:slate_pickaxe" => "SPK",
        "aetherwork:copper_pickaxe" => "CPK",
        "aetherwork:iron_pickaxe" => "IPK",
        "aetherwork:aetherium_pickaxe" => "APK",
        "aetherwork:slate_axe" => "SAX",
        "aetherwork:copper_axe" => "CAX",
        "aetherwork:iron_axe" => "IAX",
        "aetherwork:aetherium_axe" => "AAX",
        "aetherwork:slate_spear" => "SSP",
        "aetherwork:brass_halberd" => "BHB",
        "aetherwork:iron_broadsword" => "IBS",
        "aetherwork:iron_buckler" => "IBC",
        "aetherwork:storm_capacitor_core" => "CAP",
        "aetherwork:frost_capacitor" => "FRC",
        "aetherwork:solar_prism" => "PRS",
        "aetherwork:vitality_salve" => "SLV",
        "aetherwork:aether_elixir" => "ELX",
        "aetherwork:copper_buckler" => "BCK",
        "aetherwork:aegis_ward_charm" => "WRD",
        "aetherwork:copper_spear" => "SPR",
        "aetherwork:aether_blade" => "BLD",
        "aetherwork:kin_essence" => "ESS",
        "aetherwork:workbench" => "WBH",
        "aetherwork:portable_workbench" => "PWB",
        "aetherwork:millstone" => "MIL",
        "aetherwork:portable_millstone" => "PML",
        "aetherwork:loom" => "LOM",
        "aetherwork:portable_loom" => "PLM",
        "aetherwork:mixer_vat" => "MXV",
        "aetherwork:portable_mixer_vat" => "PMX",
        "aetherwork:arc_furnace" => "FRN",
        "aetherwork:portable_furnace" => "PFR",
        "aetherwork:shaft" => "AXL",
        "aetherwork:cogwheel" => "PIN",
        "aetherwork:large_cogwheel" => "CRN",
        "aetherwork:gearbox" => "BVL",
        "aetherwork:clutch" => "CPL",
        "aetherwork:gearshift" => "REV",
        "aetherwork:windmill_bearing" => "ZPH",
        "aetherwork:water_wheel" => "TRB",
        "aetherwork:steam_boiler" => "BLR",
        "aetherwork:copper_dynamo" => "DY1",
        "aetherwork:kinetic_dynamo_t2" => "DY2",
        "aetherwork:refractory_brick" => "RFB",
        "aetherwork:crucible_core" => "CRC",
        "aetherwork:crucible_spout" => "CSP",
        "aetherwork:casting_table" => "CTB",
        "aetherwork:casting_basin" => "CBN",
        "aetherwork:mechanical_belt" => "STP",
        "aetherwork:conveyor_lift" => "LFT",
        "aetherwork:chute" => "HOP",
        "aetherwork:funnel" => "NOZ",
        "aetherwork:mechanical_press" => "RAM",
        "aetherwork:mechanical_saw" => "RTM",
        "aetherwork:encased_fan" => "BLW",
        "aetherwork:mechanical_mixer" => "MXR",
        "aetherwork:food_oven" => "OVN",
        "aetherwork:copper_pipe" => "CPP",
        "aetherwork:iron_pipe" => "IPP",
        "aetherwork:brass_pipe" => "BPP",
        "aetherwork:mechanical_pump" => "PMP",
        "aetherwork:boiler_casing" => "BCS",
        "aetherwork:multiblock_boiler" => "IBL",
        "aetherwork:pressure_tank" => "PTK",
        "aetherwork:steam_turbine" => "ST1",
        "aetherwork:steam_turbine_t2" => "ST2",
        "aetherwork:exhaust_tank" => "EXT",
        "aetherwork:co2_filter" => "CO2",
        "aetherwork:pipe_valve" => "VLV",
        "aetherwork:pipe_flow_meter" => "FLW",
        "aetherwork:pipe_regulator" => "REG",
        "aetherwork:pipe_governor" => "GOV",
        "aetherwork:liquid_fuel_canister" => "CTF",
        "aetherwork:windmill_sail" => "VAN",
        "aetherwork:force_field_emitter" => "AEG",
        "aetherwork:lightning_rod" => "ROD",
        "aetherwork:wrench" => "SPN",
        "aetherwork:copper_sheet" => "CSH",
        "aetherwork:iron_sheet" => "ISH",
        "aetherwork:gold_sheet" => "GSH",
        "aetherwork:brass_sheet" => "BSH",
        "aetherwork:wheat_flour" => "FLR",
        "aetherwork:dough" => "DGH",
        "aetherwork:bread" => "BRD",
        "aetherwork:raw_berry_tart" => "RBT",
        "aetherwork:frost_berry_tart" => "FBT",
        "aetherwork:roasted_frost_berry" => "RFB",
        "aetherwork:charred_food" => "CHR",
        _ => "ITM",
    }
}

/// Returns a fallback `[r, g, b, a]` UI swatch color (in `0.0..=1.0`) for `item_id`.
pub fn item_swatch_rgba(item_id: &str) -> [f32; 4] {
    if let Some(spec) = crate::tools::parse_modular_tool(item_id) {
        return spec.head.swatch_rgba();
    }
    if let Some((_, mat)) = crate::tools::parse_tool_part(item_id) {
        return mat.swatch_rgba();
    }
    let item_id = crate::tools::base_item_id(item_id);
    match item_id {
        "aetherwork:forge_anvil" => [0.42, 0.44, 0.50, 1.0],
        "aetherwork:pattern_blank"
        | "aetherwork:pattern_pick_head"
        | "aetherwork:pattern_axe_head"
        | "aetherwork:pattern_blade"
        | "aetherwork:pattern_handle"
        | "aetherwork:pattern_collar" => [0.86, 0.68, 0.28, 1.0],
        "aetherwork:crude_oil_canister" => [0.12, 0.10, 0.16, 1.0],
        "aetherwork:tar_shale" => [0.22, 0.22, 0.26, 1.0],
        "aetherwork:distillation_still" => [0.72, 0.54, 0.30, 1.0],
        "aetherwork:refined_fuel_canister" => [0.98, 0.78, 0.24, 1.0],
        "aetherwork:lava_canister" => [0.98, 0.42, 0.10, 1.0],
        "aetherwork:bitumen_pitch" => [0.16, 0.15, 0.18, 1.0],
        "aetherwork:naphtha_solvent" => [0.76, 0.94, 0.56, 1.0],
        "aetherwork:brass_casing" => [0.82, 0.64, 0.28, 1.0],
        "aetherwork:copper_coil_block" => [0.78, 0.42, 0.23, 1.0],
        "aetherwork:aether_glass" => [0.45, 0.84, 0.96, 1.0],
        "aetherwork:ice" => [0.64, 0.88, 0.98, 1.0],
        "aetherwork:timber_sapling" => [0.34, 0.70, 0.28, 1.0],
        "aetherwork:cherry_sapling" => [0.96, 0.66, 0.82, 1.0],
        "aetherwork:pine_sapling" => [0.18, 0.48, 0.28, 1.0],
        "aetherwork:maple_sapling" => [0.90, 0.46, 0.18, 1.0],
        "aetherwork:redwood_sapling" => [0.54, 0.28, 0.18, 1.0],
        "aetherwork:aetherbloom" => [0.38, 0.82, 0.98, 1.0],
        "aetherwork:sunblossom" => [0.98, 0.82, 0.22, 1.0],
        "aetherwork:meadow_grass" => [0.34, 0.68, 0.26, 1.0],
        "aetherwork:forest_fern" => [0.16, 0.56, 0.28, 1.0],
        "aetherwork:crimson_rose" => [0.90, 0.18, 0.28, 1.0],
        "aetherwork:lavender_sprig" => [0.64, 0.44, 0.92, 1.0],
        "aetherwork:meadow_shrub" => [0.24, 0.58, 0.24, 1.0],
        "aetherwork:desert_sage" => [0.58, 0.68, 0.52, 1.0],
        "aetherwork:prickly_pear" => [0.88, 0.34, 0.62, 1.0],
        "aetherwork:lumina_mushroom" => [0.28, 0.90, 0.94, 1.0],
        "aetherwork:crimson_toadstool" => [0.86, 0.20, 0.18, 1.0],
        "aetherwork:flame_hibiscus" => [0.98, 0.46, 0.16, 1.0],
        "aetherwork:dripstone" => [0.64, 0.56, 0.44, 1.0],
        "aetherwork:dripstone_spire" => [0.72, 0.63, 0.50, 1.0],
        "aetherwork:magma_crust" => [0.92, 0.34, 0.10, 1.0],
        "aetherwork:mycelium_turf" => [0.46, 0.32, 0.68, 1.0],
        "aetherwork:glow_vine" => [0.34, 0.92, 0.68, 1.0],
        "aetherwork:sky_blossom_vine" => [0.52, 0.90, 0.82, 1.0],
        "aetherwork:drift_root" => [0.46, 0.34, 0.24, 1.0],
        "aetherwork:kelp_frond" => [0.18, 0.62, 0.40, 1.0],
        "aetherwork:seagrass_tuft" => [0.24, 0.68, 0.46, 1.0],
        "aetherwork:prism_coral" => [0.92, 0.46, 0.58, 1.0],
        "aetherwork:abyssal_anemone" => [0.32, 0.90, 0.96, 1.0],
        "aetherwork:lotus_pad" => [0.32, 0.72, 0.38, 1.0],
        "aetherwork:thermal_vent" => [0.38, 0.26, 0.22, 1.0],
        "aetherwork:mantletite" => [0.18, 0.16, 0.24, 1.0],
        "aetherwork:amber_resin" => [0.94, 0.64, 0.14, 1.0],
        "aetherwork:salt_crystal" => [0.92, 0.86, 0.88, 1.0],
        "aetherwork:obsidian_glass" => [0.14, 0.10, 0.22, 1.0],
        "aetherwork:glow_lichen" => [0.92, 0.34, 0.78, 1.0],
        "aetherwork:carved_sandstone" => [0.84, 0.68, 0.42, 1.0],
        "aetherwork:sulfur_crust" => [0.88, 0.84, 0.18, 1.0],
        "aetherwork:storm_reed_shoot" => [0.28, 0.72, 0.50, 1.0],
        "aetherwork:frost_berry_shoot" => [0.34, 0.68, 0.92, 1.0],
        "aetherwork:water_source" => [0.18, 0.56, 0.88, 1.0],
        "aetherwork:storm_slate" => [0.38, 0.42, 0.49, 1.0],
        "aetherwork:rich_loam" => [0.47, 0.32, 0.22, 1.0],
        "aetherwork:meadow_turf" => [0.32, 0.60, 0.29, 1.0],
        "aetherwork:desert_sand" => [0.87, 0.76, 0.49, 1.0],
        "aetherwork:tropical_turf" => [0.18, 0.68, 0.36, 1.0],
        "aetherwork:permafrost_turf" => [0.64, 0.74, 0.80, 1.0],
        "aetherwork:timber_plank" => [0.64, 0.46, 0.28, 1.0],
        "aetherwork:cavern_moss" => [0.22, 0.58, 0.42, 1.0],
        "aetherwork:aether_crystal" => [0.34, 0.92, 0.98, 1.0],
        "aetherwork:aether_crystal_spire" => [0.42, 0.94, 1.0, 1.0],
        "aetherwork:aether_crystal_cluster" => [0.56, 0.54, 0.98, 1.0],
        "aetherwork:solar_aether_crystal" => [0.98, 0.78, 0.28, 1.0],
        "aetherwork:void_aether_crystal" => [0.62, 0.34, 0.96, 1.0],
        "aetherwork:ferrocrete" => [0.66, 0.68, 0.67, 1.0],
        "aetherwork:precursor_alloy" => [0.34, 0.42, 0.46, 1.0],
        "aetherwork:arcology_glass" => [0.44, 0.68, 0.72, 0.85],
        "aetherwork:surge_conduit" => [0.24, 0.82, 0.76, 1.0],
        "aetherwork:precursor_paving" => [0.50, 0.54, 0.50, 1.0],
        "aetherwork:healing_crystal" => [0.98, 0.46, 0.78, 1.0],
        "aetherwork:wood_chest" => [0.74, 0.52, 0.28, 1.0],
        "aetherwork:copper_chest" => [0.84, 0.48, 0.28, 1.0],
        "aetherwork:iron_chest" => [0.76, 0.80, 0.86, 1.0],
        "aetherwork:brass_chest" => [0.88, 0.72, 0.28, 1.0],
        "aetherwork:aetherium_chest" => [0.46, 0.84, 1.00, 1.0],
        "aetherwork:copper_chest_upgrade" => [0.88, 0.52, 0.30, 1.0],
        "aetherwork:iron_chest_upgrade" => [0.78, 0.82, 0.88, 1.0],
        "aetherwork:brass_chest_upgrade" => [0.92, 0.76, 0.28, 1.0],
        "aetherwork:aetherium_chest_upgrade" => [0.46, 0.84, 1.00, 1.0],
        "aetherwork:river_gravel" => [0.54, 0.54, 0.52, 1.0],
        "aetherwork:cactus_segment" => [0.22, 0.56, 0.24, 1.0],
        "aetherwork:bamboo_culm" => [0.40, 0.76, 0.28, 1.0],
        "aetherwork:cherry_blossom_leaves" => [0.96, 0.64, 0.78, 1.0],
        "aetherwork:redwood_log" => [0.50, 0.22, 0.16, 1.0],
        "aetherwork:red_sand" => [0.78, 0.39, 0.24, 1.0],
        "aetherwork:volcanic_basalt" => [0.22, 0.23, 0.27, 1.0],
        "aetherwork:peat_mud" => [0.28, 0.22, 0.17, 1.0],
        "aetherwork:lavender_turf" => [0.60, 0.46, 0.78, 1.0],
        "aetherwork:pine_needles" => [0.14, 0.38, 0.24, 1.0],
        "aetherwork:maple_leaves" => [0.86, 0.36, 0.16, 1.0],
        "aetherwork:aether_torch" => [1.0, 0.72, 0.28, 1.0],
        "aetherwork:brass_lantern" => [1.0, 0.88, 0.56, 1.0],
        "aetherwork:sun_wheat_seeds" => [0.66, 0.78, 0.26, 1.0],
        "aetherwork:sun_wheat_sheaf" => [0.94, 0.78, 0.24, 1.0],
        "aetherwork:timber_log" => [0.42, 0.28, 0.18, 1.0],
        "aetherwork:leaf_foliage" => [0.24, 0.56, 0.22, 1.0],
        "aetherwork:snow_clump" => [0.92, 0.96, 1.0, 1.0],
        "aetherwork:golden_flour" => [0.95, 0.89, 0.62, 1.0],
        "aetherwork:aether_orb" => [0.26, 0.92, 0.92, 1.0],
        "aetherwork:biome_dictionary" => [0.32, 0.80, 0.58, 1.0],
        "aetherwork:storm_reed_fiber" => [0.34, 0.68, 0.56, 1.0],
        "aetherwork:insulated_aether_mesh" => [0.58, 0.76, 0.86, 1.0],
        "aetherwork:frost_berry" => [0.46, 0.66, 0.98, 1.0],
        "aetherwork:hearty_kin_treat" => [0.92, 0.48, 0.34, 1.0],
        "aetherwork:aether_coal" => [0.16, 0.18, 0.22, 1.0],
        "aetherwork:raw_copper" => [0.76, 0.42, 0.24, 1.0],
        "aetherwork:copper_ingot" => [0.85, 0.48, 0.28, 1.0],
        "aetherwork:raw_zinc" => [0.54, 0.68, 0.74, 1.0],
        "aetherwork:zinc_ingot" => [0.70, 0.82, 0.86, 1.0],
        "aetherwork:brass_ingot" => [0.90, 0.72, 0.30, 1.0],
        "aetherwork:brass_gear" => [0.86, 0.68, 0.26, 1.0],
        "aetherwork:raw_iron" => [0.64, 0.42, 0.36, 1.0],
        "aetherwork:iron_ingot" => [0.78, 0.80, 0.84, 1.0],
        "aetherwork:raw_gold" => [0.90, 0.72, 0.18, 1.0],
        "aetherwork:gold_ingot" => [1.00, 0.86, 0.32, 1.0],
        "aetherwork:aetherium_shard" => [0.34, 0.90, 0.98, 1.0],
        "aetherwork:aetherium_ingot" => [0.46, 0.96, 1.00, 1.0],
        "aetherwork:tin_ingot" => [0.78, 0.80, 0.82, 1.0],
        "aetherwork:raw_tin" => [0.64, 0.66, 0.68, 1.0],
        "aetherwork:raw_silver" => [0.76, 0.78, 0.84, 1.0],
        "aetherwork:raw_lead" => [0.36, 0.38, 0.44, 1.0],
        "aetherwork:raw_aluminum" => [0.74, 0.78, 0.82, 1.0],
        "aetherwork:silver_ingot" => [0.88, 0.90, 0.95, 1.0],
        "aetherwork:bronze_ingot" => [0.80, 0.56, 0.30, 1.0],
        "aetherwork:steel_ingot" => [0.56, 0.62, 0.70, 1.0],
        "aetherwork:lead_ingot" => [0.42, 0.44, 0.50, 1.0],
        "aetherwork:aluminum_ingot" => [0.86, 0.90, 0.94, 1.0],
        "aetherwork:electrum_ingot" => [0.96, 0.88, 0.46, 1.0],
        "aetherwork:copper_dust" => [0.88, 0.52, 0.30, 1.0],
        "aetherwork:zinc_dust" => [0.72, 0.84, 0.88, 1.0],
        "aetherwork:iron_dust" => [0.74, 0.76, 0.80, 1.0],
        "aetherwork:gold_dust" => [0.98, 0.84, 0.32, 1.0],
        "aetherwork:tin_dust" => [0.76, 0.78, 0.80, 1.0],
        "aetherwork:silver_dust" => [0.86, 0.89, 0.94, 1.0],
        "aetherwork:lead_dust" => [0.44, 0.46, 0.52, 1.0],
        "aetherwork:aluminum_dust" => [0.84, 0.88, 0.92, 1.0],
        "aetherwork:coal_dust" => [0.24, 0.24, 0.28, 1.0],
        "aetherwork:crushing_mill" => [0.64, 0.68, 0.74, 1.0],
        "aetherwork:slate_pickaxe" => [0.50, 0.56, 0.64, 1.0],
        "aetherwork:copper_pickaxe" => [0.86, 0.50, 0.28, 1.0],
        "aetherwork:iron_pickaxe" => [0.80, 0.82, 0.88, 1.0],
        "aetherwork:aetherium_pickaxe" => [0.40, 0.94, 0.98, 1.0],
        "aetherwork:slate_axe" => [0.52, 0.52, 0.58, 1.0],
        "aetherwork:copper_axe" => [0.84, 0.48, 0.26, 1.0],
        "aetherwork:iron_axe" => [0.76, 0.80, 0.86, 1.0],
        "aetherwork:aetherium_axe" => [0.38, 0.90, 0.96, 1.0],
        "aetherwork:slate_spear" => [0.58, 0.62, 0.68, 1.0],
        "aetherwork:brass_halberd" => [0.92, 0.74, 0.32, 1.0],
        "aetherwork:iron_broadsword" => [0.84, 0.88, 0.94, 1.0],
        "aetherwork:iron_buckler" => [0.74, 0.78, 0.84, 1.0],
        "aetherwork:storm_capacitor_core" => [0.74, 0.42, 0.98, 1.0],
        "aetherwork:frost_capacitor" => [0.58, 0.90, 1.0, 1.0],
        "aetherwork:solar_prism" => [1.0, 0.86, 0.38, 1.0],
        "aetherwork:vitality_salve" => [0.28, 0.90, 0.46, 1.0],
        "aetherwork:aether_elixir" => [0.34, 0.94, 0.88, 1.0],
        "aetherwork:copper_buckler" => [0.82, 0.56, 0.30, 1.0],
        "aetherwork:aegis_ward_charm" => [0.52, 0.78, 1.0, 1.0],
        "aetherwork:copper_spear" => [0.88, 0.62, 0.36, 1.0],
        "aetherwork:aether_blade" => [0.38, 0.96, 0.98, 1.0],
        "aetherwork:kin_essence" => [0.96, 0.64, 0.98, 1.0],
        "aetherwork:workbench" => [0.76, 0.54, 0.28, 1.0],
        "aetherwork:portable_workbench" => [0.88, 0.68, 0.30, 1.0],
        "aetherwork:millstone" => [0.58, 0.60, 0.65, 1.0],
        "aetherwork:portable_millstone" => [0.76, 0.72, 0.50, 1.0],
        "aetherwork:loom" => [0.66, 0.46, 0.30, 1.0],
        "aetherwork:portable_loom" => [0.78, 0.64, 0.42, 1.0],
        "aetherwork:mixer_vat" => [0.72, 0.46, 0.28, 1.0],
        "aetherwork:portable_mixer_vat" => [0.84, 0.62, 0.36, 1.0],
        "aetherwork:arc_furnace" => [0.92, 0.46, 0.22, 1.0],
        "aetherwork:portable_furnace" => [0.98, 0.62, 0.26, 1.0],
        "aetherwork:shaft" => [0.58, 0.62, 0.66, 1.0],
        "aetherwork:cogwheel" => [0.72, 0.56, 0.34, 1.0],
        "aetherwork:large_cogwheel" => [0.64, 0.46, 0.26, 1.0],
        "aetherwork:gearbox" => [0.78, 0.62, 0.30, 1.0],
        "aetherwork:clutch" => [0.74, 0.42, 0.32, 1.0],
        "aetherwork:gearshift" => [0.64, 0.54, 0.78, 1.0],
        "aetherwork:windmill_bearing" => [0.84, 0.76, 0.56, 1.0],
        "aetherwork:water_wheel" => [0.44, 0.68, 0.84, 1.0],
        "aetherwork:steam_boiler" => [0.86, 0.48, 0.26, 1.0],
        "aetherwork:copper_dynamo" => [0.88, 0.58, 0.30, 1.0],
        "aetherwork:kinetic_dynamo_t2" => [0.44, 0.66, 0.82, 1.0],
        "aetherwork:refractory_brick" => [0.34, 0.30, 0.32, 1.0],
        "aetherwork:crucible_core" => [0.88, 0.44, 0.18, 1.0],
        "aetherwork:crucible_spout" => [0.76, 0.56, 0.28, 1.0],
        "aetherwork:casting_table" => [0.48, 0.46, 0.44, 1.0],
        "aetherwork:casting_basin" => [0.36, 0.36, 0.40, 1.0],
        "aetherwork:mechanical_belt" => [0.24, 0.26, 0.30, 1.0],
        "aetherwork:conveyor_lift" => [0.28, 0.34, 0.42, 1.0],
        "aetherwork:chute" => [0.52, 0.56, 0.62, 1.0],
        "aetherwork:funnel" => [0.82, 0.66, 0.32, 1.0],
        "aetherwork:mechanical_press" => [0.62, 0.66, 0.72, 1.0],
        "aetherwork:mechanical_saw" => [0.76, 0.78, 0.82, 1.0],
        "aetherwork:encased_fan" => [0.66, 0.82, 0.88, 1.0],
        "aetherwork:mechanical_mixer" => [0.70, 0.58, 0.34, 1.0],
        "aetherwork:food_oven" => [0.78, 0.40, 0.24, 1.0],
        "aetherwork:copper_pipe" => [0.84, 0.50, 0.28, 1.0],
        "aetherwork:iron_pipe" => [0.68, 0.74, 0.82, 1.0],
        "aetherwork:brass_pipe" => [0.88, 0.72, 0.30, 1.0],
        "aetherwork:mechanical_pump" => [0.36, 0.72, 0.90, 1.0],
        "aetherwork:boiler_casing" => [0.46, 0.48, 0.54, 1.0],
        "aetherwork:multiblock_boiler" => [0.92, 0.42, 0.22, 1.0],
        "aetherwork:pressure_tank" => [0.78, 0.82, 0.88, 1.0],
        "aetherwork:steam_turbine" => [0.86, 0.74, 0.42, 1.0],
        "aetherwork:steam_turbine_t2" => [0.56, 0.68, 0.80, 1.0],
        "aetherwork:exhaust_tank" => [0.40, 0.44, 0.48, 1.0],
        "aetherwork:co2_filter" => [0.34, 0.78, 0.56, 1.0],
        "aetherwork:pipe_valve" => [0.84, 0.28, 0.24, 1.0],
        "aetherwork:pipe_flow_meter" => [0.34, 0.76, 0.90, 1.0],
        "aetherwork:pipe_regulator" => [0.92, 0.68, 0.28, 1.0],
        "aetherwork:pipe_governor" => [0.68, 0.50, 0.88, 1.0],
        "aetherwork:liquid_fuel_canister" => [0.94, 0.58, 0.20, 1.0],
        "aetherwork:windmill_sail" => [0.94, 0.90, 0.76, 1.0],
        "aetherwork:force_field_emitter" => [0.34, 0.88, 0.98, 1.0],
        "aetherwork:lightning_rod" => [0.88, 0.72, 0.34, 1.0],
        "aetherwork:wrench" => [0.92, 0.74, 0.32, 1.0],
        "aetherwork:copper_sheet" => [0.88, 0.52, 0.28, 1.0],
        "aetherwork:iron_sheet" => [0.78, 0.82, 0.88, 1.0],
        "aetherwork:gold_sheet" => [0.98, 0.82, 0.28, 1.0],
        "aetherwork:brass_sheet" => [0.88, 0.72, 0.30, 1.0],
        "aetherwork:wheat_flour" => [0.94, 0.90, 0.74, 1.0],
        "aetherwork:dough" => [0.90, 0.82, 0.60, 1.0],
        "aetherwork:bread" => [0.84, 0.60, 0.30, 1.0],
        "aetherwork:raw_berry_tart" => [0.76, 0.54, 0.72, 1.0],
        "aetherwork:frost_berry_tart" => [0.66, 0.48, 0.88, 1.0],
        "aetherwork:roasted_frost_berry" => [0.82, 0.44, 0.58, 1.0],
        "aetherwork:charred_food" => [0.18, 0.16, 0.16, 1.0],
        _ => [0.68, 0.70, 0.74, 1.0],
    }
}

/// Harvesting tool category used to match preferred block-breaking tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolKind {
    /// Stone, ore, crystal, and metal-machine harvesting tool.
    Pickaxe,
    /// Timber, plank, foliage, and wood-station harvesting tool.
    Axe,
}

/// Returns `(ToolKind, tier)` for tiered tools (`1` = Slate, `2` = Copper, `3` = Iron,
/// `4` = Aetherium), or `None` if `item_id` is not a harvesting tool.
pub fn item_tool_info(item_id: &str) -> Option<(ToolKind, u8)> {
    if crate::tools::is_item_broken(item_id) {
        return None;
    }
    if let Some(spec) = crate::tools::parse_modular_tool(item_id) {
        let stats = spec.compute_stats();
        return match spec.kind {
            crate::tools::ForgedToolKind::Pickaxe => Some((ToolKind::Pickaxe, stats.harvest_tier)),
            crate::tools::ForgedToolKind::Hatchet => Some((ToolKind::Axe, stats.harvest_tier)),
            crate::tools::ForgedToolKind::Blade => None,
        };
    }
    match crate::tools::base_item_id(item_id) {
        "aetherwork:slate_pickaxe" => Some((ToolKind::Pickaxe, 1)),
        "aetherwork:copper_pickaxe" => Some((ToolKind::Pickaxe, 2)),
        "aetherwork:iron_pickaxe" => Some((ToolKind::Pickaxe, 3)),
        "aetherwork:aetherium_pickaxe" => Some((ToolKind::Pickaxe, 4)),
        "aetherwork:slate_axe" => Some((ToolKind::Axe, 1)),
        "aetherwork:copper_axe" => Some((ToolKind::Axe, 2)),
        "aetherwork:iron_axe" => Some((ToolKind::Axe, 3)),
        "aetherwork:aetherium_axe" => Some((ToolKind::Axe, 4)),
        _ => None,
    }
}

/// Returns the minimum pickaxe tier (`0`..=`3`) required to harvest `block_id` (`0` = bare-handed).
pub fn block_required_pickaxe_tier(block_id: u16) -> u8 {
    crate::blocks::block_def(block_id).pickaxe_tier
}

/// Returns a player-facing label describing the pickaxe tier required for `tier`.
pub fn required_pickaxe_label(tier: u8) -> &'static str {
    match tier {
        1 => "Slate Pickaxe (Tier 1+)",
        2 => "Copper Pickaxe (Tier 2+)",
        3 => "Iron Pickaxe (Tier 3+)",
        4 => "Aetherium Pickaxe (Tier 4)",
        _ => "Pickaxe",
    }
}

/// Returns the preferred tool kind for speeding up breaking `block_id`, if any.
pub fn block_preferred_tool(block_id: u16) -> Option<ToolKind> {
    match crate::blocks::block_def(block_id).preferred_tool {
        crate::blocks::BTOOL_PICKAXE => Some(ToolKind::Pickaxe),
        crate::blocks::BTOOL_AXE => Some(ToolKind::Axe),
        _ => None,
    }
}

/// Base time (in seconds) required to break `block_id` bare-handed in Survival mode.
pub fn block_base_hardness_secs(block_id: u16) -> f32 {
    crate::blocks::block_def(block_id).hardness_secs
}

/// Computes the Survival-mode mining/harvesting duration (in seconds) for `block_id` given the
/// player's currently selected item and character `mine_cooldown_mult`.
pub fn block_break_duration_secs(
    block_id: u16,
    selected_item_id: Option<&str>,
    mine_cooldown_mult: f32,
) -> f32 {
    if crate::is_unbreakable_block(block_id) {
        return f32::INFINITY;
    }
    let base = block_base_hardness_secs(block_id);
    if base <= 0.0 {
        return 0.0;
    }
    let preferred = block_preferred_tool(block_id);
    let speed_factor = match (preferred, selected_item_id.and_then(item_tool_info)) {
        // Matching modular forged tool uses its exact computed alloy/handle/augment speed.
        (Some(pref), Some((held_kind, tier))) if pref == held_kind => {
            if let Some(spec) = selected_item_id.and_then(crate::tools::parse_modular_tool) {
                spec.compute_stats().mining_speed
            } else {
                match tier {
                    1 => 2.6,
                    2 => 4.0,
                    3 => 5.8,
                    _ => 8.2,
                }
            }
        }
        // Non-preferred tools still give a small 12%-per-tier bonus over bare hands.
        (_, Some((_, tier))) => 1.0 + (tier as f32) * 0.12,
        _ => 1.0,
    };
    let mult = mine_cooldown_mult.clamp(0.45, 1.80);
    ((base / speed_factor) * mult).clamp(0.12, 8.0)
}

/// Returns `(hp_heal, shield_grant, consumed_on_use)` for consumables, bucklers, and charms.
pub fn item_heal_and_shield(item_id: &str) -> (f32, f32, bool) {
    // Returns (hp_heal, shield_grant, consumed_on_use)
    match item_id {
        "aetherwork:frost_berry" => (15.0, 0.0, true),
        "aetherwork:kelp_frond" => (4.0, 0.0, true),
        "aetherwork:roasted_frost_berry" => (25.0, 0.0, true),
        "aetherwork:bread" => (30.0, 0.0, true),
        "aetherwork:frost_berry_tart" => (45.0, 0.0, true),
        "aetherwork:charred_food" => (2.0, 0.0, true),
        "aetherwork:golden_flour" => (10.0, 0.0, true),
        "aetherwork:hearty_kin_treat" => (35.0, 0.0, true),
        "aetherwork:vitality_salve" => (50.0, 0.0, true),
        "aetherwork:aether_elixir" => (100.0, 25.0, true),
        "aetherwork:copper_buckler" => (0.0, 25.0, false),
        "aetherwork:iron_buckler" => (0.0, 40.0, false),
        "aetherwork:aegis_ward_charm" => (0.0, 50.0, false),
        _ => (0.0, 0.0, false),
    }
}

/// Returns `true` if `item_id` can be activated directly by the player (consumables, shields, or Biome Dictionary).
pub fn is_self_usable_item(item_id: &str) -> bool {
    if item_id == "aetherwork:biome_dictionary" {
        return true;
    }
    let (heal, shield, _) = item_heal_and_shield(item_id);
    heal > 0.0 || shield > 0.0
}

/// Returns melee attack damage dealt when swinging `item_id` (defaults to `10` for non-weapons).
pub fn item_weapon_damage(item_id: &str) -> u32 {
    if crate::tools::is_item_broken(item_id) {
        return 3;
    }
    if let Some(spec) = crate::tools::parse_modular_tool(item_id) {
        return spec.compute_stats().damage;
    }
    match crate::tools::base_item_id(item_id) {
        "aetherwork:aether_blade" => 46,
        "aetherwork:iron_broadsword" => 35,
        "aetherwork:aetherium_axe" => 32,
        "aetherwork:brass_halberd" => 30,
        "aetherwork:aetherium_pickaxe" => 28,
        "aetherwork:iron_axe" => 25,
        "aetherwork:copper_spear" => 24,
        "aetherwork:iron_pickaxe" => 22,
        "aetherwork:copper_axe" => 20,
        "aetherwork:slate_spear" | "aetherwork:copper_pickaxe" => 18,
        "aetherwork:slate_axe" | "aetherwork:iron_buckler" => 16,
        "aetherwork:slate_pickaxe" | "aetherwork:copper_buckler" => 14,
        _ => 10,
    }
}

/// Computes passive incoming damage reduction (`0.0..=0.55`) from defensive items carried in `inv`.
///
/// Only the strongest buckler (Iron 25% or Copper 18%) applies, stacking additively with the
/// Aegis Ward Charm (+25%) up to a 55% cap.
pub fn inventory_damage_reduction(inv: &PlayerInventory) -> f32 {
    let mut reduction = 0.0f32;
    // Bucklers do not stack with each other; Iron supersedes Copper.
    if inv.count_item("aetherwork:iron_buckler") > 0 {
        reduction += 0.25;
    } else if inv.count_item("aetherwork:copper_buckler") > 0 {
        reduction += 0.18;
    }
    if inv.count_item("aetherwork:aegis_ward_charm") > 0 {
        reduction += 0.25;
    }
    reduction.clamp(0.0, 0.55)
}

/// Returns `(rgb_color, light_radius_blocks)` when holding or carrying an active light source tool.
pub fn item_handheld_light(item_id: &str) -> Option<([f32; 3], f32)> {
    if let Some(spec) = crate::tools::parse_modular_tool(item_id) {
        if spec.head == crate::tools::ToolMaterial::Aetherium {
            return Some(([0.36, 0.92, 1.0], 10.5));
        }
        if spec.collar == crate::tools::ToolMaterial::Aetherium
            || spec.handle == crate::tools::ToolMaterial::Aetherium
        {
            return Some(([0.36, 0.92, 1.0], 7.5));
        }
    }
    match crate::tools::base_item_id(item_id) {
        "aetherwork:brass_lantern" => Some(([1.0, 0.85, 0.56], 24.0)),
        "aetherwork:aether_torch" => Some(([1.0, 0.67, 0.32], 18.0)),
        "aetherwork:aether_crystal" => Some(([0.34, 0.92, 1.0], 14.5)),
        "aetherwork:aether_crystal_spire" => Some(([0.40, 0.94, 1.0], 11.5)),
        "aetherwork:aether_crystal_cluster" => Some(([0.62, 0.66, 1.0], 10.5)),
        "aetherwork:solar_aether_crystal" => Some(([1.0, 0.82, 0.34], 15.5)),
        "aetherwork:void_aether_crystal" => Some(([0.66, 0.38, 1.0], 12.5)),
        "aetherwork:surge_conduit" => Some(([0.30, 0.88, 0.84], 10.5)),
        "aetherwork:healing_crystal" => Some(([0.98, 0.46, 0.78], 13.0)),
        "aetherwork:lumina_mushroom" => Some(([0.28, 0.90, 0.96], 8.5)),
        "aetherwork:aetherium_pickaxe" => Some(([0.36, 0.92, 1.0], 10.5)),
        "aetherwork:aetherium_axe" => Some(([0.36, 0.90, 0.98], 9.5)),
        "aetherwork:aetherium_ingot" | "aetherwork:aetherium_shard" => {
            Some(([0.34, 0.90, 0.98], 8.0))
        }
        "aetherwork:aether_blade" => Some(([0.36, 0.90, 0.96], 8.5)),
        _ => None,
    }
}

/// Returns UI/inspector metadata for `block_id` as `(display_name, namespace, short_code, rgba_swatch, category_tag)`.
pub fn block_display_meta(
    block_id: u16,
) -> (
    &'static str,
    &'static str,
    &'static str,
    [f32; 4],
    &'static str,
) {
    match block_id {
        crate::BLOCK_STORM_SLATE => (
            "Storm Slate",
            "aetherwork",
            "SLT",
            [0.38, 0.42, 0.49, 1.0],
            "STONE",
        ),
        crate::BLOCK_RICH_LOAM => (
            "Rich Loam",
            "aetherwork",
            "LOM",
            [0.47, 0.32, 0.22, 1.0],
            "SOIL",
        ),
        crate::BLOCK_MEADOW_TURF => (
            "Meadow Turf",
            "aetherwork",
            "TRF",
            [0.32, 0.60, 0.29, 1.0],
            "TURF",
        ),
        crate::BLOCK_BRASS_CASING => (
            "Brass Casing",
            "aetherwork",
            "BRS",
            [0.82, 0.64, 0.28, 1.0],
            "TECH",
        ),
        crate::BLOCK_COPPER_COIL => (
            "Copper Coil Block",
            "aetherwork",
            "COL",
            [0.78, 0.42, 0.23, 1.0],
            "TECH",
        ),
        crate::BLOCK_AETHER_GLASS => (
            "Aether Glass",
            "aetherwork",
            "GLS",
            [0.45, 0.84, 0.96, 1.0],
            "GLASS",
        ),
        crate::BLOCK_WATER => (
            "Aether Water Source",
            "aetherwork",
            "WTR",
            [0.18, 0.56, 0.88, 1.0],
            "FLUID",
        ),
        crate::BLOCK_RIVER_WATER => (
            "River Water",
            "aetherwork",
            "RVR",
            [0.20, 0.64, 0.92, 1.0],
            "FLUID",
        ),
        crate::BLOCK_WATER_FLOW_BASE..=crate::BLOCK_WATER_FLOW_MAX => (
            "Flowing Water",
            "aetherwork",
            "FLW",
            [0.22, 0.60, 0.90, 1.0],
            "FLUID",
        ),
        crate::BLOCK_CROP_WHEAT => (
            "Sun Wheat",
            "aetherwork",
            "WHT",
            [0.94, 0.78, 0.24, 1.0],
            "CROP",
        ),
        crate::BLOCK_PLAYER_BEACON => (
            "Outpost Beacon",
            "aetherwork",
            "BCN",
            [0.34, 0.90, 0.98, 1.0],
            "BEACON",
        ),
        crate::BLOCK_TIMBER_LOG => (
            "Timber Log",
            "aetherwork",
            "LOG",
            [0.42, 0.28, 0.18, 1.0],
            "WOOD",
        ),
        crate::BLOCK_LEAF_FOLIAGE => (
            "Leaf Foliage",
            "aetherwork",
            "LEF",
            [0.24, 0.56, 0.22, 1.0],
            "FOLIAGE",
        ),
        crate::BLOCK_SNOW_LAYER => (
            "Snow Layer",
            "aetherwork",
            "SNW",
            [0.92, 0.96, 1.0, 1.0],
            "SNOW",
        ),
        crate::BLOCK_SNOW_DRIFT => (
            "Snow Drift",
            "aetherwork",
            "DRF",
            [0.88, 0.94, 1.0, 1.0],
            "SNOW",
        ),
        crate::BLOCK_DESERT_SAND => (
            "Sunbaked Sand",
            "aetherwork",
            "SND",
            [0.87, 0.76, 0.49, 1.0],
            "SAND",
        ),
        crate::BLOCK_TROPICAL_TURF => (
            "Tropical Turf",
            "aetherwork",
            "TRP",
            [0.18, 0.68, 0.36, 1.0],
            "TURF",
        ),
        crate::BLOCK_PERMAFROST_TURF => (
            "Permafrost Turf",
            "aetherwork",
            "PRM",
            [0.64, 0.74, 0.80, 1.0],
            "TURF",
        ),
        crate::BLOCK_TIMBER_PLANK => (
            "Timber Plank",
            "aetherwork",
            "PLK",
            [0.64, 0.46, 0.28, 1.0],
            "WOOD",
        ),
        crate::BLOCK_CAVERN_MOSS => (
            "Cavern Moss",
            "aetherwork",
            "MOS",
            [0.22, 0.58, 0.42, 1.0],
            "CAVE",
        ),
        crate::BLOCK_AETHER_CRYSTAL => (
            "Aether Crystal",
            "aetherwork",
            "CRY",
            [0.34, 0.92, 0.98, 1.0],
            "CRYSTAL T3",
        ),
        crate::BLOCK_AETHER_CRYSTAL_SPIRE => (
            "Aether Crystal Spire",
            "aetherwork",
            "ACS",
            [0.42, 0.94, 1.0, 1.0],
            "CRYSTAL",
        ),
        crate::BLOCK_AETHER_CRYSTAL_CLUSTER => (
            "Prismatic Crystal Cluster",
            "aetherwork",
            "ACL",
            [0.56, 0.54, 0.98, 1.0],
            "CRYSTAL",
        ),
        crate::BLOCK_SOLAR_AETHER_CRYSTAL => (
            "Helios Amber Crystal",
            "aetherwork",
            "SAC",
            [0.98, 0.78, 0.28, 1.0],
            "CRYSTAL",
        ),
        crate::BLOCK_VOID_AETHER_CRYSTAL => (
            "Umbral Violet Crystal",
            "aetherwork",
            "VAC",
            [0.62, 0.34, 0.96, 1.0],
            "CRYSTAL",
        ),
        crate::BLOCK_FERROCRETE => (
            "Weathered Ferrocrete",
            "aetherwork",
            "FRC",
            [0.66, 0.68, 0.67, 1.0],
            "PRECURSOR",
        ),
        crate::BLOCK_PRECURSOR_ALLOY => (
            "Precursor Alloy Girder",
            "aetherwork",
            "PAG",
            [0.34, 0.42, 0.46, 1.0],
            "PRECURSOR",
        ),
        crate::BLOCK_ARCOLOGY_GLASS => (
            "Arcology Curtain Glass",
            "aetherwork",
            "ACG",
            [0.44, 0.68, 0.72, 0.85],
            "PRECURSOR",
        ),
        crate::BLOCK_SURGE_CONDUIT => (
            "Surge-Fused Conduit",
            "aetherwork",
            "SGC",
            [0.24, 0.82, 0.76, 1.0],
            "PRECURSOR",
        ),
        crate::BLOCK_PRECURSOR_PAVING => (
            "Cracked Plaza Paving",
            "aetherwork",
            "PPV",
            [0.50, 0.54, 0.50, 1.0],
            "PRECURSOR",
        ),
        crate::BLOCK_RIVER_GRAVEL => (
            "River Gravel",
            "aetherwork",
            "GRV",
            [0.54, 0.54, 0.52, 1.0],
            "GRAVEL",
        ),
        crate::BLOCK_CACTUS => (
            "Saguaro Cactus",
            "aetherwork",
            "CAC",
            [0.22, 0.56, 0.24, 1.0],
            "FLORA",
        ),
        crate::BLOCK_BAMBOO => (
            "Bamboo Culm",
            "aetherwork",
            "BMB",
            [0.40, 0.76, 0.28, 1.0],
            "FLORA",
        ),
        crate::BLOCK_CHERRY_LEAVES => (
            "Cherry Blossom Leaves",
            "aetherwork",
            "CHR",
            [0.96, 0.64, 0.78, 1.0],
            "FOLIAGE",
        ),
        crate::BLOCK_REDWOOD_LOG => (
            "Redwood Log",
            "aetherwork",
            "RDW",
            [0.50, 0.22, 0.16, 1.0],
            "WOOD",
        ),
        crate::BLOCK_RED_SAND => (
            "Mesa Red Sand",
            "aetherwork",
            "RSD",
            [0.78, 0.39, 0.24, 1.0],
            "SAND",
        ),
        crate::BLOCK_VOLCANIC_BASALT => (
            "Volcanic Basalt",
            "aetherwork",
            "BSL",
            [0.22, 0.23, 0.27, 1.0],
            "STONE",
        ),
        crate::BLOCK_MUD_PEAT => (
            "Peat Mud",
            "aetherwork",
            "PET",
            [0.28, 0.22, 0.17, 1.0],
            "SOIL",
        ),
        crate::BLOCK_LAVENDER_TURF => (
            "Lavender Turf",
            "aetherwork",
            "LAV",
            [0.60, 0.46, 0.78, 1.0],
            "TURF",
        ),
        crate::BLOCK_PINE_LEAVES => (
            "Pine Needles",
            "aetherwork",
            "PIN",
            [0.14, 0.38, 0.24, 1.0],
            "FOLIAGE",
        ),
        crate::BLOCK_MAPLE_LEAVES => (
            "Autumn Maple Leaves",
            "aetherwork",
            "MPL",
            [0.86, 0.36, 0.16, 1.0],
            "FOLIAGE",
        ),
        crate::BLOCK_AETHER_TORCH => (
            "Aether Torch",
            "aetherwork",
            "TRC",
            [1.0, 0.72, 0.28, 1.0],
            "LIGHT",
        ),
        crate::BLOCK_BRASS_LANTERN => (
            "Brass Storm Lantern",
            "aetherwork",
            "LNT",
            [1.0, 0.88, 0.56, 1.0],
            "LIGHT",
        ),
        crate::BLOCK_COPPER_ORE => (
            "Copper Ore Vein",
            "aetherwork",
            "RCP",
            [0.76, 0.42, 0.24, 1.0],
            "ORE T1",
        ),
        crate::BLOCK_ZINC_ORE => (
            "Zinc Ore Vein",
            "aetherwork",
            "RZN",
            [0.54, 0.68, 0.74, 1.0],
            "ORE T1",
        ),
        crate::BLOCK_TIN_ORE => (
            "Tin Ore Vein",
            "aetherwork",
            "RTN",
            [0.64, 0.66, 0.68, 1.0],
            "ORE T1",
        ),
        crate::BLOCK_ALUMINUM_ORE => (
            "Bauxite Ore Vein",
            "aetherwork",
            "RAL",
            [0.74, 0.78, 0.82, 1.0],
            "ORE T1",
        ),
        crate::BLOCK_SILVER_ORE => (
            "Silver Ore Vein",
            "aetherwork",
            "RSV",
            [0.76, 0.78, 0.84, 1.0],
            "ORE T2",
        ),
        crate::BLOCK_LEAD_ORE => (
            "Lead Ore Vein",
            "aetherwork",
            "RLD",
            [0.36, 0.38, 0.44, 1.0],
            "ORE T2",
        ),
        crate::BLOCK_COAL_SEAM => (
            "Aether Coal Seam",
            "aetherwork",
            "ACL",
            [0.16, 0.18, 0.22, 1.0],
            "FUEL",
        ),
        crate::BLOCK_IRON_ORE => (
            "Iron Ore Vein",
            "aetherwork",
            "RIR",
            [0.64, 0.42, 0.36, 1.0],
            "ORE T2",
        ),
        crate::BLOCK_GOLD_ORE => (
            "Gold Ore Vein",
            "aetherwork",
            "RGD",
            [0.90, 0.72, 0.18, 1.0],
            "ORE T2",
        ),
        crate::BLOCK_AETHERIUM_ORE => (
            "Aetherium Ore Vein",
            "aetherwork",
            "ASH",
            [0.34, 0.90, 0.98, 1.0],
            "ORE T3",
        ),
        crate::BLOCK_STORM_REED => (
            "Wild Storm Reed",
            "aetherwork",
            "FBR",
            [0.30, 0.68, 0.50, 1.0],
            "FLORA",
        ),
        crate::BLOCK_FROST_BERRY_BUSH => (
            "Frost Berry Bush",
            "aetherwork",
            "BRY",
            [0.34, 0.64, 0.92, 1.0],
            "FLORA",
        ),
        crate::BLOCK_WORKBENCH => (
            "Workbench",
            "aetherwork",
            "WBH",
            [0.76, 0.54, 0.28, 1.0],
            "STATION",
        ),
        crate::BLOCK_CHEST_WOOD => (
            "Timber Chest",
            "aetherwork",
            "CHS",
            [0.74, 0.52, 0.28, 1.0],
            "STORAGE",
        ),
        crate::BLOCK_CHEST_COPPER => (
            "Copper Chest",
            "aetherwork",
            "CCH",
            [0.84, 0.48, 0.28, 1.0],
            "STORAGE",
        ),
        crate::BLOCK_CHEST_IRON => (
            "Iron Chest",
            "aetherwork",
            "ICH",
            [0.76, 0.80, 0.86, 1.0],
            "STORAGE",
        ),
        crate::BLOCK_CHEST_BRASS => (
            "Brass Chest",
            "aetherwork",
            "BCH",
            [0.88, 0.72, 0.28, 1.0],
            "STORAGE",
        ),
        crate::BLOCK_CHEST_AETHERIUM => (
            "Aetherium Chest",
            "aetherwork",
            "ACH",
            [0.54, 0.82, 0.98, 1.0],
            "STORAGE",
        ),
        crate::BLOCK_MILLSTONE => (
            "Millstone",
            "aetherwork",
            "MIL",
            [0.58, 0.60, 0.65, 1.0],
            "STATION",
        ),
        crate::BLOCK_LOOM => (
            "Loom",
            "aetherwork",
            "LOM",
            [0.66, 0.46, 0.30, 1.0],
            "STATION",
        ),
        crate::BLOCK_MIXER_VAT => (
            "Mixer Vat",
            "aetherwork",
            "MXV",
            [0.72, 0.46, 0.28, 1.0],
            "STATION",
        ),
        crate::BLOCK_FURNACE => (
            "Arc Furnace",
            "aetherwork",
            "FRN",
            [0.92, 0.46, 0.22, 1.0],
            "STATION",
        ),
        crate::BLOCK_HEALING_CRYSTAL => (
            "Healing Crystal",
            "aetherwork",
            "HLC",
            [0.98, 0.46, 0.78, 1.0],
            "STATION",
        ),
        crate::BLOCK_ICE => (
            "Glacial Ice",
            "aetherwork",
            "ICE",
            [0.64, 0.88, 0.98, 1.0],
            "ICE",
        ),
        crate::BLOCK_TIMBER_SAPLING => (
            "Timber Sapling",
            "aetherwork",
            "SAP",
            [0.34, 0.70, 0.28, 1.0],
            "SAPLING",
        ),
        crate::BLOCK_CHERRY_SAPLING => (
            "Cherry Sapling",
            "aetherwork",
            "CSP",
            [0.96, 0.66, 0.82, 1.0],
            "SAPLING",
        ),
        crate::BLOCK_PINE_SAPLING => (
            "Pine Sapling",
            "aetherwork",
            "PSP",
            [0.18, 0.48, 0.28, 1.0],
            "SAPLING",
        ),
        crate::BLOCK_MAPLE_SAPLING => (
            "Maple Sapling",
            "aetherwork",
            "MSP",
            [0.90, 0.46, 0.18, 1.0],
            "SAPLING",
        ),
        crate::BLOCK_REDWOOD_SAPLING => (
            "Redwood Sapling",
            "aetherwork",
            "RSP",
            [0.54, 0.28, 0.18, 1.0],
            "SAPLING",
        ),
        crate::BLOCK_WILDFLOWER_AETHER => (
            "Azure Aetherbloom",
            "aetherwork",
            "ABL",
            [0.38, 0.82, 0.98, 1.0],
            "FLOWER",
        ),
        crate::BLOCK_WILDFLOWER_SUN => (
            "Golden Sunblossom",
            "aetherwork",
            "SBL",
            [0.98, 0.82, 0.22, 1.0],
            "FLOWER",
        ),
        crate::BLOCK_TALL_GRASS => (
            "Meadow Grass Tuft",
            "aetherwork",
            "GRS",
            [0.34, 0.68, 0.26, 1.0],
            "GRASS",
        ),
        crate::BLOCK_FOREST_FERN => (
            "Emerald Forest Fern",
            "aetherwork",
            "FRN",
            [0.16, 0.56, 0.28, 1.0],
            "FERN",
        ),
        crate::BLOCK_WILDFLOWER_ROSE => (
            "Crimson Wildrose",
            "aetherwork",
            "ROS",
            [0.90, 0.18, 0.28, 1.0],
            "FLOWER",
        ),
        crate::BLOCK_WILDFLOWER_LAVENDER => (
            "Aether Lavender",
            "aetherwork",
            "LVD",
            [0.64, 0.44, 0.92, 1.0],
            "FLOWER",
        ),
        crate::BLOCK_WILD_SHRUB => (
            "Wild Leafy Shrub",
            "aetherwork",
            "SHB",
            [0.24, 0.58, 0.24, 1.0],
            "BUSH",
        ),
        crate::BLOCK_DESERT_SAGE => (
            "Arid Sagebrush",
            "aetherwork",
            "SAG",
            [0.58, 0.68, 0.52, 1.0],
            "SHRUB",
        ),
        crate::BLOCK_PRICKLY_PEAR => (
            "Flowering Prickly Pear",
            "aetherwork",
            "PPR",
            [0.88, 0.34, 0.62, 1.0],
            "SUCCULENT",
        ),
        crate::BLOCK_GLOW_MUSHROOM => (
            "Lumina Cap Mushroom",
            "aetherwork",
            "LMN",
            [0.28, 0.90, 0.94, 1.0],
            "FUNGI",
        ),
        crate::BLOCK_RED_TOADSTOOL => (
            "Crimson Toadstool",
            "aetherwork",
            "TDS",
            [0.86, 0.20, 0.18, 1.0],
            "FUNGI",
        ),
        crate::BLOCK_TROPICAL_HIBISCUS => (
            "Flame Hibiscus",
            "aetherwork",
            "HBC",
            [0.98, 0.46, 0.16, 1.0],
            "FLOWER",
        ),
        crate::BLOCK_DRIPSTONE => (
            "Karst Dripstone",
            "aetherwork",
            "DRP",
            [0.64, 0.56, 0.44, 1.0],
            "KARST STONE",
        ),
        crate::BLOCK_STALACTITE => (
            "Dripstone Spire",
            "aetherwork",
            "SPR",
            [0.72, 0.63, 0.50, 1.0],
            "SPELEOTHEM",
        ),
        crate::BLOCK_MAGMA_CRUST => (
            "Magma Basalt",
            "aetherwork",
            "MGM",
            [0.92, 0.34, 0.10, 1.0],
            "VOLCANIC",
        ),
        crate::BLOCK_LAVA | crate::BLOCK_LAVA_FLOW_BASE..=crate::BLOCK_LAVA_FLOW_MAX => (
            "Molten Lava",
            "aetherwork",
            "LAV",
            [0.98, 0.36, 0.08, 1.0],
            "HAZARD",
        ),
        crate::BLOCK_MYCELIUM_TURF => (
            "Lumina Mycelium",
            "aetherwork",
            "MYC",
            [0.46, 0.32, 0.68, 1.0],
            "FUNGAL SOIL",
        ),
        crate::BLOCK_GLOW_VINE => (
            "Hanging Glow Vine",
            "aetherwork",
            "GVN",
            [0.34, 0.92, 0.68, 1.0],
            "CAVE VINE",
        ),
        crate::BLOCK_SKY_BLOSSOM_VINE => (
            "Aether Sky-Blossom",
            "aetherwork",
            "SBL",
            [0.52, 0.90, 0.82, 1.0],
            "AERIAL FLORA",
        ),
        crate::BLOCK_DRIFT_ROOT => (
            "Aerial Drift-Root",
            "aetherwork",
            "DRT",
            [0.46, 0.34, 0.24, 1.0],
            "HANGING ROOT",
        ),
        crate::BLOCK_KELP_FROND => (
            "Aether Kelp",
            "aetherwork",
            "KLP",
            [0.18, 0.62, 0.40, 1.0],
            "AQUATIC FLORA",
        ),
        crate::BLOCK_SEAGRASS_TUFT => (
            "Sea Meadow Grass",
            "aetherwork",
            "SGR",
            [0.24, 0.68, 0.46, 1.0],
            "AQUATIC FLORA",
        ),
        crate::BLOCK_PRISM_CORAL => (
            "Prism Coral",
            "aetherwork",
            "PCR",
            [0.92, 0.46, 0.58, 1.0],
            "CORAL REEF",
        ),
        crate::BLOCK_ABYSSAL_ANEMONE => (
            "Abyssal Sea-Anemone",
            "aetherwork",
            "ANM",
            [0.32, 0.90, 0.96, 1.0],
            "ABYSSAL FLORA",
        ),
        crate::BLOCK_LOTUS_PAD => (
            "Sun-Lotus Pad",
            "aetherwork",
            "LTS",
            [0.32, 0.72, 0.38, 1.0],
            "FLOATING FLORA",
        ),
        crate::BLOCK_THERMAL_VENT => (
            "Hydrothermal Vent",
            "aetherwork",
            "TVT",
            [0.38, 0.26, 0.22, 1.0],
            "MINERAL VENT",
        ),
        crate::BLOCK_MANTLETITE => (
            "Mantletite",
            "aetherwork",
            "MNT",
            [0.18, 0.16, 0.24, 1.0],
            "UNBREAKABLE",
        ),
        crate::BLOCK_AMBER_RESIN => (
            "Fossil Amber",
            "aetherwork",
            "AMB",
            [0.94, 0.64, 0.14, 1.0],
            "MINERAL",
        ),
        crate::BLOCK_SALT_CRYSTAL => (
            "Halite Salt",
            "aetherwork",
            "SLT",
            [0.92, 0.86, 0.88, 1.0],
            "EVAPORITE",
        ),
        crate::BLOCK_OBSIDIAN_GLASS => (
            "Abyssal Obsidian",
            "aetherwork",
            "OBS",
            [0.14, 0.10, 0.22, 1.0],
            "VOLCANIC",
        ),
        crate::BLOCK_GLOW_LICHEN => (
            "Bioluminescent Coral",
            "aetherwork",
            "CRL",
            [0.92, 0.34, 0.78, 1.0],
            "CAVE REEF",
        ),
        crate::BLOCK_SANDSTONE_CARVED => (
            "Ochre Sandstone",
            "aetherwork",
            "SST",
            [0.84, 0.68, 0.42, 1.0],
            "SEDIMENTARY",
        ),
        crate::BLOCK_SULFUR_CRUST => (
            "Sulfur Crust",
            "aetherwork",
            "SLF",
            [0.88, 0.84, 0.18, 1.0],
            "GEOTHERMAL",
        ),
        crate::BLOCK_SHAFT => (
            "Drive Axle",
            "aetherwork",
            "AXL",
            [0.58, 0.62, 0.66, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_COGWHEEL => (
            "Clockwork Pinion",
            "aetherwork",
            "PIN",
            [0.72, 0.56, 0.34, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_LARGE_COGWHEEL => (
            "Crown Gear",
            "aetherwork",
            "CRN",
            [0.64, 0.46, 0.26, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_GEARBOX => (
            "Bevel Junction",
            "aetherwork",
            "BVL",
            [0.78, 0.62, 0.30, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_CLUTCH => (
            "Torque Coupler",
            "aetherwork",
            "CPL",
            [0.74, 0.42, 0.32, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_GEARSHIFT => (
            "Phase Reverser",
            "aetherwork",
            "REV",
            [0.64, 0.54, 0.78, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_WINDMILL_BEARING => (
            "Zephyr Rotor Hub",
            "aetherwork",
            "ZPH",
            [0.84, 0.76, 0.56, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_WATER_WHEEL => (
            "Hydro Turbine",
            "aetherwork",
            "TRB",
            [0.44, 0.68, 0.84, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_STEAM_BOILER => (
            "Aether Boiler",
            "aetherwork",
            "BLR",
            [0.86, 0.48, 0.26, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_KINETIC_DYNAMO => (
            "Flux Dynamo (T1)",
            "aetherwork",
            "DY1",
            [0.88, 0.58, 0.30, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_KINETIC_DYNAMO_T2 => (
            "Industrial Dynamo (T2)",
            "aetherwork",
            "DY2",
            [0.44, 0.66, 0.82, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_REFRACTORY_BRICK => (
            "Refractory Brick",
            "aetherwork",
            "RFB",
            [0.34, 0.30, 0.32, 1.0],
            "SMELTING",
        ),
        crate::BLOCK_CRUCIBLE_CORE => (
            "Crucible Core",
            "aetherwork",
            "CRC",
            [0.88, 0.44, 0.18, 1.0],
            "SMELTING",
        ),
        crate::BLOCK_CRUCIBLE_SPOUT => (
            "Crucible Pour Spout",
            "aetherwork",
            "CSP",
            [0.76, 0.56, 0.28, 1.0],
            "SMELTING",
        ),
        crate::BLOCK_CASTING_TABLE => (
            "Casting Table",
            "aetherwork",
            "CTB",
            [0.48, 0.46, 0.44, 1.0],
            "SMELTING",
        ),
        crate::BLOCK_CASTING_BASIN => (
            "Casting Basin",
            "aetherwork",
            "CBN",
            [0.36, 0.36, 0.40, 1.0],
            "SMELTING",
        ),
        crate::BLOCK_FORGE_ANVIL => (
            "Tinker's Assembly Bench",
            "aetherwork",
            "ANV",
            [0.42, 0.44, 0.50, 1.0],
            "TOOLS",
        ),
        crate::BLOCK_CRUDE_OIL
        | crate::BLOCK_CRUDE_OIL_FLOW_BASE..=crate::BLOCK_CRUDE_OIL_FLOW_MAX => (
            "Crude Oil",
            "aetherwork",
            "OIL",
            [0.12, 0.10, 0.16, 1.0],
            "FLUID",
        ),
        crate::BLOCK_TAR_SHALE => (
            "Oil-Bearing Tar Shale",
            "aetherwork",
            "TSH",
            [0.22, 0.22, 0.26, 1.0],
            "ORE T2",
        ),
        crate::BLOCK_DISTILLATION_STILL => (
            "Distillation Still",
            "aetherwork",
            "DST",
            [0.72, 0.54, 0.30, 1.0],
            "REFINING",
        ),
        crate::BLOCK_CRUSHING_MILL => (
            "Crushing Mill",
            "aetherwork",
            "CRU",
            [0.64, 0.68, 0.74, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_MECHANICAL_BELT => (
            "Conveyor Strap",
            "aetherwork",
            "STP",
            [0.24, 0.26, 0.30, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_CONVEYOR_LIFT => (
            "Conveyor Lift",
            "aetherwork",
            "LFT",
            [0.28, 0.34, 0.42, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_CHUTE => (
            "Drop Hopper",
            "aetherwork",
            "HOP",
            [0.52, 0.56, 0.62, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_FUNNEL => (
            "Feed Nozzle",
            "aetherwork",
            "NOZ",
            [0.82, 0.66, 0.32, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_MECHANICAL_PRESS => (
            "Forge Stamping Ram",
            "aetherwork",
            "RAM",
            [0.62, 0.66, 0.72, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_MECHANICAL_SAW => (
            "Rotary Timber Mill",
            "aetherwork",
            "RTM",
            [0.76, 0.78, 0.82, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_ENCASED_FAN => (
            "Bellows Blower",
            "aetherwork",
            "BLW",
            [0.66, 0.82, 0.88, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_MECHANICAL_MIXER => (
            "Mechanical Mixer",
            "aetherwork",
            "MXR",
            [0.70, 0.58, 0.34, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_FOOD_OVEN => (
            "Hearth Tunnel Oven",
            "aetherwork",
            "OVN",
            [0.78, 0.40, 0.24, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_COPPER => (
            "Copper Fluid Pipe",
            "aetherwork",
            "CPP",
            [0.84, 0.50, 0.28, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_IRON => (
            "Iron Pressure Pipe",
            "aetherwork",
            "IPP",
            [0.68, 0.74, 0.82, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_BRASS => (
            "Brass High-Pressure Pipe",
            "aetherwork",
            "BPP",
            [0.88, 0.72, 0.30, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_MECHANICAL_PUMP => (
            "Mechanical Water Pump",
            "aetherwork",
            "PMP",
            [0.36, 0.72, 0.90, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_BOILER_CASING => (
            "Boiler Firebox Casing",
            "aetherwork",
            "BCS",
            [0.46, 0.48, 0.54, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_MULTIBLOCK_BOILER => (
            "Industrial Boiler Controller",
            "aetherwork",
            "IBL",
            [0.92, 0.42, 0.22, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PRESSURE_TANK => (
            "Steam Pressure Tank",
            "aetherwork",
            "PTK",
            [0.78, 0.82, 0.88, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_STEAM_TURBINE => (
            "Steam Turbine (T1)",
            "aetherwork",
            "ST1",
            [0.86, 0.74, 0.42, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_STEAM_TURBINE_T2 => (
            "High-Pressure Turbine (T2)",
            "aetherwork",
            "ST2",
            [0.56, 0.68, 0.80, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_EXHAUST_TANK => (
            "Exhaust Capture Tank",
            "aetherwork",
            "EXT",
            [0.40, 0.44, 0.48, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_CO2_FILTER => (
            "CO2 Exhaust Filter",
            "aetherwork",
            "CO2",
            [0.34, 0.78, 0.56, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_VALVE => (
            "Pipe Shutoff Valve",
            "aetherwork",
            "VLV",
            [0.84, 0.28, 0.24, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_FLOW_METER => (
            "Flow Check Valve",
            "aetherwork",
            "FLW",
            [0.34, 0.76, 0.90, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_REGULATOR => (
            "Pressure Regulator",
            "aetherwork",
            "REG",
            [0.92, 0.68, 0.28, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_PIPE_GOVERNOR => (
            "Flow Governor",
            "aetherwork",
            "GOV",
            [0.68, 0.50, 0.88, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_WINDMILL_SAIL => (
            "Canvas Vane",
            "aetherwork",
            "VAN",
            [0.94, 0.90, 0.76, 1.0],
            "KINETIC",
        ),
        crate::BLOCK_FORCE_FIELD_EMITTER => (
            "Aegis Field Pylon",
            "aetherwork",
            "AEG",
            [0.34, 0.88, 0.98, 1.0],
            "AETHERTECH",
        ),
        crate::BLOCK_LIGHTNING_ROD => (
            "Storm Lightning Rod",
            "aetherwork",
            "ROD",
            [0.88, 0.72, 0.34, 1.0],
            "AETHERTECH",
        ),
        _ => (
            "Unknown Block",
            "aetherwork",
            "BLK",
            [0.62, 0.64, 0.68, 1.0],
            "BLOCK",
        ),
    }
}

/// Canonical list of all built-in item IDs registered in `engine_core`.
pub const BUILTIN_ITEM_IDS: &[&str] = &[
    "aetherwork:workbench",
    "aetherwork:portable_workbench",
    "aetherwork:millstone",
    "aetherwork:portable_millstone",
    "aetherwork:loom",
    "aetherwork:portable_loom",
    "aetherwork:mixer_vat",
    "aetherwork:portable_mixer_vat",
    "aetherwork:arc_furnace",
    "aetherwork:portable_furnace",
    "aetherwork:timber_log",
    "aetherwork:redwood_log",
    "aetherwork:timber_plank",
    "aetherwork:bamboo_culm",
    "aetherwork:storm_slate",
    "aetherwork:volcanic_basalt",
    "aetherwork:river_gravel",
    "aetherwork:desert_sand",
    "aetherwork:red_sand",
    "aetherwork:rich_loam",
    "aetherwork:meadow_turf",
    "aetherwork:tropical_turf",
    "aetherwork:permafrost_turf",
    "aetherwork:lavender_turf",
    "aetherwork:peat_mud",
    "aetherwork:cavern_moss",
    "aetherwork:leaf_foliage",
    "aetherwork:cherry_blossom_leaves",
    "aetherwork:pine_needles",
    "aetherwork:maple_leaves",
    "aetherwork:timber_sapling",
    "aetherwork:cherry_sapling",
    "aetherwork:pine_sapling",
    "aetherwork:maple_sapling",
    "aetherwork:redwood_sapling",
    "aetherwork:aetherbloom",
    "aetherwork:sunblossom",
    "aetherwork:meadow_grass",
    "aetherwork:forest_fern",
    "aetherwork:crimson_rose",
    "aetherwork:lavender_sprig",
    "aetherwork:meadow_shrub",
    "aetherwork:desert_sage",
    "aetherwork:prickly_pear",
    "aetherwork:lumina_mushroom",
    "aetherwork:crimson_toadstool",
    "aetherwork:flame_hibiscus",
    "aetherwork:dripstone",
    "aetherwork:dripstone_spire",
    "aetherwork:magma_crust",
    "aetherwork:mycelium_turf",
    "aetherwork:glow_vine",
    "aetherwork:sky_blossom_vine",
    "aetherwork:drift_root",
    "aetherwork:kelp_frond",
    "aetherwork:seagrass_tuft",
    "aetherwork:prism_coral",
    "aetherwork:abyssal_anemone",
    "aetherwork:lotus_pad",
    "aetherwork:thermal_vent",
    "aetherwork:mantletite",
    "aetherwork:amber_resin",
    "aetherwork:salt_crystal",
    "aetherwork:obsidian_glass",
    "aetherwork:glow_lichen",
    "aetherwork:carved_sandstone",
    "aetherwork:sulfur_crust",
    "aetherwork:storm_reed_shoot",
    "aetherwork:frost_berry_shoot",
    "aetherwork:cactus_segment",
    "aetherwork:snow_clump",
    "aetherwork:ice",
    "aetherwork:water_source",
    "aetherwork:brass_casing",
    "aetherwork:copper_coil_block",
    "aetherwork:aether_glass",
    "aetherwork:aether_crystal",
    "aetherwork:aether_crystal_spire",
    "aetherwork:aether_crystal_cluster",
    "aetherwork:solar_aether_crystal",
    "aetherwork:void_aether_crystal",
    "aetherwork:ferrocrete",
    "aetherwork:precursor_alloy",
    "aetherwork:arcology_glass",
    "aetherwork:surge_conduit",
    "aetherwork:precursor_paving",
    "aetherwork:healing_crystal",
    "aetherwork:wood_chest",
    "aetherwork:copper_chest",
    "aetherwork:iron_chest",
    "aetherwork:brass_chest",
    "aetherwork:aetherium_chest",
    "aetherwork:copper_chest_upgrade",
    "aetherwork:iron_chest_upgrade",
    "aetherwork:brass_chest_upgrade",
    "aetherwork:aetherium_chest_upgrade",
    "aetherwork:aether_torch",
    "aetherwork:brass_lantern",
    "aetherwork:aether_coal",
    "aetherwork:raw_copper",
    "aetherwork:copper_ingot",
    "aetherwork:raw_zinc",
    "aetherwork:zinc_ingot",
    "aetherwork:brass_ingot",
    "aetherwork:brass_gear",
    "aetherwork:raw_iron",
    "aetherwork:iron_ingot",
    "aetherwork:raw_gold",
    "aetherwork:gold_ingot",
    "aetherwork:aetherium_shard",
    "aetherwork:aetherium_ingot",
    "aetherwork:sun_wheat_seeds",
    "aetherwork:sun_wheat_sheaf",
    "aetherwork:golden_flour",
    "aetherwork:storm_reed_fiber",
    "aetherwork:insulated_aether_mesh",
    "aetherwork:frost_berry",
    "aetherwork:hearty_kin_treat",
    "aetherwork:vitality_salve",
    "aetherwork:aether_elixir",
    "aetherwork:aether_orb",
    "aetherwork:biome_dictionary",
    "aetherwork:kin_essence",
    "aetherwork:storm_capacitor_core",
    "aetherwork:frost_capacitor",
    "aetherwork:solar_prism",
    "aetherwork:slate_pickaxe",
    "aetherwork:copper_pickaxe",
    "aetherwork:iron_pickaxe",
    "aetherwork:aetherium_pickaxe",
    "aetherwork:slate_axe",
    "aetherwork:copper_axe",
    "aetherwork:iron_axe",
    "aetherwork:aetherium_axe",
    "aetherwork:slate_spear",
    "aetherwork:copper_spear",
    "aetherwork:brass_halberd",
    "aetherwork:iron_broadsword",
    "aetherwork:aether_blade",
    "aetherwork:copper_buckler",
    "aetherwork:iron_buckler",
    "aetherwork:aegis_ward_charm",
    "aetherwork:shaft",
    "aetherwork:cogwheel",
    "aetherwork:large_cogwheel",
    "aetherwork:gearbox",
    "aetherwork:clutch",
    "aetherwork:gearshift",
    "aetherwork:windmill_bearing",
    "aetherwork:water_wheel",
    "aetherwork:steam_boiler",
    "aetherwork:copper_dynamo",
    "aetherwork:kinetic_dynamo_t2",
    "aetherwork:refractory_brick",
    "aetherwork:crucible_core",
    "aetherwork:crucible_spout",
    "aetherwork:casting_table",
    "aetherwork:casting_basin",
    "aetherwork:forge_anvil",
    "aetherwork:pattern_blank",
    "aetherwork:pattern_pick_head",
    "aetherwork:pattern_axe_head",
    "aetherwork:pattern_blade",
    "aetherwork:pattern_handle",
    "aetherwork:pattern_collar",
    "aetherwork:part_handle_timber",
    "aetherwork:part_handle_slate",
    "aetherwork:forged_pickaxe@bronze.timber.copper.none",
    "aetherwork:forged_pickaxe@steel.bronze.brass.none",
    "aetherwork:forged_blade@electrum.steel.brass.none",
    "aetherwork:crushing_mill",
    "aetherwork:crude_oil_canister",
    "aetherwork:tar_shale",
    "aetherwork:distillation_still",
    "aetherwork:refined_fuel_canister",
    "aetherwork:lava_canister",
    "aetherwork:bitumen_pitch",
    "aetherwork:naphtha_solvent",
    "aetherwork:tin_ingot",
    "aetherwork:raw_tin",
    "aetherwork:raw_silver",
    "aetherwork:raw_lead",
    "aetherwork:raw_aluminum",
    "aetherwork:silver_ingot",
    "aetherwork:bronze_ingot",
    "aetherwork:steel_ingot",
    "aetherwork:lead_ingot",
    "aetherwork:aluminum_ingot",
    "aetherwork:electrum_ingot",
    "aetherwork:copper_dust",
    "aetherwork:zinc_dust",
    "aetherwork:iron_dust",
    "aetherwork:gold_dust",
    "aetherwork:tin_dust",
    "aetherwork:silver_dust",
    "aetherwork:lead_dust",
    "aetherwork:aluminum_dust",
    "aetherwork:coal_dust",
    "aetherwork:mechanical_belt",
    "aetherwork:conveyor_lift",
    "aetherwork:chute",
    "aetherwork:funnel",
    "aetherwork:mechanical_press",
    "aetherwork:mechanical_saw",
    "aetherwork:encased_fan",
    "aetherwork:mechanical_mixer",
    "aetherwork:food_oven",
    "aetherwork:copper_pipe",
    "aetherwork:iron_pipe",
    "aetherwork:brass_pipe",
    "aetherwork:mechanical_pump",
    "aetherwork:boiler_casing",
    "aetherwork:multiblock_boiler",
    "aetherwork:pressure_tank",
    "aetherwork:steam_turbine",
    "aetherwork:steam_turbine_t2",
    "aetherwork:exhaust_tank",
    "aetherwork:co2_filter",
    "aetherwork:pipe_valve",
    "aetherwork:pipe_flow_meter",
    "aetherwork:pipe_regulator",
    "aetherwork:pipe_governor",
    "aetherwork:liquid_fuel_canister",
    "aetherwork:windmill_sail",
    "aetherwork:force_field_emitter",
    "aetherwork:lightning_rod",
    "aetherwork:wrench",
    "aetherwork:copper_sheet",
    "aetherwork:iron_sheet",
    "aetherwork:gold_sheet",
    "aetherwork:brass_sheet",
    "aetherwork:wheat_flour",
    "aetherwork:dough",
    "aetherwork:bread",
    "aetherwork:raw_berry_tart",
    "aetherwork:frost_berry_tart",
    "aetherwork:roasted_frost_berry",
    "aetherwork:charred_food",
];

/// Shared item/block category used by both the Creative Menu and Item Codex (JEI).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ItemCategory {
    #[default]
    All,
    Blocks,
    Kinetic,
    Tools,
    Materials,
    Food,
}

impl ItemCategory {
    pub const ALL_CATEGORIES: [Self; 6] = [
        Self::All,
        Self::Blocks,
        Self::Kinetic,
        Self::Tools,
        Self::Materials,
        Self::Food,
    ];

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Blocks => "Blocks",
            Self::Kinetic => "Kinetic",
            Self::Tools => "Tools",
            Self::Materials => "Materials",
            Self::Food => "Food",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::All => "All Items",
            Self::Blocks => "Blocks & Nature",
            Self::Kinetic => "Kinetic & Tech",
            Self::Tools => "Tools & Gear",
            Self::Materials => "Materials & Ores",
            Self::Food => "Food & Farming",
        }
    }
}

static HAS_CUSTOM_STACK_SIZES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static CUSTOM_STACK_SIZES: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<String, u32>>,
> = std::sync::OnceLock::new();

/// Registers a per-item stack size override from a content pack (clamped to `1..=MAX_STACK_SIZE`).
pub fn register_item_stack_size(item_id: &str, stack_size: u32) {
    let clamped = stack_size.clamp(1, MAX_STACK_SIZE);
    let map =
        CUSTOM_STACK_SIZES.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(item_id.to_string(), clamped);
        HAS_CUSTOM_STACK_SIZES.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Returns the maximum stack size allowed for `item_id` (`1` for unstackables, pack override if
/// registered, otherwise `MAX_STACK_SIZE`).
#[inline]
pub fn max_stack_size_for_item(item_id: &str) -> u32 {
    if is_unstackable_item(item_id) {
        return 1;
    }
    if HAS_CUSTOM_STACK_SIZES.load(std::sync::atomic::Ordering::Acquire) {
        if let Some(map) = CUSTOM_STACK_SIZES.get() {
            if let Ok(guard) = map.read() {
                if let Some(&sz) = guard.get(item_id) {
                    return sz;
                }
            }
        }
    }
    MAX_STACK_SIZE
}

/// Returns `true` for tools, weapons, and modular forged equipment that must occupy 1 slot each.
#[inline]
pub fn is_unstackable_item(item_id: &str) -> bool {
    crate::tools::parse_modular_tool(item_id).is_some()
        || crate::tools::legacy_tool_max_durability(crate::tools::base_item_id(item_id)).is_some()
}

/// Classifies any `item_id` (built-in or pack-defined) into an [`ItemCategory`].
pub fn item_category(item_id: &str) -> ItemCategory {
    if crate::tools::parse_modular_tool(item_id).is_some() {
        return ItemCategory::Tools;
    }
    if crate::tools::parse_tool_part(item_id).is_some() {
        return ItemCategory::Materials;
    }
    let item_id = crate::tools::base_item_id(item_id);
    if matches!(
        item_id,
        "aetherwork:wrench"
            | "aetherwork:distillation_still"
            | "aetherwork:shaft"
            | "aetherwork:cogwheel"
            | "aetherwork:large_cogwheel"
            | "aetherwork:gearbox"
            | "aetherwork:clutch"
            | "aetherwork:gearshift"
            | "aetherwork:windmill_bearing"
            | "aetherwork:windmill_sail"
            | "aetherwork:water_wheel"
            | "aetherwork:steam_boiler"
            | "aetherwork:copper_dynamo"
            | "aetherwork:kinetic_dynamo_t2"
            | "aetherwork:refractory_brick"
            | "aetherwork:crucible_core"
            | "aetherwork:crucible_spout"
            | "aetherwork:casting_table"
            | "aetherwork:casting_basin"
            | "aetherwork:crushing_mill"
            | "aetherwork:mechanical_belt"
            | "aetherwork:conveyor_lift"
            | "aetherwork:chute"
            | "aetherwork:funnel"
            | "aetherwork:mechanical_press"
            | "aetherwork:mechanical_saw"
            | "aetherwork:encased_fan"
            | "aetherwork:mechanical_mixer"
            | "aetherwork:food_oven"
            | "aetherwork:copper_pipe"
            | "aetherwork:iron_pipe"
            | "aetherwork:brass_pipe"
            | "aetherwork:mechanical_pump"
            | "aetherwork:boiler_casing"
            | "aetherwork:multiblock_boiler"
            | "aetherwork:pressure_tank"
            | "aetherwork:steam_turbine"
            | "aetherwork:steam_turbine_t2"
            | "aetherwork:exhaust_tank"
            | "aetherwork:co2_filter"
            | "aetherwork:pipe_valve"
            | "aetherwork:pipe_flow_meter"
            | "aetherwork:pipe_regulator"
            | "aetherwork:pipe_governor"
            | "aetherwork:liquid_fuel_canister"
            | "aetherwork:force_field_emitter"
            | "aetherwork:lightning_rod"
            | "aetherwork:copper_coil_block"
            | "aetherwork:brass_casing"
            | "aetherwork:storm_capacitor_core"
            | "aetherwork:frost_capacitor"
            | "aetherwork:solar_prism"
            | "aetherwork:healing_crystal"
    ) {
        return ItemCategory::Kinetic;
    }

    if item_id.ends_with("_pickaxe")
        || item_id.ends_with("_axe")
        || item_id.ends_with("_spear")
        || item_id.ends_with("_halberd")
        || item_id.ends_with("_sword")
        || item_id.ends_with("_broadsword")
        || item_id.ends_with("_blade")
        || item_id.ends_with("_buckler")
        || item_id.ends_with("_shield")
        || item_id.ends_with("_chest_upgrade")
        || item_id.starts_with("aetherwork:portable_")
        || item_id.starts_with("aetherwork:pattern_")
        || matches!(
            item_id,
            "aetherwork:biome_dictionary"
                | "aetherwork:aether_orb"
                | "aetherwork:aegis_ward_charm"
                | "aetherwork:forge_anvil"
        )
    {
        return ItemCategory::Tools;
    }

    if matches!(
        item_id,
        "aetherwork:bread"
            | "aetherwork:dough"
            | "aetherwork:raw_berry_tart"
            | "aetherwork:frost_berry_tart"
            | "aetherwork:roasted_frost_berry"
            | "aetherwork:charred_food"
            | "aetherwork:golden_flour"
            | "aetherwork:wheat_flour"
            | "aetherwork:sun_wheat_sheaf"
            | "aetherwork:sun_wheat_seeds"
            | "aetherwork:frost_berry"
            | "aetherwork:kelp_frond"
            | "aetherwork:hearty_kin_treat"
            | "aetherwork:vitality_salve"
            | "aetherwork:aether_elixir"
    ) {
        return ItemCategory::Food;
    }

    if item_id.starts_with("aetherwork:raw_")
        || item_id.ends_with("_ingot")
        || item_id.ends_with("_sheet")
        || item_id.ends_with("_dust")
        || matches!(
            item_id,
            "aetherwork:brass_gear"
                | "aetherwork:aether_coal"
                | "aetherwork:aetherium_shard"
                | "aetherwork:aether_crystal"
                | "aetherwork:aether_crystal_spire"
                | "aetherwork:aether_crystal_cluster"
                | "aetherwork:solar_aether_crystal"
                | "aetherwork:void_aether_crystal"
                | "aetherwork:precursor_alloy"
                | "aetherwork:surge_conduit"
                | "aetherwork:kin_essence"
                | "aetherwork:storm_reed_fiber"
                | "aetherwork:insulated_aether_mesh"
                | "aetherwork:water_source"
                | "aetherwork:crude_oil_canister"
                | "aetherwork:tar_shale"
                | "aetherwork:refined_fuel_canister"
                | "aetherwork:lava_canister"
                | "aetherwork:bitumen_pitch"
                | "aetherwork:naphtha_solvent"
        )
    {
        return ItemCategory::Materials;
    }

    ItemCategory::Blocks
}

/// Default stack size granted when clicking an item in the Creative Menu.
pub fn creative_grant_count(item_id: &str) -> u32 {
    match item_category(item_id) {
        ItemCategory::Tools => {
            if item_id == "aetherwork:aether_orb" {
                16
            } else {
                1
            }
        }
        ItemCategory::Food => 16,
        ItemCategory::Materials => 32,
        ItemCategory::Kinetic => match item_id {
            "aetherwork:wrench"
            | "aetherwork:force_field_emitter"
            | "aetherwork:healing_crystal" => 1,
            "aetherwork:shaft"
            | "aetherwork:cogwheel"
            | "aetherwork:windmill_sail"
            | "aetherwork:copper_coil_block" => 16,
            "aetherwork:brass_casing" => 64,
            _ => 4,
        },
        ItemCategory::Blocks | ItemCategory::All => {
            if item_id.ends_with("_chest")
                || matches!(
                    item_id,
                    "aetherwork:workbench"
                        | "aetherwork:millstone"
                        | "aetherwork:loom"
                        | "aetherwork:mixer_vat"
                        | "aetherwork:arc_furnace"
                )
            {
                1
            } else {
                64
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_inventory_has_36_slots_and_backpack_items() {
        let inv = PlayerInventory::starter_kit();
        assert_eq!(inv.slots.len(), INVENTORY_SLOTS);
        assert_eq!(INVENTORY_SLOTS, 36);
        assert!(inv.slots[0].is_some());
        assert!(inv.slots[9].is_some());
        assert!(inv.count_item("aetherwork:copper_ingot") >= 8);
    }

    #[test]
    fn swap_merge_and_move_one_work_cleanly() {
        let mut inv = PlayerInventory::new_empty();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:brass_casing".into(),
            count: 10,
        });
        inv.slots[9] = Some(ItemStack {
            item_id: "aetherwork:brass_casing".into(),
            count: 5,
        });
        inv.slots[10] = Some(ItemStack {
            item_id: "aetherwork:frost_berry".into(),
            count: 4,
        });

        // Merge same items
        assert!(inv.swap_or_merge_slots(9, 0));
        assert!(inv.slots[9].is_none());
        assert_eq!(inv.slots[0].as_ref().unwrap().count, 15);

        // Move one to empty slot
        assert!(inv.move_one_between_slots(0, 9));
        assert_eq!(inv.slots[0].as_ref().unwrap().count, 14);
        assert_eq!(inv.slots[9].as_ref().unwrap().count, 1);

        // Swap distinct items
        assert!(inv.swap_or_merge_slots(0, 10));
        assert_eq!(
            inv.slots[0].as_ref().unwrap().item_id,
            "aetherwork:frost_berry"
        );
        assert_eq!(
            inv.slots[10].as_ref().unwrap().item_id,
            "aetherwork:brass_casing"
        );
    }

    #[test]
    fn tool_tiers_weapons_shields_and_ore_meta_work() {
        let starter = PlayerInventory::starter_kit();
        assert!(starter.count_item("aetherwork:slate_pickaxe") >= 1);
        assert!(starter.count_item("aetherwork:slate_axe") >= 1);

        assert_eq!(
            item_tool_info("aetherwork:slate_pickaxe"),
            Some((ToolKind::Pickaxe, 1))
        );
        assert_eq!(
            item_tool_info("aetherwork:copper_pickaxe"),
            Some((ToolKind::Pickaxe, 2))
        );
        assert_eq!(
            item_tool_info("aetherwork:iron_pickaxe"),
            Some((ToolKind::Pickaxe, 3))
        );
        assert_eq!(
            item_tool_info("aetherwork:aetherium_pickaxe"),
            Some((ToolKind::Pickaxe, 4))
        );
        assert_eq!(
            item_tool_info("aetherwork:iron_axe"),
            Some((ToolKind::Axe, 3))
        );

        assert_eq!(block_required_pickaxe_tier(crate::BLOCK_STORM_SLATE), 0);
        assert_eq!(block_required_pickaxe_tier(crate::BLOCK_COPPER_ORE), 1);
        assert_eq!(block_required_pickaxe_tier(crate::BLOCK_IRON_ORE), 2);
        assert_eq!(block_required_pickaxe_tier(crate::BLOCK_AETHERIUM_ORE), 3);

        assert!(
            item_weapon_damage("aetherwork:aether_blade")
                > item_weapon_damage("aetherwork:iron_broadsword")
        );
        assert!(
            item_weapon_damage("aetherwork:iron_broadsword")
                > item_weapon_damage("aetherwork:brass_halberd")
        );
        assert!(
            item_weapon_damage("aetherwork:brass_halberd")
                > item_weapon_damage("aetherwork:copper_spear")
        );
        assert!(
            item_weapon_damage("aetherwork:copper_spear")
                > item_weapon_damage("aetherwork:slate_spear")
        );

        let mut shield_inv = PlayerInventory::new_empty();
        shield_inv.add_item("aetherwork:iron_buckler", 1);
        assert!((inventory_damage_reduction(&shield_inv) - 0.25).abs() < 1e-4);
        assert!(item_handheld_light("aetherwork:aetherium_pickaxe").is_some());

        for bid in crate::BLOCK_COPPER_ORE..=crate::BLOCK_SULFUR_CRUST {
            let (name, _, _, _, _) = block_display_meta(bid);
            assert_ne!(
                name, "Unknown Block",
                "missing block_display_meta for {bid}"
            );
        }
        assert_eq!(block_id_for_item("aetherwork:ice"), Some(crate::BLOCK_ICE));
        assert_eq!(item_id_for_block(crate::BLOCK_ICE), Some("aetherwork:ice"));
        assert_eq!(
            block_id_for_item("aetherwork:timber_sapling"),
            Some(crate::BLOCK_TIMBER_SAPLING)
        );
        assert_eq!(
            block_id_for_item("aetherwork:aetherbloom"),
            Some(crate::BLOCK_WILDFLOWER_AETHER)
        );
        assert_eq!(
            block_id_for_item("aetherwork:sunblossom"),
            Some(crate::BLOCK_WILDFLOWER_SUN)
        );
        // Mining time depends on block hardness and held tool tier
        let slate_hand = block_break_duration_secs(crate::BLOCK_STORM_SLATE, None, 1.0);
        let slate_pick = block_break_duration_secs(
            crate::BLOCK_STORM_SLATE,
            Some("aetherwork:iron_pickaxe"),
            1.0,
        );
        let flower_hand = block_break_duration_secs(crate::BLOCK_WILDFLOWER_SUN, None, 1.0);
        assert!(flower_hand < 0.30);
        assert!(slate_pick < slate_hand * 0.30);
        assert!(
            block_break_duration_secs(crate::BLOCK_TIMBER_LOG, Some("aetherwork:copper_axe"), 1.0)
                < block_break_duration_secs(crate::BLOCK_TIMBER_LOG, None, 1.0) * 0.40
        );
        assert_eq!(
            block_id_for_item("aetherwork:workbench"),
            Some(crate::BLOCK_WORKBENCH)
        );
        assert_eq!(
            item_id_for_block(crate::BLOCK_WORKBENCH),
            Some("aetherwork:workbench")
        );
        assert_eq!(block_id_for_item("aetherwork:portable_workbench"), None);
        assert_eq!(
            block_id_for_item("aetherwork:millstone"),
            Some(crate::BLOCK_MILLSTONE)
        );
        assert_eq!(
            item_id_for_block(crate::BLOCK_MILLSTONE),
            Some("aetherwork:millstone")
        );
        assert_eq!(block_id_for_item("aetherwork:portable_millstone"), None);
        assert_eq!(
            block_id_for_item("aetherwork:loom"),
            Some(crate::BLOCK_LOOM)
        );
        assert_eq!(
            item_id_for_block(crate::BLOCK_LOOM),
            Some("aetherwork:loom")
        );
        assert_eq!(block_id_for_item("aetherwork:portable_loom"), None);
        assert_eq!(
            block_id_for_item("aetherwork:mixer_vat"),
            Some(crate::BLOCK_MIXER_VAT)
        );
        assert_eq!(
            item_id_for_block(crate::BLOCK_MIXER_VAT),
            Some("aetherwork:mixer_vat")
        );
        assert_eq!(block_id_for_item("aetherwork:portable_mixer_vat"), None);
        assert_eq!(
            block_id_for_item("aetherwork:arc_furnace"),
            Some(crate::BLOCK_FURNACE)
        );
        assert_eq!(
            item_id_for_block(crate::BLOCK_FURNACE),
            Some("aetherwork:arc_furnace")
        );
        assert_eq!(block_id_for_item("aetherwork:portable_furnace"), None);
        assert_eq!(
            block_id_for_item("aetherwork:mantletite"),
            Some(crate::BLOCK_MANTLETITE)
        );
        assert_eq!(
            item_id_for_block(crate::BLOCK_MANTLETITE),
            Some("aetherwork:mantletite")
        );
        assert_eq!(block_display_meta(crate::BLOCK_MANTLETITE).0, "Mantletite");
        assert!(block_break_duration_secs(
            crate::BLOCK_MANTLETITE,
            Some("aetherwork:aetherium_pickaxe"),
            1.0
        )
        .is_infinite());
        for (item_id, bid, label) in [
            (
                "aetherwork:ferrocrete",
                crate::BLOCK_FERROCRETE,
                "Weathered Ferrocrete",
            ),
            (
                "aetherwork:precursor_alloy",
                crate::BLOCK_PRECURSOR_ALLOY,
                "Precursor Alloy Girder",
            ),
            (
                "aetherwork:arcology_glass",
                crate::BLOCK_ARCOLOGY_GLASS,
                "Arcology Curtain Glass",
            ),
            (
                "aetherwork:surge_conduit",
                crate::BLOCK_SURGE_CONDUIT,
                "Surge-Fused Conduit",
            ),
            (
                "aetherwork:precursor_paving",
                crate::BLOCK_PRECURSOR_PAVING,
                "Cracked Plaza Paving",
            ),
        ] {
            assert_eq!(block_id_for_item(item_id), Some(bid));
            assert_eq!(item_id_for_block(bid), Some(item_id));
            assert_eq!(block_display_meta(bid).0, label);
            assert!(BUILTIN_ITEM_IDS.contains(&item_id));
        }
    }

    #[test]
    fn craft_grid_slots_and_return_to_inventory_work() {
        let mut inv = PlayerInventory::new_empty();
        assert!(!PlayerInventory::is_craft_grid_slot(35));
        for idx in CRAFT_GRID_SLOT_BASE..TOTAL_INVENTORY_SLOTS {
            assert!(PlayerInventory::is_craft_grid_slot(idx));
        }
        // Top-left 2x2 hand grid: 36, 37, 39, 40
        assert!(PlayerInventory::is_hand_grid_slot(36));
        assert!(PlayerInventory::is_hand_grid_slot(37));
        assert!(!PlayerInventory::is_hand_grid_slot(38));
        assert!(PlayerInventory::is_hand_grid_slot(39));
        assert!(PlayerInventory::is_hand_grid_slot(40));
        assert!(!PlayerInventory::is_hand_grid_slot(41));
        assert!(!PlayerInventory::is_hand_grid_slot(42));
        assert!(!PlayerInventory::is_hand_grid_slot(43));
        assert!(!PlayerInventory::is_hand_grid_slot(44));

        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:timber_plank".into(),
            count: 5,
        });
        assert!(inv.move_one_between_slots(0, 36));
        assert!(inv.move_one_between_slots(0, 37));
        assert!(inv.swap_or_merge_slots(0, 40));
        assert!(inv.slots[0].is_none());
        assert_eq!(inv.slot_ref(36).unwrap().count, 1);
        assert_eq!(inv.slot_ref(37).unwrap().count, 1);
        assert_eq!(inv.slot_ref(40).unwrap().count, 3);

        assert!(inv.return_craft_grid_to_inventory());
        assert!(inv.craft_grid.iter().all(|s| s.is_none()));
        assert_eq!(inv.count_item("aetherwork:timber_plank"), 5);
    }
}
