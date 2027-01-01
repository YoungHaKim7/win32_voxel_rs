//! Modular clockwork tool forging ("Clockwork Forgecraft") for Aetherwork.
//!
//! Original to Aetherwork's clockwork-solarpunk progression:
//! - Early Timber & Slate tools are brittle and shatter when worn out.
//! - Cast alloy and metal tools (`Bronze`, `Brass`, `Iron`, `Electrum`, `Steel`, `Aetherium`, etc.)
//!   are assembled from reusable **Brass Pattern** casts on a **Tinker's Assembly Bench**
//!   ([`ForgeAnvil`]), keep a broken shell at `0` durability, and can be **repaired** with matching
//!   ingots or fitted with non-placeable **Catalyst Augments**.
//! - Encodes tool parts, modular tools, and durability right inside `ItemStack::item_id` so every
//!   existing chest, belt, drop, save file, and network packet stays 100% compatible without
//!   changing `ItemStack`'s struct layout.

use crate::foundry::MoltenMetal;
use crate::BlockPos;
use serde::{Deserialize, Serialize};

/// Material tier and trait profile for modular forged tools and cast parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToolMaterial {
    Timber,
    Slate,
    Copper,
    Tin,
    Zinc,
    Bronze,
    Brass,
    Iron,
    Silver,
    Lead,
    Aluminum,
    Gold,
    Electrum,
    Steel,
    Aetherium,
}

impl ToolMaterial {
    pub const ALL: &'static [Self] = &[
        Self::Timber,
        Self::Slate,
        Self::Copper,
        Self::Tin,
        Self::Zinc,
        Self::Bronze,
        Self::Brass,
        Self::Iron,
        Self::Silver,
        Self::Lead,
        Self::Aluminum,
        Self::Gold,
        Self::Electrum,
        Self::Steel,
        Self::Aetherium,
    ];

    /// Lowercase slug used inside encoded `item_id` strings.
    #[inline]
    pub const fn key(self) -> &'static str {
        crate::materials::material_def_for_tool(self).key
    }

    pub fn from_key(s: &str) -> Option<Self> {
        crate::materials::material_def_for_key(s).and_then(|def| def.tool_material)
    }

    /// Player-facing display label.
    #[inline]
    pub const fn label(self) -> &'static str {
        crate::materials::material_def_for_tool(self).label
    }

    /// Maps a castable [`MoltenMetal`] to its [`ToolMaterial`].
    /// `Carbon` and `AetherFlux` are non-structural and return `None`.
    #[inline]
    pub const fn from_molten(metal: MoltenMetal) -> Option<Self> {
        crate::materials::material_def_for_molten(metal).tool_material
    }

    /// Item ID consumed when repairing a tool whose head is made of this material.
    #[inline]
    pub const fn repair_ingot_id(self) -> &'static str {
        crate::materials::material_def_for_tool(self).repair_ingot_id
    }

    /// Timber and Slate tools shatter when depleted; all metals and alloys remain broken and repairable.
    #[inline]
    pub const fn is_repairable(self) -> bool {
        crate::materials::material_def_for_tool(self).is_repairable
    }

    #[inline]
    pub const fn color_rgb(self) -> [u8; 3] {
        crate::materials::material_def_for_tool(self).tool_color_rgb
    }

    #[inline]
    pub fn swatch_rgba(self) -> [f32; 4] {
        let [r, g, b] = self.color_rgb();
        [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0]
    }

    #[inline]
    pub const fn head_tier(self) -> u8 {
        crate::materials::material_def_for_tool(self).head_tier
    }

    #[inline]
    pub const fn base_durability(self) -> u32 {
        crate::materials::material_def_for_tool(self).base_durability
    }

    #[inline]
    pub const fn mining_speed(self) -> f32 {
        match self {
            Self::Timber => 2.0,
            Self::Slate => 2.6,
            Self::Tin => 3.4,
            Self::Zinc => 3.6,
            Self::Copper => 4.1,
            Self::Bronze => 4.8,
            Self::Brass => 5.4,
            Self::Aluminum => 6.2,
            Self::Gold => 6.8,
            Self::Silver => 5.2,
            Self::Lead => 4.2,
            Self::Iron => 5.8,
            Self::Electrum => 7.4,
            Self::Steel => 6.6,
            Self::Aetherium => 8.6,
        }
    }

    #[inline]
    pub const fn base_damage(self) -> u32 {
        match self {
            Self::Timber => 11,
            Self::Slate => 14,
            Self::Tin => 15,
            Self::Zinc => 16,
            Self::Copper => 18,
            Self::Bronze => 23,
            Self::Brass => 22,
            Self::Aluminum => 20,
            Self::Gold => 21,
            Self::Silver => 27,
            Self::Lead => 30,
            Self::Iron => 26,
            Self::Electrum => 32,
            Self::Steel => 37,
            Self::Aetherium => 47,
        }
    }

    #[inline]
    pub const fn handle_dur_mult(self) -> f32 {
        match self {
            Self::Timber => 0.85,
            Self::Slate => 0.90,
            Self::Tin => 1.00,
            Self::Zinc => 1.05,
            Self::Copper => 1.05,
            Self::Bronze => 1.20,
            Self::Brass => 1.12,
            Self::Aluminum => 1.00,
            Self::Gold => 0.85,
            Self::Silver => 1.05,
            Self::Lead => 1.15,
            Self::Iron => 1.15,
            Self::Electrum => 1.10,
            Self::Steel => 1.35,
            Self::Aetherium => 1.45,
        }
    }

    #[inline]
    pub const fn handle_speed_mult(self) -> f32 {
        match self {
            Self::Timber => 1.00,
            Self::Slate => 0.95,
            Self::Tin => 1.00,
            Self::Zinc => 1.00,
            Self::Copper => 1.05,
            Self::Bronze => 1.05,
            Self::Brass => 1.15,
            Self::Aluminum => 1.20,
            Self::Gold => 1.25,
            Self::Silver => 1.10,
            Self::Lead => 0.92,
            Self::Iron => 1.02,
            Self::Electrum => 1.22,
            Self::Steel => 1.08,
            Self::Aetherium => 1.20,
        }
    }

    #[inline]
    pub const fn collar_dur_bonus(self) -> u32 {
        match self {
            Self::Timber => 10,
            Self::Slate => 15,
            Self::Tin => 25,
            Self::Zinc => 30,
            Self::Copper => 35,
            Self::Bronze => 60,
            Self::Brass => 50,
            Self::Aluminum => 40,
            Self::Gold => 25,
            Self::Silver => 45,
            Self::Lead => 55,
            Self::Iron => 65,
            Self::Electrum => 60,
            Self::Steel => 110,
            Self::Aetherium => 160,
        }
    }

    #[inline]
    pub const fn trait_name(self) -> &'static str {
        match self {
            Self::Timber => "Lightwood",
            Self::Slate => "Fractured",
            Self::Tin => "Malleable",
            Self::Zinc => "Galvanized",
            Self::Copper => "Conductive",
            Self::Bronze => "Clockwork Hardy",
            Self::Brass => "Precision",
            Self::Aluminum => "Featherweight",
            Self::Gold => "Gilded",
            Self::Silver => "Lustrous",
            Self::Lead => "Heavyweight",
            Self::Iron => "Forged",
            Self::Electrum => "Arc-Charged",
            Self::Steel => "Tempered",
            Self::Aetherium => "Aether-Resonant",
        }
    }
}

/// Castable tool component slots forged with Brass Patterns on a Casting Table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToolPartKind {
    PickHead,
    AxeHead,
    Blade,
    Handle,
    Collar,
}

impl ToolPartKind {
    #[inline]
    pub const fn mb_cost(self) -> f32 {
        match self {
            Self::PickHead | Self::AxeHead | Self::Blade => 288.0,
            Self::Handle | Self::Collar => 144.0,
        }
    }

    #[inline]
    pub const fn pattern_item_id(self) -> &'static str {
        match self {
            Self::PickHead => "aetherwork:pattern_pick_head",
            Self::AxeHead => "aetherwork:pattern_axe_head",
            Self::Blade => "aetherwork:pattern_blade",
            Self::Handle => "aetherwork:pattern_handle",
            Self::Collar => "aetherwork:pattern_collar",
        }
    }

    pub fn from_pattern_item_id(item_id: &str) -> Option<Self> {
        match base_item_id(item_id) {
            "aetherwork:pattern_pick_head" => Some(Self::PickHead),
            "aetherwork:pattern_axe_head" => Some(Self::AxeHead),
            "aetherwork:pattern_blade" => Some(Self::Blade),
            "aetherwork:pattern_handle" => Some(Self::Handle),
            "aetherwork:pattern_collar" => Some(Self::Collar),
            _ => None,
        }
    }

    #[inline]
    pub const fn part_prefix(self) -> &'static str {
        match self {
            Self::PickHead => "part_pick_head_",
            Self::AxeHead => "part_axe_head_",
            Self::Blade => "part_blade_",
            Self::Handle => "part_handle_",
            Self::Collar => "part_collar_",
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PickHead => "Pickaxe Head",
            Self::AxeHead => "Hatchet Head",
            Self::Blade => "Forge Blade",
            Self::Handle => "Tool Handle",
            Self::Collar => "Riveted Collar",
        }
    }

    #[inline]
    pub const fn is_head(self) -> bool {
        matches!(self, Self::PickHead | Self::AxeHead | Self::Blade)
    }
}

/// Assembled modular tool archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ForgedToolKind {
    Pickaxe,
    Hatchet,
    Blade,
}

impl ForgedToolKind {
    #[inline]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Pickaxe => "forged_pickaxe",
            Self::Hatchet => "forged_hatchet",
            Self::Blade => "forged_blade",
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pickaxe => "Forged Pickaxe",
            Self::Hatchet => "Forged Hatchet",
            Self::Blade => "Forged Blade",
        }
    }

    #[inline]
    pub const fn from_head_part(part: ToolPartKind) -> Option<Self> {
        match part {
            ToolPartKind::PickHead => Some(Self::Pickaxe),
            ToolPartKind::AxeHead => Some(Self::Hatchet),
            ToolPartKind::Blade => Some(Self::Blade),
            ToolPartKind::Handle | ToolPartKind::Collar => None,
        }
    }
}

/// Non-placeable catalyst augment socketed onto a modular forged tool at a [`ForgeAnvil`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ToolAugment {
    #[default]
    None,
    AetherEdge,
    ClockworkDrive,
    TemperedBand,
    ThermalCore,
    ArcCoil,
}

impl ToolAugment {
    #[inline]
    pub const fn key(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::AetherEdge => "aether",
            Self::ClockworkDrive => "clockwork",
            Self::TemperedBand => "tempered",
            Self::ThermalCore => "thermal",
            Self::ArcCoil => "arccoil",
        }
    }

    pub fn from_key(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "aether" => Some(Self::AetherEdge),
            "clockwork" => Some(Self::ClockworkDrive),
            "tempered" => Some(Self::TemperedBand),
            "thermal" => Some(Self::ThermalCore),
            "arccoil" => Some(Self::ArcCoil),
            _ => None,
        }
    }

    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::AetherEdge => "Aether Edge",
            Self::ClockworkDrive => "Clockwork Drive",
            Self::TemperedBand => "Tempered Band",
            Self::ThermalCore => "Thermal Core",
            Self::ArcCoil => "Arc Coil",
        }
    }

    /// Maps a **non-placeable** catalyst item ID to its tool augment.
    /// Placeable blocks are intentionally excluded so RMB on `ForgeAnvil` never places a block instead.
    pub fn from_catalyst_item(item_id: &str) -> Option<Self> {
        match base_item_id(item_id) {
            "aetherwork:aetherium_shard" => Some(Self::AetherEdge),
            "aetherwork:brass_sheet" => Some(Self::ClockworkDrive),
            "aetherwork:steel_ingot" | "aetherwork:bronze_ingot" => Some(Self::TemperedBand),
            "aetherwork:coal_dust" => Some(Self::ThermalCore),
            "aetherwork:electrum_ingot" => Some(Self::ArcCoil),
            _ => None,
        }
    }
}

/// Effective computed stats for a [`ModularToolSpec`].
#[derive(Debug, Clone, PartialEq)]
pub struct ForgedToolStats {
    pub harvest_tier: u8,
    pub mining_speed: f32,
    pub damage: u32,
    pub max_durability: u32,
    pub repairable: bool,
    pub traits: Vec<&'static str>,
}

/// Parsed representation of an assembled modular clockwork tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModularToolSpec {
    pub kind: ForgedToolKind,
    pub head: ToolMaterial,
    pub handle: ToolMaterial,
    pub collar: ToolMaterial,
    pub augment: ToolAugment,
    pub durability: u32,
    pub max_durability: u32,
}

impl ModularToolSpec {
    pub fn new(
        kind: ForgedToolKind,
        head: ToolMaterial,
        handle: ToolMaterial,
        collar: ToolMaterial,
        augment: ToolAugment,
    ) -> Self {
        let mut spec = Self {
            kind,
            head,
            handle,
            collar,
            augment,
            durability: 0,
            max_durability: 0,
        };
        let stats = spec.compute_stats();
        spec.max_durability = stats.max_durability;
        spec.durability = stats.max_durability;
        spec
    }

    pub fn compute_stats(&self) -> ForgedToolStats {
        let mut tier = self.head.head_tier();
        let mut speed = self.head.mining_speed() * self.handle.handle_speed_mult();
        let mut damage = self.head.base_damage();
        let mut max_dur = ((self.head.base_durability() as f32) * self.handle.handle_dur_mult())
            .round() as u32
            + self.collar.collar_dur_bonus();

        let mut traits = vec![self.head.trait_name()];
        if self.handle != self.head {
            let ht = self.handle.trait_name();
            if !traits.contains(&ht) {
                traits.push(ht);
            }
        }
        if self.collar != self.head && self.collar != self.handle {
            let ct = self.collar.trait_name();
            if !traits.contains(&ct) {
                traits.push(ct);
            }
        }

        match self.kind {
            ForgedToolKind::Blade => {
                damage = damage.saturating_add(8);
                speed *= 0.7;
            }
            ForgedToolKind::Hatchet => {
                damage = damage.saturating_add(3);
            }
            ForgedToolKind::Pickaxe => {}
        }

        match self.augment {
            ToolAugment::None => {}
            ToolAugment::AetherEdge => {
                damage = damage.saturating_add(8);
                tier = (tier + 1).min(4);
                traits.push("Aether Edge");
            }
            ToolAugment::ClockworkDrive => {
                speed *= 1.25;
                traits.push("Clockwork Drive");
            }
            ToolAugment::TemperedBand => {
                max_dur = ((max_dur as f32) * 1.45).round() as u32;
                traits.push("Tempered Band");
            }
            ToolAugment::ThermalCore => {
                damage = damage.saturating_add(5);
                traits.push("Thermal");
            }
            ToolAugment::ArcCoil => {
                speed *= 1.15;
                damage = damage.saturating_add(4);
                traits.push("Arc Coil");
            }
        }

        ForgedToolStats {
            harvest_tier: tier,
            mining_speed: speed,
            damage,
            max_durability: max_dur.max(20),
            repairable: self.head.is_repairable(),
            traits,
        }
    }
}

/// Strips `@<parts>` and `#<dur>` metadata suffixes to yield the base namespaced item ID.
#[inline]
pub fn base_item_id(item_id: &str) -> &str {
    let before_dur = item_id.split('#').next().unwrap_or(item_id);
    before_dur.split('@').next().unwrap_or(before_dur)
}

/// Encodes a castable tool part item ID, e.g. `"aetherwork:part_pick_head_steel"`.
pub fn encode_tool_part(kind: ToolPartKind, mat: ToolMaterial) -> String {
    format!("aetherwork:{}{}", kind.part_prefix(), mat.key())
}

/// Parses a castable tool part item ID back into `(kind, material)`.
pub fn parse_tool_part(item_id: &str) -> Option<(ToolPartKind, ToolMaterial)> {
    let slug = base_item_id(item_id).strip_prefix("aetherwork:")?;
    for kind in [
        ToolPartKind::PickHead,
        ToolPartKind::AxeHead,
        ToolPartKind::Blade,
        ToolPartKind::Handle,
        ToolPartKind::Collar,
    ] {
        if let Some(mat_key) = slug.strip_prefix(kind.part_prefix()) {
            return ToolMaterial::from_key(mat_key).map(|m| (kind, m));
        }
    }
    None
}

/// Encodes a modular forged tool into a compact `ItemStack::item_id` string.
pub fn encode_modular_tool(spec: &ModularToolSpec) -> String {
    format!(
        "aetherwork:{}@{}.{}.{}.{}#{}",
        spec.kind.key(),
        spec.head.key(),
        spec.handle.key(),
        spec.collar.key(),
        spec.augment.key(),
        spec.durability.min(spec.max_durability)
    )
}

/// Parses an encoded modular forged tool ID (`"aetherwork:<kind>@<head>.<handle>.<collar>.<augment>[#<dur>]"`).
pub fn parse_modular_tool(item_id: &str) -> Option<ModularToolSpec> {
    let (id_and_parts, dur_str) = match item_id.split_once('#') {
        Some((lhs, rhs)) => (lhs, Some(rhs)),
        None => (item_id, None),
    };
    let (base, parts_str) = id_and_parts.split_once('@')?;
    let kind = match base {
        "aetherwork:forged_pickaxe" => ForgedToolKind::Pickaxe,
        "aetherwork:forged_hatchet" => ForgedToolKind::Hatchet,
        "aetherwork:forged_blade" => ForgedToolKind::Blade,
        _ => return None,
    };
    let mut segs = parts_str.split('.');
    let head = ToolMaterial::from_key(segs.next()?)?;
    let handle = ToolMaterial::from_key(segs.next()?)?;
    let collar = ToolMaterial::from_key(segs.next()?)?;
    let augment = ToolAugment::from_key(segs.next()?)?;
    if segs.next().is_some() {
        return None;
    }
    let mut spec = ModularToolSpec {
        kind,
        head,
        handle,
        collar,
        augment,
        durability: 0,
        max_durability: 0,
    };
    let stats = spec.compute_stats();
    spec.max_durability = stats.max_durability;
    spec.durability = match dur_str {
        Some(ds) => ds.parse::<u32>().ok()?.min(stats.max_durability),
        None => stats.max_durability,
    };
    Some(spec)
}

/// Returns `(max_durability, repairable)` for legacy non-modular tools and weapons.
pub fn legacy_tool_max_durability(base_id: &str) -> Option<(u32, bool)> {
    match base_id {
        "aetherwork:slate_pickaxe" | "aetherwork:slate_axe" | "aetherwork:slate_spear" => {
            Some((65, false))
        }
        "aetherwork:copper_pickaxe" | "aetherwork:copper_axe" | "aetherwork:copper_spear" => {
            Some((180, true))
        }
        "aetherwork:brass_halberd" => Some((280, true)),
        "aetherwork:iron_pickaxe" | "aetherwork:iron_axe" | "aetherwork:iron_broadsword" => {
            Some((360, true))
        }
        "aetherwork:aetherium_pickaxe" | "aetherwork:aetherium_axe" | "aetherwork:aether_blade" => {
            Some((720, true))
        }
        _ => None,
    }
}

/// Returns the repair material item ID for a legacy repairable tool or weapon.
pub fn legacy_tool_repair_material(base_id: &str) -> Option<&'static str> {
    match base_id {
        "aetherwork:copper_pickaxe" | "aetherwork:copper_axe" | "aetherwork:copper_spear" => {
            Some("aetherwork:copper_ingot")
        }
        "aetherwork:brass_halberd" => Some("aetherwork:brass_ingot"),
        "aetherwork:iron_pickaxe" | "aetherwork:iron_axe" | "aetherwork:iron_broadsword" => {
            Some("aetherwork:iron_ingot")
        }
        "aetherwork:aetherium_pickaxe" | "aetherwork:aetherium_axe" | "aetherwork:aether_blade" => {
            Some("aetherwork:aetherium_ingot")
        }
        _ => None,
    }
}

/// Returns `(current_durability, max_durability)` for modular forged tools and legacy tools/weapons.
pub fn parse_item_durability(item_id: &str) -> Option<(u32, u32)> {
    if let Some(spec) = parse_modular_tool(item_id) {
        return Some((spec.durability, spec.max_durability));
    }
    let (base, dur_str) = match item_id.split_once('#') {
        Some((lhs, rhs)) => (lhs, Some(rhs)),
        None => (item_id, None),
    };
    let (max_dur, _) = legacy_tool_max_durability(base)?;
    let cur = match dur_str {
        Some(ds) => ds.parse::<u32>().unwrap_or(max_dur).min(max_dur),
        None => max_dur,
    };
    Some((cur, max_dur))
}

/// True when `item_id` is a durability-tracked tool whose durability has reached `0`.
#[inline]
pub fn is_item_broken(item_id: &str) -> bool {
    parse_item_durability(item_id).is_some_and(|(cur, _)| cur == 0)
}

/// Outcome of applying durability wear to a held tool or weapon.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolWearResult {
    Unchanged,
    Updated(String),
    BrokenKept(String),
    Shattered,
}

/// Applies `wear` durability damage to a modular or legacy tool item ID.
pub fn apply_tool_wear(item_id: &str, wear: u32) -> ToolWearResult {
    if wear == 0 {
        return ToolWearResult::Unchanged;
    }
    if let Some(mut spec) = parse_modular_tool(item_id) {
        if spec.durability == 0 {
            return ToolWearResult::Unchanged;
        }
        let next = spec.durability.saturating_sub(wear);
        spec.durability = next;
        let encoded = encode_modular_tool(&spec);
        if next == 0 {
            if spec.head.is_repairable() {
                ToolWearResult::BrokenKept(encoded)
            } else {
                ToolWearResult::Shattered
            }
        } else {
            ToolWearResult::Updated(encoded)
        }
    } else if let Some((max_dur, repairable)) = legacy_tool_max_durability(base_item_id(item_id)) {
        let base = base_item_id(item_id);
        let cur = item_id
            .split_once('#')
            .and_then(|(_, rhs)| rhs.parse::<u32>().ok())
            .unwrap_or(max_dur)
            .min(max_dur);
        if cur == 0 {
            return ToolWearResult::Unchanged;
        }
        let next = cur.saturating_sub(wear);
        if next == 0 {
            if repairable {
                ToolWearResult::BrokenKept(format!("{base}#0"))
            } else {
                ToolWearResult::Shattered
            }
        } else {
            ToolWearResult::Updated(format!("{base}#{next}"))
        }
    } else {
        ToolWearResult::Unchanged
    }
}

/// Repairs a modular or legacy repairable tool using `material_item_id`, restoring `60%` max durability.
/// Returns `Some((updated_item_id, restored_amount))` on success.
pub fn repair_tool_item(item_id: &str, material_item_id: &str) -> Option<(String, u32)> {
    let mat_base = base_item_id(material_item_id);
    if let Some(mut spec) = parse_modular_tool(item_id) {
        if !spec.head.is_repairable() || spec.durability >= spec.max_durability {
            return None;
        }
        if mat_base != spec.head.repair_ingot_id() {
            return None;
        }
        let restore = ((spec.max_durability as f32) * 0.60).round().max(1.0) as u32;
        let next = (spec.durability + restore).min(spec.max_durability);
        let gained = next - spec.durability;
        spec.durability = next;
        return Some((encode_modular_tool(&spec), gained));
    }
    let base = base_item_id(item_id);
    let (max_dur, repairable) = legacy_tool_max_durability(base)?;
    if !repairable || mat_base != legacy_tool_repair_material(base)? {
        return None;
    }
    let cur = item_id
        .split_once('#')
        .and_then(|(_, rhs)| rhs.parse::<u32>().ok())
        .unwrap_or(max_dur)
        .min(max_dur);
    if cur >= max_dur {
        return None;
    }
    let restore = ((max_dur as f32) * 0.60).round().max(1.0) as u32;
    let next = (cur + restore).min(max_dur);
    let gained = next - cur;
    let out = if next == max_dur {
        base.to_string()
    } else {
        format!("{base}#{next}")
    };
    Some((out, gained))
}

/// Applies a non-placeable catalyst augment to a modular forged tool, scaling durability proportionally.
pub fn apply_augment_to_tool(
    item_id: &str,
    catalyst_item_id: &str,
) -> Option<(String, ToolAugment)> {
    let aug = ToolAugment::from_catalyst_item(catalyst_item_id)?;
    let mut spec = parse_modular_tool(item_id)?;
    if spec.augment == aug {
        return None;
    }
    let ratio = if spec.max_durability > 0 {
        (spec.durability as f32) / (spec.max_durability as f32)
    } else {
        1.0
    };
    spec.augment = aug;
    let new_max = spec.compute_stats().max_durability;
    spec.max_durability = new_max;
    spec.durability = ((new_max as f32) * ratio)
        .round()
        .clamp(0.0, new_max as f32) as u32;
    Some((encode_modular_tool(&spec), aug))
}

/// Tinker's Assembly Bench state storing seated forged tool parts or a tool awaiting repair/augment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgeAnvil {
    pub id: String,
    pub pos: BlockPos,
    #[serde(default)]
    pub head_part: Option<String>,
    #[serde(default)]
    pub handle_part: Option<String>,
    #[serde(default)]
    pub collar_part: Option<String>,
    #[serde(default)]
    pub tool_slot: Option<String>,
}

impl ForgeAnvil {
    pub fn new(id: impl Into<String>, pos: BlockPos) -> Self {
        Self {
            id: id.into(),
            pos,
            head_part: None,
            handle_part: None,
            collar_part: None,
            tool_slot: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.head_part.is_none()
            && self.handle_part.is_none()
            && self.collar_part.is_none()
            && self.tool_slot.is_none()
    }

    /// Drains all seated items (used when breaking the bench so nothing is lost).
    pub fn take_all_items(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        for slot in [
            &mut self.head_part,
            &mut self.handle_part,
            &mut self.collar_part,
            &mut self.tool_slot,
        ] {
            if let Some(id) = slot.take() {
                out.push(id);
            }
        }
        out
    }
}
