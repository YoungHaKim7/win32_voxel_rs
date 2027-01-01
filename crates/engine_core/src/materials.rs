//! Unified material registry covering metals, alloys, fluxes, tool tiers, and ore depth strata.
//!
//! Centralizes properties previously duplicated across [`MoltenMetal`], [`ToolMaterial`],
//! and terrain ore-vein selection so adding a new metal or alloy updates foundry melting,
//! casting, tool crafting/repair, and underground generation from a single table.

use crate::foundry::{MoltenMetal, MB_PER_INGOT};
use crate::tools::ToolMaterial;
use crate::world::{
    BLOCK_AETHERIUM_ORE, BLOCK_ALUMINUM_ORE, BLOCK_COAL_SEAM, BLOCK_COPPER_ORE, BLOCK_GOLD_ORE,
    BLOCK_IRON_ORE, BLOCK_LEAD_ORE, BLOCK_SILVER_ORE, BLOCK_TIN_ORE, BLOCK_ZINC_ORE,
};

/// Declarative record describing a structural, molten, or alloy material.
#[derive(Debug, Clone, Copy)]
pub struct MaterialDef {
    pub key: &'static str,
    pub label: &'static str,
    pub molten_label: Option<&'static str>,
    pub molten_metal: Option<MoltenMetal>,
    pub tool_material: Option<ToolMaterial>,
    pub molten_color_rgb: [u8; 3],
    pub tool_color_rgb: [u8; 3],
    pub ingot_item_id: &'static str,
    pub repair_ingot_id: &'static str,
    pub ore_item_id: Option<&'static str>,
    pub raw_item_id: Option<&'static str>,
    pub dust_item_id: Option<&'static str>,
    pub melting_temp_c: Option<f32>,
    pub is_repairable: bool,
    pub head_tier: u8,
    pub base_durability: u32,
}

/// Complete ordered table of all built-in materials (15 tool materials + Carbon + AetherFlux).
pub const MATERIAL_DEFS: [MaterialDef; 17] = [
    MaterialDef {
        key: "timber",
        label: "Timber",
        molten_label: None,
        molten_metal: None,
        tool_material: Some(ToolMaterial::Timber),
        molten_color_rgb: [168, 122, 74],
        tool_color_rgb: [168, 122, 74],
        ingot_item_id: "aetherwork:timber_plank",
        repair_ingot_id: "aetherwork:timber_plank",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: None,
        is_repairable: false,
        head_tier: 0,
        base_durability: 45,
    },
    MaterialDef {
        key: "slate",
        label: "Slate",
        molten_label: None,
        molten_metal: None,
        tool_material: Some(ToolMaterial::Slate),
        molten_color_rgb: [118, 128, 144],
        tool_color_rgb: [118, 128, 144],
        ingot_item_id: "aetherwork:storm_slate",
        repair_ingot_id: "aetherwork:storm_slate",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: None,
        is_repairable: false,
        head_tier: 1,
        base_durability: 65,
    },
    MaterialDef {
        key: "copper",
        label: "Copper",
        molten_label: Some("MOLTEN COPPER"),
        molten_metal: Some(MoltenMetal::Copper),
        tool_material: Some(ToolMaterial::Copper),
        molten_color_rgb: [232, 128, 62],
        tool_color_rgb: [216, 124, 64],
        ingot_item_id: "aetherwork:copper_ingot",
        repair_ingot_id: "aetherwork:copper_ingot",
        ore_item_id: Some("aetherwork:copper_ore"),
        raw_item_id: Some("aetherwork:raw_copper"),
        dust_item_id: Some("aetherwork:copper_dust"),
        melting_temp_c: Some(380.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 165,
    },
    MaterialDef {
        key: "tin",
        label: "Tin",
        molten_label: Some("MOLTEN TIN"),
        molten_metal: Some(MoltenMetal::Tin),
        tool_material: Some(ToolMaterial::Tin),
        molten_color_rgb: [202, 208, 214],
        tool_color_rgb: [198, 204, 210],
        ingot_item_id: "aetherwork:tin_ingot",
        repair_ingot_id: "aetherwork:tin_ingot",
        ore_item_id: Some("aetherwork:tin_ore"),
        raw_item_id: Some("aetherwork:raw_tin"),
        dust_item_id: Some("aetherwork:tin_dust"),
        melting_temp_c: Some(260.0),
        is_repairable: true,
        head_tier: 1,
        base_durability: 120,
    },
    MaterialDef {
        key: "zinc",
        label: "Zinc",
        molten_label: Some("MOLTEN ZINC"),
        molten_metal: Some(MoltenMetal::Zinc),
        tool_material: Some(ToolMaterial::Zinc),
        molten_color_rgb: [176, 212, 224],
        tool_color_rgb: [168, 204, 216],
        ingot_item_id: "aetherwork:zinc_ingot",
        repair_ingot_id: "aetherwork:zinc_ingot",
        ore_item_id: Some("aetherwork:zinc_ore"),
        raw_item_id: Some("aetherwork:raw_zinc"),
        dust_item_id: Some("aetherwork:zinc_dust"),
        melting_temp_c: Some(320.0),
        is_repairable: true,
        head_tier: 1,
        base_durability: 145,
    },
    MaterialDef {
        key: "bronze",
        label: "Bronze",
        molten_label: Some("MOLTEN BRONZE"),
        molten_metal: Some(MoltenMetal::Bronze),
        tool_material: Some(ToolMaterial::Bronze),
        molten_color_rgb: [212, 148, 76],
        tool_color_rgb: [206, 144, 76],
        ingot_item_id: "aetherwork:bronze_ingot",
        repair_ingot_id: "aetherwork:bronze_ingot",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: Some(400.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 290,
    },
    MaterialDef {
        key: "brass",
        label: "Brass",
        molten_label: Some("MOLTEN BRASS"),
        molten_metal: Some(MoltenMetal::Brass),
        tool_material: Some(ToolMaterial::Brass),
        molten_color_rgb: [242, 186, 68],
        tool_color_rgb: [226, 182, 72],
        ingot_item_id: "aetherwork:brass_ingot",
        repair_ingot_id: "aetherwork:brass_ingot",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: Some(420.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 245,
    },
    MaterialDef {
        key: "iron",
        label: "Iron",
        molten_label: Some("MOLTEN IRON"),
        molten_metal: Some(MoltenMetal::Iron),
        tool_material: Some(ToolMaterial::Iron),
        molten_color_rgb: [206, 198, 192],
        tool_color_rgb: [192, 202, 214],
        ingot_item_id: "aetherwork:iron_ingot",
        repair_ingot_id: "aetherwork:iron_ingot",
        ore_item_id: Some("aetherwork:iron_ore"),
        raw_item_id: Some("aetherwork:raw_iron"),
        dust_item_id: Some("aetherwork:iron_dust"),
        melting_temp_c: Some(520.0),
        is_repairable: true,
        head_tier: 3,
        base_durability: 330,
    },
    MaterialDef {
        key: "silver",
        label: "Silver",
        molten_label: Some("MOLTEN SILVER"),
        molten_metal: Some(MoltenMetal::Silver),
        tool_material: Some(ToolMaterial::Silver),
        molten_color_rgb: [226, 232, 244],
        tool_color_rgb: [224, 232, 244],
        ingot_item_id: "aetherwork:silver_ingot",
        repair_ingot_id: "aetherwork:silver_ingot",
        ore_item_id: Some("aetherwork:silver_ore"),
        raw_item_id: Some("aetherwork:raw_silver"),
        dust_item_id: Some("aetherwork:silver_dust"),
        melting_temp_c: Some(430.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 205,
    },
    MaterialDef {
        key: "lead",
        label: "Lead",
        molten_label: Some("MOLTEN LEAD"),
        molten_metal: Some(MoltenMetal::Lead),
        tool_material: Some(ToolMaterial::Lead),
        molten_color_rgb: [118, 124, 138],
        tool_color_rgb: [102, 110, 126],
        ingot_item_id: "aetherwork:lead_ingot",
        repair_ingot_id: "aetherwork:lead_ingot",
        ore_item_id: Some("aetherwork:lead_ore"),
        raw_item_id: Some("aetherwork:raw_lead"),
        dust_item_id: Some("aetherwork:lead_dust"),
        melting_temp_c: Some(300.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 265,
    },
    MaterialDef {
        key: "aluminum",
        label: "Aluminum",
        molten_label: Some("MOLTEN ALUMINUM"),
        molten_metal: Some(MoltenMetal::Aluminum),
        tool_material: Some(ToolMaterial::Aluminum),
        molten_color_rgb: [222, 230, 238],
        tool_color_rgb: [218, 226, 236],
        ingot_item_id: "aetherwork:aluminum_ingot",
        repair_ingot_id: "aetherwork:aluminum_ingot",
        ore_item_id: Some("aetherwork:aluminum_ore"),
        raw_item_id: Some("aetherwork:raw_aluminum"),
        dust_item_id: Some("aetherwork:aluminum_dust"),
        melting_temp_c: Some(480.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 210,
    },
    MaterialDef {
        key: "gold",
        label: "Gold",
        molten_label: Some("MOLTEN GOLD"),
        molten_metal: Some(MoltenMetal::Gold),
        tool_material: Some(ToolMaterial::Gold),
        molten_color_rgb: [252, 218, 72],
        tool_color_rgb: [248, 212, 68],
        ingot_item_id: "aetherwork:gold_ingot",
        repair_ingot_id: "aetherwork:gold_ingot",
        ore_item_id: Some("aetherwork:gold_ore"),
        raw_item_id: Some("aetherwork:raw_gold"),
        dust_item_id: Some("aetherwork:gold_dust"),
        melting_temp_c: Some(440.0),
        is_repairable: true,
        head_tier: 2,
        base_durability: 135,
    },
    MaterialDef {
        key: "electrum",
        label: "Electrum",
        molten_label: Some("MOLTEN ELECTRUM"),
        molten_metal: Some(MoltenMetal::Electrum),
        tool_material: Some(ToolMaterial::Electrum),
        molten_color_rgb: [246, 226, 120],
        tool_color_rgb: [242, 224, 118],
        ingot_item_id: "aetherwork:electrum_ingot",
        repair_ingot_id: "aetherwork:electrum_ingot",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: Some(460.0),
        is_repairable: true,
        head_tier: 3,
        base_durability: 310,
    },
    MaterialDef {
        key: "steel",
        label: "Steel",
        molten_label: Some("MOLTEN STEEL"),
        molten_metal: Some(MoltenMetal::Steel),
        tool_material: Some(ToolMaterial::Steel),
        molten_color_rgb: [156, 170, 188],
        tool_color_rgb: [142, 158, 178],
        ingot_item_id: "aetherwork:steel_ingot",
        repair_ingot_id: "aetherwork:steel_ingot",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: Some(580.0),
        is_repairable: true,
        head_tier: 3,
        base_durability: 560,
    },
    MaterialDef {
        key: "aetherium",
        label: "Aetherium",
        molten_label: Some("MOLTEN AETHERIUM"),
        molten_metal: Some(MoltenMetal::Aetherium),
        tool_material: Some(ToolMaterial::Aetherium),
        molten_color_rgb: [118, 246, 255],
        tool_color_rgb: [82, 236, 244],
        ingot_item_id: "aetherwork:aetherium_ingot",
        repair_ingot_id: "aetherwork:aetherium_ingot",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: Some(720.0),
        is_repairable: true,
        head_tier: 4,
        base_durability: 860,
    },
    MaterialDef {
        key: "carbon",
        label: "Carbon",
        molten_label: Some("LIQUID CARBON"),
        molten_metal: Some(MoltenMetal::Carbon),
        tool_material: None,
        molten_color_rgb: [64, 62, 70],
        tool_color_rgb: [64, 62, 70],
        ingot_item_id: "aetherwork:coal_dust",
        repair_ingot_id: "aetherwork:coal_dust",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: Some("aetherwork:coal_dust"),
        melting_temp_c: Some(360.0),
        is_repairable: false,
        head_tier: 0,
        base_durability: 0,
    },
    MaterialDef {
        key: "aether_flux",
        label: "Aether Flux",
        molten_label: Some("AETHER FLUX"),
        molten_metal: Some(MoltenMetal::AetherFlux),
        tool_material: None,
        molten_color_rgb: [82, 232, 250],
        tool_color_rgb: [82, 232, 250],
        ingot_item_id: "aetherwork:aether_crystal",
        repair_ingot_id: "aetherwork:aether_crystal",
        ore_item_id: None,
        raw_item_id: None,
        dust_item_id: None,
        melting_temp_c: Some(620.0),
        is_repairable: false,
        head_tier: 0,
        base_durability: 0,
    },
];

/// Returns the [`MaterialDef`] backing a [`MoltenMetal`] in O(1).
#[inline]
pub const fn material_def_for_molten(metal: MoltenMetal) -> &'static MaterialDef {
    match metal {
        MoltenMetal::Copper => &MATERIAL_DEFS[2],
        MoltenMetal::Tin => &MATERIAL_DEFS[3],
        MoltenMetal::Zinc => &MATERIAL_DEFS[4],
        MoltenMetal::Bronze => &MATERIAL_DEFS[5],
        MoltenMetal::Brass => &MATERIAL_DEFS[6],
        MoltenMetal::Iron => &MATERIAL_DEFS[7],
        MoltenMetal::Silver => &MATERIAL_DEFS[8],
        MoltenMetal::Lead => &MATERIAL_DEFS[9],
        MoltenMetal::Aluminum => &MATERIAL_DEFS[10],
        MoltenMetal::Gold => &MATERIAL_DEFS[11],
        MoltenMetal::Electrum => &MATERIAL_DEFS[12],
        MoltenMetal::Steel => &MATERIAL_DEFS[13],
        MoltenMetal::Aetherium => &MATERIAL_DEFS[14],
        MoltenMetal::Carbon => &MATERIAL_DEFS[15],
        MoltenMetal::AetherFlux => &MATERIAL_DEFS[16],
    }
}

/// Returns the [`MaterialDef`] backing a [`ToolMaterial`] in O(1).
#[inline]
pub const fn material_def_for_tool(mat: ToolMaterial) -> &'static MaterialDef {
    &MATERIAL_DEFS[mat as usize]
}

/// Looks up a [`MaterialDef`] by its lowercase slug key.
pub fn material_def_for_key(key: &str) -> Option<&'static MaterialDef> {
    MATERIAL_DEFS.iter().find(|def| def.key == key)
}

/// Resolves a meltable item ID to `(MoltenMetal, yield_mb)`.
/// Raw ores yield `2×` ingots (`288 mB`); dusts, ingots, and crystals yield `1×` (`144 mB`).
pub fn resolve_foundry_input(item_id: &str) -> Option<(MoltenMetal, f32)> {
    match item_id {
        "aetherwork:bitumen_pitch" => return Some((MoltenMetal::Carbon, MB_PER_INGOT * 2.0)),
        "aetherwork:aetherium_shard" => return Some((MoltenMetal::AetherFlux, MB_PER_INGOT)),
        _ => {}
    }
    for def in &MATERIAL_DEFS {
        let Some(metal) = def.molten_metal else {
            continue;
        };
        if def.ore_item_id == Some(item_id) || def.raw_item_id == Some(item_id) {
            return Some((metal, MB_PER_INGOT * 2.0));
        }
        if def.ingot_item_id == item_id || def.dust_item_id == Some(item_id) {
            return Some((metal, MB_PER_INGOT));
        }
    }
    None
}

/// Cumulative probability band for depth-stratified underground ore vein generation.
#[derive(Debug, Clone, Copy)]
pub struct OreStrataBand {
    pub max_depth_exclusive: i32,
    pub entries: &'static [(f64, u16)],
    pub fallback: u16,
}

/// Four depth bands driving `stamp_chunk_ore_veins` from shallow soil down into deep bedrock.
pub const ORE_STRATA_BANDS: [OreStrataBand; 4] = [
    OreStrataBand {
        max_depth_exclusive: 10,
        entries: &[
            (0.30, BLOCK_COAL_SEAM),
            (0.56, BLOCK_COPPER_ORE),
            (0.72, BLOCK_TIN_ORE),
            (0.86, BLOCK_ZINC_ORE),
        ],
        fallback: BLOCK_ALUMINUM_ORE,
    },
    OreStrataBand {
        max_depth_exclusive: 24,
        entries: &[
            (0.16, BLOCK_COAL_SEAM),
            (0.34, BLOCK_COPPER_ORE),
            (0.46, BLOCK_TIN_ORE),
            (0.58, BLOCK_ZINC_ORE),
            (0.68, BLOCK_ALUMINUM_ORE),
            (0.82, BLOCK_IRON_ORE),
            (0.90, BLOCK_LEAD_ORE),
            (0.96, BLOCK_SILVER_ORE),
        ],
        fallback: BLOCK_GOLD_ORE,
    },
    OreStrataBand {
        max_depth_exclusive: 42,
        entries: &[
            (0.10, BLOCK_COAL_SEAM),
            (0.20, BLOCK_COPPER_ORE),
            (0.28, BLOCK_TIN_ORE),
            (0.36, BLOCK_ZINC_ORE),
            (0.44, BLOCK_ALUMINUM_ORE),
            (0.64, BLOCK_IRON_ORE),
            (0.74, BLOCK_LEAD_ORE),
            (0.84, BLOCK_SILVER_ORE),
            (0.92, BLOCK_GOLD_ORE),
        ],
        fallback: BLOCK_AETHERIUM_ORE,
    },
    OreStrataBand {
        max_depth_exclusive: i32::MAX,
        entries: &[
            (0.06, BLOCK_COAL_SEAM),
            (0.14, BLOCK_COPPER_ORE),
            (0.20, BLOCK_TIN_ORE),
            (0.26, BLOCK_ZINC_ORE),
            (0.46, BLOCK_IRON_ORE),
            (0.58, BLOCK_LEAD_ORE),
            (0.70, BLOCK_SILVER_ORE),
            (0.82, BLOCK_GOLD_ORE),
        ],
        fallback: BLOCK_AETHERIUM_ORE,
    },
];

/// Selects the ore block ID for a vein at `depth` blocks below the surface with `kind_roll` in `[0, 1)`.
#[inline]
pub fn select_ore_for_depth(depth: i32, kind_roll: f64) -> u16 {
    let band = ORE_STRATA_BANDS
        .iter()
        .find(|b| depth < b.max_depth_exclusive)
        .unwrap_or(&ORE_STRATA_BANDS[3]);
    for &(threshold, block_id) in band.entries {
        if kind_roll < threshold {
            return block_id;
        }
    }
    band.fallback
}
