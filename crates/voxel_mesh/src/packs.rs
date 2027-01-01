//! Block texture atlas assembly and procedural 16x16 painterly-toon base tiles.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Decoded 8-bit RGBA image buffer in top-to-bottom row-major order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl RgbaImage {
    pub fn from_rgba(width: u32, height: u32, data: Vec<u8>) -> Result<Self, String> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image dimensions overflow".to_string())?;
        if data.len() != expected {
            return Err(format!(
                "RGBA length mismatch: expected {expected}, got {}",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn resize_nearest(&self, target_w: u32, target_h: u32) -> Self {
        let tw = target_w.max(1);
        let th = target_h.max(1);
        if self.width == tw && self.height == th {
            return self.clone();
        }
        let mut out = vec![0_u8; (tw as usize) * (th as usize) * 4];
        for y in 0..th {
            let sy = ((y as u64 * self.height as u64) / th as u64)
                .min(self.height.saturating_sub(1) as u64) as u32;
            for x in 0..tw {
                let sx = ((x as u64 * self.width as u64) / tw as u64)
                    .min(self.width.saturating_sub(1) as u64) as u32;
                let src_i = ((sy * self.width + sx) as usize) * 4;
                let dst_i = ((y * tw + x) as usize) * 4;
                out[dst_i..dst_i + 4].copy_from_slice(&self.data[src_i..src_i + 4]);
            }
        }
        Self {
            width: tw,
            height: th,
            data: out,
        }
    }
}

/// Total number of 2D texture array layers allocated in the GPU block atlas.
pub const MAX_ATLAS_LAYERS: usize = 129;
/// Native tile resolution (in pixels) of Aetherwork's built-in procedural block textures.
pub const BASE_TILE_SIZE: u32 = 16;
/// Maximum allowed tile resolution (in pixels) when loading custom texture packs.
pub const MAX_TILE_SIZE: u32 = 128;

/// Metadata describing a single named layer slot in the block texture array atlas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockTextureLayerInfo {
    /// Zero-based layer index in the `sampler2DArray` atlas.
    pub layer: u32,
    /// Canonical snake_case texture key (also used as the default `<key>.png` filename).
    pub key: &'static str,
    /// Human-readable display name for UI and documentation.
    pub label: &'static str,
}

/// Registry of all named block, foliage, fluid, and machine texture layers.
pub const BLOCK_TEXTURE_LAYERS: &[BlockTextureLayerInfo] = &[
    BlockTextureLayerInfo {
        layer: 1,
        key: "storm_slate",
        label: "Storm-Hardened Slate",
    },
    BlockTextureLayerInfo {
        layer: 2,
        key: "rich_loam",
        label: "Rich Loam",
    },
    BlockTextureLayerInfo {
        layer: 3,
        key: "meadow_turf",
        label: "Meadow Turf (Biome/Season Tinted)",
    },
    BlockTextureLayerInfo {
        layer: 4,
        key: "brass_casing",
        label: "Brass Casing",
    },
    BlockTextureLayerInfo {
        layer: 5,
        key: "copper_coil",
        label: "Copper Coil",
    },
    BlockTextureLayerInfo {
        layer: 6,
        key: "aether_glass",
        label: "Aether Glass",
    },
    BlockTextureLayerInfo {
        layer: 7,
        key: "water",
        label: "Still Water",
    },
    BlockTextureLayerInfo {
        layer: 8,
        key: "sun_wheat",
        label: "Sun Wheat",
    },
    BlockTextureLayerInfo {
        layer: 9,
        key: "player_avatar",
        label: "Player Avatar",
    },
    BlockTextureLayerInfo {
        layer: 10,
        key: "force_field",
        label: "Force Field Dome",
    },
    BlockTextureLayerInfo {
        layer: 11,
        key: "wild_kin",
        label: "Wild Kin Body",
    },
    BlockTextureLayerInfo {
        layer: 12,
        key: "tornado_funnel",
        label: "Storm Funnel",
    },
    BlockTextureLayerInfo {
        layer: 13,
        key: "machinery",
        label: "Machinery / Lightning Rod",
    },
    BlockTextureLayerInfo {
        layer: 14,
        key: "kin_crest",
        label: "Kin Crest / Bolt",
    },
    BlockTextureLayerInfo {
        layer: 15,
        key: "crop_sprout",
        label: "Crop Sprout",
    },
    BlockTextureLayerInfo {
        layer: 16,
        key: "timber_log",
        label: "Timber Log",
    },
    BlockTextureLayerInfo {
        layer: 17,
        key: "leaf_foliage",
        label: "Tree Leaves (Biome/Season Tinted)",
    },
    BlockTextureLayerInfo {
        layer: 18,
        key: "snow_layer",
        label: "Snow Layer",
    },
    BlockTextureLayerInfo {
        layer: 19,
        key: "snow_drift",
        label: "Deep Snow Drift",
    },
    BlockTextureLayerInfo {
        layer: 20,
        key: "desert_sand",
        label: "Desert Sand",
    },
    BlockTextureLayerInfo {
        layer: 21,
        key: "tropical_turf",
        label: "Tropical Turf",
    },
    BlockTextureLayerInfo {
        layer: 22,
        key: "permafrost_turf",
        label: "Permafrost Turf",
    },
    BlockTextureLayerInfo {
        layer: 23,
        key: "timber_plank",
        label: "Timber Plank",
    },
    BlockTextureLayerInfo {
        layer: 24,
        key: "water_flow",
        label: "Flowing Water",
    },
    BlockTextureLayerInfo {
        layer: 31,
        key: "river_water",
        label: "Streams River Water",
    },
    BlockTextureLayerInfo {
        layer: 32,
        key: "cavern_moss",
        label: "Cavern Moss",
    },
    BlockTextureLayerInfo {
        layer: 33,
        key: "aether_crystal",
        label: "Aether Crystal",
    },
    BlockTextureLayerInfo {
        layer: 34,
        key: "river_gravel",
        label: "River Gravel",
    },
    BlockTextureLayerInfo {
        layer: 35,
        key: "cactus",
        label: "Desert Cactus",
    },
    BlockTextureLayerInfo {
        layer: 36,
        key: "bamboo_culm",
        label: "Bamboo Culm",
    },
    BlockTextureLayerInfo {
        layer: 37,
        key: "cherry_leaves",
        label: "Cherry Blossom Leaves",
    },
    BlockTextureLayerInfo {
        layer: 38,
        key: "redwood_bark",
        label: "Giant Redwood Bark",
    },
    BlockTextureLayerInfo {
        layer: 39,
        key: "red_sand",
        label: "Red Mesa Sand",
    },
    BlockTextureLayerInfo {
        layer: 40,
        key: "volcanic_basalt",
        label: "Volcanic Basalt",
    },
    BlockTextureLayerInfo {
        layer: 41,
        key: "mud_peat",
        label: "Bayou Peat Mud",
    },
    BlockTextureLayerInfo {
        layer: 42,
        key: "lavender_turf",
        label: "Lavender Turf (Biome/Season Tinted)",
    },
    BlockTextureLayerInfo {
        layer: 43,
        key: "pine_leaves",
        label: "Pine Needles",
    },
    BlockTextureLayerInfo {
        layer: 44,
        key: "maple_leaves",
        label: "Maple Canopy (Biome/Season Tinted)",
    },
    BlockTextureLayerInfo {
        layer: 60,
        key: "aether_torch",
        label: "Aether Torch",
    },
    BlockTextureLayerInfo {
        layer: 61,
        key: "brass_lantern",
        label: "Brass Storm Lantern",
    },
    BlockTextureLayerInfo {
        layer: 62,
        key: "copper_ore",
        label: "Copper Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 63,
        key: "zinc_ore",
        label: "Zinc Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 64,
        key: "coal_seam",
        label: "Aether Coal Seam",
    },
    BlockTextureLayerInfo {
        layer: 65,
        key: "iron_ore",
        label: "Iron Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 66,
        key: "gold_ore",
        label: "Gold Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 67,
        key: "aetherium_ore",
        label: "Aetherium Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 68,
        key: "storm_reed",
        label: "Storm Reed",
    },
    BlockTextureLayerInfo {
        layer: 69,
        key: "frost_berry_bush",
        label: "Frost Berry Bush",
    },
    BlockTextureLayerInfo {
        layer: 70,
        key: "workbench",
        label: "Workbench",
    },
    BlockTextureLayerInfo {
        layer: 71,
        key: "millstone",
        label: "Millstone",
    },
    BlockTextureLayerInfo {
        layer: 72,
        key: "loom",
        label: "Loom",
    },
    BlockTextureLayerInfo {
        layer: 73,
        key: "mixer_vat",
        label: "Mixer Vat",
    },
    BlockTextureLayerInfo {
        layer: 74,
        key: "arc_furnace",
        label: "Arc Furnace",
    },
    BlockTextureLayerInfo {
        layer: 75,
        key: "ice",
        label: "Glacial Ice",
    },
    BlockTextureLayerInfo {
        layer: 76,
        key: "timber_sapling",
        label: "Timber Sapling",
    },
    BlockTextureLayerInfo {
        layer: 77,
        key: "cherry_sapling",
        label: "Cherry Sapling",
    },
    BlockTextureLayerInfo {
        layer: 78,
        key: "pine_sapling",
        label: "Pine Sapling",
    },
    BlockTextureLayerInfo {
        layer: 79,
        key: "maple_sapling",
        label: "Maple Sapling",
    },
    BlockTextureLayerInfo {
        layer: 80,
        key: "redwood_sapling",
        label: "Redwood Sapling",
    },
    BlockTextureLayerInfo {
        layer: 81,
        key: "aetherbloom",
        label: "Azure Aetherbloom",
    },
    BlockTextureLayerInfo {
        layer: 82,
        key: "sunblossom",
        label: "Golden Sunblossom",
    },
    BlockTextureLayerInfo {
        layer: 83,
        key: "meadow_grass",
        label: "Meadow Grass Tuft (Season Tinted)",
    },
    BlockTextureLayerInfo {
        layer: 84,
        key: "forest_fern",
        label: "Emerald Forest Fern",
    },
    BlockTextureLayerInfo {
        layer: 85,
        key: "crimson_rose",
        label: "Crimson Wildrose",
    },
    BlockTextureLayerInfo {
        layer: 86,
        key: "lavender_sprig",
        label: "Aether Lavender",
    },
    BlockTextureLayerInfo {
        layer: 87,
        key: "meadow_shrub",
        label: "Wild Leafy Shrub (Season Tinted)",
    },
    BlockTextureLayerInfo {
        layer: 88,
        key: "desert_sage",
        label: "Arid Sagebrush",
    },
    BlockTextureLayerInfo {
        layer: 89,
        key: "prickly_pear",
        label: "Flowering Prickly Pear",
    },
    BlockTextureLayerInfo {
        layer: 90,
        key: "lumina_mushroom",
        label: "Lumina Cap Mushroom",
    },
    BlockTextureLayerInfo {
        layer: 91,
        key: "crimson_toadstool",
        label: "Crimson Toadstool",
    },
    BlockTextureLayerInfo {
        layer: 92,
        key: "flame_hibiscus",
        label: "Flame Hibiscus",
    },
    BlockTextureLayerInfo {
        layer: 93,
        key: "dripstone",
        label: "Karst Dripstone",
    },
    BlockTextureLayerInfo {
        layer: 94,
        key: "dripstone_spire",
        label: "Dripstone Spire",
    },
    BlockTextureLayerInfo {
        layer: 95,
        key: "magma_crust",
        label: "Magma Basalt",
    },
    BlockTextureLayerInfo {
        layer: 96,
        key: "mycelium_turf",
        label: "Lumina Mycelium",
    },
    BlockTextureLayerInfo {
        layer: 97,
        key: "glow_vine",
        label: "Hanging Glow Vine",
    },
    BlockTextureLayerInfo {
        layer: 98,
        key: "amber_resin",
        label: "Fossil Amber",
    },
    BlockTextureLayerInfo {
        layer: 99,
        key: "salt_crystal",
        label: "Halite Salt",
    },
    BlockTextureLayerInfo {
        layer: 100,
        key: "obsidian_glass",
        label: "Abyssal Obsidian",
    },
    BlockTextureLayerInfo {
        layer: 101,
        key: "glow_lichen",
        label: "Bioluminescent Coral",
    },
    BlockTextureLayerInfo {
        layer: 102,
        key: "carved_sandstone",
        label: "Ochre Sandstone",
    },
    BlockTextureLayerInfo {
        layer: 103,
        key: "sulfur_crust",
        label: "Sulfur Crust",
    },
    BlockTextureLayerInfo {
        layer: 104,
        key: "tin_ore",
        label: "Tin Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 105,
        key: "silver_ore",
        label: "Silver Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 106,
        key: "lead_ore",
        label: "Lead Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 107,
        key: "aluminum_ore",
        label: "Bauxite Ore Vein",
    },
    BlockTextureLayerInfo {
        layer: 108,
        key: "refractory_brick",
        label: "Refractory Brick",
    },
    BlockTextureLayerInfo {
        layer: 109,
        key: "crucible_core",
        label: "Crucible Core",
    },
    BlockTextureLayerInfo {
        layer: 110,
        key: "crude_oil",
        label: "Crude Rock Oil",
    },
    BlockTextureLayerInfo {
        layer: 111,
        key: "tar_shale",
        label: "Oil-Bearing Tar Shale",
    },
    BlockTextureLayerInfo {
        layer: 112,
        key: "lava",
        label: "Molten Lava",
    },
    BlockTextureLayerInfo {
        layer: 113,
        key: "kelp_frond",
        label: "Aether Kelp",
    },
    BlockTextureLayerInfo {
        layer: 114,
        key: "seagrass_tuft",
        label: "Sea Meadow Grass",
    },
    BlockTextureLayerInfo {
        layer: 115,
        key: "prism_coral",
        label: "Prism Coral",
    },
    BlockTextureLayerInfo {
        layer: 116,
        key: "abyssal_anemone",
        label: "Abyssal Sea-Anemone",
    },
    BlockTextureLayerInfo {
        layer: 117,
        key: "lotus_pad",
        label: "Sun-Lotus Pad",
    },
    BlockTextureLayerInfo {
        layer: 118,
        key: "thermal_vent",
        label: "Hydrothermal Vent",
    },
    BlockTextureLayerInfo {
        layer: 119,
        key: "mantletite",
        label: "Mantletite",
    },
    BlockTextureLayerInfo {
        layer: 120,
        key: "aether_crystal_spire",
        label: "Aether Crystal Spire",
    },
    BlockTextureLayerInfo {
        layer: 121,
        key: "aether_crystal_cluster",
        label: "Prismatic Crystal Cluster",
    },
    BlockTextureLayerInfo {
        layer: 122,
        key: "solar_aether_crystal",
        label: "Helios Amber Crystal",
    },
    BlockTextureLayerInfo {
        layer: 123,
        key: "void_aether_crystal",
        label: "Umbral Violet Crystal",
    },
    BlockTextureLayerInfo {
        layer: 124,
        key: "ferrocrete",
        label: "Weathered Ferrocrete",
    },
    BlockTextureLayerInfo {
        layer: 125,
        key: "precursor_alloy",
        label: "Precursor Alloy Girder",
    },
    BlockTextureLayerInfo {
        layer: 126,
        key: "arcology_glass",
        label: "Arcology Curtain Glass",
    },
    BlockTextureLayerInfo {
        layer: 127,
        key: "surge_conduit",
        label: "Surge-Fused Conduit",
    },
    BlockTextureLayerInfo {
        layer: 128,
        key: "precursor_paving",
        label: "Cracked Plaza Paving",
    },
];

/// Resolves a texture layer key (numeric index, `"key"`, or `"aetherwork:key"`) to an atlas layer index.
pub fn layer_for_key(key: &str) -> Option<u32> {
    if let Ok(num) = key.trim().parse::<u32>() {
        if (num as usize) < MAX_ATLAS_LAYERS {
            return Some(num);
        }
    }
    let norm = key.trim().to_ascii_lowercase();
    let stem = norm.strip_prefix("aetherwork:").unwrap_or(&norm);
    BLOCK_TEXTURE_LAYERS
        .iter()
        .find(|info| info.key == stem)
        .map(|info| info.layer)
}

/// JSON manifest schema (`textures.json`, `pack.json`, or `manifest.json`) for a texture pack.

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TexturePackManifest {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub layers: HashMap<String, String>,
}

/// Assembled uniform-resolution RGBA texture array ready for GPU upload.
#[derive(Debug, Clone)]
pub struct BlockTextureAtlas {
    pub tile_width: u32,
    pub tile_height: u32,
    pub layer_count: u32,
    pub pixels: Vec<u8>,
}

impl BlockTextureAtlas {
    /// Builds the procedural 16x16 built-in atlas (zero disk I/O).
    pub fn build_builtin() -> Self {
        let tile_w = BASE_TILE_SIZE;
        let tile_h = BASE_TILE_SIZE;
        let layer_bytes = (tile_w as usize) * (tile_h as usize) * 4;
        let mut pixels = Vec::with_capacity(MAX_ATLAS_LAYERS * layer_bytes);
        for layer in 0..(MAX_ATLAS_LAYERS as u32) {
            let base = generate_base_tile(layer);
            pixels.extend_from_slice(&base.data);
        }
        Self {
            tile_width: tile_w,
            tile_height: tile_h,
            layer_count: MAX_ATLAS_LAYERS as u32,
            pixels,
        }
    }

    /// Loads PNG overrides from a pack directory (such as `assets/packs/aetherwork_base`),
    /// falling back to procedural tiles for any missing layers.
    pub fn load_from_pack_dir(pack_dir: &Path) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let mut layer_paths: HashMap<u32, PathBuf> = HashMap::new();

        for manifest_name in ["textures.json", "pack.json", "manifest.json"] {
            let p = pack_dir.join(manifest_name);
            if let Ok(raw) = fs::read_to_string(&p) {
                if let Ok(man) = serde_json::from_str::<TexturePackManifest>(&raw) {
                    for (k, rel) in man.layers {
                        if let Some(layer) = layer_for_key(&k) {
                            let full = pack_dir.join(rel);
                            if full.is_file() {
                                layer_paths.insert(layer, full);
                            }
                        }
                    }
                }
            }
        }
        let tex_dir = pack_dir.join("textures");
        if tex_dir.is_dir() {
            for info in BLOCK_TEXTURE_LAYERS {
                let candidate = tex_dir.join(format!("{}.png", info.key));
                if candidate.is_file() {
                    layer_paths.entry(info.layer).or_insert(candidate);
                }
            }
        }

        let mut decoded: HashMap<u32, RgbaImage> = HashMap::new();
        let mut target_dim = BASE_TILE_SIZE;
        for (&layer, path) in &layer_paths {
            if (layer as usize) >= MAX_ATLAS_LAYERS {
                continue;
            }
            match image::open(path) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let longest = w.max(h).clamp(8, MAX_TILE_SIZE);
                    target_dim = target_dim.max(longest);
                    if let Ok(r) = RgbaImage::from_rgba(w, h, rgba.into_raw()) {
                        decoded.insert(layer, r);
                    }
                }
                Err(e) => warnings.push(format!("{} (layer {layer}): {e}", path.display())),
            }
        }
        if let Some(flow_img) = decoded.get(&24).cloned() {
            for l in 25..=30 {
                decoded.entry(l).or_insert_with(|| flow_img.clone());
            }
        }

        let tile_w = target_dim;
        let tile_h = target_dim;
        let layer_bytes = (tile_w as usize) * (tile_h as usize) * 4;
        let mut pixels = Vec::with_capacity(MAX_ATLAS_LAYERS * layer_bytes);
        for layer in 0..(MAX_ATLAS_LAYERS as u32) {
            let tile = if let Some(custom) = decoded.get(&layer) {
                custom.resize_nearest(tile_w, tile_h)
            } else {
                generate_base_tile(layer).resize_nearest(tile_w, tile_h)
            };
            pixels.extend_from_slice(&tile.data);
        }

        (
            Self {
                tile_width: tile_w,
                tile_height: tile_h,
                layer_count: MAX_ATLAS_LAYERS as u32,
                pixels,
            },
            warnings,
        )
    }
}

/// Deterministic 2D integer-coordinate hash returning a float in `[0.0, 1.0]` for tile synthesis.
#[inline]
fn tile_hash(x: u32, y: u32, salt: u32) -> f32 {
    let mut n = x
        .wrapping_mul(374_761_393)
        .wrapping_add(y.wrapping_mul(668_265_263))
        .wrapping_add(salt.wrapping_mul(1_442_695_041));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    let bits = (n ^ (n >> 16)) & 0x00ff_ffff;
    (bits as f32) / 16_777_215.0
}

#[inline]
fn rgb_u8(r: f32, g: f32, b: f32, a: f32) -> [u8; 4] {
    [
        (r.clamp(0.0, 1.0) * 255.0).round() as u8,
        (g.clamp(0.0, 1.0) * 255.0).round() as u8,
        (b.clamp(0.0, 1.0) * 255.0).round() as u8,
        (a.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * k,
        a[1] + (b[1] - a[1]) * k,
        a[2] + (b[2] - a[2]) * k,
    ]
}

/// Generates the built-in 16×16 procedural painterly-toon RGBA tile for atlas `layer`.
pub fn generate_base_tile(layer: u32) -> RgbaImage {
    let w = BASE_TILE_SIZE;
    let h = BASE_TILE_SIZE;
    let mut data = Vec::with_capacity((w * h * 4) as usize);

    for y in 0..h {
        for x in 0..w {
            let edge = x == 0 || y == 0 || x == w - 1 || y == h - 1;
            let top_highlight = y == 0 || x == 0;
            let bot_shadow = y == h - 1 || x == w - 1;
            let n = tile_hash(x, y, layer);
            let coarse = tile_hash(x / 2, y / 2, layer + 101);
            let px = match layer {
                // Storm-Hardened Slate: crisp layered slate blocks
                1 => {
                    let seam = (y % 8 == 0) || ((x + (y / 8) * 6) % 16 == 0);
                    let mut c = lerp3([0.33, 0.38, 0.45], [0.43, 0.48, 0.56], coarse);
                    if seam {
                        c = [c[0] * 0.80, c[1] * 0.82, c[2] * 0.85];
                    } else if top_highlight {
                        c = [c[0] + 0.05, c[1] + 0.05, c[2] + 0.06];
                    }
                    rgb_u8(
                        c[0] + (n - 0.5) * 0.04,
                        c[1] + (n - 0.5) * 0.04,
                        c[2] + (n - 0.5) * 0.04,
                        1.0,
                    )
                }
                // Rich Loam
                2 => {
                    let pebble = n > 0.86;
                    let c = if pebble {
                        [0.37, 0.25, 0.17]
                    } else {
                        lerp3([0.41, 0.28, 0.19], [0.51, 0.36, 0.24], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Meadow Turf (Neutral patterned overlay so biome + season colors stay faithful)
                3 => {
                    let blade = ((x + y * 3) % 5 == 0) || n > 0.72;
                    let v = if blade {
                        0.98
                    } else if coarse > 0.55 {
                        0.90
                    } else {
                        0.82
                    };
                    rgb_u8(v, v, v, 1.0)
                }
                // Brass Casing
                4 => {
                    let rivet = (x == 2 || x == 13) && (y == 2 || y == 13);
                    let mut c = lerp3([0.74, 0.56, 0.23], [0.87, 0.69, 0.31], coarse);
                    if rivet {
                        c = [0.97, 0.86, 0.50];
                    } else if edge {
                        c = [0.60, 0.44, 0.18];
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Copper Coil
                5 => {
                    let ring = y % 3 == 0;
                    let c = if ring {
                        [0.58, 0.28, 0.15]
                    } else {
                        lerp3([0.74, 0.38, 0.20], [0.88, 0.52, 0.30], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Aether Glass (translucent sea-glass pane with kiln bubbles, hairline flaw, and painted rim)
                6 => {
                    let inner_rim = x == 1 || y == 1 || x == w - 2 || y == h - 2;
                    let diag_glint =
                        (x + y == 5) || (x + y == 21) || ((x + y == 6) && (2..=5).contains(&x));
                    let bubble = (x == 4 && y == 9)
                        || (x == 5 && y == 9)
                        || (x == 11 && y == 4)
                        || (x == 9 && y == 12);
                    let hairline_flaw = (x == 11 && y == 11)
                        || (x == 12 && y == 12)
                        || (x == 13 && y == 12)
                        || (x == 13 && y == 13);
                    let (mut c, mut alpha) = if edge {
                        ([0.30, 0.68, 0.82], 0.80_f32)
                    } else if hairline_flaw {
                        ([0.80, 0.94, 0.99], 0.54)
                    } else if bubble {
                        ([0.88, 0.98, 1.00], 0.50)
                    } else if diag_glint {
                        ([0.86, 0.97, 1.00], 0.42)
                    } else if inner_rim {
                        ([0.52, 0.86, 0.95], 0.34)
                    } else {
                        let wavy = (((x as f32) * 0.7 + (y as f32) * 0.45).sin() * 0.5 + 0.5) * 0.5
                            + coarse * 0.5;
                        (
                            lerp3([0.52, 0.86, 0.96], [0.68, 0.93, 0.99], wavy),
                            0.16 + wavy * 0.08,
                        )
                    };
                    if bot_shadow && edge {
                        c = [c[0] * 0.86, c[1] * 0.90, c[2] * 0.95];
                        alpha = (alpha + 0.06).min(0.92);
                    }
                    rgb_u8(c[0], c[1], c[2], alpha)
                }
                // Still / Flowing / River Water (clean stylized ripple texels)
                7 | 24..=31 => {
                    let is_river = layer == 31;
                    let wave = (((x as f32 * 0.65) + (y as f32 * 0.45)).sin() * 0.5 + 0.5) * 0.7
                        + coarse * 0.3;
                    let base = if is_river {
                        lerp3([0.12, 0.52, 0.76], [0.34, 0.76, 0.90], wave)
                    } else {
                        lerp3([0.08, 0.38, 0.64], [0.22, 0.62, 0.84], wave)
                    };
                    rgb_u8(base[0], base[1], base[2], 1.0)
                }
                // Sun Wheat
                8 => {
                    let stalk = x % 3 == 1;
                    let c = if stalk {
                        lerp3([0.94, 0.80, 0.25], [0.99, 0.90, 0.42], n)
                    } else {
                        [0.74, 0.58, 0.16]
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Player / Beacon / Force Field / Kin / Machinery / Sprout
                9 => rgb_u8(0.92, 0.34 + n * 0.08, 0.46 + n * 0.08, 1.0),
                10 => rgb_u8(0.34, 0.86 + n * 0.10, 0.96, 1.0),
                11 => rgb_u8(0.94, 0.54 + coarse * 0.10, 0.24, 1.0),
                12 => rgb_u8(
                    0.48 + coarse * 0.10,
                    0.56 + coarse * 0.08,
                    0.68 + coarse * 0.08,
                    1.0,
                ),
                13 => {
                    let mut c = lerp3([0.62, 0.68, 0.76], [0.76, 0.80, 0.86], coarse);
                    if edge {
                        c = [0.48, 0.54, 0.62];
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                14 => rgb_u8(0.24 + n * 0.08, 0.94, 0.88, 1.0),
                15 => rgb_u8(0.32 + n * 0.08, 0.74 + coarse * 0.08, 0.28, 1.0),
                // Timber Log (vertical bark grooves)
                16 => {
                    let groove = x % 4 == 0;
                    let c = if groove {
                        [0.27, 0.18, 0.11]
                    } else {
                        lerp3(
                            [0.36, 0.24, 0.15],
                            [0.46, 0.31, 0.19],
                            tile_hash(x, y / 2, 16),
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Tree Leaves (neutral dappled foliage tile with crisp sky-peeking gaps)
                17 => {
                    let gap =
                        n < 0.17 && coarse < 0.68 && !((x == 0 || x == 15) && (y == 0 || y == 15));
                    if gap {
                        rgb_u8(0.68, 0.68, 0.68, 0.0)
                    } else {
                        let vein = (x + y) % 5 == 0;
                        let v = if vein || coarse > 0.70 {
                            1.00
                        } else if n < 0.30 {
                            0.76
                        } else {
                            0.88
                        };
                        rgb_u8(v, v, v, 1.0)
                    }
                }
                // Snow Layer & Drift
                18 | 19 => {
                    let sparkle = n > 0.90;
                    let c = if sparkle {
                        [0.99, 1.00, 1.00]
                    } else if layer == 18 {
                        lerp3([0.90, 0.94, 0.99], [0.96, 0.98, 1.00], coarse)
                    } else {
                        lerp3([0.85, 0.91, 0.98], [0.94, 0.97, 1.00], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Desert Sand
                20 => {
                    let ripple = ((x + y * 2) % 6 == 0) as u8;
                    let mut c = lerp3([0.85, 0.72, 0.44], [0.92, 0.81, 0.54], coarse);
                    if ripple == 1 {
                        c = [c[0] + 0.04, c[1] + 0.03, c[2] + 0.02];
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Tropical Turf
                21 => {
                    let frond = (x * 2 + y) % 5 == 0;
                    let c = if frond {
                        [0.24, 0.76, 0.40]
                    } else {
                        lerp3([0.14, 0.60, 0.29], [0.20, 0.70, 0.36], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Permafrost Turf
                22 => {
                    let ice_fleck = n > 0.82;
                    let c = if ice_fleck {
                        [0.78, 0.86, 0.94]
                    } else {
                        lerp3([0.54, 0.64, 0.73], [0.66, 0.76, 0.84], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Timber Plank
                23 => {
                    let plank_seam = y % 4 == 0;
                    let join = (y / 4 % 2 == 0 && x == 7) || (y / 4 % 2 == 1 && x == 13);
                    let mut c = lerp3(
                        [0.64, 0.45, 0.25],
                        [0.76, 0.56, 0.33],
                        tile_hash(x / 2, y / 4, 23),
                    );
                    if plank_seam || join {
                        c = [0.46, 0.31, 0.17];
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Cavern Moss
                32 => {
                    let tuft = n > 0.74;
                    let c = if tuft {
                        [0.26, 0.62, 0.30]
                    } else {
                        lerp3([0.11, 0.36, 0.19], [0.19, 0.50, 0.25], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Glowing Aether Crystal (semi-translucent faceted mineral with milky inclusions & glowing core)
                33 => {
                    let inner_rim = x == 1 || y == 1 || x == w - 2 || y == h - 2;
                    let facet_ridge = ((x + y) % 6 == 0)
                        || ((x as i32 - y as i32).abs() == 4 && (2..=13).contains(&y));
                    let core = (5..=10).contains(&x)
                        && (4..=11).contains(&y)
                        && (coarse > 0.38 || n > 0.48);
                    let inclusion = (x == 3 && y == 11)
                        || (x == 4 && y == 10)
                        || (x == 11 && y == 5)
                        || (x == 12 && y == 6);
                    let (c, alpha) = if edge {
                        ([0.22, 0.76, 0.90], 0.84_f32)
                    } else if core {
                        (lerp3([0.62, 0.98, 1.00], [0.88, 1.00, 1.00], n), 0.90)
                    } else if inclusion {
                        ([0.84, 0.97, 1.00], 0.82)
                    } else if facet_ridge {
                        ([0.52, 0.95, 0.99], 0.76)
                    } else if inner_rim {
                        ([0.34, 0.88, 0.96], 0.68)
                    } else {
                        (
                            lerp3([0.18, 0.76, 0.90], [0.34, 0.92, 0.98], coarse),
                            0.56 + n * 0.12,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], alpha)
                }
                // Wet River Gravel
                34 => {
                    let pebble = (x / 2 + y / 2 + (n * 3.0) as u32) % 3 == 0;
                    let c = if pebble {
                        [0.48, 0.46, 0.42]
                    } else {
                        lerp3([0.28, 0.31, 0.35], [0.40, 0.39, 0.38], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Desert Cactus (ribbed stripes + pale spines)
                35 => {
                    let rib = x % 4 == 0;
                    let spine = (x % 4 == 2) && (y % 4 == 1);
                    let c = if spine {
                        [0.86, 0.90, 0.64]
                    } else if rib {
                        [0.14, 0.40, 0.16]
                    } else {
                        lerp3([0.20, 0.54, 0.22], [0.27, 0.64, 0.28], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Bamboo Culm (vertical stalk + horizontal node joints)
                36 => {
                    let joint = y == 0 || y == 8;
                    let shine = x == 5 || x == 6;
                    let c = if joint {
                        [0.28, 0.52, 0.16]
                    } else if shine {
                        [0.54, 0.84, 0.34]
                    } else {
                        lerp3([0.36, 0.68, 0.22], [0.44, 0.76, 0.28], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Cherry Blossom Canopy (dappled blossom clusters with airy gaps)
                37 => {
                    let gap = n < 0.16 && coarse < 0.66;
                    if gap {
                        rgb_u8(0.86, 0.54, 0.70, 0.0)
                    } else {
                        let petal = n > 0.68;
                        let c = if petal {
                            [0.99, 0.84, 0.92]
                        } else {
                            lerp3([0.89, 0.54, 0.71], [0.96, 0.72, 0.84], coarse)
                        };
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    }
                }
                // Giant Redwood Bark
                38 => {
                    let ridge = x % 3 == 0;
                    let c = if ridge {
                        [0.34, 0.14, 0.09]
                    } else {
                        lerp3(
                            [0.46, 0.20, 0.14],
                            [0.56, 0.26, 0.17],
                            tile_hash(x, y / 2, 38),
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Red Mesa Sand (terracotta strata bands)
                39 => {
                    let strata = (y / 3) % 2 == 0;
                    let c = if strata {
                        lerp3([0.74, 0.35, 0.20], [0.82, 0.42, 0.25], coarse)
                    } else {
                        lerp3([0.66, 0.30, 0.17], [0.76, 0.38, 0.22], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Volcanic Basalt
                40 => {
                    let crack = ((x + y * 2) % 7 == 0) && n > 0.35;
                    let c = if crack {
                        [0.10, 0.11, 0.13]
                    } else {
                        lerp3([0.16, 0.17, 0.21], [0.25, 0.25, 0.29], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Bayou Peat Mud
                41 => {
                    let c = lerp3([0.20, 0.17, 0.13], [0.29, 0.25, 0.18], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Lavender Fields Turf (neutral base + subtle blossom flecks)
                42 => {
                    let v = if n > 0.72 {
                        0.98
                    } else if coarse > 0.5 {
                        0.90
                    } else {
                        0.84
                    };
                    rgb_u8(v, v, v, 1.0)
                }
                // Pine Needles (dense conifer sprigs with subtle needle gaps)
                43 => {
                    let gap = n < 0.14 && coarse < 0.62 && (x + y) % 2 == 1;
                    if gap {
                        rgb_u8(0.10, 0.30, 0.19, 0.0)
                    } else {
                        let tip = n > 0.75;
                        let c = if tip {
                            [0.20, 0.48, 0.29]
                        } else {
                            lerp3([0.10, 0.32, 0.20], [0.16, 0.42, 0.26], coarse)
                        };
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    }
                }
                // Autumn Maple Canopy (neutral patterned tile tinted by season, with dappled leaf gaps)
                44 => {
                    let gap = n < 0.17 && coarse < 0.66;
                    if gap {
                        rgb_u8(0.76, 0.76, 0.76, 0.0)
                    } else {
                        let v = if n > 0.72 {
                            1.0
                        } else if coarse > 0.45 {
                            0.91
                        } else {
                            0.80
                        };
                        rgb_u8(v, v, v, 1.0)
                    }
                }
                // === Creature & Kin Anatomy Atlas Layers (45..=59) ===
                // 45: Ember Fur / Flame Coat
                45 => {
                    let c = lerp3([0.82, 0.25, 0.12], [0.96, 0.46, 0.16], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 46: Volt Gold
                46 => {
                    let c = lerp3([0.88, 0.68, 0.12], [0.99, 0.86, 0.24], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 47: Deep Tide Blue
                47 => {
                    let c = lerp3([0.11, 0.36, 0.68], [0.22, 0.56, 0.86], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 48: Cream Belly / Ivory Horn / Bone
                48 => {
                    let c = lerp3([0.86, 0.82, 0.72], [0.96, 0.93, 0.84], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 49: Obsidian Pupil / Claw / Dark Chitin
                49 => {
                    let c = lerp3([0.08, 0.09, 0.12], [0.16, 0.17, 0.22], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 50: Crimson Aggro Eye / Crest
                50 => {
                    let c = lerp3([0.86, 0.10, 0.16], [1.0, 0.28, 0.28], n);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 51: Sky Feather White
                51 => {
                    let c = lerp3([0.82, 0.88, 0.94], [0.96, 0.98, 1.0], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 52: Violet Aether / Mystic Glow
                52 => {
                    let c = lerp3([0.46, 0.24, 0.78], [0.66, 0.42, 0.96], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 53: Terracotta Stone / Desert Chitin
                53 => {
                    let c = lerp3([0.52, 0.30, 0.18], [0.72, 0.44, 0.26], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 54: Coral / Blossom Pink
                54 => {
                    let c = lerp3([0.84, 0.36, 0.56], [0.97, 0.58, 0.74], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 55: Emerald Leaf / Scale
                55 => {
                    let c = lerp3([0.12, 0.48, 0.22], [0.22, 0.70, 0.34], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 56: Glacier Ice Crystal
                56 => {
                    let c = lerp3([0.44, 0.78, 0.94], [0.72, 0.92, 1.0], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 57: Aqua Fin / Teal Belly
                57 => {
                    let c = lerp3([0.20, 0.64, 0.60], [0.36, 0.82, 0.76], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 58: Dark Slate Carapace / Armor
                58 => {
                    let c = lerp3([0.24, 0.28, 0.35], [0.38, 0.43, 0.52], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 59: Shadow Plum
                59 => {
                    let c = lerp3([0.18, 0.11, 0.26], [0.30, 0.18, 0.42], coarse);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 60: Aether Torch Ember / Flame Head
                60 => {
                    let dx = (x as f32 - 7.5).abs();
                    let dy = (y as f32 - 7.5).abs();
                    let core = dx <= 2.5 && dy <= 2.5;
                    let mid = dx <= 5.0 && dy <= 5.0;
                    let c = if core {
                        [1.00, 0.96, 0.78]
                    } else if mid {
                        lerp3([1.00, 0.72, 0.20], [1.00, 0.88, 0.42], n)
                    } else {
                        lerp3([0.82, 0.34, 0.10], [0.96, 0.52, 0.14], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 61: Brass Storm Lantern Translucent Warm Glass Pane & Brass Cage
                61 => {
                    let rim = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let cross = (x == 7 || x == 8) && (2..=13).contains(&y);
                    let corner_soot = (x <= 3 || x >= 12) && (y <= 3 || y >= 12);
                    let glint = (x + y == 7) || (x + y == 22);
                    let core = (4..=11).contains(&x) && (4..=11).contains(&y);
                    if rim {
                        let c = lerp3([0.62, 0.45, 0.18], [0.78, 0.58, 0.24], coarse);
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    } else if cross {
                        rgb_u8(0.48, 0.34, 0.14, 1.0)
                    } else if glint {
                        rgb_u8(1.00, 0.97, 0.84, 0.76)
                    } else if core {
                        let c = lerp3([1.00, 0.90, 0.56], [1.00, 0.97, 0.82], n);
                        rgb_u8(c[0], c[1], c[2], 0.48 + n * 0.10)
                    } else if corner_soot {
                        let c = lerp3([0.84, 0.58, 0.22], [0.94, 0.72, 0.32], coarse);
                        rgb_u8(c[0], c[1], c[2], 0.72)
                    } else {
                        let c = lerp3([0.96, 0.72, 0.26], [1.00, 0.84, 0.42], coarse);
                        rgb_u8(c[0], c[1], c[2], 0.54 + coarse * 0.10)
                    }
                }
                // 62: Copper Ore Vein
                62 => {
                    let vein = ((x * 3 + y * 5) % 11 <= 2 && n > 0.35)
                        || (((3..=6).contains(&x) && (4..=7).contains(&y)) && coarse > 0.42)
                        || (((9..=12).contains(&x) && (9..=13).contains(&y)) && n > 0.32);
                    let patina = vein && n > 0.76;
                    let mut c = lerp3([0.33, 0.37, 0.44], [0.42, 0.47, 0.55], coarse);
                    if patina {
                        c = [0.24, 0.68, 0.56];
                    } else if vein {
                        c = lerp3([0.74, 0.38, 0.18], [0.92, 0.54, 0.28], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 63: Zinc Ore Vein
                63 => {
                    let vein = ((x * 5 + y * 3) % 13 <= 2 && n > 0.30)
                        || (((4..=7).contains(&x) && (8..=11).contains(&y)) && n > 0.36)
                        || (((10..=13).contains(&x) && (3..=6).contains(&y)) && coarse > 0.44);
                    let mut c = lerp3([0.33, 0.37, 0.44], [0.42, 0.47, 0.55], coarse);
                    if vein {
                        c = lerp3([0.52, 0.68, 0.74], [0.76, 0.88, 0.92], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 64: Aether Coal Seam
                64 => {
                    let coal = (((4..=6).contains(&y) && (2..=13).contains(&x)) && n > 0.25)
                        || (((10..=13).contains(&y) && (3..=11).contains(&x)) && coarse > 0.30)
                        || n > 0.82;
                    let glint = coal && n > 0.78;
                    let mut c = lerp3([0.32, 0.36, 0.42], [0.40, 0.44, 0.50], coarse);
                    if glint {
                        c = [0.26, 0.30, 0.36];
                    } else if coal {
                        c = lerp3([0.09, 0.10, 0.12], [0.16, 0.17, 0.21], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 65: Iron Ore Vein
                65 => {
                    let vein = ((x * 4 + y * 7) % 12 <= 2 && n > 0.32)
                        || (((2..=6).contains(&x) && (3..=6).contains(&y)) && coarse > 0.40)
                        || (((8..=13).contains(&x) && (9..=12).contains(&y)) && n > 0.36);
                    let spec = vein && n > 0.72;
                    let mut c = lerp3([0.34, 0.38, 0.44], [0.43, 0.47, 0.54], coarse);
                    if spec {
                        c = [0.78, 0.72, 0.68];
                    } else if vein {
                        c = lerp3([0.56, 0.34, 0.28], [0.72, 0.48, 0.40], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 66: Gold Ore Vein
                66 => {
                    let vein = ((x * 7 + y * 3) % 13 <= 2 && n > 0.38)
                        || (((4..=6).contains(&x) && (4..=7).contains(&y)) && n > 0.35)
                        || (((10..=12).contains(&x) && (10..=12).contains(&y)) && coarse > 0.45);
                    let mut c = lerp3([0.32, 0.36, 0.43], [0.42, 0.46, 0.53], coarse);
                    if vein {
                        c = lerp3([0.86, 0.66, 0.14], [1.00, 0.90, 0.40], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 104: Tin Ore Vein (cassiterite pale silver-grey pockets)
                104 => {
                    let vein = ((x * 6 + y * 5) % 13 <= 2 && n > 0.32)
                        || (((3..=6).contains(&x) && (5..=8).contains(&y)) && n > 0.34)
                        || (((9..=13).contains(&x) && (10..=13).contains(&y)) && coarse > 0.42);
                    let mut c = lerp3([0.34, 0.37, 0.42], [0.43, 0.46, 0.52], coarse);
                    if vein {
                        c = lerp3([0.62, 0.64, 0.68], [0.86, 0.88, 0.90], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 105: Silver Ore Vein (bright cool metallic streaks)
                105 => {
                    let vein = ((x * 7 + y * 4) % 12 <= 2 && n > 0.36)
                        || (((4..=7).contains(&x) && (3..=6).contains(&y)) && coarse > 0.40)
                        || (((9..=13).contains(&x) && (8..=12).contains(&y)) && n > 0.34);
                    let spec = vein && n > 0.74;
                    let mut c = lerp3([0.30, 0.34, 0.42], [0.40, 0.44, 0.52], coarse);
                    if spec {
                        c = [0.96, 0.98, 1.00];
                    } else if vein {
                        c = lerp3([0.70, 0.74, 0.84], [0.88, 0.91, 0.96], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 106: Lead Ore Vein (dark galena blue-grey cubes)
                106 => {
                    let vein = (((2..=5).contains(&x) && (9..=12).contains(&y)) && n > 0.28)
                        || (((8..=12).contains(&x) && (4..=7).contains(&y)) && coarse > 0.36)
                        || ((x * 5 + y * 6) % 14 <= 2 && n > 0.40);
                    let mut c = lerp3([0.33, 0.36, 0.41], [0.42, 0.45, 0.50], coarse);
                    if vein {
                        c = lerp3([0.28, 0.31, 0.38], [0.46, 0.50, 0.58], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 107: Aluminum / Bauxite Ore Vein (warm terracotta-tinted flecks)
                107 => {
                    let vein = ((x * 4 + y * 5) % 11 <= 2 && n > 0.34)
                        || (((3..=7).contains(&x) && (2..=5).contains(&y)) && coarse > 0.38)
                        || (((9..=13).contains(&x) && (9..=13).contains(&y)) && n > 0.36);
                    let fleck = vein && n > 0.68;
                    let mut c = lerp3([0.36, 0.36, 0.40], [0.46, 0.45, 0.49], coarse);
                    if fleck {
                        c = [0.86, 0.90, 0.94];
                    } else if vein {
                        c = lerp3([0.68, 0.56, 0.52], [0.82, 0.72, 0.66], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 108: Refractory Brick (soot-dark kiln firebricks with warm ash mortar)
                108 => {
                    let row = y / 4;
                    let mortar_h = y % 4 == 0;
                    let x_off = if row % 2 == 1 { 4 } else { 0 };
                    let mortar_v = (x + x_off) % 8 == 0;
                    let mut c = lerp3([0.24, 0.21, 0.23], [0.34, 0.29, 0.31], coarse);
                    if mortar_h || mortar_v {
                        c = lerp3([0.42, 0.38, 0.36], [0.48, 0.44, 0.42], n);
                    } else if n > 0.80 {
                        c = [0.38, 0.32, 0.30];
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 109: Crucible Core (reinforced firebrick casing, brass band, glowing molten core)
                109 => {
                    let border = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let brass_band = y == 2 || y == 3 || y == 12 || y == 13;
                    let core_win = (4..=11).contains(&x) && (5..=10).contains(&y);
                    let inner_glow = (5..=10).contains(&x) && (6..=9).contains(&y);
                    let c = if inner_glow {
                        lerp3([0.96, 0.48, 0.14], [1.00, 0.82, 0.28], n)
                    } else if core_win {
                        lerp3([0.52, 0.20, 0.10], [0.76, 0.32, 0.12], coarse)
                    } else if brass_band {
                        lerp3([0.66, 0.50, 0.22], [0.84, 0.68, 0.32], n)
                    } else if border {
                        lerp3([0.18, 0.16, 0.19], [0.24, 0.22, 0.25], coarse)
                    } else {
                        lerp3([0.28, 0.24, 0.26], [0.35, 0.30, 0.32], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 110: Crude Rock Oil (glossy obsidian-black with violet-teal slick highlights)
                110 => {
                    let wave = ((x * 3 + y * 5) % 11) as f32 / 11.0;
                    let slick = wave > 0.72 && n > 0.45;
                    let glint = wave > 0.85 && n > 0.70;
                    let c = if glint {
                        [0.24, 0.34, 0.42]
                    } else if slick {
                        lerp3([0.16, 0.11, 0.24], [0.10, 0.20, 0.28], n)
                    } else {
                        lerp3([0.05, 0.05, 0.07], [0.10, 0.09, 0.13], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 111: Oil-Bearing Tar Shale (dark stratified shale with glistening black oil seams)
                111 => {
                    let strata = (y / 3) % 2 == 0;
                    let seam =
                        (y % 4 == 1 && n > 0.28) || ((x * 5 + y * 3) % 12 <= 1 && coarse > 0.42);
                    let mut c = if strata {
                        lerp3([0.20, 0.21, 0.25], [0.27, 0.28, 0.32], coarse)
                    } else {
                        lerp3([0.16, 0.17, 0.21], [0.23, 0.24, 0.28], coarse)
                    };
                    if seam {
                        c = if n > 0.74 {
                            [0.20, 0.16, 0.28]
                        } else {
                            lerp3([0.06, 0.06, 0.09], [0.11, 0.10, 0.14], n)
                        };
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 112: Molten Lava (incandescent orange-gold rivers across cooling basalt crust)
                112 => {
                    let ribbon = ((x * 5 + y * 7) % 13) as f32 / 13.0;
                    let crust = ribbon < 0.26 && n < 0.55;
                    let hot = ribbon > 0.68 || n > 0.78;
                    let c = if crust {
                        lerp3([0.38, 0.10, 0.04], [0.56, 0.16, 0.05], coarse)
                    } else if hot {
                        lerp3([0.98, 0.64, 0.12], [1.00, 0.88, 0.34], n)
                    } else {
                        lerp3([0.86, 0.26, 0.06], [0.98, 0.46, 0.09], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 113: Aether Kelp (emerald-teal vertical blades + golden air bladders)
                113 => {
                    let stalk = (x as i32 - 8).abs() <= 1;
                    let leaf = ((x + y) % 5 <= 1) && (x as i32 - 8).abs() <= 5;
                    let bladder = (x == 6 && y == 5) || (x == 10 && y == 11);
                    if bladder {
                        rgb_u8(0.86, 0.80, 0.34, 1.0)
                    } else if stalk {
                        let c = lerp3([0.08, 0.36, 0.24], [0.16, 0.54, 0.34], n);
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    } else if leaf {
                        let c = lerp3([0.14, 0.54, 0.36], [0.28, 0.72, 0.48], coarse);
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    } else {
                        [0, 0, 0, 0]
                    }
                }
                // 114: Sea Meadow Grass (clustered swaying teal-emerald blades)
                114 => {
                    let b1 = x == 3 && y >= 5;
                    let b2 = x == 6 && y >= 3;
                    let b3 = x == 9 && y >= 6;
                    let b4 = x == 12 && y >= 4;
                    let tuft = b1 || b2 || b3 || b4 || (y >= 13 && (2..=13).contains(&x));
                    if !tuft {
                        [0, 0, 0, 0]
                    } else {
                        let c = lerp3(
                            [0.14, 0.50, 0.34],
                            [0.34, 0.78, 0.52],
                            1.0 - (y as f32 / 15.0) * 0.65,
                        );
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    }
                }
                // 115: Prism Coral (crystalline rose-gold & reef-teal staghorn branches)
                115 => {
                    let branch = ((6..=9).contains(&x) && y >= 8)
                        || ((3..=7).contains(&x) && (4..=10).contains(&y) && (x + y) % 2 == 0)
                        || ((8..=13).contains(&x) && (3..=9).contains(&y) && (x + 15 - y) % 2 == 0);
                    if !branch {
                        [0, 0, 0, 0]
                    } else {
                        let c = if (x + y) % 4 == 0 {
                            lerp3([0.96, 0.66, 0.76], [0.98, 0.88, 0.52], n)
                        } else {
                            lerp3([0.82, 0.28, 0.44], [0.96, 0.50, 0.62], coarse)
                        };
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    }
                }
                // 116: Abyssal Sea-Anemone (indigo base + glowing cyan-violet crown)
                116 => {
                    let base = y >= 10 && (5..=10).contains(&x);
                    let tent =
                        (3..=10).contains(&y) && (x == 4 || x == 6 || x == 8 || x == 10 || x == 12);
                    if !base && !tent {
                        [0, 0, 0, 0]
                    } else {
                        let c = if base {
                            lerp3([0.16, 0.14, 0.28], [0.28, 0.22, 0.44], coarse)
                        } else if y <= 5 {
                            lerp3([0.36, 0.94, 0.98], [0.76, 0.56, 0.98], n)
                        } else {
                            lerp3([0.18, 0.64, 0.82], [0.34, 0.82, 0.94], n)
                        };
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    }
                }
                // 117: Sun-Lotus Pad (notched emerald disc with pink-gold blossom center)
                117 => {
                    let dx = x as f32 - 7.5;
                    let dy = y as f32 - 7.5;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let notch = dx > 1.2 && dy.abs() < 1.6;
                    if dist > 6.8 || notch {
                        [0, 0, 0, 0]
                    } else {
                        let c = if dist < 2.2 {
                            lerp3([0.96, 0.56, 0.72], [0.98, 0.84, 0.42], n)
                        } else if dist > 5.8 {
                            [0.16, 0.44, 0.22]
                        } else {
                            lerp3([0.20, 0.58, 0.30], [0.34, 0.74, 0.40], coarse)
                        };
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    }
                }
                // 118: Hydrothermal Vent (dark basalt chimney + glowing sulfur/ember mineral seams)
                118 => {
                    let flue = ((5..=10).contains(&x) && (2..=13).contains(&y))
                        && (x == 6 || x == 9 || y % 5 == 0);
                    let sulfur = (x + y * 3) % 11 == 0 && n > 0.42;
                    let ember = y <= 4 && (6..=9).contains(&x) && n > 0.35;
                    let c = if ember {
                        lerp3([0.96, 0.48, 0.14], [1.0, 0.78, 0.26], n)
                    } else if sulfur {
                        lerp3([0.78, 0.74, 0.20], [0.92, 0.88, 0.30], n)
                    } else if flue {
                        lerp3([0.14, 0.12, 0.13], [0.22, 0.18, 0.18], coarse)
                    } else {
                        lerp3([0.22, 0.20, 0.22], [0.36, 0.30, 0.28], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 119: Mantletite (dense tectonic charcoal-violet crust with interlocked plates & mineral flecks)
                119 => {
                    let band = (y + ((x as f32 * 0.4).sin() * 0.8) as u32) % 4;
                    let seam_y = band == 0 && ((x + y * 2) % 5 != 0);
                    let plate_x = (x + (y / 4) * 5) % 8 == 0 && band != 2;
                    let fleck = ((x * 7 + y * 13) % 19 == 0) && n > 0.45;
                    let crack = (x + y * 3) % 13 == 0 && coarse < 0.35;
                    let c = if fleck {
                        lerp3([0.34, 0.31, 0.48], [0.48, 0.44, 0.64], n)
                    } else if seam_y || crack {
                        lerp3([0.06, 0.05, 0.09], [0.10, 0.09, 0.14], n)
                    } else if plate_x {
                        lerp3([0.19, 0.17, 0.25], [0.25, 0.22, 0.32], coarse)
                    } else if band == 1 {
                        lerp3([0.15, 0.14, 0.21], [0.22, 0.20, 0.29], coarse)
                    } else {
                        lerp3([0.10, 0.09, 0.14], [0.16, 0.14, 0.22], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 120: Aether Crystal Spire (crisp ice-cyan faceted needle crystal)
                120 => {
                    let edge = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let core = (x as f32 - 7.5).abs() <= 2.2;
                    let bevel = (x + y * 2) % 7 == 0;
                    let c = if core && n > 0.25 {
                        lerp3([0.74, 0.99, 1.00], [0.94, 1.00, 1.00], n)
                    } else if bevel {
                        lerp3([0.46, 0.94, 1.00], [0.80, 0.99, 1.00], n)
                    } else if edge {
                        lerp3([0.14, 0.58, 0.78], [0.24, 0.76, 0.92], coarse)
                    } else {
                        lerp3([0.22, 0.78, 0.94], [0.44, 0.94, 0.99], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], if edge { 0.92 } else { 0.78 })
                }
                // 121: Prismatic Crystal Cluster (iridescent amethyst-cyan crystal facets)
                121 => {
                    let edge = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let glint = (x * 3 + y * 5) % 11 == 0 && n > 0.35;
                    let violet = ((x / 3 + y / 4) & 1) == 0;
                    let c = if glint {
                        [0.92, 0.98, 1.00]
                    } else if violet {
                        lerp3([0.44, 0.36, 0.88], [0.74, 0.58, 0.98], n)
                    } else {
                        lerp3([0.24, 0.80, 0.94], [0.54, 0.96, 1.00], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], if edge { 0.92 } else { 0.80 })
                }
                // 122: Helios Amber Crystal (warm golden solarpunk crystal)
                122 => {
                    let edge = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let dx = (x as f32 - 7.5).abs();
                    let dy = (y as f32 - 7.5).abs();
                    let core = dx <= 2.8 && dy <= 2.8;
                    let facet = (x + y * 2) % 8 == 0;
                    let c = if core {
                        lerp3([1.00, 0.93, 0.56], [1.00, 0.99, 0.84], n)
                    } else if facet {
                        lerp3([1.00, 0.88, 0.36], [1.00, 0.97, 0.72], n)
                    } else if edge {
                        lerp3([0.74, 0.44, 0.08], [0.88, 0.58, 0.14], coarse)
                    } else {
                        lerp3([0.88, 0.62, 0.16], [0.99, 0.82, 0.28], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], if edge { 0.94 } else { 0.78 })
                }
                // 123: Umbral Violet Crystal (deep royal amethyst crystal with cyan glints)
                123 => {
                    let edge = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let dx = (x as f32 - 7.5).abs();
                    let dy = (y as f32 - 7.5).abs();
                    let core = dx <= 2.5 && dy <= 2.5;
                    let glint = (x * 5 + y * 3) % 13 == 0 && n > 0.42;
                    let c = if glint {
                        [0.72, 0.92, 1.00]
                    } else if core {
                        lerp3([0.72, 0.44, 0.98], [0.90, 0.72, 1.00], n)
                    } else if edge {
                        lerp3([0.24, 0.10, 0.44], [0.38, 0.16, 0.64], coarse)
                    } else {
                        lerp3([0.42, 0.20, 0.72], [0.64, 0.36, 0.92], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], if edge { 0.95 } else { 0.80 })
                }
                // 124: Weathered Ferrocrete (warm pale-grey cast concrete with pour seams, rain streaks, rust flecks & cracks)
                124 => {
                    let seam_y = y == 0 || y == 8;
                    let seam_x = x == 0 && y < 8 || x == 8 && y >= 8;
                    let streak =
                        ((x * 5 + 3) % 7 == 0) && (y < 6 || (8..13).contains(&y)) && n > 0.35;
                    let rust = ((x * 11 + y * 7) % 29 == 0) && coarse > 0.52;
                    let crack =
                        ((4..=7).contains(&x) && y == 11) || (x == 7 && (11..=13).contains(&y));
                    let moss = y >= 14 && (x % 3 == 0) && coarse > 0.48;
                    let c = if rust {
                        lerp3([0.46, 0.30, 0.22], [0.58, 0.38, 0.26], n)
                    } else if moss {
                        lerp3([0.28, 0.44, 0.30], [0.36, 0.54, 0.36], n)
                    } else if seam_y || seam_x || crack {
                        lerp3([0.38, 0.40, 0.40], [0.46, 0.48, 0.47], n)
                    } else if streak {
                        lerp3([0.48, 0.50, 0.49], [0.56, 0.58, 0.57], coarse)
                    } else {
                        lerp3([0.58, 0.60, 0.59], [0.69, 0.70, 0.68], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 125: Precursor Alloy Girder (brushed gunmetal-blue steel plating with recessed beams & corner rivets)
                125 => {
                    let edge = x == 0 || x == 15 || y == 0 || y == 15;
                    let inner_rib = x == 2 || x == 13 || y == 2 || y == 13 || y == 8;
                    let rivet = (x == 3 || x == 12) && (y == 3 || y == 6 || y == 10 || y == 12);
                    let patina = ((x * 3 + y * 5) % 17 == 0) && coarse > 0.58;
                    let c = if patina {
                        lerp3([0.26, 0.40, 0.38], [0.34, 0.48, 0.44], n)
                    } else if rivet {
                        lerp3([0.52, 0.60, 0.66], [0.64, 0.72, 0.76], n)
                    } else if edge {
                        lerp3([0.16, 0.21, 0.25], [0.22, 0.28, 0.32], n)
                    } else if inner_rib {
                        lerp3([0.23, 0.29, 0.34], [0.30, 0.37, 0.42], coarse)
                    } else {
                        lerp3([0.31, 0.38, 0.43], [0.42, 0.49, 0.54], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 126: Arcology Curtain Glass (tinted cyan-teal architectural glazing with dark alloy mullions & micro-crack)
                126 => {
                    let mullion = x == 0 || x == 15 || y == 0 || y == 15 || x == 8;
                    let glint = (x + y >= 11 && x + y <= 13) || (x + y == 20);
                    let crack = ((10..=13).contains(&x) && y == x - 7) || (x == 12 && y == 6);
                    if mullion {
                        let c = lerp3([0.18, 0.24, 0.28], [0.26, 0.34, 0.38], coarse);
                        rgb_u8(c[0], c[1], c[2], 0.90)
                    } else if crack {
                        rgb_u8(0.84, 0.94, 0.96, 0.80)
                    } else if glint {
                        let c = lerp3([0.62, 0.86, 0.90], [0.76, 0.94, 0.96], n);
                        rgb_u8(c[0], c[1], c[2], 0.64)
                    } else {
                        let c = lerp3([0.28, 0.54, 0.60], [0.44, 0.70, 0.74], coarse);
                        rgb_u8(c[0], c[1], c[2], 0.48)
                    }
                }
                // 127: Surge-Fused Conduit (armored housing with brass clamps & luminous cyan-teal / amber busbars)
                127 => {
                    let border = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let clamp_band =
                        (x == 4 || x == 5 || x == 10 || x == 11) && (2..=13).contains(&y);
                    let bus_cyan = (y == 6 || y == 7 || y == 9) && !clamp_band && !border;
                    let bus_amber = y == 8 && !clamp_band && !border;
                    let core_hi = (6..=9).contains(&x) && (y == 7 || y == 8);
                    let c = if core_hi {
                        lerp3([0.74, 0.99, 0.94], [1.00, 0.90, 0.56], n)
                    } else if bus_amber {
                        lerp3([0.88, 0.64, 0.20], [1.00, 0.82, 0.34], n)
                    } else if bus_cyan {
                        lerp3([0.16, 0.76, 0.72], [0.36, 0.94, 0.88], n)
                    } else if clamp_band {
                        lerp3([0.64, 0.48, 0.22], [0.80, 0.62, 0.30], coarse)
                    } else if border {
                        lerp3([0.18, 0.23, 0.27], [0.26, 0.32, 0.37], coarse)
                    } else {
                        lerp3([0.24, 0.30, 0.35], [0.32, 0.39, 0.44], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 128: Cracked Plaza Paving (2x2 weathered concrete-stone tiles with mortar joints & moss sprouts)
                128 => {
                    let mortar = x == 0 || x == 8 || y == 0 || y == 8;
                    let chip = (x == 5 && y == 6) || (x == 12 && y == 11) || (x == 13 && y == 12);
                    let moss = ((x == 0 || x == 8) && (y % 3 == 0 || y == 5))
                        || ((y == 0 || y == 8) && (x % 4 == 1 || x == 11))
                        || (x == 12 && y == 11);
                    let tile_shift = if ((x / 8) + (y / 8)) % 2 == 0 {
                        0.04
                    } else {
                        -0.04
                    };
                    let c = if moss {
                        lerp3([0.24, 0.48, 0.28], [0.38, 0.64, 0.36], n)
                    } else if mortar || chip {
                        lerp3([0.24, 0.26, 0.26], [0.32, 0.34, 0.33], n)
                    } else {
                        let base = lerp3([0.48, 0.51, 0.49], [0.58, 0.60, 0.57], coarse);
                        [
                            (base[0] + tile_shift).clamp(0.0, 1.0),
                            (base[1] + tile_shift).clamp(0.0, 1.0),
                            (base[2] + tile_shift).clamp(0.0, 1.0),
                        ]
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 67: Aetherium Ore Vein
                67 => {
                    let vein = ((x * 5 + y * 7) % 11 <= 2 && n > 0.34)
                        || (((3..=7).contains(&x) && (9..=13).contains(&y)) && coarse > 0.42)
                        || (((9..=13).contains(&x) && (3..=7).contains(&y)) && n > 0.38);
                    let violet = vein && n > 0.66;
                    let mut c = lerp3([0.22, 0.26, 0.34], [0.32, 0.36, 0.44], coarse);
                    if violet {
                        c = [0.68, 0.50, 0.98];
                    } else if vein {
                        c = lerp3([0.20, 0.84, 0.94], [0.54, 0.98, 1.00], n);
                    }
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 68: Storm Reed (emerald-teal ribbed stalks)
                68 => {
                    let rib = x % 4 == 1 || x % 4 == 2;
                    let tip = y <= 3;
                    let c = if tip && rib {
                        lerp3([0.74, 0.78, 0.36], [0.88, 0.86, 0.48], n)
                    } else if rib {
                        lerp3([0.24, 0.62, 0.44], [0.36, 0.76, 0.56], n)
                    } else {
                        lerp3([0.14, 0.40, 0.28], [0.20, 0.50, 0.36], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 69: Frost Berry Bush (deep foliage + bright icy-blue berries)
                69 => {
                    let berry = ((x == 3 || x == 4) && (y == 4 || y == 5))
                        || ((x == 10 || x == 11) && (y == 3 || y == 4))
                        || ((x == 6 || x == 7) && (y == 10 || y == 11))
                        || ((x == 12 || x == 13) && (y == 11 || y == 12));
                    let glint = berry && (x % 2 == 1) && (y % 2 == 0);
                    let c = if glint {
                        [0.84, 0.96, 1.00]
                    } else if berry {
                        lerp3([0.34, 0.64, 0.98], [0.50, 0.78, 1.00], n)
                    } else {
                        lerp3([0.12, 0.38, 0.24], [0.20, 0.50, 0.32], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 70: Workbench (oiled carpenter plank top + brass corner plates)
                70 => {
                    let is_corner = (x <= 1 || x >= 14) && (y <= 1 || y >= 14);
                    let is_edge = x == 0 || x == 15 || y == 0 || y == 15;
                    let is_seam = (y == 5 || y == 10) && (1..=14).contains(&x);
                    let c = if is_corner {
                        lerp3([0.82, 0.62, 0.24], [0.92, 0.72, 0.32], n)
                    } else if is_edge || is_seam {
                        [0.38, 0.23, 0.11]
                    } else {
                        lerp3([0.68, 0.46, 0.22], [0.78, 0.56, 0.30], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 71: Millstone (dressed slate grinding wheel + radial furrows + brass hub)
                71 => {
                    let dx = (x as i32) - 7;
                    let dy = (y as i32) - 7;
                    let dist2 = dx * dx + dy * dy;
                    let is_hub = dist2 <= 4;
                    let is_rim = dist2 >= 42 || x == 0 || x == 15 || y == 0 || y == 15;
                    let groove = ((x + y) % 4 == 0) || ((dx.abs() == dy.abs()) && dist2 > 5);
                    let c = if is_hub {
                        lerp3([0.80, 0.60, 0.22], [0.92, 0.72, 0.34], n)
                    } else if is_rim {
                        lerp3([0.36, 0.40, 0.46], [0.44, 0.48, 0.54], coarse)
                    } else if groove {
                        lerp3([0.42, 0.46, 0.52], [0.50, 0.54, 0.60], n)
                    } else {
                        lerp3([0.58, 0.62, 0.68], [0.68, 0.72, 0.77], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 72: Loom (walnut frame + reed warp threads + teal/gold woven weft)
                72 => {
                    let is_frame = x <= 1 || x >= 14 || y <= 1 || y >= 14;
                    let is_beam = y == 4 || y == 11;
                    let is_cloth = (3..=12).contains(&x) && (5..=10).contains(&y);
                    let stripe = (x + y) % 3 == 0;
                    let c = if is_frame {
                        lerp3([0.46, 0.30, 0.16], [0.58, 0.38, 0.22], coarse)
                    } else if is_beam {
                        [0.74, 0.56, 0.24]
                    } else if is_cloth {
                        if stripe {
                            lerp3([0.84, 0.70, 0.28], [0.92, 0.78, 0.36], n)
                        } else {
                            lerp3([0.22, 0.58, 0.64], [0.30, 0.70, 0.76], n)
                        }
                    } else if x % 2 == 0 {
                        [0.86, 0.80, 0.64]
                    } else {
                        [0.32, 0.22, 0.14]
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 73: Mixer Vat (coopered staves + copper hoops + glowing cyan aether tonic)
                73 => {
                    let is_hoop = y == 3 || y == 12;
                    let is_stave_seam = x % 3 == 0;
                    let is_tonic = (3..=12).contains(&x) && (5..=10).contains(&y);
                    let bubble = (x == 5 && y == 7) || (x == 10 && y == 8) || (x == 7 && y == 6);
                    let c = if is_hoop {
                        lerp3([0.78, 0.44, 0.22], [0.90, 0.56, 0.30], n)
                    } else if bubble {
                        [0.84, 0.98, 1.00]
                    } else if is_tonic {
                        lerp3([0.22, 0.78, 0.88], [0.36, 0.88, 0.96], n)
                    } else if is_stave_seam {
                        [0.36, 0.22, 0.12]
                    } else {
                        lerp3([0.62, 0.42, 0.22], [0.72, 0.50, 0.28], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 74: Arc Furnace (basalt slate refractory bricks + glowing hearth window)
                74 => {
                    let is_hearth = (4..=11).contains(&x) && (6..=13).contains(&y);
                    let is_core = (5..=10).contains(&x) && (8..=12).contains(&y);
                    let is_trim = ((3..=12).contains(&x) && y == 5)
                        || ((3 == x || x == 12) && (5..=13).contains(&y));
                    let mortar = (y % 4 == 0) || (((x + (y / 4) * 3) % 6) == 0);
                    let c = if is_core {
                        lerp3([0.98, 0.56, 0.14], [1.00, 0.84, 0.34], n)
                    } else if is_hearth {
                        lerp3([0.78, 0.24, 0.08], [0.92, 0.40, 0.12], n)
                    } else if is_trim {
                        lerp3([0.78, 0.58, 0.22], [0.88, 0.68, 0.30], coarse)
                    } else if mortar {
                        [0.18, 0.20, 0.24]
                    } else {
                        lerp3([0.28, 0.31, 0.36], [0.38, 0.41, 0.46], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 75: Glacial Ice (translucent frosty ice with internal cracks, air pockets, and rime rim)
                75 => {
                    let inner_rim = x == 1 || y == 1 || x == w - 2 || y == h - 2;
                    let crack = (x == 3 && y == 12)
                        || (x == 4 && y == 11)
                        || (x == 5 && y == 10)
                        || (x == 6 && y == 10)
                        || (x == 7 && y == 9)
                        || (x == 10 && y == 4)
                        || (x == 11 && y == 5)
                        || (x == 12 && y == 5);
                    let frost_streak = (x + y == 7) || (x + y == 8) || (x + y == 21);
                    let air_pocket = (x == 9 && y == 11)
                        || (x == 10 && y == 11)
                        || (x == 4 && y == 5)
                        || (x == 12 && y == 9);
                    let (mut c, mut alpha) = if edge {
                        ([0.52, 0.82, 0.95], 0.82_f32)
                    } else if crack {
                        ([0.92, 0.98, 1.00], 0.80)
                    } else if air_pocket {
                        ([0.95, 0.99, 1.00], 0.74)
                    } else if frost_streak {
                        ([0.84, 0.95, 1.00], 0.62)
                    } else if inner_rim {
                        ([0.68, 0.90, 0.98], 0.58)
                    } else {
                        let grain = (((x as f32) * 0.55 - (y as f32) * 0.40).sin() * 0.5 + 0.5)
                            * 0.45
                            + coarse * 0.55;
                        (
                            lerp3([0.56, 0.84, 0.96], [0.76, 0.94, 1.00], grain),
                            0.40 + grain * 0.14,
                        )
                    };
                    if bot_shadow && edge {
                        c = [c[0] * 0.86, c[1] * 0.91, c[2] * 0.96];
                        alpha = (alpha + 0.06).min(0.92);
                    }
                    rgb_u8(c[0], c[1], c[2], alpha)
                }
                // 76..=80: Sapling tiles (slender trunk + species crown foliage)
                76..=80 => {
                    let is_stem = (x == 7 || x == 8) && y >= 8;
                    let in_crown = (3..=12).contains(&x) && (2..=10).contains(&y);
                    let (crown_a, crown_b, stem_c) = match layer {
                        77 => ([0.90, 0.56, 0.74], [0.99, 0.82, 0.92], [0.40, 0.25, 0.16]),
                        78 => ([0.11, 0.34, 0.21], [0.22, 0.52, 0.30], [0.34, 0.22, 0.14]),
                        79 => ([0.84, 0.30, 0.14], [0.96, 0.64, 0.18], [0.38, 0.24, 0.15]),
                        80 => ([0.14, 0.40, 0.24], [0.26, 0.56, 0.32], [0.50, 0.22, 0.14]),
                        _ => ([0.22, 0.58, 0.24], [0.38, 0.74, 0.32], [0.38, 0.25, 0.15]),
                    };
                    if is_stem {
                        rgb_u8(stem_c[0], stem_c[1], stem_c[2], 1.0)
                    } else if in_crown && n > 0.16 {
                        let c = lerp3(crown_a, crown_b, coarse);
                        rgb_u8(c[0], c[1], c[2], 1.0)
                    } else {
                        rgb_u8(crown_a[0], crown_a[1], crown_a[2], 0.0)
                    }
                }
                // 81: Azure Aetherbloom (luminous cerulean petals + pale glowing heart)
                81 => {
                    let dx = (x as f32) - 7.5;
                    let dy = (y as f32) - 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let c = if r <= 2.4 {
                        [0.88, 0.99, 1.00]
                    } else if r <= 5.6 {
                        lerp3([0.22, 0.74, 0.96], [0.48, 0.90, 1.00], n)
                    } else {
                        lerp3([0.16, 0.52, 0.78], [0.28, 0.68, 0.92], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 82: Golden Sunblossom (warm golden-amber petals + honey core)
                82 => {
                    let dx = (x as f32) - 7.5;
                    let dy = (y as f32) - 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let c = if r <= 2.4 {
                        [0.86, 0.42, 0.12]
                    } else if r <= 5.6 {
                        lerp3([0.96, 0.76, 0.18], [1.00, 0.90, 0.36], n)
                    } else {
                        lerp3([0.78, 0.58, 0.14], [0.92, 0.72, 0.22], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 83: Meadow Grass Tuft (neutral blade texture tinted seasonally by shaders)
                83 => {
                    let blade = (x % 3 == 1) || ((x + y) % 5 == 0);
                    let tip = y <= 4;
                    let v = if tip && blade {
                        1.00
                    } else if blade {
                        0.92
                    } else if coarse > 0.5 {
                        0.82
                    } else {
                        0.72
                    };
                    rgb_u8(v, v, v, 1.0)
                }
                // 84: Emerald Forest Fern (ribbed deep-green fronds)
                84 => {
                    let rib = x == 7 || x == 8 || ((x + y * 2) % 4 == 0);
                    let c = if rib {
                        lerp3([0.22, 0.68, 0.34], [0.34, 0.78, 0.42], n)
                    } else {
                        lerp3([0.09, 0.40, 0.20], [0.16, 0.54, 0.26], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 85: Crimson Wildrose (rich scarlet petals + velvety dark heart)
                85 => {
                    let dx = (x as f32) - 7.5;
                    let dy = (y as f32) - 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let c = if r <= 2.3 {
                        [0.54, 0.06, 0.12]
                    } else if r <= 5.4 {
                        lerp3([0.84, 0.12, 0.22], [0.98, 0.30, 0.38], n)
                    } else {
                        lerp3([0.66, 0.08, 0.16], [0.80, 0.16, 0.24], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 86: Aether Lavender (clustered violet-amethyst florets)
                86 => {
                    let bud = (x + y * 3) % 4 <= 1;
                    let c = if bud {
                        lerp3([0.64, 0.44, 0.94], [0.82, 0.66, 1.00], n)
                    } else {
                        lerp3([0.42, 0.26, 0.68], [0.54, 0.36, 0.80], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 87: Wild Leafy Shrub (neutral dappled shrub foliage tinted seasonally)
                87 => {
                    let v = if n > 0.72 {
                        0.98
                    } else if coarse > 0.45 {
                        0.86
                    } else {
                        0.72
                    };
                    rgb_u8(v, v, v, 1.0)
                }
                // 88: Arid Sagebrush (dusty silver-sage desert needles + dry twigs)
                88 => {
                    let twig = (x + y * 2) % 7 == 0;
                    let c = if twig {
                        [0.44, 0.36, 0.28]
                    } else {
                        lerp3(
                            [0.48, 0.58, 0.44],
                            [0.68, 0.76, 0.62],
                            coarse * 0.6 + n * 0.4,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 89: Flowering Prickly Pear (magenta-coral cactus bloom)
                89 => {
                    let dx = (x as f32) - 7.5;
                    let dy = (y as f32) - 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let c = if r <= 2.4 {
                        [0.99, 0.86, 0.26]
                    } else if r <= 5.6 {
                        lerp3([0.86, 0.24, 0.56], [0.98, 0.46, 0.72], n)
                    } else {
                        lerp3([0.66, 0.16, 0.44], [0.80, 0.26, 0.54], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 90: Lumina Cap Mushroom (bioluminescent cyan-teal cap with glowing speckles)
                90 => {
                    let spot = ((x == 4 || x == 5) && (y == 4 || y == 5))
                        || ((x == 10 || x == 11) && (y == 6 || y == 7))
                        || ((x == 6 || x == 7) && (y == 11 || y == 12));
                    let c = if spot {
                        [0.86, 1.00, 1.00]
                    } else if y <= 3 || y >= 13 {
                        lerp3([0.16, 0.54, 0.72], [0.28, 0.74, 0.88], coarse)
                    } else {
                        lerp3([0.22, 0.84, 0.92], [0.44, 0.96, 1.00], n)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 91: Crimson Toadstool (scarlet mushroom cap with crisp cream spots)
                91 => {
                    let spot = ((x == 3 || x == 4) && (y == 4 || y == 5))
                        || ((x == 10 || x == 11) && (y == 3 || y == 4))
                        || ((x == 7 || x == 8) && (y == 9 || y == 10))
                        || ((x == 12 || x == 13) && (y == 11 || y == 12));
                    let c = if spot {
                        [0.97, 0.94, 0.86]
                    } else {
                        lerp3([0.76, 0.14, 0.14], [0.92, 0.24, 0.20], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 92: Flame Hibiscus (vibrant tropical coral-orange petals + gold center)
                92 => {
                    let dx = (x as f32) - 7.5;
                    let dy = (y as f32) - 7.5;
                    let r = (dx * dx + dy * dy).sqrt();
                    let c = if r <= 2.4 {
                        [1.00, 0.90, 0.28]
                    } else if r <= 5.8 {
                        lerp3([0.94, 0.36, 0.12], [1.00, 0.58, 0.22], n)
                    } else {
                        lerp3([0.82, 0.22, 0.12], [0.94, 0.34, 0.16], coarse)
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 93: Karst Dripstone (warm layered ochre-limestone mineral bands)
                93 => {
                    let band = ((y as f32) * 0.72 + coarse * 2.4).sin() * 0.5 + 0.5;
                    let c = lerp3([0.52, 0.44, 0.34], [0.74, 0.65, 0.52], band * 0.7 + n * 0.3);
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 94: Dripstone Spire (pale travertine limestone with mineral striations)
                94 => {
                    let streak = ((x as f32) * 0.85 + coarse * 1.6).sin() * 0.5 + 0.5;
                    let c = lerp3(
                        [0.60, 0.52, 0.40],
                        [0.82, 0.75, 0.62],
                        streak * 0.65 + n * 0.35,
                    );
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 95: Magma Basalt (charred volcanic rock cracked with glowing molten lava veins)
                95 => {
                    let crack_a =
                        (((x as f32) * 0.52 + (y as f32) * 0.38 + coarse * 3.1).sin()).abs();
                    let crack_b = (((x as f32) * 0.35 - (y as f32) * 0.58 + n * 2.4).sin()).abs();
                    let crack = crack_a.min(crack_b);
                    let c = if crack < 0.14 {
                        lerp3([1.00, 0.74, 0.20], [1.00, 0.94, 0.56], n)
                    } else if crack < 0.28 {
                        lerp3([0.86, 0.24, 0.06], [0.98, 0.48, 0.10], coarse)
                    } else {
                        lerp3(
                            [0.14, 0.13, 0.16],
                            [0.24, 0.21, 0.24],
                            coarse * 0.7 + n * 0.3,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 96: Lumina Mycelium (deep indigo-violet fungal mat with bioluminescent cyan spores)
                96 => {
                    let c = if n > 0.90 {
                        lerp3([0.36, 0.94, 0.96], [0.74, 0.98, 1.00], coarse)
                    } else if n > 0.80 {
                        lerp3([0.62, 0.44, 0.88], [0.76, 0.58, 0.96], coarse)
                    } else {
                        lerp3(
                            [0.28, 0.20, 0.42],
                            [0.46, 0.34, 0.64],
                            coarse * 0.65 + n * 0.35,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 97: Hanging Glow Vine (emerald-teal tendrils with luminous mint-aqua lantern buds)
                97 => {
                    let c = if n > 0.83 {
                        lerp3([0.52, 1.00, 0.84], [0.86, 1.00, 0.94], coarse)
                    } else {
                        lerp3(
                            [0.14, 0.48, 0.38],
                            [0.28, 0.76, 0.58],
                            coarse * 0.6 + n * 0.4,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 98: Fossil Amber (warm honey-gold resin with dark fossil flecks & bright specular core)
                98 => {
                    let c = if n > 0.88 {
                        lerp3([1.00, 0.90, 0.44], [1.00, 0.98, 0.72], coarse)
                    } else if n < 0.10 {
                        [0.44, 0.22, 0.06]
                    } else {
                        lerp3(
                            [0.82, 0.48, 0.08],
                            [0.98, 0.72, 0.18],
                            coarse * 0.65 + n * 0.35,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 99: Halite Salt (crystalline pale rose-white evaporite facets)
                99 => {
                    let facet = ((x ^ y) % 5 == 0) as i32 as f32;
                    let c = lerp3(
                        [0.84, 0.76, 0.80],
                        [0.98, 0.94, 0.95],
                        (coarse * 0.5 + n * 0.3 + facet * 0.2).clamp(0.0, 1.0),
                    );
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 100: Abyssal Obsidian (deep glossy indigo-black volcanic glass with violet sheen)
                100 => {
                    let sheen =
                        (((x as f32) * 0.45 + (y as f32) * 0.55 + coarse * 2.0).sin()).abs();
                    let c = if sheen > 0.92 {
                        lerp3([0.36, 0.22, 0.54], [0.52, 0.34, 0.74], n)
                    } else {
                        lerp3(
                            [0.07, 0.05, 0.12],
                            [0.18, 0.12, 0.28],
                            coarse * 0.6 + n * 0.4,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 101: Bioluminescent Coral (radiant magenta-violet reef polyps with cyan tips)
                101 => {
                    let c = if n > 0.82 {
                        lerp3([0.32, 0.94, 0.98], [0.70, 0.98, 1.00], coarse)
                    } else {
                        lerp3(
                            [0.74, 0.18, 0.62],
                            [0.98, 0.44, 0.84],
                            coarse * 0.6 + n * 0.4,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 102: Ochre Sandstone (warm desert-striped sedimentary layers)
                102 => {
                    let strata = ((y as f32) * 0.90 + coarse * 1.4).sin() * 0.5 + 0.5;
                    let c = lerp3(
                        [0.74, 0.56, 0.32],
                        [0.92, 0.78, 0.52],
                        strata * 0.7 + n * 0.3,
                    );
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // 103: Sulfur Crust (vivid brimstone-yellow geothermal mineral crust)
                103 => {
                    let c = if n > 0.85 {
                        lerp3([0.98, 0.98, 0.42], [1.00, 1.00, 0.72], coarse)
                    } else if n < 0.15 {
                        [0.36, 0.34, 0.14]
                    } else {
                        lerp3(
                            [0.76, 0.72, 0.12],
                            [0.94, 0.90, 0.24],
                            coarse * 0.65 + n * 0.35,
                        )
                    };
                    rgb_u8(c[0], c[1], c[2], 1.0)
                }
                // Generic fallback tile
                _ => {
                    let tone = 0.70 + 0.05 * ((layer % 5) as f32) + (coarse - 0.5) * 0.08;
                    rgb_u8(tone, tone, tone, 1.0)
                }
            };
            data.extend_from_slice(&px);
        }
    }

    RgbaImage::from_rgba(w, h, data).expect("16x16 base tile size is valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_atlas_builds_all_129_layers() {
        let atlas = BlockTextureAtlas::build_builtin();
        assert_eq!(atlas.layer_count, MAX_ATLAS_LAYERS as u32);
        assert_eq!(atlas.tile_width, BASE_TILE_SIZE);
        assert_eq!(atlas.tile_height, BASE_TILE_SIZE);
        assert_eq!(
            atlas.pixels.len(),
            MAX_ATLAS_LAYERS * (BASE_TILE_SIZE as usize) * (BASE_TILE_SIZE as usize) * 4
        );
    }

    #[test]
    fn loads_aetherwork_base_pack_overrides() {
        let pack_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs/aetherwork_base");
        let (atlas, warnings) = BlockTextureAtlas::load_from_pack_dir(&pack_dir);
        assert!(warnings.is_empty(), "warnings: {warnings:?}");
        assert_eq!(atlas.layer_count, MAX_ATLAS_LAYERS as u32);
        assert!(atlas.tile_width >= BASE_TILE_SIZE);
    }
}
