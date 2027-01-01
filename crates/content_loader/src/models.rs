//! Unified 3D model loading and asset representation for Aetherwork content packs.
//!
//! Supports three input formats:
//! - Blockbench native projects (`.bbmodel`) with cuboids, outliner bone hierarchies,
//!   and keyframe animations.
//! - Blockbench / Minecraft-style block and item JSON models (`.json`).
//! - Wavefront OBJ meshes (`.obj`) exported from Blender, MagicaVoxel, or Blockbench.
//!
//! # Coordinate Space & Units
//! - Cuboid coordinates (`from`, `to`, `origin`, `inflate`, and animation `position`
//!   tracks) are normalized to Aetherwork block units (`1.0` block = `16` Blockbench
//!   pixels).
//! - Rotations are stored in degrees.
//! - Face UVs are normalized to `0.0..=1.0` texture space; `.obj` V coordinates are
//!   flipped (`1.0 - v`) to match top-left texture origin conventions.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Source format of a loaded 3D mod model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFormat {
    /// Blockbench native project file (`.bbmodel`) with elements, outliner bones, and animations.
    BlockbenchProject,
    /// Blockbench / Minecraft-style block or item model JSON (`.json`).
    BlockbenchJson,
    /// Wavefront OBJ mesh (`.obj`) from Blender, MagicaVoxel, or Blockbench OBJ export.
    WavefrontObj,
}

/// Per-face UV & texture metadata for a single face of a voxel cube element.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFace {
    /// Normalized `[u0, v0, u1, v1]` in `0.0..=1.0` texture space.
    pub uv: [f32; 4],
    /// Texture key or numeric texture index string (resolved against `ModModelAsset::textures`).
    #[serde(default)]
    pub texture: Option<String>,
    /// Optional face UV rotation in degrees (`0`, `90`, `180`, `270`).
    #[serde(default)]
    pub rotation: i32,
    /// Optional tint index (`>= 0` applies biome/season tint).
    #[serde(default)]
    pub tint_index: Option<i32>,
}

/// Six cardinal faces of a cuboid element.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelCubeFaces {
    /// `-Z` face.
    pub north: Option<ModelFace>,
    /// `+Z` face.
    pub south: Option<ModelFace>,
    /// `+X` face.
    pub east: Option<ModelFace>,
    /// `-X` face.
    pub west: Option<ModelFace>,
    /// `+Y` face.
    pub up: Option<ModelFace>,
    /// `-Y` face.
    pub down: Option<ModelFace>,
}

/// A single cuboid element normalized to Aetherwork block space (`0.0..=1.0` = 16 voxel units).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCube {
    /// Human-readable element name from the authoring tool.
    #[serde(default)]
    pub name: String,
    /// Minimum corner `[x, y, z]` in block units (16 Blockbench pixels = 1.0 block).
    pub from: [f32; 3],
    /// Maximum corner `[x, y, z]` in block units.
    pub to: [f32; 3],
    /// Rotation pivot `[x, y, z]` in block units.
    #[serde(default)]
    pub origin: [f32; 3],
    /// Euler rotation `[rx, ry, rz]` in degrees around `origin`.
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    /// Optional inflation in block units (Blockbench `inflate / 16.0`).
    #[serde(default)]
    pub inflate: f32,
    /// Per-face UV, texture slot, rotation, and tint metadata.
    #[serde(default)]
    pub faces: ModelCubeFaces,
    /// Optional parent bone/group name from Blockbench's outliner.
    #[serde(default)]
    pub bone: Option<String>,
}

/// A bone / group node imported from Blockbench's `outliner` tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBone {
    /// Bone/group name (also used as key in [`ModelAnimationClip::tracks`]).
    pub name: String,
    /// Parent bone name, or `None` for top-level root bones.
    #[serde(default)]
    pub parent: Option<String>,
    /// Pivot point in block units.
    #[serde(default)]
    pub origin: [f32; 3],
    /// Rest Euler rotation in degrees.
    #[serde(default)]
    pub rotation_deg: [f32; 3],
    /// Indices into `ModModelAsset::cubes` attached directly to this bone.
    #[serde(default)]
    pub cube_indices: Vec<usize>,
}

/// A single animation keyframe for a bone channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelKeyframe {
    /// Timestamp in seconds from the start of the clip.
    pub time_secs: f32,
    /// Channel value (`[x, y, z]`): degrees for rotation, block units for position, or scale factors.
    pub value: [f32; 3],
}

/// Keyframe tracks for one bone inside a `ModelAnimationClip`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelBoneTrack {
    /// Euler rotation keyframes in degrees, sorted by `time_secs`.
    #[serde(default)]
    pub rotation_deg: Vec<ModelKeyframe>,
    /// Translation keyframes in block units, sorted by `time_secs`.
    #[serde(default)]
    pub position: Vec<ModelKeyframe>,
    /// Scale factor keyframes, sorted by `time_secs`.
    #[serde(default)]
    pub scale: Vec<ModelKeyframe>,
}

/// An animation clip imported from Blockbench `.bbmodel` `animations[]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelAnimationClip {
    /// Clip name (e.g. `"idle"`, `"walk"`).
    pub name: String,
    /// Total clip duration in seconds.
    pub length_secs: f32,
    /// Whether playback wraps back to `0.0` upon reaching `length_secs`.
    pub looping: bool,
    /// Per-bone animation tracks keyed by bone name.
    #[serde(default)]
    pub tracks: HashMap<String, ModelBoneTrack>,
}

/// A pre-triangulated vertex for `.obj` models.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelVertexRaw {
    /// Vertex position in model space.
    pub pos: [f32; 3],
    /// Unit surface normal (or computed flat face normal fallback).
    pub normal: [f32; 3],
    /// Normalized texture coordinates with top-left origin (`v` flipped from OBJ).
    pub uv: [f32; 2],
}

/// A unified 3D model asset usable for custom blocks, items, machines, or Kin entities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModModelAsset {
    /// Namespaced model identifier (e.g. `"pack_id:blocks/aether_orrery"`).
    pub id: String,
    /// Source file format this asset was parsed from.
    pub format: ModelFormat,
    /// Texture resolution `[width, height]` used for UV normalization (default `[16, 16]`).
    pub texture_resolution: [u32; 2],
    /// Named texture slots (e.g. `"0" -> "aetherwork:brass_casing"` or `"particle" -> "textures/..."`).
    #[serde(default)]
    pub textures: HashMap<String, String>,
    /// Cuboid elements (populated for `.bbmodel` and Blockbench `.json`).
    #[serde(default)]
    pub cubes: Vec<ModelCube>,
    /// Hierarchical bone definitions (populated for `.bbmodel` outliner trees).
    #[serde(default)]
    pub bones: Vec<ModelBone>,
    /// Keyframe animation clips (populated for `.bbmodel` animations).
    #[serde(default)]
    pub animations: Vec<ModelAnimationClip>,
    /// Raw triangulated geometry (populated for `.obj` imports).
    #[serde(default)]
    pub obj_vertices: Vec<ModelVertexRaw>,
    /// Triangle index buffer into `obj_vertices` (3 indices per triangle).
    #[serde(default)]
    pub obj_indices: Vec<u32>,
}

/// Optional `models.json` binding table in a mod pack mapping game IDs to model files.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelBindingDef {
    /// Target block ID (e.g. `"aetherwork:workbench"`), item ID, or Kin species ID.
    pub target_id: String,
    /// Relative path inside the pack (e.g. `"models/blocks/aether_orrery.bbmodel"`).
    pub model_path: String,
    /// Optional scale override (defaults to `1.0`).
    #[serde(default = "default_one")]
    pub scale: f32,
    /// Optional Y-offset in blocks.
    #[serde(default)]
    pub y_offset: f32,
    /// Optional default texture layer key override (e.g. `"brass_casing"`).
    #[serde(default)]
    pub default_texture: Option<String>,
}

/// Default scale factor (`1.0`) for [`ModelBindingDef::scale`].
fn default_one() -> f32 {
    1.0
}

/// Errors that can occur when loading or parsing a 3D model file.
#[derive(Debug)]
pub enum ModelLoadError {
    /// Filesystem read error for the model path.
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying OS error message.
        message: String,
    },
    /// Malformed JSON, OBJ syntax, or invalid vertex index.
    Parse {
        /// Source file path or label.
        path: String,
        /// Description of the parse failure.
        message: String,
    },
    /// File extension is not `.bbmodel`, `.json`, or `.obj`.
    UnsupportedFormat {
        /// Path with the unsupported extension.
        path: String,
    },
}

impl std::fmt::Display for ModelLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelLoadError::Io { path, message } => {
                write!(f, "I/O error reading {path}: {message}")
            }
            ModelLoadError::Parse { path, message } => {
                write!(f, "Parse error in {path}: {message}")
            }
            ModelLoadError::UnsupportedFormat { path } => {
                write!(
                    f,
                    "Unsupported model format for {path} (expected .bbmodel, .json, or .obj)"
                )
            }
        }
    }
}

impl std::error::Error for ModelLoadError {}

/// Loads a `.bbmodel`, Blockbench `.json`, or `.obj` model from disk.
pub fn load_model_file(
    id: impl Into<String>,
    path: &Path,
) -> Result<ModModelAsset, ModelLoadError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let raw = fs::read_to_string(path).map_err(|e| ModelLoadError::Io {
        path: path.display().to_string(),
        message: e.to_string(),
    })?;
    let id = id.into();
    let path_str = path.display().to_string();
    match ext.as_str() {
        "bbmodel" => parse_bbmodel_str(&id, &raw, &path_str),
        "json" => parse_blockbench_json_str(&id, &raw, &path_str),
        "obj" => parse_wavefront_obj_str(&id, &raw, &path_str),
        _ => Err(ModelLoadError::UnsupportedFormat { path: path_str }),
    }
}

// ---------------------------------------------------------------------------
// 1. Blockbench Native Project (.bbmodel)
// ---------------------------------------------------------------------------

/// Parses a Blockbench native project (`.bbmodel`) from a JSON string.
///
/// Extracts texture slots, visible cuboid elements (scaled from 16-px units to block units),
/// hierarchical outliner bones, and per-bone keyframe animations.
pub fn parse_bbmodel_str(
    id: &str,
    raw: &str,
    source_label: &str,
) -> Result<ModModelAsset, ModelLoadError> {
    let doc: serde_json::Value = serde_json::from_str(raw).map_err(|e| ModelLoadError::Parse {
        path: source_label.to_string(),
        message: e.to_string(),
    })?;

    // Clamp resolution to >= 1 to avoid division by zero when normalizing face UVs.
    let res_w = doc
        .get("resolution")
        .and_then(|r| r.get("width"))
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .max(1) as u32;
    let res_h = doc
        .get("resolution")
        .and_then(|r| r.get("height"))
        .and_then(|v| v.as_u64())
        .unwrap_or(16)
        .max(1) as u32;

    let mut textures = HashMap::new();
    if let Some(tex_arr) = doc.get("textures").and_then(|v| v.as_array()) {
        for (idx, tex) in tex_arr.iter().enumerate() {
            let name = tex
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.trim_end_matches(".png").to_string())
                .or_else(|| {
                    tex.get("id")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                })
                .unwrap_or_else(|| format!("tex_{idx}"));
            let path_or_name = tex
                .get("relative_path")
                .or_else(|| tex.get("path"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| name.clone());
            // Register under both numeric slot index and texture name so face references resolve either way.
            textures.insert(idx.to_string(), path_or_name.clone());
            textures.insert(name, path_or_name);
        }
    }

    let mut cubes = Vec::new();
    // Map Blockbench element UUIDs -> indices in `cubes` so the outliner pass can link bones to cubes.
    let mut uuid_to_cube_idx: HashMap<String, usize> = HashMap::new();

    if let Some(elems) = doc.get("elements").and_then(|v| v.as_array()) {
        for el in elems {
            if el.get("visibility").and_then(|v| v.as_bool()) == Some(false) {
                continue;
            }
            let Some(from_px) = parse_vec3(el.get("from")) else {
                continue;
            };
            let Some(to_px) = parse_vec3(el.get("to")) else {
                continue;
            };
            let origin_px = parse_vec3(el.get("origin")).unwrap_or([0.0, 0.0, 0.0]);
            let rot = parse_vec3(el.get("rotation")).unwrap_or([0.0, 0.0, 0.0]);
            // Convert Blockbench pixel inflate to block units (16 px = 1.0 block).
            let inflate = el.get("inflate").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32 / 16.0;
            let name = el
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("cube")
                .to_string();

            let faces = el
                .get("faces")
                .map(|f| parse_cube_faces(f, res_w as f32, res_h as f32))
                .unwrap_or_default();

            let cube_idx = cubes.len();
            if let Some(uuid) = el.get("uuid").and_then(|v| v.as_str()) {
                uuid_to_cube_idx.insert(uuid.to_string(), cube_idx);
            }

            cubes.push(ModelCube {
                name,
                from: scale_px_to_block(from_px),
                to: scale_px_to_block(to_px),
                origin: scale_px_to_block(origin_px),
                rotation_deg: rot,
                inflate,
                faces,
                bone: None,
            });
        }
    }

    let mut bones = Vec::new();
    if let Some(outliner) = doc.get("outliner").and_then(|v| v.as_array()) {
        for node in outliner {
            collect_bbmodel_outliner(node, None, &uuid_to_cube_idx, &mut cubes, &mut bones);
        }
    }

    let mut animations = Vec::new();
    if let Some(anims) = doc.get("animations").and_then(|v| v.as_array()) {
        for anim in anims {
            let name = anim
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("animation")
                .to_string();
            let length_secs = anim.get("length").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let looping = anim
                .get("loop")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("loop"));

            let mut tracks = HashMap::new();
            if let Some(animators) = anim.get("animators").and_then(|v| v.as_object()) {
                for animator in animators.values() {
                    let bone_name = animator
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("root")
                        .to_string();
                    let mut track = ModelBoneTrack::default();
                    if let Some(kfs) = animator.get("keyframes").and_then(|v| v.as_array()) {
                        for kf in kfs {
                            let channel = kf.get("channel").and_then(|v| v.as_str()).unwrap_or("");
                            let time_secs =
                                kf.get("time").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                            let val = kf
                                .get("data_points")
                                .and_then(|dp| dp.as_array())
                                .and_then(|arr| arr.first())
                                .map(parse_keyframe_datapoint)
                                .unwrap_or([0.0, 0.0, 0.0]);
                            let entry = ModelKeyframe {
                                time_secs,
                                value: val,
                            };
                            match channel {
                                "rotation" => track.rotation_deg.push(entry),
                                // Position keyframes are authored in Blockbench pixels; normalize to block units.
                                "position" => track.position.push(ModelKeyframe {
                                    time_secs,
                                    value: scale_px_to_block(val),
                                }),
                                "scale" => track.scale.push(entry),
                                _ => {}
                            }
                        }
                    }
                    // Sort each channel chronologically so runtime interpolation can scan/search in order.
                    track
                        .rotation_deg
                        .sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
                    track
                        .position
                        .sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
                    track
                        .scale
                        .sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
                    tracks.insert(bone_name, track);
                }
            }

            animations.push(ModelAnimationClip {
                name,
                length_secs,
                looping,
                tracks,
            });
        }
    }

    Ok(ModModelAsset {
        id: id.to_string(),
        format: ModelFormat::BlockbenchProject,
        texture_resolution: [res_w, res_h],
        textures,
        cubes,
        bones,
        animations,
        obj_vertices: Vec::new(),
        obj_indices: Vec::new(),
    })
}

/// Recursively walks Blockbench's `outliner` tree, building [`ModelBone`] hierarchy entries
/// and attaching leaf cube UUIDs to their enclosing bone.
fn collect_bbmodel_outliner(
    node: &serde_json::Value,
    parent_bone: Option<&str>,
    uuid_to_cube_idx: &HashMap<String, usize>,
    cubes: &mut [ModelCube],
    bones: &mut Vec<ModelBone>,
) {
    // Leaf nodes in Blockbench's outliner are bare cube UUID strings.
    if let Some(uuid) = node.as_str() {
        if let Some(&idx) = uuid_to_cube_idx.get(uuid) {
            if let Some(p) = parent_bone {
                cubes[idx].bone = Some(p.to_string());
                if let Some(bone) = bones.iter_mut().find(|b| b.name == p) {
                    bone.cube_indices.push(idx);
                }
            }
        }
        return;
    }

    let Some(obj) = node.as_object() else {
        return;
    };
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("group")
        .to_string();
    let origin = parse_vec3(obj.get("origin"))
        .map(scale_px_to_block)
        .unwrap_or([0.0, 0.0, 0.0]);
    let rotation_deg = parse_vec3(obj.get("rotation")).unwrap_or([0.0, 0.0, 0.0]);

    bones.push(ModelBone {
        name: name.clone(),
        parent: parent_bone.map(|s| s.to_string()),
        origin,
        rotation_deg,
        cube_indices: Vec::new(),
    });

    if let Some(children) = obj.get("children").and_then(|v| v.as_array()) {
        for child in children {
            collect_bbmodel_outliner(child, Some(&name), uuid_to_cube_idx, cubes, bones);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Blockbench / Minecraft Block/Item Model JSON (.json)
// ---------------------------------------------------------------------------

/// Parses a Blockbench / Minecraft-style block or item model JSON string.
///
/// Assumes a `16x16` reference texture resolution and single-axis element rotations.
pub fn parse_blockbench_json_str(
    id: &str,
    raw: &str,
    source_label: &str,
) -> Result<ModModelAsset, ModelLoadError> {
    let doc: serde_json::Value = serde_json::from_str(raw).map_err(|e| ModelLoadError::Parse {
        path: source_label.to_string(),
        message: e.to_string(),
    })?;

    let mut textures = HashMap::new();
    if let Some(tex_obj) = doc.get("textures").and_then(|v| v.as_object()) {
        for (k, v) in tex_obj {
            if let Some(s) = v.as_str() {
                textures.insert(k.clone(), s.to_string());
            }
        }
    }

    let mut cubes = Vec::new();
    if let Some(elems) = doc.get("elements").and_then(|v| v.as_array()) {
        for (idx, el) in elems.iter().enumerate() {
            let Some(from_px) = parse_vec3(el.get("from")) else {
                continue;
            };
            let Some(to_px) = parse_vec3(el.get("to")) else {
                continue;
            };
            // Minecraft/Blockbench JSON defaults rotation pivot to the block center `[0.5, 0.5, 0.5]`.
            let mut origin = [0.5_f32, 0.5, 0.5];
            let mut rotation_deg = [0.0_f32; 3];
            if let Some(rot_obj) = el.get("rotation").and_then(|v| v.as_object()) {
                if let Some(orig_px) = parse_vec3(rot_obj.get("origin")) {
                    origin = scale_px_to_block(orig_px);
                }
                let angle = rot_obj.get("angle").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                match rot_obj.get("axis").and_then(|v| v.as_str()).unwrap_or("y") {
                    "x" | "X" => rotation_deg[0] = angle,
                    "z" | "Z" => rotation_deg[2] = angle,
                    _ => rotation_deg[1] = angle,
                }
            }
            let name = el
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("element_{idx}"));
            let faces = el
                .get("faces")
                .map(|f| parse_cube_faces(f, 16.0, 16.0))
                .unwrap_or_default();

            cubes.push(ModelCube {
                name,
                from: scale_px_to_block(from_px),
                to: scale_px_to_block(to_px),
                origin,
                rotation_deg,
                inflate: 0.0,
                faces,
                bone: None,
            });
        }
    }

    Ok(ModModelAsset {
        id: id.to_string(),
        format: ModelFormat::BlockbenchJson,
        texture_resolution: [16, 16],
        textures,
        cubes,
        bones: Vec::new(),
        animations: Vec::new(),
        obj_vertices: Vec::new(),
        obj_indices: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// 3. Wavefront OBJ (.obj) from Blender / MagicaVoxel / Blockbench
// ---------------------------------------------------------------------------

/// Parses a Wavefront `.obj` mesh into pre-triangulated vertices and triangle indices.
///
/// Supports `v`, `vt`, `vn`, and `f` directives (including negative relative indices and
/// N-gon faces, which are fan-triangulated). Missing vertex normals fall back to a flat
/// cross-product face normal.
pub fn parse_wavefront_obj_str(
    id: &str,
    raw: &str,
    source_label: &str,
) -> Result<ModModelAsset, ModelLoadError> {
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut out_vertices: Vec<ModelVertexRaw> = Vec::new();
    let mut out_indices: Vec<u32> = Vec::new();

    for (line_no, raw_line) in raw.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                let coords: Vec<f32> = parts.filter_map(|s| s.parse::<f32>().ok()).collect();
                if coords.len() >= 3 {
                    positions.push([coords[0], coords[1], coords[2]]);
                }
            }
            "vt" => {
                let coords: Vec<f32> = parts.filter_map(|s| s.parse::<f32>().ok()).collect();
                if coords.len() >= 2 {
                    // Flip V coordinate: OBJ uses bottom-left UV origin, whereas GPU/Blockbench uses top-left.
                    uvs.push([coords[0], 1.0 - coords[1]]);
                }
            }
            "vn" => {
                let coords: Vec<f32> = parts.filter_map(|s| s.parse::<f32>().ok()).collect();
                if coords.len() >= 3 {
                    normals.push([coords[0], coords[1], coords[2]]);
                }
            }
            "f" => {
                let mut face_verts = Vec::new();
                for token in parts {
                    let mut comps = token.split('/');
                    let v_idx = comps
                        .next()
                        .and_then(|s| parse_obj_index(s, positions.len()))
                        .ok_or_else(|| ModelLoadError::Parse {
                            path: source_label.to_string(),
                            message: format!("invalid vertex index on line {}", line_no + 1),
                        })?;
                    let vt_idx = comps
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| parse_obj_index(s, uvs.len()));
                    let vn_idx = comps
                        .next()
                        .filter(|s| !s.is_empty())
                        .and_then(|s| parse_obj_index(s, normals.len()));
                    face_verts.push((v_idx, vt_idx, vn_idx));
                }
                if face_verts.len() < 3 {
                    continue;
                }
                // Compute flat face normal fallback if OBJ omits `vn`
                let p0 = positions[face_verts[0].0];
                let p1 = positions[face_verts[1].0];
                let p2 = positions[face_verts[2].0];
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let cross = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
                let fallback_n = if len > 1e-6 {
                    [cross[0] / len, cross[1] / len, cross[2] / len]
                } else {
                    [0.0, 1.0, 0.0]
                };

                // Fan-triangulate polygon
                let base_vert = out_vertices.len() as u32;
                for &(vi, vti, vni) in &face_verts {
                    out_vertices.push(ModelVertexRaw {
                        pos: positions[vi],
                        normal: vni.map(|i| normals[i]).unwrap_or(fallback_n),
                        uv: vti.map(|i| uvs[i]).unwrap_or([0.0, 0.0]),
                    });
                }
                for i in 1..(face_verts.len() - 1) {
                    out_indices.push(base_vert);
                    out_indices.push(base_vert + i as u32);
                    out_indices.push(base_vert + (i as u32) + 1);
                }
            }
            _ => {}
        }
    }

    Ok(ModModelAsset {
        id: id.to_string(),
        format: ModelFormat::WavefrontObj,
        texture_resolution: [16, 16],
        textures: HashMap::new(),
        cubes: Vec::new(),
        bones: Vec::new(),
        animations: Vec::new(),
        obj_vertices: out_vertices,
        obj_indices: out_indices,
    })
}

/// Resolves a 1-based positive or relative negative OBJ index against a buffer of length `len`.
fn parse_obj_index(raw: &str, len: usize) -> Option<usize> {
    let idx: isize = raw.parse().ok()?;
    if idx > 0 {
        let u = (idx - 1) as usize;
        (u < len).then_some(u)
    } else if idx < 0 {
        // Negative indices count backwards from the current end of the attribute list.
        let u = (len as isize) + idx;
        (u >= 0 && (u as usize) < len).then_some(u as usize)
    } else {
        // `0` is never a valid OBJ index.
        None
    }
}

/// Converts a 3D vector from Blockbench pixel units (`0..16`) to Aetherwork block units (`0..1`).
fn scale_px_to_block(v: [f32; 3]) -> [f32; 3] {
    [v[0] / 16.0, v[1] / 16.0, v[2] / 16.0]
}

/// Parses a JSON array of at least 3 numeric elements into `[f32; 3]`.
fn parse_vec3(val: Option<&serde_json::Value>) -> Option<[f32; 3]> {
    let arr = val?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}

/// Parses a Blockbench keyframe `data_points` object (`{"x": ..., "y": ..., "z": ...}`).
///
/// Blockbench may serialize axis values as either JSON numbers or numeric strings.
fn parse_keyframe_datapoint(val: &serde_json::Value) -> [f32; 3] {
    let parse_axis = |key: &str| -> f32 {
        match val.get(key) {
            Some(serde_json::Value::Number(n)) => n.as_f64().unwrap_or(0.0) as f32,
            Some(serde_json::Value::String(s)) => s.trim().parse::<f32>().unwrap_or(0.0),
            _ => 0.0,
        }
    };
    [parse_axis("x"), parse_axis("y"), parse_axis("z")]
}

/// Parses the `faces` object of a Blockbench element, normalizing UVs by `res_w` x `res_h`.
fn parse_cube_faces(faces_val: &serde_json::Value, res_w: f32, res_h: f32) -> ModelCubeFaces {
    let parse_one = |key: &str| -> Option<ModelFace> {
        let f = faces_val.get(key)?.as_object()?;
        let uv_arr = f.get("uv").and_then(|v| v.as_array());
        let uv = if let Some(a) = uv_arr {
            if a.len() >= 4 {
                [
                    a[0].as_f64().unwrap_or(0.0) as f32 / res_w,
                    a[1].as_f64().unwrap_or(0.0) as f32 / res_h,
                    a[2].as_f64().unwrap_or(res_w as f64) as f32 / res_w,
                    a[3].as_f64().unwrap_or(res_h as f64) as f32 / res_h,
                ]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            }
        } else {
            [0.0, 0.0, 1.0, 1.0]
        };
        // Strip leading `#` from Minecraft-style texture variable references (e.g. `"#0"` -> `"0"`).
        let texture = f.get("texture").and_then(|t| match t {
            serde_json::Value::String(s) => Some(s.trim_start_matches('#').to_string()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            _ => None,
        });
        let rotation = f.get("rotation").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let tint_index = f
            .get("tintindex")
            .and_then(|v| v.as_i64())
            .map(|n| n as i32);
        Some(ModelFace {
            uv,
            texture,
            rotation,
            tint_index,
        })
    };

    ModelCubeFaces {
        north: parse_one("north"),
        south: parse_one("south"),
        east: parse_one("east"),
        west: parse_one("west"),
        up: parse_one("up"),
        down: parse_one("down"),
    }
}

/// Discovers and loads all `.bbmodel`, `.json`, and `.obj` models recursively under `models_dir`.
pub fn discover_models_in_dir(
    pack_id: &str,
    models_dir: &Path,
) -> Result<HashMap<String, ModModelAsset>, ModelLoadError> {
    let mut out = HashMap::new();
    if !models_dir.is_dir() {
        return Ok(out);
    }
    collect_models_recursive(pack_id, models_dir, models_dir, &mut out)?;
    Ok(out)
}

/// Recursive helper for [`discover_models_in_dir`] that assigns `<pack_id>:<relative_stem>` IDs.
fn collect_models_recursive(
    pack_id: &str,
    root: &Path,
    dir: &Path,
    out: &mut HashMap<String, ModModelAsset>,
) -> Result<(), ModelLoadError> {
    let entries = fs::read_dir(dir).map_err(|e| ModelLoadError::Io {
        path: dir.display().to_string(),
        message: e.to_string(),
    })?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_models_recursive(pack_id, root, &p, out)?;
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if !matches!(ext.as_str(), "bbmodel" | "json" | "obj") {
            continue;
        }
        let rel = p.strip_prefix(root).unwrap_or(&p);
        // Normalize path separators so model IDs are identical across Windows and Unix.
        let stem = rel.with_extension("").to_string_lossy().replace('\\', "/");
        let model_id = format!("{pack_id}:{stem}");
        let asset = load_model_file(model_id.clone(), &p)?;
        out.insert(model_id, asset);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_blockbench_bbmodel_with_bones_and_animations() {
        let sample = r#"{
            "meta": { "format_version": "4.10", "model_format": "free" },
            "name": "clockwork_beetle",
            "resolution": { "width": 32, "height": 32 },
            "textures": [
                { "id": "0", "name": "brass_casing.png" }
            ],
            "elements": [
                {
                    "name": "shell",
                    "uuid": "u-shell",
                    "from": [2, 2, 2],
                    "to": [14, 10, 14],
                    "origin": [8, 6, 8],
                    "rotation": [0, 15, 0],
                    "faces": {
                        "up": { "uv": [0, 0, 16, 16], "texture": 0 }
                    }
                }
            ],
            "outliner": [
                {
                    "name": "body",
                    "origin": [8, 4, 8],
                    "rotation": [0, 0, 0],
                    "children": ["u-shell"]
                }
            ],
            "animations": [
                {
                    "name": "idle",
                    "loop": "loop",
                    "length": 1.5,
                    "animators": {
                        "a1": {
                            "name": "body",
                            "keyframes": [
                                { "channel": "rotation", "time": 0.0, "data_points": [{ "x": 0, "y": 0, "z": 0 }] },
                                { "channel": "rotation", "time": 0.75, "data_points": [{ "x": 0, "y": "12.5", "z": 0 }] }
                            ]
                        }
                    }
                }
            ]
        }"#;

        let model = parse_bbmodel_str("test:beetle", sample, "beetle.bbmodel").unwrap();
        assert_eq!(model.format, ModelFormat::BlockbenchProject);
        assert_eq!(model.texture_resolution, [32, 32]);
        assert_eq!(model.cubes.len(), 1);
        assert_eq!(model.cubes[0].bone.as_deref(), Some("body"));
        assert!((model.cubes[0].from[0] - 0.125).abs() < 1e-4);
        assert_eq!(model.bones.len(), 1);
        assert_eq!(model.bones[0].cube_indices, vec![0]);
        assert_eq!(model.animations.len(), 1);
        assert!(model.animations[0].looping);
        assert_eq!(model.animations[0].tracks["body"].rotation_deg.len(), 2);
    }

    #[test]
    fn parses_blockbench_block_json_and_wavefront_obj() {
        let json_model = r##"{
            "textures": { "0": "aetherwork:brass_casing" },
            "elements": [
                {
                    "from": [4, 0, 4],
                    "to": [12, 16, 12],
                    "rotation": { "origin": [8, 8, 8], "axis": "y", "angle": 45 },
                    "faces": {
                        "north": { "uv": [0, 0, 16, 16], "texture": "#0" }
                    }
                }
            ]
        }"##;
        let jm = parse_blockbench_json_str("test:pedestal", json_model, "pedestal.json").unwrap();
        assert_eq!(jm.format, ModelFormat::BlockbenchJson);
        assert_eq!(jm.cubes.len(), 1);
        assert!((jm.cubes[0].rotation_deg[1] - 45.0).abs() < 1e-4);
        assert_eq!(
            jm.cubes[0].faces.north.as_ref().unwrap().texture.as_deref(),
            Some("0")
        );

        let obj_src = r#"
            v 0.0 0.0 0.0
            v 1.0 0.0 0.0
            v 1.0 1.0 0.0
            v 0.0 1.0 0.0
            vt 0.0 0.0
            vt 1.0 0.0
            vt 1.0 1.0
            vt 0.0 1.0
            f 1/1 2/2 3/3 4/4
        "#;
        let om = parse_wavefront_obj_str("test:quad", obj_src, "quad.obj").unwrap();
        assert_eq!(om.format, ModelFormat::WavefrontObj);
        assert_eq!(om.obj_vertices.len(), 4);
        assert_eq!(om.obj_indices.len(), 6);
    }
}
