//! Veloren chunk lighting flood-fill (`calc_light`) and greedy terrain/fluid mesher
//! lifted from `voxygen/src/mesh/terrain.rs`.

#![expect(clippy::clone_on_copy)]

use std::{collections::VecDeque, fmt::Debug, sync::Arc};

use common::{
    terrain::{Block, TerrainChunk},
    util::either_with,
    vol::{ReadVol, RectRasterableVol},
    volumes::vol_grid_2d::{CachedVolGrid2d, VolGrid2d},
};
use common_base::span;
use tracing::error;
use vek::*;

use crate::{
    AltIndices, BlocksOfInterest, DEEP_ALT, FluidVertex, Mesh, SHALLOW_ALT, TerrainAtlasData,
    TerrainVertex, VelorenChunkMesh, Vertex,
    greedy::{self, GreedyConfig, GreedyMesh, ShelfAtlasAllocator},
};

#[derive(Clone, Copy, PartialEq)]
pub enum FaceKind {
    /// Opaque face facing non-opaque; `true` if touching fluid, `false` otherwise.
    Opaque(bool),
    /// Fluid face facing air / non-opaque non-fluid.
    Fluid,
}

pub const SUNLIGHT: u8 = 24;
pub const SUNLIGHT_INV: f32 = 1.0 / SUNLIGHT as f32;
pub const MAX_LIGHT_DIST: i32 = SUNLIGHT as i32;

/// Computes flood-filled sunlight or emissive glow over `bounds` plus border margin.
pub fn calc_light<
    V: RectRasterableVol<Vox = Block> + ReadVol + Debug,
    L: Iterator<Item = (Vec3<i32>, u8)>,
>(
    is_sunlight: bool,
    default_light: u8,
    bounds: Aabb<i32>,
    vol: &VolGrid2d<V>,
    lit_blocks: L,
) -> impl Fn(Vec3<i32>) -> f32 + 'static + Send + Sync + use<V, L> {
    span!(_guard, "calc_light");
    const UNKNOWN: u8 = 255;
    const OPAQUE: u8 = 254;

    let outer = Aabb {
        min: bounds.min - Vec3::new(SUNLIGHT as i32, SUNLIGHT as i32, 1),
        max: bounds.max + Vec3::new(SUNLIGHT as i32, SUNLIGHT as i32, 1),
    };

    let mut vol_cached = vol.cached();
    let mut light_map = vec![UNKNOWN; outer.size().product() as usize];
    let lm_idx = {
        let (w, h, _) = outer.clone().size().into_tuple();
        move |x, y, z| (w * h * z + h * x + y) as usize
    };

    let mut prop_que = lit_blocks
        .map(|(pos, light)| {
            let rpos = pos - outer.min;
            light_map[lm_idx(rpos.x, rpos.y, rpos.z)] = light.min(SUNLIGHT);
            (rpos.x as u8, rpos.y as u8, rpos.z as u16)
        })
        .collect::<VecDeque<_>>();

    if is_sunlight {
        for x in 0..outer.size().w {
            for y in 0..outer.size().h {
                let mut light = SUNLIGHT as f32;
                for z in (0..outer.size().d).rev() {
                    let (min_light, attenuation) = vol_cached
                        .get(outer.min + Vec3::new(x, y, z))
                        .map_or((0, 0.0), |b| b.get_max_sunlight());

                    if light > min_light as f32 {
                        light = (light - attenuation).max(min_light as f32);
                    }

                    light_map[lm_idx(x, y, z)] = light.floor() as u8;

                    if light <= 0.0 {
                        break;
                    } else {
                        prop_que.push_back((x as u8, y as u8, z as u16));
                    }
                }
            }
        }
    }

    let propagate = |src: u8,
                     dest: &mut u8,
                     pos: Vec3<i32>,
                     prop_que: &mut VecDeque<_>,
                     vol: &mut CachedVolGrid2d<V>| {
        if *dest != OPAQUE {
            if *dest == UNKNOWN {
                if vol.get(outer.min + pos).ok().is_some_and(|b| b.is_fluid()) {
                    *dest = src.saturating_sub(1);
                    if *dest > 1 {
                        prop_que.push_back((pos.x as u8, pos.y as u8, pos.z as u16));
                    }
                } else {
                    *dest = OPAQUE;
                }
            } else if *dest < src.saturating_sub(1) {
                *dest = src - 1;
                if *dest > 1 {
                    prop_que.push_back((pos.x as u8, pos.y as u8, pos.z as u16));
                }
            }
        }
    };

    while let Some(pos) = prop_que.pop_front() {
        let pos = Vec3::new(pos.0 as i32, pos.1 as i32, pos.2 as i32);
        let light = light_map[lm_idx(pos.x, pos.y, pos.z)];

        if pos.z + 1 < outer.size().d {
            propagate(
                light,
                light_map.get_mut(lm_idx(pos.x, pos.y, pos.z + 1)).unwrap(),
                Vec3::new(pos.x, pos.y, pos.z + 1),
                &mut prop_que,
                &mut vol_cached,
            )
        }
        if pos.z > 0 {
            propagate(
                light,
                light_map.get_mut(lm_idx(pos.x, pos.y, pos.z - 1)).unwrap(),
                Vec3::new(pos.x, pos.y, pos.z - 1),
                &mut prop_que,
                &mut vol_cached,
            )
        }
        if pos.y + 1 < outer.size().h {
            propagate(
                light,
                light_map.get_mut(lm_idx(pos.x, pos.y + 1, pos.z)).unwrap(),
                Vec3::new(pos.x, pos.y + 1, pos.z),
                &mut prop_que,
                &mut vol_cached,
            )
        }
        if pos.y > 0 {
            propagate(
                light,
                light_map.get_mut(lm_idx(pos.x, pos.y - 1, pos.z)).unwrap(),
                Vec3::new(pos.x, pos.y - 1, pos.z),
                &mut prop_que,
                &mut vol_cached,
            )
        }
        if pos.x + 1 < outer.size().w {
            propagate(
                light,
                light_map.get_mut(lm_idx(pos.x + 1, pos.y, pos.z)).unwrap(),
                Vec3::new(pos.x + 1, pos.y, pos.z),
                &mut prop_que,
                &mut vol_cached,
            )
        }
        if pos.x > 0 {
            propagate(
                light,
                light_map.get_mut(lm_idx(pos.x - 1, pos.y, pos.z)).unwrap(),
                Vec3::new(pos.x - 1, pos.y, pos.z),
                &mut prop_que,
                &mut vol_cached,
            )
        }
    }

    let min_bounds = Aabb {
        min: bounds.min - 1,
        max: bounds.max + 1,
    };

    let mut light_map2 = vec![UNKNOWN; min_bounds.size().product() as usize];
    let lm_idx2 = {
        let (w, h, _) = min_bounds.clone().size().into_tuple();
        move |x, y, z| (w * h * z + h * x + y) as usize
    };
    for z in 0..min_bounds.size().d {
        for x in 0..min_bounds.size().w {
            for y in 0..min_bounds.size().h {
                let off = min_bounds.min - outer.min;
                light_map2[lm_idx2(x, y, z)] = light_map[lm_idx(x + off.x, y + off.y, z + off.z)];
            }
        }
    }

    drop(light_map);

    move |wpos| {
        let pos = wpos - min_bounds.min;
        let l = light_map2
            .get(lm_idx2(pos.x, pos.y, pos.z))
            .copied()
            .unwrap_or(default_light);

        if l != OPAQUE && l != UNKNOWN {
            l as f32 * SUNLIGHT_INV
        } else {
            0.0
        }
    }
}

/// Computes the exact chunk+neighbor AABB expected by [`generate_mesh`] for chunk `chunk_pos`.
pub fn chunk_mesh_bounds(vol: &VolGrid2d<TerrainChunk>, chunk_pos: Vec2<i32>) -> Option<Aabb<i32>> {
    let aabr = Aabr {
        min: chunk_pos.map2(VolGrid2d::<TerrainChunk>::chunk_size(), |e, sz| {
            e * sz as i32 - 1
        }),
        max: chunk_pos.map2(VolGrid2d::<TerrainChunk>::chunk_size(), |e, sz| {
            (e + 1) * sz as i32 + 1
        }),
    };
    let mut min_z = i32::MAX;
    let mut max_z = i32::MIN;
    for dx in -1..=1 {
        for dy in -1..=1 {
            let chunk = vol.get_key(chunk_pos + Vec2::new(dx, dy))?;
            min_z = min_z.min(chunk.get_min_z());
            max_z = max_z.max(chunk.get_max_z());
        }
    }
    if min_z > max_z {
        return None;
    }
    Some(Aabb {
        min: Vec3::from(aabr.min) + Vec3::unit_z() * (min_z - 2),
        max: Vec3::from(aabr.max) + Vec3::unit_z() * (max_z + 2),
    })
}

/// Generates opaque + fluid greedy meshes and packed per-chunk color/light/kind atlas textures
/// for a Veloren terrain chunk sampled via `VolGrid2d<TerrainChunk>`.
pub fn generate_mesh(
    vol: &VolGrid2d<TerrainChunk>,
    range: Aabb<i32>,
    max_texture_size: Vec2<u16>,
    _boi: &BlocksOfInterest,
) -> VelorenChunkMesh {
    span!(
        _guard,
        "generate_mesh",
        "veloren_mesh::terrain::generate_mesh"
    );

    let mut glow_blocks = Vec::new();
    let mut volume = vol.cached();
    for x in -MAX_LIGHT_DIST..range.size().w + MAX_LIGHT_DIST {
        for y in -MAX_LIGHT_DIST..range.size().h + MAX_LIGHT_DIST {
            for z in -1..range.size().d + 1 {
                let wpos = range.min + Vec3::new(x, y, z);
                if let Some(glow) = volume.get(wpos).ok().and_then(|b| b.get_glow()) {
                    glow_blocks.push((wpos, glow));
                }
            }
        }
    }

    let light = calc_light(true, SUNLIGHT, range, vol, core::iter::empty());
    let glow = calc_light(false, 0, range, vol, glow_blocks.into_iter());

    let (underground_alt, deep_alt) = vol
        .get_key(vol.pos_key((range.min + range.max) / 2))
        .map_or((0.0, 0.0), |c| {
            (c.meta().alt() - SHALLOW_ALT, c.meta().alt() - DEEP_ALT)
        });

    let mut opaque_limits = None::<Limits>;
    let mut fluid_limits = None::<Limits>;
    let mut air_limits = None::<Limits>;
    let flat_get = {
        span!(_guard, "copy to flat array");
        let (w, h, d) = range.size().into_tuple();
        let d = d + 2;
        let flat = {
            let mut volume = vol.cached();
            const AIR: Block = Block::empty();
            let mut flat = vec![AIR; (w * h * d) as usize];
            let mut i = 0;
            for x in 0..range.size().w {
                for y in 0..range.size().h {
                    for z in -1..range.size().d + 1 {
                        let wpos = range.min + Vec3::new(x, y, z);
                        let block = volume.get(wpos).copied().unwrap_or(AIR);
                        if block.is_opaque() {
                            opaque_limits = opaque_limits
                                .map(|l| l.including(z))
                                .or_else(|| Some(Limits::from_value(z)));
                        } else if block.is_liquid() {
                            fluid_limits = fluid_limits
                                .map(|l| l.including(z))
                                .or_else(|| Some(Limits::from_value(z)));
                        } else {
                            air_limits = air_limits
                                .map(|l| l.including(z))
                                .or_else(|| Some(Limits::from_value(z)));
                        }
                        flat[i] = block;
                        i += 1;
                    }
                }
            }
            flat
        };

        move |Vec3 { x, y, z }| {
            let z = z + 1;
            match flat.get((x * h * d + y * d + z) as usize).copied() {
                Some(b) => b,
                None => panic!("x {} y {} z {} d {} h {}", x, y, z, d, h),
            }
        }
    };

    let (z_start, z_end) = match (air_limits, fluid_limits, opaque_limits) {
        (Some(air), Some(fluid), Some(opaque)) => air.three_way_intersection(fluid, opaque),
        (Some(air), Some(fluid), None) => air.intersection(fluid),
        (Some(air), None, Some(opaque)) => air.intersection(opaque),
        (None, Some(fluid), Some(opaque)) => fluid.intersection(opaque),
        (Some(_), None, None) | (None, Some(_), None) | (None, None, Some(_)) => None,
        (None, None, None) => {
            error!("Impossible unless given an input AABB that has a height of zero");
            None
        }
    }
    .map_or((0, 0), |limits| {
        let (start, end) = limits.into_tuple();
        let start = start.max(0);
        let end = end.clamp(start, range.size().d - 1);
        (start, end)
    });

    let max_size = max_texture_size;
    assert!(z_end >= z_start);
    let greedy_size = Vec3::new(range.size().w - 2, range.size().h - 2, z_end - z_start + 1);
    assert!(greedy_size.x <= 32 && greedy_size.y <= 32 && greedy_size.z <= 16384);
    let max_bounds: Vec3<f32> = greedy_size.as_::<f32>();
    let greedy_size = greedy_size.as_::<usize>();
    let greedy_size_cross = Vec3::new(greedy_size.x - 1, greedy_size.y - 1, greedy_size.z);
    let draw_delta = Vec3::new(1, 1, z_start);

    let get_light = |_: &mut (), pos: Vec3<i32>| {
        if flat_get(pos).is_opaque() {
            0.0
        } else {
            light(pos + range.min)
        }
    };
    let get_ao = |_: &mut (), pos: Vec3<i32>| {
        if flat_get(pos).is_opaque() { 0.0 } else { 1.0 }
    };
    let get_glow = |_: &mut (), pos: Vec3<i32>| glow(pos + range.min);
    let get_color =
        |_: &mut (), pos: Vec3<i32>| flat_get(pos).get_color().unwrap_or_else(Rgb::zero);
    let get_kind = |_: &mut (), pos: Vec3<i32>| flat_get(pos).kind() as u8;
    let get_opacity = |_: &mut (), pos: Vec3<i32>| !flat_get(pos).is_opaque();
    let should_draw = |_: &mut (), pos: Vec3<i32>, delta: Vec3<i32>, _uv| {
        should_draw_greedy(pos, delta, &flat_get)
    };

    let mesh_delta = Vec3::new(0.0, 0.0, (z_start + range.min.z) as f32);
    let create_opaque =
        |atlas_pos, pos, norm, meta| TerrainVertex::new(atlas_pos, pos + mesh_delta, norm, meta);
    let create_transparent = |_atlas_pos, pos: Vec3<f32>, norm| {
        let key = vol.pos_key(range.min + pos.as_());
        let v00 = vol
            .get_key(key + Vec2::new(0, 0))
            .map_or(Vec3::zero(), |c| c.meta().river_velocity());
        let v10 = vol
            .get_key(key + Vec2::new(1, 0))
            .map_or(Vec3::zero(), |c| c.meta().river_velocity());
        let v01 = vol
            .get_key(key + Vec2::new(0, 1))
            .map_or(Vec3::zero(), |c| c.meta().river_velocity());
        let v11 = vol
            .get_key(key + Vec2::new(1, 1))
            .map_or(Vec3::zero(), |c| c.meta().river_velocity());
        let factor =
            (range.min + pos.as_()).map(|e| e as f32) / TerrainChunk::RECT_SIZE.map(|e| e as f32);
        let vel = Lerp::lerp(
            Lerp::lerp(v00, v10, factor.x.rem_euclid(1.0)),
            Lerp::lerp(v01, v11, factor.x.rem_euclid(1.0)),
            factor.y.rem_euclid(1.0),
        );
        FluidVertex::new(pos + mesh_delta, norm, vel.xy())
    };

    let mut greedy = GreedyMesh::<TerrainAtlasData, ShelfAtlasAllocator>::new(max_size, ());
    let mut opaque_deep = Vec::new();
    let mut opaque_shallow = Vec::new();
    let mut opaque_surface = Vec::new();
    let mut fluid_mesh = Mesh::new();

    greedy.push(GreedyConfig {
        data: (),
        draw_delta,
        greedy_size,
        greedy_size_cross,
        get_ao,
        get_light,
        get_glow,
        get_opacity,
        should_draw,
        push_quad: |atlas_origin, dim, origin, draw_dim, norm, meta: &FaceKind| match meta {
            FaceKind::Opaque(meta) => {
                let mut max_z = None;
                let mut min_z = None;
                let quad = greedy::create_quad(
                    atlas_origin,
                    dim,
                    origin,
                    draw_dim,
                    norm,
                    meta,
                    |atlas_pos, pos, norm, &meta| {
                        max_z = Some(max_z.map_or(pos.z, |z: f32| z.max(pos.z)));
                        min_z = Some(min_z.map_or(pos.z, |z: f32| z.min(pos.z)));
                        create_opaque(atlas_pos, pos, norm, meta)
                    },
                );
                let max_alt = mesh_delta.z + max_z.expect("quad had no vertices?");
                let min_alt = mesh_delta.z + min_z.expect("quad had no vertices?");

                if max_alt < deep_alt {
                    opaque_deep.push(quad);
                } else if min_alt > underground_alt {
                    opaque_surface.push(quad);
                } else {
                    opaque_shallow.push(quad);
                }
            }
            FaceKind::Fluid => {
                fluid_mesh.push_quad(greedy::create_quad(
                    atlas_origin,
                    dim,
                    origin,
                    draw_dim,
                    norm,
                    &(),
                    |atlas_pos, pos, norm, &_meta| create_transparent(atlas_pos, pos, norm),
                ));
            }
        },
        make_face_texel: |(col_light, kind): (&mut [u8; 4], &mut u8),
                          data: &mut (),
                          pos,
                          light,
                          glow,
                          ao| {
            *col_light = TerrainVertex::make_col_light(light, glow, get_color(data, pos), ao);
            *kind = get_kind(data, pos);
        },
    });

    let min_bounds = mesh_delta;
    let bounds = Aabb {
        min: min_bounds,
        max: max_bounds + min_bounds,
    };
    let (atlas_data, atlas_size) = greedy.finalize();

    let verts_per_quad = if TerrainVertex::QUADS_INDEX.is_some() {
        4
    } else {
        6
    };
    let deep_end = opaque_deep.len() * verts_per_quad;
    let alt_indices = AltIndices {
        deep_end,
        underground_end: deep_end + opaque_shallow.len() * verts_per_quad,
    };
    let sun_occluder_z_bounds = (underground_alt.max(bounds.min.z), bounds.max.z);

    let opaque: Mesh<TerrainVertex> = opaque_deep
        .into_iter()
        .chain(opaque_shallow)
        .chain(opaque_surface)
        .collect();

    VelorenChunkMesh {
        opaque,
        fluid: fluid_mesh,
        atlas_data,
        atlas_size,
        bounds,
        alt_indices,
        sun_occluder_z_bounds,
        light_map: Arc::new(light),
        glow_map: Arc::new(glow),
    }
}

pub fn should_draw_greedy(
    pos: Vec3<i32>,
    delta: Vec3<i32>,
    flat_get: impl Fn(Vec3<i32>) -> Block,
) -> Option<(bool, FaceKind)> {
    let from = flat_get(pos - delta);
    let to = flat_get(pos);
    let from_filled = from.is_filled();
    if from_filled == to.is_filled() {
        let from_liquid = from.is_liquid();
        if from_liquid == to.is_liquid() || from.is_filled() || to.is_filled() {
            None
        } else {
            Some((from_liquid, FaceKind::Fluid))
        }
    } else {
        Some((
            from_filled,
            FaceKind::Opaque(if from_filled {
                to.is_liquid()
            } else {
                from.is_liquid()
            }),
        ))
    }
}

#[derive(Copy, Clone, Debug)]
struct Limits {
    min: i32,
    max: i32,
}

impl Limits {
    fn from_value(v: i32) -> Self {
        Self { min: v, max: v }
    }

    fn including(mut self, v: i32) -> Self {
        if v < self.min {
            self.min = v;
        } else if v > self.max {
            self.max = v;
        }
        self
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn intersection(self, other: Self) -> Option<Self> {
        let min = self.min.max(other.min) - 1;
        let max = self.max.min(other.max) + 1;
        (min < max).then_some(Self { min, max })
    }

    fn three_way_intersection(self, two: Self, three: Self) -> Option<Self> {
        let intersection = self.intersection(two);
        let intersection = either_with(self.intersection(three), intersection, Limits::union);
        either_with(two.intersection(three), intersection, Limits::union)
    }

    fn into_tuple(self) -> (i32, i32) {
        (self.min, self.max)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use common::{
        terrain::{Block, BlockKind, MapSizeLg, TerrainChunk, TerrainChunkMeta},
        vol::WriteVol,
        volumes::vol_grid_2d::VolGrid2d,
    };

    use super::*;
    use crate::build_quad_indices_u32;

    fn make_test_chunk(with_water_pond: bool) -> TerrainChunk {
        let mut chunk = TerrainChunk::new(
            0,
            Block::new(BlockKind::Rock, Rgb::new(110, 110, 120)),
            Block::air(common::terrain::SpriteKind::Empty),
            TerrainChunkMeta::void(),
        );
        for x in 0..32 {
            for y in 0..32 {
                // Solid ground z = 0..=4
                for z in 0..=4 {
                    let block = if z == 4 {
                        Block::new(BlockKind::Grass, Rgb::new(72, 160, 62))
                    } else {
                        Block::new(BlockKind::Earth, Rgb::new(120, 90, 60))
                    };
                    let _ = chunk.set(Vec3::new(x, y, z), block);
                }
                // Carve a small pond in the middle and fill with water
                if with_water_pond && (10..22).contains(&x) && (10..22).contains(&y) {
                    let _ = chunk.set(
                        Vec3::new(x, y, 4),
                        Block::water(common::terrain::SpriteKind::Empty),
                    );
                    let _ = chunk.set(
                        Vec3::new(x, y, 3),
                        Block::water(common::terrain::SpriteKind::Empty),
                    );
                }
                // Small glowing pillar to exercise glow propagation
                if x == 5 && y == 5 {
                    let _ = chunk.set(
                        Vec3::new(x, y, 5),
                        Block::new(BlockKind::GlowingRock, Rgb::new(240, 220, 120)),
                    );
                }
            }
        }
        chunk
    }

    #[test]
    fn round_trip_chunk_meshing_opaque_fluid_and_atlas() {
        let default_chunk = Arc::new(TerrainChunk::new(
            0,
            Block::new(BlockKind::Rock, Rgb::new(100, 100, 100)),
            Block::air(common::terrain::SpriteKind::Empty),
            TerrainChunkMeta::void(),
        ));
        let mut vol = VolGrid2d::<TerrainChunk>::new(
            MapSizeLg::new(Vec2::new(4, 4)).expect("valid MapSizeLg"),
            default_chunk,
        )
        .expect("valid VolGrid2d");
        let center = Vec2::new(2, 2);
        for dx in -1..=1 {
            for dy in -1..=1 {
                let is_center = dx == 0 && dy == 0;
                vol.insert(
                    center + Vec2::new(dx, dy),
                    Arc::new(make_test_chunk(is_center)),
                );
            }
        }

        let range = chunk_mesh_bounds(&vol, center).expect("3x3 neighborhood present");
        let mesh = generate_mesh(
            &vol,
            range,
            Vec2::new(4096, 4096),
            &BlocksOfInterest::default(),
        );

        assert!(
            !mesh.opaque.is_empty(),
            "opaque terrain mesh must not be empty"
        );
        assert!(
            mesh.opaque.len().is_multiple_of(4),
            "quad-indexed opaque verts must be multiple of 4"
        );
        assert!(!mesh.fluid.is_empty(), "pond must produce fluid quads");
        assert!(
            mesh.fluid.len().is_multiple_of(4),
            "quad-indexed fluid verts must be multiple of 4"
        );

        let texels = usize::from(mesh.atlas_size.x) * usize::from(mesh.atlas_size.y);
        assert!(texels > 0);
        assert_eq!(mesh.atlas_data.col_lights.len(), texels);
        assert_eq!(mesh.atlas_data.kinds.len(), texels);

        // Verify color+light packing round-trip matches srgb.glsl unpacking math
        let packed = TerrainVertex::make_col_light(24, 15, Rgb::new(84, 172, 66), true);
        let r = ((packed[0] & 0x7) << 1) | (packed[2] & 0xF0);
        let g = packed[3] & 0xFE;
        let b = ((packed[1] & 0x7) << 1) | ((packed[2] & 0x0F) << 4);
        assert_eq!(packed[0] >> 3, 24);
        assert_eq!(packed[1] >> 3, 15);
        assert_eq!(packed[3] & 1, 1);
        assert!((i16::from(r) - 84).abs() <= 2);
        assert!((i16::from(g) - 172).abs() <= 2);
        assert!((i16::from(b) - 66).abs() <= 2);

        // Verify repeating quad index generator matches [0,1,2, 2,1,3]
        let idx = build_quad_indices_u32(2);
        assert_eq!(idx, vec![0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]);
    }

    #[test]
    fn neighbor_culling_eliminates_sealed_interior_vertical_faces() {
        // Completely flat identical ground across 3x3 chunks should produce ZERO vertical X/Y faces
        // and only a single merged +Z top quad covering 32x32!
        let default_chunk = Arc::new(TerrainChunk::new(
            0,
            Block::new(BlockKind::Rock, Rgb::new(100, 100, 100)),
            Block::air(common::terrain::SpriteKind::Empty),
            TerrainChunkMeta::void(),
        ));
        let mut vol = VolGrid2d::<TerrainChunk>::new(
            MapSizeLg::new(Vec2::new(4, 4)).expect("valid MapSizeLg"),
            default_chunk,
        )
        .expect("valid VolGrid2d");
        let center = Vec2::new(2, 2);
        for dx in -1..=1 {
            for dy in -1..=1 {
                let mut chunk = TerrainChunk::new(
                    0,
                    Block::new(BlockKind::Rock, Rgb::new(100, 100, 100)),
                    Block::air(common::terrain::SpriteKind::Empty),
                    TerrainChunkMeta::void(),
                );
                for x in 0..32 {
                    for y in 0..32 {
                        let _ = chunk.set(
                            Vec3::new(x, y, 0),
                            Block::new(BlockKind::Grass, Rgb::new(80, 160, 80)),
                        );
                    }
                }
                vol.insert(center + Vec2::new(dx, dy), Arc::new(chunk));
            }
        }
        let range = chunk_mesh_bounds(&vol, center).expect("bounds");
        let mesh = generate_mesh(
            &vol,
            range,
            Vec2::new(2048, 2048),
            &BlocksOfInterest::default(),
        );
        // Only one top face quad (4 verts) for the flat 32x32 grass plane!
        assert_eq!(
            mesh.opaque.len(),
            4,
            "flat ground should greedy-merge into 1 quad (4 verts)"
        );
        assert!(mesh.fluid.is_empty());
        // Normal bits of every vertex must be 5 (+Z)
        for v in mesh.opaque.vertices() {
            assert_eq!((v.pos_norm >> 29) & 0x7, 5);
        }
    }
}
