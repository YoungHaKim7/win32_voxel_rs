//! Greedy voxel face merger and per-chunk texture atlas packer lifted from
//! Veloren's `voxygen/src/mesh/greedy.rs` with a self-contained shelf atlas allocator.

use common_base::span;
use vek::*;

use crate::{AtlasData, Quad, Vertex};

/// Axis-aligned integer rectangle allocated inside a per-chunk texture atlas.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AtlasRect {
    pub min: Vec2<i32>,
    pub max: Vec2<i32>,
}

type TodoRect = (Vec3<i32>, Vec2<Vec3<u16>>, AtlasRect, Vec3<i32>);

pub struct GreedyConfig<D, FA, FL, FG, FO, FS, FP, FT> {
    pub data: D,
    pub draw_delta: Vec3<i32>,
    pub greedy_size: Vec3<usize>,
    pub greedy_size_cross: Vec3<usize>,
    pub get_ao: FA,
    pub get_light: FL,
    pub get_glow: FG,
    pub get_opacity: FO,
    pub should_draw: FS,
    pub push_quad: FP,
    pub make_face_texel: FT,
}

/// Deferred texel-fill continuation invoked once the final atlas dimensions are known.
pub type SuspendedMesh<'a, A> = dyn for<'r> FnOnce(&'r mut A, Vec2<u16>) + 'a;

/// Abstraction over 2D rectangle atlas allocators.
pub trait AtlasAllocator {
    type Config;

    fn with_max_size(max_size: Vec2<u16>, config: Self::Config) -> Self;
    fn allocate(&mut self, size: Vec2<u16>) -> Option<AtlasRect>;
    fn size(&self) -> Vec2<u16>;
    fn grow(&mut self, new_size: Vec2<u16>);
}

#[derive(Copy, Clone, Debug)]
struct Shelf {
    y: u16,
    height: u16,
    x_cursor: u16,
}

/// Fast shelf-packing 2D atlas allocator (zero external crate dependencies).
#[derive(Clone, Debug)]
pub struct ShelfAtlasAllocator {
    size: Vec2<u16>,
    shelves: Vec<Shelf>,
    next_y: u16,
}

impl AtlasAllocator for ShelfAtlasAllocator {
    type Config = ();

    fn with_max_size(max_size: Vec2<u16>, _config: Self::Config) -> Self {
        let initial = Vec2::new(64u16.min(max_size.x), 64u16.min(max_size.y));
        Self {
            size: initial,
            shelves: Vec::with_capacity(32),
            next_y: 0,
        }
    }

    fn allocate(&mut self, req: Vec2<u16>) -> Option<AtlasRect> {
        if req.x == 0 || req.y == 0 || req.x > self.size.x || req.y > self.size.y {
            return None;
        }

        // Best-height-fit among existing shelves that have enough horizontal room.
        let mut best_idx: Option<usize> = None;
        let mut best_waste = u16::MAX;
        for (idx, shelf) in self.shelves.iter().enumerate() {
            if req.y <= shelf.height && shelf.x_cursor.saturating_add(req.x) <= self.size.x {
                let waste = shelf.height - req.y;
                if waste < best_waste {
                    best_waste = waste;
                    best_idx = Some(idx);
                    if waste == 0 {
                        break;
                    }
                }
            }
        }

        // If the best existing shelf wastes a lot of vertical height and we still have space
        // for a fresh shelf, open a tighter shelf instead.
        if let Some(idx) = best_idx
            && (best_waste <= 4 || self.next_y.saturating_add(req.y) > self.size.y)
        {
            let shelf = &mut self.shelves[idx];
            let min_x = i32::from(shelf.x_cursor);
            let min_y = i32::from(shelf.y);
            shelf.x_cursor += req.x;
            return Some(AtlasRect {
                min: Vec2::new(min_x, min_y),
                max: Vec2::new(min_x + i32::from(req.x), min_y + i32::from(req.y)),
            });
        }

        // Open a new shelf if vertical capacity remains.
        if self.next_y.saturating_add(req.y) <= self.size.y {
            let y = self.next_y;
            self.next_y += req.y;
            self.shelves.push(Shelf {
                y,
                height: req.y,
                x_cursor: req.x,
            });
            return Some(AtlasRect {
                min: Vec2::new(0, i32::from(y)),
                max: Vec2::new(i32::from(req.x), i32::from(y + req.y)),
            });
        }

        // Fall back to the best existing shelf even if height waste was > 4.
        if let Some(idx) = best_idx {
            let shelf = &mut self.shelves[idx];
            let min_x = i32::from(shelf.x_cursor);
            let min_y = i32::from(shelf.y);
            shelf.x_cursor += req.x;
            return Some(AtlasRect {
                min: Vec2::new(min_x, min_y),
                max: Vec2::new(min_x + i32::from(req.x), min_y + i32::from(req.y)),
            });
        }

        None
    }

    fn size(&self) -> Vec2<u16> {
        self.size
    }

    fn grow(&mut self, new_size: Vec2<u16>) {
        self.size.x = self.size.x.max(new_size.x);
        self.size.y = self.size.y.max(new_size.y);
    }
}

/// Shared state for a greedy mesh, potentially spanning multiple models.
pub struct GreedyMesh<'a, A: AtlasData, Allocator: AtlasAllocator = ShelfAtlasAllocator> {
    atlas: Allocator,
    tex_size: Vec2<u16>,
    max_size: Vec2<u16>,
    suspended: Vec<Box<SuspendedMesh<'a, A>>>,
}

impl<'a, A: AtlasData, Allocator: AtlasAllocator> GreedyMesh<'a, A, Allocator> {
    pub fn new(max_size: Vec2<u16>, config: Allocator::Config) -> Self {
        span!(_guard, "new", "GreedyMesh::new");
        let min_max_dim = max_size.reduce_min();
        assert!(
            min_max_dim >= 4,
            "min_max_dim={:?} >= 4 ({:?})",
            min_max_dim,
            max_size
        );
        let atlas = Allocator::with_max_size(max_size, config);
        let tex_size = Vec2::new(1, 1);
        Self {
            atlas,
            tex_size,
            max_size,
            suspended: Vec::new(),
        }
    }

    pub fn push<M: PartialEq, D: 'a, FA, FL, FG, FO, FS, FP, FT>(
        &mut self,
        config: GreedyConfig<D, FA, FL, FG, FO, FS, FP, FT>,
    ) where
        FA: for<'r> FnMut(&'r mut D, Vec3<i32>) -> f32 + 'a,
        FL: for<'r> FnMut(&'r mut D, Vec3<i32>) -> f32 + 'a,
        FG: for<'r> FnMut(&'r mut D, Vec3<i32>) -> f32 + 'a,
        FO: for<'r> FnMut(&'r mut D, Vec3<i32>) -> bool + 'a,
        FS: for<'r> FnMut(&'r mut D, Vec3<i32>, Vec3<i32>, Vec2<Vec3<i32>>) -> Option<(bool, M)>,
        FP: FnMut(Vec2<u16>, Vec2<Vec2<u16>>, Vec3<f32>, Vec2<Vec3<f32>>, Vec3<f32>, &M),
        FT: for<'r> FnMut(<A::SliceMut<'_> as Iterator>::Item, &'r mut D, Vec3<i32>, u8, u8, bool)
            + 'a,
    {
        span!(_guard, "push", "GreedyMesh::push");
        let cont = greedy_mesh(&mut self.atlas, &mut self.tex_size, self.max_size, config);
        self.suspended.push(cont);
    }

    pub fn finalize(self) -> (A, Vec2<u16>) {
        span!(_guard, "finalize", "GreedyMesh::finalize");
        let mut atlas_texture_data = A::blank_with_size(self.tex_size);
        self.suspended.into_iter().for_each(|cont| {
            cont(&mut atlas_texture_data, self.tex_size);
        });
        (atlas_texture_data, self.tex_size)
    }

    pub fn max_size(&self) -> Vec2<u16> {
        self.max_size
    }
}

fn greedy_mesh<
    'a,
    M: PartialEq,
    D: 'a,
    FA,
    FL,
    FG,
    FO,
    FS,
    FP,
    FT,
    A: AtlasData,
    Allocator: AtlasAllocator,
>(
    atlas: &mut Allocator,
    atlas_size: &mut Vec2<u16>,
    max_size: Vec2<u16>,
    GreedyConfig {
        mut data,
        draw_delta,
        greedy_size,
        greedy_size_cross,
        get_ao,
        get_light,
        get_glow,
        get_opacity,
        mut should_draw,
        mut push_quad,
        make_face_texel,
    }: GreedyConfig<D, FA, FL, FG, FO, FS, FP, FT>,
) -> Box<SuspendedMesh<'a, A>>
where
    FA: for<'r> FnMut(&'r mut D, Vec3<i32>) -> f32 + 'a,
    FL: for<'r> FnMut(&'r mut D, Vec3<i32>) -> f32 + 'a,
    FG: for<'r> FnMut(&'r mut D, Vec3<i32>) -> f32 + 'a,
    FO: for<'r> FnMut(&'r mut D, Vec3<i32>) -> bool + 'a,
    FS: for<'r> FnMut(&'r mut D, Vec3<i32>, Vec3<i32>, Vec2<Vec3<i32>>) -> Option<(bool, M)>,
    FP: FnMut(Vec2<u16>, Vec2<Vec2<u16>>, Vec3<f32>, Vec2<Vec3<f32>>, Vec3<f32>, &M),
    FT: for<'r> FnMut(<A::SliceMut<'_> as Iterator>::Item, &'r mut D, Vec3<i32>, u8, u8, bool) + 'a,
{
    span!(_guard, "greedy_mesh");
    let mut todo_rects = Vec::with_capacity(1024);

    // x (u = y, v = z)
    greedy_mesh_cross_section(
        Vec3::new(greedy_size.y, greedy_size.z, greedy_size_cross.x),
        |pos| {
            should_draw(
                &mut data,
                draw_delta + Vec3::new(pos.z, pos.x, pos.y),
                Vec3::unit_x(),
                Vec2::new(Vec3::unit_y(), Vec3::unit_z()),
            )
        },
        |pos, dim, &(faces_forward, ref meta)| {
            let pos = Vec3::new(pos.z, pos.x, pos.y);
            let uv = Vec2::new(Vec3::unit_y(), Vec3::unit_z());
            let norm = Vec3::unit_x();
            let atlas_pos = add_to_atlas(
                atlas,
                &mut todo_rects,
                pos,
                uv,
                dim,
                norm,
                faces_forward,
                max_size,
                atlas_size,
            );
            create_quad_greedy(
                pos,
                dim,
                uv,
                norm,
                faces_forward,
                meta,
                atlas_pos,
                |atlas_pos, dim, pos, draw_dim, norm, meta| {
                    push_quad(atlas_pos, dim, pos, draw_dim, norm, meta)
                },
            );
        },
    );

    // y (u = z, v = x)
    greedy_mesh_cross_section(
        Vec3::new(greedy_size.z, greedy_size.x, greedy_size_cross.y),
        |pos| {
            should_draw(
                &mut data,
                draw_delta + Vec3::new(pos.y, pos.z, pos.x),
                Vec3::unit_y(),
                Vec2::new(Vec3::unit_z(), Vec3::unit_x()),
            )
        },
        |pos, dim, &(faces_forward, ref meta)| {
            let pos = Vec3::new(pos.y, pos.z, pos.x);
            let uv = Vec2::new(Vec3::unit_z(), Vec3::unit_x());
            let norm = Vec3::unit_y();
            let atlas_pos = add_to_atlas(
                atlas,
                &mut todo_rects,
                pos,
                uv,
                dim,
                norm,
                faces_forward,
                max_size,
                atlas_size,
            );
            create_quad_greedy(
                pos,
                dim,
                uv,
                norm,
                faces_forward,
                meta,
                atlas_pos,
                |atlas_pos, dim, pos, draw_dim, norm, meta| {
                    push_quad(atlas_pos, dim, pos, draw_dim, norm, meta)
                },
            );
        },
    );

    // z (u = x, v = y)
    greedy_mesh_cross_section(
        Vec3::new(greedy_size.x, greedy_size.y, greedy_size_cross.z),
        |pos| {
            should_draw(
                &mut data,
                draw_delta + Vec3::new(pos.x, pos.y, pos.z),
                Vec3::unit_z(),
                Vec2::new(Vec3::unit_x(), Vec3::unit_y()),
            )
        },
        |pos, dim, &(faces_forward, ref meta)| {
            let pos = Vec3::new(pos.x, pos.y, pos.z);
            let uv = Vec2::new(Vec3::unit_x(), Vec3::unit_y());
            let norm = Vec3::unit_z();
            let atlas_pos = add_to_atlas(
                atlas,
                &mut todo_rects,
                pos,
                uv,
                dim,
                norm,
                faces_forward,
                max_size,
                atlas_size,
            );
            create_quad_greedy(
                pos,
                dim,
                uv,
                norm,
                faces_forward,
                meta,
                atlas_pos,
                |atlas_pos, dim, pos, draw_dim, norm, meta| {
                    push_quad(atlas_pos, dim, pos, draw_dim, norm, meta)
                },
            );
        },
    );

    Box::new(move |atlas_texture_data, cur_size| {
        let mut data = data;
        draw_texels::<_, A>(
            atlas_texture_data,
            cur_size,
            &mut data,
            todo_rects,
            draw_delta,
            get_ao,
            get_light,
            get_glow,
            get_opacity,
            make_face_texel,
        );
    })
}

fn greedy_mesh_cross_section<M: PartialEq>(
    dims: Vec3<usize>,
    mut draw_face: impl FnMut(Vec3<i32>) -> Option<M>,
    mut push_quads: impl FnMut(Vec3<usize>, Vec2<usize>, &M),
) {
    span!(_guard, "greedy_mesh_cross_section");
    let mut mask = (0..dims.y * dims.x).map(|_| None).collect::<Vec<_>>();
    (0..dims.z + 1).for_each(|d| {
        mask.iter_mut().enumerate().for_each(|(posi, mask)| {
            let i = posi % dims.x;
            let j = posi / dims.x;
            *mask = draw_face(Vec3::new(i as i32, j as i32, d as i32));
        });

        (0..dims.y).for_each(|j| {
            let mut i = 0;
            while i < dims.x {
                if let Some(ori) = &mask[j * dims.x + i] {
                    let width = 1 + mask[j * dims.x + i + 1..j * dims.x + dims.x]
                        .iter()
                        .take_while(move |&mask| mask.as_ref() == Some(ori))
                        .count();
                    let max_x = i + width;
                    let height = 1
                        + (j + 1..dims.y)
                            .take_while(|h| {
                                mask[h * dims.x + i..h * dims.x + max_x]
                                    .iter()
                                    .all(|mask| mask.as_ref() == Some(ori))
                            })
                            .count();
                    let max_y = j + height;
                    push_quads(Vec3::new(i, j, d), Vec2::new(width, height), ori);
                    (j..max_y).for_each(|l| {
                        mask[l * dims.x + i..l * dims.x + max_x]
                            .iter_mut()
                            .for_each(|mask| {
                                *mask = None;
                            });
                    });
                    i = max_x;
                } else {
                    i += 1;
                }
            }
        });
    });
}

fn add_to_atlas<Allocator: AtlasAllocator>(
    atlas: &mut Allocator,
    todo_rects: &mut Vec<TodoRect>,
    pos: Vec3<usize>,
    uv: Vec2<Vec3<u16>>,
    dim: Vec2<usize>,
    norm: Vec3<i16>,
    faces_forward: bool,
    max_size: Vec2<u16>,
    cur_size: &mut Vec2<u16>,
) -> AtlasRect {
    let atlas_rect = loop {
        let res = atlas.allocate(Vec2::new(dim.x as u16 + 1, dim.y as u16 + 1));
        if let Some(atlas_rect) = res {
            break atlas_rect;
        }
        let current_size = atlas.size();
        if current_size == max_size {
            panic!(
                "Could not add texture to atlas (pos={:?}, dim={:?}, max_size={:?})",
                pos, dim, max_size
            );
        }
        let new_size = max_size.map2(current_size, |max, current| {
            max.min(current.saturating_mul(2))
        });
        atlas.grow(new_size);
    };
    *cur_size = Vec2::new(
        cur_size.x.max(atlas_rect.max.x as u16),
        cur_size.y.max(atlas_rect.max.y as u16),
    );

    let norm = norm.map(i32::from);
    todo_rects.push((
        pos.map(|e| e as i32) + if faces_forward { -norm } else { Vec3::zero() },
        uv,
        atlas_rect,
        if faces_forward { norm } else { -norm },
    ));
    atlas_rect
}

fn draw_texels<D, A: AtlasData>(
    atlas_texture_data: &mut A,
    cur_size: Vec2<u16>,
    data: &mut D,
    todo_rects: Vec<TodoRect>,
    draw_delta: Vec3<i32>,
    mut get_ao: impl FnMut(&mut D, Vec3<i32>) -> f32,
    mut get_light: impl FnMut(&mut D, Vec3<i32>) -> f32,
    mut get_glow: impl FnMut(&mut D, Vec3<i32>) -> f32,
    mut get_opacity: impl FnMut(&mut D, Vec3<i32>) -> bool,
    mut make_face_texel: impl FnMut(
        <A::SliceMut<'_> as Iterator>::Item,
        &mut D,
        Vec3<i32>,
        u8,
        u8,
        bool,
    ),
) {
    todo_rects.into_iter().for_each(|(pos, uv, rect, delta)| {
        let width = (rect.max.x - rect.min.x) as u16;
        let height = (rect.max.y - rect.min.y) as u16;
        let left = rect.min.x as u16;
        let top = rect.min.y as u16;
        let uv = uv.map(|e| e.map(i32::from));
        let pos = pos + draw_delta;
        (0..height).for_each(|v| {
            let start = cur_size.x as usize * usize::from(top + v) + usize::from(left);
            (0..width)
                .zip(atlas_texture_data.slice_mut(start..start + usize::from(width)))
                .for_each(|(u, texel)| {
                    let pos = pos + uv.x * i32::from(u) + uv.y * i32::from(v);
                    let pos = pos
                        + if u + 1 == width { -uv.x } else { Vec3::zero() }
                        + if v + 1 == height { -uv.y } else { Vec3::zero() };
                    let uv = Vec2::new(
                        if u + 1 == width { -uv.x } else { uv.x },
                        if v + 1 == height { -uv.y } else { uv.y },
                    );

                    let light_pos = pos + delta;
                    let direct_u_opacity = get_opacity(data, light_pos - uv.x);
                    let direct_v_opacity = get_opacity(data, light_pos - uv.y);

                    let darkness = (get_light(data, light_pos)
                        + get_light(data, light_pos - uv.x)
                        + get_light(data, light_pos - uv.y)
                        + if direct_u_opacity || direct_v_opacity {
                            get_light(data, light_pos - uv.x - uv.y)
                        } else {
                            0.0
                        })
                        / 4.0;
                    let ao = (get_ao(data, light_pos)
                        + get_ao(data, light_pos - uv.x)
                        + get_ao(data, light_pos - uv.y)
                        + if direct_u_opacity || direct_v_opacity {
                            get_ao(data, light_pos - uv.x - uv.y)
                        } else {
                            0.0
                        })
                        / 4.0;
                    let glowiness = (get_glow(data, light_pos)
                        + get_glow(data, light_pos - uv.x)
                        + get_glow(data, light_pos - uv.y)
                        + if direct_u_opacity || direct_v_opacity {
                            get_glow(data, light_pos - uv.x - uv.y)
                        } else {
                            0.0
                        })
                        / 4.0;
                    let light = (darkness * 31.5) as u8;
                    let glow = (glowiness * 31.5) as u8;
                    let ao = ao > 0.7;
                    make_face_texel(texel, data, pos, light, glow, ao);
                });
        });
    });
}

fn create_quad_greedy<M>(
    origin: Vec3<usize>,
    dim: Vec2<usize>,
    uv: Vec2<Vec3<u16>>,
    norm: Vec3<i16>,
    faces_forward: bool,
    meta: &M,
    atlas_pos: AtlasRect,
    mut push_quad: impl FnMut(Vec2<u16>, Vec2<Vec2<u16>>, Vec3<f32>, Vec2<Vec3<f32>>, Vec3<f32>, &M),
) {
    let origin = origin.map(|e| e as f32);
    let draw_dim = uv.map2(dim.map(|e| e as f32), |e, f| e.map(f32::from) * f);
    let dim = Vec2::new(Vec2::new(dim.x as u16, 0), Vec2::new(0, dim.y as u16));
    let (draw_dim, dim, norm) = if faces_forward {
        (draw_dim, dim, norm)
    } else {
        (
            Vec2::new(draw_dim.y, draw_dim.x),
            Vec2::new(dim.y, dim.x),
            -norm,
        )
    };
    let norm = norm.map(f32::from);
    let atlas_pos = Vec2::new(atlas_pos.min.x as u16, atlas_pos.min.y as u16);
    push_quad(atlas_pos, dim, origin, draw_dim, norm, meta);
}

pub fn create_quad<O: Vertex, M>(
    atlas_pos: Vec2<u16>,
    dim: Vec2<Vec2<u16>>,
    origin: Vec3<f32>,
    draw_dim: Vec2<Vec3<f32>>,
    norm: Vec3<f32>,
    meta: &M,
    mut create_vertex: impl FnMut(Vec2<u16>, Vec3<f32>, Vec3<f32>, &M) -> O,
) -> Quad<O> {
    Quad::new(
        create_vertex(atlas_pos, origin, norm, meta),
        create_vertex(atlas_pos + dim.x, origin + draw_dim.x, norm, meta),
        create_vertex(
            atlas_pos + dim.x + dim.y,
            origin + draw_dim.x + draw_dim.y,
            norm,
            meta,
        ),
        create_vertex(atlas_pos + dim.y, origin + draw_dim.y, norm, meta),
    )
}
