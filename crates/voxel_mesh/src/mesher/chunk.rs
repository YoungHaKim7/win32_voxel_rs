//! Greedy, smooth-lit, and custom-fixture voxel chunk meshing with 3×3 cross-chunk light BFS.

use super::*;

/// Contiguous vertical slice of voxel IDs, sky light, block light, and water depth covering
/// `[y_lo, y_hi]` (inclusive) with a 1-voxel horizontal border for neighbor sampling.
#[derive(Clone)]
pub(super) struct LightWindow {
    y_lo: usize,
    y_hi: usize, // inclusive
    blocks: Vec<u16>,
    sky: Vec<u8>,
    block_light: Vec<u8>,
    water_depth: Vec<u8>,
}

/// Reusable thread-local BFS queues, 2D greedy-meshing mask buffer, and `LightWindow` pool.
pub(super) struct MesherScratch {
    sky_q: VecDeque<usize>,
    blk_q: VecDeque<usize>,
    mask: Vec<u32>,
    ext_blocks: Vec<u16>,
    ext_light: Vec<u8>,
    ext_q: VecDeque<usize>,
    light_pool: Vec<LightWindow>,
}

thread_local! {
    static MESHER_SCRATCH: std::cell::RefCell<MesherScratch> = std::cell::RefCell::new(MesherScratch {
        sky_q: VecDeque::with_capacity(512),
        blk_q: VecDeque::with_capacity(256),
        mask: vec![0u32; SECTION_SIZE_Y * CHUNK_SIZE_X],
        ext_blocks: Vec::new(),
        ext_light: Vec::new(),
        ext_q: VecDeque::with_capacity(512),
        light_pool: Vec::with_capacity(4),
    });
}

/// RAII guard that borrows the thread-local 2D greedy-meshing mask and returns its capacity on drop.
pub(super) struct ScratchMask(Vec<u32>);

impl ScratchMask {
    fn take(len: usize) -> Self {
        let mut mask = MESHER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            std::mem::take(&mut scratch.mask)
        });
        if mask.len() < len {
            mask.resize(len, 0);
        } else {
            mask[..len].fill(0);
        }
        Self(mask)
    }
}

impl std::ops::Deref for ScratchMask {
    type Target = Vec<u32>;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ScratchMask {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ScratchMask {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.0);
        if !buf.is_empty() {
            MESHER_SCRATCH.with(|cell| {
                if let Ok(mut scratch) = cell.try_borrow_mut() {
                    if buf.capacity() >= scratch.mask.capacity() {
                        scratch.mask = buf;
                    }
                }
            });
        }
    }
}

impl LightWindow {
    #[inline(always)]
    fn idx(&self, gx: usize, gy: usize, gz: usize) -> usize {
        gy * LIGHT_XZ + gz * LIGHT_W + gx
    }

    #[inline(always)]
    fn block_at_local(&self, lx: usize, ly: usize, lz: usize) -> u16 {
        if ly < self.y_lo || ly > self.y_hi || lx >= CHUNK_SIZE_X || lz >= CHUNK_SIZE_Z {
            return BLOCK_AIR;
        }
        self.blocks[self.idx(lx + 1, ly - self.y_lo, lz + 1)]
    }

    #[inline(always)]
    fn block_at_padded(&self, lx: isize, ly: isize, lz: isize) -> Option<u16> {
        if ly < self.y_lo as isize
            || ly > self.y_hi as isize
            || lx < -1
            || lx > CHUNK_SIZE_X as isize
            || lz < -1
            || lz > CHUNK_SIZE_Z as isize
        {
            return None;
        }
        Some(
            self.blocks[self.idx(
                (lx + 1) as usize,
                (ly as usize) - self.y_lo,
                (lz + 1) as usize,
            )],
        )
    }

    /// Builds and solves sky light, block light, and water depth for `[y_lo, y_hi]` using the
    /// center chunk and all 8 loaded neighbor chunks.
    fn build(chunk: &VoxelChunk, neighbors: &ChunkNeighbors, y_lo: usize, y_hi: usize) -> Self {
        let h = y_hi - y_lo + 1;
        let len = h * LIGHT_XZ;
        let (mut blocks, mut sky, mut block_light, mut water_depth) = MESHER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if let Some(mut pooled) = scratch.light_pool.pop() {
                pooled.blocks.clear();
                pooled.blocks.resize(len, BLOCK_AIR);
                pooled.sky.clear();
                pooled.sky.resize(len, 0);
                pooled.block_light.clear();
                pooled.block_light.resize(len, 0);
                pooled.water_depth.clear();
                pooled.water_depth.resize(len, 0);
                (
                    pooled.blocks,
                    pooled.sky,
                    pooled.block_light,
                    pooled.water_depth,
                )
            } else {
                (
                    vec![BLOCK_AIR; len],
                    vec![0u8; len],
                    vec![0u8; len],
                    vec![0u8; len],
                )
            }
        });

        let sy0 = (y_lo / SECTION_SIZE_Y) as i32;
        let sy1 = (y_hi / SECTION_SIZE_Y) as i32;

        // Populate interior + 1-voxel cardinal neighbor border.
        let mut has_emissive_interior = false;

        for sy in sy0..=sy1 {
            let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
            let ry_start = y_lo.saturating_sub(sec_y0);
            let ry_end = ((y_hi + 1).saturating_sub(sec_y0)).min(SECTION_SIZE_Y);
            if let Some(sec) = chunk.section(sy) {
                if !sec.is_all_air() {
                    if sec.has_emissive_blocks() {
                        has_emissive_interior = true;
                    }
                    match sec {
                        ChunkSection::Uniform(b_ref) => {
                            let b = *b_ref;
                            if b != BLOCK_AIR {
                                for ry in ry_start..ry_end {
                                    let gy = (sec_y0 + ry) - y_lo;
                                    let base = gy * LIGHT_XZ;
                                    for lz in 0..CHUNK_SIZE_Z {
                                        let row = base + (lz + 1) * LIGHT_W + 1;
                                        blocks[row..row + CHUNK_SIZE_X].fill(b);
                                    }
                                }
                            }
                        }
                        ChunkSection::Dense(vec) => {
                            let xz = CHUNK_SIZE_X * CHUNK_SIZE_Z;
                            for ry in ry_start..ry_end {
                                let gy = (sec_y0 + ry) - y_lo;
                                let src_ry = ry * xz;
                                let dst_gy = gy * LIGHT_XZ;
                                for lz in 0..CHUNK_SIZE_Z {
                                    let src_row = src_ry + lz * CHUNK_SIZE_X;
                                    let dst_row = dst_gy + (lz + 1) * LIGHT_W + 1;
                                    blocks[dst_row..dst_row + CHUNK_SIZE_X]
                                        .copy_from_slice(&vec[src_row..src_row + CHUNK_SIZE_X]);
                                }
                            }
                        }
                    }
                }
            }

            // Fill 1-voxel borders from cardinal neighbor chunks
            if let Some(nx) = neighbors.neg_x.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    for lz in 0..CHUNK_SIZE_Z {
                        blocks[gy * LIGHT_XZ + (lz + 1) * LIGHT_W] =
                            nx.get(CHUNK_SIZE_X - 1, ry, lz);
                    }
                }
            }
            if let Some(px) = neighbors.pos_x.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    for lz in 0..CHUNK_SIZE_Z {
                        blocks[gy * LIGHT_XZ + (lz + 1) * LIGHT_W + (CHUNK_SIZE_X + 1)] =
                            px.get(0, ry, lz);
                    }
                }
            }
            if let Some(nz) = neighbors.neg_z.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    for lx in 0..CHUNK_SIZE_X {
                        blocks[gy * LIGHT_XZ + (lx + 1)] = nz.get(lx, ry, CHUNK_SIZE_Z - 1);
                    }
                }
            }
            if let Some(pz) = neighbors.pos_z.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    for lx in 0..CHUNK_SIZE_X {
                        blocks[gy * LIGHT_XZ + (CHUNK_SIZE_Z + 1) * LIGHT_W + (lx + 1)] =
                            pz.get(lx, ry, 0);
                    }
                }
            }
            // Fill 4 diagonal corner columns
            if let Some(nxnz) = neighbors.neg_x_neg_z.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    blocks[gy * LIGHT_XZ] = nxnz.get(CHUNK_SIZE_X - 1, ry, CHUNK_SIZE_Z - 1);
                }
            }
            if let Some(pxnz) = neighbors.pos_x_neg_z.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    blocks[gy * LIGHT_XZ + (LIGHT_W - 1)] = pxnz.get(0, ry, CHUNK_SIZE_Z - 1);
                }
            }
            if let Some(nxpz) = neighbors.neg_x_pos_z.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    blocks[gy * LIGHT_XZ + (LIGHT_D - 1) * LIGHT_W] =
                        nxpz.get(CHUNK_SIZE_X - 1, ry, 0);
                }
            }
            if let Some(pxpz) = neighbors.pos_x_pos_z.as_ref().and_then(|c| c.section(sy)) {
                for ry in ry_start..ry_end {
                    let gy = (sec_y0 + ry) - y_lo;
                    blocks[gy * LIGHT_XZ + (LIGHT_D - 1) * LIGHT_W + (LIGHT_W - 1)] =
                        pxpz.get(0, ry, 0);
                }
            }
        }

        // Initial sky light entering at y_hi + 1 from sections above `y_hi`.
        let mut col_top_sky = [15u8; LIGHT_XZ];
        let mut col_top_water_depth = [0u8; LIGHT_XZ];
        let top_sy = ((y_hi + 1) / SECTION_SIZE_Y) as i32;
        let max_pop_sy = [
            chunk.max_section_y(),
            neighbors.neg_x.as_deref().and_then(|c| c.max_section_y()),
            neighbors.pos_x.as_deref().and_then(|c| c.max_section_y()),
            neighbors.neg_z.as_deref().and_then(|c| c.max_section_y()),
            neighbors.pos_z.as_deref().and_then(|c| c.max_section_y()),
            neighbors
                .neg_x_neg_z
                .as_deref()
                .and_then(|c| c.max_section_y()),
            neighbors
                .pos_x_neg_z
                .as_deref()
                .and_then(|c| c.max_section_y()),
            neighbors
                .neg_x_pos_z
                .as_deref()
                .and_then(|c| c.max_section_y()),
            neighbors
                .pos_x_pos_z
                .as_deref()
                .and_then(|c| c.max_section_y()),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(-1);

        if max_pop_sy >= top_sy {
            for gz in 0..LIGHT_D {
                for gx in 0..LIGHT_W {
                    let gidx = gz * LIGHT_W + gx;
                    let (src_chunk, cx_loc, cz_loc) = if gx == 0 && gz == 0 {
                        match neighbors.neg_x_neg_z.as_deref() {
                            Some(c) => (c, CHUNK_SIZE_X - 1, CHUNK_SIZE_Z - 1),
                            None => continue,
                        }
                    } else if gx == LIGHT_W - 1 && gz == 0 {
                        match neighbors.pos_x_neg_z.as_deref() {
                            Some(c) => (c, 0, CHUNK_SIZE_Z - 1),
                            None => continue,
                        }
                    } else if gx == 0 && gz == LIGHT_D - 1 {
                        match neighbors.neg_x_pos_z.as_deref() {
                            Some(c) => (c, CHUNK_SIZE_X - 1, 0),
                            None => continue,
                        }
                    } else if gx == LIGHT_W - 1 && gz == LIGHT_D - 1 {
                        match neighbors.pos_x_pos_z.as_deref() {
                            Some(c) => (c, 0, 0),
                            None => continue,
                        }
                    } else if gx == 0 {
                        match neighbors.neg_x.as_deref() {
                            Some(c) => (c, CHUNK_SIZE_X - 1, gz - 1),
                            None => continue,
                        }
                    } else if gx == LIGHT_W - 1 {
                        match neighbors.pos_x.as_deref() {
                            Some(c) => (c, 0, gz - 1),
                            None => continue,
                        }
                    } else if gz == 0 {
                        match neighbors.neg_z.as_deref() {
                            Some(c) => (c, gx - 1, CHUNK_SIZE_Z - 1),
                            None => continue,
                        }
                    } else if gz == LIGHT_D - 1 {
                        match neighbors.pos_z.as_deref() {
                            Some(c) => (c, gx - 1, 0),
                            None => continue,
                        }
                    } else {
                        (chunk, gx - 1, gz - 1)
                    };

                    let mut cur_sky = 15u8;
                    let mut cur_wdepth = 0u8;
                    for sy in (top_sy..=max_pop_sy).rev() {
                        let Some(sec) = src_chunk.section(sy) else {
                            continue;
                        };
                        let ry_min = if sy == top_sy {
                            (y_hi + 1) - (sy as usize) * SECTION_SIZE_Y
                        } else {
                            0
                        };
                        match sec {
                            ChunkSection::Uniform(b_ref) => {
                                let b = *b_ref;
                                if b == BLOCK_AIR {
                                    continue;
                                }
                                let steps = (SECTION_SIZE_Y - ry_min) as u8;
                                if is_block_opaque(b) {
                                    cur_sky = 0;
                                    cur_wdepth = 0;
                                    break;
                                } else if let Some(fdef) = fluid_def_of_block(b) {
                                    if fdef.blocks_skylight {
                                        cur_sky = 0;
                                        cur_wdepth = 0;
                                        break;
                                    } else {
                                        cur_sky = cur_sky.saturating_sub(steps);
                                        cur_wdepth = cur_wdepth.saturating_add(steps).min(15);
                                    }
                                } else if b == BLOCK_ICE {
                                    cur_sky = cur_sky.saturating_sub(steps);
                                } else if is_submerged_aquatic_block(b) {
                                    cur_sky = cur_sky.saturating_sub(steps);
                                    cur_wdepth = cur_wdepth.saturating_add(steps).min(15);
                                } else if is_tree_leaf_block(b) {
                                    cur_sky = cur_sky.saturating_sub(steps.saturating_mul(2));
                                }
                            }
                            ChunkSection::Dense(vec) => {
                                let xz = CHUNK_SIZE_X * CHUNK_SIZE_Z;
                                let col_off = cz_loc * CHUNK_SIZE_X + cx_loc;
                                for ry in (ry_min..SECTION_SIZE_Y).rev() {
                                    let b = vec[ry * xz + col_off];
                                    if is_block_opaque(b) {
                                        cur_sky = 0;
                                        cur_wdepth = 0;
                                        break;
                                    } else if let Some(fdef) = fluid_def_of_block(b) {
                                        if fdef.blocks_skylight {
                                            cur_sky = 0;
                                            cur_wdepth = 0;
                                            break;
                                        } else {
                                            cur_sky = cur_sky.saturating_sub(1);
                                            cur_wdepth = (cur_wdepth + 1).min(15);
                                        }
                                    } else if b == BLOCK_ICE {
                                        cur_sky = cur_sky.saturating_sub(1);
                                    } else if is_submerged_aquatic_block(b) {
                                        cur_sky = cur_sky.saturating_sub(1);
                                        cur_wdepth = (cur_wdepth + 1).min(15);
                                    } else if is_tree_leaf_block(b) {
                                        cur_sky = cur_sky.saturating_sub(2);
                                    }
                                }
                                if cur_sky == 0 && cur_wdepth == 0 {
                                    break;
                                }
                            }
                        }
                    }
                    col_top_sky[gidx] = cur_sky;
                    col_top_water_depth[gidx] = cur_wdepth;
                }
            }
        }

        // Top-down vertical skylight & water depth pass inside the window
        for gz in 0..LIGHT_D {
            for gx in 0..LIGHT_W {
                let gidx = gz * LIGHT_W + gx;
                let mut cur_sky = col_top_sky[gidx];
                let mut cur_wdepth = col_top_water_depth[gidx];
                for gy in (0..h).rev() {
                    let i = gy * LIGHT_XZ + gidx;
                    let b = blocks[i];
                    if is_block_opaque(b) {
                        cur_sky = 0;
                        cur_wdepth = 0;
                        sky[i] = 0;
                        water_depth[i] = 0;
                    } else if let Some(fdef) = fluid_def_of_block(b) {
                        if fdef.blocks_skylight {
                            cur_sky = 0;
                            cur_wdepth = 0;
                            sky[i] = 0;
                            water_depth[i] = 0;
                        } else {
                            cur_wdepth = (cur_wdepth + 1).min(15);
                            water_depth[i] = cur_wdepth;
                            sky[i] = cur_sky;
                            cur_sky = cur_sky.saturating_sub(1);
                        }
                    } else if is_submerged_aquatic_block(b) {
                        cur_wdepth = (cur_wdepth + 1).min(15);
                        water_depth[i] = cur_wdepth;
                        sky[i] = cur_sky;
                        cur_sky = cur_sky.saturating_sub(1);
                    } else {
                        cur_wdepth = 0;
                        water_depth[i] = 0;
                        sky[i] = cur_sky;
                        if b == BLOCK_ICE {
                            cur_sky = cur_sky.saturating_sub(1);
                        } else if is_tree_leaf_block(b) {
                            cur_sky = cur_sky.saturating_sub(2);
                        }
                    }
                }
            }
        }

        // Cross-chunk neighbor sky-light injection for wide floating overhangs (e.g. Sky Isles)
        // whose center chunk has col_top_sky == 0 while adjacent chunks have open outdoor sky.
        {
            let mut has_dark_border = false;
            for gx in 0..LIGHT_W {
                if col_top_sky[gx] == 0 || col_top_sky[(LIGHT_D - 1) * LIGHT_W + gx] == 0 {
                    has_dark_border = true;
                    break;
                }
            }
            if !has_dark_border {
                for gz in 1..(LIGHT_D - 1) {
                    if col_top_sky[gz * LIGHT_W] == 0
                        || col_top_sky[gz * LIGHT_W + (LIGHT_W - 1)] == 0
                    {
                        has_dark_border = true;
                        break;
                    }
                }
            }
            if has_dark_border {
                let sides: [(usize, Option<&VoxelChunk>); 4] = [
                    (0, neighbors.neg_x.as_deref()),
                    (1, neighbors.pos_x.as_deref()),
                    (2, neighbors.neg_z.as_deref()),
                    (3, neighbors.pos_z.as_deref()),
                ];
                for (side, opt_nc) in sides {
                    let Some(nc) = opt_nc else {
                        continue;
                    };
                    let top_op = compute_chunk_top_opaque_y(nc);
                    for span_idx in 0..CHUNK_SIZE_X {
                        let (gx, gz) = match side {
                            0 => (0, span_idx + 1),
                            1 => (LIGHT_W - 1, span_idx + 1),
                            2 => (span_idx + 1, 0),
                            _ => (span_idx + 1, LIGHT_D - 1),
                        };
                        let gidx = gz * LIGHT_W + gx;
                        if col_top_sky[gidx] != 0 {
                            continue;
                        }
                        for gy in 0..h {
                            let wy = y_lo + gy;
                            if wy >= CHUNK_SIZE_Y {
                                break;
                            }
                            let i = gy * LIGHT_XZ + gidx;
                            if sky[i] != 0 || is_block_opaque(blocks[i]) {
                                continue;
                            }
                            let wy_i = wy as i32;
                            for d in 1..=14usize {
                                let (nx, nz) = match side {
                                    0 => (15 - d, span_idx),
                                    1 => (d, span_idx),
                                    2 => (span_idx, 15 - d),
                                    _ => (span_idx, d),
                                };
                                if is_block_opaque(nc.get(nx, wy, nz)) {
                                    break;
                                }
                                if wy_i > top_op[nz * CHUNK_SIZE_X + nx] {
                                    let sl = (15 - d) as u8;
                                    if sl > sky[i] {
                                        sky[i] = sl;
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Seed & run skylight + block light BFS using thread-local scratch queues
        MESHER_SCRATCH.with(|scratch_cell| {
            let mut scratch = scratch_cell.borrow_mut();
            let sky_q = &mut scratch.sky_q;
            sky_q.clear();
            for gy in 0..h {
                let gy_base = gy * LIGHT_XZ;
                for gz in 0..LIGHT_D {
                    let row_base = gy_base + gz * LIGHT_W;
                    for gx in 0..LIGHT_W {
                        let i = row_base + gx;
                        let s = sky[i];
                        if s <= 1 {
                            continue;
                        }
                        let need_spread = (gx + 1 < LIGHT_W
                            && !is_block_opaque(blocks[i + 1])
                            && sky[i + 1] + 1 < s)
                            || (gx > 0 && !is_block_opaque(blocks[i - 1]) && sky[i - 1] + 1 < s)
                            || (gz + 1 < LIGHT_D
                                && !is_block_opaque(blocks[i + LIGHT_W])
                                && sky[i + LIGHT_W] + 1 < s)
                            || (gz > 0
                                && !is_block_opaque(blocks[i - LIGHT_W])
                                && sky[i - LIGHT_W] + 1 < s)
                            || (gy + 1 < h
                                && !is_block_opaque(blocks[i + LIGHT_XZ])
                                && sky[i + LIGHT_XZ] + 1 < s)
                            || (gy > 0
                                && !is_block_opaque(blocks[i - LIGHT_XZ])
                                && sky[i - LIGHT_XZ] + 1 < s);
                        if need_spread {
                            sky_q.push_back(i);
                        }
                    }
                }
            }

            while let Some(i) = sky_q.pop_front() {
                let cur_s = sky[i];
                if cur_s <= 1 {
                    continue;
                }
                let gy = i / LIGHT_XZ;
                let rem = i - gy * LIGHT_XZ;
                let gz = rem / LIGHT_W;
                let gx = rem - gz * LIGHT_W;

                let try_spread =
                    |nidx: usize, blocks: &[u16], sky: &mut [u8], sky_q: &mut VecDeque<usize>| {
                        let nb = blocks[nidx];
                        if is_block_opaque(nb) {
                            return;
                        }
                        let att = block_light_attenuation(nb);
                        let next_s = cur_s.saturating_sub(att);
                        if next_s > sky[nidx] {
                            sky[nidx] = next_s;
                            if next_s > 1 {
                                sky_q.push_back(nidx);
                            }
                        }
                    };

                if gx + 1 < LIGHT_W {
                    try_spread(i + 1, &blocks, &mut sky, sky_q);
                }
                if gx > 0 {
                    try_spread(i - 1, &blocks, &mut sky, sky_q);
                }
                if gz + 1 < LIGHT_D {
                    try_spread(i + LIGHT_W, &blocks, &mut sky, sky_q);
                }
                if gz > 0 {
                    try_spread(i - LIGHT_W, &blocks, &mut sky, sky_q);
                }
                if gy + 1 < h {
                    try_spread(i + LIGHT_XZ, &blocks, &mut sky, sky_q);
                }
                if gy > 0 {
                    try_spread(i - LIGHT_XZ, &blocks, &mut sky, sky_q);
                }
            }

            // Seed & flood-fill interior block light first.
            let has_interior_src = has_emissive_interior;
            {
                let blk_q = &mut scratch.blk_q;
                blk_q.clear();
                if has_interior_src {
                    for (i, &b) in blocks.iter().enumerate() {
                        let em = block_light_emission(b);
                        if em > 0 && em > block_light[i] {
                            block_light[i] = em;
                            blk_q.push_back(i);
                        }
                    }
                }

                while let Some(i) = blk_q.pop_front() {
                    let cur_l = block_light[i];
                    if cur_l <= 1 {
                        continue;
                    }
                    let gy = i / LIGHT_XZ;
                    let rem = i - gy * LIGHT_XZ;
                    let gz = rem / LIGHT_W;
                    let gx = rem - gz * LIGHT_W;

                    let try_spread =
                        |nidx: usize,
                         blocks: &[u16],
                         block_light: &mut [u8],
                         blk_q: &mut VecDeque<usize>| {
                            let nb = blocks[nidx];
                            if is_block_opaque(nb) {
                                return;
                            }
                            let att = block_light_attenuation(nb);
                            let next_l = cur_l.saturating_sub(att);
                            if next_l > block_light[nidx] {
                                block_light[nidx] = next_l;
                                if next_l > 1 {
                                    blk_q.push_back(nidx);
                                }
                            }
                        };

                    if gx + 1 < LIGHT_W {
                        try_spread(i + 1, &blocks, &mut block_light, blk_q);
                    }
                    if gx > 0 {
                        try_spread(i - 1, &blocks, &mut block_light, blk_q);
                    }
                    if gz + 1 < LIGHT_D {
                        try_spread(i + LIGHT_W, &blocks, &mut block_light, blk_q);
                    }
                    if gz > 0 {
                        try_spread(i - LIGHT_W, &blocks, &mut block_light, blk_q);
                    }
                    if gy + 1 < h {
                        try_spread(i + LIGHT_XZ, &blocks, &mut block_light, blk_q);
                    }
                    if gy > 0 {
                        try_spread(i - LIGHT_XZ, &blocks, &mut block_light, blk_q);
                    }
                }
            }

            // Full 3D cross-chunk BFS for emissives in all 8 surrounding chunks (cardinals + diagonals),
            // preserving true occlusion around cave steps, corners, and walls without light leaks or
            // sudden chunk-border cutoffs.
            // Uses a 46xHx46 extended grid (EX_PAD = 15 on each side) so emitters up to 15 blocks
            // outside the chunk boundary propagate through actual neighbor geometry before being
            // copied back into the 18xHx18 LightWindow.
            const EX_PAD: usize = 15;
            const EXT_W: usize = CHUNK_SIZE_X + EX_PAD * 2; // 46: lx in -15..31
            const EXT_D: usize = CHUNK_SIZE_Z + EX_PAD * 2; // 46: lz in -15..31
            const EXT_XZ: usize = EXT_W * EXT_D;

            let scan_y_lo = y_lo.saturating_sub(15);
            let scan_y_hi = (y_hi + 15).min(CHUNK_SIZE_Y - 1);
            let scan_sy0 = (scan_y_lo / SECTION_SIZE_Y) as i32;
            let scan_sy1 = (scan_y_hi / SECTION_SIZE_Y) as i32;

            let neighbor_grid: [(isize, isize, Option<&VoxelChunk>); 8] = [
                (-1, 0, neighbors.neg_x.as_deref()),
                (1, 0, neighbors.pos_x.as_deref()),
                (0, -1, neighbors.neg_z.as_deref()),
                (0, 1, neighbors.pos_z.as_deref()),
                (-1, -1, neighbors.neg_x_neg_z.as_deref()),
                (1, -1, neighbors.pos_x_neg_z.as_deref()),
                (-1, 1, neighbors.neg_x_pos_z.as_deref()),
                (1, 1, neighbors.pos_x_pos_z.as_deref()),
            ];

            let mut neighbor_emissives: Vec<(usize, usize, usize, u8)> = Vec::new();

            for &(dcx, dcz, opt_nc) in &neighbor_grid {
                let Some(nc) = opt_nc else {
                    continue;
                };
                let (lx_lo, lx_hi) = match dcx {
                    -1 => (1, CHUNK_SIZE_X),
                    0 => (0, CHUNK_SIZE_X),
                    _ => (0, CHUNK_SIZE_X - 1),
                };
                let (lz_lo, lz_hi) = match dcz {
                    -1 => (1, CHUNK_SIZE_Z),
                    0 => (0, CHUNK_SIZE_Z),
                    _ => (0, CHUNK_SIZE_Z - 1),
                };
                for sy in scan_sy0..=scan_sy1 {
                    let Some(sec) = nc.section(sy) else {
                        continue;
                    };
                    if !sec.has_emissive_blocks() {
                        continue;
                    }
                    let nc_sec_below = (sy > 0).then(|| nc.section(sy - 1)).flatten();
                    let nc_sec_above = nc.section(sy + 1);
                    let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
                    let ry_start = scan_y_lo.saturating_sub(sec_y0);
                    let ry_end = ((scan_y_hi + 1).saturating_sub(sec_y0)).min(SECTION_SIZE_Y);
                    for ry in ry_start..ry_end {
                        let ly = sec_y0 + ry;
                        for lz_n in lz_lo..lz_hi {
                            let lz = dcz * (CHUNK_SIZE_Z as isize) + (lz_n as isize);
                            let dz = if lz < -1 {
                                (-1 - lz) as usize
                            } else if lz > CHUNK_SIZE_Z as isize {
                                (lz - CHUNK_SIZE_Z as isize) as usize
                            } else {
                                0
                            };
                            for lx_n in lx_lo..lx_hi {
                                let b = sec.get(lx_n, ry, lz_n);
                                let em = block_light_emission(b);
                                if em <= 1 {
                                    continue;
                                }
                                let lx = dcx * (CHUNK_SIZE_X as isize) + (lx_n as isize);
                                let dx = if lx < -1 {
                                    (-1 - lx) as usize
                                } else if lx > CHUNK_SIZE_X as isize {
                                    (lx - CHUNK_SIZE_X as isize) as usize
                                } else {
                                    0
                                };
                                let dy = if ly < y_lo {
                                    y_lo - ly
                                } else {
                                    ly.saturating_sub(y_hi)
                                };
                                if dx + dz + dy >= em as usize {
                                    continue;
                                }
                                // Skip buried opaque emitters sealed inside solid rock on all 6 sides.
                                if is_block_opaque(b)
                                    && lx_n > 0
                                    && lx_n + 1 < CHUNK_SIZE_X
                                    && lz_n > 0
                                    && lz_n + 1 < CHUNK_SIZE_Z
                                {
                                    let op_px = is_block_opaque(sec.get(lx_n + 1, ry, lz_n));
                                    let op_nx = is_block_opaque(sec.get(lx_n - 1, ry, lz_n));
                                    let op_pz = is_block_opaque(sec.get(lx_n, ry, lz_n + 1));
                                    let op_nz = is_block_opaque(sec.get(lx_n, ry, lz_n - 1));
                                    let op_py = is_block_opaque(if ry + 1 < SECTION_SIZE_Y {
                                        sec.get(lx_n, ry + 1, lz_n)
                                    } else {
                                        nc_sec_above.map_or(BLOCK_AIR, |s| s.get(lx_n, 0, lz_n))
                                    });
                                    let op_ny = if sy == 0 && ry == 0 {
                                        true
                                    } else {
                                        is_block_opaque(if ry > 0 {
                                            sec.get(lx_n, ry - 1, lz_n)
                                        } else {
                                            nc_sec_below.map_or(BLOCK_AIR, |s| {
                                                s.get(lx_n, SECTION_SIZE_Y - 1, lz_n)
                                            })
                                        })
                                    };
                                    if op_px && op_nx && op_pz && op_nz && op_py && op_ny {
                                        continue;
                                    }
                                }
                                let ex = (lx + EX_PAD as isize) as usize;
                                let ez = (lz + EX_PAD as isize) as usize;
                                neighbor_emissives.push((ex, ly, ez, em));
                            }
                        }
                    }
                }
            }

            if !neighbor_emissives.is_empty() {
                neighbor_emissives.sort_unstable_by_key(|&(_, ly, _, _)| ly);
                let MesherScratch {
                    ext_blocks,
                    ext_light,
                    ext_q,
                    ..
                } = &mut *scratch;

                let mut c_start = 0usize;
                while c_start < neighbor_emissives.len() {
                    let mut c_end = c_start + 1;
                    while c_end < neighbor_emissives.len()
                        && neighbor_emissives[c_end].1 - neighbor_emissives[c_end - 1].1 <= 32
                    {
                        c_end += 1;
                    }
                    let cluster = &neighbor_emissives[c_start..c_end];
                    let min_em_y = cluster[0].1;
                    let max_em_y = cluster[cluster.len() - 1].1;
                    c_start = c_end;

                    let ext_y_lo = min_em_y.saturating_sub(15);
                    let ext_y_hi = (max_em_y + 15).min(CHUNK_SIZE_Y - 1);
                    let ext_h = ext_y_hi - ext_y_lo + 1;
                    let ext_len = ext_h * EXT_XZ;

                    let ext_sy0 = (ext_y_lo / SECTION_SIZE_Y) as i32;
                    let ext_sy1 = (ext_y_hi / SECTION_SIZE_Y) as i32;

                    ext_blocks.clear();
                    ext_blocks.resize(ext_len, BLOCK_AIR);
                    ext_light.clear();
                    ext_light.resize(ext_len, 0);
                    ext_q.clear();

                    let mut fill_grid_chunk = |dcx: isize, dcz: isize, src: &VoxelChunk| {
                        let (lx_lo, lx_hi, ex_base) = match dcx {
                            -1 => (1usize, CHUNK_SIZE_X, 0usize),
                            0 => (0usize, CHUNK_SIZE_X, EX_PAD),
                            _ => (0usize, CHUNK_SIZE_X - 1, EX_PAD + CHUNK_SIZE_X),
                        };
                        let (lz_lo, lz_hi, ez_base) = match dcz {
                            -1 => (1usize, CHUNK_SIZE_Z, 0usize),
                            0 => (0usize, CHUNK_SIZE_Z, EX_PAD),
                            _ => (0usize, CHUNK_SIZE_Z - 1, EX_PAD + CHUNK_SIZE_Z),
                        };
                        let copy_w = lx_hi - lx_lo;
                        for sy in ext_sy0..=ext_sy1 {
                            let Some(sec) = src.section(sy) else {
                                continue;
                            };
                            if sec.is_all_air() {
                                continue;
                            }
                            let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
                            let ry_start = ext_y_lo.saturating_sub(sec_y0);
                            let ry_end =
                                ((ext_y_hi + 1).saturating_sub(sec_y0)).min(SECTION_SIZE_Y);
                            match sec {
                                ChunkSection::Uniform(b_ref) => {
                                    let b = *b_ref;
                                    if b == BLOCK_AIR {
                                        continue;
                                    }
                                    for ry in ry_start..ry_end {
                                        let ey = (sec_y0 + ry) - ext_y_lo;
                                        let ey_off = ey * EXT_XZ;
                                        for lz_n in lz_lo..lz_hi {
                                            let ez = ez_base + (lz_n - lz_lo);
                                            let row = ey_off + ez * EXT_W + ex_base;
                                            ext_blocks[row..row + copy_w].fill(b);
                                        }
                                    }
                                }
                                ChunkSection::Dense(vec) => {
                                    let xz = CHUNK_SIZE_X * CHUNK_SIZE_Z;
                                    for ry in ry_start..ry_end {
                                        let ey = (sec_y0 + ry) - ext_y_lo;
                                        let ey_off = ey * EXT_XZ;
                                        let src_ry = ry * xz;
                                        for lz_n in lz_lo..lz_hi {
                                            let ez = ez_base + (lz_n - lz_lo);
                                            let src_row = src_ry + lz_n * CHUNK_SIZE_X + lx_lo;
                                            let dst_row = ey_off + ez * EXT_W + ex_base;
                                            ext_blocks[dst_row..dst_row + copy_w]
                                                .copy_from_slice(&vec[src_row..src_row + copy_w]);
                                        }
                                    }
                                }
                            }
                        }
                    };

                    fill_grid_chunk(0, 0, chunk);
                    for &(dcx, dcz, opt_nc) in &neighbor_grid {
                        if let Some(nc) = opt_nc {
                            fill_grid_chunk(dcx, dcz, nc);
                        }
                    }

                    for &(ex, ly, ez, em) in cluster {
                        let ey = ly - ext_y_lo;
                        let ei = ey * EXT_XZ + ez * EXT_W + ex;
                        if em > ext_light[ei] {
                            ext_light[ei] = em;
                            ext_q.push_back(ei);
                        }
                    }
                    if has_interior_src {
                        let copy_y_lo = y_lo.max(ext_y_lo);
                        let copy_y_hi = y_hi.min(ext_y_hi);
                        for wy in copy_y_lo..=copy_y_hi {
                            let ey = wy - ext_y_lo;
                            let gy = wy - y_lo;
                            for lz in 0..CHUNK_SIZE_Z {
                                let ez = lz + EX_PAD;
                                for lx in 0..CHUNK_SIZE_X {
                                    let b = blocks[gy * LIGHT_XZ + (lz + 1) * LIGHT_W + (lx + 1)];
                                    let em = block_light_emission(b);
                                    if em > 1 {
                                        let ei = ey * EXT_XZ + ez * EXT_W + (lx + EX_PAD);
                                        if em > ext_light[ei] {
                                            ext_light[ei] = em;
                                            ext_q.push_back(ei);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    while let Some(i) = ext_q.pop_front() {
                        let cur_l = ext_light[i];
                        if cur_l <= 1 {
                            continue;
                        }
                        let ey = i / EXT_XZ;
                        let rem = i - ey * EXT_XZ;
                        let ez = rem / EXT_W;
                        let ex = rem - ez * EXT_W;

                        let try_spread =
                            |nidx: usize,
                             ext_blocks: &[u16],
                             ext_light: &mut [u8],
                             ext_q: &mut VecDeque<usize>| {
                                let nb = ext_blocks[nidx];
                                if is_block_opaque(nb) {
                                    return;
                                }
                                let att = block_light_attenuation(nb);
                                let next_l = cur_l.saturating_sub(att);
                                if next_l > ext_light[nidx] {
                                    ext_light[nidx] = next_l;
                                    if next_l > 1 {
                                        ext_q.push_back(nidx);
                                    }
                                }
                            };

                        if ex + 1 < EXT_W {
                            try_spread(i + 1, ext_blocks, ext_light, ext_q);
                        }
                        if ex > 0 {
                            try_spread(i - 1, ext_blocks, ext_light, ext_q);
                        }
                        if ez + 1 < EXT_D {
                            try_spread(i + EXT_W, ext_blocks, ext_light, ext_q);
                        }
                        if ez > 0 {
                            try_spread(i - EXT_W, ext_blocks, ext_light, ext_q);
                        }
                        if ey + 1 < ext_h {
                            try_spread(i + EXT_XZ, ext_blocks, ext_light, ext_q);
                        }
                        if ey > 0 {
                            try_spread(i - EXT_XZ, ext_blocks, ext_light, ext_q);
                        }
                    }

                    let copy_y_lo = y_lo.max(ext_y_lo);
                    let copy_y_hi = y_hi.min(ext_y_hi);
                    if copy_y_lo <= copy_y_hi {
                        for wy in copy_y_lo..=copy_y_hi {
                            let gy = wy - y_lo;
                            let ey = wy - ext_y_lo;
                            let gy_base = gy * LIGHT_XZ;
                            let ey_base = ey * EXT_XZ;
                            for gz in 0..LIGHT_D {
                                let ez = gz + (EX_PAD - 1);
                                let dst_row = gy_base + gz * LIGHT_W;
                                let src_row = ey_base + ez * EXT_W + (EX_PAD - 1);
                                for gx in 0..LIGHT_W {
                                    let v = ext_light[src_row + gx];
                                    if v > block_light[dst_row + gx] {
                                        block_light[dst_row + gx] = v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        Self {
            y_lo,
            y_hi,
            blocks,
            sky,
            block_light,
            water_depth,
        }
    }

    /// Samples `(sky_light, block_light, water_depth)` at chunk-local `(lx, ly, lz)`, clamping
    /// `lx`/`lz` to the 1-voxel border and returning `(15, 0, 0)` above `y_hi` or `(0, 0, 0)` below `y_lo`.
    #[inline]
    fn sample_cell(&self, lx: isize, ly: isize, lz: isize) -> (u8, u8, u8) {
        if ly < (self.y_lo as isize) {
            return (0, 0, 0);
        }
        if ly > (self.y_hi as isize) {
            return (15, 0, 0);
        }
        let gx = (lx + 1).clamp(0, (LIGHT_W - 1) as isize) as usize;
        let gz = (lz + 1).clamp(0, (LIGHT_D - 1) as isize) as usize;
        let gy = (ly as usize) - self.y_lo;
        let i = self.idx(gx, gy, gz);
        (self.sky[i], self.block_light[i], self.water_depth[i])
    }

    /// Returns `true` if the block at chunk-local `(lx, ly, lz)` is opaque within this window.
    #[inline]
    fn is_opaque_at(&self, lx: isize, ly: isize, lz: isize) -> bool {
        if ly < (self.y_lo as isize) || ly > (self.y_hi as isize) {
            return false;
        }
        let gx = lx + 1;
        let gz = lz + 1;
        if gx < 0 || gx >= LIGHT_W as isize || gz < 0 || gz >= LIGHT_D as isize {
            return false;
        }
        let gy = (ly as usize) - self.y_lo;
        is_block_opaque(self.blocks[self.idx(gx as usize, gy, gz as usize)])
    }
}

/// Sparse collection of [`LightWindow`]s covering all active vertical spans of a chunk.
/// Returns the highest opaque (or skylight-blocking fluid) Y coordinate for each `(lx, lz)` column
/// in `chunk`, or `-1` if the column is completely open to the sky.
fn compute_chunk_top_opaque_y(c: &VoxelChunk) -> [i32; CHUNK_SIZE_X * CHUNK_SIZE_Z] {
    let mut top = [-1i32; CHUNK_SIZE_X * CHUNK_SIZE_Z];
    let mut remaining = CHUNK_SIZE_X * CHUNK_SIZE_Z;
    for (sy, sec) in c.iter_sections().rev() {
        let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
        match sec {
            ChunkSection::Uniform(b_ref) => {
                let b = *b_ref;
                if is_block_opaque(b) || fluid_def_of_block(b).is_some_and(|f| f.blocks_skylight) {
                    let top_y = (sec_y0 + SECTION_SIZE_Y - 1) as i32;
                    for slot in &mut top {
                        if *slot < 0 {
                            *slot = top_y;
                            remaining -= 1;
                        }
                    }
                    if remaining == 0 {
                        break;
                    }
                }
            }
            ChunkSection::Dense(vec) => {
                let xz = CHUNK_SIZE_X * CHUNK_SIZE_Z;
                for ry in (0..SECTION_SIZE_Y).rev() {
                    let wy = (sec_y0 + ry) as i32;
                    let row = ry * xz;
                    for idx in 0..xz {
                        if top[idx] < 0 {
                            let b = vec[row + idx];
                            if is_block_opaque(b)
                                || fluid_def_of_block(b).is_some_and(|f| f.blocks_skylight)
                            {
                                top[idx] = wy;
                                remaining -= 1;
                            }
                        }
                    }
                    if remaining == 0 {
                        break;
                    }
                }
                if remaining == 0 {
                    break;
                }
            }
        }
    }
    top
}

pub(super) struct ChunkLightField {
    windows: Vec<LightWindow>,
}

impl Drop for ChunkLightField {
    fn drop(&mut self) {
        if self.windows.is_empty() {
            return;
        }
        MESHER_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                for w in self.windows.drain(..) {
                    if scratch.light_pool.len() < 4 {
                        scratch.light_pool.push(w);
                    } else {
                        break;
                    }
                }
            }
        });
    }
}

impl ChunkLightField {
    /// Computes sparse light windows for `active_spans`, padding each span by `[-16, +15]` and
    /// merging nearby spans (gap <= 48, total height <= 384) to avoid redundant BFS passes.
    fn compute(
        chunk: &VoxelChunk,
        neighbors: &ChunkNeighbors,
        active_spans: &[(usize, usize)],
    ) -> Self {
        if active_spans.is_empty() {
            return Self {
                windows: Vec::new(),
            };
        }

        // Merge spans within 16 blocks of each other (max light radius is 15) while keeping
        // windows bounded to 128 blocks tall so distant deep-lava and surface spans solve separately.
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &(s0, s1) in active_spans {
            let lo = s0.saturating_sub(16);
            let hi = (s1 + 15).min(CHUNK_SIZE_Y - 1);
            if let Some(last) = ranges.last_mut() {
                if lo <= last.1 + 16 && hi.saturating_sub(last.0) <= 128 {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            ranges.push((lo, hi));
        }

        let windows = ranges
            .into_iter()
            .map(|(lo, hi)| LightWindow::build(chunk, neighbors, lo, hi))
            .collect();
        Self { windows }
    }

    #[inline]
    fn window_for_y(&self, ly: isize) -> Option<&LightWindow> {
        if ly < 0 {
            return None;
        }
        let uly = ly as usize;
        self.windows
            .iter()
            .filter(|w| uly >= w.y_lo && uly <= w.y_hi)
            .max_by_key(|w| (uly - w.y_lo).min(w.y_hi - uly))
    }

    /// Samples `(sky, block, ao)` for a face at `(lx, ly, lz)` facing `(dx, dy, dz)`.
    /// Light is read from the adjacent open-air cell; AO is computed from the 4 cardinal
    /// tangent-plane neighbors in that open-air plane (clamped to `7..=15`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn sample_face_light(
        &self,
        block: u16,
        lx: usize,
        ly: usize,
        lz: usize,
        dx: isize,
        dy: isize,
        dz: isize,
    ) -> (u8, u8, u8) {
        let nx = lx as isize + dx;
        let ny = ly as isize + dy;
        let nz = lz as isize + dz;
        let Some(w) = self
            .window_for_y(ny)
            .or_else(|| self.window_for_y(ly as isize))
        else {
            return (15, block_light_emission(block), 15);
        };
        let (sky, mut blk, _wdepth) = w.sample_cell(nx, ny, nz);
        let self_em = block_light_emission(block);
        if self_em > blk {
            blk = self_em;
        }

        // Gentle tangent-plane crevice AO (4 cardinal checks in open air next to face).
        let mut occ = 0u8;
        if dx != 0 {
            if w.is_opaque_at(nx, ny + 1, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny - 1, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny, nz + 1) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny, nz - 1) {
                occ += 1;
            }
        } else if dy != 0 {
            if w.is_opaque_at(nx + 1, ny, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx - 1, ny, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny, nz + 1) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny, nz - 1) {
                occ += 1;
            }
        } else {
            if w.is_opaque_at(nx + 1, ny, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx - 1, ny, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny + 1, nz) {
                occ += 1;
            }
            if w.is_opaque_at(nx, ny - 1, nz) {
                occ += 1;
            }
        }
        let ao = 15_u8.saturating_sub(occ * 2).max(7);
        (sky, blk, ao)
    }

    /// Packs the greedy-meshing comparison key for a face.
    /// Sets `SMOOTH_MASK_BIT` whenever the face's tangent neighborhood has varying light or
    /// diagonal occluders, preventing greedy merging from flattening smooth lighting gradients.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pack_face_mask(
        &self,
        block: u16,
        lx: usize,
        ly: usize,
        lz: usize,
        dx: isize,
        dy: isize,
        dz: isize,
        sheltered: bool,
    ) -> u32 {
        let (sky, blk, ao) = self.sample_face_light(block, lx, ly, lz, dx, dy, dz);
        let mut smooth_edge = false;
        if blk == 0 && (sky == 0 || sky == 15) && ao == 15 {
            let nx = lx as isize + dx;
            let ny = ly as isize + dy;
            let nz = lz as isize + dz;
            if let Some(w) = self.window_for_y(ny) {
                let mut check_tangent = |tx: isize, ty: isize, tz: isize, diagonal: bool| {
                    if smooth_edge || ty < 0 {
                        return;
                    }
                    if w.is_opaque_at(tx, ty, tz) {
                        if diagonal {
                            smooth_edge = true;
                        }
                        return;
                    }
                    let (ns, nb, _) = w.sample_cell(tx, ty, tz);
                    if nb >= 1 || (ns != sky && ty <= w.y_hi as isize) {
                        smooth_edge = true;
                    }
                };
                if dx != 0 {
                    for uy in -1..=1 {
                        for vz in -1..=1 {
                            if uy != 0 || vz != 0 {
                                check_tangent(nx, ny + uy, nz + vz, uy != 0 && vz != 0);
                            }
                        }
                    }
                } else if dy != 0 {
                    for ux in -1..=1 {
                        for vz in -1..=1 {
                            if ux != 0 || vz != 0 {
                                check_tangent(nx + ux, ny, nz + vz, ux != 0 && vz != 0);
                            }
                        }
                    }
                } else {
                    for ux in -1..=1 {
                        for vy in -1..=1 {
                            if ux != 0 || vy != 0 {
                                check_tangent(nx + ux, ny + vy, nz, ux != 0 && vy != 0);
                            }
                        }
                    }
                }
            }
        }
        pack_voxel_tex_layer(block, sky, blk, ao, sheltered)
            | if smooth_edge { SMOOTH_MASK_BIT } else { 0 }
    }

    /// Computes smooth vertex lighting and corner AO by averaging the open-air cell and up to
    /// 3 tangent-plane neighbor cells (`u_step`, `v_step`, and diagonal `u_step + v_step`).
    /// If both cardinal tangent cells are opaque (`op1 && op2`), the diagonal corner is treated
    /// as occluded to prevent light leaking through diagonal solid corners.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn sample_corner_light(
        &self,
        base_tex: u32,
        lx: usize,
        ly: usize,
        lz: usize,
        dx: isize,
        dy: isize,
        dz: isize,
        u_step: [isize; 3],
        v_step: [isize; 3],
    ) -> u32 {
        let nx = lx as isize + dx;
        let ny = ly as isize + dy;
        let nz = lz as isize + dz;
        let Some(w) = self
            .window_for_y(ny)
            .or_else(|| self.window_for_y(ly as isize))
        else {
            return base_tex;
        };
        let real_block_id = self
            .window_for_y(ly as isize)
            .map_or(BLOCK_AIR, |bw| bw.block_at_local(lx, ly, lz));
        let self_em = block_light_emission(real_block_id);
        let sheltered = (base_tex & SHELTERED_TEX_LAYER_BIT) != 0;

        let (s0, b0, _) = w.sample_cell(nx, ny, nz);
        let c1x = nx + u_step[0];
        let c1y = ny + u_step[1];
        let c1z = nz + u_step[2];
        let c2x = nx + v_step[0];
        let c2y = ny + v_step[1];
        let c2z = nz + v_step[2];
        let c3x = nx + u_step[0] + v_step[0];
        let c3y = ny + u_step[1] + v_step[1];
        let c3z = nz + u_step[2] + v_step[2];

        let op1 = w.is_opaque_at(c1x, c1y, c1z);
        let op2 = w.is_opaque_at(c2x, c2y, c2z);
        let op3 = (op1 && op2) || w.is_opaque_at(c3x, c3y, c3z);

        let mut sky_sum = s0 as u16;
        let mut blk_sum = b0.max(self_em) as u16;
        let mut count = 1u16;
        if !op1 {
            let (s, b, _) = w.sample_cell(c1x, c1y, c1z);
            sky_sum += s as u16;
            blk_sum += b.max(self_em) as u16;
            count += 1;
        }
        if !op2 {
            let (s, b, _) = w.sample_cell(c2x, c2y, c2z);
            sky_sum += s as u16;
            blk_sum += b.max(self_em) as u16;
            count += 1;
        }
        if !op3 {
            let (s, b, _) = w.sample_cell(c3x, c3y, c3z);
            sky_sum += s as u16;
            blk_sum += b.max(self_em) as u16;
            count += 1;
        }

        let sky = (sky_sum / count) as u8;
        let blk = (blk_sum / count) as u8;
        let occ = (op1 as u8) + (op2 as u8) + (op3 as u8);
        let ao = 15_u8.saturating_sub(occ * 2);
        (base_tex & 0xFFFF)
            | pack_light_bits(sky, blk, ao)
            | if sheltered {
                SHELTERED_TEX_LAYER_BIT
            } else {
                0
            }
    }

    #[inline]
    fn sample_water_cell(&self, lx: usize, ly: usize, lz: usize) -> (u8, u8, u8) {
        if let Some(w) = self.window_for_y(ly as isize) {
            w.sample_cell(lx as isize, ly as isize, lz as isize)
        } else {
            (15, 0, 1)
        }
    }
}

/// Looks up the block at chunk-local `(lx, ly, lz)`, crossing into `neighbors` if out of
/// `[0..16)` and falling back to `BLOCK_AIR` for unloaded chunks or out-of-range Y.
#[inline]
fn neighbor_block(
    chunk: &VoxelChunk,
    neighbors: &ChunkNeighbors,
    lx: isize,
    ly: isize,
    lz: isize,
) -> u16 {
    neighbor_block_loaded(chunk, neighbors, lx, ly, lz).unwrap_or(BLOCK_AIR)
}

/// Returns `true` if the horizontal chunk covering chunk-local `(lx, lz)` is loaded.
#[inline(always)]
fn is_neighbor_loaded(neighbors: &ChunkNeighbors, lx: isize, lz: isize) -> bool {
    let in_x = lx >= 0 && lx < CHUNK_SIZE_X as isize;
    let in_z = lz >= 0 && lz < CHUNK_SIZE_Z as isize;
    if in_x && in_z {
        true
    } else if in_z && lx < 0 {
        neighbors.neg_x.is_some()
    } else if in_z {
        neighbors.pos_x.is_some()
    } else if in_x && lz < 0 {
        neighbors.neg_z.is_some()
    } else if in_x {
        neighbors.pos_z.is_some()
    } else if lx < 0 && lz < 0 {
        neighbors.neg_x_neg_z.is_some()
    } else if lx >= CHUNK_SIZE_X as isize && lz < 0 {
        neighbors.pos_x_neg_z.is_some()
    } else if lx < 0 {
        neighbors.neg_x_pos_z.is_some()
    } else {
        neighbors.pos_x_pos_z.is_some()
    }
}

/// Looks up the block at chunk-local `(lx, ly, lz)`, returning `None` if the target horizontal
/// neighbor chunk is not loaded (used by water meshing to avoid false waterfall curtains at
/// render-distance borders).
#[inline]
fn neighbor_block_loaded(
    chunk: &VoxelChunk,
    neighbors: &ChunkNeighbors,
    lx: isize,
    ly: isize,
    lz: isize,
) -> Option<u16> {
    if ly < 0 || ly >= CHUNK_SIZE_Y as isize {
        return Some(BLOCK_AIR);
    }
    let y = ly as usize;
    let in_x = lx >= 0 && lx < CHUNK_SIZE_X as isize;
    let in_z = lz >= 0 && lz < CHUNK_SIZE_Z as isize;
    if in_x && in_z {
        return Some(chunk.get(lx as usize, y, lz as usize));
    }
    if in_z && lx < 0 {
        return neighbors
            .neg_x
            .as_ref()
            .map(|c| c.get(CHUNK_SIZE_X - 1, y, lz as usize));
    }
    if in_z && lx >= CHUNK_SIZE_X as isize {
        return neighbors.pos_x.as_ref().map(|c| c.get(0, y, lz as usize));
    }
    if in_x && lz < 0 {
        return neighbors
            .neg_z
            .as_ref()
            .map(|c| c.get(lx as usize, y, CHUNK_SIZE_Z - 1));
    }
    if in_x && lz >= CHUNK_SIZE_Z as isize {
        return neighbors.pos_z.as_ref().map(|c| c.get(lx as usize, y, 0));
    }
    if lx < 0 && lz < 0 {
        return neighbors
            .neg_x_neg_z
            .as_ref()
            .map(|c| c.get(CHUNK_SIZE_X - 1, y, CHUNK_SIZE_Z - 1));
    }
    if lx >= CHUNK_SIZE_X as isize && lz < 0 {
        return neighbors
            .pos_x_neg_z
            .as_ref()
            .map(|c| c.get(0, y, CHUNK_SIZE_Z - 1));
    }
    if lx < 0 && lz >= CHUNK_SIZE_Z as isize {
        return neighbors
            .neg_x_pos_z
            .as_ref()
            .map(|c| c.get(CHUNK_SIZE_X - 1, y, 0));
    }
    if lx >= CHUNK_SIZE_X as isize && lz >= CHUNK_SIZE_Z as isize {
        return neighbors.pos_x_pos_z.as_ref().map(|c| c.get(0, y, 0));
    }
    None
}

/// Returns `true` if the face of `current` bordering `adjacent` is visible.
/// Adjacent non-solid blocks always expose the face; identical blocks cull unless they are
/// tree leaves (so foliage keeps internal depth); otherwise non-opaque neighbors expose the face.
#[inline]
fn should_draw_face(current: u16, adjacent: u16) -> bool {
    if !is_block_solid(adjacent) {
        return true;
    }
    if current == adjacent {
        return is_tree_leaf_block(current);
    }
    !is_block_opaque(adjacent)
}

/// 2D greedy-meshing sweep over a `u_len x v_len` slice mask.
/// Merges maximal axis-aligned rectangles of identical non-zero `u32` keys, clears the consumed
/// cells in `mask`, and invokes `emit(u, v, w, h, key)`.
#[inline]
fn greedy_rectangles<F>(u_len: usize, v_len: usize, mask: &mut [u32], emit: F)
where
    F: FnMut(usize, usize, usize, usize, u32),
{
    greedy_rectangles_capped(u_len, v_len, u_len, v_len, mask, emit);
}

/// 2D greedy-meshing sweep capped to at most `max_w x max_h` quads per merged rectangle.
#[inline]
fn greedy_rectangles_capped<F>(
    u_len: usize,
    v_len: usize,
    max_w: usize,
    max_h: usize,
    mask: &mut [u32],
    mut emit: F,
) where
    F: FnMut(usize, usize, usize, usize, u32),
{
    for v in 0..v_len {
        let row = v * u_len;
        let mut u = 0;
        while u < u_len {
            let block = mask[row + u];
            if block == 0 {
                u += 1;
                continue;
            }
            let mut w = 1;
            while w < max_w && u + w < u_len && mask[row + u + w] == block {
                w += 1;
            }
            let mut h = 1;
            'expand_h: while h < max_h && v + h < v_len {
                let next_row = (v + h) * u_len;
                for du in 0..w {
                    if mask[next_row + u + du] != block {
                        break 'expand_h;
                    }
                }
                h += 1;
            }
            for dv in 0..h {
                let clear_row = (v + dv) * u_len;
                for du in 0..w {
                    mask[clear_row + u + du] = 0;
                }
            }
            emit(u, v, w, h, block);
            u += w;
        }
    }
}

/// Meshes `chunk` with default `world_seed = 0` and `DEFAULT_WORLD_CEILING`.
pub fn mesh_chunk(chunk: &VoxelChunk, neighbors: &ChunkNeighbors) -> (ChunkCoord, ChunkMesh) {
    mesh_chunk_with_seed(0, chunk, neighbors)
}

/// Meshes `chunk` using `world_seed` (for river flow sampling) and `DEFAULT_WORLD_CEILING`.
pub fn mesh_chunk_with_seed(
    world_seed: u64,
    chunk: &VoxelChunk,
    neighbors: &ChunkNeighbors,
) -> (ChunkCoord, ChunkMesh) {
    mesh_chunk_with_seed_and_ceiling(world_seed, DEFAULT_WORLD_CEILING, chunk, neighbors)
}

/// Builds the opaque (`vertices`/`indices`) and translucent (`water_vertices`/`water_indices`)
/// GPU meshes for `chunk` using its 8-neighborhood `neighbors`, `world_seed`, and `world_ceiling`.
pub fn mesh_chunk_with_seed_and_ceiling(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &VoxelChunk,
    neighbors: &ChunkNeighbors,
) -> (ChunkCoord, ChunkMesh) {
    mesh_chunk_with_facings(world_seed, world_ceiling, chunk, neighbors, None)
}

/// Meshes a single chunk with optional per-block cardinal facing overrides (`0 = +Z`, `1 = -X`, `2 = -Z`, `3 = +X`).
pub fn mesh_chunk_with_facings(
    world_seed: u64,
    world_ceiling: u32,
    chunk: &VoxelChunk,
    neighbors: &ChunkNeighbors,
    block_facings: Option<&std::collections::HashMap<BlockPos, u8>>,
) -> (ChunkCoord, ChunkMesh) {
    let coord = ChunkCoord {
        cx: chunk.cx,
        cz: chunk.cz,
    };
    let mut vertices = Vec::with_capacity(1024);
    let mut indices = Vec::with_capacity(1536);
    let mut water_vertices = Vec::with_capacity(256);
    let mut water_indices = Vec::with_capacity(384);

    let ox = (chunk.cx * CHUNK_SIZE_X as i32) as f32;
    let oz = (chunk.cz * CHUNK_SIZE_Z as i32) as f32;

    // Collect non-occluded active 16x16x16 vertical sections so 10,000-block terrain
    // skips uniform solid interior crust in O(sections) rather than iterating 0..10,240.
    let mut active_sections: Vec<i32> = Vec::new();
    let mut has_snow_sections = false;
    let mut has_fixture_sections = false;
    let mut has_translucent_solid_sections = false;
    let mut has_fluid_sections = false;
    #[inline]
    fn is_solid_opaque_section(sec: Option<&ChunkSection>) -> bool {
        match sec {
            Some(ChunkSection::Uniform(b)) => is_block_solid(*b) && is_block_opaque(*b),
            Some(ChunkSection::Dense(vec)) => {
                vec.iter().all(|&b| is_block_solid(b) && is_block_opaque(b))
            }
            None => false,
        }
    }

    let mut self_opaque = vec![false; chunk.sections.len()];
    for (sy, sec) in chunk.iter_sections() {
        if !sec.is_all_air() {
            self_opaque[sy as usize] = is_solid_opaque_section(Some(sec));
        }
    }

    for (sy, sec) in chunk.iter_sections() {
        if sec.is_all_air() {
            continue;
        }
        if !has_snow_sections && sec.contains_block_by(&|b| snow_slab_height(b).is_some()) {
            has_snow_sections = true;
        }
        if !has_fixture_sections && sec.contains_block_by(&is_custom_fixture) {
            has_fixture_sections = true;
        }
        if !has_translucent_solid_sections && sec.contains_block_by(&is_translucent_solid_block) {
            has_translucent_solid_sections = true;
        }
        if !has_fluid_sections && sec.contains_block_by(&is_fluid_block) {
            has_fluid_sections = true;
        }
        let sy_idx = sy as usize;
        let occluded = self_opaque.get(sy_idx).copied().unwrap_or(false)
            && (sy == 0 || self_opaque.get(sy_idx - 1).copied().unwrap_or(false))
            && self_opaque.get(sy_idx + 1).copied().unwrap_or(false)
            && is_solid_opaque_section(neighbors.neg_x.as_ref().and_then(|c| c.section(sy)))
            && is_solid_opaque_section(neighbors.pos_x.as_ref().and_then(|c| c.section(sy)))
            && is_solid_opaque_section(neighbors.neg_z.as_ref().and_then(|c| c.section(sy)))
            && is_solid_opaque_section(neighbors.pos_z.as_ref().and_then(|c| c.section(sy)));
        if !occluded {
            active_sections.push(sy);
        }
    }

    let mut active_spans: Vec<(usize, usize)> = Vec::new();
    for sy in active_sections {
        let y0 = (sy as usize) * SECTION_SIZE_Y;
        let y1 = (y0 + SECTION_SIZE_Y).min(CHUNK_SIZE_Y);
        if let Some(last) = active_spans.last_mut() {
            if last.1 == y0 {
                last.1 = y1;
                continue;
            }
        }
        active_spans.push((y0, y1));
    }

    let light_field = ChunkLightField::compute(chunk, neighbors, &active_spans);

    let xz_len = CHUNK_SIZE_X * CHUNK_SIZE_Z;
    let max_span_y = active_spans
        .iter()
        .map(|&(y0, y1)| y1 - y0)
        .max()
        .unwrap_or(SECTION_SIZE_Y)
        .max(SECTION_SIZE_Y);
    let max_slice = xz_len
        .max(CHUNK_SIZE_Z * max_span_y)
        .max(CHUNK_SIZE_X * max_span_y);
    let mut mask = ScratchMask::take(max_slice);

    #[inline(always)]
    fn is_uniform_occluder(sec: Option<&ChunkSection>) -> bool {
        matches!(
            sec,
            Some(ChunkSection::Uniform(a)) if is_block_solid(*a) && is_block_opaque(*a)
        )
    }

    // Compute highest collidable Y per (lx, lz) column so cave/overhang +Y faces carry
    // SHELTERED_TEX_LAYER_BIT and shaders never render outdoor snow frosting underground.
    let mut col_sky_y = [-1_i32; CHUNK_SIZE_X * CHUNK_SIZE_Z];
    let mut cols_remaining = xz_len;
    'sky_scan: for (sy, sec) in chunk.iter_sections().rev() {
        match sec {
            ChunkSection::Uniform(b) => {
                if is_block_collidable(*b) {
                    let top_wy = sy * (SECTION_SIZE_Y as i32) + (SECTION_SIZE_Y as i32) - 1;
                    for slot in &mut col_sky_y {
                        if *slot < 0 {
                            *slot = top_wy;
                            cols_remaining -= 1;
                        }
                    }
                    if cols_remaining == 0 {
                        break 'sky_scan;
                    }
                }
            }
            ChunkSection::Dense(vec) => {
                let sec_base = sy * (SECTION_SIZE_Y as i32);
                for ry in (0..SECTION_SIZE_Y).rev() {
                    let wy = sec_base + (ry as i32);
                    let slice = &vec[ry * xz_len..(ry + 1) * xz_len];
                    for i in 0..xz_len {
                        if col_sky_y[i] < 0 && is_block_collidable(slice[i]) {
                            col_sky_y[i] = wy;
                            cols_remaining -= 1;
                            if cols_remaining == 0 {
                                break 'sky_scan;
                            }
                        }
                    }
                }
            }
        }
    }

    // +Y and -Y slices (u = lx, v = lz) over active vertical spans
    for &(y0, y1) in &active_spans {
        let sy0 = (y0 / SECTION_SIZE_Y) as i32;
        let sy1 = ((y1 - 1) / SECTION_SIZE_Y) as i32;
        for sy in sy0..=sy1 {
            let Some(cur) = chunk.section(sy) else {
                continue;
            };
            match cur {
                ChunkSection::Uniform(b_ref) => {
                    let b = *b_ref;
                    if !is_full_cube_solid(b) {
                        continue;
                    }
                    let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
                    // +Y only possible at top slice ry == 15
                    let ly_top = sec_y0 + (SECTION_SIZE_Y - 1);
                    if ly_top < y1 {
                        let sec_above = if ly_top + 1 >= CHUNK_SIZE_Y {
                            None
                        } else {
                            chunk.section(sy + 1)
                        };
                        let skip = matches!(sec_above, Some(ChunkSection::Uniform(a)) if !should_draw_face(b, *a));
                        if !skip {
                            let ly_top_i32 = ly_top as i32;
                            let mut any_pos_y = false;
                            match sec_above {
                                None => {
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            mask[i] = light_field.pack_face_mask(
                                                b,
                                                lx,
                                                ly_top,
                                                lz,
                                                0,
                                                1,
                                                0,
                                                ly_top_i32 < col_sky_y[i],
                                            );
                                        }
                                    }
                                    any_pos_y = true;
                                }
                                Some(ChunkSection::Uniform(a)) => {
                                    if should_draw_face(b, *a) {
                                        for lz in 0..CHUNK_SIZE_Z {
                                            for lx in 0..CHUNK_SIZE_X {
                                                let i = lz * CHUNK_SIZE_X + lx;
                                                mask[i] = light_field.pack_face_mask(
                                                    b,
                                                    lx,
                                                    ly_top,
                                                    lz,
                                                    0,
                                                    1,
                                                    0,
                                                    ly_top_i32 < col_sky_y[i],
                                                );
                                            }
                                        }
                                        any_pos_y = true;
                                    }
                                }
                                Some(ChunkSection::Dense(above_vec)) => {
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            if should_draw_face(b, above_vec[i]) {
                                                mask[i] = light_field.pack_face_mask(
                                                    b,
                                                    lx,
                                                    ly_top,
                                                    lz,
                                                    0,
                                                    1,
                                                    0,
                                                    ly_top_i32 < col_sky_y[i],
                                                );
                                                any_pos_y = true;
                                            } else {
                                                mask[i] = 0;
                                            }
                                        }
                                    }
                                }
                            }
                            if any_pos_y {
                                greedy_rectangles(
                                    CHUNK_SIZE_X,
                                    CHUNK_SIZE_Z,
                                    &mut mask[..xz_len],
                                    |u, v, w, h, tex| {
                                        emit_greedy_or_smooth_quad(
                                            &light_field,
                                            &mut vertices,
                                            &mut indices,
                                            ox,
                                            oz,
                                            u,
                                            ly_top,
                                            v,
                                            w,
                                            h,
                                            0,
                                            1,
                                            0,
                                            tex,
                                        );
                                    },
                                );
                            }
                        }
                    }

                    // -Y only possible at bottom slice ry == 0 (when ly > 0)
                    let ly_bot = sec_y0;
                    if ly_bot > 0 && ly_bot >= y0 {
                        let sec_below = chunk.section(sy - 1);
                        let skip = matches!(sec_below, Some(ChunkSection::Uniform(a)) if !should_draw_face(b, *a));
                        if !skip {
                            let mut any_neg_y = false;
                            match sec_below {
                                None => {
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            mask[i] = light_field
                                                .pack_face_mask(b, lx, ly_bot, lz, 0, -1, 0, false);
                                        }
                                    }
                                    any_neg_y = true;
                                }
                                Some(ChunkSection::Uniform(a)) => {
                                    if should_draw_face(b, *a) {
                                        for lz in 0..CHUNK_SIZE_Z {
                                            for lx in 0..CHUNK_SIZE_X {
                                                let i = lz * CHUNK_SIZE_X + lx;
                                                mask[i] = light_field.pack_face_mask(
                                                    b, lx, ly_bot, lz, 0, -1, 0, false,
                                                );
                                            }
                                        }
                                        any_neg_y = true;
                                    }
                                }
                                Some(ChunkSection::Dense(below_vec)) => {
                                    let below_base = (SECTION_SIZE_Y - 1) * xz_len;
                                    let below_slice = &below_vec[below_base..below_base + xz_len];
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            if should_draw_face(b, below_slice[i]) {
                                                mask[i] = light_field.pack_face_mask(
                                                    b, lx, ly_bot, lz, 0, -1, 0, false,
                                                );
                                                any_neg_y = true;
                                            } else {
                                                mask[i] = 0;
                                            }
                                        }
                                    }
                                }
                            }
                            if any_neg_y {
                                greedy_rectangles(
                                    CHUNK_SIZE_X,
                                    CHUNK_SIZE_Z,
                                    &mut mask[..xz_len],
                                    |u, v, w, h, tex| {
                                        emit_greedy_or_smooth_quad(
                                            &light_field,
                                            &mut vertices,
                                            &mut indices,
                                            ox,
                                            oz,
                                            u,
                                            ly_bot,
                                            v,
                                            w,
                                            h,
                                            0,
                                            -1,
                                            0,
                                            tex,
                                        );
                                    },
                                );
                            }
                        }
                    }
                }
                ChunkSection::Dense(cur_vec) => {
                    let sec_above_ext = chunk.section(sy + 1);
                    let sec_below_ext = if sy > 0 { chunk.section(sy - 1) } else { None };
                    let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
                    let ry_lo = y0.saturating_sub(sec_y0);
                    let ry_hi = (y1 - sec_y0).min(SECTION_SIZE_Y);

                    for ry in ry_lo..ry_hi {
                        let ly = sec_y0 + ry;
                        let cur_slice = &cur_vec[ry * xz_len..(ry + 1) * xz_len];

                        // +Y
                        let sec_above = if ly + 1 >= CHUNK_SIZE_Y {
                            None
                        } else if ry + 1 < SECTION_SIZE_Y {
                            Some(cur)
                        } else {
                            sec_above_ext
                        };
                        if !is_uniform_occluder(sec_above) {
                            let mut any_pos_y = false;
                            let ly_i32 = ly as i32;
                            match sec_above {
                                None => {
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            let b = cur_slice[i];
                                            if is_full_cube_solid(b) {
                                                mask[i] = light_field.pack_face_mask(
                                                    b,
                                                    lx,
                                                    ly,
                                                    lz,
                                                    0,
                                                    1,
                                                    0,
                                                    ly_i32 < col_sky_y[i],
                                                );
                                                any_pos_y = true;
                                            } else {
                                                mask[i] = 0;
                                            }
                                        }
                                    }
                                }
                                Some(ChunkSection::Uniform(a_ref)) => {
                                    let a = *a_ref;
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            let b = cur_slice[i];
                                            if is_full_cube_solid(b) && should_draw_face(b, a) {
                                                mask[i] = light_field.pack_face_mask(
                                                    b,
                                                    lx,
                                                    ly,
                                                    lz,
                                                    0,
                                                    1,
                                                    0,
                                                    ly_i32 < col_sky_y[i],
                                                );
                                                any_pos_y = true;
                                            } else {
                                                mask[i] = 0;
                                            }
                                        }
                                    }
                                }
                                Some(ChunkSection::Dense(above_vec)) => {
                                    let ry_above = (ry + 1) % SECTION_SIZE_Y;
                                    let above_slice =
                                        &above_vec[ry_above * xz_len..(ry_above + 1) * xz_len];
                                    for lz in 0..CHUNK_SIZE_Z {
                                        for lx in 0..CHUNK_SIZE_X {
                                            let i = lz * CHUNK_SIZE_X + lx;
                                            let b = cur_slice[i];
                                            if is_full_cube_solid(b)
                                                && should_draw_face(b, above_slice[i])
                                            {
                                                mask[i] = light_field.pack_face_mask(
                                                    b,
                                                    lx,
                                                    ly,
                                                    lz,
                                                    0,
                                                    1,
                                                    0,
                                                    ly_i32 < col_sky_y[i],
                                                );
                                                any_pos_y = true;
                                            } else {
                                                mask[i] = 0;
                                            }
                                        }
                                    }
                                }
                            }
                            if any_pos_y {
                                greedy_rectangles(
                                    CHUNK_SIZE_X,
                                    CHUNK_SIZE_Z,
                                    &mut mask[..xz_len],
                                    |u, v, w, h, tex| {
                                        emit_greedy_or_smooth_quad(
                                            &light_field,
                                            &mut vertices,
                                            &mut indices,
                                            ox,
                                            oz,
                                            u,
                                            ly,
                                            v,
                                            w,
                                            h,
                                            0,
                                            1,
                                            0,
                                            tex,
                                        );
                                    },
                                );
                            }
                        }

                        // -Y
                        if ly > 0 {
                            let sec_below = if ry > 0 { Some(cur) } else { sec_below_ext };
                            if !is_uniform_occluder(sec_below) {
                                let mut any_neg_y = false;
                                match sec_below {
                                    None => {
                                        for lz in 0..CHUNK_SIZE_Z {
                                            for lx in 0..CHUNK_SIZE_X {
                                                let i = lz * CHUNK_SIZE_X + lx;
                                                let b = cur_slice[i];
                                                if is_full_cube_solid(b) {
                                                    mask[i] = light_field.pack_face_mask(
                                                        b, lx, ly, lz, 0, -1, 0, false,
                                                    );
                                                    any_neg_y = true;
                                                } else {
                                                    mask[i] = 0;
                                                }
                                            }
                                        }
                                    }
                                    Some(ChunkSection::Uniform(a_ref)) => {
                                        let a = *a_ref;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            for lx in 0..CHUNK_SIZE_X {
                                                let i = lz * CHUNK_SIZE_X + lx;
                                                let b = cur_slice[i];
                                                if is_full_cube_solid(b) && should_draw_face(b, a) {
                                                    mask[i] = light_field.pack_face_mask(
                                                        b, lx, ly, lz, 0, -1, 0, false,
                                                    );
                                                    any_neg_y = true;
                                                } else {
                                                    mask[i] = 0;
                                                }
                                            }
                                        }
                                    }
                                    Some(ChunkSection::Dense(below_vec)) => {
                                        let ry_below =
                                            if ry > 0 { ry - 1 } else { SECTION_SIZE_Y - 1 };
                                        let below_slice =
                                            &below_vec[ry_below * xz_len..(ry_below + 1) * xz_len];
                                        for lz in 0..CHUNK_SIZE_Z {
                                            for lx in 0..CHUNK_SIZE_X {
                                                let i = lz * CHUNK_SIZE_X + lx;
                                                let b = cur_slice[i];
                                                if is_full_cube_solid(b)
                                                    && should_draw_face(b, below_slice[i])
                                                {
                                                    mask[i] = light_field.pack_face_mask(
                                                        b, lx, ly, lz, 0, -1, 0, false,
                                                    );
                                                    any_neg_y = true;
                                                } else {
                                                    mask[i] = 0;
                                                }
                                            }
                                        }
                                    }
                                }
                                if any_neg_y {
                                    greedy_rectangles(
                                        CHUNK_SIZE_X,
                                        CHUNK_SIZE_Z,
                                        &mut mask[..xz_len],
                                        |u, v, w, h, tex| {
                                            emit_greedy_or_smooth_quad(
                                                &light_field,
                                                &mut vertices,
                                                &mut indices,
                                                ox,
                                                oz,
                                                u,
                                                ly,
                                                v,
                                                w,
                                                h,
                                                0,
                                                -1,
                                                0,
                                                tex,
                                            );
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Ensure mask is zeroed before +X/-X/+Z/-Z passes (in case a Dense pass wrote zeros only on non-any)
    mask[..xz_len].fill(0);

    // Pre-resolve section arrays for each active span so +X/-X/+Z/-Z never hit BTreeMap::get per voxel.
    type SpanSecRow<'a> = (
        Option<&'a ChunkSection>,
        Option<&'a ChunkSection>,
        Option<&'a ChunkSection>,
        Option<&'a ChunkSection>,
        Option<&'a ChunkSection>,
    );
    let span_sec_tables: Vec<Vec<SpanSecRow<'_>>> = active_spans
        .iter()
        .map(|&(span_y0, span_y1)| {
            let sy0 = (span_y0 / SECTION_SIZE_Y) as i32;
            let sy1 = ((span_y1 - 1) / SECTION_SIZE_Y) as i32;
            (sy0..=sy1)
                .map(|sy| {
                    (
                        chunk.section(sy),
                        neighbors.neg_x.as_ref().and_then(|c| c.section(sy)),
                        neighbors.pos_x.as_ref().and_then(|c| c.section(sy)),
                        neighbors.neg_z.as_ref().and_then(|c| c.section(sy)),
                        neighbors.pos_z.as_ref().and_then(|c| c.section(sy)),
                    )
                })
                .collect()
        })
        .collect();

    // +X and -X slices (u = lz, v = ly - span_y0)
    for (span_idx, &(span_y0, span_y1)) in active_spans.iter().enumerate() {
        let span_h = span_y1 - span_y0;
        let secs = &span_sec_tables[span_idx];

        for lx in 0..CHUNK_SIZE_X {
            // +X pass
            let mut min_v = usize::MAX;
            let mut max_v = 0usize;
            for (s_idx, &(cur_sec, _, pos_x_sec, _, _)) in secs.iter().enumerate() {
                let Some(cur) = cur_sec else {
                    continue;
                };
                let rel_y0 = s_idx * SECTION_SIZE_Y;
                match cur {
                    ChunkSection::Uniform(b_ref) => {
                        let b = *b_ref;
                        if lx + 1 < CHUNK_SIZE_X || !is_full_cube_solid(b) {
                            continue;
                        }
                        match pos_x_sec {
                            None => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_Z;
                                    for lz in 0..CHUNK_SIZE_Z {
                                        mask[row + lz] = light_field
                                            .pack_face_mask(b, lx, ly, lz, 1, 0, 0, false);
                                    }
                                }
                                min_v = min_v.min(rel_y0);
                                max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                            }
                            Some(ChunkSection::Uniform(a_ref)) => {
                                if should_draw_face(b, *a_ref) {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            mask[row + lz] = light_field
                                                .pack_face_mask(b, lx, ly, lz, 1, 0, 0, false);
                                        }
                                    }
                                    min_v = min_v.min(rel_y0);
                                    max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                                }
                            }
                            Some(ChunkSection::Dense(adj_vec)) => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_Z;
                                    let adj_ry_base = ry * xz_len;
                                    let mut row_any = false;
                                    for lz in 0..CHUNK_SIZE_Z {
                                        if should_draw_face(
                                            b,
                                            adj_vec[adj_ry_base + lz * CHUNK_SIZE_X],
                                        ) {
                                            mask[row + lz] = light_field
                                                .pack_face_mask(b, lx, ly, lz, 1, 0, 0, false);
                                            row_any = true;
                                        }
                                    }
                                    if row_any {
                                        min_v = min_v.min(rel_y);
                                        max_v = max_v.max(rel_y);
                                    }
                                }
                            }
                        }
                    }
                    ChunkSection::Dense(cur_vec) => {
                        if lx + 1 < CHUNK_SIZE_X {
                            for ry in 0..SECTION_SIZE_Y {
                                let rel_y = rel_y0 + ry;
                                let ly = span_y0 + rel_y;
                                let row = rel_y * CHUNK_SIZE_Z;
                                let cur_ry_base = ry * xz_len + lx;
                                let mut row_any = false;
                                for lz in 0..CHUNK_SIZE_Z {
                                    let idx = cur_ry_base + lz * CHUNK_SIZE_X;
                                    let block = cur_vec[idx];
                                    if is_full_cube_solid(block)
                                        && should_draw_face(block, cur_vec[idx + 1])
                                    {
                                        mask[row + lz] = light_field
                                            .pack_face_mask(block, lx, ly, lz, 1, 0, 0, false);
                                        row_any = true;
                                    }
                                }
                                if row_any {
                                    min_v = min_v.min(rel_y);
                                    max_v = max_v.max(rel_y);
                                }
                            }
                        } else if !is_uniform_occluder(pos_x_sec) {
                            match pos_x_sec {
                                None => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        let cur_ry_base = ry * xz_len + lx;
                                        let mut row_any = false;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            let block = cur_vec[cur_ry_base + lz * CHUNK_SIZE_X];
                                            if is_full_cube_solid(block) {
                                                mask[row + lz] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 1, 0, 0, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Uniform(a_ref)) => {
                                    let a = *a_ref;
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        let cur_ry_base = ry * xz_len + lx;
                                        let mut row_any = false;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            let block = cur_vec[cur_ry_base + lz * CHUNK_SIZE_X];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(block, a)
                                            {
                                                mask[row + lz] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 1, 0, 0, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Dense(adj_vec)) => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        let cur_ry_base = ry * xz_len + lx;
                                        let adj_ry_base = ry * xz_len;
                                        let mut row_any = false;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            let z_off = lz * CHUNK_SIZE_X;
                                            let block = cur_vec[cur_ry_base + z_off];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(
                                                    block,
                                                    adj_vec[adj_ry_base + z_off],
                                                )
                                            {
                                                mask[row + lz] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 1, 0, 0, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if min_v <= max_v {
                let sub_h = (max_v - min_v + 1).min(span_h - min_v);
                let start = min_v * CHUNK_SIZE_Z;
                let end = (min_v + sub_h) * CHUNK_SIZE_Z;
                greedy_rectangles(
                    CHUNK_SIZE_Z,
                    sub_h,
                    &mut mask[start..end],
                    |u, v, w, h, tex| {
                        emit_greedy_or_smooth_quad(
                            &light_field,
                            &mut vertices,
                            &mut indices,
                            ox,
                            oz,
                            lx,
                            span_y0 + min_v + v,
                            u,
                            w,
                            h,
                            1,
                            0,
                            0,
                            tex,
                        );
                    },
                );
            }

            // -X pass
            let mut min_v = usize::MAX;
            let mut max_v = 0usize;
            for (s_idx, &(cur_sec, neg_x_sec, _, _, _)) in secs.iter().enumerate() {
                let Some(cur) = cur_sec else {
                    continue;
                };
                let rel_y0 = s_idx * SECTION_SIZE_Y;
                match cur {
                    ChunkSection::Uniform(b_ref) => {
                        let b = *b_ref;
                        if lx > 0 || !is_full_cube_solid(b) {
                            continue;
                        }
                        match neg_x_sec {
                            None => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_Z;
                                    for lz in 0..CHUNK_SIZE_Z {
                                        mask[row + lz] = light_field
                                            .pack_face_mask(b, lx, ly, lz, -1, 0, 0, false);
                                    }
                                }
                                min_v = min_v.min(rel_y0);
                                max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                            }
                            Some(ChunkSection::Uniform(a_ref)) => {
                                if should_draw_face(b, *a_ref) {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            mask[row + lz] = light_field
                                                .pack_face_mask(b, lx, ly, lz, -1, 0, 0, false);
                                        }
                                    }
                                    min_v = min_v.min(rel_y0);
                                    max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                                }
                            }
                            Some(ChunkSection::Dense(adj_vec)) => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_Z;
                                    let adj_ry_base = ry * xz_len + (CHUNK_SIZE_X - 1);
                                    let mut row_any = false;
                                    for lz in 0..CHUNK_SIZE_Z {
                                        if should_draw_face(
                                            b,
                                            adj_vec[adj_ry_base + lz * CHUNK_SIZE_X],
                                        ) {
                                            mask[row + lz] = light_field
                                                .pack_face_mask(b, lx, ly, lz, -1, 0, 0, false);
                                            row_any = true;
                                        }
                                    }
                                    if row_any {
                                        min_v = min_v.min(rel_y);
                                        max_v = max_v.max(rel_y);
                                    }
                                }
                            }
                        }
                    }
                    ChunkSection::Dense(cur_vec) => {
                        if lx > 0 {
                            for ry in 0..SECTION_SIZE_Y {
                                let rel_y = rel_y0 + ry;
                                let ly = span_y0 + rel_y;
                                let row = rel_y * CHUNK_SIZE_Z;
                                let cur_ry_base = ry * xz_len + lx;
                                let mut row_any = false;
                                for lz in 0..CHUNK_SIZE_Z {
                                    let idx = cur_ry_base + lz * CHUNK_SIZE_X;
                                    let block = cur_vec[idx];
                                    if is_full_cube_solid(block)
                                        && should_draw_face(block, cur_vec[idx - 1])
                                    {
                                        mask[row + lz] = light_field
                                            .pack_face_mask(block, lx, ly, lz, -1, 0, 0, false);
                                        row_any = true;
                                    }
                                }
                                if row_any {
                                    min_v = min_v.min(rel_y);
                                    max_v = max_v.max(rel_y);
                                }
                            }
                        } else if !is_uniform_occluder(neg_x_sec) {
                            match neg_x_sec {
                                None => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        let cur_ry_base = ry * xz_len;
                                        let mut row_any = false;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            let block = cur_vec[cur_ry_base + lz * CHUNK_SIZE_X];
                                            if is_full_cube_solid(block) {
                                                mask[row + lz] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, -1, 0, 0, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Uniform(a_ref)) => {
                                    let a = *a_ref;
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        let cur_ry_base = ry * xz_len;
                                        let mut row_any = false;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            let block = cur_vec[cur_ry_base + lz * CHUNK_SIZE_X];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(block, a)
                                            {
                                                mask[row + lz] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, -1, 0, 0, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Dense(adj_vec)) => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_Z;
                                        let cur_ry_base = ry * xz_len;
                                        let adj_ry_base = ry * xz_len + (CHUNK_SIZE_X - 1);
                                        let mut row_any = false;
                                        for lz in 0..CHUNK_SIZE_Z {
                                            let z_off = lz * CHUNK_SIZE_X;
                                            let block = cur_vec[cur_ry_base + z_off];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(
                                                    block,
                                                    adj_vec[adj_ry_base + z_off],
                                                )
                                            {
                                                mask[row + lz] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, -1, 0, 0, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if min_v <= max_v {
                let sub_h = (max_v - min_v + 1).min(span_h - min_v);
                let start = min_v * CHUNK_SIZE_Z;
                let end = (min_v + sub_h) * CHUNK_SIZE_Z;
                greedy_rectangles(
                    CHUNK_SIZE_Z,
                    sub_h,
                    &mut mask[start..end],
                    |u, v, w, h, tex| {
                        emit_greedy_or_smooth_quad(
                            &light_field,
                            &mut vertices,
                            &mut indices,
                            ox,
                            oz,
                            lx,
                            span_y0 + min_v + v,
                            u,
                            w,
                            h,
                            -1,
                            0,
                            0,
                            tex,
                        );
                    },
                );
            }
        }
    }

    // +Z and -Z slices (u = lx, v = ly - span_y0)
    for (span_idx, &(span_y0, span_y1)) in active_spans.iter().enumerate() {
        let span_h = span_y1 - span_y0;
        let secs = &span_sec_tables[span_idx];

        for lz in 0..CHUNK_SIZE_Z {
            // +Z pass
            let mut min_v = usize::MAX;
            let mut max_v = 0usize;
            for (s_idx, &(cur_sec, _, _, _, pos_z_sec)) in secs.iter().enumerate() {
                let Some(cur) = cur_sec else {
                    continue;
                };
                let rel_y0 = s_idx * SECTION_SIZE_Y;
                match cur {
                    ChunkSection::Uniform(b_ref) => {
                        let b = *b_ref;
                        if lz + 1 < CHUNK_SIZE_Z || !is_full_cube_solid(b) {
                            continue;
                        }
                        match pos_z_sec {
                            None => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_X;
                                    for lx in 0..CHUNK_SIZE_X {
                                        mask[row + lx] = light_field
                                            .pack_face_mask(b, lx, ly, lz, 0, 0, 1, false);
                                    }
                                }
                                min_v = min_v.min(rel_y0);
                                max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                            }
                            Some(ChunkSection::Uniform(a_ref)) => {
                                if should_draw_face(b, *a_ref) {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        for lx in 0..CHUNK_SIZE_X {
                                            mask[row + lx] = light_field
                                                .pack_face_mask(b, lx, ly, lz, 0, 0, 1, false);
                                        }
                                    }
                                    min_v = min_v.min(rel_y0);
                                    max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                                }
                            }
                            Some(ChunkSection::Dense(adj_vec)) => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_X;
                                    let adj_slice =
                                        &adj_vec[ry * xz_len..ry * xz_len + CHUNK_SIZE_X];
                                    let mut row_any = false;
                                    for lx in 0..CHUNK_SIZE_X {
                                        if should_draw_face(b, adj_slice[lx]) {
                                            mask[row + lx] = light_field
                                                .pack_face_mask(b, lx, ly, lz, 0, 0, 1, false);
                                            row_any = true;
                                        }
                                    }
                                    if row_any {
                                        min_v = min_v.min(rel_y);
                                        max_v = max_v.max(rel_y);
                                    }
                                }
                            }
                        }
                    }
                    ChunkSection::Dense(cur_vec) => {
                        if lz + 1 < CHUNK_SIZE_Z {
                            for ry in 0..SECTION_SIZE_Y {
                                let rel_y = rel_y0 + ry;
                                let ly = span_y0 + rel_y;
                                let row = rel_y * CHUNK_SIZE_X;
                                let cur_off = ry * xz_len + lz * CHUNK_SIZE_X;
                                let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                let adj_slice =
                                    &cur_vec[cur_off + CHUNK_SIZE_X..cur_off + CHUNK_SIZE_X * 2];
                                let mut row_any = false;
                                for lx in 0..CHUNK_SIZE_X {
                                    let block = cur_slice[lx];
                                    if is_full_cube_solid(block)
                                        && should_draw_face(block, adj_slice[lx])
                                    {
                                        mask[row + lx] = light_field
                                            .pack_face_mask(block, lx, ly, lz, 0, 0, 1, false);
                                        row_any = true;
                                    }
                                }
                                if row_any {
                                    min_v = min_v.min(rel_y);
                                    max_v = max_v.max(rel_y);
                                }
                            }
                        } else if !is_uniform_occluder(pos_z_sec) {
                            match pos_z_sec {
                                None => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        let cur_off = ry * xz_len + lz * CHUNK_SIZE_X;
                                        let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                        let mut row_any = false;
                                        for lx in 0..CHUNK_SIZE_X {
                                            let block = cur_slice[lx];
                                            if is_full_cube_solid(block) {
                                                mask[row + lx] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 0, 0, 1, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Uniform(a_ref)) => {
                                    let a = *a_ref;
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        let cur_off = ry * xz_len + lz * CHUNK_SIZE_X;
                                        let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                        let mut row_any = false;
                                        for lx in 0..CHUNK_SIZE_X {
                                            let block = cur_slice[lx];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(block, a)
                                            {
                                                mask[row + lx] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 0, 0, 1, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Dense(adj_vec)) => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        let cur_off = ry * xz_len + lz * CHUNK_SIZE_X;
                                        let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                        let adj_slice =
                                            &adj_vec[ry * xz_len..ry * xz_len + CHUNK_SIZE_X];
                                        let mut row_any = false;
                                        for lx in 0..CHUNK_SIZE_X {
                                            let block = cur_slice[lx];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(block, adj_slice[lx])
                                            {
                                                mask[row + lx] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 0, 0, 1, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if min_v <= max_v {
                let sub_h = (max_v - min_v + 1).min(span_h - min_v);
                let start = min_v * CHUNK_SIZE_X;
                let end = (min_v + sub_h) * CHUNK_SIZE_X;
                greedy_rectangles(
                    CHUNK_SIZE_X,
                    sub_h,
                    &mut mask[start..end],
                    |u, v, w, h, tex| {
                        emit_greedy_or_smooth_quad(
                            &light_field,
                            &mut vertices,
                            &mut indices,
                            ox,
                            oz,
                            u,
                            span_y0 + min_v + v,
                            lz,
                            w,
                            h,
                            0,
                            0,
                            1,
                            tex,
                        );
                    },
                );
            }

            // -Z pass
            let mut min_v = usize::MAX;
            let mut max_v = 0usize;
            for (s_idx, &(cur_sec, _, _, neg_z_sec, _)) in secs.iter().enumerate() {
                let Some(cur) = cur_sec else {
                    continue;
                };
                let rel_y0 = s_idx * SECTION_SIZE_Y;
                match cur {
                    ChunkSection::Uniform(b_ref) => {
                        let b = *b_ref;
                        if lz > 0 || !is_full_cube_solid(b) {
                            continue;
                        }
                        match neg_z_sec {
                            None => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_X;
                                    for lx in 0..CHUNK_SIZE_X {
                                        mask[row + lx] = light_field
                                            .pack_face_mask(b, lx, ly, lz, 0, 0, -1, false);
                                    }
                                }
                                min_v = min_v.min(rel_y0);
                                max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                            }
                            Some(ChunkSection::Uniform(a_ref)) => {
                                if should_draw_face(b, *a_ref) {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        for lx in 0..CHUNK_SIZE_X {
                                            mask[row + lx] = light_field
                                                .pack_face_mask(b, lx, ly, lz, 0, 0, -1, false);
                                        }
                                    }
                                    min_v = min_v.min(rel_y0);
                                    max_v = max_v.max(rel_y0 + SECTION_SIZE_Y - 1);
                                }
                            }
                            Some(ChunkSection::Dense(adj_vec)) => {
                                for ry in 0..SECTION_SIZE_Y {
                                    let rel_y = rel_y0 + ry;
                                    let ly = span_y0 + rel_y;
                                    let row = rel_y * CHUNK_SIZE_X;
                                    let adj_off = ry * xz_len + (CHUNK_SIZE_Z - 1) * CHUNK_SIZE_X;
                                    let adj_slice = &adj_vec[adj_off..adj_off + CHUNK_SIZE_X];
                                    let mut row_any = false;
                                    for lx in 0..CHUNK_SIZE_X {
                                        if should_draw_face(b, adj_slice[lx]) {
                                            mask[row + lx] = light_field
                                                .pack_face_mask(b, lx, ly, lz, 0, 0, -1, false);
                                            row_any = true;
                                        }
                                    }
                                    if row_any {
                                        min_v = min_v.min(rel_y);
                                        max_v = max_v.max(rel_y);
                                    }
                                }
                            }
                        }
                    }
                    ChunkSection::Dense(cur_vec) => {
                        if lz > 0 {
                            for ry in 0..SECTION_SIZE_Y {
                                let rel_y = rel_y0 + ry;
                                let ly = span_y0 + rel_y;
                                let row = rel_y * CHUNK_SIZE_X;
                                let cur_off = ry * xz_len + lz * CHUNK_SIZE_X;
                                let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                let adj_slice = &cur_vec[cur_off - CHUNK_SIZE_X..cur_off];
                                let mut row_any = false;
                                for lx in 0..CHUNK_SIZE_X {
                                    let block = cur_slice[lx];
                                    if is_full_cube_solid(block)
                                        && should_draw_face(block, adj_slice[lx])
                                    {
                                        mask[row + lx] = light_field
                                            .pack_face_mask(block, lx, ly, lz, 0, 0, -1, false);
                                        row_any = true;
                                    }
                                }
                                if row_any {
                                    min_v = min_v.min(rel_y);
                                    max_v = max_v.max(rel_y);
                                }
                            }
                        } else if !is_uniform_occluder(neg_z_sec) {
                            match neg_z_sec {
                                None => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        let cur_off = ry * xz_len;
                                        let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                        let mut row_any = false;
                                        for lx in 0..CHUNK_SIZE_X {
                                            let block = cur_slice[lx];
                                            if is_full_cube_solid(block) {
                                                mask[row + lx] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 0, 0, -1, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Uniform(a_ref)) => {
                                    let a = *a_ref;
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        let cur_off = ry * xz_len;
                                        let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                        let mut row_any = false;
                                        for lx in 0..CHUNK_SIZE_X {
                                            let block = cur_slice[lx];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(block, a)
                                            {
                                                mask[row + lx] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 0, 0, -1, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                                Some(ChunkSection::Dense(adj_vec)) => {
                                    for ry in 0..SECTION_SIZE_Y {
                                        let rel_y = rel_y0 + ry;
                                        let ly = span_y0 + rel_y;
                                        let row = rel_y * CHUNK_SIZE_X;
                                        let cur_off = ry * xz_len;
                                        let cur_slice = &cur_vec[cur_off..cur_off + CHUNK_SIZE_X];
                                        let adj_off =
                                            ry * xz_len + (CHUNK_SIZE_Z - 1) * CHUNK_SIZE_X;
                                        let adj_slice = &adj_vec[adj_off..adj_off + CHUNK_SIZE_X];
                                        let mut row_any = false;
                                        for lx in 0..CHUNK_SIZE_X {
                                            let block = cur_slice[lx];
                                            if is_full_cube_solid(block)
                                                && should_draw_face(block, adj_slice[lx])
                                            {
                                                mask[row + lx] = light_field.pack_face_mask(
                                                    block, lx, ly, lz, 0, 0, -1, false,
                                                );
                                                row_any = true;
                                            }
                                        }
                                        if row_any {
                                            min_v = min_v.min(rel_y);
                                            max_v = max_v.max(rel_y);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if min_v <= max_v {
                let sub_h = (max_v - min_v + 1).min(span_h - min_v);
                let start = min_v * CHUNK_SIZE_X;
                let end = (min_v + sub_h) * CHUNK_SIZE_X;
                greedy_rectangles(
                    CHUNK_SIZE_X,
                    sub_h,
                    &mut mask[start..end],
                    |u, v, w, h, tex| {
                        emit_greedy_or_smooth_quad(
                            &light_field,
                            &mut vertices,
                            &mut indices,
                            ox,
                            oz,
                            u,
                            span_y0 + min_v + v,
                            lz,
                            w,
                            h,
                            0,
                            0,
                            -1,
                            tex,
                        );
                    },
                );
            }
        }
    }

    // Layered snow blankets (0.26m) & drifts (0.62m)
    if has_snow_sections {
        let neighbor_snow_h = |nx: isize, ny: isize, nz: isize| -> f32 {
            let b = neighbor_block(chunk, neighbors, nx, ny, nz);
            if let Some(h) = snow_slab_height(b) {
                h
            } else if is_block_opaque(b) {
                1.0
            } else {
                0.0
            }
        };

        for (sy, sec) in chunk.iter_sections() {
            if !sec.contains_block_by(&|b| snow_slab_height(b).is_some()) {
                continue;
            }
            for ry in 0..SECTION_SIZE_Y {
                let ly = (sy as usize) * SECTION_SIZE_Y + ry;
                if ly >= CHUNK_SIZE_Y {
                    continue;
                }
                let ily = ly as isize;
                let mut any_snow = false;
                for lz in 0..CHUNK_SIZE_Z {
                    let row = lz * CHUNK_SIZE_X;
                    for lx in 0..CHUNK_SIZE_X {
                        let b = sec.get(lx, ry, lz);
                        if snow_slab_height(b).is_some() {
                            let (sky, blk, ao) =
                                light_field.sample_face_light(b, lx, ly, lz, 0, 1, 0);
                            mask[row + lx] = pack_voxel_tex_layer(b, sky, blk, ao, false);
                            any_snow = true;
                        } else {
                            mask[row + lx] = 0;
                        }
                    }
                }
                if !any_snow {
                    continue;
                }
                let y0 = ly as f32;
                // Side quads for snow edges
                for lz in 0..CHUNK_SIZE_Z {
                    let ilz = lz as isize;
                    let row = lz * CHUNK_SIZE_X;
                    for lx in 0..CHUNK_SIZE_X {
                        let packed = mask[row + lx];
                        let b = (packed & 0xFFFF) as u16;
                        let Some(sh) = snow_slab_height(b) else {
                            continue;
                        };
                        let ilx = lx as isize;
                        let x0 = ox + lx as f32;
                        let x1 = x0 + 1.0;
                        let z0 = oz + lz as f32;
                        let z1 = z0 + 1.0;
                        let y1 = y0 + sh;

                        let pack_snow_face = |dx: isize, dy: isize, dz: isize| -> u32 {
                            let (sky, blk, ao) =
                                light_field.sample_face_light(b, lx, ly, lz, dx, dy, dz);
                            pack_voxel_tex_layer(b, sky, blk, ao, false)
                        };

                        if neighbor_snow_h(ilx + 1, ily, ilz) < sh {
                            let layer = pack_snow_face(1, 0, 0);
                            push_quad(
                                &mut vertices,
                                &mut indices,
                                [x1, y0, z1],
                                [x1, y0, z0],
                                [x1, y1, z0],
                                [x1, y1, z1],
                                [1.0, 0.0, 0.0],
                                layer,
                            );
                        }
                        if neighbor_snow_h(ilx - 1, ily, ilz) < sh {
                            let layer = pack_snow_face(-1, 0, 0);
                            push_quad(
                                &mut vertices,
                                &mut indices,
                                [x0, y0, z0],
                                [x0, y0, z1],
                                [x0, y1, z1],
                                [x0, y1, z0],
                                [-1.0, 0.0, 0.0],
                                layer,
                            );
                        }
                        if neighbor_snow_h(ilx, ily, ilz + 1) < sh {
                            let layer = pack_snow_face(0, 0, 1);
                            push_quad(
                                &mut vertices,
                                &mut indices,
                                [x0, y0, z1],
                                [x1, y0, z1],
                                [x1, y1, z1],
                                [x0, y1, z1],
                                [0.0, 0.0, 1.0],
                                layer,
                            );
                        }
                        if neighbor_snow_h(ilx, ily, ilz - 1) < sh {
                            let layer = pack_snow_face(0, 0, -1);
                            push_quad(
                                &mut vertices,
                                &mut indices,
                                [x1, y0, z0],
                                [x0, y0, z0],
                                [x0, y1, z0],
                                [x1, y1, z0],
                                [0.0, 0.0, -1.0],
                                layer,
                            );
                        }
                        let below = neighbor_block(chunk, neighbors, ilx, ily - 1, ilz);
                        if !(is_full_cube_solid(below) && is_block_opaque(below)) {
                            let layer = pack_snow_face(0, -1, 0);
                            push_quad(
                                &mut vertices,
                                &mut indices,
                                [x0, y0, z0],
                                [x1, y0, z0],
                                [x1, y0, z1],
                                [x0, y0, z1],
                                [0.0, -1.0, 0.0],
                                layer,
                            );
                        }
                    }
                }
                // Greedy-merged +Y snow top faces
                greedy_rectangles(
                    CHUNK_SIZE_X,
                    CHUNK_SIZE_Z,
                    &mut mask[..xz_len],
                    |u, v, w, h, tex| {
                        let b = (tex & 0xFFFF) as u16;
                        let sh = snow_slab_height(b).unwrap_or(0.26);
                        let x0 = ox + u as f32;
                        let x1 = x0 + w as f32;
                        let z0 = oz + v as f32;
                        let z1 = z0 + h as f32;
                        let y1 = y0 + sh;
                        push_quad_uv(
                            &mut vertices,
                            &mut indices,
                            [x0, y1, z1],
                            [x1, y1, z1],
                            [x1, y1, z0],
                            [x0, y1, z0],
                            [0.0, 1.0, 0.0],
                            [w as f32, h as f32],
                            tex,
                        );
                    },
                );
            }
        }
    }

    // Non-cube 3D light fixtures: Aether Torches & Brass Storm Lanterns
    if has_fixture_sections {
        for (sy, sec) in chunk.iter_sections() {
            if !sec.contains_block_by(&is_custom_fixture) {
                continue;
            }
            for ry in 0..SECTION_SIZE_Y {
                let ly = (sy as usize) * SECTION_SIZE_Y + ry;
                if ly >= CHUNK_SIZE_Y {
                    continue;
                }
                let ily = ly as isize;
                for lz in 0..CHUNK_SIZE_Z {
                    let ilz = lz as isize;
                    for lx in 0..CHUNK_SIZE_X {
                        let b = sec.get(lx, ry, lz);
                        if !is_custom_fixture(b) {
                            continue;
                        }
                        let ilx = lx as isize;
                        let bx = ox + lx as f32;
                        let by = ly as f32;
                        let bz = oz + lz as f32;
                        let (sky, blk, ao) = light_field.sample_face_light(b, lx, ly, lz, 0, 0, 0);

                        if let Some(entry) = super::mod_model_for_block(b) {
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (lx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (lz as i32);
                            let facing = block_facings
                                .and_then(|m| {
                                    m.get(&BlockPos {
                                        x: wx,
                                        y: ly as i32,
                                        z: wz,
                                    })
                                })
                                .copied()
                                .unwrap_or(0);
                            let yaw = match facing & 3 {
                                1 => std::f32::consts::FRAC_PI_2,
                                2 => std::f32::consts::PI,
                                3 => -std::f32::consts::FRAC_PI_2,
                                _ => 0.0,
                            };
                            super::push_mod_model_geometry_animated(
                                &mut vertices,
                                &mut indices,
                                &entry.asset,
                                [bx, by + entry.y_offset, bz],
                                entry.scale,
                                yaw,
                                0.0,
                                Some("idle"),
                                entry.default_layer,
                                sky,
                                blk,
                                ao,
                                false,
                            );
                            continue;
                        }

                        if b == BLOCK_AETHER_TORCH {
                            let floor_solid = is_block_opaque(neighbor_block(
                                chunk,
                                neighbors,
                                ilx,
                                ily - 1,
                                ilz,
                            ));
                            let (off_x, off_y, off_z) = if floor_solid {
                                (0.0_f32, 0.0_f32, 0.0_f32)
                            } else if is_block_opaque(neighbor_block(
                                chunk,
                                neighbors,
                                ilx - 1,
                                ily,
                                ilz,
                            )) {
                                (-0.22, 0.14, 0.0)
                            } else if is_block_opaque(neighbor_block(
                                chunk,
                                neighbors,
                                ilx + 1,
                                ily,
                                ilz,
                            )) {
                                (0.22, 0.14, 0.0)
                            } else if is_block_opaque(neighbor_block(
                                chunk,
                                neighbors,
                                ilx,
                                ily,
                                ilz - 1,
                            )) {
                                (0.0, 0.14, -0.22)
                            } else if is_block_opaque(neighbor_block(
                                chunk,
                                neighbors,
                                ilx,
                                ily,
                                ilz + 1,
                            )) {
                                (0.0, 0.14, 0.22)
                            } else {
                                (0.0, 0.0, 0.0)
                            };
                            let shaft_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk.max(12), ao, false);
                            let flame_tex = pack_voxel_tex_layer(
                                BLOCK_AETHER_TORCH,
                                sky.max(12),
                                15,
                                15,
                                false,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.42 + off_x, by + off_y, bz + 0.42 + off_z],
                                [bx + 0.58 + off_x, by + 0.62 + off_y, bz + 0.58 + off_z],
                                shaft_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.37 + off_x, by + 0.58 + off_y, bz + 0.37 + off_z],
                                [bx + 0.63 + off_x, by + 0.86 + off_y, bz + 0.63 + off_z],
                                flame_tex,
                            );
                        } else if b == BLOCK_BRASS_LANTERN {
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, 14, ao, false);
                            let flame_tex =
                                pack_voxel_tex_layer(BLOCK_AETHER_TORCH, 15, 15, 15, false);
                            let glass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_LANTERN, 15, 15, 15, false);
                            // Base plate
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.24, by, bz + 0.24],
                                [bx + 0.76, by + 0.12, bz + 0.76],
                                brass_tex,
                            );
                            // Warm glowing inner flame filament visible through translucent lantern glass
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.39, by + 0.19, bz + 0.39],
                                [bx + 0.61, by + 0.55, bz + 0.61],
                                flame_tex,
                            );
                            // Translucent amber glass chamber with antique brass mullions
                            push_box(
                                &mut water_vertices,
                                &mut water_indices,
                                [bx + 0.29, by + 0.12, bz + 0.29],
                                [bx + 0.71, by + 0.64, bz + 0.71],
                                glass_tex,
                            );
                            // Top cap & bail ring
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.22, by + 0.64, bz + 0.22],
                                [bx + 0.78, by + 0.76, bz + 0.78],
                                brass_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.40, by + 0.76, bz + 0.44],
                                [bx + 0.60, by + 0.94, bz + 0.56],
                                brass_tex,
                            );
                        } else if b == BLOCK_STORM_REED {
                            let reed_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_REED, sky, blk, ao, false);
                            let stalks = [
                                (0.18_f32, 0.22_f32, 0.88_f32),
                                (0.64, 0.24, 0.96),
                                (0.38, 0.66, 0.82),
                                (0.72, 0.62, 0.72),
                            ];
                            for (sx_o, sz_o, sh) in stalks {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + sx_o, by, bz + sz_o],
                                    [bx + sx_o + 0.12, by + sh, bz + sz_o + 0.12],
                                    reed_tex,
                                );
                            }
                        } else if b == BLOCK_FROST_BERRY_BUSH {
                            let bush_tex =
                                pack_voxel_tex_layer(BLOCK_FROST_BERRY_BUSH, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.14, by, bz + 0.14],
                                [bx + 0.86, by + 0.72, bz + 0.86],
                                bush_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.24, by + 0.72, bz + 0.24],
                                [bx + 0.76, by + 0.90, bz + 0.76],
                                bush_tex,
                            );
                        }
                        let station_v0 = vertices.len();
                        if b == BLOCK_WORKBENCH {
                            let leg_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let shelf_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_PLANK, sky, blk, ao, false);
                            let top_tex =
                                pack_voxel_tex_layer(BLOCK_WORKBENCH, sky, blk, ao, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            // Four sturdy corner legs
                            for (lx0, lz0) in [
                                (0.08_f32, 0.08_f32),
                                (0.76, 0.08),
                                (0.08, 0.76),
                                (0.76, 0.76),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + lx0, by, bz + lz0],
                                    [bx + lx0 + 0.16, by + 0.72, bz + lz0 + 0.16],
                                    leg_tex,
                                );
                            }
                            // Lower tool shelf
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.12, by + 0.22, bz + 0.12],
                                [bx + 0.88, by + 0.30, bz + 0.88],
                                shelf_tex,
                            );
                            // Thick carpenter tabletop
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.03, by + 0.72, bz + 0.03],
                                [bx + 0.97, by + 0.94, bz + 0.97],
                                top_tex,
                            );
                            // Front brass vise & tool cleat accents
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.14, by + 0.66, bz + 0.93],
                                [bx + 0.38, by + 0.86, bz + 1.00],
                                brass_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.62, by + 0.94, bz + 0.16],
                                [bx + 0.86, by + 0.99, bz + 0.36],
                                brass_tex,
                            );
                        } else if b == BLOCK_MILLSTONE {
                            let base_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let slate_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_SLATE, sky, blk, ao, false);
                            let wheel_tex =
                                pack_voxel_tex_layer(BLOCK_MILLSTONE, sky, blk, ao, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.10, by, bz + 0.10],
                                [bx + 0.90, by + 0.24, bz + 0.90],
                                base_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.06, by + 0.24, bz + 0.06],
                                [bx + 0.94, by + 0.44, bz + 0.94],
                                slate_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.10, by + 0.44, bz + 0.10],
                                [bx + 0.90, by + 0.74, bz + 0.90],
                                wheel_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.36, by + 0.74, bz + 0.36],
                                [bx + 0.64, by + 0.94, bz + 0.64],
                                brass_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.72, by + 0.74, bz + 0.44],
                                [bx + 0.86, by + 0.90, bz + 0.56],
                                brass_tex,
                            );
                        } else if b == BLOCK_LOOM {
                            let post_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let beam_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_PLANK, sky, blk, ao, false);
                            let cloth_tex = pack_voxel_tex_layer(BLOCK_LOOM, sky, blk, ao, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            // Base plinth (0.00..0.26)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.06, by, bz + 0.14],
                                [bx + 0.94, by + 0.26, bz + 0.86],
                                beam_tex,
                            );
                            // Side uprights stop cleanly beneath the top crossbar (0.26..0.84) to avoid z-fighting
                            for lx0 in [0.06_f32, 0.80] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + lx0, by + 0.26, bz + 0.16],
                                    [bx + lx0 + 0.14, by + 0.84, bz + 0.34],
                                    post_tex,
                                );
                            }
                            // Top crossbar sits cleanly on top of the uprights (0.84..0.98)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.04, by + 0.84, bz + 0.14],
                                [bx + 0.96, by + 0.98, bz + 0.38],
                                beam_tex,
                            );
                            // Vertical woven warp inset slightly inside the frame (y=0.268..0.832, z=0.27..0.41)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.21, by + 0.268, bz + 0.27],
                                [bx + 0.79, by + 0.832, bz + 0.41],
                                cloth_tex,
                            );
                            // Horizontal woven cloth bed inset above base and in front of vertical warp (y=0.268..0.43, z=0.415..0.78)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.21, by + 0.268, bz + 0.415],
                                [bx + 0.79, by + 0.43, bz + 0.78],
                                cloth_tex,
                            );
                            // Front brass beater/shuttle bar in front of the vertical warp (z=0.19..0.265)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.14, by + 0.48, bz + 0.19],
                                [bx + 0.86, by + 0.56, bz + 0.265],
                                brass_tex,
                            );
                        } else if b == BLOCK_MIXER_VAT {
                            let leg_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let vat_tex =
                                pack_voxel_tex_layer(BLOCK_MIXER_VAT, sky, blk, ao, false);
                            let copper_tex =
                                pack_voxel_tex_layer(BLOCK_COPPER_COIL, sky, blk, ao, false);
                            let tonic_tex =
                                pack_voxel_tex_layer(BLOCK_AETHER_GLASS, sky, blk, ao, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            for (lx0, lz0) in [
                                (0.10_f32, 0.10_f32),
                                (0.74, 0.10),
                                (0.10, 0.74),
                                (0.74, 0.74),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + lx0, by, bz + lz0],
                                    [bx + lx0 + 0.16, by + 0.18, bz + lz0 + 0.16],
                                    leg_tex,
                                );
                            }
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.08, by + 0.16, bz + 0.08],
                                [bx + 0.92, by + 0.84, bz + 0.92],
                                vat_tex,
                            );
                            for hy in [0.26_f32, 0.68] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.05, by + hy, bz + 0.05],
                                    [bx + 0.95, by + hy + 0.09, bz + 0.95],
                                    copper_tex,
                                );
                            }
                            push_box(
                                &mut water_vertices,
                                &mut water_indices,
                                [bx + 0.16, by + 0.80, bz + 0.16],
                                [bx + 0.84, by + 0.88, bz + 0.84],
                                tonic_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.44, by + 0.84, bz + 0.44],
                                [bx + 0.56, by + 0.98, bz + 0.56],
                                brass_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.24, by + 0.90, bz + 0.46],
                                [bx + 0.76, by + 0.96, bz + 0.54],
                                brass_tex,
                            );
                        } else if b == BLOCK_FURNACE {
                            let slate_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_SLATE, sky, blk, ao, false);
                            let body_tex = pack_voxel_tex_layer(BLOCK_FURNACE, sky, blk, ao, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.04, by, bz + 0.04],
                                [bx + 0.96, by + 0.20, bz + 0.96],
                                slate_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.08, by + 0.20, bz + 0.08],
                                [bx + 0.92, by + 0.80, bz + 0.92],
                                body_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.28, by + 0.80, bz + 0.28],
                                [bx + 0.72, by + 0.92, bz + 0.72],
                                brass_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.34, by + 0.92, bz + 0.34],
                                [bx + 0.66, by + 1.00, bz + 0.66],
                                slate_tex,
                            );
                        }
                        if matches!(
                            b,
                            BLOCK_WORKBENCH
                                | BLOCK_MILLSTONE
                                | BLOCK_LOOM
                                | BLOCK_MIXER_VAT
                                | BLOCK_FURNACE
                        ) {
                            if let Some(facings) = block_facings {
                                let wp = BlockPos {
                                    x: chunk.cx * (CHUNK_SIZE_X as i32) + (lx as i32),
                                    y: ly as i32,
                                    z: chunk.cz * (CHUNK_SIZE_Z as i32) + (lz as i32),
                                };
                                if let Some(&facing) = facings.get(&wp) {
                                    rotate_vertices_cardinal(
                                        &mut vertices[station_v0..],
                                        bx + 0.5,
                                        bz + 0.5,
                                        facing,
                                    );
                                }
                            }
                        } else if b == engine_core::BLOCK_WINDMILL_SAIL {
                            let sail_tex =
                                pack_light_bits(sky, blk, ao) | pack_rgb555_layer([238, 230, 198]);
                            let wood_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_PLANK, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.04, by + 0.04, bz + 0.04],
                                [bx + 0.96, by + 0.96, bz + 0.96],
                                sail_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.42, by, bz],
                                [bx + 0.58, by + 1.0, bz + 1.0],
                                wood_tex,
                            );
                        } else if b == BLOCK_HEALING_CRYSTAL {
                            let slate_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_SLATE, sky, blk, ao, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            // Low grounded stone & brass plinth beneath the floating pink crystal.
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.16, by, bz + 0.16],
                                [bx + 0.84, by + 0.08, bz + 0.84],
                                slate_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.26, by + 0.08, bz + 0.26],
                                [bx + 0.74, by + 0.14, bz + 0.74],
                                brass_tex,
                            );
                        } else if is_sapling_block(b) {
                            let (stem_block, crown_block) = match b {
                                BLOCK_CHERRY_SAPLING => (BLOCK_TIMBER_LOG, BLOCK_CHERRY_LEAVES),
                                BLOCK_PINE_SAPLING => (BLOCK_TIMBER_LOG, BLOCK_PINE_LEAVES),
                                BLOCK_MAPLE_SAPLING => (BLOCK_TIMBER_LOG, BLOCK_MAPLE_LEAVES),
                                BLOCK_REDWOOD_SAPLING => (BLOCK_REDWOOD_LOG, BLOCK_PINE_LEAVES),
                                _ => (BLOCK_TIMBER_LOG, BLOCK_LEAF_FOLIAGE),
                            };
                            let stem_tex = pack_voxel_tex_layer(stem_block, sky, blk, ao, false);
                            let crown_tex = pack_voxel_tex_layer(crown_block, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.43, by, bz + 0.43],
                                [bx + 0.57, by + 0.44, bz + 0.57],
                                stem_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.24, by + 0.34, bz + 0.24],
                                [bx + 0.76, by + 0.68, bz + 0.76],
                                crown_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.34, by + 0.66, bz + 0.34],
                                [bx + 0.66, by + 0.88, bz + 0.66],
                                crown_tex,
                            );
                        } else if b == BLOCK_WILDFLOWER_LAVENDER {
                            let stem_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_REED, sky, blk, ao, false);
                            let spike_tex = pack_voxel_tex_layer(
                                BLOCK_WILDFLOWER_LAVENDER,
                                sky,
                                blk,
                                ao,
                                false,
                            );
                            for (fx, fz, fh) in [
                                (0.24_f32, 0.28_f32, 0.36_f32),
                                (0.68, 0.26, 0.42),
                                (0.34, 0.70, 0.40),
                                (0.72, 0.66, 0.34),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + fx - 0.035, by, bz + fz - 0.035],
                                    [bx + fx + 0.035, by + fh, bz + fz + 0.035],
                                    stem_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + fx - 0.075, by + fh - 0.02, bz + fz - 0.075],
                                    [bx + fx + 0.075, by + fh + 0.36, bz + fz + 0.075],
                                    spike_tex,
                                );
                            }
                        } else if b == BLOCK_TROPICAL_HIBISCUS {
                            let leaf_tex =
                                pack_voxel_tex_layer(BLOCK_FOREST_FERN, sky, blk, ao, false);
                            let bloom_tex =
                                pack_voxel_tex_layer(BLOCK_TROPICAL_HIBISCUS, sky, blk, ao, false);
                            // Broad tropical base leaves
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.14, by + 0.04, bz + 0.36],
                                [bx + 0.86, by + 0.22, bz + 0.64],
                                leaf_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.36, by + 0.05, bz + 0.14],
                                [bx + 0.64, by + 0.21, bz + 0.86],
                                leaf_tex,
                            );
                            for (fx, fz, fh) in [(0.34_f32, 0.40_f32, 0.56_f32), (0.66, 0.62, 0.48)]
                            {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + fx - 0.045, by, bz + fz - 0.045],
                                    [bx + fx + 0.045, by + fh, bz + fz + 0.045],
                                    leaf_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + fx - 0.18, by + fh - 0.02, bz + fz - 0.18],
                                    [bx + fx + 0.18, by + fh + 0.16, bz + fz + 0.18],
                                    bloom_tex,
                                );
                            }
                        } else if is_wildflower_block(b) {
                            let stem_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_REED, sky, blk, ao, false);
                            let petal_blk = if b == BLOCK_WILDFLOWER_AETHER {
                                blk.max(9)
                            } else {
                                blk
                            };
                            let petal_tex = pack_voxel_tex_layer(b, sky, petal_blk, ao, false);
                            let bud_r = if b == BLOCK_WILDFLOWER_ROSE {
                                0.11
                            } else {
                                0.13
                            };
                            for (fx, fz, fh) in [
                                (0.28_f32, 0.30_f32, 0.44_f32),
                                (0.64, 0.34, 0.54),
                                (0.46, 0.68, 0.48),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + fx - 0.04, by, bz + fz - 0.04],
                                    [bx + fx + 0.04, by + fh, bz + fz + 0.04],
                                    stem_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + fx - bud_r, by + fh - 0.03, bz + fz - bud_r],
                                    [bx + fx + bud_r, by + fh + 0.15, bz + fz + bud_r],
                                    petal_tex,
                                );
                            }
                        } else if b == BLOCK_TALL_GRASS {
                            let grass_tex =
                                pack_voxel_tex_layer(BLOCK_TALL_GRASS, sky, blk, ao, false);
                            for (gx, gz, gw, gd, gh) in [
                                (0.16_f32, 0.22_f32, 0.10_f32, 0.10_f32, 0.52_f32),
                                (0.46, 0.18, 0.10, 0.10, 0.66),
                                (0.72, 0.34, 0.10, 0.10, 0.46),
                                (0.28, 0.62, 0.10, 0.10, 0.60),
                                (0.62, 0.68, 0.10, 0.10, 0.48),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + gx, by, bz + gz],
                                    [bx + gx + gw, by + gh, bz + gz + gd],
                                    grass_tex,
                                );
                            }
                        } else if b == BLOCK_FOREST_FERN {
                            let fern_tex =
                                pack_voxel_tex_layer(BLOCK_FOREST_FERN, sky, blk, ao, false);
                            // Central rosette + 4 arching outward fern fronds (inset Z/X to avoid coplanar Z-fighting)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.38, by, bz + 0.38],
                                [bx + 0.62, by + 0.42, bz + 0.62],
                                fern_tex,
                            );
                            for (x0, y0, z0, x1, y1, z1) in [
                                (0.08_f32, 0.18_f32, 0.40_f32, 0.38_f32, 0.36_f32, 0.60_f32),
                                (0.62, 0.20, 0.40, 0.92, 0.38, 0.60),
                                (0.40, 0.18, 0.08, 0.60, 0.36, 0.38),
                                (0.40, 0.20, 0.62, 0.60, 0.38, 0.92),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + x0, by + y0, bz + z0],
                                    [bx + x1, by + y1, bz + z1],
                                    fern_tex,
                                );
                            }
                        } else if b == BLOCK_WILD_SHRUB {
                            let twig_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let bush_tex =
                                pack_voxel_tex_layer(BLOCK_WILD_SHRUB, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.40, by, bz + 0.40],
                                [bx + 0.60, by + 0.28, bz + 0.60],
                                twig_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.12, by + 0.16, bz + 0.12],
                                [bx + 0.88, by + 0.64, bz + 0.88],
                                bush_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.24, by + 0.60, bz + 0.24],
                                [bx + 0.76, by + 0.84, bz + 0.76],
                                bush_tex,
                            );
                        } else if b == BLOCK_DESERT_SAGE {
                            let twig_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let sage_tex =
                                pack_voxel_tex_layer(BLOCK_DESERT_SAGE, sky, blk, ao, false);
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.43, by, bz + 0.43],
                                [bx + 0.57, by + 0.34, bz + 0.57],
                                twig_tex,
                            );
                            for (x0, y0, z0, x1, y1, z1) in [
                                (0.16_f32, 0.22_f32, 0.18_f32, 0.56_f32, 0.58_f32, 0.58_f32),
                                (0.44, 0.26, 0.40, 0.86, 0.64, 0.82),
                                (0.24, 0.44, 0.32, 0.74, 0.74, 0.72),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + x0, by + y0, bz + z0],
                                    [bx + x1, by + y1, bz + z1],
                                    sage_tex,
                                );
                            }
                        } else if b == BLOCK_PRICKLY_PEAR {
                            let pad_tex = pack_voxel_tex_layer(BLOCK_CACTUS, sky, blk, ao, false);
                            let bloom_tex =
                                pack_voxel_tex_layer(BLOCK_PRICKLY_PEAR, sky, blk, ao, false);
                            // Two low succulent paddles + magenta cactus blossoms on top
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.22, by, bz + 0.36],
                                [bx + 0.58, by + 0.48, bz + 0.56],
                                pad_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.48, by + 0.10, bz + 0.46],
                                [bx + 0.82, by + 0.58, bz + 0.66],
                                pad_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.30, by + 0.48, bz + 0.38],
                                [bx + 0.48, by + 0.62, bz + 0.54],
                                bloom_tex,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.58, by + 0.58, bz + 0.48],
                                [bx + 0.74, by + 0.72, bz + 0.64],
                                bloom_tex,
                            );
                        } else if b == BLOCK_GLOW_MUSHROOM || b == BLOCK_RED_TOADSTOOL {
                            let is_glow = b == BLOCK_GLOW_MUSHROOM;
                            let stem_tex = if is_glow {
                                pack_voxel_tex_layer(BLOCK_SNOW_LAYER, sky, blk.max(6), ao, false)
                            } else {
                                pack_voxel_tex_layer(BLOCK_DESERT_SAND, sky, blk, ao, false)
                            };
                            let cap_tex = pack_voxel_tex_layer(
                                b,
                                sky,
                                if is_glow { blk.max(8) } else { blk },
                                ao,
                                false,
                            );
                            let caps: &[(f32, f32, f32, f32)] = if is_glow {
                                &[
                                    (0.32, 0.34, 0.38, 0.16),
                                    (0.64, 0.40, 0.28, 0.13),
                                    (0.48, 0.68, 0.22, 0.11),
                                ]
                            } else {
                                &[(0.38, 0.42, 0.34, 0.20), (0.68, 0.64, 0.22, 0.13)]
                            };
                            for &(mx, mz, mh, cr) in caps {
                                let sr = (cr * 0.42).max(0.05);
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + mx - sr, by, bz + mz - sr],
                                    [bx + mx + sr, by + mh, bz + mz + sr],
                                    stem_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + mx - cr, by + mh - 0.03, bz + mz - cr],
                                    [bx + mx + cr, by + mh + 0.14, bz + mz + cr],
                                    cap_tex,
                                );
                            }
                        } else if b == BLOCK_STALACTITE {
                            let above_b = neighbor_block(chunk, neighbors, ilx, ily + 1, ilz);
                            let below_b = neighbor_block(chunk, neighbors, ilx, ily - 1, ilz);
                            let spire_tex = pack_voxel_tex_layer(b, sky, blk, ao, false);
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            push_stalactite_mesh(
                                &mut vertices,
                                &mut indices,
                                bx,
                                by,
                                bz,
                                wx,
                                ily as i32,
                                wz,
                                above_b,
                                below_b,
                                spire_tex,
                            );
                        } else if b == BLOCK_AETHER_CRYSTAL_SPIRE {
                            let above_b = neighbor_block(chunk, neighbors, ilx, ily + 1, ilz);
                            let below_b = neighbor_block(chunk, neighbors, ilx, ily - 1, ilz);
                            let spire_tex = pack_voxel_tex_layer(b, sky, blk.max(8), 15, false);
                            let brass_tex =
                                pack_voxel_tex_layer(BLOCK_BRASS_CASING, sky, blk, ao, false);
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            push_aether_crystal_spire_mesh(
                                &mut water_vertices,
                                &mut water_indices,
                                &mut vertices,
                                &mut indices,
                                bx,
                                by,
                                bz,
                                wx,
                                ily as i32,
                                wz,
                                above_b,
                                below_b,
                                spire_tex,
                                brass_tex,
                            );
                        } else if b == BLOCK_AETHER_CRYSTAL_CLUSTER {
                            let adj = [
                                neighbor_block(chunk, neighbors, ilx, ily - 1, ilz), // -Y floor
                                neighbor_block(chunk, neighbors, ilx, ily + 1, ilz), // +Y ceil
                                neighbor_block(chunk, neighbors, ilx - 1, ily, ilz), // -X wall
                                neighbor_block(chunk, neighbors, ilx + 1, ily, ilz), // +X wall
                                neighbor_block(chunk, neighbors, ilx, ily, ilz - 1), // -Z wall
                                neighbor_block(chunk, neighbors, ilx, ily, ilz + 1), // +Z wall
                            ];
                            let clus_tex = pack_voxel_tex_layer(b, sky, blk.max(7), 15, false);
                            let matrix_tex =
                                pack_voxel_tex_layer(BLOCK_STORM_SLATE, sky, blk, ao, false);
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            push_aether_crystal_cluster_mesh(
                                &mut water_vertices,
                                &mut water_indices,
                                &mut vertices,
                                &mut indices,
                                bx,
                                by,
                                bz,
                                wx,
                                ily as i32,
                                wz,
                                adj,
                                clus_tex,
                                matrix_tex,
                            );
                        } else if b == BLOCK_GLOW_VINE {
                            let below_b = neighbor_block(chunk, neighbors, ilx, ily - 1, ilz);
                            let continues_below =
                                matches!(below_b, BLOCK_GLOW_VINE | BLOCK_SKY_BLOSSOM_VINE);
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let col_h = (wx.wrapping_mul(374_761_393)
                                ^ wz.wrapping_mul(668_265_263))
                                as u32;
                            let seg_h = (wx.wrapping_mul(73_856_093)
                                ^ (ily as i32).wrapping_mul(19_349_663)
                                ^ wz.wrapping_mul(83_492_791))
                                as u32;
                            let rot = (col_h & 3) as u8;
                            let vine_tex = pack_voxel_tex_layer(b, sky, blk.max(7), ao, false);
                            let bud_tex = pack_voxel_tex_layer(
                                BLOCK_GLOW_MUSHROOM,
                                sky,
                                blk.max(9),
                                ao,
                                false,
                            );
                            let v0 = vertices.len();
                            for (idx, &(vx, vz, tip_len)) in [
                                (0.26f32, 0.28f32, 0.90f32),
                                (0.62, 0.36, 0.74),
                                (0.46, 0.70, 0.84),
                            ]
                            .iter()
                            .enumerate()
                            {
                                let y0 = if continues_below {
                                    by
                                } else {
                                    let len = (tip_len
                                        - ((col_h >> (idx * 3 + 2)) & 3) as f32 * 0.05)
                                        .max(0.56);
                                    by + (1.0 - len)
                                };
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + vx - 0.038, y0, bz + vz - 0.038],
                                    [bx + vx + 0.038, by + 1.0, bz + vz + 0.038],
                                    vine_tex,
                                );
                                if !continues_below {
                                    let bud_y0 = (y0 + 0.06).min(by + 0.72);
                                    push_box(
                                        &mut vertices,
                                        &mut indices,
                                        [bx + vx - 0.078, bud_y0, bz + vz - 0.078],
                                        [bx + vx + 0.078, bud_y0 + 0.14, bz + vz + 0.078],
                                        bud_tex,
                                    );
                                } else if (idx as u32) != (seg_h % 3) {
                                    let bud_y0 =
                                        by + 0.14 + ((seg_h >> (idx * 4 + 3)) & 7) as f32 * 0.08;
                                    let bud_y0 = bud_y0.min(by + 0.72);
                                    push_box(
                                        &mut vertices,
                                        &mut indices,
                                        [bx + vx - 0.078, bud_y0, bz + vz - 0.078],
                                        [bx + vx + 0.078, bud_y0 + 0.14, bz + vz + 0.078],
                                        bud_tex,
                                    );
                                }
                            }
                            rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
                        } else if b == BLOCK_SKY_BLOSSOM_VINE {
                            let below_b = neighbor_block(chunk, neighbors, ilx, ily - 1, ilz);
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let col_h = (wx.wrapping_mul(374_761_393)
                                ^ wz.wrapping_mul(668_265_263))
                                as u32;
                            let seg_h = (wx.wrapping_mul(73_856_093)
                                ^ (ily as i32).wrapping_mul(19_349_663)
                                ^ wz.wrapping_mul(83_492_791))
                                as u32;
                            let vine_tex =
                                pack_voxel_tex_layer(BLOCK_GLOW_VINE, sky, blk.max(6), ao, false);
                            let rose_tex = pack_light_bits(sky, blk.max(8), ao)
                                | pack_rgb555_layer([242, 148, 178]);
                            let cyan_tex = pack_light_bits(sky, blk.max(8), ao)
                                | pack_rgb555_layer([104, 236, 224]);
                            let is_tip =
                                !matches!(below_b, BLOCK_SKY_BLOSSOM_VINE | BLOCK_GLOW_VINE);
                            let rot = (col_h & 3) as u8;
                            let v0 = vertices.len();
                            for (idx, &(vx, vz, len_base)) in [
                                (0.26f32, 0.28f32, 0.94f32),
                                (0.62, 0.36, 0.78),
                                (0.46, 0.70, 0.88),
                            ]
                            .iter()
                            .enumerate()
                            {
                                let len = if is_tip {
                                    (len_base - ((col_h >> (idx * 3 + 2)) & 3) as f32 * 0.07)
                                        .max(0.56)
                                } else {
                                    1.0
                                };
                                let y0 = by + (1.0 - len);
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + vx - 0.038, y0, bz + vz - 0.038],
                                    [bx + vx + 0.038, by + 1.0, bz + vz + 0.038],
                                    vine_tex,
                                );
                                // Hanging rose-gold & aether-cyan sky-bell blossoms (>= 0.02 outside stem)
                                let bell_tex = if ((idx as u32) + (seg_h >> 5)) & 1 == 0 {
                                    rose_tex
                                } else {
                                    cyan_tex
                                };
                                let by0 = if is_tip {
                                    (y0 + 0.08).min(by + 0.72)
                                } else {
                                    (by + 0.14 + ((seg_h >> (idx * 4 + 3)) & 7) as f32 * 0.08)
                                        .min(by + 0.72)
                                };
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + vx - 0.085, by0, bz + vz - 0.085],
                                    [bx + vx + 0.085, by0 + 0.14, bz + vz + 0.085],
                                    bell_tex,
                                );
                                if is_tip && idx == 0 {
                                    // Extra luminous lantern-blossom cluster near the bottom tip
                                    push_box(
                                        &mut vertices,
                                        &mut indices,
                                        [bx + vx - 0.105, y0 + 0.34, bz + vz - 0.105],
                                        [bx + vx + 0.105, y0 + 0.48, bz + vz + 0.105],
                                        cyan_tex,
                                    );
                                }
                            }
                            rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
                        } else if b == BLOCK_DRIFT_ROOT {
                            let above_b = neighbor_block(chunk, neighbors, ilx, ily + 1, ilz);
                            let below_b = neighbor_block(chunk, neighbors, ilx, ily - 1, ilz);
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let col_h = (wx.wrapping_mul(374_761_393)
                                ^ wz.wrapping_mul(668_265_263))
                                as u32;
                            let rot = (col_h & 3) as u8;
                            let bark_tex =
                                pack_voxel_tex_layer(BLOCK_TIMBER_LOG, sky, blk, ao, false);
                            let moss_tex = pack_voxel_tex_layer(
                                engine_core::BLOCK_CAVERN_MOSS,
                                sky,
                                blk,
                                ao,
                                false,
                            );
                            let above_root = above_b == BLOCK_DRIFT_ROOT;
                            let below_root = below_b == BLOCK_DRIFT_ROOT;
                            let v0 = vertices.len();
                            if !above_root && below_root {
                                // Thick braided root crown anchored to island belly / tree limb
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.24, by + 0.62, bz + 0.24],
                                    [bx + 0.76, by + 1.00, bz + 0.76],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.30, by + 0.32, bz + 0.30],
                                    [bx + 0.58, by + 0.62, bz + 0.58],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.59, by + 0.00, bz + 0.48],
                                    [bx + 0.75, by + 0.60, bz + 0.64],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.32, by + 0.00, bz + 0.32],
                                    [bx + 0.52, by + 0.31, bz + 0.52],
                                    bark_tex,
                                );
                                // Moss accent collar cleanly offset from bark
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.22, by + 0.68, bz + 0.77],
                                    [bx + 0.60, by + 0.90, bz + 0.85],
                                    moss_tex,
                                );
                            } else if above_root && below_root {
                                // Gnarled dual-strand mid-shaft
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.30, by, bz + 0.30],
                                    [bx + 0.52, by + 1.0, bz + 0.52],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.56, by, bz + 0.48],
                                    [bx + 0.74, by + 1.0, bz + 0.68],
                                    bark_tex,
                                );
                                // Non-overlapping woody knot bridge + moss tuft
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.52, by + 0.40, bz + 0.48],
                                    [bx + 0.56, by + 0.62, bz + 0.56],
                                    moss_tex,
                                );
                            } else {
                                // Slim forked root whiskers at the free bottom tip
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.32, by + 0.54, bz + 0.32],
                                    [bx + 0.52, by + 1.00, bz + 0.52],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.56, by + 0.42, bz + 0.48],
                                    [bx + 0.72, by + 1.00, bz + 0.64],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.34, by + 0.14, bz + 0.36],
                                    [bx + 0.46, by + 0.54, bz + 0.48],
                                    bark_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.58, by + 0.24, bz + 0.50],
                                    [bx + 0.68, by + 0.42, bz + 0.60],
                                    moss_tex,
                                );
                            }
                            rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
                        } else if b == BLOCK_KELP_FROND {
                            let above_b = neighbor_block(chunk, neighbors, ilx, ily + 1, ilz);
                            let is_top = above_b != BLOCK_KELP_FROND;
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let seg_h = (wx.wrapping_mul(73_856_093)
                                ^ (ily as i32).wrapping_mul(19_349_663)
                                ^ wz.wrapping_mul(83_492_791))
                                as u32;
                            let rot = ((wx ^ wz) & 3) as u8;
                            let stem_tex = pack_light_bits(sky, blk.max(2), ao)
                                | pack_rgb555_layer([26, 118, 76]);
                            let blade_tex = pack_light_bits(sky, blk.max(2), ao)
                                | pack_rgb555_layer([46, 164, 102]);
                            let bladder_tex = pack_light_bits(sky, blk.max(5), ao)
                                | pack_rgb555_layer([222, 204, 86]);
                            let sway = ((seg_h & 3) as f32 - 1.5) * 0.05;
                            let top_y = if is_top { by + 0.86 } else { by + 1.0 };
                            let v0 = vertices.len();
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.44 + sway, by, bz + 0.44],
                                [bx + 0.56 + sway, top_y, bz + 0.56],
                                stem_tex,
                            );
                            // Staggered wavy kelp blades offset cleanly from the stalk
                            let side = if (seg_h >> 3) & 1 == 0 {
                                1.0_f32
                            } else {
                                -1.0_f32
                            };
                            let blade_y = by + 0.16 + ((seg_h >> 5) & 3) as f32 * 0.10;
                            let b_x0 = if side > 0.0 {
                                bx + 0.56 + sway
                            } else {
                                bx + 0.16 + sway
                            };
                            let b_x1 = if side > 0.0 {
                                bx + 0.84 + sway
                            } else {
                                bx + 0.44 + sway
                            };
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [b_x0, blade_y, bz + 0.46],
                                [b_x1, (blade_y + 0.34).min(top_y), bz + 0.54],
                                blade_tex,
                            );
                            if (seg_h >> 7) & 1 == 0 {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.46 + sway, blade_y + 0.06, bz + 0.56],
                                    [bx + 0.54 + sway, (blade_y + 0.16).min(top_y), bz + 0.68],
                                    bladder_tex,
                                );
                            }
                            rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
                        } else if b == BLOCK_SEAGRASS_TUFT {
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let h = (wx.wrapping_mul(374_761_393) ^ wz.wrapping_mul(668_265_263))
                                as u32;
                            let rot = (h & 3) as u8;
                            let g1 =
                                pack_light_bits(sky, blk, ao) | pack_rgb555_layer([38, 148, 96]);
                            let g2 =
                                pack_light_bits(sky, blk, ao) | pack_rgb555_layer([62, 184, 122]);
                            let v0 = vertices.len();
                            for (i, &(ox, oz, bh)) in [
                                (0.24_f32, 0.28_f32, 0.54_f32),
                                (0.68, 0.26, 0.72),
                                (0.48, 0.50, 0.64),
                                (0.28, 0.72, 0.46),
                                (0.72, 0.68, 0.58),
                            ]
                            .iter()
                            .enumerate()
                            {
                                let tex = if i % 2 == 0 { g1 } else { g2 };
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + ox - 0.045, by, bz + oz - 0.045],
                                    [bx + ox + 0.045, by + bh, bz + oz + 0.045],
                                    tex,
                                );
                            }
                            rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
                        } else if b == BLOCK_PRISM_CORAL {
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let h = (wx.wrapping_mul(374_761_393)
                                ^ (ily as i32).wrapping_mul(19_349_663)
                                ^ wz.wrapping_mul(668_265_263))
                                as u32;
                            let (c_base, c_tip) = match (h >> 2) & 3 {
                                0 => ([224, 92, 128], [250, 174, 198]),
                                1 => ([48, 188, 194], [126, 242, 236]),
                                2 => ([158, 92, 224], [218, 166, 250]),
                                _ => ([238, 172, 54], [252, 228, 132]),
                            };
                            let base_t =
                                pack_light_bits(sky, blk.max(4), ao) | pack_rgb555_layer(c_base);
                            let tip_t =
                                pack_light_bits(sky, blk.max(5), ao) | pack_rgb555_layer(c_tip);
                            let rot = (h & 3) as u8;
                            let v0 = vertices.len();
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.36, by, bz + 0.36],
                                [bx + 0.64, by + 0.24, bz + 0.64],
                                base_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.16, by + 0.24, bz + 0.40],
                                [bx + 0.36, by + 0.66, bz + 0.60],
                                base_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.64, by + 0.24, bz + 0.42],
                                [bx + 0.84, by + 0.58, bz + 0.58],
                                base_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.40, by + 0.24, bz + 0.16],
                                [bx + 0.60, by + 0.52, bz + 0.36],
                                tip_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.42, by + 0.24, bz + 0.64],
                                [bx + 0.58, by + 0.72, bz + 0.82],
                                tip_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.14, by + 0.66, bz + 0.38],
                                [bx + 0.38, by + 0.78, bz + 0.62],
                                tip_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.40, by + 0.72, bz + 0.62],
                                [bx + 0.60, by + 0.84, bz + 0.84],
                                tip_t,
                            );
                            rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
                        } else if b == BLOCK_ABYSSAL_ANEMONE {
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let h = (wx.wrapping_mul(127_412_617) ^ wz.wrapping_mul(224_682_251))
                                as u32;
                            let glow_rgb = match (h >> 2) % 3 {
                                0 => [74, 240, 250],
                                1 => [186, 118, 252],
                                _ => [248, 108, 212],
                            };
                            let base_t = pack_light_bits(sky, blk.max(3), ao)
                                | pack_rgb555_layer([46, 36, 72]);
                            let glow_t =
                                pack_light_bits(sky, blk.max(9), 15) | pack_rgb555_layer(glow_rgb);
                            let v0 = vertices.len();
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.30, by, bz + 0.30],
                                [bx + 0.70, by + 0.28, bz + 0.70],
                                base_t,
                            );
                            for &(tx, tz, th) in &[
                                (0.26_f32, 0.28_f32, 0.62_f32),
                                (0.74, 0.28, 0.56),
                                (0.28, 0.74, 0.58),
                                (0.72, 0.72, 0.66),
                                (0.50, 0.50, 0.74),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + tx - 0.055, by + 0.28, bz + tz - 0.055],
                                    [bx + tx + 0.055, by + th, bz + tz + 0.055],
                                    glow_t,
                                );
                            }
                            rotate_vertices_cardinal(
                                &mut vertices[v0..],
                                bx + 0.5,
                                bz + 0.5,
                                (h & 3) as u8,
                            );
                        } else if b == BLOCK_LOTUS_PAD {
                            let wx = chunk.cx * (CHUNK_SIZE_X as i32) + (ilx as i32);
                            let wz = chunk.cz * (CHUNK_SIZE_Z as i32) + (ilz as i32);
                            let h = (wx.wrapping_mul(374_761_393) ^ wz.wrapping_mul(668_265_263))
                                as u32;
                            let pad_t =
                                pack_light_bits(sky, blk, ao) | pack_rgb555_layer([58, 162, 78]);
                            let rim_t =
                                pack_light_bits(sky, blk, ao) | pack_rgb555_layer([42, 128, 60]);
                            let v0 = vertices.len();
                            // Hover cleanly at by + 0.01..0.06 above the sea surface (y - 0.12)
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.10, by + 0.01, bz + 0.18],
                                [bx + 0.90, by + 0.06, bz + 0.82],
                                pad_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.18, by + 0.01, bz + 0.08],
                                [bx + 0.56, by + 0.06, bz + 0.18],
                                rim_t,
                            );
                            push_box(
                                &mut vertices,
                                &mut indices,
                                [bx + 0.18, by + 0.01, bz + 0.82],
                                [bx + 0.82, by + 0.06, bz + 0.92],
                                rim_t,
                            );
                            if (h >> 4) % 10 < 4 {
                                let petal_rgb = if (h >> 8) & 1 == 0 {
                                    [248, 152, 188]
                                } else {
                                    [252, 232, 146]
                                };
                                let petal_t = pack_light_bits(sky, blk.max(4), ao)
                                    | pack_rgb555_layer(petal_rgb);
                                let core_t = pack_light_bits(sky, blk.max(6), ao)
                                    | pack_rgb555_layer([252, 214, 72]);
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.36, by + 0.06, bz + 0.36],
                                    [bx + 0.64, by + 0.14, bz + 0.64],
                                    petal_t,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + 0.43, by + 0.14, bz + 0.43],
                                    [bx + 0.57, by + 0.22, bz + 0.57],
                                    core_t,
                                );
                            }
                            rotate_vertices_cardinal(
                                &mut vertices[v0..],
                                bx + 0.5,
                                bz + 0.5,
                                (h & 3) as u8,
                            );
                        } else if b == BLOCK_GLOW_LICHEN {
                            let coral_tex = pack_voxel_tex_layer(b, sky, blk.max(8), ao, false);
                            let tip_tex = pack_voxel_tex_layer(
                                BLOCK_GLOW_MUSHROOM,
                                sky,
                                blk.max(9),
                                ao,
                                false,
                            );
                            // Branching bioluminescent coral fan cluster
                            for &(cx, cz, ch, cw) in &[
                                (0.34f32, 0.36f32, 0.58f32, 0.11f32),
                                (0.64, 0.44, 0.46, 0.10),
                                (0.48, 0.68, 0.38, 0.09),
                            ] {
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + cx - cw * 0.6, by, bz + cz - cw * 0.6],
                                    [bx + cx + cw * 0.6, by + ch, bz + cz + cw * 0.6],
                                    coral_tex,
                                );
                                push_box(
                                    &mut vertices,
                                    &mut indices,
                                    [bx + cx - cw * 1.2, by + ch - 0.10, bz + cz - cw * 1.2],
                                    [bx + cx + cw * 1.2, by + ch + 0.08, bz + cz + cw * 1.2],
                                    tip_tex,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    // Translucent solid block pass (Aether Glass, Glacial Ice, Aether Crystal): 6-face greedy-meshed
    // into `water_vertices`/`water_indices` so flat ice/glass sheets collapse cleanly while preserving
    // smooth lighting and letting silhouettes pass through interiors.
    if has_translucent_solid_sections {
        for (sy, sec) in chunk.iter_sections() {
            if !sec.contains_block_by(&is_translucent_solid_block) {
                continue;
            }
            let sec_y0 = (sy as usize) * SECTION_SIZE_Y;
            let dense_slice = match sec {
                ChunkSection::Dense(v) => Some(v.as_slice()),
                ChunkSection::Uniform(_) => None,
            };
            let uniform_b = match sec {
                ChunkSection::Uniform(b) => Some(*b),
                ChunkSection::Dense(_) => None,
            };
            let get_local = |lx: usize, ry: usize, lz: usize| -> u16 {
                if let Some(ub) = uniform_b {
                    ub
                } else if let Some(v) = dense_slice {
                    v[ry * xz_len + lz * CHUNK_SIZE_X + lx]
                } else {
                    sec.get(lx, ry, lz)
                }
            };

            // +Y and -Y faces
            for dy in [1_isize, -1_isize] {
                for ry in 0..SECTION_SIZE_Y {
                    let ly = sec_y0 + ry;
                    if ly >= CHUNK_SIZE_Y || (dy < 0 && ly == 0) {
                        continue;
                    }
                    let ily = ly as isize;
                    let mut any = false;
                    for lz in 0..CHUNK_SIZE_Z {
                        let ilz = lz as isize;
                        let row = lz * CHUNK_SIZE_X;
                        for lx in 0..CHUNK_SIZE_X {
                            let block = get_local(lx, ry, lz);
                            if !is_translucent_solid_block(block) {
                                mask[row + lx] = 0;
                                continue;
                            }
                            let adj = if dy > 0 && ly + 1 >= CHUNK_SIZE_Y {
                                BLOCK_AIR
                            } else {
                                neighbor_block(chunk, neighbors, lx as isize, ily + dy, ilz)
                            };
                            if should_draw_face(block, adj) {
                                let sheltered = dy > 0 && (ly as i32) < col_sky_y[row + lx];
                                mask[row + lx] = light_field
                                    .pack_face_mask(block, lx, ly, lz, 0, dy, 0, sheltered);
                                any = true;
                            } else {
                                mask[row + lx] = 0;
                            }
                        }
                    }
                    if any {
                        greedy_rectangles_capped(
                            CHUNK_SIZE_X,
                            CHUNK_SIZE_Z,
                            1,
                            1,
                            &mut mask[..xz_len],
                            |u, v, w, h, tex| {
                                emit_greedy_or_smooth_quad(
                                    &light_field,
                                    &mut water_vertices,
                                    &mut water_indices,
                                    ox,
                                    oz,
                                    u,
                                    ly,
                                    v,
                                    w,
                                    h,
                                    0,
                                    dy,
                                    0,
                                    tex,
                                );
                            },
                        );
                    }
                }
            }

            // +X and -X faces (u = lz, v = ry)
            for dx in [1_isize, -1_isize] {
                for lx in 0..CHUNK_SIZE_X {
                    let ilx = lx as isize;
                    let mut any = false;
                    for ry in 0..SECTION_SIZE_Y {
                        let ly = sec_y0 + ry;
                        if ly >= CHUNK_SIZE_Y {
                            mask[ry * CHUNK_SIZE_Z..(ry + 1) * CHUNK_SIZE_Z].fill(0);
                            continue;
                        }
                        let ily = ly as isize;
                        let row = ry * CHUNK_SIZE_Z;
                        for lz in 0..CHUNK_SIZE_Z {
                            let block = get_local(lx, ry, lz);
                            if !is_translucent_solid_block(block) {
                                mask[row + lz] = 0;
                                continue;
                            }
                            let adj = neighbor_block(chunk, neighbors, ilx + dx, ily, lz as isize);
                            if should_draw_face(block, adj) {
                                mask[row + lz] =
                                    light_field.pack_face_mask(block, lx, ly, lz, dx, 0, 0, false);
                                any = true;
                            } else {
                                mask[row + lz] = 0;
                            }
                        }
                    }
                    if any {
                        let sl = SECTION_SIZE_Y * CHUNK_SIZE_Z;
                        greedy_rectangles_capped(
                            CHUNK_SIZE_Z,
                            SECTION_SIZE_Y,
                            1,
                            1,
                            &mut mask[..sl],
                            |u, v, w, h, tex| {
                                emit_greedy_or_smooth_quad(
                                    &light_field,
                                    &mut water_vertices,
                                    &mut water_indices,
                                    ox,
                                    oz,
                                    lx,
                                    sec_y0 + v,
                                    u,
                                    w,
                                    h,
                                    dx,
                                    0,
                                    0,
                                    tex,
                                );
                            },
                        );
                    }
                }
            }

            // +Z and -Z faces (u = lx, v = ry)
            for dz in [1_isize, -1_isize] {
                for lz in 0..CHUNK_SIZE_Z {
                    let ilz = lz as isize;
                    let mut any = false;
                    for ry in 0..SECTION_SIZE_Y {
                        let ly = sec_y0 + ry;
                        if ly >= CHUNK_SIZE_Y {
                            mask[ry * CHUNK_SIZE_X..(ry + 1) * CHUNK_SIZE_X].fill(0);
                            continue;
                        }
                        let ily = ly as isize;
                        let row = ry * CHUNK_SIZE_X;
                        for lx in 0..CHUNK_SIZE_X {
                            let block = get_local(lx, ry, lz);
                            if !is_translucent_solid_block(block) {
                                mask[row + lx] = 0;
                                continue;
                            }
                            let adj = neighbor_block(chunk, neighbors, lx as isize, ily, ilz + dz);
                            if should_draw_face(block, adj) {
                                mask[row + lx] =
                                    light_field.pack_face_mask(block, lx, ly, lz, 0, 0, dz, false);
                                any = true;
                            } else {
                                mask[row + lx] = 0;
                            }
                        }
                    }
                    if any {
                        let sl = SECTION_SIZE_Y * CHUNK_SIZE_X;
                        greedy_rectangles_capped(
                            CHUNK_SIZE_X,
                            SECTION_SIZE_Y,
                            1,
                            1,
                            &mut mask[..sl],
                            |u, v, w, h, tex| {
                                emit_greedy_or_smooth_quad(
                                    &light_field,
                                    &mut water_vertices,
                                    &mut water_indices,
                                    ox,
                                    oz,
                                    u,
                                    sec_y0 + v,
                                    lz,
                                    w,
                                    h,
                                    0,
                                    0,
                                    dz,
                                    tex,
                                );
                            },
                        );
                    }
                }
            }
        }
    }

    // Unified sloped fluid pass driven by `WorldFluidDef` (Water -> translucent buffer; Lava & Oil -> opaque buffer).
    if has_fluid_sections {
        #[inline(always)]
        fn hides_fluid_face(def: &WorldFluidDef, b: u16) -> bool {
            def.matches_block(b)
                || is_block_opaque(b)
                || is_translucent_solid_block(b)
                || (def.kind == WorldFluidKind::Water && is_submerged_aquatic_block(b))
        }

        #[inline(always)]
        fn is_fluid_occluder_uniform(def: &WorldFluidDef, sec: Option<&ChunkSection>) -> bool {
            matches!(sec, Some(ChunkSection::Uniform(b)) if hides_fluid_face(def, *b))
        }

        #[inline(always)]
        fn is_fluid_top_continuous_uniform(
            def: &WorldFluidDef,
            sec: Option<&ChunkSection>,
        ) -> bool {
            matches!(
                sec,
                Some(ChunkSection::Uniform(b))
                    if def.matches_block(*b)
                        || (def.kind == WorldFluidKind::Water
                            && (*b == BLOCK_ICE || is_submerged_aquatic_block(*b)))
            )
        }

        let base_wx = chunk.cx * (CHUNK_SIZE_X as i32);
        let base_wz = chunk.cz * (CHUNK_SIZE_Z as i32);
        let mut rivers: Option<Vec<_>> = None;
        for (sy, sec) in chunk.iter_sections() {
            if !sec.contains_block_by(&is_fluid_block) {
                continue;
            }
            let is_uniform_sec = matches!(sec, ChunkSection::Uniform(_));
            let (occ_top, occ_bot, occ_px, occ_nx, occ_pz, occ_nz) =
                if let ChunkSection::Uniform(ub) = sec {
                    if let Some(def) = fluid_def_of_block(*ub) {
                        let sec_y1 = (sy as usize + 1) * SECTION_SIZE_Y;
                        let occ_top = sec_y1 < CHUNK_SIZE_Y
                            && is_fluid_top_continuous_uniform(def, chunk.section(sy + 1));
                        let occ_bot =
                            sy == 0 || is_fluid_occluder_uniform(def, chunk.section(sy - 1));
                        let occ_px = is_fluid_occluder_uniform(
                            def,
                            neighbors.pos_x.as_ref().and_then(|c| c.section(sy)),
                        );
                        let occ_nx = is_fluid_occluder_uniform(
                            def,
                            neighbors.neg_x.as_ref().and_then(|c| c.section(sy)),
                        );
                        let occ_pz = is_fluid_occluder_uniform(
                            def,
                            neighbors.pos_z.as_ref().and_then(|c| c.section(sy)),
                        );
                        let occ_nz = is_fluid_occluder_uniform(
                            def,
                            neighbors.neg_z.as_ref().and_then(|c| c.section(sy)),
                        );
                        if occ_top && occ_bot && occ_px && occ_nx && occ_pz && occ_nz {
                            continue;
                        }
                        (occ_top, occ_bot, occ_px, occ_nx, occ_pz, occ_nz)
                    } else {
                        continue;
                    }
                } else {
                    (false, false, false, false, false, false)
                };
            let dense_slice = match sec {
                ChunkSection::Dense(v) => Some(v.as_slice()),
                ChunkSection::Uniform(_) => None,
            };
            for ry in 0..SECTION_SIZE_Y {
                let ly = (sy as usize) * SECTION_SIZE_Y + ry;
                if ly >= CHUNK_SIZE_Y {
                    continue;
                }
                let lw = light_field.window_for_y(ly as isize);
                let sample_fluid_loaded = |nx: isize, ny: isize, nz: isize| -> Option<u16> {
                    if ny < 0 || ny >= CHUNK_SIZE_Y as isize {
                        return Some(BLOCK_AIR);
                    }
                    if !is_neighbor_loaded(neighbors, nx, nz) {
                        return None;
                    }
                    if let Some(w) = lw {
                        if let Some(b) = w.block_at_padded(nx, ny, nz) {
                            return Some(b);
                        }
                    }
                    neighbor_block_loaded(chunk, neighbors, nx, ny, nz)
                };
                let sample_fluid = |nx: isize, ny: isize, nz: isize| -> u16 {
                    sample_fluid_loaded(nx, ny, nz).unwrap_or(BLOCK_AIR)
                };
                let mut flat_water_top_mask = [0u32; CHUNK_SIZE_X * CHUNK_SIZE_Z];
                let mut flat_water_bot_mask = [0u32; CHUNK_SIZE_X * CHUNK_SIZE_Z];
                let mut any_flat_top = false;
                let mut any_flat_bot = false;
                let ry_boundary = (ry == SECTION_SIZE_Y - 1 && !occ_top) || (ry == 0 && !occ_bot);
                let ily = ly as isize;
                let y0 = ly as f32;
                let ry_base = ry * xz_len;
                for lz in 0..CHUNK_SIZE_Z {
                    let lz_boundary =
                        ry_boundary || (lz == CHUNK_SIZE_Z - 1 && !occ_pz) || (lz == 0 && !occ_nz);
                    let ilz = lz as isize;
                    let wz = base_wz + (lz as i32);
                    let z0 = oz + lz as f32;
                    let z1 = z0 + 1.0;
                    let row_base = ry_base + lz * CHUNK_SIZE_X;
                    for lx in 0..CHUNK_SIZE_X {
                        if is_uniform_sec
                            && !lz_boundary
                            && !((lx == CHUNK_SIZE_X - 1 && !occ_px) || (lx == 0 && !occ_nx))
                        {
                            continue;
                        }
                        let block = match (sec, dense_slice) {
                            (ChunkSection::Uniform(b), _) => *b,
                            (_, Some(v)) => v[row_base + lx],
                            _ => sec.get(lx, ry, lz),
                        };
                        let Some(def) = fluid_def_of_block(block) else {
                            continue;
                        };
                        let ilx = lx as isize;
                        let wx = base_wx + (lx as i32);
                        let x0 = ox + lx as f32;
                        let x1 = x0 + 1.0;

                        let top = sample_fluid(ilx, ily + 1, ilz);
                        let bot = sample_fluid(ilx, ily - 1, ilz);
                        let adj_px = sample_fluid_loaded(ilx + 1, ily, ilz);
                        let adj_nx = sample_fluid_loaded(ilx - 1, ily, ilz);
                        let adj_pz = sample_fluid_loaded(ilx, ily, ilz + 1);
                        let adj_nz = sample_fluid_loaded(ilx, ily, ilz - 1);

                        let is_water = def.kind == WorldFluidKind::Water;
                        let top_covered_by_fluid = def.matches_block(top)
                            || (is_water && (top == BLOCK_ICE || is_submerged_aquatic_block(top)));
                        let show_bot = ly > 0 && !hides_fluid_face(def, bot);
                        let show_px = matches!(adj_px, Some(b) if !hides_fluid_face(def, b));
                        let show_nx = matches!(adj_nx, Some(b) if !hides_fluid_face(def, b));
                        let show_pz = matches!(adj_pz, Some(b) if !hides_fluid_face(def, b));
                        let show_nz = matches!(adj_nz, Some(b) if !hides_fluid_face(def, b));

                        if top_covered_by_fluid
                            && !show_bot
                            && !show_px
                            && !show_nx
                            && !show_pz
                            && !show_nz
                        {
                            continue;
                        }

                        let corner_h = |dx_c: isize, dz_c: isize| -> f32 {
                            if top_covered_by_fluid {
                                return 1.0;
                            }
                            let mut sum = 0.0_f32;
                            let mut count = 0u32;
                            for (cx_off, cz_off) in [(0, 0), (-1, 0), (0, -1), (-1, -1)] {
                                let bx = ilx + dx_c + cx_off;
                                let bz = ilz + dz_c + cz_off;
                                if bx != ilx && bz != ilz {
                                    let ox_opaque = matches!(
                                        sample_fluid_loaded(bx, ily, ilz),
                                        Some(b) if is_block_opaque(b)
                                    );
                                    let oz_opaque = matches!(
                                        sample_fluid_loaded(ilx, ily, bz),
                                        Some(b) if is_block_opaque(b)
                                    );
                                    if ox_opaque && oz_opaque {
                                        continue;
                                    }
                                }
                                let Some(nb) = sample_fluid_loaded(bx, ily, bz) else {
                                    continue;
                                };
                                if def.matches_block(nb)
                                    && matches!(
                                        sample_fluid_loaded(bx, ily + 1, bz),
                                        Some(nb_top) if def.matches_block(nb_top)
                                            || (is_water
                                                && (nb_top == BLOCK_ICE
                                                    || is_submerged_aquatic_block(nb_top)))
                                    )
                                {
                                    return 1.0;
                                }
                                if is_water && is_submerged_aquatic_block(nb) {
                                    sum += def.source_height;
                                    count += 1;
                                } else if let Some(lvl) = def.level(nb) {
                                    let h = if lvl > def.max_flow_level {
                                        def.source_height
                                    } else {
                                        def.min_flow_height
                                            + (0.82 - def.min_flow_height)
                                                * (lvl as f32 / def.max_flow_level as f32)
                                    };
                                    sum += h;
                                    count += 1;
                                } else if !is_block_opaque(nb)
                                    && !is_block_collidable(nb)
                                    && !is_fluid_block(nb)
                                {
                                    sum += def.open_corner_height;
                                    count += 1;
                                }
                            }
                            if count == 0 {
                                def.source_height
                            } else {
                                (sum / (count as f32)).clamp(def.open_corner_height, 1.0)
                            }
                        };

                        let h00 = corner_h(0, 0);
                        let h10 = corner_h(1, 0);
                        let h01 = corner_h(0, 1);
                        let h11 = corner_h(1, 1);
                        let top_flush_with_solid = hides_fluid_face(def, top)
                            && h00 >= 0.999
                            && h10 >= 0.999
                            && h01 >= 0.999
                            && h11 >= 0.999;
                        let show_top = !top_covered_by_fluid && !top_flush_with_solid;
                        if !show_top && !show_bot && !show_px && !show_nx && !show_pz && !show_nz {
                            continue;
                        }

                        let tex = if is_water {
                            let (w_sky, w_blk, mut col_depth) =
                                light_field.sample_water_cell(lx, ly, lz);
                            if show_top {
                                let mut probe = 1u8;
                                while probe < 15 && (ly as isize - probe as isize) >= 0 {
                                    let pb = sample_fluid(ilx, ily - probe as isize, ilz);
                                    if !is_water_block(pb) {
                                        break;
                                    }
                                    probe += 1;
                                }
                                col_depth = col_depth.max(probe);
                            }
                            pack_voxel_tex_layer(block, w_sky, w_blk, col_depth.max(1), false)
                        } else {
                            let (f_sky, f_blk, f_ao) =
                                light_field.sample_face_light(block, lx, ly, lz, 0, 0, 0);
                            let em = if def.is_source(block) {
                                def.light_emission_source
                            } else {
                                def.light_emission_flow
                            };
                            let sky_out = if def.blocks_skylight { 0 } else { f_sky };
                            let blk_out = f_blk.max(em);
                            let ao_out = if em > 0 { 15 } else { f_ao };
                            pack_voxel_tex_layer(block, sky_out, blk_out, ao_out, false)
                        };

                        let (out_v, out_i) = if def.translucent_pass {
                            (&mut water_vertices, &mut water_indices)
                        } else {
                            (&mut vertices, &mut indices)
                        };

                        let is_flat_still_water = block == engine_core::BLOCK_WATER
                            && (h00 - def.source_height).abs() < 1e-4
                            && (h10 - def.source_height).abs() < 1e-4
                            && (h01 - def.source_height).abs() < 1e-4
                            && (h11 - def.source_height).abs() < 1e-4;
                        if show_top {
                            if is_flat_still_water {
                                flat_water_top_mask[lz * CHUNK_SIZE_X + lx] = tex;
                                any_flat_top = true;
                            } else {
                                let flow_xz = if block == BLOCK_RIVER_WATER {
                                    if (ly as i32) >= col_sky_y[lz * CHUNK_SIZE_X + lx] {
                                        let river_segs = rivers.get_or_insert_with(|| {
                                            collect_rivers_for_bounds_with_ceiling(
                                                world_seed,
                                                world_ceiling,
                                                base_wx - 2,
                                                base_wx + (CHUNK_SIZE_X as i32) + 2,
                                                base_wz - 2,
                                                base_wz + (CHUNK_SIZE_Z as i32) + 2,
                                            )
                                        });
                                        sample_river_from_segments(river_segs, wx, wz)
                                            .filter(|s| s.in_channel)
                                            .map(|s| s.flow_xz)
                                            .unwrap_or([0.65, 0.25])
                                    } else {
                                        [0.65, 0.25]
                                    }
                                } else if def.is_flow(block) {
                                    let here_lvl =
                                        def.level(block).unwrap_or(def.max_flow_level / 2 + 1)
                                            as f32;
                                    let mut fx = 0.0_f32;
                                    let mut fz = 0.0_f32;
                                    for (dx, dz, nb_opt) in [
                                        (1, 0, adj_px),
                                        (-1, 0, adj_nx),
                                        (0, 1, adj_pz),
                                        (0, -1, adj_nz),
                                    ] {
                                        let Some(nb) = nb_opt else {
                                            continue;
                                        };
                                        if nb == BLOCK_AIR {
                                            fx += dx as f32;
                                            fz += dz as f32;
                                        } else if let Some(nl) = def.level(nb) {
                                            let diff = here_lvl - (nl as f32);
                                            fx += (dx as f32) * diff * 0.5;
                                            fz += (dz as f32) * diff * 0.5;
                                        }
                                    }
                                    let len = (fx * fx + fz * fz).sqrt();
                                    if len > 1e-3 {
                                        [fx / len, fz / len]
                                    } else {
                                        def.idle_flow_uv
                                    }
                                } else {
                                    def.idle_flow_uv
                                };

                                let sx = -((h10 - h00) + (h11 - h01)) * 0.5;
                                let sz = -((h01 - h00) + (h11 - h10)) * 0.5;
                                let inv_len = (sx * sx + 1.0 + sz * sz).sqrt().recip();
                                let top_n = [sx * inv_len, inv_len, sz * inv_len];

                                push_quad_const_uv(
                                    out_v,
                                    out_i,
                                    [x0, y0 + h01, z1],
                                    [x1, y0 + h11, z1],
                                    [x1, y0 + h10, z0],
                                    [x0, y0 + h00, z0],
                                    top_n,
                                    flow_xz,
                                    tex,
                                );
                                if !def.translucent_pass {
                                    // Reversed-winding underside quad (culled from above, visible when submerged).
                                    push_quad_const_uv(
                                        out_v,
                                        out_i,
                                        [x0, y0 + h00, z0],
                                        [x1, y0 + h10, z0],
                                        [x1, y0 + h11, z1],
                                        [x0, y0 + h01, z1],
                                        [-top_n[0], -top_n[1], -top_n[2]],
                                        flow_xz,
                                        tex,
                                    );
                                }
                            }
                        }

                        if show_bot {
                            if block == engine_core::BLOCK_WATER {
                                flat_water_bot_mask[lz * CHUNK_SIZE_X + lx] = tex;
                                any_flat_bot = true;
                            } else {
                                push_quad_const_uv(
                                    out_v,
                                    out_i,
                                    [x0, y0, z0],
                                    [x1, y0, z0],
                                    [x1, y0, z1],
                                    [x0, y0, z1],
                                    [0.0, -1.0, 0.0],
                                    def.idle_flow_uv,
                                    tex,
                                );
                            }
                        }

                        let side_flow_uv = |adj: Option<u16>| -> [f32; 2] {
                            if matches!(adj, Some(b) if is_block_collidable(b)) {
                                [0.0, 0.0]
                            } else {
                                [0.0, def.cascade_uv_y]
                            }
                        };

                        if show_px {
                            push_quad_const_uv(
                                out_v,
                                out_i,
                                [x1, y0, z1],
                                [x1, y0, z0],
                                [x1, y0 + h10, z0],
                                [x1, y0 + h11, z1],
                                [1.0, 0.0, 0.0],
                                side_flow_uv(adj_px),
                                tex,
                            );
                        }
                        if show_nx {
                            push_quad_const_uv(
                                out_v,
                                out_i,
                                [x0, y0, z0],
                                [x0, y0, z1],
                                [x0, y0 + h01, z1],
                                [x0, y0 + h00, z0],
                                [-1.0, 0.0, 0.0],
                                side_flow_uv(adj_nx),
                                tex,
                            );
                        }
                        if show_pz {
                            push_quad_const_uv(
                                out_v,
                                out_i,
                                [x0, y0, z1],
                                [x1, y0, z1],
                                [x1, y0 + h11, z1],
                                [x0, y0 + h01, z1],
                                [0.0, 0.0, 1.0],
                                side_flow_uv(adj_pz),
                                tex,
                            );
                        }
                        if show_nz {
                            push_quad_const_uv(
                                out_v,
                                out_i,
                                [x1, y0, z0],
                                [x0, y0, z0],
                                [x0, y0 + h00, z0],
                                [x1, y0 + h10, z0],
                                [0.0, 0.0, -1.0],
                                side_flow_uv(adj_nz),
                                tex,
                            );
                        }
                    }
                }
                if any_flat_top {
                    let wdef = engine_core::WorldFluidKind::Water.def();
                    let top_y = y0 + wdef.source_height;
                    greedy_rectangles_capped(
                        CHUNK_SIZE_X,
                        CHUNK_SIZE_Z,
                        4,
                        4,
                        &mut flat_water_top_mask,
                        |u, v, w, h, tex| {
                            let gx0 = ox + u as f32;
                            let gx1 = gx0 + w as f32;
                            let gz0 = oz + v as f32;
                            let gz1 = gz0 + h as f32;
                            push_quad_const_uv(
                                &mut water_vertices,
                                &mut water_indices,
                                [gx0, top_y, gz1],
                                [gx1, top_y, gz1],
                                [gx1, top_y, gz0],
                                [gx0, top_y, gz0],
                                [0.0, 1.0, 0.0],
                                wdef.idle_flow_uv,
                                tex,
                            );
                        },
                    );
                }
                if any_flat_bot {
                    let wdef = engine_core::WorldFluidKind::Water.def();
                    greedy_rectangles_capped(
                        CHUNK_SIZE_X,
                        CHUNK_SIZE_Z,
                        4,
                        4,
                        &mut flat_water_bot_mask,
                        |u, v, w, h, tex| {
                            let gx0 = ox + u as f32;
                            let gx1 = gx0 + w as f32;
                            let gz0 = oz + v as f32;
                            let gz1 = gz0 + h as f32;
                            push_quad_const_uv(
                                &mut water_vertices,
                                &mut water_indices,
                                [gx0, y0, gz0],
                                [gx1, y0, gz0],
                                [gx1, y0, gz1],
                                [gx0, y0, gz1],
                                [0.0, -1.0, 0.0],
                                wdef.idle_flow_uv,
                                tex,
                            );
                        },
                    );
                }
            }
        }
    }

    // Strip internal SMOOTH_MASK_BIT and tag every chunk vertex with CHUNK_VERTEX_BIT for shader LOD cross-fading.
    for v in &mut vertices {
        debug_assert_eq!(
            v.tex_layer & SMOOTH_MASK_BIT,
            0,
            "chunk vertex leaked internal SMOOTH_MASK_BIT (would trigger shader LOD discard)"
        );
        v.tex_layer = (v.tex_layer & !SMOOTH_MASK_BIT) | CHUNK_VERTEX_BIT;
    }
    for v in &mut water_vertices {
        debug_assert_eq!(v.tex_layer & SMOOTH_MASK_BIT, 0);
        v.tex_layer = (v.tex_layer & !SMOOTH_MASK_BIT) | CHUNK_VERTEX_BIT;
    }

    (
        coord,
        ChunkMesh {
            coord: Some(coord),
            vertices,
            indices,
            water_vertices,
            water_indices,
        },
    )
}

/// Sentinel [`ChunkCoord`] (`(i32::MAX, i32::MAX)`) used to identify the dynamic-entities and
/// first-person viewmodel [`ChunkMesh`] in the renderer's chunk map.
#[allow(dead_code)]
pub const ENTITIES_MESH_COORD: ChunkCoord = ChunkCoord {
    cx: i32::MAX,
    cz: i32::MAX,
};

/// Emits either a single greedy-merged quad (when lighting/AO is uniform across the entire
/// `w x h` rectangle and `SMOOTH_MASK_BIT` is clear) or subdivides into per-voxel 1x1 quads
/// with 4-corner smooth light/AO interpolation.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_greedy_or_smooth_quad(
    light_field: &ChunkLightField,
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    ox: f32,
    oz: f32,
    lx0: usize,
    ly0: usize,
    lz0: usize,
    w: usize,
    h: usize,
    dx: isize,
    dy: isize,
    dz: isize,
    tex: u32,
) {
    let has_smooth_edge = (tex & SMOOTH_MASK_BIT) != 0;
    let tex = tex & !SMOOTH_MASK_BIT;
    let sky = ((tex >> SKY_LIGHT_SHIFT) & LIGHT_NIBBLE_MASK) as u8;
    let blk = ((tex >> BLOCK_LIGHT_SHIFT) & LIGHT_NIBBLE_MASK) as u8;
    let ao = ((tex >> AO_DEPTH_SHIFT) & LIGHT_NIBBLE_MASK) as u8;
    let needs_smooth = has_smooth_edge || blk > 0 || (sky > 0 && sky < 15) || ao < 15;

    if !needs_smooth {
        let wf = w as f32;
        let hf = h as f32;
        if dy > 0 {
            let x0 = ox + lx0 as f32;
            let x1 = x0 + wf;
            let z0 = oz + lz0 as f32;
            let z1 = z0 + hf;
            let y = (ly0 + 1) as f32;
            push_quad_uv(
                vertices,
                indices,
                [x0, y, z1],
                [x1, y, z1],
                [x1, y, z0],
                [x0, y, z0],
                [0.0, 1.0, 0.0],
                [wf, hf],
                tex,
            );
        } else if dy < 0 {
            let x0 = ox + lx0 as f32;
            let x1 = x0 + wf;
            let z0 = oz + lz0 as f32;
            let z1 = z0 + hf;
            let y = ly0 as f32;
            push_quad_uv(
                vertices,
                indices,
                [x0, y, z0],
                [x1, y, z0],
                [x1, y, z1],
                [x0, y, z1],
                [0.0, -1.0, 0.0],
                [wf, hf],
                tex,
            );
        } else if dx > 0 {
            let x = ox + (lx0 + 1) as f32;
            let z0 = oz + lz0 as f32;
            let z1 = z0 + wf;
            let y0 = ly0 as f32;
            let y1 = y0 + hf;
            push_quad_uv(
                vertices,
                indices,
                [x, y0, z1],
                [x, y0, z0],
                [x, y1, z0],
                [x, y1, z1],
                [1.0, 0.0, 0.0],
                [wf, hf],
                tex,
            );
        } else if dx < 0 {
            let x = ox + lx0 as f32;
            let z0 = oz + lz0 as f32;
            let z1 = z0 + wf;
            let y0 = ly0 as f32;
            let y1 = y0 + hf;
            push_quad_uv(
                vertices,
                indices,
                [x, y0, z0],
                [x, y0, z1],
                [x, y1, z1],
                [x, y1, z0],
                [-1.0, 0.0, 0.0],
                [wf, hf],
                tex,
            );
        } else if dz > 0 {
            let z = oz + (lz0 + 1) as f32;
            let x0 = ox + lx0 as f32;
            let x1 = x0 + wf;
            let y0 = ly0 as f32;
            let y1 = y0 + hf;
            push_quad_uv(
                vertices,
                indices,
                [x0, y0, z],
                [x1, y0, z],
                [x1, y1, z],
                [x0, y1, z],
                [0.0, 0.0, 1.0],
                [wf, hf],
                tex,
            );
        } else {
            let z = oz + lz0 as f32;
            let x0 = ox + lx0 as f32;
            let x1 = x0 + wf;
            let y0 = ly0 as f32;
            let y1 = y0 + hf;
            push_quad_uv(
                vertices,
                indices,
                [x1, y0, z],
                [x0, y0, z],
                [x0, y1, z],
                [x1, y1, z],
                [0.0, 0.0, -1.0],
                [wf, hf],
                tex,
            );
        }
        return;
    }

    let real_block_id = light_field
        .window_for_y(ly0 as isize)
        .map(|src_w| {
            let gy = ly0.saturating_sub(src_w.y_lo);
            src_w.blocks[src_w.idx(lx0 + 1, gy, lz0 + 1)]
        })
        .unwrap_or((tex & 0xFFFF) as u16);
    let self_em = block_light_emission(real_block_id);
    let sheltered = (tex & SHELTERED_TEX_LAYER_BIT) != 0;
    let plane_ny = ly0 as isize + dy;
    let plane_w = light_field
        .window_for_y(plane_ny)
        .or_else(|| light_field.window_for_y(ly0 as isize));

    let sample_sym_grid_corner =
        |nx: isize, ny: isize, nz: isize, us: [isize; 3], vs: [isize; 3]| -> u32 {
            let Some(pw) = plane_w else {
                return tex;
            };
            let p00 = (nx, ny, nz);
            let p10 = (nx + us[0], ny + us[1], nz + us[2]);
            let p01 = (nx + vs[0], ny + vs[1], nz + vs[2]);
            let p11 = (nx + us[0] + vs[0], ny + us[1] + vs[1], nz + us[2] + vs[2]);
            if pw.is_opaque_at(p00.0, p00.1, p00.2)
                || pw.is_opaque_at(p10.0, p10.1, p10.2)
                || pw.is_opaque_at(p01.0, p01.1, p01.2)
                || pw.is_opaque_at(p11.0, p11.1, p11.2)
            {
                return 0; // sentinel: asymmetric opaque corner -> exact per-quad fallback
            }
            let (s0, b0, _) = pw.sample_cell(p00.0, p00.1, p00.2);
            let (s1, b1, _) = pw.sample_cell(p10.0, p10.1, p10.2);
            let (s2, b2, _) = pw.sample_cell(p01.0, p01.1, p01.2);
            let (s3, b3, _) = pw.sample_cell(p11.0, p11.1, p11.2);
            let sky_avg = ((s0 as u16) + (s1 as u16) + (s2 as u16) + (s3 as u16)) / 4;
            let blk_avg = ((b0.max(self_em) as u16)
                + (b1.max(self_em) as u16)
                + (b2.max(self_em) as u16)
                + (b3.max(self_em) as u16))
                / 4;
            (tex & 0xFFFF)
                | pack_light_bits(sky_avg as u8, blk_avg as u8, 15)
                | if sheltered {
                    SHELTERED_TEX_LAYER_BIT
                } else {
                    0
                }
        };

    let mut tile_v0 = 0usize;
    while tile_v0 < h {
        let th = (h - tile_v0).min(16);
        let mut tile_u0 = 0usize;
        while tile_u0 < w {
            let tw = (w - tile_u0).min(16);
            // Precompute symmetric corner lights on the (tw+1)x(th+1) grid; 0 = fallback to exact sample_corner_light.
            let mut corner_grid = [0u32; 17 * 17];
            let (base_u_step, base_v_step) = if dy != 0 {
                ([-1_isize, 0, 0], [0, 0, -1_isize])
            } else if dx != 0 {
                ([0, 0, -1], [0, -1, 0])
            } else {
                ([-1, 0, 0], [0, -1, 0])
            };
            if tw > 1 || th > 1 {
                for gv in 0..=th {
                    for gu in 0..=tw {
                        let (cx, cy, cz) = if dy != 0 {
                            (lx0 + tile_u0 + gu, ly0, lz0 + tile_v0 + gv)
                        } else if dx != 0 {
                            (lx0, ly0 + tile_v0 + gv, lz0 + tile_u0 + gu)
                        } else {
                            (lx0 + tile_u0 + gu, ly0 + tile_v0 + gv, lz0)
                        };
                        let val = sample_sym_grid_corner(
                            cx as isize + dx,
                            cy as isize + dy,
                            cz as isize + dz,
                            base_u_step,
                            base_v_step,
                        );
                        corner_grid[gv * 17 + gu] = val;
                    }
                }
            }
            let get_corner = |gu: usize,
                              gv: usize,
                              cx: usize,
                              cy: usize,
                              cz: usize,
                              us: [isize; 3],
                              vs: [isize; 3]|
             -> u32 {
                let cached = corner_grid[gv * 17 + gu];
                if cached != 0 {
                    cached
                } else {
                    light_field.sample_corner_light(tex, cx, cy, cz, dx, dy, dz, us, vs)
                }
            };

            for lv in 0..th {
                let dv = tile_v0 + lv;
                for lu in 0..tw {
                    let du = tile_u0 + lu;
                    if dy > 0 {
                        let cx = lx0 + du;
                        let cy = ly0;
                        let cz = lz0 + dv;
                        let x0 = ox + cx as f32;
                        let x1 = x0 + 1.0;
                        let z0 = oz + cz as f32;
                        let z1 = z0 + 1.0;
                        let y = (cy + 1) as f32;
                        let t0 = get_corner(lu, lv + 1, cx, cy, cz, [-1, 0, 0], [0, 0, 1]);
                        let t1 = get_corner(lu + 1, lv + 1, cx, cy, cz, [1, 0, 0], [0, 0, 1]);
                        let t2 = get_corner(lu + 1, lv, cx, cy, cz, [1, 0, 0], [0, 0, -1]);
                        let t3 = get_corner(lu, lv, cx, cy, cz, [-1, 0, 0], [0, 0, -1]);
                        push_quad_uv_corner_tex(
                            vertices,
                            indices,
                            [x0, y, z1],
                            [x1, y, z1],
                            [x1, y, z0],
                            [x0, y, z0],
                            [0.0, 1.0, 0.0],
                            [1.0, 1.0],
                            [t0, t1, t2, t3],
                        );
                    } else if dy < 0 {
                        let cx = lx0 + du;
                        let cy = ly0;
                        let cz = lz0 + dv;
                        let x0 = ox + cx as f32;
                        let x1 = x0 + 1.0;
                        let z0 = oz + cz as f32;
                        let z1 = z0 + 1.0;
                        let y = cy as f32;
                        let t0 = get_corner(lu, lv, cx, cy, cz, [-1, 0, 0], [0, 0, -1]);
                        let t1 = get_corner(lu + 1, lv, cx, cy, cz, [1, 0, 0], [0, 0, -1]);
                        let t2 = get_corner(lu + 1, lv + 1, cx, cy, cz, [1, 0, 0], [0, 0, 1]);
                        let t3 = get_corner(lu, lv + 1, cx, cy, cz, [-1, 0, 0], [0, 0, 1]);
                        push_quad_uv_corner_tex(
                            vertices,
                            indices,
                            [x0, y, z0],
                            [x1, y, z0],
                            [x1, y, z1],
                            [x0, y, z1],
                            [0.0, -1.0, 0.0],
                            [1.0, 1.0],
                            [t0, t1, t2, t3],
                        );
                    } else if dx > 0 {
                        let cx = lx0;
                        let cy = ly0 + dv;
                        let cz = lz0 + du;
                        let x = ox + (cx + 1) as f32;
                        let z0 = oz + cz as f32;
                        let z1 = z0 + 1.0;
                        let y0 = cy as f32;
                        let y1 = y0 + 1.0;
                        let t0 = get_corner(lu + 1, lv, cx, cy, cz, [0, 0, 1], [0, -1, 0]);
                        let t1 = get_corner(lu, lv, cx, cy, cz, [0, 0, -1], [0, -1, 0]);
                        let t2 = get_corner(lu, lv + 1, cx, cy, cz, [0, 0, -1], [0, 1, 0]);
                        let t3 = get_corner(lu + 1, lv + 1, cx, cy, cz, [0, 0, 1], [0, 1, 0]);
                        push_quad_uv_corner_tex(
                            vertices,
                            indices,
                            [x, y0, z1],
                            [x, y0, z0],
                            [x, y1, z0],
                            [x, y1, z1],
                            [1.0, 0.0, 0.0],
                            [1.0, 1.0],
                            [t0, t1, t2, t3],
                        );
                    } else if dx < 0 {
                        let cx = lx0;
                        let cy = ly0 + dv;
                        let cz = lz0 + du;
                        let x = ox + cx as f32;
                        let z0 = oz + cz as f32;
                        let z1 = z0 + 1.0;
                        let y0 = cy as f32;
                        let y1 = y0 + 1.0;
                        let t0 = get_corner(lu, lv, cx, cy, cz, [0, 0, -1], [0, -1, 0]);
                        let t1 = get_corner(lu + 1, lv, cx, cy, cz, [0, 0, 1], [0, -1, 0]);
                        let t2 = get_corner(lu + 1, lv + 1, cx, cy, cz, [0, 0, 1], [0, 1, 0]);
                        let t3 = get_corner(lu, lv + 1, cx, cy, cz, [0, 0, -1], [0, 1, 0]);
                        push_quad_uv_corner_tex(
                            vertices,
                            indices,
                            [x, y0, z0],
                            [x, y0, z1],
                            [x, y1, z1],
                            [x, y1, z0],
                            [-1.0, 0.0, 0.0],
                            [1.0, 1.0],
                            [t0, t1, t2, t3],
                        );
                    } else if dz > 0 {
                        let cx = lx0 + du;
                        let cy = ly0 + dv;
                        let cz = lz0;
                        let z = oz + (cz + 1) as f32;
                        let x0 = ox + cx as f32;
                        let x1 = x0 + 1.0;
                        let y0 = cy as f32;
                        let y1 = y0 + 1.0;
                        let t0 = get_corner(lu, lv, cx, cy, cz, [-1, 0, 0], [0, -1, 0]);
                        let t1 = get_corner(lu + 1, lv, cx, cy, cz, [1, 0, 0], [0, -1, 0]);
                        let t2 = get_corner(lu + 1, lv + 1, cx, cy, cz, [1, 0, 0], [0, 1, 0]);
                        let t3 = get_corner(lu, lv + 1, cx, cy, cz, [-1, 0, 0], [0, 1, 0]);
                        push_quad_uv_corner_tex(
                            vertices,
                            indices,
                            [x0, y0, z],
                            [x1, y0, z],
                            [x1, y1, z],
                            [x0, y1, z],
                            [0.0, 0.0, 1.0],
                            [1.0, 1.0],
                            [t0, t1, t2, t3],
                        );
                    } else {
                        let cx = lx0 + du;
                        let cy = ly0 + dv;
                        let cz = lz0;
                        let z = oz + cz as f32;
                        let x0 = ox + cx as f32;
                        let x1 = x0 + 1.0;
                        let y0 = cy as f32;
                        let y1 = y0 + 1.0;
                        let t0 = get_corner(lu + 1, lv, cx, cy, cz, [1, 0, 0], [0, -1, 0]);
                        let t1 = get_corner(lu, lv, cx, cy, cz, [-1, 0, 0], [0, -1, 0]);
                        let t2 = get_corner(lu, lv + 1, cx, cy, cz, [-1, 0, 0], [0, 1, 0]);
                        let t3 = get_corner(lu + 1, lv + 1, cx, cy, cz, [1, 0, 0], [0, 1, 0]);
                        push_quad_uv_corner_tex(
                            vertices,
                            indices,
                            [x1, y0, z],
                            [x0, y0, z],
                            [x0, y1, z],
                            [x1, y1, z],
                            [0.0, 0.0, -1.0],
                            [1.0, 1.0],
                            [t0, t1, t2, t3],
                        );
                    }
                }
            }
            tile_u0 += 16;
        }
        tile_v0 += 16;
    }
}

/// Emits coordinate-hashed, rotation-varied single-block and connected multi-block
/// stalactite/stalagmite speleothem geometry with non-overlapping edge-to-edge joints.
#[allow(clippy::too_many_arguments)]
fn push_stalactite_mesh(
    vertices: &mut Vec<BlockVertex>,
    indices: &mut Vec<u32>,
    bx: f32,
    by: f32,
    bz: f32,
    wx: i32,
    wy: i32,
    wz: i32,
    above_b: u16,
    below_b: u16,
    spire_tex: u32,
) {
    let mix_u64 = |mut x: u64| -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    let col_h = mix_u64(
        (wx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (wz as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ 0x57A1_AC71,
    );
    let cell_h = mix_u64(col_h ^ (wy as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    let col_rot = (col_h & 3) as u8;
    let col_style = ((col_h >> 2) % 3) as u8;
    let single_variant = (cell_h % 7) as u8;
    let single_rot = ((cell_h >> 4) & 3) as u8;

    let above_spire = above_b == BLOCK_STALACTITE;
    let below_spire = below_b == BLOCK_STALACTITE;
    let above_solid = is_block_collidable(above_b);
    let below_solid = is_block_collidable(below_b);

    let hanging = above_solid || above_spire || (!below_solid && !below_spire);
    let v0 = vertices.len();

    let push_spire_box = |verts: &mut Vec<BlockVertex>,
                          idxs: &mut Vec<u32>,
                          x0: f32,
                          x1: f32,
                          z0: f32,
                          z1: f32,
                          h0: f32,
                          h1: f32| {
        let (y0, y1) = if hanging {
            (by + (1.0 - h1), by + (1.0 - h0))
        } else {
            (by + h0, by + h1)
        };
        push_box(
            verts,
            idxs,
            [bx + x0, y0, bz + z0],
            [bx + x1, y1, bz + z1],
            spire_tex,
        );
    };

    let rot = if (above_spire && below_spire)
        || (above_solid && below_solid)
        || (!above_spire && below_spire && above_solid)
        || (above_spire && !below_spire && below_solid)
        || (above_spire && !below_spire && !below_solid)
        || (!above_spire && below_spire && !above_solid)
    {
        col_rot
    } else {
        single_rot
    };

    if (above_spire && below_spire) || (above_solid && below_solid) {
        // Joined mid-shaft or floor-to-ceiling speleothem column
        match col_style {
            0 => {
                // Hourglass speleothem with pinched waist and side drip fin
                push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.00, 0.24);
                push_spire_box(vertices, indices, 0.35, 0.65, 0.35, 0.65, 0.24, 0.76);
                push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.76, 1.00);
                push_spire_box(vertices, indices, 0.24, 0.35, 0.42, 0.58, 0.32, 0.68);
            }
            1 => {
                // Heavy ribbed column with wider buttress collars and offset side bead
                push_spire_box(vertices, indices, 0.24, 0.76, 0.24, 0.76, 0.00, 0.36);
                push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.36, 0.66);
                push_spire_box(vertices, indices, 0.24, 0.76, 0.24, 0.76, 0.66, 1.00);
                push_spire_box(vertices, indices, 0.72, 0.82, 0.36, 0.64, 0.36, 0.66);
            }
            _ => {
                // Twin fused slender columns with a mineral bridge
                push_spire_box(vertices, indices, 0.22, 0.52, 0.24, 0.54, 0.00, 1.00);
                push_spire_box(vertices, indices, 0.58, 0.80, 0.46, 0.68, 0.00, 1.00);
                push_spire_box(vertices, indices, 0.52, 0.58, 0.46, 0.54, 0.42, 0.58);
            }
        }
    } else if (!above_spire && below_spire && above_solid)
        || (above_spire && !below_spire && below_solid)
    {
        // Multi-block base anchored to ceiling/floor rock
        push_spire_box(vertices, indices, 0.16, 0.84, 0.16, 0.84, 0.00, 0.30);
        push_spire_box(vertices, indices, 0.24, 0.76, 0.24, 0.76, 0.30, 0.62);
        push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.62, 1.00);
        match col_style {
            0 => push_spire_box(vertices, indices, 0.06, 0.16, 0.38, 0.62, 0.00, 0.26),
            1 => push_spire_box(vertices, indices, 0.84, 0.94, 0.34, 0.58, 0.00, 0.28),
            _ => push_spire_box(vertices, indices, 0.38, 0.62, 0.06, 0.16, 0.00, 0.24),
        }
    } else if (above_spire && !below_spire && !below_solid)
        || (!above_spire && below_spire && !above_solid)
    {
        // Multi-block free tip joining cleanly to the shaft collar (0.28..0.72) at h = 0.00
        match col_style {
            0 => {
                // Long tapered needle tip
                push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.00, 0.34);
                push_spire_box(vertices, indices, 0.37, 0.63, 0.37, 0.63, 0.34, 0.68);
                push_spire_box(vertices, indices, 0.45, 0.55, 0.45, 0.55, 0.68, 0.94);
            }
            1 => {
                // Curved / off-center fang tip
                push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.00, 0.32);
                push_spire_box(vertices, indices, 0.34, 0.64, 0.32, 0.62, 0.32, 0.66);
                push_spire_box(vertices, indices, 0.42, 0.56, 0.38, 0.52, 0.66, 0.90);
            }
            _ => {
                // Forked twin drip-tip
                push_spire_box(vertices, indices, 0.28, 0.72, 0.28, 0.72, 0.00, 0.36);
                push_spire_box(vertices, indices, 0.30, 0.46, 0.34, 0.50, 0.36, 0.86);
                push_spire_box(vertices, indices, 0.52, 0.66, 0.46, 0.60, 0.36, 0.66);
            }
        }
    } else {
        // Standalone single-block formations: 7 distinct silhouettes x 4 rotations
        match single_variant {
            0 => {
                // Slender Needle
                push_spire_box(vertices, indices, 0.32, 0.68, 0.32, 0.68, 0.00, 0.28);
                push_spire_box(vertices, indices, 0.39, 0.61, 0.39, 0.61, 0.28, 0.64);
                push_spire_box(vertices, indices, 0.45, 0.55, 0.45, 0.55, 0.64, 0.96);
            }
            1 => {
                // Broad Terraced Calcite Cone
                push_spire_box(vertices, indices, 0.16, 0.84, 0.16, 0.84, 0.00, 0.26);
                push_spire_box(vertices, indices, 0.26, 0.74, 0.26, 0.74, 0.26, 0.54);
                push_spire_box(vertices, indices, 0.36, 0.64, 0.36, 0.64, 0.54, 0.78);
                push_spire_box(vertices, indices, 0.43, 0.57, 0.43, 0.57, 0.78, 0.92);
            }
            2 => {
                // Leaning Curved Fang
                push_spire_box(vertices, indices, 0.18, 0.64, 0.24, 0.70, 0.00, 0.32);
                push_spire_box(vertices, indices, 0.28, 0.66, 0.30, 0.68, 0.32, 0.66);
                push_spire_box(vertices, indices, 0.42, 0.62, 0.38, 0.58, 0.66, 0.94);
            }
            3 => {
                // Twin Asymmetric Cluster (>= 0.04 X/Z clearance)
                push_spire_box(vertices, indices, 0.14, 0.52, 0.18, 0.56, 0.00, 0.36);
                push_spire_box(vertices, indices, 0.20, 0.46, 0.24, 0.50, 0.36, 0.68);
                push_spire_box(vertices, indices, 0.27, 0.39, 0.31, 0.43, 0.68, 0.94);
                push_spire_box(vertices, indices, 0.56, 0.88, 0.48, 0.80, 0.00, 0.32);
                push_spire_box(vertices, indices, 0.64, 0.80, 0.56, 0.72, 0.32, 0.58);
            }
            4 => {
                // Triple Low Nub Cluster (>= 0.06 clearance)
                push_spire_box(vertices, indices, 0.14, 0.42, 0.16, 0.44, 0.00, 0.30);
                push_spire_box(vertices, indices, 0.20, 0.36, 0.22, 0.38, 0.30, 0.54);
                push_spire_box(vertices, indices, 0.54, 0.84, 0.18, 0.48, 0.00, 0.24);
                push_spire_box(vertices, indices, 0.62, 0.76, 0.26, 0.40, 0.24, 0.42);
                push_spire_box(vertices, indices, 0.32, 0.66, 0.54, 0.88, 0.00, 0.36);
                push_spire_box(vertices, indices, 0.40, 0.58, 0.62, 0.80, 0.36, 0.70);
            }
            5 => {
                // Bulbous Drip-Club
                push_spire_box(vertices, indices, 0.26, 0.74, 0.26, 0.74, 0.00, 0.24);
                push_spire_box(vertices, indices, 0.38, 0.62, 0.38, 0.62, 0.24, 0.50);
                push_spire_box(vertices, indices, 0.30, 0.70, 0.30, 0.70, 0.50, 0.74);
                push_spire_box(vertices, indices, 0.44, 0.56, 0.44, 0.56, 0.74, 0.92);
            }
            _ => {
                // Scalloped Limestone Drapery Fin
                push_spire_box(vertices, indices, 0.14, 0.86, 0.38, 0.62, 0.00, 0.34);
                push_spire_box(vertices, indices, 0.18, 0.46, 0.42, 0.58, 0.34, 0.68);
                push_spire_box(vertices, indices, 0.54, 0.82, 0.42, 0.58, 0.34, 0.58);
                push_spire_box(vertices, indices, 0.24, 0.38, 0.45, 0.55, 0.68, 0.90);
            }
        }
    }

    rotate_vertices_cardinal(&mut vertices[v0..], bx + 0.5, bz + 0.5, rot);
}

/// Emits multi-shape faceted Aether Crystal spires with vertical stacking and floor/ceiling orientation.
/// Translucent crystal prisms route into `c_verts`/`c_idxs`, while optional brass resonance rings
/// route into opaque `o_verts`/`o_idxs` (offset >= 0.02 from prism faces to prevent z-fighting).
#[allow(clippy::too_many_arguments)]
fn push_aether_crystal_spire_mesh(
    c_verts: &mut Vec<BlockVertex>,
    c_idxs: &mut Vec<u32>,
    o_verts: &mut Vec<BlockVertex>,
    o_idxs: &mut Vec<u32>,
    bx: f32,
    by: f32,
    bz: f32,
    wx: i32,
    wy: i32,
    wz: i32,
    above_b: u16,
    below_b: u16,
    spire_tex: u32,
    brass_tex: u32,
) {
    let mix_u64 = |mut z: u64| -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let col_h = mix_u64(
        (wx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (wz as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ 0xC215_7A15,
    );
    let cell_h = mix_u64(col_h ^ (wy as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    let above_spire = above_b == BLOCK_AETHER_CRYSTAL_SPIRE;
    let below_spire = below_b == BLOCK_AETHER_CRYSTAL_SPIRE;
    let above_solid = is_block_collidable(above_b);
    let below_solid = is_block_collidable(below_b);
    let hanging = above_spire || (above_solid && !below_solid && !below_spire);
    let rot = if above_spire || below_spire {
        (col_h & 3) as u8
    } else {
        ((cell_h >> 4) & 3) as u8
    };
    let cv0 = c_verts.len();
    let ov0 = o_verts.len();

    let push_c = |cv: &mut Vec<BlockVertex>,
                  ci: &mut Vec<u32>,
                  x0: f32,
                  x1: f32,
                  z0: f32,
                  z1: f32,
                  h0: f32,
                  h1: f32| {
        let (y0, y1) = if hanging {
            (by + (1.0 - h1), by + (1.0 - h0))
        } else {
            (by + h0, by + h1)
        };
        push_box(
            cv,
            ci,
            [bx + x0, y0, bz + z0],
            [bx + x1, y1, bz + z1],
            spire_tex,
        );
    };
    let push_o = |ov: &mut Vec<BlockVertex>,
                  oi: &mut Vec<u32>,
                  x0: f32,
                  x1: f32,
                  z0: f32,
                  z1: f32,
                  h0: f32,
                  h1: f32| {
        let (y0, y1) = if hanging {
            (by + (1.0 - h1), by + (1.0 - h0))
        } else {
            (by + h0, by + h1)
        };
        push_box(
            ov,
            oi,
            [bx + x0, y0, bz + z0],
            [bx + x1, y1, bz + z1],
            brass_tex,
        );
    };

    if (above_spire && below_spire) || (above_solid && below_solid) {
        // Stepped crystal mid-shaft connecting cleanly across adjacent spires
        push_c(c_verts, c_idxs, 0.30, 0.70, 0.30, 0.70, 0.00, 0.34);
        push_c(c_verts, c_idxs, 0.34, 0.66, 0.34, 0.66, 0.34, 0.68);
        push_c(c_verts, c_idxs, 0.30, 0.70, 0.30, 0.70, 0.68, 1.00);
        if (col_h >> 3) & 1 == 0 {
            push_o(o_verts, o_idxs, 0.28, 0.72, 0.28, 0.72, 0.44, 0.56);
        }
    } else if (!above_spire && below_spire && above_solid)
        || (above_spire && !below_spire && below_solid)
    {
        // Flared crystal root base anchored onto solid rock
        push_c(c_verts, c_idxs, 0.20, 0.80, 0.20, 0.80, 0.00, 0.32);
        push_c(c_verts, c_idxs, 0.26, 0.74, 0.26, 0.74, 0.32, 0.66);
        push_c(c_verts, c_idxs, 0.30, 0.70, 0.30, 0.70, 0.66, 1.00);
        push_c(c_verts, c_idxs, 0.08, 0.20, 0.36, 0.64, 0.00, 0.26);
    } else if (above_spire && !below_spire && !below_solid)
        || (!above_spire && below_spire && !above_solid)
    {
        // Razor-tapered stacked tip joining cleanly to 0.30..0.70 shaft collar
        push_c(c_verts, c_idxs, 0.30, 0.70, 0.30, 0.70, 0.00, 0.34);
        push_c(c_verts, c_idxs, 0.38, 0.62, 0.38, 0.62, 0.34, 0.68);
        push_c(c_verts, c_idxs, 0.45, 0.55, 0.45, 0.55, 0.68, 0.96);
    } else {
        // 6 distinct standalone silhouettes x 4 rotations
        match cell_h % 6 {
            0 => {
                // Tall Hexagonal Needle + Basal Mini-Shards
                push_c(c_verts, c_idxs, 0.34, 0.66, 0.34, 0.66, 0.00, 0.40);
                push_c(c_verts, c_idxs, 0.40, 0.60, 0.40, 0.60, 0.40, 0.74);
                push_c(c_verts, c_idxs, 0.45, 0.55, 0.45, 0.55, 0.74, 0.96);
                push_c(c_verts, c_idxs, 0.14, 0.30, 0.42, 0.58, 0.00, 0.28);
                push_c(c_verts, c_idxs, 0.70, 0.86, 0.38, 0.54, 0.00, 0.22);
            }
            1 => {
                // Twin Angled Prongs (>= 0.06 clearance)
                push_c(c_verts, c_idxs, 0.20, 0.48, 0.26, 0.54, 0.00, 0.44);
                push_c(c_verts, c_idxs, 0.26, 0.42, 0.32, 0.48, 0.44, 0.84);
                push_c(c_verts, c_idxs, 0.54, 0.80, 0.46, 0.72, 0.00, 0.34);
                push_c(c_verts, c_idxs, 0.60, 0.74, 0.52, 0.66, 0.34, 0.64);
            }
            2 => {
                // Triple Crown Fan
                push_c(c_verts, c_idxs, 0.36, 0.64, 0.36, 0.64, 0.00, 0.52);
                push_c(c_verts, c_idxs, 0.42, 0.58, 0.42, 0.58, 0.52, 0.92);
                push_c(c_verts, c_idxs, 0.12, 0.32, 0.40, 0.60, 0.00, 0.36);
                push_c(c_verts, c_idxs, 0.16, 0.28, 0.44, 0.56, 0.36, 0.62);
                push_c(c_verts, c_idxs, 0.68, 0.88, 0.40, 0.60, 0.00, 0.32);
                push_c(c_verts, c_idxs, 0.72, 0.84, 0.44, 0.56, 0.32, 0.56);
            }
            3 => {
                // Broad Faceted Obelisk Prism
                push_c(c_verts, c_idxs, 0.24, 0.76, 0.24, 0.76, 0.00, 0.26);
                push_c(c_verts, c_idxs, 0.30, 0.70, 0.30, 0.70, 0.26, 0.62);
                push_c(c_verts, c_idxs, 0.38, 0.62, 0.38, 0.62, 0.62, 0.86);
                push_c(c_verts, c_idxs, 0.44, 0.56, 0.44, 0.56, 0.86, 0.96);
            }
            4 => {
                // Cantilevered Diagonal Shard
                push_c(c_verts, c_idxs, 0.20, 0.52, 0.32, 0.64, 0.00, 0.32);
                push_c(c_verts, c_idxs, 0.32, 0.62, 0.36, 0.66, 0.32, 0.64);
                push_c(c_verts, c_idxs, 0.48, 0.74, 0.40, 0.64, 0.64, 0.92);
            }
            _ => {
                // Ringed Solarpunk Resonance Spike (brass collar offset >= 0.03 to avoid z-fighting)
                push_c(c_verts, c_idxs, 0.36, 0.64, 0.36, 0.64, 0.00, 0.62);
                push_c(c_verts, c_idxs, 0.42, 0.58, 0.42, 0.58, 0.62, 0.92);
                push_o(o_verts, o_idxs, 0.31, 0.69, 0.31, 0.69, 0.22, 0.30);
                push_o(o_verts, o_idxs, 0.33, 0.67, 0.33, 0.67, 0.48, 0.54);
            }
        }
    }

    rotate_vertices_cardinal(&mut c_verts[cv0..], bx + 0.5, bz + 0.5, rot);
    rotate_vertices_cardinal(&mut o_verts[ov0..], bx + 0.5, bz + 0.5, rot);
}

/// Emits multi-shape prismatic geode druse rosettes attached to floor, ceiling, or any cardinal wall.
#[allow(clippy::too_many_arguments)]
fn push_aether_crystal_cluster_mesh(
    c_verts: &mut Vec<BlockVertex>,
    c_idxs: &mut Vec<u32>,
    o_verts: &mut Vec<BlockVertex>,
    o_idxs: &mut Vec<u32>,
    bx: f32,
    by: f32,
    bz: f32,
    wx: i32,
    wy: i32,
    wz: i32,
    adj: [u16; 6], // -Y, +Y, -X, +X, -Z, +Z
    clus_tex: u32,
    matrix_tex: u32,
) {
    let mix_u64 = |mut z: u64| -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let h = mix_u64(
        (wx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (wy as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ (wz as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
            ^ 0xC105_7E21,
    );
    let variant = (h % 5) as u8;
    let rot = ((h >> 4) & 3) as u8;

    // Select attachment face: prefer floor (-Y), ceiling (+Y), then walls (-X, +X, -Z, +Z).
    let face = if is_block_collidable(adj[0]) {
        0u8
    } else if is_block_collidable(adj[1]) {
        1u8
    } else if is_block_collidable(adj[2]) {
        2u8
    } else if is_block_collidable(adj[3]) {
        3u8
    } else if is_block_collidable(adj[4]) {
        4u8
    } else if is_block_collidable(adj[5]) {
        5u8
    } else {
        0u8
    };

    let cv0 = c_verts.len();
    let ov0 = o_verts.len();
    let push_c = |cv: &mut Vec<BlockVertex>, ci: &mut Vec<u32>, min: [f32; 3], max: [f32; 3]| {
        push_box(
            cv,
            ci,
            [bx + min[0], by + min[1], bz + min[2]],
            [bx + max[0], by + max[1], bz + max[2]],
            clus_tex,
        );
    };
    match variant {
        0 => {
            // 5-Shard Starburst Rosette
            push_c(c_verts, c_idxs, [0.38, 0.00, 0.38], [0.62, 0.56, 0.62]);
            push_c(c_verts, c_idxs, [0.16, 0.00, 0.36], [0.34, 0.34, 0.54]);
            push_c(c_verts, c_idxs, [0.66, 0.00, 0.42], [0.84, 0.38, 0.60]);
            push_c(c_verts, c_idxs, [0.40, 0.00, 0.14], [0.58, 0.30, 0.34]);
            push_c(c_verts, c_idxs, [0.42, 0.00, 0.66], [0.60, 0.42, 0.86]);
        }
        1 => {
            // Asymmetric Geode Druse Mound (dark slate matrix bed + clustered shards)
            push_box(
                o_verts,
                o_idxs,
                [bx + 0.16, by, bz + 0.18],
                [bx + 0.84, by + 0.14, bz + 0.82],
                matrix_tex,
            );
            push_c(c_verts, c_idxs, [0.22, 0.14, 0.24], [0.44, 0.48, 0.46]);
            push_c(c_verts, c_idxs, [0.48, 0.14, 0.48], [0.76, 0.38, 0.74]);
            push_c(c_verts, c_idxs, [0.50, 0.14, 0.22], [0.72, 0.30, 0.42]);
            push_c(c_verts, c_idxs, [0.22, 0.14, 0.52], [0.42, 0.32, 0.76]);
        }
        2 => {
            // Crescent Fan Cluster (staggered Z bounds to avoid coplanar overlap)
            push_c(c_verts, c_idxs, [0.18, 0.00, 0.44], [0.34, 0.36, 0.60]);
            push_c(c_verts, c_idxs, [0.36, 0.00, 0.32], [0.54, 0.58, 0.50]);
            push_c(c_verts, c_idxs, [0.56, 0.00, 0.35], [0.72, 0.48, 0.52]);
            push_c(c_verts, c_idxs, [0.73, 0.00, 0.46], [0.87, 0.30, 0.62]);
        }
        3 => {
            // Twin V-Splay Bud
            push_c(c_verts, c_idxs, [0.28, 0.00, 0.38], [0.48, 0.32, 0.62]);
            push_c(c_verts, c_idxs, [0.16, 0.28, 0.40], [0.34, 0.62, 0.58]);
            push_c(c_verts, c_idxs, [0.52, 0.00, 0.38], [0.72, 0.28, 0.62]);
            push_c(c_verts, c_idxs, [0.66, 0.24, 0.42], [0.82, 0.54, 0.58]);
        }
        _ => {
            // Lantern-Crown Cluster
            push_c(c_verts, c_idxs, [0.34, 0.00, 0.34], [0.66, 0.24, 0.66]);
            push_c(c_verts, c_idxs, [0.26, 0.24, 0.26], [0.44, 0.52, 0.44]);
            push_c(c_verts, c_idxs, [0.56, 0.24, 0.26], [0.74, 0.46, 0.44]);
            push_c(c_verts, c_idxs, [0.26, 0.24, 0.56], [0.44, 0.48, 0.74]);
            push_c(c_verts, c_idxs, [0.56, 0.24, 0.56], [0.74, 0.58, 0.74]);
        }
    }

    rotate_vertices_cardinal(&mut c_verts[cv0..], bx + 0.5, bz + 0.5, rot);
    rotate_vertices_cardinal(&mut o_verts[ov0..], bx + 0.5, bz + 0.5, rot);

    let orient = |verts: &mut [BlockVertex]| {
        let cx = bx + 0.5;
        let cy = by + 0.5;
        let cz = bz + 0.5;
        for v in verts.iter_mut() {
            let x = v.pos[0] - cx;
            let y = v.pos[1] - cy;
            let z = v.pos[2] - cz;
            let nx = v.normal[0];
            let ny = v.normal[1];
            let nz = v.normal[2];
            match face {
                0 => {}
                1 => {
                    // Attach to +Y ceiling via 180-deg X rotation to preserve outward winding.
                    v.pos = [cx + x, cy - y, cz - z];
                    v.normal = [nx, -ny, -nz];
                }
                2 => {
                    // Attach to -X wall (local +Y maps to +X)
                    v.pos = [cx + y, cy - x, cz + z];
                    v.normal = [ny, -nx, nz];
                }
                3 => {
                    // Attach to +X wall (local +Y maps to -X)
                    v.pos = [cx - y, cy + x, cz + z];
                    v.normal = [-ny, nx, nz];
                }
                4 => {
                    // Attach to -Z wall (local +Y maps to +Z)
                    v.pos = [cx + x, cy - z, cz + y];
                    v.normal = [nx, -nz, ny];
                }
                _ => {
                    // Attach to +Z wall (local +Y maps to -Z)
                    v.pos = [cx + x, cy + z, cz - y];
                    v.normal = [nx, nz, -ny];
                }
            }
        }
    };
    if face != 0 {
        orient(&mut c_verts[cv0..]);
        orient(&mut o_verts[ov0..]);
    }
}
