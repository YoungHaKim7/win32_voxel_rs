//! World-fluid queue management, unstable-fluid scanning, and cellular stepping.

use super::*;

impl SimulationEngine {
    /// Returns `true` if any of the 6 cardinal neighbors of `(x, y, z)` belongs to `kind`.
    #[inline]
    pub fn has_adjacent_fluid_kind(&self, kind: WorldFluidKind, x: i32, y: i32, z: i32) -> bool {
        let def = kind.def();
        [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ]
        .iter()
        .any(|&(dx, dy, dz)| def.matches_block(self.get_block(x + dx, y + dy, z + dz)))
    }

    /// Enqueues `(x, y, z)` and its 6 cardinal neighbors for `kind` using its persistent O(1) set.
    #[inline]
    pub fn enqueue_fluid_neighbors_for(&mut self, kind: WorldFluidKind, x: i32, y: i32, z: i32) {
        let idx = kind.index();
        let queue = &mut self.fluid_queues[idx];
        let queued = &mut self.fluid_queue_sets[idx];
        if queue.is_empty() && !queued.is_empty() {
            queued.clear();
        }
        crate::water::enqueue_fluid_neighbors_with_set(queue, queued, x, y, z);
    }

    /// Enqueues affected fluid queues around `(x, y, z)` using pre-mutation adjacency flags.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_fluid_queues_from_flags(
        &mut self,
        x: i32,
        y: i32,
        z: i32,
        old_block: u16,
        new_block: u16,
        adj_water: bool,
        adj_lava: bool,
        adj_oil: bool,
    ) {
        if is_water_block(old_block) || is_water_block(new_block) || adj_water {
            self.enqueue_fluid_neighbors_for(WorldFluidKind::Water, x, y, z);
        }
        if is_lava_block(old_block) || is_lava_block(new_block) || adj_lava {
            self.enqueue_fluid_neighbors_for(WorldFluidKind::Lava, x, y, z);
        }
        if is_crude_oil_block(old_block) || is_crude_oil_block(new_block) || adj_oil {
            self.enqueue_fluid_neighbors_for(WorldFluidKind::CrudeOil, x, y, z);
        }
    }

    /// Returns a shared reference to the pending cellular simulation queue for `kind`.
    #[inline]
    pub fn fluid_queue(&self, kind: WorldFluidKind) -> &VecDeque<(i32, i32, i32)> {
        &self.fluid_queues[kind.index()]
    }

    /// Returns a mutable reference to the pending cellular simulation queue for `kind`.
    #[inline]
    pub fn fluid_queue_mut(&mut self, kind: WorldFluidKind) -> &mut VecDeque<(i32, i32, i32)> {
        &mut self.fluid_queues[kind.index()]
    }

    /// Returns `true` if any of the 6 cardinal neighbors of `(x, y, z)` is a molten lava block.
    #[inline]
    pub fn has_adjacent_lava(&self, x: i32, y: i32, z: i32) -> bool {
        self.has_adjacent_fluid_kind(WorldFluidKind::Lava, x, y, z)
    }

    /// Scans `(cx, cz)` and the facing 1-block borders of already-loaded cardinal neighbors
    /// to enqueue unstable fluid cells (floating over air, reactive contacts, or open-drop/flowing
    /// perimeter fluid facing `BLOCK_AIR` across a chunk seam) for all [`WorldFluidKind`]s.
    pub fn enqueue_unstable_fluids_in_chunk(&mut self, cx: i32, cz: i32) {
        let Some(chunk) = self.chunks.get(&(cx, cz)) else {
            return;
        };
        let mut hits: [Vec<(i32, i32, i32)>; FLUID_COUNT] = [Vec::new(), Vec::new(), Vec::new()];

        let base_wx = cx * (CHUNK_SIZE_X as i32);
        let base_wz = cz * (CHUNK_SIZE_Z as i32);
        let fluid_sections: Vec<i32> = chunk
            .iter_sections()
            .filter_map(|(sy, sec)| sec.contains_block_by(&is_fluid_block).then_some(sy))
            .collect();

        let n_px = self.chunks.get(&(cx + 1, cz));
        let n_nx = self.chunks.get(&(cx - 1, cz));
        let n_pz = self.chunks.get(&(cx, cz + 1));
        let n_nz = self.chunks.get(&(cx, cz - 1));

        #[inline(always)]
        fn sec_get_opt(sec: Option<&ChunkSection>, lx: usize, ry: usize, lz: usize) -> u16 {
            sec.map(|s| s.get(lx, ry, lz)).unwrap_or(BLOCK_AIR)
        }

        for sy in fluid_sections {
            let Some(sec) = chunk.section(sy) else {
                continue;
            };
            let sec_below = (sy > 0).then(|| chunk.section(sy - 1)).flatten();
            let sec_above = chunk.section(sy + 1);
            let is_uniform = matches!(sec, ChunkSection::Uniform(_));
            if is_uniform {
                let b = match sec {
                    ChunkSection::Uniform(b) => *b,
                    _ => continue,
                };
                let is_lava = fluid_of_block(b) == Some(WorldFluidKind::Lava);
                let same_ok = |opt: Option<&ChunkSection>| {
                    matches!(
                        opt,
                        Some(ChunkSection::Uniform(nb))
                            if *nb == b
                                || (is_block_collidable(*nb)
                                    && !is_fluid_block(*nb)
                                    && !(is_lava && *nb == BLOCK_ICE))
                    )
                };
                let all_enclosed = (sy == 0 || same_ok(sec_below))
                    && same_ok(sec_above)
                    && (n_px.is_none() || same_ok(n_px.and_then(|c| c.section(sy))))
                    && (n_nx.is_none() || same_ok(n_nx.and_then(|c| c.section(sy))))
                    && (n_pz.is_none() || same_ok(n_pz.and_then(|c| c.section(sy))))
                    && (n_nz.is_none() || same_ok(n_nz.and_then(|c| c.section(sy))));
                if all_enclosed {
                    continue;
                }
            }
            let n_px_sec = n_px.and_then(|c| c.section(sy));
            let n_nx_sec = n_nx.and_then(|c| c.section(sy));
            let n_pz_sec = n_pz.and_then(|c| c.section(sy));
            let n_nz_sec = n_nz.and_then(|c| c.section(sy));
            let n_px_below = n_px.and_then(|c| (sy > 0).then(|| c.section(sy - 1)).flatten());
            let n_nx_below = n_nx.and_then(|c| (sy > 0).then(|| c.section(sy - 1)).flatten());
            let n_pz_below = n_pz.and_then(|c| (sy > 0).then(|| c.section(sy - 1)).flatten());
            let n_nz_below = n_nz.and_then(|c| (sy > 0).then(|| c.section(sy - 1)).flatten());

            let y0 = (sy as usize) * SECTION_SIZE_Y;
            let dense_slice = match sec {
                ChunkSection::Dense(vec) => Some(vec.as_slice()),
                ChunkSection::Uniform(_) => None,
            };
            let uniform_b = match sec {
                ChunkSection::Uniform(b) => *b,
                ChunkSection::Dense(_) => BLOCK_AIR,
            };

            let xz_stride = CHUNK_SIZE_Z * CHUNK_SIZE_X;
            for ry in 0..SECTION_SIZE_Y {
                let wy = (y0 + ry) as i32;
                if wy <= 0 || wy >= CHUNK_SIZE_Y as i32 {
                    continue;
                }
                let ry_off = ry * xz_stride;
                for lz in 0..CHUNK_SIZE_Z {
                    let wz = base_wz + (lz as i32);
                    let lz_off = ry_off + lz * CHUNK_SIZE_X;
                    for lx in 0..CHUNK_SIZE_X {
                        if is_uniform
                            && ry > 0
                            && ry + 1 < SECTION_SIZE_Y
                            && lx > 0
                            && lx + 1 < CHUNK_SIZE_X
                            && lz > 0
                            && lz + 1 < CHUNK_SIZE_Z
                        {
                            continue;
                        }
                        let cell_idx = lz_off + lx;
                        let b = dense_slice.map_or(uniform_b, |s| s[cell_idx]);
                        let Some(fkind) = fluid_of_block(b) else {
                            continue;
                        };
                        let below = if wy <= 1 {
                            BLOCK_STORM_SLATE
                        } else if ry > 0 {
                            dense_slice.map_or(uniform_b, |s| s[cell_idx - xz_stride])
                        } else {
                            sec_get_opt(sec_below, lx, SECTION_SIZE_Y - 1, lz)
                        };
                        let mut unstable = wy > 1 && below == BLOCK_AIR;
                        if !unstable {
                            // Above
                            let above = if ry + 1 < SECTION_SIZE_Y {
                                dense_slice.map_or(uniform_b, |s| s[cell_idx + xz_stride])
                            } else {
                                sec_get_opt(sec_above, lx, 0, lz)
                            };
                            if fluid_is_reactive_neighbor(fkind, below)
                                || fluid_is_reactive_neighbor(fkind, above)
                            {
                                unstable = true;
                            }
                        }
                        if !unstable {
                            let is_source = is_source_fluid_block(b);
                            let allow_vertical_drop =
                                is_source && (b != BLOCK_RIVER_WATER || is_block_collidable(below));
                            let allow_seam_air = b != BLOCK_RIVER_WATER;
                            let check_side = |nb: u16, cross_seam: bool, nb_below: Option<u16>| {
                                if fluid_is_reactive_neighbor(fkind, nb) {
                                    return true;
                                }
                                if nb != BLOCK_AIR {
                                    return false;
                                }
                                if allow_vertical_drop && nb_below == Some(BLOCK_AIR) {
                                    return true;
                                }
                                cross_seam && allow_seam_air
                            };
                            let below_in_chunk = |nlx: usize, nlz: usize| {
                                if wy <= 1 {
                                    None
                                } else if ry > 0 {
                                    let nidx = (ry - 1) * xz_stride + nlz * CHUNK_SIZE_X + nlx;
                                    Some(dense_slice.map_or(uniform_b, |s| s[nidx]))
                                } else {
                                    Some(sec_get_opt(sec_below, nlx, SECTION_SIZE_Y - 1, nlz))
                                }
                            };
                            let below_in_neighbor =
                                |nchunk_opt: Option<&VoxelChunk>,
                                 nsec: Option<&ChunkSection>,
                                 nsec_b: Option<&ChunkSection>,
                                 nlx: usize,
                                 nlz: usize| {
                                    if wy <= 1 {
                                        None
                                    } else if ry > 0 {
                                        Some(sec_get_opt(nsec, nlx, ry - 1, nlz))
                                    } else {
                                        nchunk_opt.map(|_| {
                                            sec_get_opt(nsec_b, nlx, SECTION_SIZE_Y - 1, nlz)
                                        })
                                    }
                                };

                            // +X
                            if lx + 1 < CHUNK_SIZE_X {
                                let nb = dense_slice.map_or(uniform_b, |s| s[cell_idx + 1]);
                                let nb_below = (nb == BLOCK_AIR)
                                    .then(|| below_in_chunk(lx + 1, lz))
                                    .flatten();
                                if check_side(nb, false, nb_below) {
                                    unstable = true;
                                }
                            } else if n_px.is_some() {
                                let nb = sec_get_opt(n_px_sec, 0, ry, lz);
                                let nb_below = (nb == BLOCK_AIR)
                                    .then(|| below_in_neighbor(n_px, n_px_sec, n_px_below, 0, lz))
                                    .flatten();
                                if check_side(nb, true, nb_below) {
                                    unstable = true;
                                }
                            }
                            // -X
                            if !unstable {
                                if lx > 0 {
                                    let nb = dense_slice.map_or(uniform_b, |s| s[cell_idx - 1]);
                                    let nb_below = (nb == BLOCK_AIR)
                                        .then(|| below_in_chunk(lx - 1, lz))
                                        .flatten();
                                    if check_side(nb, false, nb_below) {
                                        unstable = true;
                                    }
                                } else if n_nx.is_some() {
                                    let nb = sec_get_opt(n_nx_sec, CHUNK_SIZE_X - 1, ry, lz);
                                    let nb_below = (nb == BLOCK_AIR)
                                        .then(|| {
                                            below_in_neighbor(
                                                n_nx,
                                                n_nx_sec,
                                                n_nx_below,
                                                CHUNK_SIZE_X - 1,
                                                lz,
                                            )
                                        })
                                        .flatten();
                                    if check_side(nb, true, nb_below) {
                                        unstable = true;
                                    }
                                }
                            }
                            // +Z
                            if !unstable {
                                if lz + 1 < CHUNK_SIZE_Z {
                                    let nb = dense_slice
                                        .map_or(uniform_b, |s| s[cell_idx + CHUNK_SIZE_X]);
                                    let nb_below = (nb == BLOCK_AIR)
                                        .then(|| below_in_chunk(lx, lz + 1))
                                        .flatten();
                                    if check_side(nb, false, nb_below) {
                                        unstable = true;
                                    }
                                } else if n_pz.is_some() {
                                    let nb = sec_get_opt(n_pz_sec, lx, ry, 0);
                                    let nb_below = (nb == BLOCK_AIR)
                                        .then(|| {
                                            below_in_neighbor(n_pz, n_pz_sec, n_pz_below, lx, 0)
                                        })
                                        .flatten();
                                    if check_side(nb, true, nb_below) {
                                        unstable = true;
                                    }
                                }
                            }
                            // -Z
                            if !unstable {
                                if lz > 0 {
                                    let nb = dense_slice
                                        .map_or(uniform_b, |s| s[cell_idx - CHUNK_SIZE_X]);
                                    let nb_below = (nb == BLOCK_AIR)
                                        .then(|| below_in_chunk(lx, lz - 1))
                                        .flatten();
                                    if check_side(nb, false, nb_below) {
                                        unstable = true;
                                    }
                                } else if n_nz.is_some() {
                                    let nb = sec_get_opt(n_nz_sec, lx, ry, CHUNK_SIZE_Z - 1);
                                    let nb_below = (nb == BLOCK_AIR)
                                        .then(|| {
                                            below_in_neighbor(
                                                n_nz,
                                                n_nz_sec,
                                                n_nz_below,
                                                lx,
                                                CHUNK_SIZE_Z - 1,
                                            )
                                        })
                                        .flatten();
                                    if check_side(nb, true, nb_below) {
                                        unstable = true;
                                    }
                                }
                            }
                        }
                        if unstable {
                            let wx = base_wx + (lx as i32);
                            hits[fkind.index()].push((wx, wy, wz));
                        }
                    }
                }
            }
        }

        // Check facing 1-block border strips of already-loaded cardinal neighbors.
        let border_specs: [(Option<&VoxelChunk>, i32, i32, usize, bool); 4] = [
            (n_px, cx + 1, cz, 0, true),
            (n_nx, cx - 1, cz, CHUNK_SIZE_X - 1, true),
            (n_pz, cx, cz + 1, 0, false),
            (n_nz, cx, cz - 1, CHUNK_SIZE_Z - 1, false),
        ];
        for (nchunk_opt, ncx, ncz, fixed_idx, is_x_border) in border_specs {
            let Some(nchunk) = nchunk_opt else {
                continue;
            };
            let nbase_wx = ncx * (CHUNK_SIZE_X as i32);
            let nbase_wz = ncz * (CHUNK_SIZE_Z as i32);
            let n_secs: Vec<i32> = nchunk
                .iter_sections()
                .filter_map(|(sy, sec)| sec.contains_block_by(&is_fluid_block).then_some(sy))
                .collect();
            for sy in n_secs {
                let Some(nsec) = nchunk.section(sy) else {
                    continue;
                };
                let our_sec = chunk.section(sy);
                let our_sec_below = (sy > 0).then(|| chunk.section(sy - 1)).flatten();
                let n_sec_below = (sy > 0).then(|| nchunk.section(sy - 1)).flatten();
                let y0 = (sy as usize) * SECTION_SIZE_Y;
                for ry in 0..SECTION_SIZE_Y {
                    let wy = (y0 + ry) as i32;
                    if wy <= 0 || wy >= CHUNK_SIZE_Y as i32 {
                        continue;
                    }
                    for var_idx in 0..16 {
                        let (nlx, nlz, our_lx, our_lz) = if is_x_border {
                            (
                                fixed_idx,
                                var_idx,
                                if fixed_idx == 0 { CHUNK_SIZE_X - 1 } else { 0 },
                                var_idx,
                            )
                        } else {
                            (
                                var_idx,
                                fixed_idx,
                                var_idx,
                                if fixed_idx == 0 { CHUNK_SIZE_Z - 1 } else { 0 },
                            )
                        };
                        let nb = nsec.get(nlx, ry, nlz);
                        let Some(fkind) = fluid_of_block(nb) else {
                            continue;
                        };
                        let our_b = sec_get_opt(our_sec, our_lx, ry, our_lz);
                        let reactive = fluid_is_reactive_neighbor(fkind, our_b);
                        let open_seam_air = if our_b == BLOCK_AIR {
                            if nb != BLOCK_RIVER_WATER {
                                true
                            } else if wy > 1 {
                                let n_below = if ry > 0 {
                                    nsec.get(nlx, ry - 1, nlz)
                                } else {
                                    sec_get_opt(n_sec_below, nlx, SECTION_SIZE_Y - 1, nlz)
                                };
                                let our_below = if ry > 0 {
                                    sec_get_opt(our_sec, our_lx, ry - 1, our_lz)
                                } else {
                                    sec_get_opt(our_sec_below, our_lx, SECTION_SIZE_Y - 1, our_lz)
                                };
                                is_block_collidable(n_below) && our_below == BLOCK_AIR
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if reactive || open_seam_air {
                            let wx = nbase_wx + (nlx as i32);
                            let wz = nbase_wz + (nlz as i32);
                            hits[fkind.index()].push((wx, wy, wz));
                        }
                    }
                }
            }
        }

        fn flush_hits(
            queue: &mut VecDeque<(i32, i32, i32)>,
            seen: &mut HashSet<(i32, i32, i32)>,
            hits: Vec<(i32, i32, i32)>,
        ) {
            if hits.is_empty() {
                return;
            }
            if queue.is_empty() && !seen.is_empty() {
                seen.clear();
            }
            for (wx, wy, wz) in hits {
                if queue.len() >= crate::water::MAX_FLUID_QUEUE_LEN {
                    return;
                }
                for pos in [
                    (wx, wy, wz),
                    (wx + 1, wy, wz),
                    (wx - 1, wy, wz),
                    (wx, wy, wz + 1),
                    (wx, wy, wz - 1),
                    (wx, wy + 1, wz),
                    (wx, wy - 1, wz),
                ] {
                    if queue.len() >= crate::water::MAX_FLUID_QUEUE_LEN {
                        return;
                    }
                    if pos.1 > 0 && pos.1 < CHUNK_SIZE_Y as i32 && seen.insert(pos) {
                        queue.push_back(pos);
                    }
                }
            }
        }
        for (idx, hit_list) in hits.into_iter().enumerate() {
            flush_hits(
                &mut self.fluid_queues[idx],
                &mut self.fluid_queue_sets[idx],
                hit_list,
            );
        }
    }

    /// Scans all currently loaded chunks and enqueues any unstable water, lava, or crude oil cells.
    pub fn enqueue_unstable_fluids_in_loaded_chunks(&mut self) {
        let coords: Vec<(i32, i32)> = self.chunks.keys().copied().collect();
        for (cx, cz) in coords {
            self.enqueue_unstable_fluids_in_chunk(cx, cz);
        }
    }

    /// Advances up to `max_updates` queued cellular updates for `kind`, routing cross-fluid
    /// notifications cleanly into the other fluid queues.
    pub fn step_fluid_simulation(&mut self, kind: WorldFluidKind, max_updates: usize) -> usize {
        let mut notify_hits: [Vec<(i32, i32, i32)>; FLUID_COUNT] =
            [Vec::new(), Vec::new(), Vec::new()];
        let mut notify = |target: WorldFluidKind, x: i32, y: i32, z: i32| {
            notify_hits[target.index()].push((x, y, z));
        };
        let q_idx = kind.index();
        let processed = crate::water::step_fluid_queue_with_scratch(
            kind,
            &mut self.chunks,
            &mut self.fluid_queues[q_idx],
            &mut self.fluid_queue_sets[q_idx],
            &mut self.water_dirty_chunks,
            Some((
                &mut self.dirty_block_updates,
                &mut self.dirty_block_updates_overflow,
            )),
            &mut notify,
            &mut self.fluid_visited_scratch,
            max_updates,
        );
        for (idx, coords) in notify_hits.into_iter().enumerate() {
            if coords.is_empty() {
                continue;
            }
            let target = WorldFluidKind::ALL[idx];
            for (x, y, z) in coords {
                self.enqueue_fluid_neighbors_for(target, x, y, z);
            }
        }
        processed
    }

    /// Advances up to `max_updates` queued cellular water updates and records dirty chunks/block deltas.
    pub fn step_water_simulation(&mut self, max_updates: usize) -> usize {
        self.step_fluid_simulation(WorldFluidKind::Water, max_updates)
    }

    /// Advances up to `max_updates` queued cellular molten lava updates and records dirty chunks/block deltas.
    pub fn step_lava_simulation(&mut self, max_updates: usize) -> usize {
        self.step_fluid_simulation(WorldFluidKind::Lava, max_updates)
    }

    /// Advances up to `max_updates` queued cellular crude oil updates and records dirty chunks/block deltas.
    pub fn step_oil_simulation(&mut self, max_updates: usize) -> usize {
        self.step_fluid_simulation(WorldFluidKind::CrudeOil, max_updates)
    }
}
