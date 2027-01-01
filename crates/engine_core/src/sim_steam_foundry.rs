//! Directional stations, multiblock boilers, fluid pipe network, crucible foundries,
//! casting stations, distillation stills, and Tinker's Assembly Bench methods.

use super::*;

impl SimulationEngine {
    /// Returns `true` for placeable crafting/processing stations that orient toward the player.
    #[inline]
    pub const fn is_directional_station_block(block_id: u16) -> bool {
        matches!(
            block_id,
            BLOCK_WORKBENCH | BLOCK_MILLSTONE | BLOCK_LOOM | BLOCK_MIXER_VAT | BLOCK_FURNACE
        )
    }

    /// Computes cardinal facing (`0 = +Z`, `1 = -X`, `2 = -Z`, `3 = +X`) pointing from `(bx, bz)` toward `player_pos`.
    #[inline]
    pub fn facing_toward_player(player_pos: [f32; 3], bx: i32, bz: i32) -> u8 {
        let dx = player_pos[0] - (bx as f32 + 0.5);
        let dz = player_pos[2] - (bz as f32 + 0.5);
        if dz.abs() >= dx.abs() {
            if dz >= 0.0 {
                0
            } else {
                2
            }
        } else if dx >= 0.0 {
            3
        } else {
            1
        }
    }

    /// Returns a reference to the [`ChestStorage`] at `pos`, if present.
    pub fn chest_at(&self, pos: BlockPos) -> Option<&ChestStorage> {
        self.chests.iter().find(|c| c.pos == pos)
    }

    /// Returns a mutable reference to the [`ChestStorage`] at `pos`, if present.
    pub fn chest_at_mut(&mut self, pos: BlockPos) -> Option<&mut ChestStorage> {
        self.chests.iter_mut().find(|c| c.pos == pos)
    }

    /// Upgrades the chest at `pos` to its next tier using either a matching Chest Upgrade Kit or
    /// the tier's ingot cost from `player_id`'s inventory (free in Creative mode), preserving all items.
    pub fn upgrade_chest_at(&mut self, player_id: u64, pos: BlockPos) -> Result<ChestTier, String> {
        let current_tier = self
            .chest_at(pos)
            .map(|c| c.tier)
            .or_else(|| ChestTier::from_block_id(self.get_block(pos.x, pos.y, pos.z)))
            .ok_or_else(|| "No chest found at target".to_string())?;
        let next_tier = current_tier
            .next_tier()
            .ok_or_else(|| "Chest is already at max tier (Aetherium Vault)".to_string())?;
        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        if !is_creative {
            self.ensure_player_profile(player_id);
            let inv = self
                .player_inventories
                .get_mut(&player_id)
                .ok_or_else(|| "Player inventory unavailable".to_string())?;
            let used_kit = current_tier
                .upgrade_kit_item_id()
                .is_some_and(|kit| inv.count_item(kit) >= 1 && inv.consume_item(kit, 1));
            if !used_kit {
                if let Some((mat_id, mat_count)) = current_tier.upgrade_material_cost() {
                    if inv.count_item(mat_id) < mat_count || !inv.consume_item(mat_id, mat_count) {
                        return Err(format!(
                            "Need {}x {} or upgrade kit for {}",
                            mat_count,
                            item_display_name(mat_id),
                            next_tier.display_name()
                        ));
                    }
                }
            }
            self.dirty_inventory_players.insert(player_id);
        }
        self.set_block(pos.x, pos.y, pos.z, next_tier.block_id());
        Ok(next_tier)
    }

    /// Attempts to upgrade the chest at `pos` using a specific held upgrade kit item ID.
    pub fn upgrade_chest_with_kit(
        &mut self,
        player_id: u64,
        pos: BlockPos,
        held_item_id: &str,
    ) -> Result<ChestTier, String> {
        let current_tier = self
            .chest_at(pos)
            .map(|c| c.tier)
            .or_else(|| ChestTier::from_block_id(self.get_block(pos.x, pos.y, pos.z)))
            .ok_or_else(|| "No chest found at target".to_string())?;
        let expected_kit = current_tier
            .upgrade_kit_item_id()
            .ok_or_else(|| "Chest is already at max tier (Aetherium Vault)".to_string())?;
        if held_item_id != expected_kit {
            return Err(format!(
                "Use {} to upgrade {}",
                item_display_name(expected_kit),
                current_tier.display_name()
            ));
        }
        self.upgrade_chest_at(player_id, pos)
    }

    /// Removes and returns all non-empty stored [`ItemStack`]s from a chest at `pos` before breaking it.
    pub fn drain_chest_contents_at(&mut self, pos: BlockPos) -> Vec<ItemStack> {
        let mut out = Vec::new();
        if let Some(chest) = self.chest_at_mut(pos) {
            for slot in &mut chest.slots {
                if let Some(st) = slot.take() {
                    if st.count > 0 {
                        out.push(st);
                    }
                }
            }
        }
        out
    }

    /// Re-evaluates rectangular `2×2×2..=4×4×4` multiblock bounds for all [`MultiblockBoiler`] controllers.
    pub fn recompute_all_multiblock_boilers(&mut self) {
        let is_boiler_blk = |b: u16| matches!(b, BLOCK_BOILER_CASING | BLOCK_MULTIBLOCK_BOILER);
        let mut claimed: Vec<(BlockPos, BlockPos)> = Vec::new();
        for idx in 0..self.multiblock_boilers.len() {
            let ctrl = self.multiblock_boilers[idx].controller;
            if !is_boiler_blk(self.get_block(ctrl.x, ctrl.y, ctrl.z)) {
                self.multiblock_boilers[idx].update_bounds(ctrl, ctrl, 0);
                continue;
            }
            let mut min_x = ctrl.x;
            let mut max_x = ctrl.x;
            let mut min_y = ctrl.y;
            let mut max_y = ctrl.y;
            let mut min_z = ctrl.z;
            let mut max_z = ctrl.z;

            // Expand each axis up to 4 blocks total while the entire face is boiler casing/controller.
            let mut changed = true;
            while changed {
                changed = false;
                if (max_x - min_x + 1) < 4 {
                    let nx = min_x - 1;
                    if (min_y..=max_y)
                        .all(|y| (min_z..=max_z).all(|z| is_boiler_blk(self.get_block(nx, y, z))))
                    {
                        min_x = nx;
                        changed = true;
                    }
                }
                if (max_x - min_x + 1) < 4 {
                    let px = max_x + 1;
                    if (min_y..=max_y)
                        .all(|y| (min_z..=max_z).all(|z| is_boiler_blk(self.get_block(px, y, z))))
                    {
                        max_x = px;
                        changed = true;
                    }
                }
                if (max_y - min_y + 1) < 4 {
                    let ny = min_y - 1;
                    if (min_x..=max_x)
                        .all(|x| (min_z..=max_z).all(|z| is_boiler_blk(self.get_block(x, ny, z))))
                    {
                        min_y = ny;
                        changed = true;
                    }
                }
                if (max_y - min_y + 1) < 4 {
                    let py = max_y + 1;
                    if (min_x..=max_x)
                        .all(|x| (min_z..=max_z).all(|z| is_boiler_blk(self.get_block(x, py, z))))
                    {
                        max_y = py;
                        changed = true;
                    }
                }
                if (max_z - min_z + 1) < 4 {
                    let nz = min_z - 1;
                    if (min_x..=max_x)
                        .all(|x| (min_y..=max_y).all(|y| is_boiler_blk(self.get_block(x, y, nz))))
                    {
                        min_z = nz;
                        changed = true;
                    }
                }
                if (max_z - min_z + 1) < 4 {
                    let pz = max_z + 1;
                    if (min_x..=max_x)
                        .all(|x| (min_y..=max_y).all(|y| is_boiler_blk(self.get_block(x, y, pz))))
                    {
                        max_z = pz;
                        changed = true;
                    }
                }
            }
            let wx = (max_x - min_x + 1) as u32;
            let wy = (max_y - min_y + 1) as u32;
            let wz = (max_z - min_z + 1) as u32;
            let vol =
                if wx >= 2 && wy >= 2 && wz >= 2 && wx * wy * wz <= MultiblockBoiler::MAX_VOLUME {
                    wx * wy * wz
                } else {
                    0
                };
            let min_c = BlockPos {
                x: min_x,
                y: min_y,
                z: min_z,
            };
            let max_c = BlockPos {
                x: max_x,
                y: max_y,
                z: max_z,
            };
            let overlaps = vol > 0
                && claimed.iter().any(|&(cmin, cmax)| {
                    min_x <= cmax.x
                        && max_x >= cmin.x
                        && min_y <= cmax.y
                        && max_y >= cmin.y
                        && min_z <= cmax.z
                        && max_z >= cmin.z
                });
            if overlaps {
                self.multiblock_boilers[idx].update_bounds(ctrl, ctrl, 0);
            } else {
                if vol > 0 {
                    claimed.push((min_c, max_c));
                }
                self.multiblock_boilers[idx].update_bounds(min_c, max_c, vol);
            }
        }
        self.rebuild_machine_index();
    }

    /// Returns `true` if a pipe at `pipe_pos` can visually and physically connect to `nb_pos`.
    pub fn pipe_connects_to_neighbor(&self, pipe_pos: BlockPos, nb_pos: BlockPos) -> bool {
        let dx = nb_pos.x - pipe_pos.x;
        let dy = nb_pos.y - pipe_pos.y;
        let dz = nb_pos.z - pipe_pos.z;
        if (dx.abs() + dy.abs() + dz.abs()) != 1 {
            return false;
        }
        if let Some(p) = self
            .machine_index
            .find(pipe_pos, MachineKind::FluidPipe)
            .and_then(|i| self.fluid_pipes.get(i))
        {
            if !p.connects_in_direction(dx, dy, dz) {
                return false;
            }
        }
        let nb_blk = self.get_block(nb_pos.x, nb_pos.y, nb_pos.z);
        if !is_fluid_network_block(nb_blk) {
            return false;
        }
        if let Some(nb_p) = self
            .machine_index
            .find(nb_pos, MachineKind::FluidPipe)
            .and_then(|i| self.fluid_pipes.get(i))
        {
            return nb_p.connects_in_direction(-dx, -dy, -dz);
        }
        if let Some(mb) = self
            .machine_index
            .find(nb_pos, MachineKind::MultiblockBoiler)
            .and_then(|i| self.multiblock_boilers.get(i))
        {
            return mb.accepts_pipe_neighbor(pipe_pos);
        }
        if let Some(t) = self
            .machine_index
            .find(nb_pos, MachineKind::SteamTurbine)
            .and_then(|i| self.steam_turbines.get(i))
        {
            return t.is_steam_intake_neighbor(pipe_pos);
        }
        if let Some(p) = self
            .machine_index
            .find(nb_pos, MachineKind::MechanicalPump)
            .and_then(|i| self.mechanical_pumps.get(i))
        {
            return p.is_pipe_output_neighbor(pipe_pos);
        }
        if let Some(s) = self
            .machine_index
            .find(nb_pos, MachineKind::DistillationStill)
            .and_then(|i| self.distillation_stills.get(i))
        {
            return s.is_any_port_neighbor(pipe_pos);
        }
        if let Some(cf) = self
            .machine_index
            .find(nb_pos, MachineKind::CrucibleFoundry)
            .and_then(|i| self.crucible_foundries.get(i))
        {
            return cf.is_fuel_port_neighbor(pipe_pos);
        }
        !matches!(
            nb_blk,
            BLOCK_BOILER_CASING
                | BLOCK_MULTIBLOCK_BOILER
                | BLOCK_REFRACTORY_BRICK
                | BLOCK_CRUCIBLE_CORE
        )
    }

    /// Steps pumps, multiblock boilers, distillation stills, fluid/gas pipes, and steam turbines.
    /// Returns `(turbine_ku_capacity, kinetic_graph_dirty)`.
    pub fn step_fluid_pipe_network(&mut self, dt_sec: f32) -> (f32, bool) {
        if self.fluid_pipes.is_empty()
            && self.mechanical_pumps.is_empty()
            && self.multiblock_boilers.is_empty()
            && self.pressure_tanks.is_empty()
            && self.steam_turbines.is_empty()
            && self.distillation_stills.is_empty()
        {
            return (0.0, false);
        }
        let mut inflow_accum: Vec<f32> = vec![0.0; self.fluid_pipes.len()];
        let mut outflow_accum: Vec<f32> = vec![0.0; self.fluid_pipes.len()];
        let dirs = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ];

        // 1. Mechanical Pumps draw water from bottom intake (-Y) and push into side/top pipes.
        for p_idx in 0..self.mechanical_pumps.len() {
            let pos = self.mechanical_pumps[p_idx].pos;
            let rpm = self
                .kinetic_graph
                .get_node(pos)
                .map(|n| n.rpm)
                .unwrap_or(0.0);
            if rpm.abs() > 1e-4 {
                let intake_pos = BlockPos {
                    x: pos.x,
                    y: pos.y - 1,
                    z: pos.z,
                };
                let below_blk = self.get_block(intake_pos.x, intake_pos.y, intake_pos.z);
                let intake_fluid = fluid_def_of_block(below_blk)
                    .filter(|d| d.is_source(below_blk))
                    .and_then(|d| d.pipe_fluid);
                if let Some(fkind) = intake_fluid {
                    let rate = (80.0 * (rpm.abs() / 32.0).clamp(0.25, 4.0)).min(250.0);
                    let p = &mut self.mechanical_pumps[p_idx];
                    if p.water_buffer_mb <= 0.1 || p.pumped_fluid == fkind {
                        p.pumped_fluid = fkind;
                        p.water_buffer_mb = (p.water_buffer_mb + rate).min(1_000.0);
                    }
                }
            }
            if self.mechanical_pumps[p_idx].water_buffer_mb > 0.0 {
                let p_fluid = self.mechanical_pumps[p_idx].pumped_fluid;
                for &(dx, dy, dz) in &dirs {
                    let nb = BlockPos {
                        x: pos.x + dx,
                        y: pos.y + dy,
                        z: pos.z + dz,
                    };
                    if !self.mechanical_pumps[p_idx].is_pipe_output_neighbor(nb) {
                        continue;
                    }
                    if let Some(pi) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                        if !self.fluid_pipes[pi].can_accept_from([-dx, -dy, -dz]) {
                            continue;
                        }
                        let avail = self.mechanical_pumps[p_idx].water_buffer_mb;
                        let sent = self.fluid_pipes[pi].try_insert(p_fluid, avail, 60.0);
                        inflow_accum[pi] += sent;
                        self.mechanical_pumps[p_idx].water_buffer_mb -= sent;
                        if self.mechanical_pumps[p_idx].water_buffer_mb <= 0.0 {
                            break;
                        }
                    }
                }
            }
        }

        // 2. Multiblock Boilers: heat, consume fuel, generate steam & CO2, push to pipes.
        for b_idx in 0..self.multiblock_boilers.len() {
            if !self.multiblock_boilers[b_idx].is_valid_structure() {
                self.multiblock_boilers[b_idx].current_temp_c =
                    (self.multiblock_boilers[b_idx].current_temp_c - dt_sec * 10.0).max(20.0);
                continue;
            }
            let scale = self.multiblock_boilers[b_idx].size_scale();

            // Check the 4 exact steam and exhaust port neighbors directly (no 6x6x6 perimeter scan).
            let mut adj_steam_pipes = [0usize; 2];
            let mut steam_pipe_len = 0usize;
            for (nb, from_dir) in self.multiblock_boilers[b_idx].steam_port_neighbors() {
                if let Some(pi) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                    if self.fluid_pipes[pi].can_accept_from(from_dir)
                        && !adj_steam_pipes[..steam_pipe_len].contains(&pi)
                    {
                        adj_steam_pipes[steam_pipe_len] = pi;
                        steam_pipe_len += 1;
                    }
                }
            }
            let adj_steam_pipes = &adj_steam_pipes[..steam_pipe_len];

            let mut adj_exhaust_pipes = [0usize; 2];
            let mut exhaust_pipe_len = 0usize;
            let mut adj_exhausts = [0usize; 2];
            let mut exhaust_unit_len = 0usize;
            for (nb, from_dir) in self.multiblock_boilers[b_idx].exhaust_port_neighbors() {
                if let Some(pi) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                    if self.fluid_pipes[pi].can_accept_from(from_dir)
                        && !adj_exhaust_pipes[..exhaust_pipe_len].contains(&pi)
                    {
                        adj_exhaust_pipes[exhaust_pipe_len] = pi;
                        exhaust_pipe_len += 1;
                    }
                }
                if let Some(ei) = self.machine_index.find(nb, MachineKind::ExhaustUnit) {
                    if !adj_exhausts[..exhaust_unit_len].contains(&ei) {
                        adj_exhausts[exhaust_unit_len] = ei;
                        exhaust_unit_len += 1;
                    }
                }
            }
            let adj_exhaust_pipes = &adj_exhaust_pipes[..exhaust_pipe_len];
            let adj_exhausts = &adj_exhausts[..exhaust_unit_len];

            let has_direct_exhaust = !adj_exhausts.is_empty();
            let has_exhaust_pipe = has_direct_exhaust
                || adj_exhaust_pipes.iter().any(|&pi| {
                    matches!(
                        self.fluid_pipes[pi].fluid,
                        None | Some(FluidKind::ExhaustCo2)
                    )
                });
            self.multiblock_boilers[b_idx].exhaust_connected = has_exhaust_pipe;

            let has_water = self.multiblock_boilers[b_idx].water_mb > 0.0;
            let can_burn =
                has_water && has_exhaust_pipe && !self.multiblock_boilers[b_idx].stalled_by_exhaust;
            let burned = if can_burn {
                let mb = &mut self.multiblock_boilers[b_idx];
                if mb.solid_fuel_secs > 0.0 {
                    mb.solid_fuel_secs = (mb.solid_fuel_secs - dt_sec * scale).max(0.0);
                    true
                } else if mb.liquid_fuel_mb >= 1.0 * scale {
                    mb.liquid_fuel_mb -= 1.0 * scale;
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if burned {
                let max_t = self.multiblock_boilers[b_idx].max_temp_c();
                let mb = &mut self.multiblock_boilers[b_idx];
                mb.current_temp_c = (mb.current_temp_c + dt_sec * 18.0).min(max_t);
                mb.co2_mb = (mb.co2_mb + 12.0 * scale).min(mb.max_co2_mb);
            } else {
                let mb = &mut self.multiblock_boilers[b_idx];
                mb.current_temp_c = (mb.current_temp_c - dt_sec * 8.0).max(20.0);
            }

            // Push CO2 out to exhaust units or pipes.
            if has_direct_exhaust && self.multiblock_boilers[b_idx].co2_mb > 0.0 {
                // Vent/capture directly if an exhaust unit touches the boiler.
                for &ei in adj_exhausts {
                    if self.multiblock_boilers[b_idx].co2_mb <= 0.0 {
                        break;
                    }
                    let eu = &mut self.exhaust_units[ei];
                    let amt = self.multiblock_boilers[b_idx].co2_mb.min(120.0);
                    match eu.kind {
                        ExhaustUnitKind::Co2Filter => {
                            eu.total_scrubbed_mb += amt;
                            self.multiblock_boilers[b_idx].co2_mb -= amt;
                        }
                        ExhaustUnitKind::Tank => {
                            let room = (eu.max_co2_mb - eu.co2_mb).max(0.0);
                            let sent = amt.min(room);
                            eu.co2_mb += sent;
                            self.multiblock_boilers[b_idx].co2_mb -= sent;
                        }
                    }
                }
            }
            if self.multiblock_boilers[b_idx].co2_mb > 0.0 {
                for &pi in adj_exhaust_pipes {
                    if matches!(
                        self.fluid_pipes[pi].fluid,
                        Some(FluidKind::ExhaustCo2) | None
                    ) {
                        let amt = self.multiblock_boilers[b_idx].co2_mb;
                        let sent =
                            self.fluid_pipes[pi].try_insert(FluidKind::ExhaustCo2, amt, 40.0);
                        inflow_accum[pi] += sent;
                        self.multiblock_boilers[b_idx].co2_mb -= sent;
                        if self.multiblock_boilers[b_idx].co2_mb <= 0.0 {
                            break;
                        }
                    }
                }
            }

            let stalled = !has_exhaust_pipe
                || self.multiblock_boilers[b_idx].co2_mb
                    >= self.multiblock_boilers[b_idx].max_co2_mb * 0.98;
            self.multiblock_boilers[b_idx].stalled_by_exhaust = stalled;

            // Boil water -> pressurized steam.
            let mb = &mut self.multiblock_boilers[b_idx];
            if !mb.stalled_by_exhaust && mb.current_temp_c >= 100.0 && mb.water_mb >= 2.0 * scale {
                let boil = (6.0 * scale).min(mb.water_mb);
                let room = (mb.max_steam_mb - mb.steam_mb).max(0.0);
                let produced = (boil * 4.0).min(room);
                if produced > 0.0 {
                    mb.water_mb -= produced * 0.25;
                    mb.steam_mb += produced;
                }
            }

            // Push Steam out to steam port pipes.
            let steam_psi = self.multiblock_boilers[b_idx].rated_pressure_psi();
            if self.multiblock_boilers[b_idx].steam_mb > 0.0 {
                for &pi in adj_steam_pipes {
                    if matches!(self.fluid_pipes[pi].fluid, None | Some(FluidKind::Steam)) {
                        let amt = self.multiblock_boilers[b_idx].steam_mb;
                        let sent =
                            self.fluid_pipes[pi].try_insert(FluidKind::Steam, amt, steam_psi);
                        inflow_accum[pi] += sent;
                        self.multiblock_boilers[b_idx].steam_mb -= sent;
                        if self.multiblock_boilers[b_idx].steam_mb <= 0.0 {
                            break;
                        }
                    }
                }
            }
        }

        // 2b. Fractional Distillation Stills: refine crude oil into refined fuel, bitumen, naphtha, and CO2.
        for s_idx in 0..self.distillation_stills.len() {
            let s_pos = self.distillation_stills[s_idx].pos;
            let (steam_ok, fuel_ok) = (
                self.distillation_stills[s_idx].steam_mb >= 4.0,
                self.distillation_stills[s_idx].solid_fuel_secs > 0.0,
            );
            let heated = steam_ok || fuel_ok;
            let can_run = heated
                && self.distillation_stills[s_idx].crude_mb >= 10.0
                && self.distillation_stills[s_idx].refined_fuel_mb + 8.0
                    <= self.distillation_stills[s_idx].max_refined_fuel_mb;
            if can_run {
                let s = &mut self.distillation_stills[s_idx];
                s.active = true;
                if steam_ok {
                    s.steam_mb = (s.steam_mb - 4.0).max(0.0);
                } else {
                    s.solid_fuel_secs = (s.solid_fuel_secs - dt_sec).max(0.0);
                }
                s.crude_mb = (s.crude_mb - 10.0).max(0.0);
                s.refined_fuel_mb = (s.refined_fuel_mb + 8.0).min(s.max_refined_fuel_mb);
                s.co2_mb = (s.co2_mb + 3.0).min(4_000.0);
                s.progress += dt_sec * 0.25;
                if s.progress >= 1.0 {
                    s.progress -= 1.0;
                    s.bitumen_count = (s.bitumen_count + 1).min(64);
                    s.naphtha_count = (s.naphtha_count + 1).min(64);
                }
            } else {
                self.distillation_stills[s_idx].active = false;
            }
            // Push RefinedFuel out front port and ExhaustCo2 out top port.
            for &(dx, dy, dz) in &dirs {
                let nb = BlockPos {
                    x: s_pos.x + dx,
                    y: s_pos.y + dy,
                    z: s_pos.z + dz,
                };
                if self.distillation_stills[s_idx].is_fuel_output_neighbor(nb)
                    && self.distillation_stills[s_idx].refined_fuel_mb > 0.0
                {
                    if let Some(pi) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                        if self.fluid_pipes[pi].can_accept_from([-dx, -dy, -dz])
                            && matches!(
                                self.fluid_pipes[pi].fluid,
                                None | Some(FluidKind::RefinedFuel)
                            )
                        {
                            let avail = self.distillation_stills[s_idx].refined_fuel_mb;
                            let sent = self.fluid_pipes[pi].try_insert(
                                FluidKind::RefinedFuel,
                                avail,
                                80.0,
                            );
                            inflow_accum[pi] += sent;
                            self.distillation_stills[s_idx].refined_fuel_mb -= sent;
                        }
                    }
                } else if self.distillation_stills[s_idx].is_exhaust_output_neighbor(nb)
                    && self.distillation_stills[s_idx].co2_mb > 0.0
                {
                    if let Some(pi) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                        if self.fluid_pipes[pi].can_accept_from([-dx, -dy, -dz])
                            && matches!(
                                self.fluid_pipes[pi].fluid,
                                None | Some(FluidKind::ExhaustCo2)
                            )
                        {
                            let avail = self.distillation_stills[s_idx].co2_mb;
                            let sent =
                                self.fluid_pipes[pi].try_insert(FluidKind::ExhaustCo2, avail, 40.0);
                            inflow_accum[pi] += sent;
                            self.distillation_stills[s_idx].co2_mb -= sent;
                        }
                    } else if let Some(eu) = self
                        .machine_index
                        .find(nb, MachineKind::ExhaustUnit)
                        .and_then(|i| self.exhaust_units.get_mut(i))
                    {
                        let avail = self.distillation_stills[s_idx].co2_mb;
                        match eu.kind {
                            ExhaustUnitKind::Co2Filter => {
                                eu.total_scrubbed_mb += avail;
                                self.distillation_stills[s_idx].co2_mb = 0.0;
                            }
                            ExhaustUnitKind::Tank => {
                                let sent = avail.min((eu.max_co2_mb - eu.co2_mb).max(0.0));
                                eu.co2_mb += sent;
                                self.distillation_stills[s_idx].co2_mb -= sent;
                            }
                        }
                    }
                }
            }
        }

        // 3. Pipe-to-pipe and pipe-to-endpoint flow.
        let pipe_count = self.fluid_pipes.len();
        for i in 0..pipe_count {
            let Some(kind) = self.fluid_pipes[i].fluid else {
                continue;
            };
            if self.fluid_pipes[i].amount_mb <= 0.01 {
                self.fluid_pipes[i].fluid = None;
                self.fluid_pipes[i].amount_mb = 0.0;
                self.fluid_pipes[i].pressure_psi = 0.0;
                continue;
            }
            // Closed shutoff valves block all outgoing flow and venting.
            if self.fluid_pipes[i].fitting == PipeFittingKind::Valve
                && !self.fluid_pipes[i].valve_open
            {
                continue;
            }
            let pos = self.fluid_pipes[i].pos;
            let out_psi = self.fluid_pipes[i].effective_output_psi();
            let max_flow = self.fluid_pipes[i].effective_max_flow_mb_per_tick();

            // Feed connected endpoints first.
            match kind {
                FluidKind::Water => {
                    for &(dx, dy, dz) in &dirs {
                        if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                            continue;
                        }
                        let nb = BlockPos {
                            x: pos.x + dx,
                            y: pos.y + dy,
                            z: pos.z + dz,
                        };
                        if let Some(b) = self
                            .machine_index
                            .find(nb, MachineKind::SteamBoiler)
                            .and_then(|i| self.boilers.get_mut(i))
                        {
                            let room = (b.max_water_mb - b.water_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                b.water_mb += move_amt;
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        } else if let Some(mb) = self
                            .machine_index
                            .find(nb, MachineKind::MultiblockBoiler)
                            .and_then(|i| self.multiblock_boilers.get_mut(i))
                            .filter(|b| b.is_water_or_fuel_port_neighbor(pos))
                        {
                            let room = (mb.max_water_mb - mb.water_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                mb.water_mb += move_amt;
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        }
                    }
                }
                FluidKind::LiquidFuel => {
                    for &(dx, dy, dz) in &dirs {
                        if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                            continue;
                        }
                        let nb = BlockPos {
                            x: pos.x + dx,
                            y: pos.y + dy,
                            z: pos.z + dz,
                        };
                        if let Some(mb) = self
                            .machine_index
                            .find(nb, MachineKind::MultiblockBoiler)
                            .and_then(|i| self.multiblock_boilers.get_mut(i))
                            .filter(|b| b.is_water_or_fuel_port_neighbor(pos))
                        {
                            let room = (mb.max_liquid_fuel_mb - mb.liquid_fuel_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                mb.liquid_fuel_mb += move_amt;
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        } else if let Some(cf) = self
                            .machine_index
                            .find(nb, MachineKind::CrucibleFoundry)
                            .and_then(|i| self.crucible_foundries.get_mut(i))
                            .filter(|f| f.is_fuel_port_neighbor(pos))
                        {
                            let fuel_room =
                                (CrucibleFoundry::MAX_FUEL_SECS - cf.fuel_secs).max(0.0);
                            let move_amt = self.fluid_pipes[i]
                                .amount_mb
                                .min(max_flow)
                                .min(20.0)
                                .min(fuel_room / 0.3);
                            if move_amt > 0.0 {
                                cf.fuel_secs = (cf.fuel_secs + move_amt * 0.3)
                                    .min(CrucibleFoundry::MAX_FUEL_SECS);
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        }
                    }
                }
                FluidKind::CrudeOil => {
                    for &(dx, dy, dz) in &dirs {
                        if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                            continue;
                        }
                        let nb = BlockPos {
                            x: pos.x + dx,
                            y: pos.y + dy,
                            z: pos.z + dz,
                        };
                        if let Some(st) = self
                            .machine_index
                            .find(nb, MachineKind::DistillationStill)
                            .and_then(|i| self.distillation_stills.get_mut(i))
                            .filter(|s| s.is_crude_intake_neighbor(pos))
                        {
                            let room = (st.max_crude_mb - st.crude_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                st.crude_mb += move_amt;
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        }
                    }
                }
                FluidKind::RefinedFuel => {
                    for &(dx, dy, dz) in &dirs {
                        if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                            continue;
                        }
                        let nb = BlockPos {
                            x: pos.x + dx,
                            y: pos.y + dy,
                            z: pos.z + dz,
                        };
                        if let Some(mb) = self
                            .machine_index
                            .find(nb, MachineKind::MultiblockBoiler)
                            .and_then(|i| self.multiblock_boilers.get_mut(i))
                            .filter(|b| b.is_water_or_fuel_port_neighbor(pos))
                        {
                            let room = (mb.max_liquid_fuel_mb - mb.liquid_fuel_mb).max(0.0);
                            let move_amt =
                                self.fluid_pipes[i].amount_mb.min(room * 0.5).min(max_flow);
                            if move_amt > 0.0 {
                                mb.liquid_fuel_mb =
                                    (mb.liquid_fuel_mb + move_amt * 2.0).min(mb.max_liquid_fuel_mb);
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        } else if let Some(cf) = self
                            .machine_index
                            .find(nb, MachineKind::CrucibleFoundry)
                            .and_then(|i| self.crucible_foundries.get_mut(i))
                            .filter(|f| f.is_fuel_port_neighbor(pos))
                        {
                            let fuel_room =
                                (CrucibleFoundry::MAX_FUEL_SECS - cf.fuel_secs).max(0.0);
                            let move_amt = self.fluid_pipes[i]
                                .amount_mb
                                .min(max_flow)
                                .min(20.0)
                                .min(fuel_room / 0.6);
                            if move_amt > 0.0 {
                                cf.fuel_secs = (cf.fuel_secs + move_amt * 0.6)
                                    .min(CrucibleFoundry::MAX_FUEL_SECS);
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        }
                    }
                }
                FluidKind::Steam => {
                    // 1) Feed any directly adjacent SteamTurbine or DistillationStill steam port first.
                    for &(dx, dy, dz) in &dirs {
                        if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                            continue;
                        }
                        let nb = BlockPos {
                            x: pos.x + dx,
                            y: pos.y + dy,
                            z: pos.z + dz,
                        };
                        if let Some(t) = self
                            .machine_index
                            .find(nb, MachineKind::SteamTurbine)
                            .and_then(|i| self.steam_turbines.get_mut(i))
                            .filter(|t| t.is_steam_intake_neighbor(pos))
                        {
                            let room = (t.max_steam_mb - t.steam_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                let prev_amt = t.steam_mb;
                                t.steam_mb = prev_amt + move_amt;
                                t.current_pressure_psi = if prev_amt <= 0.01 {
                                    out_psi
                                } else {
                                    (t.current_pressure_psi * prev_amt + out_psi * move_amt)
                                        / t.steam_mb.max(1e-4)
                                };
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        } else if let Some(st) = self
                            .machine_index
                            .find(nb, MachineKind::DistillationStill)
                            .and_then(|i| self.distillation_stills.get_mut(i))
                            .filter(|s| s.is_steam_intake_neighbor(pos))
                        {
                            let room = (st.max_steam_mb - st.steam_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                st.steam_mb += move_amt;
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        }
                    }
                }
                FluidKind::ExhaustCo2 => {
                    let mut handled = false;
                    for &(dx, dy, dz) in &dirs {
                        if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                            continue;
                        }
                        let nb = BlockPos {
                            x: pos.x + dx,
                            y: pos.y + dy,
                            z: pos.z + dz,
                        };
                        if let Some(eu) = self
                            .machine_index
                            .find(nb, MachineKind::ExhaustUnit)
                            .and_then(|i| self.exhaust_units.get_mut(i))
                        {
                            let move_amt = self.fluid_pipes[i].amount_mb.min(max_flow);
                            match eu.kind {
                                ExhaustUnitKind::Co2Filter => {
                                    eu.total_scrubbed_mb += move_amt;
                                    self.fluid_pipes[i].amount_mb -= move_amt;
                                    outflow_accum[i] += move_amt;
                                    handled = true;
                                }
                                ExhaustUnitKind::Tank => {
                                    let room = (eu.max_co2_mb - eu.co2_mb).max(0.0);
                                    let sent = move_amt.min(room);
                                    eu.co2_mb += sent;
                                    self.fluid_pipes[i].amount_mb -= sent;
                                    outflow_accum[i] += sent;
                                    handled = true;
                                }
                            }
                        }
                    }
                    // Open-ended exhaust pipe vents CO2 to air if it has no neighbor pipe on at least one open end.
                    if !handled && self.fluid_pipes[i].amount_mb > 0.0 {
                        let adj_pipe_cnt = dirs
                            .iter()
                            .filter(|&&(dx, dy, dz)| {
                                let nb = BlockPos {
                                    x: pos.x + dx,
                                    y: pos.y + dy,
                                    z: pos.z + dz,
                                };
                                self.machine_index
                                    .find(nb, MachineKind::FluidPipe)
                                    .is_some_and(|j| {
                                        self.fluid_pipes[i].connects_in_direction(dx, dy, dz)
                                            && self.fluid_pipes[j]
                                                .connects_in_direction(-dx, -dy, -dz)
                                    })
                            })
                            .count();
                        if adj_pipe_cnt <= 1 && self.fluid_pipes[i].fitting == PipeFittingKind::Pipe
                        {
                            let vent = self.fluid_pipes[i].amount_mb.min(max_flow);
                            self.fluid_pipes[i].amount_mb -= vent;
                            outflow_accum[i] += vent;
                        }
                    }
                }
            }

            // Equalize with neighbor pipes (respecting inline fitting directions, valves, and regulator PSI caps).
            if self.fluid_pipes[i].amount_mb > 0.5 {
                for &(dx, dy, dz) in &dirs {
                    if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                        continue;
                    }
                    let nb = BlockPos {
                        x: pos.x + dx,
                        y: pos.y + dy,
                        z: pos.z + dz,
                    };
                    if let Some(j) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                        if j != i
                            && self.fluid_pipes[j].can_accept_from([-dx, -dy, -dz])
                            && (self.fluid_pipes[j].fluid.is_none()
                                || self.fluid_pipes[j].fluid == Some(kind))
                        {
                            let is_one_way_out = matches!(
                                self.fluid_pipes[i].fitting,
                                PipeFittingKind::FlowMeter
                                    | PipeFittingKind::Regulator
                                    | PipeFittingKind::Governor
                            );
                            let diff = if is_one_way_out {
                                // One-way fittings actively drive all available fluid forward into downstream capacity.
                                self.fluid_pipes[i].amount_mb.min(
                                    (self.fluid_pipes[j].max_mb - self.fluid_pipes[j].amount_mb)
                                        .max(0.0),
                                )
                            } else {
                                (self.fluid_pipes[i].amount_mb - self.fluid_pipes[j].amount_mb)
                                    * 0.5
                            };
                            if diff > 0.5 {
                                let send = diff
                                    .min(max_flow)
                                    .min(self.fluid_pipes[j].effective_max_flow_mb_per_tick());
                                let sent = self.fluid_pipes[j].try_insert(kind, send, out_psi);
                                self.fluid_pipes[i].amount_mb -= sent;
                                outflow_accum[i] += sent;
                                inflow_accum[j] += sent;
                            }
                        }
                    }
                }
            }

            // Store leftover high-pressure or surplus steam in adjacent PressureTanks after
            // feeding turbines and equalizing along pipe runs (prevents tank<->pipe ping-pong).
            if kind == FluidKind::Steam && self.fluid_pipes[i].amount_mb > 0.5 {
                for &(dx, dy, dz) in &dirs {
                    if !self.fluid_pipes[i].can_push_to([dx, dy, dz]) {
                        continue;
                    }
                    let nb = BlockPos {
                        x: pos.x + dx,
                        y: pos.y + dy,
                        z: pos.z + dz,
                    };
                    if let Some(pt) = self
                        .machine_index
                        .find(nb, MachineKind::PressureTank)
                        .and_then(|i| self.pressure_tanks.get_mut(i))
                    {
                        if out_psi > pt.pressure_psi + 0.5 || self.fluid_pipes[i].amount_mb > 160.0
                        {
                            let room = (pt.max_steam_mb - pt.steam_mb).max(0.0);
                            let move_amt = self.fluid_pipes[i].amount_mb.min(room).min(max_flow);
                            if move_amt > 0.0 {
                                let prev_amt = pt.steam_mb;
                                pt.steam_mb = prev_amt + move_amt;
                                pt.pressure_psi = if prev_amt <= 0.01 {
                                    out_psi
                                } else {
                                    (pt.pressure_psi * prev_amt + out_psi * move_amt)
                                        / pt.steam_mb.max(1e-4)
                                };
                                self.fluid_pipes[i].amount_mb -= move_amt;
                                outflow_accum[i] += move_amt;
                            }
                        }
                    }
                }
            }
        }

        for i in 0..self.fluid_pipes.len() {
            self.fluid_pipes[i].flow_mb_per_tick = inflow_accum[i].max(outflow_accum[i]);
        }

        // 4. Pipe overpressure rupture check.
        let mut ruptured_pipes: Vec<BlockPos> = Vec::new();
        self.fluid_pipes.retain(|p| {
            if p.pressure_psi > p.tier.max_pressure_psi() && p.amount_mb > 0.1 {
                ruptured_pipes.push(p.pos);
                false
            } else {
                true
            }
        });
        if !ruptured_pipes.is_empty() {
            for rpos in ruptured_pipes {
                if let Some(coord) = self.set_block(rpos.x, rpos.y, rpos.z, BLOCK_AIR) {
                    self.seasonal_dirty_chunks.insert(coord);
                    self.record_dirty_block_update(rpos.x, rpos.y, rpos.z, BLOCK_AIR);
                }
                let msg = format!(
                    "Pipe ruptured from overpressure at ({}, {}, {})!",
                    rpos.x, rpos.y, rpos.z
                );
                let pids: Vec<u64> = self.players.keys().copied().collect();
                for pid in pids {
                    self.last_player_feedback.insert(pid, msg.clone());
                }
            }
            self.rebuild_machine_index();
        }

        // 5. PressureTank: push steam to connected pipes, or violently explode if overpressured!
        let mut tank_inflow: Vec<f32> = vec![0.0; self.fluid_pipes.len()];
        let mut exploded_tanks: Vec<(BlockPos, f32)> = Vec::new();
        for t_idx in 0..self.pressure_tanks.len() {
            let t = &mut self.pressure_tanks[t_idx];
            if t.pressure_psi > t.max_pressure_psi && t.steam_mb > 0.0 {
                exploded_tanks.push((t.pos, t.pressure_psi));
                continue;
            }
            if t.steam_mb > 0.0 {
                let tpos = t.pos;
                let tpsi = t.pressure_psi;
                // 1) Feed any directly adjacent SteamTurbine first.
                for &(dx, dy, dz) in &dirs {
                    if self.pressure_tanks[t_idx].steam_mb <= 0.0 {
                        break;
                    }
                    let nb = BlockPos {
                        x: tpos.x + dx,
                        y: tpos.y + dy,
                        z: tpos.z + dz,
                    };
                    if let Some(ti) = self.machine_index.find(nb, MachineKind::SteamTurbine) {
                        let turb = &mut self.steam_turbines[ti];
                        if turb.contains_pos(nb) && turb.is_steam_intake_neighbor(tpos) {
                            let room = (turb.max_steam_mb - turb.steam_mb).max(0.0);
                            let move_amt = self.pressure_tanks[t_idx].steam_mb.min(room).min(80.0);
                            if move_amt > 0.0 {
                                let prev_amt = turb.steam_mb;
                                turb.steam_mb = prev_amt + move_amt;
                                turb.current_pressure_psi = if prev_amt <= 0.01 {
                                    tpsi
                                } else {
                                    (turb.current_pressure_psi * prev_amt + tpsi * move_amt)
                                        / turb.steam_mb.max(1e-4)
                                };
                                self.pressure_tanks[t_idx].steam_mb -= move_amt;
                            }
                        }
                    }
                }
                // 2) Push remaining steam to downstream/less-full adjacent steam pipes without ping-ponging.
                let mut out_pipes: Vec<usize> = Vec::new();
                for &(dx, dy, dz) in &dirs {
                    let nb = BlockPos {
                        x: tpos.x + dx,
                        y: tpos.y + dy,
                        z: tpos.z + dz,
                    };
                    if let Some(pi) = self.machine_index.find(nb, MachineKind::FluidPipe) {
                        let p = &self.fluid_pipes[pi];
                        if p.can_accept_from([-dx, -dy, -dz])
                            && matches!(p.fluid, None | Some(FluidKind::Steam))
                            && p.amount_mb < 160.0
                        {
                            out_pipes.push(pi);
                        }
                    }
                }
                if !out_pipes.is_empty() && self.pressure_tanks[t_idx].steam_mb > 0.0 {
                    // Sort emptiest pipe first so downstream turbine lines fill immediately.
                    out_pipes.sort_by(|&a, &b| {
                        self.fluid_pipes[a]
                            .amount_mb
                            .total_cmp(&self.fluid_pipes[b].amount_mb)
                    });
                    let share =
                        (self.pressure_tanks[t_idx].steam_mb / out_pipes.len() as f32).max(1.0);
                    for pi in out_pipes {
                        if self.pressure_tanks[t_idx].steam_mb <= 0.0 {
                            break;
                        }
                        let headroom = (160.0 - self.fluid_pipes[pi].amount_mb).max(0.0);
                        let amt = self.pressure_tanks[t_idx].steam_mb.min(share).min(headroom);
                        if amt > 0.0 {
                            let sent = self.fluid_pipes[pi].try_insert(FluidKind::Steam, amt, tpsi);
                            tank_inflow[pi] += sent;
                            self.pressure_tanks[t_idx].steam_mb -= sent;
                        }
                    }
                }
                if self.pressure_tanks[t_idx].steam_mb <= 0.01 {
                    self.pressure_tanks[t_idx].steam_mb = 0.0;
                    self.pressure_tanks[t_idx].pressure_psi = 0.0;
                }
            }
        }
        for (i, &ti) in tank_inflow.iter().enumerate() {
            if ti > 0.0 {
                self.fluid_pipes[i].flow_mb_per_tick = self.fluid_pipes[i].flow_mb_per_tick.max(ti);
            }
        }
        if !exploded_tanks.is_empty() {
            self.pressure_tanks
                .retain(|t| t.pressure_psi <= t.max_pressure_psi || t.steam_mb <= 0.0);
            self.rebuild_machine_index();
            for (epos, epsi) in exploded_tanks {
                // Break nearby blocks within radius 2.
                for dx in -2..=2_i32 {
                    for dy in -2..=2_i32 {
                        for dz in -2..=2_i32 {
                            if dx * dx + dy * dy + dz * dz <= 5 {
                                let bx = epos.x + dx;
                                let by = epos.y + dy;
                                let bz = epos.z + dz;
                                if by > 1 {
                                    let b = self.get_block(bx, by, bz);
                                    if b != BLOCK_AIR
                                        && b != BLOCK_WATER
                                        && !is_unbreakable_block(b)
                                    {
                                        if let Some(coord) = self.set_block(bx, by, bz, BLOCK_AIR) {
                                            self.seasonal_dirty_chunks.insert(coord);
                                            self.record_dirty_block_update(bx, by, bz, BLOCK_AIR);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Harm players within 6.0 blocks.
                let ex = epos.x as f32 + 0.5;
                let ey = epos.y as f32 + 0.5;
                let ez = epos.z as f32 + 0.5;
                let pids: Vec<u64> = self.players.keys().copied().collect();
                let msg = format!(
                    "PRESSURE TANK EXPLODED ({epsi:.0} PSI) at ({}, {}, {})!",
                    epos.x, epos.y, epos.z
                );
                for pid in pids {
                    self.last_player_feedback.insert(pid, msg.clone());
                    let ppos_opt = self.players.get(&pid).map(|p| p.pos);
                    if let Some(ppos) = ppos_opt {
                        let ddx = ppos[0] - ex;
                        let ddy = ppos[1] - ey;
                        let ddz = ppos[2] - ez;
                        let dist = (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
                        if dist <= 6.0 {
                            let dmg = ((1.0 - dist / 6.0) * 60.0).max(5.0);
                            let _ = self.apply_damage_to_player(
                                pid,
                                dmg,
                                "Pressure Tank Explosion",
                                true,
                            );
                        }
                    }
                }
            }
        }

        // 6. Steam Turbines: convert piped steam into rotational RPM & KU.
        let mut turbine_ku_total = 0.0_f32;
        let mut turbine_dirty = false;
        for t in &mut self.steam_turbines {
            let (out_rpm, out_ku) = if t.steam_mb >= 5.0 {
                let use_mb = t.steam_use_per_tick().min(t.steam_mb);
                t.steam_mb -= use_mb;
                let p_factor = (t.current_pressure_psi / 200.0).clamp(0.5, t.max_pressure_factor());
                if t.steam_mb <= 0.1 {
                    t.current_pressure_psi = 0.0;
                }
                (t.base_rpm * p_factor.sqrt(), t.base_ku_capacity * p_factor)
            } else {
                t.current_pressure_psi = 0.0;
                (0.0, 0.0)
            };
            turbine_ku_total += out_ku;
            if let Some(existing) = self.kinetic_graph.get_node(t.pos).cloned() {
                let axis = match existing.kind {
                    KineticComponentKind::Source { axis, .. }
                    | KineticComponentKind::Shaft { axis } => axis,
                    _ => t.axis,
                };
                turbine_dirty |= self.kinetic_graph.update_node_if_changed(
                    t.pos,
                    KineticComponentKind::Source {
                        axis,
                        base_rpm: out_rpm,
                        ku_capacity: out_ku,
                    },
                );
            }
        }

        (turbine_ku_total, turbine_dirty)
    }

    /// Re-evaluates rectangular `2×2×2..=4×4×4` multiblock bounds for all [`CrucibleFoundry`] controllers.
    pub fn recompute_all_crucible_foundries(&mut self) {
        let is_foundry_shell = |b: u16| matches!(b, BLOCK_REFRACTORY_BRICK | BLOCK_CRUCIBLE_CORE);
        let mut claimed: Vec<(BlockPos, BlockPos)> = Vec::new();
        for idx in 0..self.crucible_foundries.len() {
            let ctrl = self.crucible_foundries[idx].controller;
            if !is_foundry_shell(self.get_block(ctrl.x, ctrl.y, ctrl.z)) {
                self.crucible_foundries[idx].update_bounds(ctrl, ctrl, 0);
                continue;
            }
            let mut min_x = ctrl.x;
            let mut max_x = ctrl.x;
            let mut min_y = ctrl.y;
            let mut max_y = ctrl.y;
            let mut min_z = ctrl.z;
            let mut max_z = ctrl.z;
            let mut changed = true;
            while changed {
                changed = false;
                if (max_x - min_x + 1) < 4 {
                    let nx = min_x - 1;
                    if (min_y..=max_y).all(|y| {
                        (min_z..=max_z).all(|z| is_foundry_shell(self.get_block(nx, y, z)))
                    }) {
                        min_x = nx;
                        changed = true;
                    }
                }
                if (max_x - min_x + 1) < 4 {
                    let px = max_x + 1;
                    if (min_y..=max_y).all(|y| {
                        (min_z..=max_z).all(|z| is_foundry_shell(self.get_block(px, y, z)))
                    }) {
                        max_x = px;
                        changed = true;
                    }
                }
                if (max_y - min_y + 1) < 4 {
                    let ny = min_y - 1;
                    if (min_x..=max_x).all(|x| {
                        (min_z..=max_z).all(|z| is_foundry_shell(self.get_block(x, ny, z)))
                    }) {
                        min_y = ny;
                        changed = true;
                    }
                }
                if (max_y - min_y + 1) < 4 {
                    let py = max_y + 1;
                    if (min_x..=max_x).all(|x| {
                        (min_z..=max_z).all(|z| is_foundry_shell(self.get_block(x, py, z)))
                    }) {
                        max_y = py;
                        changed = true;
                    }
                }
                if (max_z - min_z + 1) < 4 {
                    let nz = min_z - 1;
                    if (min_x..=max_x).all(|x| {
                        (min_y..=max_y).all(|y| is_foundry_shell(self.get_block(x, y, nz)))
                    }) {
                        min_z = nz;
                        changed = true;
                    }
                }
                if (max_z - min_z + 1) < 4 {
                    let pz = max_z + 1;
                    if (min_x..=max_x).all(|x| {
                        (min_y..=max_y).all(|y| is_foundry_shell(self.get_block(x, y, pz)))
                    }) {
                        max_z = pz;
                        changed = true;
                    }
                }
            }
            let wx = (max_x - min_x + 1) as u32;
            let wy = (max_y - min_y + 1) as u32;
            let wz = (max_z - min_z + 1) as u32;
            let vol =
                if wx >= 2 && wy >= 2 && wz >= 2 && wx * wy * wz <= CrucibleFoundry::MAX_VOLUME {
                    wx * wy * wz
                } else {
                    0
                };
            let min_c = BlockPos {
                x: min_x,
                y: min_y,
                z: min_z,
            };
            let max_c = BlockPos {
                x: max_x,
                y: max_y,
                z: max_z,
            };
            let overlaps = vol > 0
                && claimed.iter().any(|&(cmin, cmax)| {
                    min_x <= cmax.x
                        && max_x >= cmin.x
                        && min_y <= cmax.y
                        && max_y >= cmin.y
                        && min_z <= cmax.z
                        && max_z >= cmin.z
                });
            if overlaps {
                self.crucible_foundries[idx].update_bounds(ctrl, ctrl, 0);
            } else {
                if vol > 0 {
                    claimed.push((min_c, max_c));
                }
                self.crucible_foundries[idx].update_bounds(min_c, max_c, vol);
            }
        }
        self.rebuild_machine_index();
    }

    /// Steps all Crucible Foundries (heating, ore melting, alloying) and Casting Stations (cooling).
    pub fn step_crucible_foundries(&mut self, dt_sec: f32) {
        for cf in &mut self.crucible_foundries {
            cf.step_tick(dt_sec);
        }
        for cs in &mut self.casting_stations {
            cs.step_tick(dt_sec);
        }
    }

    /// Handles right-click interaction with any Crucible Foundry, Pour Spout, Casting Table, or Basin.
    pub fn interact_with_foundry_block(
        &mut self,
        player_id: u64,
        pos: BlockPos,
    ) -> Result<String, String> {
        let block_id = self.get_block(pos.x, pos.y, pos.z);
        match block_id {
            BLOCK_REFRACTORY_BRICK | BLOCK_CRUCIBLE_CORE => {
                let Some(f_idx) = self
                    .crucible_foundries
                    .iter()
                    .position(|f| f.contains_pos(pos))
                else {
                    return Err("Crucible Foundry needs a Crucible Core controller".into());
                };
                if !self.crucible_foundries[f_idx].is_valid_structure() {
                    return Err(
                        "Crucible Foundry requires a 2x2x2..4x4x4 Refractory Brick shell".into(),
                    );
                }
                let held_id = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .map(|st| st.item_id.clone());
                if let Some(item_id) = held_id {
                    if let Some(fuel_s) = foundry_fuel_secs(&item_id) {
                        if self.crucible_foundries[f_idx].fuel_secs
                            >= CrucibleFoundry::MAX_FUEL_SECS - 1.0
                        {
                            return Err("Crucible Foundry fuel reservoir is full".into());
                        }
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            let _ = inv.consume_item(&item_id, 1);
                        }
                        self.dirty_inventory_players.insert(player_id);
                        self.crucible_foundries[f_idx].fuel_secs =
                            (self.crucible_foundries[f_idx].fuel_secs + fuel_s)
                                .min(CrucibleFoundry::MAX_FUEL_SECS);
                        return Ok(format!(
                            "Added {} (+{:.0}s heat fuel)",
                            self.resolve_item_name(&item_id),
                            fuel_s
                        ));
                    }
                    if let Some((metal, yield_mb)) = MoltenMetal::from_input_item(&item_id) {
                        if self.crucible_foundries[f_idx].melt_queue.len()
                            >= CrucibleFoundry::MAX_QUEUE
                        {
                            return Err("Crucible melt queue is full".into());
                        }
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            let _ = inv.consume_item(&item_id, 1);
                        }
                        self.dirty_inventory_players.insert(player_id);
                        self.crucible_foundries[f_idx].melt_queue.push(MeltJob {
                            metal,
                            yield_mb,
                            progress: 0.0,
                        });
                        return Ok(format!(
                            "Loaded {} -> {:.0}mB {}",
                            self.resolve_item_name(&item_id),
                            yield_mb,
                            metal.label()
                        ));
                    }
                }
                let cf = &self.crucible_foundries[f_idx];
                Ok(format!(
                    "Crucible Foundry ({} blk | {:.0}C/{:.0}C | FUEL {:.0}s | {})",
                    cf.volume_blocks,
                    cf.current_temp_c,
                    cf.max_temp_c(),
                    cf.fuel_secs,
                    cf.molten_summary()
                ))
            }
            BLOCK_CRUCIBLE_SPOUT => {
                let Some(f_idx) = self
                    .crucible_foundries
                    .iter()
                    .position(|f| f.is_face_adjacent(pos))
                else {
                    return Err("Pour Spout must touch a valid Crucible Foundry wall".into());
                };
                let targets = [
                    BlockPos {
                        x: pos.x,
                        y: pos.y - 1,
                        z: pos.z,
                    },
                    BlockPos {
                        x: pos.x,
                        y: pos.y - 2,
                        z: pos.z,
                    },
                    BlockPos {
                        x: pos.x + 1,
                        y: pos.y,
                        z: pos.z,
                    },
                    BlockPos {
                        x: pos.x - 1,
                        y: pos.y,
                        z: pos.z,
                    },
                    BlockPos {
                        x: pos.x,
                        y: pos.y,
                        z: pos.z + 1,
                    },
                    BlockPos {
                        x: pos.x,
                        y: pos.y,
                        z: pos.z - 1,
                    },
                ];
                let Some(cs_idx) = targets
                    .iter()
                    .find_map(|tp| self.casting_stations.iter().position(|c| c.pos == *tp))
                else {
                    return Err("Place a Casting Table or Basin beneath the Pour Spout".into());
                };
                let need = (self.casting_stations[cs_idx].capacity_mb
                    - self.casting_stations[cs_idx].amount_mb)
                    .max(0.0);
                if need <= 0.1 || self.casting_stations[cs_idx].output_item.is_some() {
                    return Err("Casting mold is busy or full".into());
                }
                let metal_opt = if let Some(existing) = self.casting_stations[cs_idx].metal {
                    (self.crucible_foundries[f_idx].molten_amount(existing) >= 1.0)
                        .then_some(existing)
                } else if self.casting_stations[cs_idx].mold.is_some() {
                    self.crucible_foundries[f_idx].primary_metal_matching(need, |m| {
                        crate::tools::ToolMaterial::from_molten(m).is_some()
                    })
                } else {
                    self.crucible_foundries[f_idx].primary_metal(need)
                };
                let Some(metal) = metal_opt else {
                    return Err(format!(
                        "Need {:.0}mB of molten metal to cast",
                        self.casting_stations[cs_idx].capacity_mb
                    ));
                };
                let avail = self.crucible_foundries[f_idx].molten_amount(metal);
                let poured = self.casting_stations[cs_idx].try_pour(metal, avail);
                if poured > 0.0 {
                    self.crucible_foundries[f_idx].take_molten(metal, poured);
                    Ok(format!(
                        "Poured {:.0}mB {} into {}",
                        poured,
                        metal.label(),
                        if self.casting_stations[cs_idx].is_basin {
                            "Casting Basin"
                        } else {
                            "Casting Table"
                        }
                    ))
                } else {
                    Err("Casting mold rejected pour".into())
                }
            }
            BLOCK_CASTING_TABLE | BLOCK_CASTING_BASIN => {
                let Some(cs_idx) = self.casting_stations.iter().position(|c| c.pos == pos) else {
                    return Err("Casting station not registered".into());
                };
                if let Some((item_id, count)) = self.casting_stations[cs_idx].output_item.take() {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.add_item(&item_id, count);
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!(
                        "Collected {} x{count}",
                        self.resolve_item_name(&item_id)
                    ));
                }
                if let Some(metal) = self.casting_stations[cs_idx].metal {
                    let cs = &self.casting_stations[cs_idx];
                    return Ok(format!(
                        "Cooling {} ({:.0}%)",
                        metal.label(),
                        cs.cool_progress * 100.0
                    ));
                }
                if !self.casting_stations[cs_idx].is_basin {
                    let held_id = self
                        .player_inventories
                        .get(&player_id)
                        .and_then(|inv| inv.selected_stack())
                        .map(|st| st.item_id.clone());
                    if let Some(ref hid) = held_id {
                        if let Some(new_mold) = ToolPartKind::from_pattern_item_id(hid) {
                            let prev = self.casting_stations[cs_idx].mold;
                            let is_creative = self.player_modes.get(&player_id).copied()
                                == Some(GameMode::Creative);
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                if !is_creative {
                                    let _ = inv.consume_item(hid, 1);
                                }
                                if let Some(old_m) = prev {
                                    inv.add_item(old_m.pattern_item_id(), 1);
                                }
                            }
                            self.casting_stations[cs_idx].set_mold(Some(new_mold));
                            self.dirty_inventory_players.insert(player_id);
                            return Ok(format!(
                                "Installed {} Pattern ({:.0}mB mold) on Casting Table",
                                new_mold.label(),
                                new_mold.mb_cost()
                            ));
                        }
                    }
                    if let Some(old_m) = self.casting_stations[cs_idx].mold.take() {
                        self.casting_stations[cs_idx].set_mold(None);
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            inv.add_item(old_m.pattern_item_id(), 1);
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Removed {} Pattern from Casting Table",
                            old_m.label()
                        ));
                    }
                }
                Ok("Casting mold is empty".into())
            }
            BLOCK_FORGE_ANVIL => {
                let Some(a_idx) = self.forge_anvils.iter().position(|a| a.pos == pos) else {
                    return Err("Tinker's Assembly Bench not registered".into());
                };
                let is_creative =
                    self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
                let held_id = self
                    .player_inventories
                    .get(&player_id)
                    .and_then(|inv| inv.selected_stack())
                    .map(|st| st.item_id.clone());

                if let Some(seated_tool) = self.forge_anvils[a_idx].tool_slot.clone() {
                    if let Some(ref hid) = held_id {
                        if let Some((repaired, gained)) = repair_tool_item(&seated_tool, hid) {
                            if !is_creative {
                                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                    let _ = inv.consume_item(hid, 1);
                                }
                                self.dirty_inventory_players.insert(player_id);
                            }
                            self.forge_anvils[a_idx].tool_slot = Some(repaired.clone());
                            let (cur, max) = parse_item_durability(&repaired).unwrap_or((0, 0));
                            return Ok(format!(
                                "Repaired {} (+{gained} dur -> {cur}/{max})",
                                self.resolve_item_name(&repaired)
                            ));
                        }
                        if let Some((augmented, aug)) = apply_augment_to_tool(&seated_tool, hid) {
                            if !is_creative {
                                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                    let _ = inv.consume_item(hid, 1);
                                }
                                self.dirty_inventory_players.insert(player_id);
                            }
                            self.forge_anvils[a_idx].tool_slot = Some(augmented.clone());
                            return Ok(format!(
                                "Applied {} to {}",
                                aug.label(),
                                self.resolve_item_name(&augmented)
                            ));
                        }
                        return Ok(format!(
                            "Seated {} — RMB with matching ingot to repair or brass_sheet/steel_ingot/electrum_ingot/aetherium_shard/coal_dust to augment",
                            self.resolve_item_name(&seated_tool)
                        ));
                    }
                    let tool = self.forge_anvils[a_idx].tool_slot.take().unwrap();
                    let name = self.resolve_item_name(&tool);
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.add_item(&tool, 1);
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!("Picked up {name}"));
                }

                if let Some(ref hid) = held_id {
                    if let Some((part_kind, _)) = parse_tool_part(hid) {
                        let slot = match part_kind {
                            ToolPartKind::PickHead
                            | ToolPartKind::AxeHead
                            | ToolPartKind::Blade => &mut self.forge_anvils[a_idx].head_part,
                            ToolPartKind::Handle => &mut self.forge_anvils[a_idx].handle_part,
                            ToolPartKind::Collar => &mut self.forge_anvils[a_idx].collar_part,
                        };
                        let prev = slot.replace(hid.clone());
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            let _ = inv.consume_item(hid, 1);
                            if let Some(p) = prev {
                                inv.add_item(&p, 1);
                            }
                        }
                        self.dirty_inventory_players.insert(player_id);
                        return Ok(format!(
                            "Placed {} on Tinker's Assembly Bench",
                            self.resolve_item_name(hid)
                        ));
                    }
                    let repairable_tool = parse_modular_tool(hid).is_some()
                        || legacy_tool_max_durability(base_item_id(hid))
                            .is_some_and(|(_, rep)| rep);
                    if repairable_tool && self.forge_anvils[a_idx].is_empty() {
                        if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                            inv.consume_selected(1);
                        }
                        self.dirty_inventory_players.insert(player_id);
                        self.forge_anvils[a_idx].tool_slot = Some(hid.clone());
                        return Ok(format!(
                            "Placed {} on Assembly Bench (RMB with ingot to repair or catalyst to augment)",
                            self.resolve_item_name(hid)
                        ));
                    }
                }

                if let (Some(h_id), Some(hd_id)) = (
                    self.forge_anvils[a_idx].head_part.clone(),
                    self.forge_anvils[a_idx].handle_part.clone(),
                ) {
                    if let (Some((head_kind, head_mat)), Some((_, handle_mat))) =
                        (parse_tool_part(&h_id), parse_tool_part(&hd_id))
                    {
                        if let Some(tool_kind) = ForgedToolKind::from_head_part(head_kind) {
                            let collar_mat = self.forge_anvils[a_idx]
                                .collar_part
                                .as_deref()
                                .and_then(parse_tool_part)
                                .map(|(_, m)| m)
                                .unwrap_or(handle_mat);
                            let spec = ModularToolSpec::new(
                                tool_kind,
                                head_mat,
                                handle_mat,
                                collar_mat,
                                ToolAugment::None,
                            );
                            let stats = spec.compute_stats();
                            let encoded = encode_modular_tool(&spec);
                            let name = self.resolve_item_name(&encoded);
                            self.forge_anvils[a_idx].head_part = None;
                            self.forge_anvils[a_idx].handle_part = None;
                            self.forge_anvils[a_idx].collar_part = None;
                            if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                                inv.add_item(&encoded, 1);
                            }
                            self.dirty_inventory_players.insert(player_id);
                            return Ok(format!(
                                "Forged {} (T{} | SPD {:.1}x | DMG {} | DUR {} | {})",
                                name,
                                stats.harvest_tier,
                                stats.mining_speed,
                                stats.damage,
                                stats.max_durability,
                                stats.traits.join(", ")
                            ));
                        }
                    }
                }

                let returned = self.forge_anvils[a_idx].take_all_items();
                if !returned.is_empty() {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        for item in &returned {
                            inv.add_item(item, 1);
                        }
                    }
                    self.dirty_inventory_players.insert(player_id);
                    return Ok(format!(
                        "Retrieved {} part(s) from Assembly Bench",
                        returned.len()
                    ));
                }
                Ok("Tinker's Assembly Bench — RMB with Head + Handle (+ Collar) to forge, or a Tool to repair/augment".into())
            }
            _ => Err("Not a foundry block".into()),
        }
    }

    /// Handles right-click interaction with a Fractional Distillation Still.
    pub fn interact_with_distillation_still(
        &mut self,
        player_id: u64,
        pos: BlockPos,
    ) -> Result<String, String> {
        let Some(s_idx) = self.distillation_stills.iter().position(|s| s.pos == pos) else {
            return Err("Distillation Still not registered".into());
        };
        let is_creative = self.player_modes.get(&player_id).copied() == Some(GameMode::Creative);
        let held_id = self
            .player_inventories
            .get(&player_id)
            .and_then(|inv| inv.selected_stack())
            .map(|st| st.item_id.clone());
        if let Some(ref hid) = held_id {
            if hid == "aetherwork:crude_oil_canister" || hid == "aetherwork:tar_shale" {
                let (cur_crude, max_crude) = (
                    self.distillation_stills[s_idx].crude_mb,
                    self.distillation_stills[s_idx].max_crude_mb,
                );
                if cur_crude >= max_crude - 0.5 {
                    return Ok(format!(
                        "Crude oil tank already full ({cur_crude:.0}/{max_crude:.0} mB)"
                    ));
                }
                let add_mb = if hid == "aetherwork:crude_oil_canister" {
                    500.0
                } else {
                    250.0
                };
                if !is_creative {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.consume_selected(1);
                    }
                    self.dirty_inventory_players.insert(player_id);
                }
                let (cur_crude, max_crude) = {
                    let s = &mut self.distillation_stills[s_idx];
                    s.crude_mb = (s.crude_mb + add_mb).min(s.max_crude_mb);
                    (s.crude_mb, s.max_crude_mb)
                };
                return Ok(format!(
                    "Loaded {} (+{:.0} mB crude -> {:.0}/{:.0} mB)",
                    self.resolve_item_name(hid),
                    add_mb,
                    cur_crude,
                    max_crude
                ));
            }
            if let Some(fuel_s) = foundry_fuel_secs(hid) {
                if !is_creative {
                    if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                        inv.consume_selected(1);
                    }
                    self.dirty_inventory_players.insert(player_id);
                }
                self.distillation_stills[s_idx].solid_fuel_secs += fuel_s;
                return Ok(format!(
                    "Loaded {} (+{:.0}s heater fuel)",
                    self.resolve_item_name(hid),
                    fuel_s
                ));
            }
        }
        let btm = self.distillation_stills[s_idx].bitumen_count;
        let nph = self.distillation_stills[s_idx].naphtha_count;
        if btm > 0 || nph > 0 {
            let (btm_taken, nph_taken) =
                if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                    let btm_left = if btm > 0 {
                        inv.add_item_checked("aetherwork:bitumen_pitch", btm)
                    } else {
                        0
                    };
                    let nph_left = if nph > 0 {
                        inv.add_item_checked("aetherwork:naphtha_solvent", nph)
                    } else {
                        0
                    };
                    (btm - btm_left, nph - nph_left)
                } else {
                    (0, 0)
                };
            if btm_taken == 0 && nph_taken == 0 {
                return Ok("Inventory full — cannot collect distillation byproducts".into());
            }
            self.distillation_stills[s_idx].bitumen_count -= btm_taken;
            self.distillation_stills[s_idx].naphtha_count -= nph_taken;
            self.dirty_inventory_players.insert(player_id);
            return Ok(format!(
                "Collected Bitumen Pitch x{btm_taken} and Volatile Naphtha x{nph_taken}"
            ));
        }
        if self.distillation_stills[s_idx].refined_fuel_mb >= 500.0 {
            let leftover = if let Some(inv) = self.player_inventories.get_mut(&player_id) {
                inv.add_item_checked("aetherwork:refined_fuel_canister", 1)
            } else {
                1
            };
            if leftover > 0 {
                return Ok("Inventory full — cannot bottle Refined Fuel Canister".into());
            }
            self.distillation_stills[s_idx].refined_fuel_mb -= 500.0;
            self.dirty_inventory_players.insert(player_id);
            return Ok("Bottled 1x Refined Fuel Canister (500 mB)".into());
        }
        let s = &self.distillation_stills[s_idx];
        Ok(format!(
            "Distillation Still: CRUDE {:.0}mB | STM {:.0}mB | FUEL {:.0}s | RFL {:.0}mB | CO2 {:.0}mB",
            s.crude_mb, s.steam_mb, s.solid_fuel_secs, s.refined_fuel_mb, s.co2_mb
        ))
    }
}
