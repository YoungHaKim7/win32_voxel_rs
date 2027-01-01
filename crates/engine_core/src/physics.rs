//! Player kinematics, AABB voxel collision, water buoyancy, and flight physics.
//!
//! Provides deterministic, frame-rate-independent character movement shared between client
//! prediction and server validation:
//! - **AABB dimensions:** `0.60m × 1.80m × 0.60m` (`PLAYER_HALF_WIDTH = 0.30`, `PLAYER_HEIGHT = 1.80`),
//!   anchored at `feet_pos` (center-bottom of the bounding box) with `PLAYER_EYE_HEIGHT = 1.62`.
//! - **Axis-separated substepped sweep:** Resolves Y, then X, then Z in `<= 0.25m` (Y) / `<= 0.20m`
//!   (XZ) substeps so high-speed sprinting or creative flight cannot tunnel through 1-block walls.
//! - **Chunk-streaming safety:** When `chunk_ready` is `false`, non-flying players are held in
//!   place rather than falling through unloaded terrain.
//! - **Modifiers & mounts:** [`PhysicsModifiers`] layers species/class perks, wing gliding, and
//!   rideable Kin mount locomotion (`Ground`, `Fly`, `Swim`, `SwimDive`) onto [`PlayerPhysicsState::step_with_modifiers`].

use serde::{Deserialize, Serialize};

/// Half-extent of the player's horizontal AABB in meters (`0.60m` total width/depth).
pub const PLAYER_HALF_WIDTH: f32 = 0.30;
/// Full vertical height of the player's AABB in meters.
pub const PLAYER_HEIGHT: f32 = 1.80;
/// Camera eye offset above `feet_pos[1]` in meters.
pub const PLAYER_EYE_HEIGHT: f32 = 1.62;
/// Downward gravitational acceleration in meters per second squared (`m/s²`).
pub const GRAVITY_MPS2: f32 = 26.0;
/// Base upward impulse velocity on jump in meters per second (`m/s`).
pub const JUMP_VELOCITY: f32 = 8.9;
/// Maximum downward fall speed in meters per second (`m/s`).
pub const TERMINAL_FALL_VELOCITY: f32 = -48.0;

/// Player ruleset mode controlling flight eligibility and survival constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GameMode {
    /// Standard mode with gravity, water buoyancy, and no free creative flight.
    #[default]
    Survival,
    /// Sandbox mode with toggleable creative flight.
    Creative,
}

/// Complete kinematic state of a player character in world space.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerPhysicsState {
    /// World-space `[x, y, z]` position of the center-bottom of the player's AABB.
    pub feet_pos: [f32; 3],
    /// Current `[vx, vy, vz]` velocity in meters per second (`m/s`).
    pub vel: [f32; 3],
    /// `true` when resting on solid ground or the world floor (`y == 1.0`).
    pub on_ground: bool,
    /// Active in-world fluid sampled at the player's ankle/torso (`Water`, `Lava`, or `CrudeOil`).
    pub submerged_fluid: Option<crate::WorldFluidKind>,
    /// `true` when creative flight is active (always forced `false` outside [`GameMode::Creative`]).
    pub flying: bool,
    /// Active game mode (`Survival` or `Creative`).
    #[serde(default)]
    pub mode: GameMode,
}

impl Default for PlayerPhysicsState {
    fn default() -> Self {
        Self::from_eye_pos([0.5, 269.5, -10.5])
    }
}

/// Per-step character and mount modifiers applied by [`PlayerPhysicsState::step_with_modifiers`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsModifiers {
    /// Multiplier applied to [`JUMP_VELOCITY`] (clamped to `[0.6, 2.0]` during step).
    pub jump_velocity_mult: f32,
    /// Optional terminal fall velocity cap while holding jump mid-air (e.g., `-4.2` for Avian glide).
    pub glide_fall_cap: Option<f32>,
    /// Locomotion capability of the currently ridden Kin mount, if any.
    pub mount_capability: crate::KinRideCapability,
    /// Speed multiplier granted by the active mount (clamped to `[0.8, 2.0]` during step).
    pub mount_speed_mult: f32,
}

impl Default for PhysicsModifiers {
    fn default() -> Self {
        Self {
            jump_velocity_mult: 1.0,
            glide_fall_cap: None,
            mount_capability: crate::KinRideCapability::None,
            mount_speed_mult: 1.0,
        }
    }
}

impl PlayerPhysicsState {
    /// Constructs a stationary [`PlayerPhysicsState`] in [`GameMode::Survival`] from a camera `eye` position.
    pub fn from_eye_pos(eye: [f32; 3]) -> Self {
        Self {
            feet_pos: [eye[0], eye[1] - PLAYER_EYE_HEIGHT, eye[2]],
            vel: [0.0, 0.0, 0.0],
            on_ground: false,
            submerged_fluid: None,
            flying: false,
            mode: GameMode::Survival,
        }
    }

    /// Returns `true` when the player is submerged in water.
    #[inline]
    pub const fn in_water(&self) -> bool {
        matches!(self.submerged_fluid, Some(crate::WorldFluidKind::Water))
    }

    /// Returns `true` when the player is submerged in molten lava.
    #[inline]
    pub const fn in_lava(&self) -> bool {
        matches!(self.submerged_fluid, Some(crate::WorldFluidKind::Lava))
    }

    /// Teleports the player so their eye position matches `eye`, zeroing velocity and clearing `on_ground`.
    pub fn set_eye_pos(&mut self, eye: [f32; 3]) {
        self.feet_pos = [eye[0], eye[1] - PLAYER_EYE_HEIGHT, eye[2]];
        self.vel = [0.0, 0.0, 0.0];
        self.on_ground = false;
    }

    /// Returns `true` if the player's current [`GameMode`] permits creative flight.
    #[inline]
    pub fn can_fly(&self) -> bool {
        self.mode == GameMode::Creative
    }

    /// Switches the player's [`GameMode`], automatically disabling `flying` if leaving `Creative`.
    pub fn set_mode(&mut self, mode: GameMode) {
        self.mode = mode;
        if mode != GameMode::Creative {
            self.flying = false;
        }
    }

    /// Toggles creative flight if [`Self::can_fly`] is `true`, zeroing vertical velocity on toggle.
    ///
    /// Returns `Err` with a user-facing hint when called in [`GameMode::Survival`].
    pub fn try_toggle_flight(&mut self) -> Result<bool, &'static str> {
        if !self.can_fly() {
            self.flying = false;
            return Err("Flight is only available in Creative mode (F4)");
        }
        self.flying = !self.flying;
        self.vel[1] = 0.0;
        Ok(self.flying)
    }

    /// Returns the world-space `[x, y, z]` camera eye position derived from `feet_pos`.
    #[inline]
    pub fn eye_pos(&self) -> [f32; 3] {
        [
            self.feet_pos[0],
            self.feet_pos[1] + PLAYER_EYE_HEIGHT,
            self.feet_pos[2],
        ]
    }

    /// Returns `true` if the unit voxel `[bx, by, bz]..[bx+1, by+1, bz+1]` overlaps the player's AABB.
    ///
    /// Used primarily to prevent placing solid blocks inside the player's own body.
    pub fn block_intersects_player(&self, bx: i32, by: i32, bz: i32) -> bool {
        let min_x = self.feet_pos[0] - PLAYER_HALF_WIDTH;
        let max_x = self.feet_pos[0] + PLAYER_HALF_WIDTH;
        let min_y = self.feet_pos[1];
        let max_y = self.feet_pos[1] + PLAYER_HEIGHT;
        let min_z = self.feet_pos[2] - PLAYER_HALF_WIDTH;
        let max_z = self.feet_pos[2] + PLAYER_HALF_WIDTH;

        let bmin_x = bx as f32;
        let bmax_x = bmin_x + 1.0;
        let bmin_y = by as f32;
        let bmax_y = bmin_y + 1.0;
        let bmin_z = bz as f32;
        let bmax_z = bmin_z + 1.0;

        max_x > bmin_x
            && min_x < bmax_x
            && max_y > bmin_y
            && min_y < bmax_y
            && max_z > bmin_z
            && min_z < bmax_z
    }

    /// Tests whether the player's AABB placed at `feet` overlaps any solid block reported by `is_solid_at`.
    pub fn aabb_collides_at<F>(&self, feet: [f32; 3], is_solid_at: &F) -> bool
    where
        F: Fn(i32, i32, i32) -> bool,
    {
        self.aabb_collides(feet, is_solid_at)
    }

    /// Internal AABB-vs-voxel-grid overlap test with a `1mm` (`0.001`) skin inset.
    fn aabb_collides<F>(&self, feet: [f32; 3], is_solid_at: &F) -> bool
    where
        F: Fn(i32, i32, i32) -> bool,
    {
        // Inset by 1mm so resting flush against a floor or wall face does not count as penetrating it.
        let eps = 0.001;
        let min_x = (feet[0] - PLAYER_HALF_WIDTH + eps).floor() as i32;
        let max_x = (feet[0] + PLAYER_HALF_WIDTH - eps).floor() as i32;
        let min_y = (feet[1] + eps).floor() as i32;
        let max_y = (feet[1] + PLAYER_HEIGHT - eps).floor() as i32;
        let min_z = (feet[2] - PLAYER_HALF_WIDTH + eps).floor() as i32;
        let max_z = (feet[2] + PLAYER_HALF_WIDTH - eps).floor() as i32;

        for by in min_y..=max_y {
            for bz in min_z..=max_z {
                for bx in min_x..=max_x {
                    if is_solid_at(bx, by, bz) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Samples ankle (`+0.15m`) and chest (`+1.10m`) heights for any [`crate::WorldFluidKind`].
    fn sample_submerged_fluid<S>(
        &self,
        feet: [f32; 3],
        sample_fluid: &S,
    ) -> Option<crate::WorldFluidKind>
    where
        S: Fn(i32, i32, i32) -> Option<crate::WorldFluidKind>,
    {
        let bx = feet[0].floor() as i32;
        let bz = feet[2].floor() as i32;
        let by0 = (feet[1] + 0.15).floor() as i32;
        let by1 = (feet[1] + 1.10).floor() as i32;
        sample_fluid(bx, by0, bz).or_else(|| sample_fluid(bx, by1, bz))
    }

    /// Advance player physics with axis-separated AABB collision, gravity, jumping, water buoyancy,
    /// and optional creative flight. Caller sets `chunk_ready = false` to hold vertical gravity
    /// while chunks are still streaming in from the server.
    #[allow(clippy::too_many_arguments)]
    pub fn step<F, W>(
        &mut self,
        dt_seconds: f32,
        wish_dir_xz: [f32; 2],
        move_speed: f32,
        jump_held: bool,
        descend_held: bool,
        chunk_ready: bool,
        is_solid_at: F,
        is_water_at: W,
    ) where
        F: Fn(i32, i32, i32) -> bool,
        W: Fn(i32, i32, i32) -> bool,
    {
        self.step_with_modifiers(
            dt_seconds,
            wish_dir_xz,
            move_speed,
            jump_held,
            descend_held,
            chunk_ready,
            PhysicsModifiers::default(),
            is_solid_at,
            is_water_at,
        );
    }

    /// Advances player physics for `dt_seconds` (clamped to `<= 0.05s`) with explicit [`PhysicsModifiers`].
    ///
    /// Resolves locomotion in four regimes: creative/mount flight, water swimming/diving, standard
    /// ground/airballistic gravity (with optional wing-glide fall cap), and unloaded-chunk hold.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_modifiers<F, W>(
        &mut self,
        dt_seconds: f32,
        wish_dir_xz: [f32; 2],
        move_speed: f32,
        jump_held: bool,
        descend_held: bool,
        chunk_ready: bool,
        modifiers: PhysicsModifiers,
        is_solid_at: F,
        is_water_at: W,
    ) where
        F: Fn(i32, i32, i32) -> bool,
        W: Fn(i32, i32, i32) -> bool,
    {
        self.step_with_fluids(
            dt_seconds,
            wish_dir_xz,
            move_speed,
            jump_held,
            descend_held,
            chunk_ready,
            modifiers,
            is_solid_at,
            is_water_at,
            |_, _, _| false,
        );
    }

    /// Advances player physics for `dt_seconds` (clamped to `<= 0.05s`) with explicit
    /// [`PhysicsModifiers`], water swimming/buoyancy, and viscous molten lava drag/buoyancy.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_fluids<F, W, L>(
        &mut self,
        dt_seconds: f32,
        wish_dir_xz: [f32; 2],
        move_speed: f32,
        jump_held: bool,
        descend_held: bool,
        chunk_ready: bool,
        modifiers: PhysicsModifiers,
        is_solid_at: F,
        is_water_at: W,
        is_lava_at: L,
    ) where
        F: Fn(i32, i32, i32) -> bool,
        W: Fn(i32, i32, i32) -> bool,
        L: Fn(i32, i32, i32) -> bool,
    {
        self.step_with_fluid_sampler(
            dt_seconds,
            wish_dir_xz,
            move_speed,
            jump_held,
            descend_held,
            chunk_ready,
            modifiers,
            is_solid_at,
            |x, y, z| {
                if is_lava_at(x, y, z) {
                    Some(crate::WorldFluidKind::Lava)
                } else if is_water_at(x, y, z) {
                    Some(crate::WorldFluidKind::Water)
                } else {
                    None
                }
            },
        );
    }

    /// Advances player physics using the universal [`crate::WorldFluidDef`] template for drag,
    /// buoyancy, and mount swimming across Water, Lava, Crude Oil, and future world fluids.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_fluid_sampler<F, S>(
        &mut self,
        dt_seconds: f32,
        wish_dir_xz: [f32; 2],
        move_speed: f32,
        jump_held: bool,
        descend_held: bool,
        chunk_ready: bool,
        modifiers: PhysicsModifiers,
        is_solid_at: F,
        sample_fluid: S,
    ) where
        F: Fn(i32, i32, i32) -> bool,
        S: Fn(i32, i32, i32) -> Option<crate::WorldFluidKind>,
    {
        // Cap dt at 50ms so frame-rate spikes cannot cause huge displacement or unstable damping.
        if !dt_seconds.is_finite()
            || !wish_dir_xz[0].is_finite()
            || !wish_dir_xz[1].is_finite()
            || !move_speed.is_finite()
        {
            return;
        }
        let dt = dt_seconds.clamp(0.0, 0.05);
        if dt <= 0.0 {
            return;
        }

        if self.mode != GameMode::Creative {
            self.flying = false;
        }

        self.submerged_fluid = if chunk_ready {
            self.sample_submerged_fluid(self.feet_pos, &sample_fluid)
        } else {
            None
        };

        let dir_len = (wish_dir_xz[0] * wish_dir_xz[0] + wish_dir_xz[1] * wish_dir_xz[1]).sqrt();
        let (wx, wz) = if dir_len > 1e-4 {
            (wish_dir_xz[0] / dir_len, wish_dir_xz[1] / dir_len)
        } else {
            (0.0, 0.0)
        };

        let mount_cap = modifiers.mount_capability;
        let mount_flying = mount_cap.can_fly() && (!self.on_ground || jump_held);

        let horiz_speed = if let (Some(fkind), false, false) =
            (self.submerged_fluid, self.flying, mount_flying)
        {
            if fkind == crate::WorldFluidKind::Water && mount_cap.can_swim() {
                move_speed * 1.85 * modifiers.mount_speed_mult.clamp(0.8, 2.0)
            } else {
                move_speed * fkind.def().horiz_speed_mult
            }
        } else if mount_flying {
            move_speed * 1.75 * modifiers.mount_speed_mult.clamp(0.8, 2.0)
        } else if mount_cap.is_rideable() {
            move_speed * 1.60 * modifiers.mount_speed_mult.clamp(0.8, 2.0)
        } else {
            move_speed
        };
        if !chunk_ready && !self.flying && !mount_flying {
            // Hold player in place while awaiting chunk data instead of drifting mid-air or noclipping.
            self.vel = [0.0, 0.0, 0.0];
            self.on_ground = false;
            return;
        }
        self.vel[0] = wx * horiz_speed;
        self.vel[2] = wz * horiz_speed;

        if self.flying || mount_flying {
            let vert = (if jump_held { 1.0 } else { 0.0 }) - (if descend_held { 1.0 } else { 0.0 });
            let vert_speed = if mount_flying && !self.flying {
                move_speed * 0.90
            } else {
                move_speed
            };
            self.vel[1] = vert * vert_speed;
            self.on_ground = false;
        } else if let Some(fkind) = self.submerged_fluid {
            let fdef = fkind.def();
            if fkind == crate::WorldFluidKind::Water && mount_cap.can_swim() {
                if jump_held {
                    self.vel[1] = 6.8;
                } else if descend_held && mount_cap.can_dive() {
                    self.vel[1] = -6.4;
                } else if descend_held {
                    self.vel[1] = -3.6;
                } else {
                    // Neutral aquatic mount buoyancy so diving & underwater cruising hold depth cleanly
                    self.vel[1] *= (1.0 - 8.0 * dt).clamp(0.0, 1.0);
                }
            } else if jump_held {
                self.vel[1] = fdef.swim_up_vel;
            } else if descend_held {
                self.vel[1] = fdef.sink_down_vel;
            } else {
                self.vel[1] = (self.vel[1] - fdef.passive_gravity * dt)
                    .clamp(fdef.max_sink_speed, fdef.swim_up_vel);
            }
            self.on_ground = false;
        } else {
            if jump_held && self.on_ground {
                let mount_jump = if mount_cap.is_rideable() { 1.28 } else { 1.0 };
                self.vel[1] =
                    JUMP_VELOCITY * modifiers.jump_velocity_mult.clamp(0.6, 2.0) * mount_jump;
                self.on_ground = false;
            }
            self.vel[1] = (self.vel[1] - GRAVITY_MPS2 * dt).max(TERMINAL_FALL_VELOCITY);
            if jump_held && !self.on_ground && self.vel[1] < 0.0 {
                if let Some(glide_cap) = modifiers.glide_fall_cap {
                    self.vel[1] = self.vel[1].max(glide_cap.min(-1.0));
                }
            }
        }

        // Resolve Y axis first
        let dy = self.vel[1] * dt;
        let steps_y = ((dy.abs() / 0.25).ceil() as usize).max(1);
        let step_dy = dy / (steps_y as f32);
        let mut hit_ground = false;
        for _ in 0..steps_y {
            let next_feet = [
                self.feet_pos[0],
                self.feet_pos[1] + step_dy,
                self.feet_pos[2],
            ];
            if next_feet[1] < 1.0 {
                self.feet_pos[1] = 1.0;
                self.vel[1] = 0.0;
                hit_ground = true;
                break;
            }
            if chunk_ready && self.aabb_collides(next_feet, &is_solid_at) {
                if step_dy < 0.0 {
                    let support_y = (next_feet[1] + 0.001).floor() + 1.0;
                    if (self.feet_pos[1] - support_y).abs() <= 0.30 {
                        self.feet_pos[1] = support_y;
                    }
                    hit_ground = true;
                }
                self.vel[1] = 0.0;
                break;
            } else {
                self.feet_pos[1] = next_feet[1];
            }
        }
        if !hit_ground
            && !self.flying
            && (!mount_flying || !jump_held)
            && self.submerged_fluid.is_none()
            && self.vel[1] <= 0.0
            && chunk_ready
            && self.aabb_collides(
                [self.feet_pos[0], self.feet_pos[1] - 0.005, self.feet_pos[2]],
                &is_solid_at,
            )
        {
            hit_ground = true;
            self.vel[1] = 0.0;
        }
        self.on_ground = hit_ground;

        // Resolve X axis with substeps so fast flight/sprinting stops flush and cannot tunnel thin walls
        let dx = self.vel[0] * dt;
        if dx.abs() > 1e-6 {
            let steps_x = ((dx.abs() / 0.20).ceil() as usize).max(1);
            let step_dx = dx / (steps_x as f32);
            for _ in 0..steps_x {
                let next_feet = [
                    self.feet_pos[0] + step_dx,
                    self.feet_pos[1],
                    self.feet_pos[2],
                ];
                if ((self.flying || mount_flying) && !chunk_ready)
                    || !self.aabb_collides(next_feet, &is_solid_at)
                {
                    self.feet_pos[0] = next_feet[0];
                } else {
                    self.vel[0] = 0.0;
                    break;
                }
            }
        }

        // Resolve Z axis with substeps
        let dz = self.vel[2] * dt;
        if dz.abs() > 1e-6 {
            let steps_z = ((dz.abs() / 0.20).ceil() as usize).max(1);
            let step_dz = dz / (steps_z as f32);
            for _ in 0..steps_z {
                let next_feet = [
                    self.feet_pos[0],
                    self.feet_pos[1],
                    self.feet_pos[2] + step_dz,
                ];
                if ((self.flying || mount_flying) && !chunk_ready)
                    || !self.aabb_collides(next_feet, &is_solid_at)
                {
                    self.feet_pos[2] = next_feet[2];
                } else {
                    self.vel[2] = 0.0;
                    break;
                }
            }
        }

        self.feet_pos[1] = self.feet_pos[1].clamp(1.0, 10_500.0);
    }

    /// Applies an external horizontal displacement (e.g., water current or knockback) with
    /// substepped X/Z collision, without modifying `self.vel`.
    pub fn apply_horizontal_push<F>(
        &mut self,
        dt_seconds: f32,
        vel_xz: [f32; 2],
        chunk_ready: bool,
        is_solid_at: F,
    ) where
        F: Fn(i32, i32, i32) -> bool,
    {
        if !dt_seconds.is_finite() || !vel_xz[0].is_finite() || !vel_xz[1].is_finite() {
            return;
        }
        let dt = dt_seconds.clamp(0.0, 0.05);
        if dt <= 0.0 || !chunk_ready {
            return;
        }
        let dx = vel_xz[0] * dt;
        if dx.abs() > 1e-5 {
            let steps_x = ((dx.abs() / 0.20).ceil() as usize).max(1);
            let step_dx = dx / (steps_x as f32);
            for _ in 0..steps_x {
                let next_feet = [
                    self.feet_pos[0] + step_dx,
                    self.feet_pos[1],
                    self.feet_pos[2],
                ];
                if !self.aabb_collides(next_feet, &is_solid_at) {
                    self.feet_pos[0] = next_feet[0];
                } else {
                    break;
                }
            }
        }
        let dz = vel_xz[1] * dt;
        if dz.abs() > 1e-5 {
            let steps_z = ((dz.abs() / 0.20).ceil() as usize).max(1);
            let step_dz = dz / (steps_z as f32);
            for _ in 0..steps_z {
                let next_feet = [
                    self.feet_pos[0],
                    self.feet_pos[1],
                    self.feet_pos[2] + step_dz,
                ];
                if !self.aabb_collides(next_feet, &is_solid_at) {
                    self.feet_pos[2] = next_feet[2];
                } else {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gravity_lands_player_on_floor_and_allows_jump() {
        let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 25.0, 0.5]);
        let solid = |_x: i32, y: i32, _z: i32| y <= 20;
        let water = |_x: i32, _y: i32, _z: i32| false;

        for _ in 0..80 {
            phys.step(
                1.0 / 60.0,
                [0.0, 0.0],
                8.0,
                false,
                false,
                true,
                solid,
                water,
            );
        }
        assert!(phys.on_ground);
        assert!((phys.feet_pos[1] - 21.0).abs() < 0.05);

        // Jump up and verify vertical velocity/lift clears 1-block ledge height
        phys.step(1.0 / 60.0, [0.0, 0.0], 8.0, true, false, true, solid, water);
        assert!(!phys.on_ground);
        let mut peak_y = phys.feet_pos[1];
        for _ in 0..40 {
            phys.step(
                1.0 / 60.0,
                [0.0, 0.0],
                8.0,
                false,
                false,
                true,
                solid,
                water,
            );
            peak_y = peak_y.max(phys.feet_pos[1]);
        }
        assert!(peak_y > 22.1);
    }

    #[test]
    fn wall_collision_blocks_horizontal_movement() {
        let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 22.62, 0.5]);
        // Floor at y<=20 and solid wall at x >= 2
        let solid = |x: i32, y: i32, _z: i32| y <= 20 || x >= 2;
        let water = |_x: i32, _y: i32, _z: i32| false;

        for _ in 0..60 {
            phys.step(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                false,
                false,
                true,
                solid,
                water,
            );
        }
        assert!(phys.feet_pos[0] + PLAYER_HALF_WIDTH <= 2.02);
    }

    #[test]
    fn water_buoyancy_lets_player_swim() {
        let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let solid = |_x: i32, y: i32, _z: i32| y <= 10;
        let water = |_x: i32, y: i32, _z: i32| (11..=16).contains(&y);

        let start_y = phys.feet_pos[1];
        for _ in 0..30 {
            phys.step(1.0 / 60.0, [0.0, 0.0], 8.0, true, false, true, solid, water);
        }
        assert!(phys.in_water());
        assert!(phys.feet_pos[1] > start_y + 1.0);
    }

    #[test]
    fn lava_physics_applies_viscous_drag_and_buoyancy() {
        let solid = |_x: i32, y: i32, _z: i32| y <= 10;
        let none = |_x: i32, _y: i32, _z: i32| false;
        let fluid = |_x: i32, y: i32, _z: i32| (11..=20).contains(&y);

        let mut phys_air = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let mut phys_water = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let mut phys_lava = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let start_y = phys_lava.feet_pos[1];
        let mods = PhysicsModifiers::default();

        for _ in 0..30 {
            phys_air.step_with_fluids(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                false,
                false,
                true,
                mods,
                solid,
                none,
                none,
            );
            phys_water.step_with_fluids(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                true,
                false,
                true,
                mods,
                solid,
                fluid,
                none,
            );
            phys_lava.step_with_fluids(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                true,
                false,
                true,
                mods,
                solid,
                none,
                fluid,
            );
        }

        assert!(phys_lava.in_lava());
        assert!(!phys_lava.in_water());
        assert!(
            phys_lava.feet_pos[0] < phys_water.feet_pos[0]
                && phys_water.feet_pos[0] < phys_air.feet_pos[0],
            "lava should apply stronger horizontal drag than water and air"
        );
        assert!(
            phys_lava.feet_pos[1] > start_y + 0.5 && phys_lava.feet_pos[1] < phys_water.feet_pos[1],
            "lava jump should rise more slowly than swimming in water"
        );
    }

    #[test]
    fn world_fluid_physics_template_covers_water_lava_and_crude_oil() {
        let solid = |_x: i32, y: i32, _z: i32| y <= 10;
        let in_band = |_x: i32, y: i32, _z: i32| (11..=20).contains(&y);
        let mods = PhysicsModifiers::default();

        let mut phys_air = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let mut phys_water = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let mut phys_oil = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let mut phys_lava = PlayerPhysicsState::from_eye_pos([0.5, 16.0, 0.5]);
        let start_y = phys_oil.feet_pos[1];

        for _ in 0..30 {
            phys_air.step_with_fluid_sampler(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                false,
                false,
                true,
                mods,
                solid,
                |_, _, _| None,
            );
            phys_water.step_with_fluid_sampler(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                true,
                false,
                true,
                mods,
                solid,
                |x, y, z| in_band(x, y, z).then_some(crate::WorldFluidKind::Water),
            );
            phys_oil.step_with_fluid_sampler(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                true,
                false,
                true,
                mods,
                solid,
                |x, y, z| in_band(x, y, z).then_some(crate::WorldFluidKind::CrudeOil),
            );
            phys_lava.step_with_fluid_sampler(
                1.0 / 60.0,
                [1.0, 0.0],
                8.0,
                true,
                false,
                true,
                mods,
                solid,
                |x, y, z| in_band(x, y, z).then_some(crate::WorldFluidKind::Lava),
            );
        }

        assert_eq!(
            phys_oil.submerged_fluid,
            Some(crate::WorldFluidKind::CrudeOil)
        );
        assert!(!phys_oil.in_water() && !phys_oil.in_lava());
        assert!(
            phys_lava.feet_pos[0] < phys_oil.feet_pos[0]
                && phys_oil.feet_pos[0] < phys_water.feet_pos[0]
                && phys_water.feet_pos[0] < phys_air.feet_pos[0],
            "horizontal drag ordering should be lava > crude oil > water > air"
        );
        assert!(
            phys_oil.feet_pos[1] > start_y + 0.5 && phys_oil.feet_pos[1] < phys_water.feet_pos[1],
            "crude oil buoyancy should rise slower than water"
        );
    }

    #[test]
    fn creative_only_flight_is_blocked_in_survival_mode() {
        let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 25.0, 0.5]);
        let solid = |_x: i32, y: i32, _z: i32| y <= 20;
        let water = |_x: i32, _y: i32, _z: i32| false;

        assert_eq!(phys.mode, GameMode::Survival);
        assert!(!phys.can_fly());
        assert!(phys.try_toggle_flight().is_err());
        assert!(!phys.flying);

        // Even if flying is forced true in Survival, physics::step disables it and applies gravity.
        phys.flying = true;
        phys.step(1.0 / 60.0, [0.0, 0.0], 8.0, true, false, true, solid, water);
        assert!(!phys.flying);

        // Switch to Creative mode -> flight toggle succeeds and player ascends.
        phys.set_mode(GameMode::Creative);
        assert!(phys.can_fly());
        assert_eq!(phys.try_toggle_flight(), Ok(true));
        let start_y = phys.feet_pos[1];
        for _ in 0..20 {
            phys.step(
                1.0 / 60.0,
                [0.0, 0.0],
                12.0,
                true,
                false,
                true,
                solid,
                water,
            );
        }
        assert!(phys.flying);
        assert!(phys.feet_pos[1] > start_y + 1.0);

        // Returning to Survival automatically grounds/disables flight.
        phys.set_mode(GameMode::Survival);
        assert!(!phys.flying);
        assert!(phys.try_toggle_flight().is_err());
    }

    #[test]
    fn unloaded_chunk_holds_survival_player_without_noclip() {
        let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 25.0, 0.5]);
        let start = phys.feet_pos;
        let solid = |_x: i32, _y: i32, _z: i32| false;
        let water = |_x: i32, _y: i32, _z: i32| false;

        for _ in 0..30 {
            phys.step(
                1.0 / 60.0,
                [1.0, 0.5],
                8.0,
                true,
                false,
                false,
                solid,
                water,
            );
        }
        assert_eq!(phys.feet_pos, start);
        assert_eq!(phys.vel, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn fast_sprint_or_flight_cannot_tunnel_single_block_wall() {
        let mut phys = PlayerPhysicsState::from_eye_pos([1.5, 22.62, 0.5]);
        phys.set_mode(GameMode::Creative);
        phys.flying = true;
        // Single-block-thick wall at x == 2
        let solid = |x: i32, y: i32, _z: i32| y <= 20 || x == 2;
        let water = |_x: i32, _y: i32, _z: i32| false;

        for _ in 0..20 {
            phys.step(0.05, [1.0, 0.0], 24.0, false, false, true, solid, water);
        }
        assert!(
            phys.feet_pos[0] <= 2.0 - PLAYER_HALF_WIDTH + 0.002,
            "fast flight must not tunnel or clip inside x==2 wall, got x={}",
            phys.feet_pos[0]
        );
    }

    #[test]
    fn high_fps_on_ground_stays_stable_without_flicker() {
        let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 21.0 + PLAYER_EYE_HEIGHT, 0.5]);
        let solid = |_x: i32, y: i32, _z: i32| y <= 20;
        let fluid = |_x: i32, _y: i32, _z: i32| None;

        for frame in 0..30 {
            phys.step_with_fluid_sampler(
                1.0 / 240.0,
                [0.0, 0.0],
                5.0,
                false,
                false,
                true,
                PhysicsModifiers::default(),
                solid,
                fluid,
            );
            assert!(
                phys.on_ground,
                "on_ground must not flicker false at 240 FPS (frame {frame}, feet_y={})",
                phys.feet_pos[1]
            );
        }
    }

    #[test]
    fn player_can_swim_out_of_lava_and_oil_onto_ledge() {
        for (label, kind) in [
            ("lava", crate::WorldFluidKind::Lava),
            ("crude_oil", crate::WorldFluidKind::CrudeOil),
        ] {
            let mut phys = PlayerPhysicsState::from_eye_pos([0.5, 21.0 + PLAYER_EYE_HEIGHT, 0.5]);
            let solid = |_x: i32, y: i32, _z: i32| y <= 20;
            let fluid = move |_x: i32, y: i32, _z: i32| (y == 21).then_some(kind);
            let mut peak_y = phys.feet_pos[1];
            for _ in 0..60 {
                phys.step_with_fluid_sampler(
                    1.0 / 60.0,
                    [0.0, 0.0],
                    5.0,
                    true,
                    false,
                    true,
                    PhysicsModifiers::default(),
                    solid,
                    fluid,
                );
                peak_y = peak_y.max(phys.feet_pos[1]);
            }
            assert!(
                peak_y >= 22.02,
                "player swimming out of {label} must clear y=22.0 bank, peaked at {peak_y}"
            );
        }
    }
}
