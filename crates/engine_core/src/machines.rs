//! Spatial O(1) machine lookup index and unified [`WorldMachine`] footprint trait.
//!
//! Eliminates repeated linear `.iter().find(...)` scans across WAILA raycasts,
//! pipe-port connectivity checks, and fluid-network stepping while handling both
//! single-block machines and multi-block footprints uniformly.

use crate::foundry::{CastingStation, CrucibleFoundry};
use crate::kinetics::{
    ConveyorLift, DistillationStill, ExhaustUnit, FluidPipeNode, FoodOven, KineticChute,
    KineticDynamo, KineticFunnel, KineticMachine, MechanicalBelt, MechanicalPump, MultiblockBoiler,
    PressureTank, SteamBoiler, SteamTurbine, WaterWheel, WindmillBearing,
};
use crate::tools::ForgeAnvil;
use crate::{BlockPos, ChestStorage, ForceFieldEmitter, WorldFurnace};
use std::collections::HashMap;

/// Discriminant identifying which `SimulationEngine` machine/storage vector owns a [`MachineRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MachineKind {
    SteamBoiler,
    Windmill,
    WaterWheel,
    Dynamo,
    MechanicalBelt,
    ConveyorLift,
    FoodOven,
    FluidPipe,
    MechanicalPump,
    MultiblockBoiler,
    PressureTank,
    SteamTurbine,
    ExhaustUnit,
    CrucibleFoundry,
    CastingStation,
    ForgeAnvil,
    DistillationStill,
    KineticChute,
    KineticFunnel,
    KineticMachine,
    WorldFurnace,
    Chest,
    ForceField,
}

/// Compact handle pointing to an entry inside a `SimulationEngine` machine vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachineRef {
    pub kind: MachineKind,
    pub index: usize,
}

/// Unified footprint contract implemented by every placed machine and storage block.
pub trait WorldMachine {
    /// Vector category owning this machine.
    fn machine_kind(&self) -> MachineKind;

    /// Primary anchor block coordinate (controller, base, or single-block position).
    fn anchor_pos(&self) -> BlockPos;

    /// Visits every world block coordinate occupied by this machine (including secondary multiblock cells).
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        f(self.anchor_pos());
    }
}

macro_rules! impl_single_block_machine {
    ($ty:ty, $kind:expr, $field:ident) => {
        impl WorldMachine for $ty {
            #[inline]
            fn machine_kind(&self) -> MachineKind {
                $kind
            }
            #[inline]
            fn anchor_pos(&self) -> BlockPos {
                self.$field
            }
        }
    };
}

impl_single_block_machine!(SteamBoiler, MachineKind::SteamBoiler, pos);
impl_single_block_machine!(WindmillBearing, MachineKind::Windmill, pos);
impl_single_block_machine!(WaterWheel, MachineKind::WaterWheel, pos);
impl_single_block_machine!(FluidPipeNode, MachineKind::FluidPipe, pos);
impl_single_block_machine!(MechanicalPump, MachineKind::MechanicalPump, pos);
impl_single_block_machine!(PressureTank, MachineKind::PressureTank, pos);
impl_single_block_machine!(ExhaustUnit, MachineKind::ExhaustUnit, pos);
impl_single_block_machine!(CastingStation, MachineKind::CastingStation, pos);
impl_single_block_machine!(ForgeAnvil, MachineKind::ForgeAnvil, pos);
impl_single_block_machine!(DistillationStill, MachineKind::DistillationStill, pos);
impl_single_block_machine!(KineticChute, MachineKind::KineticChute, pos);
impl_single_block_machine!(KineticFunnel, MachineKind::KineticFunnel, pos);
impl_single_block_machine!(KineticMachine, MachineKind::KineticMachine, pos);
impl_single_block_machine!(WorldFurnace, MachineKind::WorldFurnace, pos);
impl_single_block_machine!(ChestStorage, MachineKind::Chest, pos);
impl_single_block_machine!(ForceFieldEmitter, MachineKind::ForceField, pos);

impl WorldMachine for KineticDynamo {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::Dynamo
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.pos
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        for p in self.footprint_blocks() {
            f(p);
        }
    }
}

impl WorldMachine for SteamTurbine {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::SteamTurbine
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.pos
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        for p in self.footprint_blocks() {
            f(p);
        }
    }
}

impl WorldMachine for FoodOven {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::FoodOven
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.anchor
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        for p in self.footprint_blocks() {
            f(p);
        }
    }
}

impl WorldMachine for ConveyorLift {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::ConveyorLift
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.base
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        for dy in 0..(self.height as i32) {
            f(BlockPos {
                x: self.base.x,
                y: self.base.y + dy,
                z: self.base.z,
            });
        }
    }
}

impl WorldMachine for MechanicalBelt {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::MechanicalBelt
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.start
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        let min_x = self.start.x.min(self.end.x);
        let max_x = self.start.x.max(self.end.x);
        let min_y = self.start.y.min(self.end.y);
        let max_y = self.start.y.max(self.end.y);
        let min_z = self.start.z.min(self.end.z);
        let max_z = self.start.z.max(self.end.z);
        let span = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
        if span == 0 {
            f(self.start);
            return;
        }
        let mut prev: Option<BlockPos> = None;
        for step in 0..=span {
            let t = step as f32 / span as f32;
            let p = BlockPos {
                x: (self.start.x as f32 + (self.end.x - self.start.x) as f32 * t).round() as i32,
                y: (self.start.y as f32 + (self.end.y - self.start.y) as f32 * t).round() as i32,
                z: (self.start.z as f32 + (self.end.z - self.start.z) as f32 * t).round() as i32,
            };
            if prev != Some(p) && self.contains_pos(p) {
                f(p);
                prev = Some(p);
            }
        }
    }
}

impl WorldMachine for MultiblockBoiler {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::MultiblockBoiler
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.controller
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        if !self.is_valid_structure() {
            f(self.controller);
            return;
        }
        let mut saw_controller = false;
        for y in self.min_corner.y..=self.max_corner.y {
            for z in self.min_corner.z..=self.max_corner.z {
                for x in self.min_corner.x..=self.max_corner.x {
                    let p = BlockPos { x, y, z };
                    if p == self.controller {
                        saw_controller = true;
                    }
                    f(p);
                }
            }
        }
        if !saw_controller {
            f(self.controller);
        }
    }
}

impl WorldMachine for CrucibleFoundry {
    #[inline]
    fn machine_kind(&self) -> MachineKind {
        MachineKind::CrucibleFoundry
    }
    #[inline]
    fn anchor_pos(&self) -> BlockPos {
        self.controller
    }
    fn for_each_footprint_block(&self, mut f: impl FnMut(BlockPos)) {
        if !self.is_valid_structure() {
            f(self.controller);
            return;
        }
        let mut saw_controller = false;
        for y in self.min_corner.y..=self.max_corner.y {
            for z in self.min_corner.z..=self.max_corner.z {
                for x in self.min_corner.x..=self.max_corner.x {
                    let p = BlockPos { x, y, z };
                    if p == self.controller {
                        saw_controller = true;
                    }
                    f(p);
                }
            }
        }
        if !saw_controller {
            f(self.controller);
        }
    }
}

/// Runtime-only spatial hash map accelerating block-to-machine lookups to O(1).
#[derive(Debug, Default, Clone)]
pub struct MachineSpatialIndex {
    by_pos: HashMap<BlockPos, Vec<MachineRef>>,
}

impl MachineSpatialIndex {
    /// Creates an empty index.
    #[inline]
    pub fn new() -> Self {
        Self {
            by_pos: HashMap::new(),
        }
    }

    /// Removes all indexed entries while retaining hash capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.by_pos.clear();
    }

    /// Indexes every footprint cell of `machine` at vector slot `index`.
    pub fn insert<M: WorldMachine>(&mut self, machine: &M, index: usize) {
        let entry = MachineRef {
            kind: machine.machine_kind(),
            index,
        };
        machine.for_each_footprint_block(|pos| {
            let bucket = self.by_pos.entry(pos).or_default();
            if !bucket.contains(&entry) {
                bucket.push(entry);
            }
        });
    }

    /// Indexes every machine inside a slice.
    pub fn insert_slice<M: WorldMachine>(&mut self, slice: &[M]) {
        for (idx, m) in slice.iter().enumerate() {
            self.insert(m, idx);
        }
    }

    /// Returns the vector index of the machine of `kind` occupying `pos`, if any.
    #[inline]
    pub fn find(&self, pos: BlockPos, kind: MachineKind) -> Option<usize> {
        self.by_pos
            .get(&pos)?
            .iter()
            .find(|r| r.kind == kind)
            .map(|r| r.index)
    }

    /// Returns all machine handles occupying `pos`.
    #[inline]
    pub fn entries_at(&self, pos: BlockPos) -> &[MachineRef] {
        self.by_pos.get(&pos).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Returns total number of indexed world coordinates.
    #[inline]
    pub fn occupied_cells(&self) -> usize {
        self.by_pos.len()
    }
}
