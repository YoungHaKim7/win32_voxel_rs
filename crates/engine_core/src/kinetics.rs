//! Kinetic machinery, discrete power-grid solver, item transport, and fluid/gas pipe networks.
//!
//! Defines the core data structures for mechanical and pressurized systems in `engine_core`:
//! - **Kinetic sources & electrical conversion**: [`SteamBoiler`], [`WindmillBearing`],
//!   [`WaterWheel`], T1/T2 [`SteamTurbine`], and T1/T2 [`KineticDynamo`] (converting RPM/KU load
//!   into electrical watts).
//! - **Transmission & grid telemetry**: [`KineticGridSummary`] (capacity, load, overload state,
//!   generated wattage) and [`KineticNetworkGraph`] (discrete BFS solver supporting shafts,
//!   small/large cogwheels with `1:1` flip and `2:1` / `1:2` diagonal ratios, 90° gearboxes,
//!   clutches, gearshifts, speed-conflict detection, and KU overload stalling).
//! - **Item transport & processing**: [`MechanicalBelt`], [`ConveyorLift`], [`KineticChute`],
//!   [`KineticFunnel`], [`KineticMachine`] (Press, Saw, Mixer, Crusher), [`FoodOven`], and
//!   [`DistillationStill`].
//! - **Tiered fluid/gas pipe network**: [`FluidPipeNode`] (Copper/Iron/Brass tiers plus inline
//!   `Valve`, `FlowMeter`, `Regulator`, and `Governor` fittings), [`MechanicalPump`],
//!   [`MultiblockBoiler`], [`PressureTank`], and [`ExhaustUnit`].
//!
//! # Units & Invariants
//! - Water volume is tracked in millibuckets (`mB`, where `1,000 mB = 1 bucket`).
//! - Kinetic capacity and load are measured in Kinetic Units (`KU`). A network is `overloaded`
//!   when `total_ku_load > total_ku_capacity`.
//! - All types are plain serializable state structs; simulation ticking is driven by the server.

use crate::BlockPos;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

/// Primary axis along which a kinetic component's shaft rotates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KineticAxis {
    X,
    Y,
    Z,
}

impl KineticAxis {
    /// Unit `[dx, dy, dz]` vector along this axis.
    pub const fn unit_vec(self) -> [i32; 3] {
        match self {
            Self::X => [1, 0, 0],
            Self::Y => [0, 1, 0],
            Self::Z => [0, 0, 1],
        }
    }

    /// The two axes perpendicular to `self`.
    pub const fn perpendicular(self) -> [KineticAxis; 2] {
        match self {
            Self::X => [Self::Y, Self::Z],
            Self::Y => [Self::X, Self::Z],
            Self::Z => [Self::X, Self::Y],
        }
    }
}

/// Mechanical role and connectivity rules for a block in a [`KineticNetworkGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum KineticComponentKind {
    /// Straight shaft transmitting rotation `1:1` along `axis`.
    Shaft { axis: KineticAxis },
    /// Small or large cogwheel on `axis`.
    /// - Same-size adjacent cogwheels in the plane perpendicular to `axis` mesh `1:1` (inverted).
    /// - Diagonally adjacent `small <-> large` cogwheels in that plane mesh at `2:1` / `1:2` (inverted).
    Cogwheel { axis: KineticAxis, large: bool },
    /// 90-degree gearbox redirecting rotation across orthogonal axes (`horizontal` or `all` 6 faces).
    Gearbox { vertical: bool },
    /// Toggleable shaft along `axis`; disconnects the network when `engaged == false`.
    Clutch { axis: KineticAxis, engaged: bool },
    /// Directional shaft along `axis`; inverts rotation sign (`-1.0`) when `inverted == true`.
    Gearshift { axis: KineticAxis, inverted: bool },
    /// Rotational power source (e.g. Steam Engine, Windmill Bearing, Water Wheel).
    Source {
        axis: KineticAxis,
        base_rpm: f32,
        #[serde(alias = "su_capacity")]
        ku_capacity: f32,
    },
    /// Rotational power consumer drawing `ku_impact * |rpm|` Kinetic Units.
    Consumer {
        axis: KineticAxis,
        #[serde(alias = "stress_impact")]
        ku_impact: f32,
    },
}

impl KineticComponentKind {
    /// Returns the primary shaft axis if this component has an axial connection,
    /// or `None` for omni-directional [`KineticComponentKind::Gearbox`].
    pub const fn axis(&self) -> Option<KineticAxis> {
        match *self {
            Self::Shaft { axis }
            | Self::Cogwheel { axis, .. }
            | Self::Clutch { axis, .. }
            | Self::Gearshift { axis, .. }
            | Self::Source { axis, .. }
            | Self::Consumer { axis, .. } => Some(axis),
            Self::Gearbox { .. } => None,
        }
    }

    /// Returns whether this component accepts axial shaft connections along `dir_axis`.
    pub const fn connects_along_axis(&self, dir_axis: KineticAxis) -> bool {
        match *self {
            Self::Shaft { axis }
            | Self::Cogwheel { axis, .. }
            | Self::Gearshift { axis, .. }
            | Self::Source { axis, .. }
            | Self::Consumer { axis, .. } => axis as u8 == dir_axis as u8,
            Self::Clutch { axis, engaged } => engaged && (axis as u8 == dir_axis as u8),
            Self::Gearbox { vertical } => {
                if vertical {
                    true
                } else {
                    !matches!(dir_axis, KineticAxis::Y)
                }
            }
        }
    }
}

/// A single placed mechanical block tracked by [`KineticNetworkGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KineticNode {
    pub pos: BlockPos,
    pub kind: KineticComponentKind,
    /// Solved connected-network ID (populated by [`KineticNetworkGraph::solve`]).
    #[serde(default)]
    pub network_id: Option<u32>,
    /// Solved signed rotational speed in RPM (`0.0` when unpowered, overloaded, or conflicted).
    #[serde(default)]
    pub rpm: f32,
}

/// Solved telemetry for one discrete connected kinetic network.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KineticNetworkInfo {
    pub id: u32,
    #[serde(alias = "total_su_capacity")]
    pub total_ku_capacity: f32,
    #[serde(alias = "total_su_load")]
    pub total_ku_load: f32,
    #[serde(alias = "overstressed")]
    pub overloaded: bool,
    pub speed_conflict: bool,
    pub member_positions: Vec<BlockPos>,
}

/// Discrete Create-style kinetic network graph solver.
///
/// Nodes are keyed by `(x, y, z)` in a [`BTreeMap`] for deterministic iteration and
/// reproducible simulation across saves and multiplayer sync.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KineticNetworkGraph {
    #[serde(with = "serde_node_map")]
    pub nodes: BTreeMap<(i32, i32, i32), KineticNode>,
    #[serde(default)]
    pub networks: Vec<KineticNetworkInfo>,
    /// Mechanical belt spans connecting two shaft/pulley coordinates at a `1:1` speed ratio.
    #[serde(default)]
    pub belt_links: Vec<(BlockPos, BlockPos)>,
}

mod serde_node_map {
    use super::KineticNode;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<S: Serializer>(
        map: &BTreeMap<(i32, i32, i32), KineticNode>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let list: Vec<&KineticNode> = map.values().collect();
        list.serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<(i32, i32, i32), KineticNode>, D::Error> {
        let list = Vec::<KineticNode>::deserialize(deserializer)?;
        Ok(list
            .into_iter()
            .map(|n| ((n.pos.x, n.pos.y, n.pos.z), n))
            .collect())
    }
}

impl KineticNetworkGraph {
    /// Inserts or replaces a kinetic component at `pos` and re-solves networks.
    pub fn insert_node(&mut self, pos: BlockPos, kind: KineticComponentKind) {
        self.nodes.insert(
            (pos.x, pos.y, pos.z),
            KineticNode {
                pos,
                kind,
                network_id: None,
                rpm: 0.0,
            },
        );
        self.solve();
    }

    /// Removes a kinetic component at `pos` (if present) and re-solves networks.
    pub fn remove_node(&mut self, pos: BlockPos) -> Option<KineticNode> {
        let removed = self.nodes.remove(&(pos.x, pos.y, pos.z));
        let links_before = self.belt_links.len();
        self.belt_links.retain(|(a, b)| *a != pos && *b != pos);
        if removed.is_some() || self.belt_links.len() != links_before {
            self.solve();
        }
        removed
    }

    /// Inserts or updates a node without solving; returns `true` if the node was added or changed.
    pub fn update_node_if_changed(&mut self, pos: BlockPos, kind: KineticComponentKind) -> bool {
        let key = (pos.x, pos.y, pos.z);
        if let Some(existing) = self.nodes.get_mut(&key) {
            if existing.kind == kind {
                return false;
            }
            existing.kind = kind;
            return true;
        }
        self.nodes.insert(
            key,
            KineticNode {
                pos,
                kind,
                network_id: None,
                rpm: 0.0,
            },
        );
        true
    }

    /// Registers a `1:1` belt coupling without solving; returns `true` if newly added.
    pub fn add_belt_link_unsolved(&mut self, a: BlockPos, b: BlockPos) -> bool {
        if a == b {
            return false;
        }
        let exists = self
            .belt_links
            .iter()
            .any(|(x, y)| (*x == a && *y == b) || (*x == b && *y == a));
        if !exists {
            self.belt_links.push((a, b));
            return true;
        }
        false
    }

    /// Registers a `1:1` rotational coupling between two belt endpoints and re-solves networks.
    pub fn add_belt_link(&mut self, a: BlockPos, b: BlockPos) {
        if a == b {
            return;
        }
        let exists = self
            .belt_links
            .iter()
            .any(|(x, y)| (*x == a && *y == b) || (*x == b && *y == a));
        if !exists {
            self.belt_links.push((a, b));
            self.solve();
        }
    }

    /// Removes a belt coupling between `a` and `b` and re-solves networks.
    pub fn remove_belt_link(&mut self, a: BlockPos, b: BlockPos) {
        let before = self.belt_links.len();
        self.belt_links
            .retain(|(x, y)| !((*x == a && *y == b) || (*x == b && *y == a)));
        if self.belt_links.len() != before {
            self.solve();
        }
    }

    /// Returns an immutable reference to the node at `pos`, if any.
    pub fn get_node(&self, pos: BlockPos) -> Option<&KineticNode> {
        self.nodes.get(&(pos.x, pos.y, pos.z))
    }

    /// Toggles a [`KineticComponentKind::Clutch`] at `pos` and re-solves networks.
    pub fn set_clutch_engaged(&mut self, pos: BlockPos, engaged: bool) -> bool {
        if let Some(node) = self.nodes.get_mut(&(pos.x, pos.y, pos.z)) {
            if let KineticComponentKind::Clutch {
                engaged: ref mut cur,
                ..
            } = node.kind
            {
                *cur = engaged;
                self.solve();
                return true;
            }
        }
        false
    }

    /// Toggles a [`KineticComponentKind::Gearshift`] at `pos` and re-solves networks.
    pub fn set_gearshift_inverted(&mut self, pos: BlockPos, inverted: bool) -> bool {
        if let Some(node) = self.nodes.get_mut(&(pos.x, pos.y, pos.z)) {
            if let KineticComponentKind::Gearshift {
                inverted: ref mut cur,
                ..
            } = node.kind
            {
                *cur = inverted;
                self.solve();
                return true;
            }
        }
        false
    }

    /// Toggles a [`KineticComponentKind::Gearbox`] between horizontal (`X/Z`) and vertical (`X/Y/Z`)
    /// modes at `pos` and re-solves networks.
    pub fn set_gearbox_vertical(&mut self, pos: BlockPos, vertical: bool) -> bool {
        if let Some(node) = self.nodes.get_mut(&(pos.x, pos.y, pos.z)) {
            if let KineticComponentKind::Gearbox {
                vertical: ref mut cur,
            } = node.kind
            {
                *cur = vertical;
                self.solve();
                return true;
            }
        }
        false
    }

    /// Propagates connected components, gear ratios, speed/direction conflicts, and KU load.
    pub fn solve(&mut self) {
        self.networks.clear();
        for node in self.nodes.values_mut() {
            node.network_id = None;
            node.rpm = 0.0;
        }

        let keys: Vec<(i32, i32, i32)> = self.nodes.keys().copied().collect();
        let mut next_net_id = 1_u32;

        for start_key in keys {
            if self
                .nodes
                .get(&start_key)
                .and_then(|n| n.network_id)
                .is_some()
            {
                continue;
            }

            let net_id = next_net_id;
            next_net_id += 1;

            let mut members = Vec::new();
            let mut queue = VecDeque::new();
            let mut rel_speed: BTreeMap<(i32, i32, i32), f32> = BTreeMap::new();
            let mut conflict = false;

            if let Some(n) = self.nodes.get_mut(&start_key) {
                n.network_id = Some(net_id);
            }
            rel_speed.insert(start_key, 1.0);
            queue.push_back(start_key);
            members.push(start_key);

            while let Some(cur_key) = queue.pop_front() {
                let cur_factor = rel_speed[&cur_key];
                let neighbors = self.connected_neighbors(cur_key);
                for (n_key, ratio) in neighbors {
                    let expected = cur_factor * ratio;
                    if let Some(&prev) = rel_speed.get(&n_key) {
                        if (prev - expected).abs() > 1e-3 {
                            conflict = true;
                        }
                        continue;
                    }
                    if let Some(n) = self.nodes.get_mut(&n_key) {
                        n.network_id = Some(net_id);
                    }
                    rel_speed.insert(n_key, expected);
                    queue.push_back(n_key);
                    members.push(n_key);
                }
            }

            // Determine base RPM from sources in this connected component.
            let mut total_ku_capacity = 0.0_f32;
            let mut base_rpm_opt: Option<f32> = None;

            for &m_key in &members {
                if let Some(node) = self.nodes.get(&m_key) {
                    if let KineticComponentKind::Source {
                        base_rpm,
                        ku_capacity,
                        ..
                    } = node.kind
                    {
                        if ku_capacity > 0.0 && base_rpm.abs() > 1e-4 {
                            total_ku_capacity += ku_capacity;
                            let factor = rel_speed[&m_key];
                            // Normalize source RPM back to the root node's reference frame.
                            let implied_root_rpm = base_rpm / factor;
                            if let Some(existing_root) = base_rpm_opt {
                                if (existing_root - implied_root_rpm).abs() > 0.05 {
                                    conflict = true;
                                }
                            } else {
                                base_rpm_opt = Some(implied_root_rpm);
                            }
                        }
                    }
                }
            }

            let root_rpm = if conflict {
                0.0
            } else {
                base_rpm_opt.unwrap_or(0.0)
            };

            let mut total_ku_load = 0.0_f32;
            for &m_key in &members {
                if let Some(node) = self.nodes.get(&m_key) {
                    if let KineticComponentKind::Consumer { ku_impact, .. } = node.kind {
                        let node_rpm = (root_rpm * rel_speed[&m_key]).abs();
                        total_ku_load += ku_impact.max(0.0) * node_rpm;
                    }
                }
            }

            let overloaded = total_ku_load > total_ku_capacity + 1e-4;
            if !conflict && !overloaded && root_rpm.abs() > 1e-4 {
                for &m_key in &members {
                    if let Some(node) = self.nodes.get_mut(&m_key) {
                        node.rpm = root_rpm * rel_speed[&m_key];
                    }
                }
            }

            let member_positions = members
                .into_iter()
                .filter_map(|k| self.nodes.get(&k).map(|n| n.pos))
                .collect();
            self.networks.push(KineticNetworkInfo {
                id: net_id,
                total_ku_capacity,
                total_ku_load,
                overloaded,
                speed_conflict: conflict,
                member_positions,
            });
        }
    }

    /// Computes all valid mechanical neighbor keys and signed speed ratios from `key`.
    fn connected_neighbors(&self, key: (i32, i32, i32)) -> Vec<((i32, i32, i32), f32)> {
        let mut out = Vec::new();
        let Some(cur) = self.nodes.get(&key) else {
            return out;
        };

        // 1. Axial shaft connections along permitted axes.
        let axes = [KineticAxis::X, KineticAxis::Y, KineticAxis::Z];
        for axis in axes {
            if !cur.kind.connects_along_axis(axis) {
                continue;
            }
            let [dx, dy, dz] = axis.unit_vec();
            for sign in [-1, 1] {
                let n_key = (key.0 + dx * sign, key.1 + dy * sign, key.2 + dz * sign);
                if let Some(nb) = self.nodes.get(&n_key) {
                    if nb.kind.connects_along_axis(axis) {
                        let mut ratio = 1.0_f32;
                        // Invert only on the +axis face of a Gearshift so traversing
                        // through it in either direction flips rotation exactly once.
                        if sign > 0
                            && matches!(
                                cur.kind,
                                KineticComponentKind::Gearshift { inverted: true, .. }
                            )
                        {
                            ratio *= -1.0;
                        }
                        if sign < 0
                            && matches!(
                                nb.kind,
                                KineticComponentKind::Gearshift { inverted: true, .. }
                            )
                        {
                            ratio *= -1.0;
                        }
                        out.push((n_key, ratio));
                    }
                }
            }
        }

        // 2. Cogwheel meshing (in-plane 1:1 and diagonal small<->large 2:1 / 1:2).
        if let KineticComponentKind::Cogwheel { axis, large } = cur.kind {
            let [p1, p2] = axis.perpendicular();
            let v1 = p1.unit_vec();
            let v2 = p2.unit_vec();

            // Same-size adjacent cogwheels in the perpendicular plane: 1:1, flipped sign.
            for v in [v1, v2] {
                for sign in [-1, 1] {
                    let n_key = (
                        key.0 + v[0] * sign,
                        key.1 + v[1] * sign,
                        key.2 + v[2] * sign,
                    );
                    if let Some(nb) = self.nodes.get(&n_key) {
                        if let KineticComponentKind::Cogwheel {
                            axis: nb_axis,
                            large: nb_large,
                        } = nb.kind
                        {
                            if nb_axis == axis && nb_large == large {
                                out.push((n_key, -1.0));
                            }
                        }
                    }
                }
            }

            // Diagonal small <-> large cogwheels in the perpendicular plane: 2:1 or 1:2, flipped sign.
            for s1 in [-1, 1] {
                for s2 in [-1, 1] {
                    let n_key = (
                        key.0 + v1[0] * s1 + v2[0] * s2,
                        key.1 + v1[1] * s1 + v2[1] * s2,
                        key.2 + v1[2] * s1 + v2[2] * s2,
                    );
                    if let Some(nb) = self.nodes.get(&n_key) {
                        if let KineticComponentKind::Cogwheel {
                            axis: nb_axis,
                            large: nb_large,
                        } = nb.kind
                        {
                            if nb_axis == axis && nb_large != large {
                                let ratio = if large && !nb_large { -2.0 } else { -0.5 };
                                out.push((n_key, ratio));
                            }
                        }
                    }
                }
            }
        }

        // 3. Mechanical belt 1:1 links between aligned shafts.
        let cur_pos = BlockPos {
            x: key.0,
            y: key.1,
            z: key.2,
        };
        for (a, b) in &self.belt_links {
            let other = if *a == cur_pos {
                Some(*b)
            } else if *b == cur_pos {
                Some(*a)
            } else {
                None
            };
            if let Some(op) = other {
                let n_key = (op.x, op.y, op.z);
                if self.nodes.contains_key(&n_key) {
                    out.push((n_key, 1.0));
                }
            }
        }

        out
    }

    /// Aggregates a global [`KineticGridSummary`] across all solved networks.
    pub fn summary(&self, generated_watts: f32) -> KineticGridSummary {
        let total_ku_capacity = self.networks.iter().map(|n| n.total_ku_capacity).sum();
        let total_ku_load = self.networks.iter().map(|n| n.total_ku_load).sum();
        let overloaded = self
            .networks
            .iter()
            .any(|n| n.overloaded || n.speed_conflict);
        KineticGridSummary {
            total_ku_capacity,
            total_ku_load,
            overloaded,
            generated_watts,
        }
    }
}

/// A placed steam boiler that burns fuel and boils water to supply rotational kinetic energy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteamBoiler {
    /// Unique instance identifier for this boiler.
    pub id: String,
    /// World block coordinates where the boiler is placed.
    pub pos: BlockPos,
    /// Remaining burn time of the current fuel charge, in simulation ticks.
    pub fuel_ticks_remaining: u32,
    /// Current internal water reserve in millibuckets (`mB`).
    pub water_mb: f32,
    /// Maximum internal water capacity in millibuckets (`mB`).
    pub max_water_mb: f32,
    /// Nominal rotational speed supplied when active and fueled, in revolutions per minute (RPM).
    pub base_rpm: f32,
    /// Kinetic Unit (KU) capacity contributed to the connected kinetic grid when active.
    #[serde(alias = "base_su_capacity")]
    pub base_ku_capacity: f32,
    /// Whether the boiler is currently enabled and producing kinetic power.
    pub active: bool,
}

impl SteamBoiler {
    /// Creates a new active [`SteamBoiler`] at `pos` with default starter fuel (24,000 ticks),
    /// half-full water tank (4,000 / 8,000 mB), 64 RPM, and 1,024 KU capacity.
    pub fn new(id: impl Into<String>, pos: BlockPos) -> Self {
        Self {
            id: id.into(),
            pos,
            fuel_ticks_remaining: 24_000,
            water_mb: 4_000.0,
            max_water_mb: 8_000.0,
            base_rpm: 64.0,
            base_ku_capacity: 1_024.0,
            active: true,
        }
    }

    /// Consumes 1 tick of fuel and 0.25 mB of water when active and fueled.
    pub fn tick_consume(&mut self) {
        if self.active && self.fuel_ticks_remaining > 0 && self.water_mb >= 0.25 {
            self.fuel_ticks_remaining -= 1;
            self.water_mb = (self.water_mb - 0.25).max(0.0);
        }
    }

    /// Returns `(rpm, ku_capacity)` contributed by this boiler + steam engine.
    pub fn evaluate(&self, thermal_bonus: f32) -> (f32, f32) {
        if !self.active || self.fuel_ticks_remaining == 0 || self.water_mb < 1.0 {
            return (0.0, 0.0);
        }
        (
            self.base_rpm,
            self.base_ku_capacity * (1.0 + thermal_bonus.max(0.0)),
        )
    }
}

/// A Windmill Bearing that converts attached sail blocks and local wind
/// exposure into rotational speed (RPM) and Kinetic Unit (KU) capacity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindmillBearing {
    pub id: String,
    pub pos: BlockPos,
    pub axis: KineticAxis,
    /// Number of attached wool/sail blocks (`8..=128` active range).
    pub sail_count: u16,
    pub active: bool,
    /// Assembled contraption blocks `(dx, dy, dz, block_id)` relative to `pos` while spinning.
    #[serde(default)]
    pub assembled_blocks: Vec<(i32, i32, i32, u16)>,
}

impl WindmillBearing {
    pub fn new(id: impl Into<String>, pos: BlockPos, axis: KineticAxis, sail_count: u16) -> Self {
        Self {
            id: id.into(),
            pos,
            axis,
            sail_count: sail_count.min(128),
            active: true,
            assembled_blocks: Vec::new(),
        }
    }

    /// Evaluates `(rpm, ku_capacity)` given sky exposure, force-field wind shielding,
    /// and weather wind multiplier (`1.0` clear, `1.25` rain/snow, `1.55+` storm).
    pub fn evaluate(
        &self,
        has_sky_access: bool,
        wind_shielded: bool,
        weather_wind_mult: f32,
    ) -> (f32, f32) {
        if !self.active || self.sail_count < 8 || !has_sky_access || wind_shielded {
            return (0.0, 0.0);
        }
        let sails = self.sail_count.min(128) as f32;
        let wind = weather_wind_mult.max(0.25);
        let (axis_rpm_mult, ku_per_sail) = match self.axis {
            // Horizontal / carousel windmills capture omnidirectional wind with higher torque.
            KineticAxis::Y => (0.85_f32, 38.4_f32),
            // Vertical tower / post windmills spin faster per sail.
            KineticAxis::X | KineticAxis::Z => (1.0_f32, 32.0_f32),
        };
        let base_rpm = ((8.0 + (sails / 8.0) * 3.0) * axis_rpm_mult).min(64.0);
        let rpm = (base_rpm * wind).min(128.0);
        let ku_capacity = sails * ku_per_sail * wind;
        (rpm, ku_capacity)
    }
}

/// A Create-style Water Wheel driven by adjacent flowing river or water blocks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterWheel {
    pub id: String,
    pub pos: BlockPos,
    pub axis: KineticAxis,
    pub large: bool,
    /// Number of adjacent flowing water sides (`0..=4`) driving the wheel.
    pub flowing_sides: u8,
    pub active: bool,
}

impl WaterWheel {
    pub fn new(
        id: impl Into<String>,
        pos: BlockPos,
        axis: KineticAxis,
        large: bool,
        flowing_sides: u8,
    ) -> Self {
        Self {
            id: id.into(),
            pos,
            axis,
            large,
            flowing_sides: flowing_sides.min(4),
            active: true,
        }
    }

    /// Returns `(rpm, ku_capacity)` produced by this water wheel.
    pub fn evaluate(&self) -> (f32, f32) {
        if !self.active || self.flowing_sides == 0 {
            return (0.0, 0.0);
        }
        let rpm = if self.large { 4.0 } else { 8.0 };
        let ku_per_side = if self.large { 128.0 } else { 64.0 };
        let ku_capacity = (self.flowing_sides.min(4) as f32) * ku_per_side;
        (rpm, ku_capacity)
    }
}

/// A kinetic-to-electrical dynamo that consumes Kinetic Units (KU) to generate watts.
fn default_dynamo_tier() -> u8 {
    1
}

fn default_dynamo_axis() -> KineticAxis {
    KineticAxis::Z
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KineticDynamo {
    /// Unique instance identifier for this dynamo.
    pub id: String,
    /// World block coordinates where the dynamo is placed (anchor min-corner for T2 2×2×2).
    pub pos: BlockPos,
    /// Content definition ID (e.g., `"aetherwork:copper_dynamo"`).
    pub def_id: String,
    /// Tier number (`1` = basic 1×1×1, `2` = industrial 2×2×2, `3+` = future multiblock).
    #[serde(default = "default_dynamo_tier")]
    pub tier: u8,
    /// Shaft axis along which this dynamo connects to the kinetic network.
    #[serde(default = "default_dynamo_axis")]
    pub axis: KineticAxis,
    /// Desired operating speed in RPM used to compute KU load and target output.
    pub target_rpm: f32,
    /// Kinetic Units consumed per 1 RPM of operation.
    #[serde(alias = "stress_per_rpm")]
    pub ku_per_rpm: f32,
    /// Electrical power generated per 1 RPM of operation, in watts.
    pub watts_per_rpm: f32,
    /// Maximum electrical output cap in watts (`0.0` = uncapped for legacy definitions).
    #[serde(default)]
    pub max_watts: f32,
    /// Whether the dynamo is currently enabled and drawing load from the grid.
    pub active: bool,
    /// Instantaneous electrical output from the most recent grid evaluation, in watts.
    pub current_watts: f32,
}

impl KineticDynamo {
    /// Creates a new active [`KineticDynamo`] (T1 default) at `pos` with clamped non-negative parameters.
    ///
    /// `ku_per_rpm` is floored at `0.1` to prevent zero-load or division-by-zero edge cases
    /// in grid load calculations.
    pub fn new(
        id: impl Into<String>,
        pos: BlockPos,
        def_id: impl Into<String>,
        target_rpm: f32,
        ku_per_rpm: f32,
        watts_per_rpm: f32,
    ) -> Self {
        Self {
            id: id.into(),
            pos,
            def_id: def_id.into(),
            tier: 1,
            axis: KineticAxis::Z,
            target_rpm: target_rpm.max(0.0),
            // Floor ku_per_rpm at 0.1 so dynamos always represent a non-zero mechanical load.
            ku_per_rpm: ku_per_rpm.max(0.1),
            watts_per_rpm: watts_per_rpm.max(0.0),
            max_watts: 600.0,
            active: true,
            current_watts: 0.0,
        }
    }

    /// Creates a T2 Industrial Dynamo (2×2×2 footprint, up to 6,000 W output).
    pub fn new_t2(id: impl Into<String>, pos: BlockPos, axis: KineticAxis) -> Self {
        Self {
            id: id.into(),
            pos,
            def_id: "aetherwork:kinetic_dynamo_t2".into(),
            tier: 2,
            axis,
            target_rpm: 128.0,
            ku_per_rpm: 12.0,
            watts_per_rpm: 32.0,
            max_watts: 6_000.0,
            active: true,
            current_watts: 0.0,
        }
    }

    /// Opposite axial end block aligned with `self.pos` (equals `self.pos` on T1).
    #[inline]
    pub fn far_axle_pos(&self) -> BlockPos {
        if self.tier < 2 {
            return self.pos;
        }
        match self.axis {
            KineticAxis::X => BlockPos {
                x: self.pos.x + 1,
                y: self.pos.y,
                z: self.pos.z,
            },
            KineticAxis::Z => BlockPos {
                x: self.pos.x,
                y: self.pos.y,
                z: self.pos.z + 1,
            },
            KineticAxis::Y => BlockPos {
                x: self.pos.x,
                y: self.pos.y + 1,
                z: self.pos.z,
            },
        }
    }

    /// All world blocks occupied by this dynamo (`1` block for T1, `2×2×2` = 8 blocks for T2).
    pub fn footprint_blocks(&self) -> Vec<BlockPos> {
        if self.tier >= 2 {
            let mut blocks = Vec::with_capacity(8);
            for dy in 0..=1 {
                for dz in 0..=1 {
                    for dx in 0..=1 {
                        blocks.push(BlockPos {
                            x: self.pos.x + dx,
                            y: self.pos.y + dy,
                            z: self.pos.z + dz,
                        });
                    }
                }
            }
            blocks
        } else {
            vec![self.pos]
        }
    }

    /// True if `pos` is any block belonging to this dynamo's footprint.
    #[inline]
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        if self.tier < 2 {
            pos == self.pos
        } else {
            pos.x >= self.pos.x
                && pos.x <= self.pos.x + 1
                && pos.y >= self.pos.y
                && pos.y <= self.pos.y + 1
                && pos.z >= self.pos.z
                && pos.z <= self.pos.z + 1
        }
    }
}

/// Aggregated telemetry snapshot of a kinetic power network after a simulation tick.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct KineticGridSummary {
    /// Sum of Kinetic Unit capacity provided by all active kinetic sources (e.g., boilers).
    #[serde(alias = "total_su_capacity")]
    pub total_ku_capacity: f32,
    /// Sum of Kinetic Unit demand across all active kinetic consumers (e.g., dynamos).
    #[serde(alias = "total_su_load")]
    pub total_ku_load: f32,
    /// `true` if `total_ku_load` exceeds `total_ku_capacity`, stalling or halting consumers.
    #[serde(alias = "overstressed")]
    pub overloaded: bool,
    /// Total electrical power currently produced across all dynamos on the grid, in watts.
    pub generated_watts: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaft_and_cogwheel_propagate_and_step_up_rpm() {
        let mut graph = KineticNetworkGraph::default();
        // Source at (0,0,0) -> Large cog at (1,0,0) -> Diagonal small cog at (1,1,1) -> Consumer at (2,1,1)
        graph.insert_node(
            BlockPos { x: 0, y: 0, z: 0 },
            KineticComponentKind::Source {
                axis: KineticAxis::X,
                base_rpm: 32.0,
                ku_capacity: 512.0,
            },
        );
        graph.insert_node(
            BlockPos { x: 1, y: 0, z: 0 },
            KineticComponentKind::Cogwheel {
                axis: KineticAxis::X,
                large: true,
            },
        );
        graph.insert_node(
            BlockPos { x: 1, y: 1, z: 1 },
            KineticComponentKind::Cogwheel {
                axis: KineticAxis::X,
                large: false,
            },
        );
        graph.insert_node(
            BlockPos { x: 2, y: 1, z: 1 },
            KineticComponentKind::Consumer {
                axis: KineticAxis::X,
                ku_impact: 4.0,
            },
        );

        let consumer = graph.get_node(BlockPos { x: 2, y: 1, z: 1 }).unwrap();
        // Large -> Small doubles RPM and inverts sign: 32.0 * -2.0 = -64.0 RPM.
        assert!((consumer.rpm - (-64.0)).abs() < 1e-3);
        let net = &graph.networks[0];
        assert!(!net.overloaded);
        assert!(!net.speed_conflict);
        assert!((net.total_ku_load - 256.0).abs() < 1e-3);
    }

    #[test]
    fn overloaded_network_stalls_to_zero_rpm() {
        let mut graph = KineticNetworkGraph::default();
        graph.insert_node(
            BlockPos { x: 0, y: 0, z: 0 },
            KineticComponentKind::Source {
                axis: KineticAxis::Z,
                base_rpm: 64.0,
                ku_capacity: 128.0,
            },
        );
        graph.insert_node(
            BlockPos { x: 0, y: 0, z: 1 },
            KineticComponentKind::Consumer {
                axis: KineticAxis::Z,
                ku_impact: 4.0, // 64 * 4 = 256 KU > 128 KU capacity
            },
        );

        assert!(graph.networks[0].overloaded);
        assert_eq!(
            graph.get_node(BlockPos { x: 0, y: 0, z: 1 }).unwrap().rpm,
            0.0
        );
    }

    #[test]
    fn clutch_disconnects_and_gearshift_reverses_rotation() {
        let mut graph = KineticNetworkGraph::default();
        graph.insert_node(
            BlockPos { x: 0, y: 0, z: 0 },
            KineticComponentKind::Source {
                axis: KineticAxis::X,
                base_rpm: 16.0,
                ku_capacity: 256.0,
            },
        );
        graph.insert_node(
            BlockPos { x: 1, y: 0, z: 0 },
            KineticComponentKind::Clutch {
                axis: KineticAxis::X,
                engaged: false,
            },
        );
        graph.insert_node(
            BlockPos { x: 2, y: 0, z: 0 },
            KineticComponentKind::Gearshift {
                axis: KineticAxis::X,
                inverted: true,
            },
        );
        graph.insert_node(
            BlockPos { x: 3, y: 0, z: 0 },
            KineticComponentKind::Shaft {
                axis: KineticAxis::X,
            },
        );

        // Disengaged clutch isolates shaft at (3,0,0) -> 0 RPM.
        assert_eq!(
            graph.get_node(BlockPos { x: 3, y: 0, z: 0 }).unwrap().rpm,
            0.0
        );

        // Engaging clutch propagates and Gearshift inverts 16.0 -> -16.0 RPM.
        assert!(graph.set_clutch_engaged(BlockPos { x: 1, y: 0, z: 0 }, true));
        assert!(
            (graph.get_node(BlockPos { x: 3, y: 0, z: 0 }).unwrap().rpm - (-16.0)).abs() < 1e-3
        );
    }

    #[test]
    fn opposing_sources_trigger_speed_conflict_stall() {
        let mut graph = KineticNetworkGraph::default();
        graph.insert_node(
            BlockPos { x: 0, y: 0, z: 0 },
            KineticComponentKind::Source {
                axis: KineticAxis::X,
                base_rpm: 32.0,
                ku_capacity: 256.0,
            },
        );
        graph.insert_node(
            BlockPos { x: 1, y: 0, z: 0 },
            KineticComponentKind::Shaft {
                axis: KineticAxis::X,
            },
        );
        graph.insert_node(
            BlockPos { x: 2, y: 0, z: 0 },
            KineticComponentKind::Source {
                axis: KineticAxis::X,
                base_rpm: -32.0,
                ku_capacity: 256.0,
            },
        );

        assert!(graph.networks[0].speed_conflict);
        assert_eq!(
            graph.get_node(BlockPos { x: 1, y: 0, z: 0 }).unwrap().rpm,
            0.0
        );
    }

    #[test]
    fn windmill_and_water_wheel_evaluate_environmental_conditions() {
        let wm_small =
            WindmillBearing::new("wm1", BlockPos { x: 0, y: 80, z: 0 }, KineticAxis::Z, 4);
        assert_eq!(wm_small.evaluate(true, false, 1.0), (0.0, 0.0));

        let wm = WindmillBearing::new("wm2", BlockPos { x: 0, y: 80, z: 0 }, KineticAxis::Z, 32);
        assert_eq!(wm.evaluate(false, false, 1.0), (0.0, 0.0)); // no sky access
        assert_eq!(wm.evaluate(true, true, 1.0), (0.0, 0.0)); // shielded by force field
        let (clear_rpm, clear_ku) = wm.evaluate(true, false, 1.0);
        let (storm_rpm, storm_ku) = wm.evaluate(true, false, 1.55);
        assert!(clear_rpm > 0.0 && clear_ku > 0.0);
        assert!(storm_rpm > clear_rpm && storm_ku > clear_ku);

        let wheel_small = WaterWheel::new(
            "ww1",
            BlockPos { x: 5, y: 64, z: 5 },
            KineticAxis::X,
            false,
            3,
        );
        assert_eq!(wheel_small.evaluate(), (8.0, 192.0));
        let wheel_large = WaterWheel::new(
            "ww2",
            BlockPos { x: 8, y: 64, z: 5 },
            KineticAxis::X,
            true,
            4,
        );
        assert_eq!(wheel_large.evaluate(), (4.0, 512.0));
    }

    #[test]
    fn mechanical_belt_couples_rotation_and_transports_items() {
        let mut graph = KineticNetworkGraph::default();
        let start = BlockPos { x: 0, y: 10, z: 0 };
        let end = BlockPos { x: 4, y: 10, z: 0 };
        graph.insert_node(
            start,
            KineticComponentKind::Source {
                axis: KineticAxis::Z,
                base_rpm: 32.0,
                ku_capacity: 256.0,
            },
        );
        graph.insert_node(
            end,
            KineticComponentKind::Shaft {
                axis: KineticAxis::Z,
            },
        );
        graph.add_belt_link(start, end);
        assert_eq!(graph.get_node(end).unwrap().rpm, 32.0);

        let mut belt = MechanicalBelt::new("belt1", start, end, KineticAxis::Z);
        assert!(belt.try_insert("aetherwork:copper_ingot", 2, false));
        let rpm = graph.get_node(start).unwrap().rpm;
        for _ in 0..50 {
            belt.tick(rpm, 0.1);
        }
        let popped = belt.take_ready(true);
        assert_eq!(popped, Some(("aetherwork:copper_ingot".to_string(), 2)));
    }

    #[test]
    fn kinetic_machines_process_recipes_when_powered() {
        let mut press = KineticMachine::new(
            "press1",
            BlockPos { x: 2, y: 10, z: 0 },
            KineticAxis::Z,
            KineticMachineKind::Press,
        );
        assert!(press.try_insert_input("aetherwork:copper_ingot", 1));
        assert!(!press.tick(0.0, 1.0));
        let mut completed = false;
        for _ in 0..10 {
            if press.tick(32.0, 0.5) {
                completed = true;
                break;
            }
        }
        assert!(completed);
        assert_eq!(
            press.output_item,
            Some(("aetherwork:copper_sheet".to_string(), 1))
        );

        let mut saw = KineticMachine::new(
            "saw1",
            BlockPos { x: 3, y: 10, z: 0 },
            KineticAxis::Z,
            KineticMachineKind::Saw,
        );
        assert!(saw.try_insert_input("aetherwork:timber_log", 1));
        for _ in 0..10 {
            if saw.tick(32.0, 0.5) {
                break;
            }
        }
        assert_eq!(
            saw.output_item,
            Some(("aetherwork:timber_plank".to_string(), 4))
        );
    }
}

/// An item stack riding along a [`MechanicalBelt`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeltItem {
    pub item_id: String,
    pub count: u32,
    /// Normalized position along `[0.0, 1.0]` from `start` to `end`.
    pub progress: f32,
}

/// A Create-style mechanical belt spanning between two aligned shaft endpoints.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanicalBelt {
    pub id: String,
    pub start: BlockPos,
    pub end: BlockPos,
    pub axis: KineticAxis,
    pub items: Vec<BeltItem>,
    pub max_items: usize,
    #[serde(default)]
    pub reversed: bool,
}

impl MechanicalBelt {
    /// Creates an empty [`MechanicalBelt`] between `start` and `end`.
    pub fn new(id: impl Into<String>, start: BlockPos, end: BlockPos, axis: KineticAxis) -> Self {
        Self {
            id: id.into(),
            start,
            end,
            axis,
            items: Vec::new(),
            max_items: 4,
            reversed: false,
        }
    }

    /// Returns the signed RPM after applying this belt's [`Self::reversed`] flow toggle.
    #[inline]
    pub fn effective_rpm(&self, raw_rpm: f32) -> f32 {
        if self.reversed {
            -raw_rpm
        } else {
            raw_rpm
        }
    }

    /// Length of the belt span in blocks (clamped to `>= 1.0`).
    pub fn span_blocks(&self) -> f32 {
        let dx = (self.end.x - self.start.x).abs();
        let dy = (self.end.y - self.start.y).abs();
        let dz = (self.end.z - self.start.z).abs();
        (dx + dy + dz).max(1) as f32
    }

    /// Returns `true` if `pos` lies on the straight segment between `start` and `end`.
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        let (min_x, max_x) = (self.start.x.min(self.end.x), self.start.x.max(self.end.x));
        let (min_y, max_y) = (self.start.y.min(self.end.y), self.start.y.max(self.end.y));
        let (min_z, max_z) = (self.start.z.min(self.end.z), self.start.z.max(self.end.z));
        if pos.x < min_x
            || pos.x > max_x
            || pos.y < min_y
            || pos.y > max_y
            || pos.z < min_z
            || pos.z > max_z
        {
            return false;
        }
        let dx_s = (self.end.x - self.start.x) as i64;
        let dy_s = (self.end.y - self.start.y) as i64;
        let dz_s = (self.end.z - self.start.z) as i64;
        let dx_p = (pos.x - self.start.x) as i64;
        let dy_p = (pos.y - self.start.y) as i64;
        let dz_p = (pos.z - self.start.z) as i64;
        (dx_p * dy_s == dy_p * dx_s) && (dx_p * dz_s == dz_p * dx_s) && (dy_p * dz_s == dz_p * dy_s)
    }

    /// Inserts an item stack at `start` (`at_end == false`) or `end` (`at_end == true`) if space allows.
    pub fn try_insert(&mut self, item_id: impl Into<String>, count: u32, at_end: bool) -> bool {
        let target_p = if at_end { 1.0_f32 } else { 0.0_f32 };
        self.try_insert_progress(item_id, count, target_p)
    }

    /// Inserts an item stack at the belt position closest to `pos` if space allows.
    pub fn try_insert_at(&mut self, item_id: impl Into<String>, count: u32, pos: BlockPos) -> bool {
        let span = self.span_blocks();
        let d = (pos.x - self.start.x).abs()
            + (pos.y - self.start.y).abs()
            + (pos.z - self.start.z).abs();
        let target_p = (d as f32 / span).clamp(0.0, 1.0);
        self.try_insert_progress(item_id, count, target_p)
    }

    /// Minimum progress spacing between consecutive items on this belt.
    #[inline]
    pub fn min_item_spacing(&self) -> f32 {
        (0.55 / self.span_blocks()).clamp(0.08, 0.22)
    }

    /// Attempts to insert an item stack at normalized belt progress `target_p` using `self.max_items`.
    pub fn try_insert_progress(
        &mut self,
        item_id: impl Into<String>,
        count: u32,
        target_p: f32,
    ) -> bool {
        self.try_insert_progress_with_cap(item_id, count, target_p, self.max_items)
    }

    /// Inserts a processed machine output item onto the belt, allowing 1 extra slot above
    /// `max_items` so a full belt never deadlocks a machine trying to release its output.
    pub fn try_insert_machine_output(
        &mut self,
        item_id: impl Into<String>,
        count: u32,
        target_p: f32,
    ) -> bool {
        self.try_insert_progress_with_cap(
            item_id,
            count,
            target_p,
            self.max_items.saturating_add(1),
        )
    }

    fn try_insert_progress_with_cap(
        &mut self,
        item_id: impl Into<String>,
        count: u32,
        target_p: f32,
        cap: usize,
    ) -> bool {
        if count == 0 || self.items.len() >= cap {
            return false;
        }
        let min_gap = self.min_item_spacing();
        if self
            .items
            .iter()
            .any(|it| (it.progress - target_p).abs() < min_gap)
        {
            return false;
        }
        self.items.push(BeltItem {
            item_id: item_id.into(),
            count,
            progress: target_p,
        });
        true
    }

    /// Advances all items on the belt at a speed proportional to signed `rpm`.
    pub fn tick(&mut self, rpm: f32, dt_sec: f32) {
        self.tick_with_holds(rpm, dt_sec, &[]);
    }

    /// Advances items along the belt while queuing behind leading items (preserving
    /// [`Self::min_item_spacing`]) and pausing items that reach any busy-machine `hold_p`.
    pub fn tick_with_holds(&mut self, rpm: f32, dt_sec: f32, hold_positions: &[f32]) {
        let rpm = self.effective_rpm(rpm);
        if !rpm.is_finite() || !dt_sec.is_finite() || rpm.abs() <= 1e-4 || self.items.is_empty() {
            return;
        }
        let span = self.span_blocks();
        let blocks_per_sec = (rpm / 16.0) * 0.75;
        let delta = (blocks_per_sec * dt_sec) / span;
        if !delta.is_finite() {
            return;
        }
        let forward = delta >= 0.0;
        let min_gap = self.min_item_spacing();

        // Process items from front to back along travel direction so trailing items queue cleanly.
        let mut order: Vec<usize> = (0..self.items.len()).collect();
        order.sort_by(|&a, &b| {
            if forward {
                self.items[b]
                    .progress
                    .partial_cmp(&self.items[a].progress)
                    .unwrap_or(std::cmp::Ordering::Equal)
            } else {
                self.items[a]
                    .progress
                    .partial_cmp(&self.items[b].progress)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        });

        let mut prev_front_p: Option<f32> = None;
        for idx in order {
            let raw_old = self.items[idx].progress;
            let old_p = if raw_old.is_finite() { raw_old } else { 0.0 };
            let mut next_p = (old_p + delta).clamp(0.0, 1.0);

            for &hold_p in hold_positions {
                if forward {
                    if old_p <= hold_p + 1e-4 && next_p > hold_p {
                        next_p = hold_p;
                    }
                } else if old_p >= hold_p - 1e-4 && next_p < hold_p {
                    next_p = hold_p;
                }
            }

            if let Some(front_p) = prev_front_p {
                if forward {
                    let limit = (front_p - min_gap).max(0.0);
                    if old_p <= limit + 1e-4 {
                        next_p = next_p.min(limit);
                    } else {
                        next_p = old_p;
                    }
                } else {
                    let limit = (front_p + min_gap).min(1.0);
                    if old_p >= limit - 1e-4 {
                        next_p = next_p.max(limit);
                    } else {
                        next_p = old_p;
                    }
                }
            }

            self.items[idx].progress = next_p;
            prev_front_p = Some(next_p);
        }
    }

    /// Extracts an item that has reached the target end (`1.0` when `forward`, `0.0` otherwise).
    pub fn take_ready(&mut self, forward: bool) -> Option<(String, u32)> {
        let idx = self.items.iter().position(|it| {
            if forward {
                it.progress >= 0.99
            } else {
                it.progress <= 0.01
            }
        })?;
        let removed = self.items.remove(idx);
        Some((removed.item_id, removed.count))
    }
}

/// Vertical conveyor lift column with configurable height (`2..=20` blocks),
/// height-scaled KU consumption, and spanner-reversible vertical flow (`upward`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConveyorLift {
    pub id: String,
    pub base: BlockPos,
    pub height: u8,
    pub upward: bool,
    pub items: Vec<BeltItem>,
    pub max_items: usize,
}

impl ConveyorLift {
    pub const MIN_HEIGHT: u8 = 2;
    pub const MAX_HEIGHT: u8 = 20;

    /// Creates a new [`ConveyorLift`] anchored at `base` with clamped `height` (`2..=20`).
    pub fn new(id: impl Into<String>, base: BlockPos, height: u8) -> Self {
        let clamped = height.clamp(Self::MIN_HEIGHT, Self::MAX_HEIGHT);
        Self {
            id: id.into(),
            base,
            height: clamped,
            upward: true,
            items: Vec::new(),
            max_items: ((clamped as usize) * 2).clamp(4, 16),
        }
    }

    /// Top block coordinate of this lift column.
    #[inline]
    pub fn top(&self) -> BlockPos {
        BlockPos {
            x: self.base.x,
            y: self.base.y + (self.height as i32) - 1,
            z: self.base.z,
        }
    }

    /// Entry block coordinate (`base` when moving upward, `top` when moving downward).
    #[inline]
    pub fn entry_pos(&self) -> BlockPos {
        if self.upward {
            self.base
        } else {
            self.top()
        }
    }

    /// Exit block coordinate (`top` when moving upward, `base` when moving downward).
    #[inline]
    pub fn exit_pos(&self) -> BlockPos {
        if self.upward {
            self.top()
        } else {
            self.base
        }
    }

    /// Returns `true` if `pos` lies anywhere inside this vertical lift column.
    #[inline]
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        pos.x == self.base.x
            && pos.z == self.base.z
            && pos.y >= self.base.y
            && pos.y < self.base.y + (self.height as i32)
    }

    /// KU impact per RPM consumed from the kinetic network, scaling linearly with lift height.
    #[inline]
    pub fn ku_impact(&self) -> f32 {
        1.0 + (self.height as f32) * 0.4
    }

    /// Updates lift height (`2..=20`) and adjusts item capacity accordingly.
    pub fn set_height(&mut self, height: u8) {
        let clamped = height.clamp(Self::MIN_HEIGHT, Self::MAX_HEIGHT);
        self.height = clamped;
        self.max_items = ((clamped as usize) * 2).clamp(4, 16);
    }

    /// Minimum normalized spacing between items along the vertical lift.
    #[inline]
    pub fn min_item_spacing(&self) -> f32 {
        (0.55 / (self.height as f32).max(1.0)).clamp(0.05, 0.24)
    }

    /// Attempts to insert an item at the lift's entry end (`0.0` if upward, `1.0` if downward).
    pub fn try_insert_entry(&mut self, item_id: impl Into<String>, count: u32) -> bool {
        if count == 0 || self.items.len() >= self.max_items {
            return false;
        }
        let target_p = if self.upward { 0.0 } else { 1.0 };
        let min_gap = self.min_item_spacing();
        if self
            .items
            .iter()
            .any(|it| (it.progress - target_p).abs() < min_gap)
        {
            return false;
        }
        self.items.push(BeltItem {
            item_id: item_id.into(),
            count,
            progress: target_p,
        });
        true
    }

    /// Advances all items along the lift when powered (`rpm.abs() > 1e-4`), preserving spacing.
    pub fn tick(&mut self, rpm: f32, dt_sec: f32) {
        if !rpm.is_finite() || !dt_sec.is_finite() || rpm.abs() <= 1e-4 || self.items.is_empty() {
            return;
        }
        let span = (self.height as f32).max(1.0);
        let blocks_per_sec = (rpm.abs() / 16.0) * 0.75;
        let step = (blocks_per_sec * dt_sec) / span;
        if !step.is_finite() {
            return;
        }
        let delta = if self.upward { step } else { -step };
        let min_gap = self.min_item_spacing();

        let mut order: Vec<usize> = (0..self.items.len()).collect();
        order.sort_by(|&a, &b| {
            if self.upward {
                self.items[b]
                    .progress
                    .partial_cmp(&self.items[a].progress)
                    .unwrap_or(std::cmp::Ordering::Equal)
            } else {
                self.items[a]
                    .progress
                    .partial_cmp(&self.items[b].progress)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }
        });

        let mut prev_front_p: Option<f32> = None;
        for idx in order {
            let raw_old = self.items[idx].progress;
            let old_p = if raw_old.is_finite() { raw_old } else { 0.0 };
            let mut next_p = (old_p + delta).clamp(0.0, 1.0);
            if let Some(front_p) = prev_front_p {
                if self.upward {
                    let limit = (front_p - min_gap).max(0.0);
                    if old_p <= limit + 1e-4 {
                        next_p = next_p.min(limit);
                    } else {
                        next_p = old_p;
                    }
                } else {
                    let limit = (front_p + min_gap).min(1.0);
                    if old_p >= limit - 1e-4 {
                        next_p = next_p.max(limit);
                    } else {
                        next_p = old_p;
                    }
                }
            }
            self.items[idx].progress = next_p;
            prev_front_p = Some(next_p);
        }
    }

    /// Extracts an item that has reached the lift's exit end (`1.0` if upward, `0.0` if downward).
    pub fn take_ready(&mut self) -> Option<(String, u32)> {
        let idx = self.items.iter().position(|it| {
            if self.upward {
                it.progress >= 0.99
            } else {
                it.progress <= 0.01
            }
        })?;
        let removed = self.items.remove(idx);
        Some((removed.item_id, removed.count))
    }
}

/// A vertical gravity chute transferring items downward into belts, chests, or other chutes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KineticChute {
    pub id: String,
    pub pos: BlockPos,
    pub item_id: Option<String>,
    pub count: u32,
    pub cooldown_ticks: u32,
}

impl KineticChute {
    pub fn new(id: impl Into<String>, pos: BlockPos) -> Self {
        Self {
            id: id.into(),
            pos,
            item_id: None,
            count: 0,
            cooldown_ticks: 0,
        }
    }
}

/// A funnel moving items between an adjacent chest and a belt, chute, or kinetic machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KineticFunnel {
    pub id: String,
    pub pos: BlockPos,
    /// Unit direction pointing from the attached chest toward the belt/machine/air.
    pub facing: (i32, i32, i32),
    /// `true` to extract from chest -> target; `false` to insert from belt/chute -> chest.
    pub extract_from_chest: bool,
    pub filter_item: Option<String>,
    pub cooldown_ticks: u32,
}

impl KineticFunnel {
    pub fn new(
        id: impl Into<String>,
        pos: BlockPos,
        facing: (i32, i32, i32),
        extract_from_chest: bool,
    ) -> Self {
        Self {
            id: id.into(),
            pos,
            facing,
            extract_from_chest,
            filter_item: None,
            cooldown_ticks: 0,
        }
    }
}

const fn default_fan_facing_sign() -> i8 {
    1
}

/// Kinetic processing machine variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KineticMachineKind {
    Press,
    Saw,
    EncasedFan {
        wash_mode: bool,
        #[serde(default = "default_fan_facing_sign")]
        facing_sign: i8,
    },
    Millstone,
    Loom,
    Mixer,
    /// Crushes ores, ingots, coal, and stone into dusts for higher-yield smelting & purification.
    Crusher,
}

impl KineticMachineKind {
    /// Default KU/RPM load impact for this machine type.
    pub fn default_ku_impact(self) -> f32 {
        match self {
            KineticMachineKind::Press => 8.0,
            KineticMachineKind::Crusher => 6.0,
            KineticMachineKind::Saw | KineticMachineKind::Millstone | KineticMachineKind::Mixer => {
                4.0
            }
            KineticMachineKind::EncasedFan { .. } | KineticMachineKind::Loom => 2.0,
        }
    }

    /// Canonical recipe `machine_id` string used in pack `crafting.json` / `recipes.json`.
    pub fn machine_id(self) -> &'static str {
        match self {
            KineticMachineKind::Press => "aetherwork:mechanical_press",
            KineticMachineKind::Saw => "aetherwork:mechanical_saw",
            KineticMachineKind::Millstone => "aetherwork:millstone",
            KineticMachineKind::Loom => "aetherwork:loom_press",
            KineticMachineKind::Mixer => "aetherwork:mixer_vat",
            KineticMachineKind::Crusher => "aetherwork:crushing_mill",
            KineticMachineKind::EncasedFan { .. } => "aetherwork:encased_fan",
        }
    }
}

/// A placed kinetic processing machine driven by rotational RPM from [`KineticNetworkGraph`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KineticMachine {
    pub id: String,
    pub pos: BlockPos,
    pub axis: KineticAxis,
    pub kind: KineticMachineKind,
    #[serde(alias = "stress_impact")]
    pub ku_impact: f32,
    pub input_item: Option<(String, u32)>,
    pub output_item: Option<(String, u32)>,
    pub progress: f32,
    pub work_required: f32,
}

impl KineticMachine {
    pub fn new(
        id: impl Into<String>,
        pos: BlockPos,
        axis: KineticAxis,
        kind: KineticMachineKind,
    ) -> Self {
        Self {
            id: id.into(),
            pos,
            axis,
            kind,
            ku_impact: kind.default_ku_impact(),
            input_item: None,
            output_item: None,
            progress: 0.0,
            work_required: 32.0,
        }
    }

    /// Maps an input item ID to its processed `(output_id, output_count)` for this machine kind.
    pub fn resolve_recipe(&self, input_id: &str) -> Option<(&'static str, u32)> {
        match (self.kind, input_id) {
            (KineticMachineKind::Press, "aetherwork:copper_ingot") => {
                Some(("aetherwork:copper_sheet", 1))
            }
            (KineticMachineKind::Press, "aetherwork:iron_ingot") => {
                Some(("aetherwork:iron_sheet", 1))
            }
            (KineticMachineKind::Press, "aetherwork:gold_ingot") => {
                Some(("aetherwork:gold_sheet", 1))
            }
            (KineticMachineKind::Press, "aetherwork:brass_ingot") => {
                Some(("aetherwork:brass_sheet", 1))
            }
            (KineticMachineKind::Saw, "aetherwork:timber_log") => {
                Some(("aetherwork:timber_plank", 4))
            }
            (KineticMachineKind::Saw, "aetherwork:redwood_log") => {
                Some(("aetherwork:timber_plank", 6))
            }
            (KineticMachineKind::Millstone, "aetherwork:storm_slate") => {
                Some(("aetherwork:river_gravel", 1))
            }
            (KineticMachineKind::Millstone, "aetherwork:sun_wheat_sheaf") => {
                Some(("aetherwork:golden_flour", 2))
            }
            (
                KineticMachineKind::EncasedFan {
                    wash_mode: true, ..
                },
                "aetherwork:river_gravel",
            ) => Some(("aetherwork:raw_iron", 1)),
            (
                KineticMachineKind::EncasedFan {
                    wash_mode: true, ..
                },
                "aetherwork:golden_flour" | "aetherwork:wheat_flour",
            ) => Some(("aetherwork:dough", 1)),
            (
                KineticMachineKind::EncasedFan {
                    wash_mode: false, ..
                },
                "aetherwork:raw_iron",
            ) => Some(("aetherwork:iron_ingot", 1)),
            (
                KineticMachineKind::EncasedFan {
                    wash_mode: false, ..
                },
                "aetherwork:dough",
            ) => Some(("aetherwork:bread", 1)),
            (KineticMachineKind::Loom, "aetherwork:storm_reed_fiber") => {
                Some(("aetherwork:insulated_aether_mesh", 1))
            }
            (KineticMachineKind::Mixer, "aetherwork:copper_ingot") => {
                Some(("aetherwork:brass_ingot", 1))
            }
            (KineticMachineKind::Mixer, "aetherwork:golden_flour" | "aetherwork:wheat_flour") => {
                Some(("aetherwork:dough", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:copper_ore" | "aetherwork:raw_copper") => {
                Some(("aetherwork:copper_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:copper_ingot") => {
                Some(("aetherwork:copper_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:zinc_ore" | "aetherwork:raw_zinc") => {
                Some(("aetherwork:zinc_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:zinc_ingot") => {
                Some(("aetherwork:zinc_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:iron_ore" | "aetherwork:raw_iron") => {
                Some(("aetherwork:iron_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:iron_ingot") => {
                Some(("aetherwork:iron_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:gold_ore" | "aetherwork:raw_gold") => {
                Some(("aetherwork:gold_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:gold_ingot") => {
                Some(("aetherwork:gold_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:silver_ore" | "aetherwork:raw_silver") => {
                Some(("aetherwork:silver_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:silver_ingot") => {
                Some(("aetherwork:silver_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:tin_ore" | "aetherwork:raw_tin") => {
                Some(("aetherwork:tin_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:tin_ingot") => {
                Some(("aetherwork:tin_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:lead_ore" | "aetherwork:raw_lead") => {
                Some(("aetherwork:lead_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:lead_ingot") => {
                Some(("aetherwork:lead_dust", 1))
            }
            (
                KineticMachineKind::Crusher,
                "aetherwork:aluminum_ore" | "aetherwork:raw_aluminum",
            ) => Some(("aetherwork:aluminum_dust", 2)),
            (KineticMachineKind::Crusher, "aetherwork:aluminum_ingot") => {
                Some(("aetherwork:aluminum_dust", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:aether_coal") => {
                Some(("aetherwork:coal_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:storm_slate") => {
                Some(("aetherwork:river_gravel", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:tar_shale") => {
                Some(("aetherwork:bitumen_pitch", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:ferrocrete") => {
                Some(("aetherwork:river_gravel", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:precursor_alloy") => {
                Some(("aetherwork:iron_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:arcology_glass") => {
                Some(("aetherwork:desert_sand", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:surge_conduit") => {
                Some(("aetherwork:copper_dust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:precursor_paving") => {
                Some(("aetherwork:river_gravel", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:thermal_vent") => {
                Some(("aetherwork:sulfur_crust", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:aether_crystal_spire") => {
                Some(("aetherwork:aether_crystal", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:aether_crystal_cluster") => {
                Some(("aetherwork:aether_crystal", 1))
            }
            (KineticMachineKind::Crusher, "aetherwork:solar_aether_crystal") => {
                Some(("aetherwork:aetherium_shard", 2))
            }
            (KineticMachineKind::Crusher, "aetherwork:void_aether_crystal") => {
                Some(("aetherwork:aetherium_shard", 2))
            }
            _ => None,
        }
    }

    /// Optional secondary byproduct `(output_id, count, chance)` emitted alongside primary output.
    pub fn resolve_secondary_output(&self, input_id: &str) -> Option<(&'static str, u32, f32)> {
        match (self.kind, input_id) {
            (KineticMachineKind::Crusher, "aetherwork:thermal_vent") => {
                Some(("aetherwork:volcanic_basalt", 2, 1.0))
            }
            (KineticMachineKind::Crusher, "aetherwork:solar_aether_crystal") => {
                Some(("aetherwork:amber_resin", 1, 1.0))
            }
            (KineticMachineKind::Crusher, "aetherwork:void_aether_crystal") => {
                Some(("aetherwork:obsidian_glass", 1, 1.0))
            }
            (KineticMachineKind::Crusher, "aetherwork:precursor_alloy") => {
                Some(("aetherwork:tin_dust", 1, 0.5))
            }
            (KineticMachineKind::Crusher, "aetherwork:surge_conduit") => {
                Some(("aetherwork:aetherium_shard", 1, 0.5))
            }
            _ => None,
        }
    }

    /// Resolves `(output_id, output_count)` checking single-input custom pack recipes first,
    /// then falling back to built-in [`Self::resolve_recipe`].
    pub fn resolve_recipe_with_packs(
        &self,
        input_id: &str,
        recipes: &[content_loader::RecipeDefPack],
    ) -> Option<(String, u32)> {
        let mid = self.kind.machine_id();
        for r in recipes {
            if r.machine_id == mid
                && r.inputs.len() == 1
                && r.inputs[0].item_id == input_id
                && r.inputs[0].count == 1
            {
                if let Some(out) = r.outputs.first() {
                    return Some((out.item_id.clone(), out.count.max(1)));
                }
            }
        }
        self.resolve_recipe(input_id)
            .map(|(id, c)| (id.to_string(), c))
    }

    /// Resolves optional secondary byproduct `(output_id, count, chance)` from pack recipes
    /// (`outputs[1]`) or built-in [`Self::resolve_secondary_output`].
    pub fn resolve_secondary_output_with_packs(
        &self,
        input_id: &str,
        recipes: &[content_loader::RecipeDefPack],
    ) -> Option<(String, u32, f32)> {
        let mid = self.kind.machine_id();
        for r in recipes {
            if r.machine_id == mid
                && r.inputs.len() == 1
                && r.inputs[0].item_id == input_id
                && r.inputs[0].count == 1
            {
                if let Some(sec) = r.outputs.get(1) {
                    return Some((sec.item_id.clone(), sec.count.max(1), sec.chance));
                }
            }
        }
        self.resolve_secondary_output(input_id)
            .map(|(id, c, ch)| (id.to_string(), c, ch))
    }

    /// Inserts `count` of `item_id` using both built-in and custom pack recipes.
    pub fn try_insert_input_with_recipes(
        &mut self,
        item_id: impl Into<String>,
        count: u32,
        recipes: &[content_loader::RecipeDefPack],
    ) -> bool {
        let item_id = item_id.into();
        if count == 0 || self.resolve_recipe_with_packs(&item_id, recipes).is_none() {
            return false;
        }
        match &mut self.input_item {
            None => {
                self.input_item = Some((item_id, count));
                true
            }
            Some((cur_id, cur_count)) if *cur_id == item_id && *cur_count + count <= 64 => {
                *cur_count += count;
                true
            }
            _ => false,
        }
    }

    /// Advances processing proportional to `|rpm|` checking both custom pack and built-in recipes.
    pub fn tick_with_recipes(
        &mut self,
        rpm: f32,
        dt_sec: f32,
        recipes: &[content_loader::RecipeDefPack],
    ) -> bool {
        if rpm.abs() <= 1e-4 {
            return false;
        }
        let Some((in_id, _)) = &self.input_item else {
            self.progress = 0.0;
            return false;
        };
        let Some((out_id, out_count)) = self.resolve_recipe_with_packs(in_id, recipes) else {
            self.progress = 0.0;
            return false;
        };
        match &self.output_item {
            Some((cur_out, cur_cnt)) if *cur_out != out_id || *cur_cnt + out_count > 64 => {
                return false;
            }
            _ => {}
        }

        self.progress += rpm.abs() * dt_sec;
        if self.progress >= self.work_required {
            self.progress -= self.work_required;
            if let Some((_, ref mut in_cnt)) = self.input_item {
                *in_cnt = in_cnt.saturating_sub(1);
                if *in_cnt == 0 {
                    self.input_item = None;
                }
            }
            match &mut self.output_item {
                None => self.output_item = Some((out_id, out_count)),
                Some((_, ref mut cur_cnt)) => *cur_cnt += out_count,
            }
            return true;
        }
        false
    }

    /// Inserts `count` of `item_id` into the machine's input buffer if compatible and empty/matching.
    pub fn try_insert_input(&mut self, item_id: impl Into<String>, count: u32) -> bool {
        self.try_insert_input_with_recipes(item_id, count, &[])
    }

    /// Advances processing proportional to `|rpm|`. Returns `true` when an output item is produced.
    pub fn tick(&mut self, rpm: f32, dt_sec: f32) -> bool {
        self.tick_with_recipes(rpm, dt_sec, &[])
    }
}

/// An item traveling on the internal conveyor belt of a [`FoodOven`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoodOvenItem {
    pub item_id: String,
    pub count: u32,
    /// Normalized position along the 3-block tunnel (`0.0` at entry, `1.0` at exit).
    pub progress: f32,
    /// Accumulated cooking time in seconds while inside the target temperature window.
    #[serde(default)]
    pub cook_secs: f32,
    /// Accumulated overheat/overcook time in seconds.
    pub burn_secs: f32,
    /// Optional custom pack recipe target `(output_id, output_count, required_cook_secs)`.
    pub custom_recipe: Option<(String, u32, f32)>,
}

/// Temperature-and-time recipe specification for [`FoodOven`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoodCookRecipe {
    pub output_id: &'static str,
    pub output_count: u32,
    pub min_temp_c: f32,
    pub max_temp_c: f32,
    pub required_cook_sec: f32,
    pub burn_temp_c: f32,
}

/// 3×1×2 tunnel food oven with an internal kinetic belt, fuel/grid heating, and configurable speed & temperature.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoodOven {
    pub id: String,
    /// Bottom-entry anchor block of the 3×1×2 oven footprint.
    pub anchor: BlockPos,
    /// Horizontal orientation axis (`KineticAxis::X` or `KineticAxis::Z`).
    pub axis: KineticAxis,
    /// Travel sign along `axis` (`1` or `-1`).
    pub dir_sign: i8,
    /// Configurable internal belt speed multiplier (`0.25..=2.0`).
    pub belt_speed: f32,
    /// Configurable target chamber temperature in °C (`100.0..=300.0`).
    pub target_temp_c: f32,
    /// Current chamber temperature in °C (`20.0..=300.0`).
    pub current_temp_c: f32,
    /// Remaining burn time from inserted solid fuel in seconds.
    pub fuel_remaining_sec: f32,
    /// Whether the oven is currently receiving electrical grid power for heating.
    pub powered_by_grid: bool,
    /// KU/RPM load impact of the internal belt.
    pub ku_impact: f32,
    /// Items currently on the internal belt.
    pub items: Vec<FoodOvenItem>,
    /// Standalone output buffer when not connected to an exit belt.
    pub output_buffer: Option<(String, u32)>,
    pub max_items: usize,
}

impl FoodOven {
    pub const MIN_TEMP_C: f32 = 100.0;
    pub const MAX_TEMP_C: f32 = 300.0;
    pub const AMBIENT_TEMP_C: f32 = 20.0;
    pub const MIN_BELT_SPEED: f32 = 0.25;
    pub const MAX_BELT_SPEED: f32 = 2.0;
    pub const DEFAULT_KU_IMPACT: f32 = 3.0;

    /// Creates a new 3×1×2 [`FoodOven`] anchored at `anchor` oriented along `axis` and `dir_sign`.
    pub fn new(id: impl Into<String>, anchor: BlockPos, axis: KineticAxis, dir_sign: i8) -> Self {
        let h_axis = if matches!(axis, KineticAxis::Y) {
            KineticAxis::X
        } else {
            axis
        };
        let sign = if dir_sign < 0 { -1 } else { 1 };
        Self {
            id: id.into(),
            anchor,
            axis: h_axis,
            dir_sign: sign,
            belt_speed: 1.0,
            target_temp_c: 200.0,
            current_temp_c: Self::AMBIENT_TEMP_C,
            fuel_remaining_sec: 0.0,
            powered_by_grid: false,
            ku_impact: Self::DEFAULT_KU_IMPACT,
            items: Vec::new(),
            output_buffer: None,
            max_items: 6,
        }
    }

    /// Unit step `(dx, dz)` along the oven's length.
    #[inline]
    pub fn step_xz(&self) -> (i32, i32) {
        let s = self.dir_sign as i32;
        match self.axis {
            KineticAxis::X => (s, 0),
            KineticAxis::Z | KineticAxis::Y => (0, s),
        }
    }

    /// Returns all 6 block positions occupied by the 3×1×2 oven footprint.
    pub fn footprint_blocks(&self) -> [BlockPos; 6] {
        let (dx, dz) = self.step_xz();
        let mut out = [self.anchor; 6];
        let mut idx = 0;
        for i in 0..3 {
            for dy in 0..2 {
                out[idx] = BlockPos {
                    x: self.anchor.x + dx * i,
                    y: self.anchor.y + dy,
                    z: self.anchor.z + dz * i,
                };
                idx += 1;
            }
        }
        out
    }

    /// Returns `true` if `pos` is any block inside this oven's 3×1×2 footprint.
    #[inline]
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        let (dx, dz) = self.step_xz();
        if pos.y < self.anchor.y || pos.y > self.anchor.y + 1 {
            return false;
        }
        for i in 0..3 {
            if pos.x == self.anchor.x + dx * i && pos.z == self.anchor.z + dz * i {
                return true;
            }
        }
        false
    }

    /// Bottom-entry block position (`progress = 0.0`).
    #[inline]
    pub fn entry_pos(&self) -> BlockPos {
        self.anchor
    }

    /// Top-center block position where the X-axis drive axle connects.
    #[inline]
    pub fn drive_pos(&self) -> BlockPos {
        let (dx, dz) = self.step_xz();
        BlockPos {
            x: self.anchor.x + dx,
            y: self.anchor.y + 1,
            z: self.anchor.z + dz,
        }
    }

    /// Perpendicular horizontal drive axle axis for the top-center `drive_pos()`.
    #[inline]
    pub fn drive_axis(&self) -> KineticAxis {
        match self.axis {
            KineticAxis::X => KineticAxis::Z,
            KineticAxis::Z | KineticAxis::Y => KineticAxis::X,
        }
    }

    /// Bottom-exit block position (`progress = 1.0`).
    #[inline]
    pub fn exit_pos(&self) -> BlockPos {
        let (dx, dz) = self.step_xz();
        BlockPos {
            x: self.anchor.x + dx * 2,
            y: self.anchor.y,
            z: self.anchor.z + dz * 2,
        }
    }

    /// Sets target temperature clamped to `100.0..=300.0` °C.
    pub fn set_target_temp(&mut self, temp_c: f32) {
        if !temp_c.is_finite() {
            return;
        }
        self.target_temp_c = temp_c.clamp(Self::MIN_TEMP_C, Self::MAX_TEMP_C);
    }

    /// Sets internal belt speed multiplier clamped to `0.25..=2.0`.
    pub fn set_belt_speed(&mut self, speed: f32) {
        if !speed.is_finite() {
            return;
        }
        self.belt_speed = speed.clamp(Self::MIN_BELT_SPEED, Self::MAX_BELT_SPEED);
    }

    /// Returns fuel burn duration in seconds for supported fuel items, or `None`.
    pub fn fuel_duration_secs(item_id: &str) -> Option<f32> {
        match item_id {
            "aetherwork:aether_coal" => Some(40.0),
            "aetherwork:timber_log" | "aetherwork:redwood_log" => Some(16.0),
            "aetherwork:timber_plank" => Some(8.0),
            _ => None,
        }
    }

    /// Maps an input food item ID to its [`FoodCookRecipe`].
    pub fn resolve_food_recipe(item_id: &str) -> Option<FoodCookRecipe> {
        match item_id {
            "aetherwork:dough" => Some(FoodCookRecipe {
                output_id: "aetherwork:bread",
                output_count: 1,
                min_temp_c: 175.0,
                max_temp_c: 235.0,
                required_cook_sec: 3.0,
                burn_temp_c: 255.0,
            }),
            "aetherwork:frost_berry" => Some(FoodCookRecipe {
                output_id: "aetherwork:roasted_frost_berry",
                output_count: 1,
                min_temp_c: 120.0,
                max_temp_c: 170.0,
                required_cook_sec: 2.2,
                burn_temp_c: 195.0,
            }),
            "aetherwork:raw_berry_tart" => Some(FoodCookRecipe {
                output_id: "aetherwork:frost_berry_tart",
                output_count: 1,
                min_temp_c: 160.0,
                max_temp_c: 210.0,
                required_cook_sec: 5.5,
                burn_temp_c: 235.0,
            }),
            _ => None,
        }
    }

    /// Returns `true` if `item_id` is accepted by the oven (either as food or already-cooked food that can burn).
    pub fn accepts_item(item_id: &str) -> bool {
        Self::resolve_food_recipe(item_id).is_some()
    }

    /// Returns `true` if `item_id` is accepted by the oven (built-in or single-input pack recipe).
    pub fn accepts_item_with_recipes(
        item_id: &str,
        recipes: &[content_loader::RecipeDefPack],
    ) -> bool {
        Self::resolve_food_recipe(item_id).is_some()
            || recipes.iter().any(|r| {
                r.machine_id == "aetherwork:food_oven"
                    && r.inputs.len() == 1
                    && r.inputs[0].item_id == item_id
                    && !r.outputs.is_empty()
            })
    }

    /// Attempts to insert an item onto the oven's internal belt, matching built-in or pack recipes.
    pub fn try_insert_item_with_recipes(
        &mut self,
        item_id: impl Into<String>,
        count: u32,
        recipes: &[content_loader::RecipeDefPack],
    ) -> bool {
        let item_id = item_id.into();
        let custom_recipe = if Self::resolve_food_recipe(&item_id).is_some() {
            None
        } else {
            recipes
                .iter()
                .find(|r| {
                    r.machine_id == "aetherwork:food_oven"
                        && r.inputs.len() == 1
                        && r.inputs[0].item_id == item_id
                        && !r.outputs.is_empty()
                })
                .map(|r| {
                    let out = &r.outputs[0];
                    (
                        out.item_id.clone(),
                        out.count.max(1),
                        (r.duration_ticks as f32 * 0.05).max(1.0),
                    )
                })
        };
        if count == 0
            || (Self::resolve_food_recipe(&item_id).is_none() && custom_recipe.is_none())
            || self.items.len() >= self.max_items
        {
            return false;
        }
        if self
            .items
            .iter()
            .any(|it| it.progress < 0.22 || it.progress >= 0.999)
        {
            return false;
        }
        self.items.push(FoodOvenItem {
            item_id,
            count,
            progress: 0.0,
            cook_secs: 0.0,
            burn_secs: 0.0,
            custom_recipe,
        });
        true
    }

    /// Attempts to insert an item onto the oven's internal belt at `progress = 0.0`.
    pub fn try_insert_item(&mut self, item_id: impl Into<String>, count: u32) -> bool {
        self.try_insert_item_with_recipes(item_id, count, &[])
    }

    /// Advances chamber temperature, internal belt transport, and temperature/time cooking.
    /// Returns any items that exit the oven at `progress >= 1.0`.
    pub fn tick(&mut self, rpm: f32, dt_sec: f32) -> Vec<(String, u32)> {
        let has_heat = self.fuel_remaining_sec > 0.0 || self.powered_by_grid;
        if self.fuel_remaining_sec > 0.0 && !self.powered_by_grid {
            self.fuel_remaining_sec = (self.fuel_remaining_sec - dt_sec).max(0.0);
        }
        if has_heat {
            let diff = self.target_temp_c - self.current_temp_c;
            self.current_temp_c += diff * (dt_sec * 1.4).min(1.0);
        } else {
            let diff = Self::AMBIENT_TEMP_C - self.current_temp_c;
            self.current_temp_c += diff * (dt_sec * 0.45).min(1.0);
        }

        // Internal belt advances when kinetic rotation is supplied and exit is not jammed.
        // At 64 RPM and belt_speed = 1.0, transit across the 3-block tunnel takes ~4.0s.
        let exit_jammed = self.items.iter().any(|it| it.progress >= 0.999);
        let belt_rate = if rpm.abs() > 1e-4 && !exit_jammed {
            ((rpm.abs() / 64.0).clamp(0.5, 2.0) * 0.25) * self.belt_speed
        } else {
            0.0
        };

        let temp = self.current_temp_c;
        let mut exited = Vec::new();
        let mut i = 0;
        while i < self.items.len() {
            if self.items[i].progress >= 0.999 {
                let done = self.items.remove(i);
                exited.push((done.item_id, done.count));
                continue;
            }
            let item = &mut self.items[i];
            item.progress = (item.progress + belt_rate * dt_sec).min(1.0);

            if let Some(recipe) = Self::resolve_food_recipe(&item.item_id) {
                if temp >= recipe.burn_temp_c {
                    // Too hot: burns rapidly
                    let over = ((temp - recipe.burn_temp_c) / 25.0).max(0.5);
                    item.burn_secs += dt_sec * (1.0 + over);
                    if item.burn_secs >= 1.5 {
                        item.item_id = "aetherwork:charred_food".to_string();
                        item.cook_secs = 0.0;
                    }
                } else if temp >= recipe.min_temp_c {
                    // Within or slightly above cooking window
                    let temp_factor = if temp <= recipe.max_temp_c { 1.0 } else { 1.25 };
                    item.cook_secs += dt_sec * temp_factor;
                    if item.cook_secs >= recipe.required_cook_sec {
                        item.item_id = recipe.output_id.to_string();
                        item.count *= recipe.output_count;
                        item.cook_secs = 0.0;
                        item.burn_secs = 0.0;
                    }
                }
            } else if let Some((out_id, out_cnt, req_secs)) = item.custom_recipe.clone() {
                if temp >= 245.0 {
                    let over = ((temp - 245.0) / 25.0).max(0.5);
                    item.burn_secs += dt_sec * (1.0 + over);
                    if item.burn_secs >= 1.5 {
                        item.item_id = "aetherwork:charred_food".to_string();
                        item.cook_secs = 0.0;
                        item.custom_recipe = None;
                    }
                } else if temp >= 145.0 {
                    item.cook_secs += dt_sec;
                    if item.cook_secs >= req_secs {
                        item.item_id = out_id;
                        item.count *= out_cnt;
                        item.cook_secs = 0.0;
                        item.burn_secs = 0.0;
                        item.custom_recipe = None;
                    }
                }
            } else if matches!(
                item.item_id.as_str(),
                "aetherwork:bread"
                    | "aetherwork:roasted_frost_berry"
                    | "aetherwork:frost_berry_tart"
            ) && temp >= 230.0
            {
                // Already-cooked food left too long at high heat burns
                item.burn_secs += dt_sec * ((temp - 210.0) / 30.0).max(0.5);
                if item.burn_secs >= 2.2 {
                    item.item_id = "aetherwork:charred_food".to_string();
                    item.burn_secs = 0.0;
                }
            }

            if item.progress >= 1.0 {
                let done = self.items.remove(i);
                exited.push((done.item_id, done.count));
            } else {
                i += 1;
            }
        }
        exited
    }
}

/// Fluid or gas carried by the unified pipe network.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FluidKind {
    Water,
    Steam,
    LiquidFuel,
    CrudeOil,
    RefinedFuel,
    ExhaustCo2,
}

impl FluidKind {
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Water => "WATER",
            Self::Steam => "STEAM",
            Self::LiquidFuel => "TAR FUEL",
            Self::CrudeOil => "CRUDE OIL",
            Self::RefinedFuel => "REFINED FUEL",
            Self::ExhaustCo2 => "CO2",
        }
    }
}

/// Pressure and flow tier for fluid/gas pipes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PipeTier {
    Copper,
    Iron,
    Brass,
}

impl PipeTier {
    /// Maximum safe operating pressure in PSI before the pipe ruptures.
    #[inline]
    pub const fn max_pressure_psi(self) -> f32 {
        match self {
            Self::Copper => 150.0,
            Self::Iron => 350.0,
            Self::Brass => 800.0,
        }
    }

    /// Maximum fluid/gas transfer rate in mB per simulation tick (20 TPS).
    #[inline]
    pub const fn max_flow_mb_per_tick(self) -> f32 {
        match self {
            Self::Copper => 40.0,
            Self::Iron => 100.0,
            Self::Brass => 250.0,
        }
    }

    #[inline]
    pub const fn from_block_id(id: u16) -> Option<Self> {
        match id {
            crate::BLOCK_PIPE_COPPER => Some(Self::Copper),
            crate::BLOCK_PIPE_IRON | crate::BLOCK_PIPE_VALVE => Some(Self::Iron),
            crate::BLOCK_PIPE_BRASS
            | crate::BLOCK_PIPE_FLOW_METER
            | crate::BLOCK_PIPE_REGULATOR
            | crate::BLOCK_PIPE_GOVERNOR => Some(Self::Brass),
            _ => None,
        }
    }
}

/// Kind of pipe segment or inline fluid control fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PipeFittingKind {
    #[default]
    Pipe,
    /// Inline open/closed shutoff valve.
    Valve,
    /// Inline one-way check valve with live flow-rate metering.
    FlowMeter,
    /// Inline one-way pressure regulator capping downstream output PSI to `target_psi`.
    Regulator,
    /// Inline one-way centrifugal flow governor capping throughput (mB/t) to `target_flow_mb_per_tick`.
    Governor,
}

impl PipeFittingKind {
    #[inline]
    pub const fn from_block_id(id: u16) -> Option<Self> {
        match id {
            crate::BLOCK_PIPE_COPPER | crate::BLOCK_PIPE_IRON | crate::BLOCK_PIPE_BRASS => {
                Some(Self::Pipe)
            }
            crate::BLOCK_PIPE_VALVE => Some(Self::Valve),
            crate::BLOCK_PIPE_FLOW_METER => Some(Self::FlowMeter),
            crate::BLOCK_PIPE_REGULATOR => Some(Self::Regulator),
            crate::BLOCK_PIPE_GOVERNOR => Some(Self::Governor),
            _ => None,
        }
    }
}

/// Pressure regulator setpoint presets (in PSI) cycled on interaction.
pub const REGULATOR_PRESSURE_STEPS: [f32; 7] = [60.0, 100.0, 140.0, 180.0, 240.0, 320.0, 400.0];

/// Flow governor throughput cap presets (in mB/tick) cycled on interaction.
pub const GOVERNOR_FLOW_STEPS: [f32; 6] = [10.0, 25.0, 50.0, 100.0, 150.0, 250.0];

/// All 6 cardinal unit direction vectors for cycling fitting orientations.
pub const CARDINAL_FLOW_DIRS: [[i8; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 0, 1],
    [0, 0, -1],
    [0, 1, 0],
    [0, -1, 0],
];

const fn default_fitting_dir() -> [i8; 3] {
    [1, 0, 0]
}

const fn default_true() -> bool {
    true
}

const fn default_regulator_psi() -> f32 {
    120.0
}

const fn default_governor_flow() -> f32 {
    50.0
}

/// Formats a unit cardinal direction `[dx, dy, dz]` for WAILA/notification labels.
pub const fn format_flow_dir(dir: [i8; 3]) -> &'static str {
    match dir {
        [1, 0, 0] => "+X",
        [-1, 0, 0] => "-X",
        [0, 1, 0] => "+Y",
        [0, -1, 0] => "-Y",
        [0, 0, 1] => "+Z",
        [0, 0, -1] => "-Z",
        _ => "+X",
    }
}

/// Formats the axis of a unit cardinal direction `[dx, dy, dz]`.
pub const fn format_flow_axis(dir: [i8; 3]) -> &'static str {
    match dir {
        [1, 0, 0] | [-1, 0, 0] => "X",
        [0, 1, 0] | [0, -1, 0] => "Y",
        _ => "Z",
    }
}

/// A single block in the unified fluid/gas pipe network (pipes, valves, flow meters, regulators).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FluidPipeNode {
    pub pos: BlockPos,
    pub tier: PipeTier,
    pub fluid: Option<FluidKind>,
    pub amount_mb: f32,
    pub max_mb: f32,
    pub pressure_psi: f32,
    #[serde(default)]
    pub fitting: PipeFittingKind,
    /// Unit cardinal direction `[dx, dy, dz]` for inline fittings (`Valve`, `FlowMeter`, `Regulator`).
    #[serde(default = "default_fitting_dir")]
    pub flow_dir: [i8; 3],
    /// Open/closed state for `PipeFittingKind::Valve`.
    #[serde(default = "default_true")]
    pub valve_open: bool,
    /// Measured throughput in mB per simulation tick (updated each tick in `step_fluid_pipe_network`).
    #[serde(default)]
    pub flow_mb_per_tick: f32,
    /// Downstream pressure cap in PSI for `PipeFittingKind::Regulator`.
    #[serde(default = "default_regulator_psi")]
    pub target_psi: f32,
    /// Throughput cap in mB/tick for `PipeFittingKind::Governor`.
    #[serde(default = "default_governor_flow")]
    pub target_flow_mb_per_tick: f32,
}

impl FluidPipeNode {
    pub const DEFAULT_MAX_MB: f32 = 400.0;

    pub fn new(pos: BlockPos, tier: PipeTier) -> Self {
        Self {
            pos,
            tier,
            fluid: None,
            amount_mb: 0.0,
            max_mb: Self::DEFAULT_MAX_MB,
            pressure_psi: 0.0,
            fitting: PipeFittingKind::Pipe,
            flow_dir: default_fitting_dir(),
            valve_open: true,
            flow_mb_per_tick: 0.0,
            target_psi: default_regulator_psi(),
            target_flow_mb_per_tick: default_governor_flow(),
        }
    }

    pub fn new_fitting(
        pos: BlockPos,
        tier: PipeTier,
        fitting: PipeFittingKind,
        dir: [i8; 3],
    ) -> Self {
        let mut node = Self::new(pos, tier);
        node.fitting = fitting;
        node.flow_dir = Self::sanitize_dir(dir);
        node
    }

    #[inline]
    pub const fn sanitize_dir(dir: [i8; 3]) -> [i8; 3] {
        match dir {
            [1, 0, 0] | [-1, 0, 0] | [0, 1, 0] | [0, -1, 0] | [0, 0, 1] | [0, 0, -1] => dir,
            _ => [1, 0, 0],
        }
    }

    /// True if this node physically and visually connects along `(dx, dy, dz)` from `self.pos`.
    #[inline]
    pub fn connects_in_direction(&self, dx: i32, dy: i32, dz: i32) -> bool {
        if (dx.abs() + dy.abs() + dz.abs()) != 1 {
            return false;
        }
        match self.fitting {
            PipeFittingKind::Pipe => true,
            PipeFittingKind::Valve
            | PipeFittingKind::FlowMeter
            | PipeFittingKind::Regulator
            | PipeFittingKind::Governor => {
                let d = [dx as i8, dy as i8, dz as i8];
                let f = self.flow_dir;
                d == f || d == [-f[0], -f[1], -f[2]]
            }
        }
    }

    /// True if fluid/gas may enter this node from neighbor offset `from_dir` (relative to `self.pos`).
    #[inline]
    pub fn can_accept_from(&self, from_dir: [i32; 3]) -> bool {
        if !self.connects_in_direction(from_dir[0], from_dir[1], from_dir[2]) {
            return false;
        }
        match self.fitting {
            PipeFittingKind::Pipe => true,
            PipeFittingKind::Valve => self.valve_open,
            PipeFittingKind::FlowMeter | PipeFittingKind::Regulator | PipeFittingKind::Governor => {
                let d = [from_dir[0] as i8, from_dir[1] as i8, from_dir[2] as i8];
                let f = self.flow_dir;
                d == [-f[0], -f[1], -f[2]]
            }
        }
    }

    /// True if fluid/gas may exit this node toward neighbor offset `to_dir` (relative to `self.pos`).
    #[inline]
    pub fn can_push_to(&self, to_dir: [i32; 3]) -> bool {
        if !self.connects_in_direction(to_dir[0], to_dir[1], to_dir[2]) {
            return false;
        }
        match self.fitting {
            PipeFittingKind::Pipe => true,
            PipeFittingKind::Valve => self.valve_open,
            PipeFittingKind::FlowMeter | PipeFittingKind::Regulator | PipeFittingKind::Governor => {
                let d = [to_dir[0] as i8, to_dir[1] as i8, to_dir[2] as i8];
                d == self.flow_dir
            }
        }
    }

    /// Downstream output pressure in PSI (clamped to `target_psi` on `Regulator`).
    #[inline]
    pub fn effective_output_psi(&self) -> f32 {
        match self.fitting {
            PipeFittingKind::Regulator => self.pressure_psi.min(self.target_psi.max(1.0)),
            _ => self.pressure_psi,
        }
    }

    /// Effective per-tick throughput limit in mB/tick (throttled to `target_flow_mb_per_tick` on `Governor`).
    #[inline]
    pub fn effective_max_flow_mb_per_tick(&self) -> f32 {
        match self.fitting {
            PipeFittingKind::Governor => self
                .tier
                .max_flow_mb_per_tick()
                .min(self.target_flow_mb_per_tick.max(1.0)),
            _ => self.tier.max_flow_mb_per_tick(),
        }
    }

    /// Advances `target_psi` to the next preset in [`REGULATOR_PRESSURE_STEPS`].
    pub fn cycle_regulator_psi(&mut self) -> f32 {
        let next = REGULATOR_PRESSURE_STEPS
            .iter()
            .copied()
            .find(|&p| p > self.target_psi + 0.5)
            .unwrap_or(REGULATOR_PRESSURE_STEPS[0]);
        self.target_psi = next;
        next
    }

    /// Advances `target_flow_mb_per_tick` to the next preset in [`GOVERNOR_FLOW_STEPS`].
    pub fn cycle_governor_flow(&mut self) -> f32 {
        let next = GOVERNOR_FLOW_STEPS
            .iter()
            .copied()
            .find(|&f| f > self.target_flow_mb_per_tick + 0.5)
            .unwrap_or(GOVERNOR_FLOW_STEPS[0]);
        self.target_flow_mb_per_tick = next;
        next
    }

    /// Cycles `flow_dir` across all 6 cardinal directions.
    pub fn cycle_flow_dir(&mut self) -> [i8; 3] {
        let idx = CARDINAL_FLOW_DIRS
            .iter()
            .position(|&d| d == self.flow_dir)
            .unwrap_or(0);
        self.flow_dir = CARDINAL_FLOW_DIRS[(idx + 1) % CARDINAL_FLOW_DIRS.len()];
        self.flow_dir
    }

    /// Inserts a packet of `kind` (`amount_mb` at `pressure_psi`). Returns accepted mB.
    pub fn try_insert(&mut self, kind: FluidKind, amount_mb: f32, pressure_psi: f32) -> f32 {
        if amount_mb <= 0.0 {
            return 0.0;
        }
        if matches!(self.fitting, PipeFittingKind::Valve) && !self.valve_open {
            return 0.0;
        }
        if let Some(existing) = self.fluid {
            if existing != kind && self.amount_mb > 0.5 {
                return 0.0;
            }
        }
        let room = (self.max_mb - self.amount_mb).max(0.0);
        let accepted = amount_mb
            .min(room)
            .min(self.effective_max_flow_mb_per_tick());
        if accepted > 0.0 {
            let prev_amt = self.amount_mb;
            self.fluid = Some(kind);
            self.amount_mb = prev_amt + accepted;
            self.pressure_psi = if prev_amt <= 0.01 {
                pressure_psi
            } else {
                (self.pressure_psi * prev_amt + pressure_psi * accepted) / self.amount_mb.max(1e-4)
            };
        }
        accepted
    }
}

fn default_pump_fluid() -> FluidKind {
    FluidKind::Water
}

fn default_still_facing() -> [i32; 3] {
    [0, 0, 1]
}

/// Kinetic pump that draws water or crude oil from below (`-Y`) into connected pipes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanicalPump {
    pub id: String,
    pub pos: BlockPos,
    pub axis: KineticAxis,
    pub ku_impact: f32,
    pub water_buffer_mb: f32,
    #[serde(default = "default_pump_fluid")]
    pub pumped_fluid: FluidKind,
}

impl MechanicalPump {
    pub const DEFAULT_KU_IMPACT: f32 = 4.0;

    pub fn new(id: impl Into<String>, pos: BlockPos, axis: KineticAxis) -> Self {
        Self {
            id: id.into(),
            pos,
            axis,
            ku_impact: Self::DEFAULT_KU_IMPACT,
            water_buffer_mb: 0.0,
            pumped_fluid: FluidKind::Water,
        }
    }

    /// Bottom (`-Y`) face is the water intake port.
    #[inline]
    pub fn is_water_intake_neighbor(&self, nb: BlockPos) -> bool {
        nb == BlockPos {
            x: self.pos.x,
            y: self.pos.y - 1,
            z: self.pos.z,
        }
    }

    /// Horizontal sides and top (`+Y`) can output pressurized water to pipes.
    #[inline]
    pub fn is_pipe_output_neighbor(&self, nb: BlockPos) -> bool {
        let dx = (nb.x - self.pos.x).abs();
        let dy = nb.y - self.pos.y;
        let dz = (nb.z - self.pos.z).abs();
        (dx + dy.abs() + dz) == 1 && dy >= 0
    }
}

/// Variable-size multiblock high-pressure steam boiler (`2×2×2` up to `4×4×4`, 8..=64 blocks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiblockBoiler {
    pub id: String,
    pub controller: BlockPos,
    pub min_corner: BlockPos,
    pub max_corner: BlockPos,
    pub volume_blocks: u32,
    pub water_mb: f32,
    pub max_water_mb: f32,
    pub steam_mb: f32,
    pub max_steam_mb: f32,
    pub co2_mb: f32,
    pub max_co2_mb: f32,
    pub solid_fuel_secs: f32,
    pub liquid_fuel_mb: f32,
    pub max_liquid_fuel_mb: f32,
    pub current_temp_c: f32,
    pub exhaust_connected: bool,
    pub stalled_by_exhaust: bool,
}

impl MultiblockBoiler {
    pub const MIN_VOLUME: u32 = 8;
    pub const MAX_VOLUME: u32 = 64;

    pub fn new(
        id: impl Into<String>,
        controller: BlockPos,
        min_corner: BlockPos,
        max_corner: BlockPos,
        volume_blocks: u32,
    ) -> Self {
        let mut b = Self {
            id: id.into(),
            controller,
            min_corner,
            max_corner,
            volume_blocks: 0,
            water_mb: 0.0,
            max_water_mb: 4_000.0,
            steam_mb: 0.0,
            max_steam_mb: 4_000.0,
            co2_mb: 0.0,
            max_co2_mb: 2_000.0,
            solid_fuel_secs: 0.0,
            liquid_fuel_mb: 0.0,
            max_liquid_fuel_mb: 2_000.0,
            current_temp_c: 20.0,
            exhaust_connected: false,
            stalled_by_exhaust: false,
        };
        b.update_bounds(min_corner, max_corner, volume_blocks);
        b
    }

    /// Updates multiblock dimensions and scales capacities, temp, and pressure with volume.
    pub fn update_bounds(
        &mut self,
        min_corner: BlockPos,
        max_corner: BlockPos,
        volume_blocks: u32,
    ) {
        self.min_corner = min_corner;
        self.max_corner = max_corner;
        self.volume_blocks = volume_blocks;
        let scale = self.size_scale();
        self.max_water_mb = 4_000.0 * scale;
        self.max_steam_mb = 4_000.0 * scale;
        self.max_co2_mb = 2_000.0 * scale;
        self.max_liquid_fuel_mb = 2_000.0 * scale;
        self.water_mb = self.water_mb.min(self.max_water_mb);
        self.steam_mb = self.steam_mb.min(self.max_steam_mb);
        self.co2_mb = self.co2_mb.min(self.max_co2_mb);
        self.liquid_fuel_mb = self.liquid_fuel_mb.min(self.max_liquid_fuel_mb);
    }

    /// Size multiplier (`1.0` at `2×2×2` = 8 blocks, up to `8.0` at `4×4×4` = 64 blocks).
    #[inline]
    pub fn size_scale(&self) -> f32 {
        (self.volume_blocks.max(Self::MIN_VOLUME) as f32) / 8.0
    }

    #[inline]
    pub fn is_valid_structure(&self) -> bool {
        self.volume_blocks >= Self::MIN_VOLUME && self.volume_blocks <= Self::MAX_VOLUME
    }

    #[inline]
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        pos.x >= self.min_corner.x
            && pos.x <= self.max_corner.x
            && pos.y >= self.min_corner.y
            && pos.y <= self.max_corner.y
            && pos.z >= self.min_corner.z
            && pos.z <= self.max_corner.z
    }

    /// Maximum operating temperature in °C, scaling from 225°C (`2×2×2`) to 400°C (`4×4×4`).
    #[inline]
    pub fn max_temp_c(&self) -> f32 {
        200.0 + 25.0 * self.size_scale()
    }

    /// Rated steam output pressure in PSI, scaling from 120 PSI (`2×2×2`) to ~435 PSI (`4×4×4`).
    #[inline]
    pub fn rated_pressure_psi(&self) -> f32 {
        let temp_factor =
            ((self.current_temp_c - 100.0) / (self.max_temp_c() - 100.0).max(1.0)).clamp(0.0, 1.0);
        let peak_psi = 120.0 + 45.0 * (self.size_scale() - 1.0);
        peak_psi * temp_factor
    }

    /// Block coordinates of the top steam dome block on `max_corner.y` (diagonally clear of CO2 exhaust on `2xHx2`).
    #[inline]
    pub fn top_steam_port_block(&self) -> BlockPos {
        BlockPos {
            x: (self.min_corner.x + self.max_corner.x + 1).div_euclid(2),
            y: self.max_corner.y,
            z: (self.min_corner.z + self.max_corner.z + 1).div_euclid(2),
        }
    }

    /// Water & liquid fuel input port: lower `-X` face at `(min_x - 1, min_y, max_z)`.
    #[inline]
    pub fn is_water_or_fuel_port_neighbor(&self, nb: BlockPos) -> bool {
        self.is_valid_structure()
            && nb
                == BlockPos {
                    x: self.min_corner.x - 1,
                    y: self.min_corner.y,
                    z: self.max_corner.z,
                }
    }

    /// Exact `(neighbor_pos, from_dir)` pairs for steam output ports, where `from_dir` points from
    /// the neighbor cell back into the boiler.
    #[inline]
    pub fn steam_port_neighbors(&self) -> [(BlockPos, [i32; 3]); 2] {
        let top = self.top_steam_port_block();
        [
            (
                BlockPos {
                    x: self.max_corner.x + 1,
                    y: self.max_corner.y,
                    z: self.min_corner.z,
                },
                [-1, 0, 0],
            ),
            (
                BlockPos {
                    x: top.x,
                    y: top.y + 1,
                    z: top.z,
                },
                [0, -1, 0],
            ),
        ]
    }

    /// Exact `(neighbor_pos, from_dir)` pairs for CO2 exhaust ports, where `from_dir` points from
    /// the neighbor cell back into the boiler.
    #[inline]
    pub fn exhaust_port_neighbors(&self) -> [(BlockPos, [i32; 3]); 2] {
        [
            (
                BlockPos {
                    x: self.min_corner.x,
                    y: self.max_corner.y + 1,
                    z: self.min_corner.z,
                },
                [0, -1, 0],
            ),
            (
                BlockPos {
                    x: self.min_corner.x - 1,
                    y: self.max_corner.y,
                    z: self.min_corner.z,
                },
                [1, 0, 0],
            ),
        ]
    }

    /// Steam output ports: upper `+X` face `(max_x + 1, max_y, min_z)` and top-center dome `top + (0, 1, 0)`.
    #[inline]
    pub fn is_steam_port_neighbor(&self, nb: BlockPos) -> bool {
        if !self.is_valid_structure() {
            return false;
        }
        let ports = self.steam_port_neighbors();
        nb == ports[0].0 || nb == ports[1].0
    }

    /// CO2 exhaust ports: top-back `(min_x, max_y + 1, min_z)` and upper `-X` face `(min_x - 1, max_y, min_z)`.
    #[inline]
    pub fn is_exhaust_port_neighbor(&self, nb: BlockPos) -> bool {
        if !self.is_valid_structure() {
            return false;
        }
        let ports = self.exhaust_port_neighbors();
        nb == ports[0].0 || nb == ports[1].0
    }

    /// True if `nb` is adjacent to any fluid/gas I/O port on this multiblock boiler.
    #[inline]
    pub fn accepts_pipe_neighbor(&self, nb: BlockPos) -> bool {
        self.is_water_or_fuel_port_neighbor(nb)
            || self.is_steam_port_neighbor(nb)
            || self.is_exhaust_port_neighbor(nb)
    }
}

/// Pressurized steam storage tank that violently explodes if `pressure_psi > max_pressure_psi`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PressureTank {
    pub id: String,
    pub pos: BlockPos,
    pub steam_mb: f32,
    pub max_steam_mb: f32,
    pub pressure_psi: f32,
    pub max_pressure_psi: f32,
}

impl PressureTank {
    pub const DEFAULT_MAX_STEAM_MB: f32 = 16_000.0;
    pub const DEFAULT_MAX_PRESSURE_PSI: f32 = 400.0;

    pub fn new(id: impl Into<String>, pos: BlockPos) -> Self {
        Self {
            id: id.into(),
            pos,
            steam_mb: 0.0,
            max_steam_mb: Self::DEFAULT_MAX_STEAM_MB,
            pressure_psi: 0.0,
            max_pressure_psi: Self::DEFAULT_MAX_PRESSURE_PSI,
        }
    }
}

fn default_turbine_tier() -> u8 {
    1
}

/// High-output kinetic steam turbine driven by piped steam (`tier = 1` basic, `tier = 2` high-pressure).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteamTurbine {
    pub id: String,
    pub pos: BlockPos,
    pub axis: KineticAxis,
    #[serde(default = "default_turbine_tier")]
    pub tier: u8,
    pub steam_mb: f32,
    pub max_steam_mb: f32,
    pub current_pressure_psi: f32,
    pub base_ku_capacity: f32,
    pub base_rpm: f32,
}

impl SteamTurbine {
    /// Creates a T1 Basic Steam Turbine (modest starter RPM & KU capacity).
    pub fn new(id: impl Into<String>, pos: BlockPos, axis: KineticAxis) -> Self {
        Self {
            id: id.into(),
            pos,
            axis,
            tier: 1,
            steam_mb: 0.0,
            max_steam_mb: 2_000.0,
            current_pressure_psi: 0.0,
            base_ku_capacity: 512.0,
            base_rpm: 64.0,
        }
    }

    /// Creates a T2 High-Pressure Steam Turbine (4× base KU capacity, higher RPM & pressure scaling).
    pub fn new_t2(id: impl Into<String>, pos: BlockPos, axis: KineticAxis) -> Self {
        Self {
            id: id.into(),
            pos,
            axis,
            tier: 2,
            steam_mb: 0.0,
            max_steam_mb: 6_000.0,
            current_pressure_psi: 0.0,
            base_ku_capacity: 2_048.0,
            base_rpm: 128.0,
        }
    }

    /// Steam consumption per simulation tick (mB/t) while running.
    #[inline]
    pub fn steam_use_per_tick(&self) -> f32 {
        if self.tier >= 2 {
            50.0
        } else {
            20.0
        }
    }

    /// Maximum pressure boost multiplier supported by this turbine tier.
    #[inline]
    pub fn max_pressure_factor(&self) -> f32 {
        if self.tier >= 2 {
            2.5
        } else {
            1.5
        }
    }

    /// Rated safe operating pressure in PSI for display & WAILA readouts.
    #[inline]
    pub fn rated_pressure_psi(&self) -> f32 {
        if self.tier >= 2 {
            400.0
        } else {
            180.0
        }
    }

    /// Opposite corner block of a T2 2×2×2 turbine (equals `self.pos` on T1).
    #[inline]
    pub fn secondary_pos(&self) -> BlockPos {
        if self.tier < 2 {
            return self.pos;
        }
        BlockPos {
            x: self.pos.x + 1,
            y: self.pos.y + 1,
            z: self.pos.z + 1,
        }
    }

    /// Opposite axial end block aligned with `self.pos` (equals `self.pos` on T1).
    #[inline]
    pub fn far_axle_pos(&self) -> BlockPos {
        if self.tier < 2 {
            return self.pos;
        }
        match self.axis {
            KineticAxis::X => BlockPos {
                x: self.pos.x + 1,
                y: self.pos.y,
                z: self.pos.z,
            },
            KineticAxis::Z => BlockPos {
                x: self.pos.x,
                y: self.pos.y,
                z: self.pos.z + 1,
            },
            KineticAxis::Y => BlockPos {
                x: self.pos.x,
                y: self.pos.y + 1,
                z: self.pos.z,
            },
        }
    }

    /// All world blocks occupied by this turbine (`1` block for T1, `2×2×2` = 8 blocks for T2).
    pub fn footprint_blocks(&self) -> Vec<BlockPos> {
        if self.tier >= 2 {
            let mut blocks = Vec::with_capacity(8);
            for dy in 0..=1 {
                for dz in 0..=1 {
                    for dx in 0..=1 {
                        blocks.push(BlockPos {
                            x: self.pos.x + dx,
                            y: self.pos.y + dy,
                            z: self.pos.z + dz,
                        });
                    }
                }
            }
            blocks
        } else {
            vec![self.pos]
        }
    }

    /// True if `pos` is any block belonging to this turbine's footprint.
    #[inline]
    pub fn contains_pos(&self, pos: BlockPos) -> bool {
        if self.tier < 2 {
            pos == self.pos
        } else {
            pos.x >= self.pos.x
                && pos.x <= self.pos.x + 1
                && pos.y >= self.pos.y
                && pos.y <= self.pos.y + 1
                && pos.z >= self.pos.z
                && pos.z <= self.pos.z + 1
        }
    }

    /// Horizontal side steam intake ports perpendicular to the turbine shaft `axis` on any footprint block.
    #[inline]
    pub fn is_steam_intake_neighbor(&self, nb: BlockPos) -> bool {
        let max_off = if self.tier >= 2 { 1 } else { 0 };
        if nb.y < self.pos.y || nb.y > self.pos.y + max_off {
            return false;
        }
        let in_x = nb.x >= self.pos.x && nb.x <= self.pos.x + max_off;
        let in_z = nb.z >= self.pos.z && nb.z <= self.pos.z + max_off;
        if in_x && in_z {
            return false;
        }
        let adj_x = nb.x == self.pos.x - 1 || nb.x == self.pos.x + max_off + 1;
        let adj_z = nb.z == self.pos.z - 1 || nb.z == self.pos.z + max_off + 1;
        match self.axis {
            KineticAxis::X => in_x && adj_z,
            KineticAxis::Z => in_z && adj_x,
            KineticAxis::Y => (in_x && adj_z) || (in_z && adj_x),
        }
    }
}

/// Exhaust attachment variant for boiler CO2 emissions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExhaustUnitKind {
    Tank,
    Co2Filter,
}

/// Exhaust tank or CO2 filter connected to boiler exhaust pipes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExhaustUnit {
    pub id: String,
    pub pos: BlockPos,
    pub kind: ExhaustUnitKind,
    pub co2_mb: f32,
    pub max_co2_mb: f32,
    pub total_scrubbed_mb: f32,
}

impl ExhaustUnit {
    pub fn new(id: impl Into<String>, pos: BlockPos, kind: ExhaustUnitKind) -> Self {
        Self {
            id: id.into(),
            pos,
            kind,
            co2_mb: 0.0,
            max_co2_mb: 8_000.0,
            total_scrubbed_mb: 0.0,
        }
    }
}

/// Fractional distillation still refining crude oil into refined fuel, bitumen, naphtha, and CO2.
///
/// Port authority (shared with simulation and pipe meshing):
/// - **Crude Oil intake:** back (`pos - facing`) and bottom (`-Y`)
/// - **Refined Fuel output:** front (`pos + facing`)
/// - **Steam heat intake:** left & right sides (perpendicular to `facing`)
/// - **CO2 exhaust output:** top (`+Y`)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistillationStill {
    pub id: String,
    pub pos: BlockPos,
    #[serde(default = "default_still_facing")]
    pub facing: [i32; 3],
    pub crude_mb: f32,
    pub max_crude_mb: f32,
    pub steam_mb: f32,
    pub max_steam_mb: f32,
    pub solid_fuel_secs: f32,
    pub refined_fuel_mb: f32,
    pub max_refined_fuel_mb: f32,
    pub co2_mb: f32,
    pub progress: f32,
    pub bitumen_count: u32,
    pub naphtha_count: u32,
    pub active: bool,
}

impl DistillationStill {
    pub fn new(id: impl Into<String>, pos: BlockPos) -> Self {
        Self {
            id: id.into(),
            pos,
            facing: default_still_facing(),
            crude_mb: 0.0,
            max_crude_mb: 2_000.0,
            steam_mb: 0.0,
            max_steam_mb: 2_000.0,
            solid_fuel_secs: 0.0,
            refined_fuel_mb: 0.0,
            max_refined_fuel_mb: 2_000.0,
            co2_mb: 0.0,
            progress: 0.0,
            bitumen_count: 0,
            naphtha_count: 0,
            active: false,
        }
    }

    #[inline]
    pub fn is_crude_intake_neighbor(&self, nb: BlockPos) -> bool {
        let back = BlockPos {
            x: self.pos.x - self.facing[0],
            y: self.pos.y,
            z: self.pos.z - self.facing[2],
        };
        let bottom = BlockPos {
            x: self.pos.x,
            y: self.pos.y - 1,
            z: self.pos.z,
        };
        nb == back || nb == bottom
    }

    #[inline]
    pub fn is_fuel_output_neighbor(&self, nb: BlockPos) -> bool {
        nb == BlockPos {
            x: self.pos.x + self.facing[0],
            y: self.pos.y,
            z: self.pos.z + self.facing[2],
        }
    }

    #[inline]
    pub fn is_steam_intake_neighbor(&self, nb: BlockPos) -> bool {
        let left = BlockPos {
            x: self.pos.x + self.facing[2],
            y: self.pos.y,
            z: self.pos.z - self.facing[0],
        };
        let right = BlockPos {
            x: self.pos.x - self.facing[2],
            y: self.pos.y,
            z: self.pos.z + self.facing[0],
        };
        nb == left || nb == right
    }

    #[inline]
    pub fn is_exhaust_output_neighbor(&self, nb: BlockPos) -> bool {
        nb == BlockPos {
            x: self.pos.x,
            y: self.pos.y + 1,
            z: self.pos.z,
        }
    }

    #[inline]
    pub fn is_any_port_neighbor(&self, nb: BlockPos) -> bool {
        self.is_crude_intake_neighbor(nb)
            || self.is_fuel_output_neighbor(nb)
            || self.is_steam_intake_neighbor(nb)
            || self.is_exhaust_output_neighbor(nb)
    }
}
