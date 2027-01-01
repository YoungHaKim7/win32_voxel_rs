//! Kin creature instances, overworld entities, ecology predicates, and turn-based battle math.
//!
//! Defines the core data model and deterministic rules for Aetherwork's creature system:
//! - **Instances & partners:** [`KinInstance`] (owned/battle stat block with XP, friendliness,
//!   and size scaling), [`PartnerKinEntity`] (active overworld companion), and [`WildKinEntity`]
//!   (roaming wild creature).
//! - **Traits & mounting:** [`KinNature`] (AI combat/forage/support affinities) and
//!   [`KinRideCapability`] (determined by [`kin_ride_capability`] when `effective_size_scale >= 1.22`).
//! - **Ecology predicates:** [`kin_can_fly`], [`kin_can_swim`], [`kin_can_spawn_in_water`],
//!   [`kin_is_nocturnal`], [`kin_cave_affinity`] / [`kin_is_cave_dweller`],
//!   [`kin_is_lava_tolerant`], [`kin_is_lava_habitat_native`], and [`kin_thermal_season_affinity`].
//! - **Combat & encounters:** [`EncounterState`], [`BattleCommand`], [`BattleActionEvent`],
//!   [`elemental_multiplier`], and [`compute_move_damage`].
//! - **Player health:** [`PlayerHealthState`] tracks player HP, shields, and tick-based i-frames.

use content_loader::{KinBodyArchetype, KinDef, KinRarity, MoveDefPack};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Serde default helper returning `1.0` for `size_scale` on legacy saves.
fn default_one_f32() -> f32 {
    1.0
}

/// Serde default helper returning `35` for `friendliness` on legacy saves.
fn default_friendliness() -> u8 {
    35
}

/// Personality nature of a Kin, influencing its autonomous partner AI affinities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KinNature {
    #[default]
    Brave,
    Curious,
    Gentle,
    Swift,
    Guardian,
    Playful,
    Stoic,
    Fierce,
}

impl KinNature {
    /// Deterministically selects a [`KinNature`] from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        match seed % 8 {
            0 => Self::Brave,
            1 => Self::Curious,
            2 => Self::Gentle,
            3 => Self::Swift,
            4 => Self::Guardian,
            5 => Self::Playful,
            6 => Self::Stoic,
            _ => Self::Fierce,
        }
    }

    /// Human-readable nature name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Brave => "Brave",
            Self::Curious => "Curious",
            Self::Gentle => "Gentle",
            Self::Swift => "Swift",
            Self::Guardian => "Guardian",
            Self::Playful => "Playful",
            Self::Stoic => "Stoic",
            Self::Fierce => "Fierce",
        }
    }

    /// Multiplier for partner combat engagement & damage against aggressive wild Kin.
    pub fn combat_affinity(self) -> f32 {
        match self {
            Self::Fierce => 1.35,
            Self::Brave => 1.25,
            Self::Guardian => 1.20,
            Self::Swift => 1.05,
            Self::Stoic => 1.0,
            Self::Playful => 0.90,
            Self::Curious => 0.85,
            Self::Gentle => 0.75,
        }
    }

    /// Multiplier for partner item-foraging frequency & luck.
    pub fn forage_affinity(self) -> f32 {
        match self {
            Self::Curious => 1.45,
            Self::Playful => 1.30,
            Self::Swift => 1.20,
            Self::Gentle => 1.05,
            Self::Brave => 0.95,
            Self::Guardian => 0.90,
            Self::Stoic => 0.85,
            Self::Fierce => 0.80,
        }
    }

    /// Multiplier for partner cheering / healing support for its trainer.
    pub fn support_affinity(self) -> f32 {
        match self {
            Self::Gentle => 1.45,
            Self::Guardian => 1.35,
            Self::Stoic => 1.20,
            Self::Playful => 1.10,
            Self::Curious => 1.0,
            Self::Brave => 0.95,
            Self::Swift => 0.90,
            Self::Fierce => 0.80,
        }
    }
}

/// Locomotion capability when a Kin is mounted by a player.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KinRideCapability {
    /// Too small to carry a rider.
    #[default]
    None,
    /// Land-only mount.
    Ground,
    /// Capable of sustained aerial flight.
    Fly,
    /// Surface swimmer in water.
    Swim,
    /// Capable of both surface swimming and underwater diving.
    SwimDive,
}

impl KinRideCapability {
    /// Returns `true` if the Kin can be mounted at all.
    pub fn is_rideable(self) -> bool {
        self != Self::None
    }

    /// Returns `true` if the mount supports aerial flight.
    pub fn can_fly(self) -> bool {
        self == Self::Fly
    }

    /// Returns `true` if the mount has boosted aquatic swimming locomotion.
    pub fn can_swim(self) -> bool {
        matches!(self, Self::Swim | Self::SwimDive)
    }

    /// Returns `true` if the mount can actively dive beneath the water surface.
    pub fn can_dive(self) -> bool {
        self == Self::SwimDive
    }

    /// Compact uppercase HUD badge label for this mount capability.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "TOO SMALL",
            Self::Ground => "RIDE",
            Self::Fly => "FLY",
            Self::Swim => "SWIM",
            Self::SwimDive => "SWIM/DIVE",
        }
    }
}

/// Computes the canonical world scale of a Kin species from its archetype, rarity, and ID.
pub fn kin_species_size_scale(
    species_id: &str,
    body_archetype: KinBodyArchetype,
    rarity: KinRarity,
) -> f32 {
    let base: f32 = match body_archetype {
        KinBodyArchetype::Draconic => 1.48,
        KinBodyArchetype::Golem => 1.42,
        KinBodyArchetype::Quadruped => {
            if species_id.contains("kit")
                || species_id.contains("pup")
                || species_id.contains("cub")
                || species_id.contains("mole")
                || species_id.contains("otter")
                || species_id.contains("marten")
            {
                0.85
            } else {
                1.28
            }
        }
        KinBodyArchetype::Avian => {
            if species_id.contains("flutter")
                || species_id.contains("chick")
                || species_id.contains("sparrow")
            {
                0.78
            } else {
                1.30
            }
        }
        KinBodyArchetype::Aquatic => {
            if species_id.contains("tadpole")
                || species_id.contains("carp")
                || species_id.contains("seahorse")
                || species_id.contains("clasp")
                || species_id.contains("star")
                || species_id.contains("bell")
            {
                0.82
            } else {
                1.34
            }
        }
        KinBodyArchetype::Serpent => 1.32,
        KinBodyArchetype::Biped => {
            if species_id.contains("titan")
                || species_id.contains("warden")
                || species_id.contains("brawler")
                || species_id.contains("golem")
            {
                1.40
            } else {
                1.0
            }
        }
        KinBodyArchetype::Insectoid | KinBodyArchetype::Flora | KinBodyArchetype::Spirit => 0.92,
        KinBodyArchetype::Rabbit => 0.82,
        KinBodyArchetype::Feline => {
            if species_id.contains("kit") {
                0.82
            } else {
                1.02
            }
        }
        KinBodyArchetype::Canine => {
            if species_id.contains("pup") {
                0.84
            } else {
                1.08
            }
        }
        KinBodyArchetype::Ungulate => {
            if species_id.contains("colt") || species_id.contains("boar") {
                1.08
            } else {
                1.38
            }
        }
        KinBodyArchetype::Amphibian => 0.88,
        KinBodyArchetype::Crustacean => 0.96,
        KinBodyArchetype::Jellyfish => 0.98,
        KinBodyArchetype::Slime => {
            if species_id.contains("leviathan") {
                1.34
            } else {
                0.90
            }
        }
        KinBodyArchetype::Shellfish => 0.88,
        KinBodyArchetype::Primate => 1.06,
        KinBodyArchetype::Bat => 0.84,
        KinBodyArchetype::Cephalopod => {
            if species_id.contains("kraken") {
                1.68
            } else {
                1.12
            }
        }
        KinBodyArchetype::Manta => 1.22,
        KinBodyArchetype::Turtle => {
            if species_id.contains("magma") {
                1.36
            } else {
                1.08
            }
        }
        KinBodyArchetype::Arachnid => 1.04,
        KinBodyArchetype::Automaton => {
            if species_id.contains("warden") {
                1.62
            } else {
                1.22
            }
        }
        KinBodyArchetype::Sauropod => 1.74,
        KinBodyArchetype::Cetacean => 1.72,
    };
    let rarity_bonus = match rarity {
        KinRarity::Common => 0.0,
        KinRarity::Uncommon => 0.06,
        KinRarity::Rare => 0.12,
        KinRarity::Epic => 0.18,
        KinRarity::Legendary => 0.24,
    };
    (base + rarity_bonus).clamp(0.65, 2.15)
}

/// Determines whether a Kin is large enough to be ridden and which locomotion modes it supports.
pub fn kin_ride_capability(
    species_id: &str,
    primary_element: &str,
    body_archetype: KinBodyArchetype,
    size_scale: f32,
) -> KinRideCapability {
    // Must be large enough to carry a rider!
    if size_scale < 1.22 {
        return KinRideCapability::None;
    }
    if kin_can_fly(species_id, body_archetype) {
        return KinRideCapability::Fly;
    }
    if kin_can_swim(species_id, primary_element, body_archetype) {
        if kin_is_pure_swimmer(species_id, body_archetype) || size_scale >= 1.30 {
            return KinRideCapability::SwimDive;
        }
        return KinRideCapability::Swim;
    }
    KinRideCapability::Ground
}

/// High-level autonomous AI state of an active partner Kin in the overworld.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum PartnerActionState {
    #[default]
    Following,
    Idle,
    Attacking,
    Foraging,
    Cheering,
    Mounted,
    Resting,
    Panicking,
}

impl PartnerActionState {
    /// Compact uppercase HUD label for this partner state.
    pub fn label(self) -> &'static str {
        match self {
            Self::Following => "FOLLOWING",
            Self::Idle => "IDLE",
            Self::Attacking => "DEFENDING",
            Self::Foraging => "FORAGING",
            Self::Cheering => "CHEERING",
            Self::Mounted => "MOUNTED",
            Self::Resting => "RESTING",
            Self::Panicking => "PANICKING",
        }
    }
}

/// Replicated overworld state of a player's active deployed partner Kin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartnerKinEntity {
    /// Network ID of the owning player.
    pub owner_player_id: u64,
    /// Unique instance ID matching the underlying [`KinInstance::uid`].
    pub kin_uid: u64,
    /// Content species identifier (e.g., `"aetherwork:cinderkit"`).
    pub species_id: String,
    /// Display name of the partner Kin.
    pub name: String,
    /// Primary elemental affinity.
    pub primary_element: String,
    /// Optional secondary elemental affinity.
    #[serde(default)]
    pub secondary_element: Option<String>,
    /// Anatomical body archetype used for procedural rigging and animations.
    #[serde(default)]
    pub body_archetype: KinBodyArchetype,
    /// Effective world-space visual scale multiplier.
    #[serde(default = "default_one_f32")]
    pub size_scale: f32,
    /// Personality nature governing autonomous AI weights.
    #[serde(default)]
    pub nature: KinNature,
    /// Bond level in `[0, 100]`.
    #[serde(default = "default_friendliness")]
    pub friendliness: u8,
    /// Current level.
    pub level: u32,
    /// Current hit points.
    pub hp: u32,
    /// Maximum hit points.
    pub max_hp: u32,
    /// World-space `[x, y, z]` position.
    pub pos: [f32; 3],
    /// Facing yaw angle in radians.
    pub yaw: f32,
    /// Current locomotion/idle animation behavior.
    #[serde(default)]
    pub behavior: KinBehavior,
    /// Current high-level partner AI task.
    #[serde(default)]
    pub action_state: PartnerActionState,
    /// Cached mount capability for this partner.
    #[serde(default)]
    pub ride_capability: KinRideCapability,
    /// Remaining ticks for the partner's attack lunge animation.
    #[serde(default)]
    pub attack_anim_ticks: u16,
    /// Optional short status text describing the partner's latest action (e.g., forage find).
    #[serde(default)]
    pub last_action_text: Option<String>,
}

/// Temperament of a wild Kin toward nearby players.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KinDisposition {
    /// Ignores or flees from players unless provoked.
    #[default]
    Docile,
    /// Watches players cautiously and may engage if approached closely.
    Wary,
    /// Actively pursues and attacks nearby players on sight.
    Aggressive,
}

impl KinDisposition {
    /// Compact uppercase HUD label for this disposition.
    pub fn label(self) -> &'static str {
        match self {
            KinDisposition::Docile => "DOCILE",
            KinDisposition::Wary => "WARY",
            KinDisposition::Aggressive => "AGGRESSIVE",
        }
    }
}

/// Player survival health, shield, and combat feedback timers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlayerHealthState {
    /// Current hit points.
    pub hp: f32,
    /// Maximum hit points (including species/class bonuses).
    pub max_hp: f32,
    /// Current temporary shield HP absorbed before `hp`.
    pub shield_hp: f32,
    /// Remaining post-hit invulnerability ticks (i-frames).
    #[serde(default)]
    pub invuln_ticks: u32,
    /// Remaining cooldown ticks before shield ability can be reactivated.
    #[serde(default)]
    pub shield_cooldown_ticks: u32,
    /// Remaining ticks to display the red damage screen/HUD flash.
    #[serde(default)]
    pub damage_flash_ticks: u32,
}

impl Default for PlayerHealthState {
    fn default() -> Self {
        Self {
            hp: 100.0,
            max_hp: 100.0,
            shield_hp: 0.0,
            invuln_ticks: 0,
            shield_cooldown_ticks: 0,
            damage_flash_ticks: 0,
        }
    }
}

/// Persistent, individual Kin stat block stored in a player's roster or active encounter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KinInstance {
    /// Globally unique instance identifier.
    pub uid: u64,
    /// Content species identifier.
    pub species_id: String,
    /// Display name (defaults to species name).
    pub name: String,
    /// Bestiary / Kin-dex number.
    #[serde(default)]
    pub dex_number: u16,
    /// Rarity tier affecting stat scaling and size.
    #[serde(default)]
    pub rarity: KinRarity,
    /// Base tendency `[0.0, 1.0]` to spawn as aggressive in the wild.
    #[serde(default)]
    pub aggression_tendency: f32,
    /// Anatomical body archetype.
    #[serde(default)]
    pub body_archetype: KinBodyArchetype,
    /// Elemental types (1 or 2) used for STAB and defensive effectiveness.
    pub elements: Vec<String>,
    /// Current level (`>= 1`).
    pub level: u32,
    /// Experience points accumulated toward the next level (`level * 25`).
    pub xp: u32,
    /// Current hit points.
    pub hp: u32,
    /// Maximum hit points.
    pub max_hp: u32,
    /// Physical attack stat.
    pub attack: u32,
    /// Physical defense stat.
    pub defense: u32,
    /// Special (energy) attack stat.
    pub sp_attack: u32,
    /// Special (energy) defense stat.
    pub sp_defense: u32,
    /// Turn-order speed stat.
    pub speed: u32,
    /// Base capture difficulty (`0..=255`, higher is easier to catch).
    pub catch_rate: u8,
    /// List of known move IDs.
    pub moves: Vec<String>,
    /// Optional active status condition name.
    pub status: Option<String>,
    /// Personality nature.
    #[serde(default)]
    pub nature: KinNature,
    /// Trainer bond level in `[0, 100]`.
    #[serde(default = "default_friendliness")]
    pub friendliness: u8,
    /// Base world-space size scale before level growth.
    #[serde(default = "default_one_f32")]
    pub size_scale: f32,
}

impl KinInstance {
    /// Instantiates a [`KinInstance`] from a content [`KinDef`] at `level` with `moves`.
    ///
    /// Scales base stats by rarity multiplier and level, and derives a deterministic [`KinNature`]
    /// from `uid` and `dex_number`.
    pub fn from_def(uid: u64, def: &KinDef, level: u32, moves: Vec<String>) -> Self {
        let lvl = level.max(1);
        let mult = def.rarity.stat_multiplier();
        let scale_hp = |base: u32| {
            let scaled = (base as f32 * mult).round() as u32;
            ((scaled * 2 * lvl) / 100) + lvl + 12
        };
        let scale_stat = |base: u32| {
            let scaled = (base as f32 * mult).round() as u32;
            ((scaled * 2 * lvl) / 100) + 6
        };
        let max_hp = scale_hp(def.base_hp);
        let size_scale = if def.size_scale > 0.0 {
            def.size_scale.clamp(0.55, 2.2)
        } else {
            kin_species_size_scale(&def.id, def.body_archetype, def.rarity)
        };
        Self {
            uid,
            species_id: def.id.clone(),
            name: def.name.clone(),
            dex_number: def.dex_number,
            rarity: def.rarity,
            aggression_tendency: def.aggression_tendency,
            body_archetype: def.body_archetype,
            elements: def.elements.clone(),
            level: lvl,
            xp: 0,
            hp: max_hp,
            max_hp,
            attack: scale_stat(def.base_attack),
            defense: scale_stat(def.base_defense),
            sp_attack: scale_stat(def.base_sp_attack),
            sp_defense: scale_stat(def.base_sp_defense),
            speed: scale_stat(def.base_speed),
            catch_rate: def.catch_rate,
            moves,
            status: None,
            nature: KinNature::from_seed(uid ^ (def.dex_number as u64).wrapping_mul(31)),
            friendliness: default_friendliness(),
            size_scale,
        }
    }

    /// Creates the fallback Lv. 5 starter Cinderkit when content packs are not queried.
    pub fn starter_default(uid: u64) -> Self {
        Self {
            uid,
            species_id: "aetherwork:cinderkit".into(),
            name: "Cinderkit".into(),
            dex_number: 4,
            rarity: KinRarity::Common,
            aggression_tendency: 0.25,
            body_archetype: KinBodyArchetype::Quadruped,
            elements: vec!["Ember".into(), "Beast".into()],
            level: 5,
            xp: 0,
            hp: 24,
            max_hp: 24,
            attack: 13,
            defense: 11,
            sp_attack: 13,
            sp_defense: 11,
            speed: 14,
            catch_rate: 120,
            moves: vec![
                "aetherwork:cinder_claw".into(),
                "aetherwork:arc_spark".into(),
            ],
            status: None,
            nature: KinNature::Brave,
            friendliness: 45,
            size_scale: 0.90,
        }
    }

    /// Returns the world scale of this Kin including level-based growth (up to `+0.18` at Lv. 31+).
    pub fn effective_size_scale(&self) -> f32 {
        // Slightly grows with level too (up to +18% at Lv.30+)
        let level_growth = ((self.level.saturating_sub(1) as f32) * 0.006).min(0.18);
        self.size_scale + level_growth
    }

    /// Computes this Kin's current [`KinRideCapability`] based on species, element, and effective size.
    pub fn ride_capability(&self) -> KinRideCapability {
        let primary = self.elements.first().map(String::as_str).unwrap_or("Beast");
        kin_ride_capability(
            &self.species_id,
            primary,
            self.body_archetype,
            self.effective_size_scale(),
        )
    }

    /// Returns `true` if this Kin is currently large enough and eligible to be ridden.
    pub fn is_rideable(&self) -> bool {
        self.ride_capability().is_rideable()
    }

    /// Adjusts `friendliness` by `delta`, clamping to `[0, 100]`.
    pub fn add_friendliness(&mut self, delta: i16) {
        let next = (self.friendliness as i16 + delta).clamp(0, 100);
        self.friendliness = next as u8;
    }

    /// Grants `amount` XP and levels up (at most once per call) if `xp >= level * 25`.
    ///
    /// Returns `true` if a level-up occurred (which also restores HP to the new `max_hp`).
    pub fn grant_xp(&mut self, amount: u32) -> bool {
        self.xp += amount;
        let threshold = self.level * 25;
        if self.xp >= threshold {
            self.xp -= threshold;
            self.level += 1;
            self.max_hp += 3;
            self.hp = self.max_hp;
            self.attack += 2;
            self.defense += 1;
            self.sp_attack += 2;
            self.sp_defense += 1;
            self.speed += 2;
            return true;
        }
        false
    }
}

/// Overworld locomotion or ambient activity state for a Kin entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum KinBehavior {
    #[default]
    Walking,
    Flying,
    Swimming,
    Feeding,
    Roosting,
    Sleeping,
    Stalking,
    Panicking,
}

impl KinBehavior {
    /// Compact uppercase HUD/debug label for this behavior.
    pub fn label(self) -> &'static str {
        match self {
            Self::Walking => "WALKING",
            Self::Flying => "FLYING",
            Self::Swimming => "SWIMMING",
            Self::Feeding => "FEEDING",
            Self::Roosting => "ROOSTING",
            Self::Sleeping => "SLEEPING",
            Self::Stalking => "STALKING",
            Self::Panicking => "PANICKING",
        }
    }
}

/// Returns `true` if the species is capable of sustained flight.
///
/// Flightless `Avian` runners (`reed_duelist`, `steppe_runner`, `gale_strider`) and `slime`
/// spirits are explicitly excluded.
pub fn kin_can_fly(species_id: &str, body_archetype: KinBodyArchetype) -> bool {
    match body_archetype {
        KinBodyArchetype::Avian => !matches!(
            species_id,
            "aetherwork:reed_duelist" | "aetherwork:steppe_runner" | "aetherwork:gale_strider"
        ),
        KinBodyArchetype::Draconic | KinBodyArchetype::Bat => true,
        KinBodyArchetype::Insectoid => {
            species_id.contains("moth")
                || species_id.contains("hornet")
                || species_id.contains("gnat")
        }
        KinBodyArchetype::Spirit => !species_id.contains("slime"),
        KinBodyArchetype::Automaton => {
            matches!(
                species_id,
                "aetherwork:relay_drone" | "aetherwork:surge_warden"
            )
        }
        _ => species_id == "aetherwork:sky_serpent",
    }
}

/// Returns `true` if the species is an obligate aquatic swimmer (fish, jellyfish, ammonites,
/// cephalopods, mantas, cetaceans, etc.) rather than an amphibious mammal/drake/turtle.
pub fn kin_is_pure_swimmer(species_id: &str, body_archetype: KinBodyArchetype) -> bool {
    matches!(
        species_id,
        "aetherwork:galefin"
            | "aetherwork:pond_tadpole"
            | "aetherwork:brine_bell"
            | "aetherwork:abyss_medusa"
            | "aetherwork:shell_clasp"
            | "aetherwork:frost_spired_clam"
            | "aetherwork:coral_seahorse"
            | "aetherwork:coral_seadragon"
            | "aetherwork:fin_dancer"
            | "aetherwork:monarch_koi"
            | "aetherwork:prism_star"
            | "aetherwork:astral_star"
            | "aetherwork:river_carp"
            | "aetherwork:cascade_darter"
            | "aetherwork:storm_serpent"
            | "aetherwork:glacier_plesio"
            | "aetherwork:spiral_fossil"
            | "aetherwork:abyss_ammonite"
    ) || (matches!(
        body_archetype,
        KinBodyArchetype::Aquatic
            | KinBodyArchetype::Jellyfish
            | KinBodyArchetype::Shellfish
            | KinBodyArchetype::Cephalopod
            | KinBodyArchetype::Manta
            | KinBodyArchetype::Cetacean
    ) && !matches!(
        species_id,
        "aetherwork:tide_otter"
            | "aetherwork:surge_marten"
            | "aetherwork:eddy_bill"
            | "aetherwork:cataract_drake"
            | "aetherwork:slush_pup"
            | "aetherwork:glacial_walrus"
            | "aetherwork:coral_hermit"
    ))
}

/// Returns `true` if the species can swim in water (obligate swimmers, aquatic/jellyfish/shellfish/
/// cephalopod/manta/cetacean/amphibian archetypes, non-Ember turtles, and amphibious exceptions).
pub fn kin_can_swim(
    species_id: &str,
    primary_element: &str,
    body_archetype: KinBodyArchetype,
) -> bool {
    kin_is_pure_swimmer(species_id, body_archetype)
        || matches!(
            body_archetype,
            KinBodyArchetype::Aquatic
                | KinBodyArchetype::Jellyfish
                | KinBodyArchetype::Shellfish
                | KinBodyArchetype::Cephalopod
                | KinBodyArchetype::Manta
                | KinBodyArchetype::Cetacean
        )
        || (body_archetype == KinBodyArchetype::Amphibian
            && !primary_element.eq_ignore_ascii_case("Ember")
            && species_id != "aetherwork:sulfur_newt")
        || (body_archetype == KinBodyArchetype::Turtle
            && !primary_element.eq_ignore_ascii_case("Ember")
            && !species_id.contains("magma")
            && !species_id.contains("icicle"))
        || matches!(
            species_id,
            "aetherwork:swirl_toad" | "aetherwork:tsunami_brawler" | "aetherwork:conduit_crawler"
        )
}

/// Returns whether a Kin species is ecologically suited to spawn inside a water column of `water_depth` blocks.
/// Deep/open ocean (`water_depth >= 4`) restricts spawning to true ocean/aquatic swimmers and marine mammals,
/// keeping marsh amphibians, freshwater tadpoles, beach crabs, and land Kin out of the open ocean.
pub fn kin_can_spawn_in_water(
    species_id: &str,
    primary_element: &str,
    body_archetype: KinBodyArchetype,
    water_depth: i32,
) -> bool {
    if !kin_can_swim(species_id, primary_element, body_archetype) {
        return false;
    }
    if body_archetype == KinBodyArchetype::Cetacean {
        return water_depth >= 5;
    }
    if matches!(
        body_archetype,
        KinBodyArchetype::Cephalopod | KinBodyArchetype::Manta
    ) {
        return water_depth >= 3;
    }
    if body_archetype == KinBodyArchetype::Turtle {
        if water_depth < 2 {
            return false;
        }
        if species_id == "aetherwork:lotus_terrapin" && water_depth >= 6 {
            return false;
        }
        return true;
    }
    if species_id == "aetherwork:conduit_crawler" {
        return water_depth >= 2;
    }
    if water_depth >= 6 && species_id == "aetherwork:pond_tadpole" {
        return false;
    }
    if water_depth >= 4 {
        return kin_is_pure_swimmer(species_id, body_archetype)
            || matches!(
                species_id,
                "aetherwork:glacial_walrus" | "aetherwork:slush_pup" | "aetherwork:tide_otter"
            );
    }
    true
}

/// Returns `true` if the species is nocturnal (Shadow/Mystic elements, Spirit/Bat/Cephalopod/Arachnid
/// archetypes, or nocturnal-themed IDs such as moths, bats, owls, and spectral Kin).
pub fn kin_is_nocturnal(
    species_id: &str,
    primary_element: &str,
    body_archetype: KinBodyArchetype,
) -> bool {
    matches!(primary_element, "Shadow" | "Mystic")
        || matches!(
            body_archetype,
            KinBodyArchetype::Spirit
                | KinBodyArchetype::Bat
                | KinBodyArchetype::Cephalopod
                | KinBodyArchetype::Arachnid
        )
        || species_id.contains("moth")
        || species_id.contains("bat")
        || species_id.contains("owl")
        || species_id.contains("dusk")
        || species_id.contains("void")
        || species_id.contains("abyss")
        || species_id.contains("night")
        || species_id.contains("shade")
        || species_id.contains("spectral")
        || species_id.contains("astral")
}

/// Returns subterranean cave-dwelling spawn affinity (`0` = surface/ocean only, higher = iconic cave dweller).
pub fn kin_cave_affinity(
    species_id: &str,
    elements: &[String],
    preferred_biomes: &[String],
    body_archetype: KinBodyArchetype,
) -> u32 {
    if kin_is_pure_swimmer(species_id, body_archetype)
        || matches!(
            body_archetype,
            KinBodyArchetype::Aquatic
                | KinBodyArchetype::Jellyfish
                | KinBodyArchetype::Shellfish
                | KinBodyArchetype::Cephalopod
                | KinBodyArchetype::Manta
                | KinBodyArchetype::Cetacean
        )
    {
        return 0;
    }
    if preferred_biomes
        .iter()
        .any(|b| crate::caves::CaveBiome::from_id(b).is_some())
    {
        return 10;
    }
    if matches!(
        species_id,
        "aetherwork:cave_flutter"
            | "aetherwork:loam_mole"
            | "aetherwork:slate_chunk"
            | "aetherwork:pebble_kin"
            | "aetherwork:dusk_gnat"
            | "aetherwork:phosphor_moth"
            | "aetherwork:prism_slime"
            | "aetherwork:iron_burrow"
            | "aetherwork:mist_specter"
            | "aetherwork:canyon_cub"
            | "aetherwork:mossling"
            | "aetherwork:iron_husk"
            | "aetherwork:bog_ooze"
    ) {
        return 10;
    }
    if matches!(
        species_id,
        "aetherwork:dusk_fang"
            | "aetherwork:quartz_wyrm"
            | "aetherwork:basalt_roll"
            | "aetherwork:tremor_trio"
            | "aetherwork:obsidian_scorp"
            | "aetherwork:caldera_golem"
            | "aetherwork:hex_wraith"
            | "aetherwork:lantern_seer"
            | "aetherwork:cairn_warden"
            | "aetherwork:anvil_titan"
    ) {
        return 2;
    }
    if preferred_biomes.iter().any(|b| {
        b.contains("cave")
            || b.contains("cavern")
            || b.contains("grotto")
            || b.contains("crystal_cove")
    }) {
        return 6;
    }
    let _ = (elements, body_archetype);
    0
}

/// Convenience predicate returning `true` when [`kin_cave_affinity`] is non-zero.
#[inline]
pub fn kin_is_cave_dweller(
    species_id: &str,
    elements: &[String],
    preferred_biomes: &[String],
    body_archetype: KinBodyArchetype,
) -> bool {
    kin_cave_affinity(species_id, elements, preferred_biomes, body_archetype) > 0
}

/// Returns `true` if a Kin's elements grant immunity to lava damage and magma scorching
/// (`"Ember"`, `"Stone"`, or `"Terra"`, excluding `"Frost"`/`"Flora"` hybrids and non-Ember
/// `"Tide"`+`"Stone"`/`"Terra"` hybrids).
#[inline]
pub fn kin_is_lava_tolerant(primary_element: &str, secondary_element: Option<&str>) -> bool {
    let is_el = |target: &str| {
        primary_element.eq_ignore_ascii_case(target)
            || secondary_element.is_some_and(|s| s.eq_ignore_ascii_case(target))
    };
    let has_ember = is_el("Ember");
    let has_stone = is_el("Stone") || is_el("Terra");
    if is_el("Frost") || is_el("Flora") {
        return false;
    }
    if is_el("Tide") && !has_ember {
        return false;
    }
    has_ember || has_stone
}

/// Returns `true` if a species is ecologically adapted to spawn near lava, magma crusts,
/// volcanoes, or hydrothermal lava chambers.
///
/// Requires `Ember` or `Stone`/`Terra`, explicitly excludes `Frost`, `Flora`, and `Tide` hybrids,
/// and requires either `Ember` affinity or an explicit volcanic/magma habitat or species whitelist.
pub fn kin_is_lava_habitat_native(
    species_id: &str,
    elements: &[String],
    preferred_biomes: &[String],
) -> bool {
    let has_ember = elements.iter().any(|e| e.eq_ignore_ascii_case("Ember"));
    let has_stone = elements
        .iter()
        .any(|e| e.eq_ignore_ascii_case("Stone") || e.eq_ignore_ascii_case("Terra"));
    if !has_ember && !has_stone {
        return false;
    }
    if elements.iter().any(|e| {
        e.eq_ignore_ascii_case("Frost")
            || e.eq_ignore_ascii_case("Flora")
            || e.eq_ignore_ascii_case("Tide")
    }) {
        return false;
    }
    if has_ember {
        return true;
    }
    if matches!(
        species_id,
        "aetherwork:basalt_roll"
            | "aetherwork:slate_chunk"
            | "aetherwork:caldera_golem"
            | "aetherwork:obsidian_scorp"
            | "aetherwork:pyro_serpent"
            | "aetherwork:magma_tortoise"
            | "aetherwork:cinder_weaver"
            | "aetherwork:basalt_bront"
            | "aetherwork:sulfur_newt"
            | "aetherwork:forge_automaton"
            | "aetherwork:quartz_wyrm"
    ) {
        return true;
    }
    preferred_biomes.iter().any(|b| {
        matches!(
            b.as_str(),
            "aetherwork:magma_vent"
                | "aetherwork:sulfur_fumarole"
                | "aetherwork:obsidian_abyss"
                | "aetherwork:basalt_column_hall"
                | "aetherwork:brass_vein_foundry_cavern"
                | "aetherwork:sulfur_caldera"
                | "aetherwork:obsidian_wastes"
                | "aetherwork:scoria_fields"
                | "aetherwork:volcanic_crags"
                | "aetherwork:cinder_dunes"
                | "aetherwork:basalt_columns"
                | "aetherwork:fumarole_steppe"
                | "aetherwork:geothermal_terrace"
        )
    })
}

/// Evaluates climate, season, aquatic temperature, and lava-proximity suitability for spawning
/// `def`. Returns `0` to hard-exclude an ecologically incompatible species, or `1..=10` weight.
pub fn kin_thermal_season_affinity(
    def: &KinDef,
    effective_temp_c: f32,
    season_str: &str,
    is_water: bool,
    near_lava: bool,
) -> u32 {
    let has_el = |name: &str| def.elements.iter().any(|e| e.eq_ignore_ascii_case(name));
    let has_ember = has_el("Ember");
    let has_stone = has_el("Stone") || has_el("Terra");
    let has_frost = has_el("Frost");
    let has_flora = has_el("Flora");
    let has_volt = has_el("Volt");
    let has_gale = has_el("Gale");
    let has_aether = has_el("Aether");
    let prefers_winter = def
        .preferred_seasons
        .iter()
        .any(|s| s.eq_ignore_ascii_case("Winter"));
    let prefers_summer = def
        .preferred_seasons
        .iter()
        .any(|s| s.eq_ignore_ascii_case("Summer"));
    let is_winter_specialist = prefers_winter && !prefers_summer;
    let in_season = def
        .preferred_seasons
        .iter()
        .any(|s| s.eq_ignore_ascii_case(season_str));

    if near_lava {
        if !kin_is_lava_habitat_native(&def.id, &def.elements, &def.preferred_biomes) {
            return 0;
        }
        return if has_ember && has_stone {
            8
        } else if has_ember {
            6
        } else {
            4
        };
    }

    if is_water {
        if effective_temp_c <= 4.0 {
            if matches!(
                def.id.as_str(),
                "aetherwork:swirl_toad" | "aetherwork:sulfur_newt"
            ) {
                return 0;
            }
            let cold_water_ok = has_frost
                || is_winter_specialist
                || def.preferred_biomes.iter().any(|b| {
                    matches!(
                        b.as_str(),
                        "aetherwork:polar_pack_ice_sea"
                            | "aetherwork:mirror_alpine_tarn"
                            | "aetherwork:sapphire_open_ocean"
                            | "aetherwork:abyssal_biolume_trench"
                            | "aetherwork:sunken_conduit_trench"
                            | "aetherwork:emerald_fjord_shore"
                    )
                });
            if !cold_water_ok {
                return 0;
            }
            let mut w = if has_frost { 6 } else { 2 };
            if is_winter_specialist {
                w += 3;
            }
            if in_season {
                w += 1;
            }
            return w.min(10);
        }
        if effective_temp_c >= 21.0 {
            if has_frost
                || matches!(
                    def.id.as_str(),
                    "aetherwork:slush_pup"
                        | "aetherwork:glacial_walrus"
                        | "aetherwork:glacier_plesio"
                        | "aetherwork:frost_spired_clam"
                        | "aetherwork:glacier_narwhal"
                )
            {
                return 0;
            }
            let mut w = 2;
            if in_season {
                w += 3;
            }
            if prefers_summer {
                w += 2;
            }
            return w.min(10);
        }
        if effective_temp_c >= 16.0 && has_frost {
            return 0;
        }
        return if in_season { 5 } else { 2 };
    }

    // Dry land & caves
    if effective_temp_c <= 2.0 {
        if has_ember {
            if effective_temp_c <= -1.0 {
                return 0;
            }
            if def.id != "aetherwork:cinderkit" || !season_str.eq_ignore_ascii_case("Winter") {
                return 0;
            }
        }
        if effective_temp_c <= -1.0 && !has_frost && !is_winter_specialist && has_flora {
            return 0;
        }
        if season_str.eq_ignore_ascii_case("Winter")
            && !is_winter_specialist
            && !has_frost
            && (has_flora
                || matches!(
                    def.body_archetype,
                    KinBodyArchetype::Insectoid | KinBodyArchetype::Amphibian
                ))
        {
            return 0;
        }
        let mut w = 1;
        if has_frost {
            w += 5;
        }
        if is_winter_specialist {
            w += 4;
        } else if has_stone || has_aether || def.body_archetype == KinBodyArchetype::Automaton {
            w += 1;
        }
        return w.min(10);
    }

    if effective_temp_c >= 24.0 {
        if has_frost {
            return 0;
        }
        let mut w = 1;
        if has_ember || has_stone || has_volt {
            w += 3;
        }
        if has_flora || has_gale {
            w += 2;
        }
        if prefers_summer {
            w += 3;
        }
        if in_season {
            w += 1;
        }
        return w.min(10);
    }

    // Mild / Cool band (2.0 < effective_temp_c < 24.0)
    if effective_temp_c >= 16.0 && has_frost {
        return 0;
    }
    if season_str.eq_ignore_ascii_case("Winter")
        && effective_temp_c <= 5.0
        && !prefers_winter
        && (has_flora
            || matches!(
                def.body_archetype,
                KinBodyArchetype::Insectoid | KinBodyArchetype::Amphibian
            ))
    {
        return 0;
    }
    let mut w = if in_season { 4 } else { 1 };
    if season_str.eq_ignore_ascii_case("Winter") && prefers_winter {
        w += 3;
    }
    if effective_temp_c < 10.0 && has_frost {
        w += 3;
    }
    w.min(10)
}

/// Replicated overworld state of a wild Kin entity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WildKinEntity {
    /// Unique server-assigned entity ID.
    pub id: u64,
    /// Content species identifier.
    pub species_id: String,
    /// Display name.
    pub name: String,
    /// Primary elemental affinity.
    pub primary_element: String,
    /// Optional secondary elemental affinity.
    #[serde(default)]
    pub secondary_element: Option<String>,
    /// Bestiary / Kin-dex number.
    #[serde(default)]
    pub dex_number: u16,
    /// Rarity tier.
    #[serde(default)]
    pub rarity: KinRarity,
    /// Current behavioral temperament toward players.
    #[serde(default)]
    pub disposition: KinDisposition,
    /// Base aggression probability `[0.0, 1.0]`.
    #[serde(default)]
    pub aggression_tendency: f32,
    /// Anatomical body archetype.
    #[serde(default)]
    pub body_archetype: KinBodyArchetype,
    /// World-space visual scale multiplier.
    #[serde(default = "default_one_f32")]
    pub size_scale: f32,
    /// Overworld contact/melee damage dealt when aggressive.
    #[serde(default)]
    pub attack_damage: f32,
    /// Remaining ticks until this wild Kin can perform another overworld attack.
    #[serde(default)]
    pub attack_cooldown_ticks: u32,
    /// Wild Kin level.
    pub level: u32,
    /// World-space `[x, y, z]` position.
    pub pos: [f32; 3],
    /// Facing yaw angle in radians.
    pub yaw: f32,
    /// Current hit points.
    pub hp: u32,
    /// Maximum hit points.
    pub max_hp: u32,
    /// Current overworld locomotion/ambient behavior.
    #[serde(default)]
    pub behavior: KinBehavior,
    /// Remaining ticks in the current behavior state before re-evaluating.
    #[serde(default)]
    pub behavior_ticks: u16,
}

/// Player input command submitted during a turn-based Kin battle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BattleCommand {
    /// Execute move at index `usize` in the active Kin's `moves` list.
    UseMove(usize),
    /// Throw a capture orb at the wild Kin.
    ThrowCaptureOrb,
    /// Swap to the roster Kin at index `usize`.
    SwitchKin(usize),
    /// Consume a healing item on the active Kin.
    UseHealItem,
    /// Attempt to flee from the encounter.
    Flee,
}

/// High-level category of a resolved turn action for UI/VFX playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BattleActionKind {
    Attack,
    ThrowOrb,
    Heal,
    Switch,
    Flee,
}

/// Visual animation and particle style selected for a battle move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BattleAttackStyle {
    #[default]
    PhysicalSlam,
    PhysicalBite,
    PhysicalSlash,
    EnergyStream,
    EnergyVortex,
}

/// Zero-allocation ASCII case-insensitive substring check used by move style classification.
#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

impl BattleAttackStyle {
    /// Classifies any move into a distinct physical or energy animation & particle style
    /// based on its category (`Physical` vs `Special`) and descriptive name.
    pub fn from_move(move_name: &str, category: &str) -> Self {
        let has = |pat: &str| contains_ascii_ignore_case(move_name, pat);
        let is_special = category.eq_ignore_ascii_case("Special");
        if is_special
            || has("blast")
            || has("beam")
            || has("breath")
            || has("jet")
            || has("spark")
            || has("flame")
            || has("fire")
            || has("bolt")
            || has("shard")
            || has("petal")
            || has("nova")
            || has("pulse")
            || has("burst")
            || has("hex")
            || has("cyclone")
            || has("maelstrom")
        {
            if has("nova")
                || has("cyclone")
                || has("maelstrom")
                || has("hex")
                || has("pulse")
                || has("burst")
            {
                Self::EnergyVortex
            } else {
                Self::EnergyStream
            }
        } else if has("bite") || has("fang") || has("crunch") || has("chomp") {
            Self::PhysicalBite
        } else if has("claw") || has("slash") || has("cleave") || has("swipe") || has("cut") {
            Self::PhysicalSlash
        } else {
            Self::PhysicalSlam
        }
    }

    /// Returns `true` for energy-based particle styles (`EnergyStream` or `EnergyVortex`).
    pub fn is_energy(self) -> bool {
        matches!(self, Self::EnergyStream | Self::EnergyVortex)
    }
}

/// Recorded outcome of a single actor's turn in an encounter, used by the client to drive
/// battle animations, floating damage numbers, and particle effects.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BattleActionEvent {
    /// `true` if performed by the player's side; `false` if by the wild enemy.
    pub actor_is_player: bool,
    /// Action category.
    pub kind: BattleActionKind,
    /// Animation/particle style for attacks.
    #[serde(default)]
    pub attack_style: BattleAttackStyle,
    /// Display name of the move or action.
    pub move_name: String,
    /// Elemental type of the move (used for VFX tinting).
    pub element: String,
    /// Final HP damage dealt.
    pub damage: u32,
    /// Elemental effectiveness multiplier (`> 1.0` super-effective, `< 1.0` resisted).
    pub effectiveness: f32,
    /// HP restored (for heal actions).
    pub healed_hp: u32,
    /// `true` if a capture orb succeeded on this action.
    pub captured: bool,
}

/// Terminal or ongoing resolution status of a turn-based encounter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EncounterOutcome {
    Ongoing,
    Captured,
    Victory,
    Defeat,
    Fled,
}

/// Full replicated state of an active turn-based Kin encounter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EncounterState {
    /// Unique encounter session ID.
    pub id: u64,
    /// Participating player ID.
    pub player_id: u64,
    /// Overworld [`WildKinEntity::id`] of the encountered wild Kin.
    pub wild_entity_id: u64,
    /// Active player Kin stat block.
    pub player_kin: KinInstance,
    /// Wild enemy Kin stat block.
    pub enemy_kin: KinInstance,
    /// Current 1-based turn counter.
    pub turn: u32,
    /// Current encounter outcome.
    pub outcome: EncounterOutcome,
    /// Recent combat log lines for the battle UI.
    pub last_log: Vec<String>,
    /// Index of `player_kin` in the player's roster.
    #[serde(default)]
    pub active_roster_index: usize,
    /// Most recent action taken by the player side, for client VFX playback.
    #[serde(default)]
    pub last_player_action: Option<BattleActionEvent>,
    /// Most recent action taken by the enemy side, for client VFX playback.
    #[serde(default)]
    pub last_enemy_action: Option<BattleActionEvent>,
}

/// Computes the combined elemental effectiveness multiplier of `move_element` against all
/// `defender_elements` (`1.5×` / `1.25×` strong, `0.75×` resisted, `1.0×` neutral).
pub fn elemental_multiplier(move_element: &str, defender_elements: &[String]) -> f32 {
    let mut mult: f32 = 1.0;
    for def_el in defender_elements {
        let m = match (move_element, def_el.as_str()) {
            ("Volt", "Tide") | ("Volt", "Aether") | ("Volt", "Gale") => 1.5,
            ("Ember", "Flora") | ("Ember", "Frost") | ("Ember", "Beast") => 1.5,
            ("Tide", "Ember") | ("Tide", "Terra") | ("Tide", "Stone") => 1.5,
            ("Flora", "Tide") | ("Flora", "Terra") | ("Flora", "Stone") => 1.5,
            ("Frost", "Flora") | ("Frost", "Gale") | ("Frost", "Draconic") => 1.5,
            ("Gale", "Ember") | ("Gale", "Flora") | ("Gale", "Beast") => 1.5,
            ("Stone", "Volt") | ("Stone", "Ember") | ("Stone", "Frost") => 1.5,
            ("Aether", "Shadow") | ("Aether", "Mystic") => 1.5,
            ("Shadow", "Aether") | ("Shadow", "Mystic") => 1.5,
            ("Draconic", "Draconic") | ("Draconic", "Aether") => 1.5,
            ("Mystic", "Shadow") | ("Mystic", "Beast") => 1.5,
            ("Beast", "Frost") | ("Beast", "Stone") => 1.25,
            ("Ember", "Tide")
            | ("Tide", "Flora")
            | ("Volt", "Terra")
            | ("Volt", "Stone")
            | ("Flora", "Ember")
            | ("Stone", "Flora")
            | ("Draconic", "Stone")
            | ("Draconic", "Frost")
            | ("Mystic", "Mystic")
            | ("Mystic", "Aether") => 0.75,
            _ => 1.0,
        };
        mult *= m;
    }
    mult
}

/// Picks up to 3 deterministic default move IDs from `pack_moves` matching `elements`,
/// falling back to any 2 pack moves or `"aetherwork:cinder_claw"` if `pack_moves` is empty.
pub fn default_moves_for_elements(
    elements: &[String],
    pack_moves: &HashMap<String, MoveDefPack>,
) -> Vec<String> {
    let mut chosen: Vec<String> = pack_moves
        .values()
        .filter(|m| elements.iter().any(|e| e.eq_ignore_ascii_case(&m.element)))
        .map(|m| m.id.clone())
        .collect();
    // Sort move IDs before truncating so move selection is deterministic across HashMap iteration orders.
    chosen.sort();
    chosen.truncate(3);
    if chosen.is_empty() {
        let mut all_keys: Vec<String> = pack_moves.keys().cloned().collect();
        all_keys.sort();
        all_keys.truncate(2);
        chosen = all_keys;
    }
    if chosen.is_empty() {
        chosen.push("aetherwork:cinder_claw".into());
    }
    chosen
}

/// Computes `(damage, effectiveness, move_name)` for `attacker` using `move_def` against `defender`.
///
/// Falls back to a `45`-power `"Quick Strike"` (`Beast` / `Physical`) if `move_def` is `None`.
/// Applies a `1.25×` Same-Type Attack Bonus (STAB) when the move's element matches any of
/// `attacker.elements`, and guarantees at least `1` damage for non-zero-power moves.
pub fn compute_move_damage(
    attacker: &KinInstance,
    defender: &KinInstance,
    move_def: Option<&MoveDefPack>,
) -> (u32, f32, String) {
    let (name, element, category, power) = if let Some(m) = move_def {
        (
            m.name.as_str(),
            m.element.as_str(),
            m.category.as_str(),
            m.power,
        )
    } else {
        ("Quick Strike", "Beast", "Physical", 45)
    };
    if power == 0 {
        return (0, 1.0, name.to_string());
    }
    let (atk, def) = if category.eq_ignore_ascii_case("Special") {
        (
            attacker.sp_attack.max(1) as f32,
            defender.sp_defense.max(1) as f32,
        )
    } else {
        (
            attacker.attack.max(1) as f32,
            defender.defense.max(1) as f32,
        )
    };
    let stab = if attacker
        .elements
        .iter()
        .any(|e| e.eq_ignore_ascii_case(element))
    {
        1.25
    } else {
        1.0
    };
    let eff = elemental_multiplier(element, &defender.elements);
    let base =
        (((2.0 * attacker.level as f32 / 5.0 + 2.0) * (power as f32) * (atk / def)) / 18.0) + 2.0;
    let dmg = (base * stab * eff).round().max(1.0) as u32;
    (dmg, eff, name.to_string())
}
