//! Player character customization, species/class presets, and gameplay stat modifiers.
//!
//! Defines the full cosmetic and mechanical identity of a player character:
//! - **Identity & cosmetics:** [`Gender`], [`PlayerSpecies`], [`PlayerClass`], [`EarStyle`],
//!   [`TailStyle`], [`WingStyle`], [`HairStyle`], and curated RGB swatch palettes.
//! - **Profile & presets:** [`PlayerCharacterProfile`] stores all selections and provides
//!   [`PlayerCharacterProfile::apply_species_preset`] / [`PlayerCharacterProfile::apply_class_preset`].
//! - **Gameplay modifiers:** [`PlayerCharacterProfile::modifiers`] computes [`CharacterModifiers`]
//!   by stacking species innate traits, modular wing gliding, and class perks (with total
//!   `damage_reduction_bonus` capped at `0.45`).

use serde::{Deserialize, Serialize};

/// Player character gender identity option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Gender {
    Male,
    Female,
    #[default]
    NonBinary,
}

impl Gender {
    /// All selectable [`Gender`] variants in UI cycle order.
    pub const ALL: [Self; 3] = [Self::Male, Self::Female, Self::NonBinary];

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Male => "Male",
            Self::Female => "Female",
            Self::NonBinary => "Non-Binary",
        }
    }

    /// Compact 1–2 letter code for HUD badges (`"M"`, `"F"`, `"NB"`).
    pub fn short_code(self) -> &'static str {
        match self {
            Self::Male => "M",
            Self::Female => "F",
            Self::NonBinary => "NB",
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

/// Playable character species, each granting innate movement, combat, or survival traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PlayerSpecies {
    #[default]
    Generic,
    Human,
    Catkin,
    Foxkin,
    Wolfkin,
    Bunnykin,
    Squirrelkin,
    Avian,
    Draconic,
}

impl PlayerSpecies {
    /// All playable [`PlayerSpecies`] variants in UI cycle order.
    pub const ALL: [Self; 9] = [
        Self::Generic,
        Self::Human,
        Self::Catkin,
        Self::Foxkin,
        Self::Wolfkin,
        Self::Bunnykin,
        Self::Squirrelkin,
        Self::Avian,
        Self::Draconic,
    ];

    /// Human-readable species display name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Generic => "Generic",
            Self::Human => "Human",
            Self::Catkin => "Cat Humanoid",
            Self::Foxkin => "Fox Humanoid",
            Self::Wolfkin => "Wolf Humanoid",
            Self::Bunnykin => "Bunny Humanoid",
            Self::Squirrelkin => "Squirrel Humanoid",
            Self::Avian => "Avian Humanoid",
            Self::Draconic => "Draconic Humanoid",
        }
    }

    /// Concise summary of the species' innate gameplay bonuses for the character creator UI.
    pub fn innate_summary(self) -> &'static str {
        match self {
            Self::Generic => "Open-Trait: +6% speed, +6% melee dmg, +6% mine cadence",
            Self::Human => "Adaptable: +10 Max HP, +4% melee, +8% harvest bonus",
            Self::Catkin => "Feline Leap: +28% jump height, +8% speed, -45% fall dmg",
            Self::Foxkin => "Vulpine Dash: +18% move speed, +12% jump, +18% harvest",
            Self::Wolfkin => "Pack Ferocity: +16% melee dmg, +10% speed, +15 Max HP",
            Self::Bunnykin => "Lagomorph Spring: +34% jump height, +12% speed, -35% fall dmg",
            Self::Squirrelkin => "Canopy Agile: +20% speed, +24% jump, +22% harvest, -45% fall dmg",
            Self::Avian => "Skyborn Glide: Hold Jump to glide, +22% jump, -60% fall dmg",
            Self::Draconic => "Scaleward: +30 Max HP, +12% armor DR, +10% melee dmg",
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

/// Character class specialization determining passive perks and starting equipment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PlayerClass {
    #[default]
    Vanguard,
    Archer,
    Mage,
    Healer,
    Engineer,
    Ranger,
}

impl PlayerClass {
    /// All playable [`PlayerClass`] variants in UI cycle order.
    pub const ALL: [Self; 6] = [
        Self::Vanguard,
        Self::Archer,
        Self::Mage,
        Self::Healer,
        Self::Engineer,
        Self::Ranger,
    ];

    /// Human-readable class display name.
    pub fn label(self) -> &'static str {
        match self {
            Self::Vanguard => "Vanguard",
            Self::Archer => "Archer",
            Self::Mage => "Mage",
            Self::Healer => "Healer",
            Self::Engineer => "Engineer",
            Self::Ranger => "Ranger",
        }
    }

    /// Concise summary of the class's passive perks for the character creator UI.
    pub fn perk_summary(self) -> &'static str {
        match self {
            Self::Vanguard => "+30 Max HP, +25% melee dmg, +12% damage reduction",
            Self::Archer => "+12% speed, +8% jump, +18% strike & spear power",
            Self::Mage => "+18% attack, +25% shield power, gentle HP regen",
            Self::Healer => "+15 Max HP, +35% heal/shield, passive HP regen",
            Self::Engineer => "+25% faster mining, +25% ore/smelt yield, +10 HP",
            Self::Ranger => "+12% speed, +30% flora/crop yield, -25% fall dmg",
        }
    }

    /// RGB accent color used for class badges in the HUD and character sheet.
    pub fn badge_color(self) -> [u8; 3] {
        match self {
            Self::Vanguard => [205, 76, 68],
            Self::Archer => [76, 178, 96],
            Self::Mage => [84, 152, 236],
            Self::Healer => [236, 198, 78],
            Self::Engineer => [224, 134, 52],
            Self::Ranger => [78, 186, 166],
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }

    /// Returns `(item_id, count)` pairs granted to a newly spawned character of this class.
    pub fn starter_kit_items(self) -> &'static [(&'static str, u32)] {
        match self {
            Self::Vanguard => &[
                ("aetherwork:copper_sword", 1),
                ("aetherwork:copper_buckler", 1),
                ("aetherwork:vitality_salve", 2),
            ],
            Self::Archer => &[
                ("aetherwork:storm_spear", 1),
                ("aetherwork:aether_orb", 4),
                ("aetherwork:frost_berry", 4),
            ],
            Self::Mage => &[
                ("aetherwork:aegis_ward_charm", 1),
                ("aetherwork:aether_crystal", 4),
                ("aetherwork:aether_lantern", 1),
            ],
            Self::Healer => &[
                ("aetherwork:vitality_salve", 4),
                ("aetherwork:aether_elixir", 2),
                ("aetherwork:frost_berry", 6),
            ],
            Self::Engineer => &[
                ("aetherwork:copper_pickaxe", 1),
                ("aetherwork:brass_lantern", 2),
                ("aetherwork:copper_ingot", 4),
            ],
            Self::Ranger => &[
                ("aetherwork:timber_axe", 1),
                ("aetherwork:sun_wheat_seeds", 6),
                ("aetherwork:storm_spear", 1),
            ],
        }
    }
}

/// Cosmetic ear or horn attachment style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EarStyle {
    #[default]
    None,
    CatEars,
    FoxEars,
    WolfEars,
    BunnyEars,
    SquirrelEars,
    ElfEars,
    Horns,
}

impl EarStyle {
    /// All [`EarStyle`] options in UI cycle order.
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::CatEars,
        Self::FoxEars,
        Self::WolfEars,
        Self::BunnyEars,
        Self::SquirrelEars,
        Self::ElfEars,
        Self::Horns,
    ];

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::CatEars => "Cat Ears",
            Self::FoxEars => "Fox Ears",
            Self::WolfEars => "Wolf Ears",
            Self::BunnyEars => "Bunny Ears",
            Self::SquirrelEars => "Squirrel Ears",
            Self::ElfEars => "Elf Ears",
            Self::Horns => "Horns",
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

/// Cosmetic tail attachment style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TailStyle {
    #[default]
    None,
    CatTail,
    FoxTail,
    WolfTail,
    DragonTail,
    BunnyTail,
    SquirrelTail,
}

impl TailStyle {
    /// All [`TailStyle`] options in UI cycle order.
    pub const ALL: [Self; 7] = [
        Self::None,
        Self::CatTail,
        Self::FoxTail,
        Self::WolfTail,
        Self::DragonTail,
        Self::BunnyTail,
        Self::SquirrelTail,
    ];

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::CatTail => "Cat Tail",
            Self::FoxTail => "Fox Tail",
            Self::WolfTail => "Wolf Tail",
            Self::DragonTail => "Dragon Tail",
            Self::BunnyTail => "Bunny Puff",
            Self::SquirrelTail => "Squirrel Plume",
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

/// Cosmetic wing attachment style; any non-`None` variant also grants light gliding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum WingStyle {
    #[default]
    None,
    FeatheredWings,
    BatWings,
    FairyWings,
    AetherWings,
}

impl WingStyle {
    /// All [`WingStyle`] options in UI cycle order.
    pub const ALL: [Self; 5] = [
        Self::None,
        Self::FeatheredWings,
        Self::BatWings,
        Self::FairyWings,
        Self::AetherWings,
    ];

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::FeatheredWings => "Feathered",
            Self::BatWings => "Draconic / Bat",
            Self::FairyWings => "Fairy Wings",
            Self::AetherWings => "Aether Crystal",
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

/// Character hairstyle option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum HairStyle {
    #[default]
    Swept,
    Short,
    Long,
    Ponytail,
    Mohawk,
    Bob,
    /// Dramatic layered anime spikes radiating from the crown and brow.
    Spiky,
}

impl HairStyle {
    /// All [`HairStyle`] options in UI cycle order.
    pub const ALL: [Self; 7] = [
        Self::Swept,
        Self::Short,
        Self::Long,
        Self::Ponytail,
        Self::Mohawk,
        Self::Bob,
        Self::Spiky,
    ];

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Swept => "Swept",
            Self::Short => "Short Crop",
            Self::Long => "Long Flowing",
            Self::Ponytail => "Ponytail",
            Self::Mohawk => "Crest / Hawk",
            Self::Bob => "Layered Bob",
            Self::Spiky => "Spiky Anime",
        }
    }

    /// Steps through [`Self::ALL`] by `delta` with Euclidean wrap-around.
    pub fn cycle(self, delta: i32) -> Self {
        let idx = Self::ALL.iter().position(|&v| v == self).unwrap_or(0) as i32;
        let next = (idx + delta).rem_euclid(Self::ALL.len() as i32) as usize;
        Self::ALL[next]
    }
}

/// Curated skin, fur, and scale RGB swatches `(name, [r, g, b])`.
pub const SKIN_FUR_SWATCHES: [(&str, [u8; 3]); 13] = [
    ("Warm Peach", [235, 188, 152]),
    ("Ivory Fair", [244, 214, 194]),
    ("Golden Tan", [204, 150, 104]),
    ("Deep Umber", [116, 74, 52]),
    ("Fox Russet", [214, 108, 48]),
    ("Snow Fur", [236, 240, 246]),
    ("Lynx Gold", [218, 174, 102]),
    ("Tuxedo Slate", [74, 82, 96]),
    ("Ash Wolf", [148, 154, 166]),
    ("Chestnut Fur", [150, 92, 58]),
    ("Emerald Scale", [66, 158, 114]),
    ("Crimson Scale", [184, 62, 66]),
    ("Lavender Fur", [168, 142, 208]),
];

/// Curated hair RGB swatches `(name, [r, g, b])`.
pub const HAIR_SWATCHES: [(&str, [u8; 3]); 10] = [
    ("Chestnut", [106, 64, 42]),
    ("Raven", [38, 40, 48]),
    ("Auburn", [172, 72, 42]),
    ("Honey Gold", [232, 192, 96]),
    ("Silver Mist", [210, 218, 228]),
    ("Crimson", [194, 54, 68]),
    ("Aether Teal", [56, 194, 198]),
    ("Amethyst", [138, 86, 198]),
    ("Amber", [222, 136, 52]),
    ("Frost White", [244, 246, 250]),
];

/// Curated eye RGB swatches `(name, [r, g, b])`.
pub const EYE_SWATCHES: [(&str, [u8; 3]); 8] = [
    ("Sapphire", [56, 136, 224]),
    ("Emerald", [58, 184, 108]),
    ("Amber Gold", [236, 176, 48]),
    ("Ruby", [214, 58, 72]),
    ("Violet", [158, 92, 224]),
    ("Obsidian", [42, 44, 54]),
    ("Aqua", [68, 216, 212]),
    ("Copper", [188, 104, 58]),
];

/// Curated secondary accent RGB swatches (inner ears, tail tips, horns, wing trim).
pub const ACCENT_SWATCHES: [(&str, [u8; 3]); 8] = [
    ("Cream", [242, 232, 212]),
    ("Blush Rose", [232, 148, 162]),
    ("Obsidian", [44, 48, 58]),
    ("Sun Gold", [236, 194, 68]),
    ("Aether Cyan", [76, 224, 232]),
    ("Crimson", [204, 62, 72]),
    ("Emerald", [66, 178, 112]),
    ("Frost White", [244, 248, 252]),
];

/// Curated outfit/tunic RGB swatches `(name, [r, g, b])`.
pub const OUTFIT_SWATCHES: [(&str, [u8; 3]); 8] = [
    ("Cobalt Tunic", [58, 104, 186]),
    ("Crimson Coat", [176, 56, 62]),
    ("Forest Cloak", [54, 126, 76]),
    ("Indigo Robe", [78, 66, 154]),
    ("Brass Gear", [186, 126, 56]),
    ("Charcoal", [62, 68, 78]),
    ("Plum Vest", [136, 64, 128]),
    ("Ivory Mantle", [224, 226, 232]),
];

#[inline]
fn default_one_u8() -> u8 {
    1
}

/// Complete serializable character customization profile for a player.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayerCharacterProfile {
    /// Selected gender identity.
    pub gender: Gender,
    /// Selected species (also governs innate traits).
    pub species: PlayerSpecies,
    /// Selected class specialization (governs perks and starter kit).
    pub class: PlayerClass,
    /// Selected ear or horn attachment.
    pub ear_style: EarStyle,
    /// Selected tail attachment.
    pub tail_style: TailStyle,
    /// Number of tails (`1..=10`) fanned behind the character (e.g. `9` for a mythical Kitsune).
    #[serde(default = "default_one_u8")]
    pub tail_count: u8,
    /// Selected wing attachment.
    pub wing_style: WingStyle,
    /// Selected hairstyle.
    pub hair_style: HairStyle,
    /// Primary skin, fur, or scale RGB color.
    pub skin_color: [u8; 3],
    /// Hair RGB color.
    pub hair_color: [u8; 3],
    /// Eye iris RGB color.
    pub eye_color: [u8; 3],
    /// Secondary accent RGB color (inner ears, tail tip, wing trim).
    pub accent_color: [u8; 3],
    /// Primary outfit/tunic RGB color.
    pub outfit_color: [u8; 3],
}

impl Default for PlayerCharacterProfile {
    fn default() -> Self {
        Self {
            gender: Gender::NonBinary,
            species: PlayerSpecies::Generic,
            class: PlayerClass::Vanguard,
            ear_style: EarStyle::None,
            tail_style: TailStyle::None,
            tail_count: 1,
            wing_style: WingStyle::None,
            hair_style: HairStyle::Swept,
            skin_color: SKIN_FUR_SWATCHES[0].1,
            hair_color: HAIR_SWATCHES[0].1,
            eye_color: EYE_SWATCHES[0].1,
            accent_color: ACCENT_SWATCHES[0].1,
            outfit_color: OUTFIT_SWATCHES[0].1,
        }
    }
}

/// Aggregated gameplay modifiers derived from a [`PlayerCharacterProfile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CharacterModifiers {
    /// Flat bonus added to base maximum HP.
    pub max_hp_bonus: f32,
    /// Multiplicative horizontal movement speed factor (`1.0` = baseline).
    pub move_speed_mult: f32,
    /// Multiplicative jump velocity factor (`1.0` = baseline).
    pub jump_velocity_mult: f32,
    /// Optional downward velocity cap (`m/s`, negative) while holding jump mid-air.
    pub glide_fall_cap: Option<f32>,
    /// Multiplicative fall damage factor (`0.40` = 60% fall damage reduction).
    pub fall_damage_mult: f32,
    /// Multiplicative melee and physical strike damage factor.
    pub melee_damage_mult: f32,
    /// Additive incoming damage reduction fraction (clamped to `[0.0, 0.45]`).
    pub damage_reduction_bonus: f32,
    /// Multiplicative mining cooldown factor (`< 1.0` means faster mining).
    pub mine_cooldown_mult: f32,
    /// Additive probability `[0.0, 1.0]` for bonus resource/harvest drops.
    pub harvest_bonus_chance: f32,
    /// Multiplicative healing effectiveness factor.
    pub heal_power_mult: f32,
    /// Multiplicative shield strength factor.
    pub shield_power_mult: f32,
    /// Passive health regeneration rate in HP per second.
    pub regen_hp_per_sec: f32,
}

impl Default for CharacterModifiers {
    fn default() -> Self {
        Self {
            max_hp_bonus: 0.0,
            move_speed_mult: 1.0,
            jump_velocity_mult: 1.0,
            glide_fall_cap: None,
            fall_damage_mult: 1.0,
            melee_damage_mult: 1.0,
            damage_reduction_bonus: 0.0,
            mine_cooldown_mult: 1.0,
            harvest_bonus_chance: 0.0,
            heal_power_mult: 1.0,
            shield_power_mult: 1.0,
            regen_hp_per_sec: 0.0,
        }
    }
}

impl PlayerCharacterProfile {
    /// Sets `self.species` and applies canonical ears, tail, wings, and color swatches for that species.
    ///
    /// Choosing [`PlayerSpecies::Generic`] preserves the player's existing custom features.
    pub fn apply_species_preset(&mut self, species: PlayerSpecies) {
        self.species = species;
        match species {
            PlayerSpecies::Generic => {
                // Keep player's freely selected features when choosing Generic.
            }
            PlayerSpecies::Human => {
                self.ear_style = EarStyle::None;
                self.tail_style = TailStyle::None;
                self.wing_style = WingStyle::None;
                self.skin_color = SKIN_FUR_SWATCHES[0].1;
            }
            PlayerSpecies::Catkin => {
                self.ear_style = EarStyle::CatEars;
                self.tail_style = TailStyle::CatTail;
                self.wing_style = WingStyle::None;
                self.skin_color = SKIN_FUR_SWATCHES[6].1; // Lynx Gold
                self.accent_color = ACCENT_SWATCHES[1].1; // Blush Rose inner ear / tail cream
                self.eye_color = EYE_SWATCHES[2].1; // Amber Gold
            }
            PlayerSpecies::Foxkin => {
                self.ear_style = EarStyle::FoxEars;
                self.tail_style = TailStyle::FoxTail;
                self.wing_style = WingStyle::None;
                self.skin_color = SKIN_FUR_SWATCHES[4].1; // Fox Russet
                self.hair_color = HAIR_SWATCHES[2].1; // Auburn
                self.accent_color = ACCENT_SWATCHES[0].1; // Cream tail tip
                self.eye_color = EYE_SWATCHES[1].1; // Emerald
            }
            PlayerSpecies::Wolfkin => {
                self.ear_style = EarStyle::WolfEars;
                self.tail_style = TailStyle::WolfTail;
                self.wing_style = WingStyle::None;
                self.skin_color = SKIN_FUR_SWATCHES[8].1; // Ash Wolf
                self.hair_color = HAIR_SWATCHES[4].1; // Silver Mist
                self.accent_color = ACCENT_SWATCHES[7].1; // Frost White
                self.eye_color = EYE_SWATCHES[2].1; // Amber Gold
            }
            PlayerSpecies::Bunnykin => {
                self.ear_style = EarStyle::BunnyEars;
                self.tail_style = TailStyle::BunnyTail;
                self.wing_style = WingStyle::None;
                self.skin_color = SKIN_FUR_SWATCHES[5].1; // Snow Fur
                self.hair_color = HAIR_SWATCHES[9].1; // Frost White
                self.accent_color = ACCENT_SWATCHES[1].1; // Blush Rose
                self.eye_color = EYE_SWATCHES[3].1; // Ruby
            }
            PlayerSpecies::Squirrelkin => {
                self.ear_style = EarStyle::SquirrelEars;
                self.tail_style = TailStyle::SquirrelTail;
                self.wing_style = WingStyle::None;
                self.skin_color = SKIN_FUR_SWATCHES[9].1; // Chestnut Fur
                self.hair_color = HAIR_SWATCHES[2].1; // Auburn
                self.accent_color = ACCENT_SWATCHES[0].1; // Cream
                self.eye_color = EYE_SWATCHES[2].1; // Amber Gold
            }
            PlayerSpecies::Avian => {
                self.ear_style = EarStyle::None;
                self.tail_style = TailStyle::None;
                self.wing_style = WingStyle::FeatheredWings;
                self.skin_color = SKIN_FUR_SWATCHES[5].1; // Snow Fur/Plumage
                self.hair_color = HAIR_SWATCHES[6].1; // Aether Teal
                self.accent_color = ACCENT_SWATCHES[3].1; // Sun Gold
                self.eye_color = EYE_SWATCHES[0].1; // Sapphire
            }
            PlayerSpecies::Draconic => {
                self.ear_style = EarStyle::Horns;
                self.tail_style = TailStyle::DragonTail;
                self.wing_style = WingStyle::BatWings;
                self.skin_color = SKIN_FUR_SWATCHES[11].1; // Crimson Scale
                self.hair_color = HAIR_SWATCHES[1].1; // Raven
                self.accent_color = ACCENT_SWATCHES[3].1; // Sun Gold
                self.eye_color = EYE_SWATCHES[2].1; // Amber Gold
            }
        }
    }

    /// Sets `self.class` and updates `outfit_color` to the class's signature swatch.
    pub fn apply_class_preset(&mut self, class: PlayerClass) {
        self.class = class;
        self.outfit_color = match class {
            PlayerClass::Vanguard => OUTFIT_SWATCHES[1].1, // Crimson
            PlayerClass::Archer => OUTFIT_SWATCHES[2].1,   // Forest
            PlayerClass::Mage => OUTFIT_SWATCHES[3].1,     // Indigo
            PlayerClass::Healer => OUTFIT_SWATCHES[7].1,   // Ivory
            PlayerClass::Engineer => OUTFIT_SWATCHES[4].1, // Brass
            PlayerClass::Ranger => OUTFIT_SWATCHES[2].1,   // Forest
        };
    }

    /// Computes the combined [`CharacterModifiers`] for this profile's species, wings, and class.
    ///
    /// Multiplicative stats stack by multiplication, additive stats sum, and
    /// `damage_reduction_bonus` is clamped to `[0.0, 0.45]` to prevent near-invulnerability.
    pub fn modifiers(&self) -> CharacterModifiers {
        let mut m = CharacterModifiers::default();

        // Species innate abilities
        match self.species {
            PlayerSpecies::Generic => {
                m.move_speed_mult *= 1.06;
                m.melee_damage_mult *= 1.06;
                m.mine_cooldown_mult *= 0.94;
            }
            PlayerSpecies::Human => {
                m.max_hp_bonus += 10.0;
                m.melee_damage_mult *= 1.04;
                m.harvest_bonus_chance += 0.08;
            }
            PlayerSpecies::Catkin => {
                m.jump_velocity_mult *= 1.28;
                m.move_speed_mult *= 1.08;
                m.fall_damage_mult *= 0.55;
            }
            PlayerSpecies::Foxkin => {
                m.move_speed_mult *= 1.18;
                m.jump_velocity_mult *= 1.12;
                m.harvest_bonus_chance += 0.18;
            }
            PlayerSpecies::Wolfkin => {
                m.melee_damage_mult *= 1.16;
                m.move_speed_mult *= 1.10;
                m.max_hp_bonus += 15.0;
            }
            PlayerSpecies::Bunnykin => {
                m.jump_velocity_mult *= 1.34;
                m.move_speed_mult *= 1.12;
                m.fall_damage_mult *= 0.65;
            }
            PlayerSpecies::Squirrelkin => {
                m.move_speed_mult *= 1.20;
                m.jump_velocity_mult *= 1.24;
                m.harvest_bonus_chance += 0.22;
                m.fall_damage_mult *= 0.55;
            }
            PlayerSpecies::Avian => {
                m.jump_velocity_mult *= 1.22;
                m.glide_fall_cap = Some(-4.2);
                m.fall_damage_mult *= 0.40;
            }
            PlayerSpecies::Draconic => {
                m.max_hp_bonus += 30.0;
                m.damage_reduction_bonus += 0.12;
                m.melee_damage_mult *= 1.10;
            }
        }

        // Modular wings provide light glide even on Generic / non-Avian species
        if self.wing_style != WingStyle::None && m.glide_fall_cap.is_none() {
            m.glide_fall_cap = Some(-6.8);
            m.fall_damage_mult *= 0.72;
        }

        // Class specialization modifiers
        match self.class {
            PlayerClass::Vanguard => {
                m.max_hp_bonus += 30.0;
                m.melee_damage_mult *= 1.25;
                m.damage_reduction_bonus += 0.12;
            }
            PlayerClass::Archer => {
                m.move_speed_mult *= 1.12;
                m.jump_velocity_mult *= 1.08;
                m.melee_damage_mult *= 1.18;
            }
            PlayerClass::Mage => {
                m.melee_damage_mult *= 1.18;
                m.shield_power_mult *= 1.25;
                m.heal_power_mult *= 1.15;
                m.regen_hp_per_sec += 0.4;
            }
            PlayerClass::Healer => {
                m.max_hp_bonus += 15.0;
                m.heal_power_mult *= 1.35;
                m.shield_power_mult *= 1.20;
                m.regen_hp_per_sec += 1.2;
            }
            PlayerClass::Engineer => {
                m.max_hp_bonus += 10.0;
                m.mine_cooldown_mult *= 0.75;
                m.harvest_bonus_chance += 0.25;
            }
            PlayerClass::Ranger => {
                m.move_speed_mult *= 1.12;
                m.harvest_bonus_chance += 0.30;
                m.fall_damage_mult *= 0.75;
            }
        }

        // Cap total innate + class damage reduction at 45% before armor/shield effects.
        m.damage_reduction_bonus = m.damage_reduction_bonus.clamp(0.0, 0.45);
        m
    }
}

/// Steps `current` through `palette` by `delta` with wrap-around (or returns `current` if empty).
pub fn cycle_swatch(palette: &[(&str, [u8; 3])], current: [u8; 3], delta: i32) -> [u8; 3] {
    if palette.is_empty() {
        return current;
    }
    let idx = palette
        .iter()
        .position(|(_, rgb)| *rgb == current)
        .unwrap_or(0) as i32;
    let next = (idx + delta).rem_euclid(palette.len() as i32) as usize;
    palette[next].1
}

/// Looks up the display name for `current` in `palette`, returning `"Custom"` if not found.
pub fn swatch_name<'a>(palette: &[(&'a str, [u8; 3])], current: [u8; 3]) -> &'a str {
    palette
        .iter()
        .find(|(_, rgb)| *rgb == current)
        .map(|(name, _)| *name)
        .unwrap_or("Custom")
}
