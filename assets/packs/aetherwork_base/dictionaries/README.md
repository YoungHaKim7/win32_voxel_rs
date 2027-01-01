# Aetherwork JSON Dictionaries (Modding Guide)

Drop or edit `.json` files here to add or customize game content without recompiling Rust code.
You can also create an entire mod pack folder under `packs/<your_mod_id>/dictionaries/` with a `manifest.json` file; all packs in `packs/` (both app-data and local `./packs`) are discovered and loaded on startup.

## Files
- **`items.json`**: Item definitions (`id`, `name`, `short_code`, `category`, `stack_size`, `placeable_block`, `placeable_block_id`, `swatch_rgba`, `description`, `tags`).
- **`crafting.json`**: Crafting & machine recipes (`id`, `name`, `machine_id`, `category`, `tier`, `duration_ticks`, `inputs`, `outputs`, `unlocked_by_default`, `description`).
  - UI stations: `aetherwork:hand`, `aetherwork:field_bench` (aliases: `aetherwork:workbench`, `aetherwork:steam_assembler`), `aetherwork:millstone`, `aetherwork:loom_press`, `aetherwork:mixer_vat`, `aetherwork:arc_smelter`.
  - In-world belt/oven machines: `aetherwork:mechanical_press`, `aetherwork:mechanical_saw`, `aetherwork:crushing_mill`, `aetherwork:food_oven`.
  - Codex/specialized machines: `aetherwork:crucible_foundry`, `aetherwork:casting_table`, `aetherwork:forge_anvil`, `aetherwork:distillation_still`.
- **`biomes.json`**: World biome definitions (`id`, `name`, `climate`, `base_temperature_c`, `humidity`, `elevation_bias`, `roughness`, `surface_block_id`, `subsurface_block_id`, `tree_density`, `turf_tint_rgb`, `foliage_tint_rgb`, `fog_tint_rgb`, `seasonal_effects`, `native_kin`, `description`).
  - `climate` options: `"Temperate"`, `"Desert"`, `"Tropical"`, `"Snowy"`, `"Coastal"`.
  - `foliage_mode` options: `"Green"`, `"Blossom"`, `"AutumnWarm"`, `"DormantFrost"`, `"Evergreen"`, `"AridDry"`.
- **`kin.json`**: Kin creature species (`id`, `name`, `dex_number`, `rarity`, `aggression_tendency`, `body_archetype`, `size_scale`, `elements`, `base_hp`, `base_attack`, `base_defense`, `base_sp_attack`, `base_sp_defense`, `base_speed`, `catch_rate`, `preferred_biomes`, `preferred_seasons`, `default_moves`, `description`).
  - See [docs/modding/CONTENT_PACKS.md](../../../docs/modding/CONTENT_PACKS.md) for all 28 `body_archetype` values and all 14 valid element names.
