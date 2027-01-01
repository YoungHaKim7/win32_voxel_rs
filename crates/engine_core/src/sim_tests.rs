//! Unit tests for `SimulationEngine` (split from `lib.rs`).

use super::*;

#[test]
fn force_field_protects_crops_from_tornado() {
    let mut sim = SimulationEngine::new(77, TickConfig::default());
    let mut dome = ForceFieldEmitter::new("dome_1", BlockPos { x: 0, y: 64, z: 0 }, 32.0);
    dome.active = true;
    sim.force_fields.push(dome);

    sim.crop_plots.push(CropPlot {
        id: "protected_crop".into(),
        pos: BlockPos { x: 4, y: 64, z: 4 },
        crop_id: "aetherwork:sun_wheat".into(),
        stage: 3,
        max_stage: 4,
        ticks_in_stage: 0,
        growth_ticks_per_stage: 20,
        hydrated: true,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });

    sim.active_disasters.push(ActiveDisaster {
        id: "twister_1".into(),
        kind: DisasterKind::Tornado,
        x: 4.0,
        z: 4.0,
        vx: 0.0,
        vz: 0.0,
        radius: 20.0,
        intensity: 1.2,
        ticks_remaining: 50,
    });

    sim.step_single_tick();
    assert_eq!(sim.crop_plots[0].stage, 3);
}

#[test]
fn simulation_is_deterministic_from_seed() {
    let setup = |seed: u64| {
        let mut sim = SimulationEngine::new(seed, TickConfig::default());
        let mut dome = ForceFieldEmitter::new("main_dome", BlockPos { x: 0, y: 64, z: 0 }, 32.0);
        dome.active = true;
        sim.force_fields.push(dome);

        sim.active_kin_augments.push(KinAugmentation {
            kin_instance_id: "k1".into(),
            species_id: "aetherwork:aegis_moth".into(),
            kind: KinAugmentKind::ShieldEfficiency,
            magnitude: 0.25,
        });

        for i in 0..16 {
            sim.crop_plots.push(CropPlot {
                id: format!("plot_{i}"),
                pos: BlockPos {
                    x: i * 2 - 12,
                    y: 64,
                    z: (i % 4) * 3 - 4,
                },
                crop_id: "aetherwork:sun_wheat".into(),
                stage: (i % 4) as u8,
                max_stage: 4,
                ticks_in_stage: (i * 5) as u32,
                growth_ticks_per_stage: 50,
                hydrated: i % 2 == 0,
                hydrated_speed_multiplier: 1.75,
                cached_biome_idx: None,
            });
        }

        for _ in 0..600 {
            sim.step_single_tick();
        }
        sim
    };

    let run_a = setup(2026_1208);
    let run_b = setup(2026_1208);

    assert_eq!(run_a.tick_count, run_b.tick_count);
    assert_eq!(run_a.weather, run_b.weather);
    assert_eq!(run_a.calendar.current_season, run_b.calendar.current_season);
    assert_eq!(run_a.calendar.year, run_b.calendar.year);
    assert_eq!(run_a.active_disasters.len(), run_b.active_disasters.len());
    assert_eq!(run_a.crop_plots.len(), run_b.crop_plots.len());
}

#[test]
fn chunk_rle_and_outpost_generation() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.seed_starter_outpost_entities();
    let center = sim.chunks.get(&(0, 0)).expect("center chunk generated");
    let rle = center.encode_rle();
    let decoded = VoxelChunk::decode_rle(0, 0, &rle);
    assert_eq!(*center, decoded);
    assert!(sim.get_block(0, sample_surface_height(42_026, 0, 0), 0) == BLOCK_BRASS_CASING);
    assert!(!sim.force_fields.is_empty());
    assert!(!sim.crop_plots.is_empty());
}

#[test]
fn kinetic_power_grid_and_lightning_surge() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.seed_starter_outpost_entities();
    sim.weather = Weather::Thunderstorm;
    sim.weather_ticks_remaining = 500;

    let initial_battery = sim.battery_stored_wh;
    for _ in 0..40 {
        sim.step_single_tick();
    }
    assert!(sim.kinetic_summary.generated_watts > 0.0);
    assert!(!sim.kinetic_summary.overloaded);
    assert!(sim.force_fields[0].active);
    assert!(sim.battery_stored_wh >= initial_battery);

    // Assign ThermalOutput & LightningHarvest augments and check bonus scales capacity
    let base_cap = sim.kinetic_summary.total_ku_capacity;
    sim.active_kin_augments.push(KinAugmentation {
        kin_instance_id: "thermal_1".into(),
        species_id: "aetherwork:cinderkit".into(),
        kind: KinAugmentKind::ThermalOutput,
        magnitude: 0.25,
    });
    sim.active_kin_augments.push(KinAugmentation {
        kin_instance_id: "volt_1".into(),
        species_id: "aetherwork:volt_hare".into(),
        kind: KinAugmentKind::LightningHarvest,
        magnitude: 0.50,
    });
    sim.step_single_tick();
    assert!(sim.kinetic_summary.total_ku_capacity > base_cap);
}

#[test]
fn inventory_block_placement_and_crop_harvest() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());

    let y = sample_surface_height(42_026, 2, -6);
    // Slot 0 = brass casing (count 64)
    let placed = sim.place_selected_item(1, 2, y + 1, -6);
    assert!(placed.is_some());
    assert_eq!(sim.get_block(2, y + 1, -6), BLOCK_BRASS_CASING);
    assert_eq!(
        sim.player_inventories[&1].selected_stack().unwrap().count,
        63
    );

    // Break it into a world drop, then step ticks with player nearby to pick it back up
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Tester".into(),
            pos: [2.5, (y + 2) as f32, -5.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    let broken = sim.harvest_or_break_block(1, 2, y + 1, -6);
    assert!(broken.is_some());
    assert_eq!(sim.get_block(2, y + 1, -6), BLOCK_AIR);
    assert!(
        sim.dropped_items
            .iter()
            .any(|d| d.item_id == "aetherwork:brass_casing" && d.count == 1),
        "broken block should spawn a physical dropped item in the world"
    );
    for _ in 0..20 {
        sim.step_dropped_items();
    }
    assert_eq!(
        sim.player_inventories[&1].selected_stack().unwrap().count,
        64
    );

    // Plant seeds (slot 5) on rich loam and harvest when ripe with CropAndCargoBoost
    assert!(sim.set_block(12, y, 12, BLOCK_RICH_LOAM).is_some());
    sim.player_inventories.get_mut(&1).unwrap().select_hotbar(5);
    assert!(sim.place_selected_item(1, 12, y + 1, 12).is_none());
    let plot_idx = sim
        .crop_plots
        .iter()
        .position(|p| {
            p.pos
                == BlockPos {
                    x: 12,
                    y: y + 1,
                    z: 12,
                }
        })
        .expect("planted crop plot");
    sim.crop_plots[plot_idx].stage = sim.crop_plots[plot_idx].max_stage;
    sim.active_kin_augments.push(KinAugmentation {
        kin_instance_id: "flora_1".into(),
        species_id: "aetherwork:mossling".into(),
        kind: KinAugmentKind::CropAndCargoBoost,
        magnitude: 0.5,
    });
    sim.players.get_mut(&1).unwrap().pos = [12.5, (y + 2) as f32, 12.5];
    sim.harvest_or_break_block(1, 12, y + 1, 12);
    assert_eq!(sim.crop_plots[plot_idx].stage, 0);
    for _ in 0..20 {
        sim.step_dropped_items();
    }
    let sheaf_count: u32 = sim.player_inventories[&1]
        .slots
        .iter()
        .flatten()
        .filter(|s| s.item_id == "aetherwork:sun_wheat_sheaf")
        .map(|s| s.count)
        .sum();
    assert!(sheaf_count >= 4);
}

#[test]
fn kin_encounter_capture_and_outpost_augment() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.seed_starter_outpost_entities();
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());

    let wild_id = sim.wild_kin[0].id;
    sim.start_encounter(1, wild_id).unwrap();

    let after_hit = sim
        .step_encounter_action(1, BattleCommand::UseMove(0))
        .unwrap();
    assert!(
        after_hit.enemy_kin.hp < after_hit.enemy_kin.max_hp
            || after_hit.outcome == EncounterOutcome::Victory
    );

    if after_hit.outcome == EncounterOutcome::Ongoing {
        // Weaken enemy and attempt capture until captured or encounter ends
        if let Some(enc) = sim.active_encounters.get_mut(&1) {
            enc.enemy_kin.hp = 1;
            enc.enemy_kin.catch_rate = 255;
            enc.player_kin.max_hp = enc.player_kin.max_hp.max(500);
            enc.player_kin.hp = enc.player_kin.max_hp;
        }
        let mut outcome = EncounterOutcome::Ongoing;
        for _ in 0..8 {
            let orb_res = sim
                .step_encounter_action(1, BattleCommand::ThrowCaptureOrb)
                .unwrap();
            outcome = orb_res.outcome;
            if outcome != EncounterOutcome::Ongoing {
                break;
            }
        }
        assert_eq!(outcome, EncounterOutcome::Captured);
        assert!(sim.player_rosters[&1].len() >= 2);
    }

    let aug = sim.assign_kin_augment(1, 0).unwrap();
    assert!(!sim.active_kin_augments.is_empty());
    assert_eq!(aug.species_id, sim.player_rosters[&1][0].species_id);
    // Assigning the same Kin a second time errors cleanly
    assert!(sim.assign_kin_augment(1, 0).is_err());
}

#[test]
fn crafting_recipe_consumes_inputs_and_adds_outputs() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Tester".into(),
            pos: [4.5, 260.0, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );

    let locked_err = sim
        .craft_recipe(1, "aetherwork:craft_aether_orb")
        .unwrap_err();
    assert!(locked_err.contains("Workbench"));

    sim.set_block(6, 260, 4, BLOCK_WORKBENCH);

    let before_orbs = sim.player_inventories[&1].count_item("aetherwork:aether_orb");
    let before_copper = sim.player_inventories[&1].count_item("aetherwork:copper_ingot");
    let msg = sim
        .craft_recipe(1, "aetherwork:craft_aether_orb")
        .expect("starter kit has brass + copper for orbs near workbench");
    assert!(msg.contains("Aether Orb"));
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:aether_orb"),
        before_orbs + 4
    );
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:copper_ingot"),
        before_copper - 1
    );

    let furnace_err = sim
        .craft_recipe(1, "aetherwork:refine_aether_capacitor_core")
        .unwrap_err();
    assert!(furnace_err.contains("Arc Furnace"));

    sim.set_block(6, 260, 5, BLOCK_FURNACE);
    let err = sim
        .craft_recipe(1, "aetherwork:refine_aether_capacitor_core")
        .unwrap_err();
    assert!(err.contains("Need"));
}

#[test]
fn debug_commands_manipulate_weather_items_kin_and_world() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.seed_starter_outpost_entities();
    sim.ensure_player_profile(1);
    let pos = sim.spawn_pos();

    sim.execute_debug_command(1, pos, DebugCommand::SetWeather(Weather::Blizzard))
        .unwrap();
    assert_eq!(sim.weather, Weather::Blizzard);

    sim.execute_debug_command(
        1,
        pos,
        DebugCommand::SpawnDisaster {
            kind: DisasterKind::Tornado,
        },
    )
    .unwrap();
    assert_eq!(sim.active_disasters.len(), 1);
    assert_eq!(sim.active_disasters[0].kind, DisasterKind::Tornado);

    sim.execute_debug_command(1, pos, DebugCommand::ClearDisasters)
        .unwrap();
    assert!(sim.active_disasters.is_empty());
    assert_eq!(sim.weather, Weather::Clear);

    let initial_season = sim.calendar.current_season;
    sim.execute_debug_command(1, pos, DebugCommand::AdvanceSeason)
        .unwrap();
    assert_ne!(sim.calendar.current_season, initial_season);

    sim.execute_debug_command(1, pos, DebugCommand::ClearInventory)
        .unwrap();
    assert!(sim.player_inventories[&1].slots.iter().all(|s| s.is_none()));

    sim.execute_debug_command(
        1,
        pos,
        DebugCommand::GiveItem {
            item_id: "aetherwork:storm_capacitor_core".into(),
            count: 12,
        },
    )
    .unwrap();
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:storm_capacitor_core"),
        12
    );

    let wild_before = sim.wild_kin.len();
    sim.execute_debug_command(
        1,
        pos,
        DebugCommand::SpawnWildKin {
            species_id: Some("aetherwork:cinderkit".into()),
        },
    )
    .unwrap();
    assert_eq!(sim.wild_kin.len(), wild_before + 1);

    let roster_before = sim.player_rosters[&1].len();
    sim.execute_debug_command(
        1,
        pos,
        DebugCommand::GrantRosterKin {
            species_id: "aetherwork:galefin".into(),
            level: 7,
        },
    )
    .unwrap();
    assert_eq!(sim.player_rosters[&1].len(), roster_before + 1);
    assert_eq!(sim.player_rosters[&1].last().unwrap().level, 7);

    sim.player_rosters.get_mut(&1).unwrap()[0].hp = 1;
    sim.execute_debug_command(1, pos, DebugCommand::HealAndLevelRoster { level_up: true })
        .unwrap();
    assert_eq!(
        sim.player_rosters[&1][0].hp,
        sim.player_rosters[&1][0].max_hp
    );
    assert_eq!(sim.player_rosters[&1].last().unwrap().level, 8);

    sim.execute_debug_command(1, pos, DebugCommand::GrowAllCrops)
        .unwrap();
    assert!(sim.crop_plots.iter().all(|c| c.stage == c.max_stage));

    sim.battery_stored_wh = 0.0;
    sim.force_fields.iter_mut().for_each(|f| f.active = false);
    sim.execute_debug_command(1, pos, DebugCommand::ChargePowerGrid)
        .unwrap();
    assert_eq!(sim.battery_stored_wh, 10_000.0);
    assert!(sim.force_fields.iter().all(|f| f.active));

    assert_eq!(sim.player_modes.get(&1).copied(), Some(GameMode::Survival));
    sim.execute_debug_command(1, pos, DebugCommand::SetGameMode(GameMode::Creative))
        .unwrap();
    assert_eq!(sim.player_modes.get(&1).copied(), Some(GameMode::Creative));
    sim.execute_debug_command(1, pos, DebugCommand::SetGameMode(GameMode::Survival))
        .unwrap();
    assert_eq!(sim.player_modes.get(&1).copied(), Some(GameMode::Survival));
}

#[test]
fn disabling_force_field_allows_tornado_testing_and_season_debug_piles_snow() {
    let mut sim = SimulationEngine::new(9001, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 2);
    sim.seed_starter_outpost_entities();
    let pos = sim.spawn_pos();

    // Trees generate outside starter outpost radius
    let has_trees = sim
        .chunks
        .values()
        .any(|c| c.contains_block(BLOCK_TIMBER_LOG) && c.contains_block(BLOCK_LEAF_FOLIAGE));
    assert!(has_trees);

    // Turn force field OFF and ensure it stays inactive across simulation ticks
    sim.execute_debug_command(1, pos, DebugCommand::SetForceFieldsEnabled(false))
        .unwrap();
    assert!(sim.force_fields.iter().all(|f| !f.enabled && !f.active));

    sim.crop_plots[0].stage = 3;
    sim.active_disasters.push(ActiveDisaster {
        id: "test_tornado".into(),
        kind: DisasterKind::Tornado,
        x: sim.crop_plots[0].pos.x as f64,
        z: sim.crop_plots[0].pos.z as f64,
        vx: 0.0,
        vz: 0.0,
        radius: 20.0,
        intensity: 1.0,
        ticks_remaining: 50,
    });
    sim.step_single_tick();
    assert!(sim.force_fields.iter().all(|f| !f.active));
    assert_eq!(sim.crop_plots[0].stage, 0);

    // Re-enable force field
    sim.execute_debug_command(1, pos, DebugCommand::SetForceFieldsEnabled(true))
        .unwrap();
    sim.step_single_tick();
    assert!(sim.force_fields.iter().all(|f| f.enabled && f.active));

    // Switch to Winter -> snow piles up outside force field dome
    sim.execute_debug_command(1, pos, DebugCommand::SetSeason(Season::Winter))
        .unwrap();
    assert_eq!(sim.calendar.current_season, Season::Winter);
    for _ in 0..20 {
        sim.step_single_tick();
    }
    let snow_count: usize = sim
        .chunks
        .values()
        .map(|c| c.count_block_by(|b| matches!(b, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT)))
        .sum();
    assert!(snow_count > 0);
    assert!(!sim.seasonal_dirty_chunks.is_empty());

    // Switch to Autumn -> snow clears and calendar updates
    sim.execute_debug_command(1, pos, DebugCommand::SetSeason(Season::Autumn))
        .unwrap();
    assert_eq!(sim.calendar.current_season, Season::Autumn);
    let remaining_snow: usize = sim
        .chunks
        .values()
        .map(|c| c.count_block_by(|b| matches!(b, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT)))
        .sum();
    assert_eq!(remaining_snow, 0);
}

#[test]
fn dictionary_items_and_biomes_register_and_control_snow_per_biome() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    let mut pack = LoadedPack::default();
    pack.items.push(ItemDefPack {
        id: "mod:obsidian_tile".into(),
        name: "Obsidian Tile".into(),
        short_code: "OBS".into(),
        category: "Building".into(),
        stack_size: 64,
        placeable_block_id: Some(BLOCK_STORM_SLATE),
        placeable_block: None,
        swatch_rgba: [0.2, 0.2, 0.28, 1.0],
        description: "Custom modded tile".into(),
        tags: vec!["mod".into()],
    });
    sim.register_pack(pack);

    assert_eq!(sim.resolve_item_name("mod:obsidian_tile"), "Obsidian Tile");
    assert_eq!(sim.resolve_item_short_code("mod:obsidian_tile"), "OBS");
    assert_eq!(
        sim.resolve_block_id_for_item("mod:obsidian_tile"),
        Some(BLOCK_STORM_SLATE)
    );

    // Locate a pure-desert land chunk and a pure-snowy land chunk above sea level
    let mut desert_chunk = None;
    let mut snowy_chunk = None;
    for cz in -32..=32 {
        for cx in -32..=32 {
            let h = sample_surface_height(sim.world_seed, cx * 16 + 8, cz * 16 + 8);
            if !(SEA_LEVEL_Y + 4..SEA_LEVEL_Y + 450).contains(&h) {
                continue;
            }
            let is_all = |target: content_loader::BiomeClimate| -> bool {
                (0..16).all(|lz| {
                    (0..16).all(|lx| {
                        sim.current_biome_at(cx * 16 + lx, cz * 16 + lz).climate == target
                    })
                })
            };
            if desert_chunk.is_none() && is_all(content_loader::BiomeClimate::Desert) {
                desert_chunk = Some((cx, cz));
            }
            if snowy_chunk.is_none() && is_all(content_loader::BiomeClimate::Snowy) {
                snowy_chunk = Some((cx, cz));
            }
            if desert_chunk.is_some() && snowy_chunk.is_some() {
                break;
            }
        }
        if desert_chunk.is_some() && snowy_chunk.is_some() {
            break;
        }
    }
    let d_coord = desert_chunk.expect("seed 42026 should generate desert biome chunk");
    let s_coord = snowy_chunk.expect("seed 42026 should generate snowy biome chunk");
    sim.ensure_chunk(d_coord.0, d_coord.1);
    sim.ensure_chunk(s_coord.0, s_coord.1);

    sim.execute_debug_command(
        1,
        [0.0, 267.0, 0.0],
        DebugCommand::SetSeason(Season::Winter),
    )
    .unwrap();
    for _ in 0..40 {
        sim.step_seasonal_snow(sim.tick_count + 1, 256);
        sim.tick_count += 1;
    }

    let count_surface_snow = |chunk: &VoxelChunk| -> usize {
        let mut count = 0;
        for lz in 0..CHUNK_SIZE_Z {
            for lx in 0..CHUNK_SIZE_X {
                if let Some((_, top_b)) = chunk.top_solid_or_water_column(lx, lz) {
                    if matches!(top_b, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT) {
                        count += 1;
                    }
                }
            }
        }
        count
    };
    let desert_snow = count_surface_snow(&sim.chunks[&d_coord]);
    let snowy_snow = count_surface_snow(&sim.chunks[&s_coord]);
    assert_eq!(desert_snow, 0, "desert biome must stay snow-free in winter");
    assert!(snowy_snow > 0, "snowy biome must accumulate snow in winter");
}

#[test]
fn timed_crafting_queue_completes_across_simulation_ticks() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Miller".into(),
            pos: [4.5, 260.0, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.set_block(5, 260, 4, BLOCK_MILLSTONE);

    let before_flour = sim.player_inventories[&1].count_item("aetherwork:golden_flour");
    let msg = sim
        .enqueue_craft(1, "aetherwork:mill_sun_wheat", 1, false)
        .expect("enqueue millstone job");
    assert!(msg.contains("Queued"));
    assert_eq!(sim.crafting_summary(1).queued_jobs, 1);

    for _ in 0..39 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:golden_flour"),
        before_flour
    );

    sim.step_single_tick();
    assert_eq!(sim.crafting_summary(1).queued_jobs, 0);
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:golden_flour"),
        before_flour + 3
    );
}

#[test]
fn workbench_proximity_portable_bench_and_hand_crafting_enforcement() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Crafter".into(),
            pos: [4.5, 260.0, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );

    // No station nearby: station crafting is blocked, hand crafting works
    assert_eq!(sim.player_crafting_access(1), StationAccess::default());
    assert!(sim
        .craft_recipe(1, "aetherwork:craft_slate_pickaxe")
        .is_err());

    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:timber_log", 2);
    sim.craft_recipe(1, "aetherwork:saw_timber_planks")
        .expect("hand sawing planks works anywhere");
    sim.craft_recipe(1, "aetherwork:saw_timber_planks")
        .expect("hand sawing planks works anywhere");
    sim.craft_recipe(1, "aetherwork:craft_workbench")
        .expect("hand crafting workbench works anywhere");
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:workbench"),
        1
    );

    // Place workbench at (7, 260, 4) -> unlocks FieldBench, still requires Arc Furnace for smelting
    sim.set_block(7, 260, 4, BLOCK_WORKBENCH);
    assert_eq!(sim.player_crafting_access(1), StationAccess::with_bench());
    sim.craft_recipe(1, "aetherwork:craft_slate_pickaxe")
        .expect("nearby workbench unlocks tool crafting");
    assert!(sim
        .enqueue_craft(1, "aetherwork:smelt_copper_ingot", 1, false)
        .is_err());

    // Moving player out of proximity re-locks FieldBench
    sim.players.get_mut(&1).unwrap().pos = [30.0, 260.0, 30.0];
    assert_eq!(sim.player_crafting_access(1), StationAccess::default());
    assert!(sim.craft_recipe(1, "aetherwork:craft_aether_orb").is_err());

    // Carrying Portable Workbench unlocks FieldBench anywhere; Portable Furnace unlocks ArcSmelter anywhere
    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:portable_workbench", 1);
    assert!(sim.player_crafting_access(1).field_bench);
    assert!(!sim.player_crafting_access(1).arc_smelter);
    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:portable_furnace", 1);
    assert!(sim.player_crafting_access(1).arc_smelter);
    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:raw_copper", 2);
    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:aether_coal", 1);
    sim.enqueue_craft(1, "aetherwork:smelt_copper_ingot", 1, true)
        .expect("portable furnace allows smelting anywhere");
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:copper_ingot"),
        10
    );

    // Place Loom & Mixer Vat nearby -> unlocks each specific station
    let mut p2_pos = [4.5, 260.0, 4.5];
    sim.set_block(5, 260, 5, BLOCK_LOOM);
    sim.set_block(6, 260, 5, BLOCK_MIXER_VAT);
    p2_pos[0] += 0.0;
    sim.players.get_mut(&1).unwrap().pos = p2_pos;
    let near = sim.player_crafting_access(1);
    assert!(near.field_bench && near.loom_press && near.mixer_vat && near.arc_smelter);
}

#[test]
fn saved_player_snapshot_restore_catalog_and_teleport_spawn_work() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.ensure_player_profile(7);
    sim.players.insert(
        7,
        RemotePlayerState {
            id: 7,
            name: "Hedgie".into(),
            pos: [120.5, 285.0, -45.25],
            yaw: 1.23,
            pitch: -0.42,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.player_inventories
        .get_mut(&7)
        .unwrap()
        .add_item("aetherwork:portable_furnace", 1);

    sim.snapshot_active_player(7);
    sim.players.remove(&7);
    sim.player_inventories.remove(&7);

    let restored = sim
        .restore_player_from_saved(99, "  hedgie ")
        .expect("case-insensitive saved player record should restore");
    assert_eq!(restored.pos, [120.5, 285.0, -45.25]);
    assert!((restored.yaw - 1.23).abs() < 1e-5);
    assert_eq!(
        sim.player_inventories[&99].count_item("aetherwork:portable_furnace"),
        1
    );

    let catalog = sim.catalog_item_ids();
    assert!(catalog.contains(&"aetherwork:millstone".to_string()));
    assert!(catalog.contains(&"aetherwork:portable_furnace".to_string()));

    let spawn = sim.spawn_pos();
    let tp_msg = sim
        .execute_debug_command(7, [120.5, 285.0, -45.25], DebugCommand::TeleportSpawn)
        .unwrap();
    assert!(tp_msg.contains("Outpost Spawn"));
    let _ = spawn;
}

#[test]
fn simulation_crafting_grid_respects_hand_and_workbench_modes() {
    let mut sim = SimulationEngine::new(42_027, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "GridCrafter".into(),
            pos: [4.5, 260.0, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    // Place plank stack in slot 19 (empty in starter_kit)
    sim.player_inventories.get_mut(&1).unwrap().slots[19] = Some(ItemStack {
        item_id: "aetherwork:timber_plank".into(),
        count: 10,
    });

    // Without workbench: hand grid (36, 37, 39, 40) is unlocked, outer (38, 42) is locked
    assert!(sim.can_transfer_inventory_slots(1, 19, 36, true));
    assert!(!sim.can_transfer_inventory_slots(1, 19, 38, true));
    assert!(!sim.can_transfer_inventory_slots(1, 19, 42, false));
    assert!(sim
        .load_recipe_into_grid(1, "aetherwork:craft_slate_pickaxe")
        .is_err());

    // Craft Workbench in 2x2 hand grid
    sim.load_recipe_into_grid(1, "aetherwork:craft_workbench")
        .expect("2x2 workbench loads in hand mode");
    sim.craft_from_grid(1)
        .expect("2x2 workbench crafts in hand grid");
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:workbench"),
        1
    );

    // Place workbench nearby -> outer 3x3 slots unlock -> pickaxe can be loaded & crafted
    sim.set_block(6, 260, 4, BLOCK_WORKBENCH);
    assert!(sim.can_transfer_inventory_slots(1, 19, 38, true));
    sim.load_recipe_into_grid(1, "aetherwork:craft_slate_pickaxe")
        .expect("3x3 slate pickaxe loads with workbench");
    let before_picks = sim.player_inventories[&1].count_item("aetherwork:slate_pickaxe");
    sim.craft_from_grid(1)
        .expect("slate pickaxe crafts from 3x3 grid");
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:slate_pickaxe"),
        before_picks + 1
    );

    // Put item into outer slot 44 while at bench, walk away, verify drag-out & clear work
    assert!(sim.can_transfer_inventory_slots(1, 19, 44, true));
    assert!(sim
        .player_inventories
        .get_mut(&1)
        .unwrap()
        .move_one_between_slots(19, 44));
    sim.players.get_mut(&1).unwrap().pos = [40.0, 260.0, 40.0];
    assert!(!sim.can_transfer_inventory_slots(1, 19, 44, true));
    // Slot 20 holds crafted Workbench, so swapping it back into locked slot 44 is rejected
    assert!(!sim.can_transfer_inventory_slots(1, 44, 20, false));
    // Empty slot 22 can cleanly receive the stranded item out of locked slot 44
    assert!(sim.can_transfer_inventory_slots(1, 44, 22, false));
    assert!(sim.clear_craft_grid(1));
    assert!(sim.player_inventories[&1]
        .craft_grid
        .iter()
        .all(|s| s.is_none()));
}

#[test]
fn water_falls_spreads_forms_infinite_source_and_drains() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Build elevated stone ledge at Y = 300 from x = 3..=7, z = 4..=8 and basin below at Y = 296
    for z in 3..=9 {
        for x in 2..=12 {
            sim.set_block(x, 296, z, BLOCK_STORM_SLATE);
        }
    }
    for z in 4..=8 {
        for x in 3..=7 {
            sim.set_block(x, 300, z, BLOCK_STORM_SLATE);
        }
    }

    // Place source on ledge at (6, 301, 6) next to drop at x = 8 -> should seek cliff & cascade down
    sim.set_block(6, 301, 6, BLOCK_WATER);
    crate::water::enqueue_water_neighbors(sim.fluid_queue_mut(WorldFluidKind::Water), 6, 301, 6);
    for _ in 0..20 {
        sim.step_water_simulation(256);
    }

    // Drop-seeking spread flowed toward (8, 301, 6) and fell vertically to Y = 297..=300
    assert!(is_water_block(sim.get_block(7, 301, 6)));
    assert_eq!(sim.get_block(8, 300, 6), BLOCK_WATER_FLOW_BASE);
    assert_eq!(sim.get_block(8, 297, 6), BLOCK_WATER_FLOW_BASE);

    // Two horizontal sources separated by 1 air block over solid ground create an infinite source
    sim.set_block(4, 297, 4, BLOCK_WATER);
    sim.set_block(6, 297, 4, BLOCK_WATER);
    crate::water::enqueue_water_neighbors(sim.fluid_queue_mut(WorldFluidKind::Water), 5, 297, 4);
    for _ in 0..6 {
        sim.step_water_simulation(256);
    }
    assert_eq!(sim.get_block(5, 297, 4), BLOCK_WATER);

    // Removing the ledge source at (6, 301, 6) drains the downstream waterfall cleanly
    sim.set_block(6, 301, 6, BLOCK_AIR);
    crate::water::enqueue_water_neighbors(sim.fluid_queue_mut(WorldFluidKind::Water), 6, 301, 6);
    for _ in 0..30 {
        sim.step_water_simulation(512);
    }
    assert_eq!(sim.get_block(7, 301, 6), BLOCK_AIR);
    assert_eq!(sim.get_block(8, 300, 6), BLOCK_AIR);
    assert_eq!(sim.get_block(8, 298, 6), BLOCK_AIR);
}

#[test]
fn spawn_pos_and_cave_teleport_never_clip_into_walls_or_ground() {
    for seed in [1_u64, 42_026, 87_110_679, 999_999] {
        let mut sim = SimulationEngine::new(seed, TickConfig::default());
        sim.ensure_chunks_around(0, 0, 2);

        let eye = sim.spawn_pos();
        let physics = PlayerPhysicsState::from_eye_pos(eye);
        assert!(
            !physics.aabb_collides_at(physics.feet_pos, &|x, y, z| {
                is_block_collidable(sim.get_block(x, y, z))
            }),
            "seed {seed}: spawn_pos overlapped solid blocks at {:?}",
            physics.feet_pos
        );
        let foot_wx = physics.feet_pos[0].floor() as i32;
        let foot_wy = physics.feet_pos[1].floor() as i32;
        let foot_wz = physics.feet_pos[2].floor() as i32;
        assert!(
            sim.is_stand_spot_safe(foot_wx, foot_wy, foot_wz),
            "seed {seed}: spawn spot must have solid dry floor + 3-block headroom"
        );

        // Even if someone walls off (0, -10), spawn_pos finds an unobstructed adjacent spot
        for dy in 0..=4 {
            sim.set_block(0, foot_wy + dy, -10, BLOCK_STORM_SLATE);
        }
        let alt_eye = sim.spawn_pos();
        let alt_phys = PlayerPhysicsState::from_eye_pos(alt_eye);
        assert!(
            !alt_phys.aabb_collides_at(alt_phys.feet_pos, &|x, y, z| {
                is_block_collidable(sim.get_block(x, y, z))
            }),
            "seed {seed}: blocked spawn fallback still overlapped solid blocks"
        );

        // Scenic grotto teleport must land in open cavern air, never inside a cave wall
        let (gx, gz) = crate::caves::starter_grotto_coords(seed);
        let (gcx, gcz, _, _) = world_to_chunk_coord(gx, gz);
        for cz in (gcz - 2)..=(gcz + 2) {
            for cx in (gcx - 2)..=(gcx + 2) {
                sim.ensure_chunk(cx, cz);
            }
        }
        let cave_eye = sim.find_safe_cave_pos(gx, gz);
        let cave_phys = PlayerPhysicsState::from_eye_pos(cave_eye);
        assert!(
            !cave_phys.aabb_collides_at(cave_phys.feet_pos, &|x, y, z| {
                is_block_collidable(sim.get_block(x, y, z))
            }),
            "seed {seed}: cave teleport landed inside rock wall at {:?}",
            cave_phys.feet_pos
        );

        // Buried feet must be recovered to clear ground
        let stuck_feet = [0.5, (foot_wy - 4) as f32, -10.5];
        let unstuck_eye = sim
            .find_unstuck_eye_pos(stuck_feet)
            .expect("expected buried feet to trigger unstuck recovery");
        let recovered = PlayerPhysicsState::from_eye_pos(unstuck_eye);
        assert!(
            !recovered.aabb_collides_at(recovered.feet_pos, &|x, y, z| {
                is_block_collidable(sim.get_block(x, y, z))
            }),
            "seed {seed}: recovered position still clipped into blocks"
        );
    }
}

#[test]
fn felling_tree_cactus_and_bamboo_clears_structure_preserves_cabins_and_neighbors() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.ensure_player_profile(1);

    // Tree A at (4, 100..=103, 4) + leaves
    for dy in 0..=3 {
        sim.set_block(4, 100 + dy, 4, BLOCK_TIMBER_LOG);
    }
    for lx in 3..=5 {
        for lz in 3..=5 {
            for ly in 102..=104 {
                if sim.get_block(lx, ly, lz) == BLOCK_AIR {
                    sim.set_block(lx, ly, lz, BLOCK_LEAF_FOLIAGE);
                }
            }
        }
    }

    // Neighbor Tree B at (9, 100..=103, 4) + leaves (just outside leaf crown distance 3)
    for dy in 0..=3 {
        sim.set_block(9, 100 + dy, 4, BLOCK_TIMBER_LOG);
    }
    for lx in 8..=10 {
        for lz in 3..=5 {
            for ly in 102..=104 {
                if sim.get_block(lx, ly, lz) == BLOCK_AIR {
                    sim.set_block(lx, ly, lz, BLOCK_LEAF_FOLIAGE);
                }
            }
        }
    }

    // Player log cabin wall (logs without attached leaves) at (12, 100..=101, 4..=5)
    sim.set_block(12, 100, 4, BLOCK_TIMBER_LOG);
    sim.set_block(12, 101, 4, BLOCK_TIMBER_LOG);
    sim.set_block(12, 100, 5, BLOCK_TIMBER_LOG);

    let before_timber = sim.player_inventories[&1].count_item("aetherwork:timber_log");
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Lumberjack".into(),
            pos: [4.5, 101.2, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    let touched = sim.harvest_or_break_block(1, 4, 100, 4);
    assert_eq!(touched, Some((0, 0)));

    // Tree A trunk & crown cleared
    for dy in 0..=3 {
        assert_eq!(sim.get_block(4, 100 + dy, 4), BLOCK_AIR);
    }
    assert_eq!(sim.get_block(5, 104, 5), BLOCK_AIR);

    // Neighbor Tree B preserved
    assert_eq!(sim.get_block(9, 100, 4), BLOCK_TIMBER_LOG);
    assert_eq!(sim.get_block(9, 104, 4), BLOCK_LEAF_FOLIAGE);

    // Tree drops BOTH wood logs and saplings in the world, picked up when ticks step
    assert!(
        sim.dropped_items
            .iter()
            .any(|d| d.item_id == "aetherwork:timber_sapling" && d.count >= 1),
        "felling a tree must drop saplings into the world"
    );
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:timber_log"),
        before_timber + 4
    );
    assert!(
        sim.player_inventories[&1].count_item("aetherwork:timber_sapling") >= 1,
        "player should pick up dropped saplings"
    );

    let events = sim.drain_pending_falling_plants();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, FallingPlantKind::Tree);

    // Cabin logs have no leaves, so breaking bottom breaks only 1 block and does NOT emit FallingPlantEvent
    sim.harvest_or_break_block(1, 12, 100, 4);
    assert_eq!(sim.get_block(12, 100, 4), BLOCK_AIR);
    assert_eq!(sim.get_block(12, 101, 4), BLOCK_TIMBER_LOG);
    assert_eq!(sim.get_block(12, 100, 5), BLOCK_TIMBER_LOG);
    assert!(sim.drain_pending_falling_plants().is_empty());

    // Cactus column (3 blocks) at (6, 100..=102, 10)
    for dy in 0..=2 {
        sim.set_block(6, 100 + dy, 10, BLOCK_CACTUS);
    }
    sim.players.get_mut(&1).unwrap().pos = [6.5, 101.2, 10.5];
    sim.harvest_or_break_block(1, 6, 100, 10);
    for dy in 0..=2 {
        assert_eq!(sim.get_block(6, 100 + dy, 10), BLOCK_AIR);
    }
    let cactus_evs = sim.drain_pending_falling_plants();
    assert_eq!(cactus_evs.len(), 1);
    assert_eq!(cactus_evs[0].kind, FallingPlantKind::Cactus);
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:cactus_segment"),
        3
    );

    // Bamboo stalk (4 blocks + leaf tip) at (2, 100..=104, 12)
    for dy in 0..=3 {
        sim.set_block(2, 100 + dy, 12, BLOCK_BAMBOO);
    }
    sim.set_block(2, 104, 12, BLOCK_LEAF_FOLIAGE);
    sim.players.get_mut(&1).unwrap().pos = [2.5, 101.2, 12.5];
    sim.harvest_or_break_block(1, 2, 100, 12);
    for dy in 0..=4 {
        assert_eq!(sim.get_block(2, 100 + dy, 12), BLOCK_AIR);
    }
    let bamboo_evs = sim.drain_pending_falling_plants();
    assert_eq!(bamboo_evs.len(), 1);
    assert_eq!(bamboo_evs[0].kind, FallingPlantKind::Bamboo);
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:bamboo_culm"),
        4
    );
}

#[test]
fn wild_kin_spawn_biome_natives_and_follow_distant_players() {
    let mut sim = SimulationEngine::new(98_765, TickConfig::default());
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    if let Ok(packs) = content_loader::load_packs_from_dir(&packs_dir) {
        for pack in packs {
            sim.register_pack(pack);
        }
    }

    // Helper to locate a dry coordinate for a target BiomeClimate
    fn find_climate_coords(
        sim: &SimulationEngine,
        climate: BiomeClimate,
    ) -> (i32, i32, Vec<String>) {
        for r in (220..=3000).step_by(80) {
            for angle_idx in 0..24 {
                let ang = (angle_idx as f32) * (std::f32::consts::TAU / 24.0);
                let wx = (ang.cos() * r as f32).round() as i32;
                let wz = (ang.sin() * r as f32).round() as i32;
                let biome = sim.current_biome_at(wx, wz).clone();
                let (_, is_water) = sim.find_kin_ground_y_with_biomes(wx, wz, &sim.pack_biomes);
                if biome.climate == climate && !is_water && !biome.native_kin.is_empty() {
                    return (wx, wz, biome.native_kin);
                }
            }
        }
        panic!("could not locate coordinate for climate {climate:?}");
    }

    for climate in [
        BiomeClimate::Desert,
        BiomeClimate::Snowy,
        BiomeClimate::Tropical,
    ] {
        let (wx, wz, _expected) = find_climate_coords(&sim, climate);
        sim.wild_kin.clear();
        for _ in 0..6 {
            sim.spawn_wild_kin_near(wx as f32, wz as f32);
        }
        assert_eq!(sim.wild_kin.len(), 6);
        for kin in &sim.wild_kin {
            let kx = kin.pos[0].round() as i32;
            let kz = kin.pos[2].round() as i32;
            let k_biome = sim.current_biome_at(kx, kz);
            let aq_biome = sample_aquatic_biome_column(
                sim.world_seed,
                sim.world_ceiling,
                kx,
                kz,
                &sim.pack_biomes,
            );
            let is_biome_native = k_biome.native_kin.contains(&kin.species_id)
                || sim
                    .pack_kin
                    .get(&kin.species_id)
                    .map(|d| {
                        d.preferred_biomes.contains(&k_biome.id)
                            || aq_biome
                                .is_some_and(|ab| d.preferred_biomes.iter().any(|b| b == ab.id()))
                    })
                    .unwrap_or(false);
            let is_swimming = kin.behavior == KinBehavior::Swimming
                || kin_is_pure_swimmer(&kin.species_id, kin.body_archetype);
            let has_swimmer_native = sim.biome_has_swimmer_native(k_biome);
            if is_swimming && !has_swimmer_native {
                assert!(
                    kin_can_swim(&kin.species_id, &kin.primary_element, kin.body_archetype),
                    "water spawn {} ({}) in non-aquatic biome {} must be a valid swimmer",
                    kin.name,
                    kin.species_id,
                    k_biome.id
                );
            } else {
                assert!(
                    is_biome_native,
                    "Kin {} ({}) spawned at {:?} in biome {} which expects {:?}",
                    kin.name, kin.species_id, kin.pos, k_biome.id, k_biome.native_kin
                );
            }
        }
    }

    // Verify distant player movement despawns starter origin Kin and spawns new biome Kin
    // without clamping coordinates back to [-36, 36].
    sim.wild_kin.clear();
    sim.ensure_chunks_around(0, 0, 1);
    sim.seed_starter_outpost_entities();
    let origin_ids: HashSet<u64> = sim.wild_kin.iter().map(|k| k.id).collect();
    assert!(!origin_ids.is_empty());

    let (far_x, far_z, _) = find_climate_coords(&sim, BiomeClimate::Desert);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Explorer".into(),
            pos: [far_x as f32, 266.0, far_z as f32],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );

    for _ in 0..100 {
        sim.step_single_tick();
    }

    assert!(
        sim.wild_kin.iter().all(|k| !origin_ids.contains(&k.id)),
        "stale origin Kin should despawn when player moves far away"
    );
    assert!(
        sim.wild_kin.len() >= 3,
        "expected biome-native Kin to spawn near distant player, got {}",
        sim.wild_kin.len()
    );
    for kin in &sim.wild_kin {
        let dist_to_player = (kin.pos[0] - far_x as f32).hypot(kin.pos[2] - far_z as f32);
        assert!(
            dist_to_player <= 150.0,
            "spawned Kin {:?} should stay near player ({}, {}) and not clamp to (0,0)",
            kin.pos,
            far_x,
            far_z
        );
        assert!(
            kin.pos[0].abs() > 36.0 || kin.pos[2].abs() > 36.0,
            "Kin {:?} was unexpectedly clamped back inside [-36, 36]",
            kin.pos
        );
    }
}

#[test]
fn dense_section_data_shares_arc_until_mutated() {
    let mut chunk = VoxelChunk::new_empty(0, 0);
    chunk.fill_section_uniform(1, BLOCK_STORM_SLATE);
    chunk.set(2, 18, 3, BLOCK_AIR);
    chunk.set(4, 19, 5, BLOCK_WATER);

    let initial_count = match chunk.section(1) {
        Some(ChunkSection::Dense(dense)) => dense.strong_count(),
        other => panic!("expected dense section, got {other:?}"),
    };
    assert_eq!(initial_count, 1);

    let mut cloned = chunk.clone();
    let shared_count = match (chunk.section(1), cloned.section(1)) {
        (Some(ChunkSection::Dense(a)), Some(ChunkSection::Dense(b))) => {
            (a.strong_count(), b.strong_count())
        }
        _ => panic!("expected dense sections after clone"),
    };
    assert_eq!(shared_count, (2, 2));

    // No-op write must keep sharing the underlying Arc.
    cloned.set(2, 18, 3, BLOCK_AIR);
    let after_noop = match cloned.section(1) {
        Some(ChunkSection::Dense(b)) => b.strong_count(),
        _ => panic!("expected dense section"),
    };
    assert_eq!(after_noop, 2);

    // Actual mutation triggers CoW copy and isolates cloned from original.
    cloned.set(3, 18, 3, BLOCK_RICH_LOAM);
    let after_mut = match (chunk.section(1), cloned.section(1)) {
        (Some(ChunkSection::Dense(a)), Some(ChunkSection::Dense(b))) => {
            (a.strong_count(), b.strong_count())
        }
        _ => panic!("expected dense sections after mutation"),
    };
    assert_eq!(after_mut, (1, 1));
    assert_ne!(chunk.get(3, 18, 3), BLOCK_RICH_LOAM);
    assert_eq!(cloned.get(3, 18, 3), BLOCK_RICH_LOAM);
}

#[test]
fn cave_tunnel_two_blocks_tall_passes_stand_check_and_local_unstuck() {
    let mut sim = SimulationEngine::new(99_999, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    for sy in 0..=12 {
        chunk.fill_section_uniform(sy, BLOCK_STORM_SLATE);
    }
    // Carve a 2-block-tall cave tunnel at y=40..=41 across x=4..=10, z=4..=10 (surface > y=200).
    for z in 4..=10 {
        for x in 4..=10 {
            chunk.set(x, 40, z, BLOCK_AIR);
            chunk.set(x, 41, z, BLOCK_AIR);
        }
    }
    sim.chunks.insert((0, 0), chunk);

    assert!(
        sim.is_stand_spot_safe(6, 40, 6),
        "2-block-tall cave tunnel must satisfy player standing headroom"
    );

    // Player feet inside solid wall right next to the 2-block cave room.
    let stuck_feet = [11.5, 40.02, 6.5];
    let recovered = sim
        .find_unstuck_eye_pos(stuck_feet)
        .expect("expected local cave unstuck spot");
    assert!(
            recovered[1] < 43.0,
            "unstuck should keep player inside the 2-block cave instead of teleporting to surface, got {:?}",
            recovered
        );
}

#[test]
fn dry_cave_edits_do_not_enqueue_water_while_water_adjacent_edits_do() {
    let mut sim = SimulationEngine::new(55_555, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    for sy in 0..=3 {
        chunk.fill_section_uniform(sy, BLOCK_STORM_SLATE);
    }
    chunk.set(6, 12, 6, BLOCK_AIR);
    chunk.set(12, 20, 12, BLOCK_WATER);
    sim.chunks.insert((0, 0), chunk);

    sim.ensure_player_profile(1);
    sim.fluid_queue_mut(WorldFluidKind::Water).clear();
    sim.dirty_block_updates.clear();

    // Dry dig in stone cave must not enqueue anything onto the water queue.
    assert!(sim.harvest_or_break_block(1, 5, 12, 6).is_some());
    assert!(sim.fluid_queue(WorldFluidKind::Water).is_empty());

    // Dry placement in stone cave must not enqueue anything onto the water queue.
    let slate_item = sim.resolve_item_for_block(BLOCK_STORM_SLATE).unwrap();
    if let Some(inv) = sim.player_inventories.get_mut(&1) {
        inv.selected_slot = 0;
        inv.slots[0] = Some(ItemStack {
            item_id: slate_item,
            count: 4,
        });
    }
    assert!(sim.place_selected_item(1, 5, 12, 6).is_some());
    assert!(sim.fluid_queue(WorldFluidKind::Water).is_empty());

    // Breaking next to water MUST enqueue and emit water block deltas when stepped.
    assert!(sim.harvest_or_break_block(1, 11, 20, 12).is_some());
    assert!(!sim.fluid_queue(WorldFluidKind::Water).is_empty());
    sim.step_water_simulation(32);
    assert!(!sim.dirty_block_updates.is_empty());
}

#[test]
fn sky_access_detects_cave_roof_and_shields_underground_crops() {
    let mut sim = SimulationEngine::new(42_424, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    for sy in 0..=1 {
        chunk.fill_section_uniform(sy, BLOCK_STORM_SLATE);
    }
    // Cave pocket inside section 1 (y=16..=23) covered by stone roof y=24..=31.
    for y in 17..=23 {
        chunk.set(6, y, 6, BLOCK_AIR);
    }
    sim.chunks.insert((0, 0), chunk);

    assert!(!sim.has_sky_access(6, 17, 6));
    assert!(sim.has_sky_access(6, 32, 6));

    sim.crop_plots.push(CropPlot {
        id: "crop_cave".into(),
        pos: BlockPos { x: 6, y: 17, z: 6 },
        crop_id: "wheat".into(),
        stage: 2,
        max_stage: 4,
        ticks_in_stage: 5,
        growth_ticks_per_stage: 200,
        hydrated: false,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });
    sim.crop_plots.push(CropPlot {
        id: "crop_surface".into(),
        pos: BlockPos { x: 6, y: 32, z: 6 },
        crop_id: "wheat".into(),
        stage: 2,
        max_stage: 4,
        ticks_in_stage: 5,
        growth_ticks_per_stage: 200,
        hydrated: false,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });

    sim.weather = Weather::Rain;
    sim.active_disasters.push(ActiveDisaster {
        id: "torn_shelter".into(),
        kind: DisasterKind::Tornado,
        x: 6.0,
        z: 6.0,
        vx: 0.0,
        vz: 0.0,
        radius: 24.0,
        intensity: 1.5,
        ticks_remaining: 50,
    });

    sim.step_single_tick();

    let cave_plot = &sim.crop_plots[0];
    let surface_plot = &sim.crop_plots[1];
    assert!(
        !cave_plot.hydrated,
        "underground crop must not be hydrated by surface rain"
    );
    assert_eq!(
        cave_plot.stage, 2,
        "underground crop must not be uprooted by surface tornado"
    );
    assert!(
        surface_plot.hydrated,
        "sky-exposed crop should be hydrated by rain"
    );
    assert_eq!(
        surface_plot.stage, 0,
        "sky-exposed crop should be uprooted by surface tornado"
    );
}

#[test]
fn describe_target_block_reports_blocks_water_levels_and_crops() {
    let mut sim = SimulationEngine::new(11_111, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    chunk.set(5, 16, 5, BLOCK_STORM_SLATE);
    chunk.set(6, 16, 5, water_block_for_level(4));
    sim.chunks.insert((0, 0), chunk);

    assert!(sim.describe_target_block(4, 16, 5).is_none());

    let slate = sim
        .describe_target_block(5, 16, 5)
        .expect("solid block should describe target");
    assert_eq!(slate.display_name, "Storm Slate");
    assert_eq!(slate.short_code, "SLT");
    assert_eq!(slate.coords, [5, 16, 5]);

    let water = sim
        .describe_target_block(6, 16, 5)
        .expect("flowing water should describe target");
    assert_eq!(water.display_name, "Flowing Water");
    assert_eq!(water.short_code, "FLW");
    assert!(water.detail.contains("FLUID L4"), "detail={}", water.detail);

    sim.crop_plots.push(CropPlot {
        id: "crop_waila".into(),
        pos: BlockPos { x: 7, y: 17, z: 5 },
        crop_id: "wheat".into(),
        stage: 2,
        max_stage: 4,
        ticks_in_stage: 0,
        growth_ticks_per_stage: 100,
        hydrated: true,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });
    let crop = sim
        .describe_target_block(7, 17, 5)
        .expect("crop plot should describe target");
    assert_eq!(crop.short_code, "CRP");
    assert!(
        crop.detail.contains("CROP 2/4 HYD"),
        "detail={}",
        crop.detail
    );
}

#[test]
fn windmill_spanner_assembles_carousel_and_resolves_sail_lookup() {
    let mut sim = SimulationEngine::new(42, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    let hub = BlockPos { x: 8, y: 20, z: 8 };
    chunk.set(8, 20, 8, BLOCK_WINDMILL_BEARING);
    for d in 1..=3 {
        chunk.set(8 + d, 20, 8, BLOCK_WINDMILL_SAIL);
        chunk.set(8 - d, 20, 8, BLOCK_WINDMILL_SAIL);
        chunk.set(8, 20, 8 + d, BLOCK_WINDMILL_SAIL);
        chunk.set(8, 20, 8 - d, BLOCK_WINDMILL_SAIL);
    }
    sim.chunks.insert((0, 0), chunk);
    sim.register_placed_kinetic_block(hub, BLOCK_WINDMILL_BEARING);
    sim.set_windmill_axis(hub, KineticAxis::Y);

    assert_eq!(
        sim.find_windmill_bearing_for_sail(BlockPos { x: 11, y: 20, z: 8 }),
        Some(hub)
    );

    let mut inv = PlayerInventory::new_empty();
    inv.slots[0] = Some(ItemStack {
        item_id: "aetherwork:wrench".into(),
        count: 1,
    });
    inv.selected_slot = 0;
    sim.player_inventories.insert(1, inv);

    let msg = sim
        .interact_with_kinetic_block(1, hub)
        .expect("Tinker's Spanner should assemble 12-vane carousel");
    assert!(msg.contains("ACTIVE"), "msg={msg}");
    assert_eq!(sim.windmills[0].assembled_blocks.len(), 12);
    assert!(sim.windmills[0].active);
    let node = sim.kinetic_graph.get_node(hub).expect("hub node");
    assert!(node.rpm > 0.0, "rpm={}", node.rpm);

    // If a bearing ever has active=true with empty assembled_blocks, Spanner should assemble it.
    let pause_msg = sim.interact_with_kinetic_block(1, hub).expect("pause");
    assert!(pause_msg.contains("PAUSED"), "pause_msg={pause_msg}");
    assert!(sim.windmills[0].assembled_blocks.is_empty());
    sim.windmills[0].active = true;
    let reassemble_msg = sim
        .interact_with_kinetic_block(1, hub)
        .expect("Spanner should assemble when active=true but assembled_blocks is empty");
    assert!(
        reassemble_msg.contains("ACTIVE"),
        "reassemble_msg={reassemble_msg}"
    );
    assert_eq!(sim.windmills[0].assembled_blocks.len(), 12);
}

#[test]
fn bevel_junction_spanner_toggles_horizontal_and_vertical_modes() {
    let mut sim = SimulationEngine::new(77, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let pos = BlockPos { x: 8, y: 20, z: 8 };
    sim.set_block(pos.x, pos.y, pos.z, BLOCK_GEARBOX);
    sim.register_placed_kinetic_block(pos, BLOCK_GEARBOX);

    let err = sim
        .interact_with_kinetic_block(1, pos)
        .expect_err("Should require Tinker's Spanner");
    assert!(err.contains("Tinker's Spanner"), "err={err}");

    let mut inv = PlayerInventory::new_empty();
    inv.slots[0] = Some(ItemStack {
        item_id: "aetherwork:wrench".into(),
        count: 1,
    });
    inv.selected_slot = 0;
    sim.player_inventories.insert(1, inv);

    let msg_v = sim
        .interact_with_kinetic_block(1, pos)
        .expect("Spanner should switch to vertical mode");
    assert!(msg_v.contains("VERTICAL"), "msg_v={msg_v}");
    assert_eq!(
        sim.kinetic_graph.get_node(pos).map(|n| n.kind),
        Some(KineticComponentKind::Gearbox { vertical: true })
    );

    let msg_h = sim
        .interact_with_kinetic_block(1, pos)
        .expect("Spanner should switch back to horizontal mode");
    assert!(msg_h.contains("HORIZONTAL"), "msg_h={msg_h}");
    assert_eq!(
        sim.kinetic_graph.get_node(pos).map(|n| n.kind),
        Some(KineticComponentKind::Gearbox { vertical: false })
    );
}

#[test]
fn world_furnace_smelts_and_bakes_independently_over_ticks() {
    let mut sim = SimulationEngine::new(77, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let pos = BlockPos { x: 6, y: 20, z: 6 };
    sim.set_block(pos.x, pos.y, pos.z, BLOCK_FURNACE);

    let mut inv = PlayerInventory::new_empty();
    inv.slots[0] = Some(ItemStack {
        item_id: "aetherwork:dough".into(),
        count: 1,
    });
    inv.slots[1] = Some(ItemStack {
        item_id: "aetherwork:aether_coal".into(),
        count: 1,
    });
    inv.selected_slot = 0;
    sim.player_inventories.insert(1, inv);

    let placed_msg = sim
        .interact_with_furnace(1, pos)
        .expect("furnace interact")
        .expect("should insert dough");
    assert!(placed_msg.contains("needs Aether Coal"), "msg={placed_msg}");
    assert_eq!(sim.player_inventories[&1].count_item("aetherwork:dough"), 0);

    // Without coal, furnace must not progress.
    for _ in 0..45 {
        sim.step_single_tick();
    }
    let stalled_info = sim.describe_target_block(pos.x, pos.y, pos.z).unwrap();
    assert!(
        stalled_info.detail.contains("NEEDS AETHER COAL"),
        "detail={}",
        stalled_info.detail
    );

    // Add Aether Coal and verify it bakes into Bread.
    sim.player_inventories.get_mut(&1).unwrap().selected_slot = 1;
    let fuel_msg = sim
        .interact_with_furnace(1, pos)
        .expect("add coal")
        .expect("should accept coal");
    assert!(fuel_msg.contains("Aether Coal"), "msg={fuel_msg}");

    for _ in 0..45 {
        sim.step_single_tick();
    }
    let done_info = sim.describe_target_block(pos.x, pos.y, pos.z).unwrap();
    assert!(
        done_info.detail.contains("DONE: Bread x2"),
        "detail={}",
        done_info.detail
    );

    let collect_msg = sim
        .interact_with_furnace(1, pos)
        .expect("collect")
        .expect("should collect bread");
    assert!(
        collect_msg.contains("Collected Bread x2"),
        "msg={collect_msg}"
    );
    assert_eq!(sim.player_inventories[&1].count_item("aetherwork:bread"), 2);

    // Multi-item batch placed in the 3x3 grid should process the whole queue.
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.craft_grid[0] = Some(ItemStack {
            item_id: "aetherwork:dough".into(),
            count: 2,
        });
        inv.craft_grid[1] = Some(ItemStack {
            item_id: "aetherwork:aether_coal".into(),
            count: 2,
        });
    }
    let batch_msg = sim
        .try_start_furnace_from_grid(1, pos)
        .expect("should start batch");
    assert!(batch_msg.contains("x2"), "batch_msg={batch_msg}");
    for _ in 0..60 {
        sim.step_single_tick();
    }
    let batch_done = sim.describe_target_block(pos.x, pos.y, pos.z).unwrap();
    assert!(
        batch_done.detail.contains("DONE: Bread x4"),
        "batch_done={}",
        batch_done.detail
    );
}

#[test]
fn wild_kin_spawn_separated_and_vary_walking_speeds() {
    let mut sim = SimulationEngine::new(101, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 2);
    for _ in 0..10 {
        sim.spawn_wild_kin_near(0.0, 0.0);
    }
    assert!(sim.wild_kin.len() >= 2);
    for i in 0..sim.wild_kin.len() {
        for j in (i + 1)..sim.wild_kin.len() {
            let dx = sim.wild_kin[i].pos[0] - sim.wild_kin[j].pos[0];
            let dz = sim.wild_kin[i].pos[2] - sim.wild_kin[j].pos[2];
            let dist = dx.hypot(dz);
            assert!(
                dist >= 2.0,
                "spawned Kin {} and {} too close: dist={dist:.2}",
                sim.wild_kin[i].id,
                sim.wild_kin[j].id
            );
        }
    }

    // Two overlapping Kin of the same archetype should separate and diverge in heading/speed.
    sim.wild_kin.clear();
    let gy = sample_surface_height(101, 20, 20) as f32;
    for (uid, yaw) in [(10_u64, 0.0_f32), (17_u64, 0.0_f32)] {
        sim.wild_kin.push(WildKinEntity {
            id: uid,
            species_id: "aetherwork:cinderkit".into(),
            name: "Cinderkit".into(),
            primary_element: "Flame".into(),
            secondary_element: None,
            dex_number: 1,
            rarity: KinRarity::Common,
            disposition: KinDisposition::Docile,
            aggression_tendency: 0.2,
            body_archetype: KinBodyArchetype::Quadruped,
            size_scale: 1.0,
            attack_damage: 6.0,
            attack_cooldown_ticks: 0,
            level: 4,
            pos: [20.0, gy, 20.0],
            yaw,
            behavior: KinBehavior::Walking,
            behavior_ticks: 200,
            hp: 24,
            max_hp: 24,
        });
    }
    for _ in 0..25 {
        sim.step_single_tick();
    }
    let k0 = &sim.wild_kin[0];
    let k1 = &sim.wild_kin[1];
    let sep = (k0.pos[0] - k1.pos[0]).hypot(k0.pos[2] - k1.pos[2]);
    assert!(
        sep >= 1.2,
        "overlapping Kin should separate, got sep={sep:.2}"
    );
    assert!(
        (k0.yaw - k1.yaw).abs() > 0.05,
        "Kin should diverge in heading: {} vs {}",
        k0.yaw,
        k1.yaw
    );
}

#[test]
fn outpost_dome_has_open_sky_and_lightning_rod_has_waila() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.seed_starter_outpost_entities();
    let outpost_y = sample_surface_height_with_ceiling(sim.world_seed, sim.world_ceiling, 0, 0);

    // No extra blocks above the Force Field Emitter at (0, outpost_y + 1, 0).
    assert_eq!(
        sim.get_block(0, outpost_y + 1, 0),
        BLOCK_FORCE_FIELD_EMITTER
    );
    assert_eq!(sim.get_block(0, outpost_y + 2, 0), BLOCK_AIR);
    assert_eq!(sim.get_block(0, outpost_y + 3, 0), BLOCK_AIR);

    // Lightning Rod at (4, outpost_y + 3, 4) is a real selectable block with WAILA + interact.
    assert_eq!(sim.get_block(4, outpost_y + 3, 4), BLOCK_LIGHTNING_ROD);
    let waila = sim
        .describe_target_block(4, outpost_y + 3, 4)
        .expect("lightning rod should have WAILA");
    assert!(waila.detail.contains("STANDBY"), "waila={}", waila.detail);
    assert!(waila.detail.contains("GRID BAT"), "waila={}", waila.detail);

    let msg = sim
        .interact_with_kinetic_block(
            1,
            BlockPos {
                x: 4,
                y: outpost_y + 3,
                z: 4,
            },
        )
        .expect("interact with lightning rod");
    assert!(msg.contains("Storm Lightning Rod"), "msg={msg}");
}

#[test]
fn adjacent_belts_transfer_items_across_corner_junction() {
    let mut sim = SimulationEngine::new(88, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let p0 = BlockPos { x: 2, y: 20, z: 2 };
    let p1 = BlockPos { x: 5, y: 20, z: 2 };
    let p2 = BlockPos { x: 6, y: 20, z: 2 };
    let p3 = BlockPos { x: 6, y: 20, z: 6 };

    // Power source driving p0..p1 and p2..p3
    sim.set_block(2, 19, 2, BLOCK_STEAM_BOILER);
    sim.register_placed_kinetic_block(BlockPos { x: 2, y: 19, z: 2 }, BLOCK_STEAM_BOILER);
    sim.set_kinetic_block_axis(BlockPos { x: 2, y: 19, z: 2 }, KineticAxis::Y);

    sim.mechanical_belts
        .push(MechanicalBelt::new("b1", p0, p1, KineticAxis::Z));
    sim.kinetic_graph.insert_node(
        p0,
        KineticComponentKind::Shaft {
            axis: KineticAxis::Y,
        },
    );
    sim.kinetic_graph.insert_node(
        p1,
        KineticComponentKind::Shaft {
            axis: KineticAxis::Z,
        },
    );
    sim.kinetic_graph.add_belt_link(p0, p1);

    sim.mechanical_belts
        .push(MechanicalBelt::new("b2", p2, p3, KineticAxis::X));
    sim.kinetic_graph.insert_node(
        p2,
        KineticComponentKind::Shaft {
            axis: KineticAxis::X,
        },
    );
    sim.kinetic_graph.insert_node(
        p3,
        KineticComponentKind::Shaft {
            axis: KineticAxis::X,
        },
    );
    sim.kinetic_graph.add_belt_link(p2, p3);
    // Couple p1 and p2 rotationally for test
    sim.kinetic_graph.add_belt_link(p1, p2);
    sim.rebuild_machine_index();

    assert!(sim.mechanical_belts[0].try_insert("aetherwork:rich_loam", 1, false));
    for _ in 0..80 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0].items.is_empty(),
        "first belt should have handed off item"
    );
    assert_eq!(
        sim.mechanical_belts[1].items.len(),
        1,
        "adjacent corner belt should receive the item"
    );
}

#[test]
fn drive_axle_seeks_neighbor_connector_and_aligns_on_placement() {
    let mut sim = SimulationEngine::new(77, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    let hub = BlockPos { x: 8, y: 20, z: 8 };
    let axle = BlockPos { x: 8, y: 19, z: 8 };
    let dynamo = BlockPos { x: 8, y: 18, z: 8 };
    let standalone_x = BlockPos { x: 4, y: 20, z: 4 };

    chunk.set(8, 20, 8, BLOCK_WINDMILL_BEARING);
    for d in 1..=3 {
        chunk.set(8 + d, 20, 8, BLOCK_WINDMILL_SAIL);
        chunk.set(8 - d, 20, 8, BLOCK_WINDMILL_SAIL);
        chunk.set(8, 20, 8 + d, BLOCK_WINDMILL_SAIL);
        chunk.set(8, 20, 8 - d, BLOCK_WINDMILL_SAIL);
    }
    chunk.set(8, 19, 8, BLOCK_SHAFT);
    chunk.set(8, 18, 8, BLOCK_KINETIC_DYNAMO);
    chunk.set(4, 20, 4, BLOCK_SHAFT);
    sim.chunks.insert((0, 0), chunk);

    sim.register_placed_kinetic_block(hub, BLOCK_WINDMILL_BEARING);
    sim.set_kinetic_block_axis(hub, KineticAxis::Y);

    // Even if clicked from a side face (preferred = Z), the Drive Axle below the
    // CAROUSEL-Y hub should seek the hub's open Y connector.
    sim.register_placed_kinetic_block(axle, BLOCK_SHAFT);
    let axle_axis = sim.resolve_kinetic_placement_axis(axle, KineticAxis::Z);
    assert_eq!(axle_axis, KineticAxis::Y);
    sim.set_kinetic_block_axis(axle, axle_axis);

    // And the Flux Dynamo below the vertical Drive Axle should snap to Y and connect.
    sim.register_placed_kinetic_block(dynamo, BLOCK_KINETIC_DYNAMO);
    let dyn_axis = sim.resolve_kinetic_placement_axis(dynamo, KineticAxis::Z);
    assert_eq!(dyn_axis, KineticAxis::Y);
    sim.set_kinetic_block_axis(dynamo, dyn_axis);

    // Standalone Drive Axle aligns with the clicked face (E/W -> X).
    sim.register_placed_kinetic_block(standalone_x, BLOCK_SHAFT);
    let solo_axis = sim.resolve_kinetic_placement_axis(standalone_x, KineticAxis::X);
    assert_eq!(solo_axis, KineticAxis::X);
    sim.set_kinetic_block_axis(standalone_x, solo_axis);

    let mut inv = PlayerInventory::new_empty();
    inv.slots[0] = Some(ItemStack {
        item_id: "aetherwork:wrench".into(),
        count: 1,
    });
    inv.selected_slot = 0;
    sim.player_inventories.insert(1, inv);
    sim.interact_with_kinetic_block(1, hub).expect("assemble");

    let dyn_rpm = sim.kinetic_graph.get_node(dynamo).expect("dynamo").rpm;
    assert!(
        dyn_rpm > 0.0,
        "connected Flux Dynamo should receive RPM through aligned Drive Axle (rpm={dyn_rpm})"
    );
}

#[test]
fn toggling_force_field_immediately_updates_active_windmills() {
    let mut sim = SimulationEngine::new(99, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    let hub = BlockPos { x: 8, y: 20, z: 8 };
    let ff_pos = BlockPos { x: 8, y: 16, z: 8 };
    chunk.set(8, 20, 8, BLOCK_WINDMILL_BEARING);
    for d in 1..=3 {
        chunk.set(8 + d, 20, 8, BLOCK_WINDMILL_SAIL);
        chunk.set(8 - d, 20, 8, BLOCK_WINDMILL_SAIL);
        chunk.set(8, 20, 8 + d, BLOCK_WINDMILL_SAIL);
        chunk.set(8, 20, 8 - d, BLOCK_WINDMILL_SAIL);
    }
    chunk.set(8, 16, 8, BLOCK_FORCE_FIELD_EMITTER);
    sim.chunks.insert((0, 0), chunk);

    sim.register_placed_kinetic_block(hub, BLOCK_WINDMILL_BEARING);
    sim.set_kinetic_block_axis(hub, KineticAxis::Y);
    let mut emitter = ForceFieldEmitter::new("ff_test", ff_pos, 24.0);
    emitter.enabled = false;
    emitter.active = false;
    sim.force_fields.push(emitter);
    sim.battery_stored_wh = 500.0;

    let mut inv = PlayerInventory::new_empty();
    inv.slots[0] = Some(ItemStack {
        item_id: "aetherwork:wrench".into(),
        count: 1,
    });
    inv.selected_slot = 0;
    sim.player_inventories.insert(1, inv);

    sim.interact_with_kinetic_block(1, hub).expect("assemble");
    assert!(sim.kinetic_graph.get_node(hub).unwrap().rpm > 0.0);

    // Turn Force Field back ON -> active windmill inside radius should immediately stall to 0 RPM.
    let msg = sim
        .interact_with_kinetic_block(1, ff_pos)
        .expect("toggle force field on");
    assert!(msg.contains("ACTIVE"), "msg={msg}");
    assert_eq!(sim.kinetic_graph.get_node(hub).unwrap().rpm, 0.0);
    let waila = sim.describe_target_block(hub.x, hub.y, hub.z).unwrap();
    assert!(
        waila.detail.contains("SHIELDED BY DOME"),
        "detail={}",
        waila.detail
    );

    // Turn Force Field OFF -> windmill immediately resumes spinning.
    let off_msg = sim
        .interact_with_kinetic_block(1, ff_pos)
        .expect("toggle force field off");
    assert!(off_msg.contains("DISABLED"), "off_msg={off_msg}");
    assert!(sim.kinetic_graph.get_node(hub).unwrap().rpm > 0.0);
}

#[test]
fn feed_nozzle_auto_orients_between_chest_and_belt() {
    let mut sim = SimulationEngine::new(66_666, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let chest_pos = BlockPos { x: 3, y: 20, z: 4 };
    let nozzle_pos = BlockPos { x: 4, y: 20, z: 4 };
    let belt_start = BlockPos { x: 5, y: 20, z: 3 };
    let belt_end = BlockPos { x: 5, y: 20, z: 6 };

    assert!(sim
        .set_block(chest_pos.x, chest_pos.y, chest_pos.z, BLOCK_CHEST_WOOD)
        .is_some());
    assert!(sim
        .set_block(
            belt_start.x,
            belt_start.y,
            belt_start.z,
            BLOCK_MECHANICAL_BELT
        )
        .is_some());
    assert!(sim
        .set_block(belt_end.x, belt_end.y, belt_end.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(nozzle_pos.x, nozzle_pos.y, nozzle_pos.z, BLOCK_FUNNEL)
        .is_some());

    let resolved = sim.resolve_funnel_placement_facing(nozzle_pos, (0, 0, 1));
    assert_eq!(resolved, (1, 0, 0));
    sim.set_funnel_facing(nozzle_pos, resolved);
    assert_eq!(sim.kinetic_funnels[0].facing, (1, 0, 0));
}

#[test]
fn conveyor_lift_variable_height_ku_scaling_and_spanner_flow_reversal() {
    let mut sim = SimulationEngine::new(55_554, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.ensure_player_profile(1);
    sim.player_inventories.get_mut(&1).unwrap().slots[0] = Some(ItemStack {
        item_id: "aetherwork:wrench".into(),
        count: 1,
    });
    sim.player_inventories.get_mut(&1).unwrap().select_hotbar(0);

    let belt_a = BlockPos { x: 2, y: 20, z: 4 };
    let belt_b = BlockPos { x: 4, y: 20, z: 4 };
    let lift_base = BlockPos { x: 5, y: 20, z: 4 };
    let top_belt_a = BlockPos { x: 6, y: 25, z: 4 };
    let top_belt_b = BlockPos { x: 8, y: 25, z: 4 };
    let boiler = BlockPos { x: 4, y: 20, z: 5 };
    let boiler_lift = BlockPos { x: 5, y: 20, z: 5 };

    assert!(sim
        .set_block(belt_a.x, belt_a.y, belt_a.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(belt_b.x, belt_b.y, belt_b.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(lift_base.x, lift_base.y, lift_base.z, BLOCK_CONVEYOR_LIFT)
        .is_some());
    assert!(sim
        .set_block(boiler.x, boiler.y, boiler.z, BLOCK_STEAM_BOILER)
        .is_some());
    assert!(sim
        .set_block(
            boiler_lift.x,
            boiler_lift.y,
            boiler_lift.z,
            BLOCK_STEAM_BOILER
        )
        .is_some());

    // Variable height clamping (2..=20) & KU load scaling with height
    assert_eq!(sim.set_conveyor_lift_height(lift_base, 1).unwrap(), 2);
    let ku_at_2 = sim.conveyor_lifts[0].ku_impact();
    assert_eq!(sim.set_conveyor_lift_height(lift_base, 25).unwrap(), 20);
    let ku_at_20 = sim.conveyor_lifts[0].ku_impact();
    assert!(ku_at_20 > ku_at_2);

    // Set height = 6 so top is at y=25, matching top_belt_a
    assert_eq!(sim.set_conveyor_lift_height(lift_base, 6).unwrap(), 6);
    assert_eq!(sim.conveyor_lifts[0].top(), BlockPos { x: 5, y: 25, z: 4 });
    assert_eq!(sim.get_block(5, 25, 4), BLOCK_CONVEYOR_LIFT);
    assert_eq!(sim.get_block(5, 26, 4), BLOCK_AIR);
    assert!(sim
        .set_block(
            top_belt_a.x,
            top_belt_a.y,
            top_belt_a.z,
            BLOCK_MECHANICAL_BELT
        )
        .is_some());
    assert!(sim
        .set_block(
            top_belt_b.x,
            top_belt_b.y,
            top_belt_b.z,
            BLOCK_MECHANICAL_BELT
        )
        .is_some());

    // Spanner reverses both belt flow and lift flow
    let belt_msg = sim.interact_with_belt(1, belt_a).expect("reverse belt");
    assert!(belt_msg.contains("REVERSED"));
    assert!(sim.mechanical_belts[0].reversed);
    let belt_msg2 = sim.interact_with_belt(1, belt_a).expect("restore belt");
    assert!(belt_msg2.contains("NORMAL"));
    assert!(!sim.mechanical_belts[0].reversed);

    let lift_msg = sim
        .interact_with_conveyor_lift(1, lift_base)
        .expect("reverse lift down");
    assert!(lift_msg.contains("DOWN"));
    assert!(!sim.conveyor_lifts[0].upward);
    let lift_msg2 = sim
        .interact_with_conveyor_lift(1, lift_base)
        .expect("reverse lift up");
    assert!(lift_msg2.contains("UP"));
    assert!(sim.conveyor_lifts[0].upward);

    // Insert item on bottom belt -> rides into lift -> exits onto top belt
    assert!(sim.mechanical_belts[0].try_insert("aetherwork:copper_ingot", 1, false));
    for _ in 0..400 {
        sim.step_single_tick();
    }
    assert!(
            sim.mechanical_belts[1]
                .items
                .iter()
                .any(|it| it.item_id == "aetherwork:copper_ingot"),
            "item should ride bottom belt, climb conveyor lift, and exit onto top belt (b0={:?} rpm={:?}, lift={:?} rpm={:?}, b1={:?})",
            sim.mechanical_belts[0].items,
            sim.kinetic_graph.get_node(belt_a).map(|n| n.rpm),
            sim.conveyor_lifts[0].items,
            sim.kinetic_graph.get_node(lift_base).map(|n| n.rpm),
            sim.mechanical_belts[1].items
        );
}

#[test]
fn rotary_saw_processes_logs_on_belt_like_stamping_ram() {
    let mut sim = SimulationEngine::new(55_555, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let start = BlockPos { x: 2, y: 20, z: 4 };
    let end = BlockPos { x: 6, y: 20, z: 4 };
    let saw_pos = BlockPos { x: 4, y: 21, z: 4 };
    let boiler_pos = BlockPos { x: 5, y: 21, z: 4 };

    assert!(sim
        .set_block(start.x, start.y, start.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(end.x, end.y, end.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(saw_pos.x, saw_pos.y, saw_pos.z, BLOCK_MECHANICAL_SAW)
        .is_some());
    assert!(sim
        .set_block(boiler_pos.x, boiler_pos.y, boiler_pos.z, BLOCK_STEAM_BOILER)
        .is_some());
    sim.set_kinetic_block_axis(saw_pos, KineticAxis::X);
    sim.set_kinetic_block_axis(boiler_pos, KineticAxis::X);

    // Place a timber log midway on the belt directly underneath the Rotary Timber Mill.
    sim.mechanical_belts[0].items.push(BeltItem {
        item_id: "aetherwork:timber_log".into(),
        count: 1,
        progress: 0.5,
    });
    for _ in 0..80 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0]
            .items
            .iter()
            .any(|it| it.item_id == "aetherwork:timber_plank" && it.count >= 4),
        "belt items={:?}, saw={:?}",
        sim.mechanical_belts[0].items,
        sim.kinetic_machines.iter().find(|m| m.pos == saw_pos)
    );
}

#[test]
fn belt_queues_items_and_holds_at_busy_machine() {
    let mut sim = SimulationEngine::new(77_777, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let start = BlockPos { x: 2, y: 20, z: 4 };
    let end = BlockPos { x: 8, y: 20, z: 4 };
    let belt_drive = BlockPos { x: 2, y: 20, z: 3 };
    let saw_pos = BlockPos { x: 5, y: 21, z: 4 };
    let boiler_pos = BlockPos { x: 6, y: 21, z: 4 };

    assert!(sim
        .set_block(start.x, start.y, start.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(end.x, end.y, end.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(belt_drive.x, belt_drive.y, belt_drive.z, BLOCK_STEAM_BOILER)
        .is_some());
    assert!(sim
        .set_block(saw_pos.x, saw_pos.y, saw_pos.z, BLOCK_MECHANICAL_SAW)
        .is_some());
    assert!(sim
        .set_block(boiler_pos.x, boiler_pos.y, boiler_pos.z, BLOCK_STEAM_BOILER)
        .is_some());
    sim.set_kinetic_block_axis(belt_drive, KineticAxis::Z);
    sim.set_kinetic_block_axis(saw_pos, KineticAxis::X);
    sim.set_kinetic_block_axis(boiler_pos, KineticAxis::X);

    // Insert two logs upstream of the Saw (Saw is at progress 0.5).
    assert!(sim.mechanical_belts[0].try_insert_progress("aetherwork:timber_log", 1, 0.48));
    assert!(sim.mechanical_belts[0].try_insert_progress("aetherwork:timber_log", 1, 0.30));

    // Step a few ticks so Saw picks up the first log and the second log approaches the Saw.
    for _ in 0..8 {
        sim.step_single_tick();
    }
    // Second log must wait upstream of the Saw (< 0.52) while the Saw is still busy.
    let waiting_log = sim.mechanical_belts[0]
        .items
        .iter()
        .find(|it| it.item_id == "aetherwork:timber_log")
        .expect("second log should still be queued on belt");
    assert!(
        waiting_log.progress <= 0.50,
        "second log should wait before busy Saw instead of passing through (progress={})",
        waiting_log.progress
    );

    // Finish processing both logs.
    for _ in 0..160 {
        sim.step_single_tick();
    }
    let total_planks: u32 = sim.mechanical_belts[0]
        .items
        .iter()
        .filter(|it| it.item_id == "aetherwork:timber_plank")
        .map(|it| it.count)
        .sum();
    assert_eq!(
        total_planks, 8,
        "both queued logs should be sawn into 8 planks total (items={:?})",
        sim.mechanical_belts[0].items
    );
}

#[test]
fn placing_two_aligned_belt_blocks_connects_them() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    assert!(sim.set_block(2, 20, 4, BLOCK_MECHANICAL_BELT).is_some());
    assert!(sim.mechanical_belts.is_empty());
    assert!(sim.set_block(6, 20, 4, BLOCK_MECHANICAL_BELT).is_some());
    assert_eq!(sim.mechanical_belts.len(), 1);
    assert_eq!(
        sim.mechanical_belts[0].start,
        BlockPos { x: 2, y: 20, z: 4 }
    );
    assert_eq!(sim.mechanical_belts[0].end, BlockPos { x: 6, y: 20, z: 4 });
    assert_eq!(sim.mechanical_belts[0].axis, KineticAxis::Z);
    assert_eq!(sim.kinetic_graph.belt_links.len(), 1);
    assert_eq!(sim.get_block(4, 20, 4), BLOCK_MECHANICAL_BELT);
}

#[test]
fn mechanical_mixer_processes_flour_on_belt_and_standalone() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // 1. Standalone Mixer
    let standalone = BlockPos { x: 2, y: 20, z: 2 };
    assert!(sim
        .set_block(
            standalone.x,
            standalone.y,
            standalone.z,
            BLOCK_MECHANICAL_MIXER
        )
        .is_some());
    assert!(sim
        .set_block(
            standalone.x,
            standalone.y,
            standalone.z - 1,
            BLOCK_STEAM_BOILER
        )
        .is_some());
    assert!(sim.kinetic_machines[0].try_insert_input("aetherwork:golden_flour", 1));
    for _ in 0..40 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.kinetic_machines[0]
            .output_item
            .as_ref()
            .map(|(id, c)| (id.as_str(), *c)),
        Some(("aetherwork:dough", 1))
    );

    // 2. Mixer straddling a Mechanical Belt
    let b_start = BlockPos { x: 4, y: 20, z: 6 };
    let b_end = BlockPos { x: 8, y: 20, z: 6 };
    let mixer_pos = BlockPos { x: 6, y: 21, z: 6 };
    assert!(sim
        .set_block(b_start.x, b_start.y, b_start.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(b_end.x, b_end.y, b_end.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(b_start.x, b_start.y, b_start.z - 1, BLOCK_STEAM_BOILER)
        .is_some());
    assert!(sim
        .set_block(
            mixer_pos.x,
            mixer_pos.y,
            mixer_pos.z,
            BLOCK_MECHANICAL_MIXER
        )
        .is_some());
    assert!(sim
        .set_block(
            mixer_pos.x,
            mixer_pos.y,
            mixer_pos.z - 1,
            BLOCK_STEAM_BOILER
        )
        .is_some());

    assert!(sim.mechanical_belts[0].try_insert_at("aetherwork:golden_flour", 1, b_start));
    for _ in 0..160 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0]
            .items
            .iter()
            .any(|it| it.item_id == "aetherwork:dough"),
        "belt should carry dough produced by Mechanical Mixer (items={:?})",
        sim.mechanical_belts[0].items
    );
}

#[test]
fn crushing_mill_pulverizes_ores_to_dust_and_foundry_alloys_bronze_steel_electrum() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // 1. Standalone Crushing Mill pulverizing ore -> 2x dust
    let crusher_pos = BlockPos { x: 2, y: 20, z: 2 };
    assert!(sim
        .set_block(
            crusher_pos.x,
            crusher_pos.y,
            crusher_pos.z,
            BLOCK_CRUSHING_MILL
        )
        .is_some());
    assert!(sim
        .set_block(
            crusher_pos.x,
            crusher_pos.y,
            crusher_pos.z - 1,
            BLOCK_STEAM_BOILER
        )
        .is_some());
    assert!(sim.kinetic_machines[0].try_insert_input("aetherwork:copper_ore", 1));
    for _ in 0..80 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.kinetic_machines[0]
            .output_item
            .as_ref()
            .map(|(id, c)| (id.as_str(), *c)),
        Some(("aetherwork:copper_dust", 2))
    );
    sim.kinetic_machines[0].output_item = None;

    // Crushing Mill pulverizes ingot -> 1x dust and coal -> 2x coal_dust
    assert!(sim.kinetic_machines[0].try_insert_input("aetherwork:iron_ingot", 1));
    for _ in 0..80 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.kinetic_machines[0]
            .output_item
            .as_ref()
            .map(|(id, c)| (id.as_str(), *c)),
        Some(("aetherwork:iron_dust", 1))
    );
    sim.kinetic_machines[0].output_item = None;

    assert!(sim.kinetic_machines[0].try_insert_input("aetherwork:aether_coal", 1));
    for _ in 0..80 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.kinetic_machines[0]
            .output_item
            .as_ref()
            .map(|(id, c)| (id.as_str(), *c)),
        Some(("aetherwork:coal_dust", 2))
    );
    sim.kinetic_machines[0].output_item = None;

    // Crushing Mill salvages Precursor blocks into aggregate and metal dusts
    for (input, expected_out) in [
        ("aetherwork:ferrocrete", "aetherwork:river_gravel"),
        ("aetherwork:precursor_alloy", "aetherwork:iron_dust"),
        ("aetherwork:surge_conduit", "aetherwork:copper_dust"),
    ] {
        assert!(sim.kinetic_machines[0].try_insert_input(input, 1));
        for _ in 0..80 {
            sim.step_single_tick();
        }
        assert_eq!(
            sim.kinetic_machines[0]
                .output_item
                .as_ref()
                .map(|(id, c)| (id.as_str(), *c)),
            Some((expected_out, 2))
        );
        sim.kinetic_machines[0].output_item = None;
    }

    // 2. Crucible Foundry alloys Bronze (Cu+Sn), Steel (Fe+C), Electrum (Au+Ag)
    let mut f = foundry::CrucibleFoundry::new(
        "f_alloy",
        BlockPos { x: 8, y: 20, z: 8 },
        BlockPos { x: 8, y: 20, z: 8 },
        BlockPos { x: 9, y: 21, z: 9 },
        8,
    );
    f.fuel_secs = 60.0;
    f.current_temp_c = 700.0;
    f.add_molten(foundry::MoltenMetal::Copper, 432.0);
    f.add_molten(foundry::MoltenMetal::Tin, 144.0);
    f.add_molten(foundry::MoltenMetal::Iron, 144.0);
    f.add_molten(foundry::MoltenMetal::Carbon, 144.0);
    f.add_molten(foundry::MoltenMetal::Gold, 144.0);
    f.add_molten(foundry::MoltenMetal::Silver, 144.0);
    for _ in 0..10 {
        f.step_tick(0.05);
    }
    assert!(
        f.molten_amount(foundry::MoltenMetal::Bronze) >= 287.0,
        "expected Bronze alloy"
    );
    assert!(
        f.molten_amount(foundry::MoltenMetal::Steel) >= 287.0,
        "expected Steel alloy"
    );
    assert!(
        f.molten_amount(foundry::MoltenMetal::Electrum) >= 287.0,
        "expected Electrum alloy"
    );
}

#[test]
fn food_oven_cooks_and_burns_by_temp_and_belt_speed() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Place a Z-belt from (4,19,4) to (4,19,8) powered by a Steam Boiler, and place FoodOven at (4,20,4).
    let belt_start = BlockPos { x: 4, y: 19, z: 4 };
    let belt_end = BlockPos { x: 4, y: 19, z: 8 };
    assert!(sim
        .set_block(
            belt_start.x,
            belt_start.y,
            belt_start.z,
            BLOCK_MECHANICAL_BELT
        )
        .is_some());
    assert!(sim
        .set_block(belt_end.x, belt_end.y, belt_end.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(belt_start.x - 1, belt_start.y, belt_start.z, BLOCK_GEARBOX)
        .is_some());
    assert!(sim
        .set_block(
            belt_start.x - 1,
            belt_start.y,
            belt_start.z - 1,
            BLOCK_STEAM_BOILER
        )
        .is_some());

    let anchor = BlockPos { x: 4, y: 20, z: 4 };
    assert!(sim
        .set_block(anchor.x, anchor.y, anchor.z, BLOCK_FOOD_OVEN)
        .is_some());
    assert_eq!(sim.food_ovens.len(), 1);
    assert_eq!(sim.food_ovens[0].axis, KineticAxis::Z);
    for fp in sim.food_ovens[0].footprint_blocks() {
        assert_eq!(sim.get_block(fp.x, fp.y, fp.z), BLOCK_FOOD_OVEN);
    }

    // Also connect a Gearbox + Steam Boiler to the top X-axis drive_pos directly.
    let drive = sim.food_ovens[0].drive_pos();
    assert_eq!(drive, BlockPos { x: 4, y: 21, z: 5 });
    assert!(sim
        .set_block(drive.x - 1, drive.y, drive.z, BLOCK_GEARBOX)
        .is_some());
    assert!(sim
        .set_block(drive.x - 1, drive.y, drive.z - 1, BLOCK_STEAM_BOILER)
        .is_some());
    sim.food_ovens[0].fuel_remaining_sec = 120.0;

    // Preheat to 200C and cook dough -> bread at 1.0x speed.
    sim.food_ovens[0].set_target_temp(200.0);
    sim.food_ovens[0].current_temp_c = 200.0;
    sim.food_ovens[0].set_belt_speed(1.0);
    assert!(sim.food_ovens[0].try_insert_item("aetherwork:dough", 1));
    for _ in 0..100 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0]
            .items
            .iter()
            .any(|it| it.item_id == "aetherwork:bread"),
        "dough at 200C / 1.0x should bake into bread onto belt (items={:?})",
        sim.mechanical_belts[0].items
    );
    sim.mechanical_belts[0].items.clear();

    // At 290C and slow belt (0.5x), dough burns into charred_food.
    sim.food_ovens[0].set_target_temp(290.0);
    sim.food_ovens[0].current_temp_c = 290.0;
    sim.food_ovens[0].set_belt_speed(0.5);
    assert!(sim.food_ovens[0].try_insert_item("aetherwork:dough", 1));
    for _ in 0..200 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0]
            .items
            .iter()
            .any(|it| it.item_id == "aetherwork:charred_food"),
        "overheated dough should burn into charred_food onto belt (items={:?})",
        sim.mechanical_belts[0].items
    );
    sim.mechanical_belts[0].items.clear();

    // Raw berry tart needs ~5.5s at 185C: fast 2.0x belt exits raw, slow 0.5x belt cooks it!
    sim.food_ovens[0].set_target_temp(185.0);
    sim.food_ovens[0].current_temp_c = 185.0;
    sim.food_ovens[0].set_belt_speed(2.0);
    assert!(sim.food_ovens[0].try_insert_item("aetherwork:raw_berry_tart", 1));
    for _ in 0..60 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0]
            .items
            .iter()
            .any(|it| it.item_id == "aetherwork:raw_berry_tart"),
        "tart on 2.0x fast belt should exit raw onto belt (items={:?})",
        sim.mechanical_belts[0].items
    );
    sim.mechanical_belts[0].items.clear();

    sim.food_ovens[0].set_belt_speed(0.5);
    assert!(sim.food_ovens[0].try_insert_item("aetherwork:raw_berry_tart", 1));
    for _ in 0..200 {
        sim.step_single_tick();
    }
    assert!(
        sim.mechanical_belts[0]
            .items
            .iter()
            .any(|it| it.item_id == "aetherwork:frost_berry_tart"),
        "tart on 0.5x slow belt at 185C should bake into frost_berry_tart onto belt (items={:?})",
        sim.mechanical_belts[0].items
    );

    // Breaking any block of the 3x1x2 footprint clears all 6 blocks.
    let top_end = BlockPos {
        x: anchor.x,
        y: anchor.y + 1,
        z: anchor.z + 2,
    };
    sim.set_block(top_end.x, top_end.y, top_end.z, BLOCK_AIR);
    assert!(sim.food_ovens.is_empty());
    assert_eq!(sim.get_block(anchor.x, anchor.y, anchor.z), BLOCK_AIR);

    // Placing FoodOven on top of a Z-traveling belt snaps parallel to Z (not perpendicular X).
    let zb_start = BlockPos { x: 10, y: 20, z: 2 };
    let zb_end = BlockPos { x: 10, y: 20, z: 8 };
    assert!(sim
        .set_block(zb_start.x, zb_start.y, zb_start.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    assert!(sim
        .set_block(zb_end.x, zb_end.y, zb_end.z, BLOCK_MECHANICAL_BELT)
        .is_some());
    let on_belt = BlockPos { x: 10, y: 21, z: 3 };
    assert!(sim
        .set_block(on_belt.x, on_belt.y, on_belt.z, BLOCK_FOOD_OVEN)
        .is_some());
    assert_eq!(sim.food_ovens.len(), 1);
    assert_eq!(sim.food_ovens[0].axis, KineticAxis::Z);
}

#[test]
fn basic_steam_boiler_requires_water_and_accepts_piped_water() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    let bpos = BlockPos { x: 4, y: 20, z: 4 };
    assert!(sim
        .set_block(bpos.x, bpos.y, bpos.z, BLOCK_STEAM_BOILER)
        .is_some());
    sim.boilers[0].water_mb = 4.0;

    for _ in 0..5 {
        sim.step_single_tick();
    }
    assert!(
        sim.boilers[0].water_mb < 2.0,
        "boiler should drain water without auto-refill"
    );
    assert_eq!(
        sim.kinetic_graph
            .get_node(bpos)
            .map(|n| n.rpm)
            .unwrap_or(0.0),
        0.0,
        "dry boiler should stop producing RPM"
    );

    // Put BLOCK_WATER at (4, 19, 7) directly below pump_pos (4, 20, 7) in a slate basin,
    // and power pump_pos along Z from a SteamBoiler at (4, 20, 8).
    let water_pos = BlockPos { x: 4, y: 19, z: 7 };
    for dx in -1..=1 {
        for dz in -1..=1 {
            sim.set_block(
                water_pos.x + dx,
                water_pos.y - 1,
                water_pos.z + dz,
                BLOCK_STORM_SLATE,
            );
            if dx != 0 || dz != 0 {
                sim.set_block(
                    water_pos.x + dx,
                    water_pos.y,
                    water_pos.z + dz,
                    BLOCK_STORM_SLATE,
                );
            }
        }
    }
    let pump_pos = BlockPos { x: 4, y: 20, z: 7 };
    let pipe_a = BlockPos { x: 4, y: 20, z: 6 };
    let pipe_b = BlockPos { x: 4, y: 20, z: 5 };
    assert!(sim
        .set_block(water_pos.x, water_pos.y, water_pos.z, BLOCK_WATER)
        .is_some());
    assert!(sim
        .set_block(pump_pos.x, pump_pos.y, pump_pos.z, BLOCK_MECHANICAL_PUMP)
        .is_some());
    assert!(sim
        .set_block(pipe_a.x, pipe_a.y, pipe_a.z, BLOCK_PIPE_COPPER)
        .is_some());
    assert!(sim
        .set_block(pipe_b.x, pipe_b.y, pipe_b.z, BLOCK_PIPE_COPPER)
        .is_some());
    assert!(sim.set_block(4, 20, 8, BLOCK_STEAM_BOILER).is_some());

    for _ in 0..20 {
        sim.step_single_tick();
    }
    assert!(
            sim.boilers[0].water_mb > 10.0,
            "piped water should refill SteamBoiler (water_mb={}, pump_rpm={:?}, water_blk={}, p0={:?}, p1={:?})",
            sim.boilers[0].water_mb,
            sim.kinetic_graph.get_node(pump_pos).map(|n| n.rpm),
            sim.get_block(water_pos.x, water_pos.y, water_pos.z),
            sim.fluid_pipes[0].amount_mb,
            sim.fluid_pipes[1].amount_mb,
        );
}

#[test]
fn multiblock_boiler_scales_requires_exhaust_and_drives_turbine() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Build 2x2x2 multiblock boiler at (4..=5, 20..=21, 4..=5).
    for x in 4..=5 {
        for y in 20..=21 {
            for z in 4..=5 {
                let blk = if x == 4 && y == 20 && z == 4 {
                    BLOCK_MULTIBLOCK_BOILER
                } else {
                    BLOCK_BOILER_CASING
                };
                assert!(sim.set_block(x, y, z, blk).is_some());
            }
        }
    }
    assert_eq!(sim.multiblock_boilers.len(), 1);
    assert_eq!(sim.multiblock_boilers[0].volume_blocks, 8);
    let temp_8 = sim.multiblock_boilers[0].max_temp_c();

    // Expand to 3x2x2 (x=4..=6) -> volume 12, higher max temp & capacity.
    for y in 20..=21 {
        for z in 4..=5 {
            assert!(sim.set_block(6, y, z, BLOCK_BOILER_CASING).is_some());
        }
    }
    assert_eq!(sim.multiblock_boilers[0].volume_blocks, 12);
    assert!(sim.multiblock_boilers[0].max_temp_c() > temp_8);

    // Without water, boiler must NOT consume fuel or heat up.
    sim.multiblock_boilers[0].water_mb = 0.0;
    sim.multiblock_boilers[0].solid_fuel_secs = 60.0;
    sim.step_single_tick();
    assert_eq!(sim.multiblock_boilers[0].solid_fuel_secs, 60.0);
    assert!(sim.multiblock_boilers[0].current_temp_c <= 20.1);

    // Without exhaust, boiler stalls when burning fuel.
    sim.multiblock_boilers[0].water_mb = 2_000.0;
    sim.step_single_tick();
    assert!(sim.multiblock_boilers[0].stalled_by_exhaust);

    // Attach CO2 exhaust pipe + CO2 Filter at upper -X exhaust port (3, 21, 4)
    // and Steam pipe -> Steam Turbine at upper +X steam port (7, 21, 4).
    assert!(sim.set_block(3, 21, 4, BLOCK_PIPE_IRON).is_some());
    assert!(sim.set_block(2, 21, 4, BLOCK_CO2_FILTER).is_some());
    assert!(sim.set_block(7, 21, 4, BLOCK_PIPE_IRON).is_some());
    assert!(sim.set_block(8, 21, 4, BLOCK_STEAM_TURBINE).is_some());

    for _ in 0..160 {
        sim.step_single_tick();
    }
    assert!(!sim.multiblock_boilers[0].stalled_by_exhaust);
    assert!(sim.exhaust_units[0].total_scrubbed_mb > 0.0);
    let turbine_rpm = sim
        .kinetic_graph
        .get_node(BlockPos { x: 8, y: 21, z: 4 })
        .map(|n| n.rpm)
        .unwrap_or(0.0);
    assert!(
        turbine_rpm > 10.0,
        "SteamTurbine should spin when fed piped steam (rpm={turbine_rpm})"
    );
}

#[test]
fn single_exhaust_pipe_prevents_boiler_stall_and_non_port_connections_are_rejected() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // 2x2x2 multiblock boiler at (4..=5, 20..=21, 4..=5).
    for x in 4..=5 {
        for y in 20..=21 {
            for z in 4..=5 {
                let blk = if x == 4 && y == 20 && z == 4 {
                    BLOCK_MULTIBLOCK_BOILER
                } else {
                    BLOCK_BOILER_CASING
                };
                assert!(sim.set_block(x, y, z, blk).is_some());
            }
        }
    }
    sim.multiblock_boilers[0].water_mb = 2_000.0;
    sim.multiblock_boilers[0].solid_fuel_secs = 60.0;

    // A pipe on a non-port face (e.g., lower +X at (6, 20, 4)) must NOT connect or count as exhaust.
    assert!(sim.set_block(6, 20, 4, BLOCK_PIPE_IRON).is_some());
    assert!(!sim.pipe_connects_to_neighbor(
        BlockPos { x: 6, y: 20, z: 4 },
        BlockPos { x: 5, y: 20, z: 4 },
    ));
    sim.step_single_tick();
    assert!(!sim.multiblock_boilers[0].exhaust_connected);
    assert!(sim.multiblock_boilers[0].stalled_by_exhaust);

    // Remove non-port pipe and attach a single open-ended exhaust pipe to the upper -X exhaust port (3, 21, 4).
    sim.set_block(6, 20, 4, BLOCK_AIR);
    assert!(sim.set_block(3, 21, 4, BLOCK_PIPE_IRON).is_some());
    assert!(sim.pipe_connects_to_neighbor(
        BlockPos { x: 3, y: 21, z: 4 },
        BlockPos { x: 4, y: 21, z: 4 },
    ));
    for _ in 0..40 {
        sim.step_single_tick();
    }
    assert!(sim.multiblock_boilers[0].exhaust_connected);
    assert!(
        !sim.multiblock_boilers[0].stalled_by_exhaust,
        "single pipe at exhaust port should vent CO2 and not stall"
    );

    // SteamTurbine (default KineticAxis::Z) accepts steam on +-X, not +-Z or +Y.
    assert!(sim.set_block(10, 20, 10, BLOCK_STEAM_TURBINE).is_some());
    assert!(sim.pipe_connects_to_neighbor(
        BlockPos { x: 9, y: 20, z: 10 },
        BlockPos {
            x: 10,
            y: 20,
            z: 10
        },
    ));
    assert!(!sim.pipe_connects_to_neighbor(
        BlockPos { x: 10, y: 20, z: 9 },
        BlockPos {
            x: 10,
            y: 20,
            z: 10
        },
    ));
    assert!(!sim.pipe_connects_to_neighbor(
        BlockPos {
            x: 10,
            y: 21,
            z: 10
        },
        BlockPos {
            x: 10,
            y: 20,
            z: 10
        },
    ));
}

#[test]
fn pipe_valve_flow_meter_and_regulator_control_flow_and_pressure() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // 1. Shutoff Valve blocks flow when closed and only connects inline along its axis.
    let p_in = BlockPos { x: 2, y: 20, z: 4 };
    let valve = BlockPos { x: 3, y: 20, z: 4 };
    let p_out = BlockPos { x: 4, y: 20, z: 4 };
    let p_side = BlockPos { x: 3, y: 20, z: 5 };
    assert!(sim
        .set_block(p_in.x, p_in.y, p_in.z, BLOCK_PIPE_BRASS)
        .is_some());
    assert!(sim
        .set_block(valve.x, valve.y, valve.z, BLOCK_PIPE_VALVE)
        .is_some());
    assert!(sim
        .set_block(p_out.x, p_out.y, p_out.z, BLOCK_PIPE_BRASS)
        .is_some());
    assert!(sim
        .set_block(p_side.x, p_side.y, p_side.z, BLOCK_PIPE_BRASS)
        .is_some());
    sim.set_pipe_fitting_dir(valve, [1, 0, 0]);
    assert!(sim.pipe_connects_to_neighbor(valve, p_in));
    assert!(sim.pipe_connects_to_neighbor(valve, p_out));
    assert!(!sim.pipe_connects_to_neighbor(valve, p_side));

    // Close valve -> no fluid reaches p_out.
    let msg = sim.interact_with_pipe_fitting(valve).expect("valve toggle");
    assert!(msg.contains("CLOSED"), "got: {msg}");
    sim.fluid_pipes
        .iter_mut()
        .find(|p| p.pos == p_in)
        .unwrap()
        .try_insert(FluidKind::Water, 200.0, 60.0);
    for _ in 0..8 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.fluid_pipes
            .iter()
            .find(|p| p.pos == p_out)
            .unwrap()
            .amount_mb,
        0.0,
        "closed valve must block water flow"
    );
    // Open valve -> water flows downstream.
    let msg = sim.interact_with_pipe_fitting(valve).expect("valve reopen");
    assert!(msg.contains("OPEN"), "got: {msg}");
    for _ in 0..10 {
        sim.step_single_tick();
    }
    assert!(
        sim.fluid_pipes
            .iter()
            .find(|p| p.pos == p_out)
            .unwrap()
            .amount_mb
            > 10.0,
        "open valve must allow water flow"
    );

    // 2. Flow Check Valve is strictly one-way and meters live flow rate.
    let fm_in = BlockPos { x: 2, y: 20, z: 8 };
    let fm = BlockPos { x: 3, y: 20, z: 8 };
    let fm_out = BlockPos { x: 4, y: 20, z: 8 };
    assert!(sim
        .set_block(fm_in.x, fm_in.y, fm_in.z, BLOCK_PIPE_BRASS)
        .is_some());
    assert!(sim
        .set_block(fm.x, fm.y, fm.z, BLOCK_PIPE_FLOW_METER)
        .is_some());
    assert!(sim
        .set_block(fm_out.x, fm_out.y, fm_out.z, BLOCK_PIPE_BRASS)
        .is_some());
    sim.set_pipe_fitting_dir(fm, [1, 0, 0]);
    // Inject on outlet side -> must NOT flow backwards into fm_in.
    sim.fluid_pipes
        .iter_mut()
        .find(|p| p.pos == fm_out)
        .unwrap()
        .try_insert(FluidKind::Water, 150.0, 60.0);
    for _ in 0..6 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.fluid_pipes
            .iter()
            .find(|p| p.pos == fm_in)
            .unwrap()
            .amount_mb,
        0.0,
        "flow check valve must prevent backflow"
    );
    // Inject on inlet side -> flows forward and records live flow_mb_per_tick.
    sim.fluid_pipes
        .iter_mut()
        .find(|p| p.pos == fm_in)
        .unwrap()
        .try_insert(FluidKind::Water, 200.0, 60.0);
    sim.step_single_tick();
    sim.step_single_tick();
    let fm_node = sim.fluid_pipes.iter().find(|p| p.pos == fm).unwrap();
    assert!(
        fm_node.flow_mb_per_tick > 0.0,
        "flow meter should record live throughput"
    );
    let waila = sim.describe_target_block(fm.x, fm.y, fm.z).expect("waila");
    assert!(
        waila.detail.contains("FLOW"),
        "expected FLOW in WAILA: {}",
        waila.detail
    );

    // 3. Pressure Regulator caps 260 PSI upstream steam to 60 PSI so downstream Copper pipe survives.
    let r_in = BlockPos { x: 2, y: 20, z: 12 };
    let reg = BlockPos { x: 3, y: 20, z: 12 };
    let r_out = BlockPos { x: 4, y: 20, z: 12 };
    assert!(sim
        .set_block(r_in.x, r_in.y, r_in.z, BLOCK_PIPE_BRASS)
        .is_some());
    assert!(sim
        .set_block(reg.x, reg.y, reg.z, BLOCK_PIPE_REGULATOR)
        .is_some());
    assert!(sim
        .set_block(r_out.x, r_out.y, r_out.z, BLOCK_PIPE_COPPER)
        .is_some());
    sim.set_pipe_fitting_dir(reg, [1, 0, 0]);
    // Set regulator target to 60 PSI (cycles from 120 -> 140 -> ... -> 400 -> 60).
    let mut last_psi = 0.0;
    for _ in 0..8 {
        let _ = sim.interact_with_pipe_fitting(reg);
        last_psi = sim
            .fluid_pipes
            .iter()
            .find(|p| p.pos == reg)
            .unwrap()
            .target_psi;
        if (last_psi - 60.0).abs() < 0.5 {
            break;
        }
    }
    assert!(
        (last_psi - 60.0).abs() < 0.5,
        "expected 60 PSI, got {last_psi}"
    );

    sim.fluid_pipes
        .iter_mut()
        .find(|p| p.pos == r_in)
        .unwrap()
        .try_insert(FluidKind::Steam, 200.0, 260.0);
    for _ in 0..6 {
        sim.step_single_tick();
    }
    let copper = sim
        .fluid_pipes
        .iter()
        .find(|p| p.pos == r_out)
        .expect("copper pipe behind regulator must not rupture");
    assert!(
        copper.amount_mb > 0.0,
        "regulated steam should reach downstream copper pipe"
    );
    assert!(
        copper.pressure_psi <= 60.5,
        "downstream pressure must be capped at 60 PSI, got {}",
        copper.pressure_psi
    );

    // 4. Flow Governor caps per-tick throughput to target_flow_mb_per_tick (10 mB/t) and rejects backflow.
    let g_in = BlockPos { x: 2, y: 20, z: 16 };
    let gov = BlockPos { x: 3, y: 20, z: 16 };
    let g_out = BlockPos { x: 4, y: 20, z: 16 };
    assert!(sim
        .set_block(g_in.x, g_in.y, g_in.z, BLOCK_PIPE_BRASS)
        .is_some());
    assert!(sim
        .set_block(gov.x, gov.y, gov.z, BLOCK_PIPE_GOVERNOR)
        .is_some());
    assert!(sim
        .set_block(g_out.x, g_out.y, g_out.z, BLOCK_PIPE_BRASS)
        .is_some());
    sim.set_pipe_fitting_dir(gov, [1, 0, 0]);
    let mut last_cap = 0.0;
    for _ in 0..8 {
        let _ = sim.interact_with_pipe_fitting(gov);
        last_cap = sim
            .fluid_pipes
            .iter()
            .find(|p| p.pos == gov)
            .unwrap()
            .target_flow_mb_per_tick;
        if (last_cap - 10.0).abs() < 0.5 {
            break;
        }
    }
    assert!(
        (last_cap - 10.0).abs() < 0.5,
        "expected 10 mB/t cap, got {last_cap}"
    );

    sim.fluid_pipes
        .iter_mut()
        .find(|p| p.pos == g_in)
        .unwrap()
        .try_insert(FluidKind::Water, 200.0, 60.0);
    sim.step_single_tick();
    let gov_node = sim.fluid_pipes.iter().find(|p| p.pos == gov).unwrap();
    assert!(
        gov_node.amount_mb <= 10.5
            && gov_node.flow_mb_per_tick <= 10.5
            && gov_node.flow_mb_per_tick > 0.0,
        "governor must throttle throughput to <= 10 mB/t (amt={}, flow={})",
        gov_node.amount_mb,
        gov_node.flow_mb_per_tick
    );
    let gov_waila = sim
        .describe_target_block(gov.x, gov.y, gov.z)
        .expect("gov waila");
    assert!(
        gov_waila.detail.contains("CAP 10mB/t"),
        "expected CAP 10mB/t in WAILA: {}",
        gov_waila.detail
    );
}

#[test]
fn pressure_tank_feeds_adjacent_and_piped_steam_turbine() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Direct tank -> turbine (no pipe in between).
    assert!(sim.set_block(4, 20, 4, BLOCK_PRESSURE_TANK).is_some());
    assert!(sim.set_block(5, 20, 4, BLOCK_STEAM_TURBINE).is_some());
    sim.pressure_tanks[0].steam_mb = 500.0;
    sim.pressure_tanks[0].pressure_psi = 180.0;
    for _ in 0..10 {
        sim.step_single_tick();
    }
    let direct_rpm = sim
        .kinetic_graph
        .get_node(BlockPos { x: 5, y: 20, z: 4 })
        .map(|n| n.rpm)
        .unwrap_or(0.0);
    assert!(
        direct_rpm > 10.0,
        "SteamTurbine adjacent to PressureTank should spin (rpm={direct_rpm})"
    );

    // Input Pipe -> Tank -> Output Pipe -> Turbine.
    assert!(sim.set_block(8, 20, 4, BLOCK_PIPE_IRON).is_some());
    assert!(sim.set_block(9, 20, 4, BLOCK_PRESSURE_TANK).is_some());
    assert!(sim.set_block(10, 20, 4, BLOCK_PIPE_IRON).is_some());
    assert!(sim.set_block(11, 20, 4, BLOCK_STEAM_TURBINE).is_some());
    sim.pressure_tanks[1].steam_mb = 800.0;
    sim.pressure_tanks[1].pressure_psi = 180.0;
    for _ in 0..10 {
        sim.step_single_tick();
    }
    let piped_rpm = sim
        .kinetic_graph
        .get_node(BlockPos { x: 11, y: 20, z: 4 })
        .map(|n| n.rpm)
        .unwrap_or(0.0);
    assert!(
        piped_rpm > 10.0,
        "SteamTurbine piped from PressureTank should spin (rpm={piped_rpm})"
    );

    // Bent Copper pipe run: PressureTank -> elbow pipe -> straight pipe -> T1 Turbine.
    assert!(sim.set_block(4, 20, 12, BLOCK_PRESSURE_TANK).is_some());
    assert!(sim.set_block(5, 20, 12, BLOCK_PIPE_COPPER).is_some());
    assert!(sim.set_block(5, 20, 13, BLOCK_PIPE_COPPER).is_some());
    assert!(sim.set_block(6, 20, 13, BLOCK_STEAM_TURBINE).is_some());
    if let Some(pt) = sim
        .pressure_tanks
        .iter_mut()
        .find(|t| t.pos == BlockPos { x: 4, y: 20, z: 12 })
    {
        pt.steam_mb = 500.0;
        pt.pressure_psi = 120.0;
    }
    for _ in 0..10 {
        sim.step_single_tick();
    }
    let bent_turb = sim
        .steam_turbines
        .iter()
        .find(|t| t.pos == BlockPos { x: 6, y: 20, z: 13 })
        .unwrap();
    let bent_p0 = sim
        .fluid_pipes
        .iter()
        .find(|p| p.pos == BlockPos { x: 5, y: 20, z: 12 })
        .unwrap();
    let bent_p1 = sim
        .fluid_pipes
        .iter()
        .find(|p| p.pos == BlockPos { x: 5, y: 20, z: 13 })
        .unwrap();
    let bent_pt = sim
        .pressure_tanks
        .iter()
        .find(|t| t.pos == BlockPos { x: 4, y: 20, z: 12 })
        .unwrap();
    let bent_rpm = sim
        .kinetic_graph
        .get_node(BlockPos { x: 6, y: 20, z: 13 })
        .map(|n| n.rpm)
        .unwrap_or(0.0);
    assert!(
            bent_rpm > 10.0,
            "Steam should flow around a Copper pipe bend from PressureTank into T1 Turbine (rpm={bent_rpm}, pt_stm={}, p0={}, p1={}, turb_stm={}, turb_psi={})",
            bent_pt.steam_mb,
            bent_p0.amount_mb,
            bent_p1.amount_mb,
            bent_turb.steam_mb,
            bent_turb.current_pressure_psi
        );
}

#[test]
fn steam_turbine_t1_is_capped_and_t2_delivers_higher_output() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    let t1_pos = BlockPos { x: 4, y: 20, z: 4 };
    let t2_pos = BlockPos { x: 8, y: 20, z: 4 };
    assert!(sim
        .set_block(t1_pos.x, t1_pos.y, t1_pos.z, BLOCK_STEAM_TURBINE)
        .is_some());
    assert!(sim
        .set_block(t2_pos.x, t2_pos.y, t2_pos.z, BLOCK_STEAM_TURBINE_T2)
        .is_some());
    assert_eq!(sim.steam_turbines[0].tier, 1);
    assert_eq!(sim.steam_turbines[1].tier, 2);
    // T2 occupies a 2x2x2 cube (8 blocks) starting at (8, 20, 4).
    let t2_fp = sim.steam_turbines[1].footprint_blocks();
    assert_eq!(t2_fp.len(), 8);
    for fp in &t2_fp {
        assert_eq!(sim.get_block(fp.x, fp.y, fp.z), BLOCK_STEAM_TURBINE_T2);
    }
    let t2_sec = sim.steam_turbines[1].secondary_pos();
    assert_eq!(t2_sec, BlockPos { x: 9, y: 21, z: 5 });
    let side_intake = BlockPos {
        x: t2_sec.x + 1,
        y: t2_sec.y,
        z: t2_sec.z,
    };
    assert!(sim.steam_turbines[1].is_steam_intake_neighbor(side_intake));
    assert!(sim
        .set_block(
            side_intake.x,
            side_intake.y,
            side_intake.z,
            BLOCK_PIPE_BRASS
        )
        .is_some());
    assert!(
        sim.pipe_connects_to_neighbor(side_intake, t2_sec),
        "brass pipe must connect visually & logically to T2 side intake port"
    );
    let top_face = BlockPos {
        x: t2_sec.x,
        y: t2_sec.y + 1,
        z: t2_sec.z,
    };
    assert!(
        !sim.pipe_connects_to_neighbor(top_face, t2_sec),
        "brass pipe must not connect to T2 top exhaust face"
    );

    // Feed identical high-pressure steam (300 PSI) to both.
    sim.steam_turbines[0].steam_mb = 500.0;
    sim.steam_turbines[0].current_pressure_psi = 300.0;
    sim.steam_turbines[1].steam_mb = 500.0;
    sim.steam_turbines[1].current_pressure_psi = 300.0;
    sim.step_single_tick();

    let (t1_rpm, t1_ku) = match sim.kinetic_graph.get_node(t1_pos).unwrap().kind {
        KineticComponentKind::Source {
            base_rpm,
            ku_capacity,
            ..
        } => (base_rpm, ku_capacity),
        _ => panic!("expected T1 source"),
    };
    let (t2_rpm, t2_ku) = match sim.kinetic_graph.get_node(t2_pos).unwrap().kind {
        KineticComponentKind::Source {
            base_rpm,
            ku_capacity,
            ..
        } => (base_rpm, ku_capacity),
        _ => panic!("expected T2 source"),
    };
    assert!(
        t1_ku <= 512.0 * 1.5 + 1.0,
        "T1 KU must stay capped at 1.5x (got {t1_ku})"
    );
    assert!(
        t2_ku > t1_ku * 3.0,
        "T2 KU ({t2_ku}) should substantially exceed T1 KU ({t1_ku})"
    );
    assert!(
        t2_rpm > t1_rpm * 1.5,
        "T2 RPM ({t2_rpm}) should exceed T1 RPM ({t1_rpm})"
    );

    let w1 = sim
        .describe_target_block(t1_pos.x, t1_pos.y, t1_pos.z)
        .unwrap();
    let w2 = sim
        .describe_target_block(t2_pos.x, t2_pos.y, t2_pos.z)
        .unwrap();
    let w2_sec = sim
        .describe_target_block(t2_sec.x, t2_sec.y, t2_sec.z)
        .unwrap();
    assert!(
        w1.detail.contains("T1"),
        "expected T1 in WAILA: {}",
        w1.detail
    );
    assert!(
        w2.detail.contains("T2"),
        "expected T2 in WAILA: {}",
        w2.detail
    );
    assert!(
        w2_sec.detail.contains("T2"),
        "expected T2 on secondary block WAILA: {}",
        w2_sec.detail
    );

    // Breaking any block of the 2x2x2 T2 turbine clears all 8 blocks.
    sim.set_block(t2_sec.x, t2_sec.y, t2_sec.z, BLOCK_AIR);
    for fp in &t2_fp {
        assert_eq!(sim.get_block(fp.x, fp.y, fp.z), BLOCK_AIR);
    }
    assert_eq!(sim.steam_turbines.len(), 1);
}

#[test]
fn dynamo_t1_runs_on_t1_turbine_and_t2_is_2x2x2_with_higher_cap() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // T1 turbine driving an adjacent T1 dynamo along Z must NOT overload.
    let t1_turb = BlockPos { x: 4, y: 20, z: 4 };
    let t1_dyn = BlockPos { x: 4, y: 20, z: 3 };
    assert!(sim
        .set_block(t1_turb.x, t1_turb.y, t1_turb.z, BLOCK_STEAM_TURBINE)
        .is_some());
    assert!(sim
        .set_block(t1_dyn.x, t1_dyn.y, t1_dyn.z, BLOCK_KINETIC_DYNAMO)
        .is_some());
    sim.steam_turbines[0].steam_mb = 500.0;
    sim.steam_turbines[0].current_pressure_psi = 180.0;
    sim.step_single_tick();
    let dyn_rpm = sim
        .kinetic_graph
        .get_node(t1_dyn)
        .map(|n| n.rpm)
        .unwrap_or(0.0);
    assert!(
        dyn_rpm > 10.0,
        "T1 dynamo should run on T1 turbine without overloading (rpm={dyn_rpm})"
    );
    assert!(
        sim.dynamos[0].current_watts > 0.0 && sim.dynamos[0].current_watts <= 600.5,
        "T1 dynamo watts should be positive and capped at 600W (got {})",
        sim.dynamos[0].current_watts
    );

    // T2 dynamo occupies 2x2x2 (8 blocks), shows T2 & AXLE hint in WAILA, and clears all 8 on break.
    let t2_dyn = BlockPos { x: 8, y: 20, z: 8 };
    assert!(sim
        .set_block(t2_dyn.x, t2_dyn.y, t2_dyn.z, BLOCK_KINETIC_DYNAMO_T2)
        .is_some());
    let t2_idx = sim.dynamos.iter().position(|d| d.pos == t2_dyn).unwrap();
    assert_eq!(sim.dynamos[t2_idx].tier, 2);
    let fp = sim.dynamos[t2_idx].footprint_blocks();
    assert_eq!(fp.len(), 8);
    for b in &fp {
        assert_eq!(sim.get_block(b.x, b.y, b.z), BLOCK_KINETIC_DYNAMO_T2);
    }
    let sec = BlockPos { x: 9, y: 21, z: 9 };
    let waila = sim
        .describe_target_block(sec.x, sec.y, sec.z)
        .expect("T2 dynamo WAILA");
    assert!(
        waila.detail.contains("T2") && waila.detail.contains("AXLE @"),
        "got: {}",
        waila.detail
    );

    sim.set_block(sec.x, sec.y, sec.z, BLOCK_AIR);
    for b in &fp {
        assert_eq!(sim.get_block(b.x, b.y, b.z), BLOCK_AIR);
    }
    assert_eq!(sim.dynamos.len(), 1);
}

#[test]
fn modular_tool_casting_assembly_wear_repair_and_augment_workflow() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let pid = 1u64;
    sim.ensure_player_profile(pid);
    sim.player_modes.insert(pid, GameMode::Survival);

    // Build Casting Table + install reusable Brass Pickaxe Head pattern
    let table = BlockPos { x: 4, y: 20, z: 4 };
    assert!(sim
        .set_block(table.x, table.y, table.z, BLOCK_CASTING_TABLE)
        .is_some());
    if let Some(inv) = sim.player_inventories.get_mut(&pid) {
        inv.slots = vec![None; INVENTORY_SLOTS];
        inv.selected_slot = 0;
        inv.add_item("aetherwork:pattern_pick_head", 1);
    }
    assert!(sim.interact_with_foundry_block(pid, table).is_ok());
    assert_eq!(sim.casting_stations[0].mold, Some(ToolPartKind::PickHead));
    assert!((sim.casting_stations[0].capacity_mb - 288.0).abs() < 0.1);

    // Pour non-structural Carbon -> rejected; pour 288 mB Steel -> cools to part_pick_head_steel
    assert_eq!(
        sim.casting_stations[0].try_pour(MoltenMetal::Carbon, 288.0),
        0.0
    );
    assert_eq!(
        sim.casting_stations[0].try_pour(MoltenMetal::Steel, 300.0),
        288.0
    );
    for _ in 0..80 {
        sim.casting_stations[0].step_tick(0.05);
    }
    assert_eq!(
        sim.casting_stations[0]
            .output_item
            .as_ref()
            .map(|(id, c)| (id.as_str(), *c)),
        Some(("aetherwork:part_pick_head_steel", 1))
    );
    // Pattern remains installed for reuse
    assert_eq!(sim.casting_stations[0].mold, Some(ToolPartKind::PickHead));
    assert!(sim.interact_with_foundry_block(pid, table).is_ok());

    // Assemble Steel Pickaxe Head + Bronze Handle + Brass Collar on Tinker's Assembly Bench
    let anvil = BlockPos { x: 6, y: 20, z: 4 };
    assert!(sim
        .set_block(anvil.x, anvil.y, anvil.z, BLOCK_FORGE_ANVIL)
        .is_some());
    for part in [
        "aetherwork:part_pick_head_steel",
        "aetherwork:part_handle_bronze",
        "aetherwork:part_collar_brass",
    ] {
        sim.player_inventories.get_mut(&pid).unwrap().slots = vec![None; INVENTORY_SLOTS];
        sim.player_inventories.get_mut(&pid).unwrap().selected_slot = 0;
        sim.player_inventories
            .get_mut(&pid)
            .unwrap()
            .add_item(part, 1);
        assert!(sim.interact_with_foundry_block(pid, anvil).is_ok());
    }
    // Empty-handed RMB assembles the tool
    sim.player_inventories.get_mut(&pid).unwrap().slots = vec![None; INVENTORY_SLOTS];
    let forge_msg = sim
        .interact_with_foundry_block(pid, anvil)
        .expect("forge tool");
    assert!(
        forge_msg.contains("Steel Forged Pickaxe"),
        "got: {forge_msg}"
    );
    let tool_id = sim.player_inventories[&pid].slots[0]
        .as_ref()
        .expect("forged tool in slot 0")
        .item_id
        .clone();
    assert!(
        tool_id.starts_with("aetherwork:forged_pickaxe@steel.bronze.brass.none#"),
        "got: {tool_id}"
    );

    // Early Slate pickaxe shatters at 0 durability
    assert_eq!(
        apply_tool_wear("aetherwork:slate_pickaxe#1", 1),
        ToolWearResult::Shattered
    );

    // Wear forged Steel pickaxe to 0 -> kept as BROKEN and cannot mine tier-3 ore
    let (cur, max_d) = parse_item_durability(&tool_id).unwrap();
    let broken_id = match apply_tool_wear(&tool_id, cur) {
        ToolWearResult::BrokenKept(b) => b,
        other => panic!("expected BrokenKept for steel pickaxe, got {other:?}"),
    };
    assert!(is_item_broken(&broken_id));
    assert_eq!(item_tool_info(&broken_id), None);

    // Repair with 1x steel_ingot and augment with 1x brass_sheet (Clockwork Drive)
    sim.player_inventories.get_mut(&pid).unwrap().slots = vec![None; INVENTORY_SLOTS];
    sim.player_inventories.get_mut(&pid).unwrap().selected_slot = 0;
    sim.player_inventories
        .get_mut(&pid)
        .unwrap()
        .add_item(&broken_id, 1);
    assert!(sim.interact_with_foundry_block(pid, anvil).is_ok());

    sim.player_inventories.get_mut(&pid).unwrap().slots = vec![None; INVENTORY_SLOTS];
    sim.player_inventories
        .get_mut(&pid)
        .unwrap()
        .add_item("aetherwork:steel_ingot", 1);
    let rep_msg = sim.interact_with_foundry_block(pid, anvil).expect("repair");
    assert!(rep_msg.contains("Repaired"), "got: {rep_msg}");
    let after_rep = sim.forge_anvils[0].tool_slot.clone().unwrap();
    let (rep_cur, rep_max) = parse_item_durability(&after_rep).unwrap();
    assert_eq!(rep_max, max_d);
    assert!(rep_cur > max_d / 2);

    sim.player_inventories.get_mut(&pid).unwrap().slots = vec![None; INVENTORY_SLOTS];
    sim.player_inventories
        .get_mut(&pid)
        .unwrap()
        .add_item("aetherwork:brass_sheet", 1);
    let aug_msg = sim
        .interact_with_foundry_block(pid, anvil)
        .expect("augment");
    assert!(aug_msg.contains("Clockwork Drive"), "got: {aug_msg}");
    let final_tool = sim.forge_anvils[0].tool_slot.clone().unwrap();
    let parsed = parse_modular_tool(&final_tool).unwrap();
    assert_eq!(parsed.augment, ToolAugment::ClockworkDrive);
    assert!(parsed.compute_stats().mining_speed > 8.0);
}

#[test]
fn crude_oil_pump_distillation_still_ports_and_byproducts() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Distillation still at (6, 20, 6) facing +Z (0,0,1)
    let still_pos = BlockPos { x: 6, y: 20, z: 6 };
    assert!(sim
        .set_block(
            still_pos.x,
            still_pos.y,
            still_pos.z,
            BLOCK_DISTILLATION_STILL
        )
        .is_some());
    sim.set_pipe_fitting_dir(still_pos, [0, 0, 1]);

    let back = BlockPos { x: 6, y: 20, z: 5 };
    let front = BlockPos { x: 6, y: 20, z: 7 };
    let left = BlockPos { x: 7, y: 20, z: 6 };
    let top = BlockPos { x: 6, y: 21, z: 6 };
    let bottom = BlockPos { x: 6, y: 19, z: 6 };

    for p in [back, front, left, top, bottom] {
        assert!(sim.set_block(p.x, p.y, p.z, BLOCK_PIPE_IRON).is_some());
        assert!(
            sim.pipe_connects_to_neighbor(p, still_pos),
            "expected port at {p:?}"
        );
    }
    // Misaligned diagonal neighbor must NOT connect
    assert!(!sim.pipe_connects_to_neighbor(BlockPos { x: 7, y: 21, z: 6 }, still_pos));

    // Place Crude Oil under a Mechanical Pump feeding into back pipe
    let oil_pos = BlockPos { x: 6, y: 19, z: 4 };
    let pump_pos = BlockPos { x: 6, y: 20, z: 4 };
    assert!(sim
        .set_block(oil_pos.x, oil_pos.y, oil_pos.z, BLOCK_CRUDE_OIL)
        .is_some());
    assert!(sim
        .set_block(pump_pos.x, pump_pos.y, pump_pos.z, BLOCK_MECHANICAL_PUMP)
        .is_some());
    assert!(sim
        .set_block(pump_pos.x, pump_pos.y, pump_pos.z - 1, BLOCK_STEAM_BOILER)
        .is_some());

    // Seed steam on side pipe to heat the Distillation Still and tick
    let left_pi = sim.fluid_pipes.iter().position(|p| p.pos == left).unwrap();
    sim.fluid_pipes[left_pi].try_insert(FluidKind::Steam, 400.0, 160.0);
    for _ in 0..100 {
        sim.step_single_tick();
        let lp = sim.fluid_pipes.iter().position(|p| p.pos == left).unwrap();
        sim.fluid_pipes[lp].try_insert(FluidKind::Steam, 40.0, 160.0);
    }

    let pump = sim
        .mechanical_pumps
        .iter()
        .find(|p| p.pos == pump_pos)
        .unwrap();
    assert_eq!(pump.pumped_fluid, FluidKind::CrudeOil);

    let st = sim
        .distillation_stills
        .iter()
        .find(|s| s.pos == still_pos)
        .unwrap();
    assert!(
        st.bitumen_count >= 1 && st.naphtha_count >= 1,
        "expected bitumen & naphtha byproducts, got btm={} nph={}",
        st.bitumen_count,
        st.naphtha_count
    );

    let front_pipe = sim.fluid_pipes.iter().find(|p| p.pos == front).unwrap();
    assert_eq!(front_pipe.fluid, Some(FluidKind::RefinedFuel));
    assert!(
        front_pipe.amount_mb > 0.0,
        "expected RefinedFuel pushed out front port"
    );

    // Verify RefinedFuel feeds a 2x2x2 MultiblockBoiler at its exact fuel port (2x efficiency)
    for dx in 0..=1 {
        for dy in 0..=1 {
            for dz in 0..=1 {
                let bx = 10 + dx;
                let by = 20 + dy;
                let bz = 10 + dz;
                sim.set_block(
                    bx,
                    by,
                    bz,
                    if dx == 0 && dy == 0 && dz == 0 {
                        BLOCK_MULTIBLOCK_BOILER
                    } else {
                        BLOCK_BOILER_CASING
                    },
                );
            }
        }
    }
    let fuel_pipe_pos = BlockPos { x: 9, y: 20, z: 11 };
    assert!(sim
        .set_block(
            fuel_pipe_pos.x,
            fuel_pipe_pos.y,
            fuel_pipe_pos.z,
            BLOCK_PIPE_IRON
        )
        .is_some());
    assert!(sim.pipe_connects_to_neighbor(
        fuel_pipe_pos,
        BlockPos {
            x: 10,
            y: 20,
            z: 11
        }
    ));
    let fp_idx = sim
        .fluid_pipes
        .iter()
        .position(|p| p.pos == fuel_pipe_pos)
        .unwrap();
    sim.fluid_pipes[fp_idx].fluid = Some(FluidKind::RefinedFuel);
    sim.fluid_pipes[fp_idx].amount_mb = 100.0;
    sim.step_fluid_pipe_network(0.05);
    assert!(
        sim.multiblock_boilers[0].liquid_fuel_mb >= 100.0,
        "expected RefinedFuel to feed MultiblockBoiler at 2x efficiency (got {})",
        sim.multiblock_boilers[0].liquid_fuel_mb
    );
}

#[test]
fn underground_waterways_and_lava_systems_generate_deterministically() {
    let mut water_cells = 0usize;
    let mut river_sub_cells = 0usize;
    let mut lava_cells = 0usize;
    let mut floating_fluids = 0usize;
    let mut uncooled_contacts = 0usize;
    for cz in -4..=4 {
        for cx in -4..=4 {
            let chunk = generate_chunk(DEFAULT_WORLD_SEED, cx, cz);
            for (sy, sec) in chunk.iter_sections() {
                let sec_y0 = sy * (SECTION_SIZE_Y as i32);
                let is_uniform = matches!(sec, ChunkSection::Uniform(_));
                match sec {
                    ChunkSection::Uniform(b) => {
                        if sec_y0 <= 96 {
                            if *b == BLOCK_WATER {
                                water_cells += 16 * 16 * 16;
                            }
                            if *b == BLOCK_RIVER_WATER {
                                river_sub_cells += 16 * 16 * 16;
                            }
                            if *b == BLOCK_LAVA {
                                lava_cells += 16 * 16 * 16;
                            }
                        }
                    }
                    ChunkSection::Dense(vec) => {
                        if sec_y0 <= 96 {
                            for &b in vec.iter() {
                                match b {
                                    BLOCK_WATER => water_cells += 1,
                                    BLOCK_RIVER_WATER => river_sub_cells += 1,
                                    BLOCK_LAVA => lava_cells += 1,
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                if !sec.contains_block_by(&|b| is_water_block(b) || is_lava_block(b)) {
                    continue;
                }
                let y0 = (sy as usize) * SECTION_SIZE_Y;
                for ry in 0..SECTION_SIZE_Y {
                    let wy = y0 + ry;
                    if wy <= 1 || wy + 1 >= CHUNK_SIZE_Y {
                        continue;
                    }
                    for lz in 0..CHUNK_SIZE_Z {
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
                            let b = sec.get(lx, ry, lz);
                            let Some(fkind) = fluid_of_block(b) else {
                                continue;
                            };
                            if chunk.get(lx, wy - 1, lz) == BLOCK_AIR {
                                floating_fluids += 1;
                            }
                            if fkind == WorldFluidKind::Lava {
                                let is_reactive = |id: u16| {
                                    is_water_block(id) || id == BLOCK_ICE || is_crude_oil_block(id)
                                };
                                let mut touches_r = is_reactive(chunk.get(lx, wy - 1, lz))
                                    || is_reactive(chunk.get(lx, wy + 1, lz));
                                if !touches_r && lx > 0 {
                                    touches_r = is_reactive(chunk.get(lx - 1, wy, lz));
                                }
                                if !touches_r && lx + 1 < CHUNK_SIZE_X {
                                    touches_r = is_reactive(chunk.get(lx + 1, wy, lz));
                                }
                                if !touches_r && lz > 0 {
                                    touches_r = is_reactive(chunk.get(lx, wy, lz - 1));
                                }
                                if !touches_r && lz + 1 < CHUNK_SIZE_Z {
                                    touches_r = is_reactive(chunk.get(lx, wy, lz + 1));
                                }
                                if touches_r {
                                    uncooled_contacts += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
            water_cells > 0 || river_sub_cells > 0,
            "expected subterranean lakes or waterways across 9x9 chunks (water={water_cells}, river={river_sub_cells})"
        );
    assert!(
        lava_cells > 0,
        "expected subterranean lava pools/channels across 9x9 chunks"
    );
    assert_eq!(
        floating_fluids, 0,
        "generated cave fluids must never float directly over BLOCK_AIR"
    );
    assert_eq!(
        uncooled_contacts, 0,
        "generated lava must never touch water uncooled inside a chunk"
    );
}

#[test]
fn unstable_fluid_scan_activates_floating_slabs_and_cools_lava_water_seams() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Solid cavern floor at y=10 with open air from y=11..=19
    for z in 0..16 {
        for x in 0..16 {
            sim.set_block(x, 10, z, BLOCK_STORM_SLATE);
        }
    }
    // Floating water slab directly touching a floating lava slab at y=20
    for z in 6..=8 {
        for x in 4..=6 {
            sim.set_block(x, 20, z, BLOCK_WATER);
        }
        for x in 7..=9 {
            sim.set_block(x, 20, z, BLOCK_LAVA);
        }
    }
    sim.fluid_queue_mut(WorldFluidKind::Water).clear();
    sim.fluid_queue_mut(WorldFluidKind::Lava).clear();

    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    assert!(
        !sim.fluid_queue(WorldFluidKind::Water).is_empty(),
        "floating water slab should be enqueued"
    );
    assert!(
        !sim.fluid_queue(WorldFluidKind::Lava).is_empty(),
        "floating lava slab should be enqueued"
    );

    for _ in 0..48 {
        sim.step_water_simulation(160);
        sim.step_lava_simulation(96);
    }

    let mut saw_cooled_stone = false;
    for z in 6..=8 {
        for x in 6..=7 {
            if matches!(
                sim.get_block(x, 20, z),
                BLOCK_OBSIDIAN_GLASS | BLOCK_VOLCANIC_BASALT | BLOCK_STORM_SLATE
            ) {
                saw_cooled_stone = true;
            }
        }
    }
    assert!(
        saw_cooled_stone,
        "floating lava-water seam should cool into obsidian, basalt, or storm slate"
    );
    assert!(
        is_water_block(sim.get_block(4, 11, 7)),
        "floating water should fall onto the cavern floor"
    );
    assert!(
        is_lava_block(sim.get_block(9, 11, 7)),
        "floating lava should fall onto the cavern floor"
    );
}

#[test]
fn lava_flow_cools_into_obsidian_and_basalt_on_water_contact() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Build solid stone floor at y=19
    for z in 0..16 {
        for x in 0..16 {
            sim.set_block(x, 19, z, BLOCK_STORM_SLATE);
        }
    }

    // Source lava at (4, 20, 4) spreads sluggishly <= 3 blocks horizontally
    sim.set_block(4, 20, 4, BLOCK_LAVA);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 4, 20, 4);
    for _ in 0..12 {
        sim.step_lava_simulation(64);
    }
    assert!(
        is_lava_block(sim.get_block(6, 20, 4)),
        "lava should spread 2 blocks"
    );
    assert_eq!(
        sim.get_block(8, 20, 4),
        BLOCK_AIR,
        "lava must not spread beyond 3 blocks"
    );

    // Water placed next to source lava cools it to Obsidian Glass
    sim.set_block(4, 20, 5, BLOCK_WATER);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 4, 20, 4);
    sim.step_lava_simulation(64);
    assert_eq!(sim.get_block(4, 20, 4), BLOCK_OBSIDIAN_GLASS);

    // Water placed next to flowing lava cools it to Volcanic Basalt
    sim.set_block(10, 20, 10, BLOCK_LAVA_FLOW_BASE);
    sim.set_block(11, 20, 10, BLOCK_WATER);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 10, 20, 10);
    sim.step_lava_simulation(64);
    assert_eq!(sim.get_block(10, 20, 10), BLOCK_VOLCANIC_BASALT);

    // Flowing water meeting source lava cools to Obsidian Glass (cross-queue from water)
    sim.set_block(4, 24, 4, BLOCK_STORM_SLATE);
    sim.set_block(5, 24, 4, BLOCK_STORM_SLATE);
    sim.set_block(4, 25, 4, BLOCK_LAVA);
    sim.set_block(5, 25, 4, BLOCK_WATER_FLOW_BASE);
    crate::water::enqueue_water_neighbors(sim.fluid_queue_mut(WorldFluidKind::Water), 5, 25, 4);
    sim.step_water_simulation(64);
    assert_eq!(sim.get_block(4, 25, 4), BLOCK_OBSIDIAN_GLASS);

    // Flowing water meeting flowing lava cools to Volcanic Basalt
    sim.set_block(10, 24, 10, BLOCK_STORM_SLATE);
    sim.set_block(11, 24, 10, BLOCK_STORM_SLATE);
    sim.set_block(10, 25, 10, BLOCK_LAVA_FLOW_BASE);
    sim.set_block(11, 25, 10, BLOCK_WATER_FLOW_BASE);
    crate::water::enqueue_water_neighbors(sim.fluid_queue_mut(WorldFluidKind::Water), 11, 25, 10);
    sim.step_water_simulation(64);
    assert_eq!(sim.get_block(10, 25, 10), BLOCK_VOLCANIC_BASALT);

    // Lava directly above water converts the water beneath into Storm Slate
    sim.set_block(4, 30, 10, BLOCK_STORM_SLATE);
    sim.set_block(4, 31, 10, BLOCK_WATER);
    sim.set_block(4, 32, 10, BLOCK_LAVA);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 4, 32, 10);
    sim.step_lava_simulation(64);
    assert_eq!(sim.get_block(4, 31, 10), BLOCK_STORM_SLATE);

    // Falling lavafall stays narrow in mid-air and spreads horizontally on hitting a floor
    for x in 11..=15 {
        sim.set_block(x, 30, 4, BLOCK_STORM_SLATE);
    }
    sim.set_block(12, 35, 4, BLOCK_STORM_SLATE);
    sim.set_block(12, 36, 4, BLOCK_LAVA);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 12, 36, 4);
    for _ in 0..24 {
        sim.step_lava_simulation(96);
    }
    assert!(
        is_lava_block(sim.get_block(13, 31, 4)),
        "lavafall should land at floor"
    );
    assert!(
        is_lava_block(sim.get_block(14, 31, 4)),
        "lavafall should spread horizontally on floor"
    );
    assert_eq!(
        sim.get_block(14, 34, 4),
        BLOCK_AIR,
        "falling lava must not fan out in mid-air"
    );
}

#[test]
fn lava_melts_ice_and_snow_and_quenches_into_stone() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    for z in 0..16 {
        for x in 0..16 {
            sim.set_block(x, 19, z, BLOCK_STORM_SLATE);
        }
    }

    // Source lava next to ice melts ice into water (wave 1) and quenches into Obsidian Glass (wave 2)
    sim.set_block(3, 20, 3, BLOCK_LAVA);
    sim.set_block(4, 20, 3, BLOCK_ICE);
    sim.fluid_queue_mut(WorldFluidKind::Lava).clear();
    sim.fluid_queue_mut(WorldFluidKind::Water).clear();
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    assert!(
        !sim.fluid_queue(WorldFluidKind::Lava).is_empty(),
        "lava touching ice should be activated on chunk scan"
    );
    for _ in 0..4 {
        sim.step_lava_simulation(64);
    }
    assert!(
        is_water_block(sim.get_block(4, 20, 3)),
        "ice next to lava should melt into water"
    );
    assert_eq!(sim.get_block(3, 20, 3), BLOCK_OBSIDIAN_GLASS);

    // Flowing lava next to ice melts ice and quenches into Volcanic Basalt
    sim.set_block(3, 20, 8, BLOCK_LAVA_FLOW_BASE);
    sim.set_block(4, 20, 8, BLOCK_ICE);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 3, 20, 8);
    for _ in 0..4 {
        sim.step_lava_simulation(64);
    }
    assert!(
        is_water_block(sim.get_block(4, 20, 8)),
        "ice next to flowing lava should melt into water"
    );
    assert_eq!(sim.get_block(3, 20, 8), BLOCK_VOLCANIC_BASALT);

    // Lava directly above ice melts it and turns the cell beneath into Storm Slate
    sim.set_block(8, 20, 8, BLOCK_ICE);
    sim.set_block(8, 21, 8, BLOCK_LAVA);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 8, 21, 8);
    for _ in 0..4 {
        sim.step_lava_simulation(64);
    }
    assert_eq!(sim.get_block(8, 20, 8), BLOCK_STORM_SLATE);

    // Lava next to snow drift melts it away (air or flowing lava)
    sim.set_block(12, 20, 4, BLOCK_LAVA);
    sim.set_block(13, 20, 4, BLOCK_SNOW_DRIFT);
    crate::water::enqueue_lava_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 12, 20, 4);
    sim.step_lava_simulation(64);
    assert_ne!(
        sim.get_block(13, 20, 4),
        BLOCK_SNOW_DRIFT,
        "lava should melt adjacent snow drift"
    );
}

#[test]
fn crude_oil_flows_pumps_and_interacts_with_lava_and_water() {
    assert_eq!(FLUID_WATER.pipe_fluid, Some(FluidKind::Water));
    assert_eq!(FLUID_CRUDE_OIL.pipe_fluid, Some(FluidKind::CrudeOil));
    assert_eq!(FLUID_LAVA.pipe_fluid, None);

    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    for z in 0..16 {
        for x in 0..16 {
            sim.set_block(x, 19, z, BLOCK_STORM_SLATE);
        }
    }

    // Source crude oil spreads 4 blocks horizontally (level 5 -> 4 -> 3 -> 2 -> 1), not 5.
    sim.set_block(4, 20, 4, BLOCK_CRUDE_OIL);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::CrudeOil), 4, 20, 4);
    for _ in 0..16 {
        sim.step_oil_simulation(96);
    }
    assert!(
        is_crude_oil_block(sim.get_block(8, 20, 4)),
        "oil should reach 4 blocks out"
    );
    assert_eq!(
        sim.get_block(9, 20, 4),
        BLOCK_AIR,
        "oil must not spread beyond 4 blocks"
    );

    // Water and crude oil remain immiscible.
    sim.set_block(2, 24, 2, BLOCK_STORM_SLATE);
    sim.set_block(3, 24, 2, BLOCK_STORM_SLATE);
    sim.set_block(2, 25, 2, BLOCK_WATER);
    sim.set_block(3, 25, 2, BLOCK_CRUDE_OIL);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::Water), 2, 25, 2);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::CrudeOil), 3, 25, 2);
    sim.step_water_simulation(64);
    sim.step_oil_simulation(64);
    assert_eq!(sim.get_block(2, 25, 2), BLOCK_WATER);
    assert_eq!(sim.get_block(3, 25, 2), BLOCK_CRUDE_OIL);

    // Lava chars source oil to Magma Crust and burns flowing oil away to Air.
    sim.set_block(4, 24, 10, BLOCK_STORM_SLATE);
    sim.set_block(5, 24, 10, BLOCK_STORM_SLATE);
    sim.set_block(4, 25, 10, BLOCK_CRUDE_OIL);
    sim.set_block(5, 25, 10, BLOCK_LAVA);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 5, 25, 10);
    sim.step_lava_simulation(64);
    assert_eq!(sim.get_block(4, 25, 10), BLOCK_MAGMA_CRUST);

    sim.set_block(8, 24, 10, BLOCK_STORM_SLATE);
    sim.set_block(9, 24, 10, BLOCK_STORM_SLATE);
    sim.set_block(8, 25, 10, BLOCK_CRUDE_OIL_FLOW_BASE);
    sim.set_block(9, 25, 10, BLOCK_LAVA);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::CrudeOil), 8, 25, 10);
    sim.step_oil_simulation(64);
    assert_eq!(sim.get_block(8, 25, 10), BLOCK_AIR);

    sim.set_block(8, 24, 12, BLOCK_STORM_SLATE);
    sim.set_block(9, 24, 12, BLOCK_STORM_SLATE);
    sim.set_block(8, 25, 12, BLOCK_CRUDE_OIL_FLOW_BASE);
    sim.set_block(9, 25, 12, BLOCK_LAVA);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::Lava), 9, 25, 12);
    sim.step_lava_simulation(64);
    assert!(matches!(
        sim.get_block(8, 25, 12),
        BLOCK_AIR | BLOCK_LAVA_FLOW_BASE
    ));

    // Oilfall stays narrow in mid-air and spreads horizontally on hitting a floor.
    for x in 11..=15 {
        sim.set_block(x, 30, 4, BLOCK_STORM_SLATE);
    }
    sim.set_block(12, 35, 4, BLOCK_STORM_SLATE);
    sim.set_block(12, 36, 4, BLOCK_CRUDE_OIL);
    crate::water::enqueue_fluid_neighbors(sim.fluid_queue_mut(WorldFluidKind::CrudeOil), 12, 36, 4);
    for _ in 0..24 {
        sim.step_oil_simulation(96);
    }
    assert!(is_crude_oil_block(sim.get_block(13, 31, 4)));
    assert!(is_crude_oil_block(sim.get_block(14, 31, 4)));
    assert_eq!(sim.get_block(14, 34, 4), BLOCK_AIR);

    // Chunk-load scan activates floating crude oil over open air.
    sim.set_block(6, 42, 6, BLOCK_CRUDE_OIL);
    sim.fluid_queue_mut(WorldFluidKind::CrudeOil).clear();
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    assert!(
        !sim.fluid_queue(WorldFluidKind::CrudeOil).is_empty(),
        "floating crude oil should activate on chunk scan"
    );
}

#[test]
fn river_seam_does_not_cascade_and_fluid_queue_sets_stay_in_sync() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.chunks.insert((1, 0), VoxelChunk::new_empty(1, 0));

    // Build a banked 1-block stepped river channel across chunk seam x=15 -> x=16.
    for z in 6..=9 {
        sim.set_block(14, 29, z, BLOCK_STORM_SLATE);
        sim.set_block(14, 30, z, BLOCK_STORM_SLATE);
        sim.set_block(15, 29, z, BLOCK_RIVER_GRAVEL);
        sim.set_block(15, 30, z, BLOCK_RIVER_WATER);
        sim.set_block(16, 28, z, BLOCK_RIVER_GRAVEL);
        sim.set_block(16, 29, z, BLOCK_RIVER_WATER);
        sim.set_block(17, 28, z, BLOCK_STORM_SLATE);
        sim.set_block(17, 29, z, BLOCK_STORM_SLATE);
        // (16, 30, z) is BLOCK_AIR above BLOCK_RIVER_WATER — must NOT trigger seam cascade.
    }
    for z in [5, 10] {
        sim.set_block(15, 29, z, BLOCK_STORM_SLATE);
        sim.set_block(15, 30, z, BLOCK_STORM_SLATE);
        sim.set_block(16, 28, z, BLOCK_STORM_SLATE);
        sim.set_block(16, 29, z, BLOCK_STORM_SLATE);
    }
    for q in &mut sim.fluid_queues {
        q.clear();
    }
    for s in &mut sim.fluid_queue_sets {
        s.clear();
    }
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    sim.enqueue_unstable_fluids_in_chunk(1, 0);
    assert!(
        sim.fluid_queue(WorldFluidKind::Water).is_empty(),
        "stepped BLOCK_RIVER_WATER seam must not trigger horizontal cascade"
    );
    assert!(sim.fluid_queue_sets[WorldFluidKind::Water.index()].is_empty());

    // Floating river water over air MUST still activate.
    sim.set_block(8, 35, 8, BLOCK_RIVER_WATER);
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    let wq = sim.fluid_queue(WorldFluidKind::Water);
    let ws = &sim.fluid_queue_sets[WorldFluidKind::Water.index()];
    assert!(
        !wq.is_empty(),
        "floating river water over air should enqueue"
    );
    assert_eq!(
        wq.len(),
        ws.len(),
        "fluid_queue_sets must mirror fluid_queues length"
    );
    assert!(wq.iter().all(|p| ws.contains(p)));

    // Reactive lava-water contact across chunk seam MUST still activate.
    sim.set_block(15, 40, 4, BLOCK_STORM_SLATE);
    sim.set_block(16, 40, 4, BLOCK_STORM_SLATE);
    sim.set_block(15, 41, 4, BLOCK_LAVA);
    sim.set_block(16, 41, 4, BLOCK_WATER);
    sim.fluid_queue_mut(WorldFluidKind::Water).clear();
    sim.fluid_queue_mut(WorldFluidKind::Lava).clear();
    sim.fluid_queue_sets[WorldFluidKind::Water.index()].clear();
    sim.fluid_queue_sets[WorldFluidKind::Lava.index()].clear();
    sim.enqueue_unstable_fluids_in_chunk(1, 0);
    assert!(
        !sim.fluid_queue(WorldFluidKind::Lava).is_empty()
            && !sim.fluid_queue(WorldFluidKind::Water).is_empty(),
        "reactive lava-water contact across seam must enqueue both fluids"
    );

    // Stepping keeps queue/set synchronized via enqueue_fluid_neighbors_for.
    sim.enqueue_fluid_neighbors_for(WorldFluidKind::Lava, 15, 41, 4);
    sim.step_lava_simulation(32);
    let lq = sim.fluid_queue(WorldFluidKind::Lava);
    let ls = &sim.fluid_queue_sets[WorldFluidKind::Lava.index()];
    assert!(lq.iter().all(|p| ls.contains(p)));
    assert_eq!(lq.len(), ls.len());
}

#[test]
fn volcanic_regions_spawn_existing_volcanoes_and_eruption_disaster() {
    let mut volc_regions = 0usize;
    let mut volc_spawns = 0usize;
    let mut other_regions = 0usize;
    let mut other_spawns = 0usize;
    let mut sample_site = None;

    for rz in -14..=14 {
        for rx in -14..=14 {
            let (cx, cz) = candidate_center(DEFAULT_WORLD_SEED, rx, rz);
            if (cx as i64) * (cx as i64) + (cz as i64) * (cz as i64) < 140 * 140 {
                continue;
            }
            let raw_h = sample_raw_continental_height_with_ceiling(
                DEFAULT_WORLD_SEED,
                DEFAULT_WORLD_CEILING,
                cx,
                cz,
            );
            if raw_h < sea_level_for_ceiling(DEFAULT_WORLD_CEILING) - 2 {
                continue;
            }
            let is_volc = volcanic_region_hazard(DEFAULT_WORLD_SEED, cx, cz) >= 0.70;
            let site = volcano_in_region(DEFAULT_WORLD_SEED, DEFAULT_WORLD_CEILING, rx, rz);
            if is_volc {
                volc_regions += 1;
                if let Some(s) = site {
                    volc_spawns += 1;
                    if s.active && sample_site.is_none() {
                        sample_site = Some(s);
                    }
                }
            } else {
                other_regions += 1;
                if site.is_some() {
                    other_spawns += 1;
                }
            }
        }
    }
    assert!(
        volc_spawns + other_spawns > 0,
        "expected at least one volcano across 13x13 regions"
    );
    if volc_regions > 0 {
        let volc_rate = volc_spawns as f32 / volc_regions as f32;
        let other_rate = if other_regions > 0 {
            other_spawns as f32 / other_regions as f32
        } else {
            0.0
        };
        assert!(
            volc_rate >= other_rate,
            "volcanic biomes should spawn volcanoes more often ({volc_rate} vs {other_rate})"
        );
    }
    if let Some(site) = sample_site {
        let base_y = sample_raw_continental_height_with_ceiling(
            DEFAULT_WORLD_SEED,
            DEFAULT_WORLD_CEILING,
            site.center_x,
            site.center_z,
        );
        let vc = sample_volcano_column(
            DEFAULT_WORLD_SEED,
            DEFAULT_WORLD_CEILING,
            site.center_x,
            site.center_z,
            base_y,
        )
        .expect("volcano center column");
        assert!(vc.in_caldera && vc.in_conduit && vc.delta_y > 0);
    }

    // Verify VolcanicEruption damages unsheltered crop while Force Field dome protects a crop
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let pid = 1u64;
    sim.ensure_player_profile(pid);
    let msg = sim
        .execute_debug_command(
            pid,
            [2.0, 20.0, 2.0],
            DebugCommand::SpawnDisaster {
                kind: DisasterKind::VolcanicEruption,
            },
        )
        .expect("spawn eruption");
    assert!(msg.contains("VolcanicEruption"));
    let d = sim
        .active_disasters
        .iter()
        .find(|d| d.kind == DisasterKind::VolcanicEruption)
        .unwrap();
    let ex = d.x.round() as i32;
    let ez = d.z.round() as i32;
    let (ecx, ecz, _, _) = world_to_chunk_coord(ex, ez);
    sim.chunks
        .entry((ecx, ecz))
        .or_insert_with(|| VoxelChunk::new_empty(ecx, ecz));
    let (ucx, ucz, _, _) = world_to_chunk_coord(ex + 10, ez);
    sim.chunks
        .entry((ucx, ucz))
        .or_insert_with(|| VoxelChunk::new_empty(ucx, ucz));
    let (scx, scz, _, _) = world_to_chunk_coord(ex - 2, ez);
    sim.chunks
        .entry((scx, scz))
        .or_insert_with(|| VoxelChunk::new_empty(scx, scz));

    sim.crop_plots.push(CropPlot {
        id: "crop_unshielded".into(),
        pos: BlockPos {
            x: ex + 10,
            y: 20,
            z: ez,
        },
        crop_id: "aetherwork:sun_wheat".into(),
        stage: 2,
        max_stage: 3,
        ticks_in_stage: 0,
        growth_ticks_per_stage: 100,
        hydrated: true,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });
    sim.crop_plots.push(CropPlot {
        id: "crop_shielded".into(),
        pos: BlockPos {
            x: ex - 2,
            y: 20,
            z: ez,
        },
        crop_id: "aetherwork:sun_wheat".into(),
        stage: 2,
        max_stage: 3,
        ticks_in_stage: 0,
        growth_ticks_per_stage: 100,
        hydrated: true,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });
    sim.force_fields.push(ForceFieldEmitter {
        id: "ff_volc".into(),
        pos: BlockPos {
            x: ex - 2,
            y: 20,
            z: ez,
        },
        radius_blocks: 6.0,
        enabled: true,
        active: true,
        base_watts_per_tick: 10.0,
        severe_storm_extra_watts: 10.0,
        shields_wind: true,
        shields_frost: true,
        shields_lightning: true,
    });
    sim.battery_stored_wh = 500.0;
    sim.step_single_tick();
    assert_eq!(
        sim.crop_plots[0].stage, 0,
        "unsheltered crop should be damaged by eruption"
    );
    assert!(
        sim.crop_plots[1].stage >= 2,
        "shielded crop inside force field should survive eruption"
    );
}

#[test]
fn volcano_chunk_builds_raised_basalt_cone_with_recessed_caldera_lava() {
    let mut active_site = None;
    'outer: for rz in -14..=14 {
        for rx in -14..=14 {
            if let Some(site) = volcano_in_region(DEFAULT_WORLD_SEED, DEFAULT_WORLD_CEILING, rx, rz)
            {
                if site.active {
                    active_site = Some(site);
                    break 'outer;
                }
            }
        }
    }
    let site = active_site.expect("expected at least one active volcano in -14..=14");

    let min_cx = (site.center_x - site.crater_radius - 4).div_euclid(CHUNK_SIZE_X as i32);
    let max_cx = (site.center_x + site.crater_radius + 4).div_euclid(CHUNK_SIZE_X as i32);
    let min_cz = (site.center_z - site.crater_radius - 4).div_euclid(CHUNK_SIZE_Z as i32);
    let max_cz = (site.center_z + site.crater_radius + 4).div_euclid(CHUNK_SIZE_Z as i32);

    let mut chunks = std::collections::BTreeMap::new();
    for cz in min_cz..=max_cz {
        for cx in min_cx..=max_cx {
            chunks.insert((cx, cz), generate_chunk(DEFAULT_WORLD_SEED, cx, cz));
        }
    }
    let get_b = |wx: i32, wy: i32, wz: i32| -> u16 {
        let (cx, cz, lx, lz) = world_to_chunk_coord(wx, wz);
        chunks
            .get(&(cx, cz))
            .map(|c| c.get(lx, wy as usize, lz))
            .unwrap_or(BLOCK_AIR)
    };

    // 1. Center column lava tops out at <= site.caldera_lava_y (never a floating sky pillar).
    let mut center_lava_top = -1i32;
    for wy in (site.caldera_lava_y - 16)..=(site.rim_y + 64).min(CHUNK_SIZE_Y as i32 - 2) {
        if is_lava_block(get_b(site.center_x, wy, site.center_z)) {
            center_lava_top = wy;
        }
    }
    assert!(
        center_lava_top > 0 && center_lava_top <= site.caldera_lava_y,
        "center lava top {center_lava_top} must sit inside recessed caldera (<= {}, rim {})",
        site.caldera_lava_y,
        site.rim_y
    );

    // 2. All 4 cardinal rim points rise to >= site.rim_y (solid non-fluid rock enclosing the lake).
    let rim_off = site.crater_radius + 1;
    for (rx, rz) in [
        (site.center_x + rim_off, site.center_z),
        (site.center_x - rim_off, site.center_z),
        (site.center_x, site.center_z + rim_off),
        (site.center_x, site.center_z - rim_off),
    ] {
        let mut top_solid = 0i32;
        for wy in (site.base_y - 4)..=(site.rim_y + 32).min(CHUNK_SIZE_Y as i32 - 2) {
            let b = get_b(rx, wy, rz);
            if is_block_collidable(b) && !is_fluid_block(b) {
                top_solid = wy;
            }
        }
        assert!(
            top_solid >= site.rim_y,
            "volcano rim at ({rx}, {rz}) top_solid={top_solid} must be >= rim_y={}",
            site.rim_y
        );
        assert!(
            top_solid >= site.caldera_lava_y + 3,
            "volcano rim at ({rx}, {rz}) top_solid={top_solid} must enclose lava_y={}",
            site.caldera_lava_y
        );
        let lod_h = crate::world::sample_unrivered_height_with_ceiling(
            DEFAULT_WORLD_SEED,
            DEFAULT_WORLD_CEILING,
            rx,
            rz,
        );
        assert!(
            (top_solid - lod_h).abs() <= 2,
            "generated volcano rim ({top_solid}) must match LOD height ({lod_h}) within 2 blocks"
        );
    }

    // 3. Zero lava exists above site.caldera_lava_y anywhere in the caldera/rim chunks.
    let check_hi = (site.rim_y + 80).min(CHUNK_SIZE_Y as i32 - 1) as usize;
    let check_lo = (site.caldera_lava_y + 1).max(0) as usize;
    for (&(cx, cz), chunk) in &chunks {
        for wy in check_lo..=check_hi {
            for lz in 0..CHUNK_SIZE_Z {
                for lx in 0..CHUNK_SIZE_X {
                    let b = chunk.get(lx, wy, lz);
                    assert!(
                            !is_lava_block(b),
                            "found stray lava above caldera_lava_y={} at chunk ({cx},{cz}) local ({lx},{wy},{lz})",
                            site.caldera_lava_y
                        );
                }
            }
        }
    }
}

#[test]
fn lava_burns_survival_players_and_canister_fuels_foundry() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let pid = 1u64;
    sim.ensure_player_profile(pid);
    sim.player_modes.insert(pid, GameMode::Survival);
    sim.players.insert(
        pid,
        RemotePlayerState {
            id: pid,
            name: "Tester".into(),
            pos: [4.5, 20.0 + PLAYER_EYE_HEIGHT, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.set_block(4, 20, 4, BLOCK_LAVA);
    let start_hp = sim.player_health_state(pid).hp;
    for _ in 0..12 {
        sim.step_single_tick();
    }
    assert!(
        sim.player_health_state(pid).hp < start_hp,
        "Survival player touching BLOCK_LAVA should take burn damage"
    );
    assert_eq!(foundry_fuel_secs("aetherwork:lava_canister"), Some(480.0));
    assert_eq!(
        sim.resolve_block_id_for_item("aetherwork:lava_canister"),
        None
    );
}

#[test]
fn crucible_foundry_melts_alloys_and_casts_ingots() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Build a 2x2x2 Crucible Foundry at (4..=5, 20..=21, 4..=5).
    for x in 4..=5 {
        for y in 20..=21 {
            for z in 4..=5 {
                let blk = if x == 4 && y == 20 && z == 4 {
                    BLOCK_CRUCIBLE_CORE
                } else {
                    BLOCK_REFRACTORY_BRICK
                };
                assert!(sim.set_block(x, y, z, blk).is_some());
            }
        }
    }
    assert_eq!(sim.crucible_foundries.len(), 1);
    assert_eq!(sim.crucible_foundries[0].volume_blocks, 8);
    assert!(sim.crucible_foundries[0].is_valid_structure());

    // Add fuel + 1 Copper Ore (2x = 288 mB) + 1 Zinc Ore (2x = 288 mB) -> alloys into 576 mB Brass!
    let pid = 1u64;
    let inv = sim.player_inventories.entry(pid).or_default();
    inv.add_item("aetherwork:aether_coal", 1);
    inv.add_item("aetherwork:copper_ore", 1);
    inv.add_item("aetherwork:zinc_ore", 1);
    let core = BlockPos { x: 4, y: 20, z: 4 };
    for item in [
        "aetherwork:aether_coal",
        "aetherwork:copper_ore",
        "aetherwork:zinc_ore",
    ] {
        let slot = sim
            .player_inventories
            .get(&pid)
            .unwrap()
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|st| st.item_id == item))
            .unwrap();
        sim.player_inventories.get_mut(&pid).unwrap().selected_slot = slot;
        assert!(sim.interact_with_foundry_block(pid, core).is_ok());
    }
    // Step until heated, melted, and alloyed into Brass.
    for _ in 0..500 {
        sim.step_single_tick();
    }
    assert!(
        sim.crucible_foundries[0].molten_amount(MoltenMetal::Brass) >= MB_PER_INGOT * 2.0,
        "expected Copper+Zinc to alloy into Brass (summary={})",
        sim.crucible_foundries[0].molten_summary()
    );

    // Attach Pour Spout at (3, 21, 4) and Casting Table directly underneath at (3, 20, 4).
    let spout = BlockPos { x: 3, y: 21, z: 4 };
    let table = BlockPos { x: 3, y: 20, z: 4 };
    assert!(sim
        .set_block(spout.x, spout.y, spout.z, BLOCK_CRUCIBLE_SPOUT)
        .is_some());
    assert!(sim
        .set_block(table.x, table.y, table.z, BLOCK_CASTING_TABLE)
        .is_some());
    let msg = sim.interact_with_foundry_block(pid, spout).expect("pour");
    assert!(msg.contains("Poured"), "got: {msg}");

    for _ in 0..100 {
        sim.step_single_tick();
    }
    let before = sim
        .player_inventories
        .get(&pid)
        .unwrap()
        .count_item("aetherwork:brass_ingot");
    let collect = sim
        .interact_with_foundry_block(pid, table)
        .expect("collect");
    assert!(collect.contains("Collected"), "got: {collect}");
    let after = sim
        .player_inventories
        .get(&pid)
        .unwrap()
        .count_item("aetherwork:brass_ingot");
    assert_eq!(after, before + 1);

    let waila = sim
        .describe_target_block(core.x, core.y, core.z)
        .expect("foundry waila");
    assert!(
        waila.detail.contains("BLK") && waila.detail.contains("Br:"),
        "got: {}",
        waila.detail
    );
}

#[test]
fn pipe_ruptures_and_pressure_tank_explodes_on_overpressure() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Copper pipe (150 PSI max) ruptures at 200 PSI.
    let ppos = BlockPos { x: 4, y: 20, z: 4 };
    assert!(sim
        .set_block(ppos.x, ppos.y, ppos.z, BLOCK_PIPE_COPPER)
        .is_some());
    sim.fluid_pipes[0].try_insert(FluidKind::Steam, 20.0, 200.0);
    sim.step_single_tick();
    assert_eq!(sim.get_block(ppos.x, ppos.y, ppos.z), BLOCK_AIR);
    assert!(sim.fluid_pipes.is_empty());

    // PressureTank (400 PSI max) explodes at 450 PSI, breaking nearby blocks & harming player.
    let tpos = BlockPos { x: 8, y: 20, z: 8 };
    let nearby = BlockPos { x: 9, y: 20, z: 8 };
    assert!(sim
        .set_block(nearby.x, nearby.y, nearby.z, BLOCK_STORM_SLATE)
        .is_some());
    assert!(sim
        .set_block(tpos.x, tpos.y, tpos.z, BLOCK_PRESSURE_TANK)
        .is_some());
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "tester".into(),
            pos: [8.5, 20.5, 9.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.player_health.insert(1, PlayerHealthState::default());
    sim.pressure_tanks[0].steam_mb = 500.0;
    sim.pressure_tanks[0].pressure_psi = 450.0;
    sim.step_single_tick();

    assert!(sim.pressure_tanks.is_empty());
    assert_eq!(sim.get_block(tpos.x, tpos.y, tpos.z), BLOCK_AIR);
    assert_eq!(sim.get_block(nearby.x, nearby.y, nearby.z), BLOCK_AIR);
    assert!(
        sim.player_health[&1].hp < 100.0,
        "nearby player should take explosion damage (hp={})",
        sim.player_health[&1].hp
    );
}

#[test]
fn weather_patterns_slow_down_and_respect_frequency_and_rare_disasters() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    assert!(
        sim.weather_ticks_remaining >= 180 * DEFAULT_TICKS_PER_SECOND,
        "initial weather window should last at least 3 minutes, got {} ticks",
        sim.weather_ticks_remaining
    );
    for _ in 0..1_200 {
        sim.step_single_tick();
    }
    assert_eq!(sim.weather, Weather::Clear);

    // change_frequency = 0.0 locks weather even when timer is 0
    let mut locked = SimulationEngine::new(101, TickConfig::default());
    locked.set_weather_settings(
        WeatherSettings {
            change_frequency: 0.0,
            ..WeatherSettings::default()
        },
        false,
    );
    locked.weather_ticks_remaining = 0;
    for _ in 0..100 {
        locked.step_single_tick();
    }
    assert_eq!(locked.weather, Weather::Clear);

    // disaster_frequency = 0.0 suppresses all natural disasters across seasons
    let mut no_disasters = SimulationEngine::new(202, TickConfig::default());
    no_disasters.set_weather_settings(
        WeatherSettings {
            min_duration_secs: 10,
            max_duration_secs: 10,
            change_frequency: 20.0,
            disaster_frequency: 0.0,
            disaster_cooldown_secs: 0,
        },
        true,
    );
    for _ in 0..8_000 {
        no_disasters.step_single_tick();
        assert!(
            !matches!(
                no_disasters.weather,
                Weather::TornadoWarning | Weather::Hurricane | Weather::Blizzard
            ),
            "natural disaster weather must not occur when disaster_frequency == 0.0"
        );
    }
    assert!(no_disasters.active_disasters.is_empty());

    // Smooth transitions: Clear never jumps straight to TornadoWarning/Hurricane/Blizzard
    let mut smooth = SimulationEngine::new(303, TickConfig::default());
    smooth.set_weather_settings(
        WeatherSettings {
            min_duration_secs: 10,
            max_duration_secs: 10,
            change_frequency: 20.0,
            disaster_frequency: 1.0,
            disaster_cooldown_secs: 1_200,
        },
        true,
    );
    let mut prev_weather = smooth.weather;
    let mut disaster_events = 0usize;
    for _ in 0..12_000 {
        smooth.step_single_tick();
        if smooth.weather != prev_weather {
            if prev_weather == Weather::Clear {
                assert!(
                    !matches!(
                        smooth.weather,
                        Weather::TornadoWarning | Weather::Hurricane | Weather::Blizzard
                    ),
                    "Clear must never jump directly to {:?}!",
                    smooth.weather
                );
            }
            if matches!(
                smooth.weather,
                Weather::TornadoWarning | Weather::Hurricane | Weather::Blizzard
            ) {
                disaster_events += 1;
                assert!(smooth.disaster_cooldown_ticks > 0);
            }
            prev_weather = smooth.weather;
        }
    }
    assert!(
        disaster_events <= 2,
        "disasters should remain rare over 12k fast ticks, saw {disaster_events}"
    );
}

#[test]
fn seasonal_snow_does_not_accumulate_inside_caves() {
    let mut sim = SimulationEngine::new(88_888, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    for sy in 0..=1 {
        chunk.fill_section_uniform(sy, BLOCK_STORM_SLATE);
    }
    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            for y in 17..=23 {
                chunk.set(lx, y, lz, BLOCK_AIR);
            }
        }
    }
    sim.chunks.insert((0, 0), chunk);

    sim.calendar.current_season = Season::Winter;
    sim.weather = Weather::Blizzard;
    sim.snow_accumulation = 1.0;

    for step in 0..40 {
        sim.step_seasonal_snow(step + 1, 256);
    }

    let stored = sim.chunks.get(&(0, 0)).unwrap();
    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            for y in 16..=23 {
                let b = stored.get(lx, y, lz);
                assert!(
                    !matches!(b, BLOCK_SNOW_LAYER | BLOCK_SNOW_DRIFT),
                    "cave block at ({lx},{y},{lz}) must not accumulate snow, found {b}"
                );
            }
        }
    }
}

#[test]
fn aggressive_kin_ai_damages_survival_respects_shield_mitigates_and_respawns() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_modes.insert(1, GameMode::Survival);
    let spawn = sim.spawn_pos();
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Tester".into(),
            pos: [spawn[0], spawn[1] - PLAYER_EYE_HEIGHT, spawn[2]],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    // Remove starter buckler first to verify unarmored shield absorption cleanly, then test mitigation.
    if let Some(inv) = sim.player_inventories.get_mut(&1) {
        inv.consume_item("aetherwork:copper_buckler", 1);
    }
    sim.grant_player_shield(1, 30.0);
    sim.wild_kin.clear();
    sim.wild_kin.push(WildKinEntity {
        id: 9001,
        species_id: "aetherwork:cinderhound".into(),
        name: "Cinderhound".into(),
        primary_element: "Ember".into(),
        secondary_element: None,
        dex_number: 5,
        rarity: KinRarity::Rare,
        disposition: KinDisposition::Aggressive,
        aggression_tendency: 0.9,
        body_archetype: content_loader::KinBodyArchetype::Quadruped,
        size_scale: 1.0,
        attack_damage: 20.0,
        attack_cooldown_ticks: 0,
        level: 10,
        pos: [spawn[0] + 1.5, spawn[1] - PLAYER_EYE_HEIGHT, spawn[2]],
        yaw: 0.0,
        hp: 40,
        max_hp: 40,
        behavior: KinBehavior::Stalking,
        behavior_ticks: 60,
    });

    for _ in 0..5 {
        sim.step_single_tick();
    }
    let h_after_hit = sim.player_health_state(1);
    assert!(
        h_after_hit.shield_hp < 30.0,
        "shield should absorb aggressive Kin damage, got {:?}",
        h_after_hit
    );
    assert!(
        sim.events
            .iter()
            .any(|e| matches!(e, SimEvent::PlayerDamaged { player_id: 1, .. })),
        "expected PlayerDamaged event"
    );

    // Give buckler + charm and verify damage reduction reduces incoming 25 raw damage
    if let Some(inv) = sim.player_inventories.get_mut(&1) {
        inv.add_item("aetherwork:copper_buckler", 1);
        inv.add_item("aetherwork:aegis_ward_charm", 1);
    }
    if let Some(h) = sim.player_health.get_mut(&1) {
        h.shield_hp = 0.0;
        h.hp = 100.0;
    }
    let (mitigated, _) = sim.apply_damage_to_player(1, 25.0, "Test", true);
    assert!(
        mitigated < 25.0,
        "gear must mitigate damage, got {mitigated}"
    );

    // Lethal hit respawns Survival player to full HP
    let (_, respawned) = sim.apply_damage_to_player(1, 500.0, "Test", true);
    assert!(respawned);
    assert!(sim.player_health_state(1).hp >= 99.9);
    assert!(sim
        .events
        .iter()
        .any(|e| matches!(e, SimEvent::PlayerRespawned { player_id: 1, .. })));

    // Creative mode is invulnerable
    sim.player_modes.insert(1, GameMode::Creative);
    let (dmg_creative, _) = sim.apply_damage_to_player(1, 50.0, "Test", true);
    assert_eq!(dmg_creative, 0.0);
}

#[test]
fn healing_items_and_melee_combat_provoke_and_drop_essence() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.player_modes.insert(1, GameMode::Survival);
    let spawn = sim.spawn_pos();
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Hunter".into(),
            pos: [spawn[0], spawn[1] - PLAYER_EYE_HEIGHT, spawn[2]],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.apply_damage_to_player(1, 45.0, "Fall", true);
    let damaged_hp = sim.player_health_state(1).hp;
    assert!(damaged_hp < 100.0);

    let heal_msg = sim
        .use_first_healing_item(1)
        .expect("quick heal should succeed");
    assert!(heal_msg.contains("HP") || heal_msg.contains("Shield"));
    assert!(sim.player_health_state(1).hp > damaged_hp);

    // Select copper spear (slot 7 in starter kit) and strike a Docile wild Kin
    sim.player_inventories.get_mut(&1).unwrap().select_hotbar(7);
    sim.wild_kin.clear();
    sim.wild_kin.push(WildKinEntity {
        id: 777,
        species_id: "aetherwork:mossling".into(),
        name: "Mossling".into(),
        primary_element: "Verdant".into(),
        secondary_element: None,
        dex_number: 1,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.1,
        body_archetype: content_loader::KinBodyArchetype::Flora,
        size_scale: 1.0,
        attack_damage: 8.0,
        attack_cooldown_ticks: 0,
        level: 4,
        pos: [spawn[0] + 2.0, spawn[1] - PLAYER_EYE_HEIGHT, spawn[2]],
        yaw: 0.0,
        hp: 40,
        max_hp: 40,
        behavior: KinBehavior::Walking,
        behavior_ticks: 60,
    });

    let strike1 = sim.melee_attack_wild_kin(1, 777).expect("melee strike 1");
    assert!(strike1.contains("Mossling"));
    assert_eq!(sim.wild_kin[0].disposition, KinDisposition::Aggressive);

    let before_essence = sim
        .player_inventories
        .get(&1)
        .unwrap()
        .count_item("aetherwork:kin_essence");
    let _strike2 = sim.melee_attack_wild_kin(1, 777).expect("defeat strike");
    assert!(sim.wild_kin.is_empty());
    let after_essence = sim
        .player_inventories
        .get(&1)
        .unwrap()
        .count_item("aetherwork:kin_essence");
    assert!(
        after_essence > before_essence,
        "defeating wild Kin should drop Kin Essence"
    );
}

#[test]
fn denser_spawns_flying_roosting_ocean_swimming_and_life_behaviors_work() {
    let mut sim = SimulationEngine::new(77_123, TickConfig::default());
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    if let Ok(packs) = content_loader::load_packs_from_dir(&packs_dir) {
        for pack in packs {
            sim.register_pack(pack);
        }
    }
    sim.ensure_chunks_around(0, 0, 2);
    sim.seed_starter_outpost_entities();
    assert!(
        sim.wild_kin.len() >= 9,
        "starter outpost should seed denser wildlife (>=9), got {}",
        sim.wild_kin.len()
    );

    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Ecologist".into(),
            pos: [0.0, sim.spawn_pos()[1] - PLAYER_EYE_HEIGHT, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    for _ in 0..220 {
        sim.step_single_tick();
    }
    assert!(
        sim.wild_kin.len() >= 12,
        "expected richer wild Kin density (>=12) around active player, got {}",
        sim.wild_kin.len()
    );

    // Verify flying Kin soar aloft while Flying and perch at roost height when Roosting
    assert!(kin_can_fly(
        "aetherwork:zephyr_owl",
        KinBodyArchetype::Avian
    ));
    assert!(!kin_can_fly(
        "aetherwork:steppe_runner",
        KinBodyArchetype::Avian
    ));
    assert!(kin_is_pure_swimmer(
        "aetherwork:river_carp",
        KinBodyArchetype::Aquatic
    ));
    assert!(!kin_is_pure_swimmer(
        "aetherwork:tide_otter",
        KinBodyArchetype::Aquatic
    ));

    sim.wild_kin.clear();
    let ground_y = sim.find_kin_ground_y_with_biomes(4, 4, &sim.pack_biomes).0 as f32;
    sim.wild_kin.push(WildKinEntity {
        id: 1001,
        species_id: "aetherwork:zephyr_owl".into(),
        name: "Zephyr Owl".into(),
        primary_element: "Gale".into(),
        secondary_element: Some("Volt".into()),
        dex_number: 16,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.25,
        body_archetype: KinBodyArchetype::Avian,
        size_scale: 1.0,
        attack_damage: 8.0,
        attack_cooldown_ticks: 0,
        level: 5,
        pos: [4.0, ground_y, 4.0],
        yaw: 0.0,
        hp: 30,
        max_hp: 30,
        behavior: KinBehavior::Flying,
        behavior_ticks: 80,
    });
    for _ in 0..45 {
        sim.step_single_tick();
    }
    let owl_fly_y = sim.wild_kin[0].pos[1];
    let roost_target_y = sim.find_kin_roost_y_with_biomes(
        sim.wild_kin[0].pos[0].round() as i32,
        sim.wild_kin[0].pos[2].round() as i32,
        &sim.pack_biomes,
    ) as f32;
    assert!(
            owl_fly_y > roost_target_y + 2.0,
            "Flying avian should ascend well above ground/canopy: fly_y={owl_fly_y}, roost={roost_target_y}"
        );

    sim.wild_kin[0].behavior = KinBehavior::Roosting;
    sim.wild_kin[0].behavior_ticks = 120;
    for _ in 0..80 {
        sim.step_single_tick();
    }
    let owl_roost_y = sim.wild_kin[0].pos[1];
    let expected_roost = sim.find_kin_roost_y_with_biomes(
        sim.wild_kin[0].pos[0].round() as i32,
        sim.wild_kin[0].pos[2].round() as i32,
        &sim.pack_biomes,
    ) as f32;
    assert!(
            (owl_roost_y - expected_roost).abs() <= 0.35,
            "Roosting avian should descend onto roost surface: actual={owl_roost_y}, expected={expected_roost}"
        );

    // Build an ocean pool chunk and verify pure swimmer spawns/swims submerged beneath surface
    let mut ocean_chunk = VoxelChunk::new_empty(10, 10);
    ocean_chunk.fill_section_uniform(61, BLOCK_STORM_SLATE);
    for lz in 0..CHUNK_SIZE_Z {
        for lx in 0..CHUNK_SIZE_X {
            ocean_chunk.set(lx, 992, lz, BLOCK_DESERT_SAND);
            for y in 993..=1000 {
                ocean_chunk.set(lx, y, lz, BLOCK_WATER);
            }
        }
    }
    sim.chunks.insert((10, 10), ocean_chunk);
    sim.wild_kin.clear();
    sim.wild_kin.push(WildKinEntity {
        id: 2002,
        species_id: "aetherwork:river_carp".into(),
        name: "River Carp".into(),
        primary_element: "Tide".into(),
        secondary_element: None,
        dex_number: 129,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.1,
        body_archetype: KinBodyArchetype::Aquatic,
        size_scale: 1.0,
        attack_damage: 6.0,
        attack_cooldown_ticks: 0,
        level: 5,
        pos: [168.0, 998.0, 168.0],
        yaw: 0.0,
        hp: 25,
        max_hp: 25,
        behavior: KinBehavior::Swimming,
        behavior_ticks: 120,
    });
    if let Some(player) = sim.players.get_mut(&1) {
        player.pos = [168.0, 1001.0, 168.0];
    }
    for _ in 0..30 {
        sim.step_single_tick();
    }
    let carp_y = sim
        .wild_kin
        .iter()
        .find(|k| k.id == 2002)
        .expect("river carp should remain active near ocean observer")
        .pos[1];
    assert!(
        (993.3..=999.8).contains(&carp_y),
        "Pure aquatic Kin must swim submerged inside ocean water (993..=1000), got y={carp_y}"
    );

    // Verify non-ocean Kin (coastal cats/sloths/crabs/sky dragons/ogres & marsh amphibians) never spawn in deep ocean
    assert!(!kin_can_swim(
        "aetherwork:mist_lynx",
        "Tide",
        KinBodyArchetype::Feline
    ));
    assert!(!kin_can_swim(
        "aetherwork:tide_sloth",
        "Tide",
        KinBodyArchetype::Quadruped
    ));
    assert!(!kin_can_swim(
        "aetherwork:sky_serpent",
        "Draconic",
        KinBodyArchetype::Serpent
    ));
    assert!(!kin_can_swim(
        "aetherwork:shingle_crab",
        "Tide",
        KinBodyArchetype::Crustacean
    ));
    assert!(!kin_can_swim(
        "aetherwork:coral_hermit",
        "Tide",
        KinBodyArchetype::Crustacean
    ));
    assert!(!kin_can_spawn_in_water(
        "aetherwork:swirl_toad",
        "Tide",
        KinBodyArchetype::Amphibian,
        8
    ));
    assert!(!kin_can_spawn_in_water(
        "aetherwork:tsunami_brawler",
        "Tide",
        KinBodyArchetype::Biped,
        8
    ));
    assert!(!kin_can_spawn_in_water(
        "aetherwork:pond_tadpole",
        "Tide",
        KinBodyArchetype::Aquatic,
        8
    ));
    assert!(kin_can_spawn_in_water(
        "aetherwork:swirl_toad",
        "Tide",
        KinBodyArchetype::Amphibian,
        2
    ));
    assert!(kin_can_spawn_in_water(
        "aetherwork:galefin",
        "Aether",
        KinBodyArchetype::Aquatic,
        8
    ));
    assert!(kin_can_spawn_in_water(
        "aetherwork:storm_serpent",
        "Tide",
        KinBodyArchetype::Serpent,
        8
    ));
    assert!(kin_can_spawn_in_water(
        "aetherwork:glacier_plesio",
        "Tide",
        KinBodyArchetype::Aquatic,
        8
    ));

    let biomes_snapshot = sim.pack_biomes.clone();
    for b in &biomes_snapshot {
        for _ in 0..25 {
            let (sid, _, elem, _, _, _, _, arch, _, _, _) = sim.select_kin_for_biome(b, true, 8);
            assert!(
                kin_can_spawn_in_water(&sid, &elem, arch, 8),
                "deep ocean spawn in biome {} picked non-ocean Kin {sid} ({arch:?}, {elem})",
                b.id
            );
        }
    }

    // Verify Feeding and Sleeping behavior transitions occur over time
    let reset_y = sim.spawn_pos()[1] - PLAYER_EYE_HEIGHT;
    if let Some(player) = sim.players.get_mut(&1) {
        player.pos = [0.0, reset_y, 0.0];
    }
    sim.wild_kin.clear();
    sim.wild_kin.push(WildKinEntity {
        id: 3003,
        species_id: "aetherwork:volt_hare".into(),
        name: "Volt Hare".into(),
        primary_element: "Volt".into(),
        secondary_element: None,
        dex_number: 19,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.2,
        body_archetype: KinBodyArchetype::Quadruped,
        size_scale: 1.0,
        attack_damage: 7.0,
        attack_cooldown_ticks: 0,
        level: 4,
        pos: [4.0, ground_y, 4.0],
        yaw: 0.0,
        hp: 24,
        max_hp: 24,
        behavior: KinBehavior::Walking,
        behavior_ticks: 2,
    });
    let mut seen = HashSet::new();
    for _ in 0..4800 {
        sim.step_single_tick();
        if let Some(hare_pos) = sim.wild_kin.iter().find(|k| k.id == 3003).map(|hare| {
            seen.insert(hare.behavior);
            hare.pos
        }) {
            if let Some(player) = sim.players.get_mut(&1) {
                if (hare_pos[0] - player.pos[0]).hypot(hare_pos[2] - player.pos[2]) > 40.0 {
                    player.pos = [hare_pos[0], hare_pos[1], hare_pos[2] + 8.0];
                }
            }
        }
        if seen.contains(&KinBehavior::Feeding)
            && seen.contains(&KinBehavior::Sleeping)
            && seen.contains(&KinBehavior::Walking)
        {
            break;
        }
    }
    assert!(
        seen.contains(&KinBehavior::Feeding) && seen.contains(&KinBehavior::Sleeping),
        "land Kin should naturally cycle through Feeding and Sleeping behaviors, saw {seen:?}"
    );
}

#[test]
fn day_night_cycle_nocturnal_kin_and_light_tools_work() {
    assert_eq!(DAY_HALF_TICKS, 36_000);
    assert_eq!(DAY_CYCLE_TICKS, 72_000);

    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_chunk(0, 0);
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Tester".into(),
            pos: [0.0, 265.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );

    assert!(sim.is_day());
    assert!(!sim.is_night());

    // Starter inventory includes night light sources (torches & brass lanterns)
    let inv = sim.player_inventories.get(&1).expect("starter inventory");
    assert!(inv.count_item("aetherwork:aether_torch") >= 1);
    assert!(inv.count_item("aetherwork:brass_lantern") >= 1);
    assert!(item_handheld_light("aetherwork:aether_torch").is_some());
    assert!(item_handheld_light("aetherwork:brass_lantern").is_some());
    assert!(block_light_emission(BLOCK_AETHER_TORCH) >= 14);
    assert!(block_light_emission(BLOCK_BRASS_LANTERN) >= 15);

    // Debug time presets & pause/advance commands
    sim.execute_debug_command(
        1,
        [0.0; 3],
        DebugCommand::SetTimePreset(TimePreset::Midnight),
    )
    .unwrap();
    assert!(sim.is_night());
    assert_eq!(sim.time_of_day_tick(), DAY_HALF_TICKS + 18_000);

    sim.execute_debug_command(1, [0.0; 3], DebugCommand::ToggleTimePause)
        .unwrap();
    let paused_tick = sim.time_of_day_ticks;
    sim.step_single_tick();
    assert_eq!(sim.time_of_day_ticks, paused_tick);

    sim.execute_debug_command(1, [0.0; 3], DebugCommand::AdvanceTimeTicks(18_000))
        .unwrap();
    assert!(!sim.is_night()); // Dawn wraps back to daytime

    // Nocturnal vs diurnal Kin resting tendencies
    assert!(kin_is_nocturnal(
        "aetherwork:cinder_owl",
        "Shadow",
        KinBodyArchetype::Avian
    ));
    assert!(!kin_is_nocturnal(
        "aetherwork:volt_hare",
        "Volt",
        KinBodyArchetype::Rabbit
    ));

    sim.execute_debug_command(
        1,
        [0.0; 3],
        DebugCommand::SetTimePreset(TimePreset::Midnight),
    )
    .unwrap();
    sim.wild_kin.clear();
    let ground_y =
        (sample_surface_height_with_ceiling(sim.world_seed, sim.world_ceiling, 6, 6) + 1) as f32;
    sim.wild_kin.push(WildKinEntity {
        id: 4001,
        species_id: "aetherwork:cinder_owl".into(),
        name: "Cinder Owl".into(),
        primary_element: "Shadow".into(),
        secondary_element: None,
        dex_number: 5,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.1,
        body_archetype: KinBodyArchetype::Avian,
        size_scale: 1.0,
        attack_damage: 6.0,
        attack_cooldown_ticks: 0,
        level: 3,
        pos: [6.0, ground_y + 4.0, 6.0],
        yaw: 0.0,
        hp: 24,
        max_hp: 24,
        behavior: KinBehavior::Roosting,
        behavior_ticks: 0,
    });
    sim.wild_kin.push(WildKinEntity {
        id: 4002,
        species_id: "aetherwork:volt_hare".into(),
        name: "Volt Hare".into(),
        primary_element: "Volt".into(),
        secondary_element: None,
        dex_number: 19,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.1,
        body_archetype: KinBodyArchetype::Quadruped,
        size_scale: 1.0,
        attack_damage: 5.0,
        attack_cooldown_ticks: 0,
        level: 3,
        pos: [8.0, ground_y, 8.0],
        yaw: 0.0,
        hp: 24,
        max_hp: 24,
        behavior: KinBehavior::Walking,
        behavior_ticks: 0,
    });

    let mut owl_flew_at_night = false;
    let mut hare_slept_at_night = false;
    for step in 0..40 {
        if step % 5 == 0 {
            for k in &mut sim.wild_kin {
                k.behavior_ticks = 0;
            }
        }
        sim.step_single_tick();
        if let Some(owl) = sim.wild_kin.iter().find(|k| k.id == 4001) {
            if owl.behavior == KinBehavior::Flying {
                owl_flew_at_night = true;
            }
        }
        if let Some(hare) = sim.wild_kin.iter().find(|k| k.id == 4002) {
            if hare.behavior == KinBehavior::Sleeping {
                hare_slept_at_night = true;
            }
        }
        if owl_flew_at_night && hare_slept_at_night {
            break;
        }
    }
    assert!(
        owl_flew_at_night,
        "Nocturnal Kin should actively fly at midnight"
    );
    assert!(
        hare_slept_at_night,
        "Diurnal Kin should sleep frequently at midnight"
    );
}

#[test]
fn starter_spawn_sanctuary_prevents_aggressive_kin_and_frontier_repopulates_promptly() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    if let Ok(packs) = content_loader::load_packs_from_dir(&packs_dir) {
        for pack in packs {
            sim.register_pack(pack);
        }
    }
    sim.ensure_chunks_around(0, 0, 2);
    sim.seed_starter_outpost_entities();
    for _ in 0..32 {
        let _ = sim.spawn_wild_kin_near(0.0, 0.0);
    }

    for kin in &sim.wild_kin {
        let dist_origin = kin.pos[0].hypot(kin.pos[2]);
        if dist_origin <= SPAWN_SANCTUARY_RADIUS {
            assert_eq!(
                kin.disposition,
                KinDisposition::Docile,
                "Starter sanctuary Kin {:?} at dist {dist_origin:.1} must be Docile",
                kin.name
            );
        }
    }

    sim.ensure_player_profile(1);
    let spawn = sim.spawn_pos();
    let spawn_foot_y = spawn[1] - PLAYER_EYE_HEIGHT;
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Newcomer".into(),
            pos: [spawn[0], spawn_foot_y, spawn[2]],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    let initial_hp = sim.player_health_state(1).hp;

    // Place an unprovoked outside Aggressive Kin right outside the sanctuary border
    // and verify it neither crosses inside nor attacks the player standing inside.
    let edge_x = SPAWN_SANCTUARY_RADIUS + 3.0;
    let edge_gy = sim
        .find_kin_ground_y_with_biomes(edge_x.round() as i32, 0, &sim.pack_biomes)
        .0 as f32;
    sim.wild_kin.push(WildKinEntity {
        id: 9001,
        species_id: "aetherwork:pyro_drake".into(),
        name: "Pyro Drake".into(),
        primary_element: "Ember".into(),
        secondary_element: None,
        dex_number: 6,
        rarity: KinRarity::Uncommon,
        disposition: KinDisposition::Aggressive,
        aggression_tendency: 0.9,
        body_archetype: KinBodyArchetype::Draconic,
        size_scale: 1.0,
        attack_damage: 14.0,
        attack_cooldown_ticks: 0,
        level: 10,
        pos: [edge_x, edge_gy, 0.0],
        yaw: std::f32::consts::PI,
        hp: 45,
        max_hp: 45,
        behavior: KinBehavior::Walking,
        behavior_ticks: 60,
    });

    for _ in 0..300 {
        sim.step_single_tick();
    }
    sim.execute_debug_command(
        1,
        [0.0; 3],
        DebugCommand::SetTimePreset(TimePreset::Midnight),
    )
    .unwrap();
    for _ in 0..120 {
        sim.step_single_tick();
    }

    let after_hp = sim.player_health_state(1).hp;
    assert!(
            (after_hp - initial_hp).abs() < 1e-3,
            "Survival player idling in starter sanctuary must not take attack damage (before={initial_hp}, after={after_hp})"
        );
    for kin in &sim.wild_kin {
        let d = kin.pos[0].hypot(kin.pos[2]);
        if d <= SPAWN_SANCTUARY_RADIUS - 2.0 {
            assert_ne!(
                    kin.disposition,
                    KinDisposition::Aggressive,
                    "No aggressive predator may spawn or wander inside starter sanctuary ({}, dist={d:.1})",
                    kin.name
                );
        }
    }

    // Move far into newly loaded frontier chunks and verify quick despawn + prompt repopulation
    sim.ensure_chunks_around(10, 0, 2);
    let frontier_x = 160.0;
    let frontier_gy = sim
        .find_kin_ground_y_with_biomes(160, 0, &sim.pack_biomes)
        .0 as f32;
    if let Some(player) = sim.players.get_mut(&1) {
        player.pos = [frontier_x, frontier_gy, 0.0];
    }
    for _ in 0..120 {
        sim.step_single_tick();
    }

    let nearby_frontier = sim
        .wild_kin
        .iter()
        .filter(|k| (k.pos[0] - frontier_x).hypot(k.pos[2]) <= 72.0)
        .count();
    let stale_far = sim
        .wild_kin
        .iter()
        .filter(|k| (k.pos[0] - frontier_x).hypot(k.pos[2]) > 105.0)
        .count();
    assert_eq!(
        stale_far, 0,
        "Stale origin Kin beyond despawn radius should be recycled promptly"
    );
    assert!(
            nearby_frontier >= 12,
            "Frontier chunks should repopulate promptly (>=12 nearby Kin in 120 ticks), got {nearby_frontier}"
        );
}

#[test]
fn subterranean_caves_spawn_cave_dwelling_kin_and_keep_movement_underground() {
    let mut sim = SimulationEngine::new(42_077, TickConfig::default());
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    if let Ok(packs) = content_loader::load_packs_from_dir(&packs_dir) {
        for pack in packs {
            sim.register_pack(pack);
        }
    }
    // Load chunks around (136, 136) = chunk (8, 8), safely outside SPAWN_SANCTUARY_RADIUS (64m).
    sim.ensure_chunks_around(8, 8, 2);

    // Carve a large subterranean cavern at y = 60..=67 with solid stone floor y = 59 and solid stone ceiling y = 68..=72.
    for wx in 116..=156 {
        for wz in 116..=156 {
            for wy in 58..=73 {
                let b = if wy <= 59 || wy >= 68 {
                    BLOCK_STORM_SLATE
                } else {
                    BLOCK_AIR
                };
                sim.set_block(wx, wy, wz, b);
            }
        }
    }

    sim.wild_kin.clear();
    sim.ensure_player_profile(1);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Spelunker".into(),
            pos: [136.0, 60.0, 136.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );

    // Step 80 ticks so periodic underground spawning runs multiple bursts and spawned Kin move/fly/roost.
    for _ in 0..80 {
        sim.step_single_tick();
    }

    assert!(
        sim.wild_kin.len() >= 8,
        "Expected subterranean cavern to populate >=8 cave Kin, got {}",
        sim.wild_kin.len()
    );

    let mut cave_dweller_matches = 0usize;
    for kin in &sim.wild_kin {
        assert!(
            kin.pos[1] >= 58.0 && kin.pos[1] <= 68.0,
            "Cave Kin {} ({}) must stay inside cavern Y bounds (60..=67), got pos={:?}",
            kin.name,
            kin.species_id,
            kin.pos
        );
        let is_cave_native = sim
            .pack_kin
            .get(&kin.species_id)
            .map(|def| {
                kin_is_cave_dweller(
                    &def.id,
                    &def.elements,
                    &def.preferred_biomes,
                    def.body_archetype,
                )
            })
            .unwrap_or_else(|| {
                kin_is_cave_dweller(
                    &kin.species_id,
                    std::slice::from_ref(&kin.primary_element),
                    &[],
                    kin.body_archetype,
                )
            });
        assert!(
            is_cave_native,
            "Expected cave-dwelling Kin species underground, got {} ({})",
            kin.name, kin.species_id
        );
        cave_dweller_matches += 1;
    }
    assert!(cave_dweller_matches >= 8);

    let aggressive_count = sim
        .wild_kin
        .iter()
        .filter(|k| k.disposition == KinDisposition::Aggressive)
        .count();
    assert!(
            aggressive_count <= sim.wild_kin.len() / 2,
            "Expected subterranean cavern fauna to be mostly Docile/Wary, got {aggressive_count}/{} Aggressive",
            sim.wild_kin.len()
        );

    // Step another 100 ticks and assert every cave Kin stays subterranean (never teleports to surface y > 200).
    for _ in 0..100 {
        sim.step_single_tick();
    }
    for kin in &sim.wild_kin {
        assert!(
            kin.pos[1] <= 70.0,
            "Cave Kin {} ({}) teleported out of cave roof to y={:.1} during movement!",
            kin.name,
            kin.species_id,
            kin.pos[1]
        );
    }
}

#[test]
fn mining_tier_progression_and_resource_yields_work() {
    let mut sim = SimulationEngine::new(12_345, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    chunk.set(2, 20, 2, BLOCK_COPPER_ORE);
    chunk.set(3, 20, 2, BLOCK_IRON_ORE);
    chunk.set(4, 20, 2, BLOCK_AETHERIUM_ORE);
    chunk.set(5, 20, 2, BLOCK_COAL_SEAM);
    chunk.set(6, 20, 2, BLOCK_STORM_REED);
    chunk.set(7, 20, 2, BLOCK_FROST_BERRY_BUSH);
    // Build small 3-log tree at (10, 20..=22, 10)
    chunk.set(10, 19, 10, BLOCK_MEADOW_TURF);
    chunk.set(10, 20, 10, BLOCK_TIMBER_LOG);
    chunk.set(10, 21, 10, BLOCK_TIMBER_LOG);
    chunk.set(10, 22, 10, BLOCK_TIMBER_LOG);
    chunk.set(10, 23, 10, BLOCK_LEAF_FOLIAGE);
    sim.chunks.insert((0, 0), chunk);

    sim.ensure_player_profile(1);
    sim.player_modes.insert(1, GameMode::Survival);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Miner".into(),
            pos: [6.5, 21.0, 2.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        *inv = PlayerInventory::new_empty();
        inv.selected_slot = 0;
    }

    // Bare hands cannot break Copper Ore in Survival, and emits missing-tier feedback
    assert!(sim.harvest_or_break_block(1, 2, 20, 2).is_none());
    assert_eq!(sim.get_block(2, 20, 2), BLOCK_COPPER_ORE);
    assert!(sim
        .take_player_feedback(1)
        .unwrap()
        .contains("Slate Pickaxe"));

    // Harvest wild flora by hand -> drops fibers/berries AND replantable shoots into the world
    assert!(sim.harvest_or_break_block(1, 6, 20, 2).is_some());
    assert!(sim.harvest_or_break_block(1, 7, 20, 2).is_some());
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    {
        let inv = sim.player_inventories.get(&1).unwrap();
        assert_eq!(inv.count_item("aetherwork:storm_reed_fiber"), 2);
        assert_eq!(inv.count_item("aetherwork:storm_reed_shoot"), 1);
        assert!(inv.count_item("aetherwork:frost_berry") >= 2);
        assert_eq!(inv.count_item("aetherwork:frost_berry_shoot"), 1);
    }

    // Slate Pickaxe mines Copper Ore, fails Iron Ore
    sim.players.get_mut(&1).unwrap().pos = [3.5, 21.0, 2.5];
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:slate_pickaxe".into(),
            count: 1,
        });
    }
    assert!(sim.harvest_or_break_block(1, 2, 20, 2).is_some());
    assert_eq!(sim.get_block(2, 20, 2), BLOCK_AIR);
    assert!(sim.harvest_or_break_block(1, 3, 20, 2).is_none());
    assert_eq!(sim.get_block(3, 20, 2), BLOCK_IRON_ORE);

    // Iron Pickaxe mines Iron Ore (+bonus yield because tier 3 > req 2) and Aetherium Ore
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:iron_pickaxe".into(),
            count: 1,
        });
    }
    assert!(sim.harvest_or_break_block(1, 3, 20, 2).is_some());
    assert!(sim.harvest_or_break_block(1, 4, 20, 2).is_some());
    assert!(sim.harvest_or_break_block(1, 5, 20, 2).is_some());
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    {
        let inv = sim.player_inventories.get(&1).unwrap();
        assert_eq!(inv.count_item("aetherwork:raw_copper"), 1);
        assert_eq!(inv.count_item("aetherwork:raw_iron"), 2);
        assert_eq!(inv.count_item("aetherwork:aetherium_shard"), 1);
        assert_eq!(inv.count_item("aetherwork:aether_coal"), 3);
    }

    // Equipped Axe grants bonus timber logs + sapling drops when felling trees
    sim.players.get_mut(&1).unwrap().pos = [10.5, 21.0, 10.5];
    let logs_before = sim
        .player_inventories
        .get(&1)
        .unwrap()
        .count_item("aetherwork:timber_log");
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:iron_axe".into(),
            count: 1,
        });
    }
    assert!(sim.harvest_or_break_block(1, 10, 20, 10).is_some());
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    let logs_after = sim
        .player_inventories
        .get(&1)
        .unwrap()
        .count_item("aetherwork:timber_log");
    assert_eq!(logs_after, logs_before + 3 + 2);
    assert!(
        sim.player_inventories
            .get(&1)
            .unwrap()
            .count_item("aetherwork:timber_sapling")
            >= 1
    );
}

#[test]
fn wildflowers_drop_and_replant_and_planted_saplings_grow_into_trees() {
    let mut sim = SimulationEngine::new(54_321, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    for z in 2..=12 {
        for x in 2..=12 {
            chunk.set(x, 20, z, BLOCK_MEADOW_TURF);
        }
    }
    chunk.set(5, 21, 5, BLOCK_WILDFLOWER_AETHER);
    chunk.set(6, 21, 5, BLOCK_WILDFLOWER_SUN);
    sim.chunks.insert((0, 0), chunk);

    sim.ensure_player_profile(1);
    sim.player_modes.insert(1, GameMode::Survival);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Botanist".into(),
            pos: [5.5, 22.0, 5.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        *inv = PlayerInventory::new_empty();
        inv.selected_slot = 0;
    }

    // Harvesting both wildflowers spawns drops and player picks them up
    assert!(sim.harvest_or_break_block(1, 5, 21, 5).is_some());
    assert!(sim.harvest_or_break_block(1, 6, 21, 5).is_some());
    assert!(!sim.dropped_items.is_empty());
    for _ in 0..25 {
        sim.step_dropped_items();
    }
    assert!(sim.player_inventories[&1].count_item("aetherwork:aetherbloom") >= 1);
    assert!(sim.player_inventories[&1].count_item("aetherwork:sunblossom") >= 1);

    // Plant a Cherry Sapling on meadow turf and advance growth ticks -> grows into Cherry tree
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:cherry_sapling".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    assert!(sim.place_selected_item(1, 8, 21, 8).is_some());
    assert_eq!(sim.get_block(8, 21, 8), BLOCK_CHERRY_SAPLING);
    assert_eq!(sim.planted_saplings.len(), 1);
    for _ in 0..610 {
        sim.step_planted_saplings();
    }
    assert_eq!(sim.get_block(8, 21, 8), BLOCK_TIMBER_LOG);
    assert_eq!(sim.get_block(8, 25, 8), BLOCK_TIMBER_LOG);
    assert!(
        (6..=10).any(|lx| sim.get_block(lx, 26, 8) == BLOCK_CHERRY_LEAVES),
        "grown cherry sapling should produce cherry blossom canopy"
    );
}

#[test]
fn character_species_genders_classes_modular_traits_and_abilities_work() {
    // 3 genders (Male, Female, Non-Binary)
    assert_eq!(Gender::ALL.len(), 3);
    assert_eq!(Gender::NonBinary.label(), "Non-Binary");
    assert_eq!(Gender::Male.cycle(1), Gender::Female);
    assert_eq!(Gender::Female.cycle(1), Gender::NonBinary);
    assert_eq!(Gender::NonBinary.cycle(1), Gender::Male);

    // Serde round-trip & defaults
    let def = PlayerCharacterProfile::default();
    assert_eq!(def.species, PlayerSpecies::Generic);
    assert_eq!(def.gender, Gender::NonBinary);
    let json = serde_json::to_string(&def).unwrap();
    let decoded: PlayerCharacterProfile = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, def);

    // Generic species allows any modular ear/tail/wing/hair/color customization + light glide with wings
    let mut generic = PlayerCharacterProfile::default();
    generic.ear_style = EarStyle::CatEars;
    generic.tail_style = TailStyle::FoxTail;
    generic.wing_style = WingStyle::AetherWings;
    generic.apply_species_preset(PlayerSpecies::Generic);
    assert_eq!(generic.ear_style, EarStyle::CatEars);
    assert_eq!(generic.tail_style, TailStyle::FoxTail);
    assert_eq!(generic.wing_style, WingStyle::AetherWings);
    assert!(generic.modifiers().glide_fall_cap.is_some());

    // Species innate abilities: Catkin/Bunnykin jump higher than Human, Foxkin/Squirrelkin sprint faster, Avian glides slower
    let mut human = PlayerCharacterProfile::default();
    human.apply_species_preset(PlayerSpecies::Human);
    let mut catkin = PlayerCharacterProfile::default();
    catkin.apply_species_preset(PlayerSpecies::Catkin);
    let mut foxkin = PlayerCharacterProfile::default();
    foxkin.apply_species_preset(PlayerSpecies::Foxkin);
    let mut bunny = PlayerCharacterProfile::default();
    bunny.apply_species_preset(PlayerSpecies::Bunnykin);
    let mut squirrel = PlayerCharacterProfile::default();
    squirrel.apply_species_preset(PlayerSpecies::Squirrelkin);
    let mut avian = PlayerCharacterProfile::default();
    avian.apply_species_preset(PlayerSpecies::Avian);
    let mut draconic = PlayerCharacterProfile::default();
    draconic.apply_species_preset(PlayerSpecies::Draconic);

    assert!(
        catkin.modifiers().jump_velocity_mult > human.modifiers().jump_velocity_mult,
        "Cat humanoid should jump higher than Human"
    );
    assert_eq!(bunny.ear_style, EarStyle::BunnyEars);
    assert_eq!(bunny.tail_style, TailStyle::BunnyTail);
    assert!(
        bunny.modifiers().jump_velocity_mult > catkin.modifiers().jump_velocity_mult,
        "Bunny humanoid should have the highest natural jump"
    );
    assert_eq!(squirrel.ear_style, EarStyle::SquirrelEars);
    assert_eq!(squirrel.tail_style, TailStyle::SquirrelTail);
    assert!(
        squirrel.modifiers().move_speed_mult > foxkin.modifiers().move_speed_mult
            && squirrel.modifiers().harvest_bonus_chance > human.modifiers().harvest_bonus_chance
            && squirrel.modifiers().fall_damage_mult < 0.7,
        "Squirrel humanoid should be fast, agile, and strong at foraging"
    );
    assert!(
        foxkin.modifiers().move_speed_mult > human.modifiers().move_speed_mult,
        "Fox humanoid should move faster than Human"
    );
    assert!(avian.modifiers().glide_fall_cap.is_some());
    assert!(draconic.modifiers().max_hp_bonus > human.modifiers().max_hp_bonus);
    assert!(draconic.modifiers().damage_reduction_bonus > 0.0);

    // Verify physics jump height: Catkin reaches strictly higher apex than Human from flat stone floor
    let sim_phys = SimulationEngine::new(999, TickConfig::default());
    let mut phys_sim = SimulationEngine::new(999, TickConfig::default());
    let mut floor_chunk = VoxelChunk::new_empty(0, 0);
    for z in 0..CHUNK_SIZE_Z {
        for x in 0..CHUNK_SIZE_X {
            floor_chunk.set(x, 20, z, BLOCK_STORM_SLATE);
        }
    }
    phys_sim.chunks.insert((0, 0), floor_chunk);
    drop(sim_phys);

    let measure_apex = |jump_mult: f32, glide_cap: Option<f32>| -> (f32, f32) {
        let mut p =
            crate::physics::PlayerPhysicsState::from_eye_pos([8.5, 21.0 + PLAYER_EYE_HEIGHT, 8.5]);
        p.on_ground = true;
        let mut max_y = p.feet_pos[1];
        let mut min_vy = 0.0f32;
        let mods = crate::physics::PhysicsModifiers {
            jump_velocity_mult: jump_mult,
            glide_fall_cap: glide_cap,
            ..Default::default()
        };
        for tick in 0..85 {
            let jump = tick < 2 || (glide_cap.is_some() && tick >= 20);
            p.step_with_modifiers(
                1.0 / 60.0,
                [0.0, 0.0],
                4.5,
                jump,
                false,
                true,
                mods,
                |x, y, z| phys_sim.get_block(x, y, z) != BLOCK_AIR,
                |x, y, z| is_water_block(phys_sim.get_block(x, y, z)),
            );
            if p.feet_pos[1] > max_y {
                max_y = p.feet_pos[1];
            }
            if p.vel[1] < min_vy {
                min_vy = p.vel[1];
            }
        }
        (max_y, min_vy)
    };
    let (human_apex, human_min_vy) = measure_apex(human.modifiers().jump_velocity_mult, None);
    let (catkin_apex, _) = measure_apex(catkin.modifiers().jump_velocity_mult, None);
    let (_, avian_min_vy) = measure_apex(
        avian.modifiers().jump_velocity_mult,
        avian.modifiers().glide_fall_cap,
    );
    assert!(
        catkin_apex > human_apex + 0.5,
        "Catkin jump apex ({catkin_apex:.2}) must exceed Human ({human_apex:.2})"
    );
    assert!(
            avian_min_vy >= -4.25 && avian_min_vy > human_min_vy,
            "Avian glide should cap fall speed around -4.2 (got {avian_min_vy:.2} vs human {human_min_vy:.2})"
        );

    // Class bonuses & starter kit in SimulationEngine
    let mut sim = SimulationEngine::new(7777, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_modes.insert(1, GameMode::Survival);
    let mut mage_drake = PlayerCharacterProfile::default();
    mage_drake.gender = Gender::Female;
    mage_drake.apply_species_preset(PlayerSpecies::Draconic);
    mage_drake.apply_class_preset(PlayerClass::Vanguard);
    let msg = sim.set_player_character(1, mage_drake.clone(), true);
    assert!(msg.contains("Vanguard"));
    assert!(sim.player_health_state(1).max_hp >= 159.0);
    assert!(
        sim.player_inventories
            .get(&1)
            .unwrap()
            .count_item("aetherwork:copper_sword")
            >= 1
    );

    // Healer passive HP regen restores HP across ticks
    let mut healer = PlayerCharacterProfile::default();
    healer.apply_class_preset(PlayerClass::Healer);
    sim.set_player_character(1, healer, false);
    if let Some(h) = sim.player_health.get_mut(&1) {
        h.hp = 50.0;
    }
    for _ in 0..40 {
        sim.step_single_tick();
    }
    assert!(
        sim.player_health_state(1).hp > 51.0,
        "Healer class should passively regenerate HP"
    );
}

#[test]
fn kin_footprint_grounding_prevents_slope_clipping_and_cliff_tunneling() {
    let mut sim = SimulationEngine::new_with_config(42_026, 0, TickConfig::default());
    sim.ensure_chunk(0, 0);
    let base_y = FLAT_WORLD_SURFACE_Y;
    // Build a 1-block step at x = 10 and keep x = 11 at base_y
    sim.set_block(10, base_y + 1, 5, BLOCK_STORM_SLATE);
    // Build a sheer 4-block wall at x = 13
    for dy in 1..=4 {
        sim.set_block(13, base_y + dy, 5, BLOCK_STORM_SLATE);
    }

    let biomes = builtin_biomes();
    // Position x = 10.75 is inside block 10 (NOT block 11): Kin must stand on top of the step!
    let (gy, is_w) = sim
        .find_kin_footprint_ground_y(10.75, (base_y + 2) as f32, 5.5, 1.0, biomes)
        .expect("step should be walkable");
    assert!(!is_w);
    assert_eq!(
        gy,
        base_y + 2,
        "Kin at x=10.75 must stand on block 10's top (y={}) rather than sinking to block 11",
        base_y + 2
    );

    // Position x = 12.85 has its right footprint corner inside the 4-block wall at x = 13: blocked!
    let blocked = sim.find_kin_footprint_ground_y(12.85, (base_y + 1) as f32, 5.5, 1.0, biomes);
    assert!(
        blocked.is_none(),
        "Kin footprint overlapping a 4-block sheer cliff should be rejected"
    );
}

#[test]
fn battle_protection_blocks_other_aggressive_wild_kin_attacks() {
    let mut sim = SimulationEngine::new(9012, TickConfig::default());
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Trainer".into(),
            pos: [120.0, 265.0, 120.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.ensure_player_profile(1);

    // Two wild Kin right next to the player: #1001 in battle, #1002 aggressive bystander
    sim.wild_kin.push(WildKinEntity {
        id: 1001,
        species_id: "aetherwork:cinderkit".into(),
        name: "Cinderkit".into(),
        primary_element: "Ember".into(),
        secondary_element: None,
        dex_number: 4,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Wary,
        aggression_tendency: 0.2,
        body_archetype: KinBodyArchetype::Quadruped,
        size_scale: 0.9,
        attack_damage: 8.0,
        attack_cooldown_ticks: 0,
        level: 4,
        pos: [122.0, 263.4, 120.0],
        yaw: 0.0,
        hp: 25,
        max_hp: 25,
        behavior: KinBehavior::Walking,
        behavior_ticks: 40,
    });
    sim.wild_kin.push(WildKinEntity {
        id: 1002,
        species_id: "aetherwork:dusk_fang".into(),
        name: "Dusk Fang".into(),
        primary_element: "Shadow".into(),
        secondary_element: None,
        dex_number: 18,
        rarity: KinRarity::Uncommon,
        disposition: KinDisposition::Aggressive,
        aggression_tendency: 0.9,
        body_archetype: KinBodyArchetype::Quadruped,
        size_scale: 1.2,
        attack_damage: 18.0,
        attack_cooldown_ticks: 0,
        level: 8,
        pos: [120.5, 263.4, 120.5],
        yaw: 0.0,
        hp: 40,
        max_hp: 40,
        behavior: KinBehavior::Stalking,
        behavior_ticks: 40,
    });

    let hp_before = sim.player_health_state(1).hp;
    sim.start_encounter(1, 1001).expect("battle starts");

    for _ in 0..40 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.player_health_state(1).hp,
        hp_before,
        "Other aggressive wild Kin must not damage a player during an active battle"
    );
}

#[test]
fn partner_kin_defends_forages_and_supports_riding_modes() {
    let mut sim = SimulationEngine::new(9013, TickConfig::default());
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Rider".into(),
            pos: [120.0, 265.0, 120.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.ensure_player_profile(1);

    // Starter Cinderkit is small -> not rideable
    assert!(sim.toggle_mount_partner(1).is_err());

    // Petting boosts friendliness
    let f0 = sim.active_partner_kin_instance(1).unwrap().friendliness;
    let msg = sim.interact_partner(1).expect("pet partner");
    assert!(msg.contains("Petted"));
    assert!(sim.active_partner_kin_instance(1).unwrap().friendliness > f0);

    // Add a large flying Draconic Kin and a large Aquatic diving Kin to roster
    let mut dragon = KinInstance::starter_default(5001);
    dragon.species_id = "aetherwork:sky_drake".into();
    dragon.name = "Sky Drake".into();
    dragon.body_archetype = KinBodyArchetype::Draconic;
    dragon.size_scale = 1.55;
    dragon.nature = KinNature::Brave;
    dragon.friendliness = 75;
    assert_eq!(dragon.ride_capability(), KinRideCapability::Fly);

    let mut leviathan = KinInstance::starter_default(5002);
    leviathan.species_id = "aetherwork:glacier_plesio".into();
    leviathan.name = "Glacier Plesio".into();
    leviathan.elements = vec!["Tide".into(), "Frost".into()];
    leviathan.body_archetype = KinBodyArchetype::Aquatic;
    leviathan.size_scale = 1.48;
    assert_eq!(leviathan.ride_capability(), KinRideCapability::SwimDive);

    sim.player_rosters.get_mut(&1).unwrap().push(dragon);
    sim.player_rosters.get_mut(&1).unwrap().push(leviathan);

    // Switch active partner to the large flying Dragon and mount it!
    sim.set_active_partner(1, 1).expect("set dragon active");
    let (cap, _) = sim.toggle_mount_partner(1).expect("mount dragon");
    assert_eq!(cap, Some(KinRideCapability::Fly));

    // Verify Survival flight works while mounted on a flying Kin
    let mut phys = crate::physics::PlayerPhysicsState::from_eye_pos([0.5, 25.0, 0.5]);
    phys.on_ground = true;
    let fly_mods = crate::physics::PhysicsModifiers {
        mount_capability: KinRideCapability::Fly,
        ..Default::default()
    };
    let y0 = phys.feet_pos[1];
    for _ in 0..20 {
        phys.step_with_modifiers(
            1.0 / 30.0,
            [1.0, 0.0],
            5.0,
            true,
            false,
            true,
            fly_mods,
            |_, _, _| false,
            |_, _, _| false,
        );
    }
    assert!(
        phys.feet_pos[1] > y0 + 2.0,
        "Flying mount should ascend in Survival mode"
    );

    // Verify underwater diving works on a SwimDive mount
    let mut dive_phys = crate::physics::PlayerPhysicsState::from_eye_pos([0.5, 25.0, 0.5]);
    let dive_mods = crate::physics::PhysicsModifiers {
        mount_capability: KinRideCapability::SwimDive,
        ..Default::default()
    };
    let dy0 = dive_phys.feet_pos[1];
    for _ in 0..20 {
        dive_phys.step_with_modifiers(
            1.0 / 30.0,
            [1.0, 0.0],
            5.0,
            false,
            true,
            true,
            dive_mods,
            |_, _, _| false,
            |_, _, _| true,
        );
    }
    assert!(
        dive_phys.feet_pos[1] < dy0 - 2.0,
        "SwimDive mount should dive smoothly underwater"
    );
}

#[test]
fn placing_block_replaces_water_source_and_drains_flow() {
    let mut sim = SimulationEngine::new(42, TickConfig::default());
    sim.ensure_chunk(0, 0);
    sim.ensure_player_profile(1);
    sim.set_block(5, 30, 5, BLOCK_WATER);
    assert_eq!(sim.get_block(5, 30, 5), BLOCK_WATER);
    let inv = sim.player_inventories.get_mut(&1).unwrap();
    inv.add_item("aetherwork:brass_casing", 4);
    inv.selected_slot = 0; // Brass Casing
    assert!(sim.place_selected_item(1, 5, 30, 5).is_some());
    assert_eq!(sim.get_block(5, 30, 5), BLOCK_BRASS_CASING);
}

#[test]
fn partner_kin_stays_still_when_player_only_rotates_camera() {
    let mut sim = SimulationEngine::new(42, TickConfig::default());
    sim.ensure_chunk(0, 0);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Pioneer".into(),
            pos: [0.0, 260.0, 0.0],
            yaw: 0.0,
            pitch: 0.0,
            character: Default::default(),
        },
    );
    sim.ensure_player_profile(1);
    for _ in 0..80 {
        sim.tick_partner_kin();
    }
    let settled = sim.partner_kin.get(&1).expect("partner summoned");
    let settled_pos = settled.pos;
    assert_ne!(settled.action_state, PartnerActionState::Following);

    for yaw in [0.5_f32, 1.4, -2.1, 3.0, -0.8] {
        sim.players.get_mut(&1).unwrap().yaw = yaw;
        for _ in 0..10 {
            sim.tick_partner_kin();
        }
        let pos_after = sim.partner_kin.get(&1).expect("partner summoned").pos;
        assert!(
                (pos_after[0] - settled_pos[0]).abs() < 1e-4
                    && (pos_after[2] - settled_pos[2]).abs() < 1e-4,
                "partner kin moved on camera rotation yaw={yaw}: before={settled_pos:?} after={pos_after:?}"
            );
    }

    // Moving 3.5 blocks away should promptly trigger follow movement toward the player
    sim.players.get_mut(&1).unwrap().pos = [3.5, 260.0, 0.0];
    sim.tick_partner_kin();
    let moved = sim.partner_kin.get(&1).unwrap();
    let moved_pos = moved.pos;
    let move_dx = moved_pos[0] - settled_pos[0];
    let move_dz = moved_pos[2] - settled_pos[2];
    assert!(
            move_dx > 0.1,
            "partner kin should promptly follow when player moves away: before={settled_pos:?} after={moved_pos:?}"
        );
    // Verify partner faces along its movement vector (cos(yaw) ~ dx, sin(yaw) ~ dz)
    let fwd_dot = moved.yaw.cos() * move_dx + moved.yaw.sin() * move_dz;
    assert!(
            fwd_dot > 0.0,
            "partner kin should face direction of travel, not sideways: yaw={} delta=({move_dx},{move_dz})",
            moved.yaw
        );

    for id in [
        "aetherwork:aetherbloom",
        "aetherwork:sun_wheat_sheaf",
        "aetherwork:frost_berry",
        "aetherwork:raw_copper",
        "aetherwork:raw_iron",
        "aetherwork:aether_crystal",
        "aetherwork:aether_orb",
    ] {
        assert_ne!(
            sim.resolve_item_short_code(id),
            "ITM",
            "forage item {id} should resolve to a catalog item, not fallback ITM"
        );
    }
}

#[test]
fn roster_reorder_and_augment_toggle_work() {
    let mut sim = SimulationEngine::new(42, TickConfig::default());
    sim.ensure_player_profile(1);
    let mut second = KinInstance::starter_default(9002);
    second.name = "Aquafin".into();
    second.species_id = "aetherwork:aquafin".into();
    sim.player_rosters.get_mut(&1).unwrap().push(second);

    // Activate then deactivate outpost augmentation
    let (on, _) = sim.toggle_kin_augment(1, 0).expect("activate augment");
    assert!(on);
    assert_eq!(sim.active_kin_augments.len(), 1);
    let (off, _) = sim.toggle_kin_augment(1, 0).expect("deactivate augment");
    assert!(!off);
    assert!(sim.active_kin_augments.is_empty());

    // Reorder party slots 0 <-> 1 and verify active partner index follows slot 0 -> 1
    assert_eq!(
        sim.player_partner_roster_idx.get(&1).copied().unwrap_or(0),
        0
    );
    let first_uid = sim.player_rosters[&1][0].uid;
    let second_uid = sim.player_rosters[&1][1].uid;
    sim.swap_kin_roster_slots(1, 0, 1)
        .expect("swap roster slots");
    assert_eq!(sim.player_rosters[&1][0].uid, second_uid);
    assert_eq!(sim.player_rosters[&1][1].uid, first_uid);
    assert_eq!(
        sim.player_partner_roster_idx.get(&1).copied().unwrap_or(0),
        1
    );
}

#[test]
fn chest_storage_tiers_preserve_items_across_upgrades() {
    let mut sim = SimulationEngine::new(42, TickConfig::default());
    sim.ensure_player_profile(1);
    let pos = BlockPos { x: 4, y: 266, z: 4 };
    sim.set_block(pos.x, pos.y, pos.z, BLOCK_CHEST_WOOD);
    assert_eq!(sim.chests.len(), 1);
    assert_eq!(sim.chests[0].tier, ChestTier::Wood);
    assert_eq!(sim.chests[0].slots.len(), 48);

    // Place an item in slot 0 and slot 47.
    sim.chests[0].slots[0] = Some(ItemStack {
        item_id: "aetherwork:aether_crystal".into(),
        count: 12,
    });
    sim.chests[0].slots[47] = Some(ItemStack {
        item_id: "aetherwork:timber_plank".into(),
        count: 8,
    });

    // Give player 4 copper ingots and upgrade Wood -> Copper.
    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:copper_ingot", 4);
    let next = sim.upgrade_chest_at(1, pos).expect("upgrade to copper");
    assert_eq!(next, ChestTier::Copper);
    assert_eq!(sim.get_block(pos.x, pos.y, pos.z), BLOCK_CHEST_COPPER);
    assert_eq!(sim.chests[0].slots.len(), 64);
    assert_eq!(sim.chests[0].slots[0].as_ref().map(|s| s.count), Some(12));
    assert_eq!(sim.chests[0].slots[47].as_ref().map(|s| s.count), Some(8));
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:copper_ingot"),
        0
    );
}

#[test]
fn placed_benches_and_chests_face_toward_player() {
    let mut sim = SimulationEngine::new(42, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .insert(1, PlayerInventory::starter_kit());
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Tester".into(),
            pos: [10.5, 267.6, 14.5], // South (+Z) of target (10, 266, 10) -> facing 0
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    for (idx, (item_id, expected_pos)) in [
        (
            "aetherwork:workbench",
            BlockPos {
                x: 10,
                y: 266,
                z: 10,
            },
        ),
        (
            "aetherwork:millstone",
            BlockPos {
                x: 10,
                y: 266,
                z: 10,
            },
        ),
        (
            "aetherwork:loom",
            BlockPos {
                x: 10,
                y: 266,
                z: 10,
            },
        ),
        (
            "aetherwork:mixer_vat",
            BlockPos {
                x: 10,
                y: 266,
                z: 10,
            },
        ),
        (
            "aetherwork:arc_furnace",
            BlockPos {
                x: 10,
                y: 266,
                z: 10,
            },
        ),
        (
            "aetherwork:wood_chest",
            BlockPos {
                x: 10,
                y: 266,
                z: 10,
            },
        ),
    ]
    .into_iter()
    .enumerate()
    {
        // Rotate player around the 4 cardinal sides of (10, 266, 10)
        let (p_pos, exp_facing) = match idx % 4 {
            0 => ([10.5, 267.6, 14.5], 0u8), // +Z
            1 => ([6.5, 267.6, 10.5], 1u8),  // -X
            2 => ([10.5, 267.6, 6.5], 2u8),  // -Z
            _ => ([14.5, 267.6, 10.5], 3u8), // +X
        };
        sim.players.get_mut(&1).unwrap().pos = p_pos;
        sim.set_block(expected_pos.x, expected_pos.y, expected_pos.z, BLOCK_AIR);
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: item_id.into(),
            count: 1,
        });
        inv.selected_slot = 0;
        sim.place_selected_item(1, expected_pos.x, expected_pos.y, expected_pos.z)
            .expect("place station/chest");
        assert_eq!(
            sim.block_facings.get(&expected_pos).copied(),
            Some(exp_facing)
        );
    }
}

#[test]
fn machine_spatial_index_tracks_multiblock_footprints_and_pipe_ports() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // 1. Place a 2×2×2 MultiblockBoiler at (2..=3, 20..=21, 2..=3) with controller at (2, 20, 2).
    for y in 20..=21 {
        for z in 2..=3 {
            for x in 2..=3 {
                let b = if (x, y, z) == (2, 20, 2) {
                    BLOCK_MULTIBLOCK_BOILER
                } else {
                    BLOCK_BOILER_CASING
                };
                sim.set_block(x, y, z, b);
            }
        }
    }
    sim.recompute_all_multiblock_boilers();
    assert_eq!(sim.multiblock_boilers.len(), 1);
    for y in 20..=21 {
        for z in 2..=3 {
            for x in 2..=3 {
                let fp = BlockPos { x, y, z };
                assert_eq!(
                    sim.machine_index.find(fp, MachineKind::MultiblockBoiler),
                    Some(0),
                    "boiler footprint cell {fp:?} must be indexed"
                );
            }
        }
    }

    // 2. Place a 2×2×2 T2 SteamTurbine at (8, 20, 2) (axis Z default) and a T2 KineticDynamo at (8, 20, 8).
    sim.set_block(8, 20, 2, BLOCK_STEAM_TURBINE_T2);
    sim.set_block(8, 20, 8, BLOCK_KINETIC_DYNAMO_T2);
    assert_eq!(sim.steam_turbines.len(), 1);
    assert_eq!(sim.dynamos.len(), 1);
    let turb_fp = sim.steam_turbines[0].footprint_blocks();
    let dyn_fp = sim.dynamos[0].footprint_blocks();
    assert_eq!(turb_fp.len(), 8);
    assert_eq!(dyn_fp.len(), 8);
    for fp in &turb_fp {
        assert_eq!(
            sim.machine_index.find(*fp, MachineKind::SteamTurbine),
            Some(0)
        );
    }
    for fp in &dyn_fp {
        assert_eq!(sim.machine_index.find(*fp, MachineKind::Dynamo), Some(0));
    }

    // 3. Place a brass pipe and verify port gating via pipe_connects_to_neighbor.
    let valid_boiler_water = BlockPos { x: 1, y: 20, z: 3 };
    let invalid_boiler_side = BlockPos { x: 1, y: 20, z: 2 };
    sim.set_block(
        valid_boiler_water.x,
        valid_boiler_water.y,
        valid_boiler_water.z,
        BLOCK_PIPE_BRASS,
    );
    sim.set_block(
        invalid_boiler_side.x,
        invalid_boiler_side.y,
        invalid_boiler_side.z,
        BLOCK_PIPE_BRASS,
    );
    assert!(sim.pipe_connects_to_neighbor(valid_boiler_water, BlockPos { x: 2, y: 20, z: 3 }));
    assert!(!sim.pipe_connects_to_neighbor(invalid_boiler_side, BlockPos { x: 2, y: 20, z: 2 }));

    // T2 turbine (default axis Z) accepts side steam on ±X, not on axial ±Z faces.
    let turb_side = BlockPos { x: 7, y: 20, z: 2 };
    let turb_axial = BlockPos { x: 8, y: 20, z: 1 };
    sim.set_block(turb_side.x, turb_side.y, turb_side.z, BLOCK_PIPE_BRASS);
    sim.set_block(turb_axial.x, turb_axial.y, turb_axial.z, BLOCK_PIPE_BRASS);
    assert!(sim.pipe_connects_to_neighbor(turb_side, BlockPos { x: 8, y: 20, z: 2 }));
    assert!(!sim.pipe_connects_to_neighbor(turb_axial, BlockPos { x: 8, y: 20, z: 2 }));

    // 4. Breaking any secondary block of the T2 turbine clears all 8 cells from the spatial index.
    let secondary = turb_fp[7];
    assert_ne!(secondary, sim.steam_turbines[0].pos);
    sim.set_block(secondary.x, secondary.y, secondary.z, BLOCK_AIR);
    assert!(sim.steam_turbines.is_empty());
    for fp in &turb_fp {
        assert_eq!(sim.machine_index.find(*fp, MachineKind::SteamTurbine), None);
    }
}

#[test]
fn available_recipes_merges_pack_recipes_with_builtins() {
    let mut sim = SimulationEngine::new_with_config(101, 256, TickConfig::default());
    let base_count = sim.available_recipes_count();
    assert!(
        base_count > 100,
        "expected built-in recipe catalog, got {base_count}"
    );
    assert!(sim
        .available_recipes_slice()
        .iter()
        .any(|r| r.id == "aetherwork:craft_brass_pipe"));

    let mut custom = sim.available_recipes_slice()[0].clone();
    let override_id = custom.id.clone();
    custom.duration_ticks = 777;
    let mut brand_new = custom.clone();
    brand_new.id = "aetherwork:test_only_recipe".to_string();

    sim.register_pack(content_loader::LoadedPack {
        root_dir: std::path::PathBuf::new(),
        manifest: None,
        items: Vec::new(),
        biomes: Vec::new(),
        kin: Vec::new(),
        moves: Vec::new(),
        blocks: Vec::new(),
        recipes: vec![custom, brand_new],
        crops: Vec::new(),
        seasons: Vec::new(),
        dynamos: Vec::new(),
        force_fields: Vec::new(),
        kin_augments: Vec::new(),
        models: HashMap::new(),
        model_bindings: Vec::new(),
        title_scene: None,
    });

    assert_eq!(sim.available_recipes_count(), base_count + 1);
    assert!(
        sim.available_recipes_slice()
            .iter()
            .any(|r| r.id == "aetherwork:craft_brass_pipe"),
        "registering a pack must not wipe built-in recipes"
    );
    assert_eq!(
        sim.available_recipes_slice()
            .iter()
            .find(|r| r.id == override_id)
            .unwrap()
            .duration_ticks,
        777
    );
    assert!(sim
        .available_recipes_slice()
        .iter()
        .any(|r| r.id == "aetherwork:test_only_recipe"));
}

#[test]
fn lava_and_magma_damage_uses_feet_not_eye_position() {
    let mut sim = SimulationEngine::new_with_config(202, 256, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    chunk.fill_section_uniform(0, BLOCK_STORM_SLATE);
    for z in 0..16 {
        for x in 0..16 {
            chunk.set(x, 20, z, BLOCK_STORM_SLATE);
        }
    }
    chunk.set(4, 21, 4, BLOCK_LAVA);
    chunk.set(6, 20, 6, BLOCK_MAGMA_CRUST);
    chunk.set(8, 23, 8, BLOCK_LAVA);
    sim.chunks.insert((0, 0), chunk);

    let pid = 1u64;
    sim.ensure_player_profile(pid);
    sim.player_modes.insert(pid, GameMode::Survival);
    sim.players.insert(
        pid,
        RemotePlayerState {
            id: pid,
            name: "Tester".into(),
            pos: [4.5, 21.0 + PLAYER_EYE_HEIGHT, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    let hp0 = sim.player_health_state(pid).hp;
    for _ in 0..12 {
        sim.step_single_tick();
    }
    assert!(
        sim.player_health_state(pid).hp < hp0,
        "standing in 1-deep lava must deal damage using feet position"
    );

    // Reset HP and move onto magma crust (floor at y=20, feet at y=21.0)
    sim.player_health.get_mut(&pid).unwrap().hp = hp0;
    sim.player_health.get_mut(&pid).unwrap().invuln_ticks = 0;
    sim.players.get_mut(&pid).unwrap().pos = [6.5, 21.0 + PLAYER_EYE_HEIGHT, 6.5];
    for _ in 0..25 {
        sim.step_single_tick();
    }
    assert!(
        sim.player_health_state(pid).hp < hp0,
        "standing on magma crust must deal scorch damage"
    );

    // Reset HP and stand underneath lava at y=23 (head top is below y=23) -> 0 damage
    sim.player_health.get_mut(&pid).unwrap().hp = hp0;
    sim.player_health.get_mut(&pid).unwrap().invuln_ticks = 0;
    sim.players.get_mut(&pid).unwrap().pos = [8.5, 21.0 + PLAYER_EYE_HEIGHT, 8.5];
    for _ in 0..25 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.player_health_state(pid).hp,
        hp0,
        "lava above head must not burn player"
    );
}

#[test]
fn t2_dynamo_anchor_break_clears_all_footprint_and_far_axle() {
    let mut sim = SimulationEngine::new_with_config(303, 256, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.set_block(4, 20, 4, BLOCK_KINETIC_DYNAMO_T2);
    assert_eq!(sim.dynamos.len(), 1);
    let fp = sim.dynamos[0].footprint_blocks();
    let far = sim.dynamos[0].far_axle_pos();
    assert_eq!(fp.len(), 8);
    assert!(sim.kinetic_graph.nodes.contains_key(&(far.x, far.y, far.z)));

    // Break the ANCHOR block (4, 20, 4) directly.
    sim.set_block(4, 20, 4, BLOCK_AIR);
    assert!(sim.dynamos.is_empty());
    assert!(!sim.kinetic_graph.nodes.contains_key(&(far.x, far.y, far.z)));
    for p in fp {
        assert_eq!(sim.get_block(p.x, p.y, p.z), BLOCK_AIR);
    }
}

#[test]
fn mechanical_belt_span_break_clears_intermediates_without_duping() {
    let mut sim = SimulationEngine::new_with_config(404, 256, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.set_block(2, 20, 2, BLOCK_MECHANICAL_BELT);
    sim.set_block(6, 20, 2, BLOCK_MECHANICAL_BELT);
    assert_eq!(sim.mechanical_belts.len(), 1);
    for x in 3..=5 {
        assert_eq!(sim.get_block(x, 20, 2), BLOCK_MECHANICAL_BELT);
    }

    // Breaking an intermediate segment must NOT drop a free belt item and must clear siblings.
    let pid = 1u64;
    sim.ensure_player_profile(pid);
    sim.player_modes.insert(pid, GameMode::Survival);
    sim.dropped_items.clear();
    sim.harvest_or_break_block(pid, 4, 20, 2);
    assert!(sim.mechanical_belts.is_empty());
    for x in 3..=5 {
        assert_eq!(sim.get_block(x, 20, 2), BLOCK_AIR);
    }
    assert!(
        sim.dropped_items.is_empty(),
        "breaking an auto-filled intermediate belt segment must not dupe a belt item"
    );
}

#[test]
fn multiblock_boiler_2x2x2_top_steam_and_exhaust_ports_are_disjoint() {
    let mut sim = SimulationEngine::new_with_config(505, 256, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    for dy in 0..2 {
        for dz in 0..2 {
            for dx in 0..2 {
                let bid = if dx == 0 && dy == 0 && dz == 0 {
                    BLOCK_MULTIBLOCK_BOILER
                } else {
                    BLOCK_BOILER_CASING
                };
                sim.set_block(2 + dx, 20 + dy, 2 + dz, bid);
            }
        }
    }
    let mb = &sim.multiblock_boilers[0];
    assert!(mb.is_valid_structure());
    let top_steam = mb.top_steam_port_block();
    let top_steam_nb = BlockPos {
        x: top_steam.x,
        y: top_steam.y + 1,
        z: top_steam.z,
    };
    assert!(mb.is_steam_port_neighbor(top_steam_nb));
    assert!(!mb.is_exhaust_port_neighbor(top_steam_nb));
    let exhaust_top_nb = BlockPos {
        x: mb.min_corner.x,
        y: mb.max_corner.y + 1,
        z: mb.min_corner.z,
    };
    assert!(mb.is_exhaust_port_neighbor(exhaust_top_nb));
    assert!(!mb.is_steam_port_neighbor(exhaust_top_nb));
}

#[test]
fn chest_break_via_set_block_drops_all_contents() {
    let mut sim = SimulationEngine::new_with_config(606, 256, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let pos = BlockPos { x: 4, y: 20, z: 4 };
    sim.set_block(pos.x, pos.y, pos.z, BLOCK_CHEST_WOOD);
    {
        let chest = sim.chests.iter_mut().find(|c| c.pos == pos).unwrap();
        chest.insert_stack(ItemStack {
            item_id: "aetherwork:brass_ingot".into(),
            count: 12,
        });
    }
    sim.dropped_items.clear();
    sim.set_block(pos.x, pos.y, pos.z, BLOCK_AIR);
    assert!(sim.chests.is_empty());
    assert_eq!(sim.dropped_items.len(), 1);
    assert_eq!(sim.dropped_items[0].item_id, "aetherwork:brass_ingot");
    assert_eq!(sim.dropped_items[0].count, 12);
}

#[test]
fn worldgen_distant_coordinates_do_not_overflow_i32() {
    let biomes = default_biomes();
    let chunk = generate_chunk_with_biomes_and_ceiling(42, 256, 3000, 3000, &biomes);
    assert!(!chunk.modified);
    let _ = sample_river_at_with_ceiling(42, 256, 50_000, 50_000);
}

#[test]
fn lava_above_water_turns_water_to_storm_slate_even_over_ice() {
    let mut sim = SimulationEngine::new_with_config(701, 256, TickConfig::default());
    let mut chunk = VoxelChunk::new_empty(0, 0);
    chunk.fill_section_uniform(0, BLOCK_STORM_SLATE);
    // Boxed water cell at (5, 20, 5) with lava directly above at (5, 21, 5)
    for x in 4..=6 {
        for z in 4..=6 {
            chunk.set(x, 20, z, BLOCK_STORM_SLATE);
            chunk.set(x, 21, z, BLOCK_STORM_SLATE);
        }
    }
    chunk.set(5, 20, 5, BLOCK_WATER);
    chunk.set(5, 21, 5, BLOCK_LAVA);
    // Second test: water source directly below lava source after ice melts
    chunk.set(9, 20, 5, BLOCK_ICE);
    chunk.set(9, 21, 5, BLOCK_LAVA);
    sim.chunks.insert((0, 0), chunk);
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    for _ in 0..16 {
        sim.step_single_tick();
    }
    assert_eq!(
        sim.get_block(5, 20, 5),
        BLOCK_STORM_SLATE,
        "lava directly above water must turn water into Storm Slate"
    );
    assert_eq!(
        sim.get_block(5, 21, 5),
        BLOCK_LAVA,
        "water directly below lava must not cool lava above it into Obsidian/Basalt"
    );
}

#[test]
fn falling_water_fans_out_over_snow_and_chunk_border_source_activates() {
    let mut sim = SimulationEngine::new_with_config(702, 256, TickConfig::default());
    let mut c0 = VoxelChunk::new_empty(0, 0);
    let mut c1 = VoxelChunk::new_empty(1, 0);
    c0.fill_section_uniform(0, BLOCK_STORM_SLATE);
    c1.fill_section_uniform(0, BLOCK_STORM_SLATE);
    for x in 0..16 {
        for z in 0..16 {
            c0.set(x, 19, z, BLOCK_STORM_SLATE);
            c1.set(x, 19, z, BLOCK_STORM_SLATE);
        }
    }
    // Falling water column from (5, 22, 5) landing on non-collidable snow at (5, 20, 5)
    c0.set(5, 20, 5, BLOCK_SNOW_LAYER);
    c0.set(5, 22, 5, BLOCK_WATER);
    // Source water at east edge of chunk 0 facing air over solid floor in chunk 1
    c0.set(15, 20, 10, BLOCK_WATER);
    sim.chunks.insert((0, 0), c0);
    sim.chunks.insert((1, 0), c1);
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    sim.enqueue_unstable_fluids_in_chunk(1, 0);
    for _ in 0..16 {
        sim.step_single_tick();
    }
    assert!(
        is_water_block(sim.get_block(5, 21, 5)),
        "falling water should reach y=21 above snow"
    );
    assert!(
        is_water_block(sim.get_block(6, 21, 5)) || is_water_block(sim.get_block(4, 21, 5)),
        "water landing on non-collidable snow must fan out horizontally instead of stalling"
    );
    assert!(
        is_water_block(sim.get_block(16, 20, 10)),
        "source water at chunk border facing air over solid floor must flow into adjacent chunk"
    );
}

#[test]
fn ores_stamp_into_uniform_stone_sections_and_volcano_cone_is_smooth() {
    // Flat world (ceiling = 0) previously had zero deep ores because subterranean sections were Uniform.
    let biomes = default_biomes();
    let mut found_ore = false;
    'outer: for cz in 1..=6 {
        for cx in 1..=6 {
            let ch = generate_chunk_with_biomes_and_ceiling(999, 0, cx, cz, &biomes);
            for sy in 1..=6 {
                if let Some(ChunkSection::Dense(d)) = ch.section(sy) {
                    if d.iter().any(|&b| is_ore_block(b)) {
                        found_ore = true;
                        break 'outer;
                    }
                }
            }
        }
    }
    assert!(found_ore, "uniform stone sections must receive ore veins");

    // Verify volcano slope has no huge vertical cliff step across t=0.75.
    let mut checked = false;
    'vol: for rz in -4..=4 {
        for rx in -4..=4 {
            if let Some(site) = crate::volcano::volcano_in_region(12345, 2000, rx, rz) {
                let y_lo = crate::volcano::sample_volcano_column(
                    12345,
                    2000,
                    site.center_x + site.crater_radius + 8,
                    site.center_z,
                    site.base_y,
                );
                let mut prev: Option<i32> = None;
                for r in (site.crater_radius + 1)..=site.base_radius {
                    if let Some(s) = crate::volcano::sample_volcano_column(
                        12345,
                        2000,
                        site.center_x + r,
                        site.center_z,
                        site.base_y,
                    ) {
                        if let Some(p) = prev {
                            assert!(
                                (s.delta_y - p).abs() <= 6,
                                "volcano slope jumped by {} blocks at r={} (top-hat discontinuity)",
                                (s.delta_y - p).abs(),
                                r
                            );
                        }
                        prev = Some(s.delta_y);
                    }
                }
                let _ = y_lo;
                checked = true;
                break 'vol;
            }
        }
    }
    assert!(
        checked,
        "expected at least one volcano site within search range"
    );
}

#[test]
fn opaque_lava_and_oil_block_skylight_and_crushing_mill_not_fluid_net() {
    assert_eq!(FLUID_LAVA.light_attenuation, 15);
    assert_eq!(FLUID_CRUDE_OIL.light_attenuation, 15);
    assert_eq!(block_def(BLOCK_LAVA).light_attenuation, 15);
    assert_eq!(block_def(BLOCK_CRUDE_OIL).light_attenuation, 15);
    assert_eq!(block_def(BLOCK_BOILER_CASING).light_attenuation, 15);
    assert_eq!(block_def(BLOCK_REFRACTORY_BRICK).light_attenuation, 15);
    assert!(!is_fluid_network_block(BLOCK_CRUSHING_MILL));
    assert!(!is_fluid_network_block(BLOCK_CRUCIBLE_SPOUT));
}

#[test]
fn phase_2b_crafting_wrench_station_access_and_unstackables() {
    let recipes = default_recipes();
    let wrench = recipes
        .iter()
        .find(|r| r.id == "aetherwork:craft_wrench")
        .expect("craft_wrench recipe missing");
    assert_eq!(wrench.machine_id, "aetherwork:field_bench");

    let mut grid: [Option<ItemStack>; CRAFT_GRID_SLOTS] = std::array::from_fn(|_| None);
    grid[0] = Some(ItemStack {
        item_id: "aetherwork:brass_ingot".into(),
        count: 1,
    });
    grid[2] = Some(ItemStack {
        item_id: "aetherwork:brass_ingot".into(),
        count: 1,
    });
    grid[4] = Some(ItemStack {
        item_id: "aetherwork:brass_gear".into(),
        count: 1,
    });
    grid[7] = Some(ItemStack {
        item_id: "aetherwork:iron_ingot".into(),
        count: 1,
    });
    let matched = match_crafting_grid(&grid, &recipes, StationAccess::with_bench())
        .expect("wrench shaped pattern should match");
    assert_eq!(matched.recipe.id, "aetherwork:craft_wrench");
    assert!(matched.station_ok);

    let bench = StationAccess::with_bench();
    assert!(!bench.allows_machine_id("aetherwork:mechanical_press"));
    assert!(!bench.allows_machine_id("aetherwork:casting_table"));
    assert!(!bench.allows_machine_id("aetherwork:crushing_mill"));
    assert!(!bench.allows_machine_id("aetherwork:distillation_still"));
    assert!(StationAccess::missing_station_error("aetherwork:casting_table").contains("in-world"));

    let lr = recipes
        .iter()
        .find(|r| r.id == "aetherwork:craft_lightning_rod")
        .unwrap();
    assert_eq!(lr.machine_id, "aetherwork:field_bench");
    let pat = recipes
        .iter()
        .find(|r| r.id == "aetherwork:craft_pattern_pick_head")
        .unwrap();
    assert_eq!(pat.machine_id, "aetherwork:field_bench");
    let bd = recipes
        .iter()
        .find(|r| r.id == "aetherwork:craft_biome_dictionary")
        .unwrap();
    assert!(bd
        .inputs
        .iter()
        .any(|i| i.item_id == "aetherwork:aetherbloom"));
    assert!(!bd
        .inputs
        .iter()
        .any(|i| i.item_id == "aetherwork:wildflower"));

    let mut inv = PlayerInventory::new_empty();
    inv.slots[0] = Some(ItemStack {
        item_id: "aetherwork:iron_pickaxe".into(),
        count: 1,
    });
    inv.slots[1] = Some(ItemStack {
        item_id: "aetherwork:iron_pickaxe".into(),
        count: 1,
    });
    assert!(!inv.swap_or_merge_slots(0, 1));
    assert!(!inv.move_one_between_slots(0, 1));
    inv.craft_grid[0] = Some(ItemStack {
        item_id: "aetherwork:iron_pickaxe".into(),
        count: 1,
    });
    assert!(inv.return_craft_grid_to_inventory());
    assert_eq!(inv.slots[0].as_ref().unwrap().count, 1);
    assert_eq!(inv.slots[1].as_ref().unwrap().count, 1);
    assert_eq!(inv.slots[2].as_ref().unwrap().count, 1);

    let mut chest = ChestStorage::new(BlockPos { x: 0, y: 1, z: 0 }, ChestTier::Wood);
    assert!(chest
        .insert_stack(ItemStack {
            item_id: "aetherwork:iron_pickaxe".into(),
            count: 1
        })
        .is_none());
    assert!(chest
        .insert_stack(ItemStack {
            item_id: "aetherwork:iron_pickaxe".into(),
            count: 1
        })
        .is_none());
    assert_eq!(chest.slots[0].as_ref().unwrap().count, 1);
    assert_eq!(chest.slots[1].as_ref().unwrap().count, 1);

    let mut sim = SimulationEngine::new(11, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.dirty_inventory_players.clear();
    sim.player_crafting_queues.insert(
        1,
        vec![CraftingQueueJob {
            recipe_id: "aetherwork:test".into(),
            recipe_name: "Test".into(),
            machine_id: "aetherwork:field_bench".into(),
            ticks_remaining: 1,
            total_ticks: 1,
            batch_count: 1,
            resolved_outputs: vec![("aetherwork:copper_ingot".into(), 1)],
        }],
    );
    sim.step_single_tick();
    assert!(sim.dirty_inventory_players.contains(&1));
}

#[test]
fn phase_2b_furnace_alloy_dupe_and_place_break_dupes_prevented() {
    let mut sim = SimulationEngine::new(22, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let fpos = BlockPos { x: 4, y: 20, z: 4 };
    assert!(sim
        .set_block(fpos.x, fpos.y, fpos.z, BLOCK_FURNACE)
        .is_some());
    if let Some(f) = sim.world_furnaces.iter_mut().find(|f| f.pos == fpos) {
        f.input_item = Some(("aetherwork:raw_copper".into(), 1));
        f.pending_output = Some(("aetherwork:brass_ingot".into(), 2));
        f.fuel_ticks_remaining = 400;
        f.total_ticks = 40;
    }
    sim.ensure_player_profile(1);
    sim.player_modes.insert(1, GameMode::Survival);
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        *inv = PlayerInventory::new_empty();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:raw_copper".into(),
            count: 4,
        });
        inv.selected_slot = 0;
        inv.craft_grid[0] = Some(ItemStack {
            item_id: "aetherwork:raw_copper".into(),
            count: 4,
        });
    }
    let msg = sim.interact_with_furnace(1, fpos).unwrap().unwrap();
    assert!(msg.contains("smelting"), "expected no top-up, got: {msg}");
    assert_eq!(sim.world_furnaces[0].input_item.as_ref().unwrap().1, 1);
    assert!(sim.try_start_furnace_from_grid(1, fpos).is_none());
    assert_eq!(sim.world_furnaces[0].input_item.as_ref().unwrap().1, 1);
    assert_eq!(
        sim.player_inventories[&1].craft_grid[0]
            .as_ref()
            .unwrap()
            .count,
        4
    );

    assert_eq!(block_def(BLOCK_TAR_SHALE).pickaxe_tier, 2);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Miner".into(),
            pos: [6.5, 21.0, 4.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.set_block(6, 20, 4, BLOCK_TAR_SHALE);
    sim.set_block(7, 20, 4, BLOCK_AETHER_CRYSTAL);
    sim.set_block(5, 19, 4, BLOCK_MEADOW_TURF);
    sim.set_block(5, 20, 4, BLOCK_WILDFLOWER_AETHER);
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        *inv = PlayerInventory::new_empty();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:aetherium_pickaxe".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    assert!(sim.harvest_or_break_block(1, 6, 20, 4).is_some());
    assert!(sim.harvest_or_break_block(1, 7, 20, 4).is_some());
    assert!(sim.harvest_or_break_block(1, 5, 20, 4).is_some());
    for d in &sim.dropped_items {
        assert_eq!(
            d.count, 1,
            "self-placeable block {} dropped count {}",
            d.item_id, d.count
        );
    }
    assert_eq!(
        sim.dropped_items
            .iter()
            .filter(|d| d.item_id == "aetherwork:aetherbloom")
            .count(),
        1,
        "wildflower must not emit secondary self-duplicate"
    );
    sim.dropped_items.clear();

    // Planted storm_reed_shoot broken early drops only the shoot (0 fibers).
    sim.set_block(8, 19, 4, BLOCK_MEADOW_TURF);
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[1] = Some(ItemStack {
            item_id: "aetherwork:storm_reed_shoot".into(),
            count: 2,
        });
        inv.selected_slot = 1;
    }
    assert!(sim.place_selected_item(1, 8, 20, 4).is_some());
    assert!(sim
        .maturing_flora
        .contains_key(&BlockPos { x: 8, y: 20, z: 4 }));
    assert!(sim.harvest_or_break_block(1, 8, 20, 4).is_some());
    assert_eq!(
        sim.dropped_items
            .iter()
            .filter(|d| d.item_id == "aetherwork:storm_reed_fiber")
            .count(),
        0
    );
    assert_eq!(
        sim.dropped_items
            .iter()
            .filter(|d| d.item_id == "aetherwork:storm_reed_shoot")
            .map(|d| d.count)
            .sum::<u32>(),
        1
    );
}

#[test]
fn phase_2b_pressure_blending_tank_explosion_creative_and_foundry_ports() {
    let mut pipe = FluidPipeNode::new(BlockPos { x: 0, y: 10, z: 0 }, PipeTier::Brass);
    assert_eq!(pipe.try_insert(FluidKind::Steam, 100.0, 200.0), 100.0);
    assert_eq!(pipe.try_insert(FluidKind::Steam, 100.0, 100.0), 100.0);
    assert!(
        (pipe.pressure_psi - 150.0).abs() < 0.5,
        "expected blended 150 PSI, got {}",
        pipe.pressure_psi
    );

    let mut sim = SimulationEngine::new(33, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    let tpos = BlockPos { x: 4, y: 20, z: 4 };
    sim.set_block(tpos.x, tpos.y, tpos.z, BLOCK_PRESSURE_TANK);
    sim.pressure_tanks[0].steam_mb = 0.0;
    sim.pressure_tanks[0].pressure_psi = 320.0;
    // Force tank processing path: tiny residual steam pushed out or cleared.
    sim.pressure_tanks[0].steam_mb = 0.005;
    sim.step_single_tick();
    assert_eq!(sim.pressure_tanks[0].pressure_psi, 0.0);

    // Tank explosion spares Creative player and respawns fatal Survival player.
    sim.ensure_player_profile(1);
    sim.ensure_player_profile(2);
    sim.player_modes.insert(1, GameMode::Creative);
    sim.player_modes.insert(2, GameMode::Survival);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "C".into(),
            pos: [4.5, 20.5, 5.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.players.insert(
        2,
        RemotePlayerState {
            id: 2,
            name: "S".into(),
            pos: [4.5, 20.5, 5.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.player_health.get_mut(&2).unwrap().hp = 10.0;
    sim.pressure_tanks[0].steam_mb = 500.0;
    sim.pressure_tanks[0].pressure_psi = 500.0;
    sim.step_single_tick();
    assert_eq!(sim.player_health[&1].hp, sim.player_health[&1].max_hp);
    assert!(sim
        .events
        .iter()
        .any(|e| matches!(e, SimEvent::PlayerRespawned { player_id: 2, .. })));

    // Crucible Foundry ports, duplicate controller rejection, fuel cap, melt hold, and spout filter.
    for x in 8..=9 {
        for y in 20..=21 {
            for z in 8..=9 {
                let blk = if (x == 8 && y == 20 && z == 8) || (x == 9 && y == 21 && z == 9) {
                    BLOCK_CRUCIBLE_CORE
                } else {
                    BLOCK_REFRACTORY_BRICK
                };
                sim.set_block(x, y, z, blk);
            }
        }
    }
    let valid_count = sim
        .crucible_foundries
        .iter()
        .filter(|f| f.is_valid_structure())
        .count();
    assert_eq!(
        valid_count, 1,
        "overlapping duplicate controller must be invalidated"
    );
    let fuel_nb = BlockPos { x: 7, y: 20, z: 9 };
    let non_port_nb = BlockPos { x: 7, y: 21, z: 8 };
    sim.set_block(fuel_nb.x, fuel_nb.y, fuel_nb.z, BLOCK_PIPE_IRON);
    sim.set_block(non_port_nb.x, non_port_nb.y, non_port_nb.z, BLOCK_PIPE_IRON);
    assert!(sim.pipe_connects_to_neighbor(fuel_nb, BlockPos { x: 8, y: 20, z: 9 }));
    assert!(!sim.pipe_connects_to_neighbor(non_port_nb, BlockPos { x: 8, y: 21, z: 8 }));

    let f_idx = sim
        .crucible_foundries
        .iter()
        .position(|f| f.is_valid_structure())
        .unwrap();
    let core = sim.crucible_foundries[f_idx].controller;
    sim.crucible_foundries[f_idx].fuel_secs = CrucibleFoundry::MAX_FUEL_SECS;
    {
        let inv = sim.player_inventories.get_mut(&2).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:aether_coal".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    assert!(sim.interact_with_foundry_block(2, core).is_err());

    // Hold melt job at 1.0 when tank lacks capacity instead of discarding excess.
    let mut cf = sim.crucible_foundries[f_idx].clone();
    cf.current_temp_c = 700.0;
    cf.fuel_secs = 60.0;
    cf.molten = vec![(MoltenMetal::Iron, cf.max_molten_mb - 100.0)];
    cf.melt_queue = vec![MeltJob {
        metal: MoltenMetal::Iron,
        yield_mb: 288.0,
        progress: 0.99,
    }];
    cf.step_tick(1.0);
    assert_eq!(cf.melt_queue.len(), 1);
    assert!((cf.melt_queue[0].progress - 1.0).abs() < 1e-4);

    // Spout skips non-castable Carbon and pours Steel into a PickHead mold.
    sim.crucible_foundries[f_idx].molten =
        vec![(MoltenMetal::Carbon, 500.0), (MoltenMetal::Steel, 500.0)];
    let spout = BlockPos { x: 7, y: 21, z: 9 };
    let table = BlockPos { x: 7, y: 20, z: 9 };
    sim.set_block(spout.x, spout.y, spout.z, BLOCK_CRUCIBLE_SPOUT);
    sim.set_block(table.x, table.y, table.z, BLOCK_CASTING_TABLE);
    sim.casting_stations
        .iter_mut()
        .find(|c| c.pos == table)
        .unwrap()
        .set_mold(Some(crate::tools::ToolPartKind::PickHead));
    let pour_msg = sim
        .interact_with_foundry_block(2, spout)
        .expect("spout should cast Steel");
    assert!(pour_msg.contains("STEEL"), "got: {pour_msg}");
}

#[test]
fn phase_2b_machine_drops_chute_stack_funnel_filter_oven_stall_and_placement() {
    let mut sim = SimulationEngine::new(44, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));

    // Casting table mold + output dropped on overwrite; distillation still byproducts dropped on break.
    let table = BlockPos { x: 2, y: 20, z: 2 };
    sim.set_block(table.x, table.y, table.z, BLOCK_CASTING_TABLE);
    if let Some(cs) = sim.casting_stations.iter_mut().find(|c| c.pos == table) {
        cs.set_mold(Some(crate::tools::ToolPartKind::PickHead));
        cs.output_item = Some(("aetherwork:brass_ingot".into(), 1));
    }
    sim.set_block(table.x, table.y, table.z, BLOCK_STORM_SLATE);
    assert!(sim
        .dropped_items
        .iter()
        .any(|d| d.item_id == "aetherwork:pattern_pick_head"));
    assert!(sim
        .dropped_items
        .iter()
        .any(|d| d.item_id == "aetherwork:brass_ingot"));

    let still = BlockPos { x: 3, y: 20, z: 2 };
    sim.set_block(still.x, still.y, still.z, BLOCK_DISTILLATION_STILL);
    if let Some(s) = sim.distillation_stills.iter_mut().find(|s| s.pos == still) {
        s.bitumen_count = 3;
        s.naphtha_count = 2;
    }
    sim.set_block(still.x, still.y, still.z, BLOCK_AIR);
    assert!(sim
        .dropped_items
        .iter()
        .any(|d| d.item_id == "aetherwork:bitumen_pitch" && d.count == 3));
    assert!(sim
        .dropped_items
        .iter()
        .any(|d| d.item_id == "aetherwork:naphtha_solvent" && d.count == 2));

    // Vertical chute stacking.
    let top_c = BlockPos { x: 5, y: 22, z: 5 };
    let bot_c = BlockPos { x: 5, y: 21, z: 5 };
    sim.set_block(top_c.x, top_c.y, top_c.z, BLOCK_CHUTE);
    sim.set_block(bot_c.x, bot_c.y, bot_c.z, BLOCK_CHUTE);
    if let Some(c) = sim.kinetic_chutes.iter_mut().find(|c| c.pos == top_c) {
        c.item_id = Some("aetherwork:copper_ingot".into());
        c.count = 2;
        c.cooldown_ticks = 0;
    }
    sim.step_single_tick();
    assert!(sim
        .kinetic_chutes
        .iter()
        .find(|c| c.pos == top_c)
        .unwrap()
        .item_id
        .is_none());
    assert_eq!(
        sim.kinetic_chutes
            .iter()
            .find(|c| c.pos == bot_c)
            .unwrap()
            .item_id
            .as_deref(),
        Some("aetherwork:copper_ingot")
    );

    // Funnel insert mode respects filter_item.
    let b_pos = BlockPos { x: 8, y: 20, z: 4 };
    let f_pos = BlockPos { x: 8, y: 20, z: 5 };
    let c_pos = BlockPos { x: 8, y: 20, z: 6 };
    sim.set_block(b_pos.x, b_pos.y, b_pos.z, BLOCK_MECHANICAL_BELT);
    sim.set_block(b_pos.x + 1, b_pos.y, b_pos.z, BLOCK_MECHANICAL_BELT);
    sim.set_block(c_pos.x, c_pos.y, c_pos.z, BLOCK_CHEST_WOOD);
    sim.set_block(f_pos.x, f_pos.y, f_pos.z, BLOCK_FUNNEL);
    if let Some(f) = sim.kinetic_funnels.iter_mut().find(|f| f.pos == f_pos) {
        f.facing = (0, 0, -1);
        f.extract_from_chest = false;
        f.filter_item = Some("aetherwork:iron_ingot".into());
        f.cooldown_ticks = 0;
    }
    sim.mechanical_belts[0].items.push(BeltItem {
        item_id: "aetherwork:copper_ingot".into(),
        count: 1,
        progress: 0.0,
    });
    sim.step_single_tick();
    assert_eq!(
        sim.mechanical_belts[0].items.len(),
        1,
        "filtered-out item must stay on belt"
    );

    // FoodOven drive axis is perpendicular to tunnel, and full output_buffer stalls without loss.
    let mut oven_x = FoodOven::new("ox", BlockPos { x: 0, y: 20, z: 0 }, KineticAxis::X, 1);
    assert_eq!(oven_x.drive_axis(), KineticAxis::Z);
    let mut oven_z = FoodOven::new("oz", BlockPos { x: 0, y: 20, z: 0 }, KineticAxis::Z, 1);
    assert_eq!(oven_z.drive_axis(), KineticAxis::X);
    oven_x.output_buffer = Some(("aetherwork:iron_ingot".into(), 1));
    oven_x.items.push(FoodOvenItem {
        item_id: "aetherwork:bread".into(),
        count: 1,
        progress: 1.0,
        cook_secs: 0.0,
        burn_secs: 0.0,
        custom_recipe: None,
    });
    assert!(!oven_x.try_insert_item("aetherwork:dough", 1));
    let exited = oven_x.tick(64.0, 0.5);
    assert_eq!(exited, vec![("aetherwork:bread".into(), 1)]);
    let _ = oven_z.tick(0.0, 0.05);

    // T2 turbine rotation via secondary block rotates anchor node.
    let t_pos = BlockPos {
        x: 10,
        y: 20,
        z: 10,
    };
    sim.set_block(t_pos.x, t_pos.y, t_pos.z, BLOCK_STEAM_TURBINE_T2);
    let sec = sim.steam_turbines[0].secondary_pos();
    sim.set_kinetic_block_axis(sec, KineticAxis::X);
    assert_eq!(sim.steam_turbines[0].axis, KineticAxis::X);
    assert_eq!(
        sim.kinetic_graph.get_node(t_pos).unwrap().kind.axis(),
        Some(KineticAxis::X)
    );

    // place_selected_item: Creative no-consume, blocked T2 rejects without consuming, Survival marks dirty.
    sim.ensure_player_profile(1);
    sim.player_modes.insert(1, GameMode::Creative);
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        *inv = PlayerInventory::new_empty();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:storm_slate".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    assert!(sim.place_selected_item(1, 1, 20, 1).is_some());
    assert_eq!(
        sim.player_inventories[&1].slots[0].as_ref().unwrap().count,
        1
    );

    sim.player_modes.insert(1, GameMode::Survival);
    sim.dirty_inventory_players.clear();
    sim.set_block(13, 25, 13, BLOCK_STORM_SLATE);
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        inv.slots[1] = Some(ItemStack {
            item_id: "aetherwork:steam_turbine_t2".into(),
            count: 1,
        });
        inv.selected_slot = 1;
    }
    assert!(sim.place_selected_item(1, 12, 25, 12).is_none());
    assert_eq!(
        sim.player_inventories[&1].slots[1].as_ref().unwrap().count,
        1
    );
    inv_place_check(&mut sim);
}

fn inv_place_check(sim: &mut SimulationEngine) {
    let inv = sim.player_inventories.get_mut(&1).unwrap();
    inv.slots[2] = Some(ItemStack {
        item_id: "aetherwork:storm_slate".into(),
        count: 2,
    });
    inv.selected_slot = 2;
    assert!(sim.place_selected_item(1, 1, 21, 1).is_some());
    assert_eq!(
        sim.player_inventories[&1].slots[2].as_ref().unwrap().count,
        1
    );
    assert!(sim.dirty_inventory_players.contains(&1));
}

#[test]
fn phase_2c2_chest_helpers_lift_reverse_blasts_dirty_and_player_record() {
    let mut sim = SimulationEngine::new_with_config(42_026, 256, TickConfig::default());
    sim.ensure_chunks_around(0, 0, 1);
    sim.ensure_player_profile(1);

    // Chest deposit & withdraw helpers.
    let cpos = BlockPos { x: 2, y: 20, z: 2 };
    sim.set_block(cpos.x, cpos.y, cpos.z, BLOCK_CHEST_WOOD);
    {
        let inv = sim.player_inventories.get_mut(&1).unwrap();
        *inv = PlayerInventory::new_empty();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:copper_ingot".into(),
            count: 5,
        });
    }
    assert!(sim.chest_deposit_slot(1, cpos, 0).unwrap().is_none());
    assert!(sim.player_inventories[&1].slots[0].is_none());
    assert_eq!(
        sim.chest_at(cpos).unwrap().slots[0].as_ref().unwrap().count,
        5
    );
    assert!(sim.chest_withdraw_slot(1, cpos, 0).unwrap().is_none());
    assert!(sim.chest_at(cpos).unwrap().slots[0].is_none());
    assert_eq!(
        sim.player_inventories[&1].count_item("aetherwork:copper_ingot"),
        5
    );

    // Reverse Conveyor Lift & Belt directly without holding a wrench.
    let lpos = BlockPos { x: 4, y: 20, z: 2 };
    sim.set_block(lpos.x, lpos.y, lpos.z, BLOCK_CONVEYOR_LIFT);
    assert!(sim.conveyor_lifts[0].upward);
    sim.reverse_conveyor_lift_direction(lpos).unwrap();
    assert!(!sim.conveyor_lifts[0].upward);
    let bpos = BlockPos { x: 6, y: 20, z: 2 };
    sim.set_block(bpos.x, bpos.y, bpos.z, BLOCK_MECHANICAL_BELT);
    sim.set_block(bpos.x + 1, bpos.y, bpos.z, BLOCK_MECHANICAL_BELT);
    assert!(!sim.mechanical_belts[0].reversed);
    sim.reverse_belt_direction(bpos).unwrap();
    assert!(sim.mechanical_belts[0].reversed);

    // Pipe rupture & pressure tank explosion dirty chunk coords.
    sim.seasonal_dirty_chunks.clear();
    sim.dirty_block_updates.clear();
    let ppos = BlockPos { x: 8, y: 20, z: 2 };
    sim.set_block(ppos.x, ppos.y, ppos.z, BLOCK_PIPE_COPPER);
    if let Some(p) = sim.fluid_pipes.iter_mut().find(|p| p.pos == ppos) {
        p.fluid = Some(FluidKind::Steam);
        p.amount_mb = 20.0;
        p.pressure_psi = 300.0;
    }
    sim.step_fluid_pipe_network(0.05);
    assert!(sim.seasonal_dirty_chunks.contains(&(0, 0)));
    assert!(sim
        .dirty_block_updates
        .iter()
        .any(|&(x, y, z, b)| x == ppos.x && y == ppos.y && z == ppos.z && b == BLOCK_AIR));

    sim.seasonal_dirty_chunks.clear();
    sim.dirty_block_updates.clear();
    let tpos = BlockPos { x: 10, y: 20, z: 4 };
    sim.set_block(tpos.x, tpos.y, tpos.z, BLOCK_PRESSURE_TANK);
    sim.set_block(tpos.x + 1, tpos.y, tpos.z, BLOCK_STORM_SLATE);
    if let Some(t) = sim.pressure_tanks.iter_mut().find(|t| t.pos == tpos) {
        t.steam_mb = 50.0;
        t.pressure_psi = t.max_pressure_psi + 50.0;
    }
    sim.step_fluid_pipe_network(0.05);
    assert!(sim.seasonal_dirty_chunks.contains(&(0, 0)));
    assert!(!sim.dirty_block_updates.is_empty());

    // SavedPlayerRecord preserves health, queue, partner, mount, and starter kit flag.
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Tester".into(),
            pos: [4.5, 22.0, 4.5],
            yaw: 1.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    let kin_uid = sim.player_rosters[&1][0].uid;
    sim.player_health.entry(1).or_default().hp = 42.0;
    sim.player_crafting_queues.insert(
        1,
        vec![CraftingQueueJob {
            recipe_id: "aetherwork:craft_wrench".into(),
            recipe_name: "Tinker's Spanner".into(),
            machine_id: "aetherwork:hand".into(),
            batch_count: 1,
            ticks_remaining: 15,
            total_ticks: 20,
            resolved_outputs: vec![("aetherwork:wrench".into(), 1)],
        }],
    );
    sim.player_partner_roster_idx.insert(1, 0);
    sim.player_partner_summoned.insert(1, true);
    sim.player_mounts.insert(1, kin_uid);
    assert!(sim.mark_starter_kit_granted("Tester"));
    assert!(!sim.mark_starter_kit_granted("tester"));

    sim.snapshot_active_player(1);
    sim.cleanup_disconnected_player(1);
    sim.granted_starter_kits.clear();
    let rec = sim.restore_player_from_saved(9, "Tester").expect("restore");
    assert!((sim.player_health[&9].hp - 42.0).abs() < 1e-4);
    assert_eq!(sim.player_crafting_queues[&9].len(), 1);
    assert_eq!(sim.player_partner_roster_idx[&9], 0);
    assert_eq!(sim.player_partner_summoned[&9], true);
    assert_eq!(sim.player_mounts.get(&9).copied(), Some(kin_uid));
    assert!(rec.granted_starter_kit);
    assert!(sim.has_granted_starter_kit("Tester"));
}

#[test]
fn phase_3a_chunk_sections_trim_and_roundtrip_rle() {
    let mut a = VoxelChunk::new_empty(3, -2);
    a.fill_section_uniform(0, BLOCK_STORM_SLATE);
    a.fill_section_uniform(4, BLOCK_BRASS_CASING);
    assert_eq!(a.max_section_y(), Some(4));
    assert_eq!(a.sections.len(), 5);

    a.remove_section(4);
    assert_eq!(a.max_section_y(), Some(0));
    assert_eq!(a.sections.len(), 1);

    let mut b = VoxelChunk::new_empty(3, -2);
    b.fill_section_uniform(0, BLOCK_STORM_SLATE);
    assert_eq!(a, b);

    a.set(7, 83, 9, BLOCK_COPPER_ORE);
    let rle = a.encode_rle();
    let decoded = VoxelChunk::decode_rle(3, -2, &rle);
    assert_eq!(a, decoded);
    assert_eq!(decoded.max_section_y(), Some(5));
    assert_eq!(decoded.get(7, 83, 9), BLOCK_COPPER_ORE);

    a.replace_blocks_with_air(|id| id == BLOCK_COPPER_ORE);
    assert_eq!(a.max_section_y(), Some(0));
    assert_eq!(a, b);
}

#[test]
fn phase_3a_turbine_intake_and_boiler_port_helpers_match_footprint() {
    for tier in [1u8, 2u8] {
        for axis in [KineticAxis::X, KineticAxis::Y, KineticAxis::Z] {
            let mut t = if tier == 2 {
                SteamTurbine::new_t2(
                    "t",
                    BlockPos {
                        x: 10,
                        y: 20,
                        z: 30,
                    },
                    axis,
                )
            } else {
                SteamTurbine::new(
                    "t",
                    BlockPos {
                        x: 10,
                        y: 20,
                        z: 30,
                    },
                    axis,
                )
            };
            t.tier = tier;
            let fp = t.footprint_blocks();
            for p in &fp {
                assert!(
                    !t.is_steam_intake_neighbor(*p),
                    "inside footprint must be false: tier={tier} axis={axis:?} pos={p:?}"
                );
            }
            for dx in -2..=3 {
                for dy in -1..=2 {
                    for dz in -2..=3 {
                        let nb = BlockPos {
                            x: 10 + dx,
                            y: 20 + dy,
                            z: 30 + dz,
                        };
                        let expected = !t.contains_pos(nb)
                            && fp.iter().any(|f| {
                                let ox = nb.x - f.x;
                                let oy = nb.y - f.y;
                                let oz = nb.z - f.z;
                                if oy != 0 || (ox.abs() + oz.abs()) != 1 {
                                    return false;
                                }
                                match axis {
                                    KineticAxis::X => ox == 0 && oz.abs() == 1,
                                    KineticAxis::Z => oz == 0 && ox.abs() == 1,
                                    KineticAxis::Y => true,
                                }
                            });
                        assert_eq!(
                            t.is_steam_intake_neighbor(nb),
                            expected,
                            "mismatch tier={tier} axis={axis:?} nb={nb:?}"
                        );
                    }
                }
            }
        }
    }

    let boiler = MultiblockBoiler::new(
        "b",
        BlockPos { x: 4, y: 10, z: 6 },
        BlockPos { x: 4, y: 10, z: 6 },
        BlockPos { x: 5, y: 12, z: 7 },
        12,
    );
    for (pos, _dir) in boiler.steam_port_neighbors() {
        assert!(boiler.is_steam_port_neighbor(pos));
        assert!(!boiler.is_exhaust_port_neighbor(pos));
    }
    for (pos, _dir) in boiler.exhaust_port_neighbors() {
        assert!(boiler.is_exhaust_port_neighbor(pos));
        assert!(!boiler.is_steam_port_neighbor(pos));
    }
}

#[test]
fn phase_3a_windmill_sail_dirty_flag_updates_on_sail_edits() {
    let mut sim = SimulationEngine::new(1234, TickConfig::default());
    sim.world_ceiling = 0;
    sim.ensure_chunk(0, 0);
    let bearing = BlockPos { x: 4, y: 270, z: 4 };
    sim.set_block(bearing.x, bearing.y, bearing.z, BLOCK_WINDMILL_BEARING);
    sim.set_block(bearing.x + 1, bearing.y, bearing.z, BLOCK_WINDMILL_SAIL);
    assert!(sim.windmill_sails_dirty);
    let _ = sim.recompute_windmill_kinetic_nodes(true);
    assert!(!sim.windmill_sails_dirty);
    let sails_one = sim.windmills[0].sail_count;
    assert!(sails_one > 0);

    // Unrelated stone edit must not dirty windmill sail BFS.
    sim.set_block(1, 270, 1, BLOCK_STORM_SLATE);
    assert!(!sim.windmill_sails_dirty);

    // Adding another sail block dirties BFS and updates count on next recompute.
    sim.set_block(bearing.x - 1, bearing.y, bearing.z, BLOCK_WINDMILL_SAIL);
    assert!(sim.windmill_sails_dirty);
    let _ = sim.recompute_windmill_kinetic_nodes(true);
    assert!(!sim.windmill_sails_dirty);
    assert!(sim.windmills[0].sail_count > sails_one);
}

#[test]
fn phase_3b_dense_section_emissive_cache_cow_and_invalidation() {
    let sec = DenseSectionData::new(vec![BLOCK_STORM_SLATE; SECTION_VOLUME]);
    assert!(!sec.has_emissive_blocks());
    // Cloning shares the backing Arc and cached negative state.
    let mut cloned = sec.clone();
    assert_eq!(sec.strong_count(), 2);
    assert!(!cloned.has_emissive_blocks());

    // Mutating the clone detaches via CoW and resets its emissive cache without corrupting original.
    cloned.make_mut()[0] = BLOCK_AETHER_TORCH;
    assert_eq!(sec.strong_count(), 1);
    assert!(!sec.has_emissive_blocks());
    assert!(cloned.has_emissive_blocks());

    // Replacing the torch with slate resets cache back to false.
    cloned.make_mut()[0] = BLOCK_STORM_SLATE;
    assert!(!cloned.has_emissive_blocks());
}

#[test]
fn phase_4a_core_simulation_fixes() {
    // 1. FoodOven NaN/Inf guards + battery drain when powered by grid without fuel.
    let mut oven = FoodOven::new("ov1", BlockPos { x: 0, y: 10, z: 0 }, KineticAxis::X, 1);
    oven.set_target_temp(210.0);
    oven.set_target_temp(f32::NAN);
    oven.set_target_temp(f32::INFINITY);
    assert_eq!(oven.target_temp_c, 210.0);
    oven.set_belt_speed(1.5);
    oven.set_belt_speed(f32::NAN);
    oven.set_belt_speed(f32::NEG_INFINITY);
    assert_eq!(oven.belt_speed, 1.5);

    let mut sim = SimulationEngine::new(404, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.battery_stored_wh = 50.0;
    sim.electrical_supplied_w = 0.0;
    sim.food_ovens.push(oven);
    let bat_before = sim.battery_stored_wh;
    sim.step_single_tick();
    assert!(
        sim.food_ovens[0].powered_by_grid,
        "oven should draw from battery"
    );
    assert!(
        sim.battery_stored_wh < bat_before,
        "battery should drain for oven heat"
    );
    sim.food_ovens.clear();

    // 2. KineticGridSummary reflects kinetic_graph machine loads and overload.
    sim.set_block(2, 20, 2, BLOCK_STEAM_BOILER);
    sim.set_block(3, 20, 2, BLOCK_MECHANICAL_PRESS);
    sim.set_kinetic_block_axis(BlockPos { x: 2, y: 20, z: 2 }, KineticAxis::X);
    sim.set_kinetic_block_axis(BlockPos { x: 3, y: 20, z: 2 }, KineticAxis::X);
    sim.boilers[0].water_mb = 200.0;
    sim.boilers[0].base_ku_capacity = 64.0;
    sim.boilers[0].base_rpm = 32.0;
    sim.kinetic_machines[0].ku_impact = 8.0;
    sim.step_single_tick();
    assert!(
        sim.kinetic_summary.total_ku_load > 0.0,
        "kinetic_summary should include kinetic_graph load, got {:?}",
        sim.kinetic_summary
    );
    assert!(
        sim.kinetic_summary.overloaded,
        "overloaded press network should report overloaded in kinetic_summary"
    );

    // 3. item_handheld_light handles damaged & modular Aetherium tools; *_dust is Materials.
    assert!(item_handheld_light("aetherwork:aetherium_pickaxe#d=10/100").is_some());
    let mod_spec = crate::tools::ModularToolSpec::new(
        crate::tools::ForgedToolKind::Pickaxe,
        crate::tools::ToolMaterial::Aetherium,
        crate::tools::ToolMaterial::Timber,
        crate::tools::ToolMaterial::Copper,
        crate::tools::ToolAugment::None,
    );
    assert!(item_handheld_light(&crate::tools::encode_modular_tool(&mod_spec)).is_some());
    assert_eq!(
        item_category("aetherwork:copper_dust"),
        ItemCategory::Materials
    );
    assert_eq!(
        item_category("aetherwork:aether_coal_dust"),
        ItemCategory::Materials
    );

    // 4. mill_wheat_flour 3-sheaf shaped craft is not shadowed by thresh_sun_wheat_seeds.
    let recipes = default_recipes();
    let mut grid: [Option<ItemStack>; CRAFT_GRID_SLOTS] = Default::default();
    for slot in &mut grid[0..3] {
        *slot = Some(ItemStack {
            item_id: "aetherwork:sun_wheat_sheaf".into(),
            count: 1,
        });
    }
    let matched = match_crafting_grid(&grid, &recipes, StationAccess::all())
        .expect("3 sun wheat sheaves should match mill_wheat_flour");
    assert_eq!(matched.recipe.id, "aetherwork:mill_wheat_flour");
    assert_eq!(matched.recipe.outputs[0].count, 6);

    // 5. MultiblockBoiler & DistillationStill full-tank canister guard + full-inventory guard.
    let mut bsim = SimulationEngine::new(505, TickConfig::default());
    bsim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    bsim.ensure_player_profile(1);
    bsim.player_modes.insert(1, GameMode::Survival);
    let bpos = BlockPos { x: 4, y: 20, z: 4 };
    for x in 4..=5 {
        for y in 20..=21 {
            for z in 4..=5 {
                let blk = if x == 4 && y == 20 && z == 4 {
                    BLOCK_MULTIBLOCK_BOILER
                } else {
                    BLOCK_BOILER_CASING
                };
                bsim.set_block(x, y, z, blk);
            }
        }
    }
    bsim.recompute_all_multiblock_boilers();
    assert!(!bsim.multiblock_boilers.is_empty());
    bsim.multiblock_boilers[0].water_mb = bsim.multiblock_boilers[0].max_water_mb;
    bsim.multiblock_boilers[0].liquid_fuel_mb = bsim.multiblock_boilers[0].max_liquid_fuel_mb;
    {
        let inv = bsim.player_inventories.get_mut(&1).unwrap();
        inv.slots = vec![None; INVENTORY_SLOTS];
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:water_source".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    let _ = bsim.interact_with_kinetic_block(1, bpos);
    assert_eq!(
        bsim.player_inventories[&1].count_item("aetherwork:water_source"),
        1
    );
    {
        let inv = bsim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:refined_fuel_canister".into(),
            count: 1,
        });
    }
    let _ = bsim.interact_with_kinetic_block(1, bpos);
    assert_eq!(
        bsim.player_inventories[&1].count_item("aetherwork:refined_fuel_canister"),
        1
    );

    let spos = BlockPos { x: 10, y: 20, z: 4 };
    bsim.set_block(spos.x, spos.y, spos.z, BLOCK_DISTILLATION_STILL);
    bsim.distillation_stills[0].crude_mb = bsim.distillation_stills[0].max_crude_mb;
    bsim.distillation_stills[0].refined_fuel_mb = 500.0;
    {
        let inv = bsim.player_inventories.get_mut(&1).unwrap();
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:crude_oil_canister".into(),
            count: 1,
        });
    }
    let _ = bsim.interact_with_distillation_still(1, spos);
    assert_eq!(
        bsim.player_inventories[&1].count_item("aetherwork:crude_oil_canister"),
        1
    );
    {
        let inv = bsim.player_inventories.get_mut(&1).unwrap();
        inv.slots = vec![
            Some(ItemStack {
                item_id: "aetherwork:storm_slate".into(),
                count: 64
            });
            INVENTORY_SLOTS
        ];
    }
    let _ = bsim.interact_with_distillation_still(1, spos);
    assert_eq!(bsim.distillation_stills[0].refined_fuel_mb, 500.0);

    // 6. FlowMeter directly downstream of PressureTank reports flow_mb_per_tick > 0.0.
    let mut fsim = SimulationEngine::new(606, TickConfig::default());
    fsim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    fsim.set_block(4, 20, 4, BLOCK_PRESSURE_TANK);
    fsim.set_block(5, 20, 4, BLOCK_PIPE_FLOW_METER);
    fsim.pressure_tanks[0].steam_mb = 500.0;
    fsim.pressure_tanks[0].pressure_psi = 120.0;
    if let Some(p) = fsim
        .fluid_pipes
        .iter_mut()
        .find(|p| p.pos == BlockPos { x: 5, y: 20, z: 4 })
    {
        p.flow_dir = [1, 0, 0];
    }
    fsim.step_single_tick();
    let fm = fsim
        .fluid_pipes
        .iter()
        .find(|p| p.pos == BlockPos { x: 5, y: 20, z: 4 })
        .unwrap();
    assert!(
        fm.flow_mb_per_tick > 0.0,
        "flow meter should report tank discharge"
    );

    // 7. use_first_healing_item picks frost_berry_tart / iron_buckler.
    let mut hsim = SimulationEngine::new(707, TickConfig::default());
    hsim.ensure_player_profile(1);
    hsim.player_health.get_mut(&1).unwrap().hp = 50.0;
    {
        let inv = hsim.player_inventories.get_mut(&1).unwrap();
        inv.slots = vec![None; INVENTORY_SLOTS];
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:biome_dictionary".into(),
            count: 1,
        });
        inv.slots[1] = Some(ItemStack {
            item_id: "aetherwork:bread".into(),
            count: 1,
        });
        inv.slots[2] = Some(ItemStack {
            item_id: "aetherwork:frost_berry_tart".into(),
            count: 1,
        });
        inv.slots[3] = Some(ItemStack {
            item_id: "aetherwork:iron_buckler".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    assert!(hsim.use_first_healing_item(1).is_ok());
    assert_eq!(
        hsim.player_inventories[&1].count_item("aetherwork:frost_berry_tart"),
        0
    );
    hsim.player_health.get_mut(&1).unwrap().hp = hsim.player_health[&1].max_hp;
    hsim.player_health.get_mut(&1).unwrap().shield_hp = 0.0;
    assert!(hsim.use_first_healing_item(1).is_ok());
    assert!(hsim.player_health[&1].shield_hp >= 40.0);

    // 8. WAILA for KineticChute, KineticFunnel, Chest, BLOCK_LAVA, BLOCK_CRUDE_OIL.
    let mut wsim = SimulationEngine::new(808, TickConfig::default());
    wsim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    wsim.set_block(1, 20, 1, BLOCK_CHUTE);
    wsim.set_block(2, 20, 1, BLOCK_FUNNEL);
    wsim.set_block(3, 20, 1, BLOCK_CHEST_IRON);
    wsim.set_block(4, 20, 1, BLOCK_LAVA);
    wsim.set_block(5, 20, 1, BLOCK_CRUDE_OIL);
    assert!(wsim
        .describe_target_block(1, 20, 1)
        .unwrap()
        .detail
        .contains("EMPTY"));
    assert!(wsim
        .describe_target_block(2, 20, 1)
        .unwrap()
        .detail
        .contains("DIR "));
    assert!(wsim
        .describe_target_block(3, 20, 1)
        .unwrap()
        .detail
        .contains("IRON CHEST"));
    assert!(wsim
        .describe_target_block(4, 20, 1)
        .unwrap()
        .detail
        .contains("FLUID L"));
    assert!(wsim
        .describe_target_block(5, 20, 1)
        .unwrap()
        .detail
        .contains("FLUID L"));

    // 9. SeasonCalendar zero ticks_per_season does not divide by zero.
    let mut cal = SeasonCalendar {
        current_season: Season::Spring,
        year: 1,
        ticks_per_season: 0,
        custom_growth_multiplier: None,
    };
    let _ = cal.sync_from_tick(100);
    assert_eq!(cal.ticks_per_season, 1);

    // 10. VoxelChunk::decode_rle handles huge zero-length runs cleanly.
    let hostile_rle = vec![(BLOCK_STORM_SLATE, 0u16); CHUNK_VOLUME + 500];
    let decoded = VoxelChunk::decode_rle(0, 0, &hostile_rle);
    assert_eq!(decoded.get(0, 0, 0), BLOCK_AIR);

    // 11. record_dirty_block_update >256 overflow marks the 257th chunk dirty.
    let mut os = SimulationEngine::new(909, TickConfig::default());
    for i in 0..256 {
        os.record_dirty_block_update(i, 10, 0, BLOCK_STORM_SLATE);
    }
    assert!(!os.dirty_block_updates_overflow);
    os.record_dirty_block_update(160, 10, 32, BLOCK_STORM_SLATE);
    assert!(os.dirty_block_updates_overflow);
    assert!(os.seasonal_dirty_chunks.contains(&(10, 2)));

    // 12. Uniform(BLOCK_LAVA) adjacent to Uniform(BLOCK_ICE) activates & melts ice.
    let mut lsim = SimulationEngine::new(1010, TickConfig::default());
    let mut lava_chunk = VoxelChunk::new_empty(0, 0);
    lava_chunk.set_section(1, ChunkSection::Uniform(BLOCK_LAVA));
    lava_chunk.set_section(0, ChunkSection::Uniform(BLOCK_STORM_SLATE));
    lava_chunk.set_section(2, ChunkSection::Uniform(BLOCK_STORM_SLATE));
    let mut ice_chunk = VoxelChunk::new_empty(1, 0);
    ice_chunk.set_section(1, ChunkSection::Uniform(BLOCK_ICE));
    let mut wall_chunk = VoxelChunk::new_empty(-1, 0);
    wall_chunk.set_section(1, ChunkSection::Uniform(BLOCK_STORM_SLATE));
    let mut n_chunk = VoxelChunk::new_empty(0, 1);
    n_chunk.set_section(1, ChunkSection::Uniform(BLOCK_STORM_SLATE));
    let mut s_chunk = VoxelChunk::new_empty(0, -1);
    s_chunk.set_section(1, ChunkSection::Uniform(BLOCK_STORM_SLATE));
    lsim.chunks.insert((0, 0), lava_chunk);
    lsim.chunks.insert((1, 0), ice_chunk);
    lsim.chunks.insert((-1, 0), wall_chunk);
    lsim.chunks.insert((0, 1), n_chunk);
    lsim.chunks.insert((0, -1), s_chunk);
    lsim.enqueue_unstable_fluids_in_chunk(0, 0);
    assert!(
        !lsim.fluid_queue(WorldFluidKind::Lava).is_empty(),
        "Uniform lava adjacent to Uniform ice must activate"
    );

    // 13. step_fluid_queue_with_scratch skips pre-visited front cells instead of aborting.
    let mut chunks = BTreeMap::new();
    let mut ch = VoxelChunk::new_empty(0, 0);
    ch.set(5, 10, 5, BLOCK_WATER);
    chunks.insert((0, 0), ch);
    let mut q = VecDeque::from([(1, 10, 1), (5, 10, 5)]);
    let mut qset: HashSet<(i32, i32, i32)> = q.iter().copied().collect();
    let mut visited: HashSet<(i32, i32, i32)> = HashSet::from([(1, 10, 1)]);
    let mut dirty = BTreeSet::new();
    let mut noop = |_k: WorldFluidKind, _x: i32, _y: i32, _z: i32| {};
    // Call directly with pre-seeded visited? step_fluid_queue_with_scratch clears visited,
    // so seed a duplicate in queue instead:
    q.clear();
    qset.clear();
    visited.clear();
    q.push_back((1, 10, 1));
    q.push_back((1, 10, 1));
    q.push_back((5, 10, 5));
    qset.insert((1, 10, 1));
    qset.insert((5, 10, 5));
    let processed = crate::water::step_fluid_queue_with_scratch(
        WorldFluidKind::Water,
        &mut chunks,
        &mut q,
        &mut qset,
        &mut dirty,
        None,
        &mut noop,
        &mut visited,
        4,
    );
    assert_eq!(
        processed, 2,
        "duplicate at queue front must not stall remaining cell"
    );
    assert!(
        chunks[&(0, 0)].get(5, 9, 5) != BLOCK_AIR,
        "water source should have flowed down"
    );

    // 14. CropPlot caches cached_biome_idx after first growth tick.
    let mut csim = SimulationEngine::new(1111, TickConfig::default());
    csim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    csim.crop_plots.push(CropPlot {
        id: "cp_cache".into(),
        pos: BlockPos { x: 4, y: 64, z: 4 },
        crop_id: "aetherwork:sun_wheat".into(),
        stage: 0,
        max_stage: 4,
        ticks_in_stage: 0,
        growth_ticks_per_stage: 40,
        hydrated: true,
        hydrated_speed_multiplier: 1.5,
        cached_biome_idx: None,
    });
    csim.step_single_tick();
    assert!(csim.crop_plots[0].cached_biome_idx.is_some());

    // 15. block_def tool/hardness/map_rgb for industrial & cavern blocks.
    let ref_def = crate::blocks::block_def(BLOCK_REFRACTORY_BRICK);
    assert_eq!(ref_def.preferred_tool, crate::blocks::BTOOL_PICKAXE);
    assert_eq!(ref_def.hardness_secs, 3.20);
    assert_ne!(ref_def.map_rgb, [0.0, 0.0, 0.0]);
    let t2_def = crate::blocks::block_def(BLOCK_STEAM_TURBINE_T2);
    assert_eq!(t2_def.preferred_tool, crate::blocks::BTOOL_PICKAXE);
    assert_eq!(t2_def.hardness_secs, 4.40);
    let moss_def = crate::blocks::block_def(BLOCK_CAVERN_MOSS);
    assert_eq!(moss_def.map_rgb, [0.24, 0.56, 0.36]);

    // 16. Tree felling wears Survival axe durability.
    let mut tsim = SimulationEngine::new(1212, TickConfig::default());
    tsim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    tsim.ensure_player_profile(1);
    tsim.player_modes.insert(1, GameMode::Survival);
    tsim.set_block(4, 19, 4, BLOCK_MEADOW_TURF);
    for dy in 0..4 {
        tsim.set_block(4, 20 + dy, 4, BLOCK_TIMBER_LOG);
    }
    tsim.set_block(4, 24, 4, BLOCK_LEAF_FOLIAGE);
    tsim.set_block(5, 23, 4, BLOCK_LEAF_FOLIAGE);
    tsim.set_block(3, 23, 4, BLOCK_LEAF_FOLIAGE);
    {
        let inv = tsim.player_inventories.get_mut(&1).unwrap();
        inv.slots = vec![None; INVENTORY_SLOTS];
        inv.slots[0] = Some(ItemStack {
            item_id: "aetherwork:iron_axe".into(),
            count: 1,
        });
        inv.selected_slot = 0;
    }
    assert!(tsim.harvest_or_break_block(1, 4, 20, 4).is_some());
    let after_id = tsim.player_inventories[&1].slots[0]
        .as_ref()
        .unwrap()
        .item_id
        .clone();
    let (cur, max) =
        parse_item_durability(&after_id).expect("axe should carry durability after felling tree");
    assert!(
        cur < max,
        "felling tree must wear axe durability ({cur}/{max})"
    );
}

#[test]
fn exposed_vertical_fluid_in_chunk_spills_and_cascades_while_contained_pool_stays_calm() {
    let reset_queues = |sim: &mut SimulationEngine| {
        for q in &mut sim.fluid_queues {
            q.clear();
        }
        for s in &mut sim.fluid_queue_sets {
            s.clear();
        }
    };

    // 1. Contained Water, Lava, and Crude Oil pools surrounded by solid banks stay calm.
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    for z in 0..16 {
        for x in 0..16 {
            sim.set_block(x, 19, z, BLOCK_STORM_SLATE);
            sim.set_block(x, 20, z, BLOCK_STORM_SLATE);
        }
    }
    sim.set_block(3, 20, 3, BLOCK_WATER);
    sim.set_block(7, 20, 7, BLOCK_LAVA);
    sim.set_block(12, 20, 12, BLOCK_CRUDE_OIL);
    // 2-block-tall BLOCK_RIVER_WATER waterfall curtain over plunge pool must not bloat sideways.
    sim.set_block(3, 20, 11, BLOCK_RIVER_WATER);
    sim.set_block(3, 21, 11, BLOCK_RIVER_WATER);
    sim.set_block(3, 22, 11, BLOCK_RIVER_WATER);
    reset_queues(&mut sim);
    sim.enqueue_unstable_fluids_in_chunk(0, 0);
    for kind in WorldFluidKind::ALL {
        assert!(
            sim.fluid_queue(kind).is_empty(),
            "contained {kind:?} pool or river waterfall curtain must not enqueue unstable cells"
        );
    }

    // 2. Exposed in-chunk vertical drops activate and cascade down to lower cavern floor.
    let mut csim = SimulationEngine::new(42_026, TickConfig::default());
    csim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    for z in 0..16 {
        for x in 0..16 {
            csim.set_block(x, 19, z, BLOCK_STORM_SLATE);
        }
    }
    // Build raised stone ledges strictly inside chunk (0, 0) away from borders.
    // Water ledge at (2..=3, 24, 3) -> open vertical drop at (4, 24, 3) down to y=20.
    csim.set_block(2, 23, 3, BLOCK_STORM_SLATE);
    csim.set_block(3, 23, 3, BLOCK_STORM_SLATE);
    csim.set_block(2, 24, 3, BLOCK_STORM_SLATE);
    csim.set_block(3, 24, 3, BLOCK_WATER);
    csim.set_block(3, 24, 2, BLOCK_STORM_SLATE);
    csim.set_block(3, 24, 4, BLOCK_STORM_SLATE);
    // Lava ledge at (7..=8, 24, 3) -> open vertical drop at (9, 24, 3) down to y=20.
    csim.set_block(7, 23, 3, BLOCK_VOLCANIC_BASALT);
    csim.set_block(8, 23, 3, BLOCK_VOLCANIC_BASALT);
    csim.set_block(7, 24, 3, BLOCK_VOLCANIC_BASALT);
    csim.set_block(8, 24, 3, BLOCK_LAVA);
    csim.set_block(8, 24, 2, BLOCK_VOLCANIC_BASALT);
    csim.set_block(8, 24, 4, BLOCK_VOLCANIC_BASALT);
    // Crude oil ledge at (11..=12, 24, 11) -> open vertical drop at (13, 24, 11) down to y=20.
    csim.set_block(11, 23, 11, BLOCK_TAR_SHALE);
    csim.set_block(12, 23, 11, BLOCK_TAR_SHALE);
    csim.set_block(11, 24, 11, BLOCK_TAR_SHALE);
    csim.set_block(12, 24, 11, BLOCK_CRUDE_OIL);
    csim.set_block(12, 24, 10, BLOCK_TAR_SHALE);
    csim.set_block(12, 24, 12, BLOCK_TAR_SHALE);
    // Solid-bed river water ledge at (2..=3, 24, 11) -> open vertical drop at (4, 24, 11) down to y=20.
    csim.set_block(2, 23, 11, BLOCK_RIVER_GRAVEL);
    csim.set_block(3, 23, 11, BLOCK_RIVER_GRAVEL);
    csim.set_block(2, 24, 11, BLOCK_STORM_SLATE);
    csim.set_block(3, 24, 11, BLOCK_RIVER_WATER);
    csim.set_block(3, 24, 10, BLOCK_STORM_SLATE);
    csim.set_block(3, 24, 12, BLOCK_STORM_SLATE);

    reset_queues(&mut csim);
    csim.enqueue_unstable_fluids_in_chunk(0, 0);
    for kind in WorldFluidKind::ALL {
        assert!(
            !csim.fluid_queue(kind).is_empty(),
            "exposed vertical drop for {kind:?} must enqueue unstable cells"
        );
    }
    for _ in 0..24 {
        csim.step_water_simulation(96);
        csim.step_lava_simulation(96);
        csim.step_oil_simulation(96);
    }
    assert!(
        is_water_block(csim.get_block(4, 20, 3)),
        "water should spill and cascade down to y=20"
    );
    assert!(
        is_lava_block(csim.get_block(9, 20, 3)),
        "lava should spill and cascade down to y=20"
    );
    assert!(
        is_crude_oil_block(csim.get_block(13, 20, 11)),
        "crude oil should spill and cascade down to y=20"
    );
    assert!(
        is_water_block(csim.get_block(4, 20, 11)),
        "solid-bed river water should spill and cascade down to y=20"
    );
}

#[test]
fn mantletite_is_unbreakable_across_survival_creative_set_block_fluids_and_explosions() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_inventories
        .get_mut(&1)
        .unwrap()
        .add_item("aetherwork:aetherium_pickaxe", 1);
    sim.set_block(4, 20, 6, BLOCK_STORM_SLATE);
    sim.set_block(5, 20, 6, BLOCK_PRESSURE_TANK);
    sim.set_block(6, 20, 6, BLOCK_MANTLETITE);

    // y = 0 is sealed with Mantletite and resists all break / overwrite attempts.
    assert_eq!(sim.get_block(4, 0, 6), BLOCK_MANTLETITE);
    sim.player_modes.insert(1, GameMode::Survival);
    assert!(sim.harvest_or_break_block(1, 4, 0, 6).is_none());
    assert!(sim
        .take_player_feedback(1)
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("unbreakable"));
    sim.player_modes.insert(1, GameMode::Creative);
    assert!(sim.harvest_or_break_block(1, 4, 0, 6).is_none());
    assert!(sim.set_block(4, 0, 6, BLOCK_AIR).is_none());
    assert_eq!(sim.get_block(4, 0, 6), BLOCK_MANTLETITE);

    // Mantletite placed above y = 0 is equally unbreakable in Survival, Creative, and set_block.
    assert_eq!(sim.get_block(6, 20, 6), BLOCK_MANTLETITE);
    sim.player_modes.insert(1, GameMode::Survival);
    assert!(sim.harvest_or_break_block(1, 6, 20, 6).is_none());
    assert!(sim
        .take_player_feedback(1)
        .unwrap_or_default()
        .to_ascii_lowercase()
        .contains("unbreakable"));
    sim.player_modes.insert(1, GameMode::Creative);
    assert!(sim.harvest_or_break_block(1, 6, 20, 6).is_none());
    assert!(sim.set_block(6, 20, 6, BLOCK_AIR).is_none());
    assert_eq!(sim.get_block(6, 20, 6), BLOCK_MANTLETITE);

    // WAILA readout reports Mantletite as unbreakable.
    let target = sim
        .describe_target_block(6, 20, 6)
        .expect("describe_target_block should describe Mantletite");
    assert_eq!(target.display_name, "Mantletite");
    assert!(
        target.detail.contains("UNBREAKABLE"),
        "WAILA detail should mention UNBREAKABLE, got: {}",
        target.detail
    );

    // Overpressurized PressureTank blast breaks adjacent slate while Mantletite survives.
    sim.pressure_tanks[0].steam_mb = 500.0;
    sim.pressure_tanks[0].pressure_psi = 450.0;
    sim.step_single_tick();
    assert!(sim.pressure_tanks.is_empty());
    assert_eq!(sim.get_block(4, 20, 6), BLOCK_AIR);
    assert_eq!(sim.get_block(6, 20, 6), BLOCK_MANTLETITE);
}

#[test]
fn kin_dictionary_covers_all_overworld_aquatic_and_cave_biomes_with_zero_stale_ids() {
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    let packs = content_loader::load_packs_from_dir(&packs_dir).expect("load packs");
    let base = packs
        .iter()
        .find(|p| p.manifest.as_ref().map(|m| m.id.as_str()) == Some("aetherwork_base"))
        .expect("aetherwork_base pack present");
    assert_eq!(base.kin.len(), 185);

    let mut valid_biomes: HashSet<String> = HashSet::new();
    for b in builtin_biomes() {
        valid_biomes.insert(b.id.clone());
    }
    for ab in AquaticBiome::ALL {
        valid_biomes.insert(ab.id().to_string());
    }
    for cb in CaveBiome::ALL {
        valid_biomes.insert(cb.id().to_string());
    }
    assert_eq!(valid_biomes.len(), 136 + 20 + 36);

    let mut covered: HashSet<String> = HashSet::new();
    for k in &base.kin {
        assert!(
            !k.preferred_biomes.is_empty(),
            "Kin {} must declare at least one preferred_biome",
            k.id
        );
        for b in &k.preferred_biomes {
            assert!(
                valid_biomes.contains(b),
                "Kin {} references stale/invalid biome ID '{b}'",
                k.id
            );
            covered.insert(b.clone());
        }
    }
    let missing: Vec<_> = valid_biomes.difference(&covered).cloned().collect();
    assert!(
        missing.is_empty(),
        "All 192 biomes must be covered by Kin preferred_biomes, missing: {missing:?}"
    );
}

#[test]
fn kin_ecology_respects_aquatic_cold_hot_and_seasonal_habitats() {
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    for pack in content_loader::load_packs_from_dir(&packs_dir).expect("load packs") {
        sim.register_pack(pack);
    }
    let biomes = sim.pack_biomes.clone();
    let snowy_biome = biomes
        .iter()
        .find(|b| b.id == "aetherwork:glacier_spires")
        .unwrap()
        .clone();
    let desert_biome = biomes
        .iter()
        .find(|b| b.id == "aetherwork:sunbaked_desert")
        .unwrap()
        .clone();
    let meadow_biome = biomes
        .iter()
        .find(|b| b.id == "aetherwork:temperate_meadow")
        .unwrap()
        .clone();
    let volcanic_biome = biomes
        .iter()
        .find(|b| b.id == "aetherwork:sulfur_caldera")
        .unwrap()
        .clone();

    // Aquatic habitats match temperature & biome type
    sim.calendar.current_season = Season::Summer;
    for _ in 0..40 {
        let (sid, _, elem, sec, _, _, _, arch, _, _, _) = sim.select_kin_for_habitat(
            &snowy_biome,
            Some(AquaticBiome::PolarPackIceSea),
            true,
            8,
            AquaticBiome::PolarPackIceSea.def().temperature_c,
            false,
            false,
        );
        assert!(
            kin_can_spawn_in_water(&sid, &elem, arch, 8),
            "polar sea spawn {sid} must be water-capable at depth 8"
        );
        assert!(
            !matches!(
                sid.as_str(),
                "aetherwork:coral_seahorse"
                    | "aetherwork:prism_manta"
                    | "aetherwork:coral_seadragon"
            ),
            "warm-reef species {sid} must not spawn in PolarPackIceSea"
        );
        let _ = sec;
    }
    for _ in 0..40 {
        let (sid, _, elem, sec, _, _, _, arch, _, _, _) = sim.select_kin_for_habitat(
            &desert_biome,
            Some(AquaticBiome::SunlitPrismReef),
            true,
            6,
            AquaticBiome::SunlitPrismReef.def().temperature_c,
            false,
            false,
        );
        assert!(kin_can_spawn_in_water(&sid, &elem, arch, 6));
        assert!(
            elem != "Frost" && sec.as_deref() != Some("Frost"),
            "Frost Kin {sid} must not spawn in warm SunlitPrismReef"
        );
    }
    for aq in [
        AquaticBiome::AbyssalBiolumeTrench,
        AquaticBiome::HydrothermalVentAbyss,
        AquaticBiome::LuminousLotusLake,
        AquaticBiome::EmeraldGorgeRiver,
    ] {
        let depth = if aq.body() == WaterBodyKind::Ocean {
            10
        } else {
            4
        };
        let (sid, _, elem, _, _, _, _, arch, _, _, _) = sim.select_kin_for_habitat(
            &meadow_biome,
            Some(aq),
            true,
            depth,
            aq.def().temperature_c,
            false,
            false,
        );
        assert!(
            kin_can_spawn_in_water(&sid, &elem, arch, depth),
            "{aq:?} spawned incompatible Kin {sid}"
        );
    }

    // Cold Snowy Winter: zero Ember/warm-only Flora spawns
    sim.calendar.current_season = Season::Winter;
    sim.weather = Weather::Blizzard;
    let snowy_temp = effective_temperature_c(&snowy_biome, Season::Winter, Weather::Blizzard);
    for _ in 0..40 {
        let (sid, _, elem, sec, _, _, _, _, _, _, _) =
            sim.select_kin_for_habitat(&snowy_biome, None, false, 0, snowy_temp, false, false);
        let is_ember = elem == "Ember" || sec.as_deref() == Some("Ember");
        assert!(
            !is_ember || sid == "aetherwork:cinderkit",
            "freezing winter blizzard should not spawn warm Ember Kin {sid}"
        );
        assert!(
            elem != "Flora" && sec.as_deref() != Some("Flora"),
            "freezing winter blizzard should not spawn Flora Kin {sid}"
        );
    }

    // Hot Desert & Volcanic Summer: zero Frost spawns
    sim.calendar.current_season = Season::Summer;
    sim.weather = Weather::Clear;
    let desert_temp = effective_temperature_c(&desert_biome, Season::Summer, Weather::Clear);
    for _ in 0..40 {
        let (sid, _, elem, sec, _, _, _, _, _, _, _) =
            sim.select_kin_for_habitat(&desert_biome, None, false, 0, desert_temp, false, false);
        assert!(
            elem != "Frost" && sec.as_deref() != Some("Frost"),
            "hot desert must not spawn Frost Kin {sid}"
        );
    }
    let volc_temp = effective_temperature_c(&volcanic_biome, Season::Summer, Weather::Clear);
    for _ in 0..40 {
        let (sid, _, elem, sec, _, _, _, _, _, _, _) =
            sim.select_kin_for_habitat(&volcanic_biome, None, false, 0, volc_temp, false, false);
        assert!(
            elem != "Frost" && sec.as_deref() != Some("Frost"),
            "volcanic caldera must not spawn Frost Kin {sid}"
        );
    }

    // Seasonal shift in Temperate Meadow: Winter excludes dormant Insectoid/Flora non-winter Kin
    sim.calendar.current_season = Season::Winter;
    sim.weather = Weather::Clear;
    let winter_meadow_temp = effective_temperature_c(&meadow_biome, Season::Winter, Weather::Clear);
    for _ in 0..40 {
        let (sid, _, elem, sec, _, _, _, arch, _, _, _) = sim.select_kin_for_habitat(
            &meadow_biome,
            None,
            false,
            0,
            winter_meadow_temp,
            false,
            false,
        );
        let def = sim.pack_kin.get(&sid).expect("pack kin def");
        let pref_win = def.preferred_seasons.iter().any(|s| s == "Winter");
        assert!(
            pref_win
                || (elem != "Flora"
                    && sec.as_deref() != Some("Flora")
                    && arch != KinBodyArchetype::Insectoid),
            "winter meadow spawned dormant non-winter species {sid}"
        );
    }
}

#[test]
fn lava_proximity_spawns_only_lava_adapted_kin_and_non_fire_stone_kin_panic_and_escape() {
    let mut sim = SimulationEngine::new(42_088, TickConfig::default());
    let packs_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs");
    for pack in content_loader::load_packs_from_dir(&packs_dir).expect("load packs") {
        sim.register_pack(pack);
    }
    sim.ensure_chunks_around(10, 10, 2);
    let meadow = sim
        .pack_biomes
        .iter()
        .find(|b| b.id == "aetherwork:temperate_meadow")
        .unwrap()
        .clone();

    // 1. Near-lava surface & cave spawn filters strictly pick lava-adapted Ember/volcanic-Stone Kin
    for _ in 0..40 {
        let (sid, _, _, _, _, _, _, _, _, _, _) =
            sim.select_kin_for_habitat(&meadow, None, false, 0, 20.0, true, false);
        let def = sim.pack_kin.get(&sid).expect("pack kin def");
        assert!(
            kin_is_lava_habitat_native(&def.id, &def.elements, &def.preferred_biomes),
            "near-lava surface spawn picked non-lava-adapted Kin {sid} ({:?})",
            def.elements
        );
    }
    for _ in 0..40 {
        let (sid, _, _, _, _, _, _, _, _, _, _) =
            sim.select_kin_for_cave_biome(CaveBiome::MagmaVent, true);
        let def = sim.pack_kin.get(&sid).expect("pack kin def");
        assert!(
            kin_is_lava_habitat_native(&def.id, &def.elements, &def.preferred_biomes),
            "near-lava cave spawn picked non-lava-adapted Kin {sid} ({:?})",
            def.elements
        );
    }

    // Build a flat stone platform at y = 200 with a recessed 5x5 lava pool at x=166..=170, z=166..=170, y=200
    for wx in 158..=178 {
        for wz in 158..=178 {
            for wy in 198..=205 {
                let b = if wy <= 199 {
                    BLOCK_STORM_SLATE
                } else if wy == 200 && (166..=170).contains(&wx) && (166..=170).contains(&wz) {
                    BLOCK_LAVA
                } else {
                    BLOCK_AIR
                };
                sim.set_block(wx, wy, wz, b);
            }
        }
    }
    // Surround pool edges slightly lower/equal with solid stone rim at y=200
    for wx in 158..=178 {
        for wz in 158..=178 {
            if !((166..=170).contains(&wx) && (166..=170).contains(&wz)) {
                sim.set_block(wx, 200, wz, BLOCK_STORM_SLATE);
            }
        }
    }

    sim.ensure_player_profile(1);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Observer".into(),
            pos: [162.0, 201.0 + PLAYER_EYE_HEIGHT, 162.0],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.player_partner_summoned.insert(1, false);
    sim.wild_kin.clear();

    // 2. Non-fire/non-stone wild Kin in lava panics, takes damage, and escapes onto dry stone
    let mk_wild = |id: u64,
                   sid: &str,
                   name: &str,
                   el: &str,
                   sec: Option<&str>,
                   arch: KinBodyArchetype,
                   x: f32,
                   y: f32,
                   z: f32| WildKinEntity {
        id,
        species_id: sid.into(),
        name: name.into(),
        primary_element: el.into(),
        secondary_element: sec.map(String::from),
        dex_number: 1,
        rarity: KinRarity::Common,
        disposition: KinDisposition::Docile,
        aggression_tendency: 0.1,
        body_archetype: arch,
        size_scale: 1.0,
        attack_damage: 6.0,
        attack_cooldown_ticks: 0,
        level: 5,
        pos: [x, y, z],
        yaw: 0.0,
        hp: 40,
        max_hp: 40,
        behavior: KinBehavior::Walking,
        behavior_ticks: 60,
    };
    sim.wild_kin.push(mk_wild(
        5001,
        "aetherwork:volt_hare",
        "Volt Hare",
        "Volt",
        None,
        KinBodyArchetype::Rabbit,
        168.5,
        200.0,
        168.5,
    ));
    sim.wild_kin.push(mk_wild(
        5002,
        "aetherwork:cinderkit",
        "Cinderkit",
        "Ember",
        None,
        KinBodyArchetype::Feline,
        167.5,
        200.0,
        167.5,
    ));
    sim.wild_kin.push(mk_wild(
        5003,
        "aetherwork:basalt_roll",
        "Basalt Roll",
        "Stone",
        None,
        KinBodyArchetype::Golem,
        169.5,
        200.0,
        169.5,
    ));

    let mut hare_panicked = false;
    let mut hare_took_damage = false;
    let mut hare_escaped = false;
    for _ in 0..80 {
        sim.step_single_tick();
        if let Some(h) = sim.wild_kin.iter().find(|k| k.id == 5001) {
            if h.behavior == KinBehavior::Panicking {
                hare_panicked = true;
            }
            if h.hp < h.max_hp {
                hare_took_damage = true;
            }
            if sim.is_pos_in_lava_hazard(h.pos) == (false, false) {
                hare_escaped = true;
            }
        }
        if let Some(c) = sim.wild_kin.iter().find(|k| k.id == 5002) {
            assert_eq!(c.hp, c.max_hp, "Ember Kin must take 0 lava damage");
            assert_ne!(
                c.behavior,
                KinBehavior::Panicking,
                "Ember Kin must not panic in lava"
            );
        }
        if let Some(b) = sim.wild_kin.iter().find(|k| k.id == 5003) {
            assert_eq!(b.hp, b.max_hp, "Stone Kin must take 0 lava damage");
            assert_ne!(
                b.behavior,
                KinBehavior::Panicking,
                "Stone Kin must not panic in lava"
            );
        }
    }
    assert!(
        hare_panicked,
        "Non-fire/non-stone wild Kin must panic in lava"
    );
    assert!(
        hare_took_damage,
        "Non-fire/non-stone wild Kin must take lava damage"
    );
    assert!(
        hare_escaped,
        "Panicking wild Kin must escape out of the lava pool"
    );

    // 3. Non-fire/non-stone partner Kin panics, takes synced roster HP damage, and escapes
    sim.wild_kin.clear();
    let mut volt_partner = KinInstance::starter_default(99_001);
    volt_partner.species_id = "aetherwork:volt_hare".into();
    volt_partner.name = "Volt Hare".into();
    volt_partner.elements = vec!["Volt".into()];
    volt_partner.body_archetype = KinBodyArchetype::Rabbit;
    volt_partner.hp = 40;
    volt_partner.max_hp = 40;
    sim.player_rosters.insert(1, vec![volt_partner]);
    sim.player_partner_roster_idx.insert(1, 0);
    sim.player_partner_summoned.insert(1, true);
    sim.partner_kin.insert(
        1,
        PartnerKinEntity {
            owner_player_id: 1,
            kin_uid: 99_001,
            species_id: "aetherwork:volt_hare".into(),
            name: "Volt Hare".into(),
            primary_element: "Volt".into(),
            secondary_element: None,
            body_archetype: KinBodyArchetype::Rabbit,
            size_scale: 0.92,
            nature: KinNature::Brave,
            friendliness: 50,
            level: 5,
            hp: 40,
            max_hp: 40,
            pos: [168.5, 200.0, 168.5],
            yaw: 0.0,
            behavior: KinBehavior::Walking,
            action_state: PartnerActionState::Following,
            ride_capability: KinRideCapability::None,
            attack_anim_ticks: 0,
            last_action_text: None,
        },
    );
    let mut partner_panicked = false;
    let mut partner_escaped = false;
    for _ in 0..45 {
        sim.step_single_tick();
        if let Some(p) = sim.partner_kin.get(&1) {
            if p.action_state == PartnerActionState::Panicking
                && p.behavior == KinBehavior::Panicking
            {
                partner_panicked = true;
            }
            if sim.is_pos_in_lava_hazard(p.pos) == (false, false) {
                partner_escaped = true;
            }
        }
    }
    assert!(
        partner_panicked,
        "Non-fire/non-stone partner Kin must panic in lava"
    );
    assert!(
        partner_escaped,
        "Non-fire/non-stone partner Kin must escape lava"
    );
    let roster_hp = sim.player_rosters[&1][0].hp;
    assert!(
        roster_hp < 40,
        "Partner lava damage must sync to player roster (hp={roster_hp})"
    );

    // 4. Non-lava-tolerant wild Kin walking directly toward lava turns away instead of entering
    sim.partner_kin.clear();
    sim.player_partner_summoned.insert(1, false);
    sim.wild_kin.push(mk_wild(
        5004,
        "aetherwork:mossling",
        "Mossling",
        "Flora",
        None,
        KinBodyArchetype::Flora,
        165.4,
        201.0,
        168.5,
    ));
    sim.wild_kin[0].yaw = 0.0; // Facing +X directly toward lava pool at x=166
    sim.wild_kin[0].behavior_ticks = 200;
    for _ in 0..25 {
        sim.step_single_tick();
    }
    let moss = sim
        .wild_kin
        .iter()
        .find(|k| k.id == 5004)
        .expect("mossling alive");
    assert_eq!(
        sim.is_pos_in_lava_hazard(moss.pos),
        (false, false),
        "Walking Flora Kin must steer away from lava rather than stepping in (pos={:?})",
        moss.pos
    );
}

#[test]
fn phase1_audit_kin_crafting_crusher_and_reset_regressions() {
    // 1. Frost/Flora hybrids and non-Ember Tide+Stone hybrids must NOT be lava tolerant.
    assert!(!kin_is_lava_tolerant("Ember", Some("Frost")));
    assert!(!kin_is_lava_tolerant("Stone", Some("Flora")));
    assert!(!kin_is_lava_tolerant("Tide", Some("Stone")));
    assert!(kin_is_lava_tolerant("Ember", Some("Stone")));
    assert!(kin_is_lava_tolerant("Ember", Some("Tide")));
    assert!(!kin_is_lava_habitat_native(
        "aetherwork:abyss_ammonite",
        &["Tide".into(), "Stone".into()],
        &["aetherwork:hydrothermal_vent_abyss".into()],
    ));
    assert!(kin_can_fly(
        "aetherwork:sky_serpent",
        KinBodyArchetype::Serpent
    ));
    assert!(!kin_can_swim(
        "aetherwork:sulfur_newt",
        "Ember",
        KinBodyArchetype::Amphibian
    ));
    assert!(!kin_can_swim(
        "aetherwork:shingle_crab",
        "Tide",
        KinBodyArchetype::Crustacean
    ));
    assert!(!kin_can_swim(
        "aetherwork:coral_hermit",
        "Tide",
        KinBodyArchetype::Crustacean
    ));
    assert!((elemental_multiplier("Draconic", &["Aether".into()]) - 1.5).abs() < 1e-4);
    assert!((elemental_multiplier("Mystic", &["Shadow".into()]) - 1.5).abs() < 1e-4);

    // 2. All 5 missing Crushing Mill recipes + secondary byproducts resolve cleanly.
    let crusher = KineticMachine::new(
        "test:crusher",
        BlockPos { x: 0, y: 10, z: 0 },
        KineticAxis::X,
        KineticMachineKind::Crusher,
    );
    for input in [
        "aetherwork:thermal_vent",
        "aetherwork:aether_crystal_spire",
        "aetherwork:aether_crystal_cluster",
        "aetherwork:solar_aether_crystal",
        "aetherwork:void_aether_crystal",
    ] {
        assert!(
            crusher.resolve_recipe(input).is_some(),
            "missing crusher recipe for {input}"
        );
    }
    assert_eq!(
        crusher.resolve_secondary_output("aetherwork:precursor_alloy"),
        Some(("aetherwork:tin_dust", 1, 0.5))
    );
    assert_eq!(
        crusher.resolve_secondary_output("aetherwork:surge_conduit"),
        Some(("aetherwork:aetherium_shard", 1, 0.5))
    );

    // 3. Fainted partner Kin cannot be summoned or mounted.
    let mut sim = SimulationEngine::new(101, TickConfig::default());
    sim.ensure_player_profile(1);
    sim.player_partner_summoned.insert(1, false);
    sim.player_rosters.get_mut(&1).unwrap()[0].hp = 0;
    assert!(sim.toggle_partner_summon(1).is_err());
    assert!(sim.toggle_mount_partner(1).is_err());

    // 4. dy == 0 lava escape never sinks non-flying Kin downward into lava.
    sim.ensure_chunk(0, 0);
    for dx in -4..=4 {
        for dz in -4..=4 {
            sim.set_block(dx, 199, dz, BLOCK_STORM_SLATE);
            sim.set_block(
                dx,
                200,
                dz,
                if dx.abs() <= 1 && dz.abs() <= 1 {
                    BLOCK_LAVA
                } else {
                    BLOCK_AIR
                },
            );
            sim.set_block(dx, 201, dz, BLOCK_AIR);
            sim.set_block(dx, 202, dz, BLOCK_AIR);
        }
    }
    sim.player_rosters.get_mut(&1).unwrap()[0].hp = 20;
    sim.player_partner_summoned.insert(1, true);
    sim.players.insert(
        1,
        RemotePlayerState {
            id: 1,
            name: "Test".into(),
            pos: [0.5, 200.0 + PLAYER_EYE_HEIGHT, 0.5],
            yaw: 0.0,
            pitch: 0.0,
            character: PlayerCharacterProfile::default(),
        },
    );
    sim.partner_kin.insert(
        1,
        PartnerKinEntity {
            owner_player_id: 1,
            kin_uid: sim.player_rosters[&1][0].uid,
            species_id: "aetherwork:spark_hare".into(),
            name: "Spark Hare".into(),
            primary_element: "Volt".into(),
            secondary_element: None,
            body_archetype: KinBodyArchetype::Rabbit,
            size_scale: 0.9,
            nature: KinNature::Brave,
            friendliness: 50,
            level: 5,
            hp: 20,
            max_hp: 20,
            pos: [0.5, 200.0, 0.5],
            yaw: 0.0,
            behavior: KinBehavior::Walking,
            action_state: PartnerActionState::Following,
            ride_capability: KinRideCapability::None,
            attack_anim_ticks: 0,
            last_action_text: None,
        },
    );
    sim.step_single_tick();
    let p_after = sim.partner_kin.get(&1).expect("partner remains");
    assert!(
        p_after.pos[1] >= 199.99,
        "dy==0 lava escape must not sink partner downward, got y={}",
        p_after.pos[1]
    );

    // 5. reset_world_for_gen clears archived_chunks, planted_saplings, maturing_flora.
    sim.archived_chunks
        .insert((0, 0), std::sync::Arc::new(Vec::new()));
    sim.planted_saplings.push(PlantedSapling {
        pos: BlockPos { x: 0, y: 10, z: 0 },
        block_id: BLOCK_TIMBER_SAPLING,
        growth_ticks: 0,
        required_ticks: 100,
    });
    sim.maturing_flora.insert(BlockPos { x: 1, y: 10, z: 1 }, 5);
    sim.reset_world_for_gen(202, 256);
    assert!(sim.archived_chunks.is_empty());
    assert!(sim.planted_saplings.is_empty());
    assert!(sim.maturing_flora.is_empty());
}

#[test]
fn phase2_audit_river_overflow_vertical_lava_and_alpine_tarn() {
    // 1. sample_river_from_segments handles far coordinates (wx=50_000, wz=50_000) without i32 overflow.
    let dummy_seg = crate::waterways::RiverSegment {
        x0: 49_990.0,
        z0: 49_990.0,
        x1: 50_010.0,
        z1: 50_010.0,
        y0: 1005,
        y1: 1002,
        w0: 6.0,
        w1: 6.0,
        d0: 4,
        d1: 4,
        b0: 1.0,
        b1: 1.0,
        s0: 0.8,
        s1: 0.8,
        flow_xz: [0.707, 0.707],
        min_x: 49_970,
        max_x: 50_030,
        min_z: 49_970,
        max_z: 50_030,
    };
    let rs = crate::waterways::sample_river_from_segments(&[dummy_seg], 50_000, 50_000);
    assert!(
        rs.is_some(),
        "far-world river sample must not overflow i32 exclusion check"
    );

    // 2. Lava directly below ice & crude oil melts/ignites; water wakes lava directly above.
    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    for z in 0..16 {
        for x in 0..16 {
            sim.set_block(x, 19, z, BLOCK_STORM_SLATE);
        }
    }
    // Lava at (3, 20, 3) directly below ice at (3, 21, 3)
    sim.set_block(3, 20, 3, BLOCK_LAVA);
    sim.set_block(3, 21, 3, BLOCK_ICE);
    // Lava at (7, 20, 3) directly below crude oil at (7, 21, 3)
    sim.set_block(7, 20, 3, BLOCK_LAVA);
    sim.set_block(7, 21, 3, BLOCK_CRUDE_OIL);
    // Water at (11, 20, 3) directly below lava at (11, 21, 3) (water wakes lava above)
    sim.set_block(11, 20, 3, BLOCK_WATER);
    sim.set_block(11, 21, 3, BLOCK_LAVA);
    sim.fluid_queue_mut(WorldFluidKind::Lava).clear();
    sim.fluid_queue_mut(WorldFluidKind::Water).clear();
    sim.fluid_queue_mut(WorldFluidKind::Lava)
        .push_back((3, 20, 3));
    sim.fluid_queue_mut(WorldFluidKind::Lava)
        .push_back((7, 20, 3));
    sim.fluid_queue_mut(WorldFluidKind::Water)
        .push_back((11, 20, 3));
    for _ in 0..4 {
        sim.step_single_tick();
    }
    assert_ne!(
        sim.get_block(3, 21, 3),
        BLOCK_ICE,
        "lava directly below ice must melt it"
    );
    assert_eq!(
        sim.get_block(7, 21, 3),
        BLOCK_MAGMA_CRUST,
        "lava directly below crude oil must char it to magma crust"
    );
    assert_eq!(
        sim.get_block(11, 20, 3),
        BLOCK_STORM_SLATE,
        "water must wake lava directly above it to turn water into storm slate"
    );

    // 3. find_nearest_aquatic_biome locates highland MirrorAlpineTarn.
    let found = crate::aquatic::find_nearest_aquatic_biome(
        42_026,
        2_000,
        0,
        0,
        crate::aquatic::AquaticBiome::MirrorAlpineTarn,
        4_000,
    );
    assert!(
        found.is_some(),
        "find_nearest_aquatic_biome must locate MirrorAlpineTarn without sea_level+8 reject"
    );
}

#[test]
fn custom_pack_crusher_and_food_oven_recipes_execute_end_to_end() {
    use content_loader::{RecipeDefPack, RecipeIngredientPack, RecipeOutputPack};
    let recipes = vec![
        RecipeDefPack {
            id: "test_mod:crush_test_gem".into(),
            name: None,
            machine_id: "aetherwork:crushing_mill".into(),
            inputs: vec![RecipeIngredientPack {
                item_id: "test_mod:raw_gem".into(),
                count: 1,
            }],
            outputs: vec![
                RecipeOutputPack {
                    item_id: "test_mod:gem_dust".into(),
                    count: 2,
                    chance: 1.0,
                },
                RecipeOutputPack {
                    item_id: "test_mod:gem_shard".into(),
                    count: 1,
                    chance: 0.5,
                },
            ],
            duration_ticks: 40,
            tier: 0,
            category: "Machinery".into(),
            unlocked_by_default: true,
            description: String::new(),
        },
        RecipeDefPack {
            id: "test_mod:bake_star_tart".into(),
            name: None,
            machine_id: "aetherwork:food_oven".into(),
            inputs: vec![RecipeIngredientPack {
                item_id: "test_mod:raw_tart".into(),
                count: 1,
            }],
            outputs: vec![RecipeOutputPack {
                item_id: "test_mod:baked_tart".into(),
                count: 1,
                chance: 1.0,
            }],
            duration_ticks: 40,
            tier: 0,
            category: "Cooking".into(),
            unlocked_by_default: true,
            description: String::new(),
        },
    ];

    // 1. Crusher resolves primary + secondary byproduct from pack recipe.
    let mut mill = KineticMachine::new(
        "m_custom",
        BlockPos { x: 0, y: 20, z: 0 },
        KineticAxis::X,
        KineticMachineKind::Crusher,
    );
    assert!(mill.try_insert_input_with_recipes("test_mod:raw_gem", 1, &recipes));
    let sec = mill.resolve_secondary_output_with_packs("test_mod:raw_gem", &recipes);
    assert_eq!(sec, Some(("test_mod:gem_shard".into(), 1, 0.5)));
    let mut completed = false;
    for _ in 0..80 {
        if mill.tick_with_recipes(64.0, 0.05, &recipes) {
            completed = true;
            break;
        }
    }
    assert!(completed, "Crusher must complete custom pack recipe");
    assert_eq!(mill.output_item, Some(("test_mod:gem_dust".into(), 2)));

    // 2. FoodOven accepts, cooks, and exits custom pack recipe.
    let mut oven = FoodOven::new(
        "ov_custom",
        BlockPos { x: 2, y: 20, z: 0 },
        KineticAxis::X,
        1,
    );
    oven.target_temp_c = 185.0;
    oven.current_temp_c = 185.0;
    oven.fuel_remaining_sec = 40.0;
    assert!(oven.try_insert_item_with_recipes("test_mod:raw_tart", 1, &recipes));
    let mut exited = Vec::new();
    for _ in 0..200 {
        let e = oven.tick(64.0, 0.05);
        if !e.is_empty() {
            exited.extend(e);
            break;
        }
    }
    assert_eq!(exited, vec![("test_mod:baked_tart".into(), 1)]);
}

#[test]
fn custom_blocks_json_registers_places_lit_waila_and_preserves_builtin_ids() {
    let base_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs/aetherwork_base");
    let base_pack =
        content_loader::load_pack_concurrent(&base_dir).expect("aetherwork_base must load");
    let example_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/packs/example_blockbench_mod");
    let example_pack = content_loader::load_pack_concurrent(&example_dir)
        .expect("example_blockbench_mod must load");

    let mut sim = SimulationEngine::new(42_026, TickConfig::default());
    sim.chunks.insert((0, 0), VoxelChunk::new_empty(0, 0));
    sim.register_pack(base_pack);
    sim.register_pack(example_pack);

    // Base pack blocks must stay on built-in IDs (< MAX_BUILTIN_BLOCK_ID).
    for builtin_name in [
        "aetherwork:brass_casing",
        "aetherwork:aether_glass",
        "aetherwork:storm_slate",
        "aetherwork:rich_loam",
        "aetherwork:copper_coil_block",
        "aetherwork:aether_crystal",
        "aetherwork:ice",
    ] {
        let bid = sim
            .resolve_block_id_for_item(builtin_name)
            .expect("base pack block should resolve");
        assert!(
            (bid as usize) < MAX_BUILTIN_BLOCK_ID,
            "{builtin_name} must stay on built-in ID, got {bid}"
        );
        assert_eq!(mod_block_id_by_name(builtin_name), None);
    }

    // Custom block allocates dynamic ID in MOD_BLOCK_ID_START..=MOD_BLOCK_ID_MAX.
    let orrery_id = sim
        .resolve_block_id_for_item("example_blockbench_mod:aether_orrery")
        .expect("aether_orrery must resolve via placeable_block");
    assert!(orrery_id >= MOD_BLOCK_ID_START && orrery_id <= MOD_BLOCK_ID_MAX);
    assert!(is_block_collidable(orrery_id));
    assert!(!is_block_opaque(orrery_id));
    assert_eq!(block_light_emission(orrery_id), 8);
    assert!((block_base_hardness_secs(orrery_id) - 3.0).abs() < 1e-4);
    assert!(block_def(orrery_id).has(BFLAG_CUSTOM_FIXTURE));
    assert_eq!(
        sim.resolve_item_for_block(orrery_id).as_deref(),
        Some("example_blockbench_mod:aether_orrery")
    );

    sim.set_block(4, 20, 4, orrery_id);
    let waila = sim
        .describe_target_block(4, 20, 4)
        .expect("WAILA must describe custom mod block");
    assert_eq!(waila.display_name, "Aether Orrery");
    assert_eq!(waila.namespace, "example_blockbench_mod");
}
