//! Aetherwork world driver for `win32-voxel`:
//! - Loads `assets/packs/aetherwork_base` content pack and 129-layer block texture atlas
//! - Runs `engine_core::SimulationEngine` (20 TPS) + `PlayerPhysicsState` walk/fly physics
//! - Parallel chunk generation & greedy meshing on a rayon pool with `crossbeam_channel`
//! - Voxel DDA raycast break (left click) & place (right click) with immediate dirty remesh
//! - Optional encrypted TCP multiplayer client via `aetherwork_net` (`--connect host:port`)
//! - Supports both native Win32 + DXGI 1.2 interactive window and offscreen D3D11 screenshots

use std::{
    collections::{HashMap, HashSet},
    net::TcpStream,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
};

use aetherwork_net::{ClientMessage, ServerMessage, client_handshake};
use crossbeam_channel::{Receiver, Sender, unbounded};
use engine_core::{
    BLOCK_AIR, BLOCK_BRASS_CASING, BLOCK_STORM_SLATE, CHUNK_SIZE_X, CHUNK_SIZE_Y, CHUNK_SIZE_Z,
    GameMode, PlayerPhysicsState, SimulationEngine, TickConfig, VoxelChunk,
    generate_chunk_with_biomes_and_ceiling, is_block_collidable, is_block_solid, is_water_block,
    sample_surface_height_with_ceiling, world_to_chunk_coord,
};
use voxel_mesh::{
    ChunkCoord, ChunkMesh,
    graphics::{DayNightLightingState, GraphicsPreset, GraphicsSettings},
    math::Camera,
    mesher::{ChunkNeighbors, mesh_chunk_with_seed_and_ceiling},
    packs::BlockTextureAtlas,
};
use win32_platform::{PlatformWindow, QpcTimer, key};
use win32_renderer::{
    D3D11Context,
    aether::{AETHER_COLOR_FORMAT, AetherFrameParams, AetherRenderer},
};

use crate::{Cli, HarnessConfig};

const MAX_NET_FRAME_BYTES: usize = 16 * 1024 * 1024;

struct NetBridge {
    tx: Sender<ClientMessage>,
    rx: Receiver<ServerMessage>,
    welcome_seed: u64,
    welcome_ceiling: u32,
    welcome_spawn: [f32; 3],
}

impl NetBridge {
    fn connect(addr: &str, player_name: &str) -> Result<Self, String> {
        let stream = TcpStream::connect(addr)
            .map_err(|e| format!("failed to connect to Aetherwork server {addr}: {e}"))?;
        let reader_stream = stream
            .try_clone()
            .map_err(|e| format!("failed to clone TCP stream: {e}"))?;
        let writer_stream = stream;

        let (mut enc_reader, mut enc_writer, fingerprint) =
            client_handshake(reader_stream, writer_stream)
                .map_err(|e| format!("aetherwork_net handshake failed: {e}"))?;
        tracing::info!("Connected to Aetherwork server (fingerprint={fingerprint})");

        enc_writer
            .send(&ClientMessage::Hello {
                player_name: player_name.to_string(),
                auth_token: None,
                password: None,
                loaded_packs: Vec::new(),
            })
            .map_err(|e| format!("failed to send Hello: {e}"))?;

        let (welcome_seed, welcome_ceiling, welcome_spawn) = loop {
            let msg: ServerMessage = enc_reader
                .recv(MAX_NET_FRAME_BYTES)
                .map_err(|e| format!("failed waiting for Welcome: {e}"))?;
            if let ServerMessage::Welcome {
                world_seed,
                world_ceiling,
                spawn_pos,
                ..
            } = msg
            {
                break (world_seed, world_ceiling, spawn_pos);
            }
        };

        let (out_tx, out_rx) = unbounded::<ClientMessage>();
        let (in_tx, in_rx) = unbounded::<ServerMessage>();

        thread::Builder::new()
            .name("aether-net-tx".to_string())
            .spawn(move || {
                while let Ok(msg) = out_rx.recv() {
                    if enc_writer.send(&msg).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("spawn net tx failed: {e}"))?;

        thread::Builder::new()
            .name("aether-net-rx".to_string())
            .spawn(move || {
                while let Ok(msg) = enc_reader.recv::<ServerMessage>(MAX_NET_FRAME_BYTES) {
                    if in_tx.send(msg).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("spawn net rx failed: {e}"))?;

        Ok(Self {
            tx: out_tx,
            rx: in_rx,
            welcome_seed,
            welcome_ceiling,
            welcome_spawn,
        })
    }
}

struct ChunkStreamer {
    world_seed: u64,
    world_ceiling: u32,
    biomes: Arc<Vec<content_loader::BiomeDefPack>>,
    chunk_cache: HashMap<ChunkCoord, Arc<VoxelChunk>>,
    gen_in_flight: HashSet<ChunkCoord>,
    mesh_in_flight: HashSet<ChunkCoord>,
    dirty_mesh: HashSet<ChunkCoord>,
    gen_tx: Sender<(ChunkCoord, Arc<VoxelChunk>)>,
    gen_rx: Receiver<(ChunkCoord, Arc<VoxelChunk>)>,
    mesh_tx: Sender<(ChunkCoord, ChunkMesh)>,
    mesh_rx: Receiver<(ChunkCoord, ChunkMesh)>,
    pool: rayon::ThreadPool,
}

impl ChunkStreamer {
    fn new(world_seed: u64, world_ceiling: u32, biomes: Vec<content_loader::BiomeDefPack>) -> Self {
        let (gen_tx, gen_rx) = unbounded();
        let (mesh_tx, mesh_rx) = unbounded();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(std::thread::available_parallelism().map_or(4, |n| n.get().min(8)))
            .thread_name(|i| format!("aether-worker-{i}"))
            .build()
            .expect("build rayon pool");
        Self {
            world_seed,
            world_ceiling,
            biomes: Arc::new(biomes),
            chunk_cache: HashMap::new(),
            gen_in_flight: HashSet::new(),
            mesh_in_flight: HashSet::new(),
            dirty_mesh: HashSet::new(),
            gen_tx,
            gen_rx,
            mesh_tx,
            mesh_rx,
            pool,
        }
    }

    fn neighbors_for(&self, coord: ChunkCoord) -> ChunkNeighbors {
        let get = |dx, dz| {
            self.chunk_cache
                .get(&ChunkCoord {
                    cx: coord.cx + dx,
                    cz: coord.cz + dz,
                })
                .cloned()
        };
        ChunkNeighbors {
            neg_x: get(-1, 0),
            pos_x: get(1, 0),
            neg_z: get(0, -1),
            pos_z: get(0, 1),
            neg_x_neg_z: get(-1, -1),
            pos_x_neg_z: get(1, -1),
            neg_x_pos_z: get(-1, 1),
            pos_x_pos_z: get(1, 1),
        }
    }

    fn mark_dirty_with_neighbors(&mut self, coord: ChunkCoord) {
        for dz in -1..=1 {
            for dx in -1..=1 {
                let c = ChunkCoord {
                    cx: coord.cx + dx,
                    cz: coord.cz + dz,
                };
                if self.chunk_cache.contains_key(&c) {
                    self.dirty_mesh.insert(c);
                }
            }
        }
    }

    fn sync_chunk_from_sim(&mut self, sim: &SimulationEngine, coord: ChunkCoord) {
        if let Some(chunk) = sim.chunks.get(&(coord.cx, coord.cz)) {
            self.chunk_cache.insert(coord, Arc::new(chunk.clone()));
            self.mark_dirty_with_neighbors(coord);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pump_streaming(
        &mut self,
        center: ChunkCoord,
        radius: i32,
        sim: &mut SimulationEngine,
        ctx: &D3D11Context,
        renderer: &mut AetherRenderer,
        max_gen_dispatch: usize,
        max_mesh_dispatch: usize,
        max_gpu_uploads: usize,
    ) -> usize {
        while let Ok((coord, chunk_arc)) = self.gen_rx.try_recv() {
            self.gen_in_flight.remove(&coord);
            sim.chunks
                .insert((coord.cx, coord.cz), (*chunk_arc).clone());
            self.chunk_cache.insert(coord, chunk_arc);
            self.mark_dirty_with_neighbors(coord);
        }

        let mut uploaded = 0usize;
        while uploaded < max_gpu_uploads {
            let Ok((coord, mesh)) = self.mesh_rx.try_recv() else {
                break;
            };
            self.mesh_in_flight.remove(&coord);
            if self.chunk_cache.contains_key(&coord) {
                renderer.upload_chunk(ctx, coord, &mesh);
                uploaded += 1;
            }
        }

        let evict_r = radius + 2;
        let to_evict: Vec<ChunkCoord> = self
            .chunk_cache
            .keys()
            .copied()
            .filter(|c| (c.cx - center.cx).abs().max((c.cz - center.cz).abs()) > evict_r)
            .collect();
        for c in to_evict {
            self.chunk_cache.remove(&c);
            self.dirty_mesh.remove(&c);
            sim.chunks.remove(&(c.cx, c.cz));
            renderer.remove_chunk(c);
        }

        let gen_r = radius + 1;
        let mut missing = Vec::new();
        for dz in -gen_r..=gen_r {
            for dx in -gen_r..=gen_r {
                let c = ChunkCoord {
                    cx: center.cx + dx,
                    cz: center.cz + dz,
                };
                if !self.chunk_cache.contains_key(&c) && !self.gen_in_flight.contains(&c) {
                    missing.push((dx * dx + dz * dz, c));
                }
            }
        }
        missing.sort_by_key(|&(d2, _)| d2);
        for (_, c) in missing.into_iter().take(max_gen_dispatch) {
            if let Some(existing) = sim.chunks.get(&(c.cx, c.cz)) {
                self.chunk_cache.insert(c, Arc::new(existing.clone()));
                self.mark_dirty_with_neighbors(c);
                continue;
            }
            self.gen_in_flight.insert(c);
            let tx = self.gen_tx.clone();
            let seed = self.world_seed;
            let ceil = self.world_ceiling;
            let biomes = Arc::clone(&self.biomes);
            self.pool.spawn(move || {
                let chunk = generate_chunk_with_biomes_and_ceiling(seed, ceil, c.cx, c.cz, &biomes);
                let _ = tx.send((c, Arc::new(chunk)));
            });
        }

        let mut mesh_candidates: Vec<(i32, ChunkCoord)> = self
            .dirty_mesh
            .iter()
            .copied()
            .filter(|c| {
                (c.cx - center.cx).abs().max((c.cz - center.cz).abs()) <= radius
                    && !self.mesh_in_flight.contains(c)
                    && self.chunk_cache.contains_key(c)
            })
            .map(|c| {
                let dx = c.cx - center.cx;
                let dz = c.cz - center.cz;
                (dx * dx + dz * dz, c)
            })
            .collect();
        mesh_candidates.sort_by_key(|&(d2, _)| d2);

        for (_, c) in mesh_candidates.into_iter().take(max_mesh_dispatch) {
            self.dirty_mesh.remove(&c);
            self.mesh_in_flight.insert(c);
            let chunk = Arc::clone(self.chunk_cache.get(&c).expect("chunk cached"));
            let neighbors = self.neighbors_for(c);
            let tx = self.mesh_tx.clone();
            let seed = self.world_seed;
            let ceil = self.world_ceiling;
            self.pool.spawn(move || {
                let (coord, mesh) =
                    mesh_chunk_with_seed_and_ceiling(seed, ceil, &chunk, &neighbors);
                let _ = tx.send((coord, mesh));
            });
        }

        uploaded
    }

    fn prime_blocking(
        &mut self,
        center: ChunkCoord,
        radius: i32,
        sim: &mut SimulationEngine,
        ctx: &D3D11Context,
        renderer: &mut AetherRenderer,
    ) {
        let target_chunks = ((2 * radius + 1) * (2 * radius + 1)) as usize;
        loop {
            self.pump_streaming(center, radius, sim, ctx, renderer, 64, 64, 64);
            let ready_mesh_count = (-radius..=radius)
                .flat_map(|dz| {
                    (-radius..=radius).map(move |dx| ChunkCoord {
                        cx: center.cx + dx,
                        cz: center.cz + dz,
                    })
                })
                .filter(|c| self.chunk_cache.contains_key(c))
                .count();
            if ready_mesh_count >= target_chunks
                && self.gen_in_flight.is_empty()
                && self.mesh_in_flight.is_empty()
                && self
                    .dirty_mesh
                    .iter()
                    .all(|c| (c.cx - center.cx).abs().max((c.cz - center.cz).abs()) > radius)
            {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

fn raycast_voxel(
    sim: &SimulationEngine,
    origin: [f32; 3],
    dir: [f32; 3],
    max_dist: f32,
) -> Option<([i32; 3], [i32; 3])> {
    let step = 0.1_f32;
    let mut prev = [
        origin[0].floor() as i32,
        origin[1].floor() as i32,
        origin[2].floor() as i32,
    ];
    let mut t = 0.2_f32;
    while t <= max_dist {
        let p = [
            (origin[0] + dir[0] * t).floor() as i32,
            (origin[1] + dir[1] * t).floor() as i32,
            (origin[2] + dir[2] * t).floor() as i32,
        ];
        if p != prev {
            if p[1] >= 0 && (p[1] as usize) < CHUNK_SIZE_Y {
                let b = sim.get_block(p[0], p[1], p[2]);
                if is_block_solid(b) && !is_water_block(b) {
                    return Some((p, prev));
                }
            }
            prev = p;
        }
        t += step;
    }
    None
}

fn locate_aetherwork_pack() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("assets/packs/aetherwork_base"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/packs/aetherwork_base"),
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

fn apply_block_edit(
    sim: &mut SimulationEngine,
    streamer: &mut ChunkStreamer,
    pos: [i32; 3],
    block_id: u16,
) -> Option<ChunkCoord> {
    let (cx, cz) = sim.set_block(pos[0], pos[1], pos[2], block_id)?;
    let coord = ChunkCoord { cx, cz };
    streamer.sync_chunk_from_sim(sim, coord);
    let (_, _, lx, lz) = world_to_chunk_coord(pos[0], pos[2]);
    if lx == 0 {
        streamer.dirty_mesh.insert(ChunkCoord { cx: cx - 1, cz });
    } else if lx + 1 == CHUNK_SIZE_X {
        streamer.dirty_mesh.insert(ChunkCoord { cx: cx + 1, cz });
    }
    if lz == 0 {
        streamer.dirty_mesh.insert(ChunkCoord { cx, cz: cz - 1 });
    } else if lz + 1 == CHUNK_SIZE_Z {
        streamer.dirty_mesh.insert(ChunkCoord { cx, cz: cz + 1 });
    }
    Some(coord)
}

pub fn run(cli: &Cli, harness: &HarnessConfig) -> Result<(), String> {
    let ctx = D3D11Context::new()?;
    tracing::info!("Direct3D 11 device: {}", ctx.device_name());

    let net = match cli.connect.as_deref() {
        Some(addr) => {
            tracing::info!("Connecting to Aetherwork server at {addr}...");
            Some(NetBridge::connect(addr, &cli.player_name)?)
        }
        None => None,
    };

    let seed = net.as_ref().map_or(cli.seed, |n| n.welcome_seed);
    let mut sim = match net.as_ref() {
        Some(n) => {
            SimulationEngine::new_with_config(seed, n.welcome_ceiling, TickConfig::default())
        }
        None => SimulationEngine::new(seed, TickConfig::default()),
    };

    let pack_dir = locate_aetherwork_pack();
    if let Some(ref pdir) = pack_dir
        && let Ok(pack) = content_loader::load_pack_concurrent(pdir)
    {
        sim.register_pack(pack);
    }

    let atlas = match pack_dir.as_deref() {
        Some(pdir) => {
            let (atlas, warnings) = BlockTextureAtlas::load_from_pack_dir(pdir);
            for w in warnings {
                tracing::warn!("atlas warning: {w}");
            }
            atlas
        }
        None => BlockTextureAtlas::build_builtin(),
    };
    let mut renderer = AetherRenderer::new(&ctx, &atlas)?;

    let preset = GraphicsPreset::parse_str(&cli.preset).unwrap_or(GraphicsPreset::AetherToon);
    let mut gfx = GraphicsSettings::from_preset(preset);

    let mut streamer = ChunkStreamer::new(seed, sim.world_ceiling, sim.active_biomes().to_vec());

    let spawn_surface = sample_surface_height_with_ceiling(seed, sim.world_ceiling, 0, 0) as f32;
    let mut cam = Camera::default();
    if let Some(ref n) = net {
        cam.pos = n.welcome_spawn;
    } else {
        cam.pos = [8.5, spawn_surface + 14.0, -18.0];
        cam.yaw = std::f32::consts::FRAC_PI_2;
        cam.pitch = -0.22;
    }
    if let Some(ov) = harness.cam {
        cam.pos = ov.pos;
        cam.yaw = ov.yaw;
        cam.pitch = ov.pitch;
    }

    let mut physics = PlayerPhysicsState::from_eye_pos(cam.pos);
    physics.set_mode(if cli.fly || harness.headless {
        GameMode::Creative
    } else {
        GameMode::Survival
    });
    if cli.fly {
        let _ = physics.try_toggle_flight();
    }

    let draw_chunks = cli.draw_chunks.clamp(1, 20);
    let mut day_phase = cli.day_phase;

    // -----------------------------------------------------------------------
    // Headless / Offscreen Harness Mode
    // -----------------------------------------------------------------------
    if harness.headless {
        let (w, h) = (cli.width.max(64), cli.height.max(64));
        let color_target = ctx.create_color_target(w, h, AETHER_COLOR_FORMAT)?;
        let (cx, cz, _, _) =
            world_to_chunk_coord(cam.pos[0].floor() as i32, cam.pos[2].floor() as i32);
        let center = ChunkCoord { cx, cz };
        tracing::info!(
            "Aetherwork headless: seed={seed}, center=({cx},{cz}), draw_chunks={draw_chunks}, preset={:?}",
            gfx.preset
        );
        streamer.prime_blocking(center, draw_chunks, &mut sim, &ctx, &mut renderer);
        tracing::info!(
            "Aetherwork headless: {} GPU chunks resident",
            renderer.chunk_count()
        );

        if harness.edit_test {
            verify_break_place_remesh(&mut sim, &mut streamer, &ctx, &mut renderer, cam)?;
        }

        let total_frames = harness.frames.unwrap_or(5).max(1);
        for frame_idx in 0..total_frames {
            sim.step_single_tick();
            let t = frame_idx as f32 / 60.0;
            let params = build_frame_params(&cam, w as f32 / h as f32, day_phase, t, &gfx, &sim);
            renderer.render_frame(&ctx, &color_target, &params)?;
            ctx.check_device_healthy()?;
        }

        if let Some(ref shot_path) = harness.shot {
            let (sw, sh, _) = ctx.save_bgra_texture_png(&color_target, shot_path)?;
            tracing::info!(
                "Saved Aetherwork headless screenshot {} ({sw}x{sh})",
                shot_path.display()
            );
        }
        return Ok(());
    }

    // -----------------------------------------------------------------------
    // Interactive Win32 + DXGI 1.2 Window Mode
    // -----------------------------------------------------------------------
    let title = format!("win32-voxel — Aetherwork (seed {seed})");
    let mut window = PlatformWindow::new(&title, cli.width, cli.height)?;
    let (init_w, init_h) = window.drawable_size();
    let mut swapchain = ctx.create_swapchain(window.hwnd(), init_w, init_h)?;

    let mut qpc = QpcTimer::new();
    let mut tick_accum = 0.0_f32;
    let mut place_block_id = BLOCK_BRASS_CASING;

    while window.pump_events() {
        let dt = qpc.tick_delta_secs().clamp(0.001, 0.05);
        let elapsed = qpc.elapsed_secs() as f32;

        if let Some((nw, nh)) = window.take_resized() {
            ctx.resize_swapchain(&mut swapchain, nw, nh)?;
        }

        if let Some(ref bridge) = net {
            while let Ok(msg) = bridge.rx.try_recv() {
                match msg {
                    ServerMessage::BlockUpdated { x, y, z, block_id } => {
                        let _ = apply_block_edit(&mut sim, &mut streamer, [x, y, z], block_id);
                    }
                    ServerMessage::BlocksUpdated { updates } => {
                        for (x, y, z, block_id) in updates {
                            let _ = apply_block_edit(&mut sim, &mut streamer, [x, y, z], block_id);
                        }
                    }
                    ServerMessage::ChunkData { cx, cz, rle_blocks } => {
                        let chunk = VoxelChunk::decode_rle(cx, cz, &rle_blocks);
                        sim.chunks.insert((cx, cz), chunk.clone());
                        let coord = ChunkCoord { cx, cz };
                        streamer.chunk_cache.insert(coord, Arc::new(chunk));
                        streamer.mark_dirty_with_neighbors(coord);
                    }
                    _ => {}
                }
            }
        }

        if window.input().key_pressed(key::TAB) {
            window.toggle_mouse_captured();
        }
        if window.input().key_pressed(key::F) {
            if !physics.can_fly() {
                physics.set_mode(GameMode::Creative);
            }
            let _ = physics.try_toggle_flight();
        }
        if window.input().key_pressed(key::G) {
            gfx.cycle_preset();
        }
        if window.input().key_pressed(key::T) {
            day_phase = (day_phase + 0.125).rem_euclid(1.0);
        }
        if window.input().key_pressed(key::NUM_1) {
            place_block_id = BLOCK_BRASS_CASING;
        }
        if window.input().key_pressed(key::NUM_2) {
            place_block_id = BLOCK_STORM_SLATE;
        }

        let inp = window.input().clone();
        if inp.mouse_captured() || inp.right_down() {
            let (dx, dy) = inp.mouse_delta();
            cam.yaw += dx * 0.0028;
            cam.pitch = (cam.pitch - dy * 0.0028).clamp(-1.52, 1.52);
        }
        if inp.key_down(key::LEFT) {
            cam.yaw -= 1.8 * dt;
        }
        if inp.key_down(key::RIGHT) {
            cam.yaw += 1.8 * dt;
        }
        if inp.key_down(key::UP) {
            cam.pitch = (cam.pitch + 1.4 * dt).clamp(-1.52, 1.52);
        }
        if inp.key_down(key::DOWN) {
            cam.pitch = (cam.pitch - 1.4 * dt).clamp(-1.52, 1.52);
        }

        let fwd = cam.forward_xz();
        let right = cam.right_xz();
        let mut wish = [0.0_f32; 2];
        if inp.key_down(key::W) {
            wish[0] += fwd[0];
            wish[1] += fwd[2];
        }
        if inp.key_down(key::S) {
            wish[0] -= fwd[0];
            wish[1] -= fwd[2];
        }
        if inp.key_down(key::D) {
            wish[0] += right[0];
            wish[1] += right[2];
        }
        if inp.key_down(key::A) {
            wish[0] -= right[0];
            wish[1] -= right[2];
        }
        let speed = if inp.shift() { 18.0 } else { 7.5 };
        let (pcx, pcz, _, _) = world_to_chunk_coord(
            physics.eye_pos()[0].floor() as i32,
            physics.eye_pos()[2].floor() as i32,
        );
        let chunk_ready = sim.chunks.contains_key(&(pcx, pcz));
        physics.step(
            dt,
            wish,
            speed,
            inp.key_down(key::SPACE),
            inp.ctrl(),
            chunk_ready,
            |x, y, z| is_block_collidable(sim.get_block(x, y, z)),
            |x, y, z| is_water_block(sim.get_block(x, y, z)),
        );
        cam.pos = physics.eye_pos();

        if inp.left_pressed() {
            if !inp.mouse_captured() {
                window.set_mouse_captured(true);
            } else if let Some((hit, _)) = raycast_voxel(&sim, cam.pos, cam.forward(), 6.5) {
                let _ = apply_block_edit(&mut sim, &mut streamer, hit, BLOCK_AIR);
                if let Some(ref bridge) = net {
                    let _ = bridge.tx.send(ClientMessage::BreakOrHarvestBlock {
                        x: hit[0],
                        y: hit[1],
                        z: hit[2],
                    });
                }
            }
        }
        if inp.right_pressed()
            && inp.mouse_captured()
            && let Some((_, prev)) = raycast_voxel(&sim, cam.pos, cam.forward(), 6.5)
            && !physics.block_intersects_player(prev[0], prev[1], prev[2])
        {
            let _ = apply_block_edit(&mut sim, &mut streamer, prev, place_block_id);
            if let Some(ref bridge) = net {
                let _ = bridge.tx.send(ClientMessage::PlaceSelected {
                    x: prev[0],
                    y: prev[1],
                    z: prev[2],
                });
            }
        }

        tick_accum += dt;
        while tick_accum >= 0.05 {
            tick_accum -= 0.05;
            sim.step_single_tick();
            if let Some(ref bridge) = net {
                let _ = bridge.tx.send(ClientMessage::Move {
                    pos: cam.pos,
                    yaw: cam.yaw,
                    pitch: cam.pitch,
                });
            }
        }

        let (cx, cz, _, _) =
            world_to_chunk_coord(cam.pos[0].floor() as i32, cam.pos[2].floor() as i32);
        streamer.pump_streaming(
            ChunkCoord { cx, cz },
            draw_chunks,
            &mut sim,
            &ctx,
            &mut renderer,
            8,
            8,
            gfx.chunk_uploads_per_frame,
        );

        if window.is_minimized() {
            thread::sleep(std::time::Duration::from_millis(16));
            continue;
        }

        let (dw, dh) = window.drawable_size();
        let params = build_frame_params(
            &cam,
            dw as f32 / dh.max(1) as f32,
            day_phase,
            elapsed,
            &gfx,
            &sim,
        );
        renderer.render_frame(&ctx, &swapchain.backbuffer, &params)?;
        ctx.present(&swapchain, 1)?;
    }

    Ok(())
}

fn build_frame_params(
    cam: &Camera,
    aspect: f32,
    day_phase: f32,
    time_seconds: f32,
    gfx: &GraphicsSettings,
    sim: &SimulationEngine,
) -> AetherFrameParams {
    // D3D11 clip space (Y-up, Z in [0, 1], reversed-Z near=1..far=0) matches Metal identically.
    let view_proj = cam.view_proj_metal(aspect);
    let season_id = sim.calendar.current_season as u32;
    let lighting = DayNightLightingState::compute_metal(
        day_phase,
        1,
        0,
        0.0,
        0.0,
        [0.68, 0.84, 1.0],
        season_id,
        cam.pos,
        None,
        None,
        view_proj,
    );
    let settings_ubo = gfx.to_ubo_with_lighting(true, None, &lighting);
    AetherFrameParams {
        view_proj,
        camera_pos: cam.pos,
        sky_tint_rgb: lighting.fog_sky_rgb,
        fog_density: 0.0022,
        wind_xz: [0.35, 0.12],
        precipitation_intensity: 0.0,
        lightning_flash: 0.0,
        season_id,
        snow_cover: 0.0,
        time_seconds,
        underwater: 0.0,
        settings_ubo,
    }
}

fn verify_break_place_remesh(
    sim: &mut SimulationEngine,
    streamer: &mut ChunkStreamer,
    ctx: &D3D11Context,
    renderer: &mut AetherRenderer,
    cam: Camera,
) -> Result<(), String> {
    let target = raycast_voxel(sim, cam.pos, [0.0, -1.0, 0.0], 64.0)
        .or_else(|| raycast_voxel(sim, cam.pos, cam.forward(), 64.0))
        .ok_or_else(|| "edit_test: raycast found no solid terrain block".to_string())?;
    let (hit, above) = target;
    let orig = sim.get_block(hit[0], hit[1], hit[2]);
    let coord = apply_block_edit(sim, streamer, hit, BLOCK_AIR)
        .ok_or_else(|| "edit_test: break failed".to_string())?;
    assert_eq!(sim.get_block(hit[0], hit[1], hit[2]), BLOCK_AIR);
    let broken_chunk = Arc::clone(streamer.chunk_cache.get(&coord).unwrap());
    let (_, broken_mesh) = mesh_chunk_with_seed_and_ceiling(
        sim.world_seed,
        sim.world_ceiling,
        &broken_chunk,
        &streamer.neighbors_for(coord),
    );
    renderer.upload_chunk(ctx, coord, &broken_mesh);

    let place_coord = apply_block_edit(sim, streamer, above, BLOCK_BRASS_CASING)
        .ok_or_else(|| "edit_test: place failed".to_string())?;
    assert_eq!(
        sim.get_block(above[0], above[1], above[2]),
        BLOCK_BRASS_CASING
    );
    let placed_chunk = Arc::clone(streamer.chunk_cache.get(&place_coord).unwrap());
    let (_, placed_mesh) = mesh_chunk_with_seed_and_ceiling(
        sim.world_seed,
        sim.world_ceiling,
        &placed_chunk,
        &streamer.neighbors_for(place_coord),
    );
    renderer.upload_chunk(ctx, place_coord, &placed_mesh);

    if broken_mesh.vertices.len() == placed_mesh.vertices.len()
        && broken_mesh.indices.len() == placed_mesh.indices.len()
    {
        return Err("edit_test: break/place produced identical mesh counts".to_string());
    }
    tracing::info!(
        "edit_test PASSED: broke {:?} (was block {orig}) -> {} verts, placed brass at {:?} -> {} verts",
        hit,
        broken_mesh.vertices.len(),
        above,
        placed_mesh.vertices.len()
    );
    let _ = apply_block_edit(sim, streamer, above, BLOCK_AIR);
    let _ = apply_block_edit(sim, streamer, hit, orig);
    streamer.prime_blocking(coord, 1, sim, ctx, renderer);
    Ok(())
}

#[allow(dead_code)]
fn _keep_path_import(_: &Path) {}
