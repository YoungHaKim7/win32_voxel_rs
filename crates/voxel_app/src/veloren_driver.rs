//! Veloren world driver for `win32-voxel`:
//! - Runs Veloren's full `World::generate` (continents, erosion, rivers, biomes, civs, sites)
//! - Hosts Veloren's real Specs ECS (`veloren_common_state::State` + `veloren_common_systems`)
//!   driving a player entity with live terrain collision & physics against `TerrainGrid`
//! - Hosts a real `veloren_network` (`Network`/`Participant`/`Stream` on Tokio) client/server
//!   session (local MPSC loopback by default, or TCP via `--connect host:port`)
//! - Streams chunks in parallel on rayon (`World::generate_chunk`) and meshes 3×3 `VolGrid2d`
//!   neighborhoods via `veloren_mesh::terrain::generate_mesh`
//! - Renders through `win32_renderer::veloren` (Win32 + DXGI 1.2 window or offscreen D3D11 harness)

use std::{
    collections::HashSet,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use crossbeam_channel::{Receiver, Sender, unbounded};
use serde::{Deserialize, Serialize};
use specs::{Builder, WorldExt};
use vek::*;
use veloren_common::{
    comp::{
        self, Body, CharacterState, Controller, Ori, PhysicsState, Pos, PreviousPhysCache, Scale,
        Vel,
        inventory::item::{MaterialStatManifest, tool::AbilityMap},
    },
    resources::{DAY, GameMode, MapKind, PlayerEntity, TimeOfDay},
    shared_server_config::ServerConstants,
    terrain::{
        Block, BlockKind, MapSizeLg, SpriteKind, TerrainChunk, TerrainChunkMeta, TerrainGrid,
    },
    vol::ReadVol,
    volumes::vol_grid_2d::VolGrid2d,
};
use veloren_common_state::State;
use veloren_common_systems::add_local_systems;
use veloren_mesh::{
    BlocksOfInterest, VelorenChunkMesh,
    terrain::{chunk_mesh_bounds, generate_mesh},
};
use veloren_network::{ConnectAddr, ListenAddr, Network, Pid, Promises};
use veloren_world::{
    CONFIG, IndexOwned, World,
    sim::{FileOpts, GenOpts, WorldOpts},
};
use win32_platform::{PlatformWindow, QpcTimer, key};
use win32_renderer::{
    D3D11Context,
    veloren::{
        VELOREN_COLOR_FORMAT, VelorenFrameParams, VelorenRenderer, look_at_rh_z_up,
        perspective_d3d_rh_reversed_z,
    },
};

use crate::{Cli, HarnessConfig};

#[derive(Clone, Debug, Serialize, Deserialize)]
enum VelorenNetPacket {
    Handshake {
        player_name: String,
        world_seed: u32,
    },
    HandshakeAck {
        session_id: u64,
    },
    PlayerState {
        pos: [f32; 3],
        vel: [f32; 3],
        yaw: f32,
        pitch: f32,
    },
    StateAck {
        tick: u64,
    },
}

struct VelorenNetSession {
    _runtime: Arc<tokio::runtime::Runtime>,
    tx: Sender<VelorenNetPacket>,
    rx: Receiver<VelorenNetPacket>,
    acks_received: u64,
}

impl VelorenNetSession {
    fn start(
        connect_addr: Option<&str>,
        player_name: &str,
        world_seed: u32,
    ) -> Result<Self, String> {
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .thread_name("veloren-net")
                .build()
                .map_err(|e| format!("failed to build tokio runtime: {e}"))?,
        );

        let (out_tx, out_rx) = unbounded::<VelorenNetPacket>();
        let (in_tx, in_rx) = unbounded::<VelorenNetPacket>();
        let player_name_owned = player_name.to_string();

        if let Some(addr_str) = connect_addr {
            let sock_addr: SocketAddr = addr_str
                .parse()
                .map_err(|e| format!("invalid --connect socket addr '{addr_str}': {e}"))?;
            let rt_clone = Arc::clone(&runtime);
            runtime.block_on(async move {
                let client_net = Network::new(Pid::new(), &rt_clone);
                let participant = client_net
                    .connect(ConnectAddr::Tcp(sock_addr))
                    .await
                    .map_err(|e| format!("veloren-network TCP connect failed: {e:?}"))?;
                let mut stream = participant
                    .open(4, Promises::ORDERED | Promises::CONSISTENCY, 0)
                    .await
                    .map_err(|e| format!("veloren-network open stream failed: {e:?}"))?;
                stream
                    .send(VelorenNetPacket::Handshake {
                        player_name: player_name_owned,
                        world_seed,
                    })
                    .map_err(|e| format!("veloren-network send handshake failed: {e:?}"))?;

                rt_clone.spawn(async move {
                    let _keep_net = client_net;
                    let _keep_part = participant;
                    loop {
                        while let Ok(pkt) = out_rx.try_recv() {
                            if stream.send(pkt).is_err() {
                                return;
                            }
                        }
                        tokio::select! {
                            res = stream.recv::<VelorenNetPacket>() => {
                                match res {
                                    Ok(pkt) => { let _ = in_tx.send(pkt); }
                                    Err(_) => return,
                                }
                            }
                            _ = tokio::time::sleep(Duration::from_millis(10)) => {}
                        }
                    }
                });
                Ok::<(), String>(())
            })?;
        } else {
            let channel_id = (u64::from(world_seed) << 16) ^ 0x5645_4C4F;
            let rt_clone = Arc::clone(&runtime);
            runtime.block_on(async move {
                let mut server_net = Network::new(Pid::new(), &rt_clone);
                server_net
                    .listen(ListenAddr::Mpsc(channel_id))
                    .await
                    .map_err(|e| format!("veloren-network MPSC listen failed: {e:?}"))?;

                let client_net = Network::new(Pid::new(), &rt_clone);
                let (client_res, server_res) = tokio::join!(
                    client_net.connect(ConnectAddr::Mpsc(channel_id)),
                    server_net.connected()
                );
                let client_part = client_res
                    .map_err(|e| format!("veloren-network MPSC connect failed: {e:?}"))?;
                let mut server_part =
                    server_res.map_err(|e| format!("veloren-network MPSC accept failed: {e:?}"))?;

                let (c_stream_res, s_stream_res) = tokio::join!(
                    client_part.open(4, Promises::ORDERED | Promises::CONSISTENCY, 0),
                    server_part.opened()
                );
                let mut c_stream = c_stream_res
                    .map_err(|e| format!("veloren-network client open stream failed: {e:?}"))?;
                let mut s_stream = s_stream_res
                    .map_err(|e| format!("veloren-network server open stream failed: {e:?}"))?;

                c_stream
                    .send(VelorenNetPacket::Handshake {
                        player_name: player_name_owned,
                        world_seed,
                    })
                    .map_err(|e| format!("MPSC handshake send failed: {e:?}"))?;
                let _hello: VelorenNetPacket = s_stream
                    .recv()
                    .await
                    .map_err(|e| format!("MPSC handshake recv failed: {e:?}"))?;
                s_stream
                    .send(VelorenNetPacket::HandshakeAck {
                        session_id: channel_id,
                    })
                    .map_err(|e| format!("MPSC handshake ack send failed: {e:?}"))?;
                let _ack: VelorenNetPacket = c_stream
                    .recv()
                    .await
                    .map_err(|e| format!("MPSC handshake ack recv failed: {e:?}"))?;

                rt_clone.spawn(async move {
                    let _keep_net = server_net;
                    let _keep_part = server_part;
                    let mut tick = 0u64;
                    while let Ok(pkt) = s_stream.recv::<VelorenNetPacket>().await {
                        if let VelorenNetPacket::PlayerState { .. } = pkt {
                            tick += 1;
                            if s_stream.send(VelorenNetPacket::StateAck { tick }).is_err() {
                                break;
                            }
                        }
                    }
                });

                rt_clone.spawn(async move {
                    let _keep_net = client_net;
                    let _keep_part = client_part;
                    loop {
                        while let Ok(pkt) = out_rx.try_recv() {
                            if c_stream.send(pkt).is_err() {
                                return;
                            }
                        }
                        tokio::select! {
                            res = c_stream.recv::<VelorenNetPacket>() => {
                                match res {
                                    Ok(pkt) => { let _ = in_tx.send(pkt); }
                                    Err(_) => return,
                                }
                            }
                            _ = tokio::time::sleep(Duration::from_millis(8)) => {}
                        }
                    }
                });

                Ok::<(), String>(())
            })?;
        }

        Ok(Self {
            _runtime: runtime,
            tx: out_tx,
            rx: in_rx,
            acks_received: 0,
        })
    }

    fn send_player_state(&self, pos: Vec3<f32>, vel: Vec3<f32>, yaw: f32, pitch: f32) {
        let _ = self.tx.send(VelorenNetPacket::PlayerState {
            pos: pos.into_array(),
            vel: vel.into_array(),
            yaw,
            pitch,
        });
    }

    fn poll_acks(&mut self) -> u64 {
        while let Ok(pkt) = self.rx.try_recv() {
            if let VelorenNetPacket::StateAck { tick } = pkt {
                self.acks_received = self.acks_received.max(tick);
            }
        }
        self.acks_received
    }
}

struct VelorenChunkStreamer {
    world: Arc<World>,
    index: Arc<IndexOwned>,
    map_size_lg: MapSizeLg,
    map_size_chunks: Vec2<i32>,
    gen_in_flight: HashSet<Vec2<i32>>,
    mesh_in_flight: HashSet<Vec2<i32>>,
    meshed_chunks: HashSet<Vec2<i32>>,
    dirty_mesh: HashSet<Vec2<i32>>,
    gen_tx: Sender<(Vec2<i32>, Arc<TerrainChunk>)>,
    gen_rx: Receiver<(Vec2<i32>, Arc<TerrainChunk>)>,
    mesh_tx: Sender<(Vec2<i32>, VelorenChunkMesh)>,
    mesh_rx: Receiver<(Vec2<i32>, VelorenChunkMesh)>,
    pool: rayon::ThreadPool,
}

impl VelorenChunkStreamer {
    fn new(world: Arc<World>, index: Arc<IndexOwned>) -> Self {
        let map_size_lg = world.sim().map_size_lg();
        let map_size_chunks = world.sim().get_size().as_::<i32>();
        let (gen_tx, gen_rx) = unbounded();
        let (mesh_tx, mesh_rx) = unbounded();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(std::thread::available_parallelism().map_or(4, |n| n.get().min(8)))
            .thread_name(|i| format!("veloren-worker-{i}"))
            .build()
            .expect("build veloren worker pool");
        Self {
            world,
            index,
            map_size_lg,
            map_size_chunks,
            gen_in_flight: HashSet::new(),
            mesh_in_flight: HashSet::new(),
            meshed_chunks: HashSet::new(),
            dirty_mesh: HashSet::new(),
            gen_tx,
            gen_rx,
            mesh_tx,
            mesh_rx,
            pool,
        }
    }

    fn in_world_bounds(&self, cpos: Vec2<i32>) -> bool {
        cpos.x >= 1
            && cpos.y >= 1
            && cpos.x < self.map_size_chunks.x - 2
            && cpos.y < self.map_size_chunks.y - 2
    }

    fn enqueue_around(&mut self, center: Vec2<i32>, draw_chunks: i32, state: &State) {
        let gen_radius = draw_chunks + 1;
        let terrain = state.terrain();
        let mut candidates =
            Vec::with_capacity(((gen_radius * 2 + 1) * (gen_radius * 2 + 1)) as usize);
        for dx in -gen_radius..=gen_radius {
            for dy in -gen_radius..=gen_radius {
                let cpos = center + Vec2::new(dx, dy);
                if self.in_world_bounds(cpos)
                    && terrain.get_key(cpos).is_none()
                    && !self.gen_in_flight.contains(&cpos)
                {
                    candidates.push((dx * dx + dy * dy, cpos));
                }
            }
        }
        candidates.sort_by_key(|&(d2, _)| d2);
        for (_, cpos) in candidates {
            self.gen_in_flight.insert(cpos);
            let world = Arc::clone(&self.world);
            let index = Arc::clone(&self.index);
            let tx = self.gen_tx.clone();
            self.pool.spawn(move || {
                if let Ok((chunk, _supp)) =
                    world.generate_chunk(index.as_index_ref(), cpos, None, || false, None)
                {
                    let _ = tx.send((cpos, Arc::new(chunk)));
                }
            });
        }
    }

    fn pump(
        &mut self,
        center: Vec2<i32>,
        draw_chunks: i32,
        state: &mut State,
        ctx: &D3D11Context,
        renderer: &mut VelorenRenderer,
        max_uploads: usize,
    ) {
        while let Ok((cpos, chunk)) = self.gen_rx.try_recv() {
            self.gen_in_flight.remove(&cpos);
            state.insert_chunk(cpos, chunk);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    let nb = cpos + Vec2::new(dx, dy);
                    if (nb - center).map(i32::abs).reduce_max() <= draw_chunks
                        && !self.meshed_chunks.contains(&nb)
                    {
                        self.dirty_mesh.insert(nb);
                    }
                }
            }
        }

        let ready: Vec<Vec2<i32>> = {
            let terrain = state.terrain();
            let mut list: Vec<Vec2<i32>> = self
                .dirty_mesh
                .iter()
                .copied()
                .filter(|&cpos| {
                    !self.mesh_in_flight.contains(&cpos)
                        && (cpos - center).map(i32::abs).reduce_max() <= draw_chunks
                        && has_full_3x3(&terrain, cpos)
                })
                .collect();
            list.sort_by_key(|&cpos| (cpos - center).magnitude_squared());
            list
        };

        let map_size_lg = self.map_size_lg;
        let default_chunk = Arc::new(TerrainChunk::new(
            CONFIG.sea_level as i32,
            Block::new(BlockKind::Rock, Rgb::new(80, 80, 90)),
            Block::air(SpriteKind::Empty),
            TerrainChunkMeta::void(),
        ));

        for cpos in ready.into_iter().take(16) {
            self.dirty_mesh.remove(&cpos);
            let mut sample_vol =
                match VolGrid2d::<TerrainChunk>::new(map_size_lg, Arc::clone(&default_chunk)) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
            {
                let terrain = state.terrain();
                let mut ok = true;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        let key = cpos + Vec2::new(dx, dy);
                        if let Some(chunk_arc) = terrain.get_key_arc(key) {
                            sample_vol.insert(key, Arc::clone(chunk_arc));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if !ok {
                    continue;
                }
            }

            let Some(range) = chunk_mesh_bounds(&sample_vol, cpos) else {
                continue;
            };
            self.mesh_in_flight.insert(cpos);
            let tx = self.mesh_tx.clone();
            self.pool.spawn(move || {
                let mesh = generate_mesh(
                    &sample_vol,
                    range,
                    Vec2::new(4096, 4096),
                    &BlocksOfInterest::default(),
                );
                let _ = tx.send((cpos, mesh));
            });
        }

        let mut uploaded = 0usize;
        while uploaded < max_uploads {
            match self.mesh_rx.try_recv() {
                Ok((cpos, mesh)) => {
                    self.mesh_in_flight.remove(&cpos);
                    self.meshed_chunks.insert(cpos);
                    renderer.upsert_chunk(ctx, cpos, &mesh);
                    uploaded += 1;
                }
                Err(_) => break,
            }
        }

        let evict_radius = draw_chunks + 3;
        let to_evict: Vec<Vec2<i32>> = state
            .terrain()
            .iter()
            .map(|(k, _)| k)
            .filter(|&k| (k - center).map(i32::abs).reduce_max() > evict_radius)
            .collect();
        for key in to_evict {
            state.remove_chunk(key);
            renderer.remove_chunk(key);
            self.meshed_chunks.remove(&key);
            self.dirty_mesh.remove(&key);
        }
    }

    fn resident_in_radius(&self, center: Vec2<i32>, draw_chunks: i32) -> (usize, usize) {
        let mut total = 0usize;
        let mut meshed = 0usize;
        for dx in -draw_chunks..=draw_chunks {
            for dy in -draw_chunks..=draw_chunks {
                let cpos = center + Vec2::new(dx, dy);
                if !self.in_world_bounds(cpos) {
                    continue;
                }
                total += 1;
                if self.meshed_chunks.contains(&cpos) {
                    meshed += 1;
                }
            }
        }
        (meshed, total)
    }
}

fn has_full_3x3(terrain: &TerrainGrid, center: Vec2<i32>) -> bool {
    for dx in -1..=1 {
        for dy in -1..=1 {
            if terrain.get_key(center + Vec2::new(dx, dy)).is_none() {
                return false;
            }
        }
    }
    true
}

fn choose_scenic_spawn(world: &World, draw_chunks: i32) -> (Vec2<i32>, f32) {
    let sim = world.sim();
    let size = sim.get_size().as_::<i32>();
    let margin = (draw_chunks + 2).min(size.x / 4).max(3);
    let sea_level = CONFIG.sea_level;

    let mut best_chunk = size / 2;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_yaw = 0.75f32;
    let mut best_water = 0i32;

    for x in margin..(size.x - margin) {
        for y in margin..(size.y - margin) {
            let cpos = Vec2::new(x, y);
            let Some(chunk) = sim.get(cpos) else {
                continue;
            };
            let elev = chunk.alt - sea_level;
            if chunk.water_alt > chunk.alt + 0.1 || elev < 1.5 || elev > 110.0 {
                continue;
            }

            let mut water_dir = Vec2::<f32>::zero();
            let mut near_water = 0i32;
            let mut near_land = 0i32;
            let mut tree_sum = chunk.tree_density;
            let mut max_alt = chunk.alt;
            let mut min_alt = chunk.alt;

            for dx in -4..=4 {
                for dy in -4..=4 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    if let Some(nb) = sim.get(cpos + Vec2::new(dx, dy)) {
                        tree_sum += nb.tree_density;
                        max_alt = max_alt.max(nb.alt);
                        min_alt = min_alt.min(nb.alt);
                        let dist = ((dx * dx + dy * dy) as f32).sqrt();
                        if nb.is_underwater() || nb.water_alt > nb.alt + 0.1 {
                            near_water += 1;
                            water_dir += Vec2::new(dx as f32, dy as f32) / (dist * dist);
                        } else {
                            near_land += 1;
                        }
                    }
                }
            }

            let relief = (max_alt - min_alt).clamp(0.0, 90.0);
            let coast_bonus = if near_water >= 8 && near_land >= 16 {
                160.0 - (near_water - 28).abs() as f32 * 1.5
            } else if near_water >= 2 {
                65.0
            } else {
                0.0
            };
            let tree_bonus = (tree_sum * 1.6).min(36.0);
            let elev_bonus = 28.0 - (elev - 12.0).abs() * 0.5;
            let score = coast_bonus + tree_bonus + relief * 0.20 + elev_bonus;

            if score > best_score {
                best_score = score;
                best_chunk = cpos;
                best_water = near_water;
                best_yaw = if water_dir.magnitude_squared() > 0.01 {
                    water_dir.y.atan2(water_dir.x) + 0.85
                } else {
                    let to_center = (size / 2 - cpos).as_::<f32>();
                    to_center.y.atan2(to_center.x)
                };
            }
        }
    }

    tracing::info!(
        "Selected Veloren scenic spawn chunk=({},{}) near_water={} yaw={:.2} score={:.1}",
        best_chunk.x,
        best_chunk.y,
        best_water,
        best_yaw,
        best_score
    );
    (best_chunk, best_yaw)
}

fn locate_noise_png() -> Option<PathBuf> {
    let candidates = [
        Path::new("assets/voxygen/texture/noise.png").to_path_buf(),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/voxygen/texture/noise.png"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn create_veloren_ecs_state(
    map_size_lg: MapSizeLg,
    spawn_pos: Vec3<f32>,
    player_name: &str,
    day_phase: f32,
) -> (State, specs::Entity) {
    let default_chunk = Arc::new(TerrainChunk::new(
        CONFIG.sea_level as i32,
        Block::new(BlockKind::Rock, Rgb::new(80, 80, 90)),
        Block::air(SpriteKind::Empty),
        TerrainChunkMeta::void(),
    ));
    let pools = State::pools(GameMode::Client);
    let mut state = State::client(pools, map_size_lg, default_chunk, add_local_systems);

    state
        .ecs_mut()
        .insert(MaterialStatManifest::load().cloned());
    state.ecs_mut().insert(AbilityMap::load().cloned());

    let tod_secs = f64::from((day_phase + 0.25).rem_euclid(1.0)) * DAY;
    state.ecs_mut().write_resource::<TimeOfDay>().0 = tod_secs;

    let body = Body::Humanoid(comp::humanoid::Body::random());
    let player = state
        .ecs_mut()
        .create_entity()
        .with(Pos(spawn_pos))
        .with(Vel(Vec3::zero()))
        .with(Ori::default())
        .with(Controller::default())
        .with(body)
        .with(body.mass())
        .with(body.density())
        .with(body.collider())
        .with(Scale(1.0))
        .with(PhysicsState::default())
        .with(CharacterState::default())
        .with(comp::Stats::new(
            comp::Content::Plain(player_name.to_string()),
            body,
        ))
        .with(comp::Health::new(body))
        .with(comp::Energy::new(body))
        .with(comp::Poise::new(body))
        .with(PreviousPhysCache::default())
        .build();

    state.ecs_mut().write_resource::<PlayerEntity>().0 = Some(player);
    state.maintain_ecs();
    (state, player)
}

pub fn run(cli: &Cli, harness: &HarnessConfig) -> Result<(), String> {
    let seed = cli.seed as u32;
    let map_lg = cli.map_size_lg.clamp(4, 10);
    let draw_chunks = cli.draw_chunks.clamp(2, 12);

    let gen_start = Instant::now();
    let gen_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism().map_or(4, |n| n.get().min(8)))
        .thread_name(|i| format!("veloren-gen-{i}"))
        .build()
        .map_err(|e| format!("failed to build worldgen threadpool: {e}"))?;

    let scale = (2.0 * f64::from(1u32 << map_lg) / 512.0).clamp(0.35, 2.0);
    let world_opts = WorldOpts {
        seed_elements: true,
        world_file: FileOpts::Generate(GenOpts {
            x_lg: map_lg,
            y_lg: map_lg,
            scale,
            map_kind: MapKind::Circle,
            ..Default::default()
        }),
        calendar: None,
    };

    tracing::info!(
        "Generating Veloren world (seed={}, map_size=2^{} = {}x{} chunks)...",
        seed,
        map_lg,
        1u32 << map_lg,
        1u32 << map_lg
    );
    let (world, index) = World::generate(seed, world_opts, &gen_pool, &|stage| {
        tracing::debug!("Veloren worldgen stage: {stage:?}");
    });
    tracing::info!(
        "Veloren world generated in {:.2}s ({} sites, sea_level={:.1})",
        gen_start.elapsed().as_secs_f32(),
        world.civs().sites.values().count(),
        CONFIG.sea_level
    );

    let world = Arc::new(world);
    let index = Arc::new(index);
    let map_size_lg = world.sim().map_size_lg();

    let (spawn_chunk, scenic_yaw) = choose_scenic_spawn(&world, draw_chunks);
    let spawn_wpos2d = spawn_chunk * 32 + Vec2::new(16, 16);
    let ground_pos = world.find_accessible_pos(index.as_index_ref(), spawn_wpos2d, true);
    let player_spawn = ground_pos + Vec3::new(0.0, 0.0, 1.5);

    let (mut state, player_entity) =
        create_veloren_ecs_state(map_size_lg, player_spawn, &cli.player_name, cli.day_phase);
    let mut net_session = VelorenNetSession::start(cli.connect.as_deref(), &cli.player_name, seed)?;
    let server_constants = ServerConstants {
        day_cycle_coefficient: 0.0,
    };

    let mut fly_mode = cli.fly || harness.headless;
    let (mut cam_pos, mut yaw, mut pitch) = if let Some(cam) = harness.cam {
        (Vec3::from(cam.pos), cam.yaw, cam.pitch)
    } else if harness.headless {
        (ground_pos + Vec3::new(0.0, 0.0, 32.0), scenic_yaw, -0.28f32)
    } else {
        (
            player_spawn + Vec3::new(0.0, 0.0, 1.7),
            scenic_yaw,
            -0.10f32,
        )
    };

    let ctx = D3D11Context::new()?;
    tracing::info!("Direct3D 11 GPU: {}", ctx.device_name());
    let noise_path = locate_noise_png();
    let mut renderer = VelorenRenderer::new(&ctx, noise_path.as_deref())?;

    let mut streamer = VelorenChunkStreamer::new(Arc::clone(&world), Arc::clone(&index));
    let mut day_phase = cli.day_phase;

    // -----------------------------------------------------------------------
    // Headless Offscreen D3D11 Verification Mode
    // -----------------------------------------------------------------------
    if harness.headless {
        let target_frames = harness.frames.unwrap_or(10).max(1);
        let color_target = ctx.create_color_target(cli.width, cli.height, VELOREN_COLOR_FORMAT)?;
        let center_chunk = Vec2::new(
            (cam_pos.x.floor() as i32).div_euclid(32),
            (cam_pos.y.floor() as i32).div_euclid(32),
        );

        let stream_start = Instant::now();
        let timeout = Duration::from_secs(45);
        loop {
            streamer.enqueue_around(center_chunk, draw_chunks, &state);
            streamer.pump(
                center_chunk,
                draw_chunks,
                &mut state,
                &ctx,
                &mut renderer,
                32,
            );
            let (meshed, total) = streamer.resident_in_radius(center_chunk, draw_chunks);
            if (meshed >= total && total > 0) || stream_start.elapsed() > timeout {
                tracing::info!(
                    "Veloren initial streaming complete: {meshed}/{total} chunks meshed ({} GPU chunks) in {:.2}s",
                    renderer.chunk_count(),
                    stream_start.elapsed().as_secs_f32()
                );
                break;
            }
            std::thread::sleep(Duration::from_millis(8));
        }

        let fixed_dt = Duration::from_secs_f32(1.0 / 30.0);
        for frame_idx in 0..target_frames {
            state.tick(fixed_dt, true, None, &server_constants, |_, _| {});
            state.cleanup();

            let ecs_pos = state
                .read_component_copied::<Pos>(player_entity)
                .map_or(player_spawn, |p| p.0);
            let ecs_vel = state
                .read_component_copied::<Vel>(player_entity)
                .map_or(Vec3::zero(), |v| v.0);
            net_session.send_player_state(ecs_pos, ecs_vel, yaw, pitch);
            let _ = net_session.poll_acks();

            let params = build_veloren_frame_params(
                cam_pos,
                yaw,
                pitch,
                cli.width,
                cli.height,
                day_phase,
                frame_idx as f32 * (1.0 / 30.0),
                draw_chunks,
                &state,
            );
            renderer.render_frame(&ctx, &color_target, &params)?;
            ctx.check_device_healthy()?;
        }

        let final_ecs_pos = state
            .read_component_copied::<Pos>(player_entity)
            .map_or(player_spawn, |p| p.0);
        let acks = net_session.poll_acks();
        tracing::info!(
            "Veloren headless complete: {} frames, {} GPU chunks, ECS player pos=({:.1},{:.1},{:.1}), veloren-network acks={}",
            target_frames,
            renderer.chunk_count(),
            final_ecs_pos.x,
            final_ecs_pos.y,
            final_ecs_pos.z,
            acks
        );

        if let Some(shot_path) = &harness.shot {
            ctx.save_bgra_texture_png(&color_target, shot_path)?;
            tracing::info!("Saved Veloren screenshot to {}", shot_path.display());
        }
        return Ok(());
    }

    // -----------------------------------------------------------------------
    // Interactive Win32 + DXGI 1.2 Window Mode
    // -----------------------------------------------------------------------
    let mut window = PlatformWindow::new(
        &format!("win32-voxel [Veloren] — seed {seed}"),
        cli.width,
        cli.height,
    )?;
    let (init_w, init_h) = window.drawable_size();
    let mut swapchain = ctx.create_swapchain(window.hwnd(), init_w, init_h)?;

    let mut qpc = QpcTimer::new();
    let mut sim_accum = 0.0f32;
    let fixed_dt_sec = 1.0f32 / 30.0;

    while window.pump_events() {
        let dt = qpc.tick_delta_secs().clamp(0.001, 0.1);
        let elapsed = qpc.elapsed_secs() as f32;

        if let Some((nw, nh)) = window.take_resized() {
            ctx.resize_swapchain(&mut swapchain, nw, nh)?;
        }

        let inp = window.input().clone();

        if inp.key_pressed(key::TAB) || (inp.left_pressed() && !inp.mouse_captured()) {
            window.toggle_mouse_captured();
        }

        if inp.key_pressed(key::F) {
            fly_mode = !fly_mode;
            if !fly_mode {
                state.write_component_ignore_entity_dead(player_entity, Pos(cam_pos));
                state.write_component_ignore_entity_dead(player_entity, Vel(Vec3::zero()));
            }
            tracing::info!(
                "Veloren camera mode: {}",
                if fly_mode { "FLY" } else { "ECS WALK" }
            );
        }

        if inp.key_pressed(key::T) {
            day_phase = (day_phase + 0.10) % 1.0;
            let tod_secs = f64::from((day_phase + 0.25).rem_euclid(1.0)) * DAY;
            state.ecs_mut().write_resource::<TimeOfDay>().0 = tod_secs;
            tracing::info!("Veloren day_phase={day_phase:.2}");
        }

        if inp.mouse_captured() {
            let (dx, dy) = inp.mouse_delta();
            let sens = 0.0024f32;
            yaw -= dx * sens;
            pitch = (pitch - dy * sens).clamp(-1.48, 1.48);
        }

        let fwd_xy = Vec2::new(yaw.cos(), yaw.sin());
        let right_xy = Vec2::new(yaw.sin(), -yaw.cos());
        let mut move_2d = Vec2::<f32>::zero();
        if inp.key_down(key::W) {
            move_2d += fwd_xy;
        }
        if inp.key_down(key::S) {
            move_2d -= fwd_xy;
        }
        if inp.key_down(key::D) {
            move_2d += right_xy;
        }
        if inp.key_down(key::A) {
            move_2d -= right_xy;
        }
        if let Some(norm) = move_2d.try_normalized() {
            move_2d = norm;
        }

        if fly_mode {
            let speed = if inp.shift() { 68.0 } else { 26.0 };
            let fwd_3d = Vec3::new(
                yaw.cos() * pitch.cos(),
                yaw.sin() * pitch.cos(),
                pitch.sin(),
            );
            let mut vel = Vec3::<f32>::zero();
            if inp.key_down(key::W) {
                vel += fwd_3d;
            }
            if inp.key_down(key::S) {
                vel -= fwd_3d;
            }
            if inp.key_down(key::D) {
                vel += Vec3::new(right_xy.x, right_xy.y, 0.0);
            }
            if inp.key_down(key::A) {
                vel -= Vec3::new(right_xy.x, right_xy.y, 0.0);
            }
            if inp.key_down(key::SPACE) {
                vel.z += 1.0;
            }
            if inp.key_down(key::Q) || inp.ctrl() {
                vel.z -= 1.0;
            }
            if let Some(n) = vel.try_normalized() {
                cam_pos += n * (speed * dt);
            }
            state.write_component_ignore_entity_dead(player_entity, Pos(cam_pos));
            state.write_component_ignore_entity_dead(player_entity, Vel(Vec3::zero()));
        } else if let Some(ctrl) = state
            .ecs_mut()
            .write_storage::<Controller>()
            .get_mut(player_entity)
        {
            ctrl.inputs.move_dir = move_2d;
            ctrl.inputs.move_z = if inp.key_down(key::SPACE) { 1.0 } else { 0.0 };
            if inp.key_down(key::SPACE) {
                ctrl.push_basic_input(comp::InputKind::Jump);
            }
        }

        sim_accum = (sim_accum + dt).min(0.2);
        while sim_accum >= fixed_dt_sec {
            sim_accum -= fixed_dt_sec;
            state.tick(
                Duration::from_secs_f32(fixed_dt_sec),
                true,
                None,
                &server_constants,
                |_, _| {},
            );
            state.cleanup();
        }

        if !fly_mode
            && let Some(pos) = state.read_component_copied::<Pos>(player_entity)
        {
            cam_pos = pos.0 + Vec3::new(0.0, 0.0, 1.65);
        }

        let ecs_vel = state
            .read_component_copied::<Vel>(player_entity)
            .map_or(Vec3::zero(), |v| v.0);
        net_session.send_player_state(cam_pos, ecs_vel, yaw, pitch);
        let _ = net_session.poll_acks();

        let center_chunk = Vec2::new(
            (cam_pos.x.floor() as i32).div_euclid(32),
            (cam_pos.y.floor() as i32).div_euclid(32),
        );
        streamer.enqueue_around(center_chunk, draw_chunks, &state);
        streamer.pump(
            center_chunk,
            draw_chunks,
            &mut state,
            &ctx,
            &mut renderer,
            4,
        );

        if window.is_minimized() {
            std::thread::sleep(Duration::from_millis(16));
            continue;
        }

        let (dw, dh) = window.drawable_size();
        let params = build_veloren_frame_params(
            cam_pos,
            yaw,
            pitch,
            dw,
            dh,
            day_phase,
            elapsed,
            draw_chunks,
            &state,
        );
        renderer.render_frame(&ctx, &swapchain.backbuffer, &params)?;
        ctx.present(&swapchain, 1)?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_veloren_frame_params(
    cam_pos: Vec3<f32>,
    yaw: f32,
    pitch: f32,
    width: u32,
    height: u32,
    day_phase: f32,
    tick_sec: f32,
    draw_chunks: i32,
    state: &State,
) -> VelorenFrameParams {
    let focus_off = cam_pos.map(f32::floor);
    let cam_rel = cam_pos - focus_off;
    let forward = Vec3::new(
        yaw.cos() * pitch.cos(),
        yaw.sin() * pitch.cos(),
        pitch.sin(),
    );
    let view_mat = look_at_rh_z_up(cam_rel, cam_rel + forward);
    let view_distance = (draw_chunks as f32 * 32.0).max(96.0);
    let aspect = width.max(1) as f32 / height.max(1) as f32;
    let proj_mat =
        perspective_d3d_rh_reversed_z(68.0f32.to_radians(), aspect, 0.15, view_distance * 2.5);

    let tod = TimeOfDay::new(f64::from((day_phase + 0.25).rem_euclid(1.0)) * DAY);
    let raw_sun = tod.get_sun_dir();
    let sun_dir = Vec3::new(raw_sun.x, 0.34, raw_sun.z).normalized();
    let moon_dir = tod.get_moon_dir().normalized();

    let cam_block = state
        .terrain()
        .get(cam_pos.map(|e| e.floor() as i32))
        .ok()
        .copied();
    let underwater = cam_block.is_some_and(|b| b.is_liquid());

    VelorenFrameParams {
        view_mat,
        proj_mat,
        camera_world_pos: cam_pos,
        sun_dir,
        moon_dir,
        time_of_day_sec: tod.0 as f32,
        tick_sec,
        view_distance,
        sea_level: CONFIG.sea_level,
        exposure: 1.65,
        gamma: 0.94,
        ambiance: 1.0,
        underwater,
        shadow_radius: (view_distance * 0.75).clamp(96.0, 220.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veloren_common::vol::WriteVol;

    #[test]
    fn veloren_ecs_physics_and_network_mpsc_round_trip() {
        let map_size_lg = MapSizeLg::new(Vec2::new(4, 4)).expect("valid MapSizeLg");
        let spawn = Vec3::new(48.0, 48.0, 12.0);
        let (mut state, player) = create_veloren_ecs_state(map_size_lg, spawn, "TestPlayer", 0.22);

        let mut floor_chunk = TerrainChunk::new(
            0,
            Block::new(BlockKind::Rock, Rgb::new(100, 100, 100)),
            Block::air(SpriteKind::Empty),
            TerrainChunkMeta::void(),
        );
        for x in 0..32 {
            for y in 0..32 {
                for z in 0..=6 {
                    let _ = floor_chunk.set(
                        Vec3::new(x, y, z),
                        Block::new(BlockKind::Grass, Rgb::new(70, 150, 60)),
                    );
                }
            }
        }
        state.insert_chunk(Vec2::new(1, 1), Arc::new(floor_chunk));

        let mut net = VelorenNetSession::start(None, "TestPlayer", 77)
            .expect("veloren_network MPSC session starts");

        let server_constants = ServerConstants {
            day_cycle_coefficient: 1.0,
        };
        let dt = Duration::from_secs_f32(1.0 / 30.0);
        for _ in 0..10 {
            state.tick(dt, true, None, &server_constants, |_, _| {});
            state.cleanup();
            let pos = state
                .read_component_copied::<Pos>(player)
                .expect("player Pos")
                .0;
            let vel = state
                .read_component_copied::<Vel>(player)
                .expect("player Vel")
                .0;
            net.send_player_state(pos, vel, 0.0, 0.0);
        }

        let start = Instant::now();
        while net.poll_acks() < 5 && start.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(10));
        }

        let end_pos = state
            .read_component_copied::<Pos>(player)
            .expect("player Pos")
            .0;
        assert!(
            end_pos.z < spawn.z,
            "Veloren ECS gravity should pull player downward from {:.2}, got {:.2}",
            spawn.z,
            end_pos.z
        );
        assert!(
            net.poll_acks() >= 5,
            "expected veloren_network MPSC acks >= 5, got {}",
            net.poll_acks()
        );
    }
}
