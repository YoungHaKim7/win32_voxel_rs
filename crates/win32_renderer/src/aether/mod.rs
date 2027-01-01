//! Aetherwork Direct3D 11 3D renderer: directional shadow pass, opaque voxel pass,
//! procedural sky pass, and translucent water/glass pass over 36-byte `BlockVertex`.

#![allow(unsafe_op_in_unsafe_fn)]

use std::{collections::HashMap, mem::size_of};

use voxel_mesh::{
    BlockVertex, ChunkCoord, ChunkMesh,
    graphics::{GraphicsSettingsUbo, SHADOW_MAP_RESOLUTION},
    math::Frustum,
    packs::BlockTextureAtlas,
};
use windows::Win32::Graphics::{
    Direct3D::D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    Direct3D11::{
        D3D11_CLEAR_DEPTH, D3D11_COMPARISON_GREATER, D3D11_COMPARISON_GREATER_EQUAL,
        D3D11_COMPARISON_LESS_EQUAL, D3D11_CULL_BACK, D3D11_CULL_NONE,
        D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_FILTER_MIN_MAG_POINT_MIP_LINEAR,
        D3D11_INPUT_ELEMENT_DESC, D3D11_INPUT_PER_VERTEX_DATA, D3D11_TEXTURE_ADDRESS_CLAMP,
        D3D11_TEXTURE_ADDRESS_WRAP, D3D11_VIEWPORT, ID3D11BlendState, ID3D11Buffer,
        ID3D11DepthStencilState, ID3D11InputLayout, ID3D11PixelShader, ID3D11RasterizerState,
        ID3D11SamplerState, ID3D11VertexShader,
    },
    Dxgi::Common::{
        DXGI_FORMAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT,
    },
};
use windows_core::s;

use crate::core::{
    COLOR_FORMAT, ColorTarget, D3D11Context, DepthTarget, GpuMesh, Texture2dResource,
};

const AETHER_SHADERS_HLSL: &str = include_str!("shaders.hlsl");
/// Swapchain & offscreen render-target format (Aetherwork shaders output direct sRGB colors).
pub const AETHER_COLOR_FORMAT: DXGI_FORMAT = COLOR_FORMAT;

/// Per-frame constant buffer passed to `aether_voxel_vert` and `aether_voxel_frag`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct AetherPushData {
    pub view_proj: [[f32; 4]; 4],
    pub sky_tint_fog: [f32; 4],
    pub wind_weather: [f32; 4],
    pub env_params: [f32; 4],
    pub camera_pos_pad: [f32; 4],
    pub season_pad: [u32; 4],
}

const _: () = assert!(size_of::<AetherPushData>() == 144);
const _: () = assert!(size_of::<BlockVertex>() == 36);
const _: () = assert!(size_of::<GraphicsSettingsUbo>() == 304);

#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct ShadowPush {
    shadow_view_proj: [[f32; 4]; 4],
}

const _: () = assert!(size_of::<ShadowPush>() == 64);

#[repr(C, align(16))]
#[derive(Copy, Clone)]
struct SkyPush {
    camera_and_time: [f32; 4],
}

const _: () = assert!(size_of::<SkyPush>() == 16);

/// GPU-resident chunk entry holding opaque and water/translucent indexed meshes plus bounds.
pub struct AetherGpuChunk {
    pub opaque: Option<GpuMesh>,
    pub opaque_bounds: Option<([f32; 3], [f32; 3])>,
    pub water: Option<GpuMesh>,
    pub water_bounds: Option<([f32; 3], [f32; 3])>,
    pub center: [f32; 3],
}

/// Per-frame parameters for [`AetherRenderer::render_frame`].
pub struct AetherFrameParams {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    pub sky_tint_rgb: [f32; 3],
    pub fog_density: f32,
    pub wind_xz: [f32; 2],
    pub precipitation_intensity: f32,
    pub lightning_flash: f32,
    pub season_id: u32,
    pub snow_cover: f32,
    pub time_seconds: f32,
    pub underwater: f32,
    pub settings_ubo: GraphicsSettingsUbo,
}

/// Full Direct3D 11 renderer for Aetherwork worlds.
pub struct AetherRenderer {
    block_layout: ID3D11InputLayout,
    shadow_vs: ID3D11VertexShader,
    voxel_vs: ID3D11VertexShader,
    voxel_ps: ID3D11PixelShader,
    sky_vs: ID3D11VertexShader,
    sky_ps: ID3D11PixelShader,
    shadow_depth_state: ID3D11DepthStencilState,
    opaque_depth_state: ID3D11DepthStencilState,
    sky_depth_state: ID3D11DepthStencilState,
    water_depth_state: ID3D11DepthStencilState,
    shadow_rast: ID3D11RasterizerState,
    opaque_rast: ID3D11RasterizerState,
    nocull_rast: ID3D11RasterizerState,
    water_blend: ID3D11BlendState,
    push_cb: ID3D11Buffer,
    settings_cb: ID3D11Buffer,
    shadow_cb: ID3D11Buffer,
    sky_cb: ID3D11Buffer,
    atlas_tex: Texture2dResource,
    block_sampler: ID3D11SamplerState,
    shadow_map: DepthTarget,
    shadow_sampler: ID3D11SamplerState,
    scene_depth: DepthTarget,
    chunks: HashMap<ChunkCoord, AetherGpuChunk>,
}

impl AetherRenderer {
    /// Compiles Aetherwork HLSL SM5.0 shaders, builds all pipeline states, uploads the
    /// hardware-mipmapped 129-layer 2D-array block atlas, and allocates the 2048×2048 shadow map.
    pub fn new(ctx: &D3D11Context, atlas: &BlockTextureAtlas) -> Result<Self, String> {
        let shadow_vs_bc = ctx.compile_hlsl(
            AETHER_SHADERS_HLSL,
            "aether.hlsl",
            "aether_shadow_vert",
            "vs_5_0",
        )?;
        let voxel_vs_bc = ctx.compile_hlsl(
            AETHER_SHADERS_HLSL,
            "aether.hlsl",
            "aether_voxel_vert",
            "vs_5_0",
        )?;
        let voxel_ps_bc = ctx.compile_hlsl(
            AETHER_SHADERS_HLSL,
            "aether.hlsl",
            "aether_voxel_frag",
            "ps_5_0",
        )?;
        let sky_vs_bc = ctx.compile_hlsl(
            AETHER_SHADERS_HLSL,
            "aether.hlsl",
            "aether_sky_vert",
            "vs_5_0",
        )?;
        let sky_ps_bc = ctx.compile_hlsl(
            AETHER_SHADERS_HLSL,
            "aether.hlsl",
            "aether_sky_frag",
            "ps_5_0",
        )?;

        let shadow_vs = ctx.create_vertex_shader(&shadow_vs_bc)?;
        let voxel_vs = ctx.create_vertex_shader(&voxel_vs_bc)?;
        let voxel_ps = ctx.create_pixel_shader(&voxel_ps_bc)?;
        let sky_vs = ctx.create_vertex_shader(&sky_vs_bc)?;
        let sky_ps = ctx.create_pixel_shader(&sky_ps_bc)?;

        let block_layout = build_block_input_layout(ctx, &voxel_vs_bc)?;

        let atlas_tex = ctx.create_texture_2d_array_rgba8(
            atlas.tile_width,
            atlas.tile_height,
            atlas.layer_count,
            false,
            &atlas.pixels,
        )?;
        let block_sampler = ctx.create_sampler_state(
            D3D11_FILTER_MIN_MAG_POINT_MIP_LINEAR,
            D3D11_TEXTURE_ADDRESS_WRAP,
        )?;
        let shadow_map =
            ctx.create_depth_target(SHADOW_MAP_RESOLUTION, SHADOW_MAP_RESOLUTION, true)?;
        let shadow_sampler =
            ctx.create_sampler_state(D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_TEXTURE_ADDRESS_CLAMP)?;
        let scene_depth = ctx.create_depth_target(1280, 720, false)?;

        let shadow_depth_state =
            ctx.create_depth_stencil_state(D3D11_COMPARISON_LESS_EQUAL, true)?;
        let opaque_depth_state = ctx.create_depth_stencil_state(D3D11_COMPARISON_GREATER, true)?;
        let sky_depth_state =
            ctx.create_depth_stencil_state(D3D11_COMPARISON_GREATER_EQUAL, false)?;
        let water_depth_state = ctx.create_depth_stencil_state(D3D11_COMPARISON_GREATER, false)?;

        let shadow_rast = ctx.create_rasterizer_state(D3D11_CULL_BACK, 2, 1.5)?;
        let opaque_rast = ctx.create_rasterizer_state(D3D11_CULL_BACK, 0, 0.0)?;
        let nocull_rast = ctx.create_rasterizer_state(D3D11_CULL_NONE, 0, 0.0)?;
        let water_blend = ctx.create_alpha_blend_state()?;

        let push_cb = ctx.create_constant_buffer::<AetherPushData>()?;
        let settings_cb = ctx.create_constant_buffer::<GraphicsSettingsUbo>()?;
        let shadow_cb = ctx.create_constant_buffer::<ShadowPush>()?;
        let sky_cb = ctx.create_constant_buffer::<SkyPush>()?;

        Ok(Self {
            block_layout,
            shadow_vs,
            voxel_vs,
            voxel_ps,
            sky_vs,
            sky_ps,
            shadow_depth_state,
            opaque_depth_state,
            sky_depth_state,
            water_depth_state,
            shadow_rast,
            opaque_rast,
            nocull_rast,
            water_blend,
            push_cb,
            settings_cb,
            shadow_cb,
            sky_cb,
            atlas_tex,
            block_sampler,
            shadow_map,
            shadow_sampler,
            scene_depth,
            chunks: HashMap::new(),
        })
    }

    /// Uploads or replaces GPU buffers for chunk `coord`. Empty meshes remove the chunk entry.
    pub fn upload_chunk(&mut self, ctx: &D3D11Context, coord: ChunkCoord, mesh: &ChunkMesh) {
        let opaque = ctx.upload_indexed_mesh_u32(&mesh.vertices, &mesh.indices);
        let water = ctx.upload_indexed_mesh_u32(&mesh.water_vertices, &mesh.water_indices);
        if opaque.is_none() && water.is_none() {
            self.chunks.remove(&coord);
            return;
        }
        let opaque_bounds = mesh.compute_bounds();
        let water_bounds = mesh.compute_water_bounds();
        let center = opaque_bounds
            .or(water_bounds)
            .map(|(mn, mx)| {
                [
                    0.5 * (mn[0] + mx[0]),
                    0.5 * (mn[1] + mx[1]),
                    0.5 * (mn[2] + mx[2]),
                ]
            })
            .unwrap_or([
                (coord.cx * 16 + 8) as f32,
                260.0,
                (coord.cz * 16 + 8) as f32,
            ]);

        self.chunks.insert(
            coord,
            AetherGpuChunk {
                opaque,
                opaque_bounds,
                water,
                water_bounds,
                center,
            },
        );
    }

    /// Removes chunk `coord` from GPU memory.
    pub fn remove_chunk(&mut self, coord: ChunkCoord) {
        self.chunks.remove(&coord);
    }

    /// Number of resident GPU chunks.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    fn ensure_depth(&mut self, ctx: &D3D11Context, w: u32, h: u32) -> Result<(), String> {
        let w = w.max(1);
        let h = h.max(1);
        if self.scene_depth.width != w || self.scene_depth.height != h {
            self.scene_depth = ctx.create_depth_target(w, h, false)?;
        }
        Ok(())
    }

    /// Executes Shadow -> Opaque -> Sky -> Water passes into `color_target`.
    pub fn render_frame(
        &mut self,
        ctx: &D3D11Context,
        color_target: &ColorTarget,
        params: &AetherFrameParams,
    ) -> Result<(), String> {
        let (w, h) = (color_target.width, color_target.height);
        self.ensure_depth(ctx, w, h)?;

        let frustum = Frustum::from_view_proj(params.view_proj);
        let shadow_frustum = Frustum::from_view_proj(params.settings_ubo.shadow_view_proj);

        let push = AetherPushData {
            view_proj: params.view_proj,
            sky_tint_fog: [
                params.sky_tint_rgb[0],
                params.sky_tint_rgb[1],
                params.sky_tint_rgb[2],
                params.fog_density,
            ],
            wind_weather: [
                params.wind_xz[0],
                params.wind_xz[1],
                params.precipitation_intensity,
                0.0,
            ],
            env_params: [
                params.lightning_flash,
                params.snow_cover,
                params.time_seconds,
                params.underwater,
            ],
            camera_pos_pad: [
                params.camera_pos[0],
                params.camera_pos[1],
                params.camera_pos[2],
                0.0,
            ],
            season_pad: [params.season_id, 0, 0, 0],
        };
        let shadow_push = ShadowPush {
            shadow_view_proj: params.settings_ubo.shadow_view_proj,
        };
        let sky_push = SkyPush {
            camera_and_time: [
                params.camera_pos[0],
                params.camera_pos[1],
                params.camera_pos[2],
                params.time_seconds,
            ],
        };

        ctx.write_constant_buffer(&self.push_cb, &push);
        ctx.write_constant_buffer(&self.settings_cb, &params.settings_ubo);
        ctx.write_constant_buffer(&self.shadow_cb, &shadow_push);
        ctx.write_constant_buffer(&self.sky_cb, &sky_push);

        unsafe {
            let dc = &ctx.context;

            // Unbind SRVs before binding shadow DSV so D3D11 never sees a read/write hazard.
            dc.PSSetShaderResources(0, Some(&[None, None]));

            // ---------------------------------------------------------------
            // Pass 1: Directional Shadow Map (2048x2048 D32_FLOAT)
            // ---------------------------------------------------------------
            if params.settings_ubo.celestial_params[3] > 0.01 {
                dc.ClearDepthStencilView(&self.shadow_map.dsv, D3D11_CLEAR_DEPTH.0, 1.0, 0);
                dc.OMSetRenderTargets(None, &self.shadow_map.dsv);
                dc.OMSetDepthStencilState(&self.shadow_depth_state, 0);
                dc.OMSetBlendState(None, None, u32::MAX);
                dc.RSSetState(&self.shadow_rast);
                let svp = D3D11_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: SHADOW_MAP_RESOLUTION as f32,
                    Height: SHADOW_MAP_RESOLUTION as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                };
                dc.RSSetViewports(Some(&[svp]));
                dc.IASetInputLayout(&self.block_layout);
                dc.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                dc.VSSetShader(&self.shadow_vs, None);
                dc.PSSetShader(None, None);
                dc.VSSetConstantBuffers(0, Some(&[Some(self.shadow_cb.clone())]));

                for chunk in self.chunks.values() {
                    let Some(mesh) = chunk.opaque.as_ref() else {
                        continue;
                    };
                    if let Some((mn, mx)) = chunk.opaque_bounds
                        && !shadow_frustum.intersects_aabb(mn, mx)
                    {
                        continue;
                    }
                    let vbs = [Some(mesh.vertex_buf.clone())];
                    let strides = [mesh.vertex_stride];
                    let offsets = [0u32];
                    dc.IASetVertexBuffers(
                        0,
                        1,
                        Some(vbs.as_ptr()),
                        Some(strides.as_ptr()),
                        Some(offsets.as_ptr()),
                    );
                    dc.IASetIndexBuffer(&mesh.index_buf, DXGI_FORMAT_R32_UINT, 0);
                    dc.DrawIndexed(mesh.index_count, 0, 0);
                }
            }

            // ---------------------------------------------------------------
            // Pass 2: Main Scene (Opaque -> Sky -> Water)
            // ---------------------------------------------------------------
            let clear_col = [
                params.settings_ubo.sky_horizon_twilight[0],
                params.settings_ubo.sky_horizon_twilight[1],
                params.settings_ubo.sky_horizon_twilight[2],
                1.0,
            ];
            dc.ClearRenderTargetView(&color_target.rtv, &clear_col);
            dc.ClearDepthStencilView(&self.scene_depth.dsv, D3D11_CLEAR_DEPTH.0, 0.0, 0);
            dc.OMSetRenderTargets(
                Some(&[Some(color_target.rtv.clone())]),
                &self.scene_depth.dsv,
            );
            let vp = D3D11_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: w as f32,
                Height: h as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            dc.RSSetViewports(Some(&[vp]));

            // Subpass A: Opaque terrain
            dc.OMSetDepthStencilState(&self.opaque_depth_state, 0);
            dc.OMSetBlendState(None, None, u32::MAX);
            dc.RSSetState(&self.opaque_rast);
            dc.IASetInputLayout(&self.block_layout);
            dc.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            dc.VSSetShader(&self.voxel_vs, None);
            dc.PSSetShader(&self.voxel_ps, None);
            dc.VSSetConstantBuffers(0, Some(&[Some(self.push_cb.clone())]));
            dc.PSSetConstantBuffers(
                0,
                Some(&[Some(self.push_cb.clone()), Some(self.settings_cb.clone())]),
            );
            dc.PSSetShaderResources(
                0,
                Some(&[
                    Some(self.atlas_tex.srv.clone()),
                    self.shadow_map.srv.clone(),
                ]),
            );
            dc.PSSetSamplers(
                0,
                Some(&[
                    Some(self.block_sampler.clone()),
                    Some(self.shadow_sampler.clone()),
                ]),
            );

            for chunk in self.chunks.values() {
                let Some(mesh) = chunk.opaque.as_ref() else {
                    continue;
                };
                if let Some((mn, mx)) = chunk.opaque_bounds
                    && !frustum.intersects_aabb(mn, mx)
                {
                    continue;
                }
                let vbs = [Some(mesh.vertex_buf.clone())];
                let strides = [mesh.vertex_stride];
                let offsets = [0u32];
                dc.IASetVertexBuffers(
                    0,
                    1,
                    Some(vbs.as_ptr()),
                    Some(strides.as_ptr()),
                    Some(offsets.as_ptr()),
                );
                dc.IASetIndexBuffer(&mesh.index_buf, DXGI_FORMAT_R32_UINT, 0);
                dc.DrawIndexed(mesh.index_count, 0, 0);
            }

            // Subpass B: Procedural Sky (reversed-Z far = 0.0)
            dc.OMSetDepthStencilState(&self.sky_depth_state, 0);
            dc.OMSetBlendState(None, None, u32::MAX);
            dc.RSSetState(&self.nocull_rast);
            dc.IASetInputLayout(None);
            dc.VSSetShader(&self.sky_vs, None);
            dc.PSSetShader(&self.sky_ps, None);
            dc.PSSetConstantBuffers(
                1,
                Some(&[Some(self.settings_cb.clone()), Some(self.sky_cb.clone())]),
            );
            dc.Draw(3, 0);

            // Subpass C: Water & Translucents (sorted back-to-front)
            let mut water_draws: Vec<(f32, &GpuMesh)> = Vec::new();
            for chunk in self.chunks.values() {
                let Some(mesh) = chunk.water.as_ref() else {
                    continue;
                };
                if let Some((mn, mx)) = chunk.water_bounds
                    && !frustum.intersects_aabb(mn, mx)
                {
                    continue;
                }
                let dx = chunk.center[0] - params.camera_pos[0];
                let dy = chunk.center[1] - params.camera_pos[1];
                let dz = chunk.center[2] - params.camera_pos[2];
                water_draws.push((dx * dx + dy * dy + dz * dz, mesh));
            }
            if !water_draws.is_empty() {
                water_draws.sort_by(|a, b| b.0.total_cmp(&a.0));
                dc.OMSetDepthStencilState(&self.water_depth_state, 0);
                dc.OMSetBlendState(&self.water_blend, None, u32::MAX);
                dc.RSSetState(&self.nocull_rast);
                dc.IASetInputLayout(&self.block_layout);
                dc.VSSetShader(&self.voxel_vs, None);
                dc.PSSetShader(&self.voxel_ps, None);
                dc.VSSetConstantBuffers(0, Some(&[Some(self.push_cb.clone())]));
                dc.PSSetConstantBuffers(
                    0,
                    Some(&[Some(self.push_cb.clone()), Some(self.settings_cb.clone())]),
                );
                dc.PSSetShaderResources(
                    0,
                    Some(&[
                        Some(self.atlas_tex.srv.clone()),
                        self.shadow_map.srv.clone(),
                    ]),
                );
                dc.PSSetSamplers(
                    0,
                    Some(&[
                        Some(self.block_sampler.clone()),
                        Some(self.shadow_sampler.clone()),
                    ]),
                );
                for (_, mesh) in water_draws {
                    let vbs = [Some(mesh.vertex_buf.clone())];
                    let strides = [mesh.vertex_stride];
                    let offsets = [0u32];
                    dc.IASetVertexBuffers(
                        0,
                        1,
                        Some(vbs.as_ptr()),
                        Some(strides.as_ptr()),
                        Some(offsets.as_ptr()),
                    );
                    dc.IASetIndexBuffer(&mesh.index_buf, DXGI_FORMAT_R32_UINT, 0);
                    dc.DrawIndexed(mesh.index_count, 0, 0);
                }
            }

            // Unbind SRVs at end of frame to keep shadow DSV clean next frame.
            dc.PSSetShaderResources(0, Some(&[None, None]));
        }

        Ok(())
    }
}

fn build_block_input_layout(
    ctx: &D3D11Context,
    vs_bytecode: &[u8],
) -> Result<ID3D11InputLayout, String> {
    let elements = [
        D3D11_INPUT_ELEMENT_DESC {
            SemanticName: s!("POSITION"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
        D3D11_INPUT_ELEMENT_DESC {
            SemanticName: s!("NORMAL"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 12,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
        D3D11_INPUT_ELEMENT_DESC {
            SemanticName: s!("TEXCOORD"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 24,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
        D3D11_INPUT_ELEMENT_DESC {
            SemanticName: s!("TEXLAYER"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32_UINT,
            InputSlot: 0,
            AlignedByteOffset: 32,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
    ];
    unsafe {
        let mut layout = None;
        ctx.device
            .CreateInputLayout(&elements, vs_bytecode, Some(&mut layout))
            .map_err(|e| format!("CreateInputLayout(BlockVertex) failed: {e}"))?;
        layout.ok_or_else(|| "BlockVertex InputLayout was null".to_string())
    }
}
