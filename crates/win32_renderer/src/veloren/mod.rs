//! Veloren Direct3D 11 3D renderer: directed sun shadow pass, opaque terrain pass over
//! 8-byte packed `TerrainVertex` + per-chunk `col_lights` (RGBA8) & `kinds` (R8_UINT)
//! textures, atmospheric skybox pass, and alpha-blended fluid pass over 8-byte `FluidVertex`.

#![allow(unsafe_op_in_unsafe_fn)]

use std::{collections::HashMap, mem::size_of, path::Path};

use vek::*;
use veloren_mesh::{FluidVertex, TerrainVertex, VelorenChunkMesh, build_quad_indices_u32};
use windows::Win32::Graphics::{
    Direct3D::D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    Direct3D11::{
        D3D11_CLEAR_DEPTH, D3D11_COMPARISON_GREATER_EQUAL, D3D11_COMPARISON_LESS_EQUAL,
        D3D11_CULL_BACK, D3D11_CULL_NONE, D3D11_FILTER_MIN_MAG_MIP_LINEAR,
        D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_INPUT_ELEMENT_DESC, D3D11_INPUT_PER_VERTEX_DATA,
        D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_TEXTURE_ADDRESS_WRAP, D3D11_VIEWPORT, ID3D11BlendState,
        ID3D11Buffer, ID3D11DepthStencilState, ID3D11InputLayout, ID3D11PixelShader,
        ID3D11RasterizerState, ID3D11SamplerState, ID3D11VertexShader,
    },
    Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_R32_UINT},
};
use windows_core::s;

use crate::core::{
    COLOR_FORMAT, ColorTarget, D3D11Context, DepthTarget, Texture2dResource, stride_of,
};

const VELOREN_SHADERS_HLSL: &str = include_str!("shaders.hlsl");
/// Swapchain & offscreen render-target format (Veloren shaders tonemap and output sRGB directly).
pub const VELOREN_COLOR_FORMAT: DXGI_FORMAT = COLOR_FORMAT;
pub const VELOREN_SHADOW_RES: u32 = 2048;

/// Frame-wide constant buffer matching `VelorenGlobals` in `veloren/shaders.hlsl`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
pub struct VelorenGlobals {
    pub view_mat: [[f32; 4]; 4],
    pub proj_mat: [[f32; 4]; 4],
    pub all_mat: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub shadow_view_proj: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub focus_off: [f32; 4],
    pub sun_dir: [f32; 4],
    pub moon_dir: [f32; 4],
    pub time_params: [f32; 4],
    pub render_params: [f32; 4],
}

const _: () = assert!(size_of::<VelorenGlobals>() == 416);
const _: () = assert!(size_of::<TerrainVertex>() == 8);
const _: () = assert!(size_of::<FluidVertex>() == 8);

/// Per-chunk uniform block matching `VelorenChunkLocals` in `veloren/shaders.hlsl`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug)]
struct VelorenChunkLocals {
    chunk_origin: [f32; 4],
    shadow_params: [f32; 4],
}

const _: () = assert!(size_of::<VelorenChunkLocals>() == 32);

/// Per-frame parameters supplied by `voxel_app`'s Veloren driver.
pub struct VelorenFrameParams {
    pub view_mat: Mat4<f32>,
    pub proj_mat: Mat4<f32>,
    pub camera_world_pos: Vec3<f32>,
    pub sun_dir: Vec3<f32>,
    pub moon_dir: Vec3<f32>,
    pub time_of_day_sec: f32,
    pub tick_sec: f32,
    pub view_distance: f32,
    pub sea_level: f32,
    pub exposure: f32,
    pub gamma: f32,
    pub ambiance: f32,
    pub underwater: bool,
    pub shadow_radius: f32,
}

/// GPU-resident Veloren chunk resources.
pub struct VelorenGpuChunk {
    pub opaque_vb: Option<ID3D11Buffer>,
    pub opaque_index_count: u32,
    pub fluid_vb: Option<ID3D11Buffer>,
    pub fluid_index_count: u32,
    pub col_lights_tex: Texture2dResource,
    pub kinds_tex: Texture2dResource,
    pub chunk_origin: Vec3<f32>,
    pub bounds_min: Vec3<f32>,
    pub bounds_max: Vec3<f32>,
}

/// Full Direct3D 11 renderer for Veloren worlds.
pub struct VelorenRenderer {
    u32_pair_layout: ID3D11InputLayout,
    shadow_vs: ID3D11VertexShader,
    terrain_vs: ID3D11VertexShader,
    terrain_ps: ID3D11PixelShader,
    sky_vs: ID3D11VertexShader,
    sky_ps: ID3D11PixelShader,
    fluid_vs: ID3D11VertexShader,
    fluid_ps: ID3D11PixelShader,
    shadow_depth_state: ID3D11DepthStencilState,
    terrain_depth_state: ID3D11DepthStencilState,
    sky_depth_state: ID3D11DepthStencilState,
    fluid_depth_state: ID3D11DepthStencilState,
    shadow_rast: ID3D11RasterizerState,
    terrain_rast: ID3D11RasterizerState,
    nocull_rast: ID3D11RasterizerState,
    fluid_blend: ID3D11BlendState,
    globals_cb: ID3D11Buffer,
    locals_cb: ID3D11Buffer,
    shadow_map: DepthTarget,
    shadow_sampler: ID3D11SamplerState,
    noise_tex: Texture2dResource,
    noise_sampler: ID3D11SamplerState,
    scene_depth: DepthTarget,
    quad_index_buf: ID3D11Buffer,
    quad_index_capacity_quads: usize,
    chunks: HashMap<Vec2<i32>, VelorenGpuChunk>,
}

impl VelorenRenderer {
    /// Compiles Veloren HLSL SM5.0 shaders, builds all 4 pipeline passes, loads `noise.png`
    /// (or generates fallback value noise), allocates the 2048×2048 shadow map, and initializes
    /// the shared repeating quad index buffer.
    pub fn new(ctx: &D3D11Context, noise_png_path: Option<&Path>) -> Result<Self, String> {
        let shadow_vs_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_shadow_vert",
            "vs_5_0",
        )?;
        let terrain_vs_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_terrain_vert",
            "vs_5_0",
        )?;
        let terrain_ps_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_terrain_frag",
            "ps_5_0",
        )?;
        let sky_vs_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_sky_vert",
            "vs_5_0",
        )?;
        let sky_ps_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_sky_frag",
            "ps_5_0",
        )?;
        let fluid_vs_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_fluid_vert",
            "vs_5_0",
        )?;
        let fluid_ps_bc = ctx.compile_hlsl(
            VELOREN_SHADERS_HLSL,
            "veloren.hlsl",
            "veloren_fluid_frag",
            "ps_5_0",
        )?;

        let shadow_vs = ctx.create_vertex_shader(&shadow_vs_bc)?;
        let terrain_vs = ctx.create_vertex_shader(&terrain_vs_bc)?;
        let terrain_ps = ctx.create_pixel_shader(&terrain_ps_bc)?;
        let sky_vs = ctx.create_vertex_shader(&sky_vs_bc)?;
        let sky_ps = ctx.create_pixel_shader(&sky_ps_bc)?;
        let fluid_vs = ctx.create_vertex_shader(&fluid_vs_bc)?;
        let fluid_ps = ctx.create_pixel_shader(&fluid_ps_bc)?;

        let u32_pair_layout = build_u32_pair_input_layout(ctx, &terrain_vs_bc)?;

        let noise_tex = load_or_generate_noise_texture(ctx, noise_png_path)?;
        let noise_sampler =
            ctx.create_sampler_state(D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_TEXTURE_ADDRESS_WRAP)?;
        let shadow_map = ctx.create_depth_target(VELOREN_SHADOW_RES, VELOREN_SHADOW_RES, true)?;
        let shadow_sampler =
            ctx.create_sampler_state(D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_TEXTURE_ADDRESS_CLAMP)?;
        let scene_depth = ctx.create_depth_target(1280, 720, false)?;

        let shadow_depth_state =
            ctx.create_depth_stencil_state(D3D11_COMPARISON_LESS_EQUAL, true)?;
        let terrain_depth_state =
            ctx.create_depth_stencil_state(D3D11_COMPARISON_GREATER_EQUAL, true)?;
        let sky_depth_state =
            ctx.create_depth_stencil_state(D3D11_COMPARISON_GREATER_EQUAL, false)?;
        let fluid_depth_state =
            ctx.create_depth_stencil_state(D3D11_COMPARISON_GREATER_EQUAL, false)?;

        let shadow_rast = ctx.create_rasterizer_state(D3D11_CULL_NONE, 2, 2.0)?;
        let terrain_rast = ctx.create_rasterizer_state(D3D11_CULL_BACK, 0, 0.0)?;
        let nocull_rast = ctx.create_rasterizer_state(D3D11_CULL_NONE, 0, 0.0)?;
        let fluid_blend = ctx.create_alpha_blend_state()?;

        let globals_cb = ctx.create_constant_buffer::<VelorenGlobals>()?;
        let locals_cb = ctx.create_constant_buffer::<VelorenChunkLocals>()?;

        let initial_quads = 131_072usize;
        let indices = build_quad_indices_u32(initial_quads);
        let quad_index_buf = ctx
            .upload_index_buffer_u32(&indices)
            .ok_or_else(|| "failed to allocate Veloren quad index buffer".to_string())?;

        Ok(Self {
            u32_pair_layout,
            shadow_vs,
            terrain_vs,
            terrain_ps,
            sky_vs,
            sky_ps,
            fluid_vs,
            fluid_ps,
            shadow_depth_state,
            terrain_depth_state,
            sky_depth_state,
            fluid_depth_state,
            shadow_rast,
            terrain_rast,
            nocull_rast,
            fluid_blend,
            globals_cb,
            locals_cb,
            shadow_map,
            shadow_sampler,
            noise_tex,
            noise_sampler,
            scene_depth,
            quad_index_buf,
            quad_index_capacity_quads: initial_quads,
            chunks: HashMap::new(),
        })
    }

    fn ensure_quad_index_capacity(&mut self, ctx: &D3D11Context, needed_quads: usize) {
        if needed_quads <= self.quad_index_capacity_quads {
            return;
        }
        let new_cap = needed_quads
            .next_power_of_two()
            .max(self.quad_index_capacity_quads * 2);
        let indices = build_quad_indices_u32(new_cap);
        if let Some(buf) = ctx.upload_index_buffer_u32(&indices) {
            self.quad_index_buf = buf;
            self.quad_index_capacity_quads = new_cap;
        }
    }

    /// Uploads or replaces a meshed Veloren terrain chunk on the GPU.
    pub fn upsert_chunk(
        &mut self,
        ctx: &D3D11Context,
        chunk_pos: Vec2<i32>,
        mesh: &VelorenChunkMesh,
    ) {
        let opaque_quads = mesh.opaque.len() / 4;
        let fluid_quads = mesh.fluid.len() / 4;
        if opaque_quads == 0 && fluid_quads == 0 {
            self.chunks.remove(&chunk_pos);
            return;
        }

        self.ensure_quad_index_capacity(ctx, opaque_quads.max(fluid_quads));

        let opaque_vb = if opaque_quads > 0 {
            ctx.upload_vertex_buffer(mesh.opaque.vertices())
        } else {
            None
        };
        let fluid_vb = if fluid_quads > 0 {
            ctx.upload_vertex_buffer(mesh.fluid.vertices())
        } else {
            None
        };

        let Ok(col_lights_tex) = ctx.create_texture_2d_rgba8(
            u32::from(mesh.atlas_size.x.max(1)),
            u32::from(mesh.atlas_size.y.max(1)),
            false,
            mesh.atlas_data.col_lights_bytes(),
        ) else {
            return;
        };
        let Ok(kinds_tex) = ctx.create_texture_2d_r8uint(
            u32::from(mesh.atlas_size.x.max(1)),
            u32::from(mesh.atlas_size.y.max(1)),
            mesh.atlas_data.kinds_bytes(),
        ) else {
            return;
        };

        let chunk_origin = Vec3::new((chunk_pos.x * 32) as f32, (chunk_pos.y * 32) as f32, 0.0);
        let gpu_chunk = VelorenGpuChunk {
            opaque_vb,
            opaque_index_count: (opaque_quads * 6) as u32,
            fluid_vb,
            fluid_index_count: (fluid_quads * 6) as u32,
            col_lights_tex,
            kinds_tex,
            chunk_origin,
            bounds_min: chunk_origin + mesh.bounds.min,
            bounds_max: chunk_origin + mesh.bounds.max,
        };
        self.chunks.insert(chunk_pos, gpu_chunk);
    }

    pub fn remove_chunk(&mut self, chunk_pos: Vec2<i32>) {
        self.chunks.remove(&chunk_pos);
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    fn ensure_depth_size(
        &mut self,
        ctx: &D3D11Context,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        if self.scene_depth.width != w || self.scene_depth.height != h {
            self.scene_depth = ctx.create_depth_target(w, h, false)?;
        }
        Ok(())
    }

    /// Executes a complete Veloren frame into `color_target`:
    /// 1. Directed sun shadow map (`D32_FLOAT`, `LessEqual`)
    /// 2. Main scene: Opaque terrain (`GreaterEqual`, `CullBack`) -> Skybox -> Sorted Fluid
    pub fn render_frame(
        &mut self,
        ctx: &D3D11Context,
        color_target: &ColorTarget,
        params: &VelorenFrameParams,
    ) -> Result<(), String> {
        let (width, height) = (color_target.width, color_target.height);
        self.ensure_depth_size(ctx, width, height)?;

        let focus_off = params.camera_world_pos.map(f32::floor);
        let cam_rel = params.camera_world_pos - focus_off;
        let all_mat = params.proj_mat * params.view_mat;
        let inv_view_proj = all_mat.inverted();

        let sun_dir = params
            .sun_dir
            .try_normalized()
            .unwrap_or(Vec3::new(0.4, 0.25, -0.88));
        let moon_dir = params.moon_dir.try_normalized().unwrap_or(-sun_dir);
        let shadow_view_proj = build_veloren_shadow_matrix(sun_dir, cam_rel, params.shadow_radius);

        let globals = VelorenGlobals {
            view_mat: params.view_mat.into_col_arrays(),
            proj_mat: params.proj_mat.into_col_arrays(),
            all_mat: all_mat.into_col_arrays(),
            inv_view_proj: inv_view_proj.into_col_arrays(),
            shadow_view_proj: shadow_view_proj.into_col_arrays(),
            cam_pos: [cam_rel.x, cam_rel.y, cam_rel.z, 1.0],
            focus_off: [focus_off.x, focus_off.y, focus_off.z, 0.0],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0],
            moon_dir: [moon_dir.x, moon_dir.y, moon_dir.z, 0.0],
            time_params: [
                params.time_of_day_sec,
                params.tick_sec,
                params.view_distance,
                params.sea_level,
            ],
            render_params: [
                params.exposure,
                params.gamma,
                params.ambiance,
                if params.underwater { 1.0 } else { 0.0 },
            ],
        };
        ctx.write_constant_buffer(&self.globals_cb, &globals);

        let mut draw_list: Vec<(&Vec2<i32>, &VelorenGpuChunk, f32)> = self
            .chunks
            .iter()
            .map(|(coord, chunk)| {
                let center = (chunk.bounds_min + chunk.bounds_max) * 0.5;
                let dist_sq = center.distance_squared(params.camera_world_pos);
                (coord, chunk, dist_sq)
            })
            .collect();
        draw_list.sort_by(|a, b| a.2.total_cmp(&b.2));

        let shadow_max_dist_sq = (params.shadow_radius + 64.0).powi(2);

        unsafe {
            let dc = &ctx.context;

            // Unbind SRVs before shadow DSV bind.
            dc.PSSetShaderResources(0, Some(&[None, None, None]));

            // -----------------------------------------------------------------
            // Pass 1: Directed Sun Shadow Map
            // -----------------------------------------------------------------
            dc.ClearDepthStencilView(&self.shadow_map.dsv, D3D11_CLEAR_DEPTH.0, 1.0, 0);
            dc.OMSetRenderTargets(None, &self.shadow_map.dsv);
            dc.OMSetDepthStencilState(&self.shadow_depth_state, 0);
            dc.OMSetBlendState(None, None, u32::MAX);
            dc.RSSetState(&self.shadow_rast);
            let svp = D3D11_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: VELOREN_SHADOW_RES as f32,
                Height: VELOREN_SHADOW_RES as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            dc.RSSetViewports(Some(&[svp]));
            dc.IASetInputLayout(&self.u32_pair_layout);
            dc.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            dc.IASetIndexBuffer(&self.quad_index_buf, DXGI_FORMAT_R32_UINT, 0);
            dc.VSSetShader(&self.shadow_vs, None);
            dc.PSSetShader(None, None);
            dc.VSSetConstantBuffers(
                0,
                Some(&[Some(self.globals_cb.clone()), Some(self.locals_cb.clone())]),
            );

            if sun_dir.z < -0.04 {
                let stride = stride_of::<TerrainVertex>();
                for &(_coord, chunk, dist_sq) in &draw_list {
                    if dist_sq > shadow_max_dist_sq {
                        continue;
                    }
                    if let Some(vb) = &chunk.opaque_vb {
                        let locals = VelorenChunkLocals {
                            chunk_origin: [
                                chunk.chunk_origin.x,
                                chunk.chunk_origin.y,
                                chunk.chunk_origin.z,
                                0.0,
                            ],
                            shadow_params: [0.0012, 0.78, 1.0, 0.0],
                        };
                        ctx.write_constant_buffer(&self.locals_cb, &locals);
                        let vbs = [Some(vb.clone())];
                        let strides = [stride];
                        let offsets = [0u32];
                        dc.IASetVertexBuffers(
                            0,
                            1,
                            Some(vbs.as_ptr()),
                            Some(strides.as_ptr()),
                            Some(offsets.as_ptr()),
                        );
                        dc.DrawIndexed(chunk.opaque_index_count, 0, 0);
                    }
                }
            }

            // -----------------------------------------------------------------
            // Pass 2: Main Scene (Opaque Terrain -> Skybox -> Fluid)
            // -----------------------------------------------------------------
            let clear_col = [0.12f32, 0.25, 0.45, 1.0];
            dc.ClearRenderTargetView(&color_target.rtv, &clear_col);
            dc.ClearDepthStencilView(&self.scene_depth.dsv, D3D11_CLEAR_DEPTH.0, 0.0, 0);
            dc.OMSetRenderTargets(
                Some(&[Some(color_target.rtv.clone())]),
                &self.scene_depth.dsv,
            );
            let vp = D3D11_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            dc.RSSetViewports(Some(&[vp]));

            // 2a. Opaque Terrain (front-to-back)
            dc.OMSetDepthStencilState(&self.terrain_depth_state, 0);
            dc.OMSetBlendState(None, None, u32::MAX);
            dc.RSSetState(&self.terrain_rast);
            dc.IASetInputLayout(&self.u32_pair_layout);
            dc.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            dc.IASetIndexBuffer(&self.quad_index_buf, DXGI_FORMAT_R32_UINT, 0);
            dc.VSSetShader(&self.terrain_vs, None);
            dc.PSSetShader(&self.terrain_ps, None);
            dc.VSSetConstantBuffers(
                0,
                Some(&[Some(self.globals_cb.clone()), Some(self.locals_cb.clone())]),
            );
            dc.PSSetConstantBuffers(
                0,
                Some(&[Some(self.globals_cb.clone()), Some(self.locals_cb.clone())]),
            );
            dc.PSSetSamplers(0, Some(&[Some(self.shadow_sampler.clone())]));

            let terrain_stride = stride_of::<TerrainVertex>();
            for &(_coord, chunk, _dist_sq) in &draw_list {
                if let Some(vb) = &chunk.opaque_vb {
                    let locals = VelorenChunkLocals {
                        chunk_origin: [
                            chunk.chunk_origin.x,
                            chunk.chunk_origin.y,
                            chunk.chunk_origin.z,
                            0.0,
                        ],
                        shadow_params: [0.0012, 0.78, 1.0, 0.0],
                    };
                    ctx.write_constant_buffer(&self.locals_cb, &locals);
                    dc.PSSetShaderResources(
                        0,
                        Some(&[
                            Some(chunk.col_lights_tex.srv.clone()),
                            Some(chunk.kinds_tex.srv.clone()),
                            self.shadow_map.srv.clone(),
                        ]),
                    );
                    let vbs = [Some(vb.clone())];
                    let strides = [terrain_stride];
                    let offsets = [0u32];
                    dc.IASetVertexBuffers(
                        0,
                        1,
                        Some(vbs.as_ptr()),
                        Some(strides.as_ptr()),
                        Some(offsets.as_ptr()),
                    );
                    dc.DrawIndexed(chunk.opaque_index_count, 0, 0);
                }
            }

            // 2b. Skybox (at reversed-Z = 0.0)
            dc.OMSetDepthStencilState(&self.sky_depth_state, 0);
            dc.OMSetBlendState(None, None, u32::MAX);
            dc.RSSetState(&self.nocull_rast);
            dc.IASetInputLayout(None);
            dc.VSSetShader(&self.sky_vs, None);
            dc.PSSetShader(&self.sky_ps, None);
            dc.PSSetConstantBuffers(0, Some(&[Some(self.globals_cb.clone())]));
            dc.Draw(3, 0);

            // 2c. Translucent Fluid (back-to-front)
            dc.OMSetDepthStencilState(&self.fluid_depth_state, 0);
            dc.OMSetBlendState(&self.fluid_blend, None, u32::MAX);
            dc.RSSetState(&self.nocull_rast);
            dc.IASetInputLayout(&self.u32_pair_layout);
            dc.IASetIndexBuffer(&self.quad_index_buf, DXGI_FORMAT_R32_UINT, 0);
            dc.VSSetShader(&self.fluid_vs, None);
            dc.PSSetShader(&self.fluid_ps, None);
            dc.VSSetConstantBuffers(
                0,
                Some(&[Some(self.globals_cb.clone()), Some(self.locals_cb.clone())]),
            );
            dc.PSSetConstantBuffers(
                0,
                Some(&[Some(self.globals_cb.clone()), Some(self.locals_cb.clone())]),
            );
            dc.PSSetShaderResources(
                0,
                Some(&[
                    Some(self.noise_tex.srv.clone()),
                    None,
                    self.shadow_map.srv.clone(),
                ]),
            );
            dc.PSSetSamplers(
                0,
                Some(&[
                    Some(self.shadow_sampler.clone()),
                    Some(self.noise_sampler.clone()),
                ]),
            );

            let fluid_stride = stride_of::<FluidVertex>();
            for &(_coord, chunk, _dist_sq) in draw_list.iter().rev() {
                if let Some(vb) = &chunk.fluid_vb {
                    let locals = VelorenChunkLocals {
                        chunk_origin: [
                            chunk.chunk_origin.x,
                            chunk.chunk_origin.y,
                            chunk.chunk_origin.z,
                            0.0,
                        ],
                        shadow_params: [0.0012, 0.78, 1.0, 0.0],
                    };
                    ctx.write_constant_buffer(&self.locals_cb, &locals);
                    let vbs = [Some(vb.clone())];
                    let strides = [fluid_stride];
                    let offsets = [0u32];
                    dc.IASetVertexBuffers(
                        0,
                        1,
                        Some(vbs.as_ptr()),
                        Some(strides.as_ptr()),
                        Some(offsets.as_ptr()),
                    );
                    dc.DrawIndexed(chunk.fluid_index_count, 0, 0);
                }
            }

            // Unbind SRVs cleanly at end of frame.
            dc.PSSetShaderResources(0, Some(&[None, None, None]));
        }

        Ok(())
    }
}

/// Constructs a Direct3D 11 right-handed reversed-Z perspective projection matrix
/// (`near -> 1.0`, `far -> 0.0`, Y-up clip space).
pub fn perspective_d3d_rh_reversed_z(
    fov_y_rad: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> Mat4<f32> {
    let f = 1.0 / (fov_y_rad * 0.5).tan();
    let inv_range = 1.0 / (far - near);
    Mat4::from_col_arrays([
        [f / aspect.max(1e-4), 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, near * inv_range, -1.0],
        [0.0, 0.0, far * near * inv_range, 0.0],
    ])
}

/// Constructs a Direct3D 11 right-handed orthographic projection matrix mapping `[near, far]` to `[0, 1]`.
pub fn ortho_d3d_rh_zo(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> Mat4<f32> {
    let rml = right - left;
    let tmb = top - bottom;
    let fmn = far - near;
    Mat4::from_col_arrays([
        [2.0 / rml, 0.0, 0.0, 0.0],
        [0.0, 2.0 / tmb, 0.0, 0.0],
        [0.0, 0.0, -1.0 / fmn, 0.0],
        [
            -(right + left) / rml,
            -(top + bottom) / tmb,
            -near / fmn,
            1.0,
        ],
    ])
}

/// Builds a `+Z`-up right-handed view matrix for Veloren cameras (focus-relative coordinates).
pub fn look_at_rh_z_up(eye: Vec3<f32>, target: Vec3<f32>) -> Mat4<f32> {
    let f = (target - eye).try_normalized().unwrap_or(Vec3::unit_y());
    let up_ref = if f.z.abs() > 0.99 {
        Vec3::unit_y()
    } else {
        Vec3::unit_z()
    };
    let s = f.cross(up_ref).normalized();
    let u = s.cross(f);
    Mat4::from_col_arrays([
        [s.x, u.x, -f.x, 0.0],
        [s.y, u.y, -f.y, 0.0],
        [s.z, u.z, -f.z, 0.0],
        [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
    ])
}

fn build_veloren_shadow_matrix(
    sun_dir: Vec3<f32>,
    target_rel: Vec3<f32>,
    radius: f32,
) -> Mat4<f32> {
    let radius = radius.max(64.0);
    let dist = radius * 2.2;
    let eye = target_rel - sun_dir * dist;
    let view = look_at_rh_z_up(eye, target_rel);
    let proj = ortho_d3d_rh_zo(-radius, radius, -radius, radius, 4.0, dist * 2.4);
    proj * view
}

fn build_u32_pair_input_layout(
    ctx: &D3D11Context,
    vs_bytecode: &[u8],
) -> Result<ID3D11InputLayout, String> {
    let elements = [
        D3D11_INPUT_ELEMENT_DESC {
            SemanticName: s!("POSNORM"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32_UINT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
        D3D11_INPUT_ELEMENT_DESC {
            SemanticName: s!("ATLAS"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32_UINT,
            InputSlot: 0,
            AlignedByteOffset: 4,
            InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        },
    ];
    unsafe {
        let mut layout = None;
        ctx.device
            .CreateInputLayout(&elements, vs_bytecode, Some(&mut layout))
            .map_err(|e| format!("CreateInputLayout(Veloren u32 pair) failed: {e}"))?;
        layout.ok_or_else(|| "Veloren InputLayout was null".to_string())
    }
}

fn load_or_generate_noise_texture(
    ctx: &D3D11Context,
    path: Option<&Path>,
) -> Result<Texture2dResource, String> {
    if let Some(p) = path
        && let Ok(img) = image::open(p)
    {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        return ctx.create_texture_2d_rgba8(w, h, false, rgba.as_raw());
    }

    let (w, h) = (128u32, 128u32);
    let mut pixels = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let mut n = x
                .wrapping_mul(374_761_393)
                .wrapping_add(y.wrapping_mul(668_265_263));
            n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
            let v = ((n ^ (n >> 16)) & 0xFF) as u8;
            let idx = ((y * w + x) * 4) as usize;
            pixels[idx] = v;
            pixels[idx + 1] = v;
            pixels[idx + 2] = v;
            pixels[idx + 3] = 255;
        }
    }
    ctx.create_texture_2d_rgba8(w, h, false, &pixels)
}
