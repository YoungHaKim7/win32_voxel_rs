//! Shared Windows Direct3D 11 + DXGI 1.2 + HLSL SM5.0 3D renderer built directly on
//! `windows` 0.101 COM ABI and `unsafe` FFI — zero `wgpu` or `ash` dependencies.
//!
//! - [`core`]: D3D11 device (hardware + WARP fallback), DXGI 1.2 flip-model swapchain,
//!   HLSL `D3DCompile`, GPU meshes, dynamic constant buffers, 2D/R8Uint/mipmapped-2D-Array
//!   textures, `R32_TYPELESS`/`D32_FLOAT`/`R32_FLOAT` shadow/depth targets, and SSSE3 SIMD
//!   BGRA->RGBA staging readback + PNG export.
//! - [`aether`]: 4-pass Aetherwork voxel renderer (2048px PCF shadow, opaque, sky, water).
//! - [`veloren`]: 4-pass Veloren voxel renderer (2048px PCF shadow, opaque, sky, fluid).

#![feature(likely_unlikely, strict_provenance_lints)]
#![warn(implicit_provenance_casts)]

#[cfg(feature = "aetherwork")]
pub mod aether;
pub mod core;
#[cfg(feature = "veloren")]
pub mod veloren;

pub use crate::core::{
    COLOR_FORMAT, ColorTarget, D3D11Context, DepthTarget, GpuMesh, SwapchainSurface,
    Texture2dResource, stride_of, swizzle_bgra_to_rgba_opaque,
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use windows::Win32::Graphics::{
        Direct3D::D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
        Direct3D11::{
            D3D11_CLEAR_DEPTH, D3D11_COMPARISON_GREATER, D3D11_CULL_NONE,
            D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_INPUT_ELEMENT_DESC, D3D11_INPUT_PER_VERTEX_DATA,
            D3D11_TEXTURE_ADDRESS_WRAP, D3D11_VIEWPORT,
        },
        Dxgi::Common::{
            DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
        },
    };
    use windows_core::s;

    use super::*;

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct SmokeVertex {
        pos: [f32; 3],
        uv: [f32; 2],
        color: [f32; 4],
    }

    const SMOKE_HLSL: &str = r#"
struct VertexIn {
    float3 pos   : POSITION;
    float2 uv    : TEXCOORD0;
    float4 color : COLOR0;
};

struct VertexOut {
    float4 position : SV_Position;
    float2 uv       : TEXCOORD0;
    float4 color    : COLOR0;
};

Texture2D<float4> tex : register(t0);
SamplerState samp     : register(s0);

VertexOut smoke_vert(VertexIn input) {
    VertexOut o;
    o.position = float4(input.pos, 1.0);
    o.uv = input.uv;
    o.color = input.color;
    return o;
}

float4 smoke_frag(VertexOut input) : SV_Target {
    float4 t = tex.Sample(samp, input.uv);
    return float4(input.color.rgb * t.rgb, 1.0);
}
"#;

    /// 3D ABI smoke test: exercises COM vtable inspection, HLSL SM5.0 compilation,
    /// `ID3D11InputLayout`, reversed-Z `D3D11_COMPARISON_GREATER`, `DrawIndexed` (`R32_UINT`),
    /// 2D texture sampling, SSSE3 SIMD BGRA->RGBA readback, and PNG export.
    #[test]
    fn abi_3d_depth_indexed_textured_smoke_test() {
        let ctx = D3D11Context::new().expect("Direct3D 11 device available on Windows");
        assert_ne!(ctx.raw_device_vtable_addr(), 0);

        let vs_bc = ctx
            .compile_hlsl(SMOKE_HLSL, "smoke.hlsl", "smoke_vert", "vs_5_0")
            .expect("smoke VS compiles");
        let ps_bc = ctx
            .compile_hlsl(SMOKE_HLSL, "smoke.hlsl", "smoke_frag", "ps_5_0")
            .expect("smoke PS compiles");
        let vs = ctx.create_vertex_shader(&vs_bc).expect("create VS");
        let ps = ctx.create_pixel_shader(&ps_bc).expect("create PS");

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
                SemanticName: s!("TEXCOORD"),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 12,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
            D3D11_INPUT_ELEMENT_DESC {
                SemanticName: s!("COLOR"),
                SemanticIndex: 0,
                Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                InputSlot: 0,
                AlignedByteOffset: 20,
                InputSlotClass: D3D11_INPUT_PER_VERTEX_DATA,
                InstanceDataStepRate: 0,
            },
        ];
        let mut layout = None;
        unsafe {
            ctx.device
                .CreateInputLayout(&elements, &vs_bc, Some(&mut layout))
                .expect("create input layout");
        }
        let layout = layout.expect("layout non-null");

        let (w, h) = (256u32, 256u32);
        let color_target = ctx
            .create_color_target(w, h, COLOR_FORMAT)
            .expect("color target");
        let depth_target = ctx.create_depth_target(w, h, false).expect("depth target");
        let depth_state = ctx
            .create_depth_stencil_state(D3D11_COMPARISON_GREATER, true)
            .expect("depth state");
        let rast_state = ctx
            .create_rasterizer_state(D3D11_CULL_NONE, 0, 0.0)
            .expect("rasterizer state");
        let sampler = ctx
            .create_sampler_state(D3D11_FILTER_MIN_MAG_MIP_POINT, D3D11_TEXTURE_ADDRESS_WRAP)
            .expect("sampler");

        let mut checker = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4u32 {
            for x in 0..4u32 {
                let c = if (x + y) % 2 == 0 { 255u8 } else { 140u8 };
                checker.extend_from_slice(&[c, c, c, 255]);
            }
        }
        let tex = ctx
            .create_texture_2d_rgba8(4, 4, false, &checker)
            .expect("checker texture");

        // Near red triangle (z = 0.75) drawn FIRST, far blue quad (z = 0.25) drawn SECOND:
        // reversed-Z Greater must keep the red triangle in front!
        let verts = [
            SmokeVertex {
                pos: [0.0, 0.65, 0.75],
                uv: [0.5, 0.0],
                color: [0.95, 0.25, 0.15, 1.0],
            },
            SmokeVertex {
                pos: [-0.6, -0.5, 0.75],
                uv: [0.0, 1.0],
                color: [0.95, 0.25, 0.15, 1.0],
            },
            SmokeVertex {
                pos: [0.6, -0.5, 0.75],
                uv: [1.0, 1.0],
                color: [0.95, 0.25, 0.15, 1.0],
            },
            SmokeVertex {
                pos: [-0.75, -0.75, 0.25],
                uv: [0.0, 0.0],
                color: [0.15, 0.45, 0.95, 1.0],
            },
            SmokeVertex {
                pos: [0.75, -0.75, 0.25],
                uv: [2.0, 0.0],
                color: [0.15, 0.45, 0.95, 1.0],
            },
            SmokeVertex {
                pos: [0.75, 0.75, 0.25],
                uv: [2.0, 2.0],
                color: [0.15, 0.45, 0.95, 1.0],
            },
            SmokeVertex {
                pos: [-0.75, 0.75, 0.25],
                uv: [0.0, 2.0],
                color: [0.15, 0.45, 0.95, 1.0],
            },
        ];
        let indices: [u32; 9] = [0, 1, 2, 3, 4, 5, 3, 5, 6];
        let mesh = ctx
            .upload_indexed_mesh_u32(&verts, &indices)
            .expect("upload indexed mesh");

        unsafe {
            let dc = &ctx.context;
            let clear = [0.08f32, 0.10, 0.16, 1.0];
            dc.ClearRenderTargetView(&color_target.rtv, &clear);
            dc.ClearDepthStencilView(&depth_target.dsv, D3D11_CLEAR_DEPTH.0, 0.0, 0);
            dc.OMSetRenderTargets(Some(&[Some(color_target.rtv.clone())]), &depth_target.dsv);
            dc.OMSetDepthStencilState(&depth_state, 0);
            dc.OMSetBlendState(None, None, u32::MAX);
            dc.RSSetState(&rast_state);
            let vp = D3D11_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: w as f32,
                Height: h as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            dc.RSSetViewports(Some(&[vp]));
            dc.IASetInputLayout(&layout);
            dc.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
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
            dc.VSSetShader(&vs, None);
            dc.PSSetShader(&ps, None);
            dc.PSSetShaderResources(0, Some(&[Some(tex.srv.clone())]));
            dc.PSSetSamplers(0, Some(&[Some(sampler.clone())]));
            dc.DrawIndexed(mesh.index_count, 0, 0);
        }
        ctx.check_device_healthy().expect("GPU draw healthy");

        let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/smoke_3d.png");
        let (rw, rh, rgba) = ctx
            .save_bgra_texture_png(&color_target, &out_path)
            .expect("save smoke_3d.png");
        assert_eq!((rw, rh), (w, h));

        let center = ((128 * w + 128) * 4) as usize;
        assert!(
            rgba[center] > rgba[center + 2] + 40,
            "expected near red triangle at center, got RGB=({},{},{})",
            rgba[center],
            rgba[center + 1],
            rgba[center + 2]
        );
        let far_px = ((50 * w + 50) * 4) as usize;
        assert!(
            rgba[far_px + 2] > rgba[far_px] + 40,
            "expected far blue quad at (50,50), got RGB=({},{},{})",
            rgba[far_px],
            rgba[far_px + 1],
            rgba[far_px + 2]
        );
        let bg_px = ((4 * w + 4) * 4) as usize;
        assert!(
            rgba[bg_px] < 40 && rgba[bg_px + 1] < 40 && rgba[bg_px + 2] < 60,
            "expected dark clear bg at (4,4), got RGB=({},{},{})",
            rgba[bg_px],
            rgba[bg_px + 1],
            rgba[bg_px + 2]
        );
    }
}
