//! Core Direct3D 11 device, immediate context, DXGI 1.2 flip-model swapchain,
//! HLSL Shader Model 5.0 compiler (`D3DCompile`), typed GPU meshes, constant buffers,
//! 2D/R8Uint/mipmapped-2D-Array/Depth32Float textures, COM ABI inspection,
//! and x86_64 SSSE3/AVX2 SIMD BGRA->RGBA readback + PNG export.

#![allow(unsafe_op_in_unsafe_fn)]

use std::{
    ffi::c_void,
    hint::{cold_path, likely},
    mem::size_of,
    path::Path,
    ptr, slice,
};

use windows::Win32::{
    Foundation::{HMODULE, HWND},
    Graphics::{
        Direct3D::Fxc::{D3DCOMPILE_ENABLE_STRICTNESS, D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile},
        Direct3D::{
            D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL,
            D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1, D3D_SRV_DIMENSION_TEXTURE2D,
            D3D_SRV_DIMENSION_TEXTURE2DARRAY, ID3DBlob,
        },
        Direct3D11::{
            D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_DEPTH_STENCIL, D3D11_BIND_INDEX_BUFFER,
            D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_VERTEX_BUFFER,
            D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
            D3D11_BLEND_SRC_ALPHA, D3D11_BUFFER_DESC, D3D11_COLOR_WRITE_ENABLE_ALL,
            D3D11_COMPARISON_FUNC, D3D11_COMPARISON_NEVER, D3D11_CPU_ACCESS_READ,
            D3D11_CPU_ACCESS_WRITE, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_FLAG,
            D3D11_CULL_MODE, D3D11_DEPTH_STENCIL_DESC, D3D11_DEPTH_STENCIL_VIEW_DESC,
            D3D11_DEPTH_STENCIL_VIEW_DESC_0, D3D11_DEPTH_WRITE_MASK_ALL,
            D3D11_DEPTH_WRITE_MASK_ZERO, D3D11_DSV_DIMENSION_TEXTURE2D, D3D11_FILL_SOLID,
            D3D11_FILTER, D3D11_FLOAT32_MAX, D3D11_MAP_READ, D3D11_MAP_WRITE_DISCARD,
            D3D11_MAPPED_SUBRESOURCE, D3D11_RASTERIZER_DESC, D3D11_RENDER_TARGET_BLEND_DESC,
            D3D11_RESOURCE_MISC_GENERATE_MIPS, D3D11_SAMPLER_DESC, D3D11_SDK_VERSION,
            D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0,
            D3D11_SUBRESOURCE_DATA, D3D11_TEX2D_ARRAY_SRV, D3D11_TEX2D_DSV, D3D11_TEX2D_SRV,
            D3D11_TEXTURE_ADDRESS_MODE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
            D3D11_USAGE_DYNAMIC, D3D11_USAGE_IMMUTABLE, D3D11_USAGE_STAGING, D3D11CreateDevice,
            ID3D11BlendState, ID3D11Buffer, ID3D11DepthStencilState, ID3D11DepthStencilView,
            ID3D11Device, ID3D11DeviceContext, ID3D11PixelShader, ID3D11RasterizerState,
            ID3D11RenderTargetView, ID3D11SamplerState, ID3D11ShaderResourceView, ID3D11Texture2D,
            ID3D11VertexShader,
        },
        Dxgi::{
            Common::{
                DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM,
                DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_TYPELESS,
                DXGI_SAMPLE_DESC,
            },
            DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_SWAP_CHAIN_DESC1,
            DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice,
            IDXGIFactory2, IDXGISwapChain1,
        },
    },
};
use windows_core::{Interface, PCSTR};

/// Shared color format across swapchain, offscreen targets, and PNG readback.
pub const COLOR_FORMAT: DXGI_FORMAT = DXGI_FORMAT_B8G8R8A8_UNORM;

/// Direct3D 11 GPU device, immediate context, active driver mode, and adapter description.
pub struct D3D11Context {
    pub device: ID3D11Device,
    pub context: ID3D11DeviceContext,
    pub feature_level: D3D_FEATURE_LEVEL,
    pub adapter_name: String,
    pub is_warp: bool,
}

/// GPU-resident indexed triangle mesh (`u32` indices).
pub struct GpuMesh {
    pub vertex_buf: ID3D11Buffer,
    pub index_buf: ID3D11Buffer,
    pub index_count: u32,
    pub vertex_stride: u32,
}

/// Offscreen or swapchain color render target bundle.
pub struct ColorTarget {
    pub texture: ID3D11Texture2D,
    pub rtv: ID3D11RenderTargetView,
    pub width: u32,
    pub height: u32,
}

/// Depth buffer (`D32_FLOAT` DSV with optional `R32_FLOAT` SRV for shadow map sampling).
pub struct DepthTarget {
    pub texture: ID3D11Texture2D,
    pub dsv: ID3D11DepthStencilView,
    pub srv: Option<ID3D11ShaderResourceView>,
    pub width: u32,
    pub height: u32,
}

/// 2D texture or 2D texture array with bound SRV.
pub struct Texture2dResource {
    pub texture: ID3D11Texture2D,
    pub srv: ID3D11ShaderResourceView,
    pub width: u32,
    pub height: u32,
}

/// DXGI 1.2 flip-model swapchain bound to a native Win32 `HWND`.
pub struct SwapchainSurface {
    pub swapchain: IDXGISwapChain1,
    pub backbuffer: ColorTarget,
}

impl D3D11Context {
    /// Creates a Direct3D 11.1/11.0 hardware device and immediate context, automatically falling
    /// back to Microsoft WARP software rasterizer if no hardware adapter is accessible
    /// (for example, inside headless CI or restricted sessions).
    pub fn new() -> Result<Self, String> {
        let levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
        let force_warp = std::env::var("WIN32_VOXEL_WARP")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let (device, context, feature_level, is_warp) = if !force_warp {
            match try_create_device(D3D_DRIVER_TYPE_HARDWARE, flags, &levels) {
                Ok((d, c, fl)) => (d, c, fl, false),
                Err(hw_err) => {
                    cold_path();
                    tracing::warn!(
                        "D3D11 hardware device unavailable ({hw_err}); falling back to WARP"
                    );
                    let (d, c, fl) = try_create_device(D3D_DRIVER_TYPE_WARP, flags, &levels)?;
                    (d, c, fl, true)
                }
            }
        } else {
            let (d, c, fl) = try_create_device(D3D_DRIVER_TYPE_WARP, flags, &levels)?;
            (d, c, fl, true)
        };

        let adapter_name = query_adapter_name(&device, is_warp);
        Ok(Self {
            device,
            context,
            feature_level,
            adapter_name,
            is_warp,
        })
    }

    /// Returns the human-readable DXGI adapter name (and driver tag).
    pub fn device_name(&self) -> &str {
        &self.adapter_name
    }

    /// Returns the raw COM `IUnknown` / `ID3D11Device` vtable address for ABI diagnostics.
    #[inline]
    pub fn raw_device_vtable_addr(&self) -> usize {
        ptr::from_ref(Interface::vtable(&self.device)).addr()
    }

    /// Creates a DXGI 1.2 `DXGI_SWAP_EFFECT_FLIP_DISCARD` swapchain for `hwnd`.
    pub fn create_swapchain(
        &self,
        hwnd: HWND,
        width: u32,
        height: u32,
    ) -> Result<SwapchainSurface, String> {
        unsafe {
            let dxgi_dev: IDXGIDevice = self
                .device
                .cast()
                .map_err(|e| format!("QI IDXGIDevice failed: {e}"))?;
            let adapter = dxgi_dev
                .GetAdapter()
                .map_err(|e| format!("IDXGIDevice::GetAdapter failed: {e}"))?;
            let factory: IDXGIFactory2 = adapter
                .GetParent()
                .map_err(|e| format!("IDXGIAdapter::GetParent(IDXGIFactory2) failed: {e}"))?;

            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width.max(1),
                Height: height.max(1),
                Format: COLOR_FORMAT,
                Stereo: false.into(),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: windows::Win32::Graphics::Dxgi::DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                Flags: 0,
            };

            let swapchain = factory
                .CreateSwapChainForHwnd(&self.device, hwnd, &desc, None, None)
                .map_err(|e| format!("CreateSwapChainForHwnd failed: {e}"))?;
            let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);

            let backbuffer =
                self.wrap_swapchain_backbuffer(&swapchain, width.max(1), height.max(1))?;
            Ok(SwapchainSurface {
                swapchain,
                backbuffer,
            })
        }
    }

    /// Resizes an existing DXGI swapchain after releasing the previous backbuffer RTV.
    pub fn resize_swapchain(
        &self,
        surface: &mut SwapchainSurface,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        unsafe {
            self.context.OMSetRenderTargets(None, None);
            // Drop old backbuffer texture + RTV before ResizeBuffers.
            let dummy = self.create_color_target(1, 1, COLOR_FORMAT)?;
            surface.backbuffer = dummy;
            surface
                .swapchain
                .ResizeBuffers(
                    2,
                    w,
                    h,
                    COLOR_FORMAT,
                    windows::Win32::Graphics::Dxgi::DXGI_SWAP_CHAIN_FLAG(0),
                )
                .map_err(|e| format!("IDXGISwapChain1::ResizeBuffers({w}x{h}) failed: {e}"))?;
            surface.backbuffer = self.wrap_swapchain_backbuffer(&surface.swapchain, w, h)?;
        }
        Ok(())
    }

    unsafe fn wrap_swapchain_backbuffer(
        &self,
        swapchain: &IDXGISwapChain1,
        width: u32,
        height: u32,
    ) -> Result<ColorTarget, String> {
        let texture: ID3D11Texture2D = swapchain
            .GetBuffer(0)
            .map_err(|e| format!("IDXGISwapChain1::GetBuffer(0) failed: {e}"))?;
        let mut rtv = None;
        self.device
            .CreateRenderTargetView(&texture, None, Some(&mut rtv))
            .map_err(|e| format!("CreateRenderTargetView(swapchain) failed: {e}"))?;
        Ok(ColorTarget {
            texture,
            rtv: rtv.ok_or_else(|| "swapchain RTV was null".to_string())?,
            width,
            height,
        })
    }

    /// Compiles an HLSL Shader Model 5.0 entry point (`vs_5_0` or `ps_5_0`) via `d3dcompiler_47.dll`.
    pub fn compile_hlsl(
        &self,
        source: &str,
        source_name: &str,
        entry_point: &str,
        target: &str,
    ) -> Result<Vec<u8>, String> {
        let mut src_name_c = source_name.as_bytes().to_vec();
        src_name_c.push(0);
        let mut entry_c = entry_point.as_bytes().to_vec();
        entry_c.push(0);
        let mut target_c = target.as_bytes().to_vec();
        target_c.push(0);

        let flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
        unsafe {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            let res = D3DCompile(
                source.as_ptr().cast::<c_void>(),
                source.len(),
                PCSTR(src_name_c.as_ptr()),
                None,
                None,
                PCSTR(entry_c.as_ptr()),
                PCSTR(target_c.as_ptr()),
                flags,
                0,
                &mut code,
                Some(&mut errors),
            );
            if let Err(err) = res {
                cold_path();
                let msg = errors
                    .as_ref()
                    .map(|blob| {
                        let ptr = blob.GetBufferPointer().cast::<u8>();
                        let len = blob.GetBufferSize();
                        String::from_utf8_lossy(slice::from_raw_parts(ptr, len)).into_owned()
                    })
                    .unwrap_or_else(|| err.to_string());
                return Err(format!(
                    "HLSL compile failed ({source_name}::{entry_point} [{target}]): {msg}"
                ));
            }
            let blob = code.ok_or_else(|| "D3DCompile returned null bytecode blob".to_string())?;
            let ptr = blob.GetBufferPointer().cast::<u8>();
            let len = blob.GetBufferSize();
            Ok(slice::from_raw_parts(ptr, len).to_vec())
        }
    }

    /// Creates a compiled `ID3D11VertexShader` from DXBC bytecode.
    pub fn create_vertex_shader(&self, bytecode: &[u8]) -> Result<ID3D11VertexShader, String> {
        unsafe {
            let mut vs = None;
            self.device
                .CreateVertexShader(bytecode, None, Some(&mut vs))
                .map_err(|e| format!("CreateVertexShader failed: {e}"))?;
            vs.ok_or_else(|| "CreateVertexShader returned null".to_string())
        }
    }

    /// Creates a compiled `ID3D11PixelShader` from DXBC bytecode.
    pub fn create_pixel_shader(&self, bytecode: &[u8]) -> Result<ID3D11PixelShader, String> {
        unsafe {
            let mut ps = None;
            self.device
                .CreatePixelShader(bytecode, None, Some(&mut ps))
                .map_err(|e| format!("CreatePixelShader failed: {e}"))?;
            ps.ok_or_else(|| "CreatePixelShader returned null".to_string())
        }
    }

    /// Uploads an immutable vertex or index buffer from a typed slice.
    pub fn upload_buffer<T: Copy>(&self, data: &[T], bind_flag: u32) -> Option<ID3D11Buffer> {
        if data.is_empty() {
            return None;
        }
        let byte_width = std::mem::size_of_val(data) as u32;
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: byte_width,
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: bind_flag,
            CPUAccessFlags: 0,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: data.as_ptr().cast::<c_void>(),
            SysMemPitch: 0,
            SysMemSlicePitch: 0,
        };
        unsafe {
            let mut buf = None;
            self.device
                .CreateBuffer(&desc, Some(&init), Some(&mut buf))
                .ok()?;
            buf
        }
    }

    /// Uploads an immutable vertex buffer (`D3D11_BIND_VERTEX_BUFFER`).
    pub fn upload_vertex_buffer<V: Copy>(&self, verts: &[V]) -> Option<ID3D11Buffer> {
        self.upload_buffer(verts, D3D11_BIND_VERTEX_BUFFER.0 as u32)
    }

    /// Uploads an immutable `u32` index buffer (`D3D11_BIND_INDEX_BUFFER`).
    pub fn upload_index_buffer_u32(&self, indices: &[u32]) -> Option<ID3D11Buffer> {
        self.upload_buffer(indices, D3D11_BIND_INDEX_BUFFER.0 as u32)
    }

    /// Uploads a vertex slice and `u32` index slice into an indexed [`GpuMesh`].
    pub fn upload_indexed_mesh_u32<V: Copy>(
        &self,
        verts: &[V],
        indices: &[u32],
    ) -> Option<GpuMesh> {
        if verts.is_empty() || indices.is_empty() {
            return None;
        }
        let vertex_buf = self.upload_vertex_buffer(verts)?;
        let index_buf = self.upload_index_buffer_u32(indices)?;
        Some(GpuMesh {
            vertex_buf,
            index_buf,
            index_count: indices.len() as u32,
            vertex_stride: size_of::<V>() as u32,
        })
    }

    /// Creates a 16-byte-aligned dynamic `ID3D11Buffer` for HLSL `cbuffer` updates via `Map(WRITE_DISCARD)`.
    pub fn create_constant_buffer<T: Copy>(&self) -> Result<ID3D11Buffer, String> {
        let raw_size = size_of::<T>();
        let aligned = ((raw_size + 15) & !15).max(16) as u32;
        let desc = D3D11_BUFFER_DESC {
            ByteWidth: aligned,
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: 0,
            StructureByteStride: 0,
        };
        unsafe {
            let mut buf = None;
            self.device
                .CreateBuffer(&desc, None, Some(&mut buf))
                .map_err(|e| format!("CreateBuffer(cbuffer {aligned}B) failed: {e}"))?;
            buf.ok_or_else(|| "constant buffer was null".to_string())
        }
    }

    /// Writes `value` directly into a dynamic constant buffer via `Map(D3D11_MAP_WRITE_DISCARD)`
    /// + raw `ptr::copy_nonoverlapping`.
    #[inline]
    pub fn write_constant_buffer<T: Copy>(&self, buf: &ID3D11Buffer, value: &T) {
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            if likely(
                self.context
                    .Map(buf, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))
                    .is_ok(),
            ) {
                ptr::copy_nonoverlapping(
                    ptr::from_ref(value).cast::<u8>(),
                    mapped.pData.cast::<u8>(),
                    size_of::<T>(),
                );
                self.context.Unmap(buf, 0);
            }
        }
    }

    /// Creates an offscreen color render target texture + RTV.
    pub fn create_color_target(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<ColorTarget, String> {
        let w = width.max(1);
        let h = height.max(1);
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        unsafe {
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, None, Some(&mut tex))
                .map_err(|e| format!("CreateTexture2D(color {w}x{h}) failed: {e}"))?;
            let texture = tex.ok_or_else(|| "color target texture was null".to_string())?;
            let mut rtv = None;
            self.device
                .CreateRenderTargetView(&texture, None, Some(&mut rtv))
                .map_err(|e| format!("CreateRenderTargetView failed: {e}"))?;
            Ok(ColorTarget {
                texture,
                rtv: rtv.ok_or_else(|| "color target RTV was null".to_string())?,
                width: w,
                height: h,
            })
        }
    }

    /// Creates a `Depth32Float` depth target; when `shader_read == true`, creates a `R32_TYPELESS`
    /// texture with both `D32_FLOAT` DSV and `R32_FLOAT` SRV for directional shadow map sampling.
    pub fn create_depth_target(
        &self,
        width: u32,
        height: u32,
        shader_read: bool,
    ) -> Result<DepthTarget, String> {
        let w = width.max(1);
        let h = height.max(1);
        let tex_format = if shader_read {
            DXGI_FORMAT_R32_TYPELESS
        } else {
            DXGI_FORMAT_D32_FLOAT
        };
        let bind_flags = if shader_read {
            (D3D11_BIND_DEPTH_STENCIL.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32
        } else {
            D3D11_BIND_DEPTH_STENCIL.0 as u32
        };
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: tex_format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind_flags,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        unsafe {
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, None, Some(&mut tex))
                .map_err(|e| format!("CreateTexture2D(depth {w}x{h}) failed: {e}"))?;
            let texture = tex.ok_or_else(|| "depth texture was null".to_string())?;

            let dsv_desc = D3D11_DEPTH_STENCIL_VIEW_DESC {
                Format: DXGI_FORMAT_D32_FLOAT,
                ViewDimension: D3D11_DSV_DIMENSION_TEXTURE2D,
                Flags: 0,
                Anonymous: D3D11_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_DSV { MipSlice: 0 },
                },
            };
            let mut dsv = None;
            self.device
                .CreateDepthStencilView(&texture, Some(&dsv_desc), Some(&mut dsv))
                .map_err(|e| format!("CreateDepthStencilView failed: {e}"))?;
            let dsv = dsv.ok_or_else(|| "DSV was null".to_string())?;

            let srv = if shader_read {
                let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_FLOAT,
                    ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                        },
                    },
                };
                let mut s = None;
                self.device
                    .CreateShaderResourceView(&texture, Some(&srv_desc), Some(&mut s))
                    .map_err(|e| format!("CreateShaderResourceView(depth) failed: {e}"))?;
                Some(s.ok_or_else(|| "depth SRV was null".to_string())?)
            } else {
                None
            };

            Ok(DepthTarget {
                texture,
                dsv,
                srv,
                width: w,
                height: h,
            })
        }
    }

    /// Creates and uploads an immutable 2D RGBA8 texture + SRV.
    pub fn create_texture_2d_rgba8(
        &self,
        width: u32,
        height: u32,
        srgb: bool,
        rgba: &[u8],
    ) -> Result<Texture2dResource, String> {
        assert_eq!(rgba.len(), (width as usize) * (height as usize) * 4);
        let fmt = if srgb {
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        };
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width.max(1),
            Height: height.max(1),
            MipLevels: 1,
            ArraySize: 1,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: rgba.as_ptr().cast::<c_void>(),
            SysMemPitch: width * 4,
            SysMemSlicePitch: 0,
        };
        unsafe {
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(&init), Some(&mut tex))
                .map_err(|e| format!("CreateTexture2D(RGBA8 {width}x{height}) failed: {e}"))?;
            let texture = tex.ok_or_else(|| "RGBA8 texture was null".to_string())?;
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&texture, None, Some(&mut srv))
                .map_err(|e| format!("CreateShaderResourceView(RGBA8) failed: {e}"))?;
            Ok(Texture2dResource {
                texture,
                srv: srv.ok_or_else(|| "RGBA8 SRV was null".to_string())?,
                width,
                height,
            })
        }
    }

    /// Creates and uploads an immutable 2D single-channel `R8_UINT` texture + SRV (Veloren block kinds).
    pub fn create_texture_2d_r8uint(
        &self,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<Texture2dResource, String> {
        assert_eq!(data.len(), (width as usize) * (height as usize));
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width.max(1),
            Height: height.max(1),
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let init = D3D11_SUBRESOURCE_DATA {
            pSysMem: data.as_ptr().cast::<c_void>(),
            SysMemPitch: width,
            SysMemSlicePitch: 0,
        };
        unsafe {
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, Some(&init), Some(&mut tex))
                .map_err(|e| format!("CreateTexture2D(R8_UINT {width}x{height}) failed: {e}"))?;
            let texture = tex.ok_or_else(|| "R8_UINT texture was null".to_string())?;
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&texture, None, Some(&mut srv))
                .map_err(|e| format!("CreateShaderResourceView(R8_UINT) failed: {e}"))?;
            Ok(Texture2dResource {
                texture,
                srv: srv.ok_or_else(|| "R8_UINT SRV was null".to_string())?,
                width,
                height,
            })
        }
    }

    /// Creates and uploads a hardware-mipmapped `Texture2DArray` RGBA8 texture (Aetherwork block atlas).
    pub fn create_texture_2d_array_rgba8(
        &self,
        width: u32,
        height: u32,
        layers: u32,
        srgb: bool,
        pixels: &[u8],
    ) -> Result<Texture2dResource, String> {
        let layer_bytes = (width as usize) * (height as usize) * 4;
        assert_eq!(pixels.len(), layer_bytes * (layers as usize));
        let fmt = if srgb {
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        };

        let mip_levels = (width.max(height).max(1)).ilog2() + 1;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width.max(1),
            Height: height.max(1),
            MipLevels: mip_levels,
            ArraySize: layers.max(1),
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: D3D11_RESOURCE_MISC_GENERATE_MIPS.0 as u32,
        };
        unsafe {
            let mut tex = None;
            self.device
                .CreateTexture2D(&desc, None, Some(&mut tex))
                .map_err(|e| {
                    format!("CreateTexture2D(2DArray {width}x{height}x{layers}) failed: {e}")
                })?;
            let texture = tex.ok_or_else(|| "2D array texture was null".to_string())?;

            let row_pitch = width * 4;
            for slice_idx in 0..layers {
                let offset = (slice_idx as usize) * layer_bytes;
                let subresource = slice_idx * mip_levels; // mip 0 of slice_idx
                self.context.UpdateSubresource(
                    &texture,
                    subresource,
                    None,
                    pixels[offset..].as_ptr().cast::<c_void>(),
                    row_pitch,
                    layer_bytes as u32,
                );
            }

            let srv_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: fmt,
                ViewDimension: D3D_SRV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D11_TEX2D_ARRAY_SRV {
                        MostDetailedMip: 0,
                        MipLevels: u32::MAX,
                        FirstArraySlice: 0,
                        ArraySize: layers.max(1),
                    },
                },
            };
            let mut srv = None;
            self.device
                .CreateShaderResourceView(&texture, Some(&srv_desc), Some(&mut srv))
                .map_err(|e| format!("CreateShaderResourceView(2DArray) failed: {e}"))?;
            let srv = srv.ok_or_else(|| "2DArray SRV was null".to_string())?;

            // Generate hardware mipmap pyramid across all array slices.
            self.context.GenerateMips(&srv);

            Ok(Texture2dResource {
                texture,
                srv,
                width,
                height,
            })
        }
    }

    /// Creates a `ID3D11DepthStencilState` with the requested depth compare function and write mask.
    pub fn create_depth_stencil_state(
        &self,
        func: D3D11_COMPARISON_FUNC,
        write_enabled: bool,
    ) -> Result<ID3D11DepthStencilState, String> {
        let desc = D3D11_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: if write_enabled {
                D3D11_DEPTH_WRITE_MASK_ALL
            } else {
                D3D11_DEPTH_WRITE_MASK_ZERO
            },
            DepthFunc: func,
            StencilEnable: false.into(),
            StencilReadMask: 0xFF,
            StencilWriteMask: 0xFF,
            ..Default::default()
        };
        unsafe {
            let mut state = None;
            self.device
                .CreateDepthStencilState(&desc, Some(&mut state))
                .map_err(|e| format!("CreateDepthStencilState failed: {e}"))?;
            state.ok_or_else(|| "depth stencil state was null".to_string())
        }
    }

    /// Creates a `ID3D11RasterizerState` with CCW front-face winding (matching voxel meshers).
    pub fn create_rasterizer_state(
        &self,
        cull_mode: D3D11_CULL_MODE,
        depth_bias: i32,
        slope_scaled_depth_bias: f32,
    ) -> Result<ID3D11RasterizerState, String> {
        let desc = D3D11_RASTERIZER_DESC {
            FillMode: D3D11_FILL_SOLID,
            CullMode: cull_mode,
            FrontCounterClockwise: true.into(),
            DepthBias: depth_bias,
            DepthBiasClamp: 0.0,
            SlopeScaledDepthBias: slope_scaled_depth_bias,
            DepthClipEnable: true.into(),
            ScissorEnable: false.into(),
            MultisampleEnable: false.into(),
            AntialiasedLineEnable: false.into(),
        };
        unsafe {
            let mut state = None;
            self.device
                .CreateRasterizerState(&desc, Some(&mut state))
                .map_err(|e| format!("CreateRasterizerState failed: {e}"))?;
            state.ok_or_else(|| "rasterizer state was null".to_string())
        }
    }

    /// Creates an alpha-blending `ID3D11BlendState` (`SrcAlpha` / `InvSrcAlpha`).
    pub fn create_alpha_blend_state(&self) -> Result<ID3D11BlendState, String> {
        let mut desc = D3D11_BLEND_DESC::default();
        desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D11_BLEND_SRC_ALPHA,
            DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D11_BLEND_OP_ADD,
            SrcBlendAlpha: D3D11_BLEND_ONE,
            DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D11_BLEND_OP_ADD,
            RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
        };
        unsafe {
            let mut state = None;
            self.device
                .CreateBlendState(&desc, Some(&mut state))
                .map_err(|e| format!("CreateBlendState failed: {e}"))?;
            state.ok_or_else(|| "blend state was null".to_string())
        }
    }

    /// Creates a `ID3D11SamplerState` with configurable filter and address mode.
    pub fn create_sampler_state(
        &self,
        filter: D3D11_FILTER,
        address: D3D11_TEXTURE_ADDRESS_MODE,
    ) -> Result<ID3D11SamplerState, String> {
        let desc = D3D11_SAMPLER_DESC {
            Filter: filter,
            AddressU: address,
            AddressV: address,
            AddressW: address,
            MipLODBias: 0.0,
            MaxAnisotropy: 1,
            ComparisonFunc: D3D11_COMPARISON_NEVER,
            BorderColor: [1.0, 1.0, 1.0, 1.0],
            MinLOD: 0.0,
            MaxLOD: D3D11_FLOAT32_MAX,
        };
        unsafe {
            let mut state = None;
            self.device
                .CreateSamplerState(&desc, Some(&mut state))
                .map_err(|e| format!("CreateSamplerState failed: {e}"))?;
            state.ok_or_else(|| "sampler state was null".to_string())
        }
    }

    /// Flushes the GPU command stream and checks `GetDeviceRemovedReason` for device errors.
    pub fn check_device_healthy(&self) -> Result<(), String> {
        unsafe {
            self.context.Flush();
            self.device
                .GetDeviceRemovedReason()
                .map_err(|e| format!("ID3D11Device removed/faulted: {e}"))
        }
    }

    /// Reads back a `B8G8R8A8_UNORM` GPU texture via a `D3D11_USAGE_STAGING` copy and swizzles
    /// BGRA -> RGBA (using x86_64 SSSE3 SIMD `_mm_shuffle_epi8` when supported, with scalar fallback).
    pub fn readback_bgra_texture(
        &self,
        target: &ColorTarget,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (w, h) = (target.width, target.height);
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: COLOR_FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        unsafe {
            let mut staging = None;
            self.device
                .CreateTexture2D(&desc, None, Some(&mut staging))
                .map_err(|e| format!("CreateTexture2D(staging {w}x{h}) failed: {e}"))?;
            let staging = staging.ok_or_else(|| "staging texture was null".to_string())?;

            self.context.CopyResource(&staging, &target.texture);
            self.check_device_healthy()?;

            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
                .map_err(|e| format!("Map(staging) failed: {e}"))?;

            let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
            let src_base = mapped.pData.cast::<u8>();
            let row_pitch = mapped.RowPitch as usize;
            let dst_stride = (w as usize) * 4;

            for y in 0..h as usize {
                let src_row = slice::from_raw_parts(src_base.add(y * row_pitch), dst_stride);
                let dst_row = &mut rgba[y * dst_stride..(y + 1) * dst_stride];
                swizzle_bgra_to_rgba_opaque(src_row, dst_row);
            }

            self.context.Unmap(&staging, 0);
            Ok((w, h, rgba))
        }
    }

    /// Reads back a `B8G8R8A8_UNORM` render target and writes it as a PNG file to `path`.
    pub fn save_bgra_texture_png(
        &self,
        target: &ColorTarget,
        path: &Path,
    ) -> Result<(u32, u32, Vec<u8>), String> {
        let (w, h, rgba) = self.readback_bgra_texture(target)?;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        image::save_buffer(path, &rgba, w, h, image::ColorType::Rgba8)
            .map_err(|e| format!("failed to write PNG {}: {e}", path.display()))?;
        Ok((w, h, rgba))
    }

    /// Presents a [`SwapchainSurface`] (`sync_interval = 1` for VSync).
    #[inline]
    pub fn present(&self, surface: &SwapchainSurface, sync_interval: u32) -> Result<(), String> {
        unsafe {
            surface
                .swapchain
                .Present(sync_interval, DXGI_PRESENT(0))
                .ok()
                .map_err(|e| format!("IDXGISwapChain1::Present failed: {e}"))
        }
    }
}

/// Fast BGRA8 -> RGBA8 (alpha forced to 255) row swizzle with x86_64 SSSE3 SIMD acceleration.
#[inline]
pub fn swizzle_bgra_to_rgba_opaque(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            // SAFETY: SSSE3 availability verified at runtime; bounds checked per 16-byte chunk.
            unsafe {
                swizzle_bgra_to_rgba_ssse3(src, dst);
            }
            return;
        }
    }
    swizzle_bgra_to_rgba_scalar(src, dst);
}

#[inline]
fn swizzle_bgra_to_rgba_scalar(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = 255;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn swizzle_bgra_to_rgba_ssse3(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let shuf = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    let alpha_mask = _mm_set1_epi32(0xFF00_0000_u32 as i32);

    let len = src.len();
    let mut i = 0usize;
    while i + 16 <= len {
        let v = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
        let swapped = _mm_or_si128(_mm_shuffle_epi8(v, shuf), alpha_mask);
        _mm_storeu_si128(dst.as_mut_ptr().add(i).cast::<__m128i>(), swapped);
        i += 16;
    }
    if i < len {
        swizzle_bgra_to_rgba_scalar(&src[i..], &mut dst[i..]);
    }
}

fn try_create_device(
    driver_type: windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE,
    flags: D3D11_CREATE_DEVICE_FLAG,
    levels: &[D3D_FEATURE_LEVEL],
) -> Result<(ID3D11Device, ID3D11DeviceContext, D3D_FEATURE_LEVEL), String> {
    unsafe {
        let mut device = None;
        let mut context = None;
        let mut fl = D3D_FEATURE_LEVEL(0);
        D3D11CreateDevice(
            None,
            driver_type,
            HMODULE(ptr::null_mut()),
            flags,
            Some(levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            Some(&mut fl),
            Some(&mut context),
        )
        .map_err(|e| format!("D3D11CreateDevice({driver_type:?}) failed: {e}"))?;
        let device = device.ok_or_else(|| "D3D11CreateDevice returned null device".to_string())?;
        let context =
            context.ok_or_else(|| "D3D11CreateDevice returned null context".to_string())?;
        Ok((device, context, fl))
    }
}

fn query_adapter_name(device: &ID3D11Device, is_warp: bool) -> String {
    unsafe {
        if let Ok(dxgi_dev) = device.cast::<IDXGIDevice>()
            && let Ok(adapter) = dxgi_dev.GetAdapter()
            && let Ok(desc) = adapter.GetDesc()
        {
            let end = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..end]);
            if is_warp {
                return format!("{name} [WARP]");
            }
            return name;
        }
    }
    if is_warp {
        "Microsoft Basic Render Driver [WARP]".to_string()
    } else {
        "Direct3D 11 Hardware Adapter".to_string()
    }
}

/// Helper for computing struct byte sizes as `u32` for D3D11 APIs.
#[inline]
pub const fn stride_of<T>() -> u32 {
    size_of::<T>() as u32
}
