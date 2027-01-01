// Veloren HLSL Shader Model 5.0 suite ported from Veloren's GLSL & Metal suite:
// terrain-vert/frag, fluid-vert/frag, skybox-vert/frag, directed sun shadows,
// and include/{srgb,sky,light}. Derived from Veloren (GPL-3.0-or-later).

#pragma pack_matrix(column_major)

static const float3 SKY_DAWN_TOP  = float3(0.10, 0.10, 0.12);
static const float3 SKY_DAWN_MID  = float3(1.20, 0.34, 0.22);
static const float3 SKY_DAWN_BOT  = float3(0.04, 0.10, 0.23);
static const float3 DAWN_LIGHT    = float3(5.00, 2.00, 1.15);
static const float3 SUN_HALO_DAWN = float3(3.00, 0.55, 0.12);

static const float3 SKY_DAY_TOP   = float3(0.10, 0.48, 0.92);
static const float3 SKY_DAY_MID   = float3(0.24, 0.44, 0.78);
static const float3 SKY_DAY_BOT   = float3(0.14, 0.24, 0.36);
static const float3 DAY_LIGHT     = float3(3.80, 3.10, 2.15);
static const float3 SUN_HALO_DAY  = float3(0.18, 0.16, 0.04);

static const float3 SKY_DUSK_TOP  = float3(0.75, 0.14, 0.24);
static const float3 SKY_DUSK_MID  = float3(2.20, 0.36, 0.14);
static const float3 SKY_DUSK_BOT  = float3(0.04, 0.10, 0.23);
static const float3 DUSK_LIGHT    = float3(7.20, 1.65, 0.25);
static const float3 SUN_HALO_DUSK = float3(3.00, 0.50, 0.06);

static const float3 SKY_NIGHT_TOP = float3(0.002, 0.004, 0.012);
static const float3 SKY_NIGHT_MID = float3(0.005, 0.012, 0.032);
static const float3 SKY_NIGHT_BOT = float3(0.004, 0.008, 0.014);
static const float3 NIGHT_LIGHT   = float3(0.85, 0.95, 1.45);

static const float3 MU_SCATTER    = float3(0.05, 0.10, 0.23);
static const float3 MU_WATER      = float3(0.60, 0.04, 0.01);
static const float3 GLOW_COLOR    = float3(0.95, 0.88, 0.48);

static const uint BLOCK_SNOW      = 5u;
static const uint BLOCK_ICE       = 10u;
static const uint BLOCK_ART_SNOW  = 19u;

cbuffer VelorenGlobals : register(b0) {
    float4x4 g_view_mat;
    float4x4 g_proj_mat;
    float4x4 g_all_mat;
    float4x4 g_inv_view_proj;
    float4x4 g_shadow_view_proj;
    float4   g_cam_pos;        // camera position relative to focus_off (xyz)
    float4   g_focus_off;      // integer focus world offset (xyz)
    float4   g_sun_dir;        // light ray direction (sun -> ground; z < 0 is daytime)
    float4   g_moon_dir;       // light ray direction (moon -> ground)
    float4   g_time_params;    // x=time_of_day_sec, y=tick_sec, z=view_dist, w=sea_level
    float4   g_render_params;  // x=exposure, y=gamma, z=ambiance, w=underwater (0/1)
};

cbuffer VelorenChunkLocals : register(b1) {
    float4 l_chunk_origin;     // xyz = chunk world origin (chunk_x * 32, chunk_y * 32, 0)
    float4 l_shadow_params;    // x = shadow_bias, y = fog_start_frac, z = shadow_strength
};

Texture2D<float4> t_col_light : register(t0);
Texture2D<uint>   t_kind      : register(t1);
Texture2D<float>  t_shadow    : register(t2);
SamplerState      s_shadow    : register(s0);
SamplerState      s_noise     : register(s1);

// -----------------------------------------------------------------------------
// Color-space & deterministic voxel noise helpers
// -----------------------------------------------------------------------------

float3 srgb_to_linear(float3 srgb) {
    float3 higher = pow(max((srgb + float3(0.055, 0.055, 0.055)) / 1.055, float3(0.0, 0.0, 0.0)), float3(2.4, 2.4, 2.4));
    float3 lower  = srgb / 12.92;
    return (srgb < float3(0.04045, 0.04045, 0.04045)) ? lower : higher;
}

float3 linear_to_srgb(float3 col) {
    col = max(col, float3(0.0, 0.0, 0.0));
    float3 higher = 1.055 * pow(col, float3(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - 0.055;
    float3 lower  = col * 12.92;
    return saturate((col <= float3(0.0031308, 0.0031308, 0.0031308)) ? lower : higher);
}

float3 veloren_tonemap_to_srgb(float3 hdr, float exposure, float gamma) {
    float3 mapped = float3(1.0, 1.0, 1.0) - exp(-max(hdr, float3(0.0, 0.0, 0.0)) * exposure);
    mapped = pow(max(mapped, float3(0.0, 0.0, 0.0)), float3(gamma, gamma, gamma));
    return linear_to_srgb(mapped);
}

float hash4(float4 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.wzxy + 33.33);
    return frac((p.x + p.y) * (p.z + p.w));
}

float hash21(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float value_noise_2d(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float fbm_clouds(float2 p) {
    float v = 0.0;
    float a = 0.5;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        v += a * value_noise_2d(p);
        p = p * 2.03 + float2(17.1, 31.7);
        a *= 0.5;
    }
    return v;
}

// -----------------------------------------------------------------------------
// Veloren atmospheric sky & directional sun/moon lighting
// -----------------------------------------------------------------------------

float get_sun_brightness(float3 sun_dir) {
    return max(-sun_dir.z + 0.35, 0.0);
}

float get_moon_brightness(float3 sun_dir) {
    return max(sun_dir.z + 0.5, 0.0) * 0.12;
}

float3 get_sun_color(float3 sun_dir) {
    float3 twilight = (sun_dir.x > 0.0) ? DUSK_LIGHT : DAWN_LIGHT;
    return lerp(
        lerp(twilight, NIGHT_LIGHT, saturate(sun_dir.z)),
        DAY_LIGHT,
        saturate(-sun_dir.z)
    );
}

float3 get_moon_color() {
    return float3(0.48, 0.58, 1.45);
}

float3 eval_veloren_sky(
    float3 dir,
    float3 sun_dir,
    float3 moon_dir,
    float tick_sec,
    bool with_features,
    bool with_clouds
) {
    dir = normalize(dir);
    float3 sky_twi_top = (sun_dir.x > 0.0) ? SKY_DUSK_TOP : SKY_DAWN_TOP;
    float3 sky_twi_mid = (sun_dir.x > 0.0) ? SKY_DUSK_MID : SKY_DAWN_MID;
    float3 sky_twi_bot = (sun_dir.x > 0.0) ? SKY_DUSK_BOT : SKY_DAWN_BOT;

    float night_t = pow(saturate(sun_dir.z), 0.25);
    float day_t   = saturate(-sun_dir.z);

    float3 sky_top = lerp(lerp(sky_twi_top, SKY_NIGHT_TOP, night_t), SKY_DAY_TOP, day_t);
    float3 sky_mid = lerp(lerp(sky_twi_mid, SKY_NIGHT_MID, pow(saturate(sun_dir.z), 0.15)), SKY_DAY_MID, day_t);
    float3 sky_bot = lerp(lerp(sky_twi_bot, SKY_NIGHT_BOT, night_t), SKY_DAY_BOT, day_t);

    float3 sky_col = lerp(
        lerp(sky_mid, sky_bot, saturate(-dir.z * 1.4)),
        sky_top,
        pow(saturate(dir.z), 0.65)
    );

    float sun_align = saturate(dot(dir, -sun_dir));
    float3 halo_col = lerp(
        (sun_dir.x > 0.0) ? SUN_HALO_DUSK : SUN_HALO_DAWN,
        SUN_HALO_DAY,
        pow(day_t, 0.5)
    );
    float3 sun_halo = halo_col * 1.6 * pow(sun_align, 16.0) * saturate(-sun_dir.z + 0.35);

    float3 celestial = sun_halo;
    if (with_features) {
        float sun_disc = smoothstep(0.9992, 0.99965, sun_align) * saturate(-sun_dir.z + 0.2);
        celestial += float3(12.0, 8.2, 4.0) * sun_disc;

        float moon_align = saturate(dot(dir, -moon_dir));
        float moon_disc = smoothstep(0.9991, 0.9995, moon_align) * saturate(sun_dir.z + 0.35);
        float moon_halo = pow(moon_align, 28.0) * 0.25 * saturate(sun_dir.z + 0.25);
        celestial += float3(0.75, 0.90, 1.35) * (moon_disc * 3.5 + moon_halo);

        if (sun_dir.z > -0.1 && dir.z > 0.02) {
            float3 cell = floor(dir * 120.0);
            float h = hash4(float4(cell, 1.0));
            if (h > 0.994 && moon_disc < 0.05) {
                float star_bright = smoothstep(0.994, 0.9995, h) * saturate((sun_dir.z + 0.1) * 2.5) * saturate(dir.z * 3.0);
                celestial += float3(0.9, 0.95, 1.0) * star_bright * 1.8;
            }
        }
    }

    float3 color = sky_col + celestial;

    if (with_clouds && dir.z > 0.03) {
        float2 cloud_uv = (dir.xy / (dir.z + 0.12)) * 1.35 + float2(tick_sec * 0.008, tick_sec * 0.004);
        float density = fbm_clouds(cloud_uv);
        float cloud_mask = smoothstep(0.50, 0.78, density) * smoothstep(0.03, 0.22, dir.z);
        float3 cloud_lit = lerp(
            lerp(float3(0.95, 0.45, 0.32), float3(0.04, 0.06, 0.12), night_t),
            float3(1.15, 1.18, 1.24),
            day_t
        );
        float3 cloud_shade = sky_mid * 0.75;
        float shade_t = saturate(0.45 + 0.55 * sun_align);
        float3 cloud_col = lerp(cloud_shade, cloud_lit, shade_t);
        color = lerp(color, cloud_col, cloud_mask * 0.72);
    }

    return color;
}

// -----------------------------------------------------------------------------
// Per-chunk atlas unpacking (exact port of srgb.glsl::greedy_extract_col_light_attr)
// -----------------------------------------------------------------------------

float3 unpack_veloren_atlas(
    float2 uv_pos,
    out float out_light,
    out float out_glow,
    out float out_ao,
    out uint out_kind
) {
    uint w = 1u;
    uint h = 1u;
    t_col_light.GetDimensions(w, h);
    int2 max_c = int2(int(max(w, 1u)) - 1, int(max(h, 1u)) - 1);

    int2 base_i = int2(floor(max(uv_pos - float2(1e-4, 1e-4), float2(0.0, 0.0))));
    int2 p00 = clamp(base_i + int2(0, 0), int2(0, 0), max_c);
    int2 p10 = clamp(base_i + int2(1, 0), int2(0, 0), max_c);
    int2 p01 = clamp(base_i + int2(0, 1), int2(0, 0), max_c);
    int2 p11 = clamp(base_i + int2(1, 1), int2(0, 0), max_c);

    uint4 tex_00 = uint4(round(t_col_light.Load(int3(p00, 0)) * 255.0));
    uint4 tex_10 = uint4(round(t_col_light.Load(int3(p10, 0)) * 255.0));
    uint4 tex_01 = uint4(round(t_col_light.Load(int3(p01, 0)) * 255.0));
    uint4 tex_11 = uint4(round(t_col_light.Load(int3(p11, 0)) * 255.0));

    float3 light_00 = float3(float(tex_00.r >> 3u), float(tex_00.g >> 3u), float(tex_00.a & 1u));
    float3 light_10 = float3(float(tex_10.r >> 3u), float(tex_10.g >> 3u), float(tex_10.a & 1u));
    float3 light_01 = float3(float(tex_01.r >> 3u), float(tex_01.g >> 3u), float(tex_01.a & 1u));
    float3 light_11 = float3(float(tex_11.r >> 3u), float(tex_11.g >> 3u), float(tex_11.a & 1u));

    float2 f = frac(uv_pos);
    float3 l0 = lerp(light_00, light_01, f.y);
    float3 l1 = lerp(light_10, light_11, f.y);
    float3 light = lerp(l0, l1, f.x);

    float3 srgb_col = float3(
        float(((tex_00.r & 0x7u) << 1u) | (tex_00.b & 0xF0u)),
        float(tex_00.a & 0xFEu),
        float(((tex_00.g & 0x7u) << 1u) | ((tex_00.b & 0x0Fu) << 4u))
    ) / 255.0;

    out_light = light.x / 31.0;
    out_glow  = light.y / 31.0;
    out_ao    = light.z;
    out_kind  = t_kind.Load(int3(p00, 0)).r;
    return srgb_to_linear(srgb_col);
}

// -----------------------------------------------------------------------------
// Directed shadow map sampling (D3D11 [0,1] depth, Y-flipped top-left UV)
// -----------------------------------------------------------------------------

float sample_veloren_shadow(
    float3 rel_pos,
    float3 normal,
    float3 sun_dir
) {
    if (sun_dir.z >= -0.04) {
        return 1.0;
    }
    float3 offset_pos = rel_pos + normal * 0.14 - sun_dir * 0.08;
    float4 sc = mul(g_shadow_view_proj, float4(offset_pos, 1.0));
    float3 ndc = sc.xyz / max(sc.w, 1e-5);
    float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    if (uv.x <= 0.01 || uv.x >= 0.99 || uv.y <= 0.01 || uv.y >= 0.99 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    uint sw = 2048u;
    uint sh = 2048u;
    t_shadow.GetDimensions(sw, sh);
    float2 texel = float2(1.0 / float(max(sw, 1u)), 1.0 / float(max(sh, 1u)));
    float bias = 0.0012;
    float lit = 0.0;
    [unroll]
    for (int oy = -1; oy <= 1; ++oy) {
        [unroll]
        for (int ox = -1; ox <= 1; ++ox) {
            float d = t_shadow.SampleLevel(s_shadow, uv + float2(float(ox), float(oy)) * texel, 0.0).r;
            lit += (ndc.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    float shadow = lit / 9.0;

    float edge = max(abs(ndc.x), abs(ndc.y));
    float fade = smoothstep(0.82, 0.98, edge);
    return lerp(shadow, 1.0, fade);
}

// -----------------------------------------------------------------------------
// 1. Directed Shadow Pass (opaque terrain vertices -> D32_FLOAT)
// -----------------------------------------------------------------------------

struct TerrainVertexIn {
    uint pos_norm  : POSNORM;
    uint atlas_pos : ATLAS;
};

struct ShadowOut {
    float4 position : SV_Position;
};

ShadowOut veloren_shadow_vert(TerrainVertexIn input) {
    const float EXTRA_NEG_Z = 32768.0;
    float3 chunk_pos = float3(
        float(input.pos_norm & 0x3Fu),
        float((input.pos_norm >> 6u) & 0x3Fu),
        float((input.pos_norm >> 12u) & 0xFFFFu) - EXTRA_NEG_Z
    );
    float3 rel_pos = (l_chunk_origin.xyz + chunk_pos) - g_focus_off.xyz;
    ShadowOut o;
    o.position = mul(g_shadow_view_proj, float4(rel_pos, 1.0));
    return o;
}

// -----------------------------------------------------------------------------
// 2. Opaque Terrain Pass (8-byte TerrainVertex + per-chunk col_lights & kinds)
// -----------------------------------------------------------------------------

struct TerrainOut {
    float4 position                : SV_Position;
    float3 f_pos                   : TEXCOORD0;
    float3 f_chunk_pos             : TEXCOORD1;
    centroid float2 f_uv_pos       : TEXCOORD2;
    nointerpolation uint f_pos_norm : TEXCOORD3;
};

TerrainOut veloren_terrain_vert(TerrainVertexIn input) {
    const float EXTRA_NEG_Z = 32768.0;
    float3 chunk_pos = float3(
        float(input.pos_norm & 0x3Fu),
        float((input.pos_norm >> 6u) & 0x3Fu),
        float((input.pos_norm >> 12u) & 0xFFFFu) - EXTRA_NEG_Z
    );
    float3 rel_pos = (l_chunk_origin.xyz + chunk_pos) - g_focus_off.xyz;

    TerrainOut o;
    o.position    = mul(g_all_mat, float4(rel_pos, 1.0));
    o.f_pos       = rel_pos;
    o.f_chunk_pos = chunk_pos;
    o.f_uv_pos    = float2(float(input.atlas_pos & 0xFFFFu), float((input.atlas_pos >> 16u) & 0xFFFFu));
    o.f_pos_norm  = input.pos_norm;
    return o;
}

float4 veloren_terrain_frag(TerrainOut input) : SV_Target {
    static const float3 NORMALS[8] = {
        float3(-1, 0, 0), float3( 1, 0, 0),
        float3( 0,-1, 0), float3( 0, 1, 0),
        float3( 0, 0,-1), float3( 0, 0, 1),
        float3( 0, 0, 1), float3( 0, 0, 1)
    };

    float f_light = 1.0;
    float f_glow  = 0.0;
    float f_ao    = 1.0;
    uint  f_kind  = 0u;
    float3 f_col  = unpack_veloren_atlas(input.f_uv_pos, f_light, f_glow, f_ao, f_kind);

    float3 f_norm = NORMALS[(input.f_pos_norm >> 29u) & 0x7u];
    bool faces_fluid = ((input.f_pos_norm >> 28u) & 0x1u) != 0u;

    float3 cam_to_frag = input.f_pos - g_cam_pos.xyz;
    float  cam_dist    = length(cam_to_frag);
    float3 ray_dir     = cam_to_frag / max(cam_dist, 1e-4);
    float3 view_dir    = -ray_dir;

    float3 sun_dir  = normalize(g_sun_dir.xyz);
    float3 moon_dir = normalize(g_moon_dir.xyz);

    float grain = hash4(float4(floor(input.f_chunk_pos * 3.0 - f_norm * 0.5), 0.0));
    const float A = 0.055;
    const float W_INV = 1.0 / (1.0 + A);
    const float W_2 = W_INV * W_INV;
    float3 noise_delta = sqrt(max(f_col, float3(0.0, 0.0, 0.0))) * W_INV + grain * 0.016;
    float3 albedo = noise_delta * noise_delta * W_2;

    float spec_boost = 0.0;
    if (f_kind == BLOCK_ICE && f_norm.z > 0.5) {
        spec_boost = 0.35;
    } else if ((f_kind == BLOCK_SNOW || f_kind == BLOCK_ART_SNOW) && f_norm.z > 0.5) {
        spec_boost = 0.10;
    }

    float shadow = sample_veloren_shadow(input.f_pos, f_norm, sun_dir);

    float sun_bright  = get_sun_brightness(sun_dir);
    float moon_bright = get_moon_brightness(sun_dir) * g_render_params.z;
    float3 sun_col    = get_sun_color(sun_dir) * sun_bright;
    float3 moon_col   = get_moon_color() * moon_bright;

    float ndotl_sun   = max(dot(f_norm, -sun_dir), 0.0);
    float ndotl_moon  = max(dot(f_norm, -moon_dir), 0.0);
    float hemi        = pow(max(f_norm.z * 0.5 + 0.5, 0.0), 0.85) * 0.68 + 0.32;

    float3 half_vec = normalize(-sun_dir + view_dir);
    float spec = pow(max(dot(f_norm, half_vec), 0.0), 28.0) * (0.04 + spec_boost) * shadow * sun_bright;

    float sky_light_curve = faces_fluid ? max(f_light, 0.45) : lerp(0.14, 1.0, f_light * sqrt(max(f_light, 0.0)));

    float3 sky_ambient = lerp(
        eval_veloren_sky(float3(0.0, 0.0, 0.15), sun_dir, moon_dir, g_time_params.y, false, false),
        eval_veloren_sky(float3(0.0, 0.0, 0.90), sun_dir, moon_dir, g_time_params.y, false, false),
        saturate(f_norm.z * 0.5 + 0.5)
    );

    float3 bounce_fill = float3(0.20, 0.27, 0.34) * max(sun_bright, 0.22);
    float3 ambient_light = (sky_ambient * 0.85 + sun_col * MU_SCATTER * 0.48 + bounce_fill + moon_col * float3(0.22, 0.34, 0.48)) * hemi;
    float3 direct_light  = (sun_col * ndotl_sun * shadow * 0.95) + (moon_col * ndotl_moon * 0.45) + float3(spec, spec, spec);

    float3 water_atten = float3(1.0, 1.0, 1.0);
    if (faces_fluid) {
        float depth_below = max(g_time_params.w - (input.f_pos.z + g_focus_off.z), 0.5);
        water_atten = exp(-MU_WATER * min(depth_below * 0.35, 6.0));
        float c0 = value_noise_2d((input.f_pos.xy + g_focus_off.xy) * 0.45 + float2(g_time_params.y * 0.4, -g_time_params.y * 0.25));
        float c1 = value_noise_2d((input.f_pos.xy + g_focus_off.xy) * 0.72 - float2(g_time_params.y * 0.3, g_time_params.y * 0.35));
        float caustic = pow(saturate(c0 * c1 * 2.2), 2.5) * ndotl_sun * shadow * sun_bright;
        direct_light += float3(0.18, 0.34, 0.38) * caustic;
    }

    float3 lit = (ambient_light + direct_light) * sky_light_curve * water_atten;
    float3 glow = GLOW_COLOR * (pow(max(f_glow, 0.0), 3.0) * 5.0 + pow(max(f_glow, 0.0), 2.0) * 2.0);
    lit += glow;

    float ao_factor = lerp(0.68, 1.0, f_ao);
    float3 hdr = albedo * lit * ao_factor;

    float view_dist = max(g_time_params.z, 64.0);
    float fog_start = view_dist * l_shadow_params.y;
    float fog_lin = smoothstep(fog_start, view_dist * 1.12, cam_dist);
    float fog_t = fog_lin * fog_lin;
    if (g_render_params.w > 0.5) {
        fog_t = max(fog_t, saturate(1.0 - exp(-cam_dist * 0.045)));
    }
    if (fog_t > 0.001) {
        float3 fog_col = (g_render_params.w > 0.5)
            ? float3(0.03, 0.14, 0.24) * max(sun_bright, 0.15)
            : eval_veloren_sky(float3(ray_dir.xy, max(ray_dir.z, 0.02)), sun_dir, moon_dir, g_time_params.y, false, false);
        hdr = lerp(hdr, fog_col, fog_t);
    }

    float3 srgb = veloren_tonemap_to_srgb(hdr, g_render_params.x, g_render_params.y);
    return float4(srgb, 1.0);
}

// -----------------------------------------------------------------------------
// 3. Fluid Pass (8-byte FluidVertex, animated noise ripples, Fresnel reflection)
// -----------------------------------------------------------------------------

struct FluidVertexIn {
    uint pos_norm : POSNORM;
    uint vel      : ATLAS;
};

struct FluidOut {
    float4 position                 : SV_Position;
    float3 f_pos                    : TEXCOORD0;
    float2 f_vel                    : TEXCOORD1;
    nointerpolation uint f_pos_norm : TEXCOORD2;
};

FluidOut veloren_fluid_vert(FluidVertexIn input) {
    const float EXTRA_NEG_Z = 65536.0;
    float3 chunk_pos = float3(
        float(input.pos_norm & 0x3Fu),
        float((input.pos_norm >> 6u) & 0x3Fu),
        float((input.pos_norm >> 12u) & 0x1FFFFu) - EXTRA_NEG_Z
    );
    float3 rel_pos = (l_chunk_origin.xyz + chunk_pos) - g_focus_off.xyz;

    FluidOut o;
    o.position   = mul(g_all_mat, float4(rel_pos, 1.0));
    o.f_pos      = rel_pos;
    o.f_vel      = float2(
        (float(input.vel & 0xFFFFu) - 32768.0) / 1000.0,
        (float((input.vel >> 16u) & 0xFFFFu) - 32768.0) / 1000.0
    );
    o.f_pos_norm = input.pos_norm;
    return o;
}

float4 veloren_fluid_frag(FluidOut input) : SV_Target {
    static const float3 NORMALS[8] = {
        float3(-1, 0, 0), float3( 1, 0, 0),
        float3( 0,-1, 0), float3( 0, 1, 0),
        float3( 0, 0,-1), float3( 0, 0, 1),
        float3( 0, 0, 1), float3( 0, 0, 1)
    };
    float3 base_norm = NORMALS[(input.f_pos_norm >> 29u) & 0x7u];

    float3 cam_to_frag = input.f_pos - g_cam_pos.xyz;
    float  cam_dist    = length(cam_to_frag);
    float3 ray_dir     = cam_to_frag / max(cam_dist, 1e-4);
    float3 view_dir    = -ray_dir;

    float3 sun_dir  = normalize(g_sun_dir.xyz);
    float3 moon_dir = normalize(g_moon_dir.xyz);
    float  t        = g_time_params.y;

    float2 wxy = input.f_pos.xy + g_focus_off.xy;
    float2 flow = input.f_vel * 0.4 + float2(0.18, 0.11);
    float2 uv0 = wxy * 0.045 + flow * t * 0.35;
    float2 uv1 = wxy * 0.095 - flow.yx * t * 0.25;
    // t_col_light (t0) is bound to noise_tex in the fluid pass!
    float n0 = t_col_light.Sample(s_noise, uv0).r;
    float n1 = t_col_light.Sample(s_noise, uv1).r;
    float nx = t_col_light.Sample(s_noise, uv0 + float2(0.03, 0.0)).r - n0;
    float ny = t_col_light.Sample(s_noise, uv0 + float2(0.0, 0.03)).r - n0;
    float water_shade = 0.5 + (n0 * 0.6 + n1 * 0.4 - 0.5) * 0.85;

    float3 f_norm = base_norm;
    if (abs(base_norm.z) > 0.5) {
        f_norm = normalize(base_norm + float3(nx, ny, 0.0) * 0.85);
    }
    float3 cam_norm = faceforward(f_norm, ray_dir, f_norm);

    float shadow = sample_veloren_shadow(input.f_pos, base_norm, sun_dir);
    float sun_bright = get_sun_brightness(sun_dir);
    float3 sun_col = get_sun_color(sun_dir) * sun_bright;

    float3 refl_dir = reflect(ray_dir, cam_norm);
    float3 refl_sky = eval_veloren_sky(float3(refl_dir.xy, max(refl_dir.z, 0.03)), sun_dir, moon_dir, t, false, true);
    float cos_theta = saturate(dot(cam_norm, view_dir));
    float fresnel = 0.04 + 0.96 * pow(max(1.0 - cos_theta, 0.0), 4.0);

    float3 half_vec = normalize(-sun_dir + view_dir);
    float spec = pow(max(dot(cam_norm, half_vec), 0.0), 96.0) * 2.4 * shadow * sun_bright;

    float3 water_body = lerp(float3(0.04, 0.19, 0.34), float3(0.07, 0.30, 0.46), water_shade)
        * (sun_col * 0.35 + float3(0.20, 0.30, 0.42));

    float3 hdr = lerp(water_body, refl_sky, saturate(fresnel * 0.82 + 0.12)) + sun_col * spec * 0.35;

    float view_dist = max(g_time_params.z, 64.0);
    float fog_lin = smoothstep(view_dist * l_shadow_params.y, view_dist * 1.12, cam_dist);
    float fog_t = fog_lin * fog_lin;
    if (fog_t > 0.001) {
        float3 fog_col = eval_veloren_sky(float3(ray_dir.xy, max(ray_dir.z, 0.02)), sun_dir, moon_dir, t, false, false);
        hdr = lerp(hdr, fog_col, fog_t);
    }

    float opacity = clamp(lerp(0.62, 0.94, fresnel), 0.55, 0.95);
    float3 srgb = veloren_tonemap_to_srgb(hdr, g_render_params.x, g_render_params.y);
    return float4(srgb, opacity);
}

// -----------------------------------------------------------------------------
// 4. Fullscreen Skybox Pass (reversed-Z depth == 0.0, D3D11_COMPARISON_GREATER_EQUAL)
// -----------------------------------------------------------------------------

struct SkyOut {
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

SkyOut veloren_sky_vert(uint vid : SV_VertexID) {
    static const float2 VERTS[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    SkyOut o;
    o.ndc = VERTS[vid];
    o.position = float4(VERTS[vid], 0.0, 1.0);
    return o;
}

float4 veloren_sky_frag(SkyOut input) : SV_Target {
    float4 p_near = mul(g_inv_view_proj, float4(input.ndc, 1.0, 1.0));
    float4 p_far  = mul(g_inv_view_proj, float4(input.ndc, 0.001, 1.0));
    float3 w_near = p_near.xyz / p_near.w;
    float3 w_far  = p_far.xyz / p_far.w;
    float3 ray_dir = normalize(w_far - w_near);

    float3 sun_dir  = normalize(g_sun_dir.xyz);
    float3 moon_dir = normalize(g_moon_dir.xyz);

    float3 hdr = eval_veloren_sky(ray_dir, sun_dir, moon_dir, g_time_params.y, true, true);
    if (g_render_params.w > 0.5) {
        hdr = lerp(hdr, float3(0.03, 0.14, 0.24) * max(get_sun_brightness(sun_dir), 0.15), 0.85);
    }

    float3 srgb = veloren_tonemap_to_srgb(hdr, g_render_params.x, g_render_params.y);
    return float4(srgb, 1.0);
}
