#pragma pack_matrix(column_major)

// ---------------------------------------------------------------------------
// Shared Uniforms & Vertex Layouts (matches Rust #[repr(C)] structs verbatim)
// ---------------------------------------------------------------------------

struct BlockVertexIn {
    float3 pos       : POSITION;
    float3 normal    : NORMAL;
    float2 uv        : TEXCOORD0;
    uint   tex_layer : TEXLAYER;
};

cbuffer AetherPushData : register(b0) {
    float4x4 u_view_proj;
    float4   u_sky_tint_fog;   // xyz = sky_tint_rgb, w = fog_density
    float4   u_wind_weather;   // xy = wind_xz, z = precipitation_intensity, w = funnel_proximity
    float4   u_env_params;     // x = lightning_flash, y = snow_cover, z = time_seconds, w = underwater
    float4   u_camera_pos_pad; // xyz = camera_pos, w = 0
    uint4    u_season_pad;     // x = season_id
};

cbuffer GraphicsSettingsUbo : register(b1) {
    uint4    s_flags0;                // x=quality_tier, y=feature_mask, z=cel_bands, w=packed_lod_fade
    float4   s_params0;               // x=tex_blend, y=vibrance, z=outline_strength, w=water_ripple_scale
    float4   s_sun_dir_warmth;        // xyz=sun_dir, w=sun_warmth
    float4   s_ambient_cool_tint;     // xyz=cool_shadow_rgb, w=rim_strength
    float4   s_moon_dir_intensity;    // xyz=moon_dir, w=moon_intensity
    float4   s_sky_zenith_night;      // xyz=sky_zenith, w=night_amount
    float4   s_sky_horizon_twilight;  // xyz=sky_horizon, w=twilight_amount
    float4   s_held_light_pos_radius; // xyz=world_pos, w=radius
    float4   s_held_light_color_depth;// xyz=rgb, w=camera_water_depth
    float4   s_celestial_params;      // x=lunar_phase, y=star_visibility, z=weather_dim, w=shadow_strength
    float4x4 s_inv_view_proj;
    float4x4 s_shadow_view_proj;
    float4   s_lod_horizon_params;    // x=horizon_end, y=horizon_fade_start, z=subFogRate, w=subFogMax
};

cbuffer SkyPush : register(b2) {
    float4 u_sky_camera_and_time; // xyz = camera_pos, w = time_seconds
};

Texture2DArray<float4> uBlockAtlas    : register(t0);
Texture2D<float>       uShadowMap     : register(t1);
SamplerState           uBlockSampler  : register(s0);
SamplerState           uShadowSampler : register(s1);

// ---------------------------------------------------------------------------
// Shadow Pass (depth-only; binds ShadowPush to b0, whose first 64B == u_view_proj)
// ---------------------------------------------------------------------------

struct ShadowOut {
    float4 position : SV_Position;
};

ShadowOut aether_shadow_vert(BlockVertexIn input) {
    ShadowOut o;
    o.position = mul(u_view_proj, float4(input.pos, 1.0));
    return o;
}

// ---------------------------------------------------------------------------
// Main Voxel / Water Vertex Shader
// ---------------------------------------------------------------------------

struct VoxelOut {
    float4 position                 : SV_Position;
    float3 vNormal                  : TEXCOORD0;
    float2 vUv                      : TEXCOORD1;
    nointerpolation uint vTexLayer  : TEXCOORD2;
    float  vFogFactor               : TEXCOORD3;
    float3 vWorldPos                : TEXCOORD4;
    nointerpolation uint vSheltered : TEXCOORD5;
    nointerpolation uint vLodFlags  : TEXCOORD6;
    float3 vVoxelLight              : TEXCOORD7; // x=sky, y=block, z=ao_or_depth
};

VoxelOut aether_voxel_vert(BlockVertexIn input) {
    float fog_density = u_sky_tint_fog.w;
    float2 horiz = input.pos.xz - u_camera_pos_pad.xz;
    float curvDrop = (fog_density > 0.00001) ? (dot(horiz, horiz) / 500000.0) : 0.0;
    float4 worldPos = float4(input.pos.x, input.pos.y - curvDrop, input.pos.z, 1.0);
    float4 clipPos = mul(u_view_proj, worldPos);

    float dist = max(clipPos.w, 0.0);
    float f = 1.0 - exp(-pow(dist * fog_density, 2.0));

    VoxelOut o;
    o.position = clipPos;
    o.vFogFactor = saturate(f);
    o.vNormal = normalize(input.normal);
    o.vUv = input.uv;
    o.vTexLayer = input.tex_layer & 0xFFFFu;
    float skyL = float((input.tex_layer >> 16u) & 0xFu) / 15.0;
    float blockL = float((input.tex_layer >> 20u) & 0xFu) / 15.0;
    float aoOrDepth = float((input.tex_layer >> 24u) & 0xFu) / 15.0;
    o.vVoxelLight = float3(skyL, blockL, aoOrDepth);
    o.vLodFlags = (input.tex_layer >> 28u) & 7u;
    o.vSheltered = (input.tex_layer >> 31u) & 1u;
    o.vWorldPos = input.pos;
    return o;
}

// ---------------------------------------------------------------------------
// Shared Noise / Color / Lighting Helpers
// ---------------------------------------------------------------------------

float hash2(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float hash31(float3 p3) {
    p3 = frac(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return frac((p3.x + p3.y) * p3.z);
}

float valueNoise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash2(i);
    float b = hash2(i + float2(1.0, 0.0));
    float c = hash2(i + float2(0.0, 1.0));
    float d = hash2(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float fbmSky(float2 p) {
    float v = 0.0;
    float a = 0.5;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        v += a * valueNoise2(p);
        p = p * 2.03 + float2(17.1, 9.3);
        a *= 0.5;
    }
    return v;
}

float valueNoise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = hash31(i + float3(0.0, 0.0, 0.0));
    float n100 = hash31(i + float3(1.0, 0.0, 0.0));
    float n010 = hash31(i + float3(0.0, 1.0, 0.0));
    float n110 = hash31(i + float3(1.0, 1.0, 0.0));
    float n001 = hash31(i + float3(0.0, 0.0, 1.0));
    float n101 = hash31(i + float3(1.0, 0.0, 1.0));
    float n011 = hash31(i + float3(0.0, 1.0, 1.0));
    float n111 = hash31(i + float3(1.0, 1.0, 1.0));
    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

float3 safeNormalize(float3 v, float3 fallback) {
    float len2 = dot(v, v);
    return (len2 > 1e-6) ? (v * rsqrt(len2)) : fallback;
}

float3 seasonalTurfColor(uint season, float2 xz, float camDistXz) {
    float distFade = 1.0 - smoothstep(64.0, 240.0, camDistXz);
    float n = lerp(0.5, hash2(floor(xz * 0.25)), distFade);
    if (season == 0u) return lerp(float3(0.28, 0.63, 0.26), float3(0.38, 0.70, 0.31), n);
    if (season == 1u) return lerp(float3(0.24, 0.54, 0.22), float3(0.33, 0.63, 0.27), n);
    if (season == 2u) return lerp(float3(0.58, 0.44, 0.21), float3(0.45, 0.33, 0.18), n);
    return lerp(float3(0.42, 0.36, 0.28), float3(0.35, 0.30, 0.24), n);
}

float3 seasonalLeafColor(uint season, float3 worldPos, float camDistXz) {
    float distFade = 1.0 - smoothstep(48.0, 200.0, camDistXz);
    float cluster = lerp(0.5, hash2(floor(worldPos.xz * 0.45) + floor(worldPos.y * 0.35)), distFade);
    float detail = lerp(0.5, hash2(floor(worldPos.xz * 1.3 + worldPos.y * 0.9)), distFade);
    if (season == 0u) {
        float3 base = lerp(float3(0.27, 0.66, 0.29), float3(0.38, 0.74, 0.34), cluster);
        return detail > 0.87 ? float3(0.96, 0.77, 0.86) : base;
    }
    if (season == 1u) return lerp(float3(0.18, 0.49, 0.20), float3(0.26, 0.58, 0.24), cluster);
    if (season == 2u) {
        float3 gold = float3(0.93, 0.69, 0.17);
        float3 orange = float3(0.88, 0.43, 0.14);
        float3 crimson = float3(0.77, 0.22, 0.15);
        if (cluster < 0.34) return lerp(gold, orange, detail);
        if (cluster < 0.68) return lerp(orange, crimson, detail);
        return lerp(crimson, gold, detail);
    }
    return lerp(float3(0.30, 0.31, 0.25), float3(0.39, 0.36, 0.28), cluster);
}

float3 blockColorProcedural(uint layer, uint season_id, float3 worldPos, float camDistXz) {
    if (layer == 1u) return float3(0.36, 0.40, 0.46);
    if (layer == 2u) return float3(0.45, 0.31, 0.21);
    if (layer == 3u) return seasonalTurfColor(season_id, worldPos.xz, camDistXz);
    if (layer == 4u) return float3(0.80, 0.62, 0.27);
    if (layer == 5u) return float3(0.76, 0.40, 0.22);
    if (layer == 6u) return float3(0.47, 0.82, 0.94);
    if (layer == 7u) return float3(0.08, 0.38, 0.66);
    if (layer == 8u) return float3(0.92, 0.76, 0.22);
    if (layer == 16u) return float3(0.38, 0.25, 0.15);
    if (layer == 17u) return seasonalLeafColor(season_id, worldPos, camDistXz);
    if (layer == 18u) return float3(0.93, 0.96, 1.00);
    if (layer == 19u) return float3(0.88, 0.93, 0.99);
    if (layer == 20u) return float3(0.87, 0.75, 0.46);
    if (layer == 21u) return float3(0.18, 0.67, 0.34);
    if (layer == 22u) return float3(0.62, 0.72, 0.80);
    if (layer == 23u) return float3(0.69, 0.50, 0.29);
    if (layer >= 24u && layer <= 31u) return float3(0.14, 0.56, 0.80);
    if (layer == 32u) return float3(0.16, 0.47, 0.24);
    if (layer == 33u) return float3(0.28, 0.93, 0.99);
    if (layer == 34u) return float3(0.36, 0.37, 0.38);
    if (layer == 35u) return float3(0.21, 0.55, 0.23);
    if (layer == 36u) return float3(0.40, 0.73, 0.25);
    if (layer == 37u) return season_id == 2u ? float3(0.90, 0.66, 0.64) : float3(0.95, 0.70, 0.82);
    if (layer == 38u) return float3(0.48, 0.21, 0.14);
    if (layer == 39u) return float3(0.76, 0.38, 0.22);
    if (layer == 40u) return float3(0.20, 0.21, 0.24);
    if (layer == 41u) return float3(0.24, 0.21, 0.16);
    if (layer == 42u) {
        float3 base = seasonalTurfColor(season_id, worldPos.xz, camDistXz);
        float bloom = hash2(floor(worldPos.xz * 0.9));
        return bloom > 0.42 ? lerp(base, float3(0.64, 0.46, 0.85), 0.74) : base;
    }
    if (layer == 43u) return float3(0.14, 0.39, 0.24);
    if (layer == 44u) {
        if (season_id == 0u || season_id == 1u) return float3(0.48, 0.50, 0.18);
        return lerp(float3(0.86, 0.24, 0.15), float3(0.96, 0.64, 0.15), hash2(floor(worldPos.xz * 0.7)));
    }
    if (layer == 60u) return float3(0.99, 0.74, 0.32);
    if (layer == 61u) return float3(0.96, 0.80, 0.44);
    if (layer == 75u) return float3(0.64, 0.88, 0.98);
    if (layer == 83u) return seasonalTurfColor(season_id, worldPos.xz, camDistXz) * 1.06;
    if (layer == 87u) return seasonalLeafColor(season_id, worldPos, camDistXz);
    if (layer == 110u) return float3(0.10, 0.09, 0.11);
    if (layer == 112u) return float3(0.98, 0.46, 0.10);
    float tone = 0.68 + 0.06 * float(layer % 5u);
    return float3(tone, tone, tone);
}

float3 sampleBlockAlbedo(
    uint layer,
    float2 uv,
    float2 uvDx,
    float2 uvDy,
    float3 worldPos,
    float camDistXz,
    uint season_id,
    bool hasPreFetched,
    float3 preFetched
) {
    if ((layer & 0x8000u) != 0u) {
        float r = float((layer >> 10u) & 31u) / 31.0;
        float g = float((layer >> 5u) & 31u) / 31.0;
        float b = float(layer & 31u) / 31.0;
        return float3(r, g, b);
    }
    bool atlasEnabled = (s_flags0.y & 16u) != 0u;
    float texBlend = s_params0.x;
    if (!atlasEnabled || texBlend <= 0.01) {
        return blockColorProcedural(layer, season_id, worldPos, camDistXz);
    }
    float farTaper = 1.0 - smoothstep(96.0, 320.0, camDistXz);
    float effectiveBlend = texBlend * farTaper;
    uint safeLayer = min(layer, 128u);
    float3 texel = hasPreFetched
        ? preFetched
        : ((farTaper > 0.02)
            ? uBlockAtlas.SampleGrad(uBlockSampler, float3(uv, float(safeLayer)), uvDx, uvDy).rgb
            : uBlockAtlas.SampleLevel(uBlockSampler, float3(0.5, 0.5, float(safeLayer)), 4.0).rgb);
    bool isSeasonalTinted = (layer == 3u || layer == 17u || layer == 42u || layer == 44u || layer == 83u || layer == 87u);
    if (!isSeasonalTinted && effectiveBlend >= 0.999) {
        return texel;
    }
    float3 proc = blockColorProcedural(layer, season_id, worldPos, camDistXz);
    float3 mapped = isSeasonalTinted ? (texel * proc) : texel;
    return lerp(proc, mapped, effectiveBlend);
}

float3 applyVibrance(float3 col, float vibrance) {
    float luma = dot(col, float3(0.299, 0.587, 0.114));
    float3 boosted = lerp(float3(luma, luma, luma), col, vibrance);
    float3 shaped = boosted * (boosted * 0.45 + float3(0.68, 0.68, 0.68))
        / (boosted * (boosted * 0.38 + float3(0.76, 0.76, 0.76)) + float3(0.06, 0.06, 0.06));
    float3 blended = lerp(boosted, shaped, 0.42);
    return saturate(blended / (float3(1.0, 1.0, 1.0) + max(blended - float3(0.94, 0.94, 0.94), float3(0.0, 0.0, 0.0)) * 0.32));
}

float celQuantize(float ndl, uint bands) {
    if (bands <= 2u) {
        return smoothstep(0.18, 0.28, ndl) * 1.02;
    }
    if (bands == 3u) {
        float b1 = smoothstep(0.06, 0.14, ndl);
        float b2 = smoothstep(0.46, 0.56, ndl);
        return 0.46 * b1 + 0.58 * b2;
    }
    float b1 = smoothstep(0.05, 0.12, ndl);
    float b2 = smoothstep(0.30, 0.38, ndl);
    float b3 = smoothstep(0.64, 0.74, ndl);
    return 0.30 * b1 + 0.36 * b2 + 0.38 * b3;
}

float sampleShadowPcf(
    float3 worldPos,
    float3 normal,
    float3 activeLightDir,
    float camDistXz
) {
    float strength = s_celestial_params.w;
    if (strength <= 0.01 || camDistXz > 205.0) {
        return 1.0;
    }
    float4 sc = mul(s_shadow_view_proj, float4(worldPos + normal * 0.10, 1.0));
    float3 ndc = sc.xyz / max(sc.w, 0.0001);
    float maxNdc = max(abs(ndc.x), abs(ndc.y));
    if (maxNdc >= 0.996 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    // D3D11 Y-up NDC -> top-left texture UV: v = 0.5 - ndc.y * 0.5
    float2 suv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    float bias = lerp(0.0022, 0.0006, max(abs(dot(normal, activeLightDir)), 0.0));
    float texel = 1.0 / 2048.0;
    float lit = 0.0;
    [unroll]
    for (int y = 0; y <= 1; ++y) {
        [unroll]
        for (int x = 0; x <= 1; ++x) {
            float2 off = (float2(float(x), float(y)) - 0.5) * texel;
            float d = uShadowMap.SampleLevel(uShadowSampler, suv + off, 0.0).r;
            lit += (ndc.z - bias <= d) ? 1.0 : 0.0;
        }
    }
    lit *= 0.25;
    float edgeFade = 1.0 - smoothstep(0.84, 1.0, maxNdc);
    return lerp(1.0, lit, strength * edgeFade);
}

float3 computeHeldLight(float3 worldPos, float3 normal) {
    float radius = s_held_light_pos_radius.w;
    if (radius <= 0.1) return float3(0.0, 0.0, 0.0);
    float3 toL = s_held_light_pos_radius.xyz - worldPos;
    float distSq = dot(toL, toL);
    if (distSq >= radius * radius) return float3(0.0, 0.0, 0.0);
    float dist = sqrt(distSq);
    float normD = dist / radius;
    float fade = saturate(1.0 - normD);
    float att = pow(max(fade, 0.0), 2.35) / (1.0 + 1.15 * normD * normD);
    float ndl = clamp(dot(normal, toL / max(dist, 0.001)) * 0.40 + 0.60, 0.35, 1.0);
    return s_held_light_color_depth.rgb * att * ndl * 1.12;
}

// ---------------------------------------------------------------------------
// Main Voxel / Water Fragment Shader
// ---------------------------------------------------------------------------

float4 aether_voxel_frag(VoxelOut input, bool frontFacing : SV_IsFrontFace) : SV_Target {
    // Compute UV screen-space gradients before any divergent branches.
    float2 uvDx = ddx(input.vUv);
    float2 uvDy = ddy(input.vUv);

    float3 camera_pos = u_camera_pos_pad.xyz;
    float3 sky_tint_rgb = u_sky_tint_fog.xyz;
    float fog_density = u_sky_tint_fog.w;
    float lightning_flash = u_env_params.x;
    float snow_cover = u_env_params.y;
    float time_seconds = u_env_params.z;
    float underwater = u_env_params.w;
    uint season_id = u_season_pad.x;

    float camDistXz = length(input.vWorldPos.xz - camera_pos.xz);

    uint qualityTier = s_flags0.x;
    uint featureMask = s_flags0.y;
    uint celBands = s_flags0.z;
    bool useCel = (featureMask & 1u) != 0u;
    bool useOutlines = (featureMask & 2u) != 0u;
    bool useWaterFx = (featureMask & 4u) != 0u;
    bool useAtmosphere = (featureMask & 8u) != 0u;
    bool useRim = (featureMask & 32u) != 0u;

    float3 sunDir = safeNormalize(s_sun_dir_warmth.xyz, float3(0.0, 1.0, 0.0));
    float3 moonDir = safeNormalize(s_moon_dir_intensity.xyz, float3(0.0, -1.0, 0.0));
    float weatherDim = s_celestial_params.z;
    float3 horizonSky = lerp(s_sky_horizon_twilight.rgb, sky_tint_rgb, saturate(weatherDim * 1.4));
    float3 fogAndSky = saturate(horizonSky + float3(lightning_flash, lightning_flash, lightning_flash));
    float horizonEnd = max(s_lod_horizon_params.x, 32.0);
    float horizonStart = max(s_lod_horizon_params.y, horizonEnd * 0.72);
    float horizonFade = (fog_density > 0.00001) ? smoothstep(horizonStart, horizonEnd * 0.96, camDistXz) : 0.0;
    float effFogFactor = saturate(max(input.vFogFactor, horizonFade));
    float3 N = safeNormalize(input.vNormal, float3(0.0, 1.0, 0.0));

    float skyLight = saturate(input.vVoxelLight.x);
    float blockLight = saturate(input.vVoxelLight.y);
    float aoOrDepth = saturate(input.vVoxelLight.z);
    float nightAmt = s_sky_zenith_night.a;
    float moonInt = s_moon_dir_intensity.w;
    float skyCurve = skyLight * skyLight * 0.58 + skyLight * 0.42;

    float3 blockContrib = float3(1.00, 0.72, 0.38) * (pow(max(blockLight, 0.0), 1.75) * 1.02 + blockLight * 0.032);
    float3 heldContrib = computeHeldLight(input.vWorldPos, N);
    float sunUp = smoothstep(-0.06, 0.14, sunDir.y);
    float3 activeDir = (sunDir.y >= 0.0) ? sunDir : moonDir;

    // --- Water Material (ocean=7, flow=24..30, river=31) ---
    bool isWater = (input.vTexLayer == 7u || (input.vTexLayer >= 24u && input.vTexLayer <= 31u));
    if (isWater) {
        bool inWaterCam = (underwater > 0.5 && underwater < 1.5);
        if (!frontFacing && (!inWaterCam || abs(N.y) < 0.45)) {
            discard;
        }
        float depthT = saturate(aoOrDepth);
        float dayWaterScale = lerp(1.0, 0.22 + moonInt * 0.50, nightAmt) * (1.0 - weatherDim * 0.35) * max(skyCurve, 0.14);

        float2 flow = (input.vTexLayer >= 24u && input.vTexLayer <= 31u)
            ? clamp(input.vUv, float2(-1.6, -1.6), float2(1.6, 1.6))
            : float2(0.16, 0.09);
        if (length(flow) < 0.01) flow = float2(0.16, 0.09);
        float flowSpeed = length(flow);
        bool isRiver = (input.vTexLayer == 31u);
        float riverFactor = isRiver ? saturate((flowSpeed - 0.184) / 0.816) : 0.0;

        float3 viewVec = camera_pos - input.vWorldPos;
        float viewDist = length(viewVec);
        float3 V = viewVec / max(viewDist, 0.001);
        float t = time_seconds;
        float rippleScale = useWaterFx ? s_params0.w : 0.0;
        float waterDetailFade = 1.0 - smoothstep(48.0, 220.0, viewDist);
        float grazingFade = smoothstep(0.06, 0.28, max(dot(N, V), 0.0));
        float waveAtten = waterDetailFade * (0.25 + 0.75 * grazingFade);

        float2 wCell = input.vWorldPos.xz * 0.0022;
        float wPatch = valueNoise2(wCell) * 0.6 + valueNoise2(wCell * 2.1 + float2(13.7, -9.2)) * 0.4;
        float3 baseShallow = lerp(float3(0.13, 0.58, 0.78), float3(0.24, 0.80, 0.80), smoothstep(0.25, 0.75, wPatch));
        baseShallow = lerp(baseShallow, float3(0.22, 0.74, 0.86), riverFactor);
        float3 baseDeep = lerp(float3(0.014, 0.10, 0.30), float3(0.035, 0.26, 0.40), smoothstep(0.30, 0.80, wPatch));
        baseDeep = lerp(baseDeep, float3(0.07, 0.44, 0.68), riverFactor);

        float2 p = input.vWorldPos.xz - flow * (t * lerp(1.1, 2.4, riverFactor));
        float waveA = sin(p.x * 1.45 + p.y * 1.10 + t * 2.1) * waveAtten;
        float waveB = cos(p.x * 2.35 - p.y * 2.05 - t * 1.7) * waveAtten;
        float ripple = 0.5 + 0.28 * waveA + 0.22 * waveB;
        float3 waterN = normalize(float3(
            N.x + (waveA * 0.10 + waveB * 0.07) * rippleScale,
            max(N.y, 0.48),
            N.z + (waveB * 0.10 - waveA * 0.07) * rippleScale
        ));
        float streak = sin(dot(p, normalize(flow + float2(0.001, 0.0))) * 2.2 + ripple * 2.4);
        float foam = clamp(lerp(0.10, 0.32, riverFactor) + flowSpeed * 0.20, 0.0, 0.58)
            * smoothstep(0.52, 0.94, streak * 0.5 + 0.5)
            * waterDetailFade;

        float shadowF = (skyLight > 0.05) ? sampleShadowPcf(input.vWorldPos, N, activeDir, camDistXz) : 1.0;
        float ndl = lerp(0.24, max(dot(waterN, activeDir), 0.34), shadowF);
        float fresnel = pow(max(1.0 - max(dot(waterN, V), 0.0), 0.0), 3.6);
        float3 R = reflect(-activeDir, waterN);
        float spec = smoothstep(0.86, 0.94, max(dot(V, R), 0.0)) * 0.78 * lerp(1.0, 0.38, nightAmt) * shadowF * (0.35 + 0.65 * waveAtten);

        float rippleShade = saturate(0.5 + 0.26 * waveA + 0.20 * waveB);
        if (qualityTier >= 2u) {
            float banded = floor(rippleShade * 3.5) / 3.5;
            rippleShade = lerp(rippleShade, banded, waterDetailFade);
        }
        float3 waterDepthTint = lerp(baseShallow, baseDeep, saturate(depthT * 0.85));
        float3 waterBody = lerp(baseDeep * 0.75, waterDepthTint, rippleShade * 0.72 + 0.28) * lerp(0.68, 1.06, ndl);
        waterBody *= (dayWaterScale + max(blockContrib.r, heldContrib.r) * 0.75);
        float3 skyRefl = lerp(waterBody, fogAndSky * 1.02, fresnel * 0.65 * (1.0 - depthT * 0.35));
        float3 foamCol = lerp(skyRefl, float3(0.88, 0.97, 1.0) * max(dayWaterScale, 0.25), foam * 0.78);
        float3 specCol = lerp(float3(1.0, 0.97, 0.88), float3(0.72, 0.84, 1.0), nightAmt);
        float3 litWater = applyVibrance(foamCol + specCol * spec + heldContrib * 0.25, s_params0.y);

        float sunScatter = pow(max(dot(-V, sunDir), 0.0), 6.0) * sunUp * (1.0 - weatherDim * 0.82);
        float3 waterFog = lerp(fogAndSky, lerp(fogAndSky, float3(1.06, 0.96, 0.82), 0.45), sunScatter * 0.65);
        float3 finalWater = lerp(litWater, waterFog, effFogFactor);
        float alpha = clamp(lerp(0.56, 0.94, max(fresnel * 0.78 + foam * 0.45, depthT * 0.86)), 0.54, 0.96);
        return float4(saturate(finalWater), alpha);
    }

    // --- Lava (112) ---
    if (input.vTexLayer == 112u) {
        float2 p = input.vWorldPos.xz + float2(sin(input.vWorldPos.z * 2.0 + time_seconds) * 0.12, cos(input.vWorldPos.x * 2.0 - time_seconds) * 0.12);
        float heat = saturate(0.5 + 0.30 * sin(p.x * 2.4 + p.y * 1.7 + time_seconds) + 0.25 * cos(p.x * 1.9 - p.y * 2.6 - time_seconds));
        float3 col = lerp(float3(0.98, 0.40, 0.05), float3(0.38, 0.08, 0.02), smoothstep(0.68, 0.94, 1.0 - heat) * 0.85);
        col = lerp(col, float3(1.0, 0.94, 0.52), smoothstep(0.66, 0.95, heat) * 0.90);
        return float4(saturate(lerp(col, fogAndSky, effFogFactor)), 1.0);
    }

    // --- Glass (6, 126) / Ice (75) / Crystal (33, 120..123) ---
    if (input.vTexLayer == 6u || input.vTexLayer == 126u || input.vTexLayer == 75u || input.vTexLayer == 33u || (input.vTexLayer >= 120u && input.vTexLayer <= 123u)) {
        if (!frontFacing) discard;
        float3 baseRgb = sampleBlockAlbedo(input.vTexLayer, input.vUv, uvDx, uvDy, input.vWorldPos, camDistXz, season_id, false, float3(0.0, 0.0, 0.0));
        float ndl = max(dot(N, activeDir) * 0.45 + 0.55, 0.45);
        float dayScale = lerp(1.0, 0.35 + moonInt * 0.50, nightAmt) * max(skyCurve, 0.22);
        float3 lit = applyVibrance(baseRgb * (ndl * dayScale + blockContrib + heldContrib), s_params0.y);
        float alpha = (input.vTexLayer == 6u || input.vTexLayer == 126u) ? 0.42 : 0.72;
        return float4(saturate(lerp(lit, fogAndSky, effFogFactor)), alpha);
    }

    // --- Alpha-Cutout Foliage (layers 17, 37, 43, 44) ---
    bool isLeafTile = (input.vTexLayer == 17u || input.vTexLayer == 37u || input.vTexLayer == 43u || input.vTexLayer == 44u);
    bool hasLeafTexel = false;
    float3 leafTexelRgb = float3(0.0, 0.0, 0.0);
    if (isLeafTile && camDistXz < 120.0) {
        bool atlasEnabled = (featureMask & 16u) != 0u;
        float leafAlpha = 1.0;
        if (atlasEnabled && s_params0.x > 0.01) {
            float4 s = uBlockAtlas.SampleGrad(uBlockSampler, float3(input.vUv, float(min(input.vTexLayer, 128u))), uvDx, uvDy);
            leafAlpha = s.a;
            leafTexelRgb = s.rgb;
            hasLeafTexel = true;
        }
        if (leafAlpha < 0.5) {
            discard;
        }
    }

    float3 baseRgb = sampleBlockAlbedo(input.vTexLayer, input.vUv, uvDx, uvDy, input.vWorldPos, camDistXz, season_id, hasLeafTexel, leafTexelRgb);

    if (input.vSheltered == 0u && snow_cover > 0.02 && N.y > 0.55 &&
        (input.vTexLayer == 3u || input.vTexLayer == 17u || input.vTexLayer == 1u || input.vTexLayer == 22u || input.vTexLayer == 40u || input.vTexLayer == 42u || input.vTexLayer == 43u || input.vTexLayer == 44u)) {
        float patchMask = smoothstep(0.15, 0.85, snow_cover + 0.25 * hash2(floor(input.vWorldPos.xz * 0.5)));
        baseRgb = lerp(baseRgb, float3(0.92, 0.96, 1.00), clamp(patchMask * 0.78, 0.0, 0.88));
    }

    if (useOutlines) {
        float2 edge = abs(frac(input.vUv) - 0.5);
        float border = smoothstep(0.492, 0.445, max(edge.x, edge.y));
        float camDist = length(camera_pos - input.vWorldPos);
        float distFade = 1.0 - smoothstep(40.0, 108.0, camDist);
        float outlineScale = ((input.vTexLayer & 0x8000u) != 0u) ? 0.22 : (isLeafTile ? 0.32 : 1.0);
        float borderStrength = s_params0.z * outlineScale * (1.0 - input.vFogFactor * 0.85) * distFade;
        baseRgb *= (1.0 - borderStrength) + borderStrength * border;
    }

    float shadowF = (skyLight > 0.05 && s_celestial_params.w > 0.01 && dot(N, activeDir) > -0.14)
        ? sampleShadowPcf(input.vWorldPos, N, activeDir, camDistXz)
        : 1.0;

    float rawSunNdl = saturate((dot(N, sunDir) + 0.14) / 1.14);
    float sunScalar = useCel ? celQuantize(rawSunNdl, celBands) : saturate((dot(N, sunDir) + 0.08) / 1.08);
    float rawMoonNdl = saturate((dot(N, moonDir) + 0.14) / 1.14);
    float moonScalar = useCel ? celQuantize(rawMoonNdl, celBands) : saturate((dot(N, moonDir) + 0.08) / 1.08);

    float sunDirect = sunScalar * shadowF * sunUp * (1.0 - weatherDim * 0.48);
    float moonDirect = moonScalar * shadowF * moonInt * 1.12;

    float3 shadowTint = lerp(float3(0.36, 0.40, 0.48), s_ambient_cool_tint.xyz, qualityTier == 0u ? 0.30 : 0.82);
    float3 sunTint = float3(
        1.0 + s_sun_dir_warmth.w * 0.42,
        1.0 + s_sun_dir_warmth.w * 0.16,
        1.0 - s_sun_dir_warmth.w * 0.22
    );
    float3 moonTint = float3(0.44, 0.58, 0.92);

    float3 skyFill = lerp(shadowTint, s_sky_zenith_night.rgb * 1.25 + float3(0.06, 0.10, 0.16), 0.34);
    float3 groundBounce = lerp(shadowTint * 0.74, float3(0.32, 0.29, 0.24) * lerp(1.0, 0.24, nightAmt), 0.42);
    float3 hemiColor = (N.y >= 0.0) ? lerp(shadowTint, skyFill, N.y) : lerp(shadowTint * 0.86, groundBounce, -N.y);
    float faceSculpt = 1.0 + 0.06 * abs(N.x) - 0.05 * abs(N.z) + 0.08 * max(N.y, 0.0) - 0.08 * max(-N.y, 0.0);
    float3 skyBounce = hemiColor * faceSculpt * lerp(0.36, 0.15, nightAmt) * (1.0 - weatherDim * 0.26);
    float3 outdoorLight = skyBounce + sunTint * sunDirect * 0.96 + moonTint * moonDirect * 0.62;
    float ao = lerp(0.40, 1.0, aoOrDepth);
    float3 caveFloor = float3(0.007, 0.009, 0.015);
    float3 skyContrib = max(outdoorLight * skyCurve * ao, caveFloor);

    float3 totalLight = skyContrib + blockContrib + heldContrib;
    if (input.vTexLayer == 10u || input.vTexLayer == 60u || input.vTexLayer == 61u) {
        totalLight = max(totalLight, float3(0.96, 0.92, 0.88));
    }
    float3 lit = baseRgb * totalLight;

    if (useAtmosphere) {
        float3 viewVec = camera_pos - input.vWorldPos;
        float3 V = viewVec / max(length(viewVec), 0.001);
        if (useRim && s_ambient_cool_tint.w > 0.01 && skyLight > 0.15) {
            float rim = smoothstep(0.60, 0.92, 1.0 - max(dot(N, V), 0.0));
            float topMask = saturate(N.y * 0.45 + 0.62);
            float rimSunGate = (0.14 + 0.86 * saturate(sunDirect + moonDirect)) * shadowF;
            float3 rimCol = lerp(fogAndSky, sunTint * 1.12, 0.55 * sunUp);
            lit += rimCol * rim * topMask * rimSunGate * s_ambient_cool_tint.w * skyCurve;
        }
        lit = applyVibrance(lit, s_params0.y);
        float sunScatter = pow(max(dot(-V, sunDir), 0.0), 6.0) * sunUp * (1.0 - weatherDim * 0.82);
        float3 scatteredFog = lerp(fogAndSky, lerp(fogAndSky, float3(1.06, 0.96, 0.82), 0.45), sunScatter * 0.65);
        float3 finalRgb = lerp(lit, scatteredFog, effFogFactor);
        return float4(saturate(finalRgb), 1.0);
    }

    float3 finalRgb = lerp(lit, fogAndSky, effFogFactor);
    return float4(saturate(finalRgb), 1.0);
}

// ---------------------------------------------------------------------------
// Procedural Sky, Celestial Bodies, and Volumetric Clouds Pass
// (SkyPush is bound to b0, so its first float4 aliases u_view_proj._11_21_31_41;
//  we read it cleanly via a dedicated register alias in a helper struct.)
// ---------------------------------------------------------------------------

struct SkyOut {
    float4 position : SV_Position;
    float2 vNdc     : TEXCOORD0;
};

SkyOut aether_sky_vert(uint vid : SV_VertexID) {
    float2 uv = float2(float((vid << 1u) & 2u), float(vid & 2u));
    float2 ndc = uv * 2.0 - 1.0;
    SkyOut o;
    o.vNdc = ndc;
    // Reversed-Z far plane is 0.0
    o.position = float4(ndc, 0.0, 1.0);
    return o;
}

float starLayer(float3 dir, float scale, float time) {
    float3 p = dir * scale;
    float3 cell = floor(p);
    float3 f = frac(p) - 0.5;
    float rnd = hash31(cell);
    if (rnd < 0.968) return 0.0;
    float3 jitter = float3(
        hash31(cell + float3(1.3, 0.0, 0.0)),
        hash31(cell + float3(0.0, 2.7, 0.0)),
        hash31(cell + float3(0.0, 0.0, 4.1))
    ) - 0.5;
    float d = length(f - jitter * 0.52);
    float radius = lerp(0.06, 0.14, frac(rnd * 97.3));
    float core = 1.0 - smoothstep(0.0, radius, d);
    float twinkle = 0.70 + 0.30 * sin(time * (2.2 + frac(rnd * 19.1) * 3.0) + rnd * 62.8);
    return core * twinkle;
}

float cloudDensity3D(float3 p, float heightFrac, float coverage, float time, float windBoost) {
    float3 q = p * 0.0022 + float3(time * 0.012 * windBoost, 0.0, time * 0.0045 * windBoost);
    float base = valueNoise3(q) * 0.56
        + valueNoise3(q * 2.15 + float3(7.3, 1.9, -4.1)) * 0.29
        + valueNoise3(q * 4.45 + float3(-3.2, 5.4, 8.7)) * 0.15;
    float hProfile = smoothstep(0.0, 0.18, heightFrac) * (1.0 - smoothstep(0.58, 1.0, heightFrac));
    float shape = base * hProfile;
    float threshold = lerp(0.46, 0.16, coverage);
    return max(shape - threshold, 0.0) / max(1.0 - threshold, 0.1);
}

float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.05);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

float4 aether_sky_frag(SkyOut input) : SV_Target {
    float4 camera_and_time = u_sky_camera_and_time;

    float3 rayWorld = mul(s_inv_view_proj, float4(input.vNdc, 0.0, 1.0)).xyz;
    float3 dir = normalize(rayWorld);

    float time = camera_and_time.w;
    float3 zenith = s_sky_zenith_night.rgb;
    float3 horizon = s_sky_horizon_twilight.rgb;
    float nightAmt = s_sky_zenith_night.a;
    float twilightAmt = s_sky_horizon_twilight.a;
    float lunarPhase = s_celestial_params.x;
    float starVis = s_celestial_params.y;
    float weatherDim = s_celestial_params.z;

    float elev = dir.y;
    float upT = saturate(elev);
    float3 col = lerp(horizon, zenith, pow(max(upT, 0.0), 0.58));
    if (elev < 0.0) {
        float3 nadir = zenith * 0.42 + float3(0.02, 0.03, 0.06);
        col = lerp(horizon, nadir, smoothstep(0.0, -0.35, elev));
    }

    float3 sunDir = normalize(s_sun_dir_warmth.xyz);
    float3 moonDir = normalize(s_moon_dir_intensity.xyz);
    float sunHorizonVis = smoothstep(-0.12, 0.06, sunDir.y) * smoothstep(-0.08, 0.02, elev);
    float moonHorizonVis = smoothstep(-0.10, 0.05, moonDir.y) * smoothstep(-0.08, 0.02, elev);

    float sunCos = clamp(dot(dir, sunDir), -1.0, 1.0);
    float scatterBand = pow(max(sunCos, 0.0), 4.0) * smoothstep(0.45, -0.05, elev);
    col += float3(1.0, 0.48, 0.22) * scatterBand * twilightAmt * (1.0 - weatherDim * 0.75) * 0.55;

    float aboveHorizon = smoothstep(-0.03, 0.14, elev);
    if (starVis > 0.01 && aboveHorizon > 0.01) {
        float3 galaxyAxis = normalize(float3(0.44, 0.62, -0.65));
        float bandDist = abs(dot(dir, galaxyAxis));
        float milkyWay = exp(-bandDist * bandDist * 14.0);
        float mwCloud = fbmSky(dir.xz * 4.5 + dir.y * 3.0);
        col += float3(0.14, 0.18, 0.34) * milkyWay * (0.45 + 0.85 * mwCloud) * starVis * aboveHorizon * 0.55;
        float s1 = starLayer(dir, 95.0, time);
        float s2 = starLayer(dir.yzx, 155.0, time * 1.2);
        col += (float3(0.92, 0.93, 1.0) * s1 * 1.15 + float3(0.78, 0.86, 1.0) * s2 * 0.75) * starVis * aboveHorizon;
    }

    // Ringed gas giant ("Aetheris")
    float3 planetDir = normalize(float3(-0.42, 0.52 + 0.06 * sin(time * 0.004), 0.74));
    if (aboveHorizon > 0.01 && dot(dir, planetDir) > 0.985) {
        float pVis = lerp(0.28, 1.0, saturate(nightAmt + twilightAmt * 0.65)) * (1.0 - weatherDim * 0.90) * aboveHorizon;
        float3 pRight = normalize(cross(float3(0.0, 1.0, 0.0), planetDir));
        float3 pUp = normalize(cross(planetDir, pRight));
        float2 pLocal = float2(dot(dir, pRight), dot(dir, pUp));
        float pR = 0.036;
        float pDist = length(pLocal);
        float2 ringUv = float2(pLocal.x * 0.92 + pLocal.y * 0.39, (-pLocal.x * 0.39 + pLocal.y * 0.92) * 3.1);
        float ringD = length(ringUv);
        float ringMask = smoothstep(pR * 1.18, pR * 1.30, ringD) * (1.0 - smoothstep(pR * 2.05, pR * 2.25, ringD));
        float3 ringCol = float3(0.56, 0.86, 0.94) * ringMask * (0.65 + 0.35 * sin(ringD * 220.0)) * 0.65;
        if (pDist < pR) {
            float zSphere = sqrt(max(1.0 - (pDist * pDist) / (pR * pR), 0.0));
            float3 sphereN = normalize(pRight * (pLocal.x / pR) + pUp * (pLocal.y / pR) + planetDir * zSphere);
            float lit = clamp(dot(sphereN, sunDir) * 0.55 + 0.45, 0.14, 1.0);
            float3 planetAlb = lerp(float3(0.26, 0.68, 0.80), float3(0.62, 0.88, 0.94), 0.5 + 0.5 * sin((pLocal.y / pR) * 14.0));
            float3 frontRing = (ringUv.y < 0.0) ? ringCol : float3(0.0, 0.0, 0.0);
            col = lerp(col, planetAlb * lit + frontRing, pVis * 0.92);
        } else {
            col += ringCol * pVis;
        }
    }

    // Sun disk & warm corona
    if (sunHorizonVis > 0.001) {
        float clearSun = (1.0 - weatherDim * 0.88) * sunHorizonVis;
        float sunDisk = smoothstep(0.9980, 0.9993, sunCos);
        float sunHalo = pow(max(sunCos, 0.0), 48.0) * 0.72 + pow(max(sunCos, 0.0), 8.0) * 0.22;
        float3 sunCoreCol = lerp(float3(1.0, 0.62, 0.30), float3(1.0, 0.97, 0.86), smoothstep(0.0, 0.25, sunDir.y));
        col += float3(1.0, 0.78, 0.45) * sunHalo * clearSun * 0.65;
        col = lerp(col, sunCoreCol * 1.15, sunDisk * clearSun);
    }

    // Moon disk
    if (moonHorizonVis > 0.001) {
        float clearMoon = (1.0 - weatherDim * 0.86) * moonHorizonVis;
        float mCos = clamp(dot(dir, moonDir), -1.0, 1.0);
        float mHalo = pow(max(mCos, 0.0), 56.0) * 0.35 + pow(max(mCos, 0.0), 12.0) * 0.12;
        col += float3(0.60, 0.76, 1.0) * mHalo * clearMoon;
        float3 mRight = normalize(cross(float3(0.0, 1.0, 0.0), moonDir));
        float3 mUp = normalize(cross(moonDir, mRight));
        float2 mLocal = float2(dot(dir, mRight), dot(dir, mUp));
        float mR = 0.044;
        float mDist = length(mLocal);
        if (mCos > 0.0 && mDist < mR) {
            float edge = 1.0 - smoothstep(mR * 0.88, mR, mDist);
            float zM = sqrt(max(1.0 - (mDist * mDist) / (mR * mR), 0.0));
            float3 sphereN = normalize(float3(mLocal.x / mR, mLocal.y / mR, zM));
            float phaseAng = lunarPhase * 6.2831853;
            float3 phaseLight = normalize(float3(sin(phaseAng), 0.18, -cos(phaseAng)));
            float litPhase = smoothstep(-0.18, 0.28, dot(sphereN, phaseLight));
            float craters = fbmSky(mLocal * 42.0 + float2(3.1, 7.4));
            float3 moonSurf = lerp(float3(0.68, 0.76, 0.88), float3(0.95, 0.97, 1.0), craters);
            col = lerp(col, moonSurf * lerp(float3(0.10, 0.14, 0.24), float3(1.05, 1.05, 1.05), litPhase), edge * clearMoon);
        }
    }

    // Weather-synced clouds (bits 6..7 of s_flags0.y: 0=OFF, 1=FAST, 2=FANCY)
    uint cloudMode = (s_flags0.y >> 6u) & 3u;
    if (cloudMode > 0u && elev > 0.01) {
        float windBoost = 1.0 + weatherDim * 2.4;
        float projScale = 1.0 / (elev + 0.14);
        float2 camDrift = camera_and_time.xz * 0.00028;
        float2 baseUv = dir.xz * projScale * 1.15 + camDrift + float2(time * 0.011, time * 0.0045) * windBoost;
        float cloudFade = smoothstep(0.01, 0.22, elev);

        float covLo = lerp(0.50, 0.18, weatherDim);
        float covHi = lerp(0.76, 0.56, weatherDim);
        float dayLit = smoothstep(-0.08, 0.22, sunDir.y);
        float3 clearTop = lerp(float3(0.18, 0.23, 0.34), float3(1.0, 0.99, 0.97), dayLit);
        float3 clearBase = lerp(float3(0.09, 0.12, 0.20), float3(0.72, 0.80, 0.90), dayLit);
        clearTop = lerp(clearTop, float3(1.0, 0.68, 0.44), twilightAmt * (1.0 - weatherDim * 0.7) * 0.85);
        clearBase = lerp(clearBase, float3(0.58, 0.34, 0.46), twilightAmt * (1.0 - weatherDim * 0.7) * 0.75);
        float3 litTop = lerp(clearTop, lerp(float3(0.14, 0.16, 0.22), float3(0.54, 0.58, 0.65), dayLit), weatherDim);
        float3 shadowBase = lerp(clearBase, lerp(float3(0.05, 0.06, 0.10), float3(0.24, 0.27, 0.34), dayLit), weatherDim);

        if (cloudMode == 1u) {
            float n = fbmSky(baseUv);
            float cover = smoothstep(covLo, covHi, n);
            float puffShade = smoothstep(covLo, covHi + 0.12, n);
            float3 cCol = lerp(shadowBase, litTop, 0.35 + 0.65 * puffShade);
            col = lerp(col, cCol, cover * cloudFade * lerp(0.78, 0.92, weatherDim));
        } else if (elev > 0.02) {
            float slabBase = 240.0;
            float slabTop = lerp(400.0, 470.0, weatherDim);
            float slabThick = slabTop - slabBase;
            float invElev = 1.0 / max(elev, 0.055);
            float tStart = min(slabBase * invElev, 2600.0);
            float tEnd = min(slabTop * invElev, 3800.0);
            float stepLen = max(tEnd - tStart, 1.0) / 14.0;
            float ign = frac(52.9829189 * frac(dot(input.position.xy, float2(0.06711056, 0.00583715))));
            float t = tStart + ign * stepLen;

            float3 camOrig = float3(camera_and_time.x, 0.0, camera_and_time.z);
            float coverage = lerp(0.36, 0.86, weatherDim);
            float phase = lerp(hgPhase(sunCos, 0.62), hgPhase(sunCos, -0.18), 0.35);
            float3 lightDir = (sunDir.y > -0.05) ? sunDir : moonDir;
            float3 sunTint = lerp(
                float3(0.42, 0.54, 0.76),
                lerp(float3(1.0, 0.66, 0.38), float3(1.0, 0.98, 0.94), smoothstep(0.0, 0.28, sunDir.y)),
                dayLit
            );
            float3 accumLight = float3(0.0, 0.0, 0.0);
            float transmittance = 1.0;
            for (int i = 0; i < 14; ++i) {
                float3 samplePos = camOrig + dir * t;
                float hFrac = saturate((samplePos.y - slabBase) / slabThick);
                float dens = cloudDensity3D(samplePos, hFrac, coverage, time, windBoost);
                if (dens > 0.006) {
                    float lightOpt = cloudDensity3D(samplePos + lightDir * (slabThick * 0.28), saturate(hFrac + 0.22), coverage, time, windBoost) * slabThick * 0.004;
                    float beer = exp(-lightOpt * lerp(1.35, 2.05, weatherDim));
                    float lightEnergy = beer * (0.65 + phase * 1.45 * (1.0 - weatherDim * 0.65));
                    float3 ambient = lerp(shadowBase, litTop * 0.72, smoothstep(0.0, 0.85, hFrac));
                    float3 scatterCol = ambient * 0.65 + sunTint * lightEnergy * lerp(1.25, 0.72, weatherDim);
                    float stepTrans = exp(-dens * stepLen * lerp(0.011, 0.015, weatherDim));
                    accumLight += transmittance * scatterCol * (1.0 - stepTrans);
                    transmittance *= stepTrans;
                    if (transmittance < 0.02) break;
                }
                t += stepLen;
            }
            float volFade = smoothstep(0.02, 0.18, elev);
            col = lerp(col, col * transmittance + accumLight, volFade);
        }
    }

    return float4(saturate(col), 1.0);
}
