// Soft lens (diffusion mist + halation), ported from PENIS ENB enblens.fx.
// Both are computed on the HDR scene before tonemapping and ADDED as light.
//
//  MIST      normalised multi-scale blur of the whole scene (no threshold), sky can be
//            masked out as a source by depth.
//  HALATION  highlights a set number of stops above the scene log-average, blurred
//            tightly and tinted red-orange.
// Mist rides in rgb and halation in alpha of one shared five-level chain.
// Unlike ENB's square 1024 chain, these levels keep the screen's aspect ratio, so
// the upsample tent needs no aspect correction.

#include "PostProcessing/Arnold/arnold.hlsli"

Texture2D<float4> TexColor : register(t0);  // scene (full res) or the previous level
Texture2D<float4> TexLarge : register(t1);  // larger level for the combine pass
Texture2D<float> TexMeter : register(t2);   // 32x32 log-luma blocks, or 1x1 scene average
Texture2D<float4> TexLens : register(t3);   // combined result for the composite

cbuffer SoftLensCB : register(b1)
{
	float4 Mist;       // intensity (already x lens amount), radius, sky mask, sky cutoff (millionths)
	float4 MistTint;   // rgb, enable
	float4 Halation;   // intensity, radius, threshold (stops), cap (stops)
	float4 HaloTint;   // rgb, enable
	float4 PassParams;       // source texel size (xy, texture UV), small level index (<0 = running sum), large level index
};

static const float3 HALATION_SOURCE = float3(0.55, 0.40, 0.05);

float2 LevelWeights(float level)
{
	float2 r = max(float2(Mist.y, Halation.y), 0.01);
	float2 r2 = r * r;
	float2 sum = 1.0 + r + r2 + r2 * r + r2 * r2;
	return pow(r, level) / sum;
}

float SkyMask(float2 viewUV)
{
	return step(1.0 - Mist.w * 0.000001, RawDepth(viewUV));
}

float SoftThreshold(float value, float threshold)
{
	float knee = threshold * 0.5;
	float soft = clamp(value - threshold + knee, 0.0, 2.0 * knee);
	soft = soft * soft / max(4.0 * knee, 1e-9);
	return max(soft, value - threshold);
}

// metering 1: mean log2 luminance of each of 32x32 screen blocks (8x8 taps per block)
float4 PS_MeterBlocks(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 blockUV = input.Position.xy / 32.0;  // centre of this block, in view UV
	float sum = 0.0;
	[loop] for (int y = 0; y < 8; y++) {
		[unroll] for (int x = 0; x < 8; x++) {
			float2 offs = ((float2(x, y) + 0.5) / 8.0 - 0.5) / 32.0;
			float3 c = TexColor.SampleLevel(SampLinear, TexUV(blockUV + offs), 0.0).xyz;
			sum += log2(max(dot(c, LUMA709), 1e-7));
		}
	}
	return float4(sum / 64.0, 0.0, 0.0, 1.0);
}

// metering 2: 32x32 -> 1x1 scene log-average
float4 PS_MeterGlobal(FullscreenTriangleVSOutput input) : SV_Target
{
	float sum = 0.0;
	[loop] for (int y = 0; y < 32; y++)
		[unroll] for (int x = 0; x < 32; x++)
			sum += TexMeter.Load(int3(x, y, 0));
	float avg = clamp(exp2(sum / 1024.0), 1e-6, 16384.0);
	return float4(avg, avg, avg, 1.0);
}

// prefilter, full res -> level 0 (quarter res): rgb = karis-weighted scene with sky
// masked for mist, a = halation source above its threshold
float4 PS_Prefilter(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float2 uv = TexUV(viewUV);
	float avg = max(TexMeter.Load(int3(0, 0, 0)), 1e-6);
	float2 t = PassParams.xy;       // one full-res texel (texture UV)
	float2 vt = ViewSize.zw;  // one level-0 texel in view UV

	float2 offs[4] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };
	float3 c[4];
	float w[4];
	float m[4];
	float norm = 0.18 / avg;
	float wsum = 0.0;
	[unroll] for (int i = 0; i < 4; i++) {
		c[i] = max(TexColor.SampleLevel(SampLinear, uv + offs[i] * t, 0.0).xyz, 0.0);
		w[i] = 1.0 / (1.0 + dot(c[i], LUMA709) * norm);
		m[i] = 1.0 - Mist.z * SkyMask(viewUV + offs[i] * 0.25 * vt);
		wsum += w[i];
	}

	float3 full = (c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + c[3] * w[3]) / wsum;

	float4 res;
	res.xyz = (c[0] * w[0] * m[0] + c[1] * w[1] * m[1] + c[2] * w[2] * m[2] + c[3] * w[3] * m[3]) / wsum;

	float threshold = avg * exp2(Halation.z);
	float source = min(dot(full, HALATION_SOURCE), threshold * exp2(Halation.w));
	res.w = SoftThreshold(source, threshold);
	return clamp(res, 0.0, 16384.0);
}

// downsample by 2: four bilinear taps one source texel out (4x4 box)
float4 PS_Downsample(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 uv = TexUV(ViewUV(input.Position));
	float2 t = PassParams.xy;
	float4 res = TexColor.SampleLevel(SampLinear, uv + t * float2(-1, -1), 0.0);
	res += TexColor.SampleLevel(SampLinear, uv + t * float2(1, -1), 0.0);
	res += TexColor.SampleLevel(SampLinear, uv + t * float2(-1, 1), 0.0);
	res += TexColor.SampleLevel(SampLinear, uv + t * float2(1, 1), 0.0);
	return clamp(res * 0.25, 0.0, 16384.0);
}

// 3x3 tent upsample of the smaller level plus the larger level scaled by its weight
float4 PS_UpsampleCombine(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 uv = TexUV(ViewUV(input.Position));
	float2 t = PassParams.xy;

	float4 sum = 0.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(-1, -1), 0.0) * 1.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(0, -1), 0.0) * 2.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(1, -1), 0.0) * 1.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(-1, 0), 0.0) * 2.0;
	sum += TexColor.SampleLevel(SampLinear, uv, 0.0) * 4.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(1, 0), 0.0) * 2.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(-1, 1), 0.0) * 1.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(0, 1), 0.0) * 2.0;
	sum += TexColor.SampleLevel(SampLinear, uv + t * float2(1, 1), 0.0) * 1.0;
	sum /= 16.0;

	if (PassParams.z >= 0.0) {
		float2 ws = LevelWeights(PassParams.z);
		sum.xyz *= ws.x;
		sum.w *= ws.y;
	}

	float4 large = TexLarge.SampleLevel(SampLinear, uv, 0.0);
	float2 wl = LevelWeights(PassParams.w);
	float4 res;
	res.xyz = sum.xyz + large.xyz * wl.x;
	res.w = sum.w + large.w * wl.y;
	return clamp(res, 0.0, 16384.0);
}

// final: scene + mist + halation, before tonemapping
float4 PS_Composite(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 uv = TexUV(ViewUV(input.Position));
	float4 color = TexColor[uint2(input.Position.xy)];
	float4 blurred = TexLens.SampleLevel(SampLinear, uv, 0.0);

	float3 lens = 0.0;
	if (MistTint.w > 0.5)
		lens += blurred.xyz * MistTint.rgb * Mist.x;
	if (HaloTint.w > 0.5)
		lens += blurred.w * HaloTint.rgb * Halation.x;

	color.rgb += clamp(lens, 0.0, 16384.0);
	return color;
}
