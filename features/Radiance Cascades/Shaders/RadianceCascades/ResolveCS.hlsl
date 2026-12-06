// Turns cascade 0 into per-pixel irradiance and AO on the half-resolution grid, then blends with
// last frame's result (reprojected) so the per-frame probe jitter averages out.

#include "RadianceCascades/Common.hlsli"

Texture2D<float4> DepthNormal : register(t0);
Texture2D<float4> Cascade0 : register(t1);
Texture2D<float4> History : register(t2);
Texture2D<float2> MotionVectors : register(t3);  // full resolution, uv units
Texture2D<float4> PrevDepthNormal : register(t4);

RWTexture2D<float4> OutIrradianceAO : register(u0);

// The bitmask weights hidden elevation uniformly in cos(theta); averaging cos over that gives 1/2,
// so a surface enclosed by uniform radiance L gathers L/2. Doubling returns irradiance / pi,
// the quantity the diffuse composite multiplies by albedo.
static const float kCosineNormalisation = 2.0;

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid.xy >= WorkSize))
		return;

	const float viewZ = DepthNormal[dtid.xy].x;
	if (viewZ <= SharedData::CameraData.y || viewZ > 1e6) {
		OutIrradianceAO[dtid.xy] = float4(0, 0, 0, 1);
		return;
	}

	const uint tile = TileSize;
	const uint dirCount = tile * tile;
	const float2 jitterOffset = (ProbeJitter - 0.5) * ProbeSpacing;
	float2 grid = (dtid.xy + 0.5 - jitterOffset) / ProbeSpacing - 0.5;
	int2 base = (int2)floor(grid);
	float2 f = grid - base;
	int2 probes = (int2)ceil((float2)WorkSize / ProbeSpacing);

	float4 acc = 0;
	float wsum = 0;
	[unroll] for (uint k = 0; k < 4; ++k)
	{
		int2 p = clamp(base + int2(k & 1, k >> 1), 0, probes - 1);
		float w = ((k & 1) ? f.x : 1 - f.x) * ((k >> 1) ? f.y : 1 - f.y);
		uint2 probePixel = (uint2)clamp(ProbeCentre((uint2)p, ProbeSpacing), 0.5, (float2)WorkSize - 0.5);
		float probeZ = DepthNormal[probePixel].x;
		w *= exp(-abs(probeZ - viewZ) / max(viewZ * 0.05, 1.0));

		float4 sum = 0;
		for (uint j = 0; j < dirCount; ++j)
			sum += Cascade0[ProbeTexel((uint2)p, j, tile)];
		acc += w * sum / dirCount;
		wsum += w;
	}
	acc /= max(wsum, 1e-4);
	float4 current = float4(acc.rgb * kCosineNormalisation * Strength, saturate(acc.a));

	// Temporal blend: reproject with the engine's motion vectors, reject on depth change.
	float2 uv = (dtid.xy + 0.5) * RcpWorkSize;
	float2 prevUV = uv + MotionVectors.SampleLevel(samplerPointClamp, uv * FullUVScale, 0);
	float weight = HistoryWeight;
	if (any(prevUV < 0) || any(prevUV > 1))
		weight = 0;
	else {
		float prevZ = PrevDepthNormal[(uint2)(prevUV * WorkSize)].x;
		weight *= saturate(1.0 - abs(prevZ - viewZ) / max(viewZ * 0.05, 1.0));
	}
	float4 history = History[min((uint2)(prevUV * WorkSize), WorkSize - 1)];
	OutIrradianceAO[dtid.xy] = lerp(current, history, weight);
}
