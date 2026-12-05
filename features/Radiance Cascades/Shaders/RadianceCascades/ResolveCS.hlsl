// Turns cascade 0 into per-pixel irradiance and AO on the half-resolution grid.
// Each pixel blends its four nearest cascade-0 probes, weighted by depth similarity.

#include "RadianceCascades/Common.hlsli"

Texture2D<float4> DepthNormal : register(t0);
Texture2D<float4> Cascade0 : register(t1);

RWTexture2D<float4> OutIrradianceAO : register(u0);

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
	float2 grid = (dtid.xy + 0.5) / ProbeSpacing - 0.5;
	int2 base = (int2)floor(grid);
	float2 f = grid - base;
	int2 probes = (int2)ceil((float2)WorkSize / ProbeSpacing);

	float4 acc = 0;
	float wsum = 0;
	[unroll] for (uint k = 0; k < 4; ++k)
	{
		int2 p = clamp(base + int2(k & 1, k >> 1), 0, probes - 1);
		float w = ((k & 1) ? f.x : 1 - f.x) * ((k >> 1) ? f.y : 1 - f.y);
		float probeZ = DepthNormal[min((uint2)((p + 0.5) * ProbeSpacing), WorkSize - 1)].x;
		w *= exp(-abs(probeZ - viewZ) / max(viewZ * 0.05, 1.0));

		float4 sum = 0;
		for (uint j = 0; j < dirCount; ++j)
			sum += Cascade0[ProbeTexel((uint2)p, j, tile)];
		acc += w * sum / dirCount;
		wsum += w;
	}
	acc /= max(wsum, 1e-4);

	OutIrradianceAO[dtid.xy] = float4(acc.rgb * Strength, saturate(acc.a));
}
