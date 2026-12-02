// near and far depth per tile, depth at the tile corner

#include "Common/FrameBuffer.hlsli"

#ifdef REVERSE_Z
Texture2D<float> DepthTex : register(t0);
#else
Texture2D<unorm float> DepthTex : register(t0);
#endif
RWTexture2D<float4> TileDepth : register(u0);

cbuffer TileParams : register(b0)
{
	uint2 RenderSize;
	uint2 TileCount;
	uint TileSize;
	uint3 Pad;
};

static const float TILE_SKY = 1e30;

groupshared float nearest[256];
groupshared float farthest[256];

bool IsSky(float depth)
{
#ifdef REVERSE_Z
	return depth <= 0.0;
#else
	return depth >= 1.0;
#endif
}

float LinearizeDepth(float depth)
{
	return FrameBuffer::CameraProj[2][3] / (depth - FrameBuffer::CameraProj[2][2]);
}

[numthreads(16, 16, 1)] void main(uint3 group : SV_GroupID, uint3 thread : SV_GroupThreadID, uint index : SV_GroupIndex) {
	uint step = TileSize / 16;
	float nearZ = TILE_SKY;
	float farZ = 0.0;
	for (uint y = 0; y < step; ++y) {
		for (uint x = 0; x < step; ++x) {
			uint2 pixel = group.xy * TileSize + thread.xy * step + uint2(x, y);
			if (all(pixel < RenderSize)) {
				float depth = DepthTex.Load(int3(pixel, 0));
				if (IsSky(depth)) {
					farZ = TILE_SKY;
				} else {
					float z = LinearizeDepth(depth);
					nearZ = min(nearZ, z);
					farZ = max(farZ, z);
				}
			}
		}
	}
	nearest[index] = nearZ;
	farthest[index] = farZ;
	GroupMemoryBarrierWithGroupSync();

	[unroll] for (uint stride = 128; stride > 0; stride >>= 1)
	{
		if (index < stride) {
			nearest[index] = min(nearest[index], nearest[index + stride]);
			farthest[index] = max(farthest[index], farthest[index + stride]);
		}
		GroupMemoryBarrierWithGroupSync();
	}

	if (index == 0 && all(group.xy <= TileCount)) {
		float cornerDepth = DepthTex.Load(int3(min(group.xy * TileSize, RenderSize - 1), 0));
		float corner = IsSky(cornerDepth) ? 0.0 : LinearizeDepth(cornerDepth);
		TileDepth[group.xy] = float4(nearest[0], farthest[0], corner, 0.0);
	}
}
