// Interior layer, step 1: drop a sixteenth of this frame's work pixels (a rotating 4x4 pattern)
// into the world-space surface cache. Each pixel adds its lit radiance to the cell holding it at
// every cache level, inserting the cell into that level's hash table if it is new.

#include "Common/FrameBuffer.hlsli"
#include "RadianceCascades/Common.hlsli"
#include "RadianceCascades/Interior.hlsli"

Texture2D<float4> DepthNormal : register(t0);
Texture2D<float4> Radiance : register(t1);

RWStructuredBuffer<uint> CacheKeys : register(u0);
RWStructuredBuffer<CacheAccum> CacheAccums : register(u1);

// Linear luminance a single pixel may add (bright lights stay bright, fireflies stop dominating).
static const float kMaxInjectLuminance = 8.0;

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID) {
	const uint2 cellPick = uint2(FrameIndex & 3, (FrameIndex >> 2) & 3);
	const uint2 pixel = dtid.xy * 4 + cellPick;
	if (any(pixel >= WorkSize))
		return;

	const float viewZ = DepthNormal[pixel].x;
	if (viewZ <= SharedData::CameraData.y || viewZ > 1e6)
		return;

	const float3 posWS = FrameBuffer::ViewToWorld(WorkToViewPosition(pixel + 0.5, viewZ)) + FrameBuffer::CameraPosAdjust.xyz;
	float3 L = Radiance.Load(int3(pixel, 0)).rgb;
	const float lum = dot(L, float3(0.2126, 0.7152, 0.0722));
	L *= kMaxInjectLuminance / max(lum, kMaxInjectLuminance);
	const uint3 fixedL = (uint3)(L * kCacheFixedScale);

	[unroll] for (uint level = 0; level < kCacheLevels; ++level)
	{
		const uint key = CacheKey((int3)floor(posWS / kCacheCellSize[level]));
		uint slot = CacheHash(key);
		[loop] for (uint i = 0; i < kCacheMaxProbe; ++i, slot = (slot + 1) & (kCacheSlots - 1))
		{
			const uint index = level * kCacheSlots + slot;
			uint previous;
			InterlockedCompareExchange(CacheKeys[index], 0u, key, previous);
			if (previous == 0u || previous == key) {
				InterlockedAdd(CacheAccums[index].r, fixedL.r);
				InterlockedAdd(CacheAccums[index].g, fixedL.g);
				InterlockedAdd(CacheAccums[index].b, fixedL.b);
				InterlockedAdd(CacheAccums[index].count, 1u);
				break;
			}
		}
	}
}
