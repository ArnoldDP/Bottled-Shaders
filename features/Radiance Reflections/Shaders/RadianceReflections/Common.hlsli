// Shared constants and helpers for Radiance Reflections. Tracing runs on a half-resolution grid
// ("work pixels"); the upsample brings the result back to full resolution for the composite.

#ifndef RR_COMMON_HLSLI
#define RR_COMMON_HLSLI

#include "Common/Math.hlsli"
#include "Common/SharedData.hlsli"

cbuffer RRPerPass : register(b1)
{
	float2 NDCToViewMul;
	float2 NDCToViewAdd;

	uint2 WorkSize;      // half-resolution grid in use this frame (dynamic resolution applied)
	float2 RcpWorkSize;

	float2 FullUVScale;     // work uv -> uv in the full-resolution engine targets
	float2 RcpTextureSize;  // 1 / allocated size of the work-grid textures; WorkSize may cover only part of them

	float MaxDistance;      // longest reflection ray, game units
	uint StepCount;         // depth samples along a ray before refinement
	float Thickness;        // assumed depth of surfaces seen on screen, game units
	float RoughnessCutoff;  // surfaces rougher than this are not traced

	float EdgeFade;   // share of the screen, from each border, over which hits fade out
	float Strength;           // multiplier on the traced reflection
	float OcclusionStrength;  // how much back-facing hits darken the cubemap, 0..1
	float _pad0;

	float HistoryWeight;  // share of last frame kept by the temporal pass, 0 = denoiser's temporal step off
	uint FrameIndex;
	uint SpatialStep;     // pixel step of this a-trous pass
	float _pad1;
};

SamplerState samplerPointClamp : register(s0);
SamplerState samplerLinearClamp : register(s1);

// Work-grid uv to the uv of the (possibly larger) allocated texture.
float2 WorkToTexUV(float2 uv)
{
	return uv * (float2)WorkSize * RcpTextureSize;
}

float3 UVToViewPosition(float2 uv, float viewZ)
{
	return float3((NDCToViewMul * uv + NDCToViewAdd) * viewZ, viewZ);
}

float2 ViewPositionToUV(float3 p)
{
	return (p.xy / p.z - NDCToViewAdd) / NDCToViewMul;
}

#endif
