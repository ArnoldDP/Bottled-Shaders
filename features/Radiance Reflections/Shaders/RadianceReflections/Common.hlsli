// Shared constants and helpers for Radiance Reflections. Tracing runs on a half-resolution grid
// ("work pixels"); the upsample brings the result back to full resolution for the composite.

#ifndef RR_COMMON_HLSLI
#define RR_COMMON_HLSLI

#include "Common/Math.hlsli"
#include "Common/FrameBuffer.hlsli"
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
	uint PrevSceneValid;      // 1 when last frame's composited scene was captured (CaptureCS)

	float HistoryWeight;  // share of last frame kept by the temporal pass, 0 = denoiser's temporal step off
	uint FrameIndex;
	uint SpatialStep;     // pixel step of this a-trous pass
	uint ProbeFlags;      // Radiance Cascades world probes bound: 1 interior layer, 2 far layer (Probes.hlsli)

	uint3 FarDims;           // far layer cells per axis
	float FarSky;            // sky weight in the far layer
	float InteriorStrength;  // multiplier on interior-layer light, as Radiance Cascades applies it
	float3 _pad1;
};

SamplerState samplerPointClamp : register(s0);
SamplerState samplerLinearClamp : register(s1);

// Work-grid uv to the uv of the (possibly larger) allocated texture.
float2 WorkToTexUV(float2 uv)
{
	return uv * (float2)WorkSize * RcpTextureSize;
}

// Work uv of camera-relative view position p on last frame's screen.
float2 ViewToPrevUV(float3 p)
{
	const float3 prevWS = FrameBuffer::ViewToWorld(p) + FrameBuffer::CameraPosAdjust.xyz - FrameBuffer::CameraPreviousPosAdjust.xyz;
	const float4 clip = mul(FrameBuffer::CameraPreviousViewProjUnjittered, float4(prevWS, 1));
	return clip.xy / clip.w * float2(0.5, -0.5) + 0.5;
}

// How far a glossy reflection has spread at this pixel, 0 (at contact: keep it sharp) to 1 (as
// wide as its roughness allows): the reflection cone's footprint on screen, in work pixels, over
// three pixels. hitT 0 means no hit, which counts as fully spread.
float ContactSpread(float hitT, float roughness, float viewZ)
{
	if (hitT <= 0)
		return 1;
	const float footprint = hitT * roughness * roughness * WorkSize.y / (abs(NDCToViewMul.y) * max(viewZ, 1.0));
	return saturate(footprint / 3.0);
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
