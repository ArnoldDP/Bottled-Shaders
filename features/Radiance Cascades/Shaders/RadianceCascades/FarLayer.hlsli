// Lookup of the exterior far layer built by FarUpdateCS. Include after Common.hlsli with
// FarRadiance declared.

#ifndef RC_FAR_LAYER_HLSLI
#define RC_FAR_LAYER_HLSLI

#include "Common/ColorManagement.hlsli"
#include "Common/FrameBuffer.hlsli"

static const float kFarFadeMargin = 0.05;  // Mirrors Skylighting::FADE_MARGIN.

// One face of the far layer at uvw, clamped inside the face so filtering never reads its neighbour.
float3 SampleFarFace(float3 uvw, uint face)
{
	float z = clamp(uvw.z * FarDims.z, 0.5, FarDims.z - 0.5) + face * FarDims.z;
	return FarRadiance.SampleLevel(samplerLinearClamp, float3(uvw.xy, z / (6.0 * FarDims.z)), 0);
}

// Far-layer radiance arriving along dWS at camera-relative world position positionMS on a surface
// with normal nWS. Outside the volume only the sky share remains, unoccluded, as Skylighting itself
// opens to the sky there. The lookup is pushed half a far cell along the normal so it reads the air
// in front of the surface rather than cells behind a wall or under the ground.
float3 FarLightMS(float3 positionMS, float3 nWS, float3 dWS)
{
	const float3 cell = kSkyVolumeSize / FarDims;
	const float3 posMS = positionMS + nWS * cell * 0.5;
	const float3 uvw = (posMS - SharedData::skylightingSettings.PosOffset.xyz) / kSkyVolumeSize + 0.5;
	const float3 edge = min(uvw, 1 - uvw);
	const float fade = saturate(min(edge.x, min(edge.y, edge.z)) / kFarFadeMargin);
	float3 L = 0;
	[branch] if (fade > 0)
	{
		// Ambient cube: each axis contributes the face it points toward, weighted by the direction squared.
		const float3 w = dWS * dWS;
		L = w.x * SampleFarFace(uvw, dWS.x >= 0 ? 0 : 1);
		L += w.y * SampleFarFace(uvw, dWS.y >= 0 ? 2 : 3);
		L += w.z * SampleFarFace(uvw, dWS.z >= 0 ? 4 : 5);
		L *= fade;
	}
	[branch] if (FarSky > 0 && fade < 1)
		L += (1 - fade) * FarSky * ColorManagement::SceneToLinear(Color::Ambient(max(0, SharedData::GetAmbient(dWS))));
	return L;
}

// FarLightMS at view-space position P, normal N and direction.
float3 FarLight(float3 P, float3 N, float3 direction)
{
	return FarLightMS(FrameBuffer::ViewToWorld(P), normalize(FrameBuffer::ViewToWorld(N, false)), normalize(FrameBuffer::ViewToWorld(direction, false)));
}

#endif
