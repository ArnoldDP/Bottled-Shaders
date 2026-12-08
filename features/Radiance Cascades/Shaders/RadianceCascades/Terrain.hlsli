// Terrain heightmap and bounce lighting shared by the far layer (FarUpdateCS): Terrain Shadows' heightmap,
// the sun and ambient that light bounce surfaces, and the albedo measured from the screen.
// Include after Common.hlsli with TerrainHeight and AlbedoMap declared and
// TERRAIN_SHADOW_REGISTER defined.

#ifndef RC_TERRAIN_HLSLI
#define RC_TERRAIN_HLSLI

#include "Common/ColorManagement.hlsli"
#include "Common/FrameBuffer.hlsli"
#include "TerrainShadows/TerrainShadows.hlsli"

#if defined(IBL)
#	include "IBL/IBL.hlsli"
#endif
#if defined(PHYSICAL_SKY)
#	include "PhysicalSky/Common.hlsli"
#endif

// Linear albedo off-screen light bounces from: the smoothed screen-wide average (one value everywhere, so rays never pick up per-cell contrast), or Bounce Albedo when not measured.
float3 BounceAlbedoAt(float3 positionMS)
{
	float3 albedo = ColorManagement::SceneToLinear(FarBounce.xxx);
	[branch] if (MeasureAlbedo != 0)
	{
		const float4 screen = AlbedoMap.Load(int3(0, kAlbedoCells, 0));
		if (screen.a > 1e-4)
			albedo = screen.rgb;
	}
	return albedo;
}

// Terrain height at absolute world xy; far below everything outside the heightmap.
float TerrainHeightAt(float2 xyWS)
{
	const float2 uv = TerrainShadows::GetTerrainShadowUV(xyWS);
	if (any(uv <= 0) || any(uv >= 1))
		return -1e9;
	return lerp(TerrainHeightRange.x, TerrainHeightRange.y, TerrainHeight.SampleLevel(samplerLinearClamp, uv, 0));
}

float3 SunLight()
{
	float3 sun = Color::DirectionalLight(SharedData::DirLightColor.rgb);
#if defined(PHYSICAL_SKY)
	[branch] if (SharedData::physSkyData.enabled)
		sun *= PhysSky::SampleDirLightTr(samplerLinearClamp);
#endif
	return sun;
}

float3 SceneAmbient(float3 n, float3 positionMS)
{
	float3 ambient = Color::Ambient(max(0, SharedData::GetAmbient(n)));
#if defined(IBL)
	[branch] if ((EnvFlags & kEnvIBL) != 0 && SharedData::iblSettings.EnableIBL)
		ambient = ImageBasedLighting::GetDiffuseIBL(ambient, -n, positionMS);
#endif
	return ambient;
}

#endif
