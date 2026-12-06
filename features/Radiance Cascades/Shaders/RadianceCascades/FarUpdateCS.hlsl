// Exterior far layer: one ambient cube of incoming radiance per cell of a coarse grid laid over
// Skylighting's probe volume (half or quarter of its resolution per axis).
//
// Each face d holds the radiance arriving from around d:
//   sky    = sky visibility toward d (Skylighting's probe) * the game's directional ambient toward d
//   bounce = the part of d hidden from the sky * sunlit surface radiance near the cell
// The blocked share sees nearby surfaces, taken as sunlit ground of the given albedo where the
// sun reaches the cell's neighbourhood.
//
// The grid is rebuilt every frame from the current Skylighting state, so it needs no history and
// follows the volume as it scrolls. Faces are stacked along z: face f of cell (x, y, z) lives at
// texel (x, y, z + f * FarDims.z), in the order +X -X +Y -Y +Z -Z.

#include "Common/ColorManagement.hlsli"
#include "Common/Spherical Harmonics/SphericalHarmonics.hlsli"
#include "RadianceCascades/Common.hlsli"

Texture3D<float4> SkyProbes : register(t0);         // Skylighting probe array (sky visibility, sh2)
Texture3D<float> SunVisibilityProbes : register(t1);  // Skylighting shadow visibility, 1 = sunlit

RWTexture3D<float3> OutFar : register(u0);

static const uint3 kSkyDims = uint3(256, 256, 128);  // Mirrors Skylighting::ARRAY_DIM.

[numthreads(4, 4, 4)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid >= FarDims))
		return;

	// The 2x2x2 Skylighting cells at the centre of this far cell's footprint.
	const uint div = kSkyDims.x / FarDims.x;
	const int3 base = (int3)(dtid * div + div / 2) - 1;

	sh2 sky = 0;
	float sun = 0;
	[unroll] for (uint k = 0; k < 8; ++k)
	{
		int3 cellID = clamp(base + int3(k & 1, (k >> 1) & 1, k >> 2), 0, (int3)kSkyDims - 1);
		uint3 texID = (cellID + SharedData::skylightingSettings.ArrayOrigin.xyz) % kSkyDims;
		sky += SkyProbes[texID];
		sun += SunVisibilityProbes[texID];
	}
	sky *= 0.125;
	sun *= 0.125;

	// Radiance of a sunlit horizontal surface of albedo FarBounce, worked out in the game's own
	// lighting space (no 1/pi: the game's diffuse is albedo * light * cos) and then converted,
	// so it lands on the same scale as the lit scene the near layer samples.
	const float3 bounce = ColorManagement::SceneToLinear(
		SharedData::DirLightColor.rgb * SharedData::linearLightingSettings.directionalLightMult *
		saturate(SharedData::DirLightDirection.z) * sun * FarBounce);

	static const float3 kFaces[6] = { float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1) };
	[unroll] for (uint f = 0; f < 6; ++f)
	{
		const float3 d = kFaces[f];
		float vis = saturate(SphericalHarmonics::FuncProductIntegral(sky, SphericalHarmonics::EvaluateCosineLobe(d)) * Math::INV_PI);
		float3 skyRadiance = ColorManagement::SceneToLinear(Color::Ambient(max(0, SharedData::GetAmbient(d))));
		OutFar[uint3(dtid.xy, dtid.z + f * FarDims.z)] = vis * skyRadiance * FarSky + (1.0 - vis) * bounce;
	}
}
