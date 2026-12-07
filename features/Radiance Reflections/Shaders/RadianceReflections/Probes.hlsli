// Radiance Cascades' world probes read along a reflection direction. They stand in for the cubemap
// where the screen ray has nothing to show (a miss, an off-screen or untrusted hit, or a surface too
// rough to trace): unlike the cubemap they are local, lit by the GI and occluded, so a covered
// walkway does not reflect open sky. Each probe is an ambient cube, already a wide lobe, which suits
// the rough and missed directions it serves.
//
// Interior layer: the world cache's camera-following clipmap (run indoors and out). rgb is radiance
// premultiplied by a, the share of the direction its rays found surfaces for. Outdoors the far layer
// fills the rest when it carries the sky (FarSky > 0); otherwise the rest stays with the cubemap.
// Mirrors InteriorRadiance in RadianceCascades/CascadeCS.hlsl and FarLightMS in
// RadianceCascades/FarLayer.hlsli, and the constants they use.

#ifndef RR_PROBES_HLSLI
#define RR_PROBES_HLSLI

#include "Common/ColorManagement.hlsli"
#include "RadianceReflections/Common.hlsli"

Texture3D<float4> InteriorPX : register(t4);
Texture3D<float4> InteriorNX : register(t5);
Texture3D<float4> InteriorPY : register(t6);
Texture3D<float4> InteriorNY : register(t7);
Texture3D<float4> InteriorPZ : register(t8);
Texture3D<float4> InteriorNZ : register(t9);
Texture3D<float> InteriorValidity : register(t10);
Texture3D<float3> FarRadiance : register(t11);  // six ambient-cube faces stacked along z
Texture2D<float4> RcLight : register(t12);  // RC's full-res composite: rgb irradiance / pi (linear), a AO
SamplerState samplerLinearWrap : register(s2);

static const uint kProbeInterior = 1;
static const uint kProbeFar = 2;
static const uint kProbeRcLight = 4;

static const uint kInteriorProbeDim = 32;        // Mirrors kProbeDim in RadianceCascades/Interior.hlsli.
static const float kInteriorProbeSpacing = 64.0;  // Mirrors kProbeSpacing there.
static const float3 kSkyVolumeSize = 10000.0 * float3(1, 1, 0.5);  // Mirrors Skylighting::ARRAY_SIZE.
static const float kFarFadeMargin = 0.05;                          // Mirrors Skylighting::FADE_MARGIN.

// Interior-layer radiance along dWS (rgb, premultiplied) and the share it covers (a), read half a
// probe spacing in front of the surface so walls do not pull in probes from their far side.
float4 InteriorProbeLight(float3 positionWS, float3 nWS, float3 dWS)
{
	const float3 offsetWS = positionWS + nWS * kInteriorProbeSpacing * 0.5;
	const float3 d = abs(offsetWS);
	const float halfSpan = kInteriorProbeSpacing * kInteriorProbeDim * 0.5;
	const float fade = saturate((halfSpan - 2.0 * kInteriorProbeSpacing - max(d.x, max(d.y, d.z))) / (2.0 * kInteriorProbeSpacing));
	if (fade <= 0)
		return 0;

	const float3 uvw = (offsetWS + FrameBuffer::CameraPosAdjust.xyz) / (kInteriorProbeSpacing * kInteriorProbeDim);
	const float3 w = dWS * dWS;
	float4 L = w.x * (dWS.x >= 0 ? InteriorPX.SampleLevel(samplerLinearWrap, uvw, 0) : InteriorNX.SampleLevel(samplerLinearWrap, uvw, 0));
	L += w.y * (dWS.y >= 0 ? InteriorPY.SampleLevel(samplerLinearWrap, uvw, 0) : InteriorNY.SampleLevel(samplerLinearWrap, uvw, 0));
	L += w.z * (dWS.z >= 0 ? InteriorPZ.SampleLevel(samplerLinearWrap, uvw, 0) : InteriorNZ.SampleLevel(samplerLinearWrap, uvw, 0));
	L *= fade / max(InteriorValidity.SampleLevel(samplerLinearWrap, uvw, 0), 0.125);
	return float4(L.rgb * InteriorStrength, saturate(L.a));
}

float3 SampleFarFace(float3 uvw, uint face)
{
	const float z = clamp(uvw.z * FarDims.z, 0.5, FarDims.z - 0.5) + face * FarDims.z;
	return FarRadiance.SampleLevel(samplerLinearClamp, float3(uvw.xy, z / (6.0 * FarDims.z)), 0);
}

// Far-layer radiance along dWS, sky included past the volume's edge.
float3 FarProbeLight(float3 positionWS, float3 nWS, float3 dWS)
{
	const float3 cell = kSkyVolumeSize / FarDims;
	const float3 uvw = (positionWS + nWS * cell * 0.5 - SharedData::skylightingSettings.PosOffset.xyz) / kSkyVolumeSize + 0.5;
	const float3 edge = min(uvw, 1 - uvw);
	const float fade = saturate(min(edge.x, min(edge.y, edge.z)) / kFarFadeMargin);
	float3 L = 0;
	[branch] if (fade > 0)
	{
		const float3 w = dWS * dWS;
		L = w.x * SampleFarFace(uvw, dWS.x >= 0 ? 0 : 1);
		L += w.y * SampleFarFace(uvw, dWS.y >= 0 ? 2 : 3);
		L += w.z * SampleFarFace(uvw, dWS.z >= 0 ? 4 : 5);
		L *= fade;
	}
	if (fade < 1)
		L += (1 - fade) * FarSky * ColorManagement::SceneToLinear(Color::Ambient(max(0, SharedData::GetAmbient(dWS))));
	return L;
}

static const uint kMarchSteps = 8;
static const float kMarchStep = 96.0;  // 1.5 probe spacings: the filtered validity spans two, so a wall is not stepped over
static const float kMarchSolid = 0.5;  // filtered validity below this is inside geometry

// How far along dWS from positionWS the interior clipmap stays open, up to maxDist: the ray steps
// through the probe validity and stops at the last sample before one inside geometry or past the
// clipmap's fade. Reading the probes there instead of at the surface gives the fallback parallax:
// a probe beside the wall the ray is heading for sees that wall up close, where one at the surface
// averages it with everything else in that direction.
float ProbeOpenDistance(float3 positionWS, float3 nWS, float3 dWS, float maxDist)
{
	const float3 startWS = positionWS + nWS * kInteriorProbeSpacing * 0.5;
	const float halfSpan = kInteriorProbeSpacing * kInteriorProbeDim * 0.5 - 2.0 * kInteriorProbeSpacing;
	// The stop lands between the last open sample and the first solid one, where the filtered
	// validity crosses kMarchSolid, so it slides with the camera instead of jumping a whole step.
	float open = 0;
	float prevValidity = 1;
	[loop] for (uint i = 1; i <= kMarchSteps; ++i)
	{
		const float t = min(i * kMarchStep, maxDist);
		const float3 q = startWS + dWS * t;
		const float3 d = abs(q);
		if (max(d.x, max(d.y, d.z)) > halfSpan)
			break;
		const float3 uvw = (q + FrameBuffer::CameraPosAdjust.xyz) / (kInteriorProbeSpacing * kInteriorProbeDim);
		const float v = InteriorValidity.SampleLevel(samplerLinearWrap, uvw, 0);
		if (v < kMarchSolid) {
			open += (t - open) * saturate((prevValidity - kMarchSolid) / max(prevValidity - v, 1e-3));
			break;
		}
		open = t;
		prevValidity = v;
		if (t >= maxDist)
			break;
	}
	return open;
}

// World-probe light reflected along view-space direction R at view-space position P with normal N:
// rgb radiance premultiplied by a, the share of the direction the probes cover. The rest is left
// to the cubemap. With march, the probes are read where the ray stays open (ProbeOpenDistance)
// rather than at the surface; rough surfaces skip it, their wide lobe gains nothing from parallax.
float4 ProbeReflection(float3 P, float3 N, float3 R, bool march)
{
	if (ProbeFlags == 0)
		return 0;
	float3 positionWS = FrameBuffer::ViewToWorld(P);
	const float3 nWS = normalize(FrameBuffer::ViewToWorld(N, false));
	const float3 dWS = normalize(FrameBuffer::ViewToWorld(R, false));
	[branch] if (march && (ProbeFlags & kProbeInterior))
		positionWS += dWS * ProbeOpenDistance(positionWS, nWS, dWS, MaxDistance);
	float4 L = 0;
	[branch] if (ProbeFlags & kProbeInterior)
		L = InteriorProbeLight(positionWS, nWS, dWS);
	[branch] if ((ProbeFlags & kProbeFar) && L.a < 1)
	{
		L.rgb += (1 - L.a) * FarProbeLight(positionWS, nWS, dWS);
		L.a = 1;
	}
	return L;
}

// Rough reflection from Radiance Cascades' resolved GI at work uv: rgb the bounced light (irradiance
// over pi is the radiance of a uniform hemisphere, which is what a lobe this wide sees), a the weight
// left for the cubemap, RC's AO, the way RC scales the game's ambient for diffuse. Stable where the
// world probes are not: RC's screen cascades and temporal resolve carry it, while the probes' surface
// cache ages out whatever has left the screen.
float4 RcRoughReflection(float2 uv)
{
	const float4 rc = RcLight.SampleLevel(samplerLinearClamp, uv * FullUVScale, 0);
	return float4(max(rc.rgb, 0), saturate(rc.a));
}

#endif
