#include "Common/BRDF.hlsli"
#include "Common/ColorManagement.hlsli"
#include "Common/FrameBuffer.hlsli"
#include "Common/Math.hlsli"
#include "Common/Random.hlsli"
#include "Common/SharedData.hlsli"
#include "ParticleSim/Common.hlsli"

SamplerState LinearSampler : register(s0);

#if defined(TERRAIN_BLENDING)
Texture2D<float> SceneDepth : register(t0);
#else
Texture2D<SCENE_DEPTH_FORMAT> SceneDepth : register(t0);
#endif
Texture2D<float4> ShadowMaskTexture : register(t1);

#define SampColorSampler LinearSampler

#if defined(SKYLIGHTING)
#	include "Skylighting/Skylighting.hlsli"
#endif

#if defined(IBL)
#	include "IBL/IBL.hlsli"
#endif

#if defined(EXP_HEIGHT_FOG)
#	include "ExponentialHeightFog/ExponentialHeightFog.hlsli"
#endif

#if defined(PHYSICAL_SKY)
#	include "PhysicalSky/Common.hlsli"
#endif

#include "Common/ShadowSampling.hlsli"

#if defined(LIGHT_LIMIT_FIX)
#	include "LightLimitFix/LightLimitFix.hlsli"
#endif

float3 GetSunlight(float3 positionWS)
{
	float3 directional = ShadowSampling::GetDirectionalLighting() * Color::BRDFScale;
#if defined(PHYSICAL_SKY)
	if (SharedData::physSkyData.enabled) {
		directional *= PhysSky::SampleDirLightTr(LinearSampler);
		directional *= PhysSky::GetDirlightTransmittance(positionWS + FrameBuffer::CameraPosAdjust.xyz, LinearSampler, true);
	}
#endif
	return directional;
}

float3 GetSkyAmbient(float3 positionWS, float3 normal)
{
	float3 ambient = ShadowSampling::GetRawAmbientLighting();
	float visibility = 1.0;
#if defined(SKYLIGHTING)
	if (!SharedData::InInterior) {
		sh2 skylightingSH = Skylighting::SampleNoBias(positionWS);
		visibility = Skylighting::EvaluateDiffuse(skylightingSH, normal, Skylighting::GetFadeOutFactor(positionWS));
	}
#endif
	float3 occluded = ColorManagement::SceneColor::ScaleByLinear(ambient, visibility);
#if defined(IBL)
	if (SharedData::iblSettings.EnableIBL)
		occluded = ImageBasedLighting::GetDiffuseIBLOccluded(ambient, ShadowSampling::ImageBasedLightingNormal, visibility, positionWS);
#endif
	return occluded;
}

struct PS_INPUT
{
	float4 Position : SV_POSITION;
	float2 TexCoord : TEXCOORD0;
	nointerpolation float4 Color : COLOR0;
	float3 WorldPosition : POSITION1;
	float4 FogParam : COLOR1;
	nointerpolation uint Type : TEXCOORD1;
	nointerpolation float Seed : TEXCOORD2;
	nointerpolation float Softness : TEXCOORD3;
	float ViewDepth : TEXCOORD4;
	float2 SphereCoord : TEXCOORD5;
	nointerpolation float3 Normal : NORMAL0;
	nointerpolation float4 DecalCenter : TEXCOORD6;
	nointerpolation float3 DecalAxis : TEXCOORD7;
};

float3 GetPointLighting(float3 positionWS, float2 screenPosition, float3 surfaceNormal, bool surface)
{
	float3 lighting = 0.0;
#if defined(LIGHT_LIMIT_FIX)
	float3 viewPosition = FrameBuffer::WorldToView(positionWS);
	float2 screenUV = FrameBuffer::ViewToUV(viewPosition);
	uint clusterIndex = 0;
	if (LightLimitFix::GetClusterIndex(screenUV, viewPosition.z, clusterIndex)) {
		uint lightCount = LightLimitFix::lightGrid[clusterIndex].lightCount;
		uint lightOffset = LightLimitFix::lightGrid[clusterIndex].offset;
		float noise = Random::InterleavedGradientNoise(screenPosition, SharedData::FrameCount);
		[loop] for (uint i = 0; i < lightCount; i++)
		{
			LightLimitFix::Light light = LightLimitFix::lights[LightLimitFix::lightList[lightOffset + i]];
			const bool localShadow = light.lightFlags & LightLimitFix::LightFlags::LocalShadow;
			if (LightLimitFix::IsLightIgnored(light) || ((light.lightFlags & LightLimitFix::LightFlags::ShadowCaster) && !localShadow))
				continue;
			float3 toLight = light.positionWS.xyz - positionWS;
			float lightDistance = length(toLight);
			float3 lightDirection = toLight / max(lightDistance, 1e-5);
			float attenuation = LightLimitFix::GetAttenuation(lightDistance, light);
			[branch] if (attenuation > 1e-5 && localShadow)
				attenuation *= LightLimitFix::GetLocalShadowWithLightFade(LinearSampler, light.localShadowIndex, positionWS, FrameBuffer::CameraPosAdjust.xyz, lightDirection, false, noise);
			float response = surface ? saturate(dot(surfaceNormal, lightDirection)) * Color::BRDFScale : 0.5 * Color::EffectLightingScale;
			lighting += Color::PointLight(light.color.xyz) * attenuation * light.fade * response;
		}
	}
#endif
	return lighting;
}

float4 Finish(PS_INPUT input, float3 color, float3 highlight, float alpha, float coverage)
{
	float3 positionWS = input.WorldPosition;
	float fogFactor = 0.0;
	float3 fogColor = 0.0;
	if (ParticleSim::FrameFlags & ParticleSim::FrameFlagFog) {
		fogFactor = input.FogParam.w;
		fogColor = input.FogParam.xyz;
#if defined(IBL)
		if (SharedData::iblSettings.EnableIBL)
			fogColor = ImageBasedLighting::GetFogIBLColor(fogColor);
#endif
	}

	float heightFogFactor = 0.0;
	float3 heightFogColor = 0.0;
#if defined(EXP_HEIGHT_FOG)
	if (SharedData::exponentialHeightFogSettings.enabled) {
		float4 heightFog = ExponentialHeightFog::GetExponentialHeightFog(positionWS, FrameBuffer::CameraPosAdjust.xyz, fogColor, float4(input.Position.xy * FrameBuffer::DynamicResolutionParams2.xy, input.Position.z, 1.0));
		heightFogColor = heightFog.xyz;
		heightFogFactor = heightFog.w;
		if (ExponentialHeightFog::ShouldDisableVanillaFog())
			fogFactor = 0.0;
	}
#endif

	color = lerp(color, fogColor, fogFactor);
	color = lerp(color, heightFogColor, heightFogFactor);
	highlight *= (1.0 - fogFactor) * (1.0 - heightFogFactor);
	alpha *= 1.0 - heightFogFactor;
	coverage *= 1.0 - heightFogFactor;

	return float4(PreExposure::Encode(max(color * alpha + highlight * coverage * saturate(input.Color.a * 2.0), 0.0)), alpha);
}

float SeedPuff(float2 uv, float seedValue, float axisView, float spin, float aaWidth, out float body, out float fibre)
{
	static const uint FibreCount = 28;
	static const float FibreWidth = 0.0075;
	static const float TipSize = 0.018;
	static const float StalkWidth = 0.011;

	uint id = asuint(seedValue);
	bool tuft = ParticleSim::Hash(id, 11u) < 0.3;
	float inPlane = sqrt(saturate(1.0 - axisView * axisView));
	float2 hub = float2(0.0, tuft ? 0.0 : 0.2 * inPlane);
	float2 achene = hub - float2(0.0, (tuft ? 0.2 : 0.8) * inPlane);
	float reach = tuft ? 0.78 : 0.7;
	float width = max(FibreWidth, aaWidth * 0.5);
	float gain = FibreWidth / width;
	float tipRadius = max(TipSize, aaWidth * 0.7);
	float tipGain = (TipSize * TipSize) / (tipRadius * tipRadius);
	float2 offset = uv - hub;

	float through = 1.0;
	float glint = 0.0;
	float2 spanSum = 0.0;
	[loop] for (uint i = 0; i < FibreCount; i++)
	{
		float r0 = ParticleSim::Hash(id, 20u + i);
		float r1 = frac(r0 * 7.31 + 0.17);
		float r2 = frac(r0 * 13.7 + 0.61);
		float phi = spin + (float(i) + (r0 - 0.5) * 0.7) * (Math::TAU / float(FibreCount));
		float cosCone = tuft ? lerp(-0.85, 0.9, frac(float(i) * 0.618034 + r1 * 0.2)) : lerp(0.05, 0.45, r1);
		float sinCone = sqrt(1.0 - cosCone * cosCone);
		float sinPhi, cosPhi;
		sincos(phi, sinPhi, cosPhi);
		float fibreLength = reach * lerp(0.78, 1.0, r2);
		float2 bend = float2(0.0, tuft ? 0.0 : 0.22 * inPlane * fibreLength);
		float2 span = float2(sinCone * cosPhi, cosCone * inPlane - sinCone * sinPhi * axisView) * fibreLength + bend;
		spanSum += span;

		float along = saturate(dot(offset, span) / max(dot(span, span), 1e-6));
		float2 curve = span * along + bend * (along * along - along);
		float2 tangent = span + bend * (2.0 * along - 1.0);
		along = saturate(along + dot(offset - curve, tangent) / max(dot(tangent, tangent), 1e-6));
		curve = span * along + bend * (along * along - along);
		float strand = saturate(0.5 + (width - length(offset - curve)) / aaWidth) * gain * lerp(0.8, 0.48, along);
		through *= 1.0 - strand;

		float2 toTip = offset - span;
		glint += exp(-dot(toTip, toTip) / (tipRadius * tipRadius));
	}
	float strands = 1.0 - through;
	float tips = saturate(glint * tipGain * 0.35);
	float2 middle = offset - spanSum * (0.5 / float(FibreCount));
	float fuzz = saturate(1.0 - dot(middle, middle) / (0.55 * 0.55));
	fuzz = 0.07 * fuzz * fuzz;

	float stalkWidth = max(StalkWidth, aaWidth * 0.5);
	float2 stalk = achene - hub;
	float stalkAlong = saturate(dot(offset, stalk) / max(dot(stalk, stalk), 1e-6));
	float stem = inPlane > 0.02 ? saturate(0.5 + (stalkWidth - length(offset - stalk * stalkAlong)) / aaWidth) * (StalkWidth / stalkWidth) : 0.0;

	float2 halfSize = float2(0.042, max(0.11 * inPlane, 0.045));
	float2 local = (uv - (achene - float2(0.0, halfSize.y * 0.8))) / halfSize;
	float inside = (1.0 - length(local)) * min(halfSize.x, halfSize.y);
	float area = halfSize.x * halfSize.y * Math::PI;
	float kernel = aaWidth * 0.5;
	float achenes = saturate(0.5 + inside / (2.0 * kernel)) * min(1.0, area / max(kernel * kernel * 4.0, area));

	float soft = 1.0 - (1.0 - strands) * (1.0 - tips) * (1.0 - fuzz);
	soft = saturate(soft * (1.0 + 0.8 * smoothstep(0.12, 0.45, aaWidth)));
	float dark = saturate(max(achenes, stem * 0.85));
	float coverage = 1.0 - (1.0 - soft) * (1.0 - dark);
	body = coverage > 1e-4 ? saturate(dark / coverage) : 0.0;
	fibre = saturate(strands + tips);
	return coverage;
}

float4 ShadeLeaf(PS_INPUT input, float aaWidth)
{
	bool needle = (input.Type & ParticleSim::FlagNeedle) != 0;
	bool fluff = (input.Type & ParticleSim::FlagFluff) != 0;
	bool firefly = (input.Type & ParticleSim::FlagFirefly) != 0;
	bool gnat = (input.Type & ParticleSim::FlagGnat) != 0;
	bool sliver = needle && !fluff;
	bool seedPuff = fluff && (input.Type & ParticleSim::FlagPollen) == 0;
	float2 uv = input.TexCoord;

	float coverage;
	float vein = 0.0;
	float blotch = 0.0;
	float seedBody = 0.0;
	float seedFibre = 0.0;
	float fireflyCore = 0.0;
	float fireflySpill = 0.0;
	if (firefly) {
		float streak = input.SphereCoord.x;
		float2 head = float2(uv.x * (1.0 + streak), uv.y);
		float radiusSquared = dot(head, head);
		float sharp = 500.0 / (1.0 + 750.0 * aaWidth * aaWidth);
		float tailLength = streak + rsqrt(sharp);
		float tail = head.x < 0.0 ? exp(-uv.y * uv.y * sharp - head.x * head.x / (tailLength * tailLength)) * 0.7 * smoothstep(0.05, 0.5, input.SphereCoord.y) * saturate((1.0 - abs(uv.x)) * 4.0) : 0.0;
		fireflyCore = max(exp(-radiusSquared * sharp), tail) * pow(sharp / 500.0, 0.4);
		float window = saturate(1.0 - radiusSquared);
		window *= window;
		coverage = fireflyCore + (exp(-radiusSquared * 40.0) * 0.3 + exp(-radiusSquared * 5.0) * 0.035) * window;
		fireflySpill = exp(-radiusSquared * 1.6) * 0.1 * window;
	} else if (gnat) {
		coverage = saturate((1.0 - length(uv)) * 3.0);
	} else if (seedPuff) {
		coverage = SeedPuff(uv, input.Seed, input.SphereCoord.x, input.SphereCoord.y, aaWidth, seedBody, seedFibre);
	} else if (fluff) {
		float radius = length(uv);
		float fibres = Random::perlinNoise(float3(normalize(uv + 1e-4) * 3.0, input.Seed * 41.0)) * 0.25;
		float core = 1.0 - smoothstep(0.0, 0.25, radius);
		float halo = saturate(1.0 - radius / (0.85 + fibres));
		coverage = max(core, halo * halo * 0.55);
	} else if (sliver) {
		uint id = asuint(input.Seed);
		uint count = ParticleSim::Hash(id, 1u) < 0.55 ? 2u : 3u;
		float travel = saturate(uv.x * 0.5 + 0.5);
		coverage = 0.0;
		[unroll] for (uint strandIndex = 0; strandIndex < 3; strandIndex++)
		{
			float spread = (float(strandIndex) - float(count - 1u) * 0.5) / float(max(count - 1u, 1u)) * 2.0;
			float slope = spread * lerp(0.4, 0.68, ParticleSim::Hash(id, 10u + strandIndex * 3u));
			float bend = (ParticleSim::Hash(id, 11u + strandIndex * 3u) - 0.5) * 0.5;
			float reach = lerp(0.82, 1.0, ParticleSim::Hash(id, 12u + strandIndex * 3u));
			float width = 0.12 * (1.0 - 0.65 * saturate(travel / reach));
			float strand = saturate((width - abs(uv.y - slope * travel - bend * travel * travel)) / aaWidth + 0.5) * step(travel, reach) * saturate((travel - 0.02) / 0.03);
			coverage = max(coverage, strandIndex < count ? strand : 0.0);
		}
		float sheath = saturate((0.17 - length(float2((uv.x + 0.9) / 0.5, uv.y))) / aaWidth + 0.5);
		coverage = max(coverage, sheath);
		vein = sheath * 1.5;
	} else {
		float along = saturate((uv.x + 0.8) / 1.8);
		float profile = pow(saturate(sin(along * Math::PI)), 0.75) * (1.0 - 0.25 * along);
		float serration = Random::perlinNoise(float3(uv * 6.0, input.Seed * 31.0)) * 0.08;
		float edge = uv.x < -0.8 ? -1.0 : profile * (1.0 + serration) - abs(uv.y);
		float blade = saturate(edge / aaWidth + 0.5);
		float stemEdge = 0.09 - abs(uv.y);
		float stem = uv.x < -0.78 ? saturate(stemEdge / aaWidth + 0.5) : 0.0;
		coverage = max(blade, stem);

		float midrib = 1.0 - smoothstep(0.02, 0.07, abs(uv.y));
		float lateral = smoothstep(0.82, 0.97, abs(frac(along * 6.0 - abs(uv.y) * 0.9) - 0.5) * 2.0);
		vein = saturate(midrib + lateral * 0.5 * saturate(1.0 - abs(uv.y) / max(profile, 1e-3)));
		blotch = saturate(Random::perlinNoise(float3(uv * 2.3, input.Seed * 57.0 + 3.0)) * 0.9 + 0.1);
	}

	if (ParticleSim::LeafFlags & ParticleSim::LeafFlagHighlight) {
		float shown = saturate(max(coverage, 0.35));
		return float4(PreExposure::Encode(float3(4.0, 0.0, 4.0)) * shown, shown);
	}

	float sceneDepth = SharedData::GetScreenDepth(SceneDepth.Load(int3(input.Position.xy, 0)));
	float softness = saturate((sceneDepth - input.ViewDepth) / max(input.Softness, 0.1));
	if (firefly) {
		float nearSurface = saturate(1.0 - (sceneDepth - input.ViewDepth) / 30.0);
		float glow = (coverage + fireflySpill * nearSurface * nearSurface) * softness * input.Color.a;
		if (glow <= 0.002)
			discard;
		float peak = max(input.Color.r, max(input.Color.g, input.Color.b));
		float3 tint = lerp(input.Color.rgb, peak * float3(1.0, 1.0, 0.82), saturate(fireflyCore) * 0.75);
		return Finish(input, 0.0, tint, 0.0, glow);
	}
	coverage = saturate(coverage * softness);
	float alpha = saturate(coverage * input.Color.a);
	if (alpha <= 0.002)
		discard;

	float3 positionWS = input.WorldPosition;
	float3 viewDirection = normalize(positionWS);
	float3 lightDirection = SharedData::DirLightDirection.xyz;

	float3 ambient = GetSkyAmbient(positionWS, float3(0.0, 0.0, 1.0));
	float3 directional = GetSunlight(positionWS);

#if defined(EFFECTS11)
	if (SharedData::enbSettings.EnableParticle) {
		directional *= SharedData::enbSettings.ParticleLightingInfluence;
		ambient *= SharedData::enbSettings.ParticleAmbientInfluence;
	}
#endif

	float2 screenUV = FrameBuffer::GetDynamicResolutionAdjustedScreenPosition(input.Position.xy * FrameBuffer::DynamicResolutionParams2.xy * SharedData::BufferDim.zw);
	float shadow = ShadowMaskTexture.SampleLevel(LinearSampler, screenUV, 0).x;
	shadow *= ShadowSampling::GetWorldShadow(positionWS, FrameBuffer::CameraPosAdjust.xyz);

#if defined(EXP_HEIGHT_FOG)
	if (SharedData::exponentialHeightFogSettings.enabled)
		directional *= ExponentialHeightFog::GetSunlightFogAttenuation(positionWS, FrameBuffer::CameraPosAdjust.xyz);
#endif

	float3 normal = normalize(input.Normal);
	if (dot(normal, viewDirection) > 0.0)
		normal = -normal;

	float3 albedo = input.Color.rgb * (1.0 - 0.22 * vein) * lerp(0.85, 1.1, blotch);
	albedo *= lerp(1.0, float3(0.12, 0.058, 0.018), seedBody);
	float lightFacing = dot(normal, lightDirection);
	float diffuse = saturate(lightFacing) * 0.85 + 0.15;
	float transmission = saturate(-lightFacing) * (needle ? 0.12 : (fluff ? 1.0 - seedBody : 0.45)) * (1.0 - 0.6 * vein);
	if (fluff)
		diffuse = 0.75;
	float wingGlint = 0.0;
	if (gnat) {
		diffuse = 0.6;
		transmission = 0.0;
		float flutter = 0.5 + 0.5 * sin(ParticleSim::Time * 47.0 + input.Seed * 91.0);
		wingGlint = pow(saturate(dot(viewDirection, lightDirection)), 6.0) * (0.35 + 0.65 * flutter);
	}
	float3 transmitted = albedo * saturate(albedo * 2.2);

	float3 color = albedo * (ambient + directional * shadow * diffuse + GetPointLighting(positionWS, input.Position.xy, normal, false)) + transmitted * directional * shadow * transmission;
	float sheen = pow(saturate(dot(reflect(viewDirection, normal), lightDirection)), 24.0) * 0.05;
	float backGlow = pow(saturate(dot(viewDirection, lightDirection)), 6.0) * seedFibre * (1.0 - seedBody);
	float3 highlight = directional * shadow * (sheen + wingGlint * 0.8 + backGlow);

	return Finish(input, color, highlight, alpha, coverage);
}

float BloodSmoothMin(float a, float b, float k)
{
	float h = saturate(0.5 + 0.5 * (b - a) / k);
	return lerp(b, a, h) - k * h * (1.0 - h);
}

float BloodDrop(float distance, float radius, float edge, inout float thickness)
{
	float drop = saturate((radius - distance) / edge);
	thickness = max(thickness, drop * (0.35 + 0.5 * sqrt(saturate(1.0 - distance / radius))));
	return drop;
}

float BloodStain(float2 uv, float seed, float elongation, bool running, float edge, out float thickness)
{
	uint id = asuint(seed);
	float x = uv.x * elongation + (elongation - 1.0);
	float y = uv.y;
	float stretch = 1.0 + 0.35 * (elongation - 1.0);
	float2 stainPoint = float2(x, y);
	float2 bodyPoint = float2(x / stretch, y);
	float spread = length(bodyPoint);
	bodyPoint += 0.045 * float2(Random::perlinNoise(float3(bodyPoint * 2.2, seed * 41.0)), Random::perlinNoise(float3(bodyPoint * 2.2, seed * 41.0 + 9.0)));

	float bodyDistance = 1e3;
	[unroll] for (uint i = 0; i < 3; i++)
	{
		float h0 = ParticleSim::Hash(id, 20u + i * 3u);
		float h1 = ParticleSim::Hash(id, 21u + i * 3u);
		float h2 = ParticleSim::Hash(id, 22u + i * 3u);
		float s, c;
		sincos(h0 * Math::TAU, s, c);
		float2 centre = float2(c, s) * (i == 0 ? 0.0 : lerp(0.12, 0.28, h1));
		float radius = i == 0 ? lerp(0.2, 0.3, h2) : lerp(0.1, 0.2, h2);
		bodyDistance = BloodSmoothMin(bodyDistance, length(bodyPoint - centre) - radius, 0.1);
	}
	float cover = saturate(-bodyDistance / edge);
	thickness = cover * (0.4 + 0.6 * sqrt(saturate(-bodyDistance / 0.22)));

	[unroll] for (uint j = 0; j < 9; j++)
	{
		float h0 = ParticleSim::Hash(id, 40u + j * 4u);
		float h1 = ParticleSim::Hash(id, 41u + j * 4u);
		float h2 = ParticleSim::Hash(id, 42u + j * 4u);
		float h3 = ParticleSim::Hash(id, 43u + j * 4u);
		float s, c;
		sincos(h0 * Math::TAU, s, c);
		float reach = lerp(0.42, 0.88, h1);
		float2 centre = float2(c * reach * (c > 0.0 ? stretch : 1.0) + (elongation - 1.0) * h3 * 1.2, s * reach);
		cover = max(cover, BloodDrop(length(stainPoint - centre), lerp(0.02, 0.09, h2 * h2), edge, thickness));
	}

	if (running) {
		float reach = 2.0 * elongation - 1.15;
		float along = saturate((x - 0.2) / max(reach - 0.2, 1e-3));
		float wobble = Random::perlinNoise(float3(x * 0.9, 0.0, seed * 23.0)) * 0.1 * along;
		float width = lerp(0.2, 0.13, along) * (0.85 + 0.3 * Random::perlinNoise(float3(x * 1.3, 0.0, seed * 7.0)));
		float run = saturate((width - abs(y - wobble)) / edge) * step(0.2, x) * step(x, reach);
		float bead = saturate((0.2 - length(float2(x - (reach - 0.06), y - Random::perlinNoise(float3(reach * 0.9, 0.0, seed * 23.0)) * 0.1))) / edge);
		cover = max(cover, max(run, bead));
		thickness = max(thickness, max(run * 0.55, bead * 0.9));
	} else if (elongation > 1.12) {
		float reach = 2.0 * elongation - 1.15;
		[unroll] for (uint k = 0; k < 5; k++)
		{
			float travel = (float(k) + ParticleSim::Hash(id, 80u + k * 2u)) / 5.0;
			float2 centre = float2(lerp(0.45, reach, travel), (ParticleSim::Hash(id, 81u + k * 2u) - 0.5) * 0.12);
			cover = max(cover, BloodDrop(length(float2((x - centre.x) / 1.9, y - centre.y)), lerp(0.12, 0.035, travel), edge, thickness));
		}
	}

	float2 grid = stainPoint * 6.0;
	float2 cell = floor(grid);
	uint cellId = id + (uint)(int)(cell.x + 64.0) * 73856093u + (uint)(int)(cell.y + 64.0) * 19349663u;
	float chance = 0.85 * (1.0 - smoothstep(0.3, 0.98, spread));
	float2 jitter = float2(ParticleSim::Hash(cellId, 2u), ParticleSim::Hash(cellId, 3u)) - 0.5;
	float speckSize = ParticleSim::Hash(cellId, 4u);
	float speck = saturate((lerp(0.1, 0.3, speckSize * speckSize) - length(frac(grid) - 0.5 - jitter * 0.4)) / (edge * 6.0)) * step(ParticleSim::Hash(cellId, 1u), chance);
	cover = max(cover, speck * 0.9);
	thickness = max(thickness, speck * 0.3);

	float border = 1.0 - smoothstep(0.92, 1.0, max(abs(uv.x), abs(uv.y)));
	thickness = saturate(thickness) * border;
	return cover * border;
}

float BloodPuddle(float2 uv, float seed, float reveal, float edge, out float thickness)
{
	uint id = asuint(seed);
	float2 spot = uv + 0.07 * float2(Random::perlinNoise(float3(uv * 1.6, seed * 31.0)), Random::perlinNoise(float3(uv * 1.6, seed * 31.0 + 7.0)));
	float distance = length(spot) - 0.36;
	[unroll] for (uint i = 0; i < 5; i++)
	{
		float h0 = ParticleSim::Hash(id, 60u + i * 3u);
		float h1 = ParticleSim::Hash(id, 61u + i * 3u);
		float h2 = ParticleSim::Hash(id, 62u + i * 3u);
		float s, c;
		sincos(h0 * Math::TAU, s, c);
		distance = BloodSmoothMin(distance, length(spot - float2(c, s) * lerp(0.25, 0.5, h1)) - lerp(0.14, 0.3, h2), 0.14);
	}
	distance += (1.0 - reveal) * 0.75;
	float cover = saturate(-distance / edge) * (1.0 - smoothstep(0.92, 1.0, max(abs(uv.x), abs(uv.y))));
	thickness = cover * (0.55 + 0.45 * saturate(-distance / 0.12));
	return cover;
}

static const float BloodF0 = 0.025;

float4 ShadeBlood(PS_INPUT input, float2 uvWidth)
{
	bool stuck = (input.Type & ParticleSim::FlagBloodStuck) != 0;
	bool pool = (input.Type & ParticleSim::FlagBloodPool) != 0;
	bool puddle = (input.Type & ParticleSim::FlagBloodPuddle) != 0;
	bool green = (input.Type & ParticleSim::FlagBloodGreen) != 0;
	float sceneDepth = SharedData::GetScreenDepth(SceneDepth.Load(int3(input.Position.xy, 0)));
	float3 planeNormal = normalize(input.Normal);
	float3 scenePoint = input.WorldPosition * (sceneDepth / max(input.ViewDepth, 1e-3));
	float3 decalLocal = scenePoint - input.DecalCenter.xyz;
	float elongation = puddle ? 1.0 : max(input.SphereCoord.x, 1.0);
	float2 planar = float2(dot(decalLocal, input.DecalAxis), dot(decalLocal, cross(planeNormal, input.DecalAxis))) / max(input.DecalCenter.w, 1e-3);
	float2 decalUV = float2((planar.x - (elongation - 1.0)) / elongation, planar.y);
	float2 decalWidth = min(fwidth(decalUV), 0.25);

	float2 uv = stuck ? decalUV : input.TexCoord;
	float radius = length(uv);
	if (!stuck && radius >= 1.0)
		discard;

	float coverage;
	float surfaceFit = 1.0;
	float thickness = 0.0;
	if (stuck) {
		if (max(abs(uv.x), abs(uv.y)) >= 1.0)
			discard;
		float height = dot(decalLocal, planeNormal);
		surfaceFit = smoothstep(puddle ? -16.0 : -7.0, puddle ? -12.0 : -4.5, height) * (1.0 - smoothstep(2.5, 4.0, height));
		if (surfaceFit <= 0.0)
			discard;
		float edge = max(0.02, max(decalWidth.x * elongation, decalWidth.y) * 1.2);
		if (puddle)
			coverage = BloodPuddle(uv, input.Seed, input.SphereCoord.x, edge, thickness) * surfaceFit;
		else
			coverage = BloodStain(uv, input.Seed, elongation, input.SphereCoord.y > 0.5, edge, thickness) * surfaceFit;
	} else if (pool) {
		float cloud = 0.6 + 0.4 * Random::perlinNoise(float3(uv * 1.8, input.Seed * 29.0));
		coverage = pow(saturate(1.0 - radius), 1.5) * cloud * saturate((sceneDepth - input.ViewDepth) / 4.0);
	} else {
		coverage = saturate((1.0 - radius * radius) * 2.5) * saturate((sceneDepth - input.ViewDepth) / 2.0);
	}
	float alpha = saturate(coverage * input.Color.a * (stuck ? lerp(puddle ? 0.8 : 0.62, 0.96, thickness) : 1.0));
	if (alpha <= 0.002)
		discard;

	float3 positionWS = stuck ? scenePoint : input.WorldPosition;
	float3 viewDirection = normalize(positionWS);
	float3 lightDirection = SharedData::DirLightDirection.xyz;
	float3 directional = GetSunlight(positionWS);
	float2 screenUV = FrameBuffer::GetDynamicResolutionAdjustedScreenPosition(input.Position.xy * FrameBuffer::DynamicResolutionParams2.xy * SharedData::BufferDim.zw);
	float shadow = ShadowMaskTexture.SampleLevel(LinearSampler, screenUV, 0).x * ShadowSampling::GetWorldShadow(positionWS, FrameBuffer::CameraPosAdjust.xyz);

	float3 surfaceNormal = planeNormal;
	float3 ambient = GetSkyAmbient(positionWS, stuck ? surfaceNormal : float3(0.0, 0.0, 1.0));

#if defined(EFFECTS11)
	if (!stuck && SharedData::enbSettings.EnableParticle) {
		directional *= SharedData::enbSettings.ParticleLightingInfluence;
		ambient *= SharedData::enbSettings.ParticleAmbientInfluence;
	}
#endif
#if defined(EXP_HEIGHT_FOG)
	if (SharedData::exponentialHeightFogSettings.enabled)
		directional *= ExponentialHeightFog::GetSunlightFogAttenuation(positionWS, FrameBuffer::CameraPosAdjust.xyz);
#endif

	float wet = saturate(input.Softness);
	float3 positionDdx = ddx(positionWS);
	float3 positionDdy = ddy(positionWS);
	float3 crossX = cross(positionDdy, surfaceNormal);
	float3 crossY = cross(surfaceNormal, positionDdx);
	float determinant = dot(positionDdx, crossX);
	float3 relief = (ddx(thickness) * crossX + ddy(thickness) * crossY) * (sign(determinant) / max(abs(determinant), 1e-8));
	float3 normal = normalize(surfaceNormal - relief * 0.15 * wet);

	float3 albedo = input.Color.rgb;
	if (stuck) {
		float3 thin = lerp(Color::Albedo(ColorManagement::DiffuseToWorking(green ? float3(0.09, 0.11, 0.03) : float3(0.11, 0.02, 0.013))), Color::Albedo(ColorManagement::DiffuseToWorking(green ? float3(0.11, 0.16, 0.02) : float3(0.15, 0.006, 0.006))), wet);
		float3 deep = lerp(Color::Albedo(ColorManagement::DiffuseToWorking(green ? float3(0.06, 0.08, 0.015) : float3(0.075, 0.008, 0.006))), Color::Albedo(ColorManagement::DiffuseToWorking(green ? float3(0.075, 0.105, 0.015) : float3(0.1, 0.002, 0.002))), wet);
		albedo = lerp(thin, deep, thickness) * lerp(0.85, 1.1, frac(input.Seed * 7.1));
	}
	float diffuse = saturate(dot(normal, lightDirection)) * 0.85 + 0.15;
	float3 color = albedo * (ambient + directional * shadow * diffuse + GetPointLighting(positionWS, input.Position.xy, normal, stuck));
	float3 toView = -viewDirection;
	float3 halfVector = normalize(lightDirection + toView);
	float NdotL = saturate(dot(normal, lightDirection));
	float NdotV = saturate(abs(dot(normal, toView)) + 1e-4);
	float roughness = stuck ? lerp(0.5, puddle ? 0.14 : 0.2, wet) : 0.3;
	float layer = stuck ? saturate(0.4 + 0.6 * thickness) : 0.3;
	float specular = BRDF::D_GGX(roughness, saturate(dot(normal, halfVector))) * BRDF::Vis_SmithJointApprox(roughness, NdotV, NdotL) * BRDF::F_Schlick(BloodF0.xxx, saturate(dot(toView, halfVector))).x * NdotL * layer;
	float3 sheen = ambient * BRDF::F_Schlick(BloodF0.xxx, NdotV).x * (stuck ? wet * thickness * 0.5 : 0.0);
	return Finish(input, color, directional * shadow * specular + sheen, alpha, coverage);
}

float4 main(PS_INPUT input) : SV_Target
{
	float2 uvWidth = fwidth(input.TexCoord);
	if ((input.Type & 0xFFu) == ParticleSim::TypeBlood)
		return ShadeBlood(input, uvWidth);

	if ((input.Type & 0xFFu) == ParticleSim::TypeLeaf)
		return ShadeLeaf(input, max(max(uvWidth.x, uvWidth.y), 1e-3));

	uint type = input.Type & 0xFFu;
	bool snowy = (input.Type & 0x100u) != 0;
	float2 uv = input.TexCoord;
	float radiusSquared = dot(uv, uv);
	if (radiusSquared >= 1.0)
		discard;

	float shape;
	if (type == ParticleSim::TypeClod) {
		float lumpScale = snowy ? 2.3 : 1.7;
		float2 rotatedUV = float2(uv.x * 0.8 - uv.y * 0.6, uv.x * 0.6 + uv.y * 0.8);
		float lumps = Random::perlinNoise(float3(uv * lumpScale, input.Seed * 23.0)) * 0.7 + Random::perlinNoise(float3(rotatedUV * lumpScale * 2.1, input.Seed * 23.0 + 7.0)) * 0.3;
		float edge = snowy ? 0.66 + 0.3 * lumps : 0.76 + 0.22 * lumps;
		shape = saturate((edge - sqrt(radiusSquared)) * (snowy ? 3.5 : 6.0));
	} else if (type == ParticleSim::TypeDroplet) {
		shape = saturate((1.0 - radiusSquared) * 2.5);
	} else {
		float noise = Random::perlinNoise(float3(uv * 1.7, input.Seed * 17.0)) * 0.5 + 0.5;
		float falloff = 1.0 - radiusSquared;
		shape = falloff * falloff * lerp(0.55, 1.25, noise);
	}

	float sceneDepth = SharedData::GetScreenDepth(SceneDepth.Load(int3(input.Position.xy, 0)));
	float softness = saturate((sceneDepth - input.ViewDepth) / max(input.Softness, 0.5));
	float coverage = saturate(shape * softness);
	float alpha = saturate(coverage * input.Color.a);
	if (alpha <= 0.002)
		discard;

	float3 positionWS = input.WorldPosition;
	float3 viewDirection = normalize(positionWS);
	float3 lightDirection = SharedData::DirLightDirection.xyz;

	float3 ambient = GetSkyAmbient(positionWS, float3(0.0, 0.0, 1.0));
	float3 directional = GetSunlight(positionWS);

#if defined(EFFECTS11)
	if (SharedData::enbSettings.EnableParticle) {
		directional *= SharedData::enbSettings.ParticleLightingInfluence;
		ambient *= SharedData::enbSettings.ParticleAmbientInfluence;
	}
#endif

	float2 screenUV = FrameBuffer::GetDynamicResolutionAdjustedScreenPosition(input.Position.xy * FrameBuffer::DynamicResolutionParams2.xy * SharedData::BufferDim.zw);
	float shadow = ShadowMaskTexture.SampleLevel(LinearSampler, screenUV, 0).x;
	shadow *= ShadowSampling::GetWorldShadow(positionWS, FrameBuffer::CameraPosAdjust.xyz);

#if defined(EXP_HEIGHT_FOG)
	if (SharedData::exponentialHeightFogSettings.enabled)
		directional *= ExponentialHeightFog::GetSunlightFogAttenuation(positionWS, FrameBuffer::CameraPosAdjust.xyz);
#endif

	float3 right = FrameBuffer::ViewToWorld(float3(1.0, 0.0, 0.0), false);
	float3 up = FrameBuffer::ViewToWorld(float3(0.0, 1.0, 0.0), false);
	float3 sphereNormal = normalize(right * input.SphereCoord.x + up * input.SphereCoord.y - viewDirection * sqrt(saturate(1.0 - radiusSquared)));

	float3 pointLighting = GetPointLighting(positionWS, input.Position.xy, sphereNormal, false);
	float3 color;
	float3 highlight = 0.0;

	if (type == ParticleSim::TypeClod || type == ParticleSim::TypeDroplet) {
		float wrap = saturate(dot(sphereNormal, lightDirection) * 0.6 + 0.4);
		color = input.Color.rgb * (ambient + directional * shadow * wrap + pointLighting);
		if (type == ParticleSim::TypeDroplet || snowy) {
			float3 reflected = reflect(viewDirection, sphereNormal);
			float specularPower = type == ParticleSim::TypeDroplet ? 48.0 : 96.0;
			float specular = pow(saturate(dot(reflected, lightDirection)), specularPower);
			float fresnel = pow(1.0 - saturate(dot(-viewDirection, sphereNormal)), 3.0);
			highlight = directional * shadow * specular * (type == ParticleSim::TypeDroplet ? 1.5 : 0.6) + ambient * fresnel * (type == ParticleSim::TypeDroplet ? 0.35 : 0.1);
		}
	} else {
		const float g = 0.3;
		float cosTheta = dot(viewDirection, lightDirection);
		float denominator = 1.0 + g * g - 2.0 * g * cosTheta;
		float phase = lerp(1.0, (1.0 - g * g) / (denominator * sqrt(denominator)), 0.5);
		color = input.Color.rgb * (ambient + directional * shadow * phase + pointLighting);
		if (snowy) {
			float2 cellUV = uv * 6.0 + input.Seed * 37.0;
			float2 cell = floor(cellUV);
			float sparkle = step(0.93, ParticleSim::Hash(asuint(cell.x) * 73856093u ^ asuint(cell.y) * 19349663u, asuint(input.Seed)));
			sparkle *= 1.0 - smoothstep(0.08, 0.25, length(frac(cellUV) - 0.5));
			highlight = directional * shadow * sparkle * phase * 0.5;
		}
	}

	return Finish(input, color, highlight, alpha, coverage);
}
