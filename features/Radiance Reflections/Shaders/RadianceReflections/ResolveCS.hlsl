// Ray reuse (Stachowiak 2015): neighbour rays weighted by this pixel's lobe over their pdf; rgb premultiplied, a = cubemap weight.

#include "Common/Color.hlsli"
#include "Common/PreExposure.hlsli"
#include "Common/Random.hlsli"
#include "RadianceReflections/Common.hlsli"
#include "RadianceReflections/Probes.hlsli"

Texture2D<float> Depth : register(t0);
Texture2D<float4> NormalRough : register(t1);
Texture2D<float4> Radiance : register(t2);
Texture2D<float2> Moments : register(t3);
Texture2D<float4> Ray : register(t13);
Texture2D<float2> RayInfo : register(t14);

RWTexture2D<float4> OutReflection : register(u0);
RWTexture2D<float> OutHitDist : register(u1);

static const uint kReuseTaps = 8;
static const float kMaxReuseRadius = 3.0;   // work pixels at the roughness cutoff
static const float kSamplesPerCone = 8.0;   // samples one hit's cone of the lobe stands for
static const float kMaxExposedLuminance = 16.0;
static const uint kRadianceMips = 6;

float3 HitRadiance(float2 hitUV, float footprint)
{
	const float2 hitTexUV = WorkToTexUV(hitUV);
	const float hitZ = Depth.SampleLevel(samplerPointClamp, hitTexUV, 0);
	float mip = clamp(log2(max(footprint, 1.0)), 0.0, kRadianceMips - 1.0);
	// A coarse mip that straddles a depth edge mixes foreground into the hit: step finer until it fits.
	[loop] for (uint k = 0; k < 2 && mip > 0; ++k)
	{
		const float2 m = Moments.SampleLevel(samplerLinearClamp, hitTexUV, mip);
		const float sigma = sqrt(max(m.y - m.x * m.x, 0));
		if (abs(hitZ - m.x) + sigma < Thickness + hitZ * 0.02 * (1 + mip))
			break;
		mip = max(mip - 1.0, 0.0);
	}
	const float3 radiance = Radiance.SampleLevel(samplerLinearClamp, hitTexUV, mip).rgb;
	const float maxLuminance = kMaxExposedLuminance * PreExposure::InverseScale;
	const float luminance = Color::RGBToLuminance(radiance);
	return luminance > maxLuminance ? radiance * (maxLuminance / luminance) : radiance;
}

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid.xy >= WorkSize))
		return;

	const float2 uv = (dtid.xy + 0.5) * RcpWorkSize;
	const float viewZ = Depth[dtid.xy];
	const float4 nr = NormalRough[dtid.xy];
	const float roughness = nr.w;

	if (roughness >= kSkipRoughness || viewZ >= SharedData::GetScreenDepth(FrameBuffer::FarPlaneDepth()) * 0.999) {
		OutReflection[dtid.xy] = float4(0, 0, 0, 1);
		OutHitDist[dtid.xy] = 0;
		return;
	}

	const float3 P = UVToViewPosition(uv, viewZ);
	const float3 N = nr.xyz;
	const float3 V = -normalize(P);
	const float NdotV = max(dot(N, V), 1e-4);
	const float alpha = roughness * roughness;
	const float alpha2 = alpha * alpha;
	const float3 R = reflect(-V, N);
	const float3 probeDir = normalize(lerp(N, R, (1 - alpha) * (sqrt(1 - alpha) + alpha)));

	// Surfaces too rough to trace take the world probes, or RC's resolved GI, and the cubemap what they leave.
	if (roughness >= RoughnessCutoff) {
		const float4 probe = ProbeReflection(P, N, probeDir, false);
		float4 result = float4(probe.rgb, 1 - probe.a);
		[branch] if (ProbeFlags & kProbeRcLight)
			result = lerp(result, RcRoughReflection(uv), saturate((roughness - RoughnessCutoff) * 4.0));
		OutReflection[dtid.xy] = float4(result.rgb * Strength, result.a);
		OutHitDist[dtid.xy] = 0;
		return;
	}

	const bool mirror = roughness < kMirrorRoughness;
	const float radius = lerp(1.0, kMaxReuseRadius, saturate((roughness - kMirrorRoughness) / max(RoughnessCutoff - kMirrorRoughness, 1e-3)));
	const uint3 h = Random::pcg3d(uint3(dtid.xy, 0x2468ace0u));
	const float angle = 2.0 * Math::PI * ((h.x >> 16) / 65536.0 + 0.25 * (FrameIndex & 3));
	const float2x2 rotation = float2x2(cos(angle), -sin(angle), sin(angle), cos(angle));
	const float planeTolerance = max(viewZ * 0.02, 1.0);
	const float pixelsPerUnit = WorkSize.y / abs(NDCToViewMul.y);

	float3 radianceSum = 0;
	float fallbackSum = 0;
	float weightSum = 0;
	float hitDistSum = 0;
	float hitWeightSum = 0;
	const uint taps = mirror ? 1 : kReuseTaps + 1;
	[loop] for (uint k = 0; k < taps; ++k)
	{
		int2 q = (int2)dtid.xy;
		float geometry = 1.0;
		[branch] if (k > 0)
		{
			const float r = sqrt((k - 0.5) / kReuseTaps) * radius;
			const float phi = k * 2.39996323;
			const int2 offset = (int2)round(mul(rotation, float2(cos(phi), sin(phi)) * r));
			if (all(offset == 0))
				continue;
			q = clamp(q + offset, 0, (int2)WorkSize - 1);
			const float4 qnr = NormalRough[q];
			const float3 Pq = UVToViewPosition((q + 0.5) * RcpWorkSize, Depth[q]);
			const float facing = saturate(dot(qnr.xyz, N));
			geometry = exp(-abs(dot(Pq - P, N)) / planeTolerance) * facing * facing;
		}

		const float4 ray = Ray[q];
		[branch] if (ray.w <= 0 || geometry < 1e-3)
			continue;
		const float2 info = RayInfo[q];
		const bool hit = info.x > 0;
		const float3 toHit = ray.xyz - P;
		const float3 L = hit ? normalize(toHit) : ray.xyz;
		const float NdotL = dot(N, L);
		if (NdotL <= 0)
			continue;
		const float NdotH = saturate(dot(N, normalize(V + L)));

		float w = geometry;
		if (!mirror)
			w *= SpecularLobe(alpha2, NdotV, NdotL, NdotH) / max(ray.w, 1e-4);

		[branch] if (hit)
		{
			const float distance = length(toHit);
			float footprint = 0;
			if (!mirror) {
				const float solidAngle = 1.0 / (kSamplesPerCone * max(VndfReflectionPdf(alpha2, NdotV, NdotH), 1e-4));
				footprint = 2.0 * distance * sqrt(solidAngle / Math::PI) * pixelsPerUnit / max(ray.z, 1.0);
			}
			radianceSum += w * info.x * HitRadiance(ViewPositionToUV(ray.xyz), footprint);
			hitDistSum += w * info.x * distance;
			hitWeightSum += w * info.x;
		}
		fallbackSum += w * (1 - info.x) * info.y;
		weightSum += w;
	}

	float3 traced = 0;
	float share = 1;
	if (weightSum > 1e-6) {
		traced = radianceSum / weightSum;
		share = fallbackSum / weightSum;
	}
	float4 probe = 0;
	[branch] if (share > 1e-3)
		probe = ProbeReflection(P, N, probeDir, true);
	OutReflection[dtid.xy] = float4((traced + probe.rgb * share) * Strength, share * (1 - probe.a));
	OutHitDist[dtid.xy] = hitWeightSum > 1e-6 ? hitDistSum / hitWeightSum : 0;
}
