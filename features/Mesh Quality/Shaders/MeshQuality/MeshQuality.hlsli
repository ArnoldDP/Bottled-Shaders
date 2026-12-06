#ifndef __MESH_QUALITY_HLSLI__
#define __MESH_QUALITY_HLSLI__

namespace MeshQuality
{
	static const float MaxCoverageMip = 4.0;

	float CoverageAlpha(float alpha, Texture2D<float4> tex, SamplerState samp, float2 uv, float mipBias)
	{
		const float mipLevel = clamp(tex.CalculateLevelOfDetail(samp, uv) + mipBias, 0.0, MaxCoverageMip);
		return alpha * (1.0 + mipLevel * SharedData::meshQualitySettings.AlphaCoverageStrength);
	}

#if defined(MESH_QUALITY_TERMINATOR)
	float3 GeometricNormal(float3 worldPosition, float3 vertexNormal)
	{
		const float3 faceNormal = cross(ddx(worldPosition), ddy(worldPosition));
		const float lengthSq = dot(faceNormal, faceNormal);
		const float3 normal = lengthSq > 0.0 ? faceNormal * rsqrt(lengthSq) : normalize(vertexNormal);
		return dot(normal, vertexNormal) < 0.0 ? -normal : normal;
	}

	void ApplyShadowTerminator(inout DirectContext context, float3 geometricNormal, float strength)
	{
		const float NsL = dot(context.vertexNormal, context.lightDir);
		const float NgL = dot(geometricNormal, context.lightDir);
		const float NgNs = dot(geometricNormal, context.vertexNormal);
		float terminator = 1.0;
		if (NsL > 0.0) {
			const float G = saturate(NgL / max(NsL * NgNs, 1e-4));
			terminator = lerp(1.0, G * (1.0 + G * (1.0 - G)), strength);
		}
		context.detailedShadow *= terminator;
#	if defined(TRUE_PBR)
		context.coatLightColor *= terminator;
#	endif
	}
#endif
}

#endif
