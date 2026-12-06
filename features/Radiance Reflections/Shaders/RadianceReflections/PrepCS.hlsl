// Builds the half-resolution inputs: view depth, view normal + roughness, and lit radiance (mip 0).
// The radiance mips the trace reads for rough surfaces are generated afterwards by the runtime.
//
// Each work pixel covers 2x2 full-resolution pixels. Their normals are averaged, and the spread
// between them is folded into roughness (Toksvig): a bumpy patch reflects as a slightly blurrier
// surface instead of one arbitrarily chosen normal, which is what keeps normal-mapped surfaces
// from sparkling.

#include "Common/ColorManagement.hlsli"
#include "Common/GBuffer.hlsli"
#include "Common/PreExposure.hlsli"
#include "RadianceReflections/Common.hlsli"

Texture2D<float> SrcDepth : register(t0);
Texture2D<float4> SrcNormalRoughness : register(t1);
Texture2D<float4> SrcRadiance : register(t2);

RWTexture2D<float> OutDepth : register(u0);         // view z
RWTexture2D<float4> OutNormalRough : register(u1);  // xyz view normal, w roughness
RWTexture2D<float4> OutRadiance : register(u2);

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid.xy >= WorkSize))
		return;

	const float2 fullUV = (dtid.xy + 0.5) * RcpWorkSize * FullUVScale;
	const float depth = SrcDepth.SampleLevel(samplerPointClamp, fullUV, 0);
	OutDepth[dtid.xy] = SharedData::GetScreenDepth(depth);

	// The four full-resolution pixels under this work pixel (the dynamic-resolution region maps 2:1).
	uint2 srcSize;
	SrcNormalRoughness.GetDimensions(srcSize.x, srcSize.y);
	float3 normalSum = 0;
	float glossSum = 0;
	[unroll] for (uint k = 0; k < 4; ++k)
	{
		const float4 nr = SrcNormalRoughness.Load(int3(min(dtid.xy * 2 + uint2(k & 1, k >> 1), srcSize - 1), 0));
		normalSum += normalize(GBuffer::DecodeNormal(nr.xy));
		glossSum += nr.z;
	}
	const float len = length(normalSum) * 0.25;
	const float3 N = normalSum / max(len * 4.0, 1e-4);
	const float roughness = 1.0 - glossSum * 0.25;

	// Toksvig: widen GGX alpha^2 by the normal variance the averaging removed.
	const float alpha2 = roughness * roughness * roughness * roughness;
	const float variance = saturate((1.0 - len) / max(len, 1e-3));
	const float filtered = sqrt(sqrt(saturate(alpha2 + 2.0 * variance)));

	// Sky pixels are marked fully rough so the trace skips them.
	const bool sky = abs(depth - FrameBuffer::FarPlaneDepth()) < 1e-6;
	OutNormalRough[dtid.xy] = float4(N, sky ? 1.0 : filtered);

	// The lit diffuse target is pre-exposed and in scene encoding; reflections are composited in linear light.
	const float3 radiance = ColorManagement::SceneToLinear(PreExposure::Decode(SrcRadiance.SampleLevel(samplerLinearClamp, fullUV, 0).rgb));
	OutRadiance[dtid.xy] = float4(max(radiance, 0), 1);
}
