#include "Common/FrameBuffer.hlsli"
#include "Common/GBuffer.hlsli"
#include "NRD/NRDReblurSH.hlsli"
#include "ScreenSpaceGI/common.hlsli"

Texture2D<float2> srcNormal : register(t0);
Texture2D<float> srcWorkingDepth : register(t1);

RWTexture2D<unorm float4> outSmoothNormal : register(u0);

static const uint SSGI_SMOOTH_NORMAL_MIP = 3;
static const float SSGI_SMOOTH_NORMAL_PLANE_TOLERANCE = 0.025;
static const float SSGI_SMOOTH_NORMAL_CENTER_WEIGHT = 1e-3;

[numthreads(8, 8, 1)] void main(const uint2 dtid : SV_DispatchThreadID) {
	if (any(dtid >= uint2(OUT_FRAME_DIM)))
		return;

	const float3 centerNormal = GBuffer::DecodeNormal(srcNormal[dtid]);
	const float viewZ = READ_DEPTH(srcWorkingDepth, dtid);
	float3 normalSum = centerNormal * SSGI_SMOOTH_NORMAL_CENTER_WEIGHT;

	[branch] if (viewZ > FP_Z)
	{
		const float mipScale = float(1u << SSGI_SMOOTH_NORMAL_MIP);
		const float3 centerPos = ScreenToViewPosition((dtid + 0.5) * RCP_OUT_FRAME_DIM, viewZ);
		const float2 mipPos = (dtid + 0.5) / mipScale - 0.5;
		const int2 mipBase = int2(floor(mipPos));
		const float2 mipFrac = mipPos - mipBase;
		const int2 mipMax = int2((uint2(OUT_FRAME_DIM) - 1u) >> SSGI_SMOOTH_NORMAL_MIP);
		const float rcpTolerance = rcp(SSGI_SMOOTH_NORMAL_PLANE_TOLERANCE * viewZ);

		[unroll] for (uint i = 0; i < 4; ++i)
		{
			const int2 offset = int2(i & 1u, i >> 1u);
			const int2 tap = clamp(mipBase + offset, 0, mipMax);
			const float tapZ = srcWorkingDepth.Load(int3(tap, SSGI_SMOOTH_NORMAL_MIP));
			if (tapZ <= FP_Z)
				continue;

			const float3 tapNormal = GBuffer::DecodeNormal(srcNormal.Load(int3(tap, SSGI_SMOOTH_NORMAL_MIP)));
			const float3 tapPos = ScreenToViewPosition((tap + 0.5) * mipScale * RCP_OUT_FRAME_DIM, tapZ);
			const float2 bilinear = lerp(1.0 - mipFrac, mipFrac, float2(offset));
			const float planeWeight = saturate(1.0 - abs(dot(tapNormal, tapPos - centerPos)) * rcpTolerance);
			const float normalWeight = saturate(dot(tapNormal, centerNormal));
			normalSum += tapNormal * (bilinear.x * bilinear.y * planeWeight * normalWeight * normalWeight);
		}
	}

	const float3 smoothNormalWS = normalize(ViewToWorldVector(normalize(normalSum), FrameBuffer::CameraViewInverse));
	outSmoothNormal[dtid] = NRD_FrontEnd_PackNormalAndRoughness(smoothNormalWS, 1.0, 0.0);
}
