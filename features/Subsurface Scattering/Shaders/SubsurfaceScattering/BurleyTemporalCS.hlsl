// Temporal resolve for Burley subsurface scattering.
//
// The sample pass (SeparableSSSCS.hlsl, BURLEY + TEMPORAL) writes a noisy, low sample count
// estimate of the scattered irradiance. This pass reprojects last frame's accumulated estimate,
// rejects it where the surface changed, clamps it to the current neighbourhood, blends, and
// reapplies albedo. Accumulating before albedo keeps texture detail out of the history.
//
// [Tiantian Xie et al. 2020, "Real-time subsurface scattering with single pass variance-guided adaptive importance sampling"]
// [Brian Karis 2014, "High Quality Temporal Supersampling"]

RWTexture2D<float4> SSSRW : register(u0);
RWTexture2D<float4> HistoryRW : register(u1);     // rgb: accumulated irradiance, a: history length
RWTexture2D<float2> HistoryGeoRW : register(u2);  // x: linear depth, y: profile + 1 (0 = not SSS)

Texture2D<float4> ColorTexture : register(t0);  // this frame's scattered irradiance
Texture2D<float4> DepthTexture : register(t1);
Texture2D<float4> MaskTexture : register(t2);
Texture2D<float4> AlbedoTexture : register(t3);
Texture2D<float2> MotionTexture : register(t5);
Texture2D<float4> HistoryTexture : register(t6);
Texture2D<float2> HistoryGeoTexture : register(t7);

#include "Common/Color.hlsli"
#include "Common/ColorManagement.hlsli"
#include "Common/SharedData.hlsli"
#include "SubsurfaceScattering/SSSCommon.hlsli"

// Relative depth difference beyond which history belongs to another surface. Loose on purpose:
// it compares against last frame's depth without compensating for motion along the view axis,
// and the neighbourhood clamp catches what slips through.
static const float HISTORY_DEPTH_TOLERANCE = 0.08f;
// Half-width of the history clamp, in standard deviations of the current neighbourhood.
static const float HISTORY_CLAMP_SIGMA = 2.0f;

[numthreads(8, 8, 1)] void main(uint3 DTid : SV_DispatchThreadID) {
	if (any(DTid.xy >= uint2(SharedData::BufferDim.xy)))
		return;

	float2 mask = MaskTexture[DTid.xy].xy;
	uint profile = SSSDecodeProfile(mask.y);
	float sssAmount = SSSGetAmount(mask, profile);
	float depth = SharedData::GetScreenDepth(DepthTexture[DTid.xy].x);

	// Every pixel refreshes the geometry history so stale skin never validates later.
	if (!(sssAmount > 0.0) || depth <= 0) {
		HistoryGeoRW[DTid.xy] = 0;
		return;
	}

	float3 current = ColorTexture[DTid.xy].rgb;

	// Mean and variance of the current estimate over matching-profile neighbours.
	const int2 maxCoord = int2(SharedData::BufferDim.xy * FrameBuffer::DynamicResolutionParams1.xy) - 1;
	float3 m1 = current;
	float3 m2 = current * current;
	float count = 1;
	for (int y = -1; y <= 1; ++y) {
		for (int x = -1; x <= 1; ++x) {
			if (x == 0 && y == 0)
				continue;
			int2 coord = clamp(int2(DTid.xy) + int2(x, y), 0, maxCoord);
			if (SSSGetMatchingAmount(MaskTexture[coord].xy, profile) > 1e-5f) {
				float3 c = ColorTexture[coord].rgb;
				m1 += c;
				m2 += c * c;
				count += 1;
			}
		}
	}
	float3 mean = m1 / count;
	float3 sigma = sqrt(max(m2 / count - mean * mean, 0));

	float3 history = current;
	float historyLength = 0;

	[branch] if (MaxHistoryFrames > 0)
	{
		float2 texCoord = (DTid.xy + 0.5) * SharedData::BufferDim.zw;
		float2 screenUV = FrameBuffer::GetDynamicResolutionUnadjustedScreenPosition(texCoord);
		float2 prevScreenUV = screenUV + MotionTexture[DTid.xy];

		bool inFrame = all(prevScreenUV > 0.0) && all(prevScreenUV < 1.0);
#if defined(VR)
		// Both eyes share one buffer; history from the other eye is a different view.
		inFrame = inFrame && ((screenUV.x < 0.5) == (prevScreenUV.x < 0.5));
#endif

		if (inFrame) {
			// Manual bilinear so each tap can be validated against the current surface.
			const float2 prevScale = FrameBuffer::DynamicResolutionParams1.zw;
			const int2 prevMaxCoord = int2(SharedData::BufferDim.xy * prevScale) - 1;
			float2 prevTexel = prevScreenUV * prevScale * SharedData::BufferDim.xy - 0.5;
			int2 base = int2(floor(prevTexel));
			float2 f = prevTexel - base;

			float4 sum = 0;
			float weightSum = 0;
			for (int i = 0; i < 4; ++i) {
				int2 offset = int2(i & 1, i >> 1);
				int2 coord = base + offset;
				if (any(coord < 0) || any(coord > prevMaxCoord))
					continue;

				float2 geo = HistoryGeoTexture[coord];
				bool sameProfile = (uint)(geo.y + 0.5) == profile + 1;
				bool sameDepth = abs(geo.x - depth) <= depth * HISTORY_DEPTH_TOLERANCE;
				if (!sameProfile || !sameDepth)
					continue;

				float2 w2 = lerp(1.0 - f, f, (float2)offset);
				float w = w2.x * w2.y;
				sum += HistoryTexture[coord] * w;
				weightSum += w;
			}

			if (weightSum > 1e-3f) {
				sum /= weightSum;
				// Guard against NaN/Inf leaking in from a bad frame and persisting.
				if (all(isfinite(sum))) {
					history = sum.rgb;
					historyLength = sum.a;
				}
			}
		}
	}

	history = clamp(history, mean - HISTORY_CLAMP_SIGMA * sigma, mean + HISTORY_CLAMP_SIGMA * sigma);

	float accumulated = MaxHistoryFrames > 0 ? min(historyLength, (float)MaxHistoryFrames - 1.0f) : 0.0f;
	float3 irradiance = lerp(history, current, 1.0f / (accumulated + 1.0f));

	HistoryRW[DTid.xy] = float4(irradiance, accumulated + 1.0f);
	HistoryGeoRW[DTid.xy] = float2(depth, profile + 1);

	float4 originalColor = SSSRW[DTid.xy];
	float3 albedo = SSSDecodeAlbedo(AlbedoTexture[DTid.xy].rgb);
	float3 color = SSSApplyAlbedo(irradiance, ColorManagement::SceneToLinear(originalColor.rgb), albedo, SSS_SCATTER_MODE_POST);
	color = ColorManagement::LinearToScene(color);
	SSSRW[DTid.xy] = float4(max(0, color), originalColor.a);
}
