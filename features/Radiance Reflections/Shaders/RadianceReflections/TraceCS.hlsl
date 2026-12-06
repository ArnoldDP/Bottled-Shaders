// One deterministic ray per work pixel along the mirror reflection direction. Roughness is not
// sampled stochastically: the hit is shaded from a radiance mip matched to the reflection cone's
// footprint, so the result has no noise to denoise and stays stable from frame to frame.
// Output: rgb linear radiance, a confidence (0 = no usable hit, the composite keeps its cubemap).

#include "RadianceReflections/Common.hlsli"

Texture2D<float> Depth : register(t0);
Texture2D<float4> NormalRough : register(t1);
Texture2D<float4> Radiance : register(t2);

RWTexture2D<float4> OutReflection : register(u0);

static const uint kRefineSteps = 8;
static const uint kRadianceMips = 6;

float SceneZ(float2 uv)
{
	return Depth.SampleLevel(samplerPointClamp, WorkToTexUV(uv), 0);
}

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid.xy >= WorkSize))
		return;

	const float2 uv = (dtid.xy + 0.5) * RcpWorkSize;
	const float viewZ = Depth[dtid.xy];
	const float4 nr = NormalRough[dtid.xy];
	const float roughness = nr.w;

	// Rough surfaces and the sky (marked fully rough by the prep) keep the cubemap; skipping them early is what keeps matte scenes cheap.
	if (roughness >= RoughnessCutoff) {
		OutReflection[dtid.xy] = 0;
		return;
	}

	const float3 P = UVToViewPosition(uv, viewZ);
	const float3 N = nr.xyz;
	const float3 R = reflect(normalize(P), N);

	// Clip the ray to just in front of the near plane so it projects everywhere along its length.
	float maxT = MaxDistance;
	if (R.z < 0)
		maxT = min(maxT, (P.z - 1.0) / -R.z);

	// Steps grow quadratically: dense near the surface for contact detail, sparse further out.
	// A fixed 4x4 Bayer offset per pixel staggers the step positions between neighbours, so the
	// stair-stepping of long steps turns into a fine pattern the upsample filter removes instead of
	// coherent bands. It never changes between frames, so it adds no flicker.
	// The origin is pushed off the surface by a work pixel's footprint to avoid self-hits.
	static const float kBayer[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };
	const float dither = (kBayer[(dtid.y & 3) * 4 + (dtid.x & 3)] + 0.5) / 16.0;
	const float pixelSize = viewZ * abs(NDCToViewMul.y) * RcpWorkSize.y;
	const float3 origin = P + N * pixelSize;
	float prevT = 0;
	float hitT = -1;
	float2 hitUV = 0;
	[loop] for (uint s = 1; s <= StepCount; ++s)
	{
		const float f = (s - 1 + dither) / StepCount;
		const float t = maxT * f * f;
		const float3 q = origin + R * t;
		const float2 quv = ViewPositionToUV(q);
		if (any(quv < 0) || any(quv > 1))
			break;
		const float depthDiff = q.z - SceneZ(quv);
		// The window widens by how far the ray moved in depth this step, so long late steps
		// still catch surfaces without accepting everything behind them.
		if (depthDiff > 0 && depthDiff < Thickness + abs(R.z) * (t - prevT)) {
			// Binary refinement between the last step in front and this one behind.
			float lo = prevT, hi = t;
			[unroll] for (uint r = 0; r < kRefineSteps; ++r)
			{
				const float mid = 0.5 * (lo + hi);
				const float3 m = origin + R * mid;
				if (m.z - SceneZ(ViewPositionToUV(m)) > 0)
					hi = mid;
				else
					lo = mid;
			}
			// The refined point must still sit on the surface, not behind a foreground edge.
			const float3 h = origin + R * hi;
			hitUV = ViewPositionToUV(h);
			if (h.z - SceneZ(hitUV) < Thickness)
				hitT = hi;
			break;
		}
		prevT = t;
	}

	if (hitT < 0) {
		OutReflection[dtid.xy] = 0;
		return;
	}

	const float2 hitTexUV = WorkToTexUV(hitUV);
	const float3 hitN = NormalRough.SampleLevel(samplerPointClamp, hitTexUV, 0).xyz;
	const float hitZ = SceneZ(hitUV);

	// Cone footprint at the hit, in work pixels, picks the radiance mip (GGX alpha as the cone's tangent).
	const float alpha = roughness * roughness;
	const float footprint = hitT * alpha * WorkSize.y / (abs(NDCToViewMul.y) * max(hitZ, 1.0));
	const float mip = min(log2(max(footprint, 1.0)), kRadianceMips - 1);
	const float3 radiance = Radiance.SampleLevel(samplerLinearClamp, hitTexUV, mip).rgb;

	// Confidence: fade near the screen edges, near the end of the ray, on back-facing hits, and
	// toward the roughness cutoff, so the cubemap takes over smoothly instead of popping.
	const float2 edge = min(hitUV, 1 - hitUV);
	float confidence = saturate(min(edge.x, edge.y) / max(EdgeFade, 1e-3));
	confidence *= 1 - smoothstep(0.75, 1.0, hitT / MaxDistance);
	confidence *= saturate(-dot(hitN, R) * 4.0);
	confidence *= 1 - smoothstep(RoughnessCutoff * 0.7, RoughnessCutoff, roughness);

	OutReflection[dtid.xy] = float4(radiance * Strength, confidence);
}
