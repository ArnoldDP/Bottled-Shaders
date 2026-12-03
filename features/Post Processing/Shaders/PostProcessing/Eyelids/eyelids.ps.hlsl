// Eyelids: the upper lid comes down (and the lower one up a little) as Closure rises. Both lids are gentle
// arcs; under them the view darkens, and just inside them the lashes blur it, mostly up and down.

#include "PostProcessing/fullscreen.hlsli"

Texture2D<float4> TexColor : register(t0);

cbuffer EyelidsCB : register(b1)
{
	float4 Params0;  // closure 0-1, darkness, edge softness, lash blur radius in pixels
	float4 Params1;  // rcp dynamic resolution xy, aspect ratio (width / height), unused
};

float3 Fetch(int2 p, int2 size)
{
	return TexColor[clamp(p, int2(0, 0), size - 1)].rgb;
}

float4 main(FullscreenTriangleVSOutput input) : SV_Target
{
	const int2 tid = int2(input.Position.xy);
	const float2 rcpRes = Params1.xy;
	const int2 size = int2(round(1.0f / rcpRes));
	const float closure = saturate(Params0.x);
	const float soft = max(Params0.z, 0.01f);

	// centred, aspect-correct: x across the screen, y down, half-height 0.5
	const float2 uv = (tid + 0.5f) * rcpRes;
	const float aspect = Params1.z;
	const float2 p = (uv - 0.5f) * float2(aspect, 1.0f);
	const float edge = saturate(abs(p.x) / (0.5f * aspect));

	// lid lines, curved so the corners close first
	const float c = closure * closure * (3.0f - 2.0f * closure);
	const float upper = -lerp(0.85f, -0.04f, c) * (1.0f - 0.45f * edge * edge);
	const float lower = lerp(0.85f, 0.06f, c) * (1.0f - 0.45f * edge * edge);
	const float d = min(p.y - upper, (lower - p.y) * 1.4f);  // > 0 inside the opening

	float3 color = TexColor[tid].rgb;

	// lashes: a soft, mostly vertical blur just inside the lid
	const float lash = exp(-max(d, 0.0f) / (soft * 0.35f)) * saturate(c * 2.0f);
	const float radius = Params0.w * lash;
	[branch] if (radius > 0.5f)
	{
		float3 sum = color;
		[unroll] for (int i = 1; i <= 4; ++i)
		{
			const float t = i / 4.0f;
			const int2 o = int2(round(float2(0.3f, 1.0f) * radius * t));
			const int2 o2 = int2(round(float2(-0.3f, 1.0f) * radius * t));
			sum += Fetch(tid + o, size) + Fetch(tid - o, size) + Fetch(tid + o2, size) + Fetch(tid - o2, size);
		}
		color = lerp(color, sum / 17.0f, saturate(lash * 1.5f));
		color *= 1.0f - 0.12f * lash;  // the lashes shade it a touch too
	}

	// the lid itself
	const float under = 1.0f - smoothstep(-soft * 0.15f, soft, d);
	color *= 1.0f - Params0.y * under * saturate(closure * 4.0f);

	return float4(color, 1);
}
