// Split tone (PENIS ENB enbeffect.fx) and the final print stage: print black / white
// levels, film grain and output dither (enbeffectpostpass.fx PS_ColorGrade).
// Display-referred, after grading.

#include "PostProcessing/Arnold/arnold.hlsli"

Texture2D<float4> TexColor : register(t0);

cbuffer FilmCB : register(b1)
{
	// split tone
	float4 ShadowTint;     // rgb, amount
	float4 HighlightTint;  // rgb, amount
	float4 SplitParams;    // balance, -, -, -
	// print
	float4 BlackTint;      // rgb (normalised to unit luma on the CPU), black level
	float4 PrintParams;    // white level, enable print, enable grain, enable dither
	// grain
	float4 GrainParams;    // amount, size, midtone bias, colour amount
	float4 GrainParams2;   // fps, dither bit depth, -, -
};

float4 PS_SplitTone(FullscreenTriangleVSOutput input) : SV_Target
{
	float3 color = TexColor[uint2(input.Position.xy)].rgb;
	float balance = SplitParams.x;

	float l = saturate(dot(color, LUMA709));
	float t = l < balance ? 0.5 * l / balance : 0.5 + 0.5 * (l - balance) / (1.0 - balance);
	t = smoothstep(0.0, 1.0, t);
	float wshadow = (1.0 - t) * (1.0 - t);
	float whighlight = t * t;

	// chroma only: subtract the tint's own luma so brightness stays put
	float3 shadowshift = ShadowTint.rgb - dot(ShadowTint.rgb, LUMA709);
	float3 highlightshift = HighlightTint.rgb - dot(HighlightTint.rgb, LUMA709);

	color += shadowshift * ShadowTint.w * wshadow + highlightshift * HighlightTint.w * whighlight;
	return float4(saturate(color), 1.0);
}

float GrainValueNoise(float2 p)
{
	float2 i = floor(p);
	float2 f = frac(p);
	float2 u = f * f * (3.0 - 2.0 * f);
	float a = GrainHash(i);
	float b = GrainHash(i + float2(1.0, 0.0));
	float c = GrainHash(i + float2(0.0, 1.0));
	float d = GrainHash(i + float2(1.0, 1.0));
	return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 2.0 - 1.0;
}

float GrainLayer(float2 pixel, float2 offset)
{
	float size = max(GrainParams.y, 0.5);
	float g = GrainValueNoise(pixel / size + offset) * 0.7;
	g += GrainValueNoise(pixel / (size * 0.5) + offset * 1.7 + 31.7) * 0.3;
	return g * 2.2;
}

float3 FilmGrain(float3 color, float2 pixel)
{
	float amount = GrainParams.x;
	if (amount <= 0.0)
		return color;

	// hold each grain pattern for one film frame
	float frame = floor(Env.z * max(GrainParams2.x, 1.0));
	float2 offset = float2(GrainHash(float2(frame, 1.3)), GrainHash(float2(frame, 7.9))) * 512.0;

	float mono = GrainLayer(pixel, offset);
	float3 grain = mono.xxx;
	if (GrainParams.w > 0.0) {
		float3 chroma = float3(GrainLayer(pixel, offset + 113.1), GrainLayer(pixel, offset + 271.3), GrainLayer(pixel, offset + 389.7));
		grain = lerp(grain, chroma, GrainParams.w * 0.5);
	}

	float l = saturate(dot(color, LUMA709));
	float response = lerp(1.0, 4.0 * l * (1.0 - l), GrainParams.z);
	return color + grain * amount * response;
}

float3 OutputDither(float2 pixel)
{
	float stepSize = 1.0 / (exp2(GrainParams2.y) - 1.0);
	// ENB: frac(Timer.x * 1024) * 1024, Timer.x = seconds / 16777.216
	float frame = frac(Env.z * (1024.0 / 16777.216)) * 1024.0;
	float3 a = float3(GrainHash(pixel + frame), GrainHash(pixel + frame + 17.3), GrainHash(pixel + frame + 41.9));
	float3 b = float3(GrainHash(pixel - frame + 5.7), GrainHash(pixel - frame + 29.1), GrainHash(pixel - frame + 63.7));
	return (a - b) * stepSize;
}

float4 PS_Print(FullscreenTriangleVSOutput input) : SV_Target
{
	float3 color = TexColor[uint2(input.Position.xy)].rgb;
	float2 pixel = input.Position.xy;

	if (PrintParams.y > 0.5) {
		float3 lo = BlackTint.w * BlackTint.rgb;
		color = lo + saturate(color) * (PrintParams.x - lo);
	}
	if (PrintParams.z > 0.5)
		color = saturate(FilmGrain(color, pixel));
	if (PrintParams.w > 0.5)
		color = saturate(color + OutputDither(pixel));

	return float4(color, 1.0);
}
