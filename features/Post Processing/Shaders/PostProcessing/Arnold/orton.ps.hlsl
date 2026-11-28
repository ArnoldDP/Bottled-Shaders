// Orton glow, ported from PENIS ENB enbeffectpostpass.fx (Sharp3 / Sharp4 / Sharp5).
// A wide blur of the image is saturated, tinted and laid back over the sharp image:
// screen blending makes a luminous haze, Contrast moves toward soft light which keeps
// darks dark. Runs on the display-referred image after grading, like the ENB postpass.

#include "PostProcessing/Arnold/arnold.hlsli"

Texture2D<float4> TexColor : register(t0);
Texture2D<float4> TexBlur : register(t1);

cbuffer OrtonCB : register(b1)
{
	float4 Params0;  // amount, radius, saturation, contrast
	float4 Params1;  // tint rgb, threshold
};

float3 OrtonBlur(Texture2D<float4> tex, float2 uv, float2 axis)
{
	float2 texel = TexelUV() * Params0.y;
	float3 sum = 0.0;
	float wsum = 0.0;
	[unroll] for (int i = -7; i <= 7; i++)
	{
		float w = exp(-(i * i) / (2.0 * 3.2 * 3.2));
		sum += tex.SampleLevel(SampLinear, uv + axis * texel * i, 0.0).xyz * w;
		wsum += w;
	}
	return sum / wsum;
}

float4 PS_BlurH(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 uv = TexUV(ViewUV(input.Position));
	return float4(OrtonBlur(TexColor, uv, float2(1.0, 0.0)), 1.0);
}

float4 PS_BlurV(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 uv = TexUV(ViewUV(input.Position));
	return float4(OrtonBlur(TexBlur, uv, float2(0.0, 1.0)), 1.0);
}

float4 PS_Composite(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 uv = TexUV(ViewUV(input.Position));
	float3 color = TexColor[uint2(input.Position.xy)].rgb;
	float3 blurred = TexBlur.SampleLevel(SampLinear, uv, 0.0).rgb;

	float amount = Params0.x;
	if (amount <= 0.0)
		return float4(color, 1.0);

	float bl = dot(blurred, LUMA709);
	float3 glow = saturate(lerp(bl.xxx, blurred, Params0.z)) * Params1.rgb;
	glow *= smoothstep(Params1.w, Params1.w + 0.25, bl);

	float3 c = saturate(color);
	float3 screen = 1.0 - (1.0 - c) * (1.0 - glow);
	float3 softlight = (1.0 - 2.0 * glow) * c * c + 2.0 * glow * c;
	float3 blended = lerp(screen, max(softlight, c), Params0.w);

	return float4(saturate(lerp(color, blended, amount)), 1.0);
}
