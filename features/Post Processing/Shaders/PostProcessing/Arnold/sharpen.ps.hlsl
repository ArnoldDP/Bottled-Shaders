// Chromatic aberration, filmic anamorphic sharpen and LumaSharpen, ported from
// PENIS ENB enbeffectpostpass.fx (Sharp, Sharp1, Sharp2).
//
// LumaSharpen is based on SweetFX/ReShade's LumaSharpen by CeeJay.dk:
//   The MIT License (MIT) Copyright (c) 2014 CeeJayDK
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this
//   software and associated documentation files (the "Software"), to deal in the Software
//   without restriction, including without limitation the rights to use, copy, modify,
//   merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following
//   conditions: The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
// Anamorphic sharpen after fubax shaders.

#include "PostProcessing/Arnold/arnold.hlsli"

Texture2D<float4> TexColor : register(t0);
Texture2D<float4> TexBloom : register(t3);

cbuffer SharpenCB : register(b1)
{
	float4 CAParams;    // amount, edge curve, -, -
	float4 FASParams;   // strength H, strength V, range, clamp
	float4 FASParams2;  // highlight protect, -, -, -
	float4 LSParams;    // strength, clamp, offset bias, -
	float4 MaskBloom;   // enable, threshold, bloom scale, has bloom
	float4 MaskShadow;  // enable, threshold, -, -
	float4 MaskDist;    // enable, start, end, debug
};

float SharpenMask(float3 baseColor, float2 viewUV)
{
	float mask = 1.0;

	if (MaskBloom.x > 0.5 && MaskBloom.w > 0.5) {
		float bloomLuma = dot(TexBloom.SampleLevel(SampLinear, TexUV(viewUV), 0.0).xyz, LUMA709) * MaskBloom.z;
		mask *= 1.0 - smoothstep(MaskBloom.y * 0.5, MaskBloom.y, bloomLuma);
	}

	if (MaskShadow.x > 0.5) {
		float luma = dot(baseColor, LUMA709);
		mask *= smoothstep(0.0, max(MaskShadow.y, 0.0001), luma);
	}

	if (MaskDist.x > 0.5 && DepthParams.w > 0.5) {
		float dist = EnbDistance(RawDepth(viewUV));
		mask *= 1.0 - smoothstep(MaskDist.y, max(MaskDist.z, MaskDist.y + 0.01), dist);
	}

	return mask;
}

float4 PS_ChromaticAberration(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float2 cc = viewUV - 0.5;
	float dist = saturate(length(cc) * 1.4142136);
	float strength = CAParams.x * pow(dist, CAParams.y);
	float2 dir = cc / max(length(cc), 0.0001);

	float r = TexColor.SampleLevel(SampLinear, TexUV(viewUV - dir * strength), 0.0).x;
	float g = TexColor[uint2(input.Position.xy)].y;
	float b = TexColor.SampleLevel(SampLinear, TexUV(viewUV + dir * strength), 0.0).z;
	return float4(r, g, b, 1.0);
}

float4 PS_Anamorphic(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float2 uv = TexUV(viewUV);
	float2 texel = TexelUV();
	float3 center = TexColor[uint2(input.Position.xy)].rgb;

	float range = FASParams.z;
	float3 left = TexColor.SampleLevel(SampLinear, uv - float2(texel.x * range, 0.0), 0.0).rgb;
	float3 right = TexColor.SampleLevel(SampLinear, uv + float2(texel.x * range, 0.0), 0.0).rgb;
	float3 up = TexColor.SampleLevel(SampLinear, uv - float2(0.0, texel.y * range), 0.0).rgb;
	float3 down = TexColor.SampleLevel(SampLinear, uv + float2(0.0, texel.y * range), 0.0).rgb;

	float3 highpassH = center - (left + right) * 0.5;
	float3 highpassV = center - (up + down) * 0.5;
	float3 delta = highpassH * FASParams.x + highpassV * FASParams.y;

	float centerLuma = dot(center, LUMA709);
	delta *= 1.0 - smoothstep(FASParams2.x, 1.0, centerLuma);
	float mask = SharpenMask(center, viewUV);
	delta *= mask;
	delta = clamp(delta, -FASParams.w, FASParams.w);

	float3 res = center + delta;
	if (MaskDist.w > 0.5)
		res = mask.xxx;
	return float4(res, 1.0);
}

float4 PS_LumaSharpen(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float2 uv = TexUV(viewUV);
	float2 texel = TexelUV();
	float3 ori = TexColor[uint2(input.Position.xy)].rgb;
	float bias = LSParams.z;

	float3 blurA = TexColor.SampleLevel(SampLinear, uv + float2(bias, bias) * texel, 0.0).rgb;
	float3 blurB = TexColor.SampleLevel(SampLinear, uv + float2(-bias, -bias) * texel, 0.0).rgb;
	float3 blurC = TexColor.SampleLevel(SampLinear, uv + float2(bias, -bias) * texel, 0.0).rgb;
	float3 blurD = TexColor.SampleLevel(SampLinear, uv + float2(-bias, bias) * texel, 0.0).rgb;
	float3 blur = (blurA + blurB + blurC + blurD) * 0.25;

	float sharpDiff = (dot(ori, LUMA709) - dot(blur, LUMA709)) * LSParams.x;
	sharpDiff = clamp(sharpDiff, -LSParams.y, LSParams.y);
	sharpDiff *= SharpenMask(ori, viewUV);
	return float4(ori + sharpDiff, 1.0);
}
