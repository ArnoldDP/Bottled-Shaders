#include "Common/Color.hlsli"

Texture2D<float4> SceneCopy : register(t0);
RWTexture2D<float4> Scene : register(u0);

cbuffer MapWeatherGradeCB : register(b0)
{
	float4 TintColor;
	float4 GradeParams;
};

[numthreads(8, 8, 1)] void main(uint3 dispatchID : SV_DispatchThreadID) {
	if (any(dispatchID.xy >= uint2(GradeParams.zw)))
		return;

	const float4 color = SceneCopy[dispatchID.xy];
	const float luminance = Color::RGBToLuminance(color.rgb);
	const float3 tintHue = TintColor.rgb / max(Color::RGBToLuminance(TintColor.rgb), 1e-4f);
	float3 graded = lerp(luminance.xxx, color.rgb, GradeParams.x);
	graded = lerp(graded, luminance * tintHue, TintColor.w);
	Scene[dispatchID.xy] = float4(graded * GradeParams.y, color.a);
}
