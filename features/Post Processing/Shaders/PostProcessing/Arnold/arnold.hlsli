// Shared helpers for the effects ported from the PENIS ENB preset.
// ENB gives every effect file ScreenSize, Timer, ENightDayFactor, EInteriorFactor and
// a standard (non-reversed) [0,1] depth buffer; ArnoldFrame carries the same here so
// the ported maths stays as it was in the .fx files.

#ifndef ARNOLD_HLSLI
#define ARNOLD_HLSLI

#include "PostProcessing/fullscreen.hlsli"

cbuffer ArnoldFrame : register(b2)
{
	float4 ViewSize;     // dynamic viewport w, h, 1/w, 1/h
	float4 ColorScale;   // viewUV -> texture UV scale (xy), full colour texel size (zw)
	float4 DepthParams;  // depth extent in texels (xy), reverse-Z, has depth
	float4 CameraData;   // far, near, far - near, far * near
	float4 Env;          // ENightDayFactor, EInteriorFactor, seconds, frame time
};

SamplerState SampPoint : register(s0);
SamplerState SampLinear : register(s1);

static const float3 LUMA709 = float3(0.2125, 0.7154, 0.0721);

#define ENightDayFactor (Env.x)
#define EInteriorFactor (Env.y)
#define TOD3(day, night, interior) lerp(lerp(night, day, ENightDayFactor), interior, EInteriorFactor)

// 0..1 across the visible (dynamic-resolution) viewport, from SV_Position
float2 ViewUV(float4 position)
{
	return position.xy * ViewSize.zw;
}

// texture UV for a full-size (or proportionally scaled) texture, from a view UV
float2 TexUV(float2 viewUV)
{
	return min(viewUV, 1.0) * ColorScale.xy;
}

// One view-space texel, as a texture-UV offset (what ENB's ScreenSize.y / aspect gave)
float2 TexelUV()
{
	return ViewSize.zw * ColorScale.xy;
}

Texture2D<float> TexDepth : register(t7);

// Standard-convention raw depth (0 near .. 1 far plane), whatever the game's depth
// convention is: ENB tuning values (protection plane, sky cutoff) are on this scale.
float RawDepth(float2 viewUV)
{
	if (DepthParams.w < 0.5)
		return 0.5;
	int2 p = clamp(int2(saturate(viewUV) * DepthParams.xy), 0, int2(DepthParams.xy) - 1);
	float d = TexDepth.Load(int3(p, 0));
	return DepthParams.z > 0.5 ? 1.0 - d : d;
}

// ENB's pseudo distance (near 0.5, far 750), same as the .fx files used for focus,
// sharpen distance masking and the DOF lens model
float EnbDistance(float rawDepth)
{
	const float n = 0.5, f = 750.0;
	return (2.0 * n * f) / max(f + n - rawDepth * (f - n), 0.0001);
}

float EnbDistanceToDepth(float dist)
{
	const float n = 0.5, f = 750.0;
	float z = max(dist, 0.0001);
	return saturate((f + n - (2.0 * n * f) / z) / (f - n));
}

float GrainHash(float2 p)
{
	float3 p3 = frac(float3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return frac((p3.x + p3.y) * p3.z);
}

#endif
