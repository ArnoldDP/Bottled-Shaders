// Arnold DOF, ported from PENIS ENB enbdepthoffield.fx.
// Thin-lens circle of confusion on a 36mm sensor, c = f^2 |S - P| / (N S (P - f)),
// using ENB's 0.5..750 depth-to-distance mapping times Depth Scale. Two techniques:
//   Cinematic: golden-angle disc gather with polygon aperture, highlight bokeh and
//              perspective shift, then a composite by the pixel's own radius
//   Simple:    separable jittered box blur, vertical pass fused with the composite
// Runs on the HDR scene before tonemapping, like ENB's depth of field.

#include "PostProcessing/Arnold/arnold.hlsli"

Texture2D<float4> TexColor : register(t0);
Texture2D<float4> TexBlur : register(t1);
Texture2D<float> TexFocusRaw : register(t2);
Texture2D<float> TexFocusPrev : register(t3);
Texture2D<float> TexFocus : register(t4);

cbuffer ArnoldDoFCB : register(b1)
{
	float4 Lens;      // focal length mm, f-number, depth scale, focus distance
	float4 Lens2;     // far blur, autofocus, focus time, protect plane depth (<0 = off)
	float4 Aperture;  // blades, roundness, rotation (radians), perspective shift
	float4 Bokeh;     // highlight threshold, highlight size, 1 / pre-exposure, debug view
	float4 Debug;     // shape preview size, reset history, -, -
};

#define DOF_SENSOR_WIDTH_MM 36.0
#define DOF_MAX_RADIUS_PX 32.0
#define DOF_BOKEH_GAIN 0.15
#define DOF_TAPS 24
#define DOF_HL_TAPS 12
#define DOF_BOX_TAPS 11
#define DOF_GOLDEN_ANGLE 2.39996323

float DOFDepthToMeters(float depth) { return EnbDistance(depth) * Lens.z; }
float DOFMetersToDepth(float meters) { return EnbDistanceToDepth(meters / Lens.z); }

float SceneLuma(float3 col)
{
	return dot(col, float3(0.299, 0.587, 0.114)) * Bokeh.z;
}

float DOFFocusDepth()
{
	if (Lens2.y < 0.5)
		return DOFMetersToDepth(Lens.w);
	float center = RawDepth(float2(0.5, 0.5));
	float left = RawDepth(float2(0.485, 0.5));
	float right = RawDepth(float2(0.515, 0.5));
	float up = RawDepth(float2(0.5, 0.485));
	float down = RawDepth(float2(0.5, 0.515));
	return (center * 2.0 + left + right + up + down) / 6.0;
}

float DOFSmoothedFocusMeters()
{
	return DOFDepthToMeters(TexFocus.Load(int3(0, 0, 0)));
}

bool DOFIsProtected(float depth)
{
	return Lens2.w >= 0.0 && depth <= Lens2.w;
}

float DOFLensRadiusPx(float depth, float focusMeters)
{
	float fl = Lens.x;
	float S = DOFDepthToMeters(depth) * 1000.0;
	float P = max(focusMeters * 1000.0, fl + 1.0);
	float coc = (fl * fl) * abs(S - P) / (max(Lens.y, 0.1) * max(S, 1.0) * (P - fl));
	if (S > P)
		coc *= Lens2.x;
	return 0.5 * coc / DOF_SENSOR_WIDTH_MM * ViewSize.x;
}

float DOFRadiusPx(float depth, float focusMeters)
{
	if (DOFIsProtected(depth))
		return 0.0;
	return min(DOFLensRadiusPx(depth, focusMeters), DOF_MAX_RADIUS_PX);
}

float4 PS_ReadFocus(FullscreenTriangleVSOutput input) : SV_Target
{
	float raw = DOFFocusDepth();
	return float4(raw, raw, raw, 1.0);
}

float4 PS_Focus(FullscreenTriangleVSOutput input) : SV_Target
{
	float raw = TexFocusRaw.Load(int3(0, 0, 0));
	if (Lens2.y < 0.5 || Debug.y > 0.5)
		return float4(raw, raw, raw, 1.0);
	float prev = TexFocusPrev.Load(int3(0, 0, 0));
	float blend = saturate(1.0 - exp(-max(Env.w, 0.0001) / max(Lens2.z, 0.001)));
	float smoothed = lerp(prev, raw, blend);
	return float4(smoothed, smoothed, smoothed, 1.0);
}

float DOFBokehWeight(float3 col)
{
	return 1.0 + max(SceneLuma(col) - Bokeh.x, 0.0) * (DOF_BOKEH_GAIN * 10.0);
}

float DOFKernelNoise(float2 pixelPos)
{
	float3 magic = float3(0.06711056, 0.00583715, 52.9829189);
	return frac(magic.z * frac(dot(pixelPos, magic.xy)));
}

float DOFApertureScale(float angle)
{
	float n = max(Aperture.x, 3.0);
	float sector = 6.28318530718 / n;
	float phase = fmod(angle - Aperture.z, sector);
	if (phase < 0.0)
		phase += sector;
	float polygon = cos(3.14159265359 / n) / cos(phase - 3.14159265359 / n);
	polygon *= sqrt(3.14159265359 / (0.5 * n * sin(sector)));
	return lerp(polygon, 1.0, Aperture.y);
}

float3 SampleColor(float2 viewUV)
{
	return TexColor.SampleLevel(SampLinear, TexUV(viewUV), 0.0).rgb;
}

float3 DOFGather(float2 viewUV, float3 centerCol, float2 pixelPos, float radiusPx, float focusMeters)
{
	float2 texel = ViewSize.zw;
	float noise = DOFKernelNoise(pixelPos) * 6.28318530718;

	float centerW = DOFBokehWeight(centerCol);
	float3 acc = centerCol * centerW;
	float wsum = centerW;

	[loop] for (int i = 0; i < DOF_TAPS; i++)
	{
		float r = sqrt((i + 0.5) / DOF_TAPS);
		float a = i * DOF_GOLDEN_ANGLE + noise;
		float shape = DOFApertureScale(a);
		float distPx = r * radiusPx * shape;
		float2 suv = viewUV + float2(cos(a), sin(a)) * distPx * texel;

		float sd = RawDepth(suv);
		float w = saturate(DOFRadiusPx(sd, focusMeters) - distPx + 1.0) * shape * shape;
		if (w > 0.0) {
			float3 col = SampleColor(suv);
			float bw = DOFBokehWeight(col) * w;
			acc += col * bw;
			wsum += bw;
		}
	}

	if (Bokeh.y > 1.001) {
		float hs = Bokeh.y;
		[loop] for (int j = 0; j < DOF_HL_TAPS; j++)
		{
			float r = sqrt(lerp(1.0, hs * hs, (j + 0.5) / DOF_HL_TAPS));
			float a = j * DOF_GOLDEN_ANGLE + noise + 1.7;
			float distPx = r * radiusPx * DOFApertureScale(a);
			float2 suv = viewUV + float2(cos(a), sin(a)) * distPx * texel;

			float3 col = SampleColor(suv);
			if (SceneLuma(col) > Bokeh.x) {
				float sd = RawDepth(suv);
				float w = saturate(DOFRadiusPx(sd, focusMeters) * hs - distPx + 1.0);
				float bw = DOFBokehWeight(col) * w;
				acc += col * bw;
				wsum += bw;
			}
		}
	}

	return acc / wsum;
}

float3 DOFDebugShape(float2 pixelPos, float3 col)
{
	float size = Debug.x;
	float2 p = (pixelPos - float2(24.0, 24.0)) / size * 2.0 - 1.0;
	if (max(abs(p.x), abs(p.y)) > 1.0)
		return col;
	if (max(abs(p.x), abs(p.y)) > 1.0 - 4.0 / size)
		return float3(0.6, 0.6, 0.6);
	float r = length(p) / (0.6 * DOFApertureScale(atan2(p.y, p.x)));
	return r <= 1.0 ? float3(0.95, 0.95, 0.95) : col * 0.2;
}

float3 DOFDebugView(float2 pixelPos, float3 source, float depth, float focusMeters)
{
	float3 planes = float3(DOFIsProtected(depth) ? 1.0 : 0.0, DOFLensRadiusPx(depth, focusMeters) < 0.5 ? 1.0 : 0.0, 0.0);
	// HDR scene: compress the luma so the overlay stays readable before tonemapping
	float luma = SceneLuma(source);
	luma = luma / (1.0 + luma);
	return DOFDebugShape(pixelPos, luma.xxx * 0.35 + planes * 0.65) / Bokeh.z;
}

// Cinematic pass 1: disc gather into the scratch target
float4 PS_DOFLow(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float3 sceneCol = TexColor[uint2(input.Position.xy)].rgb;
	if (Bokeh.w > 0.5)
		return float4(sceneCol, 1.0);

	float depth = RawDepth(viewUV);
	float focusMeters = DOFSmoothedFocusMeters();
	float radiusPx = DOFRadiusPx(depth, focusMeters);
	if (radiusPx <= 0.0)
		return float4(sceneCol, 1.0);

	float2 gatherUV = viewUV;
	if (Aperture.w != 0.0) {
		float side = DOFDepthToMeters(depth) > focusMeters ? 1.0 : -1.0;
		gatherUV = 0.5 + (viewUV - 0.5) * (1.0 - Aperture.w * side * saturate(radiusPx / DOF_MAX_RADIUS_PX));
	}

	float3 centerCol = SampleColor(gatherUV);
	return float4(DOFGather(gatherUV, centerCol, input.Position.xy, radiusPx, focusMeters), 1.0);
}

// Cinematic pass 2: blend toward the blur by the pixel's own radius
float4 PS_DOFComposite(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float4 source = TexColor[uint2(input.Position.xy)];
	float depth = RawDepth(viewUV);
	float focusMeters = DOFSmoothedFocusMeters();

	if (Bokeh.w > 0.5)
		return float4(DOFDebugView(input.Position.xy, source.rgb, depth, focusMeters), 1.0);

	float radiusPx = DOFRadiusPx(depth, focusMeters);
	if (radiusPx <= 0.0)
		return source;

	float3 blur = TexBlur[uint2(input.Position.xy)].rgb;
	source.rgb = lerp(source.rgb, blur, saturate(radiusPx));
	return source;
}

float3 DOFBoxLine(Texture2D<float4> src, float2 viewUV, float2 pixelPos, float radiusPx, float focusMeters, float2 axis, float seed)
{
	float2 texel = ViewSize.zw;
	float halfWidth = radiusPx * 0.886;
	float jitter = DOFKernelNoise(pixelPos + seed) - 0.5;

	float3 acc = 0.0;
	float wsum = 0.0;

	[loop] for (int i = 0; i < DOF_BOX_TAPS; i++)
	{
		float t = (i + 0.5 + jitter) / DOF_BOX_TAPS * 2.0 - 1.0;
		float offsetPx = t * halfWidth;
		float2 suv = viewUV + axis * offsetPx * texel;
		float sd = RawDepth(suv);
		float w = saturate(DOFRadiusPx(sd, focusMeters) - abs(offsetPx) + 1.0);
		if (w > 0.0) {
			float3 col = src.SampleLevel(SampLinear, TexUV(suv), 0.0).rgb;
			w *= DOFBokehWeight(col);
			acc += col * w;
			wsum += w;
		}
	}

	if (Bokeh.y > 1.001) {
		float hs = Bokeh.y;
		[loop] for (int j = 0; j < 6; j++)
		{
			float side = (j & 1) ? 1.0 : -1.0;
			float t = lerp(1.0, hs, ((j >> 1) + 0.5) / 3.0);
			float offsetPx = side * t * halfWidth;
			float2 suv = viewUV + axis * offsetPx * texel;
			float3 col = src.SampleLevel(SampLinear, TexUV(suv), 0.0).rgb;
			if (SceneLuma(col) > Bokeh.x) {
				float sd = RawDepth(suv);
				float w = saturate(DOFRadiusPx(sd, focusMeters) * hs - abs(offsetPx) + 1.0);
				w *= DOFBokehWeight(col);
				acc += col * w;
				wsum += w;
			}
		}
	}

	return wsum > 0.0001 ? acc / wsum : src.SampleLevel(SampLinear, TexUV(viewUV), 0.0).rgb;
}

// Simple pass 1: horizontal box into the scratch target
float4 PS_BoxH(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float3 centerCol = TexColor[uint2(input.Position.xy)].rgb;
	if (Bokeh.w > 0.5)
		return float4(centerCol, 1.0);

	float depth = RawDepth(viewUV);
	float focusMeters = DOFSmoothedFocusMeters();
	float radiusPx = DOFRadiusPx(depth, focusMeters);
	if (radiusPx <= 0.0)
		return float4(centerCol, 1.0);

	return float4(DOFBoxLine(TexColor, viewUV, input.Position.xy, radiusPx, focusMeters, float2(1.0, 0.0), 0.0), 1.0);
}

// Simple pass 2: vertical box fused with the composite
float4 PS_BoxVComposite(FullscreenTriangleVSOutput input) : SV_Target
{
	float2 viewUV = ViewUV(input.Position);
	float4 source = TexColor[uint2(input.Position.xy)];
	float depth = RawDepth(viewUV);
	float focusMeters = DOFSmoothedFocusMeters();

	if (Bokeh.w > 0.5)
		return float4(DOFDebugView(input.Position.xy, source.rgb, depth, focusMeters), 1.0);

	float radiusPx = DOFRadiusPx(depth, focusMeters);
	if (radiusPx <= 0.0)
		return source;

	float3 blur = DOFBoxLine(TexBlur, viewUV, input.Position.xy, radiusPx, focusMeters, float2(0.0, 1.0), 17.0);
	source.rgb = lerp(source.rgb, blur, saturate(radiusPx));
	return source;
}
