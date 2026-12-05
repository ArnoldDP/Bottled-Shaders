#ifndef WATER_EFFECTS_UNDERWATER_HLSLI
#define WATER_EFFECTS_UNDERWATER_HLSLI

namespace Underwater
{
	Texture2D<float4> Caustics : register(t65);

	static const float3 Spectrum = float3(8.8, 2.2, 1.0);
	static const float RefractionRatio = 1.0 / 1.333;
	static const float FogExtinction = 3.0;
	static const float MinVisibility = 64.0;
	static const float MaxDistance = 65536.0;
	static const float CausticsScale = 0.005;
	static const uint ShaftMip = 3;
	static const float ShaftPatternScale = 0.25;
	static const float ShaftPhaseG = 0.5;
	static const float ShaftScale = 0.25;
	static const float MaxSunRatio = 4.0;

	struct Segment
	{
		float start;
		float end;
	};

	float3 GetExtinction(float visibility)
	{
		const float3 spectrum = lerp(1.0, Spectrum, SharedData::waterEffectsSettings.ColorShift);
		return spectrum * (FogExtinction / max(visibility * SharedData::waterEffectsSettings.Clarity, MinVisibility));
	}

	Segment GetSegment(float3 direction, float distance, float surface)
	{
		Segment segment;
		if (surface > 0.0) {
			segment.start = 0.0;
			segment.end = direction.z > 1e-4 ? min(distance, surface / direction.z) : distance;
		} else {
			segment.start = direction.z < -1e-4 ? surface / direction.z : distance;
			segment.end = distance;
		}
		segment.end = max(segment.end, segment.start);
		return segment;
	}

	float GetPhase(float cosTheta)
	{
		const float g2 = ShaftPhaseG * ShaftPhaseG;
		return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * ShaftPhaseG * cosTheta, 1e-4), 1.5);
	}

	float LoadCaustics(float2 uv, uint2 size, uint mip)
	{
		const float2 texel = uv * float2(size) - 0.5;
		const float2 wrapped = texel - float2(size) * floor(texel / float2(size));
		const float2 corner = floor(wrapped);
		const float2 f = wrapped - corner;
		const uint2 a = min(uint2(corner), size - 1);
		const uint2 b = (a + 1) % size;
		const float c00 = Caustics.Load(int3(a.x, a.y, mip)).x;
		const float c10 = Caustics.Load(int3(b.x, a.y, mip)).x;
		const float c01 = Caustics.Load(int3(a.x, b.y, mip)).x;
		const float c11 = Caustics.Load(int3(b.x, b.y, mip)).x;
		return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
	}

	float GetShaftPattern(float2 position, uint2 size, uint mip, float pan)
	{
		const float2 uv = position * (CausticsScale * ShaftPatternScale * SharedData::waterCustomizationSettings.CausticsTiling);
		const uint2 mipSize = max(size >> mip, 1u);
		const float a = LoadCaustics(uv + float2(pan, 0.0), mipSize, mip);
		const float b = LoadCaustics(uv * -0.5 + float2(pan * 2.0, 0.0), mipSize, mip);
		return smoothstep(0.05, 0.45, min(a, b) * 2.0) * 2.0;
	}

	float GetSurface()
	{
		const float surface = SharedData::waterEffectsSettings.SurfaceHeight;
		return surface > -1e30 ? surface - FrameBuffer::CameraPosAdjust.z : SharedData::GetWaterData(0.0).w;
	}

	float3 GetShafts(float3 direction, Segment segment, float surface, float3 extinction, float pixelAngle)
	{
		const float3 toSun = SharedData::DirLightDirection.xyz;
		const uint steps = SharedData::waterEffectsSettings.ShaftSteps;
		const float end = min(segment.end, segment.start + SharedData::waterEffectsSettings.ShaftLength);
		if (toSun.z <= 0.0 || steps == 0 || end <= segment.start)
			return 0.0;
		const float3 travel = refract(-toSun, float3(0.0, 0.0, 1.0), RefractionRatio);
		if (travel.z >= -1e-3)
			return 0.0;
		uint width, height, levels;
		Caustics.GetDimensions(0, width, height, levels);
		if (levels <= ShaftMip || width == 0 || height == 0)
			return 0.0;
		const uint2 size = uint2(width, height);
		const float marchLength = end - segment.start;
		const float texelsPerUnit = CausticsScale * ShaftPatternScale * SharedData::waterCustomizationSettings.CausticsTiling * float(max(width, height));
		const float pan = frac(SharedData::Timer * 0.1 * SharedData::waterCustomizationSettings.CausticsSpeed);
		float3 sum = 0.0;
		[loop] for (uint i = 0; i < steps; i++)
		{
			const float u = (float(i) + 0.5) / float(steps);
			const float t = segment.start + marchLength * u * u;
			const float3 position = direction * t;
			const float below = surface - position.z;
			if (below <= 0.0)
				continue;
			const float path = below / -travel.z;
			const float3 entry = position - travel * path;
			const uint mip = min(max(uint(ceil(log2(max(t * pixelAngle * texelsPerUnit, 1.0)))), ShaftMip), levels - 1);
			const float pattern = GetShaftPattern(entry.xy + FrameBuffer::CameraPosAdjust.xy, size, mip, pan);
			sum += pattern * exp(-extinction * (path + t - segment.start)) * (2.0 * u);
		}
		const float scatter = dot(extinction, 1.0 / 3.0);
		return sum * (marchLength / float(steps) * scatter * ShaftScale * GetPhase(dot(-direction, travel)));
	}

	float GetSunRatio()
	{
		const float sun = Color::RGBToLuminance(max(SharedData::DirLightColor.xyz, 0.0));
		const float ambient = Color::RGBToLuminance(max(SharedData::GetAmbient(float3(0.0, 0.0, 1.0)), 0.0));
		return min(sun / max(ambient, 1e-3), MaxSunRatio);
	}

	float3 GetWorld(float2 uv, float rawDepth)
	{
		const float4 world = mul(FrameBuffer::CameraViewProjInverse, float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), rawDepth, 1.0));
		return world.xyz / world.w;
	}

	/**
	 * Water between the camera and the scene: colour absorbed per channel along the view ray
	 * (red first), light dimmed by the depth below the surface, in-scatter in the engine's
	 * underwater fog colour, and sun shafts traced back along the refracted sun direction to the
	 * caustic pattern at the surface. Replaces the engine's linear underwater fog.
	 */
	float3 Apply(float3 color, float2 uv, float rawDepth, bool sky, float3 fogColor, float visibility)
	{
		const float3 world = GetWorld(uv, rawDepth);
		const float3 direction = normalize(world);
		const float pixelAngle = length(normalize(GetWorld(uv + float2(SharedData::BufferDim.z, 0.0), rawDepth)) - direction);
		const float distance = sky ? MaxDistance : length(world);
		const float surface = GetSurface();
		const Segment segment = GetSegment(direction, distance, surface);
		const float span = segment.end - segment.start;
		if (span <= 0.0)
			return color;

		const float3 extinction = GetExtinction(visibility);
		const float3 transmittance = exp(-extinction * span);
		const float darkening = SharedData::waterEffectsSettings.DepthDarkening;
		const float sceneBelow = max(surface - direction.z * segment.end, 0.0);
		const float middleBelow = max(surface - direction.z * (segment.start + segment.end) * 0.5, 0.0);
		const float3 sceneLight = segment.end < distance ? 1.0 : exp(-extinction * (sceneBelow * darkening));
		const float3 medium = fogColor * exp(-extinction * (middleBelow * darkening));

		float3 result = color * sceneLight * transmittance + medium * (1.0 - transmittance);
		[branch] if (SharedData::waterEffectsSettings.ShaftIntensity > 0.0)
		{
			const float3 shafts = GetShafts(direction, segment, surface, extinction, pixelAngle);
			result += fogColor * shafts * (GetSunRatio() * SharedData::waterEffectsSettings.ShaftIntensity);
		}
		return result;
	}
}

#endif
