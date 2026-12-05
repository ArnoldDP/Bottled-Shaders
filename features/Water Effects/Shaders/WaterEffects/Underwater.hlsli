#ifndef WATER_EFFECTS_UNDERWATER_HLSLI
#define WATER_EFFECTS_UNDERWATER_HLSLI

namespace Underwater
{
	static const float3 Spectrum = float3(8.8, 2.2, 1.0);
	static const float RefractionRatio = 1.0 / 1.333;
	static const float FogExtinction = 3.0;
	static const float MinVisibility = 64.0;
	static const float MaxDistance = 65536.0;
	static const float ShaftFrequency = 1.0 / 160.0;
	static const float ShaftContrast = 2.5;
	static const float ShaftDrift = 0.15;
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

	float2 GetGradient(int2 cell)
	{
		uint h = asuint(cell.x) * 0x8da6b343u ^ asuint(cell.y) * 0xd8163841u;
		h ^= h >> 13;
		h *= 0x5bd1e995u;
		h ^= h >> 15;
		const float angle = float(h) * (6.28318531 / 4294967296.0);
		return float2(cos(angle), sin(angle));
	}

	float GetGradientNoise(float2 position)
	{
		const float2 cornerPosition = floor(position);
		const float2 f = position - cornerPosition;
		const float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
		const int2 corner = int2(cornerPosition);
		const float n00 = dot(GetGradient(corner), f);
		const float n10 = dot(GetGradient(corner + int2(1, 0)), f - float2(1.0, 0.0));
		const float n01 = dot(GetGradient(corner + int2(0, 1)), f - float2(0.0, 1.0));
		const float n11 = dot(GetGradient(corner + int2(1, 1)), f - 1.0);
		return lerp(lerp(n00, n10, w.x), lerp(n01, n11, w.x), w.y) * 1.41421356;
	}

	/**
	 * Light reaching the water below a point on the surface, mean 1. Each octave's contrast falls
	 * by 1 / sqrt(1 + (footprint / wavelength)^2), the spread of an average over that many features,
	 * so a sample standing for a wide patch of surface carries its averaged, flatter value.
	 */
	float GetShaftPattern(float2 position, float footprint, float time)
	{
		const float frequency = ShaftFrequency * SharedData::waterCustomizationSettings.CausticsTiling;
		const float2 coarse = position * frequency + time * float2(0.31, 0.17);
		const float2 fine = mul(float2x2(0.8, -0.6, 0.6, 0.8), position) * (frequency * 2.3) + time * float2(-0.23, 0.29);
		const float coarseContrast = rsqrt(1.0 + footprint * footprint * frequency * frequency);
		const float fineContrast = rsqrt(1.0 + footprint * footprint * frequency * frequency * 5.29);
		const float noise = GetGradientNoise(coarse) * (0.7 * coarseContrast) + GetGradientNoise(fine) * (0.3 * fineContrast);
		return max(1.0 + ShaftContrast * noise, 0.0);
	}

	float GetSurface()
	{
		const float surface = SharedData::waterEffectsSettings.SurfaceHeight;
		return surface > -1e30 ? surface - SharedData::waterEffectsSettings.EyePosition.z : SharedData::GetWaterData(0.0).w;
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
		const float marchLength = end - segment.start;
		const float drift = length(direction.xy - travel.xy * (direction.z / travel.z));
		const float time = SharedData::Timer * ShaftDrift * SharedData::waterCustomizationSettings.CausticsSpeed;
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
			const float stepFootprint = drift * marchLength * 2.0 * u / float(steps);
			const float pixelFootprint = t * pixelAngle;
			const float footprint = sqrt(stepFootprint * stepFootprint + pixelFootprint * pixelFootprint);
			const float pattern = GetShaftPattern(entry.xy + SharedData::waterEffectsSettings.EyePosition.xy, footprint, time);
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

	float3 GetDirection(float2 uv)
	{
		const float4 world = mul(SharedData::waterEffectsSettings.ViewProjInverse, float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.5, 1.0));
		return normalize(world.xyz / world.w);
	}

	/**
	 * Water between the camera and the scene: colour absorbed per channel along the view ray
	 * (red first), light dimmed by the depth below the surface, in-scatter in the engine's
	 * underwater fog colour, and sun shafts traced back along the refracted sun direction to the
	 * caustic pattern at the surface. Replaces the engine's linear underwater fog.
	 */
	float3 Apply(float3 color, float2 uv, float standardDepth, bool sky, float3 fogColor, float visibility)
	{
		const float3 direction = GetDirection(uv);
		const float3 forward = GetDirection(0.5);
		const float pixelAngle = length(GetDirection(uv + float2(SharedData::BufferDim.z, 0.0)) - direction);
		const float4 camera = SharedData::CameraData;
		const float viewDepth = camera.w / max(camera.x - standardDepth * camera.z, 1e-6);
		const float distance = sky ? MaxDistance : min(viewDepth / max(dot(direction, forward), 1e-3), MaxDistance);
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
