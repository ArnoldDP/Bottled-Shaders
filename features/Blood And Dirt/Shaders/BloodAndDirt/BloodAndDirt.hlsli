#ifndef __BLOOD_AND_DIRT_HLSLI__
#define __BLOOD_AND_DIRT_HLSLI__

namespace BloodAndDirt
{
	static const uint MaxSplats = 8;

	cbuffer BloodAndDirtPerDraw : register(b9)
	{
		float4 Params;
		float4 Look;
		float4 Splats[MaxSplats];
		float4 SplatData[MaxSplats];
		float4 SplatAxis[MaxSplats];
	};

	bool IsActive()
	{
		return Look.x > 0.0 || Look.y > 0.0;
	}

	float2 Hash2(uint3 key)
	{
		uint3 bits = Random::pcg3d(key);
		return float2(bits.xy & 0xFFFFu) / 65535.0;
	}

	void Apply(float3 bindPosition, float3 worldPosition, float3 viewDirection, inout float3 albedo, out float dirt, out float blood, out float wet)
	{
		float3 local = bindPosition;
		float height = max(Params.w, 32.0);
		float h = saturate(local.z / height);
		float3 p = local * (128.0 / height) + Look.z * 17.0;
		float pixel = max(length(fwidth(local)), 1e-3);
		float3 bindFace = cross(ddx(local), ddy(local));
		float faceSign = dot(cross(ddx(worldPosition), ddy(worldPosition)), viewDirection) < 0.0 ? -1.0 : 1.0;
		float3 bindNormal = bindFace * (faceSign * rsqrt(max(dot(bindFace, bindFace), 1e-12)));

		float low = Random::perlinNoise(p * 0.045);
		float streak = Random::perlinNoise(float3(p.xy * 0.5, p.z * 0.09) + 57.0);
		float grain = Random::perlinNoise(p * 0.9 + 11.0);
		float pores = Random::perlinNoise(p * 2.6 + 5.0);
		float dirtAmount = saturate(lerp(Params.y, Params.x, smoothstep(0.22, 0.5, h)) + Params.y * 0.35 * (1.0 - smoothstep(0.0, 0.15, h)));
		float zone = lerp(1.0, 0.45, smoothstep(0.25, 0.6, h)) * lerp(1.0, 0.35, smoothstep(0.8, 0.9, h));
		float field = low * 3.2 + streak * 0.8 + grain * 1.1;
		float threshold = lerp(1.5, -0.6, dirtAmount * zone);
		float smudge = smoothstep(threshold - 0.9, threshold + 0.9, field);
		float specks = lerp(0.65, 1.0, saturate(0.5 + pores * 1.8 + grain * 0.6));
		dirt = saturate(smudge * specks * saturate(dirtAmount * 3.0) * Look.x);

		float ragged = Random::perlinNoise(p * 0.11 + 7.0);
		float fleck = Random::perlinNoise(p * 0.42 + 19.0);
		blood = 0.0;
		wet = 0.0;
		float thickness = 0.0;
		float nearWound = 0.0;
		uint count = min((uint)(Look.w + 0.5), MaxSplats);
		[loop] for (uint i = 0; i < count; i++)
		{
			float radius = max(Splats[i].w, 1.0);
			float3 offset = local - Splats[i].xyz;
			if (dot(offset, offset) > radius * radius * 9.0)
				continue;
			float3 axis = SplatAxis[i].xyz;
			float runny = SplatData[i].y;
			float seed = SplatData[i].z;
			float along = dot(offset, axis) / radius;
			float3 lateral = offset - axis * dot(offset, axis);
			float3 basis = normalize(cross(axis, abs(axis.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
			float slashSin, slashCos;
			sincos(seed * 2.399, slashSin, slashCos);
			float3 slash = basis * slashCos + cross(axis, basis) * slashSin;
			float2 q = float2(dot(lateral, slash), dot(lateral, cross(axis, slash))) / radius;
			float edge = max(0.05, 1.5 * pixel / radius);
			float facing = dot(bindNormal, axis);
			float turn = 1.0 - smoothstep(0.05, 0.5, facing);

			float2 ring = q * rsqrt(max(dot(q, q), 1e-6));
			float lobes = Random::perlinNoise(float3(ring * 1.8, seed * 7.0));
			float spines = pow(saturate(Random::perlinNoise(float3(ring * 8.0, seed * 11.0 + 3.0)) * 2.4), 4.0);
			float spineLength = 0.15 + 0.35 * saturate(Random::perlinNoise(float3(ring * 3.0, seed * 5.0 + 41.0)) * 2.0 + 0.5);
			float core = length(float2(q.x / 1.7, q.y * 1.2)) - ragged * 0.18 - fleck * 0.08 - lobes * 0.3 - spines * spineLength * saturate(length(q) * 1.5) + turn * 0.9;
			float body = saturate((0.75 - core) / edge);
			float smear = Random::perlinNoise(float3(q.x * 1.4, q.y * 7.0, seed * 13.0));
			float bodyThickness = saturate((0.75 - core) * 2.4) * saturate(0.6 + smear * 1.4 + fleck * 0.6);
			float fringe = saturate((1.05 - core) * 3.0) * saturate(0.5 + fleck * 1.5 + ragged) * 0.22;

			float drops = 0.0;
			float dropThickness = 0.0;
			uint seedBits = asuint(seed * 4096.0 + float(i));
			[loop] for (uint k = 0; k < 14; k++)
			{
				float2 r0 = Hash2(uint3(seedBits, k, 0x51u));
				float2 r1 = Hash2(uint3(seedBits, k, 0xA7u));
				float angle = r0.x < 0.65 ? (r0.y - 0.5) * 1.4 + ((k & 1u) ? Math::PI : 0.0) : r0.y * Math::TAU;
				float reach = lerp(0.95, 2.4, r1.x * r1.x);
				float size = lerp(0.05, 0.16, r1.y) * saturate(1.3 - reach * 0.35);
				float2 direction;
				sincos(angle, direction.y, direction.x);
				float2 rel = q - direction * reach;
				float stretch = 1.0 + (reach - 0.85) * 1.5;
				float dropDistance = length(float2(dot(rel, direction) / stretch, dot(rel, float2(-direction.y, direction.x))));
				float drop = saturate((size - dropDistance) / edge);
				drops = max(drops, drop);
				dropThickness = max(dropThickness, drop * saturate(size * 6.0));
			}

			float column = Random::perlinNoise(float3(lateral.x * 0.8 + seed * 9.0, lateral.y * 0.8, 1.7));
			float dripReach = radius * (0.35 + 1.0 * (1.0 - runny));
			float dripWidth = 1.0 - length(lateral.xy) / (radius * 0.4);
			float drip = saturate((column - 0.25) * 5.0) * saturate(dripWidth / max(edge * 0.6, 0.05)) * step(lateral.z, 0.0) * saturate((dripReach + lateral.z) / (radius * 0.35));

			float side = smoothstep(-0.2, 0.15, facing) * (1.0 - smoothstep(2.5, 4.0, abs(along)));
			float strength = SplatData[i].x * side;
			float mask = max(max(body, fringe), max(drops * 0.95, drip * 0.85)) * strength;
			blood = max(blood, mask);
			thickness = max(thickness, max(max(bodyThickness * body, dropThickness), drip * 0.45) * strength);
			wet = max(wet, mask * runny);
			nearWound = max(nearWound, saturate(1.0 - length(q) / 3.0) * strength);
		}
		[branch] if (Params.z > 0.01 && nearWound > 0.01)
		{
			float3 cellPosition = p * 0.55;
			float3 cell = floor(cellPosition);
			uint3 cellKey = uint3(asint(cell) + 4096) ^ uint3(asuint(Look.z), 0x2C1Bu, 0x91E3u);
			float2 r0 = Hash2(cellKey);
			float2 r1 = Hash2(cellKey + 17u);
			float3 centre = 0.5 + (float3(r0.y, r1.x, r1.y) - 0.5) * 0.45;
			float dotRadius = lerp(0.07, 0.24, r1.x * r1.y);
			float cellPixel = max(pixel * (128.0 / height) * 0.55, 0.02);
			float speck = saturate((dotRadius - length(frac(cellPosition) - centre)) / (cellPixel * 1.2)) * step(r0.x, Params.z * nearWound * 0.5);
			blood = max(blood, speck * 0.85);
			thickness = max(thickness, speck * 0.3);
		}
		blood = saturate(blood * Look.y);
		wet = saturate(wet * Look.y);

		float3 earth = ColorManagement::DiffuseToWorking(float3(0.7, 0.6, 0.47)) * lerp(0.85, 1.1, grain * 0.5 + 0.5);
		albedo *= lerp(1.0.xxx, earth, saturate(dirt * 0.8));

		float wetRatio = blood > 1e-3 ? saturate(wet / blood) : 0.0;
		float3 stainTint = ColorManagement::DiffuseToWorking(lerp(float3(0.5, 0.15, 0.12), float3(0.58, 0.1, 0.08), wetRatio));
		float3 deepBlood = lerp(Color::Albedo(ColorManagement::DiffuseToWorking(float3(0.075, 0.008, 0.006))), Color::Albedo(ColorManagement::DiffuseToWorking(float3(0.1, 0.002, 0.002))), wetRatio);
		albedo = lerp(albedo, lerp(albedo * stainTint, deepBlood, saturate(thickness * 1.2)), blood);
	}
}

#endif
