#ifndef ICE_COVER_HLSLI
#define ICE_COVER_HLSLI

namespace IceCover
{
	Texture2D<float4> LandHeights : register(t49);

	static const float LandSpacing = 128.0;
	static const int WaterScale = 4;
	static const float WaterSpacing = LandSpacing / WaterScale;
	static const float NoLand = -1.0e6;
	static const int BlockVertices = 32;
	static const int BlockTexels = BlockVertices * WaterScale;

	int GetWaterSize()
	{
		return int(SharedData::iceCoverSettings.LandSize) * WaterScale;
	}

	uint2 GetLandWrap()
	{
		const int size = GetWaterSize();
		const int2 wrap = SharedData::iceCoverSettings.LandOrigin * WaterScale % size;
		return uint2(wrap + size * int2(wrap < 0));
	}

	float4 LoadLand(int2 texel)
	{
		const uint size = uint(GetWaterSize());
		uint2 stored = uint2(texel) + GetLandWrap();
		stored -= size * uint2(stored >= size);
		const uint2 block = stored / uint(BlockTexels);
		const uint index = block.y * (SharedData::iceCoverSettings.LandSize / uint(BlockVertices)) + block.x;
		if (((SharedData::iceCoverSettings.ValidBlocks[index >> 7][(index >> 5) & 3] >> (index & 31)) & 1) == 0)
			return NoLand;
		return LandHeights.Load(int3(stored, 0));
	}

	float GetPlacedWater(float2 position, SamplerState gatherSampler)
	{
		const int size = GetWaterSize();
		const int2 texel = int2(floor(position / WaterSpacing)) - SharedData::iceCoverSettings.LandOrigin * WaterScale;
		if (any(texel < 0) || any(texel >= size - 1))
			return NoLand;
		const float4 water = float4(LoadLand(texel).w, LoadLand(texel + int2(1, 0)).w, LoadLand(texel + int2(0, 1)).w, LoadLand(texel + int2(1, 1)).w);
		return max(max(water.x, water.y), max(water.z, water.w));
	}

#if !defined(ICE_COVER_LAND_ONLY)
	Texture2D<uint> BreakMap : register(t47);
	Texture2DArray<float4> DetailMap : register(t48);

	static const float FastShelf = 0.35;
	static const float ShelfJitter = 0.7;
	static const float ShardBreakup = 0.25;
	static const float ThinEdge = 0.25;
	static const float ThinOpacity = 0.35;
	static const float ShelfLip = 0.35;
	static const float ShelfReach = 16.0;
	static const float ShoreFeather = 64.0;
	static const float ShoreJitter = 0.5;
	static const float ShoreNoiseTile = 2048.0;
	static const float MinShoreSlope = 0.01;

	static const int MapSize = 512;
	static const float TexelSize = 16.0;
	static const float LevelFull = 1.0;
	static const float LevelFade = 4.0;
	static const float OpenFraction = 0.5;
	static const float MeanLevel = 16.0;

	static const float3 BodyColor = float3(0.02, 0.035, 0.045);
	static const float3 SkinColor = float3(0.012, 0.02, 0.026);
	static const float3 FractureColor = float3(0.88, 0.94, 0.98);
	static const float3 WallColor = float3(0.10, 0.16, 0.18);
	static const float3 SubmergedColor = float3(0.03, 0.06, 0.07);

	static const float IceTileSize = 768.0;
	static const float3 OldCrackCells = float3(160.0, 96.0, 52.0);
	static const float3 OldCrackWidths = float3(0.35, 0.25, 0.16);
	static const float3 OldCrackKeep = float3(0.75, 0.55, 0.4);
	static const uint3 OldCrackSalts = uint3(0x2C1B, 0x7E43, 0x5D09);
	static const float OldCrackJitter = 0.7;
	static const float OldCrackBend = 40.0;
	static const float OldCrackBendTile = 9600.0;
	static const float OldCrackKink = 1.2;
	static const float OldCrackKinkTile = 1200.0;
	static const float OldCrackMinPixels = 6.0;
	static const float2 WindDirection = float2(0.6, 0.8);

	static const float IceF0 = 0.018;
	static const float IceRoughness = 0.04;
	static const float NormalStrength = 0.2;
	static const float GlintCell = 1.2;
	static const uint GlintSalt = 0x61A7;
	static const float GlintChance = 0.3;
	static const float MinGlint = 0.03;
	static const float MaxGlint = 0.08;
	static const float GlintTilt = 0.4;
	static const float GlintSharpness = 1200.0;
	static const float GlintStrength = 24.0;
	static const float GlintFadeFootprint = 2.5;

	static const float Thickness = 6.0;
	static const float Freeboard = 0.6;
	static const float SubmergedWall = 0.25;
	static const float2 OldCrackSpans[3] = { float2(0.3, 3.0), float2(1.2, 4.6), float2(2.8, 5.8) };
	static const float3 OldCrackStrengths = float3(0.3, 0.24, 0.2);
	static const float FractureSheet = 0.45;
	static const float IceAbsorption = 0.08;
	static const float3 IceExtinction = float3(0.055, 0.022, 0.016);
	static const float3 DeepFractureColor = float3(0.35, 0.58, 0.70);
	static const float BubbleDepth = 2.5;
	static const float BubbleCell = 2.5;
	static const float BubbleChance = 0.12;
	static const float BubbleStrength = 0.55;
	static const float BubbleClusterTile = 6000.0;
	static const float2 BubbleCluster = float2(0.55, 0.7);
	static const float DeepBubbleDepth = 5.0;
	static const float DeepBubbleCell = 4.0;
	static const uint DeepBubbleSalt = 0x3C91;
	static const float DeepBubbleChance = 0.1;
	static const float DeepBubbleStrength = 0.3;
	static const float StreakDepth = 4.0;
	static const float2 StreakScale = float2(1.0 / 700.0, 1.0 / 220.0);
	static const float StreakLimit = 0.08;
	static const float StreakSoftness = 0.1;
	static const float StreakStrength = 0.25;

	static const float ShardTileSize = 256.0;
	static const float ShardTexels = 1024.0;
	static const float NeighborStep = 0.5;
	static const float CrackSpread = 3.0;
	static const float MinShardThreshold = 1.0 - (1.0 - 0.15) / CrackSpread;
	static const float MaxShardThreshold = 1.0 - (1.0 - 0.55) / CrackSpread;
	static const float HitTilt = 0.08;
	static const float MinCrackWidth = 0.04;
	static const float MaxCrackWidth = 0.12;
	static const float CrackFade = 0.1;
	static const float CrackDepthFade = 0.6;
	static const float MaxCrackParallax = 4.0;
	static const float CrackBrightness = 0.6;
	static const float CrackOpacity = 0.75;

	static const float BrashSize = 6.0;
	static const float BrashChance = 0.45;
	static const float MinBrashGap = 0.08;
	static const float MaxBrashGap = 0.22;
	static const float BrashDrift = 1.2;
	static const float BrashSway = 0.8;
	static const float BrashBob = 0.12;
	static const float BrashOpacity = 0.9;

	struct Break
	{
		float strength;
		float age;
	};

	struct Surface
	{
		float alpha;
		float cover;
		float inner;
		float innerDepth;
		float crack;
		float crackDepth;
		float wall;
		float wallDepth;
		float shore;
		float floe;
		float skin;
		float2 tilt;
		float2 position;
		float footprint;
	};

	struct Shard
	{
		float2 center;
		float2 toEdge;
		float edge;
		float seed;
	};

	int FindLake(float3 position)
	{
		[loop] for (uint i = 0; i < SharedData::iceCoverSettings.LakeCount; i++)
		{
			const float4 bounds = SharedData::iceCoverSettings.LakeBounds[i];
			const float height = SharedData::iceCoverSettings.LakeHeights[i >> 2][i & 3];
			const float level = SharedData::iceCoverSettings.LakeLevels[i >> 2][i & 3];
			if (all(position.xy >= bounds.xy) && all(position.xy <= bounds.zw) && abs(position.z - height) < level + LevelFade)
				return int(i);
		}
		return -1;
	}

	float GetLevelFade(float z, int lake)
	{
		const float height = SharedData::iceCoverSettings.LakeHeights[lake >> 2][lake & 3];
		const float level = SharedData::iceCoverSettings.LakeLevels[lake >> 2][lake & 3];
		return 1.0 - smoothstep(level + LevelFull, level + LevelFade, abs(z - height));
	}

	float3 GetLandPlane(float2 position)
	{
		const float2 local = position / LandSpacing - float2(SharedData::iceCoverSettings.LandOrigin);
		const float2 corner = floor(local);
		const int2 texel = int2(corner);
		if (any(texel < 0) || any(texel >= int(SharedData::iceCoverSettings.LandSize) - 1))
			return float3(NoLand, 0.0, 0.0);
		const float2 f = local - corner;
		const float4 h00 = LoadLand(texel * WaterScale);
		const float4 h10 = LoadLand((texel + int2(1, 0)) * WaterScale);
		const float4 h01 = LoadLand((texel + int2(0, 1)) * WaterScale);
		const float4 h11 = LoadLand((texel + int2(1, 1)) * WaterScale);
		const float2 slope = lerp(lerp(h00.yz, h10.yz, f.x), lerp(h01.yz, h11.yz, f.x), f.y);
		if (((texel.x + texel.y) & 1) == 0) {
			if (f.x > f.y)
				return float3(h00.x + f.x * (h10.x - h00.x) + f.y * (h11.x - h10.x), slope);
			return float3(h00.x + f.y * (h01.x - h00.x) + f.x * (h11.x - h01.x), slope);
		}
		if (f.x + f.y <= 1.0)
			return float3(h00.x + f.x * (h10.x - h00.x) + f.y * (h01.x - h00.x), slope);
		return float3(h11.x + (1.0 - f.x) * (h01.x - h11.x) + (1.0 - f.y) * (h10.x - h11.x), slope);
	}

	float GetLandHeight(float2 position)
	{
		return GetLandPlane(position).x;
	}

	float GetShoreDistance(float2 position, float height)
	{
		const float3 land = GetLandPlane(position);
		if (land.x == NoLand)
			return ShoreFeather * (1.0 + ShoreJitter);
		return max(height - land.x, 0.0) / max(length(land.yz), MinShoreSlope);
	}

	float GetShoreFade(float toWater, float noise)
	{
		return smoothstep(0.0, ShoreFeather * lerp(1.0 - ShoreJitter, 1.0 + ShoreJitter, noise), toWater);
	}

	float GetShoreFade(float2 position, float height, SamplerState wrapSampler)
	{
		const float toWater = GetShoreDistance(position, height);
		if (toWater >= ShoreFeather * (1.0 + ShoreJitter))
			return 1.0;
		return GetShoreFade(toWater, DetailMap.SampleLevel(wrapSampler, float3(position / ShoreNoiseTile, 1.0), 0).y);
	}

	bool IsOpenShelf(float2 center, float seed, float height, float shelf)
	{
		const int2 noiseTexel = int2(floor(center * (ShardTexels / ShoreNoiseTile))) & (int(ShardTexels) - 1);
		const float noise = DetailMap.Load(int4(noiseTexel, 1, 0)).y;
		return height - GetLandHeight(center) > shelf * lerp(ShelfJitter, 1.0, lerp(noise, seed, ShardBreakup));
	}

	Break Decode(int2 texel)
	{
		Break result;
		result.strength = 0.0;
		result.age = 1.0;
		const int2 local = texel - SharedData::iceCoverSettings.Origin;
		if (any(local < 0) || any(local >= MapSize))
			return result;
		const uint packed = BreakMap.Load(int3(texel & (MapSize - 1), 0));
		if (packed == 0)
			return result;
		const float age = (SharedData::iceCoverSettings.Hours - float(packed >> 8) / 60.0) / SharedData::iceCoverSettings.RefreezeHours;
		if (age >= 1.0)
			return result;
		result.strength = float(packed & 0xFF) / 255.0;
		result.age = saturate(age);
		return result;
	}

	Break GetBreak(float2 position)
	{
		return Decode(int2(floor(position / TexelSize)));
	}

	float2 SampleBreak(float2 position)
	{
		const float2 texel = position / TexelSize - 0.5;
		const float2 corner = floor(texel);
		const float2 weight = texel - corner;
		float4 strength;
		float4 fresh;
		[unroll] for (int i = 0; i < 4; i++)
		{
			const Break hit = Decode(int2(corner) + int2(i & 1, i >> 1));
			strength[i] = hit.strength;
			fresh[i] = hit.strength * (1.0 - hit.age);
		}
		const float2 top = lerp(float2(strength.x, fresh.x), float2(strength.y, fresh.y), weight.x);
		const float2 bottom = lerp(float2(strength.z, fresh.z), float2(strength.w, fresh.w), weight.x);
		return lerp(top, bottom, weight.y);
	}

	float3 CellSeed(int2 cell, uint salt)
	{
		return float3(Random::pcg3d(uint3(asuint(cell), salt))) / 4294967295.0;
	}

	float4 LoadShard(float2 position)
	{
		const int2 texel = int2(floor(position * (ShardTexels / ShardTileSize))) & (int(ShardTexels) - 1);
		return DetailMap.Load(int4(texel, 0, 0));
	}

	Shard GetShard(float2 position, SamplerState wrapSampler)
	{
		const float2 local = position - floor(position / ShardTileSize) * ShardTileSize;
		const float4 edges = DetailMap.GatherBlue(wrapSampler, float3(local / ShardTileSize, 0.0));
		const float2 t = frac(local * (ShardTexels / ShardTileSize) - 0.5);
		Shard shard;
		shard.edge = lerp(lerp(edges.w, edges.z, t.x), lerp(edges.x, edges.y, t.x), t.y);
		const float2 slope = float2(lerp(edges.z - edges.w, edges.y - edges.x, t.y), lerp(edges.x - edges.w, edges.y - edges.z, t.x));
		shard.toEdge = -slope * rsqrt(max(dot(slope, slope), 1e-8));
		const float4 data = LoadShard(position);
		shard.center = position + data.xy;
		shard.seed = data.w;
		return shard;
	}

	float3 GetNeighbor(Shard shard, float2 position)
	{
		const float2 across = position + shard.toEdge * (shard.edge + NeighborStep);
		const float4 data = LoadShard(across);
		return float3(across + data.xy, data.w);
	}

	float Threshold(float seed)
	{
		return lerp(MinShardThreshold, MaxShardThreshold, seed);
	}

	float GetSolidIce(float3 position, int lake)
	{
		const float height = SharedData::iceCoverSettings.LakeHeights[lake >> 2][lake & 3];
		const float4 shard = LoadShard(position.xy);
		const float2 center = position.xy + shard.xy;

		const float shelf = SharedData::iceCoverSettings.LakeShelves[lake >> 2][lake & 3] * FastShelf;
		if (shelf >= 0.0 && IsOpenShelf(center, shard.w, height, shelf))
			return 0.0;

		[branch] if (SampleBreak(center).x > Threshold(shard.w))
		{
			const Break hit = GetBreak(center);
			return hit.strength > 0.0 ? saturate((hit.age - OpenFraction) / (1.0 - OpenFraction)) : 0.0;
		}
		return 1.0;
	}

#	if !defined(ICE_COVER_PROBE)
	float Glint(float2 position, float footprint, float3 halfVector)
	{
		const float fade = saturate(1.0 - footprint / GlintFadeFootprint);
		[branch] if (fade <= 0.0) return 0.0;
		const float2 p = position / GlintCell;
		const float2 cell = floor(p);
		const float3 roll = float3(Random::pcg3d(uint3(asuint(int2(cell)), GlintSalt))) / 4294967295.0;
		if (roll.x > GlintChance)
			return 0.0;
		const float2 shape = float2(Random::pcg2d(asuint(int2(cell)) ^ GlintSalt)) / 4294967295.0;
		const float2 center = 0.25 + 0.5 * roll.yz;
		const float radius = lerp(MinGlint, MaxGlint, roll.x / GlintChance);
		const float aa = max(footprint / GlintCell, 1e-4);
		const float disc = (1.0 - smoothstep(radius - aa, radius + aa, length(p - cell - center))) * saturate(radius / aa);
		float2 tilt;
		sincos(shape.x * 6.2831853, tilt.y, tilt.x);
		const float3 facet = normalize(float3(tilt * (GlintTilt * sqrt(shape.y)), 1.0));
		return disc * exp(-(1.0 - saturate(dot(facet, halfVector))) * GlintSharpness) * fade;
	}

	float Speck(float2 p, uint salt, float chance, float minRadius, float maxRadius, float aa)
	{
		const float2 cell = floor(p);
		const uint2 random = Random::pcg2d(asuint(int2(cell)) ^ salt);
		const float roll = float(random.x) / 4294967295.0;
		if (roll > chance)
			return 0.0;
		const float2 center = 0.25 + 0.5 * float2(random.y & 0xFFFF, random.y >> 16) / 65535.0;
		const float radius = lerp(minRadius, maxRadius, roll / chance);
		const float disc = 1.0 - smoothstep(radius - aa, radius + aa, length(p - cell - center));
		return disc * saturate(radius / aa);
	}

	float Brash(float2 position, float footprint, out float2 tilt)
	{
		const float time = SharedData::Timer;
		const float2 flow = WindDirection * (BrashDrift * time) + float2(sin(time * 0.7), cos(time * 0.53)) * BrashSway;
		const float2 p = (position - flow) / BrashSize;
		const float2 base = floor(p);
		const float2 f = p - base;
		float nearest = 1e9;
		float second = 1e9;
		float3 seed = 0.0;
		[unroll] for (int y = -1; y <= 1; y++)
		{
			[unroll] for (int x = -1; x <= 1; x++)
			{
				const float3 cellSeed = CellSeed(int2(base) + int2(x, y), 0xB2A5);
				const float2 offset = float2(x, y) + cellSeed.xy - f;
				const float distanceSq = dot(offset, offset);
				if (distanceSq < nearest) {
					second = nearest;
					nearest = distanceSq;
					seed = cellSeed;
				} else if (distanceSq < second) {
					second = distanceSq;
				}
			}
		}
		tilt = (seed.xy - 0.5) * (2.0 * BrashBob) * sin(time * 1.7 + seed.z * 6.283);
		if (seed.z > BrashChance)
			return 0.0;
		const float edge = 0.5 * (sqrt(second) - sqrt(nearest));
		const float gap = lerp(MinBrashGap, MaxBrashGap, frac(seed.z * 13.0));
		const float aa = max(footprint / BrashSize, 1e-3);
		return smoothstep(gap, gap + aa, edge);
	}

	void AddWall(inout Surface surface, float gap, float2 toWall, float2 parallax)
	{
		const float approach = dot(parallax, toWall);
		if (approach <= 1e-3)
			return;
		const float depth = gap / max(approach, 1e-3);
		if (depth >= Thickness)
			return;
		if (depth < Freeboard) {
			surface.wall = 1.0;
		} else {
			surface.wall = SubmergedWall * (1.0 - (depth - Freeboard) / (Thickness - Freeboard));
		}
		surface.wallDepth = depth / Thickness;
	}

	float2 LimitParallax(float2 parallax)
	{
		return parallax * min(1.0, MaxCrackParallax * rsqrt(max(dot(parallax, parallax), 1e-8)));
	}

	float2 GetCrack(float2 position, float2 parallax, float reach, float aa, SamplerState wrapSampler)
	{
		const float4 trace = DetailMap.Sample(wrapSampler, float3(position / ShardTileSize, 3.0));
		const float toward = dot(LimitParallax(parallax), trace.zw) / max(length(trace.zw), 1e-4);
		const float sink = Thickness * max(toward, 0.0);
		const float width = lerp(MinCrackWidth, MaxCrackWidth, trace.y);
		const float left = max(trace.x - sink, 0.0);
		const float depth = saturate(max(trace.x - width, 0.0) / max(sink, 1e-4));
		const float shown = saturate((trace.y - (1.0 - reach)) / CrackFade);
		const float face = lerp(1.0, FractureSheet, smoothstep(width, width + aa, trace.x));
		return float2((1.0 - smoothstep(width, width + aa, left)) * saturate(2.0 * width / aa) * shown * face * (1.0 - depth * CrackDepthFade), depth);
	}

	struct FractureHit
	{
		float amount;
		float depth;
	};

	float2 CrackPoint(int2 cell, uint salt)
	{
		return 0.5 + OldCrackJitter * (float2(Random::pcg2d(asuint(cell) ^ salt)) / 4294967295.0 - 0.5);
	}

	FractureHit GetFracture(float2 position, float2 parallax, float span, float cellSize, float width, float keep, uint salt, float footprint)
	{
		FractureHit hit = (FractureHit)0;
		const float2 p = position / cellSize;
		const int2 base = int2(floor(p));
		const float2 f = p - float2(base);
		int2 nearestCell = 0;
		float2 nearestOffset = 0.0;
		float best = 1e9;
		[unroll] for (int y = -1; y <= 1; y++)
		{
			[unroll] for (int x = -1; x <= 1; x++)
			{
				const int2 cell = int2(x, y);
				const float2 offset = float2(cell) + CrackPoint(base + cell, salt) - f;
				const float distanceSq = dot(offset, offset);
				if (distanceSq < best) {
					best = distanceSq;
					nearestCell = cell;
					nearestOffset = offset;
				}
			}
		}
		float edge = 1e9;
		float2 toEdge = 0.0;
		float strength = 0.0;
		[unroll] for (int j = -1; j <= 1; j++)
		{
			[unroll] for (int i = -1; i <= 1; i++)
			{
				const int2 cell = nearestCell + int2(i, j);
				const float2 offset = float2(cell) + CrackPoint(base + cell, salt) - f;
				const float2 across = offset - nearestOffset;
				const float lengthSq = dot(across, across);
				if (lengthSq < 1e-6)
					continue;
				const float2 normal = across * rsqrt(lengthSq);
				const float distance = dot(0.5 * (nearestOffset + offset), normal);
				if (distance >= edge)
					continue;
				const int2 a = base + nearestCell;
				const int2 b = base + cell;
				const float2 roll = float2(Random::pcg3d(uint3(asuint(a + b), uint(dot(abs(a - b), int2(3, 1))) ^ salt)).xy) / 4294967295.0;
				if (roll.x > keep)
					continue;
				edge = distance;
				toEdge = normal;
				strength = lerp(0.35, 1.0, roll.y);
			}
		}
		[branch] if (strength <= 0.0) return hit;
		const float distance = edge * cellSize;
		const float aa = max(footprint, 1e-3);
		const float toward = dot(LimitParallax(parallax), toEdge);
		const float reach = span * max(toward, 0.0);
		const float closest = max(distance - reach, 0.0);
		hit.depth = saturate(max(distance - width, 0.0) / max(reach, 1e-4));
		hit.amount = strength * (1.0 - smoothstep(width - aa, width + aa, closest)) * saturate(2.0 * width / aa) * lerp(1.0, FractureSheet, smoothstep(width, width + aa, distance));
		return hit;
	}

	void AddInner(inout float inner, inout float depthSum, float amount, float depth, float pathScale)
	{
		const float weight = amount * exp(-IceAbsorption * depth * pathScale);
		inner += weight;
		depthSum += weight * depth;
	}

	void AddSheet(inout Surface surface, float2 position, float2 parallax, float footprint, float thin, SamplerState wrapSampler)
	{
		const float2 across = float2(-WindDirection.y, WindDirection.x);
		const float pathScale = sqrt(1.0 + dot(parallax, parallax));
		float inner = 0.0;
		float depthSum = 0.0;
		const float2 warp = (DetailMap.Sample(wrapSampler, float3(position / OldCrackBendTile, 1.0)).xy - 0.5) * OldCrackBend + (DetailMap.Sample(wrapSampler, float3(position / OldCrackKinkTile, 1.0)).yx - 0.5) * OldCrackKink;
		[unroll] for (int i = 0; i < 3; i++)
		{
			const float fade = saturate(OldCrackCells[i] / (max(footprint, 1e-3) * OldCrackMinPixels) - 1.0);
			[branch] if (fade > 0.0)
			{
				const float top = OldCrackSpans[i].x;
				const float span = OldCrackSpans[i].y - top;
				const FractureHit hit = GetFracture(position + warp + parallax * top, parallax, span, OldCrackCells[i], OldCrackWidths[i], OldCrackKeep[i], OldCrackSalts[i], footprint);
				AddInner(inner, depthSum, hit.amount * OldCrackStrengths[i] * fade, top + hit.depth * span, pathScale);
			}
		}
		const float2 deep = position + parallax * StreakDepth;
		const float haze = DetailMap.Sample(wrapSampler, float3(float2(dot(deep, WindDirection), dot(deep, across)) * StreakScale, 2.0)).x - DetailMap.SampleLevel(wrapSampler, float3(0.0, 0.0, 2.0), MeanLevel).x;
		AddInner(inner, depthSum, smoothstep(StreakLimit, StreakLimit + StreakSoftness, haze) * StreakStrength, StreakDepth, pathScale);
		const float cluster = smoothstep(BubbleCluster.x, BubbleCluster.y, DetailMap.Sample(wrapSampler, float3(position / BubbleClusterTile, 1.0)).x);
		[branch] if (cluster > 0.0)
		{
			AddInner(inner, depthSum, Speck((position + parallax * BubbleDepth) / BubbleCell, 0, BubbleChance, 0.06, 0.2, max(footprint / BubbleCell, 1e-4)) * BubbleStrength * cluster, BubbleDepth, pathScale);
			AddInner(inner, depthSum, Speck((position + parallax * DeepBubbleDepth) / DeepBubbleCell, DeepBubbleSalt, DeepBubbleChance, 0.05, 0.16, max(footprint / DeepBubbleCell, 1e-4)) * DeepBubbleStrength * cluster, DeepBubbleDepth, pathScale);
		}
		surface.inner = saturate(inner);
		surface.innerDepth = saturate(depthSum / (max(inner, 1e-4) * Thickness));
		surface.alpha = lerp(SharedData::iceCoverSettings.Opacity, 1.0, surface.inner) * lerp(1.0, ThinOpacity, thin);
		surface.cover = 1.0 - thin;
	}

	bool IsPastLand(float2 position)
	{
		const float2 local = position / LandSpacing - float2(SharedData::iceCoverSettings.LandOrigin);
		return any(local < 0.0) || any(local >= float(SharedData::iceCoverSettings.LandSize));
	}

	Texture2D<float> FarSnowMap : register(t44);

	static const float FreezeSnowAmount = 0.5;
	static const float SeaHeightTolerance = 1.0;
	static const uint FarLakes = 1;
	static const uint FarRivers = 2;
	static const float FarFlowFeather = 0.15;

	Surface GetFarSurface(float3 position, float2 parallax, float footprint, float flow, SamplerState wrapSampler)
	{
		Surface surface = (Surface)0;
#		if defined(FLOWMAP)
		if (!(SharedData::iceCoverSettings.FarIce & FarRivers))
			return surface;
#		else
		if (!(SharedData::iceCoverSettings.FarIce & FarLakes))
			return surface;
#		endif
		if (abs(position.z - SharedData::iceCoverSettings.SeaHeight) < SeaHeightTolerance)
			return surface;
		const float map = FarSnowMap.SampleLevel(wrapSampler, position.xy * SharedData::snowCoverSettings.mapScale + SharedData::snowCoverSettings.mapOffset, 0);
		const float snow = (position.z - SharedData::snowCoverSettings.SnowHeightOffset + (map - 0.5) * SharedData::snowCoverSettings.mapZscale + SharedData::snowCoverSettings.SeasonalAltitude) / SharedData::snowCoverSettings.BlendSmoothness;
		if (snow < FreezeSnowAmount)
			return surface;
		surface.position = position.xy;
		surface.footprint = footprint;
#		if defined(FLOWMAP)
		const float season = saturate((snow - FreezeSnowAmount) / (1.0 - FreezeSnowAmount));
		surface.shore = saturate((season - saturate(flow)) / FarFlowFeather);
		if (surface.shore <= 0.0)
			return surface;
#		else
		surface.shore = 1.0;
#		endif
		AddSheet(surface, position.xy, parallax, footprint, 0.0, wrapSampler);
		return surface;
	}

	Surface GetSurface(float3 positionMS, float3 viewDirection, float flow, SamplerState wrapSampler)
	{
		Surface surface = (Surface)0;
		if (SharedData::iceCoverSettings.LakeCount == 0 && !SharedData::iceCoverSettings.FarIce)
			return surface;
		const float3 position = positionMS + FrameBuffer::CameraPosAdjust.xyz;
		const float footprint = length(fwidth(position.xy));
		const float2 parallax = viewDirection.xy / max(-viewDirection.z, 0.05);
		const int lake = FindLake(position);
		if (lake < 0) {
			[branch] if (IsPastLand(position.xy))
			{
				return GetFarSurface(position, parallax, footprint, flow, wrapSampler);
			}
			return surface;
		}
		surface.position = position.xy;
		surface.footprint = footprint;
		const float height = SharedData::iceCoverSettings.LakeHeights[lake >> 2][lake & 3];
		surface.shore = GetShoreFade(position.xy, height, wrapSampler) * GetLevelFade(position.z, lake);

		const float shelf = SharedData::iceCoverSettings.LakeShelves[lake >> 2][lake & 3] * lerp(1.0, FastShelf, saturate(flow));
		float thin = 0.0;
		[branch] if (shelf >= 0.0)
		{
			const float depth = height - GetLandHeight(position.xy);
			if (depth > shelf + ShelfReach)
				return surface;
			const Shard edgeShard = GetShard(position.xy, wrapSampler);
			[branch] if (IsOpenShelf(edgeShard.center, edgeShard.seed, height, shelf))
			{
				const float3 neighbor = GetNeighbor(edgeShard, position.xy);
				if (!IsOpenShelf(neighbor.xy, neighbor.z, height, shelf)) {
					AddWall(surface, edgeShard.edge, edgeShard.toEdge, parallax);
				}
				surface.alpha = surface.wall * ShelfLip;
				return surface;
			}
			const float meander = lerp(ShelfJitter, 1.0, DetailMap.SampleLevel(wrapSampler, float3(position.xy / ShoreNoiseTile, 1.0), 0).y);
			thin = 1.0 - saturate((shelf * meander - depth) / (shelf * ThinEdge));
		}

		AddSheet(surface, position.xy, parallax, footprint, thin, wrapSampler);

		const float2 here = SampleBreak(position.xy);
		[branch] if (here.x <= 0.0) return surface;

		const Shard shard = GetShard(position.xy, wrapSampler);
		const float own = SampleBreak(shard.center).x;

		[branch] if (own > Threshold(shard.seed))
		{
			const Break centerHit = GetBreak(shard.center);
			if (centerHit.strength > 0.0) {
				surface.skin = saturate((centerHit.age - OpenFraction) / (1.0 - OpenFraction));
			}
			surface.inner = 0.0;
			surface.cover = surface.skin;
			float2 tilt;
			surface.floe = Brash(position.xy, footprint, tilt);
			[branch] if (surface.floe > 0.0)
			{
				surface.tilt = tilt;
				surface.alpha = BrashOpacity * surface.floe;
				surface.cover = max(surface.skin, surface.floe);
				return surface;
			}
			surface.alpha = surface.skin * SharedData::iceCoverSettings.Opacity;
			const float3 neighbor = GetNeighbor(shard, position.xy);
			if (SampleBreak(neighbor.xy).x <= Threshold(neighbor.z)) {
				AddWall(surface, shard.edge, shard.toEdge, parallax);
			}
			surface.alpha = max(surface.alpha, surface.wall);
			return surface;
		}

		const float reach = saturate(here.y * 2.0);
		const float2 crack = GetCrack(position.xy, parallax, reach, max(footprint, 1e-3), wrapSampler);
		surface.crack = crack.x;
		surface.crackDepth = crack.y;
		surface.tilt = (frac(shard.seed * float2(97.31, 61.73)) - 0.5) * (2.0 * HitTilt) * reach;
		surface.alpha = max(surface.alpha, surface.crack * CrackOpacity);
		return surface;
	}

	float GetAlpha(Surface surface)
	{
		return surface.alpha * surface.shore;
	}

	float GetCoverage(Surface surface)
	{
		return surface.cover * surface.shore;
	}

	float4 SampleDetail(Surface surface, SamplerState wrapSampler)
	{
		return DetailMap.Sample(wrapSampler, float3(surface.position / IceTileSize, 2.0));
	}

	float3 GetNormal(Surface surface, float4 iceDetail)
	{
		return normalize(float3((iceDetail.zw * 2.0 - 1.0) * NormalStrength * (1.0 - surface.skin) + surface.tilt, 1.0));
	}

	float3 GetNormal(Surface surface, SamplerState wrapSampler)
	{
		return GetNormal(surface, SampleDetail(surface, wrapSampler));
	}

	void Apply(Surface surface, float3 positionMS, float3 viewDirection, float3 reflection, float dirShadow, SamplerState wrapSampler, inout float3 color, inout float opacity)
	{
		const float alpha = GetAlpha(surface);
		[branch] if (alpha <= 0.0) return;

		const float4 iceDetail = SampleDetail(surface, wrapSampler);
		const float haze = iceDetail.x;
		const float3 fracture = ColorManagement::SRGBToWorking(FractureColor);

		float3 albedo = ColorManagement::SRGBToWorking(BodyColor) * lerp(0.9, 1.1, haze);
		albedo = lerp(albedo, ColorManagement::SRGBToWorking(SkinColor), surface.skin);
		const float3 deepFracture = ColorManagement::SRGBToWorking(DeepFractureColor);
		albedo = lerp(albedo, lerp(fracture, deepFracture, surface.innerDepth), surface.inner);
		albedo = lerp(albedo, lerp(fracture, deepFracture, surface.crackDepth) * CrackBrightness, surface.crack);
		albedo = lerp(albedo, fracture * 0.45, surface.floe * 0.5);
		const float3 wall = lerp(ColorManagement::SRGBToWorking(WallColor), ColorManagement::SRGBToWorking(SubmergedColor), saturate(surface.wallDepth * 4.0));
		albedo = lerp(albedo, wall, saturate(surface.wall * 4.0));

		const float roughness = lerp(IceRoughness, 0.2, haze * 0.3 + surface.crack * 0.5);
		const float3 normal = GetNormal(surface, iceDetail);
		const float3 lightDirection = SharedData::DirLightDirection.xyz;
		const float3 halfVector = normalize(lightDirection - viewDirection);
		const float3 sun = ShadowSampling::GetDirectionalLighting() * dirShadow;
		const float3 ambient = ShadowSampling::GetAmbientLighting(positionMS);
		const float NdotL = saturate(dot(normal, lightDirection));
		const float NdotV = max(dot(normal, -viewDirection), 1e-2);
		const float NdotH = saturate(dot(normal, halfVector));
		const float fresnel = IceF0 + (1.0 - IceF0) * pow(1.0 - NdotV, 5.0);
		const float sunFresnel = IceF0 + (1.0 - IceF0) * pow(1.0 - saturate(dot(halfVector, -viewDirection)), 5.0);

		const float3 diffuse = albedo * (sun * lerp(NdotL, 0.35, surface.wall) + ambient);
		const float topSurface = 1.0 - saturate(surface.wall * 4.0);
		const float3 specular = (reflection * fresnel + sun * step(1e-4, NdotL) * Math::PI * BRDF::D_GGX(roughness, NdotH) * sunFresnel / (4.0 * NdotV)) * topSurface;
		const float3 glint = sun * (step(1e-4, NdotL) * Glint(surface.position, surface.footprint, halfVector) * GlintStrength * surface.cover * (1.0 - surface.floe) * topSurface);
		const float3 ice = diffuse + specular + glint;

		const float3 transmittance = exp(-IceExtinction * (Thickness / max(-viewDirection.z, 0.2)));
		color *= lerp(1.0, transmittance, GetCoverage(surface) * topSurface);
		const float covered = opacity + alpha * (1.0 - opacity);
		color = (color * (opacity * (1.0 - alpha)) + ice * alpha) / covered;
		opacity = covered;
	}

	float3 ApplyUnderwater(Surface surface, float3 color)
	{
		return color * (1.0 - GetAlpha(surface));
	}

	float GetCover(float3 positionMS)
	{
		if (SharedData::iceCoverSettings.LakeCount == 0)
			return 0.0;
		const float3 position = positionMS + FrameBuffer::CameraPosAdjust.xyz;
		const int lake = FindLake(position);
		if (lake < 0)
			return 0.0;
		const float height = SharedData::iceCoverSettings.LakeHeights[lake >> 2][lake & 3];
		const float cover = GetSolidIce(position, lake) * GetLevelFade(position.z, lake);

		const float toWater = GetShoreDistance(position.xy, height);
		if (toWater >= ShoreFeather * (1.0 + ShoreJitter))
			return cover;
		const int2 noiseTexel = int2(floor(position.xy * (ShardTexels / ShoreNoiseTile))) & (int(ShardTexels) - 1);
		return cover * GetShoreFade(toWater, DetailMap.Load(int4(noiseTexel, 1, 0)).y);
	}
#	endif
#endif
}

#endif
