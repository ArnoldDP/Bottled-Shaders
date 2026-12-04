#include "Common/FrameBuffer.hlsli"
#include "Common/SharedData.hlsli"
#include "ParticleSim/Common.hlsli"

#if defined(TERRAIN_BLENDING)
Texture2D<float> SceneDepth : register(t0);
#else
Texture2D<SCENE_DEPTH_FORMAT> SceneDepth : register(t0);
#endif

RWStructuredBuffer<ParticleSim::Particle> Particles : register(u0);
RWTexture2D<uint> DyeDeposits : register(u1);

static const uint DyeDepositUnit = 256u;

void DepositDye(float3 position, bool green)
{
	uint width, height;
	DyeDeposits.GetDimensions(width, height);
	int2 texel = int2(floor((position.xy - ParticleSim::DyeField.xy) / ParticleSim::DyeField.z + float2(width, height) * 0.5));
	if (all(texel >= 0) && all(texel < int2(width, height)))
		InterlockedAdd(DyeDeposits[texel], green ? DyeDepositUnit << 16 : DyeDepositUnit);
}

#if defined(SKYLIGHTING)
#	include "Skylighting/Skylighting.hlsli"

Texture2D<float> ZenithDepth : register(t1);

bool SolidRoofAt(float3 position, out float roofZ, out float2 roofSlope)
{
	roofZ = 0.0;
	roofSlope = 0.0;
	const float reach = 12.0;
	float3 relative = position - FrameBuffer::CameraPosAdjust.xyz;
	float depth, centre, east, west, north, south, unused;
	if (!Skylighting::SampleZenith(ZenithDepth, relative, depth, centre) || !Skylighting::SampleZenith(ZenithDepth, relative + float3(reach, 0.0, 0.0), unused, east) ||
		!Skylighting::SampleZenith(ZenithDepth, relative - float3(reach, 0.0, 0.0), unused, west) || !Skylighting::SampleZenith(ZenithDepth, relative + float3(0.0, reach, 0.0), unused, north) ||
		!Skylighting::SampleZenith(ZenithDepth, relative - float3(0.0, reach, 0.0), unused, south))
		return false;
	float depthPerUnit = (Skylighting::ZenithProject(relative + float3(0.0, 0.0, 64.0)).z - depth) / 64.0;
	if (abs(depthPerUnit) < 1e-7)
		return false;
	float height = (centre - depth) / depthPerUnit;
	float2 across = float2(east - west, north - south) / depthPerUnit;
	float bumpiness = (abs(east + west - 2.0 * centre) + abs(north + south - 2.0 * centre)) / abs(depthPerUnit);
	roofSlope = across / (2.0 * reach);
	if (bumpiness > 10.0 || dot(roofSlope, roofSlope) > 4.0)
		return false;
	roofZ = position.z + height;
	return true;
}
#endif

float3 ViewPositionAt(float2 uv, float depth)
{
	float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
	return float3(ndc.x / FrameBuffer::CameraProj[0][0], ndc.y / FrameBuffer::CameraProj[1][1], 1.0) * depth;
}

float LinearDepthAt(float2 uv)
{
	int2 pixel = int2(FrameBuffer::GetDynamicResolutionAdjustedScreenPosition(saturate(uv)) * SharedData::BufferDim.xy);
	return SharedData::GetScreenDepth(SceneDepth.Load(int3(pixel, 0)));
}

bool DepthProbe(float3 position, out float2 uv, out float sceneDepth, out float viewDepth)
{
	uv = 0.0;
	sceneDepth = 0.0;
	float3 relative = position - FrameBuffer::CameraPosAdjust.xyz;
	float4 clip = mul(FrameBuffer::CameraViewProj, float4(relative, 1.0));
	viewDepth = clip.w;
	float2 ndc = clip.xy / max(clip.w, 1e-3);
	bool valid = clip.w > 1.0 && all(abs(ndc) < 0.995);
	if (valid) {
		uv = ndc * float2(0.5, -0.5) + 0.5;
		sceneDepth = LinearDepthAt(uv);
	}
	return valid;
}

float3 SurfaceNormalAt(float2 uv, float sceneDepth, float3 relative)
{
	float2 texel = 2.0 / max(SharedData::BufferDim.xy * FrameBuffer::DynamicResolutionParams1.xy, 1.0);
	float2 uvRight = uv + float2(texel.x, 0.0);
	float2 uvLeft = uv - float2(texel.x, 0.0);
	float2 uvDown = uv + float2(0.0, texel.y);
	float2 uvUp = uv - float2(0.0, texel.y);
	float depthRight = LinearDepthAt(uvRight);
	float depthLeft = LinearDepthAt(uvLeft);
	float depthDown = LinearDepthAt(uvDown);
	float depthUp = LinearDepthAt(uvUp);
	float3 centre = ViewPositionAt(uv, sceneDepth);
	float3 across = abs(depthRight - sceneDepth) <= abs(depthLeft - sceneDepth) ? ViewPositionAt(uvRight, depthRight) - centre : centre - ViewPositionAt(uvLeft, depthLeft);
	float3 along = abs(depthDown - sceneDepth) <= abs(depthUp - sceneDepth) ? ViewPositionAt(uvDown, depthDown) - centre : centre - ViewPositionAt(uvUp, depthUp);
	float3 viewNormal = cross(across, along);
	float normalLength = length(viewNormal);
	if (normalLength < 1e-5)
		viewNormal = float3(0.0, 0.0, -1.0);
	else
		viewNormal /= normalLength;
	float3 normal = normalize(mul(FrameBuffer::CameraViewInverse, float4(viewNormal, 0.0)).xyz + 1e-5);
	if (dot(normal, -relative) < 0.0)
		normal = -normal;
	return normal;
}

bool DepthCollision(float3 start, float3 end, out float3 hitPoint, out float3 hitNormal)
{
	hitPoint = end;
	hitNormal = float3(0.0, 0.0, 1.0);
	uint steps = clamp((uint)ceil(length(end - start) / 4.0), 1u, 12u);
	float2 uv;
	float sceneDepth, viewDepth;
	bool clear = DepthProbe(start, uv, sceneDepth, viewDepth) && viewDepth - sceneDepth < 0.5;
	float clearTime = 0.0;
	float hitTime = -1.0;
	[loop] for (uint step = 1; step <= steps && hitTime < 0.0; step++)
	{
		float time = (float)step / (float)steps;
		bool valid = DepthProbe(lerp(start, end, time), uv, sceneDepth, viewDepth);
		bool occluded = valid && viewDepth - sceneDepth >= 0.5;
		if (occluded && clear)
			hitTime = time;
		clear = valid && !occluded;
		if (clear)
			clearTime = time;
	}
	bool hit = hitTime >= 0.0;
	if (hit) {
		float low = clearTime;
		float high = hitTime;
		[unroll] for (uint refine = 0; refine < 4; refine++)
		{
			float middle = (low + high) * 0.5;
			if (DepthProbe(lerp(start, end, middle), uv, sceneDepth, viewDepth) && viewDepth - sceneDepth >= 0.5)
				high = middle;
			else
				low = middle;
		}
		float3 contact = lerp(start, end, high);
		hit = DepthProbe(contact, uv, sceneDepth, viewDepth) && viewDepth - sceneDepth <= 14.0;
		if (hit) {
			float3 relative = contact - FrameBuffer::CameraPosAdjust.xyz;
			hitPoint = FrameBuffer::CameraPosAdjust.xyz + relative * (sceneDepth / viewDepth);
			hitNormal = SurfaceNormalAt(uv, sceneDepth, relative);
		}
	}
	return hit;
}

void StickBlood(inout ParticleSim::Particle particle, uint index, float3 position, float3 normal)
{
	float3 tangent = normalize(cross(normal, abs(normal.z) < 0.95 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
	float3 bitangent = cross(normal, tangent);
	float3 velocity = particle.Velocity;
	float speed = length(velocity);
	float3 slide = velocity - normal * dot(velocity, normal);
	float elongation = speed > 1.0 ? clamp(speed / max(abs(dot(velocity, normal)), speed * 0.3), 1.0, 3.2) : 1.0;
	if (abs(normal.z) < 0.6) {
		float run = ParticleSim::Hash(index, asuint(particle.GroundZ) + 9u);
		slide = float3(0.0, 0.0, -1.0) + normal * normal.z;
		elongation = -(1.0 + lerp(0.8, 3.0, run * run) * saturate(particle.Growth / 3.0));
	}
	float angle = dot(slide, slide) > 1e-6 ? atan2(dot(slide, bitangent), dot(slide, tangent)) : ParticleSim::Hash(index, asuint(particle.GroundZ) + 11u) * 6.28318530718;

	particle.Position = position + normal * 0.25;
	particle.Velocity = float3(0.0, angle, elongation);
	particle.Type |= ParticleSim::FlagBloodStuck;
	particle.Extra = float4(normal, particle.Age);
	particle.Lifetime = particle.Age + ParticleSim::BloodStainLifetime() * lerp(0.75, 1.25, ParticleSim::Hash(index, asuint(particle.GroundZ) + 3u));
}

void ValidateStuckBlood(inout ParticleSim::Particle particle)
{
	float3 relative = particle.Position - FrameBuffer::CameraPosAdjust.xyz;
	float4 clip = mul(FrameBuffer::CameraViewProj, float4(relative, 1.0));
	if (clip.w <= 1.0)
		return;
	float2 ndc = clip.xy / clip.w;
	if (any(abs(ndc) >= 0.98))
		return;
	float sceneDepth = LinearDepthAt(ndc * float2(0.5, -0.5) + 0.5);
	float gap = sceneDepth - clip.w;
	float deltaTime = ParticleSim::DeltaTime;
	if (gap > 4.0)
		particle.Velocity.x += deltaTime;
	else if (gap > -2.0)
		particle.Velocity.x = max(particle.Velocity.x - deltaTime, 0.0);
	if (particle.Velocity.x <= 0.25)
		return;
	if (particle.Type & ParticleSim::FlagBloodDropped) {
		particle.Lifetime = particle.Age;
		return;
	}
	particle.Type = (particle.Type & ~ParticleSim::FlagBloodStuck) | ParticleSim::FlagBloodDropped;
	particle.Position -= particle.Extra.xyz * 0.25;
	particle.Velocity = float3(0.0, 0.0, -60.0);
	particle.Extra = float4(0.0, 0.0, 1.0, particle.GroundZ - 1.0);
}

void SimulateBlood(inout ParticleSim::Particle particle, uint index, float3 force)
{
	if (particle.Type & ParticleSim::FlagBloodStuck) {
		if (!(particle.Type & ParticleSim::FlagBloodPuddle))
			ValidateStuckBlood(particle);
		return;
	}
	float deltaTime = ParticleSim::DeltaTime;
	if (particle.Type & ParticleSim::FlagBloodPool) {
		particle.Velocity.xy *= exp(-1.5 * deltaTime);
		particle.Position.xy += particle.Velocity.xy * deltaTime;
		return;
	}

	particle.Velocity += force * 0.4;
	particle.Velocity.z -= ParticleSim::Gravity * deltaTime;
	particle.Velocity *= exp(-0.3 * deltaTime);
	float3 next = particle.Position + particle.Velocity * deltaTime;
	float waterZ = particle.Extra.w;
	if (waterZ > particle.GroundZ && next.z <= waterZ && ParticleSim::DyeField.z > 0.0) {
		DepositDye(next, (particle.Type & ParticleSim::FlagBloodGreen) != 0);
		particle.Position = float3(next.xy, waterZ);
		particle.Lifetime = particle.Age;
		return;
	}
	if (waterZ > particle.GroundZ && next.z <= waterZ) {
		particle.Position = float3(next.xy, waterZ + 0.2);
		particle.Velocity = float3(particle.Velocity.xy * 0.1, 0.0);
		particle.Type |= ParticleSim::FlagBloodPool;
		particle.Extra = float4(0.0, 0.0, 1.0, particle.Age);
		particle.Lifetime = particle.Age + lerp(5.0, 9.0, ParticleSim::Hash(index, asuint(particle.GroundZ) + 5u));
		return;
	}
	float3 hitPoint, hitNormal;
	if (particle.Age > 0.1 && DepthCollision(particle.Position, next, hitPoint, hitNormal) && !ParticleSim::InsideCharacter(hitPoint)) {
		StickBlood(particle, index, hitPoint, hitNormal);
		return;
	}
	if (next.z <= particle.GroundZ) {
		StickBlood(particle, index, float3(next.xy, particle.GroundZ), float3(0.0, 0.0, 1.0));
		return;
	}
	particle.Position = next;
}

static const uint kRestingFlag = ParticleSim::FlagResting;

void Unrest(inout ParticleSim::Particle particle)
{
	particle.Extra.w += particle.Age - particle.Velocity.z;
	particle.Type &= ~(ParticleSim::FlagResting | ParticleSim::FlagFloating);
	particle.Lifetime = min(max(particle.Lifetime, particle.Age + ParticleSim::LeafFlightTime + ParticleSim::LeafGroundTime), ParticleSim::LeafMaxAge());
}

void SimulateGnat(inout ParticleSim::Particle particle, uint index, float3 force)
{
	float deltaTime = ParticleSim::DeltaTime;
	uint salt = asuint(ParticleSim::Time);
	float3 jitter = float3(ParticleSim::Hash(index, salt + 11u), ParticleSim::Hash(index, salt + 12u), ParticleSim::Hash(index, salt + 13u)) * 2.0 - 1.0;
	float3 toCentre = particle.Extra.xyz - particle.Position;
	float3 target = toCentre * 3.0 + jitter * 45.0;
	particle.Velocity = lerp(particle.Velocity, target, 1.0 - exp(-4.0 * deltaTime)) + jitter * 260.0 * deltaTime + force;
	float speed = length(particle.Velocity);
	if (speed > 70.0)
		particle.Velocity *= 70.0 / speed;
	particle.Position += particle.Velocity * deltaTime;
	particle.Extra.xyz += force * 0.05;
}

void SimulatePollen(inout ParticleSim::Particle particle, uint index, float3 force)
{
	float deltaTime = ParticleSim::DeltaTime;
	float phase = ParticleSim::Hash(index, asuint(particle.GroundZ)) * 6.28318530718;
	float time = particle.Age;
	float2 wander = float2(sin(time * 0.31 + phase * 1.7), cos(time * 0.27 + phase * 2.3)) * 5.0;
	bool water;
	float ground = ParticleSim::LeafSurfaceZ(particle, water);
	float hoverZ = ground + particle.Growth + sin(time * 0.5 + phase) * 4.0;
	float climb = clamp((hoverZ - particle.Position.z) * 0.4, -8.0, 8.0);
	float3 target = float3(wander + ParticleSim::Wind * ParticleSim::LeafWind * 0.5, climb);
	particle.Velocity = lerp(particle.Velocity, target, 1.0 - exp(-0.8 * deltaTime)) + force;
	particle.Position += particle.Velocity * deltaTime;
	particle.Position.z = max(particle.Position.z, ground + 2.0);
}

void SimulateFirefly(inout ParticleSim::Particle particle, uint index)
{
	float deltaTime = ParticleSim::DeltaTime;
	float seed = ParticleSim::Hash(index, asuint(particle.GroundZ));
	float phase = seed * 6.28318530718;
	float time = particle.Age;
	uint kind;
	float flash = ParticleSim::FireflyFlash(seed, ParticleSim::Hash(asuint(particle.GroundZ)), ParticleSim::Time, kind);

	float pace = 0.45 + 0.55 * saturate(sin(time * 0.31 + phase * 2.9) * 1.5 + 0.5);
	float2 wander = float2(sin(time * 0.53 + phase * 1.7) + 0.5 * sin(time * 1.31 + phase * 4.1),
						cos(time * 0.47 + phase * 2.3) + 0.5 * sin(time * 1.13 + phase * 5.3)) *
	                22.0 * pace;
	float planarSpeed = length(particle.Velocity.xy);
	float2 heading = planarSpeed > 1e-3 ? particle.Velocity.xy / planarSpeed : float2(1.0, 0.0);
	wander += heading * flash * (kind == 0u ? 18.0 : 8.0);
	bool water;
	float ground = ParticleSim::LeafSurfaceZ(particle, water);
	float hoverZ = ground + particle.Growth + sin(time * 0.8 + phase) * 8.0;
	float climb = clamp((hoverZ - particle.Position.z) * 0.8, -25.0, 25.0) + sin(time * 1.7 + phase * 3.0) * 6.0 + flash * (kind == 0u ? 26.0 : 6.0);
	float3 target = float3(wander + ParticleSim::Wind * ParticleSim::LeafWind * 0.15, climb);

	particle.Velocity = lerp(particle.Velocity, target, 1.0 - exp(-lerp(1.5, 4.0, flash) * deltaTime));
	particle.Position += particle.Velocity * deltaTime;
	particle.Position.z = max(particle.Position.z, ground + 2.0);
}

void SimulateLeaf(inout ParticleSim::Particle particle, uint index, float3 force)
{
	if (particle.Age >= ParticleSim::LeafMaxAge()) {
		particle.Lifetime = 0.0;
		return;
	}
	if (particle.Type & ParticleSim::FlagGnat) {
		SimulateGnat(particle, index, force);
		return;
	}
	if (particle.Type & ParticleSim::FlagPollen) {
		SimulatePollen(particle, index, force);
		return;
	}
	if (particle.Type & ParticleSim::FlagFirefly) {
		particle.Velocity += force;
		SimulateFirefly(particle, index);
		return;
	}

	float deltaTime = ParticleSim::DeltaTime;
	float seed = ParticleSim::Hash(index, asuint(particle.GroundZ));
	bool needle = (particle.Type & ParticleSim::FlagNeedle) != 0;
	bool chaff = (particle.Type & ParticleSim::FlagChaff) != 0;
	bool fluff = (particle.Type & ParticleSim::FlagFluff) != 0;
	bool resting = (particle.Type & ParticleSim::FlagResting) != 0;
	uint frameSalt = asuint(ParticleSim::Time);

	float forceStrength = length(force) / max(deltaTime, 1e-4);
	bool perched = (particle.Type & ParticleSim::FlagPerched) != 0;
	if (resting && !perched && forceStrength > 150.0) {
		Unrest(particle);
		particle.Velocity = force / max(deltaTime, 1e-4) * 0.08 + float3(0.0, 0.0, 40.0);
		resting = false;
	} else if (!resting) {
		particle.Velocity += force;
	}

	float2 wind = ParticleSim::Wind * ParticleSim::LeafWind;
	float windStrength = ParticleSim::LeafWind > 0.0 ? saturate(length(ParticleSim::Wind) / 60.0) : 0.0;

	if (ParticleSim::LeafFlags & ParticleSim::LeafFlagReact) {
		[loop] for (uint m = 0; m < ParticleSim::MoverCount; m++)
		{
			float4 moverPosition = ParticleSim::Movers[m * 2];
			float4 moverVelocity = ParticleSim::Movers[m * 2 + 1];
			float moverSpeed = length(moverVelocity.xy);
			if (moverSpeed < 25.0 || (resting && (fluff || perched)))
				continue;
			float dz = particle.Position.z - moverPosition.z;
			if (dz < -24.0 || dz > moverVelocity.w)
				continue;

			float2 moveDirection = moverVelocity.xy / moverSpeed;
			float2 offset = particle.Position.xy - moverPosition.xy;
			float along = dot(offset, moveDirection);
			float2 side = float2(-moveDirection.y, moveDirection.x);
			float across = dot(offset, side);
			float distance = length(float2(along < 0.0 ? along * 0.45 : along, across));
			if (distance >= moverPosition.w)
				continue;

			float weight = 1.0 - distance / moverPosition.w;
			float speedFactor = saturate((moverSpeed - 25.0) / 300.0);
			if (resting) {
				float chance = weight * (0.35 + speedFactor) * deltaTime * 14.0;
				if (ParticleSim::Hash(index * 31u + m, frameSalt) < chance) {
					float r0 = ParticleSim::Hash(index, frameSalt + 1u);
					float r1 = ParticleSim::Hash(index, frameSalt + 2u);
					float r2 = ParticleSim::Hash(index, frameSalt + 3u);
					float offsetLength = length(offset);
					float2 outward = offsetLength > 1e-3 ? offset / offsetLength : moveDirection;
					float lift = lerp(50.0, 150.0, r2) * (0.4 + speedFactor) * (needle ? 0.6 : 1.0);
					Unrest(particle);
					particle.Velocity = float3(moverVelocity.xy * lerp(0.35, 0.9, r0) + outward * lerp(15.0, 50.0, r1) * (0.5 + speedFactor), lift);
					resting = false;
				}
			} else {
				float pull = saturate(weight * deltaTime * 3.0);
				particle.Velocity.xy += (moverVelocity.xy * 0.8 - particle.Velocity.xy) * pull;
				particle.Velocity.xy += side * sign(across) * weight * speedFactor * 90.0 * deltaTime;
				particle.Velocity.z += weight * speedFactor * 120.0 * deltaTime;
			}
		}
	}

	bool water;
	float surfaceZ = ParticleSim::LeafSurfaceZ(particle, water);

	if (resting) {
		bool floating = (particle.Type & ParticleSim::FlagFloating) != 0;
		float liftThreshold = 0.4;
		if (!floating && !fluff && !perched && windStrength > liftThreshold) {
			float2 windDirection = wind / max(length(wind), 1e-3);
			float gust = sin(ParticleSim::Time * 0.7 + dot(particle.Position.xy, windDirection) * 0.004 + seed * 2.0) * 0.5 + 0.5;
			float chance = (windStrength - liftThreshold) * 0.15 * gust * gust * 2.0 * deltaTime * (needle ? 0.5 : 1.0);
			if (ParticleSim::Hash(index, frameSalt + 7u) < chance) {
				float r0 = ParticleSim::Hash(index, frameSalt + 8u);
				float r1 = ParticleSim::Hash(index, frameSalt + 9u);
				Unrest(particle);
				particle.Velocity = float3(wind * lerp(0.6, 1.2, r0), lerp(40.0, 100.0, r1) * windStrength);
				resting = false;
			}
		}

		if (resting) {
			if (floating) {
				particle.Velocity.xy = lerp(particle.Velocity.xy, wind * 0.12, 1.0 - exp(-0.8 * deltaTime));
				particle.Position.xy += particle.Velocity.xy * deltaTime;
				particle.Position.z = ParticleSim::LeafSurfaceZ(particle, water);
			} else {
				particle.Velocity.xy = 0.0;
				particle.Position.z = surfaceZ;
			}
			return;
		}
	}

	float yaw = ParticleSim::LeafYaw(particle, ParticleSim::Hash(index, asuint(particle.GroundZ) ^ 0x5bd1e995u));
	float2 slipDirection = float2(-sin(yaw), cos(yaw));
	float lateral = cos(ParticleSim::LeafOrientationAge(particle) * abs(particle.Growth) + seed * 6.28318530718) * (needle ? 12.0 : (fluff ? 4.0 : 40.0));
	float terminal = needle ? 95.0 : (fluff ? 9.0 : 58.0);
	float drag = needle ? 2.0 : (fluff ? 1.6 : 3.2);
	float time = ParticleSim::Time;
	float phase = seed * 6.28318530718;
	float3 eddy = float3(sin(time * 1.3 + phase * 1.7), sin(time * 1.7 + phase * 2.3), 0.4 * sin(time * 2.3 + phase * 3.1)) * (chaff ? 18.0 : 10.0);
	float2 windDirection = length(wind) > 1e-3 ? wind / length(wind) : float2(1.0, 0.0);
	float2 across = float2(-windDirection.y, windDirection.x) * windStrength * (chaff ? 50.0 : 30.0) * sin(time * 1.3 + phase * 2.9);
	float updraft = windStrength * ((chaff ? 90.0 : 45.0) * (0.6 * sin(time * 2.1 + phase * 3.7) + 0.4 * sin(time * 0.9 + phase * 1.3)) + (chaff ? 30.0 : 10.0)) + (chaff ? 8.0 * sin(time * 1.1 + phase * 2.3) + 6.0 : 0.0);
	float3 target = float3(wind * (chaff ? 1.0 : 0.9) + slipDirection * lateral + across, updraft - terminal) + eddy;
	particle.Velocity = lerp(particle.Velocity, target, 1.0 - exp(-drag * deltaTime));
	float previousZ = particle.Position.z;
	particle.Position += particle.Velocity * deltaTime;

	surfaceZ = ParticleSim::LeafSurfaceZ(particle, water);
#if defined(SKYLIGHTING)
	float roofZ;
	float2 roofSlope;
	if (particle.Velocity.z <= 0.0 && SolidRoofAt(particle.Position, roofZ, roofSlope) && roofZ > surfaceZ + 24.0 && previousZ >= roofZ - 6.0 && particle.Position.z <= roofZ + ParticleSim::LeafLift) {
		particle.Position.z = roofZ + ParticleSim::LeafLift;
		particle.Velocity = float3(0.0, 0.0, particle.Age);
		particle.Extra.xyz = float3(roofSlope, roofZ);
		particle.Type |= ParticleSim::FlagResting | ParticleSim::FlagPerched;
		particle.Lifetime = min(particle.Lifetime, particle.Age + ParticleSim::LeafGroundTime * lerp(0.75, 1.25, frac(seed * 13.7)) * (chaff ? 0.3 : 1.0));
		return;
	}
#endif
	if (particle.Position.z <= surfaceZ && particle.Velocity.z <= 0.0) {
		particle.Position.z = surfaceZ;
		particle.Velocity = float3(0.0, 0.0, particle.Age);
		particle.Type |= ParticleSim::FlagResting | (water ? ParticleSim::FlagFloating : 0u);
		float stay = ParticleSim::LeafGroundTime * lerp(0.75, 1.25, frac(seed * 13.7)) * (chaff ? 0.3 : 1.0);
		particle.Lifetime = min(particle.Lifetime, particle.Age + stay * (water ? 0.6 : 1.0));
	}
}

[numthreads(64, 1, 1)] void main(uint3 dispatchID : SV_DispatchThreadID) {
	uint index = dispatchID.x;
	if (index >= ParticleSim::DecalBase() + ParticleSim::DecalMax())
		return;

	ParticleSim::Particle particle = Particles[index];
	if (particle.Lifetime <= 0.0)
		return;

	float deltaTime = ParticleSim::DeltaTime;
	particle.Age += deltaTime;
	if (particle.Age >= particle.Lifetime || any(isnan(particle.Position))) {
		particle.Lifetime = 0.0;
		Particles[index] = particle;
		return;
	}

	uint type = particle.Type & 0xFFu;
	float3 force = ParticleSim::ForceParams.x > 0.5 ? ParticleSim::ForceAcceleration(particle.Position) * deltaTime : 0.0;

	if (type == ParticleSim::TypeLeaf) {
		SimulateLeaf(particle, index, force);
	} else if (type == ParticleSim::TypeBlood) {
		SimulateBlood(particle, index, force);
	} else if (type == ParticleSim::TypeClod || type == ParticleSim::TypeDroplet) {
		if (!(particle.Type & kRestingFlag)) {
			particle.Velocity += force * (type == ParticleSim::TypeClod ? 0.25 : 0.4);
			particle.Velocity.z -= ParticleSim::Gravity * deltaTime;
			particle.Velocity *= exp(-0.4 * deltaTime);
			particle.Position += particle.Velocity * deltaTime;

			if (particle.Position.z <= particle.GroundZ) {
				if (type == ParticleSim::TypeDroplet) {
					particle.Lifetime = 0.0;
				} else {
					particle.Position.z = particle.GroundZ + particle.Size * 0.3;
					particle.Velocity = 0.0;
					particle.Type |= kRestingFlag;
					particle.Lifetime = min(particle.Lifetime, particle.Age + 0.6 * ParticleSim::LifetimeScale);
				}
			}
		}
	} else {
		float drag = type == ParticleSim::TypeSnow ? 2.4 : (type == ParticleSim::TypeMist ? 3.5 : (type == ParticleSim::TypeBreath ? 2.2 : 2.8));
		float lift = type == ParticleSim::TypeSnow ? -45.0 : (type == ParticleSim::TypeMist ? -20.0 : (type == ParticleSim::TypeBreath ? 4.0 : 6.0));
		float damping = 1.0 - exp(-drag * deltaTime);

		particle.Velocity += force * 0.8;
		particle.Velocity.xy = lerp(particle.Velocity.xy, ParticleSim::Wind, damping);
		particle.Velocity.z = lerp(particle.Velocity.z, 0.0, damping) + lift * deltaTime;
		particle.Position += particle.Velocity * deltaTime;

		float floorHeight = particle.GroundZ + particle.Size * 0.35;
		if (particle.Position.z < floorHeight) {
			particle.Position.z = floorHeight;
			particle.Velocity.z = max(particle.Velocity.z, 0.0);
		}
	}

	Particles[index] = particle;
}
