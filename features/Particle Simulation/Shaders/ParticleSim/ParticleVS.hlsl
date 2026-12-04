#include "Common/ColorManagement.hlsli"
#include "Common/FrameBuffer.hlsli"
#include "Common/Math.hlsli"
#include "ParticleSim/Common.hlsli"

StructuredBuffer<ParticleSim::Particle> Particles : register(t0);

struct VS_OUTPUT
{
	float4 Position : SV_POSITION;
	float2 TexCoord : TEXCOORD0;
	nointerpolation float4 Color : COLOR0;
	float3 WorldPosition : POSITION1;
	float4 FogParam : COLOR1;
	nointerpolation uint Type : TEXCOORD1;
	nointerpolation float Seed : TEXCOORD2;
	nointerpolation float Softness : TEXCOORD3;
	float ViewDepth : TEXCOORD4;
	float2 SphereCoord : TEXCOORD5;
	nointerpolation float3 Normal : NORMAL0;
	nointerpolation float4 DecalCenter : TEXCOORD6;
	nointerpolation float3 DecalAxis : TEXCOORD7;
};

float4 GetFogParam(float3 positionWS)
{
	if (!(ParticleSim::FrameFlags & ParticleSim::FrameFlagFog))
		return 0.0;
	float distanceFactor = saturate(length(positionWS) * ParticleSim::FogParams.y - ParticleSim::FogParams.x);
	float fogFactor = distanceFactor > 0.0 ? min(ParticleSim::FogParams.w, exp2(ParticleSim::FogParams.z * log2(distanceFactor))) : 0.0;
	return float4(lerp(ColorManagement::SRGBToWorking(ParticleSim::FogNearColor.xyz), ColorManagement::SRGBToWorking(ParticleSim::FogFarColor.xyz), fogFactor), fogFactor);
}

VS_OUTPUT LeafVertex(ParticleSim::Particle particle, uint vertexID, uint instanceID)
{
	VS_OUTPUT output = (VS_OUTPUT)0;
	output.Position = float4(2.0, 2.0, 2.0, 1.0);

	bool needle = (particle.Type & ParticleSim::FlagNeedle) != 0;
	bool fluff = (particle.Type & ParticleSim::FlagFluff) != 0;
	bool firefly = (particle.Type & ParticleSim::FlagFirefly) != 0;
	bool gnat = (particle.Type & ParticleSim::FlagGnat) != 0;
	bool pollen = (particle.Type & ParticleSim::FlagPollen) != 0;
	bool resting = (particle.Type & ParticleSim::FlagResting) != 0;
	bool floating = (particle.Type & ParticleSim::FlagFloating) != 0;

	float seed = ParticleSim::Hash(instanceID, asuint(particle.GroundZ));
	float yawSeed = ParticleSim::Hash(instanceID, asuint(particle.GroundZ) ^ 0x5bd1e995u);
	float yaw = ParticleSim::LeafYaw(particle, yawSeed);
	float tiltAge = ParticleSim::LeafOrientationAge(particle);
	bool tumbler = !needle && frac(yawSeed * 7.31) > 0.8;
	float flutter = abs(particle.Growth);
	float tilt = tumbler ? tiltAge * particle.Growth : sin(tiltAge * flutter + seed * Math::TAU) * lerp(0.35, 0.9, frac(yawSeed * 3.17));
	float settle = resting ? smoothstep(0.0, 0.25, particle.Age - particle.Velocity.z) : 0.0;
	tilt = lerp(tilt, Math::PI * round(tilt / Math::PI), settle);
	if (floating)
		tilt += sin(particle.Age * 1.3 + seed * Math::TAU) * 0.08 * settle;

	float3 up = float3(0.0, 0.0, 1.0);
	float3 planeNormal = floating ? up : normalize(float3(-particle.Extra.xy, 1.0));
	float3 baseNormal = normalize(lerp(up, planeNormal, settle));
	float3 heading = float3(cos(yaw), sin(yaw), 0.0);
	float3 lengthAxis = normalize(heading - baseNormal * dot(heading, baseNormal));
	float3 sideAxis = cross(baseNormal, lengthAxis);
	float tiltSin, tiltCos;
	sincos(tilt, tiltSin, tiltCos);
	float3 normal = baseNormal * tiltCos + sideAxis * tiltSin;
	float3 widthAxis = sideAxis * tiltCos - baseNormal * tiltSin;

	float2 corner = float2(vertexID & 1u, vertexID >> 1u) * 2.0 - 1.0;
	float3 center = particle.Position - FrameBuffer::CameraPosAdjust.xyz;
	float centerDepth = max(mul(FrameBuffer::CameraViewProj, float4(center, 1.0)).w, 1.0);
	float pixelWorld = 2.0 * centerDepth / max(abs(FrameBuffer::CameraProj[1][1]) * ParticleSim::RenderHeight, 1.0);
	float minHalfSize = pixelWorld * 0.6;
	float halfLength = particle.Size;
	float halfWidth = particle.Size * (needle ? 0.3 : ((fluff || firefly || gnat) ? 1.0 : 0.62));
	if (firefly) {
		halfLength *= 6.0;
		halfWidth *= 6.0;
	}
	float footprint = saturate(halfLength / minHalfSize) * saturate(halfWidth / minHalfSize);
	bool highlight = (ParticleSim::LeafFlags & ParticleSim::LeafFlagHighlight) != 0;
	if (highlight) {
		halfLength *= 4.0;
		halfWidth = max(halfWidth * 4.0, halfLength * 0.35);
		footprint = 1.0;
	}
	halfLength = max(halfLength, minHalfSize);
	halfWidth = max(halfWidth, minHalfSize);
	float2 puff = corner;
	if (fluff || firefly || gnat) {
		lengthAxis = FrameBuffer::ViewToWorld(float3(1.0, 0.0, 0.0), false);
		widthAxis = FrameBuffer::ViewToWorld(float3(0.0, 1.0, 0.0), false);
		normal = -normalize(center);
		if (fluff && !pollen) {
			float2 lean = resting ? 0.0 : particle.Velocity.xy * 0.006;
			lean *= min(1.0, 0.6 / max(length(lean), 1e-4));
			float swayPhase = particle.Age * lerp(1.1, 1.9, seed) + yawSeed * Math::TAU;
			float3 hanging = float3(lean + float2(sin(swayPhase), cos(swayPhase * 0.83)) * 0.22, 1.0);
			float3 lying = float3(cos(yaw), sin(yaw), 0.3);
			float3 axis = normalize(lerp(hanging, lying, settle));
			float2 planar = float2(dot(axis, lengthAxis), dot(axis, widthAxis));
			float planarLength = length(planar);
			planar = planarLength > 1e-3 ? planar / planarLength : float2(0.0, 1.0);
			float3 across = lengthAxis * planar.y - widthAxis * planar.x;
			widthAxis = lengthAxis * planar.x + widthAxis * planar.y;
			lengthAxis = across;
			center.z += settle * halfWidth * 0.5;
			puff = float2(dot(axis, normal), yawSeed * Math::TAU + tiltAge * particle.Growth * 0.08);
		}
	}
	uint fireflyKind = 0u;
	float fireflyFlash = 0.0;
	if (firefly && !highlight) {
		fireflyFlash = ParticleSim::FireflyFlash(seed, ParticleSim::Hash(asuint(particle.GroundZ)), ParticleSim::Time, fireflyKind);
		float3 motion = particle.Velocity - normal * dot(particle.Velocity, normal);
		float speed = length(motion);
		float streak = 0.0;
		if (speed > 1.0) {
			lengthAxis = motion / speed;
			widthAxis = cross(normal, lengthAxis);
			streak = min(speed * 0.045 / halfLength, 1.2);
			halfLength *= 1.0 + streak;
		}
		puff = float2(streak, fireflyFlash);
	}
	float3 positionWS = center + lengthAxis * corner.x * halfLength + widthAxis * corner.y * halfWidth;

	float fade = (1.0 - smoothstep(particle.Lifetime - 1.5, particle.Lifetime, particle.Age)) * ((pollen || gnat) ? smoothstep(0.0, 1.0, particle.Age) : 1.0);
	float distance = length(center);

	output.Position = mul(FrameBuffer::CameraViewProj, float4(positionWS, 1.0));
	output.ViewDepth = output.Position.w;
	output.TexCoord = corner;
	output.SphereCoord = puff;
	output.Color = float4(particle.Color, highlight ? 1.0 : particle.Opacity * fade * footprint * smoothstep(8.0, 48.0, output.Position.w) * (1.0 - smoothstep(3500.0, 5000.0, distance)));
	if (firefly && !highlight) {
		float3 tint = fireflyKind == 2u ? float3(0.35, 1.0, 0.6) * 2.4 : particle.Color;
		float fadeInOut = smoothstep(0.0, 1.5, particle.Age) * (1.0 - smoothstep(particle.Lifetime - 1.5, particle.Lifetime, particle.Age));
		output.Color = float4(tint * (0.02 + fireflyFlash) * ParticleSim::FireflyParams.x, fadeInOut * footprint * (1.0 - smoothstep(3500.0, 5000.0, distance)));
	}
	output.WorldPosition = positionWS;
	output.Type = particle.Type;
	output.Seed = seed;
	output.Softness = (firefly && !highlight) ? 2.0 : 0.4;
	output.Normal = normal;
	output.FogParam = GetFogParam(positionWS);
	return output;
}

VS_OUTPUT BloodVertex(ParticleSim::Particle particle, uint vertexID, uint instanceID)
{
	VS_OUTPUT output = (VS_OUTPUT)0;
	bool stuck = (particle.Type & ParticleSim::FlagBloodStuck) != 0;
	bool pool = (particle.Type & ParticleSim::FlagBloodPool) != 0;
	float seed = ParticleSim::Hash(instanceID, asuint(particle.GroundZ));
	float2 corner = float2(vertexID & 1u, vertexID >> 1u) * 2.0 - 1.0;
	float3 center = particle.Position - FrameBuffer::CameraPosAdjust.xyz;
	float3 viewDirection = normalize(center);
	float settled = max(particle.Age - particle.Extra.w, 0.0);

	float3 positionWS;
	float3 normal = -viewDirection;
	float alpha = 1.0;
	float wet = 1.0;
	float3 color = particle.Color;
	float2 stain = corner;
	if (stuck || pool) {
		normal = normalize(particle.Extra.xyz + 1e-5);
		float3 tangent = normalize(cross(normal, abs(normal.z) < 0.95 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0)));
		float3 bitangent = cross(normal, tangent);
		float angle = seed * Math::TAU;
		float elongation = 1.0;
		float running = 0.0;
		if (stuck) {
			angle = particle.Velocity.y;
			running = particle.Velocity.z < 0.0 ? 1.0 : 0.0;
			elongation = running > 0.5 ? lerp(1.0, -particle.Velocity.z, smoothstep(0.3, 9.0, settled)) : max(particle.Velocity.z, 1.0);
			stain = float2(elongation, running);
		}
		float s, c;
		sincos(angle, s, c);
		float3 alongAxis = tangent * c + bitangent * s;
		float3 acrossAxis = cross(normal, alongAxis);
		bool puddle = stuck && (particle.Type & ParticleSim::FlagBloodPuddle) != 0;
		float size = puddle ? particle.Growth : (stuck ? lerp(particle.Size * 2.0, particle.Growth, saturate(settled / 0.25)) : particle.Growth * lerp(0.6, 1.8, saturate(settled / 4.0)));
		positionWS = center + (alongAxis * (corner.x * elongation + (elongation - 1.0)) + acrossAxis * corner.y) * size;
		alpha = stuck ? 1.0 - smoothstep(particle.Lifetime - particle.Extra.w - 8.0, particle.Lifetime - particle.Extra.w, settled) : 0.35 * (1.0 - smoothstep(0.5, 1.0, saturate(settled / max(particle.Lifetime - particle.Extra.w, 0.1))));
		wet = stuck ? 1.0 - (puddle ? smoothstep(60.0, 180.0, settled) : smoothstep(5.0, 40.0, settled)) : 1.0;
		color *= stuck ? lerp(0.55, 1.0, wet) : 0.8;
		if (puddle) {
			float spread = 1.0 - saturate(settled / 10.0);
			stain = float2(1.0 - spread * spread * spread, 0.0);
		}
		if (stuck) {
			float3 right = FrameBuffer::ViewToWorld(float3(1.0, 0.0, 0.0), false);
			float3 up = FrameBuffer::ViewToWorld(float3(0.0, 1.0, 0.0), false);
			float3 boundCentre = center + alongAxis * (elongation - 1.0) * size;
			float footprint = size * (elongation + 0.45) * 1.2;
			float depthReach = puddle ? 16.0 : 7.0;
			float boundRadius = sqrt(footprint * footprint + depthReach * depthReach);
			positionWS = boundCentre + (right * corner.x + up * corner.y) * boundRadius;
			if (length(boundCentre) < boundRadius * 3.0) {
				float3 forward = normalize(cross(right, up));
				if (mul(FrameBuffer::CameraViewProj, float4(forward, 1.0)).w < 0.0)
					forward = -forward;
				positionWS = forward * 64.0 + (right * corner.x + up * corner.y) * 256.0;
			}
			output.DecalCenter = float4(center, size);
			output.DecalAxis = alongAxis;
		}
	} else {
		float3 right = FrameBuffer::ViewToWorld(float3(1.0, 0.0, 0.0), false);
		float3 up = FrameBuffer::ViewToWorld(float3(0.0, 1.0, 0.0), false);
		float3 offset = (right * corner.x + up * corner.y) * particle.Size;
		float3 axis = particle.Velocity - dot(particle.Velocity, viewDirection) * viewDirection;
		float axisLength = length(axis);
		if (axisLength > 1e-3) {
			axis /= axisLength;
			float3 side = normalize(cross(axis, viewDirection));
			offset = side * corner.x * particle.Size + axis * corner.y * particle.Size * (1.0 + min(axisLength * 0.015, 4.0));
		}
		positionWS = center + offset;
	}

	output.Position = mul(FrameBuffer::CameraViewProj, float4(positionWS, 1.0));
	output.ViewDepth = output.Position.w;
	output.TexCoord = corner;
	output.SphereCoord = stain;
	output.Color = float4(color, alpha * (stuck ? 1.0 : smoothstep(4.0, 14.0, output.Position.w)) * (1.0 - smoothstep(4000.0, 6000.0, length(center))));
	output.WorldPosition = positionWS;
	output.Type = particle.Type;
	output.Seed = seed;
	output.Softness = wet;
	output.Normal = normal;
	output.FogParam = GetFogParam(positionWS);
	return output;
}

VS_OUTPUT main(uint vertexID : SV_VertexID, uint instanceID : SV_InstanceID)
{
	VS_OUTPUT output = (VS_OUTPUT)0;
	output.Position = float4(2.0, 2.0, 2.0, 1.0);

	ParticleSim::Particle particle = Particles[instanceID];
	if (particle.Lifetime <= 0.0)
		return output;

	uint type = particle.Type & 0xFFu;
	if (type == ParticleSim::TypeLeaf)
		return LeafVertex(particle, vertexID, instanceID);
	if (type == ParticleSim::TypeBlood)
		return BloodVertex(particle, vertexID, instanceID);

	float life = saturate(particle.Age / particle.Lifetime);
	float eased = 1.0 - (1.0 - life) * (1.0 - life);
	float size = particle.Size * lerp(1.0, particle.Growth, eased);

	float fade;
	if (type == ParticleSim::TypeClod || type == ParticleSim::TypeDroplet)
		fade = 1.0 - smoothstep(0.7, 1.0, life);
	else
		fade = smoothstep(0.0, 0.08, life) * (1.0 - smoothstep(0.3, 1.0, life));

	float seed = ParticleSim::Hash(instanceID, asuint(particle.GroundZ));
	float2 corner = float2(vertexID & 1u, vertexID >> 1u) * 2.0 - 1.0;
	float3 center = particle.Position - FrameBuffer::CameraPosAdjust.xyz;
	float3 right = FrameBuffer::ViewToWorld(float3(1.0, 0.0, 0.0), false);
	float3 up = FrameBuffer::ViewToWorld(float3(0.0, 1.0, 0.0), false);

	float3 offset = (right * corner.x + up * corner.y) * size;
	float2 sphereCoord = corner;
	if (type == ParticleSim::TypeDroplet) {
		float3 viewDirection = normalize(center);
		float3 axis = particle.Velocity - dot(particle.Velocity, viewDirection) * viewDirection;
		float axisLength = length(axis);
		if (axisLength > 1e-3) {
			axis /= axisLength;
			float3 side = normalize(cross(axis, viewDirection));
			float stretch = 1.0 + min(axisLength * 0.015, 5.0);
			offset = side * corner.x * size + axis * corner.y * size * stretch;
		}
	} else {
		float spin = type == ParticleSim::TypeClod ? 6.0 : 0.6;
		float angle = seed * Math::TAU + particle.Age * spin * (seed > 0.5 ? 1.0 : -1.0);
		float s, c;
		sincos(angle, s, c);
		float2 rotated = float2(corner.x * c - corner.y * s, corner.x * s + corner.y * c);
		offset = (right * rotated.x + up * rotated.y) * size;
		sphereCoord = rotated;
	}

	float3 positionWS = center + offset;
	output.Position = mul(FrameBuffer::CameraViewProj, float4(positionWS, 1.0));
	output.ViewDepth = output.Position.w;
	output.TexCoord = corner;
	output.SphereCoord = sphereCoord;
	output.Color = float4(particle.Color, particle.Opacity * fade * smoothstep(8.0, 48.0, output.Position.w));
	output.WorldPosition = positionWS;
	output.Type = particle.Type;
	output.Seed = seed;
	output.Softness = (type == ParticleSim::TypeClod || type == ParticleSim::TypeDroplet) ? max(size, 1.0) : ParticleSim::SoftDistance * max(size / 6.0, 0.5);

	output.FogParam = GetFogParam(positionWS);

	return output;
}
