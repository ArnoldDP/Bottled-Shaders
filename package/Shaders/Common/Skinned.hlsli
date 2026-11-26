// Skinning, with two optional runtime hooks that stay inert without their plugins:
//  - Better Deformation's dual quaternion skinning (asdasdduck, GPL-3): per-bone DQS strengths from its DLL in VS b8;
//    without a valid table (magic, version, bone count, enabled) every vertex stays linear blend skinning
//  - OTouch's DeformRotation: a soft-body vertex carries its surface's turn in Position.w; anything else there is no turn
#ifndef __SKINNED_DEPENDENCY_HLSL__
#define __SKINNED_DEPENDENCY_HLSL__

#ifndef SKINNED_DQS_ENABLED
#	define SKINNED_DQS_ENABLED 1
#endif

cbuffer PreviousBonesBuffer : register(b9)
{
	float4 PreviousBones[240] : packoffset(c0);
}

cbuffer BonesBuffer : register(b10)
{
	float4 Bones[240] : packoffset(c0);
}

#if SKINNED_DQS_ENABLED && !defined(PSHADER)
// LBSandDQS supplies strengths in this mesh's full bone-palette order.
// Float4 packing matches the runtime's 80 floats and 16-byte metadata.
// VS b8 leaves b13 available for fur; PS b8 may hold Linear Lighting data.
cbuffer DQSStrengthBuffer : register(b8)
{
	float4 DQSStrengths[20] : packoffset(c0);
	uint4 DQSTableInfo : packoffset(c20);  // magic, version, bone count, enabled
}
#endif

namespace Skinned
{
#if SKINNED_DQS_ENABLED && !defined(PSHADER)
	float GetDQSBlendWeight(int4 boneIndices, float4 boneWeights)
	{
		uint4 indices = (uint4)boneIndices / 3u;
		uint4 safeIndices = min(indices, 79u);
		float4 strengths = float4(
			DQSStrengths[safeIndices.x / 4u][safeIndices.x % 4u],
			DQSStrengths[safeIndices.y / 4u][safeIndices.y % 4u],
			DQSStrengths[safeIndices.z / 4u][safeIndices.z % 4u],
			DQSStrengths[safeIndices.w / 4u][safeIndices.w % 4u]);
		// Unbound, incompatible and disabled runtime tables must stay LBS.
		bool valid = DQSTableInfo.x == 0x44515331u && DQSTableInfo.y == 1u &&
		             DQSTableInfo.z > 0u && DQSTableInfo.z <= 80u && DQSTableInfo.w == 1u &&
		             all((indices < DQSTableInfo.z) | (boneWeights == 0.0));
		return valid ? saturate(dot(boneWeights, strengths)) : 0.0;
	}
	
	float4 MultiplyQuaternions(float4 a, float4 b)
	{
		return float4(a.x * b.x - dot(a.yzw, b.yzw),
			a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw));
	}

	float4 RotationToQuaternion(float3x3 r)
	{
		float4 q = float4(1.0, 0.0, 0.0, 0.0);
		float trace = r[0][0] + r[1][1] + r[2][2];
		if (trace > 0.0) {
			float s = sqrt(trace + 1.0) * 2.0;
			q = float4(0.25 * s, (r[2][1] - r[1][2]) / s,
				(r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s);
		} else if (r[0][0] >= r[1][1] && r[0][0] >= r[2][2]) {
			float s = sqrt(max(0.0, 1.0 + r[0][0] - r[1][1] - r[2][2])) * 2.0;
			q = float4((r[2][1] - r[1][2]) / s, 0.25 * s,
				(r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s);
		} else if (r[1][1] >= r[2][2]) {
			float s = sqrt(max(0.0, 1.0 + r[1][1] - r[0][0] - r[2][2])) * 2.0;
			q = float4((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s,
				0.25 * s, (r[1][2] + r[2][1]) / s);
		} else {
			float s = sqrt(max(0.0, 1.0 + r[2][2] - r[0][0] - r[1][1])) * 2.0;
			q = float4((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s,
				(r[1][2] + r[2][1]) / s, 0.25 * s);
		}
		return normalize(q);
	}

	float3x3 QuaternionToRotation(float4 q)
	{
		float w = q.x, x = q.y, y = q.z, z = q.w;
		return float3x3(
			1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
			2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
			2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y));
	}

	bool GetBoneDualQuaternion(float4 bonePositions[240], int b, float3 pivot,
		bool includeTranslation, out float4 real, out float4 dual, out float boneScale)
	{
		real = float4(1.0, 0.0, 0.0, 0.0);
		dual = 0.0.xxxx;
		boneScale = 0.0;
		float4 r0 = bonePositions[b], r1 = bonePositions[b + 1], r2 = bonePositions[b + 2];
		float3 lengthsSquared = float3(dot(r0.xyz, r0.xyz), dot(r1.xyz, r1.xyz), dot(r2.xyz, r2.xyz));
		float scaleSquared = dot(lengthsSquared, 1.0.xxx) / 3.0;
		bool valid = scaleSquared > 1e-12 && all(isfinite(r0)) && all(isfinite(r1)) && all(isfinite(r2));
		if (valid) {
			float inverseScale = rsqrt(scaleSquared);
			float3x3 rotation = float3x3(r0.xyz, r1.xyz, r2.xyz) * inverseScale;
			// Fall back for nonuniform scaling, shear and reflections, including
			// unsupported influences whose configured DQS strength is zero.
			float tolerance = 0.0001;
			valid = all(abs(lengthsSquared / scaleSquared - 1.0.xxx) <= tolerance) &&
			        abs(dot(rotation[0], rotation[1])) <= tolerance &&
			        abs(dot(rotation[0], rotation[2])) <= tolerance &&
			        abs(dot(rotation[1], rotation[2])) <= tolerance &&
			        abs(dot(cross(rotation[0], rotation[1]), rotation[2]) - 1.0) <= tolerance;
			if (valid) {
				real = RotationToQuaternion(rotation);
				boneScale = sqrt(scaleSquared);
				if (includeTranslation) {
					// Subtract the caller's current/previous pivot BEFORE forming the
					// dual part, preserving Skyrim's camera-relative precision.
					float3 translation = float3(r0.w, r1.w, r2.w) - pivot;
					dual = 0.5 * MultiplyQuaternions(float4(0.0, translation), real);
				}
			}
		}
		return valid;
	}

	bool GetDQSMatrix(float4 bonePositions[240], int4 boneIndices, float3 pivot,
		float4 boneWeights, bool includeTranslation, out float3x4 result)
	{
		result = (float3x4)0;
		float totalWeight = dot(boneWeights, 1.0.xxxx);
		bool valid = totalWeight > 1e-8 && all(boneWeights >= 0.0) && all(isfinite(boneWeights));

		float4 identity = float4(1.0, 0.0, 0.0, 0.0);
		float4 q0 = identity, q1 = identity, q2 = identity, q3 = identity;
		float4 d0 = 0.0.xxxx, d1 = 0.0.xxxx, d2 = 0.0.xxxx, d3 = 0.0.xxxx;
		float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
		// Explicit lanes avoid FXC's restrictions on dynamically indexed local
		// arrays, and leave unused zero-weight influences out of validation.
		if (boneWeights.x > 0.0) {
			valid = GetBoneDualQuaternion(bonePositions, boneIndices.x, pivot, includeTranslation, q0, d0, s0) && valid;
		}
		if (boneWeights.y > 0.0) {
			valid = GetBoneDualQuaternion(bonePositions, boneIndices.y, pivot, includeTranslation, q1, d1, s1) && valid;
		}
		if (boneWeights.z > 0.0) {
			valid = GetBoneDualQuaternion(bonePositions, boneIndices.z, pivot, includeTranslation, q2, d2, s2) && valid;
		}
		if (boneWeights.w > 0.0) {
			valid = GetBoneDualQuaternion(bonePositions, boneIndices.w, pivot, includeTranslation, q3, d3, s3) && valid;
		}

		float4 reference = q0;
		float referenceWeight = boneWeights.x;
		if (boneWeights.y > referenceWeight) {
			reference = q1;
			referenceWeight = boneWeights.y;
		}
		if (boneWeights.z > referenceWeight) {
			reference = q2;
			referenceWeight = boneWeights.z;
		}
		if (boneWeights.w > referenceWeight) {
			reference = q3;
		}
		float4 signedWeights = boneWeights * float4(dot(reference, q0) < 0.0 ? -1.0 : 1.0,
												 dot(reference, q1) < 0.0 ? -1.0 : 1.0, dot(reference, q2) < 0.0 ? -1.0 : 1.0,
												 dot(reference, q3) < 0.0 ? -1.0 : 1.0);
		float4 real = signedWeights.x * q0 + signedWeights.y * q1 + signedWeights.z * q2 + signedWeights.w * q3;
		float4 dual = signedWeights.x * d0 + signedWeights.y * d1 + signedWeights.z * d2 + signedWeights.w * d3;
		float normSquared = dot(real, real);
		valid = valid && normSquared > 1e-12 && isfinite(normSquared);
		if (valid) {
			float inverseNorm = rsqrt(normSquared);
			real *= inverseNorm;
			dual *= inverseNorm;
			dual -= real * dot(real, dual);
			float3 translation = 2.0 * (real.x * dual.yzw - dual.x * real.yzw + cross(real.yzw, dual.yzw)) * totalWeight;
			// Keep the raw half-float weight sum, just as the existing LBS path does
			float3x3 rotationScale = QuaternionToRotation(real) * dot(boneWeights, float4(s0, s1, s2, s3));
			result = float3x4(float4(rotationScale[0], translation.x),
				float4(rotationScale[1], translation.y), float4(rotationScale[2], translation.z));
		}
		return valid;
	}
#endif  // SKINNED_DQS_ENABLED && !defined(PSHADER)

	float3x4 GetBoneTransformMatrix(float4 bonePositions[240], int4 boneIndices, float3 pivot, float4 boneWeights)
	{
		float3x4 pivotMatrix = transpose(float4x3(0.0.xxx, 0.0.xxx, 0.0.xxx, pivot));

		float3x4 boneMatrix1 =
			float3x4(bonePositions[boneIndices.x], bonePositions[boneIndices.x + 1], bonePositions[boneIndices.x + 2]);
		float3x4 boneMatrix2 =
			float3x4(bonePositions[boneIndices.y], bonePositions[boneIndices.y + 1], bonePositions[boneIndices.y + 2]);
		float3x4 boneMatrix3 =
			float3x4(bonePositions[boneIndices.z], bonePositions[boneIndices.z + 1], bonePositions[boneIndices.z + 2]);
		float3x4 boneMatrix4 =
			float3x4(bonePositions[boneIndices.w], bonePositions[boneIndices.w + 1], bonePositions[boneIndices.w + 2]);

		float3x4 unitMatrix = float3x4(1.0.xxxx, 1.0.xxxx, 1.0.xxxx);
		float3x4 weightMatrix1 = unitMatrix * boneWeights.x;
		float3x4 weightMatrix2 = unitMatrix * boneWeights.y;
		float3x4 weightMatrix3 = unitMatrix * boneWeights.z;
		float3x4 weightMatrix4 = unitMatrix * boneWeights.w;

		float3x4 result = (boneMatrix1 - pivotMatrix) * weightMatrix1 +
		                  (boneMatrix2 - pivotMatrix) * weightMatrix2 +
		                  (boneMatrix3 - pivotMatrix) * weightMatrix3 +
		                  (boneMatrix4 - pivotMatrix) * weightMatrix4;
#if SKINNED_DQS_ENABLED && !defined(PSHADER)
		float alpha = GetDQSBlendWeight(boneIndices, boneWeights);
		if (alpha > 0.0) {
			float3x4 dqs = (float3x4)0;
			if (GetDQSMatrix(bonePositions, boneIndices, pivot, boneWeights, true, dqs))
				result = lerp(result, dqs, alpha);
		}
#endif
		return result;
	}

	float3x3 GetBoneRSMatrix(float4 bonePositions[240], int4 boneIndices, float4 boneWeights)
	{
		float3x3 result = (float3x3)0;
		for (int rowIndex = 0; rowIndex < 3; ++rowIndex) {
			result[rowIndex] = boneWeights.xxx * bonePositions[boneIndices.x + rowIndex].xyz +
			                   boneWeights.yyy * bonePositions[boneIndices.y + rowIndex].xyz +
			                   boneWeights.zzz * bonePositions[boneIndices.z + rowIndex].xyz +
			                   boneWeights.www * bonePositions[boneIndices.w + rowIndex].xyz;
		}
#if SKINNED_DQS_ENABLED && !defined(PSHADER)
		float alpha = GetDQSBlendWeight(boneIndices, boneWeights);
		if (alpha > 0.0) {
			float3x4 dqs = (float3x4)0;
			if (GetDQSMatrix(bonePositions, boneIndices, 0.0.xxx, boneWeights, false, dqs))
				result = lerp(result, (float3x3)dqs, alpha);
		}
#endif
		return result;
	}
}

namespace Skinned
{
	// OTouch soft body: a vertex OTouch pressed in carries its surface's turn in Position.w, as 2^22 plus three
	// quaternion parts (x, y, z; w the positive rest) in base 231, each in square-root steps up to 0.75 (fine where
	// turns are small). Anything else there is no turn
	float3x3 DeformRotation(float a_w)
	{
		if (!(a_w >= 4194304.0 && a_w < 16777216.0))
			return float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
		uint n = (uint)(a_w - 4194304.0);
		float3 s = (float3(n / 53361, (n / 231) % 231, n % 231) - 115.0) / 115.0;
		float3 v = sign(s) * s * s * 0.75;
		float4 q = float4(v, sqrt(saturate(1.0 - dot(v, v))));
		q = normalize(q);
		float3 x2 = q.xyz * 2.0;
		float xx = q.x * x2.x, yy = q.y * x2.y, zz = q.z * x2.z;
		float xy = q.x * x2.y, xz = q.x * x2.z, yz = q.y * x2.z;
		float wx = q.w * x2.x, wy = q.w * x2.y, wz = q.w * x2.z;
		return float3x3(1 - yy - zz, xy - wz, xz + wy,
			xy + wz, 1 - xx - zz, yz - wx,
			xz - wy, yz + wx, 1 - xx - yy);
	}

	// Tangent-space meshes keep the first tangent-frame axis's x in Position.w. Where OTouch has put a turn there
	// instead, rebuild x from the other two axes; the y and z that survive in the vertex pick the handedness
	float DeformSafeTangentX(float a_w, float2 a_yz, float3 a_axis1, float3 a_axis2)
	{
		if (!(a_w >= 4194304.0 && a_w < 16777216.0))
			return a_w;
		float3 rebuilt = cross(a_axis1, a_axis2);
		return dot(rebuilt.yz, a_yz) < 0.0 ? -rebuilt.x : rebuilt.x;
	}
}

#endif  // __SKINNED_DEPENDENCY_HLSL__
