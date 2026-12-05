#include "Common/Random.hlsli"
#include "Common/SharedData.hlsli"

#define ICE_COVER_PROBE
#include "IceCover/IceCover.hlsli"

cbuffer ProbeParams : register(b0)
{
	uint PointCount;
	uint3 pad;
	float4 Points[64];
};

RWBuffer<float> Ice : register(u0);

[numthreads(64, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
	if (id.x >= PointCount)
		return;
	const float3 position = Points[id.x].xyz;
	const int lake = IceCover::FindLake(position);
	Ice[id.x] = lake < 0 ? 0.0 : IceCover::GetSolidIce(position, lake);
}
