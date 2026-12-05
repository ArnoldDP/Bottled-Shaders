// Near layer of the hybrid GI: screen-space radiance cascades.
// Phase 1 skeleton: writes no indirect light and full visibility, so the output can be
// wired up and inspected before any tracing exists.

RWTexture2D<float4> OutIrradianceAO : register(u0);

cbuffer PerFrame : register(b0)
{
	uint2 OutputSize;
	uint CascadeCount;
	uint _pad0;
};

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid.xy >= OutputSize))
		return;

	// rgb: indirect irradiance, a: ambient visibility (1 = unoccluded).
	OutIrradianceAO[dtid.xy] = float4(0, 0, 0, 1);
}
