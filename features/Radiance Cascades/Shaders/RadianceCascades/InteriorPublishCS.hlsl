// Interior layer, step 4: copy the probe records into six float 3D textures, one per ambient-cube
// face (rgb radiance, a the share of its rays that hit a surface), plus their validity, so the cascades can filter them in hardware with a wrapping sampler
// (the clipmap is toroidal). Faces are stored times validity; readers divide by the filtered validity.

#include "RadianceCascades/Common.hlsli"
#include "RadianceCascades/Interior.hlsli"

StructuredBuffer<ProbeRecord> Probes : register(t0);

RWTexture3D<float4> FacePX : register(u0);
RWTexture3D<float4> FaceNX : register(u1);
RWTexture3D<float4> FacePY : register(u2);
RWTexture3D<float4> FaceNY : register(u3);
RWTexture3D<float4> FacePZ : register(u4);
RWTexture3D<float4> FaceNZ : register(u5);
RWTexture3D<unorm float> Validity : register(u6);

float4 Face(ProbeRecord r, uint f)
{
	return float4(RecordFace(r, f), RecordHits(r, f));
}

[numthreads(4, 4, 4)] void main(uint3 dtid : SV_DispatchThreadID) {
	if (any(dtid >= kProbeDim))
		return;
	const ProbeRecord r = Probes[ClipmapLinear(dtid)];
	// A record from another world position (not yet updated after a scroll) counts as invalid.
	const int3 base = InteriorBase;
	const int3 wi = ClipmapWorldIndex(dtid, base);
	const float valid = r.tag == PackWorldIndex(wi) ? saturate(r.valid) : 0.0;
	FacePX[dtid] = Face(r, 0) * valid;
	FaceNX[dtid] = Face(r, 1) * valid;
	FacePY[dtid] = Face(r, 2) * valid;
	FaceNY[dtid] = Face(r, 3) * valid;
	FacePZ[dtid] = Face(r, 4) * valid;
	FaceNZ[dtid] = Face(r, 5) * valid;
	Validity[dtid] = valid;
}
