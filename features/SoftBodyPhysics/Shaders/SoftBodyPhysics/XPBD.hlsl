// Soft Body Physics: the XPBD solver (Macklin and Mueller 2021, "A Constraint-based Formulation of Stable
// Neo-Hookean Materials"; Macklin et al. 2019, "Small Steps in Physics Simulation"), a second way to move the
// soft parts beside the modal one.
//
// Each soft part has a coarse lattice of its own (Xpbd.cpp: at most 2048 points), cubes split six ways. A coarse
// point's anchor, where the skeleton puts it, is an affine mix of the fine cage's skinned anchors round it. It
// keeps its offset o from that anchor and its velocity u against it. A change of the anchor's velocity between
// frames (start, stop, turn, bounce) kicks u the other way: that is the inertia. Gravity pulls the parts the
// modal solver treats as linear (butt, belly), which sag from the mesh there too; the breasts' mesh is taken as
// already hanging, as the modal solver's hyperelastic breasts take it standing.
//
// Per frame: xBegin (kick, masses: one thread per coarse point), xSolve (one thread group per part runs every
// substep: its offsets in group shared memory, its tetrahedra coloured so no two of a colour share a point and each
// colour is solved in place, Gauss-Seidel, one iteration per substep), xWrite (each fine cage point takes its
// offset from the coarse tetrahedron it sits in, as the modal pass would write it).
//
// Registers t3, t8-t10, u1, u2 are the ones the main soft body shader binds; t16-t21, u7, b2 are this file's.

cbuffer XFrame : register(b2)
{
	float h;         // the substep (s)
	float frameDt;   // the game's frame time (s)
	uint reset;      // nonzero: every point starts at rest
	uint coarse;     // coarse points
	float4 gravity;  // world, game units/s^2, scaled per part by xParts[part * 2 + 1].w
	float scale;     // the actor's: masses go as its cube
	uint substeps;
	uint fine;  // fine cage points
	float pad;
};

struct CoarsePoint
{
	uint4 fine;     // the fine points its anchor follows
	float4 w;       // affine weights (sum 1)
	float restVol;  // the flesh it carries (skin units^3)
	float depth;    // 0 skin, 1 bone; past kPinned it rides the bone
	uint part;
	float pad;
};

struct CoarseTet
{
	uint4 idx;
	float fill;  // how much of it is flesh
	float skin;  // the skin membrane's share
	float2 pad;
};

struct FineEmbed
{
	uint4 c;  // c.x 0xFFFFFFFF: not riding the coarse lattice
	float4 b;
};

StructuredBuffer<float4> cagePts : register(t3);  // rest position (skin space), w = depth
StructuredBuffer<uint> cagePtPart : register(t10);
StructuredBuffer<CoarsePoint> cPts : register(t16);
StructuredBuffer<float4> xParts : register(t17);  // per part: (mu, lambda, skin mu, damping), (density, on, skin lambda, gravity scale)
StructuredBuffer<CoarseTet> cTets : register(t18);
StructuredBuffer<uint4> cRanges : register(t19);   // per group: (part, first point, points, first colour), (colours, 0, 0, 0)
StructuredBuffer<uint2> cColours : register(t20);  // first tetrahedron, count
StructuredBuffer<FineEmbed> fEmbed : register(t21);

RWStructuredBuffer<float4> cageWorld : register(u1);  // each fine point's offset from its anchor (w = depth): what is drawn
RWStructuredBuffer<float4> cageState : register(u2);  // per fine point: position, velocity, anchor, scratch
RWStructuredBuffer<float4> xState : register(u7);     // per coarse point: o (w = set), u (w = 1 / mass), anchor (w = set), last anchor velocity (w = set), o at the substep's start

static const float kUnit = 0.014286;   // metres per game unit
static const float kPinned = 0.85;
static const float kMaxKick = 300.0;   // the largest change of anchor velocity taken in one frame (units/s)
static const float kMaxOffset = 30.0;  // further than this from its anchor a point is reset
static const uint kGroup = 256;
static const uint kMaxCoarse = 2048;

// not finite (NaN or infinite), checked on the bits: the compiler may assume isnan() is false and drop it
bool Bad(float3 a_v)
{
	return any((asuint(a_v) & 0x7F800000) == 0x7F800000);
}

bool PartOn(uint a_part)
{
	return a_part < 16 && xParts[a_part * 2 + 1].y > 0;
}

[numthreads(64, 1, 1)] void xBegin(uint3 id : SV_DispatchThreadID)
{
	const uint i = id.x;
	if (i >= coarse)
		return;
	const CoarsePoint cp = cPts[i];
	if (!PartOn(cp.part))
		return;
	float3 anchor = 0;
	[unroll] for (uint k = 0; k < 4; ++k) anchor += cp.w[k] * cageState[cp.fine[k] * 4 + 2].xyz;
	float4 o = xState[i * 5], u = xState[i * 5 + 1];
	const float4 lastA = xState[i * 5 + 2], lastV = xState[i * 5 + 3];
	const float3 va = frameDt > 0 && lastA.w > 0 ? (anchor - lastA.xyz) / frameDt : 0;
	const bool teleport = dot(va, va) > 4e6;
	const bool pinned = cp.depth > kPinned;
	const bool bad = reset != 0 || o.w == 0 || Bad(o.xyz) || Bad(u.xyz) || length(o.xyz) > kMaxOffset;
	if (bad || pinned || teleport) {
		o = float4(0, 0, 0, 1);
		u.xyz = 0;
	} else if (lastV.w > 0) {
		float3 dv = va - lastV.xyz;
		const float l = length(dv);
		if (l > kMaxKick)
			dv *= kMaxKick / l;
		u.xyz -= dv;
	}
	const float m3 = kUnit * scale;
	const float m = xParts[cp.part * 2 + 1].x * cp.restVol * m3 * m3 * m3;
	u.w = pinned || !(m > 0) ? 0 : 1.0 / m;
	xState[i * 5] = o;
	xState[i * 5 + 1] = u;
	xState[i * 5 + 2] = float4(anchor, 1);
	xState[i * 5 + 3] = float4(teleport ? 0 : va, teleport ? 0 : 1);
}

groupshared float3 gO[kMaxCoarse];

// the rest-to-now map of a tetrahedron, transposed (rows: F's columns), from the inverse rest edge matrix tm
float3x3 DeformationT(float3 a_q[4], float3x3 a_tm)
{
	return mul(transpose(a_tm), float3x3(a_q[1] - a_q[0], a_q[2] - a_q[0], a_q[3] - a_q[0]));
}

// one XPBD constraint on a tetrahedron, its multiplier starting at zero (one iteration per substep)
void Project(float a_c, float3x3 a_dcdft, float3x3 a_tm, float a_w[4], float a_alphaT, inout float3 a_o[4])
{
	const float3x3 g3 = mul(a_tm, a_dcdft);
	float3 g[4];
	g[1] = g3[0];
	g[2] = g3[1];
	g[3] = g3[2];
	g[0] = -(g[1] + g[2] + g[3]);
	float sw = 0;
	[unroll] for (uint c = 0; c < 4; ++c) sw += a_w[c] * dot(g[c], g[c]);
	// gradients are per game unit; the masses and compliance are SI, so the gradients are taken per metre
	const float invU2 = 1.0 / (kUnit * kUnit);
	const float denom = sw * invU2 + a_alphaT;
	if (!(denom > 0))
		return;
	const float dl = -a_c / denom;
	[unroll] for (uint k = 0; k < 4; ++k) a_o[k] += a_w[k] * g[k] * (dl * invU2);
}

void SolveTet(CoarseTet a_t, uint a_first, float4 a_mat, float4 a_mat2, float a_h2)
{
	float3 a[4], o[4], q[4];
	float w[4];
	uint l[4];
	[unroll] for (uint c = 0; c < 4; ++c)
	{
		l[c] = a_t.idx[c] - a_first;
		a[c] = xState[a_t.idx[c] * 5 + 2].xyz;
		w[c] = xState[a_t.idx[c] * 5 + 1].w;
		o[c] = gO[l[c]];
	}
	if (w[0] + w[1] + w[2] + w[3] <= 0)
		return;
	const float3 e1 = a[1] - a[0], e2 = a[2] - a[0], e3 = a[3] - a[0];
	const float det = dot(e1, cross(e2, e3));
	if (abs(det) < 1e-6)
		return;
	const float3x3 tm = float3x3(cross(e2, e3), cross(e3, e1), cross(e1, e2)) / det;
	const float v0 = abs(det) / 6.0 * (kUnit * kUnit * kUnit);
	// the flesh in it and the skin over it: a coarse cell is partly air past the skin
	const float mu = a_mat.x * a_t.fill + a_mat.z * a_t.skin, la = a_mat.y * a_t.fill + a_mat2.z * a_t.skin;
	if (!(mu > 0) || !(la > 0))
		return;

	// deviatoric: C = sqrt(tr(F^T F)), compliance 1 / (mu V)
	[unroll] for (uint c1 = 0; c1 < 4; ++c1) q[c1] = a[c1] + o[c1];
	float3x3 ft = DeformationT(q, tm);
	const float tr = dot(ft[0], ft[0]) + dot(ft[1], ft[1]) + dot(ft[2], ft[2]);
	const float sq = sqrt(max(tr, 1e-8));
	Project(sq, ft / sq, tm, w, 1.0 / (mu * v0 * a_h2), o);

	// hydrostatic: C = det F - (1 + mu / lambda), compliance 1 / (lambda V)
	[unroll] for (uint c2 = 0; c2 < 4; ++c2) q[c2] = a[c2] + o[c2];
	ft = DeformationT(q, tm);
	const float j = dot(ft[0], cross(ft[1], ft[2]));
	const float3x3 dj = float3x3(cross(ft[1], ft[2]), cross(ft[2], ft[0]), cross(ft[0], ft[1]));
	Project(j - (1.0 + mu / la), dj, tm, w, 1.0 / (la * v0 * a_h2), o);

	[unroll] for (uint c3 = 0; c3 < 4; ++c3) if (w[c3] > 0) gO[l[c3]] = o[c3];
}

[numthreads(kGroup, 1, 1)] void xSolve(uint3 gid : SV_GroupID, uint t : SV_GroupIndex)
{
	const uint4 r0 = cRanges[gid.x * 2], r1 = cRanges[gid.x * 2 + 1];
	const uint part = r0.x, first = r0.y, n = min(r0.z, kMaxCoarse), c0 = r0.w, nc = r1.x;
	if (!PartOn(part))
		return;  // the whole group: uniform
	const float4 mat = xParts[part * 2], mat2 = xParts[part * 2 + 1];
	const float3 g = gravity.xyz * mat2.w;
	const float damp = exp(-mat.w * h), h2 = h * h;

	for (uint k0 = t; k0 < n; k0 += kGroup) gO[k0] = xState[(first + k0) * 5].xyz;
	GroupMemoryBarrierWithGroupSync();

	[loop] for (uint s = 0; s < substeps; ++s)
	{
		for (uint k1 = t; k1 < n; k1 += kGroup) {
			const uint i = first + k1;
			float4 u = xState[i * 5 + 1];
			xState[i * 5 + 4] = float4(gO[k1], 0);
			if (u.w > 0) {
				u.xyz += g * h;
				xState[i * 5 + 1] = u;
				gO[k1] += u.xyz * h;
			}
		}
		GroupMemoryBarrierWithGroupSync();
		[loop] for (uint c = 0; c < nc; ++c)
		{
			const uint2 cr = cColours[c0 + c];
			for (uint k2 = t; k2 < cr.y; k2 += kGroup) SolveTet(cTets[cr.x + k2], first, mat, mat2, h2);
			GroupMemoryBarrierWithGroupSync();
		}
		for (uint k3 = t; k3 < n; k3 += kGroup) {
			const uint i = first + k3;
			float4 u = xState[i * 5 + 1];
			if (!(u.w > 0))
				continue;
			float3 o = gO[k3];
			u.xyz = (o - xState[i * 5 + 4].xyz) / h * damp;
			if (Bad(o) || Bad(u.xyz) || length(o) > kMaxOffset) {
				o = 0;
				u.xyz = 0;
			}
			gO[k3] = o;
			xState[i * 5 + 1] = u;
		}
		GroupMemoryBarrierWithGroupSync();
	}

	for (uint k4 = t; k4 < n; k4 += kGroup) xState[(first + k4) * 5] = float4(gO[k4], 1);
}

[numthreads(64, 1, 1)] void xWrite(uint3 id : SV_DispatchThreadID)
{
	const uint i = id.x;
	if (i >= fine)
		return;
	const FineEmbed e = fEmbed[i];
	if (e.c.x == 0xFFFFFFFF || !PartOn(cagePtPart[i]))
		return;
	const float depth = cagePts[i].w;
	float3 o = 0;
	if (depth <= kPinned)
		[unroll] for (uint k = 0; k < 4; ++k) o += e.b[k] * xState[e.c[k] * 5].xyz;
	cageWorld[i] = float4(o, depth);
	cageState[i * 4] = float4(o, 1);
	cageState[i * 4 + 1] = 0;
}
