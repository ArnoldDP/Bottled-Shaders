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
	float4 gravity;  // world, game units/s^2, scaled per part by xParts[part * 3 + 1].w
	float scale;     // the actor's: masses go as its cube
	uint substeps;
	uint fine;  // fine cage points
	float pad;
	float4 coreFrame[48];  // per part, 3 rows: its rigid core's frame (the chest's rotation, world), pivot in w
	float4 core[16];   // per part: its rigid core: x on, y spring back to the pose (w0^2), z damping (1/s), w how firmly the flesh holds it
	float4 core2[16];  // and: x how much of a push on the flesh goes on to it, y its cone for a part that stands right out (radians)
	float4 pull[16];   // per part: gravity's pull this frame (world, units/s^2): the world's less the sag the mesh already shows
	float4 swing[16];  // per part: where its bone springs have its bulk, from the pose (world); not used by the solve
};

// the colliders (hands, limbs, heads, shafts near the body), now and last frame: the substeps sweep from one to the other
cbuffer XCaps : register(b3)
{
	uint4 capInfo;  // x: how many, y: the hands and fingers (first | end << 16), z: grip (float bits), w: where the body's own chest starts (last)
	float4 ca[128];  // xyz end, w radius (its sign marks an open end: ignored here)
	float4 cb[128];
	float4 pa[128];
	float4 pb[128];
};

struct CoarsePoint
{
	uint4 fine;     // the fine points its anchor follows
	float4 w;       // affine weights (sum 1)
	float restVol;  // the flesh it carries (skin units^3)
	float depth;    // 0 skin, 1 bone; past kPinned it rides the bone
	uint part;
	float radius;  // half its lattice spacing (skin units): its contact sphere against the body's other parts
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
StructuredBuffer<uint> cageNbr : register(t6);     // the fine cage's lattice neighbours, 20 per point (0xFFFFFFFF: none)
StructuredBuffer<CoarsePoint> cPts : register(t16);
StructuredBuffer<float4> xParts : register(t17);  // per part: (mu, lambda, skin mu, damping), (density, on, skin lambda, gravity scale), (jolt threshold units/s^2, travel units, firmness 1/s, 0)
StructuredBuffer<CoarseTet> cTets : register(t18);
StructuredBuffer<uint4> cRanges : register(t19);   // per group: (part, first point, points, first colour), (colours, 0, 0, 0)
StructuredBuffer<uint2> cColours : register(t20);  // first tetrahedron, count
StructuredBuffer<FineEmbed> fEmbed : register(t21);

RWStructuredBuffer<float4> cageWorld : register(u1);  // each fine point's offset from its anchor (w = depth): what is drawn
RWStructuredBuffer<float4> cageState : register(u2);  // per fine point: position, velocity, anchor, scratch
RWStructuredBuffer<float4> xOut : register(u8);       // per part, 3 float4, its rigid core: turn (quaternion, the chest's frame), spin (rad/s,
                                                      // the same), statistics (degrees turned, cone, touched, 1)
RWStructuredBuffer<float4> xState : register(u7);     // per coarse point: o (w = set), u (w = 1 / mass), anchor (w = set), last anchor velocity (w = set), o at the substep's start (w: the nearest point of another part, uint bits)

static const float kUnit = 0.014286;   // metres per game unit
static const float kPinned = 0.85;
static const float kMaxKick = 300.0;   // the largest change of anchor velocity taken in one frame (units/s)
static const float kMaxOffset = 60.0;  // further than this from its anchor a point is reset (a breast rolled over moves its tip ~40)
static const uint kGroup = 256;
static const float kContactRelax = 0.25;  // the share of a penetration taken out per substep: soft, as a physics engine's error reduction (16 substeps still clear ~99% a frame)
static const float kMargin = 1.0;         // game units: contact starts this far out, easing in, so its depth grows smoothly from nothing
static const float kMaxPush = 2.0;       // game units per substep at most
static const float kDentFade = 3.0;      // game units: a collider this much deeper in the pose than the point is used to pushes in full
static const float kSettle = 0.7;        // 1/s: how fast a point gets used to a collider resting in its pose (an arm at the side)
static const float kUnsettle = 10.0;     // 1/s: and how fast it forgets one that has moved away
static const float kChestSkin = 0.5;      // the body's own chest pushes only points nearer the skin than this (the rest lies on it)
static const float kHandWide = 0.75;      // game units: hands and fingers push the core this much wider than they are (the lattice
                                         // can't miss them, and a hand carries the breast as a palm would)
static const float kCoreGravity = 0.35;  // the share of gravity's full turn on a breast's core: the full one, against its spring, swung it
                                         // nearly 90 degrees lying down; real breasts fall aside some 30-45
static const float kSpread = 0.5;         // the share of a contact's push evened out over the point's neighbours each substep: a
                                         // finger presses a soft dimple, not a crater of single points
static const float kSettleMax = 6.0;     // game units: at most this much is ever taken as resting there; deeper always pushes
static const float kPinch = 0.5;         // pushes this much at odds (|sum of ways| / sum of weights) hold the point in a pinch: eased
static const float kInward = 0.5;        // the share of a push into the part (toward its centre) that it takes: the rest of the body is behind
static const float kMinDamp = 4.0;       // 1/s: the least damping of a part's motion (the tissue's own, the modal rate alone rings on)
static const float kEndDamp = 40.0;      // 1/s: extra damping toward the travel limit, so a swing sinks into its end instead of rebounding
static const float kReachUp = 30.0, kReachDown = 5.0;  // 1/s: how fast the travel allowance grows on a touch and eases back after
static const float kSurface = 0.15;      // shallower than this a point is on the skin: it meets the body's other parts
static const float kPairReach = 4.0;     // game units past touching a partner is looked for (what a frame can close)
static const uint kNone = 0xFFFFFFFF;
static const float kOwned = 2.0;         // written as the fine point's depth: the main shader's later contact, pressure and sway leave it alone
static const uint kMaxCoarse = 2048;

// not finite (NaN or infinite), checked on the bits: the compiler may assume isnan() is false and drop it
// quaternions (xyz, w): product, the rotation by a vector (axis times angle) and back, and as a matrix (rows)
float4 QMul(float4 a_a, float4 a_b)
{
	return float4(a_a.w * a_b.xyz + a_b.w * a_a.xyz + cross(a_a.xyz, a_b.xyz), a_a.w * a_b.w - dot(a_a.xyz, a_b.xyz));
}
float4 QExp(float3 a_v)
{
	const float th = length(a_v);
	return th < 1e-8 ? normalize(float4(0.5 * a_v, 1)) : float4(a_v * (sin(0.5 * th) / th), cos(0.5 * th));
}
float3 QLog(float4 a_q)
{
	const float4 q = a_q.w < 0 ? -a_q : a_q;
	const float  l = length(q.xyz);
	return l < 1e-8 ? 2 * q.xyz : q.xyz * (2 * atan2(l, q.w) / l);
}
float3x3 QMat(float4 a_q)
{
	const float x = a_q.x, y = a_q.y, z = a_q.z, w = a_q.w;
	return float3x3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
		2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
		2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
}

// a pose place carried by its part's rigid core (turned a_r about a_p): in full in the flesh, easing to none at the base on the chest wall
float  CoreShare(float a_depth) { return saturate((kPinned - a_depth) / 0.5); }
float3 Swung(float3x3 a_r, float3 a_p, float3 a_a, float a_depth)
{
	return lerp(a_a, a_p + mul(a_r, a_a - a_p), CoreShare(a_depth));
}

bool Bad(float3 a_v)
{
	return any((asuint(a_v) & 0x7F800000) == 0x7F800000);
}

bool PartOn(uint a_part)
{
	return a_part < 16 && xParts[a_part * 3 + 1].y > 0;
}

// how deep the deepest collider lies inside a_x (the point's place in the pose) at the end of the frame, game units (0: none)
float Inside(float3 a_x)
{
	float deepest = 0;
	[loop] for (uint c = 0; c < capInfo.x; ++c)
	{
		const float3 a = ca[c].xyz, ab = cb[c].xyz - a;
		const float  t = saturate(dot(a_x - a, ab) / max(dot(ab, ab), 1e-6));
		deepest = max(deepest, lerp(abs(ca[c].w), abs(cb[c].w), t) - length(a_x - (a + ab * t)));
	}
	return deepest;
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
	// past kPinned it rides the bone, unless the part slides on the chest wall (.w of its third row: the wall's stiffness)
	const bool pinned = cp.depth > kPinned && !(xParts[cp.part * 3 + 2].w > 0);
	const bool bad = reset != 0 || o.w == 0 || Bad(o.xyz) || Bad(u.xyz) || length(o.xyz) > kMaxOffset;
	if (bad || pinned || teleport) {
		o = float4(0, 0, 0, 1);
		u.xyz = 0;
	} else if (lastV.w > 0 && cp.depth <= kPinned) {  // the base rides the body: a jolt reaches it only through the flesh
		// the jolt: only the change of the body's speed beyond what its threshold allows over the frame reaches the flesh (a walk
		// stays calm, a landing still bounces), at most kMaxKick
		float3 dv = va - lastV.xyz;
		const float l = length(dv), keep = max(l - xParts[cp.part * 3 + 2].x * frameDt, 0);
		u.xyz -= l > 1e-6 ? dv * (min(keep, kMaxKick) / l) : 0;
	}
	const float m3 = kUnit * scale;
	const float m = xParts[cp.part * 3 + 1].x * cp.restVol * m3 * m3 * m3;
	u.w = pinned || !(m > 0) ? 0 : 1.0 / m;
	xState[i * 5] = o;
	xState[i * 5 + 1] = u;
	// what the point is used to having inside its pose (kept in the anchor's w, plus 1): a collider that rests there (an arm at the side,
	// in the breast's side in the pose itself) is settled into over a second or two and pushes nothing; one that moves in faster (a
	// squeeze, a push-up, a hand) is deeper than that and pushes. A fresh or reset point takes what's there as settled
	const float inside = min(Inside(anchor), kSettleMax);
	const float wasSettled = lastA.w - 1;
	float settled = inside;
	if (!(bad || teleport) && lastA.w >= 1 && !Bad(float3(wasSettled, 0, 0)))
		settled = lerp(wasSettled, inside, 1 - exp(-(inside > wasSettled ? kSettle : kUnsettle) * frameDt));
	xState[i * 5 + 2] = float4(anchor, 1 + clamp(settled, 0, kSettleMax));
	xState[i * 5 + 3] = float4(teleport ? 0 : va, teleport ? 0 : 1);
}

groupshared float3 gO[kMaxCoarse];
groupshared float4 gR[kGroup];  // the shape match's sums
groupshared float3 gRot[3];     // and its rotation (rows)
groupshared float3 gCentre;     // the part's anchor centroid: the wall's normal at a base point points away from it
groupshared uint   gTouch[2];   // anything of the part touched in the substep (alternating)
groupshared uint   gCapOn[128];  // each collider: near the part this frame
groupshared uint   gCap[128];    // the ones that are, listed
groupshared uint   gCapN;
groupshared float  gReach;      // the part's travel allowance now (1: none extra), eased

// once a frame: each skin point's nearest skin point of another part of the body, if near enough to meet this frame
[numthreads(64, 1, 1)] void xPairs(uint3 id : SV_DispatchThreadID)
{
	const uint i = id.x;
	if (i >= coarse)
		return;
	const CoarsePoint cp = cPts[i];
	uint best = kNone;
	if (PartOn(cp.part) && cp.depth < kSurface && xState[i * 5 + 1].w > 0) {
		const float3 x = xState[i * 5 + 2].xyz + xState[i * 5].xyz;
		float bd = 1e30;
		[loop] for (uint j = 0; j < coarse; ++j)
		{
			const CoarsePoint cq = cPts[j];
			if (cq.part == cp.part || cq.depth >= kSurface || !PartOn(cq.part))
				continue;
			const float3 d = x - (xState[j * 5 + 2].xyz + xState[j * 5].xyz);
			const float l2 = dot(d, d), reach = (cp.radius + cq.radius) * scale + kPairReach;
			if (l2 < reach * reach && l2 < bd) {
				bd = l2;
				best = j;
			}
		}
	}
	xState[i * 5 + 4] = float4(xState[i * 5 + 4].xyz, asfloat(best));
}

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

// the travel limit, soft: a point moves freely up to half of its limit, then ever more stiffly toward the limit itself
float3 Travel(float3 a_o, float a_limit)
{
	const float l = length(a_o), knee = 0.5 * a_limit;
	if (!(a_limit > 0) || l <= knee)
		return a_o;
	return a_o * ((knee + knee * tanh((l - knee) / knee)) / l);
}

// the anchor partway through the frame: last frame's (this one's less its velocity times the frame) toward this one's
float3 AnchorAt(uint a_i, float a_f)
{
	const float4 v = xState[a_i * 5 + 3];
	return xState[a_i * 5 + 2].xyz - (v.w > 0 ? v.xyz * (frameDt * (1 - a_f)) : 0);
}

// the closest point on capsule c at frame fraction f, its radius there and where along it (0-1)
float3 Closest(uint a_c, float a_f, float3 a_x, out float a_r, out float a_t)
{
	const float3 a = lerp(pa[a_c].xyz, ca[a_c].xyz, a_f), b = lerp(pb[a_c].xyz, cb[a_c].xyz, a_f), ab = b - a;
	a_t = saturate(dot(a_x - a, ab) / max(dot(ab, ab), 1e-6));
	a_r = lerp(abs(ca[a_c].w), abs(cb[a_c].w), a_t);
	return a + ab * a_t;
}

// the colliders push the point out of themselves (most of the way, a substep at a time), its slip along them held by grip
// a_n: the summed outward ways of what it touched (weighted by depth), a_v: their surfaces' velocity, world, the same weights
bool IsHand(uint a_c) { return a_c >= (capInfo.y & 0xFFFF) && a_c < (capInfo.y >> 16); }

// a_core: what the hands add for the part's core alone: their push as if they were kHandWide wider (not applied to the flesh)
float3 Contact(uint a_i, float3 a_o, float3 a_start, float a_f0, float a_f1, float3 a_in, inout float3 a_n, inout float3 a_v, inout float3 a_core)
{
	const float3 anchor = AnchorAt(a_i, a_f1), anchorWas = AnchorAt(a_i, a_f0);
	// tested where the solver has the point, not where the bone springs' swing draws it: the swing is per vertex by its bone weights,
	// which the lattice doesn't have, and a part-wide guess at it put the fold's skin (which doesn't swing) through the fingers
	const float3 x = anchor + a_o;
	const float  settled = xState[a_i * 5 + 2].w - 1;
	// every capsule's push is weighed together and applied once (a Jacobi step): the result is the same in any order of the capsules,
	// and fingers side by side add up rather than taking turns
	float3 sumPush = 0, sumN = 0, sumHold = 0;
	float  sumW = 0;
	[loop] for (uint cc = 0; cc < gCapN; ++cc)  // only the colliders near the part (xSolve lists them once a frame)
	{
		const uint c = gCap[cc];
		float r, tc;
		const float3 q = Closest(c, a_f1, x, r, tc);
		const float3 d = x - q;
		const float l = length(d);
		const bool hand = IsHand(c);
		if (l >= r + (hand ? max(kMargin, kHandWide) : kMargin) || l < 1e-4 || (c >= capInfo.w && cPts[a_i].depth > kChestSkin))
			continue;
		float rr, tr;
		// how far the capsule lies inside the point's place in the pose (an arm at the side lies in the breast's side there)
		const float restGap = length(anchor - Closest(c, a_f1, anchor, rr, tr));
		const float through = rr - restGap;
		// a collider lying in the pose only as deep as the point is used to (resting there) pushes nothing; deeper, it has moved in
		// and pushes, in full kDentFade past it. One clear of the pose always pushes
		// hands and fingers never settle: one resting on the breast in a pose is still holding it
		const float fade = through <= 0 || hand ? 1.0 : saturate((through - settled) / kDentFade);
		if (!(fade > 0))
			continue;
		const float3 nn = d / l;
		if (hand)
			a_core += nn * min(saturate((r + kHandWide - l) / kHandWide) * kHandWide * kContactRelax * 0.5, kMaxPush);  // half: it adds to the real push
		if (l >= r + kMargin)
			continue;  // a hand's wide reach only: nothing on the flesh
		// the depth past the margin's soft knee: quadratic through the margin either side of the surface, linear deeper in
		const float pen = l < r - kMargin ? r - l : (r + kMargin - l) * (r + kMargin - l) / (4 * kMargin);
		const float push = min(pen * kContactRelax, kMaxPush) * fade;
		// slip: how the point moved this substep against how the capsule's surface there moved
		const float3 capMove = (lerp(ca[c].xyz - pa[c].xyz, cb[c].xyz - pb[c].xyz, tc)) * (a_f1 - a_f0);
		const float3 slip = (x - (anchorWas + a_start)) - capMove;
		const float3 st = slip - nn * dot(slip, nn);
		const float ls = length(st);
		const float3 hold = ls > 1e-5 ? st * min(1.0, asfloat(capInfo.z) * push / ls) : 0;  // grip: slip up to this times the push is held
		const float w = pen * fade;
		sumPush += nn * push * w;
		sumHold += hold * w;
		sumN += nn * w;
		sumW += w;
		a_n += nn * w;
		a_v += lerp(ca[c].xyz - pa[c].xyz, cb[c].xyz - pb[c].xyz, tc) / max(frameDt, 1e-4) * w;
	}
	if (!(sumW > 1e-6))
		return a_o;
	float3 dx = (sumPush - sumHold) / sumW;
	// pinched between colliders pushing opposite ways: the pushes would flip it back and forth, so they're eased as they disagree
	const float coherence = length(sumN) / sumW;
	dx *= saturate(coherence / kPinch);
	// into the part the flesh has the rest of the body behind it: it takes only part of a push that way
	const float inward = dot(dx, a_in);
	if (inward > 0)
		dx -= a_in * inward * (1 - kInward);
	return a_o + dx;
}

// the body's other parts: each skin point is kept from coming nearer its partner (xPairs) than they touch, or than they sit at rest
// where they already touch there (the cleavage, the breasts on the belly). Half the overlap each (the partner takes the other half),
// the partner as it ended last frame, on its anchor now
float3 Flesh(uint a_i, uint a_p, float3 a_o, float a_f, inout float3 a_n, inout float3 a_v)
{
	if (a_p == kNone || a_p >= coarse)
		return a_o;
	const float3 ai = AnchorAt(a_i, a_f), ap = AnchorAt(a_p, a_f);
	const float3 d = (ai + a_o) - (ap + xState[a_p * 5].xyz);
	const float l = length(d), rest = length(ai - ap);
	const float touch = min((cPts[a_i].radius + cPts[a_p].radius) * scale, rest);
	if (l >= touch || l < 1e-4)
		return a_o;
	const float3 nn = d / l;
	const float w = touch - l;
	a_n += nn * w;
	a_v += (xState[a_p * 5 + 1].xyz + xState[a_p * 5 + 3].xyz) * w;  // the partner's velocity: its own on its anchor's
	return a_o + nn * min(0.5 * w * kContactRelax, kMaxPush);
}

float4 ReduceSum(uint a_t, float4 a_v)
{
	gR[a_t] = a_v;
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint s = kGroup / 2; s > 0; s >>= 1)
	{
		if (a_t < s)
			gR[a_t] += gR[a_t + s];
		GroupMemoryBarrierWithGroupSync();
	}
	const float4 r = gR[0];
	GroupMemoryBarrierWithGroupSync();
	return r;
}

// the rotation part of a_a (Mueller et al. 2016, "A Robust Method to Extract the Rotational Part of Deformations")
float3x3 Rotation(float3x3 a_a)
{
	float4 q = float4(0, 0, 0, 1);  // xyz, w
	float3x3 r = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
	const float3 ac0 = float3(a_a[0][0], a_a[1][0], a_a[2][0]), ac1 = float3(a_a[0][1], a_a[1][1], a_a[2][1]), ac2 = float3(a_a[0][2], a_a[1][2], a_a[2][2]);
	[loop] for (uint it = 0; it < 24; ++it)
	{
		const float x = q.x, y = q.y, z = q.z, w = q.w;
		r = float3x3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
			2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
			2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
		const float3 rc0 = float3(r[0][0], r[1][0], r[2][0]), rc1 = float3(r[0][1], r[1][1], r[2][1]), rc2 = float3(r[0][2], r[1][2], r[2][2]);
		const float3 om = (cross(rc0, ac0) + cross(rc1, ac1) + cross(rc2, ac2)) / (abs(dot(rc0, ac0) + dot(rc1, ac1) + dot(rc2, ac2)) + 1e-9);
		const float wl = length(om);
		if (wl < 1e-9)
			break;
		const float3 ax = om / wl;
		const float4 dq = float4(ax * sin(0.5 * wl), cos(0.5 * wl));
		q = normalize(float4(dq.w * q.xyz + q.w * dq.xyz + cross(dq.xyz, q.xyz), dq.w * q.w - dot(dq.xyz, q.xyz)));
	}
	return r;
}

// shape matching (Mueller et al. 2005) over the whole part, softly: its free points drawn toward the rest shape turned and moved as the
// part has, so a push moves the part as a whole (it gives, turns and slides off the hand) instead of only denting it
void ShapeMatch(uint a_t, uint a_first, uint a_n, float a_alpha)
{
	float4 sx = 0, sa = 0;
	for (uint k = a_t; k < a_n; k += kGroup) {
		const uint i = a_first + k;
		const float m = cPts[i].restVol;
		const float3 a = xState[i * 5 + 2].xyz;
		sx += float4((a + gO[k]) * m, m);
		sa += float4(a * m, 0);
	}
	const float4 tx = ReduceSum(a_t, sx), ta = ReduceSum(a_t, sa);
	const float3 cx = tx.xyz / max(tx.w, 1e-12), ca0 = ta.xyz / max(tx.w, 1e-12);
	float4 r0 = 0, r1 = 0, r2 = 0;
	for (uint k2 = a_t; k2 < a_n; k2 += kGroup) {
		const uint i = a_first + k2;
		const float m = cPts[i].restVol;
		const float3 a = xState[i * 5 + 2].xyz;
		const float3 p = a + gO[k2] - cx, q = a - ca0;
		r0.xyz += m * p.x * q;
		r1.xyz += m * p.y * q;
		r2.xyz += m * p.z * q;
	}
	const float3 A0 = ReduceSum(a_t, r0).xyz, A1 = ReduceSum(a_t, r1).xyz, A2 = ReduceSum(a_t, r2).xyz;
	if (a_t == 0) {
		const float3x3 R = Rotation(float3x3(A0, A1, A2));
		gRot[0] = R[0];
		gRot[1] = R[1];
		gRot[2] = R[2];
	}
	GroupMemoryBarrierWithGroupSync();
	const float3x3 R = float3x3(gRot[0], gRot[1], gRot[2]);
	if (tx.w > 0 && a_alpha > 0)
		for (uint k3 = a_t; k3 < a_n; k3 += kGroup) {
			const uint i = a_first + k3;
			if (!(xState[i * 5 + 1].w > 0))
				continue;
			const float3 a = xState[i * 5 + 2].xyz;
			const float3 goal = mul(R, a - ca0) + cx;
			gO[k3] += (goal - (a + gO[k3])) * a_alpha;
		}
	GroupMemoryBarrierWithGroupSync();
}

[numthreads(kGroup, 1, 1)] void xSolve(uint3 gid : SV_GroupID, uint t : SV_GroupIndex)
{
	const uint4 r0 = cRanges[gid.x * 2], r1 = cRanges[gid.x * 2 + 1];
	const uint part = r0.x, first = r0.y, n = min(r0.z, kMaxCoarse), c0 = r0.w, nc = r1.x;
	if (!PartOn(part))
		return;  // the whole group: uniform
	const float4 mat = xParts[part * 3], mat2 = xParts[part * 3 + 1], mat3 = xParts[part * 3 + 2];
	const float3 g = pull[min(part, 15u)].xyz;
	const float damp = exp(-max(mat.w, kMinDamp) * h), h2 = h * h, travel = mat3.y, firm = mat3.z, slideK = mat3.w;

	float4 sc = 0;
	for (uint k0 = t; k0 < n; k0 += kGroup) {
		gO[k0] = xState[(first + k0) * 5].xyz;
		sc += float4(xState[(first + k0) * 5 + 2].xyz, 1);
	}
	gR[t] = sc;
	if (t == 0) {
		gTouch[0] = 0;
		gTouch[1] = 0;
		gReach = clamp(xState[first * 5].w, 1.0, 1.5);
	}
	GroupMemoryBarrierWithGroupSync();
	for (uint w0 = kGroup / 2; w0 > 0; w0 >>= 1) {
		if (t < w0)
			gR[t] += gR[t + w0];
		GroupMemoryBarrierWithGroupSync();
	}
	if (t == 0)
		gCentre = gR[0].xyz / max(gR[0].w, 1);
	GroupMemoryBarrierWithGroupSync();
	const float3 centre = gCentre;
	// The colliders near the part, listed once: every point tried every collider in every substep (3,000 points, 7 substeps, some
	// 80 capsules: most of the solve's time), and nearly all of them are an arm's length away. A collider counts as near when it comes
	// within the part's reach (its farthest anchor from its middle, and kCullPad for how far the flesh moves off its anchors and a
	// hand's wide reach), now or where it was last frame
	{
		const float kCullPad = 14.0;
		float far2 = 0;
		for (uint kf = t; kf < n; kf += kGroup) {
			const float3 dd = xState[(first + kf) * 5 + 2].xyz - centre;
			far2 = max(far2, dot(dd, dd));
		}
		gR[t] = float4(far2, 0, 0, 0);
		GroupMemoryBarrierWithGroupSync();
		for (uint w1 = kGroup / 2; w1 > 0; w1 >>= 1) {
			if (t < w1)
				gR[t].x = max(gR[t].x, gR[t + w1].x);
			GroupMemoryBarrierWithGroupSync();
		}
		const float bound = sqrt(gR[0].x) + kCullPad;
		GroupMemoryBarrierWithGroupSync();
		if (t < 128) {
			uint nearIt = 0;
			if (t < capInfo.x) {
				const float  r = max(abs(ca[t].w), abs(cb[t].w));
				const float3 ab = cb[t].xyz - ca[t].xyz, pab = pb[t].xyz - pa[t].xyz;
				const float3 q1 = ca[t].xyz + ab * saturate(dot(centre - ca[t].xyz, ab) / max(dot(ab, ab), 1e-6));
				const float3 q0 = pa[t].xyz + pab * saturate(dot(centre - pa[t].xyz, pab) / max(dot(pab, pab), 1e-6));
				nearIt = min(length(centre - q1), length(centre - q0)) < bound + r ? 1 : 0;
			}
			gCapOn[t] = nearIt;
		}
		GroupMemoryBarrierWithGroupSync();
		if (t == 0) {
			uint m = 0;
			for (uint c1 = 0; c1 < 128; ++c1)
				if (gCapOn[c1] != 0)
					gCap[m++] = c1;
			gCapN = m;
		}
		GroupMemoryBarrierWithGroupSync();
	}
	const float  cell = kUnit * scale;
	// the base in the pose (the points on the chest wall): what a breast turns on, and how far it stands out from it against how wide
	// it is there. A flat one can only be pressed and slid; one that stands out can be rolled right over on its base
	const bool coreOn = part < 16 && core[min(part, 15u)].x > 0;
	float4 sb = 0;
	if (slideK > 0 || coreOn)
		for (uint kb = t; kb < n; kb += kGroup)
			if (cPts[first + kb].depth > kPinned)
				sb += float4(xState[(first + kb) * 5 + 2].xyz, 1);
	const float4 tb = ReduceSum(t, sb);
	const bool   turns = (slideK > 0 || coreOn) && tb.w >= 3;
	const float3 baseRest = tb.xyz / max(tb.w, 1);
	float4 sr = 0;
	if (turns)
		for (uint kr = t; kr < n; kr += kGroup)
			if (cPts[first + kr].depth > kPinned)
				sr.x += length(xState[(first + kr) * 5 + 2].xyz - baseRest);
	const float baseR = ReduceSum(t, sr).x / max(tb.w, 1);
	const float standOut = length(centre - baseRest) / max(baseR, 1e-3);

	// the part's rigid core (Mueller et al. 2020, "Detailed Rigid Body Simulation with Extended Position Based Dynamics"): a rigid body on
	// a ball joint at the pivot, the flesh held to it by soft attachments solved with the flesh. A hand pushing the flesh pulls the core
	// along by the attachments (its share by the masses), so the push carries the whole breast with it and can roll it right over;
	// the core is held to the pose by an angular spring, softened while touched, and kept inside a cone that grows with how far the
	// breast stands out. Its turn and spin are kept in the chest's frame across frames
	const float4   coreP = core[min(part, 15u)];
	const bool     hasCore = part < 16 && coreP.x > 0 && turns;
	const float3x3 chest = float3x3(coreFrame[part * 3].xyz, coreFrame[part * 3 + 1].xyz, coreFrame[part * 3 + 2].xyz);
	const float4   coreQ = core2[min(part, 15u)];
	// its pivot: the bone's (a breast's Breast01), or, with no such bone (butt, belly: z set), the part's base, where it sits on the body
	const float3   pivot = coreQ.z > 0 ? baseRest : float3(coreFrame[part * 3].w, coreFrame[part * 3 + 1].w, coreFrame[part * 3 + 2].w);
	const float    cone = lerp(0.1, 1.0, saturate((standOut - 0.12) / 0.3)) * coreQ.y;  // a tenth of it flat, all of it full
	float4 q = float4(0, 0, 0, 1);
	float3 spin = 0;
	float3x3 inertiaInv = 0;
	float3   coreMoment = 0;  // the carried flesh's mass times its reach from the pivot, in the pose: gravity's lever on the core
	if (hasCore) {
		q = xOut[part * 3], spin = xOut[part * 3 + 1].xyz;
		if (reset != 0 || !(abs(length(q) - 1) < 0.1) || Bad(q.xyz) || Bad(spin))
			q = float4(0, 0, 0, 1), spin = 0;
		// its inertia about the pivot, in the pose, from the flesh it carries
		float4 i0 = 0, i1 = 0, i2 = 0;
		for (uint ki = t; ki < n; ki += kGroup) {
			const float w = xState[(first + ki) * 5 + 1].w;
			const float sh = CoreShare(cPts[first + ki].depth);
			if (w > 0 && sh > 0) {
				const float3 r = xState[(first + ki) * 5 + 2].xyz - pivot;
				const float  m = sh / w;
				i0 += m * float4(r.x * r.x, r.y * r.y, r.z * r.z, r.x * r.y);
				i1 += m * float4(r.x * r.z, r.y * r.z, 0, 0);
				i2 += float4(m * r, m);
			}
		}
		const float4 I0 = ReduceSum(t, i0), I1 = ReduceSum(t, i1);
		coreMoment = ReduceSum(t, i2).xyz;
		float3x3     I = float3x3(I0.y + I0.z, -I0.w, -I1.x, -I0.w, I0.x + I0.z, -I1.y, -I1.x, -I1.y, I0.x + I0.y);
		const float  tr = I[0][0] + I[1][1] + I[2][2];
		I += float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1) * max(1e-3 * tr, 1e-6);
		const float3 c0 = cross(I[1], I[2]), c1 = cross(I[2], I[0]), c2 = cross(I[0], I[1]);
		const float  det = dot(I[0], c0);
		inertiaInv = abs(det) > 1e-12 ? transpose(float3x3(c0, c1, c2)) / det : 0;
	}
	float3x3 coreR = hasCore ? mul(chest, mul(QMat(q), transpose(chest))) : float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
	[loop] for (uint s = 0; s < substeps; ++s)
	{
		for (uint k1 = t; k1 < n; k1 += kGroup) {
			const uint i = first + k1;
			float4 u = xState[i * 5 + 1];
			xState[i * 5 + 4] = float4(gO[k1], xState[i * 5 + 4].w);
			if (u.w > 0) {
				u.xyz += g * h;
				xState[i * 5 + 1] = u;
				gO[k1] += u.xyz * h;
			}
		}
		GroupMemoryBarrierWithGroupSync();
		float4 qWas = q;
		if (hasCore) {
			// gravity's turn on it: the pose's pull (what the mesh's sag doesn't already show) on the carried flesh's weight, as it hangs now
			{
				const float3   rW = mul(coreR, coreMoment);
				const float3x3 invW = mul(coreR, mul(inertiaInv, transpose(coreR)));
				const float3   dw = mul(transpose(chest), mul(invW, cross(rW, g))) * (kCoreGravity * h);
				if (!Bad(dw))
					spin += dw;
			}
			// the core moves on by its spin, then its spring back to the pose (softer while it's held) as one XPBD step
			q = normalize(QMul(QExp(spin * h), q));
			const float soft = lerp(1.0, 0.1, saturate((gReach - 1) * 2));
			const float aTilde = 1.0 / max(coreP.y * soft * h2, 1e-12);
			q = normalize(QMul(QExp(-QLog(q) / (1 + aTilde)), q));
			coreR = mul(chest, mul(QMat(q), transpose(chest)));
		}
		if (t == 0) {
			gTouch[(s + 1) & 1] = 0;
			// up fast on a touch, back down over a fraction of a second after: letting go doesn't snap the flesh back
			const float target = gTouch[s & 1] != 0 ? 1.5 : 1.0;
			gReach = lerp(gReach, target, 1 - exp(-(target > gReach ? kReachUp : kReachDown) * h));
		}
		[loop] for (uint c = 0; c < nc; ++c)
		{
			const uint2 cr = cColours[c0 + c];
			for (uint k2 = t; k2 < cr.y; k2 += kGroup) SolveTet(cTets[cr.x + k2], first, mat, mat2, h2);
			GroupMemoryBarrierWithGroupSync();
		}
		if (firm > 0)
			ShapeMatch(t, first, n, 1 - exp(-firm * h));
		const float f1 = float(s + 1) / float(substeps), f0 = float(s) / float(substeps);
		const float3x3 coreInvW = mul(coreR, mul(inertiaInv, transpose(coreR)));  // the core's inverse inertia as it's turned now
		float3 coreTurn = 0;  // this thread's attachments' pull on the core this substep (world)
		for (uint k3 = t; k3 < n; k3 += kGroup) {
			const uint i = first + k3;
			float4 u = xState[i * 5 + 1];
			if (!(u.w > 0)) {
				xState[i * 5 + 4].xyz = 0;  // this substep's push (for the spreading below): none
				continue;
			}
			float3 o = gO[k3];
			const float4 st4 = xState[i * 5 + 4];
			const float3 start = st4.xyz;
			const CoarsePoint cp = cPts[i];
			if (cp.depth > kPinned) {
				// the base slides on the chest wall: nothing into or off it, and along it the loose layer behind holds it as a spring
				// of the wall's stiffness over the point's share of it (the modal solver's slide), one XPBD constraint
				const float3 nw = normalize(xState[i * 5 + 2].xyz - centre + 1e-6);
				o -= nw * dot(o, nw);
				const float side = 2 * cp.radius * cell, at = 1.0 / (slideK * side * side * h2);
				o -= o * (u.w / (u.w + at));
				o = Travel(o, 0.3 * travel * gReach);  // the loose layer lets it slide only so far (further while held)
			}
			// while it's being pressed the travel limit lets it go further: a hand moves the whole part, the limit only stops jolts
			const float reach = gReach;
			const float3 a = xState[i * 5 + 2].xyz;
			const float3 home = hasCore ? Swung(coreR, pivot, a, cp.depth) : a;  // where the core carries the point's pose place
			const float3 rel = Travel(a + o - home, reach * travel * lerp(0.35, 1.0, saturate(1 - cp.depth / kPinned)));
			const float  share = hasCore ? CoreShare(cp.depth) : 0;
			const float  stray = length(rel);
			// the travel limit and the attachment both tie the point to the core: each is solved between the two by their inverse
			// masses (the core's at the point through its inertia), so what holds the flesh back pushes the core on in turn. A hand
			// pressing the flesh to its limit carries the whole breast. Their pulls on the core are summed over the flesh (each
			// point's alone, a Jacobi step)
			const float3 over = (a + o - home) - rel;  // what the limit takes off
			if (share > 0) {
				const float3 x = a + o, r = x - pivot;
				// the limit, as a hard constraint
				const float  ol = length(over);
				if (ol > 1e-5) {
					const float3 nn = -over / ol, rn = cross(r, nn);
					const float  wb = dot(rn, mul(coreInvW, rn)), lam = ol * share / (u.w + wb);
					o += nn * (u.w * lam) - over * (1 - share);
					coreTurn += mul(coreInvW, cross(r, -lam * nn));
				}
				// the attachment, soft: only the deep flesh, so the skin and fat still shake on the core
				const float  hold = share * saturate((cp.depth - 0.35) / 0.35);
				const float3 x2 = a + o, gap = home - x2;
				const float  gl = length(gap);
				if (hold > 0 && gl > 1e-5) {
					const float3 nn = gap / gl, r2 = x2 - pivot, rn = cross(r2, nn);
					const float  wb = dot(rn, mul(coreInvW, rn)), aT = u.w * (1 / coreP.w - 1);
					const float  lam = gl * hold / (u.w + wb + aT);
					o += nn * (u.w * lam);
					coreTurn += mul(coreInvW, cross(r2, -lam * nn));
				}
			} else
				o = home + rel - a;
			// the velocity is taken before the contacts push (split impulse): a push-out moves the flesh but gives it no speed, so
			// nothing is flung back out of a press to wobble
			// toward the end of its travel the swing is damped ever more: it sinks into the limit and settles rather than rebounding
			const float lim = reach * travel, endF = lim > 0 ? saturate((stray - 0.4 * lim) / (0.6 * lim)) : 0;
			u.xyz = (o - start) / h * damp * exp(-kEndDamp * endF * endF * h) * (cp.depth > kPinned ? exp(-30 * h) : 1.0);  // the base's slide is heavily damped
			float3 cn = 0, cv = 0, pushed = 0;
			if (capInfo.x > 0) {
				const float3 pre = o;
				float3       wide = 0;
				o = Contact(i, o, start, f0, f1, normalize(centre - xState[i * 5 + 2].xyz + 1e-6), cn, cv, wide);
				pushed = o - pre;
				// flesh pressed is backed by the breast behind it (tissue gives little under compression, much to a shake): the push
				// goes on to the core as the momentum it gave the point, so a hand carries the whole breast
				if (share > 0)
					coreTurn += mul(coreInvW, cross(a + o - pivot, (o - pre + wide) / u.w)) * share * coreQ.x;
			}
			o = Flesh(i, asuint(st4.w), o, f1, cn, cv);
			// against what it touches it keeps no speed into it (going away, it's free): it moves with the surface pushing it
			const float ln = length(cn);
			if (ln > 1e-6) {
				const float3 nn = cn / ln, vs = cv / ln - xState[i * 5 + 3].xyz;  // the surface's velocity against the anchor
				u.xyz -= nn * min(dot(u.xyz - vs, nn), 0);
				InterlockedOr(gTouch[(s + 1) & 1], 1u);
			}
			if (Bad(o) || Bad(u.xyz) || length(o) > kMaxOffset) {
				o = 0;
				u.xyz = 0;
			}
			gO[k3] = o;
			xState[i * 5 + 1] = u;
			xState[i * 5 + 4].xyz = pushed;  // the substep's start isn't needed past here: it holds the push for the spreading
		}
		GroupMemoryBarrierWithGroupSync();
		// the pushes spread: each point moves toward its neighbours' mean push by kSpread (one Jacobi sweep over the lattice). Only where
		// the part is simulated on its own fine cage (a coarse point that is a fine one), whose neighbours the main shader lists
		{
			for (uint k6 = t; k6 < n; k6 += kGroup) {
				const uint        i = first + k6;
				const CoarsePoint cp = cPts[i];
				if (!(xState[i * 5 + 1].w > 0) || cp.w.x < 0.999)
					continue;
				float3 sum = 0;
				float  cnt = 0;
				[loop] for (uint kn = 0; kn < 20; ++kn) {
					const uint j = cageNbr[cp.fine.x * 20 + kn];
					if (j == 0xFFFFFFFF || j >= fine)
						break;
					const uint ci = fEmbed[j].c.x;
					if (ci < first || ci >= first + n)
						continue;
					sum += xState[ci * 5 + 4].xyz;
					cnt += 1;
				}
				if (cnt > 0)
					gO[k6] += kSpread * (sum / cnt - xState[i * 5 + 4].xyz);
			}
			GroupMemoryBarrierWithGroupSync();
		}
		if (hasCore) {
			const float3 dTurn = ReduceSum(t, float4(coreTurn, 0)).xyz;
			if (!Bad(dTurn))
				q = normalize(QMul(QExp(mul(transpose(chest), dTurn)), q));
			// the cone: held at its edge, and no spin on outward past it
			float3      th = QLog(q);
			const float ang = length(th);
			const bool  capped = ang > cone && ang > 1e-6;
			if (capped)
				q = QExp(th * (cone / ang)), th = th * (cone / ang);
			spin = QLog(QMul(q, float4(-qWas.xyz, qWas.w))) / h * exp(-coreP.z * h);
			if (capped) {
				const float3 nn = th / max(length(th), 1e-6);
				spin -= nn * max(dot(spin, nn), 0);
			}
			if (Bad(spin) || Bad(q.xyz))
				q = float4(0, 0, 0, 1), spin = 0;
		}
	}

	for (uint k4 = t; k4 < n; k4 += kGroup) xState[(first + k4) * 5] = float4(gO[k4], k4 == 0 ? max(gReach, 1.0) : 1.0);

	if (t == 0 && part < 16)
		if (hasCore) {
			xOut[part * 3] = q;
			xOut[part * 3 + 1] = float4(spin, 0);
			xOut[part * 3 + 2] = float4(length(QLog(q)) * 57.29578, cone * 57.29578, gReach > 1.05 ? 1 : 0, 1);
		} else
			xOut[part * 3 + 2] = 0;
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
	if (depth <= kPinned || xParts[cagePtPart[i] * 3 + 2].w > 0)
		[unroll] for (uint k = 0; k < 4; ++k) o += e.b[k] * xState[e.c[k] * 5].xyz;
	cageWorld[i] = float4(o, kOwned);
	cageState[i * 4] = float4(o, 1);
	cageState[i * 4 + 1] = 0; cageState[i * 4 + 3] = 0;  // no dent of the modes' pass (the main shader's marker): the contact is in the solve
}
