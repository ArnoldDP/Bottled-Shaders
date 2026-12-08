// One NeDO cloth step (Zhou et al., NeDO: Neural Descent Optimizer, Apache 2.0) on a cloth proxy.
//
// Each step minimises the implicit-Euler incremental potential
//   E(x) = sum m|x - x_inertial|^2 / 2dt^2 + gravity + stretching + bending + body contact/friction + attachments
// with a learned optimizer instead of Newton or XPBD: each iteration takes the gradient of E, builds 9 features
// per vertex from it and the last iteration, and a small graph network (width 96, one mean-aggregation block)
// returns the move. The step is CSPredict, a fixed number of iterations of
//   CSElementGrad -> CSVertexGrad -> CSFront -> CSBlock -> CSMlp -> CSHead -> CSPool -> CSApply
// and CSFinish.
//
// Units are NeDO's: metres, kilograms, seconds, Y up. The caller converts from game space.
//
// D3D11 compute has no float atomics, so where NeDO scatters per-face and per-hinge gradients with atomic adds,
// this writes them per element (CSElementGrad) and each vertex gathers its own (CSVertexGrad) through adjacency
// lists built with the cloth. The sum order differs from NeDO's, so results agree to rounding, and the same inputs
// always give the same result.
//
// The network runs in four kernels: CSFront (features and encoder), CSBlock (neighbour mean, projection, LayerNorm),
// CSMlp (the MLP, a quarter of its hidden layer per group) and CSHead (output norm, direction head). Each group takes
// 32 vertices and keeps a layer's activations in shared memory and registers between layers. The split points are
// the neighbour mean, which needs every vertex's encoder output, and the MLP, which is most of the work and runs
// on four times as many groups as the rest. A cloth has only a few thousand vertices, so the GPU needs every group
// it can get, but each extra pass also costs a gap between dispatches.
//
// Self-collision (cloth-cloth contact) and NeDO's collision-safe step limiting (DAT) are not here: the proxies
// tried so far stay clean without them, and they are the expensive part.

#include "NeuralCloth/Weights.hlsli"

cbuffer Params : register(b0)
{
	uint VertexCount;
	uint FaceCount;
	uint HingeCount;
	uint PartialCount;  // CSVertexGrad groups

	float Dt;
	float VelocityScale;  // dt * exp(-damping_rate * dt)
	float Gravity;
	float GravityStep;  // gravity * dt^2: the most the adaptive start may drop a vertex

	float StretchMu;     // tri_ke
	float StretchBulk;   // tri_ka + tri_ke
	float StretchSlope;  // linear extension below det = 1e-20 (C^1)
	float BodyRadius;

	float BodyStiffness;
	float Friction;
	float FrictionEpsilon;  // friction_eps * dt: slip below which friction ramps in
	float AttachStiffness;
};

StructuredBuffer<float> Weights : register(t0);
StructuredBuffer<uint3> Faces : register(t1);
StructuredBuffer<float4> DmInverse : register(t2);  // (D00, D10, D01, D11) of the rest-shape inverse
StructuredBuffer<float> FaceArea : register(t3);
StructuredBuffer<uint4> Hinges : register(t4);  // two wing vertices, then the shared edge
StructuredBuffer<float> HingeWeight : register(t5);
StructuredBuffer<float> Mass : register(t6);
StructuredBuffer<uint> Pinned : register(t7);
StructuredBuffer<uint> GraphRow : register(t8);  // network neighbours: mesh edges both ways plus the vertex itself
StructuredBuffer<uint> GraphNeighbor : register(t9);
StructuredBuffer<uint> VertexFaceRow : register(t10);
StructuredBuffer<uint> VertexFaceList : register(t11);  // face * 3 + corner
StructuredBuffer<uint> VertexHingeRow : register(t12);
StructuredBuffer<uint> VertexHingeList : register(t13);  // hinge * 4 + slot
StructuredBuffer<int> VertexAttachment : register(t14);  // attachment row, or -1
StructuredBuffer<float3> AttachTarget : register(t15);
StructuredBuffer<float3> ContactPoint : register(t16);  // closest body point at the step's start
StructuredBuffer<float3> ContactMotion : register(t17);  // the body's motion there over the step
StructuredBuffer<float3> ContactNormal : register(t18);
StructuredBuffer<float3> Position : register(t19);  // at the step's start
StructuredBuffer<float3> Velocity : register(t20);
StructuredBuffer<float3> PreviousVelocity : register(t21);
StructuredBuffer<float3> Candidate : register(t22);
StructuredBuffer<float3> Inertial : register(t23);
StructuredBuffer<float3> FaceGrad : register(t24);
StructuredBuffer<float3> HingeGrad : register(t25);
StructuredBuffer<float3> RawGradient : register(t26);
StructuredBuffer<float4> Partials : register(t27);
StructuredBuffer<float> Hidden0 : register(t28);  // encoder output, the block's residual
StructuredBuffer<float> Norm1 : register(t29);    // its LayerNorm, which the neighbour mean reads
StructuredBuffer<float> PoolPartials : register(t30);
StructuredBuffer<float3> Direction : register(t31);
StructuredBuffer<float3> LastGradient : register(t32);
StructuredBuffer<float3> LastUpdate : register(t33);
StructuredBuffer<float4> LogScale : register(t34);
StructuredBuffer<float> AfterProj : register(t35);   // projection residual, the MLP's residual
StructuredBuffer<float> Norm2 : register(t36);       // its LayerNorm, the MLP's input
StructuredBuffer<float> MlpPartial : register(t37);  // the four quarter-MLP outputs
// The MLP's two matrices in half precision, two per uint: W(n, 2p) in the low half and W(n, 2p + 1) in the high half
// of element hOff + p * ldOut + n (transposed like Weights, then paired along k).
StructuredBuffer<uint> WeightsHalf : register(t38);
#define H_MLP0 0
#define H_MLP1 (NC_WIDTH / 2 * NC_HIDDEN)

#define GROUP 64
#define TINY 1.17549435e-38

// ---------------------------------------------------------------------------------------------------------------
// Debug capture: with NC_DEBUG every intermediate the reference records and no buffer keeps is written to u7, at
// offsets the test harness mirrors (one iteration's worth; the harness reads it back after each iteration).
#ifdef NC_DEBUG
RWStructuredBuffer<float> Debug : register(u7);
#	define DBG_GRAD 0
#	define DBG_UPDATE (DBG_GRAD + 3 * VertexCount)
#	define DBG_FEATURES (DBG_UPDATE + 3 * VertexCount)
#	define DBG_ENC_HIDDEN (DBG_FEATURES + 9 * VertexCount)
#	define DBG_MEAN (DBG_ENC_HIDDEN + 96 * VertexCount)
#	define DBG_AFTER_PROJ (DBG_MEAN + 96 * VertexCount)
#	define DBG_NORM2 (DBG_AFTER_PROJ + 96 * VertexCount)
#	define DBG_MID (DBG_NORM2 + 96 * VertexCount)
#	define DBG_OUT (DBG_MID + 384 * VertexCount)
#	define DBG_NORMALIZED (DBG_OUT + 96 * VertexCount)
#	define DBG_DIR_HIDDEN (DBG_NORMALIZED + 96 * VertexCount)
#	define DBG_POOLED (DBG_DIR_HIDDEN + 96 * VertexCount)
#	define DBG_SCALE_HIDDEN (DBG_POOLED + 96)
#	define DBG_CONTROLLER (DBG_SCALE_HIDDEN + 96)
#	define DBG_WRITE(base, i, v) Debug[(base) + (i)] = (v)
#else
#	define DBG_WRITE(base, i, v)
#endif

// ---------------------------------------------------------------------------------------------------------------
// Activations. HLSL has no erf, and fxc's tanh overflows to NaN for large arguments, so both are spelled out.

float SafeTanh(float x)
{
	return tanh(clamp(x, -15.0, 15.0));
}

float Silu(float x)
{
	return x / (1.0 + exp(-x));
}

// erf via the Numerical Recipes erfc fit (fractional error below 1.2e-7).
float Erf(float x)
{
	float z = abs(x);
	float t = 1.0 / (1.0 + 0.5 * z);
	float r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
	          t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
	          t * (-0.82215223 + t * 0.17087277)))))))));
	return x >= 0.0 ? 1.0 - r : r - 1.0;
}

float Gelu(float x)
{
	return 0.5 * x * (1.0 + Erf(x * 0.70710678118654752));
}

float SoftClip(float x)
{
	return 10.0 * SafeTanh(x * 0.1);
}

// ---------------------------------------------------------------------------------------------------------------
// Prediction: inertial position x + dt v (damped), and the first candidate. NeDO's "adaptive" start drops each
// vertex by however much it slowed vertically last step, up to one step of free fall.

RWStructuredBuffer<float3> OutInertial : register(u0);
RWStructuredBuffer<float3> OutCandidate : register(u1);

[numthreads(GROUP, 1, 1)] void CSPredict(uint3 id : SV_DispatchThreadID)
{
	uint i = id.x;
	if (i >= VertexCount)
		return;
	float3 v = Velocity[i];
	float3 inertial = Position[i] + VelocityScale * v;
	OutInertial[i] = inertial;
	float drop = clamp((PreviousVelocity[i].y - v.y) * Dt, 0.0, GravityStep);
	OutCandidate[i] = inertial - float3(0.0, drop, 0.0);
}

// ---------------------------------------------------------------------------------------------------------------
// Element gradients, one thread per face and per hinge.
//
// Stretching: NeDO's membrane energy per triangle, mu/2 (|F|^2 - 2J) + bulk/2 (J - 1)^2 with F the 3x2 deformation
// gradient and J its area ratio. Bending: weight/2 * theta^2 on the dihedral angle across each interior edge.

RWStructuredBuffer<float3> OutFaceGrad : register(u0);
RWStructuredBuffer<float3> OutHingeGrad : register(u1);

void FaceGradient(uint f)
{
	uint3 t = Faces[f];
	float4 dm = DmInverse[f];  // D00, D10, D01, D11
	float3 xi = Candidate[t.x];
	float3 a = Candidate[t.y] - xi;
	float3 b = Candidate[t.z] - xi;
	float3 f0 = a * dm.x + b * dm.y;
	float3 f1 = a * dm.z + b * dm.w;
	float3 c = cross(f0, f1);
	float det = dot(c, c);
	float ratio = sqrt(max(det, 1e-20));
	float derivative = det < 1e-20 ? StretchSlope : (StretchBulk * (ratio - 1.0) - StretchMu) / (2.0 * ratio);
	float area = FaceArea[f];
	float3 p0 = area * (StretchMu * f0 + 2.0 * derivative * cross(f1, c));
	float3 p1 = area * (StretchMu * f1 + 2.0 * derivative * cross(c, f0));
	float3 g1 = p0 * dm.x + p1 * dm.z;
	float3 g2 = p0 * dm.y + p1 * dm.w;
	OutFaceGrad[f * 3 + 0] = -g1 - g2;
	OutFaceGrad[f * 3 + 1] = g1;
	OutFaceGrad[f * 3 + 2] = g2;
}

float3 NormalDerivative(float3 n, float len, float3 g)
{
	return (g - n * dot(n, g)) / len;
}

void HingeGradient(uint h)
{
	uint4 q = Hinges[h];
	float3 x0 = Candidate[q.x], x1 = Candidate[q.y], x2 = Candidate[q.z], x3 = Candidate[q.w];
	float3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
	float3 first = cross(a, b), second = cross(c, d), edge = x3 - x2;
	float al = length(first), bl = length(second), el = length(edge);
	float3 gi = 0, gj = 0, gk = 0, gl = 0;
	if (al >= 1e-6 && bl >= 1e-6 && el >= 1e-6) {
		float3 n1 = first / al, n2 = second / bl, tangent = edge / el;
		float3 nc = cross(n1, n2);
		float cosine = dot(n1, n2), sine = dot(tangent, nc);
		float angle = atan2(sine, cosine);
		float scale = HingeWeight[h] * angle / (cosine * cosine + sine * sine);
		float dc = -sine * scale, ds = cosine * scale;
		float3 g1 = NormalDerivative(n1, al, dc * n2 + ds * cross(n2, tangent));
		float3 g2 = NormalDerivative(n2, bl, dc * n1 + ds * cross(tangent, n1));
		float3 ge = NormalDerivative(tangent, el, ds * nc);
		float3 ga = cross(b, g1), gb = cross(g1, a), gc = cross(d, g2), gd = cross(g2, c);
		gi = -ga - gb;
		gj = -gc - gd;
		gk = ga + gd - ge;
		gl = gb + gc + ge;
	}
	OutHingeGrad[h * 4 + 0] = gi;
	OutHingeGrad[h * 4 + 1] = gj;
	OutHingeGrad[h * 4 + 2] = gk;
	OutHingeGrad[h * 4 + 3] = gl;
}

[numthreads(GROUP, 1, 1)] void CSElementGrad(uint3 id : SV_DispatchThreadID)
{
	if (id.x < FaceCount)
		FaceGradient(id.x);
	if (id.x < HingeCount)
		HingeGradient(id.x);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-vertex gradient: inertia, gravity, body contact and friction, attachments, plus the vertex's share of its
// faces and hinges. Writes the network's input, the gradient with pinned vertices zeroed, and per group the
// pieces of its RMS over free vertices: (peak, sum of (component/peak)^2, free count). Taking the sum relative to
// the peak keeps it from overflowing; CSFront combines the groups.

RWStructuredBuffer<float3> OutRawGradient : register(u0);
RWStructuredBuffer<float4> OutPartials : register(u1);
groupshared float gsPeak[GROUP];
groupshared float gsSum[GROUP];
groupshared float gsFree[GROUP];

float3 FrictionGradient(float3 relative, float3 n, float load)
{
	float3 tangent = relative - dot(relative, n) * n;
	float d = length(tangent);
	if (d <= 0.0)
		return 0;
	float ratio = min(d / FrictionEpsilon, 1.0);
	float derivative = d < FrictionEpsilon ? load * ratio * (2.0 - ratio) : load;
	float3 g = derivative * (tangent / d);
	return g - dot(g, n) * n;
}

float3 VertexGradient(uint i)
{
	float3 x = Candidate[i];
	float m = Mass[i];
	float3 g = m * (x - Inertial[i]) / (Dt * Dt);
	g.y += Gravity * m;

	float3 n = ContactNormal[i];
	float penetration = max(BodyRadius - dot(x - ContactPoint[i], n), 0.0);
	float load = BodyStiffness * (penetration / BodyRadius) * penetration;
	if (load > 0.0) {
		g -= load * n;
		g += FrictionGradient(x - Position[i] - ContactMotion[i], n, Friction * load);
	}

	for (uint e = VertexFaceRow[i]; e < VertexFaceRow[i + 1]; ++e)
		g += FaceGrad[VertexFaceList[e]];
	for (uint e2 = VertexHingeRow[i]; e2 < VertexHingeRow[i + 1]; ++e2)
		g += HingeGrad[VertexHingeList[e2]];

	int att = VertexAttachment[i];
	if (att >= 0)
		g += AttachStiffness * (x - AttachTarget[att]);
	return g;
}

[numthreads(GROUP, 1, 1)] void CSVertexGrad(uint3 id : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
	uint i = id.x;
	bool valid = i < VertexCount;
	float3 r = 0;
	if (valid) {
		float3 g = VertexGradient(i);
		DBG_WRITE(DBG_GRAD, i * 3 + 0, g.x);
		DBG_WRITE(DBG_GRAD, i * 3 + 1, g.y);
		DBG_WRITE(DBG_GRAD, i * 3 + 2, g.z);
		r = Pinned[i] ? 0 : g;
		OutRawGradient[i] = r;
	}

	gsPeak[gt.x] = max(abs(r.x), max(abs(r.y), abs(r.z)));
	gsFree[gt.x] = (valid && !Pinned[i]) ? 1.0 : 0.0;
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint s = GROUP / 2; s > 0; s >>= 1)
	{
		if (gt.x < s)
			gsPeak[gt.x] = max(gsPeak[gt.x], gsPeak[gt.x + s]);
		GroupMemoryBarrierWithGroupSync();
	}
	float peak = gsPeak[0];
	float3 scaled = r / (peak > 0.0 ? peak : 1.0);
	gsSum[gt.x] = dot(scaled, scaled);
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint s2 = GROUP / 2; s2 > 0; s2 >>= 1)
	{
		if (gt.x < s2) {
			gsSum[gt.x] += gsSum[gt.x + s2];
			gsFree[gt.x] += gsFree[gt.x + s2];
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (gt.x == 0)
		OutPartials[gid.x] = float4(peak, gsSum[0], gsFree[0], 0.0);
}

// ---------------------------------------------------------------------------------------------------------------
// Network tiles. A group of 256 threads holds 32 vertices. Activations live in two 32 x 96 shared-memory slots
// (A and B, row stride 97 so column reads fall in different banks); each dense layer streams its weights through
// a 96 x 16 shared tile, and thread t accumulates the outputs at rows (t / 16) and (t / 16) + 16, columns
// (t % 16) + 16c for c < 6. Every pass over a layer therefore keeps each thread on the same 12 values, so a
// residual can stay in registers between layers.

// NC_TM rows per group (16 or 32) and NC_TK weight columns per shared tile; NC_R rows per thread.
#ifndef NC_TM
#	define NC_TM 32
#endif
#ifndef NC_TK
#	define NC_TK 16
#endif
#define TM NC_TM
#define NC_R (TM / 16)
#define LDA 97
#define TK NC_TK
#define TILE_THREADS 256
#define SLOT_A 0
#define SLOT_B (TM * LDA)

groupshared float gsAct[2 * TM * LDA];
groupshared float gsRowMean[TM];
groupshared float gsRowInv[TM];

// Thread t owns rows (t / 16) + 16r and columns (t % 16) + 16c of every layer's output, held as acc[r][c].
uint TileRow(uint t, uint r)
{
	return t / 16 + 16 * r;
}

uint TileCol(uint t, uint c)
{
	return t % 16 + 16 * c;
}

void TileFma(uint aBase, uint k, uint wBase, inout float acc[NC_R][6])
{
	float a[NC_R];
	[unroll] for (uint r = 0; r < NC_R; ++r) a[r] = gsAct[aBase + 16 * r * LDA + k];
	[unroll] for (uint c = 0; c < 6; ++c)
	{
		float b = Weights[wBase + 16 * c];
		[unroll] for (uint r2 = 0; r2 < NC_R; ++r2) acc[r2][c] += a[r2] * b;
	}
}

// acc += slot[row][k] * W(nOff + col, kOff + k), for k < K. The dense matrices the tiles use are stored transposed
// (Weights.hlsli): W(n, k) sits at wOff + k * ldOut + n, so for each k a warp reads 16 consecutive floats per column
// block. Every group reads the same weights, so they stay in cache and need no shared-memory tile or barriers.
void TileGemm(uint slot, uint K, uint wOff, uint ldOut, uint nOff, uint kOff, uint t, inout float acc[NC_R][6])
{
	uint aBase = slot + TileRow(t, 0) * LDA;
	uint wBase = wOff + kOff * ldOut + nOff + TileCol(t, 0);
	// Blocks of 8 fully unrolled so the loads issue together, then the remainder. fxc's partial [unroll(n)]
	// miscompiles this loop, so the unrolling is written out.
	uint k8 = K & ~7u;
	[loop] for (uint k0 = 0; k0 < k8; k0 += 8)
	{
		[unroll] for (uint kk = 0; kk < 8; ++kk) TileFma(aBase, k0 + kk, wBase + (k0 + kk) * ldOut, acc);
	}
	[loop] for (uint k = k8; k < K; ++k) TileFma(aBase, k, wBase + k * ldOut, acc);
}

void TileFmaHalf(uint aBase, uint k, uint wBase, inout float acc[NC_R][6])
{
	float a0[NC_R], a1[NC_R];
	[unroll] for (uint r = 0; r < NC_R; ++r)
	{
		a0[r] = gsAct[aBase + 16 * r * LDA + k];
		a1[r] = gsAct[aBase + 16 * r * LDA + k + 1];
	}
	[unroll] for (uint c = 0; c < 6; ++c)
	{
		uint w = WeightsHalf[wBase + 16 * c];
		float b0 = f16tof32(w), b1 = f16tof32(w >> 16);
		[unroll] for (uint r2 = 0; r2 < NC_R; ++r2) acc[r2][c] += a0[r2] * b0 + a1[r2] * b1;
	}
}

// TileGemm on the half-precision MLP weights. K and kOff must be even (they are multiples of 96 here); the weights
// are rounded to half precision, the arithmetic stays in single.
void TileGemmHalf(uint slot, uint K, uint hOff, uint ldOut, uint nOff, uint kOff, uint t, inout float acc[NC_R][6])
{
	uint aBase = slot + TileRow(t, 0) * LDA;
	uint wBase = hOff + kOff / 2 * ldOut + nOff + TileCol(t, 0);
	[loop] for (uint k0 = 0; k0 < K; k0 += 16)
	{
		[unroll] for (uint kk = 0; kk < 16; kk += 2) TileFmaHalf(aBase, k0 + kk, wBase + (k0 + kk) / 2 * ldOut, acc);
	}
}

void ZeroAcc(out float acc[NC_R][6])
{
	[unroll] for (uint r = 0; r < NC_R; ++r)[unroll] for (uint c = 0; c < 6; ++c) acc[r][c] = 0.0;
}

// Mean and inverse deviation of each row of a slot (LayerNorm statistics, eps 1e-5).
void RowStats(uint slot, uint t)
{
	GroupMemoryBarrierWithGroupSync();
	if (t < TM) {
		float mean = 0.0;
		for (uint c = 0; c < NC_WIDTH; ++c) mean += gsAct[slot + t * LDA + c];
		mean *= 1.0 / NC_WIDTH;
		float var = 0.0;
		for (uint c2 = 0; c2 < NC_WIDTH; ++c2) {
			float d = gsAct[slot + t * LDA + c2] - mean;
			var += d * d;
		}
		gsRowMean[t] = mean;
		gsRowInv[t] = rsqrt(var * (1.0 / NC_WIDTH) + 1e-5);
	}
	GroupMemoryBarrierWithGroupSync();
}

float LayerNormValue(float y, uint row, uint col, uint gammaOff, uint betaOff)
{
	return (y - gsRowMean[row]) * gsRowInv[row] * Weights[gammaOff + col] + Weights[betaOff + col];
}

// ---------------------------------------------------------------------------------------------------------------
// CSFront: features, then the input encoder (9 -> 96 SiLU -> 96) and the block's first LayerNorm.
//
// Features are the gradient and last iteration's gradient over the gradient RMS, and the last move over the
// per-axis step size, each squashed by 10 tanh(x/10). Pinned vertices see zero history.

RWStructuredBuffer<float> OutHidden0 : register(u0);
RWStructuredBuffer<float> OutNorm1 : register(u1);
groupshared float gsRms;

float GradientRms()
{
	float peak = 0.0;
	for (uint p = 0; p < PartialCount; ++p)
		peak = max(peak, Partials[p].x);
	float sum = 0.0, free = 0.0;
	for (uint q = 0; q < PartialCount; ++q) {
		float4 part = Partials[q];
		float rel = peak > 0.0 ? part.x / peak : 0.0;
		sum += part.y * rel * rel;
		free += part.z;
	}
	float meanSquare = sum / max(free * 3.0, 1.0);
	return max(peak * sqrt(max(meanSquare, TINY)), TINY);
}

[numthreads(TILE_THREADS, 1, 1)] void CSFront(uint3 g : SV_GroupID, uint3 gt : SV_GroupThreadID)
{
	uint t = gt.x, row0 = g.x * TM;
	if (t == 0)
		gsRms = GradientRms();
	GroupMemoryBarrierWithGroupSync();

	if (t < TM) {
		uint i = row0 + t;
		float feat[NC_FEATURES];
		[unroll] for (uint f = 0; f < NC_FEATURES; ++f) feat[f] = 0.0;
		if (i < VertexCount) {
			float rms = gsRms;
			float3 scale = max(exp(LogScale[0].xyz), TINY);
			bool pinned = Pinned[i] != 0;
			float3 gr = RawGradient[i] / rms;
			float3 lastG = pinned ? 0 : LastGradient[i] / rms;
			float3 lastU = pinned ? 0 : LastUpdate[i] / scale;
			feat[0] = SoftClip(gr.x), feat[1] = SoftClip(gr.y), feat[2] = SoftClip(gr.z);
			feat[3] = SoftClip(lastG.x), feat[4] = SoftClip(lastG.y), feat[5] = SoftClip(lastG.z);
			feat[6] = SoftClip(lastU.x), feat[7] = SoftClip(lastU.y), feat[8] = SoftClip(lastU.z);
			[unroll] for (uint f2 = 0; f2 < NC_FEATURES; ++f2) DBG_WRITE(DBG_FEATURES, i * 9 + f2, feat[f2]);
		}
		// Columns past the features meet zero weights, but must not hold stale NaNs.
		for (uint f3 = 0; f3 < TK; ++f3) gsAct[SLOT_A + t * LDA + f3] = f3 < NC_FEATURES ? feat[min(f3, NC_FEATURES - 1)] : 0.0;
	}
	GroupMemoryBarrierWithGroupSync();

	float acc[NC_R][6];
	ZeroAcc(acc);
	TileGemm(SLOT_A, NC_FEATURES, W_ENC0, NC_WIDTH, 0, 0, t, acc);
	[unroll] for (uint r = 0; r < NC_R; ++r)[unroll] for (uint c = 0; c < 6; ++c)
	{
		uint row = TileRow(t, r), col = TileCol(t, c);
		float y = Silu(acc[r][c] + Weights[B_ENC0 + col]);
		gsAct[SLOT_B + row * LDA + col] = y;
		if (row0 + row < VertexCount)
			DBG_WRITE(DBG_ENC_HIDDEN, (row0 + row) * 96 + col, y);
	}
	GroupMemoryBarrierWithGroupSync();

	ZeroAcc(acc);
	TileGemm(SLOT_B, NC_WIDTH, W_ENC1, NC_WIDTH, 0, 0, t, acc);
	float h[NC_R][6];
	[unroll] for (uint r2 = 0; r2 < NC_R; ++r2)[unroll] for (uint c2 = 0; c2 < 6; ++c2)
	{
		uint row = TileRow(t, r2), col = TileCol(t, c2);
		h[r2][c2] = acc[r2][c2] + Weights[B_ENC1 + col];
		gsAct[SLOT_A + row * LDA + col] = h[r2][c2];
	}
	RowStats(SLOT_A, t);
	[unroll] for (uint r3 = 0; r3 < NC_R; ++r3)[unroll] for (uint c3 = 0; c3 < 6; ++c3)
	{
		uint row = TileRow(t, r3), col = TileCol(t, c3), i = row0 + row;
		if (i < VertexCount) {
			OutHidden0[i * NC_WIDTH + col] = h[r3][c3];
			OutNorm1[i * NC_WIDTH + col] = LayerNormValue(h[r3][c3], row, col, G_NORM1, B_NORM1);
		}
	}
}

// ---------------------------------------------------------------------------------------------------------------
// The rest of the network runs in three kernels so the MLP, which is four fifths of the work, can spread over four
// times as many groups:
//   CSBlock  neighbour mean of Norm1 (self included), projection plus the encoder output, and its LayerNorm.
//   CSMlp    one 96-wide quarter of the 96 -> 384 GELU -> 96 MLP per group (group y picks the quarter); the four
//            partial outputs are summed by CSHead.
//   CSHead   the MLP residual, output LayerNorm, the direction head (96 -> 96 SiLU -> 3, tanh), and the group's sum
//            of the normalised features for the step size.

RWStructuredBuffer<float> OutAfterProj : register(u0);
RWStructuredBuffer<float> OutNorm2 : register(u1);

[numthreads(TILE_THREADS, 1, 1)] void CSBlock(uint3 g : SV_GroupID, uint3 gt : SV_GroupThreadID)
{
	uint t = gt.x, row0 = g.x * TM;

	for (uint idx = t; idx < TM * NC_WIDTH; idx += TILE_THREADS) {
		uint row = idx / NC_WIDTH, col = idx % NC_WIDTH, i = row0 + row;
		float mean = 0.0;
		if (i < VertexCount) {
			uint begin = GraphRow[i], end = GraphRow[i + 1];
			for (uint e = begin; e < end; ++e)
				mean += Norm1[GraphNeighbor[e] * NC_WIDTH + col];
			mean /= max(float(end - begin), 1.0);
			DBG_WRITE(DBG_MEAN, i * 96 + col, mean);
		}
		gsAct[SLOT_A + row * LDA + col] = mean;
	}
	GroupMemoryBarrierWithGroupSync();

	float acc[NC_R][6];
	ZeroAcc(acc);
	TileGemm(SLOT_A, NC_WIDTH, W_PROJ, NC_WIDTH, 0, 0, t, acc);
	[unroll] for (uint r = 0; r < NC_R; ++r)[unroll] for (uint c = 0; c < 6; ++c)
	{
		uint row = TileRow(t, r), col = TileCol(t, c), i = row0 + row;
		float res = i < VertexCount ? Hidden0[i * NC_WIDTH + col] : 0.0;
		acc[r][c] += Weights[B_PROJ + col] + res;
		gsAct[SLOT_B + row * LDA + col] = acc[r][c];
	}
	RowStats(SLOT_B, t);
	[unroll] for (uint r2 = 0; r2 < NC_R; ++r2)[unroll] for (uint c2 = 0; c2 < 6; ++c2)
	{
		uint row = TileRow(t, r2), col = TileCol(t, c2), i = row0 + row;
		if (i < VertexCount) {
			float n2 = LayerNormValue(acc[r2][c2], row, col, G_NORM2, B_NORM2);
			OutAfterProj[i * NC_WIDTH + col] = acc[r2][c2];
			OutNorm2[i * NC_WIDTH + col] = n2;
			DBG_WRITE(DBG_AFTER_PROJ, i * 96 + col, acc[r2][c2]);
			DBG_WRITE(DBG_NORM2, i * 96 + col, n2);
		}
	}
}

RWStructuredBuffer<float> OutMlpPartial : register(u0);  // [quarter][vertex][96]

[numthreads(TILE_THREADS, 1, 1)] void CSMlp(uint3 g : SV_GroupID, uint3 gt : SV_GroupThreadID)
{
	uint t = gt.x, row0 = g.x * TM, j0 = g.y * NC_WIDTH;

	for (uint idx = t; idx < TM * NC_WIDTH; idx += TILE_THREADS) {
		uint row = idx / NC_WIDTH, col = idx % NC_WIDTH, i = row0 + row;
		gsAct[SLOT_A + row * LDA + col] = i < VertexCount ? Norm2[i * NC_WIDTH + col] : 0.0;
	}
	GroupMemoryBarrierWithGroupSync();

	float acc[NC_R][6];
	ZeroAcc(acc);
	TileGemmHalf(SLOT_A, NC_WIDTH, H_MLP0, NC_HIDDEN, j0, 0, t, acc);
	[unroll] for (uint r = 0; r < NC_R; ++r)[unroll] for (uint c = 0; c < 6; ++c)
	{
		uint row = TileRow(t, r), col = TileCol(t, c);
		float mid = Gelu(acc[r][c] + Weights[B_MLP0 + j0 + col]);
		gsAct[SLOT_B + row * LDA + col] = mid;
		if (row0 + row < VertexCount)
			DBG_WRITE(DBG_MID, (row0 + row) * 384 + j0 + col, mid);
	}
	GroupMemoryBarrierWithGroupSync();

	ZeroAcc(acc);
	TileGemmHalf(SLOT_B, NC_WIDTH, H_MLP1, NC_WIDTH, 0, j0, t, acc);
	[unroll] for (uint r2 = 0; r2 < NC_R; ++r2)[unroll] for (uint c2 = 0; c2 < 6; ++c2)
	{
		uint row = TileRow(t, r2), col = TileCol(t, c2), i = row0 + row;
		if (i < VertexCount)
			OutMlpPartial[(g.y * VertexCount + i) * NC_WIDTH + col] = acc[r2][c2];
	}
}

RWStructuredBuffer<float3> OutDirection : register(u0);
RWStructuredBuffer<float> OutPoolPartials : register(u1);

[numthreads(TILE_THREADS, 1, 1)] void CSHead(uint3 g : SV_GroupID, uint3 gt : SV_GroupThreadID)
{
	uint t = gt.x, row0 = g.x * TM;

	float h[NC_R][6];
	[unroll] for (uint r = 0; r < NC_R; ++r)[unroll] for (uint c = 0; c < 6; ++c)
	{
		uint row = TileRow(t, r), col = TileCol(t, c), i = row0 + row;
		h[r][c] = 0.0;
		if (i < VertexCount) {
			float mlp = 0.0;
			[unroll] for (uint q = 0; q < NC_HIDDEN / NC_WIDTH; ++q)
				mlp += MlpPartial[(q * VertexCount + i) * NC_WIDTH + col];
			h[r][c] = AfterProj[i * NC_WIDTH + col] + mlp + Weights[B_MLP1 + col];
			DBG_WRITE(DBG_OUT, i * 96 + col, h[r][c]);
		}
		gsAct[SLOT_B + row * LDA + col] = h[r][c];
	}
	RowStats(SLOT_B, t);
	[unroll] for (uint r5 = 0; r5 < NC_R; ++r5)[unroll] for (uint c5 = 0; c5 < 6; ++c5)
	{
		uint row = TileRow(t, r5), col = TileCol(t, c5);
		float nrm = LayerNormValue(h[r5][c5], row, col, G_OUTNORM, B_OUTNORM);
		gsAct[SLOT_A + row * LDA + col] = row0 + row < VertexCount ? nrm : 0.0;
		if (row0 + row < VertexCount)
			DBG_WRITE(DBG_NORMALIZED, (row0 + row) * 96 + col, nrm);
	}
	GroupMemoryBarrierWithGroupSync();

	if (t < NC_WIDTH) {
		float sum = 0.0;
		for (uint row = 0; row < TM; ++row) sum += gsAct[SLOT_A + row * LDA + t];
		OutPoolPartials[g.x * NC_WIDTH + t] = sum;
	}

	float acc[NC_R][6];
	ZeroAcc(acc);
	TileGemm(SLOT_A, NC_WIDTH, W_DIR0, NC_WIDTH, 0, 0, t, acc);
	[unroll] for (uint r6 = 0; r6 < NC_R; ++r6)[unroll] for (uint c6 = 0; c6 < 6; ++c6)
	{
		uint row = TileRow(t, r6), col = TileCol(t, c6);
		float s = Silu(acc[r6][c6] + Weights[B_DIR0 + col]);
		gsAct[SLOT_B + row * LDA + col] = s;
		if (row0 + row < VertexCount)
			DBG_WRITE(DBG_DIR_HIDDEN, (row0 + row) * 96 + col, s);
	}
	GroupMemoryBarrierWithGroupSync();

	if (t < TM && row0 + t < VertexCount) {
		float3 d = float3(Weights[B_DIR1 + 0], Weights[B_DIR1 + 1], Weights[B_DIR1 + 2]);
		for (uint k = 0; k < NC_WIDTH; ++k) {
			float s = gsAct[SLOT_B + t * LDA + k];
			d += s * float3(Weights[W_DIR1 + k], Weights[W_DIR1 + NC_WIDTH + k], Weights[W_DIR1 + 2 * NC_WIDTH + k]);
		}
		OutDirection[row0 + t] = float3(SafeTanh(d.x), SafeTanh(d.y), SafeTanh(d.z));
	}
}

// ---------------------------------------------------------------------------------------------------------------
// CSPool, one group: the mean of the normalised features over all vertices (from CSHead's per-group sums), the
// scale head (96 -> 96 SiLU -> 3), and the per-axis log step size moved by 2 tanh(s/2) - 1, floored at -20.

RWStructuredBuffer<float4> InOutLogScale : register(u0);
groupshared float gsPool[NC_WIDTH];
groupshared float gsScaleHidden[NC_WIDTH];

[numthreads(NC_WIDTH, 1, 1)] void CSPool(uint3 gt : SV_GroupThreadID)
{
	uint c = gt.x, groups = (VertexCount + TM - 1) / TM;
	float sum = 0.0;
	for (uint p = 0; p < groups; ++p)
		sum += PoolPartials[p * NC_WIDTH + c];
	gsPool[c] = sum / float(VertexCount);
	DBG_WRITE(DBG_POOLED, c, gsPool[c]);
	GroupMemoryBarrierWithGroupSync();

	float acc = Weights[B_SCALE0 + c];
	for (uint k = 0; k < NC_WIDTH; ++k) acc += Weights[W_SCALE0 + c * NC_WIDTH + k] * gsPool[k];
	gsScaleHidden[c] = Silu(acc);
	DBG_WRITE(DBG_SCALE_HIDDEN, c, gsScaleHidden[c]);
	GroupMemoryBarrierWithGroupSync();

	if (c < 3) {
		float s = Weights[B_SCALE1 + c];
		for (uint k2 = 0; k2 < NC_WIDTH; ++k2) s += Weights[W_SCALE1 + c * NC_WIDTH + k2] * gsScaleHidden[k2];
		float controller = 2.0 * SafeTanh(s * 0.5) - 1.0;
		DBG_WRITE(DBG_CONTROLLER, c, controller);
		gsPool[c] = controller;  // the pool is no longer needed: reuse it to hand the three controllers to thread 0
	}
	GroupMemoryBarrierWithGroupSync();
	if (c == 0) {
		float4 ls = InOutLogScale[0];
		ls.xyz = max(ls.xyz + float3(gsPool[0], gsPool[1], gsPool[2]), -20.0);
		InOutLogScale[0] = ls;
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Apply the move exp(log scale) * direction, and keep this iteration's gradient and move for the next one's
// features. Pinned vertices stay where they are (the caller places them before the step).

RWStructuredBuffer<float3> InOutCandidate : register(u0);
RWStructuredBuffer<float3> OutLastGradient : register(u1);
RWStructuredBuffer<float3> OutLastUpdate : register(u2);

[numthreads(GROUP, 1, 1)] void CSApply(uint3 id : SV_DispatchThreadID)
{
	uint i = id.x;
	if (i >= VertexCount)
		return;
	float3 update = exp(LogScale[0].xyz) * Direction[i];
	DBG_WRITE(DBG_UPDATE, i * 3 + 0, update.x);
	DBG_WRITE(DBG_UPDATE, i * 3 + 1, update.y);
	DBG_WRITE(DBG_UPDATE, i * 3 + 2, update.z);
	float3 current = InOutCandidate[i];
	float3 proposal = Pinned[i] ? current : current + update;
	InOutCandidate[i] = proposal;
	OutLastGradient[i] = RawGradient[i];
	OutLastUpdate[i] = proposal - current;
}

// ---------------------------------------------------------------------------------------------------------------
// End of step: velocity from the move, and the old velocity kept for the next step's adaptive start.

RWStructuredBuffer<float3> OutPosition : register(u0);
RWStructuredBuffer<float3> OutVelocity : register(u1);
RWStructuredBuffer<float3> OutPreviousVelocity : register(u2);

[numthreads(GROUP, 1, 1)] void CSFinish(uint3 id : SV_DispatchThreadID)
{
	uint i = id.x;
	if (i >= VertexCount)
		return;
	float3 x = Candidate[i];
	OutPreviousVelocity[i] = Velocity[i];
	OutVelocity[i] = (x - Position[i]) / Dt;
	OutPosition[i] = x;
}
