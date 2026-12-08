// Float offsets into the network weight buffer, for NeDO's LearnedOptimizer(width 96, depth 1).
// Linear weights are [out][in] row-major, as torch stores nn.Linear, except the six dense layers the
// solver's tiles multiply (ENC0, ENC1, PROJ, MLP0, MLP1, DIR0): those are stored transposed, [in][out],
// at the same offsets, so W(n, k) sits at offset + k * out + n. DIR1 and the scale head stay [out][in].
// The MLP's two matrices are also uploaded separately in half precision (Solver.hlsl, WeightsHalf).
// The layout is fixed by the architecture; the weight file is checked against it when it is loaded
// (113574 floats).

#define NC_WIDTH 96
#define NC_HIDDEN 384
#define NC_FEATURES 9
#define NC_WEIGHT_COUNT 113574

#define W_ENC0 0
#define B_ENC0 864
#define W_ENC1 960
#define B_ENC1 10176
#define G_NORM1 10272
#define B_NORM1 10368
#define W_PROJ 10464
#define B_PROJ 19680
#define G_NORM2 19776
#define B_NORM2 19872
#define W_MLP0 19968
#define B_MLP0 56832
#define W_MLP1 57216
#define B_MLP1 94080
#define G_OUTNORM 94176
#define B_OUTNORM 94272
#define W_DIR0 94368
#define B_DIR0 103584
#define W_DIR1 103680
#define B_DIR1 103968
#define W_SCALE0 103971
#define B_SCALE0 113187
#define W_SCALE1 113283
#define B_SCALE1 113571
