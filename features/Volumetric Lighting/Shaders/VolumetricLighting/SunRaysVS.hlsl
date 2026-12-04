struct VS_OUTPUT_POST
{
	float4 pos: SV_POSITION;
	float2 txcoord0: TEXCOORD0;
};

VS_OUTPUT_POST main(uint vertexID : SV_VertexID)
{
	VS_OUTPUT_POST output;
	output.txcoord0 = float2((vertexID << 1) & 2, vertexID & 2);
	output.pos = float4(output.txcoord0 * 2.0 - 1.0, 0.0, 1.0);
	output.pos.y = -output.pos.y;
	return output;
}
