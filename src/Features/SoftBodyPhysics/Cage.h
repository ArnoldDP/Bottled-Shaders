#pragma once

// Milestone 2: the soft body's cage. A body's soft parts (breasts, butt, belly) are each filled with a lattice of
// tetrahedra (cubes split six ways), every render vertex of the part is tied to the tetrahedron it sits in
// (barycentric weights), and every cage point gets the skin weights of the nearest mesh vertex so it can be
// skinned like the mesh. Built on a worker thread from the body's morphed rest shape (skin space)
namespace Cage
{
	struct Input
	{
		std::vector<std::uint8_t>  verts;  // the shape's vertex buffer as drawn (morphs applied)
		std::uint32_t              stride{ 0 }, skinAt{ 0 }, count{ 0 };
		std::vector<std::uint16_t> tris;       // 3 per triangle
		std::vector<std::string>   boneNames;  // by palette index
		// the genital shapes, which share the pelvis cage with the body (their own cages would tear apart at the seam)
		struct Extra
		{
			std::string               name;
			std::vector<std::uint8_t> verts;
			std::uint32_t             stride{ 0 }, count{ 0 };
			std::vector<std::uint16_t> tris;  // 3 per triangle: a canal's walls, which the pelvis cage is carved along
			std::uint32_t              skinAt{ 0 };
			std::vector<std::string>   boneNames;  // by palette index: its slit (VaginaB1, Clitoral1) is part of the way in
		};
		std::vector<Extra> extras;
		// the most points a soft (non-canal) part may have: past it its lattice coarsens. The XPBD solver simulates the cage
		// directly at about 2000, which builds in a fraction of the time of the modal solver's finer cage
		std::uint32_t softMaxPoints{ 16000 };
		bool          lean{ false };  // the plain skin solver: only the canal's lattice (the opening's map is measured along its middle line)
	};

	// one per render vertex: the four cage points of its tetrahedron (global indices), the first three barycentric
	// weights (the fourth is 1 minus them) and how much the soft body moves it (how soft its skin is; 0 = not in
	// any cage). Laid out as the shader reads it
	// Embed::idx[1] set to kSpline: the slot rides its part's lattice smoothly (a quadratic B-spline over the 27 lattice points round it, as
	// Blender's lattice does), its bary the vertex's lattice coordinates, idx[0] any point of the part. No creases where tetrahedra meet
	constexpr std::uint32_t kSpline = 0xFFFFFFFFu;

	struct Embed
	{
		std::uint32_t idx[4];
		float         bary[3];
		float         blend;
		// near where two parts meet, the other part's tetrahedron and how much it moves the vertex (blend + blend2 = its softness)
		std::uint32_t idx2[4]{};
		float         bary2[3]{};
		float         blend2{ 0.0f };
	};

	struct Part
	{
		std::string   name;
		std::uint32_t firstPoint, points, firstTet, tets, vertices;
		float         cell;  // lattice spacing
		bool          surround{ false };  // contacts come from inside it too (a canal): no "body side" to keep flesh on
		std::uint32_t basePt{ 0 };        // a point behind its wall that contacts press toward (in no tetrahedron)
		std::uint32_t moving{ 0 };        // its points that aren't riding the bone
		float         area{ 0.0f };       // the skin of its vertices
	};

	// jiggle: how soft the flesh on a bone is (0 none, 1 the softest), by its name
	float Softness(std::string_view a_bone);

	struct Result
	{
		// the flesh solver (tools/softbody-sim/flesh.py), per vertex: how free it is (softness, ramped up from firm flesh and eased into the
		// pinned borders), its shape-matched region (-1: none), its share of that region, and the vertex it is welded to (bits; UV seams)
		std::vector<std::array<float, 4>> flesh;
		// [0] count, [1] regions, [2] where the regions' offsets start; then per vertex (count + 1) the start of its welded neighbours (absolute),
		// the neighbours; then per region (regions + 1) the start of its members, the members
		std::vector<std::uint32_t>        fleshWords;
		// per region (as fleshWords' regions): its base's centre (the skin at its rim), how far it stands out from there (w), then which
		// way it stands out (its normal, w 0). Zero height: no such region. The bone springs scale by it (a flat breast stiff and
		// sliding, a large one slower and rolling about its base)
		std::vector<std::array<float, 4>> regionShape;
		std::vector<Part>                       parts;
		std::vector<std::array<float, 4>>       points;  // rest position (skin space), w = depth 0 (skin) to 1 (deepest: pinned to bone)
		std::vector<std::array<std::uint32_t, 4>> tets;
		std::vector<Embed>                      embed;   // one per render vertex
		std::vector<std::pair<std::uint32_t, std::uint32_t>>    twins;       // the vertices of a UV seam: (first at that point, another)
		std::vector<std::pair<std::string, std::vector<Embed>>> extraEmbed;  // per extra shape, one per its vertex
		std::vector<std::array<std::uint8_t, 4>> pointBones;    // palette indices
		std::vector<std::array<float, 4>>       pointWeights;
		std::vector<std::array<std::uint32_t, 20>> nbrs;  // per point: its lattice neighbours across faces and edges (up to 18), ~0 padded
		std::vector<std::array<std::uint32_t, 4>>  grids;    // per part: where its lattice starts in gridPts, its corners along x, y, z (0: its vertices ride tetrahedra); a canal part: its middle line instead, { first point, points, 1 if a sphincter (the anus), 0 } (in no tetrahedron)
		std::vector<std::uint32_t>                 gridPts;  // each lattice corner's point (~0: none), x fastest
		std::uint32_t                           unplaced{ 0 };  // part vertices that fell in no tetrahedron (should be 0)
		// the vagina's opening, where it is its own shape (3BA, BHUNP): per vertex near the canal, 3 float4 in skin space: the slit's axis
		// (xyz) and the vertex along it (w), the axis across (xyz) and the vertex across (w), then the slit's reach either way along it at
		// the vertex's depth, how much the opening moves it (0: not at all) and its depth. Per shape: the body's under "", a genital shape's
		// under its name. Empty on a body of one shape (SOMBody), whose own canal opens as it always has
		std::vector<std::pair<std::string, std::vector<std::array<float, 4>>>> opening;
		// per extra shape: body vertices on the body's open edge at its seam that no vertex of it welds to, each with its nearest open-edge
		// vertex of the shape (body index, shape index): the body follows those too (the weld picks body vertices from the shape's side and
		// skipped 66 of 3BA's hole, which then zigzagged against their welded neighbours)
		std::vector<std::pair<std::string, std::vector<std::array<std::uint32_t, 2>>>> follow;
		std::uint32_t                           carved{ 0 }, split{ 0 };  // the canal: cells taken out of it (air), points given a copy per wall
		double                                  ms{ 0 };
	};

	Result Build(const Input& a_in);
}
