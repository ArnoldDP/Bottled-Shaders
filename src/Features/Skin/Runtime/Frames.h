#pragma once

#include <atomic>
#include <future>

// Body maps: two layers per skinned body shape, in the shape's own UV layout.
// Layer 0 is where each texel sits on the unposed mesh. The shader projects detail normals from that position
// instead of from UVs, so the pattern runs unbroken across cuts in the texture layout and keeps one size over
// shapes with different texel density.
// Layer 1 is the change to the model-space normal that makes the normal map fit this mesh. A body normal map
// is sculpted on one shape; a preset or morphs give the mesh another, and the map then lights the old one.
// The change is the difference between the two at large scale only, so sculpted detail stays as authored.
namespace SkinFrames
{
	/// Mesh units that one unit of UV covers on a typical body. Projected detail uses it for every shape, so a
	/// detail tiling tuned on the body keeps its size there and hands and feet match it.
	inline constexpr float UnitsPerUV = 110.0f;

	struct Entry
	{
		uint64_t key = 0;                ///< Hash of the shape's positions, UVs, triangles and normal map; the cache key.
		std::atomic<bool> done = false;  ///< Set by the bake thread last; nothing below is read before it.
		bool valid = false;              ///< False when the UV layout overlaps itself, so one texel has no single position.
		uint32_t vertexCount = 0;
		uint32_t triangleCount = 0;
		bool corrected = false;          ///< Layer 1 holds a shape change; false when the normal map could not be read.
		float meanChange = 0;            ///< Average length of that change: near 0 when the mesh has the map's own shape.
		winrt::com_ptr<ID3D11ShaderResourceView> view;
		std::future<void> job;
	};

	/// The body map for a skinned shape and its normal map, baking it in the background on first use. Shapes with
	/// the same geometry and normal map share one. Null when the shape's vertex data cannot be read. Render thread only.
	std::shared_ptr<Entry> Request(RE::BSGeometry* a_geometry, RE::NiSourceTexture* a_normal);

	/// A cheap value that changes when the shape's vertices or its normal map change, to know when to ask again.
	/// Never 0.
	uint64_t Fingerprint(RE::BSGeometry* a_geometry, RE::NiSourceTexture* a_normal);

	/// Every map still in use, for the debug readout.
	std::vector<std::shared_ptr<Entry>> Entries();
}
