#pragma once

#include <atomic>
#include <future>

// Expression wrinkles: how each facial expression turns a head's surface normals, baked once per head type
// from the head part's expression .tri file into the head's own UV layout.
namespace SkinWrinkles
{
	/// One layer per face weight, in the order of `Skin::FaceWeights`.
	inline constexpr uint32_t LayerCount = 28;
	/// The first layers, the expressions, also record where they compress the skin, for fine creases.
	/// Lip sync does not: speech squeezes too little to crease.
	inline constexpr uint32_t CreaseLayerCount = 12;

	struct Entry
	{
		std::string path;                ///< Expression .tri as a resource path; the cache key.
		std::atomic<bool> done = false;  ///< Set by the bake thread last; nothing below is read before it.
		bool valid = false;
		uint32_t vertexCount = 0;    ///< Vertices in the .tri; a head it applies to has the same count.
		uint32_t missingLayers = 0;  ///< Layers left flat because the .tri lacks their morphs.
		winrt::com_ptr<ID3D11ShaderResourceView> view;
		std::future<void> job;
	};

	/// The wrinkle map for the actor's face head part, baking it in the background on first use.
	/// Null when the actor has no face head part or it names no expression .tri.
	std::shared_ptr<Entry> Request(RE::Actor* a_actor);

	/// Every map requested this session, for the debug readout.
	std::vector<std::shared_ptr<Entry>> Entries();
}
