#pragma once

#include <future>

namespace Cage
{
	struct Result;
}

/// The XPBD soft body (features/SoftBodyPhysics/Shaders/SoftBodyPhysics/XPBD.hlsl). Each soft part of the body's
/// cage gets a coarse simulation lattice of its own (at most kMaxCoarse points), built in the background from the
/// fine cage in a fraction of a second: no modes to solve, so a body never seen before moves as soon as its cage is
/// there. The coarse lattice is solved as stable Neo-Hookean constraints in substeps, the whole frame in one
/// dispatch (one thread group per part, its points in group shared memory), and the fine cage rides it.
namespace SOMBody::Xpbd
{
	constexpr std::uint32_t kMaxParts = 16;
	constexpr std::uint32_t kMaxCoarse = 2048;  ///< points per part: the group shared memory holds them all
	constexpr std::uint32_t kSimPoints = 1900;  ///< the cage's points per soft part when XPBD builds it (simulated directly)

	/// One part's material as the shader takes it, SI units.
	struct PartMaterial
	{
		float mu{ 0.0f }, lambda{ 0.0f };          ///< Lamé parameters of the bulk tissue (Pa)
		float skinMu{ 0.0f }, skinLambda{ 0.0f };  ///< and of the skin membrane, added on the outer cells
		float rho{ 1000.0f };                      ///< density (kg/m^3)
		float damping{ 0.0f };                     ///< velocity damping rate (1/s)
		float gravity{ 0.0f };                     ///< 1: gravity pulls it from the mesh's shape; 0: the mesh is taken as already hanging
		bool  on{ false };                         ///< solved by XPBD
	};

	/// The material a cage part gets: its tissue as the modal solver uses it (Modal::ForPart), the menu's weight and
	/// damping, and its lowest natural frequency (rad/s, 0: unknown) for a damping rate matching the modal one.
	PartMaterial MaterialFor(const std::string& a_part, float a_weight, float a_damping, float a_omega0);

	/// The coarse lattices of one cage, as the GPU takes them (Xpbd.cpp).
	struct Coarse;

	/// Per shape: the coarse lattices and the per-point state kept between frames.
	class Body
	{
	public:
		/// Starts building the coarse lattices in the background. a_ptPart: each fine point's part.
		void Build(const Cage::Result& a_cage, const std::vector<std::uint32_t>& a_ptPart);
		void Release();
		/// The background build is done and the buffers are made (makes them on the first call after it finishes).
		bool Ready();

		/**
		 * @brief Steps the soft parts one frame, after the main shader's cage pass wrote this frame's anchors.
		 * The main shader's resources (cage points, tetrahedra, cage world and state) must be bound.
		 * @param a_ctx The immediate context.
		 * @param a_frameDt The game's frame time (s); 0 holds everything.
		 * @param a_parts Material per cage part (at most kMaxParts are used).
		 * @param a_scale The actor's scale (the masses go as its cube).
		 * @return False when the solver can't run (the caller falls back to the modal pass).
		 */
		bool Run(ID3D11DeviceContext* a_ctx, float a_frameDt, const std::vector<PartMaterial>& a_parts, float a_scale);

		/// The next Run starts every point at rest (a mode switch).
		void Reset() { reset = true; }

	private:
		std::shared_future<std::shared_ptr<const Coarse>> pending;
		std::shared_ptr<const Coarse>                     data;
		std::uint32_t                                     finePoints{ 0 }, coarsePoints{ 0 }, groups{ 0 }, tetCount{ 0 }, colourCount{ 0 };
		bool                                              reset{ true };
		bool                                              failed{ false };
		ID3D11Buffer*                                     state{ nullptr };
		ID3D11UnorderedAccessView*                        stateView{ nullptr };
		ID3D11Buffer*                                     buffers[5]{};  // coarse points, tetrahedra, part ranges, colours, fine embedding
		ID3D11ShaderResourceView*                         views[5]{};
		ID3D11Buffer*                                     parts{ nullptr };  // dynamic, kMaxParts * 2 float4
		ID3D11ShaderResourceView*                         partsView{ nullptr };
		ID3D11Buffer*                                     frame{ nullptr };  // dynamic constant buffer
	};

	/// Statistics for the debug section, over the shapes run last frame.
	struct Stats
	{
		std::uint32_t bodies{ 0 }, coarsePoints{ 0 }, tets{ 0 }, colours{ 0 }, substeps{ 0 };
		bool          shaderFailed{ false };
	};
	Stats LastStats();
	/// Called once a frame, before the bodies run.
	void NewFrame();
}
