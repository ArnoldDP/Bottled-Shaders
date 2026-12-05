#pragma once

#include <array>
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
	constexpr std::uint32_t kMaxCapsules = 128;  ///< colliders per body: the main shader's 96, then the body's own arms
	constexpr std::uint32_t kSimPoints = 1900;  ///< the cage's points per soft part when XPBD builds it (simulated directly)

	/// One part's material as the shader takes it, SI units.
	struct PartMaterial
	{
		float mu{ 0.0f }, lambda{ 0.0f };          ///< Lamé parameters of the bulk tissue (Pa)
		float skinMu{ 0.0f }, skinLambda{ 0.0f };  ///< and of the skin membrane, added on the outer cells
		float rho{ 1000.0f };                      ///< density (kg/m^3)
		float damping{ 0.0f };                     ///< velocity damping rate (1/s)
		float gravity{ 0.0f };                     ///< 1: gravity pulls it from the mesh's shape; 0: the mesh is taken as already hanging
		float jolt{ 0.0f };                        ///< body acceleration the flesh ignores (game units/s^2)
		float travel{ 0.0f };                      ///< how far a point may move from its pose (game units, soft; 0: no limit)
		float firmness{ 0.0f };                    ///< how fast the part is drawn back to its own shape, turned and moved as it has (1/s)
		float slideK{ 0.0f };                      ///< its base slides on the chest wall, held this stiffly (N/m per m^2 of wall; 0: pinned)
		float coreFrame[3][4]{ { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 } };  ///< its rigid core's frame: the chest's rotation (rows, world), pivot in w
		float corePush{ 1.0f };   ///< how much of a push on its flesh goes on to its core
		float coreBase{ 0.0f };   ///< 1: its core pivots on its base (found by the solver), not on coreFrame's pivot
		float coreCone{ 2.62f };  ///< the most its core swings when the part stands right out (radians; a flat one a tenth)
		float swing[3]{};  ///< where its bone springs have its bulk, from the pose (world, game units): contact is tested there
		float pull[3]{};  ///< gravity as it pulls the part this frame (world, game units/s^2): what the pose adds to the mesh's own sag
		float core[4]{};  ///< its rigid core: on (1), spring back to the pose (w0^2, 1/s^2), damping (1/s), how firmly the flesh holds it (0-1)
		bool  on{ false };                         ///< solved by XPBD
	};

	/// The material a cage part gets: its tissue as the modal solver uses it (Modal::ForPart), the menu's weight and
	/// damping, and its lowest natural frequency (rad/s, 0: unknown) for a damping rate matching the modal one; the jolt
	/// threshold (m/s^2), travel limit (m) and firmness (1/s) are the menu's.
	PartMaterial MaterialFor(const std::string& a_part, float a_weight, float a_damping, float a_omega0, float a_jolt, float a_travel, float a_firmness);

	/// A part's rigid core (the rigid body a breast swings as, solved with its flesh) as last read back, for the statistics.
	struct CoreState
	{
		float angle{ 0.0f };  ///< its turn from the pose (degrees)
		float cone{ 0.0f };   ///< its cone limit (degrees)
		bool  touched{ false };
		bool  valid{ false };
	};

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
		 * @param a_ca, a_cb Capsule ends this frame, world: xyz and radius in w (its sign marks an open end, ignored here).
		 * @param a_capsules How many (at most kMaxCapsules); 0: no contact.
		 * @param a_chestAt Where the body's own chest starts among them (the last ones): it pushes only the skin side of a part.
		 * @param a_handFrom, a_handTo The hands and fingers among them: they never settle into the pose, and push the core wider.
		 * @param a_grip Friction: sideways slip up to this times the push is held (0: the flesh slides freely).
		 * @return False when the solver can't run (the caller falls back to the modal pass).
		 */
		bool Run(ID3D11DeviceContext* a_ctx, float a_frameDt, const std::vector<PartMaterial>& a_parts, float a_scale,
			const float (*a_ca)[4], const float (*a_cb)[4], std::uint32_t a_capsules, std::uint32_t a_chestAt, std::uint32_t a_handFrom, std::uint32_t a_handTo, float a_grip);

		/// Each part's rigid core, as last read back (invalid until the first one arrives).
		const std::array<CoreState, kMaxParts>& Cores() const { return cores; }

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
		ID3D11Buffer*                                     parts{ nullptr };  // dynamic, kMaxParts * 3 float4
		ID3D11ShaderResourceView*                         partsView{ nullptr };
		ID3D11Buffer*                                     frame{ nullptr };  // dynamic constant buffer
		ID3D11Buffer*                                     caps{ nullptr };   // dynamic constant buffer: the capsules now and last frame
		std::vector<float>                                prevCaps;          // last frame's capsules (a then b, 4 floats each)
		std::uint32_t                                     prevCapCount{ 0 };
		ID3D11Buffer*                                     out{ nullptr };  // per part, 3 float4: its rigid core (turn, spin, statistics)
		ID3D11UnorderedAccessView*                        outView{ nullptr };
		ID3D11Buffer*                                     outRead[2]{};   // staging, alternating: one is copied to while the other is read
		std::uint32_t                                     outRing{ 0 };
		bool                                              outCopied[2]{};
		std::array<CoreState, kMaxParts>                  cores{};
	};

	/// Statistics for the debug section, over the shapes run last frame.
	struct Stats
	{
		std::uint32_t bodies{ 0 }, coarsePoints{ 0 }, tets{ 0 }, colours{ 0 }, substeps{ 0 };
		float         swing[2]{};      ///< the largest breast core swing, left and right (degrees)
		float         swingCap[2]{};   ///< and its cone limit
		bool          touched[2]{};    ///< something pushed that breast
		bool          shaderFailed{ false };
	};
	Stats LastStats();
	/// A breast bone's swing this frame, for the statistics (side 0 left, 1 right; degrees).
	void NoteSwing(int a_side, float a_deg, float a_cap, bool a_touched);
	/// Called once a frame, before the bodies run.
	void NewFrame();
}
