#pragma once

#include "Cage.h"

#include <atomic>

// The soft parts' own motion from their tissue (modal dynamics: Barbic & James 2005). At a cage's build each soft part's
// stiffness (linear FEM on its tetrahedra, Lame parameters from the tissue's E and Poisson ratio, the skin's stiffness
// added on its outer cells) and mass (density) are assembled, the points riding the bone held, and its lowest natural
// modes solved (K phi = w^2 M phi, mass-normalised). Each frame every mode is a damped oscillator driven by the part's
// frame's acceleration and gravity against the pose's (integrated exactly, so the frame rate doesn't matter); the
// part's shape is its modes summed, plus the static share of the modes left out (mode-acceleration correction, so the
// sag is exact whatever the count). Nothing in it is tuned: frequencies and sag come out of the mesh and the tissue.
namespace Modal
{
	constexpr std::uint32_t kModes = 16;
	constexpr std::uint32_t kShapes = 5;                    // the hyperelastic parts' shapes with gravity along +x, -x, +y, -y, +z (Hyper.h)
	constexpr std::uint32_t kStride = kModes + 3 + kShapes;  // float4 per point in a part's field

	struct Tissue
	{
		float E{ 250.0f };      // bulk (Pa): whole-breast neo-Hookean fits to gravity loading, 0.2-0.3 kPa (Mira et al. 2018)
		float skinE{ 4000.0f }; // skin (Pa), a 2 mm membrane on the moving surface (Mira et al. 2018)
		// quasi-incompressible (0.49-0.495, Mira et al. 2018), but on linear tetrahedra that locks (too stiff): either 0.45 per
		// cell (sag within ~8% of the locking-free answer, solved in seconds) or 0.49 with the volume averaged per point
		// (locking-free, but the stiffness is denser: minutes per part)
		float nu{ 0.45f };
		bool  nodalPressure{ false };
		float rho{ 1000.0f };   // kg/m^3 (whole breast ~1017)
		float zeta{ 0.2f };     // damping ratio (free vibration, Zhou et al. 2020; Chen et al. 2013)
		// the base isn't glued to the chest: the retromammary layer is loose, so the base's points slide along the chest
		// wall (held only across it), with this shear stiffness (N/m per m^2 of wall). Checked on the body's own mesh against
		// two separate measurements (a large preset): lying on the back the nipple moves 4.4 cm, 3.4 outward (1-8.5 cm,
		// Richey et al. 2021), and running bounces 11.7 cm up and down, 2.8 side to side (4.2-9.9 A-G cups, and 3.3: Wood et
		// al. 2012, Norris et al. 2020)
		float slideK{ 12800.0f };
		// moving up from where it rests the breast compresses its upper pole, ~9x stiffer than stretching down (bounce
		// tests: 658 vs 73.5 N/m, Cai et al. 2018); without it running bounces 18 cm
		float upRatio{ 9.0f };
	};

	// the tissue a part is solved with: the breasts take a_base; the butt and the belly lie on muscle and are stiffer and
	// more damped (see Modal.cpp)
	Tissue ForPart(const std::string& a_part, const Tissue& a_base);

	struct Part
	{
		std::uint32_t                     part{ 0 };   // its index among the cage's parts
		std::uint32_t                     modes{ 0 };
		std::vector<float>                w;           // rad/s
		std::vector<std::array<float, 3>> P;           // participation per mode along skin x, y, z (sqrt kg)
		std::array<float, 3>              centre{};    // skin space: the middle of its riding points (its frame's origin)
		float                             movingKg{ 0.0f };
		float                             zeta{ 0.2f };  // its damping ratio (from ForPart: set on every solve and load, not cached)
		std::vector<float>                tipUp;        // per mode: the tip's upward travel (m per unit of the mode)
		float                             tipK{ 0.0f }; // the extra stiffness (N/m) against the tip moving up from rest
		std::vector<float>                slide;        // per mode: the share of its stiffness that is the base sliding on the chest wall (0 to 1), the rest tissue
		// solved hyperelastic (Hyper.h, the breasts): its modes are about where it really hangs, gravity's turn is in its
		// shapes (blended by the pose's gravity), so its modes feel only the frame's acceleration
		bool                              nonlinear{ false };
		// per point of the part (its first cage point on): kStride float4 (xyz used), skin units per unit of the mode
		// (sqrt kg m), per m/s^2 of the static correction along x, y, z, then the kShapes gravity shapes (skin units, 1 g)
		std::vector<std::array<float, 4>> field;
	};

	// unit: metres per skin unit (0.014286 * the actor's scale). The parts are solved side by side, each looked up first
	// in the cache on disk (keyed on its cells, the unit and the tissue: a body shape seen before costs nothing); a_stop,
	// when set, abandons the work (the shape it was for is gone)
	// a_pending, when given: set if some parts were solved quickly (linear) and SolveNonlinear has their real ones
	std::vector<Part> Solve(const Cage::Result& a_cage, float a_unit, const Tissue& a_tissue, const std::atomic<bool>* a_stop = nullptr, bool* a_pending = nullptr);

	// a part's modes each frame: forcing f (m/s^2, skin axes: what the flesh feels beyond the pose's own gravity; for a
	// hyper part only the frame's acceleration)
	struct State
	{
		std::array<float, kModes> q{}, qd{};
		// a_wScale: every mode's frequency scaled (1/sqrt of a weight scale: the same modes on a heavier part)
		// a_wModes: per mode, its frequency scaled again (a part whose modes don't all stiffen alike)
		// a_extra: per mode, a generalized force on top of the forcing's (sqrt kg m/s^2: a force's work along the mode), held over the step
		void Step(const Part& a_part, float a_zeta, const std::array<float, 3>& a_f, float a_dt, float a_wScale = 1.0f, const float* a_extra = nullptr, const float* a_wModes = nullptr);
	};
}
