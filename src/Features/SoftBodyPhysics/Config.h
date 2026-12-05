#pragma once

#include <filesystem>

// What the soft body reads of the feature's settings (SoftBodyPhysics.h fills it in). Kept as the plain struct the
// simulation was written against, so the simulation's files stay free of the menu and the settings' storage.
namespace SOMBody
{
	struct Config
	{
		bool  xpbd{ false };         // the soft parts are solved by XPBD (Xpbd.h) in place of their modes
		float travel{ 0.08f };       // XPBD: how far the flesh may move from its pose (m, soft)
		float firmness{ 15.0f };     // XPBD: how fast a part is drawn back to its own shape as a whole (1/s): a push moves it whole
		float grip{ 0.1f };          // XPBD contact friction: sideways slip up to this times the push is held
		// XPBD, for finding a fault (the Debug section's switches; not saved)
		bool  dbgCores{ true };          // a deep press on a breast pushes its bone springs
		float dbgSubstepRate{ 300.0f };  // substeps a second
		float dbgLattice{ 600.0f };      // lattice points a part, about (takes a rebuild)
		float dbgLatticeBreast{ 1400.0f };  // and a breast: fingers are thinner than a coarse lattice's spacing, and its points ended up past them
		bool  modal{ true };         // the held bodies' soft parts move by their tissue's own modes (Modal.h); off: they hold the pose
		// the butt's and belly's weight and damping, against the measured tissue (1: as measured)
		float breastWeight{ 1.0f }, breastDamping{ 1.0f };
		float buttWeight{ 1.0f }, buttDamping{ 1.0f }, bellyWeight{ 1.0f }, bellyDamping{ 1.0f };
		float thighWeight{ 1.0f }, thighDamping{ 1.0f };
		float breastSag{ 3.0f };
		bool  contact{ false };      // hands, limbs and other bodies are gathered as capsules at all
		bool  contactModes{ false }; // and what touches a soft part pushes its modes (it moves whole), not only dents it
		bool  nearby{ false };       // nude actors near the camera get a soft body by themselves
		float maxBodies{ 4.0f };     // at most this many at once (the player first, then nearest)
		float range{ 1500.0f };      // units from the camera a body is taken up within (let go a quarter further out)

		static Config& Get();
	};

	/// Where solved cages and modes are kept between sessions: a folder of this machine's own, not the documents
	/// folder (which a cloud drive may be syncing: the files run to gigabytes). Empty when it cannot be found.
	std::filesystem::path CacheDir();
}
