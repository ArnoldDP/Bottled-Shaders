#pragma once

#include <filesystem>

// What the soft body reads of the feature's settings (SoftBodyPhysics.h fills it in). Kept as the plain struct the
// simulation was written against, so the simulation's files stay free of the menu and the settings' storage.
namespace SOMBody
{
	struct Config
	{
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
