#pragma once

// What the soft body reads of the feature's settings (SoftBodyPhysics.h fills it in). Kept as the plain struct the
// simulation was written against, so the simulation's files stay free of the menu and the settings' storage.
namespace SOMBody
{
	struct Config
	{
		bool  xpbd{ false };
		float jolt{ 1.5f };          // XPBD: body acceleration (m/s^2) the flesh ignores
		float travel{ 0.08f };       // XPBD: how far the flesh may move from its pose (m, soft)
		float corePush{ 1.0f };      // XPBD: how much of a push on a breast's flesh goes on to its core (x)
		float coreSwing{ 150.0f };   // XPBD: the most a full breast's core swings from its pose (degrees; a flat one 1/10 of it)
		float coreReturn{ 1.3f };    // XPBD: how fast a breast's core swings back to its pose (Hz)
		float firmness{ 15.0f };     // XPBD: how fast a part is drawn back to its own shape as a whole (1/s): a push moves it whole
		float grip{ 0.1f };          // XPBD contact friction: sideways slip up to this times the push is held         // the soft parts are solved by XPBD (Xpbd.h) in place of their modes
		bool  plainSkin{ false };    // the skin by the plain solver (springs, edge lengths, smoothing; no cut) over the cage's result
		bool  modal{ true };         // the held bodies' soft parts move by their tissue's own modes (Modal.h); off: they hold the pose
		// the butt's and belly's weight and damping, against the measured tissue (1: as measured)
		float breastWeight{ 1.0f }, breastDamping{ 1.0f }, breastSag{ 0.7f }, buttSag{ 1.0f }, bellySag{ 1.0f }, buttWeight{ 1.0f }, buttDamping{ 1.0f }, bellyWeight{ 1.0f }, bellyDamping{ 1.0f };
		bool  contact{ false };      // hands, limbs and other bodies are gathered as capsules at all
		bool  contactModes{ false }; // and what touches a soft part pushes its modes (it moves whole), not only dents it
		bool  nearby{ false };       // nude actors near the camera get a soft body by themselves
		float maxBodies{ 4.0f };     // at most this many at once (the player first, then nearest)
		float range{ 1500.0f };      // units from the camera a body is taken up within (let go a quarter further out)

		static Config& Get();
	};
}
