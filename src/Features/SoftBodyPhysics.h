#pragma once

/// Soft flesh on character bodies. The simulation itself lives in SoftBodyPhysics/ (carried over from the
/// SOMBody Physics plugin): each soft part of a body (breasts, butt, belly) is filled with a cage of tetrahedra,
/// its lowest natural modes are solved once from the mesh and measured tissue values, and each frame the modes
/// are stepped and written into the body's vertices on the GPU. This struct is its place among the features:
/// its settings, its turn in the frame and its readout.
struct SoftBodyPhysics : public Feature
{
	virtual inline std::string GetName() override { return "Soft Body Physics"; }
	virtual inline std::string GetShortName() override { return "SoftBodyPhysics"; }
	virtual inline std::string_view GetCategory() const override { return FeatureCategories::kCharacters; }
	virtual inline std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return {
			"Breasts, butt and belly move as soft tissue, deforming the body's own mesh rather than swinging bones.",
			{
				"Motion solved from each body's own shape and measured tissue values",
				"Runs on the GPU, on the bodies nearest the camera",
				"Each body shape is prepared once in the background and kept on disk",
			}
		};
	}

	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void DrawSettings() override;
	virtual bool HasDebugSection() const override { return true; }
	virtual void DrawDebugSection() override;

	virtual void DataLoaded() override;
	virtual void GameReset() override;
	virtual void Reset() override;

	struct Settings
	{
		bool Enabled = false;        ///< Nude bodies near the camera are taken up. Off by default while the feature is in alpha.
		bool Contact = false;        ///< Hands, limbs and other bodies press the flesh. Unfinished: off by default.
		int Solver = 0;              ///< 0: the modal solver; 1: XPBD (experimental, for comparison).
		bool PlainSkin = false;      ///< The skin by springs, edge lengths and smoothing (no slit cut), over the cage. A test.
		float Jolt = 1.5f;           ///< XPBD: body acceleration (m/s^2) the flesh ignores, so walking stays calm.
		float Travel = 8.0f;         ///< XPBD: how far the flesh may move from its pose (cm, soft limit).
		float CorePush = 1.0f;       ///< XPBD: how much of a push on a breast's flesh carries the whole breast (x).
		float CoreSwing = 150.0f;    ///< XPBD: the most a full breast swings from its pose when pushed (degrees).
		float CoreReturn = 1.3f;     ///< XPBD: how fast a pushed breast swings back to its pose (Hz).
		float Firmness = 15.0f;      ///< XPBD: how much a part keeps its shape as a whole, so a push moves it rather than dents it (1/s).
		float Grip = 0.1f;           ///< XPBD contact friction: how much the flesh is carried along by what presses it.
		int MaxBodies = 4;           ///< Bodies simulated at once: the player first, then nearest.
		float Range = 1500.0f;       ///< Game units from the camera within which a body is taken up.
		float BreastWeight = 1.0f;   ///< Against the breasts' measured tissue.
		float BreastDamping = 1.0f;
		float BreastSag = 0.7f;      ///< XPBD: how much of standing gravity's sag the body's mesh already shows (0-1).
		float ButtSag = 1.0f;
		float BellySag = 1.0f;
		float ButtWeight = 1.0f;     ///< Against the measured tissue; heavier swings slower and further.
		float ButtDamping = 1.0f;
		float BellyWeight = 1.0f;
		float BellyDamping = 1.0f;
	} settings;

private:
	/// Hands the settings to the simulation, clamped.
	void Apply();

	bool installed = false;   ///< The draw hooks are in.
	bool standalone = false;  ///< The SOMBody Physics plugin is loaded too: this feature stays out of its way.
};
