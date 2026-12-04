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
		int MaxBodies = 4;           ///< Bodies simulated at once: the player first, then nearest.
		float Range = 1500.0f;       ///< Game units from the camera within which a body is taken up.
		float BreastWeight = 1.0f;   ///< Against the calibrated tissue; heavier swings slower and further.
		float BreastDamping = 1.4f;  ///< 1 is the measured ratio (0.2 of critical); higher settles sooner.
		float BreastSag = 3.0f;      ///< How much further the breasts settle under a held pose (leaning, lying down) than they bounce. 1 is none.
		float ButtWeight = 1.0f;     ///< Against the measured tissue; heavier swings slower and further.
		float ButtDamping = 1.0f;
		float BellyWeight = 1.0f;
		float BellyDamping = 1.0f;
		float ThighWeight = 1.0f;    ///< Against the default: heavier thighs lag their bones further and slower. 0 turns it off.
		float ThighDamping = 1.0f;
	} settings;

private:
	/// Hands the settings to the simulation, clamped.
	void Apply();

	bool installed = false;   ///< The draw hooks are in.
	bool standalone = false;  ///< The SOMBody Physics plugin is loaded too: this feature stays out of its way.
};
