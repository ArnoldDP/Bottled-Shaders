#pragma once

#include "Buffer.h"

/// Experimental hybrid GI built on radiance cascades. A screen-space near layer handles
/// contact light and AO; off-screen and distant light comes from a radiance cache on
/// Skylighting's probe grid outdoors, or from sparse hashed probes indoors.
/// Phase 1: the feature skeleton, its output target and its turn in the frame.
struct RadianceCascades : public Feature
{
	virtual inline std::string GetName() override { return "Radiance Cascades GI"; }
	virtual inline std::string GetShortName() override { return "RadianceCascades"; }
	virtual inline std::string_view GetCategory() const override { return FeatureCategories::kLighting; }
	virtual inline std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return {
			"Experimental indirect lighting and ambient occlusion from radiance cascades.",
			{
				"Screen-space cascades for nearby light and contact shadowing",
				"Distant light from Skylighting's probes outdoors",
				"Sparse world-space probes indoors",
			}
		};
	}

	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void DrawSettings() override;
	virtual bool HasDebugSection() const override { return true; }
	virtual void DrawDebugSection() override;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;

	/** @brief Runs the GI layers for this frame. Called from the deferred pass after Screen Space GI. */
	void Draw();

	/** @brief Irradiance (rgb) and ambient visibility (a), or nullptr when the feature is off. */
	ID3D11ShaderResourceView* GetOutputSRV() const;

	/// Resolution of the exterior radiance cache, relative to Skylighting's grid.
	enum ExteriorResolution : int
	{
		kExteriorHalf = 0,
		kExteriorQuarter = 1,
		kExteriorResolutionCount = 2,
	};

	struct Settings
	{
		bool Enabled = false;                  ///< Off by default while the feature is in alpha.
		int ExteriorResolution = kExteriorHalf;  ///< ExteriorResolution: half or quarter of Skylighting's grid per axis.
		int CascadeCount = 4;                  ///< Screen-space cascades; each covers 4x the distance of the last.
	} settings;

private:
	struct alignas(16) PerFrameCB
	{
		uint OutputSize[2];
		uint CascadeCount;
		uint _pad0;
	};
	static_assert(sizeof(PerFrameCB) % 16 == 0, "PerFrameCB must be 16-byte aligned");

	void CompileShaders();
	/// Clamps settings read from disk or the menu into their valid ranges.
	void ValidateSettings();

	eastl::unique_ptr<ConstantBuffer> perFrameCB = nullptr;
	eastl::unique_ptr<Texture2D> texIrradianceAO = nullptr;  ///< Half resolution near-layer output.
	winrt::com_ptr<ID3D11ComputeShader> nearCS = nullptr;
	uint outputSize[2] = { 0, 0 };
};
