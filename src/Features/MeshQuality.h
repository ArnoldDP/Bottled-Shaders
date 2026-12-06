#pragma once

#include "FeatureCategories.h"

struct MeshQuality : Feature
{
	virtual inline std::string GetName() override { return "Mesh Quality"; }
	virtual std::string GetDisplayName() override { return T("feature.mesh_quality.name", "Mesh Quality"); }
	virtual inline std::string GetShortName() override { return "MeshQuality"; }
	virtual std::string_view GetCategory() const override { return FeatureCategories::kMaterials; }
	virtual inline std::string_view GetShaderDefineName() override { return "MESH_QUALITY"; }
	virtual inline bool HasShaderDefine(RE::BSShader::Type a_type) override
	{
		return a_type == RE::BSShader::Type::Lighting || a_type == RE::BSShader::Type::DistantTree;
	}

	virtual std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return { T("feature.mesh_quality.description", "Small shading fixes that improve how every mesh looks without touching its assets."),
			{ T("feature.mesh_quality.key_feature_1", "Leaves, hair and other cutouts keep their coverage at a distance"),
				T("feature.mesh_quality.key_feature_2", "Tree and cutout shadows stay as full as the meshes casting them"),
				T("feature.mesh_quality.key_feature_3", "Low-poly meshes lose the jagged edge where they shadow themselves") } };
	}

	static constexpr float kAlphaCoverageStrengthMax = 0.5f;

	struct Settings
	{
		bool AlphaCoverage = true;
		float AlphaCoverageStrength = 0.25f;
		bool ShadowTerminator = true;
		float ShadowTerminatorStrength = 1.0f;
	} settings;

	struct PerFrame
	{
		float AlphaCoverageStrength;
		float ShadowTerminatorStrength;
		float pad[2];
	};
	STATIC_ASSERT_ALIGNAS_16(PerFrame);

	virtual void DrawSettings() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void RestoreDefaultSettings() override;

	PerFrame GetCommonBufferData() const;
	static void Sanitize(Settings& a_settings);
};
