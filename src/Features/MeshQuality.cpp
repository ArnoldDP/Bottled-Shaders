#include "MeshQuality.h"

#include "I18n/I18n.h"
#include "Utils/MathUtils.h"
#include "Utils/UI.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	MeshQuality::Settings,
	AlphaCoverage,
	AlphaCoverageStrength,
	ShadowTerminator,
	ShadowTerminatorStrength)

void MeshQuality::Sanitize(Settings& a_settings)
{
	const Settings defaults{};
	a_settings.AlphaCoverageStrength = Util::ClampFinite(a_settings.AlphaCoverageStrength, defaults.AlphaCoverageStrength, 0.0f, kAlphaCoverageStrengthMax);
	a_settings.ShadowTerminatorStrength = Util::ClampFinite(a_settings.ShadowTerminatorStrength, defaults.ShadowTerminatorStrength, 0.0f, 1.0f);
}

#define I18N_KEY_PREFIX "feature.mesh_quality."

void MeshQuality::DrawSettings()
{
	ImGui::SeparatorText(T(TKEY("cutouts"), "Cutouts"));
	ImGui::Checkbox(T(TKEY("alpha_coverage"), "Preserve Cutout Coverage"), &settings.AlphaCoverage);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("alpha_coverage_tooltip"), "Stops leaves, hair, fences and other cutout textures from thinning out with distance. Their shadows follow."));
	{
		Util::DisableGuard disable(!settings.AlphaCoverage);
		ImGui::SliderFloat(T(TKEY("alpha_coverage_strength"), "Coverage Strength"), &settings.AlphaCoverageStrength, 0.0f, kAlphaCoverageStrengthMax, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::Text("%s", T(TKEY("alpha_coverage_strength_tooltip"), "How much fuller a cutout gets per texture mip level. Lower it if distant foliage looks too dense."));
	}

	ImGui::SeparatorText(T(TKEY("shading"), "Shading"));
	ImGui::Checkbox(T(TKEY("shadow_terminator"), "Smooth Shadow Terminator"), &settings.ShadowTerminator);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("shadow_terminator_tooltip"), "Fades light out just before a low-poly mesh starts to shadow itself, hiding the jagged shadow edge along its polygons."));
	{
		Util::DisableGuard disable(!settings.ShadowTerminator);
		ImGui::SliderFloat(T(TKEY("shadow_terminator_strength"), "Terminator Strength"), &settings.ShadowTerminatorStrength, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	}

	Sanitize(settings);
}

#undef I18N_KEY_PREFIX

void MeshQuality::LoadSettings(json& o_json)
{
	settings = o_json;
	Sanitize(settings);
}

void MeshQuality::SaveSettings(json& o_json)
{
	o_json = settings;
}

void MeshQuality::RestoreDefaultSettings()
{
	settings = {};
}

MeshQuality::PerFrame MeshQuality::GetCommonBufferData() const
{
	return PerFrame{
		.AlphaCoverageStrength = settings.AlphaCoverage ? settings.AlphaCoverageStrength : 0.0f,
		.ShadowTerminatorStrength = settings.ShadowTerminator ? settings.ShadowTerminatorStrength : 0.0f,
	};
}
