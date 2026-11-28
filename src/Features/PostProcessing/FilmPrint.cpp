#include "FilmPrint.h"

#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	FilmPrint::Settings,
	PrintEnable,
	BlackLevel,
	BlackTint,
	WhiteLevel,
	GrainEnable,
	GrainAmount,
	GrainSize,
	GrainMidtoneBias,
	GrainColor,
	GrainFPS,
	DitherEnable,
	DitherBitDepth)

//////////////////////////////////////////////////////////////////////////////
// Film Print

void FilmPrint::DrawSettings()
{
	ImGui::SeparatorText(T("feature.post_processing.film_print.print", "Print Black / White"));
	ImGui::Checkbox(T("feature.post_processing.film_print.print_enable", "Enable Black Lift"), &settings.PrintEnable);
	if (settings.PrintEnable) {
		SliderToD(T("feature.post_processing.film_print.black_level", "Black Level"), settings.BlackLevel, 0.f, 0.2f, "%.3f");
		ImGui::ColorEdit3(T("feature.post_processing.film_print.black_tint", "Black Tint"), &settings.BlackTint.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
		ImGui::SliderFloat(T("feature.post_processing.film_print.white_level", "White Level"), &settings.WhiteLevel, 0.8f, 1.f, "%.3f");
	}

	ImGui::SeparatorText(T("feature.post_processing.film_print.grain", "Film Grain"));
	ImGui::Checkbox(T("feature.post_processing.film_print.grain_enable", "Enable Film Grain"), &settings.GrainEnable);
	if (settings.GrainEnable) {
		SliderToD(T("feature.post_processing.film_print.grain_amount", "Amount"), settings.GrainAmount, 0.f, 0.5f, "%.3f");
		ImGui::SliderFloat(T("feature.post_processing.film_print.grain_size", "Size (pixels)"), &settings.GrainSize, 0.5f, 6.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.film_print.grain_midtone", "Midtone Bias"), &settings.GrainMidtoneBias, 0.f, 1.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.film_print.grain_color", "Color Amount"), &settings.GrainColor, 0.f, 1.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.film_print.grain_fps", "Frame Rate"), &settings.GrainFPS, 1.f, 144.f, "%.0f");
	}

	ImGui::SeparatorText(T("feature.post_processing.film_print.dither", "Output Dither"));
	ImGui::Checkbox(T("feature.post_processing.film_print.dither_enable", "Enable Output Dither"), &settings.DitherEnable);
	if (settings.DitherEnable)
		ImGui::SliderFloat(T("feature.post_processing.film_print.dither_bits", "Bit Depth"), &settings.DitherBitDepth, 6.f, 12.f, "%.0f");
}

void FilmPrint::RestoreDefaultSettings() { settings = {}; }
void FilmPrint::LoadSettings(json& o_json) { settings = o_json; }
void FilmPrint::SaveSettings(json& o_json) { o_json = settings; }

void FilmPrint::SetupResources()
{
	SetupCommonResources();
	filmCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<ArnoldFilmCB>(), "FilmPrint::Constants");
	CompileRasterShaders();
}

void FilmPrint::ClearShaderCache()
{
	ReleaseShaders({ &printPS });
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void FilmPrint::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> infos = { { &printPS, "film.ps.hlsl", {}, "PS_Print" } };
	CompileRasterShadersAsync(kShaderDir, {}, infos);
}

void FilmPrint::Draw(TextureInfo& inout_tex)
{
	if (!owner || !owner->GetFullscreenVS() || !inout_tex.tex || !AllShadersReady({ &printPS }))
		return;
	if (!settings.PrintEnable && !settings.GrainEnable && !settings.DitherEnable)
		return;

	float nightDay, interior;
	GetEnvFactors(nightDay, interior);

	const float3& t = settings.BlackTint;
	const float tintLuma = std::max(t.x * 0.2125f + t.y * 0.7154f + t.z * 0.0721f, 1e-4f);

	ArnoldFilmCB data{};
	data.BlackTint = { t.x / tintLuma, t.y / tintLuma, t.z / tintLuma, settings.BlackLevel.Resolve(nightDay, interior) };
	data.PrintParams = { settings.WhiteLevel, settings.PrintEnable ? 1.f : 0.f, settings.GrainEnable ? 1.f : 0.f, settings.DitherEnable ? 1.f : 0.f };
	data.GrainParams = { settings.GrainAmount.Resolve(nightDay, interior), settings.GrainSize, settings.GrainMidtoneBias, settings.GrainColor };
	data.GrainParams2 = { settings.GrainFPS, settings.DitherBitDepth, 0.f, 0.f };
	filmCB->Update(data);
	RunFilmPass(*this, printPS.get(), *filmCB, inout_tex, "PostProcessing::FilmPrint");
}
