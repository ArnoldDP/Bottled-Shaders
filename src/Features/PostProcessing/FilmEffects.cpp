#include "FilmEffects.h"

#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	SplitTone::Settings,
	ShadowTint,
	ShadowAmount,
	HighlightTint,
	HighlightAmount,
	Balance)


/// Runs one single-input pass of film.ps.hlsl and swaps the chain texture.
	void RunFilmPass(ArnoldEffect& a_effect, ID3D11PixelShader* a_ps, ConstantBuffer& a_cb, PostProcessFeature::TextureInfo& inout_tex, const char* a_profile)
	{
		D3D11_TEXTURE2D_DESC desc;
		inout_tex.tex->GetDesc(&desc);
		auto* output = a_effect.owner->GetColorTarget(inout_tex.tex, desc.Format);
		if (!output)
			return;

		globals::profiler->BeginPass(a_profile);
		a_effect.UpdateFrameCB(desc, nullptr);
		const float2 view = ArnoldEffect::DynamicSize(desc);
		{
			PostProcessingRaster::RasterPass pass(globals::d3d::context);
			a_effect.BindCommon(a_cb.CB());
			a_effect.FullscreenPass(pass, a_ps, output->rtv.get(), view.x, view.y, { inout_tex.srv });
			a_effect.UnbindCommon();
		}
		inout_tex = { output->resource.get(), output->srv.get() };
		globals::profiler->EndPass();
	}

//////////////////////////////////////////////////////////////////////////////
// Split Tone

void SplitTone::DrawSettings()
{
	ImGui::ColorEdit3(T("feature.post_processing.split_tone.shadow_tint", "Shadow Tint"), &settings.ShadowTint.x);
	ImGui::SliderFloat(T("feature.post_processing.split_tone.shadow_amount", "Shadow Amount"), &settings.ShadowAmount, 0.f, 1.f, "%.3f");
	ImGui::ColorEdit3(T("feature.post_processing.split_tone.highlight_tint", "Highlight Tint"), &settings.HighlightTint.x);
	ImGui::SliderFloat(T("feature.post_processing.split_tone.highlight_amount", "Highlight Amount"), &settings.HighlightAmount, 0.f, 1.f, "%.3f");
	ImGui::SliderFloat(T("feature.post_processing.split_tone.balance", "Balance"), &settings.Balance, 0.1f, 0.9f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.split_tone.balance_tooltip", "Moves the shadow/highlight crossover: below 0.5 more of the image counts as highlight, above 0.5 more counts as shadow."));
}

void SplitTone::RestoreDefaultSettings() { settings = {}; }
void SplitTone::LoadSettings(json& o_json) { settings = o_json; }
void SplitTone::SaveSettings(json& o_json) { o_json = settings; }

void SplitTone::SetupResources()
{
	SetupCommonResources();
	filmCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<ArnoldFilmCB>(), "SplitTone::Constants");
	CompileRasterShaders();
}

void SplitTone::ClearShaderCache()
{
	ReleaseShaders({ &splitTonePS });
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void SplitTone::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> infos = { { &splitTonePS, "film.ps.hlsl", {}, "PS_SplitTone" } };
	CompileRasterShadersAsync(kShaderDir, {}, infos);
}

void SplitTone::Draw(TextureInfo& inout_tex)
{
	if (!owner || !owner->GetFullscreenVS() || !inout_tex.tex || !AllShadersReady({ &splitTonePS }))
		return;
	if (settings.ShadowAmount <= 0.f && settings.HighlightAmount <= 0.f)
		return;

	ArnoldFilmCB data{};
	data.ShadowTint = { settings.ShadowTint.x, settings.ShadowTint.y, settings.ShadowTint.z, settings.ShadowAmount };
	data.HighlightTint = { settings.HighlightTint.x, settings.HighlightTint.y, settings.HighlightTint.z, settings.HighlightAmount };
	data.SplitParams = { std::clamp(settings.Balance, 0.05f, 0.95f), 0.f, 0.f, 0.f };
	filmCB->Update(data);
	RunFilmPass(*this, splitTonePS.get(), *filmCB, inout_tex, "PostProcessing::SplitTone");
}

