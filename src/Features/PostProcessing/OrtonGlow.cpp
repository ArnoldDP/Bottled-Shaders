#include "OrtonGlow.h"

#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	OrtonGlow::Settings,
	Amount,
	Radius,
	Saturation,
	Contrast,
	Threshold,
	Tint)

void OrtonGlow::DrawSettings()
{
	SliderToD(T("feature.post_processing.orton_glow.amount", "Amount"), settings.Amount, 0.f, 1.f, "%.3f");
	ImGui::SliderFloat(T("feature.post_processing.orton_glow.radius", "Radius"), &settings.Radius, 0.5f, 8.f, "%.2f px");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.orton_glow.radius_tooltip", "Blur tap spacing in pixels; the blur spans about 7x this either side."));
	ImGui::SliderFloat(T("feature.post_processing.orton_glow.saturation", "Glow Saturation"), &settings.Saturation, 0.f, 3.f, "%.2f");
	ImGui::SliderFloat(T("feature.post_processing.orton_glow.contrast", "Contrast"), &settings.Contrast, 0.f, 1.f, "%.3f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.orton_glow.contrast_tooltip", "0 = screen (bright luminous haze), 1 = soft light (glow, darks kept)."));
	ImGui::SliderFloat(T("feature.post_processing.orton_glow.threshold", "Threshold"), &settings.Threshold, 0.f, 1.f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.orton_glow.threshold_tooltip", "Glow only from areas brighter than this (0 = everything glows)."));
	ImGui::ColorEdit3(T("feature.post_processing.orton_glow.tint", "Glow Tint"), &settings.Tint.x);
}

void OrtonGlow::RestoreDefaultSettings() { settings = {}; }
void OrtonGlow::LoadSettings(json& o_json) { settings = o_json; }
void OrtonGlow::SaveSettings(json& o_json) { o_json = settings; }

void OrtonGlow::SetupResources()
{
	SetupCommonResources();
	ortonCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<OrtonCB>(), "OrtonGlow::Constants");
	CompileRasterShaders();
}

void OrtonGlow::ClearShaderCache()
{
	ReleaseShaders({ &blurHPS, &blurVPS, &compositePS });
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void OrtonGlow::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> infos = {
		{ &blurHPS, "orton.ps.hlsl", {}, "PS_BlurH" },
		{ &blurVPS, "orton.ps.hlsl", {}, "PS_BlurV" },
		{ &compositePS, "orton.ps.hlsl", {}, "PS_Composite" },
	};
	CompileRasterShadersAsync(kShaderDir, {}, infos);
}

void OrtonGlow::Draw(TextureInfo& inout_tex)
{
	if (!owner || !owner->GetFullscreenVS() || !inout_tex.tex)
		return;
	if (!AllShadersReady({ &blurHPS, &blurVPS, &compositePS }))
		return;

	float nightDay, interior;
	GetEnvFactors(nightDay, interior);
	const float amount = settings.Amount.Resolve(nightDay, interior);
	if (amount <= 0.f)
		return;

	D3D11_TEXTURE2D_DESC desc;
	inout_tex.tex->GetDesc(&desc);
	auto* output = owner->GetColorTarget(inout_tex.tex, desc.Format);
	if (!output)
		return;
	EnsureTarget(texBlurH, desc.Width, desc.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, "OrtonGlow::BlurH");
	EnsureTarget(texBlurV, desc.Width, desc.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, "OrtonGlow::BlurV");

	globals::profiler->BeginPass("PostProcessing::OrtonGlow");
	UpdateFrameCB(desc, nullptr);
	ortonCB->Update(OrtonCB{
		.Params0 = { amount, settings.Radius, settings.Saturation, settings.Contrast },
		.Params1 = { settings.Tint.x, settings.Tint.y, settings.Tint.z, settings.Threshold } });

	const float2 view = DynamicSize(desc);
	{
		PostProcessingRaster::RasterPass pass(globals::d3d::context);
		BindCommon(ortonCB->CB());
		FullscreenPass(pass, blurHPS.get(), texBlurH->rtv.get(), view.x, view.y, { inout_tex.srv });
		FullscreenPass(pass, blurVPS.get(), texBlurV->rtv.get(), view.x, view.y, { nullptr, texBlurH->srv.get() });
		FullscreenPass(pass, compositePS.get(), output->rtv.get(), view.x, view.y, { inout_tex.srv, texBlurV->srv.get() });
		UnbindCommon();
	}

	inout_tex = { output->resource.get(), output->srv.get() };
	globals::profiler->EndPass();
}
