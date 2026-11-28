#include "ArnoldSharpen.h"

#include "CODBloom.h"
#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	ArnoldSharpen::Settings,
	CAEnable,
	CAAmount,
	CAEdgeCurve,
	AnamorphicEnable,
	StrengthH,
	StrengthV,
	Range,
	Clamp,
	HighlightProtect,
	LumaSharpenEnable,
	LumaStrength,
	LumaClamp,
	LumaOffsetBias,
	MaskBloom,
	MaskBloomThreshold,
	MaskShadows,
	MaskShadowsThreshold,
	MaskDistance,
	MaskDistanceStart,
	MaskDistanceEnd,
	MaskDebug)

void ArnoldSharpen::DrawSettings()
{
	ImGui::SeparatorText(T("feature.post_processing.arnold_sharpen.ca", "Chromatic Aberration"));
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.ca_enable", "Enable Chromatic Aberration"), &settings.CAEnable);
	if (settings.CAEnable) {
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.ca_amount", "Amount"), &settings.CAAmount, 0.f, 0.05f, "%.4f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.ca_edge", "Edge Curve"), &settings.CAEdgeCurve, 0.5f, 4.f, "%.2f");
	}

	ImGui::SeparatorText(T("feature.post_processing.arnold_sharpen.anamorphic", "Anamorphic Sharpen"));
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.anamorphic_enable", "Enable Anamorphic Sharpen"), &settings.AnamorphicEnable);
	if (settings.AnamorphicEnable) {
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.strength_h", "Horizontal Strength"), &settings.StrengthH, 0.f, 4.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.strength_v", "Vertical Strength"), &settings.StrengthV, 0.f, 4.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.range", "Sample Range"), &settings.Range, 0.f, 4.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.clamp", "Clamp"), &settings.Clamp, 0.f, 1.f, "%.3f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.highlight_protect", "Highlight Protect"), &settings.HighlightProtect, 0.f, 1.f, "%.3f");
	}

	ImGui::SeparatorText(T("feature.post_processing.arnold_sharpen.luma", "LumaSharpen"));
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.luma_enable", "Enable LumaSharpen"), &settings.LumaSharpenEnable);
	if (settings.LumaSharpenEnable) {
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.luma_strength", "Strength"), &settings.LumaStrength, 0.f, 3.f, "%.2f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.luma_clamp", "Clamp##luma"), &settings.LumaClamp, 0.f, 1.f, "%.3f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.luma_bias", "Offset Bias"), &settings.LumaOffsetBias, 0.1f, 4.f, "%.2f");
	}

	ImGui::SeparatorText(T("feature.post_processing.arnold_sharpen.mask", "Sharpen Mask"));
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.mask_bloom", "Mask Out Bloom"), &settings.MaskBloom);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.arnold_sharpen.mask_bloom_tooltip", "Uses the COD Bloom glow texture, so it needs COD Bloom enabled."));
	if (settings.MaskBloom)
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.mask_bloom_threshold", "Bloom Threshold"), &settings.MaskBloomThreshold, 0.f, 2.f, "%.3f");
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.mask_shadows", "Mask Out Shadows"), &settings.MaskShadows);
	if (settings.MaskShadows)
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.mask_shadows_threshold", "Shadows Threshold"), &settings.MaskShadowsThreshold, 0.f, 1.f, "%.3f");
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.mask_distance", "Mask Out Distance"), &settings.MaskDistance);
	if (settings.MaskDistance) {
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.mask_distance_start", "Distance Fade Start"), &settings.MaskDistanceStart, 0.5f, 500.f, "%.1f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_sharpen.mask_distance_end", "Distance Fade End"), &settings.MaskDistanceEnd, 1.f, 750.f, "%.1f");
	}
	ImGui::Checkbox(T("feature.post_processing.arnold_sharpen.mask_debug", "Show Mask"), &settings.MaskDebug);
}

void ArnoldSharpen::RestoreDefaultSettings() { settings = {}; }
void ArnoldSharpen::LoadSettings(json& o_json) { settings = o_json; }
void ArnoldSharpen::SaveSettings(json& o_json) { o_json = settings; }

void ArnoldSharpen::SetupResources()
{
	SetupCommonResources();
	sharpenCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<SharpenCB>(), "ArnoldSharpen::Constants");
	CompileRasterShaders();
}

void ArnoldSharpen::ClearShaderCache()
{
	ReleaseShaders({ &caPS, &anamorphicPS, &lumaSharpenPS });
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void ArnoldSharpen::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> infos = {
		{ &caPS, "sharpen.ps.hlsl", {}, "PS_ChromaticAberration" },
		{ &anamorphicPS, "sharpen.ps.hlsl", {}, "PS_Anamorphic" },
		{ &lumaSharpenPS, "sharpen.ps.hlsl", {}, "PS_LumaSharpen" },
	};
	CompileRasterShadersAsync(kShaderDir, {}, infos);
}

void ArnoldSharpen::Draw(TextureInfo& inout_tex)
{
	if (!owner || !owner->GetFullscreenVS() || !inout_tex.tex)
		return;
	if (!AllShadersReady({ &caPS, &anamorphicPS, &lumaSharpenPS }))
		return;

	const bool doCA = settings.CAEnable && settings.CAAmount > 0.f;
	const bool doAnamorphic = settings.AnamorphicEnable || settings.MaskDebug;
	const bool doLuma = settings.LumaSharpenEnable && !settings.MaskDebug;
	if (!doCA && !doAnamorphic && !doLuma)
		return;

	// Bloom mask source: COD Bloom's accumulated glow (half res), scaled by its mix so
	// the threshold compares against the light actually added to the scene.
	ID3D11ShaderResourceView* bloomSRV = nullptr;
	float bloomScale = 1.f;
	if (auto* bloom = owner->GetPipelineFeature<CODBloom>(PostProcessing::FeaturePipelineIndex::CODBloom); bloom && bloom->IsActive()) {
		bloomSRV = bloom->GetBloomOutput().srv;
		bloomScale = bloom->settings.BlendFactor;
	}
	auto* depthSRV = settings.MaskDistance ? GetDepthSRV() : nullptr;

	D3D11_TEXTURE2D_DESC desc;
	inout_tex.tex->GetDesc(&desc);
	globals::profiler->BeginPass("PostProcessing::ArnoldSharpen");
	UpdateFrameCB(desc, depthSRV);
	sharpenCB->Update(SharpenCB{
		.CAParams = { settings.CAAmount, settings.CAEdgeCurve, 0.f, 0.f },
		.FASParams = { settings.AnamorphicEnable ? settings.StrengthH : 0.f, settings.AnamorphicEnable ? settings.StrengthV : 0.f, settings.Range, settings.Clamp },
		.FASParams2 = { settings.HighlightProtect, 0.f, 0.f, 0.f },
		.LSParams = { settings.LumaStrength, settings.LumaClamp, settings.LumaOffsetBias, 0.f },
		.MaskBloom = { settings.MaskBloom ? 1.f : 0.f, settings.MaskBloomThreshold, bloomScale, bloomSRV ? 1.f : 0.f },
		.MaskShadow = { settings.MaskShadows ? 1.f : 0.f, settings.MaskShadowsThreshold, 0.f, 0.f },
		.MaskDist = { settings.MaskDistance ? 1.f : 0.f, settings.MaskDistanceStart, settings.MaskDistanceEnd, settings.MaskDebug ? 1.f : 0.f } });

	const float2 view = DynamicSize(desc);
	{
		PostProcessingRaster::RasterPass pass(globals::d3d::context);
		BindCommon(sharpenCB->CB());
		auto run = [&](ID3D11PixelShader* ps) {
			auto* output = owner->GetColorTarget(inout_tex.tex, desc.Format);
			if (!output)
				return;
			FullscreenPass(pass, ps, output->rtv.get(), view.x, view.y,
				{ inout_tex.srv, nullptr, nullptr, bloomSRV, nullptr, nullptr, nullptr, depthSRV });
			inout_tex = { output->resource.get(), output->srv.get() };
		};
		if (doCA)
			run(caPS.get());
		if (doAnamorphic)
			run(anamorphicPS.get());
		if (doLuma)
			run(lumaSharpenPS.get());
		UnbindCommon();
	}
	globals::profiler->EndPass();
}
