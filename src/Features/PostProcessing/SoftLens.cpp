#include "SoftLens.h"

#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	SoftLens::Settings,
	LensAmount,
	MistEnable,
	MistIntensity,
	MistRadius,
	MistTint,
	MistSkyMask,
	MistSkyCutoff,
	HalationEnable,
	HalationIntensity,
	HalationThreshold,
	HalationCap,
	HalationRadius,
	HalationTint)

void SoftLens::DrawSettings()
{
	ImGui::SliderFloat(T("feature.post_processing.soft_lens.lens_amount", "Lens Amount"), &settings.LensAmount, 0.f, 2.f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.soft_lens.lens_amount_tooltip", "Overall multiplier on mist and halation (ENB's [LENS] Amount)."));

	ImGui::SeparatorText(T("feature.post_processing.soft_lens.mist", "Mist"));
	ImGui::Checkbox(T("feature.post_processing.soft_lens.mist_enable", "Enable Mist"), &settings.MistEnable);
	if (settings.MistEnable) {
		SliderToD(T("feature.post_processing.soft_lens.mist_intensity", "Mist Intensity"), settings.MistIntensity, 0.f, 2.f, "%.3f");
		ImGui::SliderFloat(T("feature.post_processing.soft_lens.mist_radius", "Mist Radius"), &settings.MistRadius, 0.1f, 4.f, "%.3f");
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::TextUnformatted(T("feature.post_processing.soft_lens.mist_radius_tooltip", "Below 1 keeps the glow tight around its source (soft focus); above 1 pushes it into a wide, hazy veil."));
		ImGui::ColorEdit3(T("feature.post_processing.soft_lens.mist_tint", "Mist Tint"), &settings.MistTint.x);
		ImGui::SliderFloat(T("feature.post_processing.soft_lens.sky_mask", "Sky Mask"), &settings.MistSkyMask, 0.f, 1.f, "%.2f");
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::TextUnformatted(T("feature.post_processing.soft_lens.sky_mask_tooltip", "Stops the sky from feeding the mist, so it neither hazes itself nor veils the horizon. Halation ignores this."));
		ImGui::SliderFloat(T("feature.post_processing.soft_lens.sky_cutoff", "Sky Cutoff"), &settings.MistSkyCutoff, 0.1f, 1000.f, "%.1f");
		if (auto _tt = Util::HoverTooltipWrapper())
			ImGui::TextUnformatted(T("feature.post_processing.soft_lens.sky_cutoff_tooltip", "How close to the far plane counts as sky, in millionths of the depth range."));
	}

	ImGui::SeparatorText(T("feature.post_processing.soft_lens.halation", "Halation"));
	ImGui::Checkbox(T("feature.post_processing.soft_lens.halation_enable", "Enable Halation"), &settings.HalationEnable);
	if (settings.HalationEnable) {
		SliderToD(T("feature.post_processing.soft_lens.halation_intensity", "Halation Intensity"), settings.HalationIntensity, 0.f, 4.f, "%.3f");
		ImGui::SliderFloat(T("feature.post_processing.soft_lens.halation_threshold", "Threshold (stops above average)"), &settings.HalationThreshold, -2.f, 12.f, "%.1f");
		ImGui::SliderFloat(T("feature.post_processing.soft_lens.halation_cap", "Highlight Cap (stops)"), &settings.HalationCap, 0.5f, 16.f, "%.1f");
		ImGui::SliderFloat(T("feature.post_processing.soft_lens.halation_radius", "Halation Radius"), &settings.HalationRadius, 0.1f, 4.f, "%.2f");
		ImGui::ColorEdit3(T("feature.post_processing.soft_lens.halation_tint", "Halation Tint"), &settings.HalationTint.x);
	}
}

void SoftLens::RestoreDefaultSettings() { settings = {}; }
void SoftLens::LoadSettings(json& o_json) { settings = o_json; }
void SoftLens::SaveSettings(json& o_json) { o_json = settings; }

void SoftLens::SetupResources()
{
	SetupCommonResources();
	lensCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<SoftLensCB>(), "SoftLens::Constants");
	EnsureTarget(texMeterBlocks, 32, 32, DXGI_FORMAT_R32_FLOAT, "SoftLens::MeterBlocks");
	EnsureTarget(texMeterAvg, 1, 1, DXGI_FORMAT_R32_FLOAT, "SoftLens::MeterAverage");
	CompileRasterShaders();
}

void SoftLens::ClearShaderCache()
{
	ReleaseShaders({ &meterBlocksPS, &meterGlobalPS, &prefilterPS, &downsamplePS, &upsamplePS, &compositePS });
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void SoftLens::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> infos = {
		{ &meterBlocksPS, "softlens.ps.hlsl", {}, "PS_MeterBlocks" },
		{ &meterGlobalPS, "softlens.ps.hlsl", {}, "PS_MeterGlobal" },
		{ &prefilterPS, "softlens.ps.hlsl", {}, "PS_Prefilter" },
		{ &downsamplePS, "softlens.ps.hlsl", {}, "PS_Downsample" },
		{ &upsamplePS, "softlens.ps.hlsl", {}, "PS_UpsampleCombine" },
		{ &compositePS, "softlens.ps.hlsl", {}, "PS_Composite" },
	};
	CompileRasterShadersAsync(kShaderDir, {}, infos);
}

void SoftLens::Draw(TextureInfo& inout_tex)
{
	if (!owner || !owner->GetFullscreenVS() || !inout_tex.tex)
		return;
	if (!AllShadersReady({ &meterBlocksPS, &meterGlobalPS, &prefilterPS, &downsamplePS, &upsamplePS, &compositePS }))
		return;

	float nightDay, interior;
	GetEnvFactors(nightDay, interior);
	const float mistIntensity = settings.MistEnable ? settings.MistIntensity.Resolve(nightDay, interior) * settings.LensAmount : 0.f;
	const float haloIntensity = settings.HalationEnable ? settings.HalationIntensity.Resolve(nightDay, interior) * settings.LensAmount : 0.f;
	if (mistIntensity <= 0.f && haloIntensity <= 0.f)
		return;

	D3D11_TEXTURE2D_DESC mainDesc;
	inout_tex.tex->GetDesc(&mainDesc);
	auto* output = owner->GetColorTarget(inout_tex.tex, mainDesc.Format);
	if (!output)
		return;

	// Level 0 is quarter resolution (about ENB's 512 for 1440p); each level halves it.
	for (size_t i = 0; i < kLevels; ++i) {
		const UINT w = std::max(mainDesc.Width >> (i + 2), 1u);
		const UINT h = std::max(mainDesc.Height >> (i + 2), 1u);
		EnsureTarget(texLevels[i], w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, "SoftLens::Level");
		if (i < kLevels - 1)
			EnsureTarget(texSums[i], w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, "SoftLens::Sum");
	}

	auto* depthSRV = GetDepthSRV();
	globals::profiler->BeginPass("PostProcessing::SoftLens");

	SoftLensCB cb{
		.Mist = { mistIntensity, settings.MistRadius, settings.MistSkyMask, settings.MistSkyCutoff },
		.MistTint = { settings.MistTint.x, settings.MistTint.y, settings.MistTint.z, settings.MistEnable ? 1.f : 0.f },
		.Halation = { haloIntensity, settings.HalationRadius, settings.HalationThreshold, settings.HalationCap },
		.HaloTint = { settings.HalationTint.x, settings.HalationTint.y, settings.HalationTint.z, settings.HalationEnable ? 1.f : 0.f },
		.Pass = {}
	};

	auto texel = [](const Texture2D& t) { return float2{ 1.f / (float)t.desc.Width, 1.f / (float)t.desc.Height }; };

	{
		PostProcessingRaster::RasterPass pass(globals::d3d::context);
		BindCommon(lensCB->CB());

		auto draw = [&](ID3D11PixelShader* ps, Texture2D& target, float2 view, const D3D11_TEXTURE2D_DESC& frameDesc, float4 passParams,
						std::initializer_list<ID3D11ShaderResourceView*> srvs) {
			UpdateFrameCB(frameDesc, depthSRV, &mainDesc);
			cb.Pass = passParams;
			lensCB->Update(cb);
			FullscreenPass(pass, ps, target.rtv.get(), view.x, view.y, srvs);
		};
		auto levelView = [&](const Texture2D& t) { return DynamicSize(t.desc); };

		// metering: 32x32 blocks of the visible area, then the scene log-average
		draw(meterBlocksPS.get(), *texMeterBlocks, { 32.f, 32.f }, mainDesc, {}, { inout_tex.srv });
		draw(meterGlobalPS.get(), *texMeterAvg, { 1.f, 1.f }, mainDesc, {}, { nullptr, nullptr, texMeterBlocks->srv.get() });

		// prefilter full res -> level 0
		{
			const float2 mainTexel{ 1.f / (float)mainDesc.Width, 1.f / (float)mainDesc.Height };
			draw(prefilterPS.get(), *texLevels[0], levelView(*texLevels[0]), texLevels[0]->desc, { mainTexel.x, mainTexel.y, 0.f, 0.f },
				{ inout_tex.srv, nullptr, texMeterAvg->srv.get(), nullptr, nullptr, nullptr, nullptr, depthSRV });
		}

		// downsample chain
		for (size_t i = 1; i < kLevels; ++i) {
			const float2 t = texel(*texLevels[i - 1]);
			draw(downsamplePS.get(), *texLevels[i], levelView(*texLevels[i]), texLevels[i]->desc, { t.x, t.y, 0.f, 0.f },
				{ texLevels[i - 1]->srv.get() });
		}

		// upsample + weighted combine: (L4 raw + L3) -> S3, then (S3 + L2) -> S2 ... -> S0
		for (int i = (int)kLevels - 2; i >= 0; --i) {
			const bool first = i == (int)kLevels - 2;
			Texture2D& smallLevel = first ? *texLevels[i + 1] : *texSums[i + 1];
			const float2 t = texel(smallLevel);
			draw(upsamplePS.get(), *texSums[i], levelView(*texSums[i]), texSums[i]->desc,
				{ t.x, t.y, first ? (float)(i + 1) : -1.f, (float)i },
				{ smallLevel.srv.get(), texLevels[i]->srv.get() });
		}

		// composite onto the scene
		draw(compositePS.get(), *output, DynamicSize(mainDesc), mainDesc, {},
			{ inout_tex.srv, nullptr, nullptr, texSums[0]->srv.get() });

		UnbindCommon();
	}

	inout_tex = { output->resource.get(), output->srv.get() };
	globals::profiler->EndPass();
}
