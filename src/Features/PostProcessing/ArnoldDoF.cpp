#include "ArnoldDoF.h"

#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

#include <numbers>

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	ArnoldDoF::Settings,
	Mode,
	Autofocus,
	FocusTime,
	ProtectPlane,
	ProtectDepth,
	DebugView,
	ShapePreviewSize,
	FocalLength,
	FNumber,
	DepthScale,
	FocusDistance,
	FarBlur,
	Blades,
	Roundness,
	Rotation,
	PerspectiveShift,
	BokehThreshold,
	HighlightSize)

void ArnoldDoF::DrawSettings()
{
	const char* modes[] = { T("feature.post_processing.arnold_dof.simple", "Simple (box blur)"), T("feature.post_processing.arnold_dof.cinematic", "Cinematic (lens blur)") };
	ImGui::Combo(T("feature.post_processing.arnold_dof.mode", "Technique"), &settings.Mode, modes, 2);

	ImGui::SeparatorText(T("feature.post_processing.arnold_dof.focus", "Focus"));
	ImGui::Checkbox(T("feature.post_processing.arnold_dof.autofocus", "Autofocus"), &settings.Autofocus);
	if (settings.Autofocus)
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.focus_time", "Transition Time"), &settings.FocusTime, 0.01f, 5.f, "%.2f s");
	else
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.focus_distance", "Focus Distance"), &settings.FocusDistance, 0.2f, 500.f, "%.1f");
	ImGui::Checkbox(T("feature.post_processing.arnold_dof.protect", "Protect Near Plane"), &settings.ProtectPlane);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.arnold_dof.protect_tooltip", "Everything nearer than this depth stays sharp: first-person hands and weapon, or the third-person character if pushed out far enough."));
	if (settings.ProtectPlane)
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.protect_depth", "Protection Plane"), &settings.ProtectDepth, 0.f, 1.f, "%.3f");

	ImGui::SeparatorText(T("feature.post_processing.arnold_dof.lens", "Lens"));
	ImGui::SliderFloat(T("feature.post_processing.arnold_dof.focal_length", "Focal Length"), &settings.FocalLength, 10.f, 200.f, "%.0f mm");
	ImGui::SliderFloat(T("feature.post_processing.arnold_dof.f_number", "F-Number"), &settings.FNumber, 1.f, 22.f, "f/%.1f");
	ImGui::SliderFloat(T("feature.post_processing.arnold_dof.depth_scale", "Depth Scale"), &settings.DepthScale, 0.1f, 10.f, "%.3f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.arnold_dof.depth_scale_tooltip", "Scales the converted depth distance into meters (higher = bigger world, more blur for the same lens)."));
	ImGui::SliderFloat(T("feature.post_processing.arnold_dof.far_blur", "Far Blur Multiplier"), &settings.FarBlur, 0.f, 4.f, "%.2f");

	if (settings.Mode == static_cast<int>(Technique::Cinematic)) {
		ImGui::SeparatorText(T("feature.post_processing.arnold_dof.aperture", "Aperture"));
		ImGui::SliderInt(T("feature.post_processing.arnold_dof.blades", "Blade Count"), &settings.Blades, 3, 12);
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.roundness", "Roundness"), &settings.Roundness, 0.f, 1.f, "%.3f");
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.rotation", "Rotation"), &settings.Rotation, 0.f, 360.f, "%.0f deg");
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.perspective_shift", "Perspective Shift"), &settings.PerspectiveShift, -0.25f, 0.25f, "%.3f");
	}

	ImGui::SeparatorText(T("feature.post_processing.arnold_dof.bokeh", "Bokeh"));
	ImGui::SliderFloat(T("feature.post_processing.arnold_dof.bokeh_threshold", "Highlight Threshold"), &settings.BokehThreshold, 0.f, 4.f, "%.2f");
	ImGui::SliderFloat(T("feature.post_processing.arnold_dof.highlight_size", "Highlight Size"), &settings.HighlightSize, 1.f, 3.f, "%.2f");

	ImGui::SeparatorText(T("feature.post_processing.arnold_dof.debug", "Debug"));
	ImGui::Checkbox(T("feature.post_processing.arnold_dof.debug_view", "Debug View (red = protected, green = in focus)"), &settings.DebugView);
	if (settings.DebugView)
		ImGui::SliderFloat(T("feature.post_processing.arnold_dof.shape_preview", "Shape Preview Size"), &settings.ShapePreviewSize, 64.f, 512.f, "%.0f");
}

void ArnoldDoF::RestoreDefaultSettings() { settings = {}; }
void ArnoldDoF::LoadSettings(json& o_json) { settings = o_json; }
void ArnoldDoF::SaveSettings(json& o_json) { o_json = settings; }

void ArnoldDoF::SetupResources()
{
	SetupCommonResources();
	dofCB = std::make_unique<ConstantBuffer>(ConstantBufferDesc<DoFCB>(), "ArnoldDoF::Constants");
	EnsureTarget(texFocusRaw, 1, 1, DXGI_FORMAT_R32_FLOAT, "ArnoldDoF::FocusRaw");
	EnsureTarget(texFocus[0], 1, 1, DXGI_FORMAT_R32_FLOAT, "ArnoldDoF::Focus0");
	EnsureTarget(texFocus[1], 1, 1, DXGI_FORMAT_R32_FLOAT, "ArnoldDoF::Focus1");
	CompileRasterShaders();
}

void ArnoldDoF::ClearShaderCache()
{
	ReleaseShaders({ &readFocusPS, &focusPS, &gatherPS, &gatherCompositePS, &boxHPS, &boxVCompositePS });
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void ArnoldDoF::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> infos = {
		{ &readFocusPS, "dof.ps.hlsl", {}, "PS_ReadFocus" },
		{ &focusPS, "dof.ps.hlsl", {}, "PS_Focus" },
		{ &gatherPS, "dof.ps.hlsl", {}, "PS_DOFLow" },
		{ &gatherCompositePS, "dof.ps.hlsl", {}, "PS_DOFComposite" },
		{ &boxHPS, "dof.ps.hlsl", {}, "PS_BoxH" },
		{ &boxVCompositePS, "dof.ps.hlsl", {}, "PS_BoxVComposite" },
	};
	CompileRasterShadersAsync(kShaderDir, {}, infos);
}

void ArnoldDoF::Draw(TextureInfo& inout_tex)
{
	if (!owner || !owner->GetFullscreenVS() || !inout_tex.tex)
		return;
	if (!AllShadersReady({ &readFocusPS, &focusPS, &gatherPS, &gatherCompositePS, &boxHPS, &boxVCompositePS }))
		return;
	auto* depthSRV = GetDepthSRV();
	if (!depthSRV)
		return;

	D3D11_TEXTURE2D_DESC desc;
	inout_tex.tex->GetDesc(&desc);
	auto* output = owner->GetColorTarget(inout_tex.tex, desc.Format);
	if (!output)
		return;
	EnsureTarget(texBlur, desc.Width, desc.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, "ArnoldDoF::Blur");

	auto state = globals::state;
	const bool resetHistory = lastFocusFrame == ~0u || state->frameCount != lastFocusFrame + 1 || state->ShouldResetHistory();
	lastFocusFrame = state->frameCount;

	globals::profiler->BeginPass("PostProcessing::ArnoldDOF");
	UpdateFrameCB(desc, depthSRV);
	dofCB->Update(DoFCB{
		.Lens = { settings.FocalLength, settings.FNumber, std::max(settings.DepthScale, 0.01f), settings.FocusDistance },
		.Lens2 = { settings.FarBlur, settings.Autofocus ? 1.f : 0.f, settings.FocusTime, settings.ProtectPlane ? settings.ProtectDepth : -1.f },
		.Aperture = { (float)settings.Blades, settings.Roundness, settings.Rotation * std::numbers::pi_v<float> / 180.f, settings.PerspectiveShift },
		.Bokeh = { settings.BokehThreshold, settings.HighlightSize, 1.f / std::max(state->preExposure, 1e-6f), settings.DebugView ? 1.f : 0.f },
		.Debug = { settings.ShapePreviewSize, resetHistory ? 1.f : 0.f, 0.f, 0.f } });

	auto& focusPrev = texFocus[focusIndex];
	auto& focusCur = texFocus[focusIndex ^ 1];
	focusIndex ^= 1;

	const float2 view = DynamicSize(desc);
	{
		PostProcessingRaster::RasterPass pass(globals::d3d::context);
		BindCommon(dofCB->CB());

		constexpr size_t kDepthSlot = 7;
		auto withDepth = [&](std::array<ID3D11ShaderResourceView*, 8> srvs) {
			srvs[kDepthSlot] = depthSRV;
			return srvs;
		};

		// focus: raw reading, then temporal smoothing against last frame
		{
			auto srvs = withDepth({});
			FullscreenPass(pass, readFocusPS.get(), texFocusRaw->rtv.get(), 1.f, 1.f,
				{ srvs[0], srvs[1], srvs[2], srvs[3], srvs[4], srvs[5], srvs[6], srvs[7] });
			srvs = withDepth({ nullptr, nullptr, texFocusRaw->srv.get(), focusPrev->srv.get() });
			FullscreenPass(pass, focusPS.get(), focusCur->rtv.get(), 1.f, 1.f,
				{ srvs[0], srvs[1], srvs[2], srvs[3], srvs[4], srvs[5], srvs[6], srvs[7] });
		}

		ID3D11PixelShader* blurPS = settings.Mode == static_cast<int>(Technique::Simple) ? boxHPS.get() : gatherPS.get();
		ID3D11PixelShader* compositePS = settings.Mode == static_cast<int>(Technique::Simple) ? boxVCompositePS.get() : gatherCompositePS.get();

		auto srvs = withDepth({ inout_tex.srv, nullptr, nullptr, nullptr, focusCur->srv.get() });
		FullscreenPass(pass, blurPS, texBlur->rtv.get(), view.x, view.y,
			{ srvs[0], srvs[1], srvs[2], srvs[3], srvs[4], srvs[5], srvs[6], srvs[7] });
		srvs = withDepth({ inout_tex.srv, texBlur->srv.get(), nullptr, nullptr, focusCur->srv.get() });
		FullscreenPass(pass, compositePS, output->rtv.get(), view.x, view.y,
			{ srvs[0], srvs[1], srvs[2], srvs[3], srvs[4], srvs[5], srvs[6], srvs[7] });

		UnbindCommon();
	}

	inout_tex = { output->resource.get(), output->srv.get() };
	globals::profiler->EndPass();
}
