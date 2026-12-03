#include "Eyelids.h"

#include "Features/PostProcessing.h"
#include "Globals.h"
#include "I18n/I18n.h"
#include "RasterPass.h"
#include "ShaderCache.h"
#include "State.h"
#include "Util.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	Eyelids::Settings,
	Darkness,
	Softness,
	LashBlur,
	Speed)

namespace
{
	std::atomic<float> target{ 0.0f };
}

void Eyelids::SetTarget(float a_closure)
{
	target.store(std::isfinite(a_closure) ? std::clamp(a_closure, 0.0f, 1.0f) : 0.0f);
}

bool Eyelids::IsActive() const
{
	return enabled && (current > 0.001f || target.load() > 0.0f || preview > 0.0f);
}

void Eyelids::DrawSettings()
{
	ImGui::SliderFloat(T("feature.post_processing.eyelids.darkness", "Darkness"), &settings.Darkness, 0.f, 1.f, "%.2f");
	ImGui::SliderFloat(T("feature.post_processing.eyelids.softness", "Softness"), &settings.Softness, 0.05f, 1.f, "%.2f");
	ImGui::SliderFloat(T("feature.post_processing.eyelids.lash_blur", "Lash Blur"), &settings.LashBlur, 0.f, 16.f, "%.1f px");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.eyelids.lash_blur_tooltip", "How much the lashes soften the view near the lid, in pixels at 1080p."));
	ImGui::SliderFloat(T("feature.post_processing.eyelids.speed", "Speed"), &settings.Speed, 0.2f, 6.f, "%.1f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.eyelids.speed_tooltip", "How fast the lids open and close. Lower is drowsier."));
	ImGui::SliderFloat(T("feature.post_processing.eyelids.preview", "Preview"), &preview, 0.f, 1.f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextUnformatted(T("feature.post_processing.eyelids.preview_tooltip", "Not saved. Closes the lids to preview them; mods set this in play."));
	ImGui::Text("%s %.2f", T("feature.post_processing.eyelids.current", "Current:"), current);
}

void Eyelids::RestoreDefaultSettings()
{
	settings = {};
}

void Eyelids::LoadSettings(json& o_json)
{
	settings = o_json;
}

void Eyelids::SaveSettings(json& o_json)
{
	o_json = settings;
}

void Eyelids::SetupResources()
{
	eyelidsCB = eastl::make_unique<ConstantBuffer>(ConstantBufferDesc<EyelidsCB>(), "Eyelids::Constants");
	CompileRasterShaders();
}

void Eyelids::ClearShaderCache()
{
	BumpShaderGeneration();
	{
		std::lock_guard lock(shaderMutex);
		if (eyelidsPS) {
			eyelidsPS->Release();
			eyelidsPS.detach();
		}
	}
	globals::shaderCache->InvalidateShaderSources();
	CompileRasterShaders();
}

void Eyelids::CompileRasterShaders()
{
	const std::vector<PixelShaderCompileInfo> shaderInfos = {
		{ &eyelidsPS, "eyelids.ps.hlsl" },
	};
	CompileRasterShadersAsync(L"Data\\Shaders\\PostProcessing\\Eyelids", {}, shaderInfos);
}

void Eyelids::Draw(TextureInfo& inout_tex)
{
	// ease toward what was asked for, so a blink is a blink and not a cut
	const float goal = std::max(target.load(), preview);
	const float step = std::max(*globals::game::deltaTime, 0.0f) * std::max(settings.Speed, 0.05f);
	current += std::clamp(goal - current, -step, step);
	if (current <= 0.001f)
		return;

	if (!owner || !owner->GetFullscreenVS())
		return;
	if (!AllShadersReady({ &eyelidsPS }))
		return;
	auto* texOutput = owner->GetColorTarget(inout_tex.tex);
	if (!texOutput)
		return;

	globals::profiler->BeginPass("PostProcessing::Eyelids");
	auto context = globals::d3d::context;

	float2 res = { (float)texOutput->desc.Width, (float)texOutput->desc.Height };
	res = Util::ConvertToDynamic(res);
	const EyelidsCB data = {
		.Closure = current,
		.Darkness = settings.Darkness,
		.Softness = settings.Softness,
		.LashBlur = settings.LashBlur * res.y / 1080.0f,
		.RcpDynRes = float2(1.f) / res,
		.AspectRatio = res.x / res.y,
	};
	eyelidsCB->Update(data);

	{
		PostProcessingRaster::RasterPass pass(context);
		ID3D11ShaderResourceView* srv = inout_tex.srv;
		ID3D11Buffer* cb = eyelidsCB->CB();
		context->PSSetConstantBuffers(1, 1, &cb);
		context->PSSetShaderResources(0, 1, &srv);
		pass.SetTargets({ texOutput->rtv.get() }, res.x, res.y);
		pass.SetShaders(owner->GetFullscreenVS(), eyelidsPS.get());
		pass.Draw();
		srv = nullptr;
		cb = nullptr;
		context->PSSetShaderResources(0, 1, &srv);
		context->PSSetConstantBuffers(1, 1, &cb);
	}

	inout_tex = { texOutput->resource.get(), texOutput->srv.get() };
	globals::profiler->EndPass();
}

// C interface for SKSE plugins: GetProcAddress on this DLL. Safe to call from any thread.

extern "C" __declspec(dllexport) uint32_t BottledShaders_EyelidsAPIVersion()
{
	return 1;
}

/// Closure 0 (open) to 1 (shut); the lids ease toward it at the user's speed setting.
extern "C" __declspec(dllexport) void BottledShaders_SetEyelids(float a_closure)
{
	Eyelids::SetTarget(a_closure);
}
