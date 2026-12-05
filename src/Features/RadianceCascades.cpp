#include "RadianceCascades.h"

#include "Globals.h"
#include "State.h"
#include "Utils/DebugSection.h"
#include "Utils/UI.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	RadianceCascades::Settings,
	Enabled,
	ExteriorResolution,
	CascadeCount)

#define I18N_KEY_PREFIX "feature.radiance_cascades."

void RadianceCascades::RestoreDefaultSettings()
{
	settings = {};
}

void RadianceCascades::LoadSettings(json& o_json)
{
	settings = o_json;
	ValidateSettings();
}

void RadianceCascades::SaveSettings(json& o_json)
{
	o_json = settings;
}

void RadianceCascades::ValidateSettings()
{
	settings.ExteriorResolution = std::clamp(settings.ExteriorResolution, (int)kExteriorHalf, (int)kExteriorResolutionCount - 1);
	settings.CascadeCount = std::clamp(settings.CascadeCount, 1, 6);
}

void RadianceCascades::DrawSettings()
{
	ImGui::Checkbox(T(TKEY("enabled"), "Enabled"), &settings.Enabled);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("enabled_tooltip"), "Experimental. Runs alongside Screen Space GI for comparison and does not yet light the scene."));

	ImGui::SeparatorText(T(TKEY("near_layer"), "Near Layer"));
	ImGui::SliderInt(T(TKEY("cascade_count"), "Cascades"), &settings.CascadeCount, 1, 6);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("cascade_count_tooltip"), "Each cascade reaches four times further than the last. Four covers about four metres."));

	ImGui::SeparatorText(T(TKEY("far_layer"), "Far Layer"));
	ImGui::RadioButton(T(TKEY("exterior_half"), "Half Resolution"), &settings.ExteriorResolution, kExteriorHalf);
	ImGui::SameLine();
	ImGui::RadioButton(T(TKEY("exterior_quarter"), "Quarter Resolution"), &settings.ExteriorResolution, kExteriorQuarter);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("exterior_resolution_tooltip"), "Outdoor radiance probes relative to Skylighting's grid. Quarter uses far less memory but blurs light across walls more."));

	ValidateSettings();
}

void RadianceCascades::DrawDebugSection()
{
	Util::DebugSection section;
	if (!section)
		return;

	ImGui::Text(T(TKEY("output_size"), "Near output: %u x %u"), outputSize[0], outputSize[1]);
	ImGui::Text("%s", nearCS ? T(TKEY("shader_ok"), "Near shader: compiled") : T(TKEY("shader_missing"), "Near shader: failed to compile"));

	static float debugRescale = .3f;
	ImGui::SliderFloat(T(TKEY("view_resize"), "View Resize"), &debugRescale, 0.f, 1.f);
	BUFFER_VIEWER_NODE(texIrradianceAO, debugRescale)
}

void RadianceCascades::SetupResources()
{
	perFrameCB = eastl::make_unique<ConstantBuffer>(ConstantBufferDesc<PerFrameCB>(), "RadianceCascades::PerFrame");

	auto renderer = globals::game::renderer;
	D3D11_TEXTURE2D_DESC mainDesc{};
	renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kMAIN].texture->GetDesc(&mainDesc);

	outputSize[0] = std::max(1u, mainDesc.Width / 2);
	outputSize[1] = std::max(1u, mainDesc.Height / 2);

	D3D11_TEXTURE2D_DESC texDesc = {
		.Width = outputSize[0],
		.Height = outputSize[1],
		.MipLevels = 1,
		.ArraySize = 1,
		.Format = DXGI_FORMAT_R16G16B16A16_FLOAT,
		.SampleDesc = { 1, 0 },
		.Usage = D3D11_USAGE_DEFAULT,
		.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS,
	};
	D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {
		.Format = texDesc.Format,
		.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D,
		.Texture2D = { .MostDetailedMip = 0, .MipLevels = 1 }
	};
	D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc = {
		.Format = texDesc.Format,
		.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D,
		.Texture2D = { .MipSlice = 0 }
	};
	texIrradianceAO = eastl::make_unique<Texture2D>(texDesc, "RadianceCascades::IrradianceAO");
	texIrradianceAO->CreateSRV(srvDesc);
	texIrradianceAO->CreateUAV(uavDesc);

	CompileShaders();
}

void RadianceCascades::ClearShaderCache()
{
	nearCS = nullptr;
	CompileShaders();
}

void RadianceCascades::CompileShaders()
{
	nearCS = nullptr;
	if (auto raw = reinterpret_cast<ID3D11ComputeShader*>(Util::CompileShader(L"Data\\Shaders\\RadianceCascades\\NearCS.hlsl", {}, "cs_5_0")))
		nearCS.attach(raw);
	if (!nearCS)
		logger::warn("[RadianceCascades] Near layer shader failed to compile; the feature stays inactive.");
}

ID3D11ShaderResourceView* RadianceCascades::GetOutputSRV() const
{
	return (loaded && settings.Enabled && nearCS && texIrradianceAO) ? texIrradianceAO->srv.get() : nullptr;
}

void RadianceCascades::Draw()
{
	if (!settings.Enabled || !nearCS || !texIrradianceAO)
		return;

	ZoneScoped;
	TracyD3D11Zone(globals::state->tracyCtx, "RadianceCascades");

	auto context = globals::d3d::context;

	PerFrameCB cb{ { outputSize[0], outputSize[1] }, (uint)settings.CascadeCount, 0 };
	perFrameCB->Update(&cb, sizeof(cb));

	ID3D11Buffer* cbs[] = { perFrameCB->CB() };
	ID3D11UnorderedAccessView* uavs[] = { texIrradianceAO->uav.get() };

	context->CSSetConstantBuffers(0, 1, cbs);
	context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
	context->CSSetShader(nearCS.get(), nullptr, 0);
	context->Dispatch((outputSize[0] + 7) / 8, (outputSize[1] + 7) / 8, 1);

	ID3D11Buffer* nullCB[] = { nullptr };
	ID3D11UnorderedAccessView* nullUAV[] = { nullptr };
	context->CSSetConstantBuffers(0, 1, nullCB);
	context->CSSetUnorderedAccessViews(0, 1, nullUAV, nullptr);
	context->CSSetShader(nullptr, nullptr, 0);
}

#undef I18N_KEY_PREFIX
