#include "RadianceReflections.h"

#include "Deferred.h"
#include "Features/ScreenSpaceReflections.h"
#include "Globals.h"
#include "Profiler.h"
#include "State.h"
#include "Utils/DebugSection.h"
#include "Utils/Game.h"
#include "Utils/UI.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	RadianceReflections::Settings,
	Enabled,
	MaxDistance,
	StepCount,
	Thickness,
	RoughnessCutoff,
	EdgeFade,
	Strength,
	Occlusion,
	Temporal,
	SpatialPasses)

namespace
{
	/// Times one stage as its own row in the CS profiler (passes there do not nest).
	struct ProfilePass
	{
		explicit ProfilePass(std::string_view name) { globals::profiler->BeginPass(name); }
		~ProfilePass() { globals::profiler->EndPass(); }
		ProfilePass(const ProfilePass&) = delete;
		ProfilePass& operator=(const ProfilePass&) = delete;
	};
}

#define I18N_KEY_PREFIX "feature.radiance_reflections."

void RadianceReflections::RestoreDefaultSettings()
{
	settings = {};
}

void RadianceReflections::LoadSettings(json& o_json)
{
	settings = o_json;
	ValidateSettings();
}

void RadianceReflections::SaveSettings(json& o_json)
{
	o_json = settings;
}

void RadianceReflections::ValidateSettings()
{
	settings.MaxDistance = std::clamp(settings.MaxDistance, 50.0f, 10000.0f);
	settings.StepCount = std::clamp(settings.StepCount, 4, 64);
	settings.Thickness = std::clamp(settings.Thickness, 1.0f, 500.0f);
	settings.RoughnessCutoff = std::clamp(settings.RoughnessCutoff, 0.05f, 1.0f);
	settings.EdgeFade = std::clamp(settings.EdgeFade, 0.01f, 0.5f);
	settings.Strength = std::clamp(settings.Strength, 0.0f, 4.0f);
	settings.Occlusion = std::clamp(settings.Occlusion, 0.0f, 1.0f);
	settings.Temporal = std::clamp(settings.Temporal, 0.0f, 0.95f);
	settings.SpatialPasses = std::clamp(settings.SpatialPasses, 0, kMaxSpatialPasses);
}

void RadianceReflections::DrawSettings()
{
	ImGui::Checkbox(T(TKEY("enabled"), "Enabled"), &settings.Enabled);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("enabled_tooltip"), "Experimental low-cost reflections."));
	if (settings.Enabled && !Reflects() && ShadersReady())
		ImGui::TextColored(ImGui::GetStyle().Colors[ImGuiCol_PlotHistogram], "%s", T(TKEY("ssr_on"), "Not reflecting: turn off Screen Space Reflections, which provides its own reflections."));

	ImGui::SliderFloat(T(TKEY("max_distance"), "Ray Length"), &settings.MaxDistance, 50.0f, 10000.0f, "%.0f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("max_distance_tooltip"), "Longest reflection ray, in game units. Longer reaches distant objects but spreads the samples thinner."));
	ImGui::SliderInt(T(TKEY("step_count"), "Steps"), &settings.StepCount, 4, 64);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("step_count_tooltip"), "Depth samples per ray. The main cost control."));
	ImGui::SliderFloat(T(TKEY("thickness"), "Thickness"), &settings.Thickness, 1.0f, 500.0f, "%.0f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("thickness_tooltip"), "How deep surfaces on screen are assumed to be, in game units. Higher catches more hits but can reflect through thin objects."));
	ImGui::SliderFloat(T(TKEY("roughness_cutoff"), "Roughness Cutoff"), &settings.RoughnessCutoff, 0.05f, 1.0f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("roughness_cutoff_tooltip"), "Surfaces rougher than this keep cubemap reflections. Lower is cheaper."));
	ImGui::SliderFloat(T(TKEY("edge_fade"), "Edge Fade"), &settings.EdgeFade, 0.01f, 0.5f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("edge_fade_tooltip"), "How far from the screen borders reflections fade into the cubemap."));
	ImGui::SliderFloat(T(TKEY("strength"), "Strength"), &settings.Strength, 0.0f, 4.0f, "%.2f");
	ImGui::SliderFloat(T(TKEY("occlusion"), "Occlusion"), &settings.Occlusion, 0.0f, 1.0f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("occlusion_tooltip"), "Darkens cubemap reflections where rays run into the back of an object, so they do not shine through walls or from under furniture."));

	ImGui::SeparatorText(T(TKEY("denoiser"), "Denoiser"));
	ImGui::SliderFloat(T(TKEY("temporal"), "Temporal Smoothing"), &settings.Temporal, 0.0f, 0.95f, "%.2f");
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("temporal_tooltip"), "How much of the previous frame is kept. Higher is smoother and lets fewer Steps look clean, but trails more in motion; 0 turns it off."));
	ImGui::SliderInt(T(TKEY("spatial_passes"), "Spatial Passes"), &settings.SpatialPasses, 0, kMaxSpatialPasses);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::Text("%s", T(TKEY("spatial_passes_tooltip"), "Edge-aware blur passes, each twice as wide as the last. Mirror-like surfaces stay sharp; rougher ones are smoothed more."));

	ValidateSettings();
}

void RadianceReflections::DrawDebugSection()
{
	Util::DebugSection section;
	if (!section)
		return;

	ImGui::Text(T(TKEY("output_size"), "Trace resolution: %u x %u"), outputSize[0], outputSize[1]);
	ImGui::Text("%s", ShadersReady() ? T(TKEY("shader_ok"), "Shaders: compiled") : T(TKEY("shader_missing"), "Shaders: failed to compile"));

	static float debugRescale = .3f;
	ImGui::SliderFloat(T(TKEY("view_resize"), "View Resize"), &debugRescale, 0.f, 1.f);
	BUFFER_VIEWER_NODE(texReflection, debugRescale)
	BUFFER_VIEWER_NODE(texHistory[current ^ 1], debugRescale)
	BUFFER_VIEWER_NODE(texPacked, debugRescale)
	BUFFER_VIEWER_NODE(texRadiance, debugRescale)
}

void RadianceReflections::SetupResources()
{
	auto device = globals::d3d::device;
	passCB = eastl::make_unique<ConstantBuffer>(ConstantBufferDesc<PassCB>(), "RadianceReflections::PassCB");

	D3D11_TEXTURE2D_DESC mainDesc{};
	globals::game::renderer->GetRuntimeData().renderTargets[RE::RENDER_TARGETS::kMAIN].texture->GetDesc(&mainDesc);
	outputSize[0] = std::max(1u, mainDesc.Width / 2);
	outputSize[1] = std::max(1u, mainDesc.Height / 2);

	auto makeTex = [&](uint w, uint h, DXGI_FORMAT fmt, uint mips, const char* name, bool rt = false) {
		D3D11_TEXTURE2D_DESC desc = {
			.Width = w,
			.Height = h,
			.MipLevels = mips,
			.ArraySize = 1,
			.Format = fmt,
			.SampleDesc = { 1, 0 },
			.Usage = D3D11_USAGE_DEFAULT,
			.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | (rt ? D3D11_BIND_RENDER_TARGET : 0u),
			.MiscFlags = rt ? (UINT)D3D11_RESOURCE_MISC_GENERATE_MIPS : 0u,
		};
		auto tex = eastl::make_unique<Texture2D>(desc, name);
		D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {
			.Format = fmt,
			.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D,
			.Texture2D = { .MostDetailedMip = 0, .MipLevels = mips }
		};
		tex->CreateSRV(srvDesc);
		if (!rt) {
			D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc = {
				.Format = fmt,
				.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D,
				.Texture2D = { .MipSlice = 0 }
			};
			tex->CreateUAV(uavDesc);
		}
		return tex;
	};

	texDepth[0] = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R32_FLOAT, 1, "RadianceReflections::DepthA");
	texDepth[1] = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R32_FLOAT, 1, "RadianceReflections::DepthB");
	texHistory[0] = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::HistoryA");
	texHistory[1] = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::HistoryB");
	texFiltered[0] = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::FilteredA");
	texFiltered[1] = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::FilteredB");
	texNormalRough = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::NormalRough");
	texReflection = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::Reflection");
	texPacked = makeTex(mainDesc.Width, mainDesc.Height, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, "RadianceReflections::Packed");

	// Radiance keeps its render-target binding for the GenerateMips fallback; per-mip views feed the downsample.
	texRadiance = makeTex(outputSize[0], outputSize[1], DXGI_FORMAT_R16G16B16A16_FLOAT, kRadianceMips, "RadianceReflections::Radiance", true);
	for (uint mip = 0; mip < kRadianceMips; ++mip) {
		D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc = {
			.Format = DXGI_FORMAT_R16G16B16A16_FLOAT,
			.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D,
			.Texture2D = { .MipSlice = mip }
		};
		D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {
			.Format = DXGI_FORMAT_R16G16B16A16_FLOAT,
			.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D,
			.Texture2D = { .MostDetailedMip = mip, .MipLevels = 1 }
		};
		uavRadianceMips[mip] = nullptr;
		srvRadianceMips[mip] = nullptr;
		DX::ThrowIfFailed(device->CreateUnorderedAccessView(texRadiance->resource.get(), &uavDesc, uavRadianceMips[mip].put()));
		DX::ThrowIfFailed(device->CreateShaderResourceView(texRadiance->resource.get(), &srvDesc, srvRadianceMips[mip].put()));
		const std::string viewName = std::format("RadianceReflections::Radiance mip{}", mip);
		Util::SetResourceName(uavRadianceMips[mip].get(), (viewName + " UAV").c_str());
		Util::SetResourceName(srvRadianceMips[mip].get(), (viewName + " SRV").c_str());
	}

	D3D11_SAMPLER_DESC samplerDesc = {
		.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT,
		.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP,
		.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP,
		.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP,
		.MaxAnisotropy = 1,
		.MinLOD = 0,
		.MaxLOD = D3D11_FLOAT32_MAX
	};
	DX::ThrowIfFailed(device->CreateSamplerState(&samplerDesc, pointSampler.put()));
	Util::SetResourceName(pointSampler.get(), "RadianceReflections::PointSampler");
	samplerDesc.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
	DX::ThrowIfFailed(device->CreateSamplerState(&samplerDesc, linearSampler.put()));
	Util::SetResourceName(linearSampler.get(), "RadianceReflections::LinearSampler");

	CompileShaders();
}

void RadianceReflections::ClearShaderCache()
{
	CompileShaders();
}

void RadianceReflections::CompileShaders()
{
	auto compile = [](const wchar_t* path) {
		winrt::com_ptr<ID3D11ComputeShader> cs;
		if (auto raw = reinterpret_cast<ID3D11ComputeShader*>(Util::CompileShader(path, {}, "cs_5_0")))
			cs.attach(raw);
		return cs;
	};
	prepCS = compile(L"Data\\Shaders\\RadianceReflections\\PrepCS.hlsl");
	traceCS = compile(L"Data\\Shaders\\RadianceReflections\\TraceCS.hlsl");
	temporalCS = compile(L"Data\\Shaders\\RadianceReflections\\TemporalCS.hlsl");
	spatialCS = compile(L"Data\\Shaders\\RadianceReflections\\SpatialCS.hlsl");
	packCS = compile(L"Data\\Shaders\\RadianceReflections\\PackCS.hlsl");
	if (!ShadersReady())
		logger::warn("[RadianceReflections] A shader failed to compile; the feature stays inactive.");
}

void RadianceReflections::BuildRadianceMips()
{
	auto context = globals::d3d::context;
	if (!downsampleCS) {
		context->GenerateMips(texRadiance->srv.get());
		return;
	}
	// Expects the linear clamp sampler at s1, as Draw binds it.
	context->CSSetShader(downsampleCS.get(), nullptr, 0);
	ID3D11ShaderResourceView* nullSRV = nullptr;
	ID3D11UnorderedAccessView* nullUAV = nullptr;
	for (uint mip = 1; mip < kRadianceMips; ++mip) {
		const uint w = std::max(1u, (uint)texRadiance->desc.Width >> mip);
		const uint h = std::max(1u, (uint)texRadiance->desc.Height >> mip);
		ID3D11ShaderResourceView* source = srvRadianceMips[mip - 1].get();
		ID3D11UnorderedAccessView* output = uavRadianceMips[mip].get();
		context->CSSetShaderResources(0, 1, &source);
		context->CSSetUnorderedAccessViews(0, 1, &output, nullptr);
		context->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
		context->CSSetUnorderedAccessViews(0, 1, &nullUAV, nullptr);
		context->CSSetShaderResources(0, 1, &nullSRV);
	}
}

bool RadianceReflections::Reflects() const
{
	const auto& ssr = globals::features::screenSpaceReflections;
	return loaded && settings.Enabled && ShadersReady() && !(ssr.loaded && ssr.settings.Enabled);
}

ID3D11ShaderResourceView* RadianceReflections::GetCompositeSRV() const
{
	return packedReady ? texPacked->srv.get() : nullptr;
}

void RadianceReflections::Draw()
{
	packedReady = false;
	if (!Reflects() || globals::state->isMapMenuOpen) {
		hasHistory = false;
		return;
	}
	if (globals::state->ShouldResetHistory())
		hasHistory = false;

	ZoneScoped;
	TracyD3D11Zone(globals::state->tracyCtx, "RadianceReflections");

	auto context = globals::d3d::context;
	auto rts = globals::game::renderer->GetRuntimeData().renderTargets;

	// Dynamic resolution: the engine draws into the top-left of its targets.
	const float2 fullSize{ (float)globals::game::graphicsState->screenWidth, (float)globals::game::graphicsState->screenHeight };
	const float2 fullDyn = Util::ConvertToDynamic(fullSize, true);
	const float2 halfDyn = Util::ConvertToDynamic(float2{ (float)outputSize[0], (float)outputSize[1] }, true);
	const uint workW = std::max(1u, (uint)halfDyn.x);
	const uint workH = std::max(1u, (uint)halfDyn.y);

	const auto& projMat = globals::game::frameBufferCached.GetCameraProj();

	PassCB cb{};
	cb.NDCToViewMul[0] = 2.0f / projMat(0, 0);
	cb.NDCToViewMul[1] = -2.0f / projMat(1, 1);
	cb.NDCToViewAdd[0] = -1.0f / projMat(0, 0);
	cb.NDCToViewAdd[1] = 1.0f / projMat(1, 1);
	cb.WorkSize[0] = workW;
	cb.WorkSize[1] = workH;
	cb.RcpWorkSize[0] = 1.0f / workW;
	cb.RcpWorkSize[1] = 1.0f / workH;
	cb.FullUVScale[0] = fullDyn.x / fullSize.x;
	cb.FullUVScale[1] = fullDyn.y / fullSize.y;
	cb.RcpTextureSize[0] = 1.0f / outputSize[0];
	cb.RcpTextureSize[1] = 1.0f / outputSize[1];
	cb.MaxDistance = settings.MaxDistance;
	cb.StepCount = (uint)settings.StepCount;
	cb.Thickness = settings.Thickness;
	cb.RoughnessCutoff = settings.RoughnessCutoff;
	cb.EdgeFade = settings.EdgeFade;
	cb.Strength = settings.Strength;
	cb.OcclusionStrength = settings.Occlusion;
	cb.HistoryWeight = hasHistory ? settings.Temporal : 0.0f;
	cb.FrameIndex = globals::state->frameCount;
	cb.SpatialStep = 1;
	passCB->Update(&cb, sizeof(cb));

	auto* depth = texDepth[current].get();
	auto* prevDepth = texDepth[current ^ 1].get();

	ID3D11Buffer* cbs[] = { passCB->CB() };
	ID3D11SamplerState* samplers[] = { pointSampler.get(), linearSampler.get() };
	auto* sharedData = globals::state->sharedDataCB->CB();
	context->CSSetConstantBuffers(1, 1, cbs);
	context->CSSetConstantBuffers(5, 1, &sharedData);
	context->CSSetSamplers(0, 2, samplers);

	ID3D11ShaderResourceView* nullSRVs[5] = {};
	ID3D11UnorderedAccessView* nullUAVs[3] = {};
	auto unbind = [&]() {
		context->CSSetShaderResources(0, 5, nullSRVs);
		context->CSSetUnorderedAccessViews(0, 3, nullUAVs, nullptr);
	};

	// Prep: half-resolution depth, normal, roughness and radiance, then the radiance mips.
	{
		TracyD3D11Zone(globals::state->tracyCtx, "RadianceReflections - Prep");
		ProfilePass profilePass("RadianceReflections::Prep");
		ID3D11ShaderResourceView* srvs[] = {
			Util::GetCurrentSceneDepthSRV(),
			rts[NORMALROUGHNESS].SRV,
			rts[globals::deferred->forwardRenderTargets[0]].SRV,
		};
		ID3D11UnorderedAccessView* uavs[] = { depth->uav.get(), texNormalRough->uav.get(), uavRadianceMips[0].get() };
		context->CSSetShaderResources(0, 3, srvs);
		context->CSSetUnorderedAccessViews(0, 3, uavs, nullptr);
		// Under dynamic resolution only the top-left WorkSize region is written; clear the rest so
		// its stale contents never reach the mip chain.
		if (workW < outputSize[0] || workH < outputSize[1]) {
			const float zero[4] = {};
			context->ClearUnorderedAccessViewFloat(uavRadianceMips[0].get(), zero);
		}
		context->CSSetShader(prepCS.get(), nullptr, 0);
		context->Dispatch((workW + 7) / 8, (workH + 7) / 8, 1);
		unbind();
		BuildRadianceMips();
	}

	// Trace one ray per work pixel.
	{
		TracyD3D11Zone(globals::state->tracyCtx, "RadianceReflections - Trace");
		ProfilePass profilePass("RadianceReflections::Trace");
		ID3D11ShaderResourceView* srvs[] = { depth->srv.get(), texNormalRough->srv.get(), texRadiance->srv.get() };
		ID3D11UnorderedAccessView* uavs[] = { texReflection->uav.get() };
		context->CSSetShaderResources(0, 3, srvs);
		context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
		context->CSSetShader(traceCS.get(), nullptr, 0);
		context->Dispatch((workW + 7) / 8, (workH + 7) / 8, 1);
		unbind();
	}

	// Denoise: temporal accumulation, then edge-aware a-trous passes with doubling steps.
	Texture2D* result = texReflection.get();
	if (settings.Temporal > 0.0f) {
		TracyD3D11Zone(globals::state->tracyCtx, "RadianceReflections - Temporal");
		ProfilePass profilePass("RadianceReflections::Temporal");
		auto* history = texHistory[current].get();
		ID3D11ShaderResourceView* srvs[] = {
			texReflection->srv.get(), texHistory[current ^ 1]->srv.get(), rts[RE::RENDER_TARGETS::kMOTION_VECTOR].SRV, depth->srv.get(), prevDepth->srv.get()
		};
		ID3D11UnorderedAccessView* uavs[] = { history->uav.get() };
		context->CSSetShaderResources(0, 5, srvs);
		context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
		context->CSSetShader(temporalCS.get(), nullptr, 0);
		context->Dispatch((workW + 7) / 8, (workH + 7) / 8, 1);
		unbind();
		result = history;
		hasHistory = true;
	} else
		hasHistory = false;

	if (settings.SpatialPasses > 0) {
		TracyD3D11Zone(globals::state->tracyCtx, "RadianceReflections - Spatial");
		ProfilePass profilePass("RadianceReflections::Spatial");
		context->CSSetShader(spatialCS.get(), nullptr, 0);
		for (int pass = 0; pass < settings.SpatialPasses; ++pass) {
			cb.SpatialStep = 1u << pass;
			passCB->Update(&cb, sizeof(cb));
			auto* target = texFiltered[pass & 1].get();
			ID3D11ShaderResourceView* srvs[] = { result->srv.get(), depth->srv.get(), texNormalRough->srv.get() };
			ID3D11UnorderedAccessView* uavs[] = { target->uav.get() };
			context->CSSetShaderResources(0, 3, srvs);
			context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
			context->Dispatch((workW + 7) / 8, (workH + 7) / 8, 1);
			unbind();
			result = target;
		}
	}

	// Upsample to full resolution for the deferred composite.
	{
		TracyD3D11Zone(globals::state->tracyCtx, "RadianceReflections - Pack");
		ProfilePass profilePass("RadianceReflections::Pack");
		ID3D11ShaderResourceView* srvs[] = { Util::GetCurrentSceneDepthSRV(), depth->srv.get(), result->srv.get(), texNormalRough->srv.get() };
		ID3D11UnorderedAccessView* uavs[] = { texPacked->uav.get() };
		context->CSSetShaderResources(0, 4, srvs);
		context->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
		context->CSSetShader(packCS.get(), nullptr, 0);
		context->Dispatch((workW * 2 + 7) / 8, (workH * 2 + 7) / 8, 1);
		unbind();
		packedReady = true;
	}

	current ^= 1;

	ID3D11Buffer* nullCB[] = { nullptr };
	ID3D11SamplerState* nullSamplers[2] = {};
	context->CSSetConstantBuffers(1, 1, nullCB);
	context->CSSetSamplers(0, 2, nullSamplers);
	context->CSSetShader(nullptr, nullptr, 0);
}

#undef I18N_KEY_PREFIX
