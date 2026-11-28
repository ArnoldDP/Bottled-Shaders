#pragma once

#include "ArnoldEffect.h"

#include <array>

/// Diffusion mist + halation from PENIS ENB enblens.fx, added to the HDR scene
/// before tonemapping.
struct SoftLens : public ArnoldEffect
{
	virtual inline std::string GetType() const override { return "Soft Lens"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.soft_lens.name", "Soft Lens (Mist + Halation)"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.soft_lens.description", "Pro-Mist style diffusion and film halation computed on the HDR scene and added as light. Ported from PENIS ENB."); }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }

	static constexpr size_t kLevels = 5;

	struct Settings
	{
		/// ENB [LENS] Amount from enbseries.ini, which multiplied the whole lens term.
		float LensAmount = 0.5f;

		bool MistEnable = true;
		ToDValue MistIntensity{ 0.055f, 0.49f, 0.26f };
		float MistRadius = 0.425f;
		float3 MistTint{ 1.f, 1.f, 1.f };
		float MistSkyMask = 0.25f;
		float MistSkyCutoff = 600.f;

		bool HalationEnable = true;
		ToDValue HalationIntensity{ 0.165f, 2.0f, 0.5f };
		float HalationThreshold = 3.f;
		float HalationCap = 4.f;
		float HalationRadius = 0.6f;
		float3 HalationTint{ 1.f, 0.4f, 0.15f };
	} settings;

	struct alignas(16) SoftLensCB
	{
		float4 Mist;
		float4 MistTint;
		float4 Halation;
		float4 HaloTint;
		float4 Pass;
	};
	std::unique_ptr<ConstantBuffer> lensCB = nullptr;

	std::unique_ptr<Texture2D> texMeterBlocks = nullptr;
	std::unique_ptr<Texture2D> texMeterAvg = nullptr;
	std::array<std::unique_ptr<Texture2D>, kLevels> texLevels{};
	std::array<std::unique_ptr<Texture2D>, kLevels - 1> texSums{};

	winrt::com_ptr<ID3D11PixelShader> meterBlocksPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> meterGlobalPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> prefilterPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> downsamplePS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> upsamplePS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> compositePS = nullptr;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	void CompileRasterShaders();
	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json&) override;
	virtual void SaveSettings(json&) override;
	virtual void DrawSettings() override;
	virtual void Draw(TextureInfo&) override;
};
