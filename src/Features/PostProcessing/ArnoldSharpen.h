#pragma once

#include "ArnoldEffect.h"

/// Lens chromatic aberration, filmic anamorphic sharpen and CeeJay's LumaSharpen
/// from the PENIS ENB postpass, with the shared bloom / shadow / distance mask.
struct ArnoldSharpen : public ArnoldEffect
{
	virtual inline std::string GetType() const override { return "Penis Lens"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.arnold_sharpen.name", "Penis Lens"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.arnold_sharpen.description", "Chromatic aberration, anamorphic sharpening and LumaSharpen with bloom, shadow and distance masking. Ported from PENIS ENB."); }
	virtual inline bool DrawAfterColorGrading() const override { return true; }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }

	struct Settings
	{
		bool CAEnable = true;
		float CAAmount = 0.002f;
		float CAEdgeCurve = 2.004f;

		bool AnamorphicEnable = true;
		float StrengthH = 1.5f;
		float StrengthV = 1.5f;
		float Range = 1.1f;
		float Clamp = 0.01f;
		float HighlightProtect = 0.425f;

		bool LumaSharpenEnable = false;
		float LumaStrength = 3.0f;
		float LumaClamp = 1.0f;
		float LumaOffsetBias = 0.49f;

		bool MaskBloom = true;
		float MaskBloomThreshold = 0.5f;
		bool MaskShadows = true;
		float MaskShadowsThreshold = 0.275f;
		bool MaskDistance = true;
		float MaskDistanceStart = 15.f;
		float MaskDistanceEnd = 60.f;
		bool MaskDebug = false;
	} settings;

	struct alignas(16) SharpenCB
	{
		float4 CAParams;
		float4 FASParams;
		float4 FASParams2;
		float4 LSParams;
		float4 MaskBloom;
		float4 MaskShadow;
		float4 MaskDist;
	};
	std::unique_ptr<ConstantBuffer> sharpenCB = nullptr;

	winrt::com_ptr<ID3D11PixelShader> caPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> anamorphicPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> lumaSharpenPS = nullptr;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	void CompileRasterShaders();
	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json&) override;
	virtual void SaveSettings(json&) override;
	virtual void DrawSettings() override;
	virtual void Draw(TextureInfo&) override;
};
