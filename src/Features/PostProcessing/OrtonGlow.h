#pragma once

#include "ArnoldEffect.h"

/// Orton glow from the PENIS ENB postpass: wide blur, saturated and tinted, screen /
/// soft-light blended back over the graded image.
struct OrtonGlow : public ArnoldEffect
{
	virtual inline std::string GetType() const override { return "Orton Glow"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.orton_glow.name", "Orton Glow"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.orton_glow.description", "Dreamy-photo glow: a wide, saturated blur of the image laid back over the sharp image. Ported from PENIS ENB."); }
	virtual inline bool DrawAfterColorGrading() const override { return true; }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }

	struct Settings
	{
		ToDValue Amount{ 0.095f, 0.3f, 0.3f };
		float Radius = 3.0f;
		float Saturation = 1.4f;
		float Contrast = 0.566f;
		float Threshold = 0.15f;
		float3 Tint{ 1.0f, 0.95f, 0.88f };
	} settings;

	struct alignas(16) OrtonCB
	{
		float4 Params0;
		float4 Params1;
	};
	std::unique_ptr<ConstantBuffer> ortonCB = nullptr;
	std::unique_ptr<Texture2D> texBlurH = nullptr;
	std::unique_ptr<Texture2D> texBlurV = nullptr;

	winrt::com_ptr<ID3D11PixelShader> blurHPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> blurVPS = nullptr;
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
