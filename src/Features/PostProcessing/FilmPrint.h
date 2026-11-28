#pragma once

#include "FilmEffects.h"

/// Final print stage from PENIS ENB: print black lift / white cap, film grain, output dither.
struct FilmPrint : public ArnoldEffect
{
	virtual inline std::string GetType() const override { return "Film Print"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.film_print.name", "Film Print"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.film_print.description", "Print black lift and white level, clumped midtone film grain held at a film frame rate, and output dither. Ported from PENIS ENB."); }
	virtual inline bool DrawAfterColorGrading() const override { return true; }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }

	struct Settings
	{
		bool PrintEnable = true;
		ToDValue BlackLevel{ 0.01f, 0.02f, 0.025f };
		float3 BlackTint{ 0.9f, 1.0f, 1.1f };
		float WhiteLevel = 0.98f;

		bool GrainEnable = true;
		ToDValue GrainAmount{ 0.01f, 0.025f, 0.015f };
		float GrainSize = 1.6f;
		float GrainMidtoneBias = 0.75f;
		float GrainColor = 0.2f;
		float GrainFPS = 24.f;

		bool DitherEnable = true;
		float DitherBitDepth = 8.f;
	} settings;

	std::unique_ptr<ConstantBuffer> filmCB = nullptr;
	winrt::com_ptr<ID3D11PixelShader> printPS = nullptr;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	void CompileRasterShaders();
	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json&) override;
	virtual void SaveSettings(json&) override;
	virtual void DrawSettings() override;
	virtual void Draw(TextureInfo&) override;
};
