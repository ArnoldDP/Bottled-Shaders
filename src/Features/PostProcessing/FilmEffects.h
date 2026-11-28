#pragma once

#include "ArnoldEffect.h"

/// GPU constants shared by Split Tone and Film Print (film.ps.hlsl FilmCB).
struct alignas(16) ArnoldFilmCB
{
	float4 ShadowTint;
	float4 HighlightTint;
	float4 SplitParams;
	float4 BlackTint;
	float4 PrintParams;
	float4 GrainParams;
	float4 GrainParams2;
};

/// Split tone from PENIS ENB: teal shadows / warm highlights, chroma only.
struct SplitTone : public ArnoldEffect
{
	virtual inline std::string GetType() const override { return "Split Tone"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.split_tone.name", "Split Tone"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.split_tone.description", "Shifts the hue of shadows and highlights separately without changing brightness. Ported from PENIS ENB."); }
	virtual inline bool DrawAfterColorGrading() const override { return true; }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }

	struct Settings
	{
		float3 ShadowTint{ 0.021043455f, 0.15722889f, 0.184466f };
		float ShadowAmount = 0.035f;
		float3 HighlightTint{ 0.995146f, 0.832186f, 0.66182f };
		float HighlightAmount = 0.09f;
		float Balance = 0.5f;
	} settings;

	std::unique_ptr<ConstantBuffer> filmCB = nullptr;
	winrt::com_ptr<ID3D11PixelShader> splitTonePS = nullptr;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	void CompileRasterShaders();
	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json&) override;
	virtual void SaveSettings(json&) override;
	virtual void DrawSettings() override;
	virtual void Draw(TextureInfo&) override;
};

/// Runs one single-input pass of film.ps.hlsl and swaps the chain texture.
void RunFilmPass(ArnoldEffect& a_effect, ID3D11PixelShader* a_ps, ConstantBuffer& a_cb, PostProcessFeature::TextureInfo& inout_tex, const char* a_profile);
