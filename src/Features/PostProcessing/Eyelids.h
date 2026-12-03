#pragma once

#include "Buffer.h"
#include "PostProcessFeature.h"

/// Heavy eyelids: an eyelid-shaped vignette that closes from the top (and a little from the bottom), with a
/// faint blur along the lid edge where the lashes would be. Driven by other mods (tiredness, drunkenness)
/// through BottledShaders_SetEyelids; draws nothing while nobody asks for it.
struct Eyelids : public PostProcessFeature
{
	virtual inline std::string GetType() const override { return "Eyelids"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.eyelids.name", "Eyelids"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.eyelids.description", "Heavy, drooping eyelids for tiredness, set by other mods. The lids darken the edges of the view and the lashes soften it."); }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }
	virtual bool IsActive() const override;

	struct Settings
	{
		float Darkness = 0.92f;   ///< How dark the lid gets, 0-1.
		float Softness = 0.35f;   ///< How soft the lid's edge is.
		float LashBlur = 6.0f;    ///< Blur radius at the lash line, in pixels at 1080p.
		float Speed = 1.5f;       ///< How fast the lids move, closures per second.
	} settings;

	float preview = 0.0f;  ///< Not saved: closure to preview in the settings.

	/// Sets the closure other mods ask for, 0 open to 1 shut. Any thread.
	static void SetTarget(float a_closure);

	struct alignas(16) EyelidsCB
	{
		float Closure;
		float Darkness;
		float Softness;
		float LashBlur;  ///< In pixels at this resolution.
		float2 RcpDynRes;
		float AspectRatio;
		float pad;
	};
	eastl::unique_ptr<ConstantBuffer> eyelidsCB = nullptr;
	winrt::com_ptr<ID3D11PixelShader> eyelidsPS = nullptr;
	float current = 0.0f;  ///< Eased closure, render thread.

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	void CompileRasterShaders();

	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json&) override;
	virtual void SaveSettings(json&) override;

	virtual void DrawSettings() override;

	virtual void Draw(TextureInfo&) override;
};
