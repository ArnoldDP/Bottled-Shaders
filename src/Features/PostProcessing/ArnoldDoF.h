#pragma once

#include "ArnoldEffect.h"

#include <array>

/// The PENIS ENB depth of field (enbdepthoffield.fx): thin-lens CoC, polygon-aperture
/// disc gather ("Cinematic") or separable box blur ("Simple"), smoothed autofocus,
/// near protection plane and highlight bokeh.
struct ArnoldDoF : public ArnoldEffect
{
	virtual inline std::string GetType() const override { return "Arnold DOF"; }
	virtual inline std::string GetDisplayName() const override { return T("feature.post_processing.arnold_dof.name", "Arnold DOF"); }
	virtual inline std::string GetDesc() const override { return T("feature.post_processing.arnold_dof.description", "Thin-lens depth of field with a polygon aperture, smoothed autofocus and a near protection plane. Ported from PENIS ENB. Turn off the other Depth of Field when using this."); }
	virtual inline bool DisableInMainLoadingMenu() const override { return true; }

	enum class Technique : int
	{
		Simple = 0,
		Cinematic = 1
	};

	struct Settings
	{
		int Mode = static_cast<int>(Technique::Cinematic);
		bool Autofocus = true;
		float FocusTime = 0.5f;
		bool ProtectPlane = true;
		float ProtectDepth = 0.879f;
		bool DebugView = false;
		float ShapePreviewSize = 192.f;

		float FocalLength = 40.f;
		float FNumber = 7.2f;
		float DepthScale = 0.855f;
		float FocusDistance = 10.f;
		float FarBlur = 3.5f;

		int Blades = 5;
		float Roundness = 0.125f;
		float Rotation = 0.f;
		float PerspectiveShift = -0.035f;

		float BokehThreshold = 0.25f;
		float HighlightSize = 2.f;
	} settings;

	struct alignas(16) DoFCB
	{
		float4 Lens;
		float4 Lens2;
		float4 Aperture;
		float4 Bokeh;
		float4 Debug;
	};
	std::unique_ptr<ConstantBuffer> dofCB = nullptr;

	std::unique_ptr<Texture2D> texFocusRaw = nullptr;
	std::array<std::unique_ptr<Texture2D>, 2> texFocus{};
	size_t focusIndex = 0;
	uint32_t lastFocusFrame = ~0u;
	std::unique_ptr<Texture2D> texBlur = nullptr;

	winrt::com_ptr<ID3D11PixelShader> readFocusPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> focusPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> gatherPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> gatherCompositePS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> boxHPS = nullptr;
	winrt::com_ptr<ID3D11PixelShader> boxVCompositePS = nullptr;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	void CompileRasterShaders();
	virtual void RestoreDefaultSettings() override;
	virtual void LoadSettings(json&) override;
	virtual void SaveSettings(json&) override;
	virtual void DrawSettings() override;
	virtual void Draw(TextureInfo&) override;
};
