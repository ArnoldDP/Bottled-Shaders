#pragma once

#include "Buffer.h"
#include "PostProcessFeature.h"
#include "RasterPass.h"

#include <initializer_list>
#include <memory>
#include <vector>

/**
 * Shared plumbing for the effects ported from the PENIS ENB preset (Orton Glow,
 * Soft Lens, Split Tone, Arnold Sharpen, Film Print, Arnold DOF).
 *
 * ENB hands every effect file the same globals (ScreenSize, Timer, ENightDayFactor,
 * EInteriorFactor, a standard [0,1] depth buffer). ArnoldFrameCB carries the same
 * information at register b2 so the ported HLSL can keep its maths unchanged.
 */
struct ArnoldEffect : public PostProcessFeature
{
	/// Mirrors ArnoldFrame in PostProcessing/Arnold/arnold.hlsli.
	struct alignas(16) ArnoldFrameCB
	{
		float4 ViewSize;     // dynamic viewport w, h, 1/w, 1/h
		float4 ColorScale;   // viewUV -> colour-texture UV scale (xy), colour texel size (zw)
		float4 DepthParams;  // depth extent in texels (xy), reverse-Z flag, has-depth flag
		float4 Camera;       // far, near, far - near, far * near (Util::GetCameraData)
		float4 Env;          // ENightDayFactor, EInteriorFactor, seconds since start, frame time
	};

	/// Day/night/interior blend in the ENB convention (Night -> Day -> Interior).
	struct ToDValue
	{
		float Day = 0.f;
		float Night = 0.f;
		float Interior = 0.f;
		float Resolve(float a_nightDay, float a_interior) const;
	};

	/**
	 * @brief Draws a Day / Night / Interior triple as three sliders under one label.
	 */
	static bool SliderToD(const char* a_label, ToDValue& a_value, float a_min, float a_max, const char* a_format = "%.3f");

	/** @brief ENB-style factors: 0 night .. 1 day (day 13:00, night 01:00), interior 0 or 1. */
	static void GetEnvFactors(float& a_nightDay, float& a_interior);

	/** @brief Fills the shared frame constants for an output of `a_colorDesc`'s size; `a_mainDesc` is the full-res scene when drawing a reduced level. */
	void UpdateFrameCB(const D3D11_TEXTURE2D_DESC& a_colorDesc, ID3D11ShaderResourceView* a_depthSRV, const D3D11_TEXTURE2D_DESC* a_mainDesc = nullptr);

	/** @brief Main depth SRV (kMAIN), or null. */
	static ID3D11ShaderResourceView* GetDepthSRV();

	/** @brief Scratch render target with SRV + RTV, recreated when size or format changes. */
	static void EnsureTarget(std::unique_ptr<Texture2D>& a_tex, UINT a_width, UINT a_height, DXGI_FORMAT a_format, const char* a_name);

	/** @brief Dynamic-resolution viewport size for a texture of this size. */
	static float2 DynamicSize(const D3D11_TEXTURE2D_DESC& a_desc);

	/** @brief Creates the frame CB and the point/linear clamp samplers. Call from SetupResources(). */
	void SetupCommonResources();

	/** @brief Releases every listed shader and re-queues compilation. */
	void ReleaseShaders(std::initializer_list<winrt::com_ptr<ID3D11PixelShader>*> a_shaders);

	/** @brief Draws one fullscreen pass into `a_rtv` reading `a_srvs` from t0 with the given CB at b1. */
	void FullscreenPass(PostProcessingRaster::RasterPass& a_pass, ID3D11PixelShader* a_ps, ID3D11RenderTargetView* a_rtv,
		float a_width, float a_height, std::initializer_list<ID3D11ShaderResourceView*> a_srvs);

	/** @brief Binds b1 (effect CB), b2 (frame CB), s0 point, s1 linear for the raster scope. */
	void BindCommon(ID3D11Buffer* a_effectCB);
	/** @brief Unbinds what BindCommon() and FullscreenPass() bound. */
	void UnbindCommon();

	static constexpr const wchar_t* kShaderDir = L"Data\\Shaders\\PostProcessing\\Arnold";

	std::unique_ptr<ConstantBuffer> frameCB = nullptr;
	winrt::com_ptr<ID3D11SamplerState> pointSampler = nullptr;
	winrt::com_ptr<ID3D11SamplerState> linearSampler = nullptr;
	float lastFrameTime = 1.f / 60.f;
};


NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(ArnoldEffect::ToDValue, Day, Night, Interior)
