#include "NativeMenu/NativeMenu.h"

#include "Features/DynamicCubemaps.h"
#include "Features/RadianceCascades.h"
#include "Features/ScreenSpaceReflections.h"
#include "Globals.h"
#include "I18n/I18n.h"

namespace
{
	float __stdcall GetRadianceCascadesEnabled()
	{
		return globals::features::radianceCascades.settings.Enabled ? 1.0f : 0.0f;
	}

	void __stdcall SetRadianceCascadesEnabled(float v)
	{
		auto& rc = globals::features::radianceCascades;
		rc.settings.Enabled = v != 0.0f;
		rc.userSettings.Enabled = rc.settings.Enabled;
	}

	bool __stdcall IsRadianceCascadesEditable()
	{
		auto& rc = globals::features::radianceCascades;
		return !rc.appliedE11Overlay.active && NativeMenu::IsFeatureEditable(rc.GetShortName());
	}

	float __stdcall GetSSREnabled()
	{
		return globals::features::screenSpaceReflections.settings.Enabled ? 1.0f : 0.0f;
	}

	void __stdcall SetSSREnabled(float v)
	{
		auto& ssr = globals::features::screenSpaceReflections;
		const bool enabled = v != 0.0f;
		if (ssr.settings.Enabled == enabled)
			return;
		ssr.settings.Enabled = enabled;
		ssr.userSettings.Enabled = enabled;
		ssr.queuedEnabledChange = true;
	}

	bool __stdcall IsSSREditable()
	{
		auto& ssr = globals::features::screenSpaceReflections;
		return !ssr.appliedE11Overlay.active && NativeMenu::IsFeatureEditable(ssr.GetShortName());
	}
}

namespace NativeMenu
{
	std::vector<Row> GIRows()
	{
		std::vector<Row> rows;
		if (globals::features::radianceCascades.loaded) {
			rows.push_back(Checkbox(T("feature.radiance_cascades.name", "Radiance Cascades GI"), &GetRadianceCascadesEnabled, &SetRadianceCascadesEnabled,
				RadianceCascades::Settings{}.Enabled ? 1.0f : 0.0f,
				T("feature.radiance_cascades.native_menu_description",
					"Adds indirect lighting and ambient occlusion: light bounced off nearby surfaces, and soft shadowing in corners and creases."),
				&IsRadianceCascadesEditable));
		}

		if (globals::features::screenSpaceReflections.loaded && globals::features::dynamicCubemaps.loaded) {
			rows.push_back(Checkbox(T("feature.screen_space_reflections.name", "Screen Space Reflections"), &GetSSREnabled, &SetSSREnabled,
				ScreenSpaceReflections::Settings{}.Enabled ? 1.0f : 0.0f,
				T("feature.screen_space_reflections.native_menu_description",
					"Reflects nearby objects on screen in glossy surfaces, falling back to the dynamic cubemaps where rays leave the screen."),
				&IsSSREditable));
		}
		return rows;
	}
}
