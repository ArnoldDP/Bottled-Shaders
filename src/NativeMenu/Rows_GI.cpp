#include "NativeMenu/NativeMenu.h"

#include "Features/DynamicCubemaps.h"
#include "Features/RadianceCascades.h"
#include "Features/RadianceReflections.h"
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

	float __stdcall GetRadianceReflectionsEnabled()
	{
		return globals::features::radianceReflections.settings.Enabled ? 1.0f : 0.0f;
	}

	void __stdcall SetRadianceReflectionsEnabled(float v)
	{
		globals::features::radianceReflections.settings.Enabled = v != 0.0f;
	}

	bool __stdcall IsRadianceReflectionsEditable()
	{
		return NativeMenu::IsFeatureEditable(globals::features::radianceReflections.GetShortName());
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

		if (globals::features::radianceReflections.loaded && globals::features::dynamicCubemaps.loaded) {
			rows.push_back(Checkbox(T("feature.radiance_reflections.name", "Radiance Reflections"), &GetRadianceReflectionsEnabled, &SetRadianceReflectionsEnabled,
				RadianceReflections::Settings{}.Enabled ? 1.0f : 0.0f,
				T("feature.radiance_reflections.native_menu_description",
					"Reflects nearby objects on screen in glossy surfaces, falling back to the dynamic cubemaps where rays leave the screen."),
				&IsRadianceReflectionsEditable));
		}
		return rows;
	}
}
