#include "SoftBodyPhysics.h"

#include "Globals.h"
#include "SoftBodyPhysics/Config.h"
#include "SoftBodyPhysics/SoftBody.h"
#include "SoftBodyPhysics/Xpbd.h"
#include "Utils/DebugSection.h"
#include "Utils/UI.h"

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	SoftBodyPhysics::Settings,
	Enabled,
	Contact,
	Solver,
	MaxBodies,
	Range,
	ButtWeight,
	ButtDamping,
	BellyWeight,
	BellyDamping)

SOMBody::Config& SOMBody::Config::Get()
{
	static Config singleton;
	return singleton;
}

void SoftBodyPhysics::Apply()
{
	const auto finite = [](float a_value, float a_fallback) { return std::isfinite(a_value) ? a_value : a_fallback; };
	settings.MaxBodies = std::clamp(settings.MaxBodies, 1, 8);
	settings.Solver = std::clamp(settings.Solver, 0, 1);
	settings.Range = std::clamp(finite(settings.Range, 1500.0f), 300.0f, 5000.0f);
	settings.ButtWeight = std::clamp(finite(settings.ButtWeight, 1.0f), 0.25f, 4.0f);
	settings.ButtDamping = std::clamp(finite(settings.ButtDamping, 1.0f), 0.25f, 4.0f);
	settings.BellyWeight = std::clamp(finite(settings.BellyWeight, 1.0f), 0.25f, 4.0f);
	settings.BellyDamping = std::clamp(finite(settings.BellyDamping, 1.0f), 0.25f, 4.0f);

	auto& config = SOMBody::Config::Get();
	config.nearby = settings.Enabled && !standalone;
	config.contact = config.contactModes = settings.Contact;
	config.xpbd = settings.Solver == 1;
	config.maxBodies = static_cast<float>(settings.MaxBodies);
	config.range = settings.Range;
	config.buttWeight = settings.ButtWeight;
	config.buttDamping = settings.ButtDamping;
	config.bellyWeight = settings.BellyWeight;
	config.bellyDamping = settings.BellyDamping;
}

void SoftBodyPhysics::RestoreDefaultSettings()
{
	settings = {};
	Apply();
}

void SoftBodyPhysics::LoadSettings(json& o_json)
{
	try {
		settings = o_json;
	} catch (const std::exception& e) {
		logger::warn("[Soft Body Physics] Settings not read ({}); defaults used", e.what());
		settings = {};
	}
	Apply();
}

void SoftBodyPhysics::SaveSettings(json& o_json)
{
	o_json = settings;
}

void SoftBodyPhysics::DataLoaded()
{
	// The plugin this came from does the same work through the same hooks; two of them on one body would fight over its vertices.
	standalone = GetModuleHandleW(L"SOMBodyPhysics.dll") != nullptr;
	if (standalone) {
		logger::warn("[Soft Body Physics] SOMBodyPhysics.dll is loaded: this feature stays off. Remove that plugin to use it.");
		Apply();
		return;
	}
	SoftBody::Install();
	installed = true;
	Apply();
}

void SoftBodyPhysics::GameReset()
{
	if (installed)
		SoftBody::Forget();
}

void SoftBodyPhysics::Reset()
{
	if (installed) {
		SOMBody::Xpbd::NewFrame();
		SoftBody::OnPresent();
	}
}

#define I18N_KEY_PREFIX "feature.soft_body."

void SoftBodyPhysics::DrawSettings()
{
	if (standalone) {
		Util::Text::WrappedSecondary("%s", T(TKEY("standalone"), "The SOMBody Physics plugin is installed as well. It does the same work, so this feature stays off. Remove SOMBodyPhysics.dll and restart to use it."));
		return;
	}

	bool changed = false;
	changed |= ImGui::Checkbox(T(TKEY("enabled"), "Soft bodies"), &settings.Enabled);
	if (auto _tt = Util::HoverTooltipWrapper()) {
		ImGui::Text("%s", T(TKEY("enabled_tooltip"), "Nude bodies near the camera get soft breasts, butt and belly. Each body shape is prepared once in the background, which can take a minute the first time, and is kept on disk after that. Until it is ready the body is drawn as usual."));
	}
	{
		auto disabled = Util::DisableGuard(!settings.Enabled);
		changed |= ImGui::SliderInt(T(TKEY("max_bodies"), "Bodies at once"), &settings.MaxBodies, 1, 8, "%d", ImGuiSliderFlags_AlwaysClamp);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("max_bodies_tooltip"), "How many bodies are simulated at the same time: the player first, then whoever is nearest the camera. Each costs GPU time every frame."));
		}
		changed |= ImGui::SliderFloat(T(TKEY("range"), "Range"), &settings.Range, 300.0f, 5000.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("range_tooltip"), "Game units from the camera within which a body is taken up. A body is let go a quarter further out, so it does not flicker at the edge."));
		}
		ImGui::SeparatorText(T(TKEY("butt"), "Butt"));
		ImGui::PushID("butt");
		changed |= ImGui::SliderFloat(T(TKEY("weight"), "Weight"), &settings.ButtWeight, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= ImGui::SliderFloat(T(TKEY("damping"), "Damping"), &settings.ButtDamping, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::PopID();
		ImGui::SeparatorText(T(TKEY("belly"), "Belly"));
		ImGui::PushID("belly");
		changed |= ImGui::SliderFloat(T(TKEY("weight"), "Weight"), &settings.BellyWeight, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= ImGui::SliderFloat(T(TKEY("damping"), "Damping"), &settings.BellyDamping, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::PopID();
		Util::Text::WrappedSecondary("%s", T(TKEY("weight_help"), "Weight and damping are against measured tissue: 1 is as measured. Heavier flesh swings slower and further and sags more. Breasts take theirs from the mesh alone."));

		ImGui::SeparatorText(T(TKEY("experimental"), "Experimental"));
		changed |= ImGui::Checkbox(T(TKEY("contact"), "Hands and bodies press the flesh"), &settings.Contact);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("contact_tooltip"), "Hands, limbs and nearby actors push and dent the soft parts. Unfinished: it can jitter where something rests against the body."));
		}
		const char* solvers[] = { T(TKEY("solver_modal"), "Modal"), T(TKEY("solver_xpbd"), "XPBD") };
		changed |= ImGui::Combo(T(TKEY("solver"), "Solver"), &settings.Solver, solvers, IM_ARRAYSIZE(solvers));
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("solver_tooltip"), "Modal moves each soft part by its lowest natural modes, solved once per body shape. XPBD solves the flesh's tetrahedra directly every frame, in small substeps: more GPU time, and the base for proper contact later. Switch between them to compare on the same body."));
		}
	}
	if (changed)
		Apply();
}

void SoftBodyPhysics::DrawDebugSection()
{
	Util::DebugSection section;
	if (!section)
		return;
	if (!installed) {
		ImGui::Text("%s", T(TKEY("debug_not_installed"), "Not running."));
		return;
	}
	ImGui::Text(T(TKEY("debug_bodies"), "Bodies held: %d"), SoftBody::BodyCount());
	if (const auto building = SoftBody::Progress(); building.count > 0) {
		const char* stage = building.stage == 0 ? T(TKEY("debug_stage_cage"), "building the cage") : T(TKEY("debug_stage_modes"), "solving the motion");
		ImGui::Text(T(TKEY("debug_building"), "Preparing %d: %s, %.0f s"), building.count, stage, building.seconds);
	} else {
		ImGui::Text("%s", T(TKEY("debug_idle"), "Nothing being prepared."));
	}
	if (const auto xs = SOMBody::Xpbd::LastStats(); xs.shaderFailed) {
		ImGui::Text("%s", T(TKEY("debug_xpbd_failed"), "XPBD shaders failed to compile: the modal solver is used."));
	} else if (xs.bodies > 0) {
		ImGui::Text(T(TKEY("debug_xpbd"), "XPBD: %u shapes, %u coarse points, %u tetrahedra, %u colours, %u substeps"), xs.bodies, xs.coarsePoints, xs.tets, xs.colours, xs.substeps);
	}
}

#undef I18N_KEY_PREFIX
