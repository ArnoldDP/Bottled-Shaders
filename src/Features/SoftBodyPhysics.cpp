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
	PlainSkin,
	Grip,
	Jolt,
	Travel,
	Firmness,
	CorePush,
	CoreSwing,
	CoreReturn,
	MaxBodies,
	Range,
	BreastWeight,
	BreastDamping,
	BreastSag,
	ButtSag,
	BellySag,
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
	settings.Grip = std::clamp(finite(settings.Grip, 0.1f), 0.0f, 1.0f);
	settings.Jolt = std::clamp(finite(settings.Jolt, 1.5f), 0.0f, 10.0f);
	settings.Travel = std::clamp(finite(settings.Travel, 8.0f), 2.0f, 20.0f);
	settings.Firmness = std::clamp(finite(settings.Firmness, 15.0f), 0.0f, 60.0f);
	settings.CorePush = std::clamp(finite(settings.CorePush, 1.0f), 0.0f, 3.0f);
	settings.CoreSwing = std::clamp(finite(settings.CoreSwing, 150.0f), 30.0f, 170.0f);
	settings.CoreReturn = std::clamp(finite(settings.CoreReturn, 1.3f), 0.5f, 4.0f);
	settings.Range = std::clamp(finite(settings.Range, 1500.0f), 300.0f, 5000.0f);
	settings.BreastWeight = std::clamp(finite(settings.BreastWeight, 1.0f), 0.25f, 4.0f);
	settings.BreastDamping = std::clamp(finite(settings.BreastDamping, 1.0f), 0.25f, 4.0f);
	settings.BreastSag = std::clamp(finite(settings.BreastSag, 0.7f), 0.0f, 1.0f);
	settings.ButtSag = std::clamp(finite(settings.ButtSag, 1.0f), 0.0f, 1.0f);
	settings.BellySag = std::clamp(finite(settings.BellySag, 1.0f), 0.0f, 1.0f);
	settings.ButtWeight = std::clamp(finite(settings.ButtWeight, 1.0f), 0.25f, 4.0f);
	settings.ButtDamping = std::clamp(finite(settings.ButtDamping, 1.0f), 0.25f, 4.0f);
	settings.BellyWeight = std::clamp(finite(settings.BellyWeight, 1.0f), 0.25f, 4.0f);
	settings.BellyDamping = std::clamp(finite(settings.BellyDamping, 1.0f), 0.25f, 4.0f);

	auto& config = SOMBody::Config::Get();
	config.nearby = settings.Enabled && !standalone;
	config.contact = config.contactModes = settings.Contact;
	config.xpbd = settings.Solver == 1;
	config.plainSkin = settings.PlainSkin;
	config.grip = settings.Grip;
	config.jolt = settings.Jolt;
	config.travel = settings.Travel / 100.0f;
	config.firmness = settings.Firmness;
	config.corePush = settings.CorePush;
	config.coreSwing = settings.CoreSwing;
	config.coreReturn = settings.CoreReturn;
	config.maxBodies = static_cast<float>(settings.MaxBodies);
	config.range = settings.Range;
	config.breastWeight = settings.BreastWeight;
	config.breastDamping = settings.BreastDamping;
	config.breastSag = settings.BreastSag;
	config.buttSag = settings.ButtSag;
	config.bellySag = settings.BellySag;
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
		const auto SagSlider = [](float& a_sag) {
			const bool c = ImGui::SliderFloat(T(TKEY("sag"), "Sag in mesh"), &a_sag, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("sag_tooltip"), "XPBD only: how much of gravity's sag the body's mesh already shows standing. 1: it was sculpted hanging, so standing looks exactly like the mesh and only a change of pose (lying down, bending over) pulls it. 0: a perky, weightless shape that gravity pulls all the time."));
			}
			return c;
		};
		ImGui::SeparatorText(T(TKEY("breasts"), "Breasts"));
		ImGui::PushID("breasts");
		changed |= ImGui::SliderFloat(T(TKEY("weight"), "Weight"), &settings.BreastWeight, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= ImGui::SliderFloat(T(TKEY("damping"), "Damping"), &settings.BreastDamping, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= SagSlider(settings.BreastSag);
		ImGui::PopID();
		ImGui::SeparatorText(T(TKEY("butt"), "Butt"));
		ImGui::PushID("butt");
		changed |= ImGui::SliderFloat(T(TKEY("weight"), "Weight"), &settings.ButtWeight, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= ImGui::SliderFloat(T(TKEY("damping"), "Damping"), &settings.ButtDamping, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= SagSlider(settings.ButtSag);
		ImGui::PopID();
		ImGui::SeparatorText(T(TKEY("belly"), "Belly"));
		ImGui::PushID("belly");
		changed |= ImGui::SliderFloat(T(TKEY("weight"), "Weight"), &settings.BellyWeight, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= ImGui::SliderFloat(T(TKEY("damping"), "Damping"), &settings.BellyDamping, 0.25f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		changed |= SagSlider(settings.BellySag);
		ImGui::PopID();
		Util::Text::WrappedSecondary("%s", T(TKEY("weight_help"), "Weight and damping are against measured tissue: 1 is as measured. Heavier flesh swings slower and further and sags more."));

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
		changed |= ImGui::Checkbox(T(TKEY("plain_skin"), "Plain skin solver"), &settings.PlainSkin);
		if (auto _tt = Util::HoverTooltipWrapper()) {
			ImGui::Text("%s", T(TKEY("plain_skin_tooltip"), "Smooths the skin with springs and edge lengths instead of cutting the vulva open around a shaft. Lighter: only the canal's lattice is built, so the breasts, butt and belly don't jiggle yet. Takes effect when a body is next taken up."));
		}
		{
			auto xpbdOnly = Util::DisableGuard(settings.Solver != 1);
			changed |= ImGui::SliderFloat(T(TKEY("jolt"), "Jolt threshold"), &settings.Jolt, 0.0f, 10.0f, "%.1f m/sÂ²", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("jolt_tooltip"), "XPBD only: how hard the body has to speed up, stop or turn before the flesh feels it. Higher keeps walking calm; 0 makes every step bounce."));
			}
			changed |= ImGui::SliderFloat(T(TKEY("travel"), "Travel"), &settings.Travel, 2.0f, 20.0f, "%.0f cm", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("travel_tooltip"), "XPBD only: how far the flesh can swing from its pose. It moves freely up to half of this, then ever more stiffly; flesh near the bone moves a third as far."));
			}
		}
		{
			auto xpbdFirm = Util::DisableGuard(settings.Solver != 1);
			changed |= ImGui::SliderFloat(T(TKEY("firmness"), "Firmness"), &settings.Firmness, 0.0f, 60.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("firmness_tooltip"), "XPBD only: how much each part keeps its own shape as a whole. Higher: a hand pushes the whole breast or cheek aside, and it jiggles less; lower: it dents and ripples more. 0 turns it off."));
			}
		}
		{
			auto xpbdCore = Util::DisableGuard(settings.Solver != 1 || !settings.Contact);
			changed |= ImGui::SliderFloat(T(TKEY("core_push"), "Push strength"), &settings.CorePush, 0.0f, 3.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("core_push_tooltip"), "XPBD only: how much a hand or body pushing a breast carries the whole breast with it, rather than only denting it. 0: it only dents."));
			}
			changed |= ImGui::SliderFloat(T(TKEY("core_swing"), "Max swing"), &settings.CoreSwing, 30.0f, 170.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("core_swing_tooltip"), "XPBD only: how far a full breast can be swung from its pose by a push, up to nearly flipping over. Flatter breasts get less, down to a tenth of it."));
			}
			changed |= ImGui::SliderFloat(T(TKEY("core_return"), "Swing back"), &settings.CoreReturn, 0.5f, 4.0f, "%.1f Hz", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("core_return_tooltip"), "XPBD only: how quickly a pushed breast swings back to its pose. Lower: it stays where it was pushed longer and swings back slowly."));
			}
		}
		{
			auto contactOnly = Util::DisableGuard(settings.Solver != 1 || !settings.Contact);
			changed |= ImGui::SliderFloat(T(TKEY("grip"), "Grip"), &settings.Grip, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
			if (auto _tt = Util::HoverTooltipWrapper()) {
				ImGui::Text("%s", T(TKEY("grip_tooltip"), "XPBD only: how much the flesh is carried along by a hand sliding over it. 0 slides freely; higher drags the skin with the hand."));
			}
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
		ImGui::Text(T(TKEY("debug_xpbd_swing"), "Breast swing: left %.0f of %.0f deg%s, right %.0f of %.0f deg%s"), xs.swing[0], xs.swingCap[0],
			xs.touched[0] ? T(TKEY("debug_xpbd_touched"), " (touched)") : "", xs.swing[1], xs.swingCap[1], xs.touched[1] ? T(TKEY("debug_xpbd_touched"), " (touched)") : "");
	}
}

#undef I18N_KEY_PREFIX
