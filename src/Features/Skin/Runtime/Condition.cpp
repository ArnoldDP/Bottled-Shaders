#include "Features/Skin.h"
#include "Globals.h"
#include "State.h"
#include <cmath>

// Skin condition: how flushed, pale or frostbitten an actor's skin is, set from outside by other mods
// (survival, weather, scenes) and turned into a tint by the skin shader. Nothing in this plugin decides
// these on its own; without a caller every actor stays at zero.

namespace
{
	/// Seconds for a condition to move across its whole range, so a caller can set values abruptly.
	constexpr float FadeTime = 1.5f;

	float Sanitize(float a_value)
	{
		return std::isfinite(a_value) ? std::clamp(a_value, 0.0f, 1.0f) : 0.0f;
	}
}

void Skin::SetExternalCondition(uint32_t a_formID, float a_flush, float a_pallor, float a_frostbite)
{
	const SkinCondition condition{ Sanitize(a_flush), Sanitize(a_pallor), Sanitize(a_frostbite) };

	std::scoped_lock lock(externalConditionLock);
	if (condition.flush == 0.0f && condition.pallor == 0.0f && condition.frostbite == 0.0f) {
		externalConditionMap.erase(a_formID);
		return;
	}
	if (externalConditionMap.size() > 1024 && !externalConditionMap.contains(a_formID))
		externalConditionMap.clear();
	externalConditionMap[a_formID] = condition;
}

void Skin::ClearExternalCondition(uint32_t a_formID)
{
	std::scoped_lock lock(externalConditionLock);
	externalConditionMap.erase(a_formID);
}

float4 Skin::GetCondition(RE::BSGeometry* a_geometry)
{
	SkinCondition target{ debugCondition[0], debugCondition[1], debugCondition[2] };
	auto* userData = a_geometry ? a_geometry->GetUserData() : nullptr;
	if (!userData || !userData->IsActor())
		return { target.flush, target.pallor, target.frostbite, 0 };

	const uint32_t formID = userData->formID;
	{
		std::scoped_lock lock(externalConditionLock);
		// The usual case: nobody has set anything, and nothing is fading out.
		if (externalConditionMap.empty() && actorConditionMap.empty())
			return { target.flush, target.pallor, target.frostbite, 0 };
		if (const auto found = externalConditionMap.find(formID); found != externalConditionMap.end()) {
			target.flush = std::max(target.flush, found->second.flush);
			target.pallor = std::max(target.pallor, found->second.pallor);
			target.frostbite = std::max(target.frostbite, found->second.frostbite);
		}
	}

	const uint32_t currentFrame = globals::state->frameCount;
	if (actorConditionMap.size() > 1024) {
		std::erase_if(actorConditionMap, [currentFrame](const auto& a_entry) {
			return currentFrame - a_entry.second.frameCount > 1;
		});
	}
	auto [it, inserted] = actorConditionMap.try_emplace(formID);
	auto& cached = it->second;
	if (inserted) {
		cached.value = target;
	} else if (cached.frameCount != currentFrame) {
		const float step = std::max(*globals::game::deltaTime, 0.0f) / FadeTime;
		cached.value.flush += std::clamp(target.flush - cached.value.flush, -step, step);
		cached.value.pallor += std::clamp(target.pallor - cached.value.pallor, -step, step);
		cached.value.frostbite += std::clamp(target.frostbite - cached.value.frostbite, -step, step);
	}
	cached.frameCount = currentFrame;
	const float4 result{ cached.value.flush, cached.value.pallor, cached.value.frostbite, 0 };
	// An actor back at rest needs no entry; the map empties and the early return above applies again.
	if (result.x == 0 && result.y == 0 && result.z == 0 && target.flush == 0 && target.pallor == 0 && target.frostbite == 0)
		actorConditionMap.erase(it);
	return result;
}

// C interface for SKSE plugins: GetProcAddress on this DLL. Safe to call from any thread.

extern "C" __declspec(dllexport) uint32_t BottledShaders_SkinConditionAPIVersion()
{
	return 1;
}

extern "C" __declspec(dllexport) void BottledShaders_SetActorSkinCondition(uint32_t a_formID, float a_flush, float a_pallor, float a_frostbite)
{
	globals::features::skin.SetExternalCondition(a_formID, a_flush, a_pallor, a_frostbite);
}

extern "C" __declspec(dllexport) void BottledShaders_ClearActorSkinCondition(uint32_t a_formID)
{
	globals::features::skin.ClearExternalCondition(a_formID);
}

// Papyrus interface: native global functions on the BottledShaders script.

namespace
{
	int32_t PapyrusGetSkinConditionAPIVersion(RE::StaticFunctionTag*)
	{
		return static_cast<int32_t>(BottledShaders_SkinConditionAPIVersion());
	}

	void PapyrusSetSkinCondition(RE::StaticFunctionTag*, RE::Actor* a_actor, float a_flush, float a_pallor, float a_frostbite)
	{
		if (a_actor)
			globals::features::skin.SetExternalCondition(a_actor->GetFormID(), a_flush, a_pallor, a_frostbite);
	}

	void PapyrusClearSkinCondition(RE::StaticFunctionTag*, RE::Actor* a_actor)
	{
		if (a_actor)
			globals::features::skin.ClearExternalCondition(a_actor->GetFormID());
	}
}

bool Skin::RegisterPapyrus(RE::BSScript::IVirtualMachine* a_vm)
{
	if (!a_vm)
		return false;
	a_vm->RegisterFunction("GetSkinConditionAPIVersion", "BottledShaders", PapyrusGetSkinConditionAPIVersion, true);
	a_vm->RegisterFunction("SetSkinCondition", "BottledShaders", PapyrusSetSkinCondition);
	a_vm->RegisterFunction("ClearSkinCondition", "BottledShaders", PapyrusClearSkinCondition);
	return true;
}
