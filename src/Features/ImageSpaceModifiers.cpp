#include "ImageSpaceModifiers.h"

#include "Features/CameraFX.h"
#include "Features/NightEye.h"
#include "Utils/VersionedRelocation.h"

#include <mutex>

namespace ImageSpaceModifiers
{
	namespace
	{
		std::mutex lock;
		bool nightEyeActive = false;
		bool installed = false;
		const RE::TESImageSpaceModifier* currentModifier = nullptr;

		struct ImageSpaceModifierInstanceForm_Apply
		{
			static void thunk(RE::ImageSpaceModifierInstanceForm* a_instance)
			{
				currentModifier = a_instance ? a_instance->imod : nullptr;
				func(a_instance);
				currentModifier = nullptr;
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};

		struct TESImageSpaceModifier_Apply_ApplyModifier
		{
			static void thunk(RE::ImageSpaceManager* a_manager, const RE::ImageSpaceBaseData* a_multiply, const RE::ImageSpaceBaseData* a_add, const RE::ImageSpaceModData* a_mod, float a_strength)
			{
				auto& nightEye = globals::features::nightEye;
				if (nightEye.ReplacesImageSpaceModifier(currentModifier)) {
					if (a_strength > 0.f && nightEye.IsVisionModifier(currentModifier)) {
						const std::scoped_lock guard(lock);
						nightEyeActive = true;
					}
					return;
				}
				if (a_multiply && a_add && a_mod && globals::features::cameraFX.TakesOverModifiers()) {
					CameraFXModifiers::Record(currentModifier, *a_multiply, *a_add, *a_mod, a_strength);
					RE::ImageSpaceBaseData multiply = *a_multiply;
					RE::ImageSpaceBaseData add = *a_add;
					multiply.cinematic = { 1.0f, 1.0f, 1.0f };
					add.cinematic = {};
					multiply.tint.amount = 0.0f;
					RE::ImageSpaceModData mod{};
					func(a_manager, &multiply, &add, &mod, a_strength);
					return;
				}
				func(a_manager, a_multiply, a_add, a_mod, a_strength);
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};

		struct ImageSpaceManager_ResetModifiers_SetBaseData
		{
			static void thunk(RE::ImageSpaceData* a_data, const RE::ImageSpaceBaseData* a_base)
			{
				func(a_data, a_base);
				CameraFXModifiers::BeginFrame(a_base);
				const std::scoped_lock guard(lock);
				nightEyeActive = false;
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};
	}

	void Install()
	{
		if (installed || REL::Module::IsVR())
			return;
		installed = true;

		const auto applySite = REL::RelocationID(18257, 18651).address() + REL::Relocate(0x638, 0x63C);
		const auto resetSite = REL::RelocationID(99036, 105687).address() + REL::Relocate(0x57, 0x57);
		if (!Util::VersionedRelocation::IsCallTo(applySite, REL::RelocationID(99037, 105688).address()) ||
			!Util::VersionedRelocation::IsCallTo(resetSite, REL::RelocationID(100400, 107114).address())) {
			logger::warn("[ImageSpaceModifiers] Imagespace modifier call sites differ from the expected code, game modifiers use the engine values");
			return;
		}

		constexpr std::size_t kStubBytes = 2 * 14;
		if (SKSE::GetTrampoline().free_size() < kStubBytes) {
			logger::warn("[ImageSpaceModifiers] Imagespace modifier hooks skipped: trampoline has {} bytes free, needs {}", SKSE::GetTrampoline().free_size(), kStubBytes);
			return;
		}

		stl::write_vfunc<0x26, ImageSpaceModifierInstanceForm_Apply>(RE::VTABLE_ImageSpaceModifierInstanceForm[0]);
		stl::write_thunk_call<TESImageSpaceModifier_Apply_ApplyModifier>(applySite);
		stl::write_thunk_call<ImageSpaceManager_ResetModifiers_SetBaseData>(resetSite);
		logger::info("[ImageSpaceModifiers] Hooked imagespace modifier accumulation");
	}

	bool IsNightEyeActive()
	{
		const std::scoped_lock guard(lock);
		return nightEyeActive;
	}
}
