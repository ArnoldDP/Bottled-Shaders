#include "RegionLightEmittanceFix.h"

namespace
{
	constexpr auto BlendArguments = REL::make_pattern<"45 33 C9 4D 8B C6 48 8D 55 E7 48 8B CF E8">();
}

void RegionLightEmittanceFix::Install()
{
	const auto updateManagedNodes = REL::RelocationID(18464, 18895).address();
	const auto previousWeatherArg = updateManagedNodes + REL::Relocate(0x3DC, 0x3CA, 0x3DC);
	if (!REL::verify_code(previousWeatherArg, BlendArguments)) {
		logger::warn("[Engine Fixes] {} skipped: unexpected regional emittance blend arguments", GetName());
		return;
	}
	constexpr std::uint8_t movR9R14[]{ 0x4D, 0x8B, 0xCE };
	REL::safe_write(previousWeatherArg, movR9R14, sizeof(movR9R14));
}
