#pragma once

// The simulation's timing zones. They measure nothing yet: the calls stay where they were so the zones can be
// given to this project's profiler without finding the places again.
struct ID3D11DeviceContext;

namespace SOMBody::Perf
{
	enum class Zone : int
	{
		SoftDraw,
		Capsules,
		PopCheck,
		SoftPresent,
		Count
	};
	enum class Gpu : int
	{
		Prep,
		Inertia,
		Material,
		Contacts,
		Settle,
		Pressure,
		Sway,
		Diagnostics,
		Smooth,
		Place,
		Turn,
		Count
	};

	struct Scope
	{
		explicit Scope(Zone) {}
	};
	inline bool On() { return false; }
	inline void GpuStart(ID3D11DeviceContext*, const char*) {}
	inline void GpuEnd(ID3D11DeviceContext*, Gpu) {}
}
