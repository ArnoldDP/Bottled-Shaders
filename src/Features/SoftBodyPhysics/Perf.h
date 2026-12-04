#pragma once

// The simulation's timing zones. One of them reaches the performance monitor: a body's whole update at its first
// draw of the frame, CPU and GPU, as "SoftBodyPhysics::Update" (a row per body). The rest stay where they were,
// measuring nothing, so finer rows can be added without finding the places again.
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

	class Scope
	{
	public:
		explicit Scope(Zone a_zone);
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

	private:
		bool timed = false;
	};
	inline bool On() { return false; }
	inline void GpuStart(ID3D11DeviceContext*, const char*) {}
	inline void GpuEnd(ID3D11DeviceContext*, Gpu) {}
}
