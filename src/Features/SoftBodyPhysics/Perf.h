#pragma once

#include <array>

// The simulation's timing zones. One of them reaches the performance monitor: a body's whole update at its first
// draw of the frame, CPU and GPU, as "SoftBodyPhysics::Update" (a row per body). The rest stay where they were,
// measuring nothing, so finer rows can be added without finding the places again.
struct ID3D11DeviceContext;

namespace SOMBody::Perf
{
	enum class Zone : int
	{
		SoftDraw,     // a body's whole update at its first draw of the frame (the monitor's row)
		Capsules,     // within it: what could press it, gathered as capsules
		PopCheck,
		SoftPresent,  // once a frame: builds handed over, bodies taken up and let go, the hold on each checked
		Bones,        // within SoftDraw: the bones read and uploaded
		Modes,        // within SoftDraw: the modes stepped, and their contact
		Passes,       // within SoftDraw: the compute passes issued
		State,        // within SoftDraw: the game's compute and vertex-buffer state kept and put back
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
		Zone      zone;
		long long start = 0;
		bool      timed = false;
	};

	/// Once a frame: the frame's CPU time per zone taken into a running average, and the count started again.
	void EndFrame();
	/// CPU milliseconds a frame per zone, averaged over about the last second, all bodies together.
	float FrameMs(Zone a_zone);
	inline bool On() { return false; }
	/// A body's update in the monitor, stage by stage (CPU and GPU each): Gather (what can press it), Step (bones,
	/// modes and their contact, the vertex copy), Modes, Contact, Smooth, Place, Normals. The monitor times one pass
	/// at a time, so each stage's end begins the next; the zone's own end closes the last.
	void GpuStart(ID3D11DeviceContext*, const char*);
	void GpuEnd(ID3D11DeviceContext*, Gpu a_section);
}
