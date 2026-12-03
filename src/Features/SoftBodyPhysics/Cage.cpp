// Carried over from SOMBody Physics as it stood; warnings are off for the file until it is brought to this project's level.
#pragma warning(push, 0)

#include "Cage.h"

#include <fstream>

#include <DirectXPackedVector.h>
#include <atomic>
#include <thread>
#include <queue>

namespace Cage
{
	namespace
	{
		struct V3
		{
			float x, y, z;
			V3   operator+(V3 o) const { return { x + o.x, y + o.y, z + o.z }; }
			V3   operator-(V3 o) const { return { x - o.x, y - o.y, z - o.z }; }
			V3   operator*(float s) const { return { x * s, y * s, z * s }; }
			float dot(V3 o) const { return x * o.x + y * o.y + z * o.z; }
			V3   cross(V3 o) const { return { y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x }; }
			float len() const { return std::sqrt(dot(*this)); }
		};

		enum class Kind
		{
			Mass,      // a mass standing on the body (breast, butt): free out from a wall under it
			Layer,     // a layer of flesh under the skin, with nothing firm to find behind it (belly)
			Surround,  // attached by distance from its skin and canals, not from a base
		};
		// the soft parts: which bones' skin weight marks them (each group is measured against its own strongest, so a strongly painted anus doesn't make a
		// lightly painted vulva look hard), how they sit on the body, their lattice spacing (fine enough for a finger
		// to press on; 2.6 let fingers fall between the points), the flesh below their wall or skin, and how far across the skin a part
		// goes past a bone that covers too little of it
		struct PartDef
		{
			const char*                        name;
			std::initializer_list<std::initializer_list<const char*>> bones;
			Kind                               kind;
			float                              cell;
			float                              fat;
			float                              grow{ 0.0f };
		};
		const PartDef kParts[] = {
			{ "L breast", { { "L Breast" } }, Kind::Mass, 0.65f, 0.75f },  // finer: a mesh's breast is fine (0.4 edges), and a hand's dent is small
			{ "R breast", { { "R Breast" } }, Kind::Mass, 0.65f, 0.75f },
			{ "L butt", { { "NPC L Butt" } }, Kind::Mass, 1.0f, 3.0f, 10.0f },  // 3BA paints the cheek only: on up over the hip and lower back, down past the fold
			{ "R butt", { { "NPC R Butt" } }, Kind::Mass, 1.0f, 3.0f, 10.0f },
			{ "belly", { { "NPC Belly" } }, Kind::Layer, 1.3f, 3.0f, 10.0f },
			{ "pelvis", { { "NPC L Pussy02", "NPC R Pussy02", "Clitoral1", "VaginaB1" }, { "Anus2" }, { "Anus Deep2" } }, Kind::Surround, 0.85f, 0.0f, 5.5f },
			// a canal in the body's own skin (one-shape bodies): a finer lattice of its own, its walls a few cells apart so each rides real flesh on
			// its own side (in the pelvis's, a cell across, they rode it by extrapolation and crumpled). fat: how deep its tissue goes
			{ "canal", { { "VaginaDeep1" } }, Kind::Surround, 0.3f, 1.5f, 3.5f },
			// the anus the same way (SOMBody: its ring painted to the four Anus2 bones, the short way in behind it to the pelvis bone, so its marks
			// are the ring and the way in found from the mesh; see anusTube), out a little across the skin round it
			{ "anus", { { "Anus2" } }, Kind::Surround, 0.3f, 1.5f, 2.0f },
		};
		// the parts that are a way in: their own fine lattice and middle line, the pelvis yielding to them
		bool IsLumen(const PartDef& a_def) { return std::string_view(a_def.name) == "canal" || std::string_view(a_def.name) == "anus"; }
		constexpr std::uint32_t kMaxPoints = 16000;  // per part: past it the lattice coarsens
		constexpr float         kSurroundReach = 3.0f;

		// a_f(i) for i in [0, a_n), on all cores; each i must be its own work
		template <class F>
		void ParallelFor(int a_n, F&& a_f)
		{
			// half the cores, eight at most: the game is running beside it
			const int        threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 8);
			std::atomic<int> next{ 0 };
			auto             run = [&] {
				for (int i; (i = next.fetch_add(1, std::memory_order_relaxed)) < a_n;) a_f(i);
			};
			std::vector<std::thread> pool;
			for (int t = 1; t < std::min(threads, a_n); ++t) pool.emplace_back(run);
			run();
			for (auto& t : pool) t.join();
		}

		float Smooth(float a_x)
		{
			const float x = std::clamp(a_x, 0.0f, 1.0f);
			return x * x * (3.0f - 2.0f * x);
		}

		// nearest-vertex lookups on a uniform grid
		class Grid
		{
		public:
			Grid(const std::vector<V3>& a_p, const std::vector<std::uint32_t>& a_which, float a_cell) : p_(a_p), cell_(a_cell)
			{
				for (auto i : a_which) cells_[Key(a_p[i])].push_back(i);
			}
			// nearest point within a_max, or ~0u
			std::uint32_t Nearest(V3 a_q, float a_max, float& a_dist) const
			{
				std::uint32_t best = ~0u;
				float         bd = a_max * a_max;
				const int     r = static_cast<int>(std::ceil(a_max / cell_));
				const auto [cx, cy, cz] = Cell(a_q);
				for (int k = 0; k <= r; ++k) {
					// shell k: once something is closer than the shell's inner edge, nothing further can beat it
					if (best != ~0u && (k - 1) * cell_ > std::sqrt(bd)) break;
					for (int x = -k; x <= k; ++x)
						for (int y = -k; y <= k; ++y) {
							// only the shell's surface: whole columns on its sides, the two end cells inside them
							const bool side = std::abs(x) == k || std::abs(y) == k;
							const int  step = side || k == 0 ? 1 : 2 * k;
							for (int z = -k; z <= k; z += step) {
								auto it = cells_.find(Pack(cx + x, cy + y, cz + z));
								if (it == cells_.end()) continue;
								for (auto i : it->second) {
									const V3    d = p_[i] - a_q;
									const float d2 = d.dot(d);
									if (d2 < bd) bd = d2, best = i;
								}
							}
						}
				}
				a_dist = std::sqrt(bd);
				return best;
			}

			// every point within a_r of a_q
			template <class F>
			void Within(V3 a_q, float a_r, F&& a_f) const
			{
				const int r = static_cast<int>(std::ceil(a_r / cell_));
				const auto [cx, cy, cz] = Cell(a_q);
				for (int x = -r; x <= r; ++x)
					for (int y = -r; y <= r; ++y)
						for (int z = -r; z <= r; ++z) {
							auto it = cells_.find(Pack(cx + x, cy + y, cz + z));
							if (it == cells_.end()) continue;
							for (auto i : it->second) {
								const float d = (p_[i] - a_q).len();
								if (d < a_r) a_f(i, d);
							}
						}
			}

		private:
			std::tuple<int, int, int> Cell(V3 a) const
			{
				return { static_cast<int>(std::floor(a.x / cell_)), static_cast<int>(std::floor(a.y / cell_)), static_cast<int>(std::floor(a.z / cell_)) };
			}
			static std::uint64_t Pack(int x, int y, int z)
			{
				return (static_cast<std::uint64_t>(x & 0x1FFFFF) << 42) | (static_cast<std::uint64_t>(y & 0x1FFFFF) << 21) | static_cast<std::uint64_t>(z & 0x1FFFFF);
			}
			std::uint64_t Key(V3 a) const
			{
				auto [x, y, z] = Cell(a);
				return Pack(x, y, z);
			}
			const std::vector<V3>&                                   p_;
			float                                                    cell_;
			std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> cells_;
		};

		// a curved surface z = f(x, y) through some of the skin, x and y across the way a part faces
		struct Quadric
		{
			V3    f{}, u{}, v{};
			float cu{ 0 }, cv{ 0 }, co[6]{};
			static void Row(float a_x, float a_y, float* a_r) { a_r[0] = 1, a_r[1] = a_x, a_r[2] = a_y, a_r[3] = a_x * a_x, a_r[4] = a_x * a_y, a_r[5] = a_y * a_y; }
			float Height(float a_x, float a_y) const
			{
				float r[6];
				Row(a_x, a_y, r);
				float z = 0;
				for (int k = 0; k < 6; ++k) z += co[k] * r[k];
				return z;
			}
			// how far a point stands in front of the surface
			float Over(V3 a_p) const { return a_p.dot(f) - Height(a_p.dot(u) - cu, a_p.dot(v) - cv); }
			bool Solve(const std::vector<std::uint32_t>& a_which, const std::vector<V3>& a_pos, const std::vector<bool>* a_keep)
			{
				double m[6][7]{};
				for (std::size_t i = 0; i < a_which.size(); ++i) {
					if (a_keep && !(*a_keep)[i]) continue;
					const V3 p = a_pos[a_which[i]];
					float    r[6];
					Row(p.dot(u) - cu, p.dot(v) - cv, r);
					for (int a = 0; a < 6; ++a) {
						for (int b = 0; b < 6; ++b) m[a][b] += double(r[a]) * r[b];
						m[a][6] += double(r[a]) * p.dot(f);
					}
				}
				for (int c = 0; c < 6; ++c) {
					int best = c;
					for (int r = c + 1; r < 6; ++r)
						if (std::abs(m[r][c]) > std::abs(m[best][c])) best = r;
					if (std::abs(m[best][c]) < 1e-9) return false;
					std::swap(m[c], m[best]);
					for (int r = 0; r < 6; ++r) {
						if (r == c) continue;
						const double k = m[r][c] / m[c][c];
						for (int q = c; q < 7; ++q) m[r][q] -= k * m[c][q];
					}
				}
				for (int c = 0; c < 6; ++c) co[c] = static_cast<float>(m[c][6] / m[c][c]);
				return true;
			}
			bool Fit(const std::vector<std::uint32_t>& a_rim, const std::vector<V3>& a_pos, V3 a_facing)
			{
				if (a_rim.size() < 12) return false;
				f = a_facing;
				u = f.cross(V3{ 0, 0, 1 });
				if (const float l = u.len(); l > 1e-6f) u = u * (1.0f / l); else u = V3{ 1, 0, 0 };
				v = f.cross(u);
				for (auto i : a_rim) cu += a_pos[i].dot(u), cv += a_pos[i].dot(v);
				cu /= static_cast<float>(a_rim.size()), cv /= static_cast<float>(a_rim.size());
				if (!Solve(a_rim, a_pos, nullptr)) return false;
				// again without what stands off it (the fold under a breast)
				double sq = 0;
				std::vector<float> miss(a_rim.size());
				for (std::size_t i = 0; i < a_rim.size(); ++i) miss[i] = Over(a_pos[a_rim[i]]), sq += double(miss[i]) * miss[i];
				const float sd = static_cast<float>(std::sqrt(sq / static_cast<double>(a_rim.size())));
				std::vector<bool> keep(a_rim.size());
				for (std::size_t i = 0; i < a_rim.size(); ++i) keep[i] = std::abs(miss[i]) < 2.0f * sd;
				return Solve(a_rim, a_pos, &keep);
			}
		};

		// the six tetrahedra of a lattice cube, all sharing its main diagonal (corner bits: x 1, y 2, z 4), so
		// neighbouring cubes' faces match
		constexpr int kTets[6][4] = { { 0, 1, 3, 7 }, { 0, 1, 5, 7 }, { 0, 2, 3, 7 }, { 0, 2, 6, 7 }, { 0, 4, 5, 7 }, { 0, 4, 6, 7 } };

		// barycentric weights of q in the tetrahedron a b c d (all four)
		std::array<float, 4> Bary(V3 q, V3 a, V3 b, V3 c, V3 d)
		{
			const V3    e1 = b - a, e2 = c - a, e3 = d - a, r = q - a;
			const float det = e1.dot(e2.cross(e3));
			if (std::abs(det) < 1e-12f) return { -1, -1, -1, -1 };
			const float u = r.dot(e2.cross(e3)) / det, v = e1.dot(r.cross(e3)) / det, w = e1.dot(e2.cross(r)) / det;
			return { 1 - u - v - w, u, v, w };
		}

		// the canal's walls, found by place: which triangles a box or a short segment can touch, and whether a segment goes through one
		// (Moller & Trumbore 1997, its edges counted as hits so a segment can't slip between two triangles)
		struct Walls
		{
			std::vector<std::array<V3, 3>>                           tris;
			float                                                    g{ 0.6f };
			std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> cells;

			std::uint64_t Key(int x, int y, int z) const { return (static_cast<std::uint64_t>(x + 0x100000) << 42) | (static_cast<std::uint64_t>(y + 0x100000) << 21) | static_cast<std::uint64_t>(z + 0x100000); }
			std::array<int, 3> Cell(V3 p) const { return { static_cast<int>(std::floor(p.x / g)), static_cast<int>(std::floor(p.y / g)), static_cast<int>(std::floor(p.z / g)) }; }
			void Build()
			{
				for (std::uint32_t t = 0; t < tris.size(); ++t) {
					const auto& q = tris[t];
					V3          lo{ std::min({ q[0].x, q[1].x, q[2].x }), std::min({ q[0].y, q[1].y, q[2].y }), std::min({ q[0].z, q[1].z, q[2].z }) };
					V3          hi{ std::max({ q[0].x, q[1].x, q[2].x }), std::max({ q[0].y, q[1].y, q[2].y }), std::max({ q[0].z, q[1].z, q[2].z }) };
					const auto  a = Cell(lo), b = Cell(hi);
					for (int z = a[2]; z <= b[2]; ++z)
						for (int y = a[1]; y <= b[1]; ++y)
							for (int x = a[0]; x <= b[0]; ++x) cells[Key(x, y, z)].push_back(t);
				}
			}
			// every triangle whose cell the box touches (a triangle may come more than once)
			template <class F>
			void Near(V3 a_lo, V3 a_hi, F&& a_f) const
			{
				if (cells.empty()) return;
				const auto a = Cell(a_lo), b = Cell(a_hi);
				for (int z = a[2]; z <= b[2]; ++z)
					for (int y = a[1]; y <= b[1]; ++y)
						for (int x = a[0]; x <= b[0]; ++x)
							if (auto it = cells.find(Key(x, y, z)); it != cells.end())
								for (auto t : it->second) a_f(t);
			}
			static bool Through(V3 p, V3 q, const std::array<V3, 3>& t)
			{
				const V3    d = q - p, e1 = t[1] - t[0], e2 = t[2] - t[0], h = d.cross(e2);
				const float det = e1.dot(h);
				if (std::abs(det) < 1e-12f) return false;  // along its plane
				const float inv = 1.0f / det;
				const V3    s = p - t[0];
				const float u = s.dot(h) * inv;
				if (u < -1e-5f || u > 1.0f + 1e-5f) return false;
				const V3    qv = s.cross(e1);
				const float v = d.dot(qv) * inv;
				if (v < -1e-5f || u + v > 1.0f + 1e-5f) return false;
				const float f = e2.dot(qv) * inv;
				return f >= -1e-6f && f <= 1.0f + 1e-6f;
			}
			bool Crosses(V3 p, V3 q) const
			{
				bool hit = false;
				Near({ std::min(p.x, q.x), std::min(p.y, q.y), std::min(p.z, q.z) }, { std::max(p.x, q.x), std::max(p.y, q.y), std::max(p.z, q.z) }, [&](std::uint32_t t) {
					if (!hit && Through(p, q, tris[t])) hit = true;
				});
				return hit;
			}
			bool Touches(V3 a_lo, V3 a_hi) const
			{
				bool hit = false;
				Near(a_lo, a_hi, [&](std::uint32_t t) {
					if (hit) return;
					const auto& q = tris[t];
					hit = std::max({ q[0].x, q[1].x, q[2].x }) >= a_lo.x && std::min({ q[0].x, q[1].x, q[2].x }) <= a_hi.x && std::max({ q[0].y, q[1].y, q[2].y }) >= a_lo.y &&
					      std::min({ q[0].y, q[1].y, q[2].y }) <= a_hi.y && std::max({ q[0].z, q[1].z, q[2].z }) >= a_lo.z && std::min({ q[0].z, q[1].z, q[2].z }) <= a_hi.z;
				});
				return hit;
			}
		};
	}

	namespace
	{
	Result BuildFresh(const Input& a_in)
	{
		const auto start = std::chrono::steady_clock::now();
		auto       lap = start;  // where the time goes, per stage and part (logged at the end)
		std::string timing;
		auto        mark_ = [&](std::string_view a_what) {
			const auto now = std::chrono::steady_clock::now();
			timing += fmt::format(" {} {:.0f}", a_what, std::chrono::duration<double, std::milli>(now - lap).count());
			lap = now;
		};
		Result     out;
		const auto n = a_in.count;
		out.embed.assign(n, Embed{ { 0, 0, 0, 0 }, { 0, 0, 0 }, 0.0f });

		// the vertices: position, skin, and a normal from their triangles
		std::vector<V3>                         pos(n), nrm(n, V3{ 0, 0, 0 });
		std::vector<std::array<float, 4>>       w(n);
		std::vector<std::array<std::uint8_t, 4>> ix(n);
		for (std::uint32_t i = 0; i < n; ++i) {
			const std::uint8_t* v = a_in.verts.data() + static_cast<std::size_t>(i) * a_in.stride;
			std::memcpy(&pos[i], v, 12);
			std::uint16_t h[4];
			std::memcpy(h, v + a_in.skinAt, 8);
			for (int k = 0; k < 4; ++k) w[i][k] = DirectX::PackedVector::XMConvertHalfToFloat(h[k]);
			std::memcpy(ix[i].data(), v + a_in.skinAt + 8, 4);
		}
		std::vector<std::uint64_t> edgeKeys;
		std::vector<float> skinOf(n, 0.0f);  // each vertex's share of the skin
		for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3) {
			const std::uint32_t a = a_in.tris[t], b = a_in.tris[t + 1], c = a_in.tris[t + 2];
			if (a >= n || b >= n || c >= n) continue;
			const V3    e = pos[b] - pos[a], f = pos[c] - pos[a];
			const float third = std::sqrt((e.y * f.z - e.z * f.y) * (e.y * f.z - e.z * f.y) + (e.z * f.x - e.x * f.z) * (e.z * f.x - e.x * f.z) + (e.x * f.y - e.y * f.x) * (e.x * f.y - e.y * f.x)) / 6.0f;
			skinOf[a] += third, skinOf[b] += third, skinOf[c] += third;
		}
		edgeKeys.reserve(a_in.tris.size());
		for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3) {
			const std::uint32_t a = a_in.tris[t], b = a_in.tris[t + 1], c = a_in.tris[t + 2];
			if (a >= n || b >= n || c >= n) continue;
			const V3 f = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
			nrm[a] = nrm[a] + f, nrm[b] = nrm[b] + f, nrm[c] = nrm[c] + f;
			for (auto [p, q] : { std::pair{ a, b }, std::pair{ b, c }, std::pair{ c, a } })
				edgeKeys.push_back((static_cast<std::uint64_t>(std::min(p, q)) << 32) | std::max(p, q));
		}
		std::ranges::sort(edgeKeys);
		// a UV seam is one point of the skin held by two vertices, up to about .01 apart: they have to move alike, or the seam shows the moment the flesh
		// does. They're joined by an edge of no length, so softness and distance cross the seam as if it weren't there. Only open edges can be seams
		{
			std::vector<bool> open(n, false);
			for (std::size_t k = 0; k < edgeKeys.size();) {
				std::size_t e = k + 1;
				while (e < edgeKeys.size() && edgeKeys[e] == edgeKeys[k]) ++e;
				if (e - k == 1) open[static_cast<std::uint32_t>(edgeKeys[k] >> 32)] = open[static_cast<std::uint32_t>(edgeKeys[k])] = true;
				k = e;
			}
			constexpr float kWeld = 0.015f, kWeldCell = 0.02f;
			const auto      key = [](std::int64_t a_x, std::int64_t a_y, std::int64_t a_z) {
                return static_cast<std::uint64_t>(a_x & 0x1FFFFF) | (static_cast<std::uint64_t>(a_y & 0x1FFFFF) << 21) | (static_cast<std::uint64_t>(a_z & 0x1FFFFF) << 42);
			};
			std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> at;
			for (std::uint32_t i = 0; i < n; ++i) {
				if (!open[i]) continue;
				const auto x = static_cast<std::int64_t>(std::floor(pos[i].x / kWeldCell)), y = static_cast<std::int64_t>(std::floor(pos[i].y / kWeldCell)), z = static_cast<std::int64_t>(std::floor(pos[i].z / kWeldCell));
				std::uint32_t twin = ~0u;
				for (std::int64_t ax = x - 1; ax <= x + 1 && twin == ~0u; ++ax)
					for (std::int64_t ay = y - 1; ay <= y + 1 && twin == ~0u; ++ay)
						for (std::int64_t az = z - 1; az <= z + 1 && twin == ~0u; ++az)
							if (auto it = at.find(key(ax, ay, az)); it != at.end())
								for (auto c : it->second)
									if ((pos[c] - pos[i]).len() < kWeld) { twin = c; break; }
				if (twin == ~0u) at[key(x, y, z)].push_back(i);
				else out.twins.emplace_back(twin, i), edgeKeys.push_back((static_cast<std::uint64_t>(twin) << 32) | i);
			}
			for (auto [c, t] : out.twins) nrm[c] = nrm[c] + nrm[t];
			for (auto [c, t] : out.twins) nrm[t] = nrm[c];
			std::ranges::sort(edgeKeys);
		}
		edgeKeys.erase(std::unique(edgeKeys.begin(), edgeKeys.end()), edgeKeys.end());
		std::vector<std::uint32_t> degree(n, 0);
		for (auto e : edgeKeys) ++degree[static_cast<std::uint32_t>(e >> 32)], ++degree[static_cast<std::uint32_t>(e)];
		for (auto& v : nrm)
			if (float l = v.len(); l > 1e-8f) v = v * (1.0f / l);
		// which way the triangles wind: the normals should point away from the body's middle
		{
			V3 mid{ 0, 0, 0 };
			for (auto& p : pos) mid = mid + p;
			mid = mid * (1.0f / std::max(1u, n));
			double out_ = 0;
			for (std::uint32_t i = 0; i < n; ++i) out_ += (pos[i] - mid).dot(nrm[i]);
			if (out_ < 0)
				for (auto& v : nrm) v = v * -1.0f;
		}
		std::vector<std::uint32_t> all(n);
		std::iota(all.begin(), all.end(), 0u);
		const Grid body(pos, all, 3.0f);

		std::vector<V3>            extraPos;
		std::vector<std::uint32_t> extraAll;
		for (const auto& x : a_in.extras)
			for (std::uint32_t i = 0; i < x.count; ++i) {
				float f[3];
				std::memcpy(f, x.verts.data() + std::size_t(i) * x.stride, sizeof f);
				extraAll.push_back(static_cast<std::uint32_t>(extraPos.size()));
				extraPos.push_back({ f[0], f[1], f[2] });
			}
		const Grid extraGrid(extraPos, extraAll, 3.0f);
		// how much each genital vertex is the way in: its weight to the canal's bone and the slit's (the inner lips and hood, VaginaB1 and
		// Clitoral1). The body's skin carries none of these on 3BA, so without them the slit rode the pelvis's coarse cells shut
		std::vector<float> slitW(extraPos.size(), 0.0f);
		std::vector<std::uint32_t> weldOf(extraPos.size(), ~0u);  // a genital shape's open edge: the body vertex it is stitched to
		std::vector<std::uint8_t> rideOf(extraPos.size(), 0);  // diagnostics: 0 nothing, 1 the pelvis, 2 the canal, 3 the body's skin (the seam)
		{
			std::uint32_t at0 = 0;
			for (const auto& x : a_in.extras) {
				std::vector<bool> in(x.boneNames.size());
				for (std::size_t b = 0; b < in.size(); ++b)
					for (const char* m : { "VaginaB1", "Clitoral1", "VaginaDeep1" }) in[b] = in[b] || x.boneNames[b].find(m) != std::string::npos;
				if (x.skinAt + 12 <= x.stride && !x.boneNames.empty())
					for (std::uint32_t i = 0; i < x.count; ++i) {
						const std::uint8_t* v = x.verts.data() + std::size_t(i) * x.stride;
						std::uint16_t       h[4];
						std::uint8_t        b[4];
						std::memcpy(h, v + x.skinAt, 8), std::memcpy(b, v + x.skinAt + 8, 4);
						float s = 0;
						for (int k = 0; k < 4; ++k)
							if (b[k] < in.size() && in[b[k]]) s += DirectX::PackedVector::XMConvertHalfToFloat(h[k]);
						slitW[at0 + i] = std::min(s, 1.0f);
					}
				// painted faintly (3BA's slit is blue in Outfit Studio): by the strongest, as the body's parts are
				float strongest = 0;
				for (std::uint32_t i = 0; i < x.count; ++i) strongest = std::max(strongest, slitW[at0 + i]);
				logger::info("cage: {}: strongest slit weight {:.3f}", x.name, strongest);
				if (strongest > 0.02f)
					for (std::uint32_t i = 0; i < x.count; ++i) slitW[at0 + i] /= strongest;
				at0 += x.count;
			}
		}

		// the canal the pelvis cage is carved along: on 3BA the vagina shape's pocket, the piece of its mesh that goes into the body (the vulva's piece
		// lies on the skin); on a body of one shape (SOMBody) its own skin painted to VaginaDeep1, the canal's bone. Its inside is air, not flesh, so a
		// shaft in it parts the walls instead of pushing a solid. 3BA's anus mesh is a drum lying sideways behind it, not a way in
		Walls                      canalWalls;
		auto&                      canal = canalWalls.tris;
		std::vector<V3>            wallPos;  // its vertices
		std::vector<char>          extraPocket(extraPos.size(), 0);  // per genital-shape vertex: in the pocket piece (the canal tube, not the vulva)
		V3                         canalLo{ 1e30f, 1e30f, 1e30f }, canalHi{ -1e30f, -1e30f, -1e30f };
		{
			std::uint32_t at0 = 0;
			for (const auto& x : a_in.extras) {
				if ((x.name.find("Vagina") != std::string::npos || x.name.find("Canal") != std::string::npos) && !x.tris.empty()) {  // 3BA_Vagina's pocket; BHUNP's own BaseShapeCanal
					std::vector<std::uint32_t> up(x.count);
					std::iota(up.begin(), up.end(), 0u);
					auto root = [&](std::uint32_t a) { while (up[a] != a) a = up[a] = up[up[a]]; return a; };
					auto valid = [&](std::size_t t) { return x.tris[t] < x.count && x.tris[t + 1] < x.count && x.tris[t + 2] < x.count; };
					for (std::size_t t = 0; t + 2 < x.tris.size(); t += 3)
						if (valid(t)) up[root(x.tris[t])] = root(x.tris[t + 1]), up[root(x.tris[t + 1])] = root(x.tris[t + 2]);
					// a piece is the pocket when most of it lies over a unit from the body's skin (the vulva's piece lies on it, a fifth of a unit
					// off). Not which side: two units in, the nearest skin can be a thigh's or the perineum's, facing any way (a body's pocket failed that)
					std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> deep;  // piece -> (vertices deep in, all)
					for (std::uint32_t i = 0; i < x.count; ++i) {
						const V3   q = extraPos[at0 + i];
						float      d = 0;
						const auto v = body.Nearest(q, 8.0f, d);
						auto&      c = deep[root(i)];
						c.first += v == ~0u || d > 1.0f ? 1 : 0, ++c.second;
					}
					auto pocket = [&](std::uint32_t i) { const auto& c = deep[root(i)]; return 2 * c.first >= c.second; };
					for (std::size_t t = 0; t + 2 < x.tris.size(); t += 3) {
						if (!valid(t) || !pocket(x.tris[t])) continue;
						auto& tri = canal.emplace_back(std::array<V3, 3>{ extraPos[at0 + x.tris[t]], extraPos[at0 + x.tris[t + 1]], extraPos[at0 + x.tris[t + 2]] });
						for (auto& q : tri)
							canalLo = { std::min(canalLo.x, q.x), std::min(canalLo.y, q.y), std::min(canalLo.z, q.z) },
							canalHi = { std::max(canalHi.x, q.x), std::max(canalHi.y, q.y), std::max(canalHi.z, q.z) };
					}
					for (std::uint32_t i = 0; i < x.count; ++i)
						if (pocket(i)) wallPos.push_back(extraPos[at0 + i]), extraPocket[at0 + i] = 1;
				}
				at0 += x.count;
			}
		}
		if (canal.empty())
			if (const auto it = std::ranges::find(a_in.boneNames, std::string("VaginaDeep1")); it != a_in.boneNames.end()) {
				const auto        bone = static_cast<std::uint8_t>(it - a_in.boneNames.begin());
				std::vector<char> wall(n, 0);
				for (std::uint32_t i = 0; i < n; ++i) {
					float x = 0;
					for (int k = 0; k < 4; ++k) x += ix[i][k] == bone ? w[i][k] : 0.0f;
					if (x > 0.01f) wall[i] = 1, wallPos.push_back(pos[i]);
				}
				for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3) {
					const auto a = a_in.tris[t], b = a_in.tris[t + 1], c = a_in.tris[t + 2];
					if (a >= n || b >= n || c >= n || !wall[a] || !wall[b] || !wall[c]) continue;
					auto& tri = canal.emplace_back(std::array<V3, 3>{ pos[a], pos[b], pos[c] });
					for (auto& q : tri)
						canalLo = { std::min(canalLo.x, q.x), std::min(canalLo.y, q.y), std::min(canalLo.z, q.z) },
						canalHi = { std::max(canalHi.x, q.x), std::max(canalHi.y, q.y), std::max(canalHi.z, q.z) };
				}
			}
		// the anus's way in, on a body of one shape: the skin behind its ring (Anus2), within a unit of the ring's axis, reached from the ring
		// across the mesh (not the vagina's canal, a couple of units off). Carved like the vagina's, and its own part's walls
		const std::vector<V3> vaginaWall = wallPos;
		std::vector<char>     anusTube(n, 0);
		std::vector<V3>       anusWall;
		V3                    anusC{ 0, 0, 0 }, anusIn{ 0, 0, 1 };
		float                 anusDepth = 0;
		{
			std::vector<float> aw(n, 0.0f);
			float              awMax = 0;
			for (std::uint32_t i = 0; i < n; ++i) {
				for (int k = 0; k < 4; ++k)
					if (ix[i][k] < a_in.boneNames.size() && a_in.boneNames[ix[i][k]].find("Anus2") != std::string::npos) aw[i] += w[i][k];
				awMax = std::max(awMax, aw[i]);
			}
			if (awMax > 0.02f) {
				double sw = 0, cv[3][3]{};
				for (std::uint32_t i = 0; i < n; ++i)
					if (aw[i] > 0.05f * awMax) anusC = anusC + pos[i] * aw[i], sw += aw[i];
				anusC = anusC * static_cast<float>(1.0 / sw);
				for (std::uint32_t i = 0; i < n; ++i)
					if (aw[i] > 0.05f * awMax) {
						const V3     d = pos[i] - anusC;
						const double v[3]{ d.x, d.y, d.z };
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b) cv[a][b] += aw[i] * v[a] * v[b];
					}
				// the ring's flattest way (its smallest spread): the largest of (trace - C)
				const double tr = cv[0][0] + cv[1][1] + cv[2][2];
				double       ax[3]{ 0.3, 0.5, 0.8 };
				for (int it = 0; it < 128; ++it) {
					double nv[3]{};
					for (int a = 0; a < 3; ++a)
						for (int b = 0; b < 3; ++b) nv[a] += ((a == b ? tr : 0.0) - cv[a][b]) * ax[b];
					const double l = std::sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
					if (l < 1e-12) break;
					for (int a = 0; a < 3; ++a) ax[a] = nv[a] / l;
				}
				anusIn = { static_cast<float>(ax[0]), static_cast<float>(ax[1]), static_cast<float>(ax[2]) };
				auto radial = [&](V3 a_q, float a_h) { return (a_q - anusC - anusIn * a_h).len(); };
				int side = 0;  // inward: the side the narrow way in is on
				for (std::uint32_t i = 0; i < n; ++i) {
					const float h = (pos[i] - anusC).dot(anusIn);
					if (std::abs(h) > 0.6f && std::abs(h) < 3.0f && radial(pos[i], h) < 0.9f) side += h > 0 ? 1 : -1;
				}
				if (side < 0) anusIn = anusIn * -1.0f;
				std::vector<char> in(n, 0);
				for (std::uint32_t i = 0; i < n; ++i) {
					const float h = (pos[i] - anusC).dot(anusIn);
					in[i] = aw[i] > 0.3f * awMax || (h > -0.5f && h < 3.0f && radial(pos[i], h) < 0.9f);
				}
				std::vector<char> reach(n, 0);
				for (std::uint32_t i = 0; i < n; ++i) reach[i] = aw[i] > 0.3f * awMax;
				for (bool moved = true; moved;) {
					moved = false;
					for (auto e : edgeKeys) {
						const auto a = static_cast<std::uint32_t>(e >> 32), b = static_cast<std::uint32_t>(e);
						if (reach[a] && !reach[b] && in[b]) reach[b] = 1, moved = true;
						if (reach[b] && !reach[a] && in[a]) reach[a] = 1, moved = true;
					}
				}
				for (std::uint32_t i = 0; i < n; ++i) {
					const float h = (pos[i] - anusC).dot(anusIn);
					if (reach[i] && h > 0.3f) anusTube[i] = 1, anusWall.push_back(pos[i]), anusDepth = std::max(anusDepth, h);
				}
				if (anusWall.size() < 16) anusWall.clear(), std::ranges::fill(anusTube, 0);
				else {
					for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3) {
						const auto a = a_in.tris[t], b = a_in.tris[t + 1], c = a_in.tris[t + 2];
						if (a >= n || b >= n || c >= n || !reach[a] || !reach[b] || !reach[c] || !(anusTube[a] || anusTube[b] || anusTube[c])) continue;
						auto& tri = canal.emplace_back(std::array<V3, 3>{ pos[a], pos[b], pos[c] });
						for (auto& q : tri)
							canalLo = { std::min(canalLo.x, q.x), std::min(canalLo.y, q.y), std::min(canalLo.z, q.z) },
							canalHi = { std::max(canalHi.x, q.x), std::max(canalHi.y, q.y), std::max(canalHi.z, q.z) };
					}
					wallPos.insert(wallPos.end(), anusWall.begin(), anusWall.end());
				}
			}
		}
		canalWalls.Build();
		// inside it: its winding number (Jacobson et al. 2013), which an open mesh still gives cleanly (-0.99 in the pocket, under 0.25 in the flesh)
		auto windingAt = [&](V3 a_q) {
			double w = 0;
			for (const auto& t : canal) {
				const V3     a = t[0] - a_q, b = t[1] - a_q, c = t[2] - a_q;
				const double la = a.len(), lb = b.len(), lc = c.len();
				const double num = a.dot(b.cross(c)), den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
				w += 2.0 * std::atan2(num, den);
			}
			return std::abs(w) / (4.0 * 3.14159265358979);
		};
		// the canal's hole in the lattice: its inside, and the flesh within kPad of its walls. A canal lying closed is narrower than a cell (3BA's
		// is 1 by 1.5 across), and the flesh round it within a cell is one piece that nothing can part; a hole a cell or two across opens, each wall
		// riding the flesh on its own side
		constexpr float kPad = 0.25f;
		std::vector<std::uint32_t> wallAll(wallPos.size());
		std::iota(wallAll.begin(), wallAll.end(), 0u);
		const Grid wallGrid(wallPos, wallAll, 1.0f);
		float      canalPad = kPad;  // set per lattice
		auto            inCanal = [&](V3 a_q) {
			if (canal.empty() || a_q.x < canalLo.x - kPad || a_q.y < canalLo.y - kPad || a_q.z < canalLo.z - kPad || a_q.x > canalHi.x + kPad || a_q.y > canalHi.y + kPad ||
				a_q.z > canalHi.z + kPad)
				return false;
			float d = 0;
			return (canalPad > 0.0f && wallGrid.Nearest(a_q, canalPad, d) != ~0u) || windingAt(a_q) > 0.5;
		};

		// a steep outer edge eases, the core stays: only ever down
		auto ease = [&](std::vector<float>& a_s, int a_times) {
			std::vector<float> sum(n);
			for (int it = 0; it < a_times; ++it) {
				std::ranges::fill(sum, 0.0f);
				for (auto e : edgeKeys) {
					const auto p = static_cast<std::uint32_t>(e >> 32), q = static_cast<std::uint32_t>(e);
					sum[p] += a_s[q], sum[q] += a_s[p];
				}
				for (std::uint32_t i = 0; i < n; ++i)
					if (degree[i]) a_s[i] = std::min(a_s[i], 0.5f * a_s[i] + 0.5f * sum[i] / static_cast<float>(degree[i]));
			}
		};

		// how soft each part's skin is. A physics bone's weight only says where the bone was painted to pull (3BA's stop at 0.73 on a breast, 0.25 on a
		// butt, 0.15 on a belly, around a patch the size of a palm): it marks the part, and the softness is full by about half its strongest weight
		constexpr std::size_t kPartCount = std::size(kParts);
		std::array<std::vector<float>, kPartCount> softOf, markOf;
		for (std::size_t pi = 0; pi < kPartCount; ++pi) {
			const auto&       def = kParts[pi];
			auto&             mark = markOf[pi];
			mark.assign(n, 0.0f);
			for (const auto& group : def.bones) {
				std::vector<bool> bonesIn(a_in.boneNames.size());
				for (std::size_t b = 0; b < a_in.boneNames.size(); ++b)
					for (const char* m : group) bonesIn[b] = bonesIn[b] || a_in.boneNames[b].find(m) != std::string::npos;
				std::vector<float> sum(n, 0.0f);
				float              strongest = 0;
				for (std::uint32_t i = 0; i < n; ++i) {
					float s = 0;
					for (int k = 0; k < 4; ++k)
						if (ix[i][k] < bonesIn.size() && bonesIn[ix[i][k]]) s += w[i][k];
					sum[i] = std::min(s, 1.0f);
					strongest = std::max(strongest, sum[i]);
				}
				if (strongest <= 0.02f) continue;
				for (std::uint32_t i = 0; i < n; ++i) mark[i] = std::max(mark[i], sum[i] / strongest);
			}
			if (std::string_view(def.name) == "anus")
				for (std::uint32_t i = 0; i < n; ++i)
					if (anusTube[i]) mark[i] = 1.0f;
			// the canal on a body whose vagina is its own shape (3BA_Vagina, BHUNP's BaseShapeCanal): the body paints nothing to VaginaDeep1, so
			// its canal part is the body's skin along that shape's pocket (the entrance's rim, where the pocket meets it). Without it there was no
			// canal part, so no middle line, and nothing for the vagina shape to open round or close onto
			if (std::string_view(def.name) == "canal" && std::ranges::all_of(mark, [](float m) { return m <= 0.0f; }) && !vaginaWall.empty()) {
				constexpr float kRim = 1.5f;
				V3              wlo{ 1e30f, 1e30f, 1e30f }, whi{ -1e30f, -1e30f, -1e30f };
				for (const auto& q : vaginaWall)
					wlo = { std::min(wlo.x, q.x), std::min(wlo.y, q.y), std::min(wlo.z, q.z) }, whi = { std::max(whi.x, q.x), std::max(whi.y, q.y), std::max(whi.z, q.z) };
				ParallelFor(static_cast<int>(n), [&](int a_i) {
					const V3& q = pos[a_i];
					if (q.x < wlo.x - kRim || q.y < wlo.y - kRim || q.z < wlo.z - kRim || q.x > whi.x + kRim || q.y > whi.y + kRim || q.z > whi.z + kRim) return;
					float best = 1e30f;
					for (const auto& wv : vaginaWall) best = std::min(best, (wv - q).len());
					if (best < kRim) mark[a_i] = 1.0f - best / kRim;
				});
			}
			if (std::ranges::all_of(mark, [](float m) { return m <= 0.0f; })) mark.clear();
		}
		for (std::size_t pi = 0; pi < kPartCount; ++pi) {
			const auto& def = kParts[pi];
			auto&       mark = markOf[pi];
			if (mark.empty()) continue;
			std::vector<float> soft(n);
			for (std::uint32_t i = 0; i < n; ++i) soft[i] = Smooth((mark[i] - 0.04f) / 0.5f);
			if (def.grow > 0.0f) {
				// a part whose bone covers less than its flesh: out across the skin from the bone's patch, on the side it faces.
				// A mass doesn't grow onto skin another part's bone paints (one cheek over the crack onto the other)
				std::vector<bool> taken(n, false);
				if (def.kind == Kind::Mass || (def.kind == Kind::Surround && !IsLumen(def)))  // nor a surround part onto skin another paints (the pelvis off the canal's walls; the canal, finer, grows over the pelvis's: the entrance and the inner lips)
					for (std::size_t pj = 0; pj < kPartCount; ++pj)
						if (pj != pi && !markOf[pj].empty() && (def.kind == Kind::Mass || kParts[pj].kind == Kind::Surround))
							for (std::uint32_t i = 0; i < n; ++i) taken[i] = taken[i] || (markOf[pj][i] > 0.04f && markOf[pj][i] > mark[i]);
				V3                 facing{ 0, 0, 0 };
				std::vector<float> dist(n, 1e9f);
				for (std::uint32_t i = 0; i < n; ++i)
					if (mark[i] > 0.3f) dist[i] = 0, facing = facing + nrm[i];
				if (float l = facing.len(); l > 1e-6f) facing = facing * (1.0f / l);
				for (bool moved = true; moved;) {
					moved = false;
					for (auto e : edgeKeys) {
						const auto  p = static_cast<std::uint32_t>(e >> 32), q = static_cast<std::uint32_t>(e);
						const float len = (pos[p] - pos[q]).len();
						if (!taken[q] && dist[p] + len < dist[q]) dist[q] = dist[p] + len, moved = true;
						if (!taken[p] && dist[q] + len < dist[p]) dist[p] = dist[q] + len, moved = true;
					}
				}
				for (std::uint32_t i = 0; i < n; ++i) {
					const float g = Smooth(1.0f - (dist[i] - def.grow * 0.45f) / (def.grow * 0.55f)) * (def.kind == Kind::Surround ? 1.0f : Smooth((nrm[i].dot(facing) + 0.2f) / 0.5f));  // canals face every way
					soft[i] = std::max(soft[i], g);
					if (def.kind != Kind::Mass) mark[i] = soft[i];  // a mass keeps its bone's own patch: its rim and wall are the cheek's, not the skin it grew onto
				}
			}
			ease(soft, 6);
			softOf[pi] = std::move(soft);
		}
		// a vertex two parts want rides both, each by its share of their softness, and as soft as both together: where one part's
		// softness fades the next one's takes over, so their cages hand the skin across with no stiff band between them
		// the canal's finer lattice takes the skin it reaches from the pelvis (the entrance, the inner lips): thin flaps on the pelvis's coarse
		// cells, beside the canal carved out of them, were dragged along with its walls
		for (std::size_t pc = 0; pc < kPartCount; ++pc)
			if (IsLumen(kParts[pc]) && !softOf[pc].empty())
				for (std::size_t pp = 0; pp < kPartCount; ++pp)
					if (std::string_view(kParts[pp].name) == "pelvis" && !softOf[pp].empty())
						for (std::uint32_t i = 0; i < n; ++i) softOf[pp][i] *= 1.0f - softOf[pc][i];
		std::vector<float> blend(n, 0.0f), share(n, 1.0f);
		std::vector<int>   owner(n, -1), owner2(n, -1);
		for (std::uint32_t i = 0; i < n; ++i) {
			float first = 0, second = 0;
			for (std::size_t pi = 0; pi < kPartCount; ++pi) {
				if (softOf[pi].empty()) continue;
				const float s = softOf[pi][i];
				if (s > first) second = first, owner2[i] = owner[i], first = s, owner[i] = static_cast<int>(pi);
				else if (s > second) second = s, owner2[i] = static_cast<int>(pi);
			}
			blend[i] = std::min(first + second, 1.0f);
			share[i] = first + second > 1e-6f ? first / (first + second) : 1.0f;
			if (second <= 0.0f) owner2[i] = -1;
		}
		ease(blend, 3);
		// no edge sharper than kEdgeFade units from full to none: where a part ends within a vertex or two (the belly's facing cut at the
		// flank, where the torso turns away), the skin past it takes a ramp down instead, riding the same part, so a sag or a sway
		// bends the skin there instead of folding it along a line
		const std::vector<float> blendCore = blend;  // before the ramp: where the part's middle, facing and spread are taken from
		{
			constexpr float kEdgeFade = 4.0f;
			for (bool moved = true; moved;) {
				moved = false;
				for (auto e : edgeKeys) {
					const auto  p = static_cast<std::uint32_t>(e >> 32), q = static_cast<std::uint32_t>(e);
					const float step = (pos[p] - pos[q]).len() / kEdgeFade;
					for (auto [a, b] : { std::pair{ p, q }, std::pair{ q, p } })
						if (owner[a] >= 0 && blend[a] - step > blend[b] + 1e-4f) {
							if (owner[b] < 0) owner[b] = owner[a], owner2[b] = owner2[a], share[b] = share[a];
							blend[b] = blend[a] - step, moved = true;
						}
				}
			}
		}
		for (auto [c, t] : out.twins) blend[c] = std::min(blend[c], blend[t]);
		for (auto [c, t] : out.twins) blend[t] = blend[c], owner[t] = owner[c], owner2[t] = owner2[c], share[t] = share[c];
		// the same without the ramp past the part's edge: the part as its bones paint it
		auto coreOf = [&](std::uint32_t i, std::size_t pi) {
			const float b = std::min(blendCore[i], blend[i]);
			return owner[i] == static_cast<int>(pi) ? b * share[i] : owner2[i] == static_cast<int>(pi) ? b * (1.0f - share[i]) : 0.0f;
		};
		// how much of a vertex part pi moves
		auto weightOf = [&](std::uint32_t i, std::size_t pi) {
			return owner[i] == static_cast<int>(pi) ? blend[i] * share[i] : owner2[i] == static_cast<int>(pi) ? blend[i] * (1.0f - share[i]) : 0.0f;
		};

		mark_("setup");
		for (std::size_t pi = 0; pi < kPartCount; ++pi) {
			const auto& def = kParts[pi];
			if (a_in.lean) continue;  // the plain skin solver holds the skin, and the opening's map is measured along the pocket's own line
			const auto& mark = markOf[pi];
			int         latticeTries = 0;
			std::vector<std::uint32_t> sel;
			V3                         lo0{ 1e30f, 1e30f, 1e30f }, hi0{ -1e30f, -1e30f, -1e30f };
			V3                         middle{ 0, 0, 0 };
			float                      middleW = 0;
			for (std::uint32_t i = 0; i < n; ++i) {
				const float wi = weightOf(i, pi);
				if (wi <= 0.001f) continue;
				sel.push_back(i);
				const float ci = coreOf(i, pi);
				middle = middle + pos[i] * ci, middleW += ci;
				lo0 = { std::min(lo0.x, pos[i].x), std::min(lo0.y, pos[i].y), std::min(lo0.z, pos[i].z) };
				hi0 = { std::max(hi0.x, pos[i].x), std::max(hi0.y, pos[i].y), std::max(hi0.z, pos[i].z) };
			}
			if (sel.empty()) continue;
			middle = middle * (1.0f / std::max(middleW, 1e-6f));
			const Grid part(pos, sel, 3.0f);
			const bool surround = def.kind == Kind::Surround;
			// the genital shapes ride the pelvis, and the vagina's pocket the canal's fine lattice where that holds it (as a one-shape body's own
			// canal walls do): it opens round a shaft with the lattice, smoothly, not vertex by vertex
			const bool  useExtras = surround && (!IsLumen(def) || std::string_view(def.name) == "canal");
			const float reachS = def.fat > 0.0f ? def.fat : kSurroundReach;           // how deep a surround part's tissue goes
			if (useExtras)
				for (auto& q : extraPos) {
					lo0 = { std::min(lo0.x, q.x), std::min(lo0.y, q.y), std::min(lo0.z, q.z) };
					hi0 = { std::max(hi0.x, q.x), std::max(hi0.y, q.y), std::max(hi0.z, q.z) };
				}

			// the way it faces
			V3 facing{ 0, 0, 0 };
			for (auto i : sel)
				if (mark[i] > 0.5f) facing = facing + nrm[i];
			if (facing.len() < 1e-6f)
				for (auto i : sel) facing = facing + nrm[i] * coreOf(i, pi);
			if (float l = facing.len(); l > 1e-6f) facing = facing * (1.0f / l);

			// what it stands on. The skin around its rim carries on under it as the ribs and hips do, so a curved surface through that skin is where the part
			// would end: within 0.2 units on average of 3BA's own BreastsGone morph, at any breast size, where a sheet stretched across the rim is 2 too deep
			Kind       kind = def.kind;
			Quadric    wall;
			float      flesh = def.fat;  // deepest flesh
			if (kind == Kind::Mass) {
				std::vector<std::uint32_t> rim;
				for (std::uint32_t i = 0; i < n; ++i)
					if (mark[i] > 0.1f && mark[i] < 0.4f && nrm[i].dot(facing) > 0.0f) rim.push_back(i);
				if (wall.Fit(rim, pos, facing)) {
					for (auto i : sel)
						if (mark[i] > 0.04f) flesh = std::max(flesh, std::max(wall.Over(pos[i]), 0.0f) + def.fat);  // the cheek's own: past its rim the wall is a guess
				} else
					kind = Kind::Layer;  // no rim to go by: a layer of flesh under the skin
			}

			// the lattice, on multiples of its spacing so a left part's is the mirror image of its right's; coarsened until its points fit one thread group
			float                                            h = def.cell;
			V3                                               lo{};
			int                                              nx = 0, ny = 0, nz = 0;
			std::vector<std::uint8_t>                        occ;
			std::unordered_map<std::uint64_t, std::uint32_t> corner;
			std::unordered_map<std::uint64_t, float>         depthAt;
			std::unordered_map<std::uint64_t, std::uint8_t>  air;  // lattice nodes in the canal
			auto cellOf = [&](V3 p) {
				return std::array<int, 3>{ std::clamp(static_cast<int>((p.x - lo.x) / h), 0, nx - 1), std::clamp(static_cast<int>((p.y - lo.y) / h), 0, ny - 1),
					std::clamp(static_cast<int>((p.z - lo.z) / h), 0, nz - 1) };
			};
			auto cornerKey = [&](int x, int y, int z) { return (static_cast<std::uint64_t>(x) << 42) | (static_cast<std::uint64_t>(y) << 21) | static_cast<std::uint64_t>(z); };
			auto cornerAt = [&](std::uint64_t key) { return lo + V3{ static_cast<float>(key >> 42) * h, static_cast<float>((key >> 21) & 0x1FFFFF) * h, static_cast<float>(key & 0x1FFFFF) * h }; };
			// how attached a point is, 0 free to above 0.85 riding the bone: everything in front of the wall moves, and only the layer on it rides.
			// A canal's tissue goes by distance from its skin
			auto attached = [&](V3 p) {
				if (surround) {
					float dp = reachS, dx = reachS;
					part.Nearest(p, reachS, dp);
					if (useExtras) extraGrid.Nearest(p, reachS, dx);
					return std::clamp(std::min(dp, dx) / reachS, 0.0f, 1.0f);
				}
				float dr = 0;
				const auto near_ = part.Nearest(p, 64.0f, dr);
				if (near_ == ~0u) return 1.0f;
				auto layer = [&] {
					float      ds = 0;
					const auto v = body.Nearest(p, 64.0f, ds);
					const float under = v != ~0u && (p - pos[v]).dot(nrm[v]) < 0 ? ds : 0.0f, ramp = 1.5f * h;
					return std::clamp((under - (def.fat - ramp)) / ramp, 0.0f, 1.0f);
				};
				float a;
				if (kind == Kind::Mass) {
					a = std::clamp(1.0f - (wall.Over(p) + def.fat) / std::max(1.5f * h, 0.35f * flesh), 0.0f, 1.0f);
					// the skin a mass grew onto (hip, lower back, the thigh under the fold) is a layer of flesh, not the mass
					if (const float own = Smooth(mark[near_] / 0.3f); own < 1.0f) a = own * a + (1.0f - own) * layer();
				} else {
					a = layer();
				}
				// past the rim the part is over, whatever the wall says
				const float rimFade = Smooth(weightOf(near_, pi) / 0.2f) * Smooth(1.0f - (dr - h) / (2.0f * h));
				return std::max(a, 1.0f - rimFade);
			};
			for (int tries = 0; tries < 16; ++tries, h *= 1.12f) {
				++latticeTries;
				const float reach = surround ? reachS + 0.5f : flesh + 2.0f * h + 1.0f;
				canalPad = h >= 0.6f ? kPad : 0.0f;  // a fine lattice parts the walls itself: no hole round them
				lo = { std::floor((lo0.x - reach) / h) * h, std::floor((lo0.y - reach) / h) * h, std::floor((lo0.z - reach) / h) * h };
				const V3 top{ std::ceil((hi0.x + reach) / h) * h, std::ceil((hi0.y + reach) / h) * h, std::ceil((hi0.z + reach) / h) * h };
				nx = std::max(1, static_cast<int>(std::round((top.x - lo.x) / h))), ny = std::max(1, static_cast<int>(std::round((top.y - lo.y) / h))), nz = std::max(1, static_cast<int>(std::round((top.z - lo.z) / h)));
				occ.assign(static_cast<std::size_t>(nx) * ny * nz, 0);
				auto at = [&](int x, int y, int z) -> std::uint8_t& { return occ[(static_cast<std::size_t>(z) * ny + y) * nx + x]; };
				// cells holding a part vertex (every one must land in a tetrahedron): 2 stays whatever else happens
				for (auto i : sel) {
					auto c = cellOf(pos[i]);
					at(c[0], c[1], c[2]) = 2;
				}
				// a smooth ride reads the lattice a cell round each vertex's own: those cells are there too
				if (!surround)
					for (auto i : sel) {
						const auto c = cellOf(pos[i]);
						for (int dz = -1; dz <= 1; ++dz)
							for (int dy = -1; dy <= 1; ++dy)
								for (int dx = -1; dx <= 1; ++dx) {
									const int x = c[0] + dx, y = c[1] + dy, z = c[2] + dz;
									if (x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz && !at(x, y, z)) at(x, y, z) = 2;
								}
					}
				if (useExtras)
					for (auto& q : extraPos) {
						auto c = cellOf(q);
						at(c[0], c[1], c[2]) = 2;
					}
				// and the tissue under them: inside the body (behind the nearest skin), down to the wall and a riding layer on it
				// (slices of it side by side: each cell is its own, and the lookups only read)
				ParallelFor(nz, [&](int z) {
					for (int y = 0; y < ny; ++y)
						for (int x = 0; x < nx; ++x) {
							if (at(x, y, z)) continue;
							const V3 c = lo + V3{ (x + 0.5f) * h, (y + 0.5f) * h, (z + 0.5f) * h };
							float    d = 0, dp = 0;
							auto     v = body.Nearest(c, reach + 2.0f, d);
							if (v == ~0u || (c - pos[v]).dot(nrm[v]) >= 0) continue;
							if (part.Nearest(c, reach + 2.0f, dp) == ~0u) continue;
							if (surround) {
								if (dp >= reachS) continue;
							} else if (kind == Kind::Mass) {
								if (wall.Over(c) <= -def.fat - 2.0f * h || dp >= 2.0f * h + flesh) continue;
							} else if (d >= def.fat + 2.0f * h) continue;
							at(x, y, z) = 1;
						}
				});
				// a cell of only riding points, with nothing moving near it, does nothing
				auto collect = [&] {
					corner.clear();
					for (int z = 0; z < nz; ++z)
						for (int y = 0; y < ny; ++y)
							for (int x = 0; x < nx; ++x)
								if (at(x, y, z))
									for (int b = 0; b < 8; ++b) corner.try_emplace(cornerKey(x + (b & 1), y + ((b >> 1) & 1), z + ((b >> 2) & 1)), 0u);
				};
				collect();
				depthAt.clear();
				std::vector<V3>            movers;
				std::vector<std::uint32_t> moverIds;
				{
					// each corner's attachment on its own (side by side), then kept in the map's order
					std::vector<std::uint64_t> keys;
					keys.reserve(corner.size());
					for (auto& [key, idx] : corner) keys.push_back(key);
					std::vector<float> att(keys.size());
					ParallelFor(static_cast<int>(keys.size()), [&](int i) { att[i] = attached(cornerAt(keys[i])); });
					for (std::size_t i = 0; i < keys.size(); ++i) {
						depthAt[keys[i]] = att[i];
						if (att[i] <= 0.85f) moverIds.push_back(static_cast<std::uint32_t>(movers.size())), movers.push_back(cornerAt(keys[i]));
					}
				}
				if (!surround) {
					const Grid moving(movers, moverIds, std::max(3.0f, 2.0f * h));
					ParallelFor(nz, [&](int z) {
						for (int y = 0; y < ny; ++y)
							for (int x = 0; x < nx; ++x) {
								if (at(x, y, z) != 1) continue;
								float d = 0;
								if (moving.Nearest(lo + V3{ (x + 0.5f) * h, (y + 0.5f) * h, (z + 0.5f) * h }, 3.0f * h, d) == ~0u) at(x, y, z) = 0;
							}
					});
					collect();
				}
				// the canal's air: a cell all in it, holding no vertex, is no flesh
				air.clear();
				if (surround && !canal.empty()) {
					for (auto& [key, idx] : corner)
						if (inCanal(cornerAt(key))) air.emplace(key, std::uint8_t(1));
					bool dropped = false;
					for (int z = 0; z < nz; ++z)
						for (int y = 0; y < ny; ++y)
							for (int x = 0; x < nx; ++x) {
								if (at(x, y, z) != 1) continue;
								bool all = true;
								for (int b = 0; b < 8 && all; ++b) all = air.contains(cornerKey(x + (b & 1), y + ((b >> 1) & 1), z + ((b >> 2) & 1)));
								if (all) at(x, y, z) = 0, dropped = true;
							}
					if (dropped) collect();
				}
				const std::uint32_t limit = surround ? kMaxPoints : std::min(kMaxPoints, std::max(a_in.softMaxPoints, 256u));
				if (corner.size() < limit) break;  // one more for its base
				// too many: skip the steps it can't fit in. Points go at most as 1/h^3, so this shouldn't jump past a spacing that would
				// have fitted, and it stays on the same steps of 1.12 (a left part still mirrors its right)
				for (float need = std::cbrt(static_cast<float>(corner.size()) / limit); need > 1.12f * 1.0001f && tries + 1 < 16; need /= 1.12f) h *= 1.12f, ++tries;
			}
			mark_(fmt::format("| {}: lattice ({} tries, {}x{}x{} cells)", def.name, latticeTries, nx, ny, nz));
			if (corner.size() >= kMaxPoints) {
				logger::warn("cage: {} needs {} points even coarse; skipped", def.name, corner.size());
				continue;
			}

			Part pr{ def.name, static_cast<std::uint32_t>(out.points.size()), 0, static_cast<std::uint32_t>(out.tets.size()), 0, 0, h, surround };
			// the skin of a point: the weights of the vertices around it, nearer ones counting more, cut to the strongest four.
			// One nearest vertex's weights jumped between neighbouring points and crumpled the surface between them
			auto addPoint = [&](V3 p, float a_depth) {
				const auto idx = static_cast<std::uint32_t>(out.points.size());
				float      d = 0;
				auto       v = body.Nearest(p, 64.0f, d);
				out.points.push_back({ p.x, p.y, p.z, a_depth });
				std::unordered_map<std::uint8_t, float> acc;
				const float                             r = std::max(1.5f * h, d * 1.25f);
				body.Within(p, r, [&](std::uint32_t i, float di) {
					const float f = (1.0f - di / r) * (1.0f - di / r);
					for (int k = 0; k < 4; ++k)
						if (w[i][k] > 0) acc[ix[i][k]] += f * w[i][k];
				});
				std::vector<std::pair<float, std::uint8_t>> top;
				for (auto [b, x] : acc) top.emplace_back(x, b);
				std::ranges::sort(top, std::greater<>());
				std::array<std::uint8_t, 4> pb{};
				std::array<float, 4>        pw{ 1, 0, 0, 0 };
				if (!top.empty()) {
					float sum = 0;
					for (std::size_t k = 0; k < std::min<std::size_t>(4, top.size()); ++k) sum += top[k].first;
					for (std::size_t k = 0; k < 4; ++k) {
						pb[k] = k < top.size() ? top[k].second : 0;
						pw[k] = k < top.size() && sum > 0 ? top[k].first / sum : 0;
					}
				} else if (v != ~0u) {
					pb = ix[v], pw = w[v];
				}
				out.pointBones.push_back(pb);
				out.pointWeights.push_back(pw);
				return idx;
			};
			std::uint32_t moving = 0;
			for (auto& [key, idx] : corner) {
				const float a = depthAt.at(key);
				moving += a <= 0.85f ? 1 : 0;
				idx = addPoint(cornerAt(key), a);
			}
			// neighbours (face and edge), for the coupling that makes the part move as one
			out.nbrs.resize(out.points.size());
			for (auto& [key, idx] : corner) {
				auto&     nb = out.nbrs[idx];
				nb.fill(~0u);
				const int x = static_cast<int>(key >> 42), y = static_cast<int>((key >> 21) & 0x1FFFFF), z = static_cast<int>(key & 0x1FFFFF);
				// 10 points 4 cells away, then 10 at 2 (the solver's long reach); ~0 where the lattice has none
				static constexpr int kDir[10][3] = { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 }, { 1, 1, 0 }, { -1, 1, 0 }, { 1, -1, 0 }, { -1, -1, 0 } };
				for (int level = 0; level < 2; ++level)
					for (int k = 0; k < 10; ++k) {
						const int r = level == 0 ? 4 : 2, gx = x + kDir[k][0] * r, gy = y + kDir[k][1] * r, gz = z + kDir[k][2] * r;
						if (gx < 0 || gy < 0 || gz < 0) continue;
						// none across the canal: its far wall isn't this one's flesh
						bool across = !air.empty() && air.contains(key) && air.contains(cornerKey(gx, gy, gz));
						for (int st = 1; st < r && !across && !air.empty(); ++st) across = air.contains(cornerKey(x + kDir[k][0] * st, y + kDir[k][1] * st, z + kDir[k][2] * st));
						if (across) continue;
						if (auto it = corner.find(cornerKey(gx, gy, gz)); it != corner.end()) {
							if (surround && !canal.empty() && canalWalls.Crosses(cornerAt(key), cornerAt(it->first))) continue;  // nor through its walls where it lies closed
							nb[level * 10 + k] = it->second;
						}
					}
			}
			// the part's base: a point of no tetrahedron behind its wall, as far back as the part is wide, that contacts press toward. On the wall itself
			// the way in at the part's edge would be sideways along the body
			float spread = 0;
			for (auto i : sel) spread += (pos[i] - middle).len() * coreOf(i, pi);
			spread /= std::max(middleW, 1e-6f);
			pr.basePt = addPoint(middle - facing * std::max(spread, 2.0f), 1.0f);
			out.nbrs.emplace_back().fill(~0u);
			// the canal's own line down its middle (points of no tetrahedron, skinned with its walls): a shaft opens the canal round it, and the
			// line follows the shaft. Opened round the shaft's own axis instead, a shaft running a unit off the canal's middle (most do, deep in)
			// cut through the wall on that side
			std::uint32_t lumenFirst = 0, lumenCount = 0;
			const std::vector<V3>& lw = std::string_view(def.name) == "anus" ? anusWall : vaginaWall;  // the anus: along its ring's axis
			if (IsLumen(def) && lw.size() >= 16) {
				V3 c0{ 0, 0, 0 };
				for (const auto& q : lw) c0 = c0 + q;
				c0 = c0 * (1.0f / static_cast<float>(lw.size()));
				double cv[3][3]{};
				for (const auto& q : lw) {
					const V3     dq = q - c0;
					const double v[3]{ dq.x, dq.y, dq.z };
					for (int i = 0; i < 3; ++i)
						for (int j = 0; j < 3; ++j) cv[i][j] += v[i] * v[j];
				}
				double ax[3]{ 0.0, 0.0, 1.0 };
				for (int it = 0; it < 64; ++it) {
					double nv[3]{};
					for (int i = 0; i < 3; ++i)
						for (int j = 0; j < 3; ++j) nv[i] += cv[i][j] * ax[j];
					const double l = std::sqrt(nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]);
					if (l < 1e-12) break;
					for (int i = 0; i < 3; ++i) ax[i] = nv[i] / l;
				}
				const V3 axis = std::string_view(def.name) == "anus" ? anusIn : V3{ static_cast<float>(ax[0]), static_cast<float>(ax[1]), static_cast<float>(ax[2]) };
				float    tmin = 1e30f, tmax = -1e30f;
				for (const auto& q : lw) tmin = std::min(tmin, (q - c0).dot(axis)), tmax = std::max(tmax, (q - c0).dot(axis));
				constexpr int                kLumen = 10;
				std::array<V3, kLumen>       sum{};
				std::array<float, kLumen>    cnt{};
				for (const auto& q : lw) {
					const int k = std::clamp(static_cast<int>(((q - c0).dot(axis) - tmin) / std::max(tmax - tmin, 1e-3f) * kLumen), 0, kLumen - 1);
					sum[k] = sum[k] + q, cnt[k] += 1.0f;
				}
				lumenFirst = static_cast<std::uint32_t>(out.points.size());
				for (int k = 0; k < kLumen; ++k)
					if (cnt[k] > 0.0f) addPoint(sum[k] * (1.0f / cnt[k]), 1.0f), out.nbrs.emplace_back().fill(~0u), ++lumenCount;
			}
			pr.points = static_cast<std::uint32_t>(out.points.size()) - pr.firstPoint;
			pr.moving = moving;

			// the right side's tetrahedra are the mirror image of the left's, so a press on one behaves as on the other
			const int flipX = middle.x > 0.5f ? 1 : 0;
			auto      at = [&](int x, int y, int z) { return occ[(static_cast<std::size_t>(z) * ny + y) * nx + x]; };
			auto      P = [&](std::uint32_t i) { return V3{ out.points[i][0], out.points[i][1], out.points[i][2] }; };
			// the canal's air holds no flesh: a tetrahedron in it is left out
			std::unordered_map<std::size_t, std::array<std::int32_t, 6>> cellTets;  // a cell's tetrahedra in out.tets (-1: the canal's air took it)
			std::vector<std::uint32_t>                                   cut;       // the points of the tetrahedra it took
			for (int z = 0; z < nz; ++z)
				for (int y = 0; y < ny; ++y)
					for (int x = 0; x < nx; ++x) {
						if (!at(x, y, z)) continue;
						std::uint32_t c[8];
						for (int b = 0; b < 8; ++b) c[b] = corner.at(cornerKey(x + (b & 1), y + ((b >> 1) & 1), z + ((b >> 2) & 1)));
						auto& ids = cellTets[(static_cast<std::size_t>(z) * ny + y) * nx + x];
						for (int t = 0; t < 6; ++t) {
							const std::array<std::uint32_t, 4> q{ c[kTets[t][0] ^ flipX], c[kTets[t][1] ^ flipX], c[kTets[t][2] ^ flipX], c[kTets[t][3] ^ flipX] };
							const V3 mid = (P(q[0]) + P(q[1]) + P(q[2]) + P(q[3])) * 0.25f;
							float    toWall = 1e9f;
							// a fine lattice keeps the tetrahedra the walls pass through (the split parts the two sides where they meet): only those
							// well inside the canal are air, so every wall vertex has flesh round it
							if (!air.empty() && inCanal(mid) && (canalPad > 0.0f || wallGrid.Nearest(mid, 0.6f * h, toWall) == ~0u)) {
								ids[t] = -1, ++out.carved;
								cut.insert(cut.end(), q.begin(), q.end());
								continue;
							}
							ids[t] = static_cast<std::int32_t>(out.tets.size());
							out.tets.push_back(q);
						}
					}
			pr.tets = static_cast<std::uint32_t>(out.tets.size()) - pr.firstTet;
			mark_("tets");
			// and the walls apart (the virtual node algorithm, Molino, Bao & Fedkiw 2004): around a point the air cut, the tetrahedra left that
			// meet face to face are one piece of flesh; a point in two pieces (both walls, where the canal is a cell or two across) gets a copy for each
			// past the first, so a shaft parting one wall doesn't drag the other
			if (!cut.empty()) {
				std::ranges::sort(cut);
				cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
				std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> star;
				for (auto t = pr.firstTet; t < static_cast<std::uint32_t>(out.tets.size()); ++t)
					for (auto v : out.tets[t])
						if (std::ranges::binary_search(cut, v)) star[v].push_back(t);
				for (auto v : cut) {
					const auto it = star.find(v);
					if (it == star.end()) continue;
					const auto&                L = it->second;
					std::vector<std::uint32_t> up(L.size());
					std::iota(up.begin(), up.end(), 0u);
					auto root = [&](std::uint32_t a) { while (up[a] != a) a = up[a] = up[up[a]]; return a; };
					for (std::uint32_t a = 0; a < L.size(); ++a)
						for (std::uint32_t b = a + 1; b < L.size(); ++b) {
							int common = 0;
							for (auto i : out.tets[L[a]])
								for (auto j : out.tets[L[b]]) common += i == j;
							if (common >= 3) up[root(a)] = root(b);
						}
					const std::uint32_t                              first = root(0);
					std::unordered_map<std::uint32_t, std::uint32_t> copyOf;
					for (std::uint32_t a = 0; a < L.size(); ++a) {
						const auto g = root(a);
						if (g == first) continue;
						auto [c, fresh] = copyOf.try_emplace(g, 0u);
						if (fresh) {
							const float depth = out.points[v][3];
							c->second = addPoint(P(v), depth);
							out.nbrs.emplace_back().fill(~0u);
							++out.split, pr.moving += depth <= 0.85f ? 1 : 0;
						}
						for (auto& i : out.tets[L[a]])
							if (i == v) i = c->second;
					}
				}
				pr.points = static_cast<std::uint32_t>(out.points.size()) - pr.firstPoint;
			}
			// the tetrahedron that holds a point best: its cell's, or where the air took the cell's, its neighbours' too (a wall rides its own flesh)
			// a_reach: how many cells out to look past a cut cell (the canal's air). A genital shape's pocket wall lies inside the air, up to a few
			// cells from flesh: left unheld it stayed put while the walls round it moved, and tore
			auto holder = [&](V3 a_q, std::array<int, 3> a_c, Embed& a_e, int a_reach = 1) {
				float bestMin = -1e30f;
				bool  cutHere = false;
				for (int r = 0; r <= a_reach; ++r) {
					if (r >= 1 && (bestMin >= -1e-3f || (!cutHere && (a_reach <= 1 || bestMin > -1e29f)))) break;  // held, or near flesh with no cut: done; nothing yet: look further
					for (int dz = -r; dz <= r; ++dz)
						for (int dy = -r; dy <= r; ++dy)
							for (int dx = -r; dx <= r; ++dx) {
								const int x = a_c[0] + dx, y = a_c[1] + dy, z = a_c[2] + dz;
								if (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz) continue;
								const auto it = cellTets.find((static_cast<std::size_t>(z) * ny + y) * nx + x);
								if (it == cellTets.end()) continue;
								for (auto id : it->second) {
									if (id < 0) {
										cutHere |= r == 0;
										continue;
									}
									const auto& q = out.tets[id];
									auto        b = Bary(a_q, P(q[0]), P(q[1]), P(q[2]), P(q[3]));
									const float m = std::min({ b[0], b[1], b[2], b[3] });
									if (m > bestMin) bestMin = m, a_e = { { q[0], q[1], q[2], q[3] }, { b[0], b[1], b[2] }, a_e.blend };
								}
							}
				}
				return bestMin;
			};

			// each part vertex in the tetrahedron of its cube that holds it best
			for (auto i : sel) {
				Embed e{};
				e.blend = weightOf(i, pi);
				if (surround) {  // a canal's walls each ride their own side, which a smooth ride over the lattice round them would blend back together
					const float bestMin = holder(pos[i], cellOf(pos[i]), e);
					if (bestMin < -1e-3f && !inCanal(pos[i])) ++out.unplaced;  // a canal's wall (one-shape bodies) rides the flesh beside its hole: not a miss
				} else {
					const V3 g = (pos[i] - lo) * (1.0f / h);
					e.idx[0] = pr.firstPoint, e.idx[1] = kSpline, e.idx[2] = e.idx[3] = 0;
					e.bary[0] = g.x, e.bary[1] = g.y, e.bary[2] = g.z;
				}
				++pr.vertices;
				pr.area += skinOf[i];
				// the stronger part's tetrahedron first, the other's second
				auto& slot = out.embed[i];
				if (owner[i] == static_cast<int>(pi)) std::copy_n(e.idx, 4, slot.idx), std::copy_n(e.bary, 3, slot.bary), slot.blend = e.blend;
				else std::copy_n(e.idx, 4, slot.idx2), std::copy_n(e.bary, 3, slot.bary2), slot.blend2 = e.blend;
			}
			if (useExtras && IsLumen(def)) {
				// the canal: over the pelvis's ride, each genital vertex a canal tetrahedron holds (all but a sliver outside it)
				std::uint32_t at0 = 0;
				for (const auto& x : a_in.extras) {
					auto it = std::ranges::find_if(out.extraEmbed, [&](const auto& a_e) { return a_e.first == x.name && a_e.second.size() == x.count; });
					if (it != out.extraEmbed.end())
						for (std::uint32_t i = 0; i < x.count; ++i) {
							const V3 q = extraPos[at0 + i];
							Embed    e{ { 0, 0, 0, 0 }, { 0, 0, 0 }, 1.0f };
							if (holder(q, cellOf(q), e) >= -0.15f) it->second[i] = e, rideOf[at0 + i] = 2;
						}
					at0 += x.count;
				}
			} else if (useExtras) {
				std::uint32_t at0 = 0;
				for (const auto& x : a_in.extras) {
					std::vector<Embed> em(x.count, Embed{ { 0, 0, 0, 0 }, { 0, 0, 0 }, 0.0f });
					for (std::uint32_t i = 0; i < x.count; ++i) {
						const V3 q = extraPos[at0 + i];
						em[i].blend = 1.0f;
						if (holder(q, cellOf(q), em[i], 4) < -1e29f) {
							em[i].blend = 0.0f;
							continue;
						}
						// at the seam it moves exactly as the body's skin it touches; away from the seam, fully
						float d = 0;
						if (auto v = body.Nearest(q, 2.0f, d); v != ~0u) em[i].blend = std::max(weightOf(v, pi), d / 2.0f);
						if (em[i].blend > 0.0f) rideOf[at0 + i] = 1;
					}
					at0 += x.count;
					out.extraEmbed.emplace_back(x.name, std::move(em));
				}
			}
			// its lattice, corner by corner, for the smooth ride
			auto& grid = out.grids.emplace_back(std::array<std::uint32_t, 4>{ 0, 0, 0, 0 });
			if (surround && lumenCount > 1) grid = { lumenFirst, lumenCount, std::string_view(def.name) == "anus" ? 1u : 0u, 0 };  // z 1: a sphincter (its opening spreads, see expandL)  // a canal: its middle line's points (its vertices ride tetrahedra)
			if (!surround) {
				const std::uint32_t cx = nx + 1, cy = ny + 1, cz = nz + 1;
				grid = { static_cast<std::uint32_t>(out.gridPts.size()), cx, cy, cz };
				out.gridPts.resize(out.gridPts.size() + static_cast<std::size_t>(cx) * cy * cz, ~0u);
				for (auto& [key, idx] : corner) {
					const auto x = static_cast<std::uint32_t>(key >> 42), y = static_cast<std::uint32_t>((key >> 21) & 0x1FFFFF), z = static_cast<std::uint32_t>(key & 0x1FFFFF);
					out.gridPts[grid[0] + (static_cast<std::size_t>(z) * cy + y) * cx + x] = idx;
				}
			}
			out.parts.push_back(pr);
			mark_("rest");
		}
		for (auto [c, t] : out.twins) out.embed[t] = out.embed[c];
		// a genital shape where it meets the body moves exactly as the body's skin there: each of its vertices within kSeam of the body's skin
		// takes that skin vertex's own ride. Riding the pelvis's coarse cells on its own, the seam opened as the body's skin moved round a shaft.
		// Deeper in (its pocket, its inner lips) it keeps its own ride: the canal's lattice where that holds it, else the pelvis's
		{
			constexpr float kSeam = 0.6f, kDeep = 2.0f;
			std::uint32_t   at0 = 0;
			for (const auto& x : a_in.extras) {
				auto it = std::ranges::find_if(out.extraEmbed, [&](const auto& a_e) { return a_e.first == x.name && a_e.second.size() == x.count; });
				if (it == out.extraEmbed.end()) it = out.extraEmbed.insert(out.extraEmbed.end(), { x.name, std::vector<Embed>(x.count, Embed{ { 0, 0, 0, 0 }, { 0, 0, 0 }, 0.0f }) });
				auto& em = it->second;
				// its open edge, where it is stitched to the body (an edge one triangle uses), and the ring next to it: lying on the skin
				// isn't enough, the whole vulva piece does (1649 of 3BA_Vagina's 1905 vertices took the body's coarse ride that way)
				std::vector<char> edge(x.count, 0);
				{
					std::unordered_map<std::uint64_t, int> uses;
					auto key = [](std::uint32_t a, std::uint32_t b) { return a < b ? (std::uint64_t(a) << 32 | b) : (std::uint64_t(b) << 32 | a); };
					for (std::size_t t = 0; t + 2 < x.tris.size(); t += 3)
						for (int k = 0; k < 3; ++k) ++uses[key(x.tris[t + k], x.tris[t + (k + 1) % 3])];
					for (auto [k, u] : uses)
						if (u == 1 && (k >> 32) < x.count && std::uint32_t(k) < x.count) edge[k >> 32] = edge[std::uint32_t(k)] = 2;
					for (std::size_t t = 0; t + 2 < x.tris.size(); t += 3) {
						const std::uint32_t a = x.tris[t], b = x.tris[t + 1], c = x.tris[t + 2];
						if (a >= x.count || b >= x.count || c >= x.count) continue;
						if (edge[a] == 2 || edge[b] == 2 || edge[c] == 2)
							for (auto q : { a, b, c }) edge[q] = std::max<char>(edge[q], 1);
					}
				}
				for (std::uint32_t i = 0; i < x.count; ++i) {
					float      d = 0;
					const auto v = body.Nearest(extraPos[at0 + i], kDeep, d);
					if (v != ~0u && d <= kSeam && edge[i]) {
						em[i] = out.embed[v], rideOf[at0 + i] = 3;
						if (edge[i] == 2) weldOf[at0 + i] = v;
						continue;
					}
				}
				{  // the body's open edge at this seam, the vertices no weld picked: each to its nearest open-edge vertex of this shape
					std::vector<char> bodyEdge(n, 0), taken(n, 0);
					{
						// edges counted by place, not index: a UV seam stores its vertices twice, and by index every seam edge looked open, so the
						// body's UV seams near the opening were pinned to follow it (a lip along the seam between the thigh and the labia majora)
						std::vector<std::uint32_t>                       same(n);
						std::unordered_map<std::uint64_t, std::uint32_t> at;
						const auto q = [](float f) { return std::uint64_t(std::int64_t(std::lround(f * 1000.0f)) & 0x1FFFFF); };
						for (std::uint32_t v = 0; v < n; ++v) same[v] = at.try_emplace(q(pos[v].x) | q(pos[v].y) << 21 | q(pos[v].z) << 42, v).first->second;
						std::unordered_map<std::uint64_t, int> uses;
						auto key = [](std::uint32_t a, std::uint32_t b) { return a < b ? (std::uint64_t(a) << 32 | b) : (std::uint64_t(b) << 32 | a); };
						for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3)
							for (int k = 0; k < 3; ++k)
								if (const std::uint32_t a = a_in.tris[t + k], b = a_in.tris[t + (k + 1) % 3]; a < n && b < n && same[a] != same[b]) ++uses[key(same[a], same[b])];
						std::vector<char> open(n, 0);
						for (auto [k, u] : uses)
							if (u == 1) open[k >> 32] = open[std::uint32_t(k)] = 1;
						for (std::uint32_t v = 0; v < n; ++v) bodyEdge[v] = open[same[v]];
					}
					for (std::uint32_t i = 0; i < x.count; ++i)
						if (weldOf[at0 + i] != ~0u && weldOf[at0 + i] < n) taken[weldOf[at0 + i]] = 1;
					std::vector<std::array<std::uint32_t, 2>> fol;
					for (std::uint32_t v = 0; v < n; ++v) {
						if (!bodyEdge[v] || taken[v]) continue;
						float          bd = kSeam;
						std::uint32_t  bi = ~0u;
						for (std::uint32_t i = 0; i < x.count; ++i)
							if (edge[i] == 2)
								if (const float dd = (extraPos[at0 + i] - pos[v]).len(); dd < bd) bd = dd, bi = i;
						if (bi != ~0u) fol.push_back({ v, bi });
					}
					logger::info("cage: {}: {} more body vertices on its seam follow it", x.name, fol.size());
					out.follow.push_back({ x.name, std::move(fol) });
				}
				at0 += x.count;
			}
		}
		{
			std::uint32_t at0 = 0;
			for (const auto& x : a_in.extras) {
				std::uint32_t all[4]{}, slit[4]{}, slitN = 0;
				for (std::uint32_t i = 0; i < x.count; ++i) {
					++all[rideOf[at0 + i]];
					if (slitW[at0 + i] > 0.3f) ++slit[rideOf[at0 + i]], ++slitN;
				}
				{
					std::string names;
					for (const auto& b : x.boneNames) names += b + ",";
					logger::info("cage: {}: stride {}, skin at {}, {} bones: {}", x.name, x.stride, x.skinAt, x.boneNames.size(), names);
				}
				logger::info("cage: {} rides: canal {}, pelvis {}, body skin {}, nothing {}; its slit/pocket ({} weighted to VaginaB1/Clitoral1/VaginaDeep1): canal {}, pelvis {}, body skin {}, nothing {}",
					x.name, all[2], all[1], all[3], all[0], slitN, slit[2], slit[1], slit[3], slit[0]);
				at0 += x.count;
			}
		}
		// the opening's coordinates (see Result::opening): every vertex near the canal, of the body and of the genital shapes, placed round
		// the canal's middle line by how far in it is, where along the slit and how far across it. A shaft unzips the slit from these (the
		// shader's openOf), the same map for both shapes, so where they meet they move as one
		{
			int pc = -1;
			for (std::size_t k = 0; k < out.parts.size(); ++k)
				if (out.parts[k].name == "canal") pc = static_cast<int>(k);
			bool anySlit = false;
			for (float s_ : slitW) anySlit = anySlit || s_ > 0.3f;
			// the middle line: the canal lattice's, or with no lattice (lean) the pocket's own: its walls' middle per half unit along their
			// main axis, eased, and carried 2.5 units on out of the mouth (the end nearer the slit) so the slit lies on it, not past its end
			std::vector<V3> P;
			if (pc >= 0 && out.grids[pc][1] > 1) {
				const std::uint32_t first = out.grids[pc][0];
				for (std::uint32_t j = 0; j < out.grids[pc][1]; ++j) P.push_back({ out.points[first + j][0], out.points[first + j][1], out.points[first + j][2] });
			} else if (a_in.lean && vaginaWall.size() > 8) {
				V3 m{ 0, 0, 0 };
				for (const auto& q : vaginaWall) m = m + q;
				m = m * (1.0f / vaginaWall.size());
				double cw[3][3]{};
				for (const auto& q : vaginaWall) {
					const V3    d = q - m;
					const float a3[3]{ d.x, d.y, d.z };
					for (int r = 0; r < 3; ++r)
						for (int k = 0; k < 3; ++k) cw[r][k] += double(a3[r]) * a3[k];
				}
				V3 ax{ 0.3f, 0.5f, 0.8f };
				for (int it = 0; it < 50; ++it) {
					const V3    mv{ float(cw[0][0] * ax.x + cw[0][1] * ax.y + cw[0][2] * ax.z), float(cw[1][0] * ax.x + cw[1][1] * ax.y + cw[1][2] * ax.z), float(cw[2][0] * ax.x + cw[2][1] * ax.y + cw[2][2] * ax.z) };
					const float l = mv.len();
					if (l < 1e-12f) break;
					ax = mv * (1.0f / l);
				}
				V3       sc{ 0, 0, 0 };
				unsigned sn = 0;
				for (std::size_t i = 0; i < extraPos.size(); ++i)
					if (slitW[i] > 0.3f) sc = sc + extraPos[i], ++sn;
				float lo = 1e30f, hi = -1e30f;
				for (const auto& q : vaginaWall) lo = std::min(lo, (q - m).dot(ax)), hi = std::max(hi, (q - m).dot(ax));
				if (sn && (sc * (1.0f / sn) - m).dot(ax) > 0) ax = ax * -1.0f, std::swap(lo, hi), lo = -lo, hi = -hi;  // the mouth at lo
				const int nb = std::max(2, int((hi - lo) / 0.5f) + 1);
				std::vector<V3>       mid(nb, V3{ 0, 0, 0 });
				std::vector<unsigned> mc(nb, 0);
				for (const auto& q : vaginaWall) {
					const int k = std::clamp(int(((q - m).dot(ax) - lo) / 0.5f), 0, nb - 1);
					mid[k] = mid[k] + q, ++mc[k];
				}
				std::vector<V3> line;
				for (int k = 0; k < nb; ++k)
					if (mc[k]) line.push_back(mid[k] * (1.0f / mc[k]));
				for (int pass = 0; pass < 3 && line.size() > 2; ++pass) {
					std::vector<V3> e = line;
					for (std::size_t k = 1; k + 1 < line.size(); ++k) e[k] = (line[k - 1] + line[k] * 2.0f + line[k + 1]) * 0.25f;
					line = e;
				}
				if (line.size() > 1) {
					V3          out_ = line[0] - line[1];
					const float lo_ = out_.len();
					if (lo_ > 1e-6f) P.push_back(line[0] + out_ * (2.5f / lo_));
					P.insert(P.end(), line.begin(), line.end());
				}
				logger::info("cage: opening: the pocket's own middle line, {} points, {} wall vertices (no lattice)", P.size(), vaginaWall.size());
			}
			if (P.size() > 1 && anySlit) {
				const std::uint32_t cnt = static_cast<std::uint32_t>(P.size());
				std::vector<float>  arc(cnt, 0.0f);
				for (std::uint32_t j = 1; j < cnt; ++j) arc[j] = arc[j - 1] + (P[j] - P[j - 1]).len();
				// the nearest place on the middle line: its point, the line's way there, how far along, and how far past an end
				auto onLine = [&](V3 a_q, V3& a_c, V3& a_dir, float& a_s, float& a_past) {
					float best = 1e30f;
					for (std::uint32_t j = 1; j < cnt; ++j) {
						const V3    sg = P[j] - P[j - 1];
						const float ls = std::max(sg.dot(sg), 1e-8f), tr = (a_q - P[j - 1]).dot(sg) / ls, t = std::clamp(tr, 0.0f, 1.0f);
						const V3    c = P[j - 1] + sg * t;
						const float d = (a_q - c).len();
						if (d < best) {
							best = d, a_c = c, a_dir = sg * (1.0f / std::sqrt(ls)), a_s = arc[j - 1] + std::sqrt(ls) * t;
							a_past = j == 1 && tr < 0 ? -tr * std::sqrt(ls) : j == cnt - 1 && tr > 1 ? (tr - 1) * std::sqrt(ls) : 0.0f;
						}
					}
				};
				auto perp = [](V3 a_v, V3 a_dir) { return a_v - a_dir * a_v.dot(a_dir); };
				auto unit = [](V3 a_v) { const float l = a_v.len(); return l > 1e-8f ? a_v * (1.0f / l) : V3{ 0, 0, 1 }; };
				// the slit's way across the canal: the main direction its vertices spread from the middle line in
				double cv[3][3]{};
				for (std::size_t i = 0; i < extraPos.size(); ++i) {
					if (slitW[i] <= 0.3f) continue;
					V3    c, dir;
					float s_, past;
					onLine(extraPos[i], c, dir, s_, past);
					const V3    v = perp(extraPos[i] - c, dir);
					const float a3[3]{ v.x, v.y, v.z };
					for (int r = 0; r < 3; ++r)
						for (int k = 0; k < 3; ++k) cv[r][k] += double(a3[r]) * a3[k];
				}
				V3 axis = unit(P[cnt - 1] - P[0]), sa = unit(perp(std::abs(axis.z) < 0.9f ? V3{ 0, 0, 1 } : V3{ 1, 0, 0 }, axis));
				for (int it = 0; it < 40; ++it) {
					const V3 m{ float(cv[0][0] * sa.x + cv[0][1] * sa.y + cv[0][2] * sa.z), float(cv[1][0] * sa.x + cv[1][1] * sa.y + cv[1][2] * sa.z),
						float(cv[2][0] * sa.x + cv[2][1] * sa.y + cv[2][2] * sa.z) };
					sa = unit(m);
				}
				// how far the slit reaches along that way, either side of the middle line, at each depth (half a unit apart)
				constexpr float kBin = 0.5f;
				const int       bins = static_cast<int>(arc[cnt - 1] / kBin) + 1;
				std::vector<float> aHi(bins, -1e30f), aLo(bins, 1e30f);
				auto binOf = [&](float a_s) { return std::clamp(static_cast<int>(a_s / kBin), 0, bins - 1); };
				for (std::size_t i = 0; i < extraPos.size(); ++i) {
					if (slitW[i] <= 0.3f) continue;
					V3    c, dir;
					float s_, past;
					onLine(extraPos[i], c, dir, s_, past);
					const float a = perp(extraPos[i] - c, dir).dot(unit(perp(sa, dir)));
					const int   b = binOf(s_);
					aHi[b] = std::max(aHi[b], a), aLo[b] = std::min(aLo[b], a);
				}
				for (int b = 0; b < bins; ++b)  // a depth with none: the nearest that has some
					if (aHi[b] < -1e29f)
						for (int k = 1; k < bins; ++k) {
							if (b - k >= 0 && aHi[b - k] > -1e29f) { aHi[b] = aHi[b - k], aLo[b] = aLo[b - k]; break; }
							if (b + k < bins && aHi[b + k] > -1e29f) { aHi[b] = aHi[b + k], aLo[b] = aLo[b + k]; break; }
						}
				auto ss = [](float a_e0, float a_e1, float a_x) { const float t = std::clamp((a_x - a_e0) / (a_e1 - a_e0), 0.0f, 1.0f); return t * t * (3 - 2 * t); };
				std::uint32_t moved = 0;
				auto coords = [&](V3 a_q, std::array<float, 4>* a_o) {
					V3    c, dir;
					float s_, past;
					onLine(a_q, c, dir, s_, past);
					const V3    v = perp(a_q - c, dir), x = unit(perp(sa, dir)), y = dir.cross(x);
					const float a = v.dot(x), b = v.dot(y), w = (1 - ss(4.0f, 6.0f, v.len())) * (1 - ss(0.0f, 2.5f, past));
					const int   bn = binOf(s_);
					a_o[0] = { x.x, x.y, x.z, a }, a_o[1] = { y.x, y.y, y.z, b }, a_o[2] = { std::max(aHi[bn], 0.3f), std::max(-aLo[bn], 0.3f), w, 0.0f };  // w: a weld (set after)
					moved += w > 0 ? 1 : 0;
				};
				auto& body = out.opening.emplace_back(std::string{}, std::vector<std::array<float, 4>>(std::size_t(n) * 3, { 0, 0, 0, 0 })).second;
				for (std::uint32_t i = 0; i < n; ++i) coords(pos[i], &body[std::size_t(i) * 3]);
				const std::uint32_t bodyMoved = moved;
				std::uint32_t       at0 = 0;
				for (const auto& x : a_in.extras) {
					moved = 0;
					auto& em = out.opening.emplace_back(x.name, std::vector<std::array<float, 4>>(std::size_t(x.count) * 3, { 0, 0, 0, 0 })).second;
					for (std::uint32_t i = 0; i < x.count; ++i) {
						coords(extraPos[at0 + i], &em[std::size_t(i) * 3]);
						// its open edge welded: moved exactly as the body vertex it is stitched to is drawn (index + 1, and the body's stride above bit 20)
						// bit 31: the vertex is the canal tube's (its pocket piece), which the slit's cut (SoftBody MakeCut) leaves whole
						const std::uint32_t wv = (weldOf[at0 + i] != ~0u ? (a_in.stride << 20) | (weldOf[at0 + i] + 1) : 0u) | (extraPocket[at0 + i] ? 0x80000000u : 0u);
						std::memcpy(&em[std::size_t(i) * 3 + 2][3], &wv, 4);
					}
					logger::info("cage: opening: {} vertices of {} near the canal", moved, x.name);
					// the canal tube (its pocket piece), after the 3 per vertex: 2 more per vertex. [0] its rest normal facing away from the
					// tube's middle (skin space) and its depth past the tube's mouth (-1: not the tube's); [1] the tube's length and its mouth's
					// middle (skin space): one anchor for the whole tube. Each vertex's own depth measured along a straight rest axis put the
					// anchor 1.3 units apart along a curved shaft, and the uneven stretch stacked the tube into strips (softbody-sim ingame). The shader stretches the tube along the shaft from that seam, its deep end past the tip, and pushes the
					// tube round from the shaft's middle, near it the way its wall faces (tools/softbody-sim combo.py, tube.py)
					{
						std::vector<V3> nrm(x.count, V3{ 0, 0, 0 });
						std::vector<char> seam(x.count, 0);
						for (std::size_t t = 0; t + 2 < x.tris.size(); t += 3) {
							const std::uint32_t a_ = x.tris[t], b_ = x.tris[t + 1], c_ = x.tris[t + 2];
							if (a_ >= x.count || b_ >= x.count || c_ >= x.count) continue;
							const V3 fn = (extraPos[at0 + b_] - extraPos[at0 + a_]).cross(extraPos[at0 + c_] - extraPos[at0 + a_]);
							nrm[a_] = nrm[a_] + fn, nrm[b_] = nrm[b_] + fn, nrm[c_] = nrm[c_] + fn;
							const int pk = extraPocket[at0 + a_] + extraPocket[at0 + b_] + extraPocket[at0 + c_];
							if (pk > 0 && pk < 3) seam[a_] = seam[b_] = seam[c_] = 1;
						}
						V3       ax{ 0, 0, 0 }, inC{ 0, 0, 0 }, outC{ 0, 0, 0 };
						unsigned nIn = 0, nOut = 0;
						for (std::uint32_t i = 0; i < x.count; ++i) {
							const auto* o = &em[std::size_t(i) * 3];
							if (extraPocket[at0 + i]) ax = ax + V3{ o[0][0], o[0][1], o[0][2] }.cross(V3{ o[1][0], o[1][1], o[1][2] }), inC = inC + extraPos[at0 + i], ++nIn;
							else outC = outC + extraPos[at0 + i], ++nOut;
						}
						if (nIn > 3 && ax.len() > 1e-6f) {
							ax = unit(ax);
							if (nOut && ax.dot(inC * (1.0f / nIn) - outC * (1.0f / nOut)) < 0) ax = ax * -1.0f;  // deeper is into the body
							float seamAt = -1e30f, lo = 1e30f, hi = -1e30f;
							for (std::uint32_t i = 0; i < x.count; ++i)
								if (extraPocket[at0 + i]) {
									const float d = extraPos[at0 + i].dot(ax);
									lo = std::min(lo, d), hi = std::max(hi, d);
									if (seam[i]) seamAt = std::max(seamAt, d);
								}
							seamAt = lo;  // the pocket piece is whole from its mouth: the mouth is the anchor
							// the tube's middle per half-unit of depth, to turn the normals away from it (one sign for all: the mesh is wound one way)
							const int nb = std::max(1, int((hi - lo) / 0.5f) + 1);
							std::vector<V3> mid(nb, V3{ 0, 0, 0 });
							std::vector<unsigned> cnt(nb, 0);
							auto bin = [&](float a_d) { return std::clamp(int((a_d - lo) / 0.5f), 0, nb - 1); };
							for (std::uint32_t i = 0; i < x.count; ++i)
								if (extraPocket[at0 + i]) { const int k = bin(extraPos[at0 + i].dot(ax)); mid[k] = mid[k] + extraPos[at0 + i], ++cnt[k]; }
							for (int k = 0; k < nb; ++k) mid[k] = cnt[k] ? mid[k] * (1.0f / cnt[k]) : V3{ 0, 0, 0 };
							float facing = 0;
							for (std::uint32_t i = 0; i < x.count; ++i)
								if (extraPocket[at0 + i] && cnt[bin(extraPos[at0 + i].dot(ax))]) {
									const V3 off = extraPos[at0 + i] - mid[bin(extraPos[at0 + i].dot(ax))];
									facing += nrm[i].dot(off - ax * off.dot(ax));
								}
							const float sign = facing < 0 ? -1.0f : 1.0f, len = hi - seamAt;
							const V3    mouth = cnt[0] ? mid[0] : V3{ 0, 0, 0 };
							em.resize(std::size_t(x.count) * 5, { 0, 0, 0, 0 });
							for (std::uint32_t i = 0; i < x.count; ++i) {
								auto&    o = em[std::size_t(x.count) * 3 + std::size_t(i) * 2];
								const V3 nn = nrm[i].len() > 1e-12f ? unit(nrm[i]) * sign : V3{ 0, 0, 0 };
								o = { nn.x, nn.y, nn.z, extraPocket[at0 + i] ? std::max(extraPos[at0 + i].dot(ax) - seamAt, 0.0f) : -1.0f };
								em[std::size_t(x.count) * 3 + std::size_t(i) * 2 + 1] = { len, mouth.x, mouth.y, mouth.z };
							}
							logger::info("cage: opening: {}'s canal tube, {} vertices, {:.2f} long past its seam with the vulva", x.name, nIn, len);
						}
					}
					at0 += x.count;
				}
				logger::info("cage: opening: the slit runs ({:.2f} {:.2f} {:.2f}); {} body vertices near the canal, which is {:.1f} long", sa.x, sa.y, sa.z, bodyMoved, arc[cnt - 1]);
			}
		}
		out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		logger::info("cage: build time (ms):{}", timing);
		return out;
	}

		// the cache: a build keyed on everything it comes from (the drawn shape, its triangles and bones, the extras, and
		// this file's own build: changed code builds afresh)
		constexpr std::uint32_t kCacheVersion = 20;  // raise when the build changes: the only thing that makes a cached cage stale

		std::uint64_t InputKey(const Input& a_in)
		{
			std::uint64_t h = 1469598103934665603ull;
			auto add = [&](const void* a_p, std::size_t a_n) {
				const auto* b = static_cast<const std::uint8_t*>(a_p);
				for (std::size_t i = 0; i < a_n; ++i) h = (h ^ b[i]) * 1099511628211ull;
			};
			add(&kCacheVersion, 4), add(&a_in.count, 4), add(&a_in.softMaxPoints, 4), add(&a_in.lean, 1);
			// what the cage is built from, and no more: each vertex's position (to a 200th of a unit, so float noise between two
			// loads of one shape isn't another shape) and its skin weights and bones. Normals, colours and the rest of the vertex
			// don't reach the cage, and hashing them made every body miss
			for (std::uint32_t v = 0; v < a_in.count && (std::size_t(v) + 1) * a_in.stride <= a_in.verts.size(); ++v) {
				const auto* at = a_in.verts.data() + std::size_t(v) * a_in.stride;
				float       p[3];
				std::memcpy(p, at, 12);
				const std::int32_t q[3]{ std::int32_t(std::lround(p[0] * 200.0f)), std::int32_t(std::lround(p[1] * 200.0f)), std::int32_t(std::lround(p[2] * 200.0f)) };
				add(q, 12);
				if (a_in.skinAt + 12 <= a_in.stride) add(at + a_in.skinAt, 12);
			}
			add(a_in.tris.data(), a_in.tris.size() * 2);
			for (auto& b : a_in.boneNames) add(b.data(), b.size()), add("|", 1);
			for (auto& x : a_in.extras) add(x.name.data(), x.name.size()), add(&x.stride, 4), add(&x.count, 4), add(x.verts.data(), x.verts.size()), add(x.tris.data(), x.tris.size() * 2);
			return h;
		}

		struct Out
		{
			std::ofstream f;
			template <class T> void Pod(const T& v) { f.write(reinterpret_cast<const char*>(&v), sizeof(T)); }
			void Str(const std::string& s) { Pod(std::uint32_t(s.size())), f.write(s.data(), s.size()); }
			template <class T> void Vec(const std::vector<T>& v) { Pod(std::uint64_t(v.size())), f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(T))); }
		};
		struct In
		{
			std::ifstream f;
			template <class T> bool Pod(T& v) { return bool(f.read(reinterpret_cast<char*>(&v), sizeof(T))); }
			bool Str(std::string& s) { std::uint32_t n = 0; if (!Pod(n) || n > 4096) return false; s.resize(n); return bool(f.read(s.data(), n)); }
			template <class T> bool Vec(std::vector<T>& v) { std::uint64_t n = 0; if (!Pod(n) || n > (1ull << 28)) return false; v.resize(n); return bool(f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(T)))); }
		};

		std::filesystem::path CachePath(std::uint64_t a_key)
		{
			auto dir = SKSE::log::log_directory();
			return dir ? *dir / "SOMBody Physics cages" / fmt::format("{:016x}.bin", a_key) : std::filesystem::path{};
		}

		void Save(const Result& r, std::uint64_t a_key)
		{
			const auto path = CachePath(a_key);
			if (path.empty()) return;
			std::error_code ec;
			std::filesystem::create_directories(path.parent_path(), ec);
			const auto tmp = path.string() + ".tmp";
			{
				Out o{ std::ofstream(tmp, std::ios::binary) };
				if (!o.f) return;
				o.Pod(kCacheVersion), o.Pod(std::uint32_t(r.parts.size()));
				for (auto& p : r.parts) {
					o.Str(p.name);
					o.Pod(p.firstPoint), o.Pod(p.points), o.Pod(p.firstTet), o.Pod(p.tets), o.Pod(p.vertices), o.Pod(p.cell), o.Pod(p.surround), o.Pod(p.basePt), o.Pod(p.moving), o.Pod(p.area);
				}
				o.Vec(r.points), o.Vec(r.tets), o.Vec(r.embed), o.Vec(r.twins);
				o.Pod(std::uint32_t(r.extraEmbed.size()));
				for (auto& [name, em] : r.extraEmbed) o.Str(name), o.Vec(em);
				o.Vec(r.pointBones), o.Vec(r.pointWeights), o.Vec(r.nbrs), o.Vec(r.grids), o.Vec(r.gridPts);
				o.Pod(r.unplaced), o.Pod(r.carved), o.Pod(r.split);
				o.Pod(std::uint32_t(r.opening.size()));
				for (auto& [name, op] : r.opening) o.Str(name), o.Vec(op);
				o.Pod(std::uint32_t(r.follow.size()));
				for (auto& [name, fl] : r.follow) o.Str(name), o.Vec(fl);
				if (!o.f) return;
			}
			std::filesystem::rename(tmp, path, ec);  // whole or not at all
		}

		bool Load(Result& r, std::uint64_t a_key)
		{
			const auto path = CachePath(a_key);
			if (path.empty()) return false;
			In i{ std::ifstream(path, std::ios::binary) };
			if (!i.f) return false;
			std::uint32_t ver = 0, parts = 0;
			if (!i.Pod(ver) || ver != kCacheVersion || !i.Pod(parts) || parts > 64) return false;
			r.parts.resize(parts);
			for (auto& p : r.parts)
				if (!i.Str(p.name) || !i.Pod(p.firstPoint) || !i.Pod(p.points) || !i.Pod(p.firstTet) || !i.Pod(p.tets) || !i.Pod(p.vertices) || !i.Pod(p.cell) || !i.Pod(p.surround) || !i.Pod(p.basePt) || !i.Pod(p.moving) || !i.Pod(p.area)) return false;
			if (!i.Vec(r.points) || !i.Vec(r.tets) || !i.Vec(r.embed) || !i.Vec(r.twins)) return false;
			std::uint32_t extras = 0;
			if (!i.Pod(extras) || extras > 64) return false;
			r.extraEmbed.resize(extras);
			for (auto& [name, em] : r.extraEmbed)
				if (!i.Str(name) || !i.Vec(em)) return false;
			if (!(i.Vec(r.pointBones) && i.Vec(r.pointWeights) && i.Vec(r.nbrs) && i.Vec(r.grids) && i.Vec(r.gridPts) && i.Pod(r.unplaced) && i.Pod(r.carved) && i.Pod(r.split))) return false;
			std::uint32_t openings = 0;
			if (!i.Pod(openings) || openings > 64) return false;
			r.opening.resize(openings);
			for (auto& [name, op] : r.opening)
				if (!i.Str(name) || !i.Vec(op)) return false;
			std::uint32_t follows = 0;
			if (!i.Pod(follows) || follows > 64) return false;
			r.follow.resize(follows);
			for (auto& [name, fl] : r.follow)
				if (!i.Str(name) || !i.Vec(fl)) return false;
			return true;
		}
	}


	float Softness(std::string_view n)
	{
		struct R { const char* k; float s; };
		static constexpr R kTable[]{ { "Breast", 1.0f }, { "Butt", 0.9f }, { "Belly", 0.75f }, { "Thigh", 0.5f }, { "Pelvis", 0.45f }, { "Pussy", 0.35f }, { "Vagina", 0.35f }, { "Labia", 0.35f },
			{ "Clit", 0.2f }, { "Calf", 0.25f }, { "UpperArm", 0.3f }, { "Spine", 0.2f }, { "Clavicle", 0.1f }, { "Forearm", 0.1f }, { "Head", 0.0f }, { "Neck", 0.05f }, { "Hand", 0.0f }, { "Finger", 0.0f }, { "Foot", 0.0f }, { "Toe", 0.0f } };
		for (auto& r : kTable)
			if (n.find(r.k) != std::string_view::npos) return r.s;
		return 0.1f;
	}

	namespace
	{
		// the flesh solver's per-vertex data (tools/softbody-sim/flesh.py: the same steps, the same numbers)
		void BuildFlesh(const Input& a_in, Result& r)
		{
			const std::uint32_t n = a_in.count;
			if (!n || a_in.verts.size() < std::size_t(n) * a_in.stride || a_in.tris.size() < 3) return;
			std::vector<V3>                    pos(n);
			std::vector<std::array<float, 4>>  w(n);
			std::vector<std::array<std::uint8_t, 4>> ix(n);
			for (std::uint32_t i = 0; i < n; ++i) {
				const std::uint8_t* v = a_in.verts.data() + std::size_t(i) * a_in.stride;
				std::memcpy(&pos[i], v, 12);
				std::uint16_t h[4];
				std::memcpy(h, v + a_in.skinAt, 8);
				float tw = 0;
				for (int k = 0; k < 4; ++k) tw += (w[i][k] = DirectX::PackedVector::XMConvertHalfToFloat(h[k]));
				for (int k = 0; k < 4; ++k) w[i][k] /= std::max(tw, 1e-9f);
				std::memcpy(ix[i].data(), v + a_in.skinAt + 8, 4);
			}
			// weld by place: a UV seam's copies are one vertex
			std::vector<std::uint32_t> rep(n);
			{
				std::unordered_map<std::uint64_t, std::uint32_t> at;
				for (std::uint32_t i = 0; i < n; ++i) {
					auto q = [](float a) { return std::uint64_t(std::int64_t(std::floor(a * 1000.0f)) & 0x1FFFFF); };
					const auto key = q(pos[i].x) | q(pos[i].y) << 21 | q(pos[i].z) << 42;
					rep[i] = at.try_emplace(key, i).first->second;
				}
			}
			// edges between representatives, and the open ones (held)
			std::unordered_map<std::uint64_t, int> uses;
			auto key = [](std::uint32_t a, std::uint32_t b) { return a < b ? (std::uint64_t(a) << 32 | b) : (std::uint64_t(b) << 32 | a); };
			for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3) {
				std::uint32_t c[3]{ a_in.tris[t], a_in.tris[t + 1], a_in.tris[t + 2] };
				if (c[0] >= n || c[1] >= n || c[2] >= n) continue;
				for (int k = 0; k < 3; ++k)
					if (rep[c[k]] != rep[c[(k + 1) % 3]]) ++uses[key(rep[c[k]], rep[c[(k + 1) % 3]])];
			}
			std::vector<std::vector<std::uint32_t>> nb(n);
			std::vector<char> held(n, 0);
			for (auto [k, u] : uses) {
				const auto a = std::uint32_t(k >> 32), b = std::uint32_t(k);
				nb[a].push_back(b), nb[b].push_back(a);
				if (u == 1) held[a] = held[b] = 1;
			}
			auto smooth = [&](std::vector<float> v, int rounds) {
				std::vector<float> o(n);
				for (int it = 0; it < rounds; ++it) {
					for (std::uint32_t i = 0; i < n; ++i) {
						if (rep[i] != i || nb[i].empty()) { o[i] = v[i]; continue; }
						float s = 0;
						for (auto j : nb[i]) s += v[j];
						o[i] = 0.5f * v[i] + 0.5f * s / float(nb[i].size());
					}
					v.swap(o);
				}
				for (std::uint32_t i = 0; i < n; ++i) v[i] = v[rep[i]];
				return v;
			};
			auto along = [&](const std::vector<char>& from) {  // distance along the skin from the marked vertices
				std::vector<float> d(n, 1e9f);
				using E = std::pair<float, std::uint32_t>;
				std::priority_queue<E, std::vector<E>, std::greater<E>> q;
				for (std::uint32_t i = 0; i < n; ++i)
					if (rep[i] == i && from[i]) d[i] = 0, q.push({ 0.0f, i });
				while (!q.empty()) {
					auto [dv, i] = q.top();
					q.pop();
					if (dv > d[i]) continue;
					for (auto j : nb[i])
						if (const float nd = dv + (pos[i] - pos[j]).len(); nd < d[j]) d[j] = nd, q.push({ nd, j });
				}
				for (std::uint32_t i = 0; i < n; ++i) d[i] = d[rep[i]];
				return d;
			};
			std::vector<float> boneSoft(a_in.boneNames.size());
			for (std::size_t b = 0; b < boneSoft.size(); ++b) boneSoft[b] = Softness(a_in.boneNames[b]);
			std::vector<float> soft(n, 0.0f);
			for (std::uint32_t i = 0; i < n; ++i)
				for (int k = 0; k < 4; ++k)
					if (ix[i][k] < boneSoft.size()) soft[i] += w[i][k] * boneSoft[ix[i][k]];
			soft = smooth(soft, 60);  // wide: neighbours bouncing at different rates drift out of step and fold
			std::vector<char> firm(n), pin(n);
			for (std::uint32_t i = 0; i < n; ++i) firm[i] = soft[i] < 0.3f, pin[i] = held[i];
			const auto dFirm = along(firm), dPin = along(pin);
			std::vector<float> f(n);
			for (std::uint32_t i = 0; i < n; ++i) {
				const float e = std::clamp(dPin[i] / 3.0f, 0.0f, 1.0f);
				f[i] = std::clamp(soft[i] / 0.75f, 0.0f, 1.0f) * std::clamp(dFirm[i] / 8.0f, 0.0f, 1.0f) * e * e;
			}
			// the shape-matched regions: each breast, buttock, the belly
			static const std::vector<std::vector<std::string_view>> kRegions{ { "L Breast01", "L Breast02", "L Breast03" }, { "R Breast01", "R Breast02", "R Breast03" }, { "NPC L Butt" }, { "NPC R Butt" }, { "NPC Belly" } };
			std::vector<int>   region(n, -1);
			std::vector<float> share(n, 0.0f);
			std::vector<std::vector<std::uint32_t>> members;
			for (auto& names : kRegions) {
				std::vector<char> inR(a_in.boneNames.size(), 0);
				bool any = false;
				for (std::size_t b = 0; b < a_in.boneNames.size(); ++b)
					for (auto nm : names)
						if (a_in.boneNames[b] == nm) inR[b] = 1, any = true;
				if (!any) {  // its index kept (the shader's per-area table): an empty region
					members.emplace_back();
					continue;
				}
				std::vector<float> wr(n, 0.0f);
				for (std::uint32_t i = 0; i < n; ++i)
					for (int k = 0; k < 4; ++k)
						if (ix[i][k] < inR.size() && inR[ix[i][k]]) wr[i] += w[i][k];
				wr = smooth(wr, 20);
				const int id = int(members.size());
				members.emplace_back();
				for (std::uint32_t i = 0; i < n; ++i)
					if (const float m = std::clamp(wr[i] * 1.5f, 0.0f, 1.0f) * f[i]; m > 0.02f && m > share[i]) share[i] = m, region[i] = id;
			}
			for (std::uint32_t i = 0; i < n; ++i)
				if (region[i] >= 0) members[region[i]].push_back(i);
			// each region's shape: the rim (its members a quarter as shared as its most, the skin where it meets the body) gives the base's
			// centre, the share-weighted rest normals which way it stands out, the farthest member along that how far
			{
				std::vector<V3> vn(n, V3{ 0, 0, 0 });
				for (std::size_t t = 0; t + 2 < a_in.tris.size(); t += 3) {
					const std::uint32_t a = a_in.tris[t], b = a_in.tris[t + 1], c = a_in.tris[t + 2];
					if (a >= n || b >= n || c >= n) continue;
					const V3 e1 = pos[b] - pos[a], e2 = pos[c] - pos[a];
					const V3 fn{ e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x };
					vn[a] = vn[a] + fn, vn[b] = vn[b] + fn, vn[c] = vn[c] + fn;
				}
				r.regionShape.assign(members.size() * 2, { 0, 0, 0, 0 });
				for (std::size_t g = 0; g < members.size(); ++g) {
					float mx = 0;
					for (auto i : members[g]) mx = std::max(mx, share[i]);
					V3 c{ 0, 0, 0 }, nn{ 0, 0, 0 };
					int cb = 0;
					for (auto i : members[g]) {
						if (share[i] < 0.25f * mx) c = c + pos[i], ++cb;
						if (const float l = vn[i].len(); l > 1e-12f) nn = nn + vn[i] * (share[i] / l);
					}
					const float ln = nn.len();
					if (!cb || ln < 1e-9f) continue;
					c = c * (1.0f / cb), nn = nn * (1.0f / ln);
					float h = 0;
					for (auto i : members[g]) {
						const V3 d = pos[i] - c;
						h = std::max(h, d.x * nn.x + d.y * nn.y + d.z * nn.z);
					}
					r.regionShape[g * 2] = { c.x, c.y, c.z, h }, r.regionShape[g * 2 + 1] = { nn.x, nn.y, nn.z, 0 };
				}
			}
			r.flesh.resize(n);
			for (std::uint32_t i = 0; i < n; ++i) r.flesh[i] = { f[i], float(region[i]), share[i], std::bit_cast<float>(rep[i]) };
			auto& W = r.fleshWords;
			W.assign(3 + n + 1, 0u);
			W[0] = n, W[1] = std::uint32_t(members.size());
			for (std::uint32_t i = 0; i < n; ++i) {
				W[3 + i] = std::uint32_t(W.size());
				W.insert(W.end(), nb[i].begin(), nb[i].end());
			}
			W[3 + n] = std::uint32_t(W.size());
			W[2] = std::uint32_t(W.size());
			const auto regAt = W.size();
			W.resize(W.size() + members.size() + 1, 0u);
			for (std::size_t g = 0; g < members.size(); ++g) {
				W[regAt + g] = std::uint32_t(W.size());
				W.insert(W.end(), members[g].begin(), members[g].end());
			}
			W[regAt + members.size()] = std::uint32_t(W.size());
			std::size_t held_ = 0, soft_ = 0;
			for (std::uint32_t i = 0; i < n; ++i) held_ += held[i], soft_ += f[i] > 0.1f;
			logger::info("cage: flesh: {} vertices, {} free (softness > 0.1), {} pinned, {} regions", n, soft_, held_, members.size());
		}
	}

	Result Build(const Input& a_in)
	{
		const auto start = std::chrono::steady_clock::now();
		const auto key = InputKey(a_in);
		Result     r;
		if (Load(r, key) && r.embed.size() == a_in.count) {
			r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			logger::info("cage: from the cache ({:016x})", key);
			BuildFlesh(a_in, r);
			return r;
		}
		r = BuildFresh(a_in);
		Save(r, key);
		BuildFlesh(a_in, r);
		return r;
	}
}
