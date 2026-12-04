// Carried over from SOMBody Physics as it stood; warnings are off for the file until it is brought to this project's level.
#pragma warning(push, 0)

#include "Modal.h"

#include "Config.h"

#include <fstream>
#include <future>
#include <random>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

namespace Modal
{
	namespace
	{
		using Mat3 = Eigen::Matrix3d;
		using Vec3 = Eigen::Vector3d;

		bool SoftPart(const std::string& a_name)
		{
			return a_name == "L breast" || a_name == "R breast" || a_name == "L butt" || a_name == "R butt" || a_name == "belly";
		}
		constexpr float kButtE = 4000.0f, kBellyE = 2700.0f;  // Pa, set for the lowest modes above on the test bodies
		Part SolvePart(const Cage::Result& r, std::uint32_t a_pi, double unit, const Tissue& t, bool a_nonlinear, const std::atomic<bool>* a_stop)
		{
			const auto& pt = r.parts[a_pi];
			Part        out;
			out.part = a_pi;
			const std::uint32_t n = pt.points;
			// unknowns: a moving point's three; a base point (riding, but sharing a cell with a moving one) slides along the
			// chest wall, two across its facing; the other riding points are held
			Vec3 centre = Vec3::Zero(), mid = Vec3::Zero();
			int  riding = 0, moving = 0;
			std::vector<char> isBase(n, 0);
			for (std::uint32_t k = 0; k < n; ++k) {
				const auto& p = r.points[pt.firstPoint + k];
				if (p[3] <= 0.85f) mid += Vec3(p[0], p[1], p[2]), ++moving;
				else centre += Vec3(p[0], p[1], p[2]), ++riding;
			}
			if (riding) centre /= riding;
			if (moving) mid /= moving;
			out.centre = { float(centre.x()), float(centre.y()), float(centre.z()) };
			if (moving < 8) return out;
			Vec3 fwd = mid - centre;
			if (fwd.norm() < 1e-6) fwd = Vec3(0, 1, 0);
			fwd.normalize();
			// each point's wall: the depth's gradient (depth grows into the body), summed over its cells. The wall curves
			// round the chest (and round the belly and the hips), so a base point slides across its own wall's normal; one
			// plane for the whole part let ~80% of the base slide into and out of the body
			std::vector<Vec3> wallN(n, Vec3::Zero());
			for (std::uint32_t ti = pt.firstTet; ti < pt.firstTet + pt.tets && ti < r.tets.size(); ++ti) {
				const auto& T = r.tets[ti];
				bool        any = false, in = true;
				for (int c = 0; c < 4; ++c) {
					if (T[c] < pt.firstPoint || T[c] >= pt.firstPoint + n) { in = false; break; }
					any |= r.points[T[c]][3] <= 0.85f;
				}
				if (!in) continue;
				if (any)
					for (int c = 0; c < 4; ++c)
						if (r.points[T[c]][3] > 0.85f) isBase[T[c] - pt.firstPoint] = 1;
				Vec3 x[4];
				for (int c = 0; c < 4; ++c) x[c] = Vec3(r.points[T[c]][0], r.points[T[c]][1], r.points[T[c]][2]);
				Mat3 D;
				D.col(0) = x[1] - x[0], D.col(1) = x[2] - x[0], D.col(2) = x[3] - x[0];
				if (std::abs(D.determinant()) < 1e-12) continue;
				const Vec3 dd(r.points[T[1]][3] - r.points[T[0]][3], r.points[T[2]][3] - r.points[T[0]][3], r.points[T[3]][3] - r.points[T[0]][3]);
				const Vec3 grad = D.inverse().transpose() * dd;
				for (int c = 0; c < 4; ++c) wallN[T[c] - pt.firstPoint] += grad;
			}
			auto across = [&](std::uint32_t k) {
				Vec3 nn = wallN[k];
				nn = nn.norm() > 1e-9 ? Vec3(nn.normalized()) : fwd;
				Vec3 a = nn.cross(std::abs(nn.z()) < 0.9 ? Vec3::UnitZ() : Vec3::UnitX());
				a.normalize();
				return std::array<Vec3, 3>{ a, nn.cross(a), Vec3::Zero() };
			};
			std::vector<int>                 first(n, -1);
			std::vector<std::array<Vec3, 3>> dir(n);
			std::vector<int>                 cnt(n, 0);
			int                              N = 0, bases = 0;
			for (std::uint32_t k = 0; k < n; ++k) {
				if (r.points[pt.firstPoint + k][3] <= 0.85f) first[k] = N, cnt[k] = 3, dir[k] = { Vec3::UnitX(), Vec3::UnitY(), Vec3::UnitZ() }, N += 3;
				else if (isBase[k] && t.slideK >= 0.0f) first[k] = N, cnt[k] = 2, dir[k] = across(k), N += 2, ++bases;
			}
			// the tip: the 20 skin points furthest out along the facing
			std::vector<std::uint32_t> tipPts;
			{
				std::vector<std::pair<double, std::uint32_t>> skin;
				for (std::uint32_t k = 0; k < n; ++k) {
					const auto& p = r.points[pt.firstPoint + k];
					if (cnt[k] == 3 && p[3] < 0.02f) skin.emplace_back(Vec3(p[0], p[1], p[2]).dot(fwd), k);
				}
				std::ranges::sort(skin, std::greater{});
				for (std::size_t j = 0; j < std::min<std::size_t>(20, skin.size()); ++j) tipPts.push_back(skin[j].second);
			}
			const double cellM = double(pt.cell) * unit, kt = double(t.slideK) * cellM * cellM;
			Eigen::SparseMatrix<double> K;
			Eigen::VectorXd             m;
			{  // linear
				const double mu0 = t.E / (2.0 * (1.0 + t.nu));
				std::vector<double>                          nodeV(n, 0.0);
				std::vector<Eigen::Triplet<double>>          gtrip;
				std::unordered_map<std::uint64_t, int>       faces;
				std::vector<Eigen::Triplet<double>> trip;
				trip.reserve(std::size_t(pt.tets) * 144);
				m = Eigen::VectorXd::Zero(N);
				for (std::uint32_t ti = pt.firstTet; ti < pt.firstTet + pt.tets && ti < r.tets.size(); ++ti) {
					const auto& T = r.tets[ti];
					int         loc[4];
					Vec3        x[4];
					float       dmin = 1.0f;
					bool        bad = false;
					for (int c = 0; c < 4; ++c) {
						if (T[c] < pt.firstPoint || T[c] >= pt.firstPoint + n) { bad = true; break; }
						loc[c] = int(T[c] - pt.firstPoint);
						const auto& p = r.points[T[c]];
						x[c] = Vec3(p[0], p[1], p[2]) * unit;
						dmin = std::min(dmin, p[3]);
					}
					if (bad) continue;
					Mat3 D;
					D.col(0) = x[1] - x[0], D.col(1) = x[2] - x[0], D.col(2) = x[3] - x[0];
					const double det = D.determinant();
					if (std::abs(det) < 1e-15) continue;
					const double V = std::abs(det) / 6.0;
					const Mat3   Di = D.inverse();  // rows: the gradients of corners 1..3's shape functions
					Vec3         g[4];
					g[1] = Di.row(0).transpose(), g[2] = Di.row(1).transpose(), g[3] = Di.row(2).transpose();
					g[0] = -(g[1] + g[2] + g[3]);
					// the shear per cell; the volume change either per cell too, or averaged over each point's cells below (average
					// nodal pressure, Bonet & Burton 1998: nearly incompressible linear tetrahedra otherwise lock)
					const double kCell = t.nodalPressure ? 0.0 : t.E / (3.0 * (1.0 - 2.0 * t.nu));
					for (int a = 0; a < 4; ++a) {
						nodeV[loc[a]] += V / 4.0;
						const int fa = first[loc[a]];
						if (fa < 0) continue;
						for (int i = 0; i < cnt[loc[a]]; ++i) {
							m[fa + i] += t.rho * V / 4.0;
							if (t.nodalPressure) for (int b = 0; b < 4; ++b) gtrip.emplace_back(loc[b], fa + i, V / 4.0 * g[a].dot(dir[loc[a]][i]));
						}
						for (int c = 0; c < 4; ++c) {
							const int fc = first[loc[c]];
							if (fc < 0) continue;
							const Mat3 Ke = V * (mu0 * g[a].dot(g[c]) * Mat3::Identity() + mu0 * g[c] * g[a].transpose() + (kCell - (2.0 / 3.0) * mu0) * g[a] * g[c].transpose());
							for (int i = 0; i < cnt[loc[a]]; ++i)
								for (int j = 0; j < cnt[loc[c]]; ++j) trip.emplace_back(fa + i, fc + j, dir[loc[a]][i].dot(Ke * dir[loc[c]][j]));
						}
					}
					// the cell's faces: those only one cell has are the part's surface
					for (int f = 0; f < 4; ++f) {
						std::array<std::uint32_t, 3> k{ std::uint32_t(loc[(f + 1) % 4]), std::uint32_t(loc[(f + 2) % 4]), std::uint32_t(loc[(f + 3) % 4]) };
						std::ranges::sort(k);
						++faces[(std::uint64_t(k[0]) << 42) | (std::uint64_t(k[1]) << 21) | k[2]];
					}
			}
			// the volume change: each point's (its cells' V/4 times their divergence), held by the bulk modulus over its volume
			if (t.nodalPressure) {
				const double kappa = t.E / (3.0 * (1.0 - 2.0 * t.nu));
				Eigen::SparseMatrix<double> G(n, N);
				G.setFromTriplets(gtrip.begin(), gtrip.end());
				gtrip.clear(), gtrip.shrink_to_fit();
				Eigen::VectorXd w(n);
				for (std::uint32_t k = 0; k < n; ++k) w[k] = nodeV[k] > 0.0 ? kappa / nodeV[k] : 0.0;
				const Eigen::SparseMatrix<double> Kv = (G.transpose() * w.asDiagonal() * G).pruned();
				for (int c = 0; c < Kv.outerSize(); ++c)
					for (Eigen::SparseMatrix<double>::InnerIterator it(Kv, c); it; ++it) trip.emplace_back(int(it.row()), int(it.col()), it.value());
			}
			// the skin: a 2 mm membrane (plane stress) on the part's moving surface, stiff to stretch, not to bend (spread
			// through a whole cell it held the breast up ~20x too stiffly in bending)
			if (t.skinE > 0.0f) {
				const double th = 0.002, nu = 0.49, s = t.skinE / (1.0 - nu * nu);
				int          tris = 0;
				for (const auto& [key, uses] : faces) {
					if (uses != 1) continue;
					const std::uint32_t k[3]{ std::uint32_t(key >> 42), std::uint32_t((key >> 21) & 0x1FFFFF), std::uint32_t(key & 0x1FFFFF) };
					if (cnt[k[0]] != 3 || cnt[k[1]] != 3 || cnt[k[2]] != 3) continue;
					Vec3 x[3];
					for (int c = 0; c < 3; ++c) {
						const auto& p = r.points[pt.firstPoint + k[c]];
						x[c] = Vec3(p[0], p[1], p[2]) * unit;
					}
					Vec3         e1 = x[1] - x[0];
					const Vec3   nn = e1.cross(x[2] - x[0]);
					const double A = nn.norm() / 2.0, L = e1.norm();
					if (A < 1e-12 || L < 1e-9) continue;
					e1 /= L;
					const Vec3 e2 = (nn / (2.0 * A)).cross(e1);
					double     px[3], py[3];
					for (int c = 0; c < 3; ++c) px[c] = (x[c] - x[0]).dot(e1), py[c] = (x[c] - x[0]).dot(e2);
					const double b[3]{ (py[1] - py[2]) / (2 * A), (py[2] - py[0]) / (2 * A), (py[0] - py[1]) / (2 * A) };
					const double cc[3]{ (px[2] - px[1]) / (2 * A), (px[0] - px[2]) / (2 * A), (px[1] - px[0]) / (2 * A) };
					// strain-displacement in the face's plane, then out to 3D
					Eigen::Matrix<double, 3, 9> Bm = Eigen::Matrix<double, 3, 9>::Zero();
					for (int c = 0; c < 3; ++c) {
						Bm.block<1, 3>(0, c * 3) = b[c] * e1.transpose();
						Bm.block<1, 3>(1, c * 3) = cc[c] * e2.transpose();
						Bm.block<1, 3>(2, c * 3) = cc[c] * e1.transpose() + b[c] * e2.transpose();
					}
					Mat3 D;
					D << s, s * nu, 0, s * nu, s, 0, 0, 0, s * (1.0 - nu) / 2.0;
					const Eigen::Matrix<double, 9, 9> Km = th * A * Bm.transpose() * D * Bm;
					for (int a = 0; a < 3; ++a)
						for (int c = 0; c < 3; ++c)
							for (int i = 0; i < 3; ++i)
								for (int j = 0; j < 3; ++j) trip.emplace_back(first[k[a]] + i, first[k[c]] + j, Km(a * 3 + i, c * 3 + j));
					++tris;
				}
				logger::info("modal: {}: skin on {} surface triangles", pt.name, tris);
			}
			// the chest wall's hold on the sliding base: its shear stiffness over each base point's share of the wall
			for (std::uint32_t k = 0; k < n; ++k)
				if (cnt[k] == 2)
					for (int i = 0; i < 2; ++i) trip.emplace_back(first[k] + i, first[k] + i, kt);
			K.resize(N, N);
			K.setFromTriplets(trip.begin(), trip.end());
			trip.clear(), trip.shrink_to_fit();
			}
			const auto tFactor = std::chrono::steady_clock::now();
			// K is positive definite (the base is held by its slide springs, the riding points are gone). Eigen's own simplicial
			// factorization: slower than a supernodal one on 3D meshes, but it brings no BLAS with it, and the result is cached
			Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
			ldlt.compute(K);
			const double factorMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tFactor).count();
			// K^-1 B, all columns at once (CHOLMOD's solve keeps scratch in the solver: one thread per factor)
			auto solve = [&](const Eigen::MatrixXd& B) -> Eigen::MatrixXd { return ldlt.solve(B); };
			if (ldlt.info() != Eigen::Success) {
				logger::warn("modal: {}: stiffness not factored", pt.name);
				return out;
			}
			{
				double kg = 0.0;
				for (std::uint32_t k = 0; k < n; ++k)
					if (cnt[k] == 3) kg += m[first[k]];
				out.movingKg = float(kg);
			}
			// the modes solved for (the rest of kModes stay empty: the shader's layout is for kModes). The lowest eight are the
			// part's sway each way, its twists and its first ripples; each one more costs every round of the search below
			constexpr std::uint32_t kSolveModes = 8;
			const int       want = int(std::min<std::uint32_t>(kSolveModes, std::uint32_t(N / 4)));
			// The lowest modes are the largest of K^-1 M. Subspace iteration (as it was) took 10-15 rounds of 16 solves each to
			// settle them: most of a body's wait, measured. A block Krylov space reaches them in far fewer: from a few random
			// vectors, K^-1 M is applied again and again, each result kept orthogonal (in M) to all before, and the modes are
			// read from the whole space at once (Rayleigh-Ritz); then one round of the old iteration on the best of them
			// tightens what the space left loose. About 40 solves in all.
			constexpr int kBlock = 4, kBlocks = 8;
			const auto tIter = std::chrono::steady_clock::now();
			int        iters = 0;
			// B's columns made orthonormal in M among themselves; false when they have gone dependent
			auto orthonormal = [&](Eigen::MatrixXd& B) {
				const Eigen::MatrixXd G = B.transpose() * (m.asDiagonal() * B);
				Eigen::LLT<Eigen::MatrixXd> llt(0.5 * (G + G.transpose()));
				if (llt.info() != Eigen::Success) return false;
				llt.matrixL().transpose().solveInPlace<Eigen::OnTheRight>(B);
				return B.allFinite();
			};
			// the modes of the space Y spans, lowest first: Y's columns become them
			Eigen::VectorXd lamNow;
			auto ritz = [&](Eigen::MatrixXd& Y) {
				const Eigen::MatrixXd Kr = Y.transpose() * (K * Y);
				const Eigen::MatrixXd Mr = Y.transpose() * (m.asDiagonal() * Y);
				Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (Kr + Kr.transpose()), 0.5 * (Mr + Mr.transpose()));
				if (es.info() != Eigen::Success) return false;
				Y = Y * es.eigenvectors();  // ascending
				lamNow = es.eigenvalues();
				return true;
			};
			const int       block = std::min(kBlock, std::max(1, N / 8));
			Eigen::MatrixXd Q(N, block * kBlocks);
			int             cols = 0;
			{
				std::mt19937                           rng(1234);
				std::uniform_real_distribution<double> u(-1.0, 1.0);
				Eigen::MatrixXd V(N, block);
				for (int i = 0; i < N; ++i)
					for (int j = 0; j < block; ++j) V(i, j) = u(rng);
				if (!orthonormal(V)) {
					logger::warn("modal: {}: no start for the mode search", pt.name);
					return out;
				}
				Q.leftCols(block) = V, cols = block;
				for (int j = 1; j < kBlocks && cols + block <= N; ++j) {
					if (a_stop && a_stop->load(std::memory_order_relaxed)) return Part{};
					++iters;
					Eigen::MatrixXd W = solve(m.asDiagonal() * V);
					for (int pass = 0; pass < 2; ++pass)  // twice: once leaves what rounding put back
						W -= Q.leftCols(cols) * (Q.leftCols(cols).transpose() * (m.asDiagonal() * W));
					if (!orthonormal(W)) break;  // the space is all there is
					Q.middleCols(cols, block) = W, cols += block;
					V = std::move(W);
				}
			}
			Eigen::MatrixXd X = Q.leftCols(cols);
			if (cols < want || !ritz(X)) {
				logger::warn("modal: {}: mode search failed ({} vectors for {} modes)", pt.name, cols, want);
				return out;
			}
			{
				// one round on the lowest few more than wanted
				if (a_stop && a_stop->load(std::memory_order_relaxed)) return Part{};
				const int keep = std::min(cols, want + 4);
				Eigen::MatrixXd Y = solve(m.asDiagonal() * X.leftCols(keep));
				++iters;
				if (Y.allFinite() && ritz(Y)) X = std::move(Y);
			}
			lamNow = Eigen::VectorXd(lamNow.head(want));
			out.modes = std::uint32_t(want);
			out.w.resize(want), out.P.resize(want);
			Eigen::MatrixXd phi = X.leftCols(want);
			for (int k = 0; k < want; ++k) {
				const double nrm = std::sqrt(phi.col(k).dot(m.asDiagonal() * phi.col(k)));
				phi.col(k) /= nrm;
				out.w[k] = float(std::sqrt(std::max(lamNow[k], 0.0)));
			}
			// the static correction: K^-1 M e_a minus what the kept modes carry of it (participation: phi^T M e_a)
			Eigen::MatrixXd F = Eigen::MatrixXd::Zero(N, 3);
			for (std::uint32_t k = 0; k < n; ++k)
				for (int i = 0; i < cnt[k]; ++i)
					for (int a = 0; a < 3; ++a) F(first[k] + i, a) = m[first[k] + i] * dir[k][i][a];
			for (int k = 0; k < want; ++k)
				for (int a = 0; a < 3; ++a) out.P[k][a] = float(phi.col(k).dot(F.col(a)));
			Eigen::MatrixXd S = solve(F);
			logger::info("modal: {}: {} unknowns; stiffness factored in {:.0f} ms, {} rounds of the mode search in {:.0f} ms", pt.name, N, factorMs, iters,
				std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tIter).count());
			for (int k = 0; k < want; ++k)
				for (int a = 0; a < 3; ++a) S.col(a) -= phi.col(k) * (double(out.P[k][a]) / (double(out.w[k]) * out.w[k]));
			// to skin units
			const std::uint32_t stride = kStride;
			out.field.assign(std::size_t(n) * stride, std::array<float, 4>{ 0, 0, 0, 0 });
			auto at = [&](std::uint32_t k, const Eigen::MatrixXd& A, int col) {
				Vec3 u = Vec3::Zero();
				for (int i = 0; i < cnt[k]; ++i) u += dir[k][i] * A(first[k] + i, col);
				return u;
			};
			for (std::uint32_t k = 0; k < n; ++k) {
				if (first[k] < 0) continue;
				for (int md = 0; md < want; ++md) {
					const Vec3 u = at(k, phi, md) / unit;
					out.field[k * stride + md] = { float(u.x()), float(u.y()), float(u.z()), 0.0f };
				}
				for (int a = 0; a < 3; ++a) {
					const Vec3 u = at(k, S, a) / unit;
					out.field[k * stride + kModes + a] = { float(u.x()), float(u.y()), float(u.z()), 0.0f };
				}
			}
			// the tip's upward travel per mode, its own vertical stiffness through the modes, and the extra held against it
			// moving up (not for a hyper part: its stiffening is in its stiffness where it hangs)
			const std::size_t tips = tipPts.size();
			out.tipUp.assign(want, 0.0f);
			double flex = 0.0;
			for (int md = 0; md < want && tips; ++md) {
				double z = 0.0;
				for (std::size_t j = 0; j < tips; ++j) z += phi(first[tipPts[j]] + 2, md);
				out.tipUp[md] = float(z / double(tips));
				flex += double(out.tipUp[md]) * out.tipUp[md] / std::max(double(out.w[md]) * out.w[md], 1e-9);
			}
			out.tipK = flex > 0.0 && !out.nonlinear ? float((t.upRatio - 1.0) / flex) : 0.0f;
			// how much of each mode's stiffness is the base sliding on the chest wall (its slide springs' energy over the mode's
			// whole, w^2 for a mass-normalised mode): a flat breast's slowest mode is mostly that, a full one's mostly tissue
			out.slide.assign(want, 0.0f);
			for (int md = 0; md < want; ++md) {
				double e = 0.0;
				for (std::uint32_t k = 0; k < n; ++k)
					if (cnt[k] == 2)
						for (int i = 0; i < 2; ++i) e += kt * phi(first[k] + i, md) * phi(first[k] + i, md);
				out.slide[md] = float(std::clamp(e / std::max(double(out.w[md]) * out.w[md], 1e-9), 0.0, 1.0));
			}
			logger::info("modal: {}: the slide's share of its three slowest modes: {:.2f}, {:.2f}, {:.2f}", pt.name, want > 0 ? out.slide[0] : 0.0f, want > 1 ? out.slide[1] : 0.0f,
				want > 2 ? out.slide[2] : 0.0f);
			logger::info("modal: {}: base of {} points slides on the chest wall ({:.2f} N/m each); the tip is {:.0f} N/m up and down, {:.0f} more against moving up",
				pt.name, bases, kt, flex > 0.0 ? 1.0 / flex : 0.0, out.tipK);
			return out;
		}
	}

	namespace
	{
		// the cache: one file per part, named by a hash of everything its modes come from
		constexpr std::uint32_t kCacheVersion = 6;  // raise when the solve changes: the only thing that makes a cached part stale

		struct Hash
		{
			std::uint64_t h{ 1469598103934665603ull };
			void          Add(const void* a_p, std::size_t a_n)
			{
				const auto* b = static_cast<const std::uint8_t*>(a_p);
				for (std::size_t i = 0; i < a_n; ++i) h = (h ^ b[i]) * 1099511628211ull;
			}
			template <class T>
			void Add(const T& a_v) { Add(&a_v, sizeof(T)); }
		};

		std::uint64_t PartKey(const Cage::Result& r, std::uint32_t a_pi, float a_unit, const Tissue& t, bool a_nonlinear)
		{
			const auto& pt = r.parts[a_pi];
			Hash        h;
			h.Add(a_nonlinear);
			h.Add(kCacheVersion), h.Add(kModes), h.Add(a_unit);
			for (float v : { t.E, t.skinE, t.nu, t.nodalPressure ? 1.0f : 0.0f, t.rho, t.slideK, t.upRatio }) h.Add(v);
			h.Add(pt.name.data(), pt.name.size()), h.Add(pt.cell), h.Add(pt.points), h.Add(pt.tets);
			if (std::size_t(pt.firstPoint) + pt.points <= r.points.size()) h.Add(r.points.data() + pt.firstPoint, std::size_t(pt.points) * sizeof(r.points[0]));
			for (std::uint32_t ti = pt.firstTet; ti < pt.firstTet + pt.tets && ti < r.tets.size(); ++ti)
				for (auto c : r.tets[ti]) h.Add(std::uint32_t(c - pt.firstPoint));
			return h.h;
		}

		std::filesystem::path CachePath(std::uint64_t a_key)
		{
			const auto dir = SOMBody::CacheDir();
			if (dir.empty()) return {};
			return dir / "modes" / fmt::format("{:016x}.bin", a_key);
		}

		template <class T>
		void Put(std::ofstream& f, const std::vector<T>& v)
		{
			const std::uint64_t n = v.size();
			f.write(reinterpret_cast<const char*>(&n), 8);
			f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(n * sizeof(T)));
		}
		template <class T>
		bool Get(std::ifstream& f, std::vector<T>& v)
		{
			std::uint64_t n = 0;
			if (!f.read(reinterpret_cast<char*>(&n), 8) || n > (1ull << 28)) return false;
			v.resize(n);
			return bool(f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(T))));
		}

		void Save(const Part& p, std::uint64_t a_key)
		{
			const auto path = CachePath(a_key);
			if (path.empty()) return;
			std::error_code ec;
			std::filesystem::create_directories(path.parent_path(), ec);
			const auto tmp = path.string() + ".tmp";
			{
				std::ofstream f(tmp, std::ios::binary);
				if (!f) return;
				f.write(reinterpret_cast<const char*>(&kCacheVersion), 4);
				f.write(reinterpret_cast<const char*>(&p.modes), 4);
				f.write(reinterpret_cast<const char*>(p.centre.data()), 12);
				f.write(reinterpret_cast<const char*>(&p.movingKg), 4);
				f.write(reinterpret_cast<const char*>(&p.tipK), 4);
				const std::uint32_t hy = p.nonlinear ? 1 : 0;
				f.write(reinterpret_cast<const char*>(&hy), 4);
				Put(f, p.w), Put(f, p.P), Put(f, p.tipUp), Put(f, p.slide), Put(f, p.field);
				if (!f) return;
			}
			std::filesystem::rename(tmp, path, ec);  // whole or not at all
		}

		bool Load(Part& p, std::uint64_t a_key)
		{
			const auto path = CachePath(a_key);
			std::ifstream f(path, std::ios::binary);
			if (path.empty() || !f) return false;
			std::uint32_t ver = 0;
			if (!f.read(reinterpret_cast<char*>(&ver), 4) || ver != kCacheVersion) return false;
			f.read(reinterpret_cast<char*>(&p.modes), 4);
			f.read(reinterpret_cast<char*>(p.centre.data()), 12);
			f.read(reinterpret_cast<char*>(&p.movingKg), 4);
			f.read(reinterpret_cast<char*>(&p.tipK), 4);
			std::uint32_t hy = 0;
			f.read(reinterpret_cast<char*>(&hy), 4);
			p.nonlinear = hy != 0;
			if (!f || !Get(f, p.w) || !Get(f, p.P) || !Get(f, p.tipUp) || !Get(f, p.slide) || !Get(f, p.field)) return false;
			return p.modes <= kModes && p.field.size() % kStride == 0 && p.w.size() >= p.modes && p.P.size() >= p.modes && p.tipUp.size() >= p.modes && p.slide.size() >= p.modes;
		}
	}

	Tissue ForPart(const std::string& a_part, const Tissue& a_base)
	{
		Tissue t = a_base;
		const bool butt = a_part == "L butt" || a_part == "R butt", belly = a_part == "belly";
		if (!butt && !belly) return t;
		// fat over muscle (the cage's deepest points ride the bone; what's between them and the skin is fat on muscle, not the
		// breast's fat held by skin): its soft-tissue vibration in running is 5-15 Hz, damped 0.3-0.5 of critical (thigh and
		// buttock: Wakeling & Nigg 2001, Boyer & Nigg 2007). Kept to the low, fat-dominated end: lowest mode ~5 Hz for the
		// butt, ~4 Hz for the belly. No stiffening against moving up (that was measured on breasts)
		t.E = butt ? kButtE : kBellyE;
		t.skinE = a_base.skinE * t.E / a_base.E;
		t.upRatio = 1.0f;
		t.zeta = butt ? 0.35f : 0.4f;
		return t;
	}

	namespace
	{
		// the parts given (each on its own thread: they share nothing), each read from the cache when it's there; a_nonlinear:
		// the breasts hyperelastic; a_cachedOnly: a part not in the cache is left out
		std::vector<Part> Run(const Cage::Result& a_cage, const std::vector<std::uint32_t>& a_parts, float a_unit, const Tissue& a_tissue, bool a_nonlinear,
			const std::atomic<bool>* a_stop)
		{
			std::vector<std::future<Part>> jobs;
			for (auto pi : a_parts)
				jobs.push_back(std::async(std::launch::async, [&a_cage, pi, a_unit, &a_tissue, a_nonlinear, a_stop] {
					const auto s0 = std::chrono::steady_clock::now();
					const bool nl = false;
					const Tissue tp = ForPart(a_cage.parts[pi].name, a_tissue);
					const auto   key = PartKey(a_cage, pi, a_unit, tp, nl);
					Part       p;
					const bool cached = Load(p, key);
					if (cached) p.part = pi;
					else {
						p = SolvePart(a_cage, pi, a_unit, tp, nl, a_stop);
						if (p.modes && !(a_stop && a_stop->load())) Save(p, key);
					}
					p.zeta = tp.zeta;
					if (p.modes) {
						std::string hz;
						for (std::uint32_t k = 0; k < std::min<std::uint32_t>(p.modes, 6); ++k) hz += fmt::format(" {:.2f}", p.w[k] / 6.2831853f);
						logger::info("modal: {}: {} modes{} {} in {:.0f} ms, {:.2f} kg moving; lowest (Hz):{}", a_cage.parts[pi].name, p.modes, p.nonlinear ? " (hyperelastic)" : "",
							cached ? "from the cache" : "solved", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count(), p.movingKg, hz);
					}
					return p;
				}));
			std::vector<Part> parts;
			for (auto& j : jobs)
				if (auto p = j.get(); p.modes) parts.push_back(std::move(p));
			return parts;
		}
	}

	std::vector<Part> Solve(const Cage::Result& a_cage, float a_unit, const Tissue& a_tissue, const std::atomic<bool>* a_stop, bool* a_pending)
	{
		const auto t0 = std::chrono::steady_clock::now();
		if (a_pending) *a_pending = false;  // every part is solved linear, here: nothing follows
		std::vector<std::uint32_t> want;
		for (std::uint32_t pi = 0; pi < a_cage.parts.size(); ++pi)
			if (SoftPart(a_cage.parts[pi].name)) want.push_back(pi);
		auto parts = Run(a_cage, want, a_unit, a_tissue, false, a_stop);
		if (a_stop && a_stop->load()) {
			logger::info("modal: abandoned (the shape it was for is gone)");
			return {};
		}
		logger::info("modal: {} parts ready in {:.0f} ms", parts.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
		return parts;
	}

	// how a mode's damping ratio grows with its frequency (1: in proportion, stiffness-proportional)
	constexpr float kDampSlope = 1.0f;

	void State::Step(const Part& a_part, float a_zeta, const std::array<float, 3>& a_f, float a_dt, float a_wScale, const float* a_extra, const float* a_wModes)
	{
		// damping that grows with frequency: tissue's loss is viscous (Kelvin-Voigt: its damping force follows the strain rate), so
		// each mode's ratio grows with its frequency, ~stiffness-proportional (Rayleigh's beta); the lowest mode keeps a_zeta, so the
		// whole part's swing is as tuned, and its quick local ripples (a slap, a contact's dent) die in a cycle or two
		const float z0 = std::clamp(a_zeta, 0.0f, 0.95f);
		float       w0 = 0.0f;
		for (std::uint32_t k = 0; k < a_part.modes; ++k)
			if (a_part.w[k] > 0.0f && (w0 <= 0.0f || a_part.w[k] < w0)) w0 = a_part.w[k];
		const bool  asym = a_part.tipK > 0.0f && a_part.tipUp.size() >= a_part.modes;
		// substeps only for the upward stiffening (it couples the modes, and is held over each); the modes alone are exact
		const int   sub = asym ? std::clamp(int(std::ceil(a_dt * 480.0f)), 1, 48) : 1;
		const float h = a_dt / float(sub);
		for (int si = 0; si < sub; ++si) {
			float push = 0.0f;
			if (asym) {
				float up = 0.0f;
				for (std::uint32_t k = 0; k < a_part.modes; ++k) up += a_part.tipUp[k] * q[k];
				push = -a_part.tipK * std::max(up, 0.0f);  // N on the tip, down, while it's above where it rests
			}
			for (std::uint32_t k = 0; k < a_part.modes; ++k) {
				const float w = a_part.w[k] * a_wScale * (a_wModes ? a_wModes[k] : 1.0f);
				if (w <= 0.0f) continue;
				const float z = std::min(z0 * std::pow(a_part.w[k] / w0, kDampSlope), 0.95f);
				float fm = a_part.P[k][0] * a_f[0] + a_part.P[k][1] * a_f[1] + a_part.P[k][2] * a_f[2];
				if (asym) fm += a_part.tipUp[k] * push;
				if (a_extra) fm += a_extra[k];
				// exact for forcing held over the step: about its static point qs the free damped motion
				const float qs = fm / (w * w), x0 = q[k] - qs, v0 = qd[k];
				const float wd = w * std::sqrt(1.0f - z * z), e = std::exp(-z * w * h);
				const float c = std::cos(wd * h), s = std::sin(wd * h), B = (v0 + z * w * x0) / wd;
				const float xs = x0 * c + B * s;
				q[k] = qs + e * xs;
				qd[k] = e * (-z * w * xs + (-x0 * wd * s + B * wd * c));
			}
		}
	}
}
