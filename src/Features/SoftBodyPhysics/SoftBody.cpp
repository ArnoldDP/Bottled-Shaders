// Carried over from SOMBody Physics as it stood; warnings are off for the file until it is brought to this project's level.
#pragma warning(push, 0)

#include <numbers>
#include <fstream>
#include <unordered_set>
#include "SoftBody.h"

#include "Globals.h"
#include "Utils/D3D.h"

#include "Cage.h"
#include "Modal.h"
#include "Config.h"
#include "Perf.h"
#include "Xpbd.h"

#include <d3d11.h>
#include <d3dcompiler.h>
#include <nlohmann/json.hpp>

namespace SoftBody
{
	namespace
	{
		std::atomic<int>          g_buildsRunning{ 0 };
		std::atomic<int>          g_buildStage{ 0 };
		std::atomic<std::int64_t> g_buildsSince{ 0 };
	}

	Building Progress()
	{
		Building b;
		b.count = g_buildsRunning.load();
		if (!b.count) return b;
		b.stage = g_buildStage.load();
		const auto since = std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(g_buildsSince.load()));
		b.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
		return b;
	}

	namespace
	{
		std::string Flags(RE::BSGraphics::Vertex::Flags f)
		{
			using V = RE::BSGraphics::Vertex;
			std::string s;
			auto add = [&](V::Flags a_f, const char* a_n) {
				if (f & a_f) s += s.empty() ? a_n : std::string("|") + a_n;
			};
			add(V::VF_VERTEX, "pos"), add(V::VF_UV, "uv"), add(V::VF_UV_2, "uv2"), add(V::VF_NORMAL, "normal"), add(V::VF_TANGENT, "tangent");
			add(V::VF_COLORS, "color"), add(V::VF_SKINNED, "skinned"), add(V::VF_EYEDATA, "eye"), add(V::VF_FULLPREC, "fullprec");
			return s;
		}

		std::string Layout(RE::BSGraphics::VertexDesc d)
		{
			using V = RE::BSGraphics::Vertex;
			return std::format("stride {} [{}] pos@{} uv@{} normal@{} tangent@{} color@{} skin@{}", d.GetSize(), Flags(d.GetFlags()),
				d.GetAttributeOffset(V::VA_POSITION), d.GetAttributeOffset(V::VA_TEXCOORD0), d.GetAttributeOffset(V::VA_NORMAL),
				d.GetAttributeOffset(V::VA_BINORMAL), d.GetAttributeOffset(V::VA_COLOR), d.GetAttributeOffset(V::VA_SKINNING));
		}

		// what the GPU buffer is: whether we can copy into it (DEFAULT) or write it from the CPU (DYNAMIC)
		std::string Buffer(RE::ID3D11Buffer* a_buf)
		{
			if (!a_buf) return "none";
			D3D11_BUFFER_DESC d{};
			reinterpret_cast<ID3D11Buffer*>(a_buf)->GetDesc(&d);
			static constexpr const char* kUsage[] = { "DEFAULT", "IMMUTABLE", "DYNAMIC", "STAGING" };
			return std::format("{:p} {} bytes {} bind {:#x} cpu {:#x} misc {:#x}", static_cast<void*>(a_buf), d.ByteWidth, d.Usage < 4 ? kUsage[d.Usage] : "?",
				d.BindFlags, d.CPUAccessFlags, d.MiscFlags);
		}
	}

	void Probe(RE::Actor* a_actor, std::function<void(std::string)> a_done)
	{
		const RE::ActorHandle handle = a_actor ? a_actor->CreateRefHandle() : RE::ActorHandle{};
		SKSE::GetTaskInterface()->AddTask([handle, a_done]() {
			auto actor = handle.get();
			auto* root = actor ? actor->Get3D() : nullptr;
			if (!root) return a_done("No actor 3D");
			int shapes = 0, skinned = 0;
			logger::info("softbody probe: {} ({:08X})", actor->GetDisplayFullName(), actor->GetFormID());
			RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
				++shapes;
				auto&      rd = g->GetGeometryRuntimeData();
				const bool culled = g->GetFlags().any(RE::NiAVObject::Flag::kHidden);
				auto*      skin = rd.skinInstance.get();
				logger::info("  shape '{}' type {} {} rendererData {:p} {}", g->name.c_str(), static_cast<int>(g->GetType().underlying()), culled ? "hidden" : "shown",
					static_cast<void*>(rd.rendererData), Layout(rd.vertexDesc));
				if (rd.rendererData) logger::info("    own buffer: {}", Buffer(rd.rendererData->vertexBuffer));
				if (!skin) return RE::BSVisit::BSVisitControl::kContinue;
				++skinned;
				auto* part = skin->skinPartition.get();
				logger::info("    skin: {} bones, partition {:p}, {} vertices, {} partitions", skin->skinData ? skin->skinData->GetBoneCount() : 0u,
					static_cast<void*>(part), part ? part->vertexCount : 0u, part ? part->numPartitions : 0u);
				if (!part) return RE::BSVisit::BSVisitControl::kContinue;
				for (std::uint32_t i = 0; i < part->numPartitions; ++i) {
					auto& p = part->partitions[i];
					logger::info("    partition {}: {} verts {} tris, {} bones ({} per vertex), {}", i, p.vertices, p.triangles, p.numBones, p.bonesPerVertex, Layout(p.vertexDesc));
					if (p.buffData) {
						logger::info("      vertex buffer: {}", Buffer(p.buffData->vertexBuffer));
						logger::info("      index buffer:  {}  raw verts {:p} raw indices {:p}", Buffer(p.buffData->indexBuffer), static_cast<void*>(p.buffData->rawVertexData),
							static_cast<void*>(p.buffData->rawIndexData));
					}
				}
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			a_done(std::format("{}: {} shapes, {} skinned (details in SOMBodyPhysics.log)", actor->GetDisplayFullName(), shapes, skinned));
		});
	}

	namespace
	{
		// the shapes drawn from our copy (the body and its vagina): each partition's buffer slot, the game's buffer,
		// and ours, with the bones its vertices are skinned to
		// SOMBody (taken as "3BA": one shape, its genitals and canal in it, on 3BA's bones), or a body that's its skin. 3BA's and BHUNP's
		// separate genital shapes ride the body's pelvis cage (ShareCage): drawn from our copy, moved by the body's solved flesh
		constexpr const char* kShapes[] = { "3BA", "HIMBO - Body HP" };
		// (the anus shapes not yet: they need a way in of their own first, and riding the vagina's canal tore them)
		constexpr const char* kRiders[] = { "3BA_Vagina", "BaseShapeVagina", "BaseShapeCanal" };
		inline bool           IsRider(std::string_view a_name) { return std::ranges::find(kRiders, a_name) != std::end(kRiders); }

		struct Shape
		{
			std::string                name;
			RE::BSGeometry*            geom{ nullptr };
			// held, so the shape, its skin and the partition owning the buffer slot outlive any rebuild until we let go:
			// checking them each frame never touches freed memory
			RE::NiPointer<RE::BSGeometry>      keepGeom;
			RE::NiPointer<RE::NiSkinInstance>  keepSkin;
			RE::NiPointer<RE::NiSkinPartition> keepPart;
			std::uint64_t              frame{ ~0ull };      // the frame it was last brought up to date
			RE::BSGraphics::TriShape*  slot{ nullptr };
			RE::NiSkinInstance*        skin{ nullptr };
			std::vector<std::uint16_t> palette;               // the partition's bone list: a vertex's index into it is a skin bone
			ID3D11Buffer*              original{ nullptr };  // the game's (DYNAMIC: morphs write it)
			ID3D11Buffer*              base{ nullptr };      // a copy of it the shader reads
			ID3D11Buffer*              drawn{ nullptr };     // what the shape draws from (written by the shader)
			ID3D11Buffer*              cutIB{ nullptr };     // a genital shape's triangles with the slit cut open where the shaft passes (MakeCut)
			ID3D11Buffer*              bones{ nullptr };     // this frame's bone matrices, skin space to world (3 float4 rows each)
			ID3D11ShaderResourceView*  baseView{ nullptr };
			ID3D11ShaderResourceView*  bonesView{ nullptr };
			ID3D11Buffer*              vbase{ nullptr };     // each vertex's partition's start in the palette (several partitions)
			ID3D11ShaderResourceView*  vbaseView{ nullptr };
			ID3D11UnorderedAccessView* drawnView{ nullptr };
			ID3D11Buffer*              prev{ nullptr };      // last update's drawn vertices behind a 16-byte header (stride, valid): the lit VS's previous position
			ID3D11ShaderResourceView*  prevView{ nullptr };
			bool                       prevValid{ false };
			bool                       plainWas{ false };
			// jiggle: per palette bone a mass on a damped spring (world space): its offset, speed, and the bone's last place and speed
			struct Jig { RE::NiPoint3 off, vel, last, lastV, tot; bool on{ false }; };
			mutable std::vector<Jig>   jig;
			std::vector<std::array<float, 4>> regionShape;  // Cage::Result::regionShape: each region's base, height, normal
			mutable std::chrono::steady_clock::time_point jigAt{};
			// collide mode (plain skin, a body with a split vagina): the body's plain passes wait for the vagina, its seam then held where
			// the vagina's solve put it. followOf: per body vertex its welded vagina vertex (index + 1 | the vagina's stride << 20 | 31 - its share x 31 << 27)
			bool                       plainDeferred{ false };
			// the flesh solver (Cage::Result::flesh, tools/softbody-sim/flesh.py): per vertex its softness, region, share, weld; the welded
			// neighbours and the regions' members; how many regions (one shape-match sum each per sweep)
			ID3D11Buffer*              fleshV{ nullptr };
			ID3D11ShaderResourceView*  fleshVView{ nullptr };
			ID3D11Buffer*              fleshW{ nullptr };
			ID3D11ShaderResourceView*  fleshWView{ nullptr };
			std::uint32_t              fleshRegions{ 0 };
			std::vector<std::uint8_t>  plainParams;
			ID3D11Buffer*              followOf{ nullptr };
			ID3D11ShaderResourceView*  followOfView{ nullptr };
			bool                       lean{ false };         // its cage build has no lattice (the plain skin solver): nothing of the cage runs     // the plain skin solver ran last frame (its state in skinD is live)
			ID3D11Buffer*              skinD{ nullptr };      // per vertex: the cage's displacement as embedded, then smoothed over the skin (3 float4)
			ID3D11UnorderedAccessView* skinDView{ nullptr };
			ID3D11Buffer*              selfB{ nullptr };     // self-collision's spatial hash (the shader's kSelfH cells, then 3 per vertex)
			ID3D11UnorderedAccessView* selfView{ nullptr };
			ID3D11Buffer*              ring{ nullptr };      // each vertex's triangles (its two other corners, wound), behind count + 1 offsets
			ID3D11ShaderResourceView*  ringView{ nullptr };
			// milestone 2: the cage, built on a worker from a readback of the morphed body
			ID3D11Buffer*              staging{ nullptr };   // the readback, until it's mapped
			std::shared_ptr<Cage::Input> cageIn;
			std::shared_ptr<std::atomic<bool>> buildStop;  // set when the shape goes: its build (cage and modes) stops
			std::vector<std::uint16_t> tris;     // a genital shape's triangles, for the cage to carve its canal along
			std::uint64_t              gen{ 0 };             // which take-up this shape belongs to (a late build for an older one is dropped)
			ID3D11Buffer*              cagePts{ nullptr };
			ID3D11Buffer*              cageEmbed{ nullptr };
			ID3D11ShaderResourceView*  cagePtsView{ nullptr };
			ID3D11ShaderResourceView*  cageEmbedView{ nullptr };
			ID3D11Buffer*              openC{ nullptr };  // the vagina's opening coordinates (Cage::Result::opening), 3 per vertex
			ID3D11ShaderResourceView*  openCView{ nullptr };
			ID3D11ShaderResourceView*  drawnSRV{ nullptr };  // what is drawn, readable (a rider's edge welds to the body's)
			ID3D11ShaderResourceView*  weldDrawn{ nullptr };  // a rider: the body's drawn and rest vertices
			ID3D11ShaderResourceView*  weldBase{ nullptr };
			ID3D11Buffer*              skinM{ nullptr };  // capture only: each vertex's skin rows, as the shader skinned it, then each vertex's bone swing (flesh)
			ID3D11UnorderedAccessView* skinMView{ nullptr };
			std::vector<std::uint8_t>  lastParams;  // capture only: the frame's parameters as uploaded
			ID3D11Buffer*              cageGrid{ nullptr };      // per part: its lattice's place in cageGridPts and size (the smooth ride)
			ID3D11ShaderResourceView*  cageGridView{ nullptr };
			ID3D11Buffer*              cageGridPts{ nullptr };
			ID3D11ShaderResourceView*  cageGridPtsView{ nullptr };
			ID3D11Buffer*              cageSkin{ nullptr };   // each cage point's bones and weights
			ID3D11ShaderResourceView*  cageSkinView{ nullptr };
			ID3D11Buffer*              cageWorld{ nullptr };  // the cage points as skinned (and later solved) this frame
			ID3D11UnorderedAccessView* cageWorldView{ nullptr };
			ID3D11Buffer*              cageState{ nullptr };  // the points' simulated position and velocity, kept between frames
			ID3D11UnorderedAccessView* cageStateView{ nullptr };
			ID3D11Buffer*              cageNbr{ nullptr };  // lattice neighbours, 20 per point
			ID3D11ShaderResourceView*  cageNbrView{ nullptr };
			ID3D11Buffer*              cageTet{ nullptr };     // the cage's tetrahedra (4 point indices each)
			ID3D11ShaderResourceView*  cageTetView{ nullptr };
			ID3D11Buffer*              cagePtTet{ nullptr };   // per point: where its tetrahedra start (points + 1), then their indices
			ID3D11ShaderResourceView*  cagePtTetView{ nullptr };
			ID3D11Buffer*              cagePtPart{ nullptr };   // each point's part
			ID3D11ShaderResourceView*  cagePtPartView{ nullptr };
			ID3D11Buffer*              cageParts{ nullptr };    // per part: first point, points, skin per vertex (float bits), base point
			ID3D11ShaderResourceView*  cagePartsView{ nullptr };
			std::vector<float>         popPrev;   // diagnostics: the last offsets read back
			std::vector<std::string>   popPart;   // per point: its part's name
			std::vector<std::string>   partBone;  // per cage part: the spring bone whose swing it carries ("": none)
			std::vector<std::string>   partName;  // per cage part: its name in the cage
			SOMBody::Xpbd::Body        xpbd;      // the XPBD solver's state (Xpbd.h), used when the setting picks it
			bool                       xpbdWas{ false };  // it ran last frame (a switch starts it from rest)
			// XPBD's rigid cores (kCoreParts): the frame each is kept in (the chest for breasts, the pelvis below) and, for the breasts, where
			// it pivots (Breast01; the others pivot on their base, found by the solver)
			struct Swing
			{
				bool  on{ false };
				float world[3][3]{ { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };  // the chest's rotation this frame (the core's frame)
				float pivot[3]{};
			} swing[5];
			std::uint64_t              popAt{ 0 };
			std::uint64_t              popLogged{ 0 };
			ID3D11Buffer*              cageSums{ nullptr };     // per part, fixed point, summed each frame: volume lost, centre (x, y, z)
			ID3D11Buffer*              cageGas{ nullptr };      // per part, never leaves the GPU: the skin's dent (for next frame), the pressure, how much a unit of it swells
			ID3D11UnorderedAccessView* cageGasView{ nullptr };
			ID3D11Buffer*              tetCorr{ nullptr };      // per tetrahedron and corner, a material sweep's correction (w = 1: counts)
			ID3D11UnorderedAccessView* tetCorrView{ nullptr };
			ID3D11UnorderedAccessView* cageSumsView{ nullptr };
			std::uint32_t              cageTets{ 0 };
			std::chrono::steady_clock::time_point last{};
			ID3D11Buffer*              dbg{ nullptr };  // diagnostics: a readback of the cage's offsets now and then
			std::uint32_t              dbgFrame{ 0 };
			bool                       dbgPending{ false };
			std::uint32_t              cagePoints{ 0 };
			bool                       split{ false };  // a body whose vagina is its own shape riding its cage: its canal's rim is the outer lips (they part, not hug)
			std::uint32_t              stride{ 0 }, count{ 0 }, skinAt{ 0 }, normalAt{ 0 }, tangentAt{ 0 }, texAt{ 0 };  // where the vertex keeps its normal, tangent, UV
			std::vector<std::string>   boneNames;  // a rider's, by palette index (for the cage: which of it is the slit)
			// the soft parts' modes (Modal.h): per point kModes + 3 float4 of mode shapes and static correction, and per part
			// this frame (8 float4 each, 16 parts): its frame's rows (skin to world, w: the forcing along that skin axis), then
			// its modes' amplitudes
			ID3D11Buffer*              cageModal{ nullptr };
			ID3D11ShaderResourceView*  cageModalView{ nullptr };
			ID3D11Buffer*              modalQ{ nullptr };
			ID3D11ShaderResourceView*  modalQView{ nullptr };
			std::vector<Modal::Part>   modal;
			std::vector<Modal::State>  modalState;
			struct ModalFrame
			{
				bool         fresh{ true };
				RE::NiPoint3 p{}, v{}, a{};  // the frame's position, and its velocity and acceleration filtered (against the actor's root)
				bool         travelFresh{ true };
				RE::NiPoint3 pl{}, root{}, travelV{};  // the frame against the root, the root, and the travel's velocity as the flesh follows it
				bool         gFresh{ true };
				RE::NiPoint3 g{};            // the pose's gravity in the skin's axes, eased (a hyper part's shapes)
				// contact friction: last frame's contact points (skinned) and capsules, to tell how each moved since
				std::chrono::steady_clock::time_point touchWhen{};
				std::vector<RE::NiPoint3>             ptPrev;
				std::vector<std::array<float, 6>>     capPrev;  // per list, per capsule: a.xyz, b.xyz (list * 96 + index)
				std::uint32_t                         capN[3]{};
				// flesh on flesh: where this part's skin points ended the last step (with the modes), where they sit at rest (no modes),
				// their outward ways and how far each moved over the frame, for the shape's other parts to collide with
				std::uint32_t             surfTick{ 0 };
				std::vector<RE::NiPoint3> surfX, surfBase, surfN, surfMove;
			};
			std::vector<ModalFrame>    modalFrame;
			std::uint32_t              modalTick{ 0 };  // StepModes's count of frames
			std::chrono::steady_clock::time_point modalLogged{};  // this shape's last modal log
			// modal contact: per cage part, a spread of its skin points (cage points at the surface) skinned on the CPU, so the capsules
			// touching it push its modes (the whole part moves, swings and rolls off a hand) and not only dent it on the GPU
			struct ContactPt
			{
				std::uint32_t local;   // its index in the part (the modes' field)
				std::uint8_t  b[4];    // palette indices
				float         w[4];
				float         rest[3];  // skin space
				float         n[3];     // its outward way (skin space): from the part's middle
			};
			std::vector<std::vector<ContactPt>> contactPts;
			// per part: half the spacing of its contact points (skin units). The modes' contact widens each capsule by it, so a finger thinner than
			// the spacing can't slip between the points: the part moves off it whole, and the GPU only dents what's left
			std::vector<float>                  contactPad;
			// the vagina's opening by its own bones (tools/softbody-sim/teardrop.py): its rest shape and its weights on the four slit bones
			// (L/R Pussy02, VaginaB1, Clitoral1), and each bone's slide in skin space: fitted to the shafts each frame, then followed on a
			// stiff spring. The slides move the bones' rows, so the skin layer and the body's seam ride the fitted teardrop
			struct Tear
			{
				std::vector<RE::NiPoint3>         rest;
				std::vector<std::array<float, 4>> w;
				int                               k[4]{ -1, -1, -1, -1 }, pelvis{ -1 };
				RE::NiPoint3                      goal[4]{}, m[4]{}, v[4]{};
			};
			mutable Tear                        tear;
		};
		struct SwapState
		{
			RE::ActorHandle    actor;
			std::vector<Shape> shapes;
		};
		std::mutex                                     g_lock;
		// every actor whose body is drawn from our copy: the one picked in the menu, and (automatic) everyone in an
		// OStim scene
		struct Held
		{
			SwapState       sw;
			RE::NiAVObject* root{ nullptr };  // its 3D root when its shapes were taken up (compared only)
			bool            searching{ false };
			std::uint64_t   lastSearch{ 0 };
			std::uint32_t   readopted{ 0 };
			RE::NiAVObject* emptyRoot{ nullptr };  // a 3D searched and found without a body we know (not searched again)
			std::shared_ptr<const Cage::Result> cage;  // its body's last cage build
			std::shared_ptr<const std::vector<Modal::Part>> modes;  // and that cage's soft parts' modes
			std::uint32_t   cageCount{ 0 };             // for a body of this many vertices
			// a new OBody preset: when it came, and the body's shape as last looked at (it's built again once that holds still)
			std::uint64_t   reshapeAt{ 0 }, reshapeSum{ 0 }, builtSum{ 0 };
		};
		std::mutex                 g_reshapeLock;
		std::vector<RE::FormID>    g_reshaped;  // from OBody's thread, for the render thread

		// the shape's positions (SE: three floats first), quantized so float noise isn't a change of shape
		std::uint64_t ShapeSum(const std::uint8_t* a_raw, std::uint32_t a_count, std::uint32_t a_stride)
		{
			std::uint64_t sum = 0xCBF29CE484222325ull;
			for (std::uint32_t v = 0; v < a_count; ++v) {
				float p[3];
				std::memcpy(p, a_raw + static_cast<std::size_t>(v) * a_stride, 12);
				for (float x : p) sum = (sum ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(x * 200.0f))) * 0x100000001B3ull;
			}
			return sum;
		}
		std::vector<std::unique_ptr<Held>>             g_held;
		RE::ActorHandle                                g_manual;      // the menu's actor
		// who is near the camera, gathered on the game's thread every half second: the nude bodies we could take up (nearest first, the player
		// ahead of everyone; within the drop range) and everyone loaded near enough for their hands and limbs to touch a held body
		struct Candidate
		{
			RE::ActorHandle actor;
			float           dist;
		};
		std::mutex                   g_nearLock;
		std::vector<Candidate>       g_candidates;  // under g_nearLock
		std::vector<RE::ActorHandle> g_near;        // under g_nearLock
		std::atomic<bool>            g_gathering{ false };
		constexpr float              kDropRange = 1.25f;  // a held body is let go this much further out than a new one is taken up
		constexpr float              kTouchRange = 160.0f;  // units between roots: another actor's hands and limbs collide with a held body
		std::optional<std::pair<RE::ActorHandle, int>> g_want;  // asked from the menu, done on the render thread
		int                                            g_mode = 0;
		ID3D11ComputeShader*                           g_cs = nullptr; ID3D11ComputeShader* g_turn = nullptr; ID3D11ComputeShader* g_cage = nullptr; ID3D11ComputeShader* g_coupleA = nullptr; ID3D11ComputeShader* g_coupleB = nullptr; ID3D11ComputeShader* g_settle = nullptr; ID3D11ComputeShader* g_volA = nullptr; ID3D11ComputeShader* g_volB = nullptr; ID3D11ComputeShader* g_pTet = nullptr; ID3D11ComputeShader* g_pPt = nullptr; ID3D11ComputeShader* g_pApply = nullptr; ID3D11ComputeShader* g_pU = nullptr; ID3D11ComputeShader* g_pGas = nullptr; ID3D11ComputeShader* g_swayOut = nullptr; ID3D11ComputeShader* g_skinIn = nullptr; ID3D11ComputeShader* g_smA = nullptr; ID3D11ComputeShader* g_smB = nullptr; ID3D11ComputeShader* g_tetA = nullptr; ID3D11ComputeShader* g_tetB = nullptr; ID3D11ComputeShader* g_gatA = nullptr; ID3D11ComputeShader* g_gatB = nullptr; ID3D11ComputeShader* g_modal = nullptr; ID3D11ComputeShader* g_plainIn = nullptr; ID3D11ComputeShader* g_plainA = nullptr; ID3D11ComputeShader* g_plainB = nullptr; ID3D11ComputeShader* g_plainOut = nullptr; ID3D11ComputeShader* g_fleshA = nullptr; ID3D11ComputeShader* g_fleshB = nullptr; ID3D11ComputeShader* g_selfClear = nullptr; ID3D11ComputeShader* g_selfCount = nullptr; ID3D11ComputeShader* g_selfScan = nullptr; ID3D11ComputeShader* g_selfFill = nullptr; ID3D11ComputeShader* g_selfPush = nullptr; ID3D11ComputeShader* g_selfCopy = nullptr;
		ID3D11Buffer*                                  g_params = nullptr;
		ID3D11Buffer*                                  g_sub = nullptr;  // the plain solver's substep constants (b1)
		ID3D11Buffer*                                  g_dbgCb = nullptr;  // the debug switches (b2, C:/OCM/capture/dbg.txt), then the teardrop's slides
		struct DbgData
		{
			std::uint32_t dbg[4]{};
			float         slide[4][4]{};  // per slit bone, its slide in skin space
			std::uint32_t k[4]{ ~0u, ~0u, ~0u, ~0u };  // their palette indices (none: ~0)
		};
		DbgData g_dbgData;
		void WriteDbg(ID3D11DeviceContext* ctx)
		{
			if (D3D11_MAPPED_SUBRESOURCE m{}; g_dbgCb && ctx->Map(g_dbgCb, 0, D3D11_MAP_WRITE_DISCARD, 0, &m) == S_OK) std::memcpy(m.pData, &g_dbgData, sizeof(g_dbgData)), ctx->Unmap(g_dbgCb, 0);
		}
		std::uint32_t                                  g_dbg = 0;          // as last read; see kDbg*
		constexpr int                                  kSmoothPairs = 12;  // Jacobi sweeps over the skin, in pairs

		// mode 1 pushes every vertex out from the body's middle line in the shape's own space (no skinning needed);
		// mode 2 is the inverse skinning test: each vertex is skinned to the world, kept out of two balls there (the
		// actor's hands), and the push is carried back to the shape's space through the inverse of that vertex's own
		// blended bone matrix, so the game's skinning puts it exactly where it was pushed
		constexpr const char* kShader =
			"cbuffer P : register(b0) { uint count; uint stride; uint skinAt; uint mode; float4 misc; uint4 nc; float4 ca[96]; float4 cb[96]; float4 sway[16]; float4 swayR[48]; float4 drag; };\n"
			// the plain solver's substep (b1): the fraction of the frame it starts and ends at, which, of how many (0: one step, unbound)
			"cbuffer Sub : register(b1) { float subA0; float subA1; uint subK; uint subN; };\n"
			// debug switches (C:/OCM/capture/dbg.txt): 1 = no DQS blend (linear skinning only), 2 = no held vertices (welded and open-edge
			// ones pinned to their skinning), 4 = no bone swing on the skin, 8 = no self-collision, 32 = no following the body (collide mode), 64 = the body's own formula opening back on (off by default: the body follows the vagina), 256 = no opening by the vagina's bones, 512 = no mouth stretch, 1024 = no grip, 2048 = the opening not eased out toward the seam, 128 = the bones' swing not faded round the genitals; flags.txt 16 = plain skinning, nothing of ours on the skin
			"cbuffer Dbg : register(b2) { uint dbgW; uint3 dbgPad; float4 tearD[4]; uint4 tearK; };\n"
			"float stepH() { return subN > 1 ? misc.w / subN : misc.w; } bool lastSub() { return subN <= 1 || subK + 1 >= subN; } float subTo() { return subN > 1 ? subA1 : 1; } float subFrom() { return subN > 1 ? subA0 : 0; }\n"
			"struct Embed { uint4 idx; float3 b; float blend; uint4 idx2; float3 b2; float blend2; };\n"  // near where two parts meet a vertex rides both, weighted (together its softness)
			"StructuredBuffer<float4> cagePts : register(t3);\n"
			"StructuredBuffer<Embed> embed : register(t4);\n"
			// the test wobble: each cage point bobs by its own rest position, the deep (pinned) ones not at all
			"float3 wob(float4 q) { float t = misc.x; return (1 - q.w) * misc.y * float3(0.4 * sin(t * 5 + q.z * 0.35), 0, sin(t * 7 + q.x * 0.4 + q.y * 0.3)); }\n"
			"float3 wobAt(uint4 i, float3 b) { if (i.y == 0xFFFFFFFF) return 0; float4 bb = float4(b, 1 - b.x - b.y - b.z); float3 o = 0; [unroll] for (uint k = 0; k < 4; ++k) o += bb[k] * wob(cagePts[i[k]]); return o; }\n"
			"ByteAddressBuffer   src : register(t0);\n"
			"StructuredBuffer<float4> bones : register(t1);\n"
			"StructuredBuffer<uint> vbase : register(t7);\n"  // where the vertex's partition starts in the concatenated palette
			"RWByteAddressBuffer dst : register(u0);\n"
			// Better Body Deformation's dual quaternion skinning (asdasdduck, GPL-3, Shaders/Common/Skinned.hlsli), ported:
			// quaternions are (w, x, y, z) as there
			"float4 qmul(float4 a, float4 b) { return float4(a.x * b.x - dot(a.yzw, b.yzw), a.x * b.yzw + b.x * a.yzw + cross(a.yzw, b.yzw)); }\n"
			"float4 toQuat(float3x3 r) {\n"
			"	float4 q; float tr = r[0][0] + r[1][1] + r[2][2];\n"
			"	if (tr > 0) { float s = sqrt(tr + 1) * 2; q = float4(0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s); }\n"
			"	else if (r[0][0] >= r[1][1] && r[0][0] >= r[2][2]) { float s = sqrt(max(0, 1 + r[0][0] - r[1][1] - r[2][2])) * 2; q = float4((r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s); }\n"
			"	else if (r[1][1] >= r[2][2]) { float s = sqrt(max(0, 1 + r[1][1] - r[0][0] - r[2][2])) * 2; q = float4((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s); }\n"
			"	else { float s = sqrt(max(0, 1 + r[2][2] - r[0][0] - r[1][1])) * 2; q = float4((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s); }\n"
			"	return normalize(q);\n"
			"}\n"
			"float3x3 toRot(float4 q) { float w = q.x, x = q.y, y = q.z, z = q.w;\n"
			"	return float3x3(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)); }\n"
			"bool dq(uint b, float3 c, out float4 real, out float4 dual, out float sc) {\n"
			"	real = float4(1, 0, 0, 0); dual = 0; sc = 0;\n"
			"	float4 r0 = bones[b], r1 = bones[b + 1], r2 = bones[b + 2];\n"
			"	float3 l2 = float3(dot(r0.xyz, r0.xyz), dot(r1.xyz, r1.xyz), dot(r2.xyz, r2.xyz)); float s2 = dot(l2, 1) / 3;\n"
			"	if (!(s2 > 1e-12)) return false;\n"
			"	float3x3 r = float3x3(r0.xyz, r1.xyz, r2.xyz) * rsqrt(s2); float tol = 0.0001;\n"
			"	if (!(all(abs(l2 / s2 - 1) <= tol) && abs(dot(r[0], r[1])) <= tol && abs(dot(r[0], r[2])) <= tol && abs(dot(r[1], r[2])) <= tol && abs(dot(cross(r[0], r[1]), r[2]) - 1) <= tol)) return false;\n"
			"	real = toQuat(r); sc = sqrt(s2); dual = 0.5 * qmul(float4(0, float3(r0.w, r1.w, r2.w) - c), real); return true;\n"
			"}\n"
			"bool dqs(uint4 i, float4 w, out float3x4 m) {\n"
			"	m = (float3x4)0; float tw = dot(w, 1); bool ok = tw > 1e-8 && all(w >= 0);\n"
			"	float4 q[4], d[4]; float s[4]; float3 c = 0; [unroll] for (uint j = 0; j < 4; ++j) c += w[j] * float3(bones[i[j]].w, bones[i[j] + 1].w, bones[i[j] + 2].w); c /= max(tw, 1e-8);\n"
			"	[unroll] for (uint k = 0; k < 4; ++k) { q[k] = float4(1, 0, 0, 0); d[k] = 0; s[k] = 0; if (w[k] > 0) ok = dq(i[k], c, q[k], d[k], s[k]) && ok; }\n"
			"	float4 ref = q[0]; float rw = w.x;\n"
			"	[unroll] for (uint k = 1; k < 4; ++k) if (w[k] > rw) { ref = q[k]; rw = w[k]; }\n"
			"	float4 real = 0, dual = 0;\n"
			"	[unroll] for (uint k = 0; k < 4; ++k) { float sw = w[k] * (dot(ref, q[k]) < 0 ? -1 : 1); real += sw * q[k]; dual += sw * d[k]; }\n"
			"	float n2 = dot(real, real); if (!ok || !(n2 > 1e-12)) return false;\n"
			"	float inv = rsqrt(n2); real *= inv; dual *= inv; dual -= real * dot(real, dual);\n"
			"	float3 t = 2 * (real.x * dual.yzw - dual.x * real.yzw + cross(real.yzw, dual.yzw)) * tw + c;\n"
			"	float3x3 rs = toRot(real) * dot(w, float4(s[0], s[1], s[2], s[3]));\n"
			"	m = float3x4(float4(rs[0], t.x), float4(rs[1], t.y), float4(rs[2], t.z)); return true;\n"
			"}\n"
			// a vertex's (or cage point's) skin-to-world matrix: linear blend, mixed toward DQS by Better Deformation's
			// strengths, exactly as the game draws it. i is palette index * 4 (rows per bone)
			"void skin(uint4 i, float4 w, out float4 r0, out float4 r1, out float4 r2, out float arm) {\n"
			"	r0 = 0; r1 = 0; r2 = 0; arm = 0; float dqsW = 0;\n"
			"	[unroll] for (uint k = 0; k < 4; ++k) { r0 += w[k] * bones[i[k]]; r1 += w[k] * bones[i[k] + 1]; r2 += w[k] * bones[i[k] + 2]; arm += w[k] * bones[i[k] + 3].x; dqsW += w[k] * bones[i[k] + 3].y; }\n"
			"	float3x4 dm; if (!(dbgW & 1) && saturate(dqsW) > 0 && dqs(i, w, dm)) { float a = saturate(dqsW); r0 = lerp(r0, dm[0], a); r1 = lerp(r1, dm[1], a); r2 = lerp(r2, dm[2], a); }\n"
			"}\n"
			// milestone 3: the cage points skinned to the world each frame (the solver will start from here)
			"float3 outOf(float3 w, float4 a, float4 b, float e, bool tight) { float3 ab = b.xyz - a.xyz; float tr = dot(w - a.xyz, ab) / max(dot(ab, ab), 1e-6), t = saturate(tr), fade = 1; if ((a.w < 0 && tr < 0) || (b.w < 0 && tr > 1)) { if (nc.w & 1) return 0; fade = 1 - saturate((tr < 0 ? -tr : tr - 1) * length(ab) / 3.0); if (fade <= 0) return 0; fade = fade * fade * (3 - 2 * fade); } float3 d = w - (a.xyz + ab * (fade < 1 ? tr : t)); float l = length(d), r = lerp(abs(a.w), abs(b.w), t) + e, k = max(0.35 * r, 1.2); if (tight) { k = 0.15 * (r - e); r = r - 0.75 * e - k; } if (l > r + k || l < 1e-4) return 0; return fade * d / l * min(l < r - k ? r - l : (r + k - l) * (r + k - l) / (4 * k), 2.0); }\n"
			// step 4: the hands' capsules push the cage points out (the deep ones stay on the bone)
			"static float3 gN = 0;\n"
			// where the thin capsules and the shafts start in the list (CapsulesFor): the thin press down along the part's way in, the shafts stop at their surface
			"uint thinAt() { return (nc.w >> 24) & 127; } uint tightAt() { return (nc.w >> 13) & 127; }\n"  // the way out of the part being pressed (0: no such way, the capsules push straight out of themselves)
			// a finger pressed into flesh has flesh on one side only. Pushing straight out of the capsule sends anything past its middle up and over the top, so
			// a thin one presses down along the part's own way in: to its underside where it is over the capsule, fading out past its edges and far above it
			"float3 under(float3 x, float4 a, float4 b, float e, bool tight) {\n"
			"	float3 ab = b.xyz - a.xyz; float tr = dot(x - a.xyz, ab) / max(dot(ab, ab), 1e-6), t = saturate(tr), fade = 1;\n"
			"	if ((a.w < 0 && tr < 0) || (b.w < 0 && tr > 1)) { fade = 1 - saturate((tr < 0 ? -tr : tr - 1) * length(ab) / 3.0); if (fade <= 0) return 0; fade = fade * fade * (3 - 2 * fade); }\n"
			"	float3 v = x - (a.xyz + ab * (fade < 1 ? tr : t)); float h = dot(v, gN), side = length(v - h * gN), r = lerp(abs(a.w), abs(b.w), t) + e, k = max(0.35 * r, 1.2);\n"
			"	if (tight) { k = 0.15 * (r - e); r = r - 0.75 * e - k; }\n"
			"	if (side >= r + k) return 0;\n"
			"	float amt = h + sqrt(max(r * r - side * side, 0));\n"
			"	if (amt <= 0) return 0;\n"
			"	amt = amt < k ? amt * amt / (2 * k) : amt - k / 2;\n"
			"	float edge = saturate((r + k - side) / (2 * k)); edge = edge * edge * (3 - 2 * edge);\n"
			"	return -gN * min(amt, 2.0) * fade * edge * (1 - saturate((h - r - 1) / 2));\n"
			"}\n"
			"float3 pushE(float3 x, float e) { float3 d = 0; bool down = dot(gN, gN) > 0.5; [loop] for (uint c = 0; c < nc.x; ++c) { bool thin = c >= thinAt(), tight = c >= tightAt(); d += down && thin ? under(x + d, ca[c], cb[c], e, tight) : outOf(x + d, ca[c], cb[c], e, tight); } return d; }\n"
			"float3 push(float3 x) { return pushE(x, 0); }\n"
			"float3 pushN(float3 x, float e) { float3 d = 0; bool down = dot(gN, gN) > 0.5; uint n = min(nc.x, tightAt()); [loop] for (uint c = 0; c < n; ++c) { bool thin = c >= thinAt(); d += down && thin ? under(x + d, ca[c], cb[c], e, false) : outOf(x + d, ca[c], cb[c], e, false); } return d; }\n"  // the hands' only: not the shafts
			// the push blurred over a small neighbourhood: a coarse mesh's vertices just inside a capsule no longer jump out while
			// their neighbours just outside stay put (the spikes); the skin bulges smoothly instead
			// (the six neighbours in a loop, not six calls: every call is inlined, and the copies made the shader slow to compile)
			"float3 axisOff(uint k, float s) { return float3(k < 2, k >= 2 && k < 4, k >= 4) * ((k & 1) ? -s : s); }\n"
			"float3 pushS(float3 x) { const float s = 0.9; float3 x0 = push(x), d = x0 * 2; [loop] for (uint k = 0; k < 6; ++k) d += push(x + axisOff(k, s)); d /= 8; return dot(x0, x0) > dot(d, d) ? x0 : d; }\n"
			// volume, cheaply: skin just outside a dent rises by part of how far the skin around it went in (the flesh pushed
			// aside), so a press leaves a soft rim instead of a flat-edged hole. The ring's pushes point into the body, the rim
			// goes the other way; a vertex pushed in itself gets none (it is the dent, not the rim)
			// (the presses only: a shaft has flesh all round it, and the rim pulled the lips in onto it)
			"float3 pressAt(float3 x) { float3 d = 0; bool down = dot(gN, gN) > 0.5; [loop] for (uint c = 0; c < min(nc.x, tightAt()); ++c) d += down && c >= thinAt() ? under(x + d, ca[c], cb[c], 0, false) : outOf(x + d, ca[c], cb[c], 0, false); return d; }\n"
			"float3 bulge(float3 x, float3 own) { const float R = 2.2; float3 r = 0; [loop] for (uint k = 0; k < 6; ++k) r += pressAt(x + axisOff(k, R)); float3 b = -0.35 * r / 6; return b * (1 - saturate(length(own) / 0.4)); }\n"
			"float3 hands(float3 x, float depth) { return depth > 0.85 ? 0 : pushE(x, 1.0); }\n"
			// a shaft in a canal: the flesh round it moved out as an incompressible ring would be (its cross-section's area kept: a point r from the
			// axis goes to sqrt(r^2 - r0^2 + R^2), r0 the closed canal's own half-width, R the shaft's), fading out a few units past it. One to one:
			// nothing passes anything (pressing every point inside onto the shaft's surface laid a thin flap's two faces on top of each other,
			// and turned it inside out). Taken from where the point would be without it (its anchor), so it doesn't build up frame on frame
			"float3 expandOf(float3 w, float4 a, float4 b, float e, bool2 ends) { float3 ab = b.xyz - a.xyz; float L2 = max(dot(ab, ab), 1e-6), La = sqrt(L2); float tr = dot(w - a.xyz, ab) / L2, t = saturate(tr), fade = 1, ahead = 0; if ((a.w < 0 && tr < 0) || (b.w < 0 && tr > 1)) { if (nc.w & 1) return 0; fade = 1 - saturate((tr < 0 ? -tr : tr - 1) * La / 3.0); if (fade <= 0) return 0; fade = fade * fade * (3 - 2 * fade); } else ahead = ((tr < 0 && ends.x) ? -tr : (tr > 1 && ends.y) ? tr - 1 : 0) * La; float3 dd = w - (a.xyz + ab * (fade < 1 || ahead > 0 ? tr : t)); float l = length(dd); if (l < 1e-4) return 0; float R = lerp(abs(a.w), abs(b.w), t) * 0.85 + 0.25 * e; R = sqrt(max(R * R - ahead * ahead, 0)); const float r0 = 0.3; float amt = max(sqrt(l * l * l * l / (l * l + r0 * r0) + R * R) - l, 0) * (1 - smoothstep(R + 1.5, R + 3.5, l)); return fade * (dd / l * min(amt, 2.5) + ab / La * (2.0 * max(0.8 - l, 0) * step(0.3, R))); }\n"
			"struct PSkin { uint4 i; float4 w; };\n"
			"StructuredBuffer<PSkin> cageSkin : register(t5);\n"
			"RWStructuredBuffer<float4> cageWorld : register(u1);\n"  // each point's offset from its skinned place (w = depth)
			"RWStructuredBuffer<float4> cageState : register(u2);\n"  // per point: position (w = set), velocity, anchor, scratch offset
			"RWStructuredBuffer<int> cageSums : register(u3);\n"
			"RWStructuredBuffer<int> cageGas : register(u4);\n"
			"RWStructuredBuffer<float4> skinD : register(u5);\n"
			"RWStructuredBuffer<float4> skinMOut : register(u7);\n"  // capture only (unbound otherwise): each vertex's skin rows
			"RWStructuredBuffer<float4> tetCorr : register(u6);\n"  // per vertex: the cage's displacement in the skin's space as embedded (w = 1: smoothed, 0: held), then the smoothing's two buffers
			"StructuredBuffer<uint> cagePtPart : register(t10);\n"
			"StructuredBuffer<uint4> cageGrid : register(t12);\n"  // per part: where its lattice starts in cageGridPts, its corners along x, y, z (0: its vertices ride tetrahedra)
			"StructuredBuffer<uint> cageGridPts : register(t13);\n"
			// a smooth ride (Cage::kSpline): a quadratic B-spline over the 27 lattice points round the vertex, as a Blender lattice deforms; a corner
			// with no point is left out and the rest share its weight
			"float3 splineAt(uint part, float3 g) { uint4 G = cageGrid[part]; if (G.y == 0) return 0; int3 c = int3(round(g)); float3 t = g - c; float3 w[3] = { 0.5 * (0.5 - t) * (0.5 - t), 0.75 - t * t, 0.5 * (0.5 + t) * (0.5 + t) }; float3 o = 0; float ws = 0; [unroll] for (int z = 0; z < 3; ++z) [unroll] for (int y = 0; y < 3; ++y) [unroll] for (int x = 0; x < 3; ++x) { int3 q = c + int3(x, y, z) - 1; if (any(q < 0) || any(q >= int3(G.yzw))) continue; uint id = cageGridPts[G.x + (q.z * G.z + q.y) * G.y + q.x]; if (id == 0xFFFFFFFF) continue; float wk = w[x].x * w[y].y * w[z].z; o += wk * cageWorld[id].xyz; ws += wk; } return ws > 1e-6 ? o / ws : 0; }\n"
			"float3 cageAt(uint4 i, float3 b) { if (i.y == 0xFFFFFFFF) return splineAt(cagePtPart[i.x], b); float4 bb = float4(b, 1 - b.x - b.y - b.z); float3 o = 0; [unroll] for (uint k = 0; k < 4; ++k) o += bb[k] * cageWorld[i[k]].xyz; return o; }\n"
			"float3 cageOff(Embed e) { float3 o = 0; if (e.blend > 0) o += cageAt(e.idx, e.b) * e.blend; if (e.blend2 > 0) o += cageAt(e.idx2, e.b2) * e.blend2; return o; }\n"
			"StructuredBuffer<uint4> cageParts : register(t11);\n"
			"bool canal(uint w) { return (w >> 16) == 0xFFFF; }\n"  // a canal part: no base point, and the part its lost volume goes to (0xFFFF: none)
			// the canal's middle line (Cage: points of no tetrahedron in the canal part, its grid row naming them), skinned as they are this frame
			"uint partCount() { uint n, st; cageParts.GetDimensions(n, st); return n; }\n"
			"bool isLumen(uint k) { return canal(cageParts[k].w) && cageGrid[k].y > 1; }\n"
			// a canal's middle line is pinned (depth 1, no sway), so the cage pass's anchor is its skinned rest place. Skinning it here
			// put ~10 copies of the dual-quaternion skin into skinIn
			"float3 lumenP(uint i) { return cageState[i * 4 + 2].xyz; }\n"
			// a shaft is a chain of segments (one per bone, each end meeting the next): a point takes the one segment of each shaft nearest it. Adding
			// up every segment's push doubled it round each joint, and the bumps ran along the skin as the shaft slid (the clit and anus wormed)
			"uint chainEnd(uint k) { uint j = k + 1; [loop] while (j < nc.x && distance(cb[j - 1].xyz, ca[j].xyz) < 1e-3) ++j; return j; }\n"
			"uint nearSeg(float3 w, uint k, uint ke) { uint bk = k; float bd = 1e9; [loop] for (uint j = k; j < ke; ++j) { float3 ab = cb[j].xyz - ca[j].xyz; float t = saturate(dot(w - ca[j].xyz, ab) / max(dot(ab, ab), 1e-6)); float d = length(w - ca[j].xyz - ab * t); if (d < bd) { bd = d; bk = j; } } return bk; }\n"
			"float inLumen(uint k, uint lp) { float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6), La = sqrt(L2), best = 0; float lo = ca[k].w > 0 ? -1.5 / La : 0, hi = cb[k].w > 0 ? 1 + 1.5 / La : 1;\n"
			"	{ uint4 G = cageGrid[lp]; [loop] for (uint j = 0; j < G.y; ++j) { float3 q = lumenP(G.x + j); float t = clamp(dot(q - ca[k].xyz, ab) / L2, lo, hi); float r = lerp(abs(ca[k].w), abs(cb[k].w), saturate(t)); best = max(best, 1 - smoothstep(r + 0.3, r + 1.0, length(q - ca[k].xyz - ab * t))); } } return best; }\n"
			// which way in a shaft is in: the one its axis runs through (x: the part, 0xFFFF none; y: how surely). A shaft belongs to one: in the
			// vagina running a unit or two toward the back, the anus's middle line was near enough that the anus was carried onto it too
			"float2 shaftIn(uint k0, uint ke) { float2 r = float2(0xFFFF, 0); [loop] for (uint lp = 0; lp < partCount(); ++lp) { if (!isLumen(lp)) continue; float st = 0; [loop] for (uint j = k0; j < ke; ++j) st = max(st, inLumen(j, lp)); if (st > r.y) r = float2(lp, st); } return r; }\n"
			"float lumenDist(float3 w, uint lp) { uint4 G = cageGrid[lp]; float best = 1e9; float3 prev = lumenP(G.x); [loop] for (uint j = 1; j < G.y; ++j) { float3 cur = lumenP(G.x + j); float3 sg = cur - prev; float t = saturate(dot(w - prev, sg) / max(dot(sg, sg), 1e-8)); best = min(best, length(w - prev - sg * t)); prev = cur; } return best; }\n"
			// where a point's rest place goes with a shaft in: in the canal, opened round the canal's own middle (its two walls each go their own way,
			// however far off the middle the shaft runs) and the middle carried onto the shaft, fading a few units out; past the canal's ends (the
			// lips, the deep end), opened round the shaft as before
			// set while a genital shape's own pocket is mapped (its rider pass): it wraps the shaft (the tight map), where the body's skin round
			// the entrance, the outer lips, only parts
			"static bool gWrap = false;\n"
			"static float gOR = 0, gOG = 0; static float3 gOQ = 0, gOC = 0;\n"
			"float3 expandL(float3 w, float e) { gOG = 0;\n"
			"	float3 sd = 0; [loop] for (uint k = tightAt(), ke; k < nc.x; k = ke) { ke = chainEnd(k); uint j = nearSeg(w + sd, k, ke); sd += expandOf(w + sd, ca[j], cb[j], e, bool2(j == k, j == ke - 1)); }\n"
			"	float best = 1e9, past = 0, arcC = 0, arcN = 0; float3 c = 0, dir = float3(0, 0, 1), endA = 0, endB = 0; uint bestL = 0xFFFF;\n"
			"	[loop] for (uint lp = 0; lp < partCount(); ++lp) { if (!isLumen(lp)) continue; uint4 G = cageGrid[lp]; float3 prev = lumenP(G.x), first = prev; float arc = 0;\n"  // the nearest way in's middle line
			"	[loop] for (uint j = 1; j < G.y; ++j) { float3 cur = lumenP(G.x + j); float3 sg = cur - prev; float ls = max(dot(sg, sg), 1e-8); float tr = dot(w - prev, sg) / ls, t = saturate(tr); float3 q = prev + sg * t; float dq = length(w - q);\n"
			"		if (dq < best) { best = dq; bestL = lp; c = q; dir = sg * rsqrt(ls); arcC = arc + sqrt(ls) * t; endA = first; endB = lumenP(G.x + G.y - 1); past = j == 1 && tr < 0 ? -tr * sqrt(ls) : j == G.y - 1 && tr > 1 ? (tr - 1) * sqrt(ls) : 0; } arc += sqrt(ls); prev = cur; } if (bestL == lp) arcN = arc; }\n"
			"	if (best > 1e8) return sd; float inL = 1 - smoothstep(0.0, 2.5, past); if (inL <= 0) return sd;\n"
			// past the shaft's ends the canal opens only as far as a round tip would reach there, whether or not the end is flagged open (both of a shaft's
			// are: its push is radial only). Taking the open tip as the nearest place, at full width, opened the canal two or three units ahead of
			// it and pulled the canal's middle there onto the tip's point: ragged with the shaft half way in
			"	float bestS = 1e9, R = 0, R0 = 1, dg = 0; float3 qs = 0, abS = 0, base = 0; uint ci = 0; [loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke, ++ci) { ke = chainEnd(k0); if ((uint)shaftIn(k0, ke).x != bestL) continue; [loop] for (uint k = k0; k < ke; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6); float tr = dot(c - ca[k].xyz, ab) / L2, t = saturate(tr); float ahead = ((tr < 0 && k == k0) ? -tr : (tr > 1 && k == ke - 1) ? tr - 1 : 0) * sqrt(L2); float3 q = ca[k].xyz + ab * (ahead > 0 ? tr : t); float dq = length(q - c); if (dq + ahead < bestS) { bestS = dq + ahead; qs = q; abS = ab * rsqrt(L2); base = ca[k0].xyz; dg = dot(drag, float4(ci == 0, ci == 1, ci == 2, ci == 3)); float r = lerp(abs(ca[k].w), abs(cb[k].w), t) * 0.85 + 0.25 * e; R0 = r; R = sqrt(max(r * r - ahead * ahead, 0)); } } }\n"
			"	if (bestS > 1e8) return sd; float here = 1 - smoothstep(R0 + 0.5, R0 + 2.0, bestS); if (here <= 0) return sd;\n"  // the shaft isn't in this stretch of the canal
			"	float3 v = w - c; v -= dir * dot(v, dir); float l = length(v); const float r0 = 0.3;\n"
			"	float entr = distance(endA, base) < distance(endB, base) ? arcC : arcN - arcC;\n"  // how far in from the end the shaft comes in at
			// a sphincter's opening (the anus: its middle line flagged in cageGrid.z): the skin round it spreads out in order, its centre onto the shaft
			// and the rest at about its own width beyond (r + R, fading out), so the whole pucker makes the ring. The tight map would put all of its
			// dense middle within a hair of the shaft (the sheet), which only drawing it deep into the canal hid; the walls further in, and the
			// vagina, keep the tight map (their walls on the shaft)
			"	float op = cageGrid[bestL].z == 1 ? 1 - smoothstep(0.75, 2.0, entr) : 0;\n"
			// the vulva at the vagina's entrance: its outer skin (the outer lips) parted by about the shaft's width, the inner (the inner lips, the walls)
			// kept on the shaft by the tight map, the two joined smoothly between (one to one: the part fades slower than the distance grows, so nothing passes)
			"	float opV = cageGrid[bestL].z == 1 || gWrap ? 0 : (1 - smoothstep(0.75, 3.0, entr)) * smoothstep(R + 0.25, R + 1.75, l), partV = R * (1 - smoothstep(R + 1.0, R + 5.0, l));\n"
			"	float tight = max(sqrt(l * l * l * l / (l * l + r0 * r0) + R * R) - l, 0) * (1 - smoothstep(R + 1.5, R + 3.5, l)), spread = R * (1 - smoothstep(0.0, R + 3.5, l));\n"
			"	float3 ld = l > 1e-4 ? v / l * (cageGrid[bestL].z == 1 ? lerp(tight, spread, op) : lerp(tight, max(tight, partV), opV)) : 0;\n"
			"	float3 tr_ = (qs - c) * (1 - smoothstep(R + 0.5, R + 3.5, l)) * (R / max(R0, 1e-3));\n"  // the canal carried onto the shaft
			// the skin closest round the opening drawn in along the shaft, so it rolls in as the way in's first wall; only near the entrance (deeper,
			// the walls would be shoved in on the way out too). Less at a sphincter, whose skin is spread out instead
			"	float3 dw = abS * ((cageGrid[bestL].z == 1 ? 0.75 : 2.0) * max(0.8 - l, 0) * step(0.3, R) * (1 - smoothstep(0.75, 2.0, entr)));\n"
			// the drag (see DragOf): the walls on the shaft and the skin round the opening carried along it as it slides, fading out into the flesh
			"	float3 dr = abS * (dg * step(0.3, R) * (1 - smoothstep(0.3, R + 1.5, l)));\n"
			"	gOR = R; gOG = inL * here; gOQ = qs; gOC = c;\n"
			"	return lerp(sd, ld + tr_ + dw + dr, inL * here);\n"
			"}\n"
			// whether shaft k is in a way in (its axis runs through the vagina's canal's middle line, or the anus's), and the hug: the skin round a shaft in the canal
			// (the lips, inner and outer) drawn in onto it as stretched skin is, its gap to the shaft cut to 0.15 of itself close by, untouched
			// 3.5 units out (in step: nothing passes another). Up to the shaft's tip (a shaft aimed in at the entrance counts as in), not past it, nor round a shaft only lying along the vulva
			"float3 hugOf(float3 x) { float3 hp = 0; [loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke) { ke = chainEnd(k0); uint k = nearSeg(x + hp, k0, ke); float2 si = shaftIn(k0, ke); float in_ = si.y; if (in_ <= 0) continue; { float dOwn = lumenDist(x, (uint)si.x), dOther = 1e9; [loop] for (uint lp = 0; lp < partCount(); ++lp) if (isLumen(lp) && lp != (uint)si.x) dOther = min(dOther, lumenDist(x, lp)); in_ *= saturate((dOther - dOwn) / 1.5 + 0.5); if (in_ <= 0) continue; }\n"
			"	float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6), La = sqrt(L2); float tr = dot(x + hp - ca[k].xyz, ab) / L2, t = saturate(tr); float3 dv = x + hp - ca[k].xyz - ab * t; float ld = length(dv);\n"
			"	float g = ld - lerp(abs(ca[k].w), abs(cb[k].w), t); if (ld < 1e-4 || g <= 0 || g >= 3.5) continue;\n"
			"	float ins = (ca[k].w < 0 || k != k0 ? 1 : smoothstep(-0.75, 0.5, tr * La)) * (cb[k].w < 0 || k != ke - 1 ? 1 : smoothstep(-0.75, 0.5, (1 - tr) * La));\n"
			"	hp -= dv / ld * (g * 0.85 * (1 - smoothstep(0.0, 1.5, g)) * ins * in_); } return hp; }\n"
			// the vagina's opening on a body whose vagina is its own shape (Result::opening): the slit unzipped round the shaft into a teardrop,
			// a circle the shaft's width where it is, narrowing straight to each end of the slit. Each vertex keeps its place along the slit and
			// moves across it: the lips (nearest) onto the shaft, the skin further out less, so the outer lips part and nothing folds
			"StructuredBuffer<float4> openC : register(t16);\n"
			"ByteAddressBuffer weldDrawn : register(t17);\n"
			"ByteAddressBuffer weldBase : register(t18);\n"
			// collide mode, the body's second half: per body vertex its welded vagina vertex (index + 1 | the vagina's stride << 20), and the vagina's solved and rest vertices
			"ByteAddressBuffer followOf : register(t19);\n"
			"ByteAddressBuffer followDrawn : register(t20);\n"
			"ByteAddressBuffer followBase : register(t21);\n"
			"StructuredBuffer<float4> fleshV : register(t22);\n"
			"ByteAddressBuffer fleshW : register(t23);\n"

			"static float gRW = 0;\n"
			// the canal tube stretched along the shaft (Cage: openC past 3 per vertex, its depth past the seam with the vulva and the tube's length
			// from there): its arclength from that seam scaled so the deep end sits half a unit past the tip, each vertex keeping its offset from
			// the shaft's middle line (turned with the line), along the shaft's own curve. Held at the seam, or the join to the slit tore into a
			// slab (tools/softbody-sim combo.stretch_anchor)
			"float3 tubeStretch(uint v, float3 world, float4 r0, float4 r1, float4 r2) {\n"
			"	uint on_, os_; openC.GetDimensions(on_, os_); if (on_ < count * 5) return 0;\n"
			"	float4 T = openC[count * 3 + v * 2], T1 = openC[count * 3 + v * 2 + 1]; float Lr = T1.x; if (T.w < 0 || Lr < 0.05) return 0;\n"
			"	float bestD = 1e9, u = 0, Lc = 0; uint kb0 = 0, kbe = 0; float3 foot = 0, t0 = 0;\n"
			"	[loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke) { ke = chainEnd(k0); float tot = 0; [loop] for (uint j = k0; j < ke; ++j) tot += length(cb[j].xyz - ca[j].xyz); float acc = 0;\n"
			"		[loop] for (uint k = k0; k < ke; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float L = max(length(ab), 1e-5); float t = saturate(dot(world - ca[k].xyz, ab) / (L * L)); float3 qq = ca[k].xyz + ab * t; float dq = length(world - qq); if (dq < bestD) { bestD = dq; u = acc + t * L; foot = qq; t0 = ab / L; kb0 = k0; kbe = ke; Lc = tot; } acc += L; } }\n"
			"	if (bestD > 1e8) return 0; float3 mw = float3(dot(r0, float4(T1.yzw, 1)), dot(r1, float4(T1.yzw, 1)), dot(r2, float4(T1.yzw, 1))); float uj = 0, bm = 1e9, am = 0;\n"
			"	[loop] for (uint k = kb0; k < kbe; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float L = max(length(ab), 1e-5); float t = saturate(dot(mw - ca[k].xyz, ab) / (L * L)); float dq = length(mw - ca[k].xyz - ab * t); if (dq < bm) bm = dq, uj = am + t * L; am += L; }\n"
			"	float near_ = 1 - smoothstep(2.0, 5.0, bestD), ut = Lc + 0.5; if (near_ <= 0 || ut <= uj + Lr || u <= uj) return 0;\n"
			"	float un = uj + (u - uj) * (ut - uj) / Lr, acc = 0; float3 p1 = foot, t1 = t0;\n"
			"	[loop] for (uint k = kb0; k < kbe; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float L = max(length(ab), 1e-5); if (un <= acc + L || k == kbe - 1) { t1 = ab / L; p1 = ca[k].xyz + t1 * (un - acc); break; } acc += L; }\n"
			"	float3 off = world - foot, c = cross(t0, t1); float dd = dot(t0, t1); float3 off2 = off * dd + cross(c, off) + c * dot(c, off) / (1 + max(dd, -0.99));\n"
			"	return (p1 + off2 - world) * near_;\n"
			"}\n"
			"float3 openOf(uint v, float3 world, float4 r0, float4 r1, float4 r2) { gRW = 0;\n"
			"	uint on_, os_; openC.GetDimensions(on_, os_); if (on_ < count * 3) return 0;\n"
			"	float4 A = openC[v * 3], B = openC[v * 3 + 1], H = openC[v * 3 + 2]; if (H.z <= 0) return 0;\n"
			"	float3 sa = float3(dot(r0.xyz, A.xyz), dot(r1.xyz, A.xyz), dot(r2.xyz, A.xyz)), sb = float3(dot(r0.xyz, B.xyz), dot(r1.xyz, B.xyz), dot(r2.xyz, B.xyz));\n"
			"	float3 cr = world - sa * A.w - sb * B.w; float bestD = 1e9, R = 0, R0 = 1, gin = 0; float3 q = 0;\n"
			"	[loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke) { ke = chainEnd(k0); [loop] for (uint k = k0; k < ke; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6); float tr = dot(cr - ca[k].xyz, ab) / L2, t = saturate(tr); float ahead = ((tr < 0 && k == k0) ? -tr : (tr > 1 && k == ke - 1) ? tr - 1 : 0) * sqrt(L2); float3 qq = ca[k].xyz + ab * (ahead > 0 ? tr : t); float dq = length(qq - cr); if (dq + ahead < bestD) { bestD = dq + ahead; q = qq; gin = 1; float r = lerp(abs(ca[k].w), abs(cb[k].w), t) * 0.85 + 0.25; R0 = r; R = sqrt(max(r * r - ahead * ahead, 0)); } } }\n"
			"	if (bestD > 1e8) return 0; float gate = saturate(gin) * (1 - smoothstep(R0 + 0.25, R0 + 1.5, bestD)); if (gate <= 0 || R <= 0) return 0;\n"
			"	float a0 = dot(q - cr, sa), b0 = dot(q - cr, sb), pa = A.w - a0, pb = B.w - b0, rr = length(float2(pa, pb));\n"
			"	float L = max(3.0, 2.5 * R), rq = sqrt(rr * rr + R * R * (1 - smoothstep(R, L, rr))), k = rr > 1e-5 ? rq / rr : 1;\n"
			// the canal tube (bit 31): opened round from the shaft's middle, no lean, no wrap (its roof and floor go over the shaft, not across
			// it); near the middle, where a hair's offset would pick the direction, the way its wall faces does (rest normal, Cage)
			"\tif (on_ >= count * 5 && (asuint(H.w) & 0x80000000)) { float4 T = openC[count * 3 + v * 2]; float3 nw = float3(dot(r0.xyz, T.xyz), dot(r1.xyz, T.xyz), dot(r2.xyz, T.xyz)); nw /= max(length(nw), 1e-6);\n"
			"\t\tfloat na = dot(nw, sa), nb = dot(nw, sb), nl = max(length(float2(na, nb)), 1e-6), flat = 1 - smoothstep(0.2, 0.6, nl), w = (1 - smoothstep(0, R, rr)) * (1 - flat);\n"
			"\t\tfloat2 dr = w * float2(na, nb) / nl + (1 - w) * float2(pa, pb) / max(rr, 1e-6); dr /= max(length(dr), 1e-6);\n"
			"\t\tfloat2 dd = (dr * rq - float2(pa, pb)) * max(1 - smoothstep(R, L, rr), w); gRW = saturate(gate * H.z); return (sa * dd.x + sb * dd.y) * gRW; }\n"
			// (its radius 1.12 x the contact's: his mesh is thicker than its typical radius at the base flare and glans, p90 1.6..2.0 vs 1.5)
			// plain skin: the vulva opens as a ring round the shaft (as the canal tube does), not split along the slit. Split, the lips that touch
			// at rest were torn apart along its whole length, every triangle across it a sliver (a tight preset: 314 edges grown over a unit a
			// frame, against 184 on a looser one). As a ring it stays one surface that spreads into a teardrop, its edges kept by the plain sweeps
			"	if (nc.w & 0x200000) { R *= 1.12; L = max(3.0, 2.5 * R); rq = sqrt(rr * rr + R * R * (1 - smoothstep(R, L, rr))); float qr = pb + (B.w >= 0 ? 0.6 : -0.6) * R * (1 - smoothstep(0, R, rr)), qm = max(length(float2(pa, qr)), 1e-5);\n"
			"		float2 dd = (float2(pa, qr) / qm * rq - float2(pa, pb)) * (1 - smoothstep(R, L, rr)); gRW = saturate(gate * H.z); return (sa * dd.x + sb * dd.y) * gRW; }\n"
			// near the shaft's axis the push leans to the vertex's own side of the slit (rest B.w) by 0.6 R: two neighbours either side of a
			// centre off the slit's line were flung to opposite sides of the shaft, folding its surface (tools/softbody-sim sided0.6: folds 140 -> 65)
			"	float qb = pb + (B.w >= 0 ? 0.6 : -0.6) * R * (1 - smoothstep(0, R, rr)), qn = max(length(float2(pa, qb)), 1e-5);\n"
			"	float da = pa / qn * rq - pa, db = qb / qn * rq - pb, x = abs(pa);\n"
			"	float D = pa >= 0 ? max(H.x - a0, R + 0.25) : max(H.y + a0, R + 0.25), xt = R * R / D, ht = R * sqrt(max(1 - R * R / (D * D), 0));\n"
			"	float sd = B.w >= 0 ? 1 : -1, Wf = saturate(1 - (x - xt) / max(min(D - xt, 1.0 + 0.3 * R), 1e-3)), W = x <= xt ? sqrt(max(R * R - pa * pa, 0)) : ht * Wf * Wf;\n"
			// the outer slit pushed aside, no hinge line and no ring: across the slit u -> sqrt(u^2 + W^2 g), g fading from 1 on the slit's line
			// to 0 at W + 2 out. Past the shaft the slit closes within 1 + 0.3 R (squared), not over the whole reach: that long taper left a
			// see-through wedge at each end (in game, at the clitoris and the perineum). Monotone in u, so neighbours keep their order and nothing creases; the move bulges outward (against the shaft's
			// way in) by 0.35 of itself, the lips rolling out a little (tools/softbody-sim hinge.py smooth: the rim's jagged band gone)
			"	float u = abs(B.w), du = sqrt(u * u + W * W * (1 - smoothstep(0, W + 2.0, u))) - u; float3 nr = cross(sa, sb); nr /= max(length(nr), 1e-6);\n"
			"	uint kt = tightAt(); if (kt < nc.x && dot(nr, cb[kt].xyz - ca[kt].xyz) > 0) nr = -nr;\n"
			// plain skin (no cut): the edges nearest the slit's line also go in by their move, so the triangles across the slit lie behind the
			// shaft's face, not as slivers over it (tools/softbody-sim spec.py tuck)
			"	float tk = (nc.w & 0x200000) ? 1 - smoothstep(0, 0.6 * W + 0.3, u) : 0;\n"
			"	gRW = saturate(gate * H.z); return (sb * (sd * du) + nr * ((0.35 - tk) * du)) * gRW;\n"
			"}\n"
			"float3 expandTo(float3 x, float3 rest, float e) { float3 g = expandL(rest, e); float lg = length(g); if (lg < 1e-4) return 0; float3 nn = g / lg; float need = dot(rest + g - x, nn); return need > 0 ? nn * need : 0; }\n"  // as far out as its rest point's ring would go
			// the tent: past a way in's deep end a shaft runs through flesh with no canal, which it pushes aside as an incompressible tube does (a point
			// at rest distance l from its middle goes to sqrt(l^2 + R^2)), fading out 6-12 units off it. Close in the canal map's own push has it (the
			// tent comes in from R + 1.5 to R + 3.5); further out it lifts the belly or the buttocks over a long or thick shaft. Only past the end of the
			// way in the shaft is in, so a shaft along the thighs or the vulva pushes nothing this far
			"float3 tentOf(float3 w) { float3 g = 0; [loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke) { ke = chainEnd(k0); uint k = nearSeg(w, k0, ke); float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6), La = sqrt(L2); float tr = dot(w - ca[k].xyz, ab) / L2, t = saturate(tr); float ahead = (k == ke - 1 && tr > 1) ? (tr - 1) * La : 0; float3 q = ca[k].xyz + ab * (ahead > 0 ? tr : t); float3 dv = w - q; float l = length(dv); float r = lerp(abs(ca[k].w), abs(cb[k].w), t); float R = sqrt(max(r * r - ahead * ahead, 0)); if (l < 1e-4 || R < 0.3 || l > R + 12) continue;\n"
			"	float2 si = shaftIn(k0, ke); if (si.y <= 0) continue; uint4 G = cageGrid[(uint)si.x]; if (G.y < 2) continue; float3 e0 = lumenP(G.x), e1 = lumenP(G.x + G.y - 1); bool fwd = distance(e0, ca[k0].xyz) < distance(e1, ca[k0].xyz); float3 eD = fwd ? e1 : e0, eP = fwd ? lumenP(G.x + G.y - 2) : lumenP(G.x + 1); float3 dD = eD - eP; float lD = length(dD); if (lD < 1e-4) continue;\n"
			"	float gate = smoothstep(0.5, 2.5, dot(q - eD, dD / lD)) * si.y * smoothstep(R + 1.5, R + 3.5, l) * (1 - smoothstep(R + 6, R + 12, l)); g += dv / l * (min(sqrt(l * l + R * R) - l, 2.5) * gate); } return g; }\n"
			"float3 tentTo(float3 x, float3 rest) { if (nc.w & 2048) return 0; float3 g = tentOf(rest); float lg = length(g); if (lg < 1e-4) return 0; float3 nn = g / lg; float need = dot(rest + g - x, nn); return need > 0 ? nn * need : 0; }\n"
			"float3 handsC(float3 x, float depth, float3 anchor) { if (depth > 0.85) return 0; float3 d = 0; [loop] for (uint c = 0; c < min(nc.x, tightAt()); ++c) d += outOf(x + d, ca[c], cb[c], 1.0, false); d += expandTo(x + d, anchor, 1.0); return d + tentTo(x + d, anchor); }\n"
			// a contact keeps flesh on the body side of the hand: a push away from the part's base means the point has been passed (a finger is thinner than a cell), and pushing it on would flip it over the top of the hand; it goes back through instead
			"float3 sided(float3 x, float depth, float3 anchor, uint i) { if (depth > 0.85 || (nc.w & 8)) return 0; uint bp = cageParts[cagePtPart[i]].w; if (canal(bp)) return handsC(x, depth, anchor); float3 n = anchor - cageState[bp * 4 + 2].xyz; float ln = length(n); if (ln < 1e-3) return hands(x, depth); n /= ln; if (!(nc.w & 64)) { gN = n; float3 pd = pushE(x, 1.0); gN = 0; return pd + tentTo(x + pd, anchor); } float3 d = 0; [loop] for (uint c = 0; c < nc.x; ++c) { float3 p = outOf(x + d, ca[c], cb[c], 1.0, c >= tightAt()); float out_ = dot(p, n); d += out_ > 0 && c >= thinAt() ? p - 2 * out_ * n : p; } return d; }\n"
			"float3 swayOf(uint i, float depth, float3 x) { uint s = cagePtPart[i]; if (s >= 16) return 0; float w = saturate(1 - depth / 0.85); w = w * w * (3 - 2 * w); float4 a = swayR[s * 3], b = swayR[s * 3 + 1], c = swayR[s * 3 + 2]; float3 r = x - float3(a.w, b.w, c.w); return (sway[s].xyz + float3(dot(a.xyz, r), dot(b.xyz, r), dot(c.xyz, r)) - r) * w; }\n"
			"StructuredBuffer<uint> cageNbr : register(t6);\n"  // 20 per point, ~0 padded
			"[numthreads(64, 1, 1)]\n"
			"void cage(uint3 id : SV_DispatchThreadID)\n"
			"{\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	PSkin ps = cageSkin[id.x]; float4 r0, r1, r2; float arm;\n"
			"	skin(ps.i * 4, ps.w, r0, r1, r2, arm);\n"
			"	float4 q = float4(cagePts[id.x].xyz, 1);\n"
			"	float depth = cagePts[id.x].w;\n"
			"	float3 anchor = float3(dot(r0, q), dot(r1, q), dot(r2, q));\n"
			"	anchor += swayOf(id.x, depth, anchor);\n"
			// state: the offset from the anchor (w = set), the absolute velocity, last frame's anchor. The spring runs in
			// the anchor's frame: a body moving at a steady speed leaves no offset at all (stepping it in world space left
			// the points a fraction of a frame's travel ahead, 7-10 units at a run); only a change of the anchor's
			// velocity (start, stop, turn, bounce) kicks the relative velocity, which is the jiggle
			"	float4 O = cageState[id.x * 4]; float3 V = cageState[id.x * 4 + 1].xyz;\n"
			"	float rdt = asfloat(nc.y); float3 va = O.w != 0 && rdt > 0 ? (anchor - cageState[id.x * 4 + 2].xyz) / rdt : 0;\n"
			"	if (dot(va, va) > 4e6) va = 0;\n"  // a teleport
			// only part of a change of speed reaches the soft parts (full inertia swung them 8 units at the start of a run)
			"	const float kin = 0.35; float3 o = O.xyz, u = V - kin * va;\n"
			"	if (O.w == 0 || length(o) > 30 || depth > 0.85) { o = 0; u = 0; }\n"  // first frame, a jump, or riding the bone
			"	else {\n"
			// a damped spring to the anchor: loose in fat near the skin, firmer toward bone
			"		float w = lerp(10.0, 22.0, saturate(depth / 0.85)), z = 0.5, h = misc.w / 4;\n"
			"		[unroll] for (uint k = 0; k < 4; ++k) { u += (-w * w * o - 2 * z * w * u) * h; o += u * h; }\n"
			// a soft part never strays more than 4 units; its outward speed is dropped at the limit
			"		float lo = length(o); if (lo > 4) { float3 n = o / lo; u -= n * max(dot(u, n), 0); }\n"
			"		float3 ph = sided(anchor + o, depth, anchor, id.x); float lp = length(ph);\n"
			"		if (lp > 1e-4) { float3 nn = ph / lp; u -= nn * min(dot(u, nn), 0); u *= 0.85; }\n"
			"		o += ph;\n"
			"	}\n"
			"	cageState[id.x * 4] = float4(o, 1); cageState[id.x * 4 + 1] = float4(kin * va + u, 0); cageState[id.x * 4 + 2] = float4(anchor, 0);\n"
			"	cageWorld[id.x] = float4(o, depth);\n"
			"}\n"
			// step 3: coupling. Each point's offset is pulled toward its neighbours' (Jacobi), i.e. every lattice edge
			// keeps its skinned shape; the part moves as one piece instead of each point ringing on its own. Ping-pongs
			// between cageWorld and the state scratch slot; pinned points are left out of the averages (they dragged a moving body ahead of itself)
			"float3 relax(float3 o, float depth, float3 sum, float n) { return depth > 0.85 ? 0 : n == 0 ? o : lerp(o, sum / n, 0.6); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void coupleA(uint3 id : SV_DispatchThreadID)\n"
			"{\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	float3 sum = 0; float n = 0;\n"
			"	[loop] for (uint k = 0; k < 20; ++k) { uint j = cageNbr[id.x * 20 + k]; if (j == 0xFFFFFFFF) break; float4 q = cageWorld[j]; if (q.w > 0.85) continue; sum += q.xyz; n += 1; }\n"
			"	float4 me = cageWorld[id.x];\n"
			"	cageState[id.x * 4 + 3] = float4(relax(me.xyz, me.w, sum, n), me.w);\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void coupleB(uint3 id : SV_DispatchThreadID)\n"
			"{\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	float3 sum = 0; float n = 0;\n"
			"	[loop] for (uint k = 0; k < 20; ++k) { uint j = cageNbr[id.x * 20 + k]; if (j == 0xFFFFFFFF) break; float4 q = cageState[j * 4 + 3]; if (q.w > 0.85) continue; sum += q.xyz; n += 1; }\n"
			"	float4 me = cageState[id.x * 4 + 3];\n"
			"	cageWorld[id.x] = float4(relax(me.xyz, me.w, sum, n), me.w);\n"
			"}\n"
			// the solved offset back into the state; the correction becomes velocity (position-based dynamics)
			// the material (XPBD Neo-Hookean, Macklin & Mueller 2021, as position constraints): per tetrahedron a stretch
			// constraint (sqrt(tr FtF) back to sqrt 3: shape) and a volume one (det F back to 1), F the deformation from the
			// tetrahedron its anchors span this frame (the skinned rest) to where its points are. Each point gathers its share
			// from every tetrahedron it is in (Jacobi, averaged); the deep (pinned) points neither move nor count
			"StructuredBuffer<uint4> cageTet : register(t8);\n"
			"StructuredBuffer<uint> cagePtTet : register(t9);\n"
			"float4 offOf(uint j, uint src) { return src == 0 ? cageWorld[j] : cageState[j * 4 + 3]; }\n"
			"float3 corr(float C, float3x3 PT, float3x3 Tm, float w[4], uint mine, float stiff) {\n"
			"	float3x3 G = mul(Tm, PT); float3 g[4]; g[1] = G[0]; g[2] = G[1]; g[3] = G[2]; g[0] = -(g[1] + g[2] + g[3]);\n"
			"	float sw = 0; [unroll] for (uint c = 0; c < 4; ++c) sw += w[c] * dot(g[c], g[c]);\n"
			"	return sw < 1e-10 ? 0 : -stiff * C / sw * g[mine];\n"
			"}\n"
			"float3 volume(uint i, uint src) {\n"
			"	float4 me = offOf(i, src); if (me.w > 0.85) return me.xyz;\n"
			"	uint b = cagePtTet[i], e = cagePtTet[i + 1]; float3 acc = 0; float n = 0;\n"
			"	[loop] for (uint k = b; k < e; ++k) {\n"
			"		uint4 t = cageTet[cagePtTet[k]]; float3 a[4], q[4]; float w[4]; uint mine = 0;\n"
			"		[unroll] for (uint c = 0; c < 4; ++c) { float4 o = offOf(t[c], src); a[c] = cageState[t[c] * 4 + 2].xyz; q[c] = a[c] + o.xyz; w[c] = o.w > 0.85 ? 0 : 1; if (t[c] == i) mine = c; }\n"
			"		float3 e1 = a[1] - a[0], e2 = a[2] - a[0], e3 = a[3] - a[0]; float det = dot(e1, cross(e2, e3));\n"
			"		if (abs(det) < 1e-6) continue;\n"
			"		float3x3 Tm = float3x3(cross(e2, e3), cross(e3, e1), cross(e1, e2)) / det;\n"
			"		float3x3 Ft = mul(transpose(Tm), float3x3(q[1] - q[0], q[2] - q[0], q[3] - q[0]));\n"
			"		float tr = dot(Ft[0], Ft[0]) + dot(Ft[1], Ft[1]) + dot(Ft[2], Ft[2]), sq = sqrt(max(tr, 1e-8));\n"
			"		acc += corr(sq - 1.7320508, Ft / sq, Tm, w, mine, 0.5);\n"
			"		float J = dot(Ft[0], cross(Ft[1], Ft[2]));\n"
			"		float3x3 dJ = float3x3(cross(Ft[1], Ft[2]), cross(Ft[2], Ft[0]), cross(Ft[0], Ft[1]));\n"
			"		acc += corr(J - 1, dJ, Tm, w, mine, 1.0);\n"
			"		n += 1;\n"
			"	}\n"
			"	return n > 0 ? me.xyz + 1.5 * acc / n : me.xyz;\n"
			"}\n"
// the long reach: a sweep only carries a press one cell, so each point also leans toward points 4 and 2 cells away
			"float3 wide(uint i, uint src, uint from, float3 r) {\n"
			"	if (offOf(i, src).w > 0.85) return r;\n"
			"	float3 sum = 0; float n = 0;\n"
			"	[loop] for (uint k = from; k < from + 10; ++k) { uint j = cageNbr[i * 20 + k]; if (j == 0xFFFFFFFF) continue; float4 q = offOf(j, src); sum += q.w > 0.85 ? 0 : q.xyz; n += 1; }\n"
			"	return n > 0 ? lerp(r, sum / n, 0.08) : r;\n"
			"}\n"
			// the part-wide pressure: local rules cannot move flesh across a whole breast. What volume the part has lost is measured after the
			// contacts have had their say and given back as a swelling of the flesh the hands aren't on, most of it near the press. It is added
			// to what's drawn only (as the swing is): the solver never sees it, so the springs can't fight it and it can't feed itself.
			// How much a unit of swelling gives back is measured too (each tetrahedron's growth along it), so wall, hands and shape all count
			"uint belly() { uint n, st; cageParts.GetDimensions(n, st); [loop] for (uint k = 0; k < n; ++k) if (canal(cageParts[k].w)) return cageParts[k].w & 0xFFFF; return 0xFFFF; }\n"
			"float gapOf(float3 x) { float g = 1e9; [loop] for (uint c = 0; c < nc.x; ++c) { float3 ab = cb[c].xyz - ca[c].xyz; float t = saturate(dot(x - ca[c].xyz, ab) / max(dot(ab, ab), 1e-6)); g = min(g, length(x - ca[c].xyz - ab * t) - lerp(abs(ca[c].w), abs(cb[c].w), t)); } return g; }\n"
			"[numthreads(64, 1, 1)]\n"
			"void pU(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	float4 o = cageWorld[id.x]; if (o.w > 0.85) { cageState[id.x * 4 + 3] = float4(0, 0, 0, o.w); return; }\n"
			"	uint part = cagePtPart[id.x]; uint4 pt = cageParts[part];\n"
			"	float3 c = cageState[pt.x * 4 + 2].xyz + float3(cageSums[part * 8 + 1], cageSums[part * 8 + 2], cageSums[part * 8 + 3]) / (16.0 * max(pt.y, 1));\n"
			"	float3 x = cageState[id.x * 4 + 2].xyz + o.xyz; float g = gapOf(x), cl = saturate((g - 0.5) / 2.5); cl = cl * cl * (3 - 2 * cl);\n"
			"	float near_ = 1; if (tightAt() < nc.x && part == belly()) { float gs = 1e9; [loop] for (uint k = tightAt(); k < nc.x; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float t = saturate(dot(x - ca[k].xyz, ab) / max(dot(ab, ab), 1e-6)); gs = min(gs, length(x - ca[k].xyz - ab * t) - lerp(abs(ca[k].w), abs(cb[k].w), t)); } near_ = exp(-max(gs, 0) / 3); }\n"
			"	cageState[id.x * 4 + 3] = float4((x - c) * (1 - o.w) * cl * (0.3 + 0.7 * exp(-max(g, 0) / 6)) * near_, o.w);\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void pTet(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= nc.z) return;\n"
			"	uint4 t = cageTet[id.x]; float3 a[4], q[4], u[4];\n"
			"	[unroll] for (uint c = 0; c < 4; ++c) { a[c] = cageState[t[c] * 4 + 2].xyz; q[c] = a[c] + cageWorld[t[c]].xyz; u[c] = cageState[t[c] * 4 + 3].xyz; }\n"
			"	float v0 = dot(cross(a[1] - a[0], a[2] - a[0]), a[3] - a[0]), s = v0 < 0 ? -1 : 1;\n"  // signed: a cell crushed inside out has lost all of itself
			"	float3 e1 = q[1] - q[0], e2 = q[2] - q[0], e3 = q[3] - q[0]; float v = s * dot(e1, cross(e2, e3));\n"
			"	float grow = s * (dot(u[1] - u[0], cross(e2, e3)) + dot(u[2] - u[0], cross(e3, e1)) + dot(u[3] - u[0], cross(e1, e2)));\n"
			"	uint part = cagePtPart[t[0]];\n"
			"	InterlockedAdd(cageSums[part * 8], int((abs(v0) - max(v, 0)) / 6 * 4096)); InterlockedAdd(cageGas[part * 4 + 2], int(grow / 6 * 4096));\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void pGas(uint3 id : SV_DispatchThreadID) {\n"
			"	uint n, st; cageParts.GetDimensions(n, st); if (id.x >= n) return;\n"
			"	float lost = (cageSums[id.x * 8] + cageGas[id.x * 4]) / 4096.0, grow = cageGas[id.x * 4 + 2] / 4096.0, was = asfloat(cageGas[id.x * 4 + 1]);\n"
			"	[loop] for (uint k = 0; k < n; ++k) { uint w = cageParts[k].w; if (k != id.x && canal(w) && (w & 0xFFFF) == id.x) lost += max(cageSums[k * 8] / 4096.0, 0); }\n"  // the canal's flesh (its tetrahedra: the skin's dent is zeroed by its own thread)
			"	float want = (nc.w & 512) || canal(cageParts[id.x].w) ? 0 : clamp(lost / max(grow, 1), -0.1, 0.8);\n"  // a canal's tissue doesn't swell: the vulva would grow round the shaft
			"	cageGas[id.x * 4 + 1] = asint(was + (want - was) * (1 - exp(-misc.w / 0.04)));\n"
			"	cageGas[id.x * 4] = 0; cageGas[id.x * 4 + 2] = 0;\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void pPt(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	uint part = cagePtPart[id.x]; float3 r = cageState[id.x * 4 + 2].xyz - cageState[cageParts[part].x * 4 + 2].xyz;\n"
			"	InterlockedAdd(cageSums[part * 8 + 1], int(r.x * 16)); InterlockedAdd(cageSums[part * 8 + 2], int(r.y * 16)); InterlockedAdd(cageSums[part * 8 + 3], int(r.z * 16));\n"
			// what the hands are pushing on this part, on average: the whole part gives way to it (the material alone only spreads a press a few cells)
			"	float4 me = cageWorld[id.x]; float3 ph = sided(cageState[id.x * 4 + 2].xyz + me.xyz, me.w, cageState[id.x * 4 + 2].xyz, id.x); if (dot(ph, ph) > 1e-8) { InterlockedAdd(cageSums[part * 8 + 4], int(ph.x * 64)); InterlockedAdd(cageSums[part * 8 + 5], int(ph.y * 64)); InterlockedAdd(cageSums[part * 8 + 6], int(ph.z * 64)); InterlockedAdd(cageSums[part * 8 + 7], 1); }\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void pApply(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	float4 o = cageWorld[id.x]; if (o.w > 0.85) return;\n"
			"	uint part = cagePtPart[id.x]; uint4 pt = cageParts[part];\n"
			"	int hits = cageSums[part * 8 + 7]; if (hits > 0 && !(nc.w & 2) && (canal(pt.w) || !(nc.w & 128))) { float3 mp = 0.6 * float3(cageSums[part * 8 + 4], cageSums[part * 8 + 5], cageSums[part * 8 + 6]) / (64.0 * hits); float lm = length(mp); if (lm > 0.5) mp *= 0.5 / lm; o.xyz += (1 - o.w) * mp; }\n"
			"	cageWorld[id.x] = o;\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void volA(uint3 id : SV_DispatchThreadID) { if (id.x >= asuint(misc.z)) return; cageState[id.x * 4 + 3] = float4(wide(id.x, 0, 0, volume(id.x, 0)), cageWorld[id.x].w); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void volB(uint3 id : SV_DispatchThreadID) { if (id.x >= asuint(misc.z)) return; cageWorld[id.x] = float4(wide(id.x, 1, 10, volume(id.x, 1)), cageState[id.x * 4 + 3].w); }\n"
			// the same sweep in two passes: each tetrahedron's corrections worked out once, for all four of its corners (volume() above works
			// each one out again for every corner it has, four times over), then each point gathers its own. The same numbers, a quarter the work
			"void tetOf(uint id, uint src) {\n"
			"	if (id >= nc.z) return;\n"
			"	uint4 t = cageTet[id]; float3 a[4], q[4]; float w[4];\n"
			"	[unroll] for (uint c = 0; c < 4; ++c) { float4 o = offOf(t[c], src); a[c] = cageState[t[c] * 4 + 2].xyz; q[c] = a[c] + o.xyz; w[c] = o.w > 0.85 ? 0 : 1; }\n"
			"	if (w[0] + w[1] + w[2] + w[3] == 0) return;\n"  // all four corners pinned: no point that gathers from it moves (a moving point is in every one it gathers), so nothing reads it
			"	float3 e1 = a[1] - a[0], e2 = a[2] - a[0], e3 = a[3] - a[0]; float det = dot(e1, cross(e2, e3));\n"
			"	if (abs(det) < 1e-6) { [unroll] for (uint c = 0; c < 4; ++c) tetCorr[id * 4 + c] = 0; return; }\n"
			"	float3x3 Tm = float3x3(cross(e2, e3), cross(e3, e1), cross(e1, e2)) / det;\n"
			"	float3x3 Ft = mul(transpose(Tm), float3x3(q[1] - q[0], q[2] - q[0], q[3] - q[0]));\n"
			"	float tr = dot(Ft[0], Ft[0]) + dot(Ft[1], Ft[1]) + dot(Ft[2], Ft[2]), sq = sqrt(max(tr, 1e-8));\n"
			"	float J = dot(Ft[0], cross(Ft[1], Ft[2]));\n"
			"	float3x3 dJ = float3x3(cross(Ft[1], Ft[2]), cross(Ft[2], Ft[0]), cross(Ft[0], Ft[1]));\n"
			"	[unroll] for (uint c = 0; c < 4; ++c) tetCorr[id * 4 + c] = float4(corr(sq - 1.7320508, Ft / sq, Tm, w, c, 0.5) + corr(J - 1, dJ, Tm, w, c, 1.0), 1);\n"
			"}\n"
			"float3 gathered(uint i, uint src) {\n"
			"	float4 me = offOf(i, src); if (me.w > 0.85) return me.xyz;\n"
			"	uint b = cagePtTet[i], e = cagePtTet[i + 1]; float3 acc = 0; float n = 0;\n"
			"	[loop] for (uint k = b; k < e; ++k) { uint tt = cagePtTet[k]; uint4 t = cageTet[tt]; uint c = t.y == i ? 1 : t.z == i ? 2 : t.w == i ? 3 : 0; float4 v = tetCorr[tt * 4 + c]; acc += v.xyz; n += v.w; }\n"
			"	return n > 0 ? me.xyz + 1.5 * acc / n : me.xyz;\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void tetA(uint3 id : SV_DispatchThreadID) { tetOf(id.x, 0); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void tetB(uint3 id : SV_DispatchThreadID) { tetOf(id.x, 1); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void gatA(uint3 id : SV_DispatchThreadID) { if (id.x >= asuint(misc.z)) return; cageState[id.x * 4 + 3] = float4(wide(id.x, 0, 0, gathered(id.x, 0)), cageWorld[id.x].w); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void gatB(uint3 id : SV_DispatchThreadID) { if (id.x >= asuint(misc.z)) return; cageWorld[id.x] = float4(wide(id.x, 1, 10, gathered(id.x, 1)), cageState[id.x * 4 + 3].w); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void settle(uint3 id : SV_DispatchThreadID)\n"
			"{\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	float4 O = cageState[id.x * 4], V = cageState[id.x * 4 + 1];\n"
			"	float4 o = cageWorld[id.x];\n"
			"	float3 anchor = cageState[id.x * 4 + 2].xyz;\n"
			"	o.xyz += sided(anchor + o.xyz, o.w, anchor, id.x);\n"  // the coupling may have pulled a point back into a hand
			"	cageWorld[id.x] = o;\n"
			"	if (misc.w > 0) { float3 dv = 0.6 * (o.xyz - O.xyz) / misc.w; float l = length(dv); V.xyz += l > 40 ? dv * (40 / l) : dv; }\n"
			"	cageState[id.x * 4] = float4(o.xyz, O.w); cageState[id.x * 4 + 1] = V;\n"
			"}\n"
			// the soft parts by their modes: the shape is the modes summed plus the static correction, in the part's frame, on
			// the anchor as skinned (no sway: the modes are the swing), then kept out of the hands as the springs' points are
			"StructuredBuffer<float4> cageModal : register(t14);\n"
			"StructuredBuffer<float4> modalQ : register(t15);\n"
			"[numthreads(64, 1, 1)]\n"
			"void modal(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= asuint(misc.z)) return;\n"
			"	uint s = cagePtPart[id.x]; if (s >= 16) return;\n"
			"	float4 R0 = modalQ[s * 10], R1 = modalQ[s * 10 + 1], R2 = modalQ[s * 10 + 2];\n"
			"	if (dot(R0.xyz, R0.xyz) < 1e-12) return;\n"  // not a part with modes: the springs' points stay
			"	PSkin ps = cageSkin[id.x]; float4 r0, r1, r2; float arm; skin(ps.i * 4, ps.w, r0, r1, r2, arm);\n"
			"	float4 q4 = float4(cagePts[id.x].xyz, 1); float depth = cagePts[id.x].w;\n"
			"	float3 anchor = float3(dot(r0, q4), dot(r1, q4), dot(r2, q4));\n"
			"	uint b = id.x * 24; float3 u = 0;\n"
			"	[unroll] for (uint j = 0; j < 4; ++j) { float4 a = modalQ[s * 10 + 3 + j]; u += cageModal[b + j * 4].xyz * a.x + cageModal[b + j * 4 + 1].xyz * a.y + cageModal[b + j * 4 + 2].xyz * a.z + cageModal[b + j * 4 + 3].xyz * a.w; }\n"
			"	u += cageModal[b + 16].xyz * R0.w + cageModal[b + 17].xyz * R1.w + cageModal[b + 18].xyz * R2.w;\n"
			// a hyperelastic part's shape with the pose's gravity: its shapes along the skin's axes, blended (zero for the others)
			"	float4 g4 = modalQ[s * 10 + 7]; float g5 = modalQ[s * 10 + 8].x;\n"
			"	u += cageModal[b + 19].xyz * g4.x + cageModal[b + 20].xyz * g4.y + cageModal[b + 21].xyz * g4.z + cageModal[b + 22].xyz * g4.w + cageModal[b + 23].xyz * g5;\n"
			"	float3 o = float3(dot(R0.xyz, u), dot(R1.xyz, u), dot(R2.xyz, u));\n"
			"	o += sided(anchor + o, depth, anchor, id.x);\n"
			"	cageState[id.x * 4] = float4(o, 1); cageState[id.x * 4 + 1] = 0; cageState[id.x * 4 + 2] = float4(anchor, 0);\n"
			"	cageWorld[id.x] = float4(o, depth);\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void swayOut(uint3 id : SV_DispatchThreadID) { if (id.x >= asuint(misc.z)) return; float4 o = cageWorld[id.x]; if (o.w > 0.85) return; o.xyz += cageState[id.x * 4 + 3].xyz * asfloat(cageGas[cagePtPart[id.x] * 4 + 1]); PSkin ps = cageSkin[id.x]; float4 r0, r1, r2; float arm; skin(ps.i * 4, ps.w, r0, r1, r2, arm); float4 q = float4(cagePts[id.x].xyz, 1); o.xyz += swayOf(id.x, o.w, float3(dot(r0, q), dot(r1, q), dot(r2, q))); cageWorld[id.x] = o; }\n"
			"[numthreads(64, 1, 1)]\n"
			"void main(uint3 id : SV_DispatchThreadID)\n"
			"{\n"
			"	if (id.x >= count) return;\n"
			"	uint o = id.x * stride;\n"
			"	for (uint b = 0; b < stride; b += 4) dst.Store(o + b, src.Load(o + b));\n"
			"	float3 p = asfloat(src.Load3(o));\n"
			"	if ((mode & 255) == 1) {\n"
			"		float l = length(p.xy);\n"
			"		if (l > 1e-3) dst.Store3(o, asuint(p + float3(p.xy / l, 0)));\n"
			"		return;\n"
			"	}\n"
			"	if ((mode & 255) == 3) {\n"
			"		Embed e = embed[id.x];\n"
			"		if (e.blend <= 0) return;\n"
			"		float3 off = wobAt(e.idx, e.b) * e.blend;\n"
			"		if (e.blend2 > 0) off += wobAt(e.idx2, e.b2) * e.blend2;\n"
			"		dst.Store3(o, asuint(p + off));\n"
			"		return;\n"
			"	}\n"
			"	if ((mode & 255) != 2 && (mode & 255) != 4) return;\n"
			"	Embed e = embed[id.x]; float cov = e.blend + e.blend2;\n"
			
			"	uint2 wh = src.Load2(o + skinAt);\n"
			"	float4 w = float4(f16tof32(wh.x), f16tof32(wh.x >> 16), f16tof32(wh.y), f16tof32(wh.y >> 16));\n"
			"	uint ix = src.Load(o + skinAt + 8);\n"
			"	uint4 i = (uint4(ix & 255, (ix >> 8) & 255, (ix >> 16) & 255, ix >> 24) + vbase[id.x]) * 4;\n"
			"	float4 r0, r1, r2; float arm;\n"
			"	skin(i, w, r0, r1, r2, arm);\n"
			"	if ((mode & 255) == 4 && (nc.w & 0x400000)) { skinD[count * 4 + id.x] = r0; skinD[count * 5 + id.x] = r1; skinD[count * 6 + id.x] = r2; }\n"
			"	{ uint mn_, ms_; skinMOut.GetDimensions(mn_, ms_); if (mn_ >= count * 3) { skinMOut[id.x * 3] = r0; skinMOut[id.x * 3 + 1] = r1; skinMOut[id.x * 3 + 2] = r2; } }\n"
			"	if ((mode & 255) == 2 && arm > 0.05) return;\n"  // the arm the hand is on (the forearm into the wrist): pushing it opened the seam to the hand mesh

			"	float3 world = float3(dot(r0, float4(p, 1)), dot(r1, float4(p, 1)), dot(r2, float4(p, 1)));\n"
			"	float3 d;\n"
			"	if ((mode & 255) == 4) {\n"  // where the skinned cage puts it, against where its own skinning does
			"		float3 lost = 0;\n"  // what the smoothing took off: the pressure gives it back next frame
			"		if (nc.w & 0x100000) { float4 a = skinD[id.x * 3 + 1]; float3 r = skinD[id.x * 3].xyz - a.xyz; d = float3(dot(r0.xyz, a.xyz), dot(r1.xyz, a.xyz), dot(r2.xyz, a.xyz)); lost = float3(dot(r0.xyz, r), dot(r1.xyz, r), dot(r2.xyz, r)); }\n"
			"		else d = cageOff(e);\n"
			"		if (nc.w & 16) d = 0;\n"
			"		else if (e.blend > 0 && canal(cageParts[cagePtPart[e.idx[0]]].w) && tightAt() < nc.x) { if (!(nc.w & 0x100000)) { float3 side = float3(r0.x, r1.x, r2.x); float ls = length(side); float ax = abs(p.x); float f = clamp(p.x / 0.8, -1, 1) * (1 - smoothstep(2.0, 3.5, ax)); if (ls > 1e-4 && abs(f) > 1e-3) { float3 x = world + d; float gs = 1e9; [loop] for (uint k = tightAt(); k < nc.x; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float t = saturate(dot(x - ca[k].xyz, ab) / max(dot(ab, ab), 1e-6)); gs = min(gs, length(x - ca[k].xyz - ab * t) - lerp(abs(ca[k].w), abs(cb[k].w), t)); } float near_ = 1 - smoothstep(0.5, 3.5, gs); d += side / ls * (0.45 * f * near_ * e.blend); } } }\n"  // (smoothed: the parting went in before the smoothing)
			"		else if (arm <= 0.05 && !(nc.w & 4)) { if (e.blend > 0 && !(nc.w & 64)) { uint bp = cageParts[cagePtPart[e.idx[0]]].w; if (!canal(bp)) { float3 wn = world - cageState[bp * 4 + 2].xyz; float lwn = length(wn); if (lwn > 1e-3) gN = wn / lwn; } } float3 pd = pushS(world + d), px = push(world + d); float3 ad = lerp(pd + bulge(world + d, pd), px, 0.35 * saturate(cov)); if (e.blend > 0 && cageWorld[e.idx[0]].w > 1.5) ad *= 0.35; float la = length(ad), ld = length(d); if (la > 1e-4 && ld > 1e-4) ad *= lerp(1, saturate(4 * dot(ad, d) / (la * ld) + 1), saturate((ld - 0.3) / 0.5)); d += ad; if (nc.z > 0 && e.blend > 0) { float dent = dot(gN, gN) > 0.5 ? max(-dot(ad, gN), 0) + dot(lost, gN) : length(ad); if (abs(dent) > 1e-4) { uint part = cagePtPart[e.idx[0]]; InterlockedAdd(cageGas[part * 4], int(dent * e.blend / cov * asfloat(cageParts[part].z) * 4096)); if (e.blend2 > 0) { part = cagePtPart[e.idx2[0]]; InterlockedAdd(cageGas[part * 4], int(dent * e.blend2 / cov * asfloat(cageParts[part].z) * 4096)); } } } }\n"  // the skin itself kept out of the hand (finer than the cage)
			// a vertex no flesh holds (a genital shape's pocket deep in the canal's air): the canal's own map, a smooth field round its middle line,
			// so neighbours part together; only with no shaft in a way in, the plain push. Pushed one by one they tore into spikes
			"	} else { float3 mp = expandL(world, 1.0); if (dot(mp, mp) > 1e-8) d = mp + hugOf(world + mp); else d = push(world); }\n"
			"	if ((mode & 255) == 4 && (nc.w & 0x400000)) d = 0;\n"
			"	else if ((mode & 255) == 4 && !(dbgW & 64) && (nc.w & 0x800000)) { if (nc.w & 0x200000) skinD[count * 3 + id.x] = float4(0, 0, 0, 2); }  /* debug 64: the body's own opening off (the vagina still opens) */\n"
			"	else if ((mode & 255) == 4) { float3 ts = tubeStretch(id.x, world, r0, r1, r2); float3 od = openOf(id.x, world + ts, r0, r1, r2); bool tubeV = false; { uint on_, os_; openC.GetDimensions(on_, os_); tubeV = (nc.w & 0x200000) && on_ >= count * 3 && (asuint(openC[id.x * 3 + 2].w) & 0x80000000); } if (gRW > 0) d = lerp(d + ts, ts + od, tubeV ? 1.0 : pow(gRW, 0.35)); else d += ts; if (nc.w & 0x200000) skinD[count * 3 + id.x] = float4(gRW, 0, 0, 2); }\n"
			"	if ((mode & 255) == 4) { uint on_, os_; openC.GetDimensions(on_, os_); uint wv = on_ >= count * 3 ? asuint(openC[id.x * 3 + 2].w) : 0; if (wv & 0xFFFFF) { uint bo = ((wv & 0xFFFFF) - 1) * ((wv >> 20) & 0x7FF); dst.Store3(o, asuint(p + asfloat(weldDrawn.Load3(bo)) - asfloat(weldBase.Load3(bo)))); return; } }\n"
			"	if (dot(d, d) < 1e-8) return;\n"
			"	float3x3 m = float3x3(r0.xyz, r1.xyz, r2.xyz);\n"
			"	float det = determinant(m);\n"
			"	if (abs(det) < 1e-8) return;\n"
			"	float3x3 adj = float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));\n"  // inverse = transpose(adj) / det
			"	float3 back = mul(d, adj) / det;\n"
			"	dst.Store3(o, asuint(p + back));\n"
			"}\n"
			// after the push: each vertex's normal at rest and as drawn (its triangles' summed cross products), and the
			// shortest turn from one to the other as a quaternion, packed for Skinned::DeformRotation (SOMBody Physics's
			// Lighting.hlsl turns the model-space normal map by it: pressed-in skin shades as pressed in)
			"ByteAddressBuffer ring : register(t2);\n"
			"float3 at(ByteAddressBuffer b, uint v) { return asfloat(b.Load3(v * stride)); }\n"
			"float3 atD(uint v) { return asfloat(dst.Load3(v * stride)); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void turn(uint3 id : SV_DispatchThreadID)\n"
			"{\n"
			"	if (id.x >= count) return;\n"
			"	uint beg = ring.Load(id.x * 4), end = ring.Load(id.x * 4 + 4);\n"
			"	float3 p0 = at(src, id.x), p1 = atD(id.x), n0 = 0, n1 = 0;\n"
			// a vertex we didn't move keeps the game's normal bit for bit: re-packed everywhere a neighbour's hair of a move turned it, the whole
			// skin shaded glossier, and the open edges at the wrists and ankles parted from the hands' and feet's own normals as a seam
			"	if (distance(p0, p1) < 1e-3) return;\n"
			"	for (uint t = beg; t < end; ++t) {\n"
			"		uint2 bc = ring.Load2((count + 1) * 4 + t * 8);\n"
			"		n0 += cross(at(src, bc.x) - p0, at(src, bc.y) - p0);\n"
			"		n1 += cross(atD(bc.x) - p1, atD(bc.y) - p1);\n"
			"	}\n"
			"	float l0 = length(n0), l1 = length(n1);\n"
			"	if (l0 < 1e-8 || l1 < 1e-8) return;\n"
			"	n0 /= l0, n1 /= l1;\n"
			"	float c = dot(n0, n1);\n"
			"	if (c > 0.99999) return;\n"  // unturned: left as the game's
			"	float4 q = normalize(float4(cross(n0, n1), 1 + max(c, -0.999)));\n"
			// packed in base 231, in square-root steps up to 0.75 (fine where turns are small: most of the skin; 7-bit steps of about 2
			// degrees lit smooth curves as flat bands), with a fixed dither per vertex so what is left of the steps is fine noise, not contours
			"	float3 sv = sign(q.xyz) * sqrt(saturate(abs(q.xyz) / 0.75));\n"
			"	uint hs = id.x * 747796405u + 2891336453u; hs = ((hs >> ((hs >> 28) + 4)) ^ hs) * 277803737u; hs ^= hs >> 22;\n"
			"	float3 dz = float3(hs & 1023, (hs >> 10) & 1023, (hs >> 20) & 1023) / 1024.0 - 0.5;\n"
			"	uint3 k = (uint3)clamp(floor(sv * 115 + 115.5 + dz), 0, 230);\n"
			"	dst.Store(id.x * stride + 12, asuint(4194304.0 + (float)((k.x * 231 + k.y) * 231 + k.z)));\n"
			"}\n"
			// the cage's displacement is linear across each of its cells, so under a large one (the pressure's swelling) each cell's patch of skin
			// bends as one flat panel, creased along the cell's faces. It is smoothed over the skin before the hands' own push goes on (that stays
			// sharp): in the skin's space, Jacobi sweeps over each vertex's neighbours. Open edges (neck, wrists, ankles, the seams to the genital
			// shapes) hold still, so both sides of a seam still meet; a UV seam's two vertices share one ring and move as one
			"void vskin(uint v, out float4 r0, out float4 r1, out float4 r2, out float arm) {\n"
			"	uint o = v * stride; uint2 wh = src.Load2(o + skinAt); float4 w = float4(f16tof32(wh.x), f16tof32(wh.x >> 16), f16tof32(wh.y), f16tof32(wh.y >> 16));\n"
			"	uint ix = src.Load(o + skinAt + 8); skin((uint4(ix & 255, (ix >> 8) & 255, (ix >> 16) & 255, ix >> 24) + vbase[v]) * 4, w, r0, r1, r2, arm);\n"
			"}\n"
			// every corner one way round the vertex is met by one the other way: no open edge (corners compared by place, so a welded UV seam closes)
			"bool closedFan(uint v) {\n"
			"	uint beg = ring.Load(v * 4), end = ring.Load(v * 4 + 4); if (beg == end) return false;\n"
			"	for (uint t = beg; t < end; ++t) { float3 b = at(src, ring.Load((count + 1) * 4 + t * 8)); bool met = false;\n"
			"		for (uint u = beg; u < end && !met; ++u) { float3 c = at(src, ring.Load((count + 1) * 4 + u * 8 + 4)) - b; met = dot(c, c) < 2.25e-4; }\n"
			"		if (!met) return false; }\n"
			"	return true;\n"
			"}\n"
			"float3 ringN(uint v) { uint beg = ring.Load(v * 4), end = ring.Load(v * 4 + 4); float3 p = at(src, v), nn = 0; for (uint t = beg; t < end; ++t) { uint2 bc = ring.Load2((count + 1) * 4 + t * 8); nn += cross(at(src, bc.x) - p, at(src, bc.y) - p); } return nn; }\n"
			"float3 world0(uint v, float4 r0, float4 r1, float4 r2) { float4 q = float4(at(src, v), 1); return float3(dot(r0, q), dot(r1, q), dot(r2, q)); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void skinIn(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= count) return;\n"
			"	Embed e = embed[id.x]; float3 d = 0;\n"
			"	if (e.blend > 0 && !(nc.w & 16)) d = cageOff(e);\n"
			"	float4 r0, r1, r2; float arm; vskin(id.x, r0, r1, r2, arm);\n"
			"	float3x3 m = float3x3(r0.xyz, r1.xyz, r2.xyz); float det = determinant(m);\n"
			"	float3 l = abs(det) < 1e-8 ? 0 : mul(d, float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]))) / det;\n"
			// the contacts' push goes into the smoothing too, as a floor each sweep keeps the skin above: the skin round a contact slopes down
			// into it as a membrane would, instead of the skin conforming to the finger with a crease at its edge. Skin in no cage (thighs)
			// joins the smoothing within a few units of a contact. What the push leaves is caught after (the residual). The shafts too: the
			// vulva, mons and perineum bulge smoothly round one (the canal's own skin, which gets no push after, kept out of it here)
			"	float3 pl = 0; bool near_ = false;\n"
			"	if (arm <= 0.05 && !(nc.w & 4) && nc.x > 0) {\n"
			"		bool canalV = false; gN = 0;\n"
			"		if (e.blend > 0) { uint bp = cageParts[cagePtPart[e.idx[0]]].w; canalV = canal(bp); if (!canalV && !(nc.w & 64)) { float3 wn = world0(id.x, r0, r1, r2) - cageState[bp * 4 + 2].xyz; float lwn = length(wn); if (lwn > 1e-3) gN = wn / lwn; } }\n"
			"		float3 x = world0(id.x, r0, r1, r2) + d; float3 pw = canalV ? pushN(x, 0) : 0;\n"  // a canal's skin: the hands as straight out of themselves
			// a canal's skin: kept out of a shaft only where it faces the shaft (its normal toward the shaft's axis). The far face of a thin flap
			// (an inner lip) inside the shaft is carried by the smoothing with the near one instead: the flap moves aside whole, keeping its
			// thickness, not both faces pressed onto the shaft as one flat sheet
			"		if (canalV) { float3 nr = ringN(id.x); float3 nw = float3(dot(r0.xyz, nr), dot(r1.xyz, nr), dot(r2.xyz, nr));\n"
			"			{ float3 rest = world0(id.x, r0, r1, r2); float3 g = expandL(rest, 0); float lg = length(g); if (lg > 1e-4 && dot(nw, g) <= 0) { float3 nn = g / lg; float need = dot(rest + g - (x + pw), nn); if (need > 0) pw += nn * need; } }\n"
			// the lips drawn in onto a shaft in the canal, before the smoothing (the floor above keeps them off it)
			"			if (tightAt() < nc.x && e.blend > 0 && !(nc.w & 0x80000000)) { float3 hp = hugOf(x) * e.blend; if (abs(det) >= 1e-8) l += mul(hp, float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]))) / det; }\n"
			"		} else pw = pushE(x, 0);\n"
			"		float gap = 1e9; [loop] for (uint k = 0; k < nc.x; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float t = saturate(dot(x - ca[k].xyz, ab) / max(dot(ab, ab), 1e-6)); gap = min(gap, length(x - ca[k].xyz - ab * t) - lerp(abs(ca[k].w), abs(cb[k].w), t)); }\n"
			"		near_ = dot(pw, pw) > 0 || gap < 3.0;\n"
			"		if (abs(det) >= 1e-8) pl = mul(pw, float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]))) / det;\n"
			"	}\n"
			"	float4 v = float4(l, (e.blend > 0 || near_) && closedFan(id.x) ? 1 : 0);\n"
			"	skinD[id.x * 3] = v; skinD[id.x * 3 + 1] = float4(l + (v.w > 0 ? pl : 0), v.w); skinD[count * 3 + id.x] = float4(v.w > 0 ? pl : 0, 0);\n"
			"}\n"
			"float4 smoothed(uint v, uint from) {\n"
			"	float4 me = skinD[v * 3 + from]; if (me.w == 0) return me;\n"
			// neighbours weighted by mean-value weights (tan of half the corner's angle over the edge's length, both corners of each triangle): an even
			// average stamped the mesh's own layout into the skin (streaks along its long, thin triangles); these follow the surface, not the indexing
			"	uint beg = ring.Load(v * 4), end = ring.Load(v * 4 + 4); float3 s = 0, p = at(src, v); float e = 0, W = 0;\n"
			"	for (uint t = beg; t < end; ++t) { uint2 ab = ring.Load2((count + 1) * 4 + t * 8); float3 u = at(src, ab.x) - p, q = at(src, ab.y) - p; float lu = length(u), lq = length(q);\n"
			"		float th = min(length(cross(u, q)) / max(lu * lq + dot(u, q), 1e-8), 10); float wa = th / max(lu, 1e-4), wb = th / max(lq, 1e-4);\n"
			"		s += skinD[ab.x * 3 + from].xyz * wa + skinD[ab.y * 3 + from].xyz * wb; W += wa + wb; e += lu; }\n"
			// each step's reach held to about half a unit: coarse skin (the butt's) would otherwise be smoothed several times further than fine, and lose its swelling
			"	e /= end - beg; float lam = W > 1e-8 ? 0.5 * min(1, 0.25 / max(e * e, 1e-6)) : 0;\n"
			"	float3 f = lerp(me.xyz, s / max(W, 1e-8), lam);\n"
			"	float3 c = skinD[count * 3 + v].xyz; float lc = length(c);\n"  // the contact's floor: at least as far out of the hand as its push put it
			"	if (lc > 1e-4) { float3 u = c / lc; float need = dot(skinD[v * 3].xyz + c - f, u); if (need > 0) f += u * need; }\n"
			"	return float4(f, 1);\n"
			"}\n"
			"[numthreads(64, 1, 1)]\n"
			"void smA(uint3 id : SV_DispatchThreadID) { if (id.x < count) skinD[id.x * 3 + 2] = smoothed(id.x, 1); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void smB(uint3 id : SV_DispatchThreadID) { if (id.x < count) skinD[id.x * 3 + 1] = smoothed(id.x, 2); }\n"
			// the plain skin solver (Config::plainSkin, tools/softbody-sim spec.py): no cut, no hard push per vertex alone. What the place pass
			// put each vertex at is its target; each vertex follows it as a damped spring (solved exactly over the frame), then Jacobi sweeps
			// keep its edges' lengths and smooth its move over its neighbours. Edges across the slit carry neither, so the two sides part freely:
			// a vertex is never left nearer than its target along the target's own move (the contacts and the opening hold), nor more than 4
			// units from it. Welded and open-edge vertices (seams to other meshes) take their target as is. skinD as 4 x count: 0 the move, 1 its
			// speed, 2 the target (w: held), 3 the sweeps' other buffer
			// the canal tube (bit 31) is one surface opened round, not two sides: its roof and floor straddle the slit's line, and freed there
			// it fell apart into shards (capture: 87 of its 494 triangles, folds 3 -> 14..34 a frame). Plain, its place is the round opening alone
			"int sideOf(uint v) { if (nc.w & 0x200000) return 0; uint on_, os_; openC.GetDimensions(on_, os_); if (on_ < count * 3) return 0; float4 H = openC[v * 3 + 2]; if (H.z <= 0 || (asuint(H.w) & 0x80000000)) return 0; return openC[v * 3 + 1].w >= 0 ? 1 : -1; }\n"
						// (the seam: free within a unit of him, held from 2.5 out, pulled toward its weld in between: a hard switch at one unit left a step)
			// collide mode (the vagina, 3BA split): no formula, the shaft a collision in the sweeps, out to 1.12 x its radius + 0.05 (his mesh's
			// thicker spots), its base end open (it runs on out to his body). Offline (tools/softbody-sim, one capture): flips 1838 vs 1702, lip
			// vertices inside him 4 vs 8133. The seam is free within a unit of him: 3BA welds the vagina to the body at the opening itself
			"float rimOf(uint v) { uint fn_; followOf.GetDimensions(fn_); uint n4 = fn_ / 4; return n4 >= count * 2 ? (followOf.Load((n4 - count + v) * 4) & 255) / 255.0 : 1; }\n"
			// the teardrop's slides this vertex carries by its weights (skin space): taken back out near the seam
			"float3 slideOf(uint v) { uint o = v * stride; uint2 wh = src.Load2(o + skinAt); float4 w = float4(f16tof32(wh.x), f16tof32(wh.x >> 16), f16tof32(wh.y), f16tof32(wh.y >> 16)); uint ix = src.Load(o + skinAt + 8); float3 d = 0;\n"
			"	[unroll] for (uint q = 0; q < 4; ++q) { uint b = (ix >> (q * 8)) & 255; [unroll] for (uint j = 0; j < 4; ++j) if (tearK[j] == b) d += w[q] * tearD[j].xyz; } return d; }\n"
			"uint sibOf(uint v) { uint fn_; followOf.GetDimensions(fn_); return fn_ >= count * 4 ? followOf.Load(v * 4) : 0; }\n"
			"float3 rowsW(uint v, float3 q) { float4 h = float4(q, 1); return float3(dot(skinD[count * 4 + v], h), dot(skinD[count * 5 + v], h), dot(skinD[count * 6 + v], h)); }\n"
			"float3 shaftOut(float3 x, float grow, out float gap) { gap = 1e9; float3 best = x; float bd = 1e9; [loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke) { ke = chainEnd(k0); [loop] for (uint k = k0; k < ke; ++k) {\n"
			"		float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6); float tr = dot(x - ca[k].xyz, ab) / L2, t = k == k0 ? min(tr, 1) : saturate(tr); float3 q = ca[k].xyz + ab * t; float dq = length(x - q);\n"
			"		float r = lerp(abs(ca[k].w), abs(cb[k].w), saturate(tr)) * 1.12 + grow; if (dq - r < bd) { bd = dq - r; gap = dq - r; best = dq < r ? q + (dq > 1e-5 ? (x - q) / dq : normalize(cross(ab, float3(0.31, 0.53, 0.79)))) * r : x; } } } return best; }\n"
			"static const float kMouthRest = 0.6, kMouthFade = 6.0, kMouthGap = 0.1, kMouthSide = 0.25;\n"  // the mouth's resting radius (a shaft narrower than it opens nothing); how far out the stretch reaches
			// the mouth widened as a hole stretched in a sheet: the skin keeps its area, so a point at distance rho from the shaft moves out to
			// sqrt(rho^2 + R^2 - r0^2), r0 the resting mouth along the slit (closed across it). The ring lands on the shaft, the skin round it is carried out with it, falling off as 1/rho (the outer
			// lips barely move), and a shaft narrower than the resting mouth moves nothing
			"float3 mouthOf(float3 x, float3 across) { float bd = 1e9; float3 out_ = 0; [loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke) { ke = chainEnd(k0); [loop] for (uint k = k0; k < ke; ++k) {\n"
			"		float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6); float tr = dot(x - ca[k].xyz, ab) / L2, t = k == k0 ? min(tr, 1) : saturate(tr); float3 q = ca[k].xyz + ab * t; float3 d = x - q; float rho = length(d);\n"
			"		float R = lerp(abs(ca[k].w), abs(cb[k].w), saturate(tr)) * 1.12; if (rho - R >= bd) continue; bd = rho - R; out_ = 0;\n"
			"		if (rho < 1e-4 || rho > R + kMouthFade) continue; float3 dn = d / rho; float3 ac = across - ab * (dot(across, ab) / L2); float al = length(ac); float cs = al > 1e-4 ? dot(dn, ac / al) : 0; float r0 = kMouthRest * sqrt(saturate(1 - cs * cs)), gp = kMouthGap + kMouthSide * cs * cs;\n"
			"		float S = max((R + gp) * (R + gp) - r0 * r0, 0); if (S <= 0) continue;\n"
			"		out_ = d / rho * (sqrt(rho * rho + S) - rho) * (1 - smoothstep(R + kMouthFade * 0.5, R + kMouthFade, rho)); } } return out_; }\n"
			"static const float kGripReach = 1.2, kGripBack = 1.6, kGripFront = 0.5;\n"  // how far out from the shaft the grip reaches (falling off); its strength at the back (toward the perineum) and at the front
			// the grip: the skin on the shaft and round the mouth carried along it by its drag (+ toward its tip), most at the back of the opening
			"float3 gripOf(float3 x, float3 front) { float bd = 1e9; float3 out_ = 0; uint ci = 0; [loop] for (uint k0 = tightAt(), ke; k0 < nc.x; k0 = ke, ++ci) { ke = chainEnd(k0); float dg = ci < 4 ? drag[ci] : 0; float3 ax = cb[ke - 1].xyz - ca[k0].xyz; float al = length(ax); if (al < 1e-4) continue; ax /= al;\n"
			"	[loop] for (uint k = k0; k < ke; ++k) { float3 ab = cb[k].xyz - ca[k].xyz; float L2 = max(dot(ab, ab), 1e-6); float tr = dot(x - ca[k].xyz, ab) / L2, t = k == k0 ? min(tr, 1) : saturate(tr); float3 q = ca[k].xyz + ab * t; float3 d = x - q; float rho = length(d);\n"
			"		float gap = rho - lerp(abs(ca[k].w), abs(cb[k].w), saturate(tr)) * 1.12; if (gap >= bd) continue; bd = gap; out_ = 0; if (gap > kGripReach * 3 || rho < 1e-4) continue;\n"
			"		float fr = dot(d / rho, front); float side = lerp(kGripBack, kGripFront, saturate(0.5 + 0.5 * fr)); out_ = ax * dg * side * exp(-max(gap, 0) / kGripReach); } } return out_; }\n"
			"float softOf(uint v, out float depth, out float3 jo) { uint N_, st_; bones.GetDimensions(N_, st_); uint np = N_ / 7; depth = 0; jo = 0; if (np == 0) return 0;\n"
			"	uint o = v * stride; uint2 wh = src.Load2(o + skinAt); float4 w = float4(f16tof32(wh.x), f16tof32(wh.x >> 16), f16tof32(wh.y), f16tof32(wh.y >> 16)); uint ix = src.Load(o + skinAt + 8);\n"
			"	uint4 bi = uint4(ix & 255, (ix >> 8) & 255, (ix >> 16) & 255, ix >> 24) + vbase[v]; float3 p = at(src, v); float sf = 0, d = 0, tw = 0;\n"
			"	[unroll] for (uint k = 0; k < 4; ++k) if (w[k] > 0) { float4 a = bones[np * 4 + bi[k] * 3], b = bones[np * 4 + bi[k] * 3 + 1]; jo += w[k] * bones[np * 4 + bi[k] * 3 + 2].xyz; float3 ab = b.xyz - a.xyz; float t = saturate(dot(p - a.xyz, ab) / max(dot(ab, ab), 1e-6)); d += w[k] * length(p - a.xyz - ab * t); sf += w[k] * a.w; tw += w[k]; }\n"
			"	depth = d / max(tw, 1e-6); float df = smoothstep(1.5, 9.0, depth); jo *= df / max(tw, 1e-6); return sf / max(tw, 1e-6) * df; }\n"
			"static const float kFleshTravel[6] = { 2.0, 2.0, 1.6, 1.6, 1.2, 1.0 };  /* how far the skin may travel from where its bones carry it, units at full softness: each breast, buttock, the belly, the rest */\n"
			// the swing is the bones' (UploadBones: a spring per soft bone, a chain for the breast's three), spread by the painted weights, so it
			// is as smooth as the weights are. The skin alone, swinging a quarter of a breast's width, had to take all of that up in the band
			// where it meets the ribs, and folded there (a crescent on the side it moved to, a groove under it, a stretched ridge above).
			// kFleshLocal: how much of its own inertia the skin keeps on top, for ripples and for what presses it
			"static const float kFleshLocal = 0.35;\n"
			"float3 boneSwing(uint v) { uint N_, st_; bones.GetDimensions(N_, st_); uint np = N_ / 7; if (np == 0) return 0; uint o = v * stride; uint2 wh = src.Load2(o + skinAt); float4 w = float4(f16tof32(wh.x), f16tof32(wh.x >> 16), f16tof32(wh.y), f16tof32(wh.y >> 16)); uint ix = src.Load(o + skinAt + 8);\n"
			"	uint4 bi = uint4(ix & 255, (ix >> 8) & 255, (ix >> 16) & 255, ix >> 24) + vbase[v]; float3 p = at(src, v), j = 0; float tw = 0; [unroll] for (uint k = 0; k < 4; ++k) if (w[k] > 0) { float4 A = bones[np * 4 + bi[k] * 3], B = bones[np * 4 + bi[k] * 3 + 1]; float3 sw = bones[np * 4 + bi[k] * 3 + 2].xyz; float an = length(B.xyz);\n"
			"		if (an > 1e-6) { float3 ka = B.xyz / an, d = p - A.xyz; float c = cos(an), sn = sin(an); sw += d * (c - 1) + cross(ka, d) * sn + ka * (dot(ka, d) * (1 - c)); }  /* the turn about the region\'s base */\n"
			"		j += w[k] * sw; tw += w[k]; } return j / max(tw, 1e-6); }\n"
			"static const float kFleshHz = 5.0, kFleshZeta = 0.4, kFleshMatch = 0.1, kFleshSmooth = 0.3, kFleshSquash = 3e-4, kFleshGravity = 0.0, kFleshInward = 0.15, kFleshVolume = 0.3;\n"
			"bool fleshOn() { uint n_, s_; fleshV.GetDimensions(n_, s_); return n_ >= count && !(nc.w & 0x400000) && !(dbgW & 4); }\n"
			"float3 fleshGoal(uint g, float3 q) { float4 R0 = skinD[count * 11 + g * 4], R1 = skinD[count * 11 + g * 4 + 1], R2 = skinD[count * 11 + g * 4 + 2], C = skinD[count * 11 + g * 4 + 3]; q -= C.xyz; return float3(dot(R0.xyz, q) + R0.w, dot(R1.xyz, q) + R1.w, dot(R2.xyz, q) + R2.w); }\n"
			"void fleshRelax(uint v, uint from, uint to) {\n"
			"	float4 T = skinD[count * 2 + v]; if (T.w > 0) { skinD[count * to + v] = skinD[count * from + v]; return; }\n"
			"	float4 fv = fleshV[v]; uint r = asuint(fv.w); T = skinD[count * 2 + r]; float3 me = skinD[count * from + r].xyz, p0 = at(src, r);\n"
			"	uint beg = fleshW.Load((3 + r) * 4), end = fleshW.Load((4 + r) * 4); float h = max(stepH(), 1e-4), aq = kFleshSquash / (h * h); float3 corr = 0, lap = 0; float n = 0, sl = 0, ws = 0;\n"
			"	for (uint k = beg; k < end; ++k) { uint j = fleshW.Load(k * 4); float3 yj = skinD[count * from + j].xyz, r0 = at(src, j) - p0, d = r0 + yj - me; float L0 = length(r0), Ln = max(length(d), 1e-6), c = Ln - L0;\n"
			"		float wl = 1 / max(L0, 0.05); corr += wl * c / (2 + (c > 0 ? 0 : aq)) / Ln * d; lap += wl * (yj - skinD[count * 2 + j].xyz); n += 1; sl += L0; ws += wl; }\n"
			"	float3 y = me; if (n > 0) y += corr / ws;\n"
			"	int g = (int)fv.y; float dense = n > 0 ? saturate((0.3 - sl / n) / 0.2) : 0; if (g >= 0) { y += lerp(kFleshMatch, 1.0, dense) * fv.z * (fleshGoal(g, p0 + T.xyz) - (p0 + y)); y -= skinD[count * 5 + r].xyz * (kFleshVolume * fv.z * (1 - dense) * min(skinD[count * 11 + g * 4 + 3].w, 0)); }  /* the region's volume kept: what it lost pressed in comes back out (the floor flattens, this bulges) */\n"
			// where the mesh is dense (3BA's nipple: edges a quarter of the breast's) the sweeps can't hold its many tiny edges and it crumpled
			// (300 triangles flipped in a crouch): there the region's rigid fit holds the shape outright, the tip riding the breast as one piece
			"	if (n > 0) y += kFleshSmooth * (lap / ws - (y - T.xyz));\n"
						// travel: a soft limit (past half the reach it eases into the reach, never a wall: a wall reached by one vertex before its
			// neighbours folded the nipple in a crouch), the area's reach times the vertex's softness
			"	{ float L = kFleshTravel[g >= 0 && g < 5 ? g : 5] * max(fv.x, 0.1), k = 0.5 * L; float3 off = y - T.xyz; float lo = length(off); if (lo > k) y = T.xyz + off * ((k + k * tanh((lo - k) / k)) / lo); }\n"
			// the body behind it: flesh dimples in a little but never sinks into a cavity (offline: breast skin 6 units under its rest surface).
			// Pressed in, a region flattens and spreads along its floor instead
			"	{ float3 nn = skinD[count * 5 + r].xyz; float dn = dot(y - T.xyz, nn); if (dn < -kFleshInward) y += nn * ((1 - dense) * (-kFleshInward - dn)); }  /* not on the dense nipple: its normals fan out, pushed along them its tiny triangles folded (429 flipped, 97 without); it rides the region\'s fit */\n"
			// contact every substep: out of the hands and shafts at the end of the substep (the place pass pushed only the target, once a frame)
			"	if (to == 0 && nc.x > 0) { float4 a0, a1, a2; float ar; vskin(v, a0, a1, a2, ar); float3x3 m = float3x3(a0.xyz, a1.xyz, a2.xyz); float dm = determinant(m); if (abs(dm) > 1e-8) { float4 q = float4(p0 + y, 1); float3 dw = pushE(float3(dot(a0, q), dot(a1, q), dot(a2, q)), 0.0); if (dot(dw, dw) > 1e-10) y += mul(dw, float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]))) / dm; } }\n"
			"	skinD[count * to + v] = float4(y, 1);\n"
			"}\n"
			"groupshared float gFS[256 * 17];\n"
			"void fleshSum(uint g, uint ti, uint from) {\n"
			"	uint ra = fleshW.Load(8), b0 = fleshW.Load((ra + g) * 4), b1 = fleshW.Load((ra + g + 1) * 4);\n"
			"	uint m0 = fleshW.Load(b0 * 4); float3 o = at(src, m0) + skinD[count * 2 + m0].xyz;\n"
			"	float S[17]; [unroll] for (uint i = 0; i < 17; ++i) S[i] = 0;\n"
			"	for (uint k = b0 + ti; k < b1; k += 256) { uint v = fleshW.Load(k * 4); float m = fleshV[v].z; float3 p = at(src, v); float3 X = p + skinD[count * from + v].xyz - o, Q = p + skinD[count * 2 + v].xyz - o;\n"
			"		S[0] += m; S[1] += m * X.x; S[2] += m * X.y; S[3] += m * X.z; S[4] += m * Q.x; S[5] += m * Q.y; S[6] += m * Q.z;\n"
			"		[unroll] for (uint a = 0; a < 3; ++a) [unroll] for (uint b = 0; b < 3; ++b) S[7 + a * 3 + b] += m * X[a] * Q[b]; S[16] += m * dot(skinD[count * from + v].xyz - skinD[count * 2 + v].xyz, skinD[count * 5 + v].xyz); }\n"
			"	[unroll] for (uint i2 = 0; i2 < 17; ++i2) gFS[ti * 17 + i2] = S[i2];\n"
			"	GroupMemoryBarrierWithGroupSync();\n"
			"	[unroll] for (uint st = 128; st > 0; st >>= 1) { if (ti < st) { [unroll] for (uint i3 = 0; i3 < 17; ++i3) gFS[ti * 17 + i3] += gFS[(ti + st) * 17 + i3]; } GroupMemoryBarrierWithGroupSync(); }\n"
			"	if (ti != 0) return;\n"
			"	float M = max(gFS[0], 1e-6); float3 cx = float3(gFS[1], gFS[2], gFS[3]) / M, cq = float3(gFS[4], gFS[5], gFS[6]) / M;\n"
			"	float3x3 A; [unroll] for (uint a2 = 0; a2 < 3; ++a2) [unroll] for (uint b2 = 0; b2 < 3; ++b2) A[a2][b2] = gFS[7 + a2 * 3 + b2] - M * cx[a2] * cq[b2]; float sink = gFS[16] / M;\n"
			"	float3x3 R = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1); float dA = determinant(A);\n"
			"	if (dA > 1e-12) { R = A / pow(dA, 1.0 / 3.0); [loop] for (uint it = 0; it < 12; ++it) { float dR = determinant(R); if (abs(dR) < 1e-12) break; float3x3 C = float3x3(cross(R[1], R[2]), cross(R[2], R[0]), cross(R[0], R[1])); R = 0.5 * (R + C / dR); } }\n"
			"	cx += o; cq += o;\n"
			"	skinD[count * 11 + g * 4] = float4(R[0], cx.x); skinD[count * 11 + g * 4 + 1] = float4(R[1], cx.y); skinD[count * 11 + g * 4 + 2] = float4(R[2], cx.z); skinD[count * 11 + g * 4 + 3] = float4(cq, sink);\n"
			"}\n"
			"[numthreads(256, 1, 1)]\n"
			"void fleshSumA(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) { if (gid.x < fleshW.Load(4)) fleshSum(gid.x, tid.x, 0); }\n"
			"[numthreads(256, 1, 1)]\n"
			"void fleshSumB(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) { if (gid.x < fleshW.Load(4)) fleshSum(gid.x, tid.x, 3); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void plainIn(uint3 id : SV_DispatchThreadID) {\n"
			"	if (id.x >= count) return; uint v = id.x;\n"
			"	float3 t = atD(v) - at(src, v);\n"
			"	uint on_, os_; openC.GetDimensions(on_, os_); uint wv = on_ >= count * 3 ? asuint(openC[v * 3 + 2].w) : 0;\n"
			"	float held = (!(dbgW & 2) && ((wv & 0xFFFFF) != 0 || !closedFan(v))) ? 1 : 0; float4 gq = skinD[count * 3 + v]; float g = gq.w == 2 ? saturate(gq.x) : 0;\n"
			"	if (nc.w & 0x400000) { g = 0; float gap; shaftOut(rowsW(v, atD(v)), 0.05, gap); uint sg = sibOf(v); for (uint q = 0; q < (sg >> 24); ++q) { uint j = followOf.Load((count + (sg & 0xFFFFFF) + q) * 4); float gj; shaftOut(rowsW(j, atD(j)), 0.05, gj); gap = min(gap, gj); } if (held > 0 && gap < 2.5) { held = 0; g = smoothstep(1.0, 2.5, gap); }\n"
			"		{ float4 q0, q1, q2; float qa; vskin(v, q0, q1, q2, qa); float3x3 qm = float3x3(q0.xyz, q1.xyz, q2.xyz); float qd = determinant(qm); float3 xw = rowsW(v, atD(v)), mw = 0;\n"
			"		  if (!(dbgW & 512)) mw += mouthOf(xw, float3(q0.x, q1.x, q2.x)); if (!(dbgW & 1024)) mw += gripOf(xw, float3(q0.y, q1.y, q2.y));\n"
			"		  float rim = (dbgW & 2048) ? 1 : rimOf(v); mw *= rim; t -= (1 - rim) * slideOf(v);\n"
			"		  if (abs(qd) > 1e-8) t += mul(mw, float3x3(cross(qm[1], qm[2]), cross(qm[2], qm[0]), cross(qm[0], qm[1]))) / qd; } }  /* debug 512: no mouth stretch, 1024: no grip */\n"
			"	if ((nc.w & 0x800000) && !(dbgW & 32)) { uint fn_; followOf.GetDimensions(fn_); uint fw = fn_ >= count * 4 ? followOf.Load(v * 4) : 0; if (fw & 0xFFFFF) { uint fo = ((fw & 0xFFFFF) - 1) * ((fw >> 20) & 127); float fs = 1 - (fw >> 27) / 31.0; t = lerp(t, asfloat(followDrawn.Load3(fo)) - asfloat(followBase.Load3(fo)), fs); if (fs >= 0.999) held = 2; } }  /* fs: the follow faded over a few rings into the body: the seam held where the vagina put it, the rings beyond only aimed there and solved with the skin (held too, they stepped against the first free ring) */\n"
			"	if (fleshOn() && held == 0) { float3 sw = boneSwing(v); if (!(dbgW & 128) && on_ >= count * 3) sw *= 1 - saturate(openC[v * 3 + 2].z); t += sw;  /* the bones' swing kept off the skin round the genitals (the opening's own weight: whole to 2 units from the seam, gone by 5-8): the butt's springs reach in there by weight, and carried unevenly by those weights the swing creased it */ uint mn_, ms_; skinMOut.GetDimensions(mn_, ms_); if (mn_ >= count * 4 && lastSub()) skinMOut[count * 3 + v] = float4(sw, 0); }  /* capture: the bones\' swing, after the skin rows */\n"
			"	{ float4 tp = skinD[count * 10 + v]; if (lastSub()) skinD[count * 10 + v] = float4(t, 1); if (tp.w > 0 && held == 0) t = lerp(tp.xyz, t, subTo()); }\n"
			"	float4 y = skinD[v], u = skinD[count + v]; float h = stepH();\n"
			"	bool fl = fleshOn();\n"
			"	float4 r0, r1, r2; float arm_; vskin(v, r0, r1, r2, arm_); float dep; float3 jo = 0; float sf = (held > 0 || fl) ? 0 : softOf(v, dep, jo); float3 p0 = at(src, v), tt = t;\n"
			"	float3x3 m = float3x3(r0.xyz, r1.xyz, r2.xyz); float det = determinant(m); float3x3 adj = float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));\n"
			"	float wf = 6.2831853 * 10.0, z = 0.8;\n"
			"	if (fl && abs(det) > 1e-8) { float fv = fleshV[v].x; { float fs = smoothstep(0.0, 0.15, fv); wf = 6.2831853 * 12.0 * pow(kFleshHz / 12.0, fs); z = lerp(0.6, kFleshZeta, fs); }  /* one frequency for all the flesh (firm only below 0.15): a softer vertex swings further, in step with its neighbours. Each at its own rate, they drifted out of step within a cycle and the sweeps averaged the swing away */\n"
			"		float4 P0 = skinD[count * 7 + v], P1 = skinD[count * 8 + v], P2 = skinD[count * 9 + v];\n"
			"		if (y.w != 0 && h > 0 && held == 0 && dot(P0.xyz, P0.xyz) > 0) { float4 A0 = lerp(P0, r0, subFrom()), A1 = lerp(P1, r1, subFrom()), A2 = lerp(P2, r2, subFrom()), B0 = lerp(P0, r0, subTo()), B1 = lerp(P1, r1, subTo()), B2 = lerp(P2, r2, subTo());\n"
			"			float3x3 mb = float3x3(B0.xyz, B1.xyz, B2.xyz); float db = determinant(mb); float3x3 ab = float3x3(cross(mb[1], mb[2]), cross(mb[2], mb[0]), cross(mb[0], mb[1])); if (abs(db) < 1e-8) ab = adj, db = det;\n"
			"			float4 q = float4(p0 + y.xyz, 1); float3 lag = mul(float3(dot(A0, q), dot(A1, q), dot(A2, q)) - float3(dot(B0, q), dot(B1, q), dot(B2, q)), ab) / db;\n"
			"			float3 un = mul(float3(dot(A0.xyz, u.xyz), dot(A1.xyz, u.xyz), dot(A2.xyz, u.xyz)), ab) / db; float sn = subN > 1 ? subN : 1; if (dot(lag, lag) * sn * sn < 900) { y.xyz += lag * (fv * kFleshLocal); u.xyz = lerp(u.xyz, un, fv * kFleshLocal); } else { y.xyz = tt; u.xyz = 0; } }  /* firm skin follows its bones: it takes less of the lag, and its speed stays in the bones' frame (carried over, never scaled: scaled by the softness each substep it died in a few steps, and nothing swung); a jump past 30 units in a frame is a teleport, not motion */\n"
			"		float3 gl = mul(float3(0, 0, -1), adj) / det; float lg = length(gl); if (lg > 1e-6) tt += fv * kFleshGravity / (wf * wf) * (gl / lg - float3(0, 0, -1)); }\n"

			"	if (sf > 0 && abs(det) > 1e-8) {\n"
			"		tt += jo;\n"
			"		float3 gl = mul(float3(0, 0, -1), adj) / det; float lg = length(gl); if (lg > 1e-6) tt += sf * 420.0 / pow(6.2831853 * lerp(8.0, 2.6, sf), 2) * (gl / lg - float3(0, 0, -1));\n"
			"	}\n"
			"	if (y.w == 0 || held > 0 || h <= 0) { y = float4(tt, 1); u = 0; }\n"
			"	else { const float w = wf; float wd = w * sqrt(1 - z * z), e = exp(-z * w * h), c = cos(wd * h), s = sin(wd * h);\n"
			"		float3 q = y.xyz - tt; float3 q2 = e * (q * (c + z * w / wd * s) + u.xyz * s / wd); u.xyz = e * (u.xyz * (c - z * w / wd * s) - q * (w * w / wd) * s); y.xyz = tt + q2; y.xyz = lerp(y.xyz, t, g); u.xyz *= 1 - g; }\n"
			"	u.w = 0;  /* the per-vertex bulge is off: on the nipple's tiny triangles its normals pushed apart (edges x3.7, a tube) */ if (lastSub()) { skinD[count * 7 + v] = r0; skinD[count * 8 + v] = r1; skinD[count * 9 + v] = r2; }\n"
			"	if (fl) { skinD[count * 4 + v] = y; float3 nr = ringN(v); float ln = length(nr); skinD[count * 5 + v] = float4(ln > 1e-12 ? nr / ln : 0, 0); }\n"
			"	skinD[v] = y; skinD[count + v] = u; skinD[count * 2 + v] = float4(t, held > 0 ? held : -g); skinD[count * 3 + v] = y;\n"
			"}\n"
			"void relax(uint v, uint from, uint to) {\n"
			"	if (fleshOn()) { fleshRelax(v, from, to); return; }\n"
			"	float4 T = skinD[count * 2 + v]; float4 me = skinD[count * from + v]; if (T.w > 0) { skinD[count * to + v] = me; return; }\n"
			"	uint beg = ring.Load(v * 4), end = ring.Load(v * 4 + 4); float3 p0 = at(src, v), pi = p0 + me.xyz, corr = 0, avg = 0, tav = 0; float n = 0; int sv = sideOf(v);\n"
			"	float Ar = 0, An = 0; float3 nrm = 0;\n"
			"	for (uint k = beg; k < end; ++k) { uint2 ab = ring.Load2((count + 1) * 4 + k * 8); { float3 ra = at(src, ab.x) - p0, rb = at(src, ab.y) - p0; float3 cr = cross(ra, rb); nrm += cr; Ar += length(cr); An += length(cross(ra + skinD[count * from + ab.x].xyz - me.xyz, rb + skinD[count * from + ab.y].xyz - me.xyz)); }\n"
			"		[unroll] for (uint q = 0; q < 2; ++q) { uint j = q ? ab.y : ab.x;\n"
			"		if (sv * sideOf(j) < 0) continue; float3 yj = skinD[count * from + j].xyz, r0 = at(src, j) - p0, d = r0 + yj - me.xyz; float L0 = length(r0), L = max(length(d), 1e-6);\n"
			"		corr += ((nc.w & 0x400000) ? 0.15 : 0.4) * (L - L0) / L * d; avg += yj; tav += skinD[count * 2 + j].xyz; n += 1; } }\n"
			"	float3 y = me.xyz; if (n > 0) { y += corr / n; y = lerp(y, avg / n, (nc.w & 0x400000) ? 0.6 : 0.3); }\n"
			"	if (!(nc.w & 0x400000)) { float3 Tf = n > 0 ? lerp(T.xyz, tav / n, 0.5) : T.xyz; float lt = length(Tf); if (lt > 1e-3) { float3 tn = Tf / lt; float need = dot(Tf - y, tn); if (need > 0) y += tn * need; } }\n"
			"	{ float kv = skinD[count + v].w; float ln = length(nrm); if (kv > 0 && Ar > 1e-8 && ln > 1e-8 && !(nc.w & 0x400000)) { float3 nn = nrm / ln; float a = clamp(An / Ar, 0.5, 2.0);\n"
			"		float want = clamp(0.3 * kv * (1 / a - 1), -1.0, 1.0); y += nn * 0.15 * (want - dot(y - T.xyz, nn)) * saturate(abs(a - 1) * 20); } }\n"
			"	float3 off = y - T.xyz; float lo = length(off); if (lo > 6.0) y = T.xyz + off * (6.0 / lo);\n"
			// the opening's ring keeps its own shape: relaxed toward rest lengths it was pulled back into the shaft (flips x3, offline)
			"	y = lerp(y, T.xyz, -T.w);\n"
			"	if (nc.w & 0x400000) { uint sg = sibOf(v); if (sg >> 24) { float3 sy = y; for (uint q = 0; q < (sg >> 24); ++q) { uint j = followOf.Load((count + (sg & 0xFFFFFF) + q) * 4); if (j != v) sy += skinD[count * from + j].xyz; } y = sy / (sg >> 24); } }\n"
			"	if (nc.w & 0x400000) { float3 xw = rowsW(v, p0 + y); float gap; float3 xo = shaftOut(xw, 0.05, gap); if (gap < 0) { float3x3 m = float3x3(skinD[count * 4 + v].xyz, skinD[count * 5 + v].xyz, skinD[count * 6 + v].xyz); float dt_ = determinant(m);\n"
			"		if (abs(dt_) > 1e-8) { float3x3 adj = float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])); y += mul(xo - xw, adj) / dt_; } } }\n"
			// the edges too: a stretched triangle with every corner outside him still crossed him between them (a slab into the shaft). An edge
			// near him whose middle is inside moves this end by what takes the middle out (the largest such, Jacobi; the other end does the same)
			"	if (nc.w & 0x400000) { float3 xv = rowsW(v, p0 + y); float gv; shaftOut(xv, 1.0, gv); if (gv < 0) { float3 big = 0; float bl = 0;\n"
			"		for (uint k = beg; k < end; ++k) { uint2 ab = ring.Load2((count + 1) * 4 + k * 8); [unroll] for (uint q = 0; q < 2; ++q) { uint j = q ? ab.y : ab.x;\n"
			"			float3 xm = 0.5 * (xv + rowsW(j, at(src, j) + skinD[count * from + j].xyz)); float gm; float3 mo = shaftOut(xm, 0.05, gm); if (gm < 0) { float3 dm = mo - xm; float l = dot(dm, dm); if (l > bl) bl = l, big = dm; } } }\n"
			"		if (bl > 0) { float3x3 m = float3x3(skinD[count * 4 + v].xyz, skinD[count * 5 + v].xyz, skinD[count * 6 + v].xyz); float dt_ = determinant(m); if (abs(dt_) > 1e-8) { float3x3 adj = float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])); y += mul(big, adj) / dt_; } } } }\n"
			"	skinD[count * to + v] = float4(y, 1);\n"
			"}\n"
			// the shading frame turned with the skin: the rest one-ring's normal onto the moved one's (shortest arc), applied to the vertex's
			// normal, tangent and bitangent. Without it the moved skin was lit as if still at rest (a dark copy of the breast's underside)
			"float3 ringND(uint v) { uint beg = ring.Load(v * 4), end = ring.Load(v * 4 + 4); float3 p = at(src, v) + skinD[v].xyz, nn = 0; for (uint t = beg; t < end; ++t) { uint2 bc = ring.Load2((count + 1) * 4 + t * 8); nn += cross(at(src, bc.x) + skinD[bc.x].xyz - p, at(src, bc.y) + skinD[bc.y].xyz - p); } return nn; }\n"
			"float3 unb(uint b) { return float3(b & 255, (b >> 8) & 255, (b >> 16) & 255) / 127.5 - 1; } float unbW(uint b) { return (b >> 24) / 127.5 - 1; }\n"
			"uint pkb(float3 v, float w) { uint4 q = (uint4)round(saturate(float4(v, w) * 0.5 + 0.5) * 255); return q.x | q.y << 8 | q.z << 16 | q.w << 24; }\n"
			"float3 rotA(float3 x, float3 a, float3 b) { float3 c = cross(a, b); float d = dot(a, b); return x * d + cross(c, x) + c * (dot(c, x) / (1 + d)); }\n"
			"void turnFrame(uint v) { uint nA = (mode >> 8) & 255, tA = (mode >> 16) & 255, uA = mode >> 24; if (nA == 0) return;\n"
			"	float3 a = ringN(v), b = ringND(v); float la = length(a), lb = length(b); if (la < 1e-10 || lb < 1e-10) return; a /= la; b /= lb; if (dot(a, b) < -0.5) return;\n"
			"	uint o = v * stride; uint nb = src.Load(o + nA); float3 n = rotA(unb(nb), a, b);\n"
			"	if (tA == 0) { dst.Store(o + nA, pkb(n, unbW(nb))); return; }\n"
			"	uint tb = src.Load(o + tA); bool full = uA >= 16; float3 B = float3(full ? asfloat(src.Load(o + 12)) : 0, unbW(nb), unbW(tb)); float3 t = rotA(unb(tb), a, b); B = rotA(B, a, b);\n"
			"	dst.Store(o + nA, pkb(n, B.y)); dst.Store(o + tA, pkb(t, B.z)); if (full) dst.Store(o + 12, asuint(B.x)); }\n"
			// self-collision (tools/softbody-sim/gpu_flesh.py self_push: surfaces touching 82 -> 4 on a capture): the skin never passes
			// through itself. A spatial hash over the skin's places (cells of the thickness), rebuilt each substep: counted, scanned into
			// starts, filled; then each vertex pushed off any other nearer than the thickness, or than they were at rest if nearer already
			// (a crease, the closed labia: touching by design), its own one-ring left to the edges. Its buffer rides u4 (cageGas: the cage's
			// passes are done by then): [0, H) the cells' counts, then starts; then per vertex its place in its cell, the sorted vertices,
			// its cell
			"static const uint kSelfH = 32768; static const float kSelfThick = 0.4, kSelfRing = 0.6, kSelfK = 2.0, kSelfLoss = 0.6;\n"
			"uint selfCell(float3 x) { int3 c = (int3)floor(x / kSelfThick); return (uint(c.x * 73856093) ^ uint(c.y * 19349663) ^ uint(c.z * 83492791)) & (kSelfH - 1); }\n"
			"[numthreads(256, 1, 1)]\n"
			"void selfClear(uint3 id : SV_DispatchThreadID) { if (id.x < kSelfH) cageGas[id.x] = 0; }\n"
			"[numthreads(64, 1, 1)]\n"
			"void selfCount(uint3 id : SV_DispatchThreadID) { if (id.x >= count) return; uint c = selfCell(at(src, id.x) + skinD[id.x].xyz); int slot; InterlockedAdd(cageGas[c], 1, slot); cageGas[kSelfH + id.x] = slot; cageGas[kSelfH + count * 2 + id.x] = (int)c; }\n"
			"groupshared int gSc[1024];\n"
			"[numthreads(1024, 1, 1)]\n"
			"void selfScan(uint3 tid : SV_GroupThreadID) { uint t = tid.x, per = kSelfH / 1024; int sum = 0; for (uint i = 0; i < per; ++i) sum += cageGas[t * per + i]; gSc[t] = sum; GroupMemoryBarrierWithGroupSync();\n"
			"	[unroll] for (uint st = 1; st < 1024; st <<= 1) { int add = t >= st ? gSc[t - st] : 0; GroupMemoryBarrierWithGroupSync(); gSc[t] += add; GroupMemoryBarrierWithGroupSync(); }\n"
			"	int run = gSc[t] - sum; for (uint i2 = 0; i2 < per; ++i2) { int c = cageGas[t * per + i2]; cageGas[t * per + i2] = run; run += c; } }\n"
			"[numthreads(64, 1, 1)]\n"
			"void selfFill(uint3 id : SV_DispatchThreadID) { if (id.x >= count) return; uint c = (uint)cageGas[kSelfH + count * 2 + id.x]; cageGas[kSelfH + count + cageGas[c] + cageGas[kSelfH + id.x]] = (int)id.x; }\n"
			"[numthreads(64, 1, 1)]\n"
			"void selfPush(uint3 id : SV_DispatchThreadID) { if (id.x >= count) return; uint v = id.x; float4 me = skinD[v];\n"
			"	if (!fleshOn() || skinD[count * 2 + v].w > 0) { skinD[count * 3 + v] = me; return; }\n"
			"	float3 p0 = at(src, v), x = p0 + me.xyz, dx = 0; float n = 0; int3 c0 = (int3)floor(x / kSelfThick);\n"
			"	[loop] for (int k = 0; k < 27; ++k) { int3 c = c0 + int3(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1); uint h = (uint(c.x * 73856093) ^ uint(c.y * 19349663) ^ uint(c.z * 83492791)) & (kSelfH - 1);\n"
			"		int b = cageGas[h], e = h + 1 < kSelfH ? cageGas[h + 1] : (int)count; e = min(e, b + 64);\n"
			"		[loop] for (int q = b; q < e; ++q) { uint j = (uint)cageGas[kSelfH + count + q]; if (j == v) continue; float3 pj = at(src, j), d = pj + skinD[j].xyz - x; float L = length(d); if (L >= kSelfThick) continue;\n"
			"			float rd = length(pj - p0); if (rd <= kSelfRing) continue; float cc = max(min(kSelfThick, rd) - L, 0) * 0.5 * kSelfK; if (cc > 0) { dx -= cc * d / max(L, 1e-6); n += 1; } } }\n"
			"	if (n > 0) { float ld = length(dx); if (ld > 1e-8) { float3 pd = dx / ld; float4 u = skinD[count + v]; float un = dot(u.xyz, pd); if (un < 0) skinD[count + v] = float4(u.xyz - pd * (un * kSelfLoss), u.w); } }  /* meeting: most of the speed into it lost (flesh thumps, it doesn\'t bounce) */\n"
			"	skinD[count * 3 + v] = float4(me.xyz + (n > 0 ? dx / n : 0), me.w); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void selfCopy(uint3 id : SV_DispatchThreadID) { if (id.x < count) skinD[id.x] = skinD[count * 3 + id.x]; }\n"
			"[numthreads(64, 1, 1)]\n"
			"void plainA(uint3 id : SV_DispatchThreadID) { if (id.x < count) relax(id.x, 0, 3); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void plainB(uint3 id : SV_DispatchThreadID) { if (id.x < count) relax(id.x, 3, 0); }\n"
			"[numthreads(64, 1, 1)]\n"
			"void plainOut(uint3 id : SV_DispatchThreadID) { if (id.x >= count) return; float4 y = skinD[id.x]; { float hw = skinD[count * 2 + id.x].w; if (hw > 0 && hw != 2) return; if (hw <= 0 && fleshOn() && stepH() > 0) { float3 dc = y.xyz - skinD[count * 4 + id.x].xyz, nn = skinD[count * 5 + id.x].xyz; dc -= nn * dot(dc, nn); float4 uu = skinD[count + id.x] + float4(dc / stepH(), 0); { float4 fq = fleshV[id.x]; int fg = (int)fq.y; float fL = kFleshTravel[fg >= 0 && fg < 5 ? fg : 5] * max(fq.x, 0.1), fk = 0.5 * fL; float3 off = y.xyz - skinD[count * 2 + id.x].xyz; float lo = length(off); if (lo > fk) { float3 on = off / lo; float ta = saturate((lo - fk) / fk); uu.xyz -= on * (dot(uu.xyz, on) * ta * ta); } }  /* past half its reach the limit eases the place in; the speed along it eases by the same slope, or it kept pushing into the limit and the limit ate the swing */ skinD[count + id.x] = uu; } }  /* the sweeps' corrections into the speed along the skin only: the floor and the volume push into it too ratcheted the flesh outward with every jolt (a size up while moving) */ if (!lastSub()) return; dst.Store3(id.x * stride, asuint(at(src, id.x) + y.xyz)); turnFrame(id.x); }\n";

		ID3D11Device*        Device() { return reinterpret_cast<ID3D11Device*>(RE::BSGraphics::Renderer::GetSingleton()->GetRuntimeData().forwarder); }
		ID3D11DeviceContext* Context() { return reinterpret_cast<ID3D11DeviceContext*>(RE::BSGraphics::Renderer::GetSingleton()->GetRuntimeData().context); }

		template <class T>
		void Drop(T*& a_p)
		{
			if (a_p) a_p->Release(), a_p = nullptr;
		}

		// A skin partition's buffer slot belongs to the mesh, not to the actor: every actor wearing the same unmorphed body draws
		// from the one slot. So the slot isn't taken over for good. Each held body keeps its own copy, and the slot is pointed at
		// that copy just before each of that body's draws (BeforeDraw), and back at the game's buffer before anyone else's.
		// The slot always owns a reference to whatever it points at; the table owns one to the game's buffer
		struct SlotUse
		{
			ID3D11Buffer* original{ nullptr };  // the game's own vertex buffer
			ID3D11Buffer* originalIB{ nullptr };  // and its index buffer (a cut shape draws through its own)
			int           users{ 0 };           // held shapes drawing through it
		};
		std::unordered_map<RE::BSGraphics::TriShape*, SlotUse> g_slots;  // under g_lock

		void Point(RE::BSGraphics::TriShape* a_slot, ID3D11Buffer* a_to)
		{
			auto* now = reinterpret_cast<ID3D11Buffer*>(a_slot->vertexBuffer);
			if (now == a_to || !a_to) return;
			a_to->AddRef();
			a_slot->vertexBuffer = reinterpret_cast<RE::ID3D11Buffer*>(a_to);
			if (now) now->Release();
		}

		void PointIB(RE::BSGraphics::TriShape* a_slot, ID3D11Buffer* a_to)
		{
			auto* now = reinterpret_cast<ID3D11Buffer*>(a_slot->indexBuffer);
			if (now == a_to || !a_to) return;
			a_to->AddRef();
			a_slot->indexBuffer = reinterpret_cast<RE::ID3D11Buffer*>(a_to);
			if (now) now->Release();
		}

		// the shape starts drawing through a slot: the game's buffer there becomes its source
		void Attach(Shape& s, RE::BSGraphics::TriShape* a_slot)
		{
			auto& use = g_slots[a_slot];
			if (!use.original) {
				use.original = reinterpret_cast<ID3D11Buffer*>(a_slot->vertexBuffer);
				if (use.original) use.original->AddRef();
			}
			if (!use.originalIB) {
				use.originalIB = reinterpret_cast<ID3D11Buffer*>(a_slot->indexBuffer);
				if (use.originalIB) use.originalIB->AddRef();
			}
			++use.users;
			Drop(s.original);
			s.original = use.original;
			if (s.original) s.original->AddRef();
			s.slot = a_slot;
		}

		// and stops. a_live: the slot is still real memory, so it's handed back the game's buffer if it points at this shape's copy
		void Detach(Shape& s, bool a_live)
		{
			if (!s.slot) return;
			if (auto it = g_slots.find(s.slot); it != g_slots.end()) {
				if (a_live && it->second.original && reinterpret_cast<ID3D11Buffer*>(s.slot->vertexBuffer) == s.drawn) Point(s.slot, it->second.original);
				if (a_live && it->second.originalIB && s.cutIB && reinterpret_cast<ID3D11Buffer*>(s.slot->indexBuffer) == s.cutIB) PointIB(s.slot, it->second.originalIB);
				if (--it->second.users <= 0) {
					Drop(it->second.original);
					Drop(it->second.originalIB);
					g_slots.erase(it);
				}
			}
			s.slot = nullptr;
		}

		// a_live: the slot still belongs to the shape (it's handed back the game's buffer); otherwise it's left alone
		void Release(Shape& s, bool a_live)
		{
			Detach(s, a_live);
			s.xpbd.Release();
			Drop(s.cageModalView), Drop(s.cageModal), Drop(s.modalQView), Drop(s.modalQ), s.modal.clear(), s.modalState.clear(), s.modalFrame.clear();
			if (s.buildStop) s.buildStop->store(true), s.buildStop.reset();  // a build still running for it is no use now
			Drop(s.cagePtPartView), Drop(s.cagePtPart), Drop(s.cagePartsView), Drop(s.cageParts), Drop(s.cageSumsView), Drop(s.cageSums), Drop(s.cageGasView), Drop(s.cageGas), Drop(s.tetCorrView), Drop(s.tetCorr), Drop(s.cageTetView), Drop(s.cageTet), Drop(s.cagePtTetView), Drop(s.cagePtTet), Drop(s.vbaseView), Drop(s.vbase), Drop(s.drawnView), Drop(s.prevView), Drop(s.prev), Drop(s.skinDView), Drop(s.skinD), Drop(s.selfView), Drop(s.selfB), Drop(s.baseView), Drop(s.bonesView), Drop(s.ringView), Drop(s.staging), Drop(s.cagePtsView), Drop(s.cageEmbedView), Drop(s.cageGridView), Drop(s.cageGrid), Drop(s.cageGridPtsView), Drop(s.cageGridPts), Drop(s.cageSkinView), Drop(s.cageWorldView), Drop(s.cageSkin), Drop(s.cageWorld), Drop(s.cageStateView), Drop(s.cageState), Drop(s.cageNbrView), Drop(s.cageNbr), Drop(s.dbg), Drop(s.cagePts), Drop(s.cageEmbed), Drop(s.openCView), Drop(s.openC), Drop(s.drawnSRV), Drop(s.weldDrawn), Drop(s.weldBase), Drop(s.skinMView), Drop(s.skinM), Drop(s.drawn), Drop(s.base), Drop(s.bones), Drop(s.ring), Drop(s.cutIB), Drop(s.followOfView), Drop(s.followOf), Drop(s.fleshVView), Drop(s.fleshV), Drop(s.fleshWView), Drop(s.fleshW), Drop(s.original);
		}

		void Restore(SwapState& a_sw, bool a_live)
		{
			for (auto& s : a_sw.shapes) Release(s, a_live);
			if (a_live && !a_sw.shapes.empty()) logger::info("softbody: original buffers back");
			a_sw = {};
		}

		// the shaders' entry points, compiled off the render thread: a compile takes seconds (minutes, once), and done where
		// the body is taken up it froze the game. Kept on disk by a hash of the source, so a later launch only loads them
		constexpr std::array<const char*, 34> kEntries{ "main", "turn", "cage", "coupleA", "coupleB", "settle", "volA", "volB", "pTet", "pPt", "pApply", "pU", "pGas", "swayOut", "skinIn", "smA", "smB", "tetA", "tetB", "gatA", "gatB", "modal", "plainIn", "plainA", "plainB", "plainOut", "fleshSumA", "fleshSumB", "selfClear", "selfCount", "selfScan", "selfFill", "selfPush", "selfCopy" };
		std::atomic<int>                       g_compile{ 0 };  // 0 not started, 1 compiling, 2 ready, 3 failed
		std::vector<std::vector<std::uint8_t>> g_code;          // per entry, written before g_compile is set to 2

		std::filesystem::path ShaderCachePath()
		{
			auto dir = SKSE::log::log_directory();
			return dir ? *dir / "SOMBodyPhysics_shaders.bin" : std::filesystem::path{};
		}

		std::uint64_t ShaderHash()
		{
			std::uint64_t h = 1469598103934665603ull;
			auto          mix = [&](const char* a_s) { for (; *a_s; ++a_s) h = (h ^ static_cast<std::uint8_t>(*a_s)) * 1099511628211ull; };
			mix(kShader), mix("|cs_5_0|O3|");
			for (auto* e : kEntries) mix(e), mix(",");
			return h;
		}

		void CompileShaders()
		{
			const auto t0 = std::chrono::steady_clock::now();
			const auto hash = ShaderHash();
			const auto path = ShaderCachePath();
			std::vector<std::vector<std::uint8_t>> code;
			if (!path.empty()) {  // the cache: "OTSC", the hash, the entry count, then each entry's size and bytes
				std::ifstream f(path, std::ios::binary);
				std::uint32_t magic = 0, n = 0;
				std::uint64_t h = 0;
				if (f.read(reinterpret_cast<char*>(&magic), 4) && f.read(reinterpret_cast<char*>(&h), 8) && f.read(reinterpret_cast<char*>(&n), 4) &&
					magic == 0x4353544F && h == hash && n == kEntries.size()) {
					for (std::uint32_t k = 0; k < n; ++k) {
						std::uint32_t sz = 0;
						if (!f.read(reinterpret_cast<char*>(&sz), 4) || sz == 0 || sz > (64u << 20)) break;
						auto& c = code.emplace_back(sz);
						if (!f.read(reinterpret_cast<char*>(c.data()), sz)) break;
					}
					if (code.size() != kEntries.size() || code.back().empty()) code.clear();
				}
			}
			const bool cached = !code.empty();
			if (!cached)
				for (auto* entry : kEntries) {
					ID3DBlob *blob = nullptr, *err = nullptr;
					if (FAILED(D3DCompile(kShader, std::strlen(kShader), "softbody", nullptr, nullptr, entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &err))) {
						logger::error("softbody: {} shader: {}", entry, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
						Drop(err), Drop(blob);
						g_compile.store(3, std::memory_order_release);
						return;
					}
					Drop(err);
					const auto* b = static_cast<const std::uint8_t*>(blob->GetBufferPointer());
					code.emplace_back(b, b + blob->GetBufferSize());
					Drop(blob);
				}
			if (!cached && !path.empty()) {
				std::ofstream f(path, std::ios::binary | std::ios::trunc);
				const std::uint32_t magic = 0x4353544F, n = static_cast<std::uint32_t>(code.size());
				f.write(reinterpret_cast<const char*>(&magic), 4), f.write(reinterpret_cast<const char*>(&hash), 8), f.write(reinterpret_cast<const char*>(&n), 4);
				for (auto& c : code) {
					const auto sz = static_cast<std::uint32_t>(c.size());
					f.write(reinterpret_cast<const char*>(&sz), 4), f.write(reinterpret_cast<const char*>(c.data()), sz);
				}
			}
			g_code = std::move(code);
			logger::info("softbody: shaders {} in {} ms", cached ? "loaded from the cache" : "compiled",
				std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
			g_compile.store(2, std::memory_order_release);
		}

		void StartShaders()
		{
			int none = 0;
			if (g_compile.compare_exchange_strong(none, 1)) std::thread(CompileShaders).detach();
		}

		bool EnsureShader(ID3D11Device* a_dev)
		{
			if (g_cs) return true;
			StartShaders();
			if (const int st = g_compile.load(std::memory_order_acquire); st != 2) {
				static bool told = false;
				if (st == 1 && !told) told = true, logger::info("softbody: waiting for the shaders (compiling in the background); the body is taken up when they're ready");
				return false;
			}
			const auto t0 = std::chrono::steady_clock::now();
			std::array<ID3D11ComputeShader**, 34> out{ &g_cs, &g_turn, &g_cage, &g_coupleA, &g_coupleB, &g_settle, &g_volA, &g_volB, &g_pTet, &g_pPt, &g_pApply, &g_pU, &g_pGas, &g_swayOut, &g_skinIn, &g_smA, &g_smB, &g_tetA, &g_tetB, &g_gatA, &g_gatB, &g_modal, &g_plainIn, &g_plainA, &g_plainB, &g_plainOut, &g_fleshA, &g_fleshB, &g_selfClear, &g_selfCount, &g_selfScan, &g_selfFill, &g_selfPush, &g_selfCopy };
			bool ok = true;
			for (std::size_t k = 0; k < out.size(); ++k)
				if (FAILED(a_dev->CreateComputeShader(g_code[k].data(), g_code[k].size(), nullptr, out[k]))) logger::error("softbody: {} shader not made", kEntries[k]), ok = false;
			D3D11_BUFFER_DESC d{ 4160, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 };
			if (!g_params) a_dev->CreateBuffer(&d, nullptr, &g_params);
			if (D3D11_BUFFER_DESC sd{ 16, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 }; !g_sub && SUCCEEDED(a_dev->CreateBuffer(&sd, nullptr, &g_sub)))
				Util::SetResourceName(g_sub, "SoftBodyPhysics::Substep");
			if (D3D11_BUFFER_DESC sd{ sizeof(DbgData), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0 }; !g_dbgCb && SUCCEEDED(a_dev->CreateBuffer(&sd, nullptr, &g_dbgCb)))
				Util::SetResourceName(g_dbgCb, "SoftBodyPhysics::Debug");
			ok = ok && g_params && g_sub && g_dbgCb;
			if (!ok) {
				for (auto* o : out) Drop(*o);
				g_compile.store(3);
				return false;
			}
			logger::info("softbody: shaders made in {} ms", std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
			return true;
		}

		// the actor's swappable shapes as they stand now: name, its one partition's buffer slot, its skin
		struct Found
		{
			std::string                        name;
			RE::BSGeometry*                    geom;
			RE::BSGraphics::TriShape*          slot;
			RE::NiSkinInstance*                skin;
			RE::NiSkinPartition::Partition*    part;
			std::uint32_t                      count;
			std::uint32_t                      first{ 0 }, num{ 1 };  // the partitions this shape's buffer holds
		};
		// the game gives the shape of a NIF holding only one its armor's label, " (ARMA)[sex]/ (ARMO) [weight%]", so a body merged into one shape has no
		// name of its own in game. It's the body piece of the actor's own skin (not an outfit's), with a breast rig (not a plain or male body's)
		bool IsSkinBody(RE::Actor* a_actor, std::string_view a_name, RE::NiSkinInstance* a_skin)
		{
			std::uint32_t arma = 0, armo = 0;
			int           sex = 0;
			if (std::sscanf(std::string(a_name).c_str(), " (%x)[%d]/ (%x)", &arma, &sex, &armo) != 3 || !a_skin->skinData || !a_skin->bones) return false;
			auto* addon = RE::TESForm::LookupByID<RE::TESObjectARMA>(arma);
			if (!addon || !addon->HasPartOf(RE::BGSBipedObjectForm::BipedObjectSlot::kBody)) return false;
			bool breasts = false;
			for (std::uint32_t b = 0; b < a_skin->skinData->GetBoneCount() && !breasts; ++b)
				breasts = a_skin->bones[b] && std::string_view(a_skin->bones[b]->name.c_str()) == "L Breast01";
			if (!breasts) return false;
			auto* worn = a_actor->GetSkin();
			if (worn && worn->GetFormID() == armo) return true;
			static std::unordered_set<std::uint32_t> told;
			if (told.insert(armo).second)
				logger::info("softbody: {:08X}: '{}' has a body's rig but isn't its skin ({:08X}): left alone as an outfit", a_actor->GetFormID(), a_name, worn ? worn->GetFormID() : 0u);
			return false;
		}

		std::vector<Found> FindShapes(RE::Actor* a_actor)
		{
			std::vector<Found> out;
			if (auto* root = a_actor ? a_actor->Get3D() : nullptr)
				RE::BSVisit::TraverseScenegraphGeometries(root, [&](RE::BSGeometry* g) {
					std::string_view n = g->name.c_str();
					auto*            skin = g->GetGeometryRuntimeData().skinInstance.get();
					auto*            part = skin ? skin->skinPartition.get() : nullptr;
					if (n == "SOMBody") n = "3BA";  // Shape of Maiden: one shape, its genitals and canal in it, on 3BA's bones
					// BHUNP's body is BaseShape, a name outfits use too: taken only with nothing worn on the body slot, and with breasts on its rig
					if (n == "BaseShape" && skin && skin->skinData && skin->bones && !a_actor->GetWornArmor(RE::BGSBipedObjectForm::BipedObjectSlot::kBody)) {
						for (std::uint32_t b = 0; b < skin->skinData->GetBoneCount(); ++b)
							if (skin->bones[b] && std::string_view(skin->bones[b]->name.c_str()) == "L Breast01") { n = "3BA"; break; }
					}
					if (skin && std::ranges::find(kShapes, n) == std::end(kShapes) && !IsRider(n) && IsSkinBody(a_actor, n, skin)) n = "3BA";
					if ((std::ranges::find(kShapes, n) == std::end(kShapes) && !IsRider(n)) || !part || part->numPartitions == 0 || !part->partitions[0].buffData || !skin->skinData)
						return RE::BSVisit::BSVisitControl::kContinue;
					// a body split into partitions either shares one vertex buffer (each partition only bringing its own
					// triangles and bone palette: one shape) or gives each partition its own (HIMBO's 3: a shape each)
					// not yet: a split body taken up tore in game (HIMBO's two small partitions skinned to the wrong place,
					// the skin around the genitals pulled away); split bodies are left to the game until that is solved
					if (part->numPartitions != 1) return RE::BSVisit::BSVisitControl::kContinue;
					bool shared = true;
					for (std::uint32_t k = 1; k < part->numPartitions; ++k)
						shared = shared && part->partitions[k].buffData == part->partitions[0].buffData &&
						         std::memcmp(&part->partitions[k].vertexDesc, &part->partitions[0].vertexDesc, sizeof(RE::BSGraphics::VertexDesc)) == 0;
					if (shared)
						out.push_back({ std::string(n), g, part->partitions[0].buffData, skin, &part->partitions[0], part->vertexCount, 0, part->numPartitions });
					else
						for (std::uint32_t k = 0; k < part->numPartitions; ++k)
							if (auto& pk = part->partitions[k]; pk.buffData && pk.vertices)
								out.push_back({ std::string(n), g, pk.buffData, skin, &pk, pk.vertices, k, 1 });
					return RE::BSVisit::BSVisitControl::kContinue;
				});
			// the genital shapes only ride a body: none without one
			if (std::ranges::none_of(out, [](const Found& f) { return !IsRider(f.name); })) out.clear();
			return out;
		}

		bool StartShape(ID3D11Device* dev, const Found& f, Shape& s)
		{
			// the game's buffer: from the table when another held body already draws through this slot (the slot itself may be
			// pointing at that body's copy just now)
			auto* orig = reinterpret_cast<ID3D11Buffer*>(f.slot->vertexBuffer);
			if (auto it = g_slots.find(f.slot); it != g_slots.end() && it->second.original) orig = it->second.original;
			if (!orig) return false;
			D3D11_BUFFER_DESC od{};
			orig->GetDesc(&od);
			s.keepGeom.reset(f.geom), s.keepSkin.reset(f.skin), s.keepPart.reset(f.skin->skinPartition.get());
			s.name = f.name, s.geom = f.geom, s.slot = nullptr, s.skin = f.skin, s.original = orig, s.count = f.count;
			s.stride = f.part->vertexDesc.GetSize();
			s.skinAt = f.part->vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_SKINNING);
			s.normalAt = f.part->vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_NORMAL) ? f.part->vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_NORMAL) : 0;
			s.tangentAt = f.part->vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_TANGENT) ? f.part->vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_BINORMAL) : 0;
			s.texAt = f.part->vertexDesc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_TEXCOORD0);
			auto*                      sp = f.skin->skinPartition.get();
			std::vector<std::uint32_t> partStart(sp->numPartitions), vb(s.count, 0);
			const std::uint32_t        pEnd = std::min(f.first + f.num, sp->numPartitions);
			s.palette.clear();
			for (std::uint32_t k = f.first; k < pEnd; ++k) {
				auto& pk = sp->partitions[k];
				partStart[k] = static_cast<std::uint32_t>(s.palette.size());
				if (pk.bones) s.palette.insert(s.palette.end(), pk.bones, pk.bones + pk.numBones);
			}
			{
				std::vector<std::int32_t> partOf(s.count, -1);
				std::uint32_t             clash = 0;
				for (std::uint32_t k = f.first; k < pEnd; ++k) {
					auto& pk = sp->partitions[k];
					if (!pk.triList) continue;
					for (std::uint32_t t = 0; t < pk.triangles * 3u; ++t) {
						const auto v = pk.triList[t];
						if (v >= s.count) continue;
						if (partOf[v] < 0) partOf[v] = std::int32_t(k);
						else if (partOf[v] != std::int32_t(k)) {
							auto& a = sp->partitions[partOf[v]];
							if (a.numBones != pk.numBones || !std::equal(a.bones, a.bones + a.numBones, pk.bones)) ++clash;
						}
					}
				}
				for (std::uint32_t v = 0; v < s.count; ++v) vb[v] = partOf[v] < 0 ? 0 : partStart[partOf[v]];
				if (sp->numPartitions > 1)
					logger::info("softbody: {}: partition {}{} of {} ({} vertices), {} palette bones{}", f.name, f.first, f.num > 1 ? std::format("-{}", pEnd - 1) : "", sp->numPartitions, s.count, s.palette.size(),
						clash ? std::format(", {} triangle corners shared by partitions with different palettes (may skin wrong)", clash) : "");
			}
			orig->AddRef();
			D3D11_BUFFER_DESC bd{ od.ByteWidth, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
			D3D11_BUFFER_DESC dd{ od.ByteWidth, D3D11_USAGE_DEFAULT, D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
			const UINT        nb = std::max<UINT>(1, static_cast<UINT>(s.palette.size()) * 7);  // 4 rows per bone, then 3 each: its segment in skin space, its jiggle
			D3D11_BUFFER_DESC md{ nb * 16, D3D11_USAGE_DYNAMIC, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_WRITE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
			dev->CreateBuffer(&bd, nullptr, &s.base);
			dev->CreateBuffer(&dd, nullptr, &s.drawn);
			dev->CreateBuffer(&md, nullptr, &s.bones);
			if (s.base) {
				D3D11_SHADER_RESOURCE_VIEW_DESC v{};
				v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
				v.BufferEx = { 0, od.ByteWidth / 4, D3D11_BUFFEREX_SRV_FLAG_RAW };
				dev->CreateShaderResourceView(s.base, &v, &s.baseView);
			}
			if (s.bones) dev->CreateShaderResourceView(s.bones, nullptr, &s.bonesView);
			{
				D3D11_BUFFER_DESC      vd{ s.count * 4, D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4 };
				D3D11_SUBRESOURCE_DATA vi{ vb.data(), 0, 0 };
				dev->CreateBuffer(&vd, &vi, &s.vbase);
				if (s.vbase) dev->CreateShaderResourceView(s.vbase, nullptr, &s.vbaseView);
			}
			// each vertex's triangles, for its normal: offsets, then the other two corners of each in winding order
			if (f.part->triList) {
				std::vector<std::vector<std::uint32_t>> by(s.count);
				for (std::uint32_t pk = f.first; pk < pEnd; ++pk) {
					auto& pt = sp->partitions[pk];
					if (!pt.triList) continue;
					for (std::uint32_t t = 0; t < pt.triangles; ++t) {
						const std::uint16_t* c = pt.triList + t * 3;
						if (c[0] >= s.count || c[1] >= s.count || c[2] >= s.count) continue;
						for (int k = 0; k < 3; ++k) by[c[k]].insert(by[c[k]].end(), { c[(k + 1) % 3], c[(k + 2) % 3] });
					}
				}
				std::vector<std::uint32_t> words(s.count + 1);
				for (std::uint32_t v = 0; v < s.count; ++v) words[v + 1] = words[v] + static_cast<std::uint32_t>(by[v].size() / 2);
				for (auto& b : by) words.insert(words.end(), b.begin(), b.end());
				D3D11_BUFFER_DESC      rd{ static_cast<UINT>(words.size() * 4), D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
				D3D11_SUBRESOURCE_DATA init{ words.data(), 0, 0 };
				dev->CreateBuffer(&rd, &init, &s.ring);
				if (s.ring) {
					D3D11_SHADER_RESOURCE_VIEW_DESC v{};
					v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
					v.BufferEx = { 0, static_cast<UINT>(words.size()), D3D11_BUFFEREX_SRV_FLAG_RAW };
					dev->CreateShaderResourceView(s.ring, &v, &s.ringView);
				}
			}
			if ((IsRider(s.name) || s.name == "3BA") && f.part->triList) s.tris.assign(f.part->triList, f.part->triList + f.part->triangles * 3);  // the canal's pocket
			if (IsRider(s.name)) {
				s.boneNames.clear();
				for (auto b : s.palette) s.boneNames.emplace_back(b < f.skin->skinData->GetBoneCount() && f.skin->bones && f.skin->bones[b] ? f.skin->bones[b]->name.c_str() : "");
			}
			if ((s.name == "3BA" || IsRider(s.name)) && f.num == 1 && sp->numPartitions == 1) {
				D3D11_BUFFER_DESC sd{ od.ByteWidth, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0 };
				dev->CreateBuffer(&sd, nullptr, &s.staging);
				if (s.staging) Context()->CopyResource(s.staging, orig);  // the morphed shape, read back a frame or two later
				if (s.staging && s.name == "3BA") {
					auto in = std::make_shared<Cage::Input>();
					in->stride = s.stride, in->skinAt = s.skinAt, in->count = s.count;
					if (SOMBody::Config::Get().xpbd) in->softMaxPoints = SOMBody::Xpbd::kSimPoints;  // simulated as built: a far quicker build
					in->lean = SOMBody::Config::Get().plainSkin;  // the plain skin solver: the canal's lattice only (taken up again to switch)
					if (f.part->triList) in->tris.assign(f.part->triList, f.part->triList + f.part->triangles * 3);
					for (auto b : s.palette) in->boneNames.emplace_back(b < f.skin->skinData->GetBoneCount() && f.skin->bones && f.skin->bones[b] ? f.skin->bones[b]->name.c_str() : "");
					s.cageIn = std::move(in);
				}
			}
			if (!s.ringView) logger::warn("softbody: {} has no triangles to light from (normals stay as the game's)", s.name);
			if (s.drawn) {
				D3D11_UNORDERED_ACCESS_VIEW_DESC v{};
				v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
				v.Buffer = { 0, od.ByteWidth / 4, D3D11_BUFFER_UAV_FLAG_RAW };
				dev->CreateUnorderedAccessView(s.drawn, &v, &s.drawnView);
				D3D11_SHADER_RESOURCE_VIEW_DESC r{};
				r.Format = DXGI_FORMAT_R32_TYPELESS, r.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
				r.BufferEx = { 0, od.ByteWidth / 4, D3D11_BUFFEREX_SRV_FLAG_RAW };
				dev->CreateShaderResourceView(s.drawn, &r, &s.drawnSRV);
			}
			{
				D3D11_BUFFER_DESC kd{ s.count * 176 + 8 * 64, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
				dev->CreateBuffer(&kd, nullptr, &s.skinD);
				if (s.skinD) dev->CreateUnorderedAccessView(s.skinD, nullptr, &s.skinDView);
			}
			{
				D3D11_BUFFER_DESC hd{ (32768 + s.count * 3) * 4, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4 };
				if (SUCCEEDED(dev->CreateBuffer(&hd, nullptr, &s.selfB))) {
					Util::SetResourceName(s.selfB, "SoftBodyPhysics::Self-collision hash");
					dev->CreateUnorderedAccessView(s.selfB, nullptr, &s.selfView);
				}
			}
			if (!s.baseView || !s.drawnView || !s.bonesView) {
				logger::error("softbody: couldn't make the copy buffers for {}", s.name);
				s.slot = nullptr;
				Release(s, false);
				return false;
			}
			{  // last frame's vertices for motion vectors (Lighting.hlsl SKINNED): the deformation moves the skin, not only the bones
				D3D11_BUFFER_DESC pd{ od.ByteWidth + 16, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
				dev->CreateBuffer(&pd, nullptr, &s.prev);
				if (s.prev) {
					Util::SetResourceName(s.prev, "SoftBodyPhysics::Previous Vertices");
					D3D11_SHADER_RESOURCE_VIEW_DESC v{};
					v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
					v.BufferEx = { 0, (od.ByteWidth + 16) / 4, D3D11_BUFFEREX_SRV_FLAG_RAW };
					dev->CreateShaderResourceView(s.prev, &v, &s.prevView);
				}
				s.prevValid = false;
			}
			// filled before the shape draws from it
			Context()->CopyResource(s.base, orig);
			Context()->CopyResource(s.drawn, orig);
			// the slot is pointed at the copy at each of this body's draws (BeforeDraw), not here
			Attach(s, f.slot);
			logger::info("softbody: {} drawn from our copy ({} vertices, {} bytes each, {} bones)", s.name, s.count, s.stride, s.palette.size());
			return true;
		}

		template <class T>
		void MakeStructured(const std::vector<T>& a_data, ID3D11Buffer*& a_buf, ID3D11ShaderResourceView*& a_view)
		{
			if (a_data.empty()) return;
			D3D11_BUFFER_DESC      d{ static_cast<UINT>(a_data.size() * sizeof(T)), D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, sizeof(T) };
			D3D11_SUBRESOURCE_DATA init{ a_data.data(), 0, 0 };
			Device()->CreateBuffer(&d, &init, &a_buf);
			if (a_buf) Device()->CreateShaderResourceView(a_buf, nullptr, &a_view);
		}

		// A genital shape's slit is closed in its mesh: triangles join the two walls inside the canal. Opened round the shaft, each
		// such triangle has a corner either side of it and stretches flat across the hole (two sheets in game, above and below the
		// shaft). Those triangles, where the shaft can pass (every corner opened, along the slit within its reach, the walls under a
		// unit apart), are collapsed in a copy of the shape's index buffer the slot draws from instead (tools/softbody-sim/cut.py:
		// on 3BA_Vagina's vulva only: cutting the canal tube's roof and floor too left it see-through). At rest the walls nearly touch, so the cut stays a hairline in the closed slit
		void MakeCut(Shape& s, const std::vector<std::array<float, 4>>& a_op)
		{
			Drop(s.cutIB);
			if (!s.slot || s.tris.empty() || a_op.size() < std::size_t(s.count) * 3) return;
			auto* ib = reinterpret_cast<ID3D11Buffer*>(s.slot->indexBuffer);
			if (!ib) return;
			D3D11_BUFFER_DESC od{};
			ib->GetDesc(&od);
			if (od.ByteWidth != s.tris.size() * sizeof(std::uint16_t)) {
				logger::info("softbody: {}: index buffer of {} bytes, {} triangles known: slit left uncut", s.name, od.ByteWidth, s.tris.size() / 3);
				return;
			}
			std::vector<std::uint16_t> idx(s.tris);
			std::size_t cut = 0;
			for (std::size_t t = 0; t + 2 < idx.size(); t += 3) {
				bool pos = false, neg = false, open = true;
				float lo = 1e9f, hi = -1e9f, along = 0, hx = 0, hy = 0;
				for (int k = 0; k < 3; ++k) {
					std::size_t v = idx[t + k];
					if (v >= s.count) { open = false; break; }
					float bw = a_op[v * 3 + 1][3];
					std::uint32_t hw;
					std::memcpy(&hw, &a_op[v * 3 + 2][3], 4);
					if (hw & 0x80000000u) { open = false; break; }  // the canal tube: its roof and floor cross the slit's line too, and must stay
					pos |= bw >= 0, neg |= bw < 0, lo = std::min(lo, bw), hi = std::max(hi, bw);
					along += a_op[v * 3][3] / 3, hx += a_op[v * 3 + 2][0] / 3, hy += a_op[v * 3 + 2][1] / 3;
					open = open && a_op[v * 3 + 2][2] > 0;
				}
				if (open && pos && neg && hi - lo < 1.0f && along <= hx && along >= -hy) idx[t + 1] = idx[t + 2] = idx[t], ++cut;
			}
			if (!cut) return;
			D3D11_BUFFER_DESC      d{ od.ByteWidth, D3D11_USAGE_IMMUTABLE, D3D11_BIND_INDEX_BUFFER, 0, 0, 0 };
			D3D11_SUBRESOURCE_DATA init{ idx.data(), 0, 0 };
			Device()->CreateBuffer(&d, &init, &s.cutIB);
			if (s.cutIB) Util::SetResourceName(s.cutIB, "SoftBodyPhysics::Slit Cut Indices");
			logger::info("softbody: {}: slit cut open, {} of {} triangles", s.name, cut, idx.size() / 3);
		}

		// the two vertices of a UV seam take their normal from all the triangles around the point, or each turns by its own half and the lighting steps across the seam
		void WeldRing(Shape& s, const Cage::Result& r)
		{
			auto* sp = s.skin ? s.skin->skinPartition.get() : nullptr;
			if (r.twins.empty() || !sp || sp->numPartitions != 1 || !sp->partitions[0].triList) return;
			auto&                                   pt = sp->partitions[0];
			std::vector<std::vector<std::uint32_t>> by(s.count);
			for (std::uint32_t t = 0; t < pt.triangles; ++t) {
				const std::uint16_t* c = pt.triList + t * 3;
				if (c[0] >= s.count || c[1] >= s.count || c[2] >= s.count) continue;
				for (int k = 0; k < 3; ++k) by[c[k]].insert(by[c[k]].end(), { c[(k + 1) % 3], c[(k + 2) % 3] });
			}
			for (auto [c, t] : r.twins)
				if (c < s.count && t < s.count) by[c].insert(by[c].end(), by[t].begin(), by[t].end());
			for (auto [c, t] : r.twins)
				if (c < s.count && t < s.count) by[t] = by[c];
			std::vector<std::uint32_t> words(s.count + 1);
			for (std::uint32_t v = 0; v < s.count; ++v) words[v + 1] = words[v] + static_cast<std::uint32_t>(by[v].size() / 2);
			for (auto& b : by) words.insert(words.end(), b.begin(), b.end());
			D3D11_BUFFER_DESC      rd{ static_cast<UINT>(words.size() * 4), D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
			D3D11_SUBRESOURCE_DATA init{ words.data(), 0, 0 };
			ID3D11Buffer*          ring = nullptr;
			Device()->CreateBuffer(&rd, &init, &ring);
			if (!ring) return;
			D3D11_SHADER_RESOURCE_VIEW_DESC v{};
			v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
			v.BufferEx = { 0, static_cast<UINT>(words.size()), D3D11_BUFFEREX_SRV_FLAG_RAW };
			ID3D11ShaderResourceView* view = nullptr;
			Device()->CreateShaderResourceView(ring, &v, &view);
			if (!view) {
				ring->Release();
				return;
			}
			Drop(s.ringView), Drop(s.ring);
			s.ring = ring, s.ringView = view;
		}

		// the cage's GPU side, from a build (fresh, or the actor's last one when its body comes back unchanged)
		// the soft parts' modes on the GPU: their shapes per point (fixed), and a small buffer of each part's frame and amplitudes
		// per part in modalQ (float4): its frame's rows with the forcing in .w, the 16 amplitudes, the 5 gravity shapes' weights
		constexpr std::size_t kModalQ = 10;

		void MakeModes(Shape& s, const Cage::Result& r, const std::vector<Modal::Part>& a_modes)
		{
			Drop(s.cageModalView), Drop(s.cageModal), Drop(s.modalQView), Drop(s.modalQ);
			// the same parts with the same modes again (the body's buffers were rebuilt under it): their swing carries on
			bool same = s.modalState.size() == a_modes.size() && s.modal.size() == a_modes.size();
			for (std::size_t k = 0; same && k < a_modes.size(); ++k) same = s.modal[k].part == a_modes[k].part && s.modal[k].modes == a_modes[k].modes;
			s.modal = a_modes;
			if (!same) s.modalState.assign(s.modal.size(), {});
			s.modalFrame.assign(s.modal.size(), {});
			if (s.modal.empty() || r.points.empty()) return;
			constexpr std::size_t stride = Modal::kStride;
			static_assert(Modal::kStride == 24 && Modal::kShapes == 5, "the modal shader's layout");
			std::vector<std::array<float, 4>> field(r.points.size() * stride, std::array<float, 4>{ 0, 0, 0, 0 });
			for (auto& p : s.modal) {
				const auto& pt = r.parts[p.part];
				if (std::size_t(pt.firstPoint) * stride + p.field.size() <= field.size()) std::ranges::copy(p.field, field.begin() + std::size_t(pt.firstPoint) * stride);
				// the CPU keeps only its contact points' rows (the modes' contact reads them), in the contact points' order
				std::vector<std::array<float, 4>> keep;
				if (p.part < s.contactPts.size()) {
					const auto& cps = s.contactPts[p.part];
					keep.assign(cps.size() * stride, std::array<float, 4>{ 0, 0, 0, 0 });
					for (std::size_t ci = 0; ci < cps.size(); ++ci)
						if ((std::size_t(cps[ci].local) + 1) * stride <= p.field.size())
							std::copy_n(p.field.begin() + std::size_t(cps[ci].local) * stride, stride, keep.begin() + ci * stride);
				}
				p.field = std::move(keep);
			}
			MakeStructured(field, s.cageModal, s.cageModalView);
			std::vector<float>     zero(16 * kModalQ * 4, 0.0f);
			D3D11_BUFFER_DESC      d{ 16 * kModalQ * 16, D3D11_USAGE_DYNAMIC, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_WRITE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
			D3D11_SUBRESOURCE_DATA init{ zero.data(), 0, 0 };
			Device()->CreateBuffer(&d, &init, &s.modalQ);
			if (s.modalQ) Device()->CreateShaderResourceView(s.modalQ, nullptr, &s.modalQView);
		}

		// each frame, each part's modes stepped by what its frame did: the frame is the bone the part sits on (the chest for
		// the breasts, the pelvis below), skinned as the mesh is. The flesh feels gravity and the frame's acceleration; the
		// pose's own gravity (standing, skin space down) is already in the mesh's shape, so it's taken off
		// modal contact (StepModes). The part's skin points this frame, as the GPU will place them before its own push: skinned (linear blend; the
		// GPU's dual-quaternion share left out), plus what the modes don't carry from frame to frame (the static correction, a hyper part's
		// gravity shapes). Only the capsules near the part are kept. Returns how many points start the frame inside one
		struct Touching
		{
			struct Pt
			{
				RE::NiPoint3 base;  // world: skinned, plus the displacement the modes' amplitudes don't carry
				std::uint32_t local;
				RE::NiPoint3 move;  // how far base moved since last frame (zero when there's no last frame)
				RE::NiPoint3 n;     // world: its outward way
				float        restIn;  // how deep base already sits in the other parts' flesh (its own pose's overlap: not pushed out)
				std::uint8_t nc{ 0 };          // the other parts' skin points it can meet this frame (the nearest facing it)
				std::uint16_t cand[8]{};       // into flesh
			};
			// a skin point of another of the shape's parts, as an obstacle: its surface there (point, outward way) and its move over the frame
			struct Flesh
			{
				RE::NiPoint3 y, n, move;
			};
			std::vector<Pt>                         pts;
			std::vector<std::array<float, 8>>       caps;     // a.xyz, ra, b.xyz, rb (open ends: negative radius)
			std::vector<std::array<float, 6>>       capMove;  // how far each capsule's ends moved since last frame
			std::vector<bool>                       capRest;  // the actor's own trunk: only what goes deeper than at rest is pushed
			std::vector<Flesh>                      flesh;
		};
		std::uint64_t g_frame = 0;
		std::uint32_t g_flags = 0;  // the debug flags (C:/OCM/capture/flags.txt), as last read
		// the modes' contact's own (to tell its pieces apart in game): 0x1000000 no friction, 0x2000000 no flesh on flesh, 0x4000000 no modes'
		// contact at all (the GPU's dent alone), 0x8000000 no capsule padding, 0x10000000 none of the actor's own capsules
		constexpr std::uint32_t kNoFriction = 0x1000000u, kNoFlesh = 0x2000000u, kNoModalContact = 0x4000000u, kNoPad = 0x8000000u, kNoOwn = 0x10000000u;
		// 0x20000000: a line a frame for each breast in contact (what pushed it, how far its skin went), to find what makes it jump
		constexpr std::uint32_t kTrace = 0x20000000u;
		// 0x40000000: the old contact (each skin point its own hard constraint) instead of the merged one
		constexpr std::uint32_t kLegacyContact = 0x40000000u;
		// the merged contact's relaxation: of its depth, this much is taken out a substep (MXPBD's COL_CONVERGENCE)
		constexpr float kMergeRelax = 0.6f;
		struct TraceAcc
		{
			std::uint32_t cap{ 0 }, flesh{ 0 };  // contacts pushing, over the frame's substeps
			float         capPen{ 0.0f }, fleshPen{ 0.0f };
			float         push{ 0.0f };  // the most a contact point was moved by the pushes, over the frame (units)
			float         vel{ 0.0f };   // the most the velocity pass changed a contact point's speed (units/s)
		};
		TraceAcc g_trace;
		// how strongly the modes' contact favours the soft modes: each mode takes the push by (w_min / w)^(2 * this). 1 is an elastic
		// body's quasi-static give; the stiffer local modes then took a fingertip as a stretch across the breast. 2 leaves the push to
		// the whole breast lifting, swinging and rolling (its shape kept), and what they can't resolve to the GPU's dent. The second
		// number in flags.txt, if there is one
		float g_bulkExp = 2.0f;
		// how a contact's depth is taken out (the rigid-body solvers' way against contact jitter): the first kSlop units are left in (a
		// point grazing a hand no longer flicks in and out of contact every substep), and of the rest kErp a substep (spread over the
		// substeps instead of all at once). The third and fourth numbers in flags.txt; "x x 1 0" is the old way
		float g_erp = 0.35f, g_slop = 0.25f;
		// the most speed a moving obstacle hands the flesh through the velocity pass (units/s; the fifth number in flags.txt). A hand's
		// surface speed comes from its capsule's move over one frame, and frame times jitter: the trace had the pass throwing the breast
		// at 100-500 units/s a frame, swinging it out of contact and back (the jitter). The position pass still pushes it the whole way
		float g_carry = 30.0f;
		// the merged contact's push as velocity too (PBD's v = dx/h, as MXPBD's UpdateBoneVelocity): the flesh then moves with the hand
		// holding it instead of falling back into it every substep and being pushed out again (the trace: ~1 unit pushed and ~50 u/s taken
		// out every frame, a sawtooth). Its speed away from the obstacle is held to the obstacle's own (to g_carry) so it isn't thrown.
		// The sixth number in flags.txt: 1 on, 0 off
		float g_follow = 1.0f;
		Touching g_touch;  // one part at a time (under g_lock)
		// what the last Touch saw (the log): why it stopped, and its counts
		struct TouchDbg
		{
			const char*   stop{ "" };
			std::uint32_t pts{ 0 }, lists[3]{}, reach[3]{}, flesh{ 0 }, in{ 0 };
			float         nearest{ -1.0f };  // the nearest capsule's surface to any point (units; < 0 none)
		};
		TouchDbg g_tdbg;
		// the most a contact carries the flesh out in one substep (units): a capsule an animation snaps deep inside pushes it out over a few
		// substeps (~3 units a frame), not all at once
		constexpr float kMaxPush = 0.75f;
		// skin on skin (and on a hand): dry, 0.4-0.6 (Derler & Gerhardt 2012). What a contact can hold the skin against sliding with, as a
		// share of how hard it pushes
		constexpr float kSkinMu = 0.5f;
		// a frame's move past these is a snap (a new animation stage, a reordered capsule list): no friction from it
		constexpr float kSnapPt = 10.0f, kSnapCap = 15.0f;
		// a point whose own place (no modes) is this deep in a capsule meets the animation's clipping, not a touch: the GPU dents it, the modes leave it
		constexpr float kClipDeep = 2.0f;
		// the furthest a part's skin may go from its place (units): the modes are linear, and pushed further a contact stretched them into
		// sheets. Past it the part's whole motion is scaled back
		constexpr float kMaxReachBreast = 10.0f, kMaxReachOther = 5.0f;
		// flesh on flesh (a breast on the other, on the belly; the cheeks together): a point is in the other part's flesh when it's behind that part's
		// skin point within kFleshSide of it sideways and at most kFleshDepth deep, the two facing each other. Each side takes kFleshShare of the
		// overlap (the other part takes the rest when it steps)
		constexpr float kFleshSide = 2.5f, kFleshDepth = 4.0f, kFleshShare = 0.5f;
		// how deep a point at p sits in the obstacle y (outward n), facing a_pn: < 0 for not in it
		inline float FleshIn(const RE::NiPoint3& p, const RE::NiPoint3& a_pn, const RE::NiPoint3& y, const RE::NiPoint3& n)
		{
			if (a_pn.Dot(n) > -0.3f) return -1.0f;
			const RE::NiPoint3 d = p - y;
			const float        h = d.Dot(n);
			if (h >= 0.0f || h < -kFleshDepth) return -1.0f;
			if ((d - n * h).Length() > kFleshSide) return -1.0f;
			return -h;
		}
		// a list of capsules (a.xyz, ra; b.xyz, rb): the ones the GPU pushes with, and the actor's own arms (the modes' contact only)
		struct CapList
		{
			std::uint32_t n;
			const float (*a)[4];
			const float (*b)[4];
			std::uint32_t ownFrom{ 0 }, ownTo{ 0 };  // the actor's own capsules in it
		};
		// what a part meets in the modes' contact: the breasts everything; the butt and belly only other actors (the actor's own hands and
		// arms hang at its hips in every idle, and the belly's edges lie against the breasts and cheeks: held in contact all the time, their
		// modes stayed pushed into a bulge)
		inline bool IsBreast(const std::string& a_bone) { return a_bone.find("Breast") != std::string::npos; }

		std::uint32_t Touch(const Shape& s, std::size_t a_k, Shape::ModalFrame& a_fr, const Modal::Part& a_mp, const RE::NiTransform& a_M, RE::NiSkinData* a_data,
			const std::array<float, 3>& a_f, float a_weight, const float (&a_sq)[5], const CapList (&a_lists)[3])
		{
			g_touch.pts.clear(), g_touch.caps.clear(), g_touch.capMove.clear(), g_touch.capRest.clear(), g_touch.flesh.clear();
			g_tdbg = {};
			for (int li = 0; li < 3; ++li) g_tdbg.lists[li] = a_lists[li].n;
			if (g_flags & kNoModalContact) { g_tdbg.stop = "off (flags)"; return 0; }
			if (a_mp.part >= s.contactPts.size() || s.contactPts[a_mp.part].empty()) { g_tdbg.stop = "no contact points"; return 0; }
			if (!s.skin->boneWorldTransforms) { g_tdbg.stop = "no bone transforms"; return 0; }
			const auto& cps = s.contactPts[a_mp.part];
			// last frame's points and capsules, if this part was looked at last frame
			const auto now = std::chrono::steady_clock::now();
			const bool hist = a_fr.ptPrev.size() == cps.size() && now - a_fr.touchWhen < std::chrono::milliseconds(100);
			a_fr.touchWhen = now;
			if (a_fr.ptPrev.size() != cps.size()) a_fr.ptPrev.assign(cps.size(), {});
			if (a_fr.capPrev.size() != 288) a_fr.capPrev.assign(288, {});
			const auto  n = a_data->GetBoneCount();
			auto        mat = [&](std::uint8_t a_i, RE::NiTransform& a_t) {
                if (a_i >= s.palette.size()) return false;
                const auto b = s.palette[a_i];
                if (b >= n || !s.skin->boneWorldTransforms[b]) return false;
                a_t = *s.skin->boneWorldTransforms[b] * a_data->GetBoneDataSkinToBone(b);
                return true;
			};
			std::vector<std::pair<std::uint8_t, RE::NiTransform>> seen;  // the few bones the part's points ride
			RE::NiPoint3 lo{ 1e9f, 1e9f, 1e9f }, hi{ -1e9f, -1e9f, -1e9f };
			for (std::size_t ci = 0; ci < cps.size(); ++ci) {
				const auto& c = cps[ci];
				if ((ci + 1) * Modal::kStride > a_mp.field.size()) continue;  // the field holds the contact points' rows (MakeModes)
				const RE::NiPoint3 rest{ c.rest[0], c.rest[1], c.rest[2] };
				RE::NiPoint3       x{};
				float              ws = 0.0f;
				for (int i = 0; i < 4; ++i) {
					if (c.w[i] <= 0.0f) continue;
					auto it = std::ranges::find(seen, c.b[i], &std::pair<std::uint8_t, RE::NiTransform>::first);
					if (it == seen.end()) {
						RE::NiTransform t;
						if (!mat(c.b[i], t)) continue;
						seen.push_back({ c.b[i], t }), it = seen.end() - 1;
					}
					x += (it->second * rest) * c.w[i], ws += c.w[i];
				}
				if (ws < 1e-4f) continue;
				x *= 1.0f / ws;
				const auto*  F = a_mp.field.data() + ci * Modal::kStride;
				RE::NiPoint3 u{};
				for (int a = 0; a < 3; ++a) u += RE::NiPoint3{ F[Modal::kModes + a][0], F[Modal::kModes + a][1], F[Modal::kModes + a][2] } * (a_f[a] * a_weight);
				if (a_mp.nonlinear)
					for (int i = 0; i < 5; ++i) u += RE::NiPoint3{ F[Modal::kModes + 3 + i][0], F[Modal::kModes + 3 + i][1], F[Modal::kModes + 3 + i][2] } * a_sq[i];
				x += a_M.rotate * u * a_M.scale;
				RE::NiPoint3 mv = hist ? x - a_fr.ptPrev[ci] : RE::NiPoint3{};
				if (mv.Length() > kSnapPt) mv = {};
				a_fr.ptPrev[ci] = x;
				RE::NiPoint3 nw = a_M.rotate * RE::NiPoint3{ c.n[0], c.n[1], c.n[2] };
				if (const float l = nw.Length(); l > 1e-6f) nw *= 1.0f / l;
				g_touch.pts.push_back({ x, std::uint32_t(ci), mv, nw, 0.0f });
				lo = { std::min(lo.x, x.x), std::min(lo.y, x.y), std::min(lo.z, x.z) }, hi = { std::max(hi.x, x.x), std::max(hi.y, x.y), std::max(hi.z, x.z) };
			}
			g_tdbg.pts = std::uint32_t(g_touch.pts.size());
			if (g_touch.pts.empty()) { g_tdbg.stop = "no points skinned"; return 0; }
			// the shape's other parts' skin, where it can reach this part's box: as they ended their step this frame, or last frame's carried on by
			// last frame's move (not stepped yet). Each of this part's points' rest depth in them is its own pose's overlap, kept
			{
				const RE::NiPoint3 glo = lo - RE::NiPoint3{ 6.0f, 6.0f, 6.0f }, ghi = hi + RE::NiPoint3{ 6.0f, 6.0f, 6.0f };
				std::vector<RE::NiPoint3> restY, restN;
				const bool breast = a_mp.part < s.partBone.size() && IsBreast(s.partBone[a_mp.part]);
				for (std::size_t j = 0; j < s.modalFrame.size(); ++j) {
					if (j == a_k || !breast || (g_flags & kNoFlesh) || j >= s.modal.size() || s.modal[j].part >= s.partBone.size() || !IsBreast(s.partBone[s.modal[j].part])) continue;
					const auto& o = s.modalFrame[j];
					const bool  now = o.surfTick == s.modalTick, last = o.surfTick + 1 == s.modalTick;
					if (!(now || last) || o.surfX.size() != o.surfN.size() || o.surfBase.size() != o.surfX.size() || o.surfMove.size() != o.surfX.size()) continue;
					for (std::size_t i = 0; i < o.surfX.size(); ++i) {
						const RE::NiPoint3 y = now ? o.surfX[i] : o.surfX[i] + o.surfMove[i];
						if (y.x < glo.x || y.y < glo.y || y.z < glo.z || y.x > ghi.x || y.y > ghi.y || y.z > ghi.z) continue;
						g_touch.flesh.push_back({ y, o.surfN[i], o.surfMove[i] });
						restY.push_back(o.surfBase[i] + (now ? RE::NiPoint3{} : o.surfMove[i])), restN.push_back(o.surfN[i]);
					}
				}
				for (auto& p : g_touch.pts)
					for (std::size_t i = 0; i < restY.size(); ++i) p.restIn = std::max(p.restIn, FleshIn(p.base, p.n, restY[i], restN[i]));
			}
			// the capsules that can reach the part (its box grown by how far the modes can carry it, ~6 units)
			const RE::NiPoint3 mid = (lo + hi) * 0.5f;
			const float        rad = (hi - lo).Length() * 0.5f + 6.0f;
			for (int li = 0; li < 3; ++li) {
				const auto& L = a_lists[li];
				const auto  n = std::min<std::uint32_t>(L.n, 96);
				for (std::uint32_t c = 0; c < n; ++c) {
					const RE::NiPoint3 a{ L.a[c][0], L.a[c][1], L.a[c][2] }, b{ L.b[c][0], L.b[c][1], L.b[c][2] };
					auto&              prev = a_fr.capPrev[li * 96 + c];
					std::array<float, 6> mv{};
					if (hist && c < a_fr.capN[li]) {
						for (int i = 0; i < 3; ++i) mv[i] = (&a.x)[i] - prev[i], mv[3 + i] = (&b.x)[i] - prev[3 + i];
						if (RE::NiPoint3{ mv[0], mv[1], mv[2] }.Length() > kSnapCap || RE::NiPoint3{ mv[3], mv[4], mv[5] }.Length() > kSnapCap) mv = {};
					}
					prev = { a.x, a.y, a.z, b.x, b.y, b.z };
					if (c >= L.ownFrom && c < L.ownTo && ((g_flags & kNoOwn) || !(a_mp.part < s.partBone.size() && IsBreast(s.partBone[a_mp.part])))) continue;
					const RE::NiPoint3 ab = b - a;
					const float        t = std::clamp((mid - a).Dot(ab) / std::max(ab.Dot(ab), 1e-6f), 0.0f, 1.0f);
					if ((mid - (a + ab * t)).Length() > rad + std::max(std::abs(L.a[c][3]), std::abs(L.b[c][3]))) continue;
					++g_tdbg.reach[li];
					g_touch.caps.push_back({ a.x, a.y, a.z, L.a[c][3], b.x, b.y, b.z, L.b[c][3] });
					g_touch.capMove.push_back(mv);
					g_touch.capRest.push_back(li == 2);
				}
				a_fr.capN[li] = n;
			}
			g_tdbg.flesh = std::uint32_t(g_touch.flesh.size());
			if (g_touch.caps.empty() && g_touch.flesh.empty()) { g_tdbg.stop = "nothing near"; return 0; }
			const float   pad = a_mp.part < s.contactPad.size() && !(g_flags & kNoPad) ? s.contactPad[a_mp.part] * a_M.scale : 0.0f;
			std::uint32_t in = 0;
			// each point's candidates in the other parts' skin: facing it, near enough as the modes carry it (a few units), the nearest 8
			if (!g_touch.flesh.empty())
				for (auto& p : g_touch.pts) {
					float dist[8]{};
					for (std::size_t i = 0; i < g_touch.flesh.size() && i < 65535; ++i) {
						const auto& f = g_touch.flesh[i];
						if (p.n.Dot(f.n) > -0.3f) continue;
						const float d = (p.base - f.y).Length();
						if (d > kFleshSide + 6.0f) continue;
						int at = p.nc;
						if (at == 8) {
							at = 0;
							for (int j = 1; j < 8; ++j)
								if (dist[j] > dist[at]) at = j;
							if (d >= dist[at]) continue;
						} else ++p.nc;
						dist[at] = d, p.cand[at] = std::uint16_t(i);
					}
					if (p.nc) ++in;
				}
			for (auto& p : g_touch.pts)
				for (auto& c : g_touch.caps) {
					const RE::NiPoint3 a{ c[0], c[1], c[2] }, ab = RE::NiPoint3{ c[4], c[5], c[6] } - a;
					const float        tr = (p.base - a).Dot(ab) / std::max(ab.Dot(ab), 1e-6f), t = std::clamp(tr, 0.0f, 1.0f);
					if ((c[3] < 0 && tr < 0) || (c[7] < 0 && tr > 1)) continue;
					if ((p.base - (a + ab * t)).Length() < std::lerp(std::abs(c[3]), std::abs(c[7]), t) + pad + 6.0f) { ++in; break; }  // near enough to touch as its modes carry it (they move it a few units)
				}
			for (auto& p : g_touch.pts)
				for (auto& c : g_touch.caps) {
					const RE::NiPoint3 a{ c[0], c[1], c[2] }, ab = RE::NiPoint3{ c[4], c[5], c[6] } - a;
					const float        t = std::clamp((p.base - a).Dot(ab) / std::max(ab.Dot(ab), 1e-6f), 0.0f, 1.0f);
					const float        g = (p.base - (a + ab * t)).Length() - std::lerp(std::abs(c[3]), std::abs(c[7]), t);
					if (g_tdbg.nearest < -0.5f || g < g_tdbg.nearest) g_tdbg.nearest = g;
				}
			g_tdbg.in = in;
			g_tdbg.stop = in ? "in contact" : "none near enough";
			return in;
		}

		// one substep's contact, resolved in the modes (position-based, after the step): where the amplitudes have the part's skin points now, each
		// one inside a capsule is to be carried out to its surface along the capsule's normal. The change of amplitudes that does it is the one an
		// elastic body takes under a slow push: each mode moves by its compliance (1 / w^2) times how much the push works it, so the soft modes (the
		// whole breast lifting, rolling, swinging) carry most of it and the stiff local ones little, and a hand under a breast lifts it instead of
		// sinking in. Projected Gauss-Seidel over the contacts (each only ever pushes), a few sweeps; what's moved goes into the modes' velocity too, so
		// a hand moving through hands its speed on and the flesh swings back when it lets go. Returns the deepest (units)
		//
		// Friction (Coulomb, position-based): over the substep each contact point slid along the capsule's surface by how far it moved (the modes'
		// step, the body's own motion) less how far the capsule's surface there moved. A second row per contact takes that slide back, its push
		// held under kSkinMu times the contact's: a hand resting on a breast holds its skin, one dragged across carries the flesh along until
		// the flesh pulls harder than the grip, then slides. Its change of amplitudes is weighted by compliance like the push, so the whole
		// breast follows a dragging hand
		float Project(const Shape& s, const Modal::Part& a_mp, const RE::NiTransform& a_M, Modal::State& a_st, const float* a_q0, int a_sub, float a_h,
			float a_wScale)
		{
			const auto rt = a_M.rotate.Transpose();
			struct Hit
			{
				float pen;                 // units (world)
				float j[Modal::kModes];    // units along the normal per unit of each mode
				float d;                   // sum of compliance * j^2
				float lambda;
				float slip;                // units to take back along the surface
				float jt[Modal::kModes];   // units along the slide's way back per unit of each mode
				float dt;
				float lambdaT;
				float vHi;                 // the merged contact: the most speed away from the obstacle (units/s)
				float vb, vbt;             // the point's own place against the obstacle's surface, units/s: along the normal, along the slide's way back
				float mu, muT;             // the velocity pass's impulses
			};
			static std::vector<Hit> hits;
			hits.clear();
			float c[Modal::kModes]{};
			// the breasts' push to their soft modes (g_bulkExp); the belly and butt keep an elastic body's give (theirs, the whole belly
			// lurched under a forearm across it)
			const float bulkExp = a_mp.part < s.partBone.size() && IsBreast(s.partBone[a_mp.part]) ? g_bulkExp : 1.0f;
			float wMin = 1e9f;
			for (std::uint32_t m = 0; m < a_mp.modes; ++m)
				if (const float w = a_mp.w[m] * a_wScale; w > 1e-3f) wMin = std::min(wMin, w);
			for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
				const float w = a_mp.w[m] * a_wScale;
				c[m] = w > 1e-3f ? std::pow(wMin / w, 2.0f * bulkExp) : 0.0f;
			}
			float most = 0.0f;
			const float inv = 1.0f / float(std::max(a_sub, 1));
			const float pad = a_mp.part < s.contactPad.size() && !(g_flags & kNoPad) ? s.contactPad[a_mp.part] * a_M.scale : 0.0f;
			const float perFrame = 1.0f / std::max(a_h * float(std::max(a_sub, 1)), 1e-4f);  // a frame's move to units/s
			// The merged contact (after HDT-SMP's MergeBuffer, hdtSkinnedMeshAlgorithm.cpp, DaymareOn and contributors, GPL-3): the skin
			// points inside one obstacle aren't each held as a hard constraint (181 of them fought over 16 modes: the stretch, and the
			// snaps as points came and went). Each obstacle (a capsule, or the other breast's flesh) gets one contact: its points
			// weighted by depth^2, its normal by depth^3 (the deep ones lead, the grazing ones barely count, so it changes smoothly as
			// they come and go), a point against the way the others push left out. Its depth is taken out relaxed (MXPBD's, Acro748,
			// GPL-3), and afterwards only the flesh's own speed into it is taken out (relative to its frame, none of the obstacle's handed
			// on). What's left of each point's depth is the GPU's dent
			const bool merged = !(g_flags & kLegacyContact);
			struct Bin
			{
				float        w2;
				RE::NiPoint3 nAcc;                  // sum of depth^3 * normal (world)
				RE::NiPoint3 slip;                  // sum of depth^2 * the slide to take back (world)
				float        vObs;                  // sum of depth^2 * the obstacle's speed out of the flesh (units/s)
				float        F[Modal::kModes][3];   // sum of depth^2 * the points' mode shapes (skin axes)
			};
			static std::vector<Bin> bins;
			if (merged) bins.assign(g_touch.caps.size() + 1, Bin{});
			float reach = 0.0f;
			for (auto& p : g_touch.pts) {
				const auto*  F = a_mp.field.data() + std::size_t(p.local) * Modal::kStride;
				RE::NiPoint3 u{}, u0{};
				for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
					u += RE::NiPoint3{ F[m][0], F[m][1], F[m][2] } * a_st.q[m];
					u0 += RE::NiPoint3{ F[m][0], F[m][1], F[m][2] } * a_q0[m];
				}
				const RE::NiPoint3 x = p.base + a_M.rotate * u * a_M.scale;
				reach = std::max(reach, u.Length());
				// how far the point moved over this substep (the body's motion spread over the frame's substeps)
				const RE::NiPoint3 dx = a_M.rotate * (u - u0) * a_M.scale + p.move * inv;
				// a hit: pen units to carry x out along nw, the obstacle's surface there having moved sm over the frame
				auto add = [&](std::size_t key, float pen, const RE::NiPoint3& nw, const RE::NiPoint3& sm) {
					most = std::max(most, pen);
					if (merged) {
						auto& b = bins[key];
						if (b.w2 > 0.0f && b.nAcc.Dot(nw) < 0.0f) return;  // against the others
						const float w2 = pen * pen;
						RE::NiPoint3 rel = dx - sm * inv;
						rel -= nw * rel.Dot(nw);
						b.w2 += w2, b.nAcc += nw * (w2 * pen), b.slip -= rel * w2, b.vObs += w2 * sm.Dot(nw) * perFrame;
						for (std::uint32_t m = 0; m < a_mp.modes; ++m)
							for (int r = 0; r < 3; ++r) b.F[m][r] += F[m][r] * w2;
						return;
					}
					const RE::NiPoint3 n = rt * nw;  // skin axes
					Hit h{ std::min(std::max(pen - g_slop, 0.0f) * g_erp, kMaxPush), {}, 0.0f, 0.0f, 0.0f, {}, 0.0f, 0.0f, 1e9f, 0.0f, 0.0f, 0.0f, 0.0f };
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
						h.j[m] = (F[m][0] * n.x + F[m][1] * n.y + F[m][2] * n.z) * a_M.scale;
						h.d += c[m] * h.j[m] * h.j[m];
					}
					const RE::NiPoint3 vrel = (p.move - sm) * perFrame;
					h.vb = std::max(vrel.Dot(nw), -g_carry);
					RE::NiPoint3 rel = dx - sm * inv;
					rel -= nw * rel.Dot(nw);
					if (const float sl = rel.Length(); sl > 1e-4f) {
						const RE::NiPoint3 ew = rel * (-1.0f / sl), e = rt * ew;
						h.vbt = vrel.Dot(ew);
						h.slip = std::min(sl, kMaxPush);
						for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
							h.jt[m] = (F[m][0] * e.x + F[m][1] * e.y + F[m][2] * e.z) * a_M.scale;
							h.dt += c[m] * h.jt[m] * h.jt[m];
						}
					}
					if (h.d > 1e-12f) hits.push_back(h);
				};
				// the other parts' flesh: the deepest it's gone past its rest overlap, pushed out along that skin's outward way (its share)
				{
					float best = 0.0f;
					const Touching::Flesh* bf = nullptr;
					for (int ci = 0; ci < p.nc; ++ci) {
						const auto& f = g_touch.flesh[p.cand[ci]];
						if (const float in = FleshIn(x, p.n, f.y, f.n) - p.restIn; in > best) best = in, bf = &f;
					}
					if (bf) {
						add(g_touch.caps.size(), best * kFleshShare, bf->n, bf->move);
						++g_trace.flesh, g_trace.fleshPen = std::max(g_trace.fleshPen, best * kFleshShare);
					}
				}
				for (std::size_t ci = 0; ci < g_touch.caps.size(); ++ci) {
					const auto& cp = g_touch.caps[ci];
					const RE::NiPoint3 a{ cp[0], cp[1], cp[2] }, ab = RE::NiPoint3{ cp[4], cp[5], cp[6] } - a;
					const float        tr = (x - a).Dot(ab) / std::max(ab.Dot(ab), 1e-6f), t = std::clamp(tr, 0.0f, 1.0f);
					if ((cp[3] < 0 && tr < 0) || (cp[7] < 0 && tr > 1)) continue;
					const RE::NiPoint3 dv = x - (a + ab * t);
					const float        l = dv.Length(), r = std::lerp(std::abs(cp[3]), std::abs(cp[7]), t) + (g_touch.capRest[ci] ? 0.0f : pad);
					if (l >= r || l < 1e-4f) continue;
					float clipFade = 1.0f;
					if (!g_touch.capRest[ci]) {
						// fading out as the animation's own pose clips deeper (a hard cut flicked on and off as a thrust crossed it)
						const float t0 = std::clamp((p.base - a).Dot(ab) / std::max(ab.Dot(ab), 1e-6f), 0.0f, 1.0f);
						const float d0 = std::lerp(std::abs(cp[3]), std::abs(cp[7]), t0) - (p.base - (a + ab * t0)).Length();
						clipFade = 1.0f - std::clamp(d0 / kClipDeep, 0.0f, 1.0f);
						if (clipFade <= 0.0f) continue;
					}
					float pen = (r - l) * clipFade;
					if (g_touch.capRest[ci]) {
						// the actor's own trunk: as deep as the point sits in it at rest is its own shape (the breast's root in the chest)
						const float t0 = std::clamp((p.base - a).Dot(ab) / std::max(ab.Dot(ab), 1e-6f), 0.0f, 1.0f);
						const float r0 = std::lerp(std::abs(cp[3]), std::abs(cp[7]), t0);
						pen -= std::max(r0 - (p.base - (a + ab * t0)).Length(), 0.0f);
						if (pen <= 0.0f) continue;
					}
					// the capsule's surface there moved as its ends did, spread along it
					const auto& cm = g_touch.capMove[ci];
					add(ci, pen, dv / l, RE::NiPoint3{ cm[0], cm[1], cm[2] } * (1.0f - t) + RE::NiPoint3{ cm[3], cm[4], cm[5] } * t);
					++g_trace.cap, g_trace.capPen = std::max(g_trace.capPen, pen);
				}
			}
			// the contact gives out as the part nears its reach: a grip whose fingers the animation sinks into the breast can't be
			// escaped, and pushed to the limit the breast fought the limit's pull every frame (the trace: held at 10-12 units, 1.5 deep,
			// 100-600 u/s taken out). From 70% of its reach the push fades, to none at it; what's left is the GPU's dent
			const float lim = a_mp.part < s.partBone.size() && IsBreast(s.partBone[a_mp.part]) ? kMaxReachBreast : kMaxReachOther;
			const float give = std::clamp((lim - reach) / (0.3f * lim), 0.0f, 1.0f);
			if (merged)
				for (const auto& b : bins) {
					if (b.w2 <= 1e-10f) continue;
					const float depth = b.nAcc.Length() / b.w2;
					if (depth <= 1e-5f) continue;
					const RE::NiPoint3 nw = b.nAcc * (1.0f / (depth * b.w2)), n = rt * nw;
					Hit h{ std::min(depth * kMergeRelax * give, kMaxPush), {}, 0.0f, 0.0f, 0.0f, {}, 0.0f, 0.0f, 1e9f, 0.0f, 0.0f, 0.0f, 0.0f };
					const float iw = 1.0f / b.w2;
					h.vHi = (std::clamp(b.vObs * iw, 0.0f, g_carry) + 5.0f) * give;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
						h.j[m] = (b.F[m][0] * n.x + b.F[m][1] * n.y + b.F[m][2] * n.z) * iw * a_M.scale;
						h.d += c[m] * h.j[m] * h.j[m];
					}
					RE::NiPoint3 sl = b.slip * iw;
					sl -= nw * sl.Dot(nw);
					if (const float l = sl.Length(); l > 1e-4f) {
						const RE::NiPoint3 e = rt * (sl * (1.0f / l));
						h.slip = std::min(l, kMaxPush);
						for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
							h.jt[m] = (b.F[m][0] * e.x + b.F[m][1] * e.y + b.F[m][2] * e.z) * iw * a_M.scale;
							h.dt += c[m] * h.jt[m] * h.jt[m];
						}
					}
					if (h.d > 1e-12f) hits.push_back(h);
				}
			if (hits.empty()) return 0.0f;
			float dq[Modal::kModes]{};
			for (int it = 0; it < 4; ++it)
				for (auto& h : hits) {
					float moved = 0.0f;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) moved += h.j[m] * dq[m];
					const float nl = std::max(h.lambda + (h.pen - moved) / h.d, 0.0f), dl = nl - h.lambda;
					h.lambda = nl;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) dq[m] += c[m] * h.j[m] * dl;
					if (h.dt <= 1e-12f || (g_flags & kNoFriction)) continue;
					float back = 0.0f;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) back += h.jt[m] * dq[m];
					const float tl = std::clamp(h.lambdaT + (h.slip - back) / h.dt, 0.0f, kSkinMu * h.lambda), dt = tl - h.lambdaT;
					h.lambdaT = tl;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) dq[m] += c[m] * h.jt[m] * dt;
				}
			// the push moves the flesh; it adds no velocity (pushed again every substep, a contact the modes can't resolve pumped
			// ~180 units/s a substep into them). The velocity then meets the contact inelastically: whatever carries a touching point
			// into the obstacle faster than the obstacle's own surface moves is taken out (never anything added outward; the slide is
			// left to the position pass's friction: matching it here glued the skin to a moving pelvis). Without this the flesh kept its speed into a hand, was pushed
			// back out every substep and rang
			for (std::uint32_t m = 0; m < a_mp.modes; ++m) a_st.q[m] += dq[m];
			if (merged && g_follow > 0.0f)
				for (std::uint32_t m = 0; m < a_mp.modes; ++m) a_st.qd[m] += dq[m] * (g_follow / std::max(a_h, 1e-5f));
			float qd0[Modal::kModes]{};
			const bool trace = (g_flags & kTrace) != 0;
			if (trace) std::copy_n(a_st.qd.data(), std::min<std::size_t>(a_mp.modes, a_st.qd.size()), qd0);
			for (int it = 0; it < 4; ++it)
				for (auto& h : hits) {
					if (h.lambda <= 0.0f) continue;
					float vn = h.vb;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) vn += h.j[m] * a_st.qd[m];
					if (merged) {
						// none into it, and out of it no faster than it moves
						const float target = std::clamp(vn, 0.0f, h.vHi);
						if (target == vn) continue;
						const float dm = (target - vn) / h.d;
						for (std::uint32_t m = 0; m < a_mp.modes; ++m) a_st.qd[m] += c[m] * h.j[m] * dm;
						continue;
					}
					const float nm = std::max(h.mu - vn / h.d, 0.0f), dm = nm - h.mu;
					h.mu = nm;
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) a_st.qd[m] += c[m] * h.j[m] * dm;
				}
			if (trace)
				for (const auto& p : g_touch.pts) {
					const auto*  F = a_mp.field.data() + std::size_t(p.local) * Modal::kStride;
					RE::NiPoint3 u{}, v{};
					for (std::uint32_t m = 0; m < a_mp.modes; ++m) {
						u += RE::NiPoint3{ F[m][0], F[m][1], F[m][2] } * dq[m];
						v += RE::NiPoint3{ F[m][0], F[m][1], F[m][2] } * (a_st.qd[m] - qd0[m]);
					}
					g_trace.push = std::max(g_trace.push, u.Length() * a_M.scale);
					g_trace.vel = std::max(g_trace.vel, v.Length() * a_M.scale);
				}
			return most;
		}

		void StepModes(Shape& s, RE::NiAVObject* a_root, float a_dt, std::vector<bool>& a_on, const CapList (&a_lists)[3])
		{
			++s.modalTick;
			auto* data = s.skin ? s.skin->skinData.get() : nullptr;
			if (!data || !s.skin->bones || !s.modalQ) {
				static bool told = false;
				if (!told) told = true, logger::warn("modal: {}: no skin data to take its frames from; its parts keep the springs", s.name);
				return;
			}
			const float dt = std::clamp(a_dt, 1e-4f, 0.1f);
			std::array<float, 16 * kModalQ * 4> buf{};
			const auto  now = std::chrono::steady_clock::now();
			const bool  log = now - s.modalLogged > std::chrono::seconds(2);
			const char* who = a_root && a_root->name.c_str() ? a_root->name.c_str() : "?";
			for (std::size_t k = 0; k < s.modal.size(); ++k) {
				const auto& mp = s.modal[k];
				if (mp.part >= 16 || mp.part >= s.partBone.size()) continue;
				const char* frameBone = s.partBone[mp.part].find("Breast") != std::string::npos ? "NPC Spine2 [Spn2]" : "NPC Pelvis [Pelv]";
				int         bi = -1;
				for (std::uint32_t i = 0; i < data->GetBoneCount(); ++i)
					if (s.skin->bones[i] && s.skin->bones[i]->name == frameBone) { bi = int(i); break; }
				if (bi < 0) {
					static bool told = false;
					if (!told) told = true, logger::warn("modal: {} not in {}'s skin; {} keeps the springs", frameBone, s.name, s.partBone[mp.part]);
					continue;
				}
				const RE::NiTransform M = s.skin->bones[bi]->world * data->GetBoneDataSkinToBone(bi);
				const RE::NiPoint3    c{ mp.centre[0], mp.centre[1], mp.centre[2] };
				const RE::NiPoint3    p = M * c;
				auto&                 fr = s.modalFrame[k];
				RE::NiPoint3          acc{};
				// the frame's motion as the flesh can feel it, in two parts:
				//  - the animation's own (the frame against the actor's root: the stride's bounce, the torso's sway). Frame times
				//    jitter and animations snap, and a second difference turns both into spikes of hundreds of m/s^2, so velocity
				//    and acceleration are each low-passed (6 Hz, three times the modes' ~2 Hz: what's faster barely moves them
				//    anyway), a jump faster than any body moves (15 m/s) is a snap and only moves the frame;
				//  - the actor's travel. The character controller changes speed in a frame (0 to a run's 3.5 m/s at once: ~200 m/s^2,
				//    which flattened the flesh at every start and stop), so the flesh feels the travel as a body could make it: its
				//    velocity followed at most 3 m/s^2 across the ground (walking and running starts are 1-5 m/s^2) and g up and down
				//    (a fall is real, a landing spread over a moment);
				// and the sum held to what a running torso really does (30 m/s^2, ~3 g at heel strike)
				constexpr float kTau = 1.0f / (6.2831853f * 6.0f), kSnap = 15.0f / 0.014286f, kMaxAcc = 30.0f / 0.014286f;
				constexpr float kTravelAcc = 3.0f / 0.014286f, kTravelAccZ = 9.81f / 0.014286f;
				const RE::NiPoint3 root = a_root->world.translate, pl = p - root;
				// a first frame, or a jump no body makes (a teleport): the frame moves and the flesh feels none of it. Its swing carries on
				// (zeroing it here snapped the part to rest in view)
				if (fr.fresh || (p - fr.p).Length() > 60.0f) fr.fresh = false, fr.v = {}, fr.a = {}, fr.travelV = {}, fr.travelFresh = true;
				else {
					const RE::NiPoint3 v = (pl - fr.pl) * (1.0f / dt);
					if (v.Length() > kSnap) fr.a = {};  // a snap: the frame moves, the flesh doesn't feel it
					else {
						const float        al = dt / (kTau + dt);
						const RE::NiPoint3 vf = fr.v + (v - fr.v) * al;
						const RE::NiPoint3 a = (vf - fr.v) * (1.0f / dt);
						fr.a = fr.a + (a - fr.a) * al;
						fr.v = vf;
					}
					RE::NiPoint3 travel{};
					if (const RE::NiPoint3 tv = (root - fr.root) * (1.0f / dt); tv.Length() <= kSnap) {
						if (fr.travelFresh) fr.travelV = tv, fr.travelFresh = false;  // already moving when it began: none felt
						RE::NiPoint3 dv = tv - fr.travelV;
						RE::NiPoint3 h{ dv.x, dv.y, 0.0f };
						if (const float l = h.Length(), mx = kTravelAcc * dt; l > mx) h *= mx / l;
						const float z = std::clamp(dv.z, -kTravelAccZ * dt, kTravelAccZ * dt);
						dv = { h.x, h.y, z };
						fr.travelV += dv;
						travel = dv * (1.0f / dt);
					}  // else a teleport-like jump: no travel felt
					acc = fr.a + travel;
					if (const float l = acc.Length(); l > kMaxAcc) acc *= kMaxAcc / l;
				}
				fr.p = p, fr.pl = pl, fr.root = root;
				// what the flesh feels, in m/s^2 along the skin's axes: gravity less the frame's acceleration, less the pose's own gravity
				const RE::NiPoint3 gw{ 0.0f, 0.0f, -9.81f };
				const RE::NiPoint3 fw = gw - acc * 0.014286f;
				const RE::NiMatrix3 Rt = M.rotate.Transpose();
				// a hyper part: gravity's turn is in its shapes, so its modes feel only the frame's acceleration
				const RE::NiPoint3 fs = mp.nonlinear ? Rt * (acc * -0.014286f) : Rt * fw - RE::NiPoint3{ 0.0f, 0.0f, -9.81f };
				const std::array<float, 3> f{ fs.x, fs.y, fs.z };
				// the menu's weight and damping (butt, belly): a part w times as heavy on the same tissue has the same mode shapes, each
				// 1/sqrt(w) as fast, and sags w times as far (its static correction too); exact for a linear part
				const auto& bone = s.partBone[mp.part];
				const auto& cfg = SOMBody::Config::Get();
				const bool  butt = bone.find("Butt") != std::string::npos, belly = bone == "NPC Belly", breast = bone.find("Breast") != std::string::npos;
				const float weight = mp.nonlinear ? 1.0f : std::max(butt ? cfg.buttWeight : belly ? cfg.bellyWeight : breast ? cfg.breastWeight : 1.0f, 0.05f);
				const float damp = butt ? cfg.buttDamping : belly ? cfg.bellyDamping : breast ? cfg.breastDamping : 1.0f;
				// a hyper part's shape with the pose's gravity: the pose's gravity in the skin's axes, eased over 0.1 s (the shapes are where
				// the flesh settles; the modes carry the swing on the way), then each axis's shape by its share squared (the shares sum to 1;
				// standing, -z, is the mesh itself)
				float sq[5]{};
				if (mp.nonlinear) {
					RE::NiPoint3 g = Rt * RE::NiPoint3{ 0.0f, 0.0f, -1.0f };
					if (const float l = g.Length(); l > 1e-6f) g *= 1.0f / l;
					if (fr.gFresh) fr.g = g, fr.gFresh = false;
					else fr.g = fr.g + (g - fr.g) * (dt / (0.1f + dt));
					RE::NiPoint3 gs = fr.g;
					if (const float l = gs.Length(); l > 1e-6f) gs *= 1.0f / l;
					sq[0] = gs.x > 0 ? gs.x * gs.x : 0.0f, sq[1] = gs.x < 0 ? gs.x * gs.x : 0.0f, sq[2] = gs.y > 0 ? gs.y * gs.y : 0.0f, sq[3] = gs.y < 0 ? gs.y * gs.y : 0.0f;
					sq[4] = gs.z > 0 ? gs.z * gs.z : 0.0f;
					if (log)
						logger::info("modal: {}: gravity along the skin ({:.2f}, {:.2f}, {:.2f}): shapes +x {:.2f}, -x {:.2f}, face down {:.2f}, on the back {:.2f}, upside down {:.2f}",
							s.partBone[mp.part], gs.x, gs.y, gs.z, sq[0], sq[1], sq[2], sq[3], sq[4]);
				}
				const float wScale = 1.0f / std::sqrt(weight), zeta = mp.zeta * damp;
				const auto  touched = cfg.contactModes && !fr.fresh ? Touch(s, k, fr, mp, M, data, f, weight, sq, a_lists) : 0u;
				if (log)
					logger::info("modal touch: {} {} {}: {} ({}), {} points, capsules {}/{}/{} listed, {}/{}/{} near, {} flesh, nearest {:.1f} units off, {} in",
						who, s.name, s.partBone[mp.part], cfg.contactModes ? (fr.fresh ? "fresh" : "on") : "off", g_tdbg.stop, g_tdbg.pts, g_tdbg.lists[0], g_tdbg.lists[1],
						g_tdbg.lists[2], g_tdbg.reach[0], g_tdbg.reach[1], g_tdbg.reach[2], g_tdbg.flesh, g_tdbg.nearest, g_tdbg.in);
				if (!touched) s.modalState[k].Step(mp, zeta, f, dt, wScale);
				else {
					// in contact: substeps, each the modes' step and then the contact resolved in them
					const int   sub = std::clamp(int(std::ceil(dt * 240.0f)), 2, 8);
					const float h = dt / float(sub);
					float       most = 0.0f;
					float q0[Modal::kModes]{};
					g_trace = {};
					for (int si = 0; si < sub; ++si) {
						std::copy_n(s.modalState[k].q.data(), std::min<std::size_t>(Modal::kModes, s.modalState[k].q.size()), q0);
						s.modalState[k].Step(mp, zeta, f, h, wScale);
						most = std::max(most, Project(s, mp, M, s.modalState[k], q0, sub, h, wScale));
					}
					if (log) logger::info("modal: {}: {} of its skin points in contact, {:.2f} units in at most", s.partBone[mp.part], touched, most);
				}
				// held within reach (its contact points' displacement by the modes)
				if (touched && !g_touch.pts.empty()) {
					auto&       st = s.modalState[k];
					const float lim = IsBreast(s.partBone[mp.part]) ? kMaxReachBreast : kMaxReachOther;
					float       reachNow = 0.0f;
					for (const auto& p : g_touch.pts) {
						const auto*  F = mp.field.data() + std::size_t(p.local) * Modal::kStride;
						RE::NiPoint3 u{};
						for (std::uint32_t m = 0; m < mp.modes && m < st.q.size(); ++m) u += RE::NiPoint3{ F[m][0], F[m][1], F[m][2] } * st.q[m];
						reachNow = std::max(reachNow, u.Length());
					}
					// past it, eased back (a quarter of the overshoot a frame, the speed outward stopped): scaled straight back to the limit, a
					// breast pushed to 13.8 units jumped 4 at once
					float sc = 1.0f;
					if (reachNow > lim) {
						sc = (lim + (reachNow - lim) * 0.75f) / reachNow;
						if (reachNow > lim * 1.2f) sc = std::min(sc, lim * 1.2f / reachNow);  // never more than a fifth past it (held in contact, the belly crept to 16 of its 5)
						for (std::uint32_t m = 0; m < mp.modes && m < st.q.size(); ++m) st.q[m] *= sc, st.qd[m] *= std::min(sc, 0.5f);
						if (log) logger::info("modal: {}: held to its reach ({:.1f} units out, {:.1f} at most)", s.partBone[mp.part], reachNow, lim);
					}
					if ((g_flags & kTrace) && IsBreast(s.partBone[mp.part]))
						logger::info("trace f{} {}: {} sub, caps {} (deepest {:.2f}), flesh {} (deepest {:.2f}), pushed {:.2f} units, speed {:.0f} u/s, reach {:.1f}{}",
							g_frame, s.partBone[mp.part], int(std::clamp(std::ceil(dt * 240.0f), 2.0f, 8.0f)), g_trace.cap, g_trace.capPen, g_trace.flesh,
							g_trace.fleshPen, g_trace.push, g_trace.vel, reachNow, sc < 1.0f ? " (eased back)" : "");
				}
				// its skin as it ends the step, for the shape's other parts (flesh on flesh)
				if (cfg.contactModes && !fr.fresh && !g_touch.pts.empty()) {
					const bool cont = fr.surfTick + 1 == s.modalTick && fr.surfX.size() == g_touch.pts.size();
					const auto np = g_touch.pts.size();
					fr.surfBase.resize(np), fr.surfN.resize(np), fr.surfMove.resize(np);
					std::vector<RE::NiPoint3> xs(np);
					const auto& st = s.modalState[k];
					for (std::size_t i = 0; i < np; ++i) {
						const auto&  p = g_touch.pts[i];
						const auto*  F = mp.field.data() + std::size_t(p.local) * Modal::kStride;
						RE::NiPoint3 u{};
						for (std::uint32_t m = 0; m < mp.modes && m < st.q.size(); ++m) u += RE::NiPoint3{ F[m][0], F[m][1], F[m][2] } * st.q[m];
						xs[i] = p.base + M.rotate * u * M.scale;
						RE::NiPoint3 mv = cont ? xs[i] - fr.surfX[i] : RE::NiPoint3{};
						if (mv.Length() > kSnapPt) mv = {};
						fr.surfMove[i] = mv, fr.surfBase[i] = p.base, fr.surfN[i] = p.n;
					}
					fr.surfX = std::move(xs), fr.surfTick = s.modalTick;
				}
				float* o = buf.data() + mp.part * kModalQ * 4;
				for (int r = 0; r < 3; ++r) {
					for (int cc = 0; cc < 3; ++cc) o[r * 4 + cc] = M.rotate.entry[r][cc] * M.scale;
					o[r * 4 + 3] = f[r] * weight;
				}
				for (std::uint32_t md = 0; md < Modal::kModes; ++md) o[12 + md] = md < mp.modes ? s.modalState[k].q[md] : 0.0f;
				if (mp.nonlinear)
					for (int i = 0; i < 5; ++i) o[28 + i] = sq[i];
				a_on[mp.part] = true;
				if (log) {
					float most = 0.0f;
					for (std::uint32_t md = 0; md < mp.modes; ++md) most = std::max(most, std::abs(s.modalState[k].q[md]) * std::sqrt(mp.P[md][0] * mp.P[md][0] + mp.P[md][1] * mp.P[md][1] + mp.P[md][2] * mp.P[md][2]));
					logger::info("modal: {} feels ({:.2f}, {:.2f}, {:.2f}) m/s^2 beyond its pose's gravity, frame accel {:.2f} m/s^2; largest mode {:.4f} kg m",
						s.partBone[mp.part], f[0], f[1], f[2], acc.Length() * 0.014286f, most);
				}
			}
			if (log) s.modalLogged = now;
			D3D11_MAPPED_SUBRESOURCE m{};
			if (SUCCEEDED(Context()->Map(s.modalQ, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
				std::memcpy(m.pData, buf.data(), sizeof(buf));
				Context()->Unmap(s.modalQ, 0);
			}
		}

		void MakeCage(Shape& s, const Cage::Result& r)
		{
			if (r.flesh.size() == s.count && r.fleshWords.size() > 3 && !s.fleshVView) {
				MakeStructured(r.flesh, s.fleshV, s.fleshVView);
				if (s.fleshV) Util::SetResourceName(s.fleshV, "SoftBody::Flesh vertices");
				D3D11_BUFFER_DESC      fd{ static_cast<UINT>(r.fleshWords.size() * 4), D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
				D3D11_SUBRESOURCE_DATA init{ r.fleshWords.data(), 0, 0 };
				if (SUCCEEDED(Device()->CreateBuffer(&fd, &init, &s.fleshW)) && s.fleshW) {
					Util::SetResourceName(s.fleshW, "SoftBody::Flesh neighbours");
					D3D11_SHADER_RESOURCE_VIEW_DESC v{};
					v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
					v.BufferEx = { 0, static_cast<UINT>(r.fleshWords.size()), D3D11_BUFFEREX_SRV_FLAG_RAW };
					Device()->CreateShaderResourceView(s.fleshW, &v, &s.fleshWView);
				}
				s.fleshRegions = std::min<std::uint32_t>(r.fleshWords[1], 8);
				s.regionShape = r.regionShape;
				for (std::size_t g = 0; g * 2 < r.regionShape.size(); ++g)
					logger::info("softbody: flesh region {} stands out {:.2f} units", g, r.regionShape[g * 2][3]);
				if (!s.fleshWView) Drop(s.fleshVView), Drop(s.fleshV);
			}
			// the skin points of each part, at most kContactPts of them spread evenly through it
			constexpr std::size_t kContactPts = 192;
			s.contactPts.assign(r.parts.size(), {});
			for (std::size_t pi = 0; pi < r.parts.size(); ++pi) {
				const auto&                pt = r.parts[pi];
				std::vector<std::uint32_t> skin;
				for (std::uint32_t k = 0; k < pt.points; ++k)
					if (pt.firstPoint + k < r.points.size() && r.points[pt.firstPoint + k][3] < 0.02f) skin.push_back(k);
				const std::size_t step = std::max<std::size_t>(1, (skin.size() + kContactPts - 1) / kContactPts);
				// the part's middle (all its points): a skin point faces away from it
				double mid[3]{};
				std::uint32_t cnt = 0;
				for (std::uint32_t k = 0; k < pt.points; ++k)
					if (pt.firstPoint + k < r.points.size()) {
						for (int i = 0; i < 3; ++i) mid[i] += r.points[pt.firstPoint + k][i];
						++cnt;
					}
				for (auto& m : mid) m /= std::max(cnt, 1u);
				for (std::size_t j = 0; j < skin.size(); j += step) {
					const auto     g = pt.firstPoint + skin[j];
					Shape::ContactPt c{ skin[j] };
					for (int i = 0; i < 4; ++i) c.b[i] = r.pointBones[g][i], c.w[i] = r.pointWeights[g][i];
					for (int i = 0; i < 3; ++i) c.rest[i] = r.points[g][i];
					float nl = 0.0f;
					for (int i = 0; i < 3; ++i) c.n[i] = float(r.points[g][i] - mid[i]), nl += c.n[i] * c.n[i];
					nl = std::sqrt(nl);
					for (int i = 0; i < 3; ++i) c.n[i] = nl > 1e-6f ? c.n[i] / nl : 0.0f;
					s.contactPts[pi].push_back(c);
				}
			}
			// each part's points' mean distance to their nearest, halved (at most 2 units)
			s.contactPad.assign(s.contactPts.size(), 0.0f);
			for (std::size_t pi = 0; pi < s.contactPts.size(); ++pi) {
				const auto& cs = s.contactPts[pi];
				if (cs.size() < 2) continue;
				double sum = 0.0;
				for (std::size_t a = 0; a < cs.size(); ++a) {
					float best = 1e9f;
					for (std::size_t b = 0; b < cs.size(); ++b) {
						if (a == b) continue;
						const float dx = cs[a].rest[0] - cs[b].rest[0], dy = cs[a].rest[1] - cs[b].rest[1], dz = cs[a].rest[2] - cs[b].rest[2];
						best = std::min(best, dx * dx + dy * dy + dz * dz);
					}
					sum += std::sqrt(best);
				}
				s.contactPad[pi] = std::min(float(sum / double(cs.size())) * 0.5f, 2.0f);
				logger::info("modal contact: part {}: {} points, {:.2f} units apart", pi, cs.size(), s.contactPad[pi] * 2.0f);
			}
			s.cageIn.reset();
			Drop(s.staging);
			WeldRing(s, r);
			MakeStructured(r.points, s.cagePts, s.cagePtsView);
			MakeStructured(r.embed, s.cageEmbed, s.cageEmbedView);
			for (auto& [name, op] : r.opening)
				if (name.empty() && op.size() == std::size_t(s.count) * 3) MakeStructured(op, s.openC, s.openCView);
			if (std::ranges::any_of(r.grids, [](auto& g) { return g[1] != 0; })) {  // a lattice to ride smoothly, or a canal's middle line
				const std::vector<std::uint32_t> pts = r.gridPts.empty() ? std::vector<std::uint32_t>{ ~0u } : r.gridPts;
				MakeStructured(r.grids, s.cageGrid, s.cageGridView), MakeStructured(pts, s.cageGridPts, s.cageGridPtsView);
			}
			struct PSkin
			{
				std::uint32_t i[4];
				float         w[4];
			};
			std::vector<PSkin> ps(r.points.size());
			for (std::size_t k = 0; k < ps.size(); ++k)
				for (int j = 0; j < 4; ++j) ps[k].i[j] = r.pointBones[k][j], ps[k].w[j] = r.pointWeights[k][j];
			MakeStructured(ps, s.cageSkin, s.cageSkinView);
			s.cagePoints = static_cast<std::uint32_t>(r.points.size());
			s.lean = r.points.empty();  // the plain skin solver's build: no lattice, only the opening's map and the welds
			if (s.lean) {
				logger::info("softbody: {}: no lattice (plain skin solver), the opening's map only", s.name);
				return;
			}
			D3D11_BUFFER_DESC wd{ s.cagePoints * 16, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
			Device()->CreateBuffer(&wd, nullptr, &s.cageWorld);
			if (s.cageWorld) Device()->CreateUnorderedAccessView(s.cageWorld, nullptr, &s.cageWorldView);
			std::vector<std::uint32_t> nb;
			nb.reserve(r.nbrs.size() * 20);
			for (auto& a : r.nbrs) nb.insert(nb.end(), a.begin(), a.end());
			MakeStructured(nb, s.cageNbr, s.cageNbrView);
			{
				const auto                 np = static_cast<std::uint32_t>(r.points.size());
				std::vector<std::uint32_t> cnt(np + 1, 0);
				for (auto& t : r.tets)
					for (auto c : t)
						if (c < np) ++cnt[c + 1];
				for (std::uint32_t k = 0; k < np; ++k) cnt[k + 1] += cnt[k];
				std::vector<std::uint32_t> csr(np + 1 + cnt[np]);
				for (std::uint32_t k = 0; k <= np; ++k) csr[k] = cnt[k] + np + 1;
				std::vector<std::uint32_t> at(cnt.begin(), cnt.end() - 1);
				for (std::uint32_t t = 0; t < r.tets.size(); ++t)
					for (auto c : r.tets[t])
						if (c < np) csr[np + 1 + at[c]++] = t;
				MakeStructured(r.tets, s.cageTet, s.cageTetView);
				MakeStructured(csr, s.cagePtTet, s.cagePtTetView);
				s.cageTets = static_cast<std::uint32_t>(r.tets.size());
				Drop(s.tetCorrView), Drop(s.tetCorr);
				if (s.cageTets) {
					D3D11_BUFFER_DESC td{ s.cageTets * 64, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
					Device()->CreateBuffer(&td, nullptr, &s.tetCorr);
					if (s.tetCorr) Device()->CreateUnorderedAccessView(s.tetCorr, nullptr, &s.tetCorrView);
				}
				std::vector<std::uint32_t>                ptPart(np, 0);
				std::vector<std::array<std::uint32_t, 4>> table;
				std::uint32_t                             belly = 0xFFFF;  // the part a canal's lost volume goes to
				for (std::uint32_t pi = 0; pi < r.parts.size(); ++pi)
					if (r.parts[pi].name == "belly") belly = pi;
				for (std::uint32_t pi = 0; pi < r.parts.size(); ++pi) {
					const auto& pt = r.parts[pi];
					for (std::uint32_t k = pt.firstPoint; k < pt.firstPoint + pt.points && k < np; ++k) ptPart[k] = pi;
					table.push_back({ pt.firstPoint, pt.points, std::bit_cast<std::uint32_t>(pt.area / static_cast<float>(std::max(pt.vertices, 1u))), pt.surround ? 0xFFFF0000u | belly : pt.basePt });
				}
				MakeStructured(ptPart, s.cagePtPart, s.cagePtPartView);
				s.popPart.resize(np);
				for (std::uint32_t k = 0; k < np; ++k) s.popPart[k] = r.parts[ptPart[k]].name;
				MakeStructured(table, s.cageParts, s.cagePartsView);
				s.partBone.clear();
				s.partName.clear();
				for (const auto& pt : r.parts) s.partName.push_back(pt.name);
				s.xpbd.Build(r, ptPart);
				for (const auto& pt : r.parts)
					s.partBone.push_back(pt.name == "L breast" ? "L Breast01" : pt.name == "R breast" ? "R Breast01" : pt.name == "L butt" ? "NPC L Butt" : pt.name == "R butt" ? "NPC R Butt" : pt.name == "belly" ? "NPC Belly" : "");
				if (!table.empty()) {
					D3D11_BUFFER_DESC d{ static_cast<UINT>(table.size() * 32), D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4 };
					Device()->CreateBuffer(&d, nullptr, &s.cageSums);
					if (s.cageSums) Device()->CreateUnorderedAccessView(s.cageSums, nullptr, &s.cageSumsView);
					const std::vector<std::int32_t> gas(table.size() * 4, 0);
					D3D11_BUFFER_DESC               gd{ static_cast<UINT>(table.size() * 16), D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4 };
					D3D11_SUBRESOURCE_DATA          gi{ gas.data(), 0, 0 };
					Device()->CreateBuffer(&gd, &gi, &s.cageGas);
					if (s.cageGas) Device()->CreateUnorderedAccessView(s.cageGas, nullptr, &s.cageGasView);
				}
			}
			D3D11_BUFFER_DESC      sd{ s.cagePoints * 64, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
			std::vector<float>     zero(s.cagePoints * 16, 0.0f);  // w 0: not yet placed
			D3D11_SUBRESOURCE_DATA zi{ zero.data(), 0, 0 };
			Device()->CreateBuffer(&sd, &zi, &s.cageState);
			if (s.cageState) Device()->CreateUnorderedAccessView(s.cageState, nullptr, &s.cageStateView);
		}

		// a_cage: the actor's last cage build, reused (no readback, no rebuild) for a body of the same vertex count
		// the genital shapes ride the body's pelvis cage: their own embedding, the body's solved offsets
		void ShareCage(SwapState& a_sw, const Cage::Result& r)
		{
			Shape* body = nullptr;
			for (auto& s : a_sw.shapes)
				if ((s.cagePoints && s.cageWorldView) || s.lean) body = &s;  // lean: a body with no lattice still hands on the opening and the weld
			for (auto& s : a_sw.shapes) {
				if (&s == body) continue;
				Drop(s.staging);
				if (!body || s.cageEmbed) continue;
				for (auto& [name, em] : r.extraEmbed) {
					if (name != s.name || em.size() != s.count) continue;
					MakeStructured(em, s.cageEmbed, s.cageEmbedView);
					for (auto& [on, op] : r.opening)
						if (on == s.name && op.size() >= std::size_t(s.count) * 3) {
							MakeStructured(op, s.openC, s.openCView), MakeCut(s, op);
							if (!body->followOf && body->count) {  // the weld the other way: each body seam vertex to its vagina vertex
								std::vector<std::uint32_t> fol(body->count, 0u);
								unsigned                   n = 0;
								for (std::uint32_t v = 0; v < s.count; ++v)
									if (const auto wv = std::bit_cast<std::uint32_t>(op[std::size_t(v) * 3 + 2][3]); (wv & 0xFFFFF) && (wv & 0xFFFFF) - 1 < body->count)
										fol[(wv & 0xFFFFF) - 1] = (v + 1) | (s.stride << 20), ++n;
								for (auto& [fn, fl] : r.follow)  // and the body's seam vertices no weld picked
									if (fn == s.name)
										for (auto [bv, sv] : fl)
											if (bv < body->count && sv < s.count && !fol[bv]) fol[bv] = (sv + 1) | (s.stride << 20), ++n;
								// the follow faded into the body over kFollowRings rings: each body vertex near the seam takes its nearest seam
								// vertex's vagina vertex at a falling share (bits 27-31: 31 - share * 31; the seam itself 0, all of it). Followed
								// all or nothing, the seam stepped against the body skin beside it (a lip between the thigh and the labia majora)
								if (s.stride < 128) {
									constexpr int              kFollowRings = 8;  // wide enough to carry the outer lips out with the vagina's rim (at 3 they stayed under it)
									std::vector<int>           hop(body->count, -1);
									std::vector<std::uint32_t> front;
									for (std::uint32_t v = 0; v < body->count; ++v)
										if (fol[v]) hop[v] = 0, front.push_back(v);
									std::vector<std::vector<std::uint32_t>> nb(body->count);
									for (std::size_t t = 0; t + 2 < body->tris.size(); t += 3)
										for (int a = 0; a < 3; ++a) {
											const std::uint32_t x = body->tris[t + a], y = body->tris[t + (a + 1) % 3];
											if (x < body->count && y < body->count) nb[x].push_back(y), nb[y].push_back(x);
										}
									for (int ring = 1; ring <= kFollowRings && !front.empty(); ++ring) {
										std::vector<std::uint32_t> next;
										const float                share = 0.5f + 0.5f * std::cos(3.14159265f * float(ring) / float(kFollowRings + 1));  // eased in and out: a straight fall stepped at each ring
										const std::uint32_t        q = 31u - std::uint32_t(std::lround(share * 31.0f));
										for (auto v : front)
											for (auto w : nb[v])
												if (hop[w] < 0) hop[w] = ring, fol[w] = (fol[v] & 0x7FFFFFFu) | (q << 27), next.push_back(w);
										front.swap(next);
									}
								}
								D3D11_BUFFER_DESC      fd{ body->count * 4, D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
								D3D11_SUBRESOURCE_DATA init{ fol.data(), 0, 0 };
								if (SUCCEEDED(Device()->CreateBuffer(&fd, &init, &body->followOf)) && body->followOf) {
									Util::SetResourceName(body->followOf, "SoftBody::Seam follow");
									D3D11_SHADER_RESOURCE_VIEW_DESC r{};
									r.Format = DXGI_FORMAT_R32_TYPELESS, r.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
									r.BufferEx = { 0, body->count, D3D11_BUFFEREX_SRV_FLAG_RAW };
									Device()->CreateShaderResourceView(body->followOf, &r, &body->followOfView);
								}
								logger::info("softbody: {} seam: {} body vertices follow it", s.name, n);
							}
							if (!s.followOf) {  // the vagina's side: its seam vertices grouped by body vertex (6 to 1 round the opening), moved as one
								std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> grp;
								for (std::uint32_t v = 0; v < s.count; ++v)
									if (const auto wv = std::bit_cast<std::uint32_t>(op[std::size_t(v) * 3 + 2][3]); wv & 0xFFFFF) grp[wv & 0xFFFFF].push_back(v);
								std::vector<std::uint32_t> tab(s.count, 0u), list;
								for (auto& [b, vs] : grp) {
									if (vs.size() < 2) continue;
									const auto start = static_cast<std::uint32_t>(list.size()), cnt = static_cast<std::uint32_t>(std::min<std::size_t>(vs.size(), 255));
									for (std::uint32_t q = 0; q < cnt; ++q) list.push_back(vs[q]);
									for (std::uint32_t q = 0; q < cnt; ++q) tab[vs[q]] = start | (cnt << 24);
								}
								tab.insert(tab.end(), list.begin(), list.end());
								// the rim: the vagina's own opening (its bones' slides, the mouth's stretch, the grip) eased out toward the seam over
								// kRimRings rings, so its edge stays flush with the body beside it (opened right up to the seam, it lifted over the outer lips)
								{
									constexpr int      kRimRings = 4;
									std::vector<int>   hop(s.count, -1);
									std::vector<std::uint32_t> front;
									for (std::uint32_t v = 0; v < s.count; ++v)
										if (std::bit_cast<std::uint32_t>(op[std::size_t(v) * 3 + 2][3]) & 0xFFFFF) hop[v] = 0, front.push_back(v);
									std::vector<std::vector<std::uint32_t>> nb(s.count);
									for (std::size_t t = 0; t + 2 < s.tris.size(); t += 3)
										for (int a = 0; a < 3; ++a) {
											const std::uint32_t x = s.tris[t + a], y = s.tris[t + (a + 1) % 3];
											if (x < s.count && y < s.count) nb[x].push_back(y), nb[y].push_back(x);
										}
									for (int ring = 1; ring < kRimRings && !front.empty(); ++ring) {
										std::vector<std::uint32_t> next;
										for (auto v : front)
											for (auto w : nb[v])
												if (hop[w] < 0) hop[w] = ring, next.push_back(w);
										front.swap(next);
									}
									for (std::uint32_t v = 0; v < s.count; ++v) {
										const float sh = hop[v] < 0 ? 1.0f : 0.5f - 0.5f * std::cos(3.14159265f * float(hop[v]) / float(kRimRings));
										tab.push_back(std::uint32_t(std::lround(sh * 255.0f)));
									}
								}
								D3D11_BUFFER_DESC      fd{ static_cast<UINT>(tab.size() * 4), D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS, 0 };
								D3D11_SUBRESOURCE_DATA init{ tab.data(), 0, 0 };
								if (SUCCEEDED(Device()->CreateBuffer(&fd, &init, &s.followOf)) && s.followOf) {
									Util::SetResourceName(s.followOf, "SoftBody::Seam groups");
									D3D11_SHADER_RESOURCE_VIEW_DESC r{};
									r.Format = DXGI_FORMAT_R32_TYPELESS, r.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
									r.BufferEx = { 0, static_cast<UINT>(tab.size()), D3D11_BUFFEREX_SRV_FLAG_RAW };
									Device()->CreateShaderResourceView(s.followOf, &r, &s.followOfView);
								}
								logger::info("softbody: {} seam: {} vertices in groups sharing a body vertex", s.name, list.size());
							}
						}
					if ((s.cageWorldView = body->cageWorldView)) s.cageWorldView->AddRef();
					// the body's cage as the per-vertex pass reads it (parts, canal lines, neighbours): read only here. Its state and its passes stay
					// the body's (a rider has no cageState, which keeps the cage's own passes off it)
					const auto share = [](ID3D11ShaderResourceView*& a_to, ID3D11ShaderResourceView* a_from) { if (!a_to && a_from) a_to = a_from, a_from->AddRef(); };
					share(s.cagePtsView, body->cagePtsView), share(s.cageSkinView, body->cageSkinView), share(s.cageNbrView, body->cageNbrView);
					share(s.cageTetView, body->cageTetView), share(s.cagePtTetView, body->cagePtTetView), share(s.cagePtPartView, body->cagePtPartView);
					share(s.cagePartsView, body->cagePartsView), share(s.cageGridView, body->cageGridView), share(s.cageGridPtsView, body->cageGridPtsView);
					share(s.weldDrawn, body->drawnSRV), share(s.weldBase, body->baseView);
					s.cagePoints = 0;  // the cage passes are the body's
					body->split = true;
					logger::info("softbody: {} shares the body's pelvis cage", s.name);
				}
			}
		}

		void Start(SwapState& g_swap, RE::Actor* a_actor, const std::shared_ptr<const Cage::Result>& a_cage = {}, std::uint32_t a_cageCount = 0, const std::shared_ptr<const std::vector<Modal::Part>>& a_modes = {})
		{
			auto* dev = Device();
			auto  found = FindShapes(a_actor);
			g_swap.actor = a_actor->CreateRefHandle();  // kept while its body is away (unloaded, being rebuilt), taken up when back
			if (!dev || found.empty() || !EnsureShader(dev)) return;
			bool reused = false;
			for (auto& f : found) {
				if (!f.slot->vertexBuffer) continue;
				Shape s;
				if (!StartShape(dev, f, s)) continue;
				if (a_cage && s.cageIn && s.count == a_cageCount) {
					MakeCage(s, *a_cage);
					if (a_modes) MakeModes(s, *a_cage, *a_modes);
					reused = true;
					logger::info("softbody: {} reuses its cage ({} points)", s.name, s.cagePoints);
				} else if (a_cage && s.cageIn)
					logger::info("softbody: {} came back with {} vertices (its cage was built for {}): building a new one", s.name, s.count, a_cageCount);
				g_swap.shapes.push_back(std::move(s));
			}
			// only a reused cage is shared: a body of another vertex count (another mesh came in) builds its own, from the readbacks ShareCage would drop
			if (a_cage && reused) ShareCage(g_swap, *a_cage);
		}

		// Better Deformation's per-bone DQS strengths (its SKSE/Plugins/BetterDeformation.json), read once; empty
		// without it (plain linear skinning)
		// jiggle: how soft the flesh on a bone is (0 none, 1 the softest), by its name. The tissue depth scales it per vertex
		float Softness(std::string_view n) { return Cage::Softness(n); }

		const std::unordered_map<std::string, float>& DqsStrengths()
		{
			static const auto table = [] {
				std::unordered_map<std::string, float> out;
				if (!GetModuleHandleW(L"BetterDeformation.dll")) return out;
				try {
					std::ifstream f("Data/SKSE/Plugins/BetterDeformation.json");
					const auto    j = nlohmann::json::parse(f, nullptr, true, true);
					if (!j.value("enabled", true)) return out;
					for (auto& [k, v] : j.value("boneStrengths", nlohmann::json::object()).items())
						if (v.is_number()) out[k] = std::clamp(v.get<float>(), 0.0f, 1.0f);
				} catch (const std::exception& e) {
					logger::warn("softbody: couldn't read BetterDeformation.json: {}", e.what());
				}
				logger::info("softbody: {} Better Deformation DQS bone strengths", out.size());
				return out;
			}();
			return table;
		}

		// the breasts' rigid cores (XPBD only): each breast's core is a rigid body solved with its flesh (XPBD.hlsl), on a ball joint at
		// its Breast01, its turn kept in the chest's frame (Spine2). Here: that frame and the pivot for the solver, and the core's state
		// as read back for the statistics
		// the parts with a rigid core: its cage name, its frame's bone, its pivot bone (none: its base), its cone cap (degrees), its spring (x the menu's)
		struct CorePart
		{
			const char* part;
			const char* frame;
			const char* pivot;
			float       maxSwing;
			float       springX;
		};
		// the butt and belly roll less and come back quicker than a breast: they sit on the body rather than hang from it
		constexpr CorePart kCoreParts[5]{ { "L breast", "NPC Spine2 [Spn2]", "L Breast01", 170.0f, 1.0f }, { "R breast", "NPC Spine2 [Spn2]", "R Breast01", 170.0f, 1.0f },
			{ "L butt", "NPC Pelvis [Pelv]", nullptr, 40.0f, 1.5f }, { "R butt", "NPC Pelvis [Pelv]", nullptr, 40.0f, 1.5f }, { "belly", "NPC Pelvis [Pelv]", nullptr, 30.0f, 1.5f } };

		void StepSwing(Shape& s)
		{
			auto*      data = s.skin ? s.skin->skinData.get() : nullptr;
			const auto bone = [&](const char* a_name) -> RE::NiAVObject* {
				for (std::uint32_t i = 0; data && s.skin->bones && i < data->GetBoneCount(); ++i)
					if (s.skin->bones[i] && s.skin->bones[i]->name == a_name) return s.skin->bones[i];
				return nullptr;
			};
			for (int side = 0; side < 5; ++side) {
				const auto& cp = kCoreParts[side];
				auto&      w = s.swing[side];
				const auto pi = std::find(s.partName.begin(), s.partName.end(), cp.part) - s.partName.begin();
				auto*      chest = bone(cp.frame);
				auto*      b01 = cp.pivot ? bone(cp.pivot) : chest;
				if (!(SOMBody::Config::Get().xpbd && chest && b01 && pi < static_cast<std::ptrdiff_t>(SOMBody::Xpbd::kMaxParts) && pi < static_cast<std::ptrdiff_t>(s.partName.size()))) {
					w = Shape::Swing{};
					continue;
				}
				for (int i = 0; i < 3; ++i)
					for (int j = 0; j < 3; ++j) w.world[i][j] = chest->world.rotate.entry[i][j];
				const auto& p = b01->world.translate;
				w.pivot[0] = p.x, w.pivot[1] = p.y, w.pivot[2] = p.z;
				w.on = true;
				if (const auto& cs = s.xpbd.Cores()[pi]; side < 2 && s.xpbdWas && cs.valid)
					SOMBody::Xpbd::NoteSwing(side, cs.angle, cs.cone, cs.touched);
			}
		}

		// this frame's skin-to-world bone matrices for the shape, as 3 rows each (the game's own skinning: the bone's
		// world transform times its skin-to-bone)
		// gravity on a bone's flesh, units/s^2 (the shader's kFleshGravity before the bones carried it)
		constexpr float kJigGravity = 420.0f;

		// how big a bone's flesh is, against the body it was tuned on (3BA as shipped: each breast stands out 4.15 units from its rim,
		// each buttock 3.97, the belly 1.08). Bigger: slower (stiffness grows with size, mass with its cube: the frequency as 1/size),
		// further, and rolling about its base instead of sliding. Its region (Cage's order), or -1
		int JigRegion(std::string_view a_bone)
		{
			const bool l = a_bone.find("L ") != std::string_view::npos, r = a_bone.find("R ") != std::string_view::npos;
			if (a_bone.find("Breast") != std::string_view::npos) return l ? 0 : r ? 1 : -1;
			if (a_bone.find("Butt") != std::string_view::npos) return l ? 2 : r ? 3 : -1;
			if (a_bone.find("Belly") != std::string_view::npos) return 4;
			return -1;
		}
		float JigSize(const Shape& s, int g)
		{
			static constexpr float kRef[5]{ 4.15f, 4.15f, 3.97f, 3.97f, 1.08f };
			if (g < 0 || std::size_t(g) * 2 >= s.regionShape.size() || s.regionShape[g * 2][3] <= 0.0f) return 1.0f;
			return std::clamp(s.regionShape[g * 2][3] / kRef[g], 0.4f, 2.5f);
		}

		// the teardrop's rest shape and slit weights, from the rider's readback (only a rider with both Pussy02 bones)
		void TearTake(Shape& o, const std::uint8_t* bytes)
		{
			auto& T = o.tear;
			T = {};
			static constexpr const char* kSlit[4]{ "L Pussy02", "R Pussy02", "VaginaB1", "Clitoral1" };
			for (std::size_t b = 0; b < o.boneNames.size(); ++b) {
				for (int j = 0; j < 4; ++j)
					if (o.boneNames[b].find(kSlit[j]) != std::string::npos) T.k[j] = int(b);
				if (o.boneNames[b].find("Pelvis") != std::string::npos) T.pelvis = int(b);
			}
			if (T.k[0] < 0 || T.k[1] < 0 || T.pelvis < 0 || o.skinAt + 12 > o.stride) return;
			T.rest.resize(o.count), T.w.resize(o.count);
			for (std::uint32_t i = 0; i < o.count; ++i) {
				const std::uint8_t* v = bytes + std::size_t(i) * o.stride;
				std::memcpy(&T.rest[i], v, 12);
				std::uint16_t h[4];
				std::uint8_t  b[4];
				std::memcpy(h, v + o.skinAt, 8), std::memcpy(b, v + o.skinAt + 8, 4);
				T.w[i] = {};
				for (int q = 0; q < 4; ++q)
					for (int j = 0; j < 4; ++j)
						if (T.k[j] >= 0 && b[q] == T.k[j]) T.w[i][j] += DirectX::PackedVector::XMConvertHalfToFloat(h[q]);
			}
			logger::info("softbody: {} opens by its bones ({} vertices)", o.name, o.count);
		}

		// the teardrop fit: the slit bones slid (Pussy02 across, front-back and up; VaginaB1 and Clitoral1 front-back and up) so the
		// exterior the shafts reach sits on their surface, the rest held where it was. Linear in the slides, so a few least-squares steps
		// (the targets move as it opens). Then each bone follows its fitted slide on a stiff, critically damped spring
		void TearFit(const Shape& s, const float* ca, const float* cb, std::uint32_t k0, std::uint32_t k1, float dt)
		{
			auto&      T = s.tear;
			auto*      data = s.skin->skinData.get();
			const auto pb = s.palette[T.pelvis];
			if (!data || pb >= data->GetBoneCount() || !s.skin->boneWorldTransforms || !s.skin->boneWorldTransforms[pb]) return;
			// kLipsRest: the outer lips' resting gap; a shaft narrower than it is the mouth's alone (the bones don't move)
			static constexpr float kGap = 0.05f, kKeep = 0.05f, kReg = 0.5f, kReach = 1.5f, kMax = 6.0f, kLipsRest = 0.8f;
			const RE::NiTransform inv = (*s.skin->boneWorldTransforms[pb] * data->GetBoneDataSkinToBone(pb)).Invert();
			struct Cap { RE::NiPoint3 a, b; float ra, rb; };
			std::vector<Cap> caps;
			for (std::uint32_t c = k0; c < k1 && c < 96; ++c) {
				const float* A = ca + c * 4;
				const float* B = cb + c * 4;
				caps.push_back({ inv * RE::NiPoint3{ A[0], A[1], A[2] }, inv * RE::NiPoint3{ B[0], B[1], B[2] }, std::max(std::abs(A[3]) * inv.scale - kLipsRest, 0.0f), std::max(std::abs(B[3]) * inv.scale - kLipsRest, 0.0f) });
			}
			// the free slides: (bone, axis)
			static constexpr int kP[10][2]{ { 0, 0 }, { 0, 1 }, { 0, 2 }, { 1, 0 }, { 1, 1 }, { 1, 2 }, { 2, 1 }, { 2, 2 }, { 3, 1 }, { 3, 2 } };
			auto at = [](RE::NiPoint3& p, int ax) -> float& { return ax == 0 ? p.x : ax == 1 ? p.y : p.z; };
			int used = 0, inside = 0;
			if (caps.empty())
				for (auto& g : T.goal) g = {};
			else
				for (int step = 0; step < 4; ++step) {
					double A[10][11]{};
					for (std::size_t i = 0; i < T.rest.size(); ++i) {
						const auto& W = T.w[i];
						if (W[0] + W[1] + W[2] + W[3] <= 0.02f) continue;
						RE::NiPoint3 x = T.rest[i];
						for (int j = 0; j < 4; ++j) x += T.goal[j] * W[j];
						float        best = 1e9f;
						RE::NiPoint3 tgt = x;
						for (const auto& c : caps) {
							const RE::NiPoint3 ab = c.b - c.a;
							const float        t = std::clamp((x - c.a).Dot(ab) / std::max(ab.Dot(ab), 1e-9f), 0.0f, 1.0f);
							const RE::NiPoint3 q = c.a + ab * t, dv = x - q;
							const float        r = c.ra + (c.rb - c.ra) * t + kGap, dl = std::max(dv.Length(), 1e-6f);
							if (dl - r < best) best = dl - r, tgt = q + dv * (r / dl);
						}
						if (best >= kReach) continue;
						++used, inside += best < 0;
						const float  wt = best < 0 ? 1.0f : kKeep;
						RE::NiPoint3 d = tgt - x;
						for (int p = 0; p < 10; ++p) {
							const float wp = W[kP[p][0]];
							if (wp <= 0) continue;
							A[p][10] += wt * wp * at(d, kP[p][1]);
							for (int q = 0; q < 10; ++q)
								if (kP[q][1] == kP[p][1]) A[p][q] += wt * wp * W[kP[q][0]];
						}
					}
					for (int p = 0; p < 10; ++p) A[p][p] += kReg, A[p][10] -= kReg * at(T.goal[kP[p][0]], kP[p][1]);
					for (int c = 0; c < 10; ++c) {  // Gauss-Jordan, partial pivoting (the matrix is SPD: reg keeps it so)
						int piv = c;
						for (int r = c + 1; r < 10; ++r)
							if (std::abs(A[r][c]) > std::abs(A[piv][c])) piv = r;
						for (int q = 0; q < 11; ++q) std::swap(A[c][q], A[piv][q]);
						if (std::abs(A[c][c]) < 1e-12) continue;
						for (int r = 0; r < 10; ++r) {
							if (r == c) continue;
							const double f = A[r][c] / A[c][c];
							for (int q = c; q < 11; ++q) A[r][q] -= f * A[c][q];
						}
					}
					for (int p = 0; p < 10; ++p)
						if (std::abs(A[p][p]) > 1e-12) at(T.goal[kP[p][0]], kP[p][1]) += float(A[p][10] / A[p][p]);
					for (auto& g : T.goal)
						if (const float l = g.Length(); l > kMax) g *= kMax / l;
				}
			// a stiff spring (12 Hz, critically damped): the opening keeps up with a stroke but doesn't snap from frame to frame
			const float w = 6.2831853f * 12.0f;
			const int   ns = 4;
			const float h = dt / ns;
			for (int j = 0; j < 4; ++j)
				for (int i = 0; i < ns; ++i) {  // implicit: stable at any frame time (a long frame, alt-tab, a capture)
					T.v[j] = (T.v[j] + (T.goal[j] - T.m[j]) * (w * w * h)) * (1.0f / (1.0f + 2 * w * h + w * w * h * h));
					T.m[j] += T.v[j] * h;
				}
			bool bad = false;
			for (int j = 0; j < 4; ++j)
				if (!std::isfinite(T.m[j].x + T.m[j].y + T.m[j].z + T.v[j].x + T.v[j].y + T.v[j].z + T.goal[j].x + T.goal[j].y + T.goal[j].z)) T.m[j] = T.v[j] = T.goal[j] = {}, bad = true;
			static std::uint64_t logAt = 0;
			if (g_frame - logAt >= 120) {
				logAt = g_frame;
				logger::info("softbody teardrop: {} shaft capsules ({}..{}), {} vertices fitted ({} inside), dt {:.3f}{}, slides {:.2f} {:.2f} {:.2f} {:.2f}, goals {:.2f} {:.2f} {:.2f} {:.2f}", caps.size(), k0, k1, used / 4, inside / 4, dt, bad ? " RESET" : "",
					T.m[0].Length(), T.m[1].Length(), T.m[2].Length(), T.m[3].Length(), T.goal[0].Length(), T.goal[1].Length(), T.goal[2].Length(), T.goal[3].Length());
			}
		}

		void UploadBones(ID3D11DeviceContext* ctx, const Shape& s, const float* ca = nullptr, const float* cb = nullptr, std::uint32_t k0 = 0, std::uint32_t k1 = 0)
		{
			D3D11_MAPPED_SUBRESOURCE m{};
			if (FAILED(ctx->Map(s.bones, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return;
			auto*       rows = static_cast<float*>(m.pData);
			auto*       data = s.skin->skinData.get();
			const auto  n = data ? data->GetBoneCount() : 0u;
			if (s.jig.size() != s.palette.size()) s.jig.assign(s.palette.size(), {});
			// the game's frame time (what the bones advanced by), not the wall clock between two draws: paused, nothing moves
			const float jdt = globals::game::deltaTime ? std::clamp(*globals::game::deltaTime, 0.0f, 0.05f) : 0.0f;
			// the flesh solver's carrier: the swing is these bones', spread over the skin by its painted weights; then they hold the
			// pose's gravity too (the skin's own share of it is off there)
			const bool  carrier = s.fleshV != nullptr;
			// jiggle: each soft bone's flesh as a mass on a damped spring (world space). A chain (3BA's Breast01-03) is springs in a row: each
			// link driven by where its parent's mass is, so the root sways heavy and slow, the tip (the nipple) lighter and quicker on top of it
			if (jdt > 0 && s.skin->bones) {
				const auto np = s.palette.size();
				std::vector<int> link(np, 0), parentK(np, -1);
				for (std::size_t k = 0; k < np; ++k) {
					auto* bone = s.palette[k] < n ? s.skin->bones[s.palette[k]] : nullptr;
					if (!bone) continue;
					for (const char* kw : { "Breast", "Butt", "Belly" })
						if (std::string_view(bone->name.c_str()).find(kw) != std::string_view::npos) {
							for (std::size_t o = 0; o < np; ++o)
								if (s.palette[o] < n && s.skin->bones[s.palette[o]] == bone->parent) parentK[k] = int(o);
							break;
						}
				}
				for (std::size_t k = 0; k < np; ++k)  // links counted in the skinned chain only (XPMSE's unskinned breast bones above it are skipped)
					for (int q = parentK[k], g = 0; q >= 0 && g < 8; q = parentK[q], ++g) ++link[k];
				for (int d = 0; d < 9; ++d)
					for (std::size_t k = 0; k < np; ++k) {
						if (link[k] != d) continue;
						auto* bone = s.palette[k] < n ? s.skin->bones[s.palette[k]] : nullptr;
						auto& j = s.jig[k];
						const float soft = bone ? Softness(bone->name.c_str()) : 0.0f;
						const RE::NiPoint3 up = parentK[k] >= 0 ? s.jig[parentK[k]].tot : RE::NiPoint3{};
						if (!bone || soft <= 0.05f) { j.tot = up; continue; }
						const RE::NiPoint3 bp = bone->world.translate + up;
						const RE::NiPoint3 bv = (bp - j.last) * (1.0f / jdt);
						if (!j.on || (bp - j.last).Length() > 30.0f) j = { {}, {}, bp, bv, up, true };
						else {
							// tuned against bare-breast data (tools/softbody-sim/bone_springs.py; Scurr et al. 2010, Tasker et al. 2012: the nipple
							// moves about as much as the trunk, or less): the breast as one mass at 3.5 Hz, damped 0.4, its links stiffer (the
							// nipple rides it, adding little). 2.6 Hz damped 0.15, each link swinging on its parent, swung 25 cm on 14 of trunk
							const int   rg = carrier ? JigRegion(bone->name.c_str()) : -1;
							const float size = rg >= 0 ? JigSize(s, rg) : 1.0f, ss = std::sqrt(size);
							// by size as 1/sqrt(size): stiffness grows with the area holding it, mass with its volume. As 1/size a large breast
							// fell to 1.8 Hz, beside a brisk motion's 2.5, and swung 14 cm where the data says about 10 (tools/softbody-sim/
							// breast_roles.py, on zeroed, near-default and large presets)
							float w = 6.2831853f * (8.0f - 4.5f * soft) * (1.0f + 1.0f * std::min(d, 2)) / ss, z = 0.7f - 0.3f * soft, reach = ss * (1.0f + 5.0f * soft) / (1.0f + std::min(d, 2));
							// a breast's three bones each its own part, as 3BA weights them: Breast01 the base and the chest wall (a third of its
							// skin flat chest) tied to the ribs; Breast02 the bulk, the breast's mass; Breast03 the front to the nipple, riding
							// the mass with a lag of its own, its room growing as size^2 over the reach (a flat chest's front anchored on the
							// mass, a large one's lagging and rolling)
							if ((rg == 0 || rg == 1) && d == 0) w = 6.2831853f * 8.0f, z = 0.6f, reach = 0.6f;
							else if ((rg == 0 || rg == 1) && d == 1) w = 6.2831853f * 3.5f / ss, z = 0.4f, reach = 3.0f * ss;
							else if (rg == 0 || rg == 1) w = 6.2831853f * 7.0f / ss, z = 0.4f, reach = 0.5f * size;
							j.vel -= bv - j.lastV;  // the driver's change of speed: the mass keeps going
							// where it hangs: the mesh holds standing's sag along the skin's own down; turned (bent over, lying), gravity pulls
							// another way, and the mass settles by the difference. On a chain's first link only: the rest hang from it
							RE::NiPoint3 hang{};
							if (carrier && d == 0 && data && s.skin->boneWorldTransforms && s.skin->boneWorldTransforms[s.palette[k]]) {
								const RE::NiMatrix3 turn = (*s.skin->boneWorldTransforms[s.palette[k]] * data->GetBoneDataSkinToBone(s.palette[k])).rotate;
								const RE::NiPoint3  down{ 0.0f, 0.0f, -1.0f };
								hang = (down - turn * down) * (kJigGravity / (w * w));
							}
							const int   ns = 4;
							const float h = jdt / ns;
							for (int i = 0; i < ns; ++i) {
								j.vel += ((hang - j.off) * (w * w) - j.vel * (2 * z * w)) * h;
								j.off += j.vel * h;
							}
							// its reach: a soft limit (past half of it eased in, and the speed along it by the same slope), not a wall it hit and bounced off
							if (const float l = j.off.Length(), cap = reach, k = 0.5f * cap; l > k && l > 1e-6f) {
								const RE::NiPoint3 o = j.off * (1.0f / l);
								j.off = o * (k + k * std::tanh((l - k) / k));
								const float ta = std::min((l - k) / k, 1.0f);
								j.vel -= o * (j.vel.Dot(o) * ta * ta);
							}
							j.last = bp, j.lastV = bv, j.tot = up + j.off;
						}
					}
			}
			// debug 256: the opening by bones off (the slit bones at their pose)
			const bool tear = !s.tear.rest.empty() && ca && cb && !(g_dbg & 256);
			if (tear && jdt > 0) TearFit(s, ca, cb, k0, k1, jdt);
			if (!s.tear.rest.empty()) {
				for (int j = 0; j < 4; ++j) {
					const auto d = tear ? s.tear.m[j] : RE::NiPoint3{};
					g_dbgData.slide[j][0] = d.x, g_dbgData.slide[j][1] = d.y, g_dbgData.slide[j][2] = d.z;
					g_dbgData.k[j] = tear && s.tear.k[j] >= 0 ? std::uint32_t(s.tear.k[j]) : ~0u;
				}
				WriteDbg(ctx);
			}
			for (std::size_t k = 0; k < s.palette.size(); ++k, rows += 16) {
				const auto b = s.palette[k];
				std::fill(rows, rows + 16, 0.0f);
				std::fill(static_cast<float*>(m.pData) + s.palette.size() * 16 + k * 12, static_cast<float*>(m.pData) + s.palette.size() * 16 + k * 12 + 12, 0.0f);
				if (b >= n || !s.skin->boneWorldTransforms || !s.skin->boneWorldTransforms[b]) continue;
				if (s.skin->bones && s.skin->bones[b]) {
					const std::string_view bn = s.skin->bones[b]->name.c_str();
					for (const char* a : { "UpperArm", "Forearm", "ForeTwist", "Hand", "Finger", "Clavicle" })
						if (bn.find(a) != std::string_view::npos) rows[12] = 1.0f;
					if (auto it = DqsStrengths().find(std::string(bn)); it != DqsStrengths().end()) rows[13] = it->second;
				}
				RE::NiTransform t = *s.skin->boneWorldTransforms[b] * data->GetBoneDataSkinToBone(b);
				if (tear)
					for (int j = 0; j < 4; ++j)
						if (s.tear.k[j] == int(k)) t.translate += t.rotate * s.tear.m[j] * t.scale;  // its slide, skin space to world
				for (int r = 0; r < 3; ++r) {
					rows[r * 4 + 0] = t.rotate.entry[r][0] * t.scale;
					rows[r * 4 + 1] = t.rotate.entry[r][1] * t.scale;
					rows[r * 4 + 2] = t.rotate.entry[r][2] * t.scale;
					rows[r * 4 + 3] = r == 0 ? t.translate.x : r == 1 ? t.translate.y : t.translate.z;
				}
				// jiggle: the bone as a segment in the skin's space (its origin to its farthest child's), and how soft the flesh on it is.
				// A vertex's distance to its bones' segments is its tissue depth: the shape (BodySlide, RaceMenu) sets how much it moves
				auto* seg = static_cast<float*>(m.pData) + s.palette.size() * 16 + k * 12;
				if (s.skin->bones && s.skin->bones[b]) {
					auto*                 bone = s.skin->bones[b];
					const RE::NiTransform inv = t.Invert();
					RE::NiPoint3          a = inv * bone->world.translate;
					RE::NiPoint3          e = a;
					float                 far_ = 0;
					// a chain that ends in the flesh (breast, butt, belly): its last bones sit just under the skin (Breast03 behind the nipple),
					// so the depth is measured from where the chain leaves the body (its first bone), as a point
					bool                  inFlesh = false;
					for (const char* kw : { "Breast", "Butt", "Belly" })
						if (std::string_view(bone->name.c_str()).find(kw) != std::string_view::npos) {
							RE::NiAVObject* root = bone;
							while (root->parent && std::string_view(root->parent->name.c_str()).find(kw) != std::string_view::npos) root = root->parent;
							a = e = inv * root->world.translate, inFlesh = true;
							break;
						}
					if (auto* nn = inFlesh ? nullptr : bone->AsNode())
						for (auto& c : nn->GetChildren())
							if (c && c->AsNode()) {
								const RE::NiPoint3 q = inv * c->world.translate;
								if (const float d = (q - a).Length(); d > far_ && d < 60.0f) far_ = d, e = q;
							}
					const float soft = Softness(bone->name.c_str());
					seg[0] = a.x, seg[1] = a.y, seg[2] = a.z, seg[3] = soft;
					seg[4] = e.x, seg[5] = e.y, seg[6] = e.z, seg[7] = 0;
					if (carrier) seg[4] = seg[5] = seg[6] = seg[7] = 0;  // the carrier's rows: (pivot, softness), (turn, roll), (move, 0)
					if (soft > 0.05f) {
						const RE::NiPoint3 lo = inv.rotate * s.jig[k].tot * (inv.scale * soft);
						seg[8] = lo.x, seg[9] = lo.y, seg[10] = lo.z;
						// a breast, buttock, belly: its swing as a turn about its base (the base stays on the body, the front rolls), as much
						// as it stands out (a flat one slides: no lever to roll on); what it moves toward or away from the body stays a move
						if (const int g = carrier ? JigRegion(bone->name.c_str()) : -1; g >= 0 && std::size_t(g) * 2 + 1 < s.regionShape.size() && s.regionShape[g * 2][3] > 0.0f) {
							const auto& B = s.regionShape[g * 2];
							const auto& N = s.regionShape[g * 2 + 1];
							const RE::NiPoint3 nn{ N[0], N[1], N[2] };
							const float        h = B[3], roll = std::clamp((JigSize(s, g) - 0.5f) / 0.5f, 0.0f, 1.0f);
							const RE::NiPoint3 lr = nn * lo.Dot(nn), lt = lo - lr, turn = nn.Cross(lt) * (roll / h), mv = lr + lt * (1.0f - roll);
							seg[0] = B[0], seg[1] = B[1], seg[2] = B[2];
							seg[4] = turn.x, seg[5] = turn.y, seg[6] = turn.z, seg[7] = roll;
							seg[8] = mv.x, seg[9] = mv.y, seg[10] = mv.z;
						}
					}
				}
			}
			ctx->Unmap(s.bones, 0);
		}
	}

	namespace
	{
		std::atomic<bool> g_active = false;  // anyone held (the draw hook's quick test)
		std::mutex                     g_cagedLock;
		std::unordered_set<RE::FormID> g_caged;  // actors whose body has a built cage (asked from the animation threads)

		// what pushes the soft body, as capsules (a, b; a.w the radius): the actor's own hands, and in an OStim scene
		// each partner's hands, arms, legs, pelvis, chest, head and genitals (if they have the bones)
		struct Capsules
		{
			std::uint32_t n{ 0 }, pad[3]{};
			float         a[96][4]{}, b[96][4]{};
			float         sway[16][4]{};  // per cage part (16 at most: the shader's table): how far the part's mass has slid from the pose (the spring's result)
			float         swayR[48][4]{};  // and its roll: three rows per part, each with that row's coordinate of the pivot in w
			float         drag[4]{};       // per shaft (in the order they're listed): how far the skin it grips is carried along it, + toward its tip
			void addAt(const RE::NiPoint3& p, const RE::NiPoint3& q, float ra, float rb)
			{
				if (n >= 96) return;
				a[n][0] = p.x, a[n][1] = p.y, a[n][2] = p.z, a[n][3] = ra;
				b[n][0] = q.x, b[n][1] = q.y, b[n][2] = q.z, b[n][3] = rb;
				++n;
			}
			// a_r at the first bone, a_r2 (default the same) at the second; both scaled with the bone (SOS/TNG sizes)
			void add(RE::NiAVObject* a_root, const char* a_from, const char* a_to, float a_r, float a_r2 = -1)
			{
				if (n >= 96 || !a_root) return;
				auto* x = a_root->GetObjectByName(a_from);
				if (!x) return;
				auto* y = a_to ? a_root->GetObjectByName(a_to) : nullptr;
				const auto& p = x->world.translate;
				const auto& q = y ? y->world.translate : p;
				const float sa = x->world.scale, sb = y ? y->world.scale : sa;
				a[n][0] = p.x, a[n][1] = p.y, a[n][2] = p.z, a[n][3] = a_r * sa;
				b[n][0] = q.x, b[n][1] = q.y, b[n][2] = q.z, b[n][3] = (a_r2 < 0 ? a_r : a_r2) * sb;
				++n;
			}
		};
		// a hand: the palm as two capsules from the wrist to the index and little finger knuckles, each finger (and the
		// thumb) as its two segments and a round tip, so a squeeze presses in where the fingers are
		void AddHand(Capsules& c, RE::NiAVObject* a_root, char a_side)
		{
			auto bone = [&](int f, int j) { return std::format("NPC {} Finger{}{} [{}F{}{}]", a_side, f, j, a_side, f, j); };
			const auto hand = std::format("NPC {} Hand [{}Hnd]", a_side, a_side);
			c.add(a_root, hand.c_str(), bone(1, 0).c_str(), 1.5f, 1.0f);
			c.add(a_root, hand.c_str(), bone(4, 0).c_str(), 1.5f, 0.9f);
			for (int f = 0; f < 5; ++f) {
				const float r = f == 0 ? 0.75f : f == 4 ? 0.55f : 0.65f;
				const auto  b0 = bone(f, 0), b1 = bone(f, 1), b2 = bone(f, 2);
				c.add(a_root, b0.c_str(), b1.c_str(), r, r * 0.9f);
				c.add(a_root, b1.c_str(), b2.c_str(), r * 0.9f, r * 0.8f);
				c.add(a_root, b2.c_str(), nullptr, r * 0.8f);
			}
		}

		// a partner's shaft as it is drawn: whether a genital mesh is on show at all (none under clothes, none on a body without one), and how thick it
		// is at each of its six bones, measured off the mesh itself. Looked at about once a second, on the CPU, from the skin partition's own copy of the
		// vertices (nothing comes back from the GPU)
		constexpr const char* kGen[]{ "NPC Genitals01 [Gen01]", "NPC Genitals02 [Gen02]", "NPC Genitals03 [Gen03]", "NPC Genitals04 [Gen04]",
			"NPC Genitals05 [Gen05]", "NPC Genitals06 [Gen06]" };
		struct Shaft
		{
			RE::FormID      actor{ 0 };
			RE::NiAVObject* root{ nullptr };
			std::uint64_t   at{ 0 };
			bool            drawn{ false }, fitted{ false };
			float           r[6]{ 1.8f, 1.8f, 1.8f, 1.8f, 1.8f, 1.3f };  // at each bone, in the bone's own units (its scale applied on use)
			float           off[6][3]{};  // where the mesh's middle runs at each bone, off the bone (sideways only), in the bone's own frame and units
			float           tip{ 0.0f };   // how far the mesh's end reaches past the last bone, along the last segment, in its units
			std::uint32_t   verts{ 0 };
			std::vector<RE::NiPoint3> pts;  // its vertices as drawn, kept only while a capture runs
		};
		std::vector<Shaft> g_shafts;
		std::uint64_t      g_capStart = 0, g_capUntil = 0;  // the capture's frames (diagnostics, see the capture below)

		float Half(std::uint16_t h)
		{
			const std::uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
			if (e == 0) return (s ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(m), -24);
			if (e == 31) return std::numeric_limits<float>::quiet_NaN();
			return std::bit_cast<float>(s | ((e + 112) << 23) | (m << 13));
		}

		bool ShownFrom(RE::NiAVObject* a_obj, RE::NiAVObject* a_root)
		{
			for (auto* o = a_obj; o; o = o->parent) {
				if (o->GetAppCulled()) return false;
				if (o == a_root) return true;
			}
			return false;  // no longer under the actor
		}

		// one mesh: its vertices that the shaft bones carry (half or more of their weight), skinned to where they are now, and fitted. False if it has none
		bool FitShaftMesh(RE::BSGeometry* a_geo, RE::NiAVObject* a_root, Shaft& a_out)
		{
			auto* skin = a_geo->GetGeometryRuntimeData().skinInstance.get();
			auto* data = skin ? skin->skinData.get() : nullptr;
			auto* partition = skin ? skin->skinPartition.get() : nullptr;
			if (!data || !partition || partition->numPartitions == 0 || !skin->bones) return false;
			const std::uint32_t nb = data->GetBoneCount();
			std::vector<int>    genOf(nb, -1);
			bool                any = false;
			for (std::uint32_t k = 0; k < nb; ++k) {
				auto* bone = skin->bones[k];
				const char* nm = bone ? bone->name.c_str() : nullptr;
				if (!nm) continue;
				for (int g = 0; g < 6; ++g)
					if (std::strcmp(nm, kGen[g]) == 0) genOf[k] = g, any = true;
			}
			if (!any) return false;
			auto& part0 = partition->partitions[0];
			if (!part0.buffData || !part0.buffData->rawVertexData) return false;
			auto          desc = part0.buffData->vertexDesc;
			std::uint64_t bits = 0;
			std::memcpy(&bits, &desc, sizeof(bits));
			const auto stride = static_cast<std::uint32_t>(bits & 0xF) * 4;
			if (stride == 0 || !desc.HasFlag(RE::BSGraphics::Vertex::VF_SKINNED)) return false;
			std::uint32_t posSize = stride;
			for (int a = RE::BSGraphics::Vertex::VA_TEXCOORD0; a < RE::BSGraphics::Vertex::VA_COUNT; ++a)
				if (desc.HasFlag(static_cast<RE::BSGraphics::Vertex::Flags>(1 << a)))
					if (const auto off = desc.GetAttributeOffset(static_cast<RE::BSGraphics::Vertex::Attribute>(a)); off > 0) posSize = std::min(posSize, off);
			const auto  skinAt = desc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_SKINNING);
			const auto  count = partition->vertexCount;
			const auto* raw = part0.buffData->rawVertexData;
			if (count == 0 || skinAt + 12 > stride) return false;
			// which partition each vertex is drawn in: its bone indices may be that partition's palette
			std::vector<std::int32_t> partOf(count, -1);
			for (std::uint32_t p = 0; p < partition->numPartitions; ++p) {
				const auto& pt = partition->partitions[p];
				if (!pt.triList) continue;
				for (std::uint32_t t = 0; t < pt.triangles * 3u; ++t)
					if (const auto v = pt.triList[t]; v < count && partOf[v] < 0) partOf[v] = static_cast<std::int32_t>(p);
			}
			std::vector<RE::NiTransform> mats(nb);
			std::vector<bool>            valid(nb, false);
			for (std::uint32_t k = 0; k < nb; ++k)
				if (auto* bone = skin->bones[k]) mats[k] = bone->world * data->GetBoneDataSkinToBone(k), valid[k] = true;
			auto vertex = [&](std::uint32_t v, RE::NiPoint3& p, float (&w)[4], std::uint8_t (&ix)[4]) {
				const std::uint8_t* vx = raw + static_cast<std::size_t>(v) * stride;
				if (posSize >= 16) {
					float f[3];
					std::memcpy(f, vx, sizeof(f));
					p = { f[0], f[1], f[2] };
				} else {
					std::uint16_t h[3];
					std::memcpy(h, vx, sizeof(h));
					p = { Half(h[0]), Half(h[1]), Half(h[2]) };
				}
				std::uint16_t hw[4];
				std::memcpy(hw, vx + skinAt, sizeof(hw));
				std::memcpy(ix, vx + skinAt + 8, 4);
				float sum = 0;
				for (int k = 0; k < 4; ++k) w[k] = std::isfinite(Half(hw[k])) ? std::max(Half(hw[k]), 0.0f) : 0.0f, sum += w[k];
				if (sum > 1e-5f)
					for (auto& x : w) x /= sum;
			};
			auto boneOf = [&](std::uint32_t v, std::uint8_t i, bool palette) -> std::int32_t {
				std::uint32_t idx = i;
				if (palette) {
					if (partOf[v] < 0) return -1;
					const auto& pt = partition->partitions[partOf[v]];
					if (idx >= pt.numBones || !pt.bones) return -1;
					idx = pt.bones[idx];
				}
				return idx < nb && valid[idx] ? static_cast<std::int32_t>(idx) : -1;
			};
			// palette or direct indices: the one that puts single-bone vertices nearer their bone
			double ePal = 0, eDir = 0;
			for (std::uint32_t v = 0, n = 0; v < count && n < 2000; v += 3) {
				RE::NiPoint3 p;
				float        w[4];
				std::uint8_t ix[4];
				vertex(v, p, w, ix);
				const int d = static_cast<int>(std::max_element(w, w + 4) - w);
				if (w[d] < 0.95f) continue;
				const auto bp = boneOf(v, ix[d], true), bd = boneOf(v, ix[d], false);
				if (bp < 0 || bd < 0) continue;
				ePal += (mats[bp] * p).GetDistance(skin->bones[bp]->world.translate), eDir += (mats[bd] * p).GetDistance(skin->bones[bd]->world.translate), ++n;
			}
			const bool palette = ePal <= eDir;
			RE::NiPoint3 joint[6];
			float        scale[6];
			for (int g = 0; g < 6; ++g) {
				auto* b = a_root->GetObjectByName(kGen[g]);
				if (!b) return false;
				joint[g] = b->world.translate, scale[g] = std::max(b->world.scale, 0.05f);
			}
			// the shaft's vertices where they're drawn now (skinned on the CPU)
			std::vector<RE::NiPoint3> pts;
			pts.reserve(count);
			for (std::uint32_t v = 0; v < count; ++v) {
				RE::NiPoint3 p;
				float        w[4];
				std::uint8_t ix[4];
				vertex(v, p, w, ix);
				float        onShaft = 0;
				RE::NiPoint3 world{};
				float        wt = 0;
				for (int k = 0; k < 4; ++k) {
					if (w[k] <= 0) continue;
					const auto b = boneOf(v, ix[k], palette);
					if (b < 0) continue;
					if (genOf[b] >= 0) onShaft += w[k];
					world += (mats[b] * p) * w[k], wt += w[k];
				}
				if (onShaft < 0.5f || wt < 0.5f) continue;
				pts.push_back(world * (1.0f / wt));
			}
			if (g_frame < g_capUntil) a_out.pts = pts;
			// each vertex to the nearest segment of the line through the joints; by where along the shaft it falls (shared between the two joints
			// of its segment): the sides' middle (first pass, the line moved onto it sideways) and their distance from it (second pass). The bones
			// needn't run down the mesh's middle; the round end past the last bone is measured too
			const RE::NiPoint3 bone[6]{ joint[0], joint[1], joint[2], joint[3], joint[4], joint[5] };
			double        sum[6]{}, wsum[6]{};
			RE::NiPoint3  mid[6]{};
			float         reach = 0;
			std::uint32_t used = 0;
			for (int pass = 0; pass < 2; ++pass) {
				std::fill_n(sum, 6, 0.0), std::fill_n(wsum, 6, 0.0), used = 0;
				for (auto& m : mid) m = {};
				for (const auto& world : pts) {
					int   best = -1;
					float bestD = 1e30f, bestT = 0;
					for (int g = 0; g < 5; ++g) {
						const auto  ab = joint[g + 1] - joint[g];
						const float ll = ab.SqrLength();
						if (ll < 1e-6f) continue;
						const float tr = (world - joint[g]).Dot(ab) / ll, t = std::clamp(tr, 0.0f, 1.0f);
						const float d = world.GetDistance(joint[g] + ab * t);
						if (d < bestD) bestD = d, best = g, bestT = tr;
					}
					if (best < 0 || bestT < -0.25f || (best < 4 && bestT > 1.25f)) continue;  // round the base or past a joint: not the side of the shaft
					if (best == 4 && bestT > 1.0f) {  // the tip's cap: how far it reaches
						if (pass == 1) {
							const auto ab = joint[5] - joint[4];
							reach = std::max(reach, (world - joint[5]).Dot(ab) / std::max(ab.Length(), 1e-4f));
						}
						continue;
					}
					const float t = std::clamp(bestT, 0.0f, 1.0f);
					if (pass == 0) mid[best] += world * (1 - t), mid[best + 1] += world * t;
					sum[best] += bestD * (1 - t), wsum[best] += 1 - t;
					sum[best + 1] += bestD * t, wsum[best + 1] += t;
					++used;
				}
				if (used < 30) return false;
				if (pass == 0)  // the line onto the sides' middle, sideways only (along the shaft the shares are lopsided at the ends)
					for (int j = 0; j < 6; ++j) {
						if (wsum[j] <= 2.0) continue;
						const auto ax = joint[std::min(j + 1, 5)] - joint[std::max(j - 1, 0)];
						const float la = ax.Length();
						if (la < 1e-4f) continue;
						const auto u = ax / la;
						auto       d = mid[j] / static_cast<float>(wsum[j]) - bone[j];
						d -= u * d.Dot(u);
						if (d.Length() < 2.0f * scale[j]) joint[j] = bone[j] + d;
					}
			}
			a_out.verts = used;
			for (int g = 0; g < 6; ++g) {
				auto* b = a_root->GetObjectByName(kGen[g]);
				const auto l = b->world.rotate.Transpose() * (joint[g] - bone[g]) / scale[g];
				a_out.off[g][0] = l.x, a_out.off[g][1] = l.y, a_out.off[g][2] = l.z;
			}
			a_out.tip = reach / scale[5];
			for (int j = 0; j < 6; ++j) {
				const float rw = wsum[j] > 2.0 ? static_cast<float>(sum[j] / wsum[j]) : -1.0f;
				if (rw > 0) a_out.r[j] = std::clamp(rw / scale[j], 0.4f, 5.0f);
			}
			// a joint with too few vertices near it: its neighbours' (the base where the body hides it, the very tip)
			for (int j = 0; j < 6; ++j)
				if (wsum[j] <= 2.0) a_out.r[j] = j > 0 && wsum[j - 1] > 2.0 ? a_out.r[j - 1] * (j == 5 ? 0.75f : 1.0f) : j < 5 && wsum[j + 1] > 2.0 ? a_out.r[j + 1] : a_out.r[j];
			a_out.fitted = true;
			return true;
		}

		void ScanShaft(RE::NiAVObject* a_root, Shaft* a_out)
		{
			std::vector<RE::BSGeometry*> shown;
			RE::BSVisit::TraverseScenegraphGeometries(a_root, [&](RE::BSGeometry* a_geo) {
				const char* nm = a_geo->name.c_str();
				if (a_geo->GetGeometryRuntimeData().skinInstance && !(nm && (std::strstr(nm, "[Ovl") || std::strstr(nm, "[SOvl"))) && ShownFrom(a_geo, a_root)) shown.push_back(a_geo);
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			Shaft best = *a_out;
			best.drawn = false, best.verts = 0;
			for (auto* g : shown) {
				Shaft s = *a_out;
				if (FitShaftMesh(g, a_root, s) && s.verts > best.verts) best = s, best.drawn = true;
			}
			if (!best.drawn) std::copy_n(Shaft{}.r, 6, best.r), std::memset(best.off, 0, sizeof(best.off)), best.tip = 0.0f, best.fitted = false;
			*a_out = best;
		}

		// the walk can race the game attaching and detaching nodes (equipping, SMP): a failed one keeps last time's answer
		bool ScanShaftGuarded(RE::NiAVObject* a_root, Shaft* a_out)
		{
			__try {
				ScanShaft(a_root, a_out);
				return true;
			} __except (EXCEPTION_EXECUTE_HANDLER) {
				return false;
			}
		}

		const Shaft& ShaftOf(RE::Actor* a_actor, RE::NiAVObject* a_root)
		{
			auto it = std::ranges::find(g_shafts, a_actor->GetFormID(), &Shaft::actor);
			if (it == g_shafts.end()) g_shafts.push_back({ a_actor->GetFormID() }), it = g_shafts.end() - 1;
			const bool cap = g_frame >= g_capStart && g_frame < g_capUntil;
			if (it->root != a_root || g_frame - it->at >= 60 || it->at == 0 || (cap && it->at != g_frame)) {
				const Shaft before = *it;
				it->root = a_root, it->at = std::max<std::uint64_t>(g_frame, 1);
				if (!a_root || !ScanShaftGuarded(a_root, &*it)) {
					if (!a_root) it->drawn = false;
				} else if (before.drawn != it->drawn || (it->drawn && std::abs(before.r[2] - it->r[2]) > 0.1f))
					logger::info("softbody: {:08X} shaft {} ({} verts) radius {:.2f} {:.2f} {:.2f} {:.2f} {:.2f} {:.2f}, its middle off the bones by up to {:.2f}, its end {:.2f} past the last{}", a_actor->GetFormID(), it->drawn ? "drawn" : "not drawn", it->verts,
						it->r[0], it->r[1], it->r[2], it->r[3], it->r[4], it->r[5],
						[&] { float m = 0; for (auto& o : it->off) m = std::max(m, std::sqrt(o[0] * o[0] + o[1] * o[1] + o[2] * o[2])); return m; }(), it->tip,
						it->drawn && !it->fitted ? " (default)" : "");
			}
			// the capture: his shaft's vertices this frame, beside her shapes (C:/OCM/capture/seq/shaft_<actor>/fNNNN.bin: count, then x y z each)
			if (cap && it->at == g_frame && it->drawn && !it->pts.empty()) {
				const auto     dir = std::filesystem::path("C:/OCM/capture/seq") / std::format("shaft_{:08X}", a_actor->GetFormID());
				std::error_code ec;
				std::filesystem::create_directories(dir, ec);
				if (std::ofstream f(dir / std::format("f{:04}.bin", g_frame - g_capStart), std::ios::binary); f) {
					const auto n = static_cast<std::uint32_t>(it->pts.size());
					f.write(reinterpret_cast<const char*>(&n), 4);
					for (const auto& q : it->pts) f.write(reinterpret_cast<const char*>(&q.x), 12);
				}
			}
			if (!cap) it->pts.clear(), it->pts.shrink_to_fit();
			return *it;
		}

		// a partner's limbs and trunk as capsules fitted to their body mesh: each one's line moved onto the middle of the flesh its bones carry and
		// as thick as its shallow way (inside the skin: a contact a hair late beats one that starts before the skin meets), the hips and chest as
		// two side by side (wide, not deep: one round capsule wide enough stuck out in front of the groin). Measured once per
		// body (a new 3D, a new skin partition, an OBody preset), the skinning on the render thread and the fit on a worker; until then, and for
		// a body with too little of a limb, the old hand-picked sizes on the bones
		struct LimbSpec
		{
			const char* a;
			const char* b;
			float       ra, rb;
			const char* bones[3];  // which of the mesh's bones (a vertex's heaviest) are this limb's flesh
			bool        split;     // two side by side
			bool        thin;      // goes with the thin capsules (presses along a part's way in)
		};
		constexpr LimbSpec kLimbs[]{
			{ "NPC L Thigh [LThg]", "NPC L Calf [LClf]", 5.5f, 3.5f, { "L Thigh", "L FrontThigh", "L RearThigh" }, false, false },
			{ "NPC R Thigh [RThg]", "NPC R Calf [RClf]", 5.5f, 3.5f, { "R Thigh", "R FrontThigh", "R RearThigh" }, false, false },
			{ "NPC L Calf [LClf]", "NPC L Foot [Lft ]", 3.3f, 2.2f, { "L Calf", "L RearCalf", nullptr }, false, false },
			{ "NPC R Calf [RClf]", "NPC R Foot [Rft ]", 3.3f, 2.2f, { "R Calf", "R RearCalf", nullptr }, false, false },
			{ "NPC Pelvis [Pelv]", "NPC Spine [Spn0]", 6.5f, 6.5f, { "Pelvis", "Spine [Spn0]", "Butt" }, true, false },
			{ "NPC Spine1 [Spn1]", "NPC Spine2 [Spn2]", 7.0f, 7.0f, { "Spine1", "Spine2", nullptr }, true, false },
			{ "NPC L UpperArm [LUar]", "NPC L Forearm [LLar]", 2.8f, 2.3f, { "L UpperArm", nullptr, nullptr }, false, false },
			{ "NPC R UpperArm [RUar]", "NPC R Forearm [RLar]", 2.8f, 2.3f, { "R UpperArm", nullptr, nullptr }, false, false },
			{ "NPC L Forearm [LLar]", "NPC L Hand [LHnd]", 2.2f, 2.2f, { "L Forearm", nullptr, nullptr }, false, true },
			{ "NPC R Forearm [RLar]", "NPC R Hand [RHnd]", 2.2f, 2.2f, { "R Forearm", nullptr, nullptr }, false, true },
		};
		constexpr int kLimbCount = static_cast<int>(std::size(kLimbs));

		struct LimbFit
		{
			bool  ok{ false };
			int   n{ 1 };                      // 1, or 2 side by side
			float off[2][2][3]{};             // per capsule, per end: where its line runs, off that end's bone (its own frame and units)
			float r[2][2]{};                  // per capsule, per end, in that end's bone's units
		};
		struct BodyFit
		{
			RE::FormID      actor{ 0 };
			RE::NiAVObject* root{ nullptr };
			const void*     part{ nullptr };  // the skin partition it was measured from
			bool            pending{ false }, done{ false };
			std::uint64_t   at{ 0 };
			LimbFit         limb[kLimbCount];
		};
		std::mutex           g_fitLock;
		std::vector<BodyFit> g_fits;  // under g_fitLock (a worker writes the results)

		bool HasToken(const char* a_name, const char* a_token)
		{
			if (!a_name || !a_token) return false;
			const std::string_view n(a_name), t(a_token);
			return std::search(n.begin(), n.end(), t.begin(), t.end(), [](char x, char y) { return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y)); }) != n.end();
		}

		struct SkinPt { RE::NiPoint3 p, n; };  // a vertex and its outward normal

		LimbFit FitLimb(const std::vector<RE::NiPoint3>& a_pts, const std::vector<SkinPt>& a_all, const RE::NiPoint3 (&a_j)[2], const RE::NiMatrix3 (&a_rot)[2], const float (&a_sc)[2], const LimbSpec& a_spec)
		{
			// the flesh's cross-section round the joints' line: its widest way across (wide) and the way at right angles (deep), from all of it;
			// then near each end, its extent each way (4th to 96th percentile, so a stray vertex doesn't count). The line goes through the middle
			// of that extent (not the vertices' average, which dense flesh on one side drags over), and the capsule is as thick as half the
			// shallow way: inside the skin all round, touching it front and back. Wide flesh (hips, chest) gets two side by side, spanning it
			LimbFit out;
			const auto  ab = a_j[1] - a_j[0];
			const float L2 = ab.SqrLength();
			if (L2 < 1e-4f || a_pts.size() < 60) return out;
			const auto   u = ab / std::sqrt(L2);
			RE::NiPoint3 e1 = std::abs(u.x) < 0.9f ? RE::NiPoint3{ 1, 0, 0 } : RE::NiPoint3{ 0, 1, 0 };
			e1 -= u * e1.Dot(u), e1.Unitize();
			const auto e2 = u.Cross(e1);
			struct Q { float t, x, y; };
			std::vector<Q> q;
			q.reserve(a_pts.size());
			double mx = 0, my = 0;
			for (const auto& p : a_pts) {
				const float tr = (p - a_j[0]).Dot(ab) / L2;
				if (tr < 0 || tr > 1) continue;
				const auto rv = p - a_j[0] - ab * tr;
				q.push_back({ tr, rv.Dot(e1), rv.Dot(e2) }), mx += q.back().x, my += q.back().y;
			}
			if (q.size() < 60) return out;
			mx /= q.size(), my /= q.size();
			double xx = 0, xy = 0, yy = 0;
			for (const auto& v : q) xx += (v.x - mx) * (v.x - mx), xy += (v.x - mx) * (v.y - my), yy += (v.y - my) * (v.y - my);
			const double ang = 0.5 * std::atan2(2 * xy, xx - yy);
			const auto   wide = e1 * static_cast<float>(std::cos(ang)) + e2 * static_cast<float>(std::sin(ang));
			const auto   deep = u.Cross(wide);
			RE::NiPoint3 c[2];
			float        hw[2], hd[2];
			for (int e = 0; e < 2; ++e) {
				std::vector<float> a, b;
				for (const auto& v : q)
					if (e == 0 ? v.t <= 0.4f : v.t >= 0.6f) {
						const auto rv = e1 * v.x + e2 * v.y;
						a.push_back(rv.Dot(wide)), b.push_back(rv.Dot(deep));
					}
				if (a.size() < 20) return out;
				auto pct = [](std::vector<float>& s, float f) { const auto k = static_cast<std::size_t>(f * (s.size() - 1)); std::nth_element(s.begin(), s.begin() + k, s.end()); return s[k]; };
				const float a0 = pct(a, 0.04f), a1 = pct(a, 0.96f), b0 = pct(b, 0.04f), b1 = pct(b, 0.96f);
				c[e] = wide * ((a0 + a1) / 2) + deep * ((b0 + b1) / 2), hw[e] = (a1 - a0) / 2, hd[e] = (b1 - b0) / 2;
			}
			out.n = a_spec.split && hw[0] + hw[1] > 1.3f * (hd[0] + hd[1]) ? 2 : 1;
			RE::NiPoint3 wc[2][2];
			float        wr[2][2];
			for (int g = 0; g < out.n; ++g)
				for (int e = 0; e < 2; ++e) {
					const float def = e == 0 ? a_spec.ra : a_spec.rb;
					auto        cc = c[e];
					if (out.n == 2) cc += wide * ((g == 0 ? -1.0f : 1.0f) * std::max(hw[e] - hd[e], 0.0f));
					if (c[e].Length() > def * a_sc[e] * 1.5f) return LimbFit{};  // a line off its bones by more than the limb is thick: not this limb's flesh
					wc[g][e] = cc, wr[g][e] = std::clamp(hd[e], def * a_sc[e] * 0.25f, def * a_sc[e] * 1.5f);
				}
			// then inside the body all over, its rounded ends too: no skin of the body's own (anywhere on it, not just this limb's) within the
			// capsule, facing out of it (skin facing in is a fold against other flesh: the calf in the back of a bent knee, not open space). A short thick one (the pelvis: thick as the hips, a few units long) is nearly a ball, whose lower half hangs out of the
			// skin into the space between the thighs, where it met her before he did. Each end's thickness comes down to the skin nearest
			// inside it on its half (the 7th nearest, so a stray vertex doesn't count); twice, as each end's thickness moves the other's
			for (int g = 0; g < out.n; ++g) {
				const auto p0 = a_j[0] + wc[g][0], p1 = a_j[1] + wc[g][1], sg = p1 - p0;
				const float sl2 = sg.SqrLength();
				for (int it = 0; it < 2; ++it) {
					std::vector<float> in[2];
					for (const auto& [p, n] : a_all) {
						const float t = sl2 > 1e-6f ? std::clamp((p - p0).Dot(sg) / sl2, 0.0f, 1.0f) : 0.0f;
						const float r = wr[g][0] + (wr[g][1] - wr[g][0]) * t;
						const auto  rv = p - p0 - sg * t;
						const float d = rv.Length();
						if (d < r && n.Dot(rv) > 0.2f * d) in[t > 0.5f].push_back(d / r);
					}
					for (int e = 0; e < 2; ++e)
						if (in[e].size() > 6) {
							std::nth_element(in[e].begin(), in[e].begin() + 6, in[e].end());
							wr[g][e] *= in[e][6];
						}
				}
			}
			for (int g = 0; g < out.n; ++g)
				for (int e = 0; e < 2; ++e) {
					const float def = e == 0 ? a_spec.ra : a_spec.rb;
					const float r = std::max(wr[g][e], def * a_sc[e] * 0.25f);
					const auto  l = a_rot[e].Transpose() * wc[g][e] / a_sc[e];
					out.off[g][e][0] = l.x, out.off[g][e][1] = l.y, out.off[g][e][2] = l.z, out.r[g][e] = r / a_sc[e];
				}
			out.ok = true;
			return out;
		}

		// the body: the mesh under the actor that carries the pelvis and thighs with the most vertices, skinned to now on the CPU (from the skin
		// partition's own copy of the vertices); each vertex goes to the limb its heaviest bone belongs to (none: the genitals, hands, head)
		void MeasureBody(RE::Actor* a_actor, RE::NiAVObject* a_root, BodyFit& a_fit)
		{
			RE::BSGeometry* best = nullptr;
			std::uint32_t   bestN = 0;
			RE::BSVisit::TraverseScenegraphGeometries(a_root, [&](RE::BSGeometry* g) {
				auto* sk = g->GetGeometryRuntimeData().skinInstance.get();
				auto* sp = sk ? sk->skinPartition.get() : nullptr;
				if (!sk || !sp || !sk->skinData || !sk->bones || !ShownFrom(g, a_root)) return RE::BSVisit::BSVisitControl::kContinue;
				bool pelvis = false, thigh = false;
				for (std::uint32_t k = 0; k < sk->skinData->GetBoneCount(); ++k)
					if (auto* b = sk->bones[k]) pelvis |= HasToken(b->name.c_str(), "Pelvis"), thigh |= HasToken(b->name.c_str(), "Thigh");
				if (pelvis && thigh && sp->vertexCount > bestN) best = g, bestN = sp->vertexCount;
				return RE::BSVisit::BSVisitControl::kContinue;
			});
			a_fit.part = best ? best->GetGeometryRuntimeData().skinInstance->skinPartition.get() : nullptr;
			if (!best) return;
			auto* skin = best->GetGeometryRuntimeData().skinInstance.get();
			auto* data = skin->skinData.get();
			auto* partition = skin->skinPartition.get();
			auto& part0 = partition->partitions[0];
			if (partition->numPartitions == 0 || !part0.buffData || !part0.buffData->rawVertexData) return;
			auto          desc = part0.buffData->vertexDesc;
			std::uint64_t bits = 0;
			std::memcpy(&bits, &desc, sizeof(bits));
			const auto stride = static_cast<std::uint32_t>(bits & 0xF) * 4;
			const auto skinAt = desc.GetAttributeOffset(RE::BSGraphics::Vertex::VA_SKINNING);
			const auto count = partition->vertexCount;
			const auto* raw = part0.buffData->rawVertexData;
			if (stride == 0 || !desc.HasFlag(RE::BSGraphics::Vertex::VF_SKINNED) || skinAt + 12 > stride || count == 0) return;
			const std::uint32_t nb = data->GetBoneCount();
			std::vector<int>             limbOf(nb, -1);
			std::vector<bool>            privy(nb, false);
			std::vector<RE::NiTransform> mats(nb);
			std::vector<bool>            valid(nb, false);
			for (std::uint32_t k = 0; k < nb; ++k) {
				auto* bone = skin->bones[k];
				if (!bone) continue;
				mats[k] = bone->world * data->GetBoneDataSkinToBone(k), valid[k] = true;
				const char* nm = bone->name.c_str();
				if (HasToken(nm, "Genital") || HasToken(nm, "Scrotum")) { privy[k] = true; continue; }
				for (int i = 0; i < kLimbCount && limbOf[k] < 0; ++i)
					for (const char* t : kLimbs[i].bones)
						if (HasToken(nm, t)) { limbOf[k] = i; break; }
			}
			std::vector<std::int32_t> partOf(count, -1);
			for (std::uint32_t p = 0; p < partition->numPartitions; ++p) {
				const auto& pt = partition->partitions[p];
				if (!pt.triList) continue;
				for (std::uint32_t t = 0; t < pt.triangles * 3u; ++t)
					if (const auto v = pt.triList[t]; v < count && partOf[v] < 0) partOf[v] = static_cast<std::int32_t>(p);
			}
			auto boneOf = [&](std::uint32_t v, std::uint8_t i, bool palette) -> std::int32_t {
				std::uint32_t idx = i;
				if (palette) {
					if (partOf[v] < 0) return -1;
					const auto& pt = partition->partitions[partOf[v]];
					if (idx >= pt.numBones || !pt.bones) return -1;
					idx = pt.bones[idx];
				}
				return idx < nb && valid[idx] ? static_cast<std::int32_t>(idx) : -1;
			};
			auto read = [&](std::uint32_t v, RE::NiPoint3& p, float (&w)[4], std::uint8_t (&ix)[4]) {
				const std::uint8_t* vx = raw + static_cast<std::size_t>(v) * stride;
				float f[3];
				std::memcpy(f, vx, sizeof(f));  // SE: three floats first
				p = { f[0], f[1], f[2] };
				std::uint16_t hw[4];
				std::memcpy(hw, vx + skinAt, sizeof(hw));
				std::memcpy(ix, vx + skinAt + 8, 4);
				float sum = 0;
				for (int k = 0; k < 4; ++k) w[k] = std::isfinite(Half(hw[k])) ? std::max(Half(hw[k]), 0.0f) : 0.0f, sum += w[k];
				if (sum > 1e-5f)
					for (auto& x : w) x /= sum;
			};
			// palette or direct indices: the one that puts single-bone vertices nearer their bone
			double ePal = 0, eDir = 0;
			for (std::uint32_t v = 0, n = 0; v < count && n < 2000; v += 3) {
				RE::NiPoint3 p;
				float        w[4];
				std::uint8_t ix[4];
				read(v, p, w, ix);
				const int d = static_cast<int>(std::max_element(w, w + 4) - w);
				if (w[d] < 0.95f) continue;
				const auto bp = boneOf(v, ix[d], true), bd = boneOf(v, ix[d], false);
				if (bp < 0 || bd < 0) continue;
				ePal += (mats[bp] * p).GetDistance(skin->bones[bp]->world.translate), eDir += (mats[bd] * p).GetDistance(skin->bones[bd]->world.translate), ++n;
			}
			const bool palette = ePal <= eDir;
			auto       pts = std::make_shared<std::vector<std::vector<RE::NiPoint3>>>(kLimbCount);
			auto       all = std::make_shared<std::vector<SkinPt>>();  // all its skin but the genitals' (which hang free): what a capsule mustn't hold
			std::vector<RE::NiPoint3> wp(count);
			std::vector<std::uint8_t> use(count, 0);  // 1: skin to keep out of the capsules, 2: skinned but the genitals'
			for (std::uint32_t v = 0; v < count; ++v) {
				RE::NiPoint3 p, world{};
				float        w[4], wt = 0, heavy = 0;
				std::uint8_t ix[4];
				int          limb = -1;
				bool         loose = false;
				read(v, p, w, ix);
				for (int k = 0; k < 4; ++k) {
					if (w[k] <= 0) continue;
					const auto b = boneOf(v, ix[k], palette);
					if (b < 0) continue;
					world += (mats[b] * p) * w[k], wt += w[k];
					if (w[k] > heavy) heavy = w[k], limb = limbOf[b], loose = privy[b];
				}
				if (wt <= 0.5f) continue;
				wp[v] = world * (1.0f / wt), use[v] = loose ? 2 : 1;
				if (limb >= 0) (*pts)[limb].push_back(wp[v]);
			}
			// normals from the posed triangles (area-weighted), turned outward: on the whole, away from the body's middle
			std::vector<RE::NiPoint3> nv(count);
			for (std::uint32_t pi = 0; pi < partition->numPartitions; ++pi) {
				const auto& pt = partition->partitions[pi];
				if (!pt.triList) continue;
				for (std::uint32_t t = 0; t + 2 < pt.triangles * 3u; t += 3) {
					const auto a = pt.triList[t], b = pt.triList[t + 1], c = pt.triList[t + 2];
					if (a >= count || b >= count || c >= count || !use[a] || !use[b] || !use[c]) continue;
					const auto fn = (wp[b] - wp[a]).Cross(wp[c] - wp[a]);
					nv[a] += fn, nv[b] += fn, nv[c] += fn;
				}
			}
			RE::NiPoint3 mid{};
			std::uint32_t nm = 0;
			for (std::uint32_t v = 0; v < count; ++v)
				if (use[v] == 1) mid += wp[v], ++nm;
			if (nm) mid = mid * (1.0f / nm);
			double out = 0;
			for (std::uint32_t v = 0; v < count; ++v)
				if (use[v] == 1) out += nv[v].Dot(wp[v] - mid);
			const float flip = out < 0 ? -1.0f : 1.0f;
			all->reserve(nm);
			for (std::uint32_t v = 0; v < count; ++v)
				if (use[v] == 1 && nv[v].SqrLength() > 1e-12f) {
					auto n = nv[v] * flip;
					n.Unitize();
					all->push_back({ wp[v], n });
				}
			struct Joints
			{
				RE::NiPoint3 j[2];
				RE::NiMatrix3 rot[2];
				float        sc[2];
				bool         ok;
			};
			auto joints = std::make_shared<std::vector<Joints>>(kLimbCount);
			for (int i = 0; i < kLimbCount; ++i) {
				auto& J = (*joints)[i];
				J.ok = true;
				for (int e = 0; e < 2; ++e) {
					auto* b = a_root->GetObjectByName(e == 0 ? kLimbs[i].a : kLimbs[i].b);
					if (!b) { J.ok = false; break; }
					J.j[e] = b->world.translate, J.rot[e] = b->world.rotate, J.sc[e] = std::max(b->world.scale, 0.05f);
				}
			}
			a_fit.pending = true;
			std::thread([id = a_actor->GetFormID(), part = a_fit.part, pts, all, joints] {
				LimbFit res[kLimbCount];
				int     good = 0;
				for (int i = 0; i < kLimbCount; ++i)
					if ((*joints)[i].ok) good += (res[i] = FitLimb((*pts)[i], *all, (*joints)[i].j, (*joints)[i].rot, (*joints)[i].sc, kLimbs[i])).ok;
				std::string sizes;
				for (int i = 0; i < kLimbCount; ++i)
					sizes += res[i].ok ? std::format(" {} {:.1f}-{:.1f}{}", kLimbs[i].a + 4, res[i].r[0][0], res[i].r[0][1], res[i].n == 2 ? std::format(" (two, {:.1f} apart)", (RE::NiPoint3{ res[i].off[0][0][0], res[i].off[0][0][1], res[i].off[0][0][2] } - RE::NiPoint3{ res[i].off[1][0][0], res[i].off[1][0][1], res[i].off[1][0][2] }).Length()) : "") : std::format(" {} (kept)", kLimbs[i].a + 4);
				logger::info("softbody: {:08X} body measured: {} of {} limbs fitted:{}", id, good, kLimbCount, sizes);
				std::scoped_lock l(g_fitLock);
				for (auto& f : g_fits)
					if (f.actor == id && f.part == part) {
						std::copy_n(res, kLimbCount, f.limb);
						f.pending = false, f.done = true;
					}
			}).detach();
		}

		// the partner's fit, measured when first needed and again for a new 3D or skin partition, or after an OBody preset (FitDirty)
		bool FitOf(RE::Actor* a_actor, RE::NiAVObject* a_root, LimbFit (&a_out)[kLimbCount])
		{
			if (!a_actor || !a_root) return false;
			std::scoped_lock l(g_fitLock);
			auto it = std::ranges::find(g_fits, a_actor->GetFormID(), &BodyFit::actor);
			if (it == g_fits.end()) g_fits.push_back({ a_actor->GetFormID() }), it = g_fits.end() - 1;
			if (it->pending) return false;
			// a new 3D, or a new skin partition under it (looked at every two seconds: the walk isn't free)
			bool again = it->root != a_root || it->at == 0;
			if (!again && g_frame - it->at >= 120) {
				const void* part = nullptr;
				std::uint32_t most = 0;
				RE::BSVisit::TraverseScenegraphGeometries(a_root, [&](RE::BSGeometry* g) {
					auto* sk = g->GetGeometryRuntimeData().skinInstance.get();
					auto* sp = sk ? sk->skinPartition.get() : nullptr;
					if (sp && sp->vertexCount > most && ShownFrom(g, a_root)) most = sp->vertexCount, part = sp;
					return RE::BSVisit::BSVisitControl::kContinue;
				});
				it->at = std::max<std::uint64_t>(g_frame, 1);
				again = part != it->part;
			}
			if (again) {
				it->root = a_root, it->at = std::max<std::uint64_t>(g_frame, 1), it->done = false;
				MeasureBody(a_actor, a_root, *it);
			}
			if (it->done) std::copy_n(it->limb, kLimbCount, a_out);  // a copy: the worker writes them under the lock
			return it->done;
		}
		void FitDirty(RE::FormID a_id)
		{
			std::scoped_lock l(g_fitLock);
			for (auto& f : g_fits)
				if (f.actor == a_id && !f.pending) f.root = nullptr;
		}

		// a limb's capsule(s): fitted, or the old size on the bones
		void AddLimb(Capsules& a_out, RE::NiAVObject* a_root, const LimbFit* a_fits, int a_i)
		{
			const auto& sp = kLimbs[a_i];
			const auto* lf = a_fits && a_fits[a_i].ok ? &a_fits[a_i] : nullptr;
			auto*       x = a_root ? a_root->GetObjectByName(sp.a) : nullptr;
			auto*       y = a_root ? a_root->GetObjectByName(sp.b) : nullptr;
			if (!lf || !x || !y) return a_out.add(a_root, sp.a, sp.b, sp.ra, sp.rb);
			RE::NiAVObject* end[2]{ x, y };
			for (int g = 0; g < lf->n; ++g) {
				RE::NiPoint3 p[2];
				float        r[2];
				for (int e = 0; e < 2; ++e) {
					const auto& w = end[e]->world;
					p[e] = w.translate + w.rotate * RE::NiPoint3{ lf->off[g][e][0], lf->off[g][e][1], lf->off[g][e][2] } * w.scale, r[e] = lf->r[g][e] * w.scale;
				}
				a_out.addAt(p[0], p[1], r[0], r[1]);
			}
		}

		// three groups, in this order in the list: the big ones (limbs, trunk, head), the thin ones that press down along a part's own way in (hands,
		// forearms) and the shafts, thin too, whose push also stops at their surface (a partner's reached two units past it: her inner thigh moved for a
		// shaft that never touched it). Where each group starts goes to the shader in the flags word (see Update)
		struct CapsuleSet
		{
			Capsules      c;
			std::uint32_t thinAt{ 0 }, tightAt{ 0 };
			std::uint32_t ownHands{ 0 };  // the actor's own hands: the first of the thin ones
			Capsules      own;  // the actor's own upper arms and forearms: for the modes' contact only (the GPU never pushes the body out of its own arms)
			Capsules      trunk;  // and its own chest (fitted, inside its skin): the modes' contact only, past how deep each point sits in it at rest
		};
		// the drag: the skin a shaft grips goes along with it a little (in on the way in, out on the way back) and eases back. Per receiver and
		// shaft: the shaft's travel along itself in her pelvis's frame, added up, slipping past kDragMax and fading with kDragTau
		struct Drag
		{
			RE::FormID                            her{ 0 }, him{ 0 };
			std::uint64_t                         at{ 0 };
			std::chrono::steady_clock::time_point when{};
			RE::NiPoint3                          tip{};
			float                                 d{ 0.0f };
			float                                 slid{ 0.0f };  // how far it has slid in and out since it went in
		};
		std::vector<Drag> g_drags;
		float DragOf(RE::Actor* a_her, RE::NiAVObject* a_herRoot, RE::Actor* a_him, const float* a_root, const float* a_tip)
		{
			// kDragMax: the most the gripped skin is carried; kDragTau: how fast it eases back. The share of the shaft's travel that carries
			// the skin grows with its speed (kGripSlow at rest, kGripFast at kGripSpeed units/s and up), and falls to kGripWet of it once
			// the shaft has slid about kWetAfter units (after the first stroke)
			constexpr float kDragMax = 0.6f, kDragTau = 0.25f, kGripSlow = 0.25f, kGripFast = 0.7f, kGripSpeed = 40.0f, kGripWet = 0.45f, kWetAfter = 12.0f;
			auto* pel = a_herRoot ? a_herRoot->GetObjectByName("NPC Pelvis [Pelv]") : nullptr;
			if (!pel || !a_her || !a_him || (g_flags & 0x200000u)) return 0.0f;  // flags 0x200000: no drag
			auto it = std::ranges::find_if(g_drags, [&](const Drag& e) { return e.her == a_her->GetFormID() && e.him == a_him->GetFormID(); });
			if (it == g_drags.end()) g_drags.push_back({ a_her->GetFormID(), a_him->GetFormID() }), it = g_drags.end() - 1;
			if (it->at == g_frame) return it->d;  // her other shapes this frame
			const auto&        W = pel->world;
			const float        sc = W.scale > 1e-4f ? W.scale : 1.0f;
			const RE::NiPoint3 tipW{ a_tip[0], a_tip[1], a_tip[2] }, rootW{ a_root[0], a_root[1], a_root[2] };
			const RE::NiPoint3 tip = W.rotate.Transpose() * (tipW - W.translate) / sc;
			const RE::NiPoint3 ax = W.rotate.Transpose() * (tipW - rootW);
			const float        la = ax.Length();
			const auto         now = std::chrono::steady_clock::now();
			if (it->at == 0 || g_frame - it->at > 3 || la < 1e-3f) it->d = 0.0f, it->slid = 0.0f;
			else {
				const float dt = std::clamp(std::chrono::duration<float>(now - it->when).count(), 0.0f, 0.1f);
				float       ds = (tip - it->tip).Dot(ax / la) * sc;
				if (std::abs(ds) > 3.0f) ds = 0.0f;  // a jump (a new animation stage)
				const float speed = dt > 1e-4f ? std::abs(ds) / dt : 0.0f;
				const float wet = kGripWet + (1.0f - kGripWet) * std::exp(-it->slid / kWetAfter);
				const float carry = (kGripSlow + (kGripFast - kGripSlow) * std::clamp(speed / kGripSpeed, 0.0f, 1.0f)) * wet;
				it->slid += std::abs(ds);
				it->d = std::clamp(it->d * std::exp(-dt / kDragTau) + ds * carry, -kDragMax, kDragMax);
			}
			it->tip = tip, it->at = g_frame, it->when = now;
			return it->d;
		}

		CapsuleSet CapsulesFor(RE::Actor* a_actor)
		{
			float         drags[4]{};
			std::uint32_t shafts = 0;
			Capsules big, thin, shaft;
			auto*    root = a_actor ? a_actor->Get3D() : nullptr;
			AddHand(thin, root, 'L');
			AddHand(thin, root, 'R');
			const std::uint32_t ownHands = thin.n;
			// everyone near enough to touch: their hands, limbs, head and shaft (held while the capsules are made)
			std::vector<RE::ActorPtr> others;
			if (a_actor && root) {
				std::vector<RE::ActorHandle> around;
				{
					std::scoped_lock nl(g_nearLock);
					around = g_near;
				}
				for (auto& h : around)
					if (auto p = h.get(); p && p.get() != a_actor)
						if (auto* r = p->Get3D(); r && r->world.translate.GetDistance(root->world.translate) < kTouchRange) others.push_back(std::move(p));
			}
			for (auto& op : others) {
					auto* o = op.get();
					if (!o || o == a_actor) continue;
					auto* r = o->Get3D();
					AddHand(thin, r, 'L');
					AddHand(thin, r, 'R');
					// limbs and trunk fitted to the partner's body (see FitLimb), the old sizes until measured; flags 0x400000: the old sizes always
					LimbFit     fits[kLimbCount];
					const bool  fitted = !(g_flags & 0x400000u) && FitOf(o, r, fits);
					const auto* fp = fitted ? fits : nullptr;
					for (int i = 0; i < kLimbCount; ++i) {
						if (i < 2 && (g_flags & 4096)) continue;  // the thighs
						AddLimb(kLimbs[i].thin ? thin : big, r, fp, i);
					}
					big.add(r, "NPC Head [Head]", nullptr, 5.0f);
					// the shaft bone by bone, so a bent one opens the canal along its curve, as thick as its mesh is there; none if no genital mesh
					// is drawn (clothed, or a body without one). The chain's two outer ends are open (radial push only: a rounded end shoved the walls
					// along the shaft on the way in and dragged them out on the way back); the joints between segments stay closed so a bend leaves no gap
					if (g_flags & 2048 || !r) continue;
					const auto& sh = ShaftOf(o, r);
					if (!sh.drawn) continue;
					// down the mesh's middle (each bone's sideways offset, as fitted), and on past the last bone to where the round end starts (the
					// shader rounds the last radius off past the end)
					int          first = -1, last = -1;
					RE::NiPoint3 at[6];
					float        rad[6];
					bool         all = true;
					for (int g = 0; g < 6 && all; ++g) {
						auto* b = r->GetObjectByName(kGen[g]);
						if (!b) { all = false; break; }
						const float sc = b->world.scale;
						at[g] = b->world.translate + b->world.rotate * RE::NiPoint3{ sh.off[g][0], sh.off[g][1], sh.off[g][2] } * sc, rad[g] = sh.r[g] * sc;
					}
					if (all) {
						for (int g = 0; g < 5; ++g) {
							const auto before = int(shaft.n);
							shaft.addAt(at[g], at[g + 1], rad[g], rad[g + 1]);
							if (int(shaft.n) > before) { if (first < 0) first = before; last = before; }
						}
						auto* b5 = r->GetObjectByName(kGen[5]);
						const auto  ab = at[5] - at[4];
						const float la = ab.Length(), past = sh.tip * b5->world.scale - rad[5];
						if (first >= 0 && la > 1e-3f && past > 0.1f) {
							const auto before = int(shaft.n);
							shaft.addAt(at[5], at[5] + ab / la * std::min(past, 6.0f), rad[5], rad[5]);
							if (int(shaft.n) > before) last = before;
						}
					}
					if (first >= 0) {
						if (shafts < 4) drags[shafts] = DragOf(a_actor, root, o, shaft.a[first], shaft.b[last]);
						++shafts;
						shaft.a[first][3] = -shaft.a[first][3], shaft.b[last][3] = -shaft.b[last][3];
					}
				}
			// all of the thin ones and the shafts fit (two hands each, a shaft); the big ones take what room is left
			CapsuleSet out;
			auto&      c = out.c;
			auto append = [&](const Capsules& g, std::uint32_t room) {
				for (std::uint32_t i = 0; i < g.n && i < room && c.n < 96; ++i, ++c.n) std::copy_n(g.a[i], 4, c.a[c.n]), std::copy_n(g.b[i], 4, c.b[c.n]);
			};
			append(big, 96 - std::min<std::uint32_t>(thin.n + shaft.n, 96));
			out.thinAt = c.n;
			out.ownHands = ownHands;
			append(thin, 96);
			out.tightAt = c.n;
			append(shaft, 96);
			std::copy_n(drags, 4, c.drag);
			// the actor's own arms, fitted to its own mesh as a partner's are: the breasts pressed by its upper arms (arms together, a squeeze) and
			// anything by its forearms. An upper arm starts a third of the way down, that end open: its top is in the shoulder, inside the chest's
			// side, and would push the breast's side out all the time
			if (root) {
				LimbFit    fits[kLimbCount];
				const bool fitted = !(g_flags & 0x400000u) && FitOf(a_actor, root, fits);
				AddLimb(out.trunk, root, fitted ? fits : nullptr, 5);  // Spine1 - Spine2: the ribcage a breast falls onto
				for (int i = 6; i < 10; ++i) {
					const auto before = out.own.n;
					AddLimb(out.own, root, fitted ? fits : nullptr, i);
					if (i < 8)
						for (auto j = before; j < out.own.n; ++j) {
							float*       a = out.own.a[j];
							const float* b = out.own.b[j];
							for (int e = 0; e < 3; ++e) a[e] += (b[e] - a[e]) * 0.35f;
							a[3] = -(std::abs(a[3]) + (std::abs(b[3]) - std::abs(a[3])) * 0.35f);
						}
				}
			}
			return out;
		}

		// brings one shape's copy up to this frame: the game's vertices (morphs), then the push and the normals'
		// turn on the GPU. Called just before the shape's first draw of the frame (its shadow or its lit pass), when
		// the pose is final, so the copy is never a frame behind the bones it's drawn with
		// the capture's frame of one shape (see the capture in Update)
		void CaptureWrite(Shape& s, ID3D11DeviceContext* ctx, float rawDt)
		{
			const std::uint64_t capStart = g_capStart, capUntil = g_capUntil;
					auto grab = [&](ID3D11Buffer* a_buf) {
						std::vector<std::uint8_t> out;
						if (!a_buf) return out;
						D3D11_BUFFER_DESC bd{};
						a_buf->GetDesc(&bd);
						D3D11_BUFFER_DESC sd{ bd.ByteWidth, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0 };
						ID3D11Buffer* st = nullptr;
						if (FAILED(Device()->CreateBuffer(&sd, nullptr, &st)) || !st) return out;
						ctx->CopyResource(st, a_buf);
						D3D11_MAPPED_SUBRESOURCE mm{};
						if (ctx->Map(st, 0, D3D11_MAP_READ, 0, &mm) == S_OK) {
							out.assign(static_cast<const std::uint8_t*>(mm.pData), static_cast<const std::uint8_t*>(mm.pData) + bd.ByteWidth);
							ctx->Unmap(st, 0);
						}
						st->Release();
						return out;
					};
					auto put = [](std::ofstream& a_f, const std::vector<std::uint8_t>& a_v) {
						const auto n = static_cast<std::uint32_t>(a_v.size());
						a_f.write(reinterpret_cast<const char*>(&n), 4), a_f.write(reinterpret_cast<const char*>(a_v.data()), n);
					};
					std::string fn = s.name;
					for (auto& ch : fn)
						if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
					const std::filesystem::path dir = std::filesystem::path("C:/OCM/capture/seq") / fn;
					std::error_code             ec;
					std::filesystem::create_directories(dir, ec);
					if (!std::filesystem::exists(dir / "static.bin", ec))
						if (std::ofstream f(dir / "static.bin", std::ios::binary); f) {
							const std::uint32_t head[4]{ 0x43415053u, s.count, s.stride, s.skinAt };
							f.write(reinterpret_cast<const char*>(head), sizeof head);
							std::vector<std::uint8_t> tris(reinterpret_cast<const std::uint8_t*>(s.tris.data()), reinterpret_cast<const std::uint8_t*>(s.tris.data()) + s.tris.size() * 2);
							put(f, grab(s.base)), put(f, tris), put(f, grab(s.openC));
						}
					if (std::ofstream f(dir / std::format("f{:04}.bin", g_frame - capStart), std::ios::binary); f) {
						const float dtv = rawDt;
						f.write(reinterpret_cast<const char*>(&dtv), 4);
						put(f, grab(s.drawn)), put(f, grab(s.skinM)), put(f, s.lastParams);
					}
					// the palette's bones (bones.bin once: count, then per bone its name (64 bytes) and skin-to-bone (rotation rows, translation,
					// scale: 13 floats); bNNNN.bin each frame: per bone its world then its local transform, 13 floats each), for fitting bone
					// poses offline (the opening's teardrop)
					if (auto* data = s.skin ? s.skin->skinData.get() : nullptr; data && s.skin->bones) {
						const auto nb = data->GetBoneCount();
						auto       put13 = [](std::vector<float>& a_o, const RE::NiTransform& a_t) {
                            for (int r = 0; r < 3; ++r)
                                for (int c = 0; c < 3; ++c) a_o.push_back(a_t.rotate.entry[r][c]);
                            a_o.insert(a_o.end(), { a_t.translate.x, a_t.translate.y, a_t.translate.z, a_t.scale });
						};
						if (!std::filesystem::exists(dir / "bones.bin", ec))
							if (std::ofstream f(dir / "bones.bin", std::ios::binary); f) {
								const auto cnt = static_cast<std::uint32_t>(s.palette.size());
								f.write(reinterpret_cast<const char*>(&cnt), 4);
								for (auto b : s.palette) {
									char nm[64]{};
									auto* bone = b < nb ? s.skin->bones[b] : nullptr;
									if (bone) strncpy_s(nm, bone->name.c_str(), _TRUNCATE);
									std::vector<float> t;
									put13(t, b < nb ? data->GetBoneDataSkinToBone(b) : RE::NiTransform{});
									f.write(nm, 64), f.write(reinterpret_cast<const char*>(t.data()), t.size() * 4);
								}
							}
						// the shader's own inputs to its skinning: each vertex's partition start in the palette (vbase.bin, once) and the bone
						// rows as uploaded this frame (gNNNN.bin), so the skin rows can be reproduced exactly offline
						if (s.vbase && !std::filesystem::exists(dir / "vbase.bin", ec))
							if (std::ofstream f(dir / "vbase.bin", std::ios::binary); f) put(f, grab(s.vbase));
						if (std::ofstream f(dir / std::format("g{:04}.bin", g_frame - capStart), std::ios::binary); f) put(f, grab(s.bones));
						if (std::ofstream f(dir / std::format("b{:04}.bin", g_frame - capStart), std::ios::binary); f) {
							std::vector<float> t;
							for (auto b : s.palette) {
								auto* bone = b < nb ? s.skin->bones[b] : nullptr;
								put13(t, bone ? bone->world : RE::NiTransform{}), put13(t, bone ? bone->local : RE::NiTransform{});
							}
							f.write(reinterpret_cast<const char*>(t.data()), t.size() * 4);
						}
					}
					if (g_frame + 1 == capUntil) logger::info("softbody capture: {} done", s.name);
						}

		bool g_deferPlain = false;
		bool g_collide = false;     // the shape being updated is that vagina: the shaft a collision in its sweeps, its seam free near him  // the shape being updated is a body whose plain passes wait for its vagina (collide mode)

		// The plain skin solver over a frame: the frame cut into substeps of at most 1/120 s (the target and the bones' frame blended
		// across it), each a spring step, sweep pairs and the contacts pushed out, and the speed taken up; the copy written at the last.
		// Small steps hold the dense patches (3BA's nipple) where one step and many sweeps let its tiny edges crumple. a_pairs: the sweep
		// pairs a frame had as one step, spread over the substeps (at least one each)
		void RunPlain(ID3D11DeviceContext* ctx, Shape& s, float a_dt, int a_pairs)
		{
			const UINT vg = (s.count + 63) / 64;
			const int  n = std::clamp(static_cast<int>(std::ceil(a_dt * 120.0f - 1e-3f)), 1, 6);
			const int  pairs = std::max(1, (a_pairs + n - 1) / n);
			ID3D11Buffer* oldSub = nullptr;
			ctx->CSGetConstantBuffers(1, 1, &oldSub);
			ctx->CSSetConstantBuffers(1, 1, &g_sub);
			for (int k = 0; k < n; ++k) {
				if (D3D11_MAPPED_SUBRESOURCE m{}; ctx->Map(g_sub, 0, D3D11_MAP_WRITE_DISCARD, 0, &m) == S_OK) {
					const float          a[2]{ float(k) / n, float(k + 1) / n };
					const std::uint32_t  kn[2]{ std::uint32_t(k), std::uint32_t(n) };
					std::memcpy(m.pData, a, 8), std::memcpy(static_cast<std::uint8_t*>(m.pData) + 8, kn, 8);
					ctx->Unmap(g_sub, 0);
				}
				ctx->CSSetShader(g_plainIn, nullptr, 0);
				ctx->Dispatch(vg, 1, 1);
				for (int it = 0; it < pairs; ++it) {
					if (s.fleshRegions && g_fleshA) ctx->CSSetShader(g_fleshA, nullptr, 0), ctx->Dispatch(s.fleshRegions, 1, 1);
					ctx->CSSetShader(g_plainA, nullptr, 0);
					ctx->Dispatch(vg, 1, 1);
					if (s.fleshRegions && g_fleshB) ctx->CSSetShader(g_fleshB, nullptr, 0), ctx->Dispatch(s.fleshRegions, 1, 1);
					ctx->CSSetShader(g_plainB, nullptr, 0);
					ctx->Dispatch(vg, 1, 1);
				}
				if (s.selfView && s.fleshVView && g_selfPush && !(g_dbg & 8)) {  // self-collision: the hash on u4 (the cage's gas, done with by now), then the push
					ID3D11UnorderedAccessView* gas = nullptr;
					ctx->CSGetUnorderedAccessViews(4, 1, &gas);
					ctx->CSSetUnorderedAccessViews(4, 1, &s.selfView, nullptr);
					ctx->CSSetShader(g_selfClear, nullptr, 0), ctx->Dispatch(32768 / 256, 1, 1);
					ctx->CSSetShader(g_selfCount, nullptr, 0), ctx->Dispatch(vg, 1, 1);
					ctx->CSSetShader(g_selfScan, nullptr, 0), ctx->Dispatch(1, 1, 1);
					ctx->CSSetShader(g_selfFill, nullptr, 0), ctx->Dispatch(vg, 1, 1);
					ctx->CSSetShader(g_selfPush, nullptr, 0), ctx->Dispatch(vg, 1, 1);
					ctx->CSSetShader(g_selfCopy, nullptr, 0), ctx->Dispatch(vg, 1, 1);
					ctx->CSSetUnorderedAccessViews(4, 1, &gas, nullptr);
					if (gas) gas->Release();
				}
				ctx->CSSetShader(g_plainOut, nullptr, 0);
				ctx->Dispatch(vg, 1, 1);
			}
			ctx->CSSetConstantBuffers(1, 1, &oldSub);
			if (oldSub) oldSub->Release();
		}

		// collide mode, the body's second half: its plain passes and normals, after the vagina solved, its seam held where the vagina's
		// solve put it (the vagina's move off its rest, from the body's rest: the weld's own sum, the other way)
		void FinishBody(Shape& s, Shape& v)
		{
			s.plainDeferred = false;
			if (s.plainParams.empty() || !s.skinDView) return;
			auto*                      ctx = Context();
			ID3D11ComputeShader*       oldCs = nullptr;
			ID3D11Buffer*              oldCb = nullptr;
			ID3D11Buffer*              oldDbg = nullptr;
			ID3D11ShaderResourceView*  oldSrv[14]{};
			ID3D11UnorderedAccessView* oldUav[7]{};
			ctx->CSGetShader(&oldCs, nullptr, nullptr);
			ctx->CSGetConstantBuffers(0, 1, &oldCb);
			ctx->CSGetConstantBuffers(2, 1, &oldDbg);
			ctx->CSGetShaderResources(0, 14, oldSrv);
			ctx->CSGetUnorderedAccessViews(0, 7, oldUav);
			if (D3D11_MAPPED_SUBRESOURCE m{}; ctx->Map(g_params, 0, D3D11_MAP_WRITE_DISCARD, 0, &m) == S_OK) {
				std::memcpy(m.pData, s.plainParams.data(), s.plainParams.size());
				ctx->Unmap(g_params, 0);
			}
			ID3D11ShaderResourceView*  srv[24]{ s.baseView, s.bonesView, s.ringView, s.cagePtsView, s.cageEmbedView, s.cageSkinView, s.cageNbrView, s.vbaseView, s.cageTetView, s.cagePtTetView, s.cagePtPartView, s.cagePartsView, s.cageGridView, s.cageGridPtsView, s.cageModalView, s.modalQView, s.openCView, s.weldDrawn, s.weldBase, s.followOfView, v.drawnSRV, v.baseView, s.fleshVView, s.fleshWView };
			ID3D11UnorderedAccessView* uav[8]{ s.drawnView, s.cageWorldView, s.cageStateView, s.cageSumsView, s.cageGasView, s.skinDView, s.tetCorrView, s.skinMView };
			ctx->CSSetConstantBuffers(0, 1, &g_params);
			ctx->CSSetConstantBuffers(2, 1, &g_dbgCb);
			ctx->CSSetShaderResources(0, 24, srv);
			ctx->CSSetUnorderedAccessViews(0, 8, uav, nullptr);
			const UINT vg = (s.count + 63) / 64;
			if (!s.plainWas) {
				const UINT zero[4]{};
				ctx->ClearUnorderedAccessViewUint(s.skinDView, zero);  // move w = 0: each vertex starts at its target
			}
			float stepDt = 0.0f;
			if (s.plainParams.size() >= 32) std::memcpy(&stepDt, s.plainParams.data() + 28, 4);  // misc.w
			RunPlain(ctx, s, stepDt, 4);
			s.plainWas = true;
			if (g_mode >= 2 && s.ringView) {
				ctx->CSSetShader(g_turn, nullptr, 0);
				ctx->Dispatch(vg, 1, 1);
			}
			if (g_frame >= g_capStart && g_frame < g_capUntil && s.skinM && s.drawn) {
				ID3D11UnorderedAccessView* noneC[8]{};
				ctx->CSSetUnorderedAccessViews(0, 8, noneC, nullptr);
				const float rawDt = globals::game::deltaTime ? std::clamp(*globals::game::deltaTime, 0.0f, 0.1f) : 0.0f;
				CaptureWrite(s, ctx, rawDt);
			}
			ID3D11UnorderedAccessView* noneU[8]{};
			ctx->CSSetUnorderedAccessViews(0, 8, noneU, nullptr);
			ID3D11ShaderResourceView* noneS[10]{};
			ctx->CSSetShaderResources(14, 10, noneS);
			ctx->CSSetShader(oldCs, nullptr, 0);
			ctx->CSSetConstantBuffers(0, 1, &oldCb);
			ctx->CSSetConstantBuffers(2, 1, &oldDbg), Drop(oldDbg);
			ctx->CSSetShaderResources(0, 14, oldSrv);
			ctx->CSSetUnorderedAccessViews(0, 7, oldUav, nullptr);
			Drop(oldCs), Drop(oldCb);
			for (auto*& x : oldUav) Drop(x);
			for (auto*& x : oldSrv) Drop(x);
		}

		void Update(Shape& s, const CapsuleSet& a_set, RE::Actor* a_actor)
		{
			const Capsules& a_caps = a_set.c;
			auto* ctx = Context();
			// the game's state kept and put back: compute, and the vertex buffers (binding ours as a UAV knocks it out
			// of the input slots, and the renderer would think it still bound)
			ID3D11ComputeShader*       oldCs = nullptr;
			ID3D11Buffer*              oldCb = nullptr;
			ID3D11Buffer*              oldDbg = nullptr;
			ID3D11ShaderResourceView*  oldSrv[14]{};
			ID3D11UnorderedAccessView* oldUav[7]{};
			ID3D11Buffer*              oldVb[2]{};
			UINT                       oldStride[2]{}, oldOffset[2]{};
			ctx->CSGetShader(&oldCs, nullptr, nullptr);
			ctx->CSGetConstantBuffers(0, 1, &oldCb);
			ctx->CSGetConstantBuffers(2, 1, &oldDbg);
			ctx->CSGetShaderResources(0, 14, oldSrv);
			ctx->CSGetUnorderedAccessViews(0, 7, oldUav);
			ctx->IAGetVertexBuffers(0, 2, oldVb, oldStride, oldOffset);

			SOMBody::Perf::GpuStart(ctx, s.name.c_str());
			ctx->CopyResource(s.base, s.original);  // morphs written since
			std::uint32_t flagsNow = 0;
			bool          smooth = false, plain = false;
			// the game's own frame time: what the animation, and so the bones, advanced by. The wall clock between two draws of a
			// shape isn't that (it wanders with the frame's load and with which pass draws the shape first), and every velocity
			// and acceleration measured from the bones over it came out noisy. Paused, it's zero and nothing moves
			const float rawDt = globals::game::deltaTime ? std::clamp(*globals::game::deltaTime, 0.0f, 0.1f) : 0.0f;
			const float dt = std::clamp(rawDt, 0.0f, 0.05f);  // the step the springs take (kept stable)
			if (g_mode == 2 || g_mode == 4) {
				StepSwing(s);
				UploadBones(ctx, s, &a_caps.a[0][0], &a_caps.b[0][0], std::min(a_set.tightAt, a_caps.n), a_caps.n);
			}
			D3D11_MAPPED_SUBRESOURCE m{};
			if (SUCCEEDED(ctx->Map(g_params, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) {
				struct
				{
					std::uint32_t count, stride, skinAt, mode;
					float         misc[4];
					Capsules      caps;
				} p{ s.count, s.stride, s.skinAt, static_cast<std::uint32_t>(g_mode) | (s.normalAt & 255) << 8 | (s.tangentAt & 255) << 16 | (s.texAt & 255) << 24,
					{ static_cast<float>(GetTickCount64() % 1000000) / 1000.0f, 1.5f, std::bit_cast<float>(s.cagePoints), dt }, a_caps };
				static_assert(sizeof(p) == 4160);
				p.caps.pad[0] = std::bit_cast<std::uint32_t>(rawDt);
				p.caps.pad[1] = s.cageTets;
				// diagnostics: C:/OCM/capture/flags.txt holds a number, read twice a second. 1 = hard open ends, 2 = no whole-part give,
				// 4 = no direct skin push, 8 = no contact on the cage, 16 = plain skinning (nothing of ours reaches the skin), 32 = no swing on the cage, 64 = thin capsules push straight out of themselves, 256 = contacts do not press the parts' masses, 512 = no pressure, 1024 = no smoothing of the cage's displacement over the skin, 2048 = the partners' shafts don't push, 4096 = the partners' thighs don't push; 0x200000 = no drag, 0x400000 = the partners' limbs not fitted to their mesh, 0x800000 = the pop check (a readback of the cage every frame)
				static std::uint32_t flags = 0;
				static std::uint64_t flagsAt = 0;
				if (g_frame - flagsAt >= 30) {
					flagsAt = g_frame;
					std::uint32_t next = 0;
					float         tune[5]{ 2.0f, 0.35f, 0.25f, 30.0f, 1.0f };  // bulk, erp, slop, carry, follow
					if (std::ifstream f("C:/OCM/capture/flags.txt"); f && (f >> next))
						for (float& t : tune)
							if (float v; f >> v) t = v;
							else break;
					const float bulk = std::clamp(tune[0], 0.5f, 4.0f), erp = std::clamp(tune[1], 0.05f, 1.0f), slop = std::clamp(tune[2], 0.0f, 2.0f), carry = std::clamp(tune[3], 0.0f, 1000.0f), follow = std::clamp(tune[4], 0.0f, 1.0f);
					if (next != g_flags || bulk != g_bulkExp || erp != g_erp || slop != g_slop || carry != g_carry || follow != g_follow)
						logger::info("softbody flags: {}, bulk {:.2f}, erp {:.2f}, slop {:.2f}, carry {:.0f}, follow {:.2f} from f{}", next, bulk, erp, slop, carry, follow, g_frame);
					g_bulkExp = bulk, g_erp = erp, g_slop = slop, g_carry = carry, g_follow = follow;
					flags = next & 0x1FFFu;  // what the shaders get: the bits above carry the capsule groups and the smoothing
					g_flags = next;
					std::uint32_t dbg = 0;
					if (std::ifstream f("C:/OCM/capture/dbg.txt"); f) f >> dbg;
					if (dbg != g_dbg) logger::info("softbody debug switches: {} from f{}", dbg, g_frame);
					g_dbg = dbg;
					g_dbgData.dbg[0] = g_dbg;
					WriteDbg(ctx);
				}
				plain = g_mode == 4 && SOMBody::Config::Get().plainSkin && s.skinDView && s.ringView;
				smooth = !plain && g_mode == 4 && s.skinDView && s.cageEmbedView && s.cageWorldView && s.ringView && !(flags & (1024 | 16));
				const bool collide = plain && g_collide, follow = plain && g_deferPlain;
				p.caps.pad[2] = flags | (smooth ? 0x100000u : 0u) | (plain ? 0x200000u : 0u) | (collide ? 0x400000u : 0u) | (follow ? 0x800000u : 0u) | (a_set.tightAt & 127u) << 13 | (a_set.thinAt & 127u) << 24 | (s.split ? 0x80000000u : 0u);  // 13-19: where the shafts start, 24-30: where the thin capsules do  0x100000: the vertices read the smoothed displacement
				flagsNow = flags;
				for (int i = 0; i < 16; ++i)
					for (int r = 0; r < 3; ++r) p.caps.swayR[i * 3 + r][r] = 1.0f;  // no roll
				auto* root = a_actor ? a_actor->Get3D() : nullptr;
				const bool modalOn = SOMBody::Config::Get().modal && !s.modal.empty() && s.modalQ && s.cageModalView && root && s.skin;
				{
					static int was = -1;
					const int  now = (SOMBody::Config::Get().modal ? 1 : 0) | (!s.modal.empty() ? 2 : 0) | (s.modalQ && s.cageModalView ? 4 : 0) | (s.skin ? 8 : 0);
					if (now != was) was = now, logger::info("modal: setting {}, {} parts with modes, buffers {}, skin {}: {}", now & 1 ? "on" : "off", s.modal.size(), now & 4 ? "made" : "missing", now & 8 ? "yes" : "no", modalOn ? "the parts move by their modes" : "springs");
				}
				std::vector<bool> modalPart(s.partBone.size(), false);
				const CapList lists[3]{ { a_caps.n, a_caps.a, a_caps.b, a_set.thinAt, a_set.thinAt + a_set.ownHands }, { a_set.own.n, a_set.own.a, a_set.own.b, 0, 96 },
					{ a_set.trunk.n, a_set.trunk.a, a_set.trunk.b, 0, 96 } };
				if (modalOn && rawDt > 0.0f) StepModes(s, root, rawDt, modalPart, lists);
				std::memcpy(m.pData, &p, sizeof(p));
				if (g_deferPlain) s.plainParams.assign(reinterpret_cast<const std::uint8_t*>(&p), reinterpret_cast<const std::uint8_t*>(&p) + sizeof(p));
				if (s.skinMView) s.lastParams.assign(reinterpret_cast<const std::uint8_t*>(&p), reinterpret_cast<const std::uint8_t*>(&p) + sizeof(p));
				ctx->Unmap(g_params, 0);
			}
			if (s.prev && s.drawn) {  // what was drawn last, kept before it's rewritten (the header marks it filled after the first copy)
				const D3D11_BOX all{ 0, 0, 0, s.count * s.stride, 1, 1 };
				ctx->CopySubresourceRegion(s.prev, 0, 16, 0, 0, s.drawn, 0, &all);
				if (!s.prevValid) {
					const std::uint32_t head[4]{ s.stride, 1, s.count, 0 };
					const D3D11_BOX     hb{ 0, 0, 0, 16, 1, 1 };
					ctx->UpdateSubresource(s.prev, 0, &hb, head, 0, 0);
					s.prevValid = true;
				}
			}
			ID3D11ShaderResourceView*  srv[24]{ s.baseView, s.bonesView, s.ringView, s.cagePtsView, s.cageEmbedView, s.cageSkinView, s.cageNbrView, s.vbaseView, s.cageTetView, s.cagePtTetView, s.cagePtPartView, s.cagePartsView, s.cageGridView, s.cageGridPtsView, s.cageModalView, s.modalQView, s.openCView, s.weldDrawn, s.weldBase, g_collide ? s.followOfView : nullptr, nullptr, nullptr, s.fleshVView, s.fleshWView };
			ID3D11UnorderedAccessView* uav[8]{ s.drawnView, s.cageWorldView, s.cageStateView, s.cageSumsView, s.cageGasView, s.skinDView, s.tetCorrView, s.skinMView };
			ctx->CSSetConstantBuffers(0, 1, &g_params);
			ctx->CSSetConstantBuffers(2, 1, &g_dbgCb);
			ctx->CSSetShaderResources(0, 24, srv);
			ctx->CSSetUnorderedAccessViews(0, 8, uav, nullptr);
			SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Prep);
			if (g_mode == 4 && s.cageWorldView && s.cageStateView && s.cageNbrView) {
				const UINT groups = (s.cagePoints + 63) / 64;
				ctx->CSSetShader(g_cage, nullptr, 0);  // inertia and the pull to the bone, before the vertices read them
				ctx->Dispatch(groups, 1, 1);
				SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Inertia);
				if (s.cageTetView && s.cagePtTetView)
					for (int it = 0; it < 8; ++it) {  // the material: 16 Jacobi sweeps, ending in cageWorld
						if (s.tetCorrView && !(g_flags & 0x1000000u)) {  // flags 0x1000000: the old one-pass sweeps (the same numbers, four times the work)
							const UINT tg = (s.cageTets + 63) / 64;
							ctx->CSSetShader(g_tetA, nullptr, 0);
							ctx->Dispatch(tg, 1, 1);
							ctx->CSSetShader(g_gatA, nullptr, 0);
							ctx->Dispatch(groups, 1, 1);
							ctx->CSSetShader(g_tetB, nullptr, 0);
							ctx->Dispatch(tg, 1, 1);
							ctx->CSSetShader(g_gatB, nullptr, 0);
							ctx->Dispatch(groups, 1, 1);
							continue;
						}
						ctx->CSSetShader(g_volA, nullptr, 0);
						ctx->Dispatch(groups, 1, 1);
						ctx->CSSetShader(g_volB, nullptr, 0);
						ctx->Dispatch(groups, 1, 1);
					}
				const auto& cfgNow = SOMBody::Config::Get();
				bool        xpbdRan = false;
				if (cfgNow.xpbd && cfgNow.modal && s.xpbd.Ready()) {  // the soft parts by XPBD (Xpbd.h), over what the springs' points did
					if (!s.xpbdWas) s.xpbd.Reset();
					std::vector<SOMBody::Xpbd::PartMaterial> mats(s.partName.size());
					for (std::size_t k = 0; k < mats.size(); ++k) {
						const auto& nm = s.partName[k];
						const bool  butt = nm == "L butt" || nm == "R butt", belly = nm == "belly", breast = nm == "L breast" || nm == "R breast";
						float       omega = 0.0f;
						for (const auto& mp : s.modal)
							if (mp.part == k && !mp.w.empty()) omega = mp.w[0];
						mats[k] = SOMBody::Xpbd::MaterialFor(nm, butt ? cfgNow.buttWeight : belly ? cfgNow.bellyWeight : breast ? cfgNow.breastWeight : 1.0f, butt ? cfgNow.buttDamping : belly ? cfgNow.bellyDamping : breast ? cfgNow.breastDamping : 1.0f, omega, cfgNow.jolt, cfgNow.travel, cfgNow.firmness);
						// gravity: the world's pull less the share the mesh already shows, which is standing gravity in the part's frame (the chest for
						// breasts, the pelvis below): skin space is the body standing, so its down, turned by the frame's bone, is where that sag points now
						if (mats[k].on) {
							constexpr float kG = 9.81f / 0.014286f;
							const float     sag = std::clamp(butt ? cfgNow.buttSag : belly ? cfgNow.bellySag : cfgNow.breastSag, 0.0f, 1.0f);
							RE::NiPoint3    down{ 0.0f, 0.0f, -1.0f };
							if (auto* data = s.skin ? s.skin->skinData.get() : nullptr; data && s.skin->bones) {
								const char* frameBone = breast ? "NPC Spine2 [Spn2]" : "NPC Pelvis [Pelv]";
								for (std::uint32_t i = 0; i < data->GetBoneCount(); ++i)
									if (s.skin->bones[i] && s.skin->bones[i]->name == frameBone) {
										const RE::NiPoint3 d = (s.skin->bones[i]->world.rotate * data->GetBoneDataSkinToBone(i).rotate) * RE::NiPoint3{ 0.0f, 0.0f, -1.0f };
										if (const float l = d.Length(); l > 1e-4f && std::isfinite(l)) down = d / l;
										break;
									}
							}
							const RE::NiPoint3 pull = RE::NiPoint3{ 0.0f, 0.0f, -kG } - down * (kG * sag);
							mats[k].pull[0] = pull.x, mats[k].pull[1] = pull.y, mats[k].pull[2] = pull.z;
						}
					}
					// the colliders: everyone's hands, limbs and heads as the main shader has them, the body's own arms, then its chest (a
					// breast rolled up lands on it)
					static float ca[SOMBody::Xpbd::kMaxCapsules][4], cb[SOMBody::Xpbd::kMaxCapsules][4];
					std::uint32_t capN = 0;
					const auto    append = [&](const Capsules& a_c) {
                        for (std::uint32_t k = 0; k < a_c.n && k < 96 && capN < SOMBody::Xpbd::kMaxCapsules; ++k, ++capN)
                            std::copy_n(a_c.a[k], 4, ca[capN]), std::copy_n(a_c.b[k], 4, cb[capN]);
					};
					append(a_caps);
					append(a_set.own);
					const std::uint32_t chestAt = capN;
					append(a_set.trunk);
					for (int side = 0; side < 5; ++side) {
						const auto& cp = kCoreParts[side];
						const auto  pi = std::find(s.partName.begin(), s.partName.end(), cp.part) - s.partName.begin();
						if (!s.swing[side].on || pi >= static_cast<std::ptrdiff_t>(mats.size())) continue;
						for (int r = 0; r < 3; ++r) {
							for (int j = 0; j < 3; ++j) mats[pi].coreFrame[r][j] = s.swing[side].world[r][j];
							mats[pi].coreFrame[r][3] = s.swing[side].pivot[r];
						}
						// the core swings back to the pose as the menu says, 0.6 of critical; the deep flesh holds it at 0.01 a substep
						constexpr float kCoreZeta = 0.6f, kCoreHold = 0.01f;
						const float     w0 = 2.0f * std::numbers::pi_v<float> * std::clamp(cfgNow.coreReturn, 0.5f, 4.0f) * cp.springX;
						mats[pi].corePush = cfgNow.corePush;
						mats[pi].coreCone = std::min(std::clamp(cfgNow.coreSwing, 30.0f, 170.0f), cp.maxSwing) * std::numbers::pi_v<float> / 180.0f;
						mats[pi].coreBase = cp.pivot ? 0.0f : 1.0f;
						mats[pi].core[0] = 1.0f, mats[pi].core[1] = w0 * w0, mats[pi].core[2] = 2.0f * kCoreZeta * w0, mats[pi].core[3] = kCoreHold;
					}
					xpbdRan = s.xpbd.Run(ctx, rawDt, mats, a_actor ? a_actor->GetScale() : 1.0f, ca, cb, capN, chestAt, std::min<std::uint32_t>(a_set.thinAt, a_caps.n), std::min<std::uint32_t>(a_set.tightAt, a_caps.n), cfgNow.grip);
				}
				s.xpbdWas = xpbdRan;
				if (!xpbdRan && g_modal && cfgNow.modal && !s.modal.empty() && s.cageModalView && s.modalQView) {
					ctx->CSSetShader(g_modal, nullptr, 0);  // the soft parts by their modes, over what the springs' points did
					ctx->Dispatch(groups, 1, 1);
				}
				SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Material);
				if (s.cageSumsView && s.cageTets) {  // the whole part's give to its contacts
					const UINT zero[4]{};
					ctx->ClearUnorderedAccessViewUint(s.cageSumsView, zero);
					ctx->CSSetShader(g_pPt, nullptr, 0);
					ctx->Dispatch(groups, 1, 1);
					ctx->CSSetShader(g_pApply, nullptr, 0);
					ctx->Dispatch(groups, 1, 1);
				}
				SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Contacts);
				ctx->CSSetShader(g_settle, nullptr, 0);
				ctx->Dispatch(groups, 1, 1);
				SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Settle);
				if (s.cageSumsView && s.cageGasView && s.cageTets) {  // the pressure, all on the GPU: what volume each part has lost, and how much swelling gives it back
					ctx->CSSetShader(g_pU, nullptr, 0);
					ctx->Dispatch(groups, 1, 1);
					ctx->CSSetShader(g_pTet, nullptr, 0);
					ctx->Dispatch((s.cageTets + 63) / 64, 1, 1);
					ctx->CSSetShader(g_pGas, nullptr, 0);
					ctx->Dispatch(1, 1, 1);
				}
				SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Pressure);
				ctx->CSSetShader(g_swayOut, nullptr, 0);
				ctx->Dispatch(groups, 1, 1);
				// diagnostics: how far each part's points moved between readbacks; a pop shows as a large jump in one frame
				SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Sway);
				SOMBody::Perf::Scope zp(SOMBody::Perf::Zone::PopCheck);
				if (!(g_flags & 0x800000u)) {
					if (s.dbg) s.dbg->Release(), s.dbg = nullptr;
					s.dbgPending = false, s.popPrev.clear();
				}
				if (!s.dbg && (g_flags & 0x800000u)) {
					D3D11_BUFFER_DESC dd{ s.cagePoints * 16, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0 };
					Device()->CreateBuffer(&dd, nullptr, &s.dbg);
				}
				if (s.dbg && s.dbgPending) {
					D3D11_MAPPED_SUBRESOURCE dm{};
					if (ctx->Map(s.dbg, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &dm) == S_OK) {
						const auto* q = static_cast<const float*>(dm.pData);
						const auto  frames = static_cast<std::uint64_t>(s.dbgFrame) - s.popAt;
						if (s.popPrev.size() == s.cagePoints * 4ull && frames > 0 && frames <= 8 && s.popPart.size() == s.cagePoints) {
							std::unordered_map<std::string, std::tuple<float, std::uint32_t, float>> worst;
							for (std::uint32_t k = 0; k < s.cagePoints; ++k) {
								if (q[k * 4 + 3] > 0.85f) continue;
								const float dx = q[k * 4] - s.popPrev[k * 4], dy = q[k * 4 + 1] - s.popPrev[k * 4 + 1], dz = q[k * 4 + 2] - s.popPrev[k * 4 + 2];
								const float j = std::sqrt(dx * dx + dy * dy + dz * dz) / frames;
								auto&       w = worst[s.popPart[k]];
								if (j > std::get<0>(w)) w = { j, k, q[k * 4 + 3] };
							}
							for (auto& [part, w] : worst)
								if (std::get<0>(w) > 0.7f && g_frame - s.popLogged >= 3) {
									const auto  k = std::get<1>(w);
									const float ol = std::sqrt(q[k * 4] * q[k * 4] + q[k * 4 + 1] * q[k * 4 + 1] + q[k * 4 + 2] * q[k * 4 + 2]);
									logger::info("softbody pop: f{} {} jumped {:.2f}/frame at point {} (attach {:.2f}, offset {:.2f}), dt {:.4f}, caps {}", g_frame, part, std::get<0>(w), k, std::get<2>(w), ol, rawDt, a_caps.n);
									s.popLogged = g_frame;
								}
						}
						s.popPrev.assign(q, q + s.cagePoints * 4ull);
						s.popAt = s.dbgFrame;
						ctx->Unmap(s.dbg, 0);
						s.dbgPending = false;
					}
				}
				if (s.dbg && !s.dbgPending) {
					ctx->CopyResource(s.dbg, s.cageWorld);
					s.dbgFrame = static_cast<decltype(s.dbgFrame)>(g_frame);
					s.dbgPending = true;
				}
			}
			SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Diagnostics);
			if (smooth) {  // the cage's displacement smoothed over the skin: 24 sweeps, about a cage cell on the breasts' skin
				const UINT vg = (s.count + 63) / 64;
				ctx->CSSetShader(g_skinIn, nullptr, 0);
				ctx->Dispatch(vg, 1, 1);
				for (int it = 0; it < kSmoothPairs; ++it) {
					ctx->CSSetShader(g_smA, nullptr, 0);
					ctx->Dispatch(vg, 1, 1);
					ctx->CSSetShader(g_smB, nullptr, 0);
					ctx->Dispatch(vg, 1, 1);
				}
			}
			SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Smooth);
			ctx->CSSetShader(g_cs, nullptr, 0);
			ctx->Dispatch((s.count + 63) / 64, 1, 1);
			s.plainDeferred = plain && g_deferPlain;
			if (plain && !s.plainDeferred) {  // the plain skin solver over what the place pass put out: the spring, 4 pairs of sweeps (8 colliding), back into the copy
				if (!s.plainWas) {
					const UINT zero[4]{};
					ctx->ClearUnorderedAccessViewUint(s.skinDView, zero);  // move w = 0: each vertex starts at its target
				}
				RunPlain(ctx, s, dt, g_collide ? 8 : 4);
			}
			if (!s.plainDeferred) s.plainWas = plain;
			SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Place);
			if (g_mode >= 2 && s.ringView && !s.plainDeferred) {
				ctx->CSSetShader(g_turn, nullptr, 0);  // reads the pushed positions the dispatch above wrote
				ctx->Dispatch((s.count + 63) / 64, 1, 1);
			}
			SOMBody::Perf::GpuEnd(ctx, SOMBody::Perf::Gpu::Turn);
			ID3D11UnorderedAccessView* none[8]{};
			ctx->CSSetUnorderedAccessViews(0, 8, none, nullptr);  // ours unbound before it's drawn from

			// diagnostics: C:/OCM/capture/dump.txt present = this frame's shapes written out once (rest and drawn vertices, the smoothing's buffer, the
			// triangles round each vertex, the embedding) to C:/OCM/capture/softbody_<shape>.bin, and the file removed. A blocking readback: debug only
			{
				static std::uint64_t dumpCheck = 0, dumpUntil = 0;
				if (g_frame - dumpCheck >= 30) {
					dumpCheck = g_frame;
					std::error_code ec;
					if (std::filesystem::exists("C:/OCM/capture/dump.txt", ec)) {
						std::filesystem::remove("C:/OCM/capture/dump.txt", ec);
						dumpUntil = g_frame + 3;
					}
				}
				if (g_frame < dumpUntil) {
					auto grab = [&](ID3D11Buffer* a_buf) {
						std::vector<std::uint8_t> out;
						if (!a_buf) return out;
						D3D11_BUFFER_DESC bd{};
						a_buf->GetDesc(&bd);
						D3D11_BUFFER_DESC sd{ bd.ByteWidth, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0 };
						ID3D11Buffer* st = nullptr;
						if (FAILED(Device()->CreateBuffer(&sd, nullptr, &st)) || !st) return out;
						ctx->CopyResource(st, a_buf);
						D3D11_MAPPED_SUBRESOURCE m{};
						if (ctx->Map(st, 0, D3D11_MAP_READ, 0, &m) == S_OK) {
							out.assign(static_cast<const std::uint8_t*>(m.pData), static_cast<const std::uint8_t*>(m.pData) + bd.ByteWidth);
							ctx->Unmap(st, 0);
						}
						st->Release();
						return out;
					};
					std::string fn = s.name;
					for (auto& ch : fn)
						if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
					if (std::ofstream f("C:/OCM/capture/softbody_" + fn + ".bin", std::ios::binary); f) {
						const std::vector<std::uint8_t> bufs[5]{ grab(s.base), grab(s.drawn), grab(s.skinD), grab(s.ring), grab(s.cageEmbed) };
						const std::uint32_t head[8]{ 0x50534F44u, s.count, s.stride, static_cast<std::uint32_t>(bufs[0].size()), static_cast<std::uint32_t>(bufs[1].size()),
							static_cast<std::uint32_t>(bufs[2].size()), static_cast<std::uint32_t>(bufs[3].size()), static_cast<std::uint32_t>(bufs[4].size()) };
						f.write(reinterpret_cast<const char*>(head), sizeof(head));
						for (auto& b : bufs) f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
						const auto cbuf = grab(g_params);  // after them: the constants (the hands' and shafts' capsules), size first
						const auto cbn = static_cast<std::uint32_t>(cbuf.size());
						f.write(reinterpret_cast<const char*>(&cbn), 4), f.write(reinterpret_cast<const char*>(cbuf.data()), static_cast<std::streamsize>(cbuf.size()));
						// then the cage, each size first: rest points (skin space), state (position, velocity, anchor, scratch per point: world), grids, parts,
						// each point's part (replaying the shaft's map offline needs where the ways in's middle lines are this frame)
						for (auto* cbx : { s.cagePts, s.cageState, s.cageGrid, s.cageParts, s.cagePtPart }) {
							const auto bx = grab(cbx);
							const auto bn = static_cast<std::uint32_t>(bx.size());
							f.write(reinterpret_cast<const char*>(&bn), 4), f.write(reinterpret_cast<const char*>(bx.data()), static_cast<std::streamsize>(bx.size()));
						}
						logger::info("softbody dump: {} ({} vertices, flags {}) f{}", s.name, s.count, flagsNow, g_frame);
					}
				}
			}

			// diagnostics: a sequence for the offline harness (tools/softbody-sim). C:/OCM/capture/capture.txt present = the next kCapFrames
			// frames of every shape written to C:/OCM/capture/seq/<shape>/: once its rest vertices, triangles and opening coordinates (static.bin),
			// then each frame its drawn vertices, each vertex's skin (the three rows the shader skinned it by) and the frame's parameters (the
			// shafts among them). Blocking readbacks: debug only
			{
				constexpr std::uint64_t kCapFrames = 150;
				static std::uint64_t    capCheck = 0;
				auto&                   capStart = g_capStart;
				auto&                   capUntil = g_capUntil;
				if (g_frame - capCheck >= 30) {
					capCheck = g_frame;
					std::error_code ec;
					if (std::filesystem::exists("C:/OCM/capture/capture.txt", ec)) {
						std::filesystem::remove("C:/OCM/capture/capture.txt", ec);
						std::filesystem::remove_all("C:/OCM/capture/seq", ec);
						capStart = g_frame + 2, capUntil = capStart + kCapFrames;
						logger::info("softbody capture: {} frames from f{}", kCapFrames, capStart);
					}
				}
				if (g_frame < capUntil && !s.skinMView && s.count) {  // ready for the next frame
					D3D11_BUFFER_DESC bd{ s.count * 64, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16 };
					Device()->CreateBuffer(&bd, nullptr, &s.skinM);
					if (s.skinM) Device()->CreateUnorderedAccessView(s.skinM, nullptr, &s.skinMView), Util::SetResourceName(s.skinM, "SoftBody::Capture skin");
				}
				if (g_frame >= capUntil && s.skinMView) Drop(s.skinMView), Drop(s.skinM);
				if (g_frame >= capStart && g_frame < capUntil && s.skinM && s.drawn && !s.plainDeferred) CaptureWrite(s, ctx, rawDt);  // a body waiting on its vagina: written once it's finished (FinishBody)
			}

			ctx->CSSetShader(oldCs, nullptr, 0);
			ctx->CSSetConstantBuffers(0, 1, &oldCb);
			ctx->CSSetConstantBuffers(2, 1, &oldDbg), Drop(oldDbg);
			ctx->CSSetShaderResources(0, 14, oldSrv);
			{ ID3D11ShaderResourceView* none[10]{}; ctx->CSSetShaderResources(14, 10, none); }
			ctx->CSSetUnorderedAccessViews(0, 7, oldUav, nullptr);
			ctx->IASetVertexBuffers(0, 2, oldVb, oldStride, oldOffset);
			Drop(oldCs), Drop(oldCb), Drop(oldUav[0]), Drop(oldUav[1]), Drop(oldUav[2]), Drop(oldUav[3]), Drop(oldUav[4]), Drop(oldUav[5]), Drop(oldUav[6]), Drop(oldVb[0]), Drop(oldVb[1]);
			for (auto*& v : oldSrv) Drop(v);
		}

		// BSShader::SetupGeometry (vtable slot 6) on the lit and the utility (shadow, depth) shaders: every draw of
		// a shape passes here before its buffers are bound
		template <int Which>
		struct SetupGeometry
		{
			static void thunk(RE::BSShader* a_this, RE::BSRenderPass* a_pass, std::uint32_t a_flags)
			{
				if (a_pass && a_pass->geometry) BeforeDraw(a_pass->geometry);
				func(a_this, a_pass, a_flags);
			}
			static inline REL::Relocation<decltype(thunk)> func;
		};
	}

	bool HasCage(RE::Actor* a_actor)
	{
		if (!a_actor) return false;
		std::scoped_lock l(g_cagedLock);
		return g_caged.contains(a_actor->GetFormID());
	}

	void Install()
	{
		REL::Relocation<std::uintptr_t> lit{ RE::VTABLE_BSLightingShader[0] };
		SetupGeometry<0>::func = lit.write_vfunc(0x6, SetupGeometry<0>::thunk);
		REL::Relocation<std::uintptr_t> util{ RE::VTABLE_BSUtilityShader[0] };
		SetupGeometry<1>::func = util.write_vfunc(0x6, SetupGeometry<1>::thunk);
		logger::info("softbody: hooked shader geometry setup (lit, utility)");
		StartShaders();  // compiled now, in the background, so they are ready long before a body is taken up
	}

	// the lit VS's previous vertices (Lighting.hlsl, t121): a held shape's own for its draws, none for everyone else's
	static constexpr UINT kPrevSlot = 121;
	static bool          g_prevBound = false;  // render thread only
	static void          BindPrev(ID3D11ShaderResourceView* a_view)
	{
		if (!a_view && !g_prevBound) return;
		Context()->VSSetShaderResources(kPrevSlot, 1, &a_view);
		g_prevBound = a_view != nullptr;
	}

	void BeforeDraw(RE::BSGeometry* a_geom)
	{
		if (!g_active) {  // the common case, without the lock
			BindPrev(nullptr);
			return;
		}
		std::scoped_lock l(g_lock);
		for (auto& h : g_held)
			for (auto& s : h->sw.shapes) {
				if (s.geom != a_geom) continue;
				// a genital shape reads the body's solved cage: the body steps first this frame, whichever of them is drawn first
				std::vector<Shape*> order;
				Shape *pairB = nullptr, *pairV = nullptr;
				for (auto& o : h->sw.shapes)
					if (o.split) pairB = &o;
					else if (o.name == "3BA_Vagina" && o.weldDrawn && o.openCView) pairV = &o;  // 3BA only for now
				const bool pair = pairB && pairV && pairB->followOfView && SOMBody::Config::Get().plainSkin && g_mode == 4;
				if (pair) {  // collide mode: the body to its place pass, the vagina, then the body's plain passes, whichever is drawn first
					if (pairB->frame != g_frame) order.push_back(pairB);
					if (pairV->frame != g_frame) order.push_back(pairV);
					if (&s != pairB && &s != pairV) order.push_back(&s);  // another of the body's shapes (the anus)
				} else {
					if (IsRider(s.name))
						for (auto& o : h->sw.shapes)
							if ((o.cagePoints || o.lean) && o.frame != g_frame) order.push_back(&o);  // lean: a body with no lattice steps first too
					order.push_back(&s);
				}
				for (Shape* sp : order) {
				Shape& x = *sp;
				if (x.frame != g_frame) {
					x.frame = g_frame;
					auto                 actor = h->sw.actor.get();
					SOMBody::Perf::Scope z(SOMBody::Perf::Zone::SoftDraw);
					// gathered once a frame per body (its shapes all collide with the same capsules)
					static std::vector<std::pair<const Held*, std::uint64_t>> at;
					static std::vector<CapsuleSet>                           sets;
					std::size_t k = 0;
					while (k < at.size() && at[k].first != h.get()) ++k;
					if (k == at.size()) {
						if (at.size() >= 16) at.clear(), sets.clear(), k = 0;  // bodies long gone
						at.push_back({ h.get(), 0 }), sets.emplace_back();
					}
					if (at[k].second != g_frame || g_frame == 0) {
						SOMBody::Perf::Scope zc(SOMBody::Perf::Zone::Capsules);
						// nothing presses the flesh unless contact is on: no capsules, so neither the modes nor the skin are pushed
						sets[k] = SOMBody::Config::Get().contact ? CapsulesFor(actor.get()) : CapsuleSet{};
						at[k].second = g_frame;
					}
					g_deferPlain = pair && &x == pairB, g_collide = pair && &x == pairV;
					Update(x, sets[k], actor.get());
					g_deferPlain = false, g_collide = false;
				}
				}
				if (pair && pairB->plainDeferred && pairV->frame == g_frame) FinishBody(*pairB, *pairV);
				// this body's own copy, for this draw (see SlotUse)
				if (s.slot && s.drawn) Point(s.slot, s.drawn);
				if (s.slot) {
					if (s.cutIB && !SOMBody::Config::Get().plainSkin) PointIB(s.slot, s.cutIB);
					else if (auto it = g_slots.find(s.slot); it != g_slots.end() && it->second.originalIB) PointIB(s.slot, it->second.originalIB);
				}
				BindPrev(s.prevValid ? s.prevView : nullptr);
				return;
			}
		BindPrev(nullptr);
		// not a held shape. If it draws through a slot a held body uses (another actor on the same mesh), it gets the game's buffer
		if (g_slots.empty()) return;
		auto* skin = a_geom->GetGeometryRuntimeData().skinInstance.get();
		auto* part = skin ? skin->skinPartition.get() : nullptr;
		if (!part || part->numPartitions == 0 || !part->partitions[0].buffData) return;
		if (auto it = g_slots.find(part->partitions[0].buffData); it != g_slots.end()) {
			if (it->second.original) Point(it->first, it->second.original);
			if (it->second.originalIB) PointIB(it->first, it->second.originalIB);
		}
	}

	void Swap(RE::Actor* a_actor, int a_mode)
	{
		std::scoped_lock l(g_lock);
		g_want = { a_actor ? a_actor->CreateRefHandle() : RE::ActorHandle{}, a_mode };
	}

	bool Swapped()
	{
		std::scoped_lock l(g_lock);
		for (auto& h : g_held)
			if (!h->sw.shapes.empty()) return true;
		return false;
	}

	int BodyCount()
	{
		std::scoped_lock l(g_lock);
		return static_cast<int>(g_held.size());
	}

	void Forget()
	{
		std::scoped_lock l(g_lock);
		if (!g_held.empty()) logger::info("softbody: game loading, our copies dropped (the old bodies go with it)");
		for (auto& h : g_held) Restore(h->sw, true);  // still held, so their slots are safe to hand back
		g_held.clear();
		g_manual = {};
		g_active = false;
		{
			std::scoped_lock cl(g_cagedLock);
			g_caged.clear();
		}
		g_want.reset();
	}

	// once a frame, at Present: what was asked from the menu, and keeping hold of the actor's shapes as they come
	// and go (a morph, outfit change, death or dismemberment rebuilding them, the actor unloading and coming back)
	namespace
	{
		std::uint64_t                                         g_gen = 0;
		struct Built
		{
			std::uint64_t                        gen;
			std::shared_ptr<const Cage::Result>  cage;
			std::vector<Modal::Part>             modes;
			bool                                 upgrade{ false };  // the breasts' hyperelastic modes, for the cage already delivered
		};
		std::vector<Built> g_built;  // finished builds, each for the take-up it came from


		void CageWork()
		{
			for (auto& h : g_held) for (auto& s : h->sw.shapes) {
				if (!s.gen) s.gen = ++g_gen;
				if (!s.staging || !s.cageIn) continue;
				D3D11_MAPPED_SUBRESOURCE m{};
				if (Context()->Map(s.staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &m) != S_OK) continue;  // not there yet
				s.cageIn->verts.assign(static_cast<const std::uint8_t*>(m.pData), static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(s.count) * s.stride);
				Context()->Unmap(s.staging, 0);
				h->builtSum = ShapeSum(s.cageIn->verts.data(), s.count, s.stride);
				std::vector<Cage::Input::Extra> extras;
				bool                            ready = true;
				for (auto& o : h->sw.shapes) {
					if (&o == &s || !o.staging) continue;
					D3D11_MAPPED_SUBRESOURCE mo{};
					if (Context()->Map(o.staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mo) != S_OK) { ready = false; break; }
					const auto* bytes = static_cast<const std::uint8_t*>(mo.pData);
					extras.push_back({ o.name, std::vector<std::uint8_t>(bytes, bytes + static_cast<std::size_t>(o.count) * o.stride), o.stride, o.count, o.tris, o.skinAt, o.boneNames });
					TearTake(o, bytes);
					Context()->Unmap(o.staging, 0);
				}
				if (!ready) continue;
				s.cageIn->extras = std::move(extras);
				Drop(s.staging);
				float unit = 0.014286f;  // metres per skin unit, at the actor's scale
				// the actor's scale in steps of 2%: two actors a hair apart in height share their solved modes
				if (auto a = h->sw.actor.get()) unit *= std::round(a->GetScale() * 50.0f) / 50.0f;
				if (s.buildStop) s.buildStop->store(true);  // one build per shape: an older one for it stops
				s.buildStop = std::make_shared<std::atomic<bool>>(false);
				std::thread([in = std::move(s.cageIn), gen = s.gen, unit, stop = s.buildStop] {
					struct Running  // counted for the HUD's bar while it runs, however it ends
					{
						Running()
						{
							if (g_buildsRunning.fetch_add(1) == 0) g_buildsSince.store(std::chrono::steady_clock::now().time_since_epoch().count());
							g_buildStage.store(0);
						}
						~Running() { g_buildsRunning.fetch_sub(1); }
					} running;
					// one body at a time: each build already spreads over several cores, and several at once starved the game
					static std::mutex gate;
					std::scoped_lock  turn(gate);
					if (stop->load()) return;
					auto r = std::make_shared<const Cage::Result>(Cage::Build(*in));
					if (stop->load()) return;
					// the XPBD solver needs only the cage: the body is taken up now, and its modes (for the modal solver) follow
					const bool early = SOMBody::Config::Get().xpbd;
					if (early) {
						std::scoped_lock l(g_lock);
						g_built.push_back({ gen, r, {} });
					}
					g_buildStage.store(1);
					bool pending = false;
					auto modes = Modal::Solve(*r, unit, Modal::Tissue{}, stop.get(), &pending);
					if (stop->load()) return;
					{
						std::scoped_lock l(g_lock);
						// the early cage not taken up yet (the modes were in the cache): they go with it
						auto it = early ? std::ranges::find_if(g_built, [&](const Built& b) { return b.gen == gen && b.cage == r && !b.upgrade; }) : g_built.end();
						if (it != g_built.end()) it->modes = std::move(modes);
						else g_built.push_back({ gen, r, std::move(modes), early });
					}
				}).detach();
			}
			if (g_built.empty()) return;
			auto [gen, kept, modes, upgrade] = std::move(g_built.back());
			g_built.pop_back();  // one a frame
			if (upgrade) {
				// the breasts' hyperelastic modes in place of their quick ones, on the cage they were solved for (if the shape
				// still has it: rebuilt or gone since, they're dropped)
				for (auto& h : g_held) for (auto& s : h->sw.shapes) {
					if (s.gen != gen || h->cage != kept) continue;
					auto merged = h->modes ? *h->modes : std::vector<Modal::Part>{};
					for (auto& nm : modes) {
						auto it = std::ranges::find_if(merged, [&](const Modal::Part& p) { return p.part == nm.part; });
						if (it != merged.end()) *it = std::move(nm);
						else merged.push_back(std::move(nm));
					}
					auto keptModes = std::make_shared<const std::vector<Modal::Part>>(std::move(merged));
					h->modes = keptModes;
					MakeModes(s, *kept, *keptModes);
					logger::info("modal: {}: {} parts' modes added to the cage already in use", s.name, h->modes->size());
					return;
				}
				return;
			}
			for (auto& h : g_held) for (auto& s : h->sw.shapes) {
				if (s.gen != gen) continue;
				const Cage::Result& r = *kept;
				// its flesh in real units: each tetrahedron's volume (skin space, 1 unit ~ 1.4286 cm), a quarter to each corner, at
				// tissue density (fat ~950 kg/m3); the moving share is what's on the points not riding the bone. Against the
				// springs' measure of the same part (the closed skin volume) this checks the cage holds what the skin does
				float scale = 1.0f;
				if (auto a = h->sw.actor.get()) scale = a->GetScale();
				constexpr float kM3 = 0.014286f * 0.014286f * 0.014286f, kRho = 950.0f;
				for (auto& pt : r.parts) {
					double vol = 0.0, moving = 0.0;
					for (auto t = pt.firstTet; t < pt.firstTet + pt.tets && t < r.tets.size(); ++t) {
						const auto& T = r.tets[t];
						auto        P = [&](int c) { const auto& q = r.points[T[c]]; return RE::NiPoint3{ q[0], q[1], q[2] }; };
						const auto  e1 = P(1) - P(0), e2 = P(2) - P(0), e3 = P(3) - P(0);
						const double v = std::abs(e1.Dot(e2.Cross(e3))) / 6.0;
						vol += v;
						for (int c = 0; c < 4; ++c)
							if (r.points[T[c]][3] <= 0.85f) moving += v * 0.25;
					}
					const double s3 = double(scale) * scale * scale;
					logger::info("cage: {}: {} points ({} moving), {} tetrahedra, {} vertices, cell {:.2f}; flesh {:.2f} L, {:.2f} kg ({:.2f} kg moving, actor scale {:.2f})", pt.name, pt.points, pt.moving, pt.tets, pt.vertices, pt.cell,
						vol * s3 * kM3 * 1000.0, vol * s3 * kM3 * kRho, moving * s3 * kM3 * kRho, scale);
				}
					logger::info("cage: {} built in {:.0f} ms ({} points, {} vertices outside every tetrahedron; canal: {} cells of air, {} points split)", s.name, r.ms, r.points.size(), r.unplaced, r.carved, r.split);
				// debug: the cage as built, for offline work on it (only while C:/OCM/capture/dump_cage exists). Little-endian:
				// u32 points, tets, parts; points (x, y, z, depth) f32; tets 4 u32; per part: u32 name length, name, first point,
				// points, first tet, tets, f32 cell
				if (std::error_code none; std::filesystem::exists("C:/OCM/capture/dump_cage", none)) {
					if (std::ofstream f(fmt::format("C:/OCM/capture/cage_{}.bin", s.name), std::ios::binary); f) {
						auto u32 = [&](std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
						u32(static_cast<std::uint32_t>(r.points.size())), u32(static_cast<std::uint32_t>(r.tets.size())), u32(static_cast<std::uint32_t>(r.parts.size()));
						f.write(reinterpret_cast<const char*>(r.points.data()), r.points.size() * 16);
						f.write(reinterpret_cast<const char*>(r.tets.data()), r.tets.size() * 16);
						for (auto& pt : r.parts) {
							u32(static_cast<std::uint32_t>(pt.name.size()));
							f.write(pt.name.data(), pt.name.size());
							u32(pt.firstPoint), u32(pt.points), u32(pt.firstTet), u32(pt.tets);
							f.write(reinterpret_cast<const char*>(&pt.cell), 4);
						}
						logger::info("cage: {} written to C:/OCM/capture", s.name);
					}
				}
				auto keptModes = std::make_shared<const std::vector<Modal::Part>>(std::move(modes));
				h->cage = kept, h->modes = keptModes, h->cageCount = s.count;
				MakeCage(s, *kept);
				MakeModes(s, *kept, *keptModes);
				ShareCage(h->sw, *kept);
				return;
			}
		}
	}

	namespace
	{
		// the buffer is a held body's own copy, drawn through this slot
		bool Ours(const RE::BSGraphics::TriShape* a_slot, const ID3D11Buffer* a_buffer)
		{
			for (auto& h : g_held)
				for (auto& s : h->sw.shapes)
					if (s.slot == a_slot && s.drawn == a_buffer) return true;
			return false;
		}
	}

	void Reshaped(RE::Actor* a_actor)
	{
		if (!a_actor) return;
		FitDirty(a_actor->GetFormID());  // a partner's limbs are measured again too
		std::scoped_lock l(g_reshapeLock);
		g_reshaped.push_back(a_actor->GetFormID());
	}

	namespace
	{
		// on the game's thread (an SKSE task): the loaded actors near the camera. A candidate is grown, alive, nude (nothing worn in
		// the body slot: clothes don't follow the flesh yet) and on a body we know; the player first, then nearest first
		void Gather(float a_range)
		{
			std::vector<Candidate>       cands;
			std::vector<RE::ActorHandle> around;
			auto*                        player = RE::PlayerCharacter::GetSingleton();
			RE::NiPoint3                 eye = player ? player->GetPosition() : RE::NiPoint3{};
			if (auto* cam = RE::PlayerCamera::GetSingleton(); cam && cam->cameraRoot) eye = cam->cameraRoot->world.translate;
			const float reach = a_range * kDropRange;
			auto        look = [&](RE::Actor* a_actor) {
				if (!a_actor || a_actor->IsDisabled() || !a_actor->Get3D()) return;
				const float d = a_actor->GetPosition().GetDistance(eye);
				if (d > reach + kTouchRange) return;
				auto handle = a_actor->CreateRefHandle();
				around.push_back(handle);
				if (d > reach || a_actor->IsDead() || a_actor->IsChild()) return;
				if (a_actor->GetWornArmor(RE::BGSBipedObjectForm::BipedObjectSlot::kBody, true)) return;
				if (FindShapes(a_actor).empty()) return;
				cands.push_back({ handle, a_actor == player ? 0.0f : d });
			};
			look(player);
			if (auto* lists = RE::ProcessLists::GetSingleton())
				for (auto& h : lists->highActorHandles)
					if (auto a = h.get(); a && a.get() != player) look(a.get());
			std::ranges::sort(cands, {}, &Candidate::dist);
			{
				std::scoped_lock nl(g_nearLock);
				g_candidates = std::move(cands), g_near = std::move(around);
			}
			g_gathering = false;
		}
	}

	void OnPresent()
	{
		std::scoped_lock l(g_lock);
		++g_frame;
		CageWork();
		{
			std::vector<RE::FormID> got;
			{
				std::scoped_lock rl(g_reshapeLock);
				got.swap(g_reshaped);
			}
			for (auto id : got)
				for (auto& hp : g_held)
					if (auto a = hp->sw.actor.get(); a && a->GetFormID() == id) {
						hp->reshapeAt = g_frame, hp->reshapeSum = 0;
						logger::info("softbody: {:08X} got a new OBody preset: its cage is built again once the shape settles", id);
					}
		}
		if (g_want) {
			auto [who, mode] = *g_want;
			g_want.reset();
			g_mode = mode;
			g_manual = who;
		}
		// who should be held (checked every half second): the menu's actor, and the nude bodies nearest the camera, up to the cap
		if (g_frame % 30 == 0 || g_frame < 2) {
			const auto& cfg = SOMBody::Config::Get();
			if (!g_gathering.exchange(true)) {
				if (auto* task = SKSE::GetTaskInterface())
					task->AddTask([range = cfg.range]() { Gather(range); });
				else
					g_gathering = false;
			}
			std::vector<RE::ActorHandle> want;
			if (g_manual) want.push_back(g_manual);
			if (cfg.nearby) {
				std::vector<Candidate> cands;
				{
					std::scoped_lock nl(g_nearLock);
					cands = g_candidates;
				}
				const std::size_t slots = std::size_t(std::max(0.0f, std::round(cfg.maxBodies))) - std::min<std::size_t>(want.size(), std::size_t(std::max(0.0f, std::round(cfg.maxBodies))));
				// those held keep their place while they stay in the drop range; new ones come in nearest first, and only push a held one
				// out when they're under half its distance (so two actors at about the same distance don't swap back and forth)
				std::vector<Candidate> pick;
				for (auto& c : cands)
					if (c.actor != g_manual && std::ranges::any_of(g_held, [&](auto& h) { return h->sw.actor == c.actor; })) pick.push_back(c);
				std::ranges::sort(pick, {}, &Candidate::dist);
				if (pick.size() > slots) pick.resize(slots);
				for (auto& c : cands) {
					if (c.actor == g_manual || c.dist > cfg.range || std::ranges::any_of(pick, [&](auto& p) { return p.actor == c.actor; })) continue;
					if (std::ranges::any_of(g_held, [&](auto& h) { return h->sw.actor == c.actor; })) continue;  // held, but past the cap now
					if (pick.size() < slots) pick.push_back(c);
					else if (!pick.empty() && c.dist < 0.5f * pick.back().dist) pick.back() = c;
					else continue;
					std::ranges::sort(pick, {}, &Candidate::dist);
				}
				for (auto& c : pick) want.push_back(c.actor);
			}
			if (cfg.nearby && want.size() > (g_manual ? 1u : 0u) && g_mode != 4) g_mode = 4;
			std::erase_if(g_held, [&](auto& h) {
				if (std::ranges::find(want, h->sw.actor) != want.end()) return false;
				Restore(h->sw, true);
				logger::info("softbody: let go of an actor (dressed, out of range, past the cap, or deselected)");
				return true;
			});
			for (auto& w : want) {
				if (std::ranges::any_of(g_held, [&](auto& h) { return h->sw.actor == w; })) continue;
				auto actor = w.get();
				if (!actor) continue;
				auto h = std::make_unique<Held>();
				Start(h->sw, actor.get(), h->cage, h->cageCount, h->modes);
				h->sw.actor = w;
				h->root = actor->Get3D();
				if (h->sw.shapes.empty()) logger::info("softbody: {:08X} has no body we know loaded yet; taken up when it has", actor->GetFormID());
				g_held.push_back(std::move(h));
			}
		}
		g_active = !g_held.empty();
		{
			std::unordered_set<RE::FormID> caged;
			for (auto& hp : g_held) {
				auto actor = hp->sw.actor.get();
				if (actor && std::ranges::any_of(hp->sw.shapes, [](const Shape& x) { return x.cagePoints > 0 && !x.partBone.empty(); })) caged.insert(actor->GetFormID());
			}
			std::scoped_lock cl(g_cagedLock);
			g_caged = std::move(caged);
		}
		for (auto& hp : g_held) {
			auto& h = *hp;
			auto  actor = h.sw.actor.get();
			if (!actor || actor->IsDisabled() || actor->IsDeleted()) {
				if (!h.sw.shapes.empty()) Restore(h.sw, true), logger::info("softbody: actor gone, let go");
				h.root = nullptr;
				continue;  // dropped at the next half-second check
			}
			// cheap and safe each frame: are the held shapes still the actor's, attached, and drawing from our copy
			auto*       root = actor->Get3D();
			// nothing to take up in this 3D yet: looked at again every two seconds (undressing brings the body in under the
			// same root, so waiting for a new root missed it)
			if (h.sw.shapes.empty() && root && root == h.emptyRoot && g_frame - h.lastSearch < 120) continue;
			const char* why = h.sw.shapes.empty() ? "no shapes" : !root ? "no 3D" : root != h.root ? "new 3D root" : nullptr;
			for (auto& sh : h.sw.shapes) {
				if (why) break;
				auto& rd = sh.geom->GetGeometryRuntimeData();
				if (!sh.geom->parent) why = "shape detached";
				else if (rd.skinInstance.get() != sh.skin) why = "new skin instance";
				else if (auto* np = sh.skin->skinPartition.get(); np != sh.keepPart.get()) {
					// the game rebuilt the shape's skin partition (morphs being reapplied): when it has the same layout,
					// the old one gets the game's buffer back and the new one draws from our copy; the cage and its
					// motion carry on (a full take-up reset the jiggle and the dents, 44 times in one session)
					auto* old = sh.keepPart.get();
					bool  fits = np && old && np->numPartitions == 1 && old->numPartitions == 1 && np->vertexCount == sh.count &&
					            np->partitions[0].buffData && np->partitions[0].buffData->vertexBuffer &&
					            np->partitions[0].vertexDesc.GetSize() == sh.stride &&
					            np->partitions[0].numBones == sh.palette.size();
					D3D11_BUFFER_DESC a{}, b{};
					if (fits) {
						reinterpret_cast<ID3D11Buffer*>(np->partitions[0].buffData->vertexBuffer)->GetDesc(&a);
						sh.original->GetDesc(&b);
						fits = a.ByteWidth == b.ByteWidth;
					}
					if (!fits) { why = "new skin partition (new layout)"; break; }
					Detach(sh, true);  // the old slot: the game's own again
					Attach(sh, np->partitions[0].buffData);
					h.reshapeAt = g_frame, h.reshapeSum = 0;  // morphs reapplied: the cage is built again if the shape really changed
					sh.palette.assign(np->partitions[0].bones, np->partitions[0].bones + np->partitions[0].numBones);
					sh.keepPart.reset(np);
					if (++h.readopted % 50 == 1) logger::info("softbody: {} new skin partition taken over in place ({} times)", sh.name, h.readopted);
				}
				else if (auto* now = reinterpret_cast<ID3D11Buffer*>(sh.slot->vertexBuffer); now != sh.original && !Ours(sh.slot, now)) {
					// the slot holds neither the game's buffer as we knew it nor any held body's copy: the game put a new vertex buffer
					// in (a rewrite of its own). The shape is the same, so it becomes the source of every body drawing through the slot;
					// the cage and its motion carry on
					D3D11_BUFFER_DESC a{}, b{};
					if (now) now->GetDesc(&a);
					if (sh.original) sh.original->GetDesc(&b);
					if (!now || a.ByteWidth != b.ByteWidth) { why = "vertex buffer replaced (new size)"; break; }
					if (auto it = g_slots.find(sh.slot); it != g_slots.end()) {
						Drop(it->second.original);
						it->second.original = now, now->AddRef();
					}
					for (auto& other : g_held)
						for (auto& os : other->sw.shapes)
							if (os.slot == sh.slot) Drop(os.original), os.original = now, now->AddRef();
					h.reshapeAt = g_frame, h.reshapeSum = 0;  // the cage is built again if the shape really changed
					if (++h.readopted % 50 == 1) logger::info("softbody: {} vertex buffer taken back ({} times)", sh.name, h.readopted);
				}
			}
			// a new OBody preset: once the body's shape (the game's own copy of its vertices, on the CPU) has held still a quarter of a second,
			// its cage is built again, unless it's the shape the cage was built from (the same preset again). Given up on after ten seconds
			if (!why && h.reshapeAt && g_frame - h.reshapeAt >= 15 && (g_frame - h.reshapeAt) % 15 == 0) {
				const Shape* body = nullptr;
				for (auto& sh : h.sw.shapes)
					if (sh.name == "3BA" && sh.slot && sh.slot->rawVertexData) body = &sh;
				if (!body || g_frame - h.reshapeAt > 600) h.reshapeAt = 0;
				else if (const auto sum = ShapeSum(body->slot->rawVertexData, body->count, body->stride); sum != h.reshapeSum) h.reshapeSum = sum;
				else {
					h.reshapeAt = 0;
					if (sum != h.builtSum) why = "new OBody preset", h.cage.reset(), h.modes.reset(), h.cageCount = 0;  // a fresh build, not the old cage back
				}
			}
			if (!why) continue;
			if (!h.sw.shapes.empty()) logger::info("softbody: {:08X} body rebuilt or away ({})", actor->GetFormID(), why);
			if (!h.sw.shapes.empty()) {
				const auto handle = h.sw.actor;
				Restore(h.sw, true);  // held: their slots are still real, so the game's buffers go back
				h.sw.actor = handle;
				logger::info("softbody: looking for it again");
			}
			h.root = nullptr;
			// the search walks the actor's scene graph: never mid-rebuild, so it's queued onto the main thread's task
			// pass, at most every half second, and only once the actor says its 3D is loaded
			if (h.searching || g_frame - h.lastSearch < 30) continue;
			h.searching = true, h.lastSearch = g_frame;
			SKSE::GetTaskInterface()->AddTask([handle = h.sw.actor] {
				std::scoped_lock l(g_lock);
				auto it = std::ranges::find_if(g_held, [&](auto& x) { return x->sw.actor == handle; });
				if (it == g_held.end()) return;
				auto& h = **it;
				h.searching = false;
				auto a = handle.get();
				if (!a || !a->Is3DLoaded() || !h.sw.shapes.empty()) return;
				Start(h.sw, a.get(), h.cage, h.cageCount, h.modes);
				h.sw.actor = handle;
				if (!h.sw.shapes.empty()) {
					h.root = a->Get3D(), h.emptyRoot = nullptr;
					logger::info("softbody: copy taken up again");
				} else {
					if (h.emptyRoot != a->Get3D())
						logger::info("softbody: {:08X} has no body we know in its 3D (dressed?); looked at again every two seconds", a->GetFormID());
					h.emptyRoot = a->Get3D();
				}
			});
		}
	}
}
