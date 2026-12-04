#include "BloodAndDirt.h"

#include "Globals.h"
#include "RE/B/bhkPickData.h"
#include "State.h"
#include "Utils/DebugSection.h"
#include "Utils/UI.h"

#define I18N_KEY_PREFIX "feature.blood_and_dirt."

NLOHMANN_DEFINE_TYPE_NON_INTRUSIVE_WITH_DEFAULT(
	BloodAndDirt::Settings,
	Enabled,
	IncludeNPCs,
	BloodStrength,
	DirtStrength,
	DirtRate,
	BloodDryTime,
	BloodOnAttacker,
	WaterWashes,
	RainWashes,
	MaxDistance)

namespace
{
	constexpr uint32_t kPerDrawSlot = 9;
	constexpr uint32_t kRecordType = 'GRIM';
	constexpr uint32_t kRecordVersion = 3;
	constexpr uint32_t kSplatFloats = 10;
	constexpr uint32_t kLegacySplatFloats = 7;
	constexpr float kMaxDeltaTime = 0.1f;
	constexpr float kMaxGameHourStep = 24.0f;
	constexpr float kDirtHoursToFull = 6.0f;
	constexpr float kDirtMinTimescale = 20.0f;
	constexpr float kSplatInset = 0.04f;
	constexpr float kSplatRadius = 0.05f;
	constexpr float kSplatHeavyRadius = 0.07f;
	constexpr float kSpatterRadius = 0.045f;
	constexpr float kHitCoat = 0.08f;
	constexpr float kHeavyHitCoat = 0.12f;
	constexpr float kHitGrime = 0.07f;
	constexpr float kLogInterval = 5.0f;
	constexpr float kBloodFadeHours = 72.0f;
	constexpr float kSwimCleanTime = 3.0f;
	constexpr float kWadeCleanTime = 6.0f;
	constexpr float kRainDirtCleanTime = 120.0f;
	constexpr float kRainBloodCleanTime = 75.0f;
	constexpr float kRainCheckInterval = 1.5f;
	constexpr float kSkyRayLength = 3000.0f;
	constexpr float kActorSkipDistance = 40.0f;
	constexpr uint32_t kMaxActorSkips = 4;
	constexpr float kForgetSeconds = 120.0f;
	constexpr float kVisibleThreshold = 0.01f;
	constexpr float kAttackerSpatterReach = 220.0f;

	bool IsFinite(const RE::NiPoint3& a_point)
	{
		return std::isfinite(a_point.x) && std::isfinite(a_point.y) && std::isfinite(a_point.z);
	}

	float ActorHeight(RE::Actor* a_actor)
	{
		const float height = a_actor->GetHeight();
		return std::isfinite(height) && height > 16.0f ? height : 128.0f;
	}

	float BindScale(RE::Actor* a_actor)
	{
		const auto root = a_actor->Get3D(false);
		const float scale = root ? root->world.scale : a_actor->GetScale();
		return std::isfinite(scale) && scale > 0.05f ? scale : 1.0f;
	}

	float BindHeight(RE::Actor* a_actor)
	{
		return ActorHeight(a_actor) / BindScale(a_actor);
	}

	RE::BSGeometry* FindSkinnedBody(RE::NiAVObject* a_root)
	{
		RE::BSGeometry* best = nullptr;
		uint32_t bestBones = 0;
		RE::BSVisit::TraverseScenegraphGeometries(a_root, [&](RE::BSGeometry* a_geometry) {
			const auto& skin = a_geometry->GetGeometryRuntimeData().skinInstance;
			const auto data = skin ? skin->skinData.get() : nullptr;
			if (data && skin->bones && data->GetBoneCount() > bestBones) {
				best = a_geometry;
				bestBones = data->GetBoneCount();
			}
			return RE::BSVisit::BSVisitControl::kContinue;
		});
		return best;
	}

	bool WorldToBind(RE::Actor* a_actor, const RE::NiPoint3& a_world, const RE::NiPoint3& a_direction, float a_inset, RE::NiPoint3& o_bind, RE::NiPoint3& o_axis)
	{
		const auto root = a_actor->Get3D(false);
		const auto body = root ? FindSkinnedBody(root) : nullptr;
		if (!body)
			return false;
		const auto& skin = body->GetGeometryRuntimeData().skinInstance;
		const auto data = skin->skinData.get();
		const uint32_t count = data->GetBoneCount();
		uint32_t nearest = UINT32_MAX;
		float nearestDistance = std::numeric_limits<float>::max();
		for (uint32_t i = 0; i < count; ++i) {
			const auto bone = skin->bones[i];
			if (!bone || !IsFinite(bone->world.translate))
				continue;
			const float distance = bone->world.translate.GetSquaredDistance(a_world);
			if (distance < nearestDistance) {
				nearestDistance = distance;
				nearest = i;
			}
		}
		if (nearest == UINT32_MAX)
			return false;
		const auto& bone = skin->bones[nearest]->world;
		const RE::NiPoint3 toBone = bone.translate - a_world;
		RE::NiPoint3 inward = a_direction;
		if (const float length = inward.Length(); IsFinite(inward) && length > 1e-3f)
			inward = inward / length;
		else if (const float distance = toBone.Length(); distance > 1e-3f)
			inward = toBone / distance;
		else
			inward = { 0.0f, 0.0f, -1.0f };
		const RE::NiPoint3 center = a_world + inward * (toBone.Dot(inward) - a_inset);
		const RE::NiTransform worldToSkin = (bone * data->GetBoneDataSkinToBone(nearest)).Invert();
		o_bind = worldToSkin * center;
		o_axis = o_bind - worldToSkin * (center + inward * 16.0f);
		const float axisLength = o_axis.Length();
		if (!IsFinite(o_bind) || !IsFinite(o_axis) || !(axisLength > 1e-3f))
			return false;
		o_axis = o_axis / axisLength;
		return true;
	}

	float SurfaceDirtiness(RE::Actor* a_actor)
	{
		const auto controller = a_actor->GetCharController();
		if (!controller)
			return 1.0f;
		switch (controller->surfaceMaterial) {
		case RE::MATERIAL_ID::kMud:
			return 1.6f;
		case RE::MATERIAL_ID::kDirt:
		case RE::MATERIAL_ID::kSand:
		case RE::MATERIAL_ID::kAsh:
			return 1.3f;
		case RE::MATERIAL_ID::kGrass:
		case RE::MATERIAL_ID::kGravel:
			return 1.0f;
		case RE::MATERIAL_ID::kSnow:
		case RE::MATERIAL_ID::kSnowStairs:
		case RE::MATERIAL_ID::kIce:
			return 0.4f;
		default:
			return 0.7f;
		}
	}

	bool IsActorLayer(RE::COL_LAYER a_layer)
	{
		return a_layer == RE::COL_LAYER::kCharController || a_layer == RE::COL_LAYER::kBiped || a_layer == RE::COL_LAYER::kBipedNoCC || a_layer == RE::COL_LAYER::kDeadBip;
	}

	struct BSLightingShader_SetupGeometry
	{
		static void thunk(RE::BSShader* a_shader, RE::BSRenderPass* a_pass, uint32_t a_renderFlags)
		{
			func(a_shader, a_pass, a_renderFlags);
			globals::features::bloodAndDirt.BindPass(a_pass);
		}
		static inline REL::Relocation<decltype(thunk)> func;
	};
}

void BloodAndDirt::SetupResources()
{
	perDrawCB = eastl::make_unique<ConstantBuffer>(ConstantBufferDesc<PerDraw>(), "BloodAndDirt::PerDraw");
}

void BloodAndDirt::PostPostLoad()
{
	stl::write_vfunc<0x6, BSLightingShader_SetupGeometry>(RE::VTABLE_BSLightingShader[0]);
	logger::info("[BloodAndDirt] Installed hooks");
}

void BloodAndDirt::GameReset()
{
	std::scoped_lock lock(stateMutex);
	std::erase_if(actors, [](const auto& a_entry) { return !a_entry.second.persistent; });
	lastGameHours = -1.0f;
}

BloodAndDirt::ActorState& BloodAndDirt::GetState(RE::Actor* a_actor)
{
	auto [entry, inserted] = actors.try_emplace(a_actor->GetFormID());
	if (inserted) {
		const uint32_t id = a_actor->GetFormID();
		entry->second.seed = static_cast<float>((id * 2654435761u) >> 8 & 0xFFFFu) / 65535.0f;
	}
	return entry->second;
}

bool BloodAndDirt::IsExposedToSky(RE::Actor* a_actor) const
{
	auto tes = RE::TES::GetSingleton();
	if (!tes)
		return false;
	const float scale = RE::bhkWorld::GetWorldScale();
	RE::NiPoint3 from = a_actor->GetPosition() + RE::NiPoint3{ 0.0f, 0.0f, ActorHeight(a_actor) * 0.95f };
	const RE::NiPoint3 to = from + RE::NiPoint3{ 0.0f, 0.0f, kSkyRayLength };
	const RE::NiPoint3 ray = to - from;
	for (uint32_t cast = 0; cast <= kMaxActorSkips; ++cast) {
		RE::bhkPickData pick{};
		pick.rayInput.from = RE::hkVector4(from.x * scale, from.y * scale, from.z * scale, 0.0f);
		pick.rayInput.to = RE::hkVector4(to.x * scale, to.y * scale, to.z * scale, 0.0f);
		pick.rayInput.filterInfo.SetCollisionLayer(RE::COL_LAYER::kLOS);
		tes->Pick(pick);
		if (!pick.rayOutput.HasHit())
			return true;
		if (!pick.rayOutput.rootCollidable || !IsActorLayer(pick.rayOutput.rootCollidable->GetCollisionLayer()))
			return false;
		from = from + (to - from) * std::clamp(pick.rayOutput.hitFraction, 0.0f, 1.0f) + RE::NiPoint3{ 0.0f, 0.0f, kActorSkipDistance };
		if ((to - from).Dot(ray) <= 0.0f)
			return true;
	}
	return true;
}

bool BloodAndDirt::AddSplat(ActorState& a_state, RE::Actor* a_actor, const RE::NiPoint3& a_world, const RE::NiPoint3& a_direction, float a_radius, float a_amount)
{
	RE::NiPoint3 local;
	RE::NiPoint3 axis;
	if (!IsFinite(a_world) || !WorldToBind(a_actor, a_world, a_direction, ActorHeight(a_actor) * kSplatInset, local, axis) || local.Length() > BindHeight(a_actor) * 4.0f) {
		++debug.stainsRejected;
		return false;
	}
	++debug.stainsPlaced;
	const float radius = a_radius / BindScale(a_actor);

	for (uint32_t i = 0; i < a_state.splatCount; ++i) {
		auto& splat = a_state.splats[i];
		if (splat.local.GetDistance(local) < std::max(splat.radius, radius) * 0.6f) {
			splat.amount = std::min(1.0f, splat.amount + a_amount * 0.6f);
			splat.radius = std::max(splat.radius, std::min(splat.radius + radius * 0.2f, radius * 1.6f));
			splat.wet = 1.0f;
			return true;
		}
	}

	Splat splat{ local, radius, std::clamp(a_amount, 0.0f, 1.0f), 1.0f, std::fmod(static_cast<float>(a_state.splatSerial++) * 0.37f + a_state.seed, 64.0f), axis };
	if (a_state.splatCount < kMaxSplats) {
		a_state.splats[a_state.splatCount++] = splat;
		return true;
	}
	uint32_t weakest = 0;
	for (uint32_t i = 1; i < kMaxSplats; ++i) {
		if (a_state.splats[i].amount < a_state.splats[weakest].amount)
			weakest = i;
	}
	a_state.splats[weakest] = splat;
	return true;
}

void BloodAndDirt::AddHit(RE::Actor* a_target, RE::Actor* a_aggressor, const RE::NiPoint3& a_position, const RE::NiPoint3& a_direction, bool a_heavy, bool a_melee)
{
	if (!WantsHits() || !a_target || !IsFinite(a_position))
		return;
	const auto player = RE::PlayerCharacter::GetSingleton();
	std::scoped_lock lock(stateMutex);

	++debug.hits;
	if (settings.IncludeNPCs || a_target == player || a_target->IsPlayerTeammate()) {
		auto& target = GetState(a_target);
		const bool placed = AddSplat(target, a_target, a_position, a_direction, ActorHeight(a_target) * (a_heavy ? kSplatHeavyRadius : kSplatRadius), a_heavy ? 1.0f : 0.85f);
		target.coat = std::min(1.0f, target.coat + (a_heavy ? kHeavyHitCoat : kHitCoat));
		if (a_target == player || a_target->IsPlayerTeammate()) {
			target.dirtUpper = std::min(1.0f, target.dirtUpper + kHitGrime * settings.DirtRate);
			target.dirtLower = std::min(1.0f, target.dirtLower + kHitGrime * 0.6f * settings.DirtRate);
		}
		target.unseen = 0.0f;
		if (debug.hitLogTimer >= 1.0f) {
			debug.hitLogTimer = 0.0f;
			logger::debug("[BloodAndDirt] Hit on {:08X} '{}': stain {}, now {} stains, speckle {:.2f}, dirt {:.2f}/{:.2f}", a_target->GetFormID(), a_target->GetName() ? a_target->GetName() : "", placed ? "placed" : "REJECTED (no skinned body or bad position)",
				target.splatCount, target.coat, target.dirtLower, target.dirtUpper);
		}
	}

	if (!settings.BloodOnAttacker || !a_melee || !a_aggressor || a_aggressor == a_target)
		return;
	if (!(settings.IncludeNPCs || a_aggressor == player || a_aggressor->IsPlayerTeammate()))
		return;
	if (a_aggressor->GetPosition().GetDistance(a_target->GetPosition()) > kAttackerSpatterReach)
		return;
	auto& attacker = GetState(a_aggressor);
	const float height = ActorHeight(a_aggressor);
	const float yaw = a_aggressor->GetAngleZ();
	const RE::NiPoint3 forward{ std::sin(yaw), std::cos(yaw), 0.0f };
	const RE::NiPoint3 chest = a_aggressor->GetPosition() + RE::NiPoint3{ 0.0f, 0.0f, height * 0.68f } + forward * (height * 0.1f);
	AddSplat(attacker, a_aggressor, chest, forward * -1.0f, height * kSpatterRadius, a_heavy ? 0.7f : 0.5f);
	attacker.coat = std::min(1.0f, attacker.coat + (a_heavy ? kHeavyHitCoat : kHitCoat) * 0.6f);
	if (a_aggressor == player || a_aggressor->IsPlayerTeammate()) {
		attacker.dirtUpper = std::min(1.0f, attacker.dirtUpper + kHitGrime * 0.5f * settings.DirtRate);
		attacker.dirtLower = std::min(1.0f, attacker.dirtLower + kHitGrime * 0.5f * settings.DirtRate);
	}
	attacker.unseen = 0.0f;
}

void BloodAndDirt::UpdateActor(RE::Actor* a_actor, ActorState& a_state, float a_deltaTime, float a_gameHours, bool a_raining)
{
	const float height = ActorHeight(a_actor);
	auto* actorState = a_actor->AsActorState();
	const bool swimming = actorState && actorState->IsSwimming();
	const RE::NiPoint3 position = a_actor->GetPosition();

	if (a_state.persistent && a_gameHours > 0.0f && settings.DirtRate > 0.0f) {
		RE::NiPoint3 velocity;
		a_actor->GetLinearVelocity(velocity);
		const float speed = IsFinite(velocity) ? std::sqrt(velocity.x * velocity.x + velocity.y * velocity.y) : 0.0f;
		const bool longStep = a_gameHours > 0.25f;
		const float moving = longStep ? 0.25f : (speed > 30.0f ? 1.0f : 0.25f);
		const auto cell = a_actor->GetParentCell();
		const float outdoors = cell && !cell->IsInteriorCell() ? 1.0f : 0.35f;
		const float combat = a_actor->IsInCombat() ? 2.0f : 1.0f;
		const float sprint = actorState && actorState->IsSprinting() ? 1.4f : 1.0f;
		const float rate = settings.DirtRate / kDirtHoursToFull * moving * outdoors * combat * sprint * a_gameHours;
		a_state.dirtLower = std::min(1.0f, a_state.dirtLower + rate * 1.6f * SurfaceDirtiness(a_actor));
		a_state.dirtUpper = std::min(1.0f, a_state.dirtUpper + rate * 0.7f);
	}

	if (a_gameHours > 0.0f) {
		const float fade = a_gameHours / kBloodFadeHours;
		for (uint32_t i = 0; i < a_state.splatCount; ++i)
			a_state.splats[i].amount = std::max(0.0f, a_state.splats[i].amount - fade);
		a_state.coat = std::max(0.0f, a_state.coat - fade);
	}

	if (a_deltaTime <= 0.0f)
		return;

	const float dry = a_deltaTime / std::max(settings.BloodDryTime, 1.0f);
	for (uint32_t i = 0; i < a_state.splatCount; ++i)
		a_state.splats[i].wet = std::max(0.0f, a_state.splats[i].wet - dry);

	if (settings.WaterWashes) {
		if (swimming) {
			const float clean = std::exp(-a_deltaTime / kSwimCleanTime);
			a_state.dirtLower *= clean;
			a_state.dirtUpper *= clean;
			a_state.coat *= clean;
			for (uint32_t i = 0; i < a_state.splatCount; ++i)
				a_state.splats[i].amount *= clean;
		} else if (a_actor->IsInWater()) {
			float waterHeight = 0.0f;
			const auto cell = a_actor->GetParentCell();
			if (cell && cell->GetWaterHeight(position, waterHeight) && std::isfinite(waterHeight)) {
				const float waterLine = waterHeight - position.z;
				if (a_actor == RE::PlayerCharacter::GetSingleton())
					debug.playerWaterLine = waterLine;
				if (waterLine > 2.0f) {
					const float bindWaterLine = waterLine / BindScale(a_actor);
					const float submerged = std::clamp(waterLine / (height * 0.45f), 0.0f, 1.0f);
					a_state.dirtLower *= std::exp(-a_deltaTime * submerged / kWadeCleanTime);
					if (waterLine > height * 0.6f)
						a_state.dirtUpper *= std::exp(-a_deltaTime / kWadeCleanTime);
					const float clean = std::exp(-a_deltaTime / kSwimCleanTime);
					for (uint32_t i = 0; i < a_state.splatCount; ++i) {
						if (a_state.splats[i].local.z < bindWaterLine)
							a_state.splats[i].amount *= clean;
					}
				}
			}
		}
	}

	if (settings.RainWashes && a_raining) {
		a_state.rainCheck -= a_deltaTime;
		if (a_state.rainCheck <= 0.0f) {
			a_state.rainCheck = kRainCheckInterval;
			const auto cell = a_actor->GetParentCell();
			a_state.exposed = cell && !cell->IsInteriorCell() && IsExposedToSky(a_actor);
		}
		if (a_state.exposed) {
			a_state.dirtLower *= std::exp(-a_deltaTime / kRainDirtCleanTime);
			a_state.dirtUpper *= std::exp(-a_deltaTime / kRainDirtCleanTime);
			const float clean = std::exp(-a_deltaTime / kRainBloodCleanTime);
			a_state.coat *= clean;
			for (uint32_t i = 0; i < a_state.splatCount; ++i) {
				a_state.splats[i].amount *= clean;
				a_state.splats[i].wet = std::max(a_state.splats[i].wet, 0.7f);
			}
		}
	} else {
		a_state.exposed = false;
	}

	uint32_t kept = 0;
	for (uint32_t i = 0; i < a_state.splatCount; ++i) {
		if (a_state.splats[i].amount > kVisibleThreshold * 0.5f)
			a_state.splats[kept++] = a_state.splats[i];
	}
	a_state.splatCount = kept;

	if (a_actor == RE::PlayerCharacter::GetSingleton()) {
		debug.playerSwimming = swimming;
		debug.playerExposed = a_state.exposed;
	}
}

bool BloodAndDirt::BuildPerDraw(RE::Actor* a_actor, PerDraw& o_data)
{
	const auto found = actors.find(a_actor->GetFormID());
	if (found == actors.end())
		return false;
	const auto& state = found->second;
	const bool dirty = state.dirtLower > kVisibleThreshold || state.dirtUpper > kVisibleThreshold;
	const bool bloody = state.coat > kVisibleThreshold || state.splatCount > 0;
	const float dirtStrength = dirty ? settings.DirtStrength : 0.0f;
	const float bloodStrength = bloody ? settings.BloodStrength : 0.0f;
	if (dirtStrength <= 0.0f && bloodStrength <= 0.0f)
		return false;

	o_data = {};
	o_data.Params = { state.dirtUpper, state.dirtLower, state.coat, BindHeight(a_actor) };
	o_data.Look = { dirtStrength, bloodStrength, state.seed, static_cast<float>(state.splatCount) };
	for (uint32_t i = 0; i < state.splatCount; ++i) {
		const auto& splat = state.splats[i];
		o_data.Splats[i] = { splat.local.x, splat.local.y, splat.local.z, splat.radius };
		o_data.SplatData[i] = { splat.amount, splat.wet, splat.seed, 0.0f };
		o_data.SplatAxis[i] = { splat.axis.x, splat.axis.y, splat.axis.z, 0.0f };
	}
	return true;
}

void BloodAndDirt::Prepass()
{
	auto state = globals::state;
	if (!state)
		return;
	const uint32_t frame = state->frameCount;
	debug.passesBoundLastFrame = debug.passesBound;
	debug.passesBound = 0;
	if (auto* context = globals::d3d::context) {
		ID3D11Buffer* none = nullptr;
		context->PSSetConstantBuffers(kPerDrawSlot, 1, &none);
	}
	boundValid = false;
	boundActor = 0;

	if (!settings.Enabled) {
		drawCache.clear();
		return;
	}

	const auto& eye = globals::game::frameBufferCached.GetCameraPosAdjust();
	eyePosition = { eye.x, eye.y, eye.z };
	eyeFrame = frame;

	const bool paused = globals::game::ui && globals::game::ui->GameIsPaused();
	const float deltaTime = paused ? 0.0f : std::clamp(RE::GetSecondsSinceLastFrame(), 0.0f, kMaxDeltaTime);
	debug.logTimer += deltaTime;
	debug.hitLogTimer += deltaTime;
	const auto calendar = RE::Calendar::GetSingleton();
	const float hoursNow = calendar ? calendar->GetHoursPassed() : -1.0f;

	auto sky = globals::game::sky;
	const bool raining = sky && sky->mode.get() == RE::Sky::Mode::kFull && sky->currentWeather && sky->currentWeather->data.flags.any(RE::TESWeather::WeatherDataFlag::kRainy);
	const auto player = RE::PlayerCharacter::GetSingleton();
	const RE::NiPoint3 eyeWorld = eyePosition;
	const float maxDistanceSquared = settings.MaxDistance * settings.MaxDistance;

	std::scoped_lock lock(stateMutex);
	float gameHours = 0.0f;
	if (std::isfinite(hoursNow) && hoursNow >= 0.0f) {
		if (lastGameHours >= 0.0f && hoursNow >= lastGameHours)
			gameHours = std::min(hoursNow - lastGameHours, kMaxGameHourStep);
		lastGameHours = hoursNow;
	}
	gameHours = std::max(gameHours, deltaTime * kDirtMinTimescale / 3600.0f);
	if (player && player->Is3DLoaded()) {
		auto& playerState = GetState(player);
		playerState.persistent = true;
	}
	if (auto lists = RE::ProcessLists::GetSingleton()) {
		for (auto& handle : lists->highActorHandles) {
			auto actor = handle.get();
			if (actor && actor->IsPlayerTeammate() && actor->Is3DLoaded() && !actor->IsDead())
				GetState(actor.get()).persistent = true;
		}
	}

	drawCache.clear();
	debug.trackedActors = static_cast<uint32_t>(actors.size());
	for (auto it = actors.begin(); it != actors.end();) {
		auto& [formID, actorState] = *it;
		auto actor = RE::TESForm::LookupByID<RE::Actor>(formID);
		const bool present = actor && actor->Is3DLoaded() && !actor->IsDisabled();
		if (!present) {
			actorState.unseen += deltaTime;
			if (!actorState.persistent && actorState.unseen > kForgetSeconds) {
				it = actors.erase(it);
				continue;
			}
			++it;
			continue;
		}
		actorState.unseen = 0.0f;
		actorState.persistent = actor == player || actor->IsPlayerTeammate();
		const bool inRange = actor->GetPosition().GetSquaredDistance(eyeWorld) <= maxDistanceSquared;
		UpdateActor(actor, actorState, deltaTime, gameHours, raining && inRange);
		if (!actorState.persistent && actorState.splatCount == 0 && actorState.coat <= kVisibleThreshold && actorState.dirtLower <= kVisibleThreshold && actorState.dirtUpper <= kVisibleThreshold) {
			it = actors.erase(it);
			continue;
		}
		if (inRange) {
			auto& cache = drawCache[formID];
			cache.frame = frame;
			cache.valid = BuildPerDraw(actor, cache.data);
		}
		++it;
	}

	if (debug.testPattern) {
		auto mark = [&](RE::Actor* a_actor) {
			if (!a_actor || !a_actor->Is3DLoaded() || a_actor->GetPosition().GetSquaredDistance(eyeWorld) > maxDistanceSquared)
				return;
			auto& cache = drawCache[a_actor->GetFormID()];
			cache.frame = frame;
			cache.data = {};
			cache.data.Params = { 0.8f, 1.0f, 0.8f, BindHeight(a_actor) };
			cache.data.Look = { 1.0f, 1.0f, 0.3f, 0.0f };
			cache.valid = true;
		};
		mark(player);
		if (auto lists = RE::ProcessLists::GetSingleton()) {
			for (auto& handle : lists->highActorHandles)
				mark(handle.get().get());
		}
	}

	debug.drawableActors = 0;
	for (const auto& [formID, cache] : drawCache)
		debug.drawableActors += cache.valid ? 1u : 0u;
	if (debug.logTimer >= kLogInterval && (debug.hits > 0 || debug.drawableActors > 0)) {
		debug.logTimer = 0.0f;
		float playerUpper = 0.0f;
		float playerLower = 0.0f;
		float playerCoat = 0.0f;
		uint32_t playerStains = 0;
		if (const auto found = player ? actors.find(player->GetFormID()) : actors.end(); found != actors.end()) {
			playerUpper = found->second.dirtUpper;
			playerLower = found->second.dirtLower;
			playerCoat = found->second.coat;
			playerStains = found->second.splatCount;
		}
		logger::debug("[BloodAndDirt] {} hits ({} stains placed, {} rejected); tracking {} actors, {} have something to draw, {} character draws got it last frame; player dirt {:.2f} body / {:.2f} legs, speckle {:.2f}, {} stains", debug.hits,
			debug.stainsPlaced, debug.stainsRejected, debug.trackedActors, debug.drawableActors, debug.passesBoundLastFrame, playerUpper, playerLower, playerCoat, playerStains);
		debug.hits = debug.stainsPlaced = debug.stainsRejected = 0;
	}
}

void BloodAndDirt::BindPass(RE::BSRenderPass* a_pass)
{
	if (!loaded || !perDrawCB)
		return;
	auto state = globals::state;
	auto* context = globals::d3d::context;

	const DrawCache* cache = nullptr;
	if (settings.Enabled && state && eyeFrame == state->frameCount && a_pass && a_pass->geometry &&
		(state->permutationData.ExtraShaderDescriptor & static_cast<uint32_t>(State::ExtraShaderDescriptors::InWorld)) != 0 &&
		(state->permutationData.ExtraShaderDescriptor & static_cast<uint32_t>(State::ExtraShaderDescriptors::IsReflections)) == 0) {
		const auto& geometryData = a_pass->geometry->GetGeometryRuntimeData();
		if (const auto owner = geometryData.skinInstance ? a_pass->geometry->GetUserData() : nullptr; owner && owner->IsActor()) {
			if (const auto found = drawCache.find(owner->GetFormID()); found != drawCache.end() && found->second.valid)
				cache = &found->second;
		}
	}

	if (!cache) {
		if (boundValid) {
			ID3D11Buffer* none = nullptr;
			context->PSSetConstantBuffers(kPerDrawSlot, 1, &none);
			boundValid = false;
		}
		return;
	}

	const RE::FormID formID = a_pass->geometry->GetUserData()->GetFormID();
	if (boundActor != formID || boundFrame != state->frameCount) {
		perDrawCB->Update(cache->data);
		boundActor = formID;
		boundFrame = state->frameCount;
	}
	ID3D11Buffer* buffer = perDrawCB->CB();
	context->PSSetConstantBuffers(kPerDrawSlot, 1, &buffer);
	boundValid = true;
	++debug.passesBound;
}

void BloodAndDirt::OnGameSaved(SKSE::SerializationInterface* a_interface)
{
	auto& self = globals::features::bloodAndDirt;
	std::scoped_lock lock(self.stateMutex);
	std::vector<std::pair<RE::FormID, const ActorState*>> saved;
	for (const auto& [formID, state] : self.actors) {
		if (state.persistent && (formID >> 24) != 0xFF)
			saved.emplace_back(formID, &state);
	}
	if (!a_interface->OpenRecord(kRecordType, kRecordVersion))
		return;
	const uint32_t count = static_cast<uint32_t>(saved.size());
	a_interface->WriteRecordData(count);
	for (const auto& [formID, state] : saved) {
		a_interface->WriteRecordData(formID);
		a_interface->WriteRecordData(state->dirtUpper);
		a_interface->WriteRecordData(state->dirtLower);
		a_interface->WriteRecordData(state->coat);
		a_interface->WriteRecordData(state->seed);
		a_interface->WriteRecordData(state->splatCount);
		for (uint32_t i = 0; i < state->splatCount; ++i) {
			const auto& splat = state->splats[i];
			const std::array<float, kSplatFloats> values{ splat.local.x, splat.local.y, splat.local.z, splat.radius, splat.amount, splat.wet, splat.seed, splat.axis.x, splat.axis.y, splat.axis.z };
			a_interface->WriteRecordData(values);
		}
	}
}

void BloodAndDirt::OnGameLoaded(SKSE::SerializationInterface* a_interface)
{
	auto& self = globals::features::bloodAndDirt;
	std::scoped_lock lock(self.stateMutex);
	self.actors.clear();
	self.lastGameHours = -1.0f;

	uint32_t type = 0;
	uint32_t version = 0;
	uint32_t length = 0;
	while (a_interface->GetNextRecordInfo(type, version, length)) {
		if (type != kRecordType || version == 0 || version > kRecordVersion)
			continue;
		const uint32_t splatBytes = (version == kRecordVersion ? kSplatFloats : kLegacySplatFloats) * sizeof(float);
		uint32_t count = 0;
		if (a_interface->ReadRecordData(count) != sizeof(count))
			return;
		for (uint32_t index = 0; index < count; ++index) {
			RE::FormID formID = 0;
			ActorState state{};
			if (a_interface->ReadRecordData(formID) != sizeof(formID) || a_interface->ReadRecordData(state.dirtUpper) != sizeof(float) ||
				a_interface->ReadRecordData(state.dirtLower) != sizeof(float) || a_interface->ReadRecordData(state.coat) != sizeof(float) ||
				a_interface->ReadRecordData(state.seed) != sizeof(float) || a_interface->ReadRecordData(state.splatCount) != sizeof(uint32_t))
				return;
			if (state.splatCount > kMaxSplats)
				return;
			for (uint32_t i = 0; i < state.splatCount; ++i) {
				std::array<float, kSplatFloats> values{};
				if (a_interface->ReadRecordData(values.data(), splatBytes) != splatBytes)
					return;
				state.splats[i] = { { values[0], values[1], values[2] }, values[3], values[4], values[5], values[6], { values[7], values[8], values[9] } };
			}
			auto sanitize = [](float a_value) { return std::isfinite(a_value) ? std::clamp(a_value, 0.0f, 1.0f) : 0.0f; };
			state.dirtUpper = sanitize(state.dirtUpper);
			state.dirtLower = sanitize(state.dirtLower);
			state.coat = sanitize(state.coat);
			state.seed = sanitize(state.seed);
			for (uint32_t i = 0; i < state.splatCount; ++i) {
				auto& splat = state.splats[i];
				splat.amount = sanitize(splat.amount);
				splat.wet = sanitize(splat.wet);
				const float axisLength = splat.axis.Length();
				if (!IsFinite(splat.local) || !std::isfinite(splat.radius) || splat.radius <= 0.0f || !IsFinite(splat.axis) || !(axisLength > 1e-3f))
					splat.amount = 0.0f;
				else
					splat.axis = splat.axis / axisLength;
			}
			if (version != kRecordVersion)
				state.splatCount = 0;
			state.persistent = true;
			RE::FormID resolved = 0;
			if (a_interface->ResolveFormID(formID, resolved))
				self.actors[resolved] = state;
		}
	}
}

void BloodAndDirt::OnRevert(SKSE::SerializationInterface*)
{
	auto& self = globals::features::bloodAndDirt;
	std::scoped_lock lock(self.stateMutex);
	self.actors.clear();
	self.lastGameHours = -1.0f;
}

void BloodAndDirt::DrawSettings()
{
	ImGui::Checkbox(T(TKEY("enabled"), "Enabled"), &settings.Enabled);
	ImGui::Checkbox(T(TKEY("include_npcs"), "Include NPCs and Creatures"), &settings.IncludeNPCs);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("include_npcs_tooltip"), "Everyone in a fight gets bloodied. Off, only you and your followers do. Dirt only ever builds up on you and your followers."));

	ImGui::SliderFloat(T(TKEY("blood_strength"), "Blood"), &settings.BloodStrength, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("blood_strength_tooltip"), "How strongly blood stains show where blows landed. Needs Particle Simulation, which works out where each hit struck. 0 turns blood off."));
	ImGui::SliderFloat(T(TKEY("blood_dry_time"), "Drying Time"), &settings.BloodDryTime, 20.0f, 900.0f, "%.0f s", ImGuiSliderFlags_AlwaysClamp);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("blood_dry_time_tooltip"), "Real seconds for fresh, glossy blood to dry dark and matte."));
	ImGui::Checkbox(T(TKEY("blood_on_attacker"), "Spatter on the Attacker"), &settings.BloodOnAttacker);

	ImGui::SliderFloat(T(TKEY("dirt_strength"), "Dirt"), &settings.DirtStrength, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	ImGui::SliderFloat(T(TKEY("dirt_rate"), "Dirt Build-up Speed"), &settings.DirtRate, 0.0f, 4.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("dirt_rate_tooltip"), "At 1, legs get filthy in about four game hours on the road and the body later; faster on mud, dirt, sand and in combat, slower indoors and standing still. 0 stops new dirt."));

	ImGui::Checkbox(T(TKEY("water_washes"), "Water Washes"), &settings.WaterWashes);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("water_washes_tooltip"), "Swimming washes everything off in a few seconds; wading cleans what is under the water."));
	ImGui::Checkbox(T(TKEY("rain_washes"), "Rain Washes"), &settings.RainWashes);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("rain_washes_tooltip"), "Standing in the rain under open sky slowly rinses blood and dirt off and keeps blood looking wet."));

	ImGui::SliderFloat(T(TKEY("max_distance"), "Max Distance"), &settings.MaxDistance, 512.0f, 8192.0f, "%.0f", ImGuiSliderFlags_AlwaysClamp);
}

void BloodAndDirt::DrawDebugSection()
{
	Util::DebugSection section;
	if (!section)
		return;

	const auto player = RE::PlayerCharacter::GetSingleton();
	if (player && Util::Button(T(TKEY("debug_dirty"), "Make Me Filthy"))) {
		std::scoped_lock lock(stateMutex);
		auto& state = GetState(player);
		state.dirtLower = 1.0f;
		state.dirtUpper = 0.8f;
	}
	ImGui::SameLine();
	if (player && Util::Button(T(TKEY("debug_bloody"), "Bloody Me"))) {
		std::scoped_lock lock(stateMutex);
		auto& state = GetState(player);
		const float height = ActorHeight(player);
		const float yaw = player->GetAngleZ();
		const RE::NiPoint3 forward{ std::sin(yaw), std::cos(yaw), 0.0f };
		for (int i = 0; i < 3; ++i)
			AddSplat(state, player, player->GetPosition() + RE::NiPoint3{ 0.0f, 0.0f, height * (0.45f + 0.15f * static_cast<float>(i)) } + forward * (height * 0.12f), forward * -1.0f, height * kSplatRadius, 0.9f);
		state.coat = std::min(1.0f, state.coat + 0.3f);
	}
	ImGui::SameLine();
	if (player && Util::Button(T(TKEY("debug_clean"), "Clean Me"))) {
		std::scoped_lock lock(stateMutex);
		auto& state = GetState(player);
		state.dirtLower = state.dirtUpper = state.coat = 0.0f;
		state.splatCount = 0;
	}

	ImGui::Checkbox(T(TKEY("debug_test_pattern"), "Test Pattern on Everyone"), &debug.testPattern);
	if (auto _tt = Util::HoverTooltipWrapper())
		ImGui::TextWrapped("%s", T(TKEY("debug_test_pattern_tooltip"), "Covers you and every nearby character in heavy dirt and blood speckle, whatever their real state. If nothing changes with this on, the character shaders are not receiving this feature's data."));

	std::scoped_lock lock(stateMutex);
	if (player) {
		if (const auto found = actors.find(player->GetFormID()); found != actors.end()) {
			const auto& state = found->second;
			ImGui::Text(T(TKEY("debug_player"), "You: dirt %.2f legs / %.2f body, speckle %.2f, stains %u"), state.dirtLower, state.dirtUpper, state.coat, state.splatCount);
		}
	}
	const char* yes = T(TKEY("debug_yes"), "yes");
	const char* no = T(TKEY("debug_no"), "no");
	ImGui::Text(T(TKEY("debug_water"), "Swimming %s, under open sky %s, water line %.0f"), debug.playerSwimming ? yes : no, debug.playerExposed ? yes : no, debug.playerWaterLine);
	ImGui::Text(T(TKEY("debug_counts"), "Tracked actors %u, character passes with blood or dirt last frame %u"), debug.trackedActors, debug.passesBoundLastFrame);
	ImGui::Text(T(TKEY("debug_drawable"), "Characters with something to draw: %u"), debug.drawableActors);
}

void BloodAndDirt::LoadSettings(json& o_json)
{
	settings = o_json;
	const Settings defaults{};
	auto sanitize = [](float& a_value, float a_default, float a_min, float a_max) {
		a_value = std::clamp(std::isfinite(a_value) ? a_value : a_default, a_min, a_max);
	};
	sanitize(settings.BloodStrength, defaults.BloodStrength, 0.0f, 2.0f);
	sanitize(settings.DirtStrength, defaults.DirtStrength, 0.0f, 2.0f);
	sanitize(settings.DirtRate, defaults.DirtRate, 0.0f, 4.0f);
	sanitize(settings.BloodDryTime, defaults.BloodDryTime, 20.0f, 900.0f);
	sanitize(settings.MaxDistance, defaults.MaxDistance, 512.0f, 8192.0f);
}

void BloodAndDirt::SaveSettings(json& o_json)
{
	o_json = settings;
}

void BloodAndDirt::RestoreDefaultSettings()
{
	settings = {};
}

#undef I18N_KEY_PREFIX
