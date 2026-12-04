#pragma once

#include "Buffer.h"

#pragma warning(push)
#pragma warning(disable: 4324)

struct BloodAndDirt : Feature
{
	virtual inline std::string GetName() override { return "Blood and Dirt"; }
	virtual std::string GetDisplayName() override { return T("feature.blood_and_dirt.name", "Blood and Dirt"); }
	virtual inline std::string GetShortName() override { return "BloodAndDirt"; }
	virtual inline std::string_view GetShaderDefineName() override { return "BLOOD_AND_DIRT"; }
	virtual std::string_view GetCategory() const override { return FeatureCategories::kCharacters; }
	bool HasShaderDefine(RE::BSShader::Type a_type) override { return a_type == RE::BSShader::Type::Lighting; }

	virtual std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return { T("feature.blood_and_dirt.description", "Characters pick up blood where blows land and dirt from days on the road, and wash clean in water and rain."),
			{ T("feature.blood_and_dirt.key_feature_1", "Blood stains where each hit landed, wet and glossy at first and drying dark, with drips running down"),
				T("feature.blood_and_dirt.key_feature_2", "Spatter on the attacker from close melee hits"),
				T("feature.blood_and_dirt.key_feature_3", "Dirt builds up over game hours, faster on the legs, on mud and in combat, and is saved with the game for you and your followers"),
				T("feature.blood_and_dirt.key_feature_4", "Swimming washes everything off, wading cleans below the waterline and rain under open sky slowly rinses you"),
				T("feature.blood_and_dirt.key_feature_5", "Works on skin, armour, hair, fur and first-person arms, with vanilla, PBR and Advanced Skin shading") } };
	}

	static constexpr uint32_t kMaxSplats = 8;

	struct Settings
	{
		bool Enabled = true;
		bool IncludeNPCs = true;
		float BloodStrength = 1.0f;
		float DirtStrength = 1.0f;
		float DirtRate = 1.0f;
		float BloodDryTime = 40.0f;
		bool BloodOnAttacker = true;
		bool WaterWashes = true;
		bool RainWashes = true;
		float MaxDistance = 4096.0f;
	};

	struct alignas(16) PerDraw
	{
		float4 Params;
		float4 Look;
		float4 Splats[kMaxSplats];
		float4 SplatData[kMaxSplats];
		float4 SplatAxis[kMaxSplats];
	};
	static_assert(sizeof(PerDraw) == 416);

	Settings settings;

	virtual void SetupResources() override;
	virtual void PostPostLoad() override;
	virtual void Prepass() override;
	virtual void GameReset() override;
	virtual void DrawSettings() override;
	virtual bool HasDebugSection() const override { return true; }
	virtual void DrawDebugSection() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void RestoreDefaultSettings() override;

	/** @brief Whether hits should be resolved for character blood even when no hit particles are wanted. */
	bool WantsHits() const { return loaded && settings.Enabled && settings.BloodStrength > 0.0f; }

	/** @brief Records a resolved flesh hit: a stain on the target where it landed and, for close melee, spatter on the attacker.
	 *  @param a_target The actor that was struck.
	 *  @param a_aggressor The attacker, if known.
	 *  @param a_position World-space contact point.
	 *  @param a_direction World-space direction of the blow, pointing into the target; zero if unknown.
	 *  @param a_heavy Power attack or bash.
	 *  @param a_melee False for arrows and other projectiles. */
	void AddHit(RE::Actor* a_target, RE::Actor* a_aggressor, const RE::NiPoint3& a_position, const RE::NiPoint3& a_direction, bool a_heavy, bool a_melee);

	/** @brief Binds the blood and dirt constants for a Lighting pass, or clears them for geometry without any. Called after the engine's SetupGeometry. */
	void BindPass(RE::BSRenderPass* a_pass);

	static void OnGameSaved(SKSE::SerializationInterface* a_interface);
	static void OnGameLoaded(SKSE::SerializationInterface* a_interface);
	static void OnRevert(SKSE::SerializationInterface* a_interface);

private:
	struct Splat
	{
		RE::NiPoint3 local;
		float radius = 0.0f;
		float amount = 0.0f;
		float wet = 0.0f;
		float seed = 0.0f;
		RE::NiPoint3 axis{ 0.0f, 1.0f, 0.0f };
	};

	struct ActorState
	{
		float dirtUpper = 0.0f;
		float dirtLower = 0.0f;
		float coat = 0.0f;
		float seed = 0.0f;
		std::array<Splat, kMaxSplats> splats{};
		uint32_t splatCount = 0;
		uint32_t splatSerial = 0;
		float rainCheck = 0.0f;
		float unseen = 0.0f;
		bool exposed = false;
		bool persistent = false;
	};

	struct DrawCache
	{
		uint32_t frame = UINT32_MAX;
		bool valid = false;
		PerDraw data{};
	};

	struct DebugInfo
	{
		uint32_t trackedActors = 0;
		uint32_t drawableActors = 0;
		uint32_t passesBound = 0;
		uint32_t passesBoundLastFrame = 0;
		uint32_t hits = 0;
		uint32_t stainsPlaced = 0;
		uint32_t stainsRejected = 0;
		float logTimer = 0.0f;
		float hitLogTimer = 1.0f;
		bool testPattern = false;
		bool playerSwimming = false;
		bool playerExposed = false;
		float playerWaterLine = 0.0f;
	};

	ActorState& GetState(RE::Actor* a_actor);
	void UpdateActor(RE::Actor* a_actor, ActorState& a_state, float a_deltaTime, float a_gameHours, bool a_raining);
	bool AddSplat(ActorState& a_state, RE::Actor* a_actor, const RE::NiPoint3& a_world, const RE::NiPoint3& a_direction, float a_radius, float a_amount);
	bool IsExposedToSky(RE::Actor* a_actor) const;
	bool BuildPerDraw(RE::Actor* a_actor, PerDraw& o_data);

	std::mutex stateMutex;
	std::unordered_map<RE::FormID, ActorState> actors;
	std::unordered_map<RE::FormID, DrawCache> drawCache;
	eastl::unique_ptr<ConstantBuffer> perDrawCB;
	RE::FormID boundActor = 0;
	uint32_t boundFrame = UINT32_MAX;
	bool boundValid = false;
	float lastGameHours = -1.0f;
	RE::NiPoint3 eyePosition;
	uint32_t eyeFrame = UINT32_MAX;
	DebugInfo debug;
};

#pragma warning(pop)
