#pragma once

#include "Buffer.h"

#pragma warning(push)
#pragma warning(disable: 4324)

struct ParticleSim : Feature
{
	virtual inline std::string GetName() override { return "Particle Simulation"; }
	virtual std::string GetDisplayName() override { return T("feature.particle_sim.name", "Particle Simulation"); }
	virtual inline std::string GetShortName() override { return "ParticleSim"; }
	virtual inline std::string_view GetShaderDefineName() override { return "PARTICLE_SIM"; }
	bool HasShaderDefine(RE::BSShader::Type a_type) override { return a_type == RE::BSShader::Type::Water; }
	virtual std::string_view GetCategory() const override { return FeatureCategories::kLandscapeAndTextures; }

	virtual std::pair<std::string, std::vector<std::string>> GetFeatureSummary() override
	{
		return { T("feature.particle_sim.description", "GPU particles for the world: dust, snow and splashes from footsteps, cold breath, leaves, seed puffs, fireflies and blood."),
			{ T("feature.particle_sim.key_feature_1", "Dust and dirt clods on dirt, gravel, sand and ash"),
				T("feature.particle_sim.key_feature_2", "Snow powder and clumps on snowy ground, including Snow Cover snow"),
				T("feature.particle_sim.key_feature_3", "Water splashes in rain puddles from Wetness Effects"),
				T("feature.particle_sim.key_feature_4", "GPU simulated, tinted by the ground and lit by the scene"),
				T("feature.particle_sim.key_feature_5", "Snow poofs from legs ploughing through the Snow Deformation blanket"),
				T("feature.particle_sim.key_feature_6", "Visible breath for the living in snowy weather and above the snow line"),
				T("feature.particle_sim.key_feature_7", "Fallen leaves kicked up in leafy forests; they flutter down, settle on slopes and water, and are stirred again by anyone walking through them or by strong wind"),
				T("feature.particle_sim.key_feature_8", "Needles and leaves drifting down from the trees in forests, and seed puffs floating over grassland"),
				T("feature.particle_sim.key_feature_9", "Fireflies blinking over grass and forest floors on calm, dry nights"),
				T("feature.particle_sim.key_feature_12", "Blood spraying from flesh hits and splatting on the ground, walls and water"),
				T("feature.particle_sim.key_feature_13", "Power attacks and shield bashes push the leaves and dust around them"),
				T("feature.particle_sim.key_feature_14", "Pollen drifting in the sunlight over meadows and gnat swarms over water and marsh on warm, calm days") } };
	}

	enum class LeafKind : uint32_t
	{
		None,
		Autumn,
		Green,
		Grass,
		Firefly,
		Pollen,
		Gnat,
		Count
	};

	struct LeafCover
	{
		float autumn = 0.0f;
		float green = 0.0f;
		float needles = 0.0f;
		float grass = 0.0f;
	};

	enum class Surface : uint32_t
	{
		Hard,
		Dirt,
		Gravel,
		Sand,
		Grass,
		Mud,
		Snow,
		Ice,
		Ash,
		Water,
		Count
	};

	struct Settings
	{
		bool Enabled = true;
		bool IncludeNPCs = true;
		bool UseWetnessEffects = true;
		bool UseSnowCover = true;
		float MaxDistance = 3500.0f;
		float DustIntensity = 1.0f;
		float SnowIntensity = 1.0f;
		float SplashIntensity = 1.0f;
		float WadeIntensity = 1.0f;
		float BreathIntensity = 1.0f;
		float LeafIntensity = 1.0f;
		float LeafSize = 1.0f;
		float LeafGroundTime = 10.0f;
		bool LeavesReact = true;
		bool LeavesInWind = true;
		float FallingLeafIntensity = 1.0f;
		float SeedPuffIntensity = 1.0f;
		float AmbientDistance = 900.0f;
		float FireflyIntensity = 1.0f;
		float FireflyBrightness = 1.0f;
		bool FirefliesWarmMonthsOnly = false;
		float ForceIntensity = 1.0f;
		float PollenIntensity = 1.0f;
		float InsectIntensity = 1.0f;
		float BloodSprayIntensity = 1.0f;
		float BloodStainTime = 120.0f;
		bool BloodPools = true;
		bool BloodInWater = true;
		bool UndeadBleed = false;
		bool HideVanillaBlood = true;
		float ParticleSize = 1.0f;
		float Lifetime = 1.0f;
		float Opacity = 1.0f;
		uint SurfaceOverride = 0;
	};

	struct alignas(16) Particle
	{
		float3 Position;
		float Age;
		float3 Velocity;
		float Lifetime;
		float3 Color;
		float Size;
		uint Type;
		float GroundZ;
		float Growth;
		float Opacity;
		float4 Extra;
	};
	static_assert(sizeof(Particle) == 80);

	struct alignas(16) SpawnEvent
	{
		float3 Position;
		uint FirstSlot;
		float3 Velocity;
		uint Surface;
		float2 Forward;
		float Strength;
		float Scale;
		uint Seed;
		uint Flags;
		uint SlotCount;
		float Clearance;
		uint LeafSlot;
		uint LeafCount;
		uint LeafKind;
		float WaterZ;
		float2 LandSlope;
		uint LeafEventFlags;
		float LeafPad;
	};
	static_assert(sizeof(SpawnEvent) == 96);

	static constexpr uint32_t kMaxMovers = 16;
	static constexpr uint32_t kMaxForces = 8;
	static constexpr uint32_t kMaxBlockers = 64;

	struct alignas(16) FrameData
	{
		float4 FogNearColor;
		float4 FogFarColor;
		float4 FogParams;
		float DeltaTime;
		float Gravity;
		uint EventCount;
		uint MaxParticles;
		float DustIntensity;
		float SnowIntensity;
		float SplashIntensity;
		float SizeScale;
		float LifetimeScale;
		float Opacity;
		float SoftDistance;
		uint FrameFlags;
		float2 Wind;
		float Time;
		float WadeIntensity;
		int32_t BlanketCell[2];
		int32_t FieldTile[2];
		float4 SurfaceParams;
		uint32_t SurfaceMasks[2];
		float2 WadeCounts;
		uint MoverCount;
		uint LeafBase;
		uint LeafMax;
		float LeafGroundTime;
		float LeafSizeScale;
		float LeafWind;
		float RenderHeight;
		uint LeafFlags;
		float4 Movers[kMaxMovers * 2];
		float4 FireflyParams;
		float4 Forces[kMaxForces * 2];
		float4 ForceParams;
		float4 Blockers[kMaxBlockers];
		float4 DyeField;
	};
	static_assert(sizeof(FrameData) == 2032);

	struct alignas(16) DyeFrameData
	{
		float2 Centre;
		float2 PreviousCentre;
		float Extent;
		float TexelSize;
		float FlowStep;
		float Diffusion;
		float Decay;
		uint BlobCount;
		float2 FlowOffset;
		float2 FlowSize;
		float2 Padding;
		float4 Blobs[8];
	};
	static_assert(sizeof(DyeFrameData) == 192);

	Settings settings;

	virtual void SetupResources() override;
	virtual void ClearShaderCache() override;
	virtual void PostPostLoad() override;
	virtual void DataLoaded() override;
	/** @brief Requests a particle clear: the GPU buffer is only aged by the simulate pass, so particles from the session being left would otherwise replay after a load. */
	virtual void GameReset() override
	{
		clearRequested = true;
		hasLastCamera = false;
		movers.clear();
		lastLeafTime = -1000.0f;
		nearbyActors.clear();
		forces.clear();
		{
			std::scoped_lock lock(hitMutex);
			pendingHits.clear();
		}
		deferredHits.clear();
		pendingPuddles.clear();
		waitingPuddles.clear();
		puddleEndTime = -1000.0f;
		recentExactHits.clear();
	}
	virtual void DrawSettings() override;
	virtual bool HasDebugSection() const override { return true; }
	virtual void DrawDebugSection() override;
	virtual void LoadSettings(json& o_json) override;
	virtual void SaveSettings(json& o_json) override;
	virtual void RestoreDefaultSettings() override;

	void QueueFootstep(RE::ActorHandle a_actor, const RE::BSFixedString& a_tag);
	/** @brief Queues a melee hit for blood and blast waves. Called on the game thread from the impact manager's combat impact sink; the hit data is copied. */
	void QueueCombatImpact(const RE::HitData& a_hit);

	/** @brief Queues a melee hit Precision resolved with real collision: the contact point, the separating normal and the striking point's velocity.
	 *  Called from Precision's post-hit callback, possibly off the main thread. */
	void QueuePrecisionHit(const RE::NiPoint3& a_position, const RE::NiPoint3& a_normal, const RE::NiPoint3& a_velocity, const RE::HitData& a_hit);
	/** @brief Queues a blood pool under an actor that has just died. Called on the game thread from the death event. */
	void QueueDeath(RE::ActorHandle a_actor);
	/** @brief Logs an effect mesh the engine spawns shortly after a player weapon hit, so an unexplained hit effect can be traced to its model. Called from the temporary particle effect spawner on any thread.
	 *  @param a_modelName The mesh path the engine is about to load.
	 *  @param a_position Where the effect is placed, in world space. */
	void NoteEffectSpawn(const char* a_modelName, const RE::NiPoint3& a_position);
	/** @brief Turns a blood effect mesh the engine is about to spawn into this feature's blood, which covers arrows, traps and anything else the combat impact sink does not see. Called from the temporary particle effect spawner on the game thread.
	 *  @param a_modelName The mesh path the engine is about to load.
	 *  @param a_position Where the effect is placed, in world space.
	 *  @param a_target The scene object the effect is attached to, if any.
	 *  @return True when the engine's own mesh should not be spawned. */
	bool HandleEffectSpawn(const char* a_modelName, const RE::NiPoint3& a_position, RE::NiAVObject* a_target);
	/** @brief Gives the water shader the blood dye field for the draw being set up. Called on the render thread from the water shader's geometry setup. */
	void BindWaterDye();
	/** @brief Hides or restores the game's own blood spray and decals to match the settings. Must run on the game thread: it edits impact records. */
	void UpdateVanillaBlood();
	void Render(RE::BSShaderAccumulator* a_accumulator);

private:
	struct PendingFootstep
	{
		RE::ActorHandle actor;
		uint32_t tagFlags;
	};

	struct WadeTravel
	{
		float distance = 0.0f;
		float speed = 0.0f;
		uint32_t frame = 0;
	};

	struct ActorBreath
	{
		float timer = 0.0f;
		float exhale = 0.0f;
		float emit = 0.0f;
		uint32_t frame = 0;
		bool breathes = false;
	};

	struct PendingHit
	{
		RE::NiPoint3 position;
		RE::NiPoint3 direction;
		RE::ActorHandle aggressor;
		RE::ActorHandle target;
		RE::ObjectRefHandle source;
		uint32_t flags = 0;
		bool exact = false;
		bool deferred = false;
		bool effect = false;
	};

	struct ForceField
	{
		RE::NiPoint3 position;
		RE::NiPoint3 direction;
		float radius = 0.0f;
		float strength = 0.0f;
		float age = 0.0f;
		float lifetime = 0.0f;
		uint32_t key = 0;
	};

	struct DebugInfo
	{
		uint32_t eventsThisSecond = 0;
		uint32_t eventsLastSecond = 0;
		uint32_t wadesThisSecond = 0;
		uint32_t wadesLastSecond = 0;
		float secondTimer = 0.0f;
		uint64_t renderedFrames = 0;
		uint32_t leavesThisSecond = 0;
		uint32_t leavesLastSecond = 0;
		uint32_t ambientThisSecond = 0;
		uint32_t ambientLastSecond = 0;
		uint32_t ambientProbesThisSecond = 0;
		uint32_t ambientProbesLastSecond = 0;
		uint32_t ambientMissesThisSecond = 0;
		uint32_t ambientMissesLastSecond = 0;
		uint32_t ambientBareThisSecond = 0;
		uint32_t ambientBareLastSecond = 0;
		uint32_t firefliesThisSecond = 0;
		uint32_t firefliesLastSecond = 0;
		uint32_t hitsThisSecond = 0;
		uint32_t hitsLastSecond = 0;
		uint32_t exactHitsThisSecond = 0;
		uint32_t exactHitsLastSecond = 0;
		uint32_t bloodThisSecond = 0;
		uint32_t bloodLastSecond = 0;
		uint32_t pollenThisSecond = 0;
		uint32_t pollenLastSecond = 0;
		uint32_t gnatsThisSecond = 0;
		uint32_t gnatsLastSecond = 0;
		uint32_t activeForces = 0;
		float daylight = 0.0f;
		std::string lastHit;
		float fireflyNight = 0.0f;
		float fireflySeason = 0.0f;
		float ambientWind = 0.0f;
		LeafCover lastAmbientCover;
		std::string lastAmbientTexture;
		std::string lastPlayerMaterial;
		Surface lastPlayerSurface = Surface::Hard;
		LeafCover lastPlayerLeaves;
		std::string lastPlayerTexture;
	};

	struct Mover
	{
		RE::NiPoint3 position;
		RE::NiPoint3 velocity;
		float radius;
		float height;
	};

	void BuildEvents(const RE::NiPoint3& a_cameraPosition);
	bool BuildEvent(const PendingFootstep& a_pending, const RE::NiPoint3& a_cameraPosition, SpawnEvent& a_event);
	void BuildWadeEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	void BuildBreathEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	void UpdateActorBreath(RE::Actor* a_actor, const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	void BuildMovers(const RE::NiPoint3& a_cameraPosition);
	void BuildAmbientEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	void BuildFireflyEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	float GetFireflyActivity();
	void GatherNearbyActors(const RE::NiPoint3& a_cameraPosition);
	void BuildHitEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	void BuildBlockers(FrameData& o_data) const;
	void BuildLifeEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	void AddForce(const RE::NiPoint3& a_position, const RE::NiPoint3& a_direction, float a_radius, float a_strength, float a_lifetime, uint32_t a_key = 0);
	void UpdateForces(float a_deltaTime);
	LeafCover GetLeafCover(RE::TESObjectCELL* a_cell, const RE::NiPoint3& a_position, std::string* o_dominant);
	const LeafCover& ClassifyLeafTexture(RE::TESLandTexture* a_texture);
	uint32_t ReserveSlots(uint32_t a_count);
	uint32_t ReserveLeafSlots(uint32_t a_count);
	uint32_t ReserveDecalSlots(uint32_t a_count);
	uint32_t ReservePuddleSlot();
	void QueueVanillaBloodUpdate();
	FrameData BuildFrameData(float a_deltaTime, uint32_t a_eventCount) const;
	void Dispatch(float a_deltaTime, bool a_clear);

	ID3D11ComputeShader* GetSpawnCS();
	ID3D11ComputeShader* GetSimulateCS();
	ID3D11VertexShader* GetParticleVS();
	ID3D11PixelShader* GetParticlePS();
	std::vector<std::pair<const char*, const char*>> GetFeatureDefines() const;

	std::mutex pendingMutex;
	std::vector<PendingFootstep> pendingFootsteps;
	std::mutex hitMutex;
	std::vector<PendingHit> pendingHits;
	void NoteWeaponHit(const RE::HitData& a_hit);
	std::mutex effectProbeMutex;
	std::chrono::steady_clock::time_point lastWeaponHitTime{};
	RE::NiPoint3 lastWeaponHitPosition{};
	bool weaponHitSeen = false;
	struct RecentEffect
	{
		std::string model;
		std::chrono::steady_clock::time_point time{};
		RE::NiPoint3 position{};
	};
	std::array<RecentEffect, 8> recentEffects;
	uint32_t recentEffectIndex = 0;
	std::unordered_map<std::string, uint32_t> effectSpawnCounts;
	std::unordered_set<uint32_t> reportedWeapons;
	float diagnosticTimer = 0.0f;
	std::vector<PendingHit> processingHits;
	std::vector<PendingHit> deferredHits;
	struct PendingPuddle
	{
		RE::ActorHandle actor;
		float readyTime = -1.0f;
	};
	struct SilencedImpact
	{
		RE::BGSImpactData* impact = nullptr;
		RE::BSFixedString model;
		RE::BGSTextureSet* decal = nullptr;
		RE::BGSTextureSet* decal2 = nullptr;
		REX::EnumSet<RE::BGSImpactData::IMPACT_DATA_DATA::Flag, std::uint8_t> flags;
	};
	std::vector<PendingPuddle> pendingPuddles;
	std::vector<PendingPuddle> waitingPuddles;
	std::vector<SilencedImpact> silencedImpacts;
	float puddleEndTime = -1000.0f;
	bool dataLoaded = false;
	bool vanillaBloodHidden = false;
	bool vanillaBloodUpdateQueued = false;
	bool effectHookInstalled = false;
	bool bloodModelsBuilt = false;
	std::mutex bloodModelMutex;
	std::unordered_set<std::string> bloodModels;
	std::atomic_bool suppressBloodMeshes{ false };
	struct RecentBurst
	{
		RE::NiPoint3 position;
		RE::ActorHandle target;
		float time = 0.0f;
		bool melee = false;
	};
	std::vector<RecentBurst> recentBursts;
	std::vector<PendingHit> deferredEffectHits;
	void BuildBloodModels();
	bool WantsVanillaBloodHidden() const { return loaded && settings.Enabled && settings.HideVanillaBlood && settings.BloodSprayIntensity > 0.0f; }
	void BuildPuddleEvents(const RE::NiPoint3& a_cameraPosition, float a_deltaTime);
	std::vector<std::pair<uint64_t, uint32_t>> recentExactHits;
	bool precisionFound = false;
	std::vector<ForceField> forces;
	float pollenBudget = 0.0f;
	float gnatBudget = 0.0f;
	std::vector<SpawnEvent> frameEvents;
	std::unordered_map<RE::FormID, WadeTravel> wadeTravel;
	std::unordered_map<RE::FormID, ActorBreath> actorBreath;
	std::vector<RE::NiPointer<RE::Actor>> nearbyActors;
	bool testBurstQueued = false;
	uint32_t leafOverride = 0;
	bool highlightDebris = false;

	eastl::unique_ptr<Buffer> particleBuffer;
	eastl::unique_ptr<Buffer> eventBuffer;
	eastl::unique_ptr<ConstantBuffer> frameConstants;

	winrt::com_ptr<ID3D11SamplerState> linearSampler;
	winrt::com_ptr<ID3D11BlendState> blendState;
	winrt::com_ptr<ID3D11RasterizerState> rasterizerState;
	winrt::com_ptr<ID3D11DepthStencilState> depthStencilState;

	winrt::com_ptr<ID3D11ComputeShader> spawnCS;
	winrt::com_ptr<ID3D11ComputeShader> simulateCS;
	winrt::com_ptr<ID3D11VertexShader> particleVS;
	winrt::com_ptr<ID3D11PixelShader> particlePS;
	bool shaderCompileFailed = false;
	struct DyeLeak
	{
		RE::NiPoint3 position;
		float start = 0.0f;
		float radius = 0.0f;
		bool green = false;
	};
	eastl::unique_ptr<Texture2D> dyeTextures[2];
	eastl::unique_ptr<Texture2D> dyeDeposits;
	eastl::unique_ptr<ConstantBuffer> dyeConstants;
	eastl::unique_ptr<ConstantBuffer> dyeWaterConstants;
	winrt::com_ptr<ID3D11ComputeShader> dyeCS;
	std::vector<DyeLeak> dyeLeaks;
	float2 dyeCentre{};
	float dyeEndTime = -1000.0f;
	uint32_t dyeCurrent = 0;
	bool dyeActive = false;
	bool dyeCompileFailed = false;
	ID3D11ComputeShader* GetDyeCS();
	bool PrepareWaterDye();
	void UpdateWaterDye(float a_deltaTime);
	void StopWaterDye();

	std::unordered_map<RE::BGSTextureSet*, LeafCover> leafTextureCache;
	std::vector<Mover> movers;

	uint32_t nextSlot = 0;
	uint32_t nextLeafSlot = 0;
	uint32_t nextDecalSlot = 0;
	uint32_t nextPuddleSlot = 0;
	float lastBloodTime = -1000.0f;
	RE::NiPoint3 lastBloodPosition{};
	uint32_t eventSeed = 0x1234567u;
	float simulationTime = 0.0f;
	float lastSpawnTime = -1000.0f;
	float lastLeafTime = -1000.0f;
	float ambientBudget = 0.0f;
	float fireflyBudget = 0.0f;
	RE::NiPoint3 lastCameraPosition;
	bool hasLastCamera = false;
	bool clearRequested = true;
	uint32_t lastRenderedFrame = UINT32_MAX;

	DebugInfo debug;
};

#pragma warning(pop)
