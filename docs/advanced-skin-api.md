# Advanced Skin: interface for other mods

Advanced Skin can tint an actor's skin to show its condition. It decides nothing on its own: another mod
(survival, weather, a scene framework) tells it how flushed, pale or frostbitten each actor is, and the
skin shader draws it.

| Amount    | 0 to 1 | What it looks like                                                                 |
| --------- | ------ | ---------------------------------------------------------------------------------- |
| Flush     | 0–1    | Redder skin, strongest on the face and on thin skin such as ears, nose and lips.   |
| Pallor    | 0–1    | Lighter, slightly sallow skin with the red drained out, strongest on the face.     |
| Frostbite | 0–1    | Waxy blue-grey on the thinnest skin first, spreading as the amount rises, with reddened skin around it. |

The amounts combine: an actor can be pale and frostbitten at once.

- Values outside 0–1 are clamped; NaN counts as 0.
- A change fades in or out over about a second and a half, so set values as abruptly as you like.
- A value stays until it is set again or cleared. Setting all three to 0 is the same as clearing.
- Nothing is saved with the game. Set your values again after a load.
- If two mods set the same actor, the last call wins. There is no blending between callers.
- "Thin skin" comes from the skin's subsurface map. Without one, flush and pallor still work, and
  frostbite shows only as reddening.
- Actors are identified by form ID. Advanced Skin must be enabled for anything to show.

To see what each amount looks like without writing code, open Advanced Skin's Debug section and use
"Preview skin condition".

## SKSE plugins

Three functions are exported from `CommunityShaders.dll`. They can be called from any thread.

```cpp
uint32_t BottledShaders_SkinConditionAPIVersion();  // 1
void BottledShaders_SetActorSkinCondition(uint32_t formID, float flush, float pallor, float frostbite);
void BottledShaders_ClearActorSkinCondition(uint32_t formID);
```

Look them up once, after `kPostLoad`, and treat a missing function as "not installed":

```cpp
using SetSkinCondition = void (*)(uint32_t, float, float, float);

SetSkinCondition setSkinCondition = nullptr;
if (const auto module = GetModuleHandleW(L"CommunityShaders.dll"))
    setSkinCondition = reinterpret_cast<SetSkinCondition>(GetProcAddress(module, "BottledShaders_SetActorSkinCondition"));

if (setSkinCondition)
    setSkinCondition(actor->GetFormID(), 0.0f, 0.0f, 0.6f);  // frostbite at 60%
```

## Papyrus

The same three functions are global natives on the `BottledShaders` script.

```papyrus
Int Function GetSkinConditionAPIVersion() Global Native
Function SetSkinCondition(Actor akActor, Float afFlush, Float afPallor, Float afFrostbite) Global Native
Function ClearSkinCondition(Actor akActor) Global Native
```

```papyrus
If BottledShaders.GetSkinConditionAPIVersion() >= 1
    BottledShaders.SetSkinCondition(Game.GetPlayer(), 0.8, 0.0, 0.0)  ; flushed after a sprint
EndIf
```

Calling a native function of a script whose plugin is not installed logs a Papyrus error and returns 0,
so the version check above is safe without Bottled Shaders present, as long as `BottledShaders.pex` is.
