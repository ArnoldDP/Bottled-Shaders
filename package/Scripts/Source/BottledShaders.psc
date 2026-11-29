Scriptname BottledShaders Hidden
{Functions that other mods can call to drive Bottled Shaders' Advanced Skin.}

; The version of the skin condition functions below. 0 or an error means they are not available.
Int Function GetSkinConditionAPIVersion() Global Native

; Sets how flushed, pale and frostbitten an actor's skin looks. Each amount runs from 0 (none) to 1 (full).
; The change fades in over about a second and a half, and stays until it is set again or cleared.
; It is not saved: set it again after a game is loaded.
Function SetSkinCondition(Actor akActor, Float afFlush, Float afPallor, Float afFrostbite) Global Native

; Returns the actor's skin to normal. The same as setting all three amounts to 0.
Function ClearSkinCondition(Actor akActor) Global Native
