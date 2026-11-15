# Decision1 purpose-driven agent — isolated fork

Created at David's request, November14. Base: `13860e50d62698d6dced9fe8028cf51d6374d0d4`, the current experimental dev source. This base preserves native protocol and mechanics repairs; it is not a demonstrated reliable Sokoban-prize policy. Branch `codex/decision1-strategy`, worktree `dg_decision1`, same private `gerster` remote. Original dev and main branches are unchanged.

## Build a separate controller

Place the new orchestration in a separate package/entrypoint rather than extending the old global strategy tree. Reuse the native substrate through explicit adapters. The inherited `bot.py`/manifest still run the old controller; do not switch the manifest or call the new architecture operational until implementation and qualification exist.

The new loop is:

1. **Observe:** public inventory, observed floor loot with location/ownership/uncertainty, reachable acquisition operations, equipment effects, food evidence, known stair graph and recent route/outcome history. Never confuse an inferred corpse or candidate with actual available food.
2. **Choose a purpose:** Decision1 selects preparation, resource acquisition, entrance finding or an explicit revision/recovery purpose. Each purpose includes an observable completion condition, current target and resource/time considerations. No fixed Python XP gate makes that decision first.
3. **Act:** choose an exact operation serving the purpose. Python revalidates and executes a bounded native skill. Food acquisition, pickup, wearing and identifying are distinct stages with distinct receipts. A generic inventory-work delegation is not an adequate replacement for concrete opportunities.
4. **Assess:** actual public postconditions return to Decision1. Purpose persists across commands/floor changes until observed completion, invalidation, a meaningful resource/threat change, or explicit revision. Reversal requires a new purpose decision visible in the trace, not a concealed Python penalty or automatic training fallback.

Native emergency/combat and Sokoban solving remain outside strategic model authority. The stronger inventory expert remains available. No private credentials or native hidden memory enter public state, model prompts or committed artifacts. Stable mechanics belong before dynamic context; cache use requires actual telemetry.

## Evidence required before adoption

- One compact native lifecycle test: observed loot -> selected acquisition -> verified carried item -> equip/use -> purpose-bound travel -> native Sokoban solver handoff. Include stale/blocked/no-input control and emergency preemption. Do not replace this with many isolated happy-path tests.
- Real first-response Decision1 decisions on honestly labeled frozen public situations; preserve failures/UNKNOWNs. A cached response proves replay wiring, not current model capability.
- Normal-scoring fresh full-game smoke with the new controller actually active, exact source/config and valid terminal prize oracle. Discovery mode is diagnostic-only.
- The proposed investment gate is four predeclared seeds run on candidate and comparison (eight games), only after relevant clean gates. Require at least one candidate engine-verified prize and no recurring execution stalls to justify further investment; a single win would not establish reliability. This is a proposed evaluation, not an armed queue or resumed goal.

## What motivated the reset

The existing v2 work transferred low-level choices but lacked a durable strategic purpose and complete acquisition interface. In its first completed game, the bot made20 stair traversals with7 immediate reversals, ended atXL5/AC5 wearing a shield and helm, and died before entering Sokoban. Equipment actions predominantly concern carried items; floor acquisition was left to a vague inventory macro. This does not prove usable body armor was present, but it is an interface deficiency.

Existing v2 evidence: two execution timeouts with nonterminal prizeUNKNOWN, one completed normal game with engine prizeFALSE, no matched improvement result. Keep those outcomes and the unscored lost diagnostic in the record. No architecture or outcome improvement is claimed by creating this fork.

## Current state

The last-chance goal is registered and active. decision1_agent now contains the persistent-purpose reducer, concrete public floor loot/one-unit pickup, exact armor transitions, bounded native route/exploration adapters and the Decision1 purpose/revision client. Recorded native diagnostic3205 verified a natural floor helm -> carried inventory -> worn armor (AC6 to5) -> one purpose-bound route movement, with stale rejection/no-input suppression and injected suspension/resumption controls. The earlier zero-API pickup diagnostic failed on a nullable item predicate; that failure is preserved and repaired. Evidence lives in the parent evals/decision1_last_chance/native_acquisition_v5 and decision_owner_result.json.

world.py and controller.py now connect purpose selection to exact item work, public completion and a separate explicit native survival/combat/puzzle composition. Native_controller_v3 uses production ticks with scripted replies for natural helm acquisition/wear/travel. Native_connected_v3 uses the full native composition on a recorded entrance: normal commands deliberately remove/drop the actor's shield, then the controller observes/acquires/equips it, survives an injected callback interruption without changing purpose, enters Sokoban, and issues one native solver operation (25 lifecycle inputs,6 solver inputs). This manufactured opportunity and injected test signal are execution evidence, not natural opportunity recall, actual threat survival or autonomous prize success.

The entrypoint/manifest remains unchanged. Runtime driver integration, restart persistence, real Decision1 responses, broader skill qualification and the fixed normal-scoring trial remain pending. No scoring game or paid request has begun (0/8). The eight-game last-chance trial includes its first candidate smoke; no automatic expansion or promotion.
