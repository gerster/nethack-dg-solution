# Decision1 purpose-driven agent — isolated fork

Created at David's request, November14. Base: `13860e50d62698d6dced9fe8028cf51d6374d0d4`, the current experimental dev source. This base preserves native protocol and mechanics repairs; it is not a demonstrated reliable Sokoban-prize policy. Branch `codex/decision1-strategy`, worktree `dg_decision1`, same private `gerster` remote. Original dev and main branches are unchanged.

## Build a separate controller

Place the new orchestration in a separate package/entrypoint rather than extending the old global strategy tree. Reuse the native substrate through explicit adapters. The arena hardcodes bot.py/make_agent. That entrypoint now selects the separate PurposeDriver when DECISION1_PURPOSE_AGENT=true, and byte-identical legacy_bot.py/AutoAscendDriver when false. This mode is the only intended strategic difference between the matched arms.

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

The goal is ACTIVE. The controller, public world/adapters and explicit native composition are implemented. Actual arena entrypoint initialization and one state-preserving thread restart passed (native_driver_v4). Natural helm acquisition/wear, ordinary weapon stack pickup, no-effect suppression across LOOK, stale refusal, persistent purpose, connected entry/solver handoff and optional HTTP400 recovery passed native diagnostics. Two-layer dressing followed by real native combat/recovery restored the pending cloak (native_layers_v3). These are controlled recorded-prefix diagnostics, not autonomous prize outcomes.

Decision1 first responses on three frozen development situations selected useful preparation or retained unfinished preparation. Exactly three paid Google requests used21,176 input tokens/0 output; actual invoice and cache use UNKNOWN. These cases preceded the final expanded food/fountain/training menus and are not full-menu validation. No new paid expert request. The scoring configuration uses authorized DeepSeek inventory fallback, not Opus; Decision1 alone owns calm strategy.

Concrete stages now include public ordinary loot, armor physical transitions, food purchase/stash, public recovery jobs, bounded fountain approach/one dip, routes/exploration/search and existing bounded inventory expert referral. Model purposes persist through native preemption; native combat and puzzle remain authoritative. No opportunity coverage/generalization/prize benefit is inferred from wiring.

The eight-game trial has not started (0/8). Four fresh seeds973240001 through973240004 are predeclared before scoring; candidate smoke counts in the eight. No source changes, replacements or automatic expansion once started. Valid terminal engine prize authority remains necessary. Original dev/main and promotion HOLD are unchanged.
