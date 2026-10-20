# Identification-only advisor

Default OFF: `GEMINI_ITEM_ID=False`. This is a separate, bounded Gemini adapter, not a general game controller. No paid calls were made during validation. Building it does not authorize enabling paid consultations.

Python checks calm, normal input, non-atomic execution, satiated/normal hunger, useful missing public item knowledge and an available supported action. Other broad model controllers must be disabled. Default budget: 20 consultations/game, minimum 200 turns between consultations, hard maximum 200. Unchanged opportunities are deduplicated; an unproductive BUC inspection is not repeated for the same item facts.

The initial action menu is deliberately small: continue, read a publicly known identify scroll with an explicit inventory target, or inspect already-known BUC through the existing native inventory query. BUC inspection cannot discover genuinely unknown BUC. Existing automatic shop/altar/engraving logic is not exposed as callable actions here. No unknown potion testing or equipment experiments are authorized by this advisor.

`item_id_context.txt` contains static identification mechanics and priorities before the explicit cache breakpoint. The dynamic request contains public inventory facts, unmet healing/escape knowledge needs, legal actions and a snapshot ID. Hidden engine state is excluded. Responses must select one offered action and bind to that snapshot; Python rechecks legality and records native execution receipts. Unexpected follow-up menus cannot invoke the broad advisor. The transport pins the existing project Gemini model, disables provider fallback and parses usage/cache telemetry.

Validation: native fixture verified scroll consumption and identification of a teleportation wand, refusal controls, deduplication and an offline transport roundtrip. A separate diagnostic child subsequently read engine memory and confirmed known/dknown/bknown, type-name knowledge and charges. One complete development game with simulated replies made three consultations, 21 native query inputs, no repeated unchanged inspections and zero API calls. It gained no information and died to a kitten at turn 6561, prize FALSE. This proves integration only; real Gemini judgment, live cache effectiveness and survival benefit remain untested.

Mechanics checked against NetHack 3.6.7 read.c identify effect, objnam.c:1344-1380 and invent.c:2944-2980; cached wiki Identification.txt. Tooling and frozen evidence live in the parent repository.
