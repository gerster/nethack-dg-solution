# Isolated public interface development

Structured requests and opt-in test response adapter; no bot consumer. Design: tooling repository
`docs/public_native_interface.md`. Build files ignored under `_work`.
From project root, use its existing `.venv/bin/python`:

```
.venv/bin/python dg_dev/native_interface/prepare.py
.venv/bin/python dg_dev/native_interface/build.py
.venv/bin/python dg_dev/native_interface/load_check.py
```

Preparation refuses overwrite. Build downloads public dependencies if absent;
there is no paid service. Corrects unsupported upstream FetchContent GIT_HASH
into GIT_TAG only in the disposable source copy. Receipt captures actual git
revisions, source digest, library digest and public turn/input observations.
Load check temporarily redirects DLPATH inside its own Python process, uses
built nhdat, and verifies installed library hash unchanged. It does not install
anything, run the bot, or establish equivalence/strategy/prize benefit.
Next gate: shadow public requests, actual tty selectors, stale response binding.

After the initial load gate, apply `instrument.py`, rerun `build.py`, then
`shadow_check.py`. Instrumentation refuses double application. Shadow receipt
compares all selected public arrays byte-for-byte across identical scripted inputs.
The request kind distinguishes native questions, text, extended-command entry,
menu and More; ordinary key/direction semantics remain unclassified. Menu rows
come from actual tty records at input suspension, after selector assignment.
Only displayed strings, selectors and user selection flags are exported. `NLE_PUBLIC_SHADOW=1` enables capture only in the
isolated library; the test does not alter bot runtime configuration.

`response_check.py` verifies actual menu-selected dagger wield and cancellation,
plus stale/foreign/tampered/invalid/replayed requests consuming zero native keys.
`response.py` binds a wrapper-session nonce and exact current native request.
Only ESC and unique menu item selectors are authorized. No generic command,
question, text or group-selection executor; no pagination guarantee. Sequence
is per native input suspension, so each text character has a fresh binding.
The adapter must have sole input ownership during a transaction; callers must
not retain it across native resets. Source references: winrl.cc wrappers;
win/tty/wintty.c:3000-3090 assigns actual selectors before tty_select_menu.

`pagination_check.py` exercises the native five-page command list, compares
public observations on/off, matches page text to the tty screen and refuses
a previous-page request without input. A tty input hook records the actual
current page; exported menu rows contain only that page, not all cached rows.
Source: win/tty/wintty.c:1903-2024. Auto-assigned selectable letters, group
selection and count selection remain unverified.

`wield_task_check.py` runs carried dagger wield and original sword restoration
through the task adapter, handles at most four More acknowledgements and verifies
actual public weapon-in-hand plus normal-command receipts. Missing target, task
restart and foreign question controls send zero inputs. `src/cmd.c:5784-5869`
provides a one-shot command-entry event; count/prefix continuations remain key
requests. This avoids mistaking an arbitrary unclassified key prompt for a
command boundary. The task stops unresolved on unexpected input; it cannot
resume movement itself. English wield prompt matching remains a compatibility
check, not a claim that every semantic prompt is natively typed. No production
bot hook, fried-tin/drop pickup integration, welded or active-threat controls yet.

`agent_bridge_check.py` exercises actual AutoAscend drop/pickup/wield/search.
Optional env native_request/bind_native_input methods select native wield;
otherwise the existing parser remains active. Every input goes through
Agent.step and ordinary update/More handling. Request and intended key are
rebound at the environment boundary. Public inventory verifies the primary.
Stale-request/wrong-key controls send no native input. This in-process bridge
is not installed in the production arena's separate process. Voluntary drop
is not fried-tin loss. Source: NetHack 3.6.7 src/wield.c:259 (dowield),
NLE win/rl/winrl.cc:1014 (question callback, unpatched reference).

`fried_recovery_check.py` reuses the existing fixed native meal fixture without
editing it. It substitutes only the isolated engine and in-process AgentBridge.
Four cases: actual fried tin + recovery/ordinary-task resumption, boiled tin,
welded primary, passive-eye + competing throw refusal. Reports each case,
public messages, task events, ordinary handoff and actual bound wield count.
Wizard setup is explicit, not a replay of the exact historical Excalibur game.

Arena integration audit: nethackers/arena/environment.py:106-121 returns public
observation mappings; arena/sandbox.py:139-152 sends those mappings over its
connection. A public request envelope can therefore travel with observations;
ctypes handles must remain in the engine process. dg_dev/arena_adapter.py must
bind responses against the latest delivered request and intended action. A
separate native-library choice also needs oracle ABI validation before a full
game; successful in-process fixtures do not waive that gate. The current source
interface remains opt-in development code, absent from the normal game runner.

`transport_check.py` exercises an actual spawned process + Pipe + production
ArenaEnvAdapter action/observation queues. Native engine/getter stay in parent;
only public uint8 JSON arrays travel to child. Native dagger wield and normal
command return verified; stale request/wrong bound key queue no action. Exact
wire allowlist rejects added hidden fields. ArenaEnvAdapter enables native wield
only after a valid envelope arrives and refuses disappearance mid-game. Ordinary
observations leave the old parser path active. No full arena launcher/hook yet.

`arena_hook.install` explicitly selects a hash-checked native library and nhdat
inside a new arena process; importing the module does nothing. The real arena
reset/step methods attach public packets. A getter resolves against the loaded
engine then releases its extra dlopen reference, preserving NLE engine resets.
`arena_hook_check.py` checks two real arena resets, distinct sessions, native
search and unchanged installed library. It also checks default prize validation
rejects this different engine and the independently validated explicit manifest
accepts it. Tooling local_learning/validate_interface_prize.py runs both original
prize fixture modes, retaining baseline validation unchanged. No fullgame yet.
