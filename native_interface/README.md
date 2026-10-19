# Isolated public interface development

Shadow structured requests only; no bot consumer or response interface. Design: tooling repository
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
menu and More; ordinary key/direction semantics remain unclassified. No menu rows
or selectors are exported yet. `NLE_PUBLIC_SHADOW=1` enables capture only in the
isolated library; the test does not alter bot runtime configuration.
