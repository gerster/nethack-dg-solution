# Isolated public interface development

No runtime hook or structured events yet. Design: tooling repository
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
