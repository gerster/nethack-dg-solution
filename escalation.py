"""(ours) "Is the code out of its depth?" detector -- LOG ONLY, never changes an action.

Enabled with AA_FORENSICS_DIR (writes events-<pid>-<game>.jsonl and final-<pid>-<game>.json there). Each event is a
candidate trigger for escalating to a model; the analysis (escalation_report.py) measures how often each fires and
how often death or a stall follows, so only rare, predictive triggers ever get an LLM attached.

Signals
  prompt_escaped   a prompt/menu on screen was answered with ESC (the code had no answer for it)
  stall            the game clock did not move for 150 consecutive actions
  esc_streak       20+ consecutive ESCs (the driver's fallback action)
  driver_restart   the AutoAscend thread was restarted (livelock / crash)
  danger           turns-to-death < 3: HP / expected damage per turn of adjacent monsters (mhitu.c to-hit,
                   monst.c attacks, kb/monsters.json)
  status           a deadly status appeared (stoned, slimed, strangled, food poisoning, terminally ill) or
                   lycanthropy ('You feel feverish')
  branch           entered another dungeon branch (dnum changed)
  use              an item was read/quaffed/zapped/worn/put on/applied (item-use accounting)
"""
import json
import os
from pathlib import Path

# (fix 2026-09-29) bundled with the solution (kb/ next to this file); the old path was the solution's PARENT, so a copy of
# the solution on its own (the arena's submission, run_batch snapshots) had no table: their_dpt() == 0 for every monster
_HERE = Path(__file__).resolve().parent
_KB = next((p for p in (_HERE / "kb" / "monsters.json", _HERE.parent / "kb" / "monsters.json") if p.exists()),
           _HERE / "kb" / "monsters.json")
_MELEE = {"claw", "bite", "kick", "butt", "tuch", "stng", "hugs", "weap", "tent", "engl"}
_DEADLY = {1: "stoned", 2: "slimed", 4: "strangled", 8: "food poisoning", 16: "terminally ill"}
_USE_KEYS = {ord("r"): "read", ord("q"): "quaff", ord("z"): "zap", ord("P"): "put on", ord("W"): "wear",
             ord("a"): "apply", ord("w"): "wield"}
# peaceful by role (map glyphs don't say): shopkeepers, guards, priests, the watch, the Oracle
_PEACEFUL = {"shopkeeper", "guard", "aligned priest", "high priest", "watchman", "watch captain", "Oracle",
             "prisoner", "soldier ant larva"}
_PROMPT_HINTS = ("What do you want", "For what do you wish", "genocide", "In what direction", "Call a", "[yn",
                 "What monster", "Where do you want", "--More--")


def _load_dpt():
    try:
        mons = json.loads(_KB.read_text())
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for m in mons:
        dmg = sum(max(a["n"] * (a["d"] + 1) / 2, 4.5 if a["type"] == "weap" else 0)
                  for a in m["attacks"] if a["type"] in _MELEE)
        out[m["name"]] = (m["level"], dmg, max(1, m["speed"]))
    return out


_DPT = _load_dpt()


def _load_ranged():
    try:
        return {m["name"] for m in json.loads(_KB.read_text())
                if any(a["type"] in ("brea", "spit", "gaze", "magc") for a in m["attacks"])}
    except Exception:  # noqa: BLE001
        return set()


_RANGED = _load_ranged()


def has_ranged_attack(name):
    """breath, spit, gaze or spell attack (monst.c via kb/monsters.json)"""
    return name in _RANGED


def their_dpt(name, our_ac):
    lvl, dmg, speed = _DPT.get(name, (0, 0, 12))
    acv = our_ac if our_ac >= 0 else -(abs(our_ac) + 1) / 2
    p = min(1.0, max(0.05, (10 + acv + lvl - 1) / 20))
    return p * dmg * speed / 12


class Detector:
    def __init__(self, out_dir, pid, game, driver):
        self.f = Path(out_dir) / f"events-{pid}-{game}.jsonl"
        self.final = Path(out_dir) / f"final-{pid}-{game}.json"
        self.driver = driver
        self.prev_msg, self.prev_action = "", None
        self.turn, self.same_turn, self.esc = -1, 0, 0
        self.restarts = getattr(driver, "_restarts", 0)
        self.last_danger, self.cond, self.dnum = -99, 0, 0
        self.pending_use, self.last_obs = None, None

    def _emit(self, kind, b, **kw):
        rec = {"t": int(b[20]), "kind": kind, "hp": int(b[10]), "hpmax": int(b[11]), "depth": int(b[12]),
               "dnum": int(b[23]), "xl": int(b[18]), **kw}
        try:
            with open(self.f, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    def step(self, obs, action):
        import nle.nethack as nh
        b = obs["blstats"]
        t = int(b[20])
        msg = bytes(obs["message"]).split(b"\0")[0].decode("latin-1").strip()
        self.last_obs = obs
        # prompt answered with ESC (the action answers the message currently on screen)
        if action == 27 and any(h in msg for h in _PROMPT_HINTS) and "--More--" not in msg:
            self._emit("prompt_escaped", b, msg=msg[:120])
        # item use: the command key, then the item letter at 'What do you want to ...'
        if self.pending_use and 65 <= action <= 122 and "What do you want to" in msg:
            letters = [chr(int(x)) for x in obs["inv_letters"]]
            strs = [bytes(r).split(b"\0")[0].decode("latin-1") for r in obs["inv_strs"]]
            item = dict(zip(letters, strs)).get(chr(action), "?")
            self._emit("use", b, verb=self.pending_use, item=item[:80])
            self.pending_use = None
        elif action in _USE_KEYS and "What do you want to" not in msg:
            self.pending_use = _USE_KEYS[action]
        elif "What do you want to" not in msg:
            self.pending_use = None if action != 27 else self.pending_use
        # stall / ESC streak / restarts
        self.same_turn = self.same_turn + 1 if t == self.turn else 0
        self.turn = t
        if self.same_turn == 150:
            self._emit("stall", b, msg=msg[:120])
        self.esc = self.esc + 1 if action == 27 else 0
        if self.esc == 20:
            self._emit("esc_streak", b, msg=msg[:120])
        r = getattr(self.driver, "_restarts", 0)
        if r > self.restarts:
            self._emit("driver_restart", b, n=r)
        self.restarts = r
        # deadly status / lycanthropy
        cond = int(b[25])
        new = cond & ~self.cond
        for bit, name in _DEADLY.items():
            if new & bit:
                self._emit("status", b, what=name)
        self.cond = cond
        if "You feel feverish" in msg:
            self._emit("status", b, what="lycanthropy")
        # branch change
        if int(b[23]) != self.dnum:
            self._emit("branch", b, frm=self.dnum, to=int(b[23]))
            self.dnum = int(b[23])
        # danger: turns-to-death < 3 from adjacent monsters
        if t - self.last_danger >= 20:
            y, x = int(b[1]), int(b[0])
            g = obs["glyphs"]
            adj, dpt = [], 0.0
            for yy in range(max(0, y - 1), min(g.shape[0], y + 2)):
                for xx in range(max(0, x - 1), min(g.shape[1], x + 2)):
                    gl = int(g[yy, xx])
                    if (yy, xx) != (y, x) and nh.GLYPH_MON_OFF <= gl < nh.GLYPH_PET_OFF:
                        name = nh.permonst(nh.glyph_to_mon(gl)).mname
                        if name in _PEACEFUL:
                            continue
                        adj.append(name)
                        dpt += their_dpt(name, int(b[16]))
            if dpt > 0 and int(b[10]) / dpt < 3:
                self.last_danger = t
                self._emit("danger", b, adj=adj, ttd=round(int(b[10]) / dpt, 2))
        self.prev_msg, self.prev_action = msg, action

    def close(self):
        obs = self.last_obs
        if obs is None:
            return
        try:
            strs = [bytes(r).split(b"\0")[0].decode("latin-1") for r in obs["inv_strs"]]
            b = obs["blstats"]
            self.final.write_text(json.dumps({"t": int(b[20]), "depth": int(b[12]), "xl": int(b[18]),
                                              "inv": [s for s in strs if s]}))
        except Exception:  # noqa: BLE001
            pass
