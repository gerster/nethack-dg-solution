"""Native shadow neutrality and public prompt checks; no bot or API calls."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
from nle.nethack import nethack

BASE = Path(__file__).resolve().parent
WORK = BASE / '_work'
KEYS = ('message', 'blstats', 'misc', 'tty_chars', 'tty_colors', 'tty_cursor', 'inv_strs', 'inv_letters')
# Inventory display, wield selection/cancel, eat selection/cancel, name text/cancel.
ACTIONS = [32] * 8 + list(b'i\x1b' + b'w*\x1b' + b'e\x1b' + b'#name\n\x1b') + [46] * 3

def run(enabled):
    env = {'NLE_PUBLIC_SHADOW': '1'} if enabled else {}
    with patch.dict(os.environ, env):
        if not enabled:
            os.environ.pop('NLE_PUBLIC_SHADOW', None)
        with patch.object(nethack, 'DLPATH', str(WORK / 'build/libnethack.so')):
            game = nethack.Nethack(observation_keys=KEYS,
                playername='Agent-val-dwa-law-fem', ttyrec=None,
                hackdir=str(WORK / 'build/dat'), copy=True)
            try:
                game.set_initial_seeds(7, 7, False)
                obs = game.reset()
                dll = ctypes.CDLL(game.dlpath)
                getter = dll.nle_public_request_json
                getter.restype = ctypes.c_char_p
                frames, events = [], []
                for action in ACTIONS:
                    obs, done = game.step(action)
                    frames.append(hashlib.sha256(b''.join(a.tobytes() for a in obs)).hexdigest())
                    raw = getter()
                    event = json.loads(raw) if raw else None
                    events.append({'action': action, 'event': event,
                        'message': bytes(obs[0]).split(b'\0')[0].decode('latin1'),
                        'misc': obs[2].tolist()})
                    if done:
                        raise AssertionError('Unexpected terminal game')
            finally:
                game.close()
    return frames, events

def main():
    installed_before = hashlib.sha256(Path(nethack.DLPATH).read_bytes()).hexdigest()
    off, off_events = run(False)
    on, events = run(True)
    assert off == on, 'Shadow changed public observations'
    assert all(row['event'] is None for row in off_events)
    assert all(row['event'] for row in events)
    sequences = [row['event']['sequence'] for row in events]
    assert all(a < b for a, b in zip(sequences, sequences[1:]))
    questions = [row for row in events if row['event']['kind'] == 'question']
    assert questions, 'No native question exercised'
    menus = [row for row in events if row['event']['kind'] == 'menu']
    assert menus and any(row['event']['menu_rows'] for row in menus), 'No native menu exercised'
    for row in questions:
        prompt = row['event']['prompt']
        assert prompt and prompt in row['message'], (prompt, row['message'])
    assert hashlib.sha256(Path(nethack.DLPATH).read_bytes()).hexdigest() == installed_before
    receipt = {'schema': 1, 'public_observations_identical': True,
        'frames_per_arm': len(on), 'installed_unchanged': True,
        'library_sha256': hashlib.sha256((WORK / 'build/libnethack.so').read_bytes()).hexdigest(),
        'window_patch_sha256': hashlib.sha256((WORK / 'source/win/rl/winrl.cc').read_bytes()).hexdigest(),
        'events': events, 'limitations': ['No response consumer or session binding',
            'Scripted input only; no gameplay or learned-policy efficacy evidence']}
    (WORK / 'shadow_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'frames': len(on), 'question_frames': len(questions), 'menu_frames': len(menus), 'neutrality': 'PASS'}))

if __name__ == '__main__':
    main()
