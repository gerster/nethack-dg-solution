"""Direct Google Gemini 4 Neon transport & rare-expert inventory adapter.

Uses the macOS Keychain 'gemini api key' credential (never logged or stored).
Provides:
- call_gemini_neon_json(): bounded JSON-mode generateContent call to
  models/gemini-4-neon.
- rare_expert_reason(): deterministic trigger for high-leverage inventory states
  (magic marker, wishing, charging, multi-target identify, shop-ID bundles).
- GeminiNeonExpert: drop-in full_planner for Decision1TieredAdapter.
"""
import copy
import hashlib
import json
import time
from types import SimpleNamespace
import urllib.error
import urllib.request

from .decision1_expert_context import build_expert_payload
from .decision1_transport import _keychain_key
from .deepseek_advisor import DeepSeekError
from .expert_response_framing import decode_json_object
from .item_id_response import parse_response

NEON_MODEL = 'models/gemini-4-neon'
NEON_ENDPOINT = (
    'https://generativelanguage.googleapis.com/v1beta/'
    f'{NEON_MODEL}:generateContent'
)


def call_gemini_neon_json(
    *,
    system_prompt,
    user_prompt,
    key_loader=_keychain_key,
    opener=urllib.request.urlopen,
    timeout=45.0,
    max_output_tokens=4096,
    temperature=0.1,
    thinking_budget=None,
):
    """Call models/gemini-4-neon with strict JSON output. Never logs credentials."""
    key = key_loader()
    if not isinstance(key, str) or not key:
        raise DeepSeekError('credential_unavailable', {'transport': 'google_gemini_neon', 'model': NEON_MODEL})
    gen_cfg = {
        'temperature': float(temperature),
        'maxOutputTokens': int(max_output_tokens),
        'responseMimeType': 'application/json',
    }
    if thinking_budget is not None:
        gen_cfg['thinkingConfig'] = {'thinkingBudget': int(thinking_budget)}
    payload = {
        'systemInstruction': {'parts': [{'text': str(system_prompt)}]},
        'contents': [{'role': 'user', 'parts': [{'text': str(user_prompt)}]}],
        'generationConfig': gen_cfg,
    }
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        NEON_ENDPOINT,
        data=body,
        headers={'x-goog-api-key': key, 'Content-Type': 'application/json'},
    )
    t0 = time.monotonic()
    try:
        with opener(req, timeout=timeout) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as err:
        code = err.code
        err.close()
        raise DeepSeekError(
            'transport',
            {'transport': 'google_gemini_neon', 'model': NEON_MODEL,
             'status': 'http_error', 'http_status': code},
        ) from None
    except (TimeoutError, urllib.error.URLError):
        raise DeepSeekError(
            'transport',
            {'transport': 'google_gemini_neon', 'model': NEON_MODEL,
             'status': 'transport_failure'},
        ) from None
    except (ValueError, UnicodeError):
        raise DeepSeekError(
            'malformed',
            {'transport': 'google_gemini_neon', 'model': NEON_MODEL,
             'status': 'malformed'},
        ) from None
    latency_s = round(time.monotonic() - t0, 3)
    candidates = data.get('candidates') if isinstance(data, dict) else None
    if not isinstance(candidates, list) or not candidates:
        raise DeepSeekError(
            'malformed',
            {'transport': 'google_gemini_neon', 'model': NEON_MODEL, 'status': 'empty_candidates'},
        )
    parts = (candidates[0].get('content') or {}).get('parts') or []
    text = ''.join(p.get('text', '') for p in parts if isinstance(p, dict) and not p.get('thought'))
    if not text.strip():
        text = ''.join(p.get('text', '') for p in parts if isinstance(p, dict))
    usage = data.get('usageMetadata') if isinstance(data, dict) else {}
    meta = {
        'transport': 'google_gemini_neon',
        'model': NEON_MODEL,
        'expert_model': NEON_MODEL,
        'latency_s': latency_s,
        'input_tokens': usage.get('promptTokenCount'),
        'output_tokens': usage.get('candidatesTokenCount'),
        'thoughts_tokens': usage.get('thoughtsTokenCount'),
        'total_tokens': usage.get('totalTokenCount'),
        'actual_cost': None,
    }
    return text, meta, data


def rare_expert_reason(packet):
    """Return a deterministic escalation reason for high-leverage inventory states, else None."""
    actions = packet.get('legal_actions') or {}
    if not isinstance(actions, dict) or len(actions) < 2:
        return None
    action_list = [v for k, v in actions.items() if k != 'continue' and isinstance(v, dict)]
    if not action_list:
        return None
    action_types = {a.get('action') for a in action_list}
    if 'write' in action_types or 'write_scroll' in action_types:
        return 'rare_magic_marker'
    if 'charge' in action_types or 'charge_wand' in action_types:
        return 'rare_charging'
    if 'wish' in action_types or 'rub_lamp' in action_types:
        return 'rare_wish_or_lamp'
    # Check if any carried item in the packet is a magic marker / wand of wishing / magic lamp
    items = packet.get('inventory') or packet.get('items') or []
    for it in items:
        if not isinstance(it, dict):
            continue
        kt = (it.get('known_type') or '').lower()
        txt = (it.get('text') or '').lower()
        if kt in ('magic marker', 'wishing', 'magic lamp') or 'wand of wishing' in txt or 'magic marker' in txt:
            return f'rare_item:{kt or "special"}'
    # Multi-target identify scroll choice (>=2 candidate targets)
    id_targets = {a.get('identify_target') for a in action_list if a.get('action') == 'read' and a.get('identify_target')}
    if len(id_targets) >= 2:
        return 'rare_multi_identify'
    # Shop-ID / shop-purchase bundle
    if action_types & {'buy_identify', 'fund_identify', 'quote_shop_item', 'buy_shop_armor', 'buy_shop_food'}:
        return 'rare_shop_bundle'
    return None


class GeminiNeonExpert:
    """Direct Google models/gemini-4-neon expert implementing full_planner.create()."""

    def __init__(self, *, opener=urllib.request.urlopen, key_loader=_keychain_key, timeout=45.0):
        self.model = NEON_MODEL
        self.timeout = float(timeout)
        self.opener = opener
        self.key_loader = key_loader
        self.request_info = {}
        self.last_response = None

    def create(self, *, system, messages):
        self.request_info = {}
        self.last_response = None
        if len(messages) != 1 or messages[0].get('role') != 'user':
            raise DeepSeekError('config')
        packet = json.loads(messages[0]['content'])
        original = copy.deepcopy(packet)
        payload, mapping = build_expert_payload(packet, 'anthropic/claude-opus-5.5')
        if packet != original:
            raise DeepSeekError('request_mutation')
        sys_text = payload['messages'][0]['content']
        user_text = payload['messages'][1]['content']
        body_hash = hashlib.sha256(user_text.encode('utf-8')).hexdigest()
        self.request_info = {
            'transport': 'google_gemini_neon',
            'request_snapshot_id': packet.get('snapshot_id'),
            'reply_binding': 'python_request_snapshot_v2',
            'request_sha256': body_hash,
            'request_bytes': len(user_text.encode('utf-8')),
            'system_sha256': hashlib.sha256(sys_text.encode('utf-8')).hexdigest(),
        }
        text, meta, raw = call_gemini_neon_json(
            system_prompt=sys_text,
            user_prompt=user_text,
            key_loader=self.key_loader,
            opener=self.opener,
            timeout=self.timeout,
        )
        self.last_response = copy.deepcopy(raw)
        try:
            decision, framing = decode_json_object(text)
            if decision.get('choice') not in mapping:
                raise ValueError(f"Unoffered expert choice: {decision.get('choice')!r}")
            decision['choice'] = mapping[decision['choice']]
            bound = parse_response(
                json.dumps(decision),
                packet,
                planning=packet.get('scope') == 'inventory_preparation_v1',
            )
        except ValueError:
            err_meta = dict(meta, stage='neon_expert_validation', status='malformed',
                            raw_unaccepted_reply=text[:400])
            raise DeepSeekError('malformed', err_meta) from None
        meta['response_framing'] = framing
        meta['request_snapshot_id'] = packet.get('snapshot_id')
        meta['reply_binding'] = 'python_request_snapshot_v2'
        return SimpleNamespace(
            content=[SimpleNamespace(type='text', text=json.dumps(bound))],
            metadata=meta,
        )
