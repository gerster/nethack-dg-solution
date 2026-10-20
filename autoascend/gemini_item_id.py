"""Identification-only Gemini transport; shares existing parser/pacing, no broad prompt."""
import hashlib,json
from . import jf_config
from .gemini_advisor import GeminiClient
from .deepseek_advisor import DeepSeekError
from .item_id_advisor import SYSTEM

class GeminiItemIDClient(GeminiClient):
    def __init__(self):
        if not jf_config.GEMINI_ITEM_ID:raise DeepSeekError('config')
        # Independent configuration: never enable the broad DeepSeek/Haiku route.
        self.model=jf_config.ITEM_ID_MODEL
        if self.model!='google/gemini-3.8-flash':raise DeepSeekError('config')
        self.reasoning='low';self.max_tokens=2048;self.timeout=30.;self.attempt_timeout=30.
        self.history_bytes=100000;self.request_info={}
    def _wire(self,messages):
        if len(messages)!=2 or messages[0]!={'role':'system','content':SYSTEM}or messages[1]['role']!='user':raise DeepSeekError('config')
        p=json.loads(messages[1]['content'])
        if p.get('scope')!='item_identification_only_v1'or not p.get('snapshot_id'):raise DeepSeekError('config')
        items={item['ref']:item for item in p['items']}
        for action in p['legal_actions'].values():
            if action=={'action':'continue'}:continue
            if (action.get('action')=='select_identify_target'
                    and set(action)=={'action','letter'} and action['letter'] in items
                    and p.get('decision_boundary')=='native_identify_menu'):
                continue
            if action.get('action')=='inspect_buc'and set(action)=={'action','letter'}:continue
            if (action.get('action')in ('altar_test','engrave_wand')and set(action)=={'action','letter'}
                    and action['letter']in items):continue
            if (action.get('action')=='quote_shop_item'and set(action)=={'action','y','x','glyph'}
                    and all(type(action[k])is int for k in ('y','x','glyph'))):continue
            if (action.get('action')=='quote_identify_target'
                    and set(action)=={'action','y','x','glyph','identify_target'}
                    and action['identify_target']in items
                    and all(type(action[k])is int for k in ('y','x','glyph'))):continue
            if (action.get('action')=='read' and set(action)=={'action','letter','identify_target'}
                    and items.get(action['letter'],{}).get('known_type')=='identify'
                    and action['identify_target']in items and action['identify_target']!=action['letter']):continue
            if (action.get('action')=='buy_identify_target'
                    and set(action)=={'action','y','x','glyph','price','identify_target'}
                    and action['identify_target']in items
                    and all(type(action[k])is int for k in ('y','x','glyph','price'))
                    and 0<action['price']<=60):continue
            raise DeepSeekError('config')
        self.request_info.update(transport='gemini_item_id_responses',core_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),requested_provider='google-vertex/global')
        return 'https://openrouter.ai/api/v1/responses',{'model':self.model,
          'input':[{'role':'system','content':[{'type':'input_text','text':SYSTEM,'prompt_cache_breakpoint':{'mode':'explicit'}}]},
                   {'role':'user','content':[{'type':'input_text','text':messages[1]['content']}]}],
          'reasoning':{'effort':self.reasoning},'max_output_tokens':self.max_tokens,
          'provider':{'only':['google-vertex/global'],'allow_fallbacks':False,'require_parameters':True,'data_collection':'deny'},
          'session_id':'nethack-item-id-v1'}

    def _decode(self,data):
        result=super()._decode(data)
        if result.model != self.model:raise DeepSeekError('model_mismatch')
        return result
