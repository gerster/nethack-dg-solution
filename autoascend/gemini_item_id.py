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
        from .item_id_contract import validate_messages
        validate_messages(messages, SYSTEM)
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
