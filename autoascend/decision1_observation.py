"""Bounded model-distribution telemetry only; never a routing threshold.

Missing/malformed distributions stay explicitly unavailable for calibration.
A valid offered choice remains governed by the caller's existing protocol.
"""
import math


def choice_observation(answer, mapping):
    result={'schema':'decision1_choice_observation_v1',
            'selected_wire_choice':answer.get('choice'),
            'wire_to_legal_choice':dict(mapping),
            'distribution_status':'missing',
            'calibrated':False}
    confidence=answer.get('confidence')
    if type(confidence) in (int,float) and math.isfinite(confidence) and 0<=confidence<=1:
        result['provider_confidence']=confidence
    if 'probabilities' not in answer:return result
    dist=answer['probabilities']
    if (not isinstance(dist,dict) or set(dist)!=set(mapping)
            or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1
                   for v in dist.values())
            or not math.isclose(sum(dist.values()),1.,abs_tol=1e-4)):
        result['distribution_status']='invalid'
        return result
    result.update(distribution_status='valid',probabilities=dict(dist),
                  selected_probability=dist.get(answer.get('choice')))
    return result
