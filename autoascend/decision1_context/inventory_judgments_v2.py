"""Offline revision: recognize multi-step benefit separately from direct-step sufficiency."""
from .inventory_judgments_v1 import build_request as previous, inspect_response


def build_request(packet):
    body, mapping = previous(packet)
    body['questions']['planning_need'] = {
        'type': 'choice',
        'instructions': 'Is there a concrete supported worthwhile inventory benefit that requires more than one future action or a deferred prerequisite? Evaluate the whole bounded sequence using supplied mechanics, owned resources and public uncertainty. A useful direct first step does not eliminate the benefit of preserving the remaining objective. An initial resource cost can be justified by a supported later benefit. This asks whether a multi-step opportunity exists, not whether its steps are difficult or impossible without an expert. Do not invent resources, guaranteed future availability, hidden identity, charges or successful execution. A single remaining step or an already observed completed benefit is not a new multi-step opportunity.',
        'criteria': {
            'concrete_plan_needed': 'A specific supported valuable outcome extends beyond the next action; enough public prerequisites are established for an expert to preserve or plan the bounded remaining objective. The sequence can be simple. Immediate first-step sufficiency does not make the whole outcome complete.',
            'no_new_plan_needed': 'No specific supported valuable outcome requires multiple remaining actions or a concrete deferred prerequisite. A single-step improvement, completed objective or conservation suffices. Unidentified items or speculative future resources alone do not establish an opportunity.',
            'undetermined': 'Essential public mechanics or prerequisites are missing or contradictory, preventing a supported determination of a valuable multi-step opportunity.',
        },
    }
    return body, mapping
