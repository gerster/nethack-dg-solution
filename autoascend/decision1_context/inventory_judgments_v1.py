"""Offline three-question inventory contract; shadow recommendations never execute.

Questions are independent. They cannot refer to another question's answer.
Existing persistent objectives remain expert-owned. Probabilities are telemetry,
not calibrated NetHack outcome estimates or execution authorization.
"""
import math
from .focused_state_v1 import build_request as action_request

ADEQUACY = {
    'direct_sufficient': 'The supplied public facts support a sufficient current offered inventory decision, including continue when conservation is appropriate. A direct decision need not solve every future problem.',
    'expert_review_needed': 'A consequential current inventory tradeoff or concrete valuable deferred objective exceeds the supplied facts or bounded direct decision and warrants stronger inventory review.',
    'insufficient_evidence': 'Essential public evidence is missing or contradictory enough that the sufficiency of a direct inventory decision cannot be established. Do not invent the missing facts.',
}
PLANNING = {
    'concrete_plan_needed': 'A specific worthwhile inventory objective needs multiple or deferred steps and benefits from a new expert-authored plan. State must support that objective; unfamiliar items alone are insufficient.',
    'no_new_plan_needed': 'A supported single-step action or conservation suffices now; no concrete valuable new multistep inventory objective is established. Unknown future resources alone do not require a plan.',
    'undetermined': 'The supplied evidence cannot establish whether a concrete valuable new inventory plan is needed.',
}


def build_request(packet):
    body, mapping = action_request(packet)
    body['questions']['direct_adequacy'] = {
        'type': 'choice',
        'instructions': 'Does the supplied public inventory state support a sufficient direct offered decision, or is stronger review or essential missing evidence involved? Judge independently from the full public state and offered menu. Continue can be sufficient. A legal action is not automatically useful. Do not assume any action succeeded.',
        'criteria': dict(ADEQUACY),
    }
    body['questions']['planning_need'] = {
        'type': 'choice',
        'instructions': 'Does this public state establish a concrete worthwhile new multistep or deferred inventory objective requiring expert planning? Judge independently from the supplied facts, current actions, prerequisites and history. Missing future availability and unidentified possessions alone do not establish such an objective.',
        'criteria': dict(PLANNING),
    }
    return body, mapping


def inspect_response(response, body, mapping):
    """Validate all typed answers and retain distributions, with no side effects."""
    questions = body['questions']
    answers = response.get('answers')
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise ValueError('Unexpected multi-question answer envelope')
    selections, distributions = {}, {}
    for key, question in questions.items():
        answer = answers[key]
        if not isinstance(answer, dict) or answer.get('type', 'choice') != 'choice':
            raise ValueError('Invalid choice answer')
        selected = answer.get('choice')
        options = question['criteria']
        probabilities = answer.get('probabilities')
        if selected not in options or not isinstance(probabilities, dict) or set(probabilities) != set(options):
            raise ValueError('Unoffered choice or incomplete probabilities')
        if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()):
            raise ValueError('Invalid probability')
        if not math.isclose(sum(probabilities.values()), 1., abs_tol=1e-4):
            raise ValueError('Probabilities do not sum to one')
        selections[key] = selected
        distributions[key] = dict(probabilities)
    action = mapping[selections['action']]
    action_refers = action is None
    checks_refer = (selections['direct_adequacy'] != 'direct_sufficient'
                    or selections['planning_need'] != 'no_new_plan_needed')
    return {
        'selected_action': action,
        'selections': selections,
        'probabilities': distributions,
        'selected_probabilities': {k: distributions[k][v] for k, v in selections.items()},
        'action_checks_disagree': action_refers != checks_refer,
        'shadow_recommendation': 'expert_review' if action_refers or checks_refer else 'direct',
        'execution_authorized': False,
        'limits': 'Offline shadow only. Correlated questions are not independent evidence. Probabilities are not calibrated survival/prize estimates. Expert review cannot manufacture missing public facts.',
    }
