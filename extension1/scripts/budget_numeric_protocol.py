"""Complete coverage comparator under the remaining shared dollar budget.

Non-thinking is explicit: the thinking pilot exhausted 2048 tokens without any
answer. No official outcomes informed this format/cost decision.
"""
from pathlib import Path
from common import BASE,digest
from batched_numeric_protocol import NumericBuilder
from thinking_numeric_protocol import make_plan as thinking_plan,ThinkingNumericBuilder


def make_plan(model):
    plan=thinking_plan(model);plan.pop('plan_hash');plan.pop('implementation_hash')
    plan.pop('reasoning_effort',None)
    plan.update({'thinking':'disabled','temperature':0,'max_tokens':640,
        'budget_design':'25 calls,100 candidates per call,640 final-output tokens; shared cumulative cap USD1',
        'comparison_scope':'numeric-only non-thinking Pro and matched non-thinking Flash. This is not default/high-effort reasoning performance.',
        'pilot_separation':'batch20 non-thinking pilot and batch100 thinking-low truncated probe are incomplete; all costs retained. No official outcomes used for protocol choice.'})
    plan['implementation_hash']=digest({p.name:p.read_text(encoding='utf-8') for p in [Path(__file__),BASE/'scripts'/'batched_numeric_protocol.py',BASE/'scripts'/'thinking_numeric_protocol.py',BASE/'scripts'/'run_batched_numeric_api.py',BASE/'scripts'/'run_budget_numeric_api.py']})
    plan['plan_hash']=digest(plan)
    return plan


class BudgetNumericBuilder(ThinkingNumericBuilder):
    def build(self,task):return NumericBuilder.build(self,task)
