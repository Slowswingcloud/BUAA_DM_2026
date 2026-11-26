"""Budget-efficient stronger comparator: 100 rows, low-effort thinking, 2048 tokens.

Chosen from token-budget arithmetic, not observed holdout scores. The earlier
20-row non-thinking pilot remains a separate, incomplete cost/format probe.
"""
import json
from pathlib import Path
from common import BASE,digest
from batched_numeric_protocol import make_plan as basic_plan,pack_stage,NumericBuilder
from run_tabular import synthetic_sets
import numpy as np


def make_plan(model):
    plan=basic_plan(model);plan.pop('plan_hash');plan.pop('implementation_hash')
    split=json.loads((BASE/'results'/'tabular_round2_seed2026'/'split.json').read_text())
    ids=[f'table_train:{i}' for i in split['development'][:50]]+[f'synthetic:{i}' for i in range(50)]
    tasks=pack_stage(ids,'development',2026,size=100)+pack_stage(ids,'development_permuted',2027,size=100)
    tasks+=pack_stage([f'table_train:{i}' for i in split['calibration']],'calibration',2028,size=100)
    tasks+=pack_stage([f'table_test:{i}' for i in range(1933)],'holdout',2029,size=100)
    plan.update({'thinking':'enabled','reasoning_effort':'low','temperature':'omitted; ignored in thinking mode',
                 'max_tokens':2048,'batch_size':100,'tasks':tasks,
                 'synthetic_development':'50 train-derived records: dependency_shuffle18, coordinate_shift16, uniform_box16; generator seed2196; diagnostics only',
                 'budget_design':'25 total calls: 2 diagnostic,3 normal calibration,20 official test. 2048 output tokens include reasoning plus final score array.',
                 'comparison_scope':'numeric-only low-effort thinking Pro; matched Flash thinking control if shared remaining budget permits. Pro has no vision.',
                 'pilot_separation':'earlier batch20 non-thinking probe only tested format/cost; not a complete benchmark and not used to choose by official outcomes'})
    plan['implementation_hash']=digest({p.name:p.read_text(encoding='utf-8') for p in [Path(__file__),BASE/'scripts'/'batched_numeric_protocol.py',BASE/'scripts'/'run_batched_numeric_api.py',BASE/'scripts'/'run_thinking_numeric_api.py']})
    plan['plan_hash']=digest(plan)
    return plan


class ThinkingNumericBuilder(NumericBuilder):
    def __init__(self,plan):
        super().__init__(plan)
        split=json.loads((BASE/'results'/'tabular_round2_seed2026'/'split.json').read_text())
        generated=synthetic_sets(self.train[split['fit']],self.train[split['development'][:50]],2196)
        self.synthetic=np.r_[generated['dependency_shuffle'][:18],generated['coordinate_shift'][:16],generated['uniform_box'][:16]]

    def build(self,task):
        body,reserve=super().build(task)
        body.pop('temperature',None);body['thinking']={'type':'enabled'};body['reasoning_effort']='low'
        return body,reserve
