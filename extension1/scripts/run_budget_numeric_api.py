"""Matched batch100 non-thinking models using the shared budget transport."""
from api_budget import account_lock
import run_batched_numeric_api as runner
from budget_numeric_protocol import make_plan,BudgetNumericBuilder

runner.EXPERIMENT_SUFFIX='batch100_nonthinking'
runner.make_plan=make_plan
runner.NumericBuilder=BudgetNumericBuilder

if __name__=='__main__':
    with account_lock():runner.main()
