"""Use the shared journal/budget transport with the frozen stronger protocol."""
from api_budget import account_lock
import run_batched_numeric_api as runner
from thinking_numeric_protocol import make_plan,ThinkingNumericBuilder

runner.EXPERIMENT_SUFFIX='batch100_thinking_low'
runner.make_plan=make_plan
runner.NumericBuilder=ThinkingNumericBuilder

if __name__=='__main__':
    with account_lock():runner.main()
