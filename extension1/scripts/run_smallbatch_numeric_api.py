"""Use the original 20-row protocol after 100-row output-length probe failures.

The larger probes never received official test queries. Their receipts remain
in the global budget. This runner does not change the original fixed prompts.
"""
from api_budget import account_lock
import run_batched_numeric_api as runner

runner.EXPERIMENT_SUFFIX='batch20_complete'

if __name__=='__main__':
    with account_lock():runner.main()
