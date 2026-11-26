"""Budget regression checks: old runs and interrupted reservations remain charged."""
import json
from pathlib import Path
import tempfile
import unittest
from api_budget import total_spend,account_lock


class BudgetTests(unittest.TestCase):
    def test_all_experiments_and_orphans_are_charged_once(self):
        with tempfile.TemporaryDirectory(prefix='dm-budget-') as tmp:
            root=Path(tmp)
            old=root/'deepseek_flash'
            new=root/'deepseek_retrieved4'
            old.mkdir();new.mkdir()
            (old/'responses.jsonl').write_text(json.dumps({'attempt_id':'old','conservative_cost_usd':.43})+'\n')
            (old/'attempts.jsonl').write_text(json.dumps({'attempt_id':'old','reserved_cost_usd':.9})+'\n')
            (new/'responses.jsonl').write_text(json.dumps({'attempt_id':'reuse','conservative_cost_usd':0.})+'\n')
            (new/'attempts.jsonl').write_text(json.dumps({'attempt_id':'unfinished','reserved_cost_usd':.02})+'\n')
            self.assertAlmostEqual(total_spend(root),.45)
            (new/'responses.jsonl').write_text(json.dumps({'attempt_id':'unfinished','conservative_cost_usd':.01})+'\n')
            self.assertAlmostEqual(total_spend(root),.44)

    def test_parallel_account_lock_is_rejected_and_releases(self):
        with tempfile.TemporaryDirectory(prefix='dm-lock-') as tmp:
            with account_lock(tmp):
                with self.assertRaises(RuntimeError):
                    with account_lock(tmp):
                        pass
            with account_lock(tmp):
                pass


if __name__=='__main__':
    unittest.main()
