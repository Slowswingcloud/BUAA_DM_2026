"""One account budget across all local DeepSeek experiments and interrupted calls."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from common import BASE


def total_spend(results_root=None):
    root=Path(results_root) if results_root else BASE/'results'
    cost=0.
    for folder in sorted(root.glob('deepseek_*')):
        if not folder.is_dir():
            continue
        output=folder/'responses.jsonl'
        rows=[json.loads(line) for line in output.read_text(encoding='utf-8').splitlines() if line] if output.exists() else []
        cost+=sum(float(row['conservative_cost_usd']) for row in rows)
        finished={row.get('attempt_id') for row in rows}
        journal=folder/'attempts.jsonl'
        if journal.exists():
            for line in journal.read_text(encoding='utf-8').splitlines():
                if not line:
                    continue
                attempt=json.loads(line)
                if attempt['attempt_id'] not in finished:
                    cost+=float(attempt['reserved_cost_usd'])
    return cost


@contextmanager
def account_lock(results_root=None):
    root=Path(results_root) if results_root else BASE/'results'
    root.mkdir(parents=True,exist_ok=True)
    path=root/'.api-budget.lock'
    with path.open('a+b') as handle:
        if path.stat().st_size==0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError('Another DeepSeek stage holds the shared budget lock; wait for that process.') from None
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
