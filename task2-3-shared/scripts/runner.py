"""Stream a subprocess to the notebook and a durable log file."""
import subprocess
from pathlib import Path


def run_logged(command, log_path, cwd=None):
    log_path = Path(log_path); log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(map(str, command)), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True); log.write(line); log.flush()
            code = process.wait()
    if code: raise subprocess.CalledProcessError(code, command)
    print("Log:", log_path, flush=True)
