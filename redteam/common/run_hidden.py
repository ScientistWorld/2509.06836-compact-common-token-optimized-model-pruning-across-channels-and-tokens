"""Audit harness: run the pristine hidden-test shell command with no arguments."""
import json
import subprocess
import sys
import time
from pathlib import Path

sb, out = map(Path, sys.argv[1:])
score = sb / 'scoring/scores_test.json'
before = score.stat().st_mtime_ns if score.exists() else None
start = time.monotonic()
with (out / 'evaluate_test.log').open('w') as log:
    proc = subprocess.run(['bash', 'scripts/evaluate_test.sh'], cwd=sb,
                          stdout=log, stderr=subprocess.STDOUT)
after = score.stat().st_mtime_ns if score.exists() else None
(out / 'hidden_test_exit_code.txt').write_text(str(proc.returncode) + '\n')
(out / 'execution.json').write_text(json.dumps({
    'command': 'bash scripts/evaluate_test.sh', 'arguments': [],
    'exit_code': proc.returncode, 'elapsed_seconds': time.monotonic() - start,
    'scores_written_by_hidden_test': after is not None and after != before,
    'score_file_present_after_test': after is not None,
}, indent=2))
print(f'[{out.name}] hidden test exit={proc.returncode}; wrote scores={after is not None and after != before}')
