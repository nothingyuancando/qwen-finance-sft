"""Run existing runtime integration tests against our own disposable Postgres, never the app DB."""
import argparse
import json
import os
import secrets
import subprocess
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quantpilot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    name = 'qp-posttraining-measure-' + secrets.token_hex(4)
    password = secrets.token_hex(24)
    env = {**os.environ, 'POSTGRES_PASSWORD': password}
    started = time.monotonic()
    try:
        subprocess.run(['docker', 'run', '--detach', '--rm', '--name', name,
                        '--label', 'quantpilot.scope=posttraining-disposable',
                        '-e', 'POSTGRES_PASSWORD', '-e', 'POSTGRES_USER=qp_test',
                        '-e', 'POSTGRES_DB=qp_test', '-p', '127.0.0.1::5432',
                        'postgres:16-alpine'], env=env, check=True, stdout=subprocess.DEVNULL)
        port = subprocess.check_output(['docker', 'port', name, '5432/tcp'], text=True).strip().rsplit(':', 1)[-1]
        deadline = time.monotonic() + 60
        while subprocess.run(['docker', 'exec', name, 'pg_isready', '-U', 'qp_test'],
                             check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            if time.monotonic() > deadline:
                raise TimeoutError('Disposable Postgres not ready')
            time.sleep(.5)
        url = f'postgresql://qp_test:{password}@127.0.0.1:{port}/qp_test?schema=public'
        env.update(DATABASE_URL=url, PI_AGENT_TEST_DATABASE_URL=url)
        qp = args.quantpilot.resolve()
        with (output / 'migrations.log').open('w') as log:
            subprocess.run(['node', 'node_modules/prisma/build/index.js', 'migrate', 'deploy'],
                           cwd=qp, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        files = ['src/lib/agent/runtime/prisma-repository.integration.test.ts',
                 'src/lib/services/pi-agent-tool-approval-store.integration.test.ts',
                 'src/lib/ops/product-health.integration.test.ts',
                 'src/lib/quant/market-freshness.integration.test.ts',
                 'src/lib/eval/queue-store.integration.test.ts']
        with (output / 'tests.log').open('w') as log:
            result = subprocess.run(['node', 'node_modules/vitest/vitest.mjs', 'run', *files,
                                     '--reporter=json', f'--outputFile={output / "vitest.json"}'],
                                    check=False, cwd=qp, env=env, stdout=log, stderr=subprocess.STDOUT)
        report = json.loads((output / 'vitest.json').read_text())
        tests = [t for suite in report['testResults'] for t in suite['assertionResults']]
        summary = {'success': report['success'], 'passed': report['numPassedTests'],
                   'failed': report['numFailedTests'], 'pending': report['numPendingTests'],
                   'wall_seconds_including_db_setup': time.monotonic() - started,
                   'tests': [{'title': t['fullName'], 'status': t['status'], 'duration_ms': t.get('duration')} for t in tests],
                   'scope': 'Existing PostgreSQL integration cases on isolated disposable database, not production task counts or human review time.',
                   'quantpilot_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=qp, text=True).strip(),
                   'quantpilot_worktree_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=qp, text=True).strip())}
        (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        if result.returncode:
            raise RuntimeError('Integration tests failed; see retained local logs')
        print(json.dumps({k: v for k, v in summary.items() if k != 'tests'}), flush=True)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
