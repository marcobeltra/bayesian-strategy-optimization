"""Reproduce or validate the frozen research in a new, disposable directory.

Usage: python reproduce.py --out ../bo-replay --mode full
       python reproduce.py --out ../bo-validation --mode validate
The input repository is read-only to this command. No network or data downloads.
"""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDIES = ('B02', 'B03R', 'B03S')
VALIDATORS = ('validate_benchmark.py', 'financial_analysis.py', 'robust_analysis.py')
RUNNERS = ('benchmark.py', 'financial.py', 'robust_financial.py')
FIGURES = ('benchmark_figures.py', 'financial_figures.py', 'robust_figures.py')
COMPARE = {
    'B02': ('evaluations.csv', 'summary.csv', 'paired.csv'),
    'B03R': ('evaluations.csv', 'metrics.csv', 'daily.csv.gz', 'summary.csv', 'paired.csv', 'generalization.csv', 'cost_summary.csv', 'cost_sensitivity.csv'),
    'B03S': ('evaluations.csv', 'metrics.csv', 'daily.csv.gz', 'summary.csv', 'group_metrics.csv', 'paired.csv', 'paired_summary.csv'),
}
# Runtimes vary by machine, BLAS and concurrent load; don't compare them numerically.
TIMING_COLUMNS = {'seconds', 'median_wall_s', 'median_objective_s', 'median_model_s', 'median_acquisition_s'}


def run(script: Path, cwd: Path, env: dict[str, str], *args: str) -> None:
    print(f'\n>>> {script.name}', flush=True)
    subprocess.run([sys.executable, str(script), *args], cwd=cwd, env=env, check=True)


def compare_table(original: Path, replayed: Path) -> tuple[int, str]:
    """Compare one table; never abort, so every table is reported (AUDIT PATCH)."""
    try:
        a, b = pd.read_csv(original), pd.read_csv(replayed)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return 0, f"ERROR: {type(exc).__name__}: {exc}"
    if list(a.columns) != list(b.columns):
        return len(a), 'DIFFERS: columns'
    columns = [c for c in a.columns if c not in TIMING_COLUMNS]
    try:
        pd.testing.assert_frame_equal(a[columns], b[columns], check_exact=False, atol=1e-10, rtol=0)
        return len(a), 'MATCH'
    except AssertionError as exc:
        return len(a), 'DIFFERS: ' + ' '.join(str(exc).split())[:160]


def reconcile(out: Path) -> int:
    """Reconcile all tables and write reconciliation.csv; return the number of differing tables (AUDIT PATCH)."""
    checks = []
    for study, names in COMPARE.items():
        for name in names:
            rel = Path('research/evidence')/study/name
            checks.append((rel.as_posix(), *compare_table(ROOT/rel, out/rel)))
    for name in ('path_metrics.csv', 'group_metrics.csv', 'summary.csv', 'paired_summary.csv', 'passive_50_daily.csv.gz'):
        rel = Path('diagnostics')/name
        checks.append((rel.as_posix(), *compare_table(ROOT/rel, out/rel)))
    table = pd.DataFrame(checks, columns=['file', 'rows', 'status'])
    table.to_csv(out/'reconciliation.csv', index=False)
    print(table.to_string(index=False))
    bad = int((table.status != 'MATCH').sum())
    if bad:
        print(f'DIFFERENCES: {bad} of {len(table)} tables differ at 1e-10 (timing excluded). B02 Bayesian runs use continuous '
              'L-BFGS-B refinement and can diverge across platforms; inspect qualitative B02 outcomes before concluding.')
    else:
        print(f'PASS: {len(table)} numerical tables reconciled at absolute tolerance 1e-10; timing excluded.')
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New directory outside the repository')
    parser.add_argument('--mode', choices=('full', 'validate'), default='full')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or out == ROOT or ROOT in out.parents:
        parser.error('Output must be a new directory outside the input repository.')
    if args.workers < 1:
        parser.error('workers must be positive')
    out.mkdir(parents=True)
    research = out/'research'
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '*.egg-info', '.pytest_cache', 'build')
    for name in ('src', 'tests', 'scripts', 'protocols'):
        shutil.copytree(ROOT/'research'/name, research/name, ignore=ignore)
    shutil.copy2(ROOT/'research/pyproject.toml', research/'pyproject.toml')
    if args.mode == 'validate':
        shutil.copytree(ROOT/'research/evidence', research/'evidence', ignore=ignore)
    else:
        for study in STUDIES:
            (research/'evidence'/study).mkdir(parents=True)
            if study != 'B02':
                f = ROOT/'research/evidence'/study/'protocol_frozen.sha256'
                h = hashlib.sha256((research/'protocols'/f'{study}_predeclared.json').read_bytes()).hexdigest()
                assert f.read_text().split()[0] == h, study
                shutil.copy2(f, research/'evidence'/study/f.name)
    (out/'diagnostics').mkdir(); (out/'final_evidence').mkdir()
    shutil.copy2(ROOT/'diagnostics/exposure_diagnostics.py', out/'diagnostics/exposure_diagnostics.py')
    shutil.copy2(ROOT/'final_evidence/build_final_evidence.py', out/'final_evidence/build_final_evidence.py')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(research/'src')  # AUDIT PATCH: replay the copied source, not whatever is installed
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               B03_WORKERS=str(args.workers), B03S_WORKERS=str(args.workers), MPLBACKEND='Agg', PYTHONNOUSERSITE='1')
    subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=research, env=env, check=True)
    for runner, validator, figure in zip(RUNNERS, VALIDATORS, FIGURES):
        if args.mode == 'full':
            run(research/'scripts'/runner, research, env)
        run(research/'scripts'/validator, research, env)
        run(research/'scripts'/figure, research, env)
    run(out/'diagnostics/exposure_diagnostics.py', out, env, '--root', str(research), '--out', str(out/'diagnostics'))
    run(out/'final_evidence/build_final_evidence.py', out, env)
    bad = reconcile(out)
    print('The original evidence remains unchanged. New results and figures are in the output directory.')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
