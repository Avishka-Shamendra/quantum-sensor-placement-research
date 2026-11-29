"""Shared compact-study runner with one recoverable solution per instance/budget."""
import fcntl
import hashlib
import json
from pathlib import Path
import cvxpy as cp
import numpy as np
from .analysis import ROOT, experiment_cases, write_table
from .input_data import load_field_input
from .joint_search import atomic_json, genetic_search, validate_ga
from .sa_search import simulated_annealing, validate_sa
from .search import exhaustive_search

METHODS = dict(exhaustive_sdp='01_optimal_solution', ga_sdp='02_GA_SDP_meta', sa_sdp='03_SA_SDP_meta')


def source_modules(method):
    common = ('compact_analysis', 'analysis', 'joint_analysis', 'dataset', 'input_data', 'sdp', 'joint_search')
    return common + (('search',) if method == 'exhaustive_sdp' else ('sa_search',) if method == 'sa_sdp' else ())


def dataset_signature(selected):
    digest = hashlib.sha256()
    for dimension, directory, case, schedule in selected:
        digest.update(json.dumps([dimension, case, schedule], sort_keys=True).encode())
        digest.update((directory / case['file']).read_bytes())
    return digest.hexdigest()


def run_compact(method, mode='test', *, sdp, resume=True, run_name='default', seed=2026,
                ga=None, sa=None, max_sdp_evaluations=300, dataset_root=None, output=None, study='compact'):
    if method not in METHODS:
        raise ValueError('Invalid method')
    if method == 'ga_sdp':
        validate_ga(ga)
    if method == 'sa_sdp':
        validate_sa(sa)
    if study == 'compact':
        selected = experiment_cases(mode, dataset_root)
        folder = METHODS[method]
    elif study == 'extended':
        from .extended_analysis import experiment_cases as extended_cases, METHODS as extended_methods
        if method not in extended_methods:
            raise ValueError('Extended experiments support GA-SDP and SA-SDP only')
        selected = extended_cases(mode, dataset_root)
        folder = extended_methods[method]
    else:
        raise ValueError('Unknown study')
    settings = dict(method=method, mode=mode, sdp=sdp, seed=seed, ga=ga, sa=sa,
                    max_sdp_evaluations=max_sdp_evaluations if method != 'exhaustive_sdp' else None,
                    cvxpy_version=cp.__version__, numpy_version=np.__version__)
    if study != 'compact':
        settings['study'] = study
    signature = dataset_signature(selected)
    root = ROOT / 'results' / study / folder if output is None else Path(output)
    output = root / mode
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.run.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock.close()
        raise RuntimeError(f'Run is locked: {output}') from error
    try:
        info = output / 'run_info.json'
        if info.exists():
            if not resume:
                raise FileExistsError('Results exist; enable resume or choose a different output directory')
            previous = json.loads(info.read_text())
            if previous.get('dataset_signature') != signature:
                raise ValueError('Dataset differs from saved results; choose a different output directory')
            if previous['settings'] != settings:
                compatible = json.loads(json.dumps(previous['settings']))
                old_attempts = compatible['sdp'].get('attempts', 3)
                new_attempts = sdp.get('attempts', 3)
                if method == 'exhaustive_sdp' and new_attempts >= old_attempts:
                    compatible['sdp']['attempts'] = new_attempts
                if compatible != settings:
                    raise ValueError('Run configuration differs; use the saved settings or a different output directory')
                previous.setdefault('settings_history', []).append(previous['settings'])
                previous['settings'] = settings
                atomic_json(info, previous)
        else:
            atomic_json(info, dict(format='compact-v2', dataset_signature=signature, settings=settings,
                                  recovery='Ordered tensor-product Dicke basis: psi=sum sqrt(p[w]) D_w; '
                                           'POVM matrices use excitation_set order; extend by I/K on the orthogonal complement.'))
        records = []
        saved = sum((output / 'solutions' / f'{dimension}d_{Path(case["file"]).stem}_n{entry["N"]}.json').exists()
                    for dimension, _, case, schedule in selected for entry in schedule)
        if saved:
            print(f'Resuming {saved:,} saved instance/budget results; only unfinished work will be solved.', flush=True)
        for index, (dimension, directory, case, schedule) in enumerate(selected, 1):
            completed = [output / 'solutions' / f'{dimension}d_{Path(case["file"]).stem}_n{entry["N"]}.json'
                         for entry in schedule]
            if all(path.exists() for path in completed):
                records.extend(json.loads(path.read_text()) for path in completed)
                continue
            print(f"{mode}: {index}/{len(selected)} | {dimension}D | {case['file']}", flush=True)
            fields = load_field_input(directory / case['file'], c=case['phase_scale_c'])
            if fields.shape != (case['K'], case['M']):
                raise ValueError('Manifest dimensions disagree with input')
            for entry in schedule:
                n = entry['N']
                key = f'{dimension}d_{Path(case["file"]).stem}_n{n}'
                solution = output / 'solutions' / f'{key}.json'
                checkpoint = output / 'checkpoints' / f'{key}.json'
                if solution.exists():
                    row = json.loads(solution.read_text())
                else:
                    if method == 'exhaustive_sdp':
                        result = exhaustive_search(fields, n, c=case['phase_scale_c'], checkpoint=checkpoint,
                                                   resume=resume, **sdp)
                    else:
                        identity = json.dumps([seed, dimension, case['file'], n]).encode()
                        pair_seed = int.from_bytes(hashlib.sha256(identity).digest()[:8], 'little')
                        search = genetic_search if method == 'ga_sdp' else simulated_annealing
                        parameters = dict(ga=ga) if method == 'ga_sdp' else dict(sa=sa)
                        result = search(fields, n, c=case['phase_scale_c'], seed=pair_seed, sdp=sdp,
                                        checkpoint=checkpoint, resume=resume,
                                        max_sdp_evaluations=max_sdp_evaluations, **parameters)
                        result['fixed_set_optimality_gap'] = result.pop('optimality_gap')
                        result['fixed_set_error_lower_bound'] = result.pop('error_lower_bound')
                    row = dict(dimension=dimension, case=case['file'], field_model=case['field_model'],
                               K=case['K'], M=case['M'], N=n, N_LB_joint=case['N_LB_joint'],
                               budget_ratio=entry['actual_ratio'], target_fractions=entry['target_fractions'],
                               phase_scale_c=case['phase_scale_c'], method=method, **result)
                    atomic_json(solution, row)
                checkpoint.unlink(missing_ok=True)
                records.append(row)
        rows = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in records]
        temporary = output / 'results.tmp'
        write_table(temporary, rows)
        temporary.replace(output / 'results.csv')
        return records, output
    finally:
        lock.close()
