"""GA/SA experiments using the existing extended manifests and schedules."""
import json
from pathlib import Path
from .analysis import ROOT
from .dataset import budgets, select_cases

METHODS = dict(ga_sdp='01_GA_SDP', sa_sdp='02_SA_SDP')


def experiment_cases(mode, dataset_root=None):
    root = ROOT / 'inputs/extended' if dataset_root is None else Path(dataset_root)
    selected = []
    for dimension in (1, 2):
        directory = root / f'{dimension}d'
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['design']['study'] != 'extended':
            raise ValueError('Expected extended datasets')
        for case in select_cases(manifest, 'extended', mode):
            schedule = case['budget_schedule']
            maximum, expected = budgets(case['N_LB_joint'], cap=50)
            if (schedule != expected or case['sensor_budgets'] != [b['N'] for b in schedule]
                    or case['N_max'] != maximum):
                raise ValueError(f'Invalid extended budget schedule: {case["file"]}')
            selected.append((dimension, directory, case, schedule))
    return selected


def experiment_plan(mode='test', dataset_root=None):
    return [dict(dimension=dimension, case=case['file'], field_model=case['field_model'],
                 K=case['K'], M=case['M'], N_LB_joint=case['N_LB_joint'],
                 sensor_budgets=[entry['N'] for entry in schedule],
                 max_sector_dimension=case['K'] * (case['K'] - 1) + 1)
            for dimension, _, case, schedule in experiment_cases(mode, dataset_root)]


def run_extended(method, mode='test', **settings):
    if method not in METHODS:
        raise ValueError('Extended experiments support GA-SDP and SA-SDP only')
    from .compact_analysis import run_compact
    return run_compact(method, mode, study='extended', **settings)
