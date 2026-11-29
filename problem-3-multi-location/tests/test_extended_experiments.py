"""Extended coverage, manifest schedules and isolated resumable outputs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import experiment_plan as compact_plan
from src.dataset import budgets
from src.extended_analysis import experiment_cases, experiment_plan, run_extended
from test_joint_optimization import GA, SDP
from test_simulated_annealing import SA

ROOT = Path(__file__).resolve().parents[1]


class ExtendedTests(unittest.TestCase):
    def test_coverage_and_manifest_schedules(self):
        full, test = experiment_plan('full'), experiment_plan('test')
        self.assertEqual(len(full), 4320)
        self.assertEqual(len(test), 432)
        self.assertEqual({r['K'] for r in full}, set(range(3, 11)))
        self.assertEqual({r['M'] for r in full}, set(range(2, 11)))
        for mode in ('test', 'full'):
            for _, _, case, schedule in experiment_cases(mode):
                self.assertEqual(schedule, case['budget_schedule'])
                self.assertLessEqual(max(b['N'] for b in schedule), 50)
        self.assertEqual(len(compact_plan('full')), 1080)
        self.assertTrue(all(max(r['sensor_budgets']) <= 7 for r in compact_plan('full')))

    def test_notebooks_are_disabled_and_consistent(self):
        settings = []
        for name in ('01_GA_SDP', '02_SA_SDP'):
            nb = nbformat.read(ROOT / 'extended-experiments' / f'{name}.ipynb', as_version=4)
            nbformat.validate(nb)
            scope = {}
            exec(nb.cells[1].source, scope)
            self.assertEqual(scope['MODE'], 'test')
            self.assertFalse(scope['RUN_EXPERIMENTS'])
            self.assertTrue(scope['RESUME'])
            self.assertEqual(scope['DATASET_DIRECTORY'], 'inputs/extended')
            self.assertEqual(scope['OUTPUT_DIRECTORY'], f'results/extended/{name}')
            for cell in nb.cells:
                if cell.cell_type == 'code':
                    compile(cell.source, name, 'exec')
                    self.assertFalse(cell.outputs)
            settings.append(scope)
        self.assertEqual(settings[0]['SDP'], settings[1]['SDP'])
        self.assertEqual(settings[0]['MAX_SDP_EVALUATIONS'], settings[1]['MAX_SDP_EVALUATIONS'])

    def test_resume_and_no_exhaustive(self):
        with self.assertRaisesRegex(ValueError, 'only'):
            run_extended('exhaustive_sdp', sdp=SDP)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for dimension in (1, 2):
                directory = root / 'extended' / f'{dimension}d'
                directory.mkdir(parents=True)
                (directory / 'case.csv').write_text('i,j,m,r_ijm\n0,1,0,-0.8\n')
                maximum, schedule = budgets(1, 50)
                case = dict(file='case.csv', field_model='sinusoidal', K=2, M=1, replicate=1,
                            phase_scale_c=1., N_LB_joint=1, N_max=maximum,
                            budget_schedule=schedule, sensor_budgets=[1])
                (directory / 'manifest.json').write_text(json.dumps(dict(design={'study': 'extended'}, cases=[case])))
            for method, parameters in (('ga_sdp', dict(ga=dict(GA, generations=1, population_size=2))),
                                       ('sa_sdp', dict(sa=dict(SA, max_iterations=1)))):
                kwargs = dict(sdp=SDP, dataset_root=root/'extended', output=root/method, **parameters)
                rows, output = run_extended(method, 'test', **kwargs)
                self.assertEqual(output, root/method/'test')
                self.assertEqual(len(rows), 2)
                info = json.loads((output/'run_info.json').read_text())
                self.assertEqual(info['settings']['study'], 'extended')
                with patch('src.compact_analysis.genetic_search', side_effect=AssertionError('must resume')), \
                     patch('src.compact_analysis.simulated_annealing', side_effect=AssertionError('must resume')):
                    resumed, same = run_extended(method, 'test', **kwargs)
                self.assertEqual(resumed, rows)
                self.assertEqual(same, output)
                _, full = run_extended(method, 'full', **kwargs)
                self.assertEqual(full, root/method/'full')
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    run_extended(method, 'test', **dict(kwargs, seed=7))


if __name__ == '__main__':
    unittest.main()
