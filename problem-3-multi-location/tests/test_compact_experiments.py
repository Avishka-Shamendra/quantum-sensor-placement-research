"""Shared configuration, reduced-state recovery and resource limits."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import nbformat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import experiment_plan
from src.joint_search import genetic_search, solve_excitation_set
from src.sa_search import simulated_annealing
from src.sdp import solve_allocation
from src.search import exhaustive_search
from src.compact_analysis import run_compact
from test_joint_optimization import GA, SDP
from test_simulated_annealing import SA

ROOT = Path(__file__).resolve().parents[1]


class CompactTests(unittest.TestCase):
    def test_notebook_configurations(self):
        configs = []
        for name in ('01_optimal_solution', '02_GA_SDP_meta', '03_SA_SDP_meta'):
            notebook = nbformat.read(ROOT / 'compact-experiments' / f'{name}.ipynb', as_version=4)
            nbformat.validate(notebook)
            scope = {}
            exec(notebook.cells[1].source, scope)
            self.assertIsInstance(scope['RUN_EXPERIMENTS'], bool)
            self.assertTrue(scope['RESUME'])
            self.assertFalse(any('plot_comparison' in c.source or 'plot_three_method' in c.source for c in notebook.cells))
            configs.append(scope)
        for config in configs:
            self.assertTrue(0 < config['SDP']['eps'] < config['SDP']['tolerance'] < 1)
            self.assertGreaterEqual(config['SDP']['attempts'], 1)
        self.assertEqual(configs[1]['MAX_SDP_EVALUATIONS'], configs[2]['MAX_SDP_EVALUATIONS'])
        self.assertEqual(configs[1]['GA']['population_size'], 16)
        self.assertEqual(configs[1]['GA']['generations'], 20)
        self.assertEqual(configs[2]['SA']['max_iterations'], 300)
        self.assertEqual(len(experiment_plan('full')), 1080)
        self.assertEqual(len(experiment_plan('test')), 54)
        for mode in ('test', 'full'):
            plan = experiment_plan(mode)
            self.assertTrue(all(max(r['sensor_budgets']) <= 7 for r in plan))
            self.assertEqual({r['K'] for r in plan}, {2, 3, 4})
            self.assertEqual({r['M'] for r in plan}, {2, 3, 4})

    def test_sparse_problem_matches_exact_small_problem(self):
        fields = np.array([[0., 0.], [.3, 1.1]])
        exact = exhaustive_search(fields, 1, **SDP)
        sparse = [solve_excitation_set(fields, w, 1, **SDP) for w in
                  ([[0, 0]], [[0, 0], [1, 0]], [[0, 0], [0, 1]])]
        self.assertAlmostEqual(exact['minimum_error'], min(r['minimum_error'] for r in sparse), places=6)

    def test_exhaustive_checkpoint_and_measurement_recovery(self):
        fields = np.array([[0., 0.], [.3, 1.1]])
        reference = exhaustive_search(fields, 2, **SDP)
        calls = 0

        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt
            return solve_allocation(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / 'checkpoint.json'
            with patch('src.search.solve_allocation', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    exhaustive_search(fields, 2, checkpoint=checkpoint, **SDP)
            self.assertEqual(json.loads(checkpoint.read_text())['evaluations'], 1)
            resumed = exhaustive_search(fields, 2, checkpoint=checkpoint, **dict(SDP, attempts=5))
            self.assertEqual(resumed['sdp_evaluations'], reference['sdp_evaluations'])
            self.assertEqual(resumed['minimum_error'], reference['minimum_error'])
            result = json.loads(json.dumps(resumed))
            p = np.array(result['p'])
            w = np.array(result['excitation_set'])
            n = np.array(result['allocation'])
            povm = np.array(result['povm_real']) + 1j * np.array(result['povm_imag'])
            states = np.exp(-.5j * fields @ (n - 2 * w).T) * np.sqrt(p)
            error = 1 - np.mean([np.vdot(v, e @ v).real for v, e in zip(states, povm)])
            self.assertAlmostEqual(error, result['minimum_error'], places=6)
            self.assertAlmostEqual(p.sum(), 1)
            np.testing.assert_allclose(povm.sum(axis=0), np.eye(len(w)), atol=1e-8)
            self.assertGreater(np.linalg.eigvalsh(povm).min(), -1e-8)
            self.assertEqual(n.sum(), 2)

    def test_common_budget_counts_retries_and_resumes(self):
        fields = np.array([[0., 0.], [.3, 1.1]])
        for search, parameters in ((genetic_search, dict(ga=GA)), (simulated_annealing, dict(sa=SA))):
            def retry_result(*args, **kwargs):
                result = solve_excitation_set(*args, **kwargs)
                return dict(result, solver_calls=3)
            module = 'src.joint_search' if search is genetic_search else 'src.sa_search'
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / 'checkpoint.json'
                args = dict(c=1., seed=51, sdp=SDP, max_sdp_evaluations=6, checkpoint=checkpoint, **parameters)
                with patch(module + '.solve_excitation_set', side_effect=retry_result):
                    result = search(fields, 2, **args)
                self.assertLessEqual(result['sdp_evaluations'], 6)
                self.assertEqual(result['sdp_evaluations'], 3 * result['candidate_evaluations'])
                self.assertEqual(result['stop_reason'], 'sdp_budget')
                self.assertTrue(all(a['minimum_error'] >= b['minimum_error'] for a,b in
                                    zip(result['convergence_history'], result['convergence_history'][1:])))
                with patch(module + '.solve_excitation_set', side_effect=AssertionError('must resume')):
                    self.assertEqual(search(fields, 2, **args), result)

    def test_compact_storage_has_one_complete_solution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dimension in (1, 2):
                data = root / 'compact' / f'{dimension}d'
                data.mkdir(parents=True)
                (data / 'case.csv').write_text('i,j,m,r_ijm\n0,1,0,-0.8\n')
                case = dict(file='case.csv', field_model='sinusoidal', K=2, M=1, replicate=1,
                            phase_scale_c=1., N_LB_joint=1)
                (data / 'manifest.json').write_text(json.dumps(dict(design={'study':'compact'}, cases=[case])))
            for method, parameters in (('exhaustive_sdp', {}), ('ga_sdp', dict(ga=dict(GA,generations=1))),
                                       ('sa_sdp', dict(sa=dict(SA,max_iterations=2)))):
                rows, output = run_compact(method, sdp=SDP, dataset_root=root/'compact',
                                           output=root/method, **parameters)
                self.assertEqual(len(list((output/'solutions').glob('*.json'))), 2)
                self.assertFalse(list((output/'checkpoints').glob('*.json')))
                self.assertFalse((output/'records.jsonl').exists())
                self.assertFalse((output/'convergence.csv').exists())
                for row in rows:
                    for key in ('case','N','allocation','excitation_set','p','povm_real','povm_imag','phase_scale_c'):
                        self.assertIn(key,row)
                    self.assertEqual(sum(row['allocation']),row['N'])
                    self.assertEqual(len(row['p']),len(row['excitation_set']))
                    if method != 'exhaustive_sdp':
                        self.assertIn('convergence_history',row)
                with patch('src.compact_analysis.exhaustive_search', side_effect=AssertionError('must resume')):
                    resumed,_ = run_compact(method,sdp=SDP,dataset_root=root/'compact',output=root/method,**parameters)
                self.assertEqual(rows,resumed)
                self.assertEqual(output, root / method / 'test')
                if method == 'exhaustive_sdp':
                    before = {p.name: p.read_bytes() for p in (output / 'solutions').glob('*.json')}
                    with patch('src.compact_analysis.exhaustive_search', side_effect=AssertionError('must reuse')):
                        recovered, same = run_compact(method, sdp=dict(SDP, attempts=5),
                                                      dataset_root=root/'compact', output=root/method)
                    self.assertEqual(output, same)
                    self.assertEqual(rows, recovered)
                    self.assertEqual(before, {p.name: p.read_bytes() for p in (output / 'solutions').glob('*.json')})


if __name__ == '__main__':
    unittest.main()
