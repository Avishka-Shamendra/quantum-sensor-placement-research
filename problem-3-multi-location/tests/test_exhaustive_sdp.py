"""Numerical and experiment coverage checks."""
import json
from math import comb
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sdp import sector_eigenvalues, solve_allocation, recover_povm
from src.search import allocations, exhaustive_search
from src.dataset import budgets
from src.analysis import experiment_plan, run_analysis


class SDPTests(unittest.TestCase):
    def test_sector_phases_match_tensor_encoding(self):
        fields = np.array([[.2, -.5], [.8, 1.3]])
        w, lam = sector_eigenvalues(fields, (2, 1), c=.7)
        for k, field in enumerate(fields):
            local = [np.diag(np.exp(-.35j * value * np.array([1, -1])))
                     for value in (field[0], field[0], field[1])]
            full = np.kron(np.kron(local[0], local[1]), local[2])
            for sector, value in zip(w, lam[k]):
                bits = [0] * (2 - sector[0]) + [1] * sector[0] + [sector[1]]
                index = int(''.join(map(str, bits)), 2)
                self.assertAlmostEqual(abs(full[index, index] - value), 0)

    def test_binary_analytic_error_and_measurement(self):
        angle = .8
        fields = np.array([[0.], [angle]])
        result = solve_allocation(fields, (1,))
        self.assertAlmostEqual(result['minimum_error'], (1 - np.sin(angle / 2)) / 2, places=6)
        np.testing.assert_allclose(sum(result['povm']), np.eye(2), atol=1e-8)
        self.assertLess(result['optimality_gap'], 1e-5)

    def test_identical_orthogonal_and_vacuum(self):
        for fields, n, error in [(np.zeros((3, 2)), (1, 1), 2 / 3),
                                  (np.array([[0.], [np.pi]]), (1,), 0.),
                                  (np.array([[0., .4], [.7, 1.2]]), (0, 0), .5)]:
            self.assertAlmostEqual(solve_allocation(fields, n)['minimum_error'], error, places=6)

    def test_gauge_invariance(self):
        fields = np.array([[0., 0.], [.4, 1.2], [.9, -.5]])
        a = solve_allocation(fields, (1, 1))
        b = solve_allocation(fields + np.array([.7, -.2]), (1, 1))
        self.assertAlmostEqual(a['minimum_error'], b['minimum_error'], places=5)

    def test_exhaustive_and_no_zero_error_shortcut(self):
        fields = np.array([[0., 0., 0.], [np.pi, np.pi, np.pi]])
        result = exhaustive_search(fields, 1)
        self.assertLess(result['minimum_error'], 1e-6)
        self.assertEqual(result['sdp_evaluations'], 3)
        self.assertLess(result['optimality_gap'], 1e-5)
        result = exhaustive_search(np.array([[0., 0.], [.2, .8]]), 1)
        self.assertEqual(result['allocation'], [0, 1])

    def test_allocation_coverage(self):
        for n, m in ((0, 3), (3, 1), (4, 3), (10, 5)):
            rows = list(allocations(n, m))
            self.assertEqual(len(rows), comb(n + m - 1, m - 1))
            self.assertEqual(len(rows), len(set(rows)))
            self.assertTrue(all(len(row) == m and sum(row) == n and min(row) >= 0 for row in rows))

    def test_failed_solve_cannot_be_optimal(self):
        with patch('src.search.solve_allocation', side_effect=RuntimeError('failed')):
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                exhaustive_search(np.zeros((3, 2)), 1)

    def test_retry_keeps_validation_and_counts_solves(self):
        calls = 0

        def recover_after_retry(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('numerical validation failure')
            return recover_povm(*args)

        fields = np.array([[0.], [.8]])
        with patch('src.sdp.recover_povm', side_effect=recover_after_retry):
            with self.assertWarnsRegex(RuntimeWarning, 'retrying at eps=1e-08'):
                result = exhaustive_search(fields, 1)
        self.assertEqual(result['allocation_count'], 1)
        self.assertEqual(result['sdp_evaluations'], 2)
        self.assertEqual(result['solver_retries'], 1)
        self.assertLessEqual(result['optimality_gap'], 1e-5)

    def test_retry_exhaustion_still_fails(self):
        with patch('src.sdp.recover_povm', side_effect=RuntimeError('invalid measurement')) as recover:
            with self.assertWarns(RuntimeWarning):
                with self.assertRaisesRegex(RuntimeError, 'after 3 attempts'):
                    solve_allocation(np.array([[0.], [.8]]), (1,))
        self.assertEqual(recover.call_count, 3)

    def test_budget_schedule(self):
        self.assertEqual([b['N'] for b in budgets(20)[1]], [2, 4, 6, 7])
        self.assertEqual([b['N'] for b in budgets(5)[1]], [2, 3, 4, 5])
        self.assertEqual(budgets(1)[1][0]['target_fractions'], [.25, .5, .75, 1.])

    def test_dataset_coverage(self):
        full, test = experiment_plan('full'), experiment_plan('test')
        self.assertEqual(len(full), 1080)
        self.assertEqual(len(test), 54)
        self.assertEqual({r['K'] for r in full}, {2, 3, 4})
        self.assertEqual({r['M'] for r in full}, {2, 3, 4})
        root = Path(__file__).resolve().parents[1] / 'inputs/compact'
        for dim in (1, 2):
            manifest = json.loads((root / f'{dim}d/manifest.json').read_text())
            self.assertEqual(sum(r['dimension'] == dim for r in full), sum(c['K'] in (2, 3, 4) for c in manifest['cases']))
        key = lambda row: (row['dimension'], row['field_model'], row['K'], row['M'])
        self.assertEqual(set(map(key, full)), set(map(key, test)))
        self.assertTrue(all(max(r['sensor_budgets']) <= 7 for r in full))

    def test_resume_and_signature(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dim in (1, 2):
                directory = root / 'compact' / f'{dim}d'
                directory.mkdir(parents=True)
                (directory / 'case.csv').write_text('i,j,m,r_ijm\n0,1,0,-0.8\n')
                case = dict(file='case.csv', field_model='sinusoidal', K=2, M=1,
                            replicate=1, phase_scale_c=1., N_LB_joint=1)
                (directory / 'manifest.json').write_text(json.dumps(dict(design={'study': 'compact'}, cases=[case])))
            args = dict(dataset_root=root / 'compact', output=root / 'output')
            first, output = run_analysis(**args)
            with patch('src.compact_analysis.exhaustive_search', side_effect=AssertionError('must resume')):
                second, _ = run_analysis(**args)
            self.assertEqual(first, second)
            self.assertEqual(len(list((output / 'solutions').glob('*.json'))), 2)
            self.assertFalse(list((output / 'checkpoints').glob('*.json')))
            self.assertEqual(output, root / 'output/test')
            with self.assertRaisesRegex(ValueError, 'configuration'):
                run_analysis(**args, eps=1e-8)
            with self.assertRaisesRegex(ValueError, 'compact'):
                experiment_plan(dataset_root=root / 'extended')


if __name__ == '__main__':
    unittest.main()
