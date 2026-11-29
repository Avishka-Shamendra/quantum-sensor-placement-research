"""Sparse constraints, SDP equivalence and deterministic checkpoint recovery."""
import json
import fcntl
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sdp import solve_allocation, sector_eigenvalues
from src.joint_search import (canonical_set, repair, random_set, offspring, validate_set,
                              solve_excitation_set, genetic_search)
from src.joint_analysis import run_joint_analysis
from src.joint_figures import matched_results

GA = dict(population_size=8, generations=4, elite_count=1, tournament_size=2,
          crossover_rate=.8, mutation_rate=.8, immigrant_rate=.2,
          patience=0, improvement_tolerance=1e-7)
SDP = dict(solver='SCS', eps=1e-7, tolerance=1e-5, max_iters=100_000,
           attempts=3, retry_eps_factor=10., retry_iters_factor=2.,
           support_cutoff_factor=.01, verbose=False, warm_start=True)


class JointTests(unittest.TestCase):
    def test_variation_is_feasible(self):
        rng = np.random.default_rng(4)
        for N in (0, 1, 4, 8):
            for M in (1, 2, 4):
                for K in (1, 2, 5):
                    L = K * (K - 1) + 1
                    a = random_set(N, M, L, rng)
                    for _ in range(30):
                        b = repair(rng.integers(-5, 15, size=(2 * L, M)), N, L, rng)
                        a = offspring(a, b, N, L, rng, GA)
                        validate_set(a, N, K, M)

    def test_canonical_translation_and_duplicates(self):
        a = np.array([[2, 3], [4, 4], [2, 3]])
        np.testing.assert_array_equal(canonical_set(a), [[0, 0], [2, 1]])
        np.testing.assert_array_equal(canonical_set(a), canonical_set(a + [12, -8]))
        for bad in ([[1, 0]], [[0, 0], [0, 0]], [[0, 0], [2, 2]], [[0., 0.]]):
            with self.assertRaises(ValueError):
                validate_set(bad, 1, 2, 2)

    def test_sparse_and_full_sector_sdp_agree(self):
        fields = np.array([[0., .2], [.7, -.4], [.1, 1.1]])
        w, _ = sector_eigenvalues(fields, (1, 1))
        a = solve_allocation(fields, (1, 1), c=.8)
        b = solve_excitation_set(fields, w, 3, c=.8, **SDP)
        self.assertAlmostEqual(a['minimum_error'], b['minimum_error'], places=5)
        self.assertEqual(sum(b['allocation']), 3)
        self.assertEqual(b['minimum_allocation'], [1, 1])
        p = np.array(b['p'])
        povm = np.array(b['povm_real']) + 1j * np.array(b['povm_imag'])
        self.assertGreaterEqual(p.min(), 0)
        self.assertAlmostEqual(p.sum(), 1)
        np.testing.assert_allclose(povm.sum(axis=0), np.eye(len(w)), atol=1e-8)
        self.assertGreater(np.linalg.eigvalsh(povm).min(), -1e-8)
        _, phases = sector_eigenvalues(fields, tuple(b['allocation']), c=.8)
        physical = np.exp(-.4j * fields @ (np.array(b['allocation']) - 2 * w).T) * np.sqrt(p)
        error = 1 - np.mean([np.vdot(v, e @ v).real for v, e in zip(physical, povm)])
        self.assertAlmostEqual(error, b['minimum_error'], places=6)

    def test_binary_analytic_and_identical_fields(self):
        b = solve_excitation_set([[0.], [.8]], [[0], [1]], 1, **SDP)
        self.assertAlmostEqual(b['minimum_error'], (1 - np.sin(.4)) / 2, places=6)
        b = solve_excitation_set(np.zeros((3, 2)), [[0, 0]], 0, **SDP)
        self.assertAlmostEqual(b['minimum_error'], 2 / 3, places=6)

    def test_interrupted_resume_matches_uninterrupted(self):
        fields = np.array([[0., 0.], [.3, 1.1]])
        args = dict(c=1., seed=51, ga=GA, sdp=SDP)
        reference = genetic_search(fields, 2, **args)
        calls = 0

        def interrupt(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return solve_excitation_set(*a, **kw)

        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'state.json'
            with patch('src.joint_search.solve_excitation_set', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    genetic_search(fields, 2, checkpoint=checkpoint, **args)
            saved = json.loads(checkpoint.read_text())
            self.assertEqual(saved['candidate_evaluations'], 2)
            result = genetic_search(fields, 2, checkpoint=checkpoint, **args)
            for name in ('excitation_set', 'p', 'minimum_error', 'sdp_evaluations', 'candidate_evaluations'):
                self.assertEqual(result[name], reference[name])
            for a, b in zip(result['convergence_history'], reference['convergence_history']):
                self.assertEqual({k: v for k, v in a.items() if k != 'runtime_seconds'},
                                 {k: v for k, v in b.items() if k != 'runtime_seconds'})
            with patch('src.joint_search.solve_excitation_set', side_effect=AssertionError('must resume')):
                genetic_search(fields, 2, checkpoint=checkpoint, **args)
            with self.assertRaises(FileExistsError):
                genetic_search(fields, 2, checkpoint=checkpoint, resume=False, **args)
            with self.assertRaisesRegex(ValueError, 'configuration'):
                genetic_search(fields, 3, checkpoint=checkpoint, **args)

    def test_run_names_modes_and_configurations_do_not_collide(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dim in (1, 2):
                directory = root / 'compact' / f'{dim}d'
                directory.mkdir(parents=True)
                (directory / 'case.csv').write_text('i,j,m,r_ijm\n0,1,0,-0.8\n')
                case = dict(file='case.csv', field_model='sinusoidal', K=2, M=1,
                            replicate=1, phase_scale_c=1., N_LB_joint=1)
                (directory / 'manifest.json').write_text(json.dumps(dict(design={'study': 'compact'}, cases=[case])))
            args = dict(seed=5, ga=dict(GA, generations=1), sdp=SDP, run_name='check',
                        dataset_root=root / 'compact', output=root / 'output')
            first, output = run_joint_analysis('test', resume=True, **args)
            with patch('src.joint_search.solve_excitation_set', side_effect=AssertionError('must resume')):
                second, _ = run_joint_analysis('test', resume=True, **args)
            self.assertEqual(first, second)
            with self.assertRaises(FileExistsError):
                run_joint_analysis('test', resume=False, **args)
            _, other = run_joint_analysis('full', resume=True, **args)
            self.assertNotEqual(output, other)
            self.assertEqual(output, root / 'output/test')
            with self.assertRaisesRegex(ValueError, 'configuration'):
                run_joint_analysis('test', resume=True, **dict(args, seed=6))
            with (output / '.run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, 'locked'):
                    run_joint_analysis('test', resume=True, **args)

    def test_comparison_pairs_and_certificate(self):
        row = dict(dimension=1, case='a.csv', N=1, K=2, M=1, N_LB_joint=2,
                   budget_ratio=.5, target_fractions=[.25, .5], minimum_error=.2,
                   error_lower_bound=.199999, runtime_seconds=2., sdp_evaluations=3)
        joint = dict(row, minimum_error=.21, runtime_seconds=1.)
        pairs = matched_results([joint, dict(joint, N=2)], [row])
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0]['error_gap'], .01)
        self.assertAlmostEqual(pairs[0]['global_gap_upper_bound'], .010001)
        self.assertEqual(pairs[0]['runtime_speedup'], 2.)
        with self.assertRaisesRegex(ValueError, 'Mismatched'):
            matched_results([dict(joint, K=3)], [row])


if __name__ == '__main__':
    unittest.main()
