"""SA feasibility, detailed balance of proposals, and resumable experiments."""
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.joint_search import random_set, set_key, validate_set, solve_excitation_set
from src.sa_search import neighbor, metropolis_accept, simulated_annealing, validate_sa
from src.sa_analysis import run_sa_analysis, load_ga_results
from src.sa_figures import match_methods, comparison_rows, convergence_rows
from src.joint_analysis import run_joint_analysis

SA = dict(initial_temperature=.1, cooling_rate=.5, minimum_temperature=.001,
          iterations_per_temperature=12, max_temperature_levels=3, max_iterations=100,
          patience_levels=0, improvement_tolerance=1e-7, target_error=None,
          neighborhood_weights=[.5, .3, .2], max_step=1)
SDP = dict(solver='SCS', eps=1e-7, tolerance=1e-5, max_iters=100_000,
           attempts=3, retry_eps_factor=10., retry_iters_factor=2.,
           support_cutoff_factor=.01, verbose=False, warm_start=True)


class SATests(unittest.TestCase):
    def test_neighbors_preserve_constraints(self):
        rng = np.random.default_rng(5)
        for N in (0, 1, 4, 8):
            for M in (1, 2, 4):
                for K in (1, 2, 5):
                    w = random_set(N, M, K * (K - 1) + 1, rng)
                    for _ in range(100):
                        w = neighbor(w, N, K, rng, dict(SA, max_step=3))
                        validate_set(w, N, K, M)
                        self.assertEqual(w, np.unique(w, axis=0).tolist())

    def test_proposal_kernel_is_symmetric(self):
        states = [[[0]], [[0], [1]], [[0], [2]], [[0], [1], [2]]]
        lookup = {set_key(w): i for i, w in enumerate(states)}
        kernel = np.zeros((4, 4))

        class Draws:
            def __init__(self, action, slot=0, sign=1, vector=0):
                self.action, self.sign, self.vector = action, sign, vector
                self.values = iter([slot, 0, 1])

            def choice(self, a, size=None, replace=True, p=None):
                if p is not None:
                    return self.action
                if size is not None:
                    return np.array([self.vector])
                return self.sign

            def integers(self, *args):
                return next(self.values)

        for i, w in enumerate(states):
            def add(rng, probability):
                key = set_key(neighbor(w, 2, 2, rng, SA))
                kernel[i, lookup[key]] += probability
            for slot in range(3):
                for sign in (-1, 1):
                    add(Draws(0, slot, sign), .5 / 6)
            for vector in range(3):
                add(Draws(1, vector=vector), .3 / 3)
                for slot in range(3):
                    add(Draws(2, slot, vector=vector), .2 / 9)
        np.testing.assert_allclose(kernel.sum(axis=1), 1)
        np.testing.assert_allclose(kernel, kernel.T, atol=1e-14)

    def test_metropolis_rule(self):
        rng = np.random.default_rng(1)
        self.assertTrue(metropolis_accept(-.1, .01, rng))
        self.assertTrue(metropolis_accept(0., .01, rng))
        class Fixed:
            def __init__(self, value):
                self.value = value

            def random(self):
                return self.value

        self.assertTrue(metropolis_accept(.1, .1, Fixed(.3)))
        self.assertFalse(metropolis_accept(.1, .1, Fixed(.4)))
        self.assertFalse(metropolis_accept(1., .0001, Fixed(.1)))

    def test_cooling_cache_and_stopping(self):
        settings = dict(SA, initial_temperature=1., minimum_temperature=.25,
                        iterations_per_temperature=2, max_temperature_levels=10)
        result = simulated_annealing([[0.], [.8]], 0, c=1., seed=2, sa=settings, sdp=SDP)
        self.assertEqual(result['sdp_evaluations'], 1)
        self.assertEqual(result['cache_hits'], 6)
        self.assertEqual(result['iterations'], 6)
        self.assertEqual(result['stop_reason'], 'minimum_temperature')
        self.assertEqual([h['temperature'] for h in result['convergence_history'][1:]], [1., 1., .5, .5, .25, .25])
        for change, reason, steps in [({'max_iterations': 3}, 'max_iterations', 3),
                                      ({'patience_levels': 1}, 'patience_levels', 2),
                                      ({'target_error': .5}, 'target_error', 0),
                                      ({'max_temperature_levels': 1}, 'max_temperature_levels', 2)]:
            result = simulated_annealing([[0.], [.8]], 0, c=1., seed=2, sa=dict(settings, **change), sdp=SDP)
            self.assertEqual(result['stop_reason'], reason)
            self.assertEqual(result['iterations'], steps)

    def test_interrupted_resume(self):
        fields = np.array([[0., 0.], [.3, 1.1]])
        args = dict(c=1., seed=51, sa=SA, sdp=SDP)
        reference = simulated_annealing(fields, 2, **args)
        calls = 0

        def interrupt(*a, **kw):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt
            return solve_excitation_set(*a, **kw)

        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'state.json'
            with patch('src.sa_search.solve_excitation_set', side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    simulated_annealing(fields, 2, checkpoint=checkpoint, **args)
            state = json.loads(checkpoint.read_text())
            self.assertEqual(state['candidate_evaluations'], 2)
            self.assertIsNotNone(state['pending'])
            result = simulated_annealing(fields, 2, checkpoint=checkpoint, **args)
            for name in ('excitation_set', 'p', 'minimum_error', 'sdp_evaluations', 'cache_hits', 'accepted_uphill'):
                self.assertEqual(result[name], reference[name])
            strip = lambda h: [{k: v for k, v in row.items() if k != 'runtime_seconds'} for row in h]
            self.assertEqual(strip(result['convergence_history']), strip(reference['convergence_history']))
            with patch('src.sa_search.solve_excitation_set', side_effect=AssertionError('must resume')):
                self.assertEqual(simulated_annealing(fields, 2, checkpoint=checkpoint, **args), result)
            with self.assertRaises(FileExistsError):
                simulated_annealing(fields, 2, checkpoint=checkpoint, resume=False, **args)
            with self.assertRaisesRegex(ValueError, 'configuration'):
                simulated_annealing(fields, 3, checkpoint=checkpoint, **args)

    def test_interruption_after_cached_evaluation(self):
        args = dict(c=1., seed=5, sa=dict(SA, max_iterations=2), sdp=SDP)
        fields = [[0.], [.8]]
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'state.json'
            with patch('src.sa_search.metropolis_accept', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    simulated_annealing(fields, 1, checkpoint=checkpoint, **args)
            saved = json.loads(checkpoint.read_text())
            self.assertIn(saved['pending']['key'], saved['cache'])
            resumed = simulated_annealing(fields, 1, checkpoint=checkpoint, **args)
            reference = simulated_annealing(fields, 1, **args)
            self.assertEqual(resumed['sdp_evaluations'], reference['sdp_evaluations'])
            self.assertEqual(resumed['minimum_error'], reference['minimum_error'])

    def test_configuration_validation(self):
        for change in ({'cooling_rate': 1.}, {'initial_temperature': 0.}, {'max_step': 0},
                       {'neighborhood_weights': [0, 0, 0]}, {'max_iterations': 1.5},
                       {'improvement_tolerance': float('nan')}):
            with self.assertRaises(ValueError):
                validate_sa(dict(SA, **change))

    def test_runner_and_ga_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for dim in (1, 2):
                directory = root / 'compact' / f'{dim}d'
                directory.mkdir(parents=True)
                (directory / 'case.csv').write_text('i,j,m,r_ijm\n0,1,0,-0.8\n')
                case = dict(file='case.csv', field_model='sinusoidal', K=2, M=1,
                            replicate=1, phase_scale_c=1., N_LB_joint=1)
                (directory / 'manifest.json').write_text(json.dumps(dict(design={'study': 'compact'}, cases=[case])))
            args = dict(seed=5, sa=dict(SA, max_iterations=2), sdp=SDP, run_name='check',
                        dataset_root=root / 'compact', output=root / 'output')
            first, output = run_sa_analysis('test', resume=True, **args)
            with patch('src.sa_search.solve_excitation_set', side_effect=AssertionError('must resume')):
                second, _ = run_sa_analysis('test', resume=True, **args)
            self.assertEqual(first, second)
            with self.assertRaises(FileExistsError):
                run_sa_analysis('test', resume=False, **args)
            _, other = run_sa_analysis('full', resume=True, **args)
            self.assertNotEqual(output, other)
            self.assertEqual(output, root / 'output/test')
            with self.assertRaisesRegex(ValueError, 'configuration'):
                run_sa_analysis('test', resume=True, **dict(args, seed=6))
            with (output / '.run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, 'locked'):
                    run_sa_analysis('test', resume=True, **args)
            ga = dict(population_size=2, generations=1, elite_count=1, tournament_size=1,
                      crossover_rate=.8, mutation_rate=.5, immigrant_rate=.1,
                      patience=0, improvement_tolerance=1e-7)
            ga_args = {k: v for k, v in args.items() if k != 'sa'}
            ga_args['output'] = root / 'ga-output'
            ga_rows, ga_output = run_joint_analysis('test', resume=True, ga=ga, **ga_args)
            self.assertEqual(load_ga_results(root / 'ga-output', 'test', dataset_root=root / 'compact'), ga_rows)
            self.assertEqual(load_ga_results(root / 'output', 'test', run_directory=ga_output,
                                              dataset_root=root / 'compact'), ga_rows)
            with self.assertRaisesRegex(ValueError, 'mode'):
                load_ga_results(root / 'output', 'full', run_directory=ga_output, dataset_root=root / 'compact')

    def test_three_way_matching_and_convergence(self):
        base = dict(dimension=1, case='a.csv', N=1, K=2, M=1, N_LB_joint=2,
                    budget_ratio=.5, target_fractions=[.5], minimum_error=.2,
                    error_lower_bound=.19999, runtime_seconds=2., sdp_evaluations=4)
        ga = dict(base, minimum_error=.21, convergence_history=[dict(sdp_evaluations=2, minimum_error=.4),
                                                              dict(sdp_evaluations=4, minimum_error=.21)])
        sa = dict(base, minimum_error=.22, convergence_history=[dict(sdp_evaluations=1, minimum_error=.5),
                                                              dict(sdp_evaluations=3, minimum_error=.22)])
        matched = match_methods([base], [ga, dict(ga, N=2)], [sa, dict(sa, N=3)])
        self.assertEqual(len(matched), 1)
        row = comparison_rows(matched)[0]
        self.assertAlmostEqual(row['sa_error_gap'], .02)
        self.assertAlmostEqual(row['sa_global_gap_upper_bound'], .02001)
        history = convergence_rows(matched)
        self.assertEqual([r['sdp_evaluations'] for r in history], [2, 3, 4])
        self.assertEqual([r['sa'] for r in history], [.5, .22, .22])
        self.assertEqual([r['ga'] for r in history], [.4, .4, .21])
        with self.assertRaisesRegex(ValueError, 'Mismatched'):
            match_methods([base], [ga], [dict(sa, K=3)])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            match_methods([base, base], [ga], [sa])


if __name__ == '__main__':
    unittest.main()
