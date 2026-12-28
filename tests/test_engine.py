"""Small synthetic regression fixtures, independent of training scores."""
import unittest
from unittest.mock import patch
import numpy as np

from core.tensor import Tensor
from core.autograd import no_grad
from nn.layers import Linear, ReLU, Sigmoid, Softmax, Sequential
from nn.losses import BCEWithLogits, CrossEntropy
from nn.init import initialize
from optim.sgd import SGD
from optim.adam import Adam
from gradient_check import Case, build_cases, check_case, relative_error


class TensorTests(unittest.TestCase):
    def test_duplicate_edges(self):
        x = Tensor(3., requires_grad=True)
        (x * x + x).backward()
        self.assertEqual(float(x.grad), 7.)

    def test_shared_node_leaf_accumulates_intermediate_resets(self):
        x = Tensor(3., requires_grad=True)
        u = x * x
        y = u + u
        y.backward()
        self.assertEqual(float(x.grad), 12.)
        self.assertEqual(float(u.grad), 2.)
        y.backward()
        self.assertEqual(float(x.grad), 24.)
        self.assertEqual(float(u.grad), 2.)
        x.zero_grad()
        y.backward()
        self.assertEqual(float(x.grad), 12.)

    def test_vector_external_gradient(self):
        x = Tensor([1., 2., 3.], requires_grad=True)
        (x * x).backward(np.array([.1, .3, -.5]))
        np.testing.assert_allclose(x.grad, [.2, 1.2, -3.])

    def test_vector_requires_seed(self):
        x = Tensor([1., 2.], requires_grad=True)
        with self.assertRaises(ValueError):
            (x * x).backward()

    def test_seed_shape_rejected(self):
        x = Tensor([1., 2.], requires_grad=True)
        with self.assertRaises(ValueError):
            (x * x).backward(np.ones((2, 1)))

    def test_bias_gradient_sum_and_mean(self):
        x = Tensor(np.arange(12).reshape(3, 4), requires_grad=True)
        b = Tensor(np.zeros(4), requires_grad=True)
        (x + b).sum().backward()
        np.testing.assert_array_equal(b.grad, np.full(4, 3.))
        b.zero_grad()
        (x + b).mean().backward()
        np.testing.assert_allclose(b.grad, np.full(4, .25))

    def test_isolated_missing_bias_sum_mutation_is_detected(self):
        """Deliberately wrong fixture, not an actual historical engine defect."""
        from core.autograd import unbroadcast
        def deliberately_wrong(gradient, shape):
            if gradient.shape == (3, 4) and shape == (4,):
                return gradient[0]  # The missing sum is isolated to this mock.
            return unbroadcast(gradient, shape)
        case = Case("isolated_missing_bias_sum", lambda a, b: a + b,
                    [np.ones((3, 4)), np.zeros(4)], ["X", "b"])
        with patch("core.tensor.unbroadcast", side_effect=deliberately_wrong):
            records = check_case(case)
        self.assertEqual(records[0]["status"], "PASS")
        self.assertEqual(records[1]["status"], "FAIL")
        self.assertEqual(len(records[1]["failure_coordinates"]), 4)
        self.assertTrue(all(r["status"] == "PASS" for r in check_case(case)))

    def test_no_grad_nested_and_exception_restores_mode(self):
        x = Tensor(2., requires_grad=True)
        with no_grad():
            a = x * x
            with no_grad():
                b = x + 1
            c = x / 2
        for result in (a, b, c):
            self.assertFalse(result.requires_grad)
            self.assertEqual(len(result._prev), 0)
        try:
            with no_grad():
                raise RuntimeError("fixture")
        except RuntimeError:
            pass
        self.assertTrue((x + 1).requires_grad)

    def test_constant_has_no_gradient(self):
        x, c = Tensor(2., requires_grad=True), Tensor(3.)
        (x * c).backward()
        self.assertEqual(float(x.grad), 3.)
        self.assertTrue(c.grad is None or np.all(c.grad == 0))


class LayerLossTests(unittest.TestCase):
    def test_relu_boundary(self):
        x = Tensor([-1., 0., 2.], requires_grad=True)
        ReLU()(x).sum().backward()
        np.testing.assert_array_equal(x.grad, [0., 0., 1.])

    def test_sigmoid_extreme_logits(self):
        x = Tensor([-1000., 0., 1000.], requires_grad=True)
        with np.errstate(over="raise", invalid="raise"):
            y = Sigmoid()(x)
            y.sum().backward()
        np.testing.assert_allclose(y.data, [0., .5, 1.])
        np.testing.assert_allclose(x.grad, [0., .25, 0.])

    def test_softmax_stable_shift_invariant_and_coupled(self):
        a = np.array([[1000., 1001., 999.], [-1000., -999., -1001.]])
        x = Tensor(a, requires_grad=True)
        p = Softmax()(x)
        np.testing.assert_allclose(p.data.sum(axis=-1), 1.)
        np.testing.assert_allclose(p.data, Softmax()(Tensor(a - 1000.)).data)
        seed = np.array([[1., -.3, .6], [-.4, .8, .2]])
        p.backward(seed)
        expected = p.data * (seed - (seed * p.data).sum(axis=-1, keepdims=True))
        np.testing.assert_allclose(x.grad, expected)
        self.assertGreater(np.linalg.norm(x.grad), .1)

    def test_softmax_sum_has_zero_gradient(self):
        x = Tensor([[.4, -.8, 1.2]], requires_grad=True)
        Softmax()(x).sum().backward()
        np.testing.assert_allclose(x.grad, 0., atol=1e-15)

    def test_bce_large_logits(self):
        x = Tensor([[-1000.], [1000.]], requires_grad=True)
        with np.errstate(over="raise", invalid="raise"):
            loss = BCEWithLogits()(x, np.array([[1.], [0.]]))
            loss.backward()
        self.assertEqual(float(loss.data), 1000.)
        np.testing.assert_allclose(x.grad, [[-.5], [.5]])

    def test_bce_mean(self):
        x = Tensor(np.zeros((4, 1)), requires_grad=True)
        loss = BCEWithLogits()(x, np.array([[0.], [1.], [1.], [0.]]))
        self.assertAlmostEqual(float(loss.data), np.log(2.))
        loss.backward()
        np.testing.assert_allclose(x.grad, [[.125], [-.125], [-.125], [.125]])

    def test_cross_entropy_large_logits(self):
        x = Tensor([[1000., -1000., 0.], [-1000., 1000., 0.]], requires_grad=True)
        with np.errstate(over="raise", invalid="raise"):
            loss = CrossEntropy()(x, np.array([1, 0]))
            loss.backward()
        self.assertEqual(float(loss.data), 2000.)
        np.testing.assert_allclose(x.grad, [[.5, -.5, 0.], [-.5, .5, 0.]])

    def test_ce_uniform_logits(self):
        x = Tensor(np.zeros((2, 3)), requires_grad=True)
        loss = CrossEntropy()(x, np.array([0, 2]))
        self.assertAlmostEqual(float(loss.data), np.log(3.))
        loss.backward()
        np.testing.assert_allclose(x.grad, [[-1/3, 1/6, 1/6], [1/6, 1/6, -1/3]])

    def test_ce_invalid_class(self):
        with self.assertRaises((ValueError, IndexError)):
            CrossEntropy()(Tensor(np.zeros((2, 3))), np.array([0, 3]))

    def test_invalid_loss_targets(self):
        for labels in (np.array([0., .5]), np.array([0., np.nan]), np.array([-1, 0]), np.zeros((2, 1))):
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    CrossEntropy()(Tensor(np.zeros((2, 3))), labels)
        for labels in (np.array([0., 2.]), np.array([0., np.nan]), np.ones((2, 1))):
            with self.subTest(binary=labels):
                with self.assertRaises(ValueError):
                    BCEWithLogits()(Tensor(np.zeros(2)), labels)

    def test_loss_targets_cannot_be_trainable(self):
        with self.assertRaises(ValueError):
            BCEWithLogits()(Tensor([0., 0.]), Tensor([0., 1.], requires_grad=True))

    def test_linear_formula_and_parameters(self):
        layer = Linear(2, 3)
        layer.W.data[:] = [[1., 2., 3.], [4., 5., 6.]]
        layer.b.data[:] = [.1, .2, .3]
        np.testing.assert_allclose(layer(Tensor([[.5, 2.]])).data, [[8.6, 11.2, 13.8]])
        self.assertEqual([p.shape for p in layer.parameters()], [(2, 3), (3,)])

    def test_sequential_parameters_deduplicate_shared_layer(self):
        layer = Linear(2, 2)
        model = Sequential(layer, ReLU(), layer)
        parameters = list(model.parameters())
        self.assertEqual(len(parameters), len({id(p) for p in parameters}))
        self.assertEqual(len(parameters), 2)


class OptimizerTests(unittest.TestCase):
    def test_sgd_known_update_without_graph(self):
        p = Tensor([1., -2.], requires_grad=True)
        p.grad = np.array([.5, -1.])
        opt = SGD([p], lr=.1)
        opt.step()
        np.testing.assert_allclose(p.data, [.95, -1.9])
        self.assertEqual(len(p._prev), 0)
        opt.zero_grad()
        self.assertTrue(p.grad is None or np.all(p.grad == 0))

    def test_adam_first_two_updates_independent_reference(self):
        p = Tensor([1., -2.], requires_grad=True)
        q = Tensor([.3], requires_grad=True)
        opt = Adam([p, q], lr=.03)
        expected = [p.data.copy(), q.data.copy()]
        means = [np.zeros_like(p.data), np.zeros_like(q.data)]
        variances = [np.zeros_like(p.data), np.zeros_like(q.data)]
        steps = [(np.array([.5, -.2]), np.array([.8])),
                 (np.array([-.1, .4]), np.array([-.3]))]
        for t, gradients in enumerate(steps, 1):
            for i, (parameter, grad) in enumerate(zip([p, q], gradients)):
                parameter.grad = grad.copy()
                means[i] = .9 * means[i] + .1 * grad
                variances[i] = .999 * variances[i] + .001 * grad * grad
                expected[i] -= .03 * (means[i] / (1-.9**t)) / (np.sqrt(variances[i] / (1-.999**t)) + 1e-8)
            opt.step()
            for parameter, wanted in zip([p, q], expected):
                np.testing.assert_allclose(parameter.data, wanted, rtol=1e-13, atol=1e-13)
                self.assertEqual(len(parameter._prev), 0)


class InitializationTests(unittest.TestCase):
    def test_all_scales_and_bias_are_correct(self):
        unit = initialize(8, 5, "random", np.random.default_rng(42))
        for method, scale in (("random", 1.), ("he", np.sqrt(2/8)), ("xavier", np.sqrt(2/13))):
            with self.subTest(initialization=method):
                weights = initialize(8, 5, method, np.random.default_rng(42))
                np.testing.assert_allclose(weights, unit * scale, rtol=1e-14)
                layer = Linear(8, 5, init=method, seed=42)
                np.testing.assert_array_equal(layer.b.data, np.zeros(5))
                np.testing.assert_array_equal(layer.W.data, weights)

    def test_zero_initializer_and_invalid_configuration(self):
        np.testing.assert_array_equal(initialize(2, 3, "zero"), np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            initialize(2, 3, "unrecognized")
        with self.assertRaises(ValueError):
            initialize(0, 3, "he")


class GradientChecks(unittest.TestCase):
    def test_all_operations_layers_losses_and_mlp(self):
        for case in build_cases():
            with self.subTest(case=case.name):
                records = check_case(case)
                for record in records:
                    self.assertEqual(record["status"], "PASS", record)

    def test_both_zero_error(self):
        self.assertEqual(relative_error(np.zeros(3), np.zeros(3)), 0.)


if __name__ == "__main__":
    unittest.main()
