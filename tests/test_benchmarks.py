"""Exercise the mission deadlines independently of the saved scores."""
import unittest

from train_mnist import first_epoch_goal
from train_xor import run_xor


class BenchmarkTests(unittest.TestCase):
    def test_xor_late_convergence_does_not_pass(self):
        _, result = run_xor("he", epochs=200, seed=42, lr=0.001)
        self.assertGreater(result["first_pass_epoch"], 100)
        self.assertFalse(result["passed"])

    def test_xor_standard_he_and_zero(self):
        _, result = run_xor("he")
        self.assertTrue(result["passed"])
        rows, result = run_xor("zero", epochs=50)
        self.assertFalse(result["passed"])
        self.assertLessEqual(abs(rows[0]["loss"] - rows[50]["loss"]), 1e-10)
        self.assertTrue(all(r["hidden_gradient_norm"] == 0 for r in rows))

    def test_mnist_uses_first_epoch_and_full_split(self):
        epochs = [{"test_accuracy": 0.79}, {"test_accuracy": 0.81}]
        self.assertFalse(first_epoch_goal(epochs, True))
        self.assertTrue(first_epoch_goal([{"test_accuracy": 0.8}], True))
        self.assertIsNone(first_epoch_goal(epochs, False))
