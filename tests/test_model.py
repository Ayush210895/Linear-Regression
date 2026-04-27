import unittest

from linear_regression_from_scratch import (
    LinearRegressionGD,
    LinearRegressionNormalEquation,
    LinearRegressionSGD,
    rmse,
)


class LinearRegressionTests(unittest.TestCase):
    def test_normal_equation_fits_simple_line(self):
        X = [[0], [1], [2], [3]]
        y = [1, 3, 5, 7]
        model = LinearRegressionNormalEquation().fit(X, y)

        self.assertAlmostEqual(model.weights_[0], 1.0)
        self.assertAlmostEqual(model.weights_[1], 2.0)
        self.assertLess(rmse(y, model.predict(X)), 1e-8)

    def test_gradient_descent_learns_simple_line(self):
        X = [[0], [1], [2], [3]]
        y = [1, 3, 5, 7]
        model = LinearRegressionGD(learning_rate=0.05, max_iter=2000).fit(X, y)

        self.assertLess(rmse(y, model.predict(X)), 0.1)

    def test_sgd_learns_simple_line(self):
        X = [[0], [1], [2], [3]]
        y = [1, 3, 5, 7]
        model = LinearRegressionSGD(learning_rate=0.01, max_iter=300, seed=1).fit(X, y)

        self.assertLess(rmse(y, model.predict(X)), 0.5)


if __name__ == "__main__":
    unittest.main()
