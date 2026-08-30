import unittest

from system_identification_agent import LinearSystemIdentificationAgent


class TestLinearSystemIdentificationAgent(unittest.TestCase):
    def test_identification_recovers_parameters(self):
        a_true = 0.8
        b_true = 0.3
        u = [0.0, 1.0, 1.1, 0.7, 0.2, -0.3, 0.9, 0.4, 0.0, -0.2, 0.5]
        y = [0.0]
        for k in range(1, len(u)):
            y.append(a_true * y[k - 1] + b_true * u[k - 1])

        model = LinearSystemIdentificationAgent().identify(u, y)

        self.assertAlmostEqual(model.a, a_true, places=10)
        self.assertAlmostEqual(model.b, b_true, places=10)
        self.assertLess(model.rmse, 1e-12)
        self.assertGreaterEqual(model.fit_percent, 99.999999)

    def test_rejects_invalid_lengths(self):
        agent = LinearSystemIdentificationAgent()
        with self.assertRaises(ValueError):
            agent.identify([1.0, 2.0, 3.0], [1.0, 2.0])

    def test_rejects_zero_excitation(self):
        agent = LinearSystemIdentificationAgent()
        with self.assertRaises(ValueError):
            agent.identify([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
