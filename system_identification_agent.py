from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import List, Sequence


@dataclass(frozen=True)
class IdentifiedModel:
    a: float
    b: float
    rmse: float
    fit_percent: float


class LinearSystemIdentificationAgent:
    """
    Minimal agent to identify a first-order linear discrete-time SISO system:
        y[k] = a*y[k-1] + b*u[k-1]
    """

    def identify(self, u: Sequence[float], y: Sequence[float]) -> IdentifiedModel:
        self._validate_data(u, y)

        x1: List[float] = [float(y[k - 1]) for k in range(1, len(y))]
        x2: List[float] = [float(u[k - 1]) for k in range(1, len(u))]
        target: List[float] = [float(y[k]) for k in range(1, len(y))]

        # Solve normal equations for 2-parameter least squares.
        s11 = sum(v * v for v in x1)
        s12 = sum(v1 * v2 for v1, v2 in zip(x1, x2))
        s22 = sum(v * v for v in x2)
        t1 = sum(v1 * yt for v1, yt in zip(x1, target))
        t2 = sum(v2 * yt for v2, yt in zip(x2, target))

        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-12:
            raise ValueError(
                "Identification failed: regressor matrix is singular. "
                "Use richer excitation data."
            )

        a = (t1 * s22 - t2 * s12) / det
        b = (s11 * t2 - s12 * t1) / det

        y_hat = self.predict(u, y[0], a, b)
        rmse = self._rmse(y, y_hat)
        fit_percent = self._fit_percent(y, y_hat)
        return IdentifiedModel(a=a, b=b, rmse=rmse, fit_percent=fit_percent)

    def predict(
        self, u: Sequence[float], y0: float, a: float, b: float
    ) -> List[float]:
        if len(u) < 1:
            raise ValueError("Input data must contain at least 1 sample.")
        y_hat = [float(y0)]
        for k in range(1, len(u)):
            y_hat.append(a * y_hat[k - 1] + b * float(u[k - 1]))
        return y_hat

    @staticmethod
    def _validate_data(u: Sequence[float], y: Sequence[float]) -> None:
        if len(u) != len(y):
            raise ValueError("Input and output signals must have the same length.")
        if len(u) < 3:
            raise ValueError("At least 3 samples are required for identification.")
        if max(abs(float(v)) for v in u) == 0.0:
            raise ValueError("Input signal cannot be all zeros.")

    @staticmethod
    def _rmse(y: Sequence[float], y_hat: Sequence[float]) -> float:
        mse = sum((float(ya) - float(yb)) ** 2 for ya, yb in zip(y, y_hat)) / len(y)
        return sqrt(mse)

    @staticmethod
    def _fit_percent(y: Sequence[float], y_hat: Sequence[float]) -> float:
        y_mean = sum(float(v) for v in y) / len(y)
        nom = sqrt(sum((float(ya) - float(yb)) ** 2 for ya, yb in zip(y, y_hat)))
        den = sqrt(sum((float(ya) - y_mean) ** 2 for ya in y))
        if den == 0:
            return 100.0 if nom == 0 else 0.0
        return max(0.0, 100.0 * (1.0 - nom / den))


if __name__ == "__main__":
    # Small self-check demo with synthetic data.
    true_a = 0.85
    true_b = 0.25
    u_demo = [0.0, 1.0, 1.2, 0.5, -0.1, 0.2, 0.8, 0.3, 0.0, -0.2]
    y_demo = [0.0]
    for k in range(1, len(u_demo)):
        y_demo.append(true_a * y_demo[k - 1] + true_b * u_demo[k - 1])

    agent = LinearSystemIdentificationAgent()
    model = agent.identify(u_demo, y_demo)
    print("Identified model:", model)
