"""
Runtime model v3 -- DISTRIBUTIONAL prediction with conformal calibration.

Problem with v1/v2: one global error scale for every job. On the Borg trace durations are
bimodal (a short cluster and a long cluster), so a single sigma (v2: sigma_log ~ 0.9) is wide
for jobs the model can actually tell apart, and the risk gate rejects almost every migration.

v3 learns, per job, five conditional quantiles of log(duration) (5/25/50/75/95 %) with gradient
boosting, then applies split-conformal calibration (CQR, Romano et al. 2019) so the outer 90%
interval has the promised coverage on held-out data. The planner samples runtimes from this
per-job distribution (inverse-CDF), so confident jobs get narrow intervals and ambiguous jobs
keep wide ones -- uncertainty becomes informative instead of a blanket penalty.

API-compatible with the other predictors (train_time_split / predict / get_metrics) plus
`quantiles(pod)` and `sample(pod, n, rng)`.
"""
from typing import Dict, List, Tuple
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.layer1_infra.trace_loader import WorkloadPod
from src.layer4_digital_twin.runtime_model_v2 import RuntimeModelV2

QS = np.array([0.05, 0.25, 0.50, 0.75, 0.95])


def sample_log_durations(qvals_log: np.ndarray, n: int, rng) -> np.ndarray:
    """Inverse-CDF sampling from piecewise-linear quantile function in log space."""
    q = np.asarray(qvals_log, float)
    tail_lo, tail_hi = 0.5 * (q[2] - q[0]), 0.5 * (q[4] - q[2])
    levels = np.concatenate(([0.0], QS, [1.0]))
    vals = np.concatenate(([q[0] - tail_lo], q, [q[4] + tail_hi]))
    return np.interp(rng.random(n), levels, vals)


class RuntimeModelV3:
    def __init__(self, random_state: int = 42, coverage: float = 0.90):
        self.random_state, self.coverage = random_state, coverage
        self.models = {
            q: HistGradientBoostingRegressor(loss="quantile", quantile=float(q), learning_rate=0.05, max_depth=4,
                                             max_iter=200, min_samples_leaf=15, l2_regularization=1.0,
                                             random_state=random_state)
            for q in QS
        }
        self.q_hat = 0.0
        self.is_trained = False
        self.metrics: Dict[str, float] = {}
        self.residual_std = 5.0
        self._fallback = RuntimeModelV2(random_state=random_state)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _X(pods):
        return RuntimeModelV2._X(pods)

    @staticmethod
    def _y(pods):
        return RuntimeModelV2._y(pods)

    def _raw_q(self, X) -> np.ndarray:
        Q = np.column_stack([self.models[q].predict(X) for q in QS])
        return np.sort(Q, axis=1)                                   # remove quantile crossing

    def _adjusted_q(self, X) -> np.ndarray:
        Q = self._raw_q(X)
        shift = np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) * self.q_hat   # conformal widening of the outer interval
        return np.sort(Q + shift[None, :], axis=1)

    # --------------------------------------------------------------- training
    def train_time_split(self, pods: List[WorkloadPod], train_ratio: float = 0.8):
        if len(pods) < 60:
            raise ValueError("Need at least 60 workloads.")
        pods = sorted(pods, key=lambda p: p.start_time_micro)
        if float(np.ptp(self._y(pods))) < 1e-6:
            raise ValueError("All workload durations are identical -- check TraceLoader(compression_factor=10).")
        n = len(pods)
        n_test = n - int(n * train_ratio)
        n_cal = max(20, int(0.2 * n))
        fit, cal, test = pods[: n - n_test - n_cal], pods[n - n_test - n_cal: n - n_test], pods[n - n_test:]
        Xf, yf = self._X(fit), self._y(fit)
        for m in self.models.values():
            m.fit(Xf, yf)
        # --- split-conformal (CQR): widen [q05, q95] so coverage >= target on exchangeable data
        Xc, yc = self._X(cal), self._y(cal)
        Qc = self._raw_q(Xc)
        score = np.maximum(Qc[:, 0] - yc, yc - Qc[:, 4])
        k = min(1.0, (1 + 1.0 / len(yc)) * self.coverage)
        self.q_hat = float(np.quantile(score, k))
        self.is_trained = True

        Xt, yt = self._X(test), self._y(test)
        Qt = self._adjusted_q(Xt)
        y, med = np.exp(yt), np.exp(Qt[:, 2])
        cov = float(np.mean((yt >= Qt[:, 0]) & (yt <= Qt[:, 4])) * 100)
        width = float(np.mean(Qt[:, 4] - Qt[:, 0]))
        pin = float(np.mean([np.mean(np.maximum(q * (yt - Qt[:, i]), (q - 1) * (yt - Qt[:, i])))
                             for i, q in enumerate(QS)]))
        mean_pred = np.array([self._mean_from_q(Qt[i]) for i in range(len(Qt))])
        self.residual_std = float(np.std(y - mean_pred))
        self.metrics = {
            "train_samples": float(len(fit)), "calibration_samples": float(len(cal)), "test_samples": float(len(test)),
            "mae": float(mean_absolute_error(y, med)), "r2": float(r2_score(y, mean_pred)),
            "r2_log": float(r2_score(yt, Qt[:, 2])), "conformal_q_hat": self.q_hat,
            "interval_coverage_pct": cov, "target_coverage_pct": self.coverage * 100,
            "mean_interval_width_log": width, "sigma_log": width / (2 * 1.645),
            "pinball_loss": pin, "residual_std": self.residual_std,
            "smape_percent": float(np.mean(2 * np.abs(y - mean_pred) / (np.abs(y) + np.abs(mean_pred))) * 100),
        }
        return round(self.metrics["mae"], 3), round(self.metrics["r2"], 3)

    # -------------------------------------------------------------- inference
    @staticmethod
    def _mean_from_q(qrow) -> float:
        rng = np.random.default_rng(0)
        return float(np.mean(np.exp(sample_log_durations(qrow, 400, rng))))

    def quantiles_log(self, pod: WorkloadPod) -> np.ndarray:
        return self._adjusted_q(self._X([pod]))[0]

    def quantiles(self, pod: WorkloadPod) -> Dict[str, float]:
        return {f"q{int(q * 100):02d}": float(np.exp(v)) for q, v in zip(QS, self.quantiles_log(pod))}

    def predict(self, pod: WorkloadPod) -> Tuple[float, float]:
        """(mean, std) of the predictive distribution in seconds (for baselines / compatibility)."""
        if not self.is_trained:
            return self._fallback.predict(pod)
        s = np.exp(sample_log_durations(self.quantiles_log(pod), 400, np.random.default_rng(0)))
        return round(float(max(2.0, s.mean())), 2), round(float(s.std()), 4)

    def sample(self, pod: WorkloadPod, n: int, rng) -> np.ndarray:
        return np.exp(sample_log_durations(self.quantiles_log(pod), n, rng))

    def get_metrics(self) -> Dict[str, float]:
        return dict(self.metrics)

    def get_feature_importance(self) -> Dict[str, float]:
        return {}