from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Compute in units of one forward pass over one execution."""
    execute: float = 0.2
    forward: float = 1.0
    backward: float = 2.0
    hvp: float = 5.0

    @property
    def gradient(self):
        return self.execute + self.forward + self.backward

    def learner_step(self, B):
        return B * self.gradient

    def prior_batch(self, B_R):
        return B_R * self.gradient

    def score(self, K, executions):
        return K * executions * self.gradient

    def validation(self, n_V):
        return n_V * (self.execute + 2 * self.forward)

    def curvature(self, k):
        return k * self.hvp
