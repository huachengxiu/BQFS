"""Algorithm identity is independent of the backend that executes it."""

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    backend: str
    time_formulation: str
    algorithm_class: str
    model_class: str | None = None

    def resolve_algorithm(self):
        module, name = self.algorithm_class.rsplit(".", 1)
        return getattr(import_module(module), name)

    def resolve_model(self):
        if self.model_class is None:
            return None
        module, name = self.model_class.rsplit(".", 1)
        return getattr(import_module(module), name)


DIFFUSION_MODEL = "models.diffusion_actor_critic.ActorQCriticModel"
ALGORITHMS = {
    "bqfs": AlgorithmSpec("bqfs", "native", "continuous", "algorithms.bqfs.BQFS", DIFFUSION_MODEL),
    "qfs": AlgorithmSpec("qfs", "native", "continuous", "algorithms.qfs.QFS", DIFFUSION_MODEL),
    "q_learning": AlgorithmSpec("q_learning", "native", "continuous", "algorithms.q_learning.qLearning", "models.coupled_vq.CoupledVqModel"),
    "cppo": AlgorithmSpec("cppo", "native", "continuous", "algorithms.cppo.CPPO", "models.actor_v_critic.ActorVCriticModel"),
    "qsm": AlgorithmSpec("qsm", "native", "discrete", "algorithms.qsm.QSM", DIFFUSION_MODEL),
    "ppo": AlgorithmSpec("ppo", "sb3", "discrete", "stable_baselines3.PPO"),
    "sac": AlgorithmSpec("sac", "sb3", "discrete", "stable_baselines3.SAC"),
    "td3": AlgorithmSpec("td3", "sb3", "discrete", "stable_baselines3.TD3"),
}


def get_algorithm(name: str) -> AlgorithmSpec:
    try:
        return ALGORITHMS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown algorithm {name!r}; choose from {', '.join(ALGORITHMS)}") from None
