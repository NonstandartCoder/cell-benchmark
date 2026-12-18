"""Model registry and self-contained artifact loading."""
from __future__ import annotations

from pathlib import Path

from .base import DynamicsModel, read_json
from .statistical import ConstantVelocityModel, OUModel, PRWModel, PersistenceModel

MODEL_REGISTRY = {
    "persistence": PersistenceModel,
    "constant_velocity": ConstantVelocityModel,
    "prw": PRWModel,
    "ou": OUModel,
}

# Optional neural/sklearn dependencies are imported lazily only where needed.
def model_class(name: str):
    name = name.lower()
    if name == "cpm":
        from .cpm import CPMModel
        return CPMModel
    if name in {"gnn", "diffusion", "neural_sde"}:
        from .neural import ConditionalDiffusionModel, GNNModel, NeuralSDEModel
        return {"gnn": GNNModel, "diffusion": ConditionalDiffusionModel, "neural_sde": NeuralSDEModel}[name]
    if name == "grad_boost":
        from .tabular import GradientBoostingModel
        return GradientBoostingModel
    if name in {"mlp_history", "foundation_traj", "foundation_big"}:
        if name == "mlp_history":
            from .tabular import MLPHistoryModel
            return MLPHistoryModel
        if name == "foundation_big":
            from .foundation import FoundationBigModel
            return FoundationBigModel
        from .foundation import FoundationTrajectoryModel
        return FoundationTrajectoryModel
    if name == "gns":
        from .gns import GNSModel
        return GNSModel
    if name == "egnn":
        from .egnn import EGNNModel
        return EGNNModel
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    raise KeyError(f"Unknown model '{name}'. Available: {', '.join(available_models())}")


def available_models():
    # The diversity ladder: rule-based, classical stochastic, classical ML,
    # physics-based, deep non-graph, deep graph/generative, foundation, event.
    return [
        "persistence", "constant_velocity", "prw", "ou", "grad_boost", "cpm",
        "mlp_history", "gnn", "diffusion", "neural_sde", "foundation_traj",
        "gns", "egnn", "foundation_big",
    ]


def create_model(name: str, **kwargs) -> DynamicsModel:
    return model_class(name)(**kwargs)


def load_model(directory: str | Path) -> DynamicsModel:
    directory = Path(directory)
    artifact = read_json(directory / "model.json")
    if artifact.get("api_version") != 1:
        raise ValueError(f"Unsupported model API in {directory}")
    cls = model_class(artifact["model"])
    model = cls.load(directory)
    if model.name != artifact["model"]:
        raise ValueError("Checkpoint model identity mismatch")
    return model


__all__ = ["DynamicsModel", "available_models", "create_model", "load_model", "model_class"]
