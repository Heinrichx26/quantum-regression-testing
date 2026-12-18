from __future__ import annotations
from typing import Any, Dict, Callable, Optional
from ..errors import ConfigError
from ..inputs.base import InputMutator
from ..errors import ConfigError


def build_input_mutator(
    config: Dict[str, Any], program_cfg: Dict[str, Any], n_qubits: int
) -> InputMutator:
    gen_cls: InputMutator | None = config.get("inputs_generator", None)
    assert gen_cls and isinstance(gen_cls, Callable), ConfigError(
        "config['inputs_generator'] must be a callable object (class or callable)."
    )

    ig_cfg = dict(config.get("input_generator_config", {}))
    ig_cfg.update(program_cfg.get("input_generator_config", {}))

    if "seed" not in ig_cfg:
        ig_cfg["seed"] = int(config.get("seed") or 0)
    if "n_qubits" not in ig_cfg:
        ig_cfg["n_qubits"] = int(n_qubits)

    return gen_cls(**ig_cfg)
