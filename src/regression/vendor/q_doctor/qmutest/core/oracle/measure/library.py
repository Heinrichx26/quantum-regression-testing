# qmutest/core/measure/library.py
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List

from .types import MeasureContext, MeasureFactory, MeasurePick


@dataclass
class MeasureLibrary:
    factories: List[MeasureFactory]
    select: str = "random_balanced"  # first | cycle | random | random_balanced
    seed: int = 0

    _rng: random.Random = field(init=False)
    _cycle_idx: int = 0
    _bag: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.factories:
            raise ValueError("MeasureLibrary.factories must be non-empty.")
        if self.select not in ("first", "cycle", "random", "random_balanced"):
            raise ValueError(f"Unknown select: {self.select}")
        self._rng = random.Random(self.seed)

    def _factory_key(self, f: MeasureFactory) -> str:
        return getattr(f, "__name__", f.__class__.__name__)

    def _factory_keys(self) -> List[str]:
        return [self._factory_key(f) for f in self.factories]

    def _dedupe_factories(self, factories: List[MeasureFactory]) -> List[MeasureFactory]:
        seen = set()
        uniq: List[MeasureFactory] = []
        for f in factories:
            key = self._factory_key(f)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(f)
        return uniq

    def __add__(self, other: object) -> "MeasureLibrary":
        if not isinstance(other, MeasureLibrary):
            return NotImplemented
        combined = self._dedupe_factories(self.factories + other.factories)
        return MeasureLibrary(factories=combined, select=self.select, seed=self.seed)

    def __sub__(self, other: object) -> "MeasureLibrary":
        if not isinstance(other, MeasureLibrary):
            return NotImplemented
        remove_keys = set(other._factory_keys())
        remaining = [
            f for f in self.factories if self._factory_key(f) not in remove_keys
        ]
        return MeasureLibrary(factories=remaining, select=self.select, seed=self.seed)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MeasureLibrary):
            return False
        return (
            self.select == other.select
            and self.seed == other.seed
            and self._factory_keys() == other._factory_keys()
        )

    def pick(self, ctx: MeasureContext) -> MeasurePick:
        n = len(self.factories)
        if n == 1 or self.select == "first":
            f = self.factories[0]
        elif self.select == "cycle":
            f = self.factories[self._cycle_idx % n]
            self._cycle_idx += 1
        elif self.select == "random":
            f = self.factories[self._rng.randrange(0, n)]
        elif self.select == "random_balanced":
            # random but balance on counts of each measurement
            if not self._bag:
                self._bag = list(range(n))
                self._rng.shuffle(self._bag)
            f = self.factories[self._bag.pop()]
        else:
            raise RuntimeError("unreachable")

        qc_measure = f(ctx)
        name = getattr(f, "__name__", f.__class__.__name__)
        return MeasurePick(name=name, qc_measure=qc_measure)
