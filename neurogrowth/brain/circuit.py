from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Circuit:
    pn_to_kc: np.ndarray
    kc_to_mbon: np.ndarray
    valence: np.ndarray
    timescale: np.ndarray
    source: str
    mbon_names: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_pn(self) -> int:
        return self.pn_to_kc.shape[1]

    @property
    def n_kc(self) -> int:
        return self.pn_to_kc.shape[0]

    @property
    def n_mbon(self) -> int:
        return self.kc_to_mbon.shape[0]

    def validate(self) -> None:
        assert self.kc_to_mbon.shape == (self.n_mbon, self.n_kc), "kc_to_mbon shape mismatch"
        assert self.valence.shape == (self.n_mbon,) and set(np.unique(self.valence)) <= {-1, 1}
        assert self.timescale.shape == (self.n_mbon,)
        for ts in ("fast", "slow"):
            sel = self.timescale == ts
            if not ((self.valence[sel] == 1).any() and (self.valence[sel] == -1).any()):
                raise ValueError(f"timescale {ts!r} needs both approach and avoidance MBONs")
        if (self.pn_to_kc.sum(axis=1) == 0).any():
            raise ValueError("every KC needs at least one PN input")


def synthetic_circuit(n_pn: int, n_kc: int = 2000, n_claws: int = 6, seed: int = 7,
                      compartments_per_class: int = 2) -> Circuit:
    rng = np.random.default_rng(seed)
    pn_to_kc = np.zeros((n_kc, n_pn), dtype=np.float32)
    for k in range(n_kc):
        claws = rng.choice(n_pn, size=min(n_claws, n_pn), replace=False)
        pn_to_kc[k, claws] = 1.0
    names, valence, timescale = [], [], []
    for ts in ("fast", "slow"):
        for val, vname in ((1, "approach"), (-1, "avoid")):
            for c in range(compartments_per_class):
                names.append(f"MBON-{ts}-{vname}-{c}")
                valence.append(val)
                timescale.append(ts)
    kc_to_mbon = rng.random((len(names), n_kc)) < 0.85
    circ = Circuit(pn_to_kc=pn_to_kc, kc_to_mbon=kc_to_mbon, valence=np.array(valence),
                   timescale=np.array(timescale), source="synthetic", mbon_names=names,
                   meta={"n_claws": n_claws, "seed": seed})
    circ.validate()
    return circ
