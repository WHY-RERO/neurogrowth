from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .circuit import Circuit

W0 = 1.0
W_MAX = 2.0
HORIZON_TIMESCALE = {24: "fast", 168: "slow", 720: "slow"}


@dataclass
class Valuation:
    kc: np.ndarray
    v_fast: float
    v_slow: float
    value: float
    novelty: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {"kc": self.kc.tolist(), "v_fast": self.v_fast, "v_slow": self.v_slow,
                "value": self.value, "novelty": self.novelty, "score": self.score}


class MushroomBody:
    def __init__(self, circuit: Circuit, sparsity: float = 0.05, eta: float = 0.25,
                 long_term_weight: float = 0.6, novelty_bonus: float = 0.15, seed: int = 7):
        circuit.validate()
        self.circuit = circuit
        self.sparsity = sparsity
        self.eta = eta
        self.long_term_weight = long_term_weight
        self.novelty_bonus = novelty_bonus
        self.rng = np.random.default_rng(seed)
        rows = circuit.pn_to_kc.sum(axis=1, keepdims=True)
        self._w_in = (circuit.pn_to_kc / np.maximum(rows, 1e-9)).astype(np.float32)
        self._jitter = self.rng.normal(0, 1e-3, circuit.n_kc).astype(np.float32)
        self.w = np.where(circuit.kc_to_mbon, W0, 0.0).astype(np.float32)
        self.kc_usage = np.zeros(circuit.n_kc, dtype=np.float32)
        self.updates = 0
        self.rpe_history: list[dict[str, float]] = []

    @property
    def k_active(self) -> int:
        return max(1, int(round(self.sparsity * self.circuit.n_kc)))

    def kc_code(self, x: np.ndarray) -> np.ndarray:
        drive = self._w_in @ x.astype(np.float32) + self._jitter
        k = self.k_active
        idx = np.argpartition(-drive, k - 1)[:k]
        idx = idx[drive[idx] > 0]
        return np.sort(idx)

    def mbon_output(self, kc: np.ndarray) -> np.ndarray:
        if kc.size == 0:
            return np.zeros(self.circuit.n_mbon, dtype=np.float32)
        mask = self.circuit.kc_to_mbon[:, kc]
        w = self.w[:, kc]
        counts = np.maximum(mask.sum(axis=1), 1)
        return (w * mask).sum(axis=1) / counts

    def _value(self, o: np.ndarray, timescale: str) -> float:
        sel = self.circuit.timescale == timescale
        app = o[sel & (self.circuit.valence == 1)]
        avo = o[sel & (self.circuit.valence == -1)]
        return float(app.mean() - avo.mean())

    def novelty(self, kc: np.ndarray) -> float:
        if kc.size == 0:
            return 0.0
        return float(np.mean(1.0 / np.sqrt(1.0 + self.kc_usage[kc])))

    def evaluate(self, x: np.ndarray, explore: bool = True, temperature: float = 0.05) -> Valuation:
        kc = self.kc_code(x)
        o = self.mbon_output(kc)
        vf, vs = self._value(o, "fast"), self._value(o, "slow")
        value = (1 - self.long_term_weight) * vf + self.long_term_weight * vs
        nov = self.novelty(kc)
        score = value + (self.novelty_bonus * nov if explore else 0.0)
        if explore and temperature > 0:
            score += float(self.rng.normal(0, temperature))
        return Valuation(kc=kc, v_fast=vf, v_slow=vs, value=value, novelty=nov, score=score)

    def predict(self, kc: np.ndarray, horizon_h: int) -> float:
        return self._value(self.mbon_output(np.asarray(kc, dtype=int)), HORIZON_TIMESCALE.get(horizon_h, "slow"))

    def mark_used(self, kc: np.ndarray) -> None:
        self.kc_usage[np.asarray(kc, dtype=int)] += 1.0

    def learn(self, kc: np.ndarray, horizon_h: int, reward: float, lr_scale: float = 1.0) -> dict[str, float]:
        kc = np.asarray(kc, dtype=int)
        ts = HORIZON_TIMESCALE.get(horizon_h, "slow")
        predicted = self.predict(kc, horizon_h)
        rpe = float(reward - predicted)
        if kc.size and abs(rpe) > 1e-6:
            sel = self.circuit.timescale == ts
            target_valence = -1 if rpe > 0 else 1
            rows = np.where(sel & (self.circuit.valence == target_valence))[0]
            step = self.eta * lr_scale * abs(rpe)
            sub = self.w[np.ix_(rows, kc)]
            mask = self.circuit.kc_to_mbon[np.ix_(rows, kc)]
            self.w[np.ix_(rows, kc)] = np.clip(sub - step * mask, 0.0, W_MAX)
            self.updates += 1
        rec = {"ts": time.time(), "horizon_h": horizon_h, "reward": float(reward),
               "predicted": predicted, "rpe": rpe}
        self.rpe_history.append(rec)
        self.rpe_history = self.rpe_history[-2000:]
        return rec

    def homeostasis(self, rate: float = 0.5) -> dict[str, float]:
        report = {}
        for ts in ("fast", "slow"):
            sel = self.circuit.timescale == ts
            rows = np.where(sel)[0]
            mask = self.circuit.kc_to_mbon[rows]
            mean_w = float((self.w[rows] * mask).sum() / max(mask.sum(), 1))
            shift = rate * (W0 - mean_w)
            self.w[rows] = np.where(mask, np.clip(self.w[rows] + shift, 0.0, W_MAX), 0.0)
            report[ts] = shift
        return report

    def stats(self) -> dict[str, Any]:
        mask = self.circuit.kc_to_mbon
        recent = self.rpe_history[-50:]
        return {
            "source": self.circuit.source,
            "n_pn": self.circuit.n_pn, "n_kc": self.circuit.n_kc, "n_mbon": self.circuit.n_mbon,
            "k_active": self.k_active, "updates": self.updates,
            "mean_weight": float(self.w[mask].mean()),
            "weight_std": float(self.w[mask].std()),
            "kc_coverage": float((self.kc_usage > 0).mean()),
            "mean_abs_rpe_recent": float(np.mean([abs(r["rpe"]) for r in recent])) if recent else None,
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        c = self.circuit
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, w=self.w, kc_usage=self.kc_usage, pn_to_kc=c.pn_to_kc, kc_to_mbon=c.kc_to_mbon,
            valence=c.valence, timescale=c.timescale, jitter=self._jitter,
            meta=np.array(json.dumps({
                "source": c.source, "mbon_names": c.mbon_names, "circuit_meta": c.meta,
                "sparsity": self.sparsity, "eta": self.eta, "long_term_weight": self.long_term_weight,
                "novelty_bonus": self.novelty_bonus, "updates": self.updates,
                "rpe_history": self.rpe_history[-500:],
            })),
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "MushroomBody":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        circ = Circuit(pn_to_kc=d["pn_to_kc"], kc_to_mbon=d["kc_to_mbon"], valence=d["valence"],
                       timescale=d["timescale"], source=meta["source"], mbon_names=meta["mbon_names"],
                       meta=meta["circuit_meta"])
        mb = cls(circ, sparsity=meta["sparsity"], eta=meta["eta"],
                 long_term_weight=meta["long_term_weight"], novelty_bonus=meta["novelty_bonus"])
        mb.w = d["w"]
        mb.kc_usage = d["kc_usage"]
        mb._jitter = d["jitter"]
        mb.updates = meta["updates"]
        mb.rpe_history = meta["rpe_history"]
        return mb
