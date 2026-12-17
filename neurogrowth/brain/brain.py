from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from ..config import Settings
from ..storage.db import Database
from . import connectome
from .circuit import synthetic_circuit
from .encoder import FeatureSpace
from .mushroom_body import MushroomBody, Valuation
from .reward import DEFAULT_WEIGHTS, IMPORTED_HORIZON, RewardModel, RewardResult, compute_rates

MAX_SNAPSHOTS = 20


class Brain:
    def __init__(self, mb: MushroomBody, db: Database, settings: Settings, space: FeatureSpace | None = None):
        self.mb = mb
        self.db = db
        self.settings = settings
        self.space = space or FeatureSpace()
        row = db.one("SELECT weights_json FROM reward_weights ORDER BY id DESC LIMIT 1")
        self.reward_model = RewardModel(row["weights"] if row else DEFAULT_WEIGHTS)
        if mb.circuit.n_pn != self.space.size:
            raise ValueError(f"brain has {mb.circuit.n_pn} PN units but feature space needs {self.space.size}")

    @classmethod
    def load_or_create(cls, settings: Settings, db: Database, prefer_connectome: bool = True) -> "Brain":
        space = FeatureSpace()
        if settings.brain_path.exists():
            mb = MushroomBody.load(settings.brain_path)
        else:
            circuit = None
            if prefer_connectome and connectome.available(settings.connectome_dir):
                try:
                    circuit = connectome.build_flywire_circuit(settings.connectome_dir, n_features=space.size,
                                                               seed=settings.brain_seed)
                    db.log("info", "brain", f"Built circuit from FlyWire v783: {circuit.n_kc} KCs, {circuit.n_mbon} MBONs")
                except Exception as exc:
                    db.log("warning", "brain", f"FlyWire circuit build failed, using synthetic: {exc}")
            if circuit is None:
                circuit = synthetic_circuit(space.size, seed=settings.brain_seed)
            mb = MushroomBody(circuit, seed=settings.brain_seed)
            mb.save(settings.brain_path)
        return cls(mb, db, settings, space)

    def evaluate(self, plan: dict[str, Any], explore: bool = True) -> Valuation:
        problems = self.space.validate(plan)
        if problems:
            raise ValueError("invalid plan features: " + "; ".join(problems))
        return self.mb.evaluate(self.space.encode(plan), explore=explore)

    def rank(self, plans: list[dict[str, Any]], explore: bool = True) -> list[tuple[dict[str, Any], Valuation]]:
        scored = [(p, self.evaluate(p, explore)) for p in plans]
        return sorted(scored, key=lambda t: t[1].score, reverse=True)

    def commit(self, valuation: Valuation) -> None:
        self.mb.mark_used(valuation.kc)

    def reward_history(self, horizon_h: int, exclude_post: int | None = None) -> list[dict[str, float]]:
        imported = self.db.all("SELECT data_json FROM metrics WHERE horizon_h=? ORDER BY collected_at",
                               (IMPORTED_HORIZON,))
        history = [rates for rates, _ in (compute_rates(r["data"]) for r in imported) if rates]
        rows = self.db.all("SELECT post_id, components_json FROM rewards WHERE horizon_h=? ORDER BY id",
                           (horizon_h,))
        history += [r["components"]["rates"] for r in rows if r["post_id"] != exclude_post and "rates" in r["components"]]
        return history

    def learn_from_metrics(self, post_id: int, horizon_h: int, metrics: dict[str, Any]) -> tuple[RewardResult, dict]:
        post = self.db.one("SELECT plan_json FROM posts WHERE id=?", (post_id,))
        if post is None:
            raise KeyError(f"post {post_id} not found")
        kc = post["plan"]["brain"]["kc"]
        result = self.reward_model.compute(metrics, self.reward_history(horizon_h, exclude_post=post_id))
        rec = self.mb.learn(kc, horizon_h, result.reward)
        self.db.insert("rewards", ts=time.time(), post_id=post_id, horizon_h=horizon_h, reward=result.reward,
                       predicted=rec["predicted"], rpe=rec["rpe"],
                       components_json={"z": result.components, "rates": result.rates},
                       flags_json=result.flags)
        self.save()
        return result, rec

    def save(self) -> None:
        self.mb.save(self.settings.brain_path)

    def snapshot(self, label: str = "") -> Path:
        snap_dir = self.settings.data_dir / "brain_snapshots"
        snap_dir.mkdir(parents=True, exist_ok=True)
        self.save()
        dest = snap_dir / f"brain_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%1000:03d}{('_' + label) if label else ''}.npz"
        shutil.copy2(self.settings.brain_path, dest)
        snaps = sorted(snap_dir.glob("brain_*.npz"))
        for old in snaps[:-MAX_SNAPSHOTS]:
            old.unlink()
        return dest

    def list_snapshots(self) -> list[str]:
        return sorted(p.name for p in (self.settings.data_dir / "brain_snapshots").glob("brain_*.npz"))

    def rollback(self, snapshot_name: str) -> None:
        src = self.settings.data_dir / "brain_snapshots" / Path(snapshot_name).name
        if not src.exists():
            raise FileNotFoundError(snapshot_name)
        self.snapshot("pre_rollback")
        shutil.copy2(src, self.settings.brain_path)
        self.mb = MushroomBody.load(self.settings.brain_path)
        self.db.log("warning", "brain", f"Rolled back brain to {src.name}")

    def set_reward_weights(self, weights: dict[str, float], reason: str) -> None:
        self.reward_model.weights = dict(weights)
        self.db.insert("reward_weights", ts=time.time(), weights_json=weights, reason=reason)

    def status(self) -> dict[str, Any]:
        s = self.mb.stats()
        s["reward_weights"] = self.reward_model.weights
        s["mbon_names"] = self.mb.circuit.mbon_names
        s["circuit_meta"] = {k: v for k, v in self.mb.circuit.meta.items() if k != "pn_types"}
        return json.loads(json.dumps(s))
