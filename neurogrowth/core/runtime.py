from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..brain.brain import Brain
from ..config import Settings
from ..instagram.base import InstagramPlatform
from ..llm.provider import make_llm
from ..memory.vector import EpisodicMemory
from ..security.vault import SecretVault
from ..storage.db import Database
from .approvals import ApprovalGate
from .clock import Clock, SimClock
from .queue import TaskQueue


@dataclass
class Runtime:
    settings: Settings
    db: Database
    clock: Clock
    queue: TaskQueue
    approvals: ApprovalGate
    brain: Brain
    memory: EpisodicMemory
    platform: InstagramPlatform
    llm: Any
    vault: SecretVault | None = None

    @classmethod
    def build(cls, settings: Settings, clock: Clock | None = None, platform: InstagramPlatform | None = None,
              prefer_connectome: bool = True, autopublish: bool | None = None) -> "Runtime":
        settings.ensure_dirs()
        db = Database(settings.db_path)
        vault = SecretVault(settings.vault_path)
        if platform is None:
            if settings.mode == "live":
                from ..instagram.graph_client import GraphClient
                token, uid = vault.get("instagram_access_token"), vault.get("instagram_user_id")
                if not token or not uid:
                    raise RuntimeError("live mode needs vault secrets instagram_access_token and instagram_user_id "
                                       "(run: neurogrowth secrets set instagram_access_token)")
                clock = clock or Clock()
                platform = GraphClient(token, uid, settings.graph_api_version, settings.graph_host,
                                       dry_run=settings.dry_run)
            else:
                from ..instagram.simulator import AudienceSimulator
                clock = clock or SimClock()
                platform = AudienceSimulator(clock, seed=settings.brain_seed)
        clock = clock or Clock()
        brain = Brain.load_or_create(settings, db, prefer_connectome=prefer_connectome)
        llm = make_llm(settings, vault.get("gemini_api_key"), db)
        if autopublish is None:
            autopublish = settings.mode != "live"
        return cls(settings=settings, db=db, clock=clock, queue=TaskQueue(db, clock),
                   approvals=ApprovalGate(db, clock, autopublish=autopublish), brain=brain,
                   memory=EpisodicMemory(db), platform=platform, llm=llm, vault=vault)
