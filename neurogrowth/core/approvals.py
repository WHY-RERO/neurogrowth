from __future__ import annotations

from typing import Any

from ..storage.db import Database
from .clock import Clock

POLICY: dict[str, str] = {
    "hide_spam_comment": "auto",
    "reply_comment": "auto",
    "publish_post": "medium",
    "delete_post": "critical",
    "profile_update": "high",
    "security_change": "critical",
    "token_change": "critical",
    "deploy_code_change": "critical",
    "business_inquiry": "notify",
    "content_flagged": "notify",
    "manual_publish": "notify",
    "dm_reply": "medium",
}


class ApprovalGate:
    def __init__(self, db: Database, clock: Clock, autopublish: bool = False):
        self.db = db
        self.clock = clock
        self.autopublish = autopublish

    def needs_approval(self, action: str) -> bool:
        risk = POLICY.get(action, "high")
        if risk == "auto":
            return False
        if action == "publish_post" and self.autopublish:
            return False
        return True

    def request(self, agent: str, action: str, summary: str, payload: dict[str, Any]) -> int:
        return self.db.insert("approvals", created_at=self.clock.now(), agent=agent, action=action,
                              risk=POLICY.get(action, "high"), summary=summary, payload_json=payload,
                              status="pending")

    def decide(self, approval_id: int, approved: bool, note: str = "") -> dict[str, Any]:
        row = self.db.one("SELECT * FROM approvals WHERE id=?", (approval_id,))
        if row is None or row["status"] != "pending":
            raise ValueError(f"approval {approval_id} is not pending")
        self.db.update("approvals", "id=?", (approval_id,), status="approved" if approved else "rejected",
                       decided_at=self.clock.now(), note=note)
        row["status"] = "approved" if approved else "rejected"
        return row

    def mark_executed(self, approval_id: int) -> None:
        self.db.update("approvals", "id=?", (approval_id,), status="executed")

    def pending(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM approvals WHERE status='pending' ORDER BY id")
