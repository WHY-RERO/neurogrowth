import pytest

from neurogrowth.core.clock import SimClock
from neurogrowth.core.queue import TaskQueue
from neurogrowth.memory.vector import EpisodicMemory
from neurogrowth.security.vault import SecretVault, VaultError
from neurogrowth.storage.db import Database


def test_vault_roundtrip_and_encrypted_at_rest(tmp_path):
    v = SecretVault(tmp_path / "vault.bin")
    v.set("instagram_access_token", "IGAAsupersecrettoken123")
    assert SecretVault(tmp_path / "vault.bin").get("instagram_access_token") == "IGAAsupersecrettoken123"
    raw = (tmp_path / "vault.bin").read_bytes() + (tmp_path / "vault.key").read_bytes()
    assert b"supersecret" not in raw
    assert "supersecret" not in str(v.describe())


def test_vault_wrong_key_fails(tmp_path, monkeypatch):
    v = SecretVault(tmp_path / "vault.bin")
    v.set("a", "b")
    monkeypatch.setenv("NG_MASTER_KEY", "x" * 43 + "=")
    with pytest.raises(VaultError):
        SecretVault(tmp_path / "vault.bin").get("a")


def test_db_json_columns_kv_backup(tmp_path):
    db = Database(tmp_path / "t.db")
    pid = db.insert("posts", created_at=1.0, status="draft", media_type="REELS", topic="python",
                    plan_json={"a": [1, 2], "ç": "ş"})
    assert db.one("SELECT * FROM posts WHERE id=?", (pid,))["plan"] == {"a": [1, 2], "ç": "ş"}
    db.kv_set("x", {"y": 1})
    assert db.kv_get("x") == {"y": 1} and db.kv_get("missing", 5) == 5
    dest = db.backup(tmp_path / "b" / "copy.sqlite")
    assert Database(dest).scalar("SELECT COUNT(*) FROM posts") == 1


def test_memory_search_dedupe_promote_forget(tmp_path):
    db = Database(tmp_path / "m.db")
    mem = EpisodicMemory(db)
    mem.add("insight", "Kali Linux nmap reels performed very well", salience=0.9)
    mem.add("insight", "Kali Linux nmap reels performed very well!", salience=0.1)
    mem.add("insight", "Malware analysis carousel had poor reach", salience=0.1)
    hit = mem.search("nmap kali reels", k=1)[0]
    assert "nmap" in hit["text"]
    assert mem.deduplicate() == 1
    assert mem.promote(0.8) == 1
    assert len(mem.search("anything", k=10, long_term_only=True)) == 1
    assert mem.forget(older_than_s=-10, max_salience=0.5) == 1


def test_queue_retry_backoff_and_dead(tmp_path):
    clock = SimClock(0)
    q = TaskQueue(Database(tmp_path / "q.db"), clock)
    q.enqueue("a", "k", {"x": 1}, max_attempts=2)
    assert q.enqueue("a", "k", {"x": 1}, dedupe=True) is None
    t = q.due()[0]
    assert q.fail(t, RuntimeError("boom")) == "retry"
    assert q.due() == []
    clock.advance(61)
    t = q.due()[0]
    assert q.fail(t, RuntimeError("boom")) == "dead"
    assert q.counts() == {"dead": 1}


def test_queue_recovers_stuck(tmp_path):
    clock = SimClock(0)
    q = TaskQueue(Database(tmp_path / "q.db"), clock)
    q.enqueue("a", "k")
    q.due()
    clock.advance(7200)
    assert q.recover_stuck(3600) == 1 and len(q.due()) == 1
