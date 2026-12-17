from __future__ import annotations

import argparse
import getpass
import json
import shutil
import sys
import time

from .config import Settings


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def cmd_simulate(a, s: Settings) -> None:
    from .core.simulate import run_simulation
    s = s.for_mode("simulation")
    s.reset_simulation_data()
    r = run_simulation(s, days=a.days, posts_per_day=a.posts_per_day, seed=a.seed, fraud_rate=a.fraud,
                       prefer_connectome=not a.synthetic, progress=True)
    r.pop("agents")
    _print(r)


def cmd_serve(a, s: Settings) -> None:
    import uvicorn

    from .api.server import Engine, create_app
    from .core.runtime import Runtime
    s = s.persisted()
    s.reset_simulation_data()
    rt = Runtime.build(s)
    if s.mode != "live":
        rt.db.kv_set("posts_per_day", a.posts_per_day)
    engine = Engine(rt, tick_interval_s=a.tick, sim_step_s=a.sim_step)
    if a.autostart:
        engine.start()
    print(f"NEUROGROWTH panel: http://{s.api_host}:{s.api_port}  (mode={s.mode}, dry_run={s.dry_run})")
    uvicorn.run(create_app(engine), host=s.api_host, port=s.api_port, log_level="warning")


def cmd_secrets(a, s: Settings) -> None:
    from .security.vault import SecretVault
    s.ensure_dirs()
    v = SecretVault(s.vault_path)
    if a.action == "set":
        value = getpass.getpass(f"{a.name} değeri (görünmez): ")
        if not value:
            sys.exit("boş değer, iptal edildi")
        v.set(a.name, value)
        print(f"{a.name} şifreli kasaya kaydedildi.")
    elif a.action == "delete":
        v.delete(a.name)
    else:
        _print(v.describe())


def cmd_brain(a, s: Settings) -> None:
    from .brain.brain import Brain
    from .storage.db import Database
    s = s.persisted()
    s.ensure_dirs()
    db = Database(s.db_path)
    if a.action == "rebuild":
        if s.brain_path.exists():
            archive = s.data_dir / "brain_snapshots" / f"brain_{time.strftime('%Y%m%d_%H%M%S')}_pre_rebuild.npz"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(s.brain_path, archive)
            print(f"eski beyin arşivlendi: {archive.name}")
        if db.scalar("SELECT COUNT(*) FROM posts") and not a.force:
            sys.exit("Var olan gönderiler eski beynin KC etiketlerini kullanıyor. Yeni veri dizini kullanın veya --force verin.")
    brain = Brain.load_or_create(s, db, prefer_connectome=not a.synthetic)
    if a.action == "rollback":
        brain.rollback(a.name)
    if a.action == "snapshots":
        _print(brain.list_snapshots())
    else:
        _print(brain.status())


def cmd_llm(a, s: Settings) -> None:
    from .llm.provider import LLMUnavailable, make_llm
    from .security.vault import SecretVault
    s = s.persisted()
    key = SecretVault(s.vault_path).get("gemini_api_key")
    if a.action == "status":
        llm = make_llm(s, key)
        _print({"provider": "gemini", "active": getattr(llm, "provider", "none") != "none",
                "reason": getattr(llm, "reason", None), "key_in_vault": bool(key), "model": s.llm_model,
                "fast_model": s.llm_fast_model, "daily_budget_usd": s.llm_daily_budget_usd})
        return
    if a.agents:
        from .llm.selftest import run_agent_selftest
        result = run_agent_selftest(s)
        _print(result)
        sys.exit(0 if result["ok"] else 1)
    llm = make_llm(s, key)
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}, "message": {"type": "string"}},
              "required": ["ok", "message"], "additionalProperties": False}
    try:
        out = llm.json("Kısa yanıt ver.", "Bağlantı testi: ok=true ve message='tamam' döndür.", schema,
                       max_tokens=200, agent="manager", purpose="connection_test")
    except LLMUnavailable as exc:
        sys.exit(f"Gemini bağlantısı başarısız: {exc}")
    _print({"ok": out.get("ok"), "message": out.get("message"), "model": s.llm_model})


def cmd_check_live(a, s: Settings) -> None:
    from .instagram.graph_client import GraphClient
    from .security.vault import SecretVault
    v = SecretVault(s.vault_path)
    token, uid = v.get("instagram_access_token"), v.get("instagram_user_id")
    if not token or not uid:
        sys.exit("Önce: neurogrowth secrets set instagram_access_token / instagram_user_id")
    c = GraphClient(token, uid, s.graph_api_version, s.graph_host, dry_run=True)
    prof = c.profile()
    _print({"username": prof.get("username"), "followers": prof.get("followers_count"),
            "media_count": prof.get("media_count"), "publishing_limit": c.publishing_limit()})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="neurogrowth")
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("simulate")
    sp.add_argument("--days", type=int, default=60)
    sp.add_argument("--posts-per-day", type=int, default=1)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--fraud", type=float, default=0.05)
    sp.add_argument("--synthetic", action="store_true", help="ignore FlyWire data even if present")
    sv = sub.add_parser("serve")
    sv.add_argument("--autostart", action="store_true")
    sv.add_argument("--tick", type=float, default=60.0, help="seconds between orchestrator ticks")
    sv.add_argument("--sim-step", type=float, default=3600.0, help="simulated seconds per tick (simulation mode)")
    sv.add_argument("--posts-per-day", type=int, default=1)
    se = sub.add_parser("secrets")
    se.add_argument("action", choices=["set", "list", "delete"])
    se.add_argument("name", nargs="?")
    br = sub.add_parser("brain")
    br.add_argument("action", choices=["status", "snapshots", "rollback", "rebuild"])
    br.add_argument("name", nargs="?")
    br.add_argument("--synthetic", action="store_true")
    br.add_argument("--force", action="store_true")
    sub.add_parser("check-live")
    lm = sub.add_parser("llm")
    lm.add_argument("action", choices=["status", "test"])
    lm.add_argument("--agents", action="store_true", help="run every agent's Gemini call once (costs a few API calls)")
    a = p.parse_args(argv)
    s = Settings()
    {"simulate": cmd_simulate, "serve": cmd_serve, "secrets": cmd_secrets, "brain": cmd_brain,
     "check-live": cmd_check_live, "llm": cmd_llm}[a.cmd](a, s)


if __name__ == "__main__":
    main()
