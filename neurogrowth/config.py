from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("NG_DATA_DIR", "data")))
    secrets_dir: Path = field(default_factory=lambda: Path(_env("NG_DATA_DIR", "data")))
    mode: str = field(default_factory=lambda: _env("NG_MODE", "simulation"))
    dry_run: bool = field(default_factory=lambda: _env_bool("NG_DRY_RUN", True))
    llm_model: str = field(default_factory=lambda: _env("NG_LLM_MODEL", "gemini-3.8-flash"))
    llm_fast_model: str = field(default_factory=lambda: _env("NG_LLM_FAST_MODEL", "gemini-3.8-flash"))
    llm_enabled: bool = field(default_factory=lambda: _env_bool("NG_LLM_ENABLED", True))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("NG_LLM_TIMEOUT_S", "180")))
    llm_max_retries: int = field(default_factory=lambda: int(_env("NG_LLM_MAX_RETRIES", "3")))
    llm_allow_paid: bool = field(default_factory=lambda: _env_bool("NG_LLM_ALLOW_PAID", False))
    llm_free_models: list = field(default_factory=lambda: [m.strip() for m in _env(
        "NG_LLM_FREE_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()])
    llm_daily_budget_usd: float = field(default_factory=lambda: float(_env("NG_LLM_DAILY_BUDGET_USD", "0")))
    llm_min_interval_s: float = field(default_factory=lambda: float(_env("NG_LLM_MIN_INTERVAL_S", "4")))
    llm_thinking_level: str | None = field(default_factory=lambda: _env("NG_LLM_THINKING", "") or None)
    graph_api_version: str = field(default_factory=lambda: _env("NG_GRAPH_API_VERSION", "v26.0"))
    graph_host: str = field(default_factory=lambda: _env("NG_GRAPH_HOST", "https://graph.instagram.com"))
    brain_seed: int = field(default_factory=lambda: int(_env("NG_BRAIN_SEED", "7")))
    connectome_dir: Path = field(default_factory=lambda: Path(_env("NG_CONNECTOME_DIR", "data/connectome")))
    max_posts_per_day: int = field(default_factory=lambda: int(_env("NG_MAX_POSTS_PER_DAY", "3")))
    max_replies_per_hour: int = field(default_factory=lambda: int(_env("NG_MAX_REPLIES_PER_HOUR", "20")))
    tools_dir: Path = field(default_factory=lambda: Path(_env("NG_TOOLS_DIR", str(Path.home() / "neurogrowth-tools"))))
    media_enabled: str = field(default_factory=lambda: _env("NG_MEDIA", "auto"))
    comfy_url: str = field(default_factory=lambda: _env("NG_COMFY_URL", "http://127.0.0.1:8188"))
    comfy_checkpoint: str = field(default_factory=lambda: _env("NG_COMFY_CHECKPOINT", "sd_xl_base_1.0.safetensors"))
    comfy_steps: int = field(default_factory=lambda: int(_env("NG_COMFY_STEPS", "25")))
    gpu_min_free_mb: int = field(default_factory=lambda: int(_env("NG_GPU_MIN_FREE_MB", "5500")))
    tts_voice_tr: str = field(default_factory=lambda: _env("NG_TTS_VOICE_TR", "tr_TR-dfki-medium"))
    tts_voice_en: str = field(default_factory=lambda: _env("NG_TTS_VOICE_EN", "en_US-lessac-medium"))
    whisper_model: str = field(default_factory=lambda: _env("NG_WHISPER_MODEL", "small"))
    whisper_device: str = field(default_factory=lambda: _env("NG_WHISPER_DEVICE", "cpu"))
    public_hosting: str = field(default_factory=lambda: _env("NG_PUBLIC_HOSTING", "cloudflare"))
    share_port: int = field(default_factory=lambda: int(_env("NG_SHARE_PORT", "8788")))
    share_ttl_s: float = field(default_factory=lambda: float(_env("NG_SHARE_TTL_S", "3600")))
    graph_fb_host: str = field(default_factory=lambda: _env("NG_GRAPH_FB_HOST", "https://graph.facebook.com"))
    api_host: str = field(default_factory=lambda: _env("NG_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: int(_env("NG_API_PORT", "8787")))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "neurogrowth.db"

    @property
    def brain_path(self) -> Path:
        return self.data_dir / "brain_state.npz"

    @property
    def vault_path(self) -> Path:
        return self.secrets_dir / "vault.bin"

    @property
    def mode_file(self) -> Path:
        return self.secrets_dir / "mode.json"

    @property
    def backup_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def media_on(self) -> bool:
        return self.media_enabled == "on" or (self.media_enabled == "auto" and self.mode == "live")

    def for_mode(self, mode: str, dry_run: bool | None = None) -> "Settings":
        data_dir = self.secrets_dir / ("live" if mode == "live" else "sim")
        return replace(self, mode=mode, data_dir=data_dir, dry_run=self.dry_run if dry_run is None else dry_run)

    def persisted(self) -> "Settings":
        if "NG_MODE" in os.environ or not self.mode_file.exists():
            return self.for_mode(self.mode)
        saved = json.loads(self.mode_file.read_text(encoding="utf-8"))
        out = self.for_mode(saved.get("mode", "simulation"), saved.get("dry_run", True))
        if "NG_LLM_ENABLED" not in os.environ:
            out.llm_enabled = bool(saved.get("llm_enabled", out.llm_enabled))
        if "NG_LLM_MODEL" not in os.environ and saved.get("llm_model"):
            out.llm_model = saved["llm_model"]
        if "NG_LLM_FAST_MODEL" not in os.environ and saved.get("llm_fast_model"):
            out.llm_fast_model = saved["llm_fast_model"]
        return out

    def reset_simulation_data(self) -> None:
        if self.mode != "live" and self.data_dir.name == "sim":
            shutil.rmtree(self.data_dir, ignore_errors=True)

    def save_mode(self) -> None:
        self.secrets_dir.mkdir(parents=True, exist_ok=True)
        self.mode_file.write_text(json.dumps({"mode": self.mode, "dry_run": self.dry_run, "llm_enabled": self.llm_enabled,
                                                   "llm_model": self.llm_model, "llm_fast_model": self.llm_fast_model}), encoding="utf-8")

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
