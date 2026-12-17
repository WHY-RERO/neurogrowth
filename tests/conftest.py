import pytest

from neurogrowth.config import Settings
from neurogrowth.core.clock import SimClock
from neurogrowth.core.runtime import Runtime
from neurogrowth.instagram.simulator import AudienceSimulator


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.delenv("NG_MASTER_KEY", raising=False)
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.secrets_dir = tmp_path / "data"
    s.connectome_dir = tmp_path / "no_connectome"
    s.mode = "simulation"
    s.llm_enabled = False
    return s


@pytest.fixture
def rt(settings):
    clock = SimClock(1_767_225_600.0)
    sim = AudienceSimulator(clock, seed=3)
    runtime = Runtime.build(settings, clock=clock, platform=sim, prefer_connectome=False, autopublish=True)
    yield runtime
    runtime.db.close()
