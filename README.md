<div align="center">

# 🧠 NEUROGROWTH

### Connectome-Inspired Artificial Brain for Instagram Growth

A learning model inspired by the fruit fly (*Drosophila*) mushroom body circuit, combined with a **dopamine-like reward** signal and a **multi-agent** architecture,
decides what to post on a cybersecurity-themed Instagram account and learns from real results.

![Python](https://img.shields.io/badge/Python_3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

![Status](https://img.shields.io/badge/status-research_prototype-orange?style=flat-square)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

</div>

> [!NOTE]
> This is a research prototype. It runs end to end and is tested in offline simulation. The live Instagram connection is ready, but every post is published only after individual approval by the account owner.

---

## ✨ Features

| | |
|---|---|
| 🧠 **Artificial brain** | Encoder → Kenyon cells → MBON circuit, dopamine reward prediction error, fast/slow learning compartments, consolidation during sleep cycles |
| 🪰 **Real connectome** | Builds a brain sub-circuit from FlyWire v783 data (CC-BY 4.0) |
| 👥 **Seven agents** | Orchestrator, research, growth, content, account management, analytics, engagement |
| ✨ **Gemini integration** | Daily spending cap, retries, automatic fallback to templates when no key is set |
| 🔐 **Security** | Secrets stored in an encrypted vault (Fernet + Windows DPAPI); panel token; approval gate |
| 🛟 **Reliability** | Persistent task queue, crash recovery, daily backups, brain snapshots and rollback |
| 📊 **Web dashboard** | Status, approvals, brain, agents, AI usage and account setup |

## 🚀 Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,connectome]"
pytest -q
```

## 📖 Usage

Offline practice with a synthetic audience:

```powershell
neurogrowth simulate --days 60
```

Start the dashboard (**http://127.0.0.1:8787**):

```powershell
neurogrowth serve --autostart --tick 1
```

On Windows, `NeuroGrowth.cmd` opens the dashboard directly.

### Operating Modes

| Mode | What it does | Data folder |
|---|---|---|
| 🎮 Practice | Synthetic audience; resets on every start | `data/sim` |
| 👀 Live account, read-only | Reads posts, insights and comments, learns and prepares suggestions | `data/live` |
| 📢 Live account, publishing on | Replies to comments, hides spam; posts are published after approval | `data/live` |

### Gemini

```powershell
neurogrowth secrets set gemini_api_key
neurogrowth llm status
neurogrowth llm test --agents
```

The API key is written to the encrypted vault. Other settings are provided via environment variables; see [.env.example](.env.example) for the full list.

### Real Connectome

Downloads FlyWire v783 data (~880 MB) and rebuilds the brain:

```powershell
python scripts/fetch_connectome.py
neurogrowth brain rebuild
neurogrowth brain status
```

## 📁 Project Structure

```
├── neurogrowth/
│   ├── brain/        encoder, circuit, connectome, mushroom_body, reward, consolidation
│   ├── agents/       orchestrator, research, growth, content, account, analytics, engagement
│   ├── instagram/    graph_client (live) and simulator (offline)
│   ├── llm/          Gemini provider, pricing, self-test
│   ├── media/        image, video and audio generation
│   ├── memory/       episodic and vector memory
│   ├── core/         runtime, task queue, approvals, simulation
│   ├── security/     encrypted vault (Fernet + DPAPI)
│   ├── storage/      SQLite schema
│   └── api/          FastAPI and web dashboard
├── scripts/          connectome download
├── tests/            pytest suite
└── docs/             architecture document
```

Architecture details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 📚 Data Source

FlyWire connectome data: Dorkenwald et al. 2024; Schlegel et al. 2024, *Nature*. CC-BY 4.0.

## 📄 License

Distributed under the [MIT](LICENSE) License.

---

<div align="center">

**RERO** · Diyarbakır, Türkiye

[![GitHub](https://img.shields.io/badge/GitHub-WHY--RERO-181717?style=flat-square&logo=github)](https://github.com/WHY-RERO)
[![Web](https://img.shields.io/badge/Web-why--reronuzzz.com-0A66C2?style=flat-square&logo=googlechrome&logoColor=white)](https://why-reronuzzz.com)

</div>
