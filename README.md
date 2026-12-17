<div align="center">

# 🧠 NEUROGROWTH

### Connectome Esintili Yapay Beyin ile Instagram Büyüme Sistemi

Meyve sineği (*Drosophila*) mantar gövdesi devresinden esinlenen öğrenme modeli, **dopamin benzeri ödül** ve **çoklu ajan** mimarisiyle
siber güvenlik temalı bir Instagram hesabında neyin paylaşılacağına karar verir ve gerçek sonuçlardan öğrenir.

![Python](https://img.shields.io/badge/Python_3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

![Durum](https://img.shields.io/badge/durum-araştırma_prototipi-orange?style=flat-square)
![Test](https://img.shields.io/badge/test-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/lisans-MIT-green?style=flat-square)

</div>

> [!NOTE]
> Araştırma prototipidir. Çevrimdışı simülasyonda uçtan uca çalışır ve test edilmiştir. Canlı Instagram bağlantısı hazırdır, ancak gönderiler her zaman tek tek hesap sahibinin onayıyla yayınlanır.

---

## ✨ Özellikler

| | |
|---|---|
| 🧠 **Yapay beyin** | Encoder → Kenyon hücreleri → MBON devresi, dopamin ödül tahmin hatası, hızlı/yavaş öğrenme bölmeleri, uyku döngüsünde pekiştirme |
| 🪰 **Gerçek connectome** | FlyWire v783 verisinden beyin alt devresi kurma (CC-BY 4.0) |
| 👥 **Yedi ajan** | Yönetici, araştırma, kitle büyütme, içerik, hesap yönetimi, veri analizi, etkileşim |
| ✨ **Gemini entegrasyonu** | Günlük harcama sınırı, yeniden deneme, anahtar yoksa şablonlara otomatik geçiş |
| 🔐 **Güvenlik** | Sırlar Fernet + Windows DPAPI ile şifreli kasada; panel token'ı; onay kapısı |
| 🛟 **Güvenilirlik** | Kalıcı görev kuyruğu, çökme kurtarma, günlük yedek, beyin anlık görüntüleri ve geri alma |
| 📊 **Web paneli** | Durum, onaylar, beyin, ajanlar, yapay zekâ kullanımı ve hesap kurulumu |

## 🚀 Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,connectome]"
pytest -q
```

## 📖 Kullanım

Sentetik kitleyle çevrimdışı alıştırma:

```powershell
neurogrowth simulate --days 60
```

Paneli başlatma (**http://127.0.0.1:8787**):

```powershell
neurogrowth serve --autostart --tick 1
```

Windows'ta `NeuroGrowth.cmd` dosyası paneli doğrudan açar.

### Çalışma Modları

| Mod | Ne yapar | Veri klasörü |
|---|---|---|
| 🎮 Alıştırma | Sahte kitle; her başlatmada sıfırlanır | `data/sim` |
| 👀 Gerçek hesap, yalnızca okuma | Gönderi, istatistik ve yorumları okur, öğrenir, öneri hazırlar | `data/live` |
| 📢 Gerçek hesap, yayın açık | Yorum yanıtlar, spamı gizler; gönderiler onayla yayınlanır | `data/live` |

### Gemini

```powershell
neurogrowth secrets set gemini_api_key
neurogrowth llm status
neurogrowth llm test --agents
```

API anahtarı şifreli kasaya yazılır. Diğer ayarlar ortam değişkenleriyle verilir; tam liste için [.env.example](.env.example) dosyasına bakın.

### Gerçek Connectome

FlyWire v783 verisini (~880 MB) indirip beyni yeniden kurar:

```powershell
python scripts/fetch_connectome.py
neurogrowth brain rebuild
neurogrowth brain status
```

## 📁 Proje Yapısı

```
├── neurogrowth/
│   ├── brain/        encoder, circuit, connectome, mushroom_body, reward, consolidation
│   ├── agents/       orchestrator, research, growth, content, account, analytics, engagement
│   ├── instagram/    graph_client (canlı) ve simulator (çevrimdışı)
│   ├── llm/          Gemini sağlayıcısı, fiyatlandırma, kendi kendine test
│   ├── media/        görsel, video ve ses üretimi
│   ├── memory/       epizodik ve vektör hafıza
│   ├── core/         runtime, görev kuyruğu, onaylar, simülasyon
│   ├── security/     şifreli kasa (Fernet + DPAPI)
│   ├── storage/      SQLite şeması
│   └── api/          FastAPI ve web paneli
├── scripts/          connectome indirme
├── tests/            pytest testleri
└── docs/             mimari belgesi
```

Mimari ayrıntıları: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 📚 Veri Kaynağı

FlyWire connectome verisi: Dorkenwald et al. 2024; Schlegel et al. 2024, *Nature*. CC-BY 4.0.

## 📄 Lisans

[MIT](LICENSE) lisansı ile dağıtılmaktadır.

---

<div align="center">

**RERO** · Diyarbakır, Türkiye

[![GitHub](https://img.shields.io/badge/GitHub-WHY--RERO-181717?style=flat-square&logo=github)](https://github.com/WHY-RERO)
[![Web](https://img.shields.io/badge/Web-why--reronuzzz.com-0A66C2?style=flat-square&logo=googlechrome&logoColor=white)](https://why-reronuzzz.com)

</div>
