# NEUROGROWTH

Siber güvenlik temalı bir Instagram hesabını büyütmek için tasarlanmış **connectome esintili yapay beyin + dopamin benzeri ödül + çoklu ajan** sistemi. Meyve sineği (*Drosophila*) mantar gövdesi devresinden esinlenen öğrenme modeli, neyin paylaşılacağına karar verir ve gerçek sonuçlardan öğrenir.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-panel-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-LLM-4285F4?logo=google&logoColor=white)
![Status](https://img.shields.io/badge/durum-araştırma%20prototipi-orange)

> Araştırma prototipidir. Çevrimdışı simülasyonda uçtan uca çalışır ve test edilmiştir; canlı Instagram bağlantısı hazırdır ancak gönderiler her zaman tek tek sahibin onayıyla yayınlanır.

## Özellikler

- **Yapay beyin:** Encoder → Kenyon hücreleri → MBON devresi, dopamin ödül tahmin hatası, hızlı/yavaş öğrenme bölmeleri, uyku döngüsünde pekiştirme
- **Gerçek connectome desteği:** FlyWire v783 verisinden beyin alt devresi kurma (CC-BY 4.0)
- **Yedi ajan:** yönetici, araştırma, kitle büyütme, içerik, hesap yönetimi, veri analizi, etkileşim
- **Gemini entegrasyonu:** günlük harcama sınırı, yeniden deneme, anahtar yoksa şablonlara otomatik geçiş
- **Güvenlik:** sırlar Fernet + Windows DPAPI ile şifreli kasada; panel token'ı; onay kapısı
- **Güvenilirlik:** kalıcı görev kuyruğu, çökme kurtarma, günlük veritabanı yedeği, beyin anlık görüntüleri ve geri alma
- **Web paneli:** durum, onaylar, beyin, ajanlar, yapay zekâ kullanımı ve hesap kurulumu

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,connectome]"
pytest -q
```

## Kullanım

```powershell
neurogrowth simulate --days 60          # çevrimdışı alıştırma (sentetik kitle)
neurogrowth serve --autostart --tick 1  # panel: http://127.0.0.1:8787
```

Windows'ta `NeuroGrowth.cmd` dosyası paneli doğrudan açar.

### Çalışma modları

| Mod | Ne yapar | Veri klasörü |
|---|---|---|
| Alıştırma | Sahte kitle; her başlatmada sıfırlanır | `data/sim` |
| Gerçek hesap — yalnızca okuma | Gönderi, istatistik ve yorumları okur, öğrenir, öneri hazırlar | `data/live` |
| Gerçek hesap — yayın açık | Yorum yanıtlar, spamı gizler; gönderiler onayla yayınlanır | `data/live` |

### Gemini

```powershell
neurogrowth secrets set gemini_api_key   # şifreli kasaya yazılır
neurogrowth llm status
neurogrowth llm test --agents
```

Ayarlar ortam değişkenleriyle verilir; tam liste için [.env.example](.env.example) dosyasına bakın.

### Gerçek connectome

```powershell
python scripts/fetch_connectome.py   # FlyWire v783 (~880 MB)
neurogrowth brain rebuild
neurogrowth brain status
```

## Proje yapısı

```
neurogrowth/
  brain/        encoder, circuit, connectome, mushroom_body, reward, consolidation
  agents/       orchestrator, research, growth, content, account, analytics, engagement
  instagram/    graph_client (canlı) ve simulator (çevrimdışı)
  llm/          Gemini sağlayıcısı, fiyatlandırma, kendi kendine test
  media/        görsel, video ve ses üretimi
  memory/       epizodik ve vektör hafıza
  core/         runtime, görev kuyruğu, onaylar, simülasyon
  security/     şifreli kasa (Fernet + DPAPI)
  storage/      SQLite şeması
  api/          FastAPI ve web paneli
scripts/        connectome indirme
tests/          pytest testleri
docs/           mimari belgesi
```

Mimari ayrıntıları: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Veri kaynağı

FlyWire connectome verisi — Dorkenwald et al. 2024; Schlegel et al. 2024, *Nature* — CC-BY 4.0.

## Geliştirici

**RERO** · Diyarbakır, Türkiye
GitHub: [@WHY-RERO](https://github.com/WHY-RERO) · Web: [why-reronuzzz.com](https://why-reronuzzz.com)
