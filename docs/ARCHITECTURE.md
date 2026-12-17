# Mimari

```
                 ┌──────────────── Sahip (web panel / OpenClaw sohbet kanalı) ───────────────┐
                 │  onaylar · raporlar · bildirimler                                           │
                 └───────────────▲──────────────────────────────▲─────────────────────────────┘
                                 │ FastAPI (127.0.0.1:8787)     │ REST API      
 ┌───────────────────────────────┴──────────────────────────────┴──────────────────────────────┐
 │ Orchestrator (yönetici ajan): sağlık kontrolü · zamanlama · görev dağıtımı · uyku döngüsü   │
 │        │ SQLite görev kuyruğu (yeniden deneme, geri çekilme, çökme kurtarma)                 │
 │  ┌─────┴─────┬───────────┬────────────┬─────────────┬──────────────┬──────────────┐          │
 │  Research    Growth      Content      Account       Analytics      Engagement               │
 │  trendler    adaylar+A/B Gemini/şablon yayın+limit  metrik→ödül    yorum sınıflama          │
 │  (CISA KEV,  strateji    kalite       onay kapısı   →beyin öğrenir spam gizleme             │
 │   RSS)       bandit      kontrolü     güvenlik      →strateji kredi yanıt / bildirim         │
 │                  │ rank()                                │ learn()                          │
 │            ┌─────▼───────────────────────────────────────▼─────┐                            │
 │            │ BRAIN                                              │                            │
 │            │ Encoder (49 PN) → KC (2000 veya FlyWire) → MBON    │                            │
 │            │ dopamin RPE · hızlı/yavaş bölmeler · yenilik bonusu │                            │
 │            │ RewardModel (bütünlük koruması, ağırlık meta-öğrenme)│                           │
 │            └────────────────────────────────────────────────────┘                            │
 │  Memory: yapısal tablolar · epizodik+vektör hafıza · uzun süreli içgörüler · anlık görüntüler│
 └─────────────────────────────────────────────────────────────────────────────────────────────┘
            │ InstagramPlatform arayüzü
   ┌────────┴─────────┐
   GraphClient (canlı, dry-run)   AudienceSimulator (çevrimdışı test/ön-eğitim)
```

## Veri akışı (bir gönderinin yaşam döngüsü)
1. **Growth** 4 stratejistten (explorer, exploiter, trend_chaser, mutator) ~48 aday plan alır.
   Stratejistlerin aday kotası geçmiş ödüllerine göre softmax ile dağıtılır.
2. **Brain** her adayı değerlendirir: `skor = V + yenilik_bonusu + gürültü`; en yüksek seçilir.
   Seçilen planın **aktif KC indeksleri** gönderiyle saklanır (ödül gecikmeli geldiği için "hafıza etiketi").
3. **Content** metni üretir (Gemini veya şablon), kalite kontrolünden geçirir.
4. **Account** limitleri ve onay politikasını kontrol eder, yayınlar; 24 sa / 7 gün / 30 gün metrik
   toplama ve yorum kontrol görevlerini kuyruğa koyar.
5. **Analytics** metrikleri toplar → **RewardModel** → `RPE = R − V_h` → dopamin kapılı plastisite.
   Hızlı bölmeler 24 saatlik, yavaş bölmeler 7/30 günlük ödülden öğrenir.
   `değer = 0.4·V_hızlı + 0.6·V_yavaş` → sistem uzun vadeli büyümeyi öncelikler.
6. **Uyku döngüsü** (günde bir): öncelikli tekrar oynatma, homeostaz, strateji çıkarımı, hafıza
   tekilleştirme/terfi/unutma, ödül ağırlığı meta-öğrenmesi, beyin anlık görüntüsü + DB yedeği.

## Ödül fonksiyonu
```
z_i  = clip( (log1p(k_i·oran_i) − medyan_i) / (1.4826·MAD_i), −3, 3 )   # hesabın kendi geçmişine göre
R_h  = (2/3) · Σ w_i z_i / Σ w_i                                        # o ufukta mevcut bileşenler
RPE  = R_h − V_h(KC etiketi)
```
Bileşenler ve başlangıç ağırlıkları: follows .30, shares .18, saves .15, watch .15, retention .15
(uzun ufuk), comments .08 (spam hariç), reach .08, likes .03.
**Meta-öğrenme:** ≥20 gönderide 24 saatlik z-skorlarından 30 günlük sonucu tahmin eden negatif
olmayan ağırlıklar fit edilir, %30 harmanlanır, her ağırlığın tabanı 0.02.
**Bütünlük:** takip/erişim > %15 veya taban çizgisinin 8 katı (takip>20) → `follow_spike`;
beğeni > erişim; yorumların >%50'si spam → hiçbiri pozitif ödül üretemez (R ≤ 0).

## Güvenlik ve onay politikası (`core/approvals.py`)
| Eylem | Risk | Davranış |
|---|---|---|
| Spam/toksik yorum gizleme | auto | Geri alınabilir, loglanır |
| Yorum yanıtı | auto | Saatlik limit, yasa dışı istekleri reddetme şablonu |
| Gönderi yayınlama | medium | **Canlı modda onay gerekir** (autopublish kapalı varsayılan) |
| Profil güncelleme | high | API desteklemiyor → elle yapılması için öneri |
| İş birliği talebi | notify | Sahibe bildirilir |
| Silme, güvenlik, token, kod dağıtımı | critical | Her zaman sahip |

Sırlar Fernet ile şifreli kasada; ana anahtar Windows DPAPI ile kullanıcıya bağlı. Panel varsayılan
olarak yalnızca localhost'ta; `NG_DASHBOARD_TOKEN` ile başlık doğrulaması.

## Yapay zekâ katmanı (Google Gemini)
Tüm çağrılar `neurogrowth/llm/provider.py` üzerinden geçer: model seçimi, zaman aşımı, SDK düzeyinde
yeniden deneme (408/429/5xx), günlük harcama sınırı ve `llm_calls` tablosuna kayıt (ajan, amaç, model,
token, tahmini maliyet, hata, ilgili gönderi). Ajanlara göre kullanım:

| Ajan | Gemini ile yaptığı | Gemini yoksa |
|---|---|---|
| Yönetici | Günlük özet (brifing) | Özet atlanır |
| Araştırma | Başlıklardan en fazla 3 içerik fırsatı | Yalnızca anahtar kelime trend puanı |
| Kitle büyütme | "gemini" strateji üreticisi planları; A/B yorumu | Diğer 4 strateji üreticisi |
| İçerik | Senaryo, açıklama, hashtag | Şablon metin |
| Etkileşim | Soru yanıtları (hızlı model) | Şablon yanıt |
| Veri analizi | 7 günlük sonucun yorumu → uzun süreli hafıza | Yalnızca sayısal ödül |
| Hesap yönetimi | Haftalık biyografi önerisi (onaya düşer) | Öneri yok |

Gemini'nin önerileri beyni atlatamaz: önerilen planlar diğer adaylarla aynı sıralamadan geçer ve
"gemini" strateji üreticisine gerçek ödüle göre kredi verilir. Panelin Yapay zekâ sayfası Gemini'nin
önerdiği/yazdığı gönderilerin ortalama ödülünü diğerleriyle karşılaştırır.

## Güvenilirlik
Kalıcı görev kuyruğu (1-4-16 dk geri çekilme, maksimum deneme sonrası `dead`), çökme sonrası
`running` görevlerin kurtarılması, ajan kalp atışı / bayat tespiti / hata oranı alarmı, motor
döngüsü istisnaları yutup panelde gösterir, günlük DB yedeği (14 adet), beyin anlık görüntüleri
(20 adet) ve `brain rollback`.

## Kendi kodunu değiştirme — planlanan tasarım
Sistem kendi kodunu **değiştirmez**. Planlanan güvenli yol: öneri → ayrı git dalı/worktree →
tam test paketi + simülasyon regresyonu (öğrenme metriği düşmemeli) → `deploy_code_change`
(critical) onayı → etiketli sürüm, tek komutla geri alma.
