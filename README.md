# NYSE Ertesi Gün Fiyat Yönü Tahmini — FET312 Derin Öğrenme Final Projesi

**Soru:** 373 kaynak hissede önceden eğitilmiş bir LSTM, 94 hedef hissede sıfırdan eğitilen aynı LSTM'den daha yüksek Macro-F1 sağlar mı?

Ekip: Mohamed Alhamid (23040301128), Ebrar Çapar (23040301113) · Dersin öğretim üyesi: Dr. Yıldız Karadayı

> Akademik bir model karşılaştırmasıdır; sonuçlar yatırım tavsiyesi değildir.

**Sunum videosu:** https://youtu.be/KNEoxMh-C-E

## Modeller

| Rol | Model |
|---|---|
| Taban çizgisi | Çoğunluk sınıfı, lojistik regresyon (30×15 = 450 öznitelik) |
| A | Hedef hisselerde sıfırdan eğitilen 2 katmanlı LSTM |
| B1 | Kaynak hisselerde ön eğitilmiş LSTM, omurga donuk, yalnızca yeni baş eğitilir |
| B2 | B1'den başlar; son LSTM katmanı + LayerNorm + baş açık (kısmi ince ayar) |
| B3 | B1'den başlar; tüm katmanlar açık (tam ince ayar, ilk katman için daha düşük öğrenme oranı) |
| Ek | GRU, 1D-CNN, TCN (yardımcı mimari karşılaştırmaları) |

En iyi A ve en iyi B, **test kümesine bakılmadan, doğrulama Macro-F1** ile seçilir (`results/model_selection.json`).

## Dosyalar ve çalıştırma sırası

Notebook'lar **1 → 2 → 3 → 4** sırasıyla, baştan sona çalıştırılır (Google Colab'da Drive bağlı `NYSE_DL_Project` klasörüyle ya da yerelde aynı klasör yapısıyla).
Önce `pip install -r requirements.txt`. Veri, Kaggle `dgawlik/nyse` veri setinden `kagglehub` ile indirilir.

| # | Dosya | İş |
|---|---|---|
| 1 | `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_1.ipynb` | Veri hazırlama, EDA, ölçekleme, sekans indeksleri, bütünlük denetimi (10 kontrol) |
| 2 | `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_2.ipynb` | Çoğunluk sınıfı, LSTM rastgele araması (8 deneme), A modeli, GRU, A için adım adım büyütme (ablation) |
| 3 | `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_3.ipynb` | Lojistik regresyon, 1D-CNN, TCN, kaynak ön eğitimi, B1, B2, **B3** |
| 4 | `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_4.ipynb` | Doğrulamayla en iyi A/B seçimi, tek seferlik test, **birleşik karşılaştırma tablosu**, bootstrap güven aralıkları, hata analizi |

Klasörler: `artifacts/` (ölçekleyici, indeksler, yapılandırmalar), `models/` (checkpoint'ler), `results/` (CSV/JSON), `figures/` (grafikler).

## Önemli çıktılar

- `results/final_comparison_table.csv` / `.md` — taban çizgisi, A, B1, B2, B3 için tek tablo (parametre, dondurulan katmanlar, dönem sayısı, süre, doğrulama Macro-F1, test ölçütleri ortalama ± SS; en iyi değerler ★)
- `results/final_test_seed_results.csv`, `results/final_test_summary.csv` — tüm modellerin test sonuçları (kullanılan karar eşiği dahil)
- `results/test_bootstrap_ci.csv` — test Macro-F1 için %95 bootstrap güven aralıkları ve A, B, lojistik regresyon farkları
- `results/model_selection.json` — doğrulamayla seçilen en iyi A ve B
- `results/transfer_learning_conclusion.json` — aktarım öğrenmesi yanıtı (tohum bazlı farklar ve lojistik regresyon taban çizgisi karşılaştırması dahil)
- `results/lstm_hyperparameter_search.csv` — rastgele arama (8 deneme)
- `results/a_model_ablation.csv` — A için adım adım büyütme (1 katman → derinlik → dropout → weight decay → genişlik; tek tohum, yalnızca doğrulama)
- `results/error_analysis_by_{class,volatility,confidence,symbol}.csv`, `figures/figure_17_*` (A ve B1 için hisse bazlı), `figures/figure_18_error_analysis_slices.png` — hata analizi (yalnızca raporlama)
- `results/learning_curve_gap_summary.csv` — eğitim–doğrulama kaybı farkı (aşırı öğrenme göstergesi)
- `results/data_integrity_audit.csv` — veri bütünlüğü kontrolleri
- `figures/*_history.png` — A, B1, B2, B3 öğrenme eğrileri (her tohum)
- `figures/figure_confusion_matrices_report.png` — rapordaki Şekil 3 (`figure_16` ile aynı sayılar, okunurluğu artırılmış çizim)
- `figures/figure_learning_curves_report.png` — rapordaki Şekil 2 (A, B1, B2, B3 kayıp ve Macro-F1 eğrileri; `results/*_history.csv` dosyalarından rapor için çizildi)

## Protokol

- Aynı kaydedilmiş zamansal bölme: eğitim 2010–2014, doğrulama 2015, test 2016 (hedef tarihine göre).
- Normalizasyon ve kırpma sınırları yalnızca eğitim satırlarından; veri artırma kullanılmadı.
- Hisse ayrımı: 373 kaynak / 94 hedef hisse `artifacts/symbol_split.json` dosyasından okunur. Bu dosya silinirse NB1 yeni bir ayrım üretir ve sonuçlar rapordakinden farklı olur.
- Tohumlar: 42, 123, 2026 (her modelden önce `set_global_seed`); sonuçlar ortalama ± standart sapma.
- **Eşit bütçe:** A, GRU, 1D-CNN, TCN, B1, B2 ve B3'ün hedef eğitimi aynı kuralla yapılır: en fazla 15 epoch, sabır 3, doğrulama kaybıyla erken durdurma, aynı weight decay (1e-4). Kaynak ön eğitim 8 epoch / sabır 2.
- **Seçim ölçütü:** erken durdurma ve checkpoint seçimi doğrulama **kaybı** ile yapılır. Karar eşiği (0,40–0,60) yalnızca doğrulamada Macro-F1'e göre ayarlanır, test sabit eşikle değerlendirilir. A yapılandırması 8 rastgele denemeden doğrulama kaybına göre, en iyi B senaryosu doğrulama Macro-F1'ine göre seçilir.
- B1'de dondurulmuş omurga eğitim sırasında da `eval()` modunda tutulur. Değerlendirmede `model.eval()` ve `torch.no_grad()` kullanılır; test kümesi yalnızca 4. notebook'ta açılır.
- Lojistik regresyon `max_iter=300` ile eğitildi ve scikit-learn yakınsama uyarısı verdi; sonuçlar bu ayarla raporlanmıştır.
- Lojistik regresyon deterministiktir: 3 "tohum" özdeş, SS = 0 bir kararlılık kanıtı değildir.
- Test için 1000 örneklemli eşleştirilmiş bootstrap güven aralığı raporlanır (örnekler hisseler ve günler arasında ilişkili olduğundan aralıklar iyimser olabilir).

## Sonuç özeti

| Model | Test Macro-F1 (ort. ± SS) | Test ROC-AUC |
|---|---|---|
| Çoğunluk sınıfı | 0,3446 | 0,5000 |
| Lojistik regresyon | **0,5095** | **0,5135** |
| A (sıfırdan LSTM) | 0,4912 ± 0,0031 | 0,5002 ± 0,0021 |
| B1 (donuk omurga, doğrulamada seçilen B) | 0,4936 ± 0,0047 | 0,5024 ± 0,0021 |
| B2 (kısmi ince ayar) | 0,4894 ± 0,0033 | 0,4996 ± 0,0013 |
| B3 (tam ince ayar) | 0,4942 ± 0,0018 | 0,5009 ± 0,0017 |

Aktarım öğrenmesi **tutarlı yönde ama pratikte anlamsız** bir iyileşme sağladı: doğrulamada seçilen B1, A'yı üç tohumun üçünde de geçti, ancak fark yalnızca +0,0024'tür ve %95 bootstrap güven aralığı 0'ı içerir ([−0,0006; +0,0054]). B2 − A negatiftir (öneri ölçütü desteklenmedi). Hem A hem tüm B senaryoları lojistik regresyonun anlamlı biçimde altındadır (A − LR = −0,0183, GA [−0,0266; −0,0109]) ve test ROC-AUC ≈ 0,50 olduğundan sinyal çok zayıftır. `transfer_learning_conclusion.json` içindeki otomatik "desteklendi" ifadesi yalnızca yön tutarlılığını ölçer. Sonuçlar yatırım tavsiyesi değildir.

## Çalıştırma ortamı notları

- Son koşuda **dört notebook'un tamamı** (NB1 dahil; veri ham Kaggle dosyasından yeniden üretilerek) yerel JupyterLab'de, Anaconda ortamında ve **CPU'da** 1 → 2 → 3 → 4 sırasıyla baştan sona hatasız çalıştırıldı: Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0. Kayıtlı tüm çıktılar ve `results/` dosyaları bu koşuya aittir. Colab'da ayrıca çalıştırılmadı.
- Her notebook'un başında bir kurulum hücresi vardır (NB1: `pip install kagglehub`; NB2–4: `pip install -r requirements.txt`, dosya Drive'daki `NYSE_DL_Project` klasöründe olmalıdır). Colab'da torch, numpy, pandas, scikit-learn, scipy, matplotlib, joblib ve tabulate zaten hazır gelir.
- Notebook'lar `/content/drive/MyDrive/NYSE_DL_Project` yolunu kullanır (`drive.mount` ilk hücrede).
- Tüm değerlendirmelerde `model.eval()` ve `torch.no_grad()` kullanılır (NB2 ve NB3'teki eğitim sırasındaki doğrulama geçişleri dahil).
- NB1 Cell 20 (nihai bütünlük kontrolleri) son koşuda yeniden çalıştı; 10 kontrolün hepsi True (`results/data_integrity_audit.csv`).

## Notlar

- Modellerin yeniden eğitimi tek bir oturumda, GPU olmadan (CPU) yapılmıştır; bu yüzden süreler birbirleriyle karşılaştırılabilir. `artifacts/environment_info.json` veri hazırlama ortamını, `requirements.txt` yeniden eğitimde kullanılan sürümleri gösterir.
- Notebook'lar yerel koşuda `NUM_WORKERS` ortam değişkeniyle (varsayılan 2) DataLoader işçi sayısını ayarlayabilir.
- 2.–4. notebook'lar 1. notebook'un ürettiği `artifacts/` çıktılarından çalışır; son koşuda bu çıktılar da yeniden üretildi.
- Rapor: `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_ProjectReport.pdf`
- Sunum: `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_Presentation.pptx`
- Sunum videosu: `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_Presentation.mp4` ve https://youtu.be/KNEoxMh-C-E
- Veri seti: `data/` klasörü. Kaynak: D. Gawlik, New York Stock Exchange, Kaggle `dgawlik/nyse` (sürüm 3, CC0); kullanılan dosya `prices-split-adjusted.csv`. 1. notebook aynı veriyi `kagglehub` ile kendisi de indirir.


## Dosya adlandırma
Bütün teslim dosyaları aynı kalıbı kullanır: `MohamedAlhamid_23040301128_EbrarCapar_23040301113_FinSight_AI_FET312_<numara veya tür>`. Grup adı FinSight AI'dır. 1. ve 2. not defteri Mohamed Alhamid'in, 3. ve 4. not defteri Ebrar Çapar'ın sorumluluğundadır (Proje Önerisi, "Planlanan sorumluluklar").

## Proje Önerisi ile uyum ve sapmalar
| Konu | Öneride | Uygulamada |
|---|---|---|
| A gizli birim sayısı | 64 | 32/64/128 birimli 8 rastgele ayar denendi; doğrulama kaybına göre 128 birimli, 2 katmanlı ayar (dropout 0,2, öğrenme oranı 2e-4; 206 721 parametre) seçildi |
| Epoch sınırı / sabır | en fazla 20 / 4 | Hedef eğitimlerinde ortak 15 / 3; ayar araması 6 / 2; kaynak ön eğitim 8 / 2 |
| Erken durdurma ölçütü | doğrulama Macro-F1 | doğrulama kaybı; karar eşiği doğrulamada ayarlanır |
| Lojistik regresyon girdisi | 15 teknik özellik | 30 gün x 15 özellik düzleştirilmiş (450 özellik) |
| B senaryoları | B1, B2 | B3 (tam ince ayar) ek senaryo |
| En iyi B | B2 | Doğrulamada B1 seçildi; öneri ölçütü (B2 - A) `transfer_learning_conclusion.json` içinde `proposal_criterion_B2_vs_A` anahtarıyla ayrıca raporlanır (desteklenmedi) |
