# Bu sürümde yapılan değişiklikler (değerlendirme ölçütlerine göre düzeltmeler)

Tüm modeller (taban çizgisi, A, GRU, 1D-CNN, TCN, kaynak ön eğitim, B1, B2, B3) yeni protokolle baştan eğitildi; 2.–4. notebook'lar baştan sona hatasız çalıştırıldı ve çıktıları kayıtlıdır. Dosya adları değiştirilmedi.

1. **Erken durdurma ölçütü:** sabit 0,5 eşikli Macro-F1 yerine doğrulama kaybı (ReduceLROnPlateau da kayıpla). Eski sürümde kayıp ln2'nin üstünde kalıyor, sınıf 1 recall'u 0,62–0,99 arasında sıçrıyordu.
2. **Karar eşiği:** her eğitimden sonra yalnızca doğrulamada Macro-F1'e göre ayarlanır, checkpoint'e yazılır; test aynı eşikle okunur. Lojistik regresyon için `Logistic_Regression_thresholds.json`.
3. **Hiperparametre araması:** 4 elle seçilmiş ayar yerine 8 rastgele deneme (arama uzayı NB2'de ve açıklama hücresinde); seçim doğrulama kaybıyla.
4. **Tohum hatası (A, GRU, arama):** `set_global_seed(seed)` artık her model oluşturulmadan önce çağrılır.
5. **Eşit bütçe:** A, GRU, CNN, TCN, B1, B2, B3 için ortak 15 epoch / sabır 3 / weight decay 1e-4 (B1 için eski weight decay 0 kaldırıldı). B2 (1e-4) ve B3 (5e-5; ilk katman 1e-5) öğrenme oranları artık arama sonucundan bağımsız sabit değerlerdir.
6. **B1:** dondurulmuş omurga eğitim sırasında `eval()` modunda (dropout kapalı).
7. **Aynı donanım:** tüm modeller aynı oturumda CPU'da eğitildi; süre sütunu karşılaştırılabilir.
8. **Bootstrap güven aralıkları:** NB4 yeni hücre, `results/test_bootstrap_ci.csv`.
9. **Taban çizgisi karşılaştırması:** `transfer_learning_conclusion.json` içinde `baseline_comparison`; sonuç metnine lojistik regresyonun geçilemediği notu eklenir.
10. **Lojistik regresyon:** 3 "tohumun" özdeş olduğu (deterministik model, SS = 0) README ve rapor için not edilmelidir.
11. NB1 son hücresindeki eski dosya adı düzeltildi. `README.md`, `requirements.txt`, `delivery_manifest.json` güncellendi.

## Sonuç
Yeni protokolle tohumlar arası değişkenlik belirgin biçimde azaldı (test Macro-F1 SS: önceden 0,03–0,04, şimdi ≤ 0,0065). Aktarım öğrenmesi yine desteklenmedi (o koşunun sonucu; güncel sonuç için 4. tura bakın).

---
# 2. tur: denetim maddeleri (yeniden eğitim yapılmadı; sonuçlar aynı)

`final_test_seed_results.csv`, `final_test_summary.csv`, `final_comparison_table.csv`, `model_selection.json`, `transfer_learning_conclusion.json` ve `test_bootstrap_ci.csv` bayt bayt aynıdır (4. notebook yeniden çalıştırılıp karşılaştırıldı).

1. NB4: hata analizi genişletildi (sınıf, hisse, volatilite, güven dilimleri; `error_analysis_by_*.csv`, `figure_18`), hataların ortak yönü ve veri sınırlılıkları yorumlandı.
2. NB4: hisse bazlı hata grafiği A için de üretildi (`figure_17_A_Scratch_LSTM_symbol_error_analysis.png`).
3. NB4 başındaki "sabit 0,50 eşik" cümlesi düzeltildi (eşik doğrulamada ayarlanır).
4. NB3 "Proje Önerisi ile uyum" ve B3 açıklama hücreleri gerçek değerlerle (15 epoch, sabır 3) güncellendi.
5. NB1 Cell 20: bu ortamda yeniden **çalıştırılamadı** (ham Kaggle verisi gerekir, erişim yok); kayıtlı çıktısı `data_integrity_audit.csv` ile tutarlı (10 kontrolün hepsi True).
6. Lojistik regresyon SS = 0 notu NB3, NB4 tablo notu ve README'ye eklendi.
7. NB3'e B3 aşırı öğrenme yorumu (sayılarla) eklendi; NB4'e `learning_curve_gap_summary.csv` hücresi.
8. NB4'e "aktarım öğrenmesi neden işe yaramadı" yorumu eklendi.
9. NB2 ayar açıklamasına kapsam sınırlılıkları (tek tohum, 6 epoch/sabır 2, batch size ayarlanmadı, 8 rastgele yapılandırma) eklendi.
10. NB4 değerlendirmesi `torch.no_grad()` kullanıyor; sonuçlar değişmedi. NB2/NB3 eğitim doğrulama geçişleri `inference_mode` olarak bırakıldı (yeniden eğitim gerektirirdi).
11. `requirements.txt` sürümsüz asgari liste yapıldı; Colab'da çalıştırma doğrulanamadı (README'de belirtildi).


---
# 3. tur: ölçütlere uyum eksikleri

1. NB2 Cell 4 ve NB3 Cell 3: `torch.inference_mode()` → `torch.no_grad()` (değerlendirme ölçütü). NB2 baştan çalıştırıldı; sonuçlar önceki koşuyla ≤ 1e-7 farkla aynı. Checkpoint'ler, NB3 ve NB4 çıktıları ve test sonuçları değiştirilmedi.
2. NB2'ye Cell 11b: A için adım adım büyütme (ablation) eklendi → `results/a_model_ablation.csv`, `results/A_Ablation_S*_history.csv`. Yalnızca doğrulama kullanıldı; A seçimi değişmedi.
3. Tüm notebook'lara kurulum hücresi eklendi (NB1: kagglehub; NB2–4: requirements.txt).
4. README güncellendi. NB1 Cell 20 ve Colab doğrulaması hâlâ yapılmadı (ham veri / Colab gerekir).

---
# 4. tur: tam yeniden çalıştırma (tüm sonuçlar güncellendi)

1. Dört notebook'un tamamı (NB1 dahil; veri ham Kaggle dosyasından yeniden üretildi) yerel JupyterLab'de, CPU'da 1 → 2 → 3 → 4 sırasıyla baştan sona hatasız çalıştırıldı. NB1 Cell 20 bu kez çalıştı (10 bütünlük kontrolünün hepsi True). Ortam: Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0. Colab'da ayrıca çalıştırılmadı.
2. Yeni koşuda sayılar değişti: dizi sayıları 450 930 (kaynak eğitim) / 113 636 (hedef eğitim); seçilen A yapılandırması 128 birim, 2 katman, dropout 0,2, öğrenme oranı 2e-4 (206 721 parametre).
3. **Yeni sonuç:** doğrulamada seçilen B1, A'yı üç tohumun üçünde geçti (test Macro-F1 0,4936 ± 0,0047'ye karşı 0,4912 ± 0,0031), ancak fark +0,0024 ve %95 GA 0'ı içerir; B2 − A negatif (öneri ölçütü desteklenmedi). Tüm derin modeller lojistik regresyonun (0,5095) altında, test ROC-AUC ≈ 0,50.
4. NB3 "B3 aşırı öğrenme yorumu", NB4 "Hataların ortak yönü" ve NB4 "Aktarım öğrenmesi işe yaradı mı?" (eski adı "… neden işe yaramadı?") açıklama hücreleri yeni sayılarla yeniden yazıldı. Kod hücreleri ve çıktılar değiştirilmedi.
5. README "Sonuç özeti", çalıştırma ortamı notları ve A gizli birim satırı güncellendi.
6. Rapor için `figures/figure_learning_curves_report.png` (Şekil 3) `results/*_history.csv` dosyalarından üretildi; bu grafik notebook'larda yok.

---
# 5. tur: teslim öncesi düzeltmeler (yeniden eğitim yapılmadı; sonuçlar aynı)

1. NB1 Cell 8: hisse ayrımı artık `artifacts/symbol_split.json` dosyasından okunur. Önceden eşit kayıt sayılı hisselerin sırası işlemciye göre değişebildiği için aynı tohumla farklı ayrım çıkabiliyordu. Hücrenin kodu son koşudan sonra değişti; kayıtlı çıktılar aynı ayrımın önceki koşusuna aittir.
2. Notebook dosya adlarındaki bozuk karakter "Ç" olarak düzeltildi; `.ipynb_checkpoints` kaldırıldı.
3. README'deki `inference_mode` ifadesi `no_grad` olarak düzeltildi; `requirements.txt` ortam notu son koşuya göre güncellendi.
4. Rapor: doğrulama kaybı ifadeleri, Tablo B1 notu, lojistik regresyon yakınsama notu ve Şekil 4 çizimi düzeltildi.

---
# 6. tur: teslim düzeni (yeniden eğitim yapılmadı; sonuçlar aynı)

1. Bütün teslim dosyaları yönergedeki ad kalıbına çevrildi; grup adı bütün dosyalarda FinSight AI olarak eşitlendi. NB1 ve NB4 içindeki dosya adları ile `delivery_manifest.json` güncellendi; kayıtlı hücre çıktılarında eski klasör yolu görünür.
2. Rapor: sınıf dengesi grafiği Ek D'ye taşındı (Şekil D2), ana metin şekilleri yeniden numaralandı.
3. PowerPoint sunumu, MP4 video ve veri seti (`data/`) eklendi.
