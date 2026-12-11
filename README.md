# NYSE Hisse Senedi Fiyat Yönü Tahmini

Bu proje, New York Stock Exchange (NYSE) veri setini kullanarak ertesi işlem gününde hisse senedi fiyatının yükselip yükselmeyeceğini tahmin etmektedir.

## Proje Bilgileri

- Veri dönemi: 2010–2016
- Girdi sekansı: 30 işlem günü
- Özellik sayısı: 15
- Kaynak hisse sayısı: 373
- Hedef hisse sayısı: 94
- Eğitim dönemi: 2010–2014
- Doğrulama dönemi: 2015
- Test dönemi: 2016
- Tohumlar: 42, 123 ve 2026
- Ana metrik: Macro-F1

## Modeller

Projede aşağıdaki modeller karşılaştırılmıştır:

- Çoğunluk sınıfı referansı
- Lojistik regresyon
- LSTM
- GRU
- 1D-CNN
- TCN
- Sıfırdan eğitilen LSTM
- Aktarım öğrenmeli LSTM

## Notebook Çalıştırma Sırası

1. Veri hazırlama notebook’u çalıştırılır.
2. Mohamed’in modeller notebook’u çalıştırılır.
3. Ebrar’ın modeller notebook’u çalıştırılır.
4. Final değerlendirme notebook’u çalıştırılır.

Test kümesi, model ve hiperparametre seçimi tamamlanana kadar kilitli tutulmuştur.

## Klasörler

- `artifacts/`: Ölçekleyici, sekans indeksleri ve veri yapılandırmaları
- `figures/`: EDA, eğitim ve karşılaştırma grafikleri
- `models/`: Model checkpoint dosyaları
- `results/`: Doğrulama, test ve hata analizi sonuçları
- `README.md`: Proje açıklaması
- `requirements.txt`: Kullanılan Python paketleri
- `ProjectReport.pdf`: Nihai rapor

## Veri Seti

Veri seti Kaggle platformundaki NYSE veri setidir:

https://www.kaggle.com/datasets/dgawlik/nyse

## Etik Not

Bu çalışma akademik bir model karşılaştırmasıdır ve yatırım tavsiyesi değildir. Model sonuçları gerçek para ile işlem veya getiri garantisi amacıyla kullanılmamalıdır.

## Ekip

- Mohamed Alhamid — 23040301128
- Ebrar Çapar — 23040301113
