# Yapay Sinir Ağları – Ara Sınav Projesi (MLP ile sınıflandırma)

UCI Bank Marketing (`bank-additional.csv`) verisinde MLP ile ikili sınıflandırma:
keşifsel veri analizi, kat içi ön işleme, manuel ve otomatik hiperparametre araması,
3 dış × 3 iç katlı iç içe çapraz doğrulama (nested CV) ve kilitli tahminlerle bağımsız test.

Öğrenci: Vildan ÇAP

## Klasör yapısı

```
ysa_midterm/
├── README.md
├── requirements.txt
├── jupyter_baslat.bat      # Windows'ta Jupyter'i bu klasörde açar
├── 01_eda.ipynb            # veri kontrolü, %80/%20 bölme, geliştirme kümesinde EDA, hipotezler
├── 02_nested_cv.ipynb      # adaylar, kat içi ön işleme, MLP eğitimi, nested CV, referans modeller
├── 03_final_test.ipynb     # nihai seçim, 3 seed, kilitli tahminler, test metrikleri, bootstrap, hata analizi
├── report.pdf              # teknik rapor
├── report/                 # raporu üreten betik (rapor_olustur.py) ve report.html
├── data/                   # bank-additional.csv buraya konur (GitHub'a yüklenmez)
├── configs/                # seed'ler, arama uzayı, M1–M6 ve R1–R6 adayları, eğitim ayarları
├── results/                # CSV/JSON çıktıları ve results/models/ altında nihai model ağırlıkları
└── figures/                # kodla üretilen grafikler ve şemalar
```

## Veri

1. https://archive.ics.uci.edu/dataset/222/bank+marketing adresinden zip dosyasını indir.
2. İçindeki `bank-additional.zip` arşivinden `bank-additional/bank-additional.csv`
   dosyasını (4.119 satırlık olan; `bank-additional-full.csv` **değil**) `data/`
   klasörüne kopyala.

Ham veri bu depoda yer almaz (`.gitignore`).

Atıf: Moro, S., Rita, P. ve Cortez, P. (2014). Bank Marketing. UCI Machine
Learning Repository. https://doi.org/10.24432/C5K306

## Kurulum

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Çalıştırma sırası

Notebook'lar proje kök klasöründen ve şu sırayla çalıştırılır:

1. `01_eda.ipynb` – seed'leri `configs/seeds.json` dosyasına, bölmeyi
   `results/dataset_split.csv` dosyasına yazar.
2. `02_nested_cv.ipynb` – adayları `configs/` içine yazar, nested CV'yi çalıştırır
   (bu donanımda yaklaşık 4 dakika).
3. `03_final_test.ipynb` – iki aşamalıdır:
   - İlk çalıştırmada nihai konfigürasyonu seçer, üç seed ile eğitir ve etiketsiz
     `results/test_predictions_locked.csv` dosyasını yazar; ardından **durur**
     (Bölüm 8'deki kilit kontrolü hata verir), çünkü bu dosya henüz commit edilmemiştir.
   - `git add -A` ve `git commit` ile kilit commit'i atıldıktan sonra notebook yeniden
     çalıştırılır; bu kez test etiketleri okunur ve metrikler üretilir. Kilitli dosyanın
     üzerine yazılmaz; yeniden üretilen tahminlerin dosyadakilerle aynı olduğu kontrol edilir.
4. Rapor: `python report/rapor_olustur.py` komutu `report/report.html` dosyasını üretir
   (tablolar `results/` klasöründen okunur). PDF için:
   `msedge --headless --no-pdf-header-footer --print-to-pdf=report.pdf report/report.html`
   ya da dosyayı tarayıcıda açıp "PDF olarak yazdır".

## Deneyin zaman sırası (commit'ler)

| Sıra | Commit içeriği |
|---|---|
| 1 | EDA, veri bölmesi, seed'ler ve M1–M6 / R1–R6 adayları (nested CV çalıştırılmadan önce) |
| 2 | Nested CV sonuçları (bağımsız test kullanılmadan) |
| 3 | **Kilit:** etiketsiz test tahminleri, nihai konfigürasyon, model ağırlıkları ve 03 kodu |
| 4 | Test metrikleri, bootstrap güven aralıkları, grafikler, hata analizi |
| 5 | Rapor |

Veri seti kamuya açık olduğu için kilit commit'i kör test garantisi vermez; deneyin
zaman sırasını gösterir.

## Seed

Temel seed = öğrenci numarasının son 5 hanesi + 2026 = 29001 + 2026 = **31027**.

Alt seed'ler temel seed'e sabit bir sayı eklenerek türetilir (`01_eda.ipynb`,
Bölüm 1) ve `configs/seeds.json` dosyasına yazılır; diğer notebook'lar seed'leri
bu dosyadan okur.

| Kullanım | Seed |
|---|---|
| Python `random` | 31028 |
| NumPy | 31029 |
| %80/%20 geliştirme–test bölmesi | 31030 |
| Dış StratifiedKFold | 31031 |
| İç StratifiedKFold | 31032 |
| %15 erken durdurma izleme bölmesi | 31033 |
| Random Search (R1–R6) | 31034 |
| PyTorch / nihai model birincil (ana) seed | 31035 |
| Nihai model 2. ve 3. seed | 31036, 31037 |
| Bootstrap | 31038 |

## Ana çıktı dosyaları

`dataset_split.csv`, `manual_search_results.csv`, `random_search_results.csv`,
`inner_cv_trainings.csv`, `outer_cv_results.csv`, `outer_cv_summary.csv`,
`training_logs_nested.csv`, `final_selection_results.csv`, `final_hyperparameters.json`,
`final_preprocessing_stats.json`, `test_predictions_locked.csv`, `test_metrics.csv`,
`seed_stability_results.csv`, `error_analysis.csv` (hepsi `results/` altında).

## Sistem ve sürümler

- İşletim sistemi: Windows 10 (10.0.19044), 64 bit
- İşlemci: Intel Core i5-6300U @ 2.40 GHz (4 mantıksal çekirdek), 8 GB RAM; GPU kullanılmadı
- Python 3.12.10
- numpy 2.1.3, pandas 2.2.3, matplotlib 3.9.2, scikit-learn 1.5.2, scipy 1.18.1,
  torch 2.5.1 (CPU), notebook 7.2.2

Not: scikit-learn 1.5.2 ile scipy 1.18.1 birlikte kullanıldığında LogisticRegression
her `fit` çağrısında "Unknown solver options: iprint" uyarısı verir. Bu bir sürüm uyumu
mesajıdır, sonucu etkilemez; notebook'larda yalnızca bu mesaj gizlenmiştir.
