# Yapay Sinir Ağları – Ara Sınav Projesi (MLP ile sınıflandırma)

UCI Bank Marketing (`bank-additional.csv`) verisi üzerinde MLP, iç içe çapraz
doğrulama ve hiperparametre araması.

## Klasör yapısı

```
ysa_midterm/
├── README.md
├── requirements.txt
├── jupyter_baslat.bat      # Windows'ta Jupyter'i bu klasörde açar
├── 01_eda.ipynb            # veri kontrolü, %80/%20 bölme, geliştirme kümesinde EDA, hipotezler
├── 02_nested_cv.ipynb      # adaylar, kat içi ön işleme, MLP eğitimi, kat doğrulaması; nested CV döngüsü eklenecek
├── 03_final_test.ipynb     # (henüz yazılmadı) kilitli tahminler, metrikler, bootstrap
├── data/                   # bank-additional.csv buraya konur (GitHub'a yüklenmez)
├── configs/                # seed'ler, arama uzayı, M1–M6 ve R1–R6 adayları, eğitim ayarları
├── results/                # CSV/JSON çıktıları (dataset_split.csv, EDA tabloları vb.)
└── figures/                # kodla üretilen grafikler
```

## Veri

1. https://archive.ics.uci.edu/dataset/222/bank+marketing adresinden zip dosyasını indir.
2. İçindeki `bank-additional.zip` arşivinden `bank-additional/bank-additional.csv`
   dosyasını (4.119 satırlık olan; `bank-additional-full.csv` **değil**) `data/`
   klasörüne kopyala.

Ham veri bu depoda yer almaz (`.gitignore`).

Atıf: Moro, S., Rita, P. ve Cortez, P. (2014). Bank Marketing. UCI Machine
Learning Repository. https://doi.org/10.24432/C5K306

## Kurulum ve çalıştırma

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Notebook'ları proje kök klasöründen ve şu sırayla çalıştır:

1. `01_eda.ipynb` – seed'leri `configs/seeds.json` dosyasına, bölmeyi
   `results/dataset_split.csv` dosyasına yazar.
2. `02_nested_cv.ipynb` – bu iki dosyayı okur; adayları `configs/` içine kaydeder.
3. `03_final_test.ipynb`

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
| PyTorch / nihai model birincil seed | 31035 |
| Nihai model 2. ve 3. seed | 31036, 31037 |
| Bootstrap | 31038 |

## Sistem ve sürümler

- İşletim sistemi: Windows 10 (10.0.19044), 64 bit
- İşlemci: Intel Core i5-6300U @ 2.40 GHz (4 mantıksal çekirdek), 8 GB RAM; GPU kullanılmadı
- Python 3.12.10
- numpy 2.1.3, pandas 2.2.3, matplotlib 3.9.2, scikit-learn 1.5.2, torch 2.5.1 (CPU), notebook 7.2.2
