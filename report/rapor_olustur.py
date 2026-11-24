# Teknik raporu (report/report.html) üretir.
# Bütün tablolar results/ klasöründeki CSV dosyalarından okunur; şekiller figures/ klasöründen gelir.
# Metindeki sonuç sayıları da aynı dosyalardan (ve iki sayı için 01_eda.ipynb çıktısından) hesaplanır;
# elle yazılmış sonuç sayısı yoktur. Sözel yargılar (ör. "fark SD'den küçük") kontrol() ile sınanır:
# sonuçlar değişir ve cümle artık doğru olmazsa betik durur. Metinde sabit kalan sayılar yalnızca
# deney tasarımına ait olanlardır (ör. 3 kat, 150 epoch, patience değerleri).
# Çalıştırma (proje kök klasöründen):  python report/rapor_olustur.py
# PDF: report.html dosyasını tarayıcıda açıp "PDF olarak yazdır" ya da README'deki Edge komutu.

import os
import re
import json
import pandas as pd

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SONUC = os.path.join(KOK, 'results')

OGRENCI_ADI = 'Vildan ÇAP'
OGRENCI_NO_NOTU = 'Öğrenci numarasının son beş hanesi: 29001'
DEPO = 'https://github.com/capvildan/Yapay_Sinir_aglari_Odev1'


def oku(dosya):
    return pd.read_csv(os.path.join(SONUC, dosya))


def f3(x):
    return format(float(x), '.3f')


def f2(x):
    return format(float(x), '.2f')


def pm(ort, sd):
    return f3(ort) + ' ± ' + f3(sd)


tablo_no = [0]
sekil_no = [0]


def tablo(df, baslik, sinif=''):
    # pandas tablosunu numaralı ve başlıklı HTML tablosuna çevirir
    tablo_no[0] += 1
    html = df.to_html(index=False, border=0, escape=False, classes='t ' + sinif)
    return ('<div class="tablo"><p class="baslik"><b>Tablo ' + str(tablo_no[0]) + '.</b> ' + baslik +
            '</p>' + html + '</div>')


def sekil(dosya, baslik, genislik=100):
    sekil_no[0] += 1
    return ('<div class="sekil"><img src="../figures/' + dosya + '" style="width:' + str(genislik) +
            '%"><p class="baslik"><b>Şekil ' + str(sekil_no[0]) + '.</b> ' + baslik + '</p></div>')


# ------------------------------------------------------------------ verileri oku
sinif = oku('eda_sinif_dagilimi.csv')
unknown = oku('eda_unknown.csv')
ozel = oku('eda_ozel_kodlar.csv')
sayisal = oku('eda_sayisal_ozet.csv')
split = oku('dataset_split.csv')
manuel = oku('manual_search_results.csv')
otomatik = oku('random_search_results.csv')
aday_ozet = oku('inner_cv_candidate_summary.csv')
ic_egitim = oku('inner_cv_trainings.csv')
nihai_secim = oku('final_selection_results.csv')
dis = oku('outer_cv_results.csv')
dis_ozet = oku('outer_cv_summary.csv')
test = oku('test_metrics.csv')
seed = oku('seed_stability_results.csv')
hata = oku('error_analysis.csv')
nihai_egitim = oku('final_training_summary.csv')
param = oku('model_parameter_counts.csv')
opt_sure = oku('optimizer_times.csv')
with open(os.path.join(SONUC, 'final_hyperparameters.json'), encoding='utf-8') as f:
    nihai = json.load(f)
with open(os.path.join(KOK, 'configs', 'seeds.json'), encoding='utf-8') as f:
    seeds = json.load(f)

n_dev = int((split['set'] == 'development').sum())
n_test = int((split['set'] == 'test').sum())
n_poz = int(sinif['sayi'][1])
n_neg = int(sinif['sayi'][0])
poz_yuzde = sinif['yuzde'][1]
NIHAI_KOD = nihai['nihai_kod']
cfg = nihai['hiperparametreler']


def dis_satir(yontem):
    return dis_ozet[dis_ozet['yontem'] == yontem].iloc[0]


d_man = dis_satir('MLP_manuel_arama')
d_oto = dis_satir('MLP_otomatik_arama')
d_lr = dis_satir('LogisticRegression')
d_dum = dis_satir('Dummy_cogunluk')
t_mlp = test.iloc[0]
t_lr = test.iloc[1]
t_dum = test.iloc[2]
uyari_sayisi = int(ic_egitim['uyari'].notna().sum())
m3_uyari = int(ic_egitim[(ic_egitim['kod'] == 'M3') & ic_egitim['uyari'].notna()].shape[0])


def aday(kod):
    return aday_ozet[aday_ozet['kod'] == kod].iloc[0]


def ga(satir, m):
    return f3(satir[m]) + ' [' + f3(satir['bootstrap_' + m + '_alt']) + '–' + f3(satir['bootstrap_' + m + '_ust']) + ']'


# ------------------------------------------------------------------ tablolar
# Tablo: veri seti ve sınıf dağılımı
t_veri = pd.DataFrame([
    {'Özellik': 'Toplam gözlem / girdi özelliği', 'Değer': str(n_dev + n_test) + ' / 19 (duration çıkarıldıktan sonra; 9 sayısal, 10 kategorik)'},
    {'Özellik': 'Geliştirme kümesi (%80)', 'Değer': str(n_dev) + ' gözlem; ' + str(n_neg) + ' no (%' + f2(sinif['yuzde'][0]) + '), ' + str(n_poz) + ' yes (%' + f2(poz_yuzde) + ')'},
    {'Özellik': 'Bağımsız test (%20)', 'Değer': str(n_test) + ' gözlem; pozitif oranı %' + f2(100 * split[split['set'] == 'test']['set_pozitif_oran'].iloc[0])},
    {'Özellik': 'Gerçek eksik değer (NaN)', 'Değer': '0'},
    {'Özellik': '"unknown" kodu (geliştirme)', 'Değer': '; '.join([unknown['sutun'][i] + ' %' + f2(unknown['unknown_yuzde'][i]) for i in range(len(unknown))])},
    {'Özellik': 'Özel kodlar (geliştirme)', 'Değer': '; '.join([ozel['kod'][i] + ': ' + str(ozel['sayi'][i]) + ' (%' + f2(ozel['yuzde'][i]) + ')' for i in range(len(ozel))])},
])

# Tablo: tanımlayıcı istatistikler
t_sayisal = sayisal.copy()
t_sayisal.columns = ['Özellik', 'Ortalama', 'Medyan', 'SD', 'Q1', 'Q3', 'IQR', 'Min', 'Maks']
t_sayisal = t_sayisal.drop(columns=['Q1', 'Q3']).round(2)


def arama_tablosu(df, kodlar, ayar_sutunlari):
    satirlar = []
    for kod in kodlar:
        alt = df[df['kod'] == kod].sort_values('dis_kat')
        ilk = alt.iloc[0]
        satir = {'Kod': kod}
        for ad, sutun in ayar_sutunlari:
            deger = ilk[sutun]
            if sutun == 'lr':
                deger = format(float(deger), '.5f')
            elif sutun == 'weight_decay':
                deger = format(float(deger), 'g')
            elif sutun in ['clip', 'scheduler']:
                deger = 'açık' if bool(deger) else 'kapalı'
            satir[ad] = deger
        for _, r in alt.iterrows():
            isaret = ' *' if bool(r['secildi']) else ''
            satir['Dış kat ' + str(int(r['dis_kat'])) + ' iç CV AP'] = pm(r['ic_AP_ort'], r['ic_AP_sd']) + isaret
        ns = nihai_secim[nihai_secim['kod'] == kod].iloc[0]
        isaret = ' *' if bool(ns['aramada_secildi']) else ''
        satir['Tüm geliştirme iç CV AP'] = pm(ns['ic_AP_ort'], ns['ic_AP_sd']) + isaret
        satir['Süre (sn)'] = f2(alt['toplam_sure_sn'].mean())
        satir['En iyi epoch'] = format(alt['ort_en_iyi_epoch'].mean(), '.0f')
        satirlar.append(satir)
    return pd.DataFrame(satirlar)


t_manuel = arama_tablosu(manuel, ['M1', 'M2', 'M3', 'M4', 'M5', 'M6'],
                         [('Optimizer', 'optimizer'), ('Gizli katman', 'hidden'), ('Scaler', 'scaler'),
                          ('LR', 'lr'), ('Scheduler', 'scheduler')])
t_otomatik = arama_tablosu(otomatik, ['R1', 'R2', 'R3', 'R4', 'R5', 'R6'],
                           [('Opt.', 'optimizer'), ('Gizli', 'hidden'), ('Akt.', 'activation'),
                            ('LR', 'lr'), ('WD', 'weight_decay'), ('Batch', 'batch_size'),
                            ('Scaler', 'scaler'), ('Dropout', 'dropout'), ('Kırpma', 'clip')])

# Tablo: dış kat sonuçları
yontem_adi = {'MLP_manuel_arama': 'MLP – manuel arama', 'MLP_otomatik_arama': 'MLP – otomatik arama',
              'LogisticRegression': 'LogisticRegression', 'Dummy_cogunluk': 'Dummy (çoğunluk)'}
satirlar = []
for _, r in dis.iterrows():
    satirlar.append({'Dış kat': int(r['dis_kat']), 'Yöntem': yontem_adi[r['yontem']], 'Seçilen': r['secilen_kod'],
                     'AP': f3(r['AP']), 'ROC-AUC': f3(r['ROC_AUC']), 'F1': f3(r['F1']),
                     'Sens.': f3(r['Sensitivity']), 'Spec.': f3(r['Specificity']),
                     'Bal. Acc.': f3(r['Balanced_Accuracy']), 'Acc.': f3(r['Accuracy']),
                     'Prec.': f3(r['Precision']),
                     'TN/FP/FN/TP': str(int(r['TN'])) + '/' + str(int(r['FP'])) + '/' + str(int(r['FN'])) + '/' + str(int(r['TP']))})
t_dis = pd.DataFrame(satirlar)

satirlar = []
for _, r in dis_ozet.iterrows():
    satirlar.append({'Yöntem': yontem_adi[r['yontem']],
                     'AP': pm(r['AP_ort'], r['AP_sd']), 'ROC-AUC': pm(r['ROC_AUC_ort'], r['ROC_AUC_sd']),
                     'F1': pm(r['F1_ort'], r['F1_sd']), 'Sensitivity': pm(r['Sensitivity_ort'], r['Sensitivity_sd']),
                     'Specificity': pm(r['Specificity_ort'], r['Specificity_sd']),
                     'Balanced Acc.': pm(r['Balanced_Accuracy_ort'], r['Balanced_Accuracy_sd']),
                     'Accuracy': pm(r['Accuracy_ort'], r['Accuracy_sd']),
                     'Precision': pm(r['Precision_ort'], r['Precision_sd']),
                     'Süre (sn)': f2(r['toplam_sure_sn_ort'])})
t_dis_ozet = pd.DataFrame(satirlar)

# Tablo: test metrikleri
satirlar = []
test_adi = ['MLP ' + NIHAI_KOD + ' (ana seed)', 'LogisticRegression', 'Dummy (çoğunluk)']
for i in range(len(test)):
    r = test.iloc[i]
    var_ga = pd.notna(r['bootstrap_AP_alt'])
    satirlar.append({'Model': test_adi[i],
                     'AP [%95 GA]': ga(r, 'AP') if var_ga else f3(r['AP']),
                     'ROC-AUC [%95 GA]': ga(r, 'ROC_AUC') if var_ga else f3(r['ROC_AUC']),
                     'F1 [%95 GA]': ga(r, 'F1') if var_ga else f3(r['F1']),
                     'Acc.': f3(r['Accuracy']), 'Prec.': f3(r['Precision']), 'Sens.': f3(r['Sensitivity']),
                     'Spec.': f3(r['Specificity']), 'Bal. Acc.': f3(r['Balanced_Accuracy']),
                     'TN/FP/FN/TP': str(int(r['TN'])) + '/' + str(int(r['FP'])) + '/' + str(int(r['FN'])) + '/' + str(int(r['TP']))})
t_test = pd.DataFrame(satirlar)

# Tablo: seed kararlılığı
satirlar = []
for i in range(len(seed)):
    r = seed.iloc[i]
    ad = str(r['seed'])
    if str(r['ana_model']) == 'True':
        ad += ' (ana)'
    satir = {'Seed': ad}
    for m, baslik in [('AP', 'AP'), ('ROC_AUC', 'ROC-AUC'), ('F1', 'F1'), ('Accuracy', 'Acc.'),
                      ('Precision', 'Prec.'), ('Sensitivity', 'Sens.'), ('Specificity', 'Spec.'),
                      ('Balanced_Accuracy', 'Bal. Acc.')]:
        satir[baslik] = format(float(r[m]), '.4f')
    if pd.notna(r['TN']):
        satir['TN/FP/FN/TP'] = str(int(r['TN'])) + '/' + str(int(r['FP'])) + '/' + str(int(r['FN'])) + '/' + str(int(r['TP']))
    else:
        satir['TN/FP/FN/TP'] = '–'
    satirlar.append(satir)
t_seed = pd.DataFrame(satirlar)

# Tablo: hata analizi
satirlar = []
for _, r in hata.iterrows():
    satirlar.append({'Grup': r['grup'], 'n': int(r['n']), 'Gerçek sınıf': r['gercek_sinif'],
                     'Ort. olasılık': f3(r['olasilik_ort']),
                     'poutcome = success': '%' + format(100 * r['poutcome_success_orani'], '.0f'),
                     'Önceki temas (previous > 0)': '%' + format(100 * r['onceki_temas_orani (previous>0)'], '.0f'),
                     'pdays = 999': '%' + format(100 * r['pdays_999_orani'], '.0f'),
                     'euribor3m medyanı': f2(r['euribor3m_medyan'])})
t_hata = pd.DataFrame(satirlar)

# ------------------------------------------------------------------ metin
m1, m2, m3, m4, m5, m6 = aday('M1'), aday('M2'), aday('M3'), aday('M4'), aday('M5'), aday('M6')
ns_m = nihai_secim[(nihai_secim['arama'] == 'manuel') & (nihai_secim['aramada_secildi'])].iloc[0]
ns_o = nihai_secim[(nihai_secim['arama'] == 'otomatik') & (nihai_secim['aramada_secildi'])].iloc[0]
p_m1 = int(param[param['kod'] == 'M1']['parametre_sayisi'].iloc[0])
p_m5 = int(param[param['kod'] == 'M5']['parametre_sayisi'].iloc[0])
sgd_m = opt_sure[(opt_sure['arama'] == 'manuel') & (opt_sure['optimizer'] == 'sgd')].iloc[0]
adamw_m = opt_sure[(opt_sure['arama'] == 'manuel') & (opt_sure['optimizer'] == 'adamw')].iloc[0]
seed_ort = seed[seed['seed'] == 'ortalama'].iloc[0]
seed_sd = seed[seed['seed'].astype(str).str.startswith('sd')].iloc[0]
fp = int(t_mlp['FP'])
fn = int(t_mlp['FN'])
tp = int(t_mlp['TP'])
n_test_poz = tp + fn
secilenler_m = ', '.join(list(dis[dis['yontem'] == 'MLP_manuel_arama'].sort_values('dis_kat')['secilen_kod']))
secilenler_o = ', '.join(list(dis[dis['yontem'] == 'MLP_otomatik_arama'].sort_values('dis_kat')['secilen_kod']))


# ------------------------------------------------------------------ metinde geçen sayılar
# Aşağıdaki değerlerin hepsi sonuç dosyalarından hesaplanır; cümlelere elle sayı yazılmaz.

def kontrol(kosul, mesaj):
    # Metindeki sözel bir yargı sonuçlarla artık uyuşmuyorsa rapor üretimi durur
    if not kosul:
        raise ValueError('Rapor metni sonuçlarla uyuşmuyor; ilgili cümle gözden geçirilmeli: ' + mesaj)


def nb_sayi(notebook, desen):
    # Bir notebook'un kayıtlı çıktısında yazdırılmış sayıyı okur (CSV'ye yazılmamış iki sayı için)
    with open(os.path.join(KOK, notebook), encoding='utf-8') as f:
        nb = json.load(f)
    for hucre in nb['cells']:
        if hucre['cell_type'] != 'code':
            continue
        for cikti in hucre.get('outputs', []):
            metin = cikti.get('text', '')
            if isinstance(metin, list):
                metin = ''.join(metin)
            bulunan = re.search(desen, metin)
            if bulunan:
                return int(bulunan.group(1))
    raise ValueError('Notebook çıktısında bulunamadı: ' + desen)


# --- Keşifsel analiz
neg_poz_orani = n_neg / n_poz                      # bir pozitife düşen negatif sayısı
cogunluk_acc = n_neg / (n_neg + n_poz)             # çoğunluk sınıfı modelinin accuracy değeri
n_kopya = nb_sayi('01_eda.ipynb', r'duration çıkarıldıktan sonra tekrar eden satır sayısı: (\d+)')
n_test_ortak = nb_sayi('01_eda.ipynb', r'bire bir bulunan test satırı sayısı: (\d+)')
campaign = sayisal[sayisal['ozellik'] == 'campaign'].iloc[0]
kor = pd.read_csv(os.path.join(SONUC, 'eda_korelasyon.csv'), index_col=0)
eko = ['emp.var.rate', 'euribor3m', 'nr.employed']
eko_kor = [kor.loc[eko[0], eko[1]], kor.loc[eko[0], eko[2]], kor.loc[eko[1], eko[2]]]
girdi_m1 = int(param[param['kod'] == 'M1']['girdi_boyutu'].iloc[0])
kontrol(int(sayisal[sayisal['ozellik'] == 'pdays']['iqr'].iloc[0]) == 0 and
        int(sayisal[sayisal['ozellik'] == 'previous']['iqr'].iloc[0]) == 0, 'pdays ve previous için IQR = 0')

# --- Manuel arama ve hipotezler
n_ic_egitim = len(ic_egitim)
n_m3_egitim = int((ic_egitim['kod'] == 'M3').sum())
manuel_sd = manuel['ic_AP_sd']
# H1: M1'in M4'ten yüksek olduğu dış kat sayısı
h1_kat = 0
for k in sorted(manuel['dis_kat'].unique()):
    ap_m1 = float(manuel[(manuel['dis_kat'] == k) & (manuel['kod'] == 'M1')]['ic_AP_ort'].iloc[0])
    ap_m4 = float(manuel[(manuel['dis_kat'] == k) & (manuel['kod'] == 'M4')]['ic_AP_ort'].iloc[0])
    if ap_m1 > ap_m4:
        h1_kat += 1
n_dis_kat = len(manuel['dis_kat'].unique())
sd_ort = float(manuel_sd.mean())                   # manuel adaylarda ortalama iç katlar arası SD
kontrol(abs(m1['uc_katin_ortalamasi'] - m4['uc_katin_ortalamasi']) < sd_ort and h1_kat < n_dis_kat, 'H1 yorumu')
kontrol(abs(m5['uc_katin_ortalamasi'] - m1['uc_katin_ortalamasi']) < sd_ort, 'H2: M5–M1 farkı SD\'den küçük')
kontrol(m5['ort_en_iyi_epoch'] < m1['ort_en_iyi_epoch'], 'H2: M5 daha erken en iyi epoch')
kontrol(m3['ort_en_iyi_epoch'] > m1['ort_en_iyi_epoch'] and m3['ort_en_iyi_epoch'] > m2['ort_en_iyi_epoch'], 'H3: SGD daha yavaş')
kontrol(m3['uc_katin_ortalamasi'] < m1['uc_katin_ortalamasi'] and m3['uc_katin_ortalamasi'] < m2['uc_katin_ortalamasi'] and
        abs(m3['uc_katin_ortalamasi'] - m1['uc_katin_ortalamasi']) < sd_ort, 'H3: M3 AP yorumu')
kontrol(abs(m1['uc_katin_ortalamasi'] - m2['uc_katin_ortalamasi']) < 0.005, 'Adam ile AdamW pratikte aynı')
kontrol(abs(m1['uc_katin_ortalamasi'] - m6['uc_katin_ortalamasi']) < 0.005, 'M6, M1 ile neredeyse aynı')
epoch_orani = float(m5['ort_en_iyi_epoch']) / float(m1['ort_en_iyi_epoch'])
# En iyi epoch aralıkları (aday ve dış kat başına ortalamalar üzerinden)
adam_m = manuel[manuel['optimizer'].isin(['adam', 'adamw'])]['ort_en_iyi_epoch']
sgd_m_epoch = manuel[manuel['optimizer'] == 'sgd']['ort_en_iyi_epoch']
oto_epoch = otomatik['ort_en_iyi_epoch']

# --- Dış CV
ogrenen = ['MLP_manuel_arama', 'MLP_otomatik_arama', 'LogisticRegression']
ap_kati = float(d_man['AP_ort']) / float(d_dum['AP_ort'])
acc_min = float(dis_ozet['Accuracy_ort'].min())
acc_max = float(dis_ozet['Accuracy_ort'].max())
dis3 = dis[dis['yontem'].isin(ogrenen)]
# Aynı dış katta üç yöntem arasındaki en büyük AP farkı
ayni_kat_fark = 0.0
for k in sorted(dis3['dis_kat'].unique()):
    ap_k = dis3[dis3['dis_kat'] == k]['AP']
    ayni_kat_fark = max(ayni_kat_fark, float(ap_k.max() - ap_k.min()))
# Aynı yöntemin dış katlar arasındaki AP farkı (üç yöntemin ortalaması)
katlar_arasi_fark = 0.0
for y in ogrenen:
    ap_y = dis3[dis3['yontem'] == y]['AP']
    katlar_arasi_fark += float(ap_y.max() - ap_y.min()) / len(ogrenen)
kontrol(katlar_arasi_fark > ayni_kat_fark, 'kat etkisi yöntem etkisinden büyük')
ozet3 = dis_ozet[dis_ozet['yontem'].isin(ogrenen)]
sens_min, sens_max = float(ozet3['Sensitivity_ort'].min()), float(ozet3['Sensitivity_ort'].max())
spec_min, spec_max = float(ozet3['Specificity_ort'].min()), float(ozet3['Specificity_ort'].max())
kontrol(abs(d_man['AP_ort'] - d_oto['AP_ort']) < d_man['AP_sd'] and abs(d_man['AP_ort'] - d_lr['AP_ort']) < d_man['AP_sd'],
        'dış CV farkları SD içinde')
kontrol(d_oto['toplam_sure_sn_ort'] > d_man['toplam_sure_sn_ort'], 'otomatik arama daha uzun sürdü')
# Süreler: LogisticRegression'ın bir dış kattaki eğitimi ve manuel aramanın seçtiği MLP'nin yeniden eğitimi
lr_sure = float(dis[dis['yontem'] == 'LogisticRegression']['yeniden_egitim_sure_sn'].mean())
mlp_sure = float(dis[dis['yontem'] == 'MLP_manuel_arama']['yeniden_egitim_sure_sn'].mean())

# --- Bağımsız test ve hata analizi
kontrol(NIHAI_KOD not in list(dis['secilen_kod']), 'nihai aday hiçbir dış katta seçilmemişti')
kontrol(abs(ns_m['ic_AP_ort'] - ns_o['ic_AP_ort']) < min(ns_m['ic_AP_sd'], ns_o['ic_AP_sd']), 'nihai iki aday farkı SD altında')
kontrol(t_mlp['AP'] > t_lr['AP'] and int(t_mlp['TP']) == int(t_lr['TP']), 'MLP–LogisticRegression test karşılaştırması')
kontrol(t_mlp['bootstrap_AP_alt'] < t_lr['AP'] < t_mlp['bootstrap_AP_ust'], 'güven aralıkları örtüşüyor')
kontrol(int(t_mlp['bootstrap_atlanan']) == 0 and int(t_lr['bootstrap_atlanan']) == 0, 'tek sınıflı yeniden örnekleme yok')
kontrol(float(seed_sd['F1']) == 0 and float(seed_sd['Accuracy']) == 0, 'eşiğe bağlı metrikler üç seed\'de aynı')
h_tp = hata[hata['grup'] == 'TP'].iloc[0]
h_fn = hata[hata['grup'] == 'FN'].iloc[0]
h_fp = hata[hata['grup'] == 'FP'].iloc[0]
h_tn = hata[hata['grup'] == 'TN'].iloc[0]
kontrol(h_tp['pdays_999_orani'] == 0 and h_fp['pdays_999_orani'] == 0 and
        h_fn['pdays_999_orani'] == 1 and h_tn['pdays_999_orani'] == 1, 'tahminler pdays kuralıyla birebir örtüşüyor')
kontrol(cfg['scaler'] == 'robust', 'nihai konfigürasyon RobustScaler kullanıyor')
kontrol(h_fn['olasilik_ort'] > h_tn['olasilik_ort'], 'FN ortalama olasılığı TN\'den yüksek')

g = []   # HTML gövdesi parça parça ekleniyor

g.append('''
<div class="kapak">
<p class="ders">Yapay Sinir Ağları – Yüksek Lisans Ara Sınav Projesi</p>
<h1>Çok Katmanlı Algılayıcı (MLP) ile Banka Pazarlama Verisinde İkili Sınıflandırma:<br>
Kat İçi Ön İşleme, Hiperparametre Araması ve İç İçe Çapraz Doğrulama</h1>
<p class="yazar">''' + OGRENCI_ADI + '''</p>
<p>''' + OGRENCI_NO_NOTU + ''' (temel seed = 29001 + 2026 = ''' + str(seeds['temel']) + ''')</p>
<p>Kod ve sonuç dosyaları: ''' + DEPO + '''</p>
<p>Kasım 2026</p>
</div>
''')

g.append('<h2>1. Özet ve araştırma sorusu</h2>')
g.append('<p><b>Araştırma sorusu:</b> UCI Bank Marketing verisinde (bank-additional.csv), görüşme başlamadan önce bilinen '
         'özelliklerle bir müşterinin vadeli mevduata abone olup olmayacağını tahmin eden bir MLP için ön işleme, mimari, '
         'optimizer ve eğitim ayarları sonucu ne ölçüde etkiler; iç çapraz doğrulamayla seçilen bir MLP, doğrusal bir '
         'referans modeli geçebilir mi?</p>')
g.append('<p><b>Yaklaşım:</b> Veri, sınıf oranları korunarak %80 geliştirme (' + str(n_dev) + ' gözlem) ve %20 bağımsız test (' +
         str(n_test) + ' gözlem) olarak bölündü. Geliştirme kümesinde keşifsel analiz yapıldı ve dört hipotez yazıldı. '
         'Altı manuel (M1–M6) ve altı rastgele örneklenmiş (R1–R6) konfigürasyon, 3 dış × 3 iç katlı iç içe çapraz '
         'doğrulamada (nested CV) değerlendirildi; ön işleme her eğitimde yalnızca fit alt kümesinde öğrenildi. '
         'Nihai konfigürasyon tüm geliştirme kümesindeki iç CV ile seçildi, üç ağırlık başlangıç seed\'i ile eğitildi ve '
         'test tahminleri, etiketler okunmadan önce ayrı bir commit ile kilitlendi.</p>')
g.append('<p><b>Temel bulgular:</b> (1) Dış CV\'de manuel arama AP = ' + pm(d_man['AP_ort'], d_man['AP_sd']) +
         ', otomatik arama AP = ' + pm(d_oto['AP_ort'], d_oto['AP_sd']) + ', LogisticRegression AP = ' +
         pm(d_lr['AP_ort'], d_lr['AP_sd']) + ' verdi; üçü de çoğunluk sınıfı modelinin (' + f3(d_dum['AP_ort']) +
         ') çok üzerinde, ama birbirinden ayırt edilemiyor. (2) Bağımsız testte nihai MLP (' + NIHAI_KOD + ') AP = ' +
         ga(t_mlp, 'AP') + ', ROC-AUC = ' + ga(t_mlp, 'ROC_AUC') + ' ve F1 = ' + ga(t_mlp, 'F1') +
         ' değerlerine ulaştı; LogisticRegression ile farkı güven aralıklarının içinde. (3) Adaylar arasındaki farklar '
         'katlar arası değişkenlikten küçük; hiperparametre seçimi kararsız. (4) 0.50 eşiğinde nihai model fiilen tek bir '
         'özelliğe (<i>pdays</i>) dayalı bir kural gibi davranıyor ve pozitiflerin yalnızca %' +
         format(100 * t_mlp['Sensitivity'], '.0f') + '\'sini yakalıyor.</p>')

g.append('<h2>2. Giriş</h2>')
g.append('<p>Çok Katmanlı Algılayıcı (MLP), girdileri bir veya daha fazla gizli katmandan geçiren, her katmanda doğrusal '
         'bir dönüşümün ardından doğrusal olmayan bir aktivasyon uygulayan ileri beslemeli bir yapay sinir ağıdır. '
         'Ağırlıklar, bir kayıp fonksiyonunun gradyanı geri yayılımla hesaplanarak ve bir optimizer ile güncellenerek '
         'öğrenilir. MLP\'nin başarısı yalnızca mimariye değil, öğrenme oranı, optimizer, düzenlileştirme, ölçekleme ve '
         'eğitimin ne zaman durdurulduğu gibi çok sayıda hiperparametreye bağlıdır. Bu hiperparametreler aynı veride hem '
         'seçilir hem de değerlendirilirse, raporlanan performans iyimser olur [4]. İç içe çapraz doğrulama bu sorunu, seçimi '
         'iç katlarda, değerlendirmeyi seçimde hiç kullanılmayan dış katlarda yaparak çözer [5]. Hiperparametre adayları '
         'elle, hipotezlere dayanarak belirlenebileceği gibi bir arama uzayından rastgele de örneklenebilir [10]; bu '
         'çalışmada iki yaklaşım aynı aday bütçesiyle karşılaştırıldı.</p>')
g.append('<p>Bu çalışmadaki veri sınıf dengesizliği içerir: müşterilerin yaklaşık %' + format(poz_yuzde, '.0f') +
         '\'i olumlu yanıt vermiştir. Böyle bir veride herkese "hayır" diyen bir model yüksek doğruluk (accuracy) alır '
         'ama hiçbir pozitifi bulamaz. Bu yüzden birincil metrik olarak, pozitif sınıfın sıralamasını ölçen Average '
         'Precision (AP) kullanıldı. Çalışmanın amacı en yüksek test skorunu elde etmek değil; veri sızıntısı içermeyen, '
         'önceden belirlenmiş adayları adil biçimde karşılaştıran ve tekrarlanabilir bir model seçme ve değerlendirme '
         'süreci kurmaktır.</p>')

g.append('<h2>3. Veri seti ve keşifsel veri analizi</h2>')
g.append('<p>UCI Bank Marketing veri setinin [1, 2] yalnızca <i>bank-additional.csv</i> dosyası kullanıldı. Hedef değişken '
         '<i>y</i> için "yes" pozitif sınıf (1), "no" negatif sınıftır (0). <i>duration</i> değişkeni görüşme başlamadan '
         'önce bilinmediği için, model performansına bakılmadan bütün modellerden çıkarıldı. Veri, <i>y</i> oranı korunarak '
         've sabit seed ile %80/%20 bölündü; satır indeksleri <i>dataset_split.csv</i> dosyasına kaydedildi. Keşifsel '
         'analizin tamamı yalnızca geliştirme kümesinde yapıldı; test satırları bölmeden sonra bellekten silindi. '
         'Tablo 1 veri setini, Tablo 2 sayısal özelliklerin tanımlayıcı istatistiklerini özetler.</p>')
g.append(tablo(t_veri, 'Veri seti, sınıf dağılımı, eksik ve özel kodlu değerler.'))
g.append(tablo(t_sayisal, 'Sayısal özelliklerin tanımlayıcı istatistikleri (geliştirme kümesi).'))
g.append('<p><b>Sınıf dağılımı (Şekil 1):</b> Geliştirme kümesinde ' + str(n_neg) + ' negatif ve ' + str(n_poz) +
         ' pozitif gözlem var; bir pozitife ' + format(neg_poz_orani, '.1f') + ' negatif düşüyor. Çoğunluk sınıfı modeli ' +
         f2(cogunluk_acc) + ' accuracy alır; rastgele sıralamanın AP değeri ise pozitif oranı kadardır (' +
         f2(poz_yuzde / 100) + '). AP değerleri bu taban düzeye göre yorumlanmalıdır.</p>')
g.append('<p><b>Eksik ve özel kodlar:</b> Gerçek eksik değer yok; eksik bilgi "unknown" koduyla tutuluyor ve en çok '
         '<i>default</i> sütununda görülüyor. "unknown" ayrı bir kategori olarak bırakıldı: en sık sınıfla doldurmak '
         '<i>default</i> sütunundaki bilginin neredeyse tamamını silerdi. Bu karar hedefle ilişkiye bakılmadan, yalnızca '
         'frekanslara göre verildi. <i>pdays</i> = 999 ("daha önce temas yok") satırların %' + f2(ozel['yuzde'][0]) +
         '\'inde görülüyor ve silinmedi. <i>duration</i> çıkarıldıktan sonra bire bir aynı olan tekrar satır sayısı ' +
         str(n_kopya) + '; müşteri kimliği olmadığı için bunlar ayrı gözlem olarak tutuldu. Özellikleri geliştirme '
         'kümesinde bire bir bulunan test satırı sayısı ' + str(n_test_ortak) + '.</p>')
g.append('<p><b>Dağılımlar (Şekil 3 ve 4):</b> <i>campaign</i> sağa çarpık ve uzun kuyruklu (medyan ' +
         format(campaign['medyan'], '.0f') + ', maksimum ' + format(campaign['max'], '.0f') + '). Ekonomik '
         'göstergeler az sayıda farklı değer alıyor ve çok tepeli; çünkü müşteriye değil, görüşmenin dönemine aitler. '
         'Özelliklerin ölçekleri birbirinden çok farklı olduğu için ölçekleme zorunlu. <i>pdays</i> ve <i>previous</i> '
         'için IQR = 0; bu yüzden IQR kuralı çoğunluk değerinden farklı her satırı "aykırı" diye işaretliyor ve '
         'RobustScaler bu iki özelliği ölçeklemeden bırakıyor. Bu değerler hata değil, anlamlı bilgi olduğu için satır '
         'silinmedi; aykırı değer işlemi olarak yalnızca fit alt kümesinde öğrenilen %1–%99 kırpması değerlendirildi.</p>')
g.append('<p><b>Korelasyon (Şekil 2):</b> <i>emp.var.rate</i>, <i>euribor3m</i> ve <i>nr.employed</i> birbirleriyle çok '
         'yüksek korelasyonlu (r = ' + f2(min(eko_kor)) + '–' + f2(max(eko_kor)) + '). Sınıflar betimsel olarak en çok bu göstergelerde ve <i>poutcome</i> '
         'değişkeninde ayrışıyor. Hedefle ilişkiye bakılarak hiçbir özellik elenmedi; bütün modellerde 19 girdi kullanıldı.</p>')
g.append('<div class="ikili">' + sekil('eda_sinif_dagilimi.png', 'Geliştirme kümesinde sınıf dağılımı.', 62) +
         sekil('eda_korelasyon.png', 'Sayısal özelliklerin korelasyon matrisi.', 88) + '</div>')
# Şekil numaraları metinle uyumlu olsun diye histogram ayrı ve sonra ekleniyor
g.append(sekil('eda_histogramlar.png', 'Sayısal özelliklerin histogramları (geliştirme kümesi).', 78))
g.append(sekil('eda_boxplotlar.png', 'Sayısal özelliklerin kutu grafikleri (geliştirme kümesi).', 70))
g.append('<p><b>Hipotezler</b> (nested CV çalıştırılmadan önce yazıldı): <b>H1</b> – Diğer ayarlar aynıyken StandardScaler '
         '(M1), MinMaxScaler\'dan (M4) daha yüksek iç CV AP verir, ama fark küçük kalır. <b>H2</b> – (64,32) mimarisi (M5), '
         '(32,) mimarisine (M1) göre AP\'yi anlamlı biçimde artırmaz ve en iyi epoch\'a daha erken ulaşır. <b>H3</b> – Aynı '
         'öğrenme oranında SGD + Momentum (M3), Adam ve AdamW\'ye göre daha yavaş yakınsar ve daha düşük AP verir; Adam '
         'ile AdamW arasında anlamlı fark çıkmaz. <b>H4</b> (betimsel) – RobustScaler kullanan otomatik adaylar daha düşük '
         'AP verir.</p>')

g.append('<h2>4. Yöntem</h2>')
g.append('<p><b>Seed politikası:</b> Temel seed ' + str(seeds['temel']) + '. Alt seed\'ler temel seed\'e sabit bir sayı '
         'eklenerek türetildi: Python ' + str(seeds['python']) + ', NumPy ' + str(seeds['numpy']) + ', veri bölme ' +
         str(seeds['split']) + ', dış CV ' + str(seeds['dis_cv']) + ', iç CV ' + str(seeds['ic_cv']) +
         ', izleme bölmesi ' + str(seeds['izleme_split']) + ', rastgele arama ' + str(seeds['random_search']) +
         ', PyTorch / nihai model ' + str(seeds['final_seed_1']) + ', ' + str(seeds['final_seed_2']) + ', ' +
         str(seeds['final_seed_3']) + ', bootstrap ' + str(seeds['bootstrap']) + '. Bütün eğitimlerde ağırlık başlangıç '
         'seed\'i aynıdır; adaylar arasındaki fark başlangıç ağırlıklarından kaynaklanmaz.</p>')
g.append('<p><b>Nested CV protokolü (Şekil 5):</b> Dış ve iç döngüde scikit-learn [3, 5] StratifiedKFold(n_splits=3, shuffle=True) kullanıldı. '
         'Her dış eğitim kümesinde 12 aday üç iç katta eğitildi; her aramadan iç CV ortalama AP değeri en yüksek aday '
         'seçildi, dış eğitim kümesinde yeniden eğitildi ve dış değerlendirme kümesinde bir kez ölçüldü. Katların '
         'kesişmediği, her gözlemin tam bir kez dış değerlendirmede yer aldığı ve iç katların dış değerlendirme '
         'gözlemi içermediği kodla doğrulandı.</p>')
g.append(sekil('akis_semasi_nested_cv.png', 'Veri bölünmesi ve nested CV akış şeması.', 66))
g.append('<p><b>Kat içi ön işleme:</b> Her eğitimde iç eğitim verisi %85 fit ve %15 stratified izleme alt kümesine ayrıldı. '
         'Kırpma eşikleri, medyanlar, kategori sözlüğü ve scaler istatistikleri yalnızca fit alt kümesinden öğrenildi; '
         'izleme, doğrulama, dış değerlendirme ve test verilerine yalnızca dönüşüm uygulandı. Sayısal özellikler için '
         'medyan ile tamamlama ve ölçekleme; kategorik özellikler için en sık sınıfla tamamlama ve '
         'OneHotEncoder(handle_unknown="ignore") kullanıldı (Pipeline/ColumnTransformer [3]); fit ve transform '
         'ayrımı, veri sızıntısını önlemek için önerilen biçimde yapıldı [4]. <i>Standardization</i> '
         '(StandardScaler) her özelliği ortalaması 0, standart sapması 1 olacak biçimde z-skoruna çevirir; '
         '<i>normalization</i> (MinMaxScaler) ise değerleri fit verisinin minimum ve maksimumuna göre [0, 1] aralığına '
         'ölçekler ve uç değerlere daha duyarlıdır. İkisi aynı işlem değildir.</p>')
g.append('<p><b>MLP ve eğitim kontrolü (Şekil 6):</b> Model PyTorch [6] ile kuruldu; gizli katmanlarda ReLU (otomatik aramada '
         'ReLU veya tanh), çıkışta tek bir logit var. Eğitim kaybı BCEWithLogitsLoss; olasılık için sigmoid, sınıf için '
         '0.50 eşiği kullanıldı. Bir Linear(giriş, çıkış) katmanı giriş × çıkış + çıkış parametre içerir: ' + str(girdi_m1) + ' girdili bir '
         'fit alt kümesinde M1 için ' + str(p_m1) + ', M5 için ' + str(p_m5) + ' parametre. Eğitim en fazla 150 epoch sürer. '
         'Her epoch sonunda izleme alt kümesinin BCE kaybı hesaplanır; bu kayıp hem ReduceLROnPlateau zamanlayıcısını [7] '
         '(factor = 0.5, patience = 5, min_lr = 1e-5) hem de erken durdurmayı (patience = 15) yönetir ve en iyi epoch\'un '
         'ağırlıkları geri yüklenir. <b>Eğitimi kontrol eden metrik izleme BCE kaybıdır; hiperparametre seçen birincil '
         'metrik iç CV doğrulama katındaki AP\'dir.</b> Bu iki küme birbirinden ayrıdır.</p>')
g.append('<p><b>Optimizer\'lar:</b> Üç optimizer karşılaştırıldı; üçü de PyTorch\'un torch.optim uygulamalarıdır [6]. '
         '<i>SGD + Momentum</i> (momentum = 0.9) her adımda geçmiş gradyanların birikimini kullanır ve bütün ağırlıklara '
         'aynı öğrenme oranını uygular; bu yüzden öğrenme oranının seçimine duyarlıdır. <i>Adam</i> [8] gradyanın birinci '
         've ikinci momentlerinin kayan ortalamalarını tutar ve her ağırlığın adım büyüklüğünü ayrı ayrı ölçekler; weight '
         'decay gradyana L2 cezası olarak eklenir. <i>AdamW</i> [9] aynı güncellemeyi kullanır, ancak weight decay\'i '
         'gradyandan ayırıp doğrudan ağırlıklara uygular. Weight decay küçük olduğunda (burada 1e-4) Adam ile AdamW\'nin '
         'benzer davranması beklenir.</p>')
g.append(sekil('mlp_mimari_semasi.png', 'MLP mimarisi (M1) ve öğrenilebilir parametre sayısı; logitin eğitimde ve tahminde kullanımı.', 62))
g.append('<p><b>Referans modeller:</b> DummyClassifier (çoğunluk sınıfı) ve LogisticRegression (medyan + StandardScaler + '
         'one-hot; L2, C = 1.0). Ayarları sonuçlar görülmeden sabitlendi, arama bütçesine dahil edilmedi ve aynı dış '
         'katlarda değerlendirildiler. <b>Metrikler:</b> AP (birincil), ROC-AUC, Accuracy, Precision, Sensitivity, '
         'Specificity, F1 ve Balanced Accuracy. AP, scikit-learn\'ün average_precision_score fonksiyonuyla [5] hesaplandı; '
         'trapez yöntemiyle hesaplanan PR-AUC ile aynı şey değildir.</p>')

g.append('<h2>5. Deneyler</h2>')
g.append('<p><b>Manuel arama (Tablo 3):</b> M1 temel konfigürasyondur (AdamW, (32,), StandardScaler, LR = 0.001, weight '
         'decay = 1e-4, batch size = 64, dropout = 0, ReLU, scheduler açık). M2–M6 her biri M1\'den yalnızca tek bir ayarda '
         'farklıdır. <b>Otomatik arama (Tablo 4):</b> Rastgele arama [10] uygulandı: kesikli hiperparametreler scikit-learn ParameterSampler [3] ile, öğrenme '
         'oranı log ölçekte (Adam/AdamW: 1e-4–1e-2; SGD: 1e-3–1e-1) örneklendi; her optimizer için tam iki aday üretildi. '
         'Bütün adaylar nested CV çalıştırılmadan önce <i>configs/</i> klasörüne yazıldı ve ayrı bir commit ile '
         'kaydedildi. İki arama aynı dış ve iç katları, aynı metriği ve aynı 150 epoch sınırını kullandı. Tablolarda '
         '* işareti, o dış katta (veya nihai seçimde) aramanın seçtiği adayı gösterir; süre, üç iç katın toplam eğitim '
         'süresinin dış katlar üzerinden ortalamasıdır.</p>')
g.append(tablo(t_manuel, 'Manuel adaylar (M1–M6): parametreler, iç CV ortalama AP ± SD ve süre.', 'kucuk'))
g.append(tablo(t_otomatik, 'Otomatik adaylar (R1–R6): parametreler, iç CV ortalama AP ± SD ve süre.', 'kucuk'))
g.append(sekil('nested_ic_cv_adaylar.png', 'Manuel ve otomatik arama adaylarının iç CV ortalama AP değerleri (hata çubuğu: iç katlar arası SD).', 92))
# H4 için: otomatik adayların sıralaması sonuç dosyalarından hesaplanır (elle yazılmaz)
SCALER_ADI = {'standard': 'StandardScaler', 'minmax': 'MinMaxScaler', 'robust': 'RobustScaler'}
r_kodlar = ['R1', 'R2', 'R3', 'R4', 'R5', 'R6']
r_scaler = {}
r_nested = {}
r_tumdev = {}
for k in r_kodlar:
    r_scaler[k] = str(otomatik[otomatik['kod'] == k].iloc[0]['scaler'])
    r_nested[k] = float(aday(k)['uc_katin_ortalamasi'])
    r_tumdev[k] = float(nihai_secim[nihai_secim['kod'] == k].iloc[0]['ic_AP_ort'])
# Nested CV'de (üç dış katın ortalaması) büyükten küçüğe sıra
r_sirali = sorted(r_kodlar, key=lambda k: -r_nested[k])
r_sira_metni = ', '.join([k + ' (' + SCALER_ADI[r_scaler[k]] + ', ' + f3(r_nested[k]) + ')' for k in r_sirali])
robust_kodlar = [k for k in r_kodlar if r_scaler[k] == 'robust']
robust_siralar = ', '.join([k + ' ' + str(r_sirali.index(k) + 1) + '.' for k in robust_kodlar])
# Tüm geliştirme kümesindeki nihai seçimde otomatik adaylar arasında en yüksek ortalamayı alan aday
r_tumdev_en_iyi = sorted(r_kodlar, key=lambda k: -r_tumdev[k])[0]

g.append('<p><b>Hipotezlerin değerlendirilmesi (Şekil 7):</b> Adayların üç dış kat üzerinden iç CV AP ortalamaları manuel '
         'aramada ' + f3(min(m1['uc_katin_ortalamasi'], m2['uc_katin_ortalamasi'], m3['uc_katin_ortalamasi'],
                             m4['uc_katin_ortalamasi'], m5['uc_katin_ortalamasi'], m6['uc_katin_ortalamasi'])) + '–' +
         f3(max(m1['uc_katin_ortalamasi'], m2['uc_katin_ortalamasi'], m3['uc_katin_ortalamasi'],
                m4['uc_katin_ortalamasi'], m5['uc_katin_ortalamasi'], m6['uc_katin_ortalamasi'])) +
         ' aralığına sıkışıyor; iç katlar arası SD ise ' + f3(manuel_sd.min()) + '–' + f3(manuel_sd.max()) +
         ' aralığında (ortalama ' + f3(sd_ort) + '). '
         '<b>H1:</b> M1 ortalaması ' + f3(m1['uc_katin_ortalamasi']) + ', M4 ortalaması ' + f3(m4['uc_katin_ortalamasi']) +
         '; M1\'in M4\'ten yüksek olduğu dış kat sayısı ' + str(h1_kat) + ' / ' + str(n_dis_kat) +
         ', fark SD\'den küçük. Hipotezin "fark küçük" kısmı destekleniyor, '
         'StandardScaler\'ın üstünlüğü gösterilemiyor. '
         '<b>H2:</b> M5 ortalaması ' + f3(m5['uc_katin_ortalamasi']) + ', M1 ortalaması ' + f3(m1['uc_katin_ortalamasi']) +
         '; fark SD\'den küçük, büyük ağ AP\'yi anlamlı biçimde artırmıyor. Ortalama en iyi epoch M5 için ' +
         format(m5['ort_en_iyi_epoch'], '.0f') + ', M1 için ' + format(m1['ort_en_iyi_epoch'], '.0f') +
         ' (M5 / M1 oranı ' + f2(epoch_orani) + '): büyük ağ en iyi noktaya daha erken ulaşıyor ve daha erken aşırı '
         'öğrenmeye başlıyor (Şekil 8, dış kat 2). '
         'Hipotez destekleniyor. '
         '<b>H3:</b> M3\'ün ortalama en iyi epoch\'u ' + format(m3['ort_en_iyi_epoch'], '.0f') + ' (M1: ' +
         format(m1['ort_en_iyi_epoch'], '.0f') + '); M3\'ün ' + str(n_m3_egitim) + ' iç CV eğitiminden 150 epoch sınırına '
         'ulaşanların sayısı ' + str(m3_uyari) + '. Yavaş yakınsama açıkça destekleniyor. M3\'ün AP ortalaması (' +
         f3(m3['uc_katin_ortalamasi']) + ') M1 ve M2\'nin (' + f3(m1['uc_katin_ortalamasi']) + ', ' +
         f3(m2['uc_katin_ortalamasi']) + ') altında, ama fark SD\'den küçük. Adam ile AdamW pratikte aynı. '
         '<b>M6:</b> Scheduler kapatıldığında sonuç M1 ile neredeyse aynı (' + f3(m6['uc_katin_ortalamasi']) +
         '); çünkü öğrenme oranı azaltmaları en iyi epoch\'tan sonra gerçekleşiyor ve erken durdurma en iyi epoch\'un '
         'ağırlıklarını geri yüklüyor. '
         '<b>H4:</b> Otomatik adayların üç dış kat üzerinden iç CV AP ortalamalarına göre sırası: ' + r_sira_metni +
         '. RobustScaler kullanan adayların altı aday içindeki sırası: ' + robust_siralar + ' Tüm geliştirme '
         'kümesindeki nihai seçimde ise otomatik adaylar arasında en yüksek ortalamayı ' + r_tumdev_en_iyi + ' (' +
         SCALER_ADI[r_scaler[r_tumdev_en_iyi]] + ', ' + f3(r_tumdev[r_tumdev_en_iyi]) + ') aldı. Sıralama veri '
         'bölünmesine göre değişiyor ve farklar SD\'den küçük; RobustScaler\'ın daha düşük AP verdiği tutarlı '
         'biçimde gösterilemiyor. Bu adaylar başka ayarlarda da farklı olduğu için karşılaştırma kontrollü de değil.</p>')
g.append('<p><b>Süreler ve uyarılar:</b> Manuel adaylarda bir SGD eğitimi ortalama ' + f2(sgd_m['ort_sure_sn']) +
         ' sn, bir AdamW eğitimi ' + f2(adamw_m['ort_sure_sn']) + ' sn sürdü; fark SGD\'nin daha fazla epoch çalışmasından '
         '(ortalama ' + format(sgd_m['ort_durma_epoch'], '.0f') + ' epoch\'a karşı ' + format(adamw_m['ort_durma_epoch'], '.0f') +
         ') kaynaklanıyor. ' + str(n_ic_egitim) + ' iç CV eğitiminden 150 epoch sınırına ulaştığı için uyarı verenlerin sayısı ' +
         str(uyari_sayisi) + ' (M3: ' + str(m3_uyari) + '); sayısal hata veren eğitim olmadı. Deneyler GPU olmadan, Intel Core i5-6300U işlemcili '
         '(4 mantıksal çekirdek, 8 GB RAM) bir dizüstü bilgisayarda çalıştırıldı.</p>')
g.append(sekil('nested_egitim_egrileri.png', 'Dış kat yeniden eğitimleri: eğitim (fit) kaybı, erken durdurma izleme kaybı ve epoch bazında öğrenme oranı.', 100))

g.append('<h2>6. Nested CV bulguları</h2>')
g.append('<p>Tablo 5 her dış kattaki ham sonuçları, Tablo 6 ve Şekil 9 üç dış katın ortalama ± örnek standart sapmasını '
         '(n = 3) verir. Manuel aramanın dış katlarda seçtiği adaylar sırasıyla ' + secilenler_m +
         ', otomatik aramanınkiler ' + secilenler_o + ' oldu.</p>')
g.append(tablo(t_dis, 'Manuel arama, otomatik arama ve referans modellerin her dış kattaki sonuçları (eşik = 0.50).', 'kucuk'))
g.append(tablo(t_dis_ozet, 'Dış CV özeti: ortalama ± SD (n = 3 dış kat). Süre: arama ve yeniden eğitimin dış kat başına ortalaması.', 'kucuk'))
g.append(sekil('nested_dis_cv_karsilastirma.png', 'Dış CV sonuçları: arama yöntemleri ve referans modeller (ortalama ± SD, n = 3).', 88))
g.append('<p><b>Yorum.</b> (1) Üç öğrenen yöntem de çoğunluk sınıfı modelinin çok üzerinde: manuel aramanın AP değeri onun ' + format(ap_kati, '.1f') + ' katı. Accuracy '
         'dört yöntemde de ' + f2(acc_min) + '–' + f2(acc_max) + ' olduğu için ayırt edici değil. (2) Manuel ve otomatik arama arasında fark yok: AP ' +
         pm(d_man['AP_ort'], d_man['AP_sd']) + ' ve ' + pm(d_oto['AP_ort'], d_oto['AP_sd']) + '; ROC-AUC ikisinde de ' +
         f3(d_man['ROC_AUC_ort']) + '. Aynı aday bütçesiyle aynı performansa ulaşıldı; otomatik arama, küçük batch size '
         'kullanan adaylar yüzünden daha uzun sürdü. (3) MLP, LogisticRegression\'ı geçemedi: LogisticRegression AP = ' +
         pm(d_lr['AP_ort'], d_lr['AP_sd']) + ', F1 = ' + pm(d_lr['F1_ort'], d_lr['F1_sd']) + '. Farkların hepsi katlar arası '
         'SD\'nin içinde. (4) Kat etkisi yöntem etkisinden büyük: aynı dış katta üç yöntemin AP değerleri arasındaki fark en çok ' +
         f3(ayni_kat_fark) + ' iken, aynı yöntemin dış katlar arasındaki AP farkı ortalama ' + f3(katlar_arasi_fark) +
         '. (5) 0.50 eşiğinde bütün modeller temkinli: Sensitivity ' + f2(sens_min) + '–' + f2(sens_max) +
         ', Specificity ' + f2(spec_min) + '–' + f2(spec_max) + '.</p>')
g.append('<p><b>Sınırlama.</b> Üç dış kat bağımsız tekrarlar değildir; eğitim kümeleri örtüşür. SD bir güven aralığı olarak '
         'yorumlanmamalıdır ve üç kat, belirsizliği ancak sınırlı ölçüde temsil eder. Dış CV sonuçları arama '
         '<i>yöntemlerinin</i> genelleme performansını gösterir; nihai konfigürasyon bu sonuçlara bakılarak seçilmedi.</p>')

g.append('<h2>7. Bağımsız test</h2>')
g.append('<p><b>Nihai seçim.</b> Tüm geliştirme kümesinde 3 katlı iç CV yeniden çalıştırıldı (36 eğitim; Tablo 3 ve 4\'ün '
         '"Tüm geliştirme" sütunu). Manuel aramada ' + ns_m['kod'] + ' (AP = ' + pm(ns_m['ic_AP_ort'], ns_m['ic_AP_sd']) +
         '), otomatik aramada ' + ns_o['kod'] + ' (AP = ' + pm(ns_o['ic_AP_ort'], ns_o['ic_AP_sd']) +
         ') seçildi. Önceden tanımlanmış kurala (iç CV ortalama AP değeri yüksek olan; eşitlikte manuel) göre nihai '
         'konfigürasyon <b>' + NIHAI_KOD + '</b> oldu: optimizer = ' + cfg['optimizer'] + ', gizli katman = ' +
         str(tuple(cfg['hidden'])) + ', aktivasyon = ' + cfg['activation'] + ', LR = ' + format(cfg['lr'], '.5f') +
         ', weight decay = ' + format(cfg['weight_decay'], 'g') + ', batch size = ' + str(cfg['batch_size']) +
         ', scaler = ' + cfg['scaler'] + ', dropout = ' + str(cfg['dropout']) + ', kırpma = ' +
         ('açık' if cfg['clip'] else 'kapalı') + '; ' + str(nihai['parametre_sayisi']) + ' parametre, ' +
         str(nihai['girdi_boyutu']) + ' girdi. İki aday arasındaki fark SD\'nin çok altında; ayrıca ' + NIHAI_KOD +
         ' nested CV\'nin hiçbir dış katında seçilmemişti. Seçim kurala uygun, ama gürültü düzeyinde bir farka dayanıyor.</p>')
g.append('<p><b>Kilitleme.</b> Nihai konfigürasyon, geliştirme kümesinden ayrılan %15\'lik izleme alt kümesiyle ve önceden '
         'belirlenmiş üç seed ile (' + ', '.join([str(s) for s in nihai['seedler']['nihai_model_seedleri']]) +
         '; ana model: ' + str(nihai['seedler']['ana_seed']) + ') eğitildi. Model ağırlıkları, öğrenilmiş dönüşüm '
         'istatistikleri, en iyi epoch\'lar (' + ', '.join([str(v) for v in nihai['en_iyi_epoch'].values()]) +
         ') ve karar eşiği (0.50) kaydedildi. Üç modelin ve referansların test olasılıkları ile sınıf tahminleri, etiket '
         'sütunu içermeyen <i>test_predictions_locked.csv</i> dosyasına yazıldı ve ayrı bir commit ile kaydedildi. '
         'Notebook, bu commit bulunmadan test etiketlerini okumayacak biçimde yazıldı; metrikler kilitli dosyadaki '
         'tahminlerle hesaplandı. Veri seti kamuya açık olduğu için bu kayıt kör test garantisi vermez; deneyin zaman '
         'sırasını gösterir.</p>')
g.append(tablo(t_test, 'Bağımsız test metrikleri (' + str(n_test) + ' gözlem, ' + str(n_test_poz) +
               ' pozitif; eşik = 0.50) ve 1.000 tekrarlı bootstrap %95 yüzdelik güven aralıkları.', 'kucuk'))
g.append(tablo(t_seed, 'Üç ağırlık başlangıç seed\'inin ayrı test sonuçları ve betimsel ortalama ± SD.', 'kucuk'))
g.append('<div class="ikili">' + sekil('test_karisiklik_matrisleri.png', 'Bağımsız test karışıklık matrisleri: MLP ve LogisticRegression.', 96) +
         sekil('test_roc_pr_egrileri.png', 'Bağımsız test ROC ve Precision–Recall eğrileri: MLP ve LogisticRegression.', 100) + '</div>')
g.append('<p><b>Yorum (Tablo 7, Şekil 10 ve 11).</b> Ana MLP modeli AP = ' + ga(t_mlp, 'AP') + ', ROC-AUC = ' + ga(t_mlp, 'ROC_AUC') +
         ', F1 = ' + ga(t_mlp, 'F1') + ' verdi. LogisticRegression için AP = ' + ga(t_lr, 'AP') + ', ROC-AUC = ' +
         ga(t_lr, 'ROC_AUC') + ', F1 = ' + ga(t_lr, 'F1') + '. İki modelin ROC eğrileri üst üste; AP\'de MLP öndedir, ama güven '
         'aralıkları büyük ölçüde örtüşüyor. MLP\'nin LogisticRegression\'dan üstün olduğu bu testle gösterilemiyor. '
         'İki model de ' + str(n_test_poz) + ' pozitifin ' + str(tp) + '\'sini yakalıyor; fark False Positive sayısında '
         '(MLP ' + str(fp) + ', LogisticRegression ' + str(int(t_lr['FP'])) + '). Güven aralıkları geniş; çünkü testte '
         'yalnızca ' + str(n_test_poz) + ' pozitif var. Yeniden örneklemelerin hiçbirinde tek sınıf çıkmadı.</p>')
g.append('<p><b>Seed kararlılığı (Tablo 8).</b> Üç seed için AP ortalaması ' + f3(seed_ort['AP']) + ' (SD ' +
         f3(seed_sd['AP']) + '), ROC-AUC ortalaması ' + f3(seed_ort['ROC_AUC']) + ' (SD ' + f3(seed_sd['ROC_AUC']) +
         '). Eşiğe bağlı metrikler ve karışıklık matrisi üç seed\'de birebir aynı. Seed kaynaklı değişkenlik, test '
         'kümesinin küçüklüğünden kaynaklanan belirsizliğin çok altında. Ana sonuç olarak önceden ilan edilen birincil '
         'seed raporlandı; en iyi test seed\'i seçilmedi.</p>')

g.append('<h2>8. Tartışma</h2>')
g.append(tablo(t_hata, 'Hata analizi: ana MLP modelinin dört sonuç grubunun betimsel özellikleri (bağımsız test).', 'kucuk'))
g.append('<p><b>Hata analizi (Tablo 9).</b> Ana modelde False Positive = ' + str(fp) + ', False Negative = ' + str(fn) +
         '; pozitiflerin %' + format(100 * fn / n_test_poz, '.0f') + '\'i kaçırılıyor. "yes" tahmini alan ' + str(tp + fp) +
         ' gözlemin tamamında <i>pdays</i> 999\'dan farklı, "no" tahmini alanların tamamında <i>pdays</i> = 999. Yani 0.50 '
         'eşiğinde model fiilen tek bir kural uyguluyor: daha önce temas kurulmuş ve gün sayısı kayıtlıysa "yes". '
         'Olası neden, nihai konfigürasyonun RobustScaler kullanmasıdır: <i>pdays</i> için IQR = 0 olduğundan bu özellik '
         'ölçeklenmeden kalıyor (medyan 999 çıkarıldığı için 999 → 0, gerçek gün değerleri → gün sayısı − 999) ve ağın '
         'çıktısına hâkim oluyor. Bu durum '
         'keşifsel analizde öngörülmüştü (H4), ama iç CV AP değeri bu adayı cezalandırmadı; çünkü AP sıralamayı ölçer ve '
         'bu kural pozitifleri sıralamada üste taşır. False Positive\'lerde <i>poutcome</i> = success oranı %' +
         format(100 * h_fp['poutcome_success_orani'], '.0f') + ': bunlar önceki kampanyada '
         'olumlu yanıt vermiş ama bu kez reddetmiş müşteriler. False Negative\'lerde bu oran %' +
         format(100 * h_fn['poutcome_success_orani'], '.0f') + '; yani geçmiş kampanya başarısı kaydı olmayan müşteriler. '
         'Model bunlara True Negative\'lerden daha yüksek olasılık veriyor (ortalama ' + f2(h_fn['olasilik_ort']) +
         ' ve ' + f2(h_tn['olasilik_ort']) + '), ama 0.50 eşiğinin altında kalıyorlar.</p>')
g.append('<p><b>Hiperparametre etkileri.</b> Kontrollü karşılaştırmalarda yalnızca iki etki net: daha büyük ağ daha erken '
         'aşırı öğreniyor (H2) ve aynı öğrenme oranında SGD + Momentum çok daha yavaş yakınsıyor (H3). Ölçekleme, '
         'optimizer türü (Adam ve AdamW) ve scheduler\'ın AP üzerindeki etkisi katlar arası değişkenlikten küçük. '
         '<b>Optimizer davranışı.</b> Manuel adaylarda (öğrenme oranı 0.001) Adam ve AdamW\'nin ortalama en iyi epoch\'u ' +
         format(adam_m.min(), '.0f') + '–' + format(adam_m.max(), '.0f') + ' arasında, SGD + Momentum\'unki ' +
         format(sgd_m_epoch.min(), '.0f') + '–' + format(sgd_m_epoch.max(), '.0f') + ' arasında; SGD\'nin ' +
         str(n_m3_egitim) + ' eğitiminden 150 epoch sınırına ulaşanların sayısı ' + str(m3_uyari) +
         '. Otomatik aramada SGD için daha yüksek bir öğrenme oranı aralığı kullanılması bu yüzden gereklidir. '
         'Otomatik adaylarda ortalama en iyi epoch, çekilen öğrenme oranı ve batch size\'a bağlı olarak ' +
         format(oto_epoch.min(), '.0f') + '–' + format(oto_epoch.max(), '.0f') + ' arasında değişti. '
         '<b>Aşırı öğrenme.</b> Erken durdurma ve en iyi ağırlıkların geri '
         'yüklenmesi sayesinde aşırı öğrenme sonuçlara yansımadı; izleme kaybı eğrileri bunu gösteriyor (Şekil 8). '
         '<b>Gereksiz karmaşıklık.</b> LogisticRegression bir dış katta ortalama ' + f2(lr_sure) + ' sn\'de eğitildi; '
         'manuel aramanın seçtiği MLP\'nin yeniden eğitimi ortalama ' + f2(mlp_sure) + ' sn, aramanın tamamı dış kat başına ' +
         f2(d_man['toplam_sure_sn_ort']) + ' sn sürdü. Dış CV AP değerleri ise aynı düzeyde; bu veride '
         'MLP\'nin ek kapasitesi bir kazanç sağlamadı.</p>')
g.append('<p><b>Genelleme: dış CV, iç CV seçimi ve test.</b> Dış CV (otomatik arama yöntemi) AP = ' +
         pm(d_oto['AP_ort'], d_oto['AP_sd']) + ', nihai konfigürasyonun tüm geliştirme kümesindeki iç CV AP değeri ' +
         pm(ns_o['ic_AP_ort'], ns_o['ic_AP_sd']) + ' ve bağımsız test AP değeri ' + ga(t_mlp, 'AP') +
         '. Üç değer birbiriyle tutarlı; geliştirme ile test arasında aşırı uyum veya veri sızıntısına işaret edecek bir '
         'düşüş yok. Bu üç sonuç farklı soruları yanıtlar: dış CV bir arama yönteminin, iç CV seçilen konfigürasyonun '
         '(seçime bağlı iyimserlikle), test ise kilitlenen tek modelin performansıdır.</p>')
g.append('<p><b>Sınırlamalar.</b> (1) Test kümesi küçük (' + str(n_test_poz) + ' pozitif); güven aralıkları geniş. '
         '(2) Üç kat az; SD belirsizliği sınırlı ölçüde temsil ediyor ve hiperparametre seçimi kararsız. (3) Veride '
         'müşteri kimliği ve tarih yok; bölme rastgele. Ekonomik göstergeler görüşmenin dönemini yansıttığı için '
         'sonuçlar farklı bir zaman dönemine veya farklı müşterilere genellemeyi kanıtlamaz. (4) Sınıf dengesizliği '
         'nedeniyle 0.50 eşiği düşük Sensitivity veriyor; eşik baştan sabitlendi ve test sonuçlarına bakılarak '
         'değiştirilmedi. (5) Arama bütçesi küçük (6 + 6 aday) ve her eğitimde tek bir ağırlık başlangıç seed\'i '
         'kullanıldı. (6) Örnek ağırlıklandırma, eşik araması ve kalibrasyon analizi yapılmadı.</p>')

g.append('<h2>9. Sonuç</h2>')
g.append('<p>Görüşme öncesi bilinen özelliklerle kurulan MLP, çoğunluk sınıfı modelinden belirgin biçimde iyi bir sıralama '
         'üretiyor (test AP = ' + f3(t_mlp['AP']) + ', taban ' + f3(t_dum['AP']) + '), ancak doğrusal bir modelden ayırt '
         'edilemiyor. Manuel ve otomatik arama aynı bütçeyle aynı performansa ulaştı. İncelenen hiperparametrelerden '
         'yalnızca mimari büyüklüğünün (aşırı öğrenme hızı) ve SGD\'nin öğrenme oranının (yakınsama hızı) etkisi açıkça '
         'gözlendi; diğer farklar gürültü düzeyinde kaldı. Geliştirme aşamasındaki tahminler bağımsız testle tutarlı '
         'çıktı; bu, kat içi ön işleme ve nested CV protokolünün iyimser olmayan tahminler verdiğini gösteriyor. '
         'Nihai modelin 0.50 eşiğindeki kararları tek bir özelliğe dayanıyor ve pozitiflerin çoğunu kaçırıyor; pratik '
         'kullanım için eşik seçimi ve <i>pdays</i> özelliğinin kodlanması ayrıca ele alınmalıdır.</p>')

g.append('<h2>Kaynakça</h2><ol class="kaynak">'
         '<li>Moro, S., Rita, P. ve Cortez, P. (2014). Bank Marketing [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306</li>'
         '<li>Moro, S., Cortez, P. ve Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62, 22–31.</li>'
         '<li>Pedregosa, F. ve ark. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.</li>'
         '<li>scikit-learn. Common pitfalls and recommended practices: Data leakage. https://scikit-learn.org/stable/common_pitfalls.html</li>'
         '<li>scikit-learn. Cross-validation; Model selection; Classification metrics. https://scikit-learn.org/stable/</li>'
         '<li>Paszke, A. ve ark. (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems, 32.</li>'
         '<li>PyTorch. ReduceLROnPlateau. https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html</li>'
         '<li>Kingma, D. P. ve Ba, J. (2015). Adam: A method for stochastic optimization. International Conference on Learning Representations (ICLR).</li>'
         '<li>Loshchilov, I. ve Hutter, F. (2019). Decoupled weight decay regularization. International Conference on Learning Representations (ICLR).</li>'
         '<li>Bergstra, J. ve Bengio, Y. (2012). Random search for hyper-parameter optimization. Journal of Machine Learning Research, 13, 281–305.</li>'
         '</ol>')

STIL = '''
@page { size: A4; margin: 17mm 16mm 17mm 16mm; }
body { font-family: Cambria, "Times New Roman", serif; font-size: 10.3pt; line-height: 1.33; color: #000; }
h1 { font-size: 17pt; text-align: center; margin: 14mm 0 10mm 0; line-height: 1.25; }
h2 { font-size: 12.5pt; margin: 9pt 0 4pt 0; }
p { margin: 0 0 5pt 0; text-align: justify; }
.kapak { text-align: center; page-break-after: always; padding-top: 45mm; }
.kapak p { text-align: center; margin-bottom: 7pt; font-size: 11.5pt; }
.kapak .ders { font-size: 13pt; }
.kapak .yazar { font-size: 14pt; font-weight: bold; margin-top: 16mm; }
.tablo, .sekil { page-break-inside: avoid; margin: 6pt 0 8pt 0; }
.sekil { text-align: center; }
.baslik { font-size: 9.3pt; text-align: left; margin: 2pt 0 3pt 0; }
.sekil .baslik { text-align: center; }
table.t { border-collapse: collapse; width: 100%; font-size: 8.8pt; }
table.t th { border-top: 1.2px solid #000; border-bottom: 1px solid #000; padding: 2px 4px; text-align: left; }
table.t td { border-bottom: 0.5px solid #bbb; padding: 2px 4px; text-align: left; vertical-align: top; }
table.kucuk { font-size: 7.6pt; }
table.kucuk th, table.kucuk td { padding: 1.5px 3px; }
.ikili { display: flex; gap: 8px; align-items: flex-start; }
.ikili .sekil { flex: 1; }
ol.kaynak { font-size: 9.3pt; padding-left: 18px; }
ol.kaynak li { margin-bottom: 2pt; }
'''

html = ('<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8"><title>Teknik Rapor</title><style>' + STIL +
        '</style></head><body>' + '\n'.join(g) + '</body></html>')

cikti = os.path.join(KOK, 'report', 'report.html')
with open(cikti, 'w', encoding='utf-8') as f:
    f.write(html)
print('Yazıldı:', cikti)
print('Tablo sayısı:', tablo_no[0], '| Şekil sayısı:', sekil_no[0])
