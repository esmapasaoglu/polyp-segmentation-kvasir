# 🩺 Kolonoskopide Polip Segmentasyonu (Kvasir-SEG)

<p align="center">
  <img src="docs/figures/hero.png" width="900" alt="Kolonoskopi görüntüsü, uzman maskesi ve model tahmini"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/segmentation--models--pytorch-U--Net%20%7C%20U--Net%2B%2B-6f42c1"/>
  <img src="https://img.shields.io/badge/Albumentations-augmentasyon-orange"/>
  <img src="https://img.shields.io/badge/Colab-hazır-F9AB00?logo=googlecolab&logoColor=white"/>
  <img src="https://img.shields.io/badge/test%20Dice-0.892-2ea44f"/>
</p>

Kolonoskopi görüntülerinde polipleri **piksel düzeyinde** işaretleyen, eğitimden değerlendirmeye ve çıkarıma kadar
uçtan uca, tekrarlanabilir bir derin öğrenme hattı.

## 📌 Problem

Kolorektal kanser dünyada en sık görülen üçüncü kanserdir ve vakaların büyük kısmı **adenomatöz poliplerden** gelişir.
Kolonoskopi altın standarttır, ancak art arda iki kolonoskopi yapılan (tandem) çalışmalar adenomların **yaklaşık
dörtte birinin** ilk muayenede gözden kaçabildiğini gösteriyor; küçük, düz veya mukozayla aynı renkteki polipler en sık kaçırılanlardır.

Bu proje, hekime "ikinci göz" olacak bir model geliştirir: her kareyi analiz edip polip bölgesini maskeyle işaretler.
Sınırları doğru çıkarmak; polip boyutu ölçümü, rezeksiyon planlaması ve raporlama için de gereklidir.

> ⚠️ Bu bir araştırma/portföy projesidir; klinik kullanım için onaylanmış bir tıbbi cihaz değildir.

## 🗂️ Veri seti

[**Kvasir-SEG**](https://datasets.simula.no/kvasir-seg/) (Jha vd., 2020) — Norveç'teki Vestre Viken hastanelerinde
toplanmış **1000** kolonoskopi görüntüsü ve gastroenterologlarca doğrulanmış piksel maskeleri.

| Özellik | Değer |
|---|---|
| Görüntü sayısı | 1000 (JPEG) |
| Çözünürlük | genişlik 332–1920, yükseklik 352–1072 piksel (değişken) |
| Polip alanı | görüntünün %0,5'i ile %81'i arası, medyan %11,4 · görüntülerin %20'sinde polip alanı %5'in altında |
| Bölünme | **800 / 100 / 100** (train / val / test), sabit tohum `42`, [`splits/`](splits) klasöründe sürümlü |

Bölünme dosyaları depoya eklendi; böylece herkes **aynı test görüntüleriyle** karşılaştırma yapabilir.

## 🧠 Yöntem ve mimari seçimi

```mermaid
flowchart LR
    A[Kolonoskopi karesi] --> B[Yeniden boyutlandırma<br/>+ ImageNet normalizasyonu]
    B --> C[ResNet-34 kodlayıcı<br/>ImageNet ön eğitimli]
    C --> D{Kod çözücü}
    D -->|U-Net| E[Atlamalı bağlantılar]
    D -->|U-Net++| F[İç içe yoğun<br/>atlamalı bağlantılar]
    E --> G[Sigmoid olasılık haritası]
    F --> G
    G --> H[Eşik 0.5 → ikili maske<br/>orijinal çözünürlüğe ölçekleme]
```

**Neden U-Net?** Medikal segmentasyonun standart temel modeli. Kodlayıcı-kod çözücü yapısı ve atlamalı
bağlantılar, az veriyle (800 görüntü) hem bağlamı hem ince sınırları öğrenebilir.

**Neden U-Net++?** Kodlayıcı ve kod çözücü arasındaki **anlamsal boşluğu** iç içe yoğun bağlantılarla kapatır.
Bu tasarım özellikle sınırların belirsiz olduğu durumlarda (düz polipler, parlama, mukoza ile benzer renk)
fayda sağlar. Bedeli daha fazla hesap ve daha yavaş çıkarımdır; bu projede bu takası **ölçtüm**.

**Neden ön eğitimli ResNet-34?** Az veriyle sıfırdan eğitim aşırı öğrenmeye çok açıktır. ImageNet ağırlıkları kenar ve
doku öznitelikleri sağlar. ResNet-34, doğruluk ve hız arasında iyi bir dengedir. Kodlayıcıya kod çözücüden
**3 kat düşük öğrenme oranı** verilerek ön eğitimli öznitelikler korunur.

**Kayıp fonksiyonu: Dice + BCE (0.5 / 0.5).** BCE piksel düzeyinde kararlı gradyan sağlar. Dice ise polip/arka plan
**dengesizliğine** dayanıklıdır ve doğrudan değerlendirme metriğini optimize eder. Bu sayede küçük polipler de
cezalandırılır.

**Augmentasyon:** yatay/dikey çevirme, 90° döndürme, ölçek/öteleme/döndürme, renk oynatma ve hafif bulanıklık.
Endoskopide kamera yönü keyfidir ve ışık koşulları değişkendir, bu yüzden bu dönüşümler gerçekçi varyasyonu taklit eder.

**Eğitim:** AdamW, kosinüs öğrenme oranı azaltımı, CUDA'da karma hassasiyet (AMP), doğrulama Dice'ına göre en iyi
ağırlıkları saklama ve erken durdurma.

## 📊 Sonuçlar

Test kümesi: **100 görüntü** (eğitimde ve model seçiminde hiç kullanılmadı). Metrikler **her görüntü için ayrı
hesaplanıp ortalaması alınır** (Kvasir-SEG literatüründeki gibi) ve tahmin **orijinal çözünürlüğe** ölçeklenerek
ölçülür.

| Model | Dice | IoU | Precision | Recall | Küçük polip Dice<br/>(alan < %5, n=18) | Parametre | CPU gecikmesi | Eğitim süresi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **U-Net** · ResNet-34 | **0.892** ± 0.144 | 0.827 ± 0.174 | 0.892 | 0.914 | 0.874 | 24.4 M | 173 ms | 118 dk |
| **U-Net++** · ResNet-34 | **0.892** ± 0.148 | 0.829 ± 0.182 | 0.897 | 0.922 | 0.900 | 26.1 M | 372 ms | 221 dk |

**Eşleştirilmiş karşılaştırma (aynı 100 test görüntüsü):** U-Net++ − U-Net Dice farkı **+0.0004**, %95 bootstrap güven aralığı **[-0.015, +0.015]**, Wilcoxon p = 0.20. U-Net++ görüntülerin 59'unda daha iyi. Ortalama farkın güven aralığı sıfırı içeriyor, yani iki model istatistiksel olarak **ayırt edilemiyor**. U-Net++ ise CPU'da **2.2 kat daha yavaş**.

<sub>Bu sonuçlar GPU'suz bir dizüstü bilgisayarda, CPU'ya uyarlanmış ayarlarla üretildi: 224×224 giriş, 10 epoch, batch 8. Gecikme, 224×224 tek görüntü için 4 iş parçacığında ölçülen medyandır. Eğitim süresi, aynı makinede eşzamanlı çalışan başka bir deney nedeniyle şişkindir. Depodaki yapılandırmalar ve Colab defteri tam ayarları kullanır: 256×256, 40 epoch, erken durdurma. Doğrulama Dice'ı 10. epoch'ta hâlâ artıyordu (U-Net en iyi epoch 9, U-Net++ 10). Bu yüzden tam ayarlarla daha yüksek skorlar beklenir.</sub>

<p align="center"><img src="docs/figures/training_curves.png" width="850" alt="Eğitim eğrileri"/></p>

### Görsel sonuçlar — en iyi tahminler (U-Net++)

<p align="center"><img src="docs/figures/best_examples.png" width="850" alt="En iyi tahminler"/></p>

### Hata analizi — en zor örnekler

<p align="center"><img src="docs/figures/worst_examples.png" width="850" alt="En zor örnekler"/></p>

**Gözlemler:**

- **Ortalamayı birkaç zor görüntü aşağı çekiyor.** Medyan Dice 0.945 (U-Net) ve
  0.946 (U-Net++). Bu değerler ortalamadan ~5 puan yüksek. Her iki modelde de yalnızca
  3 görüntüde Dice 0.5'in altında kalıyor. En kötü dört örnekten üçü iki modelde
  **ortak**. Yani bu hatalar mimariden değil, verinin kendisindeki zorluktan kaynaklanıyor.
- **Ekran kenarındaki küçük polipler (1. satır).** Polip, endoskop konum göstergesinin (sol alttaki siyah kutu) hemen yanında
  ve görüntünün kenarında. Görseldeki U-Net++ polipi buluyor ama üstteki **ışık parlamasını**
  da polip sanıyor. U-Net ise bu polipi tamamen kaçırıyor (Dice 0).
- **Belirsiz etiketler (2. satır).** Görüntüde polibe benzeyen birden çok kabarık yapı ve dışkı kalıntısı var. Uzman yalnızca
  birini işaretlemiş, modeller ise tüm bölgeyi işaretliyor. Bu, modelin yanlışından çok **etiket belirsizliğine** işaret ediyor.
- **Yan yana iki polip (3. satır).** Modeller iki lobdan yalnızca birini buluyor. Sol kenardaki kırmızı ve parlak mukozayı ise
  yanlış pozitif olarak işaretliyor.
- **Küçük poliplerde U-Net++ avantajı.** Alanı görüntünün %5'inden küçük 18 test polibinde U-Net++ Dice'ı
  0.900, U-Net'inki ise 0.874. Bu
  fark, yoğun atlamalı bağlantıların ince ayrıntıları koruduğu hipotezi ile tutarlı. Ancak örnek sayısı küçük olduğundan kesin
  bir sonuç değil, sonraki deneyler için bir yön.

**Pratik sonuç:** Bu ayarlarda U-Net, U-Net++ ile aynı doğruluğu yarı gecikmeyle veriyor. Gerçek zamanlı video (≥25 FPS)
hedefinde U-Net daha mantıklı başlangıç noktası. Küçük poliplerin kritik olduğu, gecikmenin önemsiz olduğu ikinci
okuma senaryolarında U-Net++ denenmeye değer.

## 🚀 Kurulum ve çalıştırma

### Google Colab (önerilen, GPU)

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/esmapasaoglu/polyp-segmentation-kvasir/blob/main/notebooks/colab_train.ipynb)

Defter; depoyu klonlar, bağımlılıkları kurar, veriyi indirir, iki modeli **tam ayarlarla** (256×256, 40 epoch, AMP) eğitir,
test eder ve görselleri üretir.

### Yerel

```bash
git clone https://github.com/esmapasaoglu/polyp-segmentation-kvasir.git
cd polyp-segmentation-kvasir
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Veri (~46 MB) + sabit bölünme
python scripts/download_data.py --out data

# 2) Eğitim
python scripts/train.py --config configs/unet_r34.yaml
python scripts/train.py --config configs/unetpp_r34.yaml
#    Ayarları komut satırından ezebilirsiniz:
python scripts/train.py --config configs/unet_r34.yaml --set train.epochs=10 data.image_size=224

# 3) Test kümesinde değerlendirme (metrics.json, per_image.csv, örnek görseller)
python scripts/evaluate.py --checkpoint runs/unet_r34/best.pth --split test --out results/unet_r34

# 4) Hız ölçümü ve karşılaştırma tablosu
python scripts/benchmark.py --checkpoint runs/unet_r34/best.pth --out results/unet_r34/benchmark.json
python scripts/compare.py --runs unet_r34 unetpp_r34
python scripts/significance.py --a results/unet_r34 --b results/unetpp_r34

# 5) Kendi görüntülerinizde çıkarım (maske + kaplama)
python scripts/predict.py --checkpoint runs/unetpp_r34/best.pth --input goruntuler/ --out tahminler/
```

### Testler

```bash
pytest -q
```

Testler; metriklerin bilinen örneklerdeki doğruluğunu (ör. Dice = 2·IoU / (1 + IoU)), kaybın türevlenebilirliğini,
bölünmenin ayrık ve deterministik olduğunu, augmentasyon sonrası maskenin ikili kaldığını ve modellerin çıktı
boyutlarını doğrular.

## 📁 Proje yapısı

```
polyp-segmentation-kvasir/
├── configs/                 # Deney yapılandırmaları (YAML)
│   ├── unet_r34.yaml
│   └── unetpp_r34.yaml
├── splits/                  # Sabit train/val/test listeleri (tekrarlanabilirlik)
├── src/polypseg/
│   ├── config.py            # Tip güvenli yapılandırma (dataclass) + komut satırı ezme
│   ├── data.py              # Veri kümesi, bölünme, augmentasyonlar
│   ├── models.py            # Mimari fabrikası, katmanlı öğrenme oranı
│   ├── losses.py            # Dice + BCE
│   ├── metrics.py           # Görüntü başına Dice / IoU / precision / recall
│   ├── engine.py            # Eğitim ve değerlendirme döngüleri
│   ├── visualize.py         # TP/FP/FN hata haritaları
│   └── utils.py             # Tohum, cihaz seçimi
├── scripts/                 # download_data, train, evaluate, predict, benchmark, compare,
│                            # significance (eşleştirilmiş test), make_hero
├── tests/                   # pytest birim testleri
├── notebooks/colab_train.ipynb
├── results/                 # Test metrikleri (JSON/CSV)
└── docs/figures/            # README görselleri
```

## 🔭 Geliştirme fikirleri

- **Test zamanı augmentasyonu (TTA)** ve U-Net / U-Net++ topluluğu (ensemble)
- Transformer tabanlı kodlayıcılar (SegFormer, PVT) ile karşılaştırma
- Dış veri setlerinde genelleme testi (CVC-ClinicDB, ETIS-Larib)
- ONNX / TensorRT dışa aktarımı ile gerçek zamanlı video çıkarımı
- Sınır odaklı kayıplar (boundary / Hausdorff) ile ince yapıların iyileştirilmesi

## 📚 Kaynaklar

- Jha, D. vd. *Kvasir-SEG: A Segmented Polyp Dataset.* MMM 2020.
- Ronneberger, O. vd. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- Zhou, Z. vd. *UNet++: A Nested U-Net Architecture for Medical Image Segmentation.* DLMIA 2018.
- He, K. vd. *Deep Residual Learning for Image Recognition.* CVPR 2016.

Veri seti yalnızca araştırma ve eğitim amaçlıdır; depoda veri bulunmaz, yalnızca türetilmiş sonuç görselleri vardır.
Kullanımda Kvasir-SEG makalesine atıf yapılmalıdır.
