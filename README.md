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

## 🛡️ Güvenilirlik analizi: model yanıldığını biliyor mu?

Klinikte yalnızca ortalama Dice yetmez; hekimin hangi tahmine güvenip hangisini kontrol etmesi gerektiğini bilmesi
gerekir. Bu bölüm yeni model eğitmez. Yukarıdaki iki modeli kullanarak üç soruyu yanıtlar:

1. **Kalibrasyon:** Model "%80 polip" dediğinde, o piksellerin gerçekten %80'i polip mi?
2. **Hata yakalama:** Uzman maskesi olmadan, kötü segmentasyonlar önceden ayıklanabilir mi?
3. **Bozulmaya dayanıklılık:** Bulanık, karanlık, gürültülü veya parlamalı karelerde bu güvenilirlik korunuyor mu?

<p align="center"><img src="docs/figures/reliability/hero.png" width="900" alt="Belirsizliğe göre sıralanmış test görüntüleri"/></p>

<sub>Test görüntüleri belirsizliğe göre sıralanıp %5, %50, %90 ve %100 noktalarındaki örnekler gösterildi; elle seçilmedi.
Alt satır, 8 tahminin (2 model × 4 çevirme) piksel bazında standart sapmasıdır. Belirsizlik, güvenilir tahminlerde
yalnızca sınırda ince bir çizgidir. Model yanıldığında ise yanlış bölgenin tamamına yayılır.</sub>

**Kurulum:**

- **Değerlendirilen tahminler:** U-Net, U-Net++, test zamanı augmentasyonu (TTA: yatay, dikey ve her iki yönde çevirme) ve
  iki modelin ortalaması (topluluk).
- **Belirsizlik skorları:** ortalama entropi, alana göre normalize entropi, 1 − beklenen Dice, TTA uyuşmazlığı, topluluk
  uyuşmazlığı ve ikisinin birleşimi. Uyuşmazlık, ikili maskeler arasındaki ortalama 1 − Dice'tır. "Beklenen Dice" ise
  modelin kendi olasılıklarına göre beklediği Dice'tır ve tek geçişte, ek maliyetsiz hesaplanır.
- **Hata tanımı:** Dice < 0,8. Bu eşik sonuçlar görülmeden önce sabitlendi. Skorlar hep aynı tahmini, yani tek U-Net'i
  puanlar; böylece yalnızca güvenilirlik sinyali karşılaştırılır.
- **Veri ayrımı:** Sıcaklık ve ret eşikleri yalnızca doğrulama kümesinde seçildi; test kümesi yalnızca raporlama için
  kullanıldı. Güven aralıkları 2000 bootstrap örneğiyle hesaplandı.

### 1 · Kalibrasyon

| Tahmin | Sıcaklık | Dice | ECE | Sınır ECE | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 1.00 | 0.889 | 0.0129 | 0.0726 | 0.0871 | 0.0250 |
| U-Net + sıcaklık | 1.43 | 0.889 | 0.0215 | 0.0346 | 0.0902 | 0.0241 |
| U-Net++ | 1.00 | 0.889 | 0.0194 | 0.0866 | 0.0982 | 0.0278 |
| U-Net++ + sıcaklık | 1.54 | 0.889 | 0.0193 | 0.0454 | 0.0933 | 0.0260 |
| U-Net + TTA | 1.00 | 0.898 | 0.0080 | 0.0534 | 0.0721 | 0.0208 |
| U-Net + TTA + sıcaklık | 1.26 | 0.898 | 0.0161 | 0.0297 | 0.0770 | 0.0208 |
| Topluluk | 1.00 | 0.895 | 0.0126 | 0.0638 | 0.0812 | 0.0241 |
| Topluluk + sıcaklık | 1.39 | 0.895 | 0.0188 | 0.0297 | 0.0841 | 0.0234 |
| Topluluk + TTA | 1.00 | 0.905 | 0.0066 | 0.0474 | 0.0693 | 0.0203 |
| Topluluk + TTA + sıcaklık | 1.25 | 0.905 | 0.0136 | 0.0243 | 0.0734 | 0.0204 |

<p align="center"><img src="docs/figures/reliability/reliability.png" width="780" alt="Güvenilirlik diyagramları"/></p>

- **Model aşırı güvenli.** Doğrulamada öğrenilen sıcaklık 1'den büyük (U-Net 1.43, U-Net++ 1.54). Yani
  olasılıklar olması gerekenden uçta: model "%90" dediğinde gerçek oran ~%65.
- **Tüm görüntü ECE'si yanıltıcı.** Piksellerin çoğu kolay arka plan olduğu için ECE zaten çok küçük (0.013).
  Sorun sınırdadır: uzman sınırının ±8 piksel çevresinde ECE 0.073. Bu yüzden asıl ölçüt **sınır ECE**'si.
- **Sıcaklık ölçekleme sınırdaki hatayı yarıya indiriyor** (0.073 → 0.035). Ama tüm görüntü ECE'si ve
  NLL testte hafifçe kötüleşiyor. Tek bir skaler, hem sınırı hem kolay arka planı aynı anda düzeltemiyor. Ayrıca
  doğrulama kümesi model seçiminde de kullanıldı; bu da doğrulama-test uyumsuzluğuna katkı veriyor olabilir.
- **TTA + topluluk hem doğruluğu hem kalibrasyonu iyileştiriyor.** Hiçbir ek eğitim olmadan Dice 0.889 →
  0.905 ve ham sınır ECE'si 0.047. Bedeli 8 kat çıkarım süresi.

### 2 · Kötü segmentasyonları önceden yakalamak

Test kümesindeki 100 görüntüden 16 tanesi başarısız (Dice < 0,8).

| Belirsizlik skoru | İleri geçiş | Hata AUROC [%95 GA] | Spearman (Dice ile) | AURC kazancı [%95 GA] | Dice @ %80 kapsama |
|---|---:|---:|---:|---:|---:|
| Ortalama entropi | 1 | 0.794 [0.67, 0.90] | -0.30 | 0.61 [0.44, 0.73] | 0.919 |
| Alana göre entropi | 1 | 0.842 [0.73, 0.94] | -0.63 | 0.79 [0.66, 0.87] | 0.928 |
| 1 − beklenen Dice | 1 | 0.880 [0.78, 0.96] | -0.72 | 0.84 [0.74, 0.90] | 0.935 |
| TTA uyuşmazlığı | 4 | 0.888 [0.76, 0.98] | -0.72 | 0.81 [0.62, 0.92] | 0.940 |
| Topluluk uyuşmazlığı | 2 | 0.905 [0.83, 0.97] | -0.73 | 0.84 [0.76, 0.90] | 0.930 |
| TTA + topluluk | 8 | 0.894 [0.79, 0.97] | -0.76 | 0.87 [0.77, 0.92] | 0.937 |

<sub>AURC kazancı: 0 = rastgele sıralama, 1 = gerçek hataya göre kusursuz sıralama.</sub>

<p align="center"><img src="docs/figures/reliability/risk_coverage.png" width="640" alt="Risk-kapsama eğrisi"/></p>

- **Basit entropi en zayıf sinyal** (AUROC 0.79). Büyük poliplerin sınırı da uzun olduğu için entropi büyük
  polipleri cezalandırıyor. Polip alanına bölmek bu sorunu büyük ölçüde gideriyor (0.84).
- **Tek geçişlik "beklenen Dice" neredeyse 8 geçişlik yöntemler kadar iyi** (AUROC 0.88, TTA + topluluk
  0.89). Güven aralıkları büyük ölçüde örtüşüyor: yalnızca 16 başarısız örnek var. Bu veriyle aralarında fark
  olduğu söylenemez, ama ek maliyet farkı kesin.
- **Pratik karşılığı:** En şüpheli %20 uzmana bırakıldığında, otomatik kabul edilen %80'in ortalama Dice'ı
  0.889 → 0.935 (beklenen Dice) / 0.940 (TTA). Kusursuz sıralama ile rastgele sıralama arasındaki
  açığın %84–87'i kapanıyor.

### 3 · Bozulmuş görüntülerde

Test görüntüleri dört gerçekçi bozulmayla (3 şiddet) yeniden puanlandı. Ret eşiği temiz doğrulama kümesinde, %80
kapsama için seçildi ve **değiştirilmeden** uygulandı. Yani sistem bozulmayı önceden görmedi.

<p align="center"><img src="docs/figures/reliability/shift.png" width="900" alt="Bozulma şiddetine göre Dice ve kapsama"/></p>

<sub>Kırmızı: tüm görüntülerde U-Net Dice'ı. Mavi: TTA + topluluk belirsizliğine göre kabul edilenlerde Dice.
Gri: kabul edilen oran.</sub>

| Bozulma | Şiddet | U-Net Dice | Başarısız | Reddedilen | Yakalanan başarısız | Kabul edilenlerde Dice |
|---|---:|---:|---:|---:|---:|---:|
| temiz | 0 | 0.889 | 16 | %17 | %69 | 0.933 |
| hareket bulanıklığı | 1 | 0.876 | 14 | %26 | %71 | 0.925 |
| hareket bulanıklığı | 2 | 0.775 | 33 | %52 | %88 | 0.907 |
| hareket bulanıklığı | 3 | 0.595 | 52 | %80 | %98 | 0.892 |
| düşük ışık | 1 | 0.891 | 16 | %19 | %69 | 0.930 |
| düşük ışık | 2 | 0.884 | 16 | %19 | %69 | 0.925 |
| düşük ışık | 3 | 0.869 | 16 | %28 | %75 | 0.927 |
| gürültü | 1 | 0.859 | 20 | %18 | %65 | 0.917 |
| gürültü | 2 | 0.796 | 29 | %45 | %83 | 0.904 |
| gürültü | 3 | 0.602 | 56 | %72 | %91 | 0.886 |
| parlama | 1 | 0.887 | 18 | %18 | %67 | 0.927 |
| parlama | 2 | 0.880 | 16 | %29 | %81 | 0.934 |
| parlama | 3 | 0.844 | 22 | %44 | %77 | 0.913 |

<sub>Ret skoru: 1 − beklenen Dice (tek geçiş). Diğer skorların tüm sütunları `results/reliability/shift.csv` dosyasında.</sub>

- **Model düşük ışığa dayanıklı, bulanıklık ve gürültüye değil.** En ağır düşük ışıkta Dice yalnızca
  2.1 puan düşüyor. Hareket bulanıklığında 0.60'e, gürültüde 0.60'e iniyor.
- **Ret mekanizması kendiliğinden devreye giriyor.** Bozulma arttıkça belirsizlik yükseliyor, daha çok görüntü uzmana
  gidiyor ve kabul edilenlerin kalitesi korunuyor. En ağır bulanıklıkta "beklenen Dice" görüntülerin %80'ini
  reddediyor, başarısızların %98'ini yakalıyor ve kabul edilenlerde Dice 0.89 kalıyor.
- **En ağır bozulmada örnekleme tabanlı skorlar zayıflıyor.** TTA ile kabul edilenlerin Dice'ı 0.74'e
  düşüyor. Çevirmeler bulanıklığı ortadan kaldırmadığı için tüm görünümler *aynı biçimde yanılıyor* ve aralarında
  uyuşmazlık çıkmıyor. TTA + topluluk tahmini de aynı nedenle burada tek modelden daha düşük Dice veriyor (0.54 / 0.60). Uyuşmazlık
  skorlarının kör noktası budur: hata ortaksa görünmez.

**Sınırlamalar:** Test kümesi 100 görüntü ve başarısız örnek sayısı az; skorlar arasındaki küçük farklar istatistiksel
olarak ayırt edilemiyor. Bozulmalar sentetik. Bu bölümdeki metrikler model çözünürlüğünde (224×224) hesaplandığı için
yukarıdaki tablodan (orijinal çözünürlük) binde birkaç farklıdır. Gerçek klinik videolar, farklı merkezler (ör.
CVC-ClinicDB) ve MC-dropout ile karşılaştırma doğal sonraki adımlardır.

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

# 6) Güvenilirlik analizi (configs/reliability.yaml içindeki checkpoint yollarını kendi eğitiminize göre ayarlayın)
python scripts/reliability/run_inference.py    # temiz + bozulmuş görüntülerde TTA logitleri (önbelleğe)
python scripts/reliability/analyze.py          # tablolar: results/reliability, grafikler: docs/figures/reliability
```

### Testler

```bash
pytest -q
```

Testler; metriklerin bilinen örneklerdeki doğruluğunu (ör. Dice = 2·IoU / (1 + IoU)), kaybın türevlenebilirliğini,
bölünmenin ayrık ve deterministik olduğunu, augmentasyon sonrası maskenin ikili kaldığını ve modellerin çıktı
boyutlarını doğrular. Güvenilirlik testleri ise bilinen aşırı güveni geri bulan sıcaklık ölçeklemeyi, ECE ve AUROC'un uç durumlarını, bozulmaların şiddetle artıp tekrarlanabilir olduğunu ve TTA görünümlerinin doğru geri hizalandığını doğrular.

## 📁 Proje yapısı

```
polyp-segmentation-kvasir/
├── configs/                 # Deney yapılandırmaları (YAML)
│   ├── unet_r34.yaml
│   ├── unetpp_r34.yaml
│   └── reliability.yaml     # güvenilirlik analizi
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
├── src/segtrust/             # Güvenilirlik analizi
│   ├── calibration.py       # ECE, sınır ECE, NLL, sıcaklık ölçekleme
│   ├── uncertainty.py       # Entropi, beklenen Dice, TTA/topluluk uyuşmazlığı
│   ├── selective.py         # AUROC, risk-kapsama, AURC, bootstrap
│   ├── corruptions.py       # Bulanıklık, düşük ışık, gürültü, parlama
│   └── inference.py         # Model yükleme, TTA
├── scripts/                 # download_data, train, evaluate, predict, benchmark, compare,
│                            # significance (eşleştirilmiş test), make_hero
│   └── reliability/         # run_inference, analyze
├── tests/                   # pytest birim testleri
├── notebooks/colab_train.ipynb
├── results/                 # Test metrikleri (JSON/CSV)
└── docs/figures/            # README görselleri
```

## 🔭 Geliştirme fikirleri

- Sınır bölgesine özgü kalibrasyon (ör. piksel konumuna bağlı sıcaklık) ve MC-dropout karşılaştırması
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
