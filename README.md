# 🎯 Otonom İKA Ateş Kontrol, 3D Derinlik ve Öğrenen Balistik Sistemi

Düşük maliyetli donanımlar (ESP32 + Akıllı Telefon Kamerası) ve yapay zekâ tabanlı görüntü işleme modelleri kullanarak hedef tespiti, metrik derinlik tahmini, hareketli hedef önleme (Lead Angle) ve kendi hatalarından öğrenen balistik düzeltme gerçekleştiren uçtan uca bir ateş kontrol prototipidir.

## 🚀 Temel Özellikler
* **Sivil / Canlı Koruması (YOLOv8):** Sahnede insan, kedi, köpek veya kuş tespit edildiğinde angajmanı otomatik olarak bloke eder; takip edilen hedefin önüne canlı geçerse kilidi anında düşürür.
* **Tek Kameradan 3D Metrik Mesafe (MiDaS):** Stereo kamera maliyetine gerek kalmadan monoküler derinlik haritası çıkarır ve 1 metrelik referans sabiti (`K`) ile hedef mesafesini metre cinsinden hesaplar.
* **Öğrenen Balistik Motor (Residual Learning):** Fiziksel mermi düşüş formülüne ($h = \frac{1}{2}gt^2$) ek olarak, sahadaki gerçek vuruş hatalarını (`balistik_hafiza.csv`) kaydedip Polinom Regresyon ile mesafeye bağlı düzeltme açısı üretir.
* **Hareketli Hedef Önleme (Lead Angle):** Hedefin son karelerdeki hız vektörünü hesaplayarak mermi uçuş süresi boyunca hedefin ulaşacağı noktaya öngörü nişangâhı atar.
* **Düşük Gecikmeli UDP Haberleşme:** Hesaplanan sapma ve balistik açıları Wi-Fi üzerinden UDP protokolüyle milisaniyeler içinde ESP32 kule kontrolcüsüne iletir.
* **Kayıpsız Dijital Zoom & Tam-Otonom Devriye:** Ham kamera karesinden bölge kırparak çözünürlük kaybı olmadan yakınlaştırma yapar; otonom modda (`A`) ortamda canlı yoksa en yakın cansız hedefe otomatik kilitlenir.

## 🛠️ Donanım ve Pin Bağlantıları (ESP32)
| Bileşen | ESP32 Pin | Açıklama |
| :--- | :---: | :--- |
| **Pan Servo** | `GPIO 18` | Yatay (Sağ/Sol) kule ekseni (`15° - 165°`) |
| **Tilt Servo** | `GPIO 19` | Dikey (Yukarı/Aşağı) namlu ekseni (`20° - 150°`) |
| **Ateşleme Tetik** | `GPIO 23` | Röle / MOSFET tetik pini (`±15 px` vuruş toleransı) |

> **Güvenlik Notu:** Servo motorlar harici bir 5V güç kaynağından beslenmeli ve ortak şase (`Common GND`) ESP32 ile birleştirilmelidir. Bağlantı 500 ms boyunca kesilirse Failsafe devreye girer ve ateşleme otomatik durdurulur.

## ⚙️ Kurulum ve Çalıştırma

1. **Python Bağımlılıklarını Yükleyin:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Ağ Ayarlarını Güncelleyin:**
   * `ika_esp32_kontrol.ino` dosyasına kendi Wi-Fi adınızı ve şifrenizi girip ESP32 kartına yükleyin. Seri Port Ekranında yazan IP adresini kopyalayın.
   * Telefonunuza **IP Webcam** uygulamasını kurup yayını başlatın.
   * `telefon_3d_gozlemci.py` dosyasındaki `TELEFON_IP_URL` ve `ESP32_IP` satırlarını güncelleyin.
3. **Sistemi Başlatın:**
   ```bash
   python telefon_3d_gozlemci.py
   ```

## 🎮 Klavye ve Fare Kontrolleri
* **Sol Tık:** Cansız hedefe kilitlen / Zoom bölgesi seç
* **Sağ Tık:** Hedef kilidini bırak
* **`A`:** Tam-Otonom Devriye modunu aç/kapat
* **`Z` / `C`:** Kayıpsız dijital zoom alanı çiz / Zoom'u sıfırla
* **`K`:** 1.00 metre referans mesafe kalibrasyonu yap
* **`G`:** Gerçek atış sonucunu girerek ML balistik modelini canlı eğit
* **`S`:** Anlık telemetri ekran görüntüsünü kaydet
* **`Q`:** Güvenli çıkış