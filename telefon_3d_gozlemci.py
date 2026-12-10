import cv2
import torch
import numpy as np
import socket
import time
import math
import os
import csv
from collections import deque
from datetime import datetime
from ultralytics import YOLO

# 1. AĞ VE DONANIM AYARLARI
#! udp haberleşmesini secememizin sebebi ise  hedef kordinatların gecikmesi olmasın diye   esp32 gecikkmeli gitmesin veriler diye 
TELEFON_IP_URL = "telefon_kamera_ıp"
ESP32_IP = "10.17.90.161"
ESP32_PORT = 4210
HEDEF_FPS = 20
KARE_SURESI = 1.0 / HEDEF_FPS

# Fizik Tabanlı Balistik Sabitler  merminin nereye düscegini heaplamak icin 
NAMLU_CIKIS_HIZI = 12.0  # m/s
YERCEKIMI = 9.81         # m/s^2
HAFIZA_DOSYASI = "balistik_hafiza.csv"

udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# 2. MAKİNE ÖĞRENMESİ TABANLI BALİSTİK DÜZELTME MODELİ (Residual Learner)

#?buradaki amacımız  savunma sıstemimizin kendi yaptıgı hatalardan ogrenrek kendını gelıtırmesı  bide kendi veri seti olldugu icn tam dogru sonucalr cıkıcak   MAKİNE ÖĞRENMESİ TABANLI BALİSTİK DÜZELTME MODELİ (Residual Learner)
#* NEDEN EKLEDİK? : Tek başına fizik formülü rüzgarı, sürtünmeyi veya pil
#* zayıflamasını bilemez. Bu sınıf, gerçek atış hatalarını CSV'ye kaydedip
#* zamanla kendi hata payını öğrenerek fizik açısının üzerine düzeltme ekler. 
class OgrenenBalistikModel:
    def __init__(self, dosya_adi):
        self.dosya_adi = dosya_adi
        self.katsayilar = None  # [a, b] -> duzeltme_acisi = a * mesafe + b
        self.ornek_sayisi = 0
        self.verileri_yukle_ve_egit()

    def verileri_yukle_ve_egit(self):
        if not os.path.exists(self.dosya_adi):
            with open(self.dosya_adi, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["zaman", "hedef_mesafe_m", "verilen_aci_deg", "gercek_vurus_m", "aci_hatasi_deg"])
            return

        mesafeler = []
        hatalar = []
        with open(self.dosya_adi, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    m = float(row["hedef_mesafe_m"])
                    hata = float(row["aci_hatasi_deg"])
                    mesafeler.append(m)
                    hatalar.append(hata)
                except Exception:
                    continue

        self.ornek_sayisi = len(mesafeler)
        if self.ornek_sayisi >= 2:
            # En küçük kareler yöntemiyle lineer/polinom düzeltme eğrisi öğrenimi
            self.katsayilar = np.polyfit(mesafeler, hatalar, 1)
            print(f"[ML BALİSTİK] {self.ornek_sayisi} atış verisinden öğrenildi! Eğim:{self.katsayilar[0]:.3f}, Sapma:{self.katsayilar[1]:.3f}")
        elif self.ornek_sayisi == 1:
            self.katsayilar = np.array([0.0, hatalar[0]])
            print(f"[ML BALİSTİK] İlk deneme kaydedildi. Sabit düzeltme: {hatalar[0]:+.2f} deg")

    def yeni_deneme_ekle(self, hedef_m, verilen_aci, gercek_m):
        # Fiziksel açı farkı: Hedefe ulaşmak için gereken ek açı
        fark_m = hedef_m - gercek_m
        aci_hatasi = math.degrees(math.atan2(fark_m * 0.15, max(0.3, hedef_m)))
        with open(self.dosya_adi, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                             round(hedef_m, 3), round(verilen_aci, 3),
                             round(gercek_m, 3), round(aci_hatasi, 3)])
        self.verileri_yukle_ve_egit()

    def duzeltme_tahmin_et(self, mesafe_m):
        if self.katsayilar is None:
            return 0.0
        return float(np.clip(self.katsayilar[0] * mesafe_m + self.katsayilar[1], -10.0, 15.0))

balistik_ml = OgrenenBalistikModel(HAFIZA_DOSYASI)

# 3. DONANIM HIZLANDIRMA & AI MODELLERİ (RTX 4060 CUDA)
#!YOLOv8n : Sahnede insan veya hayvan var mı diye bakar (Sivil Koruması).
#!MiDaS   : Tek kameradan 3 boyutlu göreceli derinlik haritası çıkarır.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[SİSTEM] YOLOv8 + MiDaS + ML Balistik Motoru başlatılıyor... Birim: {device}")

yolo_model = YOLO("yolov8n.pt")
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.to(device)
midas.eval()
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

# 4. KAMERA BAĞLANTISI
cap = cv2.VideoCapture(TELEFON_IP_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("[HATA] Telefon kamerasına bağlanılamadı! IP adresini kontrol et.")
    exit()

CANLI_SINIFLAR = {0: "INSAN", 14: "KUS", 15: "KEDI", 16: "KOPEK"}

def kesikli_dikdortgen_ciz(img, pt1, pt2, renk, kalinlik=2, aralik=10):
    #* ekrana kesikli digdortgen cizdirmesini istedik 
    x1, y1 = pt1
    x2, y2 = pt2
    kenarlar = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for bas, bit in kenarlar:
        dist = int(np.hypot(bit[0] - bas[0], bit[1] - bas[1]))
        if dist == 0:
            continue
        for i in range(0, dist, aralik * 2):
            t1 = i / dist
            t2 = min((i + aralik) / dist, 1.0)
            p1 = (int(bas[0] + (bit[0] - bas[0]) * t1), int(bas[1] + (bit[1] - bas[1]) * t1))
            p2 = (int(bas[0] + (bit[0] - bas[0]) * t2), int(bas[1] + (bit[1] - bas[1]) * t2))
            cv2.line(img, p1, p2, renk, kalinlik)

def takipci_olustur():
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create(), "CSRT"
    elif hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create(), "CSRT-Legacy"
    elif hasattr(cv2, "TrackerMIL_create"):
        return cv2.TrackerMIL_create(), "MIL"
    return None, "OPTICAL_FLOW"

# Durum değişkenleri
tracker = None
hedef_kilitli = False
secilen_kutu = None
onceki_gri = None
takip_noktasi = None
otonom_mod = False  # 'a' tuşuyla açılır

# * Hareketli hedef hız geçmişi son 6 tanesını tutucak (Lead Angle için)
konum_gecmisi = deque(maxlen=6)

# Zoom ve kalibrasyon değişkenleri
secim_modu_aktif = False
cizim_yapiliyor = False
baslangic_noktasi = None
guncel_nokta = None
zoom_bolgesi = None
canli_kutular = []

kalibrasyon_sabiti = 550.0 #! k tusuna basildiginda 1 metre mesafeyı gosterıcez ve sonra gercek hattayakı mesafeyı olcup ona gore yapıcak
son_ham_derinlik = 550.0
son_atis_mesafesi = 1.50
son_atis_acisi = 2.0

def fare_olaylari(event, x, y, flags, param):
    #? sol tık kilitlen sag tık kılıtlenmeyı bıtır 
    global tracker, hedef_kilitli, secilen_kutu, takip_noktasi
    global secim_modu_aktif, cizim_yapiliyor, baslangic_noktasi, guncel_nokta, zoom_bolgesi

    x_sinirli = max(0, min(639, x))
    y_sinirli = max(0, min(479, y))

    if secim_modu_aktif:
        if event == cv2.EVENT_LBUTTONDOWN and x < 640 and y < 480:
            cizim_yapiliyor = True
            baslangic_noktasi = (x_sinirli, y_sinirli)
            guncel_nokta = (x_sinirli, y_sinirli)
        elif event == cv2.EVENT_MOUSEMOVE and cizim_yapiliyor:
            guncel_nokta = (x_sinirli, y_sinirli)
        elif event == cv2.EVENT_LBUTTONUP and cizim_yapiliyor:
            cizim_yapiliyor = False
            secim_modu_aktif = False
            x1 = min(baslangic_noktasi[0], x_sinirli)
            y1 = min(baslangic_noktasi[1], y_sinirli)
            x2 = max(baslangic_noktasi[0], x_sinirli)
            y2 = max(baslangic_noktasi[1], y_sinirli)

            if (x2 - x1) > 30 and (y2 - y1) > 30:
                zoom_bolgesi = (x1, y1, x2, y2)
                tracker = None
                hedef_kilitli = False
            baslangic_noktasi = None
            guncel_nokta = None
    else:
        if event == cv2.EVENT_LBUTTONDOWN and 30 < x < 610 and 30 < y < 440:
            for (cx1, cy1, cx2, cy2) in canli_kutular:
                if cx1 <= x <= cx2 and cy1 <= y <= cy2:
                    print("[ANGAJMAN BLOKE] Canli/Insan uzerine kilitlenme engellendi!")
                    return

            kutu_boyut = 60
            x1 = max(0, min(640 - kutu_boyut, x - kutu_boyut // 2))
            y1 = max(0, min(480 - kutu_boyut, y - kutu_boyut // 2))
            secilen_kutu = (x1, y1, kutu_boyut, kutu_boyut)
            takip_noktasi = np.array([[[float(x), float(y)]]], dtype=np.float32)
            konum_gecmisi.clear()
            hedef_kilitli = False
        elif event == cv2.EVENT_RBUTTONDOWN:
            tracker = None
            hedef_kilitli = False
            secilen_kutu = None
            takip_noktasi = None
            konum_gecmisi.clear()

cv2.namedWindow("IKA Ates Kontrol & 3D Derinlik")
cv2.setMouseCallback("IKA Ates Kontrol & 3D Derinlik", fare_olaylari)

print("[HAZIR] Otonom Devriye ('a'), Lead Angle ve ML Balistik Hafiza ('g') Aktif!")

yumusak_derinlik = 550.0
gercek_fps = float(HEDEF_FPS)

while True:
    dongu_baslangic = time.time()

    cap.grab()
    ret, ham_frame = cap.retrieve()
    if not ret:
        time.sleep(0.01)
        continue

    ham_h, ham_w, _ = ham_frame.shape

    # --- KAYIPSIZ DİJİTAL ZOOM ---
    #! NEDEN HAM KAREDEN KIRPIYORUZ? : Küçük ekrandan büyütürsek pikseller bozulur.
    # !Telefonun gönderdiği yüksek çözünürlüklü ham görüntüden kırpıp keskinliği koruyoruz.
    if zoom_bolgesi is not None:
        oran_x = ham_w / 640.0
        oran_y = ham_h / 480.0
        zx1 = int(zoom_bolgesi[0] * oran_x)
        zy1 = int(zoom_bolgesi[1] * oran_y)
        zx2 = int(zoom_bolgesi[2] * oran_x)
        zy2 = int(zoom_bolgesi[3] * oran_y)
        kirpilan = ham_frame[zy1:zy2, zx1:zx2]
        frame = cv2.resize(kirpilan, (640, 480), interpolation=cv2.INTER_LANCZOS4)
    else:
        frame = cv2.resize(ham_frame, (640, 480), interpolation=cv2.INTER_AREA)

    gri_kare = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2

    # --- 1. YOLOv8 NESNE & CANLI TESPİTİ ---
    yolo_sonuclar = yolo_model(frame, conf=0.45, verbose=False, device=0 if torch.cuda.is_available() else "cpu")
    canli_kutular = []
    cansiz_adaylar = []
    hud_frame = frame.copy()

    for r in yolo_sonuclar:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            guven = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls_id in CANLI_SINIFLAR:
                canli_kutular.append((x1, y1, x2, y2))
                etiket = f"CANLI ({CANLI_SINIFLAR[cls_id]}) %{int(guven*100)} - BLOKE"
                cv2.rectangle(hud_frame, (x1, y1), (x2, y2), (255, 140, 0), 2)
                cv2.putText(hud_frame, etiket, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2)
            else:
                sinif_adi = yolo_model.names[cls_id].upper()
                cansiz_adaylar.append((x1, y1, x2 - x1, y2 - y1, sinif_adi))
                cv2.rectangle(hud_frame, (x1, y1), (x2, y2), (0, 165, 255), 1)
                cv2.putText(hud_frame, f"{sinif_adi} %{int(guven*100)}", (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

    # --- TAM-OTONOM DEVRİYE MODU KİLİTLEMESİ ---
    # ! ortamda hiçbir canlı yoksa ve otonom mod açıksa en büyük cansız hedefi otomatik seçer
    if otonom_mod and not hedef_kilitli and secilen_kutu is None:
        if len(canli_kutular) == 0 and len(cansiz_adaylar) > 0:
            # En büyük (en yakın) cansız hedefe otomatik kilitlen
            en_buyuk = max(cansiz_adaylar, key=lambda item: item[2] * item[3])
            secilen_kutu = (en_buyuk[0], en_buyuk[1], max(30, en_buyuk[2]), max(30, en_buyuk[3]))
            konum_gecmisi.clear()

    # --- 2. 3D DERİNLİK ANALİZİ ---
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    depth_min, depth_max = depth_map.min(), depth_map.max()
    if depth_max - depth_min > 0:
        depth_norm = (255 * (depth_map - depth_min) / (depth_max - depth_min)).astype(np.uint8)
    else:
        depth_norm = np.zeros((h, w), dtype=np.uint8)

    depth_colormap = cv2.applyColorMap(depth_norm, cv2.COLORMAP_INFERNO)

    # --- 3. HEDEF TAKİP VE SAPMA HESABI ---
    dx, dy = 0, 0
    lead_dx, lead_dy = 0, 0
    kilit_durumu = 0
    olcum_x, olcum_y = cx, cy

    if secilen_kutu is not None and not hedef_kilitli:
        try:
            tracker, _ = takipci_olustur()
            if tracker is not None:
                tracker.init(frame, secilen_kutu)
            hedef_kilitli = True
            secilen_kutu = None
        except Exception:
            tracker = None
            hedef_kilitli = True
            secilen_kutu = None

    if hedef_kilitli:
        basarili = False
        bx, by, bw, bh = 0, 0, 60, 60

        if tracker is not None:
            try:
                basarili, kutu = tracker.update(frame)
                if basarili:
                    bx, by, bw, bh = [int(v) for v in kutu]
            except Exception:
                basarili = False
        elif onceki_gri is not None and takip_noktasi is not None:
            yeni_nokta, durum, _ = cv2.calcOpticalFlowPyrLK(onceki_gri, gri_kare, takip_noktasi, None)
            if durum is not None and durum[0][0] == 1:
                takip_noktasi = yeni_nokta
                nx, ny = int(yeni_nokta[0][0][0]), int(yeni_nokta[0][0][1])
                if 0 < nx < w and 0 < ny < h:
                    basarili = True
                    bx, by = max(0, nx - 30), max(0, ny - 30)

        if basarili:
            hx, hy = bx + bw // 2, by + bh // 2
            canli_cakisma = any(cx1 <= hx <= cx2 and cy1 <= hy <= cy2 for (cx1, cy1, cx2, cy2) in canli_kutular)
            if canli_cakisma:
                hedef_kilitli = False
                tracker = None
                konum_gecmisi.clear()
                cv2.putText(hud_frame, "ANGAJMAN KESILDI: CANLI TESPIT!", (cx - 140, cy - 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 140, 0), 2)
            else:
                dx = hx - cx #! hedefin yataya uzakligii
                dy = hy - cy#! hedefin dikeye uzaklıgı 
                kilit_durumu = 1
                olcum_x, olcum_y = hx, hy

                # Hız vektörü kaydı (Lead Angle için)
                konum_gecmisi.append((hx, hy, time.time()))

                kirmizi = (0, 50, 255)
                cv2.rectangle(hud_frame, (bx, by), (bx + bw, by + bh), kirmizi, 2)
                cv2.line(hud_frame, (cx, cy), (hx, hy), (0, 215, 255), 2)
                cv2.circle(hud_frame, (hx, hy), 4, kirmizi, -1)
                cv2.putText(hud_frame, f"KILITLI | dX:{dx} dY:{dy}", (bx, max(20, by - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, kirmizi, 2)
        else:
            hedef_kilitli = False
            konum_gecmisi.clear()

    # --- 4. METRİK MESAFE, LEAD ANGLE & ÖĞRENEN BALİSTİK MOTOR ---
    ox_safe = np.clip(olcum_x, 5, w - 6)
    oy_safe = np.clip(olcum_y, 5, h - 6)

    ham_bolge = depth_map[oy_safe-5:oy_safe+5, ox_safe-5:ox_safe+5]
    anlik_ham_deger = max(1.0, float(np.mean(ham_bolge)))
    son_ham_derinlik = anlik_ham_deger
    yumusak_derinlik = 0.85 * yumusak_derinlik + 0.15 * anlik_ham_deger
#! ters orantı formuluyle derınlıgı metreye cevırıyoruz 
    tahmini_mesafe_m = np.clip(kalibrasyon_sabiti / yumusak_derinlik, 0.20, 150.0)
    ucus_suresi = tahmini_mesafe_m / NAMLU_CIKIS_HIZI

    # 1) Saf Fiziksel Düşüş Açısı
    mermi_dususu_m = 0.5 * YERCEKIMI * (ucus_suresi ** 2)
    fizik_aci_deg = math.degrees(math.atan2(mermi_dususu_m, tahmini_mesafe_m))

    # 2) ML Öğrenilmiş Artık Hata Düzeltmesi
    ml_duzeltme_deg = balistik_ml.duzeltme_tahmin_et(tahmini_mesafe_m)
    toplam_balistik_aci = max(0.0, fizik_aci_deg + ml_duzeltme_deg)

    son_atis_mesafesi = tahmini_mesafe_m
    son_atis_acisi = toplam_balistik_aci

    # 3) Hareketli Hedef Önleme (Lead Angle) Hesabı
    # !hedef hareket ediyorsa, mermi hedefe varana kadar hedefin gideceği yeri öngörür
    if hedef_kilitli and len(konum_gecmisi) >= 3:
        x_ilk, y_ilk, t_ilk = konum_gecmisi[0]
        x_son, y_son, t_son = konum_gecmisi[-1]
        dt = max(t_son - t_ilk, 0.05)
        vx_px = (x_son - x_ilk) / dt
        vy_px = (y_son - y_ilk) / dt

        ongoru_x = int(np.clip(x_son + vx_px * ucus_suresi, 10, w - 10))
        ongoru_y = int(np.clip(y_son + vy_px * ucus_suresi, 10, h - 10))
        lead_dx = ongoru_x - cx
        lead_dy = ongoru_y - cy

        # Turkuaz Öngörü Nişangahı (Lead Reticle)
        cv2.circle(hud_frame, (ongoru_x, ongoru_y), 12, (255, 255, 0), 2)
        cv2.line(hud_frame, (x_son, y_son), (ongoru_x, ongoru_y), (255, 255, 0), 1)
    else:
        lead_dx, lead_dy = dx, dy

    dusme_piksel = int(min(180, toplam_balistik_aci * 8.0))
    cv2.line(hud_frame, (cx - 10, cy + dusme_piksel), (cx + 10, cy + dusme_piksel), (0, 215, 255), 2)

    onceki_gri = gri_kare.copy()

    # --- KESİKLİ ZOOM ÇERÇEVESİ ---
    if secim_modu_aktif:
        cv2.putText(hud_frame, "BOLGE SECIM MODU: Fareyle kare ciz (Iptal: 'c')", (15, 425),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if cizim_yapiliyor and baslangic_noktasi and guncel_nokta:
            kesikli_dikdortgen_ciz(hud_frame, baslangic_noktasi, guncel_nokta, (0, 255, 255), 2, 10)

    # --- ESP32 UDP PAKETİ (lead_dx, lead_dy, mesafe_cm, balistik_x10, kilit) ---
    mesafe_cm = int(tahmini_mesafe_m * 100)
    balistik_x10 = int(toplam_balistik_aci * 10)
    mesaj = f"{lead_dx},{lead_dy},{mesafe_cm},{balistik_x10},{kilit_durumu}".encode("utf-8")
    try:
        udp_sock.sendto(mesaj, (ESP32_IP, ESP32_PORT))
    except Exception:
        pass

    # --- SABİT FPS KİLİDİ ---
    gecen_sure = time.time() - dongu_baslangic
    if KARE_SURESI - gecen_sure > 0:
        time.sleep(KARE_SURESI - gecen_sure)

    anlik_fps = 1.0 / max(time.time() - dongu_baslangic, 1e-5)
    gercek_fps = 0.90 * gercek_fps + 0.10 * anlik_fps

    # --- HUD NİŞANGAH ---
    yesil = (0, 255, 100)
    cv2.circle(hud_frame, (cx, cy), 35, yesil, 1)
    cv2.line(hud_frame, (cx - 50, cy), (cx - 15, cy), yesil, 2)
    cv2.line(hud_frame, (cx + 15, cy), (cx + 50, cy), yesil, 2)
    cv2.line(hud_frame, (cx, cy - 50), (cx, cy - 15), yesil, 2)
    cv2.line(hud_frame, (cx, cy + 15), (cx, cy + 50), yesil, 2)

    mod_etiket = "OTONOM DEVRIYE" if otonom_mod else "MANUEL KONTROL"
    cv2.putText(hud_frame, f"IKA [{mod_etiket}] | FPS: {round(gercek_fps)}", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, yesil if not otonom_mod else (0, 215, 255), 2)
    cv2.putText(hud_frame, f"MESAFE: {tahmini_mesafe_m:.2f} m | ACI: +{toplam_balistik_aci:.1f} deg (ML:{balistik_ml.ornek_sayisi})", (15, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 215, 255), 2)
    cv2.putText(depth_colormap, "3D DERINLIK HARITASI (Sari: Yakin | Mor: Uzak)", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

    birlesik_ekran = np.hstack((hud_frame, depth_colormap))

    alt_bar = np.zeros((38, birlesik_ekran.shape[1], 3), dtype=np.uint8)
    alt_bar[:] = (25, 25, 25)
    cv2.line(alt_bar, (0, 0), (birlesik_ekran.shape[1], 0), yesil, 1)

    kisayol_metni = (
        "[Sol Tik] Kilitle | [A] Otonom Mod | [Z/C] Zoom | [K] 1m Kalibre | "
        "[G] Atis Sonucu Ogret | [S] Kaydet | [Q] Cikis"
    )
    cv2.putText(alt_bar, kisayol_metni, (18, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    final_pencere = np.vstack((birlesik_ekran, alt_bar))
    cv2.imshow("IKA Ates Kontrol & 3D Derinlik", final_pencere)

    tus = cv2.waitKey(1) & 0xFF
    if tus == ord('q'):
        break
    elif tus == ord('a'):
        otonom_mod = not otonom_mod
        print(f"[MOD] {'TAM-OTONOM DEVRİYE AKTİF' if otonom_mod else 'MANUEL KONTROL AKTİF'}")
    elif tus == ord('z'):
        secim_modu_aktif = True
    elif tus == ord('c'):
        zoom_bolgesi = None
        secim_modu_aktif = False
        cizim_yapiliyor = False
        tracker = None
        hedef_kilitli = False
    elif tus == ord('r'):
        tracker = None
        hedef_kilitli = False
        secilen_kutu = None
        takip_noktasi = None
        konum_gecmisi.clear()
    elif tus == ord('k'):
        kalibrasyon_sabiti = son_ham_derinlik * 1.0
        print(f"[KALİBRASYON] 1.00m referans kaydedildi (Ham Sabit: {kalibrasyon_sabiti:.1f})")
    elif tus == ord('g'):
        # Terminalden gerçek atış sonucunu alıp modeli canlı eğit
        try:
            gercek_vurus = float(input(f"\n[ML ÖĞRENME] Hedef {son_atis_mesafesi:.2f}m idi. Mermi kac metreye dustu? (Orn: 2.89): "))
            balistik_ml.yeni_deneme_ekle(son_atis_mesafesi, son_atis_acisi, gercek_vurus)
        except Exception:
            print("[UYARI] Gecersiz sayi girildi.")
    elif tus == ord('s'):
        dosya_adi = f"ika_kayit_{datetime.now().strftime('%H%M%S')}.png"
        cv2.imwrite(dosya_adi, final_pencere)
        print(f"[KAYIT] Ekran goruntusu kaydedildi: {dosya_adi}")

cap.release()
cv2.destroyAllWindows()