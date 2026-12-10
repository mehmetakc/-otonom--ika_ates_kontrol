#include <WiFi.h>
#include <WiFiUdp.h>
#include <ESP32Servo.h> 

// 1. AĞ AYARLARI (Bilgisayar ve telefonla aynı ağa bağlan)
const char* ssid = "wifi_adi";
const char* password = "wifi_şifresi";
const unsigned int localUdpPort = 4210;

WiFiUDP udp;
char gelenPaket[255];

// 2. SERVO VE ATEŞLEME PİNLERİ 
const int PAN_PIN = 18;    // Sağ / Sol kule servosu
const int TILT_PIN = 19;   // Yukarı / Aşağı namlu servosu
const int ATES_PIN = 23;   // Ateşleme motoru / röle / MOSFET tetik pini

Servo panServo;
Servo tiltServo;

// Kule başlangıç merkez açıları (0 - 180 derece arası)
float mevcutPanAci = 90.0;
float mevcutTiltAci = 90.0;

// Oransal kontrol (P-Control) hassasiyeti (Salınımı önlemek için küçük tutulur genelikle)
const float KP_PAN = 0.04;
const float KP_TILT = 0.04;

// Güvenlik zaman aşımı (Bağlantı koparsa ateşi kes)
unsigned long sonPaketZamani = 0;

void setup() {
  Serial.begin(115200);
  
  pinMode(ATES_PIN, OUTPUT);
  digitalWrite(ATES_PIN, LOW); // Başlangıçta ateşleme  kapalı

  panServo.attach(PAN_PIN);
  tiltServo.attach(TILT_PIN);
  panServo.write((int)mevcutPanAci);
  tiltServo.write((int)mevcutTiltAci);

  Serial.print("[ESP32] Wi-Fi agina baglaniliyor: ");
  Serial.println(ssid);
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {// wifi baglanmadı ise
    delay(500);
    Serial.print(".");
  }

  Serial.println("\n[ESP32] Baglandi! IP Adresin (Python koduna bunu yaz):");
  Serial.println(WiFi.localIP());

  udp.begin(localUdpPort);
  Serial.printf("[ESP32] UDP Port %d dinleniyor...\n", localUdpPort);
}

void loop() {
  int paketBoyutu = udp.parsePacket();
  
  if (paketBoyutu) {
    int len = udp.read(gelenPaket, 254);
    if (len > 0) gelenPaket[len] = '\0';
    sonPaketZamani = millis();

    // Gelen format: "lead_dx,lead_dy,mesafe_cm,balistik_x10,kilit"
    int lead_dx = 0, lead_dy = 0, mesafe_cm = 0, balistik_x10 = 0, kilit = 0;
    int okunan = sscanf(gelenPaket, "%d,%d,%d,%d,%d", &lead_dx, &lead_dy, &mesafe_cm, &balistik_x10, &kilit);

    if (okunan == 5) {
      float balistikAci = balistik_x10 / 10.0;

      if (kilit == 1) {
        // 1) Yatay (Pan) ekseni hedefi merkeze alır
        mevcutPanAci -= lead_dx * KP_PAN;
        mevcutPanAci = constrain(mevcutPanAci, 15.0, 165.0);

        // 2) Dikey (Tilt) ekseni hedefi ortalar + balistik düşüş düzeltmesi ekler
        mevcutTiltAci -= lead_dy * KP_TILT;
        float nihaiTiltAci = constrain(mevcutTiltAci + balistikAci, 20.0, 150.0);

        panServo.write((int)mevcutPanAci);
        tiltServo.write((int)nihaiTiltAci);

        // Hedef nişangah merkezine +-15 piksel kadar oturduysa atış izni ver
        bool atisaHazir = (abs(lead_dx) < 15 && abs(lead_dy) < 15);
        digitalWrite(ATES_PIN, atisaHazir ? HIGH : LOW);

        Serial.printf("[KILITLI] Mesafe:%dcm | Sapma:(%d,%d) | Balistik:+%.1f | Pan:%.1f Tilt:%.1f | Atis:%s\n",
                      mesafe_cm, lead_dx, lead_dy, balistikAci, mevcutPanAci, nihaiTiltAci,
                      atisaHazir ? "AKTIF" : "BEKLE");
      } else {
        // Kilit yoksa veya canlı/insan tespit edilip bloke edildiyse güvenli moda geç
        digitalWrite(ATES_PIN, LOW);
      }
    }
  }

  // Failsafe: 500 ms boyunca bilgisayardan paket gelmezse ateşi otomatik kes
  if (millis() - sonPaketZamani > 500) {
    digitalWrite(ATES_PIN, LOW);
  }
}