# 🔥 SIJALAK - See Beyond Heat. Detect Before Disaster.

**Sistem Deteksi Dini Kebakaran Berbasis Kecerdasan Buatan dan Kamera Termal.**

Project ini dikembangkan untuk **PKM Dies Natalis Universitas Trisakti ke-61**. SIJALAK menggunakan model YOLOv8 yang dioptimalkan untuk mendeteksi api (fire) secara *real-time* menggunakan Apple Silicon GPU (MPS) dan mengirimkan peringatan melalui protokol MQTT.

## ✨ Fitur Utama
- **AI Fire Detection:** Model YOLOv8 kustom yang dilatih dengan 1.500+ gambar thermal & visual (mAP50 = 93.6%).
- **Edge Computing:** Inferensi berjalan sangat cepat di perangkat lokal (Mac M-Series).
- **Live MQTT Telemetry:** Mengirim data deteksi (*confidence & bounding box*) ke broker MQTT.
- **Modern UI:** Antarmuka drag-and-drop, sample gallery, live webcam, dan *fake terminal* untuk memonitor log MQTT secara *real-time*.

## 🚀 Cara Menjalankan
1. Clone repository ini.
2. Pastikan Python 3.10+ terinstall.
3. Buat virtual environment dan install dependensi:
   - `python -m venv .venv`
   - `source .venv/bin/activate`
   - `pip install -r requirements.txt`
4. Pastikan broker MQTT lokal (EMQX/Mosquitto) berjalan di `localhost:1883`.
5. Jalankan server:
   - `python app.py`
6. Buka `http://127.0.0.1:8000` di browser.

## 📁 Struktur Direktori
- `app.py`: Server FastAPI utama & UI.
- `listen.py`: Skrip subscriber MQTT untuk menerima log deteksi.
- `convert_roboflow.py`: Skrip konversi dataset dari COCO ke YOLO.
- `samples/`: Folder gambar contoh untuk demo.
