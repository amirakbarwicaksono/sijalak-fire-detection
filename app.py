from pathlib import Path
import socket
import io
import os
import json
import time
import asyncio
from contextlib import asynccontextmanager

import cv2
import uvicorn
import numpy as np
import torch
import paho.mqtt.client as mqtt
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import StreamingResponse, HTMLResponse, Response, JSONResponse
from ultralytics import YOLO

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
PORT = int(os.environ.get("PORT", 8000))
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
SAMPLES_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------
# MQTT config
# ------------------------------------------------------------------
MQTT_BROKER    = os.environ.get("MQTT_BROKER", "localhost")
MQTT_PORT      = int(os.environ.get("MQTT_PORT", 1883))
MQTT_TOPIC     = os.environ.get("MQTT_TOPIC", "edge/yolo/fire")
MQTT_CLIENT_ID = f"edge-yolo-{socket.gethostname()}"

mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=MQTT_CLIENT_ID)

# State untuk menyimpan log terakhir
mqtt_logs = []

def _on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print(f"✅ MQTT connected → {MQTT_BROKER}:{MQTT_PORT}")
    else:
        print(f"⚠️ MQTT connect failed rc={reason_code}")

mqtt_client.on_connect = _on_connect

# ------------------------------------------------------------------
# Load model once at startup
# ------------------------------------------------------------------
model_path = Path(__file__).resolve().parent / "fire.pt"
if not model_path.exists():
    print(f"⚠️ Model tidak ditemukan di {model_path}, fallback ke yolov8n.pt")
    model_path = Path(__file__).resolve().parent.parent / "yolov8n.pt"
    if not model_path.exists():
        model_path = "yolov8n.pt"

print(f"🔧 Loading model: {model_path}  (device={DEVICE})")
model = YOLO(str(model_path))
model.to(DEVICE)

# ------------------------------------------------------------------
# FastAPI with lifespan
# ------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
        mqtt_client.loop_start()
    except Exception as e:
        print(f"⚠️ MQTT connect failed: {e} — publishing disabled")
    yield
    try:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
    except Exception:
        pass

app = FastAPI(title="SIJALAK - Edge YOLO Fire Detection", lifespan=lifespan)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip

def _qr_data_uri(url: str) -> str:
    try:
        import qrcode
        from io import BytesIO
        import base64
        img = qrcode.make(url, fill_color="#0F0A1A", back_color="white")
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""

def _list_samples() -> list[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(
        p.name for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )

# ------------------------------------------------------------------
# MQTT publish helper
# ------------------------------------------------------------------
FIRE_NAMES = {"fire"}
FIRE_CONFIDENCE_THRESHOLD = 0.60
_last_publish = {"ts": 0.0, "count": -1}

def publish_detections(detections: list[dict], source: str = "api",
                       min_interval: float = 2.0) -> None:
    global mqtt_logs
    fires = [
        d for d in detections 
        if d["class"] in FIRE_NAMES and d["confidence"] >= FIRE_CONFIDENCE_THRESHOLD
    ]
    if not fires:
        return
    now = time.time()
    count = len(fires)
    if count == _last_publish["count"] and now - _last_publish["ts"] < min_interval:
        return
    _last_publish["ts"] = now
    _last_publish["count"] = count
    
    payload = {
        "timestamp": now,
        "source": source,
        "device": MQTT_CLIENT_ID,
        "fire_count": count,
        "fires": [
            {"confidence": d["confidence"], "bbox": d["bbox"]}
            for d in fires
        ],
    }
    
    payload_str = json.dumps(payload)
    try:
        mqtt_client.publish(MQTT_TOPIC, payload_str, qos=1)
        print(f"📤 MQTT → {MQTT_TOPIC}: {count} fire(s) [{source}]")
        
        mqtt_logs.append({
            "time": time.strftime("%H:%M:%S", time.localtime(now)),
            "topic": MQTT_TOPIC,
            "payload": payload_str
        })
        if len(mqtt_logs) > 10:
            mqtt_logs = mqtt_logs[-10:]
            
    except Exception as e:
        print(f"⚠️ MQTT publish failed: {e}")

# ------------------------------------------------------------------
# UI (Live Demo Focus)
# ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    ip = get_local_ip()
    url = f"http://{ip}:{PORT}"
    qr = _qr_data_uri(url)
    samples = _list_samples()

    sample_html = "".join(
        f'<div class="sample-item" onclick="detectSample(\'{name}\')">'
        f'<img src="/samples/{name}" title="{name}" alt="Sample"></div>'
        for name in samples
    ) or "<em style='color:#D9CFE8'>Belum ada sample</em>"

    return f"""
    <!doctype html>
    <html lang="id">
      <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>SIJALAK - Live Demo</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
        <style>
          :root {{
            --orange-main: #FF7A2F;
            --yellow-soft: #FFD27A;
            --yellow-icon: #FFB400;
            --white: #FFFFFF;
            --lavender: #D9CFE8;
            --brown-dark: #1A0B05;
            --bg-main: #0F0A1A;
            --bg-card: #1E1430;
            --bg-card-2: #2B1640;
            --purple-frame: #3B0F5C;
          }}
          * {{ box-sizing: border-box; margin: 0; padding: 0; }}
          body {{
            font-family: 'Inter', system-ui, sans-serif;
            background-color: var(--bg-main);
            color: var(--white);
            line-height: 1.5;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            padding: 40px 24px;
          }}
          
          .main-container {{ max-width: 800px; width: 100%; }}

          .header {{ text-align: center; margin-bottom: 32px; }}
          .header h1 {{ font-size: 36px; font-weight: 800; letter-spacing: 2px; }}
          .header h1 span {{ color: var(--orange-main); }}
          .header p {{ color: var(--yellow-soft); font-size: 16px; margin-top: 8px; font-weight: 600; }}

          .tool-container {{
            background: var(--purple-frame); border-radius: 24px; padding: 3px;
            box-shadow: 0 24px 48px rgba(0,0,0,0.6);
          }}
          .tool-inner {{ background: var(--bg-main); border-radius: 22px; padding: 32px; }}

          /* Drag & Drop Form */
          .upload-form {{ display: flex; flex-direction: column; gap: 20px; align-items: center; }}
          .drop-zone {{
            width: 100%; border: 2px dashed rgba(255,255,255,0.2); border-radius: 12px;
            padding: 40px 20px; text-align: center; cursor: pointer; transition: 0.3s;
            background: rgba(255,255,255,0.02);
          }}
          .drop-zone.dragover {{
            border-color: var(--orange-main);
            background: rgba(255,122,47,0.1);
            transform: scale(1.02);
          }}
          .drop-zone input[type="file"] {{ display: none; }}
          .drop-zone label {{ cursor: pointer; color: var(--yellow-soft); font-weight: 600; font-size: 16px; pointer-events: none; }}
          #file-name {{ color: var(--orange-main); font-size: 13px; margin-top: 8px; font-weight: bold; }}
          
          .slider-group {{ display: flex; align-items: center; gap: 12px; color: var(--lavender); font-size: 14px; width: 100%; justify-content: center; }}
          input[type=range] {{ accent-color: var(--orange-main); width: 200px; }}
          
          .btn-primary {{
            background: var(--orange-main); color: var(--brown-dark); font-weight: 800;
            border: none; padding: 14px 32px; border-radius: 8px; font-size: 16px;
            cursor: pointer; transition: 0.2s; width: 100%; display: flex; justify-content: center; align-items: center;
          }}
          .btn-primary:hover {{ filter: brightness(1.1); }}
          .btn-primary:disabled {{ opacity: 0.5; cursor: not-allowed; }}
          
          .btn-secondary {{
            background: transparent; color: var(--yellow-soft); border: 1px solid var(--yellow-soft);
            padding: 10px 24px; border-radius: 8px; font-weight: 600; cursor: pointer;
            text-decoration: none; display: inline-block; transition: 0.2s; font-size: 14px;
          }}
          .btn-secondary:hover {{ background: rgba(255, 210, 122, 0.1); }}

          .camera-buttons {{ display: flex; gap: 16px; justify-content: center; margin-top: 16px; }}

          /* Samples */
          .samples-grid {{ display: flex; gap: 12px; flex-wrap: wrap; justify-content: center; margin-top: 16px; }}
          .sample-item {{ cursor: pointer; }}
          .sample-item img {{
            width: 90px; height: 68px; object-fit: cover; border-radius: 8px;
            border: 2px solid transparent; transition: 0.3s;
          }}
          .sample-item img:hover {{ border-color: var(--orange-main); transform: scale(1.05); }}

          /* Terminal Panel */
          .terminal-panel {{
            margin-top: 32px; background: #09060D; border: 1px solid var(--purple-frame);
            border-radius: 12px; overflow: hidden; font-family: 'JetBrains Mono', monospace;
          }}
          .terminal-header {{
            background: #151020; padding: 10px 16px; display: flex; align-items: center; gap: 8px;
            border-bottom: 1px solid var(--purple-frame);
          }}
          .dot {{ width: 12px; height: 12px; border-radius: 50%; }}
          .dot.red {{ background: #FF5F56; }}
          .dot.yellow {{ background: #FFBD2E; }}
          .dot.green {{ background: #27C93F; }}
          .terminal-title {{ color: #666; font-size: 12px; margin-left: 8px; }}
          
          .terminal-body {{
            padding: 16px; height: 180px; overflow-y: auto; font-size: 12px;
            color: #A6ACCD; display: flex; flex-direction: column; gap: 8px;
          }}
          .log-entry {{ display: flex; gap: 8px; animation: fadein 0.5s; }}
          @keyframes fadein {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
          .log-time {{ color: #666; flex-shrink: 0; }}
          .log-topic {{ color: var(--orange-main); font-weight: 600; }}
          .log-payload {{ color: #C3E88D; word-break: break-all; }}
          
          .terminal-body::-webkit-scrollbar {{ width: 8px; }}
          .terminal-body::-webkit-scrollbar-thumb {{ background: var(--purple-frame); border-radius: 4px; }}

          /* Network Info */
          .network-info {{
            text-align: center; margin-top: 24px; font-size: 13px; color: var(--lavender);
            display: flex; flex-direction: column; align-items: center; gap: 8px;
          }}
          .network-info strong {{ color: var(--white); }}
          .qr-img {{ width: 100px; height: 100px; border-radius: 8px; }}

          /* Modal for Results */
          .modal {{
            display: none; position: fixed; z-index: 100; left: 0; top: 0; width: 100%; height: 100%;
            background-color: rgba(15, 10, 26, 0.9); backdrop-filter: blur(5px);
            justify-content: center; align-items: center; padding: 20px;
          }}
          .modal-content {{
            background: var(--bg-card-2); border: 2px solid var(--purple-frame);
            border-radius: 16px; padding: 16px; 
            max-width: 90vw; /* Lebar maksimal 90% layar */
            max-height: 90vh; /* Tinggi maksimal 90% layar */
            position: relative; box-shadow: 0 20px 40px rgba(0,0,0,0.8);
            animation: zoomIn 0.3s ease-out;
            display: flex; flex-direction: column;
          }}
          @keyframes zoomIn {{ from {{ transform: scale(0.9); opacity: 0; }} to {{ transform: scale(1); opacity: 1; }} }}
          .close-btn {{
            position: fixed; top: 20px; right: 20px; background: #E0245E; color: white;
            border: none; width: 40px; height: 40px; border-radius: 50%; font-weight: bold;
            cursor: pointer; font-size: 20px; display: flex; justify-content: center; align-items: center;
            z-index: 200; box-shadow: 0 4px 10px rgba(0,0,0,0.5);
          }}
          .close-btn:hover {{ filter: brightness(1.2); transform: scale(1.1); }}
          .result-img {{   
            width: auto; 
            height: auto; 
            max-width: 100%; 
            max-height: calc(90vh - 32px); /* Dikurangi padding */
            object-fit: contain; 
            border-radius: 8px; 
            display: block; 
            margin: 0 auto; 
        }}
          .loading-text {{ color: var(--yellow-soft); text-align: center; font-size: 18px; font-weight: 600; display: none; padding: 40px; }}
        </style>
      </head>
      <body>
        <div class="main-container">
          
          <header class="header">
            <h1><span>SIJALAK</span> LIVE DEMO</h1>
            <p>Enam sumber panas. Mana yang api?</p>
          </header>

          <div class="tool-container">
            <div class="tool-inner">
              
              <!-- Form Drag and Drop -->
              <div class="upload-form">
                <div class="drop-zone" id="drop-zone">
                  <input type="file" id="file-input" accept="image/*">
                  <label for="file-input">📸 Pilih, Drag & Drop Gambar Termal di Sini</label>
                  <div id="file-name"></div>
                </div>
                
                <div class="slider-group">
                  <label>Confidence Threshold:</label>
                  <span id="cv" style="color:var(--orange-main); font-weight:bold; width:35px;">0.60</span>
                  <input type="range" id="conf-slider" min="0.05" max="0.95" step="0.05" value="0.60" oninput="document.getElementById('cv').textContent=this.value">
                </div>
                
                <button id="analyze-btn" class="btn-primary" onclick="analyzeImage()">Analisis Gambar</button>
              </div>

              <div style="text-align:center; margin: 24px 0; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 24px;">
                <p style="color:var(--yellow-soft); font-size:13px; margin-bottom:12px; font-weight:600;">Atau coba sample gambar:</p>
                <div class="samples-grid">
                  {sample_html}
                </div>
              </div>

              <div style="text-align:center; margin-top: 24px;">
                <p style="color:var(--yellow-soft); font-size:13px; margin-bottom:12px; font-weight:600;">Demo Kamera Langsung: (Future Work)</p>
                <div class="camera-buttons">
                  <a href="/camera" target="_blank" class="btn-secondary">📷 Kamera Browser</a>
                  <a href="/video" target="_blank" class="btn-secondary">▶ Server Webcam</a>
                </div>
              </div>

            </div>
          </div>

          <!-- MQTT Terminal Panel -->
          <div class="terminal-panel">
            <div class="terminal-header">
              <div class="dot red"></div>
              <div class="dot yellow"></div>
              <div class="dot green"></div>
              <span class="terminal-title">Terminal — To Node Lora</span>
            </div>
            <div class="terminal-body" id="terminal-body">
              <div style="color:#666;">Menunggu deteksi api...</div>
            </div>
          </div>

          <div class="network-info">
            {f'<img src="{qr}" class="qr-img" alt="QR">' if qr else ''}
            <div>Share URL: <strong>{url}</strong></div>
            <div style="font-size:11px; opacity:0.6;">Device: {DEVICE} · MQTT: {MQTT_TOPIC}</div>
          </div>

        </div>

        <!-- Modal Result -->
        <div id="result-modal" class="modal">
          <div class="modal-content">
            <button class="close-btn" onclick="closeModal()">✕</button>
            <div id="loading" class="loading-text">⏳ Menganalisis dengan AI...</div>
            <img id="result-img" class="result-img" style="display:none;" alt="Hasil Deteksi">
          </div>
        </div>

        <script>
          // --- 1. Logic Drag and Drop ---
          const dropZone = document.getElementById('drop-zone');
          const fileInput = document.getElementById('file-input');
          const fileNameDisplay = document.getElementById('file-name');

          ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {{
            dropZone.addEventListener(eventName, preventDefaults, false);
          }});

          function preventDefaults(e) {{
            e.preventDefault();
            e.stopPropagation();
          }}

          ['dragenter', 'dragover'].forEach(eventName => {{
            dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
          }});

          ['dragleave', 'drop'].forEach(eventName => {{
            dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
          }});

          dropZone.addEventListener('drop', (e) => {{
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {{
              fileInput.files = files;
              fileNameDisplay.textContent = files[0].name;
            }}
          }});

          fileInput.addEventListener('change', function() {{
            if (this.files.length > 0) {{
              fileNameDisplay.textContent = this.files[0].name;
            }}
          }});

          // --- 2. Logic Analyze Image (Upload / Sample) ---
          const modal = document.getElementById('result-modal');
          const resultImg = document.getElementById('result-img');
          const loadingText = document.getElementById('loading');
          const analyzeBtn = document.getElementById('analyze-btn');

          async function fetchDetection(url, formData = null) {{
            modal.style.display = 'flex';
            resultImg.style.display = 'none';
            loadingText.style.display = 'block';

            try {{
              const options = formData ? {{ method: 'POST', body: formData }} : {{ method: 'GET' }};
              const res = await fetch(url, options);
              if (!res.ok) throw new Error("Gagal mendeteksi gambar.");
              
              const blob = await res.blob();
              const objectUrl = URL.createObjectURL(blob);
              
              resultImg.src = objectUrl;
              resultImg.style.display = 'block';
              loadingText.style.display = 'none';
            }} catch (error) {{
              alert(error.message);
              closeModal();
            }}
          }}

          async function analyzeImage() {{
            if (!fileInput.files.length) {{
              alert("Pilih gambar terlebih dahulu!");
              return;
            }}
            const conf = document.getElementById('conf-slider').value;
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);

            analyzeBtn.disabled = true;
            analyzeBtn.textContent = 'Memproses...';
            
            await fetchDetection('/detect?conf=' + conf, formData);
            
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analisis Gambar';
            fileInput.value = '';
            fileNameDisplay.textContent = '';
          }}

          async function detectSample(name) {{
            const conf = document.getElementById('conf-slider').value;
            await fetchDetection('/detect/sample/' + encodeURIComponent(name) + '?conf=' + conf);
          }}

          function closeModal() {{
            modal.style.display = 'none';
            resultImg.src = '';
          }}

          // --- 3. Logic MQTT Logs ---
          const terminalBody = document.getElementById('terminal-body');
          
          async function fetchLogs() {{
            try {{
              const res = await fetch('/api/logs');
              const logs = await res.json();
              
              if (logs.length > 0) {{
                terminalBody.innerHTML = '';
                logs.forEach(log => {{
                  const div = document.createElement('div');
                  div.className = 'log-entry';
                  div.innerHTML = `
                    <span class="log-time">${{log.time}}</span>
                    <span class="log-topic">${{log.topic}}:</span>
                    <span class="log-payload">${{log.payload}}</span>
                  `;
                  terminalBody.appendChild(div);
                }});
                terminalBody.scrollTop = terminalBody.scrollHeight;
              }}
            }} catch (e) {{ }}
          }}
          
          setInterval(fetchLogs, 1000);
        </script>
      </body>
    </html>
    """

# ------------------------------------------------------------------
# API untuk UI Terminal
# ------------------------------------------------------------------
@app.get("/api/logs")
async def get_logs():
    global mqtt_logs
    return mqtt_logs

# ------------------------------------------------------------------
# Favicon
# ------------------------------------------------------------------
@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)

# ------------------------------------------------------------------
# Detection endpoints
# ------------------------------------------------------------------
@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.60, ge=0.05, le=0.95),
):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)
    
    results = model(img, conf=conf, device=DEVICE, verbose=False)

    dets = [
        {"class": model.names[int(b.cls)],
         "confidence": round(float(b.conf), 4),
         "bbox": [round(v, 2) for v in b.xyxy[0].tolist()]}
        for b in results[0].boxes
    ]
    publish_detections(dets, source="upload")

    annotated = results[0].plot()
    _, buf = cv2.imencode(".jpg", annotated)
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg")

@app.get("/detect/sample/{name}")
async def detect_sample(
    name: str,
    conf: float = Query(0.60, ge=0.05, le=0.95),
):
    safe = Path(name).name
    path = SAMPLES_DIR / safe
    if not path.exists():
        return JSONResponse({"error": "Sample not found"}, status_code=404)
    
    img = cv2.imread(str(path))
    results = model(img, conf=conf, device=DEVICE, verbose=False)

    dets = [
        {"class": model.names[int(b.cls)],
         "confidence": round(float(b.conf), 4),
         "bbox": [round(v, 2) for v in b.xyxy[0].tolist()]}
        for b in results[0].boxes
    ]
    publish_detections(dets, source="sample")

    annotated = results[0].plot()
    _, buf = cv2.imencode(".jpg", annotated)
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/jpeg")

@app.post("/api/detect")
async def detect_json(
    file: UploadFile = File(...),
    conf: float = Query(0.60, ge=0.05, le=0.95),
):
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)
    
    results = model(img, conf=conf, device=DEVICE, verbose=False)
    
    detections = [
        {
            "class": model.names[int(box.cls)],
            "confidence": round(float(box.conf), 4),
            "bbox": [round(v, 2) for v in box.xyxy[0].tolist()],
        }
        for box in results[0].boxes
    ]
    publish_detections(detections, source="camera")
    
    return {"count": len(detections), "detections": detections}

# ------------------------------------------------------------------
# Live camera stream
# ------------------------------------------------------------------
@app.get("/video")
async def video_feed(
    conf: float = Query(0.60, ge=0.05, le=0.95),
):
    def generate():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                results = model(frame, conf=conf, device=DEVICE, verbose=False)
                frame = results[0].plot()
                _, buf = cv2.imencode(".jpg", frame)
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buf.tobytes()
                    + b"\r\n"
                )
        finally:
            cap.release()

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )

@app.get("/camera", response_class=HTMLResponse)
async def camera_page():
    return """
    <!doctype html>
    <html>
      <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width,initial-scale=1">
        <title>SIJALAK - Live Camera</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&display=swap" rel="stylesheet">
        <style>
          body { margin:0; background:#0F0A1A; color:#FFF; font-family:'Inter',sans-serif; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
          #wrap { position:relative; display:flex; flex:1; justify-content:center; align-items:center; overflow:hidden; }
          video, canvas { max-width:100%; max-height:100%; object-fit: contain; }
          canvas { position:absolute; pointer-events: none; }
          #ui { padding:16px; text-align:center; background:#1A1030; border-bottom: 1px solid #3B0F5C; z-index: 10; }
          button { padding:10px 24px; font-size:15px; font-weight: 600; margin:0 8px; cursor:pointer; border-radius: 8px; border:none; transition: 0.2s; }
          .btn-start { background:#FF7A2F; color:#1A0B05; }
          .btn-stop { background:#E0245E; color:#FFF; }
          .btn-start:hover { filter: brightness(1.1); }
          .btn-stop:hover { filter: brightness(1.1); }
          #status { font-size:13px; color:#FFD27A; margin-left: 16px; font-weight: 600; }
          .slider-group { display: inline-flex; align-items: center; gap: 8px; margin-left: 16px; color:#D9CFE8; font-size: 14px; }
          input[type=range] { accent-color:#FF7A2F; }
        </style>
      </head>
      <body>
        <div id="ui">
          <button id="start" class="btn-start">▶ Start Camera</button>
          <button id="stop" class="btn-stop">⏹ Stop</button>
          <div class="slider-group">
            <label>Conf:</label>
            <input type="range" id="conf" min="0.05" max="0.95" step="0.05" value="0.60">
            <span id="cv">0.60</span>
          </div>
          <span id="status"></span>
        </div>
        <div id="wrap">
          <video id="vid" autoplay playsinline muted></video>
          <canvas id="cvs"></canvas>
        </div>

        <script>
          const vid = document.getElementById('vid');
          const cvs = document.getElementById('cvs');
          const ctx = cvs.getContext('2d');
          const status = document.getElementById('status');
          const confEl = document.getElementById('conf');
          const cvEl = document.getElementById('cv');
          confEl.oninput = () => cvEl.textContent = confEl.value;

          let stream = null, running = false, busy = false;

          document.getElementById('start').onclick = async () => {
            try {
              stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'environment', width: 640, height: 480 },
                audio: false
              });
              vid.srcObject = stream;
              await vid.play();
              cvs.width = vid.videoWidth;
              cvs.height = vid.videoHeight;
              running = true;
              status.textContent = 'Streaming…';
              loop();
            } catch (e) {
              status.textContent = 'Camera error: ' + e.message;
            }
          };

          document.getElementById('stop').onclick = () => {
            running = false;
            if (stream) stream.getTracks().forEach(t => t.stop());
            status.textContent = 'Stopped';
            ctx.clearRect(0, 0, cvs.width, cvs.height);
          };

          async function loop() {
            if (!running) return;
            if (!busy && vid.readyState >= 2) {
              busy = true;
              try {
                const frame = document.createElement('canvas');
                frame.width = vid.videoWidth;
                frame.height = vid.videoHeight;
                frame.getContext('2d').drawImage(vid, 0, 0);
                const blob = await new Promise(r => frame.toBlob(r, 'image/jpeg', 0.7));
                const fd = new FormData();
                fd.append('file', blob, 'frame.jpg');
                const res = await fetch('/api/detect?conf=' + confEl.value, { method: 'POST', body: fd });
                const data = await res.json();
                
                ctx.clearRect(0, 0, cvs.width, cvs.height);
                ctx.strokeStyle = '#FF7A2F';
                ctx.lineWidth = 3;
                ctx.font = 'bold 16px Inter, sans-serif';
                ctx.fillStyle = '#FF7A2F';
                
                for (const d of data.detections) {
                  const [x1, y1, x2, y2] = d.bbox;
                  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
                  
                  const text = d.class.toUpperCase() + ' ' + d.confidence.toFixed(2);
                  const textWidth = ctx.measureText(text).width;
                  ctx.fillStyle = 'rgba(15, 10, 26, 0.8)';
                  ctx.fillRect(x1, y1 - 24, textWidth + 8, 24);
                  
                  ctx.fillStyle = '#FF7A2F';
                  ctx.fillText(text, x1 + 4, y1 - 6);
                }
              } catch (e) { /* frame skipped */ }
              busy = false;
            }
            setTimeout(loop, 150);
          }
        </script>
      </body>
    </html>
    """

# ------------------------------------------------------------------
# Serve sample files
# ------------------------------------------------------------------
@app.get("/samples/{name}")
async def sample_file(name: str):
    safe = Path(name).name
    path = SAMPLES_DIR / safe
    if not path.exists():
        return JSONResponse({"error": "Not found"}, status_code=404)
    ext = path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(ext, "application/octet-stream")
    return Response(content=path.read_bytes(), media_type=mime)

# ------------------------------------------------------------------
# Entrypoint
# ------------------------------------------------------------------
if __name__ == "__main__":
    ip = get_local_ip()
    print("\n🚀 SIJALAK Server running!")
    print(f"   Local:   http://127.0.0.1:{PORT}")
    print(f"   Network: http://{ip}:{PORT}  ← share this")
    print(f"   Device:  {DEVICE}")
    print(f"   MQTT:    {MQTT_BROKER}:{MQTT_PORT} → {MQTT_TOPIC}\n")
    uvicorn.run(app, host="0.0.0.0", port=PORT)