# Expérience OmniParser V2 (`icon_detect_v3`)

Expérience isolée de détection de régions interactives à l'aide du détecteur officiel `YOLOv9Detector` (`OmniParser/util/yolov9.py`), sans importer `util/utils.py` ni fusionner avec RapidOCR.

## Environnement isolé

```powershell
py -3.12 -m venv .venv-omniparser
.\.venv-omniparser\Scripts\python.exe -m pip install --upgrade pip
.\.venv-omniparser\Scripts\python.exe -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
.\.venv-omniparser\Scripts\python.exe -m pip install numpy pillow huggingface_hub
```

## Exécution (640 et 1024)

```powershell
.\.venv-omniparser\Scripts\python.exe experiments\omniparser\run_detector.py `
  --image outputs\monitor_1.png `
  --model-path ..\OmniParser\weights\icon_detect_v3\model.pt `
  --omniparser-repo ..\OmniParser `
  --device cuda `
  --image-size 640 `
  --confidence-threshold 0.25 `
  --output-dir outputs\omniparser\run_640

.\.venv-omniparser\Scripts\python.exe experiments\omniparser\run_detector.py `
  --image outputs\monitor_1.png `
  --model-path ..\OmniParser\weights\icon_detect_v3\model.pt `
  --omniparser-repo ..\OmniParser `
  --device cuda `
  --image-size 1024 `
  --confidence-threshold 0.25 `
  --output-dir outputs\omniparser\run_1024
```
