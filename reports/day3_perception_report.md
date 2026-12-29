# Rapport technique — Jour 3 : Prototypes OCR (RapidOCR) et OmniParser V2 (`icon_detect_v3`)

## 1. Objectif du Jour 3

Développer et évaluer **deux prototypes indépendants** prenant en entrée les captures MSS (PIL RGB) du Jour 2, sans fusion des sorties ni intégration de YOLO11 / Florence-2 / Qwen3-VL :

1. **Prototype A — RapidOCR** (`src/perception/ocr/rapidocr_engine.py`, `experiments/ocr/run_ocr.py`) pour la reconnaissance de texte et l'extraction de boîtes englobantes / polygones.
2. **Prototype B — OmniParser V2 `icon_detect_v3`** (`experiments/omniparser/run_detector.py`) pour la détection générique des régions interactives.

Le module de capture MSS du Jour 2 est resté inchangé.

## 2. Environnement et versions installées

| Composant | Valeur réelle relevée |
|---|---|
| OS | `Microsoft Windows NT 10.0.19045.0` (Windows 10) |
| Python (`.venv`) | `3.12.10` |
| GPU | `NVIDIA GeForce RTX 3050 Laptop GPU` (`4096 MiB`, driver `610.91`) |
| `rapidocr` | `3.10.1` |
| `onnxruntime` | `1.32.0` (CPU) |
| `numpy` | `2.6.0` |
| `opencv-python-headless` | `5.1.0.95` |
| `pillow` | `13.0.0` |
| `pytest` | `9.2.0` |
| Modèles RapidOCR utilisés | `PP-OCRv6_det_small.onnx`, `ch_ppocr_mobile_v2.0_cls_mobile.onnx`, `PP-OCRv6_rec_small.onnx` |
| Conda | **Non trouvé sur `PATH`** (`where.exe conda` : introuvable) |

## 3. Architecture de chaque prototype

- **Prototype A (`RapidOCREngine`)** :
  - Accepte une image `PIL.Image.Image` RGB ou un chemin de fichier.
  - Compatible avec l'API RapidOCR 3.x (`boxes`, `txts`, `scores`) et l'API historique (tuple).
  - Conserve le polygone à 4 points et calcule la `bbox` rectangulaire `[x1, y1, x2, y2]`.
  - Exporte `outputs/ocr/results.json` et `outputs/ocr/annotated.png`.
- **Prototype B (`experiments/omniparser/run_detector.py`)** :
  - Importe dynamiquement `YOLOv9Detector` depuis `<OMNIPARSER_REPO>/util/yolov9.py` (évite d'importer `util/utils.py`, qui initialise EasyOCR/PaddleOCR).
  - Paramètres CLI : `--image`, `--model-path`, `--omniparser-repo`, `--output-dir`, `--confidence-threshold`, `--image-size` (`1024` / `640`), `--device` (`auto`/`cuda`/`cpu`).
  - Retourne le type générique `interactive_region_candidate` sans label sémantique inventé.

## 4. Installation et configuration

- **RapidOCR (`.venv`)** :
  ```powershell
  .\.venv\Scripts\python.exe -m pip install rapidocr onnxruntime
  .\.venv\Scripts\rapidocr.exe check
  # -> Success! rapidocr is installed correctly!
  ```
- **OmniParser (`omniparser`)** : environnement isolé requis. Conda n'étant pas installé sur le poste, l'exécution réelle de `icon_detect_v3/model.pt` est documentée ci-dessous (non exécutée dans cette session) :
  ```powershell
  conda create -n omniparser python=3.12 -y
  conda activate omniparser
  # Installer PyTorch + TorchVision (CUDA) depuis https://pytorch.org/get-started/locally/
  pip install numpy pillow huggingface_hub
  git clone https://github.com/microsoft/OmniParser.git
  # Télécharger uniquement icon_detect_v3/model.pt depuis microsoft/OmniParser-v2.0
  python experiments/omniparser/run_detector.py `
    --image outputs/monitor_1.png `
    --model-path OmniParser/weights/icon_detect_v3/model.pt `
    --omniparser-repo OmniParser `
    --image-size 1024
  ```

## 5. Résultats de RapidOCR

Exécution réelle de `.\.venv\Scripts\python.exe experiments\ocr\run_ocr.py --image outputs\monitor_1.png --output-dir outputs\ocr --repeat 2` sur une capture MSS `1920x1080` :

| Métrique | Valeur mesurée |
|---|---|
| Temps d'initialisation | `0.7625 s` |
| Inférence #1 (à froid) | `3.1512 s` |
| Inférence #2 (à chaud) | `2.2199 s` |
| Éléments textuels détectés | `92` |
| JSON généré | `outputs/ocr/results.json` |
| Image annotée générée | `outputs/ocr/annotated.png` |

## 6. Résultats d'OmniParser (`icon_detect_v3`)

- **Test unitaire** (`tests/test_omniparser.py::test_annotate_detections_creates_png`) : **PASS** (annotation PNG validée sans poids).
- **Inférence réelle sur GPU/CPU** : **BLOCKED** — Conda n'est pas installé dans l'environnement et ni le dépôt `microsoft/OmniParser` ni les poids `icon_detect_v3/model.pt` ne sont présents localement.

## 7. Checklist de validation

| ID | Vérification | Statut | Détail |
|---|---|---|---|
| R01 | Installation RapidOCR + ONNX Runtime + `rapidocr check` | PASS | `rapidocr==3.10.1`, `onnxruntime==1.32.0` |
| R02 | RapidOCR sur capture MSS réelle (`monitor_1.png`) | PASS | `92` éléments détectés |
| R03 | Export JSON `outputs/ocr/results.json` normalisé | PASS | Validé par `run_ocr.py` et `test_ocr.py` |
| R04 | Annotation PNG `outputs/ocr/annotated.png` | PASS | Générée et vérifiée |
| R05 | Tests réels EN / FR / image blanche | PASS | `test_real_rapidocr_english_french_and_blank` |
| R06 | Gestion des entrées invalides et erreurs d'inférence | PASS | `OCRError` levée proprement |
| O01 | Script `experiments/omniparser/run_detector.py` (YOLOv9Detector seul) | PASS | Implémenté sans importer `util.utils` |
| O02 | Environnement Conda `omniparser` + poids `icon_detect_v3/model.pt` | BLOCKED | Conda absent sur le poste ; poids non téléchargés |
| O03 | Inférence réelle OmniParser `1024px` vs `640px` | BLOCKED | Dépend de O02 |
| T01 | Suite de tests complète `pytest` (Jour 2 + Jour 3) | PASS | `34 passed in 2.90s` |

## 8. Difficultés, limites et suite (Jour 4)

- **Difficulté principale** : absence de Conda sur `PATH` pour isoler l'environnement PyTorch/OmniParser.
- **Limites observées** :
  - RapidOCR CPU dépasse légèrement 3 s sur la toute première inférence (`3.1512 s`) mais passe à `2.2199 s` en régime chaud.
  - Les mesures RAM/VRAM et le benchmark OmniParser `1024px` vs `640px` restent à effectuer après installation de l'environnement isolé `omniparser`.
- **Préparation du Jour 4** : dès que l'environnement `omniparser` et `icon_detect_v3/model.pt` seront en place, exécuter `run_detector.py` sur le même jeu de captures MSS que RapidOCR, puis constituer le dataset annoté (30+ captures) pour l'évaluation quantitative.
