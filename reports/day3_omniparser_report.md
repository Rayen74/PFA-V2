# Rapport technique — Jour 3 : Mise en place et validation d'OmniParser V2 (`icon_detect_v3`)

## A. Objectif

Installer, configurer et évaluer de manière isolée le détecteur graphique **OmniParser V2 (`icon_detect_v3`, YOLOv9-E)** dans le dépôt `PerceptionEngine` (PFA-V2), sur la capture MSS existante `outputs/monitor_1.png`, sans fusion avec RapidOCR ni ajout d'autres composants.

## B. Environnement réel

| Composant | Valeur réelle relevée |
|---|---|
| OS | Windows 10 (`Microsoft Windows NT 10.0.19045.0`) |
| Python (`.venv-omniparser`) | `3.12.10` |
| PyTorch | `2.16.0+cu132` |
| TorchVision | `0.29.2+cu132` |
| `torch.cuda.is_available()` | `True` |
| GPU | `NVIDIA GeForce RTX 3050 Laptop GPU` (compute capability `(8, 6)`) |
| VRAM totale | `4096 MiB` |
| Driver NVIDIA | `610.91` |
| `torchvision.ops.batched_nms` | Disponible (`True`) |
| Test tenseur CUDA | `cuda_tensor_sum: 12.0` |
| Dépôt OmniParser | Cloné en frère : `..\OmniParser` (`https://github.com/microsoft/OmniParser.git`) |
| Poids `icon_detect_v3/model.pt` | Téléchargé (`refs/pr/37`) : `..\OmniParser\weights\icon_detect_v3\model.pt` (`281 182 680` octets) |

## C. Installation et préparation

1. Création de l'environnement isolé `.venv-omniparser` (`.venv` RapidOCR inchangé).
2. Installation de `torch==2.16.0`, `torchvision==0.29.2` (`https://download.pytorch.org/whl/cu132`), `numpy==2.5.5`, `pillow==13.0.0`, `huggingface_hub==2.8.0`.
3. Clonage de `microsoft/OmniParser` dans `..\OmniParser`.
4. Téléchargement de `icon_detect_v3/model.pt` via `hf.exe download microsoft/OmniParser-v2.0 icon_detect_v3/model.pt --revision refs/pr/37 --local-dir ..\OmniParser\weights`.
5. Correction de `experiments/omniparser/run_detector.py` après inspection de `util/yolov9.py` : passage de l'ancien appel erroné à l'API réelle `detector.predict(source=image, conf=..., imgsz=...)` retournant `[Result(Boxes(xyxy, conf))]`, avec synchronisation CUDA, mesure froid/chaud (médiane & P95), mémoire GPU allouée/réservée, validation des bboxes et export de `results.json`, `metrics.json` et `annotated.png`.

## D. Architecture du pipeline détecteur

```text
Existing Screenshot (outputs/monitor_1.png)
        |
        v
Image Loading (PIL RGB)
        |
        v
OmniParser YOLOv9Detector (util/yolov9.py)
        |
        v
Detection Results ([Result(Boxes(xyxy, conf))])
        |
        v
Bounding Box Extraction & Validation
        |
        v
JSON Serialization (results.json + metrics.json)
        |
        v
Annotated Screenshot (annotated.png)
```

## E. Résultats (640 et 1024)

Les deux exécutions (`--image-size 640` et `--image-size 1024` sur `--device cuda`) ont échoué à l'initialisation du modèle :

```text
File "..\OmniParser\util\yolov9.py", line 50, in __init__
    self.model = torch.jit.load(str(self.model_path), map_location=self.device).eval()
AttributeError: module 'torch.jit' has no attribute 'load'
```

**Cause racine identifiée** : la roue `torch==2.16.0+cu132` installée ne fournit plus `torch.jit.load` (TorchScript), alors que `OmniParser/util/yolov9.py` charge `icon_detect_v3/model.pt` via `torch.jit.load(...)`.

| Métrique | 640 | 1024 |
|---|---:|---:|
| Initialization time | Échec (`AttributeError`) | Échec (`AttributeError`) |
| First inference | NON EXÉCUTÉ | NON EXÉCUTÉ |
| Subsequent inference | NON EXÉCUTÉ | NON EXÉCUTÉ |
| Number of detections | NON EXÉCUTÉ | NON EXÉCUTÉ |
| GPU allocated / reserved | NON EXÉCUTÉ | NON EXÉCUTÉ |
| Detection quality | NON EXÉCUTÉ | NON EXÉCUTÉ |

## F. Observations visuelles

Non applicable pour cette passe car aucune image annotée n'a pu être générée par le modèle.

## G. Limites et points d'attention

- La détection générique `interactive_region_candidate` n'est pas une classification sémantique (`button`, `input`, etc.).
- Un nombre de détections ne mesure pas une précision sans ground truth annoté.
- Une seule capture (`outputs/monitor_1.png`) ne constitue pas un benchmark représentatif.
- L'OCR n'est pas intégré à cette expérience isolée et aucune action souris/clavier ni Target Grounding n'est implémenté.
- **Blocage technique concret** : incompatibilité entre `torch==2.16.0+cu132` (sans `torch.jit.load`) et `OmniParser/util/yolov9.py`.

## H. Verdict

**PARTIAL / BLOCKED (inférence)** :
- Environnement `.venv-omniparser`, PyTorch/CUDA, `batched_nms`, dépôt `..\OmniParser`, poids `icon_detect_v3/model.pt` (281 Mo) et script `run_detector.py` corrigé : **PASS**.
- Inférence réelle à 640 et 1024 : **BLOCKED** par l'absence de `torch.jit.load` dans `torch==2.16.0+cu132`.

**Action corrective recommandée** : installer dans `.venv-omniparser` une version de PyTorch CUDA qui conserve `torch.jit.load` (ex. série `torch 2.5.x–2.8.x` compatible avec le driver NVIDIA) ou charger le modèle via une API compatible, puis relancer les deux commandes documentées dans `experiments/omniparser/README.md`.
