# Audit technique final — Journée 3 : PFA-V2 / PerceptionEngine

**Rôle :** Senior Computer Vision Engineer & Technical Project Auditor  
**Date de l'audit :** 29 décembre 2026  
**Dépôt audité :** `PerceptionEngine` (`d9ed068` + modifications locales non commitées)

---

## 1. Résumé exécutif

La Journée 3 avait pour objectif de développer et tester de manière indépendante deux composants de perception visuelle sur de vraies captures d'écran Windows :
1. **Reconnaissance de texte (OCR)** via **RapidOCR** (`3.10.1`, ONNX Runtime CPU).
2. **Détection de régions interactives / éléments graphiques** via **OmniParser V2 (`icon_detect_v3`, YOLOv9-E)** exécuté sur GPU **CUDA**.

L'audit des fichiers réellement présents sur disque, des résultats JSON, des images annotées, du code et de la suite de tests (`pytest`) confirme que **les deux prototypes sont réellement opérationnels** et produisent des sorties structurées valides, reproductibles et inspectables.

Cependant, les **taux de précision quantitatifs** visés pour la semaine 1 (95 % OCR, 90 % détection graphique) **ne sont pas encore mesurés** faute de jeu de données annoté (*ground truth*). Par ailleurs, les deux rapports existants (`day3_perception_report.md` et `day3_omniparser_report.md`) sont **obsolètes** car ils indiquent encore un blocage sur OmniParser alors que les exécutions `640` et `1024` ont depuis abouti grâce à un shim de compatibilité dans `experiments/omniparser/run_detector.py`.

**Décision finale : `GO WITH CONDITIONS` — Journée 3 fonctionnellement terminée sous réserves.** Le passage à la Journée 4 (constitution du dataset annoté) est **autorisé sous conditions**.

---

## 2. Rappel des objectifs de J3

Conformément au cahier des charges de la semaine 1 :
- **Inclus dans J3** : reconnaissance de texte (OCR), détection des éléments graphiques et régions interactives, extraction des coordonnées, production de sorties structurées (JSON + images annotées), vérification sur de vraies captures d'écran, mesure des temps d'exécution et documentation des limites.
- **Hors scope de J3** : fusion OCR + OmniParser, classification sémantique fiable (`button`, `input`, etc.), intégration de VLM (Florence-2, Qwen3-VL), Target Grounding, exécution d'actions souris/clavier, et validation statistique finale sur dataset complet (30+ captures annotées).

---

## 3. État réel du dépôt et des expérimentations

### 3.1 État Git
- Branche sur le commit `d9ed068` (`first commit`).
- Fichiers modifiés localement : `.gitignore`, `main.py`.
- Fichiers non suivis (ajoutés pour J3) : `experiments/`, `outputs/`, `reports/day3_omniparser_report.md`, `reports/day3_perception_report.md`, `src/perception/ocr/`, `tests/test_ocr.py`, `tests/test_omniparser.py`.

### 3.2 Suite de tests
- Exécution vérifiée lors de l'audit : `.\.venv\Scripts\python.exe -m pytest -q`
- Résultat : **`34 passed in 3.67s`** (100 % de réussite).

### 3.3 Artefacts réellement présents sur disque

| Composant | Emplacement | Fichiers vérifiés |
|---|---|---|
| Capture de référence | `outputs/monitor_1.png` | PNG `1920 × 1080` (bureau Windows) |
| RapidOCR | `outputs/ocr/` | `results.json`, `annotated.png` |
| OmniParser 640 (bureau) | `outputs/omniparser/run_640/` | `results.json`, `metrics.json`, `annotated.png` |
| OmniParser 1024 (bureau) | `outputs/omniparser/run_1024/` | `results.json`, `metrics.json`, `annotated.png` |
| OmniParser 1024 (IDE) | `outputs/browser/omniparser_1024/` | `results.json`, `metrics.json`, `annotated.png` |
| OmniParser 1024 (Chrome / ChatGPT) | `outputs/runs/1308-29-12-26/omniparser_1024/` | `results.json`, `metrics.json`, `annotated.png` |

---

## 4. Audit RapidOCR

### 4.1 Ce qui fonctionne (vérifié par code et exécution)
- Environnement `.venv` : `rapidocr==3.10.1`, `onnxruntime==1.32.0` (CPU), Python `3.12.10`.
- Script CLI : `experiments/ocr/run_ocr.py` exécutable avec `--image`, `--output-dir`, `--repeat`.
- Sorties structurées (`outputs/ocr/results.json`) : **92 éléments** extraits sur `monitor_1.png` (`1920 × 1080`).
- Vérification programmatique du JSON :
  - **0 texte vide** (`empty=0`).
  - **0 bounding box invalide ou hors limites** (`bad_bbox=0`).
  - Polygones à 4 points et `bbox` `[x1, y1, x2, y2]` cohérents.
  - Confiance : `min = 0.5448`, `moyenne = 0.9812`, `max = 1.0000`.
  - Seuls **3 éléments** ont un score `< 0.80` :
    - `text_074` : `'P'` (`0.7497`)
    - `text_087` : `'M'` (`0.5448`)
    - `text_090` : `'小'` (`0.7057`) — caractère chinois probable sur une icône ou un artefact visuel.

### 4.2 Ce qui est mesuré vs non mesuré
- **Mesuré** (selon `reports/day3_perception_report.md`) :
  - Initialisation : `0.7625 s`
  - 1re inférence (à froid) : `3.1512 s`
  - 2e inférence (à chaud) : `2.2199 s`
- **Non mesuré** : taux de reconnaissance réel (*exact match* / *Character Error Rate* — CER) sur une transcription de référence annotée. Les **92 régions** et la moyenne de confiance de `0.9812` ne prouvent **pas** l'atteinte de l'objectif de 95 % de précision OCR.

---

## 5. Audit OmniParser V2 (`icon_detect_v3`)

### 5.1 Déblocage technique (shim PyTorch)
- Environnement isolé `.venv-omniparser` : `torch==2.16.0+cu132`, `torchvision==0.29.2+cu132`, GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (4096 MiB).
- Problème initial : `torch==2.16.0+cu132` a retiré `torch.jit.load` du namespace principal, provoquant une `AttributeError` dans `..\OmniParser\util\yolov9.py` (ligne 50).
- Solution présente dans `experiments/omniparser/run_detector.py` (lignes 188–194) : ajout d'un shim non invasif redirigeant `torch.jit.load` vers `torch.jit._serialization.load` (avec `# type: ignore`). Un `FutureWarning` est émis mais l'inférence fonctionne intégralement sur CUDA sans modifier le dépôt externe `OmniParser`.

### 5.2 Validation des sorties JSON sur disque
Vérification programmatique des 4 exécutions OmniParser présentes :

| Run | Image | Détections | `bad_bbox` | Plage confiance | `>= 0.7` | `0.4 – 0.69` | `< 0.4` | Médiane (warm) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `outputs/omniparser/run_640` | Bureau | `11` | `0` | `[0.2893 .. 0.5928]` | `0` | `9` | `2` | `0.0951 s` |
| `outputs/omniparser/run_1024` | Bureau | `38` | `0` | `[0.2539 .. 0.8276]` | `9` | `1` | `28` | `0.1705 s` |
| `outputs/browser/omniparser_1024` | Antigravity IDE | `63` | `0` | `[0.2510 .. 0.7217]` | `1` | `22` | `40` | `0.1713 s` |
| `outputs/runs/1308-29-12-26/omniparser_1024` | Chrome (ChatGPT) | `95` | `0` | `[0.2546 .. 0.8530]` | `30` | `27` | `38` | `0.1762 s` |

### 5.3 Observations visuelles (non équivalentes à une mesure IoU)
- **Détections correctes** :
  - *Bureau (1024)* : bouton Démarrer, barre de recherche, icônes de la barre des tâches (`0.71–0.83`), icônes système, et quelques raccourcis/dossiers.
  - *IDE (1024)* : menus supérieurs, barre latérale gauche, explorateur de fichiers, barre d'outils en haut à droite, bouton d'envoi.
  - *Navigateur Chrome / ChatGPT (1024)* : quasi-totalité des onglets, contrôles de navigation, barre d'adresse, favoris, liens de barre latérale, icônes d'action sous les messages, zone de saisie `+ Ask ChatGPT` (`0.80`), boutons `Think` (`0.76`) et vocal (`0.77`).
- **Détections manquées** : sur le bureau Windows, de nombreuses icônes (Discord, Brave, Docker, Zoom, dossiers centraux) ne sont pas détectées à `conf=0.25`.
- **Détections multiples / redondantes** : séparation icône/label sur le bureau ; boîtes imbriquées dans la barre latérale et les favoris sur Chrome/ChatGPT.
- **Détections incorrectes / bruit** : rares petites détections isolées à faible score (`0.25–0.35`) sur des zones de texte ou des icônes partielles.
- **Limite sémantique** : toutes les sorties portent le type générique `interactive_region_candidate`. Les noms humains donnés dans les analyses proviennent d'une interprétation visuelle des images annotées, pas du modèle.

---

## 6. Comparaison 640 / 1024 (sur `monitor_1.png`)

| Métrique | `run_640` | `run_1024` | Observation |
|---|---:|---:|---|
| Régions détectées | `11` | `38` | `+245 %` de régions à `1024px` |
| Confiance max | `0.5928` | `0.8276` | Nettement meilleure sur la barre des tâches |
| Régions `>= 0.70` | `0` | `9` | `640px` manque de finesse sur 1080p |
| Médiane à chaud | `0.0951 s` | `0.1751 s` (`metrics.json`) | Les deux sont très largement `< 3 s` |
| VRAM allouée | `596.1 MiB` | `1093.16 MiB` | Compatibles RTX 3050 (4 Go) |
| VRAM réservée | `658.0 MiB` | `1570.0 MiB` | Marge VRAM restante `> 2 Go` |

**Conclusion technique** : `1024px` est nettement préférable à `640px` sur des captures `1920 × 1080`, pour un surcoût de latence négligeable (`~80 ms`).

---

## 7. Évaluation des performances (objectifs semaine 1)

| Indicateur | Objectif | Concerne J3 ? | Mesuré ? | Méthode | Statut |
|---|---:|---|---|---|---|
| Reconnaissance du texte | `95 %` | Évaluation ultérieure (J4+) | **Non** | Nécessite ground truth + CER / Exact Match | **Non vérifié** |
| Détection graphique | `90 %` | Évaluation ultérieure (J4+) | **Non** | Nécessite ground truth + IoU / mAP | **Non vérifié** |
| Temps de traitement | `< 3 s/image` | Oui (indicateur préliminaire) | **Oui** | Chronométrage froid/chaud (RapidOCR CPU + OmniParser CUDA) | **Atteint à chaud** (OCR `2.22 s`, OmniParser `0.18 s`) ; **à froid** OCR dépasse légèrement (`3.15 s`) |
| Applications couvertes | `>= 3` | Partiellement | **Oui** (3 scènes distinctes) | Bureau Windows, Antigravity IDE, Chrome/ChatGPT | **Atteint sur OmniParser** (OCR testé sur 1 seule scène à ce stade) |
| Dataset annoté | `>= 30` captures | Non (objectif J4) | **Non** | Hors scope J3 | **Non vérifié (J4)** |

---

## 8. Tableau de conformité J3-01 à J3-10

| ID | Critère | Statut | Preuve exacte |
|---|---|---|---|
| **J3-01** | OCR installé et opérationnel | **PASS** | `rapidocr==3.10.1`, `onnxruntime==1.32.0`, `outputs/ocr/results.json` |
| **J3-02** | Reconnaissance du texte | **PASS** | 92 textes non vides extraits (`conf_avg=0.9812`, `empty=0`) |
| **J3-03** | Coordonnées textuelles | **PASS** | `bad_bbox=0`, polygones 4 points et `bbox` dans `1920 × 1080` |
| **J3-04** | Détecteur graphique opérationnel | **PASS** | 4 runs CUDA réussis (`run_640`, `run_1024`, `IDE`, `Chrome/ChatGPT`) |
| **J3-05** | Extraction des régions graphiques | **PASS** | `results.json` valides, `bad_bbox=0`, scores présents sur tous les runs |
| **J3-06** | Visualisation des détections | **PASS** | `annotated.png` généré et inspecté pour OCR et les 4 runs OmniParser |
| **J3-07** | Résultats structurés | **PASS** | Schémas JSON valides, sérialisés proprement avec métriques |
| **J3-08** | Tests de fonctionnement | **PASS** | `pytest` : `34 passed in 3.67s` |
| **J3-09** | Performance mesurée | **PASS** | Temps d'init, froid, chaud (médiane & P95) et VRAM mesurés et enregistrés |
| **J3-10** | Limites documentées | **PARTIAL** | Limites documentées, mais `day3_omniparser_report.md` et `day3_perception_report.md` affichent encore `BLOCKED` |

---

## 9. Problèmes et limites identifiés

1. **Documentation désynchronisée (mineur)** : les rapports `day3_perception_report.md` et `day3_omniparser_report.md` mentionnent encore un échec/blocage sur OmniParser alors que les runs ont été exécutés avec succès.
2. **Dépendance à un shim PyTorch** : `torch==2.16.0+cu132` requiert le shim `torch.jit.load = torch.jit._serialization.load` (avec `FutureWarning`). Acceptable pour le prototype, à stabiliser à long terme (version PyTorch figée ou export compatible).
3. **Absence de mesure de précision sur ground truth** : aucune métrique CER (OCR) ni IoU/precision/recall (OmniParser).
4. **Absence de RapidOCR sur les nouvelles scènes** : OCR n'a été exécuté que sur le bureau (`monitor_1.png`), pas encore sur l'IDE ni sur Chrome/ChatGPT.
5. **Bruit / doublons OmniParser** : boîtes imbriquées à faible score (`0.25–0.39`) nécessitant un post-traitement (NMS / inclusion) lors de la fusion.
6. **Modifications Git non commitées** : le travail de J3 n'est pas encore versionné dans un commit propre.

---

## 10. Travail restant

- **Avant de clôturer proprement J3 (minimal, ~10 min)** :
  1. Mettre à jour `day3_omniparser_report.md` et `day3_perception_report.md` pour refléter l'état réel (non bloqué) et les métriques de `run_640` / `run_1024`.
  2. Commiter les changements de J3 dans Git (en vérifiant `.gitignore` pour ne pas versionner de fichiers lourds inutiles).
- **Reporté à J4 (par conception)** :
  1. Capturer et annoter au moins **30 captures** couvrant **au moins 3 applications**.
  2. Exécuter **RapidOCR + OmniParser (1024)** sur ce dataset pour obtenir les prédictions de référence.
  3. Calculer les vraies métriques quantitatives (**CER** pour OCR, **IoU / Precision / Recall** pour la détection graphique).
  4. Tester la déduplication des boîtes redondantes et la fusion OCR + OmniParser.

---

## 11. Décision finale

### **GO WITH CONDITIONS — Journée 3 fonctionnellement terminée sous réserves**

- **Niveau A (Prêt à passer à J4) : OUI.** RapidOCR et OmniParser V2 fonctionnent tous les deux sur de vraies captures Windows, produisent des JSON valides avec `0` bounding box invalide, des images annotées inspectables et des latences à chaud très inférieures à 3 s.
- **Niveau B (Qualité quantitativement validée) : NON ENCORE.** Les seuils de 95 % (OCR) et 90 % (détection graphique) ne peuvent pas être déclarés atteints sans dataset annoté (*ground truth*), qui est précisément l'objet de la Journée 4.

---

## 12. Conditions précises de passage à J4

1. Conserver le shim `torch.jit.load` dans `experiments/omniparser/run_detector.py` (ne pas supprimer `.venv-omniparser` tant que PyTorch n'est pas figé sur une autre version).
2. Utiliser la résolution **`1024px`** (et non `640px`) comme référence pour les captures `1920 × 1080` en J4.
3. Ne pas présenter les labels humains des analyses visuelles comme des sorties sémantiques du modèle `icon_detect_v3`.
4. Prévoir dès J4 le calcul des métriques sur ground truth (**CER** pour RapidOCR, **IoU** pour OmniParser) sur les 30+ captures multi-applications.
5. Mettre à jour les deux anciens rapports J3 pour garder une traçabilité cohérente dans le dépôt.
