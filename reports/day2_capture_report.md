# Rapport technique — Jour 2 : Développement et validation du module de capture d'écran

## 1. Introduction

- **Objectif du Jour 2** : concevoir, implémenter, tester et documenter un module autonome de capture d'écran sous Windows à l'aide de la bibliothèque open source **MSS**.
- **Contexte du PFA** : développement d'un Computer-Use Agent observant et interagissant avec un ordinateur exclusivement à partir de captures d'écran (sans API métier, DOM ni arbre d'accessibilité), en exécution locale.
- **Périmètre exact** : capture d'écran Windows avec MSS uniquement (`ScreenshotProvider`, `MSSCaptureProvider`, `Screenshot`, `MonitorInfo`), conversion RGB, métadonnées, export PNG, gestion d'erreurs et suite de tests `pytest`. Aucun module d'OCR, de détection visuelle, de modèle VLM, de PyAutoGUI ou de DXcam n'est inclus dans cette journée.

## 2. Environnement technique

| Composant | Valeur réelle relevée |
|---|---|
| Système d'exploitation | `Microsoft Windows NT 10.0.19045.0` (Windows 10) |
| Python | `3.12.10` (`C:\Program Files\Python312\python.exe`) |
| Environnement virtuel | `.venv` créé dans le projet |
| `mss` | `10.2.0` |
| `pillow` | `13.0.0` |
| `pytest` | `9.2.0` |
| Autres dépendances (`requirements.txt`) | `colorama==0.4.6`, `iniconfig==2.3.1`, `packaging==26.4`, `pluggy==1.7.0`, `Pygments==2.21.1` |
| Écrans détectés (MSS) | Index 0 (bureau virtuel) : `1920x1080` à `(left=0, top=0)` ; Index 1 (écran physique 1) : `1920x1080` à `(left=0, top=0)` |

> Un seul écran physique (`1920x1080`) est connecté dans l'environnement de test.

## 3. Architecture développée

```text
PerceptionEngine/
├── .venv/
├── src/
│   └── perception/
│       ├── __init__.py
│       └── capture/
│           ├── __init__.py
│           ├── base.py
│           └── mss_capture.py
├── tests/
│   ├── test_capture.py
│   └── test_validation.py
├── outputs/
│   ├── monitor_1.png
│   ├── virtual_desktop.png
│   └── region_sample.png
├── reports/
│   └── day2_capture_report.md
├── main.py
├── requirements.txt
└── README.md
```

### Responsabilité des composants

- **`src/perception/capture/base.py`** : définit les exceptions (`CaptureError`, `InvalidMonitorError`, `InvalidRegionError`), les dataclasses `MonitorInfo` et `Screenshot` (avec `save()` et `to_metadata()`), ainsi que l'interface abstraite `ScreenshotProvider`.
- **`src/perception/capture/mss_capture.py`** : implémente `MSSCaptureProvider` (compatible avec l'injection d'une fabrique MSS pour les tests) et la fonction utilitaire `bgra_to_rgb_image()`.
- **`main.py`** : script en ligne de commande permettant de lister les écrans, capturer un moniteur, le bureau virtuel ou une région, enregistrer les PNG dans `outputs/` et afficher les métadonnées.
- **`tests/test_capture.py` & `tests/test_validation.py`** : tests unitaires (mocks + conversion couleur + sauvegarde PNG + validation) et tests d'intégration réels sur Windows.

### Diagramme de fonctionnement

```mermaid
flowchart LR
    A["Appelant (main.py / tests / futur agent)"] --> B["ScreenshotProvider"]
    B --> C["MSSCaptureProvider"]
    C --> D["mss.MSS().grab(...)"]
    D --> E["bgra_to_rgb_image (BGRA -> RGB)"]
    E --> F["Screenshot (image PIL RGB + métadonnées)"]
    F --> G["save() -> PNG"]
```

### Interface `ScreenshotProvider` et structure `Screenshot`

- Méthodes abstraites de `ScreenshotProvider` : `list_monitors()`, `capture_monitor(monitor_index=1)`, `capture_virtual_desktop()`, `capture_region(left, top, width, height)`.
- Champs de `Screenshot` : `image` (`PIL.Image.Image`), `width`, `height`, `left`, `top`, `monitor_index` (`int | None`), `color_format` (`"RGB"`).

## 4. Implémentation

- **Capture d'un écran** : respecte la convention MSS (`0` = bureau virtuel, `1` = écran principal, `2+` = autres écrans physiques). Vérifie que `monitor_index` est un entier strict (exclut les booléens) et compris dans la plage `[0, len(monitors)-1]`.
- **Capture du bureau virtuel** : délègue à `capture_monitor(0)`.
- **Capture d'une région** : valide que `left`, `top`, `width`, `height` sont des entiers stricts et que `width > 0` et `height > 0`. Les coordonnées `left` et `top` sont conservées telles quelles dans le référentiel du bureau virtuel.
  - *Comportement hors limites* : MSS ne rejette pas systématiquement une région partiellement ou entièrement hors écran ; sous Windows (GDI BitBlt), les zones hors écran sont généralement remplies de noir ou peuvent lever une `ScreenShotError` selon le pilote.
- **Conversion RGB** : `Image.frombytes("RGB", size, bgra_bytes, "raw", "BGRX")`, qui inverse correctement les canaux B et R tout en ignorant le canal alpha.
- **Métadonnées & enregistrement PNG** : `Screenshot.to_metadata()` expose dimensions, origine, `monitor_index` et `color_format`. `Screenshot.save()` crée les répertoires parents, impose l'extension `.png` et enregistre avec `format="PNG"`.
- **Gestion des erreurs** : `InvalidMonitorError` et `InvalidRegionError` héritent de `CaptureError`. Toute `ScreenShotError` MSS ou exception inattendue est encapsulée dans `CaptureError`.

## 5. Résultats des tests

Exécution réelle de `.\.venv\Scripts\python.exe main.py` et `.\.venv\Scripts\python.exe -m pytest -v` :
- `28 passed` en `0.29s`.
- Captures de démonstration générées dans `outputs/` : `monitor_1.png` (`1920x1080`), `virtual_desktop.png` (`1920x1080`), `region_sample.png` (`640x360`, origine `640, 360`).

| ID | Critère | Méthode de vérification | Résultat observé | Statut |
|---|---|---|---|---|
| C01 | La capture représente correctement l'écran Windows. | Exécution de `main.py` (`outputs/monitor_1.png`) et `test_real_windows_monitor_virtual_and_region_capture` | Fichier généré (`1920x1080` RGB) sans erreur ; vérification visuelle humaine non automatisée | PASS |
| C02 | L'image enregistrée est au format PNG. | `test_save_and_reopen_png` et `test_real_windows_monitor_virtual_and_region_capture` | `reopened.format == "PNG"` | PASS |
| C03 | Les dimensions correspondent à la résolution capturée. | `test_real_windows_monitor_virtual_and_region_capture` | `primary.width/height == 1920x1080 == monitors[1]` | PASS |
| C04 | L'image retournée est bien en RGB. | `test_real_windows_monitor_virtual_and_region_capture` | `image.mode == "RGB"` et `color_format == "RGB"` | PASS |
| C05 | La capture d'un écran physique fonctionne. | `main.py` et `test_real_windows_monitor_virtual_and_region_capture` | Écran physique index 1 capturé (`1920x1080`) | PASS |
| C06 | La capture du bureau virtuel fonctionne, notamment en multi-écrans. | Bureau virtuel réel (1 écran) + mock multi-écrans (`test_mock_multi_monitor_and_virtual_desktop`) | Bureau virtuel réel OK (`1920x1080`) ; multi-écrans réel non testable (1 seul écran physique) | NOT APPLICABLE |
| C07 | Un index de moniteur invalide retourne une erreur explicite. | `test_invalid_monitor_index_raises_explicit_error` + `test_real_invalid_monitor_index_raises` | `InvalidMonitorError` levée avec plage valide | PASS |
| C08 | La capture d'une région rectangulaire fonctionne. | `main.py` (`outputs/region_sample.png`) + tests unitaires/réels | Région `640x360` et région `200x150` capturées | PASS |
| C09 | Les coordonnées originales `left` et `top` sont conservées. | `test_mock_region_capture_preserves_coordinates_and_dimensions` + test réel | `left` et `top` exacts dans `Screenshot` | PASS |
| C10 | Les dimensions d'une capture régionale sont exactes. | Tests unitaires et réels | `(width, height) == image.size` | PASS |
| C11 | Les couleurs RGB ne sont pas inversées pendant la conversion. | `test_bgra_to_rgb_channel_order_is_exact` | Rouge/Vert/Bleu/Blanc mappés exactement depuis BGRA | PASS |
| C12 | Une région de dimensions nulles ou négatives est rejetée. | `test_invalid_region_dimensions_are_rejected` | `InvalidRegionError` levée pour `0` et valeurs négatives | PASS |
| C13 | Les erreurs de capture sont gérées proprement. | `test_screenshot_error_is_wrapped_in_capture_error` + `test_region_screenshot_error_is_wrapped_in_capture_error` | `ScreenShotError` encapsulée dans `CaptureError` | PASS |
| C14 | Le fichier PNG enregistré peut être rouvert et vérifié. | `test_save_and_reopen_png` + test réel | Fichier rouvert avec Pillow, format/mode/dimensions/pixels conformes | PASS |
| C15 | Le module fonctionne indépendamment du futur agent IA. | Import autonome `from perception.capture import MSSCaptureProvider` et CLI `main.py` | Aucune dépendance vers un agent IA ou module externe | PASS |

## 6. Analyse des résultats

- **Fonctionnalités validées** : capture écran principal, bureau virtuel (mono-écran), capture régionale, préservation des métadonnées, conversion BGRA → RGB sans inversion, export/réouverture PNG, validation stricte des entrées et encapsulation des erreurs MSS.
- **Limitations connues** :
  - Environnement mono-écran uniquement : le multi-écrans physique (C06 réel) n'a pas pu être vérifié matériellement (seule la logique via mock est validée).
  - La vérification visuelle subjective de `outputs/monitor_1.png` (absence d'artefacts ou écran noir lié à une session verrouillée) doit être confirmée manuellement par l'utilisateur.
  - Les coordonnées de région hors limites ne sont pas rejetées a priori mais documentées.
- **Alerte technique rencontrée et corrigée** : `mss==10.2.0` émettait un `DeprecationWarning` pour `mss.mss` ; la fabrique par défaut a été basculée vers `mss.MSS`.

## 7. Conclusion

Le module de capture d'écran développé répond aux objectifs du Jour 2 : il est autonome, typé, modulaire, testé avec `pytest` et prêt à être réutilisé par les futures étapes du pipeline sans dépendance à MSS hors de `mss_capture.py`.

## 8. Préparation du Jour 3

La structure `Screenshot` fournit directement :
- `screenshot.image` (image PIL `RGB` en résolution native, convertible sans perte vers un tableau NumPy `np.array(screenshot.image)` pour **OpenCV** ou **RapidOCR**).
- `screenshot.left` et `screenshot.top` pour recaler les boîtes englobantes (OCR, détecteurs graphiques, futurs modèles de vision) dans le référentiel global du bureau virtuel Windows.
