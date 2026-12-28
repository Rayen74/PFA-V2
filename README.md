# PerceptionEngine — Module de capture d'écran (Jour 2)

Module autonome et modulaire de capture d'écran sous Windows basé sur **MSS** (`mss==10.2.0`) et **Pillow** (`pillow==13.0.0`). Il constitue la première brique de l'architecture du Computer-Use Agent :

`Screenshot Capture → Image Processing → Visual Perception → Context Understanding → Reasoning → Action → Verification`

## Structure du projet

```text
PerceptionEngine/
├── .venv/
├── src/
│   └── perception/
│       ├── __init__.py
│       └── capture/
│           ├── __init__.py
│           ├── base.py          # Interface ScreenshotProvider, Screenshot, MonitorInfo, exceptions
│           └── mss_capture.py   # Implémentation MSS + conversion BGRA → RGB
├── tests/
│   ├── test_capture.py          # Tests unitaires (mocks + RGB + PNG) et réels Windows
│   └── test_validation.py       # Tests de validation des paramètres et gestion d'erreurs
├── outputs/                     # Captures PNG générées par main.py
├── reports/
│   └── day2_capture_report.md   # Rapport technique de validation du Jour 2
├── main.py                      # Script CLI de démonstration
├── requirements.txt             # Dépendances figées
└── README.md
```

## Installation

Sous Windows (PowerShell) :

```powershell
# Créer et activer l'environnement virtuel
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Installer les dépendances
python -m pip install -r requirements.txt
```

## Utilisation

```powershell
# Démonstration complète (moniteur 1, bureau virtuel, région centrale)
.\.venv\Scripts\python.exe main.py

# Lister uniquement les écrans détectés
.\.venv\Scripts\python.exe main.py --list-monitors

# Capturer un écran spécifique
.\.venv\Scripts\python.exe main.py --monitor 1

# Capturer le bureau virtuel complet
.\.venv\Scripts\python.exe main.py --virtual-desktop

# Capturer une région rectangulaire (left top width height)
.\.venv\Scripts\python.exe main.py --region 100 100 640 360 --output-dir outputs
```

## Utilisation programmatique

```python
from perception.capture import MSSCaptureProvider

provider = MSSCaptureProvider()
shot = provider.capture_monitor(1)
print(shot.to_metadata())
shot.save("outputs/primary.png")
```

## Convention des écrans (MSS)

- **Index 0** : bureau virtuel complet (combinaison de tous les écrans).
- **Index 1** : premier écran physique (généralement l'écran principal).
- **Index 2+** : écrans physiques supplémentaires.

## Exécuter les tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
