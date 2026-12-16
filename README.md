# TP Vision par ordinateur

Images, filtres de convolution, CNN et détection d'objets avec YOLO.

| Fichier | Contenu |
|---|---|
| `TP_vision_par_ordinateur.ipynb` | Notebook du TP |
| `exercices.py` | Fonctions des exercices 1, 3, 5 et 7 |
| `detecteur_temps_reel.py` | Détecteur YOLO sur webcam ou vidéo |
| `Resultats_TP_vision.pdf` | Captures des résultats |

## Installation

```
pip install numpy matplotlib opencv-python tensorflow ultralytics
```

## Détecteur en temps réel

```
python detecteur_temps_reel.py
python detecteur_temps_reel.py --classes "cell phone" bottle laptop
```

Touche Q pour quitter.

## Limites

- Le CNN CIFAR-10 est construit mais pas entraîné : le dataset n'était pas accessible dans l'environnement utilisé. Le code d'entraînement est dans le notebook.
- Le détecteur a été testé sur une vidéo de démonstration d'OpenCV, pas sur une webcam.
