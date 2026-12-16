"""Detecteur d'objets en temps reel avec YOLO.

Webcam :            python detecteur_temps_reel.py
Fichier video :     python detecteur_temps_reel.py --source video.avi
Filtrer :           python detecteur_temps_reel.py --classes "cell phone" bottle laptop
Capture sans ecran: python detecteur_temps_reel.py --source video.avi --capture sortie.jpg --images 60
Quitter : touche Q
"""
import argparse
import time

import cv2
from ultralytics import YOLO


def ids_des_classes(model, noms):
    """Convertit des noms de categories en identifiants YOLO (None = toutes)."""
    if not noms:
        return None
    par_nom = {nom: i for i, nom in model.names.items()}
    inconnus = [n for n in noms if n not in par_nom]
    if inconnus:
        raise SystemExit(f"Categories inconnues : {inconnus}\nDisponibles : {sorted(par_nom)}")
    return [par_nom[n] for n in noms]


def annoter(model, frame, classes, conf, debut):
    """Niveaux 1 a 3 : detection, boites, compteurs et FPS."""
    result = model(frame, conf=conf, classes=classes, verbose=False)[0]
    image = result.plot()
    noms = [result.names[int(c)] for c in result.boxes.cls]
    fps = 1 / max(time.time() - debut, 1e-6)
    texte = f"Objets : {len(noms)} | Personnes : {noms.count('person')} | FPS : {fps:.1f}"
    cv2.rectangle(image, (0, 0), (image.shape[1], 32), (0, 0, 0), -1)
    cv2.putText(image, texte, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return image, noms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="numero de webcam ou chemin d'une video")
    p.add_argument("--classes", nargs="*", help="categories a conserver")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--capture", help="enregistre la derniere image au lieu d'ouvrir une fenetre")
    p.add_argument("--images", type=int, default=0, help="nombre maximum d'images (0 = illimite)")
    a = p.parse_args()

    model = YOLO("yolo11n.pt")
    classes = ids_des_classes(model, a.classes)
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    n, image = 0, None
    while cap.isOpened():
        debut = time.time()
        success, frame = cap.read()
        if not success:
            break
        image, noms = annoter(model, frame, classes, a.conf, debut)
        n += 1
        if a.capture is None:
            cv2.imshow("Detection YOLO (Q pour quitter)", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if a.images and n >= a.images:
            break
    cap.release()
    if a.capture and image is not None:
        cv2.imwrite(a.capture, image)
        print(f"{n} images traitees, derniere image : {len(noms)} objets -> {a.capture}")
    elif a.capture is None:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
