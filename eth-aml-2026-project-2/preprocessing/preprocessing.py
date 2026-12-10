"""Chargement des exports ROI et normalisation commune aux deux U-Nets.

Depuis un notebook dans un dossier voisin (comme augmentation/) :

    import sys; sys.path.append("../preprocessing")
    from preprocessing import load_preprocessed_data, normalise
    train_roi_data = load_preprocessed_data("../data/processed/train_roi.pkl.gz")

Depuis le dossier du projet, enlever les "../".

Les images exportées sont en float32 [0, 1], au format (H, W, T).
Pour le modèle, extraire une frame et ajouter le canal : (1, H, W).
Appliquer l'augmentation à l'image et à ses masques ensemble, puis normalise.
"""

import gzip
import pickle
from pathlib import Path

import numpy as np


def save_preprocessed_data(data, path):
    """Écrit un pickle gzip ; le fichier final apparaît après écriture complète."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with gzip.open(temporary_path, "wb", compresslevel=1) as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(path)
    return path


def load_preprocessed_data(path):
    """Charge la liste de vidéos produite par preProcessing.ipynb."""
    with gzip.open(Path(path), "rb") as file:
        return pickle.load(file)


def prepare_full_size(item):
    """Prétraitement pleine résolution pour le U-Net de valve (sans export).

    item : une vidéo de train.pkl ou test.pkl, item["video"] en (H, W, T) uint8.
    Retourne le masque du cône (H, W) booléen et stats = {"mean", "std"} en [0, 1],
    avec les mêmes formules que preProcessing.ipynb. Les frames se chargent
    ensuite une par une : item["video"][:, :, t] / 255 (déjà à 0 hors du cône).
    """
    video = item["video"]
    cone = np.any(video > 0, axis=2)
    inside = video[cone]
    stats = {"mean": float(inside.mean() / 255.0),
             "std": max(float(inside.std() / 255.0), 1e-6)}
    return cone, stats


def normalise(frame, stats, cone_mask):
    """Standardise juste avant le U-Net, après augmentation et éventuel crop.

    frame et cone_mask : tableaux NumPy ou tenseurs PyTorch alignés, de même
    type et sur le même appareil. Le masque peut avoir des valeurs booléennes
    ou 0/1. Les statistiques sont celles du cône de la vidéo originale, en [0, 1].
    En entraînement, le masque doit suivre les transformations de l'image.
    En validation et au test, appliquer directement cette fonction sans augmenter.
    """
    mean = stats["mean"]
    std = max(stats["std"], 1e-6)
    return ((frame - mean) / std) * (cone_mask > 0.5)
