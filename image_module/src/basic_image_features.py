#!/usr/bin/env python3
"""Proste cechy miniaturek (kolory, jasność, kontrast, krawędzie, opcjonalnie twarze).

Zestaw cech do analizy wstępnej i baseline'u (regresja logistyczna / RF).
Twarze wykrywane są kaskadą Haara (metoda przybliżona, bez rozpoznawania emocji).

Przykład:
  python src/basic_image_features.py --subset data/subset.csv --thumb-root data/raw --faces
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

MAX_SIDE = 320  # wszystkie miniatury skalujemy do tego rozmiaru - cechy są porównywalne


def load_rgb(path: Path, max_side: int = MAX_SIDE) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    return np.asarray(img)


def colorfulness(rgb: np.ndarray) -> float:
    """Miara 'kolorowości' Hasslera-Süsstrunka (2003)."""
    r, g, b = [rgb[..., i].astype(np.float32) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    std = np.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean = np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std + 0.3 * mean)


def load_face_detector():
    """Kaskada Haara z OpenCV; zwraca None, jeśli niedostępna w tej instalacji."""
    try:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        det = cv2.CascadeClassifier(str(path))
        return None if det.empty() else det
    except Exception:
        return None


def image_features(rgb: np.ndarray, face_detector=None) -> dict:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    feats = {
        "mean_saturation": float(sat.mean()),
        "share_high_saturation": float((sat > 0.7).mean()),
        "mean_brightness": float(val.mean()),
        "contrast": float(gray.std() / 255.0),
        "colorfulness": colorfulness(rgb),
        "edge_density": float((edges > 0).mean()),  # prosty wskaźnik 'zagęszczenia' (np. napisy)
    }
    if face_detector is not None:
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        area = sum(int(w) * int(h) for (_, _, w, h) in faces) / float(gray.size)
        feats["face_count"] = int(len(faces))
        feats["face_area_ratio"] = float(min(area, 1.0))
    return feats


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", default="data/subset.csv")
    p.add_argument("--thumb-root", default="data/raw", help="folder, względem którego liczone jest thumb_relpath")
    p.add_argument("--out", default="data/features_basic.csv")
    p.add_argument("--faces", action="store_true", help="dodaj liczbę i powierzchnię twarzy (Haar)")
    args = p.parse_args(argv)

    df = pd.read_csv(args.subset)
    root = Path(args.thumb_root)
    detector = None
    if args.faces:
        detector = load_face_detector()
        if detector is None:
            print("UWAGA: kaskada Haara niedostępna - pomijam cechy twarzy.")

    rows, missing = [], 0
    for i, row in enumerate(df.itertuples(index=False), 1):
        rel = getattr(row, "thumb_relpath", "")
        path = root / rel if isinstance(rel, str) and rel else None
        feats = {"video_id": row.video_id}
        if path is not None and path.is_file():
            try:
                feats.update(image_features(load_rgb(path), detector))
            except Exception as exc:  # uszkodzony plik itp.
                print(f"  błąd przy {row.video_id}: {exc}")
                missing += 1
        else:
            missing += 1
        rows.append(feats)
        if i % 200 == 0:
            print(f"  {i}/{len(df)}")

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Zapisano {len(out)} wierszy -> {args.out} (bez miniatury/cech: {missing})")
    if missing == len(df):
        sys.exit("Nie policzono żadnych cech - sprawdź --thumb-root i kolumnę thumb_relpath.")


if __name__ == "__main__":
    main()
