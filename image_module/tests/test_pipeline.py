"""Testy na danych syntetycznych - nie wymagają zbioru, internetu ani langdetect.

Uruchomienie:  pytest -q
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import basic_image_features as bif  # noqa: E402
import build_subset as bs  # noqa: E402
import download_frames as df_mod  # noqa: E402


def fake_english_prob(title):
    """Zastępnik langdetect: 'angielski' = zawiera typowe angielskie słowa."""
    t = f" {str(title).lower()} "
    return 1.0 if any(w in t for w in (" the ", " you ", " and ", " this ")) else 0.0


def make_dataset(root: Path, n_channels=14, per_channel=60, seed=0, thumb_subdir="Thumbnail") -> Path:
    """Syntetyczny odpowiednik Final_data.csv + folder Thumbnail/."""
    rng = np.random.default_rng(seed)
    (root / thumb_subdir).mkdir(parents=True, exist_ok=True)
    rows = []
    for c in range(n_channels):
        p_click = 0.8 if c < n_channels // 2 else 0.2  # kanały 'typowo clickbaitowe' vs 'rzetelne'
        for i in range(per_channel):
            vid = f"c{c:02d}v{i:03d}"
            label = int(rng.random() < p_click)
            english = rng.random() > 0.15
            title = (f"The best thing you will see and this is {vid}" if english
                     else f"To jest najlepszy film w historii {vid}")
            has_thumb = rng.random() > 0.05
            if has_thumb:
                img = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
                cv2.imwrite(str(root / thumb_subdir / f"{vid}.jpg"), img)
            rows.append({
                "video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
                "title": title, "channel_name": f"chan{c}", "channel_id": f"UC{c:02d}",
                "duration": f"{int(rng.integers(30, 3000))}s",
                "label_agreement_count": int(rng.choice([2, 3])),
                "average_confidence": 4.8, "final_label": label,
                "local_thumbnail": f"Thumbnail\\{vid}.jpg",  # backslash jak w oryginale
            })
    path = root / "Final_data.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def has_thumb(out: pd.DataFrame) -> pd.Series:
    """True, gdy film ma ścieżkę miniatury (pusty ciąg wczytany z CSV to NaN)."""
    return out["thumb_relpath"].fillna("").ne("")


def run_build(tmp_path, monkeypatch, out_name="subset.csv", **overrides):
    monkeypatch.setattr(bs, "english_prob", fake_english_prob)
    csv = tmp_path / "raw" / "Final_data.csv"
    if not csv.exists():
        make_dataset(tmp_path / "raw")
    args = ["--csv", str(csv), "--out", str(tmp_path / out_name),
            "--n-per-class", "100", "--max-per-channel", "15", "--seed", "1"]
    for k, v in overrides.items():
        flag = f"--{k.replace('_', '-')}"
        args += [flag] if v is True else [flag, str(v)]  # True = flaga bez wartości
    bs.main(args)
    return pd.read_csv(tmp_path / out_name)


def test_subset_is_channel_disjoint_balanced_and_english(tmp_path, monkeypatch):
    out = run_build(tmp_path, monkeypatch)
    train, test = out[out.split == "train"], out[out.split == "test"]
    assert len(train) and len(test)
    # brak przecieku kanałów
    assert not set(train.channel_id) & set(test.channel_id)
    # klasy zrównoważone w każdym zbiorze
    for part in (train, test):
        counts = part.final_label.value_counts()
        assert counts.nunique() == 1 and len(counts) == 2
    # limit na kanał
    assert out.groupby(["split", "channel_id"]).size().max() <= 15
    # tylko 'angielskie' tytuły
    assert all(fake_english_prob(t) == 1.0 for t in out.title)
    # miniatury odnalezione mimo backslashy w CSV
    assert has_thumb(out).mean() > 0.8
    stats = json.loads((tmp_path / "subset_stats.json").read_text(encoding="utf-8"))
    assert stats["n_videos"] == len(out)


def test_thumbs_found_in_nonstandard_nested_folder(tmp_path, monkeypatch):
    make_dataset(tmp_path / "raw", thumb_subdir="obrazy/miniatury")  # CSV nadal wskazuje 'Thumbnail\\<id>.jpg'
    out = run_build(tmp_path, monkeypatch)
    assert has_thumb(out).mean() > 0.8
    assert out.thumb_relpath.dropna().str.startswith("obrazy/miniatury/").all()


def test_subset_is_reproducible(tmp_path, monkeypatch):
    a = run_build(tmp_path, monkeypatch, out_name="a.csv")
    b = run_build(tmp_path, monkeypatch, out_name="b.csv")
    pd.testing.assert_frame_equal(a, b)


def test_require_thumbs_and_unanimous(tmp_path, monkeypatch):
    out = run_build(tmp_path, monkeypatch, require_thumbs=True, unanimous_only=True)
    assert has_thumb(out).all()
    assert (out.label_agreement_count == 3).all()


def test_image_features_separate_colorful_from_gray():
    red = np.zeros((90, 160, 3), np.uint8)
    red[..., 0] = 255
    gray = np.full((90, 160, 3), 128, np.uint8)
    f_red, f_gray = bif.image_features(red), bif.image_features(gray)
    assert f_red["mean_saturation"] > 0.9 and f_gray["mean_saturation"] < 0.05
    assert f_red["colorfulness"] > f_gray["colorfulness"]
    assert f_gray["edge_density"] == 0.0


def test_features_cli_end_to_end(tmp_path, monkeypatch):
    out = run_build(tmp_path, monkeypatch)
    feats_path = tmp_path / "feats.csv"
    bif.main(["--subset", str(tmp_path / "subset.csv"), "--thumb-root", str(tmp_path / "raw"),
              "--out", str(feats_path), "--faces"])
    feats = pd.read_csv(feats_path)
    assert len(feats) == len(out)
    assert feats["mean_saturation"].notna().mean() > 0.8


def test_extract_frames_from_synthetic_video(tmp_path):
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
    if not writer.isOpened():  # test pomijany, gdy OpenCV nie potrafi zapisać pliku mp4
        print("pominięto: VideoWriter niedostępny")
        return
    for i in range(80):
        writer.write(np.full((64, 64, 3), i * 3 % 255, np.uint8))
    writer.release()
    saved = df_mod.extract_frames(video, tmp_path / "frames", n_frames=8)
    assert len(saved) == 8 and all(p.is_file() for p in saved)
