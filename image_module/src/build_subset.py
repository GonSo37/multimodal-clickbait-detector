#!/usr/bin/env python3
"""Buduje zrównoważony podzbiór YTClickbait21K z podziałem train/test PO KANAŁACH.

Kroki:
  1. wczytanie Final_data.csv i podstawowe czyszczenie,
  2. (opcjonalnie) filtry: jednomyślne etykiety, czas trwania,
  3. filtr angielskich tytułów (langdetect),
  4. odnalezienie plików miniatur na dysku,
  5. podział kanałów na train/test (żaden kanał nie trafia do obu zbiorów),
  6. limit filmów na kanał + zrównoważenie klas w każdym zbiorze,
  7. zapis data/subset.csv (+ subset_stats.json); kolumna 'split' to podział
     wspólny dla wszystkich modułów projektu.

Przykład:
  python src/build_subset.py --csv data/raw/Final_data.csv --n-per-class 500
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REQUIRED_COLUMNS = ["video_id", "title", "channel_id", "final_label"]
KEEP_COLUMNS = [
    "video_id", "url", "title", "channel_id", "channel_name", "final_label",
    "label_agreement_count", "average_confidence", "duration_sec", "upload_date",
]
THUMB_EXTS = (".jpg", ".jpeg", ".webp", ".png")
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--csv", default="data/raw/Final_data.csv", help="ścieżka do Final_data.csv")
    p.add_argument("--thumb-root", default=None,
                   help="folder, w którym leży 'Thumbnail/' (domyślnie: folder z CSV)")
    p.add_argument("--out", default="data/subset.csv", help="plik wyjściowy")
    p.add_argument("--n-per-class", type=int, default=500,
                   help="docelowa liczba filmów na klasę (train + test razem)")
    p.add_argument("--test-size", type=float, default=0.2, help="udział zbioru testowego")
    p.add_argument("--max-per-channel", type=int, default=40,
                   help="maks. liczba filmów z jednego kanału w danym zbiorze (0 = bez limitu)")
    p.add_argument("--min-lang-prob", type=float, default=0.9,
                   help="minimalne prawdopodobieństwo 'angielski' wg langdetect")
    p.add_argument("--no-lang-filter", action="store_true", help="pomiń filtr języka")
    p.add_argument("--unanimous-only", action="store_true",
                   help="tylko filmy, gdzie wszyscy 3 annotatorzy się zgadzają")
    p.add_argument("--min-duration", type=float, default=None, help="min. długość filmu [s]")
    p.add_argument("--max-duration", type=float, default=None, help="maks. długość filmu [s]")
    p.add_argument("--require-thumbs", action="store_true",
                   help="odrzuć filmy bez pliku miniatury na dysku")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"Brak kolumn w CSV: {missing}. Kolumny w pliku: {list(df.columns)}")
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df["final_label"] = df["final_label"].astype(int)
    df = df.drop_duplicates("video_id")
    if "duration" in df.columns:  # w zbiorze: '420s'
        df["duration_sec"] = pd.to_numeric(
            df["duration"].astype(str).str.rstrip("s"), errors="coerce"
        )
    if "url" not in df.columns:
        df["url"] = "https://www.youtube.com/watch?v=" + df["video_id"].astype(str)
    return df.reset_index(drop=True)


def english_prob(title: str) -> float:
    """Prawdopodobieństwo, że tytuł jest po angielsku (0.0, gdy nie da się ocenić)."""
    from langdetect import DetectorFactory, detect_langs
    from langdetect.lang_detect_exception import LangDetectException

    DetectorFactory.seed = 0  # powtarzalne wyniki
    text = " ".join(_WORDS.findall(str(title)))  # same słowa: bez emoji, cyfr i interpunkcji
    if len(text) < 3:
        return 0.0
    try:
        langs = detect_langs(text)
    except LangDetectException:
        return 0.0
    for lang in langs:
        if lang.lang == "en":
            return float(lang.prob)
    return 0.0


def index_thumbs(root: Path) -> dict:
    """Indeks plików graficznych pod `root` (rekurencyjnie): nazwa bez rozszerzenia -> ścieżka względna."""
    index, rank = {}, {}
    for dirpath, _, files in os.walk(root):
        for name in files:
            stem, ext = os.path.splitext(name)
            ext = ext.lower()
            if ext not in THUMB_EXTS:
                continue
            r = THUMB_EXTS.index(ext)  # przy dwóch plikach o tej samej nazwie wygrywa wcześniejsze rozszerzenie
            if stem not in index or r < rank[stem]:
                index[stem] = (Path(dirpath) / name).relative_to(root).as_posix()
                rank[stem] = r
    return index


def find_thumb(index: dict, video_id: object, local: object) -> str:
    """Zwraca ścieżkę miniatury względem folderu głównego (posix) albo '' gdy nie znaleziono."""
    if str(video_id) in index:
        return index[str(video_id)]
    if isinstance(local, str) and local.strip():
        # w CSV ścieżki mają backslashe: 'Thumbnail\\<id>.jpg'
        stem = os.path.splitext(local.replace("\\", "/").rsplit("/", 1)[-1])[0]
        return index.get(stem, "")
    return ""


def split_by_channel(df: pd.DataFrame, test_size: float, seed: int) -> pd.Series:
    """Przypisuje każdy KANAŁ w całości do 'train' albo 'test' (z zachowaniem proporcji klas)."""
    n_splits = max(2, round(1 / test_size))
    if df["channel_id"].nunique() < n_splits:
        sys.exit(f"Za mało kanałów ({df['channel_id'].nunique()}) na podział {n_splits}-krotny. "
                 "Poluzuj filtry (np. --min-lang-prob).")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best_idx, best_gap = None, None
    for _, test_idx in sgkf.split(df, df["final_label"], groups=df["channel_id"]):
        gap = abs(len(test_idx) / len(df) - test_size)  # wybierz fold najbliższy żądanemu rozmiarowi
        if best_idx is None or gap < best_gap:
            best_idx, best_gap = test_idx, gap
    split = np.full(len(df), "train", dtype=object)
    split[best_idx] = "test"
    return pd.Series(split, index=df.index, name="split")


def cap_per_channel(df: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    if not k or k <= 0:
        return df
    return df.sample(frac=1, random_state=seed).groupby("channel_id").head(k)


def balance(df: pd.DataFrame, target_per_class: int, seed: int, name: str) -> pd.DataFrame:
    counts = df["final_label"].value_counts()
    if len(counts) < 2:
        print(f"UWAGA: w zbiorze '{name}' jest tylko jedna klasa - zbiór pominięty.")
        return df.iloc[0:0]
    n = int(min(counts.min(), target_per_class))
    if n < target_per_class:
        print(f"UWAGA: '{name}': dostępne {counts.to_dict()}, bierzemy po {n} na klasę "
              f"(cel: {target_per_class}).")
    return pd.concat([g.sample(n, random_state=seed) for _, g in df.groupby("final_label")])


def main(argv=None) -> None:
    args = parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.is_file():
        sys.exit(f"Nie znaleziono {csv_path}. Pobierz zbiór (patrz README) i podaj --csv.")
    thumb_root = Path(args.thumb_root) if args.thumb_root else csv_path.parent

    df = load_data(csv_path)
    print(f"Wczytano {len(df)} filmów z {df['channel_id'].nunique()} kanałów.")

    if args.unanimous_only and "label_agreement_count" in df.columns:
        df = df[df["label_agreement_count"] == 3]
        print(f"Po filtrze jednomyślności: {len(df)}")
    if "duration_sec" in df.columns:
        if args.min_duration is not None:
            df = df[df["duration_sec"] >= args.min_duration]
        if args.max_duration is not None:
            df = df[df["duration_sec"] <= args.max_duration]
        print(f"Po filtrze długości: {len(df)}")

    if not args.no_lang_filter:
        print("Wykrywanie języka tytułów (może potrwać 1-2 min)...")
        df = df.copy()
        try:
            df["lang_en_prob"] = df["title"].map(english_prob)
        except ImportError:
            sys.exit("Brak pakietu langdetect: pip install langdetect "
                     "(albo użyj --no-lang-filter).")
        df = df[df["lang_en_prob"] >= args.min_lang_prob]
        print(f"Po filtrze angielskich tytułów: {len(df)} filmów, "
              f"{df['channel_id'].nunique()} kanałów")

    if thumb_root.is_dir():
        df = df.copy()
        index = index_thumbs(thumb_root)
        example = f" (np. {next(iter(index.values()))})" if index else ""
        print(f"Pliki graficzne pod {thumb_root}: {len(index)}{example}")
        local = df["local_thumbnail"] if "local_thumbnail" in df.columns else [None] * len(df)
        df["thumb_relpath"] = [find_thumb(index, v, l) for v, l in zip(df["video_id"], local)]
        found = int((df["thumb_relpath"] != "").sum())
        print(f"Miniatury dopasowane do filmów: {found}/{len(df)}")
        if found == 0:
            if not index:
                print("UWAGA: nie znaleziono żadnych plików graficznych - sprawdź --thumb-root.")
            else:
                print(f"UWAGA: pliki są, ale nazwy nie pasują do video_id (np. {df['video_id'].iloc[0]}).")
        if args.require_thumbs:
            df = df[df["thumb_relpath"] != ""]
    else:
        print(f"UWAGA: folder {thumb_root} nie istnieje - pomijam wyszukiwanie miniatur.")
        df = df.copy()
        df["thumb_relpath"] = ""

    df = df.reset_index(drop=True)
    if df.empty:
        sys.exit("Po filtrach nie zostały żadne filmy.")
    df["split"] = split_by_channel(df, args.test_size, args.seed)

    n_test = round(args.n_per_class * args.test_size)
    targets = {"train": args.n_per_class - n_test, "test": n_test}
    parts = []
    for name, target in targets.items():
        part = df[df["split"] == name]
        part = cap_per_channel(part, args.max_per_channel, args.seed)
        parts.append(balance(part, target, args.seed, name))
    out = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    # kontrola braku przecieku: żaden kanał nie może być jednocześnie w train i test
    overlap = set(out.loc[out["split"] == "train", "channel_id"]) & \
        set(out.loc[out["split"] == "test", "channel_id"])
    assert not overlap, f"Przeciek kanałów między train/test: {overlap}"

    cols = [c for c in KEEP_COLUMNS if c in out.columns] + ["split", "thumb_relpath", "lang_en_prob"]
    out = out[[c for c in cols if c in out.columns]]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    stats = {
        "params": {k: v for k, v in vars(args).items()},
        "n_videos": int(len(out)),
        "per_split_label": {
            s: {str(k): int(v) for k, v in g["final_label"].value_counts().items()}
            for s, g in out.groupby("split")
        },
        "n_channels": {s: int(g["channel_id"].nunique()) for s, g in out.groupby("split")},
    }
    (out_path.parent / "subset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nZapisano {len(out)} filmów -> {out_path}")
    print(json.dumps(stats["per_split_label"], indent=2))
    print("Kanały:", stats["n_channels"])


if __name__ == "__main__":
    main()
