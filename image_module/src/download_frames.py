#!/usr/bin/env python3
"""Pobiera początek każdego filmu z podzbioru (yt-dlp) i wycina z niego równomierne klatki.

Wymaga: yt-dlp oraz ffmpeg w PATH (--download-sections korzysta z ffmpeg).
Domyślnie pobierane jest tylko pierwsze 180 s w niskiej rozdzielczości, a po wycięciu klatek
wideo jest usuwane (oszczędność miejsca); opcja --keep-video zachowuje pliki wideo.

Klatki trafiają do: frames/<video_id>/frame_00.jpg ... frame_NN.jpg
Niepowodzenia (film usunięty, region, limity YT) zapisywane są w data/frames_failed.csv.

Przykład:
  python src/download_frames.py --subset data/subset.csv --limit 50
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import cv2
import pandas as pd


def extract_frames(video_path: Path, out_dir: Path, n_frames: int = 8, max_side: int = 512) -> list[Path]:
    """Zapisuje n równomiernie rozmieszczonych klatek (środki n równych odcinków filmu)."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    n = min(n_frames, total)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i in range(n):
        idx = int((i + 0.5) * total / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        path = out_dir / f"frame_{i:02d}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        saved.append(path)
    cap.release()
    return saved


def download_clip(url: str, video_id: str, videos_dir: Path, seconds: int,
                  cookies_from_browser: str | None = None) -> Path | None:
    videos_dir.mkdir(parents=True, exist_ok=True)
    existing = [p for p in videos_dir.glob(f"{video_id}.*") if p.suffix != ".part"]
    if existing:
        return existing[0]
    cmd = [
        "yt-dlp", "--no-playlist", "--quiet", "--no-warnings", "--retries", "2",
        "-f", "bv*[height<=480]/b[height<=480]/worst",  # tylko obraz, niska rozdzielczość
        "--download-sections", f"*0-{seconds}",
        "-o", str(videos_dir / f"{video_id}.%(ext)s"),
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd.append(url)
    try:
        subprocess.run(cmd, check=True, timeout=600)
    except FileNotFoundError:
        raise SystemExit("Nie znaleziono yt-dlp w PATH (pip install yt-dlp).")
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    found = [p for p in videos_dir.glob(f"{video_id}.*") if p.suffix != ".part"]
    return found[0] if found else None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", default="data/subset.csv")
    p.add_argument("--split", choices=["train", "test"], default=None, help="tylko jeden zbiór")
    p.add_argument("--limit", type=int, default=None, help="maks. liczba filmów (do testów)")
    p.add_argument("--seconds", type=int, default=180, help="ile sekund od początku pobrać")
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--frames-dir", default="frames")
    p.add_argument("--videos-dir", default="videos")
    p.add_argument("--keep-video", action="store_true")
    p.add_argument("--sleep", type=float, default=1.0, help="przerwa między filmami [s]")
    p.add_argument("--cookies-from-browser", default=None, help="np. chrome, firefox (gdy YT blokuje)")
    p.add_argument("--failed-log", default="data/frames_failed.csv")
    args = p.parse_args(argv)

    df = pd.read_csv(args.subset)
    if args.split:
        df = df[df["split"] == args.split]
    if args.limit:
        df = df.head(args.limit)

    frames_root, videos_dir = Path(args.frames_dir), Path(args.videos_dir)
    failed = []
    for i, row in enumerate(df.itertuples(index=False), 1):
        vid = row.video_id
        out_dir = frames_root / vid
        if out_dir.is_dir() and len(list(out_dir.glob("frame_*.jpg"))) >= args.n_frames:
            continue  # już zrobione
        print(f"[{i}/{len(df)}] {vid}")
        video = download_clip(row.url, vid, videos_dir, args.seconds, args.cookies_from_browser)
        if video is None:
            failed.append({"video_id": vid, "reason": "download_failed"})
            continue
        saved = extract_frames(video, out_dir, args.n_frames)
        if not saved:
            failed.append({"video_id": vid, "reason": "no_frames"})
        if not args.keep_video:
            video.unlink(missing_ok=True)
        time.sleep(args.sleep)

    if failed:
        Path(args.failed_log).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failed).to_csv(args.failed_log, index=False)
    print(f"Gotowe. Niepowodzenia: {len(failed)} (log: {args.failed_log})")


if __name__ == "__main__":
    main()
