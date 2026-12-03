# Multimodalny detektor clickbaitu (YouTube) - moduł obrazu

Część projektu zespołowego: **miniaturki i klatki filmów**. Pozostałe moduły (dźwięk, tekst) rozwijają pozostałe osoby z zespołu; wspólnym kluczem jest `video_id`.

## Dane

Korzystamy z **YTClickbait21K** (21 238 filmów z 40 kanałów, etykiety ręczne, większość z 3 annotatorów, licencja CC BY 4.0):

- DOI: https://doi.org/10.6084/m9.figshare.31891576
- Autorzy: Md. Minhazul Islam i in., *YTClickbait21K: Human-Annotated Multimodal Dataset for YouTube Clickbait Detection Across Diverse Channels and Content Categories*

Pobierz `Final_data.csv` oraz folder `Thumbnail/` i umieść je tak:

```
data/raw/Final_data.csv
data/raw/Thumbnail/<video_id>.jpg|webp
```

(`data/raw/` jest w `.gitignore` - surowych danych nie wrzucamy do repo.)

## Szybki start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# do pobierania klatek potrzebny jest też ffmpeg w PATH
```

Windows PowerShell bez aktywacji środowiska (gdy polityka wykonywania skryptów blokuje `activate`):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\build_subset.py --n-per-class 500
```

Dalsze polecenia z tej sekcji uruchamiane są tak samo (`python` -> `.\.venv\Scripts\python.exe`).

```bash

# 1) wspólny podzbiór (angielskie tytuły, klasy zrównoważone, podział po kanałach)
python src/build_subset.py --csv data/raw/Final_data.csv --n-per-class 500

# 2) proste cechy miniaturek (kolory, jasność, kontrast, krawędzie, twarze)
python src/basic_image_features.py --subset data/subset.csv --thumb-root data/raw --faces

# 3) klatki z filmów (najpierw na próbce!)
python src/download_frames.py --subset data/subset.csv --limit 20
```

Testy (dane syntetyczne, bez internetu): `pytest -q`

## Co robi `build_subset.py` i dlaczego

| Krok | Powód |
|---|---|
| filtr angielskich tytułów (`langdetect`, próg `--min-lang-prob`) | wybraliśmy filmy anglojęzyczne; CLIP/OCR działają najlepiej po angielsku |
| **podział train/test po `channel_id`** (`StratifiedGroupKFold`) | w zbiorze clickbait mocno zależy od kanału (np. kanały informacyjne vs rozrywkowe) - bez tego model uczy się stylu kanału, a nie clickbaitu |
| limit `--max-per-channel` | żeby kilka dużych kanałów nie zdominowało zbioru |
| zrównoważenie klas osobno w train i test | prosty baseline bez ważenia klas |
| `--seed` | powtarzalność - **`data/subset.csv` jest w repo, żeby cały zespół używał identycznego podziału** |

Skrypt kończy się asercją, że żaden kanał nie występuje jednocześnie w train i test, i zapisuje `data/subset_stats.json`.

### Znane ograniczenia

- `langdetect` na krótkich tytułach bywa zawodny - sprawdź ręcznie próbkę wyniku, w razie potrzeby podnieś `--min-lang-prob`.
- Po filtrze języka może zostać niewiele kanałów (zbiór ma 40 kanałów z 29 krajów), więc test może mieć tylko kilka kanałów. Wyniki będą wtedy mocno zależeć od `--seed`; warto je powtórzyć dla kilku ziaren.
- Annotatorzy widzieli tytuł, miniaturę, opis, kanał i statystyki, a nie samo wideo. Etykieta mówi więc głównie o tytule i miniaturze; nie potwierdza, że treść filmu nie spełnia obietnicy.
- Cechy twarzy z kaskady Haara są bardzo przybliżone; docelowo DeepFace/MediaPipe.
- Część filmów mogła zniknąć z YouTube - `download_frames.py` zapisuje je do `data/frames_failed.csv`.

## Struktura

```
src/build_subset.py          podzbiór + podział po kanałach  -> data/subset.csv
src/basic_image_features.py  cechy miniaturek                -> data/features_basic.csv
src/download_frames.py       klatki z filmów (yt-dlp + OpenCV) -> frames/<video_id>/
tests/test_pipeline.py       testy na danych syntetycznych
```

## Współpraca z resztą zespołu

- Wspólny klucz: `video_id`; wspólny podział: kolumna `split` w `data/subset.csv`.
- Każdy moduł zapisuje własny CSV z kolumną `video_id` (np. `features_image.csv`, `features_audio.csv`, `features_text.csv`), a fuzja odbywa się przez `merge` po `video_id`.
- Wyniki OCR z miniaturek można przekazać osobie od tekstu.

## Plan dalszych prac

- [ ] OCR napisów na miniaturach (EasyOCR, `en`): liczba słów, udział powierzchni, wielkie litery
- [ ] Twarze i emocje (DeepFace), udział powierzchni twarzy
- [ ] Embeddingi CLIP miniaturek i klatek
- [ ] Podobieństwo miniatura-klatki (cosinus: średnia i maksimum) jako miara "obietnica vs treść"
- [ ] Baseline (regresja logistyczna / Random Forest / XGBoost) + ważność cech
- [ ] Model na embeddingach CLIP; ewentualnie fine-tuning małej sieci
- [ ] Metryki: F1, precision/recall, macierz pomyłek, powtórzenia dla kilku ziaren
- [ ] Część etyczna (Pkt 7): ograniczenia detekcji emocji, ryzyko etykietowania twórców

## Licencja danych

Dane YTClickbait21K: CC BY 4.0 - przy publikacji wyników cytuj autorów zbioru.
