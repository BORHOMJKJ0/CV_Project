# Real-Time AR Word Search Solver

Classical computer-vision project for the Computer Vision course at Damascus
University. A camera sees a printed word-search grid; the application detects
the grid, reads its letters with template matching, finds the requested words
and draws them back onto the moving paper in a live window.

This repository contains the core pipeline only.

## Team

- عمر حسن برهم
- يمان غسان بسطاطي
- محمد منير محمد الكنفاني
- معاذ بشار زكريا
- محمد أحمد عاشور

## Install

Requires Python 3.11 or newer.

```shell
git clone https://github.com/BORHOMJKJ0/CV_Project.git
cd CV_Project
python -m pip install -r requirements.txt
```

## Run

Run from the repository root:

```shell
# Webcam
python -m ar_wordsearch --source 0 --words words.txt

# Android phone running IP Webcam or DroidCam on the same Wi-Fi
python -m ar_wordsearch --phone 192.168.1.42:8080 --words words.txt

# Image, image folder or video file
python -m ar_wordsearch --source path/to/sheet.png --words words.txt
```

`words.txt` is a UTF-8 file with one word per line (5-10 words). Use
`--language ar` for Arabic sheets and `--mode free` for words that turn. Run
`python -m ar_wordsearch --help` for all options.

Keys: `Esc`/`q` quit, `Space` pause, `s` snapshot, `r` reset, `d` debug,
`n` next free-path alternative.

## Structure

| Path | Role |
|---|---|
| `ar_wordsearch/__main__.py`, `app.py`, `config.py` | Entry point, main loop and settings |
| `ar_wordsearch/source.py`, `phone_setup.py`, `preprocess.py` | Capture and preprocessing |
| `ar_wordsearch/grid/` | Grid detection and perspective correction |
| `ar_wordsearch/reader/` | English and Arabic letter recognition |
| `ar_wordsearch/search/` | Straight, tolerant and free-path word search |
| `ar_wordsearch/tracking/` | Live tracking and temporal voting |
| `ar_wordsearch/render/` | AR overlay and status display |
| `ar_wordsearch/extras/` | Optional features enabled with `--extras` |
| `assets/` | Letter templates loaded at runtime |
| `AI_LOG.md` | Log of AI assistance for the full project, including parts not published here |
