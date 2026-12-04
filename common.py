"""Wspólne narzędzia: wybór urządzenia, ładowanie modeli CLIP, wczytywanie zdjęć, embeddingi.

Kluczowa idea: dwa modele dzielą JEDNĄ przestrzeń wektorową (512 wymiarów).
- IMAGE_MODEL  koduje obrazy (oryginalny CLIP ViT-B/32),
- TEXT_MODEL   koduje tekst w ~50 językach (w tym polskim) i jest wytrenowany tak,
               żeby jego wektory lądowały tam, gdzie wektory tekstu oryginalnego CLIP-a.
Dzięki temu "pies na plaży" i zdjęcie psa na plaży mają podobne wektory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

try:  # zdjęcia z iPhone'a (.heic)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

IMAGE_MODEL = "clip-ViT-B-32"
TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif"}

DATA_DIR = Path(__file__).parent / "data"
EMB_FILE = DATA_DIR / "embeddings.npy"
PATHS_FILE = DATA_DIR / "paths.json"


def get_device() -> str:
    if torch.backends.mps.is_available():  # GPU w Macach z Apple Silicon
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


_models: dict[str, object] = {}


def _load(name: str):
    if name not in _models:
        from sentence_transformers import SentenceTransformer

        _models[name] = SentenceTransformer(name, device=get_device())
    return _models[name]


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder).expanduser()
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file())


MIN_SIDE = 336  # CLIP i tak skaluje krótszy bok do 224 px; trzymamy mały zapas


def load_image(path: str | Path, min_side: int = MIN_SIDE) -> Image.Image:
    """Wczytuje zdjęcie od razu zmniejszone tak, by krótszy bok miał ~min_side px.

    Zdjęcie 24 Mpx (4000×6000) zajmuje w RAM ~72 MB, a CLIP i tak widzi tylko 224×224.
    - draft(): dekoder JPEG skaluje już przy dekodowaniu (1/2, 1/4, 1/8) — prawie za darmo,
    - thumbnail(): dokładne zmniejszenie do docelowego rozmiaru.
    """
    img = Image.open(path)
    w, h = img.size
    scale = min_side / min(w, h)
    if scale < 1:
        target = (round(w * scale), round(h * scale))
        img.draft("RGB", target)  # działa tylko dla JPEG, dla innych formatów nic nie robi
    img = ImageOps.exif_transpose(img)  # obróć zgodnie z EXIF, jak robi galeria
    img = img.convert("RGB")
    if min(img.size) > min_side:
        s = min_side / min(img.size)
        img.thumbnail((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
    return img


def embed_images(images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
    """Zwraca macierz (N, 512) float32, każdy wiersz znormalizowany do długości 1."""
    model = _load(IMAGE_MODEL)
    return model.encode(
        images,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def write_html(title: str, results: list[tuple[str, float, str]]) -> Path:
    """Galeria wyników: results = [(ścieżka, score, podpis), ...] → data/results.html"""
    import html

    out = DATA_DIR / "results.html"
    DATA_DIR.mkdir(exist_ok=True)
    cards = "".join(
        f'<figure><img src="{Path(p).as_uri()}"><figcaption><b>{s:.3f}</b> · '
        f"{html.escape(caption)}</figcaption></figure>"
        for p, s, caption in results
    )
    out.write_text(
        f"""<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui;margin:24px}}main{{display:grid;
grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}
img{{width:100%;aspect-ratio:2/3;object-fit:cover;border-radius:6px}}
figure{{margin:0}}figcaption{{font-size:12px;color:#555}}</style>
<h2>{html.escape(title)}</h2><main>{cards}</main>""",
        encoding="utf-8",
    )
    return out


def embed_texts(texts: list[str]) -> np.ndarray:
    model = _load(TEXT_MODEL)
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
