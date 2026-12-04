"""KROK 2a — zbuduj "bazę wektorową" ręcznie: macierz numpy na dysku.

Użycie:
    python step2_index.py photos/

Wynik:
    data/embeddings.npy  — macierz (N, 512) float32, wiersz i = wektor zdjęcia i
    data/paths.json      — lista ścieżek; indeks na liście == numer wiersza w macierzy

To jest dokładnie to, co później przejmie Qdrant: wektory + "payload" (tu tylko ścieżka)
+ identyfikator (tu po prostu numer wiersza).
"""
import argparse
import json
import time

import numpy as np
from tqdm import tqdm

from common import DATA_DIR, EMB_FILE, PATHS_FILE, embed_images, list_images, load_image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-b", "--batch-size", type=int, default=32)
    args = ap.parse_args()

    paths = list_images(args.folder)
    if not paths:
        raise SystemExit(f"Brak zdjęć w {args.folder}")
    print(f"Znaleziono {len(paths)} zdjęć")

    print("Ładuję model obrazów...", flush=True)
    t_model = time.perf_counter()
    embed_images([load_image(paths[0])])  # rozgrzewka: ładowanie modelu nie wlicza się do pomiaru
    print(f"Model gotowy w {time.perf_counter() - t_model:.1f}s")

    vectors, kept, skipped = [], [], []
    t0 = time.perf_counter()
    # Wczytujemy i kodujemy w paczkach, żeby nie trzymać wszystkich zdjęć w RAM naraz
    for start in tqdm(range(0, len(paths), args.batch_size), unit="batch"):
        batch_paths, batch_imgs = [], []
        for p in paths[start : start + args.batch_size]:
            try:
                batch_imgs.append(load_image(p))
                batch_paths.append(p)
            except Exception as e:  # uszkodzony plik itp.
                skipped.append((p, e))
        if batch_imgs:
            vectors.append(embed_images(batch_imgs, batch_size=args.batch_size))
            kept.extend(batch_paths)
    elapsed = time.perf_counter() - t0

    matrix = np.vstack(vectors)
    DATA_DIR.mkdir(exist_ok=True)
    np.save(EMB_FILE, matrix)
    PATHS_FILE.write_text(json.dumps([str(p.resolve()) for p in kept], ensure_ascii=False, indent=1))

    print(f"\nZaindeksowano {len(kept)} zdjęć w {elapsed:.1f}s ({len(kept) / elapsed:.1f} zdj/s)")
    print(f"Macierz: {matrix.shape}, {matrix.nbytes / 1024:.1f} KB  →  {EMB_FILE}")
    for p, e in skipped:
        print(f"  pominięto {p}: {e}")


if __name__ == "__main__":
    main()
