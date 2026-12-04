"""KROK 2b — wyszukiwanie brute force (exact kNN) w macierzy numpy.

Użycie:
    python step2_search.py --text "pies biegnący po plaży"
    python step2_search.py --image ~/Downloads/jakies_zdjecie.jpg   # zdjęcie spoza indeksu
    python step2_search.py --like photos/IMG_0042.jpg                # "pokaż podobne kadry"
    python step2_search.py --text "góry" -k 12 --html                # galeria w data/results.html

Cały "silnik" to jedna linijka:  scores = matrix @ query
Dla N wektorów to N iloczynów skalarnych — złożoność O(N·d). Przy 10 tys. zdjęć to
ułamki milisekundy, przy 100 mln już nie — i właśnie dlatego istnieją indeksy ANN (HNSW)
w bazach wektorowych. Wyniki z tego skryptu będą później "prawdą" do liczenia recall.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import EMB_FILE, PATHS_FILE, embed_images, embed_texts, load_image, write_html


def top_k(matrix: np.ndarray, query: np.ndarray, k: int, exclude: int | None = None):
    scores = matrix @ query  # (N,) podobieństwa cosinusowe, bo wszystko znormalizowane
    if exclude is not None:
        scores[exclude] = -np.inf  # nie pokazuj zdjęcia, którym pytamy
    k = min(k, len(scores))
    # argpartition: O(N) zamiast pełnego sortowania O(N log N), potem sortujemy tylko k
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx, scores[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="zapytanie tekstowe (po polsku też działa)")
    g.add_argument("--image", help="ścieżka do dowolnego zdjęcia (liczymy nowy embedding)")
    g.add_argument("--like", help="ścieżka do zdjęcia, które JUŻ jest w indeksie")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--html", action="store_true", help="zapisz galerię wyników do data/results.html")
    args = ap.parse_args()

    if not EMB_FILE.exists():
        raise SystemExit("Brak indeksu — najpierw uruchom: python step2_index.py photos/")
    matrix = np.load(EMB_FILE)
    paths: list[str] = json.loads(PATHS_FILE.read_text())

    exclude = None
    t0 = time.perf_counter()
    if args.text:
        query, title = embed_texts([args.text])[0], f"tekst: {args.text}"
    elif args.image:
        query, title = embed_images([load_image(args.image)])[0], f"obraz: {args.image}"
    else:
        # Odpowiednik "query by point ID" w Qdrancie: wektor już mamy, nic nie liczymy
        target = str(Path(args.like).expanduser().resolve())
        if target not in paths:
            raise SystemExit(f"{args.like} nie ma w indeksie (użyj --image)")
        exclude = paths.index(target)
        query, title = matrix[exclude], f"podobne do: {Path(target).name}"
    t_embed = time.perf_counter() - t0

    t1 = time.perf_counter()
    idx, scores = top_k(matrix, query, args.k, exclude)
    t_search = time.perf_counter() - t1

    print(f"{title}\n")
    for rank, (i, s) in enumerate(zip(idx, scores), 1):
        print(f"{rank:>2}. {s:.3f}  {paths[i]}")
    print(f"\nembedding zapytania: {t_embed * 1000:.1f} ms | "
          f"wyszukiwanie w {len(paths)} wektorach: {t_search * 1000:.3f} ms")

    if args.html:
        results = [(paths[i], float(sc), Path(paths[i]).name) for i, sc in zip(idx, scores)]
        print(f"Galeria: {write_html(title, results)}")


if __name__ == "__main__":
    main()
