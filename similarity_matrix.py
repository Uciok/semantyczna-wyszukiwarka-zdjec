"""Macierz podobieństw tekst × obraz dla kilku zdjęć.

Liczy wektory dla kilku zdjęć i kilku opisów, a potem drukuje macierz podobieństw tekst × obraz.

Użycie:
    python similarity_matrix.py photos/
    python similarity_matrix.py photos/ -t "pies" "zachód słońca" "jedzenie na talerzu" -n 8

Na co patrzeć:
- kształt wektora (512) i jego długość po normalizacji (1.0),
- że iloczyn skalarny znormalizowanych wektorów == podobieństwo cosinusowe,
- że wartości są niskie w liczbach bezwzględnych (CLIP tekst↔obraz to zwykle 0.15–0.35);
  liczy się RANKING w kolumnie/wierszu, nie sama liczba.
"""
import argparse

import numpy as np

from common import embed_images, embed_texts, list_images, load_image

DEFAULT_TEXTS = ["pies", "kot", "zachód słońca", "góry", "jedzenie", "ludzie", "miasto nocą"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-t", "--texts", nargs="+", default=DEFAULT_TEXTS)
    ap.add_argument("-n", "--max-images", type=int, default=None, help="domyślnie wszystkie")
    args = ap.parse_args()

    paths = list_images(args.folder)[: args.max_images]
    if not paths:
        raise SystemExit(f"Brak zdjęć w {args.folder}")

    print(f"Wczytuję {len(paths)} zdjęć...", flush=True)
    images = [load_image(p) for p in paths]
    print("Ładuję model obrazów i liczę embeddingi (pierwszy raz ~5 s)...", flush=True)
    img_vecs = embed_images(images)
    print("Ładuję model tekstu...\n", flush=True)
    txt_vecs = embed_texts(args.texts)

    print(f"Wektor obrazu: shape={img_vecs[0].shape}, długość={np.linalg.norm(img_vecs[0]):.4f}")
    print(f"Pierwsze 5 liczb: {np.round(img_vecs[0][:5], 4)}\n")

    # Dowód, że dot product == cosinus, gdy wektory mają długość 1
    a, b = txt_vecs[0], img_vecs[0]
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    print(f"dot={a @ b:.6f}  cos={cos:.6f}  (powinny być równe)\n")

    sims = txt_vecs @ img_vecs.T  # (liczba_tekstów, liczba_zdjęć)

    names = [p.name[:14] for p in paths]
    col_w = max(16, max(len(t) for t in args.texts) + 2)
    print(" " * col_w + "".join(f"{n:>16}" for n in names))
    for text, row in zip(args.texts, sims):
        best = row.argmax()
        cells = "".join(
            f"{('*' if i == best else ' ') + f'{v:.3f}':>16}" for i, v in enumerate(row)
        )
        print(f"{text:<{col_w}}{cells}")
    print("\n* = najlepiej pasujące zdjęcie dla danego tekstu")

    # Obraz ↔ obraz: podobieństwo między zdjęciami (podstawa „pokaż podobne kadry”)
    img_sims = img_vecs @ img_vecs.T
    np.fill_diagonal(img_sims, -1)
    i, j = np.unravel_index(img_sims.argmax(), img_sims.shape)
    print(f"\nNajbardziej podobna para zdjęć: {paths[i].name} ↔ {paths[j].name} ({img_sims[i, j]:.3f})")


if __name__ == "__main__":
    main()
