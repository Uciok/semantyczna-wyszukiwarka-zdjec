"""Syntetyczne dane do benchmarku (krok 6) — deterministyczne z ziarna, więc nie trzeba ich zapisywać.

Dlaczego nie czysty szum (np.random.randn)? Prawdziwe embeddingi są POSKLEJANE w grupy
(zdjęcia aut leżą blisko siebie, zdjęcia gór gdzie indziej). Losowy szum w 512 wymiarach
jest "równomierny": wszystkie odległości są niemal identyczne, a to nierealistyczny,
najtrudniejszy przypadek dla HNSW. Dlatego: n_clusters środków + szum wokół każdego.

Payload każdego punktu (do testów filtrowania):
  color  — jedna z 10 wartości (każda ~10% punktów)       → filtr "średni"
  rare   — True dla ~0.5% punktów                         → filtr "wąski"
  year   — 2000..2025 równomiernie                         → filtr "szeroki" (year >= 2013 ≈ 50%)
  color_noidx, rare_noidx — KOPIE color/rare, na których celowo NIE zakładamy indeksu,
           żeby porównać ten sam filtr z indeksem i bez, w tej samej kolekcji.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DIM = 512
COLORS = ["red", "blue", "green", "black", "white", "gray", "yellow", "orange", "purple", "brown"]


@dataclass
class Dataset:
    vectors: np.ndarray  # (n, 512) float32, znormalizowane
    color: np.ndarray  # (n,) int — indeks w COLORS
    rare: np.ndarray  # (n,) bool
    year: np.ndarray  # (n,) int
    queries: np.ndarray  # (n_queries, 512) — NOWE punkty, nie ma ich w kolekcji

    def payload(self, i: int) -> dict:
        c, r = COLORS[self.color[i]], bool(self.rare[i])
        return {"color": c, "rare": r, "year": int(self.year[i]), "color_noidx": c, "rare_noidx": r}


def _normalize(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_dataset(n: int, n_clusters: int = 1000, n_queries: int = 200, seed: int = 42,
                 noise: float = 0.045) -> Dataset:
    rng = np.random.default_rng(seed)
    centers = _normalize(rng.standard_normal((n_clusters, DIM)))
    # różne klastry mają różny "rozrzut" — jak w prawdziwych danych
    spread = rng.uniform(0.6, 1.4, n_clusters).astype(np.float32) * noise

    assign = rng.integers(0, n_clusters, n)
    vectors = np.empty((n, DIM), dtype=np.float32)
    for start in range(0, n, 50_000):  # paczkami, żeby nie zjeść RAM
        a = assign[start : start + 50_000]
        x = centers[a] + rng.standard_normal((len(a), DIM)).astype(np.float32) * spread[a, None]
        vectors[start : start + len(a)] = _normalize(x)

    qa = rng.integers(0, n_clusters, n_queries)
    queries = _normalize(centers[qa] + rng.standard_normal((n_queries, DIM)).astype(np.float32) * spread[qa, None])

    return Dataset(
        vectors=vectors,
        color=rng.integers(0, len(COLORS), n),
        rare=rng.random(n) < 0.005,
        year=rng.integers(2000, 2026, n),
        queries=queries,
    )
