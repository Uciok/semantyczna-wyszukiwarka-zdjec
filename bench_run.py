"""Benchmark, część 2: HNSW vs brute force: recall@k i czas. Filtry z indeksem i bez. Kwantyzacja.

Użycie:
    python bench_run.py                                  # fazy: exact, ef, filter
    python bench_run.py --phases ef --ef 8 16 32 64 128 256
    python bench_run.py --phases quant                   # włącza int8, mierzy, potem wyłącza
    python bench_run.py --collection bench_m4            # inna kolekcja z bench_build.py

Pojęcia:
    recall@k — jaka część PRAWDZIWYCH k najbliższych sąsiadów (z brute force w numpy)
               znalazła się w wynikach Qdranta. 1.0 = idealnie, 0.9 = średnio 1 z 10 zgubiony.
    hnsw_ef  — szerokość przeszukiwania grafu przy ZAPYTANIU (lista kandydatów). Więcej =
               lepszy recall, wolniej. Ustawiane per zapytanie, bez przebudowy indeksu.
    czas serwera — pole "time" z odpowiedzi REST: sam czas pracy Qdranta, bez sieci i JSON-a.
"""
import argparse
import json
import time

import httpx
import numpy as np
from qdrant_client import QdrantClient, models

from bench_data import COLORS, make_dataset
from common import DATA_DIR

REST = "http://localhost:6333"


def ground_truth(vectors: np.ndarray, queries: np.ndarray, k: int, mask: np.ndarray | None = None):
    """Exact kNN w numpy — to samo co numpy_search.py, ale dla wielu zapytań naraz."""
    if mask is not None:
        idx_map = np.flatnonzero(mask)
        vectors = vectors[idx_map]
    scores = queries @ vectors.T  # (n_queries, n)
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    return [set((idx_map[t] if mask is not None else t).tolist()) for t in top]


def run(http: httpx.Client, coll: str, queries: np.ndarray, truth: list[set], k: int,
        params: dict, flt: dict | None = None) -> dict:
    recalls, server_ms, wall_ms = [], [], []
    for q, gt in zip(queries, truth):
        body = {"query": q.tolist(), "limit": k, "params": params, "with_payload": False}
        if flt:
            body["filter"] = flt
        t = time.perf_counter()
        r = http.post(f"{REST}/collections/{coll}/points/query", json=body)
        wall_ms.append((time.perf_counter() - t) * 1000)
        r.raise_for_status()
        data = r.json()
        server_ms.append(data["time"] * 1000)
        ids = {p["id"] for p in data["result"]["points"]}
        recalls.append(len(ids & gt) / k)
    s = np.array(server_ms)
    return dict(recall=np.mean(recalls), min_recall=np.min(recalls),
                ms=s.mean(), p95=np.percentile(s, 95), wall=np.mean(wall_ms))


def row(label: str, r: dict) -> str:
    return (f"  {label:<34} recall={r['recall']:.3f} (min {r['min_recall']:.1f})  "
            f"serwer: {r['ms']:6.2f} ms (p95 {r['p95']:6.2f})  | z siecią: {r['wall']:6.2f} ms")


def wait_green(client: QdrantClient, coll: str) -> None:
    time.sleep(1)
    while client.get_collection(coll).status != models.CollectionStatus.GREEN:
        time.sleep(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="bench")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--phases", nargs="+", default=["exact", "ef", "filter"],
                    choices=["exact", "ef", "filter", "quant"])
    ap.add_argument("--ef", type=int, nargs="+", default=[10, 16, 32, 64, 128, 256])
    args = ap.parse_args()

    meta = json.loads((DATA_DIR / f"bench_{args.collection}.json").read_text())
    print(f"Kolekcja '{args.collection}': {meta}\n")
    ds = make_dataset(meta["n"], meta["clusters"], seed=meta["seed"])
    Q = ds.queries[: args.queries]
    k = args.k

    t = time.perf_counter()
    truth = ground_truth(ds.vectors, Q, k)
    np_ms = (time.perf_counter() - t) * 1000 / len(Q)
    t = time.perf_counter()
    for q in Q[:20]:  # pojedynczo, jak w numpy_search.py — uczciwe porównanie z Qdrantem
        s = ds.vectors @ q
        np.argpartition(-s, k - 1)[:k]
    np_single_ms = (time.perf_counter() - t) * 1000 / 20
    print(f"Brute force w numpy ({meta['n']} wektorów) — to jest 'prawda' do liczenia recall:")
    print(f"  pojedyncze zapytanie: {np_single_ms:.2f} ms | paczka {len(Q)} zapytań naraz: "
          f"{np_ms:.2f} ms/zapytanie (BLAS mnoży całą macierz zapytań jednym ruchem)\n")

    http = httpx.Client(timeout=60)
    client = QdrantClient(url=REST)
    coll = args.collection

    if "exact" in args.phases:
        print("EXACT — Qdrant bez HNSW (exact=true), czyli też brute force:")
        print(row("exact=true", run(http, coll, Q, truth, k, {"exact": True})))
        print()

    if "ef" in args.phases:
        print(f"HNSW — wpływ hnsw_ef (m={meta['m']}, ef_construct={meta['ef_construct']}):")
        for ef in args.ef:
            print(row(f"hnsw_ef={ef}", run(http, coll, Q, truth, k, {"hnsw_ef": ef})))
        print()

    if "filter" in args.phases:
        print("FILTRY — ten sam warunek na polu z indeksem i bez (hnsw_ef=64):")
        cases = [
            ("rare=true  (~0.5%)", "rare", True, ds.rare),
            ("color=red  (~10%)", "color", "red", ds.color == COLORS.index("red")),
        ]
        for label, field, value, mask in cases:
            gt = ground_truth(ds.vectors, Q, k, mask)
            for f in (field, f"{field}_noidx"):
                flt = {"must": [{"key": f, "match": {"value": value}}]}
                tag = "z indeksem" if f == field else "BEZ indeksu"
                print(row(f"{label} {tag}", run(http, coll, Q, gt, k, {"hnsw_ef": 64}, flt)))
        mask = ds.year >= 2013
        gt = ground_truth(ds.vectors, Q, k, mask)
        flt = {"must": [{"key": "year", "range": {"gte": 2013}}]}
        print(row("year>=2013 (~50%) z indeksem", run(http, coll, Q, gt, k, {"hnsw_ef": 64}, flt)))
        print()

    if "quant" in args.phases:
        mb = meta["n"] * 512 * 4 / 2**20
        print(f"KWANTYZACJA int8 — wektory w RAM: {mb:.0f} MB float32 → {mb / 4:.0f} MB int8")
        print("  włączam (Qdrant przelicza segmenty w tle)...", flush=True)
        client.update_collection(coll, quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)))
        wait_green(client, coll)
        for label, qp in [
            ("float32 (ignore=true)", {"ignore": True}),
            ("int8 bez rescore", {"rescore": False}),
            ("int8 + rescore", {"rescore": True}),
            ("int8 + rescore + oversampling 2x", {"rescore": True, "oversampling": 2.0}),
        ]:
            print(row(label, run(http, coll, Q, truth, k, {"hnsw_ef": 64, "quantization": qp})))
        print("  wyłączam kwantyzację, żeby kolejne pomiary były porównywalne...", flush=True)
        client.update_collection(coll, quantization_config=models.Disabled.DISABLED)
        wait_green(client, coll)


if __name__ == "__main__":
    main()
