"""Benchmark, część 1: zbuduj dużą syntetyczną kolekcję i zmierz budowę indeksu HNSW.

Użycie:
    python bench_build.py                                   # 100k wektorów, m=16, ef_construct=100
    python bench_build.py --collection bench_m4 --m 4       # rzadszy graf — porównaj recall
    python bench_build.py --collection bench_m32 --m 32 --ef-construct 200
    python bench_build.py --delete bench_m4                 # usuń kolekcję (zwolnij dysk/RAM)

Parametry HNSW (graf "małych światów" w kilku warstwach):
    m             — ile krawędzi ma każdy węzeł. Więcej = lepszy recall, więcej RAM, wolniejsza budowa.
    ef_construct  — jak szeroko szukamy sąsiadów PODCZAS BUDOWY. Więcej = lepszy graf, wolniejsza budowa.
    (ef przy WYSZUKIWANIU ustawia się per zapytanie — to testuje bench_run.py)
"""
import argparse
import json
import os
import time

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # ucisz komunikaty gRPC przy parallel upload

from qdrant_client import QdrantClient, models

from bench_data import DIM, make_dataset
from common import DATA_DIR

GRPC_CLIENT = dict(host="localhost", grpc_port=6334, prefer_grpc=True)  # gRPC: szybszy upload niż REST


def wait_until_indexed(client: QdrantClient, name: str, n: int) -> float:
    """Qdrant buduje HNSW w tle (optimizer). Czekamy, aż wszystkie wektory będą w grafie."""
    t0, last = time.perf_counter(), -1
    while True:
        info = client.get_collection(name)
        done = info.indexed_vectors_count or 0
        if done != last:
            print(f"  zaindeksowane w HNSW: {done:>7}/{n}  status={info.status.value}", flush=True)
            last = done
        if info.status == models.CollectionStatus.GREEN and done >= n:
            return time.perf_counter() - t0
        time.sleep(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", default="bench")
    ap.add_argument("-n", type=int, default=100_000)
    ap.add_argument("--clusters", type=int, default=1000)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--ef-construct", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delete", metavar="KOLEKCJA", help="tylko usuń wskazaną kolekcję")
    args = ap.parse_args()

    client = QdrantClient(**GRPC_CLIENT)
    if args.delete:
        client.delete_collection(args.delete)
        (DATA_DIR / f"bench_{args.delete}.json").unlink(missing_ok=True)
        print(f"Usunięto {args.delete}")
        return

    t = time.perf_counter()
    ds = make_dataset(args.n, args.clusters, seed=args.seed)
    print(f"Wygenerowano {args.n} wektorów w {time.perf_counter() - t:.1f}s "
          f"({ds.vectors.nbytes / 2**20:.0f} MB float32)")

    if client.collection_exists(args.collection):
        client.delete_collection(args.collection)
    client.create_collection(
        args.collection,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=args.m, ef_construct=args.ef_construct),
    )
    # Indeksy na payloadzie zakładamy PRZED wgraniem danych: wtedy Qdrant od razu dobuduje
    # w grafie HNSW dodatkowe krawędzie dla tych pól (filtrowanie nie "rwie" grafu).
    # color_noidx / rare_noidx celowo bez indeksu.
    client.create_payload_index(args.collection, "color", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(args.collection, "rare", models.PayloadSchemaType.BOOL)
    client.create_payload_index(args.collection, "year", models.PayloadSchemaType.INTEGER)

    t = time.perf_counter()
    client.upload_collection(
        args.collection,
        vectors=ds.vectors,
        payload=(ds.payload(i) for i in range(args.n)),
        ids=range(args.n),
        batch_size=512,
        parallel=2,
        wait=True,
    )
    t_upload = time.perf_counter() - t
    print(f"Wgrano w {t_upload:.1f}s, czekam na zbudowanie HNSW...")

    t_index = wait_until_indexed(client, args.collection, args.n)
    info = client.get_collection(args.collection)
    print(f"\nHNSW gotowy po {t_index:.1f}s od końca uploadu "
          f"(m={args.m}, ef_construct={args.ef_construct}, segmentów: {info.segments_count})")

    DATA_DIR.mkdir(exist_ok=True)
    meta = dict(n=args.n, clusters=args.clusters, seed=args.seed, m=args.m,
                ef_construct=args.ef_construct, upload_s=round(t_upload, 1), index_s=round(t_index, 1))
    (DATA_DIR / f"bench_{args.collection}.json").write_text(json.dumps(meta, indent=1))
    print(f"Parametry zapisane w data/bench_{args.collection}.json — teraz: "
          f"python bench_run.py --collection {args.collection}")


if __name__ == "__main__":
    main()
