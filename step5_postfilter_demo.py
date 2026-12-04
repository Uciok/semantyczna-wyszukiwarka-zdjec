"""KROK 5b — dlaczego filtr musi działać W bazie, a nie PO wyszukiwaniu.

Użycie:
    python step5_postfilter_demo.py
    python step5_postfilter_demo.py --text "czerwony samochód" -k 3 --hour-min 19
    python step5_postfilter_demo.py --text "samochód" -k 5 --date 2026-05-30

Dwa podejścia do "znajdź podobne, ale tylko spełniające warunek":

  A) POST-FILTER (naiwny): weź top-k najbardziej podobnych, potem odrzuć niepasujące.
     Problem: jeśli żaden z top-k nie spełnia warunku → 0 wyników, choć pasujące zdjęcia istnieją.
     "Łatka": pobierz top-(k·10) i dopiero filtruj — ale nie wiesz, ile to ma być, i rośnie koszt.

  B) FILTER W BAZIE (Qdrant): warunek jest sprawdzany podczas przeszukiwania, zawsze dostajesz
     k najlepszych spośród PASUJĄCYCH. Qdrant wybiera strategię na podstawie payload indexu:
     - filtr bardzo wąski (mało pasujących) → pobierz pasujące z indeksu i porównaj je wszystkie,
     - filtr szeroki → przechodź graf HNSW, pomijając niepasujące węzły
       (graf ma dodatkowe krawędzie budowane per wartość pola, żeby nie "rwał się" po filtrze).
     Do oceny, który przypadek zachodzi, potrzebny jest właśnie payload index (szacuje liczność).
"""
import argparse

from common import embed_texts
from qdrant_store import COLLECTION, add_filter_args, describe, filter_from_args, get_client


def matches(payload: dict, args) -> bool:
    """Ten sam warunek co filtr Qdranta, ale sprawdzany ręcznie w Pythonie (do post-filtra)."""
    taken, hour = payload.get("taken_at", ""), payload.get("hour")
    checks = [
        args.date is None or taken.startswith(args.date),
        args.after is None or taken >= args.after,
        args.before is None or taken <= args.before,
        args.hour_min is None or (hour is not None and hour >= args.hour_min),
        args.hour_max is None or (hour is not None and hour <= args.hour_max),
        args.lens is None or payload.get("lens") == args.lens,
        args.not_lens is None or payload.get("lens") != args.not_lens,
        args.orientation is None or payload.get("orientation") == args.orientation,
        args.iso_max is None or payload.get("iso", 10**9) <= args.iso_max,
    ]
    return all(checks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="czerwony samochód")
    ap.add_argument("-k", type=int, default=3)
    add_filter_args(ap)
    args = ap.parse_args()
    if filter_from_args(args) is None:
        args.hour_min = 19  # domyślny przykład: zdjęcia zrobione po 19:00
    query_filter = filter_from_args(args)

    client = get_client()
    vec = embed_texts([args.text])[0].tolist()

    print(f'Zapytanie: "{args.text}", k={args.k}')
    print(f"Filtr: {query_filter.model_dump_json(exclude_none=True)}\n")

    unfiltered = client.query_points(COLLECTION, query=vec, limit=args.k, with_payload=True).points
    print(f"Top-{args.k} BEZ filtra (to widzi post-filter):")
    for pt in unfiltered:
        mark = "✓ pasuje" if matches(pt.payload, args) else "✗ odrzucony"
        print(f"   {pt.score:.3f}  {describe(pt.payload)}   {mark}")

    post = [pt for pt in unfiltered if matches(pt.payload, args)]
    print(f"\nA) POST-FILTER: {len(post)} z {args.k} wyników")
    for pt in post:
        print(f"   {pt.score:.3f}  {describe(pt.payload)}")

    inside = client.query_points(
        COLLECTION, query=vec, limit=args.k, query_filter=query_filter, with_payload=True
    ).points
    print(f"\nB) FILTR W QDRANCIE: {len(inside)} z {args.k} wyników")
    for pt in inside:
        print(f"   {pt.score:.3f}  {describe(pt.payload)}")

    total = client.count(COLLECTION, count_filter=query_filter, exact=True).count
    print(f"\nPunktów spełniających filtr w całej kolekcji: {total}")


if __name__ == "__main__":
    main()
