"""KROK 5a — indeksy na metadanych (payload index) i podgląd danych bez wektorów.

Użycie:
    python step5_payload_indexes.py

Pokazuje, że baza wektorowa umie też zwykłe zapytania "jak SQL", bez żadnego wektora:
- facet  ≈ SELECT lens, COUNT(*) ... GROUP BY lens
- count  ≈ SELECT COUNT(*) ... WHERE ...
- scroll ≈ SELECT * ... WHERE ... (przeglądanie stronami)
"""
from qdrant_client import models

from qdrant_store import COLLECTION, PAYLOAD_INDEXES, build_filter, create_payload_indexes, get_client


def main() -> None:
    client = get_client()
    create_payload_indexes(client)  # idempotentne: tworzy tylko brakujące

    schema = client.get_collection(COLLECTION).payload_schema
    print("Indeksy na payloadzie (pole → typ, liczba punktów z tym polem):")
    for field, info in sorted(schema.items()):
        print(f"  {field:<14} {info.data_type.value:<9} {info.points}")

    # FACET — działa tylko na polach z indeksem (keyword / integer / bool / uuid)
    for field in ["lens", "hour", "year"]:
        hits = client.facet(COLLECTION, key=field, limit=20, exact=True).hits
        values = ", ".join(f"{h.value}: {h.count}" for h in sorted(hits, key=lambda h: str(h.value)))
        print(f"\nfacet '{field}': {values}")

    # COUNT z filtrem
    f = build_filter(hour_min=18)
    n = client.count(COLLECTION, count_filter=f, exact=True).count
    print(f"\ncount(hour >= 18) = {n}")

    # SCROLL z filtrem: same metadane, bez wyszukiwania wektorowego, posortowane po dacie
    # (order_by wymaga indeksu z obsługą zakresów na tym polu — mamy DATETIME na taken_at)
    pts, _ = client.scroll(
        COLLECTION,
        scroll_filter=build_filter(date="2026-05-29", hour_min=19),
        order_by=models.OrderBy(key="taken_at", direction=models.Direction.ASC),
        limit=10,
        with_payload=["filename", "taken_at"],
    )
    print("\nscroll(dzień 2026-05-29, godzina >= 19, sortuj po taken_at):")
    for p in pts:
        print(f"  {p.payload['taken_at']}  {p.payload['filename']}")

    missing = set(PAYLOAD_INDEXES) - set(schema)
    if missing:
        print(f"\nUwaga: brak indeksów dla {missing}")


if __name__ == "__main__":
    main()
