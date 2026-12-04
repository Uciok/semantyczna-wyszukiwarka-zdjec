"""KROK 3b — wyszukiwanie przez Qdranta.

Użycie (te same trzy tryby co w kroku 2):
    python step3_search_qdrant.py --text "czarne auto ze spojlerem"
    python step3_search_qdrant.py --image ~/Downloads/jakies_zdjecie.jpg
    python step3_search_qdrant.py --like photos/DSC01847-Poprawione-Szum.JPG -k 5 --html
    python step3_search_qdrant.py --text "czerwony samochód" --min-score 0.25
    python step3_search_qdrant.py --text "biały samochód" --hour-min 19          # + filtr (krok 5)
    python step3_search_qdrant.py --like photos/DSC01847-Poprawione-Szum.JPG --lens "FE 28mm F2" --hour-max 17

Zamiast `matrix @ query` + argpartition wysyłamy zapytanie do serwera: query_points().
"""
import argparse
import time

from common import embed_images, embed_texts, load_image, write_html
from qdrant_store import COLLECTION, add_filter_args, describe, file_id, filter_from_args, get_client


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="zapytanie tekstowe")
    g.add_argument("--image", help="dowolne zdjęcie — liczymy nowy embedding")
    g.add_argument("--like", help="zdjęcie, które JUŻ jest w bazie — szukamy po ID punktu")
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--min-score", type=float, default=None, help="odrzuć wyniki poniżej progu")
    ap.add_argument("--html", action="store_true", help="zapisz galerię do data/results.html")
    ap.add_argument("--show-filter", action="store_true", help="wypisz filtr jako JSON")
    add_filter_args(ap)
    args = ap.parse_args()
    query_filter = filter_from_args(args)

    client = get_client()

    t0 = time.perf_counter()
    if args.text:
        query, title = embed_texts([args.text])[0].tolist(), f"tekst: {args.text}"
    elif args.image:
        query, title = embed_images([load_image(args.image)])[0].tolist(), f"obraz: {args.image}"
    else:
        # Zamiast wektora podajemy ID istniejącego punktu: Qdrant sam weźmie jego wektor
        # i automatycznie pominie ten punkt w wynikach. Liczymy tylko hash pliku, bez modelu.
        query = file_id(args.like)
        title = f"podobne do: {args.like}"
    t_embed = time.perf_counter() - t0

    t1 = time.perf_counter()
    response = client.query_points(
        collection_name=COLLECTION,
        query=query,
        limit=args.k,
        query_filter=query_filter,  # filtr stosowany W TRAKCIE wyszukiwania, nie po nim
        score_threshold=args.min_score,
        with_payload=True,  # zwróć metadane razem z wynikami — nie trzeba osobnego paths.json
    )
    t_search = time.perf_counter() - t1

    print(title)
    if query_filter and args.show_filter:
        print("filtr:", query_filter.model_dump_json(exclude_none=True, indent=1))
    elif query_filter:
        print("filtr aktywny (--show-filter pokaże JSON)")
    print()
    if not response.points:
        print("Brak wyników" + (f" powyżej progu {args.min_score}" if args.min_score else ""))
    for rank, pt in enumerate(response.points, 1):
        print(f"{rank:>2}. {pt.score:.3f}  {describe(pt.payload)}")

    count = client.count(COLLECTION, count_filter=query_filter, exact=True).count
    print(f"\nembedding zapytania: {t_embed * 1000:.1f} ms | "
          f"zapytanie do Qdranta (punktów {'pasujących do filtra' if query_filter else 'w kolekcji'}: "
          f"{count}, z siecią HTTP): {t_search * 1000:.1f} ms")

    if args.html and response.points:
        results = [(pt.payload["path"], pt.score, describe(pt.payload)) for pt in response.points]
        print(f"Galeria: {write_html(title, results)}")


if __name__ == "__main__":
    main()
