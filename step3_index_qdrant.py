"""KROK 3a — indeksowanie zdjęć do Qdranta (zamiast macierzy numpy).

Użycie:
    python step3_index_qdrant.py photos/              # dodaje tylko NOWE zdjęcia
    python step3_index_qdrant.py photos/ --prune      # + usuwa z bazy zdjęcia, których już nie ma na dysku
    python step3_index_qdrant.py photos/ --recreate   # kasuje kolekcję i buduje od zera

Różnica względem kroku 2:
- krok 2 za każdym razem liczył WSZYSTKO od nowa i nadpisywał cały plik,
- tu każde zdjęcie to osobny punkt z ID = hash pliku, więc liczymy wektory tylko dla nowych.
  Baza obsługuje dodawanie/usuwanie pojedynczych punktów — macierz numpy tego nie umiała.

Logika jest w funkcji index_folder(), żeby mogła jej używać też aplikacja (app.py).
"""
from __future__ import annotations

import argparse
import time
from typing import Callable

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from common import embed_images, list_images, load_image
from qdrant_store import COLLECTION, describe, ensure_collection, file_id, get_client, read_payload


def index_folder(
    client: QdrantClient,
    folder: str,
    batch_size: int = 32,
    prune: bool = False,
    log: Callable[[str], None] = print,
    progress: Callable[[int, int], None] | None = None,
) -> dict:
    """Dodaje do kolekcji nowe zdjęcia z folderu. Zwraca statystyki.

    log      — gdzie wypisywać komunikaty (print w terminalu, st.write w aplikacji),
    progress — wywoływane jako progress(zrobione, wszystkie) po każdej paczce.
    """
    paths = list_images(folder)
    log(f"Znaleziono {len(paths)} zdjęć, liczę hashe plików...")
    ids = {file_id(p): p for p in paths}  # słownik: przy identycznych plikach zostaje jeden

    # 1) Które ID już są w bazie? retrieve = pobierz punkty po ID (bez wektorów, tylko ścieżka)
    existing = client.retrieve(COLLECTION, ids=list(ids), with_payload=["path"], with_vectors=False)
    existing_ids = {str(pt.id) for pt in existing}

    # 2) Zdjęcie w bazie, ale pod inną ścieżką (przeniesione/zmieniona nazwa) → popraw tylko payload
    moved = 0
    for pt in existing:
        new_path = str(ids[str(pt.id)].resolve())
        if pt.payload.get("path") != new_path:
            client.set_payload(COLLECTION, payload=read_payload(new_path), points=[pt.id])
            moved += 1

    todo = [(pid, p) for pid, p in ids.items() if pid not in existing_ids]
    log(f"W bazie już: {len(existing_ids)} (przeniesione: {moved}) | do zindeksowania: {len(todo)}")

    # 3) Nowe zdjęcia: embedding + payload → upsert paczkami
    t0, added, skipped = time.perf_counter(), 0, []
    batches = range(0, len(todo), batch_size)
    for start in tqdm(batches, unit="batch", disable=not todo or progress is not None):
        batch = todo[start : start + batch_size]
        ok, images = [], []
        for pid, p in batch:
            try:
                images.append(load_image(p))
                ok.append((pid, p))
            except Exception as e:
                skipped.append(str(p))
                log(f"  pominięto {p}: {e}")
        if ok:
            vectors = embed_images(images, batch_size=batch_size)
            points = [
                models.PointStruct(id=pid, vector=vec.tolist(), payload=read_payload(p))
                for (pid, p), vec in zip(ok, vectors)
            ]
            client.upsert(COLLECTION, points=points, wait=True)
            added += len(ok)
        if progress:
            progress(min(start + batch_size, len(todo)), len(todo))
    if todo:
        log(f"Zindeksowano {added} zdjęć w {time.perf_counter() - t0:.1f}s (z ładowaniem modelu)")

    # 4) Sprzątanie: punkty, których plików nie ma już w folderze
    removed = 0
    if prune:
        stale, offset = [], None
        while True:  # scroll = przeglądanie całej kolekcji stronami
            page, offset = client.scroll(COLLECTION, limit=256, offset=offset, with_payload=["path"])
            stale += [pt.id for pt in page if str(pt.id) not in ids]
            if offset is None:
                break
        if stale:
            client.delete(COLLECTION, points_selector=models.PointIdsList(points=stale))
        removed = len(stale)
        log(f"Usunięto z bazy {removed} punktów bez pliku")

    return dict(found=len(paths), existing=len(existing_ids), moved=moved, added=added,
                skipped=len(skipped), removed=removed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("-b", "--batch-size", type=int, default=32)
    ap.add_argument("--recreate", action="store_true", help="usuń kolekcję i zbuduj od zera")
    ap.add_argument("--prune", action="store_true", help="usuń punkty, których plików już nie ma")
    args = ap.parse_args()

    client = get_client()
    ensure_collection(client, recreate=args.recreate)
    index_folder(client, args.folder, args.batch_size, args.prune)

    # Stan kolekcji
    info = client.get_collection(COLLECTION)
    print(f"\nKolekcja '{COLLECTION}': {info.points_count} punktów, "
          f"zaindeksowanych w HNSW: {info.indexed_vectors_count}, status: {info.status.value}")
    sample = client.scroll(COLLECTION, limit=1, with_payload=True)[0]
    if sample:
        print(f"Przykładowy punkt: id={sample[0].id}\n  {describe(sample[0].payload)}")
        print(f"  payload: {sample[0].payload}")


if __name__ == "__main__":
    main()
