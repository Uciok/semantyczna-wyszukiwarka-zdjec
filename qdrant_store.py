"""Wszystko, co dotyczy Qdranta: połączenie, kolekcja, ID punktów, metadane (payload).

Słowniczek Qdranta:
- kolekcja  ≈ tabela; ma ustalony rozmiar wektora i metrykę odległości,
- punkt     ≈ wiersz; ma ID, wektor i payload,
- payload   ≈ dowolny JSON z metadanymi (tu: ścieżka, data, aparat...), po którym można filtrować,
- upsert    = insert albo update — jeśli punkt o danym ID istnieje, zostanie nadpisany.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image
from qdrant_client import QdrantClient, models

QDRANT_URL = "http://localhost:6333"
COLLECTION = "photos"
VECTOR_SIZE = 512  # wymiar wektora CLIP ViT-B/32


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def ensure_collection(client: QdrantClient, recreate: bool = False) -> None:
    if recreate and client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            # COSINE: Qdrant sam normalizuje wektory przy zapisie, a potem liczy zwykły dot product —
            # dokładnie to, co robiliśmy ręcznie w numpy.
            vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
            # Parametry HNSW zostawiamy domyślne (m=16, ef_construct=100) — ich wpływ mierzy bench_run.py.
        )
        print(f"Utworzono kolekcję '{COLLECTION}'")
        create_payload_indexes(client)


# Payload index = zwykły indeks bazodanowy na polu metadanych (jak CREATE INDEX w SQL).
# Bez niego filtrowanie działa, ale Qdrant musi czytać payload każdego kandydata z osobna,
# nie zna liczby pasujących punktów i nie może wybrać dobrej strategii (patrz postfilter_demo.py).
# Typ indeksu decyduje, jakie warunki są szybkie:
#   KEYWORD  → dokładne dopasowanie (MatchValue / MatchAny) + facety (zliczanie wartości)
#   INTEGER / FLOAT → zakresy (Range) i dopasowanie
#   DATETIME → zakresy dat (DatetimeRange)
PAYLOAD_INDEXES = {
    "taken_at": models.PayloadSchemaType.DATETIME,
    "year": models.PayloadSchemaType.INTEGER,
    "hour": models.PayloadSchemaType.INTEGER,
    "iso": models.PayloadSchemaType.INTEGER,
    "focal_mm": models.PayloadSchemaType.FLOAT,
    "lens": models.PayloadSchemaType.KEYWORD,
    "camera_model": models.PayloadSchemaType.KEYWORD,
    "orientation": models.PayloadSchemaType.KEYWORD,
    "folder": models.PayloadSchemaType.KEYWORD,
}


def create_payload_indexes(client: QdrantClient) -> None:
    existing = client.get_collection(COLLECTION).payload_schema
    for field, schema in PAYLOAD_INDEXES.items():
        if field not in existing:
            client.create_payload_index(COLLECTION, field_name=field, field_schema=schema, wait=True)


def build_filter(
    date: str | None = None,
    after: str | None = None,
    before: str | None = None,
    hour_min: int | None = None,
    hour_max: int | None = None,
    lens: str | list[str] | None = None,
    not_lens: str | None = None,
    orientation: str | None = None,
    iso_max: int | None = None,
) -> models.Filter | None:
    """Zamienia argumenty z linii poleceń na filtr Qdranta.

    Filter ma trzy listy warunków (jak logika w SQL):
      must     — wszystkie muszą być spełnione (AND)
      should   — co najmniej jeden (OR)
      must_not — żaden nie może być spełniony (NOT)
    Każdy warunek to FieldCondition: nazwa pola w payloadzie + rodzaj dopasowania.
    """
    must, must_not = [], []
    if date:  # cały dzień → zakres [00:00, 23:59:59]
        must.append(models.FieldCondition(
            key="taken_at", range=models.DatetimeRange(gte=f"{date}T00:00:00", lte=f"{date}T23:59:59")))
    if after or before:
        must.append(models.FieldCondition(
            key="taken_at", range=models.DatetimeRange(gte=after, lte=before)))
    if hour_min is not None or hour_max is not None:
        must.append(models.FieldCondition(key="hour", range=models.Range(gte=hour_min, lte=hour_max)))
    if iso_max is not None:
        must.append(models.FieldCondition(key="iso", range=models.Range(lte=iso_max)))
    if isinstance(lens, list):  # kilka wartości → MatchAny (jak SQL: lens IN (...))
        must.append(models.FieldCondition(key="lens", match=models.MatchAny(any=lens)))
    elif lens:
        must.append(models.FieldCondition(key="lens", match=models.MatchValue(value=lens)))
    if orientation:
        must.append(models.FieldCondition(key="orientation", match=models.MatchValue(value=orientation)))
    if not_lens:
        must_not.append(models.FieldCondition(key="lens", match=models.MatchValue(value=not_lens)))
    if not (must or must_not):
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def add_filter_args(ap) -> None:
    f = ap.add_argument_group("filtry po metadanych")
    f.add_argument("--date", help="dzień zdjęcia, np. 2026-05-29")
    f.add_argument("--after", help="zrobione po, np. '2026-05-29T18:00:00'")
    f.add_argument("--before", help="zrobione przed, np. '2026-05-29T19:00:00'")
    f.add_argument("--hour-min", type=int, help="godzina od (0-23), np. 18")
    f.add_argument("--hour-max", type=int, help="godzina do (0-23), włącznie")
    f.add_argument("--lens", help="dokładna nazwa obiektywu (lista: payload_indexes.py)")
    f.add_argument("--not-lens", help="wyklucz obiektyw")
    f.add_argument("--orientation", choices=["pionowe", "poziome", "kwadrat"])
    f.add_argument("--iso-max", type=int, help="ISO nie wyższe niż")


def filter_from_args(args) -> models.Filter | None:
    return build_filter(args.date, args.after, args.before, args.hour_min, args.hour_max,
                        args.lens, args.not_lens, args.orientation, args.iso_max)


def file_id(path: str | Path) -> str:
    """ID punktu = hash ZAWARTOŚCI pliku zamieniony na UUID.

    Dzięki temu:
    - ponowne indeksowanie tego samego zdjęcia nadpisuje ten sam punkt (brak duplikatów),
    - przeniesienie/zmiana nazwy pliku nie tworzy nowego punktu,
    - dwa identyczne pliki w różnych folderach = jeden punkt.
    Qdrant akceptuje jako ID tylko liczby całkowite albo UUID — stąd konwersja.
    """
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return str(uuid.UUID(h.hexdigest()[:32]))


# Numery tagów EXIF (standard)
_EXIF_IFD = 0x8769
_MAKE, _MODEL, _ORIENTATION = 271, 272, 274
_DATETIME_ORIGINAL, _ISO, _FOCAL, _LENS = 36867, 34855, 37386, 42036


def read_payload(path: str | Path) -> dict:
    """Metadane zdjęcia → payload. Image.open czyta tylko nagłówek, nie dekoduje pikseli."""
    path = Path(path).resolve()
    payload: dict = {
        "path": str(path),
        "filename": path.name,
        "folder": path.parent.name,
        "file_size_kb": path.stat().st_size // 1024,
    }
    with Image.open(path) as img:
        w, h = img.size
        exif = img.getexif()
        sub = exif.get_ifd(_EXIF_IFD)

    if exif.get(_ORIENTATION) in (5, 6, 7, 8):  # zdjęcie zapisane "na boku" → zamień wymiary
        w, h = h, w
    payload["width"], payload["height"] = w, h
    payload["orientation"] = "pionowe" if h > w * 1.05 else "poziome" if w > h * 1.05 else "kwadrat"

    if make := exif.get(_MAKE):
        payload["camera_make"] = str(make).strip("\x00 ")
    if model := exif.get(_MODEL):
        payload["camera_model"] = str(model).strip("\x00 ")
    if lens := sub.get(_LENS):
        payload["lens"] = str(lens).strip("\x00 ")
    if iso := sub.get(_ISO):
        payload["iso"] = int(iso)
    if focal := sub.get(_FOCAL):
        payload["focal_mm"] = round(float(focal), 1)
    if dt := sub.get(_DATETIME_ORIGINAL):
        try:
            taken = datetime.strptime(str(dt).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
            payload["taken_at"] = taken.isoformat()  # Qdrant rozpoznaje format RFC 3339 / ISO
            payload["year"] = taken.year
            payload["hour"] = taken.hour
        except ValueError:
            pass
    return payload


def describe(p: dict) -> str:
    """Krótki opis punktu do wypisania w terminalu."""
    parts = [p.get("filename", "?")]
    if "taken_at" in p:
        parts.append(p["taken_at"].replace("T", " ")[:16])
    if "camera_model" in p:
        parts.append(p["camera_model"])
    parts.append(p.get("orientation", ""))
    return " | ".join(x for x in parts if x)
