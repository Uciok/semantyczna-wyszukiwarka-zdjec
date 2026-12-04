"""KROK 7 — interfejs: semantyczna wyszukiwarka zdjęć w Streamlit.

Uruchomienie (Qdrant musi działać: docker compose up -d):
    streamlit run app.py

Wszystko, co tu jest, już znasz z poprzednich kroków — aplikacja tylko to skleja:
    szukanie tekstem / zdjęciem       → embed_texts / embed_images + query_points   (krok 3)
    przycisk „Podobne”                → query_points(query=<ID punktu>)              (krok 3)
    filtry w panelu bocznym           → build_filter → query_filter                  (krok 5)
    lista obiektywów, zakres dat      → facet + scroll z order_by                     (krok 5)
    hnsw_ef / exact                   → search_params                                 (krok 6)
    indeksowanie folderu              → index_folder (hash → retrieve → upsert)        (krok 3)

Streamlit uruchamia ten plik od góry do dołu przy KAŻDYM kliknięciu. Dlatego:
- @st.cache_resource trzyma rzeczy "ciężkie" na stałe (klient Qdranta, modele CLIP),
- @st.cache_data zapamiętuje wyniki funkcji (miniaturki, statystyki kolekcji),
- st.session_state pamięta, co użytkownik ostatnio wyszukał.
"""
from __future__ import annotations

import io
import time
from datetime import date
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps
from qdrant_client import models

from common import embed_images, embed_texts, load_image
from qdrant_store import COLLECTION, build_filter, create_payload_indexes, describe, ensure_collection, get_client
from step3_index_qdrant import index_folder

st.set_page_config(page_title="Semantyczna wyszukiwarka zdjęć", page_icon="🔎", layout="wide")


# ---------- zasoby i cache ----------

@st.cache_resource
def qdrant():
    client = get_client()
    ensure_collection(client)
    create_payload_indexes(client)
    return client


@st.cache_resource(show_spinner="Ładuję modele CLIP (tylko za pierwszym razem, ~5 s)…")
def warm_up_models() -> bool:
    embed_texts(["rozgrzewka"])
    embed_images([Image.new("RGB", (224, 224))])
    return True


@st.cache_data(show_spinner=False, max_entries=1000)
def thumbnail(path: str) -> bytes | None:
    """Miniaturka JPEG. Oryginały mają 24 Mpx — bez cache każde kliknięcie dekodowałoby je od nowa."""
    try:
        img = load_image(path, min_side=400)
    except Exception:
        return None
    img = ImageOps.fit(img, (400, 600))  # jednakowe proporcje 2:3 → równa siatka
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


@st.cache_data(ttl=60, show_spinner=False)
def collection_stats() -> dict:
    client = qdrant()
    count = client.count(COLLECTION, exact=True).count
    stats = {"count": count, "lenses": [], "date_min": None, "date_max": None}
    if not count:
        return stats
    stats["lenses"] = sorted(str(h.value) for h in client.facet(COLLECTION, key="lens", limit=100).hits)
    for direction, key in [(models.Direction.ASC, "date_min"), (models.Direction.DESC, "date_max")]:
        pts, _ = client.scroll(COLLECTION, limit=1, with_payload=["taken_at"],
                               order_by=models.OrderBy(key="taken_at", direction=direction))
        if pts:
            stats[key] = date.fromisoformat(pts[0].payload["taken_at"][:10])
    return stats


# ---------- akcje ----------

def set_query(**query) -> None:
    st.session_state.query = query


def search(query: dict, flt, k: int, min_score: float, hnsw_ef: int, exact: bool):
    t0 = time.perf_counter()
    if query["type"] == "text":
        q = embed_texts([query["text"]])[0].tolist()
    elif query["type"] == "image":
        q = embed_images([load_image(io.BytesIO(query["bytes"]))])[0].tolist()
    else:  # "like": ID punktu — Qdrant weźmie zapisany wektor i pominie ten punkt w wynikach
        q = query["id"]
    t_embed = time.perf_counter() - t0

    t1 = time.perf_counter()
    res = qdrant().query_points(
        COLLECTION,
        query=q,
        limit=k,
        query_filter=flt,
        score_threshold=min_score or None,
        search_params=models.SearchParams(hnsw_ef=hnsw_ef or None, exact=exact),
        with_payload=True,
    )
    return res.points, t_embed, time.perf_counter() - t1


# ---------- panel boczny ----------

stats = collection_stats()
warm_up_models()

with st.sidebar:
    st.header("🔎 Wyszukiwarka")
    st.caption(f"Kolekcja **{COLLECTION}**: {stats['count']} zdjęć")

    st.subheader("Wyniki")
    k = st.slider("Ile wyników", 4, 48, 12, step=4)
    min_score = st.slider(
        "Minimalne podobieństwo", 0.0, 1.0, 0.0, 0.01,
        help="Tekst↔zdjęcie: typowo 0.20–0.32. Zdjęcie↔zdjęcie: 0.5–0.95. 0 = bez progu.",
    )

    st.subheader("Filtry")
    date_range, hours, lenses = None, (0, 23), []
    if stats["date_min"]:
        date_range = st.date_input(
            "Data zdjęcia", value=(stats["date_min"], stats["date_max"]),
            min_value=stats["date_min"], max_value=stats["date_max"],
        )
    hours = st.slider("Godzina zrobienia", 0, 23, (0, 23))
    if stats["lenses"]:
        lenses = st.multiselect("Obiektyw", stats["lenses"])

    with st.expander("Zaawansowane (krok 6)"):
        hnsw_ef = st.number_input("hnsw_ef (0 = domyślne)", 0, 1024, 0, step=16)
        exact = st.checkbox("exact — brute force, bez HNSW")

    with st.expander("Indeksowanie"):
        folder = st.text_input("Folder ze zdjęciami", "photos")
        prune = st.checkbox("Usuń z bazy zdjęcia, których nie ma w folderze")
        if st.button("Zaindeksuj nowe zdjęcia", use_container_width=True):
            if not Path(folder).expanduser().is_dir():
                st.error(f"Nie ma folderu {folder}")
            else:
                bar = st.progress(0.0, "Liczę embeddingi…")
                result = index_folder(
                    qdrant(), str(Path(folder).expanduser()), prune=prune, log=lambda _: None,
                    progress=lambda done, total: bar.progress(done / total, f"{done}/{total}"),
                )
                bar.empty()
                st.success(f"Dodano {result['added']}, przeniesione {result['moved']}, "
                           f"usunięte {result['removed']}, już było {result['existing']}")
                collection_stats.clear()

# Filtr budujemy tylko z tego, co użytkownik ZAWĘZIŁ. Filtr "cały zakres dat" odrzuciłby
# zdjęcia bez daty w EXIF, a tego nie chcemy.
after = before = None
if date_range and len(date_range) == 2 and tuple(date_range) != (stats["date_min"], stats["date_max"]):
    after, before = f"{date_range[0]}T00:00:00", f"{date_range[1]}T23:59:59"
hour_min = hours[0] if hours[0] > 0 else None
hour_max = hours[1] if hours[1] < 23 else None
query_filter = build_filter(after=after, before=before, hour_min=hour_min, hour_max=hour_max,
                            lens=lenses or None)

# ---------- główny widok ----------

st.title("Semantyczna wyszukiwarka zdjęć")
left, right = st.columns([3, 2])
with left:
    with st.form("text_search", border=False):
        text = st.text_input("Opisz, czego szukasz", placeholder="np. czarne auto ze spojlerem")
        if st.form_submit_button("Szukaj", type="primary") and text.strip():
            set_query(type="text", text=text.strip())
with right:
    upload = st.file_uploader("…albo wrzuć zdjęcie", type=["jpg", "jpeg", "png", "webp", "heic"])
    if upload and st.session_state.get("last_upload") != upload.file_id:
        st.session_state.last_upload = upload.file_id
        set_query(type="image", name=upload.name, bytes=upload.getvalue())

query = st.session_state.get("query")
if not stats["count"]:
    st.info("Kolekcja jest pusta — zaindeksuj folder w panelu bocznym (Indeksowanie).")
elif not query:
    st.info("Wpisz opis, wrzuć zdjęcie albo kliknij „Podobne” przy którymś wyniku.")
else:
    if query["type"] == "text":
        st.subheader(f"„{query['text']}”")
    elif query["type"] == "image":
        c1, c2 = st.columns([1, 6])
        c1.image(query["bytes"])
        c2.subheader(f"Podobne do wrzuconego: {query['name']}")
    else:
        c1, c2 = st.columns([1, 6])
        if (t := thumbnail(query["path"])) is not None:
            c1.image(t)
        c2.subheader(f"Podobne do: {Path(query['path']).name}")

    with st.spinner("Szukam…"):
        points, t_embed, t_search = search(query, query_filter, k, min_score, hnsw_ef, exact)

    if not points:
        st.warning("Brak wyników — poluzuj filtry albo obniż próg podobieństwa.")

    cols = st.columns(4)
    for i, pt in enumerate(points):
        with cols[i % 4]:
            path = pt.payload.get("path", "")
            img = thumbnail(path)
            if img is not None:
                st.image(img, use_container_width=True)
            else:
                st.error("Brak pliku na dysku")
            st.caption(f"**{pt.score:.3f}** · {describe(pt.payload)}")
            st.button("Podobne", key=f"like_{pt.id}", on_click=set_query,
                      kwargs=dict(type="like", id=str(pt.id), path=path), use_container_width=True)

    with st.expander("Co się wydarzyło pod spodem?"):
        matching = qdrant().count(COLLECTION, count_filter=query_filter, exact=True).count
        st.markdown(
            f"- zapytanie: **{query['type']}** "
            f"{'(wektor brany z bazy po ID — bez modelu)' if query['type'] == 'like' else ''}\n"
            f"- embedding zapytania: **{t_embed * 1000:.1f} ms**, zapytanie do Qdranta: **{t_search * 1000:.1f} ms**\n"
            f"- punktów spełniających filtr: **{matching}** z {stats['count']}\n"
            f"- hnsw_ef: {hnsw_ef or 'domyślne'}, exact: {exact}, próg: {min_score or 'brak'}"
        )
        if query_filter:
            st.code(query_filter.model_dump_json(exclude_none=True, indent=2), language="json")
        else:
            st.caption("Bez filtra.")
