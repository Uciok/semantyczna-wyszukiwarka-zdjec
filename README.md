# Semantyczna wyszukiwarka zdjęć — nauka baz wektorowych

## Start
```bash
source .venv/bin/activate          # w każdym nowym terminalu
pip install -r requirements.txt    # tylko raz (już zrobione)
```
Wrzuć zdjęcia do `photos/` (podfoldery też działają, HEIC z iPhone'a też).
Pierwsze uruchomienie pobierze modele CLIP (~1 GB) do `~/.cache/huggingface`.

## Krok 1 — czym jest embedding
```bash
python step1_similarity.py photos/
python step1_similarity.py photos/ -t "pies" "plaża" "urodziny" -n 8
```

## Krok 2 — wyszukiwarka bez bazy (brute force w numpy)
```bash
python step2_index.py photos/                       # → data/embeddings.npy + data/paths.json
python step2_search.py --text "zachód słońca nad morzem" --html
python step2_search.py --like photos/IMG_0001.jpg   # podobne kadry (wektor już w indeksie)
python step2_search.py --image ~/Downloads/x.jpg    # zdjęcie spoza indeksu
```
`--html` zapisuje galerię do `data/results.html` — otwórz w przeglądarce.

## Krok 3 — Qdrant
```bash
docker compose up -d                                  # start Qdranta (Docker Desktop musi działać)
python step3_index_qdrant.py photos/                  # dodaje tylko nowe zdjęcia
python step3_index_qdrant.py photos/ --prune          # + usuwa punkty po skasowanych plikach
python step3_search_qdrant.py --text "czarne auto ze spojlerem"
python step3_search_qdrant.py --like photos/DSC01847-Poprawione-Szum.JPG --html
python step3_search_qdrant.py --text "pies" --min-score 0.26   # próg podobieństwa
```
Panel Qdranta: http://localhost:6333/dashboard (Collections → photos → punkty i payload).

## Krok 5 — filtry po metadanych
```bash
python step5_payload_indexes.py                       # indeksy na payloadzie + facet/count/scroll
python step3_search_qdrant.py --text "biały samochód" --hour-min 19 --show-filter
python step3_search_qdrant.py --like photos/DSC01847-Poprawione-Szum.JPG --hour-max 17 --not-lens "FE 50mm F1.8"
python step3_search_qdrant.py --text "samochód" --date 2026-05-29 --after 2026-05-29T18:30:00
python step5_postfilter_demo.py                       # filtr PO wyszukiwaniu vs W bazie
```
Filtry: `--date --after --before --hour-min --hour-max --lens --not-lens --orientation --iso-max`.

## Krok 6 — HNSW vs brute force (syntetyczne 100k wektorów)
```bash
python step6_build.py                                      # kolekcja 'bench': 100k, m=16, ef_construct=100
python step6_bench.py                                      # exact vs hnsw_ef, filtry z indeksem i bez
python step6_bench.py --phases quant                       # kwantyzacja int8 (włącza → mierzy → wyłącza)
python step6_build.py --collection bench_m4 --m 4 --ef-construct 32
python step6_bench.py --collection bench_m4 --phases ef filter
python step6_build.py --delete bench_m4                    # zwolnij ~300 MB dysku
```
Dane są generowane z ziarna (`bench_data.py`), więc nie zajmują miejsca poza Qdrantem.

## Krok 7 — aplikacja
```bash
docker compose up -d       # Qdrant
streamlit run app.py       # otwiera http://localhost:8501
```
- pole tekstowe albo wrzucone zdjęcie → wyniki w siatce, przycisk **Podobne** przy każdym,
- panel boczny: liczba wyników, próg podobieństwa, filtry (data, godzina, obiektyw),
  `hnsw_ef` / `exact` (krok 6), indeksowanie folderu przyciskiem,
- „Co się wydarzyło pod spodem?” pokazuje filtr jako JSON i czasy zapytania.

## Pliki
| plik | rola |
|---|---|
| `common.py` | modele CLIP (obraz + wielojęzyczny tekst), wczytywanie zdjęć, urządzenie (mps) |
| `step1_similarity.py` | macierz podobieństw tekst × obraz, dowód dot == cosinus |
| `step2_index.py` | indeksowanie folderu do macierzy numpy |
| `step2_search.py` | exact kNN: `matrix @ query` + top-k |
| `docker-compose.yml` | serwer Qdrant, dane w `qdrant_storage/` |
| `qdrant_store.py` | kolekcja, ID z hasha pliku, payload z EXIF |
| `step3_index_qdrant.py` | inkrementalne indeksowanie: retrieve → set_payload → upsert → delete |
| `step3_search_qdrant.py` | `query_points` wektorem lub ID punktu, `score_threshold`, filtry |
| `step5_payload_indexes.py` | `create_payload_index`, `facet`, `count`, `scroll` + `order_by` |
| `step5_postfilter_demo.py` | top-k + filtr w Pythonie vs `query_filter` w Qdrancie |

| `bench_data.py` | syntetyczne wektory w klastrach + payload (color, rare, year) |
| `step6_build.py` | kolekcja z parametrami HNSW, upload gRPC, czas budowy grafu |
| `step6_bench.py` | recall@k i czas serwera: exact, hnsw_ef, filtry, kwantyzacja |

| `app.py` | interfejs Streamlit — skleja kroki 3, 5 i 6 |

## Pomysły na dalej
- lepszy model (CLIP ViT-L/14, SigLIP) jako drugi **named vector** w tej samej kolekcji i porównanie wyników,
- wycinanie aut detektorem (YOLO) → kilka wektorów na jedno zdjęcie,
- wykrywanie duplikatów: pary zdjęć o podobieństwie > 0.95,
- prawdziwy benchmark z kroku 6 na kilku tysiącach Twoich zdjęć zamiast danych syntetycznych.
