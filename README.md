# Semantyczna wyszukiwarka zdjęć

Aplikacja do przeszukiwania własnej kolekcji zdjęć po znaczeniu, a nie po nazwach plików czy tagach.
Wskazujesz folder ze zdjęciami, a aplikacja liczy dla każdego z nich embedding modelem CLIP i zapisuje go
w bazie wektorowej Qdrant razem z metadanymi z EXIF (data, godzina, aparat, obiektyw, ISO).

Zdjęć można potem szukać na trzy sposoby:

- **opisem tekstowym**, także po polsku, np. „czarne auto ze spojlerem”,
- **innym zdjęciem**: wrzucasz plik i dostajesz podobne kadry z kolekcji,
- **przyciskiem „Podobne”** przy dowolnym wyniku.

Wyniki można zawęzić filtrami po metadanych (zakres dat, godzina zrobienia, obiektyw) oraz progiem
minimalnego podobieństwa. Nowe zdjęcia dodaje się przyciskiem w aplikacji: liczone są tylko te,
których jeszcze nie ma w bazie.

**Technologie:** Python, CLIP (sentence-transformers), Qdrant (Docker), Streamlit.

## Wymagania

- Python 3.10+
- Docker (np. Docker Desktop), potrzebny do uruchomienia Qdranta
- ok. 1 GB miejsca na modele CLIP (pobierają się automatycznie przy pierwszym uruchomieniu)

Na Macu z Apple Silicon modele liczą na GPU (MPS), na innych komputerach na CUDA albo CPU.

## Instalacja

```bash
git clone https://github.com/Uciok/semantyczna-wyszukiwarka-zdjec.git
cd semantyczna-wyszukiwarka-zdjec
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Uruchom bazę Qdrant (dane zapisują się w `qdrant_storage/`):

```bash
docker compose up -d
```

Panel bazy jest dostępny pod http://localhost:6333/dashboard. Zatrzymanie: `docker compose down`.

## Uruchomienie aplikacji

1. Wrzuć zdjęcia do folderu `photos/` (podfoldery też są obsługiwane; formaty JPG, PNG, WEBP, HEIC).
2. Uruchom aplikację:

   ```bash
   streamlit run app.py
   ```

3. Otwórz http://localhost:8501, w panelu bocznym rozwiń **Indeksowanie** i kliknij
   **Zaindeksuj nowe zdjęcia**. Potem wpisz opis albo wrzuć zdjęcie.

Pierwsze uruchomienie trwa dłużej, bo pobierają się modele.

## Wyszukiwanie z terminala

Indeksowanie (dodaje tylko nowe zdjęcia; `--prune` usuwa z bazy zdjęcia, których nie ma już w folderze,
`--recreate` buduje kolekcję od zera):

```bash
python step3_index_qdrant.py photos/
```

Wyszukiwanie opisem, innym zdjęciem albo zdjęciem, które już jest w bazie:

```bash
python step3_search_qdrant.py --text "czarne auto ze spojlerem"
python step3_search_qdrant.py --image ~/Downloads/zdjecie.jpg
python step3_search_qdrant.py --like photos/IMG_0001.jpg -k 5
```

Przydatne opcje:

| opcja | działanie |
|---|---|
| `-k 12` | liczba wyników |
| `--min-score 0.25` | odrzuca wyniki poniżej progu podobieństwa |
| `--date 2026-05-29` | tylko zdjęcia z danego dnia |
| `--after 2026-05-29T18:00:00` / `--before ...` | zakres czasu |
| `--hour-min 18` / `--hour-max 20` | godzina zrobienia zdjęcia |
| `--lens "FE 28mm F2"` / `--not-lens ...` | obiektyw (dokładna nazwa z EXIF) |
| `--orientation pionowe` | `pionowe`, `poziome` albo `kwadrat` |
| `--iso-max 400` | maksymalne ISO |
| `--show-filter` | wypisuje filtr wysyłany do bazy jako JSON |
| `--html` | zapisuje galerię wyników do `data/results.html` |

Przykład z filtrem:

```bash
python step3_search_qdrant.py --text "biały samochód" --hour-min 19 --min-score 0.25 --html
open data/results.html
```

Podgląd metadanych w bazie (lista obiektywów, liczba zdjęć w każdej godzinie itp.):

```bash
python step5_payload_indexes.py
```

## Testowanie i diagnostyka

Tabela podobieństw między kilkoma opisami a zdjęciami z folderu. Pozwala sprawdzić, czy model
rozpoznaje to, co jest na zdjęciach:

```bash
python step1_similarity.py photos/ -t "czerwony samochód" "motocykl" "pomnik"
```

Wyszukiwanie bez bazy danych, porównując zapytanie z każdym zdjęciem po kolei (numpy).
Przydaje się do sprawdzenia, czy baza zwraca te same wyniki:

```bash
python step2_index.py photos/
python step2_search.py --text "czerwony samochód"
```

Porównanie: wyszukiwanie z filtrem w bazie kontra odfiltrowanie wyników po wyszukiwaniu:

```bash
python step5_postfilter_demo.py --text "czerwony samochód" --hour-min 19
```

### Test wydajności

Buduje osobną kolekcję ze 100 tys. syntetycznych wektorów i mierzy dokładność (recall@10) oraz czas
zapytań indeksu HNSW w porównaniu z pełnym przeszukaniem. Kolekcja zajmuje ok. 300 MB.

```bash
python step6_build.py                          # kolekcja 'bench' (m=16, ef_construct=100)
python step6_bench.py                          # różne hnsw_ef, filtry z indeksem i bez
python step6_bench.py --phases quant           # kwantyzacja int8
python step6_build.py --collection bench_m4 --m 4 --ef-construct 32
python step6_bench.py --collection bench_m4
python step6_build.py --delete bench_m4        # usunięcie kolekcji
```
