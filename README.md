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
