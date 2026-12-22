# Edizione 2027

Stato al 22 dicembre 2026: dati, modello, API e app aggiornati al 2027. Mancano solo quotazioni,
budget e regolamento completo, non ancora pubblicati da FantaSanremo.

## Quando escono le quotazioni

1. In `data/roster_2027.json` compilare `quotazione` di ogni artista, `budget` e, se cambiano, i
   valori in `squadra` (capitano, titolari, riserve). Aggiornare o togliere `squadra.nota`.
2. Dalla radice del progetto:

   ```bash
   uv run python -m backend.ml.modello
   (cd backend && uv run python populate_db.py)
   python3 scripts/export_vercel_snapshot.py
   ```

Prezzi, filtri, controllo del budget e squadra suggerita entro il budget si attivano da soli.
`populate_db.py` cancella e riscrive le tabelle di `db/fantasanremo.db`.

## Edizione successiva

1. Aggiungere i risultati finali a `data/edizioni.json`.
2. Creare `data/roster_<anno>.json`: il backend usa sempre il file con l'anno piu' alto.
3. Aggiungere i nuovi nomi a `data/anagrafica.json` (`uv run python scripts/fetch_anagrafica.py`).
4. Aggiungere l'anno appena concluso ad `ANNI_VALIDAZIONE` in `backend/ml/modello.py`.
5. Eseguire i comandi qui sopra e i test: `backend/tests/test_edizione.py` segnala dati incoerenti.

## Dati

- `data/edizioni.json`: tutti gli artisti in gara 2021-2026 (168 righe). Punti FantaSanremo pubblicati
  per 2022-2026; per il 2021 posizioni complete ma punti solo per 7 su 26. Quotazioni complete
  2024-2026, parziali 2022-2023, assenti 2021. `null` = non reperito.
- `data/anagrafica.json`: solista o gruppo, anno di nascita. Quasi tutto da Wikidata; il campo
  `fonte` distingue le voci inserite a mano.
- `data/roster_2027.json`: 25 artisti, brani, date, regole.

## Modello

`backend/ml/modello.py`: regressione ridge su due variabili note prima del Festival, il rendimento
nelle edizioni precedenti e l'essere un gruppo o duo. L'obiettivo e' la posizione FantaSanremo
normalizzata nell'anno.

Correlazione di rango (Spearman) con la classifica reale, escludendo dal training l'anno di prova:

| Anno | Modello | Sola quotazione |
|---|---|---|
| 2022 | +0,16 | - |
| 2023 | +0,01 | - |
| 2024 | +0,37 | +0,15 |
| 2025 | +0,23 | -0,06 |
| 2026 | +0,28 | +0,23 |
| Media | +0,21 | +0,11 |

Limiti:

- Il segnale e' debole. Le variabili sono state scelte guardando questi stessi anni: aspettarsi
  qualcosa in meno dal vivo.
- Senza storico la stima e' identica per tutti: nel 2027 vale per 8 solisti e, a parte, per 3 gruppi o duo.
- Eta', sesso, foreste casuali e piu' variabili insieme hanno dato risultati peggiori o instabili.

Il modello precedente (50+ feature, 5 modelli), sui risultati reali 2026, aveva correlazione -0,04 ed
errore medio di 125,5 punti contro 126,8 di una costante. Causa: 96 target su 108 erano stimati dalla
posizione al Festival e le feature statiche esistevano solo per il roster 2026.

## Codice precedente

Il vecchio modello e' stato rimosso; resta nella storia git (commit `951fa80`). L'app non usa nemmeno
`backend/data_pipeline/`, `scripts/run_pipeline.py`, `data/*2026*.json`, `data/voti_stampa.json` e
`frontend/public/data/artist_images/` (foto degli artisti 2026), ancora presenti.

## Problemi noti

- Docker: `.dockerignore` esclude `data/`, ma `Dockerfile.backend` la copia; inoltre nessuno popola il
  database nel container. Non provato.
- Nessuna foto per gli artisti 2027: l'app mostra le iniziali.
