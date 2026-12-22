# Quali tratti contano al FantaSanremo

Analisi a ritroso su 168 partecipazioni (2021-2026), fatta il 2026-12-22. Si rifa' con
`uv run python scripts/analisi_tratti.py`; i numeri sono in `data/analisi_tratti.json` e il sito li mostra in
`/cosa-conta`.

## Risultato

Il modello usa tre tratti: risultati passati, gruppo o duo, slancio.

| Modello | Correlazione su edizioni nascoste |
|---|---|
| Risultati passati + gruppo (versione precedente) | 0,21 |
| Con lo slancio | 0,342 |
| Con i tratti scelti senza vedere l'edizione da prevedere | 0,314 |
| Quotazione in Baudi (2024-2026) | 0,11 |

La terza riga e' la stima piu' prudente: i tratti sono stati scelti dopo averne provati 24. Presi uno per
uno, nessuno supera la correzione per i confronti multipli (il migliore, gruppo, ha p corretto 0,20). Lo slancio pero' viene
scelto in tutte e cinque le prove alla cieca, e aiuta anche addestrando solo sulle edizioni precedenti
(0,32 contro 0,19 senza).

## Tratti

| Tratto | Effetto | Anni a favore | p corretto | Guadagno nel modello |
|---|---|---|---|---|
| gruppo o duo (usato) | +0.204 | 6/6 | 0.201 | - |
| slancio (usato) | +0.197 | 4/6 | 0.25 | - |
| resa passata sul palco | +0.189 | 5/5 | 0.318 | 0.012 |
| risultati passati (usato) | +0.144 | 5/5 | 0.786 | - |
| brano ballad e orchestrale | +0.111 | 4/6 | 0.977 | -0.034 |
| suona uno strumento | +0.078 | 4/6 | 1 | 0.006 |
| artista dance ed elettronica | +0.075 | 4/6 | 1 | -0.012 |
| meno di 27 anni | +0.074 | 2/6 | 1 | -0.035 |
| artista ballad e orchestrale | +0.07 | 3/5 | 1 | 0.017 |
| brano rock e punk | +0.067 | 4/6 | 1 | -0.011 |
| brano dance ed elettronica | +0.065 | 5/6 | 1 | 0.016 |
| viene da un talent | +0.06 | 3/6 | 1 | -0.032 |
| artista indie e autorale | +0.047 | 4/6 | 1 | -0.042 |
| artista rock e punk | +0.023 | 3/6 | 1 | -0.048 |
| artista rap e urban | +0.02 | 4/6 | 1 | -0.014 |
| brano indie e autorale | -0.021 | 2/6 | 1 | -0.038 |
| artista soul, r&b e jazz | -0.04 | 2/6 | 1 | -0.064 |
| uomo solista | -0.045 | 4/6 | 1 | -0.067 |
| popolarità | -0.072 | 4/6 | 1 | -0.037 |
| brano rap e urban | -0.092 | 4/6 | 0.997 | -0.031 |
| brano soul, r&b e jazz | -0.104 | 5/6 | 0.988 | -0.011 |
| 50 anni o più | -0.114 | 5/6 | 0.969 | -0.022 |
| donna solista | -0.119 | 4/6 | 0.952 | -0.077 |
| anche attore o volto tv | -0.121 | 3/6 | 0.945 | -0.019 |

- **Slancio**: visite alla voce di it.wikipedia, agosto-ottobre rispetto a gennaio-ottobre dell'anno prima del Festival.
  Si ferma a ottobre perche' il cast viene annunciato dopo. Resta utile con altre finestre (24 combinazioni provate:
  correlazione fra 0,23 e 0,39, contro 0,21 senza slancio); e' stata tenuta la prima definizione, non la migliore.
  Vale zero se la voce non esisteva ancora tra gennaio e luglio (mediana sotto 50 visite al mese): una pagina appena
  nata non dice che l'interesse cresce. Se una voce ha cambiato nome servono tutti i titoli in `popolarita.json`.
- **Resa passata sul palco**: punti oltre quelli attesi dal piazzamento in gara. Prevede quanto i risultati passati e
  aggiunge pochissimo se usata insieme.
- **Piazzamento in gara passato**: non aiuta a prevedere il FantaSanremo (correlazione -0,10 su 46 casi).
- **Genere, eta', sesso, talent, popolarita'**: nessun vantaggio stabile.

## Limiti

- Carattere e look non sono misurati: nessuna fonte li riporta per tutti gli artisti e tutti gli anni.
- Il dettaglio dei bonus per artista non e' pubblicato in forma completa.
- Generi, talent e strumento vengono dalle voci di Wikipedia lette oggi, non da quelle dell'epoca.
- Prima di questi 24 tratti ne sono stati provati altri, non conteggiati: anche la stima prudente e' un po' ottimista.
- In punti il vantaggio e' piccolo: l'errore medio e' 89, contro 95 dando a tutti lo stesso punteggio. Nel 2022 e nel
  2023 non c'era vantaggio.
- La fascia di punti contiene circa 8 risultati su 10 in media, ma cambia con l'anno: 90% nel 2024, 67% nel 2026.
- Sette artisti del 2027 non hanno ne' edizioni passate ne' uno slancio misurabile: ricevono il voto di un debuttante medio
  (`senza_dati` nelle previsioni).
- Il voto (3-10) e' relativo al cast: 6,5 e' la media, un punto e mezzo vale una deviazione standard.
