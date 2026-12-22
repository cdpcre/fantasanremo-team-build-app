# Aspetto del sito

L'idea e' la scala dell'Ariston: 25 artisti su cinque gradini da 1, 3, 5, 7 e 9 (`Scalinata.tsx`; su schermi stretti i
gradini hanno al massimo 4 posti). Tutto il resto resta sobrio.

- **Colori**: blu Riviera `#1238D6`, mimosa `#FFD426` (voti e azione principale), garofano `#FF5C77` (errori e focus). I
  colori che cambiano tra tema chiaro e scuro sono variabili in `src/index.css`, con nome in `tailwind.config.js`.
- **Caratteri**: Anybody per titoli e voti (la larghezza si regola con `font-stretch`), Schibsted Grotesk per il testo.
  Sono installati con npm, senza chiamate a servizi esterni.
- **Voto** (`Voto.tsx`): sempre nel disco giallo, la paletta della giuria.
- **Ritratto** (`Ritratto.tsx`): foto 4:5 ad arco; senza foto libera, un cartellone con il nome. I crediti stanno nella pagina
  dell'artista e sono obbligatori per le licenze CC BY e CC BY-SA.
- **Barre** (`BarreTratti.tsx`): partono da zero, valore sempre scritto accanto.
- **Movimento**: solo la discesa dei gradini all'apertura, spenta se il sistema chiede meno animazioni.
