import type { ArtistaWithPredizione } from '@/types'

const punti = (artista: ArtistaWithPredizione) => artista.predizione?.punteggio_predetto ?? 0

/** Somma delle quotazioni, o null se ne manca anche una sola. */
export function budgetTotale(artisti: ArtistaWithPredizione[]): number | null {
  let totale = 0
  for (const { quotazione } of artisti) {
    if (quotazione === null) return null
    totale += quotazione
  }
  return totale
}

/** Punti stimati: contano solo i titolari, le riserve prendono soltanto extra non prevedibili. */
export function puntiSquadra(
  titolari: ArtistaWithPredizione[],
  capitanoId: number | null,
  moltiplicatore: number
): number {
  const totale = titolari.reduce(
    (somma, a) => somma + punti(a) * (a.id === capitanoId ? moltiplicatore : 1),
    0
  )
  return Math.round(totale * 100) / 100
}

interface Regole {
  titolari: number
  riserve: number
  moltiplicatore_capitano: number
}

interface Parziale {
  valore: number
  scelti: ArtistaWithPredizione[]
}

/**
 * Squadra con il massimo punteggio stimato entro il budget: primi i titolari, con il capitano in
 * testa, poi le riserve. Se budget o quotazioni non sono noti il vincolo viene ignorato.
 * Restituisce null se nessuna squadra completa rientra nel budget.
 */
export function suggerisciSquadra(
  artisti: ArtistaWithPredizione[],
  regole: Regole,
  budget: number | null
): ArtistaWithPredizione[] | null {
  const ordinati = [...artisti].sort((a, b) => punti(b) - punti(a))
  const n = regole.titolari + regole.riserve
  if (budget === null || budgetTotale(artisti) === null) {
    return ordinati.length >= n ? ordinati.slice(0, n) : null
  }

  // Scorrendo per punti decrescenti, il k-esimo scelto occupa sempre il k-esimo posto in squadra.
  const pesi = Array.from({ length: n }, (_, k) =>
    k === 0 ? regole.moltiplicatore_capitano : k < regole.titolari ? 1 : 0.01
  )
  // livelli[k]: per ogni costo, la migliore scelta di k artisti
  const livelli = Array.from({ length: n + 1 }, () => new Map<number, Parziale>())
  livelli[0].set(0, { valore: 0, scelti: [] })
  for (const artista of ordinati) {
    for (let k = n - 1; k >= 0; k--) {
      for (const [costo, { valore, scelti }] of livelli[k]) {
        const nuovoCosto = costo + (artista.quotazione ?? 0)
        const nuovoValore = valore + pesi[k] * punti(artista)
        const attuale = livelli[k + 1].get(nuovoCosto)
        if (nuovoCosto <= budget && (!attuale || nuovoValore > attuale.valore)) {
          livelli[k + 1].set(nuovoCosto, { valore: nuovoValore, scelti: [...scelti, artista] })
        }
      }
    }
  }
  const complete = [...livelli[n].values()].sort((a, b) => b.valore - a.valore)
  return complete[0]?.scelti ?? null
}
