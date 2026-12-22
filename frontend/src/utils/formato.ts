/** Numero all'italiana, con decimali fissi. */
export const numero = (valore: number, decimali = 0): string =>
  valore.toLocaleString('it-IT', { minimumFractionDigits: decimali, maximumFractionDigits: decimali })

/** Come numero(), ma con il segno anche sui positivi. */
export const conSegno = (valore: number, decimali = 0): string =>
  `${valore > 0 ? '+' : valore < 0 ? '−' : ''}${numero(Math.abs(valore), decimali)}`

/** Dal voto più alto al più basso; a pari voto in ordine alfabetico. */
export const perVoto = (
  a: { nome: string; predizione?: { punteggio_predetto: number } },
  b: { nome: string; predizione?: { punteggio_predetto: number } }
): number =>
  (b.predizione?.punteggio_predetto ?? 0) - (a.predizione?.punteggio_predetto ?? 0) || a.nome.localeCompare(b.nome, 'it')
