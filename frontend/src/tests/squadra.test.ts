import { describe, expect, it } from 'vitest'
import type { ArtistaWithPredizione } from '@/types'
import { budgetTotale, puntiSquadra, suggerisciSquadra } from '@/utils/squadra'
import { dateFestival } from '@/utils/dateFestival'
import { mockEdizione } from './mockData'

const artista = (id: number, punti: number, quotazione: number | null): ArtistaWithPredizione => ({
  id,
  nome: `Artista ${id}`,
  quotazione,
  debuttante: false,
  predizione: { id, artista_id: id, punteggio_predetto: punti, livello_performer: 'MEDIUM' },
})
const regole = mockEdizione.squadra

const combinazioni = <T,>(elementi: T[], k: number): T[][] =>
  k === 0
    ? [[]]
    : elementi.flatMap((e, i) => combinazioni(elementi.slice(i + 1), k - 1).map(resto => [e, ...resto]))

describe('puntiSquadra', () => {
  it('conta il capitano due volte', () => {
    const titolari = [artista(1, 300, 15), artista(2, 200, 15)]
    expect(puntiSquadra(titolari, 1, 2)).toBe(800)
    expect(puntiSquadra(titolari, null, 2)).toBe(500)
  })
})

describe('budgetTotale', () => {
  it('è null se manca una quotazione', () => {
    expect(budgetTotale([artista(1, 0, 15), artista(2, 0, 16)])).toBe(31)
    expect(budgetTotale([artista(1, 0, 15), artista(2, 0, null)])).toBeNull()
  })
})

describe('suggerisciSquadra', () => {
  it('trova lo stesso massimo della ricerca esaustiva', () => {
    // 12 artisti con prezzi 13-17 e punti che non seguono il prezzo
    const artisti = Array.from({ length: 12 }, (_, i) => artista(i + 1, 150 + ((i * 97) % 211), 13 + ((i * 7) % 5)))
    const punti = (scelti: ArtistaWithPredizione[]) => puntiSquadra(scelti.slice(0, 5), scelti[0].id, 2)
    const ordinati = [...artisti].sort((a, b) => b.predizione!.punteggio_predetto - a.predizione!.punteggio_predetto)
    for (const budget of [98, 100, 103]) {
      const ammesse = combinazioni(ordinati, 7).filter(s => budgetTotale(s)! <= budget)
      const trovata = suggerisciSquadra(artisti, regole, budget)!
      expect(budgetTotale(trovata)!).toBeLessThanOrEqual(budget)
      expect(punti(trovata)).toBe(Math.max(...ammesse.map(punti)))
    }
  })

  it('ignora il budget se le quotazioni non sono note', () => {
    const artisti = Array.from({ length: 9 }, (_, i) => artista(i + 1, i, null))
    expect(suggerisciSquadra(artisti, regole, null)!.map(a => a.id)).toEqual([9, 8, 7, 6, 5, 4, 3])
  })

  it('restituisce null se nessuna squadra rientra nel budget', () => {
    const artisti = Array.from({ length: 8 }, (_, i) => artista(i + 1, 100, 15))
    expect(suggerisciSquadra(artisti, regole, 100)).toBeNull()
  })
})

describe('dateFestival', () => {
  it('gestisce uno o due mesi', () => {
    expect(dateFestival('2027-02-16', '2027-02-20')).toBe('16-20 febbraio 2027')
    expect(dateFestival('2028-02-28', '2028-03-04')).toBe('28 febbraio - 4 marzo 2028')
  })
})
