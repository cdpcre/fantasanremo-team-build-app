import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { Edizione } from '@/types'
import { mockArtisti, mockEdizione, mockEdizioneSenzaPrezzi, mockPredizioni } from './mockData'

// Modalità "local": l'app pubblicata su Vercel calcola tutto nel browser a partire dallo snapshot.
const artisti = mockArtisti.map(a => ({
  ...a,
  quotazione: 14,
  predizione: mockPredizioni.find(p => p.artista_id === a.id),
  edizioni_fantasanremo: [],
}))

const caricaApi = async (edizione: Edizione, elenco: unknown[] = artisti) => {
  vi.resetModules()
  vi.stubEnv('VITE_API_MODE', 'local')
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ edizione, artisti: elenco }) }))
  return import('@/api')
}

const squadra = { titolari_ids: [1, 2, 3, 4, 5], riserve_ids: [6, 7], capitano_id: 1 }

describe('API locale', () => {
  beforeEach(() => vi.unstubAllGlobals())
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
  })

  it('restituisce edizione, artisti e dettaglio', async () => {
    const api = await caricaApi(mockEdizione)
    expect((await api.getEdizione()).anno).toBe(2027)
    expect(await api.getArtisti()).toHaveLength(artisti.length)
    expect((await api.getArtista(1)).nome).toBe('Annalisa')
    await expect(api.getArtista(99)).rejects.toThrow('Artista non trovato')
  })

  it('stima solo i titolari, con il capitano doppio', async () => {
    const api = await caricaApi(mockEdizione)
    const esito = await api.validateTeam(squadra)
    const punti = mockPredizioni.slice(0, 5).map(p => p.punteggio_predetto)
    expect(esito).toMatchObject({ valid: true, budget_totale: 98, budget_rimanente: 2 })
    expect(esito.punteggio_simulato).toBeCloseTo(punti.reduce((a, b) => a + b) + punti[0], 2)

    const simulata = await api.simulateTeam({ artisti_ids: squadra.titolari_ids, capitano_id: 1 })
    expect(simulata.punteggio_totale).toBeCloseTo(esito.punteggio_simulato!, 2)
  })

  it.each([
    ['capitano tra le riserve', { ...squadra, capitano_id: 6 }, 'capitano'],
    ['doppioni', { ...squadra, riserve_ids: [1, 7] }, 'unici'],
    ['ruoli sbagliati', { ...squadra, riserve_ids: [6] }, '5 titolari e 2 riserve'],
  ])('rifiuta: %s', async (_, richiesta, messaggio) => {
    const esito = await (await caricaApi(mockEdizione)).validateTeam(richiesta)
    expect(esito.valid).toBe(false)
    expect(esito.message).toContain(messaggio)
  })

  it('rifiuta una squadra oltre il budget', async () => {
    const api = await caricaApi(mockEdizione, artisti.map(a => ({ ...a, quotazione: 15 })))
    expect(await api.validateTeam(squadra)).toMatchObject({ valid: false, budget_totale: 105, budget_rimanente: -5 })
  })

  it('senza quotazioni non controlla il budget', async () => {
    const api = await caricaApi(mockEdizioneSenzaPrezzi, artisti.map(a => ({ ...a, quotazione: null })))
    expect(await api.validateTeam(squadra)).toMatchObject({ valid: true, budget_totale: null })
  })
})
