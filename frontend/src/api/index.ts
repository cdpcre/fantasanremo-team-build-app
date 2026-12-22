import axios from 'axios'
import { budgetTotale, puntiSquadra } from '@/utils/squadra'
import type { ArtistaWithPredizione, ArtistaWithStorico, Edizione, EdizioneFantaSanremo, Predizione, TeamValidateRequest, TeamValidateResponse, TeamSimulateRequest, TeamSimulateResponse } from '@/types'

const rawApiBaseUrl = import.meta.env.VITE_API_URL?.trim() ?? ''
const API_BASE_URL = rawApiBaseUrl
  .replace(/\/+$/, '')
  .replace(/\/api$/, '')
const API_MODE = import.meta.env.VITE_API_MODE || 'remote'
const USE_LOCAL_DATA = API_MODE === 'local'

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
})

interface LocalSnapshot {
  generated_at: string
  source_db: string
  edizione: Edizione
  artisti: ArtistaWithStorico[]
}

let snapshotPromise: Promise<LocalSnapshot> | null = null

const getLocalSnapshot = async (): Promise<LocalSnapshot> => {
  if (!snapshotPromise) {
    snapshotPromise = fetch('/data/vercel_snapshot.json')
      .then(async response => {
        if (!response.ok) {
          throw new Error(`Static data not available (${response.status})`)
        }
        return response.json() as Promise<LocalSnapshot>
      })
  }
  return snapshotPromise
}

const getLocalPredizioni = (artisti: ArtistaWithStorico[]): Predizione[] => {
  return artisti
    .map(artista => artista.predizione)
    .filter((predizione): predizione is Predizione => !!predizione)
}

// Edizione API
let edizionePromise: Promise<Edizione> | null = null

export const getEdizione = async (): Promise<Edizione> => {
  if (USE_LOCAL_DATA) {
    return (await getLocalSnapshot()).edizione
  }

  if (!edizionePromise) {
    edizionePromise = api.get('/api/edizione').then(response => response.data)
    edizionePromise.catch(() => {
      edizionePromise = null // riprova alla prossima richiesta
    })
  }
  return edizionePromise
}

// Artisti API
export const getArtisti = async (params?: { min_quotazione?: number; max_quotazione?: number; limit?: number }): Promise<ArtistaWithPredizione[]> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    const min = params?.min_quotazione
    const max = params?.max_quotazione
    const limit = params?.limit ?? 100

    let result = snapshot.artisti

    if (typeof min === 'number') {
      result = result.filter(artista => artista.quotazione !== null && artista.quotazione >= min)
    }
    if (typeof max === 'number') {
      result = result.filter(artista => artista.quotazione !== null && artista.quotazione <= max)
    }

    return result
      .slice(0, limit)
      .map(artista => ({
        id: artista.id,
        nome: artista.nome,
        brano: artista.brano,
        quotazione: artista.quotazione,
        profilo: artista.profilo,
        anno_nascita: artista.anno_nascita,
        prima_partecipazione: artista.prima_partecipazione,
        debuttante: artista.debuttante,
        image_url: artista.image_url,
        genere: artista.genere,
        predizione: artista.predizione
      }))
  }

  const response = await api.get('/api/artisti', {
    params: {
      limit: 100,
      ...params,
    },
  })
  return response.data
}

export const getArtista = async (id: number): Promise<ArtistaWithStorico> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    const artista = snapshot.artisti.find(item => item.id === id)
    if (!artista) {
      throw new Error('Artista non trovato')
    }
    return artista
  }

  const response = await api.get(`/api/artisti/${id}`)
  return response.data
}

// Storico API
export const getStoricoAggregate = async (anno?: number): Promise<EdizioneFantaSanremo[]> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    let storico = snapshot.artisti.flatMap(artista => artista.edizioni_fantasanremo || [])
    if (typeof anno === 'number') {
      storico = storico.filter(edizione => edizione.anno === anno)
    }
    return storico
  }

  const response = await api.get('/api/storico', { params: { anno } })
  return response.data
}

export const getStoricoArtista = async (artistaId: number): Promise<EdizioneFantaSanremo[]> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    const artista = snapshot.artisti.find(item => item.id === artistaId)
    return artista?.edizioni_fantasanremo || []
  }

  const response = await api.get(`/api/storico/artista/${artistaId}`)
  return response.data
}

// Predizioni API
export const getPredizioni = async (): Promise<Predizione[]> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    return getLocalPredizioni(snapshot.artisti)
  }

  const response = await api.get('/api/predizioni')
  return response.data
}

export const getPredizioneArtista = async (artistaId: number): Promise<Predizione> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    const artista = snapshot.artisti.find(item => item.id === artistaId)
    if (!artista?.predizione) {
      throw new Error('Predizione non trovata')
    }
    return artista.predizione
  }

  const response = await api.get(`/api/predizioni/${artistaId}`)
  return response.data
}

// Team API
export const validateTeam = async (request: TeamValidateRequest): Promise<TeamValidateResponse> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()
    const { squadra, budget } = snapshot.edizione
    const ids = [...request.titolari_ids, ...request.riserve_ids]
    const trova = (elenco: number[]) => snapshot.artisti.filter(artista => elenco.includes(artista.id))
    const errore = (message: string, totale: number | null = null): TeamValidateResponse => ({
      valid: false,
      message,
      budget_totale: totale,
      budget_rimanente: totale === null || budget === null ? null : budget - totale
    })

    if (request.titolari_ids.length !== squadra.titolari || request.riserve_ids.length !== squadra.riserve) {
      return errore(`Servono ${squadra.titolari} titolari e ${squadra.riserve} riserve`)
    }
    if (new Set(ids).size !== ids.length) {
      return errore(`La squadra deve contenere ${ids.length} artisti unici`)
    }
    if (!request.titolari_ids.includes(request.capitano_id)) {
      return errore('Il capitano deve essere uno dei titolari')
    }
    const selezionati = trova(ids)
    if (selezionati.length !== ids.length) {
      return errore('Alcuni artisti non sono stati trovati')
    }
    const totale = budgetTotale(selezionati)
    if (totale !== null && budget !== null && totale > budget) {
      return errore(`Budget superato! Totale: ${totale} Baudi (max: ${budget})`, totale)
    }

    return {
      valid: true,
      message: 'Squadra valida!',
      budget_totale: totale,
      budget_rimanente: totale === null || budget === null ? null : budget - totale,
      punteggio_simulato: puntiSquadra(
        trova(request.titolari_ids),
        request.capitano_id,
        squadra.moltiplicatore_capitano
      )
    }
  }

  const response = await api.post('/api/team/validate', request)
  return response.data
}

export const simulateTeam = async (request: TeamSimulateRequest): Promise<TeamSimulateResponse> => {
  if (USE_LOCAL_DATA) {
    const snapshot = await getLocalSnapshot()

    if (!request.artisti_ids.includes(request.capitano_id)) {
      throw new Error('Il capitano deve essere tra i titolari')
    }

    const punteggioDettaglio = request.artisti_ids.map(artistaId => {
      const artista = snapshot.artisti.find(item => item.id === artistaId)
      return {
        artista_id: artistaId,
        punteggio: artista?.predizione?.punteggio_predetto || 0,
        capitano: artistaId === request.capitano_id
      }
    })

    const punteggioTitolari = punteggioDettaglio.reduce((total, entry) => total + entry.punteggio, 0)
    const punteggioCapitano =
      (snapshot.edizione.squadra.moltiplicatore_capitano - 1) *
      (punteggioDettaglio.find(entry => entry.capitano)?.punteggio || 0)

    return {
      punteggio_totale: Math.round((punteggioTitolari + punteggioCapitano) * 100) / 100,
      punteggio_dettaglio: punteggioDettaglio,
      punteggio_capitano: Math.round(punteggioCapitano * 100) / 100,
      punteggio_titolari: Math.round(punteggioTitolari * 100) / 100
    }
  }

  const response = await api.post('/api/team/simulate', request)
  return response.data
}

export default api
