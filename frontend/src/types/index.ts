export interface Artista {
  id: number
  nome: string
  brano?: string | null
  quotazione: number | null // null finché non è pubblicata
  profilo?: string | null
  anno_nascita?: number | null
  prima_partecipazione?: number | null
  debuttante: boolean
  image_url?: string | null
}

export interface EdizioneFantaSanremo {
  id: number
  artista_id: number
  anno: number
  punteggio_finale?: number
  posizione?: number
  quotazione_baudi?: number
}

export interface Predizione {
  id: number
  artista_id: number
  punteggio_predetto: number
  prob_top10?: number
  livello_performer: 'HIGH' | 'MEDIUM' | 'LOW' | 'DEBUTTANTE'
  interval_lower?: number
  interval_upper?: number
}

export interface ArtistaWithPredizione extends Artista {
  predizione?: Predizione
}

export interface ArtistaWithStorico extends Artista {
  edizioni_fantasanremo: EdizioneFantaSanremo[]
  predizione?: Predizione
}

export interface Edizione {
  anno: number
  festival: { inizio: string; fine: string; conduzione: string }
  numero_artisti: number
  budget: number | null
  quotazioni_pubblicate: boolean
  squadra: {
    titolari: number
    riserve: number
    cambi_giornalieri: boolean
    moltiplicatore_capitano: number
    nota?: string
  }
  modello: {
    righe_training: number
    variabili: string[]
    validazione: { modello_media: number; quotazione_media: number }
  }
  albo: Array<{ anno: number; squadre: number | null; vincitore: string; punteggio: number | null }>
}

export interface TeamValidateRequest {
  titolari_ids: number[]
  riserve_ids: number[]
  capitano_id: number
}

export interface TeamValidateResponse {
  valid: boolean
  message: string
  budget_totale: number | null
  budget_rimanente: number | null
  punteggio_simulato?: number
}

export interface TeamSimulateRequest {
  artisti_ids: number[]
  capitano_id: number
}

export interface TeamSimulateResponse {
  punteggio_totale: number
  punteggio_dettaglio: Array<{
    artista_id: number
    punteggio: number
    capitano: boolean
  }>
  punteggio_capitano: number
  punteggio_titolari: number
}
