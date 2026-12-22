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
  genere?: string | null
  bio?: string | null
  /** Id della pagina Spotify ufficiale, presente solo se manca una foto con licenza libera. */
  spotify?: string | null
  foto?: { autore: string; licenza: string; licenza_url: string; fonte: string } | null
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
  voto?: number | null
  motivi?: Array<{ tratto: string; punti: number }> | null
  senza_dati?: boolean | null
}

export interface ArtistaWithPredizione extends Artista {
  predizione?: Predizione
}

export interface ArtistaWithStorico extends Artista {
  edizioni_fantasanremo: EdizioneFantaSanremo[]
  predizione?: Predizione
}

export interface Tratto {
  tratto: string
  effetto: number
  anni_a_favore: number
  anni: number
  p_corretto: number
  guadagno: number | null
  nel_modello: boolean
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
    validazione: {
      modello: Record<string, number>
      modello_media: number
      quotazione: Record<string, number>
      quotazione_media: number
    }
  }
  analisi: {
    righe: number
    correlazione_modello: number
    correlazione_scelta_alla_cieca: number
    tratti: Tratto[]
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
