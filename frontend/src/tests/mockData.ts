import type { Artista, Edizione, Predizione, EdizioneFantaSanremo } from '@/types'

export const mockArtisti: Artista[] = [
  {
    id: 1,
    nome: 'Annalisa',
    quotazione: 17,
    profilo: 'Pop',
    anno_nascita: 1985,
    prima_partecipazione: 2021,
    debuttante: false,
  },
  {
    id: 2,
    nome: 'Achille Lauro',
    quotazione: 16,
    profilo: 'Rap',
    anno_nascita: 1990,
    prima_partecipazione: 2020,
    debuttante: false,
  },
  {
    id: 3,
    nome: 'Francesca Michielin',
    quotazione: 15,
    profilo: 'Pop',
    anno_nascita: 1992,
    prima_partecipazione: 2016,
    debuttante: false,
  },
  {
    id: 4,
    nome: 'Nuovo Artista',
    quotazione: 10,
    profilo: 'Indie',
    anno_nascita: 2000,
    debuttante: true,
  },
  {
    id: 5,
    nome: 'Max Pezzali',
    quotazione: 14,
    profilo: 'Pop Rock',
    anno_nascita: 1967,
    prima_partecipazione: 2023,
    debuttante: false,
  },
  {
    id: 6,
    nome: 'Giorgia',
    quotazione: 18,
    profilo: 'Pop',
    anno_nascita: 1971,
    prima_partecipazione: 1995,
    debuttante: false,
  },
  {
    id: 7,
    nome: 'Lorenzo Fragola',
    quotazione: 12,
    profilo: 'Pop',
    anno_nascita: 1995,
    prima_partecipazione: 2015,
    debuttante: false,
  },
]

export const mockPredizioni: Predizione[] = [
  {
    id: 1,
    artista_id: 1,
    punteggio_predetto: 85.5,
    prob_top10: 0.85,
    livello_performer: 'HIGH',
  },
  {
    id: 2,
    artista_id: 2,
    punteggio_predetto: 72.3,
    prob_top10: 0.75,
    livello_performer: 'MEDIUM',
  },
  {
    id: 3,
    artista_id: 3,
    punteggio_predetto: 65.8,
    prob_top10: 0.70,
    livello_performer: 'MEDIUM',
  },
  {
    id: 4,
    artista_id: 4,
    punteggio_predetto: 45.2,
    prob_top10: 0.60,
    livello_performer: 'LOW',
  },
  {
    id: 5,
    artista_id: 5,
    punteggio_predetto: 58.9,
    prob_top10: 0.65,
    livello_performer: 'LOW',
  },
  {
    id: 6,
    artista_id: 6,
    punteggio_predetto: 68.2,
    prob_top10: 0.72,
    livello_performer: 'MEDIUM',
  },
  {
    id: 7,
    artista_id: 7,
    punteggio_predetto: 55.4,
    prob_top10: 0.62,
    livello_performer: 'LOW',
  },
]

export const mockStorico: EdizioneFantaSanremo[] = [
  {
    id: 1,
    artista_id: 1,
    anno: 2025,
    punteggio_finale: 78,
    posizione: 3,
    quotazione_baudi: 15,
  },
  {
    id: 2,
    artista_id: 2,
    anno: 2024,
    punteggio_finale: 82,
    posizione: 2,
    quotazione_baudi: 14,
  },
]

export const mockArtistiWithPred = mockArtisti.map((artista) => ({
  ...artista,
  predizione: mockPredizioni.find((p) => p.artista_id === artista.id),
}))

/** Edizione con budget e quotazioni pubblicati. */
export const mockEdizione: Edizione = {
  anno: 2027,
  festival: { inizio: '2027-02-16', fine: '2027-02-20', conduzione: 'Conduzione' },
  numero_artisti: 25,
  budget: 100,
  quotazioni_pubblicate: true,
  squadra: { titolari: 5, riserve: 2, cambi_giornalieri: true, moltiplicatore_capitano: 2 },
  modello: {
    righe_training: 168,
    variabili: ['storico', 'gruppo', 'slancio'],
    validazione: {
      modello: { '2025': 0.61, '2026': 0.38 },
      modello_media: 0.342,
      quotazione: { '2026': 0.23 },
      quotazione_media: 0.106,
    },
  },
  analisi: {
    righe: 168,
    correlazione_modello: 0.342,
    correlazione_scelta_alla_cieca: 0.314,
    tratti: [
      { tratto: 'gruppo o duo', effetto: 0.2, anni_a_favore: 6, anni: 6, p_corretto: 0.2, guadagno: null, nel_modello: true },
      { tratto: 'donna solista', effetto: -0.12, anni_a_favore: 4, anni: 6, p_corretto: 0.95, guadagno: -0.1, nel_modello: false },
    ],
  },
  albo: [
    { anno: 2026, squadre: 4021544, vincitore: 'LDA & Aka 7even', punteggio: 780 },
    { anno: 2025, squadre: 5096123, vincitore: 'Olly', punteggio: 475 },
  ],
}

export const mockEdizioneSenzaPrezzi: Edizione = {
  ...mockEdizione,
  budget: null,
  quotazioni_pubblicate: false,
}
