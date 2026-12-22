import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import ArtistiPage from '@/pages/ArtistiPage'
import * as api from '@/api'
import { mockArtistiWithPred, mockEdizione, mockEdizioneSenzaPrezzi } from '../mockData'

vi.mock('@/api')

const mockGetArtisti = vi.mocked(api.getArtisti)
const mockGetEdizione = vi.mocked(api.getEdizione)

const apri = () => render(<MemoryRouter><ArtistiPage /></MemoryRouter>)
const cerca = (testo: string) => userEvent.type(screen.getByPlaceholderText('Cerca artista per nome...'), testo)

describe('ArtistiPage', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred)
    mockGetEdizione.mockResolvedValue(mockEdizione)
  })

  it('mostra anno, artisti, quotazioni e previsioni', async () => {
    apri()
    expect(await screen.findByText('Annalisa')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Artisti 2027' })).toBeInTheDocument()
    expect(screen.getByText(`${mockArtistiWithPred.length} artisti`)).toBeInTheDocument()
    expect(screen.getByText('17')).toBeInTheDocument()
    expect(screen.getByText('86')).toBeInTheDocument() // 85.5 arrotondato
    expect(screen.getByText('Alto')).toBeInTheDocument()
    expect(screen.getAllByText('Medio').length).toBeGreaterThan(0)
    expect(screen.getAllByText('Basso').length).toBeGreaterThan(0)
    expect(screen.getByText('DEBUT')).toBeInTheDocument()
    expect(screen.getByText('Annalisa').closest('a')).toHaveAttribute('href', '/storico/1')
  })

  it('cerca per nome senza distinguere le maiuscole', async () => {
    apri()
    await screen.findByText('Annalisa')
    await cerca('annalisa')
    expect(screen.getByText('1 artisti')).toBeInTheDocument()
    expect(screen.queryByText('Achille Lauro')).not.toBeInTheDocument()
    await cerca('xyz')
    expect(screen.getByText('Nessun artista trovato')).toBeInTheDocument()
  })

  it('filtra per prezzo senza richiamare la API', async () => {
    apri()
    await screen.findByText('Annalisa')
    await userEvent.click(screen.getByText('Filtri'))
    await userEvent.selectOptions(screen.getByLabelText('Prezzo minimo'), '16')
    await userEvent.selectOptions(screen.getByLabelText('Prezzo massimo'), '17')
    expect(screen.getByText('2 artisti')).toBeInTheDocument() // Annalisa 17, Achille Lauro 16
    expect(mockGetArtisti).toHaveBeenCalledTimes(1)
  })

  it('senza quotazioni nasconde prezzi e filtri', async () => {
    mockGetEdizione.mockResolvedValue(mockEdizioneSenzaPrezzi)
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: null })))
    apri()
    await screen.findByText('Annalisa')
    expect(screen.getByText(/Quotazioni non ancora pubblicate/)).toBeInTheDocument()
    await userEvent.click(screen.getByText('Filtri'))
    expect(screen.queryByLabelText('Prezzo minimo')).not.toBeInTheDocument()
    expect(screen.queryByText('Prezzo crescente')).not.toBeInTheDocument()
  })

  it('distingue un errore di caricamento da una lista vuota', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    mockGetArtisti.mockRejectedValue(new Error('giù'))
    apri()
    expect(await screen.findByText('Impossibile caricare gli artisti')).toBeInTheDocument()
  })
})
