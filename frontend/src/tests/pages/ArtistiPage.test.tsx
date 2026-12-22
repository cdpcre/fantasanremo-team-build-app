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
const cerca = (testo: string) => userEvent.type(screen.getByPlaceholderText('Cerca artista o brano'), testo)

describe('ArtistiPage', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred)
    mockGetEdizione.mockResolvedValue(mockEdizione)
  })

  it('ordina per voto e porta alla pagina dell\'artista', async () => {
    apri()
    await screen.findByText('17 Baudi')
    expect(screen.getByRole('heading', { name: 'Artisti 2027' })).toBeInTheDocument()
    expect(screen.getAllByRole('link').map(a => a.getAttribute('href')).slice(0, 2)).toEqual(['/storico/1', '/storico/2'])
    await userEvent.selectOptions(screen.getByLabelText('Ordina per'), 'nome')
    expect(screen.getAllByRole('link')[0]).toHaveAttribute('href', '/storico/2') // Achille Lauro
  })

  it('cerca per nome senza distinguere le maiuscole', async () => {
    apri()
    await screen.findByText('17 Baudi')
    await cerca('ANNALISA')
    expect(screen.getAllByRole('link')).toHaveLength(1)
    await cerca('xyz')
    expect(screen.getByText(/Nessun artista trovato/)).toBeInTheDocument()
  })

  it('filtra debuttanti e prezzo senza richiamare la API', async () => {
    apri()
    await screen.findByText('17 Baudi')
    await userEvent.selectOptions(await screen.findByLabelText('Prezzo massimo'), '12')
    expect(screen.getAllByRole('link')).toHaveLength(2) // Nuovo Artista 10, Lorenzo Fragola 12
    await userEvent.click(screen.getByText('Debuttanti'))
    expect(screen.getAllByRole('link')).toHaveLength(1)
    expect(api.getArtisti).toHaveBeenCalledTimes(1)
  })

  it('senza quotazioni nasconde prezzi e filtri', async () => {
    mockGetEdizione.mockResolvedValue(mockEdizioneSenzaPrezzi)
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: null })))
    apri()
    expect(await screen.findByText(/Quotazioni non ancora pubblicate/)).toBeInTheDocument()
    expect(screen.queryByLabelText('Prezzo massimo')).not.toBeInTheDocument()
    expect(screen.queryByText(/Baudi/)).not.toBeInTheDocument()
  })

  it('distingue un errore di caricamento da una lista vuota', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    mockGetArtisti.mockRejectedValue(new Error('giù'))
    apri()
    expect(await screen.findByText(/Impossibile caricare gli artisti/)).toBeInTheDocument()
  })
})
