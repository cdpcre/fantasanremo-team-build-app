import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import HomePage from '@/pages/HomePage'
import * as api from '@/api'
import { mockEdizione, mockEdizioneSenzaPrezzi } from '../mockData'

vi.mock('@/api')

const mockGetEdizione = vi.mocked(api.getEdizione)

const apri = async () => {
  render(<MemoryRouter><HomePage /></MemoryRouter>)
  await screen.findByText('Edizione 2027')
}

describe('HomePage', () => {
  beforeEach(() => {
    mockGetEdizione.mockResolvedValue(mockEdizione)
  })

  it('mostra i dati dell\'edizione', async () => {
    await apri()
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('Team Builder 2027!')
    expect(screen.getByText('25')).toBeInTheDocument()
    expect(screen.getByText('100')).toBeInTheDocument()
    expect(screen.getByText('16-20')).toBeInTheDocument()
    expect(screen.getByText('febbraio 2027')).toBeInTheDocument()
    expect(screen.getByText('Regolamento 2027')).toBeInTheDocument()
  })

  it('segnala il budget non ancora pubblicato', async () => {
    mockGetEdizione.mockResolvedValue(mockEdizioneSenzaPrezzi)
    await apri()
    expect(screen.getByText('n.d.')).toBeInTheDocument()
    expect(screen.getByText('Non ancora pubblicato')).toBeInTheDocument()
  })

  it('mostra l\'albo d\'oro con un solo record', async () => {
    await apri()
    expect(screen.getByText('LDA & Aka 7even').closest('tr')).toHaveTextContent('Record780')
    expect(screen.getByText('4.021.544')).toBeInTheDocument()
    expect(screen.getAllByText('Record')).toHaveLength(1)
  })

  it('dichiara quanto valgono le previsioni', async () => {
    await apri()
    expect(screen.getByText('168')).toBeInTheDocument()
    expect(screen.getByText(/correlazione con la classifica reale è 0,21/)).toBeInTheDocument()
  })

  it('collega artisti e team builder', async () => {
    await apri()
    expect(screen.getByText('Lista Artisti').closest('a')).toHaveAttribute('href', '/artisti')
    expect(screen.getByText('Team Builder').closest('a')).toHaveAttribute('href', '/team-builder')
  })

  it('avvisa se i dati non si caricano', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    mockGetEdizione.mockRejectedValue(new Error('giù'))
    render(<MemoryRouter><HomePage /></MemoryRouter>)
    expect(await screen.findByText(/Impossibile caricare/)).toBeInTheDocument()
  })
})
