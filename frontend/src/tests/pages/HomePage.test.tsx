import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import HomePage from '@/pages/HomePage'
import * as api from '@/api'
import { gradini } from '@/utils/gradini'
import { mockArtistiWithPred, mockEdizione, mockEdizioneSenzaPrezzi } from '../mockData'

vi.mock('@/api')

const apri = async () => {
  render(<MemoryRouter><HomePage /></MemoryRouter>)
  await screen.findByRole('heading', { level: 1 })
  await screen.findByText('Annalisa')
}

describe('HomePage', () => {
  beforeEach(() => {
    vi.mocked(api.getEdizione).mockResolvedValue(mockEdizione)
    vi.mocked(api.getArtisti).mockResolvedValue(mockArtistiWithPred)
  })

  it('mette sulla scala tutti gli artisti, dal punteggio più alto', async () => {
    await apri()
    const link = screen.getAllByRole('link').filter(a => a.getAttribute('href')?.startsWith('/storico/'))
    expect(link).toHaveLength(mockArtistiWithPred.length)
    expect(link[0]).toHaveAttribute('href', '/storico/1')
    expect(link[1]).toHaveAttribute('href', '/storico/2')
  })

  it('anche il nome sul gradino porta alla pagina', async () => {
    await apri()
    expect(screen.getByText('Annalisa').closest('a')?.getAttribute('href')).toMatch(/^\/storico\//)
  })

  it('25 artisti riempiono esattamente cinque gradini', () => {
    const venticinque = Array.from({ length: 25 }, (_, i) => i)
    expect(gradini(venticinque, [1, 3, 5, 7, 9]).map(r => r.length)).toEqual([1, 3, 5, 7, 9])
    expect(gradini([...venticinque, 25], [1, 3, 5, 7, 9]).flat()).toHaveLength(26)
  })

  it('mostra regole e albo d\'oro', async () => {
    await apri()
    expect(screen.getByText('Baudi per tutta la squadra')).toBeInTheDocument()
    const riga = within(screen.getByText('LDA & Aka 7even').closest('tr')!)
    expect(riga.getByText('780')).toBeInTheDocument()
    expect(riga.getByText('4.021.544')).toBeInTheDocument()
  })

  it('segnala il budget non ancora pubblicato', async () => {
    vi.mocked(api.getEdizione).mockResolvedValue(mockEdizioneSenzaPrezzi)
    await apri()
    expect(screen.getByText('Non ancora pubblicato')).toBeInTheDocument()
  })

  it('avvisa se i dati non si caricano', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.mocked(api.getEdizione).mockRejectedValue(new Error('giù'))
    render(<MemoryRouter><HomePage /></MemoryRouter>)
    expect(await screen.findByText(/Impossibile caricare/)).toBeInTheDocument()
  })
})
