import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import TeamBuilderPage from '@/pages/TeamBuilderPage'
import * as api from '@/api'
import { mockArtistiWithPred, mockEdizione, mockEdizioneSenzaPrezzi } from '../mockData'

vi.mock('@/api')

const mockGetArtisti = vi.mocked(api.getArtisti)
const mockGetEdizione = vi.mocked(api.getEdizione)
const mockValidateTeam = vi.mocked(api.validateTeam)

const apri = async (state?: unknown) => {
  const vista = render(
    <MemoryRouter initialEntries={[{ pathname: '/team-builder', state }]}>
      <TeamBuilderPage />
    </MemoryRouter>
  )
  await waitFor(() => expect(screen.getByTestId('suggest-button')).toBeEnabled())
  return vista
}

const aggiungi = async (...ids: number[]) => {
  for (const id of ids) await userEvent.click(screen.getByTestId(`available-artista-${id}`))
}

const capitano = (id: number) =>
  userEvent.click(within(screen.getByTestId(`titolare-${id}`)).getByText('Imposta C'))

describe('TeamBuilderPage', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    // 14 baudi a testa: sette artisti costano 98
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: 14 })))
    mockGetEdizione.mockResolvedValue(mockEdizione)
  })

  it('riempie prima i titolari e poi le riserve, aggiornando il budget', async () => {
    await apri()
    expect(screen.getByTestId('budget-used')).toHaveTextContent('0 / 100 Baudi')

    await aggiungi(1, 2, 3, 4, 5)
    expect(screen.getByText('TITOLARI (5/5)')).toBeInTheDocument()
    expect(screen.queryByTestId('riserve-section')).not.toBeInTheDocument()

    await aggiungi(6, 7)
    expect(screen.getByText('RISERVE (2/2)')).toBeInTheDocument()
    expect(screen.getByTestId('budget-used')).toHaveTextContent('98 / 100 Baudi')
    expect(screen.getByTestId('budget-remaining')).toHaveTextContent('2 Baudi')
  })

  it('non lascia superare il budget', async () => {
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: 30 })))
    await apri()
    await aggiungi(1, 2, 3, 4)
    expect(screen.getByTestId('budget-used')).toHaveTextContent('90 / 100 Baudi')
    expect(screen.getByTestId('available-artista-4')).toBeInTheDocument()
  })

  it('invia titolari, riserve e capitano e mostra il punteggio', async () => {
    mockValidateTeam.mockResolvedValue({
      valid: true, message: 'ok', budget_totale: 98, budget_rimanente: 2, punteggio_simulato: 456.8
    })
    await apri()
    await aggiungi(1, 2, 3, 4, 5, 6, 7)
    expect(screen.queryByTestId('validate-button')).not.toBeInTheDocument()

    await capitano(2)
    await userEvent.click(screen.getByTestId('validate-button'))

    expect(mockValidateTeam).toHaveBeenCalledWith({
      titolari_ids: [1, 2, 3, 4, 5], riserve_ids: [6, 7], capitano_id: 2
    })
    expect(await screen.findByText('Squadra Valida!')).toBeInTheDocument()

    // cambiare capitano rende vecchio il risultato
    await capitano(3)
    expect(screen.queryByText('Squadra Valida!')).not.toBeInTheDocument()
    expect(screen.getAllByText('CAPITANO')).toHaveLength(1)
  })

  it('rimuove un artista e svuota la squadra', async () => {
    await apri()
    await aggiungi(1, 2)
    await userEvent.click(screen.getByLabelText('Rimuovi Annalisa'))
    expect(screen.getByText('TITOLARI (1/5)')).toBeInTheDocument()

    await userEvent.click(screen.getByTestId('clear-team-button'))
    expect(screen.queryByTestId('selected-team')).not.toBeInTheDocument()
  })

  it('suggerisce la squadra con il migliore come capitano', async () => {
    await apri()
    await userEvent.click(screen.getByTestId('suggest-button'))
    expect(screen.getByText('La tua squadra (7/7)')).toBeInTheDocument()
    // Annalisa ha la previsione più alta nei dati di prova
    expect(within(screen.getByTestId('titolare-1')).getByText('CAPITANO')).toBeInTheDocument()
  })

  it('senza quotazioni pubblicate lo dice e non controlla il budget', async () => {
    mockGetEdizione.mockResolvedValue(mockEdizioneSenzaPrezzi)
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: null })))
    await apri()
    expect(screen.getByText(/non sono ancora stati pubblicati/)).toBeInTheDocument()
    await aggiungi(1, 2, 3, 4, 5, 6, 7)
    expect(screen.getByText('La tua squadra (7/7)')).toBeInTheDocument()
  })

  it('conserva la squadra tra una visita e l\'altra', async () => {
    const { unmount } = await apri()
    await aggiungi(3)
    await capitano(3)
    unmount()

    await apri({ aggiungi: 5 }) // arrivo da "Aggiungi" nella lista artisti
    expect(within(screen.getByTestId('titolare-3')).getByText('CAPITANO')).toBeInTheDocument()
    expect(screen.getByTestId('titolare-5')).toBeInTheDocument()
  })

  it('mostra un errore se i dati non si caricano', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    mockGetArtisti.mockRejectedValue(new Error('giù'))
    render(<MemoryRouter><TeamBuilderPage /></MemoryRouter>)
    expect(await screen.findByRole('alert')).toHaveTextContent('Impossibile caricare gli artisti')
  })
})
