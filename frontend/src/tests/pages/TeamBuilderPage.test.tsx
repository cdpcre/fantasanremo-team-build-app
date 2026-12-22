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

const apri = async (state?: unknown) => {
  const vista = render(
    <MemoryRouter initialEntries={[{ pathname: '/team-builder', state }]}>
      <TeamBuilderPage />
    </MemoryRouter>
  )
  await waitFor(() => expect(screen.getByTestId('suggest-button')).toBeEnabled())
  return vista
}

const nome = (id: number) => mockArtistiWithPred.find(a => a.id === id)!.nome

const aggiungi = async (...ids: number[]) => {
  for (const id of ids) await userEvent.click(screen.getByLabelText(`Aggiungi ${nome(id)}`))
}

const capitano = (id: number) =>
  userEvent.click(within(screen.getByTestId(`titolare-${id}`)).getByText('Capitano'))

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
    expect(screen.getByTestId('budget-remaining')).toHaveTextContent('100 su 100')
    await aggiungi(1, 2, 3, 4, 5)
    expect(screen.getByRole('heading', { name: 'Titolari 5/5' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Riserve 0/2' })).toBeInTheDocument()
    await aggiungi(6, 7)
    expect(screen.getByRole('heading', { name: 'Riserve 2/2' })).toBeInTheDocument()
    expect(screen.getByTestId('budget-remaining')).toHaveTextContent('2 su 100')
  })

  it('non lascia superare il budget', async () => {
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: 30 })))
    await apri()
    await aggiungi(1, 2, 3)
    expect(screen.getByLabelText('Aggiungi Nuovo Artista')).toBeDisabled()
    expect(screen.getByTestId('budget-remaining')).toHaveTextContent('10 su 100')
  })

  it('conta i titolari, con il capitano doppio, e non le riserve', async () => {
    await apri()
    await aggiungi(1, 2, 3, 4, 5)
    expect(screen.getByTestId('punti')).toHaveTextContent('328') // 85,5 + 72,3 + 65,8 + 45,2 + 58,9
    expect(screen.getByText(/Manca il capitano/)).toBeInTheDocument()
    await capitano(2)
    expect(screen.getByTestId('punti')).toHaveTextContent('400')
    await aggiungi(6, 7)
    expect(screen.getByTestId('punti')).toHaveTextContent('400')
    expect(screen.getByText(/Squadra completa/)).toBeInTheDocument()
  })

  it('rimuove un artista e svuota la squadra', async () => {
    await apri()
    await aggiungi(1, 2)
    await userEvent.click(screen.getByLabelText('Rimuovi Annalisa'))
    expect(screen.getByRole('heading', { name: 'Titolari 1/5' })).toBeInTheDocument()
    await userEvent.click(screen.getByTestId('clear-team-button'))
    expect(screen.getByRole('heading', { name: 'Titolari 0/5' })).toBeInTheDocument()
  })

  it('suggerisce la squadra con il migliore come capitano', async () => {
    await apri()
    await userEvent.click(screen.getByTestId('suggest-button'))
    expect(screen.getByText(/Squadra completa/)).toBeInTheDocument()
    // Annalisa ha la previsione più alta nei dati di prova
    expect(within(screen.getByTestId('titolare-1')).getByText('Capitano')).toHaveAttribute('aria-pressed', 'true')
  })

  it('senza quotazioni pubblicate lo dice e non controlla il budget', async () => {
    mockGetEdizione.mockResolvedValue(mockEdizioneSenzaPrezzi)
    mockGetArtisti.mockResolvedValue(mockArtistiWithPred.map(a => ({ ...a, quotazione: null })))
    await apri()
    expect(screen.getByText(/non sono ancora stati pubblicati/)).toBeInTheDocument()
    await aggiungi(1, 2, 3, 4, 5, 6, 7)
    expect(screen.getByRole('heading', { name: 'Riserve 2/2' })).toBeInTheDocument()
  })

  it('conserva la squadra tra una visita e l\'altra', async () => {
    const { unmount } = await apri()
    await aggiungi(3)
    await capitano(3)
    unmount()

    await apri({ aggiungi: 5 }) // arrivo da "Aggiungi" nella pagina di un artista
    expect(within(screen.getByTestId('titolare-3')).getByText('Capitano')).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByTestId('titolare-5')).toBeInTheDocument()
  })

  it('mostra un errore se i dati non si caricano', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    mockGetArtisti.mockRejectedValue(new Error('giù'))
    render(<MemoryRouter><TeamBuilderPage /></MemoryRouter>)
    expect(await screen.findByRole('alert')).toHaveTextContent('Impossibile caricare gli artisti')
  })
})
