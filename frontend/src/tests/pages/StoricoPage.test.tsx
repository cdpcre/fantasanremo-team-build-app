import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom'
import StoricoPage from '@/pages/StoricoPage'
import * as api from '@/api'
import type { ArtistaWithStorico } from '@/types'

vi.mock('@/api')

const artista: ArtistaWithStorico = {
  id: 2,
  nome: 'Artista & Amici',
  brano: 'La canzone',
  quotazione: null,
  anno_nascita: 1997,
  debuttante: false,
  image_url: '/artisti/prova.webp',
  genere: 'Pop',
  bio: 'Una biografia.',
  foto: { autore: 'Chi Fotografa', licenza: 'CC BY 3.0', licenza_url: 'https://l.example', fonte: 'https://f.example' },
  predizione: {
    id: 2, artista_id: 2, punteggio_predetto: 349.1, interval_lower: 200, interval_upper: 480, prob_top10: 0.75,
    livello_performer: 'HIGH', voto: 8.8, senza_dati: false,
    motivi: [{ tratto: 'storico', punti: 10.6 }, { tratto: 'gruppo', punti: -11.1 }, { tratto: 'slancio', punti: -3.9 }],
  },
  edizioni_fantasanremo: [{ id: 1, artista_id: 2, anno: 2025, punteggio_finale: 1200, posizione: 7 }],
}

const Arrivo = () => <p>squadra {JSON.stringify(useLocation().state)}</p>

const apri = (dati: Partial<ArtistaWithStorico> = {}) => {
  vi.mocked(api.getArtista).mockResolvedValue({ ...artista, ...dati })
  render(
    <MemoryRouter initialEntries={['/storico/2']}>
      <Routes>
        <Route path="/storico/:artistaId" element={<StoricoPage />} />
        <Route path="/team-builder" element={<Arrivo />} />
      </Routes>
    </MemoryRouter>
  )
  return screen.findByRole('heading', { level: 1 })
}

describe('pagina artista', () => {
  it('spiega il voto, la stima e il passato', async () => {
    expect(await apri()).toHaveTextContent('Artista & Amici')
    expect(screen.getByText('8,8')).toBeInTheDocument()
    expect(screen.getByText('Risultati passati').closest('li')).toHaveTextContent('+11')
    expect(screen.getByText('Solista, non gruppo')).toBeInTheDocument()
    expect(screen.getByText('Slancio in autunno').closest('li')).toHaveTextContent('−4')
    expect(screen.getByText(/Tra 200 e 480 punti/)).toHaveTextContent('75%')
    expect(screen.getByText('7º')).toBeInTheDocument()
    expect(screen.getByText('1997')).toBeInTheDocument()
  })

  it('riporta autore e licenza della foto', async () => {
    await apri()
    expect(screen.getByText('Chi Fotografa')).toHaveAttribute('href', 'https://f.example')
    expect(screen.getByText('CC BY 3.0')).toHaveAttribute('href', 'https://l.example')
  })

  it('senza foto né dati mostra il cartellone e lo dice', async () => {
    await apri({
      image_url: null, foto: null, edizioni_fantasanremo: [],
      predizione: { ...artista.predizione!, senza_dati: true },
    })
    expect(document.querySelector('img')).toBeNull()
    expect(screen.getByText(/voto di partenza di chi debutta/)).toBeInTheDocument()
    expect(screen.getByText(/Nessuna edizione/)).toBeInTheDocument()
  })

  it('senza foto libera carica il riquadro di Spotify solo su clic', async () => {
    await apri({ image_url: null, foto: null, spotify: 'abc' })
    expect(document.querySelector('iframe')).toBeNull()
    await userEvent.click(screen.getByText('Mostra foto e brani'))
    expect(screen.getByTitle('Artista & Amici su Spotify')).toHaveAttribute('src', 'https://open.spotify.com/embed/artist/abc')
  })

  it('porta l\'artista nella squadra', async () => {
    await apri()
    await userEvent.click(screen.getByText('Aggiungi alla squadra'))
    expect(screen.getByText('squadra {"aggiungi":2}')).toBeInTheDocument()
  })

  it('segnala un artista che non esiste', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    vi.mocked(api.getArtista).mockRejectedValue(new Error('404'))
    render(<MemoryRouter><StoricoPage /></MemoryRouter>)
    expect(await screen.findByRole('alert')).toHaveTextContent('Artista non trovato')
  })
})
