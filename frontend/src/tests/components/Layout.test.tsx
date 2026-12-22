import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import Layout from '@/components/Layout'
import { ThemeProvider } from '@/contexts/ThemeContext'
import * as api from '@/api'
import { mockEdizione } from '../mockData'

vi.mock('@/api')

const apri = (percorso = '/') =>
  render(
    <MemoryRouter initialEntries={[percorso]}>
      <ThemeProvider><Layout><p>Contenuto</p></Layout></ThemeProvider>
    </MemoryRouter>
  )

describe('Layout', () => {
  beforeEach(() => {
    localStorage.clear()
    vi.mocked(api.getEdizione).mockResolvedValue(mockEdizione)
  })

  it('mostra contenuto, anno e date del Festival', async () => {
    apri()
    expect(screen.getByText('Contenuto')).toBeInTheDocument()
    expect(await screen.findByText('FantaSanremo 2027')).toHaveAttribute('href', '/')
    expect(screen.getByText(/dal 16 al 20 febbraio 2027/)).toBeInTheDocument()
  })

  it('segna la pagina corrente nel menu', () => {
    apri('/artisti')
    const menu = within(screen.getByRole('navigation', { name: 'Principale' }))
    expect(menu.getByText('Artisti')).toHaveAttribute('aria-current', 'page')
    expect(menu.getByText('La tua squadra')).not.toHaveAttribute('aria-current')
  })

  it('non si blocca cambiando pagina', async () => {
    apri()
    await userEvent.click(screen.getByText('Artisti'))
    expect(screen.getByText('Artisti')).toHaveAttribute('aria-current', 'page')
    expect(screen.getByText('Contenuto')).toBeInTheDocument()
  })

  it('cambia tema e lo ricorda', async () => {
    apri()
    await userEvent.click(screen.getByLabelText('Passa al tema scuro'))
    expect(document.documentElement).toHaveClass('dark')
    expect(localStorage.getItem('theme')).toBe('dark')
  })
})
