import { expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import CosaContaPage from '@/pages/CosaContaPage'
import * as api from '@/api'
import { mockEdizione } from '../mockData'

vi.mock('@/api')

it('mostra i tratti con il segno e dichiara anche la stima prudente', async () => {
  vi.mocked(api.getEdizione).mockResolvedValue(mockEdizione)
  render(<CosaContaPage />)
  expect((await screen.findByText('Gruppo o duo')).closest('li')).toHaveTextContent('+0,20')
  expect(screen.getByText('Donna solista').closest('li')).toHaveTextContent('−0,12')
  expect(screen.getByText(/la stima prudente è/)).toHaveTextContent('0,31')
  // il prezzo 2025 manca: non va mostrato come zero
  expect(screen.getByText('Il prezzo').closest('tr')).toHaveTextContent('Il prezzon.d.+0,23')
})
