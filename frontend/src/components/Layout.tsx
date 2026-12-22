import { useEffect } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { Moon, Sun } from 'lucide-react'
import { useTheme } from '@/contexts/ThemeContext'
import { useEdizione } from '@/hooks/useEdizione'
import { dateFestival } from '@/utils/dateFestival'

const voci = [
  { a: '/artisti', nome: 'Artisti' },
  { a: '/team-builder', nome: 'La tua squadra' },
  { a: '/cosa-conta', nome: 'Cosa conta' },
]

export default function Layout({ children }: { children: React.ReactNode }) {
  const { edizione } = useEdizione()
  const { theme, toggleTheme } = useTheme()
  const { pathname } = useLocation()

  useEffect(() => {
    // graffe necessarie: in Chrome recente scrollTo restituisce una Promise, che React userebbe come pulizia
    window.scrollTo(0, 0)
  }, [pathname])

  return (
    <div className="flex min-h-screen flex-col">
      <a href="#contenuto" className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:bg-mimosa focus:p-3 focus:text-notte">
        Vai al contenuto
      </a>
      <header className="bg-riviera text-white">
        <div className="pagina flex flex-wrap items-center gap-x-8 gap-y-1 py-3">
          <Link to="/" className="mr-auto font-titolo text-xl font-black" style={{ fontStretch: '120%' }}>
            FantaSanremo {edizione?.anno}
          </Link>
          <nav aria-label="Principale" className="order-last flex w-full gap-6 sm:order-none sm:w-auto">
            {voci.map(({ a, nome }) => (
              <NavLink
                key={a}
                to={a}
                className={({ isActive }) =>
                  `whitespace-nowrap border-b-4 py-2 font-semibold transition-colors ${isActive ? 'border-mimosa' : 'border-transparent hover:border-white/40'}`
                }
              >
                {nome}
              </NavLink>
            ))}
          </nav>
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? 'Passa al tema chiaro' : 'Passa al tema scuro'}
            className="grid h-11 w-11 place-items-center rounded-full hover:bg-white/15"
          >
            {theme === 'dark' ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
          </button>
        </div>
      </header>

      <main id="contenuto" className="flex-1">{children}</main>

      <footer className="mt-20 border-t border-linea py-8 text-sm text-tenue">
        <div className="pagina grid gap-2 sm:grid-cols-2 sm:gap-10">
          <p className="max-w-prose">
            {edizione && <>Il Festival va in onda dal {dateFestival(edizione.festival.inizio, edizione.festival.fine).replace('-', ' al ')}. </>}
            I voti sono stime fatte su dati pubblici, non pronostici ufficiali. Sito indipendente, non collegato a
            FantaSanremo o Rai.
          </p>
          <p className="max-w-prose">
            Foto da Wikimedia Commons, ritagliate: autore e licenza sono nella pagina di ogni artista. Chi non ha una
            foto con licenza libera ha un cartellone con il nome.
          </p>
        </div>
      </footer>
    </div>
  )
}
