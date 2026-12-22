import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import type { ArtistaWithPredizione } from '@/types'
import { numero, perVoto } from '@/utils/formato'
import { gradini } from '@/utils/gradini'
import Ritratto from './Ritratto'
import Voto from './Voto'

const LARGA = [1, 3, 5, 7, 9]
const STRETTA = [1, 2, 3, 3, 4, 4, 4, 4]
const pietra = ['bg-[#5B7CFF]', 'bg-[#4A6CF5]', 'bg-[#3B5DEB]', 'bg-[#2D50E2]', 'bg-[#2045DB]']

function useSchermoLargo(): boolean {
  const media = typeof window.matchMedia === 'function' ? window.matchMedia('(min-width: 1024px)') : null
  const [largo, setLargo] = useState(media?.matches ?? true)
  useEffect(() => {
    const aggiorna = () => setLargo(media?.matches ?? true)
    media?.addEventListener('change', aggiorna)
    return () => media?.removeEventListener('change', aggiorna)
    // una sola sottoscrizione: la media query non cambia
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  return largo
}

/** La scala dell'Ariston: in cima il voto più alto, poi si scende. */
export default function Scalinata({ artisti }: { artisti: ArtistaWithPredizione[] }) {
  const misure = useSchermoLargo() ? LARGA : STRETTA
  const colonne = misure[misure.length - 1]
  const righe = gradini([...artisti].sort(perVoto), misure)

  return (
    <ol className="[container-type:inline-size]">
      {righe.map((riga, n) => (
        <li
          key={n}
          className="gradino mx-auto"
          style={{ '--n': n, width: `${(Math.max(riga.length, misure[Math.min(n, misure.length - 1)]) / colonne) * 100}%` } as React.CSSProperties}
        >
          <ol className="flex justify-center px-1 sm:px-2">
            {riga.map(artista => (
              <li key={artista.id} className="min-w-0 flex-1" style={{ maxWidth: `${100 / colonne}cqw` }}>
                <Link
                  to={`/storico/${artista.id}`}
                  aria-label={`${artista.nome}, voto ${numero(artista.predizione?.voto ?? 0, 1)}`}
                  className="group block px-1 pt-3 sm:px-1.5">
                  <span className="relative block">
                    <Ritratto artista={artista} piccolo className="rounded-t-full" />
                    <span className="absolute -bottom-2 right-0">
                      <Voto valore={artista.predizione?.voto} misura="sm" />
                    </span>
                  </span>
                </Link>
              </li>
            ))}
          </ol>
          {/* i nomi stanno sull'alzata del gradino, come una targa: cliccabili, ma da tastiera basta il link sopra */}
          <div aria-hidden="true" className={`flex justify-center border-t-4 border-mimosa px-1 sm:px-2 ${pietra[Math.min(n, pietra.length - 1)]}`}>
            {riga.map(artista => (
              <Link
                key={artista.id}
                to={`/storico/${artista.id}`}
                tabIndex={-1}
                className="grid min-h-11 min-w-0 flex-1 place-items-center px-0.5 text-center text-xs font-bold leading-tight text-white sm:text-[0.8rem]"
                style={{ maxWidth: `${100 / colonne}cqw` }}
              >
                {artista.nome}
              </Link>
            ))}
          </div>
        </li>
      ))}
    </ol>
  )
}
