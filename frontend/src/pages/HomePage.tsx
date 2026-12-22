import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getArtisti } from '@/api'
import BarreTratti from '@/components/BarreTratti'
import Scalinata from '@/components/Scalinata'
import { useEdizione } from '@/hooks/useEdizione'
import type { ArtistaWithPredizione } from '@/types'
import { numero } from '@/utils/formato'

export default function HomePage() {
  const { edizione, errore } = useEdizione()
  const [artisti, setArtisti] = useState<ArtistaWithPredizione[]>([])
  const [erroreArtisti, setErroreArtisti] = useState(false)

  useEffect(() => {
    getArtisti().then(setArtisti).catch(error => {
      console.error('Error loading artisti:', error)
      setErroreArtisti(true)
    })
  }, [])

  if (!edizione || erroreArtisti) {
    return (
      <p className="pagina py-24 text-center">
        {errore || erroreArtisti ? 'Impossibile caricare i dati. Ricarica la pagina tra poco.' : 'Caricamento...'}
      </p>
    )
  }

  const { squadra, budget, albo, analisi } = edizione
  const regole = [
    ['Titolari', String(squadra.titolari), 'Portano i punti di ogni serata'],
    ['Riserve', String(squadra.riserve), squadra.cambi_giornalieri ? 'Puoi scambiarle ogni giorno' : 'Contano solo per gli extra'],
    ['Capitano', `${squadra.moltiplicatore_capitano}x`, 'I suoi punti si moltiplicano'],
    ['Budget', budget ? String(budget) : 'n.d.', budget ? 'Baudi per tutta la squadra' : 'Non ancora pubblicato'],
  ]

  return (
    <>
      <section className="relative overflow-hidden bg-riviera pb-0 pt-8 text-white">
        <div className="pagina relative">
          <div className="lg:absolute lg:left-6 lg:top-0 lg:w-[23rem]">
            <h1 className="text-[2.6rem] sm:text-5xl">La scala dell'Ariston, dal voto più alto in giù</h1>
          </div>
          <div className="mt-5 max-w-md lg:absolute lg:right-6 lg:top-0 lg:mt-1 lg:w-[20rem]">
            <p className="text-lg leading-snug">
              I {edizione.numero_artisti} in gara in ordine di voto. Tocca un artista per vedere da dove viene il suo.
            </p>
            <div className="mt-5 flex flex-wrap gap-3">
              <Link to="/team-builder" className="bottone">Fai la tua squadra</Link>
              <Link to="/cosa-conta" className="bottone-secondario hover:bg-white/15">Cosa conta</Link>
            </div>
          </div>
          <div className="mt-8 lg:mt-0">
            <Scalinata artisti={artisti} />
          </div>
        </div>
      </section>

      <section className="pagina mt-16 grid gap-12 lg:grid-cols-[1fr_1.4fr]">
        <div>
          <h2 className="text-3xl sm:text-4xl">Che cosa fa salire il voto</h2>
          <p className="mt-4 max-w-prose leading-relaxed">
            Abbiamo riletto {analisi.righe} partecipazioni dal {albo[albo.length - 1].anno} al {albo[0].anno}. Tre cose
            aiutano a prevedere il risultato. Genere musicale, età e popolarità no.
          </p>
          <Link to="/cosa-conta" className="mt-5 inline-block font-bold text-blu underline decoration-2 underline-offset-4">
            Tutti i tratti che abbiamo provato
          </Link>
        </div>
        <BarreTratti
          decimali={2}
          barre={analisi.tratti
            .filter(t => t.nel_modello)
            .map(t => ({ nome: maiuscola(t.tratto), valore: t.effetto, evidenza: true }))}
        />
      </section>

      <section className="pagina mt-16">
        <h2 className="text-3xl sm:text-4xl">Come si gioca nel {edizione.anno}</h2>
        <dl className="mt-6 grid grid-cols-2 gap-x-6 gap-y-8 border-t-4 border-blu pt-6 lg:grid-cols-4">
          {regole.map(([nome, valore, nota]) => (
            <div key={nome} className="flex flex-col">
              <dt className="font-bold">{nome}</dt>
              <dd className="font-titolo text-5xl font-extrabold" style={{ fontStretch: '75%' }}>{valore}</dd>
              <dd className="mt-1 text-tenue">{nota}</dd>
            </div>
          ))}
        </dl>
        {squadra.nota && <p className="mt-6 max-w-prose text-sm text-tenue">{squadra.nota}</p>}
      </section>

      <section className="pagina mt-16">
        <h2 className="text-3xl sm:text-4xl">Albo d'oro</h2>
        <table className="mt-6 w-full text-left">
          <thead className="text-sm text-tenue">
            <tr>
              <th className="py-2 pr-4 font-semibold">Anno</th>
              <th className="py-2 pr-4 font-semibold">Vincitore</th>
              <th className="py-2 pr-4 text-right font-semibold">Punti</th>
              <th className="hidden py-2 text-right font-semibold sm:table-cell">Squadre iscritte</th>
            </tr>
          </thead>
          <tbody>
            {albo.map(riga => (
              <tr key={riga.anno} className="border-t border-linea">
                <td className="py-3 pr-4">{riga.anno}</td>
                <td className="py-3 pr-4 font-titolo text-xl font-extrabold" style={{ fontStretch: '88%' }}>{riga.vincitore}</td>
                <td className="py-3 pr-4 text-right font-bold">{riga.punteggio === null ? 'n.d.' : numero(riga.punteggio)}</td>
                <td className="hidden py-3 text-right sm:table-cell">{riga.squadre === null ? 'n.d.' : numero(riga.squadre)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  )
}

const maiuscola = (testo: string) => testo.charAt(0).toUpperCase() + testo.slice(1)
