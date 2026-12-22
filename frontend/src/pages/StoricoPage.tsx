import { useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { getArtista } from '@/api'
import BarreTratti from '@/components/BarreTratti'
import FotoSpotify from '@/components/FotoSpotify'
import Ritratto from '@/components/Ritratto'
import Voto from '@/components/Voto'
import type { ArtistaWithStorico, EdizioneFantaSanremo, Predizione } from '@/types'
import { numero } from '@/utils/formato'

const nomiTratti: Record<string, string> = {
  storico: 'Risultati passati',
  gruppo: 'Gruppo o duo',
  slancio: 'Slancio in autunno',
}

// a un solista il tratto "gruppo" toglie punti: detto cosi' si capisce perché
const nomeTratto = (tratto: string, punti: number) =>
  tratto === 'gruppo' && punti < 0 ? 'Solista, non gruppo' : (nomiTratti[tratto] ?? tratto)

export default function StoricoPage() {
  const { artistaId } = useParams()
  const naviga = useNavigate()
  const [artista, setArtista] = useState<ArtistaWithStorico | null>(null)
  const [errore, setErrore] = useState(false)

  useEffect(() => {
    let montato = true
    setArtista(null)
    setErrore(false)
    getArtista(Number(artistaId))
      .then(dati => montato && setArtista(dati))
      .catch(error => {
        console.error('Error loading artista:', error)
        if (montato) setErrore(true)
      })
    return () => {
      montato = false
    }
  }, [artistaId])

  if (!artista) {
    return (
      <div className="pagina py-24 text-center">
        <p role={errore ? 'alert' : undefined}>{errore ? 'Artista non trovato.' : 'Caricamento...'}</p>
        {errore && <Link to="/artisti" className="bottone mt-6">Vedi tutti gli artisti</Link>}
      </div>
    )
  }

  const { predizione, foto } = artista
  const dati = [
    ['Genere', artista.genere],
    ['Anno di nascita', artista.anno_nascita],
    ['In gara', artista.debuttante ? 'Per la prima volta' : 'Con esperienza a Sanremo'],
    ['Prezzo', artista.quotazione === null ? null : `${artista.quotazione} Baudi`],
  ].filter(([, valore]) => valore)

  return (
    <article>
      <header className="bg-riviera text-white">
        <div className="pagina grid gap-x-12 gap-y-6 pt-8 sm:grid-cols-[minmax(0,19rem)_1fr]">
          <figure className="order-last mx-auto w-full max-w-[19rem] self-end sm:order-none">
            <Ritratto artista={artista} className="rounded-t-full" />
          </figure>
          <div className="self-center pb-2 sm:pb-10">
            <h1 className="break-words text-5xl sm:text-6xl lg:text-7xl">{artista.nome}</h1>
            {artista.brano && <p className="mt-3 text-2xl">«{artista.brano}»</p>}
            <div className="mt-6 flex items-center gap-5">
              <Voto valore={predizione?.voto} misura="lg" />
              <button type="button" className="bottone-secondario hover:bg-white/15" onClick={() => naviga('/team-builder', { state: { aggiungi: artista.id } })}>
                Aggiungi alla squadra
              </button>
            </div>
          </div>
        </div>
      </header>
      <div className="border-t-4 border-mimosa">
        <div className="pagina grid gap-x-12 gap-y-12 pt-8 sm:grid-cols-[minmax(0,19rem)_1fr]">
          <div>
            {foto && (
              <p className="text-sm text-tenue">
                Foto: <a href={foto.fonte} className="underline">{foto.autore}</a>,{' '}
                <a href={foto.licenza_url} className="underline">{foto.licenza}</a>, ritagliata
              </p>
            )}
            {!foto && artista.spotify && <FotoSpotify key={artista.id} id={artista.spotify} nome={artista.nome} />}
            {artista.bio && <p className="mt-4 text-lg leading-relaxed">{artista.bio}</p>}
            <dl className="mt-6 space-y-3">
              {dati.map(([nome, valore]) => (
                <div key={nome}>
                  <dt className="text-sm text-tenue">{nome}</dt>
                  <dd className="font-bold">{valore}</dd>
                </div>
              ))}
            </dl>
          </div>
          <div className="space-y-14">
            {predizione && <Stima predizione={predizione} />}
            <Passato edizioni={artista.edizioni_fantasanremo} />
          </div>
        </div>
      </div>
    </article>
  )
}

function Stima({ predizione }: { predizione: Predizione }) {
  const { punteggio_predetto: punti, interval_lower: da, interval_upper: a, prob_top10: top10, motivi } = predizione
  return (
    <>
      {!!motivi?.length && (
        <section>
          <h2 className="text-3xl">Da dove viene il voto</h2>
          <p className="mb-5 mt-3 max-w-prose leading-relaxed">
            {predizione.senza_dati
              ? 'Non ha edizioni passate e online i dati sono troppo pochi per misurare lo slancio: è il voto di partenza di chi debutta, non un giudizio.'
              : 'Punti che ogni tratto aggiunge o toglie rispetto alla media del cast.'}
          </p>
          <BarreTratti barre={motivi.map(m => ({ nome: nomeTratto(m.tratto, m.punti), valore: m.punti, evidenza: true }))} />
        </section>
      )}
      <section>
        <h2 className="text-3xl">Punti stimati</h2>
        <p className="mt-3 font-titolo text-6xl font-extrabold" style={{ fontStretch: '75%' }}>{numero(punti)}</p>
        {da != null && a != null && (
          <>
            <div aria-hidden="true" className="relative mt-4 h-3 rounded-full bg-linea">
              <span className="absolute inset-y-0 rounded-full bg-blu" style={{ left: `${da / 6}%`, width: `${(Math.min(a, 600) - da) / 6}%` }} />
              <span className="absolute -inset-y-1 w-1.5 rounded-full bg-mimosa ring-2 ring-fondo" style={{ left: `${punti / 6}%` }} />
            </div>
            <div aria-hidden="true" className="mt-1 flex justify-between text-sm text-tenue"><span>0</span><span>600</span></div>
          </>
        )}
        <p className="mt-3 max-w-prose leading-relaxed">
          {da != null && a != null && <>Tra {numero(da)} e {numero(a)} punti: nelle edizioni passate una fascia così larga ha contenuto il risultato vero circa otto volte su dieci. </>}
          {top10 != null && <>Probabilità di arrivare nei primi dieci: {numero(top10 * 100)}%.</>}
        </p>
      </section>
    </>
  )
}

function Passato({ edizioni }: { edizioni: EdizioneFantaSanremo[] }) {
  const massimo = Math.max(...edizioni.map(e => e.punteggio_finale ?? 0), 1)
  return (
    <section>
      <h2 className="text-3xl">Edizioni passate</h2>
      {edizioni.length === 0 ? (
        <p className="mt-3">Nessuna edizione tra il 2021 e il 2026.</p>
      ) : (
        <ol className="mt-5 space-y-3">
          {[...edizioni].sort((x, y) => y.anno - x.anno).map(e => (
            <li key={e.id} className="grid grid-cols-[3.5rem_4rem_1fr] items-center gap-3">
              <span className="font-bold">{e.anno}</span>
              <span className="font-titolo text-2xl font-extrabold" style={{ fontStretch: '75%' }}>{e.posizione ? `${e.posizione}º` : 'n.d.'}</span>
              <span className="flex items-center gap-3">
                {e.punteggio_finale != null && (
                  <>
                    <span aria-hidden="true" className="h-3 rounded-r bg-blu" style={{ width: `${Math.max(0, e.punteggio_finale / massimo) * 65}%` }} />
                    <span className="whitespace-nowrap">{numero(e.punteggio_finale)} punti</span>
                  </>
                )}
              </span>
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
