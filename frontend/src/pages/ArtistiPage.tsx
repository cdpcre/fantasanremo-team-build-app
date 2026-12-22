import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { getArtisti } from '@/api'
import Ritratto from '@/components/Ritratto'
import Voto from '@/components/Voto'
import { useEdizione } from '@/hooks/useEdizione'
import type { ArtistaWithPredizione } from '@/types'
import { perVoto } from '@/utils/formato'

type Gruppo = 'tutti' | 'esperti' | 'debuttanti' | 'gruppi'

const filtri: Record<Gruppo, { nome: string; tiene: (a: ArtistaWithPredizione) => boolean }> = {
  tutti: { nome: 'Tutti', tiene: () => true },
  esperti: { nome: 'Già in gara', tiene: a => !a.debuttante },
  debuttanti: { nome: 'Debuttanti', tiene: a => a.debuttante },
  gruppi: { nome: 'Gruppi e duo', tiene: a => a.profilo === 'Gruppo / duo' },
}

export default function ArtistiPage() {
  const { edizione } = useEdizione()
  const [artisti, setArtisti] = useState<ArtistaWithPredizione[] | null>(null)
  const [errore, setErrore] = useState(false)
  const [testo, setTesto] = useState('')
  const [gruppo, setGruppo] = useState<Gruppo>('tutti')
  const [ordine, setOrdine] = useState('voto')
  const [prezzoMassimo, setPrezzoMassimo] = useState('')

  useEffect(() => {
    getArtisti().then(setArtisti).catch(error => {
      console.error('Error loading artisti:', error)
      setErrore(true)
    })
  }, [])

  const conPrezzi = !!edizione?.quotazioni_pubblicate
  const visibili = useMemo(() => {
    const cercato = testo.trim().toLocaleLowerCase('it')
    return (artisti ?? [])
      .filter(filtri[gruppo].tiene)
      .filter(a => `${a.nome} ${a.brano ?? ''}`.toLocaleLowerCase('it').includes(cercato))
      .filter(a => !prezzoMassimo || (a.quotazione ?? 0) <= Number(prezzoMassimo))
      .sort((a, b) =>
        ordine === 'nome' ? a.nome.localeCompare(b.nome, 'it')
        : ordine === 'prezzo' ? (a.quotazione ?? 0) - (b.quotazione ?? 0)
        : perVoto(a, b)
      )
  }, [artisti, testo, gruppo, ordine, prezzoMassimo])

  const prezzi = [...new Set((artisti ?? []).flatMap(a => a.quotazione ?? []))].sort((a, b) => a - b)

  return (
    <div className="pagina pt-10">
      <h1 className="text-5xl sm:text-6xl">Artisti {edizione?.anno}</h1>
      {edizione && !conPrezzi && (
        <p className="mt-3 max-w-prose text-tenue">Quotazioni non ancora pubblicate: per ora si ordina per voto o per nome.</p>
      )}

      <div className="mt-8 flex flex-wrap items-center gap-3">
        <input
          type="search"
          value={testo}
          onChange={e => setTesto(e.target.value)}
          placeholder="Cerca artista o brano"
          aria-label="Cerca artista o brano"
          className="campo w-full sm:w-64"
        />
        <div role="group" aria-label="Mostra" className="flex flex-wrap gap-2">
          {(Object.keys(filtri) as Gruppo[]).map(chiave => (
            <button
              key={chiave}
              type="button"
              aria-pressed={gruppo === chiave}
              onClick={() => setGruppo(chiave)}
              className={`rounded-full border-2 px-4 py-2 font-semibold transition-colors ${gruppo === chiave ? 'border-blu bg-blu text-white dark:text-notte' : 'border-linea hover:border-blu'}`}
            >
              {filtri[chiave].nome}
            </button>
          ))}
        </div>
        <label className="flex items-center gap-2 sm:ml-auto">
          Ordina per
          <select value={ordine} onChange={e => setOrdine(e.target.value)} className="campo">
            <option value="voto">voto</option>
            <option value="nome">nome</option>
            {conPrezzi && <option value="prezzo">prezzo</option>}
          </select>
        </label>
        {conPrezzi && (
          <label className="flex items-center gap-2">
            Prezzo massimo
            <select value={prezzoMassimo} onChange={e => setPrezzoMassimo(e.target.value)} className="campo">
              <option value="">qualsiasi</option>
              {prezzi.map(p => <option key={p} value={p}>{p}</option>)}
            </select>
          </label>
        )}
      </div>

      {errore ? (
        <p role="alert" className="py-20 text-center font-bold">Impossibile caricare gli artisti. Ricarica la pagina tra poco.</p>
      ) : !artisti ? (
        <p className="py-20 text-center">Caricamento...</p>
      ) : visibili.length === 0 ? (
        <p className="py-20 text-center">Nessun artista trovato. Prova con un altro nome o togli i filtri.</p>
      ) : (
        <ul className="mt-8 grid grid-cols-2 gap-x-4 gap-y-8 sm:grid-cols-3 lg:grid-cols-5">
          {visibili.map(artista => (
            <li key={artista.id}>
              <Link to={`/storico/${artista.id}`} className="group block">
                <span className="relative block">
                  <Ritratto artista={artista} className="rounded-t-full" />
                  <span className="absolute -bottom-4 right-1"><Voto valore={artista.predizione?.voto} /></span>
                </span>
                <span className="block border-t-4 border-blu pr-12 pt-2 font-titolo text-xl font-extrabold leading-none group-hover:text-blu" style={{ fontStretch: '80%' }}>
                  {artista.nome}
                </span>
                {artista.brano && <span className="mt-1 block leading-snug text-tenue">{artista.brano}</span>}
                {artista.quotazione !== null && <span className="mt-1 block font-bold">{artista.quotazione} Baudi</span>}
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
