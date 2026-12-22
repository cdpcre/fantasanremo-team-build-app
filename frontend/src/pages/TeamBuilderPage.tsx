import { useEffect, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { Plus, X } from 'lucide-react'
import { getArtisti, getEdizione } from '@/api'
import Ritratto from '@/components/Ritratto'
import Voto from '@/components/Voto'
import type { ArtistaWithPredizione, Edizione } from '@/types'
import { numero, perVoto } from '@/utils/formato'
import { budgetTotale, puntiSquadra, suggerisciSquadra } from '@/utils/squadra'

interface SelectedArtista extends ArtistaWithPredizione {
  role: 'titolare' | 'riserva'
}

type Squadra = Map<number, SelectedArtista>

/** Aggiunge un artista al primo posto libero: titolari, poi riserve. A squadra piena non cambia nulla. */
function conArtista(squadra: Squadra, artista: ArtistaWithPredizione, regole: Edizione['squadra']): Squadra {
  const inRuolo = (role: SelectedArtista['role']) =>
    Array.from(squadra.values()).filter(a => a.role === role).length
  const role =
    inRuolo('titolare') < regole.titolari ? 'titolare' : inRuolo('riserva') < regole.riserve ? 'riserva' : null
  return role && !squadra.has(artista.id) ? new Map(squadra).set(artista.id, { ...artista, role }) : squadra
}

interface SquadraSalvata {
  ruoli: Array<[number, SelectedArtista['role']]>
  capitano: number | null
}

const chiaveSquadra = (anno: number) => `squadra-${anno}`

function leggiSalvata(anno: number): SquadraSalvata {
  try {
    const testo = localStorage.getItem(chiaveSquadra(anno))
    if (testo) return JSON.parse(testo) as SquadraSalvata
  } catch (error) {
    console.error('Squadra salvata illeggibile:', error)
  }
  return { ruoli: [], capitano: null }
}

export default function TeamBuilderPage() {
  const location = useLocation()
  const navigate = useNavigate()
  const [artisti, setArtisti] = useState<ArtistaWithPredizione[]>([])
  const [edizione, setEdizione] = useState<Edizione | null>(null)
  const [selected, setSelected] = useState<Squadra>(new Map())
  const [capitanoId, setCapitanoId] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const carica = async () => {
      try {
        const [elenco, corrente] = await Promise.all([getArtisti(), getEdizione()])
        const salvata = leggiSalvata(corrente.anno)
        let squadra: Squadra = new Map()
        for (const [id, role] of salvata.ruoli) {
          const artista = elenco.find(a => a.id === id)
          if (artista) squadra.set(id, { ...artista, role })
        }
        // arrivo dal pulsante "Aggiungi" della lista artisti
        const daAggiungere = elenco.find(a => a.id === location.state?.aggiungi)
        if (daAggiungere) {
          squadra = conArtista(squadra, daAggiungere, corrente.squadra)
          navigate(location.pathname, { replace: true })
        }
        setArtisti(elenco)
        setSelected(squadra)
        setCapitanoId(squadra.get(salvata.capitano ?? -1)?.role === 'titolare' ? salvata.capitano : null)
        setEdizione(corrente)
      } catch (err) {
        console.error('Error loading artisti:', err)
        setError('Impossibile caricare gli artisti. Riprova tra poco.')
      }
    }
    carica()
    // solo al primo caricamento: navigate() qui sopra cambia location
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  useEffect(() => {
    if (!edizione) return
    const squadra: SquadraSalvata = {
      ruoli: Array.from(selected.values()).map(a => [a.id, a.role]),
      capitano: capitanoId
    }
    localStorage.setItem(chiaveSquadra(edizione.anno), JSON.stringify(squadra))
  }, [edizione, selected, capitanoId])

  const regole = edizione?.squadra ?? { titolari: 5, riserve: 2, cambi_giornalieri: false, moltiplicatore_capitano: 2 }
  const dimensione = regole.titolari + regole.riserve
  const budget = edizione?.budget ?? null

  const rimuovi = (id: number) => {
    const squadra = new Map(selected)
    squadra.delete(id)
    if (capitanoId === id) setCapitanoId(null)
    setSelected(squadra)
  }

  const suggerisci = () => {
    const squadra = suggerisciSquadra(artisti, regole, budget)
    if (!squadra) {
      setError('Nessuna squadra completa rientra nel budget.')
      return
    }
    setError(null)
    setSelected(new Map(squadra.map((a, i) => [a.id, { ...a, role: i < regole.titolari ? 'titolare' : 'riserva' }])))
    setCapitanoId(squadra[0].id)
  }

  const svuota = () => {
    setSelected(new Map())
    setCapitanoId(null)
  }

  const scelti = Array.from(selected.values())
  const titolari = scelti.filter(a => a.role === 'titolare')
  const riserve = scelti.filter(a => a.role === 'riserva')
  // null finché mancano le quotazioni: in quel caso il budget non si può controllare
  const spesi = budget !== null && edizione?.quotazioni_pubblicate ? budgetTotale(scelti) : null
  const rimasti = spesi !== null && budget !== null ? budget - spesi : null
  const piena = scelti.length === dimensione
  const disponibili = artisti.filter(a => !selected.has(a.id)).sort(perVoto)

  const stato = !scelti.length
    ? `Scegli ${regole.titolari} titolari e ${regole.riserve} riserve, oppure parti da quella suggerita.`
    : !capitanoId && titolari.length
      ? 'Manca il capitano: sceglilo tra i titolari.'
      : piena
        ? 'Squadra completa. È salvata in questo browser.'
        : `Mancano ${dimensione - scelti.length} artisti.`

  return (
    <div data-testid="team-builder-page">
      <section className="bg-riviera pt-8 text-white">
        <div className="pagina">
          <div className="flex flex-wrap items-end justify-between gap-x-10 gap-y-5">
            <div>
              <h1 className="text-5xl sm:text-6xl">La tua squadra</h1>
              <p className="mt-3" aria-live="polite">{stato}</p>
            </div>
            <dl className="flex gap-10">
              <div>
                <dt className="text-sm">Punti stimati dei titolari, capitano doppio</dt>
                <dd data-testid="punti" className="font-titolo text-5xl font-extrabold" style={{ fontStretch: '75%' }}>
                  {numero(puntiSquadra(titolari, capitanoId, regole.moltiplicatore_capitano))}
                </dd>
              </div>
              {rimasti !== null && (
                <div>
                  <dt className="text-sm">Baudi rimasti</dt>
                  <dd data-testid="budget-remaining" className="font-titolo text-5xl font-extrabold" style={{ fontStretch: '75%' }}>
                    {rimasti} <span className="text-xl">su {budget}</span>
                  </dd>
                </div>
              )}
            </dl>
          </div>
          <div className="mt-5 flex flex-wrap gap-3">
            <button type="button" className="bottone" onClick={suggerisci} disabled={!edizione} data-testid="suggest-button">
              Suggerisci squadra
            </button>
            {scelti.length > 0 && (
              <button type="button" className="bottone-secondario hover:bg-white/15" onClick={svuota} data-testid="clear-team-button">
                Svuota
              </button>
            )}
          </div>
          {error && <p role="alert" className="mt-5 rounded-lg bg-garofano px-4 py-3 font-bold text-notte">{error}</p>}
        </div>

        <div className="pagina mt-8">
          <Gradino nome="Titolari" posti={regole.titolari} artisti={titolari} capitanoId={capitanoId} onCapitano={setCapitanoId} onRimuovi={rimuovi} />
        </div>
      </section>
      <section className="bg-[#0E2DB0] text-white">
        <div className="pagina pt-6">
          <Gradino nome="Riserve" posti={regole.riserve} artisti={riserve} capitanoId={null} onRimuovi={rimuovi} />
        </div>
      </section>

      <section className="pagina mt-12">
        <h2 className="text-3xl sm:text-4xl">Chi puoi prendere</h2>
        {edizione && rimasti === null && (
          <p className="mt-3 max-w-prose text-tenue">
            Budget e quotazioni {edizione.anno} non sono ancora stati pubblicati: per ora la squadra, anche quella suggerita,
            non tiene conto dei prezzi.
          </p>
        )}
        <ul className="mt-6 grid gap-x-10 sm:grid-cols-2">
          {disponibili.map(artista => {
            const troppoCaro = rimasti !== null && (artista.quotazione ?? 0) > rimasti
            return (
              <li key={artista.id} className="flex items-center gap-4 border-t border-linea py-3">
                <Ritratto artista={artista} piccolo className="!w-12 shrink-0 rounded-t-full" />
                <Link to={`/storico/${artista.id}`} className="min-w-0 flex-1 hover:text-blu">
                  <span className="block font-titolo text-lg font-extrabold leading-tight" style={{ fontStretch: '85%' }}>{artista.nome}</span>
                  <span className="block text-sm text-tenue">
                    {numero(artista.predizione?.punteggio_predetto ?? 0)} punti stimati
                    {artista.quotazione !== null && `, ${artista.quotazione} Baudi`}
                  </span>
                </Link>
                <Voto valore={artista.predizione?.voto} misura="sm" />
                <button
                  type="button"
                  onClick={() => setSelected(conArtista(selected, artista, regole))}
                  disabled={piena || troppoCaro}
                  aria-label={`Aggiungi ${artista.nome}`}
                  title={piena ? 'La squadra è completa' : troppoCaro ? 'Costa più dei Baudi rimasti' : undefined}
                  className="grid h-11 w-11 shrink-0 place-items-center rounded-full border-2 border-blu text-blu transition-colors enabled:hover:bg-blu enabled:hover:text-carta disabled:opacity-30"
                >
                  <Plus className="h-5 w-5" />
                </button>
              </li>
            )
          })}
        </ul>
      </section>
    </div>
  )
}

interface GradinoProps {
  nome: string
  posti: number
  artisti: SelectedArtista[]
  capitanoId: number | null
  onCapitano?: (id: number) => void
  onRimuovi: (id: number) => void
}

/** Un gradino della scala con i suoi posti: quelli vuoti restano in attesa. */
function Gradino({ nome, posti, artisti, capitanoId, onCapitano, onRimuovi }: GradinoProps) {
  return (
    <>
      <h2 className="text-xl">{nome} {artisti.length}/{posti}</h2>
      <ul className="mt-3 grid grid-cols-3 gap-x-3 gap-y-5 border-b-4 border-mimosa pb-4 sm:grid-cols-5 sm:gap-x-5">
        {Array.from({ length: posti }, (_, i) => {
          const artista = artisti[i]
          if (!artista) {
            return (
              <li key={`vuoto-${i}`} className="grid aspect-[4/5] place-items-center self-start rounded-t-full border-2 border-dashed border-white/50 text-sm">
                Libero
              </li>
            )
          }
          const capitano = artista.id === capitanoId
          return (
            <li key={artista.id} data-testid={`${onCapitano ? 'titolare' : 'riserva'}-${artista.id}`} className="flex flex-col">
              <div className="relative">
                <Ritratto artista={artista} piccolo className={`rounded-t-full ${capitano ? 'ring-4 ring-mimosa' : ''}`} />
                <button
                  type="button"
                  onClick={() => onRimuovi(artista.id)}
                  aria-label={`Rimuovi ${artista.nome}`}
                  className="absolute right-0 top-0 grid h-9 w-9 place-items-center rounded-full bg-notte text-white hover:bg-garofano hover:text-notte"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <p className="mt-2 font-titolo text-lg font-extrabold leading-none" style={{ fontStretch: '80%' }}>{artista.nome}</p>
              <p className="mb-2 mt-1 text-sm">{numero(artista.predizione?.punteggio_predetto ?? 0)} punti</p>
              {onCapitano && (
                <button
                  type="button"
                  aria-pressed={capitano}
                  onClick={() => onCapitano(artista.id)}
                  className={`mt-auto rounded-full border-2 px-2 py-1.5 text-sm font-bold transition-colors ${capitano ? 'border-mimosa bg-mimosa text-notte' : 'border-white/60 hover:border-white'}`}
                >
                  Capitano
                </button>
              )}
            </li>
          )
        })}
      </ul>
    </>
  )
}
