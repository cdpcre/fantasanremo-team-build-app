import BarreTratti from '@/components/BarreTratti'
import { useEdizione } from '@/hooks/useEdizione'
import type { Tratto } from '@/types'
import { conSegno, numero } from '@/utils/formato'

const maiuscola = (testo: string) => testo.charAt(0).toUpperCase() + testo.slice(1)

const barra = (t: Tratto) => ({
  nome: maiuscola(t.tratto),
  valore: t.effetto,
  evidenza: t.nel_modello,
  dettaglio:
    `Stesso segno in ${t.anni_a_favore} anni su ${t.anni}` +
    (t.guadagno === null ? '. Usato per il voto.' : `. Aggiunto al modello: ${conSegno(t.guadagno, 2)} di correlazione.`),
})

export default function CosaContaPage() {
  const { edizione, errore } = useEdizione()
  if (!edizione) {
    return <p className="pagina py-24 text-center">{errore ? 'Impossibile caricare i dati. Ricarica la pagina tra poco.' : 'Caricamento...'}</p>
  }
  const { analisi, modello, albo } = edizione
  const { validazione } = modello
  const anni = Object.keys(validazione.modello)

  return (
    <div className="pagina pt-10">
      <h1 className="max-w-3xl text-5xl sm:text-6xl">Cosa conta davvero al FantaSanremo</h1>
      <p className="mt-5 max-w-prose text-lg leading-relaxed">
        Siamo partiti dai risultati di {analisi.righe} partecipazioni, dal {albo[albo.length - 1].anno} al {albo[0].anno},
        e siamo tornati indietro: che cosa si sapeva di quegli artisti prima del Festival, e quanto andava insieme a un buon
        punteggio?
      </p>

      <section className="mt-14 grid gap-10 lg:grid-cols-3">
        <Scoperta titolo="Salire in gruppo">
          Gruppi e duo hanno fatto meglio dei solisti in tutte e sei le edizioni. Forse perché più persone sul palco
          hanno più occasioni di prendere bonus.
        </Scoperta>
        <Scoperta titolo="Arrivare in crescita">
          Conta quanto cresce l'interesse tra agosto e ottobre, misurato dalle visite su Wikipedia per chi ha già una
          pagina. Essere già famosi, invece, non aiuta.
        </Scoperta>
        <Scoperta titolo="Saper stare al gioco">
          Chi ha raccolto molti punti in passato tende a rifarlo. Essere arrivati in alto nella gara, invece, non aiuta.
        </Scoperta>
      </section>

      <section className="mt-16">
        <h2 className="text-3xl sm:text-4xl">Tutti i tratti provati</h2>
        <p className="mb-6 mt-4 max-w-prose leading-relaxed">
          Il numero va da −1 a +1: zero vuol dire nessun legame con la classifica. In blu i tre tratti usati per il voto. Gli
          altri, aggiunti al modello, non lo migliorano in modo affidabile.
        </p>
        <BarreTratti decimali={2} barre={analisi.tratti.map(barra)} />
        <p className="mt-6 max-w-prose leading-relaxed text-tenue">
          La «resa passata sul palco» sono i punti presi oltre a quelli attesi dal piazzamento: dice quasi la stessa cosa dei
          risultati passati, quindi ne basta uno. Per carattere e look non esiste una fonte che li misuri anno per anno allo
          stesso modo per tutti, perciò non li abbiamo inventati.
        </p>
      </section>

      <section className="mt-16">
        <h2 className="text-3xl sm:text-4xl">Quanto fidarsi</h2>
        <p className="mt-4 max-w-prose leading-relaxed">
          Per ogni anno abbiamo nascosto il risultato, calcolato i voti con gli altri anni e confrontato. In media la
          correlazione è {numero(validazione.modello_media, 2)}, contro {numero(validazione.quotazione_media, 2)} del prezzo in
          Baudi. Contando anche che i tratti li abbiamo scelti dopo averne provati {analisi.tratti.length}, la stima prudente è{' '}
          {numero(analisi.correlazione_scelta_alla_cieca, 2)}. È un aiuto, non un oracolo.
        </p>
        <div className="overflow-x-auto">
          <table className="mt-6 w-full max-w-2xl text-right">
            <thead className="text-sm text-tenue">
              <tr>
                <th className="py-2 text-left font-semibold">Correlazione con la classifica</th>
                {anni.map(a => <th key={a} className="py-2 pl-4 font-semibold">{a}</th>)}
              </tr>
            </thead>
            <tbody>
              {([['Il nostro voto', validazione.modello], ['Il prezzo', validazione.quotazione]] as const).map(([nome, valori]) => (
                <tr key={nome} className="border-t border-linea">
                  <th className="py-3 text-left font-bold">{nome}</th>
                  {anni.map(a => <td key={a} className="py-3 pl-4">{valori[a] === undefined ? 'n.d.' : conSegno(valori[a], 2)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}

function Scoperta({ titolo, children }: { titolo: string; children: React.ReactNode }) {
  return (
    <div className="border-t-4 border-blu pt-4">
      <h2 className="text-2xl">{titolo}</h2>
      <p className="mt-3 leading-relaxed">{children}</p>
    </div>
  )
}
