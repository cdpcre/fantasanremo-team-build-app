import { conSegno } from '@/utils/formato'

export interface Barra {
  nome: string
  valore: number
  dettaglio?: string
  evidenza?: boolean
}

/** Barre che partono da zero: a destra ciò che aiuta, a sinistra ciò che pesa. */
export default function BarreTratti({ barre, decimali = 0 }: { barre: Barra[]; decimali?: number }) {
  const massimo = Math.max(...barre.map(b => Math.abs(b.valore)), 1e-9)
  // senza valori negativi lo zero sta a sinistra e le barre usano tutta la larghezza
  const soloPositivi = barre.every(b => b.valore >= 0)
  const quota = (valore: number) => `${(Math.abs(valore) / massimo) * (soloPositivi ? 100 : 50)}%`
  const zero = soloPositivi ? 'left-0' : 'left-1/2'
  return (
    <ul>
      {barre.map(({ nome, valore, dettaglio, evidenza }) => (
        <li
          key={nome}
          title={dettaglio}
          className="grid grid-cols-[1fr_auto] items-center gap-x-4 rounded px-2 py-1.5 hover:bg-testo/5 sm:grid-cols-[15rem_1fr_3.5rem]"
        >
          <span className={evidenza ? 'font-bold' : ''}>{nome}</span>
          <span className="text-right font-bold sm:order-3">{conSegno(valore, decimali)}</span>
          <span aria-hidden="true" className="relative col-span-2 h-3 sm:order-2 sm:col-span-1">
            <span className={`absolute inset-y-[-4px] w-px bg-tenue/60 ${zero}`} />
            <span
              className={`absolute inset-y-0 ${valore >= 0 ? `${zero} rounded-r` : 'right-1/2 rounded-l'} ${evidenza ? 'bg-blu' : 'bg-tenue/50'}`}
              style={{ width: quota(valore) }}
            />
          </span>
        </li>
      ))}
    </ul>
  )
}
