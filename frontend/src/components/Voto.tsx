import { numero } from '@/utils/formato'

const misure = {
  sm: 'h-8 w-8 text-sm',
  md: 'h-11 w-11 text-lg',
  lg: 'h-24 w-24 text-5xl',
}

/** La paletta della giuria. */
export default function Voto({ valore, misura = 'md' }: { valore?: number | null; misura?: keyof typeof misure }) {
  if (valore == null) return null
  return (
    <span
      className={`inline-grid shrink-0 place-items-center rounded-full bg-mimosa font-titolo font-extrabold text-notte ${misure[misura]}`}
      style={{ fontStretch: '62%' }}
    >
      <span className="sr-only">Voto </span>
      {numero(valore, 1)}
    </span>
  )
}
