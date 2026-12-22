/** "16-20 febbraio 2027" oppure "28 febbraio - 4 marzo 2028". */
export function dateFestival(inizio: string, fine: string): string {
  const [da, a] = [inizio, fine].map(data => new Date(`${data}T12:00:00`))
  const mese = (data: Date) => data.toLocaleDateString('it-IT', { month: 'long' })
  const primo = mese(da) === mese(a) ? `${da.getDate()}-` : `${da.getDate()} ${mese(da)} - `
  return `${primo}${a.getDate()} ${mese(a)} ${a.getFullYear()}`
}
