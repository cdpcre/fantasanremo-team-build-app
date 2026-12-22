/** Divide l'elenco in gradini; chi avanza finisce in gradini larghi quanto l'ultimo. */
export function gradini<T>(elenco: T[], misure: number[]): T[][] {
  const righe: T[][] = []
  for (let da = 0; da < elenco.length; ) {
    const quanti = misure[Math.min(righe.length, misure.length - 1)]
    righe.push(elenco.slice(da, da + quanti))
    da += quanti
  }
  return righe
}
