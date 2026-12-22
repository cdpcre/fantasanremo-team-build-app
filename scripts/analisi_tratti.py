"""Analisi a ritroso: quali tratti di un artista vanno insieme a un buon FantaSanremo?

Per ogni tratto misura, dentro ciascuna edizione 2021-2026, la correlazione con la classifica
finale; poi la confronta con quella ottenuta rimescolando a caso i risultati. "p_corretto" tiene
conto di quanti tratti si provano insieme. "guadagno" e' la variazione della previsione su
edizioni nascoste quando il tratto si aggiunge al modello.

"correlazione_scelta_alla_cieca" e' la stima piu' prudente di quanto
vale il modello: li' anche i tratti vengono scelti senza vedere l'edizione da prevedere.

Uso: uv run python scripts/analisi_tratti.py   (scrive data/analisi_tratti.json)
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.ml import modello  # noqa: E402

PROVE = 5000
GENERI = {
    "rap e urban": r"rap|hip hop|trap|urban|drill|reggaeton",
    "rock e punk": r"(?<!pop )rock|punk|metal",
    "dance ed elettronica": r"dance|elettro|techno|house|synth|disco|hyperpop|funk",
    "indie e autorale": r"indie|autore|folk|alternativ",
    "soul, r&b e jazz": r"soul|r&b|jazz|blues|gospel",
    "ballad e orchestrale": r"ballad|orchestral|melodic|leggera",
}
NEL_MODELLO = {"gruppo o duo": "gruppo", "risultati passati": "storico", "slancio": "slancio"}


def _resa(edizioni: dict, righe: list[dict]) -> list[float]:
    """Resa passata sul palco: punti oltre quelli attesi dal piazzamento in gara."""
    gara = []
    for anno in sorted(edizioni):
        artisti = edizioni[anno]["artisti"]
        gara += [norm.ppf(1 - (a["posizione_festival"] - 0.5) / len(artisti)) for a in artisti]
    x, y = np.array(gara), np.array([r["target"] for r in righe])
    extra = y - x * (x @ y) / (x @ x)
    membri = [a["membri"] for anno in sorted(edizioni) for a in edizioni[anno]["artisti"]]
    anni = np.array([r["anno"] for r in righe])
    passato: dict[str, list[float]] = {}
    resa = []
    for anno in np.unique(anni):
        indici = np.where(anni == anno)[0]
        for i in indici:
            v = [e for m in membri[i] for e in passato.get(m, [])]
            resa.append(sum(v) / (len(v) + modello.RESTRINGIMENTO))
        for i in indici:
            for m in membri[i]:
                passato.setdefault(m, []).append(float(extra[i]))
    return resa


def tratti(edizioni: dict, righe: list[dict]) -> dict[str, np.ndarray]:
    anagrafica, popolarita = modello.leggi("anagrafica.json"), modello.leggi("popolarita.json")
    fonte = modello.leggi("tratti.json")
    voci = [(int(a), v) for a in sorted(edizioni) for v in edizioni[a]["artisti"]]

    def per_voce(funzione) -> np.ndarray:
        return np.array([float(funzione(anno, v)) for anno, v in voci])

    def qualcuno(chiave: str):
        return per_voce(lambda _, v: any(fonte["artisti"][m][chiave] for m in v["membri"]))

    def eta(anno: int, v: dict) -> float:
        nascite = [anagrafica[m].get("anno_nascita") for m in v["membri"]]
        noti = [anno - n for n in nascite if n]
        return float(np.mean(noti)) if noti else 35.0

    def solista(sesso: str):
        return per_voce(
            lambda _, v: len(v["membri"]) == 1 and anagrafica[v["membri"][0]].get("sesso") == sesso
        )

    out = {nome: np.array([r[c] for r in righe]) for nome, c in NEL_MODELLO.items()}
    out["resa passata sul palco"] = np.array(_resa(edizioni, righe))
    out["popolarità"] = per_voce(
        lambda anno, v: np.log10(
            modello.VISITE_BASE + modello._visite(popolarita, v["membri"], anno, range(1, 11))
        )
    )
    out["viene da un talent"] = qualcuno("talent")
    out["suona uno strumento"] = qualcuno("strumento")
    out["anche attore o volto tv"] = qualcuno("attore_tv")
    out["donna solista"] = solista("F")
    out["uomo solista"] = solista("M")
    out["meno di 27 anni"] = per_voce(lambda anno, v: eta(anno, v) < 27)
    out["50 anni o più"] = per_voce(lambda anno, v: eta(anno, v) >= 50)
    for nome, regola in GENERI.items():
        rx = re.compile(regola)
        out[f"artista {nome}"] = per_voce(
            lambda _, v, rx=rx: any(
                rx.search(g) for m in v["membri"] for g in fonte["artisti"][m]["generi"]
            )
        )
        out[f"brano {nome}"] = per_voce(
            lambda anno, v, rx=rx: any(
                rx.search(g) for g in fonte["brani"].get(f"{anno}|{v['nome']}", [])
            )
        )
    return out


def _fuori_campione(righe: list[dict], extra: np.ndarray | None = None) -> float:
    x = modello._matrice(righe)
    if extra is not None:
        x = np.column_stack([x, extra])
    y, anni = np.array([r["target"] for r in righe]), np.array([r["anno"] for r in righe])
    esiti = []
    for anno in modello.anni_validazione(righe):
        prova = anni == anno
        stima = modello.regressione().fit(x[~prova], y[~prova])
        esiti.append(spearmanr(stima.predict(x[prova]), y[prova])[0])
    return float(np.mean(esiti))


def _scelta_alla_cieca(righe: list[dict], valori: dict[str, np.ndarray], massimo: int = 4) -> float:
    """Correlazione se anche la scelta dei tratti ignora l'edizione da prevedere."""
    y, anni = np.array([r["target"] for r in righe]), np.array([r["anno"] for r in righe])

    def prova(scelti: list[str], noti: np.ndarray, anno: int) -> float:
        x = np.column_stack([valori[s] for s in scelti])
        stima = modello.regressione().fit(x[noti & (anni != anno)], y[noti & (anni != anno)])
        previsto = stima.predict(x[anni == anno])
        return spearmanr(previsto, y[anni == anno])[0] if np.ptp(previsto) > 1e-9 else 0.0

    esiti = []
    for fuori in modello.anni_validazione(righe):
        noti = anni != fuori
        scelti: list[str] = []
        migliore = 0.0
        while len(scelti) < massimo:
            punteggi = {
                t: float(np.mean([prova([*scelti, t], noti, a) for a in np.unique(anni[noti])]))
                for t in valori
                if t not in scelti
            }
            tratto = max(punteggi, key=punteggi.__getitem__)
            if punteggi[tratto] <= migliore + 0.01:
                break
            migliore = punteggi[tratto]
            scelti.append(tratto)
        esiti.append(prova(scelti, noti, fuori))
        print(fuori, scelti)
    return float(np.mean(esiti))


def analizza() -> dict:
    edizioni = modello.leggi("edizioni.json")["edizioni"]
    righe, _ = modello.costruisci_righe(
        edizioni, modello.leggi("anagrafica.json"), modello.leggi("popolarita.json")
    )
    valori = tratti(edizioni, righe)
    nomi, tabella = list(valori), np.column_stack(list(valori.values()))
    y, anni = np.array([r["target"] for r in righe]), np.array([r["anno"] for r in righe])

    # standardizza dentro ogni edizione: cosi' il prodotto scalare e' una correlazione
    blocchi = []
    for anno in np.unique(anni):
        x, t = tabella[anni == anno], y[anni == anno]
        scarto = x.std(axis=0)
        z = np.divide(x - x.mean(axis=0), scarto, out=np.zeros_like(x), where=scarto > 0)
        blocchi.append((z, (t - t.mean()) / t.std(), scarto > 0))
    presenti = sum(b[2].astype(int) for b in blocchi)
    annuali = np.array([z.T @ t / len(t) for z, t, _ in blocchi])
    effetto = annuali.sum(axis=0) / presenti

    rng = np.random.default_rng(2027)
    caso = np.array(
        [
            sum(z.T @ rng.permutation(t) / len(t) for z, t, _ in blocchi) / presenti
            for _ in range(PROVE)
        ]
    )
    massimi = np.abs(caso).max(axis=1)
    base = _fuori_campione(righe)
    esiti = []
    for i, nome in enumerate(nomi):
        usato = nome in NEL_MODELLO
        esiti.append(
            {
                "tratto": nome,
                "effetto": round(float(effetto[i]), 3),
                "anni_a_favore": int((annuali[:, i] * np.sign(effetto[i]) > 0).sum()),
                "anni": int(presenti[i]),
                "p": round(float((np.abs(caso[:, i]) >= abs(effetto[i])).mean()), 4),
                "p_corretto": round(float((massimi >= abs(effetto[i])).mean()), 3),
                "guadagno": None
                if usato
                else round(_fuori_campione(righe, tabella[:, i]) - base, 3),
                "nel_modello": usato,
            }
        )
    esiti.sort(key=lambda e: -e["effetto"])
    return {
        "righe": len(righe),
        "correlazione_modello": round(base, 3),
        "correlazione_scelta_alla_cieca": round(_scelta_alla_cieca(righe, valori), 3),
        "tratti": esiti,
    }


if __name__ == "__main__":
    risultato = analizza()
    uscita = ROOT / "data" / "analisi_tratti.json"
    uscita.write_text(json.dumps(risultato, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for e in risultato["tratti"]:
        print(
            f"{e['tratto']:34} {e['effetto']:+.3f}  {e['anni_a_favore']}/{e['anni']}  "
            f"p {e['p']:.3f}  corretto {e['p_corretto']:.2f}  guadagno {e['guadagno']}"
        )
