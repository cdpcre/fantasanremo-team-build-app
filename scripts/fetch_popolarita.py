"""Scarica le visite mensili alle voci di it.wikipedia in data/popolarita.json (solo stdlib).

Servono al modello per lo "slancio" prima del Festival. I titoli sono nel file stesso: per un
artista nuovo aggiungere la sua voce con "titoli": [...]; se la pagina e' stata rinominata, vanno
elencati anche i titoli vecchi, altrimenti le visite precedenti risultano zero.

Uso: uv run python scripts/fetch_popolarita.py [nome artista ...]   (senza nomi: tutti)
"""

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "popolarita.json"
API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "it.wikipedia/all-access/user/{titolo}/monthly/2019070100/{fine}"
)
PAUSA = 2  # secondi fra le richieste: oltre, Wikimedia risponde 429


def fine_mese_scorso() -> str:
    """Il mese in corso e' parziale: va escluso."""
    return (date.today().replace(day=1) - timedelta(days=1)).strftime("%Y%m%d00")


def visite(titolo: str) -> dict[str, int]:
    nome = urllib.parse.quote(titolo.replace(" ", "_"), safe="")
    url = API.format(titolo=nome, fine=fine_mese_scorso())
    req = urllib.request.Request(url, headers={"User-Agent": "fantasanremo-builder/2.0"})
    for tentativo in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                voci = json.load(resp)["items"]
            return {f"{v['timestamp'][:4]}-{v['timestamp'][4:6]}": v["views"] for v in voci}
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return {}
            if err.code != 429 and err.code < 500:
                raise
            time.sleep(int(err.headers.get("Retry-After") or 15 * (tentativo + 1)))
    raise RuntimeError(f"Wikimedia non risponde per {titolo!r}: riprovare piu' tardi")


def main() -> None:
    dati = json.loads(OUT.read_text(encoding="utf-8"))
    for nome in sys.argv[1:] or list(dati):
        totale: dict[str, int] = {}
        for titolo in dati[nome]["titoli"]:
            for mese, n in visite(titolo).items():
                totale[mese] = totale.get(mese, 0) + n
            time.sleep(PAUSA)
        dati[nome]["visite"] = dict(sorted(totale.items()))
        print(f"{nome}: {len(totale)} mesi")
        # salva a ogni artista: se si interrompe non si riparte da zero
        OUT.write_text(json.dumps(dati, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
