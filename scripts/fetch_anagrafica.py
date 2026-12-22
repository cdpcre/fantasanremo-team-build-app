"""Costruisce data/anagrafica.json da Wikidata (SPARQL a blocchi, solo stdlib).

Per ogni artista salva tipo, sesso, anno di nascita (o formazione, per i gruppi) e QID per
ricontrollare. Le voci con "fonte" diversa da "wikidata" non vengono mai sovrascritte.

Uso: uv run python scripts/fetch_anagrafica.py
"""

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "anagrafica.json"
ENDPOINT = "https://query.wikidata.org/sparql"
CHUNK = 20
SEX = {"Q6581097": "M", "Q6581072": "F"}
MUSIC = re.compile(r"cant|rapper|music|gruppo|band|duo|disc jockey|produttore disc", re.I)
QUERY = """
SELECT ?name ?item ?desc ?type ?sex ?birth ?start ?links WHERE {
  VALUES ?name { %s }
  ?item rdfs:label ?name ; wdt:P31 ?type ; wikibase:sitelinks ?links ;
        schema:description ?desc .
  FILTER(LANG(?desc) = "it")
  OPTIONAL { ?item wdt:P21 ?sex }
  OPTIONAL { ?item wdt:P569 ?birth }
  OPTIONAL { ?item wdt:P571 ?start }
}
"""


def artist_names() -> list[str]:
    editions = json.loads((ROOT / "data" / "edizioni.json").read_text())["edizioni"]
    names = {m for e in editions.values() for a in e["artisti"] for m in a["membri"]}
    for path in (ROOT / "data").glob("roster_*.json"):
        for artist in json.loads(path.read_text())["artisti"]:
            names.update(artist.get("membri") or [artist["nome"]])
    return sorted(names)


def query(names: list[str]) -> list[dict[str, str]]:
    values = " ".join(f"{json.dumps(n, ensure_ascii=False)}@it" for n in names)
    body = urllib.parse.urlencode({"query": QUERY % values, "format": "json"}).encode()
    req = urllib.request.Request(
        ENDPOINT, data=body, headers={"User-Agent": "fantasanremo-builder/2.0"}
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=70) as resp:
                rows = json.load(resp)["results"]["bindings"]
            return [{k: v["value"] for k, v in row.items()} for row in rows]
        except urllib.error.HTTPError as err:
            # 429 = troppo veloci, 5xx = servizio instabile: in entrambi i casi si aspetta
            if err.code != 429 and err.code < 500:
                raise
            time.sleep(int(err.headers.get("Retry-After") or 5 * (attempt + 1)))
    raise RuntimeError("Wikidata non risponde: riprovare piu' tardi")


def main() -> None:
    names = artist_names()
    best: dict[str, tuple[tuple[bool, int], dict]] = {}
    for i in range(0, len(names), CHUNK):
        for row in query(names[i : i + CHUNK]):
            if not MUSIC.search(row["desc"]):
                continue
            human = row["type"].endswith("/Q5")
            rank = ("ital" in row["desc"].lower(), int(row["links"]))
            record = {
                "qid": row["item"].rsplit("/", 1)[1],
                "descrizione": row["desc"],
                "tipo": "solista" if human else "gruppo",
                "sesso": SEX.get(row.get("sex", "").rsplit("/", 1)[-1]),
                "anno_nascita": int(row["birth"][:4]) if human and row.get("birth") else None,
                "anno_formazione": int(row["start"][:4]) if row.get("start") else None,
                "fonte": "wikidata",
            }
            if row["name"] not in best or rank > best[row["name"]][0]:
                best[row["name"]] = (rank, record)
        time.sleep(2)

    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    out = {}
    for name in names:
        kept = old.get(name)
        if kept and kept["fonte"] not in ("wikidata", "non trovato"):
            out[name] = kept
        else:
            out[name] = best[name][1] if name in best else {"fonte": "non trovato"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(out)} artisti; non trovati: {[n for n in out if out[n]['fonte'] == 'non trovato']}")


if __name__ == "__main__":
    main()
