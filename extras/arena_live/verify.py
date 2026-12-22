"""Check the published player, race manifest and optional screening copy offline."""
import json
from pathlib import Path
import numpy as np
from arena_live.capture import BASE,GAMES,description,runners,places,sha,SECONDS
from arena_live.package import unpack


def read(path):
    return json.loads(Path(path).read_text())


def audit(folder=BASE):
    book = read(folder/"races.json")
    page = folder/"Arena.html"
    assert sha(page)==book["sha256"]
    text = page.read_text()
    before,after = (BASE/"player.html.in").read_text().split("ARENA_SOURCE")
    assert text.startswith(before) and text.endswith(after)
    content = json.loads(text[len(before):-len(after)])
    assert content["games"]==GAMES==book["games"]
    assert content["seconds"]==book["seconds"]==SECONDS
    assert content["keys"]==book["keys"] and content["roster"]==book["roster"]
    for k in book["roster"]:
        assert description(k)==book["roster"][k]
    records = iter(book["races"])
    count = 0
    for k in book["keys"]:
        starts = {}
        for event in GAMES:
            runs = content["tapes"][str(k)][event]
            assert tuple(runs)==runners(event)
            for name,row in runs.items():
                check = next(records)
                assert row["name"]==name and row["game"]==event and row["key"]==k
                assert {j:v for j,v in row.items() if j not in ("rig","samples")}==check
                assert row["policy"]==description(name)["sha"]
                body = description(name)["body"]
                assert row["initial"]==starts.setdefault(body,row["initial"])
                x,p = unpack(row)
                assert np.isfinite(p).all() and len(x)==row["frames"] and row["error_um"]<500
                assert abs(x[-1]-row["metres"])<.000127 and abs(x[0])<1e-12
                assert bool(row["valid"])==(not row["fall"] and all(b["jump"] for b in row["bars"]))
                assert row["fall"] or row["stop"]==20.
                assert len(row["bars"])==(7 if event=="hurdles" else 0)
                count += 1
    assert next(records,None) is None
    film = folder/"screening/Beat_the_Sprinter"
    if film.with_suffix(".mp4").exists():
        proof = read(film.with_suffix(".json"))
        trans = read(film.with_name(film.name+"-copy.json"))
        assert trans["master_sha256"]==proof["sha256"]
        assert trans["copy_sha256"]==sha(film.with_suffix(".mp4"))
        assert trans["frames"]==proof["frames"]==1785
        featured = proof["data"]["runs"]
        assert places(featured)==proof["data"]["winner"]
        assert places(featured[1:])==proof["data"]["bipeds"]
        for race in featured:
            stored = content["tapes"][str(race["key"])][race["game"]][race["name"]]
            assert all(stored[k]==v for k,v in race.items())
    print(count,"lanes,",len(book["keys"]),"starts, roster and projection verified")


if __name__=="__main__":
    audit()
