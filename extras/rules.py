"""3, 2, 1 points with centimetre ties. Championship ranks use points directly."""

import numpy as np


def centimetres(metres):
    return np.round(np.asarray(metres), 2)


def rank(scores):
    x = np.asarray(scores)
    return np.array([1 + np.count_nonzero(x > v) for v in x])


def order(scores):
    return np.argsort(-np.asarray(scores), kind="stable")


def award(metres):
    x = centimetres(metres)
    places = rank(x)
    assert len(x) == 3
    return (4 - places) - np.array([np.count_nonzero(x == z) - 1 for z in x]) * 0.5


def replay_order(distances):
    r = rank(centimetres(distances))
    return order(centimetres(distances))[r[order(centimetres(distances))] <= 2].tolist()


def margin(d, labels, final=False):
    places = rank(centimetres(d))
    ix = order(centimetres(d))
    top = [labels[i] for i in ix if places[i] == 1]
    if len(top) > 1:
        return " + ".join(top) + (" SHARE FIRST" if final else " TIED")
    lead = (d[ix[0]] - d[ix[1]]) * 100
    return top[0] + (" WINS BY " if final else "   +") + f"{lead:.2f} cm"


def gap_text(g, subject="ATLAS"):
    return "LEVEL" if abs(g) < 0.005 else ("GHOST" if g > 0 else subject) + f" LEADS BY {abs(g):.2f} m"


def recovery_text(d, b, subject="ATLAS"):
    advances = d[:, b + 200] - d[:, b]
    change = advances[1] - advances[0]
    if abs(change) < 0.005:
        return "First 2 s back at full power    /    Equal distance"
    return (
        "First 2 s back at full power    /    "
        + (subject if change > 0 else "GHOST")
        + f" gains {abs(change):.2f} m"
    )
