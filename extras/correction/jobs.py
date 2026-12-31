"""All computations use the registered v2 namespace and a single allocated slot."""
from .launch import manifest
from .ledger import Board
from .provenance import OUT,check,checksum
from .inventory import read
from . import ancestry

def execute(task,kind,q,pause):
    book=manifest()
    if kind.startswith('event-'):
        from .events import run
        return run(task,kind,book,q)
    if kind in ('publish','illustrate','replay','report','catalogue','report-end'):
        from .publish import run
        return run(task,kind,q,pause)
    if kind=='tier':return ancestry.tier(**q)
    if kind=='prior':return ancestry.prior(book,pause=pause,**q)
    if kind=='bank':return ancestry.bank(**q)
    if kind=='access':return ancestry.access(**q)
    if kind in ('earlier','native','legacy-finals','legacy-test','native-end','prior-eval'):
        from .earlier import run
        return run(task,kind,book,q,pause)
    from .studies import run
    return run(task,kind,book,q,pause)
