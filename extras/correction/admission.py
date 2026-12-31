"""Persistent barriers read by the original, already-running SQLite scheduler."""
from .ledger import Board
from .inventory import PREVIOUS, read
from .provenance import checksum,check
from .contracts import GRID

# No change to the dependency sets: repeated Board.add remains idempotent.
# 'ready' is the only runnable status in both eligible() and claim().
VIEW = """CREATE VIEW IF NOT EXISTS r41_status AS
 SELECT id, CASE
 WHEN kind='depth' AND (SELECT ready FROM r412_cost WHERE k=1) IS NULL THEN 'wait-cost'
 WHEN kind='audit41' AND (SELECT count(*) FROM task WHERE kind='audit41' AND status='active')>=2 THEN 'wait-slot'
 WHEN (kind IN ('seal','confirm','complete','legacy-test','publish','report-end',
    'branch-advance','branch-confirm','branch-end','legacy-finals','earlier')
    OR (kind='native' AND json_extract(params,'$.group.split')='independent')
    OR (kind='event-collect' AND json_extract(params,'$.split')='validation')
    OR (kind LIKE 'event-%' AND json_extract(params,'$.split')='independent'))
   AND (SELECT science FROM r41_permit WHERE k=1) IS NULL THEN 'wait-science'
 WHEN kind IN ('seal','confirm','complete','publish','catalogue','report') AND
   (json_extract(params,'$.stage')='III' OR id='seal/III' OR id LIKE 'confirm/III/%' OR id='complete/III')
   AND (SELECT matrix FROM r41_permit WHERE k=1) IS NULL THEN 'wait-matrix'
 WHEN kind='report-end' AND (SELECT delivery FROM r41_permit WHERE k=1) IS NULL THEN 'wait-delivery'
 ELSE 'ready' END AS wanted FROM task"""
def refresh(db):
    db.execute("""UPDATE task SET status=(SELECT wanted FROM r41_status WHERE id=task.id)
      WHERE status IN ('ready','wait-matrix','wait-science','wait-delivery','wait-slot','wait-cost')
      AND status!=(SELECT wanted FROM r41_status WHERE id=task.id)""")

def install(board):
    with board.transaction():
        db=board.db
        db.execute('CREATE TABLE IF NOT EXISTS r41_permit (k INTEGER PRIMARY KEY CHECK(k=1),science TEXT,matrix TEXT,delivery TEXT)')
        db.execute('INSERT OR IGNORE INTO r41_permit(k) VALUES(1)')
        db.execute("CREATE TABLE IF NOT EXISTS r41_arm (k INTEGER PRIMARY KEY CHECK(k=1), build TEXT)")
        db.execute("INSERT OR IGNORE INTO r41_arm VALUES(1,NULL)")
        db.execute('CREATE TABLE IF NOT EXISTS r412_expected (k INTEGER PRIMARY KEY CHECK(k=1),sha TEXT NOT NULL)')
        db.execute('INSERT OR IGNORE INTO r412_expected SELECT k,matrix FROM r41_permit WHERE matrix IS NOT NULL')
        db.execute('CREATE TABLE IF NOT EXISTS r412_cost (k INTEGER PRIMARY KEY CHECK(k=1),ready TEXT)')
        db.execute('INSERT OR IGNORE INTO r412_cost VALUES(1,NULL)')
        # Reconcile transitions from old scheduler connections inside the claim/ack transaction.
        db.execute("DROP TRIGGER IF EXISTS r412_refresh")
        db.execute("""CREATE TRIGGER r412_refresh AFTER UPDATE OF status ON task
                    WHEN NEW.kind='audit41' AND (NEW.status='active' OR OLD.status='active')
                    BEGIN UPDATE task SET status=(SELECT wanted FROM r41_status WHERE id=task.id)
                     WHERE kind='audit41' AND status IN ('ready','wait-slot'); END""")
        for name in ('insert','requeue','claim'):
            db.execute('DROP TRIGGER IF EXISTS r41_'+name)
        db.execute('DROP VIEW IF EXISTS r41_status')
        db.execute(VIEW)
        for name,op in [('insert','INSERT'),('requeue','UPDATE OF status')]:
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS r41_{name} AFTER {op} ON task
                 WHEN NEW.status='ready'
                 BEGIN UPDATE task SET status=(SELECT wanted FROM r41_status WHERE id=NEW.id)
                 WHERE id=NEW.id AND (SELECT wanted FROM r41_status WHERE id=NEW.id)!='ready'; END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS r41_claim BEFORE UPDATE OF status ON task
                   WHEN NEW.status='active' AND (SELECT wanted FROM r41_status WHERE id=NEW.id)!='ready'
                   BEGIN SELECT RAISE(IGNORE); END""")
        refresh(db)

def change(board,name,value):
    if name not in ('science','matrix','delivery'):raise ValueError(name)
    with board.transaction():
        board.db.execute(f"UPDATE r41_permit SET {name}=? WHERE k=1",(value,))
        refresh(board.db)

def arm(board,build=None):
    # Revoke first, including when a new build replaces a previously approved one.
    with board.transaction():
        board.db.execute('UPDATE r41_arm SET build=?',(build,))
        board.db.execute('UPDATE r41_permit SET science=NULL,delivery=NULL')
        refresh(board.db)

def grant(board,build,science,delivery):
    with board.transaction():
        check(board.db.execute('SELECT build FROM r41_arm').fetchone()[0],build,'current admission build')
        if not build:raise ValueError('disarmed')
        board.db.execute('UPDATE r41_permit SET science=?,delivery=?',(science,delivery))
        refresh(board.db)

def matrix_ready(path):
    target=path/'complete.json'
    if not target.is_file():return None
    proof=read(target)
    required='protocol parity extension selection confirmation-lock confirmed-receipts verdict interactions publication/final'.split()
    check(set(proof['hashes']),set(required),'historical III closing files')
    for name in required:check(checksum(path/(name+'.json')),proof['hashes'][name],name)
    check(set(proof['rungs']),set(map(str,GRID)),'historical III ages')
    for a,sha in proof['rungs'].items():check(checksum(path/'rungs'/f'{a}.json'),sha,'historical rung')
    return checksum(target)

def sync_matrix(board):
    before=board.db.execute('SELECT matrix FROM r41_permit').fetchone()[0]
    try:
        value=matrix_ready(PREVIOUS['III'])
        with board.transaction():
            if value:
                board.db.execute('INSERT OR IGNORE INTO r412_expected VALUES(1,?)',(value,))
            expected=board.db.execute('SELECT sha FROM r412_expected').fetchone()
            if expected:check(value,expected[0],'immutable historical III')
    except Exception:
        if before:change(board,'matrix',None)
        raise
    if value!=before:change(board,'matrix',value)
    return value

def sync_cost(board):
    # No decision slot until the predecessor work and its measured spans exist.
    pending=board.db.execute("SELECT 1 FROM task WHERE kind='depth' AND status='wait-cost'").fetchone()
    if not pending:return
    from .cost import decision_cost
    value=decision_cost()
    if value:
        with board.transaction():
            board.db.execute('UPDATE r412_cost SET ready=? WHERE k=1',(value,))
            refresh(board.db)

if __name__=='__main__':
    import sys
    b=Board()
    if sys.argv[1]=='install':install(b)
    elif sys.argv[1]=='rollback':
        from .deploy import PENDING
        if PENDING.is_file():
            PENDING.replace(PENDING.with_name('cancelled-'+checksum(PENDING)+'.json'))
        arm(b)
    else:raise ValueError('install | rollback')
    print(tuple(b.db.execute('SELECT * FROM r41_permit').fetchone()))
