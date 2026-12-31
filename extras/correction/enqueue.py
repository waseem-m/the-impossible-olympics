import sys,time
from correction.ledger import Board
def enqueue(names):
    b=Board()
    with b.transaction():
        for name in names:
            i='release-'+name
            r=b.db.execute('SELECT * FROM task WHERE id=?',(i,)).fetchone()
            if r:
                if r['status']=='active':raise ValueError('already running')
                b.db.execute("UPDATE task SET status='ready',failures=0,receipt=NULL WHERE id=?",(i,))
            else:b.add(i,'gate',1,dict(name=name))
if __name__=='__main__':enqueue(sys.argv[1:])
