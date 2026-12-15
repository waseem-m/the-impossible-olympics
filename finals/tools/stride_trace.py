"""Export all 125 Hz observations that enter the stride film's lead counter."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def data(draft=False):
    folder=ROOT/'generated/stride'/('draft' if draft else 'release')
    key=82001 if draft else 82011
    info=json.loads((folder/'runners.json').read_text())
    previous=None
    for idx,entry in enumerate(info):
        assert entry['key']==key
        with np.load(folder/f'lane{idx}.npz',allow_pickle=False) as d:
            assert entry['trace']==sha256(b''.join(d[k].tobytes() for k in ('q','positions','forces','u','changes'))).hexdigest()
            q,counts=d['q'],d['changes']
            if previous is not None:
                assert np.array_equal(previous,q[0])
            previous=q[0]
            changes=last=0
            for j,(g,r,l) in enumerate(d['forces'][2::2],1):
                foot=0
                if g>=.1 and r>=.1 and l<.1:
                    foot=1
                if g<=-.1 and l>=.1 and r<.1:
                    foot=-1
                if foot and last==-foot:
                    changes+=1
                if foot:
                    last=foot
                assert counts[2*j]==changes
                yield (idx,key,j,j*.008,q[2*j,0]-previous[0],g,r,l,foot,changes)
            assert entry['changes']==changes


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    draft=p.parse_args().preview
    out=ROOT/'generated'/('qa' if draft else 'tables')
    out.mkdir(exist_ok=True,parents=True)
    panel=list(data(draft))
    with (out/'stride.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('lane key decision seconds metres right_lead_m right_bw left_bw support tally'.split())
        w.writerows(panel)
    print('Recounted every lead change in',len(panel),'recorded simulator decisions.')
