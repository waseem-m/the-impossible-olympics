"""Check the release cut against all recorded replay samples and original checkpoint IDs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from finish import probe, decoded, VID, OUT
from protocol import ROOT, digest
from walk import summarize
from walker_trials import checkpoint

SAMPLES={0,109,187,537,972,1083,1216,1342,1527}


def source(draft=False):
    folder=ROOT/'generated/stride'/('draft' if draft else 'release')
    actors=json.loads((folder/'runners.json').read_text())
    assert len(actors)==3
    assert {(a['name'],a['epoch']) for a in actors[:2]}=={('upright',512),('alternating',832)}
    start=None
    for i,row in enumerate(actors):
        assert row['key']==(82001 if draft else 82011)
        assert row['weights']==digest(checkpoint(row['name'],row['epoch'])[0])
        if not draft:
            ro=ROOT/'live/roster'
            if i==2:
                manifest=json.loads((ro/'walker.json').read_text())
                assert (row['name'],row['epoch'])==(manifest['source'],manifest['round'])
                assert row['weights']==digest(ro/'walker-2.pt')
        with np.load(folder/f'lane{i}.npz',allow_pickle=False) as d:
            q,u,commands=d['q'],d['forces'],d['u']
            assert row['trace']==sha256(b''.join(d[s].tobytes() for s in ('q','positions','forces','u','changes'))).hexdigest()
            if i==0:
                start=q[0]
            assert np.array_equal(q[0],start) and abs(commands).max()<=1
            assert len(q)==len(u)==2*len(commands)+1
            assert abs((q[-1,0]-q[0,0])-row['metres'])<1e-12
            assert row['seconds']==len(commands)*.008
            okay=(q[2::2,1]>.8)&(q[2::2,1]<2)&(abs(q[2::2,2])<1)
            assert okay[:-1].all() and (len(commands)==2500 and okay[-1])==bool(row['finish'])
            gait=summarize(u[2::2])
            assert all(gait[k]==row[k] for k in ('changes','sustained','late'))
            assert d['changes'][-1]==row['changes']
        print('Verified lane',i,row['name'],row['epoch'],'on',row['key'])
    return folder


def check():
    folder=source()
    file=VID/'stride.mp4'
    n,_=probe(file)
    assert n==1550
    samples={int(f.stem[4:]) for f in folder.glob('test*.png')}
    assert samples==SAMPLES
    hashes,rms,peak,frames=decoded(file,samples)
    assert len(hashes)==n and len(set(hashes))>=700
    discrepancy=[]
    for i in sorted(samples):
        expected=cv.imread(str(folder/f'test{i}.png'))
        actual=frames[i]
        discrepancy.append(float(cv.absdiff(expected,actual).mean()))
        cv.imwrite(str(OUT/f'stride-{i}.jpg'),actual,[cv.IMWRITE_JPEG_QUALITY,94])
    assert max(discrepancy)<7,discrepancy
    row=dict(clip='stride',frames=n,seconds=n/50,rms=rms,peak=peak,unique=len(set(hashes)),
             sha256=digest(file),max_image_error=max(discrepancy))
    (OUT/'stride.md5').write_text('\n'.join(hashes)+'\n')
    (OUT/'stride.json').write_text(json.dumps(row,indent=2))
    data=[json.loads(f.read_text()) for f in sorted(OUT.glob('*.json'))]
    with (OUT/'movies.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(row)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    if p.parse_args().preview:
        source(True)
    else:
        check()

