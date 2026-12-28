"""No production inputs. Independently reject plausible errors both before and after signing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from critic_study import confirm as critic
from finish_line import confirm, data
from . import contracts as c, stats412 as audit, presentation
from .analysis41 import summarize_effects
from .inventory import read
from .provenance import checksum,check


def races(n,limits):
    return [dict(key=1000*k+j,tier=t,start='same',physics={},layout=[],distance=n*24,
                 finish=j<limits[t],time=6*n if j<limits[t] else None,
                 metres=24*n if j<limits[t] else 10,failure='fall')
            for k,t in enumerate(data.TIERS) for j in range(24)]


def profile(limits):
    return {n:races(n,limits) for n in (1,2)}


class Independent(TestCase):
    def test_effect_grid_and_pre_hash_forgery(self):
        for stage in ('II','III'):
            rows={}
            for p,w,s in c.RUNS+(c.NEW if stage=='III' else ()):
                for a in (c.START,c.END):
                    cuts=dict.fromkeys(data.TIERS,24)
                    if w==128 and p=='Mix2' and a==c.END:
                        cuts['hard']={209101:19,209102:20,209103:21}[s]
                    rows[c.label(p,w,s,a)]=profile(cuts)
            rs=audit.panels(rows)
            results=audit.rebuild_effects(stage,rs)
            self.assertEqual(len(results),72 if stage=='II' else 162)
            means=summarize_effects(results)[1]
            self.assertEqual(len(means),len(results)//3)
            audit.check_means(results,means)
            row=next(r for r in means if r['parent']=='Mix2' and r['width']==128 and r['tier']=='hard')
            self.assertEqual(row['speed_seeds'],2)
            self.assertIsNone(row['speed'])
            self.assertAlmostEqual(row['completion'],-4/24.)
            row['speed']=0.
            with self.assertRaises(ValueError):audit.check_means(results,means)
            for item in results.values():
                if (item['parent'],item['width'],item.get('reference',64),item['distance'],item['tier'])==(
                        'Mix2',256,64,48,'ordinary'):
                    item.update(completion=.50,completion_ci=[.40,.60])
            with self.assertRaisesRegex(ValueError,'interaction'):
                audit.verify(stage,dict(records=rows),{},rows,results)
            next(iter(results.values()))['completion']=9.
            with self.assertRaisesRegex(ValueError,'interaction'):summarize_effects(results)

    def test_final_retention_and_wrong_claim(self):
        for loss in (None,'hard','nominal'):
            yes=dict.fromkeys(data.TIERS,24)
            base=dict(yes,ordinary=12)
            if loss:yes[loss]=0
            rows={'Living':profile(base),'B':profile(yes)}
            for actor in rows.values():
                for races_here in actor.values():
                    races_here.extend([dict(r,key=r['key']+500) for r in races_here])
            roster={'Living':{},'B':dict(base_id='Living')}
            lock=dict(records=roster,names=list(roster),references=['Living'],historical=['Living'],
                      primary='B',qualified_primary='B',methods=[],allowed=['B'])
            table={i:{n:{t:critic.combined([r for r in x if r['tier']==t]) for t in data.TIERS}
                      for n,x in v.items()} for i,v in rows.items()}
            with TemporaryDirectory() as td:
                confirm.assess(Path(td),roster,lock,table,rows)
                path=Path(td)/'verdict.json'
                v=read(path)
                audit.verify('Final',lock,v,rows,None)
                self.assertEqual(v['claims']['B']['overall'],loss is None)
                label=presentation.nominee_label(v)
                self.assertEqual(label['validation_nominee'],'B')
                self.assertEqual(label['recommendation'].startswith('Withheld'),bool(loss))
                self.assertEqual(label['confirmation_retention'],{'1':not loss,'2':not loss})
                sha=checksum(path)
                path.write_bytes(path.read_bytes()+b' ')
                with self.assertRaises(ValueError):check(checksum(path),sha,'after signing')
            v['claims']['B']['overall']=bool(loss)
            with self.assertRaisesRegex(ValueError,'claims'):
                audit.verify('Final',lock,v,rows,None)

    def test_critic_pairs_and_support(self):
        rows={'P':profile(dict.fromkeys(data.TIERS,19)),
              'B':profile(dict.fromkeys(data.TIERS,22))}
        group=[dict(parent='P',treatment='B',control='P',seed=s) for s in c.SEEDS]
        lock=dict(records={'P':{},'B':dict(base_id='P')},references=['P'],
                  methods={'fixed':group},endpoints={},nominees={'P-64':'P','P-128':'B'},
                  allowed=['B'],deployment={'P-64':None,'P-128':'B'})
        with TemporaryDirectory() as td,patch.object(critic,'tick'),patch.object(critic,'sha',return_value='test'), \
             patch.object(critic,'BLOCK_SIZE',24):
            def block(out,stage,n,i,record):
                j=int(stage[-1])*24
                return rows[i][n][j:j+24]
            critic.assess(Path(td),lock,verify=block)
            v=read(Path(td)/'verdict.json')
            audit.verify('I',lock,v,rows,None)
            v['pairs']['B']['P']['1']['ordinary']['joint']=20
            with self.assertRaisesRegex(ValueError,'joint'):audit.verify('I',lock,v,rows,None)
            v['groups']['fixed']['seed_means']['1']['finish']['mean']=.3
            with self.assertRaisesRegex(ValueError,'method'):audit.verify('I',lock,v,rows,None)
