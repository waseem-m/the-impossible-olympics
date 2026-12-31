"""Loopback integration on exhibition-only races and an isolated scheduler."""
import json,shutil,subprocess,threading,urllib.request
from urllib.error import HTTPError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from . import viewer as v, inventory, contracts as c
from .ledger import Board
from .provenance import EXTRAS,semantics,checksum
from finish_line import data
from population import server,store as s

class PlayerTest(TestCase):
    @patch.object(v,'CLOSE',4102444800)  # Keep this isolated exercise repeatable after the deadline.
    def test_parent_curve_repeats_and_custom(self):
        with TemporaryDirectory() as tmp,patch.object(v,'SITE',Path(tmp)),patch.object(s,'LOCAL'),patch.object(s,'BULK'),patch.object(s,'FINAL'):
            root=Path(tmp)
            v.configure()
            roster=inventory.read(inventory.F/'shortlist.json')['records']
            name=c.label('Fast',64,c.SEEDS[0],c.START)
            entries={k:v.meta(k,roster[k],parent='Fast',group='critic' if k==name else 'frozen',
                              width=64 if k==name else 0,age=c.START if k==name else 0,
                              seed=c.SEEDS[0] if k==name else None,study='II') for k in ['Fast',name]}
            v.tape_set(entries)
            v.update(entries,{})
            f=server.field('resets-2-'+str(c.START))
            self.assertEqual(f['repeated'],4)
            self.assertEqual(len({i['course']['key'] for i in f['members']}),4)
            self.assertEqual(len({s.digest(i['course']['bars']) for i in f['members']}),1)
            self.assertEqual(len(f['members']),8)
            node=shutil.which('node') or next((Path.home()/'.nvm/versions/node').glob('*/bin/node'))
            code=(EXTRAS/'population/web/plot.js').read_text().split('\n',1)[1]
            hit="""const canvas={},$=()=>canvas;
              let runner;
              let chart=new Chart(pt=>{ runner=pt.r; });
              chart.hit=JSON.parse(process.argv[1]).map((r,i)=>({r,u:25+i*40,v:10}));
              canvas.onclick({offsetX:65,offsetY:10});
              console.log(JSON.stringify(runner))"""
            m=server.field('width1hard')['members']
            picked=json.loads(subprocess.check_output([node,'--input-type=module','-e',code+hit,s.dump(m)]))
            self.assertEqual((picked['id'],picked['age']),(name,c.START))
            def verify(member):
                d=json.loads(server.stream([member['job']]))[0]
                self.assertEqual((d['identity'],d['revision'],d['course']),
                    (entries[member['id']][1]['identity'],semantics(),member['course']))
                self.assertTrue(d['samples'])
            for i in [picked,m[0],*f['members']]:verify(i)
            b=Board(root/'isolated')
            with patch.object(v,'Board',lambda:b),patch.object(v,'capacity',return_value=True), \
                 ThreadingHTTPServer(('127.0.0.1',0),v.Player) as http:
                # open a fresh connection in each request thread
                def board():
                    return Board(root/'isolated')
                thread=threading.Thread(target=http.serve_forever,daemon=True)
                thread.start()
                def call(endpoint,d=None):
                    url=f'http://127.0.0.1:{http.server_port}/api/'+endpoint
                    r=urllib.request.Request(url,data=None if d is None else s.dump(d).encode(),headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(r,timeout=8) as response:return json.load(response)
                with patch.object(v,'Board',board):
                    try:
                        obj=dict(ids=[name],body='biped',sport='hurdles',length=1,tier='hard',index=19,
                            edit=[[6,12],[13.5,22],[20,32]])
                        key=call('custom',obj)['key']
                        self.assertEqual(call('custom',obj)['key'],key)
                        jobs=b.eligible(20,1)
                        self.assertEqual(len(jobs),1)
                        task=jobs[0]
                        self.assertEqual(task['kind'],'exhibit41')
                        result=v.consume41(**json.loads(task['params']))
                        self.assertIn('sha',result)
                        a=server.field(key)['members'][0]
                        self.assertEqual(a['course']['bars'],obj['edit'])
                        verify(a)
                        with patch.object(v,'Board',side_effect=AssertionError('scheduler access')), \
                             patch.object(v.scoring,'simulate',side_effect=AssertionError('scoring')):
                            for force,limit in [(True,v.CLOSE),(False,0)]:
                                http.offline=force
                                with patch.object(v,'CLOSE',limit):
                                    catalog=call('catalog')
                                    self.assertTrue(catalog['offline'])
                                    self.assertNotIn(key,{x['key'] for x in catalog['lists']})
                                    for width in [1,2]:
                                        for tier in ['ordinary','hard']:
                                            member=call(f'field/width{width}{tier}')['members'][0]
                                            tape=call('pack',[member['job']])[0]
                                            self.assertEqual((tape['course']['line'],tape['course']['tier']),(24*width,tier))
                                            self.assertTrue(tape['samples'])
                                    for endpoint,arg in [('custom',obj),('cancel',key)]:
                                        with self.assertRaises(HTTPError) as error:call(endpoint,arg)
                                        self.assertEqual(error.exception.code,400)
                                        error.exception.close()
                        self.assertEqual(call('cancel',key)['cancelled'],key)
                        with self.assertRaises(ValueError):server.field(key)
                    finally:http.shutdown();thread.join()
            b.db.close()

    def test_export_backfill_and_stability_windows(self):
        # Generated rows on the development/validation design only. No policy is run.
        with TemporaryDirectory() as tmp, patch.object(v,'ROOT',Path(tmp)), \
             patch.object(v,'SITE',Path(tmp)/'arena'), patch.object(s,'LOCAL'), \
             patch.object(s,'BULK'),patch.object(s,'FINAL'),patch.object(v,'tape_set'):
            roster=inventory.read(inventory.F/'shortlist.json')['records']
            for i in c.ARMS:
                r=roster[i]
                for t in ('dev','validation'):
                    for n in (1,2):
                        cases=data.panel(t,n)
                        rows=[dict(q,layout=data.layout(q),start='start',physics='physics',
                                   distance=24*n,metres=24*n,finish=True,time=6*n) for q in cases]
                        path=data.receipt(v.ROOT,t,n,i)
                        packet=dict(id=i,checkpoint=r['checksum'],adapter=data.VERSION,identity=data.identity(r),
                                    rows=rows,semantics=semantics(),panel=data.digest(cases),row_hash=data.digest(rows))
                        s.atomic(path,s.dump(packet).encode())
                        s.atomic(path.with_suffix('.proof'),s.dump(dict(sha=checksum(path))).encode())
            with patch.object(v,'info',side_effect=roster.__getitem__):
                v.anchors(c.ARMS)
            out=v.SITE/'metrics.json'
            doc=s.read(out)
            for key in ['dev1','dev2','validation1','validation2']:
                for i in c.ARMS:
                    self.assertEqual(doc[key][i]['ordinary']['rate'],1)
                    self.assertIsNone(doc[key][i]['hard']['pace'])
                    self.assertEqual(len(doc[key][i]['receipts']),1)
            s.atomic(out,s.dump(dict(doc,dev1={})).encode())
            v.backfill()
            self.assertEqual(s.read(out),doc)
            parent=s.read(v.SITE/'actors.json')['Fast'][1]
            code=(EXTRAS/'population/web/plot.js').read_text().split('\n',1)[1]
            probe="""
              const palette=['a','b','c'],gold='g',ice='i';
              const [parent,table]=JSON.parse(process.argv[1]);
              const rows=[parent];
              [0,1,0,0].forEach((rate,j)=>{
                const id='child'+j;
                table[id]={hard:{rate}};
                rows.push({...parent,id,career:'series',width:64,age:j+1,seed:1});
              });
              const points=kind=>chartModel({field:{course:{tier:'hard'}},rows,ages:[1,2,3,4],
                kind,mode:'crit',stage:'dev',split:true,table}).points.map(p=>p.y);
              console.log(JSON.stringify(['rate','loss','drawdown','auc','late'].map(points)));
            """
            node=shutil.which('node') or next((Path.home()/'.nvm/versions/node').glob('*/bin/node'))
            rates,loss,drawdown,area,sd=json.loads(subprocess.check_output(
                [node,'--input-type=module','-e',code+probe,s.dump([parent,doc['dev1']])]))
            self.assertEqual(rates,[1,0,1,0,0])
            self.assertEqual(loss,[1,0,1,1])
            self.assertEqual(drawdown,[1,1,1,1])
            self.assertEqual(area,[.5,.5,.5,.375])
            self.assertEqual(sd,[.5,3**.5/4])
            s.atomic(path.with_suffix('.proof'),b'{"sha":"wrong"}')
            with self.assertRaisesRegex(ValueError,'receipt digest'):
                v.frozen_panels(s.read(v.SITE/'actors.json'))
