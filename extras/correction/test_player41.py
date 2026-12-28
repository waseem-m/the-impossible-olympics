"""Loopback integration on exhibition-only races and an isolated scheduler."""
import json,shutil,subprocess,threading,urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from . import viewer as v, inventory, contracts as c
from .ledger import Board
from .provenance import EXTRAS,semantics
from population import server,store as s

class PlayerTest(TestCase):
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
                def call(endpoint,d):
                    url=f'http://127.0.0.1:{http.server_port}/api/'+endpoint
                    r=urllib.request.Request(url,data=s.dump(d).encode(),headers={'Content-Type':'application/json'})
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
                        self.assertEqual(call('cancel',key)['cancelled'],key)
                        with self.assertRaises(ValueError):server.field(key)
                    finally:http.shutdown();thread.join()
            b.db.close()
