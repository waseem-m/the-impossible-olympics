"""Small offline samples using local training checksums, never the locked scenarios."""
import json, subprocess, shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from . import viewer, presentation, native_plan, studies, contracts, events, inventory, supplements
from .ledger import Board
from .provenance import OUT,EXTRAS
from population import server,store,scoring
from finish_line import data

class Delivery(TestCase):
    def test_player_packet_roundtrip(self):
        with TemporaryDirectory() as tmp,patch.object(viewer,'SITE',Path(tmp)),\
             patch.object(store,'LOCAL'),patch.object(store,'BULK'),patch.object(store,'FINAL'):
            viewer.configure()
            r=inventory.read(inventory.F/'shortlist.json')['records']['Fast']
            m=viewer.meta('Fast',r,group='critic',parent='Fast',width=64,study='II',age=100)[1]
            for n in (1,2):
                for t in ('ordinary','hard'):
                    viewer.emit('Fast',r,m,scoring.course('biped','hurdles',n,t))
            v=viewer.update({'Fast':[r,m]}, {})
            self.assertEqual(v['actors'],1)
            self.assertEqual(len(server.listings()['lists']),4)
            key=server.field('width2hard')['members'][0]['job']
            raw=json.loads(server.stream([key]))[0]
            self.assertEqual(raw['identity'],m['identity'])
            self.assertIn('samples',raw)
            self.assertLess(raw['error_um'],500)
    def test_event_records(self):
        from .test_integration import Integrated
        Integrated.setUpClass()
        with patch.object(events,'resolve',side_effect=lambda b,r:r):
            for v in ('v1','v2'):
                f=events.fields(Integrated.book,v)['fields']
                for name,group in f.items():
                    self.assertTrue(set(group['anchors']).issubset(group['ids']))
                    for i in group['ids']:inventory.valid_source(group['records'][i])
    def test_display_and_routing(self):
        with TemporaryDirectory() as tmp,patch.object(presentation,'REPORT',Path(tmp)):
            self.assertEqual(presentation.refresh()['points'],0)
            node=shutil.which('node') or next((Path.home()/'.nvm/versions/node').glob('*/bin/node'))
            for content in [(Path(tmp)/'index.html').read_text().split('<script>')[1].split('</script>')[0],
                            (EXTRAS/'population/web/main.js').read_text()]:
                subprocess.run([node,'--input-type=module','--check'],input=content,text=True,check=True)
            b=Board(Path(tmp))
            with b.transaction():
                supplements.register(b)
                supplements.register(b)
            self.assertEqual(b.db.execute("select count(*) from task where kind='report'").fetchone()[0],170)
            b.db.close()
    def test_peak_definitions(self):
        r=[dict(career='example',age=a,seed=s,rate=float(j==a),historical_rate=None,metres=24,tier='ordinary',split='dev')
           for a in range(3) for j,s in enumerate(contracts.SEEDS)]
        z=presentation.peaks(r)[0]
        self.assertEqual(z['peak_of_mean_loss'],0)
        self.assertAlmostEqual(z['mean_of_seed_losses'],2/3)
    def test_predecessor(self):
        src=inventory.read(inventory.F/'shortlist.json')['records']
        for n in ('Fast','Living2','Mix2'):
            self.assertEqual(len(src[n]['checksum']),64)
        # Confirm no old roster-size predicate survives, even for an empty eligible set.
        for s in contracts.STUDIES:
            seen=set()
            for b in range(3):seen.update(contracts.race_keys(s,b))
            self.assertEqual(len(seen),528)
