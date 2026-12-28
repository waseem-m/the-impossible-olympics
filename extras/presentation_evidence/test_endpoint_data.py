"""No simulation or writes to research inputs. The private tests read only validation packets."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import endpoint_data as ed
from .safety import Hold, digest, sha

WORKSPACE=Path(__file__).resolve().parents[3]


def scenario(distance):
    return dict(key=ed.FIRST,tier="nominal",distance=distance,dt=.002,repeats=distance//24,
                layout=[[6.,12],[13.,22],[20.,32]]+([[27.,22],[34.,32],[41.,12]] if distance==48 else []),
                start="a"*64,physics="b"*64)


def success(case):
    d=case["distance"]
    tick=3600 if d==24 else 8000
    return dict(case,finish=True,time=tick*.002,elapsed=tick*.002,commands=tick//4,
                failure=None,prefix=d//8,metres=d+.001,peak=d+.001)


class EndpointInputs(unittest.TestCase):
    def test_endpoint_physical_and_adjudication_checks(self):
        for d in (24,48):
            case=scenario(d)
            row=success(case)
            ed.validate(row,case)
            for error in (dict(layout=[]),dict(tier="hard"),dict(start="wrong"),dict(physics="wrong"),
                          dict(distance=12),dict(commands=row["commands"]+1),dict(prefix=d//8-1),
                          dict(time=None),dict(failure="fall"),dict(peak=float("nan")),
                          dict(metres=d-.001),dict(elapsed=13*d/24),dict(dt=.004)):
                with self.subTest(d=d,error=error),self.assertRaises(Hold):
                    ed.validate(dict(row,**error),case)

    def test_endpoint_judge_scope_and_native_clock(self):
        ident=ed.ENDPOINTS[0]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"policy.pt"
            path.write_bytes(b"fixture")
            def source(label):
                return dict(record=dict(source=label,weights=str(path),checksum=sha(path)),identity=label)
            person=dict(A=source("A"),C=source("C"),B_identity="A")
            spec=dict(participants={ident:person},scenarios={str(d):[scenario(d)] for d in (24,48)})
            for d,label in ((24,"A"),(48,"A"),(48,"C")):
                case=scenario(d)
                bars=tuple(map(tuple,case["layout"]))
                sim=SimpleNamespace(load=Mock(return_value="actor"),jump=Mock(return_value=success(case)))
                final=SimpleNamespace(panel=lambda stage,n:ed._panel(n*24),
                                      layout=Mock(return_value=bars),identity=lambda r:r["source"])
                with patch.object(ed,"_engine",return_value=(final,sim)):
                    fn=ed.judge(Path(folder),spec,ident,d,label=label)
                    with self.assertRaises(Hold):
                        fn(dict(case,key=ed.FIRST-1))
                    final.layout.return_value=bars[::-1]
                    with self.assertRaises(Hold):
                        fn(case)
                    sim.jump.assert_not_called()
                    final.layout.return_value=bars
                    self.assertEqual(fn(case),success(case))
                    sim.jump.assert_called_once_with(person[label]["record"],"actor",ed.FIRST,bars,
                                                     d//2,line=d,native_sensors=True)
                    sim.jump.return_value=dict(success(case),physics="changed")
                    with self.assertRaises(Hold):
                        fn(case)
            path.write_bytes(b"wrong weights")
            with patch.object(ed,"_engine",return_value=(final,sim)), self.assertRaises(Hold):
                ed.judge(Path(folder),spec,ident,48)


@unittest.skipUnless((WORKSPACE/ed.ORIGINAL/"training-lock.json").exists()
                     and (WORKSPACE/ed.LOCAL/"r41/active.json").exists(), "Private archived inputs required")
class ArchivedInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec=ed.build(WORKSPACE)

    def test_endpoint_archive_integrity(self):
        spec=self.spec
        self.assertEqual(len(spec["participants"]),24)
        self.assertEqual({x["seed"] for x in spec["participants"].values()},set(ed.SEEDS))
        self.assertEqual(sum(len(sc) for sc in spec["scenarios"].values())*24,8448)
        ident=ed.OVERRUN["id"]
        a=ed.reference(WORKSPACE,spec,ident,48,"A")
        case=spec["scenarios"]["48"][110]
        self.assertEqual(digest(a[110]),ed.OVERRUN["row_sha"])
        with self.assertRaises(Hold):
            ed.validate(a[110],case)
        with self.assertRaises(Hold):
            ed.validate(dict(a[110],commands=1482),case,_original=ident)
        with self.assertRaises(Hold):
            ed.validate(a[110],case,_original=ed.ENDPOINTS[0])

    def test_endpoint_archive_rejects_swaps_and_wrong_ages(self):
        ident=ed.ENDPOINTS[0]
        spec=deepcopy(self.spec)
        a=spec["participants"][ident]["A"]
        for label in ("A","C"):
            with patch.dict(spec["participants"][ident][label]["validation"],{"24":"wrong"}),self.assertRaises(Hold):
                ed.reference(WORKSPACE,spec,ident,24,label)
        with patch.dict(a,identity="wrong"),self.assertRaises(Hold):
            ed.reference(WORKSPACE,spec,ident,48,"A")
        with patch.dict(a["record"],checksum="wrong"),self.assertRaises(Hold):
            ed.reference(WORKSPACE,spec,ident,48,"A")
        old=a["record"]
        job=ed.data(Path(old["weights"]).parent/"job.json")
        for error in (dict(age=ed.AGE//2),dict(seed=ed.SEEDS[1]),dict(weights="unregistered.pt")):
            with self.subTest(error=error),self.assertRaises(Hold):
                ed._career(WORKSPACE/ed.ORIGINAL,ident,dict(old,**error),job)
