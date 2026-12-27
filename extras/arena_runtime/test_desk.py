"""Exercise the classroom state machine with real CPU checkpoints, including discarded input."""
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from copy import copy
from unittest.mock import Mock

from arena_runtime.broadcast import Stadium
from arena_runtime.desk import Desk
from arena_runtime.settings import PRESETS, DEFAULT, Ticket, Physics
from arena_runtime.race import rerun
from arena_runtime.registry import Registry
from arena_runtime.timeline import Timeline, lens, pace, close_call
from arena_runtime.comparison import remove_crowd
from arena_runtime.player import dispatch
from arena_runtime.challenges import heats, arena_cards


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg = Registry()
        cls.ui = Stadium(cls.reg)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Desk(self.reg,Ticket(key=45017600),Path(folder.name))

    def click(self, *target):
        ui = self.ui
        im = ui.draw(self.d)
        self.assertEqual(im.shape,(1080,1920,3))
        for box, action in ui.regions:
            if action == target:
                x,y,w,h = box
                pos = x+w//2,y+h//2
                self.assertEqual(ui.target(*pos),action)
                dispatch(self.d,ui,Mock(),("click",*pos))
                return
        self.fail(f"{target} missing from {self.d.screen}")

    def test_challenge_cards_load_exact_examples_without_starting(self):
        d = self.d
        original = d.ticket
        d.key("2")
        self.click("challenges")
        d.key("escape")
        self.assertEqual((d.ticket,d.vote),(original,1))
        for index, card in enumerate(arena_cards()):
            d.key("q")
            self.assertEqual(d.screen,"challenges")
            if index%2:
                d.key(str(index+1))
            else:
                self.click("load",index)
            self.assertEqual(d.screen,"home")
            self.assertIsNone(d.vote)
            self.assertIsNone(d.film)
            self.assertEqual(d.ticket,card.ticket)
            self.assertEqual(d.challenge,card)
            d.key("2")
            self.click("duration",1)
            self.assertEqual(d.ticket.seconds,40)
            self.assertEqual(card.ticket.seconds,20)

    def school(self):
        # Exercise menu availability without inventing policy outputs. Never
        # start a race here. Real controllers have a separate receipt test.
        reg = copy(self.reg)
        reg.entries = {k:v for k,v in self.reg.entries.items() if v.mode!="academy"}
        for seed in (3301,3302):
            for card in heats(seed):
                if seed==3302 and card.name=="ages":
                    continue
                for title in card.ticket.names:
                    reg.entries[title] = replace(self.reg["Stride"],title=title,mode="academy")
        reg.names = tuple(reg.entries)
        self.d = Desk(reg, Ticket("pool",("Surge",),45017600), self.d.folder)
        return self.d

    def test_missing_ages_do_not_borrow_weights_from_another_student(self):
        d = self.school()
        d.key("q")
        self.assertEqual(d.student,3301)
        self.click("student",1)
        self.assertEqual(d.student,3302)
        self.ui.draw(d)
        self.assertNotIn(("load",4),[target for box,target in self.ui.regions])
        d.key("5")
        self.assertEqual(d.screen,"challenges")
        self.assertTrue(d.ticket.pool)
        self.click("back")
        self.assertEqual(d.student,3301)
        self.assertTrue(d.ticket.pool)

    def test_paired_student_draw_changes_only_athletes(self):
        d = self.school()
        d.key("q")
        d.key("left")
        d.key("6")
        chosen = d.ticket
        self.assertEqual((d.screen, d.student),("home",3302))
        self.assertEqual(chosen,heats(3302)[1].ticket)
        self.assertEqual(chosen.key,45330110)
        self.assertEqual(len(chosen.course()),7)
        d.key("q")
        d.key("right")
        self.click("load",5)
        self.assertEqual(d.ticket, replace(chosen,names=tuple(n.replace("3302","3301") for n in chosen.names)))
        d.key("q")
        d.key("7")
        self.assertEqual(d.ticket,heats(3301)[2].ticket)
        self.assertEqual(d.ticket.course(),chosen.course())
        d.key("q")
        d.key("5")
        self.assertFalse(d.ticket.hurdles)
        self.assertEqual(d.ticket.names,("Academy 3301 u004","Academy 3301 u028","Academy 3301 u128"))

    def test_selectable_academy_fields_reproduce_published_rehearsals(self):
        from arena_runtime.registry import ACADEMY
        path = ACADEMY.parent / "tickets"
        if not (path/"receipts").is_dir() or 3301 not in self.d.cohorts:
            self.skipTest("Pair with the Academy checkout or class package for the 3 live rehearsals")
        for i,c in enumerate(heats(3301)):
            d = Desk(self.reg,folder=self.d.folder)
            d.key("q")
            d.key(str(i+5))
            self.assertEqual(d.ticket,Ticket(**json.loads((path/(c.name+".json")).read_text())))
            self.assertEqual(d.ticket,c.ticket)
            d.key("space")
            d.race.finish()
            saved = json.loads((path/"receipts"/(c.name+".json")).read_text())
            from correction.archive_fixture import RUN
            from arena_runtime.race import files
            self.assertEqual(saved["files"],dict(files(),**{"running.py":RUN}))
            self.assertEqual(d.race.receipt(),dict(saved,files=files()))

    def test_only_real_active_checkpoints_are_selectable(self):
        d = self.d
        self.click("select",1)
        for k in "walker 3 r1536":
            d.key("space" if k==" " else k)
        self.assertEqual(d.matches(),["Walker 3 r1536"])
        self.click("pick","Walker 3 r1536")
        self.assertEqual(d.ticket.names[1],"Walker 3 r1536")
        self.click("select",0)
        self.click("pick",None)
        self.assertEqual(len(d.ticket.names),2)
        self.click("select",2)
        self.click("pick","Jolt")
        self.click("event","pool")
        self.assertEqual(d.ticket.names,("Point","Centre","Surge"))
        self.click("select",0)
        self.assertEqual(set(d.matches()),set(self.reg.compatible(True)))
        d.key("escape")
        self.click("event","hurdles")
        self.click("duration",-1)
        self.assertEqual(len(d.ticket.course()),35)

    def test_ticket_changes_and_custom_schedule(self):
        d = self.d
        self.click("key")
        for k in "453089021":
            d.key(k)
        d.key("backspace")
        d.key("2")
        d.key("space")
        self.assertEqual(d.ticket.key,45308902)
        self.click("event","mix")
        self.click("grid")
        self.click("band","middle")
        h0 = d.proposed().course()[2][1]
        self.click("cm",2,1)
        self.click("gap",50)
        self.click("apply")
        self.assertAlmostEqual(d.ticket.heights[2],h0*100+1)
        self.assertEqual(d.ticket.gap_cm,1050)
        self.click("sequence")
        self.click("insert")
        self.click("adjust","gravity",-10)
        self.click("adjust","drive",-1)
        self.click("apply")
        self.click("time",200)
        self.click("apply")
        self.assertEqual(d.ticket.schedule()[1],(2600,Physics(gravity=90,drive=99)))
        self.assertTrue(d.ticket.hurdles)
        self.assertEqual(len(d.ticket.schedule()),5)
        self.click("start")
        self.assertEqual(d.race.plan,d.ticket.schedule())
        self.assertEqual(d.race.lanes[0].e.bars,d.ticket.course())
        self.assertEqual(sum(x.calls for x in d.race.lanes),0)
        for _ in range(12):
            d.tick(.25)
        self.assertEqual(d.ms,0)
        for _ in range(13):
            d.tick(.2)
        self.assertEqual(d.ms,2600)
        self.assertEqual(d.race.active,Physics(gravity=90,drive=99))

    def test_shorter_race_never_invents_cues(self):
        d = self.d
        d.set_ticket(seconds=40,event="mix",barriers=True,physics=Physics(gravity=80),
                     plan=((20000,Physics(grip=70)),))
        self.click("duration",-1)
        self.assertTrue(d.notice)
        self.assertEqual(d.ticket.schedule(),((0,Physics(gravity=80)),))
        self.assertTrue(d.ticket.hurdles)
        self.click("event","moon")
        self.click("duration",1)
        self.click("duration",-1)
        self.assertEqual(d.ticket.event,"moon")
        self.assertEqual(len(d.ticket.schedule()),3)

    def test_time_pause_focus_intervention_and_receipt(self):
        d = self.d
        self.click("vote",0)
        self.click("start")
        d.key("space")
        self.assertEqual(d.screen,"paused")
        self.click("step",1)
        self.assertEqual(d.ms,20)
        self.assertAlmostEqual(pace(d.race.lanes[0],20),d.race.lanes[0].position(20)[0]/.02)
        self.click("power")
        self.click("adjust","gravity",-10)
        self.click("apply")
        self.assertEqual(d.race.pending[0]["effective"],200)
        self.click("speed")
        self.click("pause")
        for _ in range(3):
            d.tick(.24)
        self.assertEqual(d.ms,200)
        self.assertEqual(d.race.active,Physics(gravity=90))
        d.key("1")
        self.ui.draw(d)
        d.key("1")
        d.key("0")
        self.assertEqual(d.race.active,DEFAULT)
        self.assertEqual(d.film.view(200).active,DEFAULT)
        d.tick(.16)
        d.key("a")
        d.blur()
        d.tick(.5)
        self.assertEqual(d.ms,240)
        d.key("space")
        d.key("s")
        while d.screen=="live":
            d.tick(.20)
        self.assertEqual(d.screen,"score")
        self.ui.draw(d)
        d.score()
        self.assertEqual(d.doc["applied"],3)
        self.assertTrue(d.saved.exists())
        stamp = d.saved.read_bytes()
        rerun(d.doc,self.reg)
        self.click("compare")
        self.assertEqual(d.pair.cues,(200,400))
        self.assertEqual(d.pair.prefix_samples,(21,101,101))
        self.assertEqual(d.pair.scheduled.race.requests,[])
        self.assertIs(d.pair.crowd,d.film)
        self.assertEqual(d.pair.positions(1,200)[0],d.pair.positions(1,200)[1])
        self.assertNotEqual(d.pair.positions(0,1800)[0],d.pair.positions(0,1800)[1])
        d.key("2")
        self.assertEqual(d.compare_lane,1)
        self.click("jump",-1)
        d.act("seek",1.)
        self.assertEqual(d.ms,d.review_end)
        self.ui.draw(d)
        self.click("back")
        self.click("finish")
        self.assertIsNone(d.compare_lane)
        t = d.ms
        d.tick(.16)
        self.assertEqual(d.ms,t+40)
        d.tick(.04)
        self.assertEqual(d.ms,t+50)
        self.ui.draw(d)
        d.act("seek",.5)
        self.assertEqual(d.screen,"review")
        d.key("left")
        self.assertEqual(d.ms,d.race.ms//2-20)
        d.key("escape")
        d.key("escape")
        self.click("history")
        self.click("open",0)
        self.assertEqual(d.saved.read_bytes(),stamp)
        self.assertEqual(d.doc,json.loads(stamp))
        self.assertEqual(d.film.view(400).force,-150)
        self.assertEqual(d.film.view(600).force,0)
        d.key("r")
        self.assertEqual(d.ms,0)
        self.assertEqual(d.race.requests,[])

    def test_crowd_removal_preserves_announced_schedule(self):
        d = self.d
        d.event("mix")
        d.set_ticket(names=("Flux",))
        d.act("start")
        d.screen="live"
        for _ in range(26):
            d.tick(.20)
        d.key("a")
        while not d.race.done:
            d.tick(.20)
        d.score()
        pair = remove_crowd(d.film)
        self.assertEqual(pair.cues,(5200,))
        self.assertEqual(pair.scheduled.race.plan,d.race.plan)
        self.assertEqual(pair.scheduled.view(5200).active,Physics(gravity=25))
        self.assertEqual(pair.scheduled.view(5200).force,0)
        d.race.lanes[0].q[5][0] += 1e-6
        with self.assertRaises(ValueError):
            remove_crowd(d.film)

    def test_every_event_can_be_composed_and_started(self):
        d = self.d
        for event in PRESETS:
            d.act("event",event)
            d.act("lineup")
            d.act("power")
            initial = d.power
            d.act("adjust",d.keys[0],-10)
            d.key("escape")
            self.assertEqual(d.ticket.physics,initial)
            d.act("start")
            d.key("space")
            d.key("space")
            d.tick(.14)
            for key in ["g","0","s","2","3","h"]:
                d.key(key)
                self.ui.draw(d)
            self.assertEqual(d.screen,"help")
            d.escape()
            d.escape()
            self.assertEqual(d.screen,"confirm")
            d.act("discard")
            self.assertEqual(d.screen,"home")
            self.assertFalse(list(d.folder.glob("*.json")))

    def test_common_camera_fits_while_moving(self):
        camera = (-7.,40.)
        for i in range(5001):
            xs = (i/50*7, i/50*1.2, i/50*4.)
            camera = lens(camera,xs)
            left, span = camera
            if max(xs) <= 25:
                self.assertEqual(camera,(-7.,40.))
            self.assertGreaterEqual(span,40.)
            for x in xs:
                self.assertGreater((x-left)/span,.1699)
                self.assertLess((x-left)/span,.8901)

    def test_no_ineligible_photo_finish_or_fake_lead(self):
        doc = dict(lanes=[dict(mm=v,legal=ok) for v,ok in
                          [(40000,False),(19012,True),(19012,True)]])
        self.assertEqual(close_call(doc),(1,2,0.))
        doc["lanes"][2]["legal"] = False
        self.assertIsNone(close_call(doc))

    def test_live_pool_changes_and_replay(self):
        d = self.d
        d.act("event","pool")
        self.click("start")
        d.key("space")
        d.key("space")
        d.tick(.1)
        d.key("d")
        d.tick(.1)
        self.assertEqual(d.race.active.current,-70)
        d.key("p")
        d.act("adjust","density",10)
        d.act("adjust","viscosity",10)
        d.key("space")
        d.key("space")
        d.tick(.20)
        self.assertEqual(d.race.lanes[0].m.opt.wind[0],-.7)
        d.key("0")
        while not d.race.done:
            d.tick(.20)
        d.score()
        self.assertEqual(len(d.doc["winners"]),1)
        verified = Timeline.replay(d.doc,self.reg)
        self.assertEqual(verified.views,d.film.views)
        self.click("compare")
        self.ui.draw(d)
        d.key("escape")
        self.click("inspect",0)
        self.ui.draw(d)


if __name__ == "__main__":
    unittest.main()
