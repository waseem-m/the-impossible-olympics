"""Build a portable contact sheet for the actual Live desktop checks."""
from html import escape
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "generated/display/20-81001"
MODES = [
    ("Biped", "The new gait", "The purple policy controls six motors. Compare its supported lead changes with the orange hopper."),
    ("Legs", "One policy for both legs", "Each leg has a separate view of its own joints, the torso and the clock. The same trained weights drive both legs in the purple lane."),
    ("Partner", "A frozen right-leg controller", "The right leg keeps acting. Only the left controller trained further. The two noise levels describe training, not the race."),
    ("Qualifier", "The Qualifier", "Flat Earth opens a five-event exhibition. The runners trained for 20 seconds per episode."),
    ("Moon_Bounce", "Moon Bounce", "The field temporarily drops to one quarter of Earth gravity."),
    ("Butter_Track", "Butter Track", "Friction falls to 5% during the intervention. The simulated feet may slide even when in contact."),
    ("Sleepy_Leg", "Sleepy Leg", "Rear drive falls to 35%. The front motors retain full drive."),
    ("Medley", "The Medley", "Four five-second legs take the field from Earth to low gravity, ice and Earth again."),
    ("Relay", "Controller exchange", "K exchanges the Atlas and Jolt policies. The ghosts keep their original controllers under the same physics."),
    ("Crowd_control", "Crowd control", "The operator changes the physics for all three independent simulations."),
    ("Shuffle", "A secret schedule", "The course has a seeded schedule. The manual override takes precedence until released."),
    ("Hurdles", "Seven obstacles", "The runners do not sense a barrier in advance. The collision and clearance counts come from the simulation."),
    ("Swimmer", "Swimmer", "The gold cross follows the centre of mass. The extra view uses an alternative reward based on the root position.")
]
HEADER = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'self' file: 'unsafe-inline'; font-src data: 'self' file:; img-src 'self' file:">
<link rel="stylesheet" href="../../../classroom/fonts.css">
<title>Live at the Impossible Olympics</title>
<style>
*{box-sizing:border-box}body{background:#04152c;color:#fff;margin:0;font:400 clamp(16px,1.48vw,21px)/1.45 Lane,Arial,sans-serif}
main{width:min(93vw,67em);margin:3em auto}h1,h2,h3{font-weight:900;margin:.19em 0;line-height:1.04}
h1,h2{text-transform:uppercase;font-style:italic}h1{font-size:clamp(39px,5.7vw,79px)}
h2{font-size:clamp(27px,3.85vw,48px)}strong{color:#f9c742}
p{margin:.7em 0;max-width:43em;color:#d4e1f3}img{width:100%;height:auto;display:block}
nav{display:flex;flex-wrap:wrap;gap:.45em 1.5em;margin-top:1.4em}
a{color:#6de7fc;text-underline-offset:.21em;font-weight:700}a:hover{color:white}a:focus-visible{outline:2px solid yellow;outline-offset:4px}
article{margin:3.3em 0 1em;border-top:1px solid #2a496c;padding-top:1.4em}
article small{color:#9eb5d4;font-weight:700;letter-spacing:.084em;text-transform:uppercase}
figure{margin:1.15em 0}footer{font-size:.88em;margin:1.1em 0;display:flex;flex-wrap:wrap;gap:.42em 1.6em}
</style><main id="top">
<h1>The Impossible Olympics <strong>Live</strong></h1>
<p>These frames show real 20-second runs captured from the Linux application using SDL’s off-screen display. Select an image to inspect it at full resolution. Each heat was simulated again from its recorded inputs to check the replay.</p>
<p>The exhibition uses its fixed Cup starts. All other modes use start 81001. In the four interactive events the display test calls Moon after 1.25 seconds. It also presses K, which changes controllers only in Relay.</p>
"""


def build():
    blocks = [HEADER, "<nav>"]
    for key, title, _ in MODES:
        blocks.append(f'<a href="#{key}">{escape(title)}</a>')
    blocks.append("</nav>")
    for i,(key,title,note) in enumerate(MODES):
        path = TARGET / key
        race = json.loads((path / "race.json").read_text())
        d = race["plan"]
        assert d["seconds"] == 20 and d["mode"].replace(" ", "_")==key
        assert len(race["metres"])==3 and len(race["state_action_sha256"])==(6 if key=="Relay" else 3)
        assert (race["points"] is not None)==(3<=i<=7)
        assert (len(race["inputs"])>0)==(8<=i<=11)
        if race["inputs"]:
            assert race["inputs"][0][:2]==[25,"physics"]
        blocks.append(f'<article id="{key}"><small>Live exhibition &nbsp; / &nbsp; Start {d["key"]}</small>')
        blocks.append(f'<h2>{escape(title)}</h2><p>{escape(note)}</p>')
        blocks.append(f'<figure><a href="{key}/running.jpg"><img src="{key}/running.jpg" loading="lazy" width="1920" height="1080" alt="{escape(title)} at about six seconds"></a></figure>')
        blocks.append('<footer>')
        for k,caption in (("ready","Starting lineup"),("running","During the race"),("finish","Finish and scores"),("alternate","Alternative view")):
            if k=="alternate" and not (path/(k+".jpg")).is_file():
                continue
            assert (path/(k+".jpg")).read_bytes()[:2]==b"\xff\xd8"
            blocks.append(f'<a href="{key}/{k}.jpg">{caption}</a>')
        blocks.append(f'<a href="{key}/race.json" download>Replay data</a><a href="#top">All events</a></footer></article>')
    blocks.append("</main></html>")
    (TARGET/"index.html").write_text("\n".join(blocks)+"\n",encoding="utf8")
    print(len(MODES),"Live checks and",len(list(TARGET.glob("*/*.jpg"))),"frames")


if __name__=="__main__":
    build()

