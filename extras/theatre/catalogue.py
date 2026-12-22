"""Short prompts for the classroom. The outcome stays hidden until the presenter asks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Story:
    section: str
    folder: str
    film: str
    title: str
    key: str
    poster: int
    question: str
    options: tuple
    correct: int
    reveal: str
    detail: str
    evidence: str
    measure: str


PROGRAM = (
    Story("The puzzle","academy","Red_Light_Green_Light","Red light, green light","Preassigned",633,
          "After racing lessons, how many starts still pass both commands?",
          ("Most","About half","Fewer than 10%"),2,
          "Only 7 of 384 paired starts passed both.",
          "The same student gets a stop command and a travel command in two separate runs. "
          "At graduation 55 trials passed the stop command and 125 passed the travel command. "
          "Neither total tells us whether a single athlete can answer both.",
          "README.md","16 Academy students × 24 paired starts"),
    Story("The puzzle","academy","Graduation_Day","Graduation day","Preassigned",377,
          "Who finishes this particular 24 metre final legally?",
          ("Direct","Progressive","Academy","Nobody"),3,
          "All three were disqualified.",
          "This heat was chosen before the outcome was known. In the original Academy study, "
          "Direct finished 100 of 1,536 races, Progressive 79, and the sequential Academy 8. "
          "The starting weights and total practice budget matched within each seed.",
          "PROTOCOL.md","Original Academy • 96 races per graduate"),
    Story("The puzzle","memory","The_Vanishing_Hurdle","The vanishing hurdle","Selected examples",489,
          "Remove bar two and its cue. Do most runners now reach 15 metres?",
          ("Yes","No"),1,
          "Even an empty lane left 315 of 596 short.",
          "135 reached the marker on a solid course, 227 with an image in the sensors but no solid bar, "
          "and 281 without either. These are matched arrivals after a legal opening. "
          "Reaching that marker does not certify a legal race.",
          "BOTTLENECK.md","15 seeds • 596 eligible starts"),
    Story("Self-teaching","clinic","Three_Ages_of_Spring","Three ages of Spring","Start fixed in advance",507,
          "Which version finished the most races out of 144?",
          ("Academy budget","Classroom pick","Last update"),1,
          "The classroom pick finished 137. The last version fell back to 75.",
          "This specialist inherited earlier lessons. At exactly 12,582,912 actions it finished 11 times. "
          "It had already cleared the first two barriers 143 times. Another 1,310,720 actions got it to 137. "
          "These are snapshots of one training history. The middle checkpoint was deliberately selected.",
          "BUDGET_RESULT.md","Spring • 144 identical tests at each age"),
    Story("Self-teaching","teacher","Relay_of_One","A relay of one","Fastest selected success",1752,
          "How many of 144 new races will the selected relay finish?",
          ("None","1 to 11","12 or more"),0,
          "The 8.544 second relay failed all 144.",
          "Switching to a later policy at bar two and back at bar three produced a legal run. "
          "The search found wins on just two training starts. In 24 fresh poses crossed with six height orders, "
          "even the best script cleared two consecutive hurdles only twice.",
          "RELAY_RESULT.md","One career • 24 new poses × 6 layouts"),
    Story("Self-teaching","teacher","The_Time_Machine","The time machine","Preassigned",547,
          "In the finish camera, which version crosses first?",
          ("Early","Full handoff","Student","Dead heat"),1,
          "The full handoff won by just 4 milliseconds.",
          "The torso centre, sampled every 2 ms, decides this race. The slow replay shows a difference smaller "
          "than a normal 50 fps video frame. In a later eight-set study the student went faster when its learned "
          "adjustment was doubled. One specialist supplied both versions.",
          "STRIDE_RESULT.md","Spring • start 434004"),
    Story("The opponent","rival","The_Timing_Trap","The timing trap","Selected examples",512,
          "Can one rival slow Relay yet help Switch compared with fixed timing?",
          ("Yes","No"),0,
          "A well-timed warning for one runner backfired on the other.",
          "The rival chooses when to announce, never how hard to hit. A fixed two-second warning precedes "
          "seven seconds of reduced drive. These illustrations were selected for their contrast. "
          "Across 512 new starts, it cut Relay’s distance by 7.79 metres versus the tuned clock. "
          "It let Switch run an extra 16.02 metres. The same timing rule transferred poorly.",
          "README.md","12 PPO rivals • 512 starts per runner"),
    Story("The opponent","choices","The_Rival_Rewinds","The rival rewinds","Selected examples",692,
          "How often did feedback change the score in these 24 illustrations?",
          ("6","12","24"),0,
          "Three gains and three reversals, with 18 ties.",
          "The student could inspect alternative outcomes in practice. On the track it only sees the current runner "
          "and the time. Two chosen races show both directions. A separate test compares feedback with more PPO "
          "and with direct use of exactly the same outcome information.",
          "PROTOCOL.md","One parent and student • 24 illustrations"),
)
