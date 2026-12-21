"""What changed between policies, and what stayed fixed."""

from academy.report_art import (
    NIGHT,
    INK,
    SUB,
    CLOUD,
    PAPER,
    WHITE,
    GOLD,
    ORANGE,
    BLUE,
    TEAL,
    WARM,
    VIOLET,
    TINT,
    L,
    R,
    WIDTH_IN,
)


def course(s, y):
    s.box(L, y, WIDTH_IN, 103, NIGHT, 7)
    s.word(L + 14, y + 20, "24 METRES    /    12 SECONDS", 10.1, WHITE, "blk")
    s.word(R - 14, y + 20, "One of six orders", 9.5, CLOUD, "bold", "r")
    x = L + 28
    dx = (WIDTH_IN - 56) / 24
    ground = y + 73
    s.rule(x, ground, x + 24 * dx, ground, CLOUD, 1)
    for d in range(25):
        u = x + d * dx
        s.rule(u, ground, u, ground + (6 if d % 2 == 0 else 3), CLOUD, 0.8)
    for d, title in ((0, "Start"), (6, "6 m"), (13, "13 m"), (20, "20 m"), (24, "24 m")):
        s.word(x + dx * d, ground + 20, title, 9.1, WHITE, "bold", "c")
    for d, h, c in ((6, 12, ORANGE), (13, 22, BLUE), (20, 32, GOLD)):
        u = x + dx * d
        s.box(u - 2, ground - h, 4, h, c)
        s.box(u - 4, ground - h, 8, 2, WHITE)
        s.word(u, ground - h - 6, f"{h} cm", 9.5, c, "blk", "c")
    s.rule(x, ground - 25, x, ground, WHITE, 2)
    z = x + dx * 24
    for i in range(6):
        for j in range(2):
            s.box(z + 4 * j - 4, ground - 24 + 4 * i, 4, 4, CLOUD if (i + j) % 2 else "#355581")


def methods(s):
    s.start(
        2,
        "Formulation   /   Grading the athlete",
        "A race is a sequence of motor decisions",
        "Every eight milliseconds, one policy controls six joints. A stumble changes the next observation, the cost of another step and the chance of reaching the next bar.",
    )
    course(s, 152)
    s.lines(
        L,
        273,
        WIDTH_IN,
        "Horizontal spacing follows the course. Bar heights are enlarged for readability. "
        "A legal finish requires three valid jumps in order, no fall and arrival by 12 s. Each start counts once.",
        10.1,
        13.5,
        count=2,
    )
    s.heading(320, "What the runner knows")
    s.lines(
        L,
        341,
        WIDTH_IN,
        "The simulator holds the body state, contact and reward history, lesson, clock, course and any scheduled push. "
        "The feedforward actor gets a 64-number observation. It sees scaled joint motion, torso height and tilt, time left, "
        "station and jump cues, and a local obstacle signal inside 3.6 m. Absolute track position, training order, future pushes "
        "and later obstacles stay hidden. A station cue includes displacement from home.",
        10.7,
        14.5,
        count=5,
    )
    s.heading(431, "Why Gaussian PPO?")
    s.lines(
        L,
        452,
        WIDTH_IN,
        "Coordinating six continuous motors makes a discrete menu costly. A diagonal Gaussian explores around a learned "
        "mean with six learned log spreads. A critic estimates the baseline. PPO reuses a fresh rollout for several "
        "passes. Clipping limits the incentive for large changes on sampled actions. It gives no retention guarantee "
        "for a skill missing from current practice. [1-3]",
        10.7,
        14.5,
        count=4,
    )
    s.box(L, 516, WIDTH_IN, 67, PAPER, 6)
    s.word(L + 13, 538, "Clipped objective per sample", 11.1, TEAL, "blk")
    s.word(R - 14, 538, "min( r A, clip(r, 0.8, 1.2) A )", 12.4, INK, "blk", "r")
    s.lines(
        L + 13,
        557,
        WIDTH_IN - 26,
        "r is the new density divided by the rollout density at the sampled action. A is the generalized advantage estimate. "
        "Only the executed motor commands are clipped to [-1, 1]. Exams use clipped means.",
        10,
        13,
        INK,
        count=2,
    )
    s.heading(610, "Practice provides feedback before a finish")
    s.lines(
        L,
        631,
        WIDTH_IN,
        "Discounted rewards favour stability at home or speed and alternating support on the track. "
        "Jump drills pay for new lift. Obstacle lessons reward progress, clearance and landing. "
        "A clean passage with enough lift earns 300 before scaling. First hits cost 80 per bar, falls cost 20, and effort costs "
        "0.001 times squared command magnitude. Multiply totals by 0.06. Shaping can favour a high return in a losing race.",
        10.65,
        14.2,
        count=5,
    )
    s.call(
        707,
        72,
        "The examiner uses physics",
        "At the first torso crossing require prior foot contact, at least 80 ms of flight 1.5 cm clear of the floor, "
        "full passage without a hit, foot landing within 250 ms of flight end and another 200 ms upright. "
        "Contacts and geometry are checked every 2 ms.",
        count=3,
    )
    s.end("Methods   /   environment.py, exam.py, measure.py   /   References on page 12")

    s.start(
        3,
        "Design   /   Fixed before comparison",
        "Seven coaches share one budget",
        "Give each student 12,582,912 simulator decisions, including falls and partial attempts. "
        "A coach can spend half of them preparing or go straight to the race.",
    )
    s.heading(168, "128 units of practice", "One unit = 98,304 decisions")
    s.plans(184)
    s.heading(430, "What each coach changes")
    rowset = [
        (
            "Progressive",
            "Low, medium, then full bars. Difficulty increases on the clock, even after failures.",
        ),
        ("Academy", "Six preparatory skills in blocks. Full racing starts halfway through training."),
        ("Mixed", "Same lesson counts. Shuffle practice and reserve four race units for the end."),
        (
            "Refreshers",
            "Teach 75% of each block first. Interleave the rest with racing in eight cycles.",
        ),
        (
            "No vertical",
            "Put the eight vertical units into moving jumps. The first 28 units match Academy.",
        ),
        ("Run first", "Teach flat travel before balance and recovery. Keep the same lesson counts."),
    ]
    for j, (name, info) in enumerate(rowset):
        y = 452 + 19 * j
        s.word(L, y, name, 10.4, TEAL if j < 4 else VIOLET, "blk")
        s.word(L + 84, y, info, 10.2, INK, "reg", limit=WIDTH_IN - 84)
    s.call(
        566,
        83,
        "One learning rate for all coaches",
        "Two pilot seeds per coach produced 19 legal finishes in 336 starts at 0.00022 and 8 in 336 at "
        "0.00034. The rule weighted legal finishes and mean fraction cleared in order equally. "
        "Scores were 0.1478 and 0.0868. All coaches used 0.00022. The higher rate gets its own check on page 10.",
        WARM,
        TINT,
        count=3,
    )
    s.heading(677, "What every coach inherited")
    s.lines(
        L,
        698,
        WIDTH_IN,
        "Within each of 16 seed blocks all seven policies start identically. Each keeps its weights, optimizer and "
        "exploration across lessons. Separate actor and critic networks use two 64-unit tanh layers. Each of 6,144 updates "
        "uses 16 streams × 128 steps, seven epochs, batch 256, Adam, discount 0.993 and GAE 0.965. Initial spread is 0.50, "
        "with no entropy bonus or advantage normalization. Hold the rate for half the budget, then taper to 0.00004.",
        10.65,
        14.8,
        count=6,
    )
    s.end(
        "Schedules   /   PROTOCOL.md, SCREEN.md, timetable.py   /   The two purple labels are secondary tests"
    )


READINGS = [
    (
        "ACML, lecture 10, pp. 29-36",
        "Actor-critic, PPO and Gaussian actions",
        "https://acml.teddylazebnik.com/rl-course/slides/ACML_RL_Lecture10_Policy_Gradients_and_Actor-Critics.pdf#page=29",
    ),
    (
        "Haifa course summary, pp. 9-11",
        "PPO and generalized advantage estimation",
        "https://teddylazebnik.com/files/haifa_rl_course/course_summary.pdf#page=9",
    ),
    ("Schulman et al., 2017 and 2015", "PPO and GAE", "https://arxiv.org/abs/1707.06347"),
    (
        "Narvekar et al., JMLR 2020",
        "Curriculum design, sequencing and transfer",
        "https://jmlr.org/papers/v21/20-212.html",
    ),
    (
        "Wolczyk et al., NeurIPS 2021",
        "Continual World and forward transfer",
        "https://arxiv.org/abs/2105.10919",
    ),
    (
        "Rudin et al., CoRL / PMLR 2022",
        "Progressive locomotion training",
        "https://proceedings.mlr.press/v164/rudin22a.html",
    ),
    (
        "Rolnick et al., NeurIPS 2019",
        "CLEAR and experience replay",
        "https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html",
    ),
]


def scope(s):
    s.start(
        12,
        "Interpretation   /   Further reading",
        "What the Academy can establish",
        "The intervention is a complete training schedule. It changes which experiences are possible, when the network encounters them and which rewards it receives.",
    )
    s.heading(165, "Boundaries of the comparison")
    s.lines(
        L,
        187,
        WIDTH_IN,
        "Direct spends twice as long on the full race. The four equal-dose curricula share aggregate lesson counts, "
        "yet order also changes the learning rate during each lesson, the length of practice blocks and the chance "
        "to reach later obstacles. The vertical test reallocates eight units to moving jumps. It cannot isolate "
        "vertical practice from the opportunity cost of that replacement.",
        10.8,
        14.4,
        count=5,
    )
    s.lines(
        L,
        269,
        WIDTH_IN,
        "All students face the same 96 starts at graduation. Independent replication comes from 16 training seeds. "
        "A sparse pass table, skewed differences or correlated resets can leave large uncertainty. The tests cover "
        "one simulated biped, reward design and controller family. Different bodies, real hardware or a longer season could change the ranking.",
        10.8,
        14.4,
        count=5,
    )
    s.heading(350, "Course methods and research extensions")
    s.lines(
        L,
        372,
        WIDTH_IN,
        "Both Haifa semesters and ACML form the course boundary. The finite-horizon formulation, partial observations, "
        "exploration, actor-critic update and continuous actions follow course material [1-3]. The parent project compares algorithms. "
        "Here PPO stays fixed. MuJoCo, timing, rendering and statistical checks support the experiment.",
        10.8,
        14.4,
        count=4,
    )
    s.lines(
        L,
        440,
        WIDTH_IN,
        "Curriculum research [4] motivates the schedule comparisons. Continual World [5] asks how fast new skills "
        "are learned alongside what is forgotten. We test both with a biped. Rudin et al. [6] used a curriculum "
        "on a quadruped. Here progression follows a fixed timetable. CLEAR [7] reduced forgetting through replay. "
        "Our refreshers spend new on-policy steps. The tasks differ, so only local baselines yield comparable scores.",
        10.8,
        14.4,
        count=5,
    )
    s.heading(520, "Sources", "Click an author or course to open the source")
    for j, (k, topic, url) in enumerate(READINGS, 1):
        y = 523 + 19 * j
        s.word(L, y, f"[{j}]", 9.8, SUB, "bold")
        if j == 3:
            s.link(L + 20, y, "Schulman et al., PPO (2017)", url, 153, 9.9)
            s.link(
                281, y, "Schulman et al., GAE (2015)", "https://arxiv.org/abs/1506.02438", 240, 9.9
            )
        else:
            s.link(L + 20, y, k, url, 205, 9.9)
            s.word(281, y, topic, 10.1, INK, "reg", limit=R - 281)
    s.call(
        680,
        98,
        "Reproduce the study from extras/",
        "Run ./run -m academy.validate for the compact statistical checks. "
        "To regenerate all 10,752 graduation races, run ./run -m academy.umpire results/academy/recheck --published "
        "with a fresh output directory. See academy/README.md for the training commands, "
        "course sources, interactive report card and motion checks.",
        count=4,
    )
    s.end("The Impossible Olympics   /   Olympic Academy   /   2026 development study")
