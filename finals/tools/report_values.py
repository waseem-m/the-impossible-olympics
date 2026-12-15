"""Link key reported values to their rows and check numerical rounding.

This is a check of this specific report. If a re-training changes a result,
review the text and data together. Never change data to make the check pass.
"""
import argparse
from functools import lru_cache
import csv
from pathlib import Path
import re
import statistics
import subprocess

ROOT=Path(__file__).resolve().parents[1]
TABLES=ROOT/"generated/tables"
OUTPUT=TABLES/"report_values.csv"


@lru_cache(None)
def read(path):
    with (ROOT/path).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def collect(available=False):
    entries=[]
    def add(page,measure,src,field,shown,op="single",**where):
        path=src if "/" in src else f"generated/tables/{src}.csv"
        if available and not (ROOT/path).is_file():
            return
        data=[r for r in read(path) if all(r[k]==str(v) for k,v in where.items())]
        assert data,(measure,path,where)
        vals=[float(r[field]) for r in data]
        def single():
            v,=vals
            return v
        def top_gap():
            x,y=sorted(vals,reverse=True)[:2]
            return x-y
        value={"single":single,"top two difference":top_gap,
               "mean":lambda:statistics.mean(vals),"minimum":lambda:min(vals),
               "maximum":lambda:max(vals),"percent":lambda:100*single(),
               "millions":lambda:single()/1e6}[op]()
        decimals=len(shown.partition(".")[2])
        inferred=format(value,"."+str(decimals)+"f")
        assert inferred==shown,(page,measure,shown,inferred,path,where)
        entries.append(dict(page=page,measure=measure,source=path,
                            match=" | ".join(f"{k}={v}" for k,v in where.items()),
                            input_rows=len(vals),column=field,operation=op,full_value=value,
                            rounded=shown))
    for trigger,v in [('P','-2.24'),('T','0.96'),('C','1.26'),('S','-0.30')]:
        add(1,"Opening result, metres","paired",trigger,v,"mean")
    add(1,"Second group, metres","repeat_pairs","T","-0.46","mean",event="All",cut="finish")
    add(1,"Biped full gait goal (%)","walker_test","goal","95","percent",classroom=1)
    for field,value in [('dx','0.02637'),('value','-0.00471'),('next_value','0.15770'),
                        ('delta','0.18877'),('gae_next','-0.25340'),('gae','-0.05195')]:
        add(5,"Atlas decision 22","one_decision",field,value,name="Atlas")
    for field,value in [('gae_next','-0.18491'),('gae','0.01311')]:
        add(5,"Jolt decision 22","one_decision",field,value,name="Jolt")
    for field,value in [('z2','1.442'),('ratio','1.377'),('effective','1.2')]:
        add(5,"Raw command and PPO ratio","policy_ratio",field,value)
    for phase,amount in [('grid','7.76'),('advance','1.05')]:
        add(6,"Validation margin, metres",f"evidence/{phase}/summary.csv","score",amount,"top two difference")
    for method,v in [("MC","9.06"),("Baseline","7.88"),("TD","0.55"),("PPO","40.68")]:
        add(7,method+" test distance","algorithm_seed","score",v,"mean",round=512,method=method)
    add(7,"Faster TD, metres","cadence_summary","mean","-0.75",metric="score")
    for noise,v in [("-1.5","30.15"),("-0.5","40.68"),("0.0","32.04")]:
        add(8,"Bounded mean policy, metres","noise","deterministic",v,log_std=noise)
    add(8,"Advantage of deterministic deployment","noise","det_minus_sample","5.19",log_std="-0.5")
    for epoch,v in [(0,"1.042"),(128,"0.327"),(512,"0.238")]:
        add(8,"Gradient variance ratio","variance_seed","ratio",v,"mean",round=epoch)
    for m,v in [("MC","3.18"),("Baseline","9.17"),("PPO","38.62")]:
        add(9,"Extended comparison, metres","mc_extended_test","score",v,"mean",method=m)
    for method,v in [("MC","185"),("TD","192"),("PPO","448")]:
        add(9,"Mean CPU seconds per training run","ledger","cpu_seconds",v,"mean",phase="compare",method=method)
    for arm,v in [("one_pass","-16.67"),("td","-34.32"),("returns","-20.46"),("wide","-2.12")]:
        add(9,"Change against PPO, metres","components_seed","paired",v,"mean",variant=arm)
    for field,v in [("mean","-2.24"),("median","-6.29"),("loo_min","-5.64"),("loo_max","0.01")]:
        add(10,"Jolt minus Atlas, metres","headline",field,v,metric="P")
    for m,v in [("Blitz","56.44"),("Atlas","48.81"),("Jolt","46.57")]:
        add(10,m+" on Earth-start surprises","paired",m,v,"mean")
    for m,v in [("W","-1.87"),("G","-2.83"),("T","0.96")]:
        add(11,"Balanced gap, metres","paired",m,v,"mean")
    add(11,"Median T","headline","median","-0.007",metric="T")
    add(11,"T excluding 40091","sensitivity","T","0.35",omitted=40091)
    for m,v in [("TE","0.46"),("P","-2.00"),("T","2.45")]:
        add(11,"Sleepy Leg, metres","seed_event",m,v,"mean",cut="finish",event="Sleepy")
    for field,v in [("stay_controller","-4.24"),("change_controller","-2.98")]:
        add(12,"Controller gap, metres","absolute",field,v,event="All",direction="Both")
    add(12,"Interaction","paired","I","-0.47","mean")
    for cut,v in [('initial','0.117'),('end_change','0.425'),('post','0.834'),('recovery','0.408'),('finish','0.962')]:
        add(13,"Time course of T","contrasts","mean",v,cut=cut,event="All",metric="T")
    for m,v in [('TE','-3.91'),('TX','3.33'),('P','-6.75'),('T','-0.29')]:
        add(13,"Independent rear-drive check","repeat_pairs",m,v,"mean",cut="finish",event="Sleepy")
    for m,v in [('C','0.05'),('S','-0.52'),('T','-0.46')]:
        add(13,"Second group, all events","repeat_pairs",m,v,"mean",cut="finish",event="All")
    for field,v in [("old_new","2.37"),("new_old","0.05"),("cohort","-2.53"),("starts","-0.21")]:
        add(13,"Two groups on both panels","bank_check",field,v,event="Sleepy",metric="T")
    add(14,"Blitz gold or shared gold (%)","medals","gold","65.6","percent",camp="Blitz")
    for event,athlete,measure,vals in [(1,"Blitz","longest_air_s",("0.35","0.61")),
        (1,"Atlas","longest_air_s",("0.35","0.35")),(2,"Atlas","slip_mps",("0.93","1.70")),
        (2,"Atlas","speed",("4.87","4.82")),(3,"Atlas","speed",("5.20","3.46"))]:
        for status,v in zip(("earth","current"),vals):
            add(14,athlete+" filmed intervention","stadium/measurements.csv",measure,v,
                event=event,athlete=athlete,phase="during",case=status)
    for athlete,v in [("Atlas","1.87"),("Jolt","0.47")]:
        add(15,"Revealing the indicators","gauge_means","gain",v,"mean",camp=athlete)
    for athlete,v in [("Blitz","5818"),("Atlas","4160"),("Jolt","3958")]:
        add(15,"HalfCheetah return","transfer_seed","score",v,"mean",camp=athlete)
    for op,v in [("minimum","1353"),("maximum","6658")]:
        add(15,"Atlas return across training seeds","transfer_seed","score",v,op,camp="Atlas")
    for field,v in [('finish','95'),('goal','95')]:
        add(18,"Selected walker (%)","walker_test",field,v,"percent",classroom=1)
    add(18,"Selected walker, metres","walker_test","metres","72.6",classroom=1)
    for field,v in [('finish','493'),('goal1','493'),('goal4','493'),('goal8','121')]:
        add(18,"Longer support requirement","reliability",field,v,n=500)
    for clock,v in [(1000,"4326"),(2500,"4271")]:
        add(18,"Walker2d return","walker_transfer","score",v,clock=clock)
    add(18,"Rate reduction, successes per 100","walker_forks","difference_goal","-2.25","mean")
    add(19,"Seconds inverted on Earth-start surprises","posture_seed","inverted","10.11",
        seed=40091,team="Atlas",race="surprise")
    add(19,"Largest T","paired","T","5.27",seed=40091)
    add(19,"Case on ice, metres","credit_case","metres","62.37",objective="distance")
    add(19,"Re-scoring on ice","credit_case","score","0.38",objective="distance")
    add(19,"Upright training on ice","credit_case","metres","66.45",objective="upright")
    for field,v in [('gap_score','1.27'),('gap_inverted','-0.09')]:
        add(19,"Upright reward minus distance","credit_seed",field,v,"mean",objective="upright",group="overall")
    for epoch in (512,2048):
        parts=[float(r['metres']) for r in read("generated/tables/endurance_overall.csv") if int(r['epoch'])==epoch]
        assert len(parts)==3
        add(19,"Longer Live practice, metres","endurance_overall","metres",f"{statistics.mean(parts):.1f}","mean",epoch=epoch)
    add(20,"Research training segments","compute","segments","297",stage="all")
    add(20,"Training decisions, millions","compute","decisions","404.4","millions",stage="all")
    add(20,"Summed worker hours","compute","summed_worker_hours","69.6",stage="all")
    return entries


def check_pdf(pdf,entries):
    pages=subprocess.check_output(["pdftotext","-layout",str(pdf),"-"]).decode().replace("−","-").split("\f")
    missing=[]
    for r in entries:
        value=r['rounded'].lstrip('-')
        # Prose sometimes describes a negative gap as being behind, without a minus sign.
        line=re.sub(r'(?<=\d),(?=\d{3}\b)','',pages[int(r['page'])-1])
        if not re.search(r'(?<![\d.])'+re.escape(value)+r'(?!\d|\.\d)',line):
            missing.append((r["page"],r["measure"],value))
    assert not missing,missing


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available",action="store_true",help="Check partial tables without publishing")
    parser.add_argument("--pdf",type=Path,help="Check each printed magnitude on its stated PDF page")
    args=parser.parse_args()
    records=collect(args.available)
    if args.pdf:
        check_pdf(args.pdf,records)
    if not args.available:
        with OUTPUT.open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    print("Confirmed",len(records),"numerical readouts, including the display precision.")

