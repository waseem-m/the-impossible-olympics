"""Passages that depend on the independent extensions, with checks on their denominators."""
import json
from readouts import read,one,get,mean,f,span,fixed
from layout import ROOT


def load_json(file):
    return json.loads((ROOT/file).read_text())


def whole(x,n=100):
    count=int(round(n*float(x)))
    fixed('count',float(x)*n,count,1e-6)
    assert 0<=count<=n
    return count


def pick():
    walker=one('walker_test',classroom=1)
    match=load_json('evidence/walk/selected.json')
    assert match['chosen']==[walker['name'],int(walker['round'])]
    assert len(match['keys'])==int(walker['n'])==100
    return walker


def overview():
    w=pick()
    assert whole(w['goal'])==whole(w['finish'])
    assert one('walker_forks_summary',metric='reduced_goal')['passed']=='0'
    return ('The selected biped met the full gait goal in *'+str(whole(w['goal']))+
            ' of 100* new 20-second races. None of eight new training runs matched that success rate.')


def component_results(w):
    matrix=[]
    variants=[('Reference','reference'),('One pass','one_pass'),('TD target','td'),
              ('Full return','returns'),('Wider clip','wide')]
    for name,v in variants:
        x=get('components_seed',variant=v)
        assert len(x)==5
        for k in ('passes','lam','width'):
            assert len({r[k] for r in x})==1
        d=one('components_summary',metric='paired',variant=v)
        s=mean(x,'score')
        fixed('component gap',s-40.676171023508196,float(d['mean']))
        matrix.append([name,x[0]['passes'],f(x[0]['lam']),f(x[0]['width'],1),f(s),
                       '—' if v=='reference' else f(d['mean'],2,True)])
    w.table('Distance score and difference from reference in metres.',
            ['Setting','Passes','λ','Width','Score','Change'],matrix,[27,16,11,13,16,17])
    def gap(v):
        return one('components_summary',metric='paired',variant=v)
    assert all(int(gap(k)['negative'])==5 for k in ('one_pass','td','returns'))
    w.p('One pass meant 12 updates per round instead of 120. It cost distance on all five seeds. So did either extreme of λ. Zero uses a single TD error and one uses return minus value. Both change the critic’s target too. Widening the clip interval helped '+gap('wide')['positive']+' of five seeds.')


def mc_result(w):
    learners=['MC','Baseline','PPO']
    def scores(k):
        return one('mc_extended_spread',method=k,metric='score')
    def rate(m):
        rates={r['rate'] for r in get('mc_extended_test',method=m)}
        assert len(rates)==1
        return str(float(rates.pop()))
    assert all(int(scores(m)['n'])==5 for m in learners)
    ahead=sum(int(one('mc_extended_spread',method=m,metric='gap')['positive']) for m in learners[:2])
    w.p('REINFORCE chose '+rate('MC')+' and averaged '+f(scores('MC')['mean'])+
        ' m. With the baseline it chose '+rate('Baseline')+' and averaged '+f(scores('Baseline')['mean'])+
        ' m. PPO averaged '+f(scores('PPO')['mean'])+' m and won '+str(10-ahead)+' of ten paired comparisons.')


def replication(w):
    def result(k,event='Sleepy'):
        x=one('repeat_estimates',metric=k,event=event,cut='finish')
        assert int(x['n'])==16
        return x
    motor=result('T')
    decision=load_json('evidence/replication/result.json')
    assert int(motor['positive'])==decision['positive']
    fixed('replicated T',motor['mean'],decision['mean'])
    assert decision['passes']==(int(motor['positive'])>=12 and float(motor['mean'])>=1.)
    def val(k,e='Sleepy'):
        return f(result(k,e)['mean'],2,True)
    w.p('Sleepy Leg averaged *'+val('T')+' m*, with *'+motor['positive']+' positive pairs out of 16*. The result '+
        ('met both requirements.' if decision['passes'] else 'fell short of the rule.')+' Its median was '+f(motor['median'])+
        ' m. The estimates ranged from '+span(motor)+' m. Leaving out one pair at a time gave means from '+
        f(motor['loo_min'])+' to '+f(motor['loo_max'])+' m.')
    w.p('Temporary loss gave T_{E} = '+val('TE')+' m and temporary restoration gave T_{X} = '+val('TX')+
        ' m. Jolt’s raw gap on temporary loss was '+val('P')+' m. Across all three events, the new pairs gave T = '+
        val('T','All')+' m, with C = '+val('C','All')+' m and S = '+val('S','All')+' m.')


    check=one('bank_check',event='Sleepy',metric='T')
    fixed('motor replication',check['new_new'],float(motor['mean']))
    fixed('split',check['total'],float(check['cohort'])+float(check['starts']))
    def m(k):
        return f(check[k],2,True)+' m'
    w.p('Reusing each group on the other starts gave '+m('old_new')+' for the first group and '+
        m('new_old')+' for the second. Averaging both orders of substitution assigns '+m('cohort')+
        ' to the change of policies and '+m('starts')+' to starts and timing.')


def confirmation(w):
    v=pick()
    panel=read('evidence/walk/confirmation/summary.csv')
    chosen=one('evidence/walk/confirmation/summary.csv',name=v['name'],round=v['round'])
    assert len({int(r['n']) for r in panel})==1 and int(chosen['n'])==100
    assert (chosen['name'],chosen['round'])==('stability/scaled_3','480')
    assert float(chosen['goal'])==max(float(r['goal']) for r in panel)
    w.p('On 100 more validation starts, the winner of the '+str(len(panel))+'-policy comparison met all four criteria '+str(whole(chosen['goal']))+' times. It used 1,024 scaled rounds at 0.0001, then 480 at 0.00003 with a fresh optimizer and upright bonus one. We locked it before testing.')


def walker_result(w):
    v=pick()
    cfg=load_json('live/roster/walker.json')
    assert [cfg['source'],cfg['round']]==[v['name'],int(v['round'])]
    arms=['upright','shared','noise1','noise2','alternating']
    historical=['Upright bonus 3','Shared actor','Partner, 1× noise','Partner, 2× noise','Earlier gait']
    rows=[]
    for r,name in zip([one('walker_test',name=m) for m in arms]+[v],historical+['Selected gait']):
        assert int(r['n'])==100
        rows.append([name,whole(r['finish']),f(r['metres'],1),f(r['median_changes'],1),whole(r['goal'])])
    w.table('Same 100 new starts. Distance is the mean. Changes are the median count of supported lead changes. All trials include falls.',
            ['Policy','Finish','Metres','Changes','Full goal'],rows,[32,15,15,19,19])
    reps=[r for r in read('walker_test') if r['name'].startswith('repeat/')]
    assert len(reps)==4
    rates=', '.join(str(whole(r['goal'])) for r in sorted(reps,key=lambda r:r['name']))
    outcome='met' if whole(v['finish'])>=95 else 'missed'
    extra=one('reliability',n=500)
    w.p('The walker '+outcome+' the target after '+format(cfg['steps'][-1],',')+' actions. On 500 additional starts it finished '+extra['finish']+' times. Requiring one, four or eight consecutive load samples gave '+extra['goal1']+', '+extra['goal4']+' and '+extra['goal8']+' full successes. Many contacts were brief. Four earlier repeats with a late rate reduction passed '+rates+' times on the first 100 starts.')


    def fork(k):
        row=one('walker_forks_summary',metric=k)
        assert int(row['n'])==8
        return row
    g=fork('difference_goal')
    assert fork('reduced_goal')['passed']==fork('constant_goal')['passed']=='0'
    w.p('We repeated the selected schedule on eight new seeds. After 1,024 rounds each policy trained for 480 more with fresh optimizers at two rates. Lowering the rate from 0.0001 to 0.00003 helped '+g['positive']+' of eight policies. The mean change was '+f(g['mean'],2,True)+' full successes per 100. No policy reached 95 at either rate.')


def grip_result(w):
    def count(cell,runner=None):
        return str(whole(one('grip',name=runner or pick()['name'],case=cell)['goal'],30))
    x,y=one('walker_transfer',clock=1000),one('walker_transfer',clock=2500)
    assert int(x['n'])==int(y['n'])==30
    assert count('original','shared')==count('equal_high','shared')=='0'
    w.p('In 30 paired trials the selected gait passed '+count('original')+' times with its original grip, '+
        count('equal_high')+' with both feet at 1.9, '+count('reversed')+' with grip reversed and '+
        count('equal_low')+' with both feet at 0.9. The shared policy passed none with original or equal high grip.')
    assert int(x['finished'])==int(y['finished'])==30
    w.p('The selected walker finished all 30 standard Walker2d-v5 episodes. In eight seconds it averaged a return of '+
        f(x['score'],0)+' with a rescaled clock and '+f(y['score'],0)+' with its training clock.')

