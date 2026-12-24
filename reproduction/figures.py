"""Regenerate the two supplementary figures from the archived rows."""
from pathlib import Path
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.55,'xtick.major.width':.55,'ytick.major.width':.55,'axes.labelcolor':'#191e26','text.color':'#191e26'})
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as stream: return list(csv.DictReader(stream))
def make(data,out):
    out.mkdir(exist_ok=True,parents=True)
    fams=['conjunction','disjunction','majority','alternatives','shared_premise']
    t=[.5,1,2,4,8]
    r=rows(data/'grid_summary.csv')
    vals={(v['behavior'],v['family'],float(v['budget'])):float(v['mean_delta_pp']) for v in r}
    f,axes=plt.subplots(1,2,figsize=(6.5,2.30))
    f.subplots_adjust(left=.16,right=.993,bottom=.24,top=.84,wspace=.13)
    cm=LinearSegmentedColormap.from_list('change',['#a6460a','#fffdf8','#0d4e83'])
    for i,(kind,title) in enumerate([('silent','(a) Silence'),('selective','(b) Selective withholding')]):
        ax=axes[i]
        arr=np.array([[vals[kind,fam,b] for b in t] for fam in fams])
        ax.imshow(arr,cmap=cm,vmin=-15,vmax=15,aspect='auto')
        for y,x in np.ndindex(arr.shape):
            v=arr[y,x]
            ax.text(x,y,('0.0' if abs(v)<.05 else f'{v:+.1f}').replace('-','−'),ha='center',va='center',color='white' if abs(v)>8.9 else '#0c1825',fontsize=8.0)
        ax.set_xticks(range(5),[str(b) for b in t])
        ax.set_yticks(range(5),['Conjunction','Disjunction','Majority','Alternatives','Shared premise'] if not i else ['']*5)
        ax.tick_params(length=0,pad=3)
        ax.set_xticks(np.arange(0.5,4.5),minor=True)
        ax.set_yticks(np.arange(0.5,4.5),minor=True)
        ax.tick_params(which='minor',length=0)
        ax.grid(which='minor',color='white',linewidth=1.2)
        ax.set_title(title,loc='left',fontsize=9.1,fontweight='medium')
        for s in ax.spines.values():s.set_visible(False)
    f.text(.575,.025,'Normalized effort budget',fontsize=8.5,ha='center',va='bottom')
    f.savefig(out/'grid_by_deadline.pdf',metadata={'CreationDate':None})
    plt.close(f)
    obs=rows(data/'paired_intervals.csv')
    sets=[('original','independent','(a) Original · Independent'),('original','egrag_adapted','(b) Original · EG-RAG'),('two_owner','independent','(c) Controlled · Independent')]
    colours=['#144f85','#a04408']
    f,axes=plt.subplots(1,3,figsize=(6.5,2.6),sharex=True,sharey=True)
    f.subplots_adjust(left=.15,right=.995,top=.79,bottom=.22,wspace=.10)
    count=0
    for ax,(part,comp,title) in zip(axes,sets):
        ax.set_title(title,fontsize=8.0,loc='center',pad=6)
        ax.axvline(0,lw=.8,color='#60656a')
        ax.set_xticks([-40,-20,0])
        ax.set_xlim(-53.5,5.5)
        ax.set_yticks([3,2,1,0],['No fault','Silence','Selective','Invalid ref.'])
        ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.4,color='#cacfd3')
        ax.set_ylim(-.45,3.44)
        ax.spines['left'].set_visible(False)
        for j,cond in enumerate(['none','silent','selective','invalid_reference']):
            for k,m in enumerate(['4','8']):
                sel=[v for v in obs if (v['partition'],v['left'],v['right'],v['condition'],v['model'])==(part,'progress',comp,cond,m)]
                if not sel and cond=='invalid_reference' and part=='two_owner':continue
                assert len(sel)==1
                row=sel[0];count+=1
                a,b,c=map(float,(row['lo'],row['difference_pp'],row['hi']))
                ax.errorbar(b,3-j+(.12 if k==0 else -.12),xerr=[[b-a],[c-b]],fmt='os'[k],color=colours[k],markersize=3.5,lw=1.1,capsize=2,capthick=.8)
        if part=='two_owner':ax.text(-25,0,'Not evaluated',ha='center',va='center',color='#62666b',fontsize=7.9)
    assert count==22
    f.legend([Line2D([0],[0],color=colours[i],marker='os'[i],lw=1,markersize=4) for i in (0,1)],['Qwen3-4B','Qwen3-8B'],frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.56,1.03))
    f.text(.57,.025,'Progress minus comparator (percentage points)',fontsize=8.5,ha='center',va='bottom')
    f.savefig(out/'paired_baselines.pdf',metadata={'CreationDate':None});plt.close(f)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();make(a.data,a.output)

