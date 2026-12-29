"""Generate the external comparison figure and LaTeX rows from aggregate data."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd

folder=Path(__file__).resolve().parent
data=pd.read_csv(folder/'results/external_groups.csv',float_precision='round_trip')
main=data[data.scenario=='main'].set_index('dataset')
order=['WRIST','IEEE','CapnoBase','MIMIC']
assert list(main.index)==order
names=['WRIST','IEEE SPC','CapnoBase','MIMIC PERform']
ink='#17364b'
colors=['#146D72','#AE4924']
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,
                     'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})


def create():
    def fmt(n,places=4):
        s=str(Decimal(str(round(float(n),10))).quantize(Decimal('1.'+'0'*places),rounding=ROUND_HALF_UP))
        return s
    def ci(r,key):
        return fmt(r[key])+' ['+fmt(r[key+'_lo'])+', '+fmt(r[key+'_hi'])+']'
    def table(stem,rows):
        text='\n'.join(' & '.join(row) + r'\\' for row in rows).replace('-',r'\ensuremath{-}')
        (folder/f'{stem}_en.tex').write_text('\\newcommand{\\'+stem+'}{%\n'+text+'\n}\n',encoding='utf8')
    rows=[]
    for name,(_,r) in zip(names,main.iterrows()):
        rows.append([name,f'{r.contributors}/{r.people}',str(r.minutes),str(r.ppg),str(r.ecg),str(r.pairs),
                     ci(r,'absolute'),f'{r.discrepant}/{r.near}',str(r.near_people)])
    table('ExtRows',rows)
    rows=[]
    for key,name in zip(order[1:],names[1:]):
        r=main.loc[key]
        rows.append([name,fmt(r.absolute),fmt(r.baseline),ci(r,'excess'),fmt(r.local),f'{r.better}/{r.contributors}'])
    table('BaseRows',rows)
    rows=[]
    for key,name in zip(order,names):
        chunk=data[data.dataset==key].set_index('scenario')
        def desc(r):return f'{r.contributors}/{r.pairs}/'+fmt(r.absolute)
        rows.append([name]+[desc(chunk.loc[n]) for n in ['main','grid_10ms','omit_ties','allow_rr']])
    table('SensitivityRows',rows)
    fig,axes=plt.subplots(1,2,figsize=(7.6,2.57))
    fig.subplots_adjust(left=.196,right=.985,bottom=.21,top=.765,wspace=.16)
    for col,(ax,key) in enumerate(zip(axes,['count10','conditional'])):
        for i,(name,(_,r)) in enumerate(zip(names,main.iterrows())):
            y=3-i
            if i%2==0:ax.axhspan(y-.48,y+.48,color='#f0f4f5',lw=0,zorder=-2)
            lo,val,hi=(r[key+t]*100 for t in ['_lo','','_hi'])
            ax.plot([lo,hi],[y,y],c=colors[col],lw=1.55,solid_capstyle='butt')
            ax.scatter([val],[y],s=25,c=colors[col],marker='o' if col==0 else 'D',
                       edgecolors='white',linewidths=.55,zorder=3)
            ax.text(max(hi+2.5,21),y,fmt(val,1),ha='left',va='center',fontsize=8.8,color=ink)
        titles=['A','B']
        ax.set_title(titles[col],fontsize=10.5,color=ink,pad=9,fontweight='bold',loc='left')
        ax.set_xlim(-2,100)
        ax.set_ylim(-.55,3.55)
        ax.set_xticks(range(0,101,20))
        ax.set_yticks(range(3,-1,-1),names if col==0 else ['']*4)
        ax.tick_params(length=0,labelsize=8.5,pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#c6d3d6',lw=.5)
        for edge in ax.spines.values():edge.set_visible(False)
    fig.text(.58,.025,'Fraction of minutes, %',
             va='bottom',ha='center',fontsize=8.7)
    fig.savefig(folder/'transfer_en.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    create()
