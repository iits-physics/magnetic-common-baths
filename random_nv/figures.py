from readout import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#94a3b8','text.color':'#172c45','axes.labelcolor':'#172c45','xtick.color':'#39536b','ytick.color':'#39536b','axes.titleweight':'bold','axes.titlecolor':'#172c45','axes.titlepad':11,'axes.axisbelow':True})
c=['#1164a3','#ca4b22']
fig,ax=plt.subplots(2,3,figsize=(13,6.6))
fig.subplots_adjust(top=.78,bottom=.15,left=.083,right=.978,hspace=.46,wspace=.29)
fig.text(.04,.94,'Two random disks  |  1,000 NV centers each',weight='bold',size=18)
fig.text(.04,.888,'3 µm diameter and spacing   /   seed 12345   /   linear absorption at matched drive and readout phases',size=11)
for j,title in enumerate(['Many lines  ·  1 Hz smoothing','One shared line  ·  intrinsic','Channel difference  ·  1 kHz smoothing']):
    ax[0,j].set_title(title,fontsize=11)
for i,s in enumerate([1,-1]):
    for k,b in enumerate([16.5,40.]):
        d=data(12345,s,b)
        for j,(freq,L) in enumerate([(np.linspace(-450,550,5001),1),(np.linspace(138.37,138.69,901),0),(np.linspace(-2000,2000,1201),1000)]):
            y=spec(d,freq,L)
            if j==0 and k:continue
            if j<2:
                for u in (0,1):
                    ax[i,j].plot(freq,y[:,u]*(1000 if not j else 1),lw=(.75 if not j else 1.9),ls='--' if u else '-',color=c[k] if j else ['#224566','#c82856'][u],alpha=.95)
            else:ax[i,j].plot(freq,1e6*(y[:,0]-y[:,1]),lw=2,color=c[k])
            if j!=0 or k==0:
                np.savetxt(root/f'curve_{s}_{b:g}_{L}.csv',np.c_[freq,y],delimiter=',',header='offset_Hz,absorption_plus_per_Hz,absorption_minus_per_Hz')
    for j,a in enumerate(ax[i]):
        a.grid(axis='y',color='#dae2eb')
        a.margins(x=0)
        if j<2:a.set_ylim(bottom=0)
        if i:a.set_xlabel('Frequency offset (Hz)')
    ax[i,0].set_ylabel(('Upper NV' if not i else 'Lower NV')+'\nAbsorption (10⁻³ / Hz)',weight='bold')
    ax[i,1].set_ylabel('Absorption (1 / Hz)')
    ax[i,2].set_ylabel('In phase − opposite (10⁻⁶ / Hz)')
    ax[i,2].axhline(0,color='#8294a1',lw=.7)
    ax[i,0].text(.98,.96,'16.5 mT',ha='right',va='top',transform=ax[i,0].transAxes)
    ax[i,1].set_xticks([138.4,138.5,138.6])
    ax[i,1].ticklabel_format(useOffset=False)
fig.legend([Line2D([],[],color=col,ls=ls,lw=2) for col,ls in [('#224566','-'),('#c82856','--'),(c[0],'-'),(c[1],'-')]],['In phase (left, middle)','Opposite phase (left, middle)','16.5 mT (middle, right)','40 mT (middle, right)'],ncol=4,loc='lower center',frameon=False)
fig.savefig(root/'spectra.png',dpi=165)
tab=np.genfromtxt(root/'results.csv',names=True,delimiter=',')
fig,axes=plt.subplots(1,2,figsize=(11.5,4.8))
fig.subplots_adjust(top=.74,bottom=.20,left=.085,right=.98,wspace=.21)
fig.text(.048,.91,'Bias response of the two phase-selected spectra',weight='bold',size=16)
fig.text(.048,.845,'40 mT minus 16.5 mT    /    in phase minus opposite phase    /    10 independent pairs of disks',size=10)
for j,a in enumerate(axes):
    a.set_title(['Change in FWHM difference (Hz)','Change in peak frequency difference (Hz)'][j])
    a.axhline(0,lw=.9,color='#26394d')
    a.grid(axis='y',color='#dde4ea')
    for k,s in enumerate([1,-1]):
        t=tab[tab['branch']==s]
        for i,L in enumerate([100,1000,10000,100000]):
            y=t[('dW' if j==0 else 'df')+str(L)]
            x=i+(k-.5)*.35
            a.scatter(x+np.linspace(-.09,.09,len(y)),y,c=c[k],s=17,alpha=.56,edgecolors='none')
            a.plot([x-.115,x+.115],[np.median(y)]*2,c=c[k],lw=3)
    a.set_xticks(range(4),['100 Hz','1 kHz','10 kHz','100 kHz'])
    a.set_xlabel('Added Lorentzian FWHM')
fig.legend([Line2D([],[],color=v,lw=3) for v in c],['Upper NV','Lower NV'],ncol=2,loc='lower left',bbox_to_anchor=(.06,0),frameon=False)
fig.text(.42,.035,'Dots: individual layouts      Bars: medians',size=10)
fig.savefig(root/'signals.png',dpi=165)
