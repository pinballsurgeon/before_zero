"""Build the focused exploded-weight atlas from saved v9 optimizer and edit data."""
from pathlib import Path

import nbformat as nb

HERE = Path(__file__).resolve().parent

CELLS = [
    nb.v4.new_markdown_cell("""
# Project Zero · Exploded weight changes
**SmolLM2-360M · block 31 MLP down projection**

Rotate a stack to inspect the layers. In the time views, the slider reveals saved steps or intervals. Orange marks positive deltas and blue marks negative deltas. Each tile represents 32 output channels × 64 input channels. Hover for the signed peak and the tile's channel ranges.

A layer's empty outline is a reference. Zero-valued tiles have no fill. Tiles below **20% of the view's maximum absolute change** use a smoky fill at 3–7% opacity. Tiles at or above 20% use 44–82% opacity. Each stack uses one scale across its planes.
""".strip()),
    nb.v4.new_code_cell("""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from IPython.display import HTML, display
from safetensors.numpy import load_file

name='smollm2-360m-zero-v9'
paths=[r/'results'/name for w in (Path.cwd(),*Path.cwd().parents)
       for r in (w,w/'folded-smollm2-release')]
A=next(p for p in paths if (p/'optimization.json').is_file())
selection=json.loads((A/'selection.json').read_text(encoding='utf8'))['chosen']
fits=json.loads((A/'optimization.json').read_text(encoding='utf8'))
fit=next(f for f in fits if f['penalty']==selection['penalty'])
left=load_file(A/'zero_360m.safetensors')['layer_31_left']
def delta(path):
    p=load_file(path)
    assert set(p)=={'layer_31_left','layer_31_right'}
    return p['layer_31_left']@p['layer_31_right']
original=delta(A/'zero_360m.safetensors')
guarded=delta(A/'zero_360m_guarded.safetensors')
assert original.shape==guarded.shape==(960,2560)
saved=[(s['step'],left*np.asarray(s['right'],dtype=np.float32)[None,:]) for s in fit['steps']]
assert np.allclose(dict(saved)[selection['step']]*selection['dose'],original,atol=1e-7)
display(HTML('<script>'+get_plotlyjs()+'</script>'))
""".strip()),
    nb.v4.new_code_cell("""
CUTS=(.08,.20,.40,.65,.85)
OPACITIES=(.03,.07,.44,.58,.70,.82)
COLORS={1:'#ec623c',-1:'#2583d8'}
XE=np.arange(41)*64
YE=np.arange(31)*32

def grid(matrix):
    return matrix.reshape(30,32,40,64).transpose(0,2,1,3).reshape(30,40,2048)

def peaks(matrix):
    t=grid(matrix)
    idx=np.abs(t).argmax(-1)
    return np.take_along_axis(t,idx[...,None],axis=-1)[...,0], idx

def outline(z):
    return go.Scatter3d(x=[0,2560,2560,0,0],y=[0,0,960,960,0],z=[z]*5,
        mode='lines',line=dict(color='rgba(88,121,151,0.15)',width=2),
        hoverinfo='skip',showlegend=False)

def plane(z, values, label, ref, positions=None):
    ratio=np.abs(values)/max(ref,1e-20)
    bands=np.digitize(ratio,CUTS)
    traces=[outline(z)]
    for band,alpha in enumerate(OPACITIES):
        for sign,color in COLORS.items():
            ys,xs=np.where((bands==band)&(np.sign(values)==sign))
            if not len(xs):
                continue
            x0,x1=XE[xs],XE[xs+1]
            y0,y1=YE[ys],YE[ys+1]
            v=np.arange(len(xs))*4
            tips=[]
            for y,x in zip(ys,xs,strict=True):
                address=''
                if positions is not None:
                    a=int(positions[y,x])
                    address=f'<br>Peak at output {32*y+a//64}, input {64*x+a%64}'
                tips.append(f'{label}<br>Output {32*y}–{32*y+31}, input {64*x}–{64*x+63}'
                            f'{address}<br>Signed peak {values[y,x]:+.5g}<br>{ratio[y,x]:.1%} of stack max')
            traces.append(go.Mesh3d(
                x=np.column_stack([x0,x1,x1,x0]).ravel(),
                y=np.column_stack([y0,y0,y1,y1]).ravel(),z=np.full(len(v)*4,z),
                i=np.column_stack([v,v]).ravel(),j=np.column_stack([v+1,v+2]).ravel(),
                k=np.column_stack([v+2,v+3]).ravel(),
                hovertext=np.repeat(tips,4),hovertemplate='%{hovertext}<extra></extra>',
                color=color,opacity=alpha,flatshading=True,showlegend=False,
                lighting=dict(ambient=1,diffuse=0,specular=0)))
    return traces

def stack(items,title,ztitle,slider=False,value_grids=False,reference=None):
    fig=go.Figure()
    maps=[(value,None) if value_grids else peaks(value) for _,value in items]
    ref=max(float(np.abs(tile).max()) for tile,_ in maps) if reference is None else reference
    counts=[]
    for z,((label,_),(values,positions)) in enumerate(zip(items,maps,strict=True)):
        fig.add_traces(plane(z,values,label,ref,positions))
        counts.append(len(fig.data))
    fig.update_layout(title=title,height=730,template='plotly_white',
        paper_bgcolor='#f8fbff',font=dict(family='Arial',color='#18354d'),
        margin=dict(l=10,r=10,t=85,b=45),
        scene=dict(xaxis=dict(title='MLP input channel',range=[0,2560],showbackground=False),
                   yaxis=dict(title='Residual output channel',range=[0,960],showbackground=False),
                   zaxis=dict(title=ztitle,showbackground=False,range=[-.25,len(items)-.68],
                              tickvals=list(range(len(items))),ticktext=[label for label,_ in items]),
                   aspectmode='manual',aspectratio=dict(x=1.3,y=.8,z=1.22),
                   camera=dict(eye=dict(x=1.51,y=-1.83,z=1.42),
                               projection=dict(type='orthographic'))),
        annotations=[dict(text='Orange + · Blue − · Smoky below 20% · Shared max '+f'{ref:.4g}',
                          x=.02,y=1.035,xref='paper',yref='paper',showarrow=False)])
    if slider:
        fig.update_layout(sliders=[dict(active=len(items)-1,
            currentvalue=dict(prefix='Visible through '),
            steps=[dict(label=label,method='update',args=[{'visible':[j<count for j in range(len(fig.data))]}])
                   for (label,_),count in zip(items,counts,strict=True)])])
    display(HTML(fig.to_html(full_html=False,include_plotlyjs=False,
                             config=dict(displaylogo=False,responsive=True))))
    return pd.DataFrame([dict(plane=label,signed_peak=float(np.abs(tile).max()),
            colored_tiles=int(np.count_nonzero((np.abs(tile)>=.20*ref)&(tile!=0))),
            smoky_tiles=int(np.count_nonzero((np.abs(tile)<.20*ref)&(tile!=0))))
            for (label,_),(tile,_) in zip(items,maps,strict=True)])
""".strip()),
    nb.v4.new_markdown_cell("""
## 1 · Cumulative optimizer evolution
Each plane shows the edit accumulated from initialization. The checkpoint selected for the original weight patch is labeled in the stack. Plane spacing is uniform, while the labels give the actual optimizer step numbers.
""".strip()),
    nb.v4.new_code_cell("""
items=[(f"Step {step}"+(" · selected" if step==selection['step'] else ""),d) for step,d in saved]
display(stack(items,'Cumulative weight change through optimization','Saved checkpoint',slider=True))
""".strip()),
    nb.v4.new_markdown_cell("""
## 2 · Movement between saved steps
Each plane subtracts the previous saved weight state from the next one. This shows updates added or undone during an interval. The color scale is shared within this stack. The intervals span different numbers of optimizer steps.
""".strip()),
    nb.v4.new_code_cell("""
intervals=[(f'{a} → {b}',later-earlier)
           for (a,earlier),(b,later) in zip(saved[:-1],saved[1:],strict=True)]
display(stack(intervals,'Signed weight movement between saved optimizer states','Step interval',slider=True))
""".strip()),
    nb.v4.new_markdown_cell("""
## 3 · What the guard adds and reverses
The first two planes compare each edit with the same unedited checkpoint. The third plane compares the guarded edit directly with the original. Positive on the third plane means the guard raised that weight relative to the original edit.
""".strip()),
    nb.v4.new_code_cell("""
guard_step=guarded-original
transitions=[('Base → original',original),('Base → guarded',guarded),
             ('Original → guarded',guard_step)]
display(stack(transitions,'Checkpoint-relative edits and the guard transition','Weight transition'))
""".strip()),
    nb.v4.new_markdown_cell("""
## 4 · Where the guard shrinks, grows, or reverses the edit
Classification happens on individual weights before choosing a tile's signed peak. A tile can appear on multiple planes when it contains different kinds of changes. Color shows the direction of the guard's step. The plane label says what happened to the original edit at those weights.
""".strip()),
    nb.v4.new_code_cell("""
flips=(original!=0)&(guarded!=0)&(np.sign(original)!=np.sign(guarded))
shrinks=(np.abs(guarded)<np.abs(original))&~flips
grows=(np.abs(guarded)>np.abs(original))&~flips
weights=[('Shrinks magnitude',np.where(shrinks,guard_step,0)),
         ('Grows magnitude',np.where(grows,guard_step,0)),
         ('Reverses sign',np.where(flips,guard_step,0))]
np.testing.assert_array_equal(sum(matrix for _,matrix in weights),guard_step)
display(stack(weights,'Guard transition split by what happens to the original edit','Change type',
              reference=float(np.abs(guard_step).max())))
""".strip()),
    nb.v4.new_markdown_cell("""
The two saved factors and optimizer records come from the v9 run. These views cover the rank-one change in block 31. Run `zero_exploded_atlas_detail.py` to regenerate the optimizer replay and checkpoint-tensor audit, then `build_zero_exploded_weights.py` to rebuild the notebook and offline HTML.
""".strip()),
    nb.v4.new_code_cell(r"""
from plotly.subplots import make_subplots
from IPython.display import Markdown

display(Markdown('## 5 · 3D optimization paths and gradient directions\n'
    'The left stack shows saved weight updates for the selected fit. The right view '
    'uses a single PCA basis for actual right-factor checkpoints and projected negative '
    'search directions. Arrows have a common length before projection; hover for the raw norms.'))

def dual(right_title):
    return make_subplots(rows=1,cols=2,specs=[[{'type':'scene'},{'type':'scene'}]],
        column_widths=[.49,.51],horizontal_spacing=.06,
        subplot_titles=['Exploded weight space',right_title])

def add_weight_stack(fig,items):
    maps=[peaks(w) for _,w in items]
    ref=max(float(np.abs(v).max()) for v,_ in maps)
    endpoints=[]
    for z,((label,_),(v,idx)) in enumerate(zip(items,maps,strict=True)):
        fig.add_traces(plane(z,v,label,ref,idx),rows=1,cols=1)
        endpoints.append(len(fig.data))
    return endpoints

def dual_layout(fig,title,labels,xyz):
    camera=dict(eye=dict(x=1.55,y=-1.82,z=1.16),projection=dict(type='orthographic'))
    fig.update_layout(title=title,template='plotly_white',paper_bgcolor='#f8fbff',
        font=dict(family='Arial',color='#18354d'),height=690,margin=dict(l=8,r=18,t=108,b=60),
        scene=dict(xaxis_title='Input channel',yaxis_title='Output channel',
            zaxis=dict(title='Plane',tickvals=list(range(len(labels))),ticktext=labels,
                       range=[-.2,len(labels)-.72]),
            aspectmode='manual',aspectratio=dict(x=1.25,y=.72,z=1.05),camera=camera),
        scene2=dict(xaxis_title=xyz[0],yaxis_title=xyz[1],zaxis_title=xyz[2],
            aspectmode='manual',aspectratio=dict(x=1.10,y=.9,z=.92),camera=camera),
        legend=dict(orientation='h',x=.55,y=-.04))

def present(fig):
    display(HTML(fig.to_html(full_html=False,include_plotlyjs=False,
                             config=dict(displaylogo=False,responsive=True))))

def switch(fig,labels,masks,active=0,slider=False,prefix='Show '):
    for trace,visible in zip(fig.data,masks[active],strict=True):
        trace.visible=visible
    steps=[dict(label=label,method='update',args=[{'visible':m}])
           for label,m in zip(labels,masks,strict=True)]
    if slider:
        fig.update_layout(sliders=[dict(active=active,steps=steps,currentvalue=dict(prefix=prefix))])
    else:
        fig.update_layout(updatemenus=[dict(active=active,buttons=steps,x=.57,y=1.21)])

time_items=[(f'Step {step}',w) for step,w in saved]
labels=[label for label,_ in time_items]
all_r=np.array([s['right'] for f in fits for s in f['steps']])
center=all_r.mean(0)
_,sv,basis=np.linalg.svd(all_r-center,full_matrices=False)
basis=basis[:3]
xyz=(all_r-center)@basis.T
arrow_size=.19*max(np.ptp(xyz,axis=0))
fig=dual('Right-factor path and negative gradients')
add_weight_stack(fig,time_items)
line_colors=['#8951ba','#207fbd','#dc603a']
for f,color in zip(fits,line_colors,strict=True):
    s=f['steps']
    r=np.array([v['right'] for v in s])
    g=np.array([v['search_direction'] for v in s])
    q=(r-center)@basis.T
    norms=np.linalg.norm(g,axis=1,keepdims=True)
    direction=(-g/np.maximum(norms,1e-18))@basis.T*arrow_size
    fig.add_trace(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='lines+markers',
        marker=dict(size=5,color=color),line=dict(color=color,width=5),
        name=f"Penalty {f['penalty']:g}",text=[f"Step {v['step']}<br>Mapped gradient norm {n[0]:.3g}"
                                            for v,n in zip(s,norms,strict=True)],
        hovertemplate='%{text}<extra></extra>'),row=1,col=2)
    fig.add_trace(go.Cone(x=q[:,0],y=q[:,1],z=q[:,2],u=direction[:,0],v=direction[:,1],w=direction[:,2],
        anchor='tail',sizemode='absolute',sizeref=arrow_size,showscale=False,
        colorscale=[[0,color],[1,color]],opacity=.82,hoverinfo='skip',showlegend=False),row=1,col=2)
dual_layout(fig,'Saved weight states and projected optimization directions',labels,('PC 1','PC 2','PC 3'))
present(fig)
display(Markdown(f'The three displayed axes retain **{np.sum(sv[:3]**2)/np.sum(sv**2):.1%}** '
                 'of the variance across saved right-factor states.'))
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 6 · The gradient as a moving 3D surface\n'
    'The right panel uses the measured search directions mapped into input-channel space. '
    'Height and color use a signed logarithm. Hover reports the original gradient value. '
    'The surface joins the saved snapshots visually; intermediate states were not sampled.'))

def signed_log(x,scale):
    return np.sign(x)*np.log10(1+np.abs(x)/max(scale,1e-30))

g=np.array([s['search_direction'] for s in fit['steps']])
ci=np.sort(np.argsort(np.max(np.abs(g),axis=0))[-96:])
g=g[:,ci]
gscale=float(np.max(np.abs(g)))*.01
zg=signed_log(g,gscale)
bound=float(np.abs(zg).max())
step_ids=[step for step,_ in saved]
fig=dual('Mapped gradient on 96 high-gradient channels')
ends=add_weight_stack(fig,time_items)
right_start=len(fig.data)
fig.add_trace(go.Surface(x=ci,y=step_ids,z=zg,surfacecolor=zg,customdata=g,
    cmin=-bound,cmax=bound,colorscale='RdBu_r',colorbar=dict(title='Signed log',x=1.02,len=.57),
    hovertemplate='Channel %{x}, step %{y}<br>Raw gradient %{customdata:.5g}<extra></extra>'),row=1,col=2)
for i,s in enumerate(step_ids):
    fig.add_trace(go.Scatter3d(x=ci,y=[s]*len(ci),z=zg[i],mode='lines',
        line=dict(color='#f6b43e',width=6),showlegend=False,hoverinfo='skip'),row=1,col=2)
masks=[[j<ends[k] or j==right_start or j==right_start+1+k for j in range(len(fig.data))]
       for k in range(len(labels))]
switch(fig,labels,masks,active=len(labels)-1,slider=True,prefix='Highlight ')
dual_layout(fig,'Gradient ridges across input channels and optimizer time',labels,
            ('Input channel','Saved step','Signed log gradient'))
present(fig)
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 7 · Multiscale wavelet dynamics between steps\n'
    'An orthonormal Haar transform separates horizontal, vertical, and diagonal '
    'detail at five scales. The 3D surface shows the measured energy for each saved '
    'interval. Larger supports describe coarser weight-space structure.'))

def haar2(w,levels=5):
    a=np.asarray(w,dtype=np.float64)
    result=[]
    for scale in range(1,levels+1):
        low=(a[:,::2]+a[:,1::2])/np.sqrt(2)
        high=(a[:,::2]-a[:,1::2])/np.sqrt(2)
        result.append({
            'Input-axis detail':(high[::2]+high[1::2])/np.sqrt(2),
            'Output-axis detail':(low[::2]-low[1::2])/np.sqrt(2),
            'Diagonal detail':(high[::2]-high[1::2])/np.sqrt(2)})
        a=(low[::2]+low[1::2])/np.sqrt(2)
    energy=np.sum(a*a)+sum(np.sum(d*d) for level in result for d in level.values())
    np.testing.assert_allclose(energy,np.sum(np.asarray(w,dtype=np.float64)**2),rtol=1e-11,atol=1e-12)
    return result,a

details=[haar2(w)[0] for _,w in intervals]
orientations=list(details[0][0])
energies={o:np.array([[np.sum(level[o]**2) for level in result] for result in details])
          for o in orientations}
ref=max(float(v.max()) for v in energies.values())
fig=dual('Haar wavelet energy ridge')
add_weight_stack(fig,intervals)
right_start=len(fig.data)
for name,e in energies.items():
    z=10*np.log10(np.maximum(e/ref,1e-7))
    fig.add_trace(go.Surface(x=[1,2,3,4,5],y=list(range(len(intervals))),z=z,customdata=e,
        colorscale='Plasma',cmin=-70,cmax=0,colorbar=dict(title='Relative dB',x=1.02,len=.57),
        hovertemplate=f'{name}<br>Haar level %{{x}}, interval %{{y}}<br>Raw energy %{{customdata:.5g}}<extra></extra>'),
        row=1,col=2)
switch(fig,orientations,[[j<right_start or j==right_start+k for j in range(len(fig.data))]
                        for k in range(len(orientations))])
interval_labels=[label for label,_ in intervals]
dual_layout(fig,'Wavelet energy in the weight movement between optimizer states',interval_labels,
            ('Haar level · support 2ⁱ','Saved interval','Relative log energy'))
fig.update_layout(scene2_yaxis=dict(tickvals=list(range(len(intervals))),ticktext=interval_labels))
present(fig)
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 8 · The guard transition as 3D Fourier relief\n'
    'Both frequency axes use cycles per channel index. Switch between the absolute '
    'power of the guard step and the signed difference between the guarded and original '
    'edit powers. The signed view uses a logarithmic scale around zero.'))

def fft_tiles(matrix):
    w=np.asarray(matrix,dtype=np.float64)
    power=np.abs(np.fft.fftshift(np.fft.fft2(w,norm='ortho')))**2
    np.testing.assert_allclose(power.sum(),np.sum(w*w),rtol=1e-10,atol=1e-12)
    return power.reshape(60,16,80,32).sum(axis=(1,3))

fx=np.fft.fftshift(np.fft.fftfreq(2560)).reshape(80,32).mean(1)
fy=np.fft.fftshift(np.fft.fftfreq(960)).reshape(60,16).mean(1)
p=fft_tiles(guard_step)
db=10*np.log10(np.maximum(p/p.max(),1e-6))
contrast=fft_tiles(guarded)-fft_tiles(original)
zc=signed_log(contrast,float(np.abs(contrast).max())*.01)
b=float(np.abs(zc).max())
fig=dual('Fourier power terrain')
add_weight_stack(fig,transitions)
j0=len(fig.data)
fig.add_trace(go.Surface(x=fx,y=fy,z=db,surfacecolor=db,customdata=p,colorscale='Plasma',
    cmin=-60,cmax=0,colorbar=dict(title='Power dB',x=1.02,len=.56),
    hovertemplate='Input %{x:.3f}<br>Output %{y:.3f}<br>%{z:.2f} dB<br>Power %{customdata:.5g}<extra></extra>'),
    row=1,col=2)
fig.add_trace(go.Surface(x=fx,y=fy,z=zc,surfacecolor=zc,customdata=contrast,colorscale='RdBu_r',
    cmin=-b,cmax=b,colorbar=dict(title='Signed log',x=1.02,len=.56),
    hovertemplate='Input %{x:.3f}<br>Output %{y:.3f}<br>Raw power difference %{customdata:+.5g}<extra></extra>'),
    row=1,col=2)
switch(fig,['Guard-step power','Signed power redistribution'],
       [[j<j0 or j==j0+k for j in range(len(fig.data))] for k in (0,1)])
dual_layout(fig,'Weight-space guard transition and 3D Fourier terrain',[k for k,_ in transitions],
            ('Input cycles/channel','Output cycles/channel','Log-scaled height'))
present(fig)
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 9 · Where the guard’s wavelet detail lives\n'
    'The right panel places the strongest signed coefficients back over their '
    'original channel supports. Height denotes wavelet support size. Choose an '
    'orientation to reveal up to 150 coefficients per scale. Marker color uses a '
    'signed logarithm, with the raw coefficient available on hover. These are '
    'localized descriptions of the weight change in the checkpoint’s channel ordering.'))

localized,coarse=haar2(guard_step)
scale=max(float(np.abs(d).max()) for level in localized for d in level.values())
fig=dual('Localized 3D Haar wavelet cloud')
add_weight_stack(fig,weights)
j0=len(fig.data)
limit=float(signed_log(scale,scale*.01))
for name in orientations:
    x=[]; y=[]; z=[]; values=[]; width=[]; level_id=[]
    for j,layer in enumerate(localized,1):
        d=layer[name]
        flat=d.ravel()
        n=min(150,len(flat))
        idx=np.argpartition(np.abs(flat),len(flat)-n)[-n:]
        idx=idx[np.abs(flat[idx])>0]
        yy,xx=np.unravel_index(idx,d.shape)
        support=2**j
        x.extend(((xx+.5)*support).tolist())
        y.extend(((yy+.5)*support).tolist())
        z.extend([j]*len(idx))
        values.extend(flat[idx].tolist())
        width.extend([support]*len(idx))
        level_id.extend([j]*len(idx))
    colors=signed_log(np.array(values),scale*.01)
    fig.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='markers',
        customdata=np.column_stack([values,width,level_id]),name=name,showlegend=False,
        marker=dict(size=3+4*np.abs(colors)/limit,color=colors,cmin=-limit,cmax=limit,
            colorscale='RdBu_r',showscale=True,colorbar=dict(title='Signed log',x=1.02,len=.56),opacity=.80),
        hovertemplate='Input center %{x}, output center %{y}<br>Support %{customdata[1]:.0f} × %{customdata[1]:.0f}'
                      '<br>Level %{customdata[2]:.0f}<br>Raw coefficient %{customdata[0]:+.5g}<extra></extra>'),
        row=1,col=2)
switch(fig,orientations,[[j<j0 or j==j0+k for j in range(len(fig.data))]
                        for k in range(len(orientations))])
dual_layout(fig,'Guard anatomy and localized signed wavelet coefficients',[k for k,_ in weights],
            ('Input channel center','Output channel center','Wavelet support'))
fig.update_layout(scene2_zaxis=dict(tickvals=[1,2,3,4,5],ticktext=['2 × 2','4 × 4','8 × 8','16 × 16','32 × 32']))
present(fig)
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 10 · All 32 transformer blocks over optimizer time\n'
    'Input and output channels are coordinates *inside* a layer. Here the left stack '
    'uses one outline per transformer block. The right map uses block number versus '
    'saved optimizer step and measures the Frobenius norm of each weight update. '
    'Both views use zero-based block numbering.'))
assert all(set(load_file(A/filename))=={'layer_31_left','layer_31_right'} for filename in
           ('zero_360m.safetensors','zero_360m_guarded.safetensors'))
all_tiles=[peaks(w) for _,w in saved]
ref=max(float(np.abs(v).max()) for v,_ in all_tiles)
fig=dual('Update magnitude by transformer block and saved step')
fig.add_traces([outline(block) for block in range(32)],rows=1,cols=1)
indices=[]
for (step,_),(v,idx) in zip(saved,all_tiles,strict=True):
    start=len(fig.data)
    fig.add_traces(plane(31,v,f'Block 31 at step {step}',ref,idx),rows=1,cols=1)
    indices.append(range(start,len(fig.data)))
steps=np.array([s for s,_ in saved])
norms=np.zeros((len(steps),32))
norms[:,31]=[np.linalg.norm(w) for _,w in saved]
fig.add_trace(go.Scatter3d(
    x=np.tile(np.arange(32),len(steps)),y=np.repeat(steps,32),z=norms.ravel(),
    mode='markers',name='Saved block measurements',
    marker=dict(size=np.where(norms.ravel()>0,6,2),color=norms.ravel(),
                colorscale='Cividis',cmin=0,cmax=float(norms.max()),showscale=True,
                colorbar=dict(title='ΔW norm',x=1.02,len=.54)),
    hovertemplate='Block %{x}<br>Step %{y}<br>Exact ΔW norm %{z:.5g}<extra></extra>'),row=1,col=2)
fig.add_trace(go.Scatter3d(x=[31]*len(steps),y=steps,z=norms[:,31],
    mode='lines',name='Block 31 trajectory',line=dict(color='#bc4f35',width=6),
    hoverinfo='skip'),row=1,col=2)
fixed=len(fig.data)
for i,step in enumerate(steps):
    fig.add_trace(go.Scatter3d(x=[31],y=[step],z=[norms[i,31]],mode='markers',
        marker=dict(size=10,color='#f1ad34',symbol='diamond'),
        name='Selected step',showlegend=False,hoverinfo='skip'),row=1,col=2)
labels=[f'Step {s}' for s in steps]
switch(fig,labels,[[j<32 or j in indices[k] or fixed-2<=j<fixed or j==fixed+k
                    for j in range(len(fig.data))] for k in range(len(steps))],
       active=len(steps)-1,slider=True,prefix='Inspect ')
dual_layout(fig,'Whole-transformer view · weight changes across depth and optimizer time',
            list(map(str,range(32))),('Transformer block','Saved optimizer step','Frobenius norm of ΔW'))
fig.update_layout(scene_zaxis=dict(tickvals=[0,7,15,23,31],ticktext=['0','7','15','23','31']),
                  scene2_xaxis=dict(tickvals=[0,7,15,23,31]))
present(fig)
display(pd.DataFrame({'saved step':steps,'block 31 update norm':norms[:,31],
                      'blocks with nonzero update':np.count_nonzero(norms,axis=1)}))
display(Markdown('The checkpoint weights were frozen outside the fitted projection. '
    'Block 31 contains the only learned matrix update. Earlier blocks still compute '
    'nonzero activations during inference; the floor records zero **weight change**. '
    'These are optimizer snapshots, separate from token positions during generation.'))
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 11 · Nine measured slices of the gradient surface\n'
    'Steps 10, 25, and 50 were recovered by rerunning the original optimizer on '
    'the same frozen training activations. The replay was checked against all six '
    'previously saved gradient and weight snapshots. Gold highlights the selected '
    'slice; hover for the raw gradient and step provenance.'))
replayed=json.loads((A/'optimizer_replay_atlas.json').read_text(encoding='utf8'))
nine=replayed['steps']
more_steps=[s['step'] for s in nine]
g=np.asarray([s['search_direction'] for s in nine])
ch=np.sort(np.argsort(np.abs(g).max(axis=0))[-96:])
g=g[:,ch]
zg=signed_log(g,float(np.abs(g).max())*.005)
bound=float(np.abs(zg).max())
labels=[f"Step {s}"+(" *" if s in replayed['recovered'] else "") for s in more_steps]
items=[(label,left*np.asarray(s['right'],dtype=np.float32)[None,:])
       for label,s in zip(labels,nine,strict=True)]
fig=dual('Nine gradient slices · * recovered by optimizer replay')
ends=add_weight_stack(fig,items)
right_start=len(fig.data)
fig.add_trace(go.Surface(x=ch,y=more_steps,z=zg,customdata=g,
    colorscale='RdBu_r',cmin=-bound,cmax=bound,opacity=.88,
    colorbar=dict(title='Signed log',x=1.02,len=.57),
    hovertemplate='Input channel %{x}, step %{y}<br>Raw mapped gradient %{customdata:+.5g}<extra></extra>'),
    row=1,col=2)
for index,s in enumerate(more_steps):
    origin='Recovered optimizer state' if s in replayed['recovered'] else 'Previously saved state'
    fig.add_trace(go.Scatter3d(x=ch,y=[s]*len(ch),z=zg[index],customdata=g[index],mode='lines',
        line=dict(color='#f4ae30',width=6),name=origin,showlegend=False,
        hovertemplate=origin+'<br>Channel %{x}<br>Step %{y}<br>Raw gradient %{customdata:+.5g}<extra></extra>'),
        row=1,col=2)
switch(fig,labels,[[j<ends[i] or j==right_start or j==right_start+1+i for j in range(len(fig.data))]
                    for i in range(len(labels))],active=len(labels)-1,slider=True,prefix='Highlight ')
dual_layout(fig,'Gradient activity with three additional optimizer snapshots',labels,
            ('MLP input channel','Optimizer step','Signed log of mapped gradient'))
present(fig)
display(Markdown(f"Maximum absolute replay error on saved states: **{replayed['max_abs_replay_error']:.2g}**."))
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 12 · Heatmaps of the actual transformer tensors\n'
    'Every row is a transformer block. Every column group is a real attention projection, '
    'MLP projection, or normalization vector. Each small heatmap is a normalized tile '
    'grid of its native shape. Hover to see the shape, exact tile channel spans, parameter '
    'count, and tensor update totals. A norm vector is repeated vertically for legibility.'))
meta=json.loads((A/'architecture_atlas_tensors.json').read_text(encoding='utf8'))
modules=meta['modules']
nr,nc=meta['tiles']
architecture=np.load(A/'architecture_atlas_tiles.npz')
records={(r['block'],r['module']):r for r in meta['records']}
width=len(modules)*nc
height=32*nr
def flatten_grid(values):
    return values.transpose(0,2,1,3).reshape(height,width)
hover=np.empty((height,width),dtype=object)
for block in range(32):
    for m,label in enumerate(modules):
        info=records[(block,label)]
        no,ni=info['shape'] if len(info['shape'])==2 else (1,info['shape'][0])
        for y in range(nr):
            for x in range(nc):
                a,b=(y*no//nr,(y+1)*no//nr) if no>1 else (0,1)
                c,d=x*ni//nc,(x+1)*ni//nc
                output=f'<br>Output [{a}, {b})' if no>1 else '<br>Norm vector'
                hover[block*nr+y,m*nc+x]=(f"Block {block} · {label}<br>Native shape {info['shape']} · "
                    f"{info['parameters']:,} weights{output}<br>Input [{c}, {d})"
                    f"<br>Original total ΔW norm {info['original_delta_norm']:.5g}"
                    f"<br>Guarded total ΔW norm {info['guarded_delta_norm']:.5g}")
fig=make_subplots(rows=1,cols=2,shared_yaxes=True,horizontal_spacing=.11,
                  subplot_titles=['Checkpoint weights','Edit magnitude'])
wmin=min(float(architecture[k][architecture[k]>0].min()) for k in ('base','after'))
wmax=max(float(architecture[k].max()) for k in ('base','after'))
dmax=max(float(architecture[k].max()) for k in ('original_delta','guarded_delta'))
modes=[('Baseline weights','base','weight'),('Guarded merged weights','after','weight'),
       ('Original ΔW','original_delta','delta'),('Guarded ΔW','guarded_delta','delta')]
for i,(name,key,kind) in enumerate(modes):
    tile_value=flatten_grid(architecture[key])
    color=np.where(tile_value>0,np.log10(np.maximum(tile_value,1e-20)),np.nan) if kind=='weight' else np.where(tile_value>0,tile_value,np.nan)
    tips=np.char.add(hover.astype(str),
        np.array([f'<br>{name} RMS {x:.5g}' for x in tile_value.ravel()]).reshape(tile_value.shape))
    fig.add_trace(go.Heatmap(z=color,text=tips,name=name,hoverongaps=False,
        hovertemplate='%{text}<extra></extra>',coloraxis='coloraxis' if kind=='weight' else 'coloraxis2',
        visible=i in (0,3)),row=1,col=1 if kind=='weight' else 2)
    if kind=='delta':
        zero=np.where(tile_value==0,0.,np.nan)
        fig.add_trace(go.Heatmap(z=zero,text=tips,hoverongaps=False,hovertemplate='%{text}<extra></extra>',
            colorscale=[[0,'rgba(239,245,251,.10)'],[1,'rgba(239,245,251,.10)']],
            showscale=False,visible=i==3),row=1,col=2)
fig.update_layout(title='32 blocks × 9 actual tensor types · baseline, merged weights, and differences',
    template='plotly_white',paper_bgcolor='#f8fbff',plot_bgcolor='#eaf1f8',height=950,
    margin=dict(l=55,r=80,t=105,b=55),
    coloraxis=dict(colorscale='Cividis',cmin=np.log10(wmin),cmax=np.log10(wmax),
        colorbar=dict(title='log₁₀ RMS W',x=.45,len=.54)),
    coloraxis2=dict(colorscale=[[0,'#eef4fa'],[.19,'#dce9f4'],[.2,'#86add0'],[.55,'#346a9e'],[1,'#984342']],
        cmin=0,cmax=dmax,colorbar=dict(title='RMS ΔW',x=1.02,len=.54)),
    updatemenus=[dict(x=.04,y=1.15,buttons=[
        dict(label='Baseline + guarded delta',method='update',args=[{'visible':[True,False,False,False,True,True]}]),
        dict(label='Merged + guarded delta',method='update',args=[{'visible':[False,True,False,False,True,True]}]),
        dict(label='Baseline + original delta',method='update',args=[{'visible':[True,False,True,True,False,False]}])])])
fig.update_xaxes(tickvals=[m*nc+(nc-1)/2 for m in range(len(modules))],ticktext=modules,tickangle=-35)
fig.update_yaxes(tickvals=[k*nr+(nr-1)/2 for k in (0,4,8,12,16,20,24,28,31)],
                 ticktext=['0','4','8','12','16','20','24','28','31'],title='Transformer block')
for col in (1,2):
    for j in range(1,len(modules)):
        fig.add_vline(x=j*nc-.5,line_width=.6,line_color='#d6e0e9',row=1,col=col)
    for j in range(1,32):
        fig.add_hline(y=j*nr-.5,line_width=.5,line_color='#dce5ed',row=1,col=col)
present(fig)
display(pd.DataFrame([r for r in meta['records'] if r['guarded_delta_norm'] or r['original_delta_norm']]))
""".strip()),
    nb.v4.new_code_cell(r"""
display(Markdown('## 13 · Fourier relief with a shared shape reference\n'
    'Height shows log spectral power as a fraction of each matrix’s total power. '
    'Blue and red show where that fraction is lower or higher than in the original '
    'final edit. Pale guide curves show the original edit on every selection. '
    'The menu spans three optimizer states and the two guard comparisons. Hover '
    'for unclipped power and the signed change in decibels.'))
replay_weights={s['step']:left*np.asarray(s['right'],dtype=np.float32)[None,:] for s in nine}
states=[('Step 10',replay_weights[10]),('Step 25',replay_weights[25]),('Step 50',replay_weights[50]),
        ('Original final',original),('Guarded final',guarded),('Guard step alone',guard_step)]
reference=fft_tiles(original)
reference/=reference.sum()
summary=[fft_tiles(w) for _,w in states]
summary=[v/v.sum() for v in summary]
floor=max(float(reference.max())*1e-6,1e-12)
base_db=10*np.log10(np.maximum(reference,floor))
surfaces=[10*np.log10(np.maximum(v,floor)) for v in summary]
max_db=float(np.percentile(np.concatenate([z.ravel() for z in surfaces]),98))
min_db=float(np.max(base_db))-55
max_db=max(min_db+5,max_db)
fig=dual('Fourier shape · colored by gain or loss versus the original edit')
ends=add_weight_stack(fig,states)
curves_start=len(fig.data)
for k in range(4,len(fy),9):
    fig.add_trace(go.Scatter3d(x=fx,y=np.full(len(fx),fy[k]),z=np.clip(base_db[k],min_db,max_db),
        mode='lines',line=dict(color='#365971',width=3),opacity=.34,
        hoverinfo='skip',showlegend=False),row=1,col=2)
surface_start=len(fig.data)
for (label,_),s,z in zip(states,summary,surfaces,strict=True):
    gain=z-base_db
    fig.add_trace(go.Surface(x=fx,y=fy,z=np.clip(z,min_db,max_db),surfacecolor=gain,
        customdata=np.stack([s,z,gain],axis=-1),opacity=.79,colorscale='RdBu_r',cmin=-20,cmax=20,
        colorbar=dict(title='Gain/loss<br>vs. original (dB)',x=1.02,len=.58),
        hovertemplate=label+'<br>Input %{x:.3f}, output %{y:.3f}<br>Power fraction %{customdata[0]:.4g}'
                       '<br>Unclipped level %{customdata[1]:.2f} dB'
                       '<br>Relative change %{customdata[2]:+.2f} dB<extra></extra>'),
        row=1,col=2)
labels=[label for label,_ in states]
masks=[[j<ends[i] or curves_start<=j<surface_start or j==surface_start+i
        for j in range(len(fig.data))] for i in range(len(labels))]
switch(fig,labels,masks,active=4,slider=True,prefix='Compare ')
dual_layout(fig,'Spectral redistribution over optimizer time and after guarding',labels,
            ('Input cycles/channel','Output cycles/channel','Log power fraction'))
present(fig)
display(Markdown(f'The shared relief height is clipped to **{min_db:.1f} to {max_db:.1f} dB** '
    'to reveal the surrounding structure. The blue/red scale is clipped to ±20 dB. '
    'Hover values retain the calculated values above the numerical floor.'))
""".strip()),
]

def main():
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    book=nb.v4.new_notebook(cells=CELLS,metadata={
        'kernelspec':dict(display_name='Python 3',language='python',name='python3')})
    NotebookClient(book,timeout=150,kernel_name='python3',
                   resources={'metadata':{'path':str(HERE)}}).execute()
    nb.validate(book)
    target=HERE/'project_zero_exploded_weights.ipynb'
    nb.write(book,target)
    html,_=HTMLExporter(exclude_input=True).from_notebook_node(book)
    target.with_suffix('.html').write_text(html,encoding='utf8')
    print(f'Executed {len(CELLS)} cells in {target}')


if __name__=='__main__':
    main()
