"""Build and optionally execute the Project Zero weight and behavior atlas."""
import argparse
from pathlib import Path
import sys

import nbformat as nb

HERE = Path(__file__).resolve().parent
CELLS = []


def md(text):
    CELLS.append(nb.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nb.v4.new_code_cell(text.strip()))


md(r"""
# Project Zero · Inside a 360M weight edit
**SmolLM2-360M Base • prompt-level behavior • activation geometry • parameter updates**

The intervention applies a rank-one delta to the down projection in block 31, using zero-based block numbering. This atlas starts with observable answers, then follows the same examples through probability, hidden-state, and parameter views.

**How to explore** · Select a prompt in the menus, hover for case IDs and margins, and rotate the 3D figures. The paired arithmetic controls use the same wording and nearby operands. Additional controls probe nonzero arithmetic, inferred absence, and grammatical agreement.
""")
code("""
from pathlib import Path
import json, hashlib
from html import escape
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from IPython.display import display, HTML, Markdown
import plotly.graph_objects as go
import plotly.express as px
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

def locate():
    for parent in (Path.cwd(), *Path.cwd().parents):
        for root in (parent, parent/'folded-smollm2-release'):
            if (root/'results'/'smollm2-360m-zero-v9'/'generation.json').exists():
                return root
    raise FileNotFoundError('Run zero_atlas_v9.py from the workspace first.')

ROOT = locate()
A = ROOT/'results'/'smollm2-360m-zero-v9'
V8 = ROOT/'results'/'smollm2-360m-zero-v8'
read = lambda name, root=A: json.loads((root/name).read_text(encoding='utf8'))
M = pd.DataFrame(read('manifest.json')).set_index('id')
E, G = read('evaluation.json'), read('generation.json')
S, V, P = read('selection.json'), read('validation.json'), read('protocol.json')
opt = read('optimization.json')
geo = np.load(A/'geometry.npz')
pd.set_option('display.max_colwidth', None)
palette = dict(baseline='#126982', edited='#a13b61', lexical='#a66900', target='#ab3d67', control='#007f7a')
display(HTML('''<style>
.jp-RenderedHTMLCommon h1,.jp-RenderedHTMLCommon h2 {color:#173047;letter-spacing:-.025em}
.jp-RenderedHTMLCommon h2 {border-bottom:1px solid #d7e1e8;padding-bottom:.45em}
.jp-RenderedHTMLCommon table th {background:#eaf1f6;color:#173047}
.jp-RenderedHTMLCommon details {color:#173047}
.jp-RenderedHTMLCommon summary {cursor:pointer}
.jp-RenderedHTMLCommon pre {background:#f2f6fa;border-radius:6px;padding:.65em}
</style>'''+ '<script>'+get_plotlyjs()+'</script>'))
def show(fig, title, height=440):
    fig.update_layout(template='plotly_white', height=height, title=title,
                      font=dict(family='Arial',color='#173047'),
                      margin=dict(l=58,r=34,t=65,b=50),
                      paper_bgcolor='#fbfcff', plot_bgcolor='#ffffff')
    display(HTML(fig.to_html(full_html=False, include_plotlyjs=False,
                             config=dict(displaylogo=False,responsive=True))))
""")
md("""
## 01 · Freeze the benchmark
Arithmetic uses disjoint minuend ranges and different template families in training, validation, and test. Short demonstrations appear in both validation and test. The extra controls use separate prompt strings; some share template families and nouns.
""")
code("""
assert M.prompt.is_unique
assert all(M.loc[row.matched,'matched']==i for i,row in M.iterrows())
assert set(E['baseline']) == set(M[M.split=='test'].index)
assert hashlib.sha256((A/'zero_360m.safetensors').read_bytes()).hexdigest()==S['factor_sha256']
display(M.groupby(['split','facet','scaffold']).size().rename('prompts').to_frame())
display(M[['split','facet','role','prompt','expected','matched']].groupby(['split','facet']).head(1))
""")
md("""
## 02 · Establish performance before reading the edits
A two-choice answer is eligible if its complete expected continuation beats its foil. Greedy eligibility comes from the strict parser applied to decoded text. These are two separate estimates of demonstrated behavior.
""")
code("""
ids = list(E['baseline'])
T = M.loc[ids].copy()
for arm in ('baseline','edited','lexical'):
    for key in ('correct','margin','choice_p'):
        T[f'{arm}_{key}']=[E[arm][i][key] for i in ids]
for arm in ('baseline','edited'):
    T[f'{arm}_greedy']=[G[arm][i]['correct'] for i in ids]
    T[f'{arm}_raw']=[G[arm][i]['text'] for i in ids]
T['cohort']=np.where(T.facet.eq('subtraction'),T.role,T.facet+' control')
metrics = ['baseline_correct','edited_correct','lexical_correct','baseline_greedy','edited_greedy']
display(T.groupby('cohort')[metrics].agg(['sum','size']))
n=int(T.baseline_correct.sum())
assert n>0
""")
code("""
acc=T.groupby('cohort')[metrics].mean().reset_index().melt(id_vars='cohort')
show(px.bar(acc,x='cohort',y='value',color='variable',barmode='group',
            labels={'value':'Fraction correct','variable':'Model and scoring mode'}),
     'Performance by held-out cohort')
""")
code("""
def transition_table(mode):
    before=T['baseline_'+mode]
    after=T['edited_'+mode]
    return T.assign(eligible=before, lost=before&~after,
                    recovered=~before&after).groupby('cohort')[['eligible','lost','recovered']].sum()
display(transition_table('correct'),transition_table('greedy'))
f=T[T.facet.eq('subtraction')].groupby(['role','scaffold'])[metrics].agg(['sum','size'])
display(f)
""")
code("""
def wilson(k,n):
    if not n:
        return (np.nan,np.nan)
    z=1.959964
    p=k/n
    d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,c-h),min(1,c+h)
for mode in ('correct','greedy'):
    baseline=T['baseline_'+mode]
    edited=T['edited_'+mode]
    metric=T.assign(eligible=baseline,lost=baseline&~edited).groupby(['facet','role'])[['eligible','lost']].sum()
    metric[['95% low','95% high']]=[wilson(k,n) for k,n in zip(metric.lost,metric.eligible)]
    display(metric)
""")
md(r"""
## 03 · Inspect the text and probability together
The bars below show the probability of each complete continuation. Their residual is all other continuations. Each pair of candidate strings has distinct first differing tokens, so the corresponding continuation events are disjoint. The table also shows the exact greedy text for the unedited and edited checkpoint.

For prompt (x) and candidate (y), (ell(ymid x)=sum_tlog p(y_tmid x,y_{<t})). The plotted two-choice probability is (sigma(ell(y_{mathrm{expected}}mid x)-ell(y_{mathrm{foil}}mid x))). The probability-mass view uses the absolute values (expell(ymid x)).
""")
code("""
fingerprint = T.assign(delta=T.edited_margin-T.baseline_margin)
failed = fingerprint[T.baseline_correct & ~T.edited_correct & T.cohort.ne('target')]
free_failed = fingerprint[T.baseline_greedy & ~T.edited_greedy & T.cohort.ne('target')]
focus = list(dict.fromkeys([
    *failed.index,
    *free_failed.groupby('cohort').head(1).index,
    *fingerprint[fingerprint.cohort=='target'].nsmallest(5,'delta').index,
    *fingerprint[fingerprint.cohort=='control'].nsmallest(4,'delta').index,
    *fingerprint[fingerprint.facet=='absence'].head(3).index]))
details = ['prompt','expected','options','baseline_raw','edited_raw','baseline_margin','edited_margin']
display(T.loc[focus,details])
display(failed[details])
display(free_failed.groupby('cohort').head(2)[details])
""")
code("""
for i in focus[:5]:
    r=T.loc[i]
    p=escape(r.prompt)
    before=escape(r.baseline_raw)
    after=escape(r.edited_raw)
    display(HTML(f'<details style="padding:9px 0"><summary><b>{i}</b> · {escape(r.cohort)}'
                 f'</summary><pre style="white-space:pre-wrap">{p}</pre>'
                 f'<b>Baseline</b><pre style="white-space:pre-wrap">{before}</pre>'
                 f'<b>Weight edit</b><pre style="white-space:pre-wrap">{after}</pre></details>'))
""")
code("""
fig=go.Figure()
for j,i in enumerate(focus):
    p=np.array([E[a][i]['logp'] for a in ('baseline','edited','lexical')])
    values=np.exp(p)
    groups=['Expected '+T.loc[i,'options'][0], 'Foil '+T.loc[i,'options'][1], 'Other probability']
    for k,series in enumerate([values[:,0],values[:,1],np.maximum(0,1-values.sum(axis=1))]):
        fig.add_bar(x=['Baseline','Final-block edit','Lexical control'],y=series,name=groups[k],
                    marker_color=['#126982','#a13b61','#cbd7e0'][k],visible=j==0)
fig.update_layout(barmode='stack', yaxis_title='Continuation probability',
    updatemenus=[dict(y=1.16, buttons=[dict(label=i,method='update',
                     args=[{'visible':[j//3==k for j in range(len(fig.data))]}])
                     for k,i in enumerate(focus)])])
show(fig,'Probability mass for the selected case',490)
""")
code("""
show(px.scatter(fingerprint.reset_index(),x='baseline_choice_p',y='edited_choice_p',
                color='cohort',hover_name='id',hover_data=['expected','scaffold','delta'])
     .add_shape(type='line',x0=0,x1=1,y0=0,y1=1,line=dict(color='#8396a6',dash='dot'))
     .add_hline(y=.5,line_dash='dot').add_vline(x=.5,line_dash='dot'),
     'Two-choice probability before and after the weight update')
""")
code("""
bins=np.linspace(0,1,9)
parts=[]
for arm in ('baseline','edited','lexical'):
    for i in ids:
        r=E[arm][i]; p=r['choice_p']
        parts.append((arm,'target' if T.loc[i,'cohort']=='target' else 'protected',p))
ptable=pd.DataFrame(parts,columns=['arm','family','probability'])
show(px.histogram(ptable,x='probability',color='arm',facet_col='family',barmode='overlay',
                  opacity=.55,nbins=24),
     'Distribution of the expected answer’s two-choice probability')
""")
code("""
show(px.scatter_3d(fingerprint.reset_index(),x='baseline_margin',y='edited_margin',
                   z='lexical_margin',color='cohort',hover_name='id',
                   hover_data=['expected','scaffold','delta']),
     'Three probability regimes · base, weight edit, lexical control',620)
""")
code("""
scores=pd.DataFrame([(i,a,E[a][i]['margin'],E[a][i]['choice_p'],T.loc[i,'cohort'])
                     for i in ids for a in ('baseline','edited','lexical')],
                    columns=['id','arm','margin','probability','cohort'])
fig=px.scatter(scores,x='margin',y='probability',color='arm',symbol='cohort',hover_name='id',
               color_discrete_map=palette,opacity=.65)
x=np.linspace(scores.margin.min(),scores.margin.max(),250)
fig.add_scatter(x=x,y=1/(1+np.exp(-x)),mode='lines',name='Sigmoid',line=dict(color='#28364a'))
show(fig,'Probability squashing · log-odds mapped through the sigmoid')
""")
md(r"""
## 04 · Fit history and preservation
The training loss suppresses the zero-versus-one margin on eligible targets and penalizes matched-control margin drift. Adam updates the coefficient vector in a regularized basis built from training MLP inputs. The validation gate permits at most 5% loss on eligible protected rows. The displayed steps are saved optimizer states; dose trials multiply a saved update without advancing the optimizer.

With training feature matrix (X), let (C C^	op=XX^	op+lambda I), (B=C^{-1}X), and (r=B^	op	heta). A down-projection input (u) adds (l(r^	op u)) to the final residual. The frozen-state sweep reruns the final RMS normalization and output head on that updated residual.
""")
code("""
trials=pd.DataFrame(V['trials'])
hist=pd.DataFrame([dict(penalty=b['penalty'],**{k:v for k,v in row.items() if not isinstance(v,list)})
                   for b in opt for row in b['steps']])
display(pd.DataFrame([S['chosen']]) if S['chosen'] else Markdown('Validation selected zero dose.'))
show(px.line(hist.melt(id_vars=['penalty','step'],value_vars=['loss','target','preservation']),
             x='step',y='value',color='penalty',facet_col='variable',markers=True),
     'Objective and preservation penalty through training')
""")
code("""
fig=px.scatter(trials,x='control_losses',y='target_losses',color='step',symbol='penalty',
               hover_data=['dose','control_n','target_n','control_drift'])
if S['chosen']:
    chosen=S['chosen']
    fig.add_scatter(x=[chosen['control_losses']],y=[chosen['target_losses']],mode='markers',
                    name='Selected',marker=dict(symbol='star',size=18,color='#111827'))
show(fig,'Validation tradeoff across saved states and doses')
""")
code("""
trajectory=px.scatter_3d(trials,x='control_drift',y='target_losses',z='control_losses',
                         color='step',symbol='penalty',hover_data=['dose','target_n','control_n'])
show(trajectory,'Validation surface · drift, impairment, and preservation',600)
""")
md(r"""
## 05 · Rotate through parameter space
The intervention is (Delta W = lr^	op). Its only potentially nonzero singular value is (|l|_2|r|_2). The factor heatmaps below show actual matrix entries. The 3D channel map is a projection of sampled checkpoint rows in their original input-channel coordinates.
""")
code("""
left=np.array(S['left'])
right=np.array(S['right'])
row_ids=np.array(S['weight_row_indices'])
W=np.array(S['weight_rows'])
delta=left[row_ids,None]*right
display(pd.DataFrame({
    'metric':['rank upper bound','delta Frobenius norm','delta / original weight norm',
              'hook reload max absolute margin error','merged max absolute margin error'],
    'value':[1,np.linalg.norm(left)*np.linalg.norm(right),S['relative_norm'],
             S['equivalence']['hook_reload'],S['equivalence']['hook_merge']]}))
cols=np.argsort(np.abs(right))[-32:][::-1]
rows=np.argsort(np.abs(left[row_ids]))[-20:][::-1]
fig=make_subplots(rows=1,cols=2,subplot_titles=('Baseline entries','Exact delta entries'))
for i,mat in enumerate((W,delta),1):
    fig.add_heatmap(z=mat[np.ix_(rows,cols)],x=[str(c) for c in cols],
                    y=[str(c) for c in row_ids[rows]],coloraxis=f'coloraxis{i if i>1 else ""}',row=1,col=i)
fig.update_layout(coloraxis=dict(colorscale='RdBu',cmid=0,colorbar=dict(x=.44)),
                  coloraxis2=dict(colorscale='RdBu',cmid=0,colorbar=dict(x=1.02)))
show(fig,'Block 31 down projection · sampled output rows × high-update input channels',490)
""")
code("""
fig=make_subplots(rows=1,cols=2,subplot_titles=('Output factor l','Input factor r'))
fig.add_bar(x=np.argsort(abs(left))[-25:],y=left[np.argsort(abs(left))[-25:]],row=1,col=1)
fig.add_bar(x=cols,y=right[cols],row=1,col=2)
show(fig,'Signed factor values on the highest-magnitude channels')
""")
code("""
x=geo['train_features']
train=M[M.split=='train'].copy()
assert len(train)==len(x)
train['factor_response']=x@right
train['input_norm']=np.linalg.norm(x,axis=1)
fig=px.scatter(train.reset_index(),x='input_norm',y='factor_response',color='role',
               hover_name='id',hover_data=['prompt'],color_discrete_map=palette)
show(fig,'Exact right-factor response on training MLP activations')
""")
code("""
train_pc=PCA(n_components=3).fit_transform(x)
cloud=pd.DataFrame(train_pc,columns=['PC1','PC2','PC3']).join(
    train.reset_index()[['id','role','scaffold','factor_response']])
show(px.scatter_3d(cloud,x='PC1',y='PC2',z='PC3',color='factor_response',
                   symbol='role',hover_name='id',hover_data=['scaffold'],
                   color_continuous_scale='RdBu_r',color_continuous_midpoint=0),
     'Training-input latent clusters colored by the exact learned intervention',610)
""")
code("""
wp=PCA(n_components=3).fit(W)
wcoords=wp.transform(W)
wedit=wp.transform(W+delta)
weight_df=pd.DataFrame(wcoords,columns=['PC1','PC2','PC3']).assign(channel=row_ids,
              abs_delta=np.linalg.norm(delta,axis=1),signed_output_factor=left[row_ids])
fig=px.scatter_3d(weight_df,x='PC1',y='PC2',z='PC3',color='abs_delta',
                  hover_name='channel',hover_data=['signed_output_factor'],color_continuous_scale='Viridis')
show(fig,'3D checkpoint row geometry · color is exact row update norm',600)
""")
code("""
Wunit=W/np.maximum(np.linalg.norm(W,axis=1,keepdims=True),1e-12)
weight_clusters=KMeans(n_clusters=4,random_state=23,n_init=10).fit_predict(Wunit)
w3=PCA(n_components=3).fit_transform(Wunit)
d=pd.DataFrame(w3,columns=['PC1','PC2','PC3']).assign(channel=row_ids,
    cluster=weight_clusters.astype(str),delta_norm=np.linalg.norm(delta,axis=1))
display(d.groupby('cluster').delta_norm.agg(['size','median','max']))
show(px.scatter_3d(d,x='PC1',y='PC2',z='PC3',color='cluster',hover_name='channel',
                   hover_data=['delta_norm']),
     '3D weight-row neighborhoods · clusters fit in normalized weight space',570)
""")
code("""
strength=np.linalg.norm(delta,axis=1)
moves=pd.DataFrame({'channel':row_ids,'delta':strength,
                    'represented_in_PCA':np.linalg.norm(wedit-wcoords,axis=1)})
show(px.scatter(moves,x='delta',y='represented_in_PCA',hover_name='channel'),
     'How much of each exact row change appears in the 3D projection')
""")
md(r"""
## 06 · Gradient and weight paths over optimization
The left factor is fixed. A saved coefficient gradient is (
abla_	heta L). The neighboring display maps that gradient through the training basis into input-coordinate space. That mapped vector is a search direction under this parameterization. The weight path shows the actual saved right factors.
""")
code("""
steps = pd.DataFrame([dict(penalty=b['penalty'],step=s['step'],
                           right=s['right'],gradient=s['search_direction'],
                           coeff=s['coefficient_gradient']) for b in opt for s in b['steps']])
def path3(vectors, title):
    q=PCA(n_components=3).fit_transform(np.stack(vectors))
    q=pd.DataFrame(q,columns=['PC1','PC2','PC3']).join(steps[['penalty','step']])
    q['fit']=q.penalty.astype(str)
    show(px.line_3d(q,x='PC1',y='PC2',z='PC3',color='fit',markers=True,hover_data=['step']),title,590)
path3(steps.right,'Actual weight factor trajectory · PCA of right-factor checkpoints')
""")
code("""
path3(steps.gradient,'Mapped optimization gradient directions · independent PCA')
""")
code("""
rr=np.stack(steps.right)
gg=np.stack(steps.gradient)
grad_basis=PCA(n_components=3).fit(rr)
locations=grad_basis.transform(rr)
unit_grad=gg/np.maximum(np.linalg.norm(gg,axis=1,keepdims=True),1e-12)
vectors=-unit_grad@grad_basis.components_.T
fig=go.Figure()
for p in sorted(steps.penalty.unique()):
    k=steps.penalty.eq(p).to_numpy()
    a=locations[k]
    fig.add_scatter3d(x=a[:,0],y=a[:,1],z=a[:,2],mode='lines+markers',name=f'Penalty {p}',
                      text=steps.step[k])
fig.add_cone(x=locations[:,0],y=locations[:,1],z=locations[:,2],
             u=vectors[:,0],v=vectors[:,1],w=vectors[:,2],anchor='tail',
             sizemode='absolute',sizeref=max(.01,float(np.ptp(locations))*.12),
             colorscale='Teal',showscale=False)
show(fig,'Weight paths with projected negative-gradient directions',610)
""")
code("""
fig=px.line(hist,x='step',y=['weight_norm','coefficient_gradient_norm'],color='penalty',
            markers=True,log_y=False)
show(fig,'Update norm and coefficient gradient norm at measured training steps')
""")
md("""
## 07 · Follow the same prompts through latent space
The geometry file records residual activations at the last prompt token across all 32 transformer blocks. The shared display basis is fitted once to sampled unedited activations and then reused for edited states. Block 31 is downstream of the weight delta. Distances between dots are projected distances; the next views retain original-space distances as well.
""")
code("""
sel_ids=geo['ids'].tolist()
B=geo['base']
H=geo['edited']
assert B.shape==H.shape and B.shape[0]==32 and B.shape[1]==len(sel_ids)
labels=T.loc[sel_ids,'cohort'].to_numpy()
basis=PCA(n_components=3).fit(B[::4].reshape(-1,B.shape[-1]))
BP=basis.transform(B.reshape(-1,B.shape[-1])).reshape(*B.shape[:2],3)
HP=basis.transform(H.reshape(-1,H.shape[-1])).reshape(*H.shape[:2],3)
print('Shared-depth PCA variance retained:',np.round(basis.explained_variance_ratio_,4))
""")
code("""
fig=go.Figure()
for layer in (0,7,15,23,29,31):
    for cohort in sorted(set(labels)):
        idx=labels==cohort
        xyz=BP[layer,idx]
        fig.add_scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',
                          name=cohort,text=np.array(sel_ids)[idx],visible=layer==31,
                          marker=dict(size=5))
levels=(0,7,15,23,29,31)
width=len(set(labels))
fig.update_layout(updatemenus=[dict(buttons=[dict(label=f'Block {n}',method='update',
   args=[{'visible':[i//width==j for i in range(len(fig.data))]}]) for j,n in enumerate(levels)])])
show(fig,'Shared 3D residual projection across depth',610)
""")
code("""
fig=go.Figure()
for cohort in sorted(set(labels)):
    idx=labels==cohort
    for tag,coords,symbol in [('Base',BP,'circle'),('Edited',HP,'diamond-open')]:
        a=coords[-1,idx]
        fig.add_scatter3d(x=a[:,0],y=a[:,1],z=a[:,2],text=np.array(sel_ids)[idx],
                          mode='markers',name=f'{cohort} · {tag}',marker=dict(size=5,symbol=symbol))
show(fig,'Shared geometry overlay · base and edited residual states',610)
""")
code("""
shift=H-B
depth=np.linalg.norm(shift,axis=-1)
fig=go.Figure()
for cohort in sorted(set(labels)):
    series=depth[:,labels==cohort].mean(1)
    fig.add_scatter(x=list(range(32)),y=series,name=cohort,mode='lines+markers')
fig.update_yaxes(title='Mean residual delta L2')
show(fig,'Measured activation displacement across all 32 blocks')
""")
code("""
last=shift[-1]
coords=PCA(n_components=3).fit_transform(last)
d=pd.DataFrame(coords,columns=['PC1','PC2','PC3']).assign(id=sel_ids,cohort=labels,
                        original_norm=np.linalg.norm(last,axis=1))
show(px.scatter_3d(d,x='PC1',y='PC2',z='PC3',color='cohort',hover_name='id',
                   hover_data=['original_norm']),
     'Independent PCA of edit-induced latent displacements',590)
""")
code("""
Z=B[-1]
Zunit=Z/np.maximum(np.linalg.norm(Z,axis=1,keepdims=True),1e-10)
km=KMeans(n_clusters=4,random_state=23,n_init=10).fit(Zunit)
coord=PCA(n_components=3).fit_transform(Zunit)
groups=pd.DataFrame(coord,columns=['PC1','PC2','PC3']).assign(id=sel_ids,cohort=labels,
                              cluster=km.labels_.astype(str))
display(pd.crosstab(groups.cluster,groups.cohort))
show(px.scatter_3d(groups,x='PC1',y='PC2',z='PC3',color='cluster',symbol='cohort',
                   hover_name='id'), 'Exploratory clusters of normalized final-layer activations',610)
""")
code("""
similar=Zunit@Zunit.T
np.fill_diagonal(similar,-np.inf)
j=similar.argmax(axis=1)
nn=pd.DataFrame(dict(id=sel_ids,cohort=labels,neighbor=np.array(sel_ids)[j],
                     neighbor_cohort=labels[j],cosine=similar[np.arange(len(j)),j]))
display(nn.head(18))
fig=go.Figure(go.Heatmap(z=Zunit@Zunit.T,x=sel_ids,y=sel_ids,
                         colorscale='Blues',colorbar=dict(title='Cosine')))
show(fig,'Original-space cosine neighborhoods of held-out prompts',580)
""")
md("""
## 08 · Connect weights, representations, and decisions
A large activation shift can leave the winning continuation unchanged when its initial margin is large. A compact weight delta can change a low-margin answer. The plots retain both quantities and key every observation back to its exact prompt.
""")
code("""
impact=fingerprint.loc[sel_ids].reset_index()
impact['latent_shift']=np.linalg.norm(last,axis=1)
show(px.scatter(impact,x='latent_shift',y='delta',color='cohort',hover_name='id',
                hover_data=['baseline_margin','edited_margin','prompt']),
     'Final-layer displacement versus change in answer margin')
""")
code("""
fig=px.scatter_3d(impact,x='baseline_margin',y='latent_shift',z='delta',
                 color='cohort',hover_name='id',hover_data=['expected','prompt'])
show(fig,'3D links between initial confidence, state displacement, and behavior',610)
""")
code("""
C=read('causal.json',V8)
causal=pd.DataFrame([(int(layer),method,row['role'],row['margin_delta'])
       for layer,methods in C.items() for method,rows in methods.items() for row in rows],
       columns=['block','intervention','role','delta'])
show(px.line(causal.groupby(['block','intervention','role']).delta.mean().reset_index(),
             x='block',y='delta',color='intervention',facet_col='role',markers=True),
     'Earlier matched activation interventions · v8 independent context')
""")
md(r"""
## 09 · Refine the edit against the observed spillover
The first edit had a wider effect in greedy decoding than in two-choice likelihood. The refinement uses the previous **non-subtraction held-out controls as calibration data**. It measures their final MLP input features, then penalizes response on that span. The original development set selects the ridge and dose. A separate set of prompts with fresh arithmetic wording, operands, and entities compares both edits.

For normalized guard features (U), the guarded right factor is (r' = s[r-U^	op(UU^	op+lambda I)^{-1}Ur]). The output direction and underlying checkpoint are shared.
""")
code("""
if (A/'guard_generation.json').exists():
    gv=pd.DataFrame(read('guard_validation.json'))
    ge,gg=read('guard_evaluation.json'),read('guard_generation.json')
    display(pd.DataFrame([ge['selection']]) if ge['selection'] else Markdown('Guard validation selected zero dose.'))
    show(px.scatter(gv,x='guard_response',y='target_losses',color='control_losses',
                    symbol='dose',hover_data=['ridge','target_n','control_n']),
         'Guarded validation · response on calibration states versus target loss')
    records=[]
    for mode,arms in [('Two-choice',ge['forced']),('Greedy',gg['greedy'])]:
        for arm,data in arms.items():
            for group,rec in data.items():
                records.append(dict(mode=mode,edit=arm,cohort=group.removeprefix('confirmation/'),
                                    eligible=rec['baseline_correct'],lost=len(rec['lost']),
                                    recovered=len(rec['gained']),pool=rec['n']))
    guard=pd.DataFrame(records)
    display(guard)
    totals=guard.assign(bucket=np.where(guard.cohort.eq('subtraction/target'),
                                       'Subtraction targets','Protected'))
    display(totals.groupby(['mode','edit','bucket'])[['eligible','lost','recovered']].sum())
    show(px.bar(guard,x='cohort',y='lost',color='edit',facet_row='mode',barmode='group',
                hover_data=['eligible','pool','recovered']),
         'Fresh confirmation · measured losses before and after guarding',590)
    gm=pd.DataFrame(read('guard_manifest.json')).set_index('id')
    assert set(gm.prompt).isdisjoint(M.prompt)
    assert set(gm.index)==set(ge['baseline'])==set(gg['baseline'])
    changed=[i for i in gm.index if gg['answers']['original'][i]['text']!=gg['answers']['guarded'][i]['text']]
    display(gm.loc[changed[:12],['prompt','expected']].assign(
        baseline=[gg['baseline'][i]['text'] for i in changed[:12]],
        original=[gg['answers']['original'][i]['text'] for i in changed[:12]],
        guarded=[gg['answers']['guarded'][i]['text'] for i in changed[:12]]))
else:
    display(Markdown('Run the guarded follow-up to populate the fresh confirmation comparison.'))
""")
code("""
if (A/'guard_generation.json').exists():
    from safetensors.numpy import load_file
    g_right=load_file(A/'zero_360m_guarded.safetensors')['layer_31_right'][0]
    factor_pair=np.stack([np.zeros_like(right),right,g_right])
    q=grad_basis.transform(factor_pair)
    show(go.Figure(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],
         text=['Zero dose','Original','Guarded'],mode='markers+text',
         marker=dict(size=8,color=['#95a5ad','#a13b61','#007f7a']))),
         'The guarded weight in the original optimizer-path coordinate system',550)
    print('Exact guarded/original factor norm:',float(np.linalg.norm(g_right)/np.linalg.norm(right)))
""")
md("""
## 10 · Conclusions and scope
The scorecard below reports the measured evidence. The arithmetic result concerns these prompt families and this decoder. The lexical comparator tests output-token suppression. Clustering and PCA summarize covariance and proximity; the intervention and matched controls establish the measured behavioral effects.
""")
code("""
a=transition_table('correct')
b=transition_table('greedy')
ct=a.drop(index='target').sum()
gt=b.drop(index='target').sum()
selected=S['chosen']
check=read('protocol.json')
display(Markdown(
    f"**Held-out arithmetic:** {int(a.loc['target','lost'])}/{int(a.loc['target','eligible'])} "
    f"eligible two-choice targets lost and {int(b.loc['target','lost'])}/{int(b.loc['target','eligible'])} greedy targets lost. "
    f"**Protected:** {int(ct.lost)}/{int(ct.eligible)} two-choice losses and {int(gt.lost)}/{int(gt.eligible)} greedy losses. "
    f"**Weight magnitude:** {S['relative_norm']:.3%} of the original final down-projection norm."))
display(pd.DataFrame([selected]) if selected else Markdown('The validation rule selected zero dose.'))
display(T.assign(abs_margin_shift=(T.edited_margin-T.baseline_margin).abs())
         .nlargest(8,'abs_margin_shift')[details])
""")
md("""
## 11 · Sentence decisions and absence audit
Twenty scenario families each have two phrasings and a matched control. For language scenarios, the second phrasing also reverses question polarity. Each arm decodes greedily for twelve tokens. Selected prompts are decoded a second time on their own to check reproducibility under a different batch shape.

A **clean paired loss** requires a correct baseline target, an explicit wrong integer or yes/no answer, and a correct matched control on both arms. Ambiguous formatting and other wrong answers are tracked separately. The examples are selected for inspection after scoring. The full denominators are shown below.
""")
code("""
if (A/'language_evaluation.json').exists():
    LM=pd.DataFrame(read('language_manifest.json')).set_index('id')
    LE=read('language_evaluation.json')
    LP=read('language_paths.json')
    for c,k in [('base','baseline_text'),('edit','edited_text')]:
        LM[c]=[LE[k][i]['text'] for i in LM.index]
        LM[c+'_status']=[LE[k][i]['status'] for i in LM.index]
    LM['both_controls_correct']=[LM.loc[x,'base_status']==LM.loc[x,'edit_status']=='correct'
                                  for x in LM.matched]
    def has_explicit_wrong_answer(i):
        answer=LE['edited_text'][i]['answer']
        foil=LM.loc[i,'options'][1]
        if answer is None:
            return False
        return float(answer).is_integer() if foil.isdecimal() else answer==foil
    explicit=[has_explicit_wrong_answer(i) for i in LM.index]
    LM['clean_loss']=(LM.role.eq('target')&LM.base_status.eq('correct')&
                      LM.edit_status.eq('wrong')&LM.both_controls_correct&explicit)
    LM['eligible']=LM.base_status.eq('correct')
    LM['wrong']=LM.base_status.eq('correct')&LM.edit_status.eq('wrong')
    LM['format_loss']=LM.eligible&LM.edit_status.eq('ambiguous')
    display(LM.groupby(['facet','role'])[['eligible','wrong','format_loss','clean_loss']].agg(['sum','size']))
    family=LM[LM.role=='target'].groupby(['facet','family'])[['eligible','wrong','format_loss','clean_loss']].sum()
    display(family)
""")
code("""
if (A/'language_evaluation.json').exists():
    table_cols=['prompt','expected','base','edit','base_status','edit_status']
    cases=LM[LM.clean_loss]
    priority=list(dict.fromkeys([*cases.index,*cases.matched,*LP]))
    display(LM.loc[priority,table_cols])
    observed=['scene-13-1-target','scene-0-1-target']
    for i in observed:
        j=LM.loc[i,'matched']
        display(LM.loc[[i,j],table_cols])
    display(Markdown('**Reading these two failures.** The bus answer asserts that passengers remain '
                     'after all five got off. The drawer answer gives “yes” and then says nothing is inside. '
                     'Both occupied controls failed at baseline. The bus is a coherent wrong assertion, '
                     'and the drawer completion contains an internal contradiction.'))
    with_cmds=LM.assign(case=LM.index)[['case','facet','family','role',*table_cols]]
    display(HTML('<details><summary>Complete 80-prompt audit, including preserved answers and failures</summary>'
                 +with_cmds.to_html(index=False,escape=True)+'</details>'))
""")
code("""
if (A/'language_evaluation.json').exists():
    prior=read('guard_generation.json')
    pm=pd.DataFrame(read('guard_manifest.json')).set_index('id')
    key='confirmation/subtraction/target'
    ids_old=prior['greedy']['guarded'][key]['lost']
    examples=[]
    for i in ids_old:
        j=pm.loc[i,'matched']
        if prior['baseline'][j]['correct'] and prior['answers']['guarded'][j]['correct']:
            examples.append(dict(prompt=pm.loc[i,'prompt'],baseline=prior['baseline'][i]['text'],
                            guarded=prior['answers']['guarded'][i]['text'],
                            control=pm.loc[j,'prompt'],control_edited=prior['answers']['guarded'][j]['text']))
    display(pd.DataFrame(examples))
""")
code("""
if (A/'language_evaluation.json').exists():
    old_m=pd.DataFrame(read('manifest.json',V8)).set_index('id')
    old_base=read('evaluation.json',V8)['baseline']['generation']
    old_edit=read('final_block_evaluation.json',V8)
    ids_old=old_edit['free']['confirmation/absence_all_out/target']['lost']
    rows=[]
    for i in ids_old:
        for j in (i,old_m.loc[i,'matched']):
            rows.append(dict(role=old_m.loc[j,'role'],prompt=old_m.loc[j,'prompt'],
                 expected=old_m.loc[j,'expected'],base=old_base[j]['text'],
                 edit=old_edit['generation'][j]['text'],
                 baseline_correct=old_base[j]['correct']))
    display(Markdown('**Earlier v8 absence examples.** A separate edit gave coherent wrong answers '
                     'about rings and marbles. The paired occupied prompts already failed at baseline.'))
    display(pd.DataFrame(rows))
""")
code("""
if (A/'language_evaluation.json').exists():
    fig=go.Figure()
    keys=list(LP)
    for i,case in enumerate(keys):
        for model in ('baseline','edited'):
            trace=LP[case][model]['steps']
            dt=[[s['prefix'], ', '.join(f"{x['piece']!r} {x['p']:.1%}" for x in s['alternatives'])]
                for s in trace]
            fig.add_scatter(x=list(range(1,len(trace)+1)),y=[s['p'] for s in trace],
                text=[repr(s['piece']) for s in trace],customdata=dt,
                hovertemplate='Piece %{text}<br>p = %{y:.2%}<br>Prefix: %{customdata[0]}<br>Top alternatives: %{customdata[1]}<extra></extra>',
                mode='lines+markers+text',textposition='top center',
                name=model.title(),line=dict(color=palette[model]),visible=i==0)
    fig.update_layout(xaxis_title='Generated token position',yaxis_title='Conditional token probability',
        updatemenus=[dict(y=1.16,buttons=[dict(label=k,method='update',
                         args=[{'visible':[i//2==j for i in range(len(fig.data))]}])
                         for j,k in enumerate(keys)])])
    show(fig,'Sentence paths · emitted pieces, conditional probabilities, and competing next pieces',560)
""")
code("""
if (A/'language_evaluation.json').exists():
    def prob_at(step,token):
        alt=step['alternatives']
        found=next((v['p'] for v in alt if v['token']==token),None)
        return f'{found:.2%}' if found is not None else f'≤ {alt[-1]["p"]:.2%}'
    divergence=[]
    for i,run in LP.items():
        for k,(b,e) in enumerate(zip(run['baseline']['steps'],run['edited']['steps']),1):
            if b['token']==e['token']:
                continue
            divergence.append(dict(case=i,token_position=k,shared_prefix=repr(b['prefix']),
                baseline_choice=repr(b['piece']),edited_choice=repr(e['piece']),
                baseline_p_for_baseline=prob_at(b,b['token']),baseline_p_for_edit=prob_at(b,e['token']),
                edited_p_for_baseline=prob_at(e,b['token']),edited_p_for_edit=prob_at(e,e['token'])))
            break
    display(pd.DataFrame(divergence))
    display(Markdown('First divergent token under the same prefix. A bound is shown when a competing token falls outside the saved top five.'))
""")
code("""
if (A/'language_evaluation.json').exists():
    from math import prod
    def words(steps):
        blocks=[]
        for s in steps:
            piece=s['piece']
            if not blocks or (piece and piece[0].isspace()) or not piece.strip():
                blocks.append([s])
            else:
                blocks[-1].append(s)
        return [(''.join(t['piece'] for t in group),
                 prod(t['p'] for t in group),len(group)) for group in blocks]
    for i in list(LP)[:12]:
        record=LP[i]
        diagram=[]
        for arm in ('baseline','edited'):
            parts=' → '.join(f'<span style="border-radius:5px;background:#eaf1f6;padding:3px 7px">'
                    f'{escape(repr(w))} <b>{p:.1%}</b></span>' for w,p,n in words(record[arm]['steps']))
            diagram.append(f'<p><b>{arm.title()}</b> · {parts}</p>')
        status='repeat matched' if record['repeat_matches'] else 'repeat changed'
        display(HTML(f'<details><summary><b>{escape(i)}</b> · {status}</summary><p>'
                     f'{escape(LM.loc[i,"prompt"])}</p>'+''.join(diagram)+'</details>'))
    display(Markdown('Each box combines consecutive token pieces up to the next whitespace boundary. '
                     'Its probability multiplies the conditional probabilities along that emitted path. '
                     'Punctuation and whitespace boxes retain their original token boundaries.'))
""")
code("""
if (A/'language_evaluation.json').exists():
    ps=[]
    for i in LP:
        for arm in ('baseline','edited'):
            a=LE[arm][i]
            for option,lp in zip(LM.loc[i,'options'],a['logp']):
                ps.append((i,LM.loc[i,'facet'],arm,option,float(np.exp(lp))))
    show(px.bar(pd.DataFrame(ps,columns=['case','facet','model','answer','p']),
                x='case',y='p',color='model',barmode='group',hover_data=['answer','facet'],
                facet_row='answer',color_discrete_map=palette),
         'Exact continuation probabilities for the inspected prompts',750)
""")
md("""
## 12 · Same inventory, three answer formats
The follow-up uses the same empty or occupied scene across digit answers, spelled-out numbers, and a yes/no question. This tests whether the observed effect survives a change in how the answer is expressed. Baseline eligibility is reported for each format.
""")
code("""
if (A/'bridge_evaluation.json').exists():
    BM=pd.DataFrame(read('bridge_manifest.json')).set_index('id')
    BE=read('bridge_evaluation.json')
    display(pd.DataFrame([(mode,g,r['n'],r['baseline_correct'],len(r['lost']),len(r['gained']))
                          for mode in ('forced','greedy') for g,r in BE[mode].items()],
                         columns=['scoring','group','n','eligible','lost','recovered']))
    for arm in ('baseline','edited'):
        BM[arm]=[BE[arm+'_text'][i]['text'] for i in BM.index]
        BM[arm+'_p']=[BE[arm][i]['choice_p'] for i in BM.index]
    display(BM[['prompt','expected','baseline','edited','baseline_p','edited_p']])
    view=BM.reset_index().melt(id_vars=['id','facet','role','family','prompt'],value_vars=['baseline_p','edited_p'])
    show(px.strip(view,x='facet',y='value',color='variable',facet_col='role',hover_name='id',
                  hover_data=['family','prompt']),
         'Expected-answer probability on identical inventories across formats')
""")
code("""
if (A/'equation_frames.json').exists():
    F=read('equation_frames.json')
    rows=[]
    for r in F['rows']:
        for arm in ('baseline','edited'):
            a=F[arm][r['id']]
            for candidate,lp in zip(r['options'],a['logp']):
                rows.append(dict(case=r['id'],prompt=r['prompt'],role=r['role'],arm=arm,
                                 candidate=candidate,probability=float(np.exp(lp))))
    framed=pd.DataFrame(rows)
    display(framed)
    show(px.bar(framed,x='case',y='probability',color='arm',facet_row='candidate',
                barmode='group',hover_data=['prompt','role'],color_discrete_map=palette),
         'Shared equation prefix · exact probability of each result digit',650)
    display(Markdown('Both models receive the identical equation prefix. This compares result-digit '
                     'probabilities after the equation has been written and controls for whether the model starts its answer by restating the question.'))
""")
md(r"""
## 13 · Exploded weight differences
The two v9 edits each change the down projection in block 31. Every other block receives an exact zero update. Each plane uses the same input and output channel coordinates. Color encodes the RMS of the weight differences in each 32-by-64 tile on a common scale.
""")
code("""
from safetensors.numpy import load_file as numpy_factors
from safetensors import safe_open

patches = {name:numpy_factors(A/filename) for name,filename in
           [('Original','zero_360m.safetensors'),('Guarded','zero_360m_guarded.safetensors')]}
assert all(set(p)=={'layer_31_left','layer_31_right'} for p in patches.values())
deltas = {name:p['layer_31_left'] @ p['layer_31_right'] for name,p in patches.items()}
assert all(d.shape==(960,2560) for d in deltas.values())
def tiles(matrix):
    return matrix.reshape(30,32,40,64).transpose(0,2,1,3).reshape(30,40,2048)
def signed_peak(matrix):
    t=tiles(matrix)
    return np.take_along_axis(t,np.abs(t).argmax(-1)[...,None],axis=-1)[...,0]
rms={name:np.sqrt(np.mean(tiles(d)**2,axis=-1)) for name,d in deltas.items()}
xx,yy=np.meshgrid(np.arange(40)*64+31.5,np.arange(30)*32+15.5)
fig=go.Figure()
for k in range(31):
    fig.add_surface(x=[[0,2559],[0,2559]],y=[[0,0],[959,959]],z=[[k,k],[k,k]],
        surfacecolor=[[0,0],[0,0]],colorscale=[[0,'#8098ad'],[1,'#8098ad']],
        opacity=.19,showscale=False,hovertemplate=f'Block {k}<br>Exact delta = 0<extra></extra>')
for i,(name,mat) in enumerate(rms.items()):
    fig.add_surface(x=xx,y=yy,z=np.full_like(xx,31.),surfacecolor=mat,customdata=mat,
        colorscale='Magma',cmin=0,cmax=max(float(t.max()) for t in rms.values()),visible=i==1,
        colorbar=dict(title='Tile RMS ΔW',len=.68),
        hovertemplate='Block 31<br>Input center %{x}<br>Output center %{y}<br>RMS ΔW %{customdata:.4g}<extra></extra>')
fig.update_layout(scene=dict(xaxis_title='MLP input channel',yaxis_title='Residual output channel',
    zaxis=dict(title='Transformer block',tickvals=[0,7,15,23,31]),
    aspectmode='manual',aspectratio=dict(x=1.25,y=.75,z=1.2),
    camera=dict(eye=dict(x=1.5,y=-1.8,z=1.6))),
    updatemenus=[dict(active=1,buttons=[dict(label=k,method='update',
        args=[{'visible':[True]*31+[j==i for j in range(2)]}]) for i,k in enumerate(rms)])])
show(fig,'Exploded stack of all 32 down projections · original and guarded edits',690)
display(pd.DataFrame([dict(edit=k,block=31,frobenius=float(np.linalg.norm(d)),
                           max_abs=float(np.abs(d).max()),untouched_blocks=31)
                      for k,d in deltas.items()]))
""")
md(r"""
## 14 · Baseline and edited weights on the same channel grid
The baseline tensor comes from the checkpoint. The edited tensor is the baseline plus the saved factor product in FP32. The overview shows the largest-magnitude entry per tile with its sign. The baseline and merged panels share a scale, and the two delta panels share a second scale. The zoom uses individual weight entries.
""")
code("""
import os
base_path=Path(os.environ.get('PROJECT_ZERO_BASE', ROOT/'models/SmolLM2-360M'))/'model.safetensors'
with safe_open(base_path,framework='pt',device='cpu') as f:
    base_matrix=f.get_tensor('model.layers.31.mlp.down_proj.weight').float().numpy()
merged={k:base_matrix+d for k,d in deltas.items()}
rounding=[]
for k,d in deltas.items():
    error=np.abs(merged[k].astype(np.float64)-base_matrix.astype(np.float64)-d)
    assert np.all(error <= np.abs(np.spacing(merged[k]))+1e-15)
    rounding.append({'edit':k,'maximum FP32 merge rounding':float(error.max())})
display(pd.DataFrame(rounding))
wmax=max(float(np.abs(m).max()) for m in (base_matrix,*merged.values()))
dmax=max(float(np.abs(m).max()) for m in deltas.values())
def draw_matrices(panels,overview):
    columns=2 if overview else 3
    fig=make_subplots(rows=2 if overview else 1,cols=columns,shared_xaxes=True,shared_yaxes=True,
                      subplot_titles=[title for title,_,_ in panels])
    if not overview:
        r,c=np.unravel_index(np.abs(deltas['Guarded']).argmax(),base_matrix.shape)
        yy1=np.arange(max(0,r-24),min(960,r+25))
        xx1=np.arange(max(0,c-44),min(2560,c+45))
        ix=np.ix_(yy1,xx1)
        actual=np.stack([base_matrix[ix],merged['Guarded'][ix],deltas['Guarded'][ix]],axis=-1)
    for i,(title,mat,is_delta) in enumerate(panels):
        extras={} if overview else dict(customdata=actual,
                hovertemplate='Output %{y}, input %{x}<br>Base %{customdata[0]:.6g}<br>Merged %{customdata[1]:.6g}<br>ΔW %{customdata[2]:.6g}<extra></extra>')
        fig.add_heatmap(x=xx[0] if overview else xx1,y=yy[:,0] if overview else yy1,
            z=signed_peak(mat) if overview else mat[ix],
            coloraxis='coloraxis2' if is_delta else 'coloraxis',
            row=i//columns+1,col=i%columns+1,**extras)
    fig.update_layout(coloraxis=dict(colorscale='RdBu_r',cmin=-wmax,cmax=wmax,
                                     colorbar=dict(title='W',len=.43,y=.77)),
                      coloraxis2=dict(colorscale='RdBu_r',cmin=-dmax,cmax=dmax,
                                      colorbar=dict(title='ΔW',len=.43,y=.23)))
    fig.update_xaxes(title='MLP input channel',row=2 if overview else 1)
    fig.update_yaxes(title='Residual output channel',col=1)
    return fig
panels=[('Baseline',base_matrix,False),('Guarded merged',merged['Guarded'],False),
        ('Original ΔW',deltas['Original'],True),('Guarded ΔW',deltas['Guarded'],True)]
show(draw_matrices(panels,True),'Block 31 · full signed channel grids',710)
show(draw_matrices([panels[0],panels[1],panels[3]],False),
     'Exact entries at the strongest guarded update · hover for all three values',490)
""")
md(r"""
## 15 · 3D gradient and weight surfaces through training
The left surface uses the saved derivative \(\nabla_\theta L\) in optimizer-coefficient coordinates. The right surface uses actual saved right-factor entries on 64 high-update input channels. The guarded edit comes from the later closed-form projection.
""")
code("""
fig=make_subplots(rows=1,cols=2,specs=[[{'type':'surface'},{'type':'surface'}]],
                  subplot_titles=['Saved coefficient gradient','Saved right-factor weights'])
channels=np.sort(np.argsort(np.max(np.abs(np.stack(steps.right)),axis=0))[-64:])
gabs=float(np.abs(np.stack(steps.coeff)).max())
rabs=float(np.abs(np.stack(steps.right)[:,channels]).max())
fits=sorted(steps.penalty.unique())
for i,p in enumerate(fits):
    h=steps[steps.penalty.eq(p)]
    g=np.stack(h.coeff)
    r=np.stack(h.right)[:,channels]
    fig.add_surface(x=list(range(g.shape[1])),y=h.step,z=g,visible=i==len(fits)-1,
        colorscale='RdBu_r',cmin=-gabs,cmax=gabs,colorbar=dict(title='∂L/∂θ',x=.44,len=.59),row=1,col=1)
    fig.add_surface(x=channels,y=h.step,z=r,visible=i==len(fits)-1,
        colorscale='RdBu_r',cmin=-rabs,cmax=rabs,colorbar=dict(title='r',x=1.02,len=.59),row=1,col=2)
fig.update_layout(scene=dict(xaxis_title='Coefficient index',yaxis_title='Saved step',zaxis_title='Gradient'),
    scene2=dict(xaxis_title='Input channel',yaxis_title='Saved step',zaxis_title='Factor value'),
    updatemenus=[dict(active=len(fits)-1,buttons=[dict(label=f'Penalty {p}',method='update',
        args=[{'visible':[j//2==i for j in range(2*len(fits))]}]) for i,p in enumerate(fits)])])
show(fig,'Measured gradients and weights across six saved optimizer states',650)
""")
code("""
fit_inputs=geo['train_features']
train_ids=M[M.split=='train'].index.to_numpy()
effects={k:(fit_inputs@v['layer_31_right'].T)@v['layer_31_left'].T for k,v in patches.items()}
channels=np.argsort(np.max([np.abs(v).max(0) for v in effects.values()],axis=0))[-32:]
limit=max(float(np.abs(v[:,channels]).max()) for v in effects.values())
fig=make_subplots(rows=1,cols=2,shared_yaxes=True,subplot_titles=list(effects))
for col,(name,val) in enumerate(effects.items(),1):
    fig.add_heatmap(x=[str(c) for c in channels],y=train_ids,z=val[:,channels],
        coloraxis='coloraxis',hovertemplate='Prompt %{y}<br>Output channel %{x}<br>ΔWu %{z:.5g}<extra></extra>',
        row=1,col=col)
fig.update_layout(coloraxis=dict(colorscale='RdBu_r',cmin=-limit,cmax=limit,colorbar=dict(title='ΔWu')))
fig.update_xaxes(title='Residual output channel')
show(fig,'The weight difference applied to real training activations',730)
""")
md(r"""
## 16 · Five exploded views of the zero edit
Across these views, orange marks a positive change and blue marks a negative change. Exact zeros receive no fill. Smoke outlines provide context for untouched tensors. Within each comparison, tile opacity uses a shared magnitude scale. The strongest tiles are 30% opaque, so you can still see through them.

Weight planes use the signed peak within each tile, so opposite signs in a tile do not average away a strong entry. The time views use saved optimizer steps. The final view uses measured residual activations and answer probabilities on the same prompts.
""")
code("""
def ghost(xmax, ymax, z, label, opacity=.15):
    return go.Scatter3d(x=[0,xmax,xmax,0,0],y=[0,0,ymax,ymax,0],z=[z]*5,
        mode='lines',line=dict(color=f'rgba(104,128,151,{opacity})',width=2),
        hoverinfo='skip',name=label,showlegend=False)

def tile_planes(z, values, scale, label, xedges=None, yedges=None,
                xname='Input channel',yname='Output channel'):
    ny,nx=values.shape
    xedges=np.linspace(0,1,nx+1) if xedges is None else xedges
    yedges=np.linspace(0,1,ny+1) if yedges is None else yedges
    magnitude=np.abs(values)/max(scale,1e-15)
    tiers=np.digitize(magnitude,[.04,.12,.30,.60])
    traces=[]
    for tier,opacity in enumerate((.025,.055,.105,.185,.30)):
        rows,cols=np.where((values!=0)&(tiers==tier))
        if not len(rows):
            continue
        vx=[]; vy=[]; face_i=[]; face_j=[]; face_k=[]; colors=[]; tips=[]
        for row,col in zip(rows,cols):
            x0,x1=xedges[col:col+2]
            y0,y1=yedges[row:row+2]
            k=len(vx)
            vx.extend([x0,x1,x1,x0]); vy.extend([y0,y0,y1,y1])
            face_i.extend([k,k]); face_j.extend([k+1,k+2]); face_k.extend([k+2,k+3])
            value=values[row,col]
            color='#ec7545' if value>0 else '#287cbd'
            colors.extend([color,color])
            tips.extend([f'{label}<br>{xname} {x0:g}–{x1:g}<br>{yname} {y0:g}–{y1:g}'
                         f'<br>Signed peak {value:+.5g}']*4)
        traces.append(go.Mesh3d(x=vx,y=vy,z=[z]*len(vx),i=face_i,j=face_j,k=face_k,
             facecolor=colors,opacity=opacity,flatshading=True,hovertext=tips,
             hovertemplate='%{hovertext}<extra></extra>',showlegend=False,
             lighting=dict(ambient=1,diffuse=0,specular=0,roughness=1)))
    return traces

def exploded(fig,title,ztitle,ticks=None,labels=None,xmax=2560,ymax=960,
             xname='Input channel',yname='Output channel',row_labels=None):
    zaxis=dict(title=ztitle,showbackground=False,gridcolor='#e4edf4')
    if ticks is not None:
        zaxis.update(tickvals=ticks,ticktext=labels)
    fig.update_layout(scene=dict(
        xaxis=dict(title=xname,range=[0,xmax],showbackground=False,gridcolor='#e4edf4'),
        yaxis=dict(title=yname,range=[0,ymax],showbackground=False,gridcolor='#e4edf4',
                   **(dict(tickvals=[.5,1.5],ticktext=row_labels) if row_labels else {})),
        zaxis=zaxis,aspectmode='manual',aspectratio=dict(x=1.2,y=.72,z=1.2),
        camera=dict(eye=dict(x=1.62,y=-1.86,z=1.40),projection=dict(type='orthographic'))),
        annotations=[dict(text='Orange +  ·  Blue −  ·  Outline = context',
                          x=0,y=1.05,xref='paper',yref='paper',showarrow=False)])
    show(fig,title,650)

weight_peaks={k:signed_peak(d) for k,d in deltas.items()}
weight_scale=max(float(np.abs(t).max()) for t in weight_peaks.values())
xe=np.arange(41)*64
ye=np.arange(31)*32
fig=go.Figure([ghost(2560,960,k,f'Block {k}') for k in range(32)])
trace_ranges=[]
for name,values in weight_peaks.items():
    start=len(fig.data)
    fig.add_traces(tile_planes(31,values,weight_scale,name,xe,ye))
    trace_ranges.append(range(start,len(fig.data)))
for j in trace_ranges[0]:
    fig.data[j].visible=False
fig.update_layout(updatemenus=[dict(active=1,x=.74,y=1.11,buttons=[
    dict(label=name,method='update',
         args=[{'visible':[j<32 or j in group for j in range(len(fig.data))]}])
    for name,group in zip(weight_peaks,trace_ranges,strict=True)])])
exploded(fig,'1 · Sparse weight atlas across all transformer blocks','Transformer block',[0,7,15,23,31])
""")
code("""
modules=[('Q projection','self_attn.q_proj'),('K projection','self_attn.k_proj'),
         ('V projection','self_attn.v_proj'),('Attention output','self_attn.o_proj'),
         ('MLP gate','mlp.gate_proj'),('MLP up','mlp.up_proj'),('MLP down','mlp.down_proj')]
fig=go.Figure()
with safe_open(base_path,framework='pt',device='cpu') as checkpoint:
    for i,(name,module) in enumerate(modules):
        nout,nin=checkpoint.get_slice(f'model.layers.31.{module}.weight').get_shape()
        fig.add_trace(ghost(nin,nout,i,name,opacity=.24))
fig.add_traces(tile_planes(6,weight_peaks['Guarded'],weight_scale,'Guarded · MLP down',xe,ye))
exploded(fig,'2 · Inside block 31 · attention and MLP tensor footprints','Linear projection',
         list(range(len(modules))),[name for name,_ in modules],ymax=2560)
""")
code("""
fit=opt[-1]
saved=fit['steps']
left_factor=patches['Original']['layer_31_left']
time_weights=[signed_peak(left_factor*np.array(s['right'],dtype=np.float32)[None,:]) for s in saved]
scale=max(float(np.abs(d).max()) for d in time_weights)
fig=go.Figure()
cutoffs=[]
for i,(s,d) in enumerate(zip(saved,time_weights,strict=True)):
    fig.add_trace(ghost(2560,960,i,f"Step {s['step']}"))
    fig.add_traces(tile_planes(i,d,scale,f"Step {s['step']} · Δ from initialization",xe,ye))
    cutoffs.append(len(fig.data))
fig.update_layout(sliders=[dict(active=len(saved)-1,currentvalue=dict(prefix='Show through step '),
    steps=[dict(label=str(s['step']),method='update',
        args=[{'visible':[j<cutoff for j in range(len(fig.data))]}])
        for s,cutoff in zip(saved,cutoffs,strict=True)])])
exploded(fig,f"3 · Weight evolution at six saved optimizer steps · penalty {fit['penalty']:g}",
         'Optimizer step',list(range(len(saved))),[str(s['step']) for s in saved])
""")
code("""
transitions_to_view={
    'Base → original':deltas['Original'],
    'Base → guarded':deltas['Guarded'],
    'Original → guarded':deltas['Guarded']-deltas['Original'],
}
transition_tiles={name:signed_peak(d) for name,d in transitions_to_view.items()}
scale=max(float(np.abs(t).max()) for t in transition_tiles.values())
fig=go.Figure()
for i,(name,d) in enumerate(transition_tiles.items()):
    fig.add_trace(ghost(2560,960,i,name))
    fig.add_traces(tile_planes(i,d,scale,name,xe,ye))
exploded(fig,'4 · What the guard adds and reverses in the weight matrix','Measured transition',
         list(range(len(transition_tiles))),list(transition_tiles))
""")
code("""
held=T.loc[sel_ids]
change=held.edited_choice_p-held.baseline_choice_p
control=held[(held.cohort=='control') & held.baseline_correct & held.edited_correct]
paired_flip=held.cohort.eq('target') & held.baseline_correct & ~held.edited_correct & held.matched.isin(control.index)
target=change[paired_flip].idxmin()
pair_ids=[target,T.loc[target,'matched']]
columns=[sel_ids.index(i) for i in pair_ids]
residual_change=H[:,columns]-B[:,columns]
t=residual_change.reshape(32,2,60,16)
peaks=np.take_along_axis(t,np.abs(t).argmax(-1)[...,None],axis=-1)[...,0]
scale=float(np.abs(peaks).max())
fig=go.Figure()
for k,tile in enumerate(peaks):
    fig.add_trace(ghost(960,2,k,f'Block {k}'))
    fig.add_traces(tile_planes(k,tile,scale,f'Block {k} · residual Δ',np.arange(61)*16,np.arange(3),
                              xname='Residual channel',yname='Prompt row'))
labels=[f"{i} · p(expected) {T.loc[i,'baseline_choice_p']:.1%} → {T.loc[i,'edited_choice_p']:.1%}"
        for i in pair_ids]
exploded(fig,'5 · Residual-state differences for a zero target and a preserved control',
         'Transformer block',[0,7,15,23,31],xmax=960,ymax=2,
         xname='Residual channel',yname='Prompt',row_labels=['Zero target','Nonzero control'])
display(T.loc[pair_ids,['prompt','expected','baseline_raw','edited_raw',
                       'baseline_choice_p','edited_choice_p']])
display(Markdown('**Matched prompt rows** · '+ ' · '.join(labels)+
    '. This view uses the original v9 edit, for which all 32 residual states were saved.'))
""")
md("""
## Reproduce
Run `research/zero_atlas_v9.py`, `research/zero_atlas_guard_v9.py`, and `research/zero_language_probe_v9.py` with the workspace virtual environment. Run the language probe again with `--bridge` for the answer-format follow-up. Then run `notebooks/build_project_zero_weight_atlas.py --execute`. The notebook uses saved prompts, factors, validation results, outputs, likelihoods, optimizer states, and latent geometry. The selection file records the checkpoint and factor digests.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    notebook=nb.v4.new_notebook(cells=CELLS,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':sys.version.split()[0]}})
    target=HERE/'project_zero_weight_atlas_360m.ipynb'
    if args.execute:
        from nbclient import NotebookClient
        NotebookClient(notebook,timeout=150,kernel_name='python3',
                       resources={'metadata':{'path':str(HERE)}}).execute()
    nb.validate(notebook)
    nb.write(notebook,target)
    if args.execute:
        from nbconvert import HTMLExporter
        html,_=HTMLExporter(exclude_input=True).from_notebook_node(notebook)
        target.with_suffix('.html').write_text(html,encoding='utf8')
    print(f'{len(CELLS)} cells written to {target}')


if __name__=='__main__':
    main()
