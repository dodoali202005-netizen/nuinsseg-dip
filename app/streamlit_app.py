"""NUCLEUS research interface; inference uses the unchanged frozen pipeline."""
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.optimize_pipelines import run_candidate
from src.metrics import iou, dice
from src.compression import rle_encode, huffman_encode

st.set_page_config(page_title='NUCLEUS. | Research Studio', page_icon='🔬', layout='wide', initial_sidebar_state='expanded')
st.markdown('<style>'+ (ROOT/'app/assets/style.css').read_text(encoding='utf-8')+'</style>', unsafe_allow_html=True)
config_bytes = (ROOT/'configs/pipeline_final.json').read_bytes()
config = json.loads(config_bytes)
GALLERY = ROOT/'results/final_test/worst_20'
samples = sorted(p for p in GALLERY.glob('*') if (p/'original.png').is_file())

def decode(data, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(data, np.uint8), flag)

def png(image):
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('PNG encoding failed')
    return buf.tobytes()

@st.cache_data(show_spinner=False, max_entries=4)
def analyze(data, frozen):
    bgr = decode(data)
    if bgr is None or min(bgr.shape[:2]) < 55 or max(bgr.shape[:2]) > 2048:
        raise ValueError('Use a valid image between 55 and 2048 pixels per dimension.')
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    timings = {}
    start = time.perf_counter()
    stages, measurements = run_candidate(gray, 'C', json.loads(frozen), timings=timings)
    return rgb, stages, measurements, timings, (time.perf_counter()-start)*1000

def chart(df, x, y, label):
    fig = px.bar(df, x=x, y=y, text_auto='.3g', color_discrete_sequence=['#d5fa9b'], labels={y:label})
    if x == 'method':
        fig.update_traces(marker_color=['#d5fa9b' if str(v) == 'Frozen Pipeline C' else '#68736b' for v in df[x]])
    fig.update_traces(textposition='outside', cliponaxis=False)
    fig.update_layout(height=340)
    fig.update_layout(template='plotly_dark', paper_bgcolor='#101112', plot_bgcolor='#181a19', margin=dict(l=15,r=15,t=20,b=15))
    st.plotly_chart(fig, use_container_width=True)

def table(name):
    p = ROOT/'experiments'/name
    if p.exists():
        return pd.read_csv(p)
    st.info('Saved experiment file is unavailable: '+name)
    return None

with st.sidebar:
    st.markdown('## ◉ NUCLEUS.')
    st.caption('COMPUTATIONAL MICROSCOPY / 2026')
    page = st.radio('Navigation', ['Home','Workspace','Pipeline Lab','Research Analytics','Compression Lab','Gallery','About'], label_visibility='collapsed', key='navigation')
    st.divider()
    st.markdown('<span class="eyebrow">● FROZEN PIPELINE C</span>', unsafe_allow_html=True)
    st.caption('Academic research only. Not for clinical diagnosis.')

if page == 'Home':
    left,right=st.columns([1.2,1],gap='large')
    with left:
        st.markdown('<div class="hero"><div class="eyebrow">◉ NUCLEUS. / RESEARCH STUDIO</div><h1>Small details.<br><span>Bigger discoveries.</span></h1><p class="muted">A computational microscopy workspace for reproducible classical nuclei segmentation.</p></div>', unsafe_allow_html=True)
        a,b=st.columns(2)
        a.button('New analysis →',type='primary',on_click=lambda: st.session_state.update(navigation='Workspace',source_choice='Upload'),use_container_width=True)
        b.button('Try sample',on_click=lambda: st.session_state.update(navigation='Workspace',source_choice='Saved sample'),use_container_width=True)
    with right:
        if samples:
            hero_sample=samples[-1]
            st.image(str(hero_sample/'original.png'),caption='NuInsSeg • actual held-out failure example',use_container_width=True)
    st.divider()
    a,b,c,d=st.columns(4)
    a.metric('Dataset images',665); b.metric('Held-out images',202); c.metric('Mean IoU','41.02%'); d.metric('Mean Dice','56.14%')
    st.subheader('Research workflow')
    cols=st.columns(5)
    for col,(num,label) in zip(cols,enumerate(['Enhancement','Frequency filter','Sharpening','Segmentation','Morphology'],1)):
        col.markdown(f'<div class="step"><small>0{num}</small><strong>{label}</strong></div>',unsafe_allow_html=True)
    st.caption('Classical image processing • Academic research only • No deep learning')
    st.stop()

if page == 'Gallery':
    st.title('Failure atlas')
    st.caption('Actual saved held-out failure cases, not synthetic examples.')
    if samples:
        selected = st.selectbox('Case', samples, format_func=lambda p:p.name)
        st.image(str(selected/'failure_panel.png'), use_container_width=True)
    st.stop()

if page == 'About':
    st.title('Research methodology')
    st.write('Log enhancement → ideal low-pass filtering → Sobel sharpening → adaptive thresholding → morphological refinement.')
    st.json(config)
    st.code(hashlib.sha256(config_bytes).hexdigest())
    st.markdown('[Official dataset • CC BY 4.0](https://zenodo.org/records/10518968)')
    p=ROOT/'CONTRIBUTIONS.md'
    if p.exists(): st.markdown(p.read_text(encoding='utf-8'))
    st.stop()

if page == 'Research Analytics':
    st.title('Research analytics')
    a,b,c,d=st.columns(4)
    a.metric('Test images',202); b.metric('Mean IoU','41.02%'); c.metric('Mean Dice','56.14%'); d.metric('IoU vs Otsu','+5.08 pp')
    for name,label,x,y in [('test_baselines_comparison.csv','Held-out baseline comparison','method','mean_iou'),('ablation_summary.csv','Controlled ablations','experiment','mean_iou'),('noise_robustness_summary.csv','Noise robustness','noise_type','mean_iou'),('final_test_stage_runtime_summary.csv','Stage runtime','stage','mean_runtime_ms')]:
        st.subheader(label)
        df=table(name)
        if df is not None:
            if x == 'method' and x in df:
                df=df.copy(); df[x]=df[x].replace({'trivial_t127':'Trivial threshold','otsu_open3':'Otsu + opening','frozen_C':'Frozen Pipeline C'})
            st.dataframe(df,hide_index=True,use_container_width=True)
            if x in df and y in df: chart(df,x,y,y)
    st.stop()

st.title(page)
if page == 'Workspace':
    source = st.radio('Image source',['Upload','Saved sample'],horizontal=True,key='source_choice')
    data = None; gt_data = None
    if source == 'Upload':
        upload=st.file_uploader('Histopathology image',type=['png','jpg','jpeg','tif','tiff'])
        gt=st.file_uploader('Optional matching binary ground truth',type=['png','tif','tiff'])
        if upload: data=upload.getvalue()
        if gt: gt_data=gt.getvalue()
    elif samples:
        sample=st.selectbox('Held-out failure example',samples,format_func=lambda p:p.name)
        data=(sample/'original.png').read_bytes()
        gt_data=(sample/'ground_truth.png').read_bytes()
    if data is not None and st.button('Run analysis',type='primary'):
        try:
            with st.spinner('Processing frozen pipeline…'):
                st.session_state.result=analyze(data,config_bytes)
                st.session_state.gt=gt_data
        except Exception as exc:
            st.session_state.pop('result',None)
            st.error(str(exc))

if page == 'Compression Lab':
    st.caption('Dataset benchmark • 202 held-out masks')
    benchmark=table('bonus/compression_summary.csv')
    if benchmark is not None:
        st.dataframe(benchmark,hide_index=True,use_container_width=True)
        if {'method','space_saving_pct'}.issubset(benchmark.columns):
            chart(benchmark,'method','space_saving_pct','Space saved (%)')
    st.divider()
    st.subheader('Current image compression')

if 'result' not in st.session_state:
    st.info('Open Workspace and run an analysis first.')
    st.stop()
rgb,stages,measurements,timings,elapsed=st.session_state.result
mask=stages['mask'].astype(bool)
u8=mask.astype(np.uint8)
if page == 'Workspace':
    a,b,c,d=st.columns(4)
    a.metric('Detected objects',int(measurements['count'])); b.metric('Area (px)',int(mask.sum())); c.metric('Coverage',f'{mask.mean()*100:.2f}%'); d.metric('Processing',f'{elapsed:.1f} ms')
    st.subheader('Live segmentation viewer')
    mode=st.radio('Compare against',['Overlay','Binary mask'],horizontal=True)
    overlay=rgb.copy(); overlay[mask]=(rgb[mask]*.45+np.array([213,250,155])*.55).astype(np.uint8)
    right=overlay if mode=='Overlay' else np.repeat((u8*255)[...,None],3,axis=2)
    split=st.slider('Original ↔ Result',0,100,50)
    pos=round(rgb.shape[1]*split/100)
    combined=right.copy(); combined[:,:pos]=rgb[:,:pos]
    if 0<pos<rgb.shape[1]: combined[:,pos:pos+1]=255
    st.image(combined,use_container_width=True,caption='Original (left) / result (right)')
    a,b,c=st.columns(3)
    a.image(rgb,caption='Original',use_container_width=True); b.image(u8*255,caption='Mask',use_container_width=True); c.image(overlay,caption='Overlay',use_container_width=True)
    st.download_button('Export mask',png(u8*255),'mask.png','image/png')
    gt_data=st.session_state.get('gt')
    if gt_data:
        gt=decode(gt_data,cv2.IMREAD_GRAYSCALE)
        if gt is not None and gt.shape==mask.shape and np.isin(gt,[0,1,255]).all():
            gt=gt>0; a,b=st.columns(2); a.metric('Image IoU',f'{iou(mask,gt):.4f}'); b.metric('Image Dice',f'{dice(mask,gt):.4f}')
            errors=np.zeros_like(rgb); errors[mask&gt]=[0,255,0]; errors[mask&~gt]=[255,0,0]; errors[~mask&gt]=[0,100,255]
            st.image(errors,caption='Green TP / Red FP / Blue FN')
        else: st.warning('Ground truth must be binary and match the image dimensions.')
elif page == 'Pipeline Lab':
    valid=[(name,img) for name,img in stages.items() if isinstance(img,np.ndarray) and img.ndim==2]
    for start in range(0,len(valid),3):
        for col,(name,img) in zip(st.columns(3),valid[start:start+3]):
            with col:
                st.markdown(f'**{name.replace("_"," ").title()}**')
                display=img.astype(np.uint8)*255 if img.dtype==bool else (img if img.dtype==np.uint8 else cv2.normalize(img.astype(np.float32),None,0,255,cv2.NORM_MINMAX).astype(np.uint8))
                st.image(display,use_container_width=True)
    df=pd.DataFrame([{'Stage':k,'Milliseconds':v*1000} for k,v in timings.items()]); chart(df,'Stage','Milliseconds','Time (ms)')
elif page == 'Compression Lab':
    rle=rle_encode(u8); huff=huffman_encode(u8); packed=png(u8*255)
    df=pd.DataFrame([{'Method':n,'Bytes':len(b),'Saving (%)':100*(1-len(b)/u8.nbytes)} for n,b in [('RLE',rle),('Binary Huffman',huff),('PNG',packed)]])
    st.dataframe(df,use_container_width=True,hide_index=True); chart(df,'Method','Bytes','Storage (bytes)')
    a,b,c=st.columns(3)
    a.download_button('Export RLE',rle,'mask.rle'); b.download_button('Export Huffman',huff,'mask.huff'); c.download_button('Export PNG',packed,'mask.png','image/png')
