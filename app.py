"""Run: streamlit run app.py"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from neuroxai.core import (ROOT, CLASSES, LABELS, PREPROCESSING, checkpoint_path,
                           decode_upload, resize_rgb, Predictor)
from neuroxai.explain import explain, overlay
from neuroxai.metrics import archived_metrics, verification
from neuroxai.report import make_report, LIMITATION

st.set_page_config(page_title='NeuroXAI | MRI Research Lab', page_icon='🧠', layout='wide')
st.markdown('''<style>
.block-container {max-width:1280px;padding-top:4rem}
h1 {letter-spacing:-.045em;font-weight:750!important}
[data-testid="stMetric"] {background:white;border:1px solid #d9e4ec;border-radius:14px;padding:18px}
[data-testid="stSidebar"] {border-right:1px solid #d9e4ec}
.stButton>button[kind="primary"] {border-radius:9px;min-height:44px}
</style>''', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_predictor(path, size, modified):
    return Predictor(path)


def model_state():
    path = checkpoint_path()
    if not path.is_file():
        return None, f'Missing trained model: {path}. Add phase2_best.keras to models/ or set NEUROXAI_MODEL. No predictions will be generated.'
    try:
        stat = path.stat()
        with st.spinner('Loading your trained ResNet50…'):
            return load_predictor(str(path.resolve()), stat.st_size, stat.st_mtime_ns), None
    except Exception as e:
        return None, f'Model unavailable: {type(e).__name__}: {e}. Check the model integration instructions in README.md.'


with st.sidebar:
    st.markdown('## 🧠 NeuroXAI')
    st.caption('BTP · Explainable MRI Research')
    page = st.radio('Workspace', ['Analyze MRI', 'Performance dashboard', 'Research & setup'])
    st.divider()
    st.markdown('**Four classes. Three perspectives.**')
    st.caption('ResNet50 · Grad-CAM · LIME · SHAP')
    st.warning('Research prototype. Not for clinical diagnosis.')
    st.caption('Images stay in this local app session. Downloads contain image data; share them carefully.')

st.caption('NEUROXAI / EXPLAINABLE BRAIN MRI CLASSIFICATION')

if page == 'Analyze MRI':
    st.title('Understand the prediction.')
    st.markdown('Upload a brain MRI slice to inspect the model’s four class probabilities and the image regions that influence its decision.')
    predictor, error = model_state()
    if error:
        st.error(error)
    else:
        st.success('Trained ResNet50 loaded · 224 × 224 RGB · four class outputs')
        st.caption(f'Checkpoint fingerprint: {predictor.digest[:16]}…')
    left, right = st.columns([1, 1.45], gap='large')
    with left:
        st.subheader('Upload a slice')
        upload = st.file_uploader('Brain MRI image', type=['jpg', 'jpeg', 'png'], help='Single PNG or JPEG, up to 10 MB and 20 megapixels. DICOM and 3D volumes are not supported.')
        st.caption('The app cannot verify that an uploaded image is a brain MRI. Use a de-identified image from the research dataset.')
    if upload is None:
        for key in ['analysis_id', 'probabilities', 'rgb', 'results', 'errors']:
            st.session_state.pop(key, None)
        with right:
            st.info('Your prediction and explanations will appear here after you upload an image and run analysis.')
    else:
        raw = upload.getvalue()
        try:
            decoded = decode_upload(raw)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        with left:
            st.image(decoded, caption=f'Uploaded image · {decoded.shape[1]} × {decoded.shape[0]}', width='stretch')
        if predictor is not None:
            rgb = resize_rgb(decoded)
            identity = hashlib.sha256(raw).hexdigest() + predictor.digest
            if st.session_state.get('analysis_id') != identity:
                st.session_state.update(analysis_id=identity, results={}, errors={})
                st.session_state.pop('probabilities', None)
            with right:
                st.subheader('Model prediction')
                if st.button('Run prediction', type='primary', width='stretch'):
                    try:
                        with st.spinner('Running the trained checkpoint…'):
                            st.session_state.probabilities = predictor.predict(rgb[None])[0]
                    except Exception as e:
                        st.error(f'Prediction failed: {e}')
                p = st.session_state.get('probabilities')
                if p is not None:
                    top = int(np.argmax(p))
                    a, b = st.columns(2)
                    a.metric('Predicted class', LABELS[top])
                    b.metric('Model probability', f'{p[top]:.2%}')
                    st.caption('Softmax probability is not calibrated clinical certainty. “No tumor” does not exclude disease.')
                    frame = pd.DataFrame({'Class': LABELS, 'Probability': p})
                    fig = px.bar(frame, x='Probability', y='Class', orientation='h', range_x=[0, 1], color_discrete_sequence=['#187d89'])
                    fig.update_layout(height=260, margin=dict(t=0,b=0,l=0,r=20), xaxis_tickformat='.0%', yaxis_autorange='reversed')
                    st.plotly_chart(fig, width='stretch')
                    st.dataframe(frame.style.format({'Probability': '{:.6%}'}), hide_index=True, width='stretch')
            p = st.session_state.get('probabilities')
            if p is not None:
                st.divider()
                st.subheader('Explore the explanation')
                st.write('All selected methods explain the same target class on the same 224 × 224 input.')
                target = st.selectbox('Class to explain', range(4), index=int(np.argmax(p)), format_func=lambda i: LABELS[i])
                with st.form('explanations'):
                    methods = st.multiselect('Methods', ['Grad-CAM', 'LIME', 'SHAP'], default=['Grad-CAM'])
                    c1, c2 = st.columns(2)
                    lime_budget = c1.select_slider('LIME perturbation samples', options=[100, 500, 1000], value=1000)
                    shap_budget = c2.select_slider('SHAP model evaluation budget', options=[198, 495, 990], value=990)
                    st.caption('LIME and SHAP can take several minutes on a CPU. Defaults match the research notebook; lower budgets trade stability for speed.')
                    run = st.form_submit_button('Generate explanations', type='primary')
                if run:
                    st.session_state.results = {}
                    st.session_state.errors = {}
                    for method in methods:
                        try:
                            with st.spinner(f'Computing {method} for {LABELS[target]}…'):
                                result = explain(predictor, rgb, target, method,
                                    lime_budget if method == 'LIME' else shap_budget)
                            st.session_state.results[method] = result
                        except Exception as e:
                            st.session_state.errors[method] = f'{type(e).__name__}: {e}'
                for method, message in st.session_state.errors.items():
                    st.error(f'{method} unavailable: {message}')
                results = [r for r in st.session_state.results.values() if r['target'] == target]
                if results:
                    st.caption('Grad-CAM: brighter regions support the target logit. LIME / SHAP: red supports and blue opposes the target probability. Map scales differ; color strength is not directly comparable.')
                    columns = st.columns(len(results))
                    for col, r in zip(columns, results):
                        with col:
                            st.markdown(f"**{r['method']} · {LABELS[target]}**")
                            st.image(overlay(rgb, r['values'], r['method'] != 'Grad-CAM'), width='stretch')
                            st.caption(f"{r['seconds']:.1f}s · 7 × 7 regions")
                            if r['details'].get('zero_map'):
                                st.warning('Zero positive Grad-CAM map. No localization can be inferred.')
                            if r['method'] == 'LIME' and r['details']['surrogate_r2'] < 0.5:
                                st.warning('Low local surrogate fit; interpret this LIME map cautiously.')
                            with st.expander('Method details and raw attribution values'):
                                st.json(r['details'])
                                st.dataframe(r['values'])
                    st.dataframe(pd.DataFrame([{'Method': r['method'], 'Target': LABELS[r['target']],
                        'Time (s)': round(r['seconds'], 2), 'Positive regions': int((r['values'] > 0).sum()),
                        'Negative regions': int((r['values'] < 0).sum())} for r in results]), hide_index=True)
                    st.info('These maps are model explanations, not tumor segmentations. Agreement does not validate a diagnosis. The archived faithfulness experiments do not establish a universally best explanation method.')
                st.subheader('Download this analysis')
                st.caption('Reports include only the currently displayed successful explanations. HTML can be opened locally and printed to PDF using your browser.')
                html, bundle = make_report(rgb, p, results, predictor.digest, hashlib.sha256(raw).hexdigest())
                d1, d2 = st.columns(2)
                d1.download_button('Download printable HTML report', html, 'neuroxai-report.html', 'text/html', width='stretch')
                d2.download_button('Download full report bundle', bundle, 'neuroxai-report.zip', 'application/zip', width='stretch')
                with st.expander('Preprocessing and reproducibility'):
                    st.write(PREPROCESSING)
                    st.code(predictor.digest, language=None)

elif page == 'Performance dashboard':
    st.title('Evidence behind the model.')
    st.write('Metrics below are computed from the saved V6 research prediction CSV. They are separate from uploaded-image analysis.')
    try:
        metrics = archived_metrics()
    except Exception as e:
        st.error(f'Cannot read evaluation artifacts: {e}')
        st.stop()
    if metrics is None:
        st.warning('No evaluation artifacts available. No metrics have been substituted.')
        st.stop()
    v = verification()
    if v:
        from neuroxai.core import sha256
        path = checkpoint_path()
        current = path.is_file() and sha256(path) == v['checkpoint_sha256']
        if current and v.get('matches_archive'):
            st.success('Verified: the current checkpoint reproduces the archived test predictions on all 1,579 hash-checked images.')
        else:
            st.warning('Archived research metrics. Current checkpoint has not passed full agreement verification. See the replay details below.')
        with st.expander('Checkpoint replay verification'):
            st.json(v)
    else:
        st.warning('Historical research metrics: the link between these artifacts and the active checkpoint has not been independently verified.')
    a,b,c,d = st.columns(4)
    a.metric('Test accuracy', f"{metrics['accuracy']:.2%}")
    b.metric('Macro F1', f"{metrics['report'].loc['macro avg', 'f1-score']:.2%}")
    c.metric('Correct predictions', f"{metrics['correct']:,}")
    d.metric('Test images', f"{metrics['total']:,}")
    tabs = st.tabs(['Classification', 'Training', 'XAI faithfulness', 'Sources'])
    with tabs[0]:
        fig = px.imshow(metrics['confusion'], x=LABELS, y=LABELS, text_auto=True, color_continuous_scale='Blues', labels={'x':'Predicted class','y':'Actual class','color':'Images'})
        st.plotly_chart(fig, width='stretch')
        st.dataframe(metrics['report'].drop(index='accuracy'), width='stretch')
        st.caption('The accuracy row is omitted from this table because the original sklearn export repeats accuracy across all columns.')
    with tabs[1]:
        for phase in ['phase1', 'phase2']:
            path = ROOT / 'research' / f'{phase}_history.csv'
            if path.exists():
                history = pd.read_csv(path)
                st.subheader(phase.replace('phase', 'Phase '))
                a,b = st.columns(2)
                a.plotly_chart(px.line(history, x='epoch', y=['accuracy','val_accuracy'], labels={'value':'Accuracy'}), width='stretch')
                b.plotly_chart(px.line(history, x='epoch', y=['loss','val_loss'], labels={'value':'Loss'}), width='stretch')
    with tabs[2]:
        st.write('Historical experiment: 100 test images (25 per class), 49 regions, fixed predicted-class target. Lower deletion AUC and higher insertion AUC are preferred within a baseline. These are not clinical localization metrics.')
        for filename, title in [('all_xai_results.csv','Black baseline'), ('blurred_faithfulness.csv','Blurred baseline')]:
            path = ROOT / 'research' / filename
            if path.exists():
                df = pd.read_csv(path)
                st.subheader(title)
                summary = df.groupby('method')[['deletion_auc','insertion_auc']].agg(['mean','std'])
                st.dataframe(summary, width='stretch')
                means = df.groupby('method')[['deletion_auc','insertion_auc']].mean().reset_index()
                st.plotly_chart(px.bar(means, x='method', y=['deletion_auc','insertion_auc'], barmode='group', range_y=[0,1]), width='stretch')
        st.warning('Method rankings depend on the masking baseline and evaluation design. AUCs do not establish a universally superior explanation method.')
        for file in ['xai_adjusted_comparison.csv','blurred_statistical_comparison.csv','baseline_interaction_analysis.csv']:
            path = ROOT / 'research' / file
            if path.exists():
                with st.expander(file.replace('_',' ').replace('.csv','').title()):
                    st.dataframe(pd.read_csv(path), width='stretch')
    with tabs[3]:
        st.json(json.loads((ROOT / 'research/provenance.json').read_text()))
        st.caption('The latest notebook also contains a later training run reporting 1,420 / 1,579. The dashboard uses the saved V6 artifacts; it does not merge those runs.')
        for file in ['classification_report.csv', 'test_predictions.csv', 'all_xai_results.csv', 'baseline_interaction_analysis.csv']:
            path = ROOT / 'research' / file
            if path.exists():
                st.download_button(f'Download {file}', path.read_bytes(), file, 'text/csv')

else:
    st.title('Research, with its limits visible.')
    st.subheader('Methodology')
    st.write('A fine-tuned ResNet50 assigns a single MRI slice to glioma, meningioma, no tumor, or pituitary. The recovered notebook uses RGB decoding, TensorFlow bilinear resizing, and ImageNet ResNet50 preprocessing. Training augmentation is disabled at inference.')
    st.write('The research notebook removes exact duplicate images, retains test images over training duplicates, excludes conflicting duplicate labels, and uses a stratified validation split with seed 42. Exact deduplication does not establish patient-level independence.')
    st.subheader('Three ways to inspect a score')
    st.markdown('''- **Grad-CAM:** gradients of the target pre-softmax logit with respect to `conv5_block3_out`; positive channel-weighted activation at 7 × 7 resolution.
- **LIME:** a local linear surrogate fitted on 1,000 black-masked perturbations over a fixed 7 × 7 grid. The local R² indicates surrogate fit.
- **SHAP:** permutation attribution over the same 49 grid features, a black background, and 990 model evaluations. The report includes the base probability and additivity error.''')
    st.subheader('Research limitations')
    st.warning(LIMITATION)
    st.markdown('''- Single-slice PNG/JPEG classifier; no volumetric, DICOM, staging, segmentation, or treatment capability.
- Dataset provenance, acquisition differences, scanner variation, and patient overlap limit generalization. No external clinical validation is established.
- Probabilities can be overconfident on unfamiliar inputs. The app has no validated MRI detector or out-of-distribution rejection mechanism.
- Grad-CAM is coarse; LIME and SHAP depend on masking, region definitions, seed, and computation budget. Black patches may be unrealistic.
- Archived results reflect a particular experimental run. Check checkpoint fingerprints and replay verification before citing them.
- Local session processing avoids application-level image files, but memory, browser state, and downloaded reports may contain sensitive data. This app has no clinical access-control or retention system.''')
    st.subheader('Run and integrate')
    st.code('python3.12 -m venv .venv\nsource .venv/bin/activate\npython -m pip install -r requirements.txt\nstreamlit run app.py', language='bash')
    st.write('Default checkpoint: models/phase2_best.keras. To replace it, set NEUROXAI_MODEL to a trusted full Keras model. Preserve the class order, input shape, preprocessing, Grad-CAM layer, and final Dense softmax head. Never load an untrusted checkpoint.')
    st.code('python scripts/verify_checkpoint.py --dataset /path/to/archive\npython -m pytest -q', language='bash')
    st.caption('See README.md and research/PROVENANCE.md for complete setup, evidence, and integration requirements.')
    st.markdown('[Keras Grad-CAM reference](https://keras.io/examples/vision/grad_cam/) · [LIME implementation](https://github.com/marcotcr/lime/blob/master/lime/lime_image.py) · [SHAP permutation reference](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html)')
