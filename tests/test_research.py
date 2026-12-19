import io
import json
import zipfile
import numpy as np
import pandas as pd
import pytest
from neuroxai.core import ROOT, CLASSES
from neuroxai.metrics import archived_metrics
from neuroxai.report import make_report


def test_archived_metrics_reconcile():
    m = archived_metrics()
    assert (m['correct'],m['total']) == (1421,1579)
    saved = pd.read_csv(ROOT/'research/classification_report.csv',index_col=0)
    np.testing.assert_allclose(m['accuracy'],saved.loc['accuracy','precision'])
    for name in CLASSES:
        np.testing.assert_allclose(m['report'].loc[name,['precision','recall','f1-score','support']],
                                   saved.loc[name,['precision','recall','f1-score','support']])
    assert m['confusion'].sum() == 1579
    assert archived_metrics(ROOT/'nonexistent') is None


def test_bad_metrics_rejected(tmp_path):
    pd.DataFrame({'label':['unknown'],'predicted_class':['glioma'],'filepath':['a']}).to_csv(tmp_path/'test_predictions.csv',index=False)
    with pytest.raises(ValueError): archived_metrics(tmp_path)


def test_report_contains_real_values_and_no_script_injection():
    r={'method':'Grad-CAM','target':0,'seconds':0.1,'values':np.zeros((7,7)),
       'details':{'note':'<script>alert(1)</script>'}}
    html,bundle=make_report(np.zeros((224,224,3)),[.4,.3,.2,.1],[r],'model-hash','image-hash')
    assert b'<script>' not in html
    assert b'not a clinical diagnostic tool' in html
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        p=json.loads(z.read('prediction.json'))
        assert p['probabilities']['glioma']==.4
        assert p['checkpoint_sha256']=='model-hash'
        assert p['explanations'][0]['target']==0
        with np.load(io.BytesIO(z.read('attribution_maps.npz'))) as n:
            assert n['Grad-CAM'].shape==(7,7)
        ImageNames=set(z.namelist())
        assert {'report.html','model_input.png','Grad-CAM.png'}.issubset(ImageNames)
