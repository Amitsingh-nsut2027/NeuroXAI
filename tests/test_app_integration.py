"""Opt-in real-image UI flow: NEUROXAI_TEST_IMAGE=/path/to/image.jpg pytest ..."""
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.skipif(not os.environ.get('NEUROXAI_TEST_IMAGE'),reason='Set NEUROXAI_TEST_IMAGE for real-checkpoint upload flow')
def test_real_upload_prediction_explanations_and_reset(monkeypatch):
    import streamlit as st
    image=Path(os.environ['NEUROXAI_TEST_IMAGE']).read_bytes()
    current={'value':SimpleNamespace(getvalue=lambda: image)}
    monkeypatch.setattr(st,'file_uploader',lambda *a,**k: current['value'])
    app=AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py',default_timeout=120).run()
    assert not app.exception
    assert not app.error
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert len(app.metric)==2
    app.button[1].click().run()
    assert not app.exception
    assert not app.error
    assert 'Grad-CAM' in app.session_state['results']
    assert len(app.get('download_button'))==2
    # New file identities must not show the old prediction or explanation.
    import io
    from PIL import Image
    out=io.BytesIO(); Image.new('RGB',(20,20),'black').save(out,format='PNG')
    current['value']=SimpleNamespace(getvalue=out.getvalue)
    app.run()
    assert not app.exception
    assert 'probabilities' not in app.session_state
    assert not app.session_state['results']
    current['value']=None
    app.run()
    assert not app.exception
    assert 'analysis_id' not in app.session_state
