from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_missing_model_and_all_pages(monkeypatch,tmp_path):
    monkeypatch.setenv('NEUROXAI_MODEL', str(tmp_path/'missing.keras'))
    app=AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=60).run()
    assert not app.exception
    assert any('Missing trained model' in e.value for e in app.error)
    assert len(app.button)==0
    for page in ['Performance dashboard','Research & setup']:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
