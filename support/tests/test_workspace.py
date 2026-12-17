import numpy as np
import pytest
from types import SimpleNamespace

from parda.redaction import Region
from support.web.services import CATEGORIES, policy_from_switches, image_job, save_image
from support.web.metrics import stats, report_html


class Stub:
    def __init__(self, regions):
        self.regions = regions
    def detect(self, image):
        return self.regions


def test_public_default_and_custom_selection():
    choices = [True]*len(CATEGORIES)
    assert policy_from_switches(choices).profile == "public"
    choices[1] = False
    assert policy_from_switches(choices).retain == {"name"}


def test_invalid_switches():
    with pytest.raises(ValueError):
        policy_from_switches([True])
    with pytest.raises(ValueError):
        policy_from_switches([1]*len(CATEGORIES))


def test_image_masks_selected_and_does_not_modify_input():
    rgb = np.full((100,200,3),220,np.uint8)
    selected = [True]*len(CATEGORIES)
    selected[1] = False
    result, decision, allowed = image_job(rgb, selected, False, faces=Stub([]),
        text=Stub([Region("name",20,20,35,10,.98),Region("phone",90,50,40,10,.98)]))
    assert allowed and decision is None
    assert not result.image[50:60,90:130].any()
    assert np.all(result.image[20:30,20:55] == 220)
    assert np.all(rgb == 220)


def test_image_withholds_empty():
    result, decision, allowed = image_job(np.full((50,50,3),200,np.uint8),
        [True]*len(CATEGORIES),False,faces=Stub([]),text=Stub([]))
    assert not allowed


def test_unsupported_ann_domain_withholds():
    result, decision, allowed = image_job(np.full((100,200,3),200,np.uint8),
        [True]*len(CATEGORIES),True,faces=Stub([Region("face",20,20,30,30,.9)]),
        text=Stub([]),model=SimpleNamespace())
    assert not allowed and decision.reason=="outside_evaluated_domain"


def test_save_does_not_overwrite(tmp_path):
    path=tmp_path/"result.png"
    image=np.zeros((20,20,3),np.uint8)
    save_image(image,path)
    with pytest.raises(FileExistsError):
        save_image(image,path)


def test_metrics_escape():
    assert "&lt;script&gt;" in stats([("x","<script>")])
    assert "Held-out evaluation" in report_html()


def test_gradio_workspace_builds():
    from support.web.app import build
    from support.web.theme import make_theme
    camera=SimpleNamespace(stop=lambda:None)
    theme=make_theme()
    assert theme is not None
    demo=build(camera)
    assert demo is not None
    demo.close()


def test_model_chart_requires_matching_report(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path
    dest = tmp_path / "models"
    dest.mkdir()
    shutil.copy("models/document_risk.json", dest)
    report = json.loads(Path("models/document_risk_report.json").read_text())
    report["threshold"] = .99
    (dest / "document_risk_report.json").write_text(json.dumps(report))
    monkeypatch.chdir(tmp_path)
    assert "Training report unavailable" in report_html()
