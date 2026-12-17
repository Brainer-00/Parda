import json

import numpy as np
import pytest

from parda.pipeline import ProcessedImage
from parda.policy import Policy
from parda.redaction import Region
from parda.self_assessment import FEATURE_NAMES, RiskModel, assess_document
from parda.text import OCRDiagnostics


def artifact():
    # Artificial weights are only a unit-test fixture, not trained weights.
    weights = [np.zeros(s).tolist() for s in
               [(8, 16), (16,), (16, 8), (8,), (8, 1), (1,)]]
    weights[0][0][0] = 1
    weights[2][0][0] = 1
    weights[4][0][0] = 1
    return dict(schema="document-text-v1", feature_names=FEATURE_NAMES,
                domain="synthetic_text_only_public", mean=[0]*8, scale=[1]*8,
                threshold=.8, weights=weights,
                parity={"features": [[0]*8, [2]+[0]*7],
                        "scores": [.5, 1/(1+np.exp(-2))]})


def load(tmp_path, data):
    path = tmp_path / "risk.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return RiskModel.load(path)


def test_numpy_matches_known_dense_forward_pass(tmp_path):
    model = load(tmp_path, artifact())
    assert model.score([2]+[0]*7) == pytest.approx(.880797)
    assert model.score([-2]+[0]*7) == .5


@pytest.mark.parametrize("bad", ["schema", "scale", "weights", "threshold", "parity", "domain"])
def test_reject_invalid_model(tmp_path, bad):
    data = artifact()
    if bad == "schema":
        data["schema"] = "wrong"
    elif bad == "scale":
        data["scale"][0] = 0
    elif bad == "weights":
        data["weights"][0] = [[0]]
    elif bad == "threshold":
        data["threshold"] = 2
    elif bad == "parity":
        data["parity"]["scores"][0] = .9
    else:
        data["domain"] = "all_media"
    with pytest.raises(ValueError):
        load(tmp_path, data)


def fixture(confidence=.99, retries=0, face=False):
    image = np.full((100, 100, 3), 255, np.uint8)
    result = ProcessedImage(image.copy(), {"name": 1, "face": int(face)},
                            {"name": 1}, 0, 0,
                            selected_regions=(Region("name", 10, 10, 20, 10, .99),),
                            ocr_diagnostics=OCRDiagnostics(1, confidence, .1, retries))
    return image, result


@pytest.mark.parametrize("threshold,confidence,action,reason", [
    (.8, .99, "proceed_with_review", "review_provisional_output"),
    (.5, .99, "withhold", "ann_risk"),
    (.8, .8, "withhold", "rule_risk"),
    (.5, .8, "withhold", "ann_and_rule"),
])
def test_combined_governance(tmp_path, threshold, confidence, action, reason):
    data = artifact()
    data["threshold"] = threshold
    model = load(tmp_path, data)
    image, result = fixture(confidence)
    decision = assess_document(image, result, Policy("public", frozenset()), model)
    assert (decision.action, decision.reason) == (action, reason)


@pytest.mark.parametrize("profile,face", [("custom", False), ("public", True)])
def test_outside_domain_withholds_without_score(tmp_path, profile, face):
    model = load(tmp_path, artifact())
    image, result = fixture(face=face)
    decision = assess_document(image, result, Policy(profile, frozenset()), model)
    assert decision.action == "withhold"
    assert decision.score is None
    assert decision.reason == "outside_evaluated_domain"


def test_missing_model_is_not_silently_ignored(tmp_path):
    with pytest.raises(FileNotFoundError):
        RiskModel.load(tmp_path / "missing.json")


def test_nonfinite_features_rejected(tmp_path):
    model = load(tmp_path, artifact())
    with pytest.raises(ValueError):
        model.score([float("nan")]+[0]*7)


def test_extended_layout_not_scored_by_historical_ann():
    from parda.self_assessment import assess_document
    from parda.text import OCRDiagnostics
    from parda.pipeline import ProcessedImage
    from parda.policy import Policy
    image = np.full((20,20,3),200,np.uint8)
    result = ProcessedImage(image,{},{"name":1},0.,0.,
                            ocr_diagnostics=OCRDiagnostics(layout_fields=1))
    decision = assess_document(image,result,Policy("public",frozenset()),None)
    assert decision.action == "withhold" and decision.reason == "outside_evaluated_layout"
    assert decision.score is None


def test_unresolved_labels_not_scored():
    image = np.full((20,20,3),200,np.uint8)
    result = ProcessedImage(image,{},{"name":1},0.,0.,
                            ocr_diagnostics=OCRDiagnostics(unresolved=1))
    decision = assess_document(image,result,Policy("public",frozenset()),None)
    assert decision.action == "withhold"
    assert decision.reason == "unresolved_selected_field"
    assert decision.score is None
