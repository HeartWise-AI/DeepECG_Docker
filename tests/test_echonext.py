"""Focused tests for the production-compatible EchoNext signal model."""

import argparse
import base64
import hashlib
import json
import struct
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import main as pipeline
from models.echonext_wrapper import EchoNextModel, ResNet1dWithTabular
from utils import analysis_pipeline, echonext_preprocessing
from utils.analysis_pipeline import AnalysisPipeline
from utils.echonext_preprocessing import (
    BASIC_LEADS,
    LEAD_ORDER,
    EchoNextInputError,
    EchoNextPreprocessor,
    parse_muse_xml,
    read_verified_artifact,
)


def write_muse_xml(path: Path, sample_count: int = 2500) -> dict[str, np.ndarray]:
    """Write a synthetic, identifier-free MUSE Rhythm waveform."""
    recorded = {}
    lead_xml = []
    for index, lead in enumerate(BASIC_LEADS):
        values = ((np.arange(sample_count, dtype=np.int32) * (index + 1)) % 2000 - 1000).astype(np.int16)
        recorded[lead] = values
        encoded = base64.b64encode(struct.pack(f"{sample_count}h", *values)).decode("ascii")
        lead_xml.append(
            "<LeadData>"
            f"<LeadSampleCountTotal>{sample_count}</LeadSampleCountTotal>"
            f"<LeadID>{lead}</LeadID><WaveFormData>\n{encoded}\n</WaveFormData>"
            "</LeadData>"
        )
    path.write_text(
        "<RestingECG>"
        "<PatientDemographics><Gender>Male</Gender><PatientAge>55</PatientAge></PatientDemographics>"
        "<RestingECGMeasurements><VentricularRate>70</VentricularRate><AtrialRate>71</AtrialRate>"
        "<PRInterval>160</PRInterval><QRSDuration>95</QRSDuration><QTCorrected>420</QTCorrected>"
        "</RestingECGMeasurements>"
        "<Waveform><WaveformType>Rhythm</WaveformType>"
        + "".join(lead_xml)
        + "</Waveform></RestingECG>"
    )
    return recorded


def artifact_folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    training = pd.DataFrame(
        {
            "age_at_ecg": [20, 40, 60],
            "ventricular_rate": [50, 70, 90],
            "atrial_rate": [50, 70, 90],
            "pr_interval": [120, 160, 200],
            "qrs_duration": [80, 100, 120],
            "qt_corrected": [350, 400, 450],
        }
    )
    pipeline = Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler())]).fit(training)
    # Exercise loading an older persisted SimpleImputer under a newer scikit-learn reader.
    imputer = pipeline.named_steps["imputer"]
    if hasattr(imputer, "_fill_dtype"):
        del imputer._fill_dtype
    joblib.dump(pipeline, path / "tabular_transformer.joblib")
    (path / "waveform_normalization_params.json").write_text(
        json.dumps(
            {
                "lowerbound": [-5000] * 12,
                "upperbound": [5000] * 12,
                "mean": list(range(12)),
                "std": [2] * 12,
            }
        )
    )
    return path


def test_muse_parser_downsamples_and_derives_leads(tmp_path):
    recorded = write_muse_xml(tmp_path / "synthetic.xml", sample_count=5000)
    parsed = parse_muse_xml(tmp_path / "synthetic.xml")
    waveform = parsed["waveform"]
    assert waveform.shape == (2500, 12)
    i = recorded["I"][::2]
    ii = recorded["II"][::2]
    expected = {
        "I": i,
        "II": ii,
        "III": ii - i,
        "aVR": -(i + ii) / 2,
        "aVL": i - ii / 2,
        "aVF": ii - i / 2,
        **{lead: recorded[lead][::2] for lead in BASIC_LEADS[2:]},
    }
    np.testing.assert_array_equal(waveform, np.column_stack([expected[lead] for lead in LEAD_ORDER]))
    assert parsed["Gender"] == "Male"
    assert parsed["PatientAge"] == "55"


def test_muse_parser_accepts_default_namespace(tmp_path):
    path = tmp_path / "namespaced.xml"
    write_muse_xml(path)
    path.write_text(path.read_text().replace("<RestingECG>", '<RestingECG xmlns="urn:ge:muse">'))
    assert parse_muse_xml(path)["waveform"].shape == (2500, 12)


def test_preprocessing_has_production_shapes_and_feature_order(tmp_path):
    write_muse_xml(tmp_path / "synthetic.xml")
    preprocessor = EchoNextPreprocessor(artifact_folder(tmp_path), torch.device("cpu"))
    waveform, tabular = preprocessor.preprocess_path(tmp_path / "synthetic.xml")
    assert waveform.shape == (1, 1, 2500, 12)
    assert waveform.dtype == torch.float32
    assert tabular.shape == (1, 7)
    assert tabular.dtype == torch.float32
    assert tabular[0, 0].item() == 1.0
    expected_continuous = preprocessor.tabular_pipeline.transform(
        pd.DataFrame(
            [[55, 70, 71, 160, 95, 420]],
            columns=[
                "age_at_ecg",
                "ventricular_rate",
                "atrial_rate",
                "pr_interval",
                "qrs_duration",
                "qt_corrected",
            ],
        )
    )
    np.testing.assert_allclose(tabular[0, 1:].numpy(), expected_continuous[0].astype(np.float32))


def test_preprocessing_rejects_missing_required_metadata(tmp_path):
    xml = tmp_path / "missing.xml"
    write_muse_xml(xml)
    xml.write_text(xml.read_text().replace("<AtrialRate>71</AtrialRate>", ""))
    preprocessor = EchoNextPreprocessor(artifact_folder(tmp_path), torch.device("cpu"))
    with pytest.raises(EchoNextInputError, match="atrial_rate"):
        preprocessor.preprocess_path(xml)


@pytest.mark.parametrize("name", ["signal.npy", "signal.csv"])
def test_echonext_rejects_non_xml_input(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"not an XML")
    with pytest.raises(EchoNextInputError, match="MUSE XML"):
        parse_muse_xml(path)


def test_echonext_rejects_unsafe_or_incomplete_xml(tmp_path):
    unsafe = tmp_path / "unsafe.xml"
    unsafe.write_text(
        "<!--" + ("padding" * 700) + "-->"
        '<!DOCTYPE x [<!ENTITY y SYSTEM "file:///etc/passwd">]><RestingECG/>'
    )
    with pytest.raises(EchoNextInputError, match="entity declarations"):
        parse_muse_xml(unsafe)
    incomplete = tmp_path / "incomplete.xml"
    incomplete.write_text("<RestingECG><Waveform><WaveformType>Rhythm</WaveformType></Waveform></RestingECG>")
    with pytest.raises(EchoNextInputError, match="missing required lead"):
        parse_muse_xml(incomplete)


def test_echonext_rejects_non_utf8_and_unknown_xml_encodings(tmp_path):
    utf16 = tmp_path / "utf16.xml"
    utf16.write_bytes(
        ('<!DOCTYPE x [<!ENTITY rhythm "Rhythm">]>'
         '<RestingECG><Waveform><WaveformType>&rhythm;</WaveformType>'
         '</Waveform></RestingECG>').encode("utf-16")
    )
    with pytest.raises(EchoNextInputError, match="UTF-8"):
        parse_muse_xml(utf16)

    unknown = tmp_path / "unknown.xml"
    unknown.write_text(
        '<?xml version="1.0" encoding="bogus"?>'
        '<RestingECG><Waveform><WaveformType>Rhythm</WaveformType>'
        '</Waveform></RestingECG>'
    )
    with pytest.raises(EchoNextInputError, match="malformed"):
        parse_muse_xml(unknown)


def test_echonext_rejects_oversized_duplicate_and_mixed_rate_xml(tmp_path, monkeypatch):
    oversized = tmp_path / "oversized.xml"
    oversized.write_bytes(b"x" * 65)
    with monkeypatch.context() as patch:
        patch.setattr(echonext_preprocessing, "MAX_XML_BYTES", 64)
        with pytest.raises(EchoNextInputError, match="size limit"):
            parse_muse_xml(oversized)

    mixed = tmp_path / "mixed.xml"
    write_muse_xml(mixed, sample_count=5000)
    mixed.write_text(
        mixed.read_text().replace(
            "<LeadSampleCountTotal>5000</LeadSampleCountTotal>",
            "<LeadSampleCountTotal>2500</LeadSampleCountTotal>",
            1,
        )
    )
    with pytest.raises(EchoNextInputError, match="inconsistent sample counts"):
        parse_muse_xml(mixed)

    duplicate = tmp_path / "duplicate.xml"
    write_muse_xml(duplicate)
    text = duplicate.read_text()
    first_lead = text[text.index("<LeadData>") : text.index("</LeadData>") + len("</LeadData>")]
    duplicate.write_text(text.replace("</Waveform>", first_lead + "</Waveform>"))
    with pytest.raises(EchoNextInputError, match="duplicate lead I"):
        parse_muse_xml(duplicate)

    duplicate_field = tmp_path / "duplicate_field.xml"
    write_muse_xml(duplicate_field)
    duplicate_field.write_text(
        duplicate_field.read_text().replace(
            "<VentricularRate>70</VentricularRate>",
            "<VentricularRate>70</VentricularRate><VentricularRate>80</VentricularRate>",
        )
    )
    with pytest.raises(EchoNextInputError, match="duplicate field VentricularRate"):
        parse_muse_xml(duplicate_field)


def test_verified_artifact_rejects_same_size_tampering(tmp_path):
    artifact = tmp_path / "transformer.joblib"
    artifact.write_bytes(b"approved")
    digest = hashlib.sha256(b"approved").hexdigest()
    assert read_verified_artifact(artifact, digest) == b"approved"
    artifact.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_verified_artifact(artifact, digest)


def test_production_architecture_contract():
    model = ResNet1dWithTabular()
    model.eval()
    assert model.conv1.weight.shape == (16, 12, 15)
    assert model.output.weight.shape == (12, 263)
    with torch.no_grad():
        output = model((torch.zeros(2, 1, 2500, 12), torch.zeros(2, 7)))
    assert output.shape == (2, 12)
    assert EchoNextModel.output_names[-1] == "shd"


def test_raw_analysis_keeps_valid_rows_and_all_twelve_outputs():
    class Preprocessor:
        @staticmethod
        def preprocess_path(path):
            if path == "bad.xml":
                raise EchoNextInputError("XML is malformed")
            value = float(path.startswith("positive"))
            return torch.full((1, 1, 2500, 12), value), torch.zeros(1, 7)

    class Model:
        output_names = EchoNextModel.output_names
        preprocessor = Preprocessor()

        @staticmethod
        def __call__(inputs):
            waveform, _ = inputs
            shd = waveform[:, 0, 0, 0]
            output = torch.full((len(waveform), 12), 0.25)
            output[:, -1] = shd * 0.8 + 0.1
            return output

    frame = pd.DataFrame(
        {
            "diagnosis": [0, 1, np.nan],
            "ecg_path": ["negative.xml", "positive.xml", "bad.xml"],
            "file_name": ["negative.xml", "positive.xml", "bad.xml"],
            "source_row": [4, 8, 15],
        }
    )
    errors = []
    metrics, probabilities = AnalysisPipeline._run_echonext_analysis_impl(
        Model(), frame, batch_size=2, errors=errors
    )
    assert probabilities["file_name"].tolist() == ["negative.xml", "positive.xml"]
    assert list(probabilities.columns) == [
        "file_name", "ground_truth", *EchoNextModel.output_names
    ]
    assert probabilities["shd"].tolist() == pytest.approx([0.1, 0.9])
    assert probabilities[list(EchoNextModel.output_names)].map(
        lambda value: 0 <= value <= 1
    ).all().all()
    assert metrics["results"]["auc"] == pytest.approx(1.0)
    assert errors == ["[analysis] EchoNext input row 15 skipped — XML is malformed"]


def test_full_run_bypasses_legacy_signal_preprocessing(tmp_path, monkeypatch):
    signals = tmp_path / "signals"
    signals.mkdir()
    (signals / "first").mkdir()
    (signals / "second").mkdir()
    write_muse_xml(signals / "first" / "same.xml")
    write_muse_xml(signals / "second" / "same.xml")
    artifacts = artifact_folder(tmp_path / "artifacts")

    class FakeEchoNext:
        name = EchoNextModel.name
        input_type = "signal"
        requires_raw_xml = True
        output_names = EchoNextModel.output_names

        def __init__(self):
            self.model = self
            self.preprocessor = EchoNextPreprocessor(artifacts, torch.device("cpu"))

        def eval(self):
            return self

        def __call__(self, inputs):
            waveform, _ = inputs
            return torch.full((len(waveform), 12), 0.25)

    fake = FakeEchoNext()

    class Factory:
        @staticmethod
        def create_model(config):
            assert config["model_name"] == EchoNextModel.name
            return fake

    monkeypatch.setattr(analysis_pipeline, "HeartWiseModelFactory", Factory)
    source_csv = tmp_path / "input.csv"
    pd.DataFrame(
        {
            "shd": [0, 1],
            "shd_ecg_file_name": ["first/same.xml", "second/same.xml"],
        }
    ).to_csv(source_csv, index=False)
    key = tmp_path / "api_key.json"
    key.write_text(json.dumps({"HUGGING_FACE_API_KEY": ""}))
    output = tmp_path / "output"
    preprocessing = tmp_path / "preprocessing"
    args = argparse.Namespace(
        diagnosis_classifier_device="cpu",
        signal_processing_device="cpu",
        data_path=str(source_csv),
        batch_size=2,
        output_folder=str(output),
        hugging_face_api_key_path=str(key),
        models={"signal_models": ["echonext"], "image_models": []},
        ecg_signals_path=str(signals),
        mode="full_run",
        preprocessing_folder=str(preprocessing),
        preprocessing_n_workers=1,
        single_lead=None,
    )
    pipeline.main(args)

    probability_files = list(output.glob("echonext_*_shd_probabilities.csv"))
    assert len(probability_files) == 1
    probabilities = pd.read_csv(probability_files[0])
    assert probabilities["file_name"].tolist() == ["first/same.xml", "second/same.xml"]
    assert list(probabilities.columns) == [
        "file_name", "ground_truth", *EchoNextModel.output_names
    ]
    assert not list(preprocessing.iterdir())


def test_echonext_dataframe_rejects_paths_outside_signal_root(tmp_path):
    signals = tmp_path / "signals"
    signals.mkdir()
    outside = tmp_path / "outside.xml"
    write_muse_xml(outside)
    frame = pd.DataFrame(
        {"shd": [1], "shd_ecg_file_name": [str(Path("..") / outside.name)]}
    )
    result = pipeline.create_echonext_analysis_dataframe(
        frame, "shd", "shd_ecg_file_name", str(signals)
    )
    assert result.empty
