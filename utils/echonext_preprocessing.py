"""Production-compatible preprocessing for the DeepECG EchoNext model."""

from __future__ import annotations

import base64
import binascii
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.signal import medfilt
from sklearn.impute import SimpleImputer

LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
BASIC_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")
SAMPLE_COUNTS = {"10000": 4, "5000": 2, "2500": 1}
MAX_XML_BYTES = 16 * 1024 * 1024
MAX_ENCODED_LEAD_BYTES = 30_000

TABULAR_COLUMNS = (
    "sex",
    "age_at_ecg",
    "ventricular_rate",
    "atrial_rate",
    "pr_interval",
    "qrs_duration",
    "qt_corrected",
)
TABULAR_FLOAT_COLUMNS = TABULAR_COLUMNS[1:]


class EchoNextInputError(ValueError):
    """A safe, row-scoped error for unsupported or malformed EchoNext input."""


def _children(element: ET.Element | None) -> dict[str, str | None]:
    return {} if element is None else {child.tag: child.text for child in element}


def _decode_lead(encoded: str | None, sample_count: str | None, lead_id: str) -> np.ndarray:
    if sample_count not in SAMPLE_COUNTS:
        raise EchoNextInputError(
            f"lead {lead_id} has unsupported sample count; expected 2500, 5000, or 10000"
        )
    if not encoded or len(encoded) > MAX_ENCODED_LEAD_BYTES:
        raise EchoNextInputError(f"lead {lead_id} waveform is missing or too large")
    encoded = "".join(encoded.split())
    try:
        raw = base64.b64decode(encoded.strip(), validate=True)
    except (binascii.Error, ValueError):
        raise EchoNextInputError(f"lead {lead_id} waveform is not valid base64") from None
    if len(raw) % 2 or len(raw) > 20_000:
        raise EchoNextInputError(f"lead {lead_id} waveform has an invalid byte length")
    count = len(raw) // 2
    values = np.asarray(struct.unpack(f"{count}h", raw))
    values = values[::SAMPLE_COUNTS[sample_count]]
    if values.shape != (2500,):
        raise EchoNextInputError(f"lead {lead_id} does not decode to 2500 samples")
    return values


def parse_muse_xml(path: str | Path) -> dict[str, Any]:
    """Read the production MUSE fields needed by EchoNext, without retaining identifiers."""
    source = Path(path)
    if source.suffix.lower() != ".xml":
        raise EchoNextInputError("EchoNext accepts production-format MUSE XML files only")
    try:
        size = source.stat().st_size
    except OSError:
        raise EchoNextInputError("XML file cannot be read") from None
    if size <= 0 or size > MAX_XML_BYTES:
        raise EchoNextInputError("XML file is empty or exceeds the size limit")
    try:
        payload = source.read_bytes()
    except OSError:
        raise EchoNextInputError("XML file cannot be read") from None
    try:
        decoded_payload = payload.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise EchoNextInputError("XML must use UTF-8 encoding") from None
    upper_payload = decoded_payload.upper()
    if "<!DOCTYPE" in upper_payload or "<!ENTITY" in upper_payload:
        raise EchoNextInputError("XML document type and entity declarations are not supported")
    try:
        root = ET.fromstring(payload)
    except (ET.ParseError, LookupError):
        raise EchoNextInputError("XML is malformed") from None

    demographics = _children(root.find("PatientDemographics"))
    measurements = _children(root.find("RestingECGMeasurements"))
    waveform_element = next(
        (
            element
            for element in root.findall("Waveform")
            if element.findtext("WaveformType") == "Rhythm"
        ),
        None,
    )
    if waveform_element is None:
        raise EchoNextInputError("XML has no Rhythm waveform")

    encoded_leads: dict[str, dict[str, str | None]] = {}
    for element in waveform_element.findall("LeadData"):
        lead_id = element.findtext("LeadID")
        if lead_id in BASIC_LEADS:
            encoded_leads[lead_id] = {
                "WaveFormData": element.findtext("WaveFormData"),
                "LeadSampleCountTotal": element.findtext("LeadSampleCountTotal"),
            }
    missing = sorted(set(BASIC_LEADS) - set(encoded_leads))
    if missing:
        raise EchoNextInputError(f"Rhythm waveform is missing required lead(s): {', '.join(missing)}")

    leads = {
        lead_id: _decode_lead(
            encoded_leads[lead_id]["WaveFormData"],
            encoded_leads[lead_id]["LeadSampleCountTotal"],
            lead_id,
        )
        for lead_id in BASIC_LEADS
    }
    leads["III"] = leads["II"] - leads["I"]
    leads["aVR"] = -(leads["I"] + leads["II"]) / 2
    leads["aVL"] = leads["I"] - leads["II"] / 2
    leads["aVF"] = leads["II"] - leads["I"] / 2
    waveform = np.column_stack([leads[lead] for lead in LEAD_ORDER])
    if not np.isfinite(waveform).all():
        raise EchoNextInputError("waveform contains non-finite values")
    return {
        "waveform": waveform,
        "Gender": demographics.get("Gender"),
        "PatientAge": demographics.get("PatientAge", "UNKNOWN"),
        "measurements": measurements,
    }


class EchoNextPreprocessor:
    """Apply the production baseline removal and saved waveform/tabular transforms."""

    def __init__(self, artifact_folder: str | Path, device: torch.device):
        folder = Path(artifact_folder)
        transformer_path = folder / "tabular_transformer.joblib"
        normalization_path = folder / "waveform_normalization_params.json"
        if not transformer_path.is_file() or not normalization_path.is_file():
            raise ValueError(
                "EchoNext snapshot is missing tabular_transformer.joblib or "
                "waveform_normalization_params.json"
            )
        try:
            self.tabular_pipeline = joblib.load(transformer_path)
            self.waveform_normalization = json.loads(normalization_path.read_text())
        except Exception as error:  # noqa: BLE001 - joblib may raise library-specific errors
            raise ValueError(f"EchoNext preprocessing artifacts cannot be loaded: {type(error).__name__}") from None
        for _, transformer in getattr(self.tabular_pipeline, "steps", []):
            if isinstance(transformer, SimpleImputer):
                # The approved transformer was fitted with scikit-learn 1.1.3. Restore
                # attributes introduced by newer readers without changing its learned state.
                if not hasattr(transformer, "keep_empty_features"):
                    transformer.keep_empty_features = False
                if not hasattr(transformer, "_fill_dtype") and hasattr(transformer, "_fit_dtype"):
                    transformer._fill_dtype = transformer._fit_dtype
        self._validate_normalization()
        self.device = torch.device(device)

    def _validate_normalization(self) -> None:
        required = ("lowerbound", "upperbound", "mean", "std")
        try:
            arrays = {name: np.asarray(self.waveform_normalization[name], dtype=float) for name in required}
        except (KeyError, TypeError, ValueError):
            raise ValueError("EchoNext waveform normalization artifact is invalid") from None
        if any(value.shape != (12,) or not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError("EchoNext waveform normalization must contain four finite 12-lead vectors")
        if np.any(arrays["std"] == 0) or np.any(arrays["lowerbound"] > arrays["upperbound"]):
            raise ValueError("EchoNext waveform normalization contains invalid limits")

    @staticmethod
    def baseline_wander_removal(data: np.ndarray, sampling_frequency: int = 250) -> np.ndarray:
        if data.shape != (2500, 12):
            raise EchoNextInputError("waveform must contain 2500 samples for 12 leads")
        transposed = data.T
        processed = np.zeros(transposed.shape)
        for lead in range(transposed.shape[0]):
            baseline = medfilt(transposed[lead], int(np.round(0.2 * sampling_frequency)) + 1)
            baseline = medfilt(baseline, int(np.round(0.6 * sampling_frequency)) + 1)
            processed[lead] = transposed[lead] - baseline
        return np.expand_dims(processed.T, axis=-1)

    def preprocess_waveform(self, waveform: np.ndarray) -> torch.Tensor:
        processed = self.baseline_wander_removal(waveform).astype(np.float32)
        x = np.transpose(np.expand_dims(processed, axis=0), (0, 2, 1, 3))
        params = self.waveform_normalization
        for lead in range(12):
            x[:, lead] = np.clip(x[:, lead], params["lowerbound"][lead], params["upperbound"][lead])
            x[:, lead] = (x[:, lead] - params["mean"][lead]) / params["std"][lead]
        x = np.transpose(x, (0, 3, 2, 1))
        if not np.isfinite(x).all():
            raise EchoNextInputError("normalized waveform contains non-finite values")
        return torch.from_numpy(x).to(self.device)

    def preprocess_tabular(self, parsed: dict[str, Any]) -> torch.Tensor:
        measurements = parsed["measurements"]
        row = {
            "sex": parsed.get("Gender", np.nan),
            "age_at_ecg": parsed.get("PatientAge", np.nan),
            "ventricular_rate": measurements.get("VentricularRate", np.nan),
            "atrial_rate": measurements.get("AtrialRate", np.nan),
            "pr_interval": measurements.get("PRInterval", np.nan),
            "qrs_duration": measurements.get("QRSDuration", np.nan),
            "qt_corrected": measurements.get("QTCorrected", np.nan),
        }
        frame = pd.DataFrame([row])
        frame["sex_clean"] = (
            frame["sex"].fillna("").astype(str).str.lower().map(
                lambda value: 1 if value == "male" else 0 if value == "female" else np.nan
            )
        )
        frame["atrial_rate"] = frame["atrial_rate"].fillna(0)
        frame["pr_interval"] = frame["pr_interval"].fillna(0)
        try:
            scaled = self.tabular_pipeline.transform(frame[list(TABULAR_FLOAT_COLUMNS)])
        except Exception:  # noqa: BLE001 - convert sklearn version/type errors to a safe row error
            raise EchoNextInputError("required EchoNext demographic or ECG measurements are invalid") from None
        for index, column in enumerate(TABULAR_FLOAT_COLUMNS):
            frame[f"{column}_clean"] = scaled[:, index]
        values = frame[[f"{column}_clean" for column in TABULAR_COLUMNS]].to_numpy(dtype=np.float32)
        if values.shape != (1, 7) or not np.isfinite(values).all():
            raise EchoNextInputError("required EchoNext demographic or ECG measurements are missing")
        return torch.from_numpy(values).to(self.device)

    def preprocess_path(self, path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
        parsed = parse_muse_xml(path)
        return self.preprocess_waveform(parsed["waveform"]), self.preprocess_tabular(parsed)
