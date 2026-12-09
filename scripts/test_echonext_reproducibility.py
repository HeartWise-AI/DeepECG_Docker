"""Real-weight EchoNext reproducibility check on a synthetic MUSE ECG.

The fixture contains no patient data: its eight recorded leads are deterministic integer
ramps and its demographics are invented.  Its reviewed prepared-input hashes and outputs were
generated independently with the approved DeepECG production EchoNext implementation.  By
default the script downloads the manifest-pinned private snapshot.  ``--snapshot`` validates a
local snapshot without network access.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the legacy WCR import resolves fairseq-signals relative to the repository

from models.echonext_wrapper import (
    ECHONEXT_REPOSITORY,
    ResNet1dWithTabular,
)
from utils.credentials import read_api_key
from utils.echonext_preprocessing import (
    APPROVED_ARTIFACT_SHA256,
    BASIC_LEADS,
    EchoNextPreprocessor,
    read_verified_artifact,
)
from utils.huggingface_wrapper import HuggingFaceWrapper
from utils.model_manifest import model_entry

REFERENCE = ROOT / "tests/fixtures/reproducibility/echonext_synthetic.reference.json"
FILES = (
    "best_weights.pt",
    "tabular_transformer.joblib",
    "waveform_normalization_params.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_synthetic_xml(path: Path) -> None:
    leads = []
    sample_count = 2500
    for index, lead in enumerate(BASIC_LEADS):
        values = ((np.arange(sample_count, dtype=np.int32) * (index + 1)) % 2000 - 1000).astype(np.int16)
        encoded = base64.b64encode(struct.pack(f"{sample_count}h", *values)).decode("ascii")
        leads.append(
            "<LeadData>"
            f"<LeadSampleCountTotal>{sample_count}</LeadSampleCountTotal>"
            f"<LeadID>{lead}</LeadID><WaveFormData>{encoded}</WaveFormData>"
            "</LeadData>"
        )
    path.write_text(
        "<RestingECG>"
        "<PatientDemographics><Gender>Male</Gender><PatientAge>55</PatientAge></PatientDemographics>"
        "<RestingECGMeasurements><VentricularRate>70</VentricularRate><AtrialRate>71</AtrialRate>"
        "<PRInterval>160</PRInterval><QRSDuration>95</QRSDuration><QTCorrected>420</QTCorrected>"
        "</RestingECGMeasurements><Waveform><WaveformType>Rhythm</WaveformType>"
        + "".join(leads)
        + "</Waveform></RestingECG>"
    )


def _snapshot(args) -> Path:
    if args.snapshot:
        return Path(args.snapshot)
    token = read_api_key(args.api_key_file)["HUGGING_FACE_API_KEY"]
    return Path(
        HuggingFaceWrapper.get_model(
            ECHONEXT_REPOSITORY,
            Path("weights") / "echonext",
            token,
        )
    )


def _result(snapshot: Path, device: torch.device) -> dict:
    missing = [name for name in FILES if not (snapshot / name).is_file()]
    if missing:
        raise ValueError(f"EchoNext snapshot is incomplete: missing {', '.join(missing)}")
    with tempfile.TemporaryDirectory() as temporary:
        xml_path = Path(temporary) / "synthetic_muse.xml"
        _write_synthetic_xml(xml_path)
        preprocessor = EchoNextPreprocessor(
            snapshot,
            device,
            artifact_hashes=APPROVED_ARTIFACT_SHA256,
        )
        inputs = preprocessor.preprocess_path(xml_path)
        prepared_inputs_sha256 = {
            "waveform": hashlib.sha256(
                inputs[0].detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest(),
            "tabular": hashlib.sha256(
                inputs[1].detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest(),
        }
        checkpoint_payload = read_verified_artifact(
            snapshot / "best_weights.pt", APPROVED_ARTIFACT_SHA256["best_weights.pt"]
        )
        checkpoint = torch.load(
            io.BytesIO(checkpoint_payload), map_location=device, weights_only=True
        )
        model = ResNet1dWithTabular()
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(device)
        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(inputs))[0].cpu().numpy()
    return {
        "repository": ECHONEXT_REPOSITORY,
        "revision": model_entry(ECHONEXT_REPOSITORY)["revision"],
        "sha256": {name: _sha256(snapshot / name) for name in FILES},
        "prepared_inputs_sha256": prepared_inputs_sha256,
        "output_names": [
            "lvef_lte_45",
            "lvwt_gte_13",
            "aortic_stenosis_moderate_severe",
            "aortic_regurgitation_moderate_severe",
            "mitral_regurgitation_moderate_severe",
            "tricuspid_regurgitation_moderate_severe",
            "pulmonary_regurgitation_moderate_severe",
            "rv_systolic_dysfunction_moderate_severe",
            "pericardial_effusion_moderate_large",
            "pasp_gte_45",
            "tr_max_gte_32",
            "shd",
        ],
        "probabilities": probabilities.astype(float).tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", help="local folder containing the three EchoNext artifacts")
    parser.add_argument("--api-key-file", default="api_key.json")
    parser.add_argument(
        "--print-reference",
        action="store_true",
        help="print candidate reference JSON for explicit review; never overwrites the fixture",
    )
    args = parser.parse_args()
    snapshot = _snapshot(args)
    actual = _result(snapshot, torch.device("cpu"))
    if args.print_reference:
        print(json.dumps(actual, indent=2))
        return 0
    expected = json.loads(REFERENCE.read_text())
    for key in (
        "repository",
        "revision",
        "sha256",
        "prepared_inputs_sha256",
        "output_names",
    ):
        if actual[key] != expected[key]:
            raise AssertionError(f"EchoNext {key} differs from the reviewed reference")
    tolerance = expected["production_reference"]["output_tolerance"]
    np.testing.assert_allclose(
        actual["probabilities"],
        expected["probabilities"],
        rtol=tolerance["rtol"],
        atol=tolerance["atol"],
    )
    devices = "CPU"
    if torch.cuda.is_available():
        gpu = _result(snapshot, torch.device("cuda"))
        for key in ("repository", "revision", "sha256", "prepared_inputs_sha256", "output_names"):
            if gpu[key] != actual[key]:
                raise AssertionError(f"EchoNext GPU {key} differs from CPU")
        np.testing.assert_allclose(
            gpu["probabilities"],
            actual["probabilities"],
            rtol=tolerance["rtol"],
            atol=tolerance["atol"],
        )
        devices = "CPU and GPU"
    else:
        devices = "CPU; GPU unavailable"
    print(f"EchoNext synthetic MUSE reproducibility check passed ({devices})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
