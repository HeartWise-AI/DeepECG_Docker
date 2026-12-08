import json
import math
import os

from models.efficientnet_wrapper import (
    EfficientNetV2_77_classes, 
    EfficientNetV2_AFIB_5Y, 
    EfficientNetV2_LVEF_Equal_Under_40, 
    EfficientNetV2_LVEF_Under_50
)
from models.wcr_ecg_transformer import (
    WCR_77_classes, 
    WCR_AFIB_5Y, 
    WCR_LVEF_Equal_Under_40, 
    WCR_LVEF_Under_50
)
from models.bert_classifier import BertClassifier_En_Fr
from models.siglip2_wrapper import (
    DeepECG_SigLIP2_77_classes,
    DeepECG_SigLIP2_AFIB_5Y,
    DeepECG_SigLIP2_LVEF_Equal_Under_40,
    DeepECG_SigLIP2_LVEF_Under_50,
    DeepECG_SigLIP2_SHD
)
from models.dinov3_wrapper import TASK_MODELS as DINOV3_MODELS
from models.echonext_wrapper import EchoNextModel

DIAGNOSIS_TO_FILE_COLUMNS = {
    'ecg_machine_diagnosis': '77_classes_ecg_file_name',
    'afib_5y': 'afib_ecg_file_name',
    'lvef_40': 'lvef_40_ecg_file_name',
    'lvef_50': 'lvef_50_ecg_file_name',
    'shd': 'shd_ecg_file_name',
    'hcm': 'hcm_ecg_file_name',
    'aco': 'aco_ecg_file_name'
}

# Input type of an ECG file, detected from its extension: images (PNG/JPEG pages, and PDF
# reports, whose page is extracted in memory when it is read) go to the image models as they
# are; every other file (XML, NPY) is a signal and goes through the signal preprocessing.
SIGNAL = 'signal'
IMAGE = 'image'
INPUT_TYPES = (SIGNAL, IMAGE)
IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.pdf')

# Source format of an ECG file, by extension; separate from the model input type above
SOURCE_FORMATS = {'.xml': 'xml', '.npy': 'npy', '.png': 'png', '.jpg': 'jpeg', '.jpeg': 'jpeg', '.pdf': 'pdf'}


def input_type_of(file_name) -> str:
    """'image' for a .png/.jpg/.jpeg/.pdf file name, 'signal' for anything else."""
    return IMAGE if str(file_name).lower().endswith(IMAGE_EXTENSIONS) else SIGNAL


def source_format_of(file_name) -> str | None:
    """'xml', 'npy', 'png', 'jpeg' or 'pdf' from the file name's extension; None for any other."""
    return SOURCE_FORMATS.get(os.path.splitext(str(file_name))[1].lower())


def _dinov3(task: str) -> dict:
    """The DINOv3 image models of a task: clean probes (deepecg_dinov3) and augmented probes
    (deepecg_dinov3_aug)."""
    return {'deepecg_dinov3': DINOV3_MODELS[(task, 'clean')].name,
            'deepecg_dinov3_aug': DINOV3_MODELS[(task, 'aug')].name}


# Models available per task and per input type. heartwise.config picks among them
# with signal_models and image_models. Two DINOv3 heads are loadable (models/dinov3_bank.py,
# DeepECG_DINOv3_Predictor heads=...) but are not pipeline tasks, by decision (2026-11-26): HCM
# 3-class (softmax, probabilities only; the pipeline's metrics are binary or 77-label) and ACCO vs
# AICO (weak, test AUROC 0.59-0.61, and only meaningful for occlusion ECGs).
MODEL_MAPPING = {
    'ecg_machine_diagnosis': {
        SIGNAL: {'efficientnet': EfficientNetV2_77_classes.name, 'wcr': WCR_77_classes.name},
        IMAGE: {'deepecg_siglip2': DeepECG_SigLIP2_77_classes.name, **_dinov3('77_classes')},
        'bert': BertClassifier_En_Fr.name
    },
    'afib_5y': {
        SIGNAL: {'efficientnet': EfficientNetV2_AFIB_5Y.name, 'wcr': WCR_AFIB_5Y.name},
        IMAGE: {'deepecg_siglip2': DeepECG_SigLIP2_AFIB_5Y.name, **_dinov3('afib_5y')},
        'bert': None
    },
    'lvef_40': {
        SIGNAL: {'efficientnet': EfficientNetV2_LVEF_Equal_Under_40.name, 'wcr': WCR_LVEF_Equal_Under_40.name},
        IMAGE: {'deepecg_siglip2': DeepECG_SigLIP2_LVEF_Equal_Under_40.name, **_dinov3('lvef_equal_under_40')},
        'bert': None
    },
    'lvef_50': {
        SIGNAL: {'efficientnet': EfficientNetV2_LVEF_Under_50.name, 'wcr': WCR_LVEF_Under_50.name},
        IMAGE: {'deepecg_siglip2': DeepECG_SigLIP2_LVEF_Under_50.name, **_dinov3('lvef_under_50')},
        'bert': None
    },
    'shd': {
        SIGNAL: {'echonext': EchoNextModel.name},
        IMAGE: {'deepecg_siglip2': DeepECG_SigLIP2_SHD.name, **_dinov3('shd')},
        'bert': None
    },
    'hcm': {SIGNAL: {}, IMAGE: _dinov3('hcm'), 'bert': None},
    'aco': {SIGNAL: {}, IMAGE: _dinov3('aco'), 'bert': None}
}

# Models run when heartwise.config does not choose
DEFAULT_MODELS = {
    SIGNAL: ['efficientnet', 'wcr'],
    IMAGE: ['deepecg_siglip2']
}

ECG_CATEGORIES = {
    "Rhythm Disorders": [
        "Ventricular tachycardia",
        "Bradycardia",
        "Brugada",
        "Wolff-Parkinson-White (Pre-excitation syndrome)",
        "Atrial flutter",
        "Ectopic atrial rhythm (< 100 BPM)",
        "Atrial tachycardia (>= 100 BPM)",
        "Sinusal",
        "Ventricular Rhythm",
        "Supraventricular tachycardia",
        "Junctional rhythm",
        "Regular",
        "Regularly irregular",
        "Irregularly irregular",
        "Afib",
        "Premature ventricular complex",
        "Premature atrial complex"
    ],
    "Conduction Disorder": [
        "Left anterior fascicular block",
        "Delta wave",
        "2nd degree AV block - mobitz 2",
        "Left bundle branch block",
        "Right bundle branch block",
        "Left axis deviation",
        "Atrial paced",
        "Right axis deviation",
        "Left posterior fascicular block",
        "1st degree AV block",
        "Right superior axis",
        "Nonspecific intraventricular conduction delay",
        "Third Degree AV Block",
        "2nd degree AV block - mobitz 1",
        "Prolonged QT",
        "U wave",
        "LV pacing",
        "Ventricular paced"
    ],
    "Enlargement of the heart chambers": [
        "Bi-atrial enlargement",
        "Left atrial enlargement",
        "Right atrial enlargement",
        "Left ventricular hypertrophy",
        "Right ventricular hypertrophy"
    ],
    "Pericarditis": [
        "Acute pericarditis"
    ],
    "Infarction or ischemia": [
        "Q wave (septal- V1-V2)",
        "ST elevation (anterior - V3-V4)",
        "Q wave (posterior - V7-V9)",
        "Q wave (inferior - II, III, aVF)",
        "Q wave (anterior - V3-V4)",
        "ST elevation (lateral - I, aVL, V5-V6)",
        "Q wave (lateral- I, aVL, V5-V6)",
        "ST depression (lateral - I, avL, V5-V6)",
        "Acute MI",
        "ST elevation (septal - V1-V2)",
        "ST elevation (inferior - II, III, aVF)",
        "ST elevation (posterior - V7-V8-V9)",
        "ST depression (inferior - II, III, aVF)",
        "ST depression (anterior - V3-V4)"
    ],
    "Other diagnoses": [
        "ST downslopping",
        "ST depression (septal- V1-V2)",
        "R/S ratio in V1-V2 >1",
        "RV1 + SV6 > 11 mm",
        "Polymorph",
        "rSR' in V1-V2",
        "QRS complex negative in III",
        "qRS in V5-V6-I, aVL",
        "QS complex in V1-V2-V3",
        "R complex in V5-V6",
        "RaVL > 11 mm",
        "T wave inversion (septal- V1-V2)",
        "SV1 + RV5 or RV6 > 35 mm",
        "T wave inversion (inferior - II, III, aVF)",
        "Monomorph",
        "T wave inversion (anterior - V3-V4)",
        "T wave inversion (lateral -I, aVL, V5-V6)",
        "Low voltage",
        "Lead misplacement",
        "ST depression (anterior - V3-V4)",
        "Early repolarization",
        "ST upslopping",
        "no_qrs"
    ]
}

ECG_PATTERNS = [
    "Sinusal",
    "Regular",
    "Monomorph",
    "QS complex in V1-V2-V3",
    "R complex in V5-V6",
    "T wave inversion (inferior - II, III, aVF)",
    "Left bundle branch block",
    "RaVL > 11 mm",
    "SV1 + RV5 or RV6 > 35 mm",
    "T wave inversion (lateral -I, aVL, V5-V6)",
    "T wave inversion (anterior - V3-V4)",
    "Left axis deviation",
    "Left ventricular hypertrophy",
    "Bradycardia",
    "Q wave (inferior - II, III, aVF)",
    "Afib",
    "Irregularly irregular",
    "Atrial tachycardia (>= 100 BPM)",
    "Nonspecific intraventricular conduction delay",
    "Premature ventricular complex",
    "Polymorph",
    "T wave inversion (septal- V1-V2)",
    "Right bundle branch block",
    "Ventricular paced",
    "ST elevation (anterior - V3-V4)",
    "ST elevation (septal - V1-V2)",
    "1st degree AV block",
    "Premature atrial complex",
    "Atrial flutter",
    "rSR' in V1-V2",
    "qRS in V5-V6-I, aVL",
    "Left anterior fascicular block",
    "Right axis deviation",
    "2nd degree AV block - mobitz 1",
    "ST depression (inferior - II, III, aVF)",
    "Acute pericarditis",
    "ST elevation (inferior - II, III, aVF)",
    "Low voltage",
    "Regularly irregular",
    "Junctional rhythm",
    "Left atrial enlargement",
    "ST elevation (lateral - I, aVL, V5-V6)",
    "Atrial paced",
    "Right ventricular hypertrophy",
    "Delta wave",
    "Wolff-Parkinson-White (Pre-excitation syndrome)",
    "Prolonged QT",
    "ST depression (anterior - V3-V4)",
    "QRS complex negative in III",
    "Q wave (lateral- I, aVL, V5-V6)",
    "Supraventricular tachycardia",
    "ST downslopping",
    "ST depression (lateral - I, avL, V5-V6)",
    "2nd degree AV block - mobitz 2",
    "U wave",
    "R/S ratio in V1-V2 >1",
    "RV1 + SV6 > 11 mm",
    "Left posterior fascicular block",
    "Right atrial enlargement",
    "ST depression (septal- V1-V2)",
    "Q wave (septal- V1-V2)",
    "Q wave (anterior - V3-V4)",
    "ST upslopping",
    "Right superior axis",
    "Ventricular tachycardia",
    "ST elevation (posterior - V7-V8-V9)",
    "Ectopic atrial rhythm (< 100 BPM)",
    "Lead misplacement",
    "Third Degree AV Block",
    "Acute MI",
    "Early repolarization",
    "Q wave (posterior - V7-V9)",
    "Bi-atrial enlargement",
    "LV pacing",
    "Brugada",
    "Ventricular Rhythm",
    "no_qrs"
]

BERT_THRESHOLDS = {
    "Rhythm Disorders": {
        "macro_threshold": 0.34,
        "micro_threshold": 0.45
    },
    "Conduction Disorder": {
        "macro_threshold": 0.43,
        "micro_threshold": 0.41
    },
    "Enlargement of the heart chambers": {
        "macro_threshold": 0.38,
        "micro_threshold": 0.38
    },
    "Pericarditis": {
        "macro_threshold": 0.38,
        "micro_threshold": 0.38
    },
    "Infarction or ischemia": {
        "macro_threshold": 0.4,
        "micro_threshold": 0.4
    },
    "Other diagnoses": {
        "macro_threshold": 0.52,
        "micro_threshold": 0.56
    },
    "Sinusal": {
        "threshold": 0.43
    },
    "Regular": {
        "threshold": 0.48
    },
    "Monomorph": {
        "threshold": 0.51
    },
    "QS complex in V1-V2-V3": {
        "threshold": 0.57
    },
    "R complex in V5-V6": {
        "threshold": 0.4
    },
    "T wave inversion (inferior - II, III, aVF)": {
        "threshold": 0.6
    },
    "Left bundle branch block": {
        "threshold": 0.31
    },
    "RaVL > 11 mm": {
        "threshold": 0.65
    },
    "SV1 + RV5 or RV6 > 35 mm": {
        "threshold": 0.48
    },
    "T wave inversion (lateral -I, aVL, V5-V6)": {
        "threshold": 0.59
    },
    "T wave inversion (anterior - V3-V4)": {
        "threshold": 0.58
    },
    "Left axis deviation": {
        "threshold": 0.46
    },
    "Left ventricular hypertrophy": {
        "threshold": 0.38
    },
    "Bradycardia": {
        "threshold": 0.57
    },
    "Q wave (inferior - II, III, aVF)": {
        "threshold": 0.46
    },
    "Afib": {
        "threshold": 0.46
    },
    "Irregularly irregular": {
        "threshold": 0.58
    },
    "Atrial tachycardia (>= 100 BPM)": {
        "threshold": 0.39
    },
    "Nonspecific intraventricular conduction delay": {
        "threshold": 0.34
    },
    "Premature ventricular complex": {
        "threshold": 0.34
    },
    "Polymorph": {
        "threshold": 0.61
    },
    "T wave inversion (septal- V1-V2)": {
        "threshold": 0.65
    },
    "Right bundle branch block": {
        "threshold": 0.38
    },
    "Ventricular paced": {
        "threshold": 0.34
    },
    "ST elevation (anterior - V3-V4)": {
        "threshold": 0.46
    },
    "ST elevation (septal - V1-V2)": {
        "threshold": 0.48
    },
    "1st degree AV block": {
        "threshold": 0.31
    },
    "Premature atrial complex": {
        "threshold": 0.33
    },
    "Atrial flutter": {
        "threshold": 0.44
    },
    "rSR' in V1-V2": {
        "threshold": 0.56
    },
    "qRS in V5-V6-I, aVL": {
        "threshold": 0.63
    },
    "Left anterior fascicular block": {
        "threshold": 0.45
    },
    "Right axis deviation": {
        "threshold": 0.49
    },
    "2nd degree AV block - mobitz 1": {
        "threshold": 0.51
    },
    "ST depression (inferior - II, III, aVF)": {
        "threshold": 0.51
    },
    "Acute pericarditis": {
        "threshold": 0.38
    },
    "ST elevation (inferior - II, III, aVF)": {
        "threshold": 0.36
    },
    "Low voltage": {
        "threshold": 0.5
    },
    "Regularly irregular": {
        "threshold": 0.58
    },
    "Junctional rhythm": {
        "threshold": 0.43
    },
    "Left atrial enlargement": {
        "threshold": 0.52
    },
    "ST elevation (lateral - I, aVL, V5-V6)": {
        "threshold": 0.46
    },
    "Atrial paced": {
        "threshold": 0.42
    },
    "Right ventricular hypertrophy": {
        "threshold": 0.38
    },
    "Delta wave": {
        "threshold": 0.3
    },
    "Wolff-Parkinson-White (Pre-excitation syndrome)": {
        "threshold": 0.28
    },
    "Prolonged QT": {
        "threshold": 0.4
    },
    "ST depression (anterior - V3-V4)": {
        "threshold": 0.48
    },
    "QRS complex negative in III": {
        "threshold": 0.56
    },
    "Q wave (lateral- I, aVL, V5-V6)": {
        "threshold": 0.51
    },
    "Supraventricular tachycardia": {
        "threshold": 0.42
    },
    "ST downslopping": {
        "threshold": 0.37
    },
    "ST depression (lateral - I, avL, V5-V6)": {
        "threshold": 0.51
    },
    "2nd degree AV block - mobitz 2": {
        "threshold": 0.37
    },
    "U wave": {
        "threshold": 0.26
    },
    "R/S ratio in V1-V2 >1": {
        "threshold": 0.52
    },
    "RV1 + SV6 > 11 mm": {
        "threshold": 0.53
    },
    "Left posterior fascicular block": {
        "threshold": 0.35
    },
    "Right atrial enlargement": {
        "threshold": 0.26
    },
    "ST depression (septal- V1-V2)": {
        "threshold": 0.41
    },
    "Q wave (septal- V1-V2)": {
        "threshold": 0.51
    },
    "Q wave (anterior - V3-V4)": {
        "threshold": 0.37
    },
    "ST upslopping": {
        "threshold": 0.39
    },
    "Right superior axis": {
        "threshold": 0.43
    },
    "Ventricular tachycardia": {
        "threshold": 0.35
    },
    "ST elevation (posterior - V7-V8-V9)": {
        "threshold": 0.4
    },
    "Ectopic atrial rhythm (< 100 BPM)": {
        "threshold": 0.4
    },
    "Lead misplacement": {
        "threshold": 0.32
    },
    "Third Degree AV Block": {
        "threshold": 0.37
    },
    "Acute MI": {
        "threshold": 0.38
    },
    "Early repolarization": {
        "threshold": 0.4
    },
    "Q wave (posterior - V7-V9)": {
        "threshold": 0.34
    },
    "Bi-atrial enlargement": {
        "threshold": 0.29
    },
    "LV pacing": {
        "threshold": 0.28
    },
    "Brugada": {
        "threshold": 0.22
    },
    "Ventricular Rhythm": {
        "threshold": 0.33
    },
    "no_qrs": {
        "threshold": 0.27
    }
}

_WCR_THRESHOLDS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "thresholds",
    "wcr_77_classes_ecg_machine_diagnosis.json",
)


def load_thresholds(path: str = _WCR_THRESHOLDS_PATH) -> dict:
    """Load thresholds from a JSON file in the thresholds/ format (default: WCR, the single source of truth)."""
    with open(path, "r") as f:
        raw = json.load(f)
    thresholds = {}
    for label, metrics in raw.items():
        thresh_val = metrics.get("threshold")
        if label in ECG_CATEGORIES:
            # Category-level: use the micro threshold from the JSON
            thresholds[label] = {
                "macro_threshold": thresh_val,
                "micro_threshold": thresh_val,
            }
        else:
            # Convert NaN values to None
            if isinstance(thresh_val, float) and math.isnan(thresh_val):
                thresh_val = None
            thresholds[label] = {"threshold": thresh_val}
    return thresholds


WCR_THRESHOLDS = load_thresholds()

WCR_COLUMN_CONVERSION = [15, 23, 16, 1, 57, 63, 73, 41, 39, 36, 2, 29, 30, 65, 34, 12, 55, 56, 21, 8, 42, 71,
                         37, 50, 13, 38, 46, 24, 49, 9, 66, 26, 40, 4, 22, 0, 11, 74, 64, 7, 76, 58, 33, 70, 17, 6, 28,
                         69, 44, 61, 32, 72, 45, 25, 75, 18, 14, 5, 3, 31, 27, 67, 62, 10, 43, 51, 52, 47, 19, 68, 53, 48, 60, 20, 59, 54, 35]

PTBXL_POWER_RATIO = 3.003154

class Mode:
    FULL_RUN = "full_run"
    ANALYSIS = "analysis"
    PREPROCESSING = "preprocessing"
