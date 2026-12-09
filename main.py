import os
import sys
from pathlib import Path

# Route the CVD task before importing legacy model/preprocessing dependencies.
if __name__ == '__main__' and any(a == '--task' or a.startswith('--task=') for a in sys.argv[1:]):
    from clsa_cvd.cli import main as clsa_cvd_main
    raise SystemExit(clsa_cvd_main())

import warnings
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore", message=".*_register_pytree_node.*deprecated", category=FutureWarning)

from utils.constants import (
    Mode, 
    DIAGNOSIS_TO_FILE_COLUMNS,
    MODEL_MAPPING,
    DEFAULT_MODELS,
    INPUT_TYPES,
    SIGNAL,
    IMAGE,
    input_type_of,
    source_format_of
)
from utils.parser import HearWiseArgs
from utils.analysis_pipeline import AnalysisPipeline
from utils.files_handler import (
    save_to_csv,
    save_json,
    read_api_key,
    save_df,
    load_df,
    validate_signal_paths,
    single_lead_slots,
)
from utils.image_preprocessing import check_ecg_page
from models.echonext_wrapper import EchoNextModel
from data.image_dataset import PAGE_ERRORS, clear_page_errors
from utils.log_config import get_logger

logger = get_logger(__name__)

def set_up_directories(args: HearWiseArgs):
    """
    Set up necessary directories for output and preprocessing.

    This function creates the required output and preprocessing directories 
    based on the paths provided in the `args` object. If the directories 
    already exist, it will not raise an error.

    Args:
        args (HearWiseArgs): An instance containing configuration arguments, 
                             including `output_folder` and `preprocessing_folder`.

    Raises:
        OSError: If there is an error creating the directories due to permission issues 
                 or invalid paths.
    """    
    # Create output folder
    os.makedirs(args.output_folder, exist_ok=True)
    # Create preprocessing folder
    os.makedirs(args.preprocessing_folder, exist_ok=True)

def save_and_perform_preprocessing(args: HearWiseArgs, df: pd.DataFrame, errors: list[str] | None = None) -> pd.DataFrame | None:
    """
    Save the DataFrame and run preprocessing via AnalysisPipeline.

    Args:
        args: Configuration (output_folder, preprocessing_folder, preprocessing_n_workers).
        df: DataFrame of ECG paths to preprocess.
        errors: Optional list to collect error messages; if None, errors are not collected.

    Returns:
        Preprocessed DataFrame, or None if preprocessing failed completely.
    """
    return AnalysisPipeline.save_and_preprocess_data(
        df=df,
        output_folder=args.output_folder,
        preprocessing_folder=args.preprocessing_folder,
        preprocessing_n_workers=args.preprocessing_n_workers,
        errors=errors,
        single_lead=getattr(args, 'single_lead', None),
    )

def perform_analysis(
    args: HearWiseArgs,
    df: pd.DataFrame,
    errors: list[str] | None = None,
) -> tuple[dict | None, pd.DataFrame | None]:
    """
    Run the analysis pipeline (model inference and metrics) on the given DataFrame.

    Args:
        args: Configuration (batch_size, devices, model names, API key path).
        df: DataFrame with diagnosis and ecg_path columns.
        errors: Optional list to collect error messages; if provided, failures append here and return (None, None).

    Returns:
        (metrics, df_probabilities) on success, or (None, None) if analysis failed and errors was provided.
    """
    hugging_face_api_key = read_api_key(args.hugging_face_api_key_path)['HUGGING_FACE_API_KEY']
    return AnalysisPipeline.run_analysis(
        df=df,
        batch_size=args.batch_size,
        diagnosis_classifier_device=args.diagnosis_classifier_device,
        signal_processing_device=args.signal_processing_device,
        signal_processing_model_name=args.signal_processing_model_name,
        diagnosis_classifier_model_name=args.diagnosis_classifier_model_name,
        hugging_face_api_key=hugging_face_api_key,
        errors=errors,
    )

def validate_dataframe(df: pd.DataFrame, diagnosis_to_file_columns: dict) -> tuple[list[str], list[str]]:
    """
    Ensure DataFrame has consistent diagnosis and file-name column pairs per the mapping.

    Args:
        df: Input DataFrame.
        diagnosis_to_file_columns: Map from diagnosis column name to ECG file name column name.

    Returns:
        (existing_diagnosis_columns, existing_file_columns) for columns present in df.

    Raises:
        ValueError: If any diagnosis column exists without its file column, or vice versa.
    """
    # Invert the mapping for reverse lookup
    file_to_diagnosis_columns = {v: k for k, v in diagnosis_to_file_columns.items()}
    
    # Sets for faster lookup
    diagnosis_columns_set = set(diagnosis_to_file_columns.keys())
    file_columns_set = set(diagnosis_to_file_columns.values())

    # Identify existing columns in the DataFrame
    existing_diagnosis_columns = diagnosis_columns_set.intersection(df.columns)
    existing_file_columns = file_columns_set.intersection(df.columns)
    
    missing_file_columns = []
    for diagnosis_column in existing_diagnosis_columns:
        expected_file_column = diagnosis_to_file_columns[diagnosis_column]
        if expected_file_column not in existing_file_columns:
            missing_file_columns.append(expected_file_column)
    
    missing_diagnosis_columns = []
    for file_column in existing_file_columns:
        expected_diagnosis_column = file_to_diagnosis_columns[file_column]
        if expected_diagnosis_column not in existing_diagnosis_columns:
            missing_diagnosis_columns.append(expected_diagnosis_column)
                
    error_messages = []
    if missing_file_columns:
        error_messages.append(
            f"Missing ECG file name columns corresponding to existing diagnosis columns: {missing_file_columns}"
        )
    if missing_diagnosis_columns:
        error_messages.append(
            f"Missing diagnosis columns corresponding to existing ECG file name columns: {missing_diagnosis_columns}"
        )
    
    # Raise error if any validation rules are violated
    if error_messages:
        full_error_message = "\n".join(error_messages)
        raise ValueError(f"DataFrame validation failed:\n{full_error_message}")
        
    return sorted(existing_diagnosis_columns), sorted(existing_file_columns)

def create_preprocessing_dataframe(df: pd.DataFrame, existing_file_columns: list[str], ecg_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a preprocessing DataFrame of ECG file paths and a DataFrame of missing files.

    Unpivots file columns into a single ecg_path column, filters by file existence,
    and deduplicates.

    Args:
        df: Source DataFrame.
        existing_file_columns: Column names containing ECG file names.
        ecg_path: Base directory to join with file names.

    Returns:
        (df_preprocessing, df_missing) where df_preprocessing has ecg_path and df_missing lists missing paths.
    """
    # Unpivot the DataFrame to have a single column of file paths
    melted_df = df.melt(value_vars=existing_file_columns, value_name='file_name').dropna(subset=['file_name'])
    # Construct full paths
    melted_df['ecg_path'] = melted_df['file_name'].apply(lambda x: os.path.join(ecg_path, x))
    
    # Create separate dataframes for existing and missing files
    exists_mask = melted_df['ecg_path'].apply(lambda x: os.path.exists(x))
    # Images are read as they are by the image models: only signals are preprocessed
    image_mask = melted_df['ecg_path'].map(input_type_of).eq(IMAGE)
    df_preprocessing = melted_df[exists_mask & ~image_mask].reset_index(drop=True)
    df_missing = melted_df[~exists_mask].reset_index(drop=True)
    
    logger.info("Rows removed (files not found): %d", len(df_missing))
    if image_mask.any():
        logger.info("Image files (not preprocessed): %d", int((exists_mask & image_mask).sum()))
        
    # Remove duplicates from preprocessing df
    df_preprocessing = df_preprocessing[['ecg_path']].drop_duplicates().reset_index(drop=True) 
            
    return df_preprocessing, df_missing

def create_analysis_dataframe(df: pd.DataFrame, diagnosis_column: str, ecg_file_column: str,
                              preprocessing_folder: str, processed_paths: set[str] | None = None) -> pd.DataFrame:
    """
    Build an analysis DataFrame with diagnosis and paths to preprocessed .base64 ECG files.

    Drops rows with null diagnosis or file name, resolves paths under preprocessing_folder,
    and keeps only rows whose preprocessed file exists.

    Args:
        df: Source DataFrame.
        diagnosis_column: Column name for diagnosis labels.
        ecg_file_column: Column name for ECG file names.
        preprocessing_folder: Directory where preprocessed .base64 files are stored.
        processed_paths: In full_run, only use files successfully produced by this run.

    Returns:
        DataFrame with columns diagnosis and ecg_path.
    """
    df_non_null = df[[diagnosis_column, ecg_file_column]].dropna(subset=[diagnosis_column, ecg_file_column])
    
    df_analysis = pd.DataFrame(
        {
            'diagnosis': df_non_null[diagnosis_column].tolist(),
            'ecg_path': [os.path.splitext(os.path.join(preprocessing_folder, os.path.basename(x)))[0] + ".base64" for x in df_non_null[ecg_file_column]]
            #'ecg_path': [os.path.splitext(os.path.join(preprocessing_folder, x))[0] + ".base64" for x in df_non_null[ecg_file_column]]
        }
    )
        
    # Remove files that do not exist
    # astype(bool): on an empty frame apply() returns an object Series that pandas would read as
    # a column selection (KeyError 'diagnosis') instead of a row mask
    df_analysis = df_analysis[df_analysis['ecg_path'].apply(os.path.exists).astype(bool)]
    if processed_paths is not None:
        df_analysis = df_analysis[df_analysis['ecg_path'].isin(processed_paths)]
    # reset index to 0
    df_analysis = df_analysis.reset_index(drop=True)
    
    logger.info("Rows removed (files not found): %d", len(df) - len(df_analysis))
        
    return df_analysis

def create_image_analysis_dataframe(df: pd.DataFrame, diagnosis_column: str, ecg_file_column: str, ecg_path: str) -> pd.DataFrame:
    """
    Build an analysis DataFrame for an image model: one row per image file of the task.

    Rows without a label are kept (inference only); rows without an image file, with a
    non-image file or with a file that does not exist are dropped.

    Args:
        df: Source DataFrame.
        diagnosis_column: Column name for diagnosis labels.
        ecg_file_column: Column name for the image file names.
        ecg_path: Base directory to join with file names (absolute paths are kept).

    Returns:
        DataFrame with columns diagnosis, ecg_path and file_name (as given in the CSV).
    """
    df_non_null = df[[diagnosis_column, ecg_file_column]].dropna(subset=[ecg_file_column])
    names = df_non_null[ecg_file_column].astype(str)
    is_image = names.map(input_type_of).eq(IMAGE)
    labels = df_non_null[diagnosis_column][is_image]
    if diagnosis_column != 'ecg_machine_diagnosis':
        labels = normalize_binary_labels(labels, diagnosis_column)
    df_analysis = pd.DataFrame(
        {
            'diagnosis': labels.tolist(),
            'ecg_path': [os.path.join(ecg_path, x) for x in names[is_image]],
            'file_name': names[is_image].tolist()
        },
        columns=['diagnosis', 'ecg_path', 'file_name']
    )
    if df_analysis.empty:
        logger.info("No image rows for %s.", diagnosis_column)
        return df_analysis
    exists = df_analysis['ecg_path'].map(os.path.exists).astype(bool)
    if (~exists).any():
        logger.warning("Images not found for %s: %d", diagnosis_column, int((~exists).sum()))
    df_analysis = df_analysis[exists].reset_index(drop=True)
    readable = df_analysis['ecg_path'].map(lambda p: image_error(p) is None).astype(bool)
    if (~readable).any():
        logger.warning("Unreadable images skipped for %s: %d", diagnosis_column, int((~readable).sum()))
    df_analysis = df_analysis[readable].reset_index(drop=True)
    if diagnosis_column == 'ecg_machine_diagnosis':
        n_labelled = int(df_analysis['diagnosis'].map(lambda t: pd.notna(t) and bool(str(t).strip())).sum())
    else:
        n_labelled = int(df_analysis['diagnosis'].notna().sum())
    formats = ", ".join(f"{fmt} {n}" for fmt, n in
                        sorted(df_analysis['ecg_path'].map(source_format_of).value_counts().items()))
    logger.info("Image rows for %s: %d (%d with a label%s)", diagnosis_column, len(df_analysis), n_labelled,
                f"; {formats}" if formats else "")
    return df_analysis


def create_echonext_analysis_dataframe(
    df: pd.DataFrame,
    diagnosis_column: str,
    ecg_file_column: str,
    ecg_path: str,
) -> pd.DataFrame:
    """Build EchoNext rows from raw signal paths, retaining unlabeled rows for inference."""
    selected = df[[diagnosis_column, ecg_file_column]].dropna(subset=[ecg_file_column]).copy()
    names = selected[ecg_file_column].astype(str)
    selected = selected[names.map(input_type_of).eq(SIGNAL)]
    names = selected[ecg_file_column].astype(str)
    base_path = Path(ecg_path).resolve()
    resolved_paths: list[Path | None] = []
    inside = []
    for name in names:
        candidate = Path(name) if Path(name).is_absolute() else base_path / name
        try:
            resolved = candidate.resolve()
            keep = resolved.is_relative_to(base_path)
        except (OSError, RuntimeError):
            resolved, keep = None, False
        resolved_paths.append(resolved)
        inside.append(keep)
    if not all(inside):
        logger.warning(
            "EchoNext paths outside ecg_signals_path rejected for %s: %d",
            diagnosis_column,
            inside.count(False),
        )
    selected = selected[inside].copy()
    names = selected[ecg_file_column].astype(str)
    resolved_paths = [path for path, keep in zip(resolved_paths, inside) if keep and path]
    labels = normalize_binary_labels(selected[diagnosis_column], diagnosis_column)
    analysis = pd.DataFrame(
        {
            'diagnosis': labels.tolist(),
            'ecg_path': [str(path) for path in resolved_paths],
            'file_name': names.tolist(),
            'source_row': selected.index.tolist(),
        },
        columns=['diagnosis', 'ecg_path', 'file_name', 'source_row'],
    )
    exists = analysis['ecg_path'].map(os.path.exists).astype(bool)
    if (~exists).any():
        logger.warning("EchoNext XML files not found for %s: %d", diagnosis_column, int((~exists).sum()))
    return analysis[exists].reset_index(drop=True)

# Images that could not be decoded, path -> error (checked once per file per run)
UNREADABLE_IMAGES: dict[str, str | None] = {}

def image_error(path: str) -> str | None:
    """
    Check the image once; return None if it can be used, else the error (cached per path).
    A PNG / JPEG is decoded as the model reads it; a PDF gets the checks that need no page
    extraction (its page is extracted when the model reads it; see check_ecg_page).
    """
    if path not in UNREADABLE_IMAGES:
        try:
            check_ecg_page(path)   # header checked, own decoder only (PDF: no page extraction yet)
            UNREADABLE_IMAGES[path] = None
        except Exception as e:
            UNREADABLE_IMAGES[path] = f"{type(e).__name__}: {e}"
    return UNREADABLE_IMAGES[path]

def normalize_binary_labels(labels: pd.Series, task: str) -> pd.Series:
    """
    0/1 labels from numbers, numeric strings or booleans (true/false, yes/no). Any other
    value is treated as missing (the row still gets a prediction) and counted in a warning.
    """
    words = {'true': 1, 'false': 0, 'yes': 1, 'no': 0}
    mapped = labels.map(lambda v: words.get(str(v).strip().lower(), v) if pd.notna(v) else v)
    numeric = pd.to_numeric(mapped, errors='coerce')
    invalid = labels.notna() & ~numeric.isin([0, 1])
    if invalid.any():
        logger.warning("Labels of %s that are not 0/1 treated as missing: %d", task, int(invalid.sum()))
        numeric[invalid] = float('nan')
    return numeric

def select_models(args: HearWiseArgs, diagnosis_column: str, input_type: str) -> list[str]:
    """
    Names of the models to run on the rows of a task whose files are of input_type.

    heartwise.config chooses them with `<input type>_models`, otherwise DEFAULT_MODELS
    applies. A chosen model the task does not have is skipped (e.g. efficientnet for shd).

    Args:
        args: Configuration (`models` from heartwise.config).
        diagnosis_column: The task.
        input_type: SIGNAL or IMAGE.

    Returns:
        Model names (MODEL_MAPPING values), possibly empty.
    """
    models = getattr(args, 'models', None) or {}
    chosen = models.get(f'{input_type}_models', DEFAULT_MODELS[input_type])
    available = MODEL_MAPPING[diagnosis_column][input_type]
    return [available[family] for family in chosen if family in available]

def validate_model_selection(models: dict) -> None:
    """
    Reject a heartwise.config model selection naming an unknown task, input type or model.

    Raises:
        ValueError: On the first invalid key or model.
    """
    keys = {f'{input_type}_models': input_type for input_type in INPUT_TYPES}
    for key, families in models.items():
        if key not in keys:
            raise ValueError(f"Unknown model selection '{key}' in heartwise.config "
                             f"(expected one of: {', '.join(sorted(keys))})")
        known = {family for task in MODEL_MAPPING.values() for family in task[keys[key]]}
        unknown = sorted(set(families) - known)
        if unknown:
            raise ValueError(f"Unknown {keys[key]} model(s) {unknown} in '{key}' (available: {sorted(known)})")

def main(args: HearWiseArgs):
    """
    Run the pipeline: load data, optionally preprocess and/or run analysis, and print any collected errors.

    The input type of every ECG file is detected from its extension (images: .png/.jpg/.jpeg
    pages and .pdf reports, signals: anything else); each task runs the models heartwise.config
    selects for that input type. Mode controls whether preprocessing, analysis, or both run.
    Errors are collected and printed at the end under "Errors encountered:".
    """
    if args.mode not in {Mode.PREPROCESSING, Mode.ANALYSIS, Mode.FULL_RUN}:
        raise ValueError(f"Invalid mode: {args.mode}. Please choose from 'preprocessing', 'analysis', or 'full_run'.")

    errors: list[str] = []
    UNREADABLE_IMAGES.clear()
    clear_page_errors()

    try:
        validate_model_selection(getattr(args, 'models', None) or {})
        logger.info("Loading input DataFrame from %s", args.data_path)
        df = load_df(args.data_path)
        logger.info("DataFrame loaded: %d rows", len(df))
        # Tasks with no selected model (e.g. shd when no image model is selected) are not
        # expected, so an unrelated column of that name validates as before.
        task_columns = {
            diagnosis_column: file_column
            for diagnosis_column, file_column in DIAGNOSIS_TO_FILE_COLUMNS.items()
            if any(select_models(args, diagnosis_column, input_type) for input_type in INPUT_TYPES)
        }

        slots = single_lead_slots(getattr(args, 'single_lead', None))  # reject a bad single_lead before any work
        echonext_selected = any(
            EchoNextModel.name in select_models(args, task, SIGNAL) for task in task_columns
        )
        if echonext_selected and slots is not None:
            raise ValueError("EchoNext requires a native 12-lead MUSE XML; single_lead cannot be used")
        existing_diagnosis_columns, existing_file_columns = validate_dataframe(
            df=df,
            diagnosis_to_file_columns=task_columns
        )
        generic_signal_file_columns = [
            file_column
            for task, file_column in task_columns.items()
            if any(name != EchoNextModel.name for name in select_models(args, task, SIGNAL))
            and file_column in existing_file_columns
        ]
        generic_names = (
            df[generic_signal_file_columns].stack().dropna()
            if generic_signal_file_columns else pd.Series(dtype=str)
        )
        generic_sources = {
            os.path.abspath(os.path.join(args.ecg_signals_path, str(name)))
            for name in generic_names if input_type_of(name) == SIGNAL
        }
        has_generic_signals = bool(generic_sources)
        # Include missing sources: their labels must not resolve to another ECG's output.
        # Only signal files are preprocessed into .base64 outputs; images are read as they are.
        validate_signal_paths(generic_sources)
        set_up_directories(args)

        preprocessing_failed = False
        processed_paths = None
        if args.mode == Mode.PREPROCESSING or args.mode == Mode.FULL_RUN:
            logger.info("Preprocessing data...")
            logger.info("Creating preprocessing dataframe...")
            df_preprocessing, df_missing = create_preprocessing_dataframe(
                df=df,
                existing_file_columns=existing_file_columns,
                ecg_path=args.ecg_signals_path
            )
            df_preprocessing = df_preprocessing[
                df_preprocessing['ecg_path'].map(os.path.abspath).isin(generic_sources)
            ].reset_index(drop=True)
            logger.info("Preprocessing dataframe created.")
            if not df_missing.empty:
                current_date = datetime.now().strftime('%Y%m%d_%H%M%S')
                missing_files_path = os.path.join(args.output_folder, f'missing_files_{current_date}.csv')
                save_df(df_missing, missing_files_path)
                logger.info("Missing files list saved to %s", missing_files_path)
            if not has_generic_signals:
                logger.info("No legacy signal files to preprocess; EchoNext reads raw MUSE XML directly.")
            else:
                logger.info("Saving and performing preprocessing...")
                preprocessed_df = save_and_perform_preprocessing(args, df_preprocessing, errors=errors)
                if preprocessed_df is None:
                    logger.warning("Preprocessing failed completely.")
                    preprocessing_failed = True
                else:
                    processed_paths = set(preprocessed_df['ecg_path'])
                    logger.info("Data preprocessed.")

        if args.mode == Mode.ANALYSIS or args.mode == Mode.FULL_RUN:
            for diagnosis_column in existing_diagnosis_columns:
                ecg_file_column = task_columns[diagnosis_column]
                args.diagnosis_classifier_model_name = MODEL_MAPPING[diagnosis_column]['bert']
                row_types = df[ecg_file_column].map(lambda x: input_type_of(x) if pd.notna(x) else None)
                for input_type in INPUT_TYPES:
                    df_rows = df[row_types == input_type]
                    if df_rows.empty:
                        continue
                    model_names = select_models(args, diagnosis_column, input_type)
                    if not model_names:
                        message = (f"[main] No {input_type} model selected for {diagnosis_column}: "
                                         f"{len(df_rows)} {input_type} row(s) not analysed "
                                         f"(set {input_type}_models in heartwise.config)")
                        logger.error(message)
                        errors.append(message)
                        continue
                    if input_type == IMAGE:
                        df_analysis = create_image_analysis_dataframe(
                            df=df_rows,
                            diagnosis_column=diagnosis_column,
                            ecg_file_column=ecg_file_column,
                            ecg_path=args.ecg_signals_path
                        )
                    for model_name in model_names:
                        if input_type == SIGNAL and model_name == EchoNextModel.name:
                            df_analysis = create_echonext_analysis_dataframe(
                                df=df_rows,
                                diagnosis_column=diagnosis_column,
                                ecg_file_column=ecg_file_column,
                                ecg_path=args.ecg_signals_path,
                            )
                        elif input_type == SIGNAL:
                            if preprocessing_failed:
                                continue
                            logger.info("Creating analysis dataframe for %s...", diagnosis_column)
                            df_analysis = create_analysis_dataframe(
                                df=df_rows,
                                diagnosis_column=diagnosis_column,
                                ecg_file_column=ecg_file_column,
                                preprocessing_folder=args.preprocessing_folder,
                                processed_paths=processed_paths
                            )
                            logger.info("Analysis dataframe created for %s.", diagnosis_column)
                        if df_analysis.empty:
                            logger.warning("No %s ECG to analyse for %s; %s skipped.",
                                           input_type, diagnosis_column, model_name)
                            continue
                        logger.info("Performing analysis with %s...", model_name)
                        args.signal_processing_model_name = model_name
                        metrics, df_probabilities = perform_analysis(args=args, df=df_analysis, errors=errors)

                        if metrics is None or df_probabilities is None:
                            continue
                        if df_probabilities.empty:   # every row was a PDF without a readable ECG
                            logger.warning("No %s ECG could be read for %s; %s skipped.",
                                           input_type, diagnosis_column, model_name)
                            continue

                        current_date = datetime.now().strftime('%Y%m%d_%H%M%S')
                        logger.info("Saving metrics and probabilities...")
                        save_df(
                            df_probabilities,
                            os.path.join(
                                args.output_folder,
                                f'{model_name}_{current_date}_{diagnosis_column}_probabilities.csv'
                            )
                        )
                        save_json(
                            metrics,
                            os.path.join(
                                args.output_folder,
                                f'{model_name}_{current_date}_{diagnosis_column}.json'
                            )
                        )
                        save_to_csv(
                            metrics,
                            os.path.join(args.output_folder, f'{model_name}_{current_date}_{diagnosis_column}.csv')
                        )
                        logger.info("Metrics and probabilities saved.")

            unreadable = {p: e for p, e in UNREADABLE_IMAGES.items() if e is not None}
            unreadable.update(PAGE_ERRORS)   # PDFs whose page could not be extracted during inference
            if unreadable:
                current_date = datetime.now().strftime('%Y%m%d_%H%M%S')
                unreadable_path = os.path.join(args.output_folder, f'unreadable_images_{current_date}.csv')
                save_df(pd.DataFrame({'ecg_path': list(unreadable), 'error': list(unreadable.values())}),
                        unreadable_path)
                logger.warning("%d unreadable images listed in %s", len(unreadable), unreadable_path)
    except Exception as e:
        errors.append(f"[main] Fatal: {e}")
    clear_page_errors()   # reported above: no state left for a later run or a direct DataLoader

    if errors:
        print("Errors encountered:")
        for msg in errors:
            print(f"  {msg}")
        sys.exit(1)

if __name__ == "__main__":
    args = HearWiseArgs.parse_arguments()
    logger.info(
        "Run config: mode=%s data_path=%s output_folder=%s batch_size=%s "
        "diagnosis_device=%s signal_device=%s models=%s",
        args.mode,
        args.data_path,
        args.output_folder,
        args.batch_size,
        args.diagnosis_classifier_device,
        args.signal_processing_device,
        args.models or DEFAULT_MODELS,
    )
    main(args)

