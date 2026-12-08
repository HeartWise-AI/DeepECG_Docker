import torch
import numpy as np
import pandas as pd
import os

from tqdm import tqdm
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    f1_score, 
    roc_curve
)
from utils.files_handler import XMLProcessor, NPYProcessor, ECGFileHandler, validate_signal_paths, single_lead_slots
from data.ecg_signal_dataset import create_signal_dataloader
from data.image_dataset import create_image_dataloader
from models import HeartWiseModelFactory
from utils.constants import (
    ECG_CATEGORIES,
    ECG_PATTERNS,
    BERT_THRESHOLDS,
    WCR_THRESHOLDS,
    WCR_COLUMN_CONVERSION,
    PTBXL_POWER_RATIO,
    SIGNAL,
    IMAGE
)
from utils.ecg_signal_processor import ECGSignalProcessor
from utils.echonext_preprocessing import EchoNextInputError
from utils.log_config import get_logger
from utils.error_collector import collect

logger = get_logger(__name__)

def compute_best_threshold(df_gt_col: pd.Series, df_pred_col: pd.Series) -> float:
    """
    Compute the best threshold using the Youden Index.

    Args:
        df_gt_col (pd.Series): Ground truth values for a specific column.
        df_pred_col (pd.Series): Predicted values for a specific column.

    Returns:
        float: The best threshold value.
    """
    fpr, tpr, roc_thresholds = roc_curve(df_gt_col, df_pred_col)
    
    # Compute Youden Index
    youden_index = tpr - fpr
    best_threshold = roc_thresholds[np.argmax(youden_index)]
    
    return float(best_threshold) # convert to float instead of numpy.float32

def compute_metrics_binary(df_gt: pd.DataFrame, df_pred: pd.DataFrame) -> dict:
    """
    Compute evaluation metrics for binary ECG classification.

    Args:
        df_gt (pd.DataFrame): Ground truth DataFrame with one column.
        df_pred (pd.DataFrame): Predicted probabilities DataFrame with one column.

    Returns:
        dict: A dictionary containing evaluation metrics.
    """    
    if df_gt.shape[1] != 1 or df_pred.shape[1] != 1:
        raise ValueError("Both df_gt and df_pred must have exactly one column each for binary classification.")

    # Extract the single column
    gt = df_gt.iloc[:, 0]
    pred = df_pred.iloc[:, 0]

    # Initialize metrics dictionary
    metrics = {
        "results": {
            "auc": np.nan,
            "auprc": np.nan,
            "f1": np.nan,
            "threshold": np.nan,
            "prevalence_gt %": np.nan,
            "prevalence_pred %": np.nan
        }
    }

    # Check if there are positive samples in ground truth
    if gt.sum() == 0:
        logger.warning("No positive samples in ground truth; metrics will be NaN.")
        return metrics

    try:
        # Compute ROC AUC
        metrics["results"]["auc"] = roc_auc_score(gt, pred)

        # Compute Average Precision (AUPRC)
        metrics["results"]["auprc"] = average_precision_score(gt, pred)

        # Compute Best Threshold
        best_threshold = compute_best_threshold(gt, pred)
        metrics["results"]["threshold"] = best_threshold

        # Compute F1 Score
        predictions_binary = (pred >= best_threshold).astype(int)
        metrics["results"]["f1"] = f1_score(gt, predictions_binary)

        # Compute Prevalence in Ground Truth
        metrics["results"]["prevalence_gt %"] = (gt.sum() / len(gt)) * 100

        # Compute Prevalence in Predictions
        metrics["results"]["prevalence_pred %"] = (predictions_binary.sum() / len(pred)) * 100

    except Exception as e:
        logger.error("Binary classification metrics failed: %s", e, exc_info=True)
    logger.debug("Computed metrics: %s", metrics)
    return metrics

def compute_metrics(df_gt: pd.DataFrame, df_pred: pd.DataFrame) -> dict:
    """
    Compute evaluation metrics for ECG classification.

    Args:
        df_gt (pd.DataFrame): Ground truth DataFrame.
        df_pred (pd.DataFrame): Predicted probabilities DataFrame.

    Returns:
        dict: A dictionary containing evaluation metrics for each category and column.
    """    
    # initialize metrics dictionary
    metrics = {}
    for cat in ECG_CATEGORIES:
        metrics[cat] = {
            "macro_auc": np.nan,
            "macro_auprc": np.nan,
            "macro_f1": np.nan,
            "micro_auc": np.nan,
            "micro_auprc": np.nan,
            "micro_f1": np.nan,
            "threshold": np.nan,
            "prevalence_gt %": np.nan,
            "prevalence_pred %": np.nan
        }
    for col in df_gt.columns:
        metrics[col] = {
            "auc": np.nan,
            "auprc": np.nan,
            "f1": np.nan,
            "threshold": np.nan,
            "prevalence_gt %": np.nan,
            "prevalence_pred %": np.nan
        }

    # Compute category metrics
    for category in ECG_CATEGORIES:
        # Get category columns
        category_columns = [
            col for col in ECG_CATEGORIES[category]
            if df_gt[col].sum() > 0 # filter out columns with no ground truth
        ]
                        
        # Skip category if no columns have ground truth
        if not category_columns:
            continue
            
        # Aggregate ground truth and predictions for the category
        category_gt = df_gt[category_columns]
        category_pred = df_pred[category_columns]

        # Compute macro auc and auprc metrics
        cat_auc_scores = []
        cat_auprc_scores = []
        macro_f1_scores = []
        for col in category_columns:
            # Compute metrics for each column
            col_auc = roc_auc_score(category_gt[col], category_pred[col])
            col_auprc = average_precision_score(category_gt[col], category_pred[col])
            col_threshold = compute_best_threshold(category_gt[col], category_pred[col])
            col_f1 = f1_score(category_gt[col], category_pred[col] >= col_threshold)
            metrics[col] = {
                "auc": col_auc,
                "auprc": col_auprc,
                "threshold": col_threshold,
                "f1": col_f1,
                "prevalence_gt %": category_gt[col].sum() / len(df_gt) * 100,
                "prevalence_pred %": (category_pred[col] >= col_threshold).sum() / len(df_pred) * 100,
            }
            
            # Append metrics to category metrics
            cat_auc_scores.append(col_auc)
            cat_auprc_scores.append(col_auprc)
            macro_f1_scores.append(col_f1)
            
        # Compute macro metrics
        cat_macro_auc = np.mean(cat_auc_scores)
        cat_macro_auprc = np.mean(cat_auprc_scores)
        cat_macro_f1 = np.mean(macro_f1_scores)
                    
        # Compute micro metrics
        ravel_categories_gt = category_gt.values.ravel()
        ravel_categories_pred = category_pred.values.ravel()
        micro_auc = roc_auc_score(
            ravel_categories_gt, 
            ravel_categories_pred, 
            average='micro'
        )
        micro_auprc = average_precision_score(
            ravel_categories_gt, 
            ravel_categories_pred, 
            average='micro'
        )
        best_micro_threshold = compute_best_threshold(ravel_categories_gt, ravel_categories_pred)
        cat_micro_f1 = f1_score(ravel_categories_gt, ravel_categories_pred >= best_micro_threshold, average='micro')                    
        
        # Compute Category Prevalence
        cat_prevalence_gt = ravel_categories_gt.sum() / len(ravel_categories_gt) * 100
        cat_prevalence_micro = (ravel_categories_pred >= best_micro_threshold).sum() / len(ravel_categories_pred) * 100
                        
        # Store Category Metrics
        metrics[category] = {
            "macro_auc":  cat_macro_auc,
            "macro_auprc": cat_macro_auprc,
            "macro_f1": cat_macro_f1,
            "micro_auc": micro_auc,
            "micro_auprc": micro_auprc,
            "micro_f1": cat_micro_f1,
            "threshold": best_micro_threshold,
            "prevalence_gt %": cat_prevalence_gt,
            "prevalence_pred %": cat_prevalence_micro
        }
        
    return metrics
 
def _log_wcr_threshold_warnings(df_probabilities: pd.DataFrame, sig_columns: list[str]) -> None:
    """Log warnings for WCR predictions that exceed MHI-trained thresholds."""
    if len(df_probabilities) == 0:
        return
    for col in sig_columns:
        pattern = col.replace("_sig_model", "")
        wcr_info = WCR_THRESHOLDS.get(pattern)
        if wcr_info is None or pattern in ECG_CATEGORIES:
            continue
        thresh = wcr_info.get("threshold")
        if thresh is None:
            logger.warning("WCR threshold for '%s' is unavailable (NaN in training data)", pattern)
            continue
        n_positive = (df_probabilities[col] >= thresh).sum()
        if n_positive > 0:
            pct = n_positive / len(df_probabilities) * 100
            logger.info(
                "WCR threshold check: %s — %d/%d (%.1f%%) above threshold %.4f",
                pattern, n_positive, len(df_probabilities), pct, thresh
            )


# Signals scaled together: the PTB-XL power scaling uses the mean spectrum of each batch.
PREPROCESSING_BATCH_SIZE = 10000


def load_model(model_name: str, device, hugging_face_api_key: str):
    """Create a model with the factory, in eval mode (no dropout). Image models set their own mode."""
    model = HeartWiseModelFactory.create_model(
        {
            'model_name': model_name,
            'map_location': torch.device(device),
            'hugging_face_api_key': hugging_face_api_key
        }
    )
    if getattr(model, 'input_type', SIGNAL) != IMAGE:
        model.model.eval()  # signal models and BERT must wrap a .model; one without it fails here, not silently
    return model


def predict_77_classes(model, model_name: str, ecg_tensor: torch.Tensor) -> torch.Tensor:
    """77-class probabilities in ECG_PATTERNS order (WCR outputs are reordered)."""
    sig_prob = model(ecg_tensor)
    if "wcr" in model_name.lower():
        sig_prob = sig_prob[:, WCR_COLUMN_CONVERSION]
    return sig_prob


class AnalysisPipeline:
    """Orchestrates ECG preprocessing (NPY/XML) and model-based analysis with metrics."""

    @staticmethod
    def preprocess_signals(ecg_signals_df: pd.DataFrame, n_workers: int, ref_lead: int = 0) -> pd.DataFrame:
        """Scale a batch of (2500, 12) signals to the PTB-XL spectral power, then remove line-noise peaks."""
        ecg_signal_processor = ECGSignalProcessor(ref_lead=ref_lead)
        logger.info("Scaling ECG signals...")
        scaled_signals_df = ecg_signal_processor.scale_ecg_signals(
            df=ecg_signals_df,
            power_ratio=PTBXL_POWER_RATIO
        )
        logger.info("Processing ECG signals...")
        return ecg_signal_processor.clean_and_process_ecg_leads(
            df=scaled_signals_df,
            max_workers=n_workers
        )

    @staticmethod
    def save_and_preprocess_data(
        df: pd.DataFrame,
        output_folder: str,
        preprocessing_folder: str,
        preprocessing_n_workers: int,
        errors: list[str] | None = None,
        single_lead: str | None = None,
    ) -> pd.DataFrame | None:
        """
        Preprocess ECG files from df (NPY or XML), scale and clean signals, and save as .base64.

        Decode each format separately within a batch, restoring input order before
        shared scaling/cleaning. Failed files are excluded and reported via errors.
        single_lead ('all', or lead names separated by commas) expands single-lead NPY files to 12 leads.
        Returns None if no data was successfully processed.
        """
        validate_signal_paths(df['ecg_path'])
        slots = single_lead_slots(single_lead)
        ref_lead = slots[0] if slots else 0
        batch_size = PREPROCESSING_BATCH_SIZE
        total_batches = (len(df) + batch_size - 1) // batch_size
        processed_df = pd.DataFrame()

        for batch_idx in range(total_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(df))
            
            logger.info("Processing batch %d/%d (%d records)", batch_idx + 1, total_batches, end_idx - start_idx)
            
            try:
                # Get batch of data
                batch_df = df.iloc[start_idx:end_idx].copy().reset_index(drop=True)
                
                extensions = batch_df['ecg_path'].map(lambda path: os.path.splitext(path)[1].lower())
                metadata_parts, signal_parts = [], []
                for extension, processor_type in (('.xml', XMLProcessor), ('.npy', lambda: NPYProcessor(single_lead))):
                    subset = batch_df[extensions == extension].copy()
                    if subset.empty:
                        continue
                    processor = processor_type()
                    try:
                        metadata, signals = processor.process_batch(
                            df=subset,
                            num_workers=preprocessing_n_workers,
                            preprocessing_folder=preprocessing_folder
                        )
                        # Keep homogeneous report paths unchanged; mixed reports must not overwrite.
                        report_folder = os.path.join(output_folder, f'batch_{batch_idx + 1}')
                        if extensions.nunique() > 1:
                            report_folder = os.path.join(report_folder, extension[1:])
                        processor.save_report(output_folder=report_folder)
                        failed = len(subset) - len(signals)
                        if failed:
                            collect(errors, "preprocessing",
                                    f"Batch {batch_idx + 1}: {failed} {extension} file(s) failed", None)
                        metadata_parts.append(metadata)
                        signal_parts.append(signals)
                    except Exception as e:
                        collect(errors, "preprocessing",
                                f"Batch {batch_idx + 1} {extension} processing failed", str(e))
                if not signal_parts:
                    continue
                # Sorting by the original batch positions keeps cohort scaling deterministic.
                batch_df = pd.concat(metadata_parts).sort_index()
                ecg_signals_df = pd.concat(signal_parts).sort_index()
                if len(ecg_signals_df) == 0:
                    collect(errors, "preprocessing", f"No valid signals in batch {batch_idx + 1}", None)
                    continue
                cleaned_signals_df = AnalysisPipeline.preprocess_signals(
                    ecg_signals_df, preprocessing_n_workers, ref_lead
                )
                
                logger.info("Saving processed signals...")
                for _, row in tqdm(cleaned_signals_df.iterrows(), total=len(cleaned_signals_df), desc="Saving signals"):
                    ECGFileHandler.save_ecg_signal(
                        ecg_signal=row['ecg_signal'],
                        filename=row['ecg_path']
                    )
                
                # Append processed batch
                # Only saved signals count as successfully preprocessed metadata.
                batch_df = batch_df[batch_df['ecg_path'].isin(cleaned_signals_df['ecg_path'])]
                processed_df = pd.concat([processed_df, batch_df], ignore_index=True)
                
                # Clear memory
                del ecg_signals_df, cleaned_signals_df, batch_df
                del metadata_parts, signal_parts, metadata, signals, subset
                
            except Exception as e:
                collect(errors, "preprocessing", f"Batch {batch_idx + 1} failed", str(e))
                continue
        if len(processed_df) == 0:
            collect(errors, "preprocessing", "No data was successfully processed", None)
            return None
        logger.info("Preprocessing complete: %d files", len(processed_df))
        return processed_df
              
    @staticmethod
    def run_analysis(
        df: pd.DataFrame,
        batch_size: int,
        diagnosis_classifier_device: int,
        signal_processing_device: int,
        signal_processing_model_name: str,
        diagnosis_classifier_model_name: str,
        hugging_face_api_key: str,
        errors: list[str] | None = None,
    ) -> tuple[dict | None, pd.DataFrame | None]:
        """
        Run inference and compute metrics. On failure, if errors is provided, append and return (None, None).
        """
        try:
            return AnalysisPipeline._run_analysis_impl(
                df=df,
                batch_size=batch_size,
                diagnosis_classifier_device=diagnosis_classifier_device,
                signal_processing_device=signal_processing_device,
                signal_processing_model_name=signal_processing_model_name,
                diagnosis_classifier_model_name=diagnosis_classifier_model_name,
                hugging_face_api_key=hugging_face_api_key,
                errors=errors,
            )
        except Exception as e:
            collect(errors, "analysis", "Run failed", f"model={signal_processing_model_name} error={e}")
            return None, None

    @staticmethod
    @torch.no_grad()
    def _run_analysis_impl(
        df: pd.DataFrame,
        batch_size: int,
        diagnosis_classifier_device: int,
        signal_processing_device: int,
        signal_processing_model_name: str,
        diagnosis_classifier_model_name: str,
        hugging_face_api_key: str,
        errors: list[str] | None = None,
    ) -> tuple[dict, pd.DataFrame]:
        """Internal implementation: load models, run inference, return (metrics, df_probabilities)."""
        signal_processing_model = load_model(
            signal_processing_model_name, signal_processing_device, hugging_face_api_key
        )

        if getattr(signal_processing_model, 'input_type', SIGNAL) == IMAGE:
            return AnalysisPipeline._run_image_analysis_impl(
                model=signal_processing_model,
                df=df,
                batch_size=batch_size,
                diagnosis_classifier_device=diagnosis_classifier_device,
                model_name=signal_processing_model_name,
                diagnosis_classifier_model_name=diagnosis_classifier_model_name,
                hugging_face_api_key=hugging_face_api_key,
            )

        if getattr(signal_processing_model, 'requires_raw_xml', False):
            return AnalysisPipeline._run_echonext_analysis_impl(
                model=signal_processing_model,
                df=df,
                batch_size=batch_size,
                errors=errors,
            )

        if "77" in signal_processing_model_name:
            # Load models
            diagnosis_classifier_model = load_model(
                diagnosis_classifier_model_name, diagnosis_classifier_device, hugging_face_api_key
            )
            
            # Compute bert diagnoses predictions
            predictions = []
            ground_truth = []
            probabities_rows = []
            logger.info("Creating dataloader (batch_size=%d)...", batch_size)
            dataloader = create_signal_dataloader(df, batch_size=batch_size, shuffle=False)
                        
            for batch in tqdm(dataloader, total=len(dataloader)):
                diagnosis = batch['diagnosis']
                ecg_tensor = batch['ecg_signal'].to(signal_processing_device)
                file_name = batch['file_name']

                # Create thresholds tensor
                current_batch_size = len(diagnosis)
                bert_thresholds_tensor = torch.zeros((current_batch_size, 77)).to(diagnosis_classifier_device)
                
                # Fill thresholds tensor
                for i, pattern in enumerate(ECG_PATTERNS):
                    bert_thresholds_tensor[:, i] = BERT_THRESHOLDS[pattern]['threshold']

                # Compute and create diagnosis gt tensor
                diag_prob = diagnosis_classifier_model(diagnosis)
                diag_binary = torch.where(diag_prob >= bert_thresholds_tensor, 1, 0)

                # Append batch data 
                sig_prob = predict_77_classes(signal_processing_model, signal_processing_model_name, ecg_tensor)
                        
                for i in range(len(diag_binary)):
                    ground_truth.append(diag_binary[i].detach().cpu().numpy())
                    predictions.append(sig_prob[i].detach().cpu().numpy())
                    probabities_rows.append([file_name[i]] + list(diag_prob[i].detach().cpu().numpy()) + list(sig_prob[i].detach().cpu().numpy()))
                            
            bert_columns = [f"{pattern}_bert_model" for pattern in ECG_PATTERNS]
            sig_columns = [f"{pattern}_sig_model" for pattern in ECG_PATTERNS]
            columns = ['file_name'] + bert_columns + sig_columns
            df_probabilities = pd.DataFrame(probabities_rows, columns=columns)

            # Apply WCR thresholds and log warnings for predictions above threshold
            if "wcr" in signal_processing_model_name.lower():
                _log_wcr_threshold_warnings(df_probabilities, sig_columns)

            # Skip metrics computation if only one ECG (requires multiple samples for AUC, F1, etc.)
            if len(ground_truth) <= 1:
                logger.warning("Skipping metrics computation: only %d ECG(s) provided", len(ground_truth))
                return {}, df_probabilities

            return compute_metrics(
                df_gt=pd.DataFrame(ground_truth, columns=ECG_PATTERNS),
                df_pred=pd.DataFrame(predictions, columns=ECG_PATTERNS)
            ), df_probabilities
        
        else:
            dataloader = create_signal_dataloader(df, batch_size=batch_size, shuffle=False)
            predictions = []
            ground_truth = []
            probabilities_rows = []
            with torch.no_grad():
                for batch in tqdm(dataloader, total=len(dataloader)):
                    diagnosis = batch['diagnosis'].unsqueeze(-1)
                    ecg_tensor = batch['ecg_signal'].to(signal_processing_device)
                    file_name = batch['file_name']      

                    sig_prob = signal_processing_model(ecg_tensor)

                    for i in range(len(sig_prob)):
                        predictions.append(sig_prob[i].detach().cpu().numpy())
                        ground_truth.append(diagnosis[i].detach().cpu().numpy())
                        probabilities_rows.append([file_name[i]] + list(diagnosis[i].detach().cpu().numpy()) + list(sig_prob[i].detach().cpu().numpy()))

            df_probabilities = pd.DataFrame(probabilities_rows, columns=['file_name', 'ground_truth', 'predictions'])

            # Skip metrics computation if only one ECG (requires multiple samples for AUC, F1, etc.)
            if len(ground_truth) <= 1:
                logger.warning("Skipping metrics computation: only %d ECG(s) provided", len(ground_truth))
                return {}, df_probabilities

            return compute_metrics_binary(
                df_gt=pd.DataFrame(ground_truth, columns=["ground_truth"]), 
                df_pred=pd.DataFrame(predictions, columns=["predictions"])
            ), df_probabilities

    @staticmethod
    def _run_echonext_analysis_impl(
        model,
        df: pd.DataFrame,
        batch_size: int,
        errors: list[str] | None = None,
    ) -> tuple[dict, pd.DataFrame]:
        """Run production EchoNext preprocessing and inference on raw MUSE XML rows."""
        output_names = list(model.output_names)
        if len(output_names) != 12 or output_names[-1] != 'shd':
            raise ValueError("EchoNext output labels do not match the production contract")

        rows = []
        labelled_ground_truth = []
        labelled_shd_predictions = []
        for start in tqdm(range(0, len(df), batch_size), desc="EchoNext batches"):
            waveforms, tabular, metadata = [], [], []
            for _, row in df.iloc[start:start + batch_size].iterrows():
                try:
                    waveform, features = model.preprocessor.preprocess_path(row['ecg_path'])
                except EchoNextInputError as error:
                    source_row = row.get('source_row', '?')
                    collect(
                        errors,
                        "analysis",
                        f"EchoNext input row {source_row} skipped",
                        str(error),
                    )
                    continue
                waveforms.append(waveform)
                tabular.append(features)
                metadata.append((row['file_name'], row['diagnosis']))
            if not waveforms:
                continue
            probabilities = model((torch.cat(waveforms), torch.cat(tabular))).detach().cpu().numpy()
            if probabilities.shape != (len(metadata), 12) or not np.isfinite(probabilities).all():
                raise ValueError("EchoNext returned invalid probabilities")
            if np.any(probabilities < 0) or np.any(probabilities > 1):
                raise ValueError("EchoNext returned probabilities outside [0, 1]")
            for (file_name, diagnosis), prediction in zip(metadata, probabilities):
                rows.append([file_name, diagnosis] + prediction.tolist())
                if pd.notna(diagnosis):
                    labelled_ground_truth.append(int(diagnosis))
                    labelled_shd_predictions.append(float(prediction[-1]))

        columns = ['file_name', 'ground_truth'] + output_names
        df_probabilities = pd.DataFrame(rows, columns=columns)
        if len(labelled_ground_truth) <= 1:
            logger.warning(
                "Skipping EchoNext SHD metrics: %d labelled ECG(s)", len(labelled_ground_truth)
            )
            return {}, df_probabilities
        return compute_metrics_binary(
            df_gt=pd.DataFrame({'ground_truth': labelled_ground_truth}),
            df_pred=pd.DataFrame({'shd': labelled_shd_predictions}),
        ), df_probabilities

    @staticmethod
    def _log_skipped_pages(model_name: str, n_rows: int, n_done: int) -> None:
        """Warn (count only: no path) about the rows the image DataLoader left out."""
        if n_done < n_rows:
            logger.warning("%s: %d PDF row(s) without a readable ECG skipped "
                           "(listed in unreadable_images_*.csv)", model_name, n_rows - n_done)

    @staticmethod
    def _run_image_analysis_impl(
        model,
        df: pd.DataFrame,
        batch_size: int,
        diagnosis_classifier_device: int,
        model_name: str,
        diagnosis_classifier_model_name: str,
        hugging_face_api_key: str,
    ) -> tuple[dict, pd.DataFrame]:
        """
        Inference with an image model (DeepECG-PNG) on ECG page images.

        The outputs have the signal models' columns. Unlike the signal models, rows without a
        label are kept (inference only): every row gets probabilities, and metrics are
        computed on the labelled rows only. For the 77 classes the
        ground truth comes from the report text through the BERT classifier, as for the signal
        models; rows without report text get probabilities only (BERT is not loaded at all when
        no row has text).

        Args:
            model: The image model (input_type == IMAGE).
            df: DataFrame with diagnosis, ecg_path (image) and file_name columns.

        Returns:
            (metrics, df_probabilities)
        """
        is_77 = "77" in model_name
        dataloader = create_image_dataloader(
            df, preprocessing=model.preprocessing, batch_size=batch_size, text_labels=is_77
        )
        logger.info("Running %s on %d images (batch_size=%d)...", model_name, len(df), batch_size)

        if is_77:
            if list(model.output_names) != list(ECG_PATTERNS):
                raise ValueError(f"{model_name}: output labels differ from ECG_PATTERNS")
            has_text = df['diagnosis'].notna() & df['diagnosis'].astype(str).str.strip().ne('')
            diagnosis_classifier_model = None
            if has_text.any():
                # Match the signal pipeline: BERT in eval mode (no dropout) as deterministic
                # 77-class ground truth for the image model.
                diagnosis_classifier_model = load_model(
                    diagnosis_classifier_model_name, diagnosis_classifier_device, hugging_face_api_key
                )
            bert_thresholds = np.array([BERT_THRESHOLDS[pattern]['threshold'] for pattern in ECG_PATTERNS])
            probabilities_rows, ground_truth, predictions = [], [], []
            with torch.no_grad():
                for batch in tqdm(dataloader, total=len(dataloader)):
                    if batch is None:      # no row of the batch loaded (PDFs without a readable ECG)
                        continue
                    sig_prob = model(batch['ecg_signal']).detach().cpu().numpy()
                    texts = list(batch['diagnosis'])
                    bert_prob = np.full_like(sig_prob, np.nan)
                    with_text = [i for i, text in enumerate(texts) if text.strip()]
                    if diagnosis_classifier_model is not None and with_text:
                        diag_prob = diagnosis_classifier_model([texts[i] for i in with_text])
                        bert_prob[with_text] = diag_prob.detach().cpu().numpy()
                        for i in with_text:
                            ground_truth.append((bert_prob[i] >= bert_thresholds).astype(int))
                            predictions.append(sig_prob[i])
                    for i, file_name in enumerate(batch['file_name']):
                        probabilities_rows.append([file_name] + list(bert_prob[i]) + list(sig_prob[i]))

            bert_columns = [f"{pattern}_bert_model" for pattern in ECG_PATTERNS]
            sig_columns = [f"{pattern}_sig_model" for pattern in ECG_PATTERNS]
            df_probabilities = pd.DataFrame(probabilities_rows, columns=['file_name'] + bert_columns + sig_columns)
            AnalysisPipeline._log_skipped_pages(model_name, len(df), len(df_probabilities))

            if len(ground_truth) <= 1:
                logger.warning("Skipping 77-class metrics: %d ECG(s) with report text", len(ground_truth))
                return {}, df_probabilities
            df_gt = pd.DataFrame(ground_truth, columns=ECG_PATTERNS)
            df_pred = pd.DataFrame(predictions, columns=ECG_PATTERNS)
            # Labels without a probe (NaN probabilities) are left out of every metric:
            # compute_metrics skips labels with no positive ground truth.
            no_head = [c for c in ECG_PATTERNS if df_pred[c].isna().all()]
            df_gt[no_head] = 0
            df_pred[no_head] = 0.0
            return compute_metrics(df_gt=df_gt, df_pred=df_pred), df_probabilities

        probabilities_rows = []
        with torch.no_grad():
            for batch in tqdm(dataloader, total=len(dataloader)):
                if batch is None:          # no row of the batch loaded (PDFs without a readable ECG)
                    continue
                sig_prob = model(batch['ecg_signal']).detach().cpu().numpy()[:, 0]
                labels = batch['diagnosis'].detach().cpu().numpy()
                for i, file_name in enumerate(batch['file_name']):
                    probabilities_rows.append([file_name, labels[i], float(sig_prob[i])])
        df_probabilities = pd.DataFrame(probabilities_rows, columns=['file_name', 'ground_truth', 'predictions'])
        AnalysisPipeline._log_skipped_pages(model_name, len(df), len(df_probabilities))

        labelled = df_probabilities[df_probabilities['ground_truth'].notna()]
        if len(labelled) <= 1:
            logger.warning("Skipping metrics: %d labelled ECG(s)", len(labelled))
            return {}, df_probabilities
        return compute_metrics_binary(
            df_gt=labelled[['ground_truth']].astype(int),
            df_pred=labelled[['predictions']]
        ), df_probabilities
