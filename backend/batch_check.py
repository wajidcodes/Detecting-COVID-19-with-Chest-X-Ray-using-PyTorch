"""Batch check helpers for checking several chest X-rays at once.

This module is intentionally isolated from the FastAPI app in
``backend/main.py``. It does not import that app and it does not load the
model, so importing it has no heavy side effects and cannot create a
circular import.

Instead, the caller passes in a single-image predictor callable. The
predictor receives a filename and the raw uploaded file bytes (the same
bytes ``POST /predict`` reads from its single ``UploadFile``) and returns
a mapping with the same keys as the ``/predict`` response:
``predicted_class``, ``confidence`` (a percentage), and optionally
``probabilities`` (class name to percentage).

POST /predict/batch in backend/main.py wires this module to the
loaded model. This is an
educational project, not a medical diagnostic tool.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

# CLASSES is defined in src/dataset.py and imported by backend/main.py;
# this copy keeps the same names and order without importing that module.
# Note the space in "Viral Pneumonia".
CLASSES = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']

STATUS_OK = 'ok'
STATUS_ERROR = 'error'
DISCLAIMER = (
    'Research screening aid only. Grad-CAM zones are 2D attention mapped onto '
    'a 3D lung illustration, not CT segmentation or a clinical diagnosis.'
)

# A predictor for one image: (filename, raw file bytes) -> result mapping
# with the predicted_class / confidence / probabilities keys above.
SingleImagePredictor = Callable[[str, bytes], Mapping[str, Any]]


@dataclass
class BatchItem:
    """One uploaded X-ray waiting to be checked."""

    filename: str
    content: bytes


@dataclass
class BatchResultRow:
    """One row of batch results, ready to show in a results table."""

    filename: str
    predicted_class: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Dict[str, float] = field(default_factory=dict)
    status: str = STATUS_OK
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Return this row as a plain dict for a table or JSON response."""
        return {
            'filename': self.filename,
            'predicted_class': self.predicted_class,
            'confidence': self.confidence,
            'probabilities': dict(self.probabilities),
            'status': self.status,
            'error': self.error,
        }


def _row_from_prediction(filename, prediction):
    """Build a result row from one predictor response, checking its shape."""
    if not isinstance(prediction, Mapping):
        raise ValueError('Predictor must return a mapping.')

    predicted_class = prediction.get('predicted_class')
    if not isinstance(predicted_class, str) or not predicted_class:
        raise ValueError('Predictor result is missing predicted_class.')

    confidence = prediction.get('confidence')
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError('Predictor result is missing a numeric confidence.')

    raw_probabilities = prediction.get('probabilities') or {}
    if not isinstance(raw_probabilities, Mapping):
        raise ValueError('Predictor probabilities must be a mapping.')
    probabilities = {
        str(class_name): float(value)
        for class_name, value in raw_probabilities.items()
    }

    return BatchResultRow(
        filename=filename,
        predicted_class=predicted_class,
        confidence=float(confidence),
        probabilities=probabilities,
        status=STATUS_OK,
        error=None,
    )


def run_batch_check(items, predictor):
    """Check each item with ``predictor`` and return one row per item.

    Rows come back in input order. If checking one file fails, that file
    gets an error row and the rest of the batch still runs. An empty
    input list returns an empty list of rows.
    """
    if not callable(predictor):
        raise TypeError('predictor must be callable.')

    rows = []
    for item in items or []:
        filename = item.filename if isinstance(item.filename, str) else ''
        try:
            if not filename:
                raise ValueError('Filename is required.')
            if not item.content:
                raise ValueError('File is empty.')
            prediction = predictor(filename, item.content)
            rows.append(_row_from_prediction(filename, prediction))
        except Exception as exc:  # Keep going: one bad file, one error row.
            rows.append(
                BatchResultRow(
                    filename=filename or 'unknown file',
                    status=STATUS_ERROR,
                    error=str(exc) or exc.__class__.__name__,
                )
            )
    return rows


def summarize_batch_results(rows):
    """Count ok/error rows and successful predictions per class.

    Every known class starts at zero, so an empty batch returns a zero
    summary with all four classes present.
    """
    by_predicted_class = {class_name: 0 for class_name in CLASSES}
    ok_count = 0
    error_count = 0

    for row in rows or []:
        if row.status == STATUS_OK and row.predicted_class:
            ok_count += 1
            by_predicted_class[row.predicted_class] = (
                by_predicted_class.get(row.predicted_class, 0) + 1
            )
        else:
            error_count += 1

    return {
        'total': ok_count + error_count,
        'ok': ok_count,
        'error': error_count,
        'by_predicted_class': by_predicted_class,
    }


def batch_results_to_dicts(rows):
    """Turn result rows into plain dicts, ready for a results table."""
    return [row.to_dict() for row in rows or []]
