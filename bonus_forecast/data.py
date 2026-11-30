"""Build the original study windows without reading held-out values during tuning."""
from hashlib import sha256, file_digest
from pathlib import Path

import numpy as np

from bai301_run.engine import SeriesWindows

SETTINGS = {"CONTEXT": 100, "HORIZON": 100, "TRAIN_STRIDE": 25, "EVAL_STRIDE": 100}
SERIES = {
    "mg": {
        "n": 50000, "validation_end": 42500, "evaluation_origins": 48,
        "file_sha": "f909027843f4c6e996aa563e7bf6ab8114ad7d20bfbf9a82ba7021d68fc0c0da",
        "training_validation_sha": "fb41a60c50ec0fb8a872a11dcf0f7d71102f231df3c4cb6b529cfb33b0eec6a7",
    },
    "electricity": {
        "n": 26304, "validation_end": 22358, "evaluation_origins": 38,
        "file_sha": "0ba4c7c1a531d6ca5f1cce7579791245b620362b60b5187365c36ca0307aea19",
        "training_validation_sha": "d336b8ab8067433d0f6633983150e9761a3d17fe674561e8c555d4787fdbd10a",
    },
}


def windows(path: Path, task: str, *, test: bool = False):
    specification = SERIES[task]
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    if source.shape != (specification["n"],) or source.dtype != np.dtype("<f4"):
        raise ValueError(f"Unexpected series format: {source.shape}, {source.dtype}")
    if test:
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != specification["file_sha"]:
                raise ValueError("Full-series SHA-256 mismatch")
        result = SeriesWindows(source, SETTINGS, "test", 48, eval_mode=True)
        if len(result.origins) != specification["evaluation_origins"]:
            raise ValueError("Unexpected test origin count")
        return result

    end = specification["validation_end"]
    available = source[:end]
    if sha256(available.tobytes()).hexdigest() != specification["training_validation_sha"]:
        raise ValueError("Training and validation prefix SHA-256 mismatch")
    # Preserve the frozen splitter's full-length boundaries without exposing the test values.
    values = np.full(source.shape, np.nan, dtype=np.float32)
    values[:end] = available
    training = SeriesWindows(values, SETTINGS, "train", 512)
    validation = SeriesWindows(values, SETTINGS, "val", 48, eval_mode=True)
    if (len(training.origins), len(validation.origins), validation.b) != (512, specification["evaluation_origins"], end):
        raise ValueError("Unexpected training or validation origins")
    return training, validation
