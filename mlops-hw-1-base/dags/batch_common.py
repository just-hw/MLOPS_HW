import hashlib
import json
import math
import os
import re
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import logging

FEATURES = ["age", "tenure_months", "monthly_spend", "support_tickets_30d"]
LIMITS = [(18, 100), (0, 240), (0, 10000), (0, 100)]
ARTIFACTS = Path(os.environ.get("BATCH_ARTIFACTS", "/opt/airflow/include/artifacts"))

logger = logging.getLogger(__name__)

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def save(value):
    content = canonical(value)
    sha = digest(content)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARTIFACTS, delete=False) as file:
        file.write(content)
        temporary = Path(file.name)
    temporary.replace(ARTIFACTS / f"{sha}.json")
    return {"sha256": sha}


def read(ref):
    sha = ref["sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError("Invalid artifact reference")
    content = (ARTIFACTS / f"{sha}.json").read_bytes()
    if digest(content) != sha:
        raise ValueError("Artifact checksum mismatch")
    return json.loads(content)


def business_date(explicit, interval_start):
    if explicit:
        return date.fromisoformat(explicit).isoformat()
    if interval_start is None:
        raise ValueError("business_date is required without a data interval")
    return interval_start.in_timezone("Europe/Moscow").to_date_string()


def validate_rows(rows, day):
    if len(rows) == 0:
        raise ValueError("Empty rows")

    ids = set()
    for i in range(len(rows)):
        c_id = rows[i]['customer_id']
        if not c_id:
            raise ValueError("Empty customer_id")
        if not isinstance(c_id, str):
            raise ValueError("customer_id is not str")
        if c_id in ids:
            raise ValueError("customer_id is not unique")
        if rows[i]['business_date'] != day:
            raise ValueError("business_date != day")
        for feature, limit in zip(FEATURES, LIMITS):
            value = rows[i][feature]
            if not type(value) in (float, int):
                raise ValueError("Wrong type")
            if not math.isfinite(value):
                raise ValueError("Not finite number")
            if not limit[0] <= value <= limit[1]:
                raise ValueError(f"Feature {feature} is out of limit {limit[0]}-{limit[1]} ({value})")
        ids.add(c_id)
    return rows




def validate_model(model):
    if model["feature_names"] != FEATURES:
        raise ValueError("Feature order mismatch")
    for field in ("mean", "scale", "weights"):
        if len(model[field]) != len(FEATURES):
            raise ValueError("Model dimensions mismatch")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in model[field]):
            raise ValueError("Invalid model coefficient")
    if any(v <= 0 for v in model["scale"]) or type(model["bias"]) not in (int, float) or not math.isfinite(model["bias"]):
        raise ValueError("Invalid model scale or bias")


def predict(rows, model):
    validate_model(model)
    matrix = np.asarray([[row[name] for name in FEATURES] for row in rows], dtype=np.float64)
    normalized = (matrix - np.asarray(model["mean"])) / np.asarray(model["scale"])
    logits = normalized @ np.asarray(model["weights"]) + model["bias"]
    scores = np.round(1 / (1 + np.exp(-np.clip(logits, -700, 700))), 8)
    return [{"customer_id": row["customer_id"], "score": float(score), "label": int(score >= 0.5)}
            for row, score in zip(rows, scores)]


def infer_batches(rows, model, batch_size):
    if not (type(batch_size) is int and 1 <= batch_size <= 1000):
        raise ValueError("batch_size is incorrect")
    results = []
    for i in range(0, len(rows), batch_size):
        cur_batch = rows[i:i + batch_size]
        results.extend(predict(cur_batch, model))
        logger.info(f"Batch {i // batch_size + 1}: {len(cur_batch)} rows")
    return results


def validate_predictions(predictions, expected_ids):
    if not len(predictions) == len(expected_ids):
        raise ValueError('Number of predictions is different from expected_ids')
    ids = set()
    for i in range(len(predictions)):
        c_id = predictions[i]['customer_id']
        if c_id in ids:
            raise ValueError("customer_id is not unique")
        value = predictions[i]["score"]
        label = predictions[i]['label']
        if not type(value) in (float, int):
            raise ValueError("Wrong score type")
        if not math.isfinite(value):
            raise ValueError("Score is not a finite number")
        if not 0 <= value <= 1:
            raise ValueError(f"Score is out of limit 0-1 ({value})")
        if not (type(label) is int):
            raise ValueError("Wrong label type")
        if not label in (0, 1):
            raise ValueError("Wrong label value")
        if not label == int(value >= 0.5):
            raise ValueError("Label and score don't match")


        ids.add(c_id)
    if not ids == set(expected_ids):
        raise ValueError("customer_id doesn't match expected_ids")




def replace_day(conn, day, model_version, predictions):
    if len(predictions) == 0:
        raise ValueError('Empty')
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (day + ":" + model_version, ),
            )
            cur.execute(
                "DELETE FROM predictions WHERE business_date = %s AND model_version = %s",
                (day, model_version),
            )
            for prediction in predictions:
                cur.execute(
                    """
                    INSERT INTO predictions
                        (business_date, model_version, customer_id, score, label)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        day,
                        model_version,
                        prediction["customer_id"],
                        prediction["score"],
                        prediction["label"],
                    ),
                )
