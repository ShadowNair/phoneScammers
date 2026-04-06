
import argparse
import json
import re
import wave
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TEXT_COLUMN = "transcript"
LABEL_COLUMN = "label"

DEFAULT_COLUMNS: Dict[str, object] = {
    "phone_number": "",
    "timestamp": "",
    "duration_sec": 0,
    "call_direction": "incoming",
    "in_contacts": 0,
    "hidden_number": 0,
    "region_mismatch": 0,
    "sim_age_days": 0,
    "prior_reports": 0,
    "repeated_calls_24h": 0,
    "unique_targets_24h": 0,
    "transcript": "",
    "audio_path": "",
}

NUMERIC_COLUMNS = [
    "duration_sec",
    "in_contacts",
    "hidden_number",
    "region_mismatch",
    "sim_age_days",
    "prior_reports",
    "repeated_calls_24h",
    "unique_targets_24h",
    "is_night_call",
    "has_suspicious_keywords",
    "keyword_hits",
    "urgency_hits",
    "money_hits",
    "authority_hits",
    "code_request_hits",
    "remote_access_hits",
    "digit_groups_count",
]

SUSPICIOUS_PATTERNS = {
    "urgency": [
        "срочно",
        "немедленно",
        "прямо сейчас",
        "не кладите трубку",
        "никому не говорите",
        "конфиденциально",
    ],
    "money": [
        "переведите деньги",
        "снимите деньги",
        "оформите кредит",
        "безопасный счет",
        "резервный счет",
        "защищенный счет",
        "перевод на карту",
    ],
    "authority": [
        "служба безопасности",
        "центральный банк",
        "следователь",
        "фсб",
        "полиция",
        "росфинмониторинг",
        "госуслуги",
        "оператор связи",
    ],
    "code_request": [
        "код из смс",
        "код подтверждения",
        "назовите код",
        "сообщите код",
        "продиктуйте код",
        "подтвердите код",
    ],
    "remote_access": [
        "установите приложение",
        "включите демонстрацию экрана",
        "удаленный доступ",
        "anydesk",
        "rustdesk",
        "teamviewer",
    ],
}

_VOSK_MODELS = {}


def normalize_text(text: object) -> str:
    text = str(text or "").lower().replace("ё", "е")
    text = re.sub(r"[^\w\s+]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_phrase_hits(text: str, phrases: List[str]) -> int:
    return sum(text.count(phrase) for phrase in phrases)


def get_hour(value: object) -> int:
    if not value:
        return -1
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return -1
    return int(dt.hour)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col, default in DEFAULT_COLUMNS.items():
        if col not in df.columns:
            df[col] = default

    raw_text = df[TEXT_COLUMN].fillna("").astype(str)
    norm_text = raw_text.map(normalize_text)
    df[TEXT_COLUMN] = norm_text

    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").fillna(0)
    for col in [
        "in_contacts",
        "hidden_number",
        "region_mismatch",
        "sim_age_days",
        "prior_reports",
        "repeated_calls_24h",
        "unique_targets_24h",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["hour"] = df["timestamp"].map(get_hour)
    df["is_night_call"] = df["hour"].apply(lambda x: 1 if x in {22, 23, 0, 1, 2, 3, 4, 5, 6} else 0)

    df["urgency_hits"] = norm_text.map(lambda x: count_phrase_hits(x, SUSPICIOUS_PATTERNS["urgency"]))
    df["money_hits"] = norm_text.map(lambda x: count_phrase_hits(x, SUSPICIOUS_PATTERNS["money"]))
    df["authority_hits"] = norm_text.map(lambda x: count_phrase_hits(x, SUSPICIOUS_PATTERNS["authority"]))
    df["code_request_hits"] = norm_text.map(lambda x: count_phrase_hits(x, SUSPICIOUS_PATTERNS["code_request"]))
    df["remote_access_hits"] = norm_text.map(lambda x: count_phrase_hits(x, SUSPICIOUS_PATTERNS["remote_access"]))
    df["keyword_hits"] = (
        df["urgency_hits"]
        + df["money_hits"]
        + df["authority_hits"]
        + df["code_request_hits"]
        + df["remote_access_hits"]
    )
    df["has_suspicious_keywords"] = (df["keyword_hits"] > 0).astype(int)
    df["digit_groups_count"] = norm_text.map(lambda x: len(re.findall(r"\b\d{3,}\b", x)))

    return df


def build_pipeline() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )

    text_pipeline = TfidfVectorizer(
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=5000,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLUMNS),
            ("txt", text_pipeline, TEXT_COLUMN),
        ]
    )

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", model),
        ]
    )


def get_vosk_model(model_path: str):
    try:
        from vosk import Model
    except ImportError as exc:
        raise RuntimeError("Не установлен пакет vosk. Установите: pip install vosk") from exc

    model_path = str(model_path)
    if model_path not in _VOSK_MODELS:
        _VOSK_MODELS[model_path] = Model(model_path)
    return _VOSK_MODELS[model_path]


def transcribe_wav(audio_path: str, vosk_model_path: str) -> str:
    try:
        from vosk import KaldiRecognizer
    except ImportError as exc:
        raise RuntimeError("Не установлен пакет vosk. Установите: pip install vosk") from exc

    model = get_vosk_model(vosk_model_path)

    with wave.open(audio_path, "rb") as wf:
        if wf.getnchannels() != 1:
            raise ValueError(f"{audio_path}: нужен mono WAV")
        if wf.getsampwidth() != 2:
            raise ValueError(f"{audio_path}: нужен WAV 16-bit PCM")
        if wf.getcomptype() != "NONE":
            raise ValueError(f"{audio_path}: нужен несжатый PCM WAV")

        rec = KaldiRecognizer(model, wf.getframerate())
        parts = []

        while True:
            data = wf.readframes(4000)
            if not data:
                break
            if rec.AcceptWaveform(data):
                chunk = json.loads(rec.Result()).get("text", "")
                if chunk:
                    parts.append(chunk)

        tail = json.loads(rec.FinalResult()).get("text", "")
        if tail:
            parts.append(tail)

    return " ".join(parts).strip()


def maybe_transcribe(df: pd.DataFrame, vosk_model_path: Optional[str]) -> pd.DataFrame:
    df = df.copy()
    if vosk_model_path is None or "audio_path" not in df.columns:
        return df

    transcripts = []
    for _, row in df.iterrows():
        current = str(row.get(TEXT_COLUMN, "") or "").strip()
        audio_path = str(row.get("audio_path", "") or "").strip()
        if current or not audio_path:
            transcripts.append(current)
            continue
        transcripts.append(transcribe_wav(audio_path, vosk_model_path))

    df[TEXT_COLUMN] = transcripts
    return df


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    model_df = pd.DataFrame(index=df.index)
    base_cols = list(DEFAULT_COLUMNS.keys())
    for col in base_cols:
        model_df[col] = df[col] if col in df.columns else DEFAULT_COLUMNS[col]
    for col in NUMERIC_COLUMNS:
        model_df[col] = df[col]
    model_df[TEXT_COLUMN] = df[TEXT_COLUMN]
    return model_df


def explain_row(row: pd.Series, threshold: float) -> str:
    reasons = []
    if row["prior_reports"] >= 1:
        reasons.append("на номер уже жаловались")
    if row["repeated_calls_24h"] >= 3:
        reasons.append("частые повторные звонки")
    if row["unique_targets_24h"] >= 10:
        reasons.append("массовый обзвон")
    if row["hidden_number"] == 1:
        reasons.append("скрытый номер")
    if row["region_mismatch"] == 1:
        reasons.append("регион номера не совпадает")
    if row["sim_age_days"] and row["sim_age_days"] < 30:
        reasons.append("слишком новая SIM")
    if row["keyword_hits"] >= 2:
        reasons.append("типичные мошеннические фразы")
    if row["code_request_hits"] > 0:
        reasons.append("запрос кода из СМС")
    if row["remote_access_hits"] > 0:
        reasons.append("попытка навязать удаленный доступ")
    if row["money_hits"] > 0:
        reasons.append("разговор о переводе денег")
    if row["authority_hits"] > 0:
        reasons.append("давление авторитетом")
    if row["scam_probability"] >= threshold and not reasons:
        reasons.append("комбинация слабых признаков дала высокий риск")
    return "; ".join(reasons) if reasons else "явных признаков мало"


def train_model(input_csv: str, model_out: str, threshold: float = 0.60) -> None:
    df = pd.read_csv(input_csv)
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"В CSV нет столбца {LABEL_COLUMN!r} с метками 0/1")

    df = extract_features(df)
    y = pd.to_numeric(df[LABEL_COLUMN], errors="raise").astype(int)
    X = build_model_frame(df)

    model = build_pipeline()

    if y.nunique() < 2 or len(df) < 20:
        model.fit(X, y)
        metrics = {"warning": "Слишком мало данных для честной валидации, модель обучена на всем наборе."}
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= threshold).astype(int)

        metrics = {
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "report": classification_report(y_test, pred, digits=3),
        }

    bundle = {
        "model": model,
        "threshold": threshold,
        "numeric_columns": NUMERIC_COLUMNS,
        "default_columns": list(DEFAULT_COLUMNS.keys()),
        "metrics": metrics,
    }
    joblib.dump(bundle, model_out)

    print(f"Модель сохранена в {model_out}")
    if "warning" in metrics:
        print(metrics["warning"])
    else:
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(metrics["report"])


def predict(input_csv: str, model_path: str, output_csv: str, vosk_model_path: Optional[str] = None) -> None:
    bundle = joblib.load(model_path)
    model: Pipeline = bundle["model"]
    threshold: float = bundle["threshold"]

    raw_df = pd.read_csv(input_csv)
    raw_df = maybe_transcribe(raw_df, vosk_model_path)
    df = extract_features(raw_df)
    X = build_model_frame(df)

    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)

    result = raw_df.copy()
    result["scam_probability"] = np.round(proba, 4)
    result["prediction"] = np.where(pred == 1, "scam", "normal")

    enriched = df.copy()
    enriched["scam_probability"] = proba
    result["reasons"] = enriched.apply(lambda row: explain_row(row, threshold), axis=1)

    result.to_csv(output_csv, index=False)
    print(f"Результат сохранен в {output_csv}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Определение телефонных мошеннических звонков по метаданным и тексту разговора."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_cmd = subparsers.add_parser("train", help="Обучить модель")
    train_cmd.add_argument("--input", required=True, help="Путь к CSV с размеченными звонками")
    train_cmd.add_argument("--model-out", default="scam_detector.joblib", help="Куда сохранить модель")
    train_cmd.add_argument("--threshold", type=float, default=0.60, help="Порог срабатывания")

    predict_cmd = subparsers.add_parser("predict", help="Сделать предсказание")
    predict_cmd.add_argument("--input", required=True, help="Путь к CSV со звонками")
    predict_cmd.add_argument("--model", required=True, help="Путь к файлу модели .joblib")
    predict_cmd.add_argument("--output", default="predictions.csv", help="Куда сохранить результат")
    predict_cmd.add_argument(
        "--vosk-model",
        default=None,
        help="Путь к модели Vosk. Нужен, если в CSV есть audio_path и пустой transcript.",
    )

    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()

    if args.command == "train":
        train_model(args.input, args.model_out, args.threshold)
    elif args.command == "predict":
        predict(args.input, args.model, args.output, args.vosk_model)


if __name__ == "__main__":
    main()
