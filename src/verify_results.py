"""Проверяет согласованность выборок, выбора примеров, эмбеддингов и метрик."""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent / "results"


def main():
    """Проверяет согласованность сохранённых данных и результатов эксперимента."""
    run = json.loads((ROOT / "run.json").read_text(encoding="utf-8"))
    pool, test = [pd.read_csv(ROOT / f"{name}.csv") for name in ("pool", "test")]
    predictions = pd.read_csv(ROOT / "predictions.csv", keep_default_na=False)
    metrics = pd.read_csv(ROOT / "metrics.csv")
    pool_embeddings = np.load(ROOT / "pool_embeddings.npy")
    test_embeddings = np.load(ROOT / "test_embeddings.npy")
    assert len(pool) == run["pool_size"] and len(test) == run["test_size"]
    assert pool.row_id.str.startswith("train-").all()
    assert test.row_id.str.startswith("test-").all()
    assert pool.row_id.is_unique and test.row_id.is_unique
    assert not set(pd.read_csv(ROOT / "pilot_ids.csv").row_id) & set(test.row_id)
    pool_texts = pool.text.str.strip().str.split().str.join(" ").str.casefold()
    test_texts = test.text.str.strip().str.split().str.join(" ").str.casefold()
    assert not set(pool_texts) & set(test_texts)
    assert not set(pool_texts.str[: run["text_chars"]]) & set(
        test_texts.str[: run["text_chars"]]
    )
    assert len(set(test.label)) == 11 and test.label.value_counts().nunique() == 1
    assert pool_embeddings.shape == (len(pool), 384) and test_embeddings.shape == (
        len(test),
        384,
    )
    assert np.allclose(np.linalg.norm(pool_embeddings, axis=1), 1, atol=1e-5)
    assert np.allclose(np.linalg.norm(test_embeddings, axis=1), 1, atol=1e-5)
    assert (
        predictions.prediction.between(0, 10).all()
        and predictions.true.between(0, 10).all()
    )
    assert predictions.confidence.between(0, 1).all()
    assert len(predictions) == len(test) * len(run["conditions"])
    assert len(metrics) == len(run["conditions"])
    expected_labels = dict(zip(test.row_id, test.label))
    pool_index = {row_id: i for i, row_id in enumerate(pool.row_id)}
    test_index = {row_id: i for i, row_id in enumerate(test.row_id)}
    similarity = test_embeddings @ pool_embeddings.T
    ranking = np.argsort(-similarity, axis=1, kind="stable")
    fixed_rng = random.Random(run["seed"])
    classes = list(range(11))
    fixed_rng.shuffle(classes)
    fixed = [
        fixed_rng.choice(np.flatnonzero(pool.label.to_numpy() == label).tolist())
        for label in classes
    ]
    for method, k in run["conditions"]:
        group = predictions[predictions.method.eq(method) & predictions.k.eq(k)]
        assert set(group.row_id) == set(test.row_id) and group.row_id.is_unique
        assert group.true.tolist() == [expected_labels[id_] for id_ in group.row_id]
        if method == "fixed":
            assert group.example_ids.nunique() == 1
        for prediction in group.itertuples():
            ids = prediction.example_ids.split()
            assert len(ids) == k and len(set(ids)) == k
            example_indices = [pool_index[id_] for id_ in ids]
            if method == "nearest":
                assert (
                    example_indices
                    == ranking[test_index[prediction.row_id], :k].tolist()
                )
            if method == "fixed":
                assert example_indices == fixed[:k]
            if method == "random":
                expected = random.Random(
                    run["seed"] + 10 + test_index[prediction.row_id]
                ).sample(range(len(pool)), min(11, len(pool)))[:k]
                assert example_indices == expected
            if k:
                assert np.isclose(
                    float(prediction.similarity_mean),
                    similarity[test_index[prediction.row_id], example_indices].mean(),
                )
        row = metrics[metrics.method.eq(method) & metrics.k.eq(k)].iloc[0]
        assert np.isclose(row.accuracy, accuracy_score(group.true, group.prediction))
        assert np.isclose(
            row.macro_f1,
            f1_score(
                group.true,
                group.prediction,
                average="macro",
                labels=list(range(11)),
                zero_division=0,
            ),
        )
        print(
            f"OK {method}, k={k}: {len(group)} предсказаний; accuracy={row.accuracy:.4f}"
        )
    best = metrics.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
    group = predictions[predictions.method.eq(best.method) & predictions.k.eq(best.k)]
    matrix = pd.read_csv(ROOT / "confusion.csv", index_col=0).to_numpy()
    assert np.array_equal(
        matrix, confusion_matrix(group.true, group.prediction, labels=list(range(11)))
    )
    assert (
        len(pd.read_csv(ROOT / "best_errors.csv"))
        == (group.true != group.prediction).sum()
    )
    for filename in ("classes.png", "lengths.png", "quality.png", "confusion.png"):
        assert (ROOT / filename).stat().st_size > 1000
    print(
        f"УСПЕХ: {len(predictions)} предсказаний, {len(metrics)} условий, 11 классов; все метрики пересчитаны."
    )


if __name__ == "__main__":
    main()
