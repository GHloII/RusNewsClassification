"""Интерактивная демонстрация динамического подбора примеров."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from experiment import Classifier, Embedder, LABELS, ROOT, RUSSIAN, prompt, shortened


def main():
    """Запускает интерактивную классификацию произвольных новостей.
    
    Загружает сохранённый пул, эмбеддинги и ограничения эксперимента,
    затем E5 и Qwen3. Для каждого текста выбирает k ближайших примеров,
    показывает категорию и найденные новости. --text выполняет один запрос,
    а при вводе с клавиатуры пустая строка завершает программу."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="Текст новости в кавычках; без параметра используется ввод с клавиатуры")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", default=str(ROOT / "results"))
    args = parser.parse_args()
    from pathlib import Path
    out = Path(args.out)
    settings = json.loads((out / "eda.json").read_text(encoding="utf-8"))
    pool = pd.read_csv(out / "pool.csv")
    embeddings = np.load(out / "pool_embeddings.npy")
    if not 1 <= args.k <= min(11, len(pool)):
        parser.error("--k должен быть от 1 до 11")
    if len(embeddings) != len(pool):
        raise ValueError("Массив эмбеддингов не соответствует сохранённому пулу")
    limit = settings["text_chars"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = Embedder(device)
    classifier = Classifier(device)
    print(f"Модели загружены на {device}. Число примеров: {args.k}", flush=True)
    while True:
        text = args.text if args.text is not None else input("\nВведите новость (пустая строка — выход): ").strip()
        if not text:
            break
        excerpt = shortened(text, limit)
        query = embedder.encode([excerpt], "query: ")[0]
        similarities = embeddings @ query
        indices = np.argsort(-similarities, kind="stable")[:args.k]
        examples = [(shortened(pool.iloc[j]["text"], limit), int(pool.iloc[j]["label"])) for j in indices]
        predictions, confidence = classifier.classify([prompt(excerpt, examples)])
        label = predictions[0]
        print(f"Категория: {RUSSIAN[label]} ({LABELS[label]})")
        print(f"Относительная уверенность среди 11 вариантов: {confidence[0]:.1%}")
        print("Ближайшие примеры:")
        for i, j in enumerate(indices, start=1):
            example_text, example_label = examples[i - 1]
            print(f"{i}. {RUSSIAN[example_label]}, косинус {similarities[j]:.3f}. {example_text[:140]}…")
        if args.text is not None:
            break


if __name__ == "__main__":
    main()
