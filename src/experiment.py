"""ЛР 3, вариант 9. Few-shot классификация новостей с Qwen3 и E5."""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

DATASET = "data-silence/rus_news_classifier"
ENCODER = "intfloat/multilingual-e5-small"
LLM = "Qwen/Qwen3-1.7B"
LABELS = ["climate", "conflicts", "culture", "economy", "gloss", "health",
          "politics", "science", "society", "sports", "travel"]
RUSSIAN = ["Климат", "Конфликты", "Культура", "Экономика", "Светская хроника",
           "Здоровье", "Политика", "Наука и технологии", "Общество", "Спорт", "Путешествия"]
CATEGORY_WORDS = ["climate", "conflict", "culture", "economy", "gossip", "health",
                  "politics", "science", "society", "sport", "travel"]
CATEGORY_DESCRIPTIONS = ["climate and weather/environment", "armed conflicts and crime",
                         "culture, art and history", "economy, finance and business",
                         "celebrity gossip and sensational human interest", "health and medicine",
                         "politics and diplomacy", "science and technology", "society and everyday public affairs",
                         "sports and competitions", "travel and tourism"]
METHODS = {"zero": "Zero-shot", "random": "Случайные", "fixed": "Фиксированные",
           "nearest": "Ближайшие E5"}


def save_json(path, value):
    """Сохраняет объект в JSON с русскими символами.
    
    Сначала записывает временный файл, затем заменяет целевой, чтобы при
    прерывании записи ранее сохранённый результат оставался целым."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def normalize(text):
    """Приводит текст к форме для поиска дубликатов.
    
    Убирает пробелы по краям, объединяет пробельные символы и приводит
    регистр к единой форме. Возвращает строку для сравнения записей."""
    return re.sub(r"\s+", " ", text.strip()).casefold()


def balanced_sample(frame, per_class, seed):
    """Формирует воспроизводимую выборку с равным числом новостей каждого класса.
    
    Из каждой группы выбирает до per_class записей с заданным seed,
    затем перемешивает общий результат и сбрасывает индексы строк."""
    groups = [part.sample(n=min(per_class, len(part)), random_state=seed)
              for _, part in frame.groupby("label", sort=True)]
    return pd.concat(groups).sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare_data(out, args):
    """Загружает данные, выполняет EDA и подготавливает независимые выборки.
    
    Проверяет метки, пустые строки, дубликаты и пересечения train/test.
    Исключает отдельную пробную выборку из итогового теста. Сохраняет
    статистику, графики и CSV. Возвращает обучающий пул и тестовую таблицу."""
    local = ROOT / "downloads" / "data"
    files = {split: local / f"{split}-00000-of-00001.parquet" for split in ("train", "test")}
    if all(path.is_file() for path in files.values()):
        dataset = {split: pd.read_parquet(path) for split, path in files.items()}
    else:
        dataset = {split: frame.to_pandas() for split, frame in load_dataset(DATASET).items()}
    tables = []
    for split in ("train", "test"):
        frame = dataset[split].rename(columns={"news": "text", "labels": "label"})
        frame = frame[["text", "label"]].copy()
        frame["split"] = split
        frame["row_id"] = [f"{split}-{i}" for i in range(len(frame))]
        tables.append(frame)
    raw = pd.concat(tables, ignore_index=True)
    valid = raw.dropna(subset=["text", "label"]).copy()
    valid["key"] = valid["text"].apply(normalize)
    valid = valid[valid["key"].ne("")].copy()
    valid["label"] = valid["label"].astype(int)
    if set(valid["label"]) != set(range(len(LABELS))):
        raise ValueError("Неожиданный набор меток датасета")
    valid["chars"] = valid["text"].str.len()
    valid["words"] = valid["text"].str.split().str.len()
    counts = valid.groupby(["label", "split"]).size().unstack(fill_value=0)
    counts.index = [LABELS[i] for i in counts.index]
    counts.to_csv(out / "class_counts.csv")
    train_raw, test_raw = (valid[valid["split"].eq(split)] for split in ("train", "test"))
    overlap = set(train_raw["key"]) & set(test_raw["key"])
    conflicting = set(valid.groupby("key")["label"].nunique().loc[lambda s: s > 1].index)
    clean_train = train_raw[~train_raw["key"].isin(conflicting)].drop_duplicates("key")
    clean_test = test_raw[~test_raw["key"].isin(conflicting | overlap)].drop_duplicates("key")
    # Модель получает только начало статьи: одинаковые входные отрывки тоже исключаются.
    clean_train = clean_train.assign(excerpt=clean_train["key"].str[:args.text_chars])
    clean_test = clean_test.assign(excerpt=clean_test["key"].str[:args.text_chars])
    prefix_overlap = set(clean_train["excerpt"]) & set(clean_test["excerpt"])
    before_train, before_test = len(clean_train), len(clean_test)
    clean_train = clean_train.drop_duplicates("excerpt")
    clean_test = clean_test[~clean_test["excerpt"].isin(prefix_overlap)].drop_duplicates("excerpt")
    pool = balanced_sample(clean_train, args.pool_per_class, args.seed)
    # Отдельная пробная часть (20 на класс) применялась для проверки формата ответа.
    pilot = balanced_sample(clean_test, 20, args.seed + 1)
    test_candidates = clean_test[~clean_test["row_id"].isin(pilot["row_id"])]
    test = balanced_sample(test_candidates, args.test_per_class, args.seed + 2)
    assert not set(pool["key"]) & set(test["key"])
    assert not set(pool["excerpt"]) & set(test["excerpt"])
    assert not set(pilot["row_id"]) & set(test["row_id"])
    assert len(set(test["label"])) == len(LABELS)

    info = {
        "dataset": DATASET, "splits": {split: len(dataset[split]) for split in dataset},
        "raw_rows": len(raw), "valid_rows": len(valid), "empty_or_missing": len(raw) - len(valid),
        "duplicates": int(valid.duplicated("key").sum()),
        "duplicate_train": int(train_raw.duplicated("key").sum()),
        "duplicate_test": int(test_raw.duplicated("key").sum()),
        "overlap_unique_texts": len(overlap), "conflicting_unique_texts": len(conflicting),
        "prefix_overlap_unique": len(prefix_overlap),
        "prefix_removed_train": before_train - len(clean_train), "prefix_removed_test": before_test - len(clean_test),
        "chars": {k: float(v) for k, v in valid["chars"].describe(percentiles=[.5, .9, .95]).items()},
        "words": {k: float(v) for k, v in valid["words"].describe(percentiles=[.5, .9, .95]).items()},
        "clean_train": len(clean_train), "clean_test": len(clean_test),
        "pool_size": len(pool), "test_size": len(test), "seed": args.seed,
        "pilot_size": len(pilot),
        "text_chars": args.text_chars,
        "truncated_test": int((test["chars"] > args.text_chars).sum()),
        "truncated_pool": int((pool["chars"] > args.text_chars).sum()),
        "test_class_counts": {LABELS[int(k)]: int(v) for k, v in test["label"].value_counts().items()},
    }
    save_json(out / "eda.json", info)
    pool[["row_id", "label", "text"]].to_csv(out / "pool.csv", index=False, encoding="utf-8-sig")
    test[["row_id", "label", "text"]].to_csv(out / "test.csv", index=False, encoding="utf-8-sig")
    pilot[["row_id", "label"]].to_csv(out / "pilot_ids.csv", index=False, encoding="utf-8-sig")
    ax = counts[["train", "test"]].plot(kind="bar", stacked=True, figsize=(10, 4.5), color=["#32639a", "#e5a84c"])
    ax.set(title="Распределение классов исходного датасета", ylabel="Число новостей", xlabel="Категория")
    plt.xticks(rotation=35, ha="right"); plt.tight_layout(); plt.savefig(out / "classes.png", dpi=160); plt.close()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(valid["chars"], bins=np.geomspace(max(1, valid["chars"].min()), valid["chars"].max() + 1, 50), color="#32639a")
    ax.set_xscale("log")
    ax.axvline(args.text_chars, color="#c45436", linestyle="--", label=f"Лимит {args.text_chars} символов")
    ax.set(title="Длина текстов в символах", xlabel="Длина (логарифмическая шкала)", ylabel="Число новостей")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "lengths.png", dpi=160); plt.close(fig)
    print(f"EDA: {len(raw)} исходных строк, пул {len(pool)}, тест {len(test)}", flush=True)
    return pool, test


class Embedder:
    def __init__(self, device):
        """Загружает токенизатор и encoder Multilingual E5-small.
        
        Использует локальные веса при их наличии, иначе получает модель
        с Hugging Face. Переносит её на device и включает режим оценки."""
        self.device = device
        source = ROOT / "downloads" / "e5"
        source = str(source) if (source / "model.safetensors").exists() else ENCODER
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModel.from_pretrained(source).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts, prefix, batch_size=32):
        """Вычисляет нормализованные 384-мерные векторы для списка текстов.
        
        Добавляет префикс query: или passage:, обрабатывает тексты пакетами.
        Усредняет векторы токенов с учётом маски заполнения и выполняет
        L2-нормализацию. Возвращает массив NumPy размера число текстов × 384."""
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [prefix + text for text in texts[start:start + batch_size]]
            data = self.tokenizer(batch, padding=True, truncation=True, max_length=512,
                                  return_tensors="pt").to(self.device)
            hidden = self.model(**data).last_hidden_state
            mask = data["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors.append(F.normalize(pooled, p=2, dim=1).cpu().numpy())
        return np.concatenate(vectors)


def shortened(text, limit):
    """Объединяет пробельные символы и оставляет первые limit символов текста."""
    return re.sub(r"\s+", " ", text.strip())[:limit]


def prompt(text, examples):
    """Составляет диалог для Few-shot классификации новости.
    
    Системное сообщение задаёт категории. Каждая пара из examples
    содержит текст новости и числовую метку известного класса.
    Последнее сообщение содержит новую новость, которую предстоит оценить."""
    categories = "\n".join(f"{word}: {description}" for word, description in zip(CATEGORY_WORDS, CATEGORY_DESCRIPTIONS))
    instruction = ("Classify the Russian news article by its main topic. Output only one English category word. "
                   "Valid categories:\n" + categories)
    messages = [{"role": "system", "content": instruction}]
    for example_text, label in examples:
        messages.extend([{"role": "user", "content": f"News: {example_text}"},
                         {"role": "assistant", "content": f"Category: {CATEGORY_WORDS[label]}"}])
    messages.append({"role": "user", "content": f"News: {text}"})
    return messages


class Classifier:
    def __init__(self, device):
        """Подготавливает Qwen3 и токены допустимых названий категорий.
        
        Выбирает локальные веса или Hugging Face, включает режим оценки.
        На CUDA использует float16. Проверяет, что каждый вариант ответа
        с ведущим пробелом представлен ровно одним токеном."""
        self.device = device
        source = ROOT / "downloads" / "qwen"
        source = str(source) if (source / "model-00002-of-00002.safetensors").exists() else LLM
        self.tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=dtype).to(device).eval()
        self.label_ids = [self.tokenizer.encode(" " + word, add_special_tokens=False) for word in CATEGORY_WORDS]
        if any(len(ids) != 1 for ids in self.label_ids):
            raise RuntimeError("Ожидался один токен на название категории")
        self.label_ids = [ids[0] for ids in self.label_ids]

    @torch.inference_mode()
    def classify(self, conversations):
        """Определяет категории для пакета подготовленных диалогов.
        
        Применяет шаблон Qwen без рассуждений и дописывает Category:.
        Берёт логиты следующего токена только для 11 допустимых классов.
        Возвращает списки индексов классов и относительных оценок уверенности.
        Softmax здесь нормируется среди кандидатов, поэтому оценка уверенности
        сама по себе не гарантирует правильность ответа."""
        texts = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False) + "\nCategory:" for m in conversations]
        data = self.tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
        logits = self.model(**data, use_cache=False, logits_to_keep=1).logits[:, -1, self.label_ids].float()
        scores = torch.softmax(logits, dim=-1)
        return scores.argmax(dim=-1).cpu().tolist(), scores.max(dim=-1).values.cpu().tolist()


def selected_indices(method, k, row_index, fixed, rankings, pool_size, seed):
    """Возвращает индексы k примеров из обучающего пула.
    
    zero даёт пустой список, fixed использует один общий набор,
    random — воспроизводимый случайный набор для текущей новости,
    nearest — первые k индексов рейтинга семантической близости."""
    if method == "zero":
        return []
    if method == "fixed":
        return fixed[:k]
    if method == "random":
        return random.Random(seed + row_index).sample(range(pool_size), min(11, pool_size))[:k]
    return rankings[row_index, :k].tolist()


def evaluate(out, args, pool, test, device):
    """Выполняет все условия эксперимента на одной тестовой выборке.
    
    Вычисляет эмбеддинги E5 и рейтинги соседей, затем загружает Qwen3.
    Сравнивает zero-shot и три способа подбора при заданных k.
    При нехватке видеопамяти уменьшает размер пакета и повторяет попытку.
    После каждого условия сохраняет предсказания, затем параметры запуска.
    Возвращает таблицу ответов модели по всем завершённым условиям."""
    pool_texts = [shortened(t, args.text_chars) for t in pool["text"]]
    test_texts = [shortened(t, args.text_chars) for t in test["text"]]
    print("Загрузка E5 и поиск соседей...", flush=True)
    embedder = Embedder(device)
    passages = embedder.encode(pool_texts, "passage: ")
    queries = embedder.encode(test_texts, "query: ")
    similarity = queries @ passages.T
    rankings = np.argsort(-similarity, axis=1, kind="stable")
    np.save(out / "pool_embeddings.npy", passages)
    np.save(out / "test_embeddings.npy", queries)
    del embedder
    if device == "cuda":
        torch.cuda.empty_cache()
    print("Загрузка Qwen3...", flush=True)
    classifier = Classifier(device)
    fixed_rng = random.Random(args.seed)
    classes = list(range(len(LABELS)))
    fixed_rng.shuffle(classes)
    fixed = [fixed_rng.choice(np.flatnonzero(pool["label"].to_numpy() == label).tolist()) for label in classes]
    conditions = [("zero", 0)] + [(method, k) for k in args.shots for method in ("random", "fixed", "nearest")]
    predictions_path = out / "predictions.csv"
    rows = []
    test_labels = test["label"].tolist()
    test_ids = test["row_id"].tolist()
    pool_labels = pool["label"].tolist()
    pool_ids = pool["row_id"].tolist()
    print(f"Условия: {conditions}; {len(test)} новостей на каждое", flush=True)
    for method, k in conditions:
        start_time = time.perf_counter()
        batch_size = args.batch_size
        index = 0
        condition_rows = []
        while index < len(test):
            stop = min(index + batch_size, len(test))
            indices = [selected_indices(method, k, i, fixed, rankings, len(pool), args.seed + 10)
                       for i in range(index, stop)]
            messages = [prompt(test_texts[i], [(pool_texts[j], pool_labels[j]) for j in selected])
                        for i, selected in zip(range(index, stop), indices)]
            try:
                labels, scores = classifier.classify(messages)
            except torch.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size //= 2
                torch.cuda.empty_cache()
                print(f"Снижение размера batch до {batch_size}", flush=True)
                continue
            for i, selected, prediction, score in zip(range(index, stop), indices, labels, scores):
                condition_rows.append({"method": method, "k": k, "row_id": test_ids[i],
                                       "true": test_labels[i], "prediction": prediction,
                                       "confidence": score,
                                       "example_ids": " ".join(pool_ids[j] for j in selected),
                                       "example_labels": " ".join(LABELS[pool_labels[j]] for j in selected),
                                       "similarity_mean": float(np.mean(similarity[i, selected])) if selected else None})
            index = stop
            if index % 20 == 0 or index == len(test):
                print(f"{method} k={k}: {index}/{len(test)}", flush=True)
        elapsed = time.perf_counter() - start_time
        for row in condition_rows:
            row["condition_seconds"] = elapsed
        rows.extend(condition_rows)
        pd.DataFrame(rows).to_csv(predictions_path, index=False, encoding="utf-8-sig")
        accuracy = accuracy_score(test_labels, [row["prediction"] for row in condition_rows])
        print(f"{method} k={k}: accuracy={accuracy:.4f}, {elapsed:.1f} с", flush=True)
    save_json(out / "run.json", {"dataset": DATASET, "encoder": ENCODER, "llm": LLM,
              "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
              "torch": torch.__version__, "conditions": conditions, "seed": args.seed,
              "pool_size": len(pool), "test_size": len(test), "text_chars": args.text_chars})
    return pd.DataFrame(rows)


def analyze(out, predictions):
    """Рассчитывает метрики и формирует графики по фактическим предсказаниям.
    
    Для каждого условия сохраняет accuracy, macro-F1, время и близость
    примеров. Выбирает лучшее условие по macro-F1 и accuracy, сохраняет
    ошибочные новости, отчёт по классам и матрицу ошибок."""
    rows = []
    for (method, k), group in predictions.groupby(["method", "k"], sort=False):
        true, pred = group["true"], group["prediction"]
        rows.append({"method": method, "k": int(k), "n": len(group),
                     "accuracy": accuracy_score(true, pred),
                     "macro_f1": f1_score(true, pred, labels=list(range(11)), average="macro", zero_division=0),
                     "seconds": group["condition_seconds"].iloc[0],
                     "mean_similarity": group["similarity_mean"].mean()})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    best = metrics.sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
    best_rows = predictions[(predictions["method"] == best["method"]) & (predictions["k"] == best["k"])]
    report = classification_report(best_rows["true"], best_rows["prediction"], labels=list(range(11)),
                                   target_names=LABELS, output_dict=True, zero_division=0)
    save_json(out / "best_classification_report.json", report)
    test = pd.read_csv(out / "test.csv")
    errors = best_rows[best_rows["true"] != best_rows["prediction"]].merge(test[["row_id", "text"]], on="row_id")
    errors.to_csv(out / "best_errors.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(best_rows["true"], best_rows["prediction"], labels=list(range(11)))
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(out / "confusion.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    zero = metrics[metrics["method"] == "zero"].iloc[0]
    colors = {"random": "#a77247", "fixed": "#737b82", "nearest": "#32639a"}
    for ax, metric, title in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1")):
        for method in colors:
            part = metrics[metrics["method"] == method].sort_values("k")
            ax.plot([0, *part["k"]], [zero[metric], *part[metric]], marker="o", label=METHODS[method], color=colors[method])
        ax.set(title=title, xlabel="Число примеров k", ylim=(0, 1))
        ax.grid(alpha=.22); ax.legend(fontsize=8)
    axes[0].set_ylabel("Значение метрики")
    fig.tight_layout(); fig.savefig(out / "quality.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    img = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(11), yticks=range(11), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Предсказание", ylabel="Истинный класс", title=f"Матрица ошибок: {METHODS[best['method']]}, k={int(best['k'])}")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(11):
        for j in range(11):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=9)
    fig.colorbar(img, ax=ax, shrink=.75); fig.tight_layout(); fig.savefig(out / "confusion.png", dpi=160); plt.close(fig)
    print(metrics.to_string(index=False), flush=True)


def main():
    """Обрабатывает параметры командной строки и запускает исследование.
    
    Проверяет размеры выборок и значения k, устанавливает seed,
    выбирает CUDA или CPU и готовит данные. Параметр --eda-only
    ограничивает запуск разведочным анализом данных."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pool-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=20)
    parser.add_argument("--text-chars", type=int, default=900)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--eda-only", action="store_true")
    args = parser.parse_args()
    if not all(1 <= k <= len(LABELS) for k in args.shots) or len(set(args.shots)) != len(args.shots):
        parser.error("--shots: различные значения от 1 до 11")
    if min(args.pool_per_class, args.test_per_class, args.batch_size, args.text_chars) < 1:
        parser.error("Размеры выборок, batch и ограничение длины должны быть положительными")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Устройство: {device}; PyTorch: {torch.__version__}", flush=True)
    pool, test = prepare_data(args.out, args)
    if not args.eda_only:
        predictions = evaluate(args.out, args, pool, test, device)
        analyze(args.out, predictions)


if __name__ == "__main__":
    main()
