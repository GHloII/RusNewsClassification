"""Загрузка больших публичных файлов весов по HTTP-диапазонам с проверкой SHA-256."""

import concurrent.futures
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "downloads"
FILES = [
    ("e5", "intfloat/multilingual-e5-small", "model.safetensors", 470641600,
     "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"),
    ("qwen", "Qwen/Qwen3-1.7B", "model-00002-of-00002.safetensors", 622329984,
     "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"),
    ("qwen", "Qwen/Qwen3-1.7B", "model-00001-of-00002.safetensors", 3441185608,
     "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
]
CHUNK = 32 * 1024 * 1024


def sha256(path):
    """Вычисляет SHA-256 файла для проверки целостности скачанных весов.
    
    Читает данные через файловый объект и возвращает шестнадцатеричную
    строку, которую можно сравнить с контрольной суммой издателя."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def transfer_part(url, partial, start, end):
    """Скачивает один диапазон байтов файла весов и записывает его на место.
    
    Проверяет код HTTP 206 и точное число полученных байтов. Копирует
    часть в заранее выделенный файл по смещению start, удаляет временный
    файл части и возвращает start для отметки о завершении."""
    chunk_file = partial.with_name(f"{partial.name}.{start}.part")
    length = end - start + 1
    result = subprocess.run(["curl.exe", "-L", "-f", "-sS", "--retry", "4", "--retry-delay", "2",
                             "--max-time", "180", "--range", f"{start}-{end}", "-o", str(chunk_file),
                             "-w", "%{http_code}", f"{url}&part={start}"], capture_output=True, text=True)
    if result.returncode or result.stdout.strip() != "206" or chunk_file.stat().st_size != length:
        raise RuntimeError(f"Ошибка диапазона {start}-{end}: {result.stderr} {result.stdout}")
    with partial.open("r+b", buffering=0) as destination, chunk_file.open("rb") as source:
        destination.seek(start)
        while data := source.read(1024 * 1024):
            destination.write(data)
    chunk_file.unlink()
    return start


def download(folder, repository, filename, length, digest):
    """Загружает файл весов по частям с возобновлением и проверкой целостности.
    
    Пропускает уже проверенный файл. Сохраняет список готовых диапазонов,
    скачивает оставшиеся параллельно и сверяет итоговый SHA-256.
    После успешной проверки переименовывает сборку в целевой файл."""
    target = ROOT / folder / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == length and sha256(target) == digest:
        print(f"{filename}: уже проверен", flush=True)
        return
    partial = target.with_suffix(".ranges")
    state = target.with_suffix(".ranges.json")
    if not partial.exists() or partial.stat().st_size != length or not state.exists():
        with partial.open("wb") as handle:
            handle.truncate(length)
        state.write_text("[]", encoding="utf-8")
    completed = set(json.loads(state.read_text(encoding="utf-8")))
    ranges = [(start, min(start + CHUNK, length) - 1) for start in range(0, length, CHUNK)]
    url = f"https://huggingface.co/{repository}/resolve/main/{filename}?download=true"
    pending = [(start, end) for start, end in ranges if start not in completed]
    print(f"{filename}: {len(completed)}/{len(ranges)} частей", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(transfer_part, url, partial, start, end) for start, end in pending]
        for future in concurrent.futures.as_completed(futures):
            completed.add(future.result())
            state.write_text(json.dumps(sorted(completed)), encoding="utf-8")
            print(f"{filename}: {len(completed)}/{len(ranges)}", flush=True)
    actual = sha256(partial)
    if actual != digest:
        raise RuntimeError(f"SHA-256 не совпадает: {filename}: {actual}")
    partial.replace(target)
    state.unlink()
    print(f"{filename}: SHA-256 подтверждён", flush=True)


if __name__ == "__main__":
    for file in FILES:
        download(*file)
