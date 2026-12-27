import time
from contextlib import contextmanager


@contextmanager
def profile(label: str):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    print(f"[lazyframe] {label}: {elapsed:.4f}s")
