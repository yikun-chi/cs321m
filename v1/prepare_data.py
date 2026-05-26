from pathlib import Path

from train import PROJECT_ROOT, prepare_cache


if __name__ == "__main__":
    prepare_cache(PROJECT_ROOT / "data" / "measurement_db", refresh=True)

