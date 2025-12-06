
import logging
from pathlib import Path
def setup_logger(level: str = "INFO", log_dir: Path = Path("./outputs/logs"), filename: str = "run.log"):
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("tester"); logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False; logger.handlers = []
    fh = logging.FileHandler(log_dir / filename, encoding="utf-8"); ch = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    fh.setFormatter(fmt); ch.setFormatter(fmt); logger.addHandler(fh); logger.addHandler(ch)
    logger.info(f"Logger initialised at level={level}, file={log_dir/filename}"); return logger
