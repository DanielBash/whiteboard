"""Запуск приложения электронной доски."""

import sys
import traceback
from pathlib import Path


def _log_path():
    for arg in sys.argv[1:]:
        if arg.startswith("--check-stream="):
            return Path(arg.split("=", 1)[1])
    return None


if __name__ == "__main__":
    log_file = _log_path()
    try:
        if log_file is not None:
            log_file.write_text("boot\n", encoding="utf-8")
        from client.main import Board, main

        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        if log_file is not None:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(traceback.format_exc())
            raise SystemExit(1)
        raise
