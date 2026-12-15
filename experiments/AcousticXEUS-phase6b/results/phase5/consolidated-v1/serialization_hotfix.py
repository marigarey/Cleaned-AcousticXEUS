import json
from pathlib import Path

import numpy as np
from scripts import phase5_recognition as phase5


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    raise TypeError(
        f"Unsupported JSON type: {type(value)!r}"
    )


def safe_write(path, obj):
    path = Path(path)
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=json_default,
        )
    )

    temp.replace(path)


phase5.write = safe_write

if __name__ == "__main__":
    phase5.main()
