import tmt.util.validation as validation

import json
from typing import Any, Literal

# jsons

def read_json(path: validation.FilePath) -> Any:
    with open(path) as file:
        with validation.trycatch(json.JSONDecodeError, f'invalid json in path \'{path}\'', True):
            return json.load(file)

def write_json(path: validation.FilePath, obj: Any, exclusive: bool = False) -> Any:
    with open(path, 'x' if exclusive else 'w') as file:
        json.dump(obj, file, indent = 4)
        file.write('\n')

    return obj

def append_jsonl(path: validation.FilePath, row: Any) -> Any:
    with open(path, 'a') as file:
        file.write(json.dumps(row) + '\n')

    return row

# timestamp

def stamp(mode: Literal['iso', 'file']):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)

    match mode:
        case 'iso': return now.isoformat()
        case 'file': return now.strftime('%Y%m%dT%H%M%S.%fZ')