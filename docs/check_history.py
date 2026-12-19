from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[1]
rows=(root/'docs/history.sha256').read_text(encoding='utf-8').splitlines()
for row in rows:
    key,name=row.split("  ",1)
    if hashlib.sha256((root/name).read_bytes()).hexdigest()!=key:
        raise ValueError(name)
print(len(rows),"historical files match")
