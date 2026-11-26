"""Read the explicitly supplied local credential without logging its contents."""
import os
from pathlib import Path
from common import ROOT


def load_deepseek_key(path=None):
    key=os.environ.get('DEEPSEEK_API_KEY')
    if key:
        return key
    credential_path=Path(path) if path else ROOT/'reader.local.env'
    for line in credential_path.read_text(encoding='utf-8-sig').splitlines():
        line=line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        name,value=line.split('=',1)
        name=name.strip().removeprefix('export ').strip()
        if name=='DEEPSEEK_API_KEY':
            value=value.strip().strip('"').strip("'")
            if value:
                return value
    raise RuntimeError('DEEPSEEK_API_KEY is not configured in the supplied environment file')
