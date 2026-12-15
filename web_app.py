"""Entrada para alojamiento web; historial separado por visitante."""
import os
from pathlib import Path
import runpy
import hashlib
import json
import uuid

root=Path(__file__).resolve().parent
models=root/'modelos_finales'
manifest=models/'BETO.partes.json'
if manifest.exists() and not (models/'BETO.pt').exists():
    info=json.loads(manifest.read_text())
    target=models/f'BETO.{uuid.uuid4().hex}.tmp'
    digest=hashlib.sha256()
    try:
        with target.open('wb') as output:
            for part in info['parts']:
                with (models/part).open('rb') as source:
                    while block:=source.read(1024*1024):
                        digest.update(block)
                        output.write(block)
        if digest.hexdigest()!=info['sha256']:
            raise RuntimeError('El archivo del modelo está incompleto o dañado.')
        target.replace(models/'BETO.pt')
    finally:
        target.unlink(missing_ok=True)

os.environ['OPINIONIA_WEB']='1'
os.environ.setdefault('OPINIONIA_MODELS',str(Path(__file__).resolve().parent/'modelos_finales'))
runpy.run_path(str(Path(__file__).resolve().parent/'app.py'),run_name='__main__')
