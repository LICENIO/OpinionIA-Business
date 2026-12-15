"""Persistencia local de análisis, sin servicios externos."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

class Historial:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS analisis (id INTEGER PRIMARY KEY, registrado TEXT NOT NULL, contenido TEXT NOT NULL)')

    def guardar(self, rows):
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany('INSERT INTO analisis(registrado,contenido) VALUES (?,?)', [(now,json.dumps(r,ensure_ascii=False,allow_nan=False)) for r in rows])

    def leer(self):
        with closing(sqlite3.connect(self.path)) as db:
            return [dict(json.loads(content), ID=id, Registrado=stamp) for id,stamp,content in db.execute('SELECT id,registrado,contenido FROM analisis ORDER BY id')]

    def limpiar(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('DELETE FROM analisis')
