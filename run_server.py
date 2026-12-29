"""
Punto de entrada estable para el servidor FastAPI del bot de trading.
Evita la expansión de comodines de Click en Windows cuando se usa --reload
y excluye carpetas de investigación/tests/caché para que trabajar en pruebas
no reinicie el servidor en vivo.
"""
from pathlib import Path
import uvicorn

BASE_DIR = Path(__file__).resolve().parent


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[str(BASE_DIR)],
        reload_includes=["*.py"],
        reload_excludes=[
            "research/*",
            "research\\*",
            "tests/*",
            "tests\\*",
            ".venv/*",
            ".venv\\*",
            "data_cache/*",
            "data_cache\\*",
            "reports/*",
            "reports\\*",
        ],
        log_level="info",
    )
