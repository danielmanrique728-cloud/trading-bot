# Bot de Trading de Precisión — MetaTrader 5 (RoboForex)

Bot de trading algorítmico en Python conectado directamente a **MetaTrader 5 (MT5)** con **Panel Web Local** en español, **Modo Dual (Copiloto / Automático)**, **Escudo Gratuito de Noticias y Calendario Económico**, y **Filtro opcional de IA (Gemini API)**.

> **Importante:** Este proyecto está diseñado para practicar y validar estrategias en **cuenta Demo con dinero ficticio**. Nunca operes dinero real sin comprender los riesgos ni arriesgues capital que no puedas permitirte perder.

---

## Requisitos Mínimos

* **Sistema operativo:** Windows 10 u 11 (64-bit) *(requerido por la librería oficial de `MetaTrader5`)*
* **Python 3.12 (64-bit):** El instalador `INSTALAR.bat` intenta instalarlo automáticamente con `winget`, o puedes bajarlo de https://www.python.org/downloads/release/python-31210/ (marcando **"Add python.exe to PATH"**).
* **Cuenta Demo en RoboForex** (u otro bróker compatible con MetaTrader 5).
* **MetaTrader 5 para Windows** instalado y conectado a tu cuenta Demo.

---

## Guía Paso a Paso para Instalar en Cualquier PC

### Paso 1: Crear cuenta Demo en RoboForex
1. Entra a https://www.roboforex.com/es/ y regístrate con tu correo electrónico.
2. En el Área de Miembros, crea una cuenta **Demo** con estos parámetros:
   * **Plataforma:** `MetaTrader 5`
   * **Tipo de cuenta:** `Demo Pro`
   * **Moneda:** `USD`
   * **Saldo inicial:** `500` (o el monto ficticio que quieras practicar)
   * **Apalancamiento:** `1:500`
3. Guarda los 3 datos que te dará RoboForex: **Número de cuenta (Login)**, **Contraseña** y **Servidor** (para `MT5 Demo Pro` es **`RoboForex-Pro`**).

### Paso 2: Descargar y configurar MetaTrader 5
1. Desde tu Área de Miembros de RoboForex, haz clic en **"Descargar terminal"** e instala **MetaTrader 5 para Windows**.
2. Abre MetaTrader 5 y conecta tu cuenta Demo:
   * Ve a **File → Login to Trade Account** (*Archivo → Conectarse a la cuenta de trading*).
   * Ingresa tu **Login**, **Password** y selecciona el servidor **`RoboForex-Pro`**.
   * Confirma que abajo a la derecha aparezcan las **barras verdes** de conexión y en la pestaña **Trade** salga tu saldo de **500.00 USD**.
3. **Activa el permiso para trading automático (obligatorio):**
   * Ve a **Tools → Options → Expert Advisors** (*Herramientas → Opciones → Asesores Expertos*).
   * Marca **"Allow algorithmic trading"** (*Permitir trading algorítmico*) y dale **OK**.
   * En la barra superior de MT5, haz clic en el botón **Algo Trading** hasta que quede en **verde**.

### Paso 3: Instalar el Bot (en 1 clic)
1. Descarga o clona esta carpeta del proyecto en tu computadora.
2. Haz doble clic en **`INSTALAR.bat`**.
   * Esto detecta (o instala) Python 3.12, crea el entorno virtual `.venv`, instala `MetaTrader5`, `pandas`, `numpy`, `FastAPI`, `uvicorn` y `httpx`, y crea tu `config.json` inicial.

### Paso 4: Iniciar el Bot y abrir el Panel de Control
1. Asegúrate de tener **MetaTrader 5 abierto** y con **Algo Trading en verde**.
2. Haz doble clic en **`INICIAR_BOT.bat`**.
3. Se abrirá automáticamente tu navegador en **http://127.0.0.1:8000**.
4. En el panel:
   * Elige **Modo Copiloto** (te avisa con alerta sonora y tarjeta explicada en español para aprobar con 1 clic) o **Modo Automático** (opera solo).
   * Haz clic en **"Iniciar Bot"**.

---

## Estrategias Incluidas (Validadas con Backtesting In-Sample + Out-Of-Sample)

Puedes cambiar de estrategia con 1 clic en la sección **Configuración del Bot**:

1. **`Preset M15 Rápido` — Intradía Rápido M15: Pullback + VWAP**
   * Marco `M15/H1`, operaciones promedio de ~2–3 horas (~9–11 ops/semana).
   * Enfocada en los 8 activos de spread mínimo (`.USTECHCash`, `.US500Cash`, `.US30Cash`, `BTCUSD`, `ETHUSD`, `XAUUSD`, `EURUSD`, `USDJPY`) con filtro horario de liquidez (Londres/NY).
2. **`Preset H1` — Precisión H1: Squeeze + Ruptura**
   * Marco `H1/H4`, operaciones más selectivas (~2–3 ops/semana) y menor drawdown.
   * Incluye acciones de EE. UU. (`NVDA`, `AAPL`, `GOOGL`, `AMZN`, `MSFT`, `CSCO`, `ORCL`, `KO`, `PYPL`, `BAC`, `INTC` — solo compras) + `BTCUSD`, `ETHUSD`, `.USTECHCash`, `.US500Cash`.
3. **Conservador H1: Pullback Institucional** y **Combinado H1**.

---

## Escudos de Seguridad Integrados

* **Stop Loss y Take Profit automáticos** en el servidor del bróker en el 100% de las órdenes.
* **Tamaño de lote dinámico por porcentaje** (`1%` de riesgo por defecto): escala automáticamente si cambias de \$500 a \$50 o a cualquier otro saldo.
* **Límite de correlación por sector:** máximo **1 operación abierta por sector** (1 acción, 1 cripto, 1 índice, 1 divisa, 1 metal).
* **Freno de Emergencia Diario (*Kill Switch*):** pausa el bot automáticamente si pierde `-3%` en el día o acumula 3 pérdidas seguidas.
* **Escudo Gratuito de Noticias y Calendario Macro (`$0`):**
  * Bloquea nuevas entradas ±30 minutos antes y después de eventos de alto impacto de EE. UU. (FOMC, CPI, NFP, etc.).
  * Lee titulares RSS en vivo (Yahoo Finance / Google News) y bloquea compras si detecta alertas negativas graves.
* **Filtro opcional con IA (Gemini API):** desactivado por defecto (`$0`); si pegas tu API Key de Google AI Studio en el panel, Gemini revisa los indicadores + titulares en vivo antes de aprobar cada señal.
* **Botón rojo de Emergencia:** pausa el bot y cierra todas las posiciones abiertas en 1 clic.

---

## Estructura del Proyecto

```text
trading_bot/
├── INSTALAR.bat            # Instalador automático en 1 clic para Windows
├── INICIAR_BOT.bat         # Inicia el servidor local y abre el panel web
├── app.py                  # Servidor FastAPI (http://127.0.0.1:8000)
├── bot_runner.py           # Ciclo en segundo plano (Copiloto / Automático + Escudos)
├── engine_strategy.py      # Motor multi-temporal (M15/H1 y H1/H4)
├── strategy.py             # Indicadores técnicos y cálculo seguro de lotes
├── mt5_bridge.py           # Puente seguro hacia MetaTrader 5
├── news_engine.py          # Escudo de calendario macro USD + lector de noticias RSS gratis
├── ai_filter.py            # Filtro opcional de segunda opinión con Gemini API
├── diagnostico_mt5.py      # Script de solo lectura para inspeccionar símbolos y spreads del bróker
├── static/index.html       # Panel web interactivo en español
├── config.example.json     # Plantilla de configuración (config.json no se sube a Git)
├── requirements.txt        # Librerías Python requeridas
└── research/               # Scripts históricos de backtesting e investigación cuantitativa
```

---

## Cómo Colaborar y Actualizar el Código con GitHub

1. **Primera vez (quien recibe el proyecto):**
   ```powershell
   git clone https://github.com/TU_USUARIO/TU_REPOSITORIO.git
   cd TU_REPOSITORIO
   ```
   Luego ejecuta `INSTALAR.bat` y `INICIAR_BOT.bat`.

2. **Bajar actualizaciones nuevas del equipo (en cualquier momento):**
   ```powershell
   git pull
   ```
   *(Tu `config.json` personal y tus claves API están protegidos en `.gitignore` y nunca se sobrescriben ni se suben a GitHub).*

3. **Subir mejoras que hagas:**
   ```powershell
   git add .
   git commit -m "Describe tu mejora aqui"
   git push
   ```
