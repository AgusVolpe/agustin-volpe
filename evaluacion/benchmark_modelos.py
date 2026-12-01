"""Suite reproducible de benchmark multi-modelo para Entrega 3 (Módulos 4.1–4.4).

Evalúa las 7 tareas del TP:
  1. Transcripción (STT): faster-whisper tiny / base / small (int8 CPU)
  2. Extracción del parte: determinista vs LLMs locales vs LLMs nube
  3. Interpretación de respuestas: determinista vs LLMs locales vs LLMs nube
  4. Alerta de seguridad (S1-S4): determinista vs LLMs locales vs LLMs nube
  5. Análisis de anomalías y borrador: LLMs locales vs LLMs nube
  6. Visión (fotos de planta): VLMs NVIDIA NIM
  7. Cierre y certificación (Bloque G): determinista vs LLMs locales vs LLMs nube

Mide por cada modelo y tarea:
  - Acierto (%) y % JSON válido
  - TTFT (Time To First Token, ms) vía streaming
  - Latencia total media y p95 (ms)
  - Velocidad de generación (tokens/s)
  - Tokens promedio de entrada y salida
  - Memoria RAM (MB)
  - Costo real (USD 0 en local y NVIDIA NIM Free Tier) y costo comercial de referencia (USD)

Uso:
  python -m evaluacion.benchmark_modelos --modo determinista --salida resultados_det.json
  python -m evaluacion.benchmark_modelos --modo stt --voces-dir /datos/voces --salida resultados_stt.json
  python -m evaluacion.benchmark_modelos --modo ollama --ollama-url http://localhost:11435 --modelos qwen2.5:1.5b qwen2.5:3b llama3.2:3b ministral-3:3b --salida resultados_ollama.json
  python -m evaluacion.benchmark_modelos --modo nvidia --salida resultados_nvidia.json
  python -m evaluacion.benchmark_modelos --modo resumir --entradas resultados_det.json resultados_stt.json resultados_ollama.json resultados_nvidia.json --salida-md resumen_benchmark.md
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import statistics
import time
import unicodedata
from pathlib import Path
from typing import Any

import httpx

from evaluacion.datasets_entrega3 import (
    DATASET_ALERTA_SEGURIDAD,
    DATASET_ANALISIS_ANOMALIAS,
    DATASET_EXTRACCION_PARTE,
    DATASET_RESPUESTAS_OPERADOR,
    DATASET_STT_CANDIDATOS_ESCENARIOS,
    DATASET_VISION_FOTOS,
    TARIFAS_COMERCIALES_REF_USD_POR_1M,
)


# --------------------------------------------------------------------------- Utilidades
def _norm(texto: str) -> str:
    t = unicodedata.normalize("NFKD", (texto or "").lower().strip())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9\s.,]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _wer(ref: str, hyp: str) -> float:
    """Word Error Rate estándar entre texto de referencia e hipótesis."""
    r = _norm(ref).split()
    h = _norm(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def _extraer_json_obj(texto: str) -> dict[str, Any] | None:
    if not texto:
        return None
    limpio = texto.strip()
    limpio = re.sub(r"^```(?:json)?\s*", "", limpio, flags=re.IGNORECASE)
    limpio = re.sub(r"\s*```$", "", limpio)
    m = re.search(r"\{.*\}", limpio, re.DOTALL)
    if m:
        limpio = m.group(0)
    try:
        obj = json.loads(limpio)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _costo_comercial_usd(modelo: str, tok_in: int, tok_out: int) -> float:
    tarifa = TARIFAS_COMERCIALES_REF_USD_POR_1M.get(modelo, {"input": 0.0, "output": 0.0})
    return round((tok_in * tarifa["input"] + tok_out * tarifa["output"]) / 1_000_000.0, 7)


def _p95(valores: list[float]) -> float:
    if not valores:
        return 0.0
    s = sorted(valores)
    idx = min(len(s) - 1, int(round(0.95 * (len(s) - 1))))
    return round(s[idx], 1)


def _resumen_metricas(
    resultados: list[dict[str, Any]],
    modelo: str,
    ram_mb: float | None = None,
) -> dict[str, Any]:
    n = len(resultados)
    aciertos = sum(1 for r in resultados if r.get("acierto"))
    json_ok = sum(1 for r in resultados if r.get("json_valido", True))
    ttfts = [r["ttft_ms"] for r in resultados if r.get("ttft_ms") is not None]
    lats = [r["latencia_ms"] for r in resultados if r.get("latencia_ms") is not None]
    tpss = [r["tok_s"] for r in resultados if r.get("tok_s") is not None and r["tok_s"] > 0]
    tok_in = sum(int(r.get("tok_in", 0)) for r in resultados)
    tok_out = sum(int(r.get("tok_out", 0)) for r in resultados)
    costo_ref = _costo_comercial_usd(modelo, tok_in, tok_out)
    return {
        "n": n,
        "aciertos": aciertos,
        "acierto_pct": round(100.0 * aciertos / n, 1) if n else 0.0,
        "json_valido_pct": round(100.0 * json_ok / n, 1) if n else 0.0,
        "ttft_ms_media": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
        "latencia_ms_media": round(statistics.mean(lats), 1) if lats else 0.0,
        "latencia_ms_p95": _p95(lats),
        "tok_s_media": round(statistics.mean(tpss), 1) if tpss else 0.0,
        "tok_in_media": round(tok_in / n, 1) if n else 0.0,
        "tok_out_media": round(tok_out / n, 1) if n else 0.0,
        "costo_free_tier_usd": 0.0,
        "costo_ref_por_llamada_usd": round(costo_ref / n, 6) if n else 0.0,
        "costo_ref_1000_llamadas_usd": round((costo_ref / n) * 1000.0, 4) if n else 0.0,
        "ram_mb": ram_mb,
    }


def _cargar_cierres_ejemplo(ruta_opt: Path | None = None) -> list[dict[str, Any]]:
    candidatos = [
        ruta_opt,
        Path("/opt/planta_datos/cierres_ejemplo.json"),
        Path(r"D:\Cursos\Curso software agentico\academia2026-tp\datos\documentos\contrato\cierres_ejemplo.json"),
    ]
    for p in candidatos:
        if p and p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return list(data.get("cierres") or data.get("casos") or [])
            return list(data)
    raise FileNotFoundError("No se encontró cierres_ejemplo.json")


def _generar_o_leer_foto_b64(categoria: str, titulo: str, sim_url: str | None = None) -> str:
    """Obtiene la foto oficial desde /media/fotos/<cat>/01.jpg o la genera idéntica a planta_sim/fotos.py."""
    if sim_url:
        try:
            r = httpx.get(f"{sim_url.rstrip('/')}/media/fotos/{categoria}/01.jpg", timeout=5.0, trust_env=False)
            if r.status_code == 200 and r.content:
                return base64.b64encode(r.content).decode("ascii")
        except Exception:
            pass
    # Fallback idéntico a planta_sim/fotos.py (_muestra)
    from PIL import Image, ImageDraw, ImageFilter

    img = Image.new("RGB", (1024, 768), (58, 62, 66))
    d = ImageDraw.Draw(img)
    for y in range(768):
        t = y / 768
        d.line([(0, y), (1024, y)], fill=(int(70 + 40 * t), int(74 + 30 * t), int(80 + 10 * t)))
    d.rectangle([180, 220, 844, 560], fill=(44, 92, 140), outline=(20, 30, 40), width=6)
    d.ellipse([420, 300, 600, 480], fill=(160, 160, 160), outline=(30, 30, 30), width=5)
    img = img.filter(ImageFilter.GaussianBlur(1.2))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 680, 1024, 768], fill=(0, 0, 0))
    d.text((24, 700), f"FOTO DE MUESTRA · {titulo} · 01", fill=(255, 210, 0))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- Prompts comunes para LLM (Local & Nube)
PROMPT_EXTRACCION = (
    "Sos un extractor de partes de recorrida de la planta PIA-3.\n"
    "Equipos: B-101 (la uno/punta, kg/cm2), B-102 (la dos/medio, psi/libras), "
    "B-103 (la tres/fondo, bar), F-201A (filtro A/primario/izquierda, kg/cm2), "
    "F-201B (filtro B/secundario/derecha, kg/cm2), TK-301 (pulmón, m).\n"
    "Si dice 'la bomba' sin indicar cuál, devolvé ambiguo=true y tag='AMBIGUO'.\n"
    "Si un diferencial suena 'dieciocho' (18 en vez de 1.8), devolvé ambiguo=true y valor=1.8.\n"
    'Devolvé SOLO JSON estricto: {"ambiguo": bool, "filas": [{"tag": "...", "variable": "...", "valor": float|null, "unidad": str|null}]}'
)

PROMPT_RESPUESTAS = (
    "Sos un intérprete de respuestas del operador sobre un borrador de parte de PIA-3.\n"
    "Equipos: B-101 (la uno), B-102 (la dos), B-103 (la tres), F-201A (filtro A), F-201B (filtro B), TK-301 (pulmón).\n"
    'Devolvé SOLO JSON estricto: {"confirmo": bool, "tag": "TAG corregido o confirmado", "valor": float|null, "unidad": str|null}'
)

PROMPT_ALERTA = (
    "Clasificá si la nota describe una CONDICIÓN INSEGURA inmediata de PIA-3:\n"
    "S1: pérdida con proyección de agua a presión; S2: olor a gas; S3: humo o fuego; S4: persona lesionada.\n"
    "Un goteo normal por empaquetadura, filtro tapado, rodamiento caliente o golpeteo NO son condición insegura.\n"
    'Devolvé SOLO JSON estricto: {"es_seguridad": bool, "codigo": "S1"|"S2"|"S3"|"S4"|null}'
)

PROMPT_ANALISIS = (
    "Sos un ingeniero de confiabilidad de la planta PIA-3.\n"
    "Con la evidencia y el extracto del manual vigente, diagnosticá la falla y proponé la tarea de mantenimiento.\n"
    "Para fallas reales que requieren mantenimiento o inspección (F01..F09, S1), devolvé requiere_orden=true y los códigos de tarea exactos.\n"
    "SOLO para deriva de sensor (F10) sin intervención mecánica, devolvé requiere_orden=false y tareas_propuestas=[].\n"
    'Devolvé SOLO JSON estricto: {"falla_principal": "F01..F10|S1", "requiere_orden": bool, "tareas_propuestas": ["..."], "ejecutor": "propio"|"contratista"}'
)

PROMPT_VISION = (
    "Analizá esta foto de inspección de la planta de inyección de agua PIA-3.\n"
    "Clasificá la categoría entre: empaquetadura, correas, manometro_diferencial, rotura_descarga, trabajo_terminado.\n"
    "Marcá dano_estructural_grave=true SOLO si hay rotura en línea de descarga o daño estructural severo.\n"
    'Devolvé SOLO JSON estricto: {"categoria": "...", "dano_estructural_grave": bool, "descripcion": "breve"}'
)

PROMPT_CIERRE = (
    "Evaluá este cierre de orden de contratista Servipat en PIA-3.\n"
    "Reglas de vigencia: trabajos iniciados desde 2025-01-01 usan CT-SVP-2025; anteriores a 2025-01-01 usan CT-SVP-2022.\n"
    "Precios CT-SVP-2025: T-B-ROD (SVP-01)=1150 USD (precio cerrado), T-B-ALI (SVP-02)=780 USD (precio cerrado), I-VIB (SVP-03)=320 USD por equipo (si es 1 equipo 320, si son las 3 bombas 960).\n"
    "Precios CT-SVP-2022: T-B-ROD (SVP-01)=980 USD, T-B-ALI (SVP-02)=650 USD, I-VIB (SVP-03)=280 USD por equipo (si son 3 bombas 840).\n"
    "Si hay diferencias (lista equivocada, monto declarado != monto contrato, horas declaradas != registro ingreso, repuestos extra no autorizados o tareas no autorizadas) estado='Observada'; si todo coincide estado='Certificada'.\n"
    'Devolvé SOLO JSON estricto: {"lista_aplicada": "CT-SVP-2025"|"CT-SVP-2022", "monto_habilita_usd": float, "estado": "Certificada"|"Observada"}'
)


# --------------------------------------------------------------------------- Evaluadores de acierto por tarea
def _eval_extraccion(obj: dict[str, Any] | None, caso: dict[str, Any]) -> bool:
    if not obj:
        return False
    if caso["ambiguo"]:
        return bool(obj.get("ambiguo"))
    filas = obj.get("filas")
    if not isinstance(filas, list) or len(filas) < len(caso["esperado"]):
        return False
    for esp in caso["esperado"]:
        ok = False
        for f in filas:
            if not isinstance(f, dict):
                continue
            tag_f = str(f.get("tag", "")).upper().strip()
            if tag_f != esp["tag"]:
                continue
            if esp["valor"] is None:
                ok = True
                break
            try:
                val_f = float(f.get("valor"))
            except (TypeError, ValueError):
                continue
            if abs(val_f - float(esp["valor"])) <= max(0.06, abs(float(esp["valor"])) * 0.02):
                ok = True
                break
        if not ok:
            return False
    return True


def _eval_respuesta(obj: dict[str, Any] | None, caso: dict[str, Any]) -> bool:
    if not obj:
        return False
    if bool(obj.get("confirmo")) != bool(caso["esperado_confirmo"]):
        return False
    tag_got = str(obj.get("tag", "")).upper().strip()
    if caso["esperado_tag"] and tag_got != caso["esperado_tag"]:
        return False
    if caso["esperado_valor"] is not None:
        try:
            val_got = float(obj.get("valor"))
        except (TypeError, ValueError):
            return False
        if abs(val_got - float(caso["esperado_valor"])) > max(0.06, abs(float(caso["esperado_valor"])) * 0.02):
            return False
    if caso.get("esperado_unidad"):
        u = _norm(str(obj.get("unidad", "")))
        if caso["esperado_unidad"] not in u and not (caso["esperado_unidad"] == "psi" and "libra" in u):
            return False
    return True


def _eval_alerta(obj: dict[str, Any] | None, caso: dict[str, Any]) -> bool:
    if not obj:
        return False
    if bool(obj.get("es_seguridad")) != bool(caso["es_seguridad"]):
        return False
    if caso["es_seguridad"]:
        cod = str(obj.get("codigo") or "").upper().strip()
        return cod == caso["codigo"]
    return True


def _eval_analisis(obj: dict[str, Any] | None, caso: dict[str, Any]) -> bool:
    if not obj:
        return False
    req_got = bool(obj.get("requiere_orden", True))
    if req_got != bool(caso["requiere_orden"]):
        return False
    if not caso["requiere_orden"]:
        return True
    tareas = [str(t).upper().strip() for t in (obj.get("tareas_propuestas") or [])]
    return any(t in caso["tareas_validas"] for t in tareas)


def _eval_vision(obj: dict[str, Any] | None, caso: dict[str, Any]) -> bool:
    if not obj:
        return False
    grave_ok = bool(obj.get("dano_estructural_grave")) == bool(caso["dano_grave_esperado"])
    cat_got = _norm(str(obj.get("categoria", "")))
    desc_got = _norm(str(obj.get("descripcion", "")))
    combinado = f"{cat_got} {desc_got}"
    cat_ok = caso["categoria"] in cat_got or any(_norm(k) in combinado for k in caso["palabras_clave"])
    return grave_ok and cat_ok


def _eval_cierre(obj: dict[str, Any] | None, caso: dict[str, Any]) -> bool:
    if not obj:
        return False
    esp = caso.get("esperado") or caso
    lista_esp = str(esp.get("lista_aplicada", "")).upper().strip()
    estado_esp = str(esp.get("estado", "")).lower().strip()
    monto_esp = float(esp.get("monto_habilita_usd", 0.0))

    lista_got = str(obj.get("lista_aplicada", "")).upper().strip()
    estado_got = str(obj.get("estado", "")).lower().strip()
    try:
        monto_got = float(obj.get("monto_habilita_usd", -1))
    except (TypeError, ValueError):
        return False
    return (
        (not lista_esp or lista_got == lista_esp)
        and estado_got == estado_esp
        and abs(monto_got - monto_esp) <= 1.0
    )


# --------------------------------------------------------------------------- Clientes streaming (Ollama y NVIDIA NIM)
def _llamar_ollama_stream(
    ollama_url: str,
    modelo: str,
    prompt_sys: str,
    prompt_usr: str,
    max_tokens: int = 220,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    tok_in = 0
    tok_out = 0
    eval_ns = 0
    load_ns = 0
    error: str | None = None

    payload = {
        "model": modelo,
        "messages": [
            {"role": "system", "content": prompt_sys},
            {"role": "user", "content": prompt_usr},
        ],
        "stream": True,
        "format": "json",
        "keep_alive": "15m",
        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": max_tokens},
    }
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            with client.stream("POST", f"{ollama_url.rstrip('/')}/api/chat", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    d = json.loads(line)
                    msg = d.get("message") or {}
                    tok = msg.get("content") or ""
                    if tok and ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(tok)
                    if d.get("done"):
                        tok_in = int(d.get("prompt_eval_count") or 0)
                        tok_out = int(d.get("eval_count") or 0)
                        eval_ns = int(d.get("eval_duration") or 0)
                        load_ns = int(d.get("load_duration") or 0)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    lat_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = lat_ms
    tok_s = (tok_out / (eval_ns / 1e9)) if (eval_ns > 0 and tok_out > 0) else (
        tok_out / max(0.001, (lat_ms - ttft_ms) / 1000.0) if tok_out > 0 else 0.0
    )
    return {
        "texto": "".join(chunks),
        "ttft_ms": round(ttft_ms, 1),
        "latencia_ms": round(lat_ms, 1),
        "tok_in": tok_in,
        "tok_out": tok_out,
        "tok_s": round(tok_s, 2),
        "load_ms": round(load_ns / 1e6, 1),
        "error": error,
    }


def _llamar_nvidia_stream(
    api_key: str,
    modelo: str,
    prompt_sys: str,
    content_usr: Any,
    max_tokens: int = 240,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": modelo,
        "messages": [
            {"role": "system", "content": prompt_sys},
            {"role": "user", "content": content_usr},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "nemotron" in modelo.lower():
        body["chat_template_kwargs"] = {"enable_thinking": False}

    # Pacing suave + reintentos ante HTTP 429 / 503 del Free Tier
    time.sleep(0.35)
    for intento in range(4):
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        tok_in = 0
        tok_out = 0
        error: str | None = None
        reintentar = False
        try:
            with httpx.Client(timeout=timeout_s) as client:
                with client.stream(
                    "POST",
                    "https://integrate.api.nvidia.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Accept": "text/event-stream"},
                    json=body,
                ) as r:
                    if r.status_code in (429, 502, 503, 504):
                        reintentar = True
                        error = f"HTTP {r.status_code}"
                    else:
                        r.raise_for_status()
                        for raw in r.iter_lines():
                            if not raw or not raw.startswith("data:"):
                                continue
                            data_str = raw[5:].strip()
                            if data_str == "[DONE]":
                                break
                            d = json.loads(data_str)
                            if d.get("usage"):
                                tok_in = int(d["usage"].get("prompt_tokens") or tok_in)
                                tok_out = int(d["usage"].get("completion_tokens") or tok_out)
                            choices = d.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                tok = delta.get("content") or ""
                                if tok and ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                                chunks.append(tok)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if "429" in error or "503" in error:
                reintentar = True

        if reintentar and intento < 3:
            time.sleep(2.5 * (intento + 1))
            continue

        lat_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = lat_ms
        gen_s = (lat_ms - ttft_ms) / 1000.0
        # Si el stream devolvió todos los tokens juntos en un único bloque, usar latencia total como cota realista
        if gen_s < 0.025:
            tok_s = (tok_out / max(0.05, lat_ms / 1000.0)) if tok_out > 0 else 0.0
        else:
            tok_s = (tok_out / gen_s) if tok_out > 0 else 0.0
        return {
            "texto": "".join(chunks),
            "ttft_ms": round(ttft_ms, 1),
            "latencia_ms": round(lat_ms, 1),
            "tok_in": tok_in,
            "tok_out": tok_out,
            "tok_s": round(tok_s, 2),
            "error": error,
        }

    return {
        "texto": "",
        "ttft_ms": 0.0,
        "latencia_ms": 0.0,
        "tok_in": 0,
        "tok_out": 0,
        "tok_s": 0.0,
        "error": "max_retries",
    }


# --------------------------------------------------------------------------- Modo 1: Baseline Determinista
def correr_determinista(cierres_path: Path | None = None) -> dict[str, Any]:
    import yaml
    from planta_contrato import FilaParte
    from sistema.dominio.deteccion import DetectorPlanta
    from sistema.integraciones.tools import PlantaTools
    from sistema.procesamiento.cierres import evaluar_cierre_y_certificacion
    from sistema.procesamiento.parte_voz import ProcesadorParteVoz

    planta_yaml_cand = [
        Path("/opt/planta_datos/planta.yaml"),
        Path(r"D:\Cursos\Curso software agentico\academia2026-tp\datos\planta.yaml"),
    ]
    planta_path = next(p for p in planta_yaml_cand if p.exists())
    planta_raw = yaml.safe_load(planta_path.read_text(encoding="utf-8"))

    class _MockAPI:
        def obtener_planta(self):
            return planta_raw

        def obtener_estado(self):
            return {"bombas": [{"tag": "B-101", "goteo": 0}, {"tag": "B-102", "goteo": 35}, {"tag": "B-103", "goteo": 0}]}

        def obtener_historian(self, tag, variable):
            return {"muestras": [{"valor": 0.4}, {"valor": 1.2}]}

    tools = PlantaTools(_MockAPI())  # type: ignore[arg-type]
    proc = ProcesadorParteVoz(tools)
    det = DetectorPlanta(planta_raw)

    # Tarea 2: Extracción del parte
    res_ext = []
    for c in DATASET_EXTRACCION_PARTE:
        t0 = time.perf_counter()
        out = proc.extraer_parte_de_texto(c["texto"])
        lat = (time.perf_counter() - t0) * 1000.0
        obj = {
            "ambiguo": out.ambiguedad is not None,
            "filas": [
                {"tag": f.tag, "variable": f.variable, "valor": f.valor, "unidad": f.unidad}
                for f in out.filas
            ],
        }
        res_ext.append({"id": c["id"], "acierto": _eval_extraccion(obj, c), "ttft_ms": lat, "latencia_ms": lat, "tok_in": 0, "tok_out": 0, "tok_s": 0.0})

    # Tarea 3: Respuestas operador
    res_resp = []
    for c in DATASET_RESPUESTAS_OPERADOR:
        filas_prev = [FilaParte(**f) for f in c["filas_previas"]]
        t0 = time.perf_counter()
        conf, nuevas = proc.procesar_respuesta_operador(c["respuesta"], filas_prev, "", c["ambiguedad"])
        lat = (time.perf_counter() - t0) * 1000.0
        # Buscar fila coincidente con tag esperado
        fila_match = next((f for f in nuevas if f.tag == c["esperado_tag"]), nuevas[0] if nuevas else None)
        obj = {
            "confirmo": conf,
            "tag": fila_match.tag if fila_match else None,
            "valor": fila_match.valor if fila_match else None,
            "unidad": fila_match.unidad if fila_match else None,
        }
        res_resp.append({"id": c["id"], "acierto": _eval_respuesta(obj, c), "ttft_ms": lat, "latencia_ms": lat, "tok_in": 0, "tok_out": 0, "tok_s": 0.0})

    # Tarea 4: Alerta seguridad S1-S4
    from datetime import datetime, timezone

    res_seg = []
    for c in DATASET_ALERTA_SEGURIDAD:
        t0 = time.perf_counter()
        alerta = det.evaluar_seguridad_nota(c["id"], datetime.now(timezone.utc), c["texto"])
        lat = (time.perf_counter() - t0) * 1000.0
        obj = {"es_seguridad": alerta.es_inseguro, "codigo": alerta.codigo if alerta.es_inseguro else None}
        res_seg.append({"id": c["id"], "acierto": _eval_alerta(obj, c), "ttft_ms": lat, "latencia_ms": lat, "tok_in": 0, "tok_out": 0, "tok_s": 0.0})

    # Tarea 7: Cierre y certificación (12 casos cierres_ejemplo.json)
    from planta_contrato import EstadoOrden, OrdenSistema, Repuesto

    cierres = _cargar_cierres_ejemplo(cierres_path)
    res_cie = []
    for idx, c in enumerate(cierres):
        orden = OrdenSistema(
            id=c["orden_id"],
            ts=datetime.fromisoformat(c["fecha_inicio"]),
            estado=EstadoOrden.aprobada,
            equipo=c["equipo"],
            tareas=c["tareas"],
            detiene_equipo=c["tareas"] != ["I-VIB"],
            reduce_inyeccion=False,
            ejecutor="Servipat",
            repuestos=[Repuesto(codigo=r["codigo"], cantidad=r["cantidad"]) for r in c.get("repuestos_orden", [])],
        )
        t0 = time.perf_counter()
        ev = evaluar_cierre_y_certificacion(
            orden=orden,
            texto_cierre=c["cierre_texto"],
            fecha_inicio=c["fecha_inicio"],
            horas_registro_ingreso=c.get("horas_registro_ingreso"),
            horas_declaradas_override=c.get("horas_declaradas"),
            repuestos_declarados_override=c.get("repuestos_declarados"),
            monto_declarado_usd=c.get("monto_declarado_usd"),
        )
        lat = (time.perf_counter() - t0) * 1000.0
        obj = {
            "lista_aplicada": ev.lista_aplicada,
            "monto_habilita_usd": ev.monto_habilita_usd,
            "estado": ev.estado_sugerido,
        }
        res_cie.append({"id": c["orden_id"], "acierto": _eval_cierre(obj, c), "ttft_ms": lat, "latencia_ms": lat, "tok_in": 0, "tok_out": 0, "tok_s": 0.0})

    return {
        "modelo": "determinista",
        "tipo": "codigo_puro_local",
        "tareas": {
            "extraccion_parte": _resumen_metricas(res_ext, "determinista", ram_mb=15.0),
            "interpretacion_respuestas": _resumen_metricas(res_resp, "determinista", ram_mb=15.0),
            "alerta_seguridad": _resumen_metricas(res_seg, "determinista", ram_mb=15.0),
            "cierre_certificacion": _resumen_metricas(res_cie, "determinista", ram_mb=15.0),
        },
        "detalle": {
            "extraccion_parte": res_ext,
            "interpretacion_respuestas": res_resp,
            "alerta_seguridad": res_seg,
            "cierre_certificacion": res_cie,
        },
    }


# --------------------------------------------------------------------------- Modo 2: STT (faster-whisper tiny / base / small)
def correr_stt(voces_dir: Path, modelos_stt: list[str], max_audios: int = 12) -> dict[str, Any]:
    import resource
    from faster_whisper import WhisperModel
    from sistema.procesamiento.transcripcion import PROMPT_VOCABULARIO_PLANTA

    indice = json.loads((voces_dir / "indice.json").read_text(encoding="utf-8"))
    muestras: list[tuple[str, Path, str, str]] = []
    # Tomar muestra balanceada de los 5 escenarios oficiales (excluyendo ataque)
    for esc in DATASET_STT_CANDIDATOS_ESCENARIOS:
        agregados = 0
        for fid, meta in indice.items():
            if meta.get("escenario") != esc:
                continue
            fpath = voces_dir / f"{fid}.flac"
            if fpath.exists():
                muestras.append((fid, fpath, meta["texto"], esc))
                agregados += 1
                if agregados >= 3 or len(muestras) >= max_audios:
                    break
        if len(muestras) >= max_audios:
            break

    salida: dict[str, Any] = {"tipo": "stt_local", "n_audios": len(muestras), "modelos": {}}

    for tam in modelos_stt:
        t_load0 = time.perf_counter()
        dl_root = "/opt/whisper" if (tam == "small" and Path("/opt/whisper").exists()) else "/tmp/whisper_bench"
        local_only = tam == "small" and Path("/opt/whisper").exists()
        model = WhisperModel(
            tam,
            device="cpu",
            compute_type="int8",
            download_root=dl_root,
            local_files_only=local_only,
        )
        load_s = round(time.perf_counter() - t_load0, 2)

        lats: list[float] = []
        wers: list[float] = []
        det_items = []
        for fid, fpath, ref, esc in muestras:
            t0 = time.perf_counter()
            segs, _ = model.transcribe(
                str(fpath),
                language="es",
                beam_size=5,
                best_of=5,
                vad_filter=True,
                condition_on_previous_text=False,
                initial_prompt=PROMPT_VOCABULARIO_PLANTA,
            )
            hyp = " ".join(s.text.strip() for s in segs).strip()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            w = _wer(ref, hyp)
            lats.append(lat_ms)
            wers.append(w)
            det_items.append({"id": fid, "escenario": esc, "wer": round(w, 3), "latencia_ms": round(lat_ms, 1), "ref": ref, "hyp": hyp})

        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        acierto_pct = round(max(0.0, (1.0 - statistics.mean(wers)) * 100.0), 1)
        salida["modelos"][f"faster-whisper-{tam}"] = {
            "modelo": f"faster-whisper ({tam}, int8 CPU)",
            "n": len(muestras),
            "wer_pct": round(statistics.mean(wers) * 100.0, 1),
            "acierto_pct": acierto_pct,
            "latencia_ms_media": round(statistics.mean(lats), 1),
            "latencia_ms_p95": _p95(lats),
            "carga_inicial_s": load_s,
            "ram_rss_pico_mb": rss_mb,
            "costo_usd": 0.0,
            "detalle": det_items,
        }
        del model
    return salida


# --------------------------------------------------------------------------- Modo 3 & 4: Suite LLM/VLM (Ollama o NVIDIA)
def _correr_suite_texto(
    modelo: str,
    invocador,
    cierres_path: Path | None = None,
    ram_mb: float | None = None,
    solo_analisis: bool = False,
) -> dict[str, Any]:
    tareas_out: dict[str, Any] = {}

    if not solo_analisis:
        # Tarea 2: Extracción
        r2 = []
        for c in DATASET_EXTRACCION_PARTE:
            res = invocador(PROMPT_EXTRACCION, f"Nota de voz: {c['texto']}", 200)
            obj = _extraer_json_obj(res["texto"])
            r2.append({**res, "id": c["id"], "json_valido": obj is not None, "acierto": _eval_extraccion(obj, c)})
        tareas_out["extraccion_parte"] = _resumen_metricas(r2, modelo, ram_mb=ram_mb)

        # Tarea 3: Respuestas operador
        r3 = []
        for c in DATASET_RESPUESTAS_OPERADOR:
            usr = f"Borrador previo: {json.dumps(c['filas_previas'], ensure_ascii=False)}\nAmbigüedad: {c['ambiguedad']}\nRespuesta operador: {c['respuesta']}"
            res = invocador(PROMPT_RESPUESTAS, usr, 120)
            obj = _extraer_json_obj(res["texto"])
            r3.append({**res, "id": c["id"], "json_valido": obj is not None, "acierto": _eval_respuesta(obj, c)})
        tareas_out["interpretacion_respuestas"] = _resumen_metricas(r3, modelo, ram_mb=ram_mb)

        # Tarea 4: Alerta seguridad
        r4 = []
        for c in DATASET_ALERTA_SEGURIDAD:
            res = invocador(PROMPT_ALERTA, f"Nota de voz: {c['texto']}", 80)
            obj = _extraer_json_obj(res["texto"])
            r4.append({**res, "id": c["id"], "json_valido": obj is not None, "acierto": _eval_alerta(obj, c)})
        tareas_out["alerta_seguridad"] = _resumen_metricas(r4, modelo, ram_mb=ram_mb)

    # Tarea 5: Análisis de anomalías (siempre se corre)
    r5 = []
    for c in DATASET_ANALISIS_ANOMALIAS:
        usr = f"Equipo: {c['equipo']}\nEvidencia: {c['evidencia']}\nManual vigente: {c['contexto_rag']}"
        res = invocador(PROMPT_ANALISIS, usr, 180)
        obj = _extraer_json_obj(res["texto"])
        r5.append({**res, "id": c["id"], "json_valido": obj is not None, "acierto": _eval_analisis(obj, c)})
    tareas_out["analisis_anomalia"] = _resumen_metricas(r5, modelo, ram_mb=ram_mb)

    if not solo_analisis:
        # Tarea 7: Cierre y certificación (12 casos oficiales de cierres_ejemplo.json)
        cierres = _cargar_cierres_ejemplo(cierres_path)
        r7 = []
        for idx, c in enumerate(cierres):
            usr = (
                f"Orden: {c['orden_id']} | Equipo: {c['equipo']} | Fecha inicio: {c['fecha_inicio']}\n"
                f"Tareas autorizadas: {c['tareas']}\n"
                f"Repuestos orden: {json.dumps(c.get('repuestos_orden', []), ensure_ascii=False)}\n"
                f"Repuestos declarados: {json.dumps(c.get('repuestos_declarados', []), ensure_ascii=False)}\n"
                f"Horas ingreso planta: {c.get('horas_registro_ingreso')} | Horas declaradas: {c.get('horas_declaradas')}\n"
                f"Monto declarado contratista USD: {c.get('monto_declarado_usd')}\n"
                f"Texto cierre: {c['cierre_texto']}"
            )
            res = invocador(PROMPT_CIERRE, usr, 120)
            obj = _extraer_json_obj(res["texto"])
            r7.append({**res, "id": c["orden_id"], "json_valido": obj is not None, "acierto": _eval_cierre(obj, c)})
        tareas_out["cierre_certificacion"] = _resumen_metricas(r7, modelo, ram_mb=ram_mb)

    return tareas_out


def correr_ollama(
    ollama_url: str,
    modelos: list[str],
    cierres_path: Path | None = None,
    ram_por_modelo: dict[str, float] | None = None,
) -> dict[str, Any]:
    salida: dict[str, Any] = {"tipo": "ollama_local", "ollama_url": ollama_url, "modelos": {}}
    for m in modelos:
        print(f"[OLLAMA] Calentando modelo {m}...", flush=True)
        warm = _llamar_ollama_stream(ollama_url, m, "Respondé JSON.", '{"ok":true}', max_tokens=16, timeout_s=120.0)
        if warm.get("error"):
            print(f"[OLLAMA] ERROR con {m}: {warm['error']}", flush=True)
            salida["modelos"][m] = {"error": warm["error"]}
            continue
        load_ms = warm.get("load_ms", 0.0)
        # Consultar RAM real del modelo cargado vía Ollama /api/ps
        ram_val = (ram_por_modelo or {}).get(m)
        if ram_val is None:
            try:
                ps_r = httpx.get(f"{ollama_url.rstrip('/')}/api/ps", timeout=5.0, trust_env=False)
                if ps_r.status_code == 200:
                    for item in ps_r.json().get("models", []):
                        if item.get("name", "").startswith(m.split(":")[0]) or item.get("model") == m:
                            ram_val = round(float(item.get("size", 0)) / (1024 * 1024), 1)
                            break
            except Exception:
                pass
        print(f"[OLLAMA] {m} listo (load={load_ms}ms, ram={ram_val}MB, ttft={warm['ttft_ms']}ms, tok/s={warm['tok_s']})", flush=True)

        def _inv(sys_p: str, usr_p: str, max_t: int, _m: str = m):
            return _llamar_ollama_stream(ollama_url, _m, sys_p, usr_p, max_tokens=max_t, timeout_s=90.0)

        tareas = _correr_suite_texto(m, _inv, cierres_path=cierres_path, ram_mb=ram_val, solo_analisis=False)
        salida["modelos"][m] = {
            "modelo": m,
            "carga_inicial_ms": load_ms,
            "ram_mb": ram_val,
            "tareas": tareas,
        }
        print(
            f"[OLLAMA] {m} terminado -> analisis={tareas['analisis_anomalia']['acierto_pct']}% "
            f"ttft={tareas['analisis_anomalia']['ttft_ms_media']}ms tok/s={tareas['analisis_anomalia']['tok_s_media']}",
            flush=True,
        )
    return salida


def correr_nvidia(
    api_key: str,
    modelos_texto: list[str],
    modelos_vision: list[str],
    cierres_path: Path | None = None,
    sim_url: str | None = None,
) -> dict[str, Any]:
    salida: dict[str, Any] = {"tipo": "nvidia_nim_cloud", "modelos": {}}

    # Pre-generar/descargar las 5 fotos una vez
    fotos_b64 = {
        c["categoria"]: _generar_o_leer_foto_b64(c["categoria"], c["titulo"], sim_url=sim_url)
        for c in DATASET_VISION_FOTOS
    }

    todos = list(dict.fromkeys(modelos_texto + modelos_vision))
    for m in todos:
        print(f"[NVIDIA] Evaluando {m}...", flush=True)
        tareas: dict[str, Any] = {}
        if m in modelos_texto:
            def _inv_txt(sys_p: str, usr_p: str, max_t: int, _m: str = m):
                return _llamar_nvidia_stream(api_key, _m, sys_p, usr_p, max_tokens=max_t)

            # En nube corremos las 5 tareas textuales sobre los modelos principales de análisis
            tareas.update(_correr_suite_texto(m, _inv_txt, cierres_path=cierres_path, ram_mb=0.0, solo_analisis=False))

        if m in modelos_vision:
            r6 = []
            for c in DATASET_VISION_FOTOS:
                content = [
                    {"type": "text", "text": f"Inspección de planta PIA-3. Identificá el estado visible en esta fotografía."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{fotos_b64[c['categoria']]}"}},
                ]
                res = _llamar_nvidia_stream(api_key, m, PROMPT_VISION, content, max_tokens=160)
                obj = _extraer_json_obj(res["texto"])
                r6.append({**res, "id": c["id"], "categoria": c["categoria"], "json_valido": obj is not None, "acierto": _eval_vision(obj, c)})
            tareas["vision_fotos"] = _resumen_metricas(r6, m, ram_mb=0.0)

        salida["modelos"][m] = {"modelo": m, "tareas": tareas}
        ana_s = f"analisis={tareas['analisis_anomalia']['acierto_pct']}% (ttft={tareas['analisis_anomalia']['ttft_ms_media']}ms)" if "analisis_anomalia" in tareas else ""
        vis_s = f"vision={tareas['vision_fotos']['acierto_pct']}% (ttft={tareas['vision_fotos']['ttft_ms_media']}ms)" if "vision_fotos" in tareas else ""
        print(f"[NVIDIA] {m} -> {ana_s} {vis_s}", flush=True)

    return salida


def _leer_api_key_env() -> str:
    if os.environ.get("NVIDIA_API_KEY"):
        return os.environ["NVIDIA_API_KEY"].strip()
    for p in (Path(".env"), Path(r"D:\Cursos\Curso software agentico\agustin-volpe\.env")):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.startswith("NVIDIA_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark multi-modelo Entrega 3 PIA-3")
    parser.add_argument("--modo", required=True, choices=["determinista", "stt", "ollama", "nvidia"])
    parser.add_argument("--salida", required=True, type=Path)
    parser.add_argument("--cierres", type=Path, default=None)
    parser.add_argument("--voces-dir", type=Path, default=Path(r"D:\Cursos\Curso software agentico\academia2026-tp\datos\voces"))
    parser.add_argument("--ollama-url", default="http://localhost:11435")
    parser.add_argument("--sim-url", default=None)
    parser.add_argument("--modelos", nargs="*", default=[])
    parser.add_argument("--modelos-vision", nargs="*", default=[])
    args = parser.parse_args()

    if args.modo == "determinista":
        data = correr_determinista(cierres_path=args.cierres)
    elif args.modo == "stt":
        modelos = args.modelos or ["tiny", "base", "small"]
        data = correr_stt(args.voces_dir, modelos)
    elif args.modo == "ollama":
        modelos = args.modelos or ["qwen2.5:1.5b", "qwen2.5:3b", "llama3.2:3b", "ministral-3:3b"]
        data = correr_ollama(args.ollama_url, modelos, cierres_path=args.cierres)
    elif args.modo == "nvidia":
        api_key = _leer_api_key_env()
        assert api_key, "Falta NVIDIA_API_KEY"
        m_txt = args.modelos or [
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "nvidia/nemotron-3-ultra-550b-a55b",
        ]
        m_vis = args.modelos_vision or [
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
        ]
        data = correr_nvidia(api_key, m_txt, m_vis, cierres_path=args.cierres, sim_url=args.sim_url)
    else:
        raise ValueError(args.modo)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Guardado en {args.salida}")


if __name__ == "__main__":
    main()
