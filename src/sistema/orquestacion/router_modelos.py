"""Router con escalamiento multi-modelo, caching y reducción de contexto (Entrega 3 · Módulos 4.1–4.4).

Política de ruteo fundamentada en el benchmark empírico de 7 tareas:
  - Nivel 0 · Determinista local (`0` tokens, `< 2 ms`, 100% offline):
      Extracción del parte, interpretación de respuestas, alerta S1–S4, reglas de aprobación (D)
      y cierre/certificación contractual (G).
  - Nivel 1 · Modelos locales en PC de planta (4 CPU / 8 GB sin GPU, 100% offline):
      * Transcripción STT: `faster-whisper small` (`int8` CPU).
      * LLM local / fallback sin enlace: Ollama `qwen2.5:3b` (`Q4_K_M`, 1.99 GB RAM).
  - Nivel 2 · Nube NVIDIA NIM (saliendo vía `HTTP_PROXY=http://enlace:3128`):
      * Análisis de anomalías: `LLM_CLOUD_MODEL` (default `nvidia/nemotron-3.5-lightning-30b-a3b`,
        fallback nube `LLM_CLOUD_FALLBACK_MODEL` = `nvidia/nemotron-3.5-bolt-e4b`). Si el enlace cae
        o la nube falla, degrada automáticamente al Nivel 1 (`qwen2.5:3b` local).
      * Visión de fotos: `VLM_MODEL` (default `nvidia/nemotron-3.5-bolt-e4b`, fallback
        `VLM_FALLBACK_MODEL` = `nvidia/nemotron-3.5-super-vl-120b-a12b`). Si el enlace cae,
        encola de forma durable en PostgreSQL (`requiere_enlace=True`) sin detener la planta.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from sistema.config import Settings, get_settings
from sistema.integraciones.llm_cliente import (
    ClienteLLMLocal,
    SalidaAnalisisLLM,
    TrazaInvocacionLLM,
    calcular_costo_ref_usd,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DecisionRutaModelo:
    """Decisión explícita y auditable del router sobre dónde ejecutar una tarea."""

    tarea: str
    nivel: int  # 0 = determinista, 1 = local (PC planta), 2 = nube (NVIDIA NIM)
    destino: str  # determinista-local | stt-local | ollama-local | nvidia-nim-cloud | encolada-sin-enlace
    modelo: str
    motivo: str


def compactar_contexto_analisis(texto: str, max_chars: int = 1400) -> tuple[str, int]:
    """Reduce el tamaño del contexto antes de invocar al LLM (Entrega 3 · 4.4 Reducción de contexto).

    Elimina líneas duplicadas y espacios redundantes, y acota el largo a `max_chars`
    preservando cabecera (equipo/evidencia/sensores) y las citas vigentes clave.
    Devuelve `(texto_compacto, tokens_ahorrados_aprox)`.
    """
    if not texto:
        return "", 0
    largo_orig = len(texto)
    vistos: set[str] = set()
    lineas_limpias: list[str] = []
    for raw in texto.splitlines():
        ln = re.sub(r"\s+", " ", raw).strip()
        if not ln:
            continue
        clave = ln.lower()
        if clave in vistos:
            continue
        vistos.add(clave)
        lineas_limpias.append(ln)

    compacto = "\n".join(lineas_limpias)
    if max_chars > 0 and len(compacto) > max_chars:
        compacto = compacto[: max(100, max_chars - 3)].rstrip() + "..."

    ahorro_chars = max(0, largo_orig - len(compacto))
    return compacto, ahorro_chars // 4


class RouterModelos:
    """Router con escalamiento (local ↔ nube NVIDIA NIM), caching por hash y fallback automático offline."""

    def __init__(
        self,
        llm_local: ClienteLLMLocal | None = None,
        settings: Settings | None = None,
        habilitar_nube: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_local = llm_local or ClienteLLMLocal(settings=self.settings)
        self.habilitar_nube = (
            habilitar_nube
            if habilitar_nube is not None
            else (self.settings.usar_nube_analisis and bool(getattr(self.llm_local, "habilitar_ollama", False)))
        )
        self._cache_analisis: dict[str, tuple[SalidaAnalisisLLM, str, str]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.escalamientos_nube: int = 0
        self.fallbacks_locales: int = 0

    def _tiene_api_key_nvidia(self) -> bool:
        clave = (self.settings.nvidia_api_key or "").strip()
        return bool(clave) and clave != "tu_api_key_aqui"

    def seleccionar_ruta(self, tarea: str, enlace_ok: bool) -> DecisionRutaModelo:
        """Determina la ruta óptima para una tarea según el estado real del enlace y configuración."""
        if tarea in (
            "extraccion_parte",
            "interpretacion_respuestas",
            "alerta_seguridad",
            "reglas_aprobacion",
            "cierre_certificacion",
        ):
            return DecisionRutaModelo(
                tarea=tarea,
                nivel=0,
                destino="determinista-local",
                modelo="codigo-determinista",
                motivo="Operación frecuente/crítica: 0 tokens, <2 ms y 100% offline.",
            )

        if tarea == "transcripcion_stt":
            return DecisionRutaModelo(
                tarea=tarea,
                nivel=1,
                destino="stt-local",
                modelo=f"faster-whisper-{self.settings.whisper_model_size}-int8",
                motivo="Transcripción local offline pre-horneada en PC de planta.",
            )

        if tarea == "vision_fotos":
            if enlace_ok and self._tiene_api_key_nvidia():
                return DecisionRutaModelo(
                    tarea=tarea,
                    nivel=2,
                    destino="nvidia-nim-cloud",
                    modelo=self.settings.vlm_model,
                    motivo="Enlace activo: visión multimodal escalada a NVIDIA NIM.",
                )
            return DecisionRutaModelo(
                tarea=tarea,
                nivel=1,
                destino="encolada-sin-enlace",
                modelo=self.settings.vlm_model,
                motivo="Sin enlace o sin API key: foto encolada para sincronizar al volver la conexión.",
            )

        # tarea == "analisis_anomalia"
        if enlace_ok and self.habilitar_nube and self._tiene_api_key_nvidia():
            return DecisionRutaModelo(
                tarea=tarea,
                nivel=2,
                destino="nvidia-nim-cloud",
                modelo=self.settings.llm_cloud_model,
                motivo="Enlace activo: análisis escalado a NVIDIA NIM (TTFT ~0.6s vs ~6.5s local).",
            )
        motivo_fb = (
            "Enlace caído: fallback automático a LLM local offline."
            if not enlace_ok
            else "Modo degradado sin nube o sin API key: ejecución en LLM local."
        )
        return DecisionRutaModelo(
            tarea=tarea,
            nivel=1,
            destino="ollama-local",
            modelo=self.settings.llm_local_model,
            motivo=motivo_fb,
        )

    def _invocar_nvidia_texto_stream(
        self,
        modelo: str,
        prompt_sistema: str,
        prompt_usuario: str,
        herramientas_contexto: list[str],
        herramientas_detalle: list[dict[str, Any]],
        tokens_ahorrados_contexto: int = 0,
    ) -> tuple[SalidaAnalisisLLM | None, TrazaInvocacionLLM]:
        """Invoca un LLM en NVIDIA NIM vía HTTP_PROXY (streaming para medir TTFT real)."""
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        tok_in = 0
        tok_out = 0

        body: dict[str, Any] = {
            "model": modelo,
            "messages": [
                {"role": "system", "content": prompt_sistema},
                {"role": "user", "content": prompt_usuario},
            ],
            "max_tokens": 140,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if "nemotron" in modelo.lower():
            body["chat_template_kwargs"] = {"enable_thinking": False}

        try:
            # trust_env=True para respetar HTTP_PROXY=http://enlace:3128 en la PC de planta
            with httpx.Client(timeout=self.settings.llm_cloud_timeout_s, trust_env=True) as client:
                with client.stream(
                    "POST",
                    f"{self.settings.nvidia_base_url.rstrip('/')}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.settings.nvidia_api_key}",
                        "Accept": "text/event-stream",
                    },
                    json=body,
                ) as r:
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

            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ttft_final = round(ttft_ms if ttft_ms is not None else lat_ms, 2)
            contenido = "".join(chunks)
            datos = self.llm_local._extraer_json(contenido)
            salida = self.llm_local._normalizar_salida_compacta(datos)
            costo_ref = calcular_costo_ref_usd(modelo, tok_in, tok_out)

            traza = TrazaInvocacionLLM(
                paso="analisis_anomalia",
                modelo=modelo,
                proveedor="nvidia-nim-cloud",
                herramientas_usadas=herramientas_contexto,
                herramientas_detalle=herramientas_detalle,
                tokens_entrada=tok_in,
                tokens_salida=tok_out,
                costo_usd=0.0,  # NVIDIA NIM Free Tier
                costo_ref_usd=costo_ref,
                latencia_ms=lat_ms,
                ttft_ms=ttft_final,
                cache_hit=False,
                tokens_ahorrados_contexto=tokens_ahorrados_contexto,
                exito=True,
            )
            log.info(
                "NVIDIA NIM (%s) OK en %.0f ms (TTFT %.0f ms, %d in / %d out tok, ref=$%.5f) -> falla=%s tareas=%s",
                modelo,
                lat_ms,
                ttft_final,
                tok_in,
                tok_out,
                costo_ref,
                salida.falla_principal,
                salida.tareas_propuestas,
            )
            return salida, traza
        except Exception as exc:
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log.warning("Fallo invocando NVIDIA NIM (%s): %s", modelo, exc)
            return None, TrazaInvocacionLLM(
                paso="analisis_anomalia",
                modelo=modelo,
                proveedor="nvidia-nim-cloud",
                herramientas_usadas=herramientas_contexto,
                herramientas_detalle=herramientas_detalle,
                latencia_ms=lat_ms,
                ttft_ms=lat_ms,
                tokens_ahorrados_contexto=tokens_ahorrados_contexto,
                exito=False,
                error=str(exc),
            )

    def analizar_anomalia(
        self,
        prompt_sistema: str,
        prompt_usuario: str,
        enlace_ok: bool = True,
        herramientas_contexto: list[str] | None = None,
        herramientas_detalle: list[dict[str, Any]] | None = None,
    ) -> tuple[SalidaAnalisisLLM | None, list[TrazaInvocacionLLM]]:
        """Ejecuta el análisis con compactación de contexto, caching, escalado a nube y fallback local."""
        tools_list = list(herramientas_contexto or [])
        tools_det = list(herramientas_detalle or [])
        t0 = time.perf_counter()

        # 1. Reducción de contexto (presupuesto de caracteres/tokens)
        prompt_compacto, tok_ahorrados = compactar_contexto_analisis(
            prompt_usuario, max_chars=self.settings.max_chars_contexto_analisis
        )

        # 2. Caching semántico-exacto por SHA-256 del contexto compactado
        clave_cache = hashlib.sha256(f"{prompt_sistema}\n---\n{prompt_compacto}".encode("utf-8")).hexdigest()
        if self.settings.cache_habilitado and clave_cache in self._cache_analisis:
            self.cache_hits += 1
            salida_c, modelo_c, prov_c = self._cache_analisis[clave_cache]
            log.info(
                "LLM CACHE HIT (%s / %s) -> falla=%s tareas=%s (0 tok, ahorro_ctx=%d tok)",
                modelo_c,
                prov_c,
                salida_c.falla_principal,
                salida_c.tareas_propuestas,
                tok_ahorrados,
            )
            traza_c = TrazaInvocacionLLM(
                paso="analisis_anomalia",
                modelo=modelo_c,
                proveedor=f"{prov_c}-cache",
                herramientas_usadas=tools_list,
                herramientas_detalle=tools_det,
                tokens_entrada=0,
                tokens_salida=0,
                costo_usd=0.0,
                costo_ref_usd=0.0,
                latencia_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                ttft_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cache_hit=True,
                tokens_ahorrados_contexto=tok_ahorrados,
                exito=True,
            )
            return salida_c.model_copy(deep=True), [traza_c]

        self.cache_misses += 1
        ruta = self.seleccionar_ruta("analisis_anomalia", enlace_ok=enlace_ok)
        trazas: list[TrazaInvocacionLLM] = []

        # 3. Escalamiento a nube NVIDIA NIM cuando hay enlace activo
        if ruta.destino == "nvidia-nim-cloud":
            self.escalamientos_nube += 1
            modelos_nube = list(
                dict.fromkeys(
                    m for m in (self.settings.llm_cloud_model, self.settings.llm_cloud_fallback_model) if m
                )
            )
            for mod_nube in modelos_nube:
                salida_nube, traza_nube = self._invocar_nvidia_texto_stream(
                    modelo=mod_nube,
                    prompt_sistema=prompt_sistema,
                    prompt_usuario=prompt_compacto,
                    herramientas_contexto=tools_list,
                    herramientas_detalle=tools_det,
                    tokens_ahorrados_contexto=tok_ahorrados,
                )
                trazas.append(traza_nube)
                if salida_nube is not None:
                    if self.settings.cache_habilitado:
                        self._cache_analisis[clave_cache] = (salida_nube, mod_nube, "nvidia-nim-cloud")
                    return salida_nube, trazas

            log.info("Nube no disponible/falló; aplicando fallback automático a Ollama local (%s).", self.settings.llm_local_model)

        # 4. Nivel 1: Fallback local offline (Ollama qwen2.5:3b)
        self.fallbacks_locales += 1
        try:
            salida_loc, traza_loc = self.llm_local.analizar_anomalia(
                prompt_sistema=prompt_sistema,
                prompt_usuario=prompt_compacto,
                herramientas_contexto=tools_list,
                herramientas_detalle=tools_det,
            )
        except TypeError:
            salida_loc, traza_loc = self.llm_local.analizar_anomalia(
                prompt_sistema=prompt_sistema,
                prompt_usuario=prompt_compacto,
                herramientas_contexto=tools_list,
            )
            if not traza_loc.herramientas_detalle:
                traza_loc.herramientas_detalle = tools_det
        traza_loc.tokens_ahorrados_contexto = tok_ahorrados
        trazas.append(traza_loc)
        if salida_loc is not None and self.settings.cache_habilitado:
            self._cache_analisis[clave_cache] = (salida_loc, self.settings.llm_local_model, "ollama-local")
        return salida_loc, trazas

    def estadisticas(self) -> dict[str, int]:
        return {
            "cache_entradas": len(self._cache_analisis),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "escalamientos_nube": self.escalamientos_nube,
            "fallbacks_locales": self.fallbacks_locales,
        }
