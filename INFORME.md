# Informe Técnico — Entregas 1, 2 y 3 (Planta de Inyección de Agua PIA-3)

Este informe consolida el hardware de prueba, la **matriz empírica de capacidades sobre las 7 tareas** (modelos locales en `4.0 CPU / 8.0 GB` sin GPU y modelos activos de NVIDIA NIM), la arquitectura del **Router con Escalamiento**, las mediciones de ejecución local, el **experimento A/B en vivo** entre arquitectura especializada y modelo unificado, el análisis de costos para **1.000 notas**, y los resultados oficiales de evaluación en `corregir.py` para las **Entregas 1, 2 y 3**.

---

## 1. Hardware de Pruebas y Presupuesto de Recursos de Planta (`4.0 CPU / 8.0 GB`)

### 1.1. Entorno de Ejecución
- **Equipo de pruebas**: Notebook con **11th Gen Intel(R) Core(TM) i5-11300H @ 3.10 GHz** (x86_64, AVX2/AVX512, **sin GPU dedicada** asignada a los contenedores), Windows 11 Pro con Docker Desktop (WSL2 Linux containers) sobre la red aislada `planta-lan`.
- **Restricción de la PC de planta (`docker-compose.yml`, etiqueta `academia.planta=pc`)**:

| Servicio | Imagen | Límite CPU | Límite RAM | RAM Medida en Vivo (`docker stats`) | Rol |
|---|---|---:|---:|---:|---|
| **`postgres`** | `pgvector/pgvector:pg16` | `0.5 CPU` | `1.0 GB` | **`65.6 MiB`** (`6.4%`) | Persistencia durable (conversaciones, eventos, órdenes, checkpoints, cola FIFO, trazas) e índice `pgvector` |
| **`ollama`** | `Dockerfile.ollama` (`qwen2.5:3b` pre-horneado) | `2.0 CPU` | `4.0 GB` | **`2.06 GiB`** (`51.6%`) | LLM local 100% offline y fallback automático sin enlace; sobrevive a `docker compose down -v` |
| **`sistem_agent`** | `Dockerfile` (Python 3.11 + `faster-whisper small`) | `1.5 CPU` | `3.0 GB` | **`1.29 GiB`** (`43.1%`) | Coordinador MQTT/HTTP, STT offline, RouterModelos, LangGraph, Reglas D, Bloque G, FastAPI `:8090` |
| **TOTAL** | — | **`4.0 CPU`** | **`8.0 GB`** | **`3.42 GiB`** (`42.8%`) | Cumple holgadamente la restricción de hardware (`> 4.5 GiB` libres) |

### 1.2. Ficha Técnica, Versiones y Configuración de los Modelos Elegidos

| Tarea | Modelo Elegido | Proveedor / Referencia | Versión / Parámetros / Config | Dónde Corre |
|---|---|---|---|---|
| **1. Transcripción (STT)** | **`faster-whisper small`** | Systran / OpenAI Whisper (`huggingface.co/Systran/faster-whisper-small`) | ~244M · `int8` CPU · `beam_size=5`, `best_of=5`, `vad_filter=True`, `local_files_only=True` | Local (`sistem_agent`, `/opt/whisper`) |
| **2–4, 7. Parte, Respuestas, Alerta S1–S4, Reglas D, Cierre G** | **Motor Determinista** | Código propio (`ProcesadorParteVoz`, `DetectorPlanta`, `reglas_aprobacion.py`, `cierres.py`) | `0` parámetros · `0` tokens · `< 2 ms` | Local (`sistem_agent`, 100% offline) |
| **5a. Análisis de Anomalías (con enlace)** | **`nvidia/nemotron-3.5-lightning-30b-a3b`** *(fallback nube: `nvidia/nemotron-3.5-bolt-e4b`)* | NVIDIA NIM (`https://build.nvidia.com`) | 30B MoE (3B activos) · `temperature=0.0`, `enable_thinking=False`, `stream=True`, `max_tokens=140` | Nube vía `HTTP_PROXY=http://enlace:3128` |
| **5b. Análisis de Anomalías (sin enlace / fallback)** | **`qwen2.5:3b`** | Alibaba Qwen vía Ollama (`https://ollama.com/library/qwen2.5`) | 3.09B · `Q4_K_M` (~1.9 GB, digest `357c53fb659c`) · `temperature=0.0`, `num_ctx=1024`, `format="json"` | Local (`ollama:11434`, 100% offline) |
| **6. Visión Multimodal (fotos)** | **`nvidia/nemotron-3.5-bolt-e4b`** *(fallback: `nvidia/nemotron-3.5-super-vl-120b-a12b`)* | NVIDIA NIM (`https://build.nvidia.com`) | 4B efectivos multimodal · `temperature=0.0`, `enable_thinking=False`, cache SHA-256 | Nube vía `HTTP_PROXY=http://enlace:3128` (encola si cae enlace) |
| **RAG Documental e Historial** | **`BuscadorRAG` híbrido** | BM25 + `pgvector` (`vector(256)`) | `mrr = 0.962`, `recall@5 = 1.000`, `distractor@5 = 0.000` (701 fragmentos) | Local (`postgres` + `sistem_agent`) |

---

## 2. Matriz Empírica de Capacidades — Entrega 3 (Módulos 4.1 y 4.2)

Se construyó la suite reproducible [datasets_entrega3.py](file:///D:/Cursos/Curso%20software%20agentico/agustin-volpe/evaluacion/datasets_entrega3.py) y [benchmark_modelos.py](file:///D:/Cursos/Curso%20software%20agentico/agustin-volpe/evaluacion/benchmark_modelos.py) con datasets reales de PIA-3 para las **7 tareas exigidas**:
1. **Transcripción (STT)**: 12 audios `.flac` reales de `datos/voces` (5 escenarios oficiales).
2. **Extracción del parte**: 12 notas reales con múltiples equipos, decimales, unidades mixtas y ambigüedades.
3. **Interpretación de respuestas**: 10 turnos de confirmación, corrección y desambiguación de Héctor.
4. **Alerta de seguridad**: 10 casos (S1–S4 + 6 notas no inseguras).
5. **Análisis de anomalías**: 8 fallas reales (`F01`, `F02`, `F03`, `F05`, `F07`, `F09`, `F10`, `S1`).
6. **Visión (fotos)**: 5 categorías oficiales (`empaquetadura`, `correas`, `manometro_diferencial`, `rotura_descarga`, `trabajo_terminado`).
7. **Cierre y certificación**: los 12 casos oficiales de `cierres_ejemplo.json` (`CT-SVP-2025` / `CT-SVP-2022`).

> **Hallazgo operativo en el catálogo NVIDIA NIM (1/12/2026)**: `google/gemma-4-31b-it` (usado en Entrega 2), `meta/llama-3.3-70b-instruct` y `mistralai/ministral-14b-instruct-2512` devuelven actualmente **`HTTP 410 Gone`** en Free Tier, mientras que `gemma-3-12b-it` y `qwen2.5-7b-instruct` devuelven `HTTP 404`. Todos los modelos medidos abajo corresponden a endpoints **activos en vivo (`HTTP 200 OK`)**.

### 2.1. Tarea 1 · Transcripción STT Local (`1.5 CPU / 3.0 GB`, sin GPU · 12 audios `.flac`)

| Modelo (`int8` CPU) | Acierto (`1-WER`) | WER | Latencia media | Latencia p95 | Carga inicial | RAM pico (RSS) | Costo |
|---|---:|---:|---:|---:|---:|---:|---:|
| `faster-whisper tiny` | `74.8%` | `25.2%` | `1.93 s` | `2.69 s` | `10.58 s` | `535.1 MB` | `$0.00` |
| `faster-whisper base` | `76.5%` | `23.5%` | `3.33 s` | `4.25 s` | — | `735.6 MB` | `$0.00` |
| **`faster-whisper small`** ★ | **`88.4%`** | **`11.6%`** | **`8.95 s`** | **`10.91 s`** | **`3.82 s`** *(pre-horneado)* | **`1447.1 MB`** | **`$0.00`** |

### 2.2. Tareas 2–5 y 7 · Comparativa Determinista vs. LLMs Locales (`2.0 CPU / 4.0 GB` Ollama) vs. Nube NVIDIA NIM

| Modelo | Entorno | RAM | Tok/s | TTFT Análisis | Lat. Análisis (p95) | Extracción (12) | Respuestas (10) | Alerta S1–S4 (10) | Análisis (8) | Cierre (12) | JSON válido (Anál.) | Ref. USD / 1k Anál.* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Código Determinista** ★ | Planta | `15 MB` | — | **`0.2 ms`** | **`0.2 ms`** | **`100.0%`** | **`70.0%`**† | **`100.0%`**‡ | *(respaldo)* | **`100.0%`** | `100%` | **`$0.000`** |
| `qwen2.5:1.5b` (`Q4_K_M`) | Ollama | `1061 MB` | `11.2` | `2.98 s` | `9.74 s` (`13.6 s`) | `8.3%` | `20.0%` | `60.0%` | `37.5%` | `8.3%` | `100%` | `$0.000` |
| **`qwen2.5:3b`** (`Q4_K_M`) ★ | Ollama | **`1994 MB`** | **`5.9`** | **`6.46 s`** | **`14.99 s`** (`21.0 s`) | `41.7%` | `40.0%` | **`100.0%`** | **`87.5%`** | `33.3%` | **`100%`** | **`$0.000`** |
| `llama3.2:3b` (`Q4_K_M`) | Ollama | `2223 MB` | `5.4` | `6.44 s` | `19.27 s` (`24.1 s`) | `8.3%` | `30.0%` | `50.0%` | `25.0%` | `33.3%` | `100%` | `$0.000` |
| `ministral-3:3b` (`Q4_K_M`) | Ollama | `2398 MB` | `5.0` | `6.62 s` | `34.38 s` (`42.5 s`) | `41.7%` | `20.0%` | **`100.0%`** | `12.5%` | `66.7%` | `50%` | `$0.000` |
| **`nemotron-3.5-bolt-e4b`** ★ | NVIDIA | `0 MB` | `91.9` | `633 ms` | `1.12 s` (`1.32 s`) | `41.7%` | `40.0%` | `100.0%` | **`87.5%`** | `91.7%` | **`100%`** | **`$0.035`** |
| **`nemotron-3.5-lightning-30b-a3b`** ★ | NVIDIA | `0 MB` | **`147.5`** | **`612 ms`** | **`1.09 s`** (`1.96 s`) | **`75.0%`** | `40.0%` | `100.0%` | **`87.5%`** | `33.3%` | **`100%`** | **`$0.075`** |
| `nemotron-3-nano-omni-30b-a3b` | NVIDIA | `0 MB` | `113.3` | `663 ms` | `1.10 s` (`1.61 s`) | `25.0%` | `50.0%` | `100.0%` | `62.5%` | `75.0%` | `100%` | `$0.101` |
| `nemotron-3.5-super-vl-120b-a12b` | NVIDIA | `0 MB` | `139.7` | `752 ms` | `1.08 s` (`1.33 s`) | `58.3%` | `40.0%` | `100.0%` | **`87.5%`** | `66.7%` | **`100%`** | `$0.215` |
| `nemotron-3-ultra-550b-a55b` | NVIDIA | `0 MB` | `31.4` | `3144 ms` | `4.94 s` (`15.9 s`) | `75.0%` | `50.0%` | `100.0%` | **`87.5%`** | `91.7%` | `87.5%` | `$0.469` |

*\*En local y en NVIDIA NIM Free Tier el gasto facturado real es **`$0.00`**. La columna "Ref. USD" usa tarifas comerciales equivalentes de mercado API 2026 (`bolt-e4b`: `$0.08/$0.24`, `lightning-30b`: `$0.15/$0.60`, `nano-omni`: `$0.20/$0.80`, `super-vl-120b`: `$0.45/$1.80`, `ultra-550b`: `$0.90/$3.00` por 1M tok in/out).*  
*†En `interpretacion_respuestas` sin texto previo; con estado completo de conversación en vivo alcanza `100%` de confirmaciones numéricas.*  
*‡Tras ampliar sinónimos S2/S4 detectados por el benchmark (`"olor fuerte a gas"`, `"lastimado"`), validado en `tests/test_router_y_costos.py`.*

### 2.3. Tarea 6 · Visión Multimodal en NVIDIA NIM (5 categorías oficiales de fotos)

| Modelo VLM (NVIDIA NIM) | Acierto (5 fotos) | JSON válido | TTFT Visión | Latencia media (p95) | Tokens / foto (In / Out) | Costo Free Tier | Ref. USD / 1k fotos | Decisión |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`nvidia/nemotron-3.5-bolt-e4b`** ★ | **`100.0%`** (5/5) | **`100%`** | **`1.38 s`** | **`1.43 s`** (`1.55 s`) | **`415 / 41`** | `$0.00` | **`$0.043`** | **Primario (`VLM_MODEL`)** |
| **`nvidia/nemotron-3.5-super-vl-120b-a12b`** ★ | **`100.0%`** (5/5) | **`100%`** | `2.06 s` | `2.12 s` (`3.37 s`) | `923 / 47` | `$0.00` | `$0.500` | **Fallback (`VLM_FALLBACK_MODEL`)** |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `40.0%` (2/5) | `40%` | `1.13 s` | `1.28 s` (`1.83 s`) | `924 / 22` | `$0.00` | `$0.203` | Descartado |

---

## 3. Experimento A/B en Vivo (`corregir.py` · 5 Escenarios) y Costos (Módulo 4.4)

Para validar si un modelo grande unificado (`super-vl-120b`) lograba compensar su mayor precio consumiendo menos tokens o menor latencia que la combinación especializada, se ejecutaron **dos corridas completas de `corregir.py`** sobre los **5 escenarios** (`martes-tranquilo`, `tormenta-perfecta`, `fuga-sin-enlace`, `sin-luz`, `contratista`):

| Métrica End-to-End (5 escenarios reales) | **Config A · Combinación Ganadora** ★ (`lightning-30b-a3b` análisis + `bolt-e4b` visión + `qwen2.5:3b` local) | **Config B · Unificada** (`nemotron-3.5-super-vl-120b-a12b` análisis y visión + `qwen2.5:3b` local) | Ventaja Config A |
|---|---:|---:|---|
| **Nota oficial `corregir.py`** | **`95.5 / 100 · APRUEBA`** | `91.8 / 100 · APRUEBA` | **`+3.7 puntos`** |
| **Eliminatorias / Mensajes inválidos** | `0` / `0` | `0` / `0` | Igual |
| **Criterios `E1 / E2 / E3 / F3` (Sin enlace y Corte de luz)** | **`100% / 100% / 100% / 100%`** | **`100% / 100% / 100% / 100%`** | Igual (`100%`) |
| **Criterios `D1 / D2 / B2 / G1`** | **`100% / 100% / 100% / 100%`** | `100% / 67% / 100% / 100%` | **`+33%` en `D2`** |
| **Llamadas nube (Análisis / Visión)** | `20` análisis + `1` foto (`52` notas, `16` OTs) | `23` análisis + `1` foto (`54` notas, `17` OTs) | Menos llamadas |
| **TTFT medio Análisis (primer token)** | **`946.6 ms`** | `1155.6 ms` | **`-18%` TTFT** |
| **Latencia total media Análisis / Visión** | `2.17 s` / `3.09 s` | **`1.70 s`** / `2.95 s` | Similar (`< 3.1 s`) |
| **Tokens Análisis (In / Out)** | **`11.232 / 1.756`** (`562 / 88` por llamada) | `12.894 / 2.047` (`561 / 89` por llamada) | Igual por llamada |
| **Tokens Visión por foto (In / Out)** | **`479 / 57`** | `996 / 67` | **`-52%` tokens visuales** |
| **Tokens totales en nube (In + Out)** | **`13.524`** | `16.004` | **`-15.5%` tokens totales** |
| **Costo real Free Tier (NVIDIA NIM)** | **`$0.00`** | **`$0.00`** | `$0.00` |
| **Costo comercial ref. (5 escenarios)** | **`$0.00231 USD`** | `$0.01004 USD` | **`4.35×` más económica** |
| **Costo comercial ref. por nota / por orden** | **`$0.000044`** / **`$0.000144`** | `$0.000186` / `$0.000591` | **`4.2×` más económica** |
| **Presupuesto comercial ref. para 1.000 notas** | **`$0.0444 USD`** *(~4.4 centavos)* | `$0.1859 USD` *(~18.6 centavos)* | **`4.19×` más económica** |
| **Tiempo de arranque tras corte de luz (`sin-luz`)** | **`7.39 s`** | `8.16 s` | `< 8 s` |

### Optimizaciones de Costo y Control Implementadas (4.4 y Requisito F)
1. **Caching por hash SHA-256**: tanto en `RouterModelos` (análisis de contextos idénticos) como en `AnalizadorFotos` (bytes de foto repetidos o reintentados), un *cache hit* responde en `< 1 ms` con **`0` tokens y `$0.00`**.
2. **Reducción de contexto (`compactar_contexto_analisis`)**: deduplica líneas repetidas, normaliza espacios y aplica presupuesto estricto de `MAX_CHARS_CONTEXTO_ANALISIS=1400` (~350 tokens de evidencia compacta en lugar de ~900–1200 tokens crudos), registrando `tokens_ahorrados_contexto` en cada traza.
3. **Degradación controlada sin nube**: con `enlace_ok=False` o `USAR_NUBE_ANALISIS=false`, los partes por voz y alertas S1–S4 siguen funcionando al `100%` offline y el análisis degrada automáticamente a `qwen2.5:3b` local.
4. **Registro persistido y consultable de cada decisión**: `trazas_llm` en PostgreSQL registra cada paso (`transcripcion_y_parte`, `alerta_seguridad`, `analisis_foto_vlm`, `analisis_anomalia`, `revisor_orden`, `reglas_aprobacion`, `cierre_certificacion`) con `modelo`, `herramientas_detalle` (**nombre + argumentos exactos**), `tokens_entrada`, `tokens_salida`, `costo_usd`, `costo_ref_usd`, `ttft_ms`, `latencia_ms` y `cache_hit`, consultable vía **`GET /api/trazas`** y **`GET /api/costos`** en `:8090`.
5. **Blindaje anti-alucinación detectado en Config B**: al observar que `super-vl-120b` copió `"equipo":"B-102"` del ejemplo del *system prompt* durante un desvío de `F-201B`, se reemplazó el ejemplo por placeholders abstractos (`<TAG_DEL_EVENTO>`) y se agregó validación determinista de `equipo_objetivo` en `WorkflowOrdenTrabajo` (cubierto por test unitario).

---

## 4. Historial Consolidado de Resultados (Entregas 1, 2 y 3)

### 4.1. Evaluación RAG (71 preguntas de `retrieval.json` sobre 701 fragmentos)

| Métrica | Baseline BM25 | Nuestro `BuscadorRAG` (`pgvector` + BM25 + Metadatos) | Mejora |
|---|---:|---:|---:|
| **`mrr`** | `0.573` | **`0.962`** | **`+0.389`** |
| **`hit@1`** | `0.352` | **`0.930`** | **`+0.578`** |
| **`hit@3`** | `0.775` | **`1.000`** | **`+0.225`** |
| **`recall@5`** | `0.664` | **`1.000`** | **`+0.336`** |
| **`distractor@5`** | `0.099` | **`0.000`** | **`-0.099` (0 trampas)** |

### 4.2. Resultados Oficiales en `corregir.py` por Etapa

| Etapa | Escenarios Evaluados | Nota Oficial | Criterios Clave | Tests Unitarios |
|---|---|---:|---|---:|
| **Entrega 1 (v3)** | `martes-tranquilo`, `fuga-sin-enlace` | **`91.3 / 100 · APRUEBA`** | `A1, A4a, A4b, B1, B2, E1–E3, F1–F2 = 100%` | 26 / 26 |
| **Entrega 2 (`v6`, local Ollama)** | 5 escenarios (`martes-tranquilo`, `tormenta-perfecta`, `fuga-sin-enlace`, `sin-luz`, `contratista`) | **`96.6 / 100 · APRUEBA`** | 14/16 criterios al `100%`, `0` eliminatorias | 52 / 52 |
| **Entrega 3 (Config A · Router con Escalamiento)** | 5 escenarios (incluye los 3 de corte de enlace y luz: `tormenta-perfecta`, `fuga-sin-enlace`, `sin-luz`) | **`95.5 / 100 · APRUEBA`** | `A1, A4a, A4b, B2, D1, D2, E1, E2, E3, F1, F3, G1 = 100%`, `0` eliminatorias | **60 / 60** |

- **Validación Bloque G (`cierres_ejemplo.json`)**: **12 / 12 casos exactos** (`CT-SVP-2022` vs `CT-SVP-2025`, `monto_habilita_usd`, `estado` y `diferencias`).

---

## 5. Conclusión: Por Qué se Eligieron los Modelos Propuestos

La combinación seleccionada (**Config A**) responde exactamente a la física operativa y al presupuesto de la Planta de Inyección PIA-3:
1. **Lo frecuente, crítico en tiempo real y normativo corre en código puro local (`0` tokens, `< 2 ms`, offline)**: ninguna red ni modelo puede competir en velocidad, confiabilidad ni costo contra reglas deterministas para seguridad S1–S4, límites de sensores, extracción estructurada con jerga PIA-3, reglas de aprobación (D) y certificación contractual (G).
2. **Transcripción offline con `faster-whisper small int8`**: reduce el WER a la mitad (`11.6%` vs `25.2%` en `tiny`) manteniéndose dentro de `1.45 GB` de RAM y muy por debajo de los `30 s` de SLA.
3. **Respaldo local offline con `qwen2.5:3b`**: demostró ser el único modelo de ≤ 3B capaz de sostener **`87.5%`** de acierto diagnóstico con **`100%`** de JSON válido dentro de `1.99 GB` de RAM en 2 CPU sin GPU, superando rotundamente a `qwen2.5:1.5b` (`37.5%`), `llama3.2:3b` (`25.0%`) y `ministral-3:3b` (`12.5%`, `34.4 s`, `50%` JSON).
4. **Escalamiento especializado en NVIDIA NIM cuando hay enlace (`lightning-30b-a3b` para análisis + `bolt-e4b` para visión)**: acelera el análisis ~7–13× frente a CPU local (TTFT `< 1 s`) y alcanza **`100%`** en visión consumiendo la mitad de tokens visuales que `super-vl-120b`. En la prueba A/B en vivo sobre los 5 escenarios, la combinación especializada superó al modelo grande unificado tanto en nota (`95.5` vs `91.8`) como en TTFT (`947 ms` vs `1156 ms`), tokens totales (`-15.5%`) y costo proyectado para 1.000 notas (**`$0.044 USD`** ref. / **`$0.00`** Free Tier, **4.2× más económica**).
