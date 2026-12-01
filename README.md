# Sistema de Agentes para Planta de Inyección de Agua PIA-3 (Entregas 1, 2 y 3)

Solución integral del Trabajo Práctico de la **Academia Novit 2026** (`agustin-volpe`) para la operación asistida de la **Planta de Inyección de Agua PIA-3**.

El sistema combina ejecución determinista en código, recuperación híbrida (**PostgreSQL 16 + `pgvector` + BM25**), transcripción offline (**`faster-whisper small int8`**), **Router con Escalamiento multi-modelo** (**NVIDIA NIM `nvidia/nemotron-3.5-lightning-30b-a3b`** para análisis y **`nvidia/nemotron-3.5-bolt-e4b`** para visión cuando el enlace está activo, con **fallback automático local a Ollama `qwen2.5:3b`** sin enlace), caching SHA-256, reducción de contexto, durabilidad ante cortes de energía (`sin-luz`), trazabilidad total de decisiones y costos (`GET /api/trazas`, `GET /api/costos`) y una **Interfaz Humana Web/REST (FastAPI en puerto `8090`)** para Planificador, Supervisor e Inspector.

---

## 1. Arquitectura de Contenedores (PC de Planta: 4.0 CPU / 8.0 GB RAM sin GPU)

```mermaid
flowchart LR
    subgraph Planta["Red Interna de Planta (planta-lan)"]
        Broker["Broker MQTT\n(broker:1883)"]
        Sim["Simulador PIA-3\n(sim:8100)"]
        Enlace["Proxy / Control Enlace\n(enlace:3128 / 8081)"]

        subgraph PCPlanta["PC de Planta · label academia.planta=pc (4.0 CPU / 8.0 GB RAM)"]
            Agente["sistem_agent (1.5 CPU / 3.0 GB)\n- AgentePlanta + Router MQTT\n- TranscriptorLocal (faster-whisper small int8)\n- ProcesadorParteVoz + DetectorPlanta (S1-S4)\n- RouterModelos (Escalamiento + Cache + Compactador)\n- WorkflowOrdenTrabajo (LangGraph) + Revisor + Reglas D\n- ProcesadorCierres (CT-SVP-2025/2022)\n- Interfaz Humana + Costos/Trazas FastAPI (:8090)"]
            Ollama["ollama (2.0 CPU / 4.0 GB)\nImagen pre-horneada\nModelo: qwen2.5:3b (Q4_K_M, 100% offline)"]
            PG[("postgres (0.5 CPU / 1.0 GB)\nPostgreSQL 16 + pgvector\n- conversaciones_notas\n- eventos_planta\n- documentos_rag (vector 256)\n- ordenes_trabajo\n- checkpoints_workflow\n- cola_eventos_analisis (FIFO)\n- trazas_llm (tools + args + costos)")]
        end
    end

    NIM["NVIDIA NIM Cloud (Free Tier)\n- Análisis: nemotron-3.5-lightning-30b-a3b (fb: bolt-e4b)\n- Visión: nemotron-3.5-bolt-e4b (fb: super-vl-120b)"]
    Humano["Planificador / Supervisor / Inspector\nNavegador / REST -> http://localhost:8090"]

    Broker <-->|"planta/#\nsistema/#"| Agente
    Sim <-->|"GET /api/*\n/media/*"| Agente
    Agente <-->|"Persistencia + Checkpoints + RAG + Trazas"| PG
    Agente <-->|"HTTP local (/api/chat · fallback offline)"| Ollama
    Agente -.->|"HTTP_PROXY (solo con enlace_ok=True)"| Enlace
    Enlace -.->|"HTTPS"| NIM
    Humano <-->|"Aprobar / Rechazar / Cerrar\nCertificar / Observar / Costos"| Agente
```

---

## 2. Qué Corre en la PC de Planta y Qué en la Nube (Justificación · Bloque E)

El enlace de datos de PIA-3 es intermitente (cortes de varias horas en `tormenta-perfecta` y `fuga-sin-enlace`) y la PC de sala de control tiene **4.0 CPUs, 8.0 GB de RAM y sin GPU**. Con base en el benchmark empírico sobre las **7 tareas** ([INFORME.md](file:///D:/Cursos/Curso%20software%20agentico/agustin-volpe/INFORME.md)), la separación queda definida en 3 niveles por el **Router con Escalamiento** (`router_modelos.py`):

| Nivel | Dónde corre | Tareas asignadas | Modelo / Motor | Justificación cuantitativa |
|---|---|---|---|---|
| **Nivel 0 · Determinista** | **PC de Planta** *(100% offline)* | Extracción del parte, interpretación de respuestas, **alerta S1–S4**, límites de sensores, **reglas de aprobación (D)** y **cierre/certificación (G)** | Código puro (`ProcesadorParteVoz`, `DetectorPlanta`, `reglas_aprobacion.py`, `cierres.py`) | **100%** en extracción (`0.6 ms`) y cierre (`0.2 ms`, 12/12), **`< 1 ms`** en seguridad (`< 30 s` SLA garantizado), `0` tokens, `$0`, inmune a cortes de enlace y a inyección de instrucciones. |
| **Nivel 1 · Modelos Locales** | **PC de Planta** *(100% offline)* | **Transcripción STT** (recorridas y cierres), **RAG híbrido** (`pgvector` + BM25) y **fallback de análisis** cuando cae el enlace (`enlace_ok=False`) | **`faster-whisper small` (`int8` CPU)** + **`ollama qwen2.5:3b` (`Q4_K_M`)** | `small` logra `88.4%` acierto (`WER 11.6%`, mitad de error que `tiny`/`base`) en `1.45 GB` pico. `qwen2.5:3b` logra **`87.5%`** en análisis y **`100%`** JSON válido en `1.99 GB` RAM (superando ampliamente a `qwen2.5:1.5b` `37.5%`, `llama3.2:3b` `25.0%` y `ministral-3:3b` `12.5%`). |
| **Nivel 2 · Nube NVIDIA NIM** | **Nube** *(vía `enlace:3128`, solo con `enlace_ok=True`)* | **Análisis de anomalías** y **Visión multimodal de fotos** (`rotura_descarga`, `empaquetadura`, `correas`, etc.) | Análisis: **`nvidia/nemotron-3.5-lightning-30b-a3b`** *(fb: `bolt-e4b` → `qwen2.5:3b`)* · Visión: **`nvidia/nemotron-3.5-bolt-e4b`** *(fb: `super-vl-120b`)* | Con enlace activo, el análisis en nube baja la latencia de `15.0 s` (CPU local) a **`1.09–2.17 s`** (TTFT **`0.61–0.95 s`**). `bolt-e4b` logra **`100%`** en visión con la mitad de tokens (`479` vs `996` in) y **4.2× menor costo** que `super-vl-120b`. |

### Operación sin Enlace y Degradación Controlada (`E1`, `E2`, `E3`, `F3`)
- **`enlace_ok`**: consultado en tiempo real contra `GET http://enlace:8081/estado` y publicado en cada latido (`sistema/estado`).
- **Degradación controlada sin nube**: si el enlace cae (`enlace_ok=False`) o `USAR_NUBE_ANALISIS=false`, el parte por voz, la detección de anomalías y las alertas S1–S4 siguen funcionando al **100%** en planta; el análisis textual degrada automáticamente a **Ollama `qwen2.5:3b` local**.
- **Cola persistida en orden FIFO**: los eventos que requieren nube (fotos VLM o sincronización) se persisten en PostgreSQL (`cola_eventos_analisis`, `ORDER BY creado_en ASC, evento_id ASC`), `pendientes_sincronizar` sube inmediatamente en `sistema/estado` durante el corte y vuelve a `0` al restablecerse el enlace sin duplicar eventos ni órdenes (`E1=E2=E3=100%`).

---

## 3. Tabla de Mediciones Locales (`4.0 CPU / 8.0 GB RAM` sin GPU) y Costos

Mediciones reales obtenidas en hardware sin GPU (`11th Gen Intel Core i5-11300H @ 3.10 GHz`, Docker Desktop WSL2 Linux containers) con los límites estrictos de `docker-compose.yml`:

### 3.1. Recursos, Velocidad y Arranque Local (Módulo 4.3)

| Métrica | Medición Real | Límite / SLA | Detalle Técnico |
|---|---:|---:|---|
| **RAM `sistem_agent`** *(en vivo `docker stats`)* | **`1.29 GiB`** (`43.1%`) | `3.00 GiB` | Python 3.11 + `faster-whisper small int8` precargado + LangGraph + FastAPI `:8090` |
| **RAM `ollama`** *(en vivo `docker stats`)* | **`2.06 GiB`** (`51.6%`) | `4.00 GiB` | `qwen2.5:3b` (`Q4_K_M`, 3.09B params, `/api/ps`: `1994 MB`, `num_ctx=1024/2048`) |
| **RAM `postgres`** *(en vivo `docker stats`)* | **`65.6 MiB`** (`6.4%`) | `1.00 GiB` | PostgreSQL 16 + `pgvector` (701 fragmentos + tablas de durabilidad y trazas) |
| **RAM Total PC de Planta** | **`3.42 GiB`** (`42.8%`) | **`8.00 GiB`** | Más de `4.5 GiB` de margen libre bajo carga simultánea |
| **Velocidad LLM local (`qwen2.5:3b`, 2 CPU)** | **`5.9 – 6.6 tok/s`** | Sin GPU | TTFT `2.1–6.5 s` · Carga fría `4.68 s` · `100%` JSON válido · `87.5%` acierto análisis |
| **Latencia por nota (STT `small` + parte + alerta)** | **`8.46 s`** *(vivo)* / `8.95 s` *(bench, p95 `10.9 s`)* | `< 30 s` *(seguridad)* | `faster-whisper small int8`, `beam_size=5`, `best_of=5`, `vad_filter=True` |
| **Tiempo de arranque tras corte de luz (`sin-luz`)** | **`7.39 s`** | `< 180 s` | Incluye WAL recovery PostgreSQL (con reintentos), RAG, STT, FastAPI, MQTT y primer latido |

### 3.2. Resumen de Costos, Caching y Presupuesto para 1.000 Notas (Módulo 4.4)

Medido sobre la corrida completa de **5 escenarios** (`52` notas, `16` órdenes, `20` análisis nube + `1` foto VLM) con **Config A** (`lightning-30b-a3b` + `bolt-e4b` + `qwen2.5:3b`):

| Concepto | Valor Free Tier (NVIDIA NIM) | Equivalente Comercial de Referencia (USD) |
|---|---:|---:|
| **Tokens totales en nube (5 escenarios)** | `11.711 in / 1.813 out` (`13.524` total) | — |
| **TTFT medio análisis nube / Latencia total** | **`946.6 ms`** / `2.17 s` | — |
| **Costo por nota procesada** | **`$0.00`** | **`$0.000044 USD`** |
| **Costo por orden generada** | **`$0.00`** | **`$0.000144 USD`** |
| **Presupuesto proyectado para 1.000 notas** | **`$0.00`** | **`$0.0444 USD`** *(~4.4 centavos)* |
| **Optimizaciones activas** | **Cache SHA-256** (análisis LLM + fotos VLM → `0` tok en hit) + **Compactador de contexto** (`MAX_CHARS_CONTEXTO_ANALISIS=1400`, deduplicación y recorte de RAG) | Ahorro directo de `~50–70%` de tokens de entrada frente a volcado sin compactar |

*(Ver tabla completa de las 7 tareas × todos los modelos probados y la comparativa A/B en vivo contra `nemotron-3.5-super-vl-120b-a12b` en [INFORME.md](file:///D:/Cursos/Curso%20software%20agentico/agustin-volpe/INFORME.md)).*

---

## 4. Diagrama de Orquestación: Workflow Fijo vs. Paso Agéntico

```mermaid
flowchart TD
    Entrada["Mensaje MQTT entrante (planta/#)"] --> Router["[WORKFLOW FIJO]\nRouter Explícito (router.py)"]

    Router -->|"planta/energia"| Energia["[WORKFLOW FIJO]\nControl de Energía y Recuperación WAL"]
    Router -->|"planta/sensores/#"| Sensores["[WORKFLOW FIJO]\nDetectorPlanta: límites + ΔP corregida FC48-3 §3.2"]
    Router -->|"planta/recorridas"| STT["[WORKFLOW FIJO · OFFLINE]\nTranscriptorLocal (faster-whisper small int8)"]
    Router -->|"planta/respuestas"| Resp["[WORKFLOW FIJO]\nProcesadorParteVoz (confirmación / corrección)"]
    Router -->|"planta/cierres"| Cierre["[WORKFLOW FIJO · Bloque G]\nTranscripción + Comparación vs Orden\n+ Cálculo CT-SVP-2025/2022 -> Ejecutada"]

    STT --> Seg{"[WORKFLOW FIJO]\n¿Condición Insegura S1-S4?"}
    Seg -->|"Sí (<30s, sin nube)"| Alerta["AlertaSeguridad + Aviso Tablet\n(si S1 trae foto -> cola análisis)"]
    Seg -->|"No"| Parte["[WORKFLOW FIJO]\nProcesadorParteVoz + Tablet (máx. 3 turnos)"]

    Parte -->|"Confirmado"| EvalParte["[WORKFLOW FIJO]\nDetectorPlanta -> SinNovedad / Escalado"]
    Resp -->|"Confirmado"| EvalParte

    EvalParte -->|"Escalado"| Cola["[WORKFLOW FIJO · DURABLE FIFO]\ncola_eventos_analisis + Checkpoint (correlation_id)"]
    Sensores -->|"Anomalía sostenida"| Cola
    Alerta -->|"S1 con foto"| Cola

    subgraph LangGraph["WorkflowOrdenTrabajo (LangGraph StateGraph)"]
        N1["1. nodo_contexto [WORKFLOW FIJO]\nPlantaTools (API) + BuscadorRAG (pgvector)"]
        N2["2. nodo_fotos [WORKFLOW FIJO + VLM NUBE]\nbolt-e4b (fb: super-vl-120b) + Cache SHA-256\n(encola si enlace_ok=False)"]
        N3["3. nodo_analisis_y_borrador [ROUTER CON ESCALAMIENTO]\nCompactador contexto + Cache SHA-256\nCon enlace: lightning-30b-a3b (fb: bolt-e4b)\nSin enlace: fallback local Ollama qwen2.5:3b"]
        Dec{"¿requiere_orden?\n(ej. F10 deriva -> No)"}
        N4["4. nodo_revisor [WORKFLOW FIJO]\nValida citas vigentes (bloquea TX350-C),\ntraduce códigos Rev. C, verifica BOM y catálogo"]
        N5["5. nodo_reglas [WORKFLOW FIJO · ÚNICA PUERTA]\nConsulta /api/estado en vivo + 5 reglas en código\n+ daño estructural -> Aprobada / PendienteAprobacion"]
        FinSinOrden["Fin sin orden (traza guardada)"]
    end

    Cola --> N1 --> N2 --> N3 --> Dec
    Dec -->|"No (F10)"| FinSinOrden
    Dec -->|"Sí"| N4 --> N5

    N5 -->|"Anti-duplicación E3/F3\n+ PostgreSQL + Trazas + MQTT"| Publicar["sistema/ordenes\n(Aprobada o PendienteAprobacion)"]
    Publicar -->|"PendienteAprobacion"| UI["Interfaz Humana + Costos/Trazas (:8090)\nPlanificador / Supervisor / Inspector"]
    Cierre -->|"Ejecutada"| UI
    UI -->|"Aprobada / Rechazada /\nCerrada / Certificada / Observada"| Publicar
```

---

## 5. Estructura del Proyecto (`src/` layout)

```text
agustin-volpe/
├── Dockerfile                                # Python 3.11-slim + planta_contrato + faster-whisper small + datos ref.
├── Dockerfile.ollama                         # Imagen Ollama con qwen2.5:3b pre-descargado (100% offline)
├── docker-compose.yml                        # postgres (0.5/1G) + ollama (2.0/4G) + sistem_agent (1.5/3G)
├── pyproject.toml                            # Dependencias fijadas (LangGraph, FastAPI, pgvector, Whisper, etc.)
├── .env.example                              # Plantilla de variables de entorno (sin secretos)
├── README.md                                 # Arquitectura, planta vs nube, tabla de mediciones y ejecución
├── INFORME.md                                # Matriz 7 tareas, benchmark multi-modelo, A/B y costos Entrega 1–3
├── docs/
│   ├── spec-flujo-parte.md                   # Especificación del flujo del Parte por Voz (1.2)
│   └── politica-memoria.md                   # Política de memoria: conversación, historial y RAG (2.4)
├── src/sistema/
│   ├── config.py                             # Configuración centralizada (local, nube, caching, compactación)
│   ├── agente.py                             # Coordinador MQTT, worker FIFO, durabilidad F3, trazas y UI :8090
│   ├── dominio/
│   │   ├── deteccion.py                      # Seguridad S1-S4 (<30s), límites y ΔP corregida FC48-3 §3.2
│   │   └── reglas_aprobacion.py              # Bloque D: 5 reglas normativas + daño estructural en código puro
│   ├── integraciones/
│   │   ├── mqtt_cliente.py                   # Cliente MQTT validado contra planta_contrato
│   │   ├── planta_api.py                     # Cliente HTTP LAN (trust_env=False) con reintentos
│   │   ├── tools.py                          # 6 Tools de solo lectura con ConfigDict(extra="forbid")
│   │   ├── mcp_server.py                     # Servidor MCP exponiendo las tools de la planta
│   │   ├── llm_cliente.py                    # Cliente Ollama local (qwen2.5:3b), tarifas ref. y TrazaInvocacionLLM
│   │   └── vision.py                         # AnalizadorFotos NVIDIA NIM (bolt-e4b + fb super-vl-120b) + Cache SHA-256
│   ├── orquestacion/
│   │   ├── router.py                         # Router explícito por tópico y condición insegura
│   │   ├── router_modelos.py                 # Router con escalamiento (local <-> nube), caching y compactador contexto
│   │   ├── revisor.py                        # Paso Revisor: citas vigentes, BOM, catálogo y anti-inyección
│   │   └── workflow_orden.py                 # StateGraph LangGraph (5 nodos) + blindaje equipo + trazas con args
│   ├── interfaz/
│   │   └── api_humana.py                     # FastAPI + Panel Web (:8090) + GET /api/trazas y GET /api/costos
│   ├── persistencia/
│   │   └── repositorio.py                    # PostgreSQL 16: conversaciones, eventos, órdenes, checkpoints, cola FIFO, trazas
│   ├── procesamiento/
│   │   ├── transcripcion.py                  # STT local offline con faster-whisper (small, int8, beam_size=5)
│   │   ├── parte_voz.py                      # Extracción de partes, normalización fonética y diálogo en tablet
│   │   ├── analisis.py                       # ContextBuilderAnomalias (Tools + RAG con citas)
│   │   └── cierres.py                        # Bloque G: parseo de NotaCierre y certificación CT-SVP-2025/2022
│   └── rag/
│       ├── indexador.py                      # Indexación en pgvector con metadatos (vigente, aplica_pia3)
│       └── buscador.py                       # Búsqueda híbrida BM25 + pgvector + grafo de correspondencias
├── evaluacion/
│   ├── datasets_entrega3.py                  # Datasets de las 7 tareas (audios, partes, respuestas, S1-S4, análisis, fotos, cierres)
│   ├── benchmark_modelos.py                  # Suite reproducible multi-modelo (determinista, STT, Ollama, NVIDIA NIM)
│   ├── evaluar_rag.py                        # Suite oficial de 71 preguntas sobre retrieval.json
│   └── evaluar_partes.py                     # Evaluación de extracción de partes y detección
└── tests/                                    # 60 tests automatizados
    ├── test_tools.py                         # 6 tools Pydantic estricto, reintentos y MCP
    ├── test_deteccion.py                     # Alertas S1-S4, conversión psi/bar y sensores
    ├── test_parte_voz.py                     # Números hablados, ambigüedades, decimales y correcciones
    ├── test_rag.py                           # Indexación pgvector, exclusión Rev. C y Context Builder
    ├── test_reglas_aprobacion.py             # 9 tests de casos límite del Bloque D
    ├── test_workflow_orquestacion.py         # Router, Revisor, Visión offline y grafo LangGraph (F01/F09/F10/S1)
    ├── test_durabilidad_y_ui.py              # Apagón sin-luz (F3), WAL retry, anti-duplicación (E3) y API :8090
    ├── test_cierres_certificacion.py         # Bloque G y validación 12/12 sobre cierres_ejemplo.json
    └── test_router_y_costos.py               # Router con escalamiento, caching SHA-256, FIFO, trazas+args, /api/costos
```

---

## 6. Interfaz Humana, Trazabilidad y Costos (`http://localhost:8090`)

El contenedor `sistem_agent` expone un panel Web y API REST para decisiones humanas y auditoría completa de cada decisión (modelo, herramientas con sus argumentos, tokens, costo y tiempo):

| Rol / Función | Endpoint | Transición / Respuesta | Efecto |
|---|---|---|---|
| **Panel Web** | `GET /` | HTML interactivo | Tablero con filtros, citas validadas, diferencias de cierre y botones por rol |
| **Estado y Checkpoints** | `GET /api/salud`, `/api/ordenes`, `/api/checkpoints` | JSON | Órdenes persistidas, pendientes de sincronización y checkpoints por `correlation_id` |
| **Trazas de Decisiones** | `GET /api/trazas?correlation_id=&orden_id=&paso=` | JSON | Modelo, `herramientas_detalle` (**tool + argumentos exactos**), tokens, TTFT, latencia, `cache_hit` y costo |
| **Costos y Presupuesto** | `GET /api/costos` | JSON | Costo por nota, costo por orden, presupuesto a 1.000 notas, cache hits, ahorro de contexto y desglose por modelo |
| **Planificador** | `POST /api/ordenes/{id}/aprobar` · `/rechazar` | `PendienteAprobacion` $\rightarrow$ `Aprobada` / `Rechazada` | Persiste en PostgreSQL, actualiza checkpoint y publica en `sistema/ordenes` |
| **Supervisor** | `POST /api/ordenes/{id}/cerrar` | `Ejecutada` (propio) $\rightarrow$ `Cerrada` | Cierra trabajo propio y publica en `sistema/ordenes` (`409` si es contratista) |
| **Inspector** | `POST /api/ordenes/{id}/certificar` · `/observar` | `Ejecutada` / `Observada` (contratista) $\rightarrow$ `Certificada` / `Observada` | Emite `HAB-AAAA-NNNN` + `monto_habilita_usd` calculado por `CT-SVP-2025/2022` |

---

## 7. Instrucciones de Ejecución, Benchmark y Pruebas

### 7.1. Configurar variables de entorno

```powershell
cd "D:\Cursos\Curso software agentico\agustin-volpe"
copy .env.example .env
```

Completar `NVIDIA_API_KEY` en `.env` (cuenta gratuita de NVIDIA NIM; `.env` está excluido en `.gitignore`).

### 7.2. Levantar la planta simulada y nuestro sistema

```powershell
# 1. Planta simulada (repositorio base)
cd "D:\Cursos\Curso software agentico\academia2026-tp"
docker compose up -d

# 2. Sistema de agentes PIA-3 (PC de planta: 4.0 CPU / 8.0 GB RAM)
cd "D:\Cursos\Curso software agentico\agustin-volpe"
docker compose up -d --build
```

- Visor del simulador: `http://localhost:8100`
- Panel humano, trazas y costos: `http://localhost:8090` (`/api/trazas`, `/api/costos`)

### 7.3. Ejecutar la suite completa de tests (60 tests)

```powershell
docker run --rm alumno-agustin-volpe-sistem_agent:latest pytest -v /app/tests
```

### 7.4. Ejecutar las evaluaciones y el benchmark multi-modelo (Entrega 3)

```powershell
# RAG (71 preguntas retrieval.json) y Partes
docker compose exec -e PYTHONPATH=/app/src:/app sistem_agent python -m evaluacion.evaluar_rag
docker compose exec -e PYTHONPATH=/app/src:/app sistem_agent python -m evaluacion.evaluar_partes

# Benchmark reproducible de las 7 tareas (determinista / stt / ollama / nvidia)
docker compose exec -e PYTHONPATH=/app/src:/app sistem_agent python -m evaluacion.benchmark_modelos --modo determinista --salida /tmp/det.json
docker compose exec -e PYTHONPATH=/app/src:/app sistem_agent python -m evaluacion.benchmark_modelos --modo nvidia --salida /tmp/nvidia.json
```

### 7.5. Ejecutar el corrector oficial (`corregir.py`)

Bajar primero cualquier stack local (`docker compose down`) para evitar colisiones MQTT:

```powershell
# Escenarios de verificación de la Entrega 3 (cortes de enlace y de luz)
python "D:\Cursos\Curso software agentico\academia2026-tp\correccion\corregir.py" `
  --repo "D:\Cursos\Curso software agentico\agustin-volpe" `
  --escenarios tormenta-perfecta fuga-sin-enlace sin-luz

# Suite acumulada Entregas 1, 2 y 3 (5 escenarios)
python "D:\Cursos\Curso software agentico\academia2026-tp\correccion\corregir.py" `
  --repo "D:\Cursos\Curso software agentico\agustin-volpe" `
  --escenarios martes-tranquilo tormenta-perfecta fuga-sin-enlace sin-luz contratista
```
