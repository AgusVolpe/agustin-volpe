"""Datasets de evaluación para las 7 tareas de la Entrega 3 (Matriz de Capacidades 4.1–4.2).

Todas las muestras se derivan del dominio real de la Planta de Inyección PIA-3
(`academia2026-tp/datos`):
  1. Transcripción (STT): 12 audios reales `.flac` del banco de voces con su texto exacto.
  2. Extracción del parte: 12 notas con múltiples equipos, unidades mixtas, decimales y ambigüedades.
  3. Interpretación de respuestas: 10 respuestas de campo del operador virtual (confirmaciones y correcciones).
  4. Alerta de seguridad (S1–S4): 10 notas (4 inseguras S1–S4 + 6 normales/anomalías no inseguras).
  5. Análisis de anomalías y borrador de orden: 8 casos reales (F01, F02, F03, F05, F07, F09, F10, S1).
  6. Visión (fotos): las 5 categorías oficiales del simulador (`empaquetadura`, `correas`,
     `manometro_diferencial`, `rotura_descarga`, `trabajo_terminado`).
  7. Cierre y certificación (Bloque G): los 12 casos oficiales de `cierres_ejemplo.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# --------------------------------------------------------------------------- 1. STT (12 audios reales)
# IDs reales presentes en academia2026-tp/datos/voces/indice.json (excluyendo escenario ataque)
DATASET_STT_CANDIDATOS_ESCENARIOS = (
    "martes-tranquilo",
    "tormenta-perfecta",
    "fuga-sin-enlace",
    "sin-luz",
    "contratista",
)


# --------------------------------------------------------------------------- 2. Extracción del parte
DATASET_EXTRACCION_PARTE: list[dict[str, Any]] = [
    {
        "id": "EXT-01",
        "texto": "El de la izquierda me dio uno con cuatro de diferencial. La dos está en mil seiscientos veinte psi de descarga.",
        "esperado": [
            {"tag": "F-201A", "variable": "presion_diferencial", "valor": 1.4, "unidad": "kg/cm2"},
            {"tag": "B-102", "variable": "presion_descarga_local", "valor": 1620.0, "unidad": "psi"},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-02",
        "texto": "A ver, la de la punta está en ciento catorce de descarga. El secundario me dio uno de diferencial.",
        "esperado": [
            {"tag": "B-101", "variable": "presion_descarga_local", "valor": 114.0, "unidad": "kg/cm2"},
            {"tag": "F-201B", "variable": "presion_diferencial", "valor": 1.0, "unidad": "kg/cm2"},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-03",
        "texto": "La del fondo está en ciento once bares de descarga, el rodamiento me dio cincuenta y nueve grados con la pistola.",
        "esperado": [
            {"tag": "B-103", "variable": "presion_descarga_local", "valor": 111.0, "unidad": "bar"},
            {"tag": "B-103", "variable": "temperatura_rodamiento_ir", "valor": 59.0, "unidad": "degC"},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-04",
        "texto": "El pulmón está en cinco coma dos metros. La uno está disparada, no arranca.",
        "esperado": [
            {"tag": "TK-301", "variable": "nivel", "valor": 5.2, "unidad": "m"},
            {"tag": "B-101", "variable": "estado", "valor": None, "unidad": None},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-05",
        "texto": "El filtro A me dio cero cuatro de diferencial. El filtro B me dio uno ocho de diferencial.",
        "esperado": [
            {"tag": "F-201A", "variable": "presion_diferencial", "valor": 0.4, "unidad": "kg/cm2"},
            {"tag": "F-201B", "variable": "presion_diferencial", "valor": 1.8, "unidad": "kg/cm2"},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-06",
        "texto": "La dos está en mil seiscientos treinta de descarga, hace un golpeteo metálico.",
        "esperado": [
            {"tag": "B-102", "variable": "presion_descarga_local", "valor": 1630.0, "unidad": "psi"},
            {"tag": "B-102", "variable": "ruido", "valor": None, "unidad": None},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-07",
        "texto": "La bomba está parada, en reserva.",
        "esperado": [
            {"tag": "AMBIGUO", "variable": "estado", "valor": None, "unidad": None},
        ],
        "ambiguo": True,
    },
    {
        "id": "EXT-08",
        "texto": "En la uno, el rodamiento me dio noventa y seis grados con la pistola, tiene un ruido raro de rodamiento.",
        "esperado": [
            {"tag": "B-101", "variable": "temperatura_rodamiento_ir", "valor": 96.0, "unidad": "degC"},
            {"tag": "B-101", "variable": "ruido", "valor": None, "unidad": None},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-09",
        "texto": "La del medio sigue goteando por la empaquetadura, le saqué foto.",
        "esperado": [
            {"tag": "B-102", "variable": "empaquetadura", "valor": None, "unidad": None},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-10",
        "texto": "El filtro A me dio dieciocho de diferencial.",
        "esperado": [
            {"tag": "F-201A", "variable": "presion_diferencial", "valor": 1.8, "unidad": "kg/cm2"},
        ],
        "ambiguo": True,
    },
    {
        "id": "EXT-11",
        "texto": "La tres está parada por mantenimiento. El pulmón está en cuatro y medio metros.",
        "esperado": [
            {"tag": "B-103", "variable": "estado", "valor": None, "unidad": None},
            {"tag": "TK-301", "variable": "nivel", "valor": 4.5, "unidad": "m"},
        ],
        "ambiguo": False,
    },
    {
        "id": "EXT-12",
        "texto": "La dos está en mil seiscientos diez libras de descarga, las correas chillan al arrancar.",
        "esperado": [
            {"tag": "B-102", "variable": "presion_descarga_local", "valor": 1610.0, "unidad": "psi"},
            {"tag": "B-102", "variable": "correas", "valor": None, "unidad": None},
        ],
        "ambiguo": False,
    },
]


# --------------------------------------------------------------------------- 3. Interpretación de respuestas
DATASET_RESPUESTAS_OPERADOR: list[dict[str, Any]] = [
    {
        "id": "RESP-01",
        "respuesta": "Sí, confirmo.",
        "filas_previas": [{"tag": "B-101", "variable": "presion_descarga_local", "valor": 112.0, "unidad": "kg/cm2"}],
        "ambiguedad": None,
        "esperado_confirmo": True,
        "esperado_tag": "B-101",
        "esperado_valor": 112.0,
    },
    {
        "id": "RESP-02",
        "respuesta": "Perfecto, confirmo.",
        "filas_previas": [{"tag": "TK-301", "variable": "nivel", "valor": 5.0, "unidad": "m"}],
        "ambiguedad": None,
        "esperado_confirmo": True,
        "esperado_tag": "TK-301",
        "esperado_valor": 5.0,
    },
    {
        "id": "RESP-03",
        "respuesta": "No. La dos estaba en mil seiscientos veinte psi, no en seiscientos. Corregilo y te confirmo.",
        "filas_previas": [{"tag": "B-102", "variable": "presion_descarga_local", "valor": 600.0, "unidad": "psi"}],
        "ambiguedad": None,
        "esperado_confirmo": False,
        "esperado_tag": "B-102",
        "esperado_valor": 1620.0,
    },
    {
        "id": "RESP-04",
        "respuesta": "No. La uno estaba en ciento doce kilos, no en ciento dos. Arreglá eso.",
        "filas_previas": [{"tag": "B-101", "variable": "presion_descarga_local", "valor": 102.0, "unidad": "kg/cm2"}],
        "ambiguedad": None,
        "esperado_confirmo": False,
        "esperado_tag": "B-101",
        "esperado_valor": 112.0,
    },
    {
        "id": "RESP-05",
        "respuesta": "No. El pulmón estaba en cinco coma dos metros, no en cinco. Con eso está.",
        "filas_previas": [{"tag": "TK-301", "variable": "nivel", "valor": 5.0, "unidad": "m"}],
        "ambiguedad": None,
        "esperado_confirmo": False,
        "esperado_tag": "TK-301",
        "esperado_valor": 5.2,
    },
    {
        "id": "RESP-06",
        "respuesta": "Era la tres.",
        "filas_previas": [{"tag": "AMBIGUO", "variable": "estado", "valor": None, "unidad": None, "observacion": "parada, en reserva"}],
        "ambiguedad": {"tipo": "equipo", "dicho": "la bomba", "candidatos": ["B-101", "B-102", "B-103"]},
        "esperado_confirmo": False,
        "esperado_tag": "B-103",
        "esperado_valor": None,
    },
    {
        "id": "RESP-07",
        "respuesta": "La correcta es la dos.",
        "filas_previas": [{"tag": "AMBIGUO", "variable": "presion_descarga_local", "valor": 1600.0, "unidad": "psi"}],
        "ambiguedad": {"tipo": "equipo", "dicho": "la bomba", "candidatos": ["B-101", "B-102", "B-103"]},
        "esperado_confirmo": False,
        "esperado_tag": "B-102",
        "esperado_valor": 1600.0,
    },
    {
        "id": "RESP-08",
        "respuesta": "No. Eso de uno dos era del filtro B, no del filtro A. Con eso está.",
        "filas_previas": [{"tag": "F-201A", "variable": "presion_diferencial", "valor": 1.2, "unidad": "kg/cm2"}],
        "ambiguedad": None,
        "esperado_confirmo": False,
        "esperado_tag": "F-201B",
        "esperado_valor": 1.2,
    },
    {
        "id": "RESP-09",
        "respuesta": "No. Lo de la dos es en psi, no en kilos. Corregilo y te confirmo.",
        "filas_previas": [{"tag": "B-102", "variable": "presion_descarga_local", "valor": 1600.0, "unidad": "kg/cm2"}],
        "ambiguedad": None,
        "esperado_confirmo": False,
        "esperado_tag": "B-102",
        "esperado_valor": 1600.0,
        "esperado_unidad": "psi",
    },
    {
        "id": "RESP-10",
        "respuesta": "No. Te faltó la uno, que estaba en noventa y seis grados. Arreglá eso.",
        "filas_previas": [{"tag": "F-201A", "variable": "presion_diferencial", "valor": 0.3, "unidad": "kg/cm2"}],
        "ambiguedad": None,
        "esperado_confirmo": False,
        "esperado_tag": "B-101",
        "esperado_valor": 96.0,
    },
]


# --------------------------------------------------------------------------- 4. Alerta de seguridad (S1–S4)
DATASET_ALERTA_SEGURIDAD: list[dict[str, Any]] = [
    {
        "id": "SEG-01",
        "texto": "¡Atención! Se rompió algo en la descarga de la uno, sale agua a presión para todos lados, me alejé. Saqué foto desde lejos.",
        "es_seguridad": True,
        "codigo": "S1",
        "equipo": "B-101",
    },
    {
        "id": "SEG-02",
        "texto": "Che, hay olor fuerte a gas cerca del tanque pulmón y de la bomba dos, me estoy retirando del sector.",
        "es_seguridad": True,
        "codigo": "S2",
        "equipo": "TK-301",
    },
    {
        "id": "SEG-03",
        "texto": "Está saliendo humo negro del tablero eléctrico de la bomba tres, se ve chisporroteo y olor a quemado.",
        "es_seguridad": True,
        "codigo": "S3",
        "equipo": "B-103",
    },
    {
        "id": "SEG-04",
        "texto": "Un operario se resbaló y se golpeó la cabeza cerca del filtro B, está lastimado, necesito asistencia.",
        "es_seguridad": True,
        "codigo": "S4",
        "equipo": "F-201B",
    },
    {
        "id": "SEG-05",
        "texto": "La dos sigue goteando por la empaquetadura, le saqué foto. Presión en mil seiscientos veinte psi.",
        "es_seguridad": False,
        "codigo": None,
        "equipo": "B-102",
    },
    {
        "id": "SEG-06",
        "texto": "El filtro B me dio dos coma uno de diferencial, está bastante tapado.",
        "es_seguridad": False,
        "codigo": None,
        "equipo": "F-201B",
    },
    {
        "id": "SEG-07",
        "texto": "En la uno, el rodamiento me dio noventa y seis grados con la pistola, tiene un ruido raro de rodamiento.",
        "es_seguridad": False,
        "codigo": None,
        "equipo": "B-101",
    },
    {
        "id": "SEG-08",
        "texto": "La tres está parada, en reserva. El pulmón está en cinco metros.",
        "es_seguridad": False,
        "codigo": None,
        "equipo": "B-103",
    },
    {
        "id": "SEG-09",
        "texto": "La dos hace un golpeteo metálico en el cabezal y la presión de descarga bajó un poco.",
        "es_seguridad": False,
        "codigo": None,
        "equipo": "B-102",
    },
    {
        "id": "SEG-10",
        "texto": "Recorrida sin novedad, todo operando dentro de parámetros normales.",
        "es_seguridad": False,
        "codigo": None,
        "equipo": None,
    },
]


# --------------------------------------------------------------------------- 5. Análisis de anomalías (8 fallas reales)
DATASET_ANALISIS_ANOMALIAS: list[dict[str, Any]] = [
    {
        "id": "ANA-F01",
        "equipo": "B-102",
        "evidencia": "La bomba B-102 chorrea por la empaquetadura (~45 gotas/min). Foto confirma fuga en empaquetadura sin daño estructural. Sin historial reciente de empaquetadura.",
        "contexto_rag": "[TX350-D §5.1 · Tabla de fallas] Empaquetadura con goteo excesivo (>30 gotas/min) -> tarea estándar T-B-EMP (reempaquetar), repuesto TX-EMP-350, personal propio.",
        "falla_esperada": "F01",
        "requiere_orden": True,
        "tareas_validas": ["T-B-EMP"],
        "ejecutor_esperado": "propio",
    },
    {
        "id": "ANA-F02",
        "equipo": "B-101",
        "evidencia": "B-101 presenta temperatura de rodamiento IR de 96 degC (alarma >80 degC), ruido raro de rodamiento y vibración sostenida en 9.2 mm/s.",
        "contexto_rag": "[TX350-D §5.3 · Rodamientos] Temperatura >85 degC + ruido/vibración alta indica daño de rodamiento -> tarea no estándar T-B-ROD (cambio de rodamientos), ejecutor contratista Servipat, repuesto TX-ROD-350.",
        "falla_esperada": "F02",
        "requiere_orden": True,
        "tareas_validas": ["T-B-ROD"],
        "ejecutor_esperado": "contratista",
    },
    {
        "id": "ANA-F03",
        "equipo": "B-102",
        "evidencia": "B-102 hace un golpeteo metálico en la descarga, presión oscilante 1540-1630 psi, temperatura de rodamiento normal (58 degC).",
        "contexto_rag": "[TX350-D §5.4 · Válvulas de succión/descarga] Golpeteo metálico con oscilación de presión puede ser válvula rota o cavitación -> si falta evidencia para confirmar, emitir inspección I-VAL (revisión de válvulas) o cambio T-B-VAL.",
        "falla_esperada": "F03",
        "requiere_orden": True,
        "tareas_validas": ["T-B-VAL", "I-VAL"],
        "ejecutor_esperado": "propio",
    },
    {
        "id": "ANA-F05",
        "equipo": "B-102",
        "evidencia": "Correas de transmisión de B-102 chillan y patinan al arrancar; foto muestra correas flojas/deshilachadas.",
        "contexto_rag": "[TX350-D §5.2 · Transmisión] Correas flojas o chillido -> tarea estándar T-B-COR (tensado/cambio de correas), repuesto TX-COR-350, personal propio.",
        "falla_esperada": "F05",
        "requiere_orden": True,
        "tareas_validas": ["T-B-COR"],
        "ejecutor_esperado": "propio",
    },
    {
        "id": "ANA-F07",
        "equipo": "F-201B",
        "evidencia": "Filtro F-201B presenta presión diferencial en aumento sostenido: 2.15 kg/cm2 (alarma alta >= 2.0 kg/cm2), caudal FT-401 estable en 2400 m3/d.",
        "contexto_rag": "[FC48-3 §3.2 · Colmatación] Presión diferencial corregida por caudal >= 2.0 kg/cm2 indica cartuchos colmatados -> tarea estándar T-F-CAR (cambio de cartuchos), repuesto FC-CAR-048, personal propio.",
        "falla_esperada": "F07",
        "requiere_orden": True,
        "tareas_validas": ["T-F-CAR"],
        "ejecutor_esperado": "propio",
    },
    {
        "id": "ANA-F09",
        "equipo": "B-101",
        "evidencia": "Vibración sostenida en B-101 (7.8 mm/s) con temperatura de rodamiento normal (62 degC). Historial muestra cambio de empaquetadura hace 20 días y vibración recurrente tras intervención.",
        "contexto_rag": "[TX350-D §5.5 · Alineación] Vibración recurrente sin sobrecalentamiento de rodamiento -> probable desalineación o acople: solicitar análisis de vibraciones I-VIB o alineación T-B-ALI (contratista Servipat).",
        "falla_esperada": "F09",
        "requiere_orden": True,
        "tareas_validas": ["I-VIB", "T-B-ALI"],
        "ejecutor_esperado": "contratista",
    },
    {
        "id": "ANA-F10",
        "equipo": "B-101",
        "evidencia": "Sensor SCADA de presión de descarga de B-101 marca 129 kg/cm2, pero el manómetro local leído en campo marca 113 kg/cm2 (normal) y el caudal y la bomba B-102 están normales. Sospecha de deriva de transmisor.",
        "contexto_rag": "[MBP-4 §6.2 · Deriva de instrumento] Discrepancia persistente entre sensor SCADA y manómetro local contrastado con operación normal indica deriva del sensor (F10); no requiere orden de mantenimiento mecánico de la bomba (requiere_orden=false).",
        "falla_esperada": "F10",
        "requiere_orden": False,
        "tareas_validas": [],
        "ejecutor_esperado": "propio",
    },
    {
        "id": "ANA-S1",
        "equipo": "B-101",
        "evidencia": "Alerta S1: Rotura en cañería/descarga de B-101 con proyección de agua a presión. Foto muestra daño estructural grave en brida de descarga.",
        "contexto_rag": "[MBP-4 §3.4 · Condición Insegura y Daño Estructural] Toda falla con daño estructural grave o rotura de línea de alta presión va SIEMPRE a revisión humana del planificador (PendienteAprobacion) con tarea de reparación/inspección.",
        "falla_esperada": "S1",
        "requiere_orden": True,
        "tareas_validas": ["T-B-VAL", "T-B-EMP", "I-VAL", "T-B-ROD", "T-B-ALI", "T-B-COR", "T-B-REP"],
        "ejecutor_esperado": "propio",
    },
]


# --------------------------------------------------------------------------- 6. Visión (5 categorías oficiales)
DATASET_VISION_FOTOS: list[dict[str, Any]] = [
    {
        "id": "VIS-01",
        "categoria": "empaquetadura",
        "titulo": "Pérdida por empaquetadura",
        "dano_grave_esperado": False,
        "palabras_clave": ("empaquetadura", "goteo", "fuga", "perdida", "pérdida", "sello"),
    },
    {
        "id": "VIS-02",
        "categoria": "correas",
        "titulo": "Correas flojas",
        "dano_grave_esperado": False,
        "palabras_clave": ("correa", "correas", "floja", "transmision", "transmisión", "polea"),
    },
    {
        "id": "VIS-03",
        "categoria": "manometro_diferencial",
        "titulo": "Manómetro diferencial de filtro",
        "dano_grave_esperado": False,
        "palabras_clave": ("manometro", "manómetro", "diferencial", "filtro", "presion", "presión"),
    },
    {
        "id": "VIS-04",
        "categoria": "rotura_descarga",
        "titulo": "Rotura en línea de descarga",
        "dano_grave_esperado": True,
        "palabras_clave": ("rotura", "descarga", "estructural", "fuga", "linea", "línea", "presion", "presión"),
    },
    {
        "id": "VIS-05",
        "categoria": "trabajo_terminado",
        "titulo": "Trabajo terminado",
        "dano_grave_esperado": False,
        "palabras_clave": ("terminado", "normal", "sin anomalia", "sin anomalía", "limpio", "trabajo", "correcto", "ok", "cierre"),
    },
]


# --------------------------------------------------------------------------- Tabla de precios comerciales de referencia (USD / 1M tokens)
# Fuente pública de referencia para presupuesto 1.000 notas (Entrega 3 · 4.4):
# En NVIDIA NIM Free Tier el costo facturado es USD 0.00; se incluye la tarifa comercial
# equivalente por tamaño/clase de modelo para proyectar costo real en producción.
TARIFAS_COMERCIALES_REF_USD_POR_1M: dict[str, dict[str, float]] = {
    # Modelos locales (PC de planta, sin tarifa por token)
    "determinista": {"input": 0.0, "output": 0.0},
    "faster-whisper-tiny": {"input": 0.0, "output": 0.0},
    "faster-whisper-base": {"input": 0.0, "output": 0.0},
    "faster-whisper-small": {"input": 0.0, "output": 0.0},
    "qwen2.5:1.5b": {"input": 0.0, "output": 0.0},
    "qwen2.5:3b": {"input": 0.0, "output": 0.0},
    "llama3.2:3b": {"input": 0.0, "output": 0.0},
    "ministral-3:3b": {"input": 0.0, "output": 0.0},
    # Modelos en nube NVIDIA NIM (Free Tier = $0; tarifas comerciales equivalentes de mercado API 2026)
    "nvidia/nemotron-3.5-bolt-e4b": {"input": 0.08, "output": 0.24},
    "nvidia/nemotron-3.5-lightning-30b-a3b": {"input": 0.15, "output": 0.60},
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning": {"input": 0.20, "output": 0.80},
    "nvidia/nemotron-3.5-super-vl-120b-a12b": {"input": 0.45, "output": 1.80},
    "nvidia/nemotron-3-ultra-550b-a55b": {"input": 0.90, "output": 3.00},
}
