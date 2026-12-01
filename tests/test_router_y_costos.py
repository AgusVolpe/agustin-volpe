"""Tests unitarios de Entrega 3 (Módulos 4.1–4.4):
- Router con escalamiento (local chico vs nube NVIDIA NIM + fallback automático sin enlace).
- Caching por SHA-256 (análisis LLM y visión VLM) y reducción de contexto.
- Orden FIFO estricto en cola persistida sin enlace.
- Registro auditable de cada decisión con herramientas y argumentos + GET /api/trazas y GET /api/costos.
- Alertas de seguridad S1-S4 con degradación controlada offline.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient

from sistema.config import Settings
from sistema.dominio.deteccion import DetectorPlanta
from sistema.integraciones.llm_cliente import (
    ClienteLLMLocal,
    SalidaAnalisisLLM,
    TrazaInvocacionLLM,
    calcular_costo_ref_usd,
)
from sistema.integraciones.vision import AnalizadorFotos
from sistema.interfaz.api_humana import crear_app_humana
from sistema.orquestacion.router_modelos import RouterModelos, compactar_contexto_analisis
from sistema.persistencia.repositorio import ItemColaAnalisis, RepositorioPlanta


def _settings_prueba(**kwargs) -> Settings:
    base = {
        "nvidia_api_key": "nvapi-fake-test-key",
        "llm_local_model": "qwen2.5:3b",
        "llm_cloud_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "llm_cloud_fallback_model": "nvidia/nemotron-3.5-bolt-e4b",
        "vlm_model": "nvidia/nemotron-3.5-bolt-e4b",
        "vlm_fallback_model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "usar_nube_analisis": True,
        "cache_habilitado": True,
        "max_chars_contexto_analisis": 600,
    }
    base.update(kwargs)
    return Settings(**base)


# ------------------------------------------------------------------ 1. Reducción de contexto y rutas
def test_compactar_contexto_elimina_duplicados_y_ahorra_tokens():
    texto_largo = "\n".join(
        [
            "Equipo: B-102 | Evidencia: goteo fuerte en empaquetadura",
            "Equipo: B-102 | Evidencia: goteo fuerte en empaquetadura",
            "   ",
            "[TX350-D §5.1] " + ("Detalle técnico extenso de procedimiento de empaquetadura. " * 25),
        ]
    )
    compacto, tok_ahorrados = compactar_contexto_analisis(texto_largo, max_chars=300)
    assert len(compacto) <= 300
    assert compacto.count("Equipo: B-102") == 1
    assert tok_ahorrados > 200


def test_router_seleccion_de_rutas_por_tarea_y_enlace():
    st = _settings_prueba()
    router = RouterModelos(llm_local=ClienteLLMLocal(settings=st, habilitar_ollama=False), settings=st, habilitar_nube=True)

    # Nivel 0: siempre determinista local, haya o no enlace
    for tarea in ("extraccion_parte", "interpretacion_respuestas", "alerta_seguridad", "reglas_aprobacion", "cierre_certificacion"):
        r_on = router.seleccionar_ruta(tarea, enlace_ok=True)
        r_off = router.seleccionar_ruta(tarea, enlace_ok=False)
        assert r_on.nivel == 0 and r_on.destino == "determinista-local"
        assert r_off.nivel == 0 and r_off.destino == "determinista-local"

    # Nivel 1: STT siempre local offline
    assert router.seleccionar_ruta("transcripcion_stt", enlace_ok=False).destino == "stt-local"

    # Nivel 2 con enlace / degradación controlada sin enlace
    assert router.seleccionar_ruta("analisis_anomalia", enlace_ok=True).destino == "nvidia-nim-cloud"
    assert router.seleccionar_ruta("analisis_anomalia", enlace_ok=True).modelo == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert router.seleccionar_ruta("analisis_anomalia", enlace_ok=False).destino == "ollama-local"
    assert router.seleccionar_ruta("analisis_anomalia", enlace_ok=False).modelo == "qwen2.5:3b"

    assert router.seleccionar_ruta("vision_fotos", enlace_ok=True).destino == "nvidia-nim-cloud"
    assert router.seleccionar_ruta("vision_fotos", enlace_ok=False).destino == "encolada-sin-enlace"


# ------------------------------------------------------------------ 2. Escalamiento, fallback automático y caching
def test_router_escala_a_nube_cachea_y_hace_fallback_a_local(monkeypatch):
    st = _settings_prueba()
    llm_local = ClienteLLMLocal(settings=st, habilitar_ollama=True)
    router = RouterModelos(llm_local=llm_local, settings=st, habilitar_nube=True)

    llamadas_nube: list[str] = []
    llamadas_local: list[str] = []

    def _fake_nube(modelo, prompt_sistema, prompt_usuario, herramientas_contexto, herramientas_detalle, tokens_ahorrados_contexto=0):
        llamadas_nube.append(modelo)
        if modelo == "nvidia/nemotron-3.5-lightning-30b-a3b":
            salida = SalidaAnalisisLLM(
                equipo_objetivo="F-201B",
                falla_principal="F07",
                requiere_orden=True,
                tareas_propuestas=["T-F-CAR"],
                ejecutor_propuesto="propio",
                citas_usadas=["FC48-3 §3.2"],
            )
            tr = TrazaInvocacionLLM(
                paso="analisis_anomalia",
                modelo=modelo,
                proveedor="nvidia-nim-cloud",
                herramientas_usadas=herramientas_contexto,
                herramientas_detalle=herramientas_detalle,
                tokens_entrada=300,
                tokens_salida=45,
                costo_usd=0.0,
                costo_ref_usd=calcular_costo_ref_usd(modelo, 300, 45),
                latencia_ms=950.0,
                ttft_ms=590.0,
                tokens_ahorrados_contexto=tokens_ahorrados_contexto,
                exito=True,
            )
            return salida, tr
        return None, TrazaInvocacionLLM(paso="analisis_anomalia", modelo=modelo, proveedor="nvidia-nim-cloud", exito=False, error="fail")

    def _fake_local(prompt_sistema, prompt_usuario, herramientas_contexto=None, herramientas_detalle=None):
        llamadas_local.append("qwen2.5:3b")
        salida = SalidaAnalisisLLM(
            equipo_objetivo="B-102",
            falla_principal="F01",
            requiere_orden=True,
            tareas_propuestas=["T-B-EMP"],
            ejecutor_propuesto="propio",
            citas_usadas=["TX350-D §5.1"],
        )
        return salida, TrazaInvocacionLLM(
            paso="analisis_anomalia",
            modelo="qwen2.5:3b",
            proveedor="ollama-local",
            herramientas_usadas=list(herramientas_contexto or []),
            herramientas_detalle=list(herramientas_detalle or []),
            tokens_entrada=280,
            tokens_salida=40,
            latencia_ms=6500.0,
            ttft_ms=2400.0,
            exito=True,
        )

    monkeypatch.setattr(router, "_invocar_nvidia_texto_stream", _fake_nube)
    monkeypatch.setattr(llm_local, "analizar_anomalia", _fake_local)

    tools_det = [{"tool": "consultar_equipos", "args": {"consulta": "F-201B"}}]
    # 1) Con enlace activo -> escala a nube
    out1, tr1 = router.analizar_anomalia("SYS", "F-201B diferencial 2.2", enlace_ok=True, herramientas_contexto=["consultar_equipos"], herramientas_detalle=tools_det)
    assert out1 is not None and out1.tareas_propuestas == ["T-F-CAR"]
    assert tr1[0].modelo == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert tr1[0].costo_ref_usd > 0
    assert tr1[0].cache_hit is False
    assert len(llamadas_nube) == 1

    # 2) Misma consulta -> CACHE HIT (0 tokens, 0 llamadas nuevas a la nube)
    out2, tr2 = router.analizar_anomalia("SYS", "F-201B diferencial 2.2", enlace_ok=True, herramientas_contexto=["consultar_equipos"], herramientas_detalle=tools_det)
    assert out2 is not None and out2.tareas_propuestas == ["T-F-CAR"]
    assert tr2[0].cache_hit is True
    assert tr2[0].tokens_entrada == 0 and tr2[0].costo_ref_usd == 0.0
    assert len(llamadas_nube) == 1

    # 3) Sin enlace -> fallback directo al modelo local sin tocar la nube
    out3, tr3 = router.analizar_anomalia("SYS", "B-102 goteo empaquetadura", enlace_ok=False, herramientas_contexto=["consultar_equipos"], herramientas_detalle=tools_det)
    assert out3 is not None and out3.tareas_propuestas == ["T-B-EMP"]
    assert tr3[0].modelo == "qwen2.5:3b" and tr3[0].proveedor == "ollama-local"
    assert len(llamadas_nube) == 1 and len(llamadas_local) == 1


def test_vision_cache_sha256_evita_reconsumo_de_tokens(monkeypatch):
    class _FakeAPI:
        def descargar_bytes(self, url: str) -> bytes:
            return b"JPEG_BYTES_IDENTICOS_ROTURA_01"

    st = _settings_prueba()
    analizador = AnalizadorFotos(api_client=_FakeAPI(), settings=st)  # type: ignore[arg-type]
    invocaciones = {"n": 0}

    def _fake_vlm(b64: str, modelo: str):
        invocaciones["n"] += 1
        return {"categoria_detectada": "rotura_descarga", "dano_estructural_grave": True, "descripcion": "Rotura descarga"}, 415, 42

    monkeypatch.setattr(analizador, "_invocar_modelo_nvidia", _fake_vlm)

    r1 = analizador.analizar_foto("/media/fotos/rotura_descarga/01.jpg", enlace_ok=True)
    r2 = analizador.analizar_foto("/media/fotos/rotura_descarga/01_reintento.jpg", enlace_ok=True)

    assert invocaciones["n"] == 1
    assert r1.cache_hit is False and r1.tokens_entrada == 415 and r1.costo_ref_usd > 0
    assert r2.cache_hit is True and r2.tokens_entrada == 0 and r2.costo_ref_usd == 0.0
    assert r2.dano_estructural_grave is True
    assert analizador.estadisticas_cache()["hits"] == 1


# ------------------------------------------------------------------ 3. Cola FIFO estricta sin enlace + API trazas/costos
def test_cola_sin_enlace_respeta_orden_fifo_estricto():
    repo = RepositorioPlanta(usar_memoria=True)
    for idx in range(1, 5):
        repo.encolar_evento_analisis(
            ItemColaAnalisis(
                evento_id=f"EV-FIFO-{idx}",
                correlation_id=f"CORR-{idx}",
                contexto_json={"orden": idx},
                requiere_enlace=(idx % 2 == 0),
            )
        )

    # Durante corte de enlace solo salen los locales (1 y 3), en orden
    solo_local = [it.evento_id for it in repo.obtener_eventos_analisis_pendientes(enlace_ok=False)]
    assert solo_local == ["EV-FIFO-1", "EV-FIFO-3"]

    # Al volver el enlace salen todos en orden FIFO exacto
    todos = [it.evento_id for it in repo.obtener_eventos_analisis_pendientes(enlace_ok=True)]
    assert todos == ["EV-FIFO-1", "EV-FIFO-2", "EV-FIFO-3", "EV-FIFO-4"]


def test_api_trazas_con_argumentos_y_resumen_costos():
    repo = RepositorioPlanta(usar_memoria=True)
    repo.registrar_traza_llm(
        correlation_id="NOTA-00001",
        paso="transcripcion_y_parte",
        modelo="faster-whisper-small-int8+codigo-determinista",
        proveedor="planta-local",
        herramientas=["transcribir_audio", "extraer_parte_de_texto"],
        herramientas_detalle=[
            {"tool": "transcribir_audio", "args": {"nota_id": "NOTA-00001"}},
            {"tool": "extraer_parte_de_texto", "args": {"nota_id": "NOTA-00001", "filas_n": 2}},
        ],
        latencia_ms=1200.0,
    )
    repo.registrar_traza_llm(
        correlation_id="EV-001",
        orden_id="OT-F-201B-T-F-CAR-001",
        paso="analisis_anomalia",
        modelo="nvidia/nemotron-3.5-lightning-30b-a3b",
        proveedor="nvidia-nim-cloud",
        herramientas=["consultar_equipos", "buscar_en_manuales"],
        herramientas_detalle=[
            {"tool": "consultar_equipos", "args": {"consulta": "F-201B"}},
            {"tool": "buscar_en_manuales", "args": {"equipo": "F-201B", "solo_vigentes": True}},
        ],
        tokens_entrada=310,
        tokens_salida=48,
        costo_usd=0.0,
        costo_ref_usd=0.000075,
        latencia_ms=1050.0,
        ttft_ms=610.0,
        tokens_ahorrados_contexto=180,
    )

    app = crear_app_humana(repo=repo, publicar_orden_fn=lambda o: None)
    client = TestClient(app)

    r_tr = client.get("/api/trazas", params={"orden_id": "OT-F-201B-T-F-CAR-001"})
    assert r_tr.status_code == 200
    trazas = r_tr.json()
    assert len(trazas) == 1
    assert trazas[0]["herramientas_detalle"][0]["args"]["consulta"] == "F-201B"
    assert trazas[0]["ttft_ms"] == 610.0

    r_cos = client.get("/api/costos")
    assert r_cos.status_code == 200
    costos = r_cos.json()
    assert costos["notas_procesadas"] == 1
    assert costos["tokens_entrada_total"] == 310
    assert costos["tokens_ahorrados_contexto"] == 180
    assert costos["costo_free_tier_usd"] == 0.0
    assert costos["costo_ref_total_usd"] > 0.0
    assert "nvidia/nemotron-3.5-lightning-30b-a3b" in costos["por_modelo"]


def test_seguridad_determinista_100_por_ciento_sin_nube():
    det = DetectorPlanta({"equipos": [{"tag": "B-101", "nombres": ["la uno"]}, {"tag": "TK-301", "nombres": ["tanque pulmon"]}, {"tag": "F-201B", "nombres": ["filtro b"]}], "sensores": []})
    now = datetime.now(timezone.utc)
    r_gas = det.evaluar_seguridad_nota("S2", now, "Che, hay olor fuerte a gas cerca del tanque pulmón.")
    r_les = det.evaluar_seguridad_nota("S4", now, "Un operario se golpeó la cabeza cerca del filtro B, está lastimado.")
    r_ok = det.evaluar_seguridad_nota("OK", now, "La dos sigue goteando por la empaquetadura.")
    assert r_gas.es_inseguro and r_gas.codigo == "S2"
    assert r_les.es_inseguro and r_les.codigo == "S4"
    assert not r_ok.es_inseguro


def test_blindaje_anti_alucinacion_equipo_en_workflow():
    """Si un LLM alucina equipo='B-102' para un evento del filtro F-201B, el consolidador corrige a F-201B."""
    from pathlib import Path
    from unittest.mock import MagicMock
    import yaml
    from planta_contrato import EventoSistema, TipoEvento
    from sistema.dominio.deteccion import ContextoEscalado
    from sistema.integraciones.tools import PlantaTools
    from sistema.orquestacion.workflow_orden import WorkflowOrdenTrabajo
    from sistema.rag.buscador import BuscadorRAG

    ruta_mat = next(p for p in (Path("/opt/planta_datos/materiales.yaml"), Path("../academia2026-tp/datos/materiales.yaml")) if p.exists())
    ruta_pl = next(p for p in (Path("/opt/planta_datos/planta.yaml"), Path("../academia2026-tp/datos/planta.yaml")) if p.exists())
    mat = yaml.safe_load(ruta_mat.read_text(encoding="utf-8"))
    pl = yaml.safe_load(ruta_pl.read_text(encoding="utf-8"))

    api = MagicMock()
    api.obtener_materiales.return_value = mat
    api.obtener_planta.return_value = pl
    api.obtener_estado.return_value = {"bombas": {"B-101": {"estado": "marcha"}, "B-102": {"estado": "marcha"}, "B-103": {"estado": "parada"}}}
    api.obtener_historial_ordenes.return_value = []
    api.obtener_historian.return_value = {"muestras": [{"valor": 2.2}]}

    llm_alucinado = MagicMock(spec=ClienteLLMLocal)
    llm_alucinado.analizar_anomalia.return_value = (
        SalidaAnalisisLLM(
            equipo_objetivo="B-102",  # alucinación de equipo ajeno
            falla_principal="F02",
            requiere_orden=True,
            tareas_propuestas=["T-B-VAL"],
            ejecutor_propuesto="propio",
            citas_usadas=[],
        ),
        TrazaInvocacionLLM(paso="analisis_anomalia", modelo="mock-llm", proveedor="mock", exito=True),
    )

    wf = WorkflowOrdenTrabajo(tools=PlantaTools(api_client=api), buscador_rag=BuscadorRAG(indexador=None), llm_cliente=llm_alucinado)
    ctx = ContextoEscalado(
        evento=EventoSistema(
            id="EV-SENS-F-201B-TEST",
            ts=datetime(2026, 11, 6, 12, 0, tzinfo=timezone.utc),
            tipo=TipoEvento.escalado,
            equipo="F-201B",
            origen="sensor",
            resumen="Desvío sostenido en sensor F-201B/presion_diferencial: 2.3 kg/cm2",
        ),
        motivos_anomalia=["presion_diferencial >= 2.0"],
    )
    res = wf.ejecutar(ctx, ts_decision=datetime(2026, 11, 6, 12, 1, tzinfo=timezone.utc), enlace_ok=True)
    assert res.orden_final is not None
    assert res.orden_final.equipo == "F-201B"
    assert res.orden_final.tareas == ["T-F-CAR"]

