from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.rag_engine import MotorRAGGrounded
from src.react_agent import AgenteMobiliarioReAct

st.set_page_config(
    page_title="Cotizador y Asistente RAG/ReAct — Mobiliario a Medida",
    page_icon="🪵",
    layout="wide",
)

MODEL_PATH = Path("model/modelo_cotizacion.joblib")
DATA_PATH = Path("data/mobiliario_dataset.csv")

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Faltan archivos del modelo o dataset. Ejecuta primero `python train_model.py`.")
    st.stop()


@st.cache_resource
def cargar_modelos():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def cargar_rag():
    return MotorRAGGrounded("data/normativa_y_fichas.md")


@st.cache_data
def cargar_datos():
    return pd.read_csv(DATA_PATH)


if "historial_qa" not in st.session_state:
    st.session_state.historial_qa = []

if "idx_pregunta" not in st.session_state:
    st.session_state.idx_pregunta = 0

modelos = cargar_modelos()
rag_motor = cargar_rag()
df_hist = cargar_datos()

st.title("🪵 Asistente Inteligente de Cotización y Normativa — Mobiliario a Medida")
st.caption(
    "Proyecto Final · Inteligencia Artificial 1 · Modelo predictivo ML + Pipeline RAG Grounded + Agente ReAct"
)

tab1, tab2, tab3 = st.tabs([
    "1. Cotizador Predictivo (ML)",
    "2. Asistente RAG y Agente ReAct",
    "3. Sesgos y Marco Normativo / Ley de IA",
])

with tab1:
    st.subheader("Estimación de Costo y Tiempo de Fabricación")
    col_form, col_res = st.columns([1, 1.2])

    with col_form:
        tipo_mueble = st.selectbox(
            "Tipo de mueble",
            ["Cocina integral", "Closet", "Centro de entretenimiento", "Escritorio / oficina"],
        )
        material = st.selectbox(
            "Material principal",
            ["Melamina RH", "MDF lacado", "Madera maciza", "Enchapado natural"],
        )
        herraje = st.selectbox(
            "Línea de herrajes",
            ["Estándar", "Cierre lento", "Premium / push"],
        )
        metros_cuadrados = st.slider("Área / dimensión estimada (m²)", 1.5, 12.0, 5.5, step=0.25)
        complejidad = st.slider("Complejidad de diseño (1 a 5)", 1, 5, 3)

        entrada_df = pd.DataFrame([{
            "tipo_mueble": tipo_mueble,
            "material": material,
            "herraje": herraje,
            "metros_cuadrados": metros_cuadrados,
            "complejidad_1_a_5": complejidad,
        }])

    with col_res:
        costo_pred = float(modelos["costo"].predict(entrada_df)[0])
        dias_pred = int(round(float(modelos["dias"].predict(entrada_df)[0])))
        anticipo_pred = costo_pred * 0.5

        def fmt_cop(valor: float) -> str:
            entero = int(round(valor))
            return "$ " + f"{entero:,}".replace(",", ".")

        m1, m2, m3 = st.columns([1.25, 1.25, 0.75])
        m1.metric("Costo estimado", fmt_cop(costo_pred))
        m1.caption("Pesos colombianos (COP)")

        m2.metric("Anticipo ref. (50%)", fmt_cop(anticipo_pred))
        m2.caption("Pesos colombianos (COP)")

        m3.metric("Tiempo estimado", f"{dias_pred} días")
        m3.caption("Fabricación ref.")

        st.info(
            "Estimación orientativa basada en datos históricos de referencia. "
            "La cotización definitiva requiere validación técnica y visita/medición en sitio."
        )

        st.markdown("**Distribución histórica de costos por material (COP)**")
        promedio_mat = df_hist.groupby("material")["costo_estimado_cop"].mean().sort_values(ascending=False)
        st.bar_chart(promedio_mat)

with tab2:
    st.subheader("Consulta Documental Grounded y Agente Autónomo ReAct")
    st.caption(
        "El asistente responde sobre políticas y materiales únicamente con evidencia del documento; "
        "si no hay respaldo, se abstiene de inventar."
    )

    contexto_actual = {
        "tipo_mueble": tipo_mueble,
        "material": material,
        "herraje": herraje,
        "metros_cuadrados": metros_cuadrados,
        "complejidad_1_a_5": complejidad,
    }

    texto_actual = st.text_input(
        "Escribe tu consulta (ej. '¿Cómo es el tema del anticipo?', '¿Qué garantía tiene?', '¿Qué herrajes manejan?', '¿Qué colores hay?')",
        value="",
        key=f"caja_consulta_{st.session_state.idx_pregunta}",
    )

    col_btn1, col_btn2 = st.columns([1, 5])
    with col_btn1:
        enviar_clic = st.button("Consultar al Agente")
    with col_btn2:
        if st.session_state.historial_qa and st.button("Limpiar historial"):
            st.session_state.historial_qa = []
            st.session_state.idx_pregunta += 1
            st.rerun()

    if enviar_clic and texto_actual.strip():
        pregunta_enviada = texto_actual.strip()
        q_lower = pregunta_enviada.lower()

        pide_cotizacion_mueble = any(
            frase in q_lower
            for frase in ["cotiza", "cotizar", "estima", "estimar", "presupuesto del mueble", "cuanto vale el mueble", "cuánto vale el mueble"]
        )

        res_rag = rag_motor.responder(pregunta_enviada)
        agente_turno = AgenteMobiliarioReAct()

        if pide_cotizacion_mueble:
            res_agente = agente_turno.ejecutar_paso(
                pregunta_enviada,
                contexto_cotizacion=contexto_actual,
            )
            respuesta_final = res_agente["respuesta"]
            traza_final = res_agente.get("traza", [])
        else:
            respuesta_final = res_rag["respuesta"]
            traza_final = [
                {
                    "pensamiento": "La consulta requiere verificación documental o abstención si no existe evidencia.",
                    "accion": f"rag_lookup('{pregunta_enviada}')",
                    "observacion": "Evidencia encontrada." if res_rag["grounded"] else "Sin evidencia verificada; se aplica abstención.",
                }
            ]

        st.session_state.historial_qa.append({
            "turno": len(st.session_state.historial_qa) + 1,
            "pregunta": pregunta_enviada,
            "respuesta": respuesta_final,
            "traza": traza_final,
        })
        st.session_state.idx_pregunta += 1
        st.rerun()

    for item in reversed(st.session_state.historial_qa):
        turno = item["turno"]
        st.markdown(f"**Turno #{turno} — Tú:** {item['pregunta']}")
        st.markdown(f"**Agente:** {item['respuesta']}")
        with st.expander(f"Ver ciclo Pensamiento → Acción → Observación (Turno #{turno})"):
            for paso in item["traza"]:
                st.write(f"- **Pensamiento:** {paso['pensamiento']}")
                st.write(f"- **Acción:** `{paso['accion']}`")
                st.write(f"- **Observación:** {paso['observacion']}")
        st.divider()

with tab3:
    st.subheader("Análisis de Sesgos y Marco Normativo / Ley de IA")
    st.markdown(
        """
        - **Sesgo de datos y contexto:** El dataset inicial es sintético y de referencia; en producción puede presentar sesgo regional, estacionalidad en precios de tableros/herrajes o subrepresentación de diseños atípicos. Para mitigarlo, se exige validación humana y actualización periódica del corpus.
        - **Control anti-alucinaciones:** El pipeline RAG condiciona las respuestas documentales a los fragmentos recuperados y declara explícitamente la ausencia de evidencia cuando la consulta está fuera de la base documental.
        - **Buenas prácticas y regulación de IA:** Se promueve transparencia sobre el carácter asistencial/orientativo de la predicción, protección de datos personales en solicitudes de clientes y alineación con principios éticos y marcos regulatorios vigentes aplicables al uso responsable de sistemas de inteligencia artificial.
        """
    )