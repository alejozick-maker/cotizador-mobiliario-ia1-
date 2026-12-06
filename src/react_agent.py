from typing import Any, Dict, List, Optional
import joblib
import pandas as pd

from src.rag_engine import MotorRAGGrounded


class AgenteMobiliarioReAct:
    def __init__(
        self,
        ruta_modelo: str = "model/modelo_cotizacion.joblib",
        ruta_docs: str = "data/normativa_y_fichas.md",
    ):
        paquete = joblib.load(ruta_modelo)
        self.modelo_costo = paquete["costo"]
        self.modelo_dias = paquete["dias"]
        self.rag = MotorRAGGrounded(ruta_docs)
        self.memoria: List[Dict[str, str]] = []

    def tool_predecir_cotizacion(
        self,
        tipo_mueble: str,
        material: str,
        herraje: str,
        metros_cuadrados: float,
        complejidad_1_a_5: int,
    ) -> Dict[str, Any]:
        entrada = pd.DataFrame([{
            "tipo_mueble": tipo_mueble,
            "material": material,
            "herraje": herraje,
            "metros_cuadrados": float(metros_cuadrados),
            "complejidad_1_a_5": int(complejidad_1_a_5),
        }])
        costo = float(self.modelo_costo.predict(entrada)[0])
        dias = int(round(float(self.modelo_dias.predict(entrada)[0])))
        anticipo = costo * 0.5
        return {
            "costo_estimado_cop": round(costo),
            "anticipo_50_cop": round(anticipo),
            "dias_fabricacion": dias,
        }

    def tool_consultar_normativa(self, consulta: str) -> Dict[str, Any]:
        return self.rag.responder(consulta)

    def ejecutar_paso(
        self,
        mensaje_usuario: str,
        contexto_cotizacion: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        msg_lower = mensaje_usuario.lower()
        traza: List[Dict[str, str]] = []

        if any(k in msg_lower for k in ["cotiz", "costo", "precio", "cuánto", "cuanto", "días", "dias", "estim"]):
            datos = contexto_cotizacion or {
                "tipo_mueble": "Cocina integral",
                "material": "Melamina RH",
                "herraje": "Cierre lento",
                "metros_cuadrados": 6.0,
                "complejidad_1_a_5": 3,
            }
            pensamiento = (
                "El usuario solicita una estimación de costo o tiempo. Debo invocar la herramienta "
                "predictiva con los parámetros del proyecto y verificar condiciones comerciales."
            )
            accion = f"tool_predecir_cotizacion({datos})"
            res_pred = self.tool_predecir_cotizacion(**datos)
            observacion = (
                f"Costo estimado: ${res_pred['costo_estimado_cop']:,} COP | "
                f"Anticipo 50%: ${res_pred['anticipo_50_cop']:,} COP | "
                f"Tiempo estimado: {res_pred['dias_fabricacion']} días."
            )
            respuesta_final = (
                f"Estimación orientativa para {datos['tipo_mueble']} ({datos['metros_cuadrados']} m², "
                f"{datos['material']}, herraje {datos['herraje']}, complejidad {datos['complejidad_1_a_5']}/5): "
                f"**${res_pred['costo_estimado_cop']:,} COP** (anticipo de referencia del 50%: "
                f"**${res_pred['anticipo_50_cop']:,} COP**) y **{res_pred['dias_fabricacion']} días** estimados de taller. "
                "Sujeto a levantamiento de medidas en sitio."
            )
            traza.append({"pensamiento": pensamiento, "accion": accion, "observacion": observacion})
        else:
            pensamiento = (
                "El usuario consulta políticas, materiales, garantías o condiciones. Debo consultar "
                "el motor RAG grounded y responder solo si existe evidencia verificada."
            )
            accion = f"tool_consultar_normativa('{mensaje_usuario}')"
            res_rag = self.tool_consultar_normativa(mensaje_usuario)
            observacion = f"Grounded={res_rag['grounded']} | Fuentes={len(res_rag['fuentes'])} fragmentos."
            respuesta_final = res_rag["respuesta"]
            traza.append({"pensamiento": pensamiento, "accion": accion, "observacion": observacion})

        self.memoria.append({"usuario": mensaje_usuario, "asistente": respuesta_final})
        return {
            "respuesta": respuesta_final,
            "traza": traza,
            "turnos_memoria": len(self.memoria),
        }