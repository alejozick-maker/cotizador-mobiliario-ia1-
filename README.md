# Asistente Inteligente de Cotización y Normativa — Mobiliario a Medida

**Proyecto Final — Inteligencia Artificial 1**  
**Institución Universitaria de Colombia** · Ingeniería de Sistemas  
**Docente:** Amaury Giovanni Méndez Aguirre  

---

## 1. Planteamiento del Problema e Impacto en el Contexto Colombiano
En talleres y estudios de diseño de mobiliario arquitectónico a medida en Colombia (cocinas integrales, clósets, centros de entretenimiento y mobiliario de oficina), elaborar estimaciones iniciales de costo y tiempos de taller suele depender de cálculos manuales dispersos o consultas repetitivas sobre materiales, herrajes y condiciones comerciales.

Esta solución integra un modelo predictivo de Machine Learning con un pipeline RAG *grounded* y un agente autónomo bajo el patrón ReAct dentro de una aplicación web interactiva en Streamlit, con el fin de:
- Agilizar la estimación orientativa de costos (COP), anticipo de referencia y días estimados de fabricación.
- Centralizar y verificar respuestas sobre materiales, herrajes, garantías y políticas comerciales sin inventar información.
- Brindar trazabilidad del razonamiento y apoyo humano en la toma de decisiones comerciales y técnicas.

---

## 2. Arquitectura del Sistema
```text
                    +-----------------------------------+
                    |   Interfaz Web Interactiva        |
                    |   (Streamlit - app.py)            |
                    +-----------------+-----------------+
                                      |
             +------------------------+------------------------+
             |                                                 |
             v                                                 v
+-------------------------+                       +-------------------------+
|   Modelo Predictivo ML  |                       |   Agente Autónomo ReAct |
| (RandomForestRegressor) |                       | (Pensamiento -> Acción  |
| - Costo estimado (COP)  |                       |  -> Observación)        |
| - Días de fabricación   |                       | - Tool: Cotización ML   |
+------------+------------+                       | - Tool: RAG Grounded    |
             ^                                    | - Memoria de sesión     |
             |                                    +------------+------------+
             |                                                 |
+------------+------------+                       +------------+------------+
| Dataset Depurado        |                       | Base Documental RAG     |
| (mobiliario_dataset.csv)|                       | (normativa_y_fichas.md) |
+-------------------------+                       +-------------------------+