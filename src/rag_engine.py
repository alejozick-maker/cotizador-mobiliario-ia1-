import re
from pathlib import Path
from typing import Dict, List


def _normalizar(texto: str) -> str:
    texto = texto.lower()
    reemplazos = str.maketrans("áéíóúüñ", "aeiouun")
    texto = texto.translate(reemplazos)
    return re.sub(r"[^a-z0-9\s]", " ", texto)


def _contiene_termino(texto_norm: str, termino: str) -> bool:
    t = _normalizar(termino).strip()
    if not t:
        return False
    return re.search(rf"\b{re.escape(t)}\b", texto_norm) is not None


def cargar_y_trocear_documento(
    ruta_md: str = "data/normativa_y_fichas.md",
) -> List[Dict[str, str]]:
    ruta = Path(ruta_md)
    if not ruta.exists():
        return []

    texto = ruta.read_text(encoding="utf-8").strip()
    if not texto:
        return []

    lineas = [ln.strip() for ln in texto.splitlines() if ln.strip()]
    chunks: List[Dict[str, str]] = []
    seccion_actual = "Normativa y Fichas"

    for ln in lineas:
        if ln.startswith("## "):
            seccion_actual = ln.replace("## ", "").strip()
        elif ln.startswith("# "):
            continue
        elif ln.startswith("- "):
            contenido = ln[2:].strip()
            chunks.append({
                "seccion": seccion_actual,
                "contenido": contenido,
                "texto_completo": f"[{seccion_actual}] {contenido}",
            })

    return chunks


class MotorRAGGrounded:
    MENSAJE_SIN_EVIDENCIA = (
        "En el momento no cuento con información verificada en la base documental "
        "para responder esa consulta con certeza (por ejemplo, precio por lámina, peso exacto "
        "o medidas específicas no registradas), y prefiero no inventar datos."
    )

    REGLAS_TEMA = [
        (["garantia", "garantía", "12", "meses", "defectos"], "garantia:"),
        (["melamina", "rh", "humedad", "vapor", "particulas", "partículas", "baño", "baños", "cocina"], "melamina rh:"),
        (["mdf", "lacado", "madera", "maciza", "enchapado", "chapa", "alabeo", "pintado"], "mdf lacado:"),
        (["color", "colores", "tono", "tonos", "acabado", "acabados", "maderado", "blanco", "nogal", "roble"], "colores disponibles:"),
        (["canto", "cantos", "pvc", "abs", "borde", "bordes", "sellar", "sellado"], "cantos y proteccion:"),
        (["herraje", "herrajes", "cierre", "lento", "push", "bisagra", "corredera", "tirador"], "lineas de herrajes:"),
        (["anticipo", "pago", "pagos", "saldo", "50", "cuota", "cuotas"], "anticipo y pagos:"),
        (["tiempo", "tiempos", "dias", "días", "entrega", "taller", "demora", "complejidad", "medida", "medidas"], "tiempos de fabricacion y medicion:"),
    ]

    def __init__(self, ruta_md: str = "data/normativa_y_fichas.md"):
        self.ruta_md = ruta_md
        self.chunks = cargar_y_trocear_documento(ruta_md)

    def _limpiar_etiqueta_chunk(self, texto_completo: str) -> str:
        # Quita el prefijo [Sección] y **Título:** para redactar de forma natural
        sin_sec = re.sub(r"^\[[^\]]+\]\s*", "", texto_completo).strip()
        sin_negrita = sin_sec.replace("**", "")
        return sin_negrita

    def _componer_respuesta_coherente(self, consulta: str, recuperados: List[Dict[str, object]]) -> str:
        principal = recuperados[0]
        cuerpo = self._limpiar_etiqueta_chunk(str(principal["texto"]))
        fuente_ref = f"Fragmento {principal['indice']}"

        if len(recuperados) > 1:
            secundario = recuperados[1]
            cuerpo_sec = self._limpiar_etiqueta_chunk(str(secundario["texto"]))
            fuente_ref = f"Fragmentos {principal['indice']} y {secundario['indice']}"
            return (
                f"De acuerdo con la documentación ({fuente_ref}), {cuerpo[0].lower() + cuerpo[1:] if len(cuerpo) > 1 else cuerpo} "
                f"Además, ten en cuenta que {cuerpo_sec[0].lower() + cuerpo_sec[1:] if len(cuerpo_sec) > 1 else cuerpo_sec}"
            )

        return f"De acuerdo con la documentación ({fuente_ref}), {cuerpo[0].lower() + cuerpo[1:] if len(cuerpo) > 1 else cuerpo}"

    def recuperar(self, consulta: str, top_k: int = 2) -> List[Dict[str, object]]:
        self.chunks = cargar_y_trocear_documento(self.ruta_md)
        if not self.chunks:
            return []

        q_norm = _normalizar(consulta).strip()
        if not q_norm:
            return []

        # Preguntas explícitas sobre datos no registrados en la base
        if _contiene_termino(q_norm, "lamina") or _contiene_termino(q_norm, "lámina"):
            if not any(_contiene_termino(q_norm, t) for t in ["melamina", "rh", "mdf", "madera", "color", "garantia"]):
                return []

        if any(_contiene_termino(q_norm, p) for p in ["pesa", "peso", "mide", "medir"]):
            if not any(_contiene_termino(q_norm, p) for p in ["garantia", "anticipo", "tiempo", "tiempos", "medidas"]):
                return []

        encontrados: List[Dict[str, object]] = []
        indices_usados = set()

        # 1. Coincidencia por reglas temáticas
        for disparadores, prefijo_objetivo in self.REGLAS_TEMA:
            if any(_contiene_termino(q_norm, d) for d in disparadores):
                for idx, ch in enumerate(self.chunks):
                    c_norm = _normalizar(ch["texto_completo"])
                    if prefijo_objetivo in c_norm and idx not in indices_usados:
                        indices_usados.add(idx)
                        encontrados.append({
                            "indice": idx + 1,
                            "puntaje": 10,
                            "texto": ch["texto_completo"],
                        })
                        break

        if encontrados:
            return encontrados[:top_k]

        # 2. Búsqueda flexible por palabras clave de la consulta
        ignorar = {
            "que", "qué", "cual", "cuál", "como", "cómo", "para", "por",
            "los", "las", "una", "uno", "del", "con", "es", "son", "tiene",
            "tienen", "hay", "sobre", "un", "el", "la", "de", "en", "y", "o",
        }
        tokens_q = {t for t in q_norm.split() if len(t) > 2 and t not in ignorar}
        if not tokens_q:
            return []

        puntuados = []
        for idx, ch in enumerate(self.chunks):
            c_norm = _normalizar(ch["texto_completo"])
            hits = sum(1 for tok in tokens_q if _contiene_termino(c_norm, tok))
            if hits >= 1:
                puntuados.append((hits, idx, ch))

        puntuados.sort(key=lambda item: item[0], reverse=True)
        for _, idx, ch in puntuados[:top_k]:
            encontrados.append({
                "indice": idx + 1,
                "puntaje": puntuados[0][0],
                "texto": ch["texto_completo"],
            })

        return encontrados

    def responder(self, consulta: str) -> Dict[str, object]:
        recuperados = self.recuperar(consulta, top_k=2)

        if not recuperados:
            return {
                "respuesta": self.MENSAJE_SIN_EVIDENCIA,
                "grounded": False,
                "fuentes": [],
            }

        respuesta = self._componer_respuesta_coherente(consulta, recuperados)

        return {
            "respuesta": respuesta,
            "grounded": True,
            "fuentes": recuperados,
        }