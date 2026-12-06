import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)

rng = np.random.default_rng(42)
n = 400

tipos_mueble = ["Cocina integral", "Closet", "Centro de entretenimiento", "Escritorio / oficina"]
materiales = ["Melamina RH", "MDF lacado", "Madera maciza", "Enchapado natural"]
herrajes = ["Estándar", "Cierre lento", "Premium / push"]

df = pd.DataFrame({
    "tipo_mueble": rng.choice(tipos_mueble, size=n),
    "material": rng.choice(materiales, size=n, p=[0.4, 0.25, 0.15, 0.2]),
    "herraje": rng.choice(herrajes, size=n, p=[0.35, 0.45, 0.2]),
    "metros_cuadrados": np.round(rng.uniform(1.5, 12.0, size=n), 2),
    "complejidad_1_a_5": rng.integers(1, 6, size=n),
})

mult_material = {
    "Melamina RH": 280_000,
    "MDF lacado": 420_000,
    "Madera maciza": 650_000,
    "Enchapado natural": 510_000,
}
plus_herraje = {
    "Estándar": 120_000,
    "Cierre lento": 320_000,
    "Premium / push": 650_000,
}
plus_tipo = {
    "Cocina integral": 450_000,
    "Closet": 250_000,
    "Centro de entretenimiento": 180_000,
    "Escritorio / oficina": 150_000,
}

base_costo = (
    df["metros_cuadrados"] * df["material"].map(mult_material)
    + df["herraje"].map(plus_herraje)
    + df["tipo_mueble"].map(plus_tipo)
    + df["complejidad_1_a_5"] * 140_000
    + rng.normal(0, 120_000, size=n)
)
df["costo_estimado_cop"] = np.maximum(450_000, np.round(base_costo, -3))

dias_estimados = (
    5
    + df["metros_cuadrados"] * 0.9
    + df["complejidad_1_a_5"] * 2.2
    + np.where(df["material"] == "MDF lacado", 5, 0)
    + rng.normal(0, 1.5, size=n)
)
df["dias_fabricacion"] = np.maximum(4, np.round(dias_estimados).astype(int))

df.to_csv("data/mobiliario_dataset.csv", index=False)

X = df[["tipo_mueble", "material", "herraje", "metros_cuadrados", "complejidad_1_a_5"]]
y_costo = df["costo_estimado_cop"]
y_dias = df["dias_fabricacion"]

preprocesador = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["tipo_mueble", "material", "herraje"]),
    ("num", "passthrough", ["metros_cuadrados", "complejidad_1_a_5"]),
])

X_train, X_test, y_c_train, y_c_test, y_d_train, y_d_test = train_test_split(
    X, y_costo, y_dias, test_size=0.2, random_state=42
)

modelo_costo = Pipeline([
    ("prep", preprocesador),
    ("reg", RandomForestRegressor(n_estimators=150, random_state=42)),
])
modelo_dias = Pipeline([
    ("prep", preprocesador),
    ("reg", RandomForestRegressor(n_estimators=150, random_state=42)),
])

modelo_costo.fit(X_train, y_c_train)
modelo_dias.fit(X_train, y_d_train)

pred_c = modelo_costo.predict(X_test)
pred_d = modelo_dias.predict(X_test)

print(f"Costo MAE: ${mean_absolute_error(y_c_test, pred_c):,.0f} COP | R2: {r2_score(y_c_test, pred_c):.3f}")
print(f"Días  MAE: {mean_absolute_error(y_d_test, pred_d):.2f} días | R2: {r2_score(y_d_test, pred_d):.3f}")

joblib.dump({"costo": modelo_costo, "dias": modelo_dias}, "model/modelo_cotizacion.joblib")
print("Modelos guardados en model/modelo_cotizacion.joblib")