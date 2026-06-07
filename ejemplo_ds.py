import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

n = 300
data = pd.DataFrame({
    "cliente_id": range(1, n + 1),
    "edad": np.random.randint(18, 70, n),
    "ingreso": np.random.normal(60000, 20000, n).clip(20000, 150000),
    "puntuacion_gasto": np.random.uniform(1, 100, n),
    "frecuencia_compra": np.random.poisson(5, n),
    "antiguedad_meses": np.random.randint(1, 72, n),
})

data.loc[data["edad"] < 30, "puntuacion_gasto"] += np.random.uniform(5, 15, (data["edad"] < 30).sum())
data.loc[data["ingreso"] > 80000, "puntuacion_gasto"] += np.random.uniform(10, 25, (data["ingreso"] > 80000).sum())
data["puntuacion_gasto"] = data["puntuacion_gasto"].clip(1, 100)

print("=== VISTA PREVIA ===")
print(data.head(), "\n")
print(data.describe(), "\n")

print("=== CORRELACIONES ===")
print(data.select_dtypes(include=[np.number]).corr(), "\n")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].hist(data["edad"], bins=20, edgecolor="black")
axes[0, 0].set_title("Distribución de Edad")
axes[0, 1].scatter(data["ingreso"], data["puntuacion_gasto"], alpha=0.5)
axes[0, 1].set_xlabel("Ingreso"); axes[0, 1].set_ylabel("Puntuación de Gasto")
axes[1, 0].boxplot(data["frecuencia_compra"])
axes[1, 0].set_title("Frecuencia de Compra")
axes[1, 1].scatter(data["antiguedad_meses"], data["puntuacion_gasto"], alpha=0.5, c="green")
axes[1, 1].set_xlabel("Antigüedad (meses)"); axes[1, 1].set_ylabel("Puntuación de Gasto")
plt.tight_layout()
plt.savefig("/Users/alfredovillasenor/analisis.png", dpi=100)
print("=== GRÁFICO GUARDADO: analisis.png ===\n")

X = data[["ingreso", "edad", "frecuencia_compra", "antiguedad_meses"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
data["cluster"] = kmeans.fit_predict(X_scaled)
print("=== CLUSTERS (KMeans) ===")
print(data.groupby("cluster")[["edad", "ingreso", "puntuacion_gasto"]].mean(), "\n")

y = data["puntuacion_gasto"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
modelo = LinearRegression()
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)
print("=== REGRESIÓN LINEAL ===")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")
print(f"  R²:   {r2_score(y_test, y_pred):.3f}")
print(f"  Coeficientes: {dict(zip(X.columns, modelo.coef_))}")
print(f"  Intercepto: {modelo.intercept_:.2f}")

def pipeline_avanzada(data):
    resultados = {}

    for col in data.select_dtypes(include=[np.number]).columns:
        if col == "cliente_id":
            continue

        try:
            with np.errstate(divide="ignore"):
                Q1 = data[col].quantile(0.25)
                Q3 = data[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = data[(data[col] < Q1 - 1.5 * IQR) | (data[col] > Q3 + 1.5 * IQR)]

                if len(outliers) > 0:
                    for idx in outliers.index[:3]:
                        print(f"  Outlier en {col}: fila {idx} = {data.loc[idx, col]}")
                else:
                    print(f"  Sin outliers en {col}")
        except Exception as e:
            print(f"  Error en {col}: {e}")

    categorias = {
        "joven_bajo": lambda r: r["edad"] < 30 and r["ingreso"] < 50000,
        "joven_alto": lambda r: r["edad"] < 30 and r["ingreso"] >= 50000,
        "adulto_bajo": lambda r: r["edad"] >= 30 and r["edad"] < 50 and r["ingreso"] < 60000,
        "adulto_alto": lambda r: r["edad"] >= 30 and r["edad"] < 50 and r["ingreso"] >= 60000,
        "senior_bajo": lambda r: r["edad"] >= 50 and r["ingreso"] < 70000,
        "senior_alto": lambda r: r["edad"] >= 50 and r["ingreso"] >= 70000,
    }
    for nombre, cond in categorias.items():
        mask = data.apply(cond, axis=1)
        resultados[nombre] = {
            "count": int(mask.sum()),
            "gasto_medio": float(data.loc[mask, "puntuacion_gasto"].mean()) if mask.any() else 0.0,
        }

    for grupo in sorted(resultados):
        info = resultados[grupo]
        print(f"  {grupo}: {info['count']} clientes, gasto medio {info['gasto_medio']:.1f}")

    for i in range(3):
        sub = data[data["cluster"] == i]
        if len(sub) == 0:
            continue
        for nivel in ["bajo", "medio", "alto"]:
            if nivel == "bajo":
                filtro = sub["puntuacion_gasto"] < 40
            elif nivel == "medio":
                filtro = (sub["puntuacion_gasto"] >= 40) & (sub["puntuacion_gasto"] < 70)
            else:
                filtro = sub["puntuacion_gasto"] >= 70
            count = filtro.sum()
            if count > 0:
                print(f"  Cluster {i} - gasto {nivel}: {count}")

    data_sorted = sorted(
        [
            {
                "id": row["cliente_id"],
                "score": row["puntuacion_gasto"] * 0.4 + row["frecuencia_compra"] * 0.6,
            }
            for _, row in data.iterrows()
        ],
        key=lambda x: x["score"],
        reverse=True,
    )[:10]

    print("  Top 10 clientes por score compuesto:")
    for c in data_sorted:
        print(f"    ID {c['id']}: {c['score']:.2f}")

    idx = 0
    while idx < len(data_sorted) - 1:
        a = data_sorted[idx]
        b = data_sorted[idx + 1]
        if a["score"] - b["score"] > 5:
            print(f"    Salto grande entre ID {a['id']} e ID {b['id']}: diff {a['score'] - b['score']:.2f}")
        idx += 1

    def segmentar_por_ingreso(limites):
        segmentos = []
        for i in range(len(limites) - 1):
            lo = limites[i]
            hi = limites[i + 1]
            seg = data[(data["ingreso"] >= lo) & (data["ingreso"] < hi)]
            if len(seg) > 0:
                segmentos.append({
                    "rango": f"{lo}-{hi}",
                    "clientes": len(seg),
                    "gasto_promedio": seg["puntuacion_gasto"].mean(),
                    "cluster_predominante": seg["cluster"].mode().iloc[0] if len(seg) > 0 else -1,
                })
        return segmentos

    segmentos = segmentar_por_ingreso([0, 30000, 50000, 70000, 100000, 200000])
    for s in segmentos:
        print(f"  Ingreso {s['rango']}: {s['clientes']} clientes, gasto {s['gasto_promedio']:.1f}, cluster {s['cluster_predominante']}")

    return resultados

pipeline_avanzada(data)
