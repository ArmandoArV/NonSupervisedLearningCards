# NonSupervisedLearningCards

Segmentación de **clientes bancarios** mediante aprendizaje **no supervisado** (clustering),
como estudio comparativo sobre tres datasets de Kaggle. Proyecto del curso **EPG4002 —
Aprendizaje No Supervisado**.

Todo el análisis vive en [`main.ipynb`](main.ipynb).

## Objetivo

Segmentar clientes bancarios desde **tres perspectivas complementarias**, usando únicamente
técnicas no supervisadas. Las etiquetas de cada dataset se emplean **solo para validar** los
segmentos (crosstabs y *Adjusted Rand Index*), nunca como entrada del clustering.

| # | Dataset | Perspectiva | Etiqueta (solo validación) |
|---|---------|-------------|----------------------------|
| 1 | [`janiobachmann/bank-marketing-dataset`](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) | Perfil demográfico + respuesta a campaña | `deposit` |
| 2 | [`sakshigoyal7/credit-card-customers`](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) | Valor del cliente / *churn* (fuga) | `Attrition_Flag` |
| 3 | [`priyamchoksi/credit-card-transactions-dataset`](https://www.kaggle.com/datasets/priyamchoksi/credit-card-transactions-dataset) | Comportamiento de gasto (RFM) + anomalías/fraude | `is_fraud` |

## Metodología

Para cada dataset se aplica el mismo pipeline (Clases 2–6 del curso):

1. **Descarga automática** con `kagglehub` (acceso anónimo, sin `kaggle.json`).
2. **EDA** y preprocesamiento: `StandardScaler` para numéricas + `OneHotEncoder` para categóricas.
3. **PCA** para visualización en 2D.
4. Selección de *k* con **método del codo** y **coeficiente de silueta**.
5. Clustering con **K-Means**, validado con **jerárquico (Ward + dendrograma)** y **GaussianMixture**.
6. **DBSCAN** para densidad y **detección de anomalías** (fraude en el dataset de transacciones).
7. **Perfilado** de cada segmento y contraste opcional contra la etiqueta reservada.

## Datasets y descarga automática

No hace falta descargar nada manualmente ni configurar credenciales: los datasets públicos se
obtienen de forma anónima y se cachean en `~/.cache/kagglehub`. El notebook usa un helper:

```python
import kagglehub
from kagglehub import KaggleDatasetAdapter

def load_kaggle_csv(dataset: str, file_path: str) -> "pd.DataFrame":
    try:
        return kagglehub.dataset_load(KaggleDatasetAdapter.PANDAS, dataset, file_path)
    except AttributeError:  # versiones antiguas de kagglehub
        return kagglehub.load_dataset(KaggleDatasetAdapter.PANDAS, dataset, file_path)
```

> El dataset de transacciones pesa ~350 MB (~1.3 M filas); la primera ejecución puede tardar.

## Requisitos

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install kagglehub pandas scikit-learn matplotlib seaborn scipy \
            jupyter nbformat ipykernel
```

## Ejecución

```bash
jupyter notebook main.ipynb
# o ejecutar todo de forma no interactiva:
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 main.ipynb
```

## Estructura

```
.
├── main.ipynb      # Notebook con el análisis completo (descarga + EDA + clustering + perfilado)
├── README.md
└── .gitignore
```

## Resultados destacados

- **Bank Marketing** — los segmentos con mayor `duration` y `poutcome=success` concentran la
  aceptación del depósito (`deposit`).
- **Credit Card Customers** — K-Means y GaussianMixture coinciden en aislar clientes de baja
  actividad (`Total_Trans_Ct`, `Total_Revolving_Bal` bajos), donde se concentra la fuga.
- **Credit Card Transactions** — la segmentación RFM alcanza una silueta ~0.75; los *outliers*
  de DBSCAN se solapan con transacciones fraudulentas (`is_fraud`).

## Técnicas utilizadas

`StandardScaler` · `OneHotEncoder` · **PCA** · método del codo · coeficiente de silueta ·
**K-Means** · **AgglomerativeClustering (Ward)** · dendrograma · **GaussianMixture** · **DBSCAN**
· Adjusted Rand Index.
