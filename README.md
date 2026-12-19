# Laboratorio 03: ensambles y búsqueda de hiperparámetros sobre embeddings faciales

**Asignatura:** Machine Learning (2026-02), Universidad Católica del Norte
**Autores:** Martín Droguett Robledo y Amelie Valderrama Campos
**Aplicación web desplegada:**
https://ml-taller03-ensambles.streamlit.app/

El proyecto reconoce a qué persona conocida pertenece una fotografía. Compara tres representaciones (PCA, LDA y Fisherfaces), tres ensambles (Random Forest, AdaBoost y Gradient Boosting) y dos búsquedas de hiperparámetros (`GridSearchCV` y `RandomizedSearchCV`) en Olivetti y LFW. Son 18 búsquedas por base y 36 en total.

## 1. Instalación

En Windows, se recomienda ejecutar los comandos desde Anaconda Prompt si Conda no está disponible directamente en la terminal de Visual Studio Code.

Requiere Conda (Miniconda o Anaconda). Desde la carpeta del proyecto:

```bash
conda env create -f environment.yml
conda activate lab-ensambles-faciales
python main.py datos
```

El último comando descarga las bases a `data/cache/` si no están (Olivetti, 1,4 MB; LFW, cerca de 230 MB) y las valida. Debe mostrar:

```text
olivetti: X (400, 4096)  identidades 40  imagen 64x64  TRAIN 300  TEST 100  huella X c595a620e591
lfw: X (2773, 2914)  identidades 50  imagen 62x47  TRAIN 2079  TEST 694  huella X dafd86dd31dd
```

Después de eso no se necesita internet.

## 2. Uso

| Comando | Qué hace | Cómo saber que funcionó | Tiempo medido |
| --- | --- | --- | --- |
| `pytest` | Pruebas automáticas, con datos pequeños y los conjuntos reales | `118 passed`, sin pruebas omitidas | 1 min |
| `streamlit run app.py` | Abre la interfaz con los modelos entregados | Muestra una foto, los ID real y predicho, y sus probabilidades en `http://localhost:8501` | segundos |
| `python main.py verificar` | Recalcula y comprueba los resultados entregados | `11 de 11 comprobaciones pasaron.` | 10 s |
| `python main.py experimentos` | Repite el laboratorio completo en ambas bases | Termina con `Resultados en .../resultados/local` | 40 min (Olivetti 4, LFW 36) |
| `python main.py verificar --corrida local` | Comprueba los resultados que acaba de generar | `11 de 11 comprobaciones pasaron.` | 10 s |

Los tiempos son de un equipo con procesador Apple M4, 16 GB de memoria y macOS. La corrida completa usó hasta 1,5 GB de memoria. Las bases ocupan cerca de 300 MB y cada corrida, unos 90 MB.

El ZIP incluye los resultados y modelos entregados en `resultados/oficial/`. `python main.py experimentos` escribe en `resultados/local/`, así que no los modifica. La interfaz permite elegir entre ambas corridas.

Otras opciones:

- `python main.py olivetti` y `python main.py lfw` ejecutan una sola base. Las tablas conjuntas se escriben cuando la corrida tiene las dos.
- `--corrida NOMBRE` guarda en `resultados/NOMBRE/`.
- `--rehacer` borra la base pedida de esa corrida y parte de cero. Con `--corrida oficial` borraría los resultados entregados.

Si la ejecución se interrumpe, al repetir el comando continúa desde la última búsqueda terminada. Antes de reutilizar una búsqueda comprueba que los datos, la partición, los folds, el código del protocolo, las versiones y el equipo sean los mismos. Si algo cambió, se detiene e indica qué fue. Dos ejecuciones no pueden usar la misma corrida a la vez.

Los tiempos dependen del equipo y de qué más esté ejecutando. Para compararlos conviene que la corrida no se interrumpa; cada registro de `busquedas/` guarda la sesión en que se midió. `verificar` recalcula todo desde los archivos guardados y vuelve a predecir con los 36 modelos, pero no repite las búsquedas.

### Verificación entre plataformas

La ejecución experimental original se realizó en macOS sobre un procesador Apple M4. En una verificación independiente realizada en Windows se obtuvieron 10 de 11 comprobaciones satisfactorias.

Se identificó una diferencia en una de las 694 predicciones de TEST de LFW para la configuración PCA + Gradient Boosting + RandomizedSearchCV. Esta discrepancia podría estar asociada a diferencias de precisión numérica entre plataformas.

Los resultados experimentales originales se conservaron sin modificaciones.

## 3. Protocolo

1. **Datos.** Olivetti tiene 400 fotos de 40 personas. De LFW se usan las personas con al menos 20 fotos y, de ellas, las 50 con más imágenes, con todas sus fotos. Los empates se resuelven por el ID original.
2. **Partición.** 75 % TRAIN y 25 % TEST, estratificada por identidad y con semilla 42. Los índices conservan el orden de `train_test_split`.
3. **Validación cruzada.** Tres folds estratificados dentro de TRAIN, los mismos para las 18 búsquedas de cada base.
4. **Búsqueda.** Cada búsqueda recibe píxeles y un `Pipeline(embedding, clasificador)` sin ajustar, de modo que en cada fold la representación y el ensamble se aprenden solo con el subtrain. Grid evalúa 12 candidatos y Random 6 de esos mismos 12. Gana el mayor macro-F1 medio, y ese pipeline se reajusta una vez con todo TRAIN. Si hay empate exacto, scikit-learn toma el primer candidato evaluado.
5. **Selección.** El ensamble de cada representación se elige por macro-F1 de validación. La estrategia recomendada considera además el tiempo de búsqueda. Ambas decisiones quedan en `seleccion_cv.json` antes de abrir TEST.
6. **Evaluación.** Los 18 pipelines de cada base predicen TEST sin volver a ajustarse.

| Representación | Configuración fija |
| --- | --- |
| PCA | 20 componentes, `svd_solver="full"` |
| LDA | min(20, C − 1) componentes, `solver="svd"` |
| Fisherfaces | PCA de 100 componentes y luego LDA de min(20, C − 1) |

| Ensamble | Espacio de búsqueda (12 combinaciones) |
| --- | --- |
| Random Forest | `n_estimators` 100, 200; `max_depth` 10, 20, None; `min_samples_leaf` 1, 2 |
| AdaBoost | `n_estimators` 100, 200; `learning_rate` 0.05, 0.1, 1.0; `estimator__max_depth` 1, 2 |
| Gradient Boosting | `n_estimators` 50, 100; `learning_rate` 0.05, 0.1; `max_depth` 1, 2, 3 |

**Criterio de costo.** Se recomienda `RandomizedSearchCV` cuando su macro-F1 de validación queda a lo más 0,01 por debajo de `GridSearchCV` y además tarda menos. El margen es un criterio práctico, no una prueba estadística: se acepta ceder hasta un punto de macro-F1 a cambio de hacer la mitad de los ajustes de validación. Se fijó antes de ejecutar los experimentos.

**Ajustes.** 324 candidatos × 3 folds = 972 ajustes de validación cruzada, más 36 reajustes: 1.008 pipelines ajustados. Todo corre en serie, con `n_jobs=1` y un hilo para el álgebra lineal.

## 4. Resultados
### Configuraciones recomendadas

| Base | Representación | Ensamble | Búsqueda | Macro-F1 CV | Macro-F1 TEST | Accuracy TEST |
|---|---|---|---|---:|---:|---:|
| Olivetti | LDA | Random Forest | RandomizedSearchCV | 0.9306 | 0.9576 | 0.9600 |
| LFW | Fisherfaces | Random Forest | RandomizedSearchCV | 0.4294 | 0.4966 | 0.5994 |

RandomizedSearchCV permitió reducir los tiempos acumulados de búsqueda en un 49,12 % en Olivetti y un 46,34 % en LFW, manteniendo un desempeño de validación cercano al de GridSearchCV en las configuraciones recomendadas.

En `resultados/oficial/`:

| Archivo | Contenido |
| --- | --- |
| `resumen_busquedas.csv` | Una fila por búsqueda (36): parámetros ganadores, candidatos, macro-F1 de validación y su desviación, macro-F1 y accuracy en TEST, tiempos de búsqueda y de predicción |
| `comparacion_estrategias.csv` | Los 18 pares Grid/Random: diferencias de macro-F1 (Grid menos Random) y ahorro de tiempo |
| `comparacion_ensambles.csv` | Los tres ensambles en cada base y representación, con la búsqueda Grid: puesto por validación y resultado observado en TEST |
| `comparacion_bases.csv` | Cada configuración en Olivetti y en LFW |
| `figuras/` | Calidad por ensamble, Grid frente a Random y matriz de confusión del modelo elegido en cada base |

En `resultados/oficial/olivetti/` y `resultados/oficial/lfw/`:

| Archivo | Contenido |
| --- | --- |
| `manifiesto.json` | Configuración, semillas, versiones, equipo y huellas de datos, partición y código |
| `identidades.csv` | ID usado, ID original, nombre y cantidad de fotos |
| `particion.csv`, `folds.csv` | Índices de TRAIN, TEST y de cada fold, en el orden usado |
| `cv_results/` | `cv_results_` completo de cada búsqueda |
| `busquedas/` | `best_index_`, parámetros ganadores, tiempos y huellas de cada búsqueda |
| `seleccion_cv.json`, `evaluacion.json` | Decisiones previas a TEST y métricas posteriores, con fecha |
| `modelos/` | Pipeline ganador de cada búsqueda (`joblib`) |
| `predicciones/`, `confusion/`, `errores/` | Predicción por foto, matriz de conteos (filas reales, columnas predichas) y errores por identidad |

Los archivos se llaman `base_representación_ensamble_estrategia`, por ejemplo `lfw_PCA_RF_Grid`. La desviación es la que calcula scikit-learn entre los tres folds (`std_test_f1_macro`). El tiempo de búsqueda incluye la validación cruzada y el reajuste; el de predicción corresponde al lote completo de TEST. Ambos se miden una vez.

Con la misma semilla, los puntajes se repiten exactamente en un mismo equipo. En otro procesador pueden variar, sobre todo con LDA y AdaBoost, porque cambia el redondeo del álgebra lineal.

## 5. Interfaz web

`streamlit run app.py` permite elegir corrida, base, representación, ensamble, búsqueda y una foto de TEST, con un filtro para ver aciertos o errores. Parte con el modelo elegido por validación cruzada. La interfaz nunca entrena: si falta un archivo o no corresponde a los datos actuales, muestra el comando que lo regenera. La primera vez descarga las bases si no están en la caché.

### Despliegue público

La aplicación se encuentra desplegada en Streamlit Community Cloud:

https://ml-taller03-ensambles.streamlit.app/

## 6. Estructura

```text
main.py                  Línea de comandos
app.py                   Interfaz web (Streamlit)
environment.yml          Entorno Conda con versiones exactas
pytest.ini               Configuración de las pruebas
src/
├── config.py            Constantes del protocolo y rutas
├── modelos.py           Contratos de datos y clave de cada búsqueda
├── protocolo.py         Representaciones, ensambles, espacios y búsquedas
├── experimento.py       Buscar, seleccionar, evaluar y consolidar
├── corrida.py           Lectura y escritura validada de resultados
├── huellas.py           Huellas de datos, partición, código y entorno
├── verificacion.py      Comprobaciones de una corrida terminada
├── datos/               Cargadores de Olivetti y LFW, partición y folds
├── evaluacion/          Selección, métricas, comparaciones y figuras
└── interfaz/            Servicio de predicción para la web
tests/                   Pruebas automáticas
resultados/oficial/      Resultados y modelos entregados
data/cache/              Bases descargadas
```

## 7. Alcance

Es clasificación cerrada: el sistema siempre responde con una de las identidades conocidas, aunque la foto sea de otra persona. Usa solo conjuntos públicos con fines académicos y no es apto para control de acceso ni vigilancia. Los modelos `joblib` deben abrirse con las versiones de `environment.yml`. Un archivo `joblib` puede ejecutar código al cargarse: abra solo modelos propios o de una fuente de confianza.
