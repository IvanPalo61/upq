
# 🎓 Chatbot UPQ

**Universidad Politécnica de Querétaro**  
**Materia:** Fundamentos de Inteligencia Artificial  
**Grupo:** TIID 212  

## Descripción del proyecto

El Chatbot UPQ es un asistente virtual desarrollado mediante 
aprendizaje supervisado y procesamiento de lenguaje natural.

Su objetivo es responder preguntas frecuentes sobre la Universidad 
Politécnica de Querétaro, identificando la intención del usuario 
y recuperando la respuesta correspondiente desde un dataset.

El sistema funciona localmente mediante Python y librerías de 
código abierto, sin utilizar APIs comerciales de inteligencia artificial.

## Características

- Clasificación de preguntas mediante SVM.
- Comparación con Multinomial Naive Bayes.
- Vectorización TF-IDF.
- Optimización mediante GridSearchCV.
- Recuperación de respuestas mediante similitud coseno.
- Normalización de texto y variantes ortográficas.
- Memoria de contexto conversacional.
- Historial de conversación.
- Fallback para preguntas no reconocidas.
- Interfaz gráfica con Streamlit.
- Diseño inspirado en los colores institucionales de la UPQ.

## Dataset

El archivo `dataset_upq.csv` contiene más de 4,500 preguntas 
relacionadas con información universitaria.

Está compuesto por tres columnas:

| Columna | Descripción |
|---|---|
| texto | Pregunta del usuario |
| intencion | Categoría de la pregunta |
| respuesta | Respuesta correspondiente |

Las categorías incluyen admisión, becas, carreras, ubicación, 
contacto, costos, biblioteca, tutorías, movilidad, idiomas, 
estadías, titulación, actividades, calendario escolar, servicios 
escolares y TSU.

## Modelos de IA

### Vectorización TF-IDF

TF-IDF transforma las preguntas en vectores numéricos, asignando 
mayor importancia a las palabras relevantes y menor importancia 
a las palabras frecuentes en el corpus.

Se aplican técnicas de limpieza, normalización de texto y 
configuraciones de unigramas y bigramas.

### SVM (Support Vector Machine)

Se utiliza LinearSVC para clasificar las preguntas mediante 
fronteras de decisión que separan las diferentes intenciones.

Su parámetro principal es C, el cual se optimiza mediante 
GridSearchCV.

### Multinomial Naive Bayes

Es un algoritmo probabilístico basado en el teorema de Bayes.
Calcula qué intención es más probable según las características 
textuales de la pregunta.

Su parámetro principal es alpha, utilizado para el suavizado.

### Comparación técnica

| Aspecto | SVM | Naive Bayes |
|---|---|---|
| Enfoque | Geométrico | Probabilístico |
| Algoritmo | LinearSVC | MultinomialNB |
| Parámetro principal | C | alpha |
| Vectorización | TF-IDF | TF-IDF |
| Optimización | GridSearchCV | GridSearchCV |

## Entrenamiento y resultados

Ambos modelos utilizan la misma metodología de evaluación:

- 80% de datos para entrenamiento.
- 20% de datos para prueba.
- Semilla aleatoria de 42.
- Validación cruzada de 3 particiones.
- Optimización mediante F1-score macro.

### Resultados de referencia

| Métrica | SVM | Naive Bayes |
|---|---:|---:|
| Accuracy | 97.69% | 93.73% |
| Precision macro | 97.90% | 94.08% |
| Recall macro | 97.92% | 94.11% |
| F1-score macro | 97.87% | 94.06% |
| F1 validación cruzada | 94.82% | 90.77% |

Estos resultados corresponden a la evaluación registrada con 
una versión de 4,545 preguntas. Las métricas definitivas se 
obtienen ejecutando el Notebook con el dataset final.

Se seleccionó SVM como modelo principal debido a su mejor 
rendimiento en las métricas de evaluación.

## Funcionamiento del chatbot

El sistema realiza el siguiente proceso:

1. Recibe la pregunta del usuario.
2. Normaliza el texto.
3. Clasifica la intención mediante SVM.
4. Evalúa la confianza y el contexto de la conversación.
5. Recupera la respuesta mediante similitud coseno.
6. Devuelve la respuesta o activa el fallback.

La recuperación de respuestas utiliza TF-IDF por palabras 
y caracteres.

### Memoria de contexto

El chatbot almacena la última intención, la pregunta anterior 
y un historial de hasta cinco registros, permitiendo interpretar 
determinadas preguntas de seguimiento.

Cada sesión de Streamlit cuenta con su propia memoria.

### Fallback

Cuando el puntaje de confianza o la similitud son insuficientes, 
el chatbot solicita al usuario reformular su pregunta.

| Parámetro | Valor |
|---|---:|
| Umbral de confianza | 0.25 |
| Umbral de similitud | 0.25 |
| Umbral de contexto | 0.10 |
| Historial máximo | 5 registros |

El puntaje de confianza de SVM no representa una probabilidad.

## Estructura del proyecto

    upq/
    ├── modelos/
    │   ├── modelo_svm.joblib
    │   └── modelo_nb.joblib
    ├── app.py
    ├── motor_chatbot.py
    ├── respuestas.py
    ├── modelo_svm.py
    ├── modelo_nb.py
    ├── dataset_upq.csv
    ├── entrenamiento.ipynb
    ├── metadata.json
    ├── prueba.py
    ├── pruebas_comparadas.py
    ├── pruebas_modelos.py
    ├── requirements.txt
    ├── README.md
    └── .gitignore

Los archivos .joblib contienen el clasificador entrenado y 
su vectorizador TF-IDF mediante Pipeline, por lo que no es 
necesario almacenar un vectorizador .pkl independiente.

## Instalación

### 1. Descargar el repositorio

    git clone URL_DEL_REPOSITORIO
    cd upq

### 2. Crear un entorno virtual

    python -m venv .venv

### 3. Activar el entorno virtual

Windows PowerShell:

    .\.venv\Scripts\Activate.ps1

Linux o macOS:

    source .venv/bin/activate

### 4. Instalar las dependencias

    python -m pip install -r requirements.txt

## Entrenar los modelos

Entrenar SVM:

    python modelo_svm.py

Entrenar Naive Bayes y comparar los resultados:

    python modelo_nb.py

Los modelos entrenados se guardan en la carpeta `modelos/`.

## Ejecutar Jupyter Notebook

    python -m notebook

Abrir el archivo `entrenamiento.ipynb`, seleccionar el kernel 
de Python y ejecutar todas las celdas.

El Notebook incluye:

- Carga y limpieza del dataset.
- Vectorización TF-IDF.
- Entrenamiento de ambos algoritmos.
- Métricas de evaluación.
- Matrices de confusión.
- Gráficas comparativas.
- Justificación del modelo seleccionado.
- Conclusiones.

## Ejecutar el chatbot

Para iniciar la interfaz gráfica:

    python -m streamlit run app.py

Abrir en el navegador:

    http://localhost:8501

Para ejecutar el chatbot desde la terminal:

    python motor_chatbot.py

Para realizar pruebas comparativas:

    python pruebas_comparadas.py

## Limitaciones

- El rendimiento depende de la calidad del dataset.
- Algunas intenciones pueden compartir vocabulario.
- No reconoce todos los errores ortográficos.
- La memoria de contexto es limitada.
- La información universitaria puede cambiar.
- Las métricas no garantizan que todas las respuestas sean correctas.

## Fuentes de información

- https://www.upq.mx/
- Convocatorias y documentación institucional.
- Información recopilada por el equipo.

Los costos, fechas y requisitos deben verificarse con las 
fuentes institucionales vigentes.

## Conclusión

El proyecto permitió aplicar técnicas de aprendizaje supervisado, 
procesamiento de lenguaje natural y recuperación de información.

SVM presentó mejores resultados en las evaluaciones realizadas, 
por lo que se seleccionó como clasificador principal.

La integración de memoria de contexto, similitud coseno y fallback 
permite ofrecer una experiencia conversacional más completa.

## Integrantes

- Ángel Iván Palomares Morales
- Miguel Angel Tovar Morales
- Luis Fernando Martinez Hernandez
- Danna Esmeralda Amador Garduño
- Rousse Adaletze Marquez Sanchez

---

Universidad Politécnica de Querétaro | TIID 212

Proyecto desarrollado con fines académicos.
