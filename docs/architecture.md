# Arquitectura

## Flujo de ejecución

```text
OpenCV CameraWorker
        │ último FramePacket, cola acotada
        ├─────────────────────────────► UI (video a 20–30 FPS)
        ▼
InferenceWorker
        ├─ Demo: MediaPipe Gesture Recognizer
        └─ LSU: Hand Landmarker → features estáticas/temporales → sklearn
        │
        ▼
RecognitionResult → PredictionSmoother → PhraseBuilder → UI / SpeechService
```

En LSU local, las probabilidades de los modelos estático y dinámico no se comparan entre sí. Una compuerta de movimiento temporal enruta manos estables al clasificador estático y secuencias con movimiento al dinámico; cada fuente conserva su propio umbral de confianza.

La captura, inferencia y voz se ejecutan fuera del hilo principal. La UI sólo conserva el último frame y el último resultado, evitando colas que aumenten latencia.

## Capas

- `domain`: estructuras sin dependencias Qt.
- `camera`: apertura, backends y liberación de OpenCV.
- `vision`: MediaPipe, normalización, extracción y dibujo.
- `classifiers`: contratos y adaptadores de modelos.
- `recognition`: composición del pipeline, estabilización y frase.
- `ui`: ventanas y coordinación de workers Qt.
- `scripts`: descargas reproducibles, recolección, entrenamiento y evaluación.

## Datos y modelos

En desarrollo se usan `datasets/`, `models/` y `artifacts/`. En el ejecutable, configuración mutable, datasets, logs y modelos entrenados se escriben bajo la carpeta local de datos de la aplicación. Los recursos empaquetados son de sólo lectura.

El artefacto joblib sólo se carga si su metadata declara la misma versión de características. Los modelos joblib son pickle: nunca deben cargarse desde una fuente no confiable.

## Cierre

La ventana detiene captura, libera `VideoCapture`, solicita el cierre de MediaPipe, termina el hilo de inferencia y finalmente detiene TTS. Este orden evita que la webcam permanezca ocupada.
