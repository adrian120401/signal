# SIGNAL — reconocimiento local de gestos y LSU

SIGNAL es una aplicación nativa de escritorio que utiliza la webcam para detectar manos, dibujar sus landmarks y reconocer un vocabulario pequeño. Está construida con Python, PySide6, OpenCV y MediaPipe, sin Electron, navegador ni servidor local.

> **Aviso:** la aplicación es una demostración experimental con vocabulario limitado. No sustituye intérpretes profesionales ni representa un traductor completo de lengua de señas.

## Qué incluye

- Video de webcam en modo espejo.
- Detección de una o dos manos y dibujo de 21 landmarks por mano.
- Demo inmediata con siete gestos genéricos de MediaPipe.
- Modo para recolectar datos y entrenar un clasificador local de LSU.
- Estabilización de predicciones para evitar parpadeos y repeticiones.
- Construcción, copiado y reproducción por voz de una frase o secuencia de glosas.
- Procesamiento local: no se graba video ni se suben imágenes.
- Pruebas automatizadas y configuración de PyInstaller para Windows.

La demo genérica **no debe presentarse como LSU**. El modo LSU está pensado para entrenarse con datos propios y referencias revisadas contra [TRELSU](https://tuilsu.edu.uy/trelsu/). La investigación completa está en [docs/model-research.md](docs/model-research.md).

## Requisitos

### Recomendado para la prueba final

- Windows 10 u 11 de 64 bits.
- Python 3.11.9 de 64 bits.
- Webcam integrada o USB.
- 4 GB de RAM libres como mínimo.
- No se requiere CUDA ni una GPU dedicada.

Python 3.12 o 3.13 no forman parte de la configuración validada. Conviene usar exactamente Python 3.11.

### Componentes opcionales de Windows

- En Windows N/KN puede hacer falta instalar Media Feature Pack.
- Si OpenCV no inicia, instalar Microsoft Visual C++ Redistributable 2015–2022.
- Para texto a voz debe existir al menos una voz instalada en Windows. La app utiliza SAPI5 localmente.

## 1. Preparar el proyecto en Windows

Abrir PowerShell o CMD dentro de la carpeta del proyecto.

Comprobar Python:

```bat
py -3.11 --version
```

El resultado debería ser similar a:

```text
Python 3.11.9
```

Crear el entorno virtual:

```bat
py -3.11 -m venv .venv
```

Activarlo desde CMD:

```bat
.venv\Scripts\activate.bat
```

O desde PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación, se puede habilitar sólo para la sesión actual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Actualizar `pip` e instalar dependencias:

```bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

La instalación descarga PySide6, MediaPipe, OpenCV, NumPy, scikit-learn, pyttsx3, PyInstaller y pytest. Puede ocupar varios cientos de MB.

## 2. Descargar los modelos

Ejecutar:

```bat
python -m scripts.download_models
```

El comando descarga y verifica:

- `models/hand_landmarker.task`
- `models/gesture_recognizer.task`

Una salida correcta se parece a:

```text
Guardado ...\models\hand_landmarker.task sha256=...
Guardado ...\models\gesture_recognizer.task sha256=...
```

Si se ejecuta nuevamente, debería indicar `OK` sin descargar otra vez. Después de este paso la aplicación puede funcionar sin conexión.

## 3. Ejecutar la aplicación

Con el entorno virtual activo:

```bat
python -m app.main
```

Al iniciar debería ocurrir lo siguiente:

1. Aparece la pantalla de carga de SIGNAL.
2. Los modelos se cargan en un worker secundario.
3. Se abre la ventana principal, aproximadamente a 1280 × 760.
4. La cámara aparece reflejada como un espejo.
5. Al mostrar una mano se dibujan los puntos y conexiones.

La primera vez, Windows puede solicitar permiso para usar la cámara. Debe permitirse el acceso para aplicaciones de escritorio.

## 4. Probar la demo genérica

En el selector superior elegir **Demo MediaPipe**.

La demo reconoce estas siete categorías:

- Puño.
- Palma abierta.
- Índice arriba.
- Pulgar abajo.
- Pulgar arriba.
- Victoria.
- Te quiero · gesto demo.

Estas categorías son gestos visuales del modelo MediaPipe y no vocabulario oficial de LSU.

### Checklist de cámara e inferencia

1. Colocarse frente a la cámara con buena iluminación.
2. Mantener la mano completa dentro del encuadre.
3. Confirmar que el video está en espejo.
4. Verificar que aparezcan 21 puntos por mano.
5. Mostrar una postura durante aproximadamente un segundo.
6. Comprobar que primero aparece `Analizando…` y después una palabra estable.
7. Probar una mano izquierda, una derecha y ambas manos.
8. Tapar o retirar las manos y comprobar el estado `Sin manos detectadas`.
9. Verificar que el indicador de FPS se mantenga idealmente entre 20 y 30.

### Probar la estabilización

1. Mantener un gesto hasta que sea confirmado.
2. No mover la mano durante varios segundos.
3. La palabra debe permanecer estable y no agregarse repetidamente a la frase.
4. Retirar la mano o cambiar de gesto.
5. Volver al gesto anterior: ahora puede confirmarse nuevamente.

Los valores iniciales son 0,75 de confianza para señas estáticas y demo, 0,45 para dinámicas, ocho resultados consecutivos y 1,5 segundos de cooldown. En LSU local, un umbral temporal de movimiento evita comparar directamente las probabilidades de ambos clasificadores. Todo está centralizado en `app/resources/defaults.json`.

## 5. Probar la construcción de frases

Después de confirmar un gesto:

1. Presionar **Agregar** para añadir la palabra actual.
2. Reconocer otra palabra y volver a agregarla.
3. Presionar **Eliminar** para quitar la última.
4. Presionar **Copiar** y pegar el resultado en un editor de texto.
5. Presionar **Escuchar** para reproducir la frase con la voz local del sistema.
6. Presionar **Limpiar** para vaciarla.

La casilla **Agregar automáticamente** hace que una palabra se agregue al confirmarse. Aun así, una postura sostenida sólo se agrega una vez hasta que sea liberada o reemplazada.

La casilla **Landmarks** permite ocultar o mostrar el overlay sin detener la inferencia.

### Modo Reel 9:16

El botón **Modo Reel** cambia automáticamente a **LSU local** y abre un recorrido pensado para grabación vertical:

1. Reconocer `Hola`.
2. Responder `Sí` o `No` a **¿Seguimos?**. `No` activa un cierre corto.
3. Con `Sí`, mostrar en orden los números del `1` al `5`.
4. Cerrar con `Gracias`.
5. Al completar el recorrido, presionar **Escuchar** para reproducir la secuencia reconocida.

Una seña fuera de orden no avanza el recorrido. **Reiniciar** comienza otra toma y **Salir** devuelve el panel normal. Este modo no se guarda en la configuración y no cambia el dataset ni los modelos.

Al activarlo, la ventana muestra un marco central fijo de **405 × 720 px**. Ese marco contiene únicamente cámara, reconocimiento y consignas, por lo que puede capturarse o recortarse directamente como video vertical 9:16. La confianza, ayuda de encuadre y controles quedan en los laterales de escritorio, fuera del área grabable.

## 6. Probar el texto a voz

Construir una frase y presionar **Escuchar**.

En Windows, pyttsx3 utiliza SAPI5 y no requiere Internet. Si no se escucha nada:

1. Abrir Configuración de Windows.
2. Ir a Hora e idioma → Voz.
3. Confirmar que exista una voz en español instalada.
4. Probar el volumen del sistema.
5. Cerrar otras aplicaciones que puedan estar usando el motor de voz.

Si no encuentra una voz en español, la aplicación usa la voz predeterminada del sistema.

## 7. Probar el selector de cámara

El selector muestra posibles índices de cámara.

1. Conectar una segunda webcam antes de abrir la aplicación.
2. Elegir otra cámara en el selector superior.
3. La captura anterior debe liberarse y la nueva debe abrirse.
4. Si el índice no existe, se muestra un mensaje comprensible y la aplicación continúa abierta.

Si una cámara está ocupada, cerrar Teams, Zoom, OBS, navegador u otra aplicación que pueda estar utilizándola.

## 8. Recolectar un dataset LSU local

Antes de grabar, verificar cada seña con una fuente competente de LSU. Las etiquetas precargadas son:

- Hola.
- Gracias.
- Sí.
- No.
- Ayuda.
- Mal.
- Te quiero.

Las entradas están marcadas en configuración como pendientes de revisión de fuente. No deben presentarse como variantes LSU validadas sólo por aparecer en la interfaz.

### Abrir el recolector

Desde la ventana principal, presionar **Abrir entrenamiento local**.

También puede ejecutarse directamente:

```bat
python -m scripts.collect_dataset
```

### Crear una sesión

1. Elegir una etiqueta.
2. Elegir `Dinámica (secuencia)` o `Estática (postura)`.
3. Mantener desactivado `Guardar imágenes para debugging`, salvo que exista consentimiento explícito.
4. Elegir cuántas muestras capturar.
5. Presionar **Iniciar cuenta regresiva**.
6. Repetir la seña cada vez que la interfaz lo indique.
7. Esperar hasta ver `Completado`.

Cada apertura del recolector crea un `session_id` nuevo. Los archivos quedan en `datasets/session-<id>.jsonl` y contienen landmarks normalizados, lateralidad, timestamps y metadata; no contienen video.

### Cantidad recomendada

Para una demo personalizada de un presentador:

- Crear tres sesiones separadas, idealmente con cambios leves de iluminación y distancia.
- Estáticas: aproximadamente 50 muestras por etiqueta en cada sesión.
- Dinámicas: aproximadamente 10 secuencias por etiqueta en cada sesión.

Para crear tres sesiones hay que cerrar y volver a abrir el recolector entre cada una.

## 9. Entrenar el clasificador

### Señas estáticas

```bat
python -m scripts.train_static_classifier
```

### Señas dinámicas

```bat
python -m scripts.train_dynamic_classifier
```

El entrenamiento:

1. Lee todos los JSONL del tipo correspondiente.
2. Agrupa el split por `session_id` para evitar mezclar frames casi idénticos.
3. Evalúa Random Forest, SVM calibrada y MLP.
4. Selecciona el mejor macro-F1; usa latencia como desempate.
5. Reentrena el ganador con todas las muestras.
6. Guarda el modelo y su metadata.

Archivos generados:

```text
models/static_model.joblib
models/static_model.json
models/dynamic_model.joblib
models/dynamic_model.json
artifacts/training-report.json
artifacts/confusion-matrix.png
```

Se necesitan como mínimo dos sesiones, aunque se recomiendan tres. Si sólo existe una, el comando se detiene para evitar una validación engañosa.

### Evaluar nuevamente

```bat
python -m scripts.evaluate_classifier --type static
python -m scripts.evaluate_classifier --type dynamic
```

Revisar especialmente:

- Macro-F1 global.
- Métricas por clase.
- Clases que se confunden entre sí.
- Latencia de inferencia.
- Matriz de confusión.

Después del entrenamiento, reiniciar la aplicación y seleccionar **LSU local**. La interfaz ya no debería mostrar `Modelo LSU no entrenado`.

## 10. Ejecutar las pruebas automatizadas

Con el entorno virtual activo:

```bat
pytest
```

También puede usarse:

```bat
python -m pytest
```

La suite no necesita webcam. Comprueba:

- Normalización y escalado de landmarks.
- Extracción estática y temporal.
- Suavizado y selección estable.
- Confianza, liberación y cooldown.
- Construcción de frases.
- Carga de configuración y etiquetas.
- Frames sin manos.
- Pipeline de entrenamiento con dataset simulado.
- Generación de modelo, metadata, reporte y matriz de confusión.
- Cobertura de todas las etiquetas en los splits de entrenamiento y validación.
- Recorrido completo y rama alternativa del Modo Reel.

Resultado validado durante el desarrollo:

```text
27 passed
```

## 11. Prueba manual completa

Antes de grabar el reel o distribuir un build, completar este checklist:

- [ ] La aplicación abre sin consola adicional.
- [ ] La cámara correcta puede seleccionarse.
- [ ] El video está reflejado.
- [ ] Una y dos manos muestran landmarks.
- [ ] Los gestos se reconocen sin parpadeo excesivo.
- [ ] Una postura sostenida no agrega palabras repetidas.
- [ ] Agregar, eliminar, limpiar y copiar funcionan.
- [ ] Escuchar reproduce la frase.
- [ ] Cambiar de modo no congela la ventana.
- [ ] Modo Reel completa `Hola · Sí · 1 · 2 · 3 · 4 · 5 · Gracias`.
- [ ] Una seña fuera de orden no avanza el recorrido guiado.
- [ ] `Sí` y `No` se distinguen de forma consistente en el encuadre usado para grabar.
- [ ] Entrenamiento guarda JSONL, no imágenes por defecto.
- [ ] Cerrar la app libera la webcam.
- [ ] Al volver a abrirla, la cámara funciona nuevamente.
- [ ] Funciona durante al menos 15 minutos sin crecimiento continuo de memoria.
- [ ] Funciona con la red deshabilitada después de descargar los modelos.

## 12. Generar el ejecutable de Windows

La forma recomendada es:

```bat
build_windows.bat
```

El script crea o reutiliza `.venv`, instala dependencias, descarga modelos, ejecuta pytest y construye el paquete.

También puede hacerse manualmente:

```bat
python -m scripts.download_models
pytest
python -m PyInstaller --noconfirm --clean build.spec
```

El resultado es un paquete `onedir`:

```text
dist\SIGNAL\SIGNAL.exe
```

Debe distribuirse la carpeta `dist\SIGNAL` completa, no sólo el `.exe`.

El build usa `console=False`, por lo que no abre una terminal adicional. Incluye modelos, recursos, configuración e icono. PyInstaller no genera ejecutables Windows desde Linux; para ello debe ejecutarse en Windows o utilizar `.github/workflows/windows-build.yml`.

### Probar el ejecutable

1. Copiar `dist\SIGNAL` a una máquina Windows limpia.
2. No instalar Python en esa máquina.
3. Ejecutar `SIGNAL.exe`.
4. Repetir las pruebas de cámara, reconocimiento, TTS y cierre.
5. Desconectar Internet y comprobar que continúa funcionando.

## Linux y WSL

Linux es útil para desarrollo y pruebas automatizadas:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m scripts.download_models
pytest
python -m app.main
```

En Debian/Ubuntu pueden ser necesarias bibliotecas de escritorio:

```bash
sudo apt-get update
sudo apt-get install libgl1 libegl1 libgles2 libglib2.0-0 libxkbcommon0 libfontconfig1 libfreetype6
```

WSL normalmente no expone `/dev/video*`; aunque la UI y MediaPipe puedan iniciar, la prueba de webcam debe hacerse en Windows nativo.

## Solución de problemas

### `python` o `py -3.11` no existe

Instalar Python 3.11 x64 desde python.org y habilitar `Add Python to PATH`. Reiniciar la terminal.

### `No se pudo abrir la cámara`

- Revisar Configuración → Privacidad y seguridad → Cámara.
- Permitir acceso a aplicaciones de escritorio.
- Cerrar otras aplicaciones con webcam.
- Probar otro índice en el selector.
- Desconectar y volver a conectar la webcam USB.

### `Falta el modelo` o `Modelo no disponible`

```bat
python -m scripts.download_models
```

Confirmar que los dos archivos `.task` existen dentro de `models/`.

### `Modelo LSU no entrenado`

No es un error de MediaPipe. Significa que todavía no existe `static_model.joblib` ni `dynamic_model.joblib`. Recolectar al menos dos sesiones y ejecutar el entrenamiento correspondiente.

### No aparecen landmarks

- Mejorar iluminación.
- Alejar la mano de los bordes.
- Mostrar palma y dedos completos.
- Evitar contraluz fuerte.
- Activar la casilla `Landmarks`.

### FPS bajos

- Cerrar aplicaciones pesadas.
- Usar 640 × 480.
- Aumentar `inference_every_n_frames` en `app/resources/defaults.json`.
- Evitar cámaras virtuales o resoluciones 4K.

### No se escucha la frase

- Instalar una voz de Windows.
- Comprobar el volumen.
- Probar primero una frase no vacía.
- Revisar los logs de la aplicación.

### Dónde están los logs

En ejecución desde código, los logs se guardan en la carpeta local de datos de SIGNAL. En Windows suele ser:

```text
%LOCALAPPDATA%\SignsRecognition\logs\app.log
```

Los logs son rotativos y no contienen frames de cámara.

## Privacidad

- El video se procesa localmente.
- No se graba ni se sube a servicios externos.
- No se requiere cuenta.
- No se envían landmarks desde el código de la aplicación.
- Las imágenes de debugging están desactivadas por defecto.
- Los datasets permanecen en el equipo.

MediaPipe declara que procesa las entradas en el dispositivo, aunque su aviso menciona posibles métricas de rendimiento del SDK. Para una auditoría estricta, probar el ejecutable con tráfico saliente bloqueado.

## Limitaciones

- El clasificador LSU inicial está orientado a un presentador, no a población general.
- La frase es una secuencia de glosas reconocidas, no una traducción gramatical completa LSU → español.
- Rostro, postura corporal y componentes no manuales no forman parte del clasificador actual.
- La calidad depende de iluminación, encuadre, muestras y consistencia del gesto.
- No se distribuyen datos ni pesos derivados de LSU-DS o iLSU-T.

## Más documentación

- [Arquitectura](docs/architecture.md)
- [Investigación de modelos](docs/model-research.md)
- [Cómo agregar una seña](docs/adding-a-gesture.md)
