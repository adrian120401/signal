# Investigación de modelos

Fecha de revisión: 2026-08-06.

## Decisión

La versión inicial usa dos backends locales:

1. El paquete oficial `gesture_recognizer.task` de MediaPipe para una demo inmediata de siete gestos genéricos. No se presenta como LSU.
2. MediaPipe Hand Landmarker y clasificadores propios sobre landmarks para vocabulario LSU recolectado localmente.

No se encontró un modelo preentrenado que combinara LSU, clases adecuadas, licencia redistribuible, inferencia CPU y un pipeline reproducible dentro del stack. Ningún video o landmark de los datasets investigados se incluye en el proyecto.

## Fuentes LSU

### LSU-DS

- Fuente: [sitio del proyecto](https://iie.fing.edu.uy/proyectos/lsu-ds/) y [paper](https://cibpsi.psico.edu.uy/cibpsi.psico.edu.uy/sites/default/files/LSU-DS%20AnUruguayanSignLanguagePublicDatasetforAutomaticRecognition/index.pdf).
- Lengua: Lengua de Señas Uruguaya.
- Contenido: diez signantes, tres cámaras, alfabeto, 23 señas aisladas y siete oraciones; incluye pose y landmarks precomputados.
- Clases aisladas publicadas: Gas, Poco, Permiso, Mate, Nieto, Perro, Mujer, Río, Ambulancia, Club, Obsesión, Sucio/Olor, Playa, Colores, Campamento, Estudiar, Primo, Imagen, Enseñar, Mecánico, Responsable, Teatro y Geometría. Existe una discrepancia entre fuentes para Sucio/Olor.
- Resultado publicado: 93,43% top-1 para 23 clases con una red temporal basada en RGB y OpenPose. Esa métrica no corresponde a un clasificador sklearn limitado a manos.
- Licencia: uso restringido para investigación o educación por solicitantes cualificados. No permite asumir redistribución de datos o pesos derivados.
- Decisión: fuente académica para comprender LSU, no fuente de archivos distribuibles para esta demo.

### iLSU-T

- Fuente: [repositorio](https://github.com/ariel-e-stassi/iLSU-T) y [publicación Udelar](https://www.colibri.udelar.edu.uy/jspui/handle/20.500.12008/50849).
- Lengua: LSU continua interpretada en televisión.
- Contenido: más de 185 horas, múltiples intérpretes, video/audio/texto y alineaciones de subtítulos.
- Limitación: las palabras españolas son texto de las emisiones, no un inventario de glosas aisladas; no ofrece un clasificador pequeño ni landmarks de manos listos para estas ocho clases.
- Licencia: el código y el paper tienen licencias separadas de los datos; el dataset posee restricciones de acceso y transferencia.
- Decisión: fuera de alcance para reconocimiento aislado y empaquetado.

### Léxico TRELSU

- Fuente: [Léxico TRELSU](https://tuilsu.edu.uy/trelsu/), Universidad de la República.
- Uso: referencia lingüística para revisar cada etiqueta antes de grabar muestras propias.
- Limitación: no se copian ni redistribuyen sus videos. El vocabulario de la aplicación queda marcado como pendiente hasta completar la revisión de cada entrada.

## Modelos ASL evaluados

| Modelo | Lengua/dataset | Entrada y CPU | Licencia/limitación | Decisión |
|---|---|---|---|---|
| [Intel `asl-recognition-0004`](https://docs.openvino.ai/2023.3/omz_models_model_asl_recognition_0004.html) | ASL, MS-ASL100; incluye hello, thanks, yes, no, help, good y bad | 16 frames RGB, OpenVINO, CPU | Código Apache-2.0; dataset MS-ASL con condiciones no comerciales | Rechazado: otra lengua, runtime fuera del stack y restricciones de datos |
| [ASL Citizen](https://github.com/microsoft/ASL-citizen-code) | ASL, 2.731 signos | I3D/ST-GCN, PyTorch, pesado para tiempo real | Código MIT; datos bajo términos Microsoft Research | Rechazado para MVP; referencia futura |
| [WLASL](https://github.com/dxli94/WLASL) | ASL, hasta 2.000 glosas | Secuencias RGB/pose | C-UDA y videos externos que pueden desaparecer | Rechazado: no LSU, dependencias y licencia |
| `namratha2412/asl-recognition` | ASL, 77 clases | 30 frames de landmarks, PyTorch, CPU posible | Métricas auto-reportadas y dataset propio sin validación independiente | Rechazado por trazabilidad insuficiente |
| Modelos de alfabeto ASL por imagen | ASL, letras | Imagen completa; desde CNN pequeña hasta ViT | No representan palabras y suelen depender del fondo | Rechazados |

## Modelo elegido

Hand Landmarker devuelve 21 puntos por mano, coordenadas 3D y lateralidad. En modo LSU se generan:

- características estáticas locales a la palma;
- secuencias de 30 frames que preservan trayectoria global, velocidad, escala, lateralidad y ausencia de manos;
- Random Forest, SVM y MLP candidatos, con selección por macro-F1, latencia y tamaño;
- validación agrupada por sesión para no mezclar frames casi idénticos.

Esta estrategia es explicable, funciona en CPU y permite controlar consentimiento y privacidad. Sigue siendo un reconocimiento experimental personalizado, no traducción continua de LSU.
