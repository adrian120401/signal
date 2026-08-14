# Agregar una seña

1. Verificar la lengua y la variante con una fuente competente. Para LSU, registrar la entrada consultada en TRELSU y, cuando sea posible, revisión de una persona competente en LSU.
2. Agregar la etiqueta a `app/resources/gestures.json`: identificador estable, texto, glosa, tipo estático/dinámico, manos necesarias y referencia. No reutilizar una postura genérica con un significado LSU inventado.
3. Abrir Entrenamiento, seleccionar la etiqueta y crear al menos tres sesiones separadas. Las imágenes deben permanecer desactivadas salvo consentimiento explícito.
4. Para estáticas, ejecutar:

   ```bash
   python -m scripts.train_static_classifier
   ```

5. Para dinámicas:

   ```bash
   python -m scripts.train_dynamic_classifier
   ```

6. Revisar `artifacts/training-report.json` y `artifacts/confusion-matrix.png`. No aceptar una clase que se confunda sistemáticamente con otra.
7. Probar iluminación, distancia, mano dominante, ausencia de manos y postura sostenida. El modelo del MVP está optimizado para la persona que produjo las muestras.

Para distribuir pesos entrenados se necesita consentimiento que cubra entrenamiento, pesos derivados y el uso previsto.
