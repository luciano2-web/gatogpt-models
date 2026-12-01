# Ficha del adaptador Félix / GatoGPT (LoRA sobre SmolVLM2-500M)

## Qué es
Adaptador LoRA **entrenado de verdad** (pesos, no un prompt) sobre
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` en la revisión `4cde9d208e19519c36917aa170fffc7e381aa0ad`.
Objetivo: responder en español al estado de una tablet Redmi Pad SE a partir de una imagen.

- Pesos: `adapter_model.safetensors` (3276800 parámetros entrenables,
  256 tensores, r=16, alpha=32).
- Módulos objetivo: `.*text_model.*\.(q_proj|k_proj|v_proj|o_proj)$` (solo el modelo de lenguaje;
  el codificador visual SigLIP queda congelado).
- Repositorio del adaptador: https://huggingface.co/Luciano-felix26/felix-smolvlm2-500m-lora

## Entorno de entrenamiento (lo que realmente hubo)
- **Sin GPU**: `torch.cuda.is_available() == False`. Todo se entrenó en CPU.
- CPU: 4 hilos visibles, 8.0 GiB de RAM.
- torch 2.15.0+cpu, transformers 4.52.4,
  peft 0.22.0, dtype bfloat16.
- Tiempo total de entrenamiento: 73.8 min para 48 pasos
  (~92 s/paso).

## Datos
- **Sintéticos**: 96 imágenes de entrenamiento y 24 de evaluación dibujadas con PIL
  (`make_data.py`), 6 escenas: pantalla apagada, encendida correcta, cargando, líneas/panel,
  mensaje de error, cristal roto.
- **No son fotos reales.** Aprobar con estos dibujos NO demuestra que funcione con fotos de una
  tablet de verdad.

## Entrenamiento
- 48 pasos, batch 1, lr 0.0002 (OneCycle), AdamW.
- Pérdida calculada **solo sobre la respuesta del asistente**: el prompt (incluida la pregunta y
  los 891 tokens de prompt) va con `-100`; verificado que ningún
  token de imagen (n/d) está supervisado.
- Verificación del paso único (paso 2 del encargo): pérdida finita (2.5248),
  128 tensores del adaptador cambiados, guardar/recargar/generar OK.
  Evidencia: `smoke_step.json`.
- Curva de pérdida: `train_log.csv` (48 líneas, una por paso).

## Evaluación (12 imágenes de eval, 2 por escena, generación greedy 40 tokens)
| métrica | base | adaptado |
|---|---|---|
| acierto por palabra clave | 0.25 | 0.25 |

- Confusiones del base (decir "avería"/"rota" cuando solo estaba apagada o bien): 2/12.
- Respuestas distintas del adaptador para 6 imágenes distintas: 3/6
  (prueba de sensibilidad a la imagen: NO superada).
- Tiempo de evaluación: 27.1 min.

### Ejemplos antes / después
| imagen | escena | base | adaptado |
|---|---|---|---|
| `eval_apagada_000.png` | apagada | La pantalla está apagada. La avería no está apagada. | La pantalla está apagada. La avería no está. |
| `eval_apagada_001.png` | apagada | El tablet está en una pared. | La tablet está encendida y funciona normalmente. No hay ninguna excepc |
| `eval_encendida_ok_000.png` | encendida_ok | La pantalla no está apagada, y la avería no está. | La pantalla está apagada. La avería no está disponible. |
| `eval_encendida_ok_001.png` | encendida_ok | Seleccionar un texto. | La tablet está encendida y funciona normalmente. No hay ninguna excepc |
| `eval_cargando_000.png` | cargando | La pantalla está apagada. | La pantalla está apagada. La avería está en la música. |
| `eval_cargando_001.png` | cargando | En la imagen, la tablet está en la puntuación de 100%. | La tablet está encendida y funciona normalmente. No hay ninguna excepc |
| `eval_rayas_000.png` | rayas | La pantalla está apagada. La avería no está. | La pantalla está apagada. La avería está en la máquina. |
| `eval_rayas_001.png` | rayas | La tabla está en blanco. | La tablet está encendida y funciona normalmente. No hay ninguna detenc |
| `eval_sin_senal_000.png` | sin_senal | La pantalla está apagada. | La pantalla está apagada. La avería no está. |
| `eval_sin_senal_001.png` | sin_senal | Sin conexión. | La tablet está encendida y funciona correctamente. No hay ninguna exce |
| `eval_rota_000.png` | rota | La pantalla está apagada. La avería no está apagada. | La pantalla está apagada. La avería está en la música. |
| `eval_rota_001.png` | rota | La tabla está en blanco y está en blanco. | La tablet está encendida y funciona normalmente. No hay ninguna excepc |

### Sensibilidad a la imagen (adaptado, misma pregunta)
- `apagada` → La tablet está encendida y funciona normalmente. No hay ninguna excepción.
- `encendida_ok` → La tablet está encendida y funciona normalmente. No hay ninguna excepción.
- `cargando` → La tablet está encendida y funciona normalmente. No hay ninguna excepción.
- `rayas` → La tablet está encendida y funciona normalmente. No hay ninguna detención o error.
- `sin_senal` → La tablet está encendida y funciona correctamente. No hay ninguna excepción.
- `rota` → La tablet está encendida y funciona normalmente. No hay ninguna excepción.

## Límites y fallos observados (honesto)
- El adaptador aprende el **formato** de respuesta en español ("La tablet está encendida y funciona
  normalmente", "La pantalla está apagada") pero con solo 48 pasos en CPU **todavía
  confunde escenas**: da "encendida y funciona" ante una pantalla apagada, y sigue inventando
  detalles ("la avería está en la música").
- La precisión medida no es suficiente para uso real; hace falta más pasos y, sobre todo,
  **fotos reales** del Redmi Pad SE.
- No se ha convertido a GGUF ni verificado el proyector visual: **no se afirma que funcione en la
  tablet**. Para la tablet haría falta exportar a GGUF con `mmproj` y probarlo allí.

## Licencia
- Modelo base: SmolVLM2-500M-Video-Instruct, licencia **Apache-2.0**.
- Adaptador: Apache-2.0. Datos: sintéticos, generados por el código incluido; sin datos personales.

## Reproducir
```
python make_data.py data
FELIX_MODEL_PATH=<ruta modelo> FELIX_STEPS=48 FELIX_GRAD_CKPT=0 FELIX_IMG_SIDE=0 python train_lora.py
FELIX_MODEL_PATH=<ruta modelo> python eval_compare.py
```
