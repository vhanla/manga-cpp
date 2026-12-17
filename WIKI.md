# WIKI — Guía conceptual y práctica de entrenamiento, datasets y acabado profesional

Esta guía explica **por qué** el sistema funciona como funciona: cómo aprende
el modelo, cómo entrenarlo en dos fases sin romperlo, cómo preparar los datos
(manga moderno o cómic clásico) y cómo el acabado de imprenta de `manga_gui`
convierte una pasada de red en una página lista para imprimir a resolución
nativa.

No sustituye a la documentación técnica; la complementa:

| Documento | Qué contiene |
| --- | --- |
| `README.md` (raíz) | Motor C++: build, CLI, GUI, lector de cómics, formato `.bin` |
| `training/README.md` | Suite de entrenamiento: comandos exactos, flags, Colab, troubleshooting |
| `WIKI.md` (este archivo) | Conceptos, estrategia y criterio para decidir *qué hacer y cuándo* |

Una idea recorre todo el documento: **el modelo C++ nunca cambia**. Todo lo
que se entrena aquí produce el mismo grafo con otros pesos
(`weights/<estilo>.bin`), y el acabado profesional vive fuera de la red, en
`libmanga_core`. Por eso se puede entrenar, comparar y descartar estilos sin
tocar una línea del motor.

---

## 1. Cómo aprende el modelo: el equipo «Lector + Pintor» y sus 3 profesores

### 1.1 Dos mitades con trabajos opuestos

El Generator (`ref/manga-colorization-v2/networks/models.py`) se entiende
mejor como dos especialistas encadenados:

```text
página B/N + color hints (5 canales)
        |
        +-- RAMA DE HINTS  to0->to1->to2->to3 --> aux (128 canales, baja resolución)
        |       "dónde va cada color que pidió el usuario"
        |
        +-- LECTOR (encoder)  SEResNeXt_Origin [3,4,6,3]
                stem -> x1 -> x2 -> x3 -> x4
                "qué se está mirando: trazo, rostro, trama, fondo"
                                |
                                v
        PINTOR (decoder)  tunnel4 -> tunnel3 -> tunnel2 -> exit (+tanh)
          concatena en cada nivel lo que pinta con lo que el Lector vio
          (x4+aux, x3, x2+x1, x0) y fusiona color + hints en la salida
```

- **El Lector (`encoder`, estilo SE-ResNeXt-50: bloques cuello-de-botella
  agrupados `[3,4,6,3]` con atención SE —*squeeze-and-excitation*— por
  bloque)** no pinta nada. Recibe solo el canal de gris (canal 0) y produce
  mapas de características a varias escalas (`x1…x4`): en los niveles bajos
  ve bordes y tramas finas; en los altos, rostros, ropa y contexto de página.
  Su salida es *comprensión del dibujo*.
- **La rama de hints (`to0…to3`)** hace lo mismo pero con la información de
  color que aporta el usuario (o la que el entrenamiento muestrea del
  objetivo, §1.3): convierte puntos de color dispersos en un mapa denso
  (`aux`) alineado con la geometría del Lector.
- **El Pintor (`tunnel4…tunnel2` + `exit`)** es donde ocurre la magia
  práctica: cada *tunnel* concatena lo ya pintado con la escala
  correspondiente del Lector (y `tunnel4` además con `aux`), de modo que el
  color respeta el trazo a todas las escalas — no se sale de las líneas
  porque en cada nivel está *viendo* de nuevo el dibujo. Al final, `exit`
  fusiona `tunnel2` con `x0` (la primera escala de la rama de hints) y una
  tangente hiperbólica acota la salida a RGB válido.

La entrada de la red son 5 canales, idénticos en entrenamiento y en C++:
canal 0 = gris en `[0,1]`; canales 1–3 = RGB del hint en `[-1,1]`
multiplicado por su máscara; canal 4 = máscara binaria del hint. Esta
convención es la misma que implementa `pack_input_5ch_fp16` en el motor.

> Fuera de la red hay dos piezas que no se entrenan y no hay que confundir
> con aprendizaje: el **empaquetado** (la página se reduce a un tamaño
> *packed* múltiplo de 32, p. ej. 384×576) y la **fusión LAB a resolución
> nativa** (§4). La red trabaja siempre a baja resolución; la nitidez final
> se la devuelve el acabado, no más píxeles de inferencia.

### 1.2 Los 3 profesores (solo existen durante el entrenamiento)

El modelo no aprende «del dibujo a color» directamente: aprende a satisfacer
a varios profesores que comparan su predicción con la página a color real.
Junto a la base **L1 en RGB** (error píxel a píxel), actúan tres jueces
congelados de `training/losses.py`:

| Profesor | Qué mira exactamente | Qué fallo corrige | Sin él… |
| --- | --- | --- | --- |
| **VGG16** (perceptual) | Rasgos de `relu1_2`, `relu2_2`, `relu3_3` de una VGG16 (ImageNet) congelada, en `eval()` y sin gradiente | Nitidez local: texturas, bordes y tramas que no se salen del trazo. L1 solo premia el color medio correcto y tolera manchas borrosas; VGG castiga la textura equivocada | Colores en su sitio pero con bordes difusos y halos |
| **DINOv2 ViT-S/14** (semántico, opt-in) | *Patch embeddings* de los últimos 4 bloques del transformer, distancia coseno + L1. Congelado, bajo autocast BF16 | Comprensión global: que la piel parezca piel, el cielo cielo y el pelo pelo **sin necesitar hints**. Es el profesor «de mundo», no de píxeles | El modelo improvisa paletas locales desconectadas del significado de la escena |
| **Crominancia + Saturación** | L1 sobre Cb/Cr en YCbCr (luminancia separada) + diferencia de saturación media por imagen | El tono **sepia/lavado** de los pesos originales: obliga a sacar canales de color vivos y limpios sin tocar la luminancia | Resultado correcto de tono pero desvaído, «año 70» |

Notas prácticas:

- **Pesos por defecto:** `L1 = 1.0`, perceptual `0.1`, crominancia `0.5`.
  DINOv2 está **apagado por defecto** (`--semantic-weight 0.0`): ni se
  descarga ni existe el modelo. Para activarlo, `--semantic-weight 0.15`
  (así corre el notebook `training/colab_train_dinov2manga.ipynb`). Los
  tres profesores son congelados: nunca aprenden, solo juzgan.
- **Por qué el acabado usa LAB y la pérdida usa CbCr:** son dos espacios
  distintos para dos trabajos distintos. La pérdida de crominancia separa
  luminancia de color con CbCr para castigar el lavado; el acabado en
  tiempo real (§4) fusiona en CIELAB porque ahí «luminancia original +
  croma de la red» se mezcla sin ensuciar el papel.
- **Los profesores desaparecen al exportar.** `training/export_to_cpp.py`
  vuelca únicamente el `state_dict` del Generator (645 tensores validados
  en nombre y forma contra la referencia) a un `.bin` FP16. Ni VGG, ni
  DINOv2, ni las pérdidas forman parte del artefacto: la velocidad y el
  grafo en C++ son exactamente los mismos entrenes con el profesor que
  entrenes. Entrenar «mejor» no cuesta ni un milisegundo más en inferencia.
- **Profesor invitado opcional: el Discriminador PatchGAN** (`--adv-weight`,
  por defecto `0.0` = apagado). Actúa como un **director de arte**: no
  conoce tu paleta, pero juzga parches de 70×70 de `concat([gris, RGB])`
  y castiga los que ninguna paleta humana produciría — precisamente el
  resultado «promedio» sepia/marrón al que la regresión L1 tiende en
  objetos sin hints. Con Spectral Normalization y pérdida hinge es estable
  en BF16; su presión empuja al Pintor hacia paletas vivas y atrevidas
  coherentes con las líneas (ideal en cómic clásico). Solo existe durante
  el entrenamiento: en el checkpoint viaja junto al modelo únicamente si
  está activo, y `export_to_cpp.py` lo ignora. Peso típico de arranque:
  `0.05`; vigila el equilibrio `loss_d` / `loss_g_adv` en el log — si
  `loss_d` se desploma a ~0, baja `--disc-lr` o el peso adversarial.

### 1.3 El truco de entrenamiento: auto-supervisión alineada al píxel

No se emparejan páginas B/N con páginas a color. El dataset contiene
**solo imágenes a color**, y por muestra el propio objetivo se degrada en
memoria hasta un B/N verosímil (mezcla de canales RGB, gamma, contraste,
ruido y trama halftone opcional — `training/dataset.py`), y los hints se
muestrean de su propio color (con probabilidad 0.5, 1–15 discos de radio
3–20 px sobre el recorte). Entrada y objetivo nacen del mismo recorte:
alineación exacta por construcción. Esto importa porque una reedición
coloreada nunca está registrada al píxel con su B/N homóloga (otro escaneo,
otra rotulación, otro encuadre): unos pocos píxeles de desplazamiento
enseñan halos — la pérdida L1 premia el compromiso borroso y VGG castiga el
borde desplazado en todas sus capas. Detalle y reglas en `training/README.md`
(«Preparación y Requisitos del Dataset»).

---

## 2. Estrategia en 2 fases (`UNFREEZE_ENCODER` y `LEARNING_RATE`)

En el notebook los parámetros son `UNFREEZE_ENCODER` y `LEARNING_RATE`; en
CLI equivalen a `--unfreeze-encoder` y `--lr`. La estrategia es la misma:

| | Fase 1 — «enseñar al Pintor» | Fase 2 — «afinar al Lector» |
| --- | --- | --- |
| `UNFREEZE_ENCODER` | `False` (sin `--unfreeze-encoder`) | `True` (`--unfreeze-encoder`) |
| `LEARNING_RATE` / `--lr` | `1e-4` | `3e-5` |
| Qué se entrena | `to0…to3`, `tunnel4…tunnel2`, `exit` (22,4 M parámetros). El Lector queda congelado | Lo anterior **más el encoder completo** |
| Objetivo | Que el Pintor se adapte a tu paleta y a los profesores nuevos (VGG + crominancia [+ DINOv2]) sin que el Lector «reaprenda a leer» a la vez | Adaptar la lectura del trazo al estilo concreto (trama de Ben-Day, tinta gruesa de cómic clásico, rostros de otro estilo…) |

### 2.1 Por qué este orden (y por qué bajar el LR ~3×)

- **Fase 1 con el Lector congelado:** si las dos mitades cambian a la vez,
  el Pintor persigue un blanco móvil — cada paso del Lector reinterpreta el
  dibujo y los profesores castigan al Pintor por errores que son del
  Lector. Congelar al Lector le da al Pintor un problema estable: «con esta
  lectura fija, aprende a pintar como nos gusta». Además se aprende rápido:
  el grueso del modelo ya viene entrenado y solo se ajusta la pintura.
- **Fase 2 con LR 3× menor:** al descongelar el Lector, sus pesos ya saben
  leer manga general; queremos *retocar* esa lectura, no reescribirla. Un
  LR de `1e-4` sobre un modelo maduro provoca **olvido catastrófico**
  (*catastrophic forgetting*): en pocos pasos destruye competencias previas
  (rostros, tramas, respeto del trazo) que costaron el preentrenamiento
  original, y el modelo cae a «pinta como un principiante con tu paleta».
  `3e-5` es el compromiso clásico: suficiente para especializar, demasiado
  poco para borrar.
- **Detalle de implementación que verás en el log:** el optimizador AdamW
  guarda los momentos de cada parámetro entrenable. Al cambiar el conjunto
  entrenable (Fase 1 a Fase 2) el estado no es restaurable y `train.py`
  imprime un aviso y crea un optimizador nuevo — es correcto; la
  numeración de pasos sí se conserva. Con el *mismo* conjunto, la
  reanudación es exacta (pesos + momentos + paso).

### 2.2 Cuándo saltar de fase: criterio visual, no un número mágico

No existe «el paso 2000» universal: el punto de salto depende de cuántas
imágenes, qué *batch* efectivo y qué estilo. Guíate por evidencia, en este
orden:

1. **Cuadrículas `val_step{N}.png`** (cada `--val-every`, 50 por defecto):
   cuatro paneles — entrada B/N | hints | predicción | objetivo. En Fase 1
   busca que la predicción deje de sangrar fuera del trazo, que la paleta
   sea estable entre paneles y que la saturación ya no se hunda.
2. **Prueba real en `manga_gui`** (o CLI) con el checkpoint exportado a un
   `.bin` temporal: páginas que *no* están en el dataset, hints puestos a
   mano, tamaños packed distintos. El modelo que solo funciona en sus
   propias cuadrículas está memorizando (§3).
3. **Señal de madurez del Pintor:** cambias el dataset-estilo y aun así los
   errores restantes son de *lectura* («confunde trama con sombra», «el pelo
   oscuro lo tiñe de azul») y no de pintura («todo lavado», «colores que se
   salen»). Cuando el fallo es del Lector, toca Fase 2; antes, seguir en
   Fase 1 solo sobreajusta la pintura a un lector genérico.

### 2.3 Checkpoints como «cápsulas del tiempo»

Cada guardado (`--save-every`, 200 por defecto) escribe en `training/checkpoints/`:

- `checkpoint_step{N}.pth` — cápsula inmutable del hito *N*: pesos del
  modelo + número de paso + estado completo del optimizador AdamW
  (los momentos del subconjunto entrenable; ≈250–350 MB por archivo).
- `last.pth` — el mismo contenido sobrescrito en cada guardado: «el estado
  más reciente», sea el que sea.
- `val_step{N}.png` — la cuadrícula de validación del momento.

Con eso se trabaja como un laboratorio:

- **Retroceder:** si la Fase 2 sobreajusta (color «pegajoso» que se sale del
  trazo, paleta que se rigidiza), exporta el `checkpoint_step{N}.pth`
  anterior a la fase y descarta el resto. La cápsula es el punto de
  restauración; no hay que reentrenar.
- **Bifurcar:** apunta `--weights` al hito elegido y usa un `--out-dir`
  nuevo por experimento. Dos ramas desde el mismo hito (p. ej. una con más
  peso semántico y otra con más épocas) no se pisan los `last.pth`.
- **Reanudar:** `--weights checkpoints/last.pth` continúa entrenamiento
  con optimizador y numeración exactos si el conjunto entrenable coincide
  (§2.1).
- **Higiene de disco:** conserva `last.pth` y como mucho el mejor hito
  validado; borra los intermedios descartados a medida que avanza la
  sesión (cada uno ocupa lo de una película corta).

### 2.4 Especialistas por época/estilo: varios `.bin`, un solo motor

Exportar es barato y el motor no distingue estilos: `manga_gui` lista
automáticamente todo `weights/*.bin` junto al modelo activo y permite
cambiar en caliente; la CLI usa `--weights`. Nombrar con intención paga al
mes siguiente:

```text
weights/weights_fp16.bin             # base original (no tocar)
weights/manga_ditov2_step600.bin     # hito 600, VGG + DINOv2 + crominancia
weights/manga_moderno_f2.bin         # especialista manga actual, tras Fase 2
weights/clasico_60s.bin              # especialista cómic clásico años 60/70
```

```sh
cd training
uv run python export_to_cpp.py --checkpoint checkpoints/checkpoint_step2000.pth \
    --output ../weights/manga_moderno_f2.bin
```

Como todos los estilos comparten arquitectura y formas, la caché de
algoritmos cuDNN (`weights/cudnn_algo_cache.bin`) se reutiliza entre
exportaciones; solo se re-afina si cambian los tamaños *packed*.

---

## 3. Datasets y épocas: manga moderno vs. cómic clásico

### 3.1 Imágenes = variedad; pasos = progreso

Son dos ejes distintos y confundirlos es la fuente número uno de
sobreajuste:

| Concepto | Qué es | Qué aporta |
| --- | --- | --- |
| **Imágenes** (páginas del dataset) | Páginas distintas que el modelo puede ver | **Variedad**: otros rostros, ropas, fondos… es lo único que impide memorizar |
| **Época** (*epoch*) | Una pasada completa por el dataset | Repetir lo mismo: refuerza, pero no enseña nada nuevo tras la 2ª–3ª pasada |
| **Paso** (*step*) | Una actualización del optimizador (con el *batch* efectivo = `--batch-size` × `--grad-accum`, 2×4 = 8 por defecto) | **Progreso real**: el modelo avanza paso a paso; los checkpoints y las cuadrículas viven en pasos |

Con 300 páginas y 10 épocas el modelo ve 300 dibujos diez veces: memoriza
esas 300 páginas (las reproduce perfectas en `val_step*.png` y falla en
cualquier página nueva). Con 1.500 páginas y 2 épocas ve 1.500 dibujos dos
veces: generaliza. Antes de añadir épocas, añade variedad; si no la hay,
`--epochs` alto con `--lr` bajo solo afina la memorización. Rangos sanos de
referencia (detalle en `training/README.md`): **300–1.500 páginas**, lado
menor ≥ 512 px (ideal 800–1600), solo imágenes a color
(`.jpg/.jpeg/.png/.webp`, búsqueda recursiva).

**Síntomas de sobreajuste:** validación perfecta en el dataset y desastre
fuera; paleta rígida que se impone a escenas que deberían ser distintas;
hints ignorados («pinta lo que ya memorizó»). **Cura:** más variedad,
retroceder a una cápsula anterior (§2.3) y/o bajar épocas, no subirlas.

### 3.2 Manga moderno vs. cómic clásico (años 60/70): no es el mismo problema

| Eje | Manga / cómic moderno | Cómic clásico años 60/70 |
| --- | --- | --- |
| Trazo y trama | Tinta limpia, tramas digitales finas | Tinta más gruesa, tramas manuales, **puntos Ben-Day** impresos |
| Papel | Blanco neutro (o espectacularmente coloreado de origen) | **Amarillento/envejecido**, a veces con manchas y amarilleo no uniforme |
| Color de referencia | Paletas planas y saturadas, degradados | Tintas limitadas de imprenta (4 tintas), registro imperfecto |
| Portadas | Suelen ser ilustraciones a todo color | **Full-bleed**: la imagen sangra hasta el borde, sin marco |

Consecuencias prácticas:

- **El papel amarillento no debe entrar en el objetivo tal cual.** Si el
  amarillo forma parte del GT, el modelo aprende «los fondos claros son
  crema» y lo reproducirá en páginas limpias. Se corrige antes de entrenar
  (blanqueo de `prepare_comics.py`, §3.3) y/o en inferencia con los niveles
  de §4 — nunca dejando que la red lo aprenda como «color».
- **Los puntos Ben-Day** son textura de la época: si el objetivo es
  colorear limpio, las páginas con trama impresa muy presente enseñan a la
  red a *tratar la trama como color*; conviene quedarse con interiores
  cuya reproducción sea lo más limpia posible y dejar que la síntesis
  halftone del dataset (opcional) enseñe a *leer* tramas, no a pintarlas.
- **Modelos especialistas:** un solo modelo para ambas épocas acaba en
  promedio tibio. Es más barato entrenar dos especialistas (§2.4:
  `clasico_60s.bin` vs. `manga_moderno_f2.bin`) y elegirlos en el desplegable
  de la GUI según la obra.

### 3.3 `prepare_comics.py`: de volúmenes `.cbz/.cbr` a páginas entrenables

`training/prepare_comics.py` convierte carpetas de archivos
(`.cbz/.cbr/.rar/.zip` o carpetas de imágenes) en un directorio de páginas
interiores limpias, en paralelo:

```sh
cd training
uv run python prepare_comics.py --src-dir ~/comics --out-dir data/prepared
# variantes: --skip-first 2 --skip-last 2 --min-size 400 --no-clean-paper
```

Por volumen descarta, y lo contabiliza en el resumen final:

- páginas por **posición** (primeras/últimas `--skip-first/--skip-last`, 2
  por defecto: portada, créditos y contraportada);
- páginas **B/N** e **infra-dimensionadas** (`--min-size`, 400 por defecto);
- **relaciones de aspecto atípicas** (tolerancia `--aspect-tol` 0,08):
  páginas dobles, inserts y portadas de otro tamaño — leer una doble como
  página simple enseña una composición que no existe en inferencia;
- **portadas full-bleed** que sobreviven al recorte por posición: detecta el
  anillo oscuro de bordes frente a la mediana del volumen
  (`--filter-full-bleed`, activo por defecto).

Lo que queda se blanquea si procede (`--clean-paper`: estiramiento de
luminancia que neutraliza el papel envejecido sin desplazar el matiz),
se **redimensiona a lado menor 512 px** (`--target-short-side`) y se guarda
como `<volumen>_<página>.jpg` (calidad 95) listo para entrenar en local o
para empaquetar hacia Colab (`tar` + plantilla `training/colab_train.ipynb`,
ver `training/README.md`). Entrenar a 512 px de lado menor mantiene la
escala de trazo coherente con la inferencia (packed 576 por defecto) sin
quemar la VRAM de una GTX 1650 o una T4 en decodificar páginas de 4.000 px.

---

## 4. Acabado de imprenta en tiempo real (`manga_gui` / `libmanga_core`)

La red pinta a baja resolución; que el resultado parezca *impreso* es
trabajo de tres etapas GPU que envuelven a la inferencia, todas en
`libmanga_core` (`src/manga_engine.cpp` + kernel LAB de `src/kernels.cu`).
En la GUI aparecen como tres secciones del panel — *Preprocess Levels*,
*AI & Hints*, *Ink & Finish* — pero el orden de ejecución es 1, 2, 3:

### Etapa 1 — Preprocess Levels (antes de la IA)

Ajuste de niveles sobre el gris de entrada (puntos negro/blanco y gamma,
en GPU): blanquea el papel envejecido *antes* de que la red lea la página,
ensancha el rango de tinta y neutraliza el amarillo del escaneo. Es un
histograma clásico, no aprendizaje: barato y reversible. Ojo: cambiar
niveles cambia la entrada de la red, así que obliga a un *forward*
completo. Por eso la GUI marca esos cambios como «pendientes de aplicar»
cuando el modo automático está desactivado.

### Etapa 2 — IA a resolución *packed*

El Generator corre a tamaño reducido (384/576/768/1024 de lado mayor, según
el desplegable) con CUDA graphs: rápido (~200 ms a 576 en la GTX 1650 de
referencia) y con calidad de color suficiente, porque lo que la red decide
es **croma**, no detalle fino. Su salida RGB a baja resolución se cachea
cruda junto al gris preprocesado — esa caché es la que hace la Etapa 3
casi instantánea.

### Etapa 3 — Fusión CIELAB (resolución nativa) + Ink Multiply + Color Hold

Un único kernel por píxel a resolución completa de la página:

1. **Fusión CIELAB:** cada píxel de la salida de la red se convierte a LAB
   y se interpola bilinearmente; se descarta su luminancia y se injerta la
   **luminancia original** (la ya corregida por Niveles) a resolución
   nativa. Resultado: el croma es de la IA, el trazo y el papel son los del
   escaneo original, nítidos al 100 %. El control *LAB intensity* mezcla
   ese croma entre «gris» (0) y «color de la IA» (1) — es el termostato de
   lavado/sepia de la obra.
2. **Ink Multiply (*Ink strength*):** una máscara de tinta derivada del
   gris original (suavizada entre papel y negro sólido) multiplica el
   resultado: donde hay tinta negra, el negro se recupera aunque la red lo
   tiñera; donde hay papel, no toca nada. Es la diferencia entre «color
   encima de líneas» e «ilustración entintada».
3. **Color Hold (*Color hold*):** las líneas finas/medianas (tinta parcial)
   no quedan grises: toman un tinte oscuro y saturado muestreado del LAB
   circundante. Una línea de contorno sobre un vestido rojo sale rojo
   oscuro, no gris — el acabado que separa un coloreado «de imprenta» de
   uno «de fotocopia».

Mover los sliders de *Ink & Finish* (LAB, tinta, hold, vibrance) **no
re-ejecuta la red**: `reapply_post()` re-lanza solo esta etapa sobre la
salida cacheada en ~0,37 ms — tres órdenes de magnitud menos que un
*forward*. Por eso en la GUI esos controles responden al instante y los de
niveles/hints no: cambiar la pintura es gratis, cambiar lo que la IA lee
cuesta un *forward*.

| Síntoma en pantalla | Control | Receta prudente |
| --- | --- | --- |
| Papel crema que tiñe la página | *White point* (Preprocess) | Subir hasta que el papel abra a blanco sin quemar medios tonos |
| Todo lavado/sepia | *LAB intensity* + modelo | Subir LAB a 0,85–1,0; si persiste, el modelo necesita crominancia (§1.2), no más slider |
| Tinta grisácea, sin cuerpo | *Ink strength* | Subir hacia 0,5–0,8; el negro debe volver a ser negro |
| Contornos finos sin color | *Color hold* | Subir moderado (0,2–0,5); en exceso «ensucia» líneas sobre fondos claros |
| Piel saturada/magenta | *Vibrance* | Bajar a ≤0; el propio kernel protege tonos de piel al subir vibrancia |

### 4.1 Flujo completo recomendado (de la obra al `.bin` en pantalla)

```text
.cbr/.cbz --prepare_comics.py--> páginas limpias 512 px --> Fase 1 (LR 1e-4, Lector congelado)
                                                              |  val_step*.png + prueba en manga_gui
                                                              v
                                        exportar candidato --> ¿pinta limpio y respeta el trazo?
                                                              | sí
                                                              v
                                        Fase 2 (--unfreeze-encoder, LR 3e-5) --> exportar especialista
                                                              |
                                                              v
                               weights/<estilo>.bin --> desplegable de manga_gui / --weights en CLI
                                                              |
                                                              v
                               Niveles (papel) -> IA (packed) -> LAB + Ink + Hold (res. nativa)
```

1. Prepara el dataset con `prepare_comics.py` (§3.3) — nunca B/N mezclados.
2. Fase 1 hasta que la pintura sea estable (§2.2); exporta un candidato y
   pruébalo en la GUI sobre páginas fuera del dataset.
3. Fase 2 desde la mejor cápsula; exporta el especialista con nombre claro.
4. Compara `.bin` en el desplegable sin recompilar; conserva `last.pth` y
   el mejor hito, descarta el resto.
5. En producción, el acabado (§4) pone el papel, la tinta y el hold — la
   red solo decide el color.

---

## Glosario mínimo

- **Packed size:** tamaño reducido al que corre la red (lado mayor
  384/576/768/1024, múltiplo de 32). La resolución final la devuelve la
  fusión LAB, no la red.
- **Hint:** punto de color (x, y, RGB, radio) que el usuario o la síntesis
  de entrenamiento inyectan en los canales 1–4. Sin hints el modelo decide
  solo (ahí es donde DINOv2 se gana el sueldo).
- **Step / epoch:** ver §3.1. Los checkpoints se numeran en pasos.
- **Ground truth (GT):** la página a color objetivo del entrenamiento.
- **Full-bleed:** imagen que sangra hasta el borde sin marco (portadas).
- **Ben-Day dots:** puntos de trama de la imprenta clásica para simular
  tonos con tintas planas.
- **Overfitting / olvido catastrófico:** memorizar el dataset (§3.1) /
  borrar lo aprendido al subir el LR en la Fase 2 (§2.1).
- **Cápsula del tiempo:** un `checkpoint_step{N}.pth` con pesos + paso +
  momentos AdamW, restaurable y bifurcable (§2.3).