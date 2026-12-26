# Qué archivo es el vigente

**Master vigente (`2026-11-26`, repo `data/master/`):** **124 toxinas peptídicas CaV-directas** (`Toxin_unique.csv` / `Modeling_tracker.csv`) + **2 proteínas CRISP/CAP** (`CaV_active_venom_proteins_CRISP_CAP.csv`) = **126 entradas en paleta** (`unique_toxin_palette.csv`), **223 pares toxina–canal** (`Toxin_channel_pairs.csv`), **138 filas en `Curated_master.csv`** (+19 en `2026-11-24_held_out_not_direct_CaV.csv`).

- **Cambios `2026-11-26` (sin renumerar T-IDs; `T144–T153` siguen reservadas en excluidos):**
  - **`T154` — BPP2** (*Blarina brevicauda*, 52 aa, `DCSQDCAACSILARPAELNTETCILECEGKLSSLNTWGICKEFLHPSKVDLP`, disulfuros experimentales `C2–C27; C6–C23; C9–C40`, activador directo de `hCaV3.2` `-11 mV` a `0.84 µM`; Hara et al., *JBC* 2023, 299, 105066 & *Toxins* 2025, 17(11), 549; par `P236` `T154__Cav3.2`).
  - **`T155` — ω-Agatoxin-Aa5a** (`P0DL48`, *Agelenopsis aperta*, 48 aa, `EACAGAYKSCDKVKCCHDRRCRCNIAMDNCVCKLFYCELFGTCDRLKP`, 10 Cys, `C3–C16*; C10–C21*; C15–C32*; C23–C30*`, bloquea CaV en células granulares de cerebelo de rata `IC50 = 200 nM`, subtipo no especificado; par `P237`).

**Baseline previo (`2026-11-24`, LabNotebook Excel `dbs/26-11-24_Cav_toxins_master.xlsx`):** 136 filas en `Curated_master.csv`, 125 T-IDs (122 peptídicas CaV-directas + 3 atlas-only `T122`/`T126`/`T137`), 2 filas de agregado sin ID.

**Criterio de inclusión:** toxina peptídica que **se une directamente** a un canal CaV y tiene
efecto reportado sobre él. Los mecanismos indirectos quedan fuera. Un registro **sin actividad
CaV verificada no entra**, aunque tenga secuencia y estructura resueltas. Las proteínas de veneno no peptídicas (CRISP/CAP) se llevan aparte en `CaV_active_venom_proteins_CRISP_CAP.csv`.

## Conteo vigente (2026-11-24 — sin renumerar T-IDs)
- **122** toxinas peptídicas CaV-directas en `Toxin_unique.csv` (y `Modeling_tracker.csv`)
- **2** proteínas de veneno CaV-activas CRISP/CAP aparte en `CaV_active_venom_proteins_CRISP_CAP.csv` (`T105` Scoloptoxin SSD976, 187 aa; `T121` Helothermine, 223 aa) — fuera del conteo de toxinas peptídicas
- **6** en `Toxin_unique_not_Cav.csv` (3 atlas-only del master [`T122`, `T126`, `T137`] + 3 indirectos GABA-B [`T138`–`T140`])
- **19** en `2026-11-24_held_out_not_direct_CaV.csv` (`Excluded_records`: `T008`, `T051`, `T061`, `T078`, `T079`, `T127`, `T138`–`T140`, reservas `T144`–`T153`)
- **Cambios 2026-11-24 (`G088`, `G089`):**
  - **G088**: `T078` (Purotoxin-1, `P86269`, `2KGU`) y `T079` (Purotoxin-2, `B3EWH0`, `2MZF`/`2MZG`) movidas a `Excluded_records` (toxinas P2X3 sin actividad CaV directa demostrada).
  - **G089**: `T103` (`P0DPT6`, Ssd3c, 53 aa; 8.6% bloqueo CaV a 10 nM) y `T104` (`P0DPV0`, Ssd1b, 78 aa) ya tenían T-IDs separados; se limpiaron sus títulos/potencia mezclados. `T105` (`P0DPU1`, SSD976, 187 aa) y `T121` (`Q91055`, helothermine, 223 aa) se movieron a `CaV_active_venom_proteins_CRISP_CAP.csv`. Respaldos en `archive_pre_2026-11-24/`.

## Historial
| archivo | fecha | T-IDs | estado |
|---|---|---|---|
| `Curated_master.csv` | 24-nov | **125** (122 pept. + 3 atlas) | **VIGENTE** |
| `../26-11-24_Cav_toxins_master.xlsx` | 24-nov | **125** (+2 CRISP/CAP, +19 excl.) | **Excel VIGENTE** |
| `archive_pre_2026-11-24/Curated_master.csv` | 22-nov | 129 | respaldo pre-G088/G089 |
| `../archive_workbooks/superseded_2026-11-24/26-11-22_Cav_toxins_master.xlsx` | 22-nov | 129 | archivado |
| `2026-11-22_Curated_master.csv` | 22-nov | 131 | **NO USAR**: incluye T051/T127, restaurados por error y revertidos (G083) |
| `2026-11-21_Curated_master.csv` | 21-nov | 129 | snapshot del de 11-10 |
| `archive_pre_2026-11-22/Curated_master_2026-11-10.csv` | 10-nov | 129 | respaldo del anterior |
| `../archive_workbooks/superseded_2026-11-22/` | 6–7 nov | — | 8 workbooks archivados |

## Lo que pasó el 2026-11-22 (léelo antes de tocar el registro)
Se detectó que 7 IDs de la tabla histórica de 136 ya no estaban en el master y se intentó
restaurarlos. **Fue un error y se revirtió el mismo día.** Las bajas sí estaban documentadas,
solo que en `Gaps_and_alerts.csv`, que **se indexa por `Curated #` (#9, #52, #62), no por T-ID**
— por eso una búsqueda por T-ID no las encuentra:

- **G078** (2026-11-08) sacó T008, T051 y T061: "only inactive CaV observations in the retained
  pair table". Instrucción explícita: *do not restore to the CaV-active master without direct
  positive evidence*.
- **G079** sacó la familia hainantoxina-X (T127): sin actividad CaV verificada.
- **G080** sacó la canasta de nombres sin verificar (T109).
- **G076 no contradice a G079**: reserva el *ID* T127 para Hainantoxin-X D2Y2C4 mientras el
  *registro* queda fuera del registro activo. Son compatibles.

Los excluidos viven en `2026-11-22_held_out_not_direct_CaV.csv` con secuencia, disulfuros y PDB
intactos. Ese archivo **es** el "external negative/control or excluded-claims archive" que pide G078.
Quedó registrado como **G083** para no repetir el error.

## Auditoría de secuencias (2026-11-22)
Se comprobaron las **124 accesiones UniProt** del master contra UniProt. **Cero discrepancias**:
126 filas verificadas, todas coinciden. La base no tenía errores de secuencia.

El hallazgo real es una **convención no documentada**: el campo de secuencia madura empaqueta
**varias isoformas separadas por ` / `** (5 filas: T018 GVIA/GVIB/GVIC, T031 CnVIIH, T033
MoVIA/MoVIB, T046 las dos cadenas procesadas, T065 Hs2a) y en T111 guarda **notación de residuos
modificados** (`N-gammaE-S-gammaE-C-P-dW-H-P-W-C-NH2`), no letras.

Un lector ingenuo concatena las isoformas y reporta una secuencia 2–3 veces más larga. **Esa es la
causa raíz** de los fallos del wave check en la entrada 28 GVIA (*"87 aa vs template"*) y la 31
MoVIA/B (*"64 aa vs template"*), y de 14 hallazgos de `QC_audit` que eran falsos positivos.

**Arreglo:** columna nueva `Primary mature sequence (parsed 2026-11-22)` en `Curated_master.csv`
— una secuencia inequívoca por fila (la primera isoforma), vacía donde la celda es notación PTM
(133 de 140 filas tienen valor). **Los parsers y los constructores de YAML deben leer esa columna,
nunca partir la celda cruda.** La celda cruda conserva todas las isoformas, intacta.

## Correcciones hechas dentro de la misma sesión
Dos cosas se hicieron mal y se revirtieron el mismo día. Quedan registradas para no repetirlas:

1. **G083** — Se restauraron T051 y T127 al master creyendo que su baja no estaba documentada.
   Sí lo estaba (G078/G079). Revertido; el master volvió a 129 T-IDs.
2. **G084** — Se recortaron las secuencias de T018, T031 y T065 creyéndolas repeticiones. Eran
   isoformas separadas por ` / `. Restauradas intactas desde el respaldo del 10-nov.
   **Verificado: 0 secuencias difieren del respaldo.**
3. **G081** — Se reportó un error de secuencia en Kurtoxin-like II. No lo era: UniProt confirma que
   P0C5F1 y P58910 comparten la misma secuencia de 63 aa, así que agruparlas bajo T095 es correcto.

## Pendientes abiertos
- **`QC_audit`: 20 hallazgos abiertos**, reales. En su mayoría cobertura incompleta de puentes
  disulfuro (posibles Cys libres: T006, T044, T059, T066, T067) y posiciones de disulfuro fuera de
  rango o que no caen en Cys (T045, T048), más T047 con número impar de Cys. Los otros 19 hallazgos
  quedaron cerrados: 14 falsos positivos del checker (no entiende ` / `), 3 de IDs retirados, 2 ya
  resueltos en noviembre.
- **El checker de `QC_audit` sigue sin entender la convención ` / `.** Si se vuelve a correr tal
  cual, volverá a generar los mismos 14 falsos positivos. Debe leer la columna parseada.
- **G082 resuelto**: T144–T153 ahora existen como reservas visibles en el archivo de excluidos.
  El ID más alto en uso es **T153**.

## Estado de las hojas / tablas
**Al día:** `Curated_master`, `Toxin_unique_not_Cav`, `Excluded_records` (nueva),
`Gaps_and_alerts` (+G081/G082/G083), `QC_audit` (3 filas de IDs retirados marcadas),
`Modeling_census` (nota de conciliación).

**Sin cambios a propósito:** `Toxin_unique.csv` (126). Es el set CaV modelable y ninguno de los
movimientos del 22 lo toca, así que el pipeline en curso no se ve afectado.

**Desactualizadas (7 y 10 de noviembre):** `Compact_master`, `Toxin_channel_pairs`,
`Toxin_other_channel_pairs`, `Toxin_references`, `All_UniProt`, `Families_translational`,
`Family_cousin_structures`, `PDB`, `Contacts_8WE7`, `References`.
**No se regeneraron a propósito:** tienen columnas de revisión hecha a mano (cláusulas verbatim,
`Tier review note`, `Pair reference status`, `Suggested PMID (title match; verify)`) que un
rebuild automático destruiría. Además `Toxin_channel_pairs` no tiene script generador en
`scripts/`. Verificado que **ninguna contiene filas de los registros excluidos**, así que son
correctas para el set vigente aunque no estén refrescadas.

## Cobertura verificada
Los 129 T-IDs del master tienen fila en `Toxin_unique.csv` o en `Toxin_unique_not_Cav.csv`.
Ninguno queda huérfano y no hay solapamiento entre el master y el archivo de excluidos.

## Nota sobre el nombre del .xlsx
El prefijo es `YY-MM-DD_` (no `YYYY-MM-DD_`) a propósito: los notebooks
`notebooks/project_overview/*.ipynb` localizan el master con el glob
`??-??-??_Cav_toxins_master.xlsx` y toman el de fecha más alta. Con el prefijo de 4 dígitos no lo
encontrarían y reventarían con `IndexError`.

**El xlsx es una exportación, no la fuente de verdad.** Si editas en Excel, los cambios no vuelven
solos al CSV.
