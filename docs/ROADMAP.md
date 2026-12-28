# SzalvétaTár — Architektúra és Fejlesztési Ütemterv

A **SzalvétaTár** egy magyar nyelvű szalvéta-szkennelő és katalogizáló rendszer. A célja, hogy egy felső kamerás állványról érkező képekből automatikusan detektálja, kiegyenesítse, kivágja és lemérje a szétterített szalvétákat, segítse a besorolásukat (méret, alapanyag, mátrix, téma, doboz), és egy bármely eszközről elérhető webes katalógusban tárolja őket az OpenMediaVault (OMV) NAS-on.

---

## 1. Rendszerarchitektúra

Mivel az OpenMediaVault NAS egy másik szobában van és alacsonyabb erőforrású, a NAS **egyetlen könnyű Docker-konténert** futtat, míg a számítógépes látás (CV) és a későbbi AI-osztályozás a kamerához csatlakoztatott gépen (jelenleg laptopon, később akár Raspberry Pi 4/5 vagy N100 mini-PC) fut.

```text
  [Telefon / Tablet / Laptop / PC — Magyar Web UI]
                        │  Egyetlen cím: http://<nas-ip>:8000
                        ▼
┌──────────────────────────────────────────────────────────────┐
│  OpenMediaVault NAS — 1 könnyű Docker konténer               │
│  (~100–150 MB RAM, alacsony CPU-igény)                       │
│  • FastAPI Core API + előre fordított statikus Web Frontend  │
│    (React + Vite + TypeScript)                               │
│  • SQLite (WAL mód + FTS5 teljes szöveges keresés)           │
│  • Képtárolás (relatív útvonalak: cropped/, raw/, thumbnails/)│
│  • Proxy a Camera Agent felé (élőkép + szkennelés)           │
└───────────────────────┬──────────────────────────────────────┘
                        │ LAN (HTTP)
                        ▼
┌──────────────────────────────────────────────────────────────┐
│  Camera Agent (hordozható Python + FastAPI + OpenCV)         │
│  Most a laptopon fut → később Pi 4/5 vagy mini-PC            │
│  • USB kamera (1600×1200 preview, 3264×2448 fotó)            │
│  • MJPEG élőkép + élő vágás (live-crop) stream               │
│  • ChArUco kalibráció + üres filc referencia                 │
│  • Szalvéta-detektálás, kiegyenesítés, vágás, mm mérés       │
│  • (7. fázis) Helyi magyar címke- és szimmetriajavaslat      │
└──────────────────────────────────────────────────────────────┘
```

### Miért ez az elosztás?
- **Nincs külön adatbázis- és Node.js konténer** a NAS-on: az SQLite helyben fut az OMV köteten (nem SMB-n), nincs zárolási sérülésveszély.
- **Egyetlen URL és nincs CORS-probléma**: telefonról/tabletről mindig ugyanaz a cím érhető el, még akkor is, ha a szkenner ki van kapcsolva.
- **Alacsony hálózati terhelés**: csak a kész kivágott és opcionális nyers kép kerül fel a NAS-ra.
- **Hardver-független**: ugyanaz a Camera Agent később változtatás nélkül átköltöztethető egy állványra szerelt mini-PC-re vagy Raspberry Pi-re.

---

## 2. Fizikai kalibrációs és szkennelési munkafolyamat

A szalvéták enyhén áttetszőek, ezért a ChArUco tábla csak a kalibráció idejére van az állványon, utána lekerül, és a **fekete filc lap** marad a háttér.

### ChArUco tábla paraméterei
- **Rács**: `10 × 10` négyzet (`450 × 450 mm` aktív rács)
- **Négyzetméret**: `45.0 mm`
- **Marker méret**: `32.4 mm`
- **Szótár**: `DICT_5X5_100`
- **Mintázat**: `ChArUco v2` (`legacyPattern` automatikusan felismerve a legtöbb detektált sarok alapján)

### Munkafolyamat (munkamenet elején és igény szerint közben)
1. **ChArUco kalibráció**: A tábláról készült képből `cv2.aruco.CharucoDetector` meghatározza a pontos `image px → board mm` homográfia mátrixot (és opcionálisan lencsetorzítás-korrekciót több döntött képből).
2. **Tábla eltávolítása + üres fekete filc referencia**: A rendszer rektifikálja az üres fekete filcről készült képet a `[-35..485] mm` (`520 × 520 mm`) kanonikus vászonra, és megkeresi magát a filc munkaterületet (`mat_roi_mm`), kizárva a padlót, szőnyeget és fát.
3. **Szétterített szalvéták szkennelése**: Minden szalvétás kép ugyanabba a kanonikus mm-vászonba kerül. A háttérbecslés automatikus expozíció-kompenzált (az üres sötét filcet a kamera világosabbra exponálja, mint a fehér szalvétás képet), CIE Lab szín- és fényességkülönbség + opcionális gain-normalizált referenciakivonás alapján.
4. **Kivágás, kiegyenesítés, alak- és méretmeghatározás**: A legnagyobb érvényes kontúrra `minAreaRect` / négypontos illesztés történik, perspektíva-korrigált vágás készül `5 px/mm` felbontással (előnézet: `2 px/mm`), a mért kiterített méretből pedig az összehajtott méret (`÷ 2`).

---

## 3. Válogatási és tárolási taxonómia (magyar)

### Alapszabályok
- **Összehajtott méret**: A szalvéták szétterítve (`szét van hajtva`) vannak fotózva, a katalógusban tárolt méret viszont az **összehajtott méret (cm)** (`folded = unfolded / 2` normál 4-paneles szalvétáknál).
- **Orientáció / doboz**: Orientált mintáknál és hosszúkás méreteknél a nagyobb oldal alapján történik a dobozválasztás. Nem standard méret esetén a **következő nagyobb** dobozba kerül. A `18`-as doboz valójában **17.5 cm**-es.
- **Figurás kivétel**: Figurás (`SF`) szalvétáknál **nincs mátrix kategorizáció**.

### 1. Méret / Forma
| Kategória | Jelölés / Szabály |
|---|---|
| `13` | négyzet, max. ~13.0 cm összehajtva |
| `15` | négyzet, max. ~15.0 cm összehajtva |
| `18` | négyzet, max. ~17.5 cm összehajtva |
| `21` | négyzet, max. ~21.0 cm összehajtva |
| `23` | négyzet, max. ~23.0 cm összehajtva |
| `extra nagy` | 23 cm feletti négyzet |
| `mini` | nagyon kicsi szalvéta (≤ ~10.5 cm) |
| `fagyis` | kis téglalap (oldalarány > 1.15, kb. ≤ 13.5 × 10.5 cm) |
| `kis hosszú` (`KH`) | téglalap, max. `11 × 19 cm` |
| `nagy hosszú` (`H`) | nagyobb téglalap, max. `13.5 × 22 cm` (ennél nagyobb/szélesebb téglalap a hosszabb oldal szerinti négyzet dobozba kerül) |
| `kerek` (`K`) | kerek vagy közel kerek forma |
| `figurás` (`SF`) | nem fix forma (pl. citrom); nincs mátrix |

### 2. Alapanyag
- `R` — régi
- `N` — normál
- `T` — tissou

*(Kezdetben kézzel/szemmel választott; 7. fázisban opcionálisan CV/ML javaslat.)*

### 3. Mátrix (figurás szalvétáknál nem használt)

**3a. Mintás oldal / Szimmetria:**
- `4E` — 4 egyforma (eltolás, forgatás vagy tükrözés lehet)
- `4K` — 4 különböző (minden oldalon más minta)
- `4F` — 4 folytonos (összefüggő kép, nincs szimmetria)
- `3+1` — 3 oldalon egyforma, 1 oldalon más minta
- `2+2Á` — 2+2 átlós
- `2+2Sz` — 2+2 szomszédos
- `2+1+1` — 2 egyforma + 2 különböző
- `1 o.` — csak 1 oldalon van minta
- `2 o. átlós` — 2 oldalon van minta egymással szemben
- `2 o. szomszédos` — 2 oldalon van minta egymás mellett
- `3 o.` — 3 oldalon van minta
- `egyszínű` — nincs minta

**3b. Szél / Sarok / Teljes (belső):**
- `VVT` — van széle, van sarka, teljes mintás
- `VNT` — van széle, nincs sarka, teljes mintás
- `NVT` — nincs széle, van sarka, teljes mintás
- `NNT` — nincs széle, nincs sarka, teljes mintás
- `VVÆ` — van széle, van sarka, semmi belső
- `VNÆ` — van széle, nincs sarka, semmi belső
- `NVÆ` — nincs széle, van sarka, semmi belső
- `NNÆ` — nincs széle, nincs sarka, semmi belső (alias: `egyszínű`)

*(Bevitelkor a `S` is elfogadott az `Æ` / „semmi” helyett, pl. `NVS` = `NVÆ`, `VVS` = `VVÆ`.)*

### 4. Téma (magyar címkék)
Excel alapján előre feltöltendő alaptémák (bővíthető altémákkal és színekkel):

`Állat`, `Csíkos`, `Csillag`, `Egyéb`, `Egyszínű`, `Élelmiszer`, `Esküvő`, `Faerezet`, `Fonott`, `Geometriai`, `Gyümölcs`, `Halloween`, `Ház`, `Húsvét`, `Írás`, `Jármű`, `Játék`, `Karácsony`, `Kockás`, `Levél`, `Márvány`, `Mese`, `Népi`, `Nosztalgia`, `Pöttyös`, `Reklám`, `Ruha`, `Sport`, `Szív`, `Terítés`, `Textil`, `Újév`, `Virág`, `Zene`, `Zöldség`.

### 5. Fizikai tárolás / Doboznyilvántartás
- **Dobozkódok**: `001`–`300`
- **Polc-koordináták**: oldal (`Bal oldali polc` / `Jobb oldali polc`), sor (`1–6`), mélység (`első` / `hátsó`).
- **Automatikus dobozjavaslat**: szkennelés után a `(méret, alapanyag, mátrix, téma)` kombináció alapján a rendszer javasolja, melyik dobozba tartozik a szalvéta.
- **Kivétel / áthelyezés követése**: naplózható és frissíthető, ha egy szalvéta kikerül a dobozból vagy másik dobozba kerül.
- **Excel import**: a 3. fázis részeként a meglévő `Elhelyezés, dobozszámok` és `Dobozkódok és tartalmuk` munkalapokból beolvasható a doboz-struktúra és a kiinduló téma-szótár.

---

## 4. 7 fázisú fejlesztési terv

| Fázis | Állapot | Hatókör | Fő eredmény |
|---|---|---|---|
| **1. fázis — ChArUco kalibráció és Vision alap** | **Kész** | Magyar taxonómia (`models/taxonomy.py`), `CharucoBoardSpec` / `SessionCalibration` (`models/vision.py`), ChArUco kalibráció, üres fekete filc ROI detektálás, expozíció-kompenzált szegmentálás, kiegyenesítés, vágás, alak- és méretbesorolás (`vision/`), CLI teszteszköz, unit tesztek | Tesztelt Python pipeline valós referenciafotókon is (karácsonyi négyzet + figurás citrom szalvéta) |
| **2. fázis — Camera Agent szolgáltatás** | **Kész** | `CameraService` + `vision/` becsomagolása FastAPI szolgáltatásba (`szalvetatar.agent`) háttér kamera-szállal | `/stream` (MJPEG), `/calibrate` (ChArUco), `/reference` (üres filc), `/capture` (8 MP + vágás + mérés), `/captures/{id}/rotate` |
| **3. fázis — NAS Core Backend, dobozkezelés és OMV Docker** | **Kész** | FastAPI core (`szalvetatar.server`) + SQLite (WAL + FTS5) + média tároló (`cropped/`, `raw/`, `mat/`, `thumbnails/`) + doboz/polc tárolási logika & áthelyezés-követés + Excel importer + `Dockerfile` & `docker-compose.yml` | Egykonténeres OMV NAS backend teljes CRUD, magyar keresés, dobozjavaslat, újravágás, ZIP/backup export támogatással |
| **4. fázis — Magyar Web UI: Szkennelés és Mentés** | **Kész** | Mobil- és asztali-barát minimalista React frontend: **Szkennelés** fül (élőkép → `view=mat`, *Kalibrálás*, *Referenciakép*, *Fénykép készítése*, 90° forgatás, húzható 4 sarok finomítás sötétített maszkkal, gombos méret/anyag/mátrix + 3 checkbox, kereshető címkék gyorsgombokkal, dobozjavaslatok) | Végigvihető szkennelési folyamat telefonról, tabletről vagy laptopról közvetlenül a NAS-ra |
| **5. fázis — Magyar Web UI: Katalógus, Dobozok és Export** | **Kész** | **Katalógus** és **Dobozok** fül (bélyegkép-rács, azonnali magyar keresés, multi-címke ÉS/VAGY, méret/anyag/doboz/állapot szűrők, részletes nézet & újravágás, kivétel/áthelyezés napló, ZIP export, teljes mentés, Excel import) | Mindennapi használatra kész webes szalvéta-archívum |
| **6. fázis — Prémium: Élő vágás (Live-Crop)** | **Kész** | Lekicsinyített aszinkron detektálás az előnézeti képkockákon + EMA saroksimítás + stabilitás-jelző | Váltható **Élő keret** / **Élő vágás** / **Nyers filc** mód élő cm kijelzéssel a böngészőben |
| **7. fázis — Prémium: Automatikus osztályozás** | **Kész** | Domináns magyar színfelismerő + 4-negyedes D4 szimmetria/mátrix (`4E`, `2+2Á`, `3+1` stb.) és szél/sarok (`VVT`..`NNÆ`) detektor + mintázat/téma javaslatok + opcionális helyi SigLIP ONNX backend + SQLite vizuális k-NN tanulás (`R`/`N`/`T` és címke finomítás) | Egykattintásos és előre kitöltött magyar címke-, mátrix- és dobozjavaslatok szkennelés közben, részletnézetben és tömegesen |
