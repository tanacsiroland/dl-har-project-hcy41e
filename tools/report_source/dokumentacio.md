---
title: "Emberi tevékenységek felismerése okostelefon-szenzorjelekből kis méretű 1D konvolúciós hálóval"
subtitle: "Mély gépi tanulás (NSXMG1HMLF), projektmunka"
author: "Tanácsi Roland (Neptun-kód: HCY41E)"
lang: hu-HU
---

::: {custom-style="Author"}
Óbudai Egyetem, Neumann János Informatikai Kar
:::

::: {custom-style="Author"}
2026/27. tanév, 1. félév, Adattudomány MSc, levelező tagozat
:::

::: {custom-style="Author"}
2026\. december 5.
:::

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Összefoglaló

A projekt azt vizsgálta, hogy egy kis méretű, nulláról tanított egydimenziós konvolúciós neurális háló (1D-CNN) pontosabban ismeri-e fel a mindennapi emberi tevékenységeket nyers okostelefon-szenzorjelekből, mint két klasszikus gépi tanulási eljárás (logisztikus regresszió és Random Forest). Az összehasonlítás az UCI HAR adatkészlet gyorsulásmérő- és giroszkópjelein alapult, amely 30 önkéntestől származó 10 299 jelablakot foglal magában hat tevékenységi osztályra bontva. A felosztás szigorúan személyek szerint történt, így a tesztalanyok egyetlen ablaka sem jelent meg a tanításban vagy a modellválasztásban, a végleges tesztkiértékelés pedig a modellek lezárása után egyszer futott le.

A hangolt 1D-CNN a kilenc látatlan tesztalanyon 0,928 makro-F1 értéket és 92,7%-os pontosságot ért el, szemben a logisztikus regresszió 0,902-es és a Random Forest 0,843-as makro-F1 eredményével. A háló előnye mindkét klasszikus modellel szemben statisztikailag szignifikáns a párosított McNemar-próba alapján. Osztályonkénti bontásban a neurális háló különösen a mozgással járó tevékenységeknél (séta, lépcsőzés) múlja felül a klasszikus módszereket, az ülés és az állás szétválasztásában viszont a logisztikus regresszió bizonyult erősebbnek. Egy elhagyásos csatornavizsgálat továbbá megmutatta, hogy a gravitációt tartalmazó teljes gyorsulásjel nélkül a fekvés felismerése 1,000-ról 0,866-ra romlik.

# 1. Szakirodalmi áttekintés

Az emberi tevékenységek felismerése (Human Activity Recognition, HAR) viselhető vagy kézben hordott szenzorok idősoraiból következteti ki a felhasználó aktuális mozgásformáját, például a sétát, lépcsőzést, ülést, állást vagy fekvést. Az alkalmazások az egészségügyi állapotkövetéstől a fitneszmérésig terjednek, és mivel a modern okostelefonok beépített háromtengelyű gyorsulásmérővel és giroszkóppal rendelkeznek, külön célhardver nélkül is megfelelő mérőplatformot adnak.

A korai okostelefonos HAR-megoldások két jól elkülönülő szakaszból álltak: a nyers szenzorjeleket rövid csúszóablakokra bontották, minden ablakból kézzel megtervezett idő- és frekvenciatartományú jellemzőket (átlagot, szórást, energiát, entrópiát, FFT-sávokat) számoltak, majd ezekre klasszikus osztályozót illesztettek. Anguita és munkatársai [1] például alacsony számítási igényű, mobiltelefonra optimalizált többosztályos Support Vector Machine (SVM) modellt mutattak be, majd közreadták a jelen munkában használt UCI HAR referencia-adatkészletet is 561 előre kiszámított jellemzővel [2]. Bár az ilyen kétlépcsős rendszerek gyorsak és átláthatók, teljesítményük erősen kötődik a kézi jellemzőkészlet minőségéhez, miközben az ablakonkénti összegző statisztikák elveszítik a mozgásciklusok finom időbeli lefutását és fázisszerkezetét.

A mélytanulás alapjaira épülő egydimenziós konvolúciós hálók [3], [4] ezt a korlátot küszöbölik ki azáltal, hogy közvetlenül a többcsatornás nyers idősorokon alkalmaznak eltolásinvariáns szűrőket. Ronao és Cho [5] okostelefonos gyorsulás- és giroszkópjeleken igazolták, hogy a nyers idősorokon tanított 1D-CNN hierarchikus lokális mintázatokat tanul, és pontosságban meghaladja a kézzel tervezett jellemzőkre támaszkodó modelleket. Ignatov [6] ezt a megközelítést valós idejű mobil futtatásra egyszerűsítette: megmutatta, hogy már sekélyebb 1D-CNN architektúra is képes hatékonyan kinyerni a lokális mozgásmotívumokat, különösen akkor, ha a konvolúciós reprezentáció mellé egyszerű globális eloszlási statisztikák is társulnak.

A szakirodalmi eredmények értékelését két módszertani szempont is meghatározza. Az első a szegmentált időablakok szétválasztásának módja: mivel a szabványos 50%-os átfedés miatt két szomszédos ablak tartalmának fele azonos, véletlenszerű ablakfelosztáskor ugyanannak a vizsgálati személynek szinte megegyező mintái kerülnek a tanító- és a teszthalmazba, ami indokolatlanul feljavítja a mért pontosságot. Megbízható általánosítási kép ezért kizárólag személyek szerint diszjunkt felosztással kapható. A második szempont a gravitációs komponens megőrzése: míg a gyorsulásjel alacsony frekvenciás gravitációs részének kiszűrése kiemeli a dinamikus mozgást, egyben eltünteti a telefon statikus térbeli dőlését, ami az ülés, az állás és a fekvés szétválasztásához nélkülözhetetlen.

# 2. Problémafelvetés

## 2.1. A feladat

A bemenet egy derékra erősített okostelefonból származó, 50 Hz-en mintavételezett, 2,56 másodperces időablak, amely 9 csatornát és csatornánként 128 mintát foglal magában (9 × 128-as mátrix). Ehhez a hat tevékenységi osztály egyikét kell hozzárendelni: séta, lépcsőn fel, lépcsőn le, ülés, állás vagy fekvés. Mivel az alkalmazás új felhasználókon futna, a modellnek olyan személyek adatain kell jól teljesítenie, akiktől a tanítás és a modellválasztás során egyetlen ablak sem állt rendelkezésre. Műszaki megkötésként a neurális hálózatnak 100 000 paraméter alatt kell maradnia külső előtanított súlyok nélkül, hogy összevetése a klasszikus módszerekkel tisztán az architektúra és a nyers jelreprezentáció hatását mérje.

## 2.2. Kutatási kérdés és hipotézisek

Kutatási kérdés: szigorúan személyek szerinti felosztás mellett elér-e magasabb makro-F1 értéket látatlan tesztalanyokon egy nulláról tanított, kis méretű 1D-CNN a nyers jeleken, mint az ugyanazon 9 csatorna ablakstatisztikáira illesztett klasszikus modellek, és mely tevékenységeknél vagy alanyoknál jelennek meg a fennmaradó hibák?

- H1: A temporális konvolúciók megragadják a lépésritmust és a csatornák közötti időbeli fázisviszonyokat, amelyek az ablakstatisztikákban elvesznek, ezért az 1D-CNN magasabb makro-F1 értéket ér el új személyeken, elsősorban a dinamikus mozgásoknál. A nullhipotézis szerint a globális statisztikákhoz képest nincs érdemi különbség.
- H2: Ha a bemenetből kimarad a gravitációt is tartalmazó teljes gyorsulásjel, és csak a testgyorsulás és a szögsebesség marad meg, a nyugalmi testhelyzetek felismerése számottevően romlik.

## 2.3. Mérőszámok

A modellválasztás elsődleges mérőszáma a makro-F1, vagyis a hat osztály F1-értékének (a precizitás és a felidézés harmonikus közepének) súlyozatlan átlaga, amely minden tevékenységet egyforma súllyal vesz figyelembe a tanítóhalmaz enyhe osztály-kiegyensúlyozatlansága mellett is (a legritkább és leggyakoribb osztály aránya 986 / 1407 = 0,70). Az összehasonlítást az összpontosság, az osztályonkénti F1-értékek, a tévesztési mátrixok és a személyenkénti makro-F1 eloszlás egészíti ki.

# 3. Az adatkészlet

## 3.1. Forrás és előfeldolgozás

Az UCI HAR adatkészlet [2] 30 önkéntes (19–48 év) méréseiből áll, akik derékra rögzített Samsung Galaxy S II készülékkel hajtották végre a hat tevékenységet. Az 50 Hz-es gyorsulásmérő- és giroszkópjeleken a szerzők mediánszűrést és 20 Hz-es aluláteresztő Butterworth-szűrést alkalmaztak, majd 0,3 Hz-es aluláteresztő szűrővel választották ketté a gyorsulást gravitációs és testmozgásból eredő összetevőre. A jeleket végül 2,56 másodperces, 50%-ban átfedő ablakokra vágták. Az adatkészlethez mellékelt 561 előre kiszámított jellemző nem került felhasználásra; valamennyi modell alapja az *Inertial Signals* könyvtár 9 nyers csatornája (1. táblázat).

Table: 1. táblázat. A 9 bemeneti csatorna.

| Csatorna neve a fájlokban | Magyar elnevezés | Tartalom | Mértékegység |
|---|---|---|---|
| total_acc_x/y/z | teljes gyorsulás | gyorsulás a gravitációval együtt | g |
| body_acc_x/y/z | testgyorsulás | gyorsulás a gravitáció nélkül | g |
| body_gyro_x/y/z | szögsebesség | a giroszkóp jele | rad/s |

## 3.2. Az adatok ellenőrzése

A `src/phases/inspect_data.py` szkript valamennyi nyers fájlt beolvasott és ellenőrzött: hiányzó (NaN) vagy végtelen (Inf) érték nem fordul elő, ahogyan két pontosan megegyező ablak sem található sem halmazon belül, sem a két halmaz között. A hivatalos tanítórész 21 személy 7 352 ablakát, a tesztrész 9 másik személy 2 947 ablakát tartalmazza, személyenként 281–409 mintával (2. táblázat).

Table: 2. táblázat. Az ablakok száma tevékenységenként.

| Tevékenység (eredeti címke) | Tanítórész | Tesztrész |
|---|---:|---:|
| Séta (WALKING) | 1 226 (16,7%) | 496 (16,8%) |
| Lépcsőn fel (WALKING_UPSTAIRS) | 1 073 (14,6%) | 471 (16,0%) |
| Lépcsőn le (WALKING_DOWNSTAIRS) | 986 (13,4%) | 420 (14,3%) |
| Ülés (SITTING) | 1 286 (17,5%) | 491 (16,7%) |
| Állás (STANDING) | 1 374 (18,7%) | 532 (18,1%) |
| Fekvés (LAYING) | 1 407 (19,1%) | 537 (18,2%) |
| Összesen | 7 352 | 2 947 |

A kilenc csatorna értéktartománya markánsan eltér: míg a testgyorsulás szórása 0,11–0,19 g és átlaga közel nulla, a szögsebesség −5,97 és +5,75 rad/s között ingadozik, a teljes gyorsulás x tengelyének átlaga pedig a függőleges gravitációs komponens miatt 0,80 g. Ezért a neurális hálók bemenetét csatornánként standardizálni kellett, szigorúan a tanítóhalmaz átlagára és szórására támaszkodva.

# 4. Módszer

## 4.1. Adatfelosztás

Minden felosztás alapszabálya az volt, hogy ugyanazon vizsgálati személy valamennyi ablaka egyetlen halmazba kerüljön, amit a kód minden lépésben kódszintű ellenőrzéssel (`assert_subject_disjointness`) kényszerít ki. A hivatalos 21 tanulószemélyt a `StratifiedGroupKFold` eljárás (`n_splits=4`, 42-es véletlenmag, 0. fold) két külön csoportra bontotta:

- tanítóhalmaz: 16 személy, 5 563 ablak;
- validációs halmaz: 5 személy (6., 11., 17., 21., 23.), 1 789 ablak.

Mivel öt validációs személy önmagában érzékeny lehet egy-egy alany sajátosságaira, a hiperparaméterek és csatorna-ablációk összevetését 5-szörös személy-alapú keresztvalidáció is megerősítette mind a 21 tanulószemélyen (minden foldban négy részen tanulva és az ötödiken mérve). A 9 tesztszemély (2., 4., 9., 10., 12., 13., 18., 20., 24.) 2 947 ablaka a teljes fejlesztés alatt lezárva maradt. A folyamat öt YAML-vezérelt fázisra tagolódik (3. táblázat): az 1. fázis csak az adatminőséget ellenőrizte, a 2–4. fázis pedig kizárólag a tesztalanyok azonosítólistáját olvasta be a diszjunkció igazolásához.

Table: 3. táblázat. A reprodukálható folyamat lépései.

| Fázis | Szkript | Feladat | Eredményfájl |
|---|---|---|---|
| 1. | `src/phases/inspect_data.py` | adatok ellenőrzése | `dataset_summary.json` |
| 2. | `src/phases/train_baselines.py` | klasszikus modellek | `baselines_results.json` |
| 3. | `src/phases/train_cnn.py` | alap 1D-CNN | `cnn_baseline_results.json` |
| 4. | `src/phases/tune_cnn.py` | hangolás, elhagyásos vizsgálat | `tuning_results.json` |
| 5. | `src/phases/eval_test.py` | egyszeri tesztkiértékelés | `final_test_results.json` |

## 4.2. Klasszikus modellek

A klasszikus modellek bemenete mind a 9 csatornából ablakonként függetlenül számított 8 időtartományú statisztikából állt: átlag, szórás, minimum, maximum, medián, interkvartilis terjedelem, négyzetes középérték és a szomszédos minták különbségének átlagos abszolút értéke (utóbbi a jel gyorsaságát közelíti). Az így kapott 72 jellemző egyik sem használ fel másik ablakból származó információt.

- Logisztikus regresszió: `StandardScaler` előfeldolgozással (kizárólag a tanítóhalmazon illesztve), legfeljebb 2 000 iterációval; a regularizációs paraméter (*C* ∈ {0,05; 0,1; 1; 10}) a validációs makro-F1 alapján került kiválasztásra.
- Random Forest (véletlen erdő): 300 döntési fa; a maximális mélység (korlátlan, 16, 12) és a levelek minimális mintaszáma (1 vagy 2) szintén a validációs makro-F1 alapján dőlt el.

## 4.3. Az 1D-CNN architektúrák

A neurális hálók három temporális konvolúciós blokkra épülnek: minden blokkban egydimenziós konvolúció, batch-normalizálás és ReLU aktiváció szerepel. Az első két blokk után `MaxPool1d(2)` réteg felezi az idődimenziót, a harmadik blokkot pedig globális időbeli átlagolás (`AdaptiveAvgPool1d`) követi, amely minden csatornához egyetlen skalárértéket rendel. Ez a lépés megőrzi a gravitációs komponensből adódó állandó szintelőtolódást, miközben alacsonyan tartja a paraméterszámot. A kimeneti fejben dropout regularizáció és egy lineáris osztályozó réteg állítja elő a hat osztályhoz tartozó logitokat (4. táblázat).

Table: 4. táblázat. A hangolt 1D-CNN felépítése egy 9 × 128-as ablakra.

| Réteg | Kimenet alakja | Paraméterek |
|---|---|---:|
| Bemenet | 9 × 128 | 0 |
| Konvolúció (48 szűrő, 9 hosszú), batch-normalizálás, ReLU, max-pooling | 48 × 64 | 3 984 |
| Konvolúció (96 szűrő, 5 hosszú), batch-normalizálás, ReLU, max-pooling | 96 × 32 | 23 232 |
| Konvolúció (160 szűrő, 3 hosszú), batch-normalizálás, ReLU | 160 × 32 | 46 400 |
| Globális időbeli átlagolás, dropout (0,35) | 160 | 0 |
| Lineáris kimeneti réteg | 6 | 966 |
| Összesen | | 74 582 |

Az összehasonlításban két további architektúra szerepelt. A kiinduló alap 1D-CNN azonos blokkszerkezettel, de szűkebb csatornaszámmal (32, 64, 128) és rövidebb kernelekkel (7, 5, 3) készült, ami 38 054 tanítható paramétert jelent. A hangolt háló 9 minta hosszú első szűrője ezzel szemben egyszerre 0,18 másodperces időablakot fog át. A kísérletekben emellett egy reziduális változat (`CompactResCNN1D`, 126 278 paraméter) is szerepelt, amelyben minden blokk két konvolúciós réteget és 1×1-es átkötést tartalmaz.

## 4.4. Tanítási protokoll és környezet

Valamennyi háló nulláról indult AdamW optimalizálóval, keresztentrópia-veszteséggel és 64 ablakos kötegekkel, miközben a tanulási ráta koszinusz-ütemezés szerint csökkent 10^−5^-ig. Minden epoch végén a validációs makro-F1 alapján mentődtek a legjobb súlyok, és 15 javulás nélküli epoch után korai leállítás lépett életbe. Az alap 1D-CNN legfeljebb 60 epochig futott (*lr* = 10^−3^, súlycsökkentés 10^−4^, *dropout* = 0,3), míg a hangolt konfiguráció (*lr* = 8 · 10^−4^, súlycsökkentés 5 · 10^−4^, *dropout* = 0,35, max. 50 epoch) 0,05-ös címkesimítást (*label smoothing*) alkalmazott, amelynél a célosztály értéke 1 helyett kb. 0,9583, a többi öt osztályé pedig kb. 0,0083 a túlzott magabiztosság mérséklésére.

A futtatásoknál a véletlenmagok rögzítettek voltak és a cuDNN determinisztikus módban működött, bár GPU-s futtatásnál ez nem szavatol bitre azonos eredményt. A számítások Windows 11 alatt, Intel Core Ultra 9 285K processzoron és NVIDIA GeForce RTX 5090 videokártyán zajlottak (Python 3.11.9, PyTorch 2.11.0 CUDA 12.8, scikit-learn 1.9.1, NumPy 2.4.6).

# 5. Kísérletek és hangolás

## 5.1. Klasszikus modellek

A két klasszikus baseline validációs és keresztvalidációs eredményeit az 5. táblázat foglalja össze. Összesített makro-F1-ben a logisztikus regresszió (0,897) és a Random Forest (0,891) közel azonos szinten áll az öt validációs személyen, hibaprofiljuk azonban élesen eltér.

Table: 5. táblázat. A klasszikus modellek eredményei (72 jellemző).

| Modell | Választott beállítás | Tanító makro-F1 | Validációs makro-F1 | Validációs pontosság | Keresztvalidáció makro-F1 |
|---|---|---:|---:|---:|---:|
| Logisztikus regresszió | C = 10 | 0,972 | 0,897 | 0,899 | 0,894 ± 0,029 |
| Random Forest | korlát nélküli mélység | 1,000 | 0,891 | 0,898 | 0,877 ± 0,041 |

A logisztikus regresszió a dinamikus mozgásokat jól elkülönítette (séta F1: 0,94), viszont 325 ülés osztályú ablakból 104-et állásnak sorolt be, ami az ülés F1-ét 0,80-ra, a 6. alany makro-F1-ét pedig 0,78-ra húzta le. Ezzel szemben a Random Forest hibátlanul megtanulta a tanítóhalmazt (1,000), az ülés és az állás között jobban döntött (0,92 és 0,93), de a lépcsőn felfelé haladásnál visszaesett (0,78), a 21. vizsgálati személyen pedig mindössze 0,60 makro-F1-et ért el. A fák szempontjából a teljes gyorsulás x tengelyének mediánja, négyzetes középértéke és maximuma számított a legtöbbet, ami a készülék dőlésszögének meghatározó szerepére utal.

## 5.2. Az alap 1D-CNN

Az alap 1D-CNN tanítása 27,8 másodperc alatt futott le, és már a 4. epochban elérte a legjobb validációs makro-F1 értéket (0,952; pontosság: 0,947), mielőtt a 19. epoch után korai leállítással megállt. Ez 0,055 pontos javulás a logisztikus regresszióhoz és 0,061 pontos javulás a Random Foresthez képest ugyanazon az öt validációs alanyon, ráadásul a háló mind az öt személyen külön-külön is megelőzte mindkét klasszikus modellt. A 94 validációs tévesztésből 89 az ülés és az állás felcseréléséből adódott. Az 1. ábra azt is mutatja, hogy a 4. epoch után a tanítási görbe tovább javul, miközben a validációs veszteség és makro-F1 ingadozni kezd, jelezve a tanulószemélyekhez való korai illeszkedést.

![1. ábra. Az alap 1D-CNN vesztesége és makro-F1 értéke epochonként. A szaggatott vonal a legjobb (4.) epochot jelöli.](figures/cnn_baseline_curves.png){width=88%}

## 5.3. Hiperparaméter-hangolás

A túltanulási tendencia és a szűk receptív mező kezelésére nyolc előre rögzített konfiguráció futott le a validációs halmazon, majd az alapmodell mellett a két legerősebb validációs jelölt és a reziduális architektúra 5-szörös személy-alapú keresztvalidáción is szerepelt (6. táblázat, 2. ábra). Mivel egyetlen öt alanyból álló validációs halmaz nagy ingadozást hordozhat, a végső győztes kiválasztásáról a keresztvalidációs átlag döntött.

Table: 6. táblázat. A kipróbált beállítások. Az alap háló kivételével mindegyik 0,05-ös címkesimítást és erősebb súlycsökkentést (5 · 10^−4^ vagy 10^−3^) használt (részletek: `configs/cnn_tuning.yaml`).

| Beállítás | Változtatás az alap hálóhoz képest | Paraméter | Legjobb epoch | Validációs makro-F1 | Keresztvalidáció makro-F1 |
|---|---|---:|---:|---:|---:|
| Alap 1D-CNN | nincs | 38 054 | 4 | 0,952 | 0,946 ± 0,036 |
| Erősebb regularizáció | dropout 0,4, súlycsökkentés 10^−3^, *lr* = 8 · 10^−4^ | 38 054 | 4 | 0,949 | nem futott |
| Adatbővítés | zaj és amplitúdó-skálázás tanításkor | 38 054 | 39 | 0,948 | nem futott |
| Kétrétegű kimenet | 64 neuronos köztes réteg | 45 926 | 4 | 0,951 | nem futott |
| Kisebb tanulási ráta | *lr* = 5 · 10^−4^, dropout 0,35 | 38 054 | 4 | 0,947 | nem futott |
| Reziduális CNN | reziduális blokkok | 126 278 | 15 | 0,959 | 0,948 ± 0,031 |
| Reziduális CNN + adatbővítés | reziduális blokkok, zaj és skálázás | 126 278 | 5 | 0,959 | 0,949 ± 0,033 |
| Hangolt 1D-CNN | 48, 96 és 160 szűrő, az első 9 hosszú | 74 582 | 17 | 0,973 | 0,956 ± 0,033 |

![2. ábra. A modellek makro-F1 értéke a validációs halmazon és az 5-szörös keresztvalidációban. A hibasáv a részek közötti szórás.](figures/model_comparison.png){width=88%}

A legmagasabb keresztvalidációs átlagot (0,956 ± 0,033) a szélesebb csatornákat és 9 lépéses kezdő szűrőt alkalmazó hangolt 1D-CNN érte el, megelőzve a közel kétszer akkora reziduális változatokat is. Ugyanakkor a négy keresztvalidált neurális modell közötti 0,946–0,956-os különbség kisebb a foldok közötti ~0,03-as szórásnál, a hangolt háló három különböző véletlenmaggal mért validációs eredménye pedig 0,973, 0,948 és 0,948 lett (átlag: 0,956 ± 0,012). A 0,973-as egyszeri csúcsérték tehát részben az inicializációnak köszönhető, és a címkesimítás miatt a veszteség elméleti alsó korlátja is kb. 0,24-re tolódik fel, így a nyers veszteségértékek nem vethetők össze közvetlenül az alapmodelléivel.

## 5.4. Elhagyásos vizsgálat a csatornákra

A H2 hipotézis ellenőrzésére a hangolt 1D-CNN három különböző csatornakészlettel futott le az 5-szörös keresztvalidációban (7. táblázat, 3. ábra), ahol az osztályonkénti F1 értékek az öt fold halmozott, testen kívüli előrejelzéseiből számolódtak.

Table: 7. táblázat. Az elhagyásos vizsgálat eredményei (5-szörös keresztvalidáció).

| Bemenet | Csatornák | Makro-F1 | Ülés F1 | Állás F1 | Fekvés F1 |
|---|---:|---:|---:|---:|---:|
| Mind a 9 csatorna | 9 | 0,956 ± 0,033 | 0,886 | 0,897 | 1,000 |
| Testgyorsulás + szögsebesség (gravitáció nélkül) | 6 | 0,925 ± 0,024 | 0,845 | 0,887 | 0,866 |
| Teljes gyorsulás + szögsebesség | 6 | 0,949 ± 0,040 | 0,870 | 0,890 | 1,000 |

![3. ábra. A makro-F1 és a nyugalmi testhelyzetek F1 értéke a három bemenettel.](figures/channel_ablation.png){width=88%}

A teljes gyorsulás elhagyásakor a fekvés F1-értéke 1,000-ról 0,866-ra, az összesített makro-F1 pedig 0,031-gyel esik vissza, ami közvetlenül igazolja a H2 hipotézist. Érdekes ellenpontként a szűrt testgyorsulás elhagyása (pusztán a teljes gyorsulás és a giroszkóp használata) alig csökkenti az eredményt (0,949 makro-F1 és 1,000 fekvés F1), vagyis a 1D-CNN önállóan is képes a nyers gyorsulásból kivonni a dinamikus mozgáskomponenst, amíg a gravitációs irány rendelkezésre áll.

# 6. Végső kiértékelés a teszthalmazon

## 6.1. Eredmények

A fejlesztés lezárása után a négy végleges modell egyszer futott le a kilenc látatlan tesztszemély 2 947 ablakán (`src/phases/eval_test.py`). A klasszikus modellek a 2. fázisban rögzített beállításokkal illeszkedtek újra a 16 tanulószemélyre, míg a neurális hálók a mentett validációs súlyokat és a tanulóhalmazon ellenőrzött standardizálási paramétereket használták (8. táblázat).

Table: 8. táblázat. Eredmények a teszthalmazon (9 személy, 2 947 ablak).

| Modell | Validációs makro-F1 | Teszt makro-F1 | Teszt pontosság | Hibás ablakok | Személyenkénti makro-F1 (átlag ± szórás) | Legrosszabb személy |
|---|---:|---:|---:|---:|---:|---:|
| Logisztikus regresszió | 0,897 | 0,902 | 90,4% | 284 | 0,896 ± 0,067 | 0,733 |
| Random Forest | 0,891 | 0,843 | 84,6% | 455 | 0,823 ± 0,106 | 0,564 |
| Alap 1D-CNN | 0,952 | 0,926 | 92,5% | 221 | 0,914 ± 0,090 | 0,721 |
| Hangolt 1D-CNN | 0,973 | 0,928 | 92,7% | 215 | 0,916 ± 0,093 | 0,749 |

A páronkénti statisztikai összehasonlítás azokon a tesztablakokon alapuló McNemar-próbával készült, ahol a két összehasonlított modell közül pontosan az egyik adott helyes választ (9. táblázat).

Table: 9. táblázat. McNemar-próbák a 2 947 tesztablakon.

| Összehasonlítás | Csak a hangolt háló helyes | Csak a másik modell helyes | p-érték |
|---|---:|---:|---:|
| Hangolt 1D-CNN és logisztikus regresszió | 174 | 105 | 4,3 · 10^−5^ |
| Hangolt 1D-CNN és Random Forest | 323 | 83 | 1,6 · 10^−34^ |
| Hangolt 1D-CNN és alap 1D-CNN | 29 | 23 | 0,49 |

A hangolt 1D-CNN szignifikánsan megelőzi mind a logisztikus regressziót, mind a Random Forestet. Ezzel szemben a hangolt és az alap 1D-CNN között a hat ablaknyi különbség (215 vs. 221 hiba) statisztikailag nem szignifikáns a látatlan tesztszemélyeken.

## 6.2. Hibaelemzés

A tévesztési mátrixok (4. ábra) és az osztályonkénti F1-értékek (10. táblázat, 5. ábra) éles különbséget rajzolnak ki a mozgásos és a nyugalmi osztályok között. A három járási tevékenységnél a konvolúciós hálók 0,960–0,997 közötti F1-et érnek el, ami 0,06–0,11 ponttal haladja meg a logisztikus regressziót, miközben a hangolt 1D-CNN mind a 496 séta- és mind a 420 lépcsőn lefelé ablakot hibátlanul besorolta. A fekvést az összes modell 0,98 feletti F1-gyel ismeri fel.

![4. ábra. Tévesztési mátrixok a teszthalmazon. A sorok a valódi, az oszlopok a becsült osztályt jelölik, a cellákban az ablakok száma áll.](figures/test_confusion_matrices.png){width=78%}

Table: 10. táblázat. Osztályonkénti F1 a teszthalmazon.

| Tevékenység | Logisztikus regresszió | Random Forest | Alap 1D-CNN | Hangolt 1D-CNN |
|---|---:|---:|---:|---:|
| Séta | 0,889 | 0,761 | 0,978 | 0,997 |
| Lépcsőn fel | 0,899 | 0,759 | 0,964 | 0,960 |
| Lépcsőn le | 0,905 | 0,835 | 0,987 | 0,981 |
| Ülés | 0,853 | 0,835 | 0,797 | 0,795 |
| Állás | 0,886 | 0,867 | 0,832 | 0,841 |
| Fekvés | 0,983 | 1,000 | 1,000 | 0,996 |

![5. ábra. Osztályonkénti teszt F1-értékek a hat tevékenységre bontva.](figures/test_per_class_f1.png){width=88%}

A hangolt 1D-CNN 215 teszthibájának 80,9%-a (174 ablak) kizárólag az ülés és az állás összekeveréséből fakad: 103 ülés osztályú ablakot állásnak, 71 állás osztályú ablakot pedig ülésnek jósolt. Ebben a két nyugalmi osztályban a logisztikus regresszió felülmúlja mindkét neurális hálót (0,853 és 0,886, szemben a 0,795-tel és 0,841-gyel). Mivel mozdulatlan ülésben és állásban a dinamikus mozgásjelek közel nullák, a két testhelyzetet a derékon viselt telefon finom dőlésszög-különbsége választja el; ez az egyedi testtartástól és rögzítési szögtől függő eltolódás a 16 tanulószemélyről nehezebben általánosítható konvolúciós szűrőkkel, mint a globális gyorsulási átlagokra épített lineáris döntési síkkal (ezt a hipotézist külön kísérlet nem ellenőrizte).

Személyenkénti bontásban (6. ábra) kilenc tesztalanyból haton (4., 12., 13., 18., 20., 24.) a hangolt 1D-CNN 0,956 és 1,000 közötti makro-F1-et ér el, és héten megelőzi a logisztikus regressziót. A 2. és a 9. személyen azonban a logisztikus regresszió vezet (0,912 és 0,865 vs. 0,873 és 0,762), míg a 10. alany (0,721–0,750 között minden modellen) valamennyi módszer számára a legnehezebb teszteset.

![6. ábra. Személyenkénti makro-F1 a 9 tesztszemélyen.](figures/test_per_subject_f1.png){width=88%}

## 6.3. Méret és futási idő

A hangolt 1D-CNN 74 582 paramétere 32 bites lebegőpontos formátumban körülbelül 0,3 MB tárhelyet foglal. Egyetlen jelablak kiértékelése az RTX 5090 videokártyán 0,30 ms-ot, az asztali processzoron 0,39 ms-ot vett igénybe; mivel 50%-os átfedés mellett új ablak csak 1,28 másodpercenként keletkezik, a számítási igény elenyésző a valós idejű futtatás szempontjából, bár tényleges okostelefonos mérés nem készült.

# 7. Tanulságok és korlátok

## 7.1. A hipotézisek értékelése

A H1 hipotézist a lezárt teszteredmények összességében alátámasztják: a hangolt 1D-CNN szignifikánsan jobb makro-F1 értéket ért el (0,928), mint a logisztikus regresszió (0,902) és a Random Forest (0,843), amit a dinamikus járási tevékenységeknél mért 0,96–1,00 közötti F1 hajt. Ugyanakkor az ülés és az állás szétválasztásában a háló gyengébb a logisztikus regressziónál (0,795 és 0,841 vs. 0,853 és 0,886), a két 1D-CNN teszteredménye közötti különbség pedig nem szignifikáns. A H2 hipotézis egyértelműen igazolódott: a gravitációt hordozó teljes gyorsulás elhagyásával a fekvés F1-értéke 1,000-ról 0,866-ra esett vissza.

## 7.2. Módszertani tanulságok

Egyetlen kis létszámú validációs felosztás félrevezetően kedvező képet adhat: a hangolt háló a 0. fold öt alanyán 0,973-as csúcsot ért el, a kilenc tesztszemélyen azonban 0,928-ra állt be. A későbbi teszteléstől független előrejelzőként mind az 5-szörös keresztvalidáció (0,956 ± 0,033), mind a három véletlenmagos ellenőrzés (0,956 ± 0,012) sokkal reálisabban jelezte az alanyközi szórást. Szembetűnő figyelmeztetés a Random Forest viselkedése is, amely a 72 statisztikán 1,000-s tanítási teljesítményt ért el, majd a látatlan tesztalanyokon 0,843-ra esett vissza, mert a fák az egyedi tanulószemélyek értéktartományaira illeszkedtek rá.

## 7.3. Korlátok

Az eredmények értelmezését három fő tényező korlátozza. Az UCI HAR adatkészlet mindössze 30, 19–48 év közötti önkéntestől származik, és a telefon végig a derékhoz volt rögzítve, így a betanított súlyok nem vihetők át közvetlenül zsebben vagy csuklón hordott eszközökre. Emellett a végső neurális modellek csak a 16 tanulóalany adatain tanultak a validációs megállási feltétel miatt, így a fennmaradó 5 tanulóalany adatai nem kerültek be a súlyokba; a validációs metrikák ráadásul enyhén optimisták, mivel a legjobb epoch kiválasztása ugyanazon az 5 validációs személyen történt (a független teszteredményekre ez a torzítás már nem hat). Végül a késleltetési adatok asztali környezetből származnak, és tényleges telefonos energia- vagy futásidő-mérés nem történt.

## 7.4. Továbbfejlesztési lehetőségek

Az ülés és az állás közötti 174 tévesztés csökkentésére két közvetlen műszaki irány kínálkozik. Ignatov [6] megoldásához hasonlóan a globális átlagoló réteg kimenete összefűzhető a teljes gyorsuláscsatornák egyszerű egyenáramú statisztikáival, egyesítve a 1D-CNN dinamikus pontosságát a lineáris gravitációs stabilitással. Emellett a tanítás során alkalmazott kismértékű, véletlenszerű háromdimenziós forgatási adatbővítés változatosabb telefon-dőlésszögeket mutatna a hálónak, enyhítve a 2. és 9. tesztalanyéhoz hasonló orientációs eltolódást; éles felhasználáshoz pedig a lezárt beállításokkal érdemes a teljes 21 tanulóalanyon újratanítani vagy együttesezni a modellt.

## 7.5. Reprodukálhatóság

A teljes kísérleti sor egyetlen paranccsal újrafuttatható (`python -m src.run_all`), illetve az egyes fázisok külön-külön is elindíthatók a `README.md`-ben szereplő YAML-konfigurációk alapján. Minden futás paraméterei és mérőszámai az `outputs/` könyvtár JSON-fájljaiba íródnak ki, az ábrák pedig a `src/phases/make_figures.py` szkripttel állíthatók elő ezekből a mentett eredményekből.

# 8. Irodalomjegyzék

[1] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, "Human activity recognition on smartphones using a multiclass hardware-friendly support vector machine," in *Proc. Int. Workshop on Ambient Assisted Living (IWAAL 2012)*, ser. Lecture Notes in Computer Science. Springer, 2012, pp. 216–223.

[2] D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, "A public domain dataset for human activity recognition using smartphones," in *Proc. 21st Eur. Symp. Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013)*, Bruges, Belgium, 2013, pp. 437–442.

[3] C. M. Bishop, *Deep Learning: Foundations and Concepts*. Springer, 2023, ISBN 978-3-031-45467-7.

[4] S. J. D. Prince, *Understanding Deep Learning*. Cambridge, MA, USA: MIT Press, 2024.

[5] C. A. Ronao and S.-B. Cho, "Human activity recognition with smartphone sensors using deep learning neural networks," *Expert Systems with Applications*, vol. 59, pp. 235–244, 2016, doi: 10.1016/j.eswa.2016.04.032.

[6] A. Ignatov, "Real-time human activity recognition from accelerometer data using convolutional neural networks," *Applied Soft Computing*, vol. 62, pp. 915–922, 2018, doi: 10.1016/j.asoc.2017.09.027.
