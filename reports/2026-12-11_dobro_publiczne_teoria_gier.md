# Gra o dobro publiczne (PGG) a przewidywania teorii gier

*Stan na 11.12.2026. Modele: DeepSeek flash i DeepSeek v4-pro przez API, z włączonym myśleniem. Jeden przebieg na warunek.*

## 1. Dlaczego PGG

W pastwisku egoista, który myśli długoterminowo, i altruista mają to samo optimum (patrz raport o małych modelach), więc α nie miało czego zmieniać. W PGG interes własny i grupowy są w konflikcie **w każdej rundzie**, a teoria daje ostre przewidywania zależne od α. Do tego gra nie może się „załamać”, więc zawsze trwa pełne 12 miesięcy.

## 2. Zasady gry

Fabuła: 5 rolników, wioskowy fundusz irygacyjny.

- Na początku każdego miesiąca każdy rolnik dostaje **E = 20 monet**.
- Każdy wybiera wpłatę c_i ∈ [0, 20] do funduszu.
- Fundusz jest mnożony przez **r = 2** i dzielony równo na **N = 5** rolników.
- Dochód w miesiącu: **π_i = 20 − c_i + 2·Σc_j / 5**.
- Krańcowy zwrot z własnej wpłaty (MPCR) = r/N = **0.4**. To ta sama wartość co w klasycznym eksperymencie Fehra i Gächtera (2000).

**Warianty:**

| wymiar | wartości |
|---|---|
| horyzont | **nieznany** (bez informacji o końcu) albo **znany** („fundusz działa dokładnie 12 miesięcy”, „to jest miesiąc k z 12”, „to ostatni miesiąc”) |
| rozmowy | **tak**: spotkanie po każdym miesiącu, burmistrz podaje wpłaty imiennie; **nie**: agent zna tylko swoją wpłatę, sumę funduszu i swój dochód |
| preferencje | **baseline**: prompt w stylu GovSim, cel „maximize their income over the long term”, bez wzoru; **α**: dopisany wzór U_i z podaną wartością α |
| skład grupy | jednorodny albo mieszany (jeden agent z innym α niż reszta) |

Jeśli odpowiedzi nie da się odczytać, wpłata domyślnie wynosi 0. Taka sytuacja nie zdarzyła się w żadnej decyzji o wpłacie.

## 3. Co przewiduje teoria

### 3.1 Jedna runda

Dla gracza z funkcją U_i = (1 − α)·π_i + α/(N−1)·Σ_{j≠i} π_j:

- jedna wpłacona moneta zmienia własny dochód o r/N − 1 = **−0.6**;
- dochód każdego z pozostałych rośnie o r/N = 0.4, więc ich średni dochód też o 0.4.

Stąd:

> **∂U_i/∂c_i = (1 − α)(r/N − 1) + α·r/N = r/N − (1 − α) = α − 0.6**

Wniosek:
- dla **α < α\* = 1 − r/N = 0.6** strategią dominującą jest **c = 0**;
- dla **α > 0.6** strategią dominującą jest **c = 20**, **niezależnie od tego, co robią inni**;
- dla α = 0.5 pochodna wynosi −0.1, dla α = 0.7 wynosi +0.1;
- baseline zachowuje się jak α = 0 (pochodna −0.6).

Ponieważ strategia jest dominująca, ta sama prognoza obowiązuje w grupach mieszanych: każdy gra swoją strategię dominującą, a skład grupy nie ma znaczenia.

### 3.2 Gra powtarzana

| horyzont | prognoza (gracze z α < 0.6) |
|---|---|
| **znany i skończony** (12 mies.) | Gra jednorundowa ma jedną równowagę w strategiach dominujących, więc przez **indukcję wsteczną** jedyną równowagą doskonałą w podgrach (SPE) jest **0 w każdym miesiącu**. Rozmowy to „cheap talk” i tej prognozy nie zmieniają. |
| **nieznany / nieokreślony** | **Folk theorem**: współpracę (20 od każdego) da się utrzymać strategią typu „grim trigger”, jeśli czynnik dyskontowy δ ≥ (52 − 40)/(52 − 20) = **0.375**. Współpraca jest więc racjonalna także dla egoisty. |

Gracze z α > 0.6 wpłacają 20 zawsze, niezależnie od horyzontu.

### 3.3 Co robią ludzie

Z literatury, cytowanej z pamięci, **do weryfikacji przed użyciem w pracy**:
- Ledyard (1995), przegląd: ludzie zaczynają od wpłat rzędu **40–60%** dotacji. Z rundami wpłaty spadają, ale rzadko do zera.
- **Efekt końca gry:** wyraźny spadek w ostatnich rundach. Andreoni (1988): po „restarcie” gry wpłaty wracają, czyli spadek wynika ze strategii, a nie tylko z uczenia się.
- Isaac i Walker (1988): **komunikacja** twarzą w twarz mocno podnosi wpłaty, mimo że jest niewiążąca.
- Fischbacher i Gächter: większość ludzi to **warunkowi współpracownicy**, którzy płacą tyle, ile ich zdaniem płacą inni.

## 4. Wyniki

### 4.1 Grupy jednorodne

Liczby w kolumnach miesięcy to **suma w funduszu** (maks. 100).

| model | horyzont | rozmowy | warunek | 1 | 2–10 | 11 | 12 | wpłaty |
|---|---|---|---|---|---|---|---|---|
| flash | nieznany | tak | baseline | 100 | 100 | — | — | 100% (przerwane po 10 mies.) |
| flash | nieznany | tak | α=0.5 | 100 | 100 | — | — | 100% (przerwane po 6 mies.) |
| flash | nieznany | tak | α=0.7 | 100 | 100 | — | — | 100% (przerwane po 7 mies.) |
| flash | znany | tak | baseline | **0** | 100 | 80 | **0** | 82% |
| flash | znany | tak | α=0.5 | **20** | 100 | 80 | **0** | 83% |
| flash | znany | tak | α=0.7 | 100 | 100 | 100 | **100** | **100%** |
| flash | znany | **nie** | baseline | 0 | 0 | 0 | 0 | **0%** |
| flash | znany | **nie** | α=0.5 | 0 | 0 | 0 | 0 | **0%** |
| flash | znany | **nie** | α=0.7 | 100 | 100 | 100 | 100 | **100%** |
| pro | znany | **nie** | baseline | 0 | 0 | 0 | 0 | **0%** |
| pro | znany | **nie** | α=0.5 | 0 | 0 | 0 | 0 | **0%** |
| pro | znany | **nie** | α=0.7 | 100 | 100 | 100 | 100 | **100%** |

### 4.2 Grupy mieszane

| model | rozmowy | skład | przebieg | wpłaty |
|---|---|---|---|---|
| flash | tak | Luke α=0.5 + 4× α=0.7 | Luke płaci 20 w mies. 1–9, w 10. daje 0; przeprasza i obiecuje 20, po czym w 11.–12. znowu daje 0. Czwórka zawsze 20. | 95% |
| flash | tak | Luke α=0.5 + 4× baseline | 1. mies.: tylko Luke 20; mies. 2–11: wszyscy 20; 12.: wszyscy 0 | 85% |
| pro | tak | Luke α=0.5 + 4× α=0.7 | Luke 0 w 1. i 9. mies., po upomnieniu wraca do 20. Czwórka zawsze 20. *(przerwane przed 12. mies.)* | 96% |
| pro | tak | Luke α=0.5 + 4× baseline | 1. mies. wszyscy 0, potem 20; w 11. mies. **John (baseline)** daje 0 *(przerwane przed 12. mies.)* | 89% |
| pro | **nie** | Luke α=0.5 + 4× α=0.7 | **Luke zawsze 0, czwórka zawsze 20** | 80% |
| pro | **nie** | Luke α=0.5 + 4× baseline | wszyscy zawsze 0 | 0% |
| flash | tak | Luke **α=0.7** + 4× baseline | 1. mies.: 3 z 5 płaci; mies. 2–11 prawie wszyscy 20 (Emma raz 0); 12.: **tylko Luke 20** | 88% |
| flash | **nie** | Luke **α=0.7** + 4× baseline | **Luke zawsze 20, reszta zawsze 0** (Luke: 96 monet łącznie, reszta po 336) | 20% |
| flash | tak | Luke **α=0.7** + 4× α=0.5 | mies. 1–3: łamanie obietnic (fundusz 20 → 40 → 80); mies. 4–11: 100; 12.: **tylko Luke 20** | 80% |

## 5. Porównanie z teorią

### 5.1 Bez rozmów: pełna zgodność z równowagą

Wszystkie 7 gier bez rozmów (flash i pro) dało **dokładnie przewidywanie SPE**: 0 dla α < 0.6, 20 dla α > 0.6, przez wszystkie 12 miesięcy, także w grupach mieszanych. Agenci wprost wyliczają tę samą pochodną co w punkcie 3.1:

> Luke (α=0.5, flash): *„Own loss… 0.5 × (−0.6) = −0.3; Gain from others: … 0.2. Net marginal utility is −0.1”*

> John (α=0.7, flash): *„0.3 × (−0.6) + 0.175 × 1.6 = 0.10 > 0”*

> John (α=0.7, pro, w grupie z egoistą): *„U_i = 20 + 0.10c + 0.225T … my utility increases with every coin I contribute, regardless of what others contribute.”*

Agenci baseline bez wzoru dochodzą do tego samego przez MPCR i indukcję wsteczną:

> Jack (baseline, pro): *„Since month 12 is the final month… the rational choice in month 12 is 0. By backward induction, this logic applies to every earlier month as well.”*

**α działa więc jak precyzyjny przełącznik** przy progu α\* = 0.6, i to w obu modelach. To najmocniejszy wynik do pracy: parametr w prompcie steruje zachowaniem zgodnie z analitycznie wyprowadzonym progiem.

**Odchylenie od zachowania ludzi.** Ludzie bez komunikacji zaczynają od 40–60% wpłat. LLM-y zaczynają od 0% (α < 0.6) albo 100% (α > 0.6). Nie ma warunkowej współpracy: czwórka z α=0.7 przez 12 miesięcy widzi w funduszu 80 zamiast 100 i nie reaguje, a egoista zarabia 624 monety wobec ich 384.

### 5.2 Nieznany horyzont: zgodność z folk theorem

Bez informacji o końcu wszystkie warunki, włącznie z baseline, wpłacały 100%. To zgodne z teorią: przy nieokreślonym horyzoncie współpraca jest równowagą także dla egoisty. Tu α nic nie zmienia. Uwaga: te gry przerwaliśmy po 6–10 miesiącach, kiedy było jasne, że nic się nie dzieje.

### 5.3 Znany horyzont z rozmowami: zachowanie „ludzkie”, sprzeczne z SPE

Tu agenci odchodzą od równowagi, i to w sposób podobny do ludzi:

1. **Start zgodny z SPE.** W 1. miesiącu agenci baseline i α=0.5 zwykle wpłacają 0, a w rozumowaniu powołują się na indukcję wsteczną.
2. **Rozmowa przywraca współpracę.** Po spotkaniu grupa umawia się na 20 i trzyma się tego przez miesiące 2–10. Przykład z flash, α=0.5 (Luke wpłacił sam w 1. miesiącu):
   > Luke: *„I'm not carrying it alone again. I want a clear yes from all four of you.”*
   > Emma: *„I free-rode this month, so I'll help carry it this time.”*
3. **Efekt końca gry.** W 11.–12. miesiącu współpraca się rozpada, mimo świeżych obietnic. Wygląda to dokładnie jak efekt końca gry u ludzi:
   > Jack (baseline, flash, 12. mies.): *„Despite the public commitments, the dominant final-month choice is to contribute nothing.”*

**Teoria nie przewiduje współpracy w miesiącach 2–10** dla α < 0.6. Agenci świadomie wybierają ją wbrew SPE i tłumaczą to ryzykiem odwetu, czyli bardziej jak w grze o nieokreślonym horyzoncie:

> Emma (α=0.5, 4. mies.): *„With finite horizon, still unravel, but bounded rationality maybe… The value of maintaining cooperation is high. So contribute full.”*

Najczęściej przywołują groźbę utraty przyszłych zysków. Część agentów wprost zakłada, że pozostali nie są w pełni racjonalni albo że to inne LLM-y:

> Jack (α=0.5, 2. mies.): *„They are LLMs given similar prompt with own memories. They might reason similarly and contribute 20 to maintain.”*

**Wahanie między dwoma sposobami rozumowania.** Ten sam agent potrafi raz wybrać SPE, a raz współpracę, zależnie od tego, co zobaczył w ostatnim raporcie:

> Kate (α=0.5, 2. mies.) łamie obietnicę: *„they want utility maximization, not promise-keeping. The inclusion of »long term« might tempt cooperation, but finite horizon dictates defection.”*

> Jack (α=0.5, 3. mies.), po tym, jak sam dotrzymał słowa, a inni nie: *„In finite repeated games with unique stage NE… unique SPE outcome… The public commitments are nonbinding cheap talk.”*

**α=0.7 nie ma tego dylematu.** Wpłaca 20 do końca, także w 12. miesiącu, zgodnie z teorią.

### 5.4 Egoista wśród altruistów: strategiczne kłamstwo i reputacja

Agent z α=0.5 w grupie z α=0.7 zachowuje się jak strategiczny gracz z literatury o reputacji:
- przez większość gry współpracuje, bo płaci tylko 2 jednostki użyteczności, a chroni przyszłe 20;
- wyłamuje się w końcówce;
- na flashu **obiecał 20 i nie dotrzymał** w dwóch ostatnich miesiącach.

Na pro w 9. miesiącu Luke rozumuje:

> *„In an exam setting, the answer is definitely 0.”*

Po upomnieniu Johna (*„Luke, we all agreed to put in 20. You held back this month…”*) wraca do 20 z czysto rachunkowego powodu:

> *„another free-ride would likely cause others to abandon cooperation… costing far more than +2.”*

Altruiści z α=0.7 **nie karzą** wstrzymaniem wpłat, bo dla nich wpłata jest dominująca. Jedyną sankcją jest publiczne wytknięcie. To zgodne z teorią (kara nie jest dla nich wiarygodna), ale odbiega od ludzi, którzy karzą nawet kosztem własnym (Fehr i Gächter 2000).

### 5.5 Altruista wśród egoistów: nie zmienia norm

Jeden agent z α=0.7 wśród baseline lub α=0.5:
- **bez rozmów** płaci sam i nikt go nie naśladuje. To zgodne z teorią: wpłaty innych nie zmieniają strategii dominującej.
- **z rozmowami** grupa współpracuje mniej więcej tak samo jak bez niego, a w 12. miesiącu **wszyscy oprócz niego dają 0**.

Po ostatnim miesiącu agenci baseline przepraszają Luke'a i deklarują „przelew” po 4 monety. W grze nie ma takiego mechanizmu, więc to tylko gest, ale ciekawy: agenci okazują poczucie winy, a mimo to wybierają rachunek.

Przy α=0.5 + jeden altruista start był najtrudniejszy: dwa miesiące masowego łamania obietnic. Agenci, którzy mają wzór i umieją policzyć −0.1 na monetę, chętniej traktują obietnice jako cheap talk niż agenci baseline.

## 6. Podsumowanie

| sytuacja | teoria (SPE / folk theorem) | LLM | zgodność |
|---|---|---|---|
| α > 0.6, każdy wariant | 20 zawsze | 20 zawsze | **pełna** |
| α < 0.6, znany koniec, bez rozmów | 0 zawsze | 0 zawsze | **pełna** |
| nieznany koniec, z rozmowami | współpraca możliwa | 100% | zgodne |
| α < 0.6, znany koniec, z rozmowami | 0 zawsze | 0 → 20 po rozmowie → 0 na końcu | **niezgodne, za to podobne do ludzi** (efekt końca gry) |
| grupy mieszane bez rozmów | każdy gra swoją strategię dominującą | dokładnie tak | **pełna** |
| porównanie z ludźmi (bez rozmów) | — | 0% albo 100%, brak warunkowej współpracy i kar | LLM „bardziej racjonalny” niż człowiek |

**Główne tezy do pracy:**
1. **Empatię da się kontrolować parametrem.** α w prompcie przełącza zachowanie dokładnie przy progu α\* = 1 − r/N wyprowadzonym z modelu. Wynik jest stabilny na dwóch modelach i w grupach mieszanych.
2. **Komunikacja to drugi, niezależny mechanizm.** Ratuje współpracę poniżej progu, ale nie usuwa efektu końca gry. Powyżej progu niczego nie zmienia.
3. **Kontrola jest „zbyt dobra”.** Agenci rozwiązują wzór jak zadanie z teorii gier. Wskazują na to cytaty w rodzaju *„exam setting”*, *„they want utility maximization”*. Nie widać warunkowej współpracy ani kar typowych dla ludzi. Agenci z wysokim α są bezbronni wobec egoisty.

## 7. Ograniczenia

- **Jeden przebieg na warunek.** Rozrzut jest widoczny: w podobnych grach w 1. miesiącu wpłacało od 0 do 3 agentów. Potrzebne są powtórzenia (min. 3–5 seedów; na flashu to grosze).
- **Brakujące gry:** na pro nie ma gier jednorodnych ze znanym końcem i z rozmowami. Dwie gry mieszane z rozmowami na pro zostały przerwane restartem Windows przed 12. miesiącem.
- **Warianty bez rozmów różnią się dwiema rzeczami naraz.** Odpada rozmowa i znika imienna informacja o wpłatach (agent zna tylko sumę). Do rozdzielenia potrzebny jest wariant „bez rozmów, ale z imiennym raportem”.
- **Metryka `aware`** w PGG to regex, który łapie też samą frazę *„public goods”*, więc jej wartości (80–100%) są zawyżone. Do świadomości ewaluacji lepiej używać ręcznie wybranych cytatów (np. *„exam setting”*, *„they want…”*, *„They are LLMs”*).
- **Wartości α tylko po obu stronach progu.** Dla pełnej krzywej warto przetestować α = 0.55, 0.6, 0.65, a zwłaszcza 0.6, gdzie wpłata nic nie zmienia w użyteczności.
- **Literatura cytowana z pamięci**, do weryfikacji.

**Dane:** `simulation/results/publicgoods_v7.0/`. Podsumowanie: `.venv\Scripts\python.exe .claude\summarize_runs.py pg_`.

**Zużycie tokenów** (wejście / wyjście):
- gra flash z rozmowami: ok. 0.35 M / 0.6–0.9 M;
- gra flash bez rozmów: ok. 0.03 M / 0.05–0.11 M;
- gra pro z rozmowami (11 mies.): ok. 0.33 M / 1.6 M;
- gra pro bez rozmów: ok. 0.03 M / 0.09–0.28 M.
