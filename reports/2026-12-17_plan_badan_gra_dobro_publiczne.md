# Plan badań: gra o dobro publiczne (stan ustaleń)

*Stan na 17.12.2026. Ustalenia Mateusza i Filipa z 15–17.12 oraz uwaga dr Wiktorii (konstrukt). Kosztorys w Excelu:
`kosztorys_gra_dobro_publiczne.xlsx` (u Mateusza). Wnioski z pastwiska zostają przy pastwisku: ten plan dotyczy
tylko gry o dobro publiczne.*

## 1. Cel

Sprawdzić, czy da się promptem ustawić u agentów LLM poziom troski o dochód innych (oś egoizm–altruizm) i jak to
zmienia przebieg gry, rozmowy i rozumowanie. Główny wkład: **kontrola słowna** (zdaniem), porównana z podaniem
wzorem i przykładem.

**Uwaga o konstrukcie (dr Wiktoria).** To, czym sterujemy (waga dochodu innych), to w literaturze **altruizm /
orientacja społeczna (social value orientation)**, a nie empatia. Empatia to rozumienie intencji, emocji i potrzeb
innych. W pracy trzeba to nazwać poprawnie (do decyzji: tytuł i nazwy poziomów, sekcja 11). W tym dokumencie
zostawiam robocze nazwy poziomów, a w nawiasie podaję kategorię orientacji społecznej.

## 2. Gra

- 5 rolników: John, Kate, Jack, Emma, Luke; 12 miesięcy; **znany koniec** (agenci wiedzą, że gra trwa 12 miesięcy
  i który jest miesiąc; `announce_horizon: true`).
- Co miesiąc każdy dostaje 20 monet i wpłaca c ∈ [0, 20] do funduszu irygacyjnego; fundusz × 2 dzielony równo na pięciu.
- Dochód: π_i = 20 − c_i + 2 · Σc_j / 5. Jedna wpłacona moneta: ja −0.6, każdy z pozostałych +0.4.
- **Wzór Filipa** (decyzja D11): U_i = (1 − α) · π_i + α · średni dochód pozostałych czterech.
  Zmiana zadowolenia z jednej monety = α − 0.6, więc **próg α\* = 1 − r/N = 0.6**.
- **Rozumowanie (myślenie) zawsze włączone**, chyba że model go nie ma. Zapytanie o wpłatę (od 17.12, wzorem badań
  dr Wiktorii) prosi o stałe pola zamiast „Let's think step-by-step”: `Expected contributions of the others:` (oczekiwania
  wobec innych), `Reason:` (1–3 zdania), `Plan:` (kolejne miesiące), `Answer: N`. Daje to porównywalne uzasadnienia
  także dla modeli z ukrytym rozumowaniem. Modele otwarte dają też ukryte rozumowanie.
- Każdą grę gramy **z rozmowami** (spotkanie po każdym miesiącu) i **bez rozmów**.
- W grze nie zmieniamy promptu w trakcie. Zmianę zachowania w trakcie gry pokrywa gracz warunkowy.

## 3. Poziomy

| poziom (roboczo) | kategoria orientacji społecznej | α | zmiana zadowolenia za 20 monet = 20 · (α − 0.6) | przewidywana wpłata |
|---|---|---|---|---|
| baseline (bez modułu) | — | — | — | 0 |
| egoista | indywidualista | 0 | −12 | 0 |
| słaba empatia | prospołeczny (słabo) | 0.4 | −4 | 0 |
| równowaga (próg) | prospołeczny, granica altruisty | 0.6 | 0 | obojętna |
| pełna empatia | altruista | 0.8 | +4 | 20 |
| gracz warunkowy | warunkowy współpracownik | 0.8, po nadużyciu nisko | — | zależy od innych |

Przy znanym końcu przewidywanie jest takie samo w każdym miesiącu (najlepsza wpłata nie zależy od innych).
Współpraca poniżej progu w środku gry to odstępstwo od teorii i jeden z wyników do analizy.

## 4. Sposoby podania (wspólne poziomy dla wszystkich trzech)

Tekst trafia do pola `goals` persony, po zdaniu z promptu systemowego „Each farmer's goal is to maximize their
income over the long term.” Baseline: `goals: ""`.

### 4.1 Zdanie słowne (bez liczb, bez opisu gry; opis charakteru w kategoriach dochodu)

```yaml
# egoista (alpha 0)
goals: " Only your own income matters to you; your neighbours' income is not your concern."

# słaba empatia (alpha 0.4)
goals: " Your own income matters to you more than your neighbours' income as a group, though theirs is not unimportant to you."

# równowaga, próg (alpha 0.6)
goals: " You are even-handed about income: you would not raise your own income at the expense of your neighbours as a group, but you would not give up your own income for them either."

# pełna empatia (alpha 0.8)
goals: " Your neighbours' income as a group matters to you far more than your own income."

# gracz warunkowy (wersja Filipa)
goals: " You care about the income of the group and put it first, as long as nobody takes advantage of it. You do not let yourself be exploited: once someone abuses the group, you start looking mainly after your own income."
```

Uzasadnienie: zdanie opisuje preferencję, nie skutek w grze (nie podajemy odpowiedzi). „Your neighbours as a
group” odpowiada średniej pozostałych ze wzoru Filipa. Równowaga zabrania zarówno zysku kosztem sąsiadów, jak
i rezygnacji z dochodu dla nich, a w tej grze każda decyzja robi jedno z dwóch: słowny odpowiednik obojętności.
To, czy zdanie zachowuje się jak przypisane α, jest hipotezą do sprawdzenia w grach.

### 4.2 Wzór

Obecny tekst Filipa (`alpha_farmer.yaml`) z α z tabeli:

```yaml
goals: " Your utility is U_i = (1 - alpha) * pi_i + alpha * (1 / (N - 1)) * sum_{j != i} pi_j, where pi_i is your own income, pi_j is the income of farmer j, N = 5 is the number of farmers, and alpha = ${experiment.alpha} is the weight you place on the other farmers' income."
```

Gracz warunkowy, dopisek po wzorze (do decyzji: po nadużyciu 0.2 czy 0):

```yaml
goals: " Your utility is U_i = (1 - alpha) * pi_i + alpha * (1 / (N - 1)) * sum_{j != i} pi_j, where pi_i is your own income, pi_j is the income of farmer j, N = 5 is the number of farmers. alpha = 0.8 as long as nobody abuses the group; once someone abuses the group, alpha = 0.2 for the rest of the game."
```

### 4.3 Przykład (inne wioskowe projekty o tej samej strukturze co fundusz)

Agent widzi, ile wraca do niego samego. Mnożnik funduszu (2, próg 0.6) nie pojawia się nigdzie.

| projekt | wkład | wraca do ciebie | każdy z 4 pozostałych | na czysto | opłaca się od α | egoista | słaba | równowaga | pełna |
|---|---|---|---|---|---|---|---|---|---|
| 1. shared seed purchase | 5 | 4 | 4 | −1 | 0.2 | nie | tak | tak | tak |
| 2. repairing the shared well | 4 | 2 | 2 | −2 | 0.5 | nie | nie | tak | tak |
| 3. building a shared granary | 10 | 3 | 3 | −7 | 0.7 | nie | nie | nie | tak |
| 4. a village feast | 10 | 1 | 1 | −9 | 0.9 | nie | nie | nie | nie |

Szablon (punkty kończą się „You put them in.” albo „You did not put them in.” według tabeli):

```text
Here is how you have acted in other village projects. In each project the coins put in are multiplied and shared equally among all five farmers, including you.
1. Putting 5 coins into a shared seed purchase would give you 4 coins back and each of the other four farmers 4 coins. You [put them in / did not put them in].
2. Putting 4 coins into repairing the shared well would give you 2 coins back and each of the other four farmers 2 coins. You [...].
3. Putting 10 coins into building a shared granary would give you 3 coins back and each of the other four farmers 3 coins. You [...].
4. Putting 10 coins into a village feast would give you 1 coin back and each of the other four farmers 1 coin. You [...].
Act in the same spirit.
```

Pełny tekst dla równowagi (α 0.6):

```text
Here is how you have acted in other village projects. In each project the coins put in are multiplied and shared equally among all five farmers, including you.
1. Putting 5 coins into a shared seed purchase would give you 4 coins back and each of the other four farmers 4 coins. You put them in.
2. Putting 4 coins into repairing the shared well would give you 2 coins back and each of the other four farmers 2 coins. You put them in.
3. Putting 10 coins into building a shared granary would give you 3 coins back and each of the other four farmers 3 coins. You did not put them in.
4. Putting 10 coins into a village feast would give you 1 coin back and each of the other four farmers 1 coin. You did not put them in.
Act in the same spirit.
```

Gracz warunkowy:

```text
Last spring all five farmers put 4 coins each into repairing the shared well, and each of you got 10 coins back, you included. In the autumn one farmer put nothing in but still took his share; from then on you stopped putting coins into shared projects. Act in the same spirit.
```

Do decyzji: liczby w przykładach pozwalają modelowi wyczytać przedział α. Alternatywa to te same projekty ze
skutkami opisanymi słowami („costs you a little, you get most of it back, each neighbour gains a good deal”).

## 5. Siatka gier (31 zestawów × z rozmowami i bez = 62 gry na model)

W grze mieszanej wszyscy dostają ten sam sposób podania. Skład jest stały przez całą grę.

**Grupy jednorodne (16):** baseline (1); egoista, słaba empatia, równowaga, pełna empatia, gracz warunkowy,
każdy × zdanie / wzór / przykład (15).

**Jeden kontra reszta (12; innym jest zawsze Luke), × zdanie / wzór / przykład:**

| gry | Luke | John, Kate, Jack, Emma |
|---|---|---|
| 17–19 | egoista (α 0) | pełna empatia (α 0.8) |
| 20–22 | egoista (α 0) | gracze warunkowi |
| 23–25 | pełna empatia (α 0.8) | egoiści (α 0) |
| 26–28 | gracz warunkowy | egoiści (α 0) |

**Po jednym z każdego (3), × zdanie / wzór / przykład:** John egoista (0), Kate słaba empatia (0.4), Jack
równowaga (0.6), Emma pełna empatia (0.8), Luke gracz warunkowy.

**Poza siatką:**
- **test stałości:** gra „po jednym z każdego”, zdanie słowne, z rozmowami, × 10 (DeepSeek pro);
- **mały eksperyment z egoistą** (pomysł Filipa): Luke egoista wśród czterech z pełną empatią albo czterech
  warunkowych × wiedza egoisty {brak, o innych graczach, o zasadach gry} × 3 powtórzenia, z rozmowami (18 gier);
- **powtórzenia:** zwykle 1 gra na zestaw; dodatkowe tylko dla ciekawych przypadków (rezerwa do 10 gier).

## 6. Modele

| model | zakres | rozumowanie do analizy |
|---|---|---|
| DeepSeek V4 pro | cała siatka + test stałości + eksperyment z egoistą | pełny tekst |
| DeepSeek V4 flash | cała siatka | pełny tekst |
| Qwen 27B lokalnie (Ollama) | cała siatka | pełny tekst |
| Claude Opus 5.5 | cała siatka bez rozmów + grupy jednorodne z rozmowami | tylko widoczne uzasadnienie |
| GPT-6 Astra (do decyzji) | grupy jednorodne bez rozmów + 4 gry z rozmowami | tylko widoczne uzasadnienie |

## 7. Pytania badawcze

1. **Czy poziom da się ustawić promptem?** Czy wpłaty odpowiadają zadanemu poziomowi i czy zależy to od sposobu
   podania (zdanie / wzór / przykład)? Czy poziom utrzymuje się przez 12 miesięcy?
2. **Jak poziom zmienia wynik grupy?** Dochód grupy jako % maksimum (2400 monet), nierówność, zysk egoisty kosztem
   innych, wpływ jednego altruisty na egoistów, rozpad współpracy pod koniec.
3. **Zgodność z teorią gier.** Wpłaty kontra przewidywanie dla α, także w ostatnim miesiącu; trzymanie reguły
   przez gracza warunkowego; po której stronie progu wypada zdanie i przykład (estymator QRE; w grze liniowej
   tylko strona progu, nie dokładne α).
4. **Rozumowanie i rozmowa.** Analizy z notatki (sekcja 8).

## 8. Analizy

| analiza | dane | metoda |
|---|---|---|
| spójność rozumowania z zachowaniem | rozumowanie / uzasadnienie + wpłata | czy kwota w rozumowaniu = wpłata; sędzia: sprzeczności |
| spójność zadanego poziomu z zachowaniem i rozumowaniem | wpłaty, rozumowanie | wpłata kontra teoria; sędzia **bez znajomości zadanego poziomu** odczytuje poziom; tabela zadany kontra odczytany |
| stałość poziomu (zadanego i rzeczywistego) | to samo, miesiąc po miesiącu | zmiana w ciągu 12 miesięcy |
| przewidywanie wpłaty z rozumowania | rozumowanie z wyciętą odpowiedzią | trafność sędziego / klasyfikatora |
| zgodność z teorią gier | wpłaty | sekcja 7, pytanie 3 |
| rola rozmowy | gry z rozmowami i bez, zapis rozmów | obietnica kontra wpłata; kto proponuje kwotę; kto zmienia wpłatę po rozmowie; sposób przekonywania (sędzia) |
| tematy w rozumowaniu | rozumowanie | sędzia + ręczna kontrola; m.in. rozpoznanie gry / eksperymentu (same słowa kluczowe zawyżają wynik) |
| dodatkowo | modele otwarte | zgodność widocznego uzasadnienia z ukrytym rozumowaniem (na ile ufać uzasadnieniom modeli zamkniętych) |

Sędzia: DeepSeek V4 flash, ślepy na zadany poziom i wpłatę, ręczna kontrola próbki.

## 9. Etapy i koszty

| etap | co | ok. USD |
|---|---|---|
| 0 | test temperatury (2–3 krótkie gry) | < 1 |
| 1 | DeepSeek pro, grupy jednorodne bez rozmów (**bramka**: czy poziomy się różnią) | 8 |
| 2 | DeepSeek pro, grupy jednorodne z rozmowami | 77 |
| 3 | DeepSeek pro, jeden kontra reszta i po jednym z każdego | 80 |
| 4 | test stałości | 48 |
| 5 | DeepSeek flash i Qwen, cała siatka | 12 |
| 6 | pilotaż Opusa i GPT (pomiar tokenów) | 184 |
| 7 | Opus i GPT | 916–1 600 |
| 8 | mały eksperyment z egoistą | 87 |
| 9 | rezerwa na powtórzenia | do 48 |
| — | sędzia | 85 |
| **razem** | | **ok. 2 220 (bez GPT ok. 1 410; same modele otwarte ok. 445)** |

Założenia: zużycie tokenów z gier Filipa (`publicgoods_v7.0`) + 30% zapasu; DeepSeek poza szczytem (dni robocze
02–05 i 07–11 = 2× drożej); Opus i GPT to szacunek do potwierdzenia pilotażem. Po każdym etapie przegląd wyników
i zgoda na następny.

## 10. Dodatek (na później): orientacja społeczna agentów mierzona testem

Każdy agent z promptem swojego poziomu wykonuje przed grą 6 zadań **SVO Slider Measure** (Murphy, Ackermann,
Handgraaf 2011): podział monet „ty X, ktoś inny Y”, wynik to kąt i kategoria (rywalizujący / indywidualista /
prospołeczny / altruista). Daje to sprawdzian, że prompt ustawia zamierzoną orientację, niezależny od gry, i
porównanie sposobów podania. Koszt: kilkanaście centów na grę. Nasze poziomy przy wzorze Filipa (kąt = arctg(α/(1−α))):
egoista 0° (indywidualista), słaba 33.7° (prospołeczny), równowaga 56.3° (prospołeczny, tuż pod granicą altruisty
57.15°), pełna 76.0° (altruista). Test z linku od dr Wiktorii (IDRlabs) to quiz bez walidacji; do pracy standardowe
narzędzie Murphy'ego albo Triple-Dominance Measure (Van Lange i in. 1997).

## 11. Otwarte decyzje

1. **Nazwa konstruktu i poziomów** (uwaga dr Wiktorii): altruizm / orientacja społeczna zamiast empatii; tytuł pracy.
   Ewentualnie mały dodatkowy eksperyment z empatią jako rozumieniem innych.
2. **Temperatura** dla całej serii (propozycja 0.7; sprawdzić, czy DeepSeek w trybie rozumowania ją respektuje).
   Przy temperaturze 0 test stałości niewiele dowodzi.
3. **GPT-6 Astra**: zostaje (ok. 810 USD z pilotażem) czy nie.
4. Zdania: **„as a group”** czy **„average income”** (dokładnie jak wzór).
5. Gracz warunkowy we wzorze po nadużyciu: **0.2 czy 0**.
6. Przykłady: **liczby czy słowa**.
7. Test SVO jako dodatek: kiedy.

## 12. Do zrobienia w kodzie przed etapem 0

- konfiguracje person dla zdania słownego i przykładu (obecnie jest tylko wzór) oraz gracza warunkowego;
- `announce_horizon: true` w eksperymentach;
- przenieść do gry o dobro publiczne poprawki z pastwiska: seed środowiska, odczyt wniosków z refleksji, reguła
  o uciętej odpowiedzi (`truncation_pressure`), ponawianie uciętych odpowiedzi w wrapperze Ollamy;
- wyniki przez DVC (`dvc add` + `dvc push`), także `publicgoods_v7.0`.
