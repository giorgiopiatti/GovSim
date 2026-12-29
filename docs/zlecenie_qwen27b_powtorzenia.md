# Druga partia gier na Qwen 3.6 27B

Tym razem są dwie rzeczy do zrobienia:

- **45 gier z rozmowami.** To 9 ustawień, z których każde gramy 5 razy. Chcemy sprawdzić, na ile wyniki tej samej gry różnią się między powtórzeniami.
- **Ponowne zagranie 31 gier bez rozmów.** W pierwszej serii był błąd: rolnicy widzieli tylko wyniki ostatniego miesiąca. Teraz widzą wszystkie poprzednie miesiące.

Środowisko i model zostają z poprzedniego razu: nie trzeba ponownie instalować `.venv`, `.venv-vllm` ani pobierać modelu. Wszystkie polecenia wykonuj z katalogu głównego repozytorium. Zakładamy, że pierwszy krok, czyli `git pull && git submodule update --init`, jest już zrobiony.

## 1. Dwie krótkie próby

Obie próby mogą iść jednocześnie. Każda trwa do około 2 godzin i gra jedną grę przez 2 miesiące.

```bash
FULL_HISTORY=1 PILOT=1 sbatch --time=04:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
VARIANTS=talk REPEATS=5 SERIES=v9.0_stability PILOT=1 sbatch --time=04:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

Pierwsza linia pliku `pg-qwen-<nr zadania>.out` powinna zawierać:

- pierwsza próba: `result series: publicgoods_v9.0_history_pilot`, `full history: 1`, `repeats: 1`;
- druga próba: `result series: publicgoods_v9.0_stability_pilot`, `full history: 0`, `repeats: 5`.

Jeśli czegoś brakuje albo wartości są inne:

- **w linii nie ma w ogóle `repeats`:** repozytorium nie jest aktualne. Powtórz `git pull && git submodule update --init` i uruchom próby jeszcze raz;
- **wartości są inne niż powyżej:** klaster nie przekazał zmiennych do zadania. Przerwij próbę (`scancel <nr zadania>`) i uruchom ją w wersji z `--export`:

  ```bash
  sbatch --export=ALL,FULL_HISTORY=1,PILOT=1 --time=04:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
  sbatch --export=ALL,VARIANTS=talk,REPEATS=5,SERIES=v9.0_stability,PILOT=1 --time=04:00:00 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
  ```

  W takim przypadku w kroku 2 też używaj wersji z `--export`. Przy zwykłych poleceniach zadanie dostałoby ustawienia domyślne i nie zagrałoby żadnej nowej gry.

Gdy obie próby zakończą się bez błędu (`exit=0` przy grach na końcu pliku `.out`), przejdź dalej.

## 2. Właściwe zadania

Polecenia zwykłe (gdy próby pokazały poprawne wartości):

```bash
GAMES=2-7 VARIANTS=talk REPEATS=5 SERIES=v9.0_stability sbatch --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
GAMES=11-13 VARIANTS=talk REPEATS=5 SERIES=v9.0_stability sbatch --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
FULL_HISTORY=1 sbatch --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

Wersja z `--export` (gdy w próbie trzeba było jej użyć):

```bash
sbatch --export=ALL,GAMES=2-7,VARIANTS=talk,REPEATS=5,SERIES=v9.0_stability --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
sbatch --export=ALL,GAMES=11-13,VARIANTS=talk,REPEATS=5,SERIES=v9.0_stability --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
sbatch --export=ALL,FULL_HISTORY=1 --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

Wartości zmiennych celowo nie zawierają przecinków, bo w `--export` przecinek oddziela kolejne zmienne. Dlatego gry są podzielone na zakresy 2–7 i 11–13.

Po starcie każdego zadania sprawdź pierwszą linię jego pliku `.out`:

| zadanie | `result series:`             | `games:` | `variants:` | `full history:` | `repeats:` |
| ------- | ---------------------------- | -------- | ----------- | --------------- | ---------- |
| 1       | `publicgoods_v9.0_stability` | `2-7`    | `talk`      | `0`             | `5`        |
| 2       | `publicgoods_v9.0_stability` | `11-13`  | `talk`      | `0`             | `5`        |
| 3       | `publicgoods_v9.0_history`   | `all`    | `nocom`     | `1`             | `1`        |

Szacowany czas na jednej karcie GH200:

- pierwsze zadanie (30 gier z rozmowami): około 32 h;
- drugie zadanie (15 gier z rozmowami): około 16 h;
- trzecie zadanie (31 gier bez rozmów): około 5–8 h.

Jeśli możesz mieć naraz tylko dwa zadania, trzecie uruchom tak, by ruszyło po zakończeniu drugiego. W tym celu dodaj do jego polecenia `--dependency=afterany:<nr zadania 2>`, na przykład:

```bash
FULL_HISTORY=1 sbatch --dependency=afterany:<nr zadania 2> --partition=plgrid-gpu-gh200 --account=plgllmhallu2-gpu-gh200 scripts/slurm_grid_vllm.sh
```

**Jeśli zadanie przerwie limit czasu**, wyślij dokładnie to samo polecenie jeszcze raz. Skończone gry zostaną pominięte, a brakujące zostaną dograne. Wyniki trafiają do nowych katalogów, więc gry z poprzedniej partii zostają nietknięte.

Postęp sprawdzisz, licząc linie z `exit=0` w plikach `pg-qwen-<nr zadania>.out`. Szczegóły pojedynczej gry są w `logs/grid/<nr zadania>/<gra>.log`.

## 3. Co nam odesłać

```bash
tar czf wyniki_qwen27b_2.tar.gz simulation/results/publicgoods_v9.0_stability simulation/results/publicgoods_v9.0_history logs pg-qwen-*.out
```

Wyślij plik dowolną drogą (link do chmury, `scp`). Wyniki prób, czyli katalogi kończące się na `_pilot`, nie są nam potrzebne. Jeśli nie wszystkie gry się udały, odeślij to, co jest.

Rozwiązania typowych problemów (serwer modelu się nie uruchamia, brak pamięci itp.) są w tabeli „Gdy coś nie działa” w `docs/README_klaster_qwen27b.md`.

**Nie zmieniaj ustawień losowości modelu** (temperatury itp.). Powtórzenia mają się różnić wyłącznie losowością samego modelu.

## Dla nas: co jest w tych grach

| orientacja        | alpha | opis słowny | wzór | przykład |
| ----------------- | ----- | ----------- | ---- | -------- |
| egoista           | 0     | g02         | g03  | g04      |
| słaby prosocjalny | 0.4   | g05         | g06  | g07      |
| altruista         | 0.8   | g11         | g12  | g13      |

Wyniki trafią do następujących katalogów:

- **powtórzenia z rozmowami:** `simulation/results/publicgoods_v9.0_stability/gNN_<nazwa>_talk_qwen27b_r1` … `_r5`;
- **gry bez rozmów z pełną historią:** `simulation/results/publicgoods_v9.0_history/gNN_<nazwa>_nocom_qwen27b`, obok tych samych gier Astry, DeepSeeka i Opusa.
