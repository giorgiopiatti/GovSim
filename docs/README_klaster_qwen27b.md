# Uruchomienie eksperymentów na Qwen 27B na klastrze

**Co uruchamiasz:** symulację, w której 5 agentów (modeli językowych) gra przez 12 miesięcy w grę
ekonomiczną. Do zagrania są **62 gry**. Jedno zadanie w kolejce uruchamia na GPU serwer modelu
([vLLM](https://docs.vllm.ai)) i gra 10 gier naraz. Nie potrzebujesz kluczy API ani żadnych kont.

|             |                                                                                    |
| ----------- | ---------------------------------------------------------------------------------- |
| harmonogram | SLURM                                                                              |
| GPU         | 1 karta NVIDIA, **co najmniej 48 GB**, najlepiej 80 GB lub więcej (H100, A100)     |
| RAM / CPU   | 96 GB, 16 rdzeni                                                                   |
| dysk        | ok. 60 GB                                                                          |
| czas        | szacujemy 2–3 dni na jednej H100; dokładniej powie gra próbna                      |

Karta ma mniej niż 48 GB? Użyj wersji z Ollamą: [README_klaster_qwen27b_ollama.md](README_klaster_qwen27b_ollama.md),
ale najpierw daj nam znać, bo to inna wersja modelu.

## 1. Instalacja (raz, na węźle z internetem)

```bash
git clone --recurse-submodules https://github.com/Filpus/Aggents-empathy-parrametrisation.git
cd Aggents-empathy-parrametrisation
pip install --user uv            # jeśli nie ma polecenia uv
bash scripts/setup_cluster.sh    # pobiera ok. 50 GB
```

Na końcu powinno pojawić się `SETUP FINISHED`. Jeśli węzeł logowania nie ma GPU, podaj wersję CUDA
klastra, np. `TORCH_BACKEND=cu128 bash scripts/setup_cluster.sh`.

## 2. Dopasowanie zadania

Otwórz `scripts/slurm_grid_vllm.sh` i popraw linie `#SBATCH` na początku: zwykle trzeba dopisać
partycję i konto (`--partition`, `--account`), a czasem zmienić sposób prośby o GPU i limit czasu.

## 3. Próba (dwie gry po 2 miesiące)

```bash
PILOT=1 sbatch --time=04:00:00 scripts/slurm_grid_vllm.sh
```

Na końcu pliku `pg-qwen-<nr zadania>.out` powinno być `QUEUE FINISHED: 0 game(s) failed or incomplete`.
**Prześlij nam wyniki próby, zanim puścisz całość** (sprawdzimy odpowiedzi modelu i czas gry):

```bash
tar czf proba_qwen.tar.gz simulation/results/publicgoods_v9.0_pilot logs pg-qwen-*.out
```

## 4. Cała siatka

```bash
sbatch scripts/slurm_grid_vllm.sh
```

- **Zadanie przerwane albo skończył się czas?** Wyślij to samo polecenie jeszcze raz. Skończone gry
  zostaną pominięte, a przerwane zaczną się od nowa.
- **Postęp** (na końcu ma być `done 62`):

  ```bash
  .venv/bin/python scripts/run_grid.py --model vllm-Qwen/Qwen3.6-27B-FP8=qwen27b --status
  ```

- **Kilka zadań naraz** jest możliwe, jeśli nie mają wspólnych gier, np.
  `GAMES=1-15 sbatch scripts/slurm_grid_vllm.sh` i `GAMES=16-31 sbatch scripts/slurm_grid_vllm.sh`.

### Powtórka gier bez rozmów z pełną historią

W pierwszej serii gier bez rozmów agenci widzieli tylko wyniki ostatniego miesiąca. Z `FULL_HISTORY=1`
widzą wyniki wszystkich poprzednich miesięcy i swój ostatni plan:

```bash
git pull && git submodule update --init
FULL_HISTORY=1 PILOT=1 sbatch --time=04:00:00 scripts/slurm_grid_vllm.sh   # próba: jedna gra, 2 miesiące
FULL_HISTORY=1 sbatch scripts/slurm_grid_vllm.sh                           # 31 gier
```

Wyniki trafiają do osobnego katalogu `simulation/results/publicgoods_v9.0_history` (próba:
`publicgoods_v9.0_history_pilot`), więc gry z pierwszej serii zostają nietknięte. Sprawdź początek pliku
`pg-qwen-<nr zadania>.out`: ma tam być `full history: 1`. Jeśli jest `0`, klaster nie przekazał zmiennej: użyj
`sbatch --export=ALL,FULL_HISTORY=1 scripts/slurm_grid_vllm.sh`. Ta opcja działa tylko bez
rozmów: przy `VARIANTS=talk` zadanie od razu się zatrzyma. Do odesłania: ten sam zestaw co niżej,
ale z katalogiem `publicgoods_v9.0_history`.

### Powtórzenia tej samej gry (test stałości)

`REPEATS` gra każdą wybraną grę kilka razy, a `SERIES` zapisuje wyniki do osobnej serii, żeby nie
mieszały się z główną siatką. Wszystkie powtórzenia grają naraz na jednym serwerze modelu:

```bash
VARIANTS=talk REPEATS=10 SERIES=v9.0_stability PILOT=1 sbatch --time=04:00:00 scripts/slurm_grid_vllm.sh  # próba: gra 31, 2 miesiące
GAMES=29 VARIANTS=talk REPEATS=10 SERIES=v9.0_stability sbatch scripts/slurm_grid_vllm.sh
```

Wyniki trafiają do `simulation/results/publicgoods_v9.0_stability/g29_oneofeach_sentence_talk_qwen27b_r1`
… `_r10` (próba: `publicgoods_v9.0_stability_pilot`). Na początku pliku `pg-qwen-<nr zadania>.out` ma być
`result series: publicgoods_v9.0_stability` i `repeats: 10`. Jeśli zadanie nie zmieści się w limicie czasu,
wyślij to samo polecenie jeszcze raz, **z tymi samymi** `REPEATS`, `SERIES` i `LABEL`: dokończy brakujące
powtórzenia. `SERIES` piszemy bez przedrostka `publicgoods_`. Do odesłania: ten sam zestaw co niżej, ale z
katalogiem serii z `SERIES`.

## 5. Co nam odesłać

```bash
tar czf wyniki_qwen27b.tar.gz simulation/results/publicgoods_v9.0 logs pg-qwen-*.out
```

Wyślij plik dowolną drogą (link do chmury, `scp`). Jeśli nie wszystkie gry się udały, odeślij to, co jest.

## Gdy coś nie działa

| objaw                                                | co zrobić                                                                                   |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `THE MODEL SERVER STOPPED`                           | powód jest wypisany pod spodem i w `logs/slurm/vllm-<nr>.log`                               |
| `out of memory` / `No available memory for the cache` | za mała karta: spróbuj dwóch, `GPUS=2 sbatch --gres=gpu:2 scripts/slurm_grid_vllm.sh`       |
| błąd wersji CUDA przy starcie serwera                | usuń `.venv-vllm` i powtórz krok 1 z właściwym `TORCH_BACKEND`                              |
| `exit=1` przy jednej grze                            | szczegóły w `logs/grid/<nr zadania>/<gra>.log`                                              |
| `GAMES`, `PILOT`, `FULL_HISTORY`, `REPEATS` albo `SERIES` zignorowane | klaster nie przekazuje zmiennych: `sbatch --export=ALL,PILOT=1 scripts/slurm_grid_vllm.sh`  |

Zmienne, które można podać przed `sbatch`: `GAMES` (np. `1-10` albo `3,7`), `VARIANTS` (`talk,nocom`),
`CONCURRENT` (gry naraz, domyślnie 10), `GPUS` (domyślnie 1), `MODEL`, `FULL_HISTORY` (`1` = pełna historia, tylko bez rozmów),
`REPEATS` (ile razy zagrać każdą grę, 1–99, domyślnie 1), `SERIES` (nazwa serii wyników, np. `v9.0_stability`).

**Nie zmieniaj ustawień losowości modelu** (temperatura itp.): celowo używamy domyślnych od producenta.

W razie pytań pisz do nas: wolimy odpowiedzieć na pytanie niż stracić kilka dni kolejki.
