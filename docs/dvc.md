# Simulation results with DVC

Run outputs (`simulation/results/**`) are not stored in git. Git keeps only small pointer files
(`<group>.dvc`: hash, size, file count); the data lives in a DVC remote on a Google Shared Drive
(folder `dvc-store`), accessed with a shared Google service account.

## One-time setup

1. Install DVC with Google Drive support. The current PyDrive2/oauth2client stack needs these pins
   (newer pyOpenSSL/cryptography break service-account auth with `GEN_EMAIL` / `crypto.sign` errors):

   ```bash
   pip install "dvc[gdrive]" "pyopenssl==24.2.1" "cryptography>=42,<44"
   # or, isolated: uv tool install "dvc[gdrive]" --with "pyopenssl==24.2.1" --with "cryptography>=42,<44"
   ```

2. Get the service-account key file (JSON) from Mateusz through a private channel. Never commit it.
   Store it outside the repo, e.g. `~/.config/dvc/agents-empathy-sa.json`
   (Windows: `%USERPROFILE%\.config\dvc\agents-empathy-sa.json`).

3. Point your local DVC config at the key (writes `.dvc/config.local`, which git ignores):

   ```bash
   dvc remote modify --local gdrive gdrive_service_account_json_file_path <path-to-key.json>
   ```

## Daily use

```bash
dvc pull                                               # all result groups
dvc pull simulation/results/sheep_v7.0/alpha_050.dvc   # one group
```

After a new run (one group = one experiment condition directory):

```bash
dvc add simulation/results/<experiment>/<group>
dvc push
git add simulation/results/<experiment>/<group>.dvc
git commit -m "Add results: <experiment>/<group>"
```

Check what is out of sync: `dvc status -c`.

## Notes

- Never edit files inside a tracked group in place without `dvc add` again; otherwise the `.dvc` pointer
  and the data disagree (`dvc status` shows it).
- `.gitignore` ignores everything under `simulation/results/` except `*.dvc` and `.gitignore` files.
- The remote folder is content-addressed (files named by hash); browse results through `dvc pull`, not Drive.
