#SBATCH --partition=plgrid-gpu-a100 
lub
#SBATCH --partition=plgrid-gpu-gh200

### Środowisko:
```bash
sbatch scripts/pull_container.sbatch
sbatch scripts/download_model.sbatch
```

### Oduczanie modeli - open unlearning:
```bash
sbatch scripts/setup_open_unlearning_env.sbatch
```
##### Walidacja
W `scripts/submit_unlearn_grid.sh` ustaw model, metodę, marki i parametry.
```bash
bash scripts/submit_unlearn_grid.sh
```
Odpowiedzi będą w: `results/validation/<model>/<metoda>/<marka>/`.
