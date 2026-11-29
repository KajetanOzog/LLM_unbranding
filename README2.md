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