## CFD Simulation Training Instructions

This setup runs only the CFD simulation datasets.
It is configured to run 1600, 3200, and 6400 datasetes

IMPORTANT: All required files should be in the same directory.

## Changes You Need to Make

All modifications should be made only in the "train.sh" file.

1. Open "train.sh"
2. Locate the lines marked [MAKE CHANGES HERE] and edit them:

```bash
#SBATCH --mail-user=usernamej@  # [MAKE CHANGES HERE]
#SOURCEDIR=~/
```

- Replace the email with your own for job notifications.
- Update "SOURCEDIR" to your project path

Submitting the Job
After making the changes:

```bash
sbatch train.sh
```
