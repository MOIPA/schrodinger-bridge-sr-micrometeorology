#!/bin/bash -l
# les100m · 配对块 bootstrap(需 y0/a1/a2 三份 perhour.npz 已就绪)
#SBATCH -J les100m_boot
#SBATCH -p main
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /data/users/tangziqing/sbr/sidequest_les100m/logs/bootstrap.out

cd /data/users/tangziqing/sbr
module load python/ml-2026.10
python sidequest_les100m/scripts/72_bootstrap.py --n_boot 2000 --seed 0
