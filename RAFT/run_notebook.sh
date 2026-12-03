#!/usr/bin/env bash
#SBATCH -p academic
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -C A30
#SBATCH -t 48:00:00
#SBATCH --mem 32G
#SBATCH --job-name="P3"
# Load Conda
module load miniconda3

# Initialize Conda for this shell
source "$(conda info --base)/etc/profile.d/conda.sh"

# Activate your environment
conda activate raft

# Move to the directory where sbatch was submitted
cd "$SLURM_SUBMIT_DIR"

# Debugging information
echo "Running on: $(hostname)"
echo "Python: $(which python)"
python --version
nvidia-smi

# Execute notebook and save results to a new file
jupyter nbconvert --to notebook --execute MQP_RAFT_PIV_comparison.ipynb --output executed_notebook.ipynb