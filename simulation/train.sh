#!/bin/bash
#SBATCH --job-name=train_experiment
#SBATCH --output=output.log
#SBATCH --error=error.log
#SBATCH --gres=gpu:1      
#SBATCH --cpus-per-task=3  
#SBATCH --mem=32000M       
#SBATCH --time=05-1:00:00     # DD-HH:MM:SS
#SBATCH --mail-user=email # [MAKE CHANGES HERE]
#SBATCH --mail-type=BEGIN,END,FAIL

# [MAKE CHANGES HERE]
# SOURCEDIR=~/
SOURCEDIR=~/

# Load Python module [NO CHANGES]
module load python/3.10

# Create virtual environment in home directory  [NO CHANGES]
python -m venv ~/env

# Activate the virtual environment  [NO CHANGES]
source ~/env/bin/activate

# Upgrade pip and install requirements [NO CHANGES]
pip install --upgrade pip
pip install -r requirements.txt

# Split data into train/test  [NO CHANGES]
echo "Splitting data into train/test"
python $SOURCEDIR/extract_data.py
if [ $? -ne 0 ]; then 
    echo "Data extraction failed. Exiting."
    exit 1
fi

# Start training  [NO CHANGES]
# run.py --operation both --skip --h 154 --w 206
python $SOURCEDIR/run.py --operation both --skip --h 154 --w 206
