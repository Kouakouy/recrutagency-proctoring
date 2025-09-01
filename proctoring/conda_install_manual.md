# Installation manuelle avec Conda

## Étape 1: Ouvrir Anaconda Prompt
- Démarrer → Anaconda Prompt (Miniconda3)
- Naviguer vers le dossier du projet: `cd C:\xampp\htdocs\recrutagency\proctoring`

## Étape 2: Créer l'environnement
```bash
conda create -n proctoring python=3.9 -y
conda activate proctoring
```

## Étape 3: Installer les packages scientifiques via conda
```bash
# Packages de base
conda install -c conda-forge numpy=1.24.3 -y
conda install -c conda-forge scipy=1.11.1 -y
conda install -c conda-forge scikit-learn=1.3.0 -y
conda install -c conda-forge pillow=10.0.1 -y

# Ou en une seule commande:
conda install -c conda-forge numpy=1.24.3 scipy=1.11.1 scikit-learn=1.3.0 pillow=10.0.1 -y
```

## Étape 4: Installer les packages Python via pip
```bash
pip install Flask==3.1.1
pip install Flask-CORS==6.0.1
pip install opencv-python==4.12.0.88
pip install librosa==0.11.0
pip install soundfile==0.13.1
pip install gunicorn==22.0.0
```

## Étape 5: Vérifier l'installation
```bash
python -c "import cv2; import numpy; import scipy; import sklearn; import librosa; print('✅ Tous les packages sont installés!')"
```

## Étape 6: Démarrer le service
```bash
python app.py
```

## Commandes utiles
```bash
# Lister les environnements
conda env list

# Activer l'environnement
conda activate proctoring

# Désactiver l'environnement
conda deactivate

# Supprimer l'environnement si nécessaire
conda env remove -n proctoring
```
