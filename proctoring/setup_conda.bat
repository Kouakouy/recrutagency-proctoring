@echo off
echo Configuration de l'environnement Conda pour le proctoring...
echo.

REM Vérifier si conda est disponible
conda --version >nul 2>&1
if errorlevel 1 (
    echo ERREUR: Conda n'est pas dans le PATH
    echo Veuillez ajouter Miniconda au PATH ou utiliser Anaconda Prompt
    pause
    exit /b 1
)

echo Conda detecte. Creation de l'environnement...
conda create -n proctoring python=3.9 -y

echo Activation de l'environnement...
call conda activate proctoring

echo Installation des packages scientifiques via conda...
conda install -c conda-forge numpy=1.24.3 scipy=1.11.1 scikit-learn=1.3.0 pillow=10.0.1 -y

echo Installation des packages Python via pip...
pip install Flask==3.1.1 Flask-CORS==6.0.1 opencv-python==4.12.0.88 librosa==0.11.0 soundfile==0.13.1 gunicorn==22.0.0

echo.
echo Installation terminee!
echo.
echo Pour activer l'environnement:
echo   conda activate proctoring
echo.
echo Pour demarrer le service:
echo   python app.py
echo.
pause
