#!/usr/bin/env python3
"""
Microservice Flask pour l'analyse proctoring
Analyse vidéo et audio pour détecter les anomalies
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import json
import logging
from datetime import datetime
import os
import tempfile
import wave
import struct
from typing import Dict, List, Tuple, Optional
import threading
import time

def clean_for_json(obj):
    """Nettoie un objet pour la sérialisation JSON en convertissant les types numpy"""
    if isinstance(obj, dict):
        return {key: clean_for_json(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [clean_for_json(item) for item in obj]
    elif hasattr(obj, 'item'):  # numpy scalars
        return obj.item()
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('proctoring.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Autoriser les requêtes cross-origin

# Configuration
CONFIG = {
    'FACE_DETECTION_CONFIDENCE': 0.5,
    'MULTIPLE_FACES_THRESHOLD': 2,
    'FACE_ORIENTATION_THRESHOLD': 30,
    'AUDIO_ANALYSIS_INTERVAL': 1.0,  # secondes
    'MAX_IMAGE_SIZE': (640, 480),
    'TEMP_DIR': '/tmp/proctoring'
}

# Créer le répertoire temporaire
os.makedirs(CONFIG['TEMP_DIR'], exist_ok=True)

class ProctoringAnalyzer:
    """Classe principale pour l'analyse proctoring"""
    
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Charger le modèle de détection de visage plus avancé si disponible
        try:
            self.face_detector = cv2.dnn.readNetFromCaffe(
                'models/deploy.prototxt',
                'models/res10_300x300_ssd_iter_140000.caffemodel'
            )
            self.use_dnn = True
        except:
            logger.warning("Modèle DNN non disponible, utilisation du cascade classifier")
            self.use_dnn = False
    
    def analyze_image(self, image_data: str) -> Dict:
        """
        Analyse une image pour détecter les anomalies
        
        Args:
            image_data: Image encodée en base64
            
        Returns:
            Dict contenant les résultats de l'analyse
        """
        try:
            # Décoder l'image
            image_bytes = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return {'error': 'Impossible de décoder l\'image'}
            
            # Redimensionner l'image pour optimiser les performances
            image = cv2.resize(image, CONFIG['MAX_IMAGE_SIZE'])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            results = {
                'timestamp': datetime.now().isoformat(),
                'anomalies': [],
                'face_count': 0,
                'face_orientations': [],
                'credibility_score': 100.0
            }
            
            # Détection de visages
            faces = self.detect_faces(gray, image)
            results['face_count'] = int(len(faces))  # Convertir en int natif
            
            # Analyser chaque visage détecté
            for face in faces:
                face_analysis = self.analyze_face(gray, image, face)
                results['face_orientations'].append(face_analysis)
            
            # Détecter les anomalies
            anomalies = self.detect_anomalies(results)
            results['anomalies'] = anomalies
            
            # Calculer le score de crédibilité
            results['credibility_score'] = float(self.calculate_credibility_score(results))  # Convertir en float natif
            
            return results
            
        except Exception as e:
            logger.error(f"Erreur lors de l'analyse d'image: {str(e)}")
            return {'error': str(e)}
    
    def detect_faces(self, gray: np.ndarray, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Détecte les visages dans l'image"""
        if self.use_dnn:
            return self.detect_faces_dnn(image)
        else:
            return self.detect_faces_cascade(gray)
    
    def detect_faces_cascade(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Détection de visages avec cascade classifier"""
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        # Convertir en int natif pour éviter les problèmes de sérialisation
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    
    def detect_faces_dnn(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Détection de visages avec DNN (plus précis)"""
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        
        self.face_detector.setInput(blob)
        detections = self.face_detector.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > CONFIG['FACE_DETECTION_CONFIDENCE']:
                box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
                x, y, w, h = box.astype(int)
                # Convertir en int natif pour éviter les problèmes de sérialisation
                faces.append((int(x), int(y), int(w), int(h)))
        
        return faces
    
    def analyze_face(self, gray: np.ndarray, image: np.ndarray, face: Tuple[int, int, int, int]) -> Dict:
        """Analyse un visage détecté"""
        x, y, w, h = face
        face_roi = gray[y:y+h, x:x+w]
        
        # Détection des yeux
        eyes = self.eye_cascade.detectMultiScale(face_roi)
        
        # Estimation de l'orientation du visage
        orientation = self.estimate_face_orientation(face_roi, eyes)
        
        return {
            'position': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)},  # Convertir en int natif
            'eyes_count': int(len(eyes)),  # Convertir en int natif
            'orientation': orientation,
            'confidence': float(0.8)  # Convertir en float natif
        }
    
    def estimate_face_orientation(self, face_roi: np.ndarray, eyes: List[Tuple[int, int, int, int]]) -> str:
        """Estime l'orientation du visage basée sur la position des yeux"""
        if len(eyes) < 2:
            return 'unknown'
        
        # Calculer la distance entre les yeux
        eye_centers = [(x + w//2, y + h//2) for (x, y, w, h) in eyes[:2]]
        eye_distance = abs(eye_centers[0][0] - eye_centers[1][0])
        
        # Analyser la symétrie
        face_width = face_roi.shape[1]
        expected_eye_distance = face_width * 0.3  # Distance typique entre les yeux
        
        if abs(eye_distance - expected_eye_distance) > CONFIG['FACE_ORIENTATION_THRESHOLD']:
            return 'tilted'
        else:
            return 'frontal'
    
    def detect_anomalies(self, results: Dict) -> List[Dict]:
        """Détecte les anomalies basées sur les résultats d'analyse"""
        anomalies = []
        
        # Anomalie: Pas de visage détecté
        if results['face_count'] == 0:
            anomalies.append({
                'type': 'pas_de_visage',
                'severity': 'elevee',
                'description': 'Aucun visage détecté dans l\'image',
                'timestamp': results['timestamp']
            })
        
        # Anomalie: Plusieurs visages détectés
        elif results['face_count'] > CONFIG['MULTIPLE_FACES_THRESHOLD']:
            anomalies.append({
                'type': 'plusieurs_visages',
                'severity': 'moyenne',
                'description': f'{results["face_count"]} visages détectés',
                'timestamp': results['timestamp']
            })
        
        # Anomalie: Visage incliné
        for face_analysis in results['face_orientations']:
            if face_analysis['orientation'] == 'tilted':
                anomalies.append({
                    'type': 'visage_incline',
                    'severity': 'faible',
                    'description': 'Visage détecté avec une orientation anormale',
                    'timestamp': results['timestamp']
                })
        
        return anomalies
    
    def calculate_credibility_score(self, results: Dict) -> float:
        """Calcule un score de crédibilité basé sur les anomalies"""
        base_score = 100.0
        
        # Pénalités pour les anomalies
        penalties = {
            'pas_de_visage': 50.0,
            'plusieurs_visages': 30.0,
            'visage_incline': 10.0
        }
        
        for anomaly in results['anomalies']:
            penalty = penalties.get(anomaly['type'], 5.0)
            base_score -= penalty
        
        return max(0.0, base_score)
    
    def analyze_audio(self, audio_data: str) -> Dict:
        """
        Analyse audio pour détecter les conversations
        
        Args:
            audio_data: Données audio encodées en base64
            
        Returns:
            Dict contenant les résultats de l'analyse audio
        """
        try:
            # Décoder l'audio
            audio_bytes = base64.b64decode(audio_data)
            
            # Sauvegarder temporairement
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False, dir=CONFIG['TEMP_DIR']) as temp_file:
                temp_file.write(audio_bytes)
                temp_path = temp_file.name
            
            # Analyser l'audio
            analysis = self.analyze_audio_file(temp_path)
            
            # Nettoyer
            os.unlink(temp_path)
            
            return analysis
            
        except Exception as e:
            logger.error(f"Erreur lors de l'analyse audio: {str(e)}")
            return {'error': str(e)}
    
    def analyze_audio_file(self, file_path: str) -> Dict:
        """Analyse un fichier audio"""
        try:
            with wave.open(file_path, 'rb') as wav_file:
                # Paramètres audio
                frames = wav_file.readframes(wav_file.getnframes())
                sample_rate = wav_file.getframerate()
                channels = wav_file.getnchannels()
                sample_width = wav_file.getsampwidth()
                
                # Convertir en array numpy
                audio_data = struct.unpack(f'{len(frames)//sample_width}h', frames)
                audio_array = np.array(audio_data)
                
                # Analyse simple du volume et de la fréquence
                volume = np.abs(audio_array).mean()
                frequency_analysis = self.analyze_frequency(audio_array, sample_rate)
                
                # Détection de conversation (basique)
                conversation_detected = self.detect_conversation(audio_array, sample_rate)
                
                return {
                    'timestamp': datetime.now().isoformat(),
                    'volume': float(volume),
                    'frequency_analysis': frequency_analysis,
                    'conversation_detected': conversation_detected,
                    'anomalies': []
                }
                
        except Exception as e:
            logger.error(f"Erreur lors de l'analyse du fichier audio: {str(e)}")
            return {'error': str(e)}
    
    def analyze_frequency(self, audio_data: np.ndarray, sample_rate: int) -> Dict:
        """Analyse fréquentielle basique"""
        # FFT pour analyser les fréquences
        fft = np.fft.fft(audio_data)
        frequencies = np.fft.fftfreq(len(audio_data), 1/sample_rate)
        
        # Fréquences dominantes
        dominant_freq = frequencies[np.argmax(np.abs(fft))]
        
        return {
            'dominant_frequency': float(dominant_freq),
            'frequency_range': {
                'min': float(frequencies.min()),
                'max': float(frequencies.max())
            }
        }
    
    def detect_conversation(self, audio_data: np.ndarray, sample_rate: int) -> bool:
        """Détection basique de conversation"""
        # Analyse du volume et des patterns
        volume_threshold = np.abs(audio_data).std() * 2
        
        # Détection de patterns de parole (simplifié)
        # En réalité, cela nécessiterait un modèle ML plus sophistiqué
        return np.abs(audio_data).mean() > volume_threshold

# Instance globale de l'analyseur
analyzer = ProctoringAnalyzer()

@app.route('/health', methods=['GET'])
def health_check():
    """Point de terminaison de santé"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })

@app.route('/analyze/image', methods=['POST'])
def analyze_image():
    """Analyse une image pour le proctoring"""
    try:
        data = request.get_json()
        
        if not data or 'image' not in data:
            return jsonify({'error': 'Données d\'image manquantes'}), 400
        
        image_data = data['image']
        session_id = data.get('session_id', 'unknown')
        
        logger.info(f"Analyse d'image pour la session {session_id}")
        
        # Analyser l'image
        results = analyzer.analyze_image(image_data)
        
        if 'error' in results:
            return jsonify(results), 400
        
        # Nettoyer les résultats pour la sérialisation JSON
        clean_results = clean_for_json(results)
        
        logger.info(f"Analyse terminée pour la session {session_id}: {len(clean_results['anomalies'])} anomalies")
        
        return jsonify(clean_results)
        
    except Exception as e:
        logger.error(f"Erreur lors de l'analyse d'image: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/analyze/audio', methods=['POST'])
def analyze_audio():
    """Analyse audio pour le proctoring"""
    try:
        data = request.get_json()
        
        if not data or 'audio' not in data:
            return jsonify({'error': 'Données audio manquantes'}), 400
        
        audio_data = data['audio']
        session_id = data.get('session_id', 'unknown')
        
        logger.info(f"Analyse audio pour la session {session_id}")
        
        # Analyser l'audio
        results = analyzer.analyze_audio(audio_data)
        
        if 'error' in results:
            return jsonify(results), 400
        
        # Ajouter des anomalies si conversation détectée
        if results.get('conversation_detected', False):
            results['anomalies'] = [{
                'type': 'conversation_detectee',
                'severity': 'moyenne',
                'description': 'Conversation détectée dans l\'audio',
                'timestamp': results['timestamp']
            }]
        
        logger.info(f"Analyse audio terminée pour la session {session_id}")
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Erreur lors de l'analyse audio: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/analyze/combined', methods=['POST'])
def analyze_combined():
    """Analyse combinée image + audio"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'Données manquantes'}), 400
        
        session_id = data.get('session_id', 'unknown')
        results = {
            'timestamp': datetime.now().isoformat(),
            'session_id': session_id,
            'image_analysis': None,
            'audio_analysis': None,
            'combined_anomalies': [],
            'credibility_score': 100.0
        }
        
        # Analyser l'image si fournie
        if 'image' in data:
            image_results = analyzer.analyze_image(data['image'])
            if 'error' not in image_results:
                results['image_analysis'] = image_results
                results['combined_anomalies'].extend(image_results.get('anomalies', []))
        
        # Analyser l'audio si fourni
        if 'audio' in data:
            audio_results = analyzer.analyze_audio(data['audio'])
            if 'error' not in audio_results:
                results['audio_analysis'] = audio_results
                results['combined_anomalies'].extend(audio_results.get('anomalies', []))
        
        # Calculer le score de crédibilité combiné
        results['credibility_score'] = analyzer.calculate_credibility_score(results)
        
        logger.info(f"Analyse combinée terminée pour la session {session_id}: {len(results['combined_anomalies'])} anomalies")
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Erreur lors de l'analyse combinée: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint non trouvé'}), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Erreur interne: {str(error)}")
    return jsonify({'error': 'Erreur interne du serveur'}), 500

if __name__ == '__main__':
    logger.info("Démarrage du microservice de proctoring...")
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )
