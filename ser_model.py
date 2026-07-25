import os
import wave
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Configuration
DATASET_PATH = "./audio_dataset"  
RAVDESS_EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

def extract_simple_features(file_path):
    """
    Safely extract raw audio statistics (mean, std of amplitude) using standard wave module
    without triggering C-library segmentation faults.
    """
    try:
        with wave.open(file_path, 'rb') as wav_file:
            frames = wav_file.readframes(-1)
            audio_data = np.frombuffer(frames, dtype=np.int16)
            
            if len(audio_data) == 0:
                return None
                
            # Compute safe statistical features
            features = [
                np.mean(audio_data),
                np.std(audio_data),
                np.max(audio_data),
                np.min(audio_data),
                np.sqrt(np.mean(audio_data**2)) # RMS energy
            ]
            return np.array(features)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def load_dataset(dataset_path):
    features = []
    labels = []
    actors = ["Actor_01", "Actor_02"]
    
    for actor in actors:
        actor_dir = os.path.join(dataset_path, actor)
        if not os.path.exists(actor_dir):
            continue
            
        print(f"Loading files from: {actor}")
        for file in os.listdir(actor_dir):
            if file.endswith('.wav'):
                parts = file.split("-")
                if len(parts) >= 3:
                    emotion_code = parts[2]
                    if emotion_code in RAVDESS_EMOTIONS:
                        emotion_label = RAVDESS_EMOTIONS[emotion_code]
                        file_path = os.path.join(actor_dir, file)
                        
                        feat = extract_simple_features(file_path)
                        if feat is not None:
                            features.append(feat)
                            labels.append(emotion_label)
                            
    return np.array(features), np.array(labels)

# 1. Load Data
print("Extracting features safely...")
X, y = load_dataset(DATASET_PATH)

if len(X) == 0:
    raise ValueError("No audio files found. Check your folder paths.")

print(f"Dataset shape: {X.shape}")

# 2. Encode Labels & Split
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# 3. Train a Robust Classifier (Random Forest avoids TF/Librosa segfaults)
print("Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"\nModel Accuracy: {acc * 100:.2f}%\n")
print(classification_report(y_test, preds, target_names=label_encoder.classes_))

# ==========================================
# INFERENCE FUNCTION FOR NEW AUDIO FILES
# ==========================================
def predict_emotion(audio_file_path):
    feat = extract_simple_features(audio_file_path)
    if feat is None:
        return "Error processing audio."
    
    feat = feat.reshape(1, -1)
    pred_encoded = model.predict(feat)
    pred_emotion = label_encoder.inverse_transform(pred_encoded)[0]
    
    print(f"\n--- Inference Result ---")
    print(f"File: {audio_file_path}")
    print(f"Predicted Emotion: {pred_emotion.upper()}")
    return pred_emotion

# Test inference:
predict_emotion("./audio_dataset/Actor_01/03-01-07-02-02-02-01.wav")