import os
import numpy as np
import pickle
from src.data_preprocessor import DataPreprocessor
from src.disease_predictor import DiseasePredictor
from src.medicine_recommender import MedicineRecommender
from src.analytics import MedicalAnalyzer


def main():
    # ========================
    # INITIAL SETUP
    # ========================
    os.makedirs("models", exist_ok=True)  # Ensure models folder exists

    print("🔄 Loading and preprocessing data...")
    preprocessor = DataPreprocessor()
    preprocessor.load_data()

    analyzer = MedicalAnalyzer(preprocessor)
    analyzer.analyze_disease_distribution()
    analyzer.analyze_symptom_correlation()

    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess_data()

    # ========================
    # TRAIN DISEASE PREDICTOR
    # ========================
    print("\n🧠 Training disease predictor...")
    disease_predictor = DiseasePredictor(len(feature_names), len(preprocessor.diseases))
    history = disease_predictor.train(X_train, y_train, X_test, y_test)

    analyzer.analyze_model_performance(history)

    # ========================
    # TRAIN MEDICINE RECOMMENDER
    # ========================
    print("\n💊 Training medicine recommender...")
    med_list = sorted(preprocessor.medications['Medication'].unique())
    med_mapping = {med: i for i, med in enumerate(med_list)}

    disease_med_matrix = []
    for disease in preprocessor.diseases:
        med_vector = np.zeros(len(med_list))
        meds = preprocessor.medications[
            preprocessor.medications['Disease'] == disease
        ]['Medication'].values
        for med in meds:
            med_vector[med_mapping[med]] = 1
        disease_med_matrix.append(med_vector)

    disease_med_matrix = np.array(disease_med_matrix)
    disease_vectors = np.eye(len(preprocessor.diseases))

    medicine_recommender = MedicineRecommender(len(preprocessor.diseases), len(med_list))
    medicine_recommender.model.fit(
        disease_vectors, disease_med_matrix, epochs=20, batch_size=8, verbose=1
    )

    # ========================
    # SAVE TRAINED MODELS
    # ========================
    print("\n💾 Saving trained models...")

    # Save disease predictor NN
    disease_predictor.model.save("models/disease_predictor.h5")
    print("✅ Saved -> models/disease_predictor.h5")

    # Save medicine recommender NN
    medicine_recommender.model.save("models/medicine_recommender.h5")
    print("✅ Saved -> models/medicine_recommender.h5")

    # Save preprocessing objects
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(preprocessor.scaler, f)
    print("✅ Saved -> models/scaler.pkl")

    with open("models/disease_encoder.pkl", "wb") as f:
        pickle.dump(preprocessor.disease_encoder, f)
    print("✅ Saved -> models/disease_encoder.pkl")

    print("\n🎉 Training complete! Models are ready in the 'models/' folder.")


if __name__ == "__main__":
    main()
