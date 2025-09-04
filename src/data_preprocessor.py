import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self, dataset_path="datasets/Training.csv"):
        self.le = LabelEncoder()
        self.scaler = StandardScaler()
        self.dataset_path = dataset_path

    def load_data(self):
        # Load datasets from datasets/ folder
        self.dataset = pd.read_csv(self.dataset_path)
        self.medications = pd.read_csv("datasets/medications.csv")
        self.sym_des = pd.read_csv("datasets/symtoms_df.csv")
        self.precautions = pd.read_csv("datasets/precautions_df.csv")
        self.workout = pd.read_csv("datasets/workout_df.csv")
        self.description = pd.read_csv("datasets/description.csv")
        self.diets = pd.read_csv("datasets/diets.csv")

        # Store globally for helper functions
        global description, precautions, medications, workout, diets
        description = self.description
        precautions = self.precautions
        medications = self.medications
        workout = self.workout
        diets = self.diets

        self.diseases = self.dataset['prognosis'].unique()
        self.disease_encoder = {disease: idx for idx, disease in enumerate(self.diseases)}

    def preprocess_data(self):
        self.X = self.dataset.drop('prognosis', axis=1)
        self.feature_names = self.X.columns
        y = self.dataset['prognosis'].map(self.disease_encoder)

        X_scaled = self.scaler.fit_transform(self.X)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test, self.feature_names

