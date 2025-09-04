import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

class MedicalAnalyzer:
    def __init__(self, preprocessor, output_dir="analytics"):
        self.preprocessor = preprocessor
        self.output_dir = os.path.join(os.path.dirname(__file__), "..", output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

    def analyze_disease_distribution(self):
        plt.figure(figsize=(10, 6))
        sns.countplot(y=self.preprocessor.dataset['prognosis'], order=self.preprocessor.dataset['prognosis'].value_counts().index)
        plt.title("Disease Distribution")
        plt.xlabel("Count")
        plt.ylabel("Disease")
        save_path = os.path.join(self.output_dir, "disease_distribution.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"✅ Saved -> {save_path}")

    def analyze_symptom_correlation(self):
        corr = self.preprocessor.dataset.drop("prognosis", axis=1).corr()
        plt.figure(figsize=(12, 8))
        sns.heatmap(corr, cmap="coolwarm")
        plt.title("Symptom Correlation Heatmap")
        save_path = os.path.join(self.output_dir, "symptom_correlation.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"✅ Saved -> {save_path}")

    def analyze_model_performance(self, history):
        plt.figure(figsize=(10, 5))
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title("Model Training Performance")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        save_path = os.path.join(self.output_dir, "model_performance.png")
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"✅ Saved -> {save_path}")
