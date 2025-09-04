import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, Input

class MedicineRecommender:
    def __init__(self, disease_dim, num_medicines):
        self.model = self.build_model(disease_dim, num_medicines)

    def build_model(self, disease_dim, num_medicines):
        disease_input = Input(shape=(disease_dim,))
        x = Dense(128, activation='relu')(disease_input)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dense(num_medicines, activation='sigmoid')(x)

        model = Model(inputs=disease_input, outputs=x)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
