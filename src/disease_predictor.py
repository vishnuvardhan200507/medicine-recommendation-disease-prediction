from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

class DiseasePredictor:
    def __init__(self, input_dim, num_classes):
        self.model = self.build_model(input_dim, num_classes)

    def build_model(self, input_dim, num_classes):
        model = Sequential([
            Dense(256, activation='relu', input_dim=input_dim),
            Dropout(0.3),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model

    def train(self, X_train, y_train, X_test, y_test):
        return self.model.fit(X_train, y_train,
                              validation_data=(X_test, y_test),
                              epochs=50,
                              batch_size=32,
                              verbose=1)
