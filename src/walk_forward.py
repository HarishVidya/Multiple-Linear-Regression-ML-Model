import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from src.model import build_model

def walk_forward_validation(X, y, start_train_size=36, epochs=50):

    predictions = []
    actuals = []
    dates = []

    for i in range(start_train_size, len(X)):

        tf.keras.backend.clear_session()

        X_train = X.iloc[:i]
        y_train = y.iloc[:i]

        X_test = X.iloc[i:i+1]
        y_test = y.iloc[i:i+1]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = build_model(X_train_scaled.shape[1])

        model.fit(
            X_train_scaled,
            y_train.values.reshape(-1,1),
            epochs=epochs,
            verbose=0
        )

        pred = model.predict(X_test_scaled, verbose=0)[0][0]

        predictions.append(pred)
        actuals.append(y_test.values[0])
        dates.append(y_test.index[0])

    results = pd.DataFrame({
        "Actual": actuals,
        "Predicted": predictions
    }, index=dates)

    return results
