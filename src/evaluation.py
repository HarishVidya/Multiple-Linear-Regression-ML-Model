import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def evaluate(results):

    mae = mean_absolute_error(results["Actual"], results["Predicted"])
    rmse = np.sqrt(mean_squared_error(results["Actual"], results["Predicted"]))
    r2 = r2_score(results["Actual"], results["Predicted"])
    direction_acc = (
        np.sign(results["Actual"]) == np.sign(results["Predicted"])
    ).mean()

    print("\n===== WALK FORWARD RESULTS =====")
    print(f"MAE: {mae:.5f}")
    print(f"RMSE: {rmse:.5f}")
    print(f"R²: {r2:.4f}")
    print(f"Directional Accuracy: {direction_acc:.2%}")

    return mae, rmse, r2, direction_acc
