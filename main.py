from src.data_loader import download_data
from src.feature_engineering import create_monthly_returns, create_lagged_features
from src.walk_forward import walk_forward_validation
from src.evaluation import evaluate

def main():

    data = download_data()
    monthly_returns = create_monthly_returns(data)

    X, y = create_lagged_features(monthly_returns)

    results = walk_forward_validation(X, y)

    evaluate(results)

if __name__ == "__main__":
    main()
