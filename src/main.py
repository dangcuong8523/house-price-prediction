from src.data_loader import load_data, preprocess
from src.model import train
from src.evaluate import evaluate
import joblib

def main():
    df = load_data("data/train.csv")

    df = preprocess(df)  # 🔥 QUAN TRỌNG

    model, scaler, X_test, y_test = train(df)

    evaluate(model, X_test, y_test)

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")

if __name__ == "__main__":
    main()
