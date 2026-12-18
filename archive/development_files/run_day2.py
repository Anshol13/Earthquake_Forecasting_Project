from src.forecast_dataset import build_dataset
from src.model_training import main as train_models

if __name__ == "__main__":
    print("=" * 65)
    print("INDIA SEISMIC INTELLIGENCE - DAY 2")
    print("=" * 65)
    build_dataset()
    train_models()
    print("\nDay 2 pipeline completed.")
