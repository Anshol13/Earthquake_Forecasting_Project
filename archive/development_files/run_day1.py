
from src.data_collection import collect_data
from src.preprocessing import preprocess_data
from src.exploratory_analysis import run_analysis


def main():
    print("=" * 65)
    print("INDIA SEISMIC INTELLIGENCE - DAY 1 PIPELINE")
    print("=" * 65)
    collect_data()
    preprocess_data()
    run_analysis()
    print("\nDay 1 pipeline finished successfully.")


if __name__ == "__main__":
    main()
