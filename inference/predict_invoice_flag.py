import joblib
import pandas as pd
from pathlib import Path


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "predict_flag_invoice.pkl"


def load_model(model_path: str = MODEL_PATH):
    """
    Load trained invoice flag classification model.
    """
    with open(model_path, "rb") as f:
        model = joblib.load(f)
    return model


def predict_invoice_flag(input_data: dict):
    """
    Predict invoice flag for new vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame with predicted flag
    """

    model = load_model()

    input_df = pd.DataFrame(input_data)

    input_df["Predicted_Flag"] = model.predict(input_df)

    return input_df


if __name__ == "__main__":

    sample_data = {
       "invoice_quantity": [120],
        "invoice_dollars": [4500],
        "Freight": [300],
        "total_item_quantity": [118],
        "total_item_dollars": [4450]
    }

    result = predict_invoice_flag(sample_data)
    print(result)