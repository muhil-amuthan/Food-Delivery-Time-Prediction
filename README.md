# Food delivery time prediction

Estimate delivery time in minutes and compare two ways to make that prediction. The training script fits linear regression and a decision tree on the same split, then saves the model with the higher test R² for the Streamlit app.

[Streamlit demo](https://food-delivery-time-prediction-0728.streamlit.app/) · [Project report](Project_Report.pdf) · [Dataset](Food_Delivery_Times.csv)

## Run the estimator

The repository includes a saved model and category encoders. Use Python 3 in a virtual environment and load only trusted model files. The example uses a macOS or Linux shell.

```bash
git clone https://github.com/muhil-amuthan/Food-Delivery-Time-Prediction.git
cd Food-Delivery-Time-Prediction
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Try changing only the distance or traffic level while keeping the rest of the order fixed. The app uses the values you enter for traffic and weather.

## Reproduce the model comparison

Run the following command from the repository root. Close each Matplotlib window to continue through the charts, or set `MPLBACKEND=Agg` for a headless run.

```bash
python Food_Delivery_Prediction.py
```

1. The [training script](Food_Delivery_Prediction.py) drops duplicates and order IDs, handles missing values and encodes weather, traffic, time of day and vehicle type.
2. Distance, preparation time and courier experience complete the seven inputs. The target is `Delivery_Time_min`.
3. Both models use an 80/20 split with seed 42. Compare mean absolute error and root mean squared error in minutes. R² measures fit relative to a constant prediction.
4. Training overwrites `delivery_model.pkl` and `encoders.pkl`. Restart the [app](app.py) to load the new pair. Retraining also helps when saved files are incompatible with your scikit-learn version.

## Evaluation limits

The script fits preprocessing before splitting the data and uses the test score to choose a model. For an independent estimate of future performance, fit preprocessing on training rows, select the model on a validation split and reserve a separate test set for the final comparison.

[Muhil Amuthan M](https://github.com/muhil-amuthan) · [Portfolio](https://muhil-dev.vercel.app/)
