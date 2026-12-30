import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


def load_series(excel_path: str, column: str = "Value", horizon: int = 12):
    df = pd.read_excel(excel_path)
    series = df[column].dropna()
    test = series.iloc[-horizon:]
    train = series.iloc[:-horizon]
    return train, test


def adf_summary(ts: pd.Series, name: str):
    stat, p_val, _, _, crit_vals, _ = adfuller(ts)
    print(f"{name}: ADF={stat:.4f}, p={p_val:.4f}, critical={crit_vals}")


def main(excel_path: str, order: tuple[int, int, int] = (2, 1, 1)):
    train, test = load_series(excel_path)

    adf_summary(train, "Train")
    diff_train = train.diff().dropna()
    adf_summary(diff_train, "First Difference")

    plot_acf(diff_train)
    plt.show()
    plot_pacf(diff_train)
    plt.show()

    for candidate in [(1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1)]:
        m = ARIMA(train, order=candidate).fit()
        print(f"ARIMA{candidate} -> AIC={m.aic:.2f}, BIC={m.bic:.2f}")

    model_fit = ARIMA(train, order=order).fit()
    print(model_fit.summary())

    # Static multi-step forecast on holdout
    static_fc = model_fit.forecast(steps=len(test))
    static_fc.index = test.index

    # Rolling one-step-ahead forecast on holdout
    history = list(train)
    rolling_fc = []
    for i in range(len(test)):
        step_fit = ARIMA(history, order=order).fit()
        rolling_fc.append(step_fit.forecast(steps=1)[0])
        history.append(test.iloc[i])

    rolling_series = pd.Series(rolling_fc, index=test.index)
    for name, forecast in [("Static", static_fc), ("Rolling", rolling_series)]:
        errors = test - forecast
        rmse = (errors**2).mean() ** 0.5
        print(f"{name}: RMSE={rmse:.1f}, MAE={errors.abs().mean():.1f}")


if __name__ == "__main__":
    # Pass your local path when running locally (data file omitted from repo)
    main("path/to/your_timeseries_file.xlsx")
