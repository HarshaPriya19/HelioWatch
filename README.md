# HelioWatch

HelioWatch forecasts the next 15 minutes of AC power for one real photovoltaic array, compares that forecast with what the array actually produced, and, when the miss is large, checks the other sensors for a possible reason.

The reasons are hypotheses. The file does not contain a confirmed fault label, and the dashboard does not claim one.

## Problem

A drop in solar output can be cloud, shade, an electrical connection, an inverter, or a bad sensor. A forecast by itself only says the output was lower than expected. HelioWatch also looks at irradiance, module temperature, DC voltage, and DC current at that same time.

## Dataset

Public NREL PVDAQ, system **10**, named **NREL CIS-1**, a 1.12 kW fixed array in Golden, Colorado.

- Catalog: https://data.openei.org/submissions/4568
- DOI: https://dx.doi.org/10.25984/1846021
- Metadata: `pvdaq/csv/system_metadata/10_system_metadata.json` on the OEDI bucket
- Year used: **2013** (363 daily files). The full system history is about 2.6 GB, so it is not downloaded.

The public files are 1-minute readings. `scripts/download_system10.py` averages each day to 15 minutes and writes:

`data/raw/system_10_2013_15min.csv`

Columns used:

| Internal name | Source column | Unit |
| --- | --- | --- |
| timestamp | measured_on | local time |
| power_generation | ac_power__423 | kW |
| irradiance | poa_irradiance__421 | W/m² |
| ambient_temperature | ambient_temp__428 | °C |
| module_temperature | module_temp_1__429 | °C |
| dc_voltage | dc_pos_voltage__424 | V |
| dc_current | dc_pos_current__425 | A |

Also kept when present: DC power, inverter temperature, two extra module temperatures, AC voltage. There is **no inverter status** channel on this system. That rule stays inactive.

System 10 was chosen because it is the smallest public installation that actually has AC power, DC voltage, DC current, plane-of-array irradiance, and both ambient and module temperature. Many smaller PVDAQ systems have only inverter electricals, which cannot support a weather-versus-electrical diagnosis.

## Method

1. Sort by time, drop duplicate timestamps, and set physically impossible readings to missing. Short gaps (up to two intervals) are interpolated. Missing sensors are not invented.
2. If a file is faster than 5 minutes, it is averaged to 15 minutes.
3. Each row predicts **the next** interval. Inputs are the power and sensors already observed, plus the calendar time of the interval being predicted. Future irradiance and future power are not model inputs.
4. The series is split in time order: 70% train, 15% validation, 15% test.
5. Three forecasts are fit: persistence (tomorrow's step equals the last step), a random forest, and XGBoost if the package imports. The lowest validation MAE is kept.
6. Residual = actual − predicted. The alert scale is 1.4826 × MAD of the **validation** daytime residuals, with a floor of 0.02 kW. Night and near-zero forecasts are not called anomalies.
7. Severity on a below-forecast daytime interval:
   - moderate: residual ≤ −2.0 × scale
   - high: residual ≤ −3.0 × scale
   - critical: residual ≤ −4.5 × scale
   and the miss is at least 0.05 kW.
8. Diagnosis compares the sensors at that interval with the median of the same hour on earlier days:
   - irradiance down with power down → possible weather
   - irradiance steady and DC current down → possible shade, mismatch, or a connection
   - DC power steady while AC power collapses → possible inverter
   - otherwise → unknown
   Confidence is Low, Medium, or High based on how many readings agree. It is not a probability.

## Evaluation

Forecast MAE, RMSE, R², WAPE, and daytime MAPE are computed on the held-out test block. They are written to `reports/evaluation/metrics.json` when you train.

This dataset has no fault labels. Detection precision and recall are reported only for **simulated** faults painted onto a copy of the test set (shade, cloud, and an AC drop). Those numbers are not real-outage accuracy.

## Dashboard

Three sections:

1. **Dashboard** — actual energy, expected energy, average miss, how many intervals fell below the forecast, and one chart. A date filter limits the view. Red points are intervals well below the forecast.
2. **Anomaly Detection & Diagnosis** — a table of those intervals. Selecting a row opens the readings, a possible reason, and what to inspect. The reason is a hypothesis.
3. **Dataset Explorer** — where the file came from, which sensors it has, and what is missing.

The alert cutoff sits under Settings in the sidebar. The default, 1.0, is the cutoff used in the evaluation.

## Install and run

From `C:\Users\harsh\Downloads\HelioWatch`:

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\download_system10.py
.venv\Scripts\python -m src.train
.venv\Scripts\python -m pytest
.venv\Scripts\python -m streamlit run app.py
```

Training reads the CSV already in `data/raw` and writes:

- `models/forecasting_model.pkl`
- `models/preprocessing_config.pkl`
- `models/scored_frame.pkl`
- `reports/evaluation/metrics.json`

The dashboard only loads those files.

## Limitations

- One array, one year, 15-minute averages.
- No inverter status, so an inverter hypothesis is only possible when DC power and AC power disagree.
- Same-hour baselines need a few earlier days. The first days of the test block have a weaker baseline.
- A large miss with stable sensors is reported as unknown on purpose.
- The forward eight intervals are not a weather forecast.
- Simulated detection scores are not field accuracy.

## Layout

```
app.py
src/            data, cleaning, features, forecast, alerts, diagnosis, evaluation
dashboard/      the five sections
scripts/        download system 10 for 2013
tests/
data/raw/       the 15-minute CSV
models/         saved forecast, created by training
reports/evaluation/
```
