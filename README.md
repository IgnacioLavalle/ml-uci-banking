# Bank Marketing Prediction API

A FastAPI application that serves the trained Bank Marketing Random Forest model. The exported scikit-learn pipeline contains its preprocessing steps, and the API applies the selected classification threshold (`0.23`) stored in the model bundle.

## Project structure

```text
bank-marketing-api/
├── app/
│   ├── __init__.py
│   └── main.py
├── artifacts/
│   ├── README.md
│   └── bank_marketing_model.joblib   # add your exported model here
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## About the notebooks

I used my own notebooks template called ML-Template on github

## About the model

I dismissed the Duration feature as it caused data leakage. Final model has every feature except Duration as it performed better than other versions.



## 1. Add the exported model

Copy your exported artifact to:

```text
artifacts/bank_marketing_model.joblib
```

The app expects the bundle created in the notebook, with these keys:

- `model`: fitted scikit-learn pipeline with `predict_proba()` and `classes_`.
- `features`: ordered list of input feature names.
- `threshold`: selected classification threshold (currently `0.23`).
- `positive_label` and `negative_label`: target class labels.
- `model_name` and `sklearn_version`: optional metadata, recommended.

The application uses the saved feature list to validate requests and preserve the exact column order. It does not recreate preprocessing; the fitted pipeline does that.

**Version compatibility:** scikit-learn does not guarantee that a model serialized with joblib will load correctly across different scikit-learn versions. Check the bundle's `sklearn_version` value and pin that exact version in `requirements.txt` before building the image. For example, replace the scikit-learn requirement with `scikit-learn==1.x.y`, using the version from your own bundle. The API logs a warning if the runtime version differs.

Only load joblib files you created and trust. Joblib uses pickle-based serialization and loading an untrusted file can execute code.

## 2. Run locally (without Docker)

Use Python 3.11 in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload
```

The server starts at `http://127.0.0.1:8000`.

Interactive API documentation: `http://127.0.0.1:8000/docs`

## 3. Build and run with Docker

Make sure the model artifact is present in `artifacts/` and the scikit-learn version in `requirements.txt` matches the version used to export it.

Build the image from the project root:

```bash
docker build -t bank-marketing-api .
```

Run the container:

```bash
docker run --rm -p 8000:8000 --name bank-marketing-api bank-marketing-api
```

Then open `http://localhost:8000/docs`.

To stop the container, press `Ctrl+C` in the terminal where it is running.

You can also use Docker Compose:

```bash
docker compose up --build
```

Stop it with `Ctrl+C`, then run `docker compose down` to remove the container.

### Use a model artifact outside the image

You can also mount the artifact at runtime instead of copying it into the image:

```bash
docker run --rm -p 8000:8000 \
  -v "$(pwd)/artifacts:/app/artifacts:ro" \
  bank-marketing-api
```

## 4. API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Basic API information |
| `GET` | `/health` | Checks that the model loaded |
| `GET` | `/model-info` | Returns model metadata and required feature names |
| `POST` | `/predict` | Predicts one customer's subscription outcome |
| `GET` | `/docs` | Interactive Swagger documentation |

### Check model information

```bash
curl http://localhost:8000/model-info
```

Use the returned `features` array to build the request. Every listed feature is required; values can be `null` when the fitted preprocessing pipeline supports imputing missing values. Unknown feature names are rejected to help catch spelling mistakes.

### Make a prediction

Send one JSON object containing every feature listed by `/model-info`:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "job": "admin.",
    "marital": "married"
  }'
```

The example above is illustrative only. Replace it with the **complete feature set returned by `/model-info`** for your saved model; otherwise the API returns HTTP `422` and lists missing fields.

Example response shape:

```json
{
  "prediction": "no",
  "positive_label": "yes",
  "probability_positive": 0.18,
  "probabilities": {
    "no": 0.82,
    "yes": 0.18
  },
  "threshold": 0.23,
  "model_name": "Random Forest - No weights"
}
```

The values above are illustrative, not a prediction from your model. The decision rule is:

- Predict `yes` when the positive-class probability is greater than or equal to the saved threshold.
- Otherwise predict `no`.

## 5. Request validation and errors

- `422`: required features are missing, unknown features are included, or feature values cannot be processed.
- `503`: the model is not loaded.
- `500`: an unexpected prediction error occurred; inspect the container logs.
- Startup fails with a clear error if the model artifact is missing or its bundle is invalid.

## 6. Notes

- The API serves one customer per request. Batch prediction can be added later if needed.
- The model's preprocessing is part of the exported pipeline, so the API accepts raw feature values rather than one-hot encoded columns.
- The classification threshold is read from the artifact bundle; it is not separately hardcoded in the API.
- Do not expose this development API publicly without adding authentication, HTTPS, request limits and appropriate operational controls.
# ml-uci-banking
