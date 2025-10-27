### BentoML

Command to serve model:
```bash
bentoml serve service.py --reload
```

Request Body Example:
```json
{
  "data": [
    [5.9, 3.0, 5.1, 1.8]
  ]
}
```

Response Body Example:
```json
[
  [2]
]
```
```json
[
  "virginica"
]
```

### MLFlow
- MLFlow UI
```bash
 mlflow ui
```

- Serve Model
```bash
 mlflow models serve --model-uri runs:/{run_id}/model --no-conda -p 5001
```

- How to run train_model.py
```
python train_model.py --config=../configs/model_config.yaml --data=../data/cleaned_house_data.csv --models=model --mlflow-tracking-uri=http://localhost:5000
```


### ZenML
```bash
 zenml init
```