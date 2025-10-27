import bentoml
import numpy as np
import sklearn
import os

@bentoml.service(
    resources={"cpu": "2"},
    traffic={"timeout": 10},
)
class IrisClassifier:
    bento_model = bentoml.models.BentoModel("iris_rf_model:latest")

    def __init__(self):
        self.model = bentoml.sklearn.load_model(self.bento_model)

    # @bentoml.api(input=NumpyNdarray(), output=NumpyNdarray())
    # def predict(self, data: np.ndarray) -> np.ndarray:
    #     return self.model.predict(data)

    @bentoml.api
    def predict(self, data: np.ndarray) -> np.ndarray:
        return self.model.predict(data)