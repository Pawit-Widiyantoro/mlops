import typing as t
import xgboost as xgb
import bentoml
from sklearn.datasets import load_breast_cancer
from sklearn.utils import Bunch

cancer: Bunch = t.cast("Bunch", load_breast_cancer())
cancer_data = t.cast("ext.NpNDArray", cancer.data) # type: ignore
cancer_target = t.cast("ext.Np.NDArray", cancer.target) #type: ignore
dt = xgb.DMatrix(cancer_data, label=cancer_target)

param = {
    "max_depth": 3,
    "eta": 0.3,
    "objective": "multi:softprob",
    "num_class": 2
}

model = xgb.train(param, dt)
bentoml.xgboost.save_model("cancer", model)