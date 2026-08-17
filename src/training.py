import pandas as pd
from src.feature_selection import FeatureSelection
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class Training:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

        self.X = None
        self.y = None

        self.X_train = None
        self.X_test = None

        self.y_train = None
        self.y_test = None

        self.model = None

    def prepare_data(self, test_size=0.2, random_state=42):

        selection = FeatureSelection(self.file_path)

        selection.load_data()

        X, y = selection.separate_features_target()

        X = selection.remove_unnecessary_features()

        self.X = X
        self.y = y

        return self.X, self.y

    def split_data(self, test_size=0.2, random_state=42):

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )

        return (self.X_train, self.X_test, self.y_train, self.y_test)

    def create_pipeline(self):

        categorical_features = self.X.select_dtypes(include=["object"]).columns

        numerical_features = self.X.select_dtypes(include=["number"]).columns

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numerical_features),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", drop="first"),
                    categorical_features,
                ),
            ]
        )

        self.model = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", LinearRegression())]
        )

        return self.model

    def train_model(self):

        self.model.fit(self.X_train, self.y_train)

        return self.model
    
    def evaluate_model(self):

     predictions = self.model.predict(self.X_test)
     mae = mean_absolute_error(
        self.y_test,
        predictions
     )
     mse = mean_squared_error(
        self.y_test,
        predictions
     )
     rmse = mse ** 0.5
     r2 = r2_score(
        self.y_test,
        predictions
     )
     return mae, mse, rmse, r2 
    
    def predict(self):

     predictions = self.model.predict(self.X_test)

     return predictions