import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


class DataPreprocessor:

    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.file_path)
        return self.df

    def remove_duplicates(self):
        self.df.drop_duplicates(inplace=True)
        return self.df
    
    def drop_unnecessary_columns(self):
     columns_to_drop = ["Status","Notes","Benefits"]
     self.df.drop(columns=columns_to_drop, inplace=True, errors="ignore")
     return self.df

    def convert_numeric_columns(self):
        numeric_columns = ["BasePay", "OvertimePay", "OtherPay", "TotalPay", "TotalPayBenefits"]
        for column in numeric_columns:
         self.df[column] = pd.to_numeric(
            self.df[column],
            errors="coerce"
         )
        return self.df

    def handle_missing_values(self):
     numeric_columns = self.df.select_dtypes(include=["number", "float64", "int64"]).columns
     imputer = SimpleImputer(strategy="median")
     self.df[numeric_columns] = imputer.fit_transform(
        self.df[numeric_columns]
     )
     return self.df

    def preprocess(self):

     self.load_data()
     self.remove_duplicates()
     self.drop_unnecessary_columns()
     self.convert_numeric_columns()
     self.handle_missing_values()
     return self.df

    def save_data(self, output_path):
     self.df.to_csv(output_path, index=False)
