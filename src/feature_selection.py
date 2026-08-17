import pandas as pd


class FeatureSelection:

    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.file_path)
        return self.df

    def separate_features_target(self):

        self.y = self.df["TotalPay"]
        self.X = self.df.drop(columns=["TotalPay"])
        return self.X, self.y

    def remove_unnecessary_features(self):

     columns_to_drop = [
        "Id",
        "EmployeeName",
        "TotalPayBenefits"
     ]
     self.X.drop(columns=columns_to_drop, inplace=True)

     return self.X



# if __name__ == "__main__":

#     selection = FeatureSelection("data/cleaned_salary.csv")

#     selection.load_data()

#     X, y = selection.separate_features_target()

#     X = selection.remove_unnecessary_features()

#     print("Features:")
#     print(X.head())

#     print("\nTarget:")
#     print(y.head())