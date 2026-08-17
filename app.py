from src.training import Training


training = Training("data/cleaned_salary.csv")

training.prepare_data()

training.split_data()

training.create_pipeline()

training.train_model()
predictions = training.predict()

print("\nActual vs Predicted")
print("-------------------")

for actual, predicted in zip(
    training.y_test[:10],
    predictions[:10]
):
    print(
        f"Actual: {actual:.2f} | "
        f"Predicted: {predicted:.2f}"
    )
mae, mse, rmse, r2 = training.evaluate_model()

print("Model Evaluation")
print("-----------------")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R²  :", r2)