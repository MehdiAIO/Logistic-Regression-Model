import json
import math

# Load model parameters
with open("model_params.json") as f:
    params = json.load(f)

w = params['w']
b = params['b']

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# Logistic regression prediction
def predict(x):
    z = w * x + b
    return sigmoid(z)

if __name__ == "__main__":
    print("Tumor Classification Model")
    print("-------------------------")

    while True:
        x_input = float(input("Tumor size in cm (0 to terminate): "))
        if x_input == 0:
            print("END")
            break
        elif x_input < 0 or x_input > 3.5:
            print("Invalid Input")
            continue

        y_prob = predict(x_input)

        if y_prob >= 0.5:
            print("Malignant Tumor")
        else:
            print("Benign Tumor")