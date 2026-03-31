import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data():
    train_df = pd.read_csv("data/mitbih_train.csv", header=None)
    test_df = pd.read_csv("data/mitbih_test.csv", header=None)

    print("Training data shape:", train_df.shape)
    print("Testing data shape:", test_df.shape)

    X_train = train_df.iloc[:, :-1]
    y_train = train_df.iloc[:, -1]

    X_test = test_df.iloc[:, :-1]
    y_test = test_df.iloc[:, -1]

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    print("\nFirst ECG sample:")
    print(X_train.iloc[0])

    print("\nFirst label:")
    print(y_train.iloc[0])
    plt.plot(X_train.iloc[0])
plt.title("First ECG Heartbeat Signal")
plt.xlabel("Time Point")
plt.ylabel("Amplitude")
plt.show()