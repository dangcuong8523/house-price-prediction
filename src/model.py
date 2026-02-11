from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def train(df):
    # Chia X và y
    X = df.drop("SalePrice", axis=1)
    y = df["SalePrice"]

    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, scaler, X_test, y_test
