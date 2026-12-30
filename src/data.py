import numpy as np
from pathlib import Path
import urllib.request

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_FILE = DATA_DIR / "mnist.npz"

def download_mnist():

    """Downloads mnist.npz once (~11 MB) into data/, then just loads it from disk."""
    
    if not MNIST_FILE.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print("Downloading MNIST...")
        urllib.request.urlretrieve(MNIST_URL, MNIST_FILE)
    return np.load(MNIST_FILE)

def load_mnist():

    """Returns X_train (60000, 784), y_train (60000,), X_test (10000, 784), y_test (10000,)."""

    data = download_mnist()
    
    X_train, y_train = data["x_train"], data["y_train"]
    X_test, y_test = data["x_test"], data["y_test"]


    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    X_train = X_train.astype("float32") / 255.
    X_test = X_test.astype("float32") / 255.

    y_train = y_train.astype("int")
    y_test = y_test.astype("int")

    return X_train, y_train, X_test, y_test

def one_hot(y, n_classes=10):
    out = np.zeros((len(y), n_classes))
    row = np.arange(len(y))
    out[row, y] = 1
    return out

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    print(X_train.dtype, X_train.min(), X_train.max())
    print(y_train[:10])
    print(one_hot(np.array([3,0])))
    
