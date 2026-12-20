"""Bab 1: memeriksa lingkungan kerja deep learning."""
import os
import platform

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import sklearn
import tensorflow as tf
import torch

print("Python", platform.python_version())
for m in [np, sklearn, tf, torch]:
    print(m.__name__, m.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

# uji kecil: perkalian matriks (operator @)
a = [[1.0, 2.0], [3.0, 4.0]]
t, p = tf.constant(a), torch.tensor(a)
print("TF:", (t @ t).numpy())
print("PT:", p @ p)
