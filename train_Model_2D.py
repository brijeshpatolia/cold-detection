from tensorflow.keras.callbacks import *
from metrics_visualization import *
from InceptionFireNet_Attention_2D import InceptionFireModule2D
from DeepConvNet_Attention_2D import DeepConvNet2D
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import os

def data_load_2d(data_path):
    data = pd.read_csv(data_path)
    y = data.loc[:,'label']
    x = data.loc[:,'filename']
    
    X_train_files, X_test_files, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    
    X_train = np.array([np.load(f) for f in X_train_files])
    X_test = np.array([np.load(f) for f in X_test_files])
    
    # Reshape for 2D CNN
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]
    
    return X_train, X_test, y_train, y_test

def model_train_2d(model, epochs, BS, X_train, y_train, X_test, y_test, model_name, check_pnt):
    fname = check_pnt + "best_model_2d_" + model_name + ".h5"
    callbacks = ModelCheckpoint(fname, monitor="val_accuracy", mode="max",
                              save_best_only=True, verbose=1)
    callbacks = [callbacks]

    print("xxxxxxxxxxxxxxxxx[INFO] training head...xxxxxxxxxxxxxxxxxxxx")
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), batch_size=BS, epochs=epochs, verbose=1, callbacks=callbacks)

def train_2d(data_path, epochs=100, BS=32, nb_class=1, model_name="InceptionFireNet2D", check_pnt="checkpoint/Coswara_2D/"):
    X_train, X_test, y_train, y_test = data_load_2d(data_path)
    
    input_shape = X_train.shape[1:]
    
    if model_name == "InceptionFireNet2D":
        model = InceptionFireModule2D(input_shape=input_shape, nb_class=nb_class)
    elif model_name == "DeepConvNet2D":
        model = DeepConvNet2D(input_shape=input_shape, num_classes=nb_class)
    else:
        raise ValueError("Invalid model name")
        
    model_train_2d(model, epochs, BS, X_train, y_train, X_test, y_test, model_name, check_pnt)

if __name__ == '__main__':
    check_pnt = "checkpoint/Coswara_2D/"
    if not os.path.exists(check_pnt):
        os.makedirs(check_pnt)
        
    data_path = "Data/COUGHVID_MFCC_2D.csv"
    
    # First, run create_MFCC_2D.py to generate the data
    
    # Train InceptionFireNet2D
    train_2d(data_path=data_path, epochs=100, BS=32, nb_class=1, model_name="InceptionFireNet2D", check_pnt=check_pnt)
    
    # Train DeepConvNet2D
    train_2d(data_path=data_path, epochs=100, BS=32, nb_class=1, model_name="DeepConvNet2D", check_pnt=check_pnt)
