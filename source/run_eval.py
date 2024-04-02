""""This python script evaluates the effect of different changes to hyperparameter configurations for GuitarLSTM (https://github.com/GuitarML/GuitarLSTM).
    A significant amount of code from GuitarLSTM is therefore reused here as well as modified to fit the requirements
    of this project.
    The work done here is part of the coding assignment for the elective course Image Processing and Machine Learning.

    Author: Matteo Ruby
    Date: March 2024
"""

from datetime import *

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Conv1D, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.backend import clear_session
from tensorflow.keras.activations import tanh, elu, relu
from tensorflow.keras.models import load_model
import tensorflow.keras.backend as K
from tensorflow.keras.utils import Sequence

import os
from scipy.io import wavfile
import numpy as np
import argparse
import pandas as pd

# import functions from the original GuitarLSTM codebase
from train import normalize, error_to_signal

def evaluate(model, trainingparameters , x_in, y_true):
    """Modified existing code from GuitarLSTM to enable computing the error to signal myself.
        This function is no longer used, since I realised the loss values I was computing were already saved by tensorflow,
        I just had to find out how to access them.
    """
    input_size = trainingparameters["input_size"]
    batch_size = trainingparameters["batch_size"]
    
    # Load and Preprocess Data
    print("Processing input wav..")
    in_rate, in_data = wavfile.read(x_in)
    out_rate, out_data = wavfile.read(y_true)
    
    X = in_data.astype(np.float32).flatten()  
    X = normalize(X).reshape(len(X),1) 

    Y = out_data.astype(np.float32).flatten()  
    Y = normalize(Y).reshape(len(Y),1) 

    X_indices = np.arange(input_size) + np.arange(len(X)-input_size+1)[:,np.newaxis] 
    X_ordered = tf.gather(X,X_indices)
    
    Y_indices = np.arange(input_size) + np.arange(len(Y)-input_size+1)[:,np.newaxis] 
    Y_ordered = tf.gather(Y,Y_indices) 

    # Run prediction and save output audio as a wav file
    print("Running eval prediction..")
    prediction = model.predict(X_ordered, batch_size=batch_size)

    tmp = 0
    sum = 0
    count = 0
    y_trim = Y_ordered[:len(prediction)]
    
    # compute the loss batchwise
    for i in range(0, len(prediction), batch_size):
        tmp = error_to_signal(y_trim[i:i+batch_size], prediction[i:i+batch_size])
        print(f"Sum no {i}: {tmp}")
        sum += tmp
        count += 1

    # return average loss
    return sum / count


def create_model(hyperparameters: dict, trainingparameters: dict):
    """Create a Sequential Neural Net consisting of a 1-dimensional convolutional layer, LSTM layer and a densely-connected layer.

        Args:
            hyperparameters (dict): The hyperparameter configuration for the Model as a dict. 
                                    Keys should be kernel_size, learning_rate, conv1d_strides, conv1d_filters, hidden_units.
                                    
            trainingparameters (dict): The training parameters for the Model as a dict. This function only uses the input_size key.

        Returns:
            model (tensorflow.keras.Sequential): The compiled model with the specified hyperparameters.   
    """     

    # copy hyper parameters and input size from the dicts, purely for code readability
    kernel_size = hyperparameters["kernel_size"]
    learning_rate = hyperparameters["learning_rate"]
    conv1d_strides = hyperparameters["conv1d_strides"]   
    conv1d_filters = hyperparameters["conv1d_filters"]
    hidden_units =  hyperparameters["hidden_units"]
    input_size = trainingparameters["input_size"]

    # create and compile the neural network
    # begin region: copied from GuitarLSTM, only removed the second linear convolution layer due it being unnecessary   
    clear_session()
    model = Sequential()
    model.add(Conv1D(conv1d_filters, kernel_size, strides=conv1d_strides, activation=None, padding='same', input_shape=(input_size, 1)))
    model.add(LSTM(hidden_units))
    model.add(Dense(1, activation=None))
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss=error_to_signal, metrics=[error_to_signal])
    # end region
    
    return model

def train_model(args, model, trainingparameters: dict):
    """"Train a given model and return it, as well as it's history object.

        Args:
            args (argparse.ArgumentParser(): The argument parser containing the parsed arguments for in and out .wav files.
            model (tensorflow.keras.Sequential): The compiled model that needs to be trained.                
            trainingparameters (dict): The training parameters for the Model, which are batch size, test size (for cross validation)

        Returns:
            model (tensorflow.keras.Sequential): The trained model.  
            history (tf.keras.callbacks.History): The history object for the model. This will store the train and evaluation loss values, among other things. 
    """

    # copy training parameters from the dicts, purely for code readability
    batch_size = trainingparameters["batch_size"]
    test_size = trainingparameters["test_size"]
    epochs = trainingparameters["epochs"]
    input_size = trainingparameters["input_size"]

    # begin region: copied from GuitarLSTM
    # Load and Preprocess Data ###########################################
    in_rate, in_data = wavfile.read(args.in_file)
    out_rate, out_data = wavfile.read(args.out_file)

    X_all = in_data.astype(np.float32).flatten()  
    X_all = normalize(X_all).reshape(len(X_all),1)   
    y_all = out_data.astype(np.float32).flatten() 
    y_all = normalize(y_all).reshape(len(y_all),1)   

    y_ordered = y_all[input_size-1:] 

    indices = np.arange(input_size) + np.arange(len(X_all)-input_size+1)[:,np.newaxis] 
    X_ordered = tf.gather(X_all,indices) 

    shuffled_indices = np.random.permutation(len(X_ordered)) 
    X_random = tf.gather(X_ordered,shuffled_indices)
    y_random = tf.gather(y_ordered, shuffled_indices)
    # end region

    # train the model and save the history, so train and evaluation loss can be accessed later on
    history = model.fit(X_random,y_random, epochs=epochs, batch_size=batch_size, validation_split=test_size)    

    return model, history


def main():
    """Main function of this "gridsearch" for lack of a better term.
    This function does the following:
        1. Parse the arguments containing the paths to training data (.wav files).
        2. Set the training parameters.
        3. Create a base hyperparameter configuraton.
        4. Create lists of values for different hyperparameters.
        5. Train and evaluate the models.
        6. Save the results as .csv file.
    """

    # the training data (.wav files) will be passed as input and needs to be passed
    # this is the same as in GuitarLSTM
    parser = argparse.ArgumentParser()
    parser.add_argument("in_file")
    parser.add_argument("out_file")
    args = parser.parse_args()

    # corresponds to the standard values for GuitarLSTM,
    # however input_size will be reduced from 100 to 50 due to
    # RAM constraints
    trainingparameters = {
        "batch_size": 4096,
        "test_size": 0.2,
        "epochs": 1,
        "input_size": 50,
        "split_data": 1
    }

    # the base hyperparameter configuration
    # equal to training_mode == 1 (accuracy training) in GuitarLSTM
    hyperparameters_base = {
        "name": "base",
        "kernel_size": 12,
        "learning_rate": 0.01,
        "conv1d_strides": 4,
        "conv1d_filters": 36,
        "hidden_units": 64
    }

    # the parameter values to be evaluated
    param_lists = {
        "kernel_size": [11,12,13],
        "conv1d_strides": [8,12,16],
        "conv1d_filters": [24,36,48],
        "hidden_units": [64, 96, 128]
    }

    # we will append the hyperparameter configurations here as dictionaries
    hyperparameters_configs = []

    # iterate through the hyperparameter lists
    # the starting point is always the base hyperparameter configuration,
    # from where only one parameter per iteration will be modified, then
    # the newly generated configuration will be saved as a dictionary
    model_count = 0
    for key in param_lists:
        for param in param_lists[key]:  
            tmp = hyperparameters_base.copy()
            tmp[key] = param

            name = f"model_{model_count}"
            tmp["name"] = name
            
            hyperparameters_configs.append(tmp)
            model_count += 1
            print(tmp["conv1d_filters"])
    
            if not os.path.exists(f"models/{name}"):
                os.makedirs(f"models/{name}")

    # DataFrame for saving model hyperparameters and their train/evaluation loss values
    df_eval = pd.DataFrame({
                "name":[],
                "kernel_size": [],
                "conv1d_strides": [],
                "conv1d_filters": [],
                "hidden_units": [],
                "train_loss": [],
                "eval_loss": []
            })

    # iterate through the previously generated hyperparameter configurations
    # and create corresponding models, then train, evaluate and save, them including evaluation results
    # NOTE: this will overwrite existing models with the same name
    for hpc in hyperparameters_configs:
        model = create_model(hpc, trainingparameters)
        model, history = train_model(args, model, trainingparameters)
        path = f"models/{name}.h5"
        model.save(path)

        # use the last values, since they are generated by evaluation of the fully trained model
        # this will more accurately describe the final models overall performance than averaging batchwise losses (i'm guessing here, though)
        # maybe there's a better suited aggregate loss function?
        hpc["eval_loss"] = history.history["val_loss"][-1]
        hpc["train_loss"] = history.history["loss"][-1]

        # append the evaluation dictionary to our DataFrame
        df_eval = pd.concat([df_eval, pd.DataFrame([hpc])], ignore_index=True)
        print(df_eval.head())
    
    # get a timestamp for naming the result
    timestamp =  datetime.now()
    timestamp = timestamp.strftime("%y_%m_%d_%H_%M_%S")

    # save the DataFrame, name is a combination of timestamp, "eval" 
    # and the name of the output file for training, without filetype (.wav)
    df_eval.to_csv(f"eval/{timestamp}_eval_{args.out_file[:-4]}.csv")

    print(f"Evaluated {len(hyperparameters_configs)} different hyperparameter configurations")

if __name__ == "__main__":
    main()
    