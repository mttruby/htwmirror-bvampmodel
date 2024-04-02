# BVAmpModel
This project is part the coding assignment for the elective course Image Processing and Machine Learning (WiSe 23/24).
The goal is to evaluate the effect of changing hyperparameters for a sequential net as proposed in [Real-Time Guitar Amplifier Emulation with Deep Learning](https://www.mdpi.com/2076-3417/10/3/766) and implemented in [GuitarLSTM](https://github.com/GuitarML/GuitarLSTM).

For detailed information please read the associated report (docs/report.pdf).

## Setting up your virtual environment
Some packages are required in order to run the evaluation. Those packages consist of tensorflow, scipy, matplotlib and pandas.
Using the **requirements.txt** as follows should suffice to install all of them properly.
```
pip install -r requirements.txt
```

## Running the evaluation
After successfully having setup the environment you need to run the following command:
```
python3 source/run_eval.py path/to/input_traing_data.wav path/to/output_traing_data.wav
```

The output should look similar to the image shown below.
![Output of run_eval.py](media/run_eval_ouput.pngrun_eval_output.png "Output of the evaluation run.")

## Plotting your results
Once the evaluation run is completed and your results saved you can plot them with **plot_eval.py**.
```
python3 source/plot_eval.py path/to/your_result.csv
```
