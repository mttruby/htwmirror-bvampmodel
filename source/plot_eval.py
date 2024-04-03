import sys
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":   
    modelled_function = ""
    try:
        df = pd.read_csv(sys.argv[1])
    except:
        print("Error in reading result.")
        exit()
    
    if ("f1" in sys.argv[1]) and ("f2" in sys.argv[1]):
        print("Unsure which function was replicated2.")
        exit()
    elif "f1" in sys.argv[1]:
        modelled_function = "f2"
    elif "f2" in sys.argv[1]:
        modelled_function = "f1"
    else:
        print("Unsure which function was replicated.")
        exit()

    # unfortunately a little computation (col_count*n:col_count*n+n) is required to find the right rows for plotting
    # due to the developers shortsightedness
    n = 3 # n corresponds to the number of individual values to be tested for each hyperparameter, requires them to all be the same
    col_count = 0
    for col in df.columns[-7:-3]:
        plt.plot(df[col][col_count*n:col_count*n+n], df["eval_loss"][col_count*n:col_count*n+n], label ='eval_loss')
        plt.plot(df[col][col_count*n:col_count*n+n], df["train_loss"][col_count*n:col_count*n+n], label ='train_loss')
        plt.xticks(df[col][col_count*n:col_count*n+n])
        plt.xlabel(col)
        plt.ylabel("loss")
        plt.legend()
        xtitle = col.replace("_", " ")
        plt.title(f"loss as a function of {xtitle}")
        col_count += 1
        
        plt.savefig(f"eval/plot/eval_{modelled_function}_{col}.png")
