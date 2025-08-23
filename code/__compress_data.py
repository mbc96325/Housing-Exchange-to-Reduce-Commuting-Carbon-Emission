
import pandas as pd
file_to_compress = ['../Munich/OD_matrix_with_info.csv','../Beijing/Beijing_ODmatrix.csv']#'../Munich/ODmatrix_mode_choice.csv',
for file in file_to_compress:
    df = pd.read_csv(file)
    df.to_csv(file.replace(".csv", ".csv.xz"), index=False, compression="xz")