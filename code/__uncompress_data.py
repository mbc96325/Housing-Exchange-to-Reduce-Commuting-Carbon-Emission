
import pandas as pd
file_to_compress = ['../Munich/ODmatrix_mode_choice.csv.xz','../Munich/OD_matrix_with_info.csv.xz','../Beijing/Beijing_ODmatrix.csv.xz']
for file in file_to_compress:
    df = pd.read_csv(file, compression="xz")
    df.to_csv(file.replace('.csv.xz','.csv'),index=False)