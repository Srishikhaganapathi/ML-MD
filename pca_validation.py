import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
#Step 1:Load the dataset
print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("-" * 50)
file_path="input_dataset.csv"
try:
  df=pd.read_csv(file_path)
  print("\nDataset loaded successfully!")

except FileNotFoundError:
   print("\nError: Dataset file not found!")
   print("Please place input_dataset.csv in the project folder.")
   raise SystemExit

#Step 2:Display dataset Information
print("\nOriginal Dataset:")
print(df.head())

print("\nDataset Shape:",df.shape)

print("\nColumn Data Types:")
print(df.dtypes)

#Step 3:Data Validation
print("\nDATA VALIDATION")
print("-" * 50)

#Check duplicate column names
if not df.columns.is_unique:
    raise ValueError("Duplicate column names detected!")

#Check whether all columns are numerical
if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in df.dtypes):
    raise TypeError("All columns must contain numerical data!")

#Check for missing values
if df.null().values.any():
    raise ValueError("Missing values detected in the dataset!")
#Check for infinite values
if not np.isfinite(df.to_numpy()).all():
    raise ValueError("Infinite values detected in the dataset!")
print("Data validation successful!")
print("All columns contain valid numerical data.")
#Step 4:Feature Scaling
scaler=StandardScaler()
scaled_data=scaler.fit_transform(df)
print("\nFeature scaling completed!")
#step 5:Apply PCA
pca=PCA(n_components=0.95)
reduced_data=pca.fit_transform(scaled_data)
print("\nPCA applied successfully!")
#Step 6:Display PCA results
print("\nDIMENSIONALITY REDUCTION RESULTS")
print("-" * 50)
print("Original Number of Features:",df.shape[1])
print("Reduced Number of Features:",reduced_data.shape[1])
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("\nCumulative Explained Variance:")
print(np.sum(pca.explained_variance_ratio_))
print("\nVariance Preserved:{:.2f}%".format(np.sum(pca.explained_variance_ratio_)*100))
#Step 7:Create transformed Dataframe
columns=[
    f"Principal_Component_{i+1}"
    for i in range(reduced_data.shape[1])
]
reduced_df=pd.DataFrame(
    reduced_data,
    columns=columns
)
print("\nTransformed Dataset:")
print(reduced_df.head())
#Step 8:Save the Output
reduced_df.to_csv("pca_output.csv",index=False)
print("\nTransformed dataset saved as pca_output.csv")
print("\nPROGRAM EXECUTED SUCCESSFULLY!")
