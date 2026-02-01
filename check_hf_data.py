import kagglehub

# Download latest version
path = kagglehub.dataset_download("teykaicong/iamondb-handwriting-dataset")

print("Path to dataset files:", path)