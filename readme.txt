=============================
Federated Learning Simulation
=============================

---------
Overview:
---------
This project implements a federated learning simulation using three different approaches:
  - FedAvg: Standard federated averaging with cross-entropy loss.
  - FedProx: Federated averaging augmented with a proximal loss to handle device heterogeneity.
  - FedKD-Prox: Federated learning with bidirectional knowledge distillation and proximal regularization.

The simulation uses PyTorch for model definition and training, along with standard Python libraries (NumPy, pandas, scikit-learn) and SMOTE from imbalanced-learn for data balancing.

------
Files:
------
1. global_model.py
   - Defines the global (server) model architecture used in the FedKD-Prox simulation.
   - Contains the ServerModel class with multiple fully-connected layers.

2. local_model.py
   - Defines the local (device) model architecture used by each client during local training.
   - Contains the DeviceModel class with three fully-connected layers.

3. data_preprocessing.py
   - Contains the functions to load and preprocess the dataset.
   - For the two datasets ("CICIoTDataset2023.csv" and "CICIoMT2024.csv") to be downloaded from the source website:
       a. Loads the full dataset and prints basic info.
       b. Selects 50,000 samples.
       c. Maps original labels into categories based on specific rules.
       d. Encodes labels, normalizes features, and handles missing or extreme values.
       e. Applies SMOTE to balance the class distribution.
       f. Splits data into training and test sets.
       g. Partitions the training data among 50 simulated devices.
       h. Prepares shared data for knowledge distillation.

4. main.py
   - The main driver file that ties together data preprocessing, model definitions, federated training simulations, evaluation, and plotting.
   - Calls the preprocessing function to load the dataset.
   - Runs experiments for different straggler ratios (20%, 50% and 80%) using FedAvg, FedProx, and FedKD-Prox.
   - Evaluates performance using metrics (accuracy, precision, recall, F1 score) and displays training loss.
   - Generates plots for all metrics.

--------------
Prerequisites:
--------------
- Python 3.x
- Required Python packages:
  - numpy
  - pandas
  - scikit-learn
  - imbalanced-learn
  - torch (PyTorch)
  - matplotlib

To install the required packages, you can run:
    pip install numpy pandas scikit-learn imbalanced-learn torch matplotlib

--------
Dataset:
--------
- The data_preprocessing.py uses dataset "CICIoMT2024.csv" and dataset "CICIoT2023.csv". 
- Download the two datasets from the source websites
- Ensure the CSV file is in the same directory as the code.

------
Usage:
------
1. Place all four files (global_model.py, local_model.py, data_preprocessing.py, main.py) in the same directory.
2. Verify that the specified dataset file is also in the same directory.
3. Open a terminal (or command prompt) and navigate to the project directory.
4. Run the main program with:
       python main.py
5. The program will:
   - Load and preprocess the data.
   - Partition the data among simulated devices.
   - Run the federated learning simulations for FedAvg, FedProx, and FedKD-Prox.
   - Print intermediate results (e.g., training loss, evaluation metrics).
   - Generate plots showing accuracy, precision, recall, F1 score, and training loss for different FL rounds and straggler ratios.

------
Notes:
------
- Device heterogeneity is simulated by assigning different local training epochs per device.
- For any issues or errors during runtime, please ensure that all dependencies are installed and the dataset file is formatted correctly.
