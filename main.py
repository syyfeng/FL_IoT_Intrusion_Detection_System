"""
main.py
-------
This is the main driver file that ties together data preprocessing,
local/global model definitions, simulation functions for federated
learning (FedAvg, FedProx, FedKD-Prox), evaluation, and plotting.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from copy import deepcopy
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import the preprocessing function and models from separate files
from data_preprocessing import load_and_preprocess_data
from local_model import DeviceModel
from global_model import ServerModel

# ------------------ Global Hyperparameters ------------------
batch_size = 128
num_FL_rounds = 16
local_iteration_threshold = 40
initial_mu = 0.01
alpha = 0.9
learning_rate = 0.001 
temperature = 2.0
selection1 = 0.6   
selection2 = 1.0 

# ------------------ Utility Functions ------------------

def select_devices(num_devices, selection_prob=1.0):
    """
    Randomly selects devices based on a given probability.
    
    Args:
        num_devices (int): Total number of devices.
        selection_prob (float): Probability to select each device.
        
    Returns:
        List[int]: Indices of selected devices.
    """
    selected = [i for i in range(num_devices) if np.random.rand() < selection_prob]
    if len(selected) == 0:
        selected = [np.random.randint(0, num_devices)]
    return selected

def assign_local_iterations(num_devices, threshold, straggler_ratio=0.5):
    """
    Assigns a different number of local epochs per device to simulate heterogeneity.
    
    Args:
        num_devices (int): Total number of devices.
        threshold (int): Maximum number of local iterations.
        straggler_ratio (float): Ratio of devices that act as stragglers.
        
    Returns:
        List[int]: Number of local epochs per device.
    """
    local_epochs = []
    num_stragglers = int(num_devices * straggler_ratio)
    for i in range(num_devices):
        if i < num_stragglers:
            local_epochs.append(np.random.randint(max(1, threshold // 10), threshold // 2 + 1))
        else:
            local_epochs.append(threshold)
    return local_epochs

def evaluate_training_loss(model, data_loader):
    """
    Evaluates the average cross-entropy loss on a given DataLoader.
    
    Args:
        model (nn.Module): The model to evaluate.
        data_loader (DataLoader): DataLoader for the training set.
        
    Returns:
        float: Average training loss.
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    criterion_ce = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in data_loader:
            logits = model(x)
            loss = criterion_ce(logits, y)
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)
    return total_loss / total_samples if total_samples > 0 else 0.0

def evaluate_global_model_metrics(global_model, test_loader):
    """
    Evaluates the model on the test set and computes accuracy, precision, recall, and F1.
    
    Args:
        global_model (nn.Module): The model to evaluate.
        test_loader (DataLoader): DataLoader for the test set.
        
    Returns:
        Tuple[float]: (accuracy, precision, recall, f1) in percentages.
    """
    global_model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x_test, y_test in test_loader:
            outputs = global_model(x_test)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y_test.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds) * 100
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    return acc, precision, recall, f1

# ------------------ Knowledge Distillation Utilities ------------------

criterion_ce = nn.CrossEntropyLoss()
criterion_kd = nn.KLDivLoss(reduction='batchmean')
criterion_mse = nn.MSELoss()

def kd_loss(student_logits, teacher_logits, T):
    """
    Computes the knowledge distillation loss using KL divergence with temperature scaling.
    
    Args:
        student_logits (Tensor): Logits from the student model.
        teacher_logits (Tensor): Logits from the teacher model.
        T (float): Temperature scaling factor.
        
    Returns:
        Tensor: KD loss value.
    """
    student_log_probs = F.log_softmax(student_logits / T, dim=1)
    teacher_probs = F.softmax(teacher_logits / T, dim=1)
    return criterion_kd(student_log_probs, teacher_probs) * (T ** 2)

def local_train_FedKD(device_model, optimizer, train_data, train_labels, shared_data,
                      global_teacher_logits, mu, local_epochs, alpha, T):
    """
    Performs local training on a device model using a joint loss that includes:
      - Cross-entropy loss on local data.
      - A proximal loss on shared data (to measure deviation from the teacher).
      - A knowledge distillation loss between the device and teacher logits.
    
    Returns:
        Tuple[Tensor, float]: The device's output on shared data and the average loss.
    """
    device_model.train()
    dataset = torch.utils.data.TensorDataset(train_data, train_labels)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    total_loss = 0.0
    total_samples = 0
    for epoch in range(local_epochs):
        for x_local, y_local in loader:
            logits_local = device_model(x_local)
            loss_ce = criterion_ce(logits_local, y_local)
            shared_logits = device_model(shared_data)
            # Proximal loss: measures difference on the shared dataset.
            loss_prox = 0.5 * mu * criterion_mse(shared_logits, global_teacher_logits)
            loss_kd = kd_loss(shared_logits, global_teacher_logits, T)
            # Joint loss: weighted sum of local and KD losses.
            loss = alpha * (loss_ce + loss_prox) + (1 - alpha) * loss_kd
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x_local.size(0)
            total_samples += x_local.size(0)
    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    device_model.eval()
    with torch.no_grad():
        device_knowledge = device_model(shared_data)
    return device_knowledge, avg_loss

def server_update_FedKD(server_model, optimizer, shared_data, aggregated_teacher_logits, T, epochs=3):
    """
    Updates the server model using aggregated teacher logits on the shared dataset.
    
    Args:
        server_model (nn.Module): The server model.
        optimizer (Optimizer): Optimizer for the server model.
        shared_data (Tensor): Shared dataset.
        aggregated_teacher_logits (Tensor): Aggregated logits from local devices.
        T (float): Temperature for KD.
        epochs (int): Number of epochs to update.
    
    Returns:
        Tensor: Server model’s knowledge on shared data.
    """
    teacher_dataset = torch.utils.data.TensorDataset(shared_data, aggregated_teacher_logits)
    loader = torch.utils.data.DataLoader(teacher_dataset, batch_size=batch_size, shuffle=False)
    server_model.train()
    for _ in range(epochs):
        for x_shared, teacher_batch in loader:
            logits_server = server_model(x_shared)
            loss = kd_loss(logits_server, teacher_batch, T)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    server_model.eval()
    with torch.no_grad():
        server_knowledge = server_model(shared_data)
    return server_knowledge

def adjust_mu(mu_list, device_knowledges, server_knowledge):
    """
    Adjusts the penalty parameter (mu) for each device based on the Euclidean distance 
    between the device's knowledge and the server's knowledge.
    
    Args:
        mu_list (List[float]): Current mu values for each device.
        device_knowledges (List[Tensor]): List of device outputs on shared data.
        server_knowledge (Tensor): Server's output on shared data.
    
    Returns:
        List[float]: Updated mu values.
    """
    norms = []
    for dk in device_knowledges:
        diff = dk - server_knowledge
        norms.append(torch.norm(diff, p=2).item())
    norms = np.array(norms)
    q1 = np.percentile(norms, 25)
    q3 = np.percentile(norms, 75)
    new_mu = []
    for i, norm in enumerate(norms):
        if norm < q1:
            new_mu_val = mu_list[i] * 0.5
        elif norm > q3:
            new_mu_val = mu_list[i] * 1.5
        else:
            new_mu_val = mu_list[i]
        new_mu.append(new_mu_val)
    return new_mu

# ------------------ Simulation Functions ------------------

def simulate_fedavg_with_loss_metrics(FL_rounds, local_epochs_list, selection_prob,
                                      device_train_data, device_train_labels,
                                      train_loader, test_loader, input_dim, num_classes, num_devices):
    """
    Simulates FedAvg which minimizes only cross-entropy loss using SGD.
    
    Returns histories of accuracy, precision, recall, F1 score, and training loss.
    """
    device_models = [DeviceModel(input_dim, num_classes) for _ in range(num_devices)]
    global_model = deepcopy(device_models[0])
    test_acc_history = []
    test_precision_history = []
    test_recall_history = []
    test_f1_history = []
    train_loss_history = []
    
    # Round 0: Evaluate the untrained global model.
    init_metrics = evaluate_global_model_metrics(global_model, test_loader)
    init_train_loss = evaluate_training_loss(global_model, train_loader)
    test_acc_history.append(init_metrics[0])
    test_precision_history.append(init_metrics[1])
    test_recall_history.append(init_metrics[2])
    test_f1_history.append(init_metrics[3])
    train_loss_history.append(init_train_loss)
    print(f"FedAvg Round 0: Accuracy = {init_metrics[0]:.2f}%, Precision = {init_metrics[1]:.2f}%, "
          f"Recall = {init_metrics[2]:.2f}%, F1 = {init_metrics[3]:.2f}%, Training Loss = {init_train_loss:.4f}")
    
    for r in range(1, FL_rounds):
        selected_devices = select_devices(num_devices, selection_prob)
        local_state_dicts = []
        round_local_losses = []  # Local losses from each device.
        for i in selected_devices:
            if local_epochs_list[i] < (local_iteration_threshold * 0.5):
                continue
            model = device_models[i]
            optimizer = optim.SGD(model.parameters(), lr=learning_rate)
            dataset = torch.utils.data.TensorDataset(device_train_data[i], device_train_labels[i])
            loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
            model.train()
            total_loss = 0.0
            total_samples = 0
            for epoch in range(local_epochs_list[i]):
                for x_local, y_local in loader:
                    logits = model(x_local)
                    loss = criterion_ce(logits, y_local)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * x_local.size(0)
                    total_samples += x_local.size(0)
            if total_samples > 0:
                avg_loss_local = total_loss / total_samples
                round_local_losses.append(avg_loss_local)
            local_state_dicts.append(deepcopy(model.state_dict()))
        if len(local_state_dicts) == 0:
            print("No device participated in FedAvg round", r)
            continue
        # Aggregate local models by averaging parameters.
        global_state_dict = deepcopy(local_state_dicts[0])
        for key in global_state_dict.keys():
            for i in range(1, len(local_state_dicts)):
                global_state_dict[key] += local_state_dicts[i][key]
            global_state_dict[key] /= len(local_state_dicts)
        global_model.load_state_dict(global_state_dict)
        # Broadcast the new global model to all devices.
        for model in device_models:
            model.load_state_dict(global_state_dict)
        # Evaluate global model.
        metrics = evaluate_global_model_metrics(global_model, test_loader)
        test_acc_history.append(metrics[0])
        test_precision_history.append(metrics[1])
        test_recall_history.append(metrics[2])
        test_f1_history.append(metrics[3])
        avg_train_loss = evaluate_training_loss(global_model, train_loader)
        train_loss_history.append(avg_train_loss)
        print(f"FedAvg Round {r}: Accuracy = {metrics[0]:.2f}%, Precision = {metrics[1]:.2f}%, "
              f"Recall = {metrics[2]:.2f}%, F1 = {metrics[3]:.2f}%, Training Loss = {avg_train_loss:.4f}")
    return test_acc_history, test_precision_history, test_recall_history, test_f1_history, train_loss_history

def simulate_fedprox_with_loss_metrics(FL_rounds, local_epochs_list, mu, selection_prob,
                                        device_train_data, device_train_labels,
                                        train_loader, test_loader, input_dim, num_classes, num_devices):
    """
    Simulates FedProx which minimizes cross-entropy loss plus a proximal term.
    
    Returns histories of accuracy, precision, recall, F1 score, and training loss.
    """
    device_models = [DeviceModel(input_dim, num_classes) for _ in range(num_devices)]
    global_model = deepcopy(device_models[0])
    test_acc_history = []
    test_precision_history = []
    test_recall_history = []
    test_f1_history = []
    train_loss_history = []
    
    init_metrics = evaluate_global_model_metrics(global_model, test_loader)
    init_train_loss = evaluate_training_loss(global_model, train_loader)
    test_acc_history.append(init_metrics[0])
    test_precision_history.append(init_metrics[1])
    test_recall_history.append(init_metrics[2])
    test_f1_history.append(init_metrics[3])
    train_loss_history.append(init_train_loss)
    print(f"FedProx Round 0: Accuracy = {init_metrics[0]:.2f}%, Precision = {init_metrics[1]:.2f}%, "
          f"Recall = {init_metrics[2]:.2f}%, F1 = {init_metrics[3]:.2f}%, Training Loss = {init_train_loss:.4f}")
    
    for r in range(1, FL_rounds):
        selected_devices = select_devices(num_devices, selection_prob)
        local_state_dicts = []
        round_local_losses = []
        for i in selected_devices:
            if local_epochs_list[i] < (local_iteration_threshold * 0.5):
                continue
            model = device_models[i]
            optimizer = optim.SGD(model.parameters(), lr=learning_rate)
            dataset = torch.utils.data.TensorDataset(device_train_data[i], device_train_labels[i])
            loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
            model.train()
            global_params = deepcopy(global_model.state_dict())
            total_loss = 0.0
            total_samples = 0
            for epoch in range(local_epochs_list[i]):
                for x_local, y_local in loader:
                    logits = model(x_local)
                    loss_ce = criterion_ce(logits, y_local)
                    prox_loss = 0.0
                    # Proximal term: difference from the global model parameters.
                    for key, param in model.named_parameters():
                        prox_loss += torch.norm(param - global_params[key])**2
                    loss_prox = (mu / 2) * prox_loss
                    loss = loss_ce + loss_prox
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * x_local.size(0)
                    total_samples += x_local.size(0)
            if total_samples > 0:
                avg_loss_local = total_loss / total_samples
                round_local_losses.append(avg_loss_local)
            local_state_dicts.append(deepcopy(model.state_dict()))
        if len(local_state_dicts) == 0:
            print("No device participated in FedProx round", r)
            continue
        global_state_dict = deepcopy(local_state_dicts[0])
        for key in global_state_dict.keys():
            for i in range(1, len(local_state_dicts)):
                global_state_dict[key] += local_state_dicts[i][key]
            global_state_dict[key] /= len(local_state_dicts)
        global_model.load_state_dict(global_state_dict)
        for model in device_models:
            model.load_state_dict(global_state_dict)
        metrics = evaluate_global_model_metrics(global_model, test_loader)
        test_acc_history.append(metrics[0])
        test_precision_history.append(metrics[1])
        test_recall_history.append(metrics[2])
        test_f1_history.append(metrics[3])
        avg_train_loss = evaluate_training_loss(global_model, train_loader)
        train_loss_history.append(avg_train_loss)
        print(f"FedProx Round {r}: Accuracy = {metrics[0]:.2f}%, Precision = {metrics[1]:.2f}%, "
              f"Recall = {metrics[2]:.2f}%, F1 = {metrics[3]:.2f}%, Training Loss = {avg_train_loss:.4f}")
    return test_acc_history, test_precision_history, test_recall_history, test_f1_history, train_loss_history

def simulate_fedkdprox_with_loss_metrics(FL_rounds, local_epochs_list, warmup_rounds, selection_prob,
                                         warmup_local_epochs, main_local_epochs,
                                         device_train_data, device_train_labels,
                                         train_loader, test_loader, shared_data,
                                         input_dim, num_classes, num_devices):
    """
    Simulates FedKD-Prox using Adam and bidirectional knowledge distillation.
    
    Returns histories of accuracy, precision, recall, F1 score, and training loss.
    """
    device_models = [DeviceModel(input_dim, num_classes) for _ in range(num_devices)]
    server_model = ServerModel(input_dim, num_classes)
    mu_devices = [initial_mu for _ in range(num_devices)]
    
    # Initialize global teacher logits using the server model.
    server_model.eval()
    with torch.no_grad():
        global_teacher_logits = server_model(shared_data)
    
    test_acc_history = []
    test_precision_history = []
    test_recall_history = []
    test_f1_history = []
    training_loss_history = []
    
    init_metrics = evaluate_global_model_metrics(server_model, test_loader)
    init_train_loss = evaluate_training_loss(server_model, train_loader)
    test_acc_history.append(init_metrics[0])
    test_precision_history.append(init_metrics[1])
    test_recall_history.append(init_metrics[2])
    test_f1_history.append(init_metrics[3])
    training_loss_history.append(init_train_loss)
    print(f"FedKD-Prox Round 0: Accuracy = {init_metrics[0]:.2f}%, Precision = {init_metrics[1]:.2f}%, "
          f"Recall = {init_metrics[2]:.2f}%, F1 = {init_metrics[3]:.2f}%, Training Loss = {init_train_loss:.4f}")
    
    print("FedKD-Prox Warm-up Phase:")
    for u in range(warmup_rounds):
        selected_devices = select_devices(num_devices, selection_prob)
        local_knowledges = []
        local_losses = []
        for i in selected_devices:
            optimizer = optim.Adam(device_models[i].parameters(), lr=0.001)
            dk, avg_loss = local_train_FedKD(device_models[i], optimizer,
                                             device_train_data[i], device_train_labels[i],
                                             shared_data, global_teacher_logits,
                                             mu_devices[i], warmup_local_epochs,
                                             alpha, temperature)
            local_knowledges.append(dk)
            local_losses.append(avg_loss)
        if len(local_knowledges) == 0:
            print("No device participated in FedKD-Prox warm-up round", u)
            continue
        aggregated_teacher_logits = torch.mean(torch.stack(local_knowledges), dim=0)
        server_optimizer = optim.Adam(server_model.parameters(), lr=0.001)
        global_teacher_logits = server_update_FedKD(server_model, server_optimizer,
                                                    shared_data, aggregated_teacher_logits,
                                                    temperature, epochs=3)
        print(f"Warm-up Round {u}: Avg local loss = {np.mean(local_losses):.4f}")
    
    print("Server has set computing power indicators for devices.")
    
    for r in range(1, FL_rounds):
        selected_devices = select_devices(num_devices, selection_prob)
        local_knowledges = []
        local_losses = []
        for i in selected_devices:
            optimizer = optim.Adam(device_models[i].parameters(), lr=0.001)
            dk, avg_loss = local_train_FedKD(device_models[i], optimizer,
                                             device_train_data[i], device_train_labels[i],
                                             shared_data, global_teacher_logits,
                                             mu_devices[i], main_local_epochs,
                                             alpha, temperature)
            local_knowledges.append(dk)
            local_losses.append(avg_loss)
        if len(local_knowledges) == 0:
            print("No device participated in FedKD-Prox round", r)
            continue
        mu_devices = adjust_mu(mu_devices, local_knowledges, global_teacher_logits)
        aggregated_teacher_logits = torch.mean(torch.stack(local_knowledges), dim=0)
        server_optimizer = optim.Adam(server_model.parameters(), lr=0.001)
        global_teacher_logits = server_update_FedKD(server_model, server_optimizer,
                                                    shared_data, aggregated_teacher_logits,
                                                    temperature, epochs=3)
        metrics = evaluate_global_model_metrics(server_model, test_loader)
        test_acc_history.append(metrics[0])
        test_precision_history.append(metrics[1])
        test_recall_history.append(metrics[2])
        test_f1_history.append(metrics[3])
        avg_loss_round = evaluate_training_loss(server_model, train_loader)
        training_loss_history.append(avg_loss_round)
        print(f"FedKD-Prox Round {r}: Accuracy = {metrics[0]:.2f}%, Precision = {metrics[1]:.2f}%, "
              f"Recall = {metrics[2]:.2f}%, F1 = {metrics[3]:.2f}%, Training Loss = {avg_loss_round:.4f}")
    return (test_acc_history, test_precision_history, test_recall_history, test_f1_history, training_loss_history)

def run_experiment_metrics(straggler_ratio, FL_rounds,
                           device_train_data, device_train_labels,
                           train_loader, test_loader, shared_data,
                           input_dim, num_classes, num_devices):
    """
    Runs experiments for FedAvg, FedProx, and FedKD-Prox using a specified straggler ratio.
    
    Returns:
        dict: Histories for accuracy, precision, recall, F1, and training loss.
    """
    print(f"\n------------ Running experiments with {int(straggler_ratio*100)}% stragglers ------------")
    local_epochs = assign_local_iterations(num_devices, local_iteration_threshold, straggler_ratio)
    print("Local epochs per device:", local_epochs)
    
    print("\n------ FedAvg ------")
    fedavg_results = simulate_fedavg_with_loss_metrics(FL_rounds, local_epochs, selection1,
                                                       device_train_data, device_train_labels,
                                                       train_loader, test_loader, input_dim, num_classes, num_devices)
    
    print("\n------ FedProx ------")
    fedprox_results = simulate_fedprox_with_loss_metrics(FL_rounds, local_epochs, mu=initial_mu, selection_prob=selection2,
                                                         device_train_data=device_train_data, device_train_labels=device_train_labels,
                                                         train_loader=train_loader, test_loader=test_loader, input_dim=input_dim, 
                                                         num_classes=num_classes, num_devices=num_devices)
    
    print("\n------ FedKD-Prox ------")
    fedkdprox_results = simulate_fedkdprox_with_loss_metrics(FL_rounds, local_epochs, warmup_rounds=2,
                                                             selection_prob=selection2,
                                                             warmup_local_epochs=1, main_local_epochs=5,
                                                             device_train_data=device_train_data,
                                                             device_train_labels=device_train_labels,
                                                             train_loader=train_loader,
                                                             test_loader=test_loader,
                                                             shared_data=shared_data,
                                                             input_dim=input_dim, num_classes=num_classes, num_devices=num_devices)
    
    return {
        'fedavg_acc': fedavg_results[0],
        'fedavg_precision': fedavg_results[1],
        'fedavg_recall': fedavg_results[2],
        'fedavg_f1': fedavg_results[3],
        'fedavg_loss': fedavg_results[4],
        'fedprox_acc': fedprox_results[0],
        'fedprox_precision': fedprox_results[1],
        'fedprox_recall': fedprox_results[2],
        'fedprox_f1': fedprox_results[3],
        'fedprox_loss': fedprox_results[4],
        'fedkdprox_acc': fedkdprox_results[0],
        'fedkdprox_precision': fedkdprox_results[1],
        'fedkdprox_recall': fedkdprox_results[2],
        'fedkdprox_f1': fedkdprox_results[3],
        'fedkdprox_loss': fedkdprox_results[4]
    }

# ------------------ Plotting Functions ------------------

def plot_all_metrics(results, ratio_label):
    """
    Plots accuracy, precision, recall, F1 score, and training loss over FL rounds.
    
    Args:
        results (dict): Dictionary containing metrics histories.
        ratio_label (str): Label indicating the straggler ratio.
    """
    rounds = np.arange(0, len(results['fedavg_acc']))
    
    # Plot Accuracy.
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, results['fedavg_acc'], label="FedAvg", marker="o")
    plt.plot(rounds, results['fedprox_acc'], label="FedProx", marker="s")
    plt.plot(rounds, results['fedkdprox_acc'], label="FedKD-Prox", marker="^")
    plt.xlabel("FL Round")
    plt.ylabel("Test Accuracy (%)")
    plt.title(f"Test Accuracy ({ratio_label} Stragglers)")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Plot Precision.
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, results['fedavg_precision'], label="FedAvg Precision", marker="o")
    plt.plot(rounds, results['fedprox_precision'], label="FedProx Precision", marker="s")
    plt.plot(rounds, results['fedkdprox_precision'], label="FedKD-Prox Precision", marker="^")
    plt.xlabel("FL Round")
    plt.ylabel("Precision (%)")
    plt.title(f"Precision ({ratio_label} Stragglers)")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Plot Recall.
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, results['fedavg_recall'], label="FedAvg Recall", marker="o")
    plt.plot(rounds, results['fedprox_recall'], label="FedProx Recall", marker="s")
    plt.plot(rounds, results['fedkdprox_recall'], label="FedKD-Prox Recall", marker="^")
    plt.xlabel("FL Round")
    plt.ylabel("Recall (%)")
    plt.title(f"Recall ({ratio_label} Stragglers)")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Plot F1 Score.
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, results['fedavg_f1'], label="FedAvg F1 Score", marker="o")
    plt.plot(rounds, results['fedprox_f1'], label="FedProx F1 Score", marker="s")
    plt.plot(rounds, results['fedkdprox_f1'], label="FedKD-Prox F1 Score", marker="^")
    plt.xlabel("FL Round")
    plt.ylabel("F1 Score (%)")
    plt.title(f"F1 Score ({ratio_label} Stragglers)")
    plt.legend()
    plt.grid(True)
    plt.show()
    
    # Plot Training Loss.
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, results['fedavg_loss'], label="FedAvg Training Loss", marker="o")
    plt.plot(rounds, results['fedprox_loss'], label="FedProx Training Loss", marker="s")
    plt.plot(rounds, results['fedkdprox_loss'], label="FedKD-Prox Training Loss", marker="^")
    plt.xlabel("FL Round")
    plt.ylabel("Average Training Loss")
    plt.title(f"Training Loss ({ratio_label} Stragglers)")
    plt.legend()
    plt.grid(True)
    plt.show()

# ------------------ Main Execution ------------------

def main():
    # Load and preprocess the data
    data_dict = load_and_preprocess_data()
    train_data_full = data_dict["train_data_full"]
    train_labels_full = data_dict["train_labels_full"]
    test_data_full = data_dict["test_data_full"]
    test_labels_full = data_dict["test_labels_full"]
    device_train_data = data_dict["device_train_data"]
    device_train_labels = data_dict["device_train_labels"]
    train_loader = data_dict["train_loader"]
    test_loader = data_dict["test_loader"]
    shared_data = data_dict["shared_data"]
    input_dim = data_dict["input_dim"]
    num_classes = data_dict["num_classes"]
    num_devices = data_dict["num_devices"]

    # Run experiments for different straggler ratios.
    results_20_metrics = run_experiment_metrics(0.2, num_FL_rounds,
                                                device_train_data, device_train_labels,
                                                train_loader, test_loader, shared_data,
                                                input_dim, num_classes, num_devices)
    results_50_metrics = run_experiment_metrics(0.5, num_FL_rounds,
                                                device_train_data, device_train_labels,
                                                train_loader, test_loader, shared_data,
                                                input_dim, num_classes, num_devices)
    results_80_metrics = run_experiment_metrics(0.8, num_FL_rounds,
                                                device_train_data, device_train_labels,
                                                train_loader, test_loader, shared_data,
                                                input_dim, num_classes, num_devices)

    # Plotting results.
    print("\n--- Plotting Metrics for 20% Stragglers ---")
    plot_all_metrics(results_20_metrics, "20%")
    print("\n--- Plotting Metrics for 50% Stragglers ---")
    plot_all_metrics(results_50_metrics, "50%")
    print("\n--- Plotting Metrics for 80% Stragglers ---")
    plot_all_metrics(results_80_metrics, "80%")

if __name__ == "__main__":
    main()
