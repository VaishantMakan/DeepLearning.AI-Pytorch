import torch
import matplotlib.pyplot as plt

def plot_results(model, distances, times):
    model.eval()
    with torch.no_grad():
        predicted_times = model(distances)

    plt.figure(figsize=(8, 6))
    plt.plot(distances.detach().cpu().numpy(), times.detach().cpu().numpy(), color='orange', marker='o', linestyle='None', label='Actual Delivery Times')
    plt.plot(distances.detach().cpu().numpy(), predicted_times.detach().cpu().numpy(), color='green', marker='None', label='Predicted Line')
    plt.title('Actual vs. Predicted Delivery Times')
    plt.xlabel('Distance (miles)')
    plt.ylabel('Time (minutes)')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_nonlinear_comparison(model, new_distances, new_times):
    model.eval()
    with torch.no_grad():
        predictions = model(new_distances)

    plt.figure(figsize=(8, 6))
    plt.plot(new_distances.detach().cpu().numpy(), new_times.detach().cpu().numpy(), color='orange', marker='o', linestyle='None', label='Actual Data (Bikes & Cars)')
    plt.plot(new_distances.detach().cpu().numpy(), predictions.detach().cpu().numpy(), color='green', marker='None', label='Linear Model Predictions')
    plt.title('Linear Model vs. Non-Linear Reality')
    plt.xlabel('Distance (miles)')
    plt.ylabel('Time (minutes)')
    plt.legend()
    plt.grid(True)
    plt.show()