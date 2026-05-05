import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import re

# Mapping the report index to the number of clients
client_mapping = {
    1: 2,
    2: 5,
    3: 10,
    4: 15,
    5: 20
}

clients = []
total_training_times = []
total_audit_times = []

for i in range(1, 6):
    num_clients = client_mapping[i]
    clients.append(num_clients)
    
    # 1. Get Sum of Training Time from CSV
    csv_path = f"metrics/audit_metrics_{num_clients}_clients.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Sum all 10 rounds of total_runtime_ns and convert to seconds
        sum_training_ns = df['total_runtime_ns'].sum()
        total_training_times.append(sum_training_ns / 1e9)
    else:
        print(f"Warning: Could not find {csv_path}")
        total_training_times.append(0)

    # 2. Get Audit Time from Report TXT
    report_path = f"audit_report_{i}.txt"
    audit_time_sec = 0
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            content = f.read()
            # Regex to find the nano seconds line you added
            match = re.search(r"Audit completed in (\d+) nano seconds", content)
            if match:
                audit_time_sec = int(match.group(1)) / 1e9
    else:
        print(f"Warning: Could not find {report_path}")
        
    total_audit_times.append(audit_time_sec)

# --- Plotting the Grouped Bar Chart ---
x = np.arange(len(clients))  # Label locations
width = 0.35  # Width of the bars

fig, ax = plt.subplots(figsize=(10, 6))
plt.style.use('seaborn-v0_8-whitegrid')

# Create the bars
rects1 = ax.bar(x - width/2, total_training_times, width, label='Total Training Time (10 Rounds)', color='#1f77b4')
rects2 = ax.bar(x + width/2, total_audit_times, width, label='Total Audit Time', color='#ff7f0e')

# Add text for labels, title and custom x-axis tick labels
ax.set_ylabel('Time (Seconds)', fontsize=12)
ax.set_xlabel('Number of Participating Clients', fontsize=12)
ax.set_title('Synchronous Training Time vs. Post-Hoc Audit Time', fontsize=14, pad=15)
ax.set_xticks(x)
ax.set_xticklabels(clients)
ax.legend(fontsize=11)

# Function to auto-label the heights on the bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}s',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

autolabel(rects1)
autolabel(rects2)

fig.tight_layout()
plt.savefig('audit_vs_training_comparison.png', dpi=300)
print("Graph successfully generated and saved as audit_vs_training_comparison.png!")
plt.show()