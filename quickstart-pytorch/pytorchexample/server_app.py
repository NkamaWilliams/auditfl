"""pytorchexample: A Flower / PyTorch app."""

import os
import torch
import logging
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.common import log
from .strategy import AuditableFedAvg
from .solana_client import AuditFLSolana
from .database import init_db

from pytorchexample.task import Net, load_centralized_dataset, test

# Create ServerApp
app = ServerApp()

@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Initialize the database
    init_db()

    # Read run config
    fraction_evaluate: float = context.run_config["fraction-evaluate"]
    num_rounds: int = context.run_config["num-server-rounds"]
    lr: float = context.run_config["learning-rate"]

    # Load global model
    global_model = Net()
    arrays = ArrayRecord(global_model.state_dict())

    # Fetch Solana config from environment variables
    rpc_url = os.getenv("RPC_URL")
    payer_secret_key_hex = os.getenv("SECRET_KEY_HEX")
    program_id = os.getenv("PROGRAM_ID")
    training_id = os.getenv("TRAINING_ID")

    if not all([rpc_url, payer_secret_key_hex, program_id, training_id]):
        log(logging.ERROR, "Missing Solana configuration in environment variables. Please check .env file.")
        return

    # Initialize Solana client for audit logging
    solana_client = AuditFLSolana(
        rpc_url,
        program_id,
        bytes.fromhex(payer_secret_key_hex),
        training_id
    )

    if not solana_client.initialize_training_session():
        log(logging.ERROR, "Failed to initialize training session on Solana. Exiting.")
        return

    # Initialize AuditableFedAvg strategy
    strategy = AuditableFedAvg(solana_client, fraction_evaluate=fraction_evaluate)

    # Start strategy, run AuditableFedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr}),
        num_rounds=num_rounds,
        evaluate_fn=global_evaluate,
    )

    # Save final model to disk
    print("\nSaving final model to disk...")
    state_dict = result.arrays.to_torch_state_dict()
    torch.save(state_dict, "final_model.pt")


def global_evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
    """Evaluate model on central data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(arrays.to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load entire test set
    test_dataloader = load_centralized_dataset()

    # Evaluate the global model on the test set
    test_loss, test_acc = test(model, test_dataloader, device)

    # Return the evaluation metrics
    return MetricRecord({"accuracy": test_acc, "loss": test_loss})
