"""pytorchexample: A Flower / PyTorch app."""

import torch
import logging
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict, ConfigRecord
from flwr.clientapp import ClientApp
from flwr.common import log

from pytorchexample.task import Net, load_data
from pytorchexample.task import test as test_fn
from pytorchexample.task import train as train_fn

# Imports necessary for signing messages
import hashlib
import pickle
from ecdsa import SigningKey, Ed25519

# Flower ClientApp
app = ClientApp()

client_keys = {}

@app.train()
def train(msg: Message, context: Context):
    """Train the model on local data."""


    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    trainloader, _ = load_data(partition_id, num_partitions, batch_size)

    if partition_id not in client_keys:
        client_private_key = SigningKey.generate(curve=Ed25519)
        client_public_key = client_private_key.get_verifying_key()
        client_keys[partition_id] = (client_private_key, client_public_key)

    log(logging.INFO, ("Client public key: %s", client_keys[partition_id][1].to_string().hex()))

    # Call the training function
    train_loss = train_fn(
        model,
        trainloader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        device,
    )

    # Construct and return reply Message
    model_record = ArrayRecord(model.state_dict())

    # Derive content to be signed
    raw_weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
    weights_bytes = pickle.dumps(raw_weights)

    update_hash = hashlib.sha256(weights_bytes).digest()
    signed_update = client_keys[partition_id][0].sign(update_hash)

    metrics = {
        "train_loss": train_loss,
        "num-examples": len(trainloader.dataset),
    }

    crypto_info = {
        "client-public-key": client_keys[partition_id][1].to_string().hex(),
        "signed-update": signed_update.hex(),
        "update_hash": update_hash.hex(),
    }
    crypto_config = ConfigRecord(crypto_info)

    metric_record = MetricRecord(metrics)
    content = RecordDict({"arrays": model_record, "metrics": metric_record, "crypto_info": crypto_config})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Evaluate the model on local data."""

    # Load the model and initialize it with the received weights
    model = Net()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load the data
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    batch_size = context.run_config["batch-size"]
    _, valloader = load_data(partition_id, num_partitions, batch_size)

    # Call the evaluation function
    eval_loss, eval_acc = test_fn(
        model,
        valloader,
        device,
    )

    # Construct and return reply Message
    metrics = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "num-examples": len(valloader.dataset),
    }
    metric_record = MetricRecord(metrics)
    content = RecordDict({"metrics": metric_record})
    return Message(content=content, reply_to=msg)
