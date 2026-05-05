import logging
import pickle
import time
import hashlib
import os
import csv
from datetime import datetime, timezone
from flwr.common import log, Message
from flwr.serverapp.strategy import FedAvg
from ecdsa import VerifyingKey, Ed25519, BadSignatureError
from .merkle import build_merkle_root
from .solana_client import AuditFLSolana
from .database import SessionLocal, RoundStatus, TrainingRounds, ClientUpdates, Clients, AggregatedModels
from sqlalchemy import update
from .database import PROJECT_ROOT

class AuditableFedAvg(FedAvg):
    """
    Custom FedAvg strategy with added support for verifying client updates using Ed25519 signatures,
    and building a Merkle tree of client updates.
    """

    def __init__(self, solana_client: AuditFLSolana, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.solana_client = solana_client
        self.crypto_time = 0 # Cryptographic operations time for auditing purposes
        self.transaction_time = 0 # Time taken to record round on Solana for auditing purposes
        self.runtime = 0 # Total runtime for the round for auditing purposes
    
    def _save_client_reply(self, server_round: int, client_id: str, reply: Message) -> bool:
        """
        Save the Flower client weighted update to disk along with its signature and hash for auditing purposes.
        """
        try:
            directory = f"{PROJECT_ROOT}/client_replies/round_{server_round}"
            os.makedirs(directory, exist_ok=True)

            file_path = os.path.join(directory, f"{client_id}.pkl")
            with open(file_path, "wb") as f:
                pickle.dump(reply, f)

            log(logging.INFO, f"Saved client reply for client {client_id} in round {server_round} to {file_path}.")
            return True
        except Exception as e:
            log(logging.ERROR, f"Error saving client reply for client {client_id} in round {server_round}: {e}")
            return False

    def aggregate_train(self, server_round, replies):
        start_time = time.time_ns()
        log(logging.INFO, f"Aggregating client updates for round {server_round} with {len(replies)} replies.")
        valid_hashes = []
        valid_updates = []

        round_id = None

        # Create a new training round record in the database before processing client updates
        try:
            with SessionLocal() as session:
                # Create training round record
                training_round = TrainingRounds(
                    round_number=server_round,
                    status=RoundStatus.IN_PROGRESS
                )
                session.add(training_round)
                session.commit()
                session.refresh(training_round)  # Refresh to get round_id

                round_id = training_round.round_id
        except Exception as e:
            log(logging.ERROR, f"Failed to create training round record in database: {e}.\nEnding aggregation for round {server_round}.")
            return None, None

        # Verify each client update
        crypto_start_time = time.time_ns()
        for reply in replies:
            client_id = reply.metadata.src_node_id

            if hasattr(reply, "has_error") and reply.has_error():
                log(logging.WARNING, f"Dropping client {client_id} due to error: {reply.error}")
                continue

            if "crypto_info" not in reply.content:
                log(logging.WARNING, f"Dropping client {client_id} due to missing crypto_info.")
                continue

            metrics = reply.content["crypto_info"]
            public_key_hex = metrics.get("client-public-key")
            signed_update_hex = metrics.get("signed-update")
            update_hash_hex = metrics.get("update_hash")

            if not all([public_key_hex, signed_update_hex, update_hash_hex]):
                log(logging.WARNING, f"Dropping client {client_id} due to missing signature information.")
                continue

            try:
                verifying_key = VerifyingKey.from_string(bytes.fromhex(public_key_hex), curve=Ed25519)
                signature_bytes = bytes.fromhex(signed_update_hex)
                update_hash_bytes = bytes.fromhex(update_hash_hex)

                verifying_key.verify(signature_bytes, update_hash_bytes)
                log(logging.INFO, f"Client {client_id} update verified successfully.")
                valid_hashes.append(update_hash_hex)
                valid_updates.append(reply)

                if not self._save_client_reply(server_round, public_key_hex, reply):
                    log(logging.WARNING, f"Failed to save to disk client update for client {client_id} in round {server_round}.")
                    continue

                with SessionLocal() as session:
                    # Get or create client record if it doesn't exist on first round
                    client = session.get(Clients, public_key_hex)
                    if not client:
                        client = Clients(
                            client_id=public_key_hex,
                            public_key=public_key_hex
                        )
                        session.add(client)
                        session.commit()

                    # Create client update record
                    client_update = ClientUpdates(
                        client_id=public_key_hex,
                        round_id=round_id,
                        update_hash=update_hash_hex,
                        signature=signed_update_hex,
                        aggregated=False
                    )
                    session.add(client_update)
                    session.commit()

            except BadSignatureError:
                log(logging.WARNING, f"Dropping client {client_id} due to invalid signature.")
            except Exception as e:
                log(logging.WARNING, f"Dropping client {client_id} due to error during signature verification: {e}")

        valid_hashes.sort()
        merkle_root = build_merkle_root(valid_hashes)
        self.crypto_time = time.time_ns() - crypto_start_time

        log(logging.INFO, f"Built Merkle tree with root hash: {merkle_root} for round {server_round}.")
        log(logging.INFO, "_"*50)

        # Record the round and Merkle root on Solana and measure the time taken for the transaction
        transaction_start_time = time.time_ns()
        success, sig = self.solana_client.record_round(server_round, merkle_root)
        self.transaction_time = time.time_ns() - transaction_start_time
        if not success:
            log(logging.ERROR, f"Failed to record round {server_round} on Solana: {sig}.")
            
            for _ in range(3):  # Retry up to 3 times
                log(logging.INFO, f"Retrying to record round {server_round} on Solana...")

                onchain_data = self.solana_client.get_round_data(server_round)
                if onchain_data and onchain_data.get("merkle_root") == merkle_root:
                    log(logging.INFO, f"Round {server_round} already recorded on Solana with matching Merkle root. Proceeding with aggregation.")
                    success = True
                    break
                
                success, sig = self.solana_client.record_round(server_round, merkle_root)
                if success:
                    log(logging.INFO, f"Successfully recorded round {server_round} on Solana after retry.")
                    break
                else:
                    log(logging.ERROR, f"Retry failed to record round {server_round} on Solana: {sig}.")
                    time.sleep(5)  # Wait before retrying

        # Even if recording on Solana fails, we proceed with aggregation to avoid blocking the training process, but we log the failure for auditing purposes.
        aggregated_result = super().aggregate_train(server_round, valid_updates)

        if aggregated_result is not None:
            try:
                aggregated_params, _ = aggregated_result

                model_bytes = pickle.dumps(dict(aggregated_params))
                model_hash = hashlib.sha256(model_bytes).hexdigest()

                with SessionLocal() as session:
                    training_round = session.get(TrainingRounds, round_id)
                    training_round.status = RoundStatus.COMPLETED
                    training_round.merkle_root = merkle_root
                    training_round.blockchain_tx_id = sig if success else None
                    training_round.end_time = datetime.now(timezone.utc)
                    session.commit()
                    
                    # Mark client updates as aggregated
                    stmt = (
                        update(ClientUpdates)
                        .where(ClientUpdates.round_id == round_id)
                        .values(aggregated=True)
                    )
                    session.execute(stmt)
                    session.commit()

                    # Create aggregated model record
                    aggregated_model = AggregatedModels(
                        round_id=round_id,
                        model_hash=model_hash
                    )

                    session.add(aggregated_model)
                    session.commit()
            except Exception as e:
                log(logging.ERROR, f"Failed to update training round record in database: {e}.")

        self.runtime = time.time_ns() - start_time
        self.record_metrics(client_num=len(replies), server_round=server_round)
        return aggregated_result
    
    def record_metrics(self, client_num: int, server_round: int) -> None:
        """
        Record custom metrics for auditing purposes. This can be extended to log to a file or external monitoring service.
        """
        with open(f"{PROJECT_ROOT}/metrics/audit_metrics_{client_num}_clients.csv", mode="a", newline="") as csv_file:
            if server_round == 1:
                writer = csv.writer(csv_file)
                writer.writerow(["server_round", "crypto_time_ns", "transaction_time_ns", "total_runtime_ns"])
            writer = csv.writer(csv_file)
            writer.writerow([server_round, self.crypto_time, self.transaction_time, self.runtime])