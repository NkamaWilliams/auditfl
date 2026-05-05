import os
import pickle
import logging
import hashlib
import time
from io import TextIOWrapper
from ecdsa import VerifyingKey, Ed25519, BadSignatureError
from flwr.common import log
from flwr.serverapp.strategy import FedAvg
from .database import TrainingRounds, ClientUpdates, AggregatedModels, PROJECT_ROOT
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker, declarative_base
from .merkle import build_merkle_root
from .solana_client import AuditFLSolana

Base = declarative_base()

def check_omitted_updates(updates: list[ClientUpdates], claimed_root: str, report: TextIOWrapper) -> tuple[bool, str]:
    log(logging.INFO, "Checking for omitted updates...")

    aggregated_update = [update.update_hash for update in updates if update.aggregated]
    aggregated_update.sort()

    computed_root = build_merkle_root(aggregated_update)

    if computed_root != claimed_root:
        log(logging.ERROR, f"Merkle root mismatch! Computed: {computed_root}, Claimed: {claimed_root}. Some updates may have been omitted.")
        report.write(f"Merkle root mismatch! Computed: {computed_root}, Claimed: {claimed_root}. Some updates may have been omitted in this round.\n")
        return False, computed_root
    
    log(logging.INFO, "Merkle root verified successfully. No updates were omitted.")
    report.write("Merkle root verified successfully for round. No updates were omitted.\n")
    return True, computed_root

def check_forged_updates(updates: list[ClientUpdates], report: TextIOWrapper) -> bool:
    log(logging.INFO, "Checking for forged updates...")

    for update in updates:
        try:
            vk = VerifyingKey.from_string(bytes.fromhex(update.client.public_key), curve=Ed25519)
            signature_bytes = bytes.fromhex(update.signature)
            update_hash_bytes = bytes.fromhex(update.update_hash)

            vk.verify(signature_bytes, update_hash_bytes)
        except (BadSignatureError, ValueError):
            log(logging.ERROR, f"Invalid signature for client {update.client_id} in round {update.round_id}. Update may be forged.")
            report.write(f"Invalid signature for client {update.client_id} in round {update.round_id}. Update may be forged for this round.\n")
            return False
        log(logging.INFO, f"Client {update.client_id} update verified successfully.")
        report.write(f"Client {update.client_id} update verified successfully for this round.\n")
    return True

def check_log_tampering(round_record: TrainingRounds, solana_client: AuditFLSolana, reconstructed_root: str, report: TextIOWrapper) -> bool:
    log(logging.INFO, "Checking for log tampering...")
    
    if not round_record.blockchain_tx_id:
        log(logging.ERROR, f"No blockchain transaction ID found for round {round_record.round_number}. Cannot verify on-chain data. Server might have manipulated the data...")
        report.write(f"No blockchain transaction ID found for round {round_record.round_number}. Cannot verify on-chain data. Server might have manipulated the data...\n")
        return False

    log(logging.INFO, f"Database claims transaction ID {round_record.blockchain_tx_id} for round {round_record.round_number}.")
    log(logging.INFO, f"Fetching on-chain data for round {round_record.round_number} from Solana...")
    onchain_data = solana_client.get_round_data(round_record.round_number)

    if not onchain_data:
        log(logging.ERROR, f"Failed to fetch on-chain data for round {round_record.round_number}. Server might have manipulated the data or there might be an issue with the Solana client.")
        report.write(f"Failed to fetch on-chain data for round {round_record.round_number}. Server might have manipulated the data or there might be an issue with the Solana client.\n")
        return False
    
    log(logging.INFO, f"On-chain claims round {onchain_data.round} | Root: {onchain_data.merkle_root}")
    log(logging.INFO, f"Database claims round {round_record.round_number} | Root: {round_record.merkle_root}")

    if onchain_data.reported_round != onchain_data.round:
        log(logging.ERROR, f"Round number mismatch! On-chain reported round {onchain_data.reported_round} does not match on-chain round {onchain_data.round}. Server might have manipulated the data...")
        report.write(f"Round number mismatch! On-chain reported round {onchain_data.reported_round} does not match on-chain round {onchain_data.round}. Server might have manipulated the data...\n")
        return False

    if onchain_data.round != round_record.round_number:
        log(logging.ERROR, f"Round number mismatch! On-chain round {onchain_data.round} does not match database round {round_record.round_number}. Server might have manipulated the data...")
        report.write(f"Round number mismatch! On-chain round {onchain_data.round} does not match database round {round_record.round_number}. Server might have manipulated the data...\n")
        return False
    
    if onchain_data.merkle_root != reconstructed_root:
        log(logging.ERROR, f"Merkle root mismatch! On-chain: {onchain_data.merkle_root}, Reconstructed: {reconstructed_root}. Server might have manipulated the data...")
        report.write(f"Merkle root mismatch! On-chain: {onchain_data.merkle_root}, Reconstructed: {reconstructed_root}. Server might have manipulated the data...\n")
        return False

    log(logging.INFO, f"On-chain data matches database records. No log tampering detected for round {round_record.round_number}.")
    report.write(f"On-chain data matches database records. No log tampering detected for round {round_record.round_number}.\n")
    return True

def check_model_poisoning(session: Session, target_round: int, round_id: int, report: TextIOWrapper) -> bool:
    log(logging.INFO, "Checking for model poisoning...")

    # Fetch server aggregated model record for the target round from the database
    model_record = session.query(AggregatedModels).filter(AggregatedModels.round_id == round_id).first()
    if not model_record:
        log(logging.ERROR, f"No aggregated model record found for round ID {round_id}. Cannot verify model integrity.")
        return False
    
    # Fetch client updates for the target round from the database
    client_updates = session.query(ClientUpdates).filter(ClientUpdates.round_id == round_id).all()
    if not client_updates:
        log(logging.ERROR, f"No client updates found for round ID {round_id}. Cannot verify model integrity.")
        report.write(f"No client updates found for round ID {round_id}. Cannot verify model integrity for round {target_round}.\n")
        return False
    
    replies = []
    for update in client_updates:
        target_dir = f"{PROJECT_ROOT}/client_replies/round_{target_round}/{update.client_id}.pkl"
        try:
            with open(target_dir, "rb") as f:
                replies.append(pickle.load(f))
        except Exception as e:
            log(logging.ERROR, f"Error loading model file for client {update.client_id} in round {target_round}: {e}")
            return False
    
    # Reconstruct the aggregated model using the same aggregation logic as the server
    strategy = FedAvg()
    aggregated_params, _ = strategy.aggregate_train(target_round, replies)
    model_bytes = pickle.dumps(dict(aggregated_params))
    model_hash = hashlib.sha256(model_bytes).hexdigest()

    log(logging.INFO, f"Computed model hash: {model_hash}")
    log(logging.INFO, f"Recorded model hash in database: {model_record.model_hash}")

    if model_hash != model_record.model_hash:
        log(logging.ERROR, f"Model hash mismatch! Computed: {model_hash}, Recorded: {model_record.model_hash}. Model poisoning may have occurred.")
        report.write(f"Model hash mismatch! Computed: {model_hash}, Recorded: {model_record.model_hash}. Model poisoning may have occurred for round {target_round}.\n")
        return False
    else:
        log(logging.INFO, f"Model hash verified successfully. No model poisoning detected for round {target_round}.")
        report.write(f"Model hash verified successfully. No model poisoning detected for round {target_round}.\n")
        return True

def run_audit(completed_rounds: int):
    log(logging.INFO, "Starting audit process...")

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

    for i in range(1, 6):
        start_time = time.time_ns()
        DB_URL = f"sqlite:///auditfl_{i}.db"
        report_path = f"{PROJECT_ROOT}/audit_report_{i}.txt"

        engine = create_engine(DB_URL, echo=False)
        SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
        Base.metadata.create_all(bind=engine)
    
        with (SessionLocal() as session, open(report_path, "w") as report):
            training_rounds = session.query(TrainingRounds).all()

            if completed_rounds != len(training_rounds):
                log(logging.ERROR, f"Number of completed rounds ({completed_rounds}) does not match number of rounds in database ({len(training_rounds)}). There may be an issue with the server recording rounds correctly.")
                report.write(f"ERROR: Number of completed rounds ({completed_rounds}) does not match number of rounds in database ({len(training_rounds)}).\n")
            
            for round_record in training_rounds:
                report.write(f"\n--- Auditing Round {round_record.round_number} ---\n")
                log(logging.INFO, f"\n--- Auditing Round {round_record.round_number} ---")

                client_updates = session.query(ClientUpdates).filter(ClientUpdates.round_id == round_record.round_id).order_by(ClientUpdates.client_id).all()

                if not check_forged_updates(client_updates, report):
                    log(logging.ERROR, f"Forged updates detected in round {round_record.round_number}")

                is_omitted, reconstructed_root = check_omitted_updates(client_updates, round_record.merkle_root, report)
                if not is_omitted:
                    log(logging.ERROR, f"Omitted updates detected in round {round_record.round_number}.")
                
                if not check_log_tampering(round_record, solana_client, reconstructed_root, report):
                    log(logging.ERROR, f"Log tampering detected in round {round_record.round_number}.")

                if not check_model_poisoning(session, round_record.round_number, round_record.round_id, report):
                    log(logging.ERROR, f"Model poisoning detected in round {round_record.round_number}.")
            
            report.write(f"\nAudit completed in {(time.time_ns() - start_time)} nano seconds.\n")

if __name__ == "__main__":
    run_audit(completed_rounds=10)
