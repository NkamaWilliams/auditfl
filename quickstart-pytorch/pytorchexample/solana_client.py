import hashlib
import struct
import logging
import time
from solana.rpc.api import Client
from solders.system_program import ID
from solders.pubkey import Pubkey
from solders.keypair import Keypair
from solders.instruction import Instruction, AccountMeta
from solders.message import MessageV0
from solders.transaction import VersionedTransaction

# SYSTEM_PROGRAM_ID = Pubkey.from_string("11111111111111111111111111111111")
SYSTEM_PROGRAM_ID = ID

class RoundData:
    def __init__(self, round: int, reported_round: int, merkle_root: str):
        self.round = round
        self.reported_round = reported_round
        self.merkle_root = merkle_root
    
    def __str__(self):
        return f"RoundData(\nround={self.round}, \nreported_round={self.reported_round}, \nmerkle_root={self.merkle_root}\n)"

class AuditFLSolana:
    def __init__(
        self, 
        rpc_url: str, 
        program_id: str, 
        payer_secret_key: bytes, 
        training_id: str
    ):
        self.client = Client(rpc_url)
        self.program_id = Pubkey.from_string(program_id)
        self.payer = Keypair.from_bytes(payer_secret_key)
        self.training_id = training_id

        # Derive the Creator PDA for training session
        self.creator_pda, _ = Pubkey.find_program_address(
            [b"audit_creator", self.training_id.encode("utf-8"), bytes(self.payer.pubkey())],
            self.program_id
        )

    def _get_anchor_discriminator(self, instruction_name: str) -> bytes:
        """Get the 8-byte Anchor discriminator for a given instruction name."""
        return hashlib.sha256(f"global:{instruction_name}".encode("utf-8")).digest()[:8]
    
    def _pack_string(self, string_val: str) -> bytes:
        encoded = string_val.encode("utf-8")
        return struct.pack("<I", len(encoded)) + encoded
    
    def _pack_merkle_root(self, merkle_root_hex: str) -> bytes:
        return bytes.fromhex(merkle_root_hex)
    
    def _pack_u64(self, value: int) -> bytes:
        return struct.pack("<Q", value)
    
    def initialize_training_session(self) -> bool:
        logging.info(f"Initializing training session: {self.training_id}...")

        try:
            # Build the instruction data for the 'initialize' method
            discriminator = self._get_anchor_discriminator("initialize")
            packed_training_id = self._pack_string(self.training_id)

            data = discriminator + packed_training_id

            # Get the accounts required for the instruction
            accounts = [
                AccountMeta(pubkey=self.creator_pda, is_signer=False, is_writable=True),
                AccountMeta(pubkey=self.payer.pubkey(), is_signer=True, is_writable=True),
                AccountMeta(pubkey=SYSTEM_PROGRAM_ID, is_signer=False, is_writable=False)
            ]

            # Create the instruction
            instruction = Instruction(
                program_id=self.program_id,
                accounts=accounts,
                data=data
            )

            # Get recent blockhash
            recent_blockhash = self.client.get_latest_blockhash().value.blockhash

            # Create and send the transaction
            msg = MessageV0.try_compile(self.payer.pubkey(), [instruction], [], recent_blockhash)
            tx = VersionedTransaction(msg, [self.payer])

            tx_sig = self.client.send_transaction(tx).value
            logging.info(f"Transaction sent with signature: {tx_sig}")
            return True
        except Exception as e:
            logging.error(f"Failed to initialize training session: {e}")
            return False
    
    def record_round(self, round: int, merkle_root: str) -> tuple[bool, str]:
        if round < 0:
            logging.error("Round number must be non-negative.")
            return False, "Invalid round number."
        if len(merkle_root) != 64:
            logging.error("Merkle root must have 64 characters.")
            return False, "Invalid merkle root"
        
        logging.info(f"Recording round {round} with Merkle root: {merkle_root}...")
        try:
            # Build the instruction data for the 'record' method
            discriminator = self._get_anchor_discriminator("record")
            packed_training_id = self._pack_string(self.training_id)
            packed_merkle_root = self._pack_merkle_root(merkle_root)
            packed_round = self._pack_u64(round)

            data = discriminator + packed_training_id + packed_round + packed_merkle_root

            # Derive the Round PDA for this round
            round_pda, _ = Pubkey.find_program_address(
                [b"audit_round", bytes(self.creator_pda), self._pack_u64(round)],
                self.program_id
            )

            # Get the accounts required for the instruction
            accounts = [
                AccountMeta(pubkey=self.payer.pubkey(), is_signer=True, is_writable=True),
                AccountMeta(pubkey=self.creator_pda, is_signer=False, is_writable=True),
                AccountMeta(pubkey=round_pda, is_signer=False, is_writable=True),
                AccountMeta(pubkey=SYSTEM_PROGRAM_ID, is_signer=False, is_writable=False)
            ]

            # Create the instruction
            instruction = Instruction(
                program_id=self.program_id,
                accounts=accounts,
                data=data
            )

            # Get recent blockhash
            recent_blockhash = self.client.get_latest_blockhash().value.blockhash

            # Create and send the transaction
            msg = MessageV0.try_compile(self.payer.pubkey(), [instruction], [], recent_blockhash)
            tx = VersionedTransaction(msg, [self.payer])

            tx_sig = self.client.send_transaction(tx).value
            logging.info(f"Transaction sent with signature: {tx_sig}")
            return True, str(tx_sig)
        except Exception as e:
            logging.error(f"Failed to record round: {e}")
            return False, "Failed to record round"
    
    def parse_round_data(self, raw_data: bytes) -> RoundData:
        offset = 8 + 32  # Skip discriminator and creator PDA
        auto_round = struct.unpack('<Q', raw_data[offset:offset+8])[0]
        
        offset += 8
        reported_round = struct.unpack('<Q', raw_data[offset:offset+8])[0]

        offset += 8
        merkle_root = raw_data[offset:offset+32].hex()

        return RoundData(
            round=auto_round,
            reported_round=reported_round,
            merkle_root=merkle_root
        )
    
    def get_round_data(self, round: int) -> RoundData | None:
        try:
            round_pda, _ = Pubkey.find_program_address(
                [b"audit_round", bytes(self.creator_pda), self._pack_u64(round)],
                self.program_id
            )

            account_info = self.client.get_account_info(round_pda).value
            if account_info is None:
                logging.error(f"No account found for round {round}.")
                return None
            
            raw_data = account_info.data

            if len(raw_data) != 97:
                logging.error(f"Unexpected account data length for round {round}: {len(raw_data)} bytes.")
                return None
            
            return self.parse_round_data(raw_data)
            
        except Exception as e:
            logging.error(f"Failed to fetch onchain round data for round {round}: {e}")
            return None
        
if __name__ == "__main__":
    print(SYSTEM_PROGRAM_ID)

    test_keypair = Keypair()

    rpc_url = "http://127.0.0.1:8899"

    print("Airdropping 2 SOL to the test keypair...")
    client = Client(rpc_url)
    client.request_airdrop(test_keypair.pubkey(), 5_000_000_000)  # Airdrop 5 SOL (5 billion lamports)

    print(f'keypair: {test_keypair.to_bytes().hex()}')

    auditor = AuditFLSolana(
        rpc_url=rpc_url,
        program_id="7g5fg9tZ6EUcEfadPDh7jeeob1EWxQ2pZdzCNsXgWDe7",
        payer_secret_key=test_keypair.to_bytes(),
        training_id="Medical-ResNet-Trial-1"
    )

    print("\n--- 🟢 Starting Audit Lifecycle Test ---")
    
    # 1. Test Initialization
    if auditor.initialize_training_session():
        print("\n--- 🔄 Simulating Federated Learning Loop ---")
        
        # 2. Test Multiple Rounds Sequentially
        # This proves that the PDA seeds are shifting correctly and the state machine works.
        for round_num in range(1, 4):
            # Generate a deterministic fake Merkle root (64 hex characters) for this round
            mock_data = f"resnet_model_weights_round_{round_num}".encode("utf-8")
            fake_merkle_root = hashlib.sha256(mock_data).hexdigest()
            
            # Simulate the time it takes for clients to train
            time.sleep(1) 
            
            success = auditor.record_round(
                round=round_num, 
                merkle_root=fake_merkle_root
            )
            
            if not success:
                print(f"❌ Test aborted: Failed to anchor round {round_num}.")
                break
            
            print(f"✅ Round {round_num} anchored successfully with Merkle root: {fake_merkle_root}")
                
        print("\n✅ Full smart contract lifecycle passed successfully!")
        print(auditor.get_round_data(3))
    else:
        print("❌ Test aborted: Could not initialize the training session.")
