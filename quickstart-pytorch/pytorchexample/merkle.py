import hashlib
import logging

# Configure logging to see the output during the test
logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

def build_merkle_root(leaves: list[str]) -> str:
    """Build a Merkle tree and return the root hash."""
    if not leaves:
        logging.warning("No leaves provided to build the Merkle tree.")
        return "0" * 64  # Return a default hash for an empty tree
    
    current_level = leaves
    while len(current_level) > 1:
        next_level = []

        for i in range(1, len(current_level), 2):
            combined = current_level[i - 1] + current_level[i]
            next_level.append(hashlib.sha256(combined.encode('utf-8')).hexdigest())

        if len(current_level) % 2 == 1:
            odd_node = current_level[-1]
            next_level.append(hashlib.sha256((odd_node + odd_node).encode('utf-8')).hexdigest())  # Handle odd number of nodes by hashing the last node with itself

        current_level = next_level
    
    return current_level[0]  # The root hash

def test_merkle_tree():
    # 1. Test Data
    leaf_a = hashlib.sha256("Transaction 1".encode()).hexdigest()
    leaf_b = hashlib.sha256("Transaction 2".encode()).hexdigest()
    leaf_c = hashlib.sha256("Transaction 3".encode()).hexdigest()

    # 2. Scenario: Even number of leaves (2 nodes)
    # Expected: hash(leaf_a + leaf_b)
    expected_even = hashlib.sha256((leaf_a + leaf_b).encode()).hexdigest()
    result_even = build_merkle_root([leaf_a, leaf_b])
    
    print(f"Even Test: {'✅ Passed' if result_even == expected_even else '❌ Failed'}")

    # 3. Scenario: Odd number of leaves (3 nodes)
    # Level 1: [hash(a+b), hash(c+c)]
    # Level 2 (Root): hash(hash(a+b) + hash(c+c))
    h_ab = hashlib.sha256((leaf_a + leaf_b).encode()).hexdigest()
    h_cc = hashlib.sha256((leaf_c + leaf_c).encode()).hexdigest()
    expected_odd = hashlib.sha256((h_ab + h_cc).encode()).hexdigest()
    
    result_odd = build_merkle_root([leaf_a, leaf_b, leaf_c])
    print(f"Odd Test:  {'✅ Passed' if result_odd == expected_odd else '❌ Failed'}")

    # 4. Scenario: Empty list
    result_empty = build_merkle_root([])
    print(f"Empty Test: {'✅ Passed' if result_empty == '0' * 64 else '❌ Failed'}")

if __name__ == "__main__":
    test_merkle_tree()