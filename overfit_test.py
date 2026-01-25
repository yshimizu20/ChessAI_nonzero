"""
Overfit Sanity Test Script

This script validates the entire training pipeline by attempting to overfit
on a small dataset. A properly configured model should be able to memorize
256 positions and achieve:
- Policy loss drops sharply (< 0.1)
- Top-1 accuracy > 90%
- Value MSE < 0.01

Usage:
    python overfit_test.py
"""

import torch
import torch.nn as nn
from chess_engine.model.model import ChessModel
from chess_engine.utils.state import createData

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
lr = 1e-3
num_steps = 500
target_positions = 256
log_interval = 50

def run_overfit_test():
    """
    Run the overfit sanity test to validate the training pipeline.
    """
    print("="*60)
    print("Starting Overfit Sanity Test")
    print("="*60)
    
    # Load a small dataset
    print(f"\nLoading {target_positions} positions from training data...")
    with open("data/training/lichess_elite_2020-06.pgn", "r") as fp:
        X, y, win, legal_masks = createData(fp, n_data=50, gamma=0.99)
    
    if len(X) == 0:
        print("ERROR: No data loaded. Check the PGN file path.")
        return False
    
    # Limit to target_positions
    if len(X) > target_positions:
        X = X[:target_positions]
        y = y[:target_positions]
        win = win[:target_positions]
        legal_masks = legal_masks[:target_positions]
    
    print(f"Loaded {len(X)} positions for overfitting test")
    
    # Convert to tensors
    X = torch.stack(X, dim=0).to(device)
    y = torch.tensor(y, dtype=torch.long).to(device)
    win = torch.stack(win).unsqueeze(1).to(device)
    legal_masks = torch.stack(legal_masks, dim=0).to(device)
    
    # Initialize model
    print("\nInitializing model...")
    model = ChessModel().to(device)
    
    # Loss functions
    policy_criterion = nn.CrossEntropyLoss()
    value_criterion = nn.MSELoss()
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    print(f"\nTraining for {num_steps} steps...")
    print(f"Expected results after {num_steps} steps:")
    print("  - Policy loss < 0.1")
    print("  - Top-1 accuracy > 90%")
    print("  - Value MSE < 0.01")
    print("-"*60)
    
    # Training loop
    for step in range(num_steps):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass
        policy, value = model(X)
        
        # Apply legal move masking
        policy = policy.masked_fill(~legal_masks, float("-inf"))
        
        # Compute losses
        policy_loss = policy_criterion(policy, y)
        value_loss = value_criterion(value, win)
        total_loss = policy_loss + 0.75 * value_loss
        
        # Backward pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Log progress
        if (step + 1) % log_interval == 0 or step == 0:
            model.eval()
            with torch.no_grad():
                policy, value = model(X)
                policy = policy.masked_fill(~legal_masks, float("-inf"))
                
                # Calculate metrics
                policy_loss_eval = policy_criterion(policy, y)
                value_loss_eval = value_criterion(value, win)
                top1_acc = (policy.argmax(dim=1) == y).float().mean()
                top5_preds = policy.topk(5, dim=1).indices
                top5_acc = (top5_preds == y.unsqueeze(1)).any(dim=1).float().mean()
                
            print(f"Step {step + 1:4d}/{num_steps} | "
                  f"Policy Loss: {policy_loss_eval:.4f} | "
                  f"Value Loss: {value_loss_eval:.4f} | "
                  f"Top-1: {top1_acc:.4f} | "
                  f"Top-5: {top5_acc:.4f}")
    
    # Final evaluation
    print("\n" + "="*60)
    print("Final Evaluation")
    print("="*60)
    
    model.eval()
    with torch.no_grad():
        policy, value = model(X)
        policy = policy.masked_fill(~legal_masks, float("-inf"))
        
        # Calculate final metrics
        final_policy_loss = policy_criterion(policy, y).item()
        final_value_loss = value_criterion(value, win).item()
        final_top1_acc = (policy.argmax(dim=1) == y).float().mean().item()
        top5_preds = policy.topk(5, dim=1).indices
        final_top5_acc = (top5_preds == y.unsqueeze(1)).any(dim=1).float().mean().item()
    
    print(f"Final Policy Loss: {final_policy_loss:.4f}")
    print(f"Final Value Loss: {final_value_loss:.4f}")
    print(f"Final Top-1 Accuracy: {final_top1_acc:.4f}")
    print(f"Final Top-5 Accuracy: {final_top5_acc:.4f}")
    
    # Check success criteria
    print("\n" + "="*60)
    print("Test Results")
    print("="*60)
    
    success = True
    
    if final_policy_loss < 0.1:
        print("✓ Policy loss < 0.1: PASS")
    else:
        print(f"✗ Policy loss < 0.1: FAIL (got {final_policy_loss:.4f})")
        success = False
    
    if final_top1_acc > 0.9:
        print("✓ Top-1 accuracy > 90%: PASS")
    else:
        print(f"✗ Top-1 accuracy > 90%: FAIL (got {final_top1_acc:.4f})")
        success = False
    
    if final_value_loss < 0.01:
        print("✓ Value MSE < 0.01: PASS")
    else:
        print(f"✗ Value MSE < 0.01: FAIL (got {final_value_loss:.4f})")
        success = False
    
    print("="*60)
    if success:
        print("OVERFIT TEST PASSED: Pipeline is working correctly!")
    else:
        print("OVERFIT TEST FAILED: There may be issues with the pipeline.")
        print("\nPossible issues:")
        print("- Learning rate too low/high")
        print("- Model architecture issues")
        print("- Data preprocessing bugs")
        print("- Loss function configuration")
    print("="*60)
    
    return success


if __name__ == "__main__":
    success = run_overfit_test()
    exit(0 if success else 1)
