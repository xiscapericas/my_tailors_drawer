"""
Main script for nnUNet training pipeline.

This script orchestrates the complete training workflow:
1. Prepare dataset
2. Plan and preprocess
3. Train model
4. Predict and evaluate
5. Evaluation visualization (Dice scores and comparison PDFs)

Usage:
    python train_nnunet.py --step prepare
    python train_nnunet.py --step plan
    python train_nnunet.py --step train
    python train_nnunet.py --step evaluate
    python train_nnunet.py --step evaluation_visualization
    python train_nnunet.py --step all  # Run all steps
"""

import argparse
import os
import sys

# Try to load from .env file if python-dotenv is available
try:
    from dotenv import load_dotenv
    load_dotenv()
    print("✓ Loaded environment variables from .env file")
except ImportError:
    print("Note: python-dotenv not installed. Using environment variables directly.")

from nnunet_training import prepare_dataset, train_model, predict_and_evaluate
from nnunet_training.config import TrainingConfig
from nnunet_training.predict_and_evaluate import main_visualization
from image_processor.utils.attribution import print_attribution


def main():
    print_attribution("nnUNet training pipeline")
    parser = argparse.ArgumentParser(
        description='nnUNet training pipeline for RADCURE dataset'
    )
    parser.add_argument(
        '--step',
        type=str,
        choices=['prepare', 'plan', 'train', 'evaluate', 'evaluation_visualization', 'all'],
        required=True,
        help='Which step to run: prepare, plan, train, evaluate, evaluation_visualization, or all'
    )
    parser.add_argument(
        '--num-processes',
        type=int,
        default=None,
        help='Number of processes for planning/preprocessing (overrides NNUNET_NUM_PROCESSES env var)'
    )
    parser.add_argument(
        '--link-raw',
        action='store_true',
        help='Symlink DATASET_FOLDER into nnUNet_raw instead of copying (also NNUNET_LINK_RAW=1)',
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='With --step evaluate: score existing labelsTs_predicted (skip nnUNet predict)',
    )

    args = parser.parse_args()
    if args.link_raw:
        os.environ['NNUNET_LINK_RAW'] = '1'
    
    # Load configuration (will validate environment variables)
    try:
        config = TrainingConfig()
        # Override num_processes if provided via CLI
        if args.num_processes is not None:
            config.num_processes = args.num_processes
            print(f"Using {config.num_processes} process(es) for planning/preprocessing")
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        print("\nRequired environment variables:")
        print("  - DATASET_FOLDER: Path to DatasetXXX_TotalSegmentator folder")
        print("  - ORGAN_DICTIONARY_PATH: Path to radcure_dictionary.json")
        print("  - NNUNET_PATH: Path to nnUNet installation (optional)")
        print("  - NNUNET_RETRAIN_PATH: Path for nnUNet raw/preprocessed/results (optional)")
        sys.exit(1)
    
    print("=" * 70)
    print("nnUNet Training Pipeline")
    print("=" * 70)
    print(f"Dataset: {config.dataset_name} (ID: {config.dataset_id})")
    print(f"Step: {args.step}")
    print("=" * 70)
    print()
    
    if args.step == 'prepare' or args.step == 'all':
        print(">>> STEP 1: Preparing Dataset")
        print("-" * 70)
        try:
            prepare_dataset.main()
        except Exception as e:
            print(f"✗ Dataset preparation failed: {e}")
            sys.exit(1)
        print()
    
    if args.step == 'plan' or args.step == 'all':
        print(">>> STEP 2: Planning and Preprocessing")
        print("-" * 70)
        try:
            train_model.main_plan()
        except Exception as e:
            print(f"✗ Planning and preprocessing failed: {e}")
            sys.exit(1)
        print()
    
    if args.step == 'train' or args.step == 'all':
        print(">>> STEP 3: Training Model")
        print("-" * 70)
        try:
            train_model.main_train()
        except Exception as e:
            print(f"✗ Training failed: {e}")
            sys.exit(1)
        print()
    
    if args.step == 'evaluate' or args.step == 'all':
        print(">>> STEP 4: Prediction and Evaluation")
        print("-" * 70)
        try:
            if args.eval_only:
                if args.step == 'all':
                    print("⚠️  --eval-only ignored with --step all (still predicts)")
                    predict_and_evaluate.main()
                else:
                    predict_and_evaluate.main_eval_only()
            else:
                predict_and_evaluate.main()
        except Exception as e:
            print(f"✗ Evaluation failed: {e}")
            sys.exit(1)
        print()
    
    if args.step == 'evaluation_visualization' or args.step == 'all':
        print(">>> STEP 5: Evaluation Visualization")
        print("-" * 70)
        try:
            main_visualization()
        except Exception as e:
            print(f"✗ Evaluation visualization failed: {e}")
            sys.exit(1)
        print()
    
    print("=" * 70)
    print("Pipeline complete!")
    print("=" * 70)


if __name__ == '__main__':
    main()

