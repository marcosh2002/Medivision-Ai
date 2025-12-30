"""
Main Entry Point
Run the diabetes prediction pipeline
"""

import sys
import argparse
from model_training import run_full_pipeline
import config


def main():
    """Main execution function"""
    
    parser = argparse.ArgumentParser(
        description='Diabetes Prediction ML Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python main.py                    # Run on PIMA dataset
  python main.py --dataset pima     # Run on PIMA dataset
  python main.py --dataset brfss    # Run on BRFSS dataset
  python main.py --dataset custom   # Run on custom dataset
        '''
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        default='pima',
        choices=['pima', 'brfss', 'custom'],
        help='Dataset to use for training (default: pima)'
    )
    
    args = parser.parse_args()
    
    # Get dataset path
    dataset_path = config.DATASET_PATHS[args.dataset]
    
    print(f"\n{'='*60}")
    print(f"  DIABETES PREDICTION - ML PIPELINE")
    print(f"  Dataset: {args.dataset.upper()}")
    print(f"  Path: {dataset_path}")
    print(f"{'='*60}\n")
    
    try:
        # Run pipeline
        trainer = run_full_pipeline(dataset_path)
        
        print(f"\n{'='*60}")
        print("  PIPELINE COMPLETED SUCCESSFULLY ✅")
        print(f"{'='*60}\n")
        
        return 0
        
    except FileNotFoundError:
        print(f"\n❌ Error: Dataset not found at {dataset_path}")
        return 1
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
