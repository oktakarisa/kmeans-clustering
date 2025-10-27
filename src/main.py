"""
Main Script to Run Complete K-means Clustering Assignment
This script orchestrates all parts of the assignment
"""

import sys
import time

print("=" * 80)
print("K-MEANS CLUSTERING ASSIGNMENT - COMPREHENSIVE IMPLEMENTATION")
print("=" * 80)
print()

def run_script(script_name, description):
    """Run a Python script and handle errors"""
    print("\n" + "=" * 80)
    print(f"RUNNING: {description}")
    print("=" * 80)
    print(f"Script: {script_name}")
    print()
    
    start_time = time.time()
    
    try:
        with open(script_name, 'r', encoding='utf-8') as f:
            code = f.read()
        exec(code, {'__name__': '__main__'})
        
        elapsed = time.time() - start_time
        print(f"\n[OK] {description} completed in {elapsed:.2f} seconds")
        return True
        
    except FileNotFoundError:
        print(f"[ERROR] Script not found: {script_name}")
        return False
    except Exception as e:
        print(f"[ERROR] Error running {script_name}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all parts of the assignment"""
    
    print("This script will execute all parts of the K-means clustering assignment:")
    print("  1. Test K-means implementation on synthetic data (Problems 1-9)")
    print("  2. Analyze Wholesale customers dataset (Problems 10-12)")
    print("  3. Advanced analysis with t-SNE and DBSCAN (Problems 13-14)")
    print()
    
    response = input("Do you want to proceed? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("Execution cancelled.")
        return
    
    print("\nStarting execution...")
    print()
    
    # Part 1: Test on synthetic data
    success1 = run_script(
        'kmeans_assignment.py',
        'Part 1: K-means on Synthetic Data (Problems 1-9)'
    )
    
    if not success1:
        print("\n[WARNING] Part 1 failed. Continuing to next part...")
    
    # Part 2: Wholesale data analysis
    success2 = run_script(
        'wholesale_analysis.py',
        'Part 2: Wholesale Data Analysis (Problems 10-12)'
    )
    
    if not success2:
        print("\n[WARNING] Part 2 failed. Continuing to next part...")
    
    # Part 3: Advanced analysis
    success3 = run_script(
        'advanced_analysis.py',
        'Part 3: Advanced Analysis - t-SNE and DBSCAN (Problems 13-14)'
    )
    
    if not success3:
        print("\n[WARNING] Part 3 failed.")
    
    # Summary
    print("\n" + "=" * 80)
    print("EXECUTION SUMMARY")
    print("=" * 80)
    print(f"Part 1 (Synthetic Data): {'PASSED' if success1 else 'FAILED'}")
    print(f"Part 2 (Wholesale Analysis): {'PASSED' if success2 else 'FAILED'}")
    print(f"Part 3 (Advanced Analysis): {'PASSED' if success3 else 'FAILED'}")
    print()
    
    if all([success1, success2, success3]):
        print("[SUCCESS] All parts completed successfully!")
        print()
        print("Generated outputs:")
        print("  - plots/          : All visualization plots")
        print("  - reports/        : Text reports with insights")
        print("  - scratch_kmeans.py : K-means implementation")
        print()
        print("Please review the generated files for detailed results.")
    else:
        print("[WARNING] Some parts failed. Please check the error messages above.")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()

